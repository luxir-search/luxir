// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/util/proto.h"
#include "ProtoUpdateMessage.h"
#include "LuxirNode.h"
#include "CommitWaits.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/index/ObjectFields.h"
#include "luxir/util/Signal.h"
#include "luxir/schema/Schema.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/source/MapOrder.h"
#include "luxir/source/SourceFilter.h"
#include "luxir/source/SourceJson.h"
#include "luxir/source/SourcePatch.h"

#include <boost/unordered/unordered_flat_set.hpp>
#include <fmt/format.h>

#include <algorithm>
#include <boost/unordered/unordered_flat_map.hpp>
#include <deque>
#include <iterator>
#include <memory_resource>
#include <cstdio>
#include <new>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <variant>

namespace luxir {

using IndexVal = luxir::api::Val;
using BytesView = ::hpp_proto::bytes_view;


// The request's field_map collapsed to protobuf last-wins entries: input doc key ->
// schema field, "" = drop. Views alias the request, which outlives update processing.
class FieldNameMap {
  boost::unordered_flat_map<std::string_view, std::string_view> entries;
  bool dropUnmapped;

public:
  explicit FieldNameMap(const luxir::api::UpdateRequest& req) : dropUnmapped(req.drop_unmapped) {
    for (const auto& [from, to] : lastWins(req.field_map)) {
      entries.emplace(from, *to);
    }
  }

  // The schema field to index the input key under, or nullopt to drop the field.
  // Every key indexes under its own name.
  bool identity() const { return entries.empty(); }

  std::optional<std::string_view> resolve(std::string_view name) const {
    if (entries.empty()) {
      return name;  // drop_unmapped without a map is rejected at validation
    }
    auto iter = entries.find(name);
    if (iter == entries.end()) {
      if (dropUnmapped) return std::nullopt;
      return name;
    }
    if (iter->second.empty()) return std::nullopt;
    return iter->second;
  }
};


// Rejects a bad field_map once at the request level, before any inverter work, so it
// surfaces as one message-level error rather than repeating on every doc.
static void validateFieldMap(const luxir::api::UpdateRequest& req) {
  if (req.drop_unmapped && req.field_map.empty()) {
    throw RequestError("drop_unmapped requires a non-empty field_map");
  }
  for (const auto& [from, to] : req.field_map) {
    unused(from);
    if (!to.empty() && !Schema::validFieldName(to)) {
      throw RequestError("field_map target is not a valid field name: " + std::string(to));
    }
  }
}


// The doc's value for the unique id field after field mapping, or null if the
// doc has none. "id" is the schema-defined name for the unique id field.
static const IndexVal* idValue(const luxir::api::Map& doc, const FieldNameMap& fieldMap) {
  const IndexVal* result = nullptr;
  for (const auto& [name, valView] : doc.fields) {
    if (fieldMap.resolve(name) == std::string_view("id")) result = &*valView;
  }
  return result;  // last "id" wins (protobuf map dedup semantics)
}

// The id as indexed (numbers in canonical text), or empty if absent, null, or
// not a scalar. Valid while buf lives.
static std::string_view docId(const IndexVal* val, std::span<char> buf) {
  if (val == nullptr) return {};
  try {
    return coerce::idText(*val, buf).value_or(std::string_view());
  } catch (const RequestError&) {
    return {};
  }
}

// Resolves like `map`, but drops the id field (append_only with drop_ids).
struct WithoutId {
  const FieldNameMap& map;
  std::optional<std::string_view> resolve(std::string_view name) const {
    auto fname = map.resolve(name);
    if (fname && *fname == "id") return std::nullopt;
    return fname;
  }
};

class SourceCapture {
  const source::SourceFilter* filter;
  std::string json;
  std::string filteredJson;
  std::vector<std::byte> bytes;
  alignas(std::max_align_t) std::byte initial[4096];
  std::pmr::monotonic_buffer_resource arena{initial, sizeof(initial)};

public:
  explicit SourceCapture(const source::SourceFilter& filter) : filter(filter.empty() ? nullptr : &filter) {}

  void add(Inverter& inverter, const api::Map& doc, std::optional<std::string_view> raw,
           std::string_view id, uint64_t version, uint8_t flags) {
    if (filter) flags |= source::kFlagFiltered;
    std::string_view body;
    bool asJson = raw.has_value();
    if (asJson) {
      json.clear();
      source::minifyJson(*raw, json);
      body = json;
      if (filter) {
        filteredJson.clear();
        asJson = filter->filterJson(json, filteredJson);
        body = filteredJson;
      }
    }
    if (asJson) {
      flags |= source::kFlagMinifiedJson;
    } else {
      arena.release();
      api::Map kept = source::sortKeys(filter ? filter->filterMap(doc, arena) : doc, arena);
      bytes.clear();
      if (!api::encode(kept, bytes)) throw std::runtime_error("failed to serialize document source");
      body = std::string_view((const char*)bytes.data(), bytes.size());
      flags |= source::kFlagProtoMap;
    }
    inverter.addSource(id, body, version, flags);
  }
};

// Rejects patches that cannot be resolved, before the message takes effect.
static void validatePatches(const luxir::api::UpdateRequest& req, const Schema& schema) {
  using Op = luxir::api::PatchOp::Op;
  using C = luxir::api::PatchCondition::Op;
  if (req.patches.empty()) return;
  if (schema.appendOnly) throw RequestError("Collection is append-only: patches are not accepted");
  if (!schema.source.enabled) throw RequestError("patches need a collection that stores _source_");
  if (req.all_or_none) throw RequestError("patches cannot be combined with all_or_none");
  if (!req.field_map.empty() || req.drop_unmapped) {
    throw RequestError("patches cannot be combined with field_map or drop_unmapped");
  }
  if (!req.source_includes.empty() || !req.source_excludes.empty()) {
    throw RequestError("patches cannot be combined with source_includes or source_excludes");
  }
  if (req.commit && (req.commit->max_segments > 0 || req.commit->wait_for_merges ||
                     !req.commit->build_aux_indexes.empty())) {
    throw RequestError("patches cannot be combined with max_segments, wait_for_merges or build_aux_indexes");
  }
  boost::unordered_flat_set<std::string_view> ids;
  for (size_t i = 0; i < req.patches.size(); i++) {
    const auto& patch = req.patches[i];
    auto fail = [&](std::string_view why) {
      throw RequestError(fmt::format("patch {} (id '{}'): {}", i, patch.id, why));
    };
    if (patch.id.empty()) fail("no id");
    // Ingest stores a longer id as a prefix and a hash, which a lookup by the raw id never finds.
    if (patch.id.size() > PackedTerm::MAX_LEN) fail("an id longer than 255 bytes cannot be patched");
    if ((int)patch.exists < (int)luxir::api::Patch::Exists::ANY || (int)patch.exists > (int)luxir::api::Patch::Exists::MUST_NOT) {
      fail("unknown exists value");
    }
    if (patch.delete_doc && !patch.ops.empty()) fail("delete_doc takes no ops");
    if (patch.delete_doc && (patch.upsert || patch.upsert_doc)) fail("delete_doc cannot upsert");
    if (patch.exists == luxir::api::Patch::Exists::MUST && (patch.upsert || patch.upsert_doc)) {
      fail("exists MUST cannot upsert");
    }
    for (const auto& op : patch.ops) {
      if ((int)op.op < (int)Op::SET || (int)op.op > (int)Op::REMOVE_VALUES) fail("unknown op");
      bool isMap = op.value.has_value() && std::holds_alternative<luxir::api::Map>(op.value->kind);
      if (op.op != Op::UNSET && !op.value.has_value()) fail(fmt::format("op on '{}' has no value", op.path));
      if (op.op == Op::REPLACE) {
        if (!op.path.empty()) fail("replace takes no path");
        if (!isMap) fail("replace takes an object value");
        continue;
      }
      if (op.op == Op::MERGE) {
        if (!isMap) fail("merge takes an object value");
        if (op.path.empty()) continue;
      }
      if (auto bad = source::invalidPatchPath(op.path)) fail(*bad);
    }
    for (const auto& cond : patch.when) {
      if (cond.path.empty()) fail("a condition has no path");
      if ((int)cond.op < (int)C::EQ || (int)cond.op > (int)C::MISSING) fail("unknown condition op");
      if (cond.op != C::EXISTS && cond.op != C::MISSING && !cond.value.has_value()) {
        fail(fmt::format("condition on '{}' has no value", cond.path));
      }
    }
    ids.insert(patch.id);
  }
  // A document and a patch of one id in one request would share a version,
  // which leaves no order between them.
  for (const auto& id : req.delete_ids) {
    if (ids.contains(id)) throw RequestError(fmt::format("id '{}' is both deleted and patched", id));
  }
  const FieldNameMap fieldMap(req);
  char idBuf[coerce::TEXT_BUF_SIZE];
  for (const auto& doc : req.docs) {
    auto id = docId(idValue(doc, fieldMap), idBuf);
    if (!id.empty() && ids.contains(id)) {
      throw RequestError(fmt::format("id '{}' is both indexed and patched", id));
    }
  }
}

// Indexes the request docs at `indices` (ascending request positions) into one
// inverter.  A document's own failure is reported through
// onFailure(docIndex, id, ErrorInfo&&); returning false rolls the doc back and
// continues, true stops the batch (all_or_none: the caller rolls back the whole
// request).  onSuccess(docIndex, id) reports an indexed doc.  The id views die
// with the call.  Segment-fatal failures propagate to the caller, which must
// discard the inverter.  Safe to run concurrently on distinct inverters.
template <class Indices, class OnFailure, class OnSuccess>
static void indexDocs(Inverter& inverter, const api::UpdateRequest& request, const FieldNameMap& fieldMap,
                      IdGenerator& idGenerator, const std::optional<source::SourceFilter>& requestFilter,
                      std::span<const std::string_view> requestRawDocs, uint64_t updateVersion,
                      std::span<const uint64_t> assignedIds,
                      const Indices& indices, OnFailure&& onFailure, OnSuccess&& onSuccess) {
  ObjectFields objectFields;
  using IdMode = api::SchemaDef::IdMode;
  const IdMode idMode = inverter.schema->idMode;
  char idBuf[coerce::TEXT_BUF_SIZE];
  char generatedBuf[IdGenerator::ENCODED_LEN];
  // An append-only collection takes no ids from the client: one is rejected or dropped.
  const bool appendOnly = inverter.schema->appendOnly;
  const bool dropIds = appendOnly && inverter.schema->appendOnlyDropIds;

  std::optional<SourceCapture> capture;
  uint8_t sourceFlags = 0;
  std::span<const std::string_view> rawDocs;
  if (inverter.schema->source.enabled) {
    capture.emplace(requestFilter ? *requestFilter : inverter.schema->source.filter);
    if (!fieldMap.identity()) sourceFlags |= source::kFlagMapped;
    if (requestRawDocs.size() == request.docs.size()) rawDocs = requestRawDocs;
  }

  for (int32_t docIndex : indices) {
    const auto& doc = request.docs[(size_t)docIndex];

    auto docMark = inverter.undoMark();
    inverter.startDoc();
    const IndexVal* id = idValue(doc, fieldMap);
    bool missingId = true;
    std::string_view generatedId;

    try {
      // A dropped id counts as absent everywhere below.
      if (dropIds) id = nullptr;
      // An array or map id throws its coercion error here.
      missingId = id == nullptr || !coerce::idText(*id, idBuf);
      if (appendOnly && !missingId) {
        throw DocumentError("Collection is append-only: documents may not carry an id");
      }
      if (missingId && idMode == IdMode::REQUIRE) {
        throw DocumentError("Document has no id; the collection's id_mode is REQUIRE", "missing_id");
      }
      if (missingId && idMode == IdMode::GENERATE) {
        generatedId = IdGenerator::encode(
          assignedIds.empty() ? idGenerator.next() : assignedIds[(size_t)docIndex], generatedBuf);
      }
      if (capture) {
        std::optional<std::string_view> raw;
        if (!rawDocs.empty()) raw = rawDocs[(size_t)docIndex];
        capture->add(inverter, doc, raw, missingId ? generatedId : docId(id, idBuf), updateVersion, sourceFlags);
      }
      if (dropIds) {
        objectFields.index(inverter, doc, WithoutId{fieldMap});
      } else {
        objectFields.index(inverter, doc, fieldMap);
      }
      if (!generatedId.empty()) inverter.indexGeneratedId(generatedId);

      inverter.finishDoc();
    } catch (const FileIOException&) {
      // A direct column/stored-fields write may have appended only a prefix.
      // The inverter must be discarded, not recovered as a document error.
      throw;
    } catch (const std::bad_alloc&) {
      // Output buffering can allocate after bytes have reached the file, so an
      // allocation failure has the same segment-fatal policy.
      throw;
    } catch (...) {
      if (inverter.failed()) throw;
      // Segment-fatal failures were rethrown above.  A document's own faults
      // announce themselves (DocumentError, RequestError from the handlers);
      // anything else is an engine fault, reported on the document it hit and
      // logged, while the document itself is rolled back like any other.
      ErrorInfo info = currentExceptionInfo(ErrorKind::INTERNAL);
      if (info.kind == ErrorKind::INTERNAL) {
        LOG_LIMITED(LOG_ERROR, "document {} (id '{}') failed to index: {}", docIndex, docId(id, idBuf),
                    info.message);
      }
      if (onFailure(docIndex, docId(id, idBuf), std::move(info))) return;

      // Undo this doc's id map mutations and mark the partially indexed doc as
      // deleted, then continue with the next doc.
      inverter.rollbackTo(docMark);
      inverter.deleteDoc(inverter.getDoc());
      continue;
    }

    onSuccess(docIndex, missingId ? generatedId : docId(id, idBuf));
  }
}


static void addDocError(ProtoUpdateMessage& msg, int32_t docIndex, std::string_view id, const ErrorInfo& info) {
  auto& err = msg.addError();
  err.id = luxir::api::build::arenaStr(msg.responseArena(), id);
  err.index = docIndex;
  err.error = luxir::api::build::arenaError(msg.responseArena(), info);
}


static void setFailureStatus(ProtoUpdateMessage& msg, size_t failed) {
  if (failed == 0) return;
  // ERROR only if nothing in the request had any effect.
  bool anySuccess = failed < msg.req->docs.size() || !msg.req->delete_ids.empty();
  msg.getResponse()->status = anySuccess ? ProtoUpdateMessage::ResponseStatus::PARTIAL
                                         : ProtoUpdateMessage::ResponseStatus::ERROR;
}


static void update(ProtoUpdateMessage& msg, Inverter& inverter, const Inverter::UndoMark& requestMark,
                   IdGenerator& idGenerator, const std::optional<source::SourceFilter>& requestFilter) {
  auto& request = *msg.req;
  const bool allOrNone = request.all_or_none;
  const bool returnIds = request.return_ids;
  const FieldNameMap fieldMap(request);

  // first docid this request's adds will use; needed for all_or_none rollback.
  const int32_t firstDoc = inverter.getMaxDoc();

  size_t failed = 0;
  bool aborted = false;
  indexDocs(inverter, request, fieldMap, idGenerator, requestFilter, msg.rawDocs, msg.updateVersion, {},
      std::views::iota(0, (int32_t)request.docs.size()),
      [&](int32_t docIndex, std::string_view id, ErrorInfo&& info) {
        failed++;
        auto* response = msg.getResponse();
        addDocError(msg, docIndex, id, info);
        if (!allOrNone) return false;
        // Undo the id map mutations of the whole request (including queued
        // delete_ids) and mark every doc it added as deleted.  Remaining docs
        // are not attempted.
        inverter.rollbackTo(requestMark);
        for (int32_t docid = firstDoc; docid <= inverter.getDoc(); docid++) {
          inverter.deleteDoc(docid);
        }
        msg.clearIds();
        response->status = ProtoUpdateMessage::ResponseStatus::ERROR;
        aborted = true;
        return true;
      },
      [&](int32_t, std::string_view id) {
        if (returnIds) msg.addId(id);
      });

  if (!aborted) setFailureStatus(msg, failed);
}


// Releases an inverter on all paths. If an exception escapes document-level
// recovery, the append-only segment may contain a partial value. Mark it
// failed and send it through the flush pipeline for commit accounting and
// cleanup, but never reuse or publish it. The message-level catch in
// processUpdateBody reports the error.
// On the success path, flushOnRelease (set once at the end of the batch)
// asks releaseInverter to flush the inverter to a segment if it has grown past
// its cap.
struct ReleaseGuard {
  IndexWriter& iw;
  Inverter& inverter;
  bool flushOnRelease = false;
  std::exception_ptr failure = nullptr;
  ~ReleaseGuard() {
    if (failure != nullptr) {
      inverter.fail(failure);
      iw.releaseInverter(inverter, true);
      return;
    }
    iw.releaseInverter(inverter, flushOnRelease);
  }
};


// Counts the messages inside handle() so concurrent large messages share the
// arena instead of each splitting to its full width.
struct InHandle {
  std::atomic<int32_t>& count;
  int32_t value;
  explicit InHandle(std::atomic<int32_t>& c) : count(c), value(c.fetch_add(1) + 1) {}
  ~InHandle() { count.fetch_sub(1); }
};


// The overwrite key IdHandler will index for this doc's id, or nullopt when the
// doc has no id or its id is rejected (the doc then fails on its own, or gets a
// generated id that collides with nothing).  Rendered or hashed keys are kept
// alive in `owned`; others view the request.
static std::optional<std::string_view> overwriteKey(const api::Map& doc, const FieldNameMap& fieldMap,
                                                    const FieldType& idType, std::deque<std::string>& owned) {
  char buf[coerce::TEXT_BUF_SIZE];
  std::string_view id = docId(idValue(doc, fieldMap), buf);
  if (id.empty()) return std::nullopt;
  PackedTerm::TermBuffer scratch;
  auto fitted = PackedTerm::fitTerm(idType.longTerms, id, scratch);
  if (!fitted) return std::nullopt;
  // The key may view buf or scratch, so keep a copy.
  return owned.emplace_back(*fitted);
}


// Assigns every doc to one of nChunks chunks, each an ascending list of request
// positions.  Chunks are contiguous ranges, except that every doc sharing an id
// joins the chunk of that id's first occurrence.  All docs of one request share
// one updateVersion, and a cross-inverter overwrite delete only supersedes
// STRICTLY lower versions, so two copies of an id in different inverters would
// both stay live.  In one inverter IdHandler resolves them in request order
// exactly as the unsplit path does, including a failed later copy leaving the
// earlier one in place.
static std::vector<std::vector<int32_t>> partitionDocs(const api::UpdateRequest& request,
                                                       const FieldNameMap& fieldMap, const Schema& schema,
                                                       int32_t nChunks) {
  const int32_t nDocs = (int32_t)request.docs.size();
  const int32_t chunkSize = (nDocs + nChunks - 1) / nChunks;
  std::vector<std::vector<int32_t>> chunks((size_t)nChunks);
  for (auto& chunk : chunks) chunk.reserve((size_t)chunkSize);

  // Append-only ids are rejected or dropped, so none overwrites another.
  const FieldType* idType = schema.appendOnly ? nullptr : schema.getFieldTypePtr("id");
  if (idType == nullptr) {
    for (int32_t i = 0; i < nDocs; i++) chunks[(size_t)(i / chunkSize)].push_back(i);
    return chunks;
  }

  std::deque<std::string> owned;
  boost::unordered_flat_map<std::string_view, int32_t> chunkOfId;
  chunkOfId.reserve((size_t)nDocs);
  for (int32_t i = 0; i < nDocs; i++) {
    int32_t chunk = i / chunkSize;
    if (auto key = overwriteKey(request.docs[(size_t)i], fieldMap, *idType, owned)) {
      chunk = chunkOfId.try_emplace(*key, chunk).first->second;
    }
    chunks[(size_t)chunk].push_back(i);
  }
  return chunks;
}


// Ids for the documents that will need a generated one, taken in request order
// so that id order stays request order however the chunks run.  Empty unless the
// collection generates ids.
static std::vector<uint64_t> assignIds(const api::UpdateRequest& request, const FieldNameMap& fieldMap,
                                       const Schema& schema, IdGenerator& idGenerator) {
  std::vector<uint64_t> ids;
  if (schema.idMode != api::SchemaDef::IdMode::GENERATE) return ids;
  ids.resize(request.docs.size());
  char buf[coerce::TEXT_BUF_SIZE];
  // An append-only drop_ids document is indexed as if it carried no id.
  const bool dropIds = schema.appendOnly && schema.appendOnlyDropIds;
  for (size_t i = 0; i < ids.size(); i++) {
    // A rejected id leaves its number unused; the document fails on its own.
    if (dropIds || docId(idValue(request.docs[i], fieldMap), buf).empty()) ids[i] = idGenerator.next();
  }
  return ids;
}


// Indexes one message across nChunks inverters in parallel.  Per-doc outcomes are
// buffered per chunk (the response arena is not thread safe) and folded into the
// response in request order afterwards, so errors, ids and status read as the
// single-inverter path would produce them.
static void updateSplit(ProtoUpdateMessage& msg, IndexWriter& iw, const std::shared_ptr<Schema>& schema,
                        const std::optional<source::SourceFilter>& requestFilter, int32_t nChunks) {
  const auto& request = *msg.req;
  const FieldNameMap fieldMap(request);
  auto chunkDocs = partitionDocs(request, fieldMap, *schema, nChunks);
  auto assignedIds = assignIds(request, fieldMap, *schema, iw.idGenerator);

  struct DocFailure {
    int32_t docIndex;
    std::string id;
    ErrorInfo info;
  };
  std::vector<std::vector<DocFailure>> failures((size_t)nChunks);
  // Each slot is written by one chunk only.
  std::vector<uint8_t> indexed(request.docs.size(), 0);
  std::vector<std::string> ids(request.return_ids ? request.docs.size() : 0);

  std::vector<std::optional<ReleaseGuard>> guards((size_t)nChunks);
  // Where each chunk's part of the request starts, to roll it back.
  std::vector<Inverter::UndoMark> marks((size_t)nChunks);
  std::vector<int32_t> firstDocs((size_t)nChunks);
  for (int32_t c = 0; c < nChunks; c++) {
    Inverter& inverter = iw.obtainInverter(msg.updateVersion, schema);
    guards[(size_t)c].emplace(iw, inverter);
    marks[(size_t)c] = inverter.undoMark();
    firstDocs[(size_t)c] = inverter.getMaxDoc();
    inverter.splitVersion = msg.updateVersion;
    // As in handle(): append-only takes no client ids, so nothing is looked up.
    inverter.overwrite = !inverter.schema->appendOnly;
    inverter.coerceContext.dateMathNowEpochMillis = msg.dateMathNowEpochMillis;
    if (!Inverter::rowsFit((uint64_t)inverter.getMaxDoc(), chunkDocs[(size_t)c].size())) {
      guards[(size_t)c]->flushOnRelease = true;
      throw DocumentError("Update exceeds the root row limit in the current buffer");
    }
  }

  // delete_ids go to the first chunk's inverter.  They delete versions below this
  // message's, so a doc re-added under a deleted id in any chunk survives, as in
  // the single-inverter path.
  {
    Inverter& first = guards[0]->inverter;
    auto requestMark = first.undoMark();
    try {
      for (const auto& id : request.delete_ids) {
        first.deleteId(id, msg.updateVersion);
      }
    } catch (const DocumentError&) {
      first.rollbackTo(requestMark);
      throw;
    } catch (...) {
      guards[0]->failure = std::current_exception();
      throw;
    }
  }

  // Isolated so a worker waiting here only runs this message's chunks, never an
  // unrelated flow-graph task (a commit or flush body) that could wait on this
  // message in turn.  A segment-fatal failure in one chunk fails only that chunk's
  // inverter; parallel_for cancels unstarted chunks and rethrows it here once the
  // running ones finish.  The request then reports an error, so the other chunks
  // are rolled back as all_or_none rolls back a request: their inverters may hold
  // acknowledged updates of earlier requests and go back to the pool.
  try {
    oneapi::tbb::this_task_arena::isolate([&] {
      oneapi::tbb::parallel_for(
          oneapi::tbb::blocked_range<int32_t>(0, nChunks, 1),
          [&](const oneapi::tbb::blocked_range<int32_t>& range) {
            for (int32_t c = range.begin(); c != range.end(); c++) {
              ReleaseGuard& guard = *guards[(size_t)c];
              auto& chunkFailures = failures[(size_t)c];
              try {
                indexDocs(guard.inverter, request, fieldMap, iw.idGenerator, requestFilter, msg.rawDocs,
                    msg.updateVersion, assignedIds, chunkDocs[(size_t)c],
                    [&](int32_t docIndex, std::string_view id, ErrorInfo&& info) {
                      chunkFailures.push_back({docIndex, std::string(id), std::move(info)});
                      return false;
                    },
                    [&](int32_t docIndex, std::string_view id) {
                      indexed[(size_t)docIndex] = 1;
                      if (!ids.empty()) ids[(size_t)docIndex] = id;
                    });
                // See the end-of-batch flush check in handle().
                guard.flushOnRelease = guard.inverter.shouldFlush(iw.perInverterRamBytes, iw.perInverterMaxDocs);
              } catch (...) {
                guard.failure = std::current_exception();
                throw;
              }
            }
          },
          oneapi::tbb::simple_partitioner());
    });
  } catch (...) {
    for (int32_t c = 0; c < nChunks; c++) {
      ReleaseGuard& guard = *guards[(size_t)c];
      if (guard.failure != nullptr) continue;
      try {
        guard.inverter.rollbackTo(marks[(size_t)c]);
        for (int32_t docid = firstDocs[(size_t)c]; docid <= guard.inverter.getDoc(); docid++) {
          guard.inverter.deleteDoc(docid);
        }
      } catch (...) {
        guard.failure = std::current_exception();
      }
    }
    throw;
  }

  std::vector<DocFailure> allFailures;
  for (auto& chunk : failures) {
    std::move(chunk.begin(), chunk.end(), std::back_inserter(allFailures));
  }
  std::ranges::sort(allFailures, {}, &DocFailure::docIndex);
  for (const auto& failure : allFailures) {
    addDocError(msg, failure.docIndex, failure.id, failure.info);
  }
  for (size_t i = 0; i < ids.size(); i++) {
    if (indexed[i]) msg.addId(ids[i]);
  }
  setFailureStatus(msg, allFailures.size());
}


// Chunks to split this message into; 1 keeps it in a single inverter.
static int32_t splitChunks(const IndexWriter& iw, const ProtoUpdateMessage& msg, int32_t inHandle) {
  const auto& request = *msg.req;
  // all_or_none needs one undo scope to roll the whole request back.
  if (msg.preBatched || request.all_or_none || iw.parallelUpdateChunkDocs == 0) return 1;
  size_t byDocs = request.docs.size() / iw.parallelUpdateChunkDocs;
  if (byDocs < 2) return 1;
  int32_t width = oneapi::tbb::this_task_arena::max_concurrency();
  int32_t share = std::max(1, width / std::max(1, inHandle));
  return (int32_t)std::min<size_t>({byDocs, (size_t)share, (size_t)std::max(1, iw.parallelUpdateMaxChunks)});
}


void ProtoUpdateMessage::track(LuxirNode& node, InflightTransport transport) {
  char operation[InflightRegistry::kOperationBytes];
  snprintf(operation, sizeof(operation), "docs=%zu deletes=%zu%s", req->docs.size(), req->delete_ids.size(),
           req->commit ? " commit" : "");
  inflight = node.inflight().track({.tenant = target.tenant, .collection = target.name, .requestId = req->request_id,
                                    .operation = operation, .kind = InflightKind::UPDATE, .transport = transport,
                                    .phase = InflightPhase::QUEUED});
}

void ProtoUpdateMessage::handle(IndexWriter& iw) {
  inflight.phase(InflightPhase::RUNNING);
  Signal::emit("protoUpdateHandle", this);
  // Counts the batch for the node and its collection as it leaves, however
  // it leaves. A message with no documents and no delete ids (a commit-only
  // message) is not a batch; its commit counts under the COMMIT stage.
  struct Count {
    ProtoUpdateMessage& msg;
    Metrics& node;
    CollectionMetrics& collection;
    const std::string& collectionName;
    bool active = !msg.req->docs.empty() || !msg.req->delete_ids.empty() || !msg.req->patches.empty();
    int exceptions = std::uncaught_exceptions();
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    Count(ProtoUpdateMessage& msg, Metrics& node, CollectionMetrics& collection, const std::string& collectionName)
        : msg(msg), node(node), collection(collection), collectionName(collectionName) {
      if (active) node.start(metricActivity(MetricStage::INDEX_BATCH));
    }
    ~Count() {
      if (!active) return;
      const auto& req = *msg.req;
      // The batch failed when nothing in it applied; a partial batch's
      // rejections count per document.
      bool failed = std::uncaught_exceptions() > exceptions || msg.metricFailed();
      auto outcome = failed ? MetricOutcome::ERROR : MetricOutcome::OK;
      auto nanos = nanosSince(start);
      auto errors = msg.docErrors();
      uint64_t rejected = failed ? req.docs.size() : errors.size();
      uint64_t accepted = req.docs.size() - rejected;
      uint64_t deleteIds = failed ? 0 : req.delete_ids.size();
      node.complete(metricActivity(MetricStage::INDEX_BATCH), outcome, nanos);
      node.add(MetricCounter::DOCUMENTS_ACCEPTED, accepted);
      node.add(MetricCounter::DOCUMENTS_REJECTED, rejected);
      node.add(MetricCounter::DELETE_IDS_ACCEPTED, deleteIds);
      for (const auto& error : errors) {
        node.documentError(error.error ? (ErrorKind)error.error->kind : ErrorKind::UNKNOWN);
      }
      collection.batch(outcome, nanos, accepted, rejected, deleteIds);
      if (rejected) {
        std::string_view code, message;
        for (const auto& error : errors) {
          if (error.error) {
            code = error.error->code;
            message = error.error->message;
            break;
          }
        }
        LOG_LIMITED(LOG_WARN, "index batch for '{}' rejected {} of {} documents (first: {} {})", collectionName,
                    rejected, req.docs.size(), code, message);
      }
      if (logs::slow(logs::settings().slowIndexMs, nanos)) {
        LOG_INFO("slow index batch: collection='{}' took={:.0f}ms docs={} accepted={} rejected={} delete_ids={}",
                 collectionName, logs::millis(nanos), req.docs.size(), accepted, rejected, req.delete_ids.size());
      }
    }
  } count{*this, *iw.metrics, *iw.collectionMetrics, iw.logName};
  validateFieldMap(*req);
  std::optional<source::SourceFilter> requestFilter;
  if (!req->source_includes.empty() || !req->source_excludes.empty()) {
    try {
      requestFilter.emplace(req->source_includes, req->source_excludes);
    } catch (const std::invalid_argument& e) {
      throw RequestError(e.what());
    }
  }
  validatePatches(*req, *schema);
  // Resolved here, beside other messages, rather than in the serial commit.
  if (!req->patches.empty()) iw.speculatePatches(*this);

  // Check if we need an inverter for either deletes or adds
  bool needInverter = !req->delete_ids.empty() || !req->docs.empty();

  if (!needInverter) {
    return;
  }

  if (!req->delete_ids.empty() && (this->schema ? this->schema : iw.getSchema())->appendOnly) {
    throw RequestError("Collection is append-only: delete_ids are not accepted");
  }

  InHandle inHandle(iw.updatesInHandle);
  if (int32_t nChunks = splitChunks(iw, *this, inHandle.value); nChunks > 1) {
    // One schema for every chunk's inverter.
    updateSplit(*this, iw, this->schema ? this->schema : iw.getSchema(), requestFilter, nChunks);
    return;
  }

  Inverter& inverter = iw.obtainInverter(this->updateVersion, this->schema);
  ReleaseGuard releaseGuard{iw, inverter};
  // A document with an id replaces the live document with that id. Generated
  // ids skip this (Inverter::indexGeneratedId): they are new by construction.
  // Append-only takes no client ids, so nothing is ever looked up.
  inverter.overwrite = !inverter.schema->appendOnly;
  inverter.coerceContext.dateMathNowEpochMillis = dateMathNowEpochMillis;

  // Captured before deletes are queued so an all_or_none failure rolls them back too.
  auto requestMark = inverter.undoMark();

  // Delete validation is recoverable and has no partial postings to discard.
  // Roll back this request's queued ids on rejection, preserving documents
  // already accumulated by earlier messages in the same inverter.
  try {
    if (!Inverter::rowsFit((uint64_t)inverter.getMaxDoc(), req->docs.size())) {
      releaseGuard.flushOnRelease = true;
      throw DocumentError("Update exceeds the root row limit in the current buffer");
    }
    // Process deletes before adds (shouldn't matter since we just queue deletes)
    if (!req->delete_ids.empty()) {
      for (const auto& id : req->delete_ids) {
        inverter.deleteId(id, this->updateVersion);
      }
    }
  } catch (const DocumentError&) {
    inverter.rollbackTo(requestMark);
    throw;
  } catch (...) {
    releaseGuard.failure = std::current_exception();
    throw;
  }

  try {
    // Process document additions
    if (!req->docs.empty()) {
      update(*this, inverter, requestMark, iw.idGenerator, requestFilter);
    }

    // Size-based auto-flush is checked ONCE here, at the end of the batch - never
    // mid-request.  The docs this message put in one inverter stay in it, which
    // keeps within-request id overwrites correct: IdHandler resolves a repeated id
    // in memory by directly deleting the superseded doc.  Splitting the copies of an
    // id across a mid-flush segment boundary (or across inverters) would break that -
    // every doc in one message shares one updateVersion, and a cross-segment overwrite
    // delete only supersedes docs with a STRICTLY lower version (finishCommitBody
    // gates on seg.minVersion < maxDeleteVersion), so a duplicate id straddling the
    // split could not delete its earlier, same-version copy and both would stay live.
    // (A large message split across inverters by updateSplit keeps every copy of an
    // id in one chunk for this reason.)  The cost: a single message larger than the
    // cap is not bounded here (bound those with a max-message-size reject - separate
    // follow-up).  A non-stop stream is byte-batched into many messages that
    // accumulate in one reused idle inverter, so the per-message check still bounds
    // the streaming OOM this feature targets.
    releaseGuard.flushOnRelease = inverter.shouldFlush(iw.perInverterRamBytes, iw.perInverterMaxDocs);
  } catch (...) {
    releaseGuard.failure = std::current_exception();
    throw;
  }
}


// Runs in this message's commit, which indexes its patched documents, with
// the inverter already at this message's update version.
void ProtoUpdateMessage::indexPatchedDocs(IndexWriter& iw, Inverter& inverter) {
  unused(iw);
  const FieldNameMap fieldMap(*req);
  ObjectFields objectFields;
  const bool keepSource = inverter.schema->source.enabled;
  std::pmr::monotonic_buffer_resource arena;
  for (const auto& doc : patchedDocs) {
    auto fail = [&](const std::string& message) {
      for (uint32_t index : doc.patchIndexes) {
        auto& outcome = patchOutcomes[index];
        outcome.status = luxir::api::PatchResult::Status::ERROR;
        outcome.version = 0;
        outcome.error = message;
      }
    };
    if (doc.deleted) {
      inverter.deleteId(doc.id, updateVersion);
      continue;
    }
    arena.release();
    luxir::api::Map map;
    std::string err;
    if (!luxir::api::read_json(map, doc.body, arena, &err)) {
      fail("the patched document does not parse: " + err);
      continue;
    }
    auto mark = inverter.undoMark();
    inverter.startDoc();
    try {
      if (keepSource) {
        // The collection's includes and excludes apply as they do to an ingested document.
        const auto& filter = inverter.schema->source.filter;
        if (filter.empty()) {
          inverter.addSource(doc.id, doc.body, updateVersion, source::kFlagMinifiedJson);
        } else {
          std::string filtered;
          if (!filter.filterJson(doc.body, filtered)) throw std::runtime_error("the patched document's source cannot be filtered");
          inverter.addSource(doc.id, filtered, updateVersion, source::kFlagMinifiedJson | source::kFlagFiltered);
        }
      }
      objectFields.index(inverter, map, fieldMap);
      inverter.finishDoc();
    } catch (const FileIOException&) {
      throw;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (...) {
      if (inverter.failed()) throw;
      // The patched document does not index: the current one stays.
      ErrorInfo info = currentExceptionInfo(ErrorKind::INTERNAL);
      inverter.rollbackTo(mark);
      inverter.deleteDoc(inverter.getDoc());
      fail(info.message);
    }
  }
}


std::shared_ptr<ProtoUpdateMessage::Completion> ProtoUpdateMessage::takeCompletion(LuxirNode& node) {
  inflight.release();
  auto completed = std::make_shared<Completion>();
  if (resultingCommit && req->commit && !result.errored()) {
    auto options = CommitWaits::Options::from(*req->commit);
    if (options) {
      auto collection = target.name.empty() ? LuxirNode::target({}, req->collection) : target;
      completed->wait = node.getCommitWaits().preparePublication(std::move(collection), *resultingCommit, options);
    }
  }
  completed->response = *finishResponse();
  auto errors = completed->response.errors;
  auto* copiedErrors = api::build::allocArray(completed->response.errors, errors.size(), *mr_);
  std::copy(errors.begin(), errors.end(), copiedErrors);
  auto ids = completed->response.ids;
  auto* copiedIds = api::build::allocArray(completed->response.ids, ids.size(), *mr_);
  std::copy(ids.begin(), ids.end(), copiedIds);
  completed->commit = resultingCommit;
  completed->arena = std::move(mr_);
  req = nullptr;
  return completed;
}

void ProtoUpdateMessage::Completion::await(LuxirNode& node,
    std::function<void(std::shared_ptr<Completion>)> delivery, std::stop_token stop) {
  auto self = shared_from_this();
  if (!wait) { delivery(std::move(self)); return; }
  auto& waits = node.getCommitWaits();
  waits.awaitPublication(std::move(*wait), stop,
      [self, delivery = std::move(delivery)](CommitWaits::PublicationResult result) {
        result.apply(self->response);
        delivery(self);
      });
}

} // namespace luxir
