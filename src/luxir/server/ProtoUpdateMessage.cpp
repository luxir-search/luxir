// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/util/proto.h"
#include "ProtoUpdateMessage.h"
#include "LuxirNode.h"
#include "CommitWaits.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/index/ObjectFields.h"
#include "luxir/schema/Schema.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/source/SourceFilter.h"
#include "luxir/source/SourceJson.h"

#include <boost/unordered/unordered_flat_map.hpp>
#include <memory_resource>
#include <cstdio>
#include <new>
#include <optional>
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

class SourceCapture {
  const source::SourceFilter* filter;
  std::string json;
  std::string filteredJson;
  std::vector<std::byte> bytes;
  std::pmr::monotonic_buffer_resource arena;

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
      const api::Map* kept = &doc;
      api::Map filtered;
      if (filter) {
        arena.release();
        filtered = filter->filterMap(doc, arena);
        kept = &filtered;
      }
      bytes.clear();
      if (!api::encode(*kept, bytes)) throw std::runtime_error("failed to serialize document source");
      body = std::string_view((const char*)bytes.data(), bytes.size());
      flags |= source::kFlagProtoMap;
    }
    inverter.addSource(id, body, version, flags);
  }
};

static void update(ProtoUpdateMessage& msg, Inverter& inverter, const Inverter::UndoMark& requestMark,
                   IdGenerator& idGenerator, const std::optional<source::SourceFilter>& requestFilter) {
  auto& request = *msg.req;
  const bool allOrNone = request.all_or_none;
  const bool returnIds = request.return_ids;
  const FieldNameMap fieldMap(request);
  ObjectFields objectFields;
  using IdMode = api::SchemaDef::IdMode;
  const IdMode idMode = inverter.schema->idMode;
  char idBuf[coerce::TEXT_BUF_SIZE];
  char generatedBuf[IdGenerator::ENCODED_LEN];

  // first docid this request's adds will use; needed for all_or_none rollback.
  const int32_t firstDoc = inverter.getMaxDoc();

  std::optional<SourceCapture> capture;
  uint8_t sourceFlags = 0;
  std::span<const std::string_view> rawDocs;
  if (inverter.schema->source.enabled) {
    capture.emplace(requestFilter ? *requestFilter : inverter.schema->source.filter);
    if (!fieldMap.identity()) sourceFlags |= source::kFlagMapped;
    if (msg.rawDocs.size() == request.docs.size()) rawDocs = msg.rawDocs;
  }

  int32_t failed = 0;
  int32_t docIndex = -1;
  for (const auto &doc : request.docs) {
    docIndex++;

    auto docMark = inverter.undoMark();
    inverter.startDoc();
    const IndexVal* id = idValue(doc, fieldMap);
    bool missingId = true;
    std::string_view generatedId;

    try {
      // An array or map id throws its coercion error here.
      missingId = id == nullptr || !coerce::idText(*id, idBuf);
      if (missingId && idMode == IdMode::REQUIRE) {
        throw DocumentError("Document has no id; the collection's id_mode is REQUIRE", "missing_id");
      }
      if (missingId && idMode == IdMode::GENERATE) generatedId = IdGenerator::encode(idGenerator.next(), generatedBuf);
      if (capture) {
        std::optional<std::string_view> raw;
        if (!rawDocs.empty()) raw = rawDocs[(size_t)docIndex];
        capture->add(inverter, doc, raw, missingId ? generatedId : docId(id, idBuf), msg.updateVersion, sourceFlags);
      }
      objectFields.index(inverter, doc, fieldMap);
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
      // Segment-fatal failures were rethrown above.  A document's own faults
      // announce themselves (DocumentError, RequestError from the handlers);
      // anything else is an engine fault, reported on the document it hit and
      // logged, while the document itself is rolled back like any other.
      failed++;
      ErrorInfo info = currentExceptionInfo(ErrorKind::INTERNAL);
      if (info.kind == ErrorKind::INTERNAL) {
        LOG_LIMITED(LOG_ERROR, "document {} (id '{}') failed to index: {}", docIndex, docId(id, idBuf),
                    info.message);
      }
      auto* response = msg.getResponse();
      auto& err = msg.addError();
      err.id = luxir::api::build::arenaStr(msg.responseArena(), docId(id, idBuf));
      err.index = docIndex;
      err.error = luxir::api::build::arenaError(msg.responseArena(), info);

      if (allOrNone) {
        // Undo the id map mutations of the whole request (including queued
        // delete_ids) and mark every doc it added as deleted.  Remaining docs
        // are not attempted.
        inverter.rollbackTo(requestMark);
        for (int32_t docid = firstDoc; docid <= inverter.getDoc(); docid++) {
          inverter.deleteDoc(docid);
        }
        msg.clearIds();
        response->status = ProtoUpdateMessage::ResponseStatus::ERROR;
        return;
      }

      // Undo this doc's id map mutations and mark the partially indexed doc as
      // deleted, then continue with the next doc.
      inverter.rollbackTo(docMark);
      inverter.deleteDoc(inverter.getDoc());
      continue;
    }

    if (returnIds) {
      msg.addId(missingId ? generatedId : docId(id, idBuf));
    }
  }

  if (failed > 0) {
    // ERROR only if nothing in the request had any effect.
    bool anySuccess = failed < (int32_t)request.docs.size() || !request.delete_ids.empty();
    msg.getResponse()->status = anySuccess ? ProtoUpdateMessage::ResponseStatus::PARTIAL
                                           : ProtoUpdateMessage::ResponseStatus::ERROR;
  }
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
  // Counts the batch for the node and its collection as it leaves, however
  // it leaves. A message with no documents and no delete ids (a commit-only
  // message) is not a batch; its commit counts under the COMMIT stage.
  struct Count {
    ProtoUpdateMessage& msg;
    Metrics& node;
    CollectionMetrics& collection;
    const std::string& collectionName;
    bool active = !msg.req->docs.empty() || !msg.req->delete_ids.empty();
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

  // Check if we need an inverter for either deletes or adds
  bool needInverter = !req->delete_ids.empty() || !req->docs.empty();

  if (!needInverter) {
    return;
  }

  Inverter& inverter = iw.obtainInverter(this->updateVersion, this->schema);
  // A document with an id replaces the live document with that id. Generated
  // ids skip this (Inverter::indexGeneratedId): they are new by construction.
  inverter.overwrite = true;
  inverter.coerceContext.dateMathNowEpochMillis = dateMathNowEpochMillis;

  // Captured before deletes are queued so an all_or_none failure rolls them back too.
  auto requestMark = inverter.undoMark();

  // Releases the inverter on all paths. If an exception escapes document-level
  // recovery, the append-only segment may contain a partial value. Mark it
  // failed and send it through the flush pipeline for commit accounting and
  // cleanup, but never reuse or publish it. The message-level catch in
  // processUpdateBody reports the error.
  // On the success path, flushOnRelease (set once at the end of the batch below)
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
  } releaseGuard{iw, inverter};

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
    // mid-request.  A whole update message stays in a single inverter, which keeps
    // within-request id overwrites correct: IdHandler resolves a repeated id in
    // memory by directly deleting the superseded doc.  Splitting a request across a
    // mid-flush segment boundary would break that - every doc in one message shares
    // one updateVersion, and a cross-segment overwrite delete only supersedes docs
    // with a STRICTLY lower version (finishCommitBody gates on
    // seg.minVersion < maxDeleteVersion), so a duplicate id straddling the split
    // could not delete its earlier, same-version copy and both would stay live.
    // Keeping the request whole avoids that.  The cost: a single message larger than
    // the cap is not bounded here (bound those with a max-message-size reject -
    // separate follow-up).  A non-stop stream is byte-batched into many messages that
    // accumulate in one reused idle inverter, so the per-message check still bounds
    // the streaming OOM this feature targets.
    releaseGuard.flushOnRelease = inverter.shouldFlush(iw.perInverterRamBytes, iw.perInverterMaxDocs);
  } catch (...) {
    releaseGuard.failure = std::current_exception();
    throw;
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
