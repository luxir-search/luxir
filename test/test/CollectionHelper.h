// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "DurableIndexInfo.h"
#include "TestUtils.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/schema/Schema.h"
#include "luxir/server/ProtoUpdateMessage.h"
#include "luxir/search/SearchEngine.h"
#include "luxir/api/build.h"
#include "luxir/api/padded_input.h"
#include "LocalReq.h"
#include <functional>
#include <future>
#include <initializer_list>
#include <memory_resource>
#include <optional>

#include "luxir/util/thread.h"

namespace luxir::test {

namespace build = luxir::api::build;

// Owning result of a blocking update. The wire response is NON-OWNING (backed by the
// message's arena, which dies with the message), so the blocking done() EXTRACTS owning
// copies of everything a test might read after the call returns.
struct IndexResult {
  using Status = luxir::api::UpdateResponse_::Status;
  struct Error {
    std::string id;
    std::string error_message;
    int32_t index = 0;
    std::string code;
  };

  uint64_t updateVersion = 0;
  uint64_t writerEpoch = 0;
  std::optional<CommitId> commit;
  bool success = false;  // false if the message errored or the response status is ERROR
  Status status = Status::UNKNOWN;
  std::string error_message;          // message-level error, if any
  std::string error_code;             // its stable code
  ErrorKind error_kind = ErrorKind::UNKNOWN;
  int64_t total_errors = 0;
  std::vector<std::string> ids;       // returned ids (return_ids requests)
  std::vector<Error> errors;          // per-doc errors
};

class CollectionHelper {
private:
  std::shared_ptr<Collection> collection_;
  LuxirNode* node_;

  // Extract owning copies of the (non-owning) response into the result; called from done(),
  // where the message (and its response arena) are still alive.
  static void fillResult(ProtoUpdateMessage& msg, IndexResult& out) {
    auto* rsp = msg.finishResponse();
    out.updateVersion = rsp->update_version;
    out.writerEpoch = rsp->writer_epoch;
    if (!rsp->commit.empty()) out.commit = CommitId::parse(rsp->commit);
    out.status = rsp->status;
    out.error_message.clear();
    out.error_code.clear();
    out.error_kind = ErrorKind::UNKNOWN;
    if (rsp->error) {
      out.error_message = std::string(rsp->error->message);
      out.error_code = std::string(rsp->error->code);
      out.error_kind = (ErrorKind)rsp->error->kind;
    }
    out.total_errors = rsp->total_errors;
    out.success = !msg.result.errored() && rsp->status != IndexResult::Status::ERROR;
    out.ids.clear();
    out.ids.reserve(rsp->ids.size());
    for (auto id : rsp->ids) out.ids.emplace_back(id);
    out.errors.clear();
    out.errors.reserve(rsp->errors.size());
    for (const auto& e : rsp->errors) {
      out.errors.push_back({std::string(e.id), e.error ? std::string(e.error->message) : std::string(),
                            e.index, e.error ? std::string(e.error->code) : std::string()});
    }
  }

  // Run a fully-built (arena-backed) concrete UpdateRequest synchronously. `request` and its
  // backing arena must outlive this call (they do: the caller holds them on the stack).
  IndexResult runSync(const luxir::api::UpdateRequest& request, std::optional<int64_t> dateMathNow = std::nullopt) {
    auto writer = collection().getShard()->getIndexWriter();

    class BlockingProtoUpdateMessage : public ProtoUpdateMessage {
    public:
      Blocker blocker;
      IndexResult* out;
      BlockingProtoUpdateMessage(const RequestProto* req, IndexResult* out, std::optional<int64_t> dateMathNow)
        : ProtoUpdateMessage(req, dateMathNow), out(out) {}
      void done(IndexWriter& iw) override {
        unused(iw);
        fillResult(*this, *out);
        blocker.notify();
      }
    };

    IndexResult result;
    BlockingProtoUpdateMessage msg(&request, &result, dateMathNow);
    bool ok = writer->submitUpdate(&msg);
    assert(ok);
    unused(ok);
    msg.blocker.wait();
    return result;
  }

public:
  // Convert a Doc to a concrete (non-owning) Map, building all nested data into `mr` (which
  // must outlive any use of the resulting Map). The FieldVal arms map to Val variant arms.
  static void convertDocToProto(const Doc& doc, luxir::api::Map& map, std::pmr::memory_resource& mr) {
    using namespace luxir::api;
    using Pair = std::pair<std::string_view, ::hpp_proto::indirect_view<Val>>;
    Pair* fields = build::allocArray(map.fields, doc.size(), mr);
    std::size_t fi = 0;
    for (const auto& nv : doc) {
      Val* val = (Val*)mr.allocate(sizeof(Val), alignof(Val));
      new (val) Val();
      std::visit(overloaded{
        [&](bool v) { val->kind = v; },
        [&](int64_t v) { val->kind = v; },
        [&](float v) { val->kind = v; },
        [&](double v) { val->kind = v; },
        [&](const std::string& v) { val->kind = build::arenaStr(mr, v); },
        [&](const std::vector<bool>& v) {
          auto* a = build::allocArray(val->kind.emplace<ArrVal>().v, v.size(), mr);
          for (size_t i = 0; i < v.size(); i++) a[i].kind = (bool)v[i];
        },
        [&](const std::vector<int64_t>& v) {
          auto& arr = val->kind.emplace<ArrInt>();
          int64_t* a = build::allocArray(arr.v, v.size(), mr);
          std::copy(v.begin(), v.end(), a);
        },
        [&](const std::vector<float>& v) {
          // vector<float> is a single dense VECTOR field value in test inputs.
          auto& vec = val->kind.emplace<Vector>();
          auto& f32 = vec.f32.emplace();
          float* a = build::allocArray(f32.v, v.size(), mr);
          std::copy(v.begin(), v.end(), a);
        },
        [&](const std::vector<double>& v) {
          auto& arr = val->kind.emplace<ArrDouble>();
          double* a = build::allocArray(arr.v, v.size(), mr);
          std::copy(v.begin(), v.end(), a);
        },
        [&](const std::vector<std::string>& v) {
          auto& arr = val->kind.emplace<ArrStr>();
          std::string_view* a = build::allocArray(arr.v, v.size(), mr);
          for (std::size_t i = 0; i < v.size(); i++) a[i] = build::arenaStr(mr, v[i]);
        },
        [&](const std::vector<std::vector<float>>& v) {
          auto& arr = val->kind.emplace<ArrVector>();
          Vector* a = build::allocArray(arr.v, v.size(), mr);
          for (std::size_t i = 0; i < v.size(); i++) {
            auto& f32 = a[i].f32.emplace();
            float* fa = build::allocArray(f32.v, v[i].size(), mr);
            std::copy(v[i].begin(), v[i].end(), fa);
          }
        },
        [&](const std::vector<std::vector<double>>& v) {
          // A list of double arrays, the multi-valued GEO_POINT form.
          auto& arr = val->kind.emplace<ArrVal>();
          Val* a = build::allocArray(arr.v, v.size(), mr);
          for (std::size_t i = 0; i < v.size(); i++) {
            double* da = build::allocArray(a[i].kind.emplace<ArrDouble>().v, v[i].size(), mr);
            std::copy(v[i].begin(), v[i].end(), da);
          }
        }
      }, nv.val);
      fields[fi++] = Pair{build::arenaStr(mr, nv.name), {val}};
    }
  }

  // Fluent builder for a concrete UpdateRequest, for cases the convenience methods don't
  // cover (all_or_none, return_ids, mixed adds + deletes). Owns its build arena, so it must
  // outlive the submit() call (it does: callers keep it on the stack). Build, then pass to
  // submit(). All nested doc/id data is copied into the builder's arena.
  class UpdateBuilder {
    std::pmr::monotonic_buffer_resource mr_;
    build::SpanBuilder<luxir::api::Map> docs_{mr_};
    build::SpanBuilder<std::string_view> deleteIds_{mr_};
    luxir::api::UpdateRequest request_;

  public:
    UpdateBuilder& add(const Doc& doc) {
      convertDocToProto(doc, docs_.emplace_back(), mr_);
      return *this;
    }
    template <typename Fill>
    UpdateBuilder& addRaw(Fill&& fill) {
      fill(docs_.emplace_back(), mr_);
      return *this;
    }
    UpdateBuilder& remove(std::string_view id) {
      deleteIds_.push_back(build::arenaStr(mr_, id));
      return *this;
    }
    UpdateBuilder& allOrNone(bool v = true) { request_.all_or_none = v; return *this; }
    UpdateBuilder& returnIds(bool v = true) { request_.return_ids = v; return *this; }
    UpdateBuilder& fieldMap(std::initializer_list<std::pair<std::string_view, std::string_view>> entries) {
      using Pair = std::pair<std::string_view, std::string_view>;
      Pair* a = (Pair*)mr_.allocate(sizeof(Pair) * entries.size(), alignof(Pair));
      std::size_t i = 0;
      for (const auto& [from, to] : entries) {
        a[i++] = {build::arenaStr(mr_, from), build::arenaStr(mr_, to)};
      }
      request_.field_map = luxir::api::map_view<std::string_view, std::string_view>(
          std::span<const Pair>(a, entries.size()));
      return *this;
    }
    UpdateBuilder& dropUnmapped(bool v = true) { request_.drop_unmapped = v; return *this; }
    UpdateBuilder& collection(std::string_view name) {
      request_.collection = build::arenaStr(mr_, name);
      return *this;
    }
    UpdateBuilder& requestId(std::string_view id) {
      request_.request_id = build::arenaStr(mr_, id);
      return *this;
    }
    UpdateBuilder& commit(bool waitForMerges = false, uint32_t maxSegments = 0, bool respectMergeCaps = false) {
      auto& p = request_.commit.emplace();
      p.wait_for_merges = waitForMerges;
      p.max_segments = maxSegments;
      p.respect_merge_caps = respectMergeCaps;
      return *this;
    }
    UpdateBuilder& commitWithin(uint64_t ms) {
      request_.commit.emplace().commit_within_ms = ms;
      return *this;
    }

    UpdateBuilder& commitWithAux(std::span<const std::string> names) {
      auto& params = request_.commit.emplace();
      std::string_view* a = build::allocArray(params.build_aux_indexes, names.size(), mr_);
      for (std::size_t i = 0; i < names.size(); i++) a[i] = build::arenaStr(mr_, names[i]);
      return *this;
    }

    // Seal the accumulated docs/ids into the request spans and return it (stable until this
    // builder is destroyed).
    const luxir::api::UpdateRequest& finish() {
      request_.docs = docs_.finish();
      request_.delete_ids = deleteIds_.finish();
      return request_;
    }
  };

  CollectionHelper(std::string_view name = "main")
    : CollectionHelper(*LuxirTest::luxirNode, name) {}

  CollectionHelper(LuxirNode& node, std::string_view name = "main")
    : CollectionHelper(node, CollectionId::of(name)) {}

  CollectionHelper(LuxirNode& node, const CollectionId& id)
    : node_(&node) {
    collection_ = node.getOrCreateCollection(id);
    getIndexWriter()->setMergeFactor(node.getConfig().index.merge_factor);
    getIndexWriter()->setAutomaticMerges(true);
    getIndexWriter()->rabitqBlocks.reset();
    // Tests lay out segments one update message at a time (see LuxirTest.cpp).
    getIndexWriter()->parallelUpdateChunkDocs = 0;
  }

  Collection& collection() { return *collection_; }

  void commit(const std::vector<std::string>& buildAuxIndexes = {}) {
    auto writer = collection().getShard()->getIndexWriter();
    if (buildAuxIndexes.empty()) { writer->commit(); return; }

    UpdateBuilder b;
    b.commitWithAux(buildAuxIndexes);
    runSync(b.finish());
  }

  IndexResult index(const Doc& doc, UpdateMessage::CommitType commitType = UpdateMessage::NO_COMMIT,
                    uint32_t maxSegments = 0) {
    return indexAll({&doc, 1}, commitType, maxSegments);
  }

  // Submit a fully-built UpdateBuilder (for cases the convenience methods don't cover:
  // all_or_none, return_ids, mixed adds + deletes); build docs with builder.add().
  // dateMathNow, when set, is the clock NOW-relative dates resolve against.
  IndexResult submit(UpdateBuilder& builder, std::optional<int64_t> dateMathNow = std::nullopt) {
    return runSync(builder.finish(), dateMathNow);
  }

  // Distinct names keep a single document's braced fields unambiguous.
  // Consume initializer lists synchronously, before their backing array expires.
  IndexResult indexAll(std::initializer_list<Doc> docs,
                       UpdateMessage::CommitType commitType = UpdateMessage::NO_COMMIT,
                       uint32_t maxSegments = 0) {
    return indexAll(std::span<const Doc>(docs.begin(), docs.size()),
                    commitType, maxSegments);
  }

  IndexResult indexAll(std::span<const Doc> docs,
                       UpdateMessage::CommitType commitType = UpdateMessage::NO_COMMIT,
                       uint32_t maxSegments = 0) {
    UpdateBuilder b;
    for (const auto& doc : docs) b.add(doc);
    if (commitType != UpdateMessage::NO_COMMIT) b.commit(false, maxSegments);
    return runSync(b.finish());
  }

  IndexResult deleteByIds(std::initializer_list<std::string> ids,
                          UpdateMessage::CommitType commitType = UpdateMessage::NO_COMMIT,
                          uint32_t maxSegments = 0) {
    return deleteByIds(std::span<const std::string>(ids.begin(), ids.size()),
                       commitType, maxSegments);
  }

  IndexResult deleteByIds(std::span<const std::string> ids,
                          UpdateMessage::CommitType commitType = UpdateMessage::NO_COMMIT,
                          uint32_t maxSegments = 0) {
    UpdateBuilder b;
    for (const auto& id : ids) b.remove(id);
    if (commitType != UpdateMessage::NO_COMMIT) b.commit(false, maxSegments);
    return runSync(b.finish());
  }

  IndexResult deleteById(const std::string& id,
                         UpdateMessage::CommitType commitType = UpdateMessage::NO_COMMIT,
                         uint32_t maxSegments = 0) {
    return deleteByIds({&id, 1}, commitType, maxSegments);
  }

  // Async version of index.  Docs are copied into the update message's arena.
  void index(Doc&& doc, std::function<void(const IndexResult& result)>&& callback,
             UpdateMessage::CommitType commitType = UpdateMessage::NO_COMMIT) {
    index(std::vector<Doc>{std::move(doc)}, std::move(callback), commitType);
  }

  void index(std::vector<Doc>&& docs, std::function<void(const IndexResult& result)>&& callback,
             UpdateMessage::CommitType commitType = UpdateMessage::NO_COMMIT) {
    runAsync([&](UpdateBuilder& builder) {
      for (const auto& doc : docs) builder.add(doc);
      if (commitType != UpdateMessage::NO_COMMIT) builder.commit();
    }, std::move(callback));
  }

  // The message owns the request until completion, even if the caller times out.
  std::future<IndexResult> submitAsync(std::function_ref<void(UpdateBuilder&)> build) {
    std::promise<IndexResult> done;
    auto future = done.get_future();
    runAsync(build, [done = std::move(done)](IndexResult&& result) mutable { done.set_value(std::move(result)); });
    return future;
  }

private:
  void runAsync(std::function_ref<void(UpdateBuilder&)> build, std::move_only_function<void(IndexResult&&)> callback) {
    // ProtoUpdateMessage reads the completed request in its constructor.
    struct ReqHolder {
      UpdateBuilder builder;
      explicit ReqHolder(std::function_ref<void(UpdateBuilder&)> build) { build(builder); }
    };

    class ProtoUpdateMessageWithCallback : ReqHolder, public ProtoUpdateMessage {
    public:
      std::move_only_function<void(IndexResult&&)> callback;
      ProtoUpdateMessageWithCallback(std::function_ref<void(UpdateBuilder&)> build, std::move_only_function<void(IndexResult&&)> cb)
        : ReqHolder(build), ProtoUpdateMessage(&this->builder.finish()), callback(std::move(cb)) {}
      void done(IndexWriter& iw) override {
        unused(iw);
        std::unique_ptr<ProtoUpdateMessageWithCallback> self(this);
        IndexResult result;
        fillResult(*this, result);
        callback(std::move(result));
      }
    };

    auto writer = getIndexWriter();
    auto msg = std::make_unique<ProtoUpdateMessageWithCallback>(build, std::move(callback));
    if (!writer->submitUpdate(msg.get())) throw std::runtime_error("Update submission rejected");
    msg.release();
  }

public:
  void clear() {
    LuxirTest::resetCollectionData(*node_, collection());
    if (!LuxirTest::isDefaultSchema(collection().getSchema())) {
      collection().setSchema(Schema::createDefaultSchema());
    }
  }

  std::shared_ptr<IndexWriter> getIndexWriter() { return collection().getShard()->getIndexWriter(); }

  size_t durableSegmentCount() {
    return readDurableIndexInfo(getIndexWriter()->dir)->segments.size();
  }

  SearchEngine& getSearchEngine() { return node_->getSearchEngine(); }
  LuxirNode& getNode() { return *node_; }

  /// Given nDocs, mergeFactor, and a base-36 "shape" string, fill docsPerSeg with
  /// per-segment doc counts (largest to smallest). For reusing a prior test/bench index.
  static void calcSegSizes(int64_t nDocs, int mergeFactor, std::string_view shape, std::vector<int32_t>& docsPerSeg) {
    docsPerSeg.clear();
    std::vector<int32_t> segsPerTier;
    for (char c : shape) {
      if (c > '9') segsPerTier.push_back(c - 'a' + 10);
      else segsPerTier.push_back(c - '0');
    }
    double totalWeight = 0.0;
    double currentLevelSize = 1;
    double effectiveMergeFactor = mergeFactor * 1.05;
    for (int i = shape.length() - 1; i >= 0; --i) {
      totalWeight += segsPerTier[i] * currentLevelSize;
      currentLevelSize *= effectiveMergeFactor;
    }
    if (totalWeight == 0) return;
    double scale = nDocs / totalWeight;
    int power = segsPerTier.size() - 1;
    for (auto nSegs : segsPerTier) {
      int32_t docs = scale * std::pow(effectiveMergeFactor, power);
      if (docs < 1) break;
      for (int i = 0; i < nSegs; ++i) docsPerSeg.push_back(docs);
      power--;
    }
    int64_t diff = nDocs - std::accumulate(docsPerSeg.begin(), docsPerSeg.end(), 0LL);
    if (diff > 0) {
      docsPerSeg[0] += diff;
    } else if (diff < 0) {
      docsPerSeg.back() += diff;
      assert(docsPerSeg.back() >= 0);
    }
  }

  // True if the current index matches the shape of docsPerSeg (for index reuse).
  // Merges stay off until the collection gets its next helper, so that a
  // benchmark measures the shape it asked for.
  bool indexMatchesShape(std::span<const int32_t> docsPerSeg) {
    auto iw = getIndexWriter();
    iw->setAutomaticMerges(false);
    auto reader = iw->snapshots.readers.getReader();
    auto readerSegs = reader->segments().size();
    bool reuseIndex = readerSegs == docsPerSeg.size();
    if (reuseIndex) {
      for (size_t i = 0; i < docsPerSeg.size(); i++) {
        auto& seg = reader->segments()[i];
        if (seg.maxDoc() != docsPerSeg[i]) { reuseIndex = false; break; }
      }
    }
    return reuseIndex;
  }
};

inline std::vector<std::string> allIds(CollectionHelper& helper) {
  auto request = localReq(helper.getSearchEngine());
  request->collection("main").topDocs("q").allQuery().fields({"id"}).limit(-1);
  request->execute();
  std::vector<std::string> ids;
  for (const auto& doc : request->getAllDocs()) {
    if (auto* value = find(doc, "id")) {
      ids.push_back(std::get<std::string>(*value));
    }
  }
  std::sort(ids.begin(), ids.end());
  return ids;
}

} // namespace luxir::test
