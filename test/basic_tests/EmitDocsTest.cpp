// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <atomic>
#include <functional>
#include <latch>
#include <memory_resource>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/task_group.h>

#include "luxir/reader/FieldMetadataMemory.h"
#include "luxir/search/EmitDocs.h"
#include "luxir/search/ops/SearchOp.h"
#include "luxir/util/Signal.h"
#include "luxir/util/random.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/TestReadScope.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"

namespace luxir::test {

namespace {

class PausingReq : public LocalReq {
public:
  std::function<void()> resume;
  std::latch parked{1};
  ReplyStatus answer = ReplyStatus::PAUSE;  // to the first batch
  using LocalReq::LocalReq;

  ReplyStatus reply(SearchResponse& response) override {
    if (response.last) {
      EXPECT_NE(&readScope, currentReadScope());
      EXPECT_NE(&control, currentReadFrame.caller);
    }
    LocalReq::reply(response);
    return response.last ? ReplyStatus::OK : std::exchange(answer, ReplyStatus::OK);
  }

  void resumeWhenDrained(std::function<void()> callback) override {
    resume = std::move(callback);
    parked.count_down();
  }
};

}

class EmitDocsTest : public LuxirTest {
protected:
  static std::string bodyValue(int64_t i) { return std::string(300, 'x') + std::to_string(i); }

  void indexDocs(CollectionHelper& helper, int count, bool stored = false) {
    if (stored) {
      SchemaBuilder schema;
      auto& field = schema.field("body_s");
      field.type = api::FieldDef::FieldClass::STRING;
      field.column = true;
      field.stored = true;
      field.long_terms = api::FieldDef::LongTerms::HASH128;
      schema.set(helper.collection());
    }
    int segments = stored ? 2 : 1;
    for (int seg = 0; seg < segments; seg++) {
      std::vector<Doc> docs;
      for (int i = seg; i < count; i += segments) {
        docs.push_back(flatdoc("id", "d" + std::to_string(i), "value_i", (int64_t)i,
                              "body_s", bodyValue(i)));
      }
      helper.indexAll(docs, UpdateMessage::COMMIT);
    }
    ASSERT_EQ((size_t)segments, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());
  }

  void addDocsOp(LocalReq& req, const char* name, int count, bool stored = false) {
    auto& top = req.topDocs(name).allQuery().limit(count).batchSize(2)
        .documentFormat(api::DocFormat::COLUMNS);
    if (stored) top.fields({"id", "value_i", "body_s"});
    else top.fields({"id", "value_i"});
    qb::sort(top, "value_i", qb::ASC);
  }

  void assertBatch(const SearchResponse& response, std::string_view opName, bool stored = false) {
    const auto* docs = response.proto.ops.at(opName)->docList();
    ASSERT_NE(nullptr, docs);
    const auto& ids = std::get<api::ColStr>(docs->columns.at("id").kind);
    const auto& values = std::get<api::ColInt>(docs->columns.at("value_i").kind);
    ASSERT_EQ((size_t)docs->row_count, ids.v.size());
    ASSERT_EQ(ids.v.size(), values.v.size());
    for (int i = 0; i < docs->row_count; i++) {
      int64_t expected = docs->offset + i;
      EXPECT_EQ("d" + std::to_string(expected), ids.v[i]);
      EXPECT_EQ(expected, values.v[i]);
      if (stored) {
        const auto& body = std::get<api::ColStr>(docs->columns.at("body_s").kind);
        EXPECT_EQ(bodyValue(expected), body.v[i]);
      }
    }
  }

  void assertError(const LocalReq& req) {
    ASSERT_FALSE(req.responses.empty());
    const auto& final = *req.responses.back();
    EXPECT_TRUE(final.last);
    EXPECT_FALSE(final.proto.more);
    EXPECT_EQ("invalid_request", errorCode(final.proto));
    EXPECT_EQ("sibling failure", errorMessage(final.proto));
    EXPECT_TRUE(final.proto.ops.empty());
    int finals = 0;
    for (const auto* response : req.responses) finals += response->last;
    EXPECT_EQ(1, finals);
  }

  void siblingFailure(bool onCaller, bool finalBatch, bool stored) {
    SCOPED_TRACE(::testing::Message() << "caller=" << onCaller << ", final=" << finalBatch
                 << ", stored=" << stored);
    CollectionHelper helper("emit_" + std::to_string(onCaller) + std::to_string(finalBatch)
                            + std::to_string(stored));
    int count = finalBatch ? 2 : 5;
    indexDocs(helper, count, stored);
    auto req = localReq(helper.getSearchEngine());
    req->collection(helper.collection().getId().name);
    addDocsOp(*req.get(), "a", count, stored);
    addDocsOp(*req.get(), "b", count, stored);
    oneapi::tbb::global_control width(oneapi::tbb::global_control::max_allowed_parallelism, 2);
    auto caller = std::this_thread::get_id();
    std::latch loadersPublished{1}, failed{1};
    std::atomic<int> waits{0};
    Signal::listen("searchRootChildStart", [&](void*, void*, void*) -> void* {
      if ((std::this_thread::get_id() == caller) == onCaller) return nullptr;
      loadersPublished.wait();
      // Cancel before releasing the held wait so queued loaders cannot race
      // the sibling's cancellation. The exception still ends the request body.
      req->tg->cancel();
      failed.count_down();
      throw RequestError("sibling failure", "invalid_request");
    });
    const char* signal = stored ? "emitDocsStoredWait" : "emitDocsColumnsWait";
    Signal::listen(signal, [&](void*, void*, void*) -> void* {
      if (waits.fetch_add(1) == 0) {
        // With one worker, the emitter has published loaders that cannot run
        // until this wait; the other thread is held in the sibling op.
        loadersPublished.count_down();
        failed.wait();
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (req->control.observe() == RequestControl::StopReason::NONE &&
               std::chrono::steady_clock::now() < deadline) {
          std::this_thread::yield();
        }
        EXPECT_EQ(RequestControl::StopReason::SIBLING_FAILURE, req->control.observe());
      }
      return nullptr;
    });
    helper.getSearchEngine().dispatch(*req.get(), -1, SearchEngine::Receiver::MAY_EXECUTE);
    Signal::unlisten(signal);
    Signal::unlisten("searchRootChildStart");
    ASSERT_GE(waits.load(), 1);
    EXPECT_EQ(1u, req->responses.size());
    assertError(*req.get());
  }
};

TEST_F(EmitDocsTest, invalidExtraNamesFailBeforeEmission) {
  CollectionHelper helper;
  auto req = localReq(helper.getSearchEngine());
  req->reader = helper.getIndexWriter()->snapshots.readers.getReader();
  req->schema = req->reader->schema();
  api::DocList list;
  bool started = false;
  std::span<const std::string_view> fields;
  auto emit = [&](std::span<const ExtraColumn> extras) {
    emitDocsResponse(*req.get(), *req->reader, 0, [&](SearchResponse*) -> api::DocList& {
      started = true;
      return list;
    }, 1, [](int64_t) { return segdoc(0, 0); }, [](int64_t) { return 0.0f; },
    1, fields, 0, 0, false, false, api::DocFormat::COLUMNS, DocEmission::FINAL_RESPONSE, {}, false, false, extras);
  };
  ExtraColumn extra{"_rank", [](int64_t, api::Val& out, std::pmr::memory_resource&) { out.kind = (int64_t)1; }};
  ExtraColumn duplicates[] = {extra, extra};
  EXPECT_THROW(emit(duplicates), ApiError);
  for (auto name : {"_score_", "_version_"}) {
    extra.name = name;
    EXPECT_THROW(emit(std::span<const ExtraColumn>(&extra, 1)), RequestError);
  }
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "d1", "price_i", 17)}, UpdateMessage::COMMIT).success);
  req->reader = helper.getIndexWriter()->snapshots.readers.getReader();
  req->schema = req->reader->schema();
  extra.name = "price_i";
  EXPECT_THROW(emit(std::span<const ExtraColumn>(&extra, 1)), RequestError);
  std::string_view wildcard = "*";
  fields = std::span<const std::string_view>(&wildcard, 1);
  EXPECT_THROW(emit(std::span<const ExtraColumn>(&extra, 1)), RequestError);
  EXPECT_FALSE(started);
  EXPECT_TRUE(list.columns.empty());
  EXPECT_TRUE(req->responses.empty());
}

TEST_F(EmitDocsTest, siblingFailureDuringColumnLoads) {
  for (bool onCaller : {false, true}) {
    for (bool finalBatch : {false, true}) siblingFailure(onCaller, finalBatch, false);
  }
}

TEST_F(EmitDocsTest, defaultWideProjectionDecodesOnlyHitSegments) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  constexpr int FIELDS = 200;
  for (int seg = 0; seg < 4; seg++) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 20; doc++) {
      Doc values = flatdoc("id", std::format("{}-{}", seg, doc));
      for (int f = 0; f < FIELDS; f++) {
        values.push_back({std::format("f{:04}_i", f), (int64_t)(1000 * seg + doc)});
      }
      docs.push_back(std::move(values));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(4u, reader->segments().size());
  std::vector<PostingsReader::FieldCacheStats> before;
  for (auto& seg : reader->segments()) before.push_back(seg.postingsReader().fieldCacheStats());
  for (int parallel : {-1, 0, 1}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").allQuery().limit(10)
        .documentFormat(api::DocFormat::COLUMNS);
    req->execute(parallel);
    ASSERT_OK(req);
    auto docs = req->getDocs();
    ASSERT_EQ(10u, docs.size());
    for (int doc = 0; doc < 10; doc++) {
      auto* id = find(docs[(size_t)doc], "id");
      auto* value = find(docs[(size_t)doc], "f0000_i");
      ASSERT_NE(nullptr, id);
      ASSERT_NE(nullptr, value);
      EXPECT_EQ(std::format("0-{}", doc), std::get<std::string>(*id));
      EXPECT_EQ(doc, std::get<int64_t>(*value));
    }
    EXPECT_GE(reader->segments()[0].postingsReader().fieldCacheStats().entries, (size_t)FIELDS);
    for (size_t seg = 1; seg < reader->segments().size(); seg++) {
      auto stats = reader->segments()[seg].postingsReader().fieldCacheStats();
      EXPECT_EQ(before[seg].entries, stats.entries) << seg;
      EXPECT_EQ(before[seg].pages, stats.pages) << seg;
    }
  }
}

TEST_F(EmitDocsTest, countOnlyResponsesSkipReturnFieldMetadata) {
  CollectionHelper helper;
  constexpr int FIELDS = 200;
  Doc values = flatdoc("id", std::string("one"));
  for (int f = 0; f < FIELDS; f++) values.push_back({std::format("f{:04}_i", f), (int64_t)f});
  ASSERT_TRUE(helper.indexAll({values}, UpdateMessage::COMMIT).success);
  auto names = [] { return (int64_t)fieldMetadataMemory.names.load(); };
  int64_t before = names();
  auto count = localReq(helper.getSearchEngine());
  count->collection("main").topDocs("q").allQuery().limit(0).countLimit();
  count->execute(0);
  ASSERT_OK(count);
  EXPECT_LT(names() - before, FIELDS);
  int64_t afterCount = names();
  auto page = localReq(helper.getSearchEngine());
  page->collection("main").topDocs("q").allQuery().limit(1);
  page->execute(0);
  ASSERT_OK(page);
  ASSERT_EQ(1u, page->getDocs().size());
  EXPECT_GE(names() - afterCount, FIELDS);
}

TEST_F(EmitDocsTest, siblingFailureDuringStoredRereads) {
  siblingFailure(false, false, true);
}

TEST_F(EmitDocsTest, siblingFailureWhilePausedPreservesOriginalError) {
  CollectionHelper helper;
  indexDocs(helper, 5);
  auto* arena = createArena();
  auto* paused = arenaCreate<PausingReq>(*arena, helper.getSearchEngine(), *arena);
  auto req = LocalReqHandle(paused);
  req->collection(helper.collection().getId().name);
  addDocsOp(*req.get(), "a", 5);
  addDocsOp(*req.get(), "b", 5);
  oneapi::tbb::global_control width(oneapi::tbb::global_control::max_allowed_parallelism, 2);
  auto caller = std::this_thread::get_id();
  std::string emitter;
  Signal::listen("searchRootChildStart", [&](void* ptr, void*, void*) -> void* {
    if (std::this_thread::get_id() != caller) {
      emitter = std::string(((SearchOp::Calculator*)ptr)->getOp().name);
      return nullptr;
    }
    paused->parked.wait();
    throw RequestError("sibling failure", "invalid_request");
  });
  helper.getSearchEngine().dispatch(*req.get(), -1, SearchEngine::Receiver::MAY_EXECUTE);
  Signal::unlisten("searchRootChildStart");
  ASSERT_EQ(1u, req->responses.size());
  ASSERT_TRUE(req->responses[0]->proto.more);
  assertBatch(*req->responses[0], emitter);
  auto resume = std::move(paused->resume);
  ASSERT_TRUE(resume);
  resume();
  ASSERT_EQ(2u, req->responses.size());
  assertError(*req.get());
}

TEST_F(EmitDocsTest, resumedLoadsIgnoreUnrelatedContextCancellation) {
  CollectionHelper helper;
  indexDocs(helper, 5);
  auto* arena = createArena();
  auto* paused = arenaCreate<PausingReq>(*arena, helper.getSearchEngine(), *arena);
  auto req = LocalReqHandle(paused);
  req->collection(helper.collection().getId().name);
  addDocsOp(*req.get(), "q", 5);
  helper.getSearchEngine().dispatch(*req.get(), -1, SearchEngine::Receiver::MAY_EXECUTE);
  ASSERT_EQ(1u, req->responses.size());
  auto resume = std::move(paused->resume);
  ASSERT_TRUE(resume);
  oneapi::tbb::task_group_context context(oneapi::tbb::task_group_context::isolated);
  oneapi::tbb::task_group group(context);
  EXPECT_EQ(oneapi::tbb::canceled, group.run_and_wait([&] {
    context.cancel_group_execution();
    resume();
  }));
  ASSERT_EQ(3u, req->responses.size());
  for (const auto* response : req->responses) {
    EXPECT_FALSE(hasError(response->proto));
    assertBatch(*response, "q");
  }
  EXPECT_TRUE(req->responses.back()->last);
}

TEST_F(EmitDocsTest, resumedColdIdPageChecksOnlyTheRequestStopToken) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  constexpr int HIT = 1305;
  SplitMix64 rng(71);
  for (int segment = 0; segment < 2; ++segment) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 4096; ++doc) {
      docs.push_back(flatdoc("id", std::format("s{}d{:05}{:064x}", segment, doc, doc),
                            "body_w", doc == HIT ? "needle" : "filler", "tail_i", (int64_t)rng()));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto source = std::shared_ptr<Directory>(writer, &writer->dir);
  for (bool production : {false, true}) for (bool stop : {false, true}) {
    SCOPED_TRACE(::testing::Message() << production << '/' << stop);
    std::shared_ptr<StrictStorageCounters> counts;
    {
      auto saved = std::exchange(StrictStorageCounters::productionEngine, production);
      auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = saved; });
      counts = std::make_shared<StrictStorageCounters>(minCacheChunk());
    }
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto* arena = createArena();
    auto* paused = arenaCreate<PausingReq>(*arena, helper.getSearchEngine(), *arena);
    auto req = LocalReqHandle(paused);
    req->reader = std::make_shared<IndexReader>(directory, snapshot);
    std::stop_source stopSource;
    req->control.setStopToken(stopSource.get_token());
    req->topDocs().matchQuery("body_w", "needle").fields({"id"}).limit(2).batchSize(1)
        .documentFormat(api::DocFormat::COLUMNS);
    helper.getSearchEngine().dispatch(*req.get(), -2, SearchEngine::Receiver::MAY_EXECUTE);
    ASSERT_EQ(1u, req->responses.size());
    ASSERT_TRUE(req->responses.front()->proto.more);
    auto resume = std::move(paused->resume);
    ASSERT_TRUE(resume);
    counts->discardUnpinned();
    auto sourceBefore = counts->sourceReads();
    std::vector<std::vector<PartKind>> rounds;
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
      rounds.emplace_back();
      return nullptr;
    });
    counts->observeRounds([&](std::span<const cache::CacheRead> required) {
      ASSERT_FALSE(rounds.empty());
      auto& kinds = rounds.back();
      for (const auto& read : required) kinds.push_back(read.kind);
      if (stop && std::ranges::contains(kinds, PartKind::TERM_OFFSETS)) stopSource.request_stop();
    });
    auto clear = scope_guard([&] {
      counts->observeRounds({});
      Signal::unlisten("retrievalReadWave");
    });
    oneapi::tbb::task_group_context context(oneapi::tbb::task_group_context::isolated);
    oneapi::tbb::task_group group(context);
    EXPECT_EQ(oneapi::tbb::canceled, group.run_and_wait([&] {
      context.cancel_group_execution();
      resume();
    }));
    ASSERT_EQ(2u, req->responses.size());
    auto& final = *req->responses.back();
    EXPECT_TRUE(final.last);
    EXPECT_FALSE(final.proto.more);
    // The reference can still issue work claimed before the stop.
    if (!stop) { EXPECT_GT(counts->sourceReads(), sourceBefore); }
    ASSERT_FALSE(rounds.empty());
    EXPECT_EQ((std::vector{PartKind::COLUMN_INDEX, PartKind::TERM_OFFSETS}), rounds.front());
    if (stop) {
      EXPECT_EQ(1u, rounds.size());
      EXPECT_EQ("request_cancelled", errorCode(final.proto));
      EXPECT_EQ("request cancelled", errorMessage(final.proto));
      EXPECT_TRUE(final.proto.ops.empty());
    } else {
      EXPECT_FALSE(hasError(final.proto));
      ASSERT_EQ(2u, rounds.size());
      EXPECT_EQ((std::vector{PartKind::TERM_BLOCKS}), rounds.back());
      const auto* page = final.proto.ops.at("q")->docList();
      ASSERT_EQ(1, page->row_count);
      EXPECT_EQ(1, page->offset);
      EXPECT_EQ(std::format("s1d{:05}{:064x}", HIT, HIT), std::get<api::ColStr>(page->columns.at("id").kind).v.front());
    }
  }
}


TEST_F(EmitDocsTest, resumedBatchesBindTheRequestAndRestoreTheResumer) {
  CollectionHelper helper;
  indexDocs(helper, 5);
  auto* arena = createArena();
  auto* paused = arenaCreate<PausingReq>(*arena, helper.getSearchEngine(), *arena);
  auto req = LocalReqHandle(paused);
  req->collection(helper.collection().getId().name);
  addDocsOp(*req.get(), "q", 5);
  std::atomic<int> loads = 0;
  Signal::listen("emitDocsColumnsWait", [&](void* request, void*, void*) -> void* {
    EXPECT_EQ(req.get(), request);
    EXPECT_EQ(&req->readScope, currentReadScope());
    EXPECT_EQ(&req->control, currentReadFrame.caller);
    ++loads;
    return nullptr;
  });
  helper.getSearchEngine().dispatch(*req.get(), -1, SearchEngine::Receiver::MAY_EXECUTE);
  int before = loads;
  auto resume = std::move(paused->resume);
  ASSERT_TRUE(resume);
  std::thread resumer([&] {
    OperationReadScope unrelated;
    RequestControl control;
    ReadFrameBinding binding({&unrelated.scope, &control});
    resume();
    EXPECT_EQ(&unrelated.scope, currentReadScope());
    EXPECT_EQ(&control, currentReadFrame.caller);
  });
  resumer.join();
  EXPECT_GT(loads, before);
  ASSERT_EQ(3u, req->responses.size());
  EXPECT_TRUE(req->responses.back()->last);
}

TEST_F(EmitDocsTest, aStreamWithoutAClientStopsTheRequest) {
  CollectionHelper helper;
  indexDocs(helper, 5);
  auto* arena = createArena();
  auto* gone = arenaCreate<PausingReq>(*arena, helper.getSearchEngine(), *arena);
  auto req = LocalReqHandle(gone);
  gone->answer = SearchRequest::ReplyStatus::CANCEL;
  req->collection(helper.collection().getId().name);
  addDocsOp(*req.get(), "q", 5);
  req->execute(-2);
  ASSERT_EQ(2u, req->responses.size());
  const auto& final = req->responses.back()->proto;
  ASSERT_TRUE(final.error);
  EXPECT_EQ("request_cancelled", final.error->code);
  EXPECT_TRUE(final.ops.empty());
}

TEST_F(EmitDocsTest, inlineResumeCanDestroyTheRequestWithNoBoundPointer) {
  CollectionHelper helper;
  indexDocs(helper, 7);
  auto builder = localReq(helper.getSearchEngine());
  builder->collection(helper.collection().getId().name);
  addDocsOp(*builder.get(), "q", 7);
  struct State {
    std::function<void()> resume;
    ReadFrame resumer;
    bool parked = false;
    bool destroyed = false;
    int replies = 0;
  } state;
  class DeletingRequest final : public SearchRequest {
    State& state;
  public:
    DeletingRequest(SearchEngine& engine, const ReqProto& proto, google::protobuf::Arena& arena, State& state)
        : SearchRequest(engine, proto, arena), state(state) {}
    ~DeletingRequest() override {
      EXPECT_EQ(state.resumer.scope, currentReadScope());
      EXPECT_EQ(state.resumer.caller, currentReadFrame.caller);
      state.destroyed = true;
    }
    ReplyStatus reply(SearchResponse& response) override {
      bool last = response.last;
      ++state.replies;
      if (state.parked) {
        EXPECT_EQ(state.resumer.scope, currentReadScope());
        EXPECT_EQ(state.resumer.caller, currentReadFrame.caller);
      }
      replyCallback(response);
      return last ? ReplyStatus::OK : ReplyStatus::PAUSE;
    }
    void resumeWhenDrained(std::function<void()> resume) override {
      if (state.parked) {
        EXPECT_EQ(state.resumer.scope, currentReadScope());
        EXPECT_EQ(state.resumer.caller, currentReadFrame.caller);
        resume();
      } else {
        state.parked = true;
        state.resume = std::move(resume);
      }
    }
  };
  auto* arena = createArena();
  auto* req = arenaCreate<DeletingRequest>(*arena, helper.getSearchEngine(), builder->rawRequest(), *arena, state);
  helper.getSearchEngine().submit(*req, -2);
  ASSERT_TRUE(state.resume);
  ASSERT_FALSE(state.destroyed);
  OperationReadScope resumerReads;
  RequestControl resumerControl;
  state.resumer = {&resumerReads.scope, &resumerControl};
  ReadFrameBinding binding(state.resumer);
  auto resume = std::move(state.resume);
  resume();
  EXPECT_TRUE(state.destroyed);
  EXPECT_EQ(4, state.replies);
  EXPECT_EQ(state.resumer.scope, currentReadScope());
  EXPECT_EQ(state.resumer.caller, currentReadFrame.caller);
}

TEST_F(EmitDocsTest, synchronousBodyDoneRestoresTheCallerBeforeDeleting) {
  CollectionHelper helper;
  indexDocs(helper, 1);
  auto builder = localReq(helper.getSearchEngine());
  builder->collection(helper.collection().getId().name);
  addDocsOp(*builder.get(), "q", 1);
  OperationReadScope ambient;
  RequestControl caller;
  ReadFrame sentinel(&ambient.scope, &caller);
  bool destroyed = false;
  class DeletingRequest final : public SearchRequest {
    ReadFrame sentinel;
    bool& destroyed;
  public:
    DeletingRequest(SearchEngine& engine, const ReqProto& proto, google::protobuf::Arena& arena,
                    ReadFrame sentinel, bool& destroyed)
        : SearchRequest(engine, proto, arena), sentinel(sentinel), destroyed(destroyed) {}
    ~DeletingRequest() override {
      EXPECT_EQ(sentinel.scope, currentReadScope());
      EXPECT_EQ(sentinel.caller, currentReadFrame.caller);
      destroyed = true;
    }
    ReplyStatus reply(SearchResponse& response) override {
      if (response.last) {
        EXPECT_FALSE(response.proto.error);
        EXPECT_EQ(sentinel.scope, currentReadScope());
        EXPECT_EQ(sentinel.caller, currentReadFrame.caller);
      }
      replyCallback(response);
      return ReplyStatus::OK;
    }
  };
  ReadFrameBinding binding(sentinel);
  auto* arena = createArena();
  auto* req = arenaCreate<DeletingRequest>(*arena, helper.getSearchEngine(), builder->rawRequest(),
                                           *arena, sentinel, destroyed);
  helper.getSearchEngine().submit(*req, -2);
  EXPECT_TRUE(destroyed);
  EXPECT_EQ(sentinel.scope, currentReadScope());
  EXPECT_EQ(sentinel.caller, currentReadFrame.caller);
}

// A col_val column (a type with no typed arm) follows the same placement as
// typed columns: an unset slot is missing, ROWS scatters the set values,
// ADAPTIVE keeps a dense one, COLUMNS leaves out an all-missing discovered one.
TEST(EmitDocsPlacement, valueColumnPlacement) {
  using Pair = std::pair<std::string_view, api::Column>;
  std::pmr::monotonic_buffer_resource mr;
  api::Val vals[3];
  vals[0].kind = true;
  vals[2].kind = false;
  ReturnField rf{"flag_b", "flag_b", nullptr, ReturnField::Kind::PHYSICAL, true, {}, {}};
  std::array<const ReturnField*, 1> fields{&rf};
  std::array<const uint8_t*, 1> present{nullptr};
  std::vector<uint8_t> fate;
  std::vector<uint32_t> rowCaps;
  auto place = [&](api::DocFormat format, std::span<const api::Val> v, api::DocList& docList) {
    auto* column = (Pair*)mr.allocate(sizeof(Pair), alignof(Pair));
    new (column) Pair{"flag_b", {}};
    column->second.kind = api::ColVal{v};
    SearchResponse::ColumnsType columns(std::span<const Pair>(column, 1)), moved;
    placeBatchColumns(format, fields, present, columns, moved, v.size(), false, fate, rowCaps, mr);
    if (!rowCaps.empty()) scatterColumnsToRows(moved, docList, v.size(), rowCaps, mr);
    docList.columns = columns;
  };

  api::DocList rows;
  place(api::DocFormat::ROWS, vals, rows);
  EXPECT_TRUE(rows.columns.empty());
  EXPECT_EQ((std::vector<uint32_t>{1, 0, 1}), rowCaps);
  ASSERT_EQ(3u, rows.docs.size());
  for (size_t i : {0, 2}) {
    const auto* flag = rows.docs[i].fields.find("flag_b");
    ASSERT_NE(nullptr, flag);
    EXPECT_EQ(i == 0, std::get<bool>((**flag).kind));
  }
  EXPECT_TRUE(rows.docs[1].fields.empty());

  api::DocList adaptive;
  place(api::DocFormat::ADAPTIVE, vals, adaptive);
  EXPECT_TRUE(adaptive.docs.empty());
  EXPECT_NE(nullptr, adaptive.columns.find("flag_b"));

  api::Val unset[3];
  api::DocList columns;
  place(api::DocFormat::COLUMNS, unset, columns);
  EXPECT_TRUE(columns.columns.empty());
  EXPECT_TRUE(columns.docs.empty());
}

}
