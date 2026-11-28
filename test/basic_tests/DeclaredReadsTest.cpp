// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <atomic>
#include <format>
#include <future>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include "luxir/api/build.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/util/IoContext.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {

// How the io_deferred layer completes acquires, shared by the files it opens.
struct Deferral {
  std::mutex mutex;
  std::condition_variable released;
  bool hold = false;         // batches and single acquires wait for release()
  std::atomic<uint64_t> batchesElsewhere{0};
  std::set<std::pair<uint64_t, uint64_t>> batched;  // (offset, length) of each range acquired in a batch

  bool wasBatched(field_parts::Slice part) {
    std::lock_guard lock(mutex);
    return batched.contains({part.location.offset(), part.bytes});
  }

  void wait() {
    std::unique_lock lock(mutex);
    released.wait(lock, [&] { return !hold; });
  }
  void set(bool held) {
    {
      std::lock_guard lock(mutex);
      hold = held;
    }
    released.notify_all();
  }
};
Deferral deferral;

// Reports held ranges and completes each batch on a thread of its own, as a
// remote backend would; while deferral.hold is set, acquires wait.
class DeferredInputFile : public InputFile {
  std::shared_ptr<InputFile> inner;
  std::mutex mutex;
  std::vector<std::jthread> threads;

public:
  explicit DeferredInputFile(std::shared_ptr<InputFile> inner) : inner(std::move(inner)) {}
  ~DeferredInputFile() override {
    std::lock_guard lock(mutex);
    threads.clear();
  }
  size_t size() override { return inner->size(); }
  bool holdsFree() const override { return false; }
  HeldRange acquire(ByteRange range) override {
    deferral.wait();
    return inner->acquire(range);
  }
  void acquireBatch(std::span<const ByteRange> ranges, AcquireDone done) noexcept override {
    deferral.batchesElsewhere.fetch_add(1);
    {
      std::lock_guard lock(deferral.mutex);
      for (auto range : ranges) deferral.batched.emplace(range.offset, range.length);
    }
    std::lock_guard lock(mutex);
    threads.emplace_back([this, requested = std::vector<ByteRange>(ranges.begin(), ranges.end()), done] {
      deferral.wait();
      std::vector<HeldRange> holds;
      try {
        for (auto range : requested) holds.push_back(inner->acquire(range));
      } catch (...) {
        return done({}, std::current_exception());
      }
      done(std::move(holds), nullptr);
    });
  }
};

class DeferredDirectory : public DelegatingDirectory {
public:
  using DelegatingDirectory::DelegatingDirectory;
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    auto file = delegate->openFile(name, options);
    return file ? std::make_shared<DeferredInputFile>(std::move(file)) : file;
  }
};

class DeferredLayer : public DelegatingDirFactory {
public:
  using DelegatingDirFactory::DelegatingDirFactory;
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override {
    return std::make_shared<DeferredDirectory>(delegate->directory(root, path, std::move(options)));
  }
  std::string describe() const override { return "io_deferred(" + delegate->describe() + ")"; }
};

const bool deferredLayerRegistered = [] {
  StorageRegistry::global().addLayer(
      "io_deferred",
      [](std::unique_ptr<DirectoryFactory> inner, const StorageContext&) -> std::unique_ptr<DirectoryFactory> {
        return std::make_unique<DeferredLayer>(std::move(inner));
      });
  return true;
}();

// Replies through a promise, so a test can wait for a dispatched request.
class DispatchReq : public LocalReq {
public:
  std::promise<void> replied;
  using LocalReq::LocalReq;
  ReplyStatus reply(SearchResponse& response) override {
    ReplyStatus status = LocalReq::reply(response);
    replied.set_value();
    return status;
  }
};

class DeclaredReadsTest : public ::testing::Test {
protected:
  void SetUp() override {
    std::lock_guard lock(deferral.mutex);
    deferral.batched.clear();
  }
  void TearDown() override { deferral.set(false); }

  static void index(CollectionHelper& h, int segments) {
    for (int i = 0; i < segments; ++i) {
      ASSERT_TRUE(h.indexAll({flatdoc("id", std::to_string(i), "body_w", "needle hay " + std::to_string(i)),
                              flatdoc("id", "x" + std::to_string(i), "body_w", "hay")},
                             UpdateMessage::COMMIT).success);
    }
  }
};

}  // namespace

// Over storage whose batches complete on other threads, a dispatched search
// resumes after each round instead of a worker waiting for it, and scores
// as it does on RAM.
TEST_F(DeclaredReadsTest, dispatchedSearchResumesAfterRounds) {
  auto search = [](CollectionHelper& h, bool dispatch) {
    auto* arena = createArena();
    auto req = LocalReqHandle(luxir::arenaCreate<DispatchReq>(*arena, h.getSearchEngine(), *arena));
    req->collection("main").profile().topDocs("q").matchQuery("body_w", "needle").fields({"id", "_score_"});
    auto done = static_cast<DispatchReq*>(req.get())->replied.get_future();
    if (dispatch) {
      h.getSearchEngine().dispatch(*req.get(), 0, SearchEngine::Receiver::OFFLOAD);
      EXPECT_EQ(std::future_status::ready, done.wait_for(60s));
    } else {
      req->execute(0);
    }
    EXPECT_OK(req);
    std::vector<std::string> docs;
    for (const auto& doc : req->getDocs("q")) docs.push_back(docToString(doc));
    return std::pair(docs, req->responses.back()->proto.profile.value_or(api::ExecutionProfile{}));
  };
  LuxirConfig ramConfig;
  LuxirNode ram(ramConfig);
  CollectionHelper ramHelper(ram, "main");
  index(ramHelper, 3);
  auto [expected, ramProfile] = search(ramHelper, false);
  ASSERT_EQ(3u, expected.size());
  EXPECT_EQ(0u, ramProfile.io_acquire_rounds);  // RAM declares nothing

  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"io_deferred"};
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  index(h, 3);
  auto elsewhere = deferral.batchesElsewhere.load();
  auto [hits, profile] = search(h, true);
  EXPECT_EQ(expected, hits);
  EXPECT_GT(deferral.batchesElsewhere.load(), elsewhere);
  // Routing and a small dictionary, postings, then norms: the stored id
  // fields of the hits are read on demand.
  EXPECT_GE(profile.io_acquire_rounds, 3u);
  EXPECT_GT(profile.io_acquire_batches, 3u);
}

// A round still pending at the request's deadline fails the search with
// deadline_exceeded, and a cancel fails it with cancelled; neither waits for
// the storage.
TEST_F(DeclaredReadsTest, pendingRoundEndsAtDeadlineOrCancel) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"io_deferred"};
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  index(h, 2);
  // Opens the reader, whose catalogs a snapshot open waits for, without
  // reading the queried field.
  auto warm = localReq(h.getSearchEngine());
  warm->collection("main").topDocs().matchQuery("id", "0").withStats();
  warm->execute();
  ASSERT_OK(warm);
  auto dispatch = [&](auto&& setup) {
    auto* arena = createArena();
    auto req = LocalReqHandle(luxir::arenaCreate<DispatchReq>(*arena, h.getSearchEngine(), *arena));
    req->collection("main").topDocs().matchQuery("body_w", "needle").withStats();
    auto done = static_cast<DispatchReq*>(req.get())->replied.get_future();
    setup(*req.get(), [&] { h.getSearchEngine().dispatch(*req.get(), 0, SearchEngine::Receiver::OFFLOAD); });
    EXPECT_EQ(std::future_status::ready, done.wait_for(30s));
    return req;
  };

  deferral.set(true);
  auto late = dispatch([](SearchRequest& req, auto go) {
    req.io.setDeadline(IoContext::Clock::now() + 300ms);
    go();
  });
  ASSERT_FALSE(late->ok());
  EXPECT_NE(std::string::npos, late->errorMsg().find("deadline")) << late->errorMsg();

  auto cancelled = dispatch([](SearchRequest& req, auto go) {
    req.waitCancellation = std::stop_source();
    go();
    std::this_thread::sleep_for(50ms);
    req.waitCancellation.request_stop();
  });
  ASSERT_FALSE(cancelled->ok());
  EXPECT_NE(std::string::npos, cancelled->errorMsg().find("cancel")) << cancelled->errorMsg();
  deferral.set(false);

  // The storage caught up: the same search succeeds.
  auto req = localReq(h.getSearchEngine());
  req->collection("main").topDocs().matchQuery("body_w", "needle").withStats();
  req->execute();
  EXPECT_OK(req);
  EXPECT_EQ(2, req->getMatchCount());
}

// A slice that misses does not hold the segment's lock while it acquires:
// a part the segment holds is still served meanwhile.
TEST_F(DeclaredReadsTest, missingSliceDoesNotBlockHeldParts) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"io_deferred"};
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  index(h, 1);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments().front();
  const auto* record = segment.postingsReader().fieldInfo("body_w");
  ASSERT_TRUE(record && record->terms());
  auto& core = segment.segmentCore();
  auto held = TermsEnum::navigationPart(*record);
  auto missing = record->normsValues(segment.maxDoc());
  ASSERT_FALSE(core.held(missing));
  auto bytes = core.slice(held, ReadClass::METADATA);
  deferral.set(true);
  auto blocked = std::async(std::launch::async, [&] { return core.slice(missing); });
  ASSERT_EQ(std::future_status::timeout, blocked.wait_for(50ms));
  auto again = std::async(std::launch::async, [&] { return core.slice(held, ReadClass::METADATA); });
  ASSERT_EQ(std::future_status::ready, again.wait_for(10s));
  EXPECT_EQ(bytes.data(), again.get().data());
  deferral.set(false);
  EXPECT_EQ(missing.bytes, blocked.get().size());
  EXPECT_TRUE(core.held(missing));
}

namespace {

LuxirConfig lazyConfig() {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"io_deferred"};
  return config;
}

void search(CollectionHelper& h, auto&& setup) {
  auto req = localReq(h.getSearchEngine());
  setup(req->collection("main").topDocs());
  req->execute();
  EXPECT_OK(req);
}

}  // namespace

// A term's positions are held only by a query that reads them, and then
// only the term's own range: a match holds none, a phrase each term's.
TEST_F(DeclaredReadsTest, positionsHeldOnlyByPhrasesAndOnlyTheTermsRange) {
  LuxirNode node(lazyConfig());
  CollectionHelper h(node, "main");
  std::vector<Doc> docs;
  for (int i = 0; i < 3000; ++i) {
    std::string body = "alpha beta";
    for (int k = 0; k < 40; ++k) body += " f" + std::to_string((i * 7 + k) % 200);
    docs.push_back(flatdoc("id", std::to_string(i), "body_w", body));
  }
  ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments().front();
  auto& core = segment.segmentCore();
  const auto* record = segment.postingsReader().fieldInfo("body_w");
  ASSERT_TRUE(record && record->terms() && record->terms()->runs.size() == 1);
  auto runPositions = record->terms()->runs.front().positions;
  ASSERT_GT(runPositions.bytes, field_parts::WHOLE_READ_BYTES);
  MemPool pool;
  TermsEnum terms(pool, segment.postingsReader(), *record);
  auto range = [&](std::string_view term) {
    EXPECT_TRUE(terms.probe(term));
    return terms.positionsPart();
  };
  auto alpha = range("alpha"), beta = range("beta");
  ASSERT_LT(alpha.bytes + beta.bytes, runPositions.bytes / 4);

  search(h, [](OpCursor& q) { q.matchQuery("body_w", "alpha").withStats(); });
  EXPECT_FALSE(core.held(alpha));
  EXPECT_FALSE(core.held(runPositions));
  search(h, [](OpCursor& q) { q.phraseQuery("body_w", {"alpha", "beta"}).withStats(); });
  EXPECT_TRUE(core.held(alpha));
  EXPECT_TRUE(core.held(beta));
  EXPECT_FALSE(core.held(runPositions));
}

// A segment whose dictionary bounds exclude the term, or every term with the
// prefix, is not read ahead: not even its routing data.
TEST_F(DeclaredReadsTest, boundsExcludingTheTermDeclareNothing) {
  LuxirNode node(lazyConfig());
  CollectionHelper h(node, "main");
  ASSERT_TRUE(h.indexAll({flatdoc("id", "1", "body_w", "apple banana")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.indexAll({flatdoc("id", "2", "body_w", "yak zebra")}, UpdateMessage::COMMIT).success);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  auto routing = [&](size_t segment) {
    auto& seg = reader->segments()[segment];
    return seg.segmentCore().held(TermsEnum::navigationPart(*seg.postingsReader().fieldInfo("body_w")));
  };
  const auto* first = reader->segments()[0].postingsReader().fieldInfo("body_w");
  ASSERT_TRUE(first && first->dictionaryBounds());
  size_t fruit = std::string_view(first->dictionaryBounds()->lower) == "apple" ? 0 : 1;
  search(h, [](OpCursor& q) { q.matchQuery("body_w", "zebra").withStats(); });
  search(h, [](OpCursor& q) { q.prefixQuery("body_w", "ze").withStats(); });
  EXPECT_TRUE(routing(1 - fruit));
  EXPECT_FALSE(routing(fruit));
}

// An any_of over a few terms of a large dictionary reads their blocks and
// postings, declared ahead as term lookups, and never the whole dictionary.
TEST_F(DeclaredReadsTest, termSetReadsItsBlocksNotTheDictionary) {
  LuxirNode node(lazyConfig());
  CollectionHelper h(node, "main");
  std::vector<Doc> docs;
  for (uint64_t i = 0; i < 20000; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "tag_s", std::format("{:016x}", i * 0x9e3779b97f4a7c15ULL)));
  }
  ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments().front();
  const auto* record = segment.postingsReader().fieldInfo("tag_s");
  ASSERT_TRUE(record && record->terms());
  auto dictionary = record->terms()->dictionaryBlocks();
  ASSERT_GT(dictionary.bytes, field_parts::WHOLE_READ_BYTES);
  std::vector<std::string> wanted;
  for (uint64_t i : {7, 4242, 19999}) wanted.push_back(std::format("{:016x}", i * 0x9e3779b97f4a7c15ULL));

  auto req = localReq(h.getSearchEngine());
  auto& q = req->collection("main").topDocs().withStats();
  auto& mr = q.mr();
  auto& any = q.rawQuery().kind.emplace<api::AnyOfQuery>();
  any.field = "tag_s";
  auto* values = (api::Val*)mr.allocate(sizeof(api::Val), alignof(api::Val));
  auto& list = (new (values) api::Val())->kind.emplace<api::ArrStr>();
  auto* strings = api::build::allocArray(list.v, wanted.size(), mr);
  for (size_t i = 0; i < wanted.size(); ++i) strings[i] = api::build::arenaStr(mr, wanted[i]);
  any.values = values;
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(3, req->getMatchCount());
  EXPECT_FALSE(segment.segmentCore().held(dictionary));
  MemPool pool;
  TermsEnum terms(pool, segment.postingsReader(), *record);
  for (const auto& term : wanted) EXPECT_TRUE(segment.segmentCore().held(terms.seekPart(term))) << term;
}

// simple_query_string declares what it parses to, as the match it expands
// to does, and a term range declares its routing data and lower block: each
// read in rounds, not one acquire at a time.
TEST_F(DeclaredReadsTest, simpleQueryAndTermRangeAreReadAhead) {
  auto rounds = [](auto&& setup) {
    LuxirNode node(lazyConfig());
    CollectionHelper h(node, "main");
    index(h, 2);
    auto req = localReq(h.getSearchEngine());
    setup(req->collection("main").profile().topDocs().withStats());
    req->execute();
    EXPECT_OK(req);
    return req->responses.back()->proto.profile.value_or(api::ExecutionProfile{}).io_acquire_rounds;
  };
  auto match = rounds([](OpCursor& q) { q.matchQuery("body_w", "needle"); });
  EXPECT_GE(match, 2u);
  EXPECT_EQ(match, rounds([](OpCursor& q) { q.simpleQuery("needle", {"body_w"}); }));
  EXPECT_GE(rounds([](OpCursor& q) {
    auto& mr = q.mr();
    auto& range = q.rawQuery().kind.emplace<api::RangeQuery>();
    range.field = "body_w";
    auto* lower = (api::Val*)mr.allocate(sizeof(api::Val), alignof(api::Val));
    (new (lower) api::Val())->kind = api::build::arenaStr(mr, "n");
    range.gte = lower;
  }), 1u);
}

// The norms a scorer plans to read are declared only where its root can
// match: a range filter that prunes a segment declares none there. A phrase
// plans its norms as a term does.
TEST_F(DeclaredReadsTest, plannedNormsSkipPrunedSegmentsAndCoverPhrases) {
  LuxirNode node(lazyConfig());
  CollectionHelper h(node, "main");
  ASSERT_TRUE(h.indexAll({flatdoc("id", "1", "n_i", 1, "body_w", "needle hay")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.indexAll({flatdoc("id", "2", "n_i", 100, "body_w", "needle hay")}, UpdateMessage::COMMIT).success);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  auto normsHeld = [&](size_t i) {
    auto& segment = reader->segments()[i];
    return segment.segmentCore().held(segment.postingsReader().fieldInfo("body_w")->normsValues(segment.maxDoc()));
  };
  search(h, [](OpCursor& q) {
    auto& mr = q.withStats().mr();
    qb::setQuery(q, qb::boolean(mr, {qb::match(mr, "body_w", "needle")}, {}, {},
                                {qb::range(mr, "n_i", qb::valI64(mr, 50), nullptr, nullptr, nullptr)}));
  });
  EXPECT_FALSE(normsHeld(0));  // n_i 1: the filter prunes it
  EXPECT_TRUE(normsHeld(1));

  // Declared parts are acquired in batches, on-demand ones one at a time.
  search(h, [](OpCursor& q) { q.phraseQuery("body_w", {"needle", "hay"}).withStats(); });
  auto& segment = reader->segments()[0];
  EXPECT_TRUE(deferral.wasBatched(segment.postingsReader().fieldInfo("body_w")->normsValues(segment.maxDoc())));
}
