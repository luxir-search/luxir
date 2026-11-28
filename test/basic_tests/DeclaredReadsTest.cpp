// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <atomic>
#include <format>
#include <future>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <vector>

#include "luxir/api/build.h"
#include "luxir/query/TermFactsCache.h"
#include "luxir/reader/FilteredTermsEnum.h"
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
  // Routing and a small dictionary, then postings and norms: the stored id
  // fields of the hits are read on demand.
  EXPECT_GE(profile.io_acquire_rounds, 2u);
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
// postings, declared ahead as term lookups, and never the whole dictionary,
// even with its values repeated.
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
  // Each value twice: the parser looks each term up once, and so does the
  // read-ahead, so six values stay three point lookups.
  auto* strings = api::build::allocArray(list.v, 2 * wanted.size(), mr);
  for (size_t i = 0; i < 2 * wanted.size(); ++i) strings[i] = api::build::arenaStr(mr, wanted[i % wanted.size()]);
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
// to does, and a term range declares its routing data and lower block: both
// are acquired in a declared batch, not one acquire at a time on demand.
TEST_F(DeclaredReadsTest, simpleQueryAndTermRangeAreReadAhead) {
  auto routingDeclared = [](auto&& setup) {
    LuxirNode node(lazyConfig());
    CollectionHelper h(node, "main");
    index(h, 1);
    {
      std::lock_guard lock(deferral.mutex);
      deferral.batched.clear();
    }
    search(h, setup);
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    const auto* record = reader->segments().front().postingsReader().fieldInfo("body_w");
    return deferral.wasBatched(TermsEnum::navigationPart(*record));
  };
  EXPECT_TRUE(routingDeclared([](OpCursor& q) { q.matchQuery("body_w", "needle"); }));
  EXPECT_TRUE(routingDeclared([](OpCursor& q) { q.simpleQuery("needle", {"body_w"}); }));
  EXPECT_TRUE(routingDeclared([](OpCursor& q) {
    auto& mr = q.mr();
    qb::setQuery(q, qb::range(mr, "body_w", qb::valStr(mr, "n"), nullptr, nullptr, nullptr));
  }));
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

namespace {

// Phrase results over each term's own positions range match a resident
// index: the last term of a block (whose range ends at the block's recorded
// end), a term followed by inline-postings terms, and a term whose doc skips
// seek into its positions.
std::vector<std::string> phraseCorpus() {
  std::vector<std::string> bodies;
  for (int i = 0; i < 4000; ++i) {
    std::string body = i >= 3500 ? "common late" : "common";
    for (int j = 0; j < 30; ++j) {
      int k = (i * 37 + j * 101 + (i / 7) * j) % 300;
      body += std::format(" f{:03}", k);
      if (j == 10) body += " common";
      if (j == 20 && i % 3 == 0) body += std::format(" f{:03}x{}", k, i);  // once: inline postings
    }
    bodies.push_back(body + " ");
  }
  return bodies;
}

}  // namespace

TEST_F(DeclaredReadsTest, phraseResultsOverTermRangesMatchResident) {
  auto bodies = phraseCorpus();
  std::vector<Doc> docs;
  for (size_t i = 0; i < bodies.size(); ++i) docs.push_back(flatdoc("id", std::to_string(i), "body_w", bodies[i]));
  LuxirConfig ramConfig;
  LuxirNode ram(ramConfig);
  CollectionHelper resident(ram, "main");
  ASSERT_TRUE(resident.indexAll(docs, UpdateMessage::COMMIT).success);
  LuxirNode node(lazyConfig());
  CollectionHelper lazy(node, "main");
  ASSERT_TRUE(lazy.indexAll(docs, UpdateMessage::COMMIT).success);

  // Pick the terms from the resident dictionary, which is held for free.
  auto reader = resident.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments().front();
  const auto* record = segment.postingsReader().fieldInfo("body_w");
  ASSERT_TRUE(record && record->terms() && record->terms()->runs.size() == 1);
  ASSERT_GT(record->terms()->runs.front().positions.bytes, field_parts::WHOLE_READ_BYTES);
  MemPool pool;
  TermsEnum terms(pool, segment.postingsReader(), *record);
  std::vector<std::string> lastInBlock, beforeInline;
  std::string previous;
  bool previousInline = true;
  while (terms.nextTerm()) {
    std::string term((std::string_view)terms.term());
    bool inlined = terms.docFreq() == 1 && terms.totalTermFreq() == 1;
    if (inlined && !previousInline && beforeInline.size() < 4) beforeInline.push_back(previous);
    if (!inlined && terms.ord() % Postings::TERMS_BLOCK_SIZE == Postings::TERMS_BLOCK_SIZE - 1
        && term.starts_with("f") && lastInBlock.size() < 4) {
      lastInBlock.push_back(term);
    }
    previous = term;
    previousInline = inlined;
  }
  ASSERT_EQ(4u, lastInBlock.size());
  ASSERT_EQ(4u, beforeInline.size());

  // Each picked term with the word that follows it in some document.
  std::vector<std::pair<std::string, std::string>> phrases{{"common", "late"}};
  for (const auto& list : {lastInBlock, beforeInline}) {
    for (const auto& term : list) {
      for (const auto& body : bodies) {
        auto at = body.find(" " + term + " ");
        if (at == std::string::npos) continue;
        auto start = at + term.size() + 2;
        auto end = body.find(' ', start);
        phrases.emplace_back(term, body.substr(start, end - start));
        break;
      }
    }
  }
  ASSERT_EQ(9u, phrases.size());
  auto run = [](CollectionHelper& h, const std::pair<std::string, std::string>& phrase) {
    auto req = localReq(h.getSearchEngine());
    req->collection("main").topDocs().phraseQuery("body_w", {phrase.first, phrase.second})
        .fields({"id", "_score_"}).limit(1000).withStats();
    req->execute();
    EXPECT_OK(req);
    std::vector<std::string> hits;
    for (const auto& doc : req->getDocs()) hits.push_back(docToString(doc));
    return std::pair(req->getMatchCount(), hits);
  };
  for (const auto& phrase : phrases) {
    auto expected = run(resident, phrase);
    EXPECT_GT(expected.first, 0) << phrase.first << " " << phrase.second;
    EXPECT_EQ(expected, run(lazy, phrase)) << phrase.first << " " << phrase.second;
  }
}

// A term set's point lookups give the forward walk's answer on lazy storage:
// across the switch to the whole dictionary past POINT_READS (including a
// hit right at it), with misses and terms outside the dictionary's bounds.
// Each trial has a fresh node: once a segment holds the dictionary, every
// later enum walks forward from its first lookup.
TEST_F(DeclaredReadsTest, termSetPointLookupsMatchTheDictionary) {
  std::vector<std::string> all;
  std::vector<Doc> docs;
  for (uint64_t i = 0; i < 20000; ++i) {
    all.push_back(std::format("{:016x}", i * 0x9e3779b97f4a7c15ULL));
    docs.push_back(flatdoc("id", std::to_string(i), "tag_s", all.back()));
  }
  std::set<std::string> present(all.begin(), all.end());
  std::mt19937_64 rng(0x7e57);
  auto trial = [&](std::vector<std::string> candidates) {
    std::ranges::sort(candidates);
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    std::vector<std::string> expected;
    for (const auto& term : candidates) if (present.contains(term)) expected.push_back(term);
    LuxirNode node(lazyConfig());
    CollectionHelper h(node, "main");
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    auto& segment = reader->segments().front();
    const auto* record = segment.postingsReader().fieldInfo("tag_s");
    ASSERT_GT(record->terms()->dictionaryBytes, field_parts::WHOLE_READ_BYTES);
    std::vector<std::string_view> views(candidates.begin(), candidates.end());
    MemPool pool;
    TermsEnum terms(pool, segment.postingsReader(), *record);
    ExplicitTermsEnum selected(terms, views);
    std::vector<std::string> actual;
    while (selected.next()) {
      actual.emplace_back(selected.termView());
      EXPECT_EQ(1, selected.terms().docFreq());
    }
    EXPECT_EQ(expected, actual);
  };
  auto hit = [&] { return all[rng() % all.size()]; };
  auto miss = [&] { return std::format("{:016x}", rng()); };
  // Twelve hits: the ninth lookup switches, so hits sit at and after it.
  std::vector<std::string> hits;
  for (int i = 0; i < 12; ++i) hits.push_back(hit());
  trial(hits);
  // Before the first term and after the last, around hits and misses.
  trial({"!", hit(), miss(), hit(), "~~"});
  for (int round = 0; round < 8; ++round) {
    std::vector<std::string> candidates;
    auto count = 1 + rng() % 20;
    for (size_t i = 0; i < count; ++i) {
      switch (rng() % 4) {
        case 0: candidates.push_back(miss()); break;
        case 1: candidates.push_back(hit() + "0"); break;  // just past a term
        default: candidates.push_back(hit()); break;
      }
    }
    if (rng() % 2) candidates.push_back("!");
    if (rng() % 2) candidates.push_back("~~");
    trial(candidates);
  }
}

// A term's statistics come from its blocks: they hold no postings in any
// segment, and a docs enum acquires its segment's docs when it is built.
TEST_F(DeclaredReadsTest, termStatisticsHoldNoPostings) {
  LuxirNode node(lazyConfig());
  CollectionHelper h(node, "main");
  index(h, 2);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  auto docsHeld = [&](IndexReader::Segment& segment) {
    const auto* record = segment.postingsReader().fieldInfo("body_w");
    return segment.segmentCore().held(record->terms()->runs.front().docs);
  };
  MemPool pool;
  TermFactsCache cache(pool, *reader);
  auto* field = cache.getCachedFieldInfo("body_w");
  ASSERT_NE(nullptr, field);
  auto* term = cache.getCachedTerminfo(*field, "hay");
  ASSERT_NE(nullptr, term);
  EXPECT_EQ(4, term->termStats.docFreq);
  for (auto& segment : reader->segments()) EXPECT_FALSE(docsHeld(segment)) << segment.ord;
  auto& segment = reader->segments()[1];
  auto* docs = term->useDocsEnum<DocsEnumTier::DOCS>(pool, segment);
  ASSERT_NE(nullptr, docs);
  EXPECT_NE(DocsOnlyEnum::END, docs->advance(0));
  EXPECT_TRUE(docsHeld(segment));
  EXPECT_FALSE(docsHeld(reader->segments()[0]));
}

namespace {

// A segment per day from `first` to `last`; day d has d of its four
// documents with "needle", so a term's statistics differ by segment.
void indexDays(CollectionHelper& h, int first, int last) {
  for (int day = first; day <= last; ++day) {
    std::vector<Doc> docs;
    for (int i = 0; i < 4; ++i) {
      docs.push_back(flatdoc("id", std::format("{}-{}", day, i), "when_dt", std::format("2026-01-0{}", day),
                             "body_w", i < day ? "needle hay" : "hay hay"));
    }
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
}

enum class DayQuery { BOOLEAN_FILTER, TOP_DOCS_FILTER, PHRASE };

// The hits with their scores, and the rounds the search waited on.
std::pair<std::vector<std::string>, uint64_t> lastDay(CollectionHelper& h, DayQuery kind) {
  auto req = localReq(h.getSearchEngine());
  auto& q = req->collection("main").profile().topDocs().fields({"id", "_score_"}).withStats();
  auto& mr = q.mr();
  auto filter = qb::range(mr, "when_dt", qb::valStr(mr, "2026-01-04"), nullptr, nullptr, nullptr);
  switch (kind) {
    case DayQuery::BOOLEAN_FILTER:
      qb::setQuery(q, qb::boolean(mr, {qb::match(mr, "body_w", "needle")}, {}, {}, {filter}));
      break;
    case DayQuery::TOP_DOCS_FILTER: q.matchQuery("body_w", "needle").filter(filter); break;
    case DayQuery::PHRASE: q.phraseQuery("body_w", {"needle", "hay"}).filter(filter); break;
  }
  req->execute();
  EXPECT_OK(req);
  std::vector<std::string> hits;
  for (const auto& doc : req->getDocs()) hits.push_back(docToString(doc));
  return {hits, req->responses.back()->proto.profile.value_or(api::ExecutionProfile{}).io_acquire_rounds};
}

}  // namespace

// A match or phrase with a date filter that excludes every segment but the
// last reads postings, positions and norms only there, declared ahead in a
// batch, whether the filter is a Boolean clause or a TopDocs filter. Its
// scores equal the resident ones, whose statistics cover every segment, and
// it waits on no more rounds than over the last segment alone.
TEST_F(DeclaredReadsTest, prunedSegmentsReadNoPostings) {
  LuxirConfig ramConfig;
  LuxirNode ram(ramConfig);
  CollectionHelper resident(ram, "main");
  indexDays(resident, 1, 4);
  for (auto kind : {DayQuery::BOOLEAN_FILTER, DayQuery::TOP_DOCS_FILTER, DayQuery::PHRASE}) {
    SCOPED_TRACE((int)kind);
    auto expected = lastDay(resident, kind).first;
    ASSERT_EQ(4u, expected.size());
    uint64_t alone;
    {
      LuxirNode node(lazyConfig());
      CollectionHelper h(node, "main");
      indexDays(h, 4, 4);  // the segment the filter keeps, alone
      alone = lastDay(h, kind).second;
    }
    LuxirNode node(lazyConfig());
    CollectionHelper h(node, "main");
    indexDays(h, 1, 4);
    {
      std::lock_guard lock(deferral.mutex);
      deferral.batched.clear();
    }
    auto [hits, rounds] = lastDay(h, kind);
    EXPECT_EQ(expected, hits);
    EXPECT_LE(rounds, alone);
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(4u, reader->segments().size());
    for (auto& segment : reader->segments()) {
      const auto* record = segment.postingsReader().fieldInfo("body_w");
      const auto& run = record->terms()->runs.front();
      auto norms = record->normsValues(segment.maxDoc());
      auto& core = segment.segmentCore();
      bool kept = std::string_view(segment.postingsReader().fieldInfo("id")->dictionaryBounds()->lower) == "4-0";
      SCOPED_TRACE(segment.ord);
      EXPECT_EQ(kept, core.held(run.docs));
      EXPECT_EQ(kept && kind == DayQuery::PHRASE, core.held(run.positions));
      EXPECT_EQ(kept, core.held(norms));
      if (kept) {
        EXPECT_TRUE(deferral.wasBatched(run.docs));
        EXPECT_TRUE(deferral.wasBatched(norms));
        EXPECT_EQ(kind == DayQuery::PHRASE, deferral.wasBatched(run.positions));
      }
    }
  }
}
