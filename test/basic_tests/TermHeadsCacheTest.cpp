// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "luxir/query/FuzzyQuery.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/search/Collector.h"
#include "luxir/search/TermHeadsCache.h"
#include "luxir/util/Signal.h"
#include "luxir/util/luxir_util.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestReadScope.h"
#include "test/TestTermHeads.h"

using namespace luxir;
using namespace luxir::test;

// Random words in two fields. A reader without the node's caches walks the same
// segments.
class TermHeadsCacheTest : public LuxirTest {
protected:
  static constexpr std::string_view FIELDS[] = {"title_w", "body_w"};

  CollectionHelper helper{"main"};
  std::mt19937 rng{(uint32_t)rng_seed};  // --gtest_random_seed gives others
  TermHeadsCache& cache = luxirNode->getTermHeads();
  std::shared_ptr<IndexReader> reader;
  std::shared_ptr<IndexReader> walking;

  std::string word(size_t atLeast = 2, size_t atMost = 9, uint32_t letters = 5) {
    std::string out;
    for (size_t n = atLeast + rng() % (atMost - atLeast + 1); n > 0; n--) out += (char)('a' + rng() % letters);
    return out;
  }

  ReaderManager& readers() { return helper.getIndexWriter()->snapshots.readers; }

  void open() {
    auto& writer = *helper.getIndexWriter();
    reader = readers().getReader();
    walking = std::make_shared<IndexReader>(writer.dir, *writer.snapshots.snapshot());
  }

  void clear() {
    helper.clear();
    helper.getIndexWriter()->setMergeFactor(100);
  }

  // Adds a segment with so many words in one field.
  void addTerms(const std::string& field, int terms) {
    static constexpr int WORDS = 1000;
    std::vector<Doc> docs;
    while (terms > 0) {
      std::string text;
      for (int i = 0; i < WORDS && terms > 0; i++, terms--) text += word(8, 8, 26) + " ";
      docs.push_back(flatdoc("id", word(20, 20), field, text));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    // If the commit opened no reader, this does and asks for tables.
    reader = readers().getReader();
    cache.waitIdle();
  }

  void index(size_t segments, int docs = 150) {
    clear();
    int id = 0;
    for (size_t s = 0; s < segments; s++) {
      std::vector<Doc> batch;
      for (int i = 0; i < docs; i++) {
        std::string body = word();
        for (size_t n = rng() % 4; n > 0; n--) body += " " + word();
        batch.push_back(flatdoc("id", std::to_string(id++), "title_w", word(), "body_w", body));
      }
      ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
    }
    open();
    ASSERT_EQ(segments, reader->segments().size());
  }

  struct Search {
    std::string field, term;
    int edits, prefix, expansions;
    bool swaps;
    FuzzyRewrite rewrite;
  };

  Search randomSearch() {
    return {std::string(FIELDS[rng() % 2]), word(), 1 + (int)(rng() % 2), (int)(rng() % 5),
            rng() % 2 ? 3 : 0, rng() % 4 != 0, (FuzzyRewrite)(rng() % 4)};
  }

  // Every match with its score.
  static std::vector<std::pair<int64_t, float>> run(IndexReader& in, const Search& s) {
    MemPool pool;
    Query::Context context(pool, in);
    FuzzyQuery query(s.field, s.term, s.edits, s.prefix, s.expansions, 1.0f, std::nullopt, s.swaps, s.rewrite);
    auto* weight = query.createWeight(context, Query::NEED_SCORES);
    std::vector<std::pair<int64_t, float>> found;
    for (auto& segment : context.topReader.segments()) {
      auto* scorer = weight->createScorer(pool, segment);
      if (!scorer) continue;
      for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
        found.push_back({segment.base + doc, scorer->score()});
      }
    }
    return found;
  }

  size_t expectSameAsWalk(int searches) {
    size_t found = 0;
    for (int i = 0; i < searches; i++) {
      auto s = randomSearch();
      auto expected = run(*walking, s);
      EXPECT_EQ(expected, run(*reader, s)) << s.field << ' ' << s.term << ' ' << s.edits;
      found += expected.size();
    }
    return found;
  }

  size_t tables() { return cache.stats().tables; }

  // How many builds ended so.
  static uint64_t builds(MetricOutcome outcome) {
    return luxirNode->metrics->counts().activities[metricActivity(MetricStage::FUZZY_TABLE_BUILD)].completed[(size_t)outcome];
  }

  // Searches one segment. Whether there is a table for it.
  bool lookUp(std::string_view field, int edits, int prefixLength = 0, size_t ord = 0, TermHeadsSearch&& search = {}) {
    auto& segment = reader->segments()[ord];
    auto& info = *segment.postingsReader().fieldInfo(field);
    MemPool pool;
    TermsEnum te(pool, segment.postingsReader(), info);
    return search.find(*reader, segment, info, te, SimilarPattern("abcde", edits, false, true, prefixLength)).get() != nullptr;
  }

  // One search of all segments. How many have a table.
  size_t search(std::string_view field) {
    size_t found = 0;
    TermHeadsSearch search;
    for (auto& segment : reader->segments()) {
      auto* info = segment.postingsReader().fieldInfo(field);
      if (!info) continue;
      MemPool pool;
      TermsEnum te(pool, segment.postingsReader(), *info);
      found += search.find(*reader, segment, *info, te, SimilarPattern("abcde", 2)).get() != nullptr;
    }
    cache.waitIdle();
    return found;
  }

  // The same after others that had the tables built.
  size_t searchAgain(std::string_view field) {
    for (int i = 0; i < 2; i++) search(field);
    return search(field);
  }
};

TEST_F(TermHeadsCacheTest, sameAsWalk) {
  SmallTermHeads tables;
  size_t found = 0;
  for (size_t segments = 1; segments <= 4; segments++) {
    index(segments);
    EXPECT_EQ(0u, this->tables());
    tables.build(*reader);
    size_t built = this->tables();
    EXPECT_EQ(segments * 3, built);  // with the ids
    found += expectSameAsWalk(60);

    // Deletes leave the segments and their tables.
    for (int i = 0; i < 40; i++) helper.deleteById(std::to_string(rng() % (segments * 150)));
    helper.commit();
    open();
    EXPECT_EQ(built, this->tables());
    found += expectSameAsWalk(60);
  }
  EXPECT_GT(found, 1000u);

  // A merge takes the tables with the segments. The new one gets its own.
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  open();
  ASSERT_EQ(1u, reader->segments().size());
  cache.waitIdle();
  EXPECT_EQ(3u, this->tables());
  expectSameAsWalk(60);
}

// Segments get tables for the fields that were searched, before a search asks.
TEST_F(TermHeadsCacheTest, followsRefresh) {
  SmallTermHeads tables;
  index(2);
  lookUp("body_w", 2);
  cache.waitIdle();
  EXPECT_EQ(0u, this->tables());  // Once is not enough.
  lookUp("body_w", 2);
  cache.waitIdle();
  EXPECT_EQ(1u, this->tables());
  ASSERT_TRUE(helper.index(flatdoc("id", "new", "title_w", "abc", "body_w", "abc abcd"), UpdateMessage::COMMIT).success);
  open();
  ASSERT_EQ(3u, reader->segments().size());
  cache.waitIdle();
  EXPECT_EQ(3u, this->tables());
  EXPECT_TRUE(lookUp("body_w", 1, 0, 1));
  EXPECT_TRUE(lookUp("body_w", 1, 0, 2));
  EXPECT_FALSE(lookUp("title_w", 1, 0, 2));

  // An idle field keeps its tables until there is memory pressure.
  auto& snapshot = *readers().snapshot();
  readers().termHeads->published(snapshot);
  EXPECT_EQ(3u, this->tables());
  readers().termHeads->published(snapshot, TermHeadsField::Clock::now() + std::chrono::minutes(61));
  EXPECT_EQ(3u, this->tables());
}

// A search on a reader from before the last commit uses the tables there are. It
// brings none back for segments that are merged away, and does not count.
TEST_F(TermHeadsCacheTest, oldReader) {
  SmallTermHeads tables;
  index(3);
  EXPECT_EQ(3u, searchAgain("body_w"));
  auto old = reader;
  auto built = builds(MetricOutcome::OK);
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  open();
  cache.waitIdle();
  EXPECT_EQ(1u, this->tables());
  EXPECT_EQ(1u, builds(MetricOutcome::OK) - built);

  std::swap(old, reader);
  readers().termHeads->opened(*reader);
  for (auto field : FIELDS) EXPECT_EQ(0u, searchAgain(field));
  EXPECT_EQ(1u, this->tables());
  std::swap(old, reader);
  EXPECT_FALSE(lookUp("title_w", 2));  // Is the first one.
  cache.waitIdle();
  EXPECT_FALSE(lookUp("title_w", 2));

  // The segment that both have keeps its table for both.
  old = reader;
  ASSERT_TRUE(helper.index(flatdoc("id", "new", "body_w", "abc"), UpdateMessage::COMMIT).success);
  EXPECT_LT(old->commitId(), readers().getReader()->commitId());
  EXPECT_TRUE(lookUp("body_w", 2));
}

// However many queries of a request search a field for similar terms, and in
// whichever of its operations, that is one search.
TEST_F(TermHeadsCacheTest, requestIsOneSearch) {
  SmallTermHeads tables;
  index(2);
  for (size_t requests = 1; requests <= 2; requests++) {
    auto req = localReq(helper.getSearchEngine());
    ASSERT_TRUE(api::read_json(req->rawRequest(), R"({"collection": "main", "ops": {
        "both": {"top_docs": {"query": {"boolean": {"optional": [
            {"fuzzy": {"field": "body_w", "term": "abcde", "max_edits": 2, "prefix_length": 0}},
            {"fuzzy": {"field": "body_w", "term": "bcdea", "max_edits": 2, "prefix_length": 0}}]}}}},
        "other": {"top_docs": {"query": {"fuzzy": {"field": "body_w", "term": "cdeab", "max_edits": 2, "prefix_length": 0}}}}
      }})", req->mr));
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    cache.waitIdle();
    EXPECT_EQ(requests < 2 ? 0u : 2u, this->tables());
  }
}

// An idle collection closes its segments. Tables and demand stay, and each
// segment gets one table.
TEST_F(TermHeadsCacheTest, keepsTablesWhileIdle) {
  SmallTermHeads tables;
  index(3);
  auto idleAfter = std::exchange(readers().idleAfterUs, 0);
  auto restore = scope_guard([&] { readers().idleAfterUs = idleAfter; });
  auto built = builds(MetricOutcome::OK);
  for (size_t round = 0; round < 5; round++) {
    reader = readers().getReader();
    ASSERT_EQ(3 + round, reader->segments().size());
    cache.waitIdle();
    EXPECT_EQ(round < 2 ? 0 : 3 + round, search("body_w"));
    EXPECT_EQ(round < 1 ? 0 : 3 + round, this->tables());
    reader.reset();
    walking.reset();
    ASSERT_TRUE(helper.index(flatdoc("id", "r" + std::to_string(round), "body_w", word()), UpdateMessage::COMMIT).success);
    EXPECT_EQ(nullptr, readers().indexReader.load());
  }
  EXPECT_EQ(7u, builds(MetricOutcome::OK) - built);

  // The tables of segments that are merged away go although no reader opens.
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  EXPECT_EQ(nullptr, readers().indexReader.load());
  EXPECT_EQ(0u, this->tables());
}

TEST_F(TermHeadsCacheTest, countsMemory) {
  SmallTermHeads tables;
  clear();
  size_t before = cache.stats().bytes;
  index(2);
  EXPECT_EQ(before, cache.stats().bytes);
  tables.build(*reader);
  size_t bytes = 0;
  forEachDictionary(*reader, [&](const Segment& segment, const DecodedFieldRecord& field) {
    MemPool pool;
    TermsEnum terms(pool, segment.postingsReader(), field);
    bytes += buildTermHeads(terms).size();
  });
  EXPECT_GE(cache.stats().bytes - before, bytes);
  EXPECT_LT(cache.stats().bytes - before, bytes + bytes / 4);

  reader.reset();
  walking.reset();
  clear();
  EXPECT_EQ(before, cache.stats().bytes);
}

TEST_F(TermHeadsCacheTest, buildsOnEvidence) {
  std::vector<Doc> docs;
  for (int i = 0; i < 100; i++) {
    std::string text[2];
    for (int n = 0; n < 200; n++) for (auto& t : text) t += word() + word() + " ";
    docs.push_back(flatdoc("id", std::to_string(i), "title_w", text[0], "body_w", text[1], "lead_w", text[1],
                           "note_w", word()));
  }
  clear();
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  open();
  ASSERT_GT(reader->segments()[0].postingsReader().fieldInfo("body_w")->indexedTotals().numTerms, 15000);

  // Lookups that need no table, a small dictionary, and one that is small
  // behind an exact lead.
  EXPECT_FALSE(lookUp("body_w", 0));
  EXPECT_FALSE(lookUp("note_w", 2));
  for (int i = 0; i < 200; i++) EXPECT_FALSE(lookUp("body_w", 1, 3));
  cache.waitIdle();
  EXPECT_EQ(0u, tables());

  // One edit: after some searches, and more of them behind an exact lead.
  auto searches = [&](std::string_view field, int prefixLength) {
    int count = 0;
    for (; count < 100 && !lookUp(field, 1, prefixLength); count++) cache.waitIdle();
    return count;
  };
  int all = searches("title_w", 0);
  EXPECT_GT(all, 10);
  EXPECT_LT(all, 20);
  EXPECT_EQ(1u, tables());
  int some = searches("lead_w", 1);
  EXPECT_GT(some, all);
  EXPECT_LT(some, 100);

  // Two edits: the second search. A request with several words is one.
  {
    TermHeadsSearch search;
    auto& postings = reader->segments()[0].postingsReader();
    auto& field = *postings.fieldInfo("body_w");
    MemPool pool;
    TermsEnum te(pool, postings, field);
    for (const char* typed : {"abcde", "bcdea", "cdeab"}) {
      EXPECT_FALSE(search.find(*reader, reader->segments()[0], field, te, SimilarPattern(typed, 2)).get());
      cache.waitIdle();
    }
  }
  EXPECT_FALSE(lookUp("body_w", 2));
  cache.waitIdle();
  EXPECT_TRUE(lookUp("body_w", 1));
  EXPECT_TRUE(lookUp("body_w", 1, 1));
  EXPECT_FALSE(lookUp("body_w", 1, 3));
  EXPECT_FALSE(lookUp("body_w", 1, 4));
}

TEST_F(TermHeadsCacheTest, searchesWhileBuilding) {
  SmallTermHeads tables;
  std::atomic<int> begun = 0;
  Signal::listen("termHeadsBuild", [&](void*, void*, void*) -> void* {
    if (begun++ % 3 == 0) throw std::runtime_error("not now");
    return nullptr;
  });
  auto unlisten = scope_guard([&] {
    cache.waitIdle();
    Signal::unlisten("termHeadsBuild");
  });
  for (int round = 0; round < 3; round++) {
    index(4);
    std::vector<Search> searches;
    std::vector<std::vector<std::pair<int64_t, float>>> expected;
    for (int i = 0; i < 40; i++) {
      searches.push_back(randomSearch());
      expected.push_back(run(*walking, searches.back()));
    }
    std::vector<std::jthread> threads;
    for (size_t t = 0; t < 8; t++) {
      threads.emplace_back([&, t] {
        TestReadScope scope;
        for (size_t i = 0; i < searches.size(); i++) {
          size_t at = (i * 7 + t * 5) % searches.size();
          EXPECT_EQ(expected[at], run(*reader, searches[at]));
        }
      });
    }
    threads.clear();
    cache.waitIdle();
    // One build for each dictionary that was searched, and none again soon after it failed.
    EXPECT_EQ(8, begun.exchange(0));
    EXPECT_EQ(5u, this->tables());
  }
}

// Tables beyond the limit are refused, unless they save clearly more than those
// that would have to go.
TEST_F(TermHeadsCacheTest, staysWithinLimit) {
  SmallTermHeads tables;
  index(2);
  auto start = cache.stats();
  cache.setMaxBytes(start.bytes + 100);
  tables.build(*reader);
  EXPECT_EQ(0u, this->tables());
  EXPECT_EQ(6u, cache.stats().refused - start.refused);
  EXPECT_EQ(start.bytes, cache.stats().bytes);
  expectSameAsWalk(20);

  // Room for all but one.
  cache.setMaxBytes(TermHeadsCache::UNLIMITED);
  index(3);
  EXPECT_EQ(3u, searchAgain("body_w"));
  uint64_t bytes = cache.stats().bytes;
  cache.setMaxBytes(0);
  cache.setMaxBytes(bytes - 10);
  start = cache.stats();
  EXPECT_EQ(2u, searchAgain("body_w"));
  EXPECT_EQ(1u, cache.stats().refused - start.refused);

  // The third is tried again when the field is searched twice as much, and at
  // once when it fits.
  for (int i = 0; i < 100; i++) EXPECT_EQ(2u, search("body_w"));
  EXPECT_LE(cache.stats().refused - start.refused, 8u);
  EXPECT_EQ(0u, cache.stats().evicted - start.evicted);
  cache.setMaxBytes(bytes);
  EXPECT_EQ(2u, search("body_w"));
  EXPECT_EQ(3u, search("body_w"));
  EXPECT_EQ(0u, cache.stats().evicted - start.evicted);
  cache.setMaxBytes(0);
  cache.setMaxBytes(bytes - 10);
  EXPECT_EQ(2u, searchAgain("body_w"));

  // A build that fails has not cost another table its place.
  Signal::listen("termHeadsBuild", [&](void*, void*, void*) -> void* { throw std::runtime_error("not now"); });
  auto unlisten = scope_guard([&] { Signal::unlisten("termHeadsBuild"); });
  for (int i = 0; i < 500; i++) lookUp("title_w", 2);
  cache.waitIdle();
  EXPECT_EQ(2u, this->tables());
  Signal::unlisten("termHeadsBuild");
  cache.setMaxBytes(cache.stats().bytes + 100);
  start = cache.stats();

  // A field that is searched much more takes the place.
  EXPECT_FALSE(lookUp("title_w", 2, 0, 1));
  cache.waitIdle();
  EXPECT_TRUE(lookUp("title_w", 2, 0, 1));
  EXPECT_EQ(1u, cache.stats().evicted - start.evicted);
  EXPECT_LE(cache.stats().bytes, cache.stats().maxBytes);
}

// The tables that a search takes stay while it lives, also after they are evicted.
TEST_F(TermHeadsCacheTest, searchKeepsItsTables) {
  SmallTermHeads tables;
  index(3);
  auto before = cache.stats().bytes;
  EXPECT_EQ(3u, searchAgain("body_w"));
  auto bytes = cache.stats().bytes - before;
  auto evicted = cache.stats().evicted;
  {
    TermHeadsSearch search;
    for (auto& segment : reader->segments()) {
      auto& postings = segment.postingsReader();
      auto& field = *postings.fieldInfo("body_w");
      MemPool pool;
      TermsEnum te(pool, postings, field);
      SimilarPattern pattern("abcde", 2);
      auto similar = [&](const TermHeads* table) {
        int64_t found = 0;
        visitSimilar(pool, te, table, pattern, nullptr, [&](const SimilarRange& range) { found += range.hi - range.lo; });
        return found;
      };
      auto table = search.find(*reader, segment, field, te, pattern);
      cache.setMaxBytes(1);
      EXPECT_LE(evicted + 3, cache.stats().evicted);
      EXPECT_EQ(bytes, cache.stats().bytes);
      ASSERT_NE(nullptr, table.get());
      EXPECT_EQ(similar(nullptr), similar(table.get()));
    }
    EXPECT_EQ(0u, this->search("body_w"));
  }
  EXPECT_EQ(0u, cache.stats().bytes);
}

// However many small tables come, together they save less than a large one, which
// is the worst for its size.
TEST_F(TermHeadsCacheTest, smallTablesDoNotEvictLargeOnes) {
  clear();
  auto start = cache.stats();
  auto restore = scope_guard([&] {
    cache.waitIdle();
    cache.setMaxBytes(start.maxBytes);
  });
  cache.setMaxBytes(start.bytes + 935'871);
  addTerms("body_w", 200'000);
  ASSERT_EQ(1u, searchAgain("body_w"));
  size_t room = cache.stats().maxBytes - cache.stats().bytes;
  for (size_t refresh = 1; refresh <= 8; refresh++) {
    size_t before = cache.stats().bytes;
    addTerms("body_w", 6'000);
    if (refresh == 1) room /= cache.stats().bytes - before;
    EXPECT_EQ(1 + std::min(refresh, room), tables()) << refresh;
    EXPECT_TRUE(lookUp("body_w", 1));
    EXPECT_EQ(0u, cache.stats().evicted - start.evicted);
  }
  EXPECT_GE(room, 3u);

  // The large one also comes back where small ones are.
  cache.setMaxBytes(start.bytes);
  EXPECT_EQ(0u, tables());
  cache.setMaxBytes(start.bytes + 935'871);
  for (size_t ord = 1; ord <= 5; ord++) lookUp("body_w", 1, 0, ord);
  cache.waitIdle();
  EXPECT_EQ(5u, tables());
  {
    // This search holds the small ones, so the build that it asks for finds no room.
    TermHeadsSearch search;
    EXPECT_FALSE(lookUp("body_w", 1, 0, 0, std::move(search)));
    cache.waitIdle();
  }
  EXPECT_FALSE(lookUp("body_w", 1));
  cache.waitIdle();
  EXPECT_TRUE(lookUp("body_w", 1));
}

// With room for half of the tables, some fields that are searched as much as each
// other do not take turns.
TEST_F(TermHeadsCacheTest, tablesDoNotTakeTurns) {
  SmallTermHeads tables;
  index(4);
  auto searchBoth = [&] {
    for (int i = 0; i < 5; i++) for (auto field : FIELDS) searchAgain(field);
  };
  searchBoth();
  EXPECT_EQ(8u, this->tables());
  uint64_t bytes = cache.stats().bytes;
  cache.setMaxBytes(0);
  cache.setMaxBytes(bytes / 2);
  auto start = cache.stats();
  for (int refresh = 0; refresh < 4; refresh++) {
    searchBoth();
    auto settled = cache.stats();
    auto built = builds(MetricOutcome::OK);
    EXPECT_GT(settled.tables, 2u);
    searchBoth();
    EXPECT_EQ(cache.stats().evicted, settled.evicted);
    EXPECT_EQ(builds(MetricOutcome::OK), built);
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(refresh), "title_w", word(), "body_w", word()), UpdateMessage::COMMIT).success);
    open();
  }
  EXPECT_GT(cache.stats().refused, start.refused);
}

// Tables come and go under searches.
TEST_F(TermHeadsCacheTest, evictsUnderSearches) {
  SmallTermHeads tables;
  index(4);
  std::vector<Search> searches;
  std::vector<std::vector<std::pair<int64_t, float>>> expected;
  for (int i = 0; i < 40; i++) {
    searches.push_back(randomSearch());
    expected.push_back(run(*walking, searches.back()));
  }
  tables.build(*reader);
  auto start = cache.stats();
  auto built = builds(MetricOutcome::OK);
  std::atomic<int> searching = 8;
  std::vector<std::jthread> threads;
  for (size_t t = 0; t < 8; t++) {
    threads.emplace_back([&, t] {
      TestReadScope scope;
      for (size_t i = 0; i < 4 * searches.size(); i++) {
        size_t at = (i * 7 + t * 5) % searches.size();
        EXPECT_EQ(expected[at], run(*reader, searches[at]));
      }
      searching--;
    });
  }
  while (searching > 0) {
    cache.setMaxBytes(0);
    cache.setMaxBytes(TermHeadsCache::UNLIMITED);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  threads.clear();
  auto end = cache.stats();
  EXPECT_GT(builds(MetricOutcome::OK), built);
  EXPECT_GT(end.evicted, start.evicted);
  EXPECT_GT(end.lookupsWith, start.lookupsWith);
  EXPECT_GT(end.lookupsWithout, start.lookupsWithout);

  cache.waitIdle();
  cache.setMaxBytes(0);
  EXPECT_EQ(0u, this->tables());
  EXPECT_EQ(0u, searchAgain("body_w"));
}

// Segments come and go while their tables are looked up, built and evicted.
TEST_F(TermHeadsCacheTest, searchesDuringRefreshes) {
  SmallTermHeads tables;
  index(3);
  std::vector<std::string> words;
  for (int i = 0; i < 50; i++) words.push_back(word());
  auto start = cache.stats();
  auto built = builds(MetricOutcome::OK);
  std::atomic<bool> stop = false;
  std::vector<std::jthread> threads;
  for (size_t t = 0; t < 6; t++) {
    threads.emplace_back([&, t] {
      TestReadScope scope;
      for (size_t i = t * 7; !stop; i++) {
        SimilarPattern pattern(words[i % words.size()], 1 + (int)(i % 2), false, true, (int)(i % 3));
        auto current = readers().getReader();
        TermHeadsSearch search;
        for (auto& segment : current->segments()) {
          auto& postings = segment.postingsReader();
          auto& field = *postings.fieldInfo("body_w");
          MemPool pool;
          TermsEnum terms(pool, postings, field);
          auto similar = [&](const TermHeads* table) {
            std::vector<std::pair<int64_t, int>> found;
            visitSimilar(pool, terms, table, pattern, nullptr, [&](const SimilarRange& range) {
              for (int64_t ord = range.lo; ord < range.hi; ord++) found.push_back({ord, range.edits});
            });
            return found;
          };
          auto table = search.find(*current, segment, field, terms, pattern);
          EXPECT_EQ(similar(nullptr), similar(table.get()));
        }
      }
    });
  }
  for (int i = 0; i < 30; i++) {
    auto id = std::to_string(i);
    ASSERT_TRUE(helper.index(flatdoc("id", id, "title_w", word(), "body_w", word() + " " + word()), UpdateMessage::COMMIT).success);
    if (i % 10 == 9) {
      CollectionHelper::UpdateBuilder merge;
      ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
    }
    if (i % 4 == 3) {
      cache.setMaxBytes(0);
      cache.setMaxBytes(TermHeadsCache::UNLIMITED);
    }
  }
  stop = true;
  threads.clear();
  auto end = cache.stats();
  EXPECT_GT(builds(MetricOutcome::OK), built);
  EXPECT_GT(end.evicted, start.evicted);
  EXPECT_GT(end.lookupsWith, start.lookupsWith);
}

// A collection is deleted while one of its tables is built.
TEST_F(TermHeadsCacheTest, collectionIsDeleted) {
  SmallTermHeads tables;
  clear();
  auto start = cache.stats();
  // The first build is the only one of its batch, so it holds the thread that
  // builds and no other. A thread that waits in the arena, as the deletion does,
  // may help with the builds of a batch.
  std::atomic<int> state = 0;  // 1: a build has begun, 2: it may go on.
  Signal::listen("termHeadsBuild", [&](void*, void*, void*) -> void* {
    int none = 0;
    if (state.compare_exchange_strong(none, 1)) {
      state.notify_all();
      state.wait(1);
    }
    return nullptr;
  });
  auto unlisten = scope_guard([&] { Signal::unlisten("termHeadsBuild"); });
  {
    CollectionHelper other("deleted");
    auto addSegment = [&](int id) {
      ASSERT_TRUE(other.index(flatdoc("id", std::to_string(id), "body_w", word()), UpdateMessage::COMMIT).success);
    };
    auto searchAll = [&] {
      run(*other.getIndexWriter()->snapshots.readers.getReader(), {"body_w", "abcde", 2, 0, 0, true, {}});
    };
    addSegment(0);
    for (int i = 0; i < 2; i++) searchAll();
    state.wait(0);
    // These wait in the queue.
    for (int id = 1; id < 3; id++) addSegment(id);
    searchAll();
  }
  luxirNode->deleteCollection("deleted");
  EXPECT_EQ(1, state.load());
  state = 2;
  state.notify_all();
  cache.waitIdle();
  EXPECT_EQ(start.tables, cache.stats().tables);
  EXPECT_EQ(start.bytes, cache.stats().bytes);
  auto builds = luxirNode->metrics->counts().activities[metricActivity(MetricStage::FUZZY_TABLE_BUILD)];
  EXPECT_EQ(builds.started, builds.completed[0] + builds.completed[1] + builds.completed[2]);
}

// A node ends with builds in the queue and under way.
TEST_F(TermHeadsCacheTest, nodeStops) {
  LuxirConfig config;
  config.store.backend = "ram";
  std::atomic<bool> building = false;  // Every build writes it, also those that end with the node.
  std::optional<LuxirNode> node(config);
  node->getTermHeads().minTerms = 0;
  {
    CollectionHelper other(*node, "main");
    for (int s = 0; s < 4; s++) other.index(flatdoc("id", std::to_string(s), "body_w", word()), UpdateMessage::COMMIT);
    Signal::listen("termHeadsBuild", [&](void*, void*, void*) -> void* {
      building = true;
      building.notify_all();
      return nullptr;
    });
    auto current = other.getIndexWriter()->snapshots.readers.getReader();
    for (int i = 0; i < 2; i++) run(*current, {"body_w", "abcde", 2, 0, 0, true, {}});
    building.wait(false);
  }
  node.reset();
  Signal::unlisten("termHeadsBuild");
}
