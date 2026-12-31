// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <latch>
#include <numeric>
#include <thread>

#include "luxir/query/ClosenessSource.h"
#include "luxir/query/MatchNoDocsQuery.h"
#include "luxir/query/PhrasePrefixQuery.h"
#include "luxir/query/PrefixPair.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/QueryBuilder.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/WordRows.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/util/Signal.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestReadScope.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

// Values with "left" and words that begin with "ri". Some of those are in many documents,
// some in one, there also more than once, and in some windows there are few of either.
class PrefixPairTest : public LuxirTest {
protected:
  static constexpr int32_t END = PostingsReader::END;

  CollectionHelper helper{"main"};
  std::mt19937 rng{(uint32_t)rng_seed};
  std::shared_ptr<IndexReader> reader;
  std::vector<std::vector<int32_t>> expected;  // documents with the pair, by segment

  void index(size_t segments) {
    helper.clear();
    helper.getIndexWriter()->setMergeFactor(100);
    expected.assign(segments, {});
    size_t id = 0, endings = 1 + rng() % (rng() % 2 ? 4000 : 10);
    for (auto& having : expected) {
      std::vector<Doc> docs(1 + rng() % 9000);
      unsigned dense = 1 + rng() % 60;
      for (size_t i = 0; i < docs.size(); i++) {
        if (i % 1024 == 0) dense = 1 + rng() % 60;
        std::string text;
        bool left = false, pair = false;
        for (size_t n = 1 + rng() % 12; n > 0; n--) {
          std::string word = "other";
          if (rng() % dense == 0) {
            auto kind = rng() % 8;
            word = kind < 4 ? "left" : kind == 4 ? "right" : kind == 5 ? "ri" : kind == 6 ? "ri" + std::to_string(rng() % endings)
                : "ri" + std::to_string(i) + "once";
          }
          pair |= left && word.starts_with("ri");
          left = word == "left";
          text += word + " ";
        }
        if (pair) having.push_back((int32_t)i);
        docs[i] = flatdoc("id", std::to_string(id++), "body_w", text);
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(segments, reader->segments().size());
  }

  // One segment, where two of three documents have the pair.
  void indexDense() {
    std::vector<Doc> docs(20000);
    for (size_t i = 0; i < docs.size(); i++) docs[i] = flatdoc("id", std::to_string(i), "body_w", i % 3 ? "left right" : "left");
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
  }
};

TEST_F(PrefixPairTest, ranges) {
  SearchOverridesGuard guard(PrefixPair::mostPositions);
  for (int round = 0; round < 8; round++) {
    // In the odd rounds the positions are read in many parts.
    PrefixPair::mostPositions = round % 2 ? 1 + rng() % 100 : 1 << 18;
    index(1 + rng() % 2);
    if (HasFatalFailure()) return;
    MemPool pool;
    Query::Context context(pool, *reader);
    auto& field = *context.getCachedFieldInfo("body_w");
    for (auto& segment : reader->segments()) {
      const auto& having = expected[(size_t)segment.ord];
      std::array<std::unique_ptr<DocSet>, 3> domains;  // all documents, few and many
      for (size_t d = 1; d < domains.size(); d++) {
        std::vector<int32_t> docs;
        for (int32_t doc = 0; doc < segment.maxDoc(); doc++) if (rng() % (d == 1 ? 50 : 3) == 0) docs.push_back(doc);
        if (d == 1) {
          domains[d] = std::make_unique<ArrDocSet>(std::move(docs));
        } else {
          auto bits = std::make_unique<RAMBitDocSet>(segment.maxDoc());
          for (int32_t doc : docs) bits->mutableBits().set(doc);
          domains[d] = std::move(bits);
        }
      }
      for (size_t most : {1, 20, 200}) {
        std::vector<int32_t> cuts{0, segment.maxDoc()};
        while (cuts.size() < most) cuts.push_back((int32_t)(rng() % (uint32_t)segment.maxDoc()));
        std::ranges::sort(cuts);
        std::vector<PrefixPair::Range> ranges;
        std::vector<int32_t> within, found;
        for (size_t i = 1; i < cuts.size(); i += most > 1 ? 2 : 1) {
          ranges.push_back({cuts[i - 1], cuts[i]});
          std::ranges::copy_if(having, std::back_inserter(within), [&](int32_t doc) { return cuts[i - 1] <= doc && doc < cuts[i]; });
        }
        // Positions are read first, or after the endings that are said to be few or many.
        for (auto [positions, ends] : {std::pair(0LL, 0LL), {1LL << 30, 1LL << 40}, {1LL << 40, 0}, {1LL << 40, 1 << 20}}) {
          for (auto& domain : domains) {
            PairSize size{.ends = {.sum = ends}, .leftDocs = positions ? segment.maxDoc() : 0, .leftPositions = positions};
            auto wanted = within;
            if (domain) std::erase_if(wanted, [&](int32_t doc) { return !domain->get(doc); });
            found.clear();
            PrefixPair::read(segment, *field.segInfos.at(segment), "left", "ri", ranges, size,
                             context.planningContext().memoryTracker, domain.get())
                ->forEach([&](int32_t doc) { found.push_back(doc); });
            EXPECT_EQ(wanted, found) << "round " << round << ", ranges " << ranges.size() << ", positions " << positions
                                     << ", ends " << ends << ", domain " << &domain - domains.data();
          }
        }
      }
    }
  }
}

// Behind an open quote, whoever goes on gets documents that were read before he asked for them.
// This guards the answers, which are the same however far is read. It says nothing about the speed.
TEST_F(PrefixPairTest, quotesReadAhead) {
  SearchOverridesGuard guard(PrefixPair::mostPositions);
  for (int round = 0; round < 8; round++) {
    index(1 + rng() % 2);
    if (HasFatalFailure()) return;
    MemPool pool;
    Query::Context context(pool, *reader);
    std::array terms{std::string_view("left")};
    std::array<int32_t, 2> positions{0, 1};
    MatchNoDocsQuery none;
    PhrasePrefixQuery query("body_w", terms, positions, "ri", 0, 0, {}, {}, &none);
    // Without pruning a span grows whatever its positions cost.
    auto* weight = query.createWeight(context, Query::NEED_SCORES | (round % 2 ? 0 : Query::ALLOW_PRUNING));
    for (auto& segment : reader->segments()) {
      const auto& having = expected[(size_t)segment.ord];
      std::vector<float> scores((size_t)segment.maxDoc(), -1);
      auto scorer = [&](size_t most) {
        PrefixPair::mostPositions = most;
        return weight->createScorer(pool, segment);
      };
      std::vector<int32_t> found;
      if (auto* windows = scorer(1)) {  // nothing is read ahead
        for (int32_t doc = windows->next(); doc != END; doc = windows->next()) {
          found.push_back(doc);
          scores[(size_t)doc] = windows->score();
        }
      }
      ASSERT_EQ(having, found);
      for (int walk = 0; walk < 20 && !having.empty(); walk++) {
        auto* ahead = scorer(rng() % 4 ? 1 << 18 : 1 + rng() % 1000);
        float floor = 0;
        int32_t far = 1 << rng() % 14;
        for (int32_t target = 0; target < END;) {
          int32_t doc = rng() % 2 && target ? ahead->next() : ahead->advance(target += (int32_t)(rng() % (uint32_t)far));
          for (int32_t passed : having) {
            if (target <= passed && passed < doc) {
              ASSERT_LT(scores[(size_t)passed], floor) << passed;
            }
          }
          if (doc == END) break;
          ASSERT_EQ(scores[(size_t)doc], ahead->score());
          if (rng() % 16 == 0) ahead->setMinCompetitiveScore(floor = std::max(floor, scores[rng() % scores.size()]));
          target = doc + 1;
        }
      }
    }
  }
}

TEST_F(PrefixPairTest, checkGivenDocuments) {
  CollectionHelper collection("quote_check");
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef schema;
  std::string error;
  ASSERT_TRUE(api::read_json(schema, R"({"fields":{
      "body":{"type":"text","multi":"array","stored":true,"endpos":true,
              "analyzer":{"tokenizer":"whitespace","filters":[{"name":"stop","params":{"words":["of"]}}]}},
      "bare":{"type":"text","multi":"array","stored":false,
              "analyzer":{"tokenizer":"whitespace","filters":[{"name":"stop","params":{"words":["of"]}}]}}
  }})", arena, &error)) << error;
  collection.collection().updateSchema(schema, api::SchemaRequest_::Mode::SET);
  auto writer = collection.getIndexWriter();
  writer->setAutomaticMerges(false);
  for (int seg = 0; seg < 3; ++seg) {
    std::vector<Doc> docs;
    auto add = [&](std::vector<std::string> values) {
      auto doc = flatdoc("id", std::to_string(seg * 500 + docs.size()));
      doc.push_back({"body", values});
      doc.push_back({"bare", std::move(values)});
      docs.push_back(std::move(doc));
    };
    add({"a a s", "a b a sea"});
    add({"a of a sea", "b of a a sea"});
    add({"a a", "sea"});
    add({"a of sun", "a a b sea"});
    add({"a", "sea"});
    add({"a b a", "other"});
    constexpr std::string_view words[] = {"a", "b", "a", "of", "s", "sea", "seed", "sun", "other"};
    for (int i = 0; i < 280; ++i) {
      std::vector<std::string> values;
      for (size_t n = 1 + rng() % 3; n > 0; --n) {
        std::string value;
        for (size_t k = rng() % 11; k > 0; --k) {
          value.append(words[rng() % std::size(words)]);
          value += ' ';
        }
        values.push_back(std::move(value));
      }
      add(std::move(values));
    }
    ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(3u, reader->segments().size());
  auto& cache = luxirNode->getWordRows();
  auto restore = scope_guard([&, limit = cache.limit()] { cache.setMaxBytes(limit); });
  cache.setMaxBytes(8 << 20);
  auto* tables = reader->wordRows();
  ASSERT_NE(nullptr, tables);
  tables->prime(reader->path(), "body");
  tables->opened(*reader);
  cache.waitIdle();

  using Route = ClosenessSource::Route;
  SearchOverridesGuard guard(ClosenessSource::routeForTests, PrefixPair::mostPositions);
  TestReadScope reads;
  std::array<int64_t, 2> assisted{};
  std::string acrossValues = "a ";
  for (int i = 0; i < TextPosition::GAP; ++i) acrossValues += "of ";
  acrossValues += "s";
  constexpr std::string_view noChain = "a of of of of of of of of of of a s";
  const std::string_view quotes[] = {"a s", "a se", "a sea", "a of s", "a a s", "a a se", "a of a sea",
      "a b a s", "a a b se", "b of a a sea", "a z", "missing s", noChain, acrossValues};
  for (auto field : {"body", "bare"}) {
    const bool stored = field == std::string_view("body");
    if (!stored) cache.setMaxBytes(0);
    for (auto text : quotes) {
      SCOPED_TRACE(std::format("{}: {}", field, text));
      MemPool pool;
      Query::Context context(pool, *reader);
      CoerceContext coerce;
      QueryBuilder builder(pool, *reader->schema(), coerce);
      auto* quote = dynamic_cast<PhrasePrefixQuery*>(builder.createOpenPhrasePrefix(field, text));
      ASSERT_NE(nullptr, quote);
      auto* weight = quote->createWeight(context, 0);
      for (auto& segment : reader->segments()) {
        PrefixPair::mostPositions = 1 << 18;
        auto* record = segment.postingsReader().fieldInfo(field);
        ASSERT_NE(nullptr, record);
        std::vector<int32_t> matches;
        if (auto* scorer = weight->createScorer(pool, segment)) {
          for (int32_t doc = scorer->next(); doc != END; doc = scorer->next()) matches.push_back(doc);
        }
        if (text == "a s" || text == acrossValues) { ASSERT_FALSE(matches.empty()); }
        std::vector<int32_t> dense, sparse;
        for (int32_t doc = 0; doc < segment.maxDoc(); ++doc) {
          dense.push_back(doc);
          if (doc < 6 || rng() % 12 == 0) sparse.push_back(doc);
        }
        for (const auto* candidates : {&dense, &sparse}) {
          std::vector<int32_t> want;
          std::ranges::set_intersection(matches, *candidates, std::back_inserter(want));
          for (auto route : {Route::AUTO, Route::CURSORS, Route::WINDOWS, Route::ROWS, Route::TEXT, Route::MIXED}) {
            if (!stored && route != Route::AUTO) continue;
            SCOPED_TRACE(std::format("segment {}, candidates {}, route {}", segment.ord, candidates->size(), (int)route));
            ClosenessSource::routeForTests = route;
            PrefixPair::mostPositions = stored ? 1 << 18 : 7;
            RequestMemTracker memory(0);
            WordRowsSearch rows;
            SkipStatsScope stats;
            std::vector<int32_t> found;
            PrefixPair::checkQuote(*reader, segment, *record, quote->getTerms(), quote->getPositions(),
                                   quote->getPrefix(), *candidates, rows, memory,
                                   [&](int32_t doc) { found.push_back(doc); });
            EXPECT_EQ(want, found);
            EXPECT_EQ(0u, memory.bytes());
            if (route == Route::ROWS) assisted[0] += SkipStats::quoteCheckRowDocs;
            if (route == Route::TEXT) assisted[1] += SkipStats::quoteCheckTextDocs;
            if (text == noChain) {
              EXPECT_EQ(0, SkipStats::quoteListsRead + SkipStats::proximityTextListsRead);
              EXPECT_EQ(0, SkipStats::quoteCheckRowDocs + SkipStats::quoteCheckTextDocs + SkipStats::quoteCheckPostingDocs);
            }
            if (!stored && text == "a s") {
              EXPECT_GT(SkipStats::quoteListsRead, 0);
              EXPECT_GT(memory.peak(), 0u);
            }
          }
        }
        if (!stored && text == "a s") {
          RequestMemTracker limited(1);
          WordRowsSearch rows;
          EXPECT_THROW(PrefixPair::checkQuote(*reader, segment, *record, quote->getTerms(), quote->getPositions(),
                                             quote->getPrefix(), dense, rows, limited, [](int32_t) {}),
                       ResourceExhaustedError);
          EXPECT_EQ(0u, limited.bytes());
        }
      }
    }
  }
  EXPECT_GT(assisted[0], 0);
  if (!cachedStorage()) { EXPECT_GT(assisted[1], 0); }
}

TEST_F(PrefixPairTest, boundsPositionsAndReplays) {
  constexpr size_t LARGE_DOC = 145;
  std::string many;
  for (size_t i = 0; i < LARGE_DOC; i++) many += "left ribig ";
  std::vector<Doc> docs(64);
  for (size_t i = 0; i < docs.size(); i++) {
    docs[i] = flatdoc("id", std::to_string(i), "body_w", i == 17 ? many : i % 2 ? "left right left right" : "left other");
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments().front();
  MemPool pool;
  Query::Context context(pool, *reader);
  std::array terms{std::string_view("left")};
  std::array<int32_t, 2> positions{0, 1};
  MatchNoDocsQuery none;
  PhrasePrefixQuery quote("body_w", terms, positions, "ri", 0, 0, {}, {}, &none);
  auto* weight = quote.createWeight(context, Query::NEED_SCORES);
  SearchOverridesGuard guard(PrefixPair::mostPositions);
  auto read = [&](size_t most) {
    PrefixPair::mostPositions = most;
    MemPool scratch;
    auto* scorer = weight->createScorer(scratch, segment);
    std::vector<std::pair<int32_t, float>> found;
    for (int32_t doc = scorer->next(); doc != END; doc = scorer->next()) found.emplace_back(doc, scorer->score());
    return found;
  };
  SkipStatsScope stats;
  const auto expected = read(1024);
  EXPECT_EQ(32u, expected.size());
  EXPECT_GT(SkipStats::pairPositionsHeld, LARGE_DOC);
  SkipStats::pairPositionsHeld = 0;
  // More than one full batch of ordinary candidates on each side of the large document.
  EXPECT_EQ(expected, read(7));
  EXPECT_EQ(LARGE_DOC, SkipStats::pairPositionsHeld);

  std::array upper{segment.maxDoc()};
  std::array<CountedSplit::Segment, 1> pairs;
  PrefixPair::Split split(context, *context.getCachedFieldInfo("body_w"), "left", "ri", {upper, pairs});
  auto* windows = split.open(pool, segment, {});
  ASSERT_NE(nullptr, windows);
  for (int i : {0, 1}) {
    std::vector<int32_t> found;
    windows->read(0, segment.maxDoc(), std::identity{}, [&](int32_t doc) { found.push_back(doc); });
    EXPECT_TRUE(std::ranges::equal(expected, found, {}, [](const auto& hit) { return hit.first; })) << i;
  }
  EXPECT_EQ(LARGE_DOC, SkipStats::pairPositionsHeld);
}

TEST_F(PrefixPairTest, openQuoteMemoryBreaker) {
  std::string text = "left ";
  for (int i = 0; i < 256; i++) text += "right" + std::to_string(i) + " ";
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "body_w", text), UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  int rejected = 0;
  bool found = false;
  for (size_t limit = 1024; !found; limit += limit / 4) {
    forcedRequestMemoryMaxBytes = limit;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(R"({"query":{"instant_query":{"q":"\"left ri","fields":["body_w"]}},"limit":0,"count_limit":-1})",
                      req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    if (req->ok()) {
      EXPECT_EQ(1, req->docList()->found);
      found = true;
    } else {
      ASSERT_EQ("request_memory_exceeded", req->errorCode());
      EXPECT_NE(std::string_view(req->errorMsg()).find("'open quote' rejected body_w"), std::string_view::npos);
      rejected++;
    }
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
  EXPECT_GT(rejected, 2);
}

// Who has no memory for the set of all documents goes on window by window.
TEST_F(PrefixPairTest, splitsWithLittleMemory) {
  constexpr int32_t WINDOW = DocsEnumMeta::L1_DOCS, DOCS = WINDOW * 16;
  std::vector<Doc> docs(DOCS);
  std::vector<int32_t> having;
  for (int32_t i = 0; i < DOCS; i++) {
    docs[(size_t)i] = flatdoc("id", std::to_string(i), "body_w", i % 3 ? "left right" + std::to_string(i % 8) : "left other");
    if (i % 3) having.push_back(i);
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments().front();
  SearchOverridesGuard guard(PrefixPair::docsForTests);
  int refused = 0;
  bool made = false;
  for (size_t limit = 1024; !made; limit *= 2) {
    RequestMemTracker memory(limit);
    {
      MemPool pool;
      google::protobuf::Arena arena;
      Query::PlanningContext planning(pool, *reader, {}, nullptr, {}, nullptr, &memory);
      auto& context = *Query::Context::create(&arena, planning);
      std::array upper{segment.maxDoc()};
      std::array<CountedSplit::Segment, 1> pairs;
      PrefixPair::Split split(context, *context.getCachedFieldInfo("body_w"), "left", "ri", {upper, pairs});
      auto* pair = split.open(pool, segment, {});
      std::vector<int32_t> found;
      auto read = [&](int32_t from, int32_t to) {
        pair->read(from, to, std::identity{}, [&](int32_t doc) { found.push_back(doc); });
      };
      try {
        read(0, WINDOW);
        PrefixPair::docsForTests = PrefixPair::Docs::WHOLE;
        if (auto* set = pair->settle(0)) {
          made = true;
          EXPECT_EQ((int64_t)having.size(), set->card());
        } else {
          refused++;
          // The last range can be asked for again.
          found.clear();
          for (int32_t from = 0; from < DOCS; from += WINDOW) read(from, from + WINDOW);
          EXPECT_EQ(having, found);
        }
      } catch (const ResourceExhaustedError& e) {
        EXPECT_EQ("request_memory_exceeded", e.code);
        EXPECT_EQ(0, refused);
      }
    }
    EXPECT_EQ(0u, memory.bytes());
  }
  EXPECT_GT(refused, 0);
}

// Counting beside ranking does not retain another quote's lists.
TEST_F(PrefixPairTest, countAndRankingHoldOneQuote) {
  constexpr int32_t DOCS = DocsEnumMeta::L1_DOCS * 2;
  std::vector<Doc> docs(DOCS);
  for (int32_t i = 0; i < DOCS; i++) {
    docs[(size_t)i] = flatdoc("id", std::to_string(i), "body_w", "other left right" + std::to_string(i % 2048));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  SearchOverridesGuard restore(TopDocsReq::disableOpenQuoteTryForTests);
  TopDocsReq::disableOpenQuoteTryForTests = true;  // the words alone hold no quote
  auto peak = [&](int countLimit) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"other \"left ri","fields":["body_w"]}}}},"count_limit":{}}})",
                                  countLimit), req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    if (countLimit < 0) { EXPECT_EQ(DOCS, req->docList()->found); }
    return req->memoryTracker.peak();
  };
  auto ranking = peak(0);
  EXPECT_GT(ranking, 0u);
  for (int countLimit : {-1, 100, 2 * DOCS}) EXPECT_LT(peak(countLimit), ranking * 3 / 2) << countLimit;
}

TEST_F(PrefixPairTest, confirmedPageCountsAndFacetsReadTheQuoteOnce) {
  constexpr int32_t DOCS = DocsEnumMeta::L1_DOCS * 2;
  std::vector<Doc> docs;
  for (int32_t i = 0; i < DOCS; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "body_w",
                           std::format("{} right{}", i % 2 ? "left" : "other", (i / 2) % 16),
                           "kind_s", i % 4 < 2 ? "a" : "b"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  helper.getIndexWriter()->snapshots.readers.testSetFilterCache(
      std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0}));
  auto read = [&](int limit, bool count, bool filter) {
    SkipStatsScope stats;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"\"left ri","fields":["body_w"],
        "relax":false,"proximity":false}}}},"limit":{}{},{}}})", limit,
        filter ? R"(,"filter":["kind_s:a"])" : "",
        count ? R"("count_limit":-1,"ops":{"kinds":{"field_facet":{"field":"kind_s"}}})" : R"("count_limit":0)"),
        req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    EXPECT_OK(req);
    if (req->ok()) {
      EXPECT_EQ(limit, req->docList()->row_count);
      if (count) {
        auto found = filter ? DOCS / 4 : DOCS / 2;
        EXPECT_EQ(found, req->docList()->found);
        const auto& counts = req->docList()->ops.at("kinds")->facetResult()->counts;
        EXPECT_EQ(found, std::accumulate(counts.begin(), counts.end(), int64_t{0}));
      }
    }
    return std::pair{SkipStats::quoteListsRead, SkipStats::quoteCheckLiteralLists};
  };
  SearchOverridesGuard restore(disableTopDocsFilterFold);
  for (bool unfolded : {false, true}) {
    disableTopDocsFilterFold = unfolded;
    for (bool filter : {false, true}) {
      if (unfolded && !filter) continue;
      SCOPED_TRACE(std::format("filter {}, unfolded {}", filter, unfolded));
      auto [count, noCheck] = read(0, true, filter);
      auto [check, literals] = read(10, false, filter);
      ASSERT_GT(count, 0);
      EXPECT_EQ(0, noCheck);
      ASSERT_GT(literals, 0);
      EXPECT_EQ((std::pair{count + check, literals}), read(10, true, filter));
    }
  }
}

// Every window has all words that can end the open quote. The texts are equally long and have i % 4 pairs.
TEST_F(PrefixPairTest, quotesOverManyWindows) {
  constexpr int32_t WINDOWS = 12, WORDS = 8;
  std::vector<Doc> docs(WINDOWS * DocsEnumMeta::L1_DOCS);
  std::vector<int> having;
  std::map<std::string, int64_t> kinds;
  for (size_t i = 0; i < docs.size(); i++) {
    auto word = [&](size_t n) { return std::format("ri{}", (i / 4 + n) % WORDS); };
    std::string texts[] = {"ri0 left other ri0 left other", "left " + word(0) + " other ri0 left other",
                           "left " + word(0) + " left " + word(1) + " other left",
                           "left " + word(0) + " left " + word(1) + " left " + word(2)};
    std::string kind = i % 5 ? "x" : "y";
    docs[i] = flatdoc("id", std::to_string(i), "body_w", texts[i % 4], "kind_s", kind, "num_i", (int64_t)(i * 7919 % 100003));
    if (i % 4) having.push_back((int)i), kinds[kind]++;
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());

  MemPool pool;
  Query::Context context(pool, *reader);
  std::array terms{std::string_view("left")};
  std::array<int32_t, 2> positions{0, 1};
  MatchNoDocsQuery none;
  PhrasePrefixQuery query("body_w", terms, positions, "ri", 0, 0, {}, {}, &none);
  auto listsRead = [&](size_t most) {
    SearchOverridesGuard guard(PrefixPair::mostPositions);
    PrefixPair::mostPositions = most;
    SkipStatsScope stats;
    auto* scorer = query.createWeight(context, Query::NEED_SCORES)->createScorer(pool, reader->segments().front());
    std::vector<int> found;
    for (int32_t doc = scorer->next(); doc != END; doc = scorer->next()) found.push_back(doc);
    EXPECT_EQ(having, found);
    return SkipStats::quoteListsRead;
  };
  EXPECT_LT(listsRead(PrefixPair::mostPositions), WORDS * WINDOWS / 2);
  // The positions of one window, two and a half for each document: each span is one window.
  EXPECT_EQ(WORDS * WINDOWS, listsRead((size_t)DocsEnumMeta::L1_DOCS * 5 / 2));

  auto run = [&](std::string_view more, bool quoted = true) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"{}left r","fields":["body_w"],
        "typos":false,"spacing":false,"relax":false}}}},"fields":["id"],{}}})", quoted ? R"(\")" : "", more),
                      req->rawRequest(), req->mr);
    req->responseFormat(api::ResponseFormat::DOCS);  // past the result window
    req->collection("main").execute(false);
    return req;
  };
  auto ids = [](auto& req) {
    std::vector<int> result;
    for (const auto* batch : req->responses) {
      const auto* op = batch->proto.ops.find("q");
      const auto* list = op ? (**op).docList() : nullptr;
      if (!list || !list->columns.contains("id")) continue;
      for (auto id : std::get<api::ColStr>(list->columns.at("id").kind).v) result.push_back(std::stoi(std::string(id)));
    }
    return result;
  };
  auto page = [](const std::vector<int>& all, int from) { return std::vector<int>(all.begin() + from, all.begin() + from + 20); };
  auto strict = run(R"("limit":-1,"count_limit":0)", false);
  ASSERT_OK(strict);
  auto best = ids(strict);
  std::erase_if(best, [](int i) { return i % 4 == 0; });
  ASSERT_EQ(having.size(), best.size());
  auto byNumber = having;
  std::ranges::sort(byNumber, {}, [](int i) { return (int64_t)i * 7919 % 100003; });
  for (int from : {0, 20, 9000}) {
    auto req = run(std::format(R"("offset":{},"limit":20,"count_limit":0)", from));
    ASSERT_OK(req);
    EXPECT_EQ(page(best, from), ids(req)) << from;
  }
  auto req = run(R"("limit":20,"count_limit":-1,"sort":"num_i asc","ops":{"kinds":{"field_facet":{"field":"kind_s"}}})");
  ASSERT_OK(req);
  EXPECT_EQ(page(byNumber, 0), ids(req));
  EXPECT_EQ((int64_t)having.size(), req->docList()->found);
  const auto& facet = *req->docList()->ops.at("kinds")->facetResult();
  auto labels = std::get<api::ColStr>(facet.bucket_ids->kind).v;
  std::map<std::string, int64_t> counted;
  for (size_t i = 0; i < labels.size(); i++) counted[std::string(labels[i])] = facet.counts[i];
  EXPECT_EQ(kinds, counted);
}

// What is possible and the leading places leave few documents of a segment, or many.
TEST_F(PrefixPairTest, windowsAndSets) {
  using Docs = PrefixPair::Docs;
  struct Some final : PrefixPair::Domain {
    std::unique_ptr<DocSet> some;
    int64_t most(IndexReader::Segment&, size_t) const override { return some->card(); }
    DocSet* docs(IndexReader::Segment&, size_t) override { return some.get(); }
  };
  SearchOverridesGuard guard(PrefixPair::docsForTests);
  for (int round = 0; round < 6; round++) {
    index(1 + rng() % 2);
    if (HasFatalFailure()) return;
    for (auto docs : {Docs::WINDOWS, Docs::WHOLE, Docs::IN_DOMAIN}) {
      PrefixPair::docsForTests = docs;
      for (auto& segment : reader->segments()) {
        SCOPED_TRACE(std::format("round {}, documents {}, segment {}", round, (int)docs, segment.ord));
        const auto& having = expected[(size_t)segment.ord];
        MemPool pool;
        Query::Context context(pool, *reader);
        std::vector<int32_t> upper(reader->segments().size(), segment.maxDoc());
        auto pairs = std::make_unique<CountedSplit::Segment[]>(upper.size());
        DocSetBuilder few(segment.maxDoc());
        for (int32_t doc = 0; doc < segment.maxDoc(); doc++) if (rng() % 4 == 0) few.add(doc);
        Some domain;
        domain.some = few.build();
        PrefixPair::Split split(context, *context.getCachedFieldInfo("body_w"), "left", "ri", {upper, {pairs.get(), upper.size()}}, &domain);
        const DocSet* shared = nullptr;
        for (int32_t step : {1, 100, 5000}) {
          auto* pair = split.open(pool, segment, {});
          if (!pair) {
            EXPECT_TRUE(having.empty());
            break;
          }
          std::vector<int32_t> wanted, found;
          auto have = [&](int32_t doc) { return docs == Docs::WHOLE || domain.some->get(doc); };
          for (int32_t from = 0, to; from < segment.maxDoc(); from = to + (int32_t)(rng() % (uint32_t)step)) {
            to = (int32_t)std::min<int64_t>(segment.maxDoc(), (int64_t)from + 1 + (int32_t)(rng() % (uint32_t)step));
            std::ranges::copy_if(having, std::back_inserter(wanted), [&](int32_t doc) { return from <= doc && doc < to && have(doc); });
            const DocSet* set = pair->settle(1);
            ASSERT_EQ(docs == Docs::WINDOWS, set == nullptr);
            EXPECT_TRUE(shared == nullptr || shared == set);
            shared = set;
            for (int32_t doc = from; set && doc < to; doc++) if (set->get(doc)) found.push_back(doc);
            // The last range can be asked for again.
            for (int times = set ? 0 : 1 + (int)(rng() % 2); times > 0; times--) {
              std::erase_if(found, [&](int32_t doc) { return doc >= from; });
              pair->read(from, to, [&](int32_t doc) {
                while (doc < to && !have(doc)) doc++;
                return doc;
              }, [&](int32_t doc) { found.push_back(doc); });
            }
          }
          EXPECT_EQ(wanted, found) << "step " << step;
        }
      }
    }
  }
}

TEST_F(PrefixPairTest, sharedDocuments) {
  constexpr int32_t MAX_DOC = 100000;
  auto make = [] {
    DocSetBuilder docs(MAX_DOC);
    for (int32_t doc : {3, 70, 90000}) docs.add(doc);
    return docs.build();
  };
  // Of many readers at the same time one makes them.
  for (int round = 0; round < 20; round++) {
    RequestMemTracker memory(0);
    {
      PairDocs shared;
      std::atomic<int32_t> made = 0;
      std::array<DocSet*, 8> got = {};
      std::latch start((ptrdiff_t)got.size());
      {
        std::vector<std::jthread> readers;
        for (auto& docs : got) {
          readers.emplace_back([&] {
            start.arrive_and_wait();
            docs = shared.getOrMake(memory, MAX_DOC, [&] { made++; return make(); });
          });
        }
      }
      EXPECT_EQ(1, made);
      ASSERT_NE(nullptr, shared.get());
      EXPECT_EQ(3, shared.get()->card());
      for (auto* docs : got) EXPECT_EQ(shared.get(), docs);
      EXPECT_EQ(shared.get()->ramBytesUsed(), memory.bytes());
    }
    EXPECT_EQ(0u, memory.bytes());
  }
  // A few documents that somebody has do not need the memory of a bitset. Making them may.
  RequestMemTracker memory(RAMBitDocSet::ramBytesForSize(MAX_DOC) / 2);
  PairDocs shared;
  EXPECT_EQ(nullptr, shared.getOrMake(memory, MAX_DOC, [&] { ADD_FAILURE(); return make(); }));
  EXPECT_EQ(0u, memory.bytes());
  auto* kept = shared.keep(memory, make());
  ASSERT_NE(nullptr, kept);
  EXPECT_EQ(kept, shared.getOrMake(memory, MAX_DOC, make));
  RequestMemTracker full(1);
  PairDocs refused;
  EXPECT_EQ(nullptr, refused.keep(full, make()));
  EXPECT_EQ(nullptr, refused.get());
  EXPECT_EQ(0u, full.bytes());
}

// All documents are read at once only by a reader who is to see most of the windows, and
// the next one has them too.
TEST_F(PrefixPairTest, price) {
  ASSERT_NO_FATAL_FAILURE(indexDense());
  auto& segment = reader->segments().front();
  MemPool pool;
  Query::Context context(pool, *reader);
  std::array upper{segment.maxDoc()};
  auto pairs = std::make_unique<CountedSplit::Segment[]>(1);
  pairs[0].size = {.ends = {.sum = 13333, .largest = 13333, .terms = 1}, .leftDocs = 20000, .leftPositions = 20000};
  PrefixPair::Split split(context, *context.getCachedFieldInfo("body_w"), "left", "ri", {upper, {pairs.get(), 1}});
  auto read = [&](Query::Demand demand) {
    split.open(pool, segment, demand)->settle(0);
    return pairs[0].docs.get();
  };
  EXPECT_EQ(nullptr, read({.candidates = 2}));
  EXPECT_EQ(nullptr, read({.expectedWindows = 1}));
  // Who goes on for longer than was expected reads them, too.
  auto* reader = split.open(pool, segment, {.expectedWindows = 1});
  for (int32_t doc = 0; doc < segment.maxDoc() && !reader->settle(0); doc += 100) {
    reader->read(doc, doc + 100, std::identity{}, [](int32_t) {});
  }
  auto* all = pairs[0].docs.get();
  ASSERT_NE(nullptr, all);
  EXPECT_EQ(13333, all->card());
  EXPECT_EQ(all, read({.candidates = 2}));

  // To wait for a smaller domain does not pay if the first window alone takes much of the price of all.
  struct One final : PrefixPair::Domain {
    int64_t most(IndexReader::Segment& segment, size_t leads) const override { return leads == 1 ? 1 : segment.maxDoc(); }
    DocSet* docs(IndexReader::Segment&, size_t) override { return nullptr; }
  } one;
  auto again = std::make_unique<CountedSplit::Segment[]>(1);
  again[0].size = pairs[0].size;
  PrefixPair::Split waiting(context, *context.getCachedFieldInfo("body_w"), "left", "ri", {upper, {again.get(), 1}}, &one);
  EXPECT_NE(nullptr, waiting.open(pool, segment, {})->settle(2));
}

// A pull tells what its lead costs, and beside that how far its consumer expects to get.
TEST_F(PrefixPairTest, readsWhatIsReached) {
  ASSERT_NO_FATAL_FAILURE(indexDense());
  auto& segment = reader->segments().front();
  bool all = false;
  Signal::listen("begunSplitDocs", [&](void*, void*, void*) -> void* { all = true; return nullptr; });
  auto clear = scope_guard([] { Signal::unlisten("begunSplitDocs"); });
  std::vector<TypedWords::Place> places(1);
  std::vector<TypedWords::Field> fields{{"body_w"}};
  std::vector<TypedWords::Word> words{{.form = "leftri", .unfinished = true}};
  for (int64_t reach : {(int64_t)64, std::numeric_limits<int64_t>::max()}) {
    TypoQuery query({places, fields, words, {.splitSample = 2048}}, 0.0f, 0);
    MemPool pool;
    Query::Context context(pool, *reader);
    query.validateLogical(context.planningContext());
    auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    auto plan = supplier->makePlanContext(Query::Demand::fromLeadCost(100));
    plan.expectedSpan = reach;
    all = false;
    EXPECT_EQ(1, supplier->resolve(pool, plan)->build(pool)->next());
    EXPECT_EQ(reach > segment.maxDoc(), all);
  }
}

// While documents without the rare word are wanted, all with the split would have to be read. Then
// the first hits have more than that alone.
TEST_F(PrefixPairTest, waitsForTheFloor) {
  std::vector<Doc> docs(60000);
  for (size_t i = 0; i < docs.size(); i++) {
    docs[i] = flatdoc("id", std::to_string(i), "body_w", std::string(i % 3 ? "left right" : "left") + (i % 500 == 7 ? " rare" : ""));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  std::atomic<int> all = 0, some = 0;
  Signal::listen("begunSplitDocs", [&](void*, void*, void*) -> void* { all++; return nullptr; });
  Signal::listen("begunSplitDomain", [&](void*, void*, void*) -> void* { some++; return nullptr; });
  auto clear = scope_guard([] { Signal::unlisten("begunSplitDocs"); Signal::unlisten("begunSplitDomain"); });
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"instant_query":{"q":"rare leftri","fields":["body_w"]}},"limit":10,"count_limit":0})",
                    req->rawRequest(), req->mr);
  req->collection("main").execute(false);
  ASSERT_OK(req);
  EXPECT_EQ(10, req->docList()->row_count);
  EXPECT_EQ(0, all);
  EXPECT_EQ(1, some);
}

// Where ceilings leave one match in a window, the floor is asked for again after some windows.
TEST_F(PrefixPairTest, batchesWithCeilings) {
  constexpr int32_t WINDOW = DocsEnumMeta::L1_DOCS;
  std::vector<Doc> docs(28 * WINDOW);
  for (size_t i = 0; i < docs.size(); i++) {
    docs[i] = flatdoc("id", std::to_string(i), "body_w", i % WINDOW == 0 ? "red fox" : "red one two three four five six fox");
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  std::vector<TypedWords::Place> places(2);
  std::vector<TypedWords::Field> fields{{"body_w"}};
  std::vector<TypedWords::Word> words{{.form = "red"}, {.form = "fox", .first = 1}};
  MemPool pool;
  Query::Context context(pool, *reader);
  TypoQuery query({places, fields, words, {}}, 0.0f, 0);
  query.validateLogical(context.planningContext());
  auto* supplier = query.createWeight(context, Query::NEED_SCORES)->scorerSupplier(pool, reader->segments().front());
  auto* bulk = supplier->buildBulk(pool, supplier->planBulk(Query::ScorerSupplier::BulkUse::SCORED_WINDOWS, {}));
  ScoreWindow window;
  float floor = 0.0f;
  int32_t best = 0;
  for (int32_t from = 0; from != END; ) {
    int32_t next = bulk->scoreNextWindow(window, nullptr, from, (int32_t)docs.size(), floor);
    EXPECT_LE(window.max - from, 14 * WINDOW);
    for (int32_t i = 0; i < window.size; i++) floor = std::max(floor, window.scores[(size_t)i]);
    for (int32_t i = 0; i < window.size; i++) best += window.scores[(size_t)i] == floor;
    from = next;
  }
  EXPECT_EQ(28, best);
}

// Beside a rare word a pair is read in the documents of that word only, and in all of them if that
// word may lack. A text that finds little is read with both.
TEST_F(PrefixPairTest, readsWhatMayMatch) {
  std::vector<Doc> docs(20000);
  for (size_t i = 0; i < docs.size(); i++) {
    docs[i] = flatdoc("id", std::to_string(i), "body_w", std::string(i % 3 ? "left right" : "left") + (i % 500 == 7 ? " rare" : ""));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments().front();
  int all = 0, some = 0;
  Signal::listen("begunSplitDocs", [&](void*, void*, void*) -> void* { all++; return nullptr; });
  Signal::listen("begunSplitDomain", [&](void*, void*, void*) -> void* { some++; return nullptr; });
  auto clear = scope_guard([] { Signal::unlisten("begunSplitDocs"); Signal::unlisten("begunSplitDomain"); });
  std::vector<TypedWords::Place> places(2);
  std::vector<TypedWords::Field> fields{{"body_w"}};
  std::vector<TypedWords::Word> words{{.form = "rare"}, {.form = "leftri", .first = 1, .unfinished = true}};
  MemPool pool;
  Query::Context context(pool, *reader);
  for (int32_t omissions : {0, 1}) {
    TypoQuery query({places, fields, words, {.splitSample = 2048}}, 0.0f, 0, omissions);
    query.validateLogical(context.planningContext());
    auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    auto* scorer = supplier->resolve(pool, supplier->makePlanContext({.drains = true}))->build(pool);
    int32_t found = 0;
    for (int32_t doc = scorer->next(); doc != END; doc = scorer->next()) found++;
    int32_t rare = 0, pairs = 0, both = 0;
    for (int32_t i = 0; i < 20000; i++) rare += i % 500 == 7, pairs += i % 3 != 0, both += i % 500 == 7 && i % 3 != 0;
    EXPECT_EQ(omissions ? rare + pairs - both : both, found);
    EXPECT_EQ(omissions, all);
    EXPECT_EQ(1, some);
  }
}
