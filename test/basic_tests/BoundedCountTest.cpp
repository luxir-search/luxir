// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <string>
#include <utility>
#include <vector>

#include "luxir/reader/Postings.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/FilterCache.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

class BoundedCountTest : public LuxirTest {
protected:
  size_t cacheBytes = 0;
  std::shared_ptr<FilterCache> cache;

  // Four segments; varying term frequencies and lengths keep ranking nonuniform.
  void SetUp() override {
    clearCollection("bounded");
    CollectionHelper helper("bounded");
    cache = std::make_shared<FilterCache>(FilterCacheConfig{
        .maxBytes = cacheBytes, .minSegmentDocs = 0, .admissionThreshold = 1});
    helper.getIndexWriter()->snapshots.readers.filterCache = cache;
    for (int s = 0; s < 4; s++) {
      std::vector<Doc> docs;
      for (int i = s * 500; i < (s + 1) * 500; i++) {
        std::string body = "alpha";
        for (int r = 0; r < i % 5; r++) body += " alpha";
        if (i % 3 == 0) body += " beta";
        if (i % 3 == 1) body += " gamma gamma";
        for (int r = 0; r < i % 7; r++) body += " filler";
        docs.push_back(flatdoc("id", std::to_string(i), "body_w", body, "n_i", (int64_t)i,
                               "color_s", i % 2 ? "red" : "blue"));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }

  auto run(const std::string& body, int parallel) {
    auto request = localReq(luxirNode->getSearchEngine());
    parseQueryRequest(body, request->rawRequest(), request->mr);
    request->collection("bounded");
    request->execute(parallel);
    EXPECT_TRUE(request->ok()) << request->errorMsg() << body;
    return request;
  }

  static auto ranked(const LocalReq& request) {
    std::vector<std::pair<std::string, float>> out;
    const auto* docs = request.docList();
    if (docs->columns.find("id") == nullptr) return out;
    const auto& ids = std::get<api::ColStr>(docs->columns.at("id").kind);
    const auto& scores = std::get<api::ColFloat>(docs->columns.at("_score_").kind);
    for (size_t i = 0; i < ids.v.size(); i++) out.emplace_back(std::string(ids.v[i]), scores.v[i]);
    return out;
  }

  static std::string search(const std::string& query, int64_t countLimit,
                            const std::string& extra = "") {
    return R"({"query":")" + query
        + R"(","fields":["id"],"get_scores":true,"document_format":"columns","limit":10,"count_limit":)"
        + std::to_string(countLimit) + extra + "}";
  }

  static void expectCount(const LocalReq& request, int64_t exact, int64_t limit) {
    ASSERT_TRUE(request.docList()->found.has_value());
    if (request.docList()->found_gte) {
      EXPECT_EQ(limit, request.getMatchCount());
      EXPECT_GE(exact, limit);
    } else EXPECT_EQ(exact, request.getMatchCount());
  }
};

TEST_F(BoundedCountTest, countsAndRanking) {
  std::string query = "body_w:beta OR body_w:gamma";
  for (int parallel : {1, -1}) {
    auto exact = run(search(query, -1), parallel);
    auto uncounted = run(search(query, 0), parallel);
    EXPECT_EQ(1334, exact->getMatchCount());
    EXPECT_FALSE(exact->docList()->found_gte);
    EXPECT_FALSE(uncounted->docList()->found.has_value());
    for (int64_t limit : {1000, 1334, 5000}) {
      auto bounded = run(search(query, limit), parallel);
      expectCount(*bounded, 1334, limit);
      EXPECT_EQ(ranked(*uncounted), ranked(*bounded));
      if (limit >= 1334) { EXPECT_FALSE(bounded->docList()->found_gte); }
    }
  }
}

TEST_F(BoundedCountTest, metadataAndDeletedTermFloor) {
  for (int parallel : {1, -1}) {
    for (auto [query, count] : {std::pair{"*:*", 2000}, {"body_w:beta", 667},
                               {"body_w:missing AND body_w:alpha", 0}}) {
      auto result = run(search(query, 100), parallel);
      EXPECT_EQ(count, result->getMatchCount());
      EXPECT_FALSE(result->docList()->found_gte);
    }
  }
  ASSERT_TRUE(CollectionHelper("bounded").deleteByIds({"0", "1", "2"}, UpdateMessage::COMMIT).success);
  for (int parallel : {1, -1}) {
    auto proven = run(search("body_w:alpha", 1997), parallel);
    expectCount(*proven, 1997, 1997);
    auto exact = run(search("body_w:alpha", 1998), parallel);
    EXPECT_EQ(1997, exact->getMatchCount());
    EXPECT_FALSE(exact->docList()->found_gte);
  }
}

TEST_F(BoundedCountTest, constantDrainsAndSmallBound) {
  for (const std::string& filter : {std::string("body_w:beta AND color_s:red"),
                                   std::string(R"(body_w:\"alpha beta\")")}) {
    for (int parallel : {1, -1}) {
      std::string extra = R"(,"filter":[")" + filter + R"("])";
      auto exact = run(search("*:*", -1, extra), parallel);
      for (int64_t limit : {1, 100}) {
        auto bounded = run(search("*:*", limit, extra), parallel);
        EXPECT_EQ(limit, bounded->getMatchCount());
        EXPECT_TRUE(bounded->docList()->found_gte);
        EXPECT_EQ(ranked(*exact), ranked(*bounded));
      }
      // The final flush can open the threshold without discarding any matches.
      auto last = run(search("*:*", exact->getMatchCount(), extra), parallel);
      EXPECT_EQ(exact->getMatchCount(), last->getMatchCount());
      EXPECT_FALSE(last->docList()->found_gte);
    }
  }
}

TEST_F(BoundedCountTest, provenConstantLimitOnly) {
  std::string extra = R"(,"filter":["body_w:beta OR body_w:filler"])";
  for (int parallel : {1, -1}) {
    auto exact = run(search("*:*", -1, extra), parallel);
    SkipStatsScope stats;
    SkipStats::enabled = parallel == 1;
    auto bounded = run(search("*:*", 100, extra), parallel);
    EXPECT_EQ(100, bounded->getMatchCount());
    EXPECT_TRUE(bounded->docList()->found_gte);
    EXPECT_EQ(ranked(*exact), ranked(*bounded));
    // The first segment holds the page and settles the count.
    if (parallel == 1) {
      EXPECT_EQ(1, SkipStats::constantLimitOnlyCollections);
      EXPECT_EQ(3, SkipStats::constantSettledSegments);
    }
  }
}

TEST_F(BoundedCountTest, proofAloneKeepsExactCount) {
  for (int parallel : {1, -1}) {
    SkipStatsScope stats;
    SkipStats::enabled = parallel == 1;
    auto result = run(search("*:*", 1, R"(,"filter":["body_w:beta OR body_w:gamma"],"limit":-1)"), parallel);
    EXPECT_EQ(1334, result->getMatchCount());
    EXPECT_FALSE(result->docList()->found_gte);
    if (parallel == 1) { EXPECT_GT(SkipStats::constantLimitOnlyCollections, 0); }
  }
}

TEST_F(BoundedCountTest, threeClauseCountInvariants) {
  std::string query = "body_w:beta OR body_w:gamma OR body_w:filler";
  for (int parallel : {1, -1}) {
    auto exact = run(search(query, -1), parallel);
    int64_t count = exact->getMatchCount();
    for (int64_t limit : {(int64_t)1, (int64_t)100, (int64_t)1000, count - 1, count, count + 1}) {
      auto bounded = run(search(query, limit), parallel);
      expectCount(*bounded, count, limit);
    }
  }
}

// A scored conjunction's bounded count is counted apart from its ranking: hits
// and scores are the uncounted ranking's, and the total is exact up to the
// limit and the limit (gte) past it, across segments and deletes. The count
// stops in the first segment that passes the limit.
TEST_F(BoundedCountTest, conjunctionCountsApartFromRanking) {
  std::string query = "body_w:alpha AND n_i:<1300";
  ASSERT_TRUE(CollectionHelper("bounded").deleteByIds({"0", "1", "2"}, UpdateMessage::COMMIT).success);
  for (int parallel : {1, -1}) {
    SkipStatsScope stats;
    SkipStats::enabled = parallel == 1;
    auto uncounted = run(search(query, 0), parallel);
    for (int64_t limit : {(int64_t)-1, (int64_t)10, (int64_t)1296, (int64_t)1297, (int64_t)1298, (int64_t)10000}) {
      SkipStats::reset();
      auto bounded = run(search(query, limit), parallel);
      bool gte = limit > 0 && limit < 1297;
      // A limit the floors prove needs no count pass. Parallel segments that
      // finish before any of them prunes then report the exact total.
      if (parallel == 1 || !gte) { EXPECT_EQ(gte, bounded->docList()->found_gte) << limit; }
      EXPECT_EQ(bounded->docList()->found_gte ? limit : 1297, bounded->getMatchCount()) << limit;
      EXPECT_EQ(ranked(*uncounted), ranked(*bounded)) << limit;
      if (parallel == 1 && limit == 10) { EXPECT_EQ(0, SkipStats::boundedCountSegments); }
      if (parallel == 1 && limit == 10000) { EXPECT_EQ(0, SkipStats::boundedCountSegments); }
    }
  }
}

TEST_F(BoundedCountTest, aMetadataUpperBoundKeepsOneScorerPerSegment) {
  SearchOverridesGuard split(disableBoundedCountSplit);
  // The range covers the first three segments, which match their documents
  // with a value, and crosses the last one's column.
  std::string query = "body_w:beta AND n_i:[0 TO 1998]";
  SkipStatsScope stats;
  for (int64_t limit : {667, 668, 10000}) {
    disableBoundedCountSplit = false;
    SkipStats::reset();
    auto bounded = run(search(query, limit), 1);
    EXPECT_EQ(0, SkipStats::boundedCountSegments);
    EXPECT_EQ(1, SkipStats::numericPredicateSparseVerifyArms + SkipStats::numericPredicateScanArms
        + SkipStats::numericPredicateZoneArms);
    EXPECT_EQ(667, bounded->getMatchCount());
    if (limit > 667) { EXPECT_FALSE(bounded->docList()->found_gte); }
    disableBoundedCountSplit = true;
    auto held = run(search(query, limit), 1);
    EXPECT_EQ(ranked(*held), ranked(*bounded));
    EXPECT_EQ(held->docList()->found, bounded->docList()->found);
    EXPECT_EQ(held->docList()->found_gte, bounded->docList()->found_gte);
  }
}

TEST_F(BoundedCountTest, phraseVerificationKeepsOneRankingPass) {
  SearchOverridesGuard split(disableBoundedCountSplit);
  SkipStatsScope stats;
  for (auto query : {R"(body_w:\"alpha beta\")", R"(body_w:\"alpha beta\"~2)"}) {
    disableBoundedCountSplit = false;
    SkipStats::reset();
    auto bounded = run(search(query, 10), 1);
    EXPECT_EQ(0, SkipStats::boundedCountSegments);
    int64_t verified = SkipStats::phraseVerifies;
    EXPECT_GT(verified, 0);
    disableBoundedCountSplit = true;
    SkipStats::reset();
    auto held = run(search(query, 10), 1);
    EXPECT_EQ(verified, SkipStats::phraseVerifies);
    EXPECT_EQ(ranked(*held), ranked(*bounded));
    EXPECT_EQ(held->docList()->found, bounded->docList()->found);
    EXPECT_EQ(held->docList()->found_gte, bounded->docList()->found_gte);
  }
}

// Ranking skips blocks of postings if there are more of them than hits. With
// fewer, a pass apart for the count would read the same postings once more.
TEST_F(BoundedCountTest, fewPostingsBesideAnExclusionAreReadOnce) {
  CollectionHelper helper("bounded_windows");
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
  std::vector<Doc> docs;
  for (int i = 0; i < 8192; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "body_w",
        std::string(i % 4 == 1 ? "alpha" : i % 4 == 2 ? "beta" : "pad") + (i % 5 ? "" : " zulu")));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  SearchOverridesGuard split(disableBoundedCountSplit);
  SkipStatsScope stats;
  for (auto [query, postings] : {std::pair{"body_w:beta -body_w:zulu", 2048}, {"+body_w:beta -body_w:zulu", 2048},
                                 {"body_w:beta body_w:alpha -body_w:zulu", 4096}}) {
    int blocks = postings / Postings::DOCS_BLOCK_SIZE;
    for (int page : {blocks, blocks + 1}) {
      auto execute = [&](bool held) {
        disableBoundedCountSplit = held;
        SkipStats::reset();
        auto req = localReq(helper.getSearchEngine());
        req->collection("bounded_windows");
        req->topDocs().exprQuery(query).limit(page).countLimit(1000).getScores().fields({"id"});
        req->execute(1); EXPECT_OK(req);
        EXPECT_EQ(!held && page == blocks, SkipStats::boundedCountSegments > 0) << query << page;
        return req;
      };
      auto held = execute(true), bounded = execute(false);
      EXPECT_EQ(ranked(*held), ranked(*bounded)) << query;
      EXPECT_EQ(1000, bounded->getMatchCount()) << query;
      EXPECT_TRUE(bounded->docList()->found_gte) << query;
    }
  }
}

TEST_F(BoundedCountTest, exactFallbacksAndValidation) {
  std::string query = "body_w:beta OR body_w:gamma";
  for (std::string extra : {R"(,"ops":{"c":{"field_facet":{"field":"color_s"}}})",
                            R"(,"sort":"n_i asc")", R"(,"limit":0)"}) {
    auto result = run(search(query, 10, extra), -1);
    EXPECT_EQ(1334, result->getMatchCount());
    EXPECT_FALSE(result->docList()->found_gte);
  }
  auto bad = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(search(query, -3), bad->rawRequest(), bad->mr);
  bad->collection("bounded");
  ExpectLog quiet("Search request rejected");
  bad->execute(1);
  EXPECT_FALSE(bad->ok());
  EXPECT_NE(std::string::npos, bad->errorMsg().find("count_limit must be >= -2"));
}

TEST_F(BoundedCountTest, explicitDomainCountsExactly) {
  for (int parallel : {1, -1}) {
    auto result = run(R"({"ops":{"q":{"top_docs":{"limit":1,"count_limit":100,
      "filter":["body_w:beta OR body_w:filler"]},"domain":{"filter":["n_i:<10"]}}}})", parallel);
    EXPECT_EQ(9, result->getMatchCount());
    EXPECT_FALSE(result->docList()->found_gte);
  }
}

class BoundedCountCachedTest : public BoundedCountTest {
protected:
  void SetUp() override {
    cacheBytes = 64 << 20;
    BoundedCountTest::SetUp();
  }
};

TEST_F(BoundedCountCachedTest, knownCountsServeBoundedTopKExactly) {
  std::string query = "body_w:beta OR body_w:gamma";
  for (int i = 0; i < 4; i++) {
    auto bounded = run(search(query, 1000), 1);
    expectCount(*bounded, 1334, 1000);
  }
  EXPECT_EQ(0u, cache->entryCountForTest());
  EXPECT_EQ(0u, cache->counters().admissions);
  EXPECT_EQ(0u, cache->counters().builds);
  for (int i = 0; i < 2; i++) {
    auto warm = run(search(query, -1, R"(,"limit":0)"), 1);
    EXPECT_EQ(1334, warm->getMatchCount());
  }
  EXPECT_EQ(0u, cache->counters().builds);
  for (int parallel : {1, -1}) {
    SkipStatsScope stats;
    SkipStats::enabled = parallel == 1;
    auto bounded = run(search(query, 1000), parallel);
    EXPECT_EQ(1334, bounded->getMatchCount());
    EXPECT_FALSE(bounded->docList()->found_gte);
    if (parallel == 1) { EXPECT_EQ(4, SkipStats::canonicalCountFactsRead); }
  }
}

TEST_F(BoundedCountTest, jsonAndDocHeaders) {
  std::string extra = R"(,"filter":["body_w:beta AND color_s:red"])";
  auto bounded = run(search("*:*", 100, extra), 1);
  auto body = renderSearchResponseBody(bounded->responses[0]->proto, true);
  EXPECT_NE(std::string::npos, body.find(R"("found":100,"found_gte":true)")) << body;
  auto runs = renderDocRuns(bounded->responses[0]->proto);
  ASSERT_FALSE(runs.empty());
  DocLinesState framing;
  std::string header;
  ASSERT_TRUE(frameDocRun(runs[0], framing, {}, header));
  EXPECT_NE(std::string::npos, header.find(R"("found":100,"found_gte":true)")) << header;
  auto exact = run(search("*:*", 100), 1);
  auto exactBody = renderSearchResponseBody(exact->responses[0]->proto, true);
  EXPECT_EQ(std::string::npos, exactBody.find("found_gte")) << exactBody;
}

TEST_F(BoundedCountTest, stopsAtABulkWindowAndDoesNotRankAProvenEmptySegment) {
  CollectionHelper helper("bounded_windows");
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
  std::vector<Doc> docs;
  for (int32_t i = 0; i < 20000; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "tag_s", "lead", "parity_s", i % 2 ? "odd" : "even",
        "n_i", (int64_t)(i % 2 ? 100 : 0)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto execute = [&](std::string query, int64_t count) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("bounded_windows");
    req->topDocs().exprQuery(query).limit(10).countLimit(count).getScores().fields({"id"});
    req->execute(1); EXPECT_OK(req);
    return req;
  };
  auto exact = execute("tag_s:lead AND n_i:[0 TO 10]", -1);
  SkipStatsScope stats;
  auto bounded = execute("tag_s:lead AND n_i:[0 TO 10]", 10);
  EXPECT_EQ(ranked(*exact), ranked(*bounded));
  EXPECT_EQ(1, SkipStats::boundedCountSegments);
  EXPECT_EQ(1, SkipStats::boundedCountStops);
  EXPECT_EQ(1, SkipStats::conjDenseCountWindows);
  SearchOverridesGuard split(disableBoundedCountSplit);
  for (int64_t limit : {10, 9999, 10000, 10001}) {
    disableBoundedCountSplit = false;
    SkipStats::reset();
    auto counted = execute("tag_s:lead AND n_i:[0 TO 10]", limit);
    EXPECT_EQ(1, SkipStats::boundedCountSegments);
    EXPECT_EQ(limit < 10000, counted->docList()->found_gte) << limit;
    EXPECT_EQ(std::min<int64_t>(10000, limit), counted->getMatchCount());
    disableBoundedCountSplit = true;
    auto held = execute("tag_s:lead AND n_i:[0 TO 10]", limit);
    EXPECT_EQ(ranked(*held), ranked(*counted));
    expectCount(*held, 10000, limit);
    // A final held window may finish the exact count one hit past the limit,
    // while the separate count reports the permitted lower bound.
    if (limit != 9999) {
      EXPECT_EQ(held->docList()->found, counted->docList()->found) << limit;
      EXPECT_EQ(held->docList()->found_gte, counted->docList()->found_gte) << limit;
    }
  }
  disableBoundedCountSplit = false;
  SkipStats::reset();
  auto empty = execute("parity_s:odd AND n_i:[0 TO 10]", 9999);
  EXPECT_EQ(0, empty->getMatchCount());
  EXPECT_FALSE(empty->docList()->found_gte);
  EXPECT_EQ(1, SkipStats::boundedCountSegments);
  EXPECT_EQ(1, SkipStats::numericPredicateSparseVerifyArms + SkipStats::numericPredicateScanArms
      + SkipStats::numericPredicateZoneArms);
}

// Constant-scoring rankings that stop early against the same requests reading
// every segment in full: hits, scores and the reported count are the same.
class ConstantEarlyStopTest : public BoundedCountTest {
protected:
  static constexpr int32_t LARGE = 32768;
  size_t deleted = 0;

  // Two segments large enough to scan and six small ones. In `p`, `ps` (two
  // points) and `r` 90% of the documents match, spread evenly; in `late` the
  // first 4500 of each large segment do not.
  void SetUp() override {
    clearCollection("bounded");
    CollectionHelper helper("bounded");
    helper.getIndexWriter()->snapshots.readers.filterCache =
        std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef schema;
    // The merge policy keeps the segments apart.
    ASSERT_TRUE(api::read_json(schema, R"({"merge_policy":{"params":{"merge_factor":1000},
        "deletes_pct_allowed":100,"idle_merge_after_ms":0},"fields":{
        "p":{"type":"geo_point","index":"range"},"late":{"type":"geo_point","index":"range"},
        "ps":{"type":"geo_point","index":"range","multi":true},"r":{"type":"long_range","index":"range"},
        "n":{"type":"int","index":"range"}}})", arena));
    helper.collection().updateSchema(schema, api::SchemaRequest_::Mode::SET);
    int32_t id = 0;
    for (int32_t size : {LARGE, LARGE, 500, 500, 500, 500, 500, 500}) {
      CollectionHelper::UpdateBuilder builder;
      for (int32_t i = 0; i < size; i++, id++) {
        bool match = i % 10 != 3;
        double lon = match ? 10 + (i % 997) * 0.01 : -40;
        double late = i >= 4500 ? 10 : -40;
        std::string json = fmt::format(
            R"({{"id":"{}","tag_s":"{}","n_i":{},"n":{},"p":[{},5.5],"late":[{},5.5],"ps":[[{},5.5],[-41.0,7.5]],"r":{{"gte":{},"lte":{}}}}})",
            id, i % 3 ? "a" : "b", i, i, lon, late, lon, match ? 10 : 900, match ? 20 : 950);
        builder.addRaw([json](api::Map& doc, std::pmr::memory_resource& mr) {
          std::string error;
          if (!api::read_json(doc, api::build::arenaStr(mr, json), mr, &error)) throw std::runtime_error(error);
        });
      }
      builder.commit();
      ASSERT_TRUE(helper.submit(builder).success);
    }
    ASSERT_EQ(8u, segments());
  }

  static size_t segments() {
    return CollectionHelper("bounded").collection().getReaderManager().getReader()->segments().size();
  }

  static std::string body(const std::string& query, int64_t countLimit, const std::string& extra) {
    return R"({"query":)" + query
        + R"(,"fields":["id"],"get_scores":true,"document_format":"columns","limit":10,"count_limit":)"
        + std::to_string(countLimit) + extra + "}";
  }

  static std::string box(const std::string& field) {
    return R"({"geo_box":{"field":")" + field + R"(","min_lat":0,"max_lat":60,"min_lon":0,"max_lon":20}})";
  }

  void compare(const std::string& query, const std::string& extra) {
    SearchOverridesGuard guard(TopDocsReq::disableConstantEarlyStopForTests);
    auto exact = run(body(query, -1, extra), 1);
    for (int64_t limit : {0, 1, 9, 50, 1000, 3000, 28000, 45000, 61677, 1000000}) {
      for (int parallel : {1, -1}) {
        TopDocsReq::disableConstantEarlyStopForTests = true;
        auto full = run(body(query, limit, extra), parallel);
        TopDocsReq::disableConstantEarlyStopForTests = false;
        auto early = run(body(query, limit, extra), parallel);
        auto context = query + extra + " " + std::to_string(limit);
        ASSERT_TRUE(full->docList() && early->docList()) << context;
        EXPECT_EQ(ranked(*full), ranked(*early)) << context;
        if (parallel != 1) {
          // Concurrent segments may finish before any of them stops, on either path.
          if (limit > 0) expectCount(*early, exact->getMatchCount(), limit);
          continue;
        }
        EXPECT_EQ(full->docList()->found, early->docList()->found) << context;
        EXPECT_EQ(full->docList()->found_gte, early->docList()->found_gte) << context;
      }
    }
  }
};

TEST_F(ConstantEarlyStopTest, matchesTheFullRead) {
  std::string polygon = R"({"geo_polygon":{"field":"p","polygons":[{"points":[
      {"lat":0,"lon":0},{"lat":60,"lon":0},{"lat":60,"lon":20},{"lat":0,"lon":20}]}]}})";
  std::vector<std::string> queries = {box("p"), box("ps"), box("late"), polygon,
      R"({"range":{"field":"r","gte":5,"lte":30}})",
      R"({"range":{"field":"n_i","gte":100,"lte":31000}})",
      R"({"range":{"field":"n","gte":100,"lte":31000}})",
      R"({"constant_score":{"query":)" + box("p") + R"(,"score":2}})",
      R"({"boolean":{"filter":[)" + box("p") + "]}}",
      R"({"boolean":{"filter":[)" + box("p") + R"(,{"match":{"field":"tag_s","val":"a"}}]}})"};
  auto all = [&] {
    for (const auto& query : queries) {
      for (std::string extra : {"", R"(,"offset":40)", R"(,"filter":["tag_s:b"])", R"(,"limit":0)",
                                R"(,"filter":["n_i:>=32000"])"}) {
        compare(query, extra);
      }
    }
  };
  all();
  // Deletes in a scanned, a later large and a small segment.
  std::vector<std::string> ids;
  for (int32_t i = 0; i < 300; i++) ids.push_back(std::to_string(i));
  for (int32_t i = 0; i < 40; i++) ids.push_back(std::to_string(LARGE + 7 * i));
  for (int32_t i = 0; i < 40; i++) ids.push_back(std::to_string(2 * LARGE + i));
  ASSERT_TRUE(CollectionHelper("bounded").deleteByIds(ids, UpdateMessage::COMMIT).success);
  ASSERT_EQ(8u, segments());
  all();
}

TEST_F(ConstantEarlyStopTest, readsAPrefixAndSkipsSettledSegments) {
  SearchOverridesGuard guard(TopDocsReq::disableConstantEarlyStopForTests);
  SkipStatsScope stats;
  TopDocsReq::disableConstantEarlyStopForTests = true;
  run(body(box("p"), 1000, ""), 1);
  EXPECT_EQ(8, SkipStats::geoBKDArms);
  TopDocsReq::disableConstantEarlyStopForTests = false;
  for (std::string query : {box("p"), R"({"constant_score":{"query":)" + box("p") + "}}"}) {
    SkipStats::reset();
    auto result = run(body(query, 1000, ""), 1);
    EXPECT_TRUE(result->docList()->found_gte);
    EXPECT_EQ(0, SkipStats::geoBKDArms) << query;
    EXPECT_EQ(4096, SkipStats::bkdPrefixScanDocs) << query;
    EXPECT_EQ(7, SkipStats::constantSettledSegments) << query;
  }
  // The scan meets no match, so the BKD completes the segment.
  SkipStats::reset();
  run(body(box("late"), 1000, ""), 1);
  EXPECT_EQ(4096, SkipStats::bkdPrefixScanDocs);
  EXPECT_EQ(1, SkipStats::geoBKDArms);
  // The small segments have no match and are pruned.
  EXPECT_EQ(1, SkipStats::constantSettledSegments);
}
