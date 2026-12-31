// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/query/BooleanQuery.h"
#include "luxir/query/BooleanWeight.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/FilterCache.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

struct BulkExclusionGuard {
  bool saved = BooleanQuery::disableBulkExclusionForTests;

  explicit BulkExclusionGuard(bool disabled) {
    BooleanQuery::disableBulkExclusionForTests = disabled;
  }

  ~BulkExclusionGuard() {
    BooleanQuery::disableBulkExclusionForTests = saved;
  }
};

struct WindowCountGuard {
  bool saved = BooleanQuery::ConjunctionBulkScorer::disableNegatedCountForTests;

  explicit WindowCountGuard(bool disabled) {
    BooleanQuery::ConjunctionBulkScorer::disableNegatedCountForTests = disabled;
  }

  ~WindowCountGuard() {
    BooleanQuery::ConjunctionBulkScorer::disableNegatedCountForTests = saved;
  }
};

struct ProhibitedCacheGuard {
  bool saved = QueryPrep::disableProhibitedCacheForTests;

  explicit ProhibitedCacheGuard(bool disabled) {
    QueryPrep::disableProhibitedCacheForTests = disabled;
  }

  ~ProhibitedCacheGuard() {
    QueryPrep::disableProhibitedCacheForTests = saved;
  }
};

struct WholeMembershipGuard {
  bool saved = QueryPrep::disableWholeMembershipPlanForTests;

  explicit WholeMembershipGuard(bool disabled) {
    QueryPrep::disableWholeMembershipPlanForTests = disabled;
  }

  ~WholeMembershipGuard() {
    QueryPrep::disableWholeMembershipPlanForTests = saved;
  }
};

struct ProhibitedVerificationCacheGuard {
  bool saved = BooleanQuery::disableProhibitedVerificationCacheForTests;

  explicit ProhibitedVerificationCacheGuard(bool disabled) {
    BooleanQuery::disableProhibitedVerificationCacheForTests = disabled;
  }

  ~ProhibitedVerificationCacheGuard() {
    BooleanQuery::disableProhibitedVerificationCacheForTests = saved;
  }
};

struct SkipStatsGuard {
  bool saved = SkipStats::enabled;

  SkipStatsGuard() {
    SkipStats::enabled = true;
    SkipStats::reset();
  }

  ~SkipStatsGuard() {
    SkipStats::enabled = saved;
    SkipStats::reset();
  }
};

struct Counters {
  int64_t engagements;
  int64_t windows;
  int64_t fills;
  int64_t disabledFallbacks;
  int64_t shapeFallbacks;
  int64_t positiveSegmentFallbacks;
  int64_t unsupportedFallbacks;
  int64_t phraseAdmits;
  int64_t phraseRejects;
  int64_t maxScoreWindows;
  int64_t cachePullHits;
  int64_t cachePullBuilds;
  int64_t cachePullBypasses;
  int64_t cachePullRoutingBypasses;
  int64_t cacheDenseCountHits;
  int64_t cacheDenseCountBuilds;
  int64_t cacheDenseCountBypasses;
  int64_t cacheDenseCountRoutingBypasses;
  int64_t cacheMaxScoreHits;
  int64_t cacheMaxScoreBuilds;
  int64_t cacheMaxScoreBypasses;
  int64_t cacheMaxScoreRoutingBypasses;
  int64_t cacheCandidateHits;
  int64_t cacheCandidateBuilds;
  int64_t cacheCandidateBypasses;
  int64_t cacheCandidateRoutingBypasses;
};

struct TopRun {
  std::vector<std::string> ids;
  std::vector<float> scores;
  Counters counters;
};

TopRun collectTopRun(const LocalReq& req) {
  TopRun result;
  const auto* docs = req.docList("q");
  if (docs != nullptr) {
    const auto* ids = docs->columns.find("id");
    const auto* scores = docs->columns.find("_score_");
    if (ids != nullptr && scores != nullptr) {
      const auto& idValues = std::get<api::ColStr>(ids->kind).v;
      const auto& scoreValues = std::get<api::ColFloat>(scores->kind).v;
      for (std::string_view id : idValues) {
        result.ids.emplace_back(id);
      }
      result.scores.assign(scoreValues.begin(), scoreValues.end());
    }
  }
  result.counters = {
      .engagements = SkipStats::bulkExclusionEngagements,
      .windows = SkipStats::bulkExclusionWindows,
      .fills = SkipStats::bulkExclusionFills,
      .disabledFallbacks = SkipStats::bulkExclusionDisabledFallbacks,
      .shapeFallbacks = SkipStats::bulkExclusionShapeFallbacks,
      .positiveSegmentFallbacks =
          SkipStats::bulkExclusionPositiveSegmentFallbacks,
      .unsupportedFallbacks = SkipStats::bulkExclusionUnsupportedFallbacks,
      .phraseAdmits = SkipStats::phraseExclusionWindowAdmits,
      .phraseRejects = SkipStats::phraseExclusionWindowRejects,
      .maxScoreWindows = SkipStats::maxScoreInnerWindows,
      .cachePullHits = SkipStats::prohibitedCachePullHits,
      .cachePullBuilds = SkipStats::prohibitedCachePullBuilds,
      .cachePullBypasses = SkipStats::prohibitedCachePullBypasses,
      .cachePullRoutingBypasses =
          SkipStats::prohibitedCachePullRoutingBypasses,
      .cacheDenseCountHits = SkipStats::prohibitedCacheDenseCountHits,
      .cacheDenseCountBuilds = SkipStats::prohibitedCacheDenseCountBuilds,
      .cacheDenseCountBypasses = SkipStats::prohibitedCacheDenseCountBypasses,
      .cacheDenseCountRoutingBypasses =
          SkipStats::prohibitedCacheDenseCountRoutingBypasses,
      .cacheMaxScoreHits = SkipStats::prohibitedCacheMaxScoreHits,
      .cacheMaxScoreBuilds = SkipStats::prohibitedCacheMaxScoreBuilds,
      .cacheMaxScoreBypasses = SkipStats::prohibitedCacheMaxScoreBypasses,
      .cacheMaxScoreRoutingBypasses =
          SkipStats::prohibitedCacheMaxScoreRoutingBypasses,
      .cacheCandidateHits = SkipStats::prohibitedCacheCandidateHits,
      .cacheCandidateBuilds = SkipStats::prohibitedCacheCandidateBuilds,
      .cacheCandidateBypasses = SkipStats::prohibitedCacheCandidateBypasses,
      .cacheCandidateRoutingBypasses =
          SkipStats::prohibitedCacheCandidateRoutingBypasses,
  };
  return result;
}

api::Query scoredDisjunction(
    std::pmr::memory_resource& mr, std::string_view left,
    std::string_view right, std::span<const api::Query> prohibited) {
  std::array<api::Query, 2> optional = {
      qb::match(mr, "body_w", left),
      qb::match(mr, "body_w", right)};
  return qb::boolean(mr, {}, optional, prohibited, {}, 1);
}

TopRun runTop(CollectionHelper& helper, bool disabled,
              std::string_view left, std::string_view right,
              std::string_view exclusion = "ex0",
              bool phraseExclusion = false, bool disjunctiveExclusion = false,
              int32_t topK = 10, bool disableProhibitedCache = false) {
  BulkExclusionGuard bulkGuard(disabled);
  ProhibitedCacheGuard cacheGuard(disableProhibitedCache);
  SkipStatsGuard statsGuard;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q");
  top.getScores().fields({"id"}).limit(topK);

  std::vector<api::Query> prohibited;
  if (phraseExclusion) {
    prohibited.push_back(
        qb::phraseWords(top.mr(), "body_w", {"exclude", "phrase"}));
  } else if (disjunctiveExclusion) {
    std::array<api::Query, 2> terms = {
        qb::match(top.mr(), "body_w", "ex0"),
        qb::match(top.mr(), "body_w", "ex1")};
    prohibited.push_back(qb::boolean(top.mr(), {}, terms));
  } else {
    prohibited.push_back(qb::match(top.mr(), "body_w", exclusion));
  }
  top.rawQuery() = scoredDisjunction(
      top.mr(), left, right, prohibited);
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();

  return collectTopRun(*req);
}

TopRun runPullTop(CollectionHelper& helper, std::string_view exclusion,
                  bool disableProhibitedCache = false) {
  ProhibitedCacheGuard cacheGuard(disableProhibitedCache);
  SkipStatsGuard statsGuard;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q");
  top.getScores().fields({"id"}).limit(20);
  top.rawQuery() = qb::boolean(
      top.mr(), {qb::match(top.mr(), "body_w", "left")}, {},
      {qb::match(top.mr(), "body_w", exclusion)});
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return collectTopRun(*req);
}

TopRun runCandidateTop(CollectionHelper& helper,
                       std::string_view exclusion = "ex0",
                       bool disableProhibitedCache = false) {
  ProhibitedCacheGuard cacheGuard(disableProhibitedCache);
  SkipStatsGuard statsGuard;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q");
  top.matchFilter("body_w", "ex1");
  top.getScores().fields({"id"}).limit(20);
  top.rawQuery() = qb::boolean(
      top.mr(), {qb::match(top.mr(), "body_w", "left")}, {},
      {qb::match(top.mr(), "body_w", exclusion)});
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return collectTopRun(*req);
}

enum class ExclusionShape : uint8_t {
  MULTIPLE,
  NESTED_OR,
  EMPTY,
  MATCH_ALL,
};

TopRun runExclusionShape(CollectionHelper& helper, ExclusionShape shape,
                         bool disableProhibitedCache = false) {
  ProhibitedCacheGuard cacheGuard(disableProhibitedCache);
  SkipStatsGuard statsGuard;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q");
  top.getScores().fields({"id"}).limit(20);
  std::vector<api::Query> prohibited;
  if (shape == ExclusionShape::MULTIPLE) {
    prohibited.push_back(qb::match(top.mr(), "body_w", "ex0"));
    prohibited.push_back(qb::match(top.mr(), "body_w", "ex1"));
  } else if (shape == ExclusionShape::NESTED_OR) {
    std::array<api::Query, 2> members = {
        qb::match(top.mr(), "body_w", "ex0"),
        qb::match(top.mr(), "body_w", "ex1")};
    prohibited.push_back(qb::boolean(top.mr(), {}, members));
  } else if (shape == ExclusionShape::EMPTY) {
    prohibited.push_back(qb::match(top.mr(), "body_w", "missing_ex"));
  } else {
    prohibited.push_back(qb::all());
  }
  top.rawQuery() = qb::boolean(
      top.mr(), std::array{qb::match(top.mr(), "body_w", "left")}, {}, prohibited);
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return collectTopRun(*req);
}

struct CountRun {
  int64_t count = 0;
  int64_t hits = 0;
  int64_t builds = 0;
  int64_t bypasses = 0;
  int64_t routingBypasses = 0;
};

// Counts left and right without ex0; with `optional` terms, any of the first so many.
CountRun runCachedCount(CollectionHelper& helper,
                        bool disableProhibitedCache = false, size_t optional = 0) {
  ProhibitedCacheGuard cacheGuard(disableProhibitedCache);
  WholeMembershipGuard wholeGuard(true);
  SkipStatsGuard statsGuard;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q").countLimit().limit(0);
  std::array terms = {qb::match(top.mr(), "body_w", "left"), qb::match(top.mr(), "body_w", "right")};
  std::array prohibited = {qb::match(top.mr(), "body_w", "ex0")};
  top.rawQuery() = optional == 0 ? qb::boolean(top.mr(), terms, {}, prohibited)
      : qb::boolean(top.mr(), {}, std::span(terms).first(optional), prohibited);
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return {
      req->getMatchCount(),
      SkipStats::prohibitedCacheDenseCountHits,
      SkipStats::prohibitedCacheDenseCountBuilds,
      SkipStats::prohibitedCacheDenseCountBypasses,
      SkipStats::prohibitedCacheDenseCountRoutingBypasses,
  };
}

int64_t runCount(CollectionHelper& helper, bool disabled,
                 std::string_view left, std::string_view right,
                 std::string_view exclusion) {
  BulkExclusionGuard bulkGuard(disabled);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q").countLimit().limit(0);
  std::array<api::Query, 1> prohibited = {
      qb::match(top.mr(), "body_w", exclusion)};
  top.rawQuery() = scoredDisjunction(
      top.mr(), left, right, prohibited);
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return req->getMatchCount();
}

void expectSameTop(const TopRun& expected, const TopRun& actual) {
  EXPECT_EQ(expected.ids, actual.ids);
  ASSERT_EQ(expected.scores.size(), actual.scores.size());
  for (size_t i = 0; i < expected.scores.size(); i++) {
    EXPECT_FLOAT_EQ(expected.scores[i], actual.scores[i]) << "hit=" << i;
  }
}

void addSegment(CollectionHelper& helper, std::string_view prefix,
                int32_t count, bool includeRight, bool includeExclusion) {
  std::vector<Doc> docs;
  docs.reserve((size_t) count);
  for (int32_t doc = 0; doc < count; doc++) {
    std::string body = "filler left";
    if (includeRight && (doc % 3) != 0) {
      body += " right";
    }
    if ((doc % 5) == 0) {
      body += " left left";
    }
    if (includeExclusion && (doc % 7) == 0) {
      body += " ex0";
    }
    if ((doc % 11) == 0) {
      body += " ex1";
    }
    if ((doc % 13) == 0) {
      body += " exclude phrase";
    }
    if ((doc % 100) == 0) {
      body += " array_ex";
    }
    if (doc == 1) {
      body += " sparse_ex";
    }
    docs.push_back(flatdoc(
        "id", std::string(prefix) + std::to_string(doc),
        "body_w", body));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
}

}  // namespace

class BulkExclusionTest : public LuxirTest {
public:
  CollectionHelper helper;
};

TEST_F(BulkExclusionTest, scoredDisjunctionEngagesAndMatchesDisabledOracle) {
  addSegment(helper, "a_", 3000, true, true);
  addSegment(helper, "b_", 3000, true, true);

  TopRun bulk = runTop(helper, false, "left", "right");
  TopRun pull = runTop(helper, true, "left", "right");
  expectSameTop(pull, bulk);
  EXPECT_GT(bulk.counters.engagements, 0);
  EXPECT_GT(bulk.counters.windows, 0);
  EXPECT_GT(bulk.counters.fills, 0);
  EXPECT_GT(bulk.counters.maxScoreWindows, 0);
  EXPECT_GT(pull.counters.disabledFallbacks, 0);
  EXPECT_EQ(pull.counters.engagements, 0);
}

TEST_F(BulkExclusionTest, phraseExclusionEngagesAndMatchesDisabledOracle) {
  addSegment(helper, "p_", 1000, true, true);
  addSegment(helper, "q_", 1000, true, true);
  TopRun bulk = runTop(
      helper, false, "left", "right", "ex0", /*phraseExclusion=*/true);
  TopRun pull = runTop(
      helper, true, "left", "right", "ex0", /*phraseExclusion=*/true);
  expectSameTop(pull, bulk);
  EXPECT_GT(bulk.counters.phraseAdmits, 0);
  EXPECT_EQ(bulk.counters.phraseRejects, 0);
  EXPECT_EQ(bulk.counters.unsupportedFallbacks, 0);
  EXPECT_GT(bulk.counters.engagements, 0);
  EXPECT_GT(bulk.counters.windows, 0);
  EXPECT_GT(bulk.counters.fills, 0);
  EXPECT_GT(bulk.counters.maxScoreWindows, 0);
  EXPECT_GT(pull.counters.disabledFallbacks, 0);
}

TEST_F(BulkExclusionTest, singleTermPositiveKeepsPullPath) {
  addSegment(helper, "s_", 1000, true, true);
  BulkExclusionGuard bulkGuard(false);
  SkipStatsGuard statsGuard;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q");
  top.getScores().fields({"id"}).limit(10);
  top.rawQuery() = qb::boolean(
      top.mr(), {qb::match(top.mr(), "body_w", "left")}, {},
      {qb::match(top.mr(), "body_w", "ex0")});
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_GT(SkipStats::bulkExclusionShapeFallbacks, 0);
  EXPECT_EQ(SkipStats::bulkExclusionEngagements, 0);
  EXPECT_EQ(SkipStats::maxScoreInnerWindows, 0);
}

TEST_F(BulkExclusionTest, segmentAdmissionIsIndependent) {
  addSegment(helper, "full_", 800, true, true);
  addSegment(helper, "one_", 800, false, true);
  addSegment(helper, "noex_", 800, true, false);

  TopRun bulk = runTop(
      helper, false, "left", "right", "ex0", false,
      /*disjunctiveExclusion=*/true, 100);
  TopRun pull = runTop(
      helper, true, "left", "right", "ex0", false,
      /*disjunctiveExclusion=*/true, 100);
  expectSameTop(pull, bulk);
  EXPECT_GT(bulk.counters.engagements, 0);
  EXPECT_GT(bulk.counters.positiveSegmentFallbacks, 0);
  EXPECT_GT(bulk.counters.fills, bulk.counters.windows);
}

TEST_F(BulkExclusionTest, cachedMaxScoreExclusionBuildsThenHits) {
  addSegment(helper, "m0_", 5000, true, true);
  addSegment(helper, "m1_", 5000, true, true);

  TopRun oracle = runTop(
      helper, false, "left", "right", "ex0", false, false, 100, true);
  TopRun bypass = runTop(
      helper, false, "left", "right", "ex0", false, false, 100);
  TopRun build = runTop(
      helper, false, "left", "right", "ex0", false, false, 100);
  TopRun hit = runTop(
      helper, false, "left", "right", "ex0", false, false, 100);

  expectSameTop(oracle, bypass);
  expectSameTop(oracle, build);
  expectSameTop(oracle, hit);
  EXPECT_GT(bypass.counters.cacheMaxScoreBypasses, 0);
  EXPECT_GT(build.counters.cacheMaxScoreBuilds, 0);
  EXPECT_GT(hit.counters.cacheMaxScoreHits, 0);
  EXPECT_GT(hit.counters.engagements, 0);
}

TEST_F(BulkExclusionTest, verificationRoutedPhraseExclusionBuildsThenHits) {
  ProhibitedVerificationCacheGuard verificationGuard(false);
  addSegment(helper, "ph_", 5000, true, true);

  TopRun oracle = runTop(
      helper, false, "left", "right", "ex0", true, false, 100, true);
  TopRun bypass = runTop(
      helper, false, "left", "right", "ex0", true, false, 100);
  TopRun build = runTop(
      helper, false, "left", "right", "ex0", true, false, 100);
  TopRun hit = runTop(
      helper, false, "left", "right", "ex0", true, false, 100);
  expectSameTop(oracle, bypass);
  expectSameTop(oracle, build);
  expectSameTop(oracle, hit);
  EXPECT_GT(bypass.counters.cacheMaxScoreBypasses, 0);
  EXPECT_GT(build.counters.cacheMaxScoreBuilds, 0);
  EXPECT_GT(hit.counters.cacheMaxScoreHits, 0);
  EXPECT_EQ(0, hit.counters.phraseAdmits);
}

TEST_F(BulkExclusionTest, pullConsumesCachedBitsetAndArrayExclusions) {
  addSegment(helper, "p_", 10000, true, true);

  TopRun denseOracle = runPullTop(helper, "ex0", true);
  runPullTop(helper, "ex0");
  runPullTop(helper, "ex0");
  TopRun denseHit = runPullTop(helper, "ex0");
  expectSameTop(denseOracle, denseHit);
  EXPECT_GT(denseHit.counters.cachePullHits, 0);

  TopRun arrayOracle = runPullTop(helper, "array_ex", true);
  runPullTop(helper, "array_ex");
  runPullTop(helper, "array_ex");
  TopRun arrayHit = runPullTop(helper, "array_ex");
  expectSameTop(arrayOracle, arrayHit);
  EXPECT_GT(arrayHit.counters.cachePullHits, 0);
}

TEST_F(BulkExclusionTest, denseCountConsumesCachedExclusion) {
  addSegment(helper, "c0_", 5000, true, true);
  addSegment(helper, "c1_", 5000, true, true);

  CountRun oracle = runCachedCount(helper, true);
  CountRun bypass = runCachedCount(helper);
  CountRun build = runCachedCount(helper);
  CountRun hit = runCachedCount(helper);
  EXPECT_EQ(oracle.count, bypass.count);
  EXPECT_EQ(oracle.count, build.count);
  EXPECT_EQ(oracle.count, hit.count);
  EXPECT_GT(bypass.bypasses, 0);
  EXPECT_GT(build.builds, 0);
  EXPECT_GT(hit.hits, 0);
}

// Without a required clause one of the optional ones has to match, whether
// min_match says so or not, so they are counted by windows like required ones.
TEST_F(BulkExclusionTest, denseCountOfOptionalClausesConsumesCachedExclusion) {
  addSegment(helper, "o0_", 5000, true, true);
  addSegment(helper, "o1_", 5000, true, true);
  auto countOneByOne = [&](size_t optional) {
    WindowCountGuard pull(true);
    return runCachedCount(helper, true, optional);
  };
  for (size_t optional : {1, 2}) {
    CountRun oracle = countOneByOne(optional), counted = runCachedCount(helper, false, optional);
    EXPECT_GT(oracle.count, 0);
    EXPECT_EQ(oracle.count, counted.count);
    EXPECT_EQ(0, oracle.bypasses + oracle.builds + oracle.hits);
    EXPECT_GT(counted.bypasses + counted.builds + counted.hits, 0);
  }
}

TEST_F(BulkExclusionTest, candidateConjunctionProbesCachedExclusion) {
  addSegment(helper, "b_", 10000, true, true);

  TopRun oracle = runCandidateTop(helper, "ex0", true);
  TopRun bypass = runCandidateTop(helper);
  TopRun build = runCandidateTop(helper);
  TopRun hit = runCandidateTop(helper);
  expectSameTop(oracle, bypass);
  expectSameTop(oracle, build);
  expectSameTop(oracle, hit);
  EXPECT_GT(bypass.counters.cacheCandidateBypasses, 0);
  EXPECT_GT(build.counters.cacheCandidateBuilds, 0);
  EXPECT_GT(hit.counters.cacheCandidateHits, 0);

  TopRun arrayOracle = runCandidateTop(helper, "array_ex", true);
  runCandidateTop(helper, "array_ex");
  runCandidateTop(helper, "array_ex");
  TopRun arrayHit = runCandidateTop(helper, "array_ex");
  expectSameTop(arrayOracle, arrayHit);
  EXPECT_GT(arrayHit.counters.cacheCandidateHits, 0);
}

TEST_F(BulkExclusionTest, sparseExclusionBypassesBeforeSighting) {
  addSegment(helper, "s_", 10000, true, true);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto* cache = reader->filterCache();
  ASSERT_NE(nullptr, cache);
  size_t entriesBefore = cache->entryCountForTest();

  TopRun first = runPullTop(helper, "sparse_ex");
  TopRun second = runPullTop(helper, "sparse_ex");
  TopRun third = runPullTop(helper, "sparse_ex");
  EXPECT_GT(first.counters.cachePullRoutingBypasses, 0);
  EXPECT_GT(second.counters.cachePullRoutingBypasses, 0);
  EXPECT_GT(third.counters.cachePullRoutingBypasses, 0);
  EXPECT_EQ(0, third.counters.cachePullHits);
  EXPECT_EQ(0, third.counters.cachePullBuilds);
  EXPECT_EQ(0, third.counters.cachePullBypasses);
  EXPECT_EQ(entriesBefore, cache->entryCountForTest());
}

TEST_F(BulkExclusionTest, multipleNestedEmptyAndMatchAllExclusions) {
  addSegment(helper, "n_", 10000, true, true);

  TopRun multipleOracle = runExclusionShape(
      helper, ExclusionShape::MULTIPLE, true);
  runExclusionShape(helper, ExclusionShape::MULTIPLE);
  runExclusionShape(helper, ExclusionShape::MULTIPLE);
  TopRun multipleHit = runExclusionShape(helper, ExclusionShape::MULTIPLE);
  expectSameTop(multipleOracle, multipleHit);
  EXPECT_GE(multipleHit.counters.cachePullHits, 2);

  TopRun nestedOracle = runExclusionShape(
      helper, ExclusionShape::NESTED_OR, true);
  runExclusionShape(helper, ExclusionShape::NESTED_OR);
  runExclusionShape(helper, ExclusionShape::NESTED_OR);
  TopRun nestedHit = runExclusionShape(helper, ExclusionShape::NESTED_OR);
  expectSameTop(nestedOracle, nestedHit);
  EXPECT_GT(nestedHit.counters.cachePullHits, 0);
  EXPECT_EQ(multipleHit.ids, nestedHit.ids);

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto* cache = reader->filterCache();
  ASSERT_NE(nullptr, cache);
  size_t entriesBeforeConstants = cache->entryCountForTest();
  TopRun emptyOracle = runExclusionShape(
      helper, ExclusionShape::EMPTY, true);
  TopRun empty = runExclusionShape(helper, ExclusionShape::EMPTY);
  expectSameTop(emptyOracle, empty);
  TopRun all = runExclusionShape(helper, ExclusionShape::MATCH_ALL);
  EXPECT_TRUE(all.ids.empty());
  EXPECT_EQ(entriesBeforeConstants, cache->entryCountForTest());
}

TEST_F(BulkExclusionTest, cachedExclusionComposesDeleteLiveness) {
  addSegment(helper, "d_", 10000, true, true);
  runPullTop(helper, "ex0");
  runPullTop(helper, "ex0");
  TopRun beforeDelete = runPullTop(helper, "ex0");
  EXPECT_GT(beforeDelete.counters.cachePullHits, 0);

  ASSERT_TRUE(helper.deleteById("d_0", UpdateMessage::COMMIT).success);
  TopRun oracle = runPullTop(helper, "ex0", true);
  TopRun hit = runPullTop(helper, "ex0");
  expectSameTop(oracle, hit);
  EXPECT_GT(hit.counters.cachePullHits, 0);
}

TEST_F(BulkExclusionTest, randomizedCountAndScoreMatchDisabledOracle) {
  uint32_t state = 0x6d2b79f5u;
  auto random = [&]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };
  constexpr std::array<std::string_view, 5> positives = {
      "p0", "p1", "p2", "p3", "p4"};
  constexpr std::array<std::string_view, 4> exclusions = {
      "x0", "x1", "x2", "x3"};

  for (int32_t segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int32_t doc = 0; doc < 900; doc++) {
      std::string body = "filler";
      for (std::string_view term : positives) {
        if ((random() % 100) < 55) {
          body += " ";
          body += term;
          if ((random() % 5) == 0) {
            body += " ";
            body += term;
          }
        }
      }
      for (std::string_view term : exclusions) {
        if ((random() % 100) < 23) {
          body += " ";
          body += term;
        }
      }
      docs.push_back(flatdoc(
          "id", "r_" + std::to_string(segment) + "_"
              + std::to_string(doc),
          "body_w", body));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  for (int32_t iter = 0; iter < 12; iter++) {
    size_t leftIndex = (size_t) (random() % positives.size());
    size_t rightIndex = (size_t) (random() % positives.size());
    if (leftIndex == rightIndex) {
      rightIndex = (rightIndex + 1) % positives.size();
    }
    std::string_view left = positives[leftIndex];
    std::string_view right = positives[rightIndex];
    std::string_view exclusion =
        exclusions[(size_t) (random() % exclusions.size())];

    TopRun bulk = runTop(
        helper, false, left, right, exclusion, false, false, 50);
    TopRun pull = runTop(
        helper, true, left, right, exclusion, false, false, 50);
    expectSameTop(pull, bulk);
    EXPECT_EQ(runCount(helper, false, left, right, exclusion),
              runCount(helper, true, left, right, exclusion));
  }
}

// A facet beside a ranking counts the matches of every filter and exclusion.
// Two filters come first, while neither is cached.
TEST_F(BulkExclusionTest, facetBesideRankingCountsFiltersAndExclusions) {
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 20000; doc++) {
    std::string body = doc % 5 != 0 ? "lead" : "other";
    if (doc % 7 == 0) body += " excluded";
    if (doc % 50 == 0) body += " rare";
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", body, "all_s", "all",
                           "color_s", doc % 11 == 0 ? "red" : "blue", "size_s", doc % 3 == 0 ? "small" : "large"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  for (bool second : {true, false}) for (bool excluded : {false, true}) for (bool rare : {false, true})
  for (bool collapsed : {false, true}) {
    SCOPED_TRACE(testing::Message() << "rare=" << rare << " excluded=" << excluded << " second=" << second
                 << " collapsed=" << collapsed);
    int64_t expected = 0;
    for (int32_t doc = 0; doc < 20000; doc++) {
      expected += (rare ? doc % 50 == 0 : doc % 5 != 0) && doc % 11 == 0
          && !(excluded && doc % 7 == 0) && !(second && doc % 3 != 0);
    }
    for (int run = 0; run < 4; run++) {
      auto req = localReq(helper.getSearchEngine());
      req->collection("main");
      auto& top = req->topDocs("q").countLimit().limit(10);
      top.getScores();
      std::vector<api::Query> prohibited, filters{qb::match(top.mr(), "color_s", "red")};
      if (excluded) prohibited.push_back(qb::match(top.mr(), "body_w", "excluded"));
      if (second) filters.push_back(qb::match(top.mr(), "size_s", "small"));
      top.rawQuery() = qb::boolean(
          top.mr(), std::array{qb::match(top.mr(), "body_w", rare ? "rare" : "lead")}, {}, prohibited, filters);
      if (collapsed) {
        auto* collapse = api::build::allocMessage<api::Collapse>(top.mr());
        api::build::allocArray(collapse->field, 1, top.mr())[0] = "id";
        std::get<api::TopDocs>(top.rawOp().kind).collapse = collapse;
      }
      top.facet("all", "all_s");
      req->execute(false);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(expected, req->getMatchCount());
      const auto* facet = std::get_if<api::FacetResult>(&(*req->docList("q")->ops.find("all"))->kind);
      ASSERT_NE(nullptr, facet);
      ASSERT_EQ(1u, facet->counts.size());
      EXPECT_EQ(expected, facet->counts[0]);
    }
  }
}

// Nothing is scored here, so a page is the first matches of the windows that
// also count them. The excluded docs are among the first ones.
TEST_F(BulkExclusionTest, pageOfUnscoredQueryKeepsExclusion) {
  // A cached filter would answer without these windows.
  auto& cache = helper.getIndexWriter()->snapshots.readers.filterCache;
  auto saved = std::exchange(cache, std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0}));
  auto restore = scope_guard([&]() noexcept { cache = saved; });
  std::vector<Doc> docs;
  for (int doc = 0; doc < 3 * DocsEnumMeta::L1_DOCS; doc++) {
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w",
        std::format("{} {} {}", doc % 2 ? "pad" : "alpha", doc % 4 ? "pad" : "zulu", doc % 3 ? "pad" : "third")));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT, 1);
  for (std::string_view shape : {"filter", "two filters", "required"}) for (int minMatch : {0, 1})
  for (bool domain : {false, true}) for (int limit : {0, 1, 10, 200}) {
    SCOPED_TRACE(std::format("{} min_match={} domain={} limit={}", shape, minMatch, domain, limit));
    bool every = shape == "required", third = domain || shape == "two filters";
    std::vector<std::string> expected;
    for (int doc = 0; doc < (int)docs.size(); doc++) {
      if (doc % 4 && (every || doc % 2 == 0) && (!third || doc % 3 == 0)) expected.push_back(std::to_string(doc));
    }
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").countLimit().getScores().fields({"id"}).limit(limit).batchSize(limit + 1);
    auto& mr = top.mr();
    auto term = [&](std::string_view word) { return qb::match(mr, "body_w", word); };
    // A required clause that every match satisfies alike is not scored either.
    std::array inner{qb::boolean(mr, {}, {every ? qb::exists(mr, "body_w") : term("alpha")}, {term("zulu")}, {}, minMatch)};
    std::vector<api::Query> filters;
    if (!every) filters.push_back(inner[0]);
    if (shape == "two filters") filters.push_back(term("third"));
    top.rawQuery() = every ? qb::boolean(mr, inner) : qb::boolean(mr, std::span<const api::Query>{}, {}, {}, filters);
    if (domain) top.filter(term("third"));
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ((int64_t)expected.size(), req->getMatchCount("q"));
    expected.resize(std::min(expected.size(), (size_t)limit));
    TopRun run = collectTopRun(*req);
    EXPECT_EQ(expected, run.ids);
    EXPECT_EQ(std::vector<float>(expected.size(), 0.0f), run.scores);
  }
}

// A union goes on right behind its last doc and asks its members from there,
// also a member that already passed two excluded docs to a later match.
TEST_F(BulkExclusionTest, unionDoesNotBringBackDocsExcludedInside) {
  std::vector<Doc> docs;
  for (int doc = 0; doc < 2 * DocsEnumMeta::L1_DOCS; doc++) {
    std::string_view word = doc == 0 ? "first" : doc < 3 ? "excluded" : doc == 3 ? "zulu" : "pad";
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", std::format("{} all", word), "num_i", (int64_t)(doc == 1 || doc == 2 || doc >= 50)));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT, 1);
  for (std::string_view shape : {"optional", "min_match 2", "required"}) for (int limit : {0, 1, 10}) {
    SCOPED_TRACE(std::format("{} limit={}", shape, limit));
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").countLimit().limit(limit);
    auto& mr = top.mr();
    auto term = [&](std::string_view word) { return qb::match(mr, "body_w", word); };
    std::vector<api::Query> any{term("first"), qb::boolean(mr, {}, {qb::match(mr, "num_i", "1")}, {term("excluded")})};
    int minMatch = shape == "min_match 2" ? 2 : 0;
    if (minMatch) any.push_back(term("all"));
    auto query = qb::boolean(mr, std::span<const api::Query>{}, any, std::array{term("zulu")}, {}, minMatch);
    top.rawQuery() = shape == "required" ? qb::boolean(mr, {term("all"), query}) : query;
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(1 + 2 * DocsEnumMeta::L1_DOCS - 50, req->getMatchCount());
  }
}

// The same few docs as a domain are an array in a large segment and a bitset in
// a small one, and beside the query they are a filter clause.
TEST_F(BulkExclusionTest, pageOfUnscoredConjunctionIsTheSameInEveryDomain) {
  constexpr int kLarge = 5 * DocsEnumMeta::L1_DOCS, kSmall = DocsEnumMeta::L1_DOCS + 1000;
  auto picked = [](int doc) { return doc < kSmall && doc % 25 == 0; };
  std::vector<std::string> matches;
  int picks = 0;
  for (int doc = 0; doc < kSmall; doc++) {
    picks += picked(doc);
    if (picked(doc) && doc % 2 == 0 && (doc % 3 == 0 || doc % 11 == 0) && doc % 7) matches.push_back(std::to_string(doc));
  }
  ASSERT_LE(picks, DocSetBuilder::arrayLimitFor(kLarge));
  ASSERT_GT(picks, DocSetBuilder::arrayLimitFor(kSmall));
  for (int size : {kLarge, kSmall}) {
    std::string_view name = size == kLarge ? "array_domain" : "bitset_domain";
    CollectionHelper index(name);
    // A cached filter would answer without these windows.
    index.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
    std::vector<Doc> docs;
    for (int doc = 0; doc < size; doc++) {
      docs.push_back(flatdoc("id", std::to_string(doc), "body_w", std::format("{} {} {} {} {}", doc % 2 ? "pad" : "alpha",
          doc % 3 ? "pad" : "beta", doc % 11 ? "pad" : "gamma", doc % 7 ? "pad" : "zulu", picked(doc) ? "pick" : "pad")));
    }
    index.indexAll(docs, UpdateMessage::COMMIT, 1);
    for (bool domain : {true, false}) for (int limit : {0, 1, 10, 200}) {
      SCOPED_TRACE(std::format("{} docs, domain={} limit={}", size, domain, limit));
      SkipStatsGuard stats;
      auto req = localReq(index.getSearchEngine());
      auto& outer = req->collection(name).topDocs("q").countLimit().limit(domain ? 0 : limit).fields({"id"});
      auto& top = domain ? outer.topDocs("inner").countLimit().limit(limit).fields({"id"}) : outer;
      auto& mr = top.mr();
      auto term = [&](std::string_view word) { return qb::match(mr, "body_w", word); };
      std::vector filters{qb::boolean(mr, std::span<const api::Query>{}, std::array{term("beta"), term("gamma")},
                                      std::array{term("zulu")}, std::array{term("alpha")}, 1)};
      if (domain) outer.rawQuery() = term("pick");
      else filters.push_back(term("pick"));
      top.rawQuery() = qb::boolean(mr, std::span<const api::Query>{}, {}, {}, filters);
      req->execute(false);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      const auto* list = domain ? req->docList("q")->ops.at("inner")->docList() : req->docList("q");
      EXPECT_EQ((int64_t) matches.size(), list->found);
      std::vector<std::string> ids;
      if (list->row_count > 0) {
        for (std::string_view id : std::get<api::ColStr>(list->columns.at("id").kind).v) ids.emplace_back(id);
      }
      EXPECT_EQ(std::vector(matches.begin(), matches.begin() + std::min((int) matches.size(), limit)), ids);
      EXPECT_GT(SkipStats::conjDenseCountWindows + SkipStats::conjDenseMatchWindows, 0);
    }
  }
}

// The count goes on where the page ended, also with a match right behind it.
TEST_F(BulkExclusionTest, countGoesOnBehindThePage) {
  auto& cache = helper.getIndexWriter()->snapshots.readers.filterCache;
  auto saved = std::exchange(cache, std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0}));
  auto restore = scope_guard([&]() noexcept { cache = saved; });
  std::vector<Doc> docs;
  for (int doc = 0; doc < 2 * DocsEnumMeta::L1_DOCS; doc++) {
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w",
        doc < DocsEnumMeta::L1_DOCS ? "gamma alpha" : doc == DocsEnumMeta::L1_DOCS ? "gamma beta" : "gamma"));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT, 1);
  using Conjunction = BooleanQuery::ConjunctionBulkScorer;
  for (bool sparse : {false, true}) for (bool nested : {false, true}) for (int limit : {0, 1, 10, 200}) {
    SCOPED_TRACE(std::format("sparse={} nested={} limit={}", sparse, nested, limit));
    SearchOverridesGuard dense(Conjunction::denseThresholdInverseForTests, Conjunction::termTailDenseThresholdInverseForTests);
    if (sparse) Conjunction::denseThresholdInverseForTests = Conjunction::termTailDenseThresholdInverseForTests = 1;
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").countLimit().getScores().fields({"id"}).limit(limit).batchSize(limit + 1);
    auto& mr = top.mr();
    auto term = [&](std::string_view word) { return qb::match(mr, "body_w", word); };
    // The lone clause keeps its union as one of two required clauses.
    std::array either{term("alpha"), term("beta")};
    api::Query query = nested
        ? qb::boolean(mr, {}, {qb::boolean(mr, {qb::boolean(mr, std::span<const api::Query>{}, either), term("gamma")})})
        : qb::boolean(mr, std::span<const api::Query>{}, either, {}, std::array{term("gamma")}, 1);
    top.rawQuery() = qb::boolean(mr, {}, {}, {}, {query});
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(DocsEnumMeta::L1_DOCS + 1, req->getMatchCount("q"));
  }
}

// An excluded query that matches nothing in a segment is no reason to sum the
// scores of the rest in another order: 1 + 1 is lost only beside the large one.
TEST_F(BulkExclusionTest, nestedExclusionKeepsScoreBits) {
  helper.indexAll(std::array{flatdoc("id", "g", "body_w", "gamma"), flatdoc("id", "abg", "body_w", "alpha beta gamma"),
                             flatdoc("id", "d", "body_w", "delta")}, UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  auto& top = req->collection("main").topDocs("q").countLimit().getScores().fields({"id"}).limit(10);
  auto& mr = top.mr();
  auto term = [&](std::string_view word, float score) { return qb::constantScore(mr, qb::match(mr, "body_w", word), score); };
  std::array delta = {qb::match(mr, "body_w", "delta")}, absent = {qb::match(mr, "body_w", "absent")};
  std::array optional = {term("alpha", 1), term("beta", 1), term("gamma", 16777216)};
  std::array prohibited = {qb::boolean(mr, {}, delta, absent)};
  top.rawQuery() = qb::boolean(mr, {}, optional, prohibited);
  TopRun result;
  {
    ProhibitedCacheGuard noCache(true);
    SkipStatsGuard stats;
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    result = collectTopRun(*req);
  }
  EXPECT_EQ((std::vector<float>{16777216, 16777216}), result.scores);
  EXPECT_GT(result.counters.engagements, 0);
}

// A clause beside an exclusion is a whole score only if nothing is added to it:
// here a small score counts or is lost with the order of the sum.
TEST_F(BulkExclusionTest, exactCountKeepsScoreBitsOfSumsAroundExclusion) {
  std::vector<Doc> docs;
  for (int doc = 0; doc < 8192; doc++) {
    auto word = [&](std::string_view w, int from, int to) { return doc >= from && doc < to ? w : "pad"; };
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w",
        std::format("{} {} {} {}", word("alpha", 0, 4500), word("beta", 4097, 8192), word("gamma", 4096, 8192), word("zulu", 0, 1))));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT, 1);
  ProhibitedCacheGuard noCache(true);
  WholeMembershipGuard noWhole(true);
  for (int times : {1, 2}) {
    auto run = [&](bool separate) {
      SearchOverridesGuard guard(TopDocsReq::disableProvedDensityCompositionForTests);
      TopDocsReq::disableProvedDensityCompositionForTests = !separate;
      auto req = localReq(helper.getSearchEngine());
      auto& top = req->collection("main").topDocs("q").withStats().fields({"id"}).limit(1);
      auto& mr = top.mr();
      auto term = [&](std::string_view word) { return qb::match(mr, "body_w", word); };
      std::vector<api::Query> alpha((size_t)times, term("alpha")), optional((size_t)times, term("beta")), zulu{term("zulu")};
      std::vector<api::Query> required{qb::boolean(mr, {}, alpha, zulu)};
      optional.push_back(qb::boost(mr, term("gamma"), (float)(times << 25)));
      top.rawQuery() = qb::boolean(mr, required, optional);
      req->execute(false);
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(4499, req->getMatchCount("q"));
      return collectTopRun(*req);
    };
    TopRun once = run(false), separate = run(true);
    EXPECT_EQ(std::vector<std::string>{"4097"}, once.ids);
    EXPECT_EQ(once.ids, separate.ids);
    EXPECT_EQ(once.scores, separate.scores);
  }
}

// Ranking a clause apart from its count needs a block of postings to skip for
// every hit of the page, and a segment that is counted by whole windows.
// 1 + f + f is 1.5 or the next float above it, depending on the order. The floor
// that a full page raises changes the order, but not the returned score.
TEST_F(BulkExclusionTest, pagesOfUnionAgreeOnNearTies) {
  CollectionHelper h;
  CollectionHelper::UpdateBuilder update;
  for (int32_t doc = 0; doc < 100000; doc++) {
    update.add(flatdoc("body_w", doc == 0 ? "d" : doc == 5000 ? "a b c" : doc > 5000 && doc < 80000 ? "a" : "pad"));
  }
  ASSERT_TRUE(h.submit(update.commit()).success);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments().front();
  TermQuery a("body_w", "a"), b("body_w", "b"), c("body_w", "c"), d("body_w", "d"), pad("body_w", "pad");
  constexpr float f = 0x1.000004p-2f;
  ConstantScoreQuery ca(&a, 1.0f), cb(&b, f), cc(&c, f), cd(&d, 1.5f);
  Query* clauses[] = {&ca, &cb, &cc, &cd};
  Query* excluded[] = {&pad};
  BooleanQuery query({}, clauses, excluded, {});
  using Use = Query::ExecutionUse;
  for (int32_t topK : {1, 2}) {
    MemPool pool;
    Query::Context context(pool, *reader);
    auto* weight = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
    auto build = [&](Use use) {
      auto* supplier = weight->scorerSupplier(pool, segment);
      auto plan = supplier->planBulk(use, {});
      EXPECT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
      return supplier->buildBulk(pool, plan);
    };
    auto* exact = build(Use::EXACT_CANDIDATE_SCORING);
    ASSERT_NE(nullptr, exact);
    ASSERT_TRUE(exact->supportsExactCandidateScoring());
    TopDocsCollector collector(topK);
    collectTopKWindowed(0, build(Use::SCORED_WINDOWS), nullptr, collector, nullptr, segment.maxDoc(), true, exact);
    auto hits = collector.sort();
    ASSERT_EQ((size_t) topK, hits.size());
    EXPECT_EQ(0, hits[0].doc.docId());
    EXPECT_EQ(1.5f, hits[0].score);
  }
}

TEST_F(BulkExclusionTest, loneClauseIsRankedApartWhereThatCanSkip) {
  ProhibitedCacheGuard noCache(true);
  WholeMembershipGuard noWhole(true);
  auto check = [&](std::string_view collection, int size, int limit, bool apart) {
    SCOPED_TRACE(std::format("{} docs, limit {}", size, limit));
    CollectionHelper index(collection);
    std::vector<Doc> docs;
    for (int doc = 0; doc < size; doc++) docs.push_back(flatdoc("id", std::to_string(doc), "body_w", doc == 0 ? "alpha zulu" : doc % 2 ? "alpha" : "pad"));
    index.indexAll(docs, UpdateMessage::COMMIT, 1);
    auto run = [&](bool disabled) {
      SearchOverridesGuard guard(TopDocsReq::disableProvedDensityCompositionForTests);
      TopDocsReq::disableProvedDensityCompositionForTests = disabled;
      SkipStatsGuard stats;
      auto req = localReq(index.getSearchEngine());
      auto& top = req->collection(collection).topDocs("q").countLimit().getScores().fields({"id"}).limit(limit);
      std::array alpha = {qb::match(top.mr(), "body_w", "alpha")}, zulu = {qb::match(top.mr(), "body_w", "zulu")};
      top.rawQuery() = qb::boolean(top.mr(), {}, alpha, zulu);
      req->execute(false);
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(size / 2, req->getMatchCount("q"));
      EXPECT_EQ(!disabled && apart, SkipStats::exactCountTopKCompositions > 0);
      return collectTopRun(*req);
    };
    TopRun once = run(true), separate = run(false);
    EXPECT_EQ((size_t)limit, once.ids.size());
    EXPECT_EQ(once.ids, separate.ids);
    EXPECT_EQ(once.scores, separate.scores);
  };
  check("lone_large", 8192, 32, true);
  check("lone_large_page", 8192, 33, false);
  check("lone_small", 4000, 1, false);
}

// The documents to count in lead if they are few: no clause is read in a window
// that has none of them.
TEST_F(BulkExclusionTest, countInFewDocsReadsOnlyTheirWindows) {
  constexpr int kWindow = DocsEnumMeta::L1_DOCS;
  constexpr std::array few = {5, 2 * kWindow + 7, 2 * kWindow + 900, 9 * kWindow};
  std::vector<Doc> docs;
  for (int doc = 0; doc < 12 * kWindow; doc++) {
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", std::format("{} {} {}", doc % 2 ? "alpha" : "pad",
        doc % 3 ? "beta" : "pad", doc % 5 ? "pad" : "zulu"), "pick_w", std::ranges::contains(few, doc) ? "few" : "many"));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT, 1);
  ProhibitedCacheGuard noCache(true);
  WholeMembershipGuard noWhole(true);
  using Words = std::vector<std::string_view>;
  struct Shape { Words required, optional, prohibited; int64_t count; };
  auto fills = [&](const Shape* shape) {
    SkipStatsGuard stats;
    auto req = localReq(helper.getSearchEngine());
    auto& outer = req->collection("main").topDocs("q").countLimit().limit(0);
    outer.rawQuery() = qb::match(outer.mr(), "pick_w", "few");
    auto& inner = outer.topDocs("inner").countLimit().limit(0);
    if (shape == nullptr) {
      inner.rawQuery() = qb::all();
    } else {
      auto terms = [&](const Words& words) {
        std::vector<api::Query> queries;
        for (auto word : words) queries.push_back(qb::match(inner.mr(), "body_w", word));
        return queries;
      };
      inner.rawQuery() = qb::boolean(inner.mr(), terms(shape->required), terms(shape->optional), terms(shape->prohibited));
    }
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(shape != nullptr ? shape->count : (int64_t) few.size(), req->docList("q")->ops.at("inner")->docList()->found);
    return SkipStats::countBulkFillCalls;
  };
  int64_t outerFills = fills(nullptr);
  // 5 has all three words, 8199 alpha, 9092 beta and 36864 none.
  for (const Shape& shape : {Shape{{}, {"alpha"}, {"zulu"}, 1}, Shape{{"alpha"}, {}, {"zulu"}, 1},
                             Shape{{}, {"alpha", "beta"}, {"zulu"}, 2}, Shape{{}, {"alpha", "beta"}, {}, 3},
                             Shape{{"alpha", "beta"}, {}, {"zulu"}, 0}, Shape{{"alpha", "beta"}, {}, {}, 1}}) {
    size_t clauses = shape.required.size() + shape.optional.size() + shape.prohibited.size();
    SCOPED_TRACE(clauses);
    EXPECT_LE(fills(&shape) - outerFills, (int64_t) (3 * clauses));
  }
}

// A caller can come with another filter for every window, also in the same place.
TEST_F(BulkExclusionTest, filterOfAProducerCanChange) {
  constexpr int kWindow = DocsEnumMeta::L1_DOCS;
  std::vector<Doc> docs;
  for (int doc = 0; doc < 4 * kWindow; doc++) {
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w",
        std::format("{} {}", doc % 2 ? "odd" : "even", doc % 3 ? "pad" : "third")));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT, 1);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  MemPool pool;
  Query::Context context(pool, *reader);
  TermQuery even("body_w", "even"), third("body_w", "third");
  std::array<Query*, 2> both{&even, &third};
  BooleanQuery query({}, {}, {}, both);
  auto* bulk = query.createWeight(context, 0)->scorerSupplier(pool, segment)->bulkScorer(pool);
  ASSERT_NE(nullptr, bulk);
  std::optional<ArrDocSet> filter;
  for (int window = 0; window < 4; window++) {
    int start = window * kWindow, end = start + kWindow;
    int multiple = (start + 5) / 6 * 6;
    filter.emplace(std::vector<int32_t>{multiple, multiple + 1, multiple + 6 * (window + 1), end - 1});
    int64_t expected = 2 + ((end - 1) % 6 == 0), count = 0;
    for (int32_t cursor = start; cursor < end;) {
      int32_t next = bulk->countNextWindow(count, nullptr, &*filter, cursor, end);
      ASSERT_GT(next, cursor);
      cursor = next;
    }
    EXPECT_EQ(expected, count) << window;
  }
}

// A union goes from doc to doc of its filter only where the filter is small for
// the whole segment, whatever part of it a window sees.
TEST_F(BulkExclusionTest, producerUnderALargeFilterReadsItsClauses) {
  constexpr int kDocs = 4 * DocsEnumMeta::L1_DOCS;
  std::vector<Doc> docs;
  for (int doc = 0; doc < kDocs; doc++) {
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w",
        std::format("{} {}", doc % 2 ? "odd" : "even", doc % 3 ? "pad" : "third")));
  }
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
  helper.indexAll(docs, UpdateMessage::COMMIT, 1);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  TermQuery even("body_w", "even"), odd("body_w", "odd"), third("body_w", "third"), pad("body_w", "pad");
  std::array<Query*, 2> parity{&even, &odd}, thirds{&third, &pad};
  BooleanQuery first({}, parity, {}, {}), second({}, thirds, {}, {});
  std::array<Query*, 2> both{&first, &second};
  BooleanQuery query({}, {}, {}, both);
  for (auto [every, drives] : {std::pair{32, false}, {128, true}}) for (bool array : {false, true}) {
    SCOPED_TRACE(std::format("every {} {}", every, array ? "array" : "bitset"));
    std::vector<int32_t> accepted;
    RAMBitDocSet bits(kDocs);
    for (int doc = 0; doc < kDocs; doc += every) {
      accepted.push_back(doc);
      bits.mutableBits().set(doc);
    }
    ArrDocSet list(std::move(accepted));
    DocSet* filter = array ? (DocSet*) &list : &bits;
    MemPool pool;
    Query::Context context(pool, *reader);
    auto* bulk = query.createWeight(context, 0)->scorerSupplier(pool, segment)->bulkScorer(pool);
    auto* wrapper = dynamic_cast<BooleanQuery::FilterOnlyBulkScorer*>(bulk);
    ASSERT_NE(nullptr, wrapper);
    auto* lead = dynamic_cast<BooleanQuery::MaxScoreBulkScorer*>(wrapper->leadForTests());
    ASSERT_NE(nullptr, lead);
    int64_t count = 0;
    for (int32_t cursor = 0; cursor < kDocs;) cursor = bulk->countNextWindow(count, nullptr, filter, cursor, kDocs);
    EXPECT_EQ(kDocs / every, count);
    EXPECT_EQ(drives, lead->domainDriveWindowCount() > 0);
  }
}

// The producer sizes its windows, so the caller's end can be behind the segment.
TEST_F(BulkExclusionTest, producerEndsWithTheSegment) {
  constexpr int kDocs = 130;
  std::vector<Doc> docs;
  for (int doc = 0; doc < kDocs; doc++) {
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w",
        std::format("{} {}", doc % 2 ? "odd" : "even", doc % 3 ? "pad" : "third")));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT, 1);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  MemPool pool;
  Query::Context context(pool, *reader);
  TermQuery even("body_w", "even"), third("body_w", "third");
  std::array<Query*, 2> both{&even, &third};
  BooleanQuery query({}, {}, {}, both);
  auto* bulk = query.createWeight(context, 0)->scorerSupplier(pool, reader->segments()[0])->bulkScorer(pool);
  ASSERT_NE(nullptr, bulk);
  RAMBitDocSet all(kDocs);
  for (int doc = 0; doc < kDocs; doc++) all.mutableBits().set(doc);
  int64_t count = 0;
  EXPECT_EQ(PostingsReader::END, bulk->countNextWindow(count, nullptr, &all, 0, DocsEnumMeta::L1_DOCS));
  EXPECT_EQ((kDocs + 5) / 6, count);
}

// Many alternatives of a doc each: a window reads those that have a doc in it.
TEST_F(BulkExclusionTest, countReadsAnAlternativeOnlyWhereItHasADoc) {
  constexpr int kWindows = 8, kDocs = kWindows * DocsEnumMeta::L1_DOCS, kRare = kDocs / 64;
  std::vector<Doc> docs;
  for (int doc = 0; doc < kDocs; doc++) {
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w",
        std::format("{} {}", doc % 64 == 0 ? std::format("all r{0} r{0}", doc / 64) : "all", doc % 3 ? "pad" : "zulu")));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT, 1);
  ProhibitedCacheGuard noCache(true);
  WholeMembershipGuard noWhole(true);
  for (bool excluded : {false, true}) {
    SCOPED_TRACE(excluded);
    SkipStatsGuard stats;
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").countLimit().limit(0);
    std::vector<api::Query> rare;
    for (int i = 0; i < kRare; i++) {
      std::string word = std::format("r{}", i);
      rare.push_back(excluded ? qb::phraseText(top.mr(), "body_w", word + " " + word) : qb::match(top.mr(), "body_w", word));
    }
    std::array zulu = {qb::match(top.mr(), "body_w", "zulu"), qb::match(top.mr(), "body_w", "all")};
    top.rawQuery() = excluded ? qb::boolean(top.mr(), zulu, {}, rare)
        : qb::boolean(top.mr(), {}, rare, std::span(zulu).first(1));
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    int both = (kRare + 2) / 3;
    EXPECT_EQ(excluded ? (kDocs + 2) / 3 - both : kRare - both, req->getMatchCount("q"));
    EXPECT_GT(SkipStats::conjDenseCountWindows, 0);
    // An excluded phrase shows its doc with its first window.
    EXPECT_LE(SkipStats::countBulkFillCalls, (excluded ? 2 : 1) * kRare + 2 * kWindows);
  }
}

// Many alternatives are in every window at first, then few in each, and again.
TEST_F(BulkExclusionTest, countFollowsHowManyAlternativesAWindowHas) {
  constexpr int kWindows = 8, kDocs = kWindows * DocsEnumMeta::L1_DOCS, kWords = 64;
  std::vector<Doc> docs;
  int64_t expected = 0;
  for (int doc = 0; doc < kDocs; doc++) {
    int window = doc / DocsEnumMeta::L1_DOCS, word = doc % 97;
    bool has = word < kWords && (window % 4 < 2 || word == window);
    expected += has;
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", has ? std::format("all w{}", word) : "all"));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT, 1);
  ProhibitedCacheGuard noCache(true);
  WholeMembershipGuard noWhole(true);
  for (bool excluded : {false, true}) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").countLimit().limit(0);
    std::vector<api::Query> words;
    for (int i = 0; i < kWords; i++) words.push_back(qb::match(top.mr(), "body_w", std::format("w{}", i)));
    std::array all = {qb::match(top.mr(), "body_w", "all")};
    std::array group = {all[0], qb::boolean(top.mr(), {}, words)};
    top.rawQuery() = excluded ? qb::boolean(top.mr(), all, {}, words) : qb::boolean(top.mr(), group);
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(excluded ? kDocs - expected : expected, req->getMatchCount("q"));
  }
}
