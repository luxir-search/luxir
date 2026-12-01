// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Parallel result-stage delivery of facet bucket children must produce the
// serial result exactly, on both routes, and stay within the memory budget.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "luxir/search/SearchOverrides.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Granularity = std::atomic<size_t> FacetBucketFanoutStats::*;

class FacetBucketFanoutTest : public LuxirTest {
protected:
  static constexpr int SEGMENTS = 9;
  static constexpr int DOCS = 120;

  FacetBucketFanoutStats stats;
  SearchOverridesGuard<FacetBucketFanoutStats*, size_t, size_t, size_t, FacetBucketFanout> guard{
      facetBucketFanoutStatsForTests, forcedFacetBucketTaskWork, forcedFacetBucketParallelBytes,
      forcedRequestMemoryMaxBytes, forcedFacetBucketFanout};
  CollectionHelper helper;
  // Tracker bytes and peak the last request left: results the request cache
  // keeps charged by a first run. A later run holds no more.
  size_t retained = 0;
  size_t peak = 0;

  void SetUp() override {
    facetBucketFanoutStatsForTests = &stats;
    // The corpus is tiny: let every block with two buckets fan out.
    forcedFacetBucketTaskWork = 1;
    indexData();
  }

  // Skewed segments with deletes in some of them.
  void indexData() {
    helper.getIndexWriter()->setMergeFactor(100);
    int id = 0;
    for (int segment = 0; segment < SEGMENTS; segment++) {
      std::vector<Doc> docs;
      for (int i = 0; i < DOCS * (1 + segment % 3); i++, id++) {
        docs.push_back(flatdoc("id", std::to_string(id), "cat_s", "c" + std::to_string(id % 7 * id % 11),
            "n_i", id % 13, "t_i", id % 100, "u_s", "u" + std::to_string(id % 97),
            "x_i", id % 31, "x_d", (double)(id % 89) / 3 + 0.1, "tag_s", "t" + std::to_string(id % 23),
            "w_dt", "2020-01-0" + std::to_string(1 + id % 9)));
      }
      helper.indexAll(docs, UpdateMessage::COMMIT);
      if (segment % 4 == 1) {
        std::vector<std::string> ids;
        for (int i = id - 40; i < id; i += 3) ids.push_back(std::to_string(i));
        helper.deleteByIds(ids, UpdateMessage::COMMIT);
      }
    }
  }

  // The rendered response (or error) of a request run with the given
  // parallelism.
  std::string run(const std::string& json, int32_t maxParallel, bool expectOk = true) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute(maxParallel);
    EXPECT_EQ(expectOk, req->ok()) << req->errorMsg() << "\n" << json;
    retained = req->memoryTracker.bytes();
    peak = req->memoryTracker.peak();
    if (!req->ok()) return req->errorCode() + ": " + req->errorMsg();
    return renderSearchResponseBody(req->responses[0]->proto);
  }

  size_t fanouts() const { return stats.buckets + stats.segments; }

  // Serial, forced-parallel (repeatedly) and adaptive runs render the same
  // bytes, doubles included, and the parallel runs fanned out blocks by the
  // expected route (none when granularity is null).
  void expectSame(const std::string& json, Granularity granularity) {
    SCOPED_TRACE(json);
    stats.buckets = stats.segments = 0;
    std::string serial = run(json, 1);
    size_t serialRetained = retained;
    EXPECT_EQ(0u, fanouts());
    for (int round = 0; round < 3; round++) {
      EXPECT_EQ(serial, run(json, -1));
      EXPECT_LE(retained, serialRetained);
    }
    if (granularity) {
      EXPECT_GT((stats.*granularity).load(), 0u)
          << stats.buckets << " bucket, " << stats.segments << " segment blocks";
    } else {
      EXPECT_EQ(0u, fanouts());
    }
    EXPECT_EQ(serial, run(json, 0));
  }
};

// Double sums and averages included: each binding sees its segments in
// serial order, so they round as in a serial run. A plain double sum would
// be fused into the parent's own counting pass, whose parallel per-segment
// merge already rounds by schedule; beside a cardinality it is a result-stage
// metric.
constexpr std::string_view METRICS =
    R"j("ops":{"c":"cardinality(u_s)","s":"sum(x_i)","p":"percentile(x_d,50)","v":"sum(count(u_s))",)j"
    R"j("d":"sum(x_d) + cardinality(tag_s)","a":"avg(x_d * 1.7) - cardinality(u_s)","m":"max(x_d)"})j";

TEST_F(FacetBucketFanoutTest, termsChildrenRunByBucketRange) {
  expectSame(R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,)j"
      + std::string(METRICS) + "}}}}", &FacetBucketFanoutStats::buckets);
  expectSame(R"j({"query":"tag_s:t1*","ops":{"f":{"field_facet":{"field":"cat_s","limit":5,)j"
      + std::string(METRICS) + "}}}}", &FacetBucketFanoutStats::buckets);
}

TEST_F(FacetBucketFanoutTest, jointProducersRunByBucketRange) {
  expectSame(R"j({"ops":{"f":{"field_facet":{"field":"n_i","limit":-1,)j"
      + std::string(METRICS) + "}}}}", &FacetBucketFanoutStats::buckets);
  expectSame(R"j({"ops":{"f":{"range_facet":{"field":"t_i","start":0,"end":100,"gap":10,)j"
      + std::string(METRICS) + "}}}}", &FacetBucketFanoutStats::buckets);
  // A tiny builder budget splits each range's column pass into chunks.
  SearchOverridesGuard budget(forcedRangeFacetBucketDomainByteBudget);
  forcedRangeFacetBucketDomainByteBudget = 1;
  expectSame(R"j({"ops":{"f":{"range_facet":{"field":"t_i","start":0,"end":100,"gap":7,)j"
      + std::string(METRICS) + "}}}}", &FacetBucketFanoutStats::buckets);
}

// Term bucket queries run by bucket range. Multiterm bucket queries share
// per-segment expansions, which metric children cannot be fed across: the
// block stays serial.
TEST_F(FacetBucketFanoutTest, queryBuckets) {
  expectSame(R"j({"ops":{"q":{"query_facet":{"buckets":{"a":"n_i:3","b":"tag_s:t1",)j"
      R"j("c":"cat_s:c0 OR tag_s:t2","d":"*:*"},)j" + std::string(METRICS) + "}}}}",
      &FacetBucketFanoutStats::buckets);
  expectSame(R"j({"ops":{"q":{"query_facet":{"buckets":{"a":"n_i:3","b":"tag_s:t1*",)j"
      R"j("c":"cat_s:c0 OR tag_s:t2*","d":"*:*"},)j" + std::string(METRICS) + "}}}}", nullptr);
  // Identical bucket queries may share one filter-cache use, which then
  // keeps the block serial.
  std::string same = R"j({"ops":{"q":{"query_facet":{"buckets":{"a":"tag_s:t1","b":"tag_s:t1","c":"n_i:3"},)j"
      + std::string(METRICS) + "}}}}";
  EXPECT_EQ(run(same, 1), run(same, -1));
}

// Leaf facet children, including query facets with multiterm weights, may
// share per-segment query state across buckets: one task feeds a segment.
// Beside a metric, whose double sums need serial segment order, the block
// stays serial.
TEST_F(FacetBucketFanoutTest, leafFacetChildrenRunBySegment) {
  expectSame(R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":{)j"
      R"j("n":{"field_facet":{"field":"n_i","limit":3}},"t":{"field_facet":{"field":"tag_s","limit":2}}}}}}})j",
      &FacetBucketFanoutStats::segments);
  expectSame(R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":{)j"
      R"j("q":{"query_facet":{"buckets":{"a":"tag_s:t1*","b":"tag_s:t2*","c":"u_s:u1*"}}}}}}}})j",
      &FacetBucketFanoutStats::segments);
  expectSame(R"j({"ops":{"f":{"range_facet":{"field":"t_i","start":0,"end":100,"gap":25,)j"
      R"j("ops":{"s":{"field_facet":{"field":"tag_s","limit":2}}}}}}})j",
      &FacetBucketFanoutStats::segments);
  expectSame(R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":{)j"
      R"j("n":{"field_facet":{"field":"n_i","limit":3}},"c":"cardinality(u_s)"}}}}})j", nullptr);
}

// A child with result children of its own keeps the outer block serial; the
// nested executor still fans out.
TEST_F(FacetBucketFanoutTest, nestedResultChildren) {
  expectSame(R"j({"ops":{"f":{"field_facet":{"field":"n_i","limit":4,"ops":{)j"
      R"j("g":{"field_facet":{"field":"cat_s","limit":3,"ops":{"c":"cardinality(u_s)","d":"sum(x_d) + cardinality(tag_s)"}}}}}}}})j",
      &FacetBucketFanoutStats::buckets);
}

// Blocks below the per-task work threshold keep the serial loop.
TEST_F(FacetBucketFanoutTest, smallBlocksStaySerial) {
  forcedFacetBucketTaskWork = 0;
  expectSame(R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,)j"
      + std::string(METRICS) + "}}}}", nullptr);
}

TEST_F(FacetBucketFanoutTest, killSwitchKeepsSerialLoop) {
  forcedFacetBucketFanout = FacetBucketFanout::SERIAL;
  expectSame(R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,)j"
      + std::string(METRICS) + "}}}}", nullptr);
}

// A budget without room for two in-flight domains keeps a block serial. The
// tasks' domains are charged to the request while they run and released at
// the join.
TEST_F(FacetBucketFanoutTest, memoryBudgetFallsBackToSerial) {
  std::string json = R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,)j"
      + std::string(METRICS) + "}}}}";
  std::string serial = run(json, 1);
  size_t serialRetained = retained;
  EXPECT_EQ(serial, run(json, -1));
  EXPECT_EQ(serialRetained, retained);
  EXPECT_GT(stats.buckets.load(), 0u);
  EXPECT_GT(stats.reservedBytes.load(), 0u);
  EXPECT_EQ(0u, stats.overBudget.load());

  forcedFacetBucketParallelBytes = 1;
  stats.buckets = 0;
  EXPECT_EQ(serial, run(json, -1));
  EXPECT_EQ(0u, fanouts());
  EXPECT_GT(stats.overBudget.load(), 0u);
}

// Under a tightening request ceiling, parallel runs succeed wherever serial
// ones do, with the same response: blocks shrink and stop fanning out
// before the request fails.
TEST_F(FacetBucketFanoutTest, requestCeilingKeepsSerialOutcome) {
  std::string json = R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,)j"
      + std::string(METRICS) + "}}}}";
  run(json, 1);
  size_t fannedOut = 0, servedSerially = 0;
  for (size_t ceiling = peak * 64; ; ceiling = ceiling * 7 / 8) {
    SCOPED_TRACE(ceiling);
    forcedRequestMemoryMaxBytes = ceiling;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute(1);
    if (!req->ok()) break;
    std::string serial = renderSearchResponseBody(req->responses[0]->proto);
    stats.buckets = 0;
    EXPECT_EQ(serial, run(json, -1));
    (stats.buckets ? fannedOut : servedSerially)++;
  }
  EXPECT_GT(fannedOut, 0u);
  EXPECT_GT(servedSerially, 0u);
}

// The request breaker trips inside parallel blocks as in serial ones, and
// every charge returns. One block holds every bucket, so the domain budget
// is checked against the children's initial estimate and the state they then
// grow trips the breaker inside the tasks.
TEST_F(FacetBucketFanoutTest, breakerTripsInParallelBlocks) {
  SearchOverridesGuard blocks(forcedFacetBucketBlockBuckets);
  forcedFacetBucketBlockBuckets = 64;
  std::string json = R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,)j"
      R"j("ops":{"c":"cardinality(u_s,2000)","p":"percentile(x_d,50)"}}}}})j";
  run(json, 1);
  size_t ceiling = peak;
  std::string parallel;
  while (parallel.find("request memory breaker") == std::string::npos && ceiling > 1024) {
    ceiling -= 256;
    forcedRequestMemoryMaxBytes = ceiling;
    stats.buckets = 0;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute(-1);
    if (!req->ok()) parallel = req->errorMsg();
    retained = req->memoryTracker.bytes();
  }
  EXPECT_NE(std::string::npos, parallel.find("request memory breaker")) << parallel;
  EXPECT_GT(stats.buckets.load(), 0u) << ceiling;
  EXPECT_EQ(0u, retained);
  EXPECT_FALSE(run(json, 1, false).empty());
}

// A child that fails inside a task fails the request as serial execution
// does: the group cancels the other tasks, the join rethrows, and every
// charge returns. The largest bucket succeeds, so the adaptive probe block
// passes and later blocks fail in their tasks.
TEST_F(FacetBucketFanoutTest, failingChildFailsRequest) {
  // A non-finite date_iso result throws as its binding completes.
  std::string json = R"j({"flags":["date_iso"],"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,)j"
      R"j("ops":{"c":"cardinality(u_s)",)j"
      R"j("bad":"if(sum(count(u_s)) > 400, percentile(w_dt,50), percentile(w_dt,50)+1e308+1e308)"}}}}})j";
  std::string serial = run(json, 1, false);
  EXPECT_EQ(serial, run(json, -1, false));
  EXPECT_EQ(0u, retained);
  EXPECT_GT(stats.buckets.load(), 0u) << serial;
  EXPECT_EQ(serial, run(json, 0, false));
}

}  // namespace
