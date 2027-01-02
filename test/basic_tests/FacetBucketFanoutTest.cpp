// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Parallel result-stage delivery of facet bucket children must produce the
// serial result exactly, on both routes, and stay within the memory budget.

#include <gtest/gtest.h>

#include <chrono>
#include <string>
#include <vector>

#include <oneapi/tbb/global_control.h>

#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ops/FacetExecution.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/util/Signal.h"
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

TEST_F(FacetBucketFanoutTest, jointProducersRunBySegmentOrBucketRange) {
  for (auto route : {&FacetBucketFanoutStats::segments, &FacetBucketFanoutStats::buckets}) {
    if (route == &FacetBucketFanoutStats::buckets) forcedFacetBucketFanout = FacetBucketFanout::BUCKETS;
    expectSame(R"j({"ops":{"f":{"field_facet":{"field":"n_i","limit":-1,)j"
        + std::string(METRICS) + "}}}}", route);
    expectSame(R"j({"ops":{"f":{"range_facet":{"field":"t_i","start":0,"end":100,"gap":10,)j"
        + std::string(METRICS) + "}}}}", route);
    // A tiny builder budget splits each range's column pass into chunks.
    SearchOverridesGuard budget(forcedRangeFacetBucketDomainByteBudget);
    forcedRangeFacetBucketDomainByteBudget = 1;
    expectSame(R"j({"ops":{"f":{"range_facet":{"field":"t_i","start":0,"end":100,"gap":7,)j"
        + std::string(METRICS) + "}}}}", route);
  }
}

// A joint producer's parallel block builds each segment's domains in the
// column passes the serial loop makes, however its reservation cuts the
// waves: every wave at once, two overlapping waves, one wave at a time.
// Without room for the serial loop's chunk the block stays serial.
TEST_F(FacetBucketFanoutTest, jointProducersRepeatNoColumnPasses) {
  std::string json = R"j({"ops":{"f":{"range_facet":{"field":"t_i","start":0,"end":100,"gap":10,)j"
      R"j("ops":{"s":"sum(x_d * 1.7)","a":"avg(x_d + x_i)","v":"sum(count(u_s))"}}}}})j";
  std::string serial = run(json, 1);
  size_t serialPasses = stats.columnPasses;
  EXPECT_EQ((size_t)SEGMENTS, serialPasses);
  // By segment first, and with room for only two segments at once.
  for (size_t bytes : {(size_t)0, 2 * 10 * facetBucketDomainBytes(DOCS * 3)}) {
    forcedFacetBucketParallelBytes = bytes;
    stats.segments = stats.columnPasses = 0;
    EXPECT_EQ(serial, run(json, -1));
    EXPECT_GT(stats.segments.load(), 0u);
    EXPECT_EQ(serialPasses, stats.columnPasses.load());
  }
  forcedFacetBucketFanout = FacetBucketFanout::BUCKETS;
  size_t block = 10 * facetBucketDomainBytes(DOCS * 3);
  for (size_t bytes : {(size_t)0, block * 4, block * 2, block}) {
    SCOPED_TRACE(bytes);
    forcedFacetBucketParallelBytes = bytes;
    stats.buckets = stats.columnPasses = 0;
    EXPECT_EQ(serial, run(json, -1));
    EXPECT_GT(stats.buckets.load(), 0u);
    EXPECT_EQ(serialPasses, stats.columnPasses.load());
    EXPECT_EQ(serial, run(json, 0));
  }
  EXPECT_EQ(0u, stats.overBudget.load());
  forcedFacetBucketParallelBytes = block - 1;
  stats.buckets = 0;
  EXPECT_EQ(serial, run(json, -1));
  EXPECT_EQ(0u, stats.buckets.load());
  EXPECT_GT(stats.overBudget.load(), 0u);
}

// Buckets of few documents are built as doc arrays, not bitsets: a pass of
// bucket ranges holds as many as their counts allow. A segment with more
// buckets than the domain budget holds as bitsets takes one column pass.
TEST_F(FacetBucketFanoutTest, sparseBucketsShareOneColumnPass) {
  constexpr int SPARSE = 40000;
  static_assert(SPARSE * (SPARSE / 8) > FACET_BUCKET_PARALLEL_DOMAIN_BYTES / 2);
  std::vector<Doc> docs;
  for (int i = 0; i < SPARSE; i++) {
    docs.push_back(flatdoc("id", "k" + std::to_string(i), "k_i", i, "u_s", "u" + std::to_string(i % 97)));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);
  SearchOverridesGuard blocks(forcedFacetBucketBlockBuckets);
  forcedFacetBucketBlockBuckets = SPARSE;
  forcedFacetBucketFanout = FacetBucketFanout::BUCKETS;
  std::string json = R"j({"ops":{"f":{"field_facet":{"field":"k_i","limit":-1,)j"
      R"j("ops":{"c":"cardinality(u_s)"}}}}})j";
  std::string serial = run(json, 1);
  stats.buckets = stats.columnPasses = 0;
  EXPECT_EQ(serial, run(json, -1));
  EXPECT_EQ(1u, stats.buckets.load());
  // The other segments have no k_i and are each passed once.
  EXPECT_EQ((size_t)SEGMENTS + 1, stats.columnPasses.load());
}

// A count of distinct groups does not bound a bucket's documents: domains are
// reserved as they are for document counts, on every route.
TEST_F(FacetBucketFanoutTest, distinctCountsReserveDocumentDomains) {
  // Metrics fused into the counting pass would feed no bucket domains.
  SearchOverridesGuard inlineMode(forcedFacetSubOpInline);
  forcedFacetSubOpInline = FacetSubOpInlineMode::SORT_KEY_ONLY;
  // Every bucket holds one value of n_i: one group.
  std::string distinct = R"j("count_distinct":"n_i",)j";
  std::string children = R"j("ops":{"s":"sum(x_d * 1.7)","a":"avg(x_d + x_i)","v":"sum(count(u_s))"}}}}})j";
  std::string range = R"j({"ops":{"f":{"range_facet":{"field":"n_i","start":0,"end":13,"gap":1,)j";
  std::string field = R"j({"ops":{"f":{"field_facet":{"field":"n_i","limit":-1,)j";
  std::string query = R"j({"ops":{"f":{"query_facet":{"buckets":{"a":"n_i:3","b":"n_i:4","c":"n_i:5"},)j";
  auto reserved = [&](const std::string& json) {
    SCOPED_TRACE(json);
    stats.reservedBytes = stats.buckets = stats.segments = 0;
    run(json, -1);
    EXPECT_EQ(1u, fanouts());
    return stats.reservedBytes.load();
  };
  for (auto route : {FacetBucketFanout::AUTO, FacetBucketFanout::BUCKETS}) {
    forcedFacetBucketFanout = route;
    size_t documents = reserved(range + children);
    EXPECT_EQ(route == FacetBucketFanout::AUTO ? 1u : 0u, stats.segments.load());
    EXPECT_EQ(documents, reserved(range + distinct + children));
    EXPECT_EQ(documents, reserved(field + distinct + children));
    // An independent producer: a bitset per concurrent task.
    EXPECT_EQ(0u, reserved(query + distinct + children) % facetBucketDomainBytes(DOCS * 3));
  }
}

// A growing child starts with a probe block of one bucket, which has no bucket
// ranges: its segments fan out, and double sums still round as in a serial run.
TEST_F(FacetBucketFanoutTest, probeBucketRunsBySegment) {
  for (std::string metric : {"cardinality(u_s)", "cardinality(x_i,20)", "percentile(x_d,50)",
                             "sum(x_d) + cardinality(tag_s)"}) {
    expectSame(R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":{"c":")j"
        + metric + R"j("}}}}})j", &FacetBucketFanoutStats::segments);
    EXPECT_GT(stats.buckets.load(), 0u);
  }
}

// Term bucket queries run by bucket range. Multiterm bucket queries share
// per-segment expansions, which bucket ranges cannot be fed across: they run
// by segment.
TEST_F(FacetBucketFanoutTest, queryBuckets) {
  expectSame(R"j({"ops":{"q":{"query_facet":{"buckets":{"a":"n_i:3","b":"tag_s:t1",)j"
      R"j("c":"cat_s:c0 OR tag_s:t2","d":"*:*"},)j" + std::string(METRICS) + "}}}}",
      &FacetBucketFanoutStats::buckets);
  expectSame(R"j({"ops":{"q":{"query_facet":{"buckets":{"a":"n_i:3","b":"tag_s:t1*",)j"
      R"j("c":"cat_s:c0 OR tag_s:t2*","d":"*:*"},)j" + std::string(METRICS) + "}}}}",
      &FacetBucketFanoutStats::segments);
  // Identical bucket queries may share one filter-cache use, which then
  // keeps the block serial.
  std::string same = R"j({"ops":{"q":{"query_facet":{"buckets":{"a":"tag_s:t1","b":"tag_s:t1","c":"n_i:3"},)j"
      + std::string(METRICS) + "}}}}";
  EXPECT_EQ(run(same, 1), run(same, -1));
}

// Leaf facet children, including query facets with multiterm weights, may
// share per-segment query state across buckets: one task feeds a segment.
// Metrics beside them, double sums included, take the same route.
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
      R"j("n":{"field_facet":{"field":"n_i","limit":3}},"c":"cardinality(u_s)"}}}}})j",
      &FacetBucketFanoutStats::segments);
  expectSame(R"j({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":{)j"
      R"j("n":{"field_facet":{"field":"n_i","limit":3}},"d":"sum(x_d) + cardinality(tag_s)"}}}}})j",
      &FacetBucketFanoutStats::segments);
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
  stats.buckets = stats.segments = 0;
  EXPECT_EQ(serial, run(json, -1));
  EXPECT_EQ(0u, fanouts());
  EXPECT_GT(stats.overBudget.load(), 0u);
}

// Under a tightening request ceiling, parallel runs succeed wherever serial
// ones do, with the same response: blocks shrink and stop fanning out
// before the request fails.
TEST_F(FacetBucketFanoutTest, requestCeilingKeepsSerialOutcome) {
  // Keep all metrics in the result stage. Inline metrics can trip the
  // breaker first if several segments count concurrently, before the
  // bucket executor gets a chance to fall back to serial delivery.
  SearchOverridesGuard inlineMode(forcedFacetSubOpInline);
  forcedFacetSubOpInline = FacetSubOpInlineMode::SORT_KEY_ONLY;
  std::string metrics(METRICS);
  for (const auto& facet : std::vector<std::string>{
           R"j("field_facet":{"field":"cat_s","limit":-1,)j" + metrics,
           R"j("range_facet":{"field":"t_i","start":0,"end":100,"gap":10,)j" + metrics,
           R"j("field_facet":{"field":"cat_s","limit":-1,"ops":{"c":"cardinality(u_s)",)j"
               R"j("n":{"field_facet":{"field":"n_i","limit":3}}})j"}) {
    std::string json = R"j({"ops":{"f":{)j" + facet + "}}}}";
    SCOPED_TRACE(json);
    forcedRequestMemoryMaxBytes = 0;
    run(json, 1);
    size_t fannedOut = 0, servedSerially = 0;
    for (size_t ceiling = peak * 4096; ; ceiling = ceiling * 7 / 8) {
      SCOPED_TRACE(ceiling);
      forcedRequestMemoryMaxBytes = ceiling;
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(json, req->rawRequest(), req->mr);
      req->collection("main");
      req->execute(1);
      if (!req->ok()) {
        EXPECT_EQ("request_memory_exceeded", req->errorCode()) << req->errorMsg();
        break;
      }
      std::string serial = renderSearchResponseBody(req->responses[0]->proto);
      stats.buckets = stats.segments = 0;
      EXPECT_EQ(serial, run(json, -1));
      (fanouts() ? fannedOut : servedSerially)++;
    }
    EXPECT_GT(fannedOut, 0u);
    EXPECT_GT(servedSerially, 0u);
  }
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

// The same through a joint producer's segment tasks, and its waves of bucket
// ranges: the first bucket succeeds in the probe block, and the others fail as
// their bindings complete. The groups cancel the remaining feeds, the joins
// rethrow, and the reserved bytes return.
TEST_F(FacetBucketFanoutTest, failingChildFailsJointBlock) {
  std::string json = R"j({"flags":["date_iso"],"ops":{"f":{"range_facet":{"field":"t_i","start":0,"end":100,"gap":10,)j"
      R"j("ops":{"s":"sum(x_d * 1.7)",)j"
      R"j("bad":"if(min(t_i) < 10, percentile(w_dt,50), percentile(w_dt,50)+1e308+1e308)"}}}}})j";
  std::string serial = run(json, 1, false);
  EXPECT_EQ(0u, retained);
  stats.segments = 0;
  EXPECT_EQ(serial, run(json, -1, false));
  EXPECT_EQ(0u, retained);
  EXPECT_GT(stats.segments.load(), 0u) << serial;
  EXPECT_EQ(serial, run(json, 0, false));
  // One wave at a time, then overlapping waves.
  forcedFacetBucketFanout = FacetBucketFanout::BUCKETS;
  for (size_t bytes : {10 * facetBucketDomainBytes(DOCS * 3), (size_t)0}) {
    SCOPED_TRACE(bytes);
    forcedFacetBucketParallelBytes = bytes;
    stats.buckets = 0;
    EXPECT_EQ(serial, run(json, -1, false));
    EXPECT_EQ(0u, retained);
    EXPECT_GT(stats.buckets.load(), 0u) << serial;
  }
  EXPECT_EQ(serial, run(json, 0, false));
}

// Another op fails while a wave builds its bucket domains. The builds that had
// not started never run, and nothing may read the domains they left out.
TEST_F(FacetBucketFanoutTest, failingSiblingStopsJointBlock) {
  // Two threads, and only large segments have the fields: builds are still
  // queued when "bad" fails.
  oneapi::tbb::global_control width(oneapi::tbb::global_control::max_allowed_parallelism, 2);
  for (int segment = 0; segment < 6; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 20000; i++) {
      docs.push_back(flatdoc("id", std::to_string(segment) + "_" + std::to_string(i), "big_i", i % 13,
          "big_d", (double)i / 3));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  forcedFacetBucketFanout = FacetBucketFanout::BUCKETS;
  Signal::listen("searchRootChildStart", [&](void* calc, void*, void*) -> void* {
    if (static_cast<SearchOp::Calculator*>(calc)->getOp().name != "bad") return nullptr;
    // Made ahead: taking its stack trace is slow, and the builds are short.
    RequestError error("sibling failed");
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (stats.columnPasses == 0 && std::chrono::steady_clock::now() < until) {}
    throw error;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("searchRootChildStart"); });
  for (int round = 0; round < 3; round++) {
    stats.columnPasses = stats.buckets = 0;
    auto error = run(R"j({"ops":{"f":{"range_facet":{"field":"big_i","start":0,"end":13,"gap":1,)j"
        R"j("ops":{"a":"avg(big_d * 1.7)"}}},"bad":{"top_docs":{"query":{"all":true}}}}})j", -1, false);
    EXPECT_NE(std::string::npos, error.find("sibling failed")) << error;
    EXPECT_GT(stats.buckets.load(), 0u);
  }
}

}  // namespace
