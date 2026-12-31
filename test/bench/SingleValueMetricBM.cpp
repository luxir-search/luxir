// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// Metrics over multi-valued numeric columns where every document holds one
// value (price_ds, qty_is), next to single-valued copies (price_d, qty_i).
// Reducers over such a column read it like a single-valued one. Each metric
// runs at the request root and under a 20-bucket terms facet; value programs
// also sort and rescore.
struct SingleValueFixture {
  static constexpr std::string_view collectionName = "single_value_metric_bm";
  static constexpr int32_t numSegments = 8;
  CollectionHelper helper{collectionName};
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(800) : 2000000;

  SingleValueFixture() {
    std::array<int32_t, numSegments> shape;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      shape[segment] = (int32_t)(numDocs * (segment + 1) / numSegments - numDocs * segment / numSegments);
    }
    if (helper.indexMatchesShape(shape)) return;
    auto& node = helper.getNode();
    node.deleteCollection(collectionName);
    helper = CollectionHelper(node, collectionName);
    helper.getIndexWriter()->setMergeFactor(1000);
    int64_t doc = 0;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      std::vector<Doc> docs;
      docs.reserve((size_t)shape[segment]);
      for (int64_t end = doc + shape[segment]; doc < end; doc++) {
        double price = (double)((doc * 7919) % 100000) / 100.0;
        int64_t qty = (doc * 31) % 1000;
        docs.push_back(flatdoc("id", std::to_string(doc), "cat_s", "c" + std::to_string(doc % 20),
                               "price_d", price, "price_ds", std::vector<double>{price},
                               "qty_i", qty, "qty_is", vec_i(qty)));
      }
      EXPECT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }
};

void BM_SingleValueMetric(benchmark::State& state, std::string_view metric, bool terms) {
  // Each case reopens the corpus, which indexMatchesShape keeps.
  SingleValueFixture fixture;
  std::string json = terms
      ? R"({"limit":0,"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":{"m":")"
          + std::string(metric) + R"("}}}}})"
      : R"({"limit":0,"ops":{"m":")" + std::string(metric) + R"("}})";
  auto run = [&]() {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(SingleValueFixture::collectionName);
    req->execute(false);
    return req;
  };
  {
    auto req = run();
    if (!req->ok()) {
      state.SkipWithError(req->errorMsg());
      return;
    }
  }
  for (auto _ : state) {
    auto req = run();
    benchmark::DoNotOptimize(req->responses[0]->proto);
  }
  state.counters["docs"] = (double)fixture.numDocs;
}

// A histogram with a stats sub-aggregation, as a gateway sends it: a
// bounds:data range facet of fifty buckets whose children are reducers over
// the metric field. Over the multi-valued fields the reducers join the count
// pass in every segment, as the plain metrics over the single-valued ones do.
void BM_SingleValueHistogram(benchmark::State& state, bool multi) {
  SingleValueFixture fixture;
  std::string json = multi
      ? R"j({"limit":0,"ops":{"h":{"range_facet":{"field":"qty_is","bounds":"data","gap":20,"ops":{)j"
        R"j("lo":"min(min(qty_is))","hi":"max(max(qty_is))","total":"sum(sum(qty_is))",)j"
        R"j("n":"sum(count(qty_is))","mean":"sum(sum(qty_is)) / sum(count(qty_is))"}}}}})j"
      : R"j({"limit":0,"ops":{"h":{"range_facet":{"field":"qty_i","bounds":"data","gap":20,"ops":{)j"
        R"j("lo":"min(qty_i)","hi":"max(qty_i)","total":"sum(qty_i)",)j"
        R"j("n":"sum(count(qty_i))","mean":"avg(qty_i)"}}}}})j";
  auto run = [&]() {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(SingleValueFixture::collectionName);
    req->execute(false);
    return req;
  };
  {
    auto req = run();
    if (!req->ok()) {
      state.SkipWithError(req->errorMsg());
      return;
    }
  }
  for (auto _ : state) {
    auto req = run();
    benchmark::DoNotOptimize(req->responses[0]->proto);
  }
  state.counters["docs"] = (double)fixture.numDocs;
}

void BM_SingleValueProgram(benchmark::State& state, std::string_view expression, bool rescore) {
  SingleValueFixture fixture;
  auto run = [&]() {
    auto req = localReq(fixture.helper.getSearchEngine());
    auto& top = req->collection(SingleValueFixture::collectionName).topDocs("q").limit(10).countLimit(0);
    if (rescore) {
      top.exprQuery("rescore(*:*, expr=" + std::string(expression) + ")");
    } else {
      top.allQuery();
      qb::sort(top, expression, qb::DESC);
    }
    req->execute(false);
    return req;
  };
  {
    auto req = run();
    if (!req->ok()) {
      state.SkipWithError(req->errorMsg());
      return;
    }
  }
  for (auto _ : state) {
    auto req = run();
    benchmark::DoNotOptimize(req->docList());
  }
  state.counters["docs"] = (double)fixture.numDocs;
}

} // namespace

LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, root_avg_multi, "sum(sum(price_ds)) / sum(count(price_ds))", false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, root_avg_single, "avg(price_d)", false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, root_max_multi, "max(max(price_ds))", false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, root_max_single, "max(price_d)", false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, root_min_int_multi, "min(min(qty_is))", false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, root_min_int_single, "min(qty_i)", false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, root_sum_int_multi, "sum(sum(qty_is))", false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, root_sum_int_single, "sum(qty_i)", false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, terms_avg_multi, "sum(sum(price_ds)) / sum(count(price_ds))", true);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, terms_avg_single, "avg(price_d)", true);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, terms_max_multi, "max(max(price_ds))", true);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, terms_max_single, "max(price_d)", true);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, terms_sum_int_multi, "sum(sum(qty_is))", true);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueMetric, terms_sum_int_single, "sum(qty_i)", true);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueHistogram, stats_multi, true);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueHistogram, stats_single, false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueProgram, sort_max_multi, "max(price_ds) * 2", false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueProgram, sort_max_single, "price_d * 2", false);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueProgram, rescore_max_multi, "max(price_ds) * 2", true);
LUXIR_BENCHMARK_CAPTURE(BM_SingleValueProgram, rescore_max_single, "price_d * 2", true);
