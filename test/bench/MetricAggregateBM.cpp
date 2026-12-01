// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <random>
#include <string>
#include <string_view>

#include "bench/luxir_bench.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// A stats aggregation as an Elasticsearch gateway sends it: five sibling ops
// over one field.
std::string stats(std::string_view field) {
  std::string f(field);
  return "{\"n\":\"sum(count(" + f + "))\",\"lo\":\"min(" + f + ")\",\"hi\":\"max(" + f
      + ")\",\"mean\":\"avg(" + f + ")\",\"total\":\"sum(" + f + ")\"}";
}

std::string filtered(const std::string& ops, std::string_view query = "passengers_i:[2 TO 4]") {
  return "{\"ops\":{\"q\":{\"top_docs\":{\"limit\":0,\"query\":\"" + std::string(query) + "\",\"ops\":" + ops + "}}}}";
}

// The four column metrics of a stats aggregation, without its value count.
std::string metrics(std::string_view field) {
  std::string f(field);
  return "{\"lo\":\"min(" + f + ")\",\"hi\":\"max(" + f + ")\",\"mean\":\"avg(" + f
      + ")\",\"total\":\"sum(" + f + ")\"}";
}

std::array<std::string, 15> cases(int64_t docsPerSegment) {
  std::string intMetrics = R"json({"lo":"min(passengers_i)","hi":"max(passengers_i)","mean":"avg(passengers_i)","total":"sum(passengers_i)"})json";
  // About 4% of the docs.
  std::string_view selective = "passengers_i:1 AND vendor_i:[1 TO 2]";
  // A contiguous range in every segment with partial leaves at both ends.
  auto range = "sequence_i:[" + std::to_string(docsPerSegment / 4 + 3) + " TO "
      + std::to_string(3 * docsPerSegment / 4 + 1) + "]";
  return {{
    "{\"ops\":" + stats("fare_d") + "}",
    "{\"ops\":" + stats("distance_d") + "}",
    "{\"ops\":{\"s\":\"sum(passengers_i)\",\"m\":\"max(passengers_i)\"}}",
    filtered(stats("fare_d")),
    filtered(stats("distance_d")),
    // The stats group split: its value count, and the four column metrics.
    "{\"ops\":{\"n\":\"sum(count(distance_d))\"}}",
    "{\"ops\":{\"lo\":\"min(distance_d)\",\"hi\":\"max(distance_d)\","
        "\"mean\":\"avg(distance_d)\",\"total\":\"sum(distance_d)\"}}",
    "{\"ops\":{\"lo\":\"min(fare_d)\",\"hi\":\"max(fare_d)\","
        "\"mean\":\"avg(fare_d)\",\"total\":\"sum(fare_d)\"}}",
    "{\"ops\":" + intMetrics + "}",
    filtered(intMetrics, range),
    // Sibling metrics sharing one column walk over filtered domains.
    filtered(metrics("fare_d")),
    filtered(stats("fare_d"), selective),
    filtered(metrics("fare_d"), selective),
    filtered(stats("passengers_i")),
    filtered(stats("passengers_i"), range),
  }};
}

struct MetricAggregateFixture {
  static constexpr int32_t numSegments = 8;
  std::string_view collectionName;
  CollectionHelper helper;
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(800) : 2000000;
  std::shared_ptr<IndexReader> reader;

  explicit MetricAggregateFixture(bool deletes)
      : collectionName(deletes ? "metric_aggregate_deleted_bm" : "metric_aggregate_sequence_bm"),
        helper(collectionName) {
    std::array<int32_t, numSegments> shape;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      shape[segment] = (int32_t)(numDocs * (segment + 1) / numSegments
                                - numDocs * segment / numSegments);
    }
    int64_t liveDocs = numDocs - (deletes ? (numDocs + 99) / 100 : 0);
    if (helper.indexMatchesShape(shape)) {
      reader = helper.getIndexWriter()->snapshots.readers.getReader();
      if (reader->liveDocs() == liveDocs) return;
      reader.reset();
    }
    auto& node = helper.getNode();
    node.deleteCollection(collectionName);
    helper = CollectionHelper(node, collectionName);
    auto writer = helper.getIndexWriter();
    // Eight explicit flushes cannot trigger a background merge at this factor.
    writer->setMergeFactor(1000);
    std::mt19937_64 random(41);
    std::lognormal_distribution<double> fares(2.5, 0.8);
    std::uniform_int_distribution<int64_t> passengers(1, 6);
    std::uniform_int_distribution<int64_t> vendors(1, 8);
    int64_t doc = 0;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      auto& inv = writer->obtainInverter();
      auto& id = inv.getIndexHandler("id");
      auto& fare = inv.getIndexHandler("fare_d");
      auto& distance = inv.getIndexHandler("distance_d");
      auto& passenger = inv.getIndexHandler("passengers_i");
      auto& vendor = inv.getIndexHandler("vendor_i");
      auto& sequence = inv.getIndexHandler("sequence_i");
      int64_t start = doc, end = start + shape[segment];
      for (; doc < end; doc++) {
        api::Val fareValue, distanceValue;
        fareValue.kind = fares(random);
        distanceValue.kind = std::get<double>(fareValue.kind) / 3.0;
        inv.startDoc();
        id.index(inv, std::to_string(doc));
        // One fare in sixteen is missing: fare_d is a sparse column.
        if (doc % 16 != 0) fare.index(inv, fareValue);
        distance.index(inv, distanceValue);
        passenger.index(inv, passengers(random));
        vendor.index(inv, vendors(random));
        sequence.index(inv, doc - start);
        inv.finishDoc();
      }
      writer->releaseInverter(inv, true);
      helper.commit();
    }
    if (deletes) {
      // One deletion every 100 docs leaves no fully covered 512-value leaf.
      std::vector<std::string> ids;
      for (int64_t i = 0; i < numDocs; i += 100) ids.push_back(std::to_string(i));
      auto result = helper.deleteByIds(ids, UpdateMessage::COMMIT);
      EXPECT_TRUE(result.success) << result.error_message;
    }
    reader = writer->snapshots.readers.getReader();
    EXPECT_EQ(liveDocs, reader->liveDocs());
  }
};

void BM_MetricAggregate(benchmark::State& state, size_t caseIndex, bool forceWalk = false, bool deletes = false) {
  MetricAggregateFixture fixture(deletes);
  SearchOverridesGuard guard(disableColumnSummaryAggregatesForTests);
  disableColumnSummaryAggregatesForTests = forceWalk;
  const std::string json = cases(fixture.numDocs / MetricAggregateFixture::numSegments).at(caseIndex);
  auto run = [&]() {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(fixture.collectionName);
    req->execute(false);
    return req;
  };

  ASSERT_EQ(MetricAggregateFixture::numSegments, fixture.reader->segments().size());
  {
    AggregateExecutionStats stats;
    SearchOverridesGuard countLeaves(aggregateExecutionStatsForTests);
    aggregateExecutionStatsForTests = &stats;
    auto req = run();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    state.counters["summary_leaves"] = (double)stats.summaryLeaves.load();
  }
  for (auto _ : state) {
    auto req = run();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    benchmark::DoNotOptimize(req->responses[0]->proto);
  }
  state.counters["docs"] = (double)fixture.numDocs;
  state.SetItemsProcessed((int64_t)state.iterations() * fixture.numDocs);
}

LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, root_stats, 0);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, root_stats_dense, 1);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, root_sum_int, 2);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, filtered_stats, 3);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, filtered_stats_dense, 4);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, root_count_dense, 5);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, root_metrics_dense, 6);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, root_metrics, 7);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, root_metrics_walk, 7, true);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, root_metrics_int, 8);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, root_metrics_int_walk, 8, true);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, range_metrics_int, 9);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, range_metrics_int_walk, 9, true);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, deleted_metrics_int, 8, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, deleted_metrics_int_walk, 8, true, true);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, filtered_metrics, 10);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, selective_stats, 11);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, selective_metrics, 12);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, filtered_stats_int, 13);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, range_stats_int, 14);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, deleted_stats, 0, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, deleted_metrics_dense, 6, false, true);

} // namespace
