// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <random>
#include <string>
#include <string_view>

#include "bench/luxir_bench.h"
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

std::string filtered(const std::string& ops) {
  return "{\"ops\":{\"q\":{\"top_docs\":{\"limit\":0,\"query\":\"passengers_i:[2 TO 4]\",\"ops\":"
      + ops + "}}}}";
}

std::array<std::string, 9> cases() {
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
    "{\"ops\":{\"lo\":\"min(passengers_i)\",\"hi\":\"max(passengers_i)\","
        "\"mean\":\"avg(passengers_i)\",\"total\":\"sum(passengers_i)\"}}",
  }};
}

struct MetricAggregateFixture {
  static constexpr std::string_view collectionName = "metric_aggregate_bm";
  static constexpr int32_t numSegments = 8;
  CollectionHelper helper{collectionName};
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(800) : 2000000;
  std::shared_ptr<IndexReader> reader;

  MetricAggregateFixture() {
    std::array<int32_t, numSegments> shape;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      shape[segment] = (int32_t)(numDocs * (segment + 1) / numSegments
                                - numDocs * segment / numSegments);
    }
    if (helper.indexMatchesShape(shape)) {
      reader = helper.getIndexWriter()->snapshots.readers.getReader();
      return;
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
      int64_t end = doc + shape[segment];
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
        inv.finishDoc();
      }
      writer->releaseInverter(inv, true);
      helper.commit();
    }
    reader = writer->snapshots.readers.getReader();
  }
};

void BM_MetricAggregate(benchmark::State& state, size_t caseIndex) {
  MetricAggregateFixture fixture;
  const std::string json = cases().at(caseIndex);
  auto run = [&]() {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(MetricAggregateFixture::collectionName);
    req->execute(false);
    return req;
  };

  ASSERT_EQ(MetricAggregateFixture::numSegments, fixture.reader->segments().size());
  {
    auto req = run();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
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
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, root_metrics_int, 8);

} // namespace
