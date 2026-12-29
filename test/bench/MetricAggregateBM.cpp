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
#include "test/SchemaBuilder.h"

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

std::array<std::string, 17> cases(int64_t docsPerSegment) {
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
    // One value per doc, declared multi-valued: a sum, and an average as a sum
    // over a count.
    R"json({"ops":{"total":"sum(sum(passengers_is))"}})json",
    R"json({"ops":{"mean":"sum(sum(passengers_is)) / sum(count(passengers_is))"}})json",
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
      auto& passengerMulti = inv.getIndexHandler("passengers_is");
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
        int64_t passengerCount = passengers(random);
        passenger.index(inv, passengerCount);
        passengerMulti.index(inv, passengerCount);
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
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, multi_sum_int, 15);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, multi_avg_int, 16);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, deleted_stats, 0, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_MetricAggregate, deleted_metrics_dense, 6, false, true);

// Metrics under field and range facets. ts_dt is time-ordered in doc order
// (one value per 1.8 s, so hourly buckets cover 1000 hours) and tsr_dt holds
// the same span shuffled; neither has points, so every request walks the
// column. fare_d and passengers_i are on every doc.
struct FacetMetricFixture {
  static constexpr std::string_view collectionName = "facet_metric_bm";
  static constexpr int32_t numSegments = 8;
  static constexpr int64_t start = 1704067200000LL;  // 2024-01-01 UTC
  static constexpr int64_t step = 1800;
  CollectionHelper helper{collectionName};
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(800) : 2000000;
  std::shared_ptr<IndexReader> reader;

  FacetMetricFixture() {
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
    SchemaBuilder schema;
    for (auto name : {"ts_dt", "tsr_dt"}) {
      auto& field = schema.field(name);
      field.type = api::FieldDef::FieldClass::DATE;
      field.index = api::FieldDef::IndexMode::NONE;
    }
    schema.set(helper.collection());
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(1000);
    std::mt19937_64 random(47);
    std::lognormal_distribution<double> fares(2.5, 0.8);
    std::uniform_int_distribution<int64_t> passengers(1, 6);
    std::uniform_int_distribution<int64_t> vendors(1, 8);
    std::uniform_int_distribution<int64_t> zones(0, 999);
    // Few values over a wide range, most documents under one of them. Its own
    // generator, so that the other fields keep their values.
    std::mt19937_64 statusRandom(53);
    static constexpr std::array<int64_t, 8> statuses{200, 304, 404, 206, 302, 400, 500, 505};
    std::discrete_distribution<int> statusRank({880, 90, 20, 4, 3, 1, 1, 1});
    std::uniform_int_distribution<int64_t> shuffled(0, numDocs * step - 1);
    int64_t doc = 0;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      auto& inv = writer->obtainInverter();
      auto& id = inv.getIndexHandler("id");
      auto& ts = inv.getIndexHandler("ts_dt");
      auto& tsr = inv.getIndexHandler("tsr_dt");
      auto& vendorS = inv.getIndexHandler("vendor_s");
      auto& vendorI = inv.getIndexHandler("vendor_i");
      auto& zone = inv.getIndexHandler("zone_i");
      auto& status = inv.getIndexHandler("status_i");
      auto& fare = inv.getIndexHandler("fare_d");
      auto& passenger = inv.getIndexHandler("passengers_i");
      int64_t end = doc + shape[segment];
      for (; doc < end; doc++) {
        int64_t vendor = vendors(random);
        api::Val fareValue;
        fareValue.kind = fares(random);
        inv.startDoc();
        id.index(inv, std::to_string(doc));
        ts.index(inv, start + doc * step);
        tsr.index(inv, start + shuffled(random));
        vendorS.index(inv, "v" + std::to_string(vendor));
        vendorI.index(inv, vendor);
        zone.index(inv, zones(random));
        status.index(inv, statuses[(size_t)statusRank(statusRandom)]);
        fare.index(inv, fareValue);
        passenger.index(inv, passengers(random));
        inv.finishDoc();
      }
      writer->releaseInverter(inv, true);
      helper.commit();
    }
    reader = writer->snapshots.readers.getReader();
  }
};

std::string fieldFacet(std::string_view field, int64_t limit, const std::string& ops,
                       std::string_view extra = "") {
  return "{\"field_facet\":{\"field\":\"" + std::string(field) + "\",\"limit\":"
      + std::to_string(limit) + std::string(extra) + ",\"ops\":" + ops + "}}";
}

std::string hourly(std::string_view field, const std::string& ops) {
  int64_t end = FacetMetricFixture::start + 1000 * 3600000LL;
  return "{\"range_facet\":{\"field\":\"" + std::string(field) + "\",\"start\":"
      + std::to_string(FacetMetricFixture::start) + ",\"end\":" + std::to_string(end)
      + ",\"gap\":3600000" + (ops.empty() ? "" : ",\"ops\":" + ops) + "}}";
}

std::string facetRoot(const std::string& facet) { return "{\"ops\":{\"f\":" + facet + "}}"; }

std::array<std::string, 21> facetMetricCases() {
  std::string none;
  return {{
    facetRoot(fieldFacet("vendor_s", 10, "{\"mean\":\"avg(fare_d)\"}")),
    facetRoot(fieldFacet("vendor_s", 10, stats("fare_d"))),
    facetRoot(fieldFacet("vendor_i", 10, stats("fare_d"))),
    facetRoot(fieldFacet("zone_i", 10, stats("fare_d"))),
    facetRoot(fieldFacet("zone_i", -1, stats("fare_d"))),
    facetRoot(fieldFacet("vendor_i", 10, stats("fare_d"), ",\"sort\":[{\"expr\":\"mean\",\"dir\":\"desc\"}]")),
    facetRoot(hourly("ts_dt", none)),
    facetRoot(hourly("ts_dt", "{\"mean\":\"avg(fare_d)\"}")),
    facetRoot(hourly("ts_dt", stats("fare_d"))),
    facetRoot(hourly("tsr_dt", none)),
    facetRoot(hourly("tsr_dt", stats("fare_d"))),
    facetRoot("{\"range_facet\":{\"field\":\"ts_dt\",\"bounds\":\"data\",\"gap\":3600000,\"ops\":"
        + stats("fare_d") + "}}"),
    facetRoot("{\"range_facet\":{\"field\":\"zone_i\",\"start\":0,\"end\":1000,\"gap\":10,\"ops\":"
        + stats("fare_d") + "}}"),
    filtered("{\"f\":" + fieldFacet("vendor_s", 10, stats("fare_d")) + "}"),
    filtered("{\"f\":" + hourly("ts_dt", stats("fare_d")) + "}"),
    filtered("{\"f\":" + hourly("ts_dt", none) + "}"),
    facetRoot(fieldFacet("vendor_s", 10, metrics("fare_d"))),
    facetRoot(fieldFacet("status_i", 20, "{\"mean\":\"avg(passengers_i)\"}")),
    facetRoot(fieldFacet("status_i", 20, stats("fare_d"))),
    facetRoot(fieldFacet("tsr_dt", 10, "{\"mean\":\"avg(fare_d)\"}")),
    facetRoot(fieldFacet("vendor_i", 8, "{\"g\":" + fieldFacet("status_i", 3, "{\"mean\":\"avg(fare_d)\"}") + "}")),
  }};
}

void BM_FacetMetrics(benchmark::State& state, size_t caseIndex,
                     FacetSubOpInlineMode inlineMode = FacetSubOpInlineMode::AUTO) {
  FacetMetricFixture fixture;
  SearchOverridesGuard guard(forcedFacetSubOpInline);
  forcedFacetSubOpInline = inlineMode;
  const std::string json = facetMetricCases().at(caseIndex);
  auto run = [&]() {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(FacetMetricFixture::collectionName);
    req->execute(false);
    return req;
  };
  ASSERT_EQ(FacetMetricFixture::numSegments, fixture.reader->segments().size());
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

LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, terms_avg, 0);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, terms_stats, 1);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, int_terms_stats, 2);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, int_terms_wide_stats, 3);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, int_terms_all_stats, 4);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, int_terms_sort_stats, 5);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, hist_clustered, 6);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, hist_clustered_avg, 7);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, hist_clustered_stats, 8);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, hist_unclustered, 9);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, hist_unclustered_stats, 10);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, hist_data_clustered_stats, 11);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, range_stats, 12);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, filtered_terms_stats, 13);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, filtered_hist_clustered_stats, 14);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, filtered_hist_clustered, 15);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, terms_metrics, 16);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, status_avg, 17);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, status_avg_inline, 17, FacetSubOpInlineMode::ALL);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, status_stats, 18);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, status_stats_inline, 18, FacetSubOpInlineMode::ALL);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, int_terms_unique_avg, 19);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, nested_int_terms_avg, 20);
LUXIR_BENCHMARK_CAPTURE(BM_FacetMetrics, int_terms_wide_stats_inline, 3, FacetSubOpInlineMode::ALL);

} // namespace
