// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>

#include <oneapi/tbb/info.h>

#include "bench/luxir_bench.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/search/OrdMap.h"
#include "luxir/search/SearchOverrides.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"

using namespace luxir;
using namespace luxir::test;

namespace {

struct SketchAggregateCase {
  std::string_view json;
  int32_t filterUpper = -1;
  std::string_view facetOp{};
  std::optional<size_t> fixedBuckets{}; // Size facets use the observed values in the fixture.
};

// Keep the complete requests together so alternate API surfaces can use the
// same corpus, execution loop, and registrations.
constexpr std::array<SketchAggregateCase, 19> cases{{
  {R"json({"ops":{"metric":"cardinality(user_s)"}})json"},
  {R"json({"ops":{"metric":"cardinality(size_i)"}})json"},
  {R"json({"ops":{"metric":"percentile(latency_d,99)"}})json"},
  {R"json({"ops":{"metric":"percentile_rank(latency_d,100)"}})json"},
  {R"json({"ops":{"p50":"percentile(latency_d,50)","p95":"percentile(latency_d,95)","p99":"percentile(latency_d,99)"}})json"},
  {R"json({"query":"size_i:[0 TO 4999]","limit":0,"count_limit":-1,"ops":{"metric":"cardinality(user_s)"}})json", 4999},
  {R"json({"query":"size_i:[0 TO 4999]","limit":0,"count_limit":-1,"ops":{"metric":"percentile(latency_d,99)"}})json", 4999},
  {R"json({"ops":{"hosts":{"field_facet":{"field":"host_s","limit":10,"ops":{"metric":"cardinality(user_s)"}}}}})json", -1, "hosts", 10},
  {R"json({"ops":{"hosts":{"field_facet":{"field":"host_s","limit":10,"ops":{"metric":"percentile(latency_d,99)"}}}}})json", -1, "hosts", 10},
  {R"json({"ops":{"hosts":{"field_facet":{"field":"host_s","limit":-1,"ops":{"metric":"cardinality(user_s)"}}}}})json", -1, "hosts", 100},
  {R"json({"ops":{"hosts":{"field_facet":{"field":"host_s","limit":-1,"ops":{"metric":"percentile(latency_d,99)"}}}}})json", -1, "hosts", 100},
  {R"json({"ops":{"metric":"cardinality(id)"}})json"},
  {R"json({"ops":{"metric":"cardinality(user_s,40000)"}})json"},
  {R"json({"ops":{"metric":"cardinality(host_s)"}})json"},
  {R"json({"query":"size_i:[0 TO 0]","limit":0,"count_limit":-1,"ops":{"metric":"cardinality(user_s)"}})json", 0},
  {R"json({"query":"size_i:[0 TO 9]","limit":0,"count_limit":-1,"ops":{"metric":"cardinality(user_s)"}})json", 9},
  {R"json({"query":"size_i:[0 TO 49]","limit":0,"count_limit":-1,"ops":{"metric":"cardinality(user_s)"}})json", 49},
  {R"json({"query":"size_i:[0 TO 49]","limit":0,"count_limit":-1,"ops":{"metric":"cardinality(id)"}})json", 49},
  // Many small digests: about 20 values per bucket, all in the exact window.
  {R"json({"ops":{"sizes":{"field_facet":{"field":"size_i","limit":-1,"ops":{"metric":"percentile(latency_d,99)"}}}}})json", -1, "sizes"},
}};

struct SketchAggregateValues {
  int64_t user;
  int64_t size;
  double latency;
};

struct SketchAggregateGenerator {
  std::mt19937_64 random{37};
  std::uniform_int_distribution<int64_t> users{0, 199999};
  std::uniform_int_distribution<int64_t> sizes{0, 49999};
  std::lognormal_distribution<double> latencies{3.0, 1.0};

  SketchAggregateValues next() {
    return {users(random), sizes(random), latencies(random)};
  }
};

struct SketchAggregateFixture {
  static constexpr std::string_view collectionName = "sketch_aggregate_bm";
  static constexpr int32_t numSegments = 8;
  CollectionHelper helper{collectionName};
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(800) : 1000000;
  std::vector<int64_t> sizeCounts = std::vector<int64_t>(50000);
  std::shared_ptr<IndexReader> reader;

  SketchAggregateFixture() {
    std::array<int32_t, numSegments> shape;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      shape[segment] = (int32_t)(numDocs * (segment + 1) / numSegments
                                - numDocs * segment / numSegments);
    }
    bool reused = helper.indexMatchesShape(shape);
    LOG_DEBUG("Sketch aggregate corpus: reused={} docs={}", reused, numDocs);
    SketchAggregateGenerator generator;
    if (reused) {
      for (int64_t doc = 0; doc < numDocs; doc++) sizeCounts[(size_t)generator.next().size]++;
      reader = helper.getIndexWriter()->snapshots.readers.getReader();
      return;
    }
    auto& node = helper.getNode();
    node.deleteCollection(collectionName);
    helper = CollectionHelper(node, collectionName);
    auto writer = helper.getIndexWriter();
    // Eight explicit flushes cannot trigger a background merge at this factor.
    writer->setMergeFactor(1000);
    std::array<std::string, 100> hosts;
    for (size_t i = 0; i < hosts.size(); i++) hosts[i] = "host-" + std::to_string(i);

    int64_t doc = 0;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      auto& inv = writer->obtainInverter();
      auto& id = inv.getIndexHandler("id");
      auto& host = inv.getIndexHandler("host_s");
      auto& user = inv.getIndexHandler("user_s");
      auto& size = inv.getIndexHandler("size_i");
      auto& latency = inv.getIndexHandler("latency_d");
      int64_t end = doc + shape[segment];
      for (; doc < end; doc++) {
        auto values = generator.next();
        api::Val latencyValue;
        latencyValue.kind = values.latency;
        sizeCounts[(size_t)values.size]++;
        inv.startDoc();
        id.index(inv, std::to_string(doc));
        host.index(inv, hosts[doc % hosts.size()]);
        // Independent users keep host buckets above the HLL exact threshold
        // at benchmark scale, rather than assigning each user to one host.
        user.index(inv, "user-" + std::to_string(values.user));
        size.index(inv, values.size);
        latency.index(inv, latencyValue);
        inv.finishDoc();
      }
      writer->releaseInverter(inv, true);
      helper.commit();
    }
    reader = writer->snapshots.readers.getReader();
  }
};

void BM_SketchAggregate(benchmark::State& state, size_t caseIndex) {
  // Compare the same cases without changing the production execution path:
  // 0 = per value, 1 = batched HLL, 2 = buffered ordinal cardinality (default).
  const char* setting = std::getenv("LUXIR_CARDINALITY_BENCH_MODE");
  int mode = setting ? std::atoi(setting) : 2;
  SearchOverridesGuard guard(disableOrdinalAggregateBatchesForTests,
      disableCardinalityOrdSetsForTests);
  disableOrdinalAggregateBatchesForTests = mode == 0;
  disableCardinalityOrdSetsForTests = mode < 2;
  SketchAggregateFixture fixture;
  const auto& entry = cases.at(caseIndex);
  auto run = [&]() {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(entry.json, req->rawRequest(), req->mr);
    req->collection(SketchAggregateFixture::collectionName);
    req->execute(false);
    return req;
  };

  ASSERT_EQ(SketchAggregateFixture::numSegments, fixture.reader->segments().size());
  ASSERT_EQ(fixture.numDocs, fixture.reader->liveDocs());
  // Prime field/ordinal/filter caches outside timing. Each case measures a
  // steady-state request, including JSON parsing and response construction.
  int64_t domain = fixture.numDocs;
  size_t peakBytes = 0;
  size_t bucketCount = 0;
  {
    auto req = run();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    ASSERT_EQ(fixture.reader.get(), req->reader.get());
    if (entry.filterUpper >= 0) {
      ASSERT_TRUE(req->docList("q")->found.has_value());
      domain = *req->docList("q")->found;
      int64_t expected = std::accumulate(fixture.sizeCounts.begin(),
          fixture.sizeCounts.begin() + entry.filterUpper + 1, int64_t{0});
      ASSERT_EQ(expected, domain);
    }
    peakBytes = req->memoryTracker.peak();
    if (!entry.facetOp.empty()) {
      const auto& facet = *req->responses[0]->proto.ops.at(entry.facetOp)->facetResult();
      bucketCount = facet.counts.size();
      size_t expected = entry.fixedBuckets ? *entry.fixedBuckets
          : (size_t)std::ranges::count_if(fixture.sizeCounts, [](int64_t count) { return count != 0; });
      ASSERT_EQ(expected, bucketCount);
    }
  }

  for (auto _ : state) {
    auto req = run();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    ASSERT_EQ(fixture.reader.get(), req->reader.get());
    benchmark::DoNotOptimize(req->responses[0]->proto);
  }
  state.counters["peak_bytes"] = (double)peakBytes;
  for (auto field : {"user_s", "id", "host_s"}) {
    if (entry.json.find(std::string("cardinality(") + field) != std::string_view::npos) {
      int64_t ords = fixture.reader->getOrdMap(field)->numOrds();
      int64_t values = bucketCount ? fixture.numDocs / 100 : domain;
      state.counters["values_per_ord"] = (double)values / (double)std::max<int64_t>(1, ords);
    }
  }
  state.counters["docs"] = (double)fixture.numDocs;
  state.counters["domain"] = (double)domain;
  state.counters["segments"] = (double)fixture.reader->segments().size();
  if (!entry.facetOp.empty()) state.counters["buckets"] = (double)bucketCount;
  state.counters["rate"] = benchmark::Counter((double)state.iterations(), benchmark::Counter::kIsRate);
  state.SetItemsProcessed((int64_t)state.iterations() * domain);
}

// Result-stage bucket children (sub-ops fed after the parent selects its
// buckets) in the default execution mode. Thread counts come from the
// process affinity: run under taskset with 1, 2, 4 and 8 cores to measure
// scaling. Each case checks its response against a serial run.
constexpr std::array<std::string_view, 10> bucketChildCases{{
  // Many buckets, cheap children: 50000 sizes of about 20 documents.
  R"json({"ops":{"f":{"field_facet":{"field":"size_i","limit":-1,"ops":{"c":"cardinality(host_s)"}}}}})json",
  // A hundred buckets of 10000 documents.
  R"json({"ops":{"f":{"field_facet":{"field":"host_s","limit":-1,"ops":{"p":"percentile(latency_d,50)"}}}}})json",
  // Few buckets, expensive children.
  R"json({"ops":{"f":{"field_facet":{"field":"host_s","limit":10,"ops":{"c":"cardinality(user_s)","p":"percentile(latency_d,99)"}}}}})json",
  // Two levels: hosts under each half of the sizes, metrics under each host.
  R"json({"ops":{"r":{"range_facet":{"field":"size_i","start":0,"end":50000,"gap":25000,"ops":{"h":{"field_facet":{"field":"host_s","limit":10,"ops":{"c":"cardinality(user_s)","p":"percentile(latency_d,99)"}}}}}}}})json",
  // Several metrics per bucket; max and avg are fused into the parent pass.
  // (A plain double sum would be too, and that pass's parallel merge can
  // round it differently from the serial run this case checks against.)
  R"json({"ops":{"f":{"field_facet":{"field":"host_s","limit":-1,"ops":{"c":"cardinality(user_s)","p":"percentile(latency_d,50)","m":"max(latency_d)","a":"avg(size_i)"}}}}})json",
  // Filtered to a fifth of the documents.
  R"json({"query":"size_i:[0 TO 9999]","ops":{"f":{"field_facet":{"field":"host_s","limit":-1,"ops":{"c":"cardinality(user_s)"}}}}})json",
  // A small request: about 1000 documents, below the fan-out threshold.
  R"json({"query":"size_i:[0 TO 49]","ops":{"f":{"field_facet":{"field":"host_s","limit":10,"ops":{"c":"cardinality(user_s)"}}}}})json",
  // Leaf facet children run by segment.
  R"json({"ops":{"f":{"field_facet":{"field":"host_s","limit":-1,"ops":{"h":{"range_facet":{"field":"size_i","start":0,"end":50000,"gap":5000}}}}}}})json",
  // A joint producer: fifty range buckets, children that cannot join the
  // count pass. One column pass per segment builds every bucket's domain.
  R"json({"ops":{"f":{"range_facet":{"field":"size_i","start":0,"end":50000,"gap":1000,"ops":{"s":"sum(latency_d * 2)","c":"cardinality(user_s)","p":"percentile(latency_d,50)"}}}}})json",
  // The same with skewed buckets: latencies are lognormal, so the first few
  // of fifty buckets hold most of the documents.
  R"json({"ops":{"f":{"range_facet":{"field":"latency_d","start":0,"end":200,"gap":4,"ops":{"s":"sum(size_i * 2)","c":"cardinality(user_s)"}}}}})json",
}};

void BM_FacetBucketChildren(benchmark::State& state, size_t caseIndex) {
  SketchAggregateFixture fixture;
  std::string_view json = bucketChildCases.at(caseIndex);
  auto run = [&](int32_t maxParallel) {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(SketchAggregateFixture::collectionName);
    req->execute(maxParallel);
    return req;
  };
  size_t peakBytes = 0;
  {
    auto serial = run(1);
    ASSERT_TRUE(serial->ok()) << serial->errorMsg();
    auto req = run(0);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    ASSERT_EQ(renderSearchResponseBody(serial->responses[0]->proto),
              renderSearchResponseBody(req->responses[0]->proto));
    peakBytes = req->memoryTracker.peak();
  }
  for (auto _ : state) {
    auto req = run(0);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    benchmark::DoNotOptimize(req->responses[0]->proto);
  }
  state.counters["peak_bytes"] = (double)peakBytes;
  state.counters["threads"] = (double)oneapi::tbb::info::default_concurrency();
}

LUXIR_BENCHMARK_CAPTURE(BM_FacetBucketChildren, many_buckets_cheap, 0);
LUXIR_BENCHMARK_CAPTURE(BM_FacetBucketChildren, hosts_percentile, 1);
LUXIR_BENCHMARK_CAPTURE(BM_FacetBucketChildren, few_buckets_expensive, 2);
LUXIR_BENCHMARK_CAPTURE(BM_FacetBucketChildren, nested_two_levels, 3);
LUXIR_BENCHMARK_CAPTURE(BM_FacetBucketChildren, metrics, 4);
LUXIR_BENCHMARK_CAPTURE(BM_FacetBucketChildren, filtered, 5);
LUXIR_BENCHMARK_CAPTURE(BM_FacetBucketChildren, small_request, 6);
LUXIR_BENCHMARK_CAPTURE(BM_FacetBucketChildren, leaf_facet_children, 7);
LUXIR_BENCHMARK_CAPTURE(BM_FacetBucketChildren, joint_range_children, 8);
LUXIR_BENCHMARK_CAPTURE(BM_FacetBucketChildren, joint_range_skewed, 9);

LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, root_cardinality_user, 0);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, root_cardinality_size, 1);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, root_percentile_99, 2);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, root_percentile_rank_100, 3);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, root_percentiles_50_95_99, 4);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, filtered_cardinality_user, 5);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, filtered_percentile_99, 6);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, facet_10_cardinality_user, 7);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, facet_10_percentile_99, 8);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, facet_all_cardinality_user, 9);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, facet_all_percentile_99, 10);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, root_cardinality_id, 11);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, root_cardinality_user_exact40k, 12);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, root_cardinality_host, 13);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, filtered_size_0_cardinality_user, 14);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, filtered_size_9_cardinality_user, 15);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, filtered_size_49_cardinality_user, 16);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, filtered_size_49_cardinality_id, 17);
LUXIR_BENCHMARK_CAPTURE(BM_SketchAggregate, facet_size_percentile_99, 18);

} // namespace
