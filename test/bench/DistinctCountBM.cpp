// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestReadScope.h"

using namespace luxir;
using namespace luxir::test;

// Exact distinct counts over sparse int64 keys: no dense ordinal or value
// range applies, so every worker keeps a hash set of the keys it saw and the
// partial sets are unioned. Keys are scattered across all segments, so each
// worker's set overlaps with every other worker's set.
//   uniq_i: every document has its own key.
//   mid_i:  nDocs/16 keys, each in about 16 documents.
//   low_i:  250K keys, repeated heavily.
static constexpr int32_t DISTINCT_SEGMENTS = 16;

static uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static std::unique_ptr<CollectionHelper> distinctCorpus(int64_t& nDocs) {
  int32_t perSegment = (int32_t)LuxirTest::scaleTestWork(unit_tests ? 200 : 500'000);
  nDocs = (int64_t)perSegment * DISTINCT_SEGMENTS;
  auto helper = std::make_unique<CollectionHelper>("distinct_count_" + std::to_string(nDocs));
  std::vector<int32_t> sizes(DISTINCT_SEGMENTS, perSegment);
  if (!helper->indexMatchesShape(sizes)) {
    helper->clear();
    int64_t midKeys = std::max<int64_t>(1, nDocs / 16);
    int64_t lowKeys = std::min<int64_t>(250'000, std::max<int64_t>(1, nDocs / 64));
    for (int32_t segment = 0; segment < DISTINCT_SEGMENTS; segment++) {
      std::vector<Doc> docs;
      docs.reserve((size_t)perSegment);
      for (int32_t local = 0; local < perSegment; local++) {
        int64_t id = (int64_t)segment * perSegment + local;
        uint64_t r = mix64((uint64_t)id);
        docs.push_back(flatdoc("id", std::to_string(id),
            "uniq_i", (int64_t)mix64((uint64_t)id ^ 0x5bd1e995),
            "mid_i", (int64_t)mix64((r % (uint64_t)midKeys) + 1),
            "low_i", (int64_t)mix64((r % (uint64_t)lowKeys) + 7),
            "country_s", "c" + std::to_string(r % 20)));
      }
      EXPECT_TRUE(helper->indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }
  return helper;
}

enum class DistinctShape { TOTAL, BY_COUNTRY, COLLAPSE_COUNT };

static void BM_DistinctCount(benchmark::State& state, DistinctShape shape, const char* field) {
  luxir::test::TestReadScope reads;
  // 1: serial; -1: every segment published to the request's task group.
  int32_t threads = (int32_t)state.range(0);
  int64_t nDocs = 0;
  auto corpus = distinctCorpus(nDocs);
  auto& helper = *corpus;
  std::string name = "distinct_count_" + std::to_string(nDocs);
  std::string f = field;
  std::string json;
  if (shape == DistinctShape::TOTAL) {
    json = R"({"collection":")" + name + R"(","limit":0,"ops":{"d":{"query_facet":{"buckets":{"all":"*:*"},)"
        R"("count_distinct":")" + f + R"("}}}})";
  } else if (shape == DistinctShape::BY_COUNTRY) {
    json = R"({"collection":")" + name + R"(","limit":0,"ops":{"d":{"field_facet":{"field":"country_s",)"
        R"("limit":20,"count_distinct":")" + f + R"("}}}})";
  } else {
    json = R"({"collection":")" + name + R"(","query":"*:*","fields":[],"limit":10,"count_limit":-1,)"
        R"("collapse":")" + f + R"("})";
  }
  auto execute = [&]() {
    auto request = localReq(helper.getSearchEngine());
    EXPECT_TRUE(api::read_json(request->rawRequest(), json, request->mr));
    request->execute(threads);
    EXPECT_TRUE(request->ok()) << request->errorMsg();
    return request;
  };
  size_t peak = 0;
  {
    auto warm = execute();
    if (!warm->ok()) { state.SkipWithMessage(warm->errorMsg()); return; }
    peak = warm->memoryTracker.peak();
    auto* list = warm->docList();
    state.counters["distinct"] = shape == DistinctShape::COLLAPSE_COUNT ? (double)list->found.value_or(-1)
        : (double)list->ops.at("d")->facetResult()->counts[0];
  }
  for (auto _ : state) {
    auto request = execute();
    peak = std::max(peak, request->memoryTracker.peak());
    benchmark::DoNotOptimize(request->responses.data());
  }
  state.counters["peak_tracked_bytes"] = (double)peak;
  state.SetItemsProcessed(state.iterations() * nDocs);
}

#define DISTINCT_CASE(label, shape, field) \
  LUXIR_BENCHMARK_CAPTURE(BM_DistinctCount, label, shape, field)->Arg(1)->Arg(-1)

DISTINCT_CASE(total_uniq, DistinctShape::TOTAL, "uniq_i");
DISTINCT_CASE(total_mid, DistinctShape::TOTAL, "mid_i");
DISTINCT_CASE(total_low, DistinctShape::TOTAL, "low_i");
DISTINCT_CASE(country_uniq, DistinctShape::BY_COUNTRY, "uniq_i");
DISTINCT_CASE(country_mid, DistinctShape::BY_COUNTRY, "mid_i");
DISTINCT_CASE(collapse_uniq, DistinctShape::COLLAPSE_COUNT, "uniq_i");
DISTINCT_CASE(collapse_mid, DistinctShape::COLLAPSE_COUNT, "mid_i");
DISTINCT_CASE(collapse_low, DistinctShape::COLLAPSE_COUNT, "low_i");
