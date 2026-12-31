// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/TestReadScope.h"

#include <format>
#include <string>

#include "bench/luxir_bench.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// One-hour intervals over 90 days, in one segment. `time` follows the start,
// `open` drops every fifth doc's upper end, `mixed` is in random order and
// `half` is `time` on every other doc. Each field has a copy with points.
constexpr int64_t HOUR = 3'600'000;
constexpr int64_t SPAN = 90 * 24 * HOUR;

struct RangeFieldIndex {
  CollectionHelper helper{"range_field_bm"};
  int32_t size = unit_tests ? 4096 : 2'000'000;

  RangeFieldIndex() {
    if (helper.indexMatchesShape(std::array{size})) return;
    helper.clear();
    SchemaBuilder schema;
    for (const char* name : {"time", "open", "mixed", "half"}) {
      schema.field(name).type = api::FieldDef::FieldClass::LONG_RANGE;
      auto& points = schema.field(std::string(name) + "_points");
      points.type = api::FieldDef::FieldClass::LONG_RANGE;
      points.index = api::FieldDef::IndexMode::RANGE;
    }
    schema.set(helper.collection());
    // Measure the queries, not their cached results. A reader keeps the cache
    // it was opened with, so this precedes the commit.
    helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
        FilterCacheConfig{.maxBytes = 0});
    CollectionHelper::UpdateBuilder update;
    for (int32_t doc = 0; doc < size; doc++) {
      SplitMix64 random((uint64_t)doc);
      int64_t start = SPAN / size * doc;
      int64_t shuffled = (int64_t)random.rint((uint64_t)SPAN);
      auto range = [](int64_t from, bool open) {
        return open ? std::format(R"({{"gte":{}}})", from) : std::format(R"({{"gte":{},"lte":{}}})", from, from + HOUR);
      };
      auto time = range(start, false), open = range(start, doc % 5 == 0), mixed = range(shuffled, false);
      auto json = std::format(
          R"({{"id":"{}","tag_s":"{}","time":{},"time_points":{},"open":{},"open_points":{},"mixed":{},"mixed_points":{})",
          doc, random.rint((uint64_t)1000), time, time, open, open, mixed, mixed);
      if (doc % 2 == 0) json += std::format(R"(,"half":{},"half_points":{})", time, time);
      json += "}";
      update.addRaw([&](api::Map& out, std::pmr::memory_resource& mr) {
        ASSERT_TRUE(api::read_json(out, std::string_view(api::build::arenaStr(mr, json)), mr));
      });
    }
    update.commit();
    auto result = helper.submit(update);
    EXPECT_TRUE(result.success) << result.error_message;
  }
};

} // namespace

// A one-day (intersects, within) or one-minute (contains) range query on day
// 45, counting its docs, alone or beside a 0.1% term, or for the first ten.
static void BM_RangeField(benchmark::State& state, const char* field, const char* relation,
                          const char* tag, bool countAll) {
  TestReadScope reads;
  RangeFieldIndex index;
  int64_t lo = 45 * 24 * HOUR;
  int64_t hi = std::string_view(relation) == "contains" ? lo + 60'000 : lo + 24 * HOUR;
  auto range = std::format(R"({{"range":{{"field":"{}","gte":{},"lte":{},"relation":"{}"}}}})", field, lo, hi, relation);
  auto query = tag == nullptr ? range
      : std::format(R"({{"boolean":{{"required":[{{"match":{{"field":"tag_s","val":"{}"}}}}],"filter":[{}]}}}})", tag, range);
  auto body = std::format(R"({{"ops":{{"q":{{"top_docs":{{"query":{},"limit":{},"count_limit":{}}}}}}}}})",
                          query, countAll ? 0 : 10, countAll ? -1 : 0);
  int64_t hits = 0;
  for (auto _ : state) {
    auto req = localReq(index.helper.getSearchEngine());
    parseQueryRequest(body, req->rawRequest(), req->mr);
    req->collection("range_field_bm");
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    hits = req->docList("q")->found.value_or(-1);
  }
  state.counters["hits"] = (double)hits;
}

#define RANGE_FIELD_BM(field) \
  LUXIR_BENCHMARK_CAPTURE(BM_RangeField, field##_intersects, #field, "intersects", nullptr, true); \
  LUXIR_BENCHMARK_CAPTURE(BM_RangeField, field##_within, #field, "within", nullptr, true); \
  LUXIR_BENCHMARK_CAPTURE(BM_RangeField, field##_contains, #field, "contains", nullptr, true); \
  LUXIR_BENCHMARK_CAPTURE(BM_RangeField, field##_intersects_and_term, #field, "intersects", "7", true); \
  LUXIR_BENCHMARK_CAPTURE(BM_RangeField, field##_intersects_top10, #field, "intersects", nullptr, false); \
  LUXIR_BENCHMARK_CAPTURE(BM_RangeField, field##_points_intersects, #field "_points", "intersects", nullptr, true)
RANGE_FIELD_BM(time);
RANGE_FIELD_BM(open);
RANGE_FIELD_BM(mixed);
RANGE_FIELD_BM(half);
#undef RANGE_FIELD_BM
