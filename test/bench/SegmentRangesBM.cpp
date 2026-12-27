// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/search/FilterCache.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TaskSpawnCounter.h"

using namespace luxir;
using namespace luxir::test;

// One request over a few large segments, where a task per segment leaves cores
// idle, and over many small ones, where it does not. Threads are concurrent
// clients. Compare max_parallel -2 (serial inline) with 0 (adaptive).
namespace {

struct SegmentRangesFixture {
  static constexpr std::array<int32_t, 3> SEGMENTS{1, 4, 64};
  std::string name;
  CollectionHelper helper;

  explicit SegmentRangesFixture(int32_t segments)
      : name("segment_ranges_bm_" + std::to_string(segments)), helper(name) {
    int64_t docs = unit_tests ? 6400 : 8'000'000;
    std::vector<int32_t> shape((size_t)segments, (int32_t)(docs / segments));
    if (helper.indexMatchesShape(shape)) return;
    helper.getNode().deleteCollection(name);
    helper = CollectionHelper(helper.getNode(), name);
    auto writer = helper.getIndexWriter();
    writer->setAutomaticMerges(false);
    std::mt19937_64 random(29);
    std::lognormal_distribution<double> prices(2.5, 0.8);
    // Document frequencies: aa 40%, bb 20%, cc 5%, dd 0.5%.
    constexpr std::array<std::pair<std::string_view, uint32_t>, 4> terms{
        {{"aa ", 400}, {"bb ", 200}, {"cc ", 50}, {"dd ", 5}}};
    std::vector<std::string> categories;
    for (int i = 0; i < 100; i++) categories.push_back("c" + std::to_string(i));
    std::string body;
    for (int32_t count : shape) {
      auto& inv = writer->obtainInverter();
      auto& bodyField = inv.getIndexHandler("body_t");
      auto& price = inv.getIndexHandler("price_d");
      auto& quantity = inv.getIndexHandler("quantity_i");
      auto& category = inv.getIndexHandler("category_s");
      for (int32_t doc = 0; doc < count; doc++) {
        inv.startDoc();
        body = "zz ";
        for (auto [term, frequency] : terms) {
          if (random() % 1000 < frequency) body += term;
        }
        api::Val value;
        value.kind = prices(random);
        bodyField.index(inv, body);
        price.index(inv, value);
        quantity.index(inv, (int64_t)(random() % 100));
        category.index(inv, std::string_view(categories[random() % categories.size()]));
        inv.finishDoc();
      }
      writer->releaseInverter(inv, true);
      helper.commit();
    }
  }
};

std::string topDocs(std::string_view query, std::string_view rest) {
  return "{\"ops\":{\"q\":{\"top_docs\":{\"query\":\"" + std::string(query) + "\"," + std::string(rest) + "}}}}";
}

struct RangeCase { const char* name; std::string json; };

const std::vector<RangeCase>& rangeCases() {
  static const std::vector<RangeCase> cases{
      {"count_or", topDocs("body_t:aa OR body_t:cc", R"j("limit":0,"count_limit":-1)j")},
      {"count_and", topDocs("body_t:aa AND body_t:bb", R"j("limit":0,"count_limit":-1)j")},
      {"count_phrase", topDocs("body_t:\\\"aa bb\\\"", R"j("limit":0,"count_limit":-1)j")},
      {"rank_or", topDocs("body_t:aa OR body_t:cc", R"j("limit":10,"count_limit":-1)j")},
      {"rank_phrase", topDocs("body_t:\\\"aa bb\\\"", R"j("limit":10,"count_limit":-1)j")},
      {"filtered_stats", topDocs("body_t:aa OR body_t:cc",
          R"j("limit":0,"ops":{"a":"avg(price_d)","s":"sum(price_d)","m":"max(price_d)"})j")},
      {"filtered_expr", topDocs("body_t:aa", R"j("limit":0,"ops":{"r":"sum(price_d * quantity_i)"})j")},
      {"root_expr", R"j({"ops":{"r":"sum(price_d * quantity_i)"}})j"},
      // Answered without a walk, or by a short one.
      {"count_term", topDocs("body_t:aa", R"j("limit":0,"count_limit":-1)j")},
      {"root_sum", R"j({"ops":{"s":"sum(price_d)"}})j"},
      {"count_rare_and", topDocs("body_t:dd AND body_t:cc", R"j("limit":0,"count_limit":-1)j")},
      {"rare_stats", topDocs("body_t:dd", R"j("limit":0,"ops":{"s":"sum(price_d)"})j")},
      {"facet", topDocs("body_t:aa", R"j("limit":0,"ops":{"f":{"field_facet":{"field":"category_s","limit":5}}})j")},
      {"rank_pruned", topDocs("body_t:aa OR body_t:cc", R"j("limit":10)j")},
  };
  return cases;
}

void BM_SegmentRanges(benchmark::State& state, size_t caseIndex) {
  static std::mutex buildMutex;
  static std::vector<double> latencies;
  int32_t segments = (int32_t)state.range(0);
  int32_t maxParallel = (int32_t)state.range(1);
  std::unique_lock lock(buildMutex);
  static std::map<int32_t, std::unique_ptr<SegmentRangesFixture>> fixtures;
  auto& fixture = fixtures[segments];
  if (!fixture) fixture = std::make_unique<SegmentRangesFixture>(segments);
  lock.unlock();
  // The benchmark runner turns the adaptive fan-out off; use its defaults.
  static FanoutGrainGuard* grain = nullptr;
  if (state.thread_index() == 0) {
    latencies.clear();
    grain = new FanoutGrainGuard(50'000);
  }

  auto reader = fixture->helper.getIndexWriter()->snapshots.readers.getReader();
  if (reader->segments().size() != (size_t)segments) {
    state.SkipWithError("wrong segment count " + std::to_string(reader->segments().size()));
    return;
  }
  std::vector<double> mine;
  for (auto _ : state) {
    // A remembered count or cached set would answer all but the first request.
    if (auto* cache = reader->filterCache()) {
      cache->clear();
      cache->resetAdmission();
    }
    auto start = std::chrono::steady_clock::now();
    auto req = localReq(fixture->helper.getSearchEngine());
    parseQueryRequest(rangeCases()[caseIndex].json, req->rawRequest(), req->mr);
    req->collection(fixture->name);
    req->execute(maxParallel);
    ASSERT_OK(req);
    mine.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
  }
  lock.lock();
  latencies.insert(latencies.end(), mine.begin(), mine.end());
  if (state.thread_index() == 0) {
    delete grain;
  }
  // The last client to finish reports over every client's requests.
  static int finished = 0;
  if (++finished == state.threads()) {
    finished = 0;
    std::ranges::sort(latencies);
    state.counters["p50_us"] = latencies[latencies.size() / 2];
    state.counters["p99_us"] = latencies[latencies.size() * 99 / 100];
  }
  state.SetItemsProcessed(state.iterations());
}

[[maybe_unused]] const bool registered = [] {
  for (size_t i = 0; i < rangeCases().size(); i++) {
    auto* bm = benchmark::RegisterBenchmark(("BM_SegmentRanges/" + std::string(rangeCases()[i].name)).c_str(),
        [i](benchmark::State& state) { BM_SegmentRanges(state, i); });
    for (int32_t segments : SegmentRangesFixture::SEGMENTS) {
      for (int32_t maxParallel : {-2, 0}) bm->Args({segments, maxParallel});
    }
    bm->ArgNames({"segments", "max_parallel"})->Threads(1)->Threads(8)->Threads(32)
        ->UseRealTime()->MeasureProcessCPUTime()->Unit(benchmark::kMicrosecond);
  }
  return true;
}();

}
