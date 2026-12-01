// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"

#include <chrono>
#include <format>
#include <numeric>
#include <string>
#include <vector>

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr int64_t TS_BASE = 1'700'000'000'000LL;
constexpr int64_t TS_STEP = 1000;  // one event a second
constexpr int32_t TENANTS = 1000;
constexpr int32_t VOCABULARY = 100;
constexpr int32_t BATCH_DOCS = 100'000;

int64_t benchDocs(int64_t production) {
  return luxir::unit_tests ? LuxirTest::scaleTestWork(2000) : production;
}

// Which corpus a collection holds and the order its docs are in.
enum class Corpus : uint8_t {
  EVENTS,       // events arriving in random order
  TENANTS,      // events of many tenants arriving in time order
  TENANTS_KW,   // the same, sorted by the tenant's keyword field
  GEO,          // clustered points arriving in random order
};

const char* sortJson(Corpus corpus) {
  switch (corpus) {
    case Corpus::EVENTS: return R"j({"index_sort":{"keys":[{"field":"ts_dt"}]}})j";
    // Each tenant's events newest first.
    case Corpus::TENANTS:
      return R"j({"index_sort":{"keys":[{"field":"tenant_i"},{"field":"ts_dt","order":"desc"}]}})j";
    case Corpus::TENANTS_KW:
      return R"j({"index_sort":{"keys":[{"field":"tenant_s"},{"field":"ts_dt","order":"desc"}]}})j";
    case Corpus::GEO: return R"j({"index_sort":{"keys":[{"field":"loc_p","order":"hilbert"}]}})j";
  }
  return "";
}

const char* corpusName(Corpus corpus) {
  return corpus == Corpus::EVENTS ? "events" : corpus == Corpus::TENANTS ? "tenants"
      : corpus == Corpus::TENANTS_KW ? "tenants_kw" : "geo";
}

void setSchema(CollectionHelper& helper, std::string_view json) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  std::string error;
  if (!api::read_json(def, json, arena, &error)) throw std::runtime_error("bad schema: " + error);
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
}

// Document `i` of a corpus. `slot` is its place in key order: event time for
// the time corpora, nothing for geo.
Doc makeDoc(Corpus corpus, int64_t i, int64_t slot, SplitMix64& rng) {
  std::string body = rng.rint(2) == 0 ? "common" : "rare";
  for (int w = 0; w < 5; w++) body += " w" + std::to_string(rng.rint(VOCABULARY));
  Doc doc = flatdoc("id", "d" + std::to_string(i), "body_t", body, "val_i", (int64_t)rng.rint(1'000'000));
  if (corpus == Corpus::GEO) {
    // 200 city-sized clusters over the map plus a uniform tenth.
    double lat, lon;
    if (rng.rint(10) == 0) {
      lat = (double)rng.rint(1'600'000) / 10000.0 - 80.0;
      lon = (double)rng.rint(3'600'000) / 10000.0 - 180.0;
    } else {
      SplitMix64 city((uint64_t)rng.rint(200) + 1);
      lat = (double)city.rint(1'400'000) / 10000.0 - 70.0 + ((double)rng.rint(10000) - 5000.0) / 10000.0;
      lon = (double)city.rint(3'400'000) / 10000.0 - 170.0 + ((double)rng.rint(10000) - 5000.0) / 10000.0;
    }
    doc.push_back({"loc_p", std::vector<double>{lon, lat}});
  } else {
    doc.push_back({"ts_dt", TS_BASE + slot * TS_STEP});
    int64_t tenant = rng.rint(TENANTS);
    doc.push_back({"tenant_i", tenant});
    doc.push_back({"tenant_s", "t" + std::to_string(tenant)});
  }
  return doc;
}

struct BuildCost {
  double ingestSeconds = 0;
  double mergeSeconds = 0;
  uint64_t bytes = 0;
};

double seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

uint64_t indexBytes(CollectionHelper& helper) {
  uint64_t bytes = 0;
  for (const auto& seg : helper.getIndexWriter()->stats(true, true).segmentStats) bytes += seg.bytes;
  return bytes;
}

void forceMerge(CollectionHelper& helper) {
  CollectionHelper::UpdateBuilder request;
  request.commit(true, 1);
  if (!helper.submit(request).success) throw std::runtime_error("force merge failed");
}

// Indexes the corpus in BATCH_DOCS flushes, which stay unmerged (and
// unsorted) until the force merge that ends the build.
BuildCost build(CollectionHelper& helper, Corpus corpus, bool sorted, int64_t nDocs) {
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100000);
  if (sorted) setSchema(helper, sortJson(corpus));

  // Arrival order: random for events and geo, time order for tenants.
  std::vector<int64_t> slots((size_t)nDocs);
  std::iota(slots.begin(), slots.end(), 0);
  SplitMix64 shuffle(7);
  if (corpus != Corpus::TENANTS && corpus != Corpus::TENANTS_KW) {
    for (int64_t i = nDocs - 1; i > 0; i--) std::swap(slots[(size_t)i], slots[(size_t)shuffle.rint(i + 1)]);
  }

  BuildCost cost;
  SplitMix64 rng(42);
  auto start = std::chrono::steady_clock::now();
  std::vector<Doc> batch;
  for (int64_t i = 0; i < nDocs; i++) {
    batch.push_back(makeDoc(corpus, i, slots[(size_t)i], rng));
    if ((int64_t)batch.size() == BATCH_DOCS || i + 1 == nDocs) {
      if (!helper.indexAll(batch, UpdateMessage::COMMIT, false).success) throw std::runtime_error("indexing failed");
      batch.clear();
    }
  }
  cost.ingestSeconds = seconds(start);
  start = std::chrono::steady_clock::now();
  forceMerge(helper);
  cost.mergeSeconds = seconds(start);
  cost.bytes = indexBytes(helper);
  return cost;
}

// Ingest, the merge to one segment, and the index size, with and without the
// index sort. Run one variant per process to read its peak RSS.
void BM_IndexSortBuild(benchmark::State& state, Corpus corpus, bool sorted, int64_t docs) {
  int64_t nDocs = benchDocs(docs);
  BuildCost cost;
  size_t rssBefore = 0;
  for (auto _ : state) {
    CollectionHelper helper(std::format("index_sort_bm_build_{}", corpusName(corpus)));
    rssBefore = currentRSSKB();
    cost = build(helper, corpus, sorted, nDocs);
    state.PauseTiming();
    helper.clear();
    state.ResumeTiming();
  }
  state.counters["ingest_s"] = cost.ingestSeconds;
  state.counters["merge_s"] = cost.mergeSeconds;
  state.counters["index_MB"] = (double)cost.bytes / (1 << 20);
  state.counters["rss_before_MB"] = (double)rssBefore / 1024;
  state.counters["rss_peak_MB"] = (double)peakRSSKB() / 1024;
}

constexpr int64_t BUILD_DOCS = 5'000'000;
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortBuild, events/plain, Corpus::EVENTS, false, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortBuild, events/sorted, Corpus::EVENTS, true, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortBuild, tenants/plain, Corpus::TENANTS, false, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortBuild, tenants/sorted, Corpus::TENANTS, true, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortBuild, tenants_kw/sorted, Corpus::TENANTS_KW, true, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortBuild, geo/plain, Corpus::GEO, false, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortBuild, geo/sorted, Corpus::GEO, true, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);

// One merged, unsorted segment rewritten alone: the sort pass. `sorted`
// false rewrites the same segment without an index sort (a plain copy) for
// the baseline.
void BM_IndexSortPass(benchmark::State& state, bool sorted, int64_t docs) {
  int64_t nDocs = benchDocs(docs);
  double passSeconds = 0;
  uint64_t before = 0, after = 0;
  size_t rssBefore = 0;
  for (auto _ : state) {
    state.PauseTiming();
    CollectionHelper helper("index_sort_bm_pass");
    build(helper, Corpus::EVENTS, false, nDocs);
    before = indexBytes(helper);
    // The copy needs a reason to rewrite a lone segment: one deleted doc.
    if (sorted) setSchema(helper, sortJson(Corpus::EVENTS));
    else if (!helper.deleteByIds({"d0"}, UpdateMessage::COMMIT).success) state.SkipWithError("delete failed");
    rssBefore = currentRSSKB();
    state.ResumeTiming();
    auto start = std::chrono::steady_clock::now();
    forceMerge(helper);
    passSeconds = seconds(start);
    state.PauseTiming();
    after = indexBytes(helper);
    helper.clear();
    state.ResumeTiming();
  }
  state.counters["pass_s"] = passSeconds;
  state.counters["before_MB"] = (double)before / (1 << 20);
  state.counters["after_MB"] = (double)after / (1 << 20);
  state.counters["rss_before_MB"] = (double)rssBefore / 1024;
  state.counters["rss_peak_MB"] = (double)peakRSSKB() / 1024;
}
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortPass, copy, false, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortPass, sort, true, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);

// A merge whose sources are each already sorted but overlap in key range:
// every source maps to increasing merged ids, interleaved with the others.
// `sorted` false merges the same sources by concatenation.
void BM_IndexSortMergeSorted(benchmark::State& state, bool sorted, int64_t docs) {
  int64_t nDocs = benchDocs(docs);
  constexpr int SOURCES = 10;
  double mergeSeconds = 0;
  size_t rssBefore = 0;
  for (auto _ : state) {
    state.PauseTiming();
    CollectionHelper helper("index_sort_bm_merge");
    helper.clear();
    helper.getIndexWriter()->setMergeFactor(100000);
    if (sorted) setSchema(helper, sortJson(Corpus::EVENTS));
    SplitMix64 rng(42);
    // Source s holds every SOURCES-th event, in time order.
    for (int s = 0; s < SOURCES; s++) {
      std::vector<Doc> batch;
      for (int64_t i = s; i < nDocs; i += SOURCES) batch.push_back(makeDoc(Corpus::EVENTS, i, i, rng));
      if (!helper.indexAll(batch, UpdateMessage::COMMIT, false).success) state.SkipWithError("indexing failed");
    }
    rssBefore = currentRSSKB();
    state.ResumeTiming();
    auto start = std::chrono::steady_clock::now();
    forceMerge(helper);
    mergeSeconds = seconds(start);
    state.PauseTiming();
    helper.clear();
    state.ResumeTiming();
  }
  state.counters["merge_s"] = mergeSeconds;
  state.counters["rss_before_MB"] = (double)rssBefore / 1024;
  state.counters["rss_peak_MB"] = (double)peakRSSKB() / 1024;
}
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortMergeSorted, concatenate, false, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortMergeSorted, interleave, true, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);

} // namespace
