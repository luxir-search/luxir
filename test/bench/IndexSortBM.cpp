// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Index sort: the same documents in a collection with and without
// SchemaDef.index_sort, both merged to one segment. Queries run against the
// pair; the cost benchmarks time the merge that sorts, the sort pass that
// rewrites one segment, and report the index size.

#include "bench/luxir_bench.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/index/MergeOrder.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/search/FilterCache.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/util/Signal.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"

#include <chrono>
#include <format>
#include <memory>
#include <numeric>
#include <queue>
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

std::string collectionName(Corpus corpus, bool sorted) {
  return std::format("index_sort_bm_{}_{}", corpusName(corpus), sorted ? "sorted" : "plain");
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
  // Results come from the index, not from a cache of an earlier iteration.
  writer->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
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

// The query pair of a corpus, built on first use. The unsorted tenants
// collection serves both tenant corpora. Collections of the corpora that ran
// before are emptied, so one pair is held at a time.
const std::string& queryCollection(Corpus corpus, bool sorted, int64_t nDocs) {
  static std::string names[4][2];
  if (corpus == Corpus::TENANTS_KW && !sorted) corpus = Corpus::TENANTS;
  std::string& name = names[(size_t)corpus][sorted];
  if (name.empty()) {
    auto tenants = [](Corpus c) { return c == Corpus::TENANTS || c == Corpus::TENANTS_KW; };
    for (size_t other = 0; other < 4; other++) {
      if ((Corpus)other == corpus || (tenants(corpus) && tenants((Corpus)other))) continue;
      for (std::string& built : names[other]) {
        if (built.empty()) continue;
        CollectionHelper(built).clear();
        built.clear();
      }
    }
    name = collectionName(corpus, sorted);
    CollectionHelper helper(name);
    build(helper, corpus, sorted, nDocs);
  }
  return name;
}

enum class Case : uint8_t {
  ALL_TOP_KEY_ASC,        // match all, top 10 by the leading key ascending
  ALL_TOP_KEY_DESC,       // match all, top 10 by the leading key descending
  TERM_TOP_KEY_ASC,       // a term in 6% of the docs, top 10 by the leading key
  TERM_TOP_KEY_DESC,
  RANGE_COUNT_1,          // exact count of a key range over 1% of the span
  RANGE_COUNT_30,         // ... over 30%
  TERM_RANGE_TOP_SCORE_1, // term AND a 1% key range, top 10 by score
  TERM_RANGE_TOP_SCORE_30,
  TERM_RANGE_COUNT_30,    // term AND a 30% key range, exact count
  TENANT_COUNT,           // one tenant's docs, exact count
  TENANT_TOP_TS_DESC,     // one tenant, top 10 newest
  TENANT_RANGE_TERM,      // one tenant AND a 30% time range AND a term, top 10 by score
  TENANT_SORT_BOTH,       // match all, top 10 by tenant then newest
  TENANT_KW_COUNT,        // one tenant's docs by keyword, exact count
  TENANT_KW_TOP_TS_DESC,  // one tenant by keyword, top 10 newest
  TENANT_KW_RANGE_TERM,   // one tenant by keyword AND a 30% time range AND a term
  GEO_BOX_COUNT_CITY,     // a 1 degree box
  GEO_BOX_COUNT_REGION,   // a 20 degree box
  GEO_DISTANCE_COUNT,     // 100 km around a cluster
  TERM_GEO_BOX_TOP,       // term AND a 20 degree box, top 10 by score
};

struct CaseSpec {
  Corpus corpus;
  Case which;
  int64_t docs;
};

// PLAIN: no index sort. SORTED: index sort and the query routes that use the
// recorded order. LAYOUT_ONLY: the sorted collection with those routes off,
// which isolates what the doc order alone gives (zones, postings, leaves).
enum class Variant : uint8_t { PLAIN, SORTED, LAYOUT_ONLY };

void runCase(benchmark::State& state, CaseSpec spec, Variant variant) {
  bool sorted = variant != Variant::PLAIN;
  struct RouteGuard {
    bool window = NumericPredicateQuery::disableSortedWindow;
    bool order = disableFieldSortIndexOrder;
    explicit RouteGuard(bool off) {
      if (off) NumericPredicateQuery::disableSortedWindow = disableFieldSortIndexOrder = true;
    }
    ~RouteGuard() {
      NumericPredicateQuery::disableSortedWindow = window;
      disableFieldSortIndexOrder = order;
    }
  } routes(variant == Variant::LAYOUT_ONLY);
  int64_t nDocs = benchDocs(spec.docs);
  const std::string& name = queryCollection(spec.corpus, sorted, nDocs);
  int64_t span = nDocs * TS_STEP;
  auto range = [&](int percent) {
    int64_t lo = TS_BASE + span * 40 / 100;
    return std::format("ts_dt:[{} TO {}]", lo, lo + span * percent / 100);
  };
  const char* key = spec.corpus == Corpus::TENANTS ? "tenant_i" : "ts_dt";

  int64_t fingerprint = -1;
  for (auto _ : state) {
    auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
    req->collection(name);
    auto& top = req->topDocs("q").fields({"id"});
    switch (spec.which) {
      case Case::ALL_TOP_KEY_ASC: qb::sort(top.allQuery().limit(10), key, qb::ASC); break;
      case Case::ALL_TOP_KEY_DESC: qb::sort(top.allQuery().limit(10), key, qb::DESC); break;
      case Case::TERM_TOP_KEY_ASC: qb::sort(top.exprQuery("body_t:w7").limit(10), key, qb::ASC); break;
      case Case::TERM_TOP_KEY_DESC: qb::sort(top.exprQuery("body_t:w7").limit(10), key, qb::DESC); break;
      case Case::RANGE_COUNT_1: top.exprQuery(range(1)).limit(0).countLimit(); break;
      case Case::RANGE_COUNT_30: top.exprQuery(range(30)).limit(0).countLimit(); break;
      case Case::TERM_RANGE_TOP_SCORE_1: top.exprQuery("body_t:w7 AND " + range(1)).limit(10); break;
      case Case::TERM_RANGE_TOP_SCORE_30: top.exprQuery("body_t:w7 AND " + range(30)).limit(10); break;
      case Case::TERM_RANGE_COUNT_30: top.exprQuery("body_t:w7 AND " + range(30)).limit(0).countLimit(); break;
      case Case::TENANT_COUNT: top.exprQuery("tenant_i:417").limit(0).countLimit(); break;
      case Case::TENANT_TOP_TS_DESC: qb::sort(top.exprQuery("tenant_i:417").limit(10), "ts_dt", qb::DESC); break;
      case Case::TENANT_RANGE_TERM: top.exprQuery("tenant_i:417 AND body_t:common AND " + range(30)).limit(10); break;
      case Case::TENANT_SORT_BOTH:
        qb::sort(qb::sort(top.allQuery().limit(10), "tenant_i", qb::ASC), "ts_dt", qb::DESC);
        break;
      case Case::TENANT_KW_COUNT: top.exprQuery("tenant_s:t417").limit(0).countLimit(); break;
      case Case::TENANT_KW_TOP_TS_DESC: qb::sort(top.exprQuery("tenant_s:t417").limit(10), "ts_dt", qb::DESC); break;
      case Case::TENANT_KW_RANGE_TERM: top.exprQuery("tenant_s:t417 AND body_t:common AND " + range(30)).limit(10); break;
      case Case::GEO_BOX_COUNT_CITY:
        top.rawQuery() = qb::geoBox(top.mr(), "loc_p", 10.0, 11.0, 20.0, 21.0);
        top.limit(0).countLimit();
        break;
      case Case::GEO_BOX_COUNT_REGION:
        top.rawQuery() = qb::geoBox(top.mr(), "loc_p", 0.0, 20.0, 10.0, 30.0);
        top.limit(0).countLimit();
        break;
      case Case::GEO_DISTANCE_COUNT:
        top.rawQuery() = qb::geoDistance(top.mr(), "loc_p", 10.5, 20.5, 100'000.0);
        top.limit(0).countLimit();
        break;
      case Case::TERM_GEO_BOX_TOP:
        top.exprQuery("body_t:w7").filter(qb::geoBox(top.mr(), "loc_p", 0.0, 20.0, 10.0, 30.0)).limit(10);
        break;
    }
    req->execute(false);
    if (!req->ok()) {
      state.SkipWithError(req->errorMsg());
      return;
    }
    const auto* docs = req->docList("q");
    int64_t current = docs->found.value_or(-1);
    benchmark::DoNotOptimize(current);
    fingerprint = current;
  }
  // Exact counts must agree between the pair; pruned lists report estimates.
  state.counters["found"] = (double)fingerprint;
  state.counters["sorted"] = sorted;
}

constexpr int64_t EVENT_DOCS = 10'000'000;
constexpr int64_t GEO_DOCS = 5'000'000;

#define INDEX_SORT_QUERY(corpus, which, docs)                                                                  \
  LUXIR_BENCHMARK_CAPTURE(runCase, which/plain, CaseSpec{Corpus::corpus, Case::which, docs}, Variant::PLAIN)   \
      ->Name("BM_IndexSort/" #which "/plain")->Unit(benchmark::kMicrosecond);                                  \
  LUXIR_BENCHMARK_CAPTURE(runCase, which/sorted, CaseSpec{Corpus::corpus, Case::which, docs}, Variant::SORTED) \
      ->Name("BM_IndexSort/" #which "/sorted")->Unit(benchmark::kMicrosecond);                                 \
  LUXIR_BENCHMARK_CAPTURE(runCase, which/layout_only, CaseSpec{Corpus::corpus, Case::which, docs},             \
                          Variant::LAYOUT_ONLY)                                                                \
      ->Name("BM_IndexSort/" #which "/layout_only")->Unit(benchmark::kMicrosecond)

INDEX_SORT_QUERY(EVENTS, ALL_TOP_KEY_ASC, EVENT_DOCS);
INDEX_SORT_QUERY(EVENTS, ALL_TOP_KEY_DESC, EVENT_DOCS);
INDEX_SORT_QUERY(EVENTS, TERM_TOP_KEY_ASC, EVENT_DOCS);
INDEX_SORT_QUERY(EVENTS, TERM_TOP_KEY_DESC, EVENT_DOCS);
INDEX_SORT_QUERY(EVENTS, RANGE_COUNT_1, EVENT_DOCS);
INDEX_SORT_QUERY(EVENTS, RANGE_COUNT_30, EVENT_DOCS);
INDEX_SORT_QUERY(EVENTS, TERM_RANGE_TOP_SCORE_1, EVENT_DOCS);
INDEX_SORT_QUERY(EVENTS, TERM_RANGE_TOP_SCORE_30, EVENT_DOCS);
INDEX_SORT_QUERY(EVENTS, TERM_RANGE_COUNT_30, EVENT_DOCS);
INDEX_SORT_QUERY(TENANTS, TENANT_COUNT, EVENT_DOCS);
INDEX_SORT_QUERY(TENANTS, TENANT_TOP_TS_DESC, EVENT_DOCS);
INDEX_SORT_QUERY(TENANTS, TENANT_RANGE_TERM, EVENT_DOCS);
INDEX_SORT_QUERY(TENANTS, TENANT_SORT_BOTH, EVENT_DOCS);
INDEX_SORT_QUERY(TENANTS_KW, TENANT_KW_COUNT, EVENT_DOCS);
INDEX_SORT_QUERY(TENANTS_KW, TENANT_KW_TOP_TS_DESC, EVENT_DOCS);
INDEX_SORT_QUERY(TENANTS_KW, TENANT_KW_RANGE_TERM, EVENT_DOCS);
INDEX_SORT_QUERY(GEO, GEO_BOX_COUNT_CITY, GEO_DOCS);
INDEX_SORT_QUERY(GEO, GEO_BOX_COUNT_REGION, GEO_DOCS);
INDEX_SORT_QUERY(GEO, GEO_DISTANCE_COUNT, GEO_DOCS);
INDEX_SORT_QUERY(GEO, TERM_GEO_BOX_TOP, GEO_DOCS);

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

// Compare complete forward traversals over the same installed inverse. Both
// arms obtain physical locals from Source::replayLocal, including initial holes.
void compareReplay(benchmark::State& state, const MergeOrder& order) {
  auto mix = [](uint64_t hash, uint64_t row) { return (hash ^ row) * 1099511628211ull; };
  uint64_t expected = 0, result = 0;
  auto start = std::chrono::steady_clock::now();
  auto rows = order.rows();
  for (size_t i = 0; i < rows.size(); ++i) expected = mix(expected, rows.next());
  state.counters["tape_replay_s"] = seconds(start);
  state.counters["tape_bytes"] = order.commonBytes() + order.tapeLayoutBytes() + rows.scratchBytes();
  struct Head {
    int32_t destination, position, remaining;
    uint32_t ordinal;
    int32_t local;
  };
  auto later = [](const Head& a, const Head& b) { return a.destination > b.destination; };
  start = std::chrono::steady_clock::now();
  std::vector<Head> heads;
  heads.reserve(order.sourceCount());
  for (uint32_t s = 0; s < order.sourceCount(); ++s) {
    const auto& source = order.source(s);
    if (!source.numLive) continue;
    int32_t position = -1;
    auto local = source.replayLocal(position);
    heads.emplace_back(source.mapLocal(local), position, source.numLive, s, local);
  }
  auto heapBytes = order.commonBytes() + heads.capacity() * sizeof(Head);
  std::make_heap(heads.begin(), heads.end(), later);
  while (!heads.empty()) {
    std::pop_heap(heads.begin(), heads.end(), later);
    auto& head = heads.back();
    result = mix(result, MergeOrder::pack(head.ordinal, head.local));
    if (--head.remaining) {
      const auto& source = order.source(head.ordinal);
      head.local = source.replayLocal(head.position);
      head.destination = source.mapLocal(head.local);
      std::push_heap(heads.begin(), heads.end(), later);
    } else heads.pop_back();
  }
  state.counters["heap_replay_s"] = seconds(start);
  state.counters["heap_bytes"] = heapBytes;
  state.counters["inverse_bytes"] = order.inverseMapBytes();
  state.counters["peak_charged_bytes"] = order.peakChargedBytes();
  if (result != expected) throw std::runtime_error("merge order replay disagrees");
}

// A merge whose sources are each already sorted but overlap in key range:
// every source maps to increasing merged ids, interleaved with the others.
// `sorted` false merges the same sources by concatenation.
enum class MergeShape { CONCAT, INTERLEAVE, REPLAY, DISJOINT, STRING };
void BM_IndexSortMergeSorted(benchmark::State& state, MergeShape shape, int64_t docs) {
  bool sorted = shape != MergeShape::CONCAT;
  int64_t nDocs = benchDocs(docs);
  constexpr int SOURCES = 10;
  double mergeSeconds = 0, orderSeconds = 0, verifySeconds = 0;
  size_t rssBefore = 0;
  for (auto _ : state) {
    state.PauseTiming();
    CollectionHelper helper(sorted ? "index_sort_bm_interleave" : "index_sort_bm_concat");
    helper.clear();
    helper.getIndexWriter()->setMergeFactor(100000);
    if (shape == MergeShape::STRING) setSchema(helper, R"({"index_sort":{"keys":[{"field":"group_s"}]}})");
    else if (sorted) setSchema(helper, sortJson(Corpus::EVENTS));
    SplitMix64 rng(42);
    // Source s holds every SOURCES-th event, in time order.
    for (int s = 0; s < SOURCES; s++) {
      std::vector<Doc> batch;
      for (int64_t i = s; i < nDocs; i += SOURCES) {
        auto slot = shape == MergeShape::DISJOINT ? (SOURCES - 1 - s) * nDocs + i : i;
        batch.push_back(makeDoc(Corpus::EVENTS, i, slot, rng));
        if (shape == MergeShape::STRING)
          batch.back().push_back({"group_s", std::format("tenant-{:08}", i / (SOURCES * 8))});
      }
      if (!helper.indexAll(batch, UpdateMessage::COMMIT, false).success) state.SkipWithError("indexing failed");
    }
    auto writer = helper.getIndexWriter();
    writer->testDrain();
    if (shape == MergeShape::DISJOINT) {
      std::vector<std::string> ids;
      for (int s = 0; s < SOURCES; ++s) ids.push_back("d" + std::to_string(s));
      if (!helper.deleteByIds(ids, UpdateMessage::COMMIT).success) throw std::runtime_error("endpoint deletion failed");
    }
    auto before = writer->snapshots.readers.getReader();
    auto expected = writer->getSchema()->indexSort;
    if ((bool)expected != sorted || before->segments().size() != SOURCES ||
        !std::ranges::all_of(before->segments(), [&](const auto& seg) {
          return sorted ? seg.segInfo.sort && *seg.segInfo.sort == *expected : !seg.segInfo.sort;
        })) throw std::runtime_error("unexpected ten-source index sort fixture");
    int started = 0, built = 0, verifying = 0, verified = 0;
    std::chrono::steady_clock::time_point orderStart, verifyStart;
    Signal::listen("mergeOrderStart", [&](void* w, void*, void*) -> void* {
      if (w == writer.get()) { ++started; orderStart = std::chrono::steady_clock::now(); }
      return nullptr;
    });
    std::chrono::steady_clock::time_point placed, ranked;
    std::atomic<void*> activeOrder{};
    Signal::listen("mergeExtentsPlaced", [&](void* value, void* dir, void*) -> void* {
      if (dir == &writer->dir) {
        activeOrder = value;
        placed = std::chrono::steady_clock::now();
      }
      return nullptr;
    });
    Signal::listen("mergeLiveRanksBuilt", [&](void* value, void*, void*) -> void* {
      if (value == activeOrder.load()) ranked = std::chrono::steady_clock::now();
      return nullptr;
    });
    Signal::listen("mergeOrderBuilt", [&](void* value, void* dir, void*) -> void* {
      if (dir == &writer->dir) {
        ++built;
        auto finished = std::chrono::steady_clock::now();
        orderSeconds = std::chrono::duration<double>(finished - orderStart).count();
        const auto& order = *(const MergeOrder*)value;
        state.counters["placement_s"] = std::chrono::duration<double>(placed - orderStart).count();
        state.counters["ranks_s"] = std::chrono::duration<double>(ranked - placed).count();
        state.counters["inverse_s"] = std::chrono::duration<double>(finished - ranked).count();
        state.counters["rank_bytes"] = order.rankDirectoryBytes();
        state.counters["tape_payload_bytes"] = order.sequenceBytes();
        if (shape == MergeShape::REPLAY || shape == MergeShape::DISJOINT) compareReplay(state, order);
      }
      return nullptr;
    });
    Signal::listen("verifyIndexSort", [&](void* w, void*, void*) -> void* {
      if (w == writer.get()) { ++verifying; verifyStart = std::chrono::steady_clock::now(); }
      return nullptr;
    });
    Signal::listen("verifiedIndexSort", [&](void* w, void*, void*) -> void* {
      if (w == writer.get()) { ++verified; verifySeconds = seconds(verifyStart); }
      return nullptr;
    });
    auto remove = scope_guard([] {
      for (auto name : {"mergeOrderStart", "mergeExtentsPlaced", "mergeLiveRanksBuilt", "mergeOrderBuilt", "verifyIndexSort", "verifiedIndexSort"}) Signal::unlisten(name);
    });
    rssBefore = currentRSSKB();
    state.ResumeTiming();
    auto start = std::chrono::steady_clock::now();
    forceMerge(helper);
    mergeSeconds = seconds(start);
    if (started != 1 || built != 1 || verifying != (int)sorted || verified != (int)sorted ||
        writer->snapshots.readers.getReader()->segments().size() != 1)
      throw std::runtime_error("expected one measured merge and scan of each positive certificate");
    state.PauseTiming();
    helper.clear();
    state.ResumeTiming();
  }
  state.counters["merge_s"] = mergeSeconds;
  state.counters["order_build_s"] = orderSeconds;
  state.counters["order_verify_s"] = verifySeconds;
  state.counters["rss_before_MB"] = (double)rssBefore / 1024;
  state.counters["rss_peak_MB"] = (double)peakRSSKB() / 1024;
}
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortMergeSorted, concatenate, MergeShape::CONCAT, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
LUXIR_BENCHMARK_CAPTURE(BM_IndexSortMergeSorted, interleave, MergeShape::INTERLEAVE, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
TUNING_BENCHMARK_CAPTURE(BM_IndexSortMergeSorted, string_overlap, MergeShape::STRING, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
TUNING_BENCHMARK_CAPTURE(BM_IndexSortMergeSorted, replay, MergeShape::REPLAY, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);
TUNING_BENCHMARK_CAPTURE(BM_IndexSortMergeSorted, reverse_deleted, MergeShape::DISJOINT, BUILD_DOCS)->Iterations(1)->Unit(benchmark::kSecond);

} // namespace
