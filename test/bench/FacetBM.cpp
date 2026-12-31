// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/TestReadScope.h"
#include <charconv>
#include <latch>
#include <numeric>
#include <random>
#include <variant>

#include <tbb/task_group.h>

#include "bench/luxir_bench.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ops/FacetOp.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

// buildBenchIndex is declared in luxir_bench.h


//
// TODO: optionally go through grpc for searching to see how much overhead that adds.
//
// Sets FieldFacet.term_filter on a benchmarked facet.
using TermFilterSetup = void (*)(luxir::api::TermFilter&);

static void BM_Facet(benchmark::State& state, int64_t nDocs, std::string_view shape, std::string_view qfield, std::string_view ffield, bool para, int64_t topLimit = 10, TermFilterSetup termFilter = nullptr) {
  luxir::test::TestReadScope reads;
  int mergeFactor = 10;  // TODO: actually get from IW?

  if (luxir::unit_tests) {
    nDocs = LuxirTest::scaleTestWork(200);
  }

  //
  // Figure out how many docs in each segment we want.
  //
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(nDocs, mergeFactor, shape, docsPerSeg);

  CollectionHelper helper;
  bool reuseIndex = helper.indexMatchesShape(docsPerSeg);
  if (!reuseIndex) {
    // build the index if it doesn't exist or is not correct.
    buildBenchIndex(helper, nDocs, docsPerSeg);
  }

  RSSWatcher watcher;

  int64_t fp = -1;
  int64_t domainSize = -1;
  for (auto _ : state) {
    int64_t ret = 0;

    auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
    req->collection("main");
    // match all docs query
    auto& topDocs = req->topDocs("q");

    if (qfield == "all") {
      topDocs.allQuery();
    } else if (qfield == "1%") {
      // No field has 100 distinct values, but sparse_u1k_s is populated on
      // exactly 1% of docs, so exists over it is a ~1% domain for the cost of
      // one docs-with-value bitset.  Intersecting two 10-valued fields reaches
      // the same domain but walks 2M postings to do it, which then dominates
      // the measurement.  This domain is sparse enough to stay an ARRAY (point
      // decoding) and large enough to measure; tinyD is 6 docs.
      topDocs.exprQuery("sparse_u1k_s:*");
    } else {
      topDocs.matchQuery(qfield, "0");
    }
    topDocs.limit(topLimit).countLimit().getScores(false).fields({"id"});

    // add the field we want to facet
    auto& facet = topDocs.facet("f", ffield);
    facet.limit(5);
    if (termFilter != nullptr) {
      termFilter(std::get<luxir::api::FieldFacet>(facet.rawOp().kind).term_filter.emplace());
    }

    req->execute(para);
    // LOG_DEBUG("ENGINE REQ: {}", req->toString());
    // add all the facet counts into the fingerprint "ret"
    const auto* qDocs = req->responses[0]->proto.ops.at("q")->docList();
    const auto* facetResult = qDocs->ops.at("f")->facetResult();
    const auto& counts = facetResult->counts;
    if (std::holds_alternative<luxir::api::ColInt>(facetResult->bucket_ids->kind)) {
      const auto& bucketIds = std::get<luxir::api::ColInt>(facetResult->bucket_ids->kind);
      for (int i = 0; i < (int)counts.size(); i++) {
        ret = ret * 31 + bucketIds.v[i] + counts[i];
      }
    } else if (std::holds_alternative<luxir::api::ColStr>(facetResult->bucket_ids->kind)) {
      const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
      for (int i = 0; i < (int)counts.size(); i++) {
        ret = ret * 31 + java_string_hashcode(bucketIds.v[i]) + counts[i];
      }
    } else if (std::holds_alternative<luxir::api::ArrArrInt>(facetResult->bucket_ids->kind)) {
      const auto& bucketIds = std::get<luxir::api::ArrArrInt>(facetResult->bucket_ids->kind);
      for (int i = 0; i < (int)counts.size(); i++) {
        ret = ret * 31 + bucketIds.v[i].v[0] + counts[i];
      }
    } else {
      LOG_ERROR("Unknown bucket ids type in facet result: {}", "<unknown>");
    }


    benchmark::DoNotOptimize(ret);

    domainSize = qDocs->found.value_or(-1);
    if (fp != -1) {
      ASSERT_EQ(fp, ret); // sanity check that we get the same result every time.
    }
    fp = ret;  // save the fingerprint for the next iteration
  }

  // Matching docs, so each row says which domain size it actually measured
  // rather than leaving it implied by the query field's cardinality.
  state.counters["domain"] = (double)domainSize;
  state.counters["fp"] = fp;  // sanity check.
  state.counters["reused"] = reuseIndex;; // did we reuse the index?
  state.counters["rate"] = benchmark::Counter(state.iterations(),benchmark::Counter::kIsRate);
  auto mem = watcher.getDeltaKB();
  state.counters["RSS_delta"] = mem.first / 1024;
  state.counters["RSS_max"] = mem.second / 1024;
}

static void buildRangeFacetBenchIndex(CollectionHelper& helper,
                                      std::span<const int32_t> docsPerSeg) {
  helper.clear();
  SchemaBuilder b;
  auto& field = b.field("range_bm_i");
  field.type = api::FieldDef::FieldClass::INT;
  field.index = api::FieldDef::IndexMode::RANGE;
  b.set(helper.collection());

  auto iw = helper.getIndexWriter();
  std::vector<Inverter*> inverters;
  std::vector<int64_t> starts;
  int64_t start = 0;
  for (int32_t docs : docsPerSeg) {
    inverters.push_back(&iw->obtainInverter());
    starts.push_back(start);
    start += docs;
  }
  tbb::task_group tg;
  for (size_t seg = 0; seg < docsPerSeg.size(); seg++) {
    tg.run([&, seg]() {
      Inverter& inverter = *inverters[seg];
      auto& id = inverter.getIndexHandler("id");
      auto& value = inverter.getIndexHandler("range_bm_i");
      int64_t doc = starts[seg];
      for (int32_t i = 0; i < docsPerSeg[seg]; i++, doc++) {
        inverter.startDoc();
        id.index(inverter, std::to_string(doc));
        value.index(inverter, doc % 10'000 * 1000);
        inverter.finishDoc();
      }
      iw->releaseInverter(inverter, true);
    });
  }
  tg.wait();
  helper.commit();
}

static void BM_RangeFacet(benchmark::State& state, int64_t nDocs,
                          std::string_view shape, bool forceWalk,
                          bool zones = true, bool ownRange = false) {
  luxir::test::TestReadScope reads;
  if (luxir::unit_tests) nDocs = LuxirTest::scaleTestWork(200);
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(nDocs, 10, shape, docsPerSeg);
  CollectionHelper helper("facet_range_bm");
  bool reuseIndex = helper.indexMatchesShape(docsPerSeg);
  if (!reuseIndex) buildRangeFacetBenchIndex(helper, docsPerSeg);

  struct HookGuard {
    bool saved = IntFacetRangeReq::disablePointsRangeFacetForTests;
    bool savedZones = IntFacetRangeReq::disableZoneRangeFacetForTests;
    ~HookGuard() {
      IntFacetRangeReq::disablePointsRangeFacetForTests = saved;
      IntFacetRangeReq::disableZoneRangeFacetForTests = savedZones;
    }
  } hookGuard;
  IntFacetRangeReq::disablePointsRangeFacetForTests = forceWalk;
  IntFacetRangeReq::disableZoneRangeFacetForTests = !zones;
  int64_t fingerprint = -1;
  for (auto _ : state) {
    auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
    req->collection("facet_range_bm");
    // ownRange: under a query that is only a range on the facet's field.
    if (ownRange) {
      req->topDocs("q").limit(0).exprQuery("range_bm_i:[2000000 TO 4499999]")
          .rangeFacet("f", "range_bm_i").range(-500, 10'000'500, 100'003);
    } else {
      req->rangeFacet("f", "range_bm_i").range(-500, 10'000'500, 100'003);
    }
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto& ops = ownRange ? req->docList("q")->ops : req->responses[0]->proto.ops;
    const auto* result = ops.at("f")->facetResult();
    int64_t current = 0;
    const auto& bounds = std::get<api::ArrArrInt>(result->bucket_ids->kind).v;
    for (size_t i = 0; i < result->counts.size(); i++) {
      current = current * 31 + bounds[i].v[0] + result->counts[i];
    }
    benchmark::DoNotOptimize(current);
    if (fingerprint != -1) {
      ASSERT_EQ(fingerprint, current);
    }
    fingerprint = current;
  }
  state.counters["fp"] = fingerprint;
  state.counters["reused"] = reuseIndex;
  state.counters["rate"] = benchmark::Counter(
      state.iterations(), benchmark::Counter::kIsRate);
}

constexpr int64_t DATE_BENCH_START = 1704067200000LL;  // 2024-01-01 UTC
constexpr int64_t HOUR_MS = 60 * 60 * 1000LL;

// DATE values without points, so every request walks the column; tag_s marks
// every fourth doc. when(doc) is each doc's instant.
template <typename When>
static void buildDateBenchIndex(CollectionHelper& helper,
                                std::span<const int32_t> docsPerSeg, When when) {
  helper.clear();
  SchemaBuilder b;
  auto& field = b.field("when_dt");
  field.type = api::FieldDef::FieldClass::DATE;
  field.index = api::FieldDef::IndexMode::NONE;
  b.set(helper.collection());

  auto iw = helper.getIndexWriter();
  std::vector<Inverter*> inverters;
  std::vector<int64_t> starts;
  int64_t start = 0;
  for (int32_t docs : docsPerSeg) {
    inverters.push_back(&iw->obtainInverter());
    starts.push_back(start);
    start += docs;
  }
  tbb::task_group tg;
  for (size_t seg = 0; seg < docsPerSeg.size(); seg++) {
    tg.run([&, seg]() {
      Inverter& inverter = *inverters[seg];
      auto& id = inverter.getIndexHandler("id");
      auto& whenField = inverter.getIndexHandler("when_dt");
      auto& tag = inverter.getIndexHandler("tag_s");
      int64_t doc = starts[seg];
      for (int32_t i = 0; i < docsPerSeg[seg]; i++, doc++) {
        inverter.startDoc();
        id.index(inverter, std::to_string(doc));
        whenField.index(inverter, when(doc));
        if (doc % 4 == 0) tag.index(inverter, "quarter");
        inverter.finishDoc();
      }
      iw->releaseInverter(inverter, true);
    });
  }
  tg.wait();
  helper.commit();
}

// One range facet over when_dt per iteration, under a match-all or the
// tag_s:quarter filter; every iteration must return the same counts.
// zones=false forces the doc walk the zone walk replaces.
template <typename Configure>
static void runDateHistogram(benchmark::State& state, std::string_view collection,
                             bool reused, bool filtered, bool zones,
                             Configure&& configure) {
  luxir::test::TestReadScope reads;
  SearchOverridesGuard hooks(IntFacetRangeReq::disableZoneRangeFacetForTests);
  IntFacetRangeReq::disableZoneRangeFacetForTests = !zones;
  int64_t fingerprint = -1;
  for (auto _ : state) {
    auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
    req->collection(collection);
    auto& top = req->topDocs("q");
    if (filtered) top.matchQuery("tag_s", "quarter");
    else top.allQuery();
    top.limit(0);
    configure(top.rangeFacet("f", "when_dt"));
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto* docs = req->responses[0]->proto.ops.at("q")->docList();
    const auto* result = docs->ops.at("f")->facetResult();
    int64_t current = 0;
    for (int64_t count : result->counts) current = current * 31 + count;
    benchmark::DoNotOptimize(current);
    if (fingerprint != -1) {
      ASSERT_EQ(fingerprint, current);
    }
    fingerprint = current;
  }
  state.counters["fp"] = fingerprint;
  state.counters["reused"] = reused;
  state.counters["rate"] = benchmark::Counter(
      state.iterations(), benchmark::Counter::kIsRate);
}

// The facet a date histogram lane times. HOUR_SUB adds an avg sub-op, so
// each bucket's domain is built from the zones too; sub-ops allow 1024
// buckets, so it covers the first 1000 hours. DATA_* derive their bounds from
// the data (bounds:data).
enum class DateFacet { HOUR, MONTH, HOUR_SUB, DATA_HOUR, DATA_MONTH };

// A date histogram over time-ordered values, one per second: whole zones
// count without a decode.
static void BM_DateHistogram(benchmark::State& state, int64_t nDocs,
                             std::string_view shape, bool filtered,
                             DateFacet kind, bool zones) {
  luxir::test::TestReadScope reads;
  if (luxir::unit_tests) nDocs = LuxirTest::scaleTestWork(200);
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(nDocs, 10, shape, docsPerSeg);
  CollectionHelper helper("date_histogram_bm");
  bool reused = helper.indexMatchesShape(docsPerSeg);
  if (!reused) {
    buildDateBenchIndex(helper, docsPerSeg, [](int64_t doc) {
      return DATE_BENCH_START + doc * 1000;
    });
  }
  int64_t end = DATE_BENCH_START + (nDocs - 1) * 1000 + 1;
  using Unit = api::CalendarGap_::Unit;
  runDateHistogram(state, "date_histogram_bm", reused, filtered, zones,
      [&](OpCursor& facet) {
        switch (kind) {
          case DateFacet::HOUR:
            facet.range(DATE_BENCH_START, end, HOUR_MS);
            break;
          case DateFacet::MONTH:
            facet.calendarRange("2024-01-01", "2025-01-01", 1, Unit::MONTH,
                                "America/New_York");
            break;
          case DateFacet::HOUR_SUB:
            facet.range(DATE_BENCH_START,
                        std::min(end, DATE_BENCH_START + 1000 * HOUR_MS), HOUR_MS)
                .avg("a", "when_dt");
            break;
          case DateFacet::DATA_HOUR:
            facet.rangeData(HOUR_MS);
            break;
          case DateFacet::DATA_MONTH:
            facet.rangeDataCalendar(1, Unit::MONTH, "America/New_York");
            break;
        }
      });
}

// Unclustered DATE values over ten years with calendar DAY buckets: a zone
// reaches nearly every fence, so whole zones are rare and the lanes measure
// the zone walk's per-value cost against the doc walk. A DST zone's days have
// a run directory; UTC days are affine.
static void BM_DateHistShuffled(benchmark::State& state, int64_t nDocs,
                                std::string_view shape, std::string_view tz,
                                bool zones) {
  luxir::test::TestReadScope reads;
  if (luxir::unit_tests) nDocs = LuxirTest::scaleTestWork(200);
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(nDocs, 10, shape, docsPerSeg);
  CollectionHelper helper("date_shuffled_bm");
  bool reused = helper.indexMatchesShape(docsPerSeg);
  if (!reused) {
    buildDateBenchIndex(helper, docsPerSeg, [](int64_t doc) {
      return DATE_BENCH_START + SplitMix64((uint64_t)doc).rint(3653 * 24 * HOUR_MS);
    });
  }
  runDateHistogram(state, "date_shuffled_bm", reused, false, zones,
      [&](OpCursor& facet) {
        facet.calendarRange("2024-01-01", "2034-01-01", 1,
                            api::CalendarGap_::Unit::DAY, tz);
      });
}

// One page of a composite facet over a DATE histogram source, on the
// time-ordered corpus of BM_DateHistogram or the shuffled one of
// BM_DateHistShuffled. A fixed UTC gap floors each value with arithmetic;
// calendar and IANA zone gaps reuse the last cell while values stay in it,
// which shuffled values rarely do.
static void BM_CompositeDate(benchmark::State& state, int64_t nDocs, std::string_view shape,
                             bool shuffled, std::string_view grid) {
  luxir::test::TestReadScope reads;
  if (luxir::unit_tests) nDocs = LuxirTest::scaleTestWork(200);
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(nDocs, 10, shape, docsPerSeg);
  std::string_view collection = shuffled ? "date_shuffled_bm" : "date_histogram_bm";
  CollectionHelper helper(collection);
  if (!helper.indexMatchesShape(docsPerSeg)) {
    buildDateBenchIndex(helper, docsPerSeg, [shuffled](int64_t doc) {
      return shuffled ? DATE_BENCH_START + SplitMix64((uint64_t)doc).rint(3653 * 24 * HOUR_MS)
                      : DATE_BENCH_START + doc * 1000;
    });
  }
  std::string json = std::format(
      R"({{"ops":{{"f":{{"composite_facet":{{"limit":100,"sources":[{{"field":"when_dt",{}}}]}}}}}}}})", grid);
  int64_t buckets = 0;
  for (auto _ : state) {
    auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(collection);
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto& counts = req->responses[0]->proto.ops.at("f")->facetResult()->counts;
    buckets = (int64_t)counts.size();
    benchmark::DoNotOptimize(counts.data());
  }
  state.counters["buckets"] = (double)buckets;
}

// Shared DATA corpus. Setup stays outside the timed search loop. In addition
// to the current lanes, keep a time-correlated 20-year minute span for narrow
// filters, separated parent windows, and distinct keys for the streaming lanes.
struct RangeDataBenchFixture {
  CollectionHelper helper;
  bool reused;
  int64_t numDocs;
  static constexpr int64_t epoch = 1577836800000LL;
  static constexpr int64_t retention = 20LL * 365 * 86400000;

  explicit RangeDataBenchFixture(int64_t docs, std::string_view shape,
                                 std::string_view name = "facet_range_data_bm") : helper(name) {
    if (unit_tests) docs = LuxirTest::scaleTestWork(200);
    numDocs = docs;
    std::vector<int32_t> docsPerSeg;
    CollectionHelper::calcSegSizes(docs, 10, shape, docsPerSeg);
    reused = helper.indexMatchesShape(docsPerSeg);
    if (reused) return;
    helper.clear();
    SchemaBuilder schema;
    for (auto name : {"data_i", "date_dt", "retention_dt", "group_i"}) {
      auto& field = schema.field(name);
      field.type = std::string_view(name).ends_with("_dt")
          ? api::FieldDef::FieldClass::DATE : api::FieldDef::FieldClass::INT;
      field.index = api::FieldDef::IndexMode::RANGE;
    }
    if (name == "facet_range_data_drop_bm") schema.field("drop_group_i").type = api::FieldDef::FieldClass::INT;
    schema.field("parent_s").type = api::FieldDef::FieldClass::STRING;
    if (name != "facet_range_data_bm") schema.field("parent_i").type = api::FieldDef::FieldClass::INT;
    schema.set(helper.collection());
    auto iw = helper.getIndexWriter();
    int64_t doc = 0;
    std::mt19937 random(37);
    for (int32_t size : docsPerSeg) {
      auto& inv = iw->obtainInverter();
      auto& id = inv.getIndexHandler("id");
      auto& value = inv.getIndexHandler("data_i");
      auto& date = inv.getIndexHandler("date_dt");
      auto& retained = inv.getIndexHandler("retention_dt");
      auto& parent = inv.getIndexHandler("parent_s");
      auto& group = inv.getIndexHandler("group_i");
      auto* parentNumber = name != "facet_range_data_bm" ? &inv.getIndexHandler("parent_i") : nullptr;
      auto* dropGroup = name == "facet_range_data_drop_bm" ? &inv.getIndexHandler("drop_group_i") : nullptr;
      for (int32_t i = 0; i < size; i++, doc++) {
        inv.startDoc();
        id.index(inv, std::to_string(doc));
        value.index(inv, doc % 10000 * 1000);
        int64_t cell = name == "facet_range_data_shuffled_bm" ? random() % (365 * 24) : doc % (365 * 24);
        date.index(inv, epoch + cell * 3600000);
        retained.index(inv, epoch + (int64_t)((__int128)doc * retention / docs));
        parent.index(inv, "p" + std::to_string(doc * 32 / docs));
        group.index(inv, doc % 4096);
        if (dropGroup && doc % 4 != 0) dropGroup->index(inv, doc % 4096);
        if (parentNumber) parentNumber->index(inv, doc * 32 / docs);
        inv.finishDoc();
      }
      iw->releaseInverter(inv, true);
    }
    helper.commit();
  }
};

enum class RangeDataBenchMode {
  INT, DATE, IANA, IANA_SHIFTED, IANA_DAILY, IANA_DAILY_6H, CALENDAR_DAY,
  NARROW, DISTINCT, DISTINCT_WIDE, DISTINCT_DROP, NESTED
};

// Logical source values per search, including values handled by point ordinals
// and values whose distinct key is dropped. RSS includes the resident corpus;
// peak_bytes measures only allocations charged to the request tracker.
static void rangeDataBenchCounters(benchmark::State& state, int64_t values,
                                  size_t buckets, size_t peak, RSSWatcher& rss) {
  state.counters["values"] = (double)values;
  state.counters["values_per_second"] = benchmark::Counter(
      (double)values, benchmark::Counter::kIsIterationInvariantRate);
  state.counters["buckets"] = (double)buckets;
  state.counters["peak_bytes"] = (double)peak;
  state.counters["rss_bytes"] = (double)(std::max(rss.startRSS, rss.getDeltaKB().second) * 1024);
}

static void BM_RangeFacetData(benchmark::State& state, int64_t nDocs,
                              std::string_view shape, RangeDataBenchMode mode,
                              bool forceWalk = false, bool parallel = false,
                              bool explicitBounds = false, bool shuffled = false) {
  luxir::test::TestReadScope reads;
  bool drop = mode == RangeDataBenchMode::DISTINCT_DROP;
  std::string_view collection = drop ? "facet_range_data_drop_bm"
      : shuffled ? "facet_range_data_shuffled_bm" : "facet_range_data_bm";
  RangeDataBenchFixture fixture(nDocs, shape, collection);
  int64_t explicitStart = 0, explicitEnd = 0;
  if (explicitBounds) {
    auto zone = *resolveTimeZone("America/New_York");
    int64_t gap = mode == RangeDataBenchMode::IANA_DAILY || mode == RangeDataBenchMode::CALENDAR_DAY
        ? 86400000 : 3600000;
    int64_t origin = mode == RangeDataBenchMode::IANA_SHIFTED ? 17 * 60000 : 0;
    auto grid = mode == RangeDataBenchMode::CALENDAR_DAY ? RangeFacetGrid::calendar(CalendarUnit::DAY, 1, zone)
        : RangeFacetGrid::fixed(FieldType::DATE, gap, origin, zone);
    explicitStart = grid.floor(RangeDataBenchFixture::epoch).key;
    explicitEnd = grid.next(grid.floor(RangeDataBenchFixture::epoch + (365 * 24 - 1LL) * 3600000)).key;
  }
  RSSWatcher rss;
  bool savedWalk = IntFacetRangeReq::disablePointsRangeFacetForTests;
  auto* savedCounter = facetBucketBlockCounter;
  size_t blocks = 0, peak = 0, buckets = 0;
  int64_t values = fixture.numDocs;
  IntFacetRangeReq::disablePointsRangeFacetForTests = forceWalk;
  facetBucketBlockCounter = &blocks;
  auto restore = scope_guard([&]() noexcept {
    IntFacetRangeReq::disablePointsRangeFacetForTests = savedWalk;
    facetBucketBlockCounter = savedCounter;
  });
  std::optional<uint64_t> fingerprint;
  for (auto _ : state) {
    blocks = 0;
    auto req = localReq(fixture.helper.getSearchEngine());
    req->collection(collection);
    bool iana = mode == RangeDataBenchMode::IANA || mode == RangeDataBenchMode::IANA_SHIFTED
        || mode == RangeDataBenchMode::IANA_DAILY || mode == RangeDataBenchMode::IANA_DAILY_6H
        || mode == RangeDataBenchMode::CALENDAR_DAY;
    if (iana) req->timeZone("America/New_York");
    OpCursor* facet;
    if (mode == RangeDataBenchMode::NARROW) {
      auto& top = req->topDocs("q").limit(0).exprQuery("retention_dt:[2025-01-01T00:00Z TO 2025-01-02T00:00Z}");
      facet = &top.rangeFacet("f", "retention_dt").rangeData(60000);
    } else if (mode == RangeDataBenchMode::NESTED) {
      facet = &req->facet("parents", "parent_s").limit(-1)
          .rangeFacet("f", "retention_dt").rangeData(3600000);
    } else if (mode == RangeDataBenchMode::CALENDAR_DAY) {
      facet = &req->rangeFacet("f", "date_dt").rangeDataCalendar(1, api::CalendarGap_::Unit::DAY);
    } else {
      bool date = mode == RangeDataBenchMode::DATE || iana;
      bool daily = mode == RangeDataBenchMode::IANA_DAILY || mode == RangeDataBenchMode::IANA_DAILY_6H;
      int64_t gap = date ? (daily ? 86400000 : 3600000)
          : mode == RangeDataBenchMode::DISTINCT_WIDE ? 100 : 100000;
      int64_t origin = mode == RangeDataBenchMode::IANA_SHIFTED ? 17 * 60000
          : mode == RangeDataBenchMode::IANA_DAILY_6H ? 6 * 3600000 : 0;
      facet = &req->rangeFacet("f", date ? "date_dt" : "data_i").rangeData(gap, origin);
    }
    if (explicitBounds) {
      facet->range(explicitStart, explicitEnd,
          mode == RangeDataBenchMode::IANA_DAILY || mode == RangeDataBenchMode::CALENDAR_DAY ? 86400000 : 3600000);
      auto& range = std::get<api::RangeFacet>(facet->rawOp().kind);
      range.bounds = api::RangeFacet_::Bounds::EXPLICIT;
      range.origin.reset();
      if (mode == RangeDataBenchMode::CALENDAR_DAY) {
        auto& calendar = range.gap_kind.emplace<api::CalendarGap>();
        calendar.n = 1;
        calendar.unit = api::CalendarGap_::Unit::DAY;
      }
    }
    if (mode == RangeDataBenchMode::DISTINCT || mode == RangeDataBenchMode::DISTINCT_WIDE || drop) {
      auto& range = std::get<api::RangeFacet>(facet->rawOp().kind);
      auto* key = api::build::allocMessage<api::Collapse>(req->mr);
      *api::build::allocArray(key->field, 1, req->mr) = drop ? "drop_group_i" : "group_i";
      if (drop) key->missing = api::Collapse_::MissingPolicy::DROP;
      range.count_distinct = key;
    }
    req->execute(parallel ? -1 : 1);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    uint64_t current = 0;
    buckets = 0;
    auto consume = [&](const api::FacetResult& result) {
      const auto& bounds = std::get<api::ArrArrInt>(result.bucket_ids->kind).v;
      buckets += result.counts.size();
      for (size_t i = 0; i < result.counts.size(); i++) {
        current = current * 31 + (uint64_t)bounds[i].v[0] + result.counts[i];
      }
    };
    if (mode == RangeDataBenchMode::NESTED) {
      const auto* parents = req->responses[0]->proto.ops.at("parents")->facetResult();
      for (const auto& child : std::get<api::ArrVal>(parents->ops.at("f")->kind).v) consume(*child.facetResult());
    } else if (mode == RangeDataBenchMode::NARROW) {
      const auto& result = *req->docList()->ops.at("f")->facetResult();
      values = std::accumulate(result.counts.begin(), result.counts.end(), int64_t{0});
      consume(result);
    } else consume(*req->responses[0]->proto.ops.at("f")->facetResult());
    benchmark::DoNotOptimize(current);
    if (fingerprint) { ASSERT_EQ(*fingerprint, current); }
    fingerprint = current;
    peak = std::max(peak, req->memoryTracker.peak());
  }
  state.counters["fp"] = (double)fingerprint.value_or(0);
  state.counters["reused"] = fixture.reused;
  state.counters["blocks"] = (double)blocks;
  rangeDataBenchCounters(state, values, buckets, peak, rss);
}

// Existing nested fixed-bucket shapes. Keep these independent of DATA so the
// resident-byte scheduling change can be measured against the old estimate.
static void BM_FixedBucketResident(benchmark::State& state, bool query, bool metric) {
  luxir::test::TestReadScope reads;
  RangeDataBenchFixture fixture(10'000'000, "9555");
  size_t blocks = 0;
  auto* savedCounter = facetBucketBlockCounter;
  facetBucketBlockCounter = &blocks;
  auto restore = scope_guard([&]() noexcept { facetBucketBlockCounter = savedCounter; });
  uint64_t fingerprint = 0;
  size_t peak = 0;
  for (auto _ : state) {
    blocks = 0;
    auto req = localReq(fixture.helper.getSearchEngine());
    auto& parent = req->collection("facet_range_data_bm").facet("parents", "parent_s").limit(-1);
    auto& child = parent.rangeFacet("child", "data_i");
    if (query) {
      auto& facet = child.rawOp().kind.emplace<api::QueryFacet>();
      auto* buckets = api::build::allocArray(facet.buckets, 64, req->mr);
      for (size_t i = 0; i < 64; i++) {
        buckets[i].name = api::build::arenaStr(req->mr, std::to_string(i));
        auto* predicate = api::build::allocMessage<api::Query>(req->mr);
        predicate->kind = true;
        buckets[i].query = predicate;
      }
      if (metric) api::build::mapSlot(facet.ops, 1, "mean", req->mr)->kind.emplace<api::ExprOp>().expr = "avg(group_i)";
    } else {
      child.range(0, 10'000'000, metric ? 10000 : 1000);
    }
    if (metric && !query) child.avg("mean", "group_i");
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto& result = *req->responses[0]->proto.ops.at("parents")->facetResult();
    uint64_t current = 0;
    for (auto count : result.counts) current = current * 31 + count;
    const auto& children = std::get<api::ArrVal>(result.ops.at("child")->kind).v;
    for (const auto& value : children) {
      const auto& nested = *value.facetResult();
      for (auto count : nested.counts) current = current * 31 + count;
      if (metric) {
        const auto& means = std::get<api::ArrVal>(nested.ops.at("mean")->kind).v;
        for (const auto& mean : means) {
          if (!mean.isNull()) current = current * 31 + (uint64_t)mean.asDouble();
        }
      }
    }
    if (fingerprint) { ASSERT_EQ(fingerprint, current); }
    fingerprint = current;
    peak = std::max(peak, req->memoryTracker.peak());
    benchmark::DoNotOptimize(current);
  }
  state.counters["blocks"] = (double)blocks;
  state.counters["peak_bytes"] = (double)peak;
  state.counters["fp"] = (double)fingerprint;
}

LUXIR_BENCHMARK_CAPTURE(BM_FixedBucketResident, range_counts, false, false);
LUXIR_BENCHMARK_CAPTURE(BM_FixedBucketResident, range_metric, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_FixedBucketResident, query_counts, true, false);
LUXIR_BENCHMARK_CAPTURE(BM_FixedBucketResident, query_metric, true, true);

// Three observed cells occupy a year-wide directory. Put the endpoints in
// the first segment so the wide state stays resident while another segment
// is still due. mincount=1 bounds output and permits avg under the sub-op cap.
struct RangeFanoutBenchFixture {
  CollectionHelper helper{"facet_range_data_fanout_bm"};
  int parents;
  explicit RangeFanoutBenchFixture() : parents(unit_tests ? 8 : 10000) {
    std::array<int32_t, 2> shape{parents * 2, parents};
    if (helper.indexMatchesShape(shape)) return;
    helper.clear();
    SchemaBuilder schema;
    schema.field("parent_s").type = api::FieldDef::FieldClass::STRING;
    schema.field("parent_i").type = api::FieldDef::FieldClass::INT;
    schema.field("date_dt").type = api::FieldDef::FieldClass::DATE;
    schema.field("score_i").type = api::FieldDef::FieldClass::INT;
    schema.set(helper.collection());
    for (int segment = 0; segment < 2; segment++) {
      std::vector<Doc> docs;
      for (int parent = 0; parent < parents; parent++) {
        for (int cell : segment == 0 ? std::vector<int>{0, 8759} : std::vector<int>{4380}) {
          docs.push_back(flatdoc("id", std::to_string(parent) + ":" + std::to_string(cell),
              "parent_s", std::to_string(parent), "parent_i", parent,
              "date_dt", RangeDataBenchFixture::epoch + (int64_t)cell * 3600000,
              "score_i", parent + cell));
        }
      }
      auto result = helper.indexAll(docs, UpdateMessage::COMMIT);
      if (!result.success) throw std::runtime_error(result.error_message);
    }
  }
};

static void BM_RangeFacetDataNested(benchmark::State& state, bool numeric,
                                     bool metric, bool parallel, bool fanout) {
  luxir::test::TestReadScope reads;
  std::unique_ptr<RangeDataBenchFixture> regular;
  std::unique_ptr<RangeFanoutBenchFixture> large;
  if (fanout) large = std::make_unique<RangeFanoutBenchFixture>();
  else regular = std::make_unique<RangeDataBenchFixture>(10000000, "9555", "facet_range_data_nested_bm");
  auto& helper = fanout ? large->helper : regular->helper;
  RSSWatcher rss;
  size_t blocks = 0, peak = 0, emitted = 0;
  auto* saved = facetBucketBlockCounter;
  facetBucketBlockCounter = &blocks;
  auto restore = scope_guard([&]() noexcept { facetBucketBlockCounter = saved; });
  std::optional<uint64_t> fingerprint;
  for (auto _ : state) {
    blocks = 0;
    emitted = 0;
    auto req = localReq(helper.getSearchEngine());
    req->collection(fanout ? "facet_range_data_fanout_bm" : "facet_range_data_nested_bm");
    auto& parent = req->facet("parents", numeric ? "parent_i" : "parent_s").limit(-1);
    auto& child = parent.rangeFacet("hist", fanout ? "date_dt" : "retention_dt")
        .rangeData(fanout ? 3600000 : 86400000).mincount(1);
    if (metric) child.avg("avg", fanout ? "score_i" : "group_i");
    req->execute(parallel ? -1 : 1);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto& p = *req->responses[0]->proto.ops.at("parents")->facetResult();
    uint64_t fp = 0;
    for (const auto& row : std::get<api::ArrVal>(p.ops.at("hist")->kind).v) {
      const auto& h = *row.facetResult();
      emitted += h.counts.size();
      for (auto count : h.counts) fp = fp * 31 + count;
      if (metric) for (const auto& mean : std::get<api::ArrVal>(h.ops.at("avg")->kind).v) {
        if (!mean.isNull()) fp = fp * 31 + (uint64_t)mean.asDouble();
      }
    }
    if (fingerprint) { ASSERT_EQ(*fingerprint, fp); }
    fingerprint = fp;
    peak = std::max(peak, req->memoryTracker.peak());
    benchmark::DoNotOptimize(fp);
  }
  state.counters["blocks"] = (double)blocks;
  state.counters["emitted"] = (double)emitted;
  rangeDataBenchCounters(state, fanout ? large->parents * 3 : regular->numDocs, emitted, peak, rss);
}

LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, string_counts, false, false, false, false);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, string_avg, false, true, false, false);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, string_counts_parallel, false, false, true, false);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, string_avg_parallel, false, true, true, false);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, numeric_counts, true, false, false, false);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, numeric_avg, true, true, false, false);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, numeric_counts_parallel, true, false, true, false);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, numeric_avg_parallel, true, true, true, false);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, fanout_string_counts, false, false, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, fanout_string_avg, false, true, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, fanout_string_counts_parallel, false, false, true, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, fanout_string_avg_parallel, false, true, true, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, fanout_numeric_counts, true, false, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, fanout_numeric_avg, true, true, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, fanout_numeric_counts_parallel, true, false, true, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetDataNested, fanout_numeric_avg_parallel, true, true, true, true);

enum class AggregateFacetBenchMode {
  BUCKET_DOMAIN,
  INLINE_SORT,
  INLINE_SORT_DENSE,
  INLINE_SORT_SPARSE,
  INLINE_SORT_GENERIC
};

struct AggregateFacetRunStats {
  int64_t values = 0;
  int64_t runs = 0;
};

static AggregateFacetRunStats measureFacetRuns(
    IndexReader& reader, std::string_view field) {
  AggregateFacetRunStats stats;
  for (auto& segment : reader.segments()) {
    auto& postings = segment.postingsReader();
    auto* fieldReader = postings.fieldInfo(field);
    const auto* ord = fieldReader ? fieldReader->ordColumn() : nullptr;
    if (!ord) continue;
    OrdColReader column(postings, *fieldReader);
    int64_t missing = 0;
    int64_t previous = -1;
    forEachOrdValue(nullptr, column, OrdMap::SegToGlobal::identity(),
                    postings.maxDoc(), missing,
                    [&](int32_t docid, int64_t ord) {
      unused(docid);
      stats.values++;
      if (ord != previous) stats.runs++;
      previous = ord;
    });
  }
  return stats;
}

// A deliberately small corpus keeps these aggregate hot-path lanes useful in
// routine --bench runs. BUCKET_DOMAIN measures the ordinary aggregate
// calculator over selected facet domains; INLINE_SORT measures per-document
// causal expression-metric accumulation, the DENSE/SPARSE modes pin the entry
// representation, and INLINE_SORT_GENERIC keeps the same lane on the fallback
// state layout.
static void BM_AggregateFacet(benchmark::State& state,
                              AggregateFacetBenchMode mode,
                              int32_t bucketCardinality) {
  luxir::test::TestReadScope reads;
  constexpr int64_t DOCS = 200'000;
  constexpr std::string_view SHAPE = "9555";
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(DOCS, 10, SHAPE, docsPerSeg);
  CollectionHelper helper;
  bool reused = helper.indexMatchesShape(docsPerSeg);
  if (!reused) buildBenchIndex(helper, DOCS, docsPerSeg);

  SearchOverridesGuard guard(forcedFacetFeedStrategy,
                              forcedFacetSubOpInline,
                              inlineAggregateStatsForTests,
                              inlineFacetEntryStatsForTests,
                              disableDenseFacetStateForTests,
                              forcedInlineFacetEntryMode);
  forcedFacetFeedStrategy = FacetFeedStrategy::BUCKET_DOMAINS;
  forcedFacetSubOpInline = mode != AggregateFacetBenchMode::BUCKET_DOMAIN
      ? FacetSubOpInlineMode::ALL
      : FacetSubOpInlineMode::SORT_KEY_ONLY;
  disableDenseFacetStateForTests =
      mode == AggregateFacetBenchMode::INLINE_SORT_GENERIC;
  forcedInlineFacetEntryMode =
      mode == AggregateFacetBenchMode::INLINE_SORT_DENSE
          ? InlineFacetEntryMode::FORCE_DENSE
      : mode == AggregateFacetBenchMode::INLINE_SORT_SPARSE
          ? InlineFacetEntryMode::FORCE_SPARSE
          : InlineFacetEntryMode::AUTO;
  InlineAggregateStats inlineStats;
  InlineFacetEntryStats entryStats;
  inlineAggregateStatsForTests = mode != AggregateFacetBenchMode::BUCKET_DOMAIN
      ? &inlineStats : nullptr;
  inlineFacetEntryStatsForTests = mode != AggregateFacetBenchMode::BUCKET_DOMAIN
      ? &entryStats : nullptr;

  int64_t fingerprint = -1;
  for (auto _ : state) {
    auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
    std::string_view facetField;
    if (mode == AggregateFacetBenchMode::BUCKET_DOMAIN
        || bucketCardinality == 10) {
      facetField = "short_u10_s";
    } else if (bucketCardinality == 1000) {
      facetField = "short_u1000_s";
    } else {
      assert(bucketCardinality == 10'000);
      facetField = "short_u10k_s";
    }
    auto& facet = req->collection("main").facet("f", facetField).limit(10);
    facet.expr("metric", "avg(u10k_i)");
    if (mode != AggregateFacetBenchMode::BUCKET_DOMAIN) {
      qb::sort(facet, "metric", qb::DESC);
    }
    req->execute(false);
    if (!req->ok()) {
      state.SkipWithError(req->errorMsg());
      break;
    }

    const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
    const auto& ids = std::get<api::ColStr>(result->bucket_ids->kind).v;
    const auto& metrics =
        std::get<api::ArrVal>(result->ops.at("metric")->kind).v;
    int64_t current = 0;
    for (size_t i = 0; i < ids.size(); i++) {
      current = current * 31 + java_string_hashcode(ids[i]);
      current = current * 31 + (int64_t)metrics[i].asDouble();
    }
    benchmark::DoNotOptimize(current);
    if (fingerprint != -1) {
      ASSERT_EQ(fingerprint, current);
    }
    fingerprint = current;
  }
  state.counters["docs"] = (double)DOCS;
  state.counters["fp"] = fingerprint;
  state.counters["reused"] = reused;
  state.counters["rate"] = benchmark::Counter(
      state.iterations(), benchmark::Counter::kIsRate);
  if (mode != AggregateFacetBenchMode::BUCKET_DOMAIN) {
    auto runStats = measureFacetRuns(*helper.getIndexWriter()->snapshots.readers.getReader(),
                                     bucketCardinality == 10
                                         ? "short_u10_s"
                                         : bucketCardinality == 1000
                                             ? "short_u1000_s"
                                             : "short_u10k_s");
    state.counters["mean_run"] = (double)runStats.values / runStats.runs;
    state.counters["same_ord_pct"] = 100.0
        * (double)(runStats.values - runStats.runs) / runStats.values;
    size_t finalizedPeak = (size_t)bucketCardinality * sizeof(uint64_t)
        + ((size_t)bucketCardinality + 63) / 64 * sizeof(uint64_t);
    ASSERT_EQ(0, inlineStats.finalizedBytes.load());
    ASSERT_EQ(finalizedPeak, inlineStats.peakFinalizedBytes.load());
    ASSERT_EQ(mode != AggregateFacetBenchMode::INLINE_SORT_GENERIC ? 17 : 26,
              inlineStats.stateBytesPerBucket.load());
    ASSERT_EQ(sizeof(int64_t) + inlineStats.stateBytesPerBucket.load(),
              entryStats.entryStride.load());
    state.counters["finalized_peak"] =
        (double)inlineStats.peakFinalizedBytes.load();
    state.counters["state_bytes"] =
        (double)inlineStats.stateBytesPerBucket.load();
    state.counters["entry_stride"] =
        (double)entryStats.entryStride.load();
    state.counters["dense_tables"] =
        (double)entryStats.denseTables.load();
    state.counters["sparse_tables"] =
        (double)entryStats.sparseTables.load();
  }
}


constexpr int32_t nDocs = 10'000'000;
constexpr const char* shape = "9555"; // 9 segments, 555 docs per segment

LUXIR_BENCHMARK_CAPTURE(BM_Facet, u10_i,          nDocs, shape, "all", "u10_i", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u10_i_para,     nDocs, shape, "all", "u10_i", true);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u10k_i,         nDocs, shape, "all", "u10k_i", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u10k_i_para,    nDocs, shape, "all", "u10k_i", true);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u10m_i,         nDocs, shape, "all", "u10m_i", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u10m_i_para,    nDocs, shape, "all", "u10m_i", true);
// Multi-valued (1 value per doc, 2 on 1/64 of them).  Pairs with u10_i: same
// cardinality and domain, so the difference between the two rows is the cost
// of the multi-valued path - the endValueRank mono column read twice per doc.
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u10_is,         nDocs, shape, "all", "u10_is", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u10_is_para,    nDocs, shape, "all", "u10_is", true);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u10k_s,         nDocs, shape, "all", "short_u10k_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u10k_s_para,    nDocs, shape, "all", "short_u10k_s", true);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u100k_s,        nDocs, shape, "all", "short_u100k_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u100k_s_para,   nDocs, shape, "all", "short_u100k_s", true);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u1m_s,          nDocs, shape, "all", "short_u1m_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u1m_s_para,     nDocs, shape, "all", "short_u1m_s", true);

// A facet on one key of a flattened field beside a key of `range(0)` distinct
// values, none at 0. The facet's own key holds 200 values, one per doc, as the
// plain string `svc_s` does, which is the reference.
static void BM_FlattenedKeyFacet(benchmark::State& state, const char* field, const char* query,
                                 bool metric = false) {
  luxir::test::TestReadScope reads;
  int64_t others = unit_tests ? std::min<int64_t>(state.range(0), 100) : state.range(0);
  constexpr int32_t SEGMENTS = 4;
  int32_t perSegment = unit_tests ? 50 : 250'000;
  auto name = "facet_flattened_bm_" + std::to_string(others);
  CollectionHelper helper(name);
  std::vector<int32_t> shape(SEGMENTS, perSegment);
  if (!helper.indexMatchesShape(shape)) {
    helper.clear();
    SchemaBuilder schema;
    schema.field("labels").type = api::FieldDef::FieldClass::FLATTENED;
    schema.set(helper.collection());
    helper.getIndexWriter()->setMergeFactor(1000);
    for (int64_t doc = 0; doc < (int64_t)SEGMENTS * perSegment;) {
      CollectionHelper::UpdateBuilder update;
      for (int64_t end = doc + perSegment; doc < end; doc++) {
        SplitMix64 r((uint64_t)doc);
        auto svc = r.rint(200), tag = r.rint(100), value = r.rint(1000);
        auto trace = others ? std::format(R"(,"trace":"{:08x}")", r.rint(others)) : std::string();
        auto json = std::format(R"({{"id":"{}","svc_s":"svc-{:03}","tag_s":"{}","dec_s":"{}","v_i":{},"labels":{{"svc":"svc-{:03}"{}}}}})",
                                doc, svc, tag, tag % 10, value, svc, trace);
        update.addRaw([&](api::Map& out, std::pmr::memory_resource& mr) {
          ASSERT_TRUE(api::read_json(out, std::string_view(api::build::arenaStr(mr, json)), mr));
        });
      }
      update.commit();
      auto result = helper.submit(update);
      ASSERT_TRUE(result.success) << result.error_message;
    }
  }
  std::optional<int64_t> fingerprint;
  auto body = std::format(R"({{"ops":{{"q":{{"top_docs":{{"query":"{}","limit":0,"ops":{{"f":{{"field_facet":{{"field":"{}","limit":10{}}}}}}}}}}}}}}})",
                          query, field, metric ? R"json(,"ops":{"m":"avg(v_i)"})json" : "");
  for (auto _ : state) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(body, req->rawRequest(), req->mr);
    req->collection(name);
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto& facet = *req->responses[0]->proto.ops.at("q")->docList()->ops.at("f")->facetResult();
    const auto& ids = std::get<api::ColStr>(facet.bucket_ids->kind).v;
    int64_t fp = 0;
    for (size_t i = 0; i < ids.size(); i++) fp = fp * 31 + java_string_hashcode(ids[i]) + facet.counts[i];
    if (fingerprint) { ASSERT_EQ(*fingerprint, fp); }
    fingerprint = fp;
  }
  state.counters["fp"] = (double)(*fingerprint & 0xffffff);
}
#define FLATTENED_KEY_FACET(name, ...) \
  LUXIR_BENCHMARK_CAPTURE(BM_FlattenedKeyFacet, name, __VA_ARGS__)->Arg(0)->Arg(10'000)->Arg(1'000'000)
FLATTENED_KEY_FACET(all, "labels.svc", "*:*");
FLATTENED_KEY_FACET(all_plain, "svc_s", "*:*");
FLATTENED_KEY_FACET(most, "labels.svc", "-dec_s:3");
FLATTENED_KEY_FACET(most_plain, "svc_s", "-dec_s:3");
FLATTENED_KEY_FACET(tenth, "labels.svc", "dec_s:3");
FLATTENED_KEY_FACET(tenth_plain, "svc_s", "dec_s:3");
FLATTENED_KEY_FACET(hundredth, "labels.svc", "tag_s:3");
FLATTENED_KEY_FACET(hundredth_plain, "svc_s", "tag_s:3");
FLATTENED_KEY_FACET(tenth_avg, "labels.svc", "dec_s:3", true);
FLATTENED_KEY_FACET(tenth_avg_plain, "svc_s", "dec_s:3", true);
#undef FLATTENED_KEY_FACET


// term_filter over the 1M-value field (values are 0..999999 in decimal). A
// prefix and an include list resolve to ord ranges; the general regex and the
// partition read each competitive term.
static void prefixNarrow(luxir::api::TermFilter& f) { f.prefix = "1234"; }
static void prefixWide(luxir::api::TermFilter& f) { f.prefix = "9"; }
static void regexGeneral(luxir::api::TermFilter& f) { f.regex = ".*99"; }
static void partitionEighth(luxir::api::TermFilter& f) { f.partition = 0; f.num_partitions = 8; }
static void includeTen(luxir::api::TermFilter& f) {
  static constexpr std::string_view values[] = {"7", "70", "700", "7000", "70000",
                                                "123", "1234", "12345", "123456", "999999"};
  static const luxir::api::Val list{luxir::api::ArrStr{.v = values}};
  f.include = &list;
}
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u1m_s_prefix_narrow, nDocs, shape, "all", "short_u1m_s", false, 10, prefixNarrow);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u1m_s_prefix_wide,   nDocs, shape, "all", "short_u1m_s", false, 10, prefixWide);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u1m_s_regex,         nDocs, shape, "all", "short_u1m_s", false, 10, regexGeneral);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u1m_s_partition,     nDocs, shape, "all", "short_u1m_s", false, 10, partitionEighth);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, u1m_s_include,       nDocs, shape, "all", "short_u1m_s", false, 10, includeTen);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, midD_u1m_s,          nDocs, shape, "1%", "short_u1m_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, midD_u1m_s_prefix_narrow, nDocs, shape, "1%", "short_u1m_s", false, 10, prefixNarrow);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, midD_u1m_s_regex,    nDocs, shape, "1%", "short_u1m_s", false, 10, regexGeneral);


// test different domain sizes
LUXIR_BENCHMARK_CAPTURE(BM_Facet, tinyD_u10_i,      nDocs, shape, "short_u1m_s", "u10_i", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, tinyD_u10_i,      nDocs, shape, "short_u1m_s", "u10_i", true);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u10_i,       nDocs, shape, "short_u10_s", "u10_i", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u10_i,       nDocs, shape, "short_u10_s", "u10_i", true);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, tinyD_u10_is,     nDocs, shape, "short_u1m_s", "u10_is", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u10_is,      nDocs, shape, "short_u10_s", "u10_is", false);
// ~1% domain: the sparse point-decode path at a size worth measuring.  tinyD
// matches ~10 docs and bigD is dense enough to take the bulk path.
LUXIR_BENCHMARK_CAPTURE(BM_Facet, midD_u10_i,       nDocs, shape, "1%", "u10_i", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, midD_u10_is,      nDocs, shape, "1%", "u10_is", false);
// u10_i needs 4 bits, which the old lane-packed select never straddles a word
// for, so it had nothing to lose there.  u10k_i needs ~14, where roughly a
// third of values cross a 32-bit lane boundary and the old select paid a
// second load and a stitch branch - this is where the single-load point read
// should show up on a real column.
LUXIR_BENCHMARK_CAPTURE(BM_Facet, midD_u10k_i,      nDocs, shape, "1%", "u10k_i", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, midD_u10k_s,      nDocs, shape, "1%", "short_u10k_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u10_s,       nDocs, shape, "short_u10_s", "med_u10_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u10_s,       nDocs, shape, "short_u10_s", "med_u10_s", true);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u10k_s,      nDocs, shape, "short_u10_s", "short_u10k_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u10k_s,      nDocs, shape, "short_u10_s", "short_u10k_s", true);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u100k_s,     nDocs, shape, "short_u10_s", "short_u100k_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u100k_s,     nDocs, shape, "short_u10_s", "short_u100k_s", true);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u1m_s,       nDocs, shape, "short_u10_s", "short_u1m_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_u1m_s,       nDocs, shape, "short_u10_s", "short_u1m_s", true);

// Sparse field (~1% of docs have a value).  Doc-driven counting walks the whole
// domain regardless, so total postings stay far below the domain size - the one
// shape where per-term postings intersection should beat the column walk.
LUXIR_BENCHMARK_CAPTURE(BM_Facet, bigD_sparse_s,    nDocs, shape, "short_u10_s", "sparse_u1k_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, tinyD_sparse_s,   nDocs, shape, "short_u1m_s", "sparse_u1k_s", false);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, sparse_s,         nDocs, shape, "all", "sparse_u1k_s", false);

// limit=0: facet-only requests that return no documents, the shape a facet
// benchmark actually issues.  Worth its own cells because limit>0 and limit=0
// take different collection paths: with no top-K to fill, everything the
// request costs is domain and facet work.
LUXIR_BENCHMARK_CAPTURE(BM_Facet, lim0_u10_i,       nDocs, shape, "all", "u10_i", false, 0);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, lim0_u1m_s,       nDocs, shape, "all", "short_u1m_s", false, 0);
LUXIR_BENCHMARK_CAPTURE(BM_Facet, lim0_bigD_u10_i,  nDocs, shape, "short_u10_s", "u10_i", false, 0);

// One page of 100 buckets in a non-default order over the 1M-value string
// field (values 0..999999 in decimal, so key order is byte order) and the
// 10M-value int field, as a paging client issues it: the first page, a page
// from the middle (after "5" / 5000000) and the last (after "999899" /
// 9999899). `walk` forces the key walk off (NEVER) to measure the counting
// route the walk replaces. `sources` makes it a composite facet over those
// fields; `after` is then a tuple.
static void BM_FacetPage(benchmark::State& state, std::string_view domain, std::string_view field,
                         std::string_view sort, std::string_view after, FacetKeyWalkMode walk,
                         std::string_view sources = "") {
  luxir::test::TestReadScope reads;
  int64_t docs = luxir::unit_tests ? LuxirTest::scaleTestWork(200) : nDocs;
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(docs, 10, shape, docsPerSeg);
  CollectionHelper helper;
  if (!helper.indexMatchesShape(docsPerSeg)) buildBenchIndex(helper, docs, docsPerSeg);
  SearchOverridesGuard guard(forcedFacetKeyWalk);
  forcedFacetKeyWalk = walk;
  std::string facet = sources.empty()
      ? std::format(R"({{"field":"{}","limit":100,"sort":["{}"]{}}})", field, sort,
                    after.empty() ? "" : std::format(R"(,"after":{})", after))
      : std::format(R"({{"limit":100,"sources":{}{}}})", sources,
                    after.empty() ? "" : std::format(R"(,"after":{})", after));
  std::string json = std::format(R"({{"ops":{{"f":{{"{}":{}{}}}}}}})",
      sources.empty() ? "field_facet" : "composite_facet", facet,
      domain.empty() ? "" : std::format(R"(,"domain":{{"query":"{}"}})", domain));
  int64_t buckets = 0;
  for (auto _ : state) {
    auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto& counts = req->responses[0]->proto.ops.at("f")->facetResult()->counts;
    buckets = (int64_t)counts.size();
    benchmark::DoNotOptimize(counts.data());
  }
  state.counters["buckets"] = (double)buckets;
}

// A composite tuple as a JSON array, to send back as `after`.
static std::string jsonTuple(const api::Val& tuple) {
  std::string json = "[";
  for (const auto& key : std::get<api::ArrVal>(tuple.kind).v) {
    if (json.size() > 1) json += ",";
    if (const auto* text = std::get_if<std::string_view>(&key.kind)) json += std::format("\"{}\"", *text);
    else if (const auto* integer = std::get_if<int64_t>(&key.kind)) json += std::to_string(*integer);
    else if (const auto* number = std::get_if<double>(&key.kind)) json += std::format("{}", *number);
    else json += "null";
  }
  return json + "]";
}

// Walks a composite facet's pages of 1000 tuples by `after`, as a client
// exporting every combination does: from `after` (empty: the first page) to
// the end, or for at most maxPages pages. One iteration is the whole walk.
// `parallel` runs each request over the search pool, as a server does.
static void BM_CompositeWalkAllPages(benchmark::State& state, std::string_view sources,
                                     std::string_view after, int64_t maxPages, bool parallel) {
  luxir::test::TestReadScope reads;
  int64_t docs = luxir::unit_tests ? LuxirTest::scaleTestWork(200) : nDocs;
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(docs, 10, shape, docsPerSeg);
  CollectionHelper helper;
  if (!helper.indexMatchesShape(docsPerSeg)) buildBenchIndex(helper, docs, docsPerSeg);
  int64_t pages = 0, buckets = 0;
  for (auto _ : state) {
    pages = buckets = 0;
    std::string next(after);
    while (maxPages < 0 || pages < maxPages) {
      std::string json = std::format(R"({{"ops":{{"f":{{"composite_facet":{{"limit":1000,"sources":{}{}}}}}}}}})",
          sources, next.empty() ? "" : std::format(R"(,"after":{})", next));
      auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
      parseQueryRequest(json, req->rawRequest(), req->mr);
      req->collection("main");
      req->execute(parallel);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      const auto& result = *req->responses[0]->proto.ops.at("f")->facetResult();
      if (result.counts.empty()) break;
      pages++;
      buckets += (int64_t)result.counts.size();
      const auto& ids = std::get<api::ColVal>(result.bucket_ids->kind).v;
      next = jsonTuple(ids[ids.size() - 1]);
      if (result.counts.size() < 1000) break;
    }
  }
  state.counters["pages"] = (double)pages;
  state.counters["buckets"] = (double)buckets;
}

// Every page of the 10 x 10K tuple space (about 100 pages), and the first 50
// pages after the middle of the 10 x 1M one, whose full walk is thousands.
LUXIR_BENCHMARK_CAPTURE(BM_CompositeWalkAllPages, u10_u10k_all, R"([{"field":"u10_i"},{"field":"short_u10k_s"}])",
                        "", -1, true);
LUXIR_BENCHMARK_CAPTURE(BM_CompositeWalkAllPages, u10_u10k_all_serial,
                        R"([{"field":"u10_i"},{"field":"short_u10k_s"}])", "", -1, false);
LUXIR_BENCHMARK_CAPTURE(BM_CompositeWalkAllPages, u10_u1m_mid50, R"([{"field":"u10_i"},{"field":"short_u1m_s"}])",
                        R"([5,"5"])", 50, true);

constexpr auto WALK = FacetKeyWalkMode::AUTO;
constexpr auto COUNT = FacetKeyWalkMode::NEVER;
// Default order, for the regression check against the counting route.
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, s_count_desc,      "", "short_u1m_s", "count desc", "", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, s_count_asc,       "", "short_u1m_s", "count asc", "", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, s_key_desc_count,  "", "short_u1m_s", "val desc", "", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, s_key_desc_walk,   "", "short_u1m_s", "val desc", "", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, s_key_first_count, "", "short_u1m_s", "val", "", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, s_key_first_walk,  "", "short_u1m_s", "val", "", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, s_key_mid_count,   "", "short_u1m_s", "val", R"("5")", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, s_key_mid_walk,    "", "short_u1m_s", "val", R"("5")", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, s_key_last_count,  "", "short_u1m_s", "val", R"("999899")", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, s_key_last_walk,   "", "short_u1m_s", "val", R"("999899")", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, midD_s_key_first_count, "sparse_u1k_s:*", "short_u1m_s", "val", "", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, midD_s_key_first_walk,  "sparse_u1k_s:*", "short_u1m_s", "val", "", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, midD_s_key_mid_count,   "sparse_u1k_s:*", "short_u1m_s", "val", R"("5")", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, midD_s_key_mid_walk,    "sparse_u1k_s:*", "short_u1m_s", "val", R"("5")", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, midD_s_key_last_count,  "sparse_u1k_s:*", "short_u1m_s", "val", R"("999899")", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, midD_s_key_last_walk,   "sparse_u1k_s:*", "short_u1m_s", "val", R"("999899")", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, bigD_s_key_mid_count,   "short_u10_s:0", "short_u1m_s", "val", R"("5")", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, bigD_s_key_mid_walk,    "short_u10_s:0", "short_u1m_s", "val", R"("5")", WALK);
// ~10 matching docs: the walk prices itself out and counts.
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, tinyD_s_key_mid_count,  "short_u1m_s:0", "short_u1m_s", "val", R"("5")", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, tinyD_s_key_mid_walk,   "short_u1m_s:0", "short_u1m_s", "val", R"("5")", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, i_key_first_count, "", "u10m_i", "val", "", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, i_key_first_walk,  "", "u10m_i", "val", "", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, i_key_mid_count,   "", "u10m_i", "val", "5000000", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, i_key_mid_walk,    "", "u10m_i", "val", "5000000", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, midD_i_key_mid_count, "sparse_u1k_s:*", "u10m_i", "val", "5000000", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, midD_i_key_mid_walk,  "sparse_u1k_s:*", "u10m_i", "val", "5000000", WALK);
// Composite: a 10 x 1M tuple space and a 10 x 10K one, first and middle pages.
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, comp_u10_u1m_first, "", "", "", "", WALK,
                        R"([{"field":"u10_i"},{"field":"short_u1m_s"}])");
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, comp_u10_u1m_mid,   "", "", "", R"([5,"5"])", WALK,
                        R"([{"field":"u10_i"},{"field":"short_u1m_s"}])");
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, comp_u10_u10k_mid,  "", "", "", R"([5,"5"])", WALK,
                        R"([{"field":"u10_i"},{"field":"short_u10k_s"}])");
LUXIR_BENCHMARK_CAPTURE(BM_FacetPage, midD_comp_u10_u1m_mid, "sparse_u1k_s:*", "", "", R"([5,"5"])", WALK,
                        R"([{"field":"u10_i"},{"field":"short_u1m_s"}])");

// Keys that follow index order (timestamps, sequential ids): each segment
// holds its own key range. seq_s and seq_i (index: match) count up with the
// document, rev_s counts down, over 2M documents in the bench shape, so the
// largest segment holds the lowest seq keys and the highest rev keys. A
// newest-first page (seq desc) and an ascending rev page start in the small
// segments.
static void buildOrderedKeyIndex(CollectionHelper& helper, int64_t docs,
                                 std::span<const int32_t> docsPerSeg) {
  helper.clear();
  SchemaBuilder b;
  auto& seq = b.field("seq_i");
  seq.type = api::FieldDef::FieldClass::INT;
  seq.index = api::FieldDef::IndexMode::MATCH;
  seq.multi = api::FieldDef::MultiMode::SINGLE;
  b.set(helper.collection());
  auto iw = helper.getIndexWriter();
  std::vector<Inverter*> inverters;
  std::vector<int64_t> starts;
  int64_t start = 0;
  for (int32_t segmentDocs : docsPerSeg) {
    inverters.push_back(&iw->obtainInverter());
    starts.push_back(start);
    start += segmentDocs;
  }
  tbb::task_group tg;
  for (size_t seg = 0; seg < docsPerSeg.size(); seg++) {
    tg.run([&, seg]() {
      Inverter& inverter = *inverters[seg];
      auto& id = inverter.getIndexHandler("id");
      auto& seqS = inverter.getIndexHandler("seq_s");
      auto& revS = inverter.getIndexHandler("rev_s");
      auto& seqI = inverter.getIndexHandler("seq_i");
      int64_t doc = starts[seg];
      for (int32_t i = 0; i < docsPerSeg[seg]; i++, doc++) {
        inverter.startDoc();
        id.index(inverter, std::to_string(doc));
        seqS.index(inverter, std::format("{:08}", doc));
        revS.index(inverter, std::format("{:08}", docs - 1 - doc));
        seqI.index(inverter, doc);
        inverter.finishDoc();
      }
      iw->releaseInverter(inverter, true);
    });
  }
  tg.wait();
  helper.commit();
}

static void BM_FacetPageOrdered(benchmark::State& state, std::string_view field,
                                std::string_view sort, std::string_view after,
                                FacetKeyWalkMode walk) {
  luxir::test::TestReadScope reads;
  int64_t docs = luxir::unit_tests ? LuxirTest::scaleTestWork(200) : 2'000'000;
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(docs, 10, shape, docsPerSeg);
  CollectionHelper helper("facet_ordered_bm");
  if (!helper.indexMatchesShape(docsPerSeg)) buildOrderedKeyIndex(helper, docs, docsPerSeg);
  SearchOverridesGuard guard(forcedFacetKeyWalk);
  forcedFacetKeyWalk = walk;
  std::string json = std::format(
      R"({{"ops":{{"f":{{"field_facet":{{"field":"{}","limit":100,"sort":["{}"]{}}}}}}}}})", field, sort,
      after.empty() ? "" : std::format(R"(,"after":{})", after));
  int64_t buckets = 0;
  size_t peak = 0;
  for (auto _ : state) {
    auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("facet_ordered_bm");
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto& counts = req->responses[0]->proto.ops.at("f")->facetResult()->counts;
    buckets = (int64_t)counts.size();
    peak = req->memoryTracker.peak();
    benchmark::DoNotOptimize(counts.data());
  }
  state.counters["buckets"] = (double)buckets;
  state.counters["mem_peak"] = (double)peak;
}

LUXIR_BENCHMARK_CAPTURE(BM_FacetPageOrdered, seq_s_desc_first_walk,  "seq_s", "val desc", "", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPageOrdered, seq_s_desc_first_count, "seq_s", "val desc", "", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPageOrdered, seq_s_desc_mid_walk,    "seq_s", "val desc", R"("01000000")", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPageOrdered, seq_s_desc_mid_count,   "seq_s", "val desc", R"("01000000")", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPageOrdered, seq_s_asc_first_walk,   "seq_s", "val", "", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPageOrdered, rev_s_asc_first_walk,   "rev_s", "val", "", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPageOrdered, rev_s_asc_first_count,  "rev_s", "val", "", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPageOrdered, seq_i_desc_first_walk,  "seq_i", "val desc", "", WALK);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPageOrdered, seq_i_desc_first_count, "seq_i", "val desc", "", COUNT);
LUXIR_BENCHMARK_CAPTURE(BM_FacetPageOrdered, seq_i_desc_mid_walk,    "seq_i", "val desc", "1000000", WALK);

LUXIR_BENCHMARK_CAPTURE(BM_RangeFacet, points,      nDocs, shape, false);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacet, forced_walk, nDocs, shape, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacet, forced_doc_walk, nDocs, shape, true, false);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacet, own_range,   nDocs, shape, false, true, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacet, own_range_walk, nDocs, shape, true, true, true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, hour_all_zones,        nDocs, shape, false, DateFacet::HOUR,       true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, hour_all_walk,         nDocs, shape, false, DateFacet::HOUR,       false);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, hour_filt_zones,       nDocs, shape, true,  DateFacet::HOUR,       true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, hour_filt_walk,        nDocs, shape, true,  DateFacet::HOUR,       false);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, month_all_zones,       nDocs, shape, false, DateFacet::MONTH,      true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, month_all_walk,        nDocs, shape, false, DateFacet::MONTH,      false);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, month_filt_zones,      nDocs, shape, true,  DateFacet::MONTH,      true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, month_filt_walk,       nDocs, shape, true,  DateFacet::MONTH,      false);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, hour_filt_sub_zones,   nDocs, shape, true,  DateFacet::HOUR_SUB,   true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, hour_filt_sub_walk,    nDocs, shape, true,  DateFacet::HOUR_SUB,   false);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, data_hour_all_zones,   nDocs, shape, false, DateFacet::DATA_HOUR,  true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, data_hour_all_walk,    nDocs, shape, false, DateFacet::DATA_HOUR,  false);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, data_hour_filt_zones,  nDocs, shape, true,  DateFacet::DATA_HOUR,  true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, data_hour_filt_walk,   nDocs, shape, true,  DateFacet::DATA_HOUR,  false);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, data_month_all_zones,  nDocs, shape, false, DateFacet::DATA_MONTH, true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, data_month_all_walk,   nDocs, shape, false, DateFacet::DATA_MONTH, false);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, data_month_filt_zones, nDocs, shape, true,  DateFacet::DATA_MONTH, true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistogram, data_month_filt_walk,  nDocs, shape, true,  DateFacet::DATA_MONTH, false);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistShuffled, ny_day_zones,  nDocs, shape, "America/New_York", true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistShuffled, ny_day_walk,   nDocs, shape, "America/New_York", false);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistShuffled, utc_day_zones, nDocs, shape, "UTC", true);
LUXIR_BENCHMARK_CAPTURE(BM_DateHistShuffled, utc_day_walk,  nDocs, shape, "UTC", false);
LUXIR_BENCHMARK_CAPTURE(BM_CompositeDate, ordered_utc_day,   nDocs, shape, false, R"("gap":86400000,"time_zone":"UTC")");
LUXIR_BENCHMARK_CAPTURE(BM_CompositeDate, ordered_ny_day,    nDocs, shape, false, R"("gap":86400000,"time_zone":"America/New_York")");
LUXIR_BENCHMARK_CAPTURE(BM_CompositeDate, ordered_ny_month,  nDocs, shape, false,
                        R"("calendar_gap":{"n":1,"unit":"month"},"time_zone":"America/New_York")");
LUXIR_BENCHMARK_CAPTURE(BM_CompositeDate, shuffled_utc_day,  nDocs, shape, true, R"("gap":86400000,"time_zone":"UTC")");
LUXIR_BENCHMARK_CAPTURE(BM_CompositeDate, shuffled_ny_day,   nDocs, shape, true, R"("gap":86400000,"time_zone":"America/New_York")");
LUXIR_BENCHMARK_CAPTURE(BM_CompositeDate, shuffled_ny_month, nDocs, shape, true,
                        R"("calendar_gap":{"n":1,"unit":"month"},"time_zone":"America/New_York")");
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, unfiltered_int, nDocs, shape, RangeDataBenchMode::INT);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, unfiltered_int_walk, nDocs, shape, RangeDataBenchMode::INT, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, unfiltered_date, nDocs, shape, RangeDataBenchMode::DATE);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, unfiltered_date_walk, nDocs, shape, RangeDataBenchMode::DATE, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, iana_hourly, nDocs, shape, RangeDataBenchMode::IANA);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, iana_hourly_walk, nDocs, shape, RangeDataBenchMode::IANA, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, iana_hourly_17m, nDocs, shape, RangeDataBenchMode::IANA_SHIFTED);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, iana_hourly_17m_walk, nDocs, shape, RangeDataBenchMode::IANA_SHIFTED, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, iana_daily, nDocs, shape, RangeDataBenchMode::IANA_DAILY);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, iana_daily_walk, nDocs, shape, RangeDataBenchMode::IANA_DAILY, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, iana_daily_6h, nDocs, shape, RangeDataBenchMode::IANA_DAILY_6H);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, iana_daily_6h_walk, nDocs, shape, RangeDataBenchMode::IANA_DAILY_6H, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, calendar_day, nDocs, shape, RangeDataBenchMode::CALENDAR_DAY);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, calendar_day_walk, nDocs, shape, RangeDataBenchMode::CALENDAR_DAY, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, explicit_iana_hourly_walk, nDocs, shape, RangeDataBenchMode::IANA, true, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, explicit_iana_hourly_17m_walk, nDocs, shape, RangeDataBenchMode::IANA_SHIFTED, true, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, explicit_iana_daily_walk, nDocs, shape, RangeDataBenchMode::IANA_DAILY, true, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, explicit_calendar_day_walk, nDocs, shape, RangeDataBenchMode::CALENDAR_DAY, true, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, shuffled_iana_hourly_walk, nDocs, shape, RangeDataBenchMode::IANA, true, false, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, shuffled_iana_hourly_17m_walk, nDocs, shape, RangeDataBenchMode::IANA_SHIFTED, true, false, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, shuffled_iana_daily_walk, nDocs, shape, RangeDataBenchMode::IANA_DAILY, true, false, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, shuffled_calendar_day_walk, nDocs, shape, RangeDataBenchMode::CALENDAR_DAY, true, false, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, narrow_retention, nDocs, shape, RangeDataBenchMode::NARROW);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, distinct_int, nDocs, shape, RangeDataBenchMode::DISTINCT);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, distinct_int_parallel, nDocs, shape, RangeDataBenchMode::DISTINCT, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, distinct_wide, nDocs, shape, RangeDataBenchMode::DISTINCT_WIDE);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, distinct_wide_parallel, nDocs, shape, RangeDataBenchMode::DISTINCT_WIDE, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, distinct_drop, nDocs, shape, RangeDataBenchMode::DISTINCT_DROP);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, distinct_drop_parallel, nDocs, shape, RangeDataBenchMode::DISTINCT_DROP, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_RangeFacetData, nested_retention, nDocs, shape, RangeDataBenchMode::NESTED);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, bucket_domain,
                        AggregateFacetBenchMode::BUCKET_DOMAIN, 10);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, inline_sort_10,
                        AggregateFacetBenchMode::INLINE_SORT, 10);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, inline_sort_1k,
                        AggregateFacetBenchMode::INLINE_SORT, 1000);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, inline_sort_10k,
                        AggregateFacetBenchMode::INLINE_SORT, 10'000);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, inline_sort_dense_10,
                        AggregateFacetBenchMode::INLINE_SORT_DENSE, 10);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, inline_sort_dense_1k,
                        AggregateFacetBenchMode::INLINE_SORT_DENSE, 1000);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, inline_sort_dense_10k,
                        AggregateFacetBenchMode::INLINE_SORT_DENSE, 10'000);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, inline_sort_sparse_10,
                        AggregateFacetBenchMode::INLINE_SORT_SPARSE, 10);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, inline_sort_sparse_1k,
                        AggregateFacetBenchMode::INLINE_SORT_SPARSE, 1000);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, inline_sort_sparse_10k,
                        AggregateFacetBenchMode::INLINE_SORT_SPARSE, 10'000);
LUXIR_BENCHMARK_CAPTURE(BM_AggregateFacet, inline_sort_generic,
                        AggregateFacetBenchMode::INLINE_SORT_GENERIC, 10'000);

// Folds per-segment int facet counts the way concurrent segment tasks pair
// them up: balanced merges of equal-size hash tables of distinct keys (a
// near-unique field, 16 segments). Iterating one table into another that
// grows during the loop used to build long probe runs here.
static void BM_IntFacetCountMerge(benchmark::State& state) {
  using Data = IntFacetReq::MergeableIntFacet;
  constexpr size_t SEGMENTS = 16;
  int64_t perSegment = luxir::unit_tests ? 2000 : state.range(0);
  int64_t entries = 0;
  for (auto _ : state) {
    state.PauseTiming();
    std::vector<std::unique_ptr<Data>> parts;
    SplitMix64 rnd(17);
    for (size_t s = 0; s < SEGMENTS; s++) {
      auto& counts = parts.emplace_back(std::make_unique<Data>())->counts.emplace<Data::IntHash>();
      for (int64_t i = 0; i < perSegment; i++) counts[(int64_t)rnd()] += 1;
    }
    state.ResumeTiming();
    while (parts.size() > 1) {
      std::vector<std::unique_ptr<Data>> next;
      for (size_t i = 0; i + 1 < parts.size(); i += 2) {
        Data* kept = Data::merge(parts[i].get(), parts[i + 1].get());
        next.push_back(std::move(kept == parts[i].get() ? parts[i] : parts[i + 1]));
      }
      parts = std::move(next);
    }
    entries = (int64_t)std::get<Data::IntHash>(parts[0]->counts).size();
    benchmark::DoNotOptimize(entries);
  }
  state.counters["entries"] = (double)entries;
}
LUXIR_BENCHMARK(BM_IntFacetCountMerge)->Arg(75'000)->Unit(benchmark::kMillisecond);

// Field facets over columns of two values, in one segment or ten ("seg10"):
// boolean flags by density, order and index mode, a two-valued int whose values
// are far apart, and ints of 10 and a million values. Domains are terms
// matching that percent of the documents; "del100" is no filter over a segment
// with one document in 100 deleted.
namespace {

struct FlagField {
  std::string name;
  int permille = 0;       // true values per thousand; 0 for the int fields
  bool clustered = false; // runs of 1000 documents
  int64_t values = 2;
  int64_t step = 1;
};

constexpr std::array<std::string_view, 3> FLAG_INDEXES{"none", "range", "match"};
constexpr std::array<int, 5> FLAG_DOMAINS{1, 4, 10, 50, 90};

const std::vector<FlagField>& flagFields() {
  static const std::vector<FlagField> fields = [] {
    std::vector<FlagField> result;
    for (std::string_view index : FLAG_INDEXES) {
      for (int permille : {10, 100, 500}) {
        for (bool clustered : {false, true}) {
          result.push_back({fmt::format("{}{}_{}", clustered ? "clustered" : "shuffled",
                                        permille / 10, index), permille, clustered});
        }
      }
      if (index != "range") {
        result.push_back({fmt::format("apart_{}", index), 0, false, 2, 86'400'000});
        result.push_back({fmt::format("int10_{}", index), 0, false, 10});
      }
    }
    result.push_back({"wide_none", 0, false, 1'000'000});
    return result;
  }();
  return fields;
}

void buildFlagFacetIndex(CollectionHelper& helper, int32_t docs, int32_t segments,
                         int32_t deleteEvery) {
  helper.clear();
  helper.getIndexWriter()->setMergeFactor(1000);
  SchemaBuilder schema;
  using Def = api::FieldDef;
  for (const auto& field : flagFields()) {
    auto& def = schema.field(field.name);
    def.type = field.permille ? Def::FieldClass::BOOLEAN : Def::FieldClass::INT;
    def.index = field.name.ends_with("_range") ? Def::IndexMode::RANGE
        : field.name.ends_with("_match") ? Def::IndexMode::MATCH : Def::IndexMode::NONE;
    def.multi = Def::MultiMode::SINGLE;
    def.column = true;
  }
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  SplitMix64 rng(0xf1a6);
  std::vector<bool> run(flagFields().size());
  std::string text;
  std::vector<std::string> deleted;
  for (int32_t segment = 0, doc = 0; segment < segments; segment++) {
    auto& inverter = writer->obtainInverter();
    auto& id = inverter.getIndexHandler("id");
    auto& body = inverter.getIndexHandler("body_w");
    std::vector<Inverter::InputHandler*> handlers;
    for (const auto& field : flagFields()) handlers.push_back(&inverter.getIndexHandler(field.name));
    for (; doc < docs / segments * (segment + 1); doc++) {
      inverter.startDoc();
      std::string key = std::to_string(doc);
      if (deleteEvery && doc % deleteEvery == 7) deleted.push_back(key);
      id.index(inverter, key);
      text = "all";
      for (int percent : FLAG_DOMAINS) {
        if (rng.rint(100) < percent) text += fmt::format(" d{}", percent);
      }
      body.index(inverter, text);
      for (size_t f = 0; f < handlers.size(); f++) {
        const auto& field = flagFields()[f];
        if (field.permille == 0) {
          handlers[f]->index(inverter, (int64_t)rng.rint(field.values) * field.step);
          continue;
        }
        if (!field.clustered || doc % 1000 == 0) run[f] = rng.rint(1000) < field.permille;
        handlers[f]->index(inverter, coerce::scalarVal((bool)run[f]));
      }
      inverter.finishDoc();
    }
    writer->releaseInverter(inverter, true);
    helper.commit();
  }
  if (deleteEvery) {
    ASSERT_TRUE(helper.deleteByIds(std::span<const std::string>(deleted), UpdateMessage::COMMIT).success);
  }
}

// domain: percent, 0 for none. sum: sum(field) instead of its facet.
void flagFacetBench(benchmark::State& state, std::string field, int domain, int32_t segments,
                    int32_t deleteEvery, FieldFacetStrategy strategy, bool sum) {
  luxir::test::TestReadScope reads;
  int32_t docs = unit_tests ? 5000 : 1'000'000;
  std::string collection = fmt::format("facet_flag{}{}_bm", segments,
                                       deleteEvery ? fmt::format("_del{}", deleteEvery) : "");
  CollectionHelper helper(collection);
  std::vector<int32_t> shape((size_t)segments, docs / segments);
  if (!helper.indexMatchesShape(shape)) buildFlagFacetIndex(helper, docs, segments, deleteEvery);
  SearchOverridesGuard guard(forcedFieldFacetStrategy);
  forcedFieldFacetStrategy = strategy;
  int64_t fingerprint = -1;
  for (auto _ : state) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    int64_t current = 0;
    if (domain == 0 && !sum) {
      req->facet("f", field).limit(10);
    } else {
      auto& top = req->topDocs("q").limit(0);
      if (domain == 0) top.allQuery();
      else top.matchQuery("body_w", fmt::format("d{}", domain));
      if (sum) top.sum("f", field);
      else top.facet("f", field).limit(10);
    }
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto& ops = domain == 0 && !sum ? req->responses[0]->proto.ops : req->docList("q")->ops;
    if (sum) current = std::get<int64_t>(ops.at("f")->kind);
    else for (auto count : ops.at("f")->facetResult()->counts) current = current * 31 + count;
    benchmark::DoNotOptimize(current);
    if (fingerprint != -1) { ASSERT_EQ(fingerprint, current); }
    fingerprint = current;
  }
  state.counters["fp"] = (double)fingerprint;
}

[[maybe_unused]] bool flagFacetsRegistered = [] {
  auto add = [](const std::string& field, int domain, int32_t deleteEvery, FieldFacetStrategy strategy,
                std::string_view suffix, bool sum = false, int32_t segments = 1) {
    std::string where = deleteEvery ? fmt::format("del{}", deleteEvery)
        : domain == 0 ? "all" : fmt::format("d{}", domain);
    std::string name = fmt::format("BM_FlagFacet/{}/{}{}{}", field, where, sum ? "/sum" : "",
                                   segments > 1 ? fmt::format("/seg{}", segments) : suffix);
    benchmark::RegisterBenchmark(name.c_str(), [=](benchmark::State& state) {
      flagFacetBench(state, field, domain, segments, deleteEvery, strategy, sum);
    })->UseRealTime()->Unit(benchmark::kMicrosecond);
  };
  for (const auto& field : flagFields()) {
    for (int domain : {0, 1, 4, 10, 50, 90}) add(field.name, domain, 0, FieldFacetStrategy::AUTO, "");
    add(field.name, 0, 100, FieldFacetStrategy::AUTO, "");
    if (field.permille == 100 || field.permille == 0) {
      for (int domain : {0, 10}) add(field.name, domain, 0, FieldFacetStrategy::AUTO, "", false, 10);
    }
    if (field.name.starts_with("shuffled") && field.name.ends_with("_none")) {
      for (int domain : {10, 50}) add(field.name, domain, 0, FieldFacetStrategy::AUTO, "", true);
    }
    if (!field.name.ends_with("_match") || field.clustered) continue;
    for (int domain : {0, 10, 50, 90}) {
      add(field.name, domain, 0, FieldFacetStrategy::COLUMN_DOMAIN, "/column");
      add(field.name, domain, 0, FieldFacetStrategy::COLUMN_COMPLEMENT, "/complement");
      add(field.name, domain, 0, FieldFacetStrategy::TERM_DRIVEN, "/term");
    }
    for (int32_t every : {100, 1000, 10'000}) {
      if (every != 100) {
        if (field.permille != 100 && field.step == 1) continue;
        add(field.name, 0, every, FieldFacetStrategy::AUTO, "");
      }
      add(field.name, 0, every, FieldFacetStrategy::COLUMN_DOMAIN, "/column");
      add(field.name, 0, every, FieldFacetStrategy::COLUMN_COMPLEMENT, "/complement");
      add(field.name, 0, every, FieldFacetStrategy::TERM_DRIVEN, "/term");
    }
  }
  return true;
}();

} // namespace
