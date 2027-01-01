// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <random>
#include <ranges>
#include <span>
#include <vector>

#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/LuxirTest.h"
#include "test/NumericCorpora.h"
#include "test/TestIndex.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

struct RangeRun {
  std::vector<int32_t> pruned;
  std::vector<int32_t> fullScan;
  std::vector<int32_t> sparseVerify;
  std::vector<int32_t> bulk;
  std::vector<int32_t> zoneMap;
  int64_t count = -1;
  int64_t cost = -1;
  bool zoneBulkAvailable = false;
  Query::MatchState matchState = Query::MatchState::UNKNOWN;
};

std::vector<int32_t> collect(Query::Scorer* scorer) {
  std::vector<int32_t> docs;
  if (scorer == nullptr) return docs;
  for (int32_t doc = scorer->next(); doc != PostingsReader::END;
       doc = scorer->next()) {
    docs.push_back(doc);
  }
  return docs;
}

RangeRun runQuery(IndexReader& reader, NumericPredicateQuery& query) {
  MemPool pool;
  Query::Context context(pool, reader);
  auto* weight = static_cast<NumericPredicateQuery::Weight*>(
      query.createWeight(context, 0));
  auto& segment = reader.segments()[0];

  RangeRun run;
  run.fullScan = collect(weight->createFullScanScorerForTests(pool, segment));
  run.pruned = collect(weight->createScorer(pool, segment));
  run.zoneMap = collect(weight->createZoneMapScorerForTests(pool, segment));

  auto* sparseSupplier = weight->scorerSupplier(pool, segment);
  if (sparseSupplier != nullptr) {
    run.cost = sparseSupplier->cost();
    run.zoneBulkAvailable = sparseSupplier->bulkScorer(pool) != nullptr;
    auto* sparsePlan = resolveScorerPlanForTests(pool, *sparseSupplier, 0);
    auto* sparse = sparsePlan->build(pool);
    run.matchState = sparsePlan->shape().matchState;
    // A segment proven empty needs no verification phase, nor does one whose
    // column the range covers: it matches the documents with a value.
    const auto* bounds = segment.postingsReader().fieldInfo(query.getField())->scalarBounds();
    if (run.matchState != Query::MatchState::EMPTY && !query.covers(bounds->min, bounds->max)) {
      EXPECT_EQ(Query::ReportedTwoPhase::YES,
                sparsePlan->shape().reportedTwoPhase);
    }
    run.sparseVerify = collect(sparse);
  }

  auto materialized = QueryPrep::materialize(*weight, nullptr, segment, nullptr);
  for (int32_t doc = 0; doc < segment.maxDoc(); doc++) {
    if (materialized->get(doc)) run.bulk.push_back(doc);
  }
  auto count = QueryPrep::supplierCount(sparseSupplier);
  EXPECT_TRUE(count.has_value());
  run.count = count.value_or(-1);
  return run;
}

RangeRun runRange(IndexReader& reader, std::string_view field,
                  int64_t lo, int64_t hi) {
  NumericPredicateQuery query(field, lo, hi);
  return runQuery(reader, query);
}

std::vector<int32_t> oracle(const std::vector<std::vector<int64_t>>& values,
                            int64_t lo, int64_t hi) {
  std::vector<int32_t> docs;
  for (int32_t doc = 0; doc < (int32_t)values.size(); doc++) {
    if (std::ranges::any_of(values[(size_t)doc], [=](int64_t value) {
          return lo <= value && value <= hi;
        })) {
      docs.push_back(doc);
    }
  }
  return docs;
}

std::vector<int32_t> collectDocSet(DocSet* set, int32_t maxDoc) {
  std::vector<int32_t> docs;
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    if (set->get(doc)) docs.push_back(doc);
  }
  return docs;
}

std::vector<int32_t> intersectDomain(const std::vector<int32_t>& docs,
                                     DocSet& domain, int32_t minDoc = 0) {
  std::vector<int32_t> intersection;
  for (int32_t doc : docs) {
    if (doc >= minDoc && domain.get(doc)) intersection.push_back(doc);
  }
  return intersection;
}

void expectRun(const RangeRun& run, const std::vector<int32_t>& expected) {
  EXPECT_EQ(run.fullScan, expected);
  EXPECT_EQ(run.pruned, expected);
  EXPECT_EQ(run.sparseVerify, expected);
  EXPECT_EQ(run.bulk, expected);
  EXPECT_EQ(run.zoneMap, expected);
  EXPECT_EQ(run.count, (int64_t)expected.size());
}

} // namespace

class NumericRangeZoneMapTest : public LuxirTest {};

TEST_F(NumericRangeZoneMapTest, randomizedMultiBlockOracleAndCount) {
  constexpr int32_t N = 33'000;
  constexpr int64_t MULTI_BLOCK = IntColReader::BLOCK_SIZE;

  std::vector<std::vector<int64_t>> dense((size_t)N);
  std::vector<std::vector<int64_t>> optional((size_t)N);
  std::vector<std::vector<int64_t>> multi((size_t)N);
  std::vector<std::vector<int64_t>> floats((size_t)N);
  std::vector<std::vector<int64_t>> doubles((size_t)N);
  std::vector<std::vector<int64_t>> dates((size_t)N);
  std::vector<std::vector<int64_t>> extremeGcd((size_t)N);

  int64_t nextMultiRank = 0;
  int32_t spanningDoc = -1;
  for (int32_t doc = 0; doc < N; doc++) {
    dense[(size_t)doc].push_back(-120'000 + (int64_t)doc * 6);
    if (doc % 4 != 0) {
      optional[(size_t)doc].push_back(-90'000 + (int64_t)doc * 10);
    }

    int32_t length = doc % 17 == 0 ? 0 : 5;
    if (nextMultiRank < MULTI_BLOCK
        && nextMultiRank + length == MULTI_BLOCK) {
      length++;
    }
    int64_t start = nextMultiRank;
    for (int32_t i = 0; i < length; i++) {
      multi[(size_t)doc].push_back(-300'000 + nextMultiRank * 2);
      nextMultiRank++;
    }
    if (start < MULTI_BLOCK && nextMultiRank > MULTI_BLOCK) spanningDoc = doc;

    int64_t numeric = (int64_t)doc - N / 2;
    floats[(size_t)doc].push_back((int64_t)floatToSortableInt32((float)numeric));
    doubles[(size_t)doc].push_back(doubleToSortableInt64((double)numeric));
    dates[(size_t)doc].push_back(946684800000LL + (int64_t)doc * 60'000);
    extremeGcd[(size_t)doc].push_back((doc & 1)
        ? std::numeric_limits<int64_t>::max()
        : std::numeric_limits<int64_t>::min());
  }
  ASSERT_GE(spanningDoc, 0);
  ASSERT_GT(nextMultiRank, 2 * MULTI_BLOCK);

  TestIndex index;
  Inverter& inverter = index.getInverter();
  auto& denseHandler = inverter.getIndexHandler("dense_i");
  auto& optionalHandler = inverter.getIndexHandler("optional_i");
  auto& multiHandler = inverter.getIndexHandler("multi_is");
  auto& floatHandler = inverter.getIndexHandler("zone_f");
  auto& doubleHandler = inverter.getIndexHandler("zone_d");
  auto& dateHandler = inverter.getIndexHandler("zone_dt");
  auto& extremeGcdHandler = inverter.getIndexHandler("extreme_gcd_i");

  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    denseHandler.index(inverter, dense[(size_t)doc][0]);
    if (!optional[(size_t)doc].empty()) {
      optionalHandler.index(inverter, optional[(size_t)doc][0]);
    }
    multiHandler.index(inverter, std::span<const int64_t>(multi[(size_t)doc]));
    floatHandler.index(inverter, (int64_t)doc - N / 2);
    doubleHandler.index(inverter, (int64_t)doc - N / 2);
    dateHandler.index(inverter, dates[(size_t)doc][0]);
    extremeGcdHandler.index(inverter, extremeGcd[(size_t)doc][0]);
    inverter.finishDoc();
  }
  index.flush();
  index.initReader();
  ASSERT_EQ(index.reader->segments().size(), 1);

  const std::array<std::pair<int64_t, int64_t>, 7> intRanges = {{
      {1, 0},
      {-500'000, -400'000},
      {-120'000, -119'800},
      {-75'000, -60'000},
      {-30'000, 30'000},
      {-500'000, 500'000},
      {std::numeric_limits<int64_t>::min(),
       std::numeric_limits<int64_t>::max()},
  }};

  for (auto [lo, hi] : intRanges) {
    expectRun(runRange(*index.reader, "dense_i", lo, hi),
              oracle(dense, lo, hi));
    expectRun(runRange(*index.reader, "optional_i", lo, hi),
              oracle(optional, lo, hi));
    expectRun(runRange(*index.reader, "multi_is", lo, hi),
              oracle(multi, lo, hi));
  }

  // Random bound pairs exercise residual comparisons in crossing blocks.
  SplitMix64 rng(0x5a17e123);
  int32_t randomRanges = (int32_t)scaleTestWork(4);
  for (int32_t i = 0; i < randomRanges; i++) {
    int64_t a = -150'000 + (int64_t)rng.rint(350'000);
    int64_t b = -150'000 + (int64_t)rng.rint(350'000);
    int64_t lo = std::min(a, b);
    int64_t hi = std::max(a, b);
    expectRun(runRange(*index.reader, "dense_i", lo, hi),
              oracle(dense, lo, hi));
    expectRun(runRange(*index.reader, "optional_i", lo, hi),
              oracle(optional, lo, hi));
    expectRun(runRange(*index.reader, "multi_is", lo, hi),
              oracle(multi, lo, hi));
  }

  // The first value block ends in the middle of spanningDoc. Accepting that
  // whole block must emit the owner once even though its final values are in
  // the next OUTSIDE block.
  int64_t firstBlockMax = -300'000 + (MULTI_BLOCK - 1) * 2;
  auto insideBlockExpected = oracle(multi, std::numeric_limits<int64_t>::min(),
                                    firstBlockMax);
  auto insideBlockRun = runRange(*index.reader, "multi_is",
                                 std::numeric_limits<int64_t>::min(),
                                 firstBlockMax);
  expectRun(insideBlockRun, insideBlockExpected);
  EXPECT_EQ(std::count(insideBlockRun.pruned.begin(), insideBlockRun.pruned.end(),
                       spanningDoc), 1);

  struct TypedCase {
    std::string_view field;
    const std::vector<std::vector<int64_t>>* values;
    int64_t lo;
    int64_t hi;
  };
  std::array<TypedCase, 3> typed = {{
      {"zone_f", &floats, (int64_t)floatToSortableInt32(-1000.0f),
       (int64_t)floatToSortableInt32(1000.0f)},
      {"zone_d", &doubles, doubleToSortableInt64(-1000.0),
       doubleToSortableInt64(1000.0)},
      {"zone_dt", &dates, dates[5000][0], dates[20'000][0]},
  }};
  for (const auto& test : typed) {
    expectRun(runRange(*index.reader, test.field, test.lo, test.hi),
              oracle(*test.values, test.lo, test.hi));
  }

  // Each block contains only INT64_MIN/MAX. Its unsigned delta and gcd are
  // UINT64_MAX, so it stays compressed to one residual bit while exercising
  // saturating bound inversion across the complete signed domain.
  for (int64_t endpoint : {std::numeric_limits<int64_t>::min(),
                           std::numeric_limits<int64_t>::max()}) {
    expectRun(runRange(*index.reader, "extreme_gcd_i", endpoint, endpoint),
              oracle(extremeGcd, endpoint, endpoint));
  }

  // Ranges strictly between lattice points cross a leaf's zone but hold no
  // representable value. Execution still settles the blocks OUTSIDE; cheap
  // supplier estimates need not discover their residual lattice gaps.
  for (auto [field, values, lo, hi] : std::array<std::tuple<std::string_view,
           const std::vector<std::vector<int64_t>>*, int64_t, int64_t>, 2>{{
           {"dense_i", &dense, -119'999, -119'995},
           {"extreme_gcd_i", &extremeGcd, std::numeric_limits<int64_t>::min() + 1,
            std::numeric_limits<int64_t>::max() - 1}}}) {
    auto run = runRange(*index.reader, field, lo, hi);
    expectRun(run, oracle(*values, lo, hi));
    EXPECT_NE(Query::MatchState::NONEMPTY, run.matchState) << field;
  }

  // A selective correlated range must advertise its selective estimate.
  auto selective = runRange(*index.reader, "dense_i", -120'000, -119'800);
  EXPECT_GT(selective.cost, 0);
  EXPECT_LT(selective.cost, N);
}

// The scan of one value per document tests decoded values in groups, also from
// the middle of a decoded block and up to a bound inside of one.
TEST_F(NumericRangeZoneMapTest, scanOfARangeMatchesValues) {
  constexpr int32_t N = 5003;
  std::mt19937 random(271828);
  std::vector<int64_t> values((size_t)N);
  TestIndex index;
  TestField field(index, "scan_i");
  field.startIndexing();
  for (int32_t doc = 0; doc < N; doc++) field.add(doc, values[(size_t)doc] = (int64_t)(random() % 1000) - 500);
  index.flush();
  index.initReader();
  MemPool pool;
  Query::Context context(pool, *index.reader);
  for (auto [lo, hi] : {std::pair{-500, 400}, {0, 20}, {7, 7}, {-100, 100}, {250, 260}}) {
    SCOPED_TRACE(std::format("[{}, {}]", lo, hi));
    NumericPredicateQuery query("scan_i", lo, hi);
    auto* weight = static_cast<NumericPredicateQuery::Weight*>(query.createWeight(context, 0));
    auto scorer = [&] { return weight->createFullScanScorerForTests(pool, index.reader->segments()[0]); };
    auto firstFrom = [&](int32_t doc) {
      while (doc < N && (values[(size_t)doc] < lo || values[(size_t)doc] > hi)) doc++;
      return doc < N ? doc : PostingsReader::END;
    };
    auto *stepped = scorer(), *advanced = scorer(), *bounded = scorer(), *filled = scorer();
    for (int32_t doc = -1; doc != PostingsReader::END;) {
      doc = firstFrom(doc + 1);
      ASSERT_EQ(doc, stepped->next());
    }
    EXPECT_EQ(PostingsReader::END, stepped->next());
    for (int32_t doc = 0; doc < N; doc = advanced->docId() == PostingsReader::END ? N
             : std::max(doc, advanced->docId()) + 1 + (int32_t)(random() % 300)) {
      ASSERT_EQ(firstFrom(doc), advanced->advance(doc));
    }
    for (int32_t min = 0, max; min < N; min = max) {
      max = std::min(N, min + 1 + (int32_t)(random() % 300));
      int32_t first = firstFrom(min), found = bounded->advanceWindow(min, max);
      ASSERT_EQ(std::min(first, max), std::min(found, max));
      std::vector<uint64_t> words((size_t)(max - min + 63) / 64);
      filled->fillWindowBits(words, min, max);
      for (int32_t doc = min; doc < max; doc++) {
        ASSERT_EQ(firstFrom(doc) == doc, (words[(size_t)(doc - min) / 64] >> ((doc - min) & 63)) & 1) << doc;
      }
    }
  }
}

TEST_F(NumericRangeZoneMapTest, deletedOnlyMatchesKeepScorerPresent) {
  constexpr int32_t N = 2 * IntColReader::BLOCK_SIZE;
  CollectionHelper helper;
  std::vector<Doc> docs;
  docs.reserve(N);
  for (int32_t doc = 0; doc < N; doc++) {
    int64_t value = doc == 0 ? 10
        : doc < (int32_t)IntColReader::BLOCK_SIZE ? 20 : 30;
    docs.push_back(flatdoc(
        "id", "deleted_range_" + std::to_string(doc),
        "deleted_only_i", value));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById(
      "deleted_range_0", UpdateMessage::COMMIT).success);

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  MemPool pool;
  Query::Context context(pool, *reader);
  NumericPredicateQuery query("deleted_only_i", 10, 10);
  auto* weight = static_cast<NumericPredicateQuery::Weight*>(
      query.createWeight(context, 0));
  auto* supplier = weight->scorerSupplier(pool, reader->segments()[0]);
  ASSERT_NE(nullptr, supplier);
  Query::PlanContext buildContext;
  buildContext.demand = Query::Demand::fromLeadCost(
      std::numeric_limits<int64_t>::max());
  EXPECT_EQ(Query::MatchState::UNKNOWN,
            supplier->describeScorer(buildContext).matchState);
  Query::Scorer* scorer = supplier->resolve(pool, buildContext)->build(pool);
  ASSERT_NE(nullptr, scorer);
  EXPECT_NE(nullptr,
            dynamic_cast<NumericPredicateQuery::ZoneMapScorer*>(scorer));
  EXPECT_EQ((std::vector<int32_t>{0}), collect(scorer));

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& topDocs = req->topDocs("q").countLimit().limit(0);
  topDocs.rawQuery() = qb::range(
      topDocs.mr(), "deleted_only_i", qb::valI64(topDocs.mr(), 10),
      nullptr, qb::valI64(topDocs.mr(), 10), nullptr);
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(0, req->getMatchCount("q"));
}

TEST_F(NumericRangeZoneMapTest, countDeclinesDeletedSegment) {
  TestIndex index;
  TestField field(index, "deleted_i");
  field.startIndexing();
  field.add(0, 10);
  field.add(1, 20);
  index.deleteDoc(0);
  index.flush();
  index.initReader();

  MemPool pool;
  Query::Context context(pool, *index.reader);
  NumericPredicateQuery query("deleted_i", 0, 100);
  auto* weight = query.createWeight(context, 0);
  ASSERT_NE(index.reader->segments()[0].liveDocs(), nullptr);
  EXPECT_EQ(countForTests(weight, index.reader->segments()[0]), -1);
}

TEST_F(NumericRangeZoneMapTest, windowFilterFillAndProbeUseZoneMapScorer) {
  const int32_t nDocs = 2 * IntColReader::BLOCK_SIZE + 257;
  TestIndex index;
  Inverter& inverter = index.getInverter();
  auto& field = inverter.getIndexHandler("window_i");
  for (int32_t doc = 0; doc < nDocs; doc++) {
    inverter.startDoc();
    field.index(inverter, doc / IntColReader::BLOCK_SIZE);
    inverter.finishDoc();
  }
  index.flush();
  index.initReader();

  // Scorers classify blocks lazily, so the query and context must outlive them.
  NumericPredicateQuery query("window_i", 1, 1);
  auto makeFilter = [&](MemPool& pool, Query::Context& context) {
    auto* weight = static_cast<NumericPredicateQuery::Weight*>(
        query.createWeight(context, 0));
    auto* scorer = weight->createZoneMapScorerForTests(
        pool, context.topReader.segments()[0]);
    auto scorers = pool.make_span<Query::Scorer*>(1);
    scorers[0] = scorer;
    return scorers;
  };
  auto expected = [](int32_t doc) {
    return doc / IntColReader::BLOCK_SIZE == 1;
  };

  MemPool fillPool;
  Query::Context fillContext(fillPool, *index.reader);
  WindowFilter fill(fillPool, makeFilter(fillPool, fillContext));
  int32_t start = IntColReader::BLOCK_SIZE - DocsEnumMeta::L1_DOCS / 2;
  int32_t end = start + DocsEnumMeta::L1_DOCS;
  fill.prepare(start, end);
  for (int32_t doc = start; doc < end; doc++) {
    EXPECT_EQ(fill.accepts(doc), expected(doc)) << "doc=" << doc;
  }

  MemPool probePool;
  Query::Context probeContext(probePool, *index.reader);
  WindowFilter probe(probePool, makeFilter(probePool, probeContext), true);
  for (int32_t doc = 0; doc < nDocs; doc += 7) {
    EXPECT_EQ(probe.acceptsProbe(doc), expected(doc)) << "doc=" << doc;
  }
}

TEST_F(NumericRangeZoneMapTest, materializeFiltersBitAndArrayDomains) {
  constexpr int32_t N = 20'000;
  constexpr int32_t ODD_WINDOW_START = 37;

  TestIndex index;
  Inverter& inverter = index.getInverter();
  auto& field = inverter.getIndexHandler("domain_i");
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    field.index(inverter, doc);
    inverter.finishDoc();
  }
  index.flush();
  index.initReader();

  RAMBitDocSet bitDomain(N);
  std::vector<int32_t> arrayDocs;
  for (int32_t doc = 0; doc < N; doc++) {
    if (doc % 67 == 3 || doc % 127 == 65) {
      bitDomain.mutableBits().set(doc);
    }
    if (doc % 73 == 5 || doc % 131 == 66) arrayDocs.push_back(doc);
  }
  for (int32_t doc : {63, 64, 65, 4095, 4096, 4097, 8191, 8192, 8193}) {
    bitDomain.mutableBits().set(doc);
  }
  std::sort(arrayDocs.begin(), arrayDocs.end());
  arrayDocs.erase(std::unique(arrayDocs.begin(), arrayDocs.end()),
                  arrayDocs.end());
  ArrDocSet arrayDomain(std::move(arrayDocs));

  MemPool pool;
  Query::Context context(pool, *index.reader);
  NumericPredicateQuery query("domain_i", 0,
                          IntColReader::BLOCK_SIZE - 1);
  auto* weight = static_cast<NumericPredicateQuery::Weight*>(
      query.createWeight(context, 0));
  auto& segment = index.reader->segments()[0];
  auto expected = collect(weight->createFullScanScorerForTests(pool, segment));

  auto bitMaterialized = QueryPrep::materialize(
      *weight, nullptr, segment, &bitDomain);
  EXPECT_EQ(collectDocSet(bitMaterialized.get(), N),
            intersectDomain(expected, bitDomain));

  auto arrayMaterialized = QueryPrep::materialize(
      *weight, nullptr, segment, &arrayDomain);
  EXPECT_EQ(collectDocSet(arrayMaterialized.get(), N),
            intersectDomain(expected, arrayDomain));

  // QueryPrep starts at zero, so explicitly start a bulk count window at an
  // odd offset to cover the cross-word shift of the filter's bits.
  auto* supplier = weight->scorerSupplier(pool, segment);
  ASSERT_NE(supplier, nullptr);
  auto* bulk = supplier->bulkScorer(pool);
  ASSERT_NE(bulk, nullptr);
  DocSetBuilder builder(N);
  int64_t count = 0;
  for (int32_t cursor = ODD_WINDOW_START; cursor != PostingsReader::END; ) {
    int32_t next = bulk->countNextWindow(count, &builder, &bitDomain,
                                         cursor, N);
    if (next == PostingsReader::END) break;
    ASSERT_GT(next, cursor);
    cursor = next;
  }
  auto shifted = builder.build();
  auto shiftedExpected = intersectDomain(expected, bitDomain,
                                         ODD_WINDOW_START);
  EXPECT_EQ(collectDocSet(shifted.get(), N), shiftedExpected);
  EXPECT_EQ(count, (int64_t)shiftedExpected.size());
}

TEST_F(NumericRangeZoneMapTest, shuffledFallbackMatchesAllCollectionPaths) {
  constexpr int32_t N = 40'000;
  std::vector<std::vector<int64_t>> values((size_t)N);

  TestIndex index;
  Inverter& inverter = index.getInverter();
  auto& field = inverter.getIndexHandler("shuffled_i");
  for (int32_t doc = 0; doc < N; doc++) {
    int64_t value = (doc & 1) ? N - 1 - doc / 2 : doc / 2;
    values[(size_t)doc].push_back(value);
    inverter.startDoc();
    field.index(inverter, value);
    inverter.finishDoc();
  }
  index.flush();
  index.initReader();

  constexpr int64_t LO = N / 2 - 5;
  constexpr int64_t HI = N / 2 + 5;
  auto expected = oracle(values, LO, HI);
  auto run = runRange(*index.reader, "shuffled_i", LO, HI);
  expectRun(run, expected);
  EXPECT_FALSE(run.zoneBulkAvailable);
}

TEST_F(NumericRangeZoneMapTest, predictedCrossingBlockComparesDecodedValues) {
  constexpr int32_t N = IntColReader::BLOCK_SIZE;
  constexpr int32_t OUTLIER = N / 2;
  std::vector<std::vector<int64_t>> values((size_t)N);

  TestIndex index;
  Inverter& inverter = index.getInverter();
  auto& field = inverter.getIndexHandler("predicted_cross_i");
  for (int32_t doc = 0; doc < N; doc++) {
    int64_t value = (int64_t)doc * 17 + (doc == OUTLIER ? 3 : 0);
    values[(size_t)doc].push_back(value);
    inverter.startDoc();
    field.index(inverter, value);
    inverter.finishDoc();
  }
  index.flush();
  index.initReader();

  auto& segment = index.reader->segments()[0];
  auto* fields = segment.postingsReader().fieldInfo("predicted_cross_i");
  ASSERT_NE(nullptr, fields);
  const auto& info = *fields;
  IntColReader column(segment.postingsReader(), info);
  ASSERT_EQ(column.numBlocks(), 1);
  EXPECT_TRUE(column.blockInfo(0).linearFit());

  int64_t target = values[(size_t)OUTLIER][0];
  auto expected = oracle(values, target, target);
  expectRun(runRange(*index.reader, "predicted_cross_i", target, target),
            expected);

  MemPool pool;
  Query::Context context(pool, *index.reader);
  NumericPredicateQuery query("predicted_cross_i", target, target);
  auto* weight = static_cast<NumericPredicateQuery::Weight*>(
      query.createWeight(context, 0));
  EXPECT_EQ(collect(weight->createZoneMapScorerForTests(pool, segment)),
            expected);
}

namespace {

#ifndef NDEBUG
thread_local int64_t verifications = 0;
void countVerification(const NumericPredicateQuery&, int32_t) { verifications++; }
#endif

// Docs the zone-map scorer verifies value by value for [lo, hi], or -1
// where the observer is compiled out.
int64_t zoneVerifications(IndexReader& reader, std::string_view field,
                          int64_t lo, int64_t hi) {
#ifndef NDEBUG
  MemPool pool;
  Query::Context context(pool, reader);
  NumericPredicateQuery query(field, lo, hi);
  auto* weight = static_cast<NumericPredicateQuery::Weight*>(
      query.createWeight(context, 0));
  auto& segment = reader.segments()[0];
  auto* scorer = weight->createZoneMapScorerForTests(pool, segment);
  std::vector<uint64_t> words((size_t)(segment.maxDoc() + 63) / 64);
  verifications = 0;
  NumericPredicateQuery::verificationObserver = countVerification;
  scorer->fillWindowBits(words, 0, segment.maxDoc());
  NumericPredicateQuery::verificationObserver = nullptr;
  return verifications;
#else
  unused(reader, field, lo, hi);
  return -1;
#endif
}

} // namespace

// Each block kind (NumBlockKind) through flush, a second segment and a
// merge, single and multivalued. Range plans compare DICT codes, ALP
// integers and patched residuals against bounds mapped into their slot
// domain, exceptions by value, and settle RUNS blocks per run;
// every collection path agrees with the oracle, including ranges only
// exceptions satisfy.
TEST_F(NumericRangeZoneMapTest, codecBlocksMatchAllCollectionPaths) {
  constexpr int32_t PER_SEGMENT = 2 * IntColReader::BLOCK_SIZE + 200;
  struct Field {
    std::string_view corpus;
    const char* name;
    FieldType::Type type;
    bool multi;
  };
  const Field fields[] = {{"prices", "price_d", FieldType::DOUBLE, false},
                          {"signed_doubles", "amount_d", FieldType::DOUBLE, false},
                          {"float_readings", "reading_f", FieldType::FLOAT, false},
                          {"clustered_ints", "time_i", FieldType::INT, false},
                          {"status_codes", "status_i", FieldType::INT, false},
                          {"outliers", "count_i", FieldType::INT, false},
                          {"outliers", "counts_is", FieldType::INT, true}};
  // Stored column values per field, per doc.
  std::vector<std::vector<std::vector<int64_t>>> values(std::size(fields));
  std::vector<NumBlockKind> kinds(std::size(fields));

  TestIndex index;
  auto addSegment = [&](uint64_t seed) {
    Inverter& inverter = index.getInverter();
    std::vector<std::vector<int64_t>> columns(std::size(fields));
    for (size_t f = 0; f < std::size(fields); f++) {
      int32_t n = fields[f].multi ? 2 * PER_SEGMENT : PER_SEGMENT;
      for (auto& corpus : numericCorpora((size_t)n, seed)) {
        if (corpus.name != fields[f].corpus) continue;
        columns[f] = corpus.values;
        kinds[f] = corpus.kind;
      }
    }
    for (int32_t doc = 0; doc < PER_SEGMENT; doc++) {
      inverter.startDoc();
      for (size_t f = 0; f < std::size(fields); f++) {
        auto& handler = inverter.getIndexHandler(fields[f].name);
        std::vector<int64_t> stored;
        for (int32_t i = 0; i < (fields[f].multi ? 2 : 1); i++) {
          int64_t v = columns[f][(size_t)(fields[f].multi ? 2 * doc + i : doc)];
          stored.push_back(v);
          if (fields[f].multi) continue;
          if (fields[f].type == FieldType::DOUBLE) {
            handler.index(inverter, coerce::scalarVal(sortableInt64ToDouble(v)));
          } else if (fields[f].type == FieldType::FLOAT) {
            handler.index(inverter, coerce::scalarVal(sortableInt32ToFloat((int32_t)v)));
          } else {
            handler.index(inverter, v);
          }
        }
        if (fields[f].multi) handler.index(inverter, std::span<const int64_t>(stored));
        // Numeric sets hold a doc's values sorted and deduplicated.
        std::sort(stored.begin(), stored.end());
        stored.erase(std::unique(stored.begin(), stored.end()), stored.end());
        values[f].push_back(stored);
      }
      inverter.finishDoc();
    }
    index.flush();
  };

  auto check = [&] {
    index.initReader();
    ASSERT_EQ(1u, index.reader->segments().size());
    auto& segment = index.reader->segments()[0];
    for (size_t f = 0; f < std::size(fields); f++) {
      SCOPED_TRACE(fields[f].name);
      const auto* info = segment.postingsReader().fieldInfo(fields[f].name);
      ASSERT_NE(nullptr, info);
      IntColReader column(segment.postingsReader(), *info);
      std::vector<int64_t> flat;
      for (const auto& doc : values[f]) flat.insert(flat.end(), doc.begin(), doc.end());
      ASSERT_EQ((int64_t)flat.size(), column.numValues());
      IntColReader::BulkValues bulk(column);
      for (int64_t rank = 0; rank < column.numValues(); rank++) {
        ASSERT_EQ(flat[(size_t)rank], bulk.valueAt(rank)) << "rank=" << rank;
      }
      // Every whole block takes the corpus's kind (a tail of a few hundred
      // values may not: too few gaps or outliers to pay for it).
      for (int64_t b = 0; b < column.numBlocks(); b++) {
        if (column.valuesInBlock(b) < (int32_t)IntColReader::BLOCK_SIZE) continue;
        EXPECT_EQ((int)kinds[f], (int)column.blockInfo(b).kind()) << "block=" << b;
      }
      std::vector<int64_t> sorted = flat;
      std::sort(sorted.begin(), sorted.end());
      size_t n = sorted.size();
      std::vector<std::pair<int64_t, int64_t>> ranges = {
          {sorted[n / 3], sorted[n / 3 + n / 50]},
          {sorted[n / 2], sorted[n / 2]},
          {sorted[0], sorted[n / 10]},
          {sorted[n - n / 7], sorted[n - 1]},
          {sorted[n - 1], sorted[n - 1]}};
      // Ranges only exceptions satisfy: the outliers, NaN, the infinities,
      // -0.0 and the irrational values.
      if (std::string_view(fields[f].name).starts_with("count")) {
        ranges.push_back({(int64_t)1 << 40, (int64_t)1 << 40});
        ranges.push_back({1000, (int64_t)1 << 40});
      }
      if (fields[f].name == std::string_view("amount_d")) {
        double sqrts[] = {std::sqrt(7.0), std::sqrt(407.0)};
        for (double v : sqrts) {
          ranges.push_back({doubleToSortableInt64(v), doubleToSortableInt64(v)});
        }
        ranges.push_back({doubleToSortableInt64(-0.0), doubleToSortableInt64(-0.0)});
        ranges.push_back({doubleToSortableInt64(std::numeric_limits<double>::infinity()),
                          std::numeric_limits<int64_t>::max()});
        ranges.push_back({std::numeric_limits<int64_t>::min(),
                          doubleToSortableInt64(-std::numeric_limits<double>::infinity())});
        ranges.push_back({doubleToSortableInt64(2.5), doubleToSortableInt64(2.75)});
      }
      for (auto [lo, hi] : ranges) {
        SCOPED_TRACE(::testing::Message() << "[" << lo << ", " << hi << "]");
        expectRun(runRange(*index.reader, fields[f].name, lo, hi),
                  oracle(values[f], lo, hi));
      }
    }
  };

  addSegment(7);
  check();
  addSegment(8);
  index.iw->mergeSegments();
  check();
}

// Linear-fit blocks (sorted ramps, the shape time-sorted timestamps get)
// resolve crossing blocks to rank runs; every bound placement and slope sign
// must stay exact, through the full signed domain.
TEST_F(NumericRangeZoneMapTest, linearFitBlocksResolveRankRuns) {
  constexpr int32_t N = 5 * IntColReader::BLOCK_SIZE + 700;
  constexpr int64_t WIDE_STEP = 1LL << 47;
  struct FieldCase {
    std::string_view name;
    std::vector<std::vector<int64_t>> values;
  };
  std::array<FieldCase, 5> fields = {{
      {"jitter_i", {}}, {"down_i", {}}, {"gcd_slope_i", {}},
      {"wide_up_i", {}}, {"wide_down_i", {}},
  }};
  SplitMix64 rng(0x11eaf17);
  for (int32_t doc = 0; doc < N; doc++) {
    int64_t jitter = (int64_t)rng.rint(50);
    fields[0].values.push_back({1'000'000 + (int64_t)doc * 7 + jitter});
    fields[1].values.push_back({5'000'000 - (int64_t)doc * 13 + jitter});
    fields[2].values.push_back({((int64_t)doc * 3 + jitter % 5) * 1000});
    uint64_t wide = ((uint64_t)doc * 4 + (uint64_t)(jitter % 4))
        * (uint64_t)WIDE_STEP;
    fields[3].values.push_back(
        {(int64_t)((uint64_t)std::numeric_limits<int64_t>::min() + wide)});
    fields[4].values.push_back(
        {(int64_t)((uint64_t)std::numeric_limits<int64_t>::max() - wide)});
  }

  TestIndex index;
  Inverter& inverter = index.getInverter();
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    for (auto& field : fields) {
      inverter.getIndexHandler(field.name)
          .index(inverter, field.values[(size_t)doc][0]);
    }
    inverter.finishDoc();
  }
  index.flush();
  index.initReader();
  auto& segment = index.reader->segments()[0];

  constexpr int64_t MIN = std::numeric_limits<int64_t>::min();
  constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
  for (const auto& field : fields) {
    const auto& info = *segment.postingsReader().fieldInfo(field.name);
    IntColReader column(segment.postingsReader(),
                        info);
    for (int64_t block = 0; block < column.numBlocks(); block++) {
      EXPECT_TRUE(column.blockInfo(block).linearFit()) << field.name;
    }

    // Bounds on, just before and just after block and leaf edges.
    std::vector<int64_t> bounds = {MIN, MAX};
    for (int32_t rank = 0; rank < N;
         rank += (int32_t)NumColumnFormat::LEAF_ZONE_SIZE) {
      int64_t value = field.values[(size_t)rank][0];
      for (int64_t delta : {-1, 0, 1}) {
        if ((delta < 0 && value == MIN) || (delta > 0 && value == MAX)) {
          continue;
        }
        bounds.push_back(value + delta);
      }
    }
    for (int32_t i = 0; i < (int32_t)scaleTestWork(40); i++) {
      int64_t a = bounds[(size_t)rng.rint((int32_t)bounds.size())];
      int64_t b = bounds[(size_t)rng.rint((int32_t)bounds.size())];
      int64_t lo = std::min(a, b);
      int64_t hi = std::max(a, b);
      expectRun(runRange(*index.reader, field.name, lo, hi),
                oracle(field.values, lo, hi));
    }
    for (int64_t bound : bounds) {
      expectRun(runRange(*index.reader, field.name, MIN, bound),
                oracle(field.values, MIN, bound));
      expectRun(runRange(*index.reader, field.name, bound, MAX),
                oracle(field.values, bound, MAX));
    }

    // Only the selected values match, even when a block's rank bounds span
    // several of them.
    std::array<int64_t, 3> members = {
        field.values[100][0], field.values[N / 2][0], field.values[N - 1][0]};
    std::sort(members.begin(), members.end());
    std::array<PointsReader::ValueRange, 3> intervals;
    for (size_t i = 0; i < members.size(); i++) {
      intervals[i] = {members[i], members[i]};
    }
    NumericPredicateQuery exact(field.name, intervals);
    std::vector<int32_t> expected;
    for (int32_t doc = 0; doc < N; doc++) {
      if (std::ranges::binary_search(members, field.values[(size_t)doc][0])) {
        expected.push_back(doc);
      }
    }
    expectRun(runQuery(*index.reader, exact), expected);
  }

  // A range whose ends cross two blocks checks only the bands the jitter
  // leaves undecided, not the blocks or their leaves.
  int64_t verified = zoneVerifications(
      *index.reader, "jitter_i", fields[0].values[5000][0],
      fields[0].values[10'000][0]);
  if (verified >= 0) {
    EXPECT_LT(verified, 64);
  }
}

// Leaf zones settle crossing blocks of any encoding: leaves whose zone
// misses or is covered by the range need no per-value check.
TEST_F(NumericRangeZoneMapTest, leafZonesResolveCrossingBlocks) {
  constexpr int32_t N = 2 * IntColReader::BLOCK_SIZE;
  constexpr int32_t LEAF = NumColumnFormat::LEAF_ZONE_SIZE;
  // Leaves visit value bands out of order, which defeats a linear fit.
  constexpr std::array<int64_t, 8> BANDS = {0, 7, 1, 6, 2, 5, 3, 4};
  std::vector<std::vector<int64_t>> values((size_t)N);
  TestIndex index;
  Inverter& inverter = index.getInverter();
  auto& field = inverter.getIndexHandler("leaf_bands_i");
  SplitMix64 rng(0xb4d5);
  for (int32_t doc = 0; doc < N; doc++) {
    int64_t band = BANDS[(size_t)(doc / LEAF % 8)];
    int64_t value = band * 1000 + (int64_t)rng.rint(1000);
    values[(size_t)doc].push_back(value);
    inverter.startDoc();
    field.index(inverter, value);
    inverter.finishDoc();
  }
  index.flush();
  index.initReader();
  auto& segment = index.reader->segments()[0];
  const auto& columnInfo = *segment.postingsReader().fieldInfo("leaf_bands_i");
  IntColReader column(segment.postingsReader(),
                      columnInfo);
  EXPECT_FALSE(column.blockInfo(0).linearFit());

  for (auto [lo, hi] : std::array<std::pair<int64_t, int64_t>, 5>{{
           {7000, 7999}, {2500, 2600}, {1000, 2999}, {3999, 4000},
           {-5, 8005}}}) {
    expectRun(runRange(*index.reader, "leaf_bands_i", lo, hi),
              oracle(values, lo, hi));
  }
  // Two leaves (one per block) cross; covered leaves are emitted whole.
  int64_t verified = zoneVerifications(*index.reader, "leaf_bands_i",
                                       7500, 7999);
  if (verified >= 0) {
    EXPECT_EQ(verified, 2 * LEAF);
  }
  verified = zoneVerifications(*index.reader, "leaf_bands_i", 1000, 2999);
  if (verified >= 0) {
    EXPECT_EQ(verified, 0);
  }
}

namespace {

// Zone fills over sparse and multivalued columns, against values kept per
// doc. 70,000 docs span two presence bitmap buckets: sparse_i's first is a
// bitset and its second a sorted array; rare_i's are both arrays.
class ZoneFillWindowTest : public LuxirTest {
protected:
  static constexpr int32_t N = 70'000;
  static constexpr std::array<std::string_view, 4> FIELDS = {
      "dense_i", "sparse_i", "rare_i", "multi_is"};
  // Ramps settle whole leaves OUTSIDE or INSIDE, the scattered band crosses
  // every leaf, and the rising tail leaves whole blocks OUTSIDE [1000, 2999].
  static constexpr std::array<std::pair<int64_t, int64_t>, 2> RANGES = {{
      {1000, 2999}, {60'000, 70'000}}};

  CollectionHelper helper;
  std::shared_ptr<IndexReader> reader;
  std::array<std::vector<std::vector<int64_t>>, FIELDS.size()> values;

  void SetUp() override {
    SplitMix64 rng(0x5a4e);
    std::vector<Doc> docs;
    docs.reserve(N);
    for (auto& field : values) field.resize(N);
    for (int32_t doc = 0; doc < N; doc++) {
      int64_t value = doc < 30'000 ? doc % 5000
          : doc < 45'000 ? (int64_t)rng.rint(5000) : 10'000 + doc;
      values[0][(size_t)doc] = {value};
      if (doc % 3 != 0) values[1][(size_t)doc] = {value};
      if (doc % 17 == 5) values[2][(size_t)doc] = {value};
      if (doc % 5 != 0) {
        for (int32_t i = 0; i <= doc % 3; i++) {
          values[3][(size_t)doc].push_back(value + i * 1500);
        }
      }
      docs.push_back(flatdoc("id", std::to_string(doc)));
      for (size_t f = 0; f < FIELDS.size(); f++) {
        const auto& v = values[f][(size_t)doc];
        if (v.empty()) continue;
        if (FIELDS[f].ends_with("_is")) docs.back().push_back({std::string(FIELDS[f]), v});
        else docs.back().push_back({std::string(FIELDS[f]), v[0]});
      }
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
  }

  bool matches(size_t field, int32_t doc, int64_t lo, int64_t hi) const {
    return std::ranges::any_of(values[field][(size_t)doc],
                               [=](int64_t v) { return lo <= v && v <= hi; });
  }

  // A zone scorer per field, range and plan mode.
  template <typename Fn>
  void forEachCase(Fn&& fn) {
    for (size_t f = 0; f < FIELDS.size(); f++) {
      for (auto [lo, hi] : RANGES) {
        for (bool eager : {true, false}) {
          SCOPED_TRACE(::testing::Message() << FIELDS[f] << " [" << lo << ", " << hi
                                            << "] eager=" << eager);
          MemPool pool;
          Query::Context context(pool, *reader);
          NumericPredicateQuery query(FIELDS[f], lo, hi);
          auto* weight = static_cast<NumericPredicateQuery::Weight*>(
              query.createWeight(context, 0));
          auto* scorer = weight->createZoneMapScorerForTests(
              pool, reader->segments()[0], eager);
          ASSERT_NE(nullptr, scorer);
          fn(f, lo, hi, scorer);
        }
      }
    }
  }
};

// Forward windows that start and end on holes (multiples of 3 and 5 have
// no sparse_i or multi_is value), start unaligned, jump, overlap the
// previous window, span one doc, cross the bucket edge and end in a partial
// tail; replayed after reset.
TEST_F(ZoneFillWindowTest, fillsMatchValuesAcrossWindowSequences) {
  constexpr std::array<std::pair<int32_t, int32_t>, 14> WINDOWS = {{
      {0, 4096}, {4096, 8192}, {9001, 9002}, {9003, 9004}, {9004, 9005},
      {12'000, 16'096}, {20'003, 24'000}, {22'001, 22'100}, {29'990, 30'010},
      {44'000, 48'096}, {65'000, 66'100}, {66'101, 66'102}, {N - 777, N - 1},
      {N - 1, N}}};
  forEachCase([&](size_t f, int64_t lo, int64_t hi, Query::Scorer* scorer) {
    for (int pass = 0; pass < 2; pass++) {
      for (auto [min, max] : WINDOWS) {
        size_t count = (size_t)(max - min + 63) / 64;
        std::vector<uint64_t> expected(count), actual(count);
        for (int32_t doc = min; doc < max; doc++) {
          int32_t i = doc - min;
          if (matches(f, doc, lo, hi)) expected[(size_t)i / 64] |= 1ULL << (i % 64);
        }
        scorer->fillWindowBits(actual, min, max);
        EXPECT_EQ(expected, actual) << "pass " << pass << " [" << min << ", " << max << ")";
      }
      scorer->reset();
    }
  });
}

// Alternating point probes and 300-doc spans, consecutive across holes and
// then strided; replayed after reset.
TEST_F(ZoneFillWindowTest, probesMatchValues) {
  forEachCase([&](size_t f, int64_t lo, int64_t hi, Query::Scorer* scorer) {
    std::vector<int32_t> starts;
    for (int32_t min = 11'000; min < 11'012; min++) starts.push_back(min);
    for (int32_t min = 11'017; min < N; min += 997) starts.push_back(min);
    for (int pass = 0; pass < 2; pass++) {
      for (int32_t min : starts) {
        int32_t max = std::min(N, min + (min % 2 == 0 ? 1 : 300));
        int32_t expected = min;
        while (expected < max && !matches(f, expected, lo, hi)) expected++;
        int32_t found = scorer->advanceWindow(min, max);
        if (expected < max) EXPECT_EQ(expected, found) << "[" << min << ", " << max << ")";
        else EXPECT_GE(found, max) << "[" << min << ", " << max << ")";
      }
      scorer->reset();
    }
  });
}

} // namespace

namespace {

// Crossing masks against a scalar oracle: 64-value group and window edges,
// the column's partial last frame, raw and exact-set blocks, residuals at
// the unsigned extremes, sparse holes, multivalued documents spanning
// frames and blocks with an early, late or no match, residual or raw, and
// slots with exceptions.
// N sets the dense columns' last frame: a whole group then 13 values, 40
// values, exactly one group, or one value alone in its leaf.
class CrossingMaskTest : public LuxirTest,
                         public ::testing::WithParamInterface<int32_t> {
protected:
  static constexpr std::array<std::string_view, 30> FIELDS = {
      "res_i", "raw_i", "ramp_i", "sparse_i", "multi_is", "rawmulti_is",
      // Two values each: random bits, bits over a gcd, over negative and
      // extreme bases, rare ones (runs), one leading one (a sloped block of
      // width 0), then with missing values: random, rare, and in few documents.
      "bit_i", "gcd_i", "minus_i", "ends_i", "rare_i", "first_i", "sparsebit_i",
      "sparserare_i", "fewbit_i", "tailbit_i",
      // Exceptions on both sides of 12-bit slots, with missing values,
      // several per document, beside slots of all 32 bits, and of decimals.
      "patched_i", "sparsepatched_i", "patched_is", "wide_i", "cents_d",
      // At most 8 bits a slot: codes of scattered values, 8 bits over a gcd
      // from a negative base, the same with missing values and several per
      // document, 5 bits with exceptions, and one-decimal values.
      "code_i", "step_i", "sparsestep_i", "step_is", "outlier_i", "tenth_d",
      "cents_exact_d", "runs_i", "cents_f"};
  static constexpr size_t FIRST_BIT = 6, PATCHED = 16, NARROW = 21;
  const int32_t N = GetParam();
  // Ranks 63, 64 and 127 alone; n = 63, 64 and 63 + 1; unaligned mins and
  // maxes mid-run; sparse maxes in holes (doc % 100 >= 60); block edges; the
  // tail and the last frame; then overlapping and backward windows on the
  // same scorer. Clipped to N.
  std::vector<std::pair<int32_t, int32_t>> windows;

  CollectionHelper helper;
  std::shared_ptr<IndexReader> reader;
  std::array<std::vector<std::vector<int64_t>>, FIELDS.size()> values;

  void SetUp() override {
    for (auto [min, max] : std::initializer_list<std::pair<int32_t, int32_t>>{
             {0, N}, {63, 64}, {64, 65}, {127, 128}, {1, 64}, {64, 128},
             {65, 129}, {37, 4133}, {130, 175}, {170, 263}, {8191, 8257},
             {0, 4101}, {4101, 8197}, {N - 13, N}, {N / 128 * 128, N}, {4000, 4200}, {4100, 4300},
             {500, 700}, {N - 100, N}}) {
      if (min < N) windows.push_back({min, std::min(max, N)});
    }
    constexpr std::array<int32_t, 9> LENGTHS = {0, 1, 2, 5, 63, 64, 65, 130, 3};
    SplitMix64 rng(0xc0551);
    std::vector<Doc> docs;
    for (auto& field : values) field.resize((size_t)N);
    for (int32_t doc = 0; doc < N; doc++) {
      // Every block holds 0, so its residuals are the values, clustered at
      // both unsigned ends and around the high bit.
      uint32_t near = (uint32_t)rng.rint(64);
      std::array<uint32_t, 4> picks = {
          (uint32_t)rng(), near, 0x7fffffe0u + near, 0xffffffffu - near};
      int64_t residual = doc % IntColReader::BLOCK_SIZE == 0
          ? 0 : (int64_t)picks[(size_t)rng.rint(4)];
      values[0][(size_t)doc] = {residual};
      values[1][(size_t)doc] = {(int64_t)rng()};
      values[2][(size_t)doc] = {1'000'000 + (int64_t)doc * 7 + rng.rint(50)};
      if (doc % 100 < 60) values[3][(size_t)doc] = {residual};
      // Sorted, a match in [0, 1000) comes first and one in [200'000,
      // 201'000) last.
      auto& multi = values[4][(size_t)doc];
      int32_t length = LENGTHS[(size_t)(doc % 9)];
      for (int32_t i = 0; i < length; i++) multi.push_back(1000 + rng.rint(100'000));
      if (length > 0 && doc % 3 == 0) multi[0] = rng.rint(1000);
      if (length > 0 && doc % 3 == 1) multi[0] = 200'000 + rng.rint(1000);
      // The same pattern over raw 64-bit values, matches at both int64 ends.
      auto& raw = values[5][(size_t)doc];
      for (int32_t i = 0; i < length; i++) {
        raw.push_back((int64_t)(rng() >> 1) - (1LL << 62));
      }
      if (length > 0 && doc % 3 == 0) raw[0] = INT64_MIN + rng.rint(1000);
      if (length > 0 && doc % 3 == 1) raw[0] = INT64_MAX - rng.rint(1000);

      bool bit = rng.rint(2) != 0;
      values[6][(size_t)doc] = {bit};
      values[7][(size_t)doc] = {bit ? 1000 : 5};
      values[8][(size_t)doc] = {bit ? 0 : -1};
      values[9][(size_t)doc] = {bit ? INT64_MAX : INT64_MIN};
      values[10][(size_t)doc] = {doc % 1500 == 700};
      values[11][(size_t)doc] = {doc % IntColReader::BLOCK_SIZE == 0};
      if (doc % 100 < 60) values[12][(size_t)doc] = {bit};
      if (doc % 100 < 60) values[13][(size_t)doc] = {doc % 1500 == 700};
      if (doc % 40 == 3) values[14][(size_t)doc] = {bit};
      // Its second column block starts at document BLOCK_SIZE + 5.
      if (doc >= 5) values[15][(size_t)doc] = {bit};

      // The first and last slots, both ends of a frame, neighbors, and the
      // column's last value.
      int32_t at = doc % IntColReader::BLOCK_SIZE;
      bool exception = at == 0 || at == 127 || at == 128 || at == 129 || at == 4095 || doc == N - 1
          || (doc > N - 200 && doc % 100 == 50) || rng.rint(300) == 0;
      auto patched = [&](bool exception, int64_t slot, int64_t far) {
        return !exception ? slot : rng.rint(2) != 0 ? far + rng.rint(1000) : -far - rng.rint(1000);
      };
      values[16][(size_t)doc] = {patched(exception, rng.rint(4096), 1LL << 40)};
      if (doc % 100 < 60) values[17][(size_t)doc] = {patched(exception, rng.rint(4096), 1LL << 40)};
      for (int32_t i = 0; i < doc % 4; i++) {
        values[18][(size_t)doc].push_back(patched(doc > N - 4 || rng.rint(300) == 0, rng.rint(4096), 1LL << 40));
      }
      values[19][(size_t)doc] = {patched(exception, (int64_t)(uint32_t)rng(), 1LL << 60)};
      double cents = (double)(rng.rint(200'000) - 100'000) / 100;
      values[20][(size_t)doc] = {doubleToSortableInt64(
          !exception ? cents : rng.rint(4) == 0 ? -0.0 : std::sqrt((double)(2 + 3 * rng.rint(10'000))))};

      constexpr std::array<int64_t, 6> CODES = {INT64_MIN, -5, 200, 404, 1LL << 40, INT64_MAX};
      auto step = [&] { return -300 + 3 * rng.rint(256); };
      values[21][(size_t)doc] = {CODES[(size_t)rng.rint(6)]};
      values[22][(size_t)doc] = {step()};
      if (doc % 100 < 60) values[23][(size_t)doc] = {step()};
      for (int32_t i = 0; i < doc % 4; i++) values[24][(size_t)doc].push_back(step());
      values[25][(size_t)doc] = {patched(exception, rng.rint(32), 1LL << 40)};
      values[26][(size_t)doc] = {doubleToSortableInt64(exception ? std::sqrt(7.0) : (double)rng.rint(200) / 10)};
      values[27][(size_t)doc] = {doubleToSortableInt64(cents)};
      values[28][(size_t)doc] = {(doc / 100 % 7) * 100};
      values[29][(size_t)doc] = {floatToSortableInt32(exception ? -0.0f : (float)cents)};

      docs.push_back(flatdoc("id", std::to_string(doc)));
      for (size_t f = 0; f < FIELDS.size(); f++) {
        const auto& v = values[f][(size_t)doc];
        if (FIELDS[f].ends_with("_is")) docs.back().push_back({std::string(FIELDS[f]), v});
        else if (FIELDS[f].ends_with("_d")) docs.back().push_back({std::string(FIELDS[f]), sortableInt64ToDouble(v[0])});
        else if (FIELDS[f].ends_with("_f")) docs.back().push_back({std::string(FIELDS[f]), (double)sortableInt32ToFloat((int32_t)v[0])});
        else if (!v.empty()) docs.back().push_back({std::string(FIELDS[f]), v[0]});
      }
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
  }

  // Count, pull and fills of query against accepts, a per-value oracle.
  void check(size_t f, NumericPredicateQuery& query, auto&& accepts) {
    SCOPED_TRACE(::testing::Message() << FIELDS[f] << " [" << query.getLo()
                                      << ", " << query.getHi() << "]");
    std::vector<int32_t> expected;
    for (int32_t doc = 0; doc < N; doc++) {
      if (std::ranges::any_of(values[f][(size_t)doc], accepts)) expected.push_back(doc);
    }
    auto& segment = reader->segments()[0];
    MemPool pool;
    Query::Context context(pool, *reader);
    auto* weight = static_cast<NumericPredicateQuery::Weight*>(
        query.createWeight(context, 0));
    EXPECT_EQ((int64_t)expected.size(), countForTests(weight, segment));
    if (query.hasMultipleIntervals()) {
      EXPECT_EQ(expected, collect(weight->createFullScanScorerForTests(pool, segment)));
    }
    for (bool eager : {true, false}) {
      EXPECT_EQ(expected, collect(weight->createZoneMapScorerForTests(pool, segment, eager)));
      auto* scorer = weight->createZoneMapScorerForTests(pool, segment, eager);
      if (scorer == nullptr) {
        ASSERT_TRUE(expected.empty());
        continue;
      }
      for (auto [min, max] : windows) {
        // Into cleared words, then into words with prior bits to keep.
        for (uint64_t prior : {0ULL, 0x9249249249249249ULL}) {
          size_t count = (size_t)(max - min + 63) / 64;
          std::vector<uint64_t> want(count, prior), got(count, prior);
          for (int32_t doc : expected) {
            if (doc >= min && doc < max) {
              want[(size_t)(doc - min) / 64] |= 1ULL << ((doc - min) % 64);
            }
          }
          scorer->fillWindowBits(got, min, max);
          EXPECT_EQ(want, got) << "eager=" << eager << " [" << min << ", " << max
                               << ") prior=" << prior;
        }
      }
    }
  }

  void checkRange(size_t f, int64_t lo, int64_t hi) {
    NumericPredicateQuery query(FIELDS[f], lo, hi);
    check(f, query, [=](int64_t v) { return lo <= v && v <= hi; });
  }

  void checkSet(size_t f, std::vector<int64_t> members) {
    std::ranges::sort(members);
    members.erase(std::unique(members.begin(), members.end()), members.end());
    std::vector<PointsReader::ValueRange> intervals;
    for (int64_t member : members) {
      if (!intervals.empty() && (uint64_t)member - (uint64_t)intervals.back().hi == 1) {
        intervals.back().hi = member;
      } else {
        intervals.push_back({member, member});
      }
    }
    checkIntervals(f, intervals);
  }

  void checkIntervals(size_t f, std::span<const PointsReader::ValueRange> intervals) {
    MemPool pool;
    NumericPredicateQuery query(FIELDS[f], intervals, &pool);
    auto accepts = [&](int64_t v) {
      return std::ranges::any_of(intervals, [&](auto i) { return i.lo <= v && v <= i.hi; });
    };
    check(f, query, accepts);

    Query::Context context(pool, *reader);
    auto* weight = static_cast<NumericPredicateQuery::Weight*>(query.createWeight(context, 0));
    auto* scorer = weight->createFullScanScorerForTests(pool, reader->segments()[0]);
    std::vector<uint64_t> candidates((size_t)(N + 63) / 64), expected(candidates.size());
    for (int32_t doc = 1; doc < N; doc += 3) {
      uint64_t bit = 1ULL << (doc % 64);
      candidates[(size_t)doc / 64] |= bit;
      if (std::ranges::any_of(values[f][(size_t)doc], accepts)) expected[(size_t)doc / 64] |= bit;
    }
    if (scorer) {
      scorer->intersectCandidateBits(candidates, 0);
      EXPECT_EQ(expected, candidates);
    } else {
      EXPECT_TRUE(std::ranges::all_of(expected, [](uint64_t word) { return word == 0; }));
    }
  }

  void checkMaskSwitch(size_t f, std::span<const PointsReader::ValueRange> intervals) {
    size_t n = 2;
    for (; n <= intervals.size(); n++) {
      MemPool pool;
      NumericPredicateQuery probe(FIELDS[f], intervals.first(n), &pool);
      if (!probe.usesRangeMasks()) break;
    }
    ASSERT_GT(n, 2u);
    ASSERT_LE(n, intervals.size());
    for (size_t count : {n - 1, n, (size_t)100, intervals.size()}) {
      checkIntervals(f, intervals.first(count));
    }
  }
};

TEST_P(CrossingMaskTest, masksMatchScalarOracle) {
  auto& segment = reader->segments()[0];
  auto everyBlock = [&](std::string_view name, auto&& expect) {
    const auto& columnInfo = *segment.postingsReader().fieldInfo(name);
    IntColReader column(segment.postingsReader(),
                        columnInfo);
    for (int64_t block = 0; block < column.numBlocks(); block++) {
      EXPECT_TRUE(expect(column.blockInfo(block))) << name << " block " << block;
    }
  };
  everyBlock("res_i", [](const auto& info) { return info.residualComparable(); });
  everyBlock("raw_i", [](const auto& info) { return !info.residualComparable(); });
  everyBlock("ramp_i", [](const auto& info) { return info.linearFit(); });
  everyBlock("rawmulti_is", [](const auto& info) { return !info.residualComparable(); });

  auto oneBit = [](const auto& info) { return info.residualComparable() && info.bits() == 1; };
  for (size_t f : {6, 7, 8, 9, 12, 14, 15}) everyBlock(FIELDS[f], oneBit);
  {
    const auto& info = *segment.postingsReader().fieldInfo("rare_i");
    IntColReader rare(segment.postingsReader(), info);
    EXPECT_EQ(NumBlockKind::RUNS, rare.blockInfo(0).kind());
  }

  // Either value alone, neither (a range between them), and both.
  for (size_t f = FIRST_BIT; f < PATCHED; f++) {
    auto [lo, hi] = std::ranges::minmax(values[f] | std::views::join);
    checkRange(f, lo, lo);
    checkRange(f, hi, hi);
    if ((uint64_t)hi - (uint64_t)lo > 1) checkRange(f, lo + 1, hi - 1);
    checkRange(f, lo, hi);
    checkSet(f, {lo, 77});
    checkSet(f, {lo, hi});
  }

  constexpr int64_t HIGH = 0x80000000LL;
  constexpr int64_t TOP = 0xffffffffLL;
  for (size_t f : {0, 3}) {
    for (auto [lo, hi] : std::array<std::pair<int64_t, int64_t>, 5>{{
             {HIGH - 16, HIGH + 15}, {0, 31}, {TOP - 31, TOP},
             {HIGH / 2, HIGH + HIGH / 2 - 1}, {1, TOP - 1}}}) {
      checkRange(f, lo, hi);
    }
  }
  checkRange(1, -(1LL << 62), 1LL << 62);
  checkRange(1, 0, std::numeric_limits<int64_t>::max());
  everyBlock(FIELDS[1], [](const auto& info) { return !info.slotComparable() && info.bits() == 64; });
  std::array<PointsReader::ValueRange, 1000> rawIntervals, slotIntervals, tableIntervals;
  for (size_t i = 0; i < rawIntervals.size(); i++) {
    int64_t rawLo = (int64_t)((uint64_t)INT64_MIN + i * (1ULL << 54));
    rawIntervals[i] = {rawLo, rawLo + (1LL << 53)};
    int64_t slotLo = (int64_t)i * 4000000;
    slotIntervals[i] = {slotLo, slotLo + 1000000};
    int64_t tableLo = (int64_t)i * 61;
    tableIntervals[i] = {tableLo, tableLo + 9};
  }
  rawIntervals.back().hi = INT64_MAX;
  checkMaskSwitch(1, rawIntervals);
  checkMaskSwitch(0, slotIntervals);
  checkMaskSwitch(0, tableIntervals);
  // Linear-fit rank bounds end runs mid-word, around blocks too.
  const auto& ramp = values[2];
  checkRange(2, ramp[1000][0], ramp[3000][0]);
  checkRange(2, ramp[4090][0], ramp[(size_t)std::min(4200, N - 1)][0]);
  checkRange(2, ramp[33][0], ramp[(size_t)std::min(8200, N - 1)][0]);
  for (auto [lo, hi] : std::array<std::pair<int64_t, int64_t>, 3>{{
           {0, 999}, {200'000, 200'999}, {500, 150'000}}}) {
    checkRange(4, lo, hi);
  }
  checkSet(0, {values[0][5][0], values[0][64][0], values[0][4097][0],
               values[0][(size_t)N - 1][0], HIGH});
  checkSet(4, {values[4][3][0], values[4][4][0], values[4][4][4], 0});
  // Raw: early, late, middle (one value in 16), no value, and everything.
  constexpr int64_t MIN = INT64_MIN, MAX = INT64_MAX;
  for (auto [lo, hi] : std::array<std::pair<int64_t, int64_t>, 5>{{
           {MIN, MIN + 999}, {MAX - 999, MAX}, {-(1LL << 58), 1LL << 58},
           {MIN + 1000, MIN + (1LL << 40)}, {MIN, MAX}}}) {
    checkRange(5, lo, hi);
  }
  checkSet(5, {values[5][3][0], values[5][4][0], values[5][5][7], 0});

  // Exceptions beside slots a range compares.
  auto fullBlock = [&](std::string_view name, auto&& expect) {
    // A short last block can be too small to pay for exceptions or codes.
    IntColReader column(segment.postingsReader(), *segment.postingsReader().fieldInfo(name));
    EXPECT_TRUE(expect(column.blockInfo(0))) << name;
  };
  for (size_t f = PATCHED; f < NARROW; f++) {
    fullBlock(FIELDS[f], [](const auto& info) { return info.slotComparable() && info.exceptions() != 0; });
  }
  for (size_t f : {16, 17, 18, 19}) {
    int64_t far = f == 19 ? 1LL << 60 : 1LL << 40;
    // Slots alone (0 among them, as the exceptions' own slots read), slots
    // and either side's exceptions, exceptions alone, and nothing.
    for (auto [lo, hi] : std::array<std::pair<int64_t, int64_t>, 9>{{
             {1000, 2499}, {0, 100}, {0, far - 1}, {-far, 100}, {4000, far + 500},
             {far, MAX}, {MIN, -far}, {far + 500, far + 500}, {1LL << 33, far - 1}}}) {
      checkRange(f, lo, hi);
    }
    int64_t last = std::ranges::find_if(values[f] | std::views::reverse, [](auto& v) { return !v.empty(); })->front();
    checkRange(f, last, last);
    checkSet(f, {values[f][3][0], values[f][127][0], last, 0});
  }
  auto encoded = [](double v) { return doubleToSortableInt64(v); };
  for (auto [lo, hi] : std::array<std::pair<double, double>, 6>{{
           {250, 600}, {-0.0, -0.0}, {0.0, 10.0}, {-10.0, -0.0}, {10.001, 10.009}, {-2000, 1.5}}}) {
    checkRange(20, encoded(lo), encoded(hi));
  }
  checkRange(20, values[20][127][0], values[20][127][0]);

  // Sets over few slot values: members the slots hold, members between and
  // beyond them, exceptions, one slot value alone and none.
  for (size_t f = NARROW; f <= 26; f++) {
    fullBlock(FIELDS[f], [](const auto& info) { return info.slotComparable() && info.bits() <= 8; });
  }
  checkSet(21, {-5, 404});
  checkSet(21, {INT64_MIN, 0, 404, INT64_MAX});
  checkSet(21, {199, 201, 1LL << 40});
  for (size_t f : {22, 23, 24}) {
    checkSet(f, {-300, -3, 0, 1, 3, 465});
    checkSet(f, {-299, 0, 1LL << 50});
    checkSet(f, {-302, -299, 466});
    std::vector<int64_t> even;
    for (int64_t v = -300; v < 470; v += 6) even.push_back(v);
    checkSet(f, even);
  }
  checkSet(25, {1, 3, 5, 31});
  checkSet(25, {0, 7, values[25][0][0], values[25][127][0], values[25][(size_t)N - 1][0]});
  checkSet(25, {values[25][0][0], values[25][128][0]});
  checkSet(26, {encoded(0.0), encoded(1.1), encoded(19.9)});
  checkSet(26, {encoded(-0.0), encoded(std::sqrt(7.0)), encoded(3.05)});

  fullBlock(FIELDS[27], [](const auto& info) {
    return info.slotComparable() && info.exceptions() == 0 && info.kind() == NumBlockKind::ALP_DOUBLE;
  });
  fullBlock(FIELDS[28], [](const auto& info) { return info.kind() == NumBlockKind::RUNS; });
  fullBlock(FIELDS[29], [](const auto& info) {
    return info.slotComparable() && info.exceptions() != 0 && info.kind() == NumBlockKind::ALP_FLOAT;
  });
  const std::array<PointsReader::ValueRange, 5> integerIntervals = {{
      {INT64_MIN, -(1LL << 40)}, {0, 64}, {127, 255}, {392, 512}, {700, INT64_MAX}}};
  for (size_t f : {0, 4, 5, 16, 18, 19, 21, 28}) {
    for (size_t count : {2, 4, 5}) checkIntervals(f, std::span(integerIntervals).subspan(0, count));
  }
  const std::array<PointsReader::ValueRange, 5> residualIntervals = {{
      {0, 9}, {31, 64}, {HIGH - 16, HIGH + 15}, {TOP - 31, TOP - 20}, {TOP - 7, TOP}}};
  for (size_t count : {2, 4, 5}) checkIntervals(0, std::span(residualIntervals).first(count));
  const std::array<std::pair<double, double>, 5> decimalRanges = {{
      {-1000, -300}, {-10, -1}, {-0.0, 0.0}, {1, 50}, {990, 1000}}};
  for (size_t f : {20, 26, 27, 29}) {
    std::array<PointsReader::ValueRange, decimalRanges.size()> decimalIntervals;
    std::ranges::transform(decimalRanges, decimalIntervals.begin(), [=](auto bounds) {
      auto [lo, hi] = bounds;
      return f == 29 ? PointsReader::ValueRange{floatToSortableInt32((float)lo), floatToSortableInt32((float)hi)}
                     : PointsReader::ValueRange{encoded(lo), encoded(hi)};
    });
    for (size_t count : {2, 4, 5}) checkIntervals(f, std::span(decimalIntervals).subspan(0, count));
  }
}

INSTANTIATE_TEST_SUITE_P(Tails, CrossingMaskTest,
                         ::testing::Values((int32_t)(2 * IntColReader::BLOCK_SIZE + 77),
                                           (int32_t)IntColReader::BLOCK_SIZE + 40,
                                           (int32_t)IntColReader::BLOCK_SIZE + 64,
                                           (int32_t)IntColReader::BLOCK_SIZE + 2049));

} // namespace

// An unindexed flag's blocks are filled whole, so it is produced however many
// values cross; its cost is its yield, which leads a conjunction when rare.
TEST_F(NumericRangeZoneMapTest, flagColumnsFillBlocksAndEstimateTheirYield) {
  constexpr int32_t N = 5 * IntColReader::BLOCK_SIZE + 100;
  TestIndex index;
  Inverter& inverter = index.getInverter();
  SplitMix64 rng(0xb001);
  // The third has a value in nine documents of ten; the last one's blocks are constant.
  constexpr std::array<std::string_view, 4> FLAGS = {"half_i", "rare_i", "gaps_i", "runs_i"};
  std::array<int64_t, 4> trues = {}, valued = {};
  for (int32_t doc = 0; doc < N; doc++) {
    std::array<bool, 4> flag = {rng.rint(2) != 0, rng.rint(500) == 0, rng.rint(2) != 0,
                                doc / IntColReader::BLOCK_SIZE % 2 != 0};
    inverter.startDoc();
    for (size_t f = 0; f < FLAGS.size(); f++) {
      if (f == 2 && doc % 10 == 0) continue;
      inverter.getIndexHandler(FLAGS[f]).index(inverter, (int64_t)flag[f]);
      trues[f] += flag[f];
      valued[f]++;
    }
    inverter.finishDoc();
  }
  index.flush();
  index.initReader();
  auto& segment = index.reader->segments()[0];
  for (size_t f = 0; f < FLAGS.size(); f++) {
    for (int64_t value : {1, 0}) {
      SCOPED_TRACE(::testing::Message() << "field " << f << " value " << value);
      int64_t expected = value ? trues[f] : valued[f] - trues[f];
      MemPool pool;
      Query::Context context(pool, *index.reader);
      NumericPredicateQuery query(FLAGS[f], value, value);
      auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
      ASSERT_NE(nullptr, supplier);
      EXPECT_NEAR((double)expected, (double)supplier->cost(), 0.02 * N + 1);
      EXPECT_EQ(Query::ScorerSupplier::BulkAnswer::YES,
                supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, {}).available);
    }
  }
  // A window conjunction fills each window twice, so a sparse lead verifies.
  // Documents without a value make the fill dearer, and constant blocks cheaper.
  for (auto [name, lead, fills] : {std::tuple{"half_i", N / 200, false}, {"half_i", N / 50, true},
                                   {"gaps_i", N / 50, false}, {"gaps_i", N / 10, true},
                                   {"runs_i", N / 200, true}}) {
    SCOPED_TRACE(::testing::Message() << name << " lead " << lead);
    MemPool pool;
    Query::Context context(pool, *index.reader);
    NumericPredicateQuery query(name, 1, 1);
    auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
    auto planContext = supplier->makePlanContext(Query::Demand::fromCandidatesAndSpan(lead, N));
    planContext.membershipConsumption = Query::MembershipConsumption::EITHER;
    EXPECT_EQ(fills ? Query::ReportedTwoPhase::NO : Query::ReportedTwoPhase::YES,
              supplier->resolve(pool, planContext)->shape().reportedTwoPhase);
  }
}

TEST_F(NumericRangeZoneMapTest, columnOnlyCountsFromZones) {
  constexpr int32_t N = 3 * IntColReader::BLOCK_SIZE + 100;
  constexpr int64_t B = IntColReader::BLOCK_SIZE;
  constexpr int64_t L = NumColumnFormat::LEAF_ZONE_SIZE;
  std::vector<int32_t> perm((size_t)N);
  std::iota(perm.begin(), perm.end(), 0);
  SplitMix64 rng(0x2c0ffee);
  for (int32_t i = N - 1; i > 0; i--) std::swap(perm[(size_t)i], perm[(size_t)rng.rint(i + 1)]);

  std::vector<std::vector<int64_t>> sorted((size_t)N), shuffled((size_t)N),
      sparse((size_t)N), multi((size_t)N);
  for (bool deleted : {false, true}) {
    TestIndex index;
    Inverter& inverter = index.getInverter();
    for (int32_t doc = 0; doc < N; doc++) {
      sorted[(size_t)doc] = {doc * 10LL};
      shuffled[(size_t)doc] = {perm[(size_t)doc] * 10LL};
      sparse[(size_t)doc].clear();
      if (doc % 3) sparse[(size_t)doc] = {doc * 10LL};
      multi[(size_t)doc].clear();
      if (doc % 5) multi[(size_t)doc] = {doc * 10LL, doc * 10LL + 5};
      inverter.startDoc();
      inverter.getIndexHandler("sorted_i").index(inverter, sorted[(size_t)doc][0]);
      inverter.getIndexHandler("shuffled_i").index(inverter, shuffled[(size_t)doc][0]);
      if (doc % 3) inverter.getIndexHandler("sparse_i").index(inverter, sparse[(size_t)doc][0]);
      inverter.getIndexHandler("multi_is").index(
          inverter, std::span<const int64_t>(multi[(size_t)doc]));
      inverter.finishDoc();
    }
    if (deleted) {
      for (int32_t doc = 0; doc < N; doc += 7) index.deleteDoc(doc);
    }
    index.flush();
    index.initReader();
    auto& segment = index.reader->segments()[0];
    ASSERT_EQ(deleted, segment.liveDocs() != nullptr);

    using How = Query::CountHow;
    struct Case {
      std::string_view field;
      const std::vector<std::vector<int64_t>>* values;
      int64_t lo, hi;
      How how;
    };
    const std::array<Case, 9> cases{{
        {"sorted_i", &sorted, B * 10, (2 * B - 1) * 10, How::METADATA},
        {"sorted_i", &sorted, L * 10, (3 * L - 1) * 10, How::METADATA},
        {"sorted_i", &sorted, 1000 * 10 + 5, 9000 * 10, How::SUPPLIER},
        {"sorted_i", &sorted, 15, 15, How::SUPPLIER},
        {"sparse_i", &sparse, 1000 * 10 + 5, 9000 * 10, How::SUPPLIER},
        {"sparse_i", &sparse, 0, (N - 1) * 10LL, How::METADATA},
        {"shuffled_i", &shuffled, 1000 * 10 + 5, 9000 * 10, How::INDEX_WALK},
        {"multi_is", &multi, 1000 * 10 + 5, 9000 * 10, How::ITERATE},
        {"multi_is", &multi, B * 10, (2 * B - 1) * 10, How::ITERATE},
    }};
    for (const auto& test : cases) {
      SCOPED_TRACE(std::format("{} [{},{}] deleted={}", test.field, test.lo, test.hi, deleted));
      int64_t expected = 0;
      for (int32_t doc : oracle(*test.values, test.lo, test.hi)) {
        expected += !segment.liveDocs() || segment.liveDocs()->docset().get(doc);
      }
      MemPool pool;
      Query::Context context(pool, *index.reader);
      NumericPredicateQuery query(test.field, test.lo, test.hi);
      auto* weight = query.createWeight(context, 0);
      auto shortcut = weight->countShortcut(segment, nullptr);
      EXPECT_EQ(deleted ? How::ITERATE : test.how, shortcut.how);
      EXPECT_GE(shortcut.maxMatches, expected);
      auto resolved = QueryPrep::resolveCount(shortcut, [&](Query::Weight& resolver) {
        return resolver.scorerSupplier(pool, segment);
      }, How::INDEX_WALK);
      EXPECT_EQ(shortcut.how != How::ITERATE, resolved.has_value());
      if (resolved) { EXPECT_EQ(expected, *resolved); }
      EXPECT_EQ(deleted ? -1 : expected, countForTests(weight, segment));
    }
  }
}
