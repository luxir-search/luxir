// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/TestReadScope.h"
#include "luxir/reader/SegmentCore.h"
#include "test/StorageTestUtils.h"
#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/query/BooleanWeight.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/query/TermQuery.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/Collector.h"
#include "luxir/util/random.h"
#include "test/SchemaBuilder.h"
#include "test/TestIndex.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr int32_t DUPLICATE_GROUP_SIZE = 64;

enum FieldShape : int32_t {
  UNIQUE_CORRELATED,
  UNIQUE_SHUFFLED,
  DUPLICATE_CORRELATED,
  DUPLICATE_SHUFFLED
};

enum BenchArm : int32_t {
  POINTS_FORCED,
  COMPLEMENT_FORCED,
  ZONE_FORCED,
  FULLSCAN_FORCED,
  SELECTED
};

struct FieldSpec {
  std::string_view name;
  std::string_view label;
  bool duplicateHeavy;
  bool shuffled;
};

constexpr std::array<FieldSpec, 4> FIELDS{{
  {"range_unique_correlated_i", "unique_correlated", false, false},
  {"range_unique_shuffled_i", "unique_shuffled", false, true},
  {"range_duplicate_correlated_i", "duplicate_correlated", true, false},
  {"range_duplicate_shuffled_i", "duplicate_shuffled", true, true},
}};

constexpr std::array<int32_t, 12> SELECTIVITIES{{
  10, 50, 100, 150, 200, 250, 300, 400, 500, 600, 750, 900
}};

std::string_view armName(BenchArm arm) {
  switch (arm) {
    case POINTS_FORCED: return "points_forced";
    case COMPLEMENT_FORCED: return "complement_forced";
    case ZONE_FORCED: return "zone_forced";
    case FULLSCAN_FORCED: return "fullscan_forced";
    case SELECTED: return "selected";
  }
  return "unknown";
}

bool unitTestSelectivity(int32_t perMille) {
  return perMille == 50 || perMille == 500 || perMille == 900;
}

class NumericRangeBenchIndex {
  TestIndex index;
  std::shared_ptr<Schema> schema;
  int32_t numDocs;

public:
  NumericRangeBenchIndex()
      : numDocs(luxir::unit_tests
            ? (int32_t)LuxirTest::scaleTestWork(5'120)
            : 512'000) {
    SchemaBuilder b;
    for (const FieldSpec& spec : FIELDS) {
      auto& f = b.field(spec.name);
      f.type = api::FieldDef::FieldClass::INT;
      f.index = api::FieldDef::IndexMode::RANGE;
    }
    auto base = Schema::createDefaultSchema();
    schema = b.build(base.get());
    test::reserveIncarnation(index.dir);
    index.iw = std::make_unique<IndexWriter>(
        index.snapshots, schema);

    std::vector<int32_t> shuffledDocs((size_t)numDocs);
    std::iota(shuffledDocs.begin(), shuffledDocs.end(), 0);
    SplitMix64 rng(0x76a5b31d);
    for (int32_t i = numDocs - 1; i > 0; i--) {
      std::swap(shuffledDocs[(size_t)i],
                shuffledDocs[(size_t)rng.rint(i + 1)]);
    }

    Inverter& inverter = index.getInverter();
    auto& uniqueCorrelated = inverter.getIndexHandler(FIELDS[UNIQUE_CORRELATED].name);
    auto& uniqueShuffled = inverter.getIndexHandler(FIELDS[UNIQUE_SHUFFLED].name);
    auto& duplicateCorrelated =
        inverter.getIndexHandler(FIELDS[DUPLICATE_CORRELATED].name);
    auto& duplicateShuffled =
        inverter.getIndexHandler(FIELDS[DUPLICATE_SHUFFLED].name);
    for (int32_t doc = 0; doc < numDocs; doc++) {
      inverter.startDoc();
      uniqueCorrelated.index(inverter, 7 + (int64_t)doc * 2);
      uniqueShuffled.index(
          inverter, 7 + (int64_t)shuffledDocs[(size_t)doc] * 2);
      duplicateCorrelated.index(
          inverter, 7 + (int64_t)(doc / DUPLICATE_GROUP_SIZE) * 2);
      duplicateShuffled.index(
          inverter,
          7 + (int64_t)(shuffledDocs[(size_t)doc] / DUPLICATE_GROUP_SIZE) * 2);
      inverter.finishDoc();
    }
    index.flush();
    index.initReader();
  }

  TestIndex& getIndex() { return index; }
  int32_t docCount() const { return numDocs; }
};

NumericRangeBenchIndex& benchIndex() {
  static NumericRangeBenchIndex fixture;
  return fixture;
}

int32_t countMatches(Query::Scorer* scorer) {
  int32_t count = 0;
  if (scorer != nullptr) {
    while (scorer->next() != PostingsReader::END) count++;
  }
  return count;
}

Query::Scorer* createScorer(NumericPredicateQuery::Weight& weight, MemPool& pool,
                            IndexReader::Segment& segment, BenchArm arm) {
  switch (arm) {
    case POINTS_FORCED:
      return weight.createPointsScorerForTests(pool, segment);
    case COMPLEMENT_FORCED:
      return weight.createComplementScorerForTests(pool, segment);
    case ZONE_FORCED:
      return weight.createZoneMapScorerForTests(pool, segment);
    case FULLSCAN_FORCED:
      return weight.createFullScanScorerForTests(pool, segment);
    case SELECTED:
      return weight.createScorer(pool, segment);
  }
  return nullptr;
}

int32_t expectedMatches(const NumericRangeBenchIndex& fixture,
                        const FieldSpec& field, int32_t perMille) {
  int32_t expected =
      (int32_t)((int64_t)fixture.docCount() * perMille / 1000);
  if (field.duplicateHeavy) {
    if (expected % DUPLICATE_GROUP_SIZE != 0) {
      throw std::logic_error("duplicate range does not end on a value group");
    }
  }
  return expected;
}

int64_t rangeHi(const FieldSpec& field, int32_t expected) {
  int32_t selectedValues = field.duplicateHeavy
      ? expected / DUPLICATE_GROUP_SIZE : expected;
  return 7 + (int64_t)(selectedValues - 1) * 2;
}

int32_t fullScanCount(NumericRangeBenchIndex& fixture, const FieldSpec& field,
                      int64_t hi) {
  MemPool pool;
  Query::Context context(pool, *fixture.getIndex().reader);
  NumericPredicateQuery query(field.name, 7, hi);
  auto* weight = static_cast<NumericPredicateQuery::Weight*>(
      query.createWeight(context, 0));
  auto& segment = fixture.getIndex().reader->segments()[0];
  return countMatches(weight->createFullScanScorerForTests(pool, segment));
}

void BM_NumericRangePoints(benchmark::State& state, FieldShape shape,
                           BenchArm arm) {
  luxir::test::TestReadScope reads;
  int32_t perMille = (int32_t)state.range(0);
  if (luxir::unit_tests && !unitTestSelectivity(perMille)) {
    state.SkipWithMessage("reduced unit-test selectivity sweep");
    return;
  }

  auto& fixture = benchIndex();
  const FieldSpec& field = FIELDS[(size_t)shape];
  int32_t expected = expectedMatches(fixture, field, perMille);
  int64_t hi = rangeHi(field, expected);
  int32_t baseline = fullScanCount(fixture, field, hi);
  if (baseline != expected) {
    state.SkipWithError("numeric range full-scan baseline mismatch");
    return;
  }

  for (auto _ : state) {
    MemPool pool;
    Query::Context context(pool, *fixture.getIndex().reader);
    NumericPredicateQuery query(field.name, 7, hi);
    auto* weight = static_cast<NumericPredicateQuery::Weight*>(
        query.createWeight(context, 0));
    auto& segment = fixture.getIndex().reader->segments()[0];
    int32_t count = countMatches(createScorer(*weight, pool, segment, arm));
    benchmark::DoNotOptimize(count);
    if (count != baseline) {
      state.SkipWithError("numeric range arm differs from full scan");
      break;
    }
  }
  state.counters["docs"] = fixture.docCount();
  state.counters["matches"] = expected;
}

void BM_NumericRangePointsSize(benchmark::State& state, FieldShape shape) {
  luxir::test::TestReadScope reads;
  auto& fixture = benchIndex();
  const FieldSpec& field = FIELDS[(size_t)shape];
  uint64_t bytes = 0;
  uint64_t points = 0;
  for (auto _ : state) {
    MemPool pool;
    Query::Context context(pool, *fixture.getIndex().reader);
    auto infos = context.topReader.field(field.name);
    auto& segment = fixture.getIndex().reader->segments()[0];
    if (infos.at(0) == nullptr || !infos.at(0)->points()) {
      state.SkipWithError("points index is absent");
      return;
    }
    PointsReader reader(segment.postingsReader(), *infos.at(0));
    bytes = reader.sizeInBytes();
    points = reader.pointCount();
    benchmark::DoNotOptimize(bytes);
    benchmark::DoNotOptimize(points);
  }
  state.counters["bytes_per_point"] = (double)bytes / (double)points;
  state.counters["size_bytes"] = (double)bytes;
  state.counters["points"] = (double)points;
}

// Arrival-ordered timestamps have a useful linear fit; shuffled copies make
// blocks cross throughout the column, exposing planning cost when SCAN wins.
class TimestampBenchIndex {
  TestIndex index;
  int32_t numDocs;

public:
  static constexpr std::string_view SORTED_FIELD = "range_time_sorted_i";
  static constexpr std::string_view SHUFFLED_FIELD = "range_time_shuffled_i";
  static constexpr int64_t START = 1'700'000'000'000;
  static constexpr int64_t STEP = 10;
  static constexpr int64_t JITTER = 100;

  TimestampBenchIndex()
      : numDocs(luxir::unit_tests
            ? (int32_t)LuxirTest::scaleTestWork(20'480)
            : 1'024'000) {
    std::vector<int64_t> values((size_t)numDocs);
    std::vector<int32_t> shuffled((size_t)numDocs);
    SplitMix64 rng(0x7135);
    for (int32_t doc = 0; doc < numDocs; doc++) {
      values[(size_t)doc] = START + (int64_t)doc * STEP + (int64_t)rng.rint(JITTER);
    }
    std::iota(shuffled.begin(), shuffled.end(), 0);
    for (int32_t doc = numDocs - 1; doc > 0; doc--) {
      std::swap(shuffled[(size_t)doc], shuffled[(size_t)rng.rint(doc + 1)]);
    }
    Inverter& inverter = index.getInverter();
    auto& sortedField = inverter.getIndexHandler(SORTED_FIELD);
    auto& shuffledField = inverter.getIndexHandler(SHUFFLED_FIELD);
    for (int32_t doc = 0; doc < numDocs; doc++) {
      inverter.startDoc();
      sortedField.index(inverter, values[(size_t)doc]);
      shuffledField.index(inverter, values[(size_t)shuffled[(size_t)doc]]);
      inverter.finishDoc();
    }
    index.flush();
    index.initReader();
  }

  TestIndex& getIndex() { return index; }
  int32_t docCount() const { return numDocs; }
};

TimestampBenchIndex& timestampIndex() {
  static TimestampBenchIndex fixture;
  return fixture;
}

// state.range(0) disjoint ranges tile the middle half of the value domain.
void BM_NumericRangeTimestamp(benchmark::State& state, bool shuffled, BenchArm arm) {
  luxir::test::TestReadScope reads;
  auto& fixture = timestampIndex();
  std::string_view field = shuffled ? TimestampBenchIndex::SHUFFLED_FIELD
                                    : TimestampBenchIndex::SORTED_FIELD;
  int32_t ranges = (int32_t)state.range(0);
  int64_t width = std::max<int64_t>(
      1, (int64_t)fixture.docCount() / 2 / ranges);
  int64_t first = TimestampBenchIndex::START
      + (int64_t)fixture.docCount() / 4 * TimestampBenchIndex::STEP;
  auto run = [&](BenchArm runArm, bool checkScan = false) {
    MemPool pool;
    Query::Context context(pool, *fixture.getIndex().reader);
    auto& segment = fixture.getIndex().reader->segments()[0];
    int64_t count = 0;
    for (int32_t i = 0; i < ranges; i++) {
      int64_t lo = first + i * width * TimestampBenchIndex::STEP;
      int64_t hi = lo + width * TimestampBenchIndex::STEP - 1;
      NumericPredicateQuery query(field, lo, hi);
      auto* weight = static_cast<NumericPredicateQuery::Weight*>(
          query.createWeight(context, 0));
      auto* scorer = createScorer(*weight, pool, segment, runArm);
      if (checkScan && dynamic_cast<
              NumericPredicateQuery::PredicateScorer<IntColReader::Iterator>*>(scorer) == nullptr) {
        state.SkipWithError("shuffled timestamp range did not select SCAN");
        return (int64_t)-1;
      }
      count += countMatches(scorer);
    }
    return count;
  };
  int64_t baseline = run(FULLSCAN_FORCED);
  if (shuffled && run(SELECTED, true) != baseline) {
    state.SkipWithError("shuffled timestamp selected arm differs from full scan");
    return;
  }
  for (auto _ : state) {
    int64_t count = run(arm);
    benchmark::DoNotOptimize(count);
    if (count != baseline) {
      state.SkipWithError("timestamp range arm differs from full scan");
      break;
    }
  }
  state.counters["docs"] = fixture.docCount();
  state.counters["matches"] = (double)baseline;
}

// Ranges as requests consume them: a bulk plan where the supplier has one,
// else its pull scorer. Fields without points, but for one.
struct ConsumeShape {
  std::string_view label;
  std::string_view field;
  int32_t bits;  // values are uniform below 1 << bits; 0 stores the docid
  int64_t outlierEvery = 0;  // one value in this many is far above the rest
  bool sparse = false;       // one doc in ten has no value
  bool multi = false;        // a second value per doc
};

constexpr std::array<ConsumeShape, 9> CONSUME_SHAPES{{
  {"w8", "consume_w8_i", 8},
  {"w20", "consume_w20_i", 20},
  {"w32", "consume_w32_i", 32},
  {"w40", "consume_w40_i", 40},
  {"w20_points", "consume_points_i", 20},
  {"w20_outliers", "consume_outliers_i", 20, 500},
  {"clustered", "consume_clustered_i", 0},
  {"w20_sparse", "consume_sparse_i", 20, 0, true},
  {"w20_multi", "consume_multi_is", 20, 0, false, true},
}};
constexpr int32_t W20 = 1, W32 = 2, W40 = 3, POINTS_SHAPE = 4;

// Documents per thousand with each term, picked independently.
struct ConsumeTerm {
  const char* name;
  int32_t perMille;
};
constexpr std::array<ConsumeTerm, 6> CONSUME_TERMS{{
  {"t1", 1}, {"t5", 5}, {"t10", 10}, {"t100", 100}, {"t500", 500}, {"t30", 30},
}};

uint64_t sampleBits(int32_t doc, uint64_t stream) {
  return SplitMix64(((uint64_t)doc << 8) | stream)();
}

class ConsumeIndex {
  TestIndex index;
  std::shared_ptr<Schema> schema;

public:
  int32_t numDocs = luxir::unit_tests ? 8192 : 1 << 20;
  RAMBitDocSet live{numDocs};  // a domain that lacks one doc in a hundred

  // The value of doc, or none. Multivalued docs have two.
  std::optional<int64_t> value(const ConsumeShape& shape, int32_t doc, int32_t which = 0) const {
    uint64_t stream = (uint64_t)(&shape - CONSUME_SHAPES.data()) * 4;
    if (shape.sparse && sampleBits(doc, stream + 2) % 10 == 0) return std::nullopt;
    if (shape.bits == 0) return doc;
    int64_t base = (int64_t)(sampleBits(doc, stream + (uint64_t)which) & ((1ULL << shape.bits) - 1));
    bool outlier = shape.outlierEvery != 0
        && sampleBits(doc, stream + 3) % (uint64_t)shape.outlierEvery == 0;
    return outlier ? base + (1LL << 50) : base;
  }

  static bool hasTerm(int32_t doc, size_t term) {
    return (int32_t)(sampleBits(doc, 200 + term) % 1000) < CONSUME_TERMS[term].perMille;
  }

  ConsumeIndex() {
    SchemaBuilder b;
    auto& points = b.field(CONSUME_SHAPES[POINTS_SHAPE].field);
    points.type = api::FieldDef::FieldClass::INT;
    points.index = api::FieldDef::IndexMode::RANGE;
    auto base = Schema::createDefaultSchema();
    schema = b.build(base.get());
    test::reserveIncarnation(index.dir);
    index.iw = std::make_unique<IndexWriter>(index.snapshots, schema);
    Inverter& inverter = index.getInverter();
    auto& body = inverter.getIndexHandler("body_w");
    for (int32_t doc = 0; doc < numDocs; doc++) {
      inverter.startDoc();
      std::string text = "all";
      for (size_t term = 0; term < CONSUME_TERMS.size(); term++) {
        if (hasTerm(doc, term)) text.append(" ").append(CONSUME_TERMS[term].name);
      }
      body.index(inverter, std::string_view(text));
      for (const auto& shape : CONSUME_SHAPES) {
        auto first = value(shape, doc);
        if (!first) continue;
        auto& handler = inverter.getIndexHandler(shape.field);
        if (shape.multi) {
          const int64_t both[] = {*first, *value(shape, doc, 1)};
          handler.index(inverter, std::span<const int64_t>(both));
        } else {
          handler.index(inverter, *first);
        }
      }
      inverter.finishDoc();
      if (sampleBits(doc, 255) % 100 != 0) live.mutableBits().set(doc);
    }
    index.flush();
    index.initReader();
    if (index.reader->segments().size() != 1) throw std::logic_error("consume bench requires one segment");
  }

  IndexReader& reader() { return *index.reader; }

  // An interior range over perMille of the values.
  PointsReader::ValueRange range(const ConsumeShape& shape, int32_t perMille) const {
    int64_t domain = shape.bits == 0 ? numDocs : 1LL << shape.bits;
    int64_t lo = domain / 20;
    return {lo, lo + std::max<int64_t>(1, domain * perMille / 1000) - 1};
  }

  bool matches(const ConsumeShape& shape, PointsReader::ValueRange range, int32_t doc) const {
    for (int32_t which = 0; which < (shape.multi ? 2 : 1); which++) {
      auto stored = value(shape, doc, which);
      if (stored && range.lo <= *stored && *stored <= range.hi) return true;
    }
    return false;
  }
};

ConsumeIndex& consumeIndex() {
  static ConsumeIndex fixture;
  return fixture;
}

enum class Consume {
  MATERIALIZE,   // a filter or domain set
  COUNT_LIVE,    // a count under deletes
  TOP_EXACT,     // constant top 10 with an exact count
  TOP_FIRST,     // constant top 10 that stops
  FILTER_ONLY,   // a Boolean of filters: a term, or a second range
  LEAD,          // a required term and the range as its filter
  FILL_ZONE,     // 4096-doc window fills by each column producer
  FILL_SCAN,
};

constexpr std::string_view consumeName(Consume consume) {
  switch (consume) {
    case Consume::MATERIALIZE: return "materialize";
    case Consume::COUNT_LIVE: return "count_live";
    case Consume::TOP_EXACT: return "top_exact";
    case Consume::TOP_FIRST: return "top_first";
    case Consume::FILTER_ONLY: return "filter_only";
    case Consume::LEAD: return "lead";
    case Consume::FILL_ZONE: return "fill_zone";
    case Consume::FILL_SCAN: return "fill_scan";
  }
  return "unknown";
}

using ScorerArm = NumericPredicateQuery::ScorerArm;

struct ConsumeCase {
  Consume consume;
  int32_t shape;
  int32_t perMille;
  int32_t term = -1;  // of CONSUME_TERMS; without one FILTER_ONLY takes a w32 range
  std::optional<ScorerArm> arm = std::nullopt;
};

int64_t constantTop(MemPool& pool, Query::ScorerSupplier& supplier, IndexReader::Segment& segment, bool exact) {
  constexpr int32_t K = 10;
  TopDocsCollector collector(K);
  Query::ScorerSupplier::BulkScorerContext context;
  if (!exact) {
    // As TopDocsReq estimates it.
    double matches = (double)std::max<int64_t>(1, supplier.cost());
    if (K < matches) context.prefixSpan = (int64_t)std::ceil(K / matches * segment.maxDoc());
  }
  auto plan = supplier.planBulk(exact ? Query::ExecutionUse::COUNT_WINDOWS
      : Query::ExecutionUse::SCORED_WINDOWS, context);
  if (plan.available == Query::ScorerSupplier::BulkAnswer::YES) {
    collectFirstKConstantWindowed(segment.ord, supplier.buildBulk(pool, plan), nullptr, nullptr, collector,
        segment.maxDoc(), exact ? ConstantScoreDrain::COMPLETE : ConstantScoreDrain::LIMIT_ONLY);
  } else {
    int64_t candidates = exact ? std::numeric_limits<int64_t>::max() : std::min<int64_t>(supplier.cost(), K);
    auto* scorer = supplier.resolve(pool, supplier.makePlanContext(
        Query::Demand::fromLeadCost(candidates)))->build(pool);
    if (scorer == nullptr) return 0;
    if (exact) collectTopK(segment.ord, scorer, nullptr, nullptr, collector, false);
    else collectFirstKConstant(segment.ord, scorer, nullptr, collector, K);
  }
  int64_t docs = 0;
  for (const auto& hit : collector.sort()) docs += hit.doc.docId() + 1;
  return exact ? collector.hitCount : docs;
}

int64_t runConsume(ConsumeIndex& index, const ConsumeCase& spec) {
  MemPool pool;
  Query::Context context(pool, index.reader());
  auto& segment = index.reader().segments()[0];
  const auto& shape = CONSUME_SHAPES[(size_t)spec.shape];
  const auto& second = CONSUME_SHAPES[W32];
  auto bounds = index.range(shape, spec.perMille), other = index.range(second, spec.perMille);
  NumericPredicateQuery range(shape.field, bounds.lo, bounds.hi), sibling(second.field, other.lo, other.hi);
  range.forcedArm = spec.arm;
  TermQuery term("body_w", spec.term < 0 ? "all" : CONSUME_TERMS[(size_t)spec.term].name);
  std::array<Query*, 1> required{&term}, filter{&range};
  std::array<Query*, 2> filters{spec.term < 0 ? (Query*)&sibling : &term, &range};
  BooleanQuery filterOnly({}, {}, {}, filters), lead(required, {}, {}, filter);
  Query& query = spec.consume == Consume::FILTER_ONLY ? (Query&)filterOnly
      : spec.consume == Consume::LEAD ? (Query&)lead : (Query&)range;
  auto* weight = query.createWeight(context, 0);
  if (spec.consume == Consume::MATERIALIZE) {
    return QueryPrep::materialize(*weight, nullptr, segment, nullptr)->card();
  }
  if (spec.consume == Consume::FILL_ZONE || spec.consume == Consume::FILL_SCAN) {
    auto* numeric = static_cast<NumericPredicateQuery::Weight*>(weight);
    auto* scorer = spec.consume == Consume::FILL_ZONE ? numeric->createZoneMapScorerForTests(pool, segment)
        : numeric->createFullScanScorerForTests(pool, segment);
    std::array<uint64_t, 64> words;
    int64_t count = 0;
    for (int32_t min = 0; min < segment.maxDoc(); min += 4096) {
      words.fill(0);
      scorer->fillWindowBits(words, min, std::min(min + 4096, segment.maxDoc()));
      for (uint64_t word : words) count += std::popcount(word);
    }
    return count;
  }
  auto* supplier = weight->scorerSupplier(pool, segment);
  if (supplier == nullptr) return 0;
  if (spec.consume == Consume::TOP_EXACT || spec.consume == Consume::TOP_FIRST) {
    return constantTop(pool, *supplier, segment, spec.consume == Consume::TOP_EXACT);
  }
  DocSet* domain = spec.consume == Consume::COUNT_LIVE ? &index.live : nullptr;
  return QueryPrep::countSegment(pool, supplier, domain, segment.maxDoc());
}

int64_t expectedConsume(const ConsumeIndex& index, const ConsumeCase& spec) {
  const auto& shape = CONSUME_SHAPES[(size_t)spec.shape];
  const auto& second = CONSUME_SHAPES[W32];
  auto bounds = index.range(shape, spec.perMille), other = index.range(second, spec.perMille);
  bool pair = spec.consume == Consume::FILTER_ONLY && spec.term < 0;
  int64_t count = 0, docs = 0;
  for (int32_t doc = 0; doc < index.numDocs; doc++) {
    if (!index.matches(shape, bounds, doc)
        || (spec.term >= 0 && !ConsumeIndex::hasTerm(doc, (size_t)spec.term))
        || (pair && !index.matches(second, other, doc))
        || (spec.consume == Consume::COUNT_LIVE && !index.live.get(doc))) continue;
    if (count++ < 10) docs += doc + 1;
  }
  return spec.consume == Consume::TOP_FIRST ? docs : count;
}

void BM_NumericRangeConsume(benchmark::State& state, ConsumeCase spec) {
  luxir::test::TestReadScope reads;
  if (luxir::unit_tests && spec.perMille != 500) {
    state.SkipWithMessage("reduced unit-test selectivity sweep");
    return;
  }
  auto& index = consumeIndex();
  int64_t expected = expectedConsume(index, spec);
  if (runConsume(index, spec) != expected) {
    state.SkipWithError("numeric range consumer differs from generated data");
    return;
  }
  for (auto _ : state) benchmark::DoNotOptimize(runConsume(index, spec));
  SkipStatsScope stats;
  runConsume(index, spec);
  state.counters["result"] = (double)expected;
  state.counters["scan"] = (double)SkipStats::numericPredicateScanArms;
  state.counters["zone"] = (double)SkipStats::numericPredicateZoneArms;
  state.counters["sv"] = (double)SkipStats::numericPredicateSparseVerifyArms;
  state.counters["pts"] = (double)(SkipStats::numericPredicatePointsArms
      + SkipStats::numericPredicateComplementArms);
  state.counters["fills"] = (double)SkipStats::countBulkFillCalls;
}

void registerConsume(const ConsumeCase& spec) {
  std::string name = "BM_NumericRangeConsume/";
  name.append(consumeName(spec.consume)).append("/").append(CONSUME_SHAPES[(size_t)spec.shape].label);
  if (spec.term >= 0) name.append("/").append(CONSUME_TERMS[(size_t)spec.term].name);
  else if (spec.consume == Consume::FILTER_ONLY) name += "/range";
  if (spec.arm) name += *spec.arm == ScorerArm::SCAN ? "/scan" : "/verify";
  name += "/r" + std::to_string(spec.perMille);
  benchmark::RegisterBenchmark(name, [spec](benchmark::State& state) {
    BM_NumericRangeConsume(state, spec);
  })->UseRealTime()->Unit(benchmark::kMicrosecond);
}

benchmark::Benchmark* registerTimingBenchmark(FieldShape shape, BenchArm arm) {
  const FieldSpec& field = FIELDS[(size_t)shape];
  std::string name = "BM_NumericRangePoints/" + std::string(field.label)
      + "/" + std::string(armName(arm));
  auto* registration = benchmark::RegisterBenchmark(
      name, [shape, arm](benchmark::State& state) {
        BM_NumericRangePoints(state, shape, arm);
      });
  registration->ArgName("permille");
  for (int32_t perMille : SELECTIVITIES) registration->Arg(perMille);
  return registration->UseRealTime();
}

benchmark::Benchmark* registerSizeBenchmark(FieldShape shape) {
  const FieldSpec& field = FIELDS[(size_t)shape];
  std::string name =
      "BM_NumericRangePointsSize/" + std::string(field.label);
  return benchmark::RegisterBenchmark(
      name, [shape](benchmark::State& state) {
        BM_NumericRangePointsSize(state, shape);
      })->Iterations(1);
}

[[maybe_unused]] bool benchmarksRegistered = [] {
  for (int32_t field = 0; field < (int32_t)FIELDS.size(); field++) {
    FieldShape shape = (FieldShape)field;
    registerTimingBenchmark(shape, POINTS_FORCED);
    registerTimingBenchmark(shape, COMPLEMENT_FORCED);
    registerTimingBenchmark(shape, ZONE_FORCED);
    registerTimingBenchmark(shape, FULLSCAN_FORCED);
    registerTimingBenchmark(shape, SELECTED);
    registerSizeBenchmark(shape);
  }
  for (bool shuffled : {false, true}) {
    for (BenchArm arm : {ZONE_FORCED, FULLSCAN_FORCED, SELECTED}) {
      if (shuffled && arm == ZONE_FORCED) continue;
      std::string name = shuffled ? "BM_NumericRangeTimeShuffled/"
                                  : "BM_NumericRangeTimeSorted/";
      name += armName(arm);
      benchmark::RegisterBenchmark(name, [shuffled, arm](benchmark::State& state) {
        BM_NumericRangeTimestamp(state, shuffled, arm);
      })->ArgName("ranges")->Arg(1)->Arg(16)->Arg(256)->UseRealTime();
    }
  }
  for (int32_t shape = 0; shape < (int32_t)CONSUME_SHAPES.size(); shape++) {
    for (int32_t perMille : {1, 10, 100, 500, 900}) {
      for (auto consume : {Consume::MATERIALIZE, Consume::COUNT_LIVE, Consume::TOP_EXACT,
                           Consume::TOP_FIRST, Consume::FILL_ZONE, Consume::FILL_SCAN}) {
        registerConsume({consume, shape, perMille});
      }
    }
  }
  for (int32_t perMille : {1, 10, 500, 900}) {
    registerConsume({Consume::FILTER_ONLY, W20, perMille});
    for (int32_t term = 0; term < (int32_t)CONSUME_TERMS.size(); term++) {
      registerConsume({Consume::FILTER_ONLY, W40, perMille, term});
      registerConsume({Consume::FILTER_ONLY, W40, perMille, term, ScorerArm::SCAN});
    }
    for (int32_t term = 0; term < (int32_t)CONSUME_TERMS.size(); term++) {
      registerConsume({Consume::FILTER_ONLY, W20, perMille, term});
      registerConsume({Consume::FILTER_ONLY, W20, perMille, term, ScorerArm::SCAN});
      registerConsume({Consume::LEAD, W20, perMille, term});
      for (auto arm : {ScorerArm::SCAN, ScorerArm::SPARSE_VERIFY}) {
        registerConsume({Consume::LEAD, W20, perMille, term, arm});
      }
    }
  }
  return true;
}();

} // namespace
