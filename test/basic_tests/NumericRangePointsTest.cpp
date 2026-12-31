// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <random>
#include <array>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "luxir/index/PointsWriter.h"
#include "luxir/query/BooleanWeight.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/reader/PointsReader.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;


namespace {

struct RangeField {
  std::string_view name;
  bool multi = false;
};

struct QueryState {
  Query::Context context;
  NumericPredicateQuery query;
  NumericPredicateQuery::Weight* weight;

  QueryState(MemPool& pool, IndexReader& reader, std::string_view field,
             int64_t lo, int64_t hi)
      : context(pool, reader), query(field, lo, hi),
        weight(static_cast<NumericPredicateQuery::Weight*>(
            query.createWeight(context, 0))) {}

  QueryState(MemPool& pool, IndexReader& reader, std::string_view field,
             std::span<const PointsReader::ValueRange> intervals)
      : context(pool, reader), query(field, intervals, &pool),
        weight(static_cast<NumericPredicateQuery::Weight*>(
            query.createWeight(context, 0))) {}
};

void setRangeSchema(CollectionHelper& helper, std::span<const RangeField> fields) {
  SchemaBuilder b;
  for (const auto& fs : fields) {
    auto& f = b.field(fs.name);
    f.type = api::FieldDef::FieldClass::INT;
    f.index = api::FieldDef::IndexMode::RANGE;
    f.multi = (fs.multi) ? api::FieldDef::MultiMode::DEFAULT : api::FieldDef::MultiMode::SINGLE;
  }
  b.set(helper.collection());
}

std::vector<int32_t> collect(Query::Scorer* scorer) {
  std::vector<int32_t> docs;
  if (scorer == nullptr) return docs;
  for (int32_t doc = scorer->next(); doc != PostingsReader::END;
       doc = scorer->next()) {
    docs.push_back(doc);
  }
  return docs;
}

std::vector<int32_t> collectSet(DocSet& set, int32_t maxDoc) {
  std::vector<int32_t> docs;
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    if (set.get(doc)) docs.push_back(doc);
  }
  return docs;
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

std::vector<int32_t> fullScan(IndexReader& reader, std::string_view field,
                              int64_t lo, int64_t hi) {
  MemPool pool;
  QueryState state(pool, reader, field, lo, hi);
  return collect(state.weight->createFullScanScorerForTests(
      pool, reader.segments()[0]));
}

std::vector<int32_t> selectedScorer(IndexReader& reader, std::string_view field,
                                    int64_t lo, int64_t hi, int64_t leadCost) {
  MemPool pool;
  QueryState state(pool, reader, field, lo, hi);
  auto* supplier = state.weight->scorerSupplier(pool, reader.segments()[0]);
  return supplier == nullptr ? std::vector<int32_t>{}
      : collect(buildScorerForTests(pool, *supplier, leadCost));
}

std::vector<int32_t> materialized(IndexReader& reader, std::string_view field,
                                  int64_t lo, int64_t hi,
                                  DocSet* domain = nullptr) {
  MemPool pool;
  QueryState state(pool, reader, field, lo, hi);
  auto result = QueryPrep::materialize(
      *state.weight, nullptr, reader.segments()[0], domain);
  return collectSet(*result, reader.segments()[0].maxDoc());
}

int64_t exactCount(IndexReader& reader, std::string_view field,
                   int64_t lo, int64_t hi) {
  MemPool pool;
  QueryState state(pool, reader, field, lo, hi);
  auto& segment = reader.segments()[0];
  auto* supplier = state.weight->scorerSupplier(pool, segment);
  auto count = QueryPrep::supplierCount(supplier);
  if (count) return *count;
  return (int64_t)collect(buildScorerForTests(pool, *supplier, INT64_MAX)).size();
}

std::optional<int64_t> weightConstantCount(IndexReader& reader,
                                           std::string_view field,
                                           int64_t lo, int64_t hi,
                                           DocSet* domain = nullptr) {
  MemPool pool;
  QueryState state(pool, reader, field, lo, hi);
  auto& segment = reader.segments()[0];
  auto shortcut = state.weight->countShortcut(segment, domain);
  return QueryPrep::resolveCount(shortcut, [&](Query::Weight& resolver) {
    return resolver.scorerSupplier(pool, segment);
  });
}

const DecodedFieldRecord& fieldInfo(IndexReader::Segment& segment, std::string_view field) {
  const auto* info = segment.postingsReader().fieldInfo(field);
  if (!info) throw std::runtime_error("missing test field");
  return *info;
}

std::vector<PointsReader::Point> readPoints(IndexReader::Segment& segment,
                                             std::string_view field) {
  const auto& info = fieldInfo(segment, field);
  if (!info.points()) return {};
  PointsReader points(segment.postingsReader(), info);
  points.validate();
  return points.readAll();
}

enum class ExpectedScorerKind {
  SPARSE_VERIFY,
  POINTS_ARRAY,
  POINTS_BIT,
  ZONE_MAP,
  SCAN,
};

void expectShapeAndScorer(IndexReader& reader, std::string_view field,
                          int64_t lo, int64_t hi,
                          const Query::Demand& demand,
                          ExpectedScorerKind expectedKind,
                          Query::MatchState expectedMatchState =
                              Query::MatchState::NONEMPTY,
                          Query::MembershipConsumption consumption =
                              Query::MembershipConsumption::WINDOWS) {
  MemPool pool;
  QueryState state(pool, reader, field, lo, hi);
  auto* supplier = state.weight->scorerSupplier(
      pool, reader.segments()[0]);
  ASSERT_NE(nullptr, supplier);

  Query::PlanContext buildContext;
  buildContext.demand = demand;
  buildContext.membershipConsumption = consumption;
  Query::ScorerShape shape = supplier->describeScorer(buildContext);
  EXPECT_EQ(consumption == Query::MembershipConsumption::EITHER
                ? expectedKind == ExpectedScorerKind::SPARSE_VERIFY
                    ? Query::MembershipConsumption::CANDIDATES
                    : Query::MembershipConsumption::WINDOWS
                : consumption,
            shape.membershipConsumption);
  // A scan produces matches; only the sparse verifier defers its value test.
  bool expectedTwoPhase = expectedKind == ExpectedScorerKind::SPARSE_VERIFY;
  EXPECT_EQ(expectedMatchState, shape.matchState);
  EXPECT_EQ(Query::DirectScorerKind::OTHER, shape.directKind);
  EXPECT_EQ(expectedTwoPhase ? Query::ReportedTwoPhase::YES
                             : Query::ReportedTwoPhase::NO,
            shape.reportedTwoPhase);
  EXPECT_EQ(Query::ClauseShape::DIRECT, shape.windowFillClause);
  EXPECT_EQ(Query::ClauseShape::NONE, shape.termDisjunctionClause);
  EXPECT_EQ(Query::IndependentTermAccess::UNSUPPORTED,
            shape.independentTerm);
  EXPECT_EQ(Query::DocsOnlyAccess::UNSUPPORTED, shape.docsOnly);
  EXPECT_EQ(Query::DirectDocSetAccess::UNSUPPORTED, shape.directDocSet);
  EXPECT_EQ(expectedMatchState == Query::MatchState::UNKNOWN,
            shape.hasUnknown());
  EXPECT_EQ(Query::UnresolvedSupplierCause::NONE,
            supplier->unresolvedScorerCause(buildContext));

  auto* plan = supplier->resolve(pool, buildContext);
  EXPECT_EQ(shape.membershipConsumption, plan->shape().membershipConsumption);
  if (expectedKind == ExpectedScorerKind::POINTS_ARRAY
      || expectedKind == ExpectedScorerKind::POINTS_BIT) {
    EXPECT_EQ(nullptr, plan->buildMembershipProof(pool));
  }
  Query::Scorer* scorer = plan->build(pool);
  ASSERT_NE(nullptr, scorer);
  EXPECT_EQ(expectedKind == ExpectedScorerKind::SPARSE_VERIFY,
            dynamic_cast<NumericPredicateQuery::PredicateScorer<
                IntColReader::SparseIterator>*>(scorer) != nullptr);
  EXPECT_EQ(expectedKind == ExpectedScorerKind::POINTS_ARRAY,
            dynamic_cast<NumericPredicateQuery::PointsArrayScorer*>(scorer)
                != nullptr);
  EXPECT_EQ(expectedKind == ExpectedScorerKind::POINTS_BIT,
            dynamic_cast<NumericPredicateQuery::PointsBitScorer*>(scorer)
                != nullptr);
  EXPECT_EQ(expectedKind == ExpectedScorerKind::ZONE_MAP,
            dynamic_cast<NumericPredicateQuery::ZoneMapScorer*>(scorer)
                != nullptr);
  EXPECT_EQ(expectedKind == ExpectedScorerKind::SCAN,
            dynamic_cast<NumericPredicateQuery::PredicateScorer<
                IntColReader::Iterator>*>(scorer) != nullptr);
  EXPECT_EQ(fullScan(reader, field, lo, hi), collect(scorer));
}

void expectShapeAndScorer(IndexReader& reader, std::string_view field,
                          int64_t lo, int64_t hi, int64_t leadCost,
                          ExpectedScorerKind expectedKind,
                          Query::MatchState expectedMatchState =
                              Query::MatchState::NONEMPTY) {
  expectShapeAndScorer(
      reader, field, lo, hi, Query::Demand::fromLeadCost(leadCost),
      expectedKind, expectedMatchState);
}

} // namespace

class NumericRangePointsTest : public LuxirTest {};

TEST_F(NumericRangePointsTest, rejectedPointsBudgetDoesNotCacheTheLowerBound) {
  constexpr int32_t N = 65536;
  CollectionHelper helper;
  const RangeField fields[] = {{"points"}};
  setRangeSchema(helper, fields);
  std::vector<int64_t> values(N);
  std::iota(values.begin(), values.end(), 0);
  SplitMix64 rng(0x5eed);
  for (int32_t i = N; i > 1; i--) std::swap(values[(size_t)i - 1], values[(size_t)rng.rint(i)]);
  auto writer = helper.getIndexWriter();
  auto& inverter = writer->obtainInverter();
  for (int64_t value : values) {
    inverter.startDoc();
    inverter.getIndexHandler("points").index(inverter, value);
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter, true);
  helper.commit();
  auto reader = writer->snapshots.readers.getReader();
  MemPool pool;
  QueryState state(pool, *reader, "points", N / 4, 3 * N / 4 - 1);
  auto* supplier = state.weight->scorerSupplier(pool, reader->segments()[0]);
  ASSERT_NE(nullptr, supplier);
  // Tiny rejects by the lower bound. Medium needs the exact FOR price and
  // still verifies. Large selects points; repeating exercises the exact cache.
  for (int candidates : {100, N / 100, N / 10, N / 100}) {
    auto context = supplier->makePlanContext(Query::Demand::fromLeadCost(candidates));
    context.membershipConsumption = Query::MembershipConsumption::CANDIDATES;
    auto shape = supplier->describeScorer(context);
    EXPECT_EQ(candidates == N / 10 ? Query::ReportedTwoPhase::NO : Query::ReportedTwoPhase::YES,
              shape.reportedTwoPhase);
  }
}

TEST_F(NumericRangePointsTest, postingsWalkUsesTheZoneBudget) {
  constexpr int32_t N = 8192;
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto name : {"sorted", "collisions", "shuffled", "multi"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::INT;
    field.index = api::FieldDef::IndexMode::MATCH;
    field.multi = name == std::string_view("multi")
        ? api::FieldDef::MultiMode::DEFAULT : api::FieldDef::MultiMode::SINGLE;
  }
  schema.set(helper.collection());
  std::vector<int64_t> shuffled(N);
  std::iota(shuffled.begin(), shuffled.end(), 0);
  SplitMix64 rng(0x5eed);
  for (int32_t i = N; i > 1; i--) std::swap(shuffled[(size_t)i - 1], shuffled[(size_t)rng.rint(i)]);
  auto writer = helper.getIndexWriter();
  auto& inverter = writer->obtainInverter();
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    inverter.getIndexHandler("sorted").index(inverter, (int64_t)doc);
    int64_t collision = doc >= N / 4 && doc < N / 4 + 16 ? N / 4 : doc;
    inverter.getIndexHandler("collisions").index(inverter, collision * 1000);
    inverter.getIndexHandler("shuffled").index(inverter, shuffled[(size_t)doc]);
    const int64_t multi[] = {doc, doc + N};
    inverter.getIndexHandler("multi").index(inverter, std::span<const int64_t>(multi));
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter, true);
  helper.commit();
  auto reader = writer->snapshots.readers.getReader();
  for (std::string_view name : {"sorted", "collisions", "shuffled", "multi"}) {
    int64_t scale = name == "collisions" ? 1000 : 1;
    int64_t lo = N / 4 * scale, hi = (3 * N / 4 - 1) * scale;
    auto& segment = reader->segments()[0];
    const auto& columnInfo = *reader->field(name).at(segment.ord);
    IntColReader column(segment.postingsReader(), columnInfo);
    if (name == "shuffled") {
      EXPECT_EQ(0, column.leafMeta().summarizeRange(lo, hi).insideLower);
    }
    EXPECT_EQ(name == "multi", column.multiValued());
    for (bool forced : {false, true}) {
      SkipStatsScope stats;
      MemPool pool;
      Query::Context context(pool, *reader);
      NumericPredicateQuery query(name, lo, hi);
      if (forced) query.forcedArm = NumericPredicateQuery::ScorerArm::POSTINGS;
      auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
      ASSERT_NE(nullptr, supplier);
      if (forced) {
        EXPECT_EQ(N / 2 - (name == "collisions" ? 15 : 0), SkipStats::numericPredicatePostingsTerms);
      } else if (name == "multi") {
        EXPECT_GT(SkipStats::numericPredicatePostingsTerms, 0);
      } else {
        EXPECT_EQ(0, SkipStats::numericPredicatePostingsTerms);
      }
      EXPECT_EQ(N / 2, collect(buildScorerForTests(pool, *supplier, INT64_MAX)).size());
    }
  }
}

TEST_F(NumericRangePointsTest, plansAndBuildsTheRequestedArm) {
  using Arm = NumericPredicateQuery::ScorerArm;
  constexpr int32_t N = 4096;
  constexpr int32_t MATCHES = N * 9 / 10;
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto name : {"points", "postings", "column", "multi", "crossing", "constant"}) {
    auto& f = schema.field(name);
    f.type = api::FieldDef::FieldClass::INT;
    f.index = name == std::string_view("points") || name == std::string_view("multi")
        ? api::FieldDef::IndexMode::RANGE
        : name == std::string_view("postings") || name == std::string_view("constant")
            ? api::FieldDef::IndexMode::MATCH : api::FieldDef::IndexMode::NONE;
    f.multi = name == std::string_view("multi")
        ? api::FieldDef::MultiMode::DEFAULT : api::FieldDef::MultiMode::SINGLE;
  }
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  auto& inverter = writer->obtainInverter();
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    for (auto name : {"points", "postings", "column"}) {
      inverter.getIndexHandler(name).index(inverter, (int64_t)(doc < MATCHES));
    }
    const int64_t values[] = {0, 1};
    inverter.getIndexHandler("multi").index(inverter, std::span<const int64_t>(values));
    inverter.getIndexHandler("crossing").index(inverter, (int64_t)(doc % 3));
    inverter.getIndexHandler("constant").index(inverter, (int64_t)1);
    inverter.getIndexHandler("body_w").index(
        inverter, std::string_view(doc % 100 == 0 ? "lead" : "all"));
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter, true);
  helper.commit();
  auto reader = writer->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];

  for (auto arm : {Arm::POINTS, Arm::COMPLEMENT, Arm::SPARSE_VERIFY,
                   Arm::POSTINGS, Arm::ZONE_MAP, Arm::SCAN}) {
    auto counter = [&] {
      switch (arm) {
        case Arm::POINTS: return SkipStats::numericPredicatePointsArms;
        case Arm::COMPLEMENT: return SkipStats::numericPredicateComplementArms;
        case Arm::SPARSE_VERIFY: return SkipStats::numericPredicateSparseVerifyArms;
        case Arm::POSTINGS: return SkipStats::numericPredicatePostingsArms;
        case Arm::ZONE_MAP: return SkipStats::numericPredicateZoneArms;
        case Arm::SCAN: return SkipStats::numericPredicateScanArms;
      }
      std::unreachable();
    };
    MemPool pool;
    Query::Context context(pool, *reader);
    NumericPredicateQuery query(arm == Arm::POSTINGS ? "postings" : "points", 1, 1);
    query.forcedArm = arm;
    auto* weight = query.createWeight(context, 0);
    auto* supplier = weight->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    EXPECT_EQ(Query::CountHow::ITERATE, weight->countShortcut(segment, nullptr).how);
    for (auto consumption : {Query::MembershipConsumption::CANDIDATES,
                             Query::MembershipConsumption::WINDOWS,
                             Query::MembershipConsumption::EITHER}) {
      for (int64_t candidates : {(int64_t)1, (int64_t)N}) {
        auto planContext = supplier->makePlanContext(Query::Demand::fromLeadCost(candidates));
        planContext.membershipConsumption = consumption;
        SkipStatsScope stats;
        auto* scorer = supplier->resolve(pool, planContext)->build(pool);
        int32_t count = 0;
        for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
          EXPECT_EQ(count++, doc);
        }
        EXPECT_EQ(MATCHES, count);
        EXPECT_EQ(1, counter());
      }
    }
    for (bool constantCount : {false, true}) {
      SkipStatsScope stats;
      Query::ScorerSupplier::BulkScorerContext bulkContext;
      bulkContext.requireConstantCount = constantCount;
      auto plan = supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, bulkContext);
      if (constantCount || arm == Arm::SPARSE_VERIFY) {
        EXPECT_EQ(Query::ScorerSupplier::BulkAnswer::NO, plan.available);
        EXPECT_EQ(0, counter());
      } else {
        ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
        EXPECT_FALSE(plan.hasConstantCount());
        auto* bulk = supplier->buildBulk(pool, plan);
        int64_t count = 0;
        for (int32_t cursor = 0; cursor < N;) {
          cursor = bulk->countNextWindow(count, nullptr, nullptr, cursor, N);
        }
        EXPECT_EQ(MATCHES, count);
        EXPECT_EQ(1, counter());
      }
    }
    // Exercise the real parent planner, including its scalar-count probes.
    TermQuery lead("body_w", "lead");
    std::array<Query*, 1> required{&lead}, filters{&query};
    BooleanQuery filtered(required, {}, {}, filters);
    auto* parent = filtered.createWeight(context, 0)->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, parent);
    SkipStatsScope stats;
    auto bulkPlan = parent->planBulk(Query::ExecutionUse::COUNT_WINDOWS, {});
    int64_t count = 0;
    if (bulkPlan.available == Query::ScorerSupplier::BulkAnswer::YES) {
      auto* bulk = parent->buildBulk(pool, bulkPlan);
      for (int32_t cursor = 0; cursor < N;) {
        cursor = bulk->countNextWindow(count, nullptr, nullptr, cursor, N);
      }
    } else {
      auto* scorer = buildScorerForTests(pool, *parent, INT64_MAX);
      while (scorer->next() != PostingsReader::END) count++;
    }
    EXPECT_EQ((MATCHES + 99) / 100, count);
    EXPECT_EQ(1, counter());
  }

  auto trySupplier = [&](std::string_view field, Arm arm) {
    MemPool pool;
    Query::Context context(pool, *reader);
    NumericPredicateQuery query(field, 1, 1);
    query.forcedArm = arm;
    query.createWeight(context, 0)->scorerSupplier(pool, segment);
  };
  for (auto [field, arm] : {std::pair{"column", Arm::POINTS}, {"points", Arm::POSTINGS},
                           {"postings", Arm::POINTS}, {"multi", Arm::COMPLEMENT},
                           {"crossing", Arm::ZONE_MAP}, {"missing", Arm::SCAN}}) {
    EXPECT_THROW(trySupplier(field, arm), std::invalid_argument);
  }
  // All-match equality and a two-term union still execute postings.
  for (auto field : {"constant", "postings"}) {
    MemPool pool;
    Query::Context context(pool, *reader);
    NumericPredicateQuery query(field, field == std::string_view("constant") ? 1 : 0, 1);
    query.forcedArm = Arm::POSTINGS;
    auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    SkipStatsScope stats;
    auto* scorer = buildScorerForTests(pool, *supplier, INT64_MAX);
    int32_t count = 0;
    while (scorer->next() != PostingsReader::END) count++;
    EXPECT_EQ(N, count);
    EXPECT_EQ(1, SkipStats::numericPredicatePostingsArms);
  }
}

// A scan reads whole segments in windows, and leaves consumers that need less
// of the column to its pull.
TEST_F(NumericRangePointsTest, scanFillsWindowsForWholeSegments) {
  constexpr int32_t N = 3 * IntColReader::BLOCK_SIZE + 77;
  CollectionHelper helper;
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0});
  auto writer = helper.getIndexWriter();
  auto& inverter = writer->obtainInverter();
  SplitMix64 rng(0x5ca9);
  std::vector<std::vector<int64_t>> values(N), wide(N), pairs(N), gaps(N);
  for (int32_t doc = 0; doc < N; doc++) {
    values[(size_t)doc] = {rng.rint(1000)};
    wide[(size_t)doc] = {rng.rint(1000) << 40};
    pairs[(size_t)doc] = {rng.rint(1000), rng.rint(1000)};
    if (rng.rint(10) != 0) gaps[(size_t)doc] = {rng.rint(1000)};
    inverter.startDoc();
    inverter.getIndexHandler("value_i").index(inverter, values[(size_t)doc][0]);
    inverter.getIndexHandler("wide_i").index(inverter, wide[(size_t)doc][0]);
    inverter.getIndexHandler("pairs_is").index(inverter, std::span<const int64_t>(pairs[(size_t)doc]));
    if (!gaps[(size_t)doc].empty()) inverter.getIndexHandler("gaps_i").index(inverter, gaps[(size_t)doc][0]);
    inverter.getIndexHandler("body_w").index(
        inverter, std::string_view(doc % 200 == 0 ? "rare half" : doc % 2 == 0 ? "half" : "odd"));
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter, true);
  helper.commit();
  auto reader = writer->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];

  RAMBitDocSet bits(N);
  std::vector<int32_t> few;
  for (int32_t doc = 0; doc < N; doc++) {
    if (doc % 3 != 0) bits.mutableBits().set(doc);
    if (doc % 500 == 7) few.push_back(doc);
  }
  ArrDocSet array(std::move(few));
  for (auto [lo, hi] : {std::pair{100, 599}, {5, 994}, {500, 500}}) {
    auto expected = oracle(values, lo, hi);
    EXPECT_EQ(expected, materialized(*reader, "value_i", lo, hi));
    EXPECT_EQ(oracle(wide, (int64_t)lo << 40, (int64_t)hi << 40),
              materialized(*reader, "wide_i", (int64_t)lo << 40, (int64_t)hi << 40));
    EXPECT_EQ(oracle(pairs, lo, hi), materialized(*reader, "pairs_is", lo, hi));
    EXPECT_EQ(oracle(gaps, lo, hi), materialized(*reader, "gaps_i", lo, hi));
    for (DocSet* domain : {(DocSet*)&bits, (DocSet*)&array}) {
      auto kept = expected;
      std::erase_if(kept, [&](int32_t doc) { return !domain->get(doc); });
      EXPECT_EQ(kept, materialized(*reader, "value_i", lo, hi, domain));
      MemPool pool;
      QueryState state(pool, *reader, "value_i", lo, hi);
      EXPECT_EQ((int64_t)kept.size(), QueryPrep::countSegment(
          pool, state.weight->scorerSupplier(pool, segment), domain, N));
    }
  }

  using Use = Query::ExecutionUse;
  using Context = Query::ScorerSupplier::BulkScorerContext;
  auto plans = [&](std::string_view field, Use use, const Context& bulkContext) {
    MemPool pool;
    QueryState state(pool, *reader, field, 100, 599);
    return state.weight->scorerSupplier(pool, segment)->planBulk(use, bulkContext).available
        == Query::ScorerSupplier::BulkAnswer::YES;
  };
  EXPECT_TRUE(plans("value_i", Use::COUNT_WINDOWS, {}));
  EXPECT_FALSE(plans("value_i", Use::SCORED_WINDOWS, {}));
  EXPECT_FALSE(plans("pairs_is", Use::COUNT_WINDOWS, {}));
  EXPECT_FALSE(plans("gaps_i", Use::COUNT_WINDOWS, {}));
  Context stops, rare, common;
  stops.prefixSpan = N / 2;
  rare.siblingCost = N / 200;
  common.siblingCost = N / 8;
  EXPECT_FALSE(plans("value_i", Use::COUNT_WINDOWS, stops));
  EXPECT_FALSE(plans("value_i", Use::COUNT_WINDOWS, rare));
  EXPECT_TRUE(plans("value_i", Use::COUNT_WINDOWS, common));

  // A Boolean of filters reads each of them whole, so a rare one decides.
  for (auto [name, step, bulk] : {std::tuple{"rare", 200, false}, {"half", 2, true}}) {
    SCOPED_TRACE(name);
    MemPool pool;
    Query::Context context(pool, *reader);
    TermQuery term("body_w", name);
    NumericPredicateQuery range("value_i", 100, 599);
    std::array<Query*, 2> filters{&term, &range};
    BooleanQuery query({}, {}, {}, filters);
    auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
    EXPECT_EQ(bulk, supplier->planBulk(Use::COUNT_WINDOWS, {}).available
        == Query::ScorerSupplier::BulkAnswer::YES);
    auto kept = oracle(values, 100, 599);
    std::erase_if(kept, [step = step](int32_t doc) { return doc % step != 0; });
    EXPECT_EQ((int64_t)kept.size(), QueryPrep::countSegment(pool, supplier, nullptr, N));
  }
}

// Deletes rule out the counts known without reading, so the scan counts.
TEST_F(NumericRangePointsTest, scanCountsWindowsUnderDeletes) {
  constexpr int32_t N = IntColReader::BLOCK_SIZE + 77;
  CollectionHelper helper;
  SplitMix64 rng(0xde1e7e);
  std::vector<Doc> docs;
  std::vector<std::string> deleted;
  int64_t expected = 0;
  for (int32_t doc = 0; doc < N; doc++) {
    int64_t value = rng.rint(1000);
    docs.push_back(flatdoc("id", std::to_string(doc), "value_i", value));
    if (doc % 7 == 3) deleted.push_back(std::to_string(doc));
    else expected += 100 <= value && value <= 599;
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  ASSERT_TRUE(helper.deleteByIds(deleted, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments()[0];
  ASSERT_TRUE(segment.hasDeletes());
  MemPool pool;
  QueryState state(pool, *reader, "value_i", 100, 599);
  SkipStatsScope stats;
  EXPECT_EQ(expected, QueryPrep::countSegment(
      pool, state.weight->scorerSupplier(pool, segment), segment.liveDocSet(), segment.maxDoc()));
  EXPECT_EQ(1, SkipStats::numericPredicateScanArms);
  EXPECT_EQ(1, SkipStats::scalarCountWindows);
}

TEST_F(NumericRangePointsTest, exactSetUsesCoalescedPointRunsForCostAndShape) {
  constexpr int32_t N = 1400;
  CollectionHelper helper;
  const RangeField fields[] = {{"point_set"}};
  setRangeSchema(helper, fields);

  auto writer = helper.getIndexWriter();
  Inverter& inverter = writer->obtainInverter();
  auto& handler = inverter.getIndexHandler("point_set");
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    handler.index(inverter, doc);
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter);
  writer->commit();
  auto reader = writer->snapshots.readers.getReader();

  const std::array<PointsReader::ValueRange, 2> intervals{{
      {1022, 1025}, {1300, 1300}}};
  MemPool pool;
  QueryState state(pool, *reader, "point_set", intervals);
  auto& segment = reader->segments()[0];
  auto* supplier = state.weight->scorerSupplier(pool, segment);
  ASSERT_NE(nullptr, supplier);
  EXPECT_EQ(5, supplier->cost());
  EXPECT_EQ(Query::CountHow::SUPPLIER, state.weight->countShortcut(segment, nullptr).how);
  EXPECT_EQ(5, QueryPrep::supplierCount(supplier));

  Query::PlanContext context;
  context.demand = Query::Demand::fromLeadCost(
      std::numeric_limits<int64_t>::max());
  EXPECT_EQ(Query::MatchState::NONEMPTY,
            supplier->describeScorer(context).matchState);
  Query::Scorer* scorer = supplier->resolve(pool, context)->build(pool);
  ASSERT_NE(nullptr,
            dynamic_cast<NumericPredicateQuery::PointsArrayScorer*>(scorer));
  EXPECT_EQ((std::vector<int32_t>{1022, 1023, 1024, 1025, 1300}),
            collect(scorer));

  MemPool sparsePool;
  QueryState sparseState(sparsePool, *reader, "point_set", intervals);
  auto* sparseSupplier = sparseState.weight->scorerSupplier(sparsePool, segment);
  Query::PlanContext sparseContext;
  sparseContext.demand = Query::Demand::fromLeadCost(0);
  Query::Scorer* sparseScorer = sparseSupplier->resolve(
      sparsePool, sparseContext)->build(sparsePool);
  auto* sparseVerifier = dynamic_cast<NumericPredicateQuery::PredicateScorer<
      IntColReader::SparseIterator>*>(sparseScorer);
  ASSERT_NE(nullptr, sparseVerifier);
  EXPECT_FLOAT_EQ(3.0f, sparseVerifier->matchCost());
  EXPECT_EQ((std::vector<int32_t>{1022, 1023, 1024, 1025, 1300}),
            collect(sparseScorer));
}

TEST_F(NumericRangePointsTest, absentExactSetInsideEnvelopeIsStructurallyEmpty) {
  CollectionHelper helper;
  const RangeField fields[] = {{"set_gap"}};
  setRangeSchema(helper, fields);
  ASSERT_TRUE(helper.indexAll(
      {flatdoc("id", "zero", "set_gap", 0),
       flatdoc("id", "ten", "set_gap", 10)},
      UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();

  const std::array<PointsReader::ValueRange, 2> intervals{{
      {5, 5}, {7, 7}}};
  MemPool pool;
  QueryState state(pool, *reader, "set_gap", intervals);
  auto* supplier = state.weight->scorerSupplier(
      pool, reader->segments()[0]);
  ASSERT_NE(nullptr, supplier);
  EXPECT_EQ(0, supplier->cost());

  Query::PlanContext context;
  context.demand = Query::Demand::fromLeadCost(
      std::numeric_limits<int64_t>::max());
  EXPECT_EQ(Query::MatchState::EMPTY,
            supplier->describeScorer(context).matchState);
  EXPECT_TRUE(collect(supplier->resolve(pool, context)->build(pool)).empty());
}

TEST_F(NumericRangePointsTest, randomizedOracleAcrossScorerAndBulkPaths) {
  constexpr int32_t N = 2600;
  CollectionHelper helper;
  const RangeField fields[] = {{"point_single"}, {"point_multi", true}};
  setRangeSchema(helper, fields);

  std::vector<std::vector<int64_t>> single(N);
  std::vector<std::vector<int64_t>> multi(N);
  auto writer = helper.getIndexWriter();
  Inverter& inverter = writer->obtainInverter();
  auto& singleHandler = inverter.getIndexHandler("point_single");
  auto& multiHandler = inverter.getIndexHandler("point_multi");
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    if (doc % 7 != 0) {
      single[(size_t)doc] = {(int64_t)((doc * 7919) % 10007) - 5000};
      singleHandler.index(inverter, single[(size_t)doc][0]);
    }
    int32_t count = doc % 11 == 0 ? 0 : doc % 5 + 1;
    for (int32_t i = 0; i < count; i++) {
      multi[(size_t)doc].push_back(
          (int64_t)((doc * 3571 + i * 1013) % 15013) - 7500);
    }
    multiHandler.index(inverter, std::span<const int64_t>(multi[(size_t)doc]));
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter);
  writer->commit();
  auto reader = writer->snapshots.readers.getReader();

  for (int32_t i = 0; i < 18; i++) {
    int64_t lo = -8000 + (int64_t)((i * 1237) % 12000);
    int64_t hi = lo + (i % 4 == 0 ? 0 : 50 + i * 193);
    for (auto [field, values] : {
           std::pair<std::string_view, const std::vector<std::vector<int64_t>>*>{
               "point_single", &single},
           {"point_multi", &multi}}) {
      auto expected = oracle(*values, lo, hi);
      EXPECT_EQ(fullScan(*reader, field, lo, hi), expected);
      EXPECT_EQ(selectedScorer(*reader, field, lo, hi,
                               std::numeric_limits<int64_t>::max()), expected);
      EXPECT_EQ(selectedScorer(*reader, field, lo, hi, 0), expected);
      EXPECT_EQ(materialized(*reader, field, lo, hi), expected);
      EXPECT_EQ(exactCount(*reader, field, lo, hi), (int64_t)expected.size());
      auto constant = weightConstantCount(*reader, field, lo, hi);
      if (field == "point_single") {
        ASSERT_TRUE(constant.has_value());
      }
      if (constant.has_value()) {
        EXPECT_EQ((int64_t)expected.size(), *constant);
      }
    }
  }

  const std::array<PointsReader::ValueRange, 8> intervals = {{
      {-4900, -3800}, {-3100, -1800}, {-1000, -400}, {-80, 15},
      {90, 211}, {250, 750}, {1000, 1500}, {2500, 4700}}};
  for (auto [field, values] : {std::pair{"point_single", &single}, {"point_multi", &multi}}) {
    for (size_t count : {2, 4, 5, 8}) {
      auto active = std::span(intervals).first(count);
      std::vector<int32_t> expected;
      for (auto interval : active) {
        auto docs = oracle(*values, interval.lo, interval.hi);
        expected.insert(expected.end(), docs.begin(), docs.end());
      }
      std::ranges::sort(expected);
      expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
      MemPool pool;
      QueryState state(pool, *reader, field, active);
      auto& segment = reader->segments()[0];
      EXPECT_EQ(expected, collect(state.weight->createPointsScorerForTests(pool, segment)));
      if (values == &single) {
        EXPECT_EQ(expected, collect(state.weight->createComplementScorerForTests(pool, segment)));
      }
      auto result = QueryPrep::materialize(*state.weight, nullptr, segment, nullptr);
      EXPECT_EQ(expected, collectSet(*result, segment.maxDoc()));
      EXPECT_EQ((int64_t)expected.size(), countForTests(state.weight, segment));
    }
  }

  // Shape coverage for count shortcuts: all-match counts every doc
  // with a value even multi-valued, a multi-valued partial range needs
  // execution, a restricted domain always does, and an absent column is
  // zero under any domain.
  EXPECT_EQ((int64_t)oracle(single, -6000, 6000).size(),
            *weightConstantCount(*reader, "point_single", -6000, 6000));
  EXPECT_EQ((int64_t)oracle(multi, -8000, 8000).size(),
            *weightConstantCount(*reader, "point_multi", -8000, 8000));
  EXPECT_FALSE(weightConstantCount(*reader, "point_multi", 0, 100)
                   .has_value());
  DocSetBuilder domainBuilder(N);
  domainBuilder.add(1);
  auto domain = domainBuilder.build();
  EXPECT_FALSE(weightConstantCount(*reader, "point_single", 0, 100,
                                   domain.get()).has_value());
  EXPECT_EQ(0, *weightConstantCount(*reader, "missing_i", 0, 100));
  EXPECT_EQ(0, *weightConstantCount(*reader, "missing_i", 0, 100,
                                    domain.get()));
}

TEST_F(NumericRangePointsTest, bitsetLeavesMatchEveryQueryArm) {
  constexpr int32_t N = 1400;
  CollectionHelper helper;
  const RangeField fields[] = {{"bitset_point"}};
  setRangeSchema(helper, fields);

  std::vector<std::vector<int64_t>> values(N);
  auto writer = helper.getIndexWriter();
  Inverter& inverter = writer->obtainInverter();
  auto& field = inverter.getIndexHandler("bitset_point");
  SplitMix64 rng(0x91c7a5e3);
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    if (rng.rint(2) == 0) {
      values[(size_t)doc] = {(int64_t)doc * 3};
      field.index(inverter, values[(size_t)doc][0]);
    }
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter);
  writer->commit();
  auto reader = writer->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  const auto& info = fieldInfo(segment, "bitset_point");
  PointsReader points(segment.postingsReader(), info);
  points.validate();
  ASSERT_EQ(2u, points.leafCount());
  EXPECT_EQ(PointsWriter::DOC_BITSET, points.leafInfo(0).docCodec);
  EXPECT_EQ(PointsWriter::DOC_BITSET, points.leafInfo(1).docCodec);
  EXPECT_GT(points.leafInfo(0).valueGcd, 1);

  const std::array<std::pair<int64_t, int64_t>, 4> ranges = {{
    {0, 30},
    {300, 2700},
    {3000, 3300},
    {0, (int64_t)N * 3},
  }};
  for (auto [lo, hi] : ranges) {
    auto expected = oracle(values, lo, hi);
    MemPool pool;
    QueryState state(pool, *reader, "bitset_point", lo, hi);
    EXPECT_EQ(expected, collect(state.weight->createFullScanScorerForTests(
                            pool, segment)));
    EXPECT_EQ(expected, collect(state.weight->createPointsScorerForTests(
                            pool, segment)));
    EXPECT_EQ(expected, collect(state.weight->createComplementScorerForTests(
                            pool, segment)));
    EXPECT_EQ(expected, collect(state.weight->createZoneMapScorerForTests(
                            pool, segment)));
    EXPECT_EQ(expected, collect(state.weight->createScorer(pool, segment)));
    EXPECT_EQ(expected, materialized(*reader, "bitset_point", lo, hi));
  }
}

TEST_F(NumericRangePointsTest, allSelectionArmsAreReachable) {
  constexpr int32_t N = 33'000;
  CollectionHelper helper;
  const RangeField fields[] = {
    {"arm_sorted"}, {"arm_shuffled"}, {"arm_sparse"}, {"arm_multi", true}};
  setRangeSchema(helper, fields);

  auto writer = helper.getIndexWriter();
  Inverter& inverter = writer->obtainInverter();
  auto& sorted = inverter.getIndexHandler("arm_sorted");
  auto& shuffled = inverter.getIndexHandler("arm_shuffled");
  auto& optional = inverter.getIndexHandler("arm_sparse");
  auto& multi = inverter.getIndexHandler("arm_multi");
  auto& scanSorted = inverter.getIndexHandler("arm_scan_sorted_i");
  auto& scanShuffled = inverter.getIndexHandler("arm_scan_shuffled_i");
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    sorted.index(inverter, doc);
    shuffled.index(inverter, (int64_t)((doc * 7919) % 33001));
    if (doc % 4 != 0) optional.index(inverter, doc);
    const int64_t duplicateValues[] = {doc, doc + 1, doc};
    multi.index(inverter, duplicateValues);
    scanSorted.index(inverter, doc);
    scanShuffled.index(inverter, (int64_t)((doc * 7919) % 33001));
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter);
  writer->commit();
  auto reader = writer->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];

  // Each range verifies below the lead cost where producing becomes
  // cheaper and produces at and above it.
  auto sweepShape = [&](std::string_view field, int64_t lo, int64_t hi,
                        ExpectedScorerKind denseKind,
                        Query::MatchState matchState =
                            Query::MatchState::NONEMPTY) {
    MemPool pool;
    QueryState state(pool, *reader, field, lo, hi);
    auto* supplier = state.weight->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    auto verifies = [&](int64_t leadCost) {
      Query::PlanContext context;
      context.demand = Query::Demand::fromLeadCost(leadCost);
      context.membershipConsumption = Query::MembershipConsumption::WINDOWS;
      return supplier->describeScorer(context).reportedTwoPhase
          == Query::ReportedTwoPhase::YES;
    };
    ASSERT_FALSE(verifies(N));
    int64_t fence = 0;
    for (int64_t high = N; fence < high;) {
      int64_t mid = fence + (high - fence) / 2;
      if (verifies(mid)) fence = mid + 1;
      else high = mid;
    }
    if (fence > 0) {
      expectShapeAndScorer(*reader, field, lo, hi, fence - 1,
                           ExpectedScorerKind::SPARSE_VERIFY, matchState);
      // A pull consumer prices its lead's span, not the candidates.
      expectShapeAndScorer(
          *reader, field, lo, hi,
          Query::Demand::fromCandidatesAndSpan(fence - 1, fence),
          denseKind, matchState);
    }
    expectShapeAndScorer(
        *reader, field, lo, hi, fence, denseKind, matchState);
    expectShapeAndScorer(
        *reader, field, lo, hi, fence + 1, denseKind, matchState);
    expectShapeAndScorer(*reader, field, lo, hi,
                         std::numeric_limits<int64_t>::max(), denseKind,
                         matchState);
  };

  sweepShape("arm_sorted", 100, 100,
             ExpectedScorerKind::POINTS_ARRAY);
  sweepShape("arm_shuffled", 0, 9'999,
             ExpectedScorerKind::POINTS_BIT);
  sweepShape("arm_shuffled", 0, 26'000,
             ExpectedScorerKind::POINTS_BIT);  // complement
  sweepShape("arm_multi", 100, 200,
             ExpectedScorerKind::POINTS_ARRAY);  // dedup
  sweepShape("arm_scan_sorted_i", 0, IntColReader::BLOCK_SIZE - 1,
             ExpectedScorerKind::ZONE_MAP);
  sweepShape("arm_scan_shuffled_i", 0, 9'999,
             ExpectedScorerKind::SCAN, Query::MatchState::UNKNOWN);
  sweepShape("arm_scan_shuffled_i", 0, 99,
             ExpectedScorerKind::SCAN, Query::MatchState::UNKNOWN);

  using Consumption = Query::MembershipConsumption;
  for (int64_t hi : {4095, 26'000, N - 2}) {
    expectShapeAndScorer(*reader, "arm_sorted", 0, hi, 0,
                        ExpectedScorerKind::SPARSE_VERIFY);
    // The aligned short prefix uses zones. Complements emit the remaining
    // word runs without testing a crossing column leaf.
    expectShapeAndScorer(*reader, "arm_sorted", 0, hi, N,
                        hi == 4095 ? ExpectedScorerKind::ZONE_MAP
                                   : ExpectedScorerKind::POINTS_BIT);
  }
  for (auto consumption : {Consumption::EITHER, Consumption::CANDIDATES}) {
    expectShapeAndScorer(*reader, "arm_sorted", 0, 4095,
        Query::Demand::fromCandidatesAndSpan(1, N, Query::ExecutionUse::COUNT_WINDOWS),
        ExpectedScorerKind::SPARSE_VERIFY, Query::MatchState::NONEMPTY, consumption);
    expectShapeAndScorer(*reader, "arm_sorted", 0, 4095,
        Query::Demand::fromCandidatesAndSpan(N, N, Query::ExecutionUse::COUNT_WINDOWS),
        consumption == Consumption::EITHER ? ExpectedScorerKind::ZONE_MAP
                                          : ExpectedScorerKind::POINTS_BIT,
        Query::MatchState::NONEMPTY, consumption);
  }
  // A range covering the column matches its documents with a value.
  for (auto field : {"arm_sorted", "arm_sparse"}) {
    MemPool pool;
    QueryState state(pool, *reader, field, 0, N);
    auto* supplier = state.weight->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    EXPECT_EQ(fieldInfo(segment, field).docsWithField, supplier->cost());
    EXPECT_EQ(fullScan(*reader, field, 0, N), collect(buildScorerForTests(pool, *supplier, 0)));
  }
  // Sparse INSIDE runs map values to docs; multivalued runs visit documents.
  // Neither has the dense single-valued word-mask production price.
  const auto& columnInfo = fieldInfo(segment, "arm_multi");
  IntColReader multiColumn(segment.postingsReader(), columnInfo);
  ASSERT_TRUE(multiColumn.multiValued());
  ASSERT_GT(multiColumn.numValues(), multiColumn.docsWithField());
  for (auto field : {"arm_sparse", "arm_multi", "arm_shuffled"}) {
    expectShapeAndScorer(*reader, field, 0, 4095,
        Query::Demand::fromCandidatesAndSpan(N, N, Query::ExecutionUse::COUNT_WINDOWS),
        ExpectedScorerKind::POINTS_BIT, Query::MatchState::NONEMPTY, Consumption::EITHER);
  }
  {
    MemPool pool;
    QueryState state(pool, *reader, "arm_sorted", 0, 4095);
    SkipStatsScope stats;
    auto* supplier = state.weight->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    EXPECT_EQ(4096, supplier->cost());
    EXPECT_EQ(4096, QueryPrep::supplierCount(supplier));
    EXPECT_EQ(0, SkipStats::numericPredicateClassifiedBlocks);
    EXPECT_EQ(0, SkipStats::numericPredicateProofIndexes);
    EXPECT_EQ(0, SkipStats::numericPredicateZoneArms);
    EXPECT_EQ(0, SkipStats::numericPredicatePointsArms);
  }

  auto select = [&](std::string_view field, int64_t lo, int64_t hi,
                    int64_t leadCost) {
    MemPool pool;
    QueryState state(pool, *reader, field, lo, hi);
    auto* supplier = state.weight->scorerSupplier(pool, segment);
    EXPECT_NE(supplier, nullptr);
    SkipStats::reset();
    SkipStats::enabled = true;
    Query::Scorer* scorer = buildScorerForTests(pool, *supplier, leadCost);
    SkipStats::enabled = false;
    return std::tuple{collect(scorer),
                      SkipStats::numericPredicateSparseVerifyArms,
                      SkipStats::numericPredicateComplementArms,
                      SkipStats::numericPredicatePointsArms,
                      SkipStats::numericPredicateZoneArms,
                      dynamic_cast<NumericPredicateQuery::PredicateScorer<
                          IntColReader::Iterator>*>(scorer) != nullptr};
  };

  auto sparse = select("arm_sorted", 100, 100, 0);
  EXPECT_EQ(std::get<1>(sparse), 1);
  auto points = select("arm_sorted", 100, 100,
                       std::numeric_limits<int64_t>::max());
  EXPECT_EQ(std::get<3>(points), 1);
  auto complement = select("arm_shuffled", 0, 26'000,
                           std::numeric_limits<int64_t>::max());
  EXPECT_EQ(std::get<2>(complement), 1);
  auto indexedZone = select("arm_sorted", 0,
                          IntColReader::BLOCK_SIZE - 1,
                          std::numeric_limits<int64_t>::max());
  EXPECT_EQ(std::get<3>(indexedZone), 0);
  EXPECT_EQ(std::get<4>(indexedZone), 1);
  auto shuffledPoints = select("arm_shuffled", 0, 9'999,
                               std::numeric_limits<int64_t>::max());
  EXPECT_EQ(std::get<3>(shuffledPoints), 1);
  EXPECT_FALSE(std::get<5>(shuffledPoints));
  auto zone = select("arm_scan_sorted_i", 0,
                     IntColReader::BLOCK_SIZE - 1,
                     std::numeric_limits<int64_t>::max());
  EXPECT_EQ(std::get<4>(zone), 1);
  EXPECT_EQ(std::get<3>(zone), 0);
  auto full = select("arm_scan_shuffled_i", 0, 9'999,
                     std::numeric_limits<int64_t>::max());
  EXPECT_TRUE(std::get<5>(full));
  EXPECT_EQ(std::get<3>(full), 0);

  EXPECT_EQ(std::get<0>(sparse), fullScan(*reader, "arm_sorted", 100, 100));
  EXPECT_EQ(std::get<0>(points), std::get<0>(sparse));
  EXPECT_EQ(std::get<0>(complement),
            fullScan(*reader, "arm_shuffled", 0, 26'000));
  EXPECT_EQ(std::get<0>(indexedZone), fullScan(
      *reader, "arm_sorted", 0, IntColReader::BLOCK_SIZE - 1));
  EXPECT_EQ(std::get<0>(shuffledPoints),
            fullScan(*reader, "arm_shuffled", 0, 9'999));
  EXPECT_EQ(std::get<0>(zone), fullScan(
      *reader, "arm_scan_sorted_i", 0, IntColReader::BLOCK_SIZE - 1));
  EXPECT_EQ(std::get<0>(full),
            fullScan(*reader, "arm_scan_shuffled_i", 0, 9'999));

  auto checkScoredArm = [&](std::string_view field, int64_t lo, int64_t hi,
                            int64_t leadCost, bool expectBulk) {
    MemPool pool;
    Query::Context context(pool, *reader);
    NumericPredicateQuery query(field, lo, hi);
    auto* weight = static_cast<NumericPredicateQuery::Weight*>(
        query.createWeight(context, Query::NEED_SCORES, 3.0f));
    auto* supplier = weight->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    auto* scorer = buildScorerForTests(pool, *supplier, leadCost);
    ASSERT_NE(nullptr, scorer);
    EXPECT_FLOAT_EQ(3.0f, scorer->getMaxScore(PostingsReader::END));
    EXPECT_FLOAT_EQ(3.0f,
                    scorer->getMaxScoreForSetup(PostingsReader::END));
    scorer->setMinCompetitiveScore(3.0f);
    ASSERT_NE(PostingsReader::END, scorer->next());
    EXPECT_FLOAT_EQ(3.0f, scorer->score());

    BulkScorer* bulk = supplier->bulkScorer(pool);
    if (!expectBulk) {
      EXPECT_EQ(nullptr, bulk);
      return;
    }
    ASSERT_NE(nullptr, bulk);
    ScoreWindow window;
    bulk->scoreNextWindow(window, nullptr, 0, segment.maxDoc(), 3.0f);
    ASSERT_GT(window.size, 0);
    for (int32_t i = 0; i < window.size; i++) {
      EXPECT_FLOAT_EQ(3.0f, window.scores[(size_t)i]);
    }
  };

  checkScoredArm("arm_sorted", 100, 100, 0, true);  // sparse pull, points bulk
  checkScoredArm("arm_sorted", 100, 100,
                 std::numeric_limits<int64_t>::max(), true);  // points array
  checkScoredArm("arm_sorted", 0, IntColReader::BLOCK_SIZE - 1,
                 std::numeric_limits<int64_t>::max(), true);  // indexed column zones
  checkScoredArm("arm_shuffled", 0, 26'000,
                 std::numeric_limits<int64_t>::max(), true);  // complement
  checkScoredArm("arm_scan_sorted_i", 0,
                 IntColReader::BLOCK_SIZE - 1,
                 std::numeric_limits<int64_t>::max(), true);  // zone map
  checkScoredArm("arm_scan_shuffled_i", 0, 9'999,
                 std::numeric_limits<int64_t>::max(), false);  // full scan
}

TEST_F(NumericRangePointsTest, optionalComplementAndMultiLeafDedup) {
  constexpr int32_t N = 1300;
  CollectionHelper helper;
  const RangeField fields[] = {{"optional_point"}, {"multi_leaf", true}};
  setRangeSchema(helper, fields);

  std::vector<std::vector<int64_t>> optional(N);
  std::vector<std::vector<int64_t>> multi(N);
  auto writer = helper.getIndexWriter();
  Inverter& inverter = writer->obtainInverter();
  auto& optionalHandler = inverter.getIndexHandler("optional_point");
  auto& multiHandler = inverter.getIndexHandler("multi_leaf");
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    if (doc % 4 != 0) {
      optional[(size_t)doc] = {doc};
      optionalHandler.index(inverter, doc);
    }
    multi[(size_t)doc] = doc == 0
        ? std::vector<int64_t>{-10'000, 10'000}
        : std::vector<int64_t>{doc};
    multiHandler.index(inverter, std::span<const int64_t>(multi[(size_t)doc]));
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter);
  writer->commit();
  auto reader = writer->snapshots.readers.getReader();

  auto optionalExpected = oracle(optional, 0, 900);
  EXPECT_EQ(selectedScorer(*reader, "optional_point", 0, 900,
                           std::numeric_limits<int64_t>::max()),
            optionalExpected);
  EXPECT_EQ(materialized(*reader, "optional_point", 0, 900), optionalExpected);

  auto multiExpected = oracle(multi, 9000, 11'000);
  ASSERT_EQ(multiExpected, std::vector<int32_t>{0});
  auto result = selectedScorer(*reader, "multi_leaf", 9000, 11'000,
                               std::numeric_limits<int64_t>::max());
  EXPECT_EQ(result, multiExpected);
  EXPECT_EQ(std::count(result.begin(), result.end(), 0), 1);
}

TEST_F(NumericRangePointsTest, fanoutCostAndArrayBitsetBoundary) {
  constexpr int32_t N = 16;
  CollectionHelper helper;
  const RangeField fields[] = {{"fanout", true}};
  setRangeSchema(helper, fields);

  auto writer = helper.getIndexWriter();
  Inverter& inverter = writer->obtainInverter();
  auto& handler = inverter.getIndexHandler("fanout");
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    std::vector<int64_t> values;
    for (int32_t i = 0; i < 80; i++) values.push_back(1000 + doc * 100 + i);
    if (doc == 0) values.push_back(1);
    if (doc < 2) values.push_back(2);
    handler.index(inverter, std::span<const int64_t>(values));
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter);
  writer->commit();
  auto reader = writer->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];

  MemPool pool;
  QueryState state(pool, *reader, "fanout", 2, 2);
  auto* supplier = state.weight->scorerSupplier(pool, segment);
  ASSERT_NE(supplier, nullptr);
  EXPECT_EQ(supplier->cost(), 2);
  auto* dense = buildScorerForTests(
      pool, *supplier, std::numeric_limits<int64_t>::max());
  EXPECT_NE(dynamic_cast<NumericPredicateQuery::PointsBitScorer*>(dense), nullptr);
  EXPECT_EQ(collect(dense), (std::vector<int32_t>{0, 1}));

  MemPool sparsePool;
  QueryState sparseState(sparsePool, *reader, "fanout", 1, 1);
  auto* sparseSupplier = sparseState.weight->scorerSupplier(sparsePool, segment);
  ASSERT_NE(sparseSupplier, nullptr);
  auto* sparse = buildScorerForTests(
      sparsePool, *sparseSupplier, std::numeric_limits<int64_t>::max());
  EXPECT_NE(dynamic_cast<NumericPredicateQuery::PointsArrayScorer*>(sparse), nullptr);
  EXPECT_EQ(collect(sparse), (std::vector<int32_t>{0}));
}

TEST_F(NumericRangePointsTest, exactCountDuplicatesAndBulkDomain) {
  constexpr int32_t N = 1200;
  CollectionHelper helper;
  const RangeField fields[] = {{"duplicate_endpoint"}, {"domain_point"}};
  setRangeSchema(helper, fields);

  auto writer = helper.getIndexWriter();
  Inverter& inverter = writer->obtainInverter();
  auto& handler = inverter.getIndexHandler("duplicate_endpoint");
  auto& domainHandler = inverter.getIndexHandler("domain_point");
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    handler.index(inverter, doc < 600 ? 7 : 9);
    domainHandler.index(inverter, doc);
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter);
  writer->commit();
  auto reader = writer->snapshots.readers.getReader();
  EXPECT_EQ(exactCount(*reader, "duplicate_endpoint", 7, 7), 600);
  EXPECT_EQ(exactCount(*reader, "duplicate_endpoint", 7, 9), N);

  RAMBitDocSet bitDomain(N);
  std::vector<int32_t> arrayDocs;
  for (int32_t doc = 0; doc < N; doc++) {
    if (doc % 11 == 0) bitDomain.mutableBits().set(doc);
    if (doc % 13 == 0) arrayDocs.push_back(doc);
  }
  ArrDocSet arrayDomain(std::move(arrayDocs));
  auto filter = [](const std::vector<int32_t>& docs, DocSet& domain) {
    std::vector<int32_t> out;
    for (int32_t doc : docs) if (domain.get(doc)) out.push_back(doc);
    return out;
  };
  auto denseExpected = fullScan(*reader, "domain_point", 100, 199);
  EXPECT_EQ(materialized(*reader, "domain_point", 100, 199, &bitDomain),
            filter(denseExpected, bitDomain));
  auto sparseExpected = fullScan(*reader, "domain_point", 100, 110);
  EXPECT_EQ(materialized(*reader, "domain_point", 100, 110, &arrayDomain),
            filter(sparseExpected, arrayDomain));
}

// A doc with several in-range values must surface once from the sparse ARRAY
// materialization (the bitset path dedups structurally; the array path's
// explicit dedup is only reachable when the match count stays under the
// array/bitset threshold, which the randomized corpus rarely hits).
TEST_F(NumericRangePointsTest, arrayPathDedupsMultiValuedDuplicates) {
  constexpr int32_t N = 1400;
  CollectionHelper helper;
  const RangeField fields[] = {{"dup_multi", true}};
  setRangeSchema(helper, fields);

  std::vector<std::vector<int64_t>> values(N);
  auto writer = helper.getIndexWriter();
  Inverter& inverter = writer->obtainInverter();
  auto& handler = inverter.getIndexHandler("dup_multi");
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    values[(size_t)doc] = doc == 3
        ? std::vector<int64_t>{500'000, 500'000, 500'001}
        : std::vector<int64_t>{doc, doc + N};
    handler.index(inverter, std::span<const int64_t>(values[(size_t)doc]));
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter);
  writer->commit();
  auto reader = writer->snapshots.readers.getReader();

  auto expected = oracle(values, 500'000, 500'001);
  ASSERT_EQ(expected, std::vector<int32_t>{3});
  MemPool pool;
  QueryState state(pool, *reader, "dup_multi", 500'000, 500'001);
  auto* supplier = state.weight->scorerSupplier(pool, reader->segments()[0]);
  ASSERT_NE(supplier, nullptr);
  auto* scorer = buildScorerForTests(
      pool, *supplier, std::numeric_limits<int64_t>::max());
  ASSERT_NE(dynamic_cast<NumericPredicateQuery::PointsArrayScorer*>(scorer), nullptr);
  EXPECT_EQ(collect(scorer), expected);
  EXPECT_EQ(materialized(*reader, "dup_multi", 500'000, 500'001), expected);
}

// Query bounds that land strictly inside a gcd step must round toward the
// range (ceil on the lower residual): even-valued leaves probed with odd
// bounds, plus a >32-bit-residual raw leaf probed off-value.  All other test
// data has gcd == 1, which cannot distinguish ceil from floor.
TEST_F(NumericRangePointsTest, boundaryInsideGcdStepAndWideDeltaLeaf) {
  constexpr int32_t N = 200;
  CollectionHelper helper;
  const RangeField fields[] = {{"even_point"}, {"wide_point"}};
  setRangeSchema(helper, fields);

  std::vector<std::vector<int64_t>> even(N);
  std::vector<std::vector<int64_t>> wide(N);
  auto writer = helper.getIndexWriter();
  Inverter& inverter = writer->obtainInverter();
  auto& evenHandler = inverter.getIndexHandler("even_point");
  auto& wideHandler = inverter.getIndexHandler("wide_point");
  for (int32_t doc = 0; doc < N; doc++) {
    inverter.startDoc();
    even[(size_t)doc] = {2 * doc};
    evenHandler.index(inverter, 2 * doc);
    // Deltas exceed 32 bits and the +doc%3 breaks the gcd (a pure doc<<33
    // progression has gcd 2^33 and unit deltas).
    int64_t wideValue = ((int64_t)doc << 33) + doc % 3;
    wide[(size_t)doc] = {wideValue};
    wideHandler.index(inverter, wideValue);
    inverter.finishDoc();
  }
  writer->releaseInverter(inverter);
  writer->commit();
  auto reader = writer->snapshots.readers.getReader();

  for (auto [lo, hi] : {std::pair<int64_t, int64_t>{3, 5}, {3, 4}, {4, 5},
                        {3, 3}, {1, 399}, {-1, 1}, {395, 399}}) {
    auto expected = oracle(even, lo, hi);
    EXPECT_EQ(selectedScorer(*reader, "even_point", lo, hi,
                             std::numeric_limits<int64_t>::max()), expected)
        << "even [" << lo << "," << hi << "]";
    EXPECT_EQ(exactCount(*reader, "even_point", lo, hi),
              (int64_t)expected.size()) << "even [" << lo << "," << hi << "]";
  }
  for (auto [lo, hi] : {std::pair<int64_t, int64_t>{(1LL << 33) + 1, (5LL << 33) - 1},
                        {(1LL << 33) + 1, (5LL << 33) + 1},
                        {3LL << 33, 3LL << 33}}) {
    auto expected = oracle(wide, lo, hi);
    EXPECT_EQ(selectedScorer(*reader, "wide_point", lo, hi,
                             std::numeric_limits<int64_t>::max()), expected)
        << "wide [" << lo << "," << hi << "]";
    EXPECT_EQ(exactCount(*reader, "wide_point", lo, hi),
              (int64_t)expected.size()) << "wide [" << lo << "," << hi << "]";
  }
}

TEST_F(NumericRangePointsTest, missingRangeInsideEnvelopeHasEmptyShape) {
  CollectionHelper helper;
  const RangeField fields[] = {{"fence_gap"}};
  setRangeSchema(helper, fields);
  ASSERT_TRUE(helper.indexAll(
      {flatdoc("id", "zero", "fence_gap", 0),
       flatdoc("id", "ten", "fence_gap", 10)},
      UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();

  MemPool pool;
  QueryState state(pool, *reader, "fence_gap", 5, 5);
  auto* supplier = state.weight->scorerSupplier(
      pool, reader->segments()[0]);
  ASSERT_NE(nullptr, supplier);

  Query::PlanContext buildContext;
  buildContext.demand = Query::Demand::fromLeadCost(
      std::numeric_limits<int64_t>::max());
  Query::ScorerShape shape = supplier->describeScorer(buildContext);
  EXPECT_EQ(Query::MatchState::EMPTY, shape.matchState);
  Query::Scorer* scorer = supplier->resolve(pool, buildContext)->build(pool);
  ASSERT_NE(nullptr, scorer);
  EXPECT_TRUE(collect(scorer).empty());

  buildContext.numericPredicateDisableShapesForTests = true;
  EXPECT_TRUE(supplier->describeScorer(buildContext).hasUnknown());
  EXPECT_EQ(Query::UnresolvedSupplierCause::NUMERIC_GEO,
            supplier->unresolvedScorerCause(buildContext));
}

TEST_F(NumericRangePointsTest, mergedSegmentRetainsPoints) {
  constexpr int32_t DOCS_PER_SEGMENT = 350;
  CollectionHelper helper;
  const RangeField fields[] = {{"merged_range"}};
  setRangeSchema(helper, fields);
  auto writer = helper.getIndexWriter();

  for (int32_t segmentNum = 0; segmentNum < 2; segmentNum++) {
    Inverter& inverter = writer->obtainInverter();
    auto& handler = inverter.getIndexHandler("merged_range");
    for (int32_t doc = 0; doc < DOCS_PER_SEGMENT; doc++) {
      inverter.startDoc();
      handler.index(inverter, segmentNum * DOCS_PER_SEGMENT + doc);
      inverter.finishDoc();
    }
    writer->releaseInverter(inverter);
    writer->commit();
  }
  writer->mergeSegments();
  auto reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(reader->segments().size(), 1);
  const auto& info = fieldInfo(reader->segments()[0], "merged_range");
  ASSERT_NE(nullptr, info.points());
  PointsReader points(reader->segments()[0].postingsReader(), info);
  points.validate();
  EXPECT_EQ(points.leafCount(), 2);
  EXPECT_EQ(points.leafInfo(0).count,
            PointsWriter::DEFAULT_MAX_POINTS_PER_LEAF);
  EXPECT_EQ(selectedScorer(*reader, "merged_range", 20, 59,
                           std::numeric_limits<int64_t>::max()),
            fullScan(*reader, "merged_range", 20, 59));
}

TEST_F(NumericRangePointsTest, mergedPointsMatchFreshRebuild) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  const RangeField fields[] = {{"merge_values_is", true}};
  setRangeSchema(helper, fields);

  std::vector<Doc> source1 = {
      flatdoc("id", "s1-a", "merge_values_is", vec_i(2, 2, 10)),
      flatdoc("id", "s1-b", "merge_values_is", vec_i(14))};
  ASSERT_TRUE(helper.indexAll(source1, UpdateMessage::COMMIT).success);
  auto firstReader = writer->snapshots.readers.getReader();
  ASSERT_EQ(firstReader->segments().size(), 1);
  EXPECT_NE(fieldInfo(firstReader->segments()[0],
                      "merge_values_is").points(), nullptr);
  std::vector<Doc> source2 = {
      flatdoc("id", "s2-a", "merge_values_is", vec_i(4, 8)),
      flatdoc("id", "s2-delete", "merge_values_is", vec_i(12, 12)),
      flatdoc("id", "s2-b", "merge_values_is", vec_i(16, 20))};
  std::vector<Doc> source3 = {
      flatdoc("id", "s3-absent-a"),
      flatdoc("id", "s3-absent-b")};
  std::vector<Doc> source4 = {
      flatdoc("id", "s4-a", "merge_values_is", vec_i(6, 6, 18)),
      flatdoc("id", "s4-b", "merge_values_is", vec_i(22, 26))};
  ASSERT_TRUE(helper.indexAll(source2, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(source3, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(source4, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("s2-delete", UpdateMessage::COMMIT).success);

  auto sourceReader = writer->snapshots.readers.getReader();
  ASSERT_EQ(sourceReader->segments().size(), 4);
  int32_t pointSources = 0;
  int32_t synthesizedSources = 0;
  int32_t absentSources = 0;
  for (auto& segment : sourceReader->segments()) {
    auto info = segment.postingsReader().fieldInfo("merge_values_is");
    if (!info) absentSources++;
    else if (!info->points()) synthesizedSources++;
    else pointSources++;
  }
  EXPECT_EQ(pointSources, 3);
  EXPECT_EQ(synthesizedSources, 0);
  EXPECT_EQ(absentSources, 1);

  writer->mergeSegments();
  auto mergedReader = writer->snapshots.readers.getReader();
  ASSERT_EQ(mergedReader->segments().size(), 1);
  auto& mergedSegment = mergedReader->segments()[0];
  const auto& mergedInfo = fieldInfo(mergedSegment, "merge_values_is");
  ASSERT_NE(nullptr, mergedInfo.points());
  PointsReader mergedPoints(mergedSegment.postingsReader(), mergedInfo);
  mergedPoints.validate();

  CollectionHelper fresh("points_merge_fresh");
  fresh.clear();
  setRangeSchema(fresh, fields);
  std::vector<Doc> liveDocs = {source1[0], source1[1], source2[0], source2[2],
                               source3[0], source3[1], source4[0], source4[1]};
  ASSERT_TRUE(fresh.indexAll(liveDocs, UpdateMessage::COMMIT).success);
  auto freshReader = fresh.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(freshReader->segments().size(), 1);

  auto merged = mergedPoints.readAll();
  auto rebuilt = readPoints(freshReader->segments()[0], "merge_values_is");
  EXPECT_EQ(merged, rebuilt);
  EXPECT_EQ(std::count(merged.begin(), merged.end(),
                       PointsReader::Point{6, 6}), 1); // Default set removes the repeated 6.
  EXPECT_EQ(std::count_if(merged.begin(), merged.end(), [](const auto& point) {
              return point.value == 12;
            }), 0);
  EXPECT_GT(mergedPoints.leafInfo(0).valueGcd, 1);
  EXPECT_EQ(selectedScorer(*mergedReader, "merge_values_is", 5, 19,
                           std::numeric_limits<int64_t>::max()),
            fullScan(*mergedReader, "merge_values_is", 5, 19));
}

// Doubles and nanosecond timestamps through the request path, across two
// flushed segments and after a merge, against a brute-force oracle. The
// timestamps jump by 2^40 every 300 docs, so some leaves hold deltas wider
// than 32 bits.
TEST_F(NumericRangePointsTest, doublesAndNanosecondTimestampsMatchOracle) {
  constexpr int32_t N = 3000;
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& price = schema.field("price");
  price.type = api::FieldDef::FieldClass::DOUBLE;
  price.index = api::FieldDef::IndexMode::RANGE;
  auto& ts = schema.field("ts_ns");
  ts.type = api::FieldDef::FieldClass::INT;
  ts.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());

  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> cents(-500, 1000);
  std::exponential_distribution<double> gap(1e-6);
  std::vector<double> prices;
  std::vector<int64_t> stamps;
  int64_t t = 1'700'000'000'000'000'000;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < N; doc++) {
    t += (int64_t)gap(rng) + (doc % 300 == 299 ? (int64_t)1 << 40 : 0);
    double value = doc % 10 == 0 ? 19.99 : std::round(cents(rng) * 100) / 100;
    if (value == 0) value = 0.01;  // -0.0 and 0.0 are distinct points.
    prices.push_back(value);
    stamps.push_back(t);
    docs.push_back(flatdoc("id", std::to_string(doc), "price", value, "ts_ns", t));
    if (doc == N / 2) {
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
      docs.clear();
    }
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  auto count = [&](const std::string& query) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").exprQuery(query).countLimit().limit(0);
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->getMatchCount();
  };
  auto checkAll = [&] {
    for (auto [lo, hi] : {std::pair{-500.0, 1000.0}, {19.99, 19.99}, {-12.5, 3.75},
                          {0.0, 0.01}, {999.0, 2000.0}, {-1000.0, -499.99}}) {
      auto expected = std::ranges::count_if(prices, [=](double v) { return lo <= v && v <= hi; });
      EXPECT_EQ(expected, count(std::format("price:[{} TO {}]", lo, hi))) << lo << " " << hi;
    }
    for (size_t i = 0; i < 40; i++) {
      size_t a = (size_t)(rng() % N), b = (size_t)(rng() % N);
      int64_t lo = std::min(stamps[a], stamps[b]) + (int64_t)(i % 3) - 1;
      int64_t hi = std::max(stamps[a], stamps[b]) - (int64_t)(i % 2);
      auto expected = std::ranges::count_if(stamps, [=](int64_t v) { return lo <= v && v <= hi; });
      EXPECT_EQ(expected, count(std::format("ts_ns:[{} TO {}]", lo, hi))) << lo << " " << hi;
    }
  };
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  for (auto& segment : reader->segments()) {
    for (auto field : {"price", "ts_ns"}) EXPECT_FALSE(readPoints(segment, field).empty());
  }
  checkAll();
  helper.getIndexWriter()->mergeSegments();
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  EXPECT_EQ((size_t)N, readPoints(reader->segments()[0], "ts_ns").size());
  checkAll();
}
