// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>
#include <string>
#include <vector>

#include "luxir/value/ValueExprParser.h"
#include "test/CollectionHelper.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"
#include "test/SchemaBuilder.h"
#include "test/LocalReq.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class ArenaOwner {
public:
  google::protobuf::Arena* arena = createArena();
  ~ArenaOwner() { releaseArena(arena); }
};

ValueProgram* parseValue(ArenaOwner& memory, Schema& schema, std::string_view expression) {
  ValueExprOptions options{&schema, {}};
  return ValueExprParser(options, *memory.arena).parse(expression);
}

} // namespace

class ValueExprKernelTest : public LuxirTest {};

TEST_F(ValueExprKernelTest, mixedDateUnitsUseExistingPointBatchAndArrayArithmetic) {
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto name : {"stamp", "absent", "whens"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::DATE;
    field.unit = std::string_view(name) == "whens" ? api::FieldDef::DateUnit::MS : api::FieldDef::DateUnit::NS;
    field.multi = std::string_view(name) == "whens" ? api::FieldDef::MultiMode::DEFAULT : api::FieldDef::MultiMode::SINGLE;
  }
  schema.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("stamp", 2000001, "when_dt", 2,
      "whens", vec_i(1, 2)), UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto definition = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;
  for (auto [expression, expected] : {
      std::pair{"stamp-when_dt", 1}, {"def(stamp,when_dt)", 2000001},
      {"def(absent,when_dt)", 2000000}, {"min(stamp,when_dt)", 2000000},
      {"max(when_dt,stamp)", 2000001}, {"min(stamp-whens)", 1}}) {
    SCOPED_TRACE(expression);
    auto* program = parseValue(memory, *definition, expression);
    auto* bound = program->bind(pool, reader->segments()[0], program->resolveFields(pool, *reader));
    auto result = bound->evalPoint(0, 0);
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(expected, result.intValue);
    std::array<int32_t, 1> docs{0};
    std::array<ValueResult, 1> batch;
    bound->evalBatch(docs, {}, batch);
    ASSERT_TRUE(batch[0].valid);
    EXPECT_EQ(expected, batch[0].intValue);
  }
}

TEST_F(ValueExprKernelTest, comparisonsAndConditionalsNormalizeSharedDateOperands) {
  CollectionHelper helper;
  SchemaBuilder builder;
  auto& stamp = builder.field("stamp");
  stamp.type = api::FieldDef::FieldClass::DATE;
  stamp.unit = api::FieldDef::DateUnit::NS;
  builder.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("when_dt", 2, "stamp", 1000000),
                           UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;
  struct Example {
    const char* expression;
    double expected;
    ValueNature nature = ValueNature::NUMBER;
  };
  for (const auto& example : {
      Example{"when_dt > stamp", 1}, {"when_dt >= stamp", 1},
      {"when_dt < stamp", 0}, {"when_dt <= stamp", 0},
      {"when_dt == stamp", 0}, {"when_dt != stamp", 1},
      {"stamp < when_dt", 1}, {"stamp <= when_dt", 1},
      {"stamp > when_dt", 0}, {"stamp >= when_dt", 0},
      {"stamp == when_dt", 0}, {"stamp != when_dt", 1},
      {"when_dt == stamp + 1000000", 1},
      {"max(when_dt, stamp) == when_dt", 1},
      {"if(1, when_dt, stamp)", 2000000, ValueNature::DATE_NS},
      {"if(0, when_dt, stamp)", 1000000, ValueNature::DATE_NS},
      {"1 ? stamp : when_dt", 1000000, ValueNature::DATE_NS},
      {"0 ? stamp : when_dt", 2000000, ValueNature::DATE_NS},
      {"if(stamp, when_dt, when_dt)", 2, ValueNature::DATE_MS},
      {"if(when_dt, when_dt, stamp)", 2000000, ValueNature::DATE_NS},
      {"when_dt * stamp", 2000000}, {"when_dt / stamp", 0.000002},
      {"pow(stamp, when_dt)", 1e12}}) {
    SCOPED_TRACE(example.expression);
    auto* program = parseValue(memory, *schema, example.expression);
    EXPECT_EQ(example.nature, program->root().nature);
    auto* bound = program->bind(pool, reader->segments()[0], program->resolveFields(pool, *reader));
    std::array<int32_t, 1> docs{0};
    std::array<ValueResult, 1> batch;
    bound->evalBatch(docs, {}, batch);
    for (const auto& result : {bound->evalPoint(0, 0), batch[0]}) {
      ASSERT_TRUE(result.valid);
      EXPECT_DOUBLE_EQ(example.expected, result.type == ValueType::DOUBLE
          ? result.doubleValue : (double)result.intValue);
    }
    if (std::string_view(example.expression) == "if(when_dt, when_dt, stamp)") {
      EXPECT_EQ(ValueNature::DATE_MS, program->nodes[program->root().children[0]].nature);
    }
  }
}

TEST_F(ValueExprKernelTest, pointBatchMissingPrecisionReducersAndBounds) {
  CollectionHelper helper;
  constexpr int64_t BIG = 9007199254740993LL;
  helper.index(flatdoc("id_s", "a", "x_i", BIG, "f_f", -1.5f,
                       "values_is", vec_i(-3, 5), "den_i", -1,
                       "values_ds", vec(1.5, -0.25),
                       "overflow_is", vec_i(
                           std::numeric_limits<int64_t>::max(), 1),
                       "divisors_is", vec_i(2, 0, 4),
                       "when_dt", int64_t{1000}), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "b", "f_f", 4.25f,
                       "values_is", vec_i(2, 8, 4), "den_i", 0,
                       "values_ds", vec(2.0),
                       "when_dt", int64_t{3000}), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "c", "x_i", -5, "f_f", 0.0f,
                       "den_i", 1), UpdateMessage::COMMIT);

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;

  ValueProgram* program = parseValue(memory, *schema, "def(x_i,7) + 2 * 1");
  auto bound = program->bind(pool, segment, program->resolveFields(pool, *reader));
  std::array<int64_t, 3> expected{BIG + 2, 9, -3};
  for (int32_t doc = 0; doc < 3; doc++) {
    ValueResult result = bound->evalPoint(doc, 0.0f);
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(ValueType::INT64, result.type);
    EXPECT_EQ(expected[(size_t)doc], result.intValue);
  }
  const ValueBounds& rootBounds = bound->bounds(program->rootNode);
  EXPECT_EQ(BoundsCertainty::BOUNDED, rootBounds.certainty);
  EXPECT_TRUE(rootBounds.mayBeMissing == false);
  EXPECT_LE(rootBounds.intMin, -3);
  EXPECT_GE(rootBounds.intMax, BIG + 2);

  std::array<int32_t, 3> docs{0, 1, 2};
  std::array<ValueResult, 3> batch;
  bound->evalBatch(docs, {}, batch);
  for (size_t i = 0; i < batch.size(); i++) {
    EXPECT_TRUE(batch[i].valid);
    EXPECT_EQ(expected[i], batch[i].intValue);
  }

  ValueProgram* bareColumn = parseValue(memory, *schema, "x_i");
  auto bareBound = bareColumn->bind(pool, segment, bareColumn->resolveFields(pool, *reader));
  std::array<ScalarValueResult, 3> scalarBatch;
  bareBound->evalScalarBatch(docs, scalarBatch);
  ASSERT_TRUE(scalarBatch[0].valid);
  EXPECT_EQ(BIG, scalarBatch[0].intValue);
  EXPECT_FALSE(scalarBatch[1].valid);
  ASSERT_TRUE(scalarBatch[2].valid);
  EXPECT_EQ(-5, scalarBatch[2].intValue);
  for (auto expression : {"1 + log1p(max(0, def(x_i, 4)))",
                          "exp_decay(f_f, 0, 3)",
                          "linear_decay(f_f, 0, 4.7, 0, 0.3)",
                          "def(log1p(max(0, x_i)), log1p(max(0, f_f)))"}) {
    SCOPED_TRACE(expression);
    auto* value = parseValue(memory, *schema, expression);
    auto* evaluator = value->bind(pool, segment, value->resolveFields(pool, *reader));
    evaluator->evalBatch(docs, {}, batch);
    evaluator->evalScalarBatch(docs, scalarBatch);
    for (size_t i = 0; i < docs.size(); i++) {
      auto point = evaluator->evalPoint(docs[i], 0.0f);
      ASSERT_TRUE(point.valid && batch[i].valid && scalarBatch[i].valid);
      EXPECT_EQ(std::bit_cast<uint64_t>(point.doubleValue),
                std::bit_cast<uint64_t>(batch[i].doubleValue));
      EXPECT_EQ(std::bit_cast<uint64_t>(point.doubleValue),
                std::bit_cast<uint64_t>(scalarBatch[i].doubleValue));
    }
  }
  for (auto [expression, expectedValue] : {
           std::pair<std::string_view, double>{"min(values_is)", -3.0},
           {"max(values_is)", 5.0}, {"avg(values_is)", 1.0},
           {"sum(values_is)", 2.0}}) {
    ValueProgram* reducer = parseValue(memory, *schema, expression);
    auto reducerBound = reducer->bind(pool, segment, reducer->resolveFields(pool, *reader));
    ValueResult result = reducerBound->evalPoint(0, 0.0f);
    ASSERT_TRUE(result.valid) << expression;
    double actual = result.type == ValueType::DOUBLE
        ? result.doubleValue : (double)result.intValue;
    EXPECT_DOUBLE_EQ(expectedValue, actual) << expression;
    EXPECT_FALSE(reducerBound->evalPoint(2, 0.0f).valid) << expression;
  }

  ValueProgram* sum = parseValue(memory, *schema, "sum(values_is)");
  auto sumBound = sum->bind(pool, segment, sum->resolveFields(pool, *reader));
  const ValueBounds& sumBounds = sumBound->bounds(sum->rootNode);
  EXPECT_EQ(BoundsCertainty::UNBOUNDED, sumBounds.certainty);
  EXPECT_TRUE(sumBounds.mayBeMissing);
  std::array<int32_t, 3> reducerDocs{0, 1, 2};
  std::array<ValueResult, 3> sumBatch;
  sumBound->evalBatch(reducerDocs, {}, sumBatch);
  ASSERT_TRUE(sumBatch[0].valid);
  EXPECT_EQ(2, sumBatch[0].intValue);
  ASSERT_TRUE(sumBatch[1].valid);
  EXPECT_EQ(14, sumBatch[1].intValue);
  EXPECT_FALSE(sumBatch[2].valid);

  ValueProgram* doubleSum = parseValue(memory, *schema, "sum(values_ds)");
  auto doubleSumBound = doubleSum->bind(pool, segment, doubleSum->resolveFields(pool, *reader));
  EXPECT_DOUBLE_EQ(1.25,
                   doubleSumBound->evalPoint(0, 0.0f).doubleValue);
  EXPECT_FALSE(doubleSumBound->evalPoint(2, 0.0f).valid);
  std::array<ValueResult, 3> doubleSumBatch;
  doubleSumBound->evalBatch(reducerDocs, {}, doubleSumBatch);
  EXPECT_DOUBLE_EQ(1.25, doubleSumBatch[0].doubleValue);
  EXPECT_DOUBLE_EQ(2.0, doubleSumBatch[1].doubleValue);
  EXPECT_FALSE(doubleSumBatch[2].valid);

  ValueProgram* overflow = parseValue(memory, *schema, "sum(overflow_is)");
  auto overflowBound = overflow->bind(pool, segment, overflow->resolveFields(pool, *reader));
  EXPECT_FALSE(overflowBound->evalPoint(0, 0.0f).valid);

  ValueProgram* count = parseValue(memory, *schema, "count(values_is)");
  auto countBound = count->bind(pool, segment, count->resolveFields(pool, *reader));
  const ValueBounds& countBounds = countBound->bounds(count->rootNode);
  ASSERT_EQ(BoundsCertainty::BOUNDED, countBounds.certainty);
  EXPECT_EQ(0, countBounds.intMin);
  EXPECT_EQ(std::numeric_limits<int64_t>::max(), countBounds.intMax);
  EXPECT_FALSE(countBounds.mayBeMissing);
  std::array<ValueResult, 3> countBatch;
  countBound->evalBatch(reducerDocs, {}, countBatch);
  EXPECT_EQ(2, countBatch[0].intValue);
  EXPECT_EQ(3, countBatch[1].intValue);
  EXPECT_EQ(0, countBatch[2].intValue);

  ValueProgram* scalarCount = parseValue(memory, *schema, "count(x_i)");
  auto scalarCountBound = scalarCount->bind(pool, segment, scalarCount->resolveFields(pool, *reader));
  const ValueBounds& scalarCountBounds =
      scalarCountBound->bounds(scalarCount->rootNode);
  ASSERT_EQ(BoundsCertainty::BOUNDED, scalarCountBounds.certainty);
  EXPECT_EQ(0, scalarCountBounds.intMin);
  EXPECT_EQ(1, scalarCountBounds.intMax);
  EXPECT_FALSE(scalarCountBounds.mayBeMissing);
  std::array<ValueResult, 3> scalarCountBatch;
  scalarCountBound->evalBatch(reducerDocs, {}, scalarCountBatch);
  EXPECT_EQ(1, scalarCountBatch[0].intValue);
  EXPECT_EQ(0, scalarCountBatch[1].intValue);
  EXPECT_EQ(1, scalarCountBatch[2].intValue);

  ValueProgram* sparseCount =
      parseValue(memory, *schema, "count(12 / divisors_is)");
  auto sparseCountBound = sparseCount->bind(pool, segment, sparseCount->resolveFields(pool, *reader));
  EXPECT_EQ(2, sparseCountBound->evalPoint(0, 0.0f).intValue);
  EXPECT_EQ(0, sparseCountBound->evalPoint(1, 0.0f).intValue);

  std::array<int64_t, 0> noValues;
  api::Val empty;
  empty.kind = api::ArrInt{noValues};
  using Pair = std::pair<
      std::string_view, ::hpp_proto::indirect_view<api::Val>>;
  std::array<Pair, 1> emptyPairs{{{"empty", {&empty}}}};
  ValueExprOptions emptyOptions{
      schema.get(), api::map_view<
                        std::string_view,
                        ::hpp_proto::indirect_view<api::Val>>{emptyPairs}};
  ValueProgram* emptySum =
      ValueExprParser(emptyOptions, *memory.arena).parse("sum($empty)");
  ValueProgram* emptyCount =
      ValueExprParser(emptyOptions, *memory.arena).parse("count($empty)");
  EXPECT_FALSE(emptySum->bind(pool, segment, emptySum->resolveFields(pool, *reader))->evalPoint(0, 0.0f).valid);
  ValueResult emptyCountValue =
      emptyCount->bind(pool, segment, emptyCount->resolveFields(pool, *reader))->evalPoint(0, 0.0f);
  ASSERT_TRUE(emptyCountValue.valid);
  EXPECT_EQ(0, emptyCountValue.intValue);

  ValueProgram* dividedArray =
      parseValue(memory, *schema, "avg(values_is / den_i)");
  auto dividedArrayBound = dividedArray->bind(pool, segment, dividedArray->resolveFields(pool, *reader));
  EXPECT_DOUBLE_EQ(-1.0,
                   dividedArrayBound->evalPoint(0, 0.0f).doubleValue);
  EXPECT_FALSE(dividedArrayBound->evalPoint(1, 0.0f).valid);
  EXPECT_FALSE(dividedArrayBound->evalPoint(2, 0.0f).valid);

  ValueProgram* sparseDivision =
      parseValue(memory, *schema, "avg(12 / divisors_is)");
  auto sparseDivisionBound = sparseDivision->bind(pool, segment, sparseDivision->resolveFields(pool, *reader));
  ValueResult sparseAverage = sparseDivisionBound->evalPoint(0, 0.0f);
  ASSERT_TRUE(sparseAverage.valid);
  EXPECT_DOUBLE_EQ(4.5, sparseAverage.doubleValue);
  EXPECT_FALSE(sparseDivisionBound->evalPoint(1, 0.0f).valid);

  ValueProgram* floating = parseValue(memory, *schema, "add(f_f,2.0)");
  auto floatingBound = floating->bind(pool, segment, floating->resolveFields(pool, *reader));
  const ValueBounds& floatBounds = floatingBound->bounds(floating->rootNode);
  ASSERT_EQ(BoundsCertainty::BOUNDED, floatBounds.certainty);
  EXPECT_DOUBLE_EQ(0.5, floatBounds.doubleMin);
  EXPECT_DOUBLE_EQ(6.25, floatBounds.doubleMax);

  ValueProgram* date = parseValue(memory, *schema, "when_dt");
  auto dateBound = date->bind(pool, segment, date->resolveFields(pool, *reader));
  const ValueBounds& dateBounds = dateBound->bounds(date->rootNode);
  EXPECT_EQ(1000, dateBounds.intMin);
  EXPECT_EQ(3000, dateBounds.intMax);
  EXPECT_TRUE(dateBounds.mayBeMissing);

  ValueProgram* dateArithmetic =
      parseValue(memory, *schema, "(when_dt + 1000) - when_dt");
  EXPECT_EQ(ValueNature::NUMBER, dateArithmetic->root().nature);
  auto dateArithmeticBound = dateArithmetic->bind(pool, segment, dateArithmetic->resolveFields(pool, *reader));
  EXPECT_EQ(1000, dateArithmeticBound->evalPoint(0, 0.0f).intValue);
  EXPECT_EQ(1000, dateArithmeticBound->evalPoint(1, 0.0f).intValue);
  EXPECT_FALSE(dateArithmeticBound->evalPoint(2, 0.0f).valid);

  ValueProgram* dayBucket =
      parseValue(memory, *schema, "floor(when_dt / 86400000)");
  EXPECT_EQ(ValueNature::NUMBER, dayBucket->root().nature);
  auto dayBucketBound = dayBucket->bind(pool, segment, dayBucket->resolveFields(pool, *reader));
  EXPECT_DOUBLE_EQ(0.0, dayBucketBound->evalPoint(0, 0.0f).doubleValue);
  EXPECT_DOUBLE_EQ(0.0, dayBucketBound->evalPoint(1, 0.0f).doubleValue);
  EXPECT_FALSE(dayBucketBound->evalPoint(2, 0.0f).valid);

  ValueProgram* absent = parseValue(memory, *schema, "absent_i");
  auto absentBound = absent->bind(pool, segment, absent->resolveFields(pool, *reader));
  const ValueBounds& absentBounds = absentBound->bounds(absent->rootNode);
  EXPECT_EQ(BoundsCertainty::UNBOUNDED, absentBounds.certainty);
  EXPECT_TRUE(absentBounds.alwaysMissing);
  EXPECT_FALSE(absentBound->evalPoint(0, 0.0f).valid);
}

TEST_F(ValueExprKernelTest, scalarBatchesMatchPointBitsAcrossDensities) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int i = 0; i < 4096; i++) {
    if (i % 23 == 0) docs.push_back(flatdoc("id", std::to_string(i)));
    else docs.push_back(flatdoc("v_d", 0.00031 * ((i * 3719) % 829), "x_i", i));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments().front();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;
  for (const char* text : {"v_d", "1 + log1p(def(v_d, 0.1))",
                           "linear_decay(v_d, 0.137, 0.081, 0.005, 0.31)",
                           "exp_decay(v_d, 0.137, 0.081, 0.005, 0.31)",
                           "exp_decay(v_d, 0.137, 0.081, 0, 0.5, 0)"}) {
    SCOPED_TRACE(text);
    auto* program = parseValue(memory, *schema, text);
    auto* bound = program->bind(pool, segment, program->resolveFields(pool, *reader));
    std::array<ScalarValueResult, 128> rows;
    std::array<int32_t, 128> candidates;
    for (int stride : {31, 1, 31}) {
      for (size_t i = 0; i < candidates.size(); i++) candidates[i] = (int32_t)i * stride;
      bound->evalScalarBatch(candidates, rows);
      for (size_t i = 0; i < rows.size(); i++) {
        auto point = bound->evalPoint(candidates[i], 0.0f);
        ASSERT_EQ(point.valid, rows[i].valid);
        if (point.valid) {
          EXPECT_EQ(std::bit_cast<uint64_t>(point.doubleValue),
                    std::bit_cast<uint64_t>(rows[i].doubleValue));
        }
      }
    }
  }
}

TEST_F(ValueExprKernelTest, negativeValuesAndRuntimeFiniteGuard) {
  CollectionHelper helper;
  helper.index(flatdoc("id_s", "neg", "x_i", -9, "den_i", -2),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "zero", "x_i", 0, "den_i", 0),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "pos", "x_i", 4, "den_i", 2),
               UpdateMessage::COMMIT);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;

  ValueProgram* abs = parseValue(memory, *schema, "abs(x_i)");
  auto absBound = abs->bind(pool, segment, abs->resolveFields(pool, *reader));
  EXPECT_EQ(9, absBound->evalPoint(0, 0.0f).intValue);
  EXPECT_EQ(0, absBound->evalPoint(1, 0.0f).intValue);

  for (std::string_view expression : {"div(1,den_i)", "1 / den_i"}) {
    ValueProgram* division = parseValue(memory, *schema, expression);
    EXPECT_EQ(ValueType::DOUBLE, division->root().type);
    auto divisionBound = division->bind(pool, segment, division->resolveFields(pool, *reader));
    const ValueBounds& bounds = divisionBound->bounds(division->rootNode);
    EXPECT_EQ(BoundsCertainty::UNBOUNDED, bounds.certainty);
    EXPECT_TRUE(bounds.mayBeMissing);
    EXPECT_DOUBLE_EQ(-0.5,
                     divisionBound->evalPoint(0, 0.0f).doubleValue);
    EXPECT_FALSE(divisionBound->evalPoint(1, 0.0f).valid);
    EXPECT_DOUBLE_EQ(0.5,
                     divisionBound->evalPoint(2, 0.0f).doubleValue);

    std::array<int32_t, 3> docs{0, 1, 2};
    std::array<ValueResult, 3> batch;
    divisionBound->evalBatch(docs, {}, batch);
    EXPECT_TRUE(batch[0].valid);
    EXPECT_FALSE(batch[1].valid);
    EXPECT_TRUE(batch[2].valid);
  }

  ValueProgram* withDefault = parseValue(memory, *schema, "def(1 / den_i, 7)");
  auto defaultBound = withDefault->bind(pool, segment, withDefault->resolveFields(pool, *reader));
  ValueResult defaulted = defaultBound->evalPoint(1, 0.0f);
  ASSERT_TRUE(defaulted.valid);
  EXPECT_DOUBLE_EQ(7.0, defaulted.doubleValue);

  ValueProgram* constantZero = parseValue(memory, *schema, "1 / 0");
  auto constantZeroBound = constantZero->bind(pool, segment, constantZero->resolveFields(pool, *reader));
  const ValueBounds& zeroBounds =
      constantZeroBound->bounds(constantZero->rootNode);
  EXPECT_TRUE(zeroBounds.alwaysMissing);
  EXPECT_FALSE(constantZeroBound->evalPoint(0, 0.0f).valid);
}

TEST_F(ValueExprKernelTest, provenInvalidityIsRejectedAtBind) {
  CollectionHelper helper;
  helper.index(flatdoc("id_s", "zero", "x_i", 0), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "one", "x_i", 1), UpdateMessage::COMMIT);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;

  ValueProgram* logarithm = parseValue(memory, *schema, "log(x_i)");
  try {
    logarithm->bind(pool, segment, logarithm->resolveFields(pool, *reader));
    FAIL() << "expected log bounds failure";
  } catch (const ValueEvaluationError& error) {
    std::string message = error.what();
    EXPECT_NE(message.find("x_i"), std::string::npos) << message;
    EXPECT_NE(message.find("max("), std::string::npos) << message;
    EXPECT_NE(message.find("log1p"), std::string::npos) << message;
  }
}

TEST_F(ValueExprKernelTest, lazyInvaliditySurvivesUntilItsBranchIsSelected) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "x_i", 2, "c_i", 1),
                               flatdoc("id", "b", "c_i", 0)}, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;
  for (auto expression : {"def(x_i, log(-1))", "if(c_i, x_i, log(-1))"}) {
    SCOPED_TRACE(expression);
    auto* program = parseValue(memory, *schema, expression);
    auto* bound = program->bind(pool, reader->segments()[0], program->resolveFields(pool, *reader));
    auto value = bound->evalPoint(0, 0);
    ASSERT_TRUE(value.valid);
    EXPECT_DOUBLE_EQ(2, value.doubleValue);
    EXPECT_THROW(bound->evalPoint(1, 0), ValueEvaluationError);
  }
  for (auto [expression, expected] : {
      std::pair{"if(0, log(-1), 7)", 7}, {"if(1, 7, log(-1))", 7},
      {"def(7, log(-1))", 7}, {"0 && log(-1)", 0}, {"1 || log(-1)", 1}}) {
    SCOPED_TRACE(expression);
    auto* program = parseValue(memory, *schema, expression);
    ASSERT_TRUE(program->constantScalar.has_value());
    auto value = *program->constantScalar;
    EXPECT_DOUBLE_EQ(expected, value.type == ValueType::DOUBLE ? value.doubleValue : (double)value.intValue);
    auto* bound = program->bind(pool, reader->segments()[0], program->resolveFields(pool, *reader));
    EXPECT_TRUE(bound->firstUnboundedNode().empty());
  }
  for (auto expression : {"if(0, log(-1), score)", "def(score, log(-1))",
                          "if(1, score, log(-1))", "(0 && log(-1)) + score",
                          "(1 || log(-1)) * score"}) {
    SCOPED_TRACE(expression);
    auto* program = parseValue(memory, *schema, expression);
    auto* bound = program->bind(pool, reader->segments()[0], program->resolveFields(pool, *reader));
    EXPECT_EQ("score", bound->firstUnboundedNode());
    auto bounds = bound->boundsForScore(ValueBounds::floatingRange(2, 3));
    EXPECT_EQ(BoundsCertainty::BOUNDED, bounds.certainty);
    EXPECT_TRUE(bound->firstUnboundedNode().empty());
    bound->boundsForScore(ValueBounds::unbounded(ValueType::DOUBLE));
    EXPECT_EQ("score", bound->firstUnboundedNode());
  }
  auto* logarithm = parseValue(memory, *schema, "log(score)");
  auto* bound = logarithm->bind(pool, reader->segments()[0], logarithm->resolveFields(pool, *reader));
  EXPECT_EQ(BoundsCertainty::BOUNDED, bound->boundsForScore(ValueBounds::floatingRange(2, 3)).certainty);
  EXPECT_THROW(bound->boundsForScore(ValueBounds::floatingValue(-1)), ValueEvaluationError);
  EXPECT_EQ(BoundsCertainty::BOUNDED, bound->boundsForScore(ValueBounds::floatingRange(2, 3)).certainty);
}

TEST_F(ValueExprKernelTest, strictInvalidityKeepsTheOriginalDiagnostic) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.index(flatdoc("x_i", 2), UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;
  for (std::string operand : {"log(-1)", "sqrt(-1)", "log1p(-2)",
                               "add(9223372036854775807, 1)", "mul(1e308, 1e308)"}) {
    std::string expected;
    for (auto expression : {operand, "count(" + operand + ")", "def(" + operand + ", 0)",
                            "if(" + operand + ", 0, 1)", "pow(1, " + operand + ")",
                            operand + " + score"}) {
      SCOPED_TRACE(expression);
      auto* program = parseValue(memory, *schema, expression);
      EXPECT_FALSE(program->constantScalar.has_value());
      try {
        program->bind(pool, reader->segments()[0], program->resolveFields(pool, *reader));
        FAIL() << "expected invalid bounds";
      } catch (const ValueEvaluationError& error) {
        if (expected.empty()) expected = error.what();
        EXPECT_EQ(expected, error.what());
      }
    }
  }
  for (const auto& function : ValueFunctionRegistry::entries()) {
    for (uint8_t operand = 0; operand < function.maxArity; operand++) {
      if (function.operands[operand].lazy) continue;
      SCOPED_TRACE(function.name);
      ValueNode node;
      node.type = ValueType::DOUBLE;
      std::array<ValueBounds, VALUE_MAX_ARITY> args;
      args.fill(ValueBounds::floatingValue(1));
      args[operand] = ValueBounds::invalid(ValueType::DOUBLE, BoundsInvalidity::DOMAIN_ERROR);
      args[operand].invalidNode = 42;
      auto result = function.bounds(node, {args.data(), function.maxArity});
      EXPECT_EQ(BoundsCertainty::INVALID, result.certainty);
      EXPECT_EQ(42, result.invalidNode);
    }
  }
}

TEST_F(ValueExprKernelTest, scoreBoundsStayUnknownAndPointUsesSuppliedScore) {
  CollectionHelper helper;
  helper.index(flatdoc("id_s", "a", "x_i", 2), UpdateMessage::COMMIT);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;

  ValueProgram* program = parseValue(memory, *schema, "add(score,x_i)");
  auto bound = program->bind(pool, segment, program->resolveFields(pool, *reader));
  EXPECT_EQ(BoundsCertainty::UNBOUNDED, bound->bounds(program->rootNode).certainty);
  ValueBounds scoreInterval = ValueBounds::floatingRange(-2.0, 3.0);
  scoreInterval.minAttained = false;
  scoreInterval.maxAttained = false;
  const ValueBounds& composed = bound->boundsForScore(scoreInterval);
  ASSERT_EQ(BoundsCertainty::BOUNDED, composed.certainty);
  EXPECT_DOUBLE_EQ(0.0, composed.doubleMin);
  EXPECT_DOUBLE_EQ(5.0, composed.doubleMax);
  EXPECT_EQ(&composed, &bound->boundsForScore(scoreInterval));
  ValueResult result = bound->evalPoint(0, 3.5f);
  ASSERT_TRUE(result.valid);
  EXPECT_DOUBLE_EQ(5.5, result.doubleValue);

  ValueProgram* squareRoot = parseValue(memory, *schema, "sqrt(score)");
  auto squareRootBound = squareRoot->bind(pool, segment, squareRoot->resolveFields(pool, *reader));
  EXPECT_EQ(BoundsCertainty::UNBOUNDED,
            squareRootBound->bounds(squareRoot->rootNode).certainty);
  ValueBounds nonNegativeScore = ValueBounds::floatingRange(0.0, 4.0);
  nonNegativeScore.minAttained = false;
  nonNegativeScore.maxAttained = false;
  const ValueBounds& squareRootBounds =
      squareRootBound->boundsForScore(nonNegativeScore);
  ASSERT_EQ(BoundsCertainty::BOUNDED, squareRootBounds.certainty);
  EXPECT_DOUBLE_EQ(0.0, squareRootBounds.doubleMin);
  EXPECT_DOUBLE_EQ(2.0, squareRootBounds.doubleMax);
  ValueBounds negativeScore = ValueBounds::floatingValue(-1.0);
  EXPECT_THROW(squareRootBound->boundsForScore(negativeScore),
               std::runtime_error);
  EXPECT_THROW(squareRootBound->evalPoint(0, -1.0f), std::runtime_error);

  ValueProgram* overflowing = parseValue(memory, *schema, "mul(score,1e308)");
  auto overflowingBound = overflowing->bind(pool, segment, overflowing->resolveFields(pool, *reader));
  EXPECT_THROW(overflowingBound->evalPoint(0, 2.0f), std::runtime_error);
}

TEST_F(ValueExprKernelTest, boundsFlagsSeparateUnknownInvalidAndMissing) {
  const ValueFunction* logarithm = ValueFunctionRegistry::find("log");
  const ValueFunction* multiply = ValueFunctionRegistry::find("mul");
  ASSERT_NE(nullptr, logarithm);
  ASSERT_NE(nullptr, multiply);

  ValueNode logNode;
  logNode.kind = ValueNodeKind::FUNCTION;
  logNode.type = ValueType::DOUBLE;
  logNode.opcode = ValueOpcode::LOG;
  logNode.text = "log";
  std::array<ValueBounds, 1> logInput{ValueBounds::observedInteger(0, 10)};
  ValueBounds invalid = logarithm->boundsPropagate(logNode, logInput);
  EXPECT_EQ(BoundsCertainty::INVALID, invalid.certainty);
  EXPECT_EQ(BoundsInvalidity::DOMAIN_ERROR, invalid.invalidity);

  logInput[0].minAttained = false;
  ValueBounds unknown = logarithm->boundsPropagate(logNode, logInput);
  EXPECT_EQ(BoundsCertainty::UNBOUNDED, unknown.certainty);
  EXPECT_EQ(BoundsInvalidity::NONE, unknown.invalidity);
  EXPECT_FALSE(unknown.alwaysMissing);

  logInput[0] = ValueBounds::unbounded(ValueType::DOUBLE, true, true);
  ValueBounds missing = logarithm->boundsPropagate(logNode, logInput);
  EXPECT_EQ(BoundsCertainty::UNBOUNDED, missing.certainty);
  EXPECT_TRUE(missing.mayBeMissing);
  EXPECT_TRUE(missing.alwaysMissing);

  ValueNode multiplyNode;
  multiplyNode.kind = ValueNodeKind::FUNCTION;
  multiplyNode.type = ValueType::DOUBLE;
  multiplyNode.opcode = ValueOpcode::MUL;
  multiplyNode.text = "mul";
  std::array<ValueBounds, 2> factors{
      ValueBounds::floatingValue(1e308), ValueBounds::floatingValue(2.0)};
  ValueBounds infinite = multiply->boundsPropagate(multiplyNode, factors);
  EXPECT_EQ(BoundsCertainty::INVALID, infinite.certainty);
  EXPECT_EQ(BoundsInvalidity::POSITIVE_INFINITY, infinite.invalidity);
}

TEST_F(ValueExprKernelTest, columnInfinityIsAValueAndNaNIsMissing) {
  CollectionHelper helper;
  helper.index(flatdoc("id_s", "finite", "weight_d", 1.0,
                       "clean_d", 1.0),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "infinite", "weight_d",
                       std::numeric_limits<double>::infinity(),
                       "clean_d", std::numeric_limits<double>::infinity()),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "nan", "weight_d",
                       std::numeric_limits<double>::quiet_NaN()),
               UpdateMessage::COMMIT);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;
  ValueProgram* program = parseValue(memory, *schema, "weight_d");
  BoundValueProgram* bound = program->bind(pool, reader->segments()[0], program->resolveFields(pool, *reader));
  EXPECT_DOUBLE_EQ(1.0, bound->evalPoint(0, 0.0f).doubleValue);
  ValueResult infinite = bound->evalPoint(1, 0.0f);
  ASSERT_TRUE(infinite.valid);
  EXPECT_EQ(std::numeric_limits<double>::infinity(), infinite.doubleValue);
  EXPECT_FALSE(bound->evalPoint(2, 0.0f).valid);

  ValueProgram* minimum = parseValue(memory, *schema, "min(clean_d,0)");
  BoundValueProgram* minimumBound =
      minimum->bind(pool, reader->segments()[0], minimum->resolveFields(pool, *reader));
  EXPECT_DOUBLE_EQ(0.0, minimumBound->evalPoint(0, 0.0f).doubleValue);
  EXPECT_DOUBLE_EQ(0.0, minimumBound->evalPoint(1, 0.0f).doubleValue);
  EXPECT_FALSE(minimumBound->evalPoint(2, 0.0f).valid);

  ValueProgram* maximum = parseValue(
      memory, *schema, "max(clean_d,clean_d)");
  BoundValueProgram* maximumBound =
      maximum->bind(pool, reader->segments()[0], maximum->resolveFields(pool, *reader));
  EXPECT_DOUBLE_EQ(1.0, maximumBound->evalPoint(0, 0.0f).doubleValue);
  EXPECT_EQ(std::numeric_limits<double>::infinity(),
            maximumBound->evalPoint(1, 0.0f).doubleValue);
  EXPECT_FALSE(maximumBound->evalPoint(2, 0.0f).valid);
}

// Check completed sums rather than partial sums, and retain ARRAY repeats.
TEST_F(ValueExprKernelTest, wideArraySumAndAverage) {
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto name : {"ints", "doubles"}) {
    auto& field = schema.field(name);
    field.type = std::string_view(name) == "ints" ? api::FieldDef::FieldClass::INT
                                                 : api::FieldDef::FieldClass::DOUBLE;
    field.multi = api::FieldDef::MultiMode::ARRAY;
  }
  schema.set(helper.collection());
  constexpr int64_t M = INT64_MAX;
  helper.index(flatdoc("ints", vec_i(M, -M, -2),
      "doubles", vec(-1e308, 1e308, -1e308)), UpdateMessage::COMMIT);
  helper.index(flatdoc("ints", vec_i(M, 2, -M, -4),
      "doubles", vec(1e308, -1e308, 1e308)), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("ints", vec_i(M, 1),
      "doubles", vec(1e308, -5e307)), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("ints", vec_i(M, INT64_MIN, 1)), UpdateMessage::COMMIT);
  struct Case { const char* expr; std::array<std::optional<double>, 4> expected; };
  for (int merge = 0; merge < 2; merge++) {
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    auto currentSchema = helper.collection().getSchema();
    ArenaOwner memory;
    MemPool pool;
    for (auto c : std::array{
        Case{"sum(ints)", {-2, -2, std::nullopt, 0}},
        Case{"sum(doubles)", {-1e308, 1e308, 5e307, std::nullopt}},
        Case{"avg(ints)", {-2.0 / 3, -0.5, (double)((__int128)M + 1) / 2, 0}},
        Case{"avg(doubles)", {-1e308 / 3, 1e308 / 3, 2.5e307, std::nullopt}}}) {
      auto* program = parseValue(memory, *currentSchema, c.expr);
      for (auto& segment : reader->segments()) {
        auto* bound = program->bind(pool, segment, program->resolveFields(pool, *reader));
        std::vector<int32_t> docs((size_t)segment.maxDoc());
        std::iota(docs.begin(), docs.end(), 0);
        std::vector<ValueResult> batch(docs.size());
        bound->evalBatch(docs, {}, batch);
        for (int32_t doc : docs) {
          auto expected = c.expected[(size_t)(segment.base + doc)];
          for (auto result : {bound->evalPoint(doc, 0), batch[(size_t)doc]}) {
            ASSERT_EQ(expected.has_value(), result.valid) << c.expr;
            if (expected) {
              EXPECT_DOUBLE_EQ(*expected, result.type == ValueType::INT64
                  ? (double)result.intValue : result.doubleValue) << c.expr;
            }
          }
        }
      }
    }
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").expr("total", "sum(sum(ints))").expr("mean", "avg(sum(ints))");
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(-4, req->responses[0]->proto.ops.at("total")->asInt());
    EXPECT_DOUBLE_EQ(-4.0 / 3, req->responses[0]->proto.ops.at("mean")->asDouble());
    if (!merge) {
      CollectionHelper::UpdateBuilder update;
      update.commit(true, 1);
      ASSERT_TRUE(helper.submit(update).success);
    }
  }
}

TEST_F(ValueExprKernelTest, sortedSetSumsKeepIntegersExactAndRejectFloatingOverflow) {
  CollectionHelper helper;
  helper.index(flatdoc("v_is", vec_i(INT64_MAX, -INT64_MAX, -2),
      "v_ds", vec(1e308, -9e307, -1e308)), UpdateMessage::COMMIT);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;
  auto bind = [&](const char* expr) {
    auto* program = parseValue(memory, *schema, expr);
    return program->bind(pool, reader->segments()[0], program->resolveFields(pool, *reader));
  };
  for (auto [expr, expected] : {std::pair{"sum(v_is)", -2.0}, {"avg(v_is)", -2.0 / 3}}) {
    auto result = bind(expr)->evalPoint(0, 0);
    ASSERT_TRUE(result.valid) << expr;
    EXPECT_DOUBLE_EQ(expected, result.type == ValueType::INT64
        ? (double)result.intValue : result.doubleValue) << expr;
  }
  // Floating sums add in double, as aggregates do: the set's ascending order
  // overflows at -1e308 + -9e307.
  EXPECT_FALSE(bind("sum(v_ds)")->evalPoint(0, 0).valid);
  EXPECT_THROW(bind("avg(v_ds)")->evalPoint(0, 0), ValueEvaluationError);
}

TEST_F(ValueExprKernelTest, nativeDateUnitUsesExistingScalarArrayBatchAndBoundsLanes) {
  CollectionHelper helper;
  SchemaBuilder builder;
  for (auto name : {"stamp", "other", "stamps"}) {
    auto& field = builder.field(name);
    field.type = api::FieldDef::FieldClass::DATE;
    field.unit = api::FieldDef::DateUnit::NS;
    field.multi = std::string_view(name) == "stamps" ? api::FieldDef::MultiMode::DEFAULT : api::FieldDef::MultiMode::SINGLE;
  }
  builder.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "stamp", 1000001, "other", 1000003, "stamps", vec_i(1, 4)),
      flatdoc("id", "b", "stamp", -2, "other", -4, "stamps", vec_i(-4, -2)),
      flatdoc("id", "c", "other", -7)}, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;
  auto& segment = reader->segments()[0];
  auto* scalar = parseValue(memory, *schema, "def(min(stamp,other),0)+1");
  EXPECT_EQ(ValueNature::DATE_NS, scalar->root().nature);
  auto* bound = scalar->bind(pool, segment, scalar->resolveFields(pool, *reader));
  std::array<int32_t, 3> docs{0, 1, 2};
  std::array<int64_t, 3> expected{1000002, -3, 1};
  std::array<ValueResult, 3> batch;
  std::array<ScalarValueResult, 3> compact;
  bound->evalBatch(docs, {}, batch);
  bound->evalScalarBatch(docs, compact);
  for (int32_t doc : docs) {
    ASSERT_TRUE(batch[doc].valid);
    EXPECT_EQ(expected[doc], batch[doc].intValue);
    ASSERT_TRUE(compact[doc].valid);
    EXPECT_EQ(expected[doc], compact[doc].intValue);
    EXPECT_EQ(expected[doc], bound->evalPoint(doc, 0).intValue);
  }
  auto& bounds = bound->bounds(scalar->rootNode);
  EXPECT_EQ(BoundsCertainty::BOUNDED, bounds.certainty);
  EXPECT_LE(bounds.intMin, -3);
  EXPECT_GE(bounds.intMax, 1000002);

  auto* duration = parseValue(memory, *schema, "stamp-other");
  EXPECT_EQ(ValueNature::NUMBER, duration->root().nature);
  auto* difference = duration->bind(pool, segment, duration->resolveFields(pool, *reader));
  EXPECT_EQ(-2, difference->evalPoint(0, 0).intValue);
  EXPECT_EQ(2, difference->evalPoint(1, 0).intValue);
  EXPECT_FALSE(difference->evalPoint(2, 0).valid);

  auto* array = parseValue(memory, *schema, "stamps+1");
  EXPECT_EQ(ValueNature::DATE_NS, array->root().nature);
  auto* elements = array->bind(pool, segment, array->resolveFields(pool, *reader));
  elements->evalBatch(docs, {}, batch);
  std::array<std::vector<int64_t>, 3> values{{{2, 5}, {-3, -1}, {}}};
  for (int32_t doc : docs) {
    if (doc == 2) {
      EXPECT_FALSE(batch[doc].valid);
      continue;
    }
    ASSERT_TRUE(batch[doc].valid);
    EXPECT_EQ(values[doc].size(), batch[doc].array.size);
    for (int64_t i = 0; i < batch[doc].array.size; i++) {
      EXPECT_EQ(values[doc][i], elements->evalArrayElement(batch[doc].array, i).intValue);
    }
  }
  auto* average = parseValue(memory, *schema, "avg(stamps)");
  EXPECT_EQ(ValueNature::DATE_NS, average->root().nature);
  EXPECT_EQ(ValueType::DOUBLE, average->root().type);
  auto* avg = average->bind(pool, segment, average->resolveFields(pool, *reader));
  EXPECT_DOUBLE_EQ(2.5, avg->evalPoint(0, 0).doubleValue);
}

TEST(ValueBoundsTest, rangesRequireAnExplicitAttainmentProof) {
  EXPECT_FALSE(ValueBounds::integerRange(0, 1).minAttained);
  EXPECT_FALSE(ValueBounds::floatingRange(-90, 90).maxAttained);
  EXPECT_TRUE(ValueBounds::integerValue(0).minAttained);
  EXPECT_TRUE(ValueBounds::observedFloating(-1, 1, true).maxAttained);
}

TEST_F(ValueExprKernelTest, disjointOperandsDoNotProveOverflow) {
  CollectionHelper helper;
  helper.index(flatdoc("left_d", 1e308), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("right_d", 1e308), UpdateMessage::COMMIT);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  MemPool pool;
  for (auto expression : {"left_d * right_d", "pow(left_d, right_d)"}) {
    auto* program = parseValue(memory, *schema, expression);
    auto* bound = program->bind(pool, reader->segments()[0], program->resolveFields(pool, *reader));
    EXPECT_FALSE(bound->evalPoint(0, 0).valid);
    EXPECT_FALSE(bound->evalPoint(1, 0).valid);
  }
}

TEST_F(ValueExprKernelTest, monotonicMathUsesIntervalBounds) {
  for (auto name : {"sqrt", "log", "ln", "log1p", "floor", "exp", "ceil", "round", "rint", "trunc",
                    "cbrt", "log2", "log10", "expm1", "to_radians", "to_degrees", "asin", "acos",
                    "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "signum"}) {
    const auto* fn = ValueFunctionRegistry::find(name);
    ASSERT_NE(nullptr, fn);
    ValueNode node;
    node.type = ValueType::DOUBLE;
    node.opcode = fn->opcode;
    std::array<ValueBounds, 1> input{ValueBounds::observedFloating(0.1, 0.9)};
    if (std::string_view(name) == "acosh") input[0] = ValueBounds::observedFloating(1.1, 1.9);
    auto out = fn->bounds(node, input);
    ASSERT_EQ(BoundsCertainty::BOUNDED, out.certainty) << name;
    EXPECT_LE(out.doubleMin, out.doubleMax) << name;
    EXPECT_TRUE(out.minAttained) << name;
    EXPECT_TRUE(out.maxAttained) << name;
  }
  EXPECT_EQ(ValueFunctionRegistry::find("log"), ValueFunctionRegistry::find("ln"));
  for (auto [name, low, high] : {std::tuple{"sqrt", -1.0, 1.0}, {"log", 0.0, 1.0},
                                {"log2", 0.0, 1.0}, {"log10", 0.0, 1.0}, {"log1p", -1.0, 1.0},
                                {"asin", -2.0, 0.0}, {"acos", 0.0, 2.0}, {"atanh", 0.0, 1.0},
                                {"acosh", 0.0, 2.0}, {"exp", 0.0, 1000.0}, {"expm1", 0.0, 1000.0}}) {
    const auto* fn = ValueFunctionRegistry::find(name);
    ValueNode node; node.type = ValueType::DOUBLE; node.opcode = fn->opcode;
    std::array<ValueBounds, 1> input{ValueBounds::floatingRange(low, high)};
    EXPECT_EQ(BoundsCertainty::UNBOUNDED, fn->bounds(node, input).certainty) << name;
    bool highFails = std::string_view(name) == "acos" || std::string_view(name) == "atanh"
        || std::string_view(name) == "exp" || std::string_view(name) == "expm1";
    input[0].minAttained = !highFails;
    input[0].maxAttained = highFails;
    EXPECT_EQ(BoundsCertainty::INVALID, fn->bounds(node, input).certainty) << name;
    input[0].minAttained = highFails;
    input[0].maxAttained = !highFails;
    EXPECT_EQ(BoundsCertainty::UNBOUNDED, fn->bounds(node, input).certainty) << name;
  }
  ValueNode squareRoot;
  squareRoot.type = ValueType::DOUBLE;
  std::array<ValueBounds, 1> mixed{ValueBounds::floatingRange(-1, std::numeric_limits<double>::infinity())};
  mixed[0].maxAttained = true;
  auto out = ValueFunctionRegistry::find("sqrt")->bounds(squareRoot, mixed);
  EXPECT_EQ(BoundsCertainty::INVALID, out.certainty);
  EXPECT_EQ(BoundsInvalidity::POSITIVE_INFINITY, out.invalidity);

}
