// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <latch>
#include <limits>
#include <map>
#include <random>
#include <functional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "luxir/reader/IntColReader.h"
#include "luxir/search/ops/ExprStatsOp.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/value/AggregateExprParser.h"
#include "luxir/util/HyperLogLog.h"
#include "luxir/util/TDigest.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/value/ValueExprParser.h"
#include "test/CanonicalJson.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class ArenaOwner {
public:
  google::protobuf::Arena* arena = createArena();
  ~ArenaOwner() { releaseArena(arena); }
};

auto facetAggregateOverrides() {
  return SearchOverridesGuard(
      forcedFacetFeedStrategy, forcedFacetSubOpInline,
      forcedRequestMemoryMaxBytes,
      facetAggregateStateReservationCounterForTests,
      aggregateExecutionStatsForTests,
      inlineAggregateStatsForTests,
      inlineFacetEntryStatsForTests,
      disableDenseFacetStateForTests, disableAggregateSharingForTests,
      forcedInlineFacetEntryMode,
      forcedRangeFacetBucketDomainByteBudget,
      forcedRangeFacetBindingStateChunkBytes,
      facetBucketBlockCounter);
}

AggregateProgram* parseAggregate(ArenaOwner& memory, Schema& schema,
                                 std::string_view expression,
                                 std::string_view opName = "metric") {
  AggregateExprOptions options{&schema, {}, opName};
  options.shareProducers = !disableAggregateSharingForTests;
  return AggregateExprParser(options, *memory.arena).parse(expression);
}

void expectParseError(ArenaOwner& memory, Schema& schema,
                      std::string_view expression, std::string_view expected,
                      std::string_view opName = "metric") {
  try {
    parseAggregate(memory, schema, expression, opName);
    FAIL() << "expected parse failure for " << expression;
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find(expected), std::string::npos)
        << error.what();
  }
}

BucketScalar evaluate(AggregateProgram& program, IndexReader& reader, IndexReader::Segment& segment) {
  MemPool pool;
  AggregateAccumulator accumulator(program);
  auto fields = resolveAggregateFields(program, pool, reader);
  bindAggregateOrdinals(program, reader, fields);
  std::vector<BoundAggregateInput> bindings =
      bindAggregateInputs(program, pool, segment, fields);
  int32_t maxDoc = segment.maxDoc();
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    for (size_t producer = 0; producer < bindings.size(); producer++) {
      // A value count (value_count, or sum(count(f)) of a bare column) adds
      // each document's value count, as ExprStatsOp does.
      if (BoundValueCounts* counts = bindings[producer].valueCounts) {
        int64_t count = counts->count(doc);
        accumulator.addRawBatch((uint32_t)producer, std::span<const int64_t>(&count, 1), FieldType::INT);
        continue;
      }
      accumulator.add((uint32_t)producer, bindings[producer].evalPoint(doc));
    }
  }
  return accumulator.finish();
}

std::vector<double> indexPercentileData(CollectionHelper& helper, int segments) {
  helper.getIndexWriter()->setMergeFactor(100);
  std::mt19937_64 random(29);
  std::lognormal_distribution<double> distribution(3.0, 1.4);
  std::vector<double> values;
  for (int segment = 0; segment < segments; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 1200; i++) {
      double x = distribution(random);
      values.push_back(x);
      docs.push_back(flatdoc("id", std::to_string(values.size()), "x_d", x,
                            "cat_s", i % 2 == 0 ? "a" : "b"));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  std::sort(values.begin(), values.end());
  return values;
}

void indexSharedSketchData(CollectionHelper& helper) {
  helper.getIndexWriter()->setMergeFactor(100);
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 600; i++) {
      double x = std::exp((double)((i * 7 + segment) % 101) / 10) * (i % 2 ? 100 : 1);
      docs.push_back(flatdoc("id", std::to_string(segment * 600 + i), "x_d", x,
          "y_d", x * 2, "bucket_i", i % 2, "cat_s", i % 2 ? "b" : "a"));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
}

constexpr std::string_view SHARED_SKETCH_OPS = R"json({
  "p50":"percentile(x_d,50)","p95":"percentile(x_d,95)",
  "p99":"percentile(x_d,99)","spread":"percentile(x_d,99)-percentile(x_d,50)"})json";

using SketchResults = std::map<std::string, std::vector<uint64_t>>;

void collectSketchResults(const api::Val& value, const std::string& path, SketchResults& result) {
  auto ops = [&](const auto& children, std::string_view suffix = {}) {
    for (auto& [name, child] : children) {
      collectSketchResults(*child, path + std::string(suffix) + "/" + std::string(name), result);
    }
  };
  if (const auto* number = std::get_if<double>(&value.kind)) {
    result[path] = {(uint64_t)value.kind.index(), std::bit_cast<uint64_t>(*number)};
  } else if (const auto* number = std::get_if<int64_t>(&value.kind)) {
    result[path] = {(uint64_t)value.kind.index(), std::bit_cast<uint64_t>(*number)};
  } else if (value.isNull()) {
    result[path] = {(uint64_t)value.kind.index()};
  } else if (const auto* facet = std::get_if<api::FacetResult>(&value.kind)) {
    ops(facet->ops);
  } else if (const auto* list = std::get_if<api::DocList>(&value.kind)) {
    ops(list->ops);
    if (list->groups) ops(list->groups->ops, "/groups");
  } else if (const auto* array = std::get_if<api::ArrVal>(&value.kind)) {
    result[path] = {(uint64_t)value.kind.index(), array->v.size()};
    for (size_t i = 0; i < array->v.size(); i++) {
      collectSketchResults(array->v[i], path + "/" + std::to_string(i), result);
    }
  } else ADD_FAILURE() << "unexpected metric result at " << path;
}

struct SketchRun {
  SketchResults values;
  size_t peakBytes;
};

SketchRun runSharedSketchRequest(CollectionHelper& helper, std::string_view json,
                                 AggregateExecutionStats& stats, int parallel = 1) {
  SearchOverridesGuard guard(aggregateExecutionStatsForTests);
  aggregateExecutionStatsForTests = &stats;
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(json, req->rawRequest(), req->mr);
  req->collection("main");
  req->execute(parallel);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  SketchResults result;
  if (req->ok()) for (auto& [name, value] : req->responses.back()->proto.ops) {
    collectSketchResults(*value, "/" + std::string(name), result);
  }
  EXPECT_EQ(0u, stats.retainedStateBytes.load());
  return {std::move(result), req->memoryTracker.peak()};
}

// Retain floating bits so the comparison also checks signed zero.
using MetricValue = std::variant<std::monostate, int64_t, uint64_t, std::string>;

struct MetricRun {
  std::map<std::string, MetricValue> values;
  std::vector<std::string> warnings;
  size_t summaryLeaves = 0;
};

// Root sum, avg, min and max of each field, from column summaries or walked.
MetricRun runColumnMetrics(CollectionHelper& helper, std::span<const std::string> fields,
                           bool summaries) {
  SearchOverridesGuard guard(aggregateExecutionStatsForTests, disableColumnSummaryAggregatesForTests);
  AggregateExecutionStats stats;
  aggregateExecutionStatsForTests = &stats;
  disableColumnSummaryAggregatesForTests = !summaries;
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  for (const std::string& field : fields) {
    for (std::string op : {"sum", "avg", "min", "max"}) {
      // sum() rejects dates.
      if (op != "sum" || !field.ends_with("_dt")) root.expr(op + "_" + field, op + "(" + field + ")");
    }
  }
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  MetricRun run;
  if (!req->ok()) return run;
  for (auto& [name, value] : req->responses.back()->proto.ops) {
    MetricValue& out = run.values[std::string(name)];
    if (auto* number = std::get_if<double>(&value->kind)) out = std::bit_cast<uint64_t>(*number);
    else if (auto* integer = std::get_if<int64_t>(&value->kind)) out = *integer;
    else if (auto* text = std::get_if<std::string_view>(&value->kind)) out = std::string(*text);
    else EXPECT_TRUE(value->isNull()) << name;
  }
  for (const auto& warning : req->respWarnings()) run.warnings.emplace_back(warning.message);
  std::sort(run.warnings.begin(), run.warnings.end());
  run.summaryLeaves = stats.summaryLeaves.load();
  return run;
}

} // namespace

class AggregateExprTest : public LuxirTest {};

TEST_F(AggregateExprTest, sharedGrammarLevelsOffsetsAndScoreRejection) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;

  AggregateProgram* expression =
      parseAggregate(memory, *schema, "sum(price_i * 2) + max(foo_i)");
  ASSERT_NE(nullptr, expression->root().function);
  EXPECT_EQ(ValueOpcode::ADD, expression->root().function->opcode);
  ASSERT_EQ(2u, expression->leaves.size());
  EXPECT_EQ(ValueOpcode::MUL, expression->producers[0].input->root().opcode);

  AggregateProgram* functionForms = parseAggregate(
      memory, *schema, "add(sum(price_i), div(max(foo_i), 2))");
  ASSERT_NE(nullptr, functionForms->root().function);
  EXPECT_EQ(ValueOpcode::ADD, functionForms->root().function->opcode);
  EXPECT_EQ(ValueOpcode::DIV,
            functionForms->nodes[functionForms->root().children[1]]
                .function->opcode);
  EXPECT_EQ(ValueOpcode::ADD,
            parseAggregate(memory, *schema, "add(1, sum(price_i))")
                ->root().function->opcode);
  EXPECT_EQ(ValueOpcode::ABS,
            parseAggregate(memory, *schema, "abs(sum(price_i))")
                ->root().function->opcode);
  EXPECT_EQ("floor",
            parseAggregate(memory, *schema,
                           "floor(sum(price_i) / sum(foo_i))")
                ->root().function->name);

  AggregateProgram* nested =
      parseAggregate(memory, *schema, "avg(avg(prices_is))");
  ASSERT_EQ(1u, nested->leaves.size());
  EXPECT_EQ(ValueOpcode::AVG, nested->producers[0].input->root().opcode);

  expectParseError(memory, *schema, "avg(prices_is)",
                   "requires one scalar per document");
  expectParseError(memory, *schema, "avg(prices_is)",
                   ValueFunctionRegistry::arrayReducerNames());
  expectParseError(memory, *schema, "price_i", "must be an aggregate call");
  expectParseError(memory, *schema, "1",
                   "expression contains no aggregate function");
  api::Val constantVar;
  constantVar.kind = int64_t{2};
  using ConstantPair = std::pair<
      std::string_view, ::hpp_proto::indirect_view<api::Val>>;
  std::array<ConstantPair, 1> constantPairs{{{"scale", {&constantVar}}}};
  AggregateExprOptions constantOptions{
      schema.get(),
      api::map_view<std::string_view,
                    ::hpp_proto::indirect_view<api::Val>>{constantPairs},
      "constant"};
  try {
    AggregateExprParser(constantOptions, *memory.arena).parse("$scale");
    FAIL() << "expected aggregate-free variable expression to fail";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find(
                  "expression contains no aggregate function"),
              std::string::npos) << error.what();
  }
  expectParseError(memory, *schema, "sum()", "expects exactly 1 argument");
  expectParseError(memory, *schema, "sum(price_i 2)",
                   "byte 12: expected ')'");
  expectParseError(memory, *schema, "sum(price_i",
                   "byte 11: expected ')'");
  expectParseError(memory, *schema, "sum(price_i, 2)",
                   "expects exactly 1 argument");
  expectParseError(memory, *schema, "sum(price_i + * 2)", "byte 14");
  AggregateProgram* bucketMinimum =
      parseAggregate(memory, *schema, "min(sum(price_i), 2)");
  ASSERT_NE(nullptr, bucketMinimum->root().function);
  EXPECT_EQ(ValueOpcode::MIN, bucketMinimum->root().function->opcode);
  expectParseError(memory, *schema, "def(sum(price_i), 0)",
                   "def() is a per-document value function");
  auto* conditional = parseAggregate(memory, *schema, "sum(price_i) > 0 ? 1 : 2");
  EXPECT_EQ(ValueOpcode::IF, conditional->root().function->opcode);
  AggregateProgram* comparison = parseAggregate(
      memory, *schema, "sum(price_i) >= 1 && exp(avg(price_i)) > 0");
  EXPECT_EQ(ValueOpcode::AND, comparison->root().function->opcode);
  expectParseError(memory, *schema, "avg(score)",
                   "op 'scored': scores are not available",
                   "scored");

  api::Val scale;
  scale.kind = int64_t{2};
  api::Val bias;
  bias.kind = double{0.5};
  using Pair = std::pair<std::string_view,
                         ::hpp_proto::indirect_view<api::Val>>;
  std::array<Pair, 2> pairs{{{"scale", {&scale}}, {"bias", {&bias}}}};
  AggregateExprOptions options{
      schema.get(),
      api::Vars{pairs},
      "vars"};
  AggregateProgram* variables = AggregateExprParser(options, *memory.arena).parse(
      "sum(price_i * $scale) + $bias");
  EXPECT_EQ(BucketValueType::DOUBLE, variables->root().type);
  EXPECT_EQ(ValueNodeKind::VARIABLE,
            variables->producers[0].input->nodes[
                variables->producers[0].input->root().children[1]].kind);
}

TEST_F(AggregateExprTest, bitDomainWalkIncludesLastDocument) {
  constexpr int32_t MAX_DOC = 65;
  RAMBitDocSet domain(MAX_DOC);
  for (int32_t doc : {0, 31, MAX_DOC - 1}) domain.mutableBits().set(doc);

  std::vector<int32_t> docs;
  forEachDomainDoc(&domain, MAX_DOC,
                   [&](int32_t doc) { docs.push_back(doc); });

  EXPECT_EQ((std::vector<int32_t>{0, 31, MAX_DOC - 1}), docs);
}

TEST_F(AggregateExprTest, lazyInvalidDocumentInputsBindBeforeBucketEvaluation) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.index(flatdoc("x_i", 2), UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  for (auto expression : {"sum(def(x_i, log(-1)))", "sum(if(x_i, x_i, log(-1)))"}) {
    SCOPED_TRACE(expression);
    auto* program = parseAggregate(memory, *schema, expression);
    auto result = evaluate(*program, *reader, reader->segments()[0]);
    ASSERT_TRUE(result.valid);
    EXPECT_DOUBLE_EQ(2, result.doubleValue);
  }
  auto* invalid = parseAggregate(memory, *schema, "sum(count(log(-1)))");
  EXPECT_THROW(evaluate(*invalid, *reader, reader->segments()[0]), ValueEvaluationError);
}

TEST_F(AggregateExprTest, documentConstantExpressionsKeepExactIntegerSeeds) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.index(flatdoc("x_i", 2), UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  auto* program = parseAggregate(memory, *schema, "sum(random(9007199254740992 + 1, x_i))");
  auto* input = program->producers[0].input;
  EXPECT_EQ(INT64_C(9007199254740993), input->root().intValue);
  EXPECT_TRUE(evaluate(*program, *reader, reader->segments()[0]).valid);
}

TEST_F(AggregateExprTest, bucketConditionalsSelectResultsAndFailures) {
  CollectionHelper helper;
  SchemaBuilder builder;
  auto& stamp = builder.field("stamp");
  stamp.type = api::FieldDef::FieldClass::DATE;
  stamp.unit = api::FieldDef::DateUnit::NS;
  builder.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("x_i", -5, "when_dt", 2, "stamp", 1000000),
                           UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  struct Example {
    const char* expression;
    double expected;
    ValueNature nature = ValueNature::NUMBER;
  };
  for (const auto& example : {
      Example{"sum(x_i) > 0 && log(sum(x_i)) > 0", 0},
      {"sum(x_i) < 0 || log(sum(x_i)) > 0", 1},
      {"sum(x_i) > 0 ? log(sum(x_i)) : 0", 0},
      {"if(sum(x_i) < 0, sum(x_i), log(sum(x_i)))", -5},
      {"sum(x_i) > 0 ? log(sum(x_i)) : sum(x_i) < 0 ? 7 : 8", 7},
      {"if(sum(x_i) < 0, max(when_dt), max(stamp))", 2000000, ValueNature::DATE_NS},
      {"sum(x_i) > 0 ? max(when_dt) : max(stamp)", 1000000, ValueNature::DATE_NS}}) {
    SCOPED_TRACE(example.expression);
    auto* program = parseAggregate(memory, *schema, example.expression);
    auto result = evaluate(*program, *reader, reader->segments()[0]);
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(AggregateFailure::NONE, result.failure);
    EXPECT_EQ(example.nature, result.nature);
    EXPECT_DOUBLE_EQ(example.expected, result.type == BucketValueType::DOUBLE
        ? result.doubleValue : (double)result.intValue);
  }
  for (auto expression : {"sum(x_i) < 0 && log(sum(x_i)) > 0",
                          "sum(x_i) > 0 || log(sum(x_i)) > 0",
                          "log(sum(x_i)) > 0 && 0", "log(sum(x_i)) > 0 || 1",
                          "if(log(sum(x_i)), 1, 0)", "if(0, 0, log(sum(x_i)))"}) {
    SCOPED_TRACE(expression);
    auto* program = parseAggregate(memory, *schema, expression);
    auto result = evaluate(*program, *reader, reader->segments()[0]);
    EXPECT_FALSE(result.valid);
    EXPECT_EQ(AggregateFailure::NON_FINITE_EXPRESSION, result.failure);
  }
  for (auto expression : {"sum(absent_i) && log(sum(x_i))", "sum(absent_i) || log(sum(x_i))",
                          "if(sum(absent_i), log(sum(x_i)), log(sum(x_i)))",
                          "sum(x_i) < 0 ? sum(absent_i) : 1"}) {
    SCOPED_TRACE(expression);
    auto* program = parseAggregate(memory, *schema, expression);
    auto result = evaluate(*program, *reader, reader->segments()[0]);
    EXPECT_FALSE(result.valid);
    EXPECT_EQ(AggregateFailure::NONE, result.failure);
  }
  auto* wide = parseAggregate(memory, *schema,
      "if(sum(x_i) < 0, 9223372036854775807 + 1, 0) - 1");
  auto result = evaluate(*wide, *reader, reader->segments()[0]);
  ASSERT_TRUE(result.valid);
  EXPECT_EQ(BucketValueType::INT128, result.type);
  EXPECT_EQ((__int128)INT64_MAX, result.intValue);
  auto* conditional = parseAggregate(memory, *schema, "if(0, sum(x_i), 1)");
  AggregateAccumulator accumulator(*conditional);
  accumulator.fail(AggregateFailure::VALUE_EVALUATION);
  EXPECT_EQ(AggregateFailure::VALUE_EVALUATION, accumulator.finish().failure);
}

TEST_F(AggregateExprTest, dateRulesAreResolvedAcrossBothLevels) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;

  EXPECT_EQ(ValueNature::DATE_MS,
            parseAggregate(memory, *schema, "avg(when_dt)")->root().nature);
  EXPECT_EQ(ValueNature::DATE_MS,
            parseAggregate(memory, *schema, "min(when_dt)")->root().nature);
  EXPECT_EQ(ValueNature::DATE_MS,
            parseAggregate(memory, *schema, "max(when_dt)")->root().nature);
  EXPECT_EQ(ValueNature::NUMBER,
            parseAggregate(memory, *schema,
                           "max(when_dt) - min(when_dt)")->root().nature);
  EXPECT_EQ(ValueNature::NUMBER,
            parseAggregate(memory, *schema, "sum(when_dt * 2)")
                ->root().nature);
  EXPECT_EQ(ValueNature::NUMBER,
            parseAggregate(memory, *schema,
                           "div(avg(when_dt), 1000)")->root().nature);

  expectParseError(memory, *schema, "sum(when_dt)",
                   "cannot aggregate a DATE expression");
  expectParseError(memory, *schema, "max(when_dt) + min(when_dt)",
                   "cannot add two DATE");
}

TEST_F(AggregateExprTest, exactSumsMissingDefAndPerDocReducers) {
  CollectionHelper helper;
  constexpr int64_t TWO_TO_53 = int64_t{1} << 53;
  helper.index(flatdoc("id_s", "a", "x_i", TWO_TO_53,
                       "den_i", 2, "zero_i", 2,
                       "values_is", vec_i(1, 3)),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "b", "x_i", 1, "den_i", 3,
                       "zero_i", 0),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "c", "x_i", -TWO_TO_53,
                       "den_i", 5, "zero_i", 4,
                       "values_is", vec_i(5)),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "d", "den_i", 10),
               UpdateMessage::COMMIT);

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  auto eval = [&](std::string_view expression) {
    return evaluate(*parseAggregate(memory, *schema, expression),
                    *reader, reader->segments()[0]);
  };

  BucketScalar exact = eval("sum(x_i)");
  ASSERT_TRUE(exact.valid);
  EXPECT_EQ(BucketValueType::INT128, exact.type);
  EXPECT_EQ((__int128)1, exact.intValue);
  api::Val exactOutput;
  writeAggregateValue(exactOutput, exact);
  EXPECT_EQ(1, exactOutput.asInt());

  AggregateProgram* sumProgram =
      parseAggregate(memory, *schema, "sum(x_i)", "merge");
  AggregateAccumulator left(*sumProgram);
  AggregateAccumulator right(*sumProgram);
  left.add(0, ValueResult::integer(TWO_TO_53));
  right.add(0, ValueResult::integer(1));
  right.add(0, ValueResult::integer(-TWO_TO_53));
  AggregateAccumulator::merge(&left, &right);
  EXPECT_EQ((__int128)1, left.finish().intValue);

  BucketScalar average = eval("avg(x_i)");
  ASSERT_TRUE(average.valid);
  EXPECT_DOUBLE_EQ(1.0 / 3.0, average.doubleValue);

  BucketScalar withDefault = eval("avg(def(x_i,0))");
  ASSERT_TRUE(withDefault.valid);
  EXPECT_DOUBLE_EQ(0.25, withDefault.doubleValue);

  BucketScalar ratio = eval("sum(x_i) / sum(den_i)");
  ASSERT_TRUE(ratio.valid);
  EXPECT_EQ(BucketValueType::DOUBLE, ratio.type);
  EXPECT_DOUBLE_EQ(0.05, ratio.doubleValue);
  EXPECT_DOUBLE_EQ(ratio.doubleValue,
                   eval("div(sum(x_i), sum(den_i))").doubleValue);

  BucketScalar perDocDivision = eval("sum(1 / zero_i)");
  ASSERT_TRUE(perDocDivision.valid);
  EXPECT_DOUBLE_EQ(0.75, perDocDivision.doubleValue);
  EXPECT_DOUBLE_EQ(20.75, eval("sum(def(1 / zero_i, 10))").doubleValue);

  BucketScalar bucketDivision = eval("sum(den_i) / 0");
  EXPECT_FALSE(bucketDivision.valid);
  api::Val bucketDivisionOutput;
  writeAggregateValue(bucketDivisionOutput, bucketDivision);
  EXPECT_TRUE(bucketDivisionOutput.isNull());

  BucketScalar reduced = eval("avg(avg(values_is))");
  ASSERT_TRUE(reduced.valid);
  EXPECT_DOUBLE_EQ(3.5, reduced.doubleValue);

  BucketScalar pooledSum = eval("sum(sum(values_is))");
  ASSERT_TRUE(pooledSum.valid);
  EXPECT_EQ(BucketValueType::INT128, pooledSum.type);
  EXPECT_EQ((__int128)9, pooledSum.intValue);
  BucketScalar pooledAverage =
      eval("sum(sum(values_is)) / sum(count(values_is))");
  ASSERT_TRUE(pooledAverage.valid);
  EXPECT_DOUBLE_EQ(3.0, pooledAverage.doubleValue);
  EXPECT_NE(reduced.doubleValue, pooledAverage.doubleValue);

  BucketScalar missing = eval("sum(absent_i) + 1");
  EXPECT_FALSE(missing.valid);
  api::Val output;
  writeAggregateValue(output, missing);
  EXPECT_TRUE(output.isNull());
}

TEST_F(AggregateExprTest, outputOverflowBecomesContainedFailure) {
  CollectionHelper helper;
  helper.index(flatdoc("id_s", "a", "x_i",
                       std::numeric_limits<int64_t>::max()),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "b", "x_i",
                       std::numeric_limits<int64_t>::max()),
               UpdateMessage::COMMIT);

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  ArenaOwner memory;
  AggregateProgram* program = parseAggregate(memory, *schema, "sum(x_i)", "wide");
  BucketScalar value = evaluate(*program, *reader, reader->segments()[0]);
  EXPECT_FALSE(value.valid);
  EXPECT_EQ(AggregateFailure::INT64_OUTPUT_OVERFLOW, value.failure);

  api::Val output;
  EXPECT_NO_THROW(writeAggregateValue(output, value));
  EXPECT_TRUE(output.isNull());

}

TEST_F(AggregateExprTest, registryEntriesHaveResolvedStateLifecycles) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  for (const AggregateFunction& function : AggregateFunctionRegistry::entries()) {
    EXPECT_NE(nullptr, function.resolve) << function.name;
    EXPECT_LE(1, function.minArguments) << function.name;
    EXPECT_GE(function.maxArguments, function.minArguments) << function.name;
    AggregateProgram* program = parseAggregate(
        memory, *schema, std::string(function.name)
            + (function.minArguments == 2 ? "(price_i, 5)" : "(price_i)"));
    ASSERT_EQ(1u, program->leaves.size());
    const AggregateStateOps& state = program->producers[0].resolved.state;
    EXPECT_GT(state.bytes, 0u) << function.name;
    EXPECT_NE(nullptr, state.init) << function.name;
    EXPECT_NE(nullptr, state.accumulate) << function.name;
    EXPECT_NE(nullptr, state.accumulateBatch) << function.name;
    EXPECT_NE(nullptr, state.accumulateRawPoint) << function.name;
    EXPECT_NE(nullptr, state.accumulateRawBatch) << function.name;
    EXPECT_NE(nullptr, state.merge) << function.name;
    EXPECT_NE(nullptr, state.finish) << function.name;
  }
  for (const ValueFunction& function : ValueFunctionRegistry::entries()) {
    EXPECT_NE(nullptr, function.evalPoint) << function.name;
  }
  for (std::string_view name : {
           "add", "sub", "mul", "div", "neg", "abs", "sqrt", "log",
           "log1p", "floor", "min", "max", "exp", "pow", "lt", "lte",
           "gt", "gte", "eq", "ne", "and", "or", "not", "if"}) {
    const ValueFunction* function = ValueFunctionRegistry::find(name);
    ASSERT_NE(nullptr, function) << name;
    EXPECT_NE(nullptr, function->evalBucketScalar) << name;
  }
  for (std::string_view name : {
           "def", "avg", "sum", "count", "random", "geo_distance"}) {
    const ValueFunction* function = ValueFunctionRegistry::find(name);
    ASSERT_NE(nullptr, function) << name;
    EXPECT_EQ(nullptr, function->evalBucketScalar) << name;
  }
}

TEST_F(AggregateExprTest, cardinalityFlattensValuesAndMapsGlobalOrds) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  helper.indexAll({
      flatdoc("id", "a", "s_ss", vecs("a", "c"), "n_is", vec_i(1, 2), "when_dt", int64_t{10},
              "s_s", "a", "n_i", 1, "n_d", 1.5),
      flatdoc("id", "b", "s_ss", vecs("c"), "n_is", vec_i(2, 3),
              "s_s", "b", "n_i", 2)}, UpdateMessage::COMMIT);
  helper.indexAll({
      flatdoc("id", "c", "s_ss", vecs("b", "c"), "n_is", vec_i(1, 4), "when_dt", int64_t{20},
              "s_s", "a", "n_i", 1, "n_d", 2.5),
      flatdoc("id", "d")}, UpdateMessage::COMMIT);
  helper.indexAll({flatdoc("id", "e", "s_ss", vecs("a"), "n_is", vec_i(2),
                           "s_s", "c", "n_i", 3, "n_d", 1.5)}, UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("strings", "cardinality(s_ss)");
  root.expr("ids", "cardinality(id)");
  root.expr("numbers", "cardinality(n_is)");
  root.expr("computed", "cardinality(n_is * 0)");
  root.expr("dates", "cardinality(when_dt)");
  root.expr("rank", "percentile_rank(when_dt, 10)");
  root.expr("threshold", "cardinality(n_is, $t)");
  root.var("t", {.kind = int64_t{40000}});
  root.expr("single_string", "cardinality(s_s)");
  root.expr("single_int", "cardinality(n_i)");
  root.expr("double_values", "cardinality(n_d,10)");
  auto& selected = root.topDocs("selected").exprQuery("n_i:1").limit(0);
  selected.expr("strings", "cardinality(s_s)");
  selected.expr("numbers", "cardinality(n_is)");
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(3, req->scalar<int64_t>("strings"));
  EXPECT_EQ(5, req->scalar<int64_t>("ids"));
  EXPECT_EQ(4, req->scalar<int64_t>("numbers"));
  EXPECT_EQ(1, req->scalar<int64_t>("computed"));
  EXPECT_EQ(2, req->scalar<int64_t>("dates"));
  EXPECT_DOUBLE_EQ(50, req->scalar<double>("rank"));
  EXPECT_EQ(4, req->scalar<int64_t>("threshold"));
  EXPECT_EQ(3, req->scalar<int64_t>("single_string"));
  EXPECT_EQ(3, req->scalar<int64_t>("single_int"));
  EXPECT_EQ(2, req->scalar<int64_t>("double_values"));
  EXPECT_EQ(1, req->docList("selected")->ops.at("strings")->asInt());
  EXPECT_EQ(3, req->docList("selected")->ops.at("numbers")->asInt());
  EXPECT_EQ(0u, req->memoryTracker.bytes());
  EXPECT_GT(req->memoryTracker.peak(), 0u);
}

TEST_F(AggregateExprTest, countTakesStringAndIdColumns) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  helper.indexAll({
      flatdoc("id", "a", "s_s", "x", "tags_ss", vecs("p", "q", "r"), "n_i", 1),
      flatdoc("id", "b", "tags_ss", vecs("p"), "n_i", 2)}, UpdateMessage::COMMIT);
  helper.indexAll({
      flatdoc("id", "c", "s_s", "y", "n_i", 1),
      flatdoc("id", "d", "s_s", "x", "tags_ss", vecs("q", "s"), "n_i", 2)}, UpdateMessage::COMMIT);
  helper.indexAll({flatdoc("id", "e", "n_i", 1)}, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("strings", "sum(count(s_s))");
  root.expr("tags", "sum(count(tags_ss))");
  root.expr("ids", "sum(count(id))");
  root.expr("tagged", "sum(min(count(tags_ss), 1))");
  auto& facet = root.facet("by_n", "n_i").limit(-1);
  facet.expr("tags", "sum(count(tags_ss))");
  facet.expr("strings", "sum(count(s_s))");
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(3, req->scalar<int64_t>("strings"));
  EXPECT_EQ(6, req->scalar<int64_t>("tags"));
  EXPECT_EQ(5, req->scalar<int64_t>("ids"));
  EXPECT_EQ(3, req->scalar<int64_t>("tagged"));
  const auto* result = req->responses[0]->proto.ops.at("by_n")->facetResult();
  ASSERT_NE(nullptr, result);
  // n_i 1 (a, c, e) comes first, then 2 (b, d).
  const auto& tags = std::get<api::ArrVal>(result->ops.at("tags")->kind).v;
  const auto& strings = std::get<api::ArrVal>(result->ops.at("strings")->kind).v;
  ASSERT_EQ(2u, tags.size());
  EXPECT_EQ(3, tags[0].asInt());
  EXPECT_EQ(3, tags[1].asInt());
  EXPECT_EQ(2, strings[0].asInt());
  EXPECT_EQ(1, strings[1].asInt());

  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  expectParseError(memory, *schema, "sum(abs(s_s))",
                   "a non-numeric column is only valid");
  expectParseError(memory, *schema, "sum(abs(at_p))", "GEO_POINT is not numeric");
  expectParseError(memory, *schema, "cardinality(code_sc)",
                   "requires an indexed STRING or ID column");
}

TEST_F(AggregateExprTest, countReadsStoredValuesOfEveryColumnKind) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  SchemaBuilder schema;
  for (auto [name, indexed, array] : {std::tuple{"set", true, false}, {"array", true, true},
                                      {"raw_set", false, false}, {"raw_array", false, true}}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::STRING;
    if (!indexed) {
      field.index = api::FieldDef::IndexMode::NONE;
      field.column = true;
    }
    field.multi = array ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
  }
  schema.set(helper.collection());
  auto tags = vecs("p", "q", "p");
  auto none = std::vector<std::string>{};
  // In the first segment s_s is single-valued and too sparse for docid
  // indexing, so its ords are addressed by rank.
  helper.indexAll({
      flatdoc("id", "a", "set", tags, "array", tags, "raw_set", tags, "raw_array", tags,
              "at_p", std::vector<double>{1, 2},
              "at_ps", std::vector<std::vector<double>>{{1, 2}, {3, 4}}),
      flatdoc("id", "b", "set", none, "array", none, "raw_array", none,
              "at_p", std::vector<double>{5, 6}),
      flatdoc("id", "c", "s_s", "z")}, UpdateMessage::COMMIT);
  helper.indexAll({flatdoc("id", "d", "s_s", "z"), flatdoc("id", "e", "s_s", "y")},
                  UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  for (const char* name : {"set", "array", "raw_set", "raw_array", "at_p", "at_ps", "s_s"}) {
    root.expr(name, std::string("sum(count(") + name + "))");
  }
  root.expr("distinct", "cardinality(s_s)");
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(2, req->scalar<int64_t>("set"));
  EXPECT_EQ(3, req->scalar<int64_t>("array"));
  EXPECT_EQ(2, req->scalar<int64_t>("raw_set"));
  EXPECT_EQ(3, req->scalar<int64_t>("raw_array"));
  EXPECT_EQ(2, req->scalar<int64_t>("at_p"));
  EXPECT_EQ(2, req->scalar<int64_t>("at_ps"));
  EXPECT_EQ(3, req->scalar<int64_t>("s_s"));
  EXPECT_EQ(2, req->scalar<int64_t>("distinct"));
}

// value_count(f) counts every stored value, as sum(count(f)) does, for every
// type: an ARRAY counts a repeat within a document, a SET holds it once. Every
// route agrees with count() per document: whole match set, a filtered domain,
// bucket domains, column replay, inline and the fused column batch. An empty
// domain counts 0.
TEST_F(AggregateExprTest, valueCountCountsStoredValuesOnEveryRoute) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  SchemaBuilder schema;
  using Class = api::FieldDef::FieldClass;
  using Multi = api::FieldDef::MultiMode;
  for (auto [name, type, multi, indexed] : {std::tuple{"arr_s", Class::STRING, Multi::ARRAY, true},
                                            {"arr_i", Class::INT, Multi::ARRAY, true},
                                            {"arr_ip", Class::IP, Multi::ARRAY, true},
                                            {"raw", Class::STRING, Multi::SET, false},
                                            {"raw_arr", Class::STRING, Multi::ARRAY, false}}) {
    auto& field = schema.field(name);
    field.type = type;
    field.multi = multi;
    if (!indexed) {
      field.index = api::FieldDef::IndexMode::NONE;
      field.column = true;
    }
  }
  schema.set(helper.collection());
  // e's long array holds 70 values.
  std::vector<std::string> cycle;
  for (int i = 0; i < 70; i++) cycle.push_back(i % 3 == 0 ? "k" : i % 3 == 1 ? "l" : "m");
  helper.indexAll({
      flatdoc("id", "a", "cat_s", "x", "tags_ss", vecs("p", "q", "p"), "arr_s", vecs("p", "q", "p"),
              "raw", vecs("p", "q", "p"), "raw_arr", vecs("p", "q", "p"), "n_is", vec_i(1, 2, 2),
              "arr_i", vec_i(1, 2, 2), "arr_ip", vecs("10.0.0.1", "::1", "::ffff:10.0.0.1"),
              "n_i", 1, "s_s", "u", "d_d", 1.5),
      flatdoc("id", "b", "cat_s", "y", "tags_ss", vecs("r"), "arr_s", vecs("r", "s", "t"),
              "n_is", vec_i(3), "n_i", 2),
      flatdoc("id", "c", "cat_s", "x", "tags_ss", vecs("p", "s"), "arr_s", vecs("p", "p"),
              "arr_i", vec_i(5, 5, 5), "s_s", "v")}, UpdateMessage::COMMIT);
  helper.indexAll({
      flatdoc("id", "d", "cat_s", "y", "arr_s", vecs("z", "z"), "raw", vecs("z"), "raw_arr", vecs("z", "z"),
              "arr_ip", vecs("::1", "::1"), "d_d", 2.5),
      flatdoc("id", "e", "cat_s", "x", "tags_ss", vecs("q"), "arr_s", cycle, "raw_arr", cycle,
              "arr_i", vec_i(7), "n_i", 3, "s_s", "w"),
      flatdoc("id", "f", "cat_s", "z")}, UpdateMessage::COMMIT);
  ASSERT_TRUE(helper.deleteById("c", UpdateMessage::COMMIT).success);
  std::vector<std::string> fields{"tags_ss", "arr_s", "raw", "raw_arr", "arr_ip", "n_is", "arr_i", "n_i",
                                  "s_s", "d_d", "id"};
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  auto& selected = root.topDocs("selected").exprQuery("cat_s:x").limit(0);
  auto& none = root.topDocs("none").exprQuery("cat_s:nothing").limit(0);
  auto addOps = [&](auto& target) {
    for (const auto& field : fields) {
      target.expr("vc_" + field, "value_count(" + field + ")");
      target.expr("sc_" + field, "sum(count(" + field + "))");
      target.expr("ref_" + field, "sum(count(" + field + ") * 1)");
    }
  };
  addOps(root);
  addOps(selected);
  addOps(none);
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  for (const auto& field : fields) {
    SCOPED_TRACE(field);
    const auto& filtered = req->docList("selected")->ops;
    EXPECT_EQ(req->scalar<int64_t>("ref_" + field), req->scalar<int64_t>("vc_" + field));
    EXPECT_EQ(req->scalar<int64_t>("ref_" + field), req->scalar<int64_t>("sc_" + field));
    EXPECT_EQ(filtered.at("ref_" + field)->asInt(), filtered.at("vc_" + field)->asInt());
    EXPECT_EQ(filtered.at("ref_" + field)->asInt(), filtered.at("sc_" + field)->asInt());
    // An empty domain counts 0 for value_count and sum(count(f)).
    EXPECT_TRUE(req->docList("none")->ops.at("ref_" + field)->isNull());
    EXPECT_EQ(0, req->docList("none")->ops.at("sc_" + field)->asInt());
    EXPECT_EQ(0, req->docList("none")->ops.at("vc_" + field)->asInt());
  }
  // c is deleted. A set holds a document's repeat once (["p", "q", "p"] in a
  // counts 2); an array of any type counts every repeat.
  EXPECT_EQ(4, req->scalar<int64_t>("vc_tags_ss"));
  EXPECT_EQ(3, req->scalar<int64_t>("vc_raw"));       // a p q, d z
  EXPECT_EQ(3, req->scalar<int64_t>("vc_n_is"));
  EXPECT_EQ(78, req->scalar<int64_t>("vc_arr_s"));    // a 3, b 3, d 2, e 70
  EXPECT_EQ(75, req->scalar<int64_t>("vc_raw_arr"));  // a 3, d 2, e 70
  EXPECT_EQ(5, req->scalar<int64_t>("vc_arr_ip"));    // a 3, d 2
  EXPECT_EQ(4, req->scalar<int64_t>("vc_arr_i"));
  EXPECT_EQ(5, req->scalar<int64_t>("vc_id"));
  const auto& filtered = req->docList("selected")->ops;
  EXPECT_EQ(73, filtered.at("vc_arr_s")->asInt());    // a 3, e 70
  EXPECT_EQ(73, filtered.at("vc_raw_arr")->asInt());
  EXPECT_EQ(3, filtered.at("vc_arr_ip")->asInt());

  auto facetValues = [&](bool native, FacetSubOpInlineMode mode, FacetFeedStrategy feed,
                         size_t* keyedBatches = nullptr) {
    SearchOverridesGuard guard(forcedFacetSubOpInline, forcedFacetFeedStrategy,
                               inlineFacetEntryStatsForTests);
    forcedFacetSubOpInline = mode;
    forcedFacetFeedStrategy = feed;
    InlineFacetEntryStats stats;
    inlineFacetEntryStatsForTests = &stats;
    auto req = localReq(helper.getSearchEngine());
    auto& facet = req->collection("main").facet("f", "cat_s").limit(-1);
    for (const auto& field : fields) {
      facet.expr(field, native ? "value_count(" + field + ")" : "sum(count(" + field + ") * 1)");
    }
    facet.expr("avg", "avg(n_i)");
    req->execute(-1);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
    std::map<std::string, std::vector<int64_t>> values;
    for (const auto& id : std::get<api::ColStr>(result->bucket_ids->kind).v) {
      values["ids"].push_back(id == "x" ? 0 : id == "y" ? 1 : 2);
    }
    for (const auto& field : fields) {
      for (const auto& value : std::get<api::ArrVal>(result->ops.at(field)->kind).v) {
        values[field].push_back(value.asInt());
      }
    }
    if (keyedBatches != nullptr) *keyedBatches = stats.keyedBatches.load();
    return values;
  };
  auto counted = facetValues(false, FacetSubOpInlineMode::SORT_KEY_ONLY,
                             FacetFeedStrategy::BUCKET_DOMAINS);
  auto expected = facetValues(true, FacetSubOpInlineMode::SORT_KEY_ONLY,
                              FacetFeedStrategy::BUCKET_DOMAINS);
  EXPECT_EQ((std::vector<int64_t>{3, 1, 0}), expected.at("tags_ss"));  // x: a, e; y: b, d; z: f
  EXPECT_EQ((std::vector<int64_t>{73, 5, 0}), expected.at("arr_s"));
  EXPECT_EQ((std::vector<int64_t>{73, 2, 0}), expected.at("raw_arr"));
  EXPECT_EQ((std::vector<int64_t>{3, 2, 0}), expected.at("arr_ip"));
  EXPECT_EQ((std::vector<int64_t>{4, 0, 0}), expected.at("arr_i"));
  EXPECT_EQ(counted, expected);
  size_t fused = 0;
  EXPECT_EQ(expected, facetValues(true, FacetSubOpInlineMode::AUTO, FacetFeedStrategy::AUTO, &fused));
  EXPECT_GT(fused, 0u);
  EXPECT_EQ(expected, facetValues(true, FacetSubOpInlineMode::ALL, FacetFeedStrategy::AUTO));
  EXPECT_EQ(expected, facetValues(true, FacetSubOpInlineMode::SORT_KEY_ONLY,
                                  FacetFeedStrategy::BUCKET_DOMAINS));
  EXPECT_EQ(expected, facetValues(true, FacetSubOpInlineMode::SORT_KEY_ONLY,
                                  FacetFeedStrategy::STRING_COLUMN_REPLAY));
  {
    SearchOverridesGuard guard(disableKeyedInlineBatchesForTests);
    disableKeyedInlineBatchesForTests = true;
    EXPECT_EQ(expected, facetValues(true, FacetSubOpInlineMode::ALL, FacetFeedStrategy::AUTO));
  }

  // Range facets fold value counts into their count pass, arrays included.
  auto rangeValues = [&](bool native, FacetSubOpInlineMode mode, size_t* keyedBatches) {
    SearchOverridesGuard guard(forcedFacetSubOpInline, inlineFacetEntryStatsForTests);
    forcedFacetSubOpInline = mode;
    InlineFacetEntryStats stats;
    inlineFacetEntryStatsForTests = &stats;
    auto req = localReq(helper.getSearchEngine());
    auto& facet = req->collection("main").rangeFacet("f", "n_i").range(0, 5, 1).mincount(0);
    for (const auto& field : fields) {
      facet.expr(field, native ? "value_count(" + field + ")" : "sum(count(" + field + "))");
    }
    req->execute(-1);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
    std::map<std::string, std::vector<int64_t>> values;
    for (const auto& field : fields) {
      for (const auto& value : std::get<api::ArrVal>(result->ops.at(field)->kind).v) {
        values[field].push_back(value.asInt());
      }
    }
    *keyedBatches = stats.keyedBatches.load();
    return values;
  };
  for (bool native : {true, false}) {
    SCOPED_TRACE(native);
    size_t domainBatches = 0;
    size_t passBatches = 0;
    auto domains = rangeValues(native, FacetSubOpInlineMode::SORT_KEY_ONLY, &domainBatches);
    EXPECT_EQ(domains, rangeValues(native, FacetSubOpInlineMode::AUTO, &passBatches));
    EXPECT_EQ(0u, domainBatches);
    EXPECT_GT(passBatches, 0u);
  }

  // A collapse group ranks by the metric through the same inline fold.
  auto collapse = localReq(helper.getSearchEngine());
  parseQueryRequest(R"JSON({"query":{"all":true},"limit":10,"collapse":{"field":"cat_s","sort":"n desc",
      "ops":{"n":"value_count(tags_ss)","a":"value_count(arr_s)"}},"fields":["id"],
      "document_format":"rows"})JSON", collapse->rawRequest(), collapse->mr);
  collapse->collection("main");
  collapse->execute(1);
  ASSERT_TRUE(collapse->ok()) << collapse->errorMsg();
  auto groupValues = [&](const std::string& name) {
    std::vector<int64_t> values;
    for (const auto& value : std::get<api::ArrVal>(collapse->docList()->groups->ops.at(name)->kind).v) {
      values.push_back(value.asInt());
    }
    return values;
  };
  EXPECT_EQ((std::vector<int64_t>{3, 1, 0}), groupValues("n"));
  EXPECT_EQ((std::vector<int64_t>{73, 5, 0}), groupValues("a"));

  auto parseSchema = Schema::createDefaultSchema();
  ArenaOwner memory;
  expectParseError(memory, *parseSchema, "value_count(n_i, 3)", "value_count");
}

// sum(count(f)) over a bare column lowers to value_count(f) and shares its
// state; count() of any other argument is still evaluated per document.
// valueCountCountsStoredValuesOnEveryRoute checks the results.
TEST_F(AggregateExprTest, sumOfCountsLowersToValueCount) {
  auto parseSchema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* program = parseAggregate(memory, *parseSchema,
      "sum(count(tags_ss)) + value_count(tags_ss) + sum(count(tags_ss)) + sum(count(n_is) * 2)");
  ASSERT_EQ(2u, program->producers.size());
  EXPECT_TRUE(program->producers[0].countsColumnValues());
  EXPECT_EQ("value_count", program->producers[0].function->name);
  EXPECT_FALSE(program->producers[1].countsColumnValues());
}

// A native value count agrees with count() per document, repeats included,
// on every column shape and domain: dense and sparse, single and multi-valued, NaN (not a
// value) in a segment's FLOAT or DOUBLE column, deletes, and filters of every
// density, at the root and under a facet.
TEST_F(AggregateExprTest, valueCountsMatchCountPerDocumentOnEveryDomain) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  SchemaBuilder schema;
  using Class = api::FieldDef::FieldClass;
  for (auto [name, type] : {std::pair{"arr_d", Class::DOUBLE}, {"arr_i", Class::INT}, {"arr_s", Class::STRING},
                            {"raw_s", Class::STRING}}) {
    auto& field = schema.field(name);
    field.type = type;
    field.multi = api::FieldDef::MultiMode::ARRAY;
    if (name == std::string_view("raw_s")) {
      // arr_s again, column-only.
      field.index = api::FieldDef::IndexMode::NONE;
      field.column = true;
    }
  }
  schema.set(helper.collection());
  double nan = std::numeric_limits<double>::quiet_NaN();
  constexpr int32_t perSegment = 1500;
  std::vector<std::string> deleted;
  // Deletes only in the first segment: the second is walked as a whole.
  auto deletes = [&](int32_t i) { return i < perSegment && i % 97 == 0; };
  for (int32_t segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int32_t i = segment * perSegment; i < (segment + 1) * perSegment; i++) {
      // NaN only in the second segment.
      bool nans = segment == 1;
      Doc doc = flatdoc("id", std::to_string(i), "half_s", i % 2 ? "a" : "b", "some_s", i % 25 ? "b" : "a",
                        "rare_s", i % 200 ? "b" : "a", "d_d", nans && i % 7 == 0 ? nan : (double)i);
      if (i % 3 == 0) doc.push_back({"sp_d", (double)i});
      if (i % 11 == 0) doc.push_back({"f_f", nans ? (float)nan : (float)i});
      if (i % 2 == 0) doc.push_back({"arr_d", std::vector<double>{(double)i, nans && i % 10 == 0 ? nan : 1.0, 1.0}});
      if (i % 4 != 3) doc.push_back({"arr_i", std::vector<int64_t>((size_t)(1 + i % 4), i % 9)});
      if (i % 5 == 0) doc.push_back({"s_i", (int64_t)i});
      if (i % 3 != 1) {
        std::vector<std::string> tags;
        for (int32_t j = 0; j <= i % 3; j++) tags.push_back("t" + std::to_string((i + (i % 2 ? 0 : j)) % 10));
        doc.push_back({"arr_s", tags});
        doc.push_back({"raw_s", tags});
      }
      if (deletes(i)) deleted.push_back(std::to_string(i));
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteByIds(deleted, UpdateMessage::COMMIT).success);
  std::vector<std::string> fields{"d_d", "sp_d", "f_f", "arr_d", "arr_i", "s_i", "arr_s", "raw_s"};
  // arr_s and raw_s repeat a tag within a document (odd i), and arr_i an
  // integer: each repeat counts.

  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  auto addOps = [&](auto& target) {
    for (const auto& field : fields) {
      target.expr("sc_" + field, "sum(count(" + field + "))");
      target.expr("vc_" + field, "value_count(" + field + ")");
      target.expr("ref_" + field, "sum(count(" + field + ") * 1)");
    }
  };
  addOps(root);
  std::map<std::string, std::string> domains{
      {"all", ""}, {"half", "half_s:b"}, {"some", "some_s:a"}, {"rare", "rare_s:a"}, {"none", "rare_s:nothing"}};
  for (const auto& [name, query] : domains) {
    if (!query.empty()) addOps(root.topDocs(name).exprQuery(query).limit(0));
  }
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  for (const auto& [name, query] : domains) {
    const auto& ops = name == "all" ? req->responses[0]->proto.ops : req->docList(name)->ops;
    for (const auto& field : fields) {
      SCOPED_TRACE(name + " " + field);
      const api::Val& reference = *ops.at("ref_" + field);
      if (name == "none") {
        // value_count and sum(count(f)) of an empty domain are 0.
        EXPECT_TRUE(reference.isNull());
        EXPECT_EQ(0, ops.at("sc_" + field)->asInt());
        EXPECT_EQ(0, ops.at("vc_" + field)->asInt());
        continue;
      }
      if (name != "rare") {
        EXPECT_GT(reference.asInt(), 0);
      }
      EXPECT_EQ(reference.asInt(), ops.at("sc_" + field)->asInt());
      EXPECT_EQ(reference.asInt(), ops.at("vc_" + field)->asInt());
    }
  }

  // Per bucket, inline and fused, a bucket without values counts 0.
  auto facetValues = [&](std::string_view form, FacetSubOpInlineMode mode) {
    SearchOverridesGuard guard(forcedFacetSubOpInline);
    forcedFacetSubOpInline = mode;
    auto req = localReq(helper.getSearchEngine());
    auto& facet = req->collection("main").facet("f", "some_s").limit(-1);
    for (const auto& field : fields) facet.expr(field, fmt::format(fmt::runtime(form), field));
    req->execute(-1);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
    std::map<std::string, std::vector<int64_t>> values;
    for (const auto& id : std::get<api::ColStr>(result->bucket_ids->kind).v) values["ids"].push_back(id == "a");
    for (const auto& field : fields) {
      for (const auto& value : std::get<api::ArrVal>(result->ops.at(field)->kind).v) values[field].push_back(value.asInt());
    }
    return values;
  };
  auto expected = facetValues("sum(count({}) * 1)", FacetSubOpInlineMode::SORT_KEY_ONLY);
  EXPECT_EQ(expected, facetValues("sum(count({}))", FacetSubOpInlineMode::AUTO));
  EXPECT_EQ(expected, facetValues("sum(count({}))", FacetSubOpInlineMode::ALL));
  EXPECT_EQ(expected, facetValues("sum(count({}))", FacetSubOpInlineMode::SORT_KEY_ONLY));
  for (auto mode : {FacetSubOpInlineMode::AUTO, FacetSubOpInlineMode::ALL, FacetSubOpInlineMode::SORT_KEY_ONLY}) {
    EXPECT_EQ(expected, facetValues("value_count({})", mode));
  }
}

TEST_F(AggregateExprTest, countAndCardinalitySeeNoValuesInAColumnEmptiedByMerge) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "a", "s_s", "x", "tags_ss", vecs("p", "q")),
                   flatdoc("id", "b")}, UpdateMessage::COMMIT);
  helper.indexAll({flatdoc("id", "c")}, UpdateMessage::COMMIT);
  ASSERT_TRUE(helper.deleteById("a", UpdateMessage::COMMIT).success);
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);

  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("strings", "sum(count(s_s))");
  root.expr("tags", "sum(count(tags_ss))");
  root.expr("distinct", "cardinality(s_s)");
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(0, req->scalar<int64_t>("strings"));
  EXPECT_EQ(0, req->scalar<int64_t>("tags"));
  EXPECT_EQ(0, req->scalar<int64_t>("distinct"));
}

TEST_F(AggregateExprTest, cardinalityEstimatesMatchExactRandomSets) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  std::mt19937_64 random(5);
  std::set<int64_t> users, values;
  for (int segment = 0; segment < 4; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 6000; i++) {
      int64_t user = (int64_t)(random() % 20000);
      int64_t value = (int64_t)(random() % 50000);
      users.insert(user);
      values.insert(value);
      docs.push_back(flatdoc("id", std::to_string(segment * 6000 + i),
          "user_s", "u" + std::to_string(user), "value_i", value));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("users", "cardinality(user_s)");
  root.expr("numbers", "cardinality(value_i)");
  root.expr("users_exact", "cardinality(user_s,40000)");
  root.expr("numbers_exact", "cardinality(value_i,40000)");
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_NEAR((double)users.size(), (double)req->scalar<int64_t>("users"), users.size() * 0.065);
  EXPECT_NEAR((double)values.size(), (double)req->scalar<int64_t>("numbers"), values.size() * 0.065);
  EXPECT_EQ((int64_t)users.size(), req->scalar<int64_t>("users_exact"));
  EXPECT_EQ((int64_t)values.size(), req->scalar<int64_t>("numbers_exact"));
  EXPECT_EQ(0u, req->memoryTracker.bytes());
}

TEST_F(AggregateExprTest, ordinalAggregateBatchesMatchPerValueInputs) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  std::mt19937_64 random(11);
  std::set<std::string> all, tagged;
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 5000; i++) {
      std::string user = "u" + std::to_string(random() % (segment == 2 ? 300 : 9000));
      std::string tag = "t" + std::to_string(random() % 50);
      all.insert(user);
      if (i % 4 == 0) tagged.insert(user);
      docs.push_back(flatdoc("id", std::to_string(segment * 5000 + i), "user_s", user,
          "tags_ss", vecs(tag, tag + "x", user), "quarter_i", i % 4, "cat_s", i % 3 ? "a" : "b"));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  auto guard = facetAggregateOverrides();
  SearchOverridesGuard ordGuard(disableOrdinalAggregateBatchesForTests, disableCardinalityOrdSetsForTests);
  disableCardinalityOrdSetsForTests = true;
  std::array<std::string, 4> cases{
    R"json({"ops":{"users":"cardinality(user_s)","exact":"cardinality(user_s,40000)",
      "tags":"cardinality(tags_ss)","ids":"cardinality(id,40000)"}})json",
    R"json({"ops":{"q":{"top_docs":{"limit":0,"query":"quarter_i:0","ops":{
      "users":"cardinality(user_s)","exact":"cardinality(user_s,40000)"}}}}})json",
    R"json({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":{
      "users":"cardinality(user_s)","tags":"cardinality(tags_ss,40000)"}}}}})json",
    R"json({"ops":{"f":{"field_facet":{"field":"quarter_i","limit":2,"ops":{
      "users":"cardinality(user_s)"}}}}})json"};
  for (const std::string& json : cases) {
    SCOPED_TRACE(json);
    AggregateExecutionStats baselineStats, batchStats;
    disableOrdinalAggregateBatchesForTests = true;
    auto baseline = runSharedSketchRequest(helper, json, baselineStats);
    disableOrdinalAggregateBatchesForTests = false;
    auto batched = runSharedSketchRequest(helper, json, batchStats, -1);
    EXPECT_FALSE(batched.values.empty());
    EXPECT_EQ(baseline.values, batched.values);
  }

  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(cases[1], req->rawRequest(), req->mr);
  req->collection("main");
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ((int64_t)tagged.size(), req->docList("q")->ops.at("exact")->asInt());
  auto root = localReq(helper.getSearchEngine());
  parseQueryRequest(cases[0], root->rawRequest(), root->mr);
  root->collection("main");
  root->execute(false);
  ASSERT_TRUE(root->ok()) << root->errorMsg();
  EXPECT_EQ((int64_t)all.size(), root->scalar<int64_t>("exact"));
  EXPECT_EQ(15000, root->scalar<int64_t>("ids"));
}

TEST_F(AggregateExprTest, cardinalityOrdSetsCountLiveValuesAcrossDomains) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  using Values = std::array<std::set<std::string>, 3>;
  Values all, selected;
  std::array<Values, 3> buckets;
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 1400; i++) {
      int doc = segment * 1400 + i;
      std::string id = std::to_string(doc), user = "u" + id;
      auto tags = vecs(user, "shared", "tag" + std::to_string(i % 300));
      bool missing = i % 7 == 0, deleted = i == 10;
      docs.push_back(missing
          ? flatdoc("id", id, "bucket_i", i % 3, "cat_s", std::to_string(i % 3))
          : flatdoc("id", id, "user_s", user, "tags_ss", tags,
                    "bucket_i", i % 3, "cat_s", std::to_string(i % 3)));
      if (deleted) continue;
      auto record = [&](Values& values) {
        values[2].insert(id);
        if (!missing) {
          values[0].insert(user);
          values[1].insert(tags.begin(), tags.end());
        }
      };
      record(all);
      record(buckets[(size_t)(i % 3)]);
      if (i % 3 == 0) record(selected);
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  for (int segment = 0; segment < 3; segment++) {
    ASSERT_TRUE(helper.deleteById(std::to_string(segment * 1400 + 10), UpdateMessage::COMMIT).success);
  }
  auto guard = facetAggregateOverrides();
  SearchOverridesGuard ordGuard(disableCardinalityOrdSetsForTests);
  disableCardinalityOrdSetsForTests = false;
  auto metrics = [](auto& cursor) {
    cursor.expr("users", "cardinality(user_s,0)");
    cursor.expr("tags", "cardinality(tags_ss,0)");
    cursor.expr("ids", "cardinality(id,0)");
  };
  for (int parallel : {0, -1}) {
    auto req = localReq(helper.getSearchEngine());
    auto& root = req->collection("main");
    metrics(root);
    auto& q = root.topDocs("q").exprQuery("bucket_i:0").limit(0);
    metrics(q);
    auto& strings = root.facet("strings", "cat_s").limit(-1);
    metrics(strings);
    auto& numbers = root.facet("numbers", "bucket_i").limit(-1);
    metrics(numbers);
    // One-doc ID buckets stay buffered while the root and larger buckets promote.
    root.facet("tiny", "id").limit(2).expr("ids", "cardinality(id,0)");
    req->execute(parallel);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    std::array<const char*, 3> names{"users", "tags", "ids"};
    for (size_t metric = 0; metric < names.size(); metric++) {
      EXPECT_EQ((int64_t)all[metric].size(), req->scalar<int64_t>(names[metric]));
      EXPECT_EQ((int64_t)selected[metric].size(), req->docList("q")->ops.at(names[metric])->asInt());
      for (const char* name : {"strings", "numbers"}) {
        const auto& facet = *req->responses[0]->proto.ops.at(name)->facetResult();
        auto values = std::get<api::ArrVal>(facet.ops.at(names[metric])->kind).v;
        ASSERT_EQ(3u, values.size());
        for (size_t bucket = 0; bucket < values.size(); bucket++) {
          int64_t key = std::string_view(name) == "strings"
              ? std::stoll(std::string(std::get<api::ColStr>(facet.bucket_ids->kind).v[bucket]))
              : std::get<api::ColInt>(facet.bucket_ids->kind).v[bucket];
          EXPECT_EQ((int64_t)buckets[(size_t)key][metric].size(), values[bucket].asInt());
        }
      }
    }
    const auto& tiny = *req->responses[0]->proto.ops.at("tiny")->facetResult();
    const auto& counts = std::get<api::ArrVal>(tiny.ops.at("ids")->kind).v;
    ASSERT_EQ(2u, counts.size());
    for (const auto& count : counts) EXPECT_EQ(1, count.asInt());
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

TEST_F(AggregateExprTest, cardinalityOrdSetsMergeWithSetsAndSketches) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* program = parseAggregate(memory, *schema, "cardinality(s_s,0)");
  auto* plain = parseAggregate(memory, *schema, "cardinality(x_i,0)");
  constexpr size_t SET_BYTES = 256 * 1024;
  constexpr int64_t NUM_ORDS = 65536;
  auto sequence = [](int64_t start, size_t size) {
    std::vector<int64_t> values(size);
    for (size_t i = 0; i < size; i++) values[i] = start + (int64_t)i;
    return values;
  };
  const std::array<int64_t, 3> small{2000, 2001, 2001}, small2{2001, 2002, 2002};
  auto full = sequence(0, 1024), full2 = sequence(512, 1024);
  struct Case {
    const char* name;
    std::span<const int64_t> left, right;
    size_t leftCap = SET_BYTES, rightCap = SET_BYTES;
    bool hll = false;
  };
  const std::array<Case, 8> cases{{
      {"buffer+buffer", small, small2},
      {"buffer+set", small, full}, {"set+buffer", full, small},
      {"set+set", full, full2},
      {"set+HLL", full, full2, SET_BYTES, 0, true},
      {"HLL+set", full, full2, 0, SET_BYTES, true},
      {"buffer+HLL", small, full2, SET_BYTES, 0, true},
      {"HLL+buffer", full, small, 0, SET_BYTES, true}}};
  for (const auto& entry : cases) {
    SCOPED_TRACE(entry.name);
    RequestMemTracker tracker(0);
    RequestMemResource resource(tracker, "ordinal merges");
    {
      AggregateAccumulator left(*program, &resource), right(*program, &resource), baseline(*plain, &resource);
      left.addOrdBatch(0, entry.left, NUM_ORDS, entry.leftCap);
      right.addOrdBatch(0, entry.right, NUM_ORDS, entry.rightCap);
      if (std::string_view(entry.name) == "buffer+buffer") {
        EXPECT_LT(resource.bytes(), (size_t)NUM_ORDS / 8);
      }
      AggregateAccumulator::merge(&left, &right);
      if (entry.hll) {
        baseline.addRawBatch(0, entry.left, FieldType::INT);
        baseline.addRawBatch(0, entry.right, FieldType::INT);
        EXPECT_EQ(baseline.finish().intValue, left.finish().intValue);
      } else {
        std::set<int64_t> exact(entry.left.begin(), entry.left.end());
        exact.insert(entry.right.begin(), entry.right.end());
        EXPECT_EQ((int64_t)exact.size(), (int64_t)left.finish().intValue);
      }
    }
    EXPECT_EQ(0u, tracker.bytes());
  }
  for (auto values : {std::span<const int64_t>(small), std::span<const int64_t>(full)}) {
    RequestMemTracker tracker(0);
    RequestMemResource resource(tracker, "ordinal point transition");
    {
      AggregateAccumulator actual(*program, &resource), baseline(*plain, &resource);
      actual.addOrdBatch(0, values, NUM_ORDS, SET_BYTES);
      baseline.addRawBatch(0, values, FieldType::INT);
      actual.add(0, ValueResult::integer(5000));
      baseline.add(0, ValueResult::integer(5000));
      EXPECT_EQ(baseline.finish().intValue, actual.finish().intValue);
    }
    EXPECT_EQ(0u, tracker.bytes());
  }
}

TEST_F(AggregateExprTest, cardinalityOrdBuffersPromoteOnMerge) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* program = parseAggregate(memory, *schema, "cardinality(s_s,0)");
  bool promoted = false;
  for (size_t count = 1; count < 1024 && !promoted; count *= 2) {
    RequestMemTracker tracker(0);
    RequestMemResource resource(tracker, "ordinal buffer promotion");
    {
      std::vector<int64_t> first(count), second(count);
      for (size_t i = 0; i < count; i++) { first[i] = (int64_t)i; second[i] = (int64_t)(count + i); }
      AggregateAccumulator left(*program, &resource), right(*program, &resource);
      left.addOrdBatch(0, first, 65536, 256 * 1024);
      right.addOrdBatch(0, second, 65536, 256 * 1024);
      size_t before = resource.bytes();
      AggregateAccumulator::merge(&left, &right);
      promoted = before < 65536u / 8 && resource.bytes() >= 65536u / 8;
      EXPECT_EQ((int64_t)(count * 2), (int64_t)left.finish().intValue);
    }
    EXPECT_EQ(0u, tracker.bytes());
  }
  EXPECT_TRUE(promoted);
}

TEST_F(AggregateExprTest, cardinalityOrdSetChargeFallsBackWithoutRetrying) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* program = parseAggregate(memory, *schema, "cardinality(s_s,0)");
  auto* plain = parseAggregate(memory, *schema, "cardinality(x_i,0)");
  RequestMemTracker tracker(1024), baselineTracker(0);
  RequestMemResource resource(tracker, "ordinal fallback"), baselineResource(baselineTracker, "baseline");
  {
    AggregateAccumulator actual(*program, &resource), baseline(*plain, &baselineResource);
    std::array<int64_t, 1024> ords;
    for (size_t i = 0; i < ords.size(); i++) ords[i] = (int64_t)i;
    actual.addOrdBatch(0, ords, 65536, 256 * 1024);
    baseline.addRawBatch(0, ords, FieldType::INT);
    size_t peak = tracker.peak(), bytes = resource.bytes();
    EXPECT_LT(peak, 65536u / 8);
    actual.addOrdBatch(0, ords, 65536, 256 * 1024);
    EXPECT_EQ(peak, tracker.peak());
    EXPECT_EQ(bytes, resource.bytes());
    EXPECT_EQ(baseline.finish().intValue, actual.finish().intValue);
  }
  EXPECT_EQ(0u, tracker.bytes());
  EXPECT_EQ(0u, baselineTracker.bytes());
}

TEST_F(AggregateExprTest, cardinalityLargeOrdSpacesBoundTheBuffer) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* program = parseAggregate(memory, *schema, "cardinality(s_s,40000)");
  auto* plain = parseAggregate(memory, *schema, "cardinality(x_i,40000)");
  RequestMemTracker tracker(4096);
  RequestMemResource resource(tracker, "large ordinal space");
  {
    AggregateAccumulator actual(*program, &resource), baseline(*plain, &resource);
    constexpr int64_t NUM_ORDS = int64_t{1} << 40;
    std::array<int64_t, 2> high{(int64_t{1} << 32) + 1, (int64_t{1} << 32) + 2};
    actual.addOrdBatch(0, high, NUM_ORDS, 256 * 1024);
    EXPECT_LT(resource.bytes(), 256u);
    EXPECT_EQ(2, (int64_t)actual.finish().intValue);
    std::array<int64_t, 64> low;
    for (size_t i = 0; i < low.size(); i++) low[i] = (int64_t)i;
    actual.addOrdBatch(0, low, NUM_ORDS, 256 * 1024);
    baseline.addRawBatch(0, high, FieldType::INT);
    baseline.addRawBatch(0, low, FieldType::INT);
    EXPECT_EQ(66, (int64_t)actual.finish().intValue);
    EXPECT_EQ(baseline.finish().intValue, actual.finish().intValue);
    EXPECT_LT(tracker.peak(), 4096u);
  }
  EXPECT_EQ(0u, tracker.bytes());
}

TEST_F(AggregateExprTest, sketchRowsSkipNonFiniteValuesAndCanonicalizeZero) {
  CollectionHelper helper;
  double nan = std::numeric_limits<double>::quiet_NaN();
  double inf = std::numeric_limits<double>::infinity();
  for (double x : {-0.0, 0.0, 7.0, nan, inf, -inf}) {
    helper.index(flatdoc("id", std::to_string(std::bit_cast<uint64_t>(x)),
                         "x_d", x, "x_f", (float)x), UpdateMessage::NO_COMMIT);
  }
  helper.commit();
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("d", "cardinality(x_d)");
  root.expr("f", "cardinality(x_f)");
  root.expr("r", "percentile_rank(x_d, 0)");
  root.expr("rf", "percentile_rank(x_f, 0)");
  root.expr("expr", "cardinality(def(other_d, x_d))");
  root.expr("pd", "percentile(x_d, 50)");
  root.expr("pf", "percentile(x_f, 50)");
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(2, req->scalar<int64_t>("d"));
  EXPECT_EQ(2, req->scalar<int64_t>("f"));
  EXPECT_EQ(2, req->scalar<int64_t>("expr"));
  EXPECT_DOUBLE_EQ(100.0 * (2.0 / 3.0), req->scalar<double>("r"));
  EXPECT_DOUBLE_EQ(100.0 * (2.0 / 3.0), req->scalar<double>("rf"));
  EXPECT_DOUBLE_EQ(0, req->scalar<double>("pd"));
  EXPECT_DOUBLE_EQ(0, req->scalar<double>("pf"));
  EXPECT_TRUE(req->respWarnings().empty());
}

TEST_F(AggregateExprTest, exactRanksKeepMixedNumericComparisonsExact) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  struct Example { std::string_view expression; ValueResult value; double expected; };
  for (const auto& example : {
      Example{"percentile_rank(x_i, 9007199254740992.0)", ValueResult::integer(9007199254740993LL), 0},
      Example{"percentile_rank(x_i, 9007199254740993)", ValueResult::integer(9007199254740993LL), 100},
      Example{"percentile_rank(x_i, 9223372036854775808.0)", ValueResult::integer(INT64_MAX), 100},
      Example{"percentile_rank(x_i, -9223372036854775808.0)", ValueResult::integer(INT64_MIN), 100},
      Example{"percentile_rank(x_i, -1.5)", ValueResult::integer(-1), 0},
      Example{"percentile_rank(x_d, 9223372036854775807)", ValueResult::floating(0x1p63), 0},
      Example{"percentile_rank(x_d, -9223372036854775808)", ValueResult::floating(-0x1p63), 100},
      Example{"percentile_rank(x_d, 9007199254740993)", ValueResult::floating(9007199254740992.0), 100},
      Example{"percentile_rank(x_f, 0.1)", ValueResult::floating((double)0.1f), 100},
      Example{"percentile_rank(x_f + 0, 0.1)", ValueResult::floating((double)0.1f), 0}}) {
    auto* program = parseAggregate(memory, *schema, example.expression);
    AggregateAccumulator accumulator(*program);
    accumulator.add(0, example.value);
    EXPECT_DOUBLE_EQ(example.expected, accumulator.finish().doubleValue) << example.expression;
  }
  auto* program = parseAggregate(memory, *schema, "percentile_rank(x_i, 5)");
  AggregateAccumulator overflow(*program);
  overflow.add(0, ValueResult::integer(5));
  for (int i = 0; i < 64; i++) AggregateAccumulator::merge(&overflow, &overflow);
  EXPECT_EQ(AggregateFailure::COUNT_OVERFLOW, overflow.finish().failure);
  std::vector<int64_t> raw;
  std::vector<ScalarValueResult> values;
  for (int i = 0; i < 2000; i++) {
    raw.push_back(i % 10);
    values.push_back(ScalarValueResult::integer(i % 10));
  }
  AggregateAccumulator batch(*program), column(*program);
  batch.addBatch(0, values);
  column.addRawBatch(0, raw, FieldType::INT);
  AggregateAccumulator::merge(&batch, &column);
  EXPECT_DOUBLE_EQ(60, batch.finish().doubleValue);
}

TEST_F(AggregateExprTest, floatRankThresholdMatchesRangeCoercion) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "1", "x_f", 0.1f),
                   flatdoc("id", "2", "x_f", 0.2f)}, UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.topDocs("q").exprQuery("x_f:[* TO 0.1]").countLimit().limit(0);
  root.expr("bare", "percentile_rank(x_f, 0.1)");
  root.expr("variable", "percentile_rank(x_f, $v)");
  root.var("v", {.kind = 0.1});
  root.expr("computed", "percentile_rank(x_f + 0, 0.1)");
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1, req->getMatchCount());
  EXPECT_DOUBLE_EQ(50, req->scalar<double>("bare"));
  EXPECT_DOUBLE_EQ(50, req->scalar<double>("variable"));
  EXPECT_DOUBLE_EQ(0, req->scalar<double>("computed"));
}

TEST_F(AggregateExprTest, podProgramsKeepUnchargedAccumulatorStorage) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "1", "x_i", 10),
                   flatdoc("id", "2", "x_i", 20)}, UpdateMessage::COMMIT);
  auto guard = facetAggregateOverrides();
  forcedRequestMemoryMaxBytes = 1;
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("existing", "sum(x_i) + avg(x_i) + min(x_i) + max(x_i)");
  root.expr("rank", "percentile_rank(x_i, 10)");
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_DOUBLE_EQ(75, req->scalar<double>("existing"));
  EXPECT_DOUBLE_EQ(50, req->scalar<double>("rank"));
  EXPECT_EQ(0u, req->memoryTracker.peak());
}

TEST_F(AggregateExprTest, cardinalityAndRanksPreserveInt64ColumnValues) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "1", "x_i", 9007199254740992LL),
                   flatdoc("id", "2", "x_i", 9007199254740993LL),
                   flatdoc("id", "3", "x_i", INT64_MAX)}, UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("c", "cardinality(x_i)");
  root.expr("r", "percentile_rank(x_i,9007199254740992.0)");
  root.expr("computed", "percentile_rank(x_i + 0,9007199254740993)");
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(3, req->scalar<int64_t>("c"));
  EXPECT_DOUBLE_EQ(100.0 / 3, req->scalar<double>("r"));
  EXPECT_DOUBLE_EQ(100.0 * (2.0 / 3), req->scalar<double>("computed"));
}

TEST_F(AggregateExprTest, sketchRowsValidateArgumentsCapabilitiesAndEmptyResults) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  for (std::string_view expression : {"cardinality(x_i, -1)", "cardinality(x_i, 40001)",
                                     "cardinality(x_i, 1.5)"}) {
    expectParseError(memory, *schema, expression, "integer in [0, 40000]");
  }
  expectParseError(memory, *schema, "cardinality(x_sc)", "indexed STRING or ID");
  expectParseError(memory, *schema, "cardinality(x_t)", "value expression is not supported on text field");
  expectParseError(memory, *schema, "cardinality(x_i, x_i)", "numeric constants");
  expectParseError(memory, *schema, "percentile_rank(x_s, 1)", "numeric expression");
  expectParseError(memory, *schema, "percentile_rank(x_i, 1, 2)", "arguments");
  auto* cardinality = parseAggregate(memory, *schema, "cardinality(x_i, 0)");
  EXPECT_FALSE(cardinality->producers[0].resolved.state.inlineCapable);
  EXPECT_NE(nullptr, cardinality->producers[0].resolved.state.destroy);
  EXPECT_EQ(0, (int64_t)AggregateAccumulator(*cardinality).finish().intValue);
  auto* rank = parseAggregate(memory, *schema, "percentile_rank(x_i, 1)");
  EXPECT_TRUE(rank->producers[0].resolved.state.inlineCapable);
  EXPECT_FALSE(AggregateAccumulator(*rank).finish().valid);
  EXPECT_FALSE(parseAggregate(memory, *schema, "sum(x_d)")->producers[0].resolved.state.orderSensitive);
  EXPECT_FALSE(parseAggregate(memory, *schema, "sum(x_i)")->producers[0].resolved.state.orderSensitive);
}

TEST_F(AggregateExprTest, indirectStatesReleaseFailedAddsAndMerges) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* two = parseAggregate(memory, *schema, "cardinality(x_i) + cardinality(y_i)");
  RequestMemTracker small(sizeof(HyperLogLog));
  RequestMemResource initResource(small, "test aggregates");
  {
    AggregateAccumulator accumulator(*two, &initResource);
    EXPECT_EQ(0u, small.bytes());
    EXPECT_THROW(accumulator.add(0, ValueResult::integer(1)), ResourceExhaustedError);
    EXPECT_EQ(sizeof(HyperLogLog), small.bytes());
    EXPECT_THROW(accumulator.add(1, ValueResult::integer(1)), ResourceExhaustedError);
  }
  EXPECT_EQ(0u, small.bytes());
  auto* program = parseAggregate(memory, *schema, "cardinality(x_i, 1)");
  RequestMemTracker tracker(4096);
  RequestMemResource resource(tracker, "test aggregates");
  {
    AggregateAccumulator left(*program, &resource), right(*program, &resource);
    left.add(0, ValueResult::integer(1));
    right.add(0, ValueResult::integer(2));
    size_t reserved = tracker.ceiling() - tracker.bytes();
    tracker.charge(reserved, "test aggregates", "other live state");
    EXPECT_THROW(AggregateAccumulator::merge(&left, &right), ResourceExhaustedError);
    tracker.release(reserved);
    left.fail(AggregateFailure::VALUE_EVALUATION);
  }
  EXPECT_EQ(0u, tracker.bytes());
}

TEST_F(AggregateExprTest, emptyCardinalityStatesDoNotAllocate) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* program = parseAggregate(memory, *schema, "cardinality(x_i)");
  RequestMemTracker tracker(0);
  RequestMemResource resource(tracker, "cardinality");
  {
    AggregateAccumulator empty(*program, &resource), other(*program, &resource);
    empty.addBatch(0, {});
    empty.addRawBatch(0, {}, FieldType::INT);
    empty.add(0, ValueResult::floating(std::numeric_limits<double>::quiet_NaN()));
    empty.add(0, ValueResult::floating(std::numeric_limits<double>::infinity()));
    AggregateAccumulator::merge(&empty, &other);
    EXPECT_EQ(0, (int64_t)empty.finish().intValue);
    EXPECT_EQ(0u, tracker.peak());
    other.add(0, ValueResult::integer(7));
    AggregateAccumulator::merge(&other, &empty);
    EXPECT_EQ(1, (int64_t)other.finish().intValue);
    AggregateAccumulator::merge(&empty, &other);
    EXPECT_EQ(1, (int64_t)empty.finish().intValue);
    other.add(0, ValueResult::integer(8));
    EXPECT_EQ(1, (int64_t)empty.finish().intValue);
  }
  EXPECT_EQ(0u, tracker.bytes());
}

TEST_F(AggregateExprTest, cardinalityEstimatorChargesExactAndDenseStorage) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  for (int threshold : {0, 16, 3000, 40000}) {
    auto* program = parseAggregate(memory, *schema,
        "cardinality(x_i," + std::to_string(threshold) + ")");
    RequestMemTracker tracker(0);
    RequestMemResource resource(tracker, "cardinality");
    {
      AggregateAccumulator accumulator(*program, &resource);
      int count = std::max(100, threshold * 2);
      for (int i = 0; i < count; i++) accumulator.add(0, ValueResult::integer(i));
      double estimate = (double)accumulator.finish().intValue;
      double registers = (double)(uint64_t{1} << HyperLogLog::precisionForThreshold(threshold));
      EXPECT_NEAR(count, estimate, count * 4.16 / std::sqrt(registers));
    }
    EXPECT_GT(tracker.peak(), (size_t)threshold * sizeof(uint64_t));
    EXPECT_EQ(0u, tracker.bytes());
  }
}

TEST_F(AggregateExprTest, sketchRowsHandleEmptyDomainsAndEmptyFacetBuckets) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "1", "x_i", 10, "s_s", "a"),
                   flatdoc("id", "2", "x_i", 30, "s_s", "b")}, UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("c", "cardinality(other_s)");
  root.expr("r", "percentile_rank(other_i, 20)");
  auto& facet = root.rangeFacet("f", "x_i").range(0, 60, 20).mincount(0);
  facet.expr("c", "cardinality(s_s)");
  facet.expr("r", "percentile_rank(x_i,20)");
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(0, req->scalar<int64_t>("c"));
  EXPECT_TRUE(req->responses[0]->proto.ops.at("r")->isNull());
  const auto& result = *req->responses[0]->proto.ops.at("f")->facetResult();
  const auto& counts = std::get<api::ArrVal>(result.ops.at("c")->kind).v;
  const auto& ranks = std::get<api::ArrVal>(result.ops.at("r")->kind).v;
  ASSERT_EQ(3u, counts.size());
  EXPECT_EQ(1, counts[0].asInt());
  EXPECT_EQ(1, counts[1].asInt());
  EXPECT_EQ(0, counts[2].asInt());
  EXPECT_DOUBLE_EQ(100, ranks[0].asDouble());
  EXPECT_DOUBLE_EQ(0, ranks[1].asDouble());
  EXPECT_TRUE(ranks[2].isNull());

  auto query = localReq(helper.getSearchEngine());
  parseQueryRequest(R"json({"ops":{"f":{"query_facet":{"buckets":{"empty":"id:none"},
      "ops":{"c":"cardinality(s_s)","r":"percentile_rank(x_i,20)"}}}}})json",
      query->rawRequest(), query->mr);
  query->collection("main");
  query->execute(false);
  ASSERT_TRUE(query->ok()) << query->errorMsg();
  const auto& empty = *query->responses[0]->proto.ops.at("f")->facetResult();
  EXPECT_EQ(0, std::get<api::ArrVal>(empty.ops.at("c")->kind).v[0].asInt());
  EXPECT_TRUE(std::get<api::ArrVal>(empty.ops.at("r")->kind).v[0].isNull());
}

TEST_F(AggregateExprTest, sketchConstantsMustBeFiniteAndCardinalityCannotSortInline) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "1", "x_i", 1, "cat_s", "a")}, UpdateMessage::COMMIT);
  for (std::string_view expression : {"cardinality(x_i,$v)", "percentile_rank(x_i,$v)",
                                     "percentile(x_i,$v)", "percentile(x_i,50,$v)"}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").var("v", {.kind = std::numeric_limits<double>::infinity()}).expr("bad", expression);
    req->execute(false);
    EXPECT_FALSE(req->ok());
    EXPECT_NE(std::string::npos, req->errorMsg().find("NaN or infinity"));
  }
  auto req = localReq(helper.getSearchEngine());
  auto& facet = req->collection("main").facet("f", "cat_s");
  facet.expr("keys", "cardinality(x_i)");
  qb::sort(facet, "keys", qb::DESC);
  req->execute(false);
  EXPECT_FALSE(req->ok());
  EXPECT_NE(std::string::npos, req->errorMsg().find("without inline support"));
}

TEST_F(AggregateExprTest, cardinalityReplayMatchesDomainsAndRankSortsInline) {
  CollectionHelper helper;
  helper.indexAll({
      flatdoc("id", "1", "parent_ss", vecs("a", "b"), "tags_ss", vecs("x", "y"), "x_i", 10, "n_is", vec_i(1, 2)),
      flatdoc("id", "2", "parent_ss", vecs("a"), "tags_ss", vecs("x"), "x_i", 20, "n_is", vec_i(2, 3))}, UpdateMessage::COMMIT);
  helper.indexAll({
      flatdoc("id", "3", "parent_ss", vecs("b", "c"), "tags_ss", vecs("w", "y"), "x_i", 30, "n_is", vec_i(3, 4)),
      flatdoc("id", "4", "parent_ss", vecs("c"), "x_i", 40)}, UpdateMessage::COMMIT);
  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  auto run = [&](FacetFeedStrategy feed) {
    forcedFacetFeedStrategy = feed;
    auto req = localReq(helper.getSearchEngine());
    auto& facet = req->collection("main").facet("f", "parent_ss").limit(-1);
    facet.expr("pct", "percentile_rank(x_i, 20)");
    facet.expr("keys", "cardinality(tags_ss)");
    facet.expr("numbers", "cardinality(n_is + 1)");
    facet.expr("mixed", "cardinality(tags_ss) + percentile_rank(x_i, 20)");
    qb::sort(facet, "pct", qb::DESC);
    req->execute(-1);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(0u, req->memoryTracker.bytes());
    std::vector<std::byte> encoded;
    if (req->ok()) {
      const auto& result = *req->responses[0]->proto.ops.at("f")->facetResult();
      EXPECT_EQ("a", std::get<api::ColStr>(result.bucket_ids->kind).v[0]);
      const auto& keys = std::get<api::ArrVal>(result.ops.at("keys")->kind).v;
      EXPECT_EQ(2, keys[0].asInt());
      EXPECT_EQ(3, keys[1].asInt());
      EXPECT_EQ(2, keys[2].asInt());
      const auto& mixed = std::get<api::ArrVal>(result.ops.at("mixed")->kind).v;
      EXPECT_DOUBLE_EQ(102, mixed[0].asDouble());
      EXPECT_TRUE(api::encode(result, encoded));
    }
    return encoded;
  };
  auto domains = run(FacetFeedStrategy::BUCKET_DOMAINS);
  EXPECT_EQ(domains, run(FacetFeedStrategy::STRING_COLUMN_REPLAY));
}

TEST_F(AggregateExprTest, indirectReplayAndDomainFailuresReleaseAllState) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int i = 0; i < 100; i++) docs.push_back(flatdoc("id", std::to_string(i),
      "cat_s", "c" + std::to_string(i % 4), "x_i", i));
  helper.indexAll(docs, UpdateMessage::COMMIT);
  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::SORT_KEY_ONLY;
  for (auto feed : {FacetFeedStrategy::BUCKET_DOMAINS, FacetFeedStrategy::STRING_COLUMN_REPLAY}) {
    forcedFacetFeedStrategy = feed;
    // Exact ID storage can fit at 512 bytes; keep the required numeric sketch over budget.
    for (size_t ceiling : {32u, 128u, 256u}) {
      forcedRequestMemoryMaxBytes = ceiling;
      auto req = localReq(helper.getSearchEngine());
      req->collection("main").facet("f", "cat_s").limit(-1)
          .expr("keys", "cardinality(x_i) + cardinality(id)");
      req->execute(false);
      EXPECT_FALSE(req->ok()) << ceiling;
      EXPECT_EQ(0u, req->memoryTracker.bytes()) << ceiling;
    }
  }
}

TEST_F(AggregateExprTest, manySmallCardinalityBucketsRespectRequestBudget) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int i = 0; i < 1024; i++) docs.push_back(flatdoc("id", std::to_string(i),
      "cat_s", "c" + std::to_string(i % 64), "key_s", "k" + std::to_string(i)));
  helper.indexAll(docs, UpdateMessage::COMMIT);
  auto guard = facetAggregateOverrides();
  forcedRequestMemoryMaxBytes = 64 * 1024;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").facet("f", "cat_s").limit(-1).expr("keys", "cardinality(key_s)");
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto& result = *req->responses[0]->proto.ops.at("f")->facetResult();
  const auto& values = std::get<api::ArrVal>(result.ops.at("keys")->kind).v;
  ASSERT_EQ(64u, values.size());
  for (const auto& value : values) EXPECT_EQ(16, value.asInt());
  EXPECT_LE(req->memoryTracker.peak(), 64u * 1024);
  EXPECT_EQ(0u, req->memoryTracker.bytes());
}

TEST_F(AggregateExprTest, cardinalityBucketBlocksUseObservedStateBytes) {
  CollectionHelper helper;
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 70; i++) docs.push_back(flatdoc(
        "id", std::to_string(segment * 70 + i), "bucket_i", i,
        "x_is", vec_i(i, segment * 70 + i)));
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  size_t blocks = 0;
  auto guard = facetAggregateOverrides();
  forcedRangeFacetBucketDomainByteBudget = 1;
  facetBucketBlockCounter = &blocks;
  for (size_t budget : {4u * 1024, 256u * 1024}) {
    forcedRangeFacetBindingStateChunkBytes = budget;
    blocks = 0;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").rangeFacet("f", "bucket_i").range(0, 70, 1)
        .expr("keys", "cardinality(x_is)");
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto& result = *req->responses[0]->proto.ops.at("f")->facetResult();
    const auto& values = std::get<api::ArrVal>(result.ops.at("keys")->kind).v;
    ASSERT_EQ(70u, values.size());
    for (const auto& value : values) EXPECT_EQ(2, value.asInt());
    if (budget == 4u * 1024) {
      EXPECT_GT(blocks, 2u);
      EXPECT_LT(blocks, 70u);
    } else {
      EXPECT_EQ(2u, blocks);
    }
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

TEST_F(AggregateExprTest, exactRankOrdersCollapsedGroups) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "1", "cat_s", "a", "x_i", 10),
                   flatdoc("id", "2", "cat_s", "b", "x_i", 30)}, UpdateMessage::COMMIT);
  helper.indexAll({flatdoc("id", "3", "cat_s", "a", "x_i", 20),
                   flatdoc("id", "4", "cat_s", "b", "x_i", 10)}, UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"json({"limit":-1,"get_scores":true,"collapse":{"field":"cat_s","head_sort":"x_i asc",
      "sort":"pct desc","ops":{"pct":"percentile_rank(x_i,20)"}}})json",
      req->rawRequest(), req->mr);
  req->collection("main");
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto* list = req->docList();
  ASSERT_EQ(2u, list->groups->ranks.size());
  EXPECT_DOUBLE_EQ(100, list->groups->ranks[0].v[0].asDouble());
  EXPECT_DOUBLE_EQ(50, list->groups->ranks[1].v[0].asDouble());
}

TEST_F(AggregateExprTest, percentileValidationNatureAndExactInputs) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  for (std::string_view expr : {"percentile(x_i,-1)", "percentile(x_i,101)"}) {
    expectParseError(memory, *schema, expr, "in [0, 100]");
  }
  for (std::string_view expr : {"percentile(x_i,50,19)", "percentile(x_i,50,1001)"}) {
    expectParseError(memory, *schema, expr, "in [20, 1000]");
  }
  expectParseError(memory, *schema, "percentile(x_s,50)", "numeric expression");
  expectParseError(memory, *schema, "percentile(x_i)", "arguments");
  expectParseError(memory, *schema, "percentile(x_i, x_i)", "numeric constants");
  EXPECT_NO_THROW(parseAggregate(memory, *schema, "percentile(x_i,100,1000)"));
  auto* program = parseAggregate(memory, *schema, "percentile(when_dt,25,20.5)");
  EXPECT_EQ(ValueNature::DATE_MS, program->root().nature);
  EXPECT_EQ(BucketValueType::DOUBLE, program->root().type);
  EXPECT_TRUE(program->producers[0].resolved.state.orderSensitive);
  EXPECT_FALSE(program->producers[0].resolved.state.inlineCapable);
  RequestMemTracker tracker(0);
  RequestMemResource resource(tracker, "percentile");
  {
    AggregateAccumulator accumulator(*program, &resource);
    accumulator.addBatch(0, {});
    accumulator.addRawBatch(0, {}, FieldType::INT);
    EXPECT_FALSE(accumulator.finish().valid);
    EXPECT_EQ(0u, tracker.bytes());
    for (int i : {30, 10, 40, 20}) accumulator.add(0, ValueResult::integer(i));
    accumulator.add(0, ValueResult::floating(std::numeric_limits<double>::quiet_NaN()));
    accumulator.add(0, ValueResult::floating(std::numeric_limits<double>::infinity()));
    auto result = accumulator.finish();
    EXPECT_DOUBLE_EQ(17.5, result.doubleValue);
    EXPECT_EQ(ValueNature::DATE_MS, result.nature);
  }
  EXPECT_EQ(0u, tracker.bytes());
}

TEST_F(AggregateExprTest, internedPercentilesShareDigestMemoryAndBits) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  SearchOverridesGuard guard(disableAggregateSharingForTests);
  std::array<size_t, 2> bytes{};
  std::array<uint64_t, 2> bits{};
  for (int separate : {0, 1}) {
    disableAggregateSharingForTests = separate != 0;
    auto* program = parseAggregate(memory, *schema,
        "percentile(x_d,99) - percentile(x_d,50,100)");
    EXPECT_EQ(2u, program->leaves.size());
    ASSERT_EQ(separate ? 2u : 1u, program->producers.size());
    RequestMemTracker tracker(0);
    RequestMemResource resource(tracker, "interned percentile");
    {
      AggregateAccumulator accumulator(*program, &resource);
      EXPECT_FALSE(accumulator.finish().valid);
      EXPECT_EQ(0u, tracker.bytes());
      for (int value : {3, 1, 2}) {
        for (uint32_t producer = 0; producer < program->producers.size(); producer++) {
          accumulator.add(producer, ValueResult::floating((double)value));
        }
      }
      EXPECT_DOUBLE_EQ(0.98, accumulator.finish().doubleValue);
      for (int i = 0; i < 2400; i++) {
        for (uint32_t producer = 0; producer < program->producers.size(); producer++) {
          accumulator.add(producer, ValueResult::floating(std::exp((double)(i % 101) / 10)));
        }
      }
      auto result = accumulator.finish();
      ASSERT_TRUE(result.valid);
      bits[separate] = std::bit_cast<uint64_t>(result.doubleValue);
      bytes[separate] = resource.bytes();
      EXPECT_EQ(bytes[separate], tracker.bytes());
    }
    EXPECT_EQ(0u, tracker.bytes());
  }
  EXPECT_EQ(bits[0], bits[1]);
  EXPECT_GT(bytes[0], sizeof(TDigest));
  EXPECT_EQ(bytes[0] * 2, bytes[1]);
}

TEST_F(AggregateExprTest, producerKeysUseFamilyInputAndStateArguments) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  for (auto [expression, count] : std::initializer_list<std::pair<std::string_view, size_t>>{
      {"sum(x_i) + sum(col('x_i'))", 1},
      {"avg(x_i) + avg(x_i)", 1},
      {"min(x_i) + min(x_i)", 1},
      {"max(x_i) + max(x_i)", 1},
      {"sum(x_i) + avg(x_i)", 2},
      {"percentile(x_d,99,100.0) - percentile(x_d,50)", 1},
      {"percentile(x_d,99,101) - percentile(x_d,50)", 2},
      {"cardinality(x_i) + cardinality(x_i,3000.0)", 1},
      {"cardinality(x_i,3000) + cardinality(x_i)", 1},
      {"cardinality(x_i,3001) + cardinality(x_i)", 2},
      {"percentile_rank(x_i,10) + percentile_rank(x_i,20)", 2},
      {"percentile_rank(f_f,0.1) + percentile_rank(f_f,0.10000000149011612)", 1},
      {"sum(x_i) + sum(y_i)", 2},
      {"sum(x_i) + sum(x_i + 0)", 2},
      {"sum(x_i + 1) + sum(1 + x_i)", 2},
      {"sum(9007199254740992) + sum(9007199254740993)", 2}}) {
    EXPECT_EQ(count, parseAggregate(memory, *schema, expression)->producers.size()) << expression;
  }
}

TEST_F(AggregateExprTest, producerInputsCompareResolvedConstantsStructurally) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory, otherMemory;
  std::array<int64_t, 2> integers{9007199254740992LL, 9007199254740993LL};
  auto otherIntegers = integers;
  std::array<double, 2> doubles{0.5, 1.5};
  auto otherDoubles = doubles;
  api::Val scalar, array, copy, floating, floatingCopy;
  scalar.kind = int64_t{9007199254740993LL};
  array.kind = api::ArrInt{integers};
  copy.kind = api::ArrInt{otherIntegers};
  floating.kind = api::ArrDouble{doubles};
  floatingCopy.kind = api::ArrDouble{otherDoubles};
  using Pair = std::pair<std::string_view, ::hpp_proto::indirect_view<api::Val>>;
  std::array<Pair, 5> pairs{{{"n", {&scalar}}, {"a", {&array}},
                            {"b", {&copy}}, {"d", {&floating}}, {"e", {&floatingCopy}}}};
  AggregateExprOptions options{schema.get(), {pairs}, "constants"};
  auto parse = [&](std::string_view expression) {
    return AggregateExprParser(options, *memory.arena).parse(expression);
  };
  EXPECT_EQ(1u, parse("sum($n) + sum(9007199254740993)")->producers.size());
  EXPECT_EQ(2u, parse("sum($n) + sum(9007199254740992)")->producers.size());
  auto* arrays = parse("cardinality($a) + cardinality($b)");
  EXPECT_EQ(1u, arrays->producers.size());
  EXPECT_EQ(1u, parse("cardinality($d) + cardinality($e)")->producers.size());
  EXPECT_EQ(2u, parse("cardinality($a) + cardinality($d)")->producers.size());
  auto* shifted = AggregateExprParser(options, *otherMemory.arena).parse("cardinality($b)");
  auto& arrayInput = *shifted->producers[0].input;
  arrayInput.intArrays.insert(arrayInput.intArrays.begin(), 7);
  arrayInput.nodes[arrayInput.rootNode].arrayOffset++;
  EXPECT_TRUE(arrays->producers[0].sameState(shifted->producers[0]));
  auto* left = parse("sum(x_i + $n)");
  auto* right = parseAggregate(otherMemory, *schema, "sum( x_i + 9007199254740993 )");
  auto& input = *right->producers[0].input;
  input.nodes.insert(input.nodes.begin(), ValueNode{});
  for (auto& node : input.nodes) {
    for (uint8_t i = 0; i < node.childCount; i++) node.children[i]++;
  }
  input.rootNode++;
  input.retainRoot();
  EXPECT_TRUE(left->producers[0].sameState(right->producers[0]));
  otherIntegers[1]--;
  EXPECT_EQ(2u, parse("cardinality($a) + cardinality($b)")->producers.size());
  otherDoubles[1]++;
  EXPECT_EQ(2u, parse("cardinality($d) + cardinality($e)")->producers.size());
}

TEST_F(AggregateExprTest, programsAdoptProducerLayoutForSharedStateReadouts) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* source = parseAggregate(memory, *schema,
      "cardinality(id) + percentile(x_d,99)");
  auto* target = parseAggregate(memory, *schema,
      "percentile(x_d,50,100) + cardinality(id,3000)");
  auto* reference = parseAggregate(memory, *schema,
      "percentile(x_d,50,100) + cardinality(id,3000)");
  auto* different = parseAggregate(memory, *schema,
      "percentile(x_d,50,101) + cardinality(id)");
  EXPECT_FALSE(different->adoptProducers(*source));
  EXPECT_EQ(ValueType::DOUBLE, different->producers[0].input->root().type);
  EXPECT_TRUE(source->adoptProducers(*source));
  ASSERT_TRUE(target->adoptProducers(*source));
  EXPECT_EQ(source->stateBytes, target->stateBytes);
  EXPECT_EQ(1u, target->leaves[0].producer);
  EXPECT_EQ(0u, target->leaves[1].producer);
  for (size_t i = 0; i < source->producers.size(); i++) {
    EXPECT_EQ(source->producers[i].stateOffset, target->producers[i].stateOffset);
    EXPECT_EQ(source->producers[i].arguments.data(), target->producers[i].arguments.data());
  }
  RequestMemTracker tracker(0);
  RequestMemResource resource(tracker, "shared layout");
  {
    std::vector<std::byte> storage(AggregateStateView::bytes(*source));
    AggregateStateView state(*source, storage.data()), readout(*target, storage.data());
    state.init(&resource);
    AggregateAccumulator expected(*reference, &resource);
    for (int i = 0; i < 1200; i++) {
      state.add(0, ValueResult::integer(i % 29));
      expected.add(1, ValueResult::integer(i % 29));
      auto value = ValueResult::floating(std::exp((double)(i % 101) / 10));
      state.add(1, value);
      expected.add(0, value);
    }
    EXPECT_EQ(std::bit_cast<uint64_t>(expected.finish().doubleValue),
              std::bit_cast<uint64_t>(readout.finish().doubleValue));
    EXPECT_GT(state.finish().doubleValue, readout.finish().doubleValue);
    state.destroy();
  }
  EXPECT_EQ(0u, tracker.bytes());
}

TEST_F(AggregateExprTest, internedInputsAgreeAcrossBucketInlineAndReplayBindings) {
  CollectionHelper helper;
  indexPercentileData(helper, 3);
  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  for (auto feed : {FacetFeedStrategy::BUCKET_DOMAINS, FacetFeedStrategy::STRING_COLUMN_REPLAY}) {
    forcedFacetFeedStrategy = feed;
    std::vector<uint64_t> expected;
    for (bool separate : {false, true}) {
      disableAggregateSharingForTests = separate;
      auto req = localReq(helper.getSearchEngine());
      auto& root = req->collection("main");
      root.expr("spread", "percentile(x_d,99) - percentile(x_d,50)");
      root.expr("expression", "percentile(x_d*2,99) - percentile(x_d*2,50)");
      root.expr("ords", "cardinality(cat_s) + cardinality(cat_s)");
      auto& facet = root.facet("f", "cat_s").limit(-1);
      facet.expr("spread", "percentile(x_d,99) - percentile(x_d,50)");
      facet.expr("twice", "sum(x_d) + sum(x_d)");
      facet.expr("pct", "percentile_rank(x_d,100) + percentile_rank(x_d,100)");
      req->execute(false);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(4, req->scalar<int64_t>("ords"));
      std::vector<uint64_t> bits;
      for (std::string_view name : {"spread", "expression"}) {
        bits.push_back(std::bit_cast<uint64_t>(req->scalar<double>(name)));
      }
      auto& result = *req->responses[0]->proto.ops.at("f")->facetResult();
      for (std::string_view name : {"spread", "twice", "pct"}) {
        for (const auto& value : std::get<api::ArrVal>(result.ops.at(name)->kind).v) {
          bits.push_back(std::bit_cast<uint64_t>(value.asDouble()));
        }
      }
      if (!separate) expected = bits;
      else EXPECT_EQ(expected, bits);
      EXPECT_EQ(0u, req->memoryTracker.bytes());
    }
  }
}

TEST_F(AggregateExprTest, internedEmptyAndFailingInputsPreserveNulls) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "x_i", -1), UpdateMessage::COMMIT);
  SearchOverridesGuard guard(disableAggregateSharingForTests);
  for (bool separate : {false, true}) {
    disableAggregateSharingForTests = separate;
    auto req = localReq(helper.getSearchEngine());
    auto& root = req->collection("main");
    root.expr("empty", "percentile(missing_d,99) - percentile(missing_d,50)");
    root.expr("bad", "percentile(sqrt(x_i),99) - percentile(sqrt(x_i),50)");
    root.expr("zero", "cardinality(missing_d) + cardinality(missing_d)");
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_TRUE(req->responses[0]->proto.ops.at("empty")->isNull());
    EXPECT_TRUE(req->responses[0]->proto.ops.at("bad")->isNull());
    EXPECT_EQ(0, req->scalar<int64_t>("zero"));
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

TEST_F(AggregateExprTest, siblingPercentilesShareRootStateAndRemainDeterministic) {
  CollectionHelper helper;
  indexSharedSketchData(helper);
  auto guard = facetAggregateOverrides();
  std::string json = "{\"ops\":" + std::string(SHARED_SKETCH_OPS) + "}";
  AggregateExecutionStats baselineStats, sharedStats;
  disableAggregateSharingForTests = true;
  auto baseline = runSharedSketchRequest(helper, json, baselineStats);
  disableAggregateSharingForTests = false;
  auto shared = runSharedSketchRequest(helper, json, sharedStats);
  EXPECT_EQ(baseline.values, shared.values);
  EXPECT_EQ(4u, shared.values.size());
  EXPECT_EQ(3u, sharedStats.followers.load());
  EXPECT_EQ(3u, sharedStats.producerStates.load());
  EXPECT_EQ(15u, baselineStats.producerStates.load());
  EXPECT_GT(sharedStats.finishedStateBytes.load(), sizeof(TDigest));
  EXPECT_EQ(sharedStats.finishedStateBytes.load() * 5, baselineStats.finishedStateBytes.load());
  EXPECT_GT(baseline.peakBytes, shared.peakBytes);
  for (int run = 0; run < 3; run++) {
    AggregateExecutionStats stats;
    EXPECT_EQ(baseline.values, runSharedSketchRequest(helper, json, stats, -1).values);
  }
}

TEST_F(AggregateExprTest, siblingCardinalitiesShareReusableState) {
  CollectionHelper helper;
  indexSharedSketchData(helper);
  auto guard = facetAggregateOverrides();
  std::string_view json = R"json({"ops":{"a":"cardinality(x_d)",
    "z":"cardinality(x_d)+cardinality(x_d)"}})json";
  AggregateExecutionStats baselineStats, sharedStats;
  disableAggregateSharingForTests = true;
  auto baseline = runSharedSketchRequest(helper, json, baselineStats);
  disableAggregateSharingForTests = false;
  auto shared = runSharedSketchRequest(helper, json, sharedStats);
  EXPECT_EQ(baseline.values, shared.values);
  EXPECT_EQ(1u, sharedStats.followers.load());
  EXPECT_EQ(1u, sharedStats.producerStates.load());
  EXPECT_EQ(3u, baselineStats.producerStates.load());
  EXPECT_EQ(sharedStats.finishedStateBytes.load() * 3, baselineStats.finishedStateBytes.load());
}

TEST_F(AggregateExprTest, siblingSketchesShareFacetBucketsAndDeclineReplay) {
  CollectionHelper helper;
  indexSharedSketchData(helper);
  auto guard = facetAggregateOverrides();
  SearchOverridesGuard blockGuard(forcedFacetBucketBlockBuckets);
  forcedFacetBucketBlockBuckets = 1;
  std::string ops(SHARED_SKETCH_OPS);
  std::array<std::pair<std::string, size_t>, 4> cases{{
    {R"json({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":)json" + ops + "}}}}", 2},
    {R"json({"ops":{"f":{"field_facet":{"field":"bucket_i","limit":-1,"ops":)json" + ops + "}}}}", 2},
    {R"json({"ops":{"f":{"range_facet":{"field":"bucket_i","start":0,"end":3,"gap":1,"mincount":0,"ops":)json" + ops + "}}}}", 3},
    {R"json({"ops":{"f":{"query_facet":{"buckets":{"a":"cat_s:a","b":"cat_s:b","empty":"id:absent"},"ops":)json" + ops + "}}}}", 3}
  }};
  for (auto feed : {FacetFeedStrategy::BUCKET_DOMAINS, FacetFeedStrategy::STRING_COLUMN_REPLAY}) {
    forcedFacetFeedStrategy = feed;
    for (auto& [json, buckets] : cases) {
      SCOPED_TRACE(json);
      AggregateExecutionStats baselineStats, sharedStats;
      disableAggregateSharingForTests = true;
      auto baseline = runSharedSketchRequest(helper, json, baselineStats);
      disableAggregateSharingForTests = false;
      auto shared = runSharedSketchRequest(helper, json, sharedStats);
      EXPECT_EQ(baseline.values, shared.values);
      EXPECT_FALSE(shared.values.empty());
      EXPECT_EQ(3u, sharedStats.followers.load());
      EXPECT_EQ(buckets * 3, sharedStats.producerStates.load());
      EXPECT_EQ(buckets * 15, baselineStats.producerStates.load());
      EXPECT_EQ(sharedStats.finishedStateBytes.load() * 5, baselineStats.finishedStateBytes.load());
    }
  }
}

TEST_F(AggregateExprTest, siblingSketchesRouteListGroupAndFusionResults) {
  CollectionHelper helper;
  indexSharedSketchData(helper);
  auto guard = facetAggregateOverrides();
  std::string ops(SHARED_SKETCH_OPS);
  std::array<std::pair<std::string, size_t>, 4> cases{{
    {R"json({"ops":{"q":{"top_docs":{"limit":0,"ops":)json" + ops + "}}}}", 3},
    {R"json({"ops":{"q":{"top_docs":{"limit":2,"collapse":{"field":"cat_s","head_sort":"id asc","ops":)json"
        + ops + R"json(},"ops":)json" + ops + "}}}}", 6},
    {R"json({"ops":{"f":{"fusion":{"rrf":{},"sources":{"all":{"limit":-1}},"limit":-1,"ops":)json"
        + ops + "}}}}", 3},
    {R"json({"ops":{"f":{"fusion":{"rrf":{},"sources":{"all":{"limit":-1}},"limit":2,"collapse":{"field":"cat_s","head_sort":"id asc","ops":)json"
        + ops + R"json(},"ops":)json" + ops + "}}}}", 6}
  }};
  for (auto& [json, followers] : cases) {
    SCOPED_TRACE(json);
    AggregateExecutionStats baselineStats, sharedStats;
    disableAggregateSharingForTests = true;
    auto baseline = runSharedSketchRequest(helper, json, baselineStats);
    disableAggregateSharingForTests = false;
    auto shared = runSharedSketchRequest(helper, json, sharedStats, -1);
    EXPECT_EQ(baseline.values, shared.values);
    EXPECT_FALSE(shared.values.empty());
    EXPECT_EQ(followers, sharedStats.followers.load());
  }
}

TEST_F(AggregateExprTest, siblingColumnMetricsShareOneColumnWalk) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  double nan = std::numeric_limits<double>::quiet_NaN();
  int64_t xValues = 0;
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 500; i++) {
      int id = segment * 500 + i;
      std::string cat = i % 2 ? "b" : "a";
      // x_d misses one doc in seven and is NaN on one in fifty; the last
      // segment has no y_i; even docs hold two n_is values.
      Doc doc = flatdoc("id", std::to_string(id), "cat_s", cat);
      if (id % 2 == 0) appendFlat(doc, "n_is", vec_i(id % 5, id % 3));
      if (id % 7 != 0) {
        bool isNan = id % 50 == 3;
        appendFlat(doc, "x_d", isNan ? nan : id * 0.37 - 90);
        if (!isNan && id % 11 != 0) xValues++;
      }
      if (segment != 2) appendFlat(doc, "y_i", (int64_t)(id % 13));
      appendFlat(doc, "big_d", 1e308);
      docs.push_back(std::move(doc));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  std::vector<std::string> deleted;
  for (int id = 0; id < 1500; id += 11) deleted.push_back(std::to_string(id));
  helper.deleteByIds(deleted, UpdateMessage::COMMIT);

  auto guard = facetAggregateOverrides();
  // Fused: n..p over x_d, bn..bavg over big_d (bsum and bavg overflow, the
  // others do not), ny, my and ratio over y_i, card and nn over n_is.
  // sum(x_d * 2) evaluates an expression and stays apart. The value counts
  // vx, vy and vn read bare columns and join their column's walk too.
  std::string stats = R"json({"n":"sum(count(x_d))","lo":"min(x_d)","hi":"max(x_d)",
    "mean":"avg(x_d)","total":"sum(x_d)","p":"percentile(x_d,50)",
    "bn":"sum(count(big_d))","bmin":"min(big_d)","bsum":"sum(big_d)","bavg":"avg(big_d)",
    "ny":"sum(count(y_i))","my":"max(y_i)","ratio":"sum(y_i)/sum(count(y_i))",
    "card":"cardinality(n_is)","nn":"sum(count(n_is))","other":"sum(x_d*2)",
    "vx":"value_count(x_d)","vy":"value_count(y_i)","vn":"value_count(n_is)"})json";
  std::string domains = R"json({"a":{"expr_op":"min(y_i)","domain":{"filter":["cat_s:a"]}},
    "b":{"expr_op":"max(y_i)","domain":{"filter":["cat_s:a"]}},
    "c":{"expr_op":"sum(y_i)","domain":{"filter":["cat_s:b"]}}})json";
  std::array<std::pair<std::string, size_t>, 7> cases{{
    {R"json({"ops":)json" + stats + "}", 14},
    {R"json({"ops":{"q":{"top_docs":{"limit":0,"query":"cat_s:b","ops":)json" + stats + "}}}}", 14},
    {R"json({"ops":{"q":{"top_docs":{"limit":0,"query":"id:[100 TO 160]","ops":)json" + stats + "}}}}", 14},
    {R"json({"ops":{"q":{"top_docs":{"limit":0,"query":"cat_s:absent","ops":)json" + stats + "}}}}", 14},
    {R"json({"ops":{"f":{"query_facet":{"buckets":{"a":"cat_s:a","b":"cat_s:b","none":"id:absent"},"ops":)json"
        + stats + "}}}}", 14},
    // Field facets may fold their metrics inline, so nothing fuses there.
    {R"json({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":)json" + stats + "}}}}", 0},
    // Ops with their own domain fuse only with ops over the same domain.
    {R"json({"ops":)json" + domains + "}", 1},
  }};
  for (auto& [json, followers] : cases) {
    SCOPED_TRACE(json);
    AggregateExecutionStats baselineStats, sharedStats;
    disableAggregateSharingForTests = true;
    auto baseline = runSharedSketchRequest(helper, json, baselineStats);
    disableAggregateSharingForTests = false;
    auto shared = runSharedSketchRequest(helper, json, sharedStats);
    // Floating sums combine segments in no fixed order: compare them closely.
    ASSERT_EQ(baseline.values.size(), shared.values.size());
    for (auto& [path, expected] : baseline.values) {
      SCOPED_TRACE(path);
      const auto& actual = shared.values.at(path);
      if (expected.size() == 2 && expected[0] == 4 && actual.size() == 2 && actual[0] == 4) {
        EXPECT_NEAR(std::bit_cast<double>(expected[1]), std::bit_cast<double>(actual[1]),
                    std::abs(std::bit_cast<double>(expected[1])) * 1e-12);
      } else {
        EXPECT_EQ(expected, actual);
      }
    }
    EXPECT_FALSE(shared.values.empty());
    EXPECT_EQ(followers, sharedStats.followers.load());
  }

  // Each fused op succeeds or fails on its own, and count() skips NaN.
  AggregateExecutionStats rootStats;
  auto root = runSharedSketchRequest(helper, R"json({"ops":)json" + stats + "}", rootStats).values;
  auto integer = [&](const std::string& op) { return (int64_t)root.at("/" + op).at(1); };
  auto null = [&](const std::string& op) { return root.at("/" + op).size() == 1; };
  EXPECT_EQ(xValues, integer("n"));
  EXPECT_FALSE(null("total"));
  EXPECT_TRUE(null("bsum"));
  EXPECT_TRUE(null("bavg"));
  EXPECT_FALSE(null("bmin"));
  EXPECT_DOUBLE_EQ(1 * 0.37 - 90, std::bit_cast<double>(root.at("/lo").at(1)));
  EXPECT_FALSE(null("hi"));
  EXPECT_FALSE(null("p"));
  int64_t yValues = 0, nValues = 0, bigValues = 0;
  for (int id = 0; id < 1500; id++) {
    if (id % 11 == 0) continue;
    if (id < 1000) yValues++;
    if (id % 2 == 0) nValues += id % 5 == id % 3 ? 1 : 2;
    bigValues++;
  }
  EXPECT_EQ(bigValues, integer("bn"));
  EXPECT_EQ(yValues, integer("ny"));
  EXPECT_EQ(nValues, integer("nn"));
  EXPECT_EQ(5, integer("card"));
  EXPECT_EQ(12, integer("my"));
  // value_count agrees with the per-occurrence counts on these columns.
  EXPECT_EQ(xValues, integer("vx"));
  EXPECT_EQ(yValues, integer("vy"));
  EXPECT_EQ(nValues, integer("vn"));

  // Over an empty domain value_count and sum(count(f)) are both 0, in the
  // shared walk as in the separate routes.
  for (bool shared : {false, true}) {
    disableAggregateSharingForTests = !shared;
    AggregateExecutionStats emptyStats;
    auto empty = runSharedSketchRequest(helper,
        R"json({"ops":{"q":{"top_docs":{"limit":0,"query":"cat_s:absent","ops":)json" + stats + "}}}}",
        emptyStats).values;
    for (const char* op : {"vx", "vy", "vn"}) {
      SCOPED_TRACE(op);
      EXPECT_EQ(0, (int64_t)empty.at(std::string("/q/") + op).at(1));
    }
    for (const char* op : {"n", "ny", "nn"}) {
      SCOPED_TRACE(op);
      EXPECT_EQ(0, (int64_t)empty.at(std::string("/q/") + op).at(1));
    }
  }
  disableAggregateSharingForTests = false;
}

TEST_F(AggregateExprTest, siblingSketchGroupsRequireEqualIndirectProducerSets) {
  CollectionHelper helper;
  indexSharedSketchData(helper);
  auto guard = facetAggregateOverrides();
  for (std::string_view ops : {
      // Bare column inputs would share one column walk instead.
      R"json({"a":"percentile(x_d+1,50)","b":"percentile(x_d+1,99,101)"})json",
      R"json({"a":"percentile(x_d,50)","b":"percentile(y_d,99)"})json",
      R"json({"a":"percentile(x_d+1,50)","b":"percentile(x_d+1,99)+sum(x_d+1)"})json",
      R"json({"a":"cardinality(x_d+1)","b":"percentile(x_d+1,99)"})json",
      R"json({"a":"percentile(x_d,50)","b":"percentile(x_d,99)+cardinality(cat_s)"})json"}) {
    SCOPED_TRACE(ops);
    std::string json = "{\"ops\":" + std::string(ops) + "}";
    AggregateExecutionStats baselineStats, sharedStats;
    disableAggregateSharingForTests = true;
    auto baseline = runSharedSketchRequest(helper, json, baselineStats);
    disableAggregateSharingForTests = false;
    auto shared = runSharedSketchRequest(helper, json, sharedStats);
    EXPECT_EQ(baseline.values, shared.values);
    EXPECT_EQ(2u, shared.values.size());
    EXPECT_EQ(0u, sharedStats.followers.load());
    EXPECT_EQ(baselineStats.producerStates.load(), sharedStats.producerStates.load());
  }
}

TEST_F(AggregateExprTest, siblingSketchGroupsRespectRoutesAndNormalizeDefault) {
  CollectionHelper helper;
  indexSharedSketchData(helper);
  auto guard = facetAggregateOverrides();
  for (std::string json : {
      R"json({"ops":{"q":{"top_docs":{"limit":0,"filter":[{"query":"bucket_i:0","except_ops":["p50"]}],"ops":)json"
          + std::string(SHARED_SKETCH_OPS) + "}}}}",
      std::string(R"json({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":{
        "a":"percentile(x_d,50)","z":{"expr_op":"percentile(x_d,99)","domain":{}}}}}}})json")}) {
    SCOPED_TRACE(json);
    AggregateExecutionStats baselineStats, sharedStats;
    disableAggregateSharingForTests = true;
    auto baseline = runSharedSketchRequest(helper, json, baselineStats);
    disableAggregateSharingForTests = false;
    auto shared = runSharedSketchRequest(helper, json, sharedStats);
    EXPECT_EQ(baseline.values, shared.values);
    EXPECT_FALSE(shared.values.empty());
    EXPECT_EQ(json.find("except_ops") != std::string::npos ? 2u : 1u,
              sharedStats.followers.load());
    EXPECT_EQ(6u, sharedStats.producerStates.load());
  }
}

TEST_F(AggregateExprTest, siblingSketchGroupsRefreshFieldsAfterReorderingProducers) {
  CollectionHelper helper;
  indexSharedSketchData(helper);
  auto guard = facetAggregateOverrides();
  for (std::string_view json : {
      R"json({"ops":{"a":"percentile(x_d,50)+percentile(y_d+1,99)",
                   "z":"percentile(y_d+1,50)+percentile(x_d,99)"}})json",
      R"json({"ops":{"a":"cardinality(cat_s)+percentile(x_d,50)",
                   "z":"percentile(x_d,99)+cardinality(cat_s)"}})json"}) {
    AggregateExecutionStats baselineStats, sharedStats;
    disableAggregateSharingForTests = true;
    auto baseline = runSharedSketchRequest(helper, json, baselineStats);
    disableAggregateSharingForTests = false;
    auto shared = runSharedSketchRequest(helper, json, sharedStats);
    EXPECT_EQ(baseline.values, shared.values);
    EXPECT_EQ(1u, sharedStats.followers.load());
    EXPECT_EQ(6u, sharedStats.producerStates.load());
    EXPECT_EQ(sharedStats.finishedStateBytes.load() * 2, baselineStats.finishedStateBytes.load());
  }
}

TEST_F(AggregateExprTest, siblingSketchesPreserveEmptyAndFailingInputs) {
  CollectionHelper helper;
  auto guard = facetAggregateOverrides();
  std::string ops(SHARED_SKETCH_OPS);
  for (const std::string& json : {"{\"ops\":" + ops + "}",
      R"json({"ops":{"f":{"query_facet":{"buckets":{"empty":"id:absent"},"ops":)json" + ops + "}}}}"}) {
    AggregateExecutionStats baselineStats, sharedStats;
    disableAggregateSharingForTests = true;
    auto baseline = runSharedSketchRequest(helper, json, baselineStats);
    disableAggregateSharingForTests = false;
    auto shared = runSharedSketchRequest(helper, json, sharedStats);
    EXPECT_EQ(baseline.values, shared.values);
    EXPECT_FALSE(shared.values.empty());
    EXPECT_EQ(3u, sharedStats.followers.load());
    EXPECT_EQ(1u, sharedStats.producerStates.load());
    EXPECT_EQ(0u, sharedStats.finishedStateBytes.load());
  }
  helper.index(flatdoc("id", "bad", "x_d", -1.0), UpdateMessage::COMMIT);
  std::string json = R"json({"ops":{"a":"percentile(sqrt(x_d),50)",
                              "z":"percentile(sqrt(x_d),99)"}})json";
  AggregateExecutionStats baselineStats, sharedStats;
  disableAggregateSharingForTests = true;
  auto baseline = runSharedSketchRequest(helper, json, baselineStats);
  disableAggregateSharingForTests = false;
  auto shared = runSharedSketchRequest(helper, json, sharedStats);
  EXPECT_EQ(baseline.values, shared.values);
  ASSERT_EQ(2u, shared.values.size());
  EXPECT_EQ(1u, shared.values.at("/a").size());
  EXPECT_EQ(1u, shared.values.at("/z").size());
  EXPECT_EQ(1u, sharedStats.followers.load());
}

TEST_F(AggregateExprTest, siblingSketchReadoutFailureUsesMemberIdentity) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "1", "x_d", 1.0), flatdoc("id", "2", "x_d", 4.0)},
                  UpdateMessage::COMMIT);
  SearchOverridesGuard guard(disableAggregateSharingForTests);
  uint64_t expected = 0;
  for (bool separate : {true, false}) {
    disableAggregateSharingForTests = separate;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(R"json({"ops":{"a":"percentile(x_d,50)",
      "z":"sqrt(percentile(x_d,50)-percentile(x_d,99))"}})json",
      req->rawRequest(), req->mr);
    req->collection("main");
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    auto bits = std::bit_cast<uint64_t>(req->scalar<double>("a"));
    if (separate) expected = bits;
    else EXPECT_EQ(expected, bits);
    EXPECT_TRUE(req->responses.back()->proto.ops.at("z")->isNull());
    ASSERT_EQ(1u, req->respWarnings().size());
    EXPECT_NE(std::string_view::npos, req->respWarnings()[0].message.find("op 'z'"));
  }
}

TEST_F(AggregateExprTest, percentileFieldRangeAndQueryBuckets) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "1", "x_i", 10, "when_dt", int64_t{10}, "bucket_i", 0, "cat_s", "a"),
                   flatdoc("id", "2", "x_i", 30, "when_dt", int64_t{30}, "bucket_i", 1, "cat_s", "b")}, UpdateMessage::COMMIT);
  helper.indexAll({flatdoc("id", "3", "x_i", 20, "when_dt", int64_t{20}, "bucket_i", 0, "cat_s", "a"),
                   flatdoc("id", "4", "x_i", 40, "when_dt", int64_t{40}, "bucket_i", 1, "cat_s", "b")}, UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"json({"ops":{"queries":{"query_facet":{"buckets":{
      "a":"cat_s:a","empty":"id:none"},"ops":{"pct":"percentile(x_i,50)"}}}}})json",
      req->rawRequest(), req->mr);
  auto& root = req->collection("main");
  root.expr("exact", "percentile(x_i,25)");
  root.expr("dates", "percentile(when_dt,50)");
  root.expr("missing", "percentile(other_i,50)");
  root.facet("field", "cat_s").limit(-1).expr("pct", "percentile(x_i,50)");
  root.rangeFacet("ranges", "bucket_i").range(0,3,1).mincount(0)
      .expr("pct", "percentile(x_i,50)");
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_DOUBLE_EQ(17.5, req->scalar<double>("exact"));
  EXPECT_DOUBLE_EQ(25, req->scalar<double>("dates"));
  EXPECT_TRUE(req->responses[0]->proto.ops.at("missing")->isNull());
  for (std::string_view name : {"field", "ranges", "queries"}) {
    auto& facet = *req->responses[0]->proto.ops.at(name)->facetResult();
    const auto& values = std::get<api::ArrVal>(facet.ops.at("pct")->kind).v;
    ASSERT_GE(values.size(), 2u);
    EXPECT_DOUBLE_EQ(15, values[0].asDouble()) << name;
    if (name == "queries") EXPECT_TRUE(values[1].isNull());
    else EXPECT_DOUBLE_EQ(35, values[1].asDouble()) << name;
    if (name == "ranges") {
      ASSERT_EQ(3u, values.size());
      EXPECT_TRUE(values[2].isNull());
    }
  }
  if (!LuxirTest::cachedStorage()) {
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

TEST_F(AggregateExprTest, percentileRankAccuracyAndParallelDeterminism) {
  CollectionHelper helper;
  auto values = indexPercentileData(helper, 12);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_GE(reader->segments().size(), 8u);
  const std::array<double, 7> percents{0, 0.1, 1, 50, 95, 99.9, 100};
  std::vector<uint64_t> expected;
  for (int run = 0; run < 7; run++) {
    auto req = localReq(helper.getSearchEngine());
    auto& root = req->collection("main");
    for (size_t i = 0; i < percents.size(); i++) {
      auto p = "p" + std::to_string(i);
      root.var(p, {.kind = percents[i]}).expr(p, "percentile(x_d,$" + p + ")");
    }
    req->execute(run == 0 ? 1 : -1);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    for (size_t i = 0; i < percents.size(); i++) {
      double x = req->scalar<double>("p" + std::to_string(i));
      if (run == 0) expected.push_back(std::bit_cast<uint64_t>(x));
      else EXPECT_EQ(expected[i], std::bit_cast<uint64_t>(x)) << run << " p=" << percents[i];
      double rank = (double)(std::lower_bound(values.begin(), values.end(), x) - values.begin())
          / (double)values.size();
      double q = percents[i] / 100.0;
      EXPECT_NEAR(q, rank, std::min(0.005, 0.002 + 3 * std::sqrt(q * (1 - q)) / 100.0));
    }
    EXPECT_DOUBLE_EQ(values.front(), req->scalar<double>("p0"));
    EXPECT_DOUBLE_EQ(values.back(), req->scalar<double>("p6"));
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

TEST_F(AggregateExprTest, percentileReplayMatchesOrderedBucketDomains) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "empty", "cat_s", "a"), UpdateMessage::COMMIT);
  indexPercentileData(helper, 6);
  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::SORT_KEY_ONLY;
  std::vector<std::byte> expected;
  for (auto feed : {FacetFeedStrategy::BUCKET_DOMAINS, FacetFeedStrategy::STRING_COLUMN_REPLAY}) {
    forcedFacetFeedStrategy = feed;
    auto req = localReq(helper.getSearchEngine());
    auto& facet = req->collection("main").facet("f", "cat_s").limit(-1);
    facet.expr("pct", "percentile(x_d,99.9)");
    facet.expr("spread", "percentile(x_d,99) - percentile(x_d,50)");
    facet.expr("mixed", "percentile(x_d,95) + cardinality(id)");
    req->execute(-1);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    std::vector<std::byte> encoded;
    ASSERT_TRUE(api::encode(*req->responses[0]->proto.ops.at("f")->facetResult(), encoded));
    if (feed == FacetFeedStrategy::BUCKET_DOMAINS) expected = encoded;
    else EXPECT_EQ(expected, encoded);
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

TEST_F(AggregateExprTest, orderedDriverFoldsPermutedSegmentCompletions) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* program = parseAggregate(memory, *schema, "percentile(x_d,99.9)");
  std::array<int, 4> order{0,1,2,3};
  uint64_t expected = 0;
  do {
    RequestMemTracker tracker(0);
    RequestMemResource resource(tracker, "ordered percentile");
    int created = 0, completed = 0;
    size_t firstBytes = 0;
    {
      SegmentMergeDriver<AggregateAccumulator> driver(4, [&](auto result) {
        EXPECT_EQ(4, result->releaseCount);
        uint64_t bits = std::bit_cast<uint64_t>(result->finish().doubleValue);
        if (expected == 0) expected = bits;
        EXPECT_EQ(expected, bits);
        completed++;
      });
      driver.setCreator([&] { created++; return new AggregateAccumulator(*program, &resource); });
      driver.setOrdered(&resource);
      for (int segment : order) {
        driver.contribute((size_t)segment, [&](auto& accumulator) {
          EXPECT_FALSE(accumulator.finish().valid);
          for (int i = 0; i < 1200; i++) {
            accumulator.add(0, ValueResult::floating(std::exp((double)((i * 7 + segment) % 100) / 10)));
          }
        });
        EXPECT_EQ(order.back() == segment ? 1 : 0, completed);
        if (order == std::array<int,4>{0,1,2,3}) {
          if (segment == 0) firstBytes = resource.bytes();
          EXPECT_LE(resource.bytes(), firstBytes * 2);
        }
      }
      EXPECT_EQ(4, created);
    }
    EXPECT_EQ(0u, tracker.bytes());
  } while (std::next_permutation(order.begin(), order.end()));
}

TEST_F(AggregateExprTest, percentileReplayFailureReleasesSegmentAndRunningStates) {
  CollectionHelper helper;
  indexPercentileData(helper, 3);
  auto guard = facetAggregateOverrides();
  forcedFacetFeedStrategy = FacetFeedStrategy::STRING_COLUMN_REPLAY;
  for (size_t ceiling : {10000u, 20000u}) {
    forcedRequestMemoryMaxBytes = ceiling;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").facet("f", "cat_s").limit(-1).expr("pct", "percentile(x_d,95)");
    req->execute(false);
    EXPECT_FALSE(req->ok()) << ceiling;
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

TEST_F(AggregateExprTest, orderedPendingDigestsReleaseOnAllocationFailure) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* program = parseAggregate(memory, *schema, "percentile(x_i,50)");
  RequestMemTracker tracker(1024 * 1024);
  RequestMemResource resource(tracker, "ordered percentile");
  {
    SegmentMergeDriver<AggregateAccumulator> driver(4, [](auto) { ADD_FAILURE(); });
    driver.setCreator([&] { return new AggregateAccumulator(*program, &resource); });
    driver.setOrdered(&resource);
    driver.contribute(3, [&](auto& accumulator) {
      for (int i = 0; i < 1200; i++) accumulator.add(0, ValueResult::integer(i));
    });
    size_t reserved = tracker.ceiling() - tracker.bytes();
    tracker.charge(reserved, "ordered percentile", "other live state");
    EXPECT_THROW(driver.contribute(2, [&](auto& accumulator) {
      accumulator.add(0, ValueResult::integer(1));
    }), ResourceExhaustedError);
    tracker.release(reserved);
    EXPECT_GT(tracker.bytes(), 0u);
  }
  EXPECT_EQ(0u, tracker.bytes());
}

TEST_F(AggregateExprTest, orderedMergeFailureReleasesFreshAndRunningDigests) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* program = parseAggregate(memory, *schema, "percentile(x_i,50,20)");
  RequestMemTracker tracker(16384);
  RequestMemResource resource(tracker, "ordered percentile");
  size_t reserved = 0;
  {
    SegmentMergeDriver<AggregateAccumulator> driver(2, [](auto) { ADD_FAILURE(); });
    driver.setCreator([&] { return new AggregateAccumulator(*program, &resource); });
    driver.setOrdered(&resource);
    driver.contribute(0, [&](auto& accumulator) { accumulator.add(0, ValueResult::integer(0)); });
    EXPECT_THROW(driver.contribute(1, [&](auto& accumulator) {
      for (int i = 0; i < 100; i++) accumulator.add(0, ValueResult::integer(i));
      reserved = tracker.ceiling() - tracker.bytes();
      tracker.charge(reserved, "ordered percentile", "other live state");
    }), ResourceExhaustedError);
    tracker.release(reserved);
  }
  EXPECT_EQ(0u, tracker.bytes());
}

TEST_F(AggregateExprTest, dataFailuresMergeAndFinishAsNull) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;

  AggregateProgram* doubleSum =
      parseAggregate(memory, *schema, "sum(price_d)");

  AggregateProgram* intSum =
      parseAggregate(memory, *schema, "sum(price_i)");
  AggregateAccumulator batched(*intSum);
  std::array<ScalarValueResult, 4> integers{
      ScalarValueResult::integer(std::numeric_limits<int64_t>::max()),
      ScalarValueResult{},
      ScalarValueResult::integer(-std::numeric_limits<int64_t>::max()),
      ScalarValueResult::integer(1)};
  batched.addBatch(0, integers);
  ASSERT_TRUE(batched.finish().valid);
  EXPECT_EQ((__int128)1, batched.finish().intValue);

  AggregateAccumulator left(*doubleSum);
  AggregateAccumulator right(*doubleSum);
  left.add(0, ValueResult::floating(std::numeric_limits<double>::max()));
  right.add(0, ValueResult::floating(std::numeric_limits<double>::max()));
  EXPECT_NO_THROW(AggregateAccumulator::merge(&left, &right));
  BucketScalar nonFinite = left.finish();
  EXPECT_EQ(AggregateFailure::NON_FINITE_SUM, nonFinite.failure);

  AggregateAccumulator nonFiniteBatch(*doubleSum);
  std::array<ScalarValueResult, 2> floating{
      ScalarValueResult::floating(std::numeric_limits<double>::max()),
      ScalarValueResult::floating(std::numeric_limits<double>::max())};
  nonFiniteBatch.addBatch(0, floating);
  EXPECT_EQ(AggregateFailure::NON_FINITE_SUM,
            nonFiniteBatch.finish().failure);

  AggregateProgram* average =
      parseAggregate(memory, *schema, "avg(price_d)");
  AggregateAccumulator nonFiniteAverage(*average);
  nonFiniteAverage.add(
      0, ValueResult::floating(std::numeric_limits<double>::max()));
  nonFiniteAverage.add(
      0, ValueResult::floating(std::numeric_limits<double>::max()));
  EXPECT_EQ(AggregateFailure::NON_FINITE_AVERAGE,
            nonFiniteAverage.finish().failure);

  AggregateProgram* product = parseAggregate(
      memory, *schema, "sum(x_i) * sum(x_i)");
  AggregateAccumulator overflow(*product);
  for (uint32_t producer = 0; producer < product->producers.size(); producer++) {
    overflow.add(producer, ValueResult::integer(
        std::numeric_limits<int64_t>::max()));
    overflow.add(producer, ValueResult::integer(
        std::numeric_limits<int64_t>::max()));
  }
  BucketScalar tooWide = overflow.finish();
  EXPECT_EQ(AggregateFailure::INT128_OVERFLOW, tooWide.failure);

  AggregateProgram* countProgram =
      parseAggregate(memory, *schema, "sum(x_i)");
  AggregateAccumulator countOverflow(*countProgram);
  countOverflow.add(0, ValueResult::integer(0));
  for (int i = 0; i < 64; i++) {
    AggregateAccumulator::merge(&countOverflow, &countOverflow);
  }
  EXPECT_EQ(AggregateFailure::COUNT_OVERFLOW,
            countOverflow.finish().failure);

  AggregateProgram* floatingProduct = parseAggregate(
      memory, *schema, "sum(price_d) * sum(price_d)");
  AggregateAccumulator expressionOverflow(*floatingProduct);
  expressionOverflow.add(
      0, ValueResult::floating(std::numeric_limits<double>::max()));
  EXPECT_EQ(AggregateFailure::NON_FINITE_EXPRESSION,
            expressionOverflow.finish().failure);

  AggregateProgram* squareRoot =
      parseAggregate(memory, *schema, "sqrt(sum(x_i))");
  AggregateAccumulator domainFailure(*squareRoot);
  domainFailure.add(0, ValueResult::integer(-1));
  EXPECT_EQ(AggregateFailure::NON_FINITE_EXPRESSION,
            domainFailure.finish().failure);

  AggregateAccumulator valueFailure(*doubleSum);
  valueFailure.fail(AggregateFailure::VALUE_EVALUATION);
  EXPECT_EQ(AggregateFailure::VALUE_EVALUATION,
            valueFailure.finish().failure);

  api::Val output;
  writeAggregateValue(output, nonFinite);
  EXPECT_TRUE(output.isNull());
}

TEST_F(AggregateExprTest, runtimeWarningsAreThreadSafeAndDeduplicated) {
  auto req = localReq(luxirNode->getSearchEngine());
  std::string message = "aggregate op 'wide' emitted null: ";
  message += aggregateFailureReason(AggregateFailure::INT64_OUTPUT_OVERFLOW);
  std::array<std::thread, 8> writers;
  for (std::thread& writer : writers) {
    writer = std::thread([&] {
      req->record->warnOnce("aggregate_eval_failed", message);
    });
  }
  for (std::thread& writer : writers) writer.join();
  req->collection("main").topDocs("q").allQuery().limit(1);
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  ASSERT_EQ(1u, req->respWarnings().size());
  EXPECT_EQ("aggregate_eval_failed", req->respWarnings()[0].code);
  EXPECT_EQ(message, req->respWarnings()[0].message);
}

TEST_F(AggregateExprTest, exprOpExecutesOverRootDomain) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "a", "price_i", 10), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "b", "price_i", 20), UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").var("scale", {.kind = int64_t{2}}).expr("revenue", "sum(price_i * $scale)");
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(60, req->scalar<int64_t>("revenue"));
}

TEST_F(AggregateExprTest, columnNaNsAreMissingAndInfinitiesReachAggregates) {
  CollectionHelper helper;
  helper.index(flatdoc(
      "id", "a", "low_d", -std::numeric_limits<double>::infinity(),
      "nan_d", std::numeric_limits<double>::quiet_NaN(),
      "total_d", 1.0), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc(
      "id", "b", "low_d", 5.0, "nan_d", 7.0,
      "total_d", std::numeric_limits<double>::infinity()),
      UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  auto& collection = req->collection("main");
  collection.expr("minimum", "min(low_d)");
  collection.expr("bucket_minimum", "min(min(low_d), 0)");
  collection.expr("without_nan", "min(nan_d)");
  collection.expr("total", "sum(total_d)");
  // count() decodes only a column that can hold NaN: infinities count.
  collection.expr("nan_count", "sum(count(nan_d))");
  collection.expr("low_count", "sum(count(low_d))");
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1, req->scalar<int64_t>("nan_count"));
  EXPECT_EQ(2, req->scalar<int64_t>("low_count"));
  EXPECT_EQ(-std::numeric_limits<double>::infinity(),
            req->scalar<double>("minimum"));
  EXPECT_EQ(-std::numeric_limits<double>::infinity(),
            req->scalar<double>("bucket_minimum"));
  EXPECT_DOUBLE_EQ(7.0, req->scalar<double>("without_nan"));
  const auto* total = req->responses[0]->proto.ops.find("total");
  ASSERT_NE(nullptr, total);
  EXPECT_TRUE((**total).isNull());
  ASSERT_EQ(1u, req->respWarnings().size());
  EXPECT_NE(req->respWarnings()[0].message.find("aggregate op 'total'"),
            std::string_view::npos);
  EXPECT_NE(req->respWarnings()[0].message.find("sum produced"),
            std::string_view::npos);
}

TEST_F(AggregateExprTest, stringFacetInlineSortsExprMetricByOpName) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "cat_s", "a", "price_i", 10,
                       "qty_i", 2), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "2", "cat_s", "b", "price_i", 30,
                       "qty_i", 1), UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "3", "cat_s", "a", "price_i", 20,
                       "qty_i", 1), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "4", "cat_s", "c", "price_i", 99),
               UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  auto& facet = req->collection("main").facet("categories", "cat_s").limit(3);
  facet.expr("weighted", "sum(price_i * qty_i) / sum(qty_i)");
  qb::sort(facet, "weighted", qb::DESC);
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto* result = req->responses[0]->proto.ops.at("categories")->facetResult();
  ASSERT_NE(nullptr, result);
  const auto& ids = std::get<api::ColStr>(result->bucket_ids->kind).v;
  ASSERT_EQ(3u, ids.size());
  EXPECT_EQ("b", ids[0]);
  EXPECT_EQ("a", ids[1]);
  EXPECT_EQ("c", ids[2]);
  const auto& values = std::get<api::ArrVal>(result->ops.at("weighted")->kind).v;
  ASSERT_EQ(3u, values.size());
  EXPECT_DOUBLE_EQ(30.0, values[0].asDouble());
  EXPECT_DOUBLE_EQ(40.0 / 3.0, values[1].asDouble());
  EXPECT_TRUE(values[2].isNull());
  EXPECT_EQ(0u, req->memoryTracker.bytes());

  auto asc = localReq(helper.getSearchEngine());
  auto& ascFacet = asc->collection("main")
      .facet("categories", "cat_s").limit(3);
  ascFacet.expr("weighted", "sum(price_i * qty_i) / sum(qty_i)");
  qb::sort(ascFacet, "weighted", qb::ASC);
  asc->execute(false);
  ASSERT_TRUE(asc->ok()) << asc->errorMsg();
  const auto* ascResult =
      asc->responses[0]->proto.ops.at("categories")->facetResult();
  ASSERT_NE(nullptr, ascResult);
  const auto& ascIds = std::get<api::ColStr>(ascResult->bucket_ids->kind).v;
  ASSERT_EQ(3u, ascIds.size());
  EXPECT_EQ("a", ascIds[0]);
  EXPECT_EQ("b", ascIds[1]);
  EXPECT_EQ("c", ascIds[2]);
}

TEST_F(AggregateExprTest, stringFacetInlineEmitsNullAndWarningOnFailure) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "cat_s", "bad", "x_i", -1),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "2", "cat_s", "ok", "x_i", 4),
               UpdateMessage::COMMIT);

  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  auto req = localReq(helper.getSearchEngine());
  auto& facet = req->collection("main").facet("f", "cat_s").limit(2);
  facet.expr("root", "sqrt(sum(x_i))");
  facet.expr("absent", "sum(absent_i)");
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
  ASSERT_NE(nullptr, result);
  const auto& roots = std::get<api::ArrVal>(result->ops.at("root")->kind).v;
  const auto& missing = std::get<api::ArrVal>(result->ops.at("absent")->kind).v;
  ASSERT_EQ(2u, roots.size());
  EXPECT_TRUE(roots[0].isNull());
  EXPECT_DOUBLE_EQ(2.0, roots[1].asDouble());
  EXPECT_TRUE(missing[0].isNull());
  EXPECT_TRUE(missing[1].isNull());
  ASSERT_EQ(1u, req->respWarnings().size());
  EXPECT_EQ("aggregate_eval_failed", req->respWarnings()[0].code);
  EXPECT_NE(std::string(req->respWarnings()[0].message).find("aggregate op 'root'"),
            std::string::npos);
}

TEST_F(AggregateExprTest,
       denseAndSparseInlineEntriesMatchOnRemappedMultiValueSegments) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "1", "cat_ss", vecs("a", "c"), "x_i", 1),
      flatdoc("id", "2", "cat_ss", vecs("b"), "x_i", 10),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "3", "x_i", 100),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "4", "cat_ss", vecs("b", "c"), "x_i", 20),
      flatdoc("id", "5", "cat_ss", vecs("d"), "x_i", 5),
  }, UpdateMessage::COMMIT).success);

  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  auto run = [&](InlineFacetEntryMode mode) {
    forcedInlineFacetEntryMode = mode;
    auto req = localReq(helper.getSearchEngine());
    auto& facet = req->collection("main").facet("f", "cat_ss").limit(4);
    facet.expr("metric", "avg(x_i)");
    qb::sort(facet, "metric", qb::DESC);
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(0u, req->memoryTracker.bytes());
    std::vector<std::byte> encoded;
    const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
    EXPECT_NE(nullptr, result);
    if (result != nullptr) {
      EXPECT_TRUE(api::encode(*result, encoded));
    }
    return encoded;
  };

  EXPECT_EQ(run(InlineFacetEntryMode::FORCE_DENSE),
            run(InlineFacetEntryMode::FORCE_SPARSE));
}

TEST_F(AggregateExprTest, deniedDenseInlineEntriesFallBackToSparse) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int32_t i = 0; i < 100; i++) {
    docs.push_back(flatdoc(
        "id", std::to_string(i), "cat_s", "bucket-" + std::to_string(i),
        "pick_s", i == 0 ? "yes" : "no", "x_i", i + 1));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  InlineFacetEntryStats stats;
  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  forcedInlineFacetEntryMode = InlineFacetEntryMode::FORCE_DENSE;
  inlineFacetEntryStatsForTests = &stats;
  forcedRequestMemoryMaxBytes = 512;
  auto req = localReq(helper.getSearchEngine());
  auto& top = req->topDocs("q");
  top.countLimit().matchQuery("pick_s", "yes");
  auto& facet = top.facet("f", "cat_s").limit(1);
  facet.expr("metric", "sum(x_i)");
  qb::sort(facet, "metric", qb::DESC);
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(0u, stats.denseTables.load());
  EXPECT_EQ(1u, stats.sparseTables.load());
  EXPECT_EQ(1u, stats.denseFallbacks.load());
  const auto* result = req->docList("q")->ops.at("f")->facetResult();
  ASSERT_NE(nullptr, result);
  ASSERT_EQ(1u, result->counts.size());
  EXPECT_EQ(1, result->counts[0]);
  const auto& values =
      std::get<api::ArrVal>(result->ops.at("metric")->kind).v;
  ASSERT_EQ(1u, values.size());
  EXPECT_EQ(1, values[0].asInt());
  if (!LuxirTest::cachedStorage()) {
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

TEST_F(AggregateExprTest, denseInlineMergePropagatesAggregateFailure) {
  CollectionHelper helper;
  constexpr int32_t SEGMENTS = 8;
  constexpr int32_t DOCS_PER_SEGMENT = 1000;
  for (int32_t segment = 0; segment < SEGMENTS; segment++) {
    std::vector<Doc> docs;
    docs.reserve(DOCS_PER_SEGMENT);
    for (int32_t doc = 0; doc < DOCS_PER_SEGMENT; doc++) {
      docs.push_back(flatdoc(
          "id", std::to_string(segment * DOCS_PER_SEGMENT + doc),
          "cat_s", "a", "x_i", segment == 3 ? -1 : 4));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  InlineFacetEntryStats stats;
  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  forcedInlineFacetEntryMode = InlineFacetEntryMode::FORCE_DENSE;
  inlineFacetEntryStatsForTests = &stats;
  auto req = localReq(helper.getSearchEngine());
  auto& facet = req->collection("main").facet("f", "cat_s").limit(1);
  facet.expr("metric", "sum(sqrt(x_i))");
  qb::sort(facet, "metric", qb::DESC);
  req->execute(true);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  // One worker can take all the segments, and then there is nothing to merge.
  EXPECT_EQ(stats.denseTables.load() > 1, stats.denseMerges.load() > 0);
  const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
  const auto& values =
      std::get<api::ArrVal>(result->ops.at("metric")->kind).v;
  ASSERT_EQ(1u, values.size());
  EXPECT_TRUE(values[0].isNull());
  ASSERT_EQ(1u, req->respWarnings().size());
  EXPECT_EQ("aggregate_eval_failed", req->respWarnings()[0].code);
}

TEST_F(AggregateExprTest, budgetedInlineFacetTableMergesSparseIntoDense) {
  RequestMemTracker tracker(1200);
  InlineFacetEntryStats stats;
  {
    FacetEntryTable dense;
    FacetEntryTable sparse;
    std::span<SearchOp::InlineCalculator*> calculators;
    dense.configure(calculators, tracker, 100, "dense", &stats);
    sparse.configure(calculators, tracker, 100, "sparse", &stats);
    dense.initialize(1, true, false);
    EXPECT_EQ(100u * sizeof(int64_t) + sizeof(int64_t), tracker.bytes());
    sparse.initialize(1, true, false);

    EXPECT_EQ(1u, stats.denseTables.load());
    EXPECT_EQ(1u, stats.sparseTables.load());
    EXPECT_EQ(1u, stats.denseFallbacks.load());
    dense.add(7, 0);
    sparse.add(7, 1);
    sparse.add(9, 2);
    dense.merge(sparse);

    EXPECT_EQ(1u, stats.mixedMerges.load());
    ASSERT_EQ(2u, dense.size());
    int64_t count7 = -1;
    int64_t count9 = -1;
    dense.forEachEntry([&](int64_t ord, char* entry) {
      if (ord == 7) count7 = loadUnaligned<int64_t>(entry);
      if (ord == 9) count9 = loadUnaligned<int64_t>(entry);
    });
    EXPECT_EQ(2, count7);
    EXPECT_EQ(1, count9);
    EXPECT_GT(tracker.bytes(), 0u);
  }
  EXPECT_EQ(0u, tracker.bytes());
}

TEST_F(AggregateExprTest, inlineMincountZeroPadsUntouchedKeys) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "1", "cat_s", "x", "pick_s", "yes", "x_i", 3),
      flatdoc("id", "2", "cat_s", "y", "pick_s", "no", "x_i", 5),
      flatdoc("id", "3", "cat_s", "z", "pick_s", "no", "x_i", 7),
  }, UpdateMessage::COMMIT).success);

  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  forcedInlineFacetEntryMode = InlineFacetEntryMode::FORCE_DENSE;
  auto req = localReq(helper.getSearchEngine());
  auto& top = req->topDocs("q");
  top.countLimit().matchQuery("pick_s", "yes");
  auto& facet = top.facet("f", "cat_s").limit(-1).mincount(0);
  facet.expr("metric", "sum(x_i)");
  qb::sort(facet, "metric", qb::DESC);
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto* result = req->docList("q")->ops.at("f")->facetResult();
  const auto& ids = std::get<api::ColStr>(result->bucket_ids->kind).v;
  // Untouched keys follow, in key order, as zero-count buckets.
  ASSERT_EQ(3u, ids.size());
  EXPECT_EQ("x", ids[0]);
  EXPECT_EQ("y", ids[1]);
  EXPECT_EQ("z", ids[2]);
  EXPECT_EQ((std::vector<int64_t>{1, 0, 0}), std::vector<int64_t>(result->counts.begin(), result->counts.end()));
}

TEST_F(AggregateExprTest, selectedStringBucketDomainsUseOrdinaryCalculator) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "cat_s", "a", "x_i", 10),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "2", "cat_s", "a", "x_i", 20),
               UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "3", "cat_s", "b", "x_i", 30),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "4", "cat_s", "c", "x_i", 100),
               UpdateMessage::COMMIT);

  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::SORT_KEY_ONLY;
  forcedFacetFeedStrategy = FacetFeedStrategy::BUCKET_DOMAINS;
  auto req = localReq(helper.getSearchEngine());
  auto& facet = req->collection("main").facet("f", "cat_s").limit(2);
  facet.expr("metric", "avg(x_i)");
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
  ASSERT_NE(nullptr, result);
  const auto& ids = std::get<api::ColStr>(result->bucket_ids->kind).v;
  const auto& values = std::get<api::ArrVal>(result->ops.at("metric")->kind).v;
  ASSERT_EQ(2u, ids.size());
  EXPECT_EQ("a", ids[0]);
  EXPECT_EQ("b", ids[1]);
  EXPECT_DOUBLE_EQ(15.0, values[0].asDouble());
  EXPECT_DOUBLE_EQ(30.0, values[1].asDouble());
}

TEST_F(AggregateExprTest, forcedStringReplayMatchesBucketDomains) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "parent_ss", vecs("a", "b"),
                       "x_i", 10, "qty_i", 2), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "2", "parent_ss", vecs("a"),
                       "x_i", 20, "qty_i", 1), UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "3", "parent_ss", vecs("b", "c"),
                       "x_i", 30, "qty_i", 3), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "4", "parent_ss", vecs("c"),
                       "x_i", 40, "qty_i", 4), UpdateMessage::COMMIT);

  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::SORT_KEY_ONLY;
  auto run = [&](FacetFeedStrategy feed) {
    forcedFacetFeedStrategy = feed;
    auto req = localReq(helper.getSearchEngine());
    auto& facet = req->collection("main").facet("f", "parent_ss").limit(2);
    facet.expr("ratio", "sum(x_i) / sum(qty_i)");
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(0u, req->memoryTracker.bytes());
    std::vector<std::byte> encoded;
    const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
    EXPECT_NE(nullptr, result);
    if (result != nullptr) {
      EXPECT_TRUE(api::encode(*result, encoded));
    }
    return encoded;
  };

  auto domains = run(FacetFeedStrategy::BUCKET_DOMAINS);
  EXPECT_EQ(domains, run(FacetFeedStrategy::STRING_COLUMN_REPLAY));
}

TEST_F(AggregateExprTest, requestMemoryBreakerCoversInlineAndReplay) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "cat_s", "a", "x_i", 10),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "2", "cat_s", "b", "x_i", 20),
               UpdateMessage::COMMIT);

  auto guard = facetAggregateOverrides();
  forcedRequestMemoryMaxBytes = 1;
  auto run = [&](bool replay) {
    forcedFacetSubOpInline = replay ? FacetSubOpInlineMode::SORT_KEY_ONLY
                                    : FacetSubOpInlineMode::ALL;
    forcedFacetFeedStrategy = replay
        ? FacetFeedStrategy::STRING_COLUMN_REPLAY
        : FacetFeedStrategy::BUCKET_DOMAINS;
    auto req = localReq(helper.getSearchEngine());
    auto& facet = req->collection("main").facet("limited", "cat_s").limit(2);
    facet.expr("metric", "sum(x_i)");
    if (!replay) qb::sort(facet, "metric", qb::DESC);
    req->execute(false);
    EXPECT_FALSE(req->ok());
    EXPECT_NE(req->errorMsg().find(
                  "request memory breaker 'facet aggregate state'"),
              std::string::npos);
    EXPECT_NE(req->errorMsg().find("facet 'limited' metric 'metric'"),
              std::string::npos);
    EXPECT_NE(req->errorMsg().find("attempted total"), std::string::npos);
    EXPECT_NE(req->errorMsg().find("ceiling of 1 bytes"),
              std::string::npos);
  };
  run(false);
  run(true);
}

TEST_F(AggregateExprTest, inlineFacetUsesPackedTableStrideAndReservation) {
  constexpr int32_t BUCKETS = 5000;
  CollectionHelper helper;
  std::vector<Doc> docs;
  docs.reserve(BUCKETS);
  for (int32_t i = 0; i < BUCKETS; i++) {
    docs.push_back(flatdoc("id", std::to_string(i),
                           "cat_s", "bucket-" + std::to_string(i),
                           "metric_d", (double)i));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  ArenaOwner memory;
  auto schema = helper.collection().getSchema();
  AggregateProgram* program =
      parseAggregate(memory, *schema, "min(metric_d)");
  constexpr size_t EXPECTED_STRIDE = 10;
  ASSERT_EQ(EXPECTED_STRIDE, AggregateStateView::bytes(*program));

  InlineFacetEntryStats stats;
  auto guard = facetAggregateOverrides();
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  forcedRequestMemoryMaxBytes = 256 * 1024;
  inlineFacetEntryStatsForTests = &stats;
  auto req = localReq(helper.getSearchEngine());
  auto& facet = req->collection("main").facet("f", "cat_s").limit(1);
  facet.expr("metric", "min(metric_d)");
  qb::sort(facet, "metric", qb::DESC);
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(sizeof(int64_t) + EXPECTED_STRIDE, stats.entryStride.load());
  EXPECT_EQ(1u, stats.denseTables.load());
  EXPECT_EQ(0u, req->memoryTracker.bytes());
}

TEST_F(AggregateExprTest, denseIntAvgInlineUsesFacetCountState) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "1", "cat_s", "a", "metric_i", 10),
      flatdoc("id", "2", "cat_s", "a", "metric_i", 20),
      flatdoc("id", "3", "cat_s", "b", "metric_i", 100),
  }, UpdateMessage::COMMIT).success);

  InlineAggregateStats stats;
  auto guard = facetAggregateOverrides();
  inlineAggregateStatsForTests = &stats;
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  forcedInlineFacetEntryMode = InlineFacetEntryMode::FORCE_DENSE;
  auto req = localReq(helper.getSearchEngine());
  auto& facet = req->collection("main").facet("f", "cat_s").limit(2);
  facet.expr("metric", "avg(metric_i)");
  qb::sort(facet, "metric", qb::DESC);
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
  const auto& ids = std::get<api::ColStr>(result->bucket_ids->kind).v;
  const auto& values =
      std::get<api::ArrVal>(result->ops.at("metric")->kind).v;
  ASSERT_EQ(2u, ids.size());
  EXPECT_EQ("b", ids[0]);
  EXPECT_EQ("a", ids[1]);
  EXPECT_DOUBLE_EQ(100.0, values[0].asDouble());
  EXPECT_DOUBLE_EQ(15.0, values[1].asDouble());
  EXPECT_EQ(17u, stats.stateBytesPerBucket.load());
  EXPECT_EQ(0u, stats.finalizedBytes.load());
  EXPECT_EQ(24u, stats.peakFinalizedBytes.load());
}

TEST_F(AggregateExprTest, missingIntColumnKeepsExplicitAvgCount) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "1", "cat_s", "a", "metric_i", 10),
      flatdoc("id", "2", "cat_s", "a"),
  }, UpdateMessage::COMMIT).success);

  InlineAggregateStats stats;
  auto guard = facetAggregateOverrides();
  inlineAggregateStatsForTests = &stats;
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  auto req = localReq(helper.getSearchEngine());
  auto& facet = req->collection("main").facet("f", "cat_s").limit(1);
  facet.expr("metric", "avg(metric_i)");
  qb::sort(facet, "metric", qb::DESC);
  req->execute(false);

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
  const auto& values =
      std::get<api::ArrVal>(result->ops.at("metric")->kind).v;
  ASSERT_EQ(1u, values.size());
  EXPECT_DOUBLE_EQ(10.0, values[0].asDouble());
  EXPECT_EQ(26u, stats.stateBytesPerBucket.load());
}

TEST_F(AggregateExprTest, defaultBudgetCoversHighCardinalityParallelExtremes) {
  constexpr size_t BUCKETS = 278741;
  constexpr size_t STRIDE = 10;
  constexpr size_t LIVE_PIECES = 32 + 1;
  constexpr size_t CHUNK_BYTES = 64 * 1024;
  constexpr size_t REQUIRED =
      BUCKETS * STRIDE * LIVE_PIECES + LIVE_PIECES * CHUNK_BYTES;
  static_assert(REQUIRED == 94147218);
  // The breaker defaults to 0 (track, never reject); the documented sizing
  // guidance for operators enabling it must still cover this workload.
  EXPECT_EQ(0u, SearchConfig{}.request_memory_max_bytes);
  EXPECT_GE(160ULL * 1024 * 1024, REQUIRED);

  constexpr size_t STATE_BYTES = BUCKETS * STRIDE;
  constexpr size_t RESERVED_PER_PIECE =
      ((STATE_BYTES + CHUNK_BYTES - 1) / CHUNK_BYTES) * CHUNK_BYTES;
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  forcedRequestMemoryMaxBytes = 0;
  auto req = localReq(luxirNode->getSearchEngine());
  std::latch reserved(LIVE_PIECES);
  std::latch release(1);
  std::array<std::exception_ptr, LIVE_PIECES> errors;
  std::array<std::thread, LIVE_PIECES> workers;
  for (size_t i = 0; i < workers.size(); i++) {
    workers[i] = std::thread([&, i] {
      size_t bytes = 0;
      try {
        bytes = req->memoryTracker.chargeUpTo(
            RESERVED_PER_PIECE, RESERVED_PER_PIECE,
            "facet aggregate state", "facet 'f' metric 'minimum'");
      } catch (...) {
        errors[i] = std::current_exception();
      }
      reserved.count_down();
      release.wait();
      if (bytes != 0) req->memoryTracker.release(bytes);
    });
  }
  reserved.wait();
  EXPECT_EQ(RESERVED_PER_PIECE * LIVE_PIECES,
            req->memoryTracker.bytes());
  release.count_down();
  for (std::thread& worker : workers) worker.join();
  for (const std::exception_ptr& error : errors) {
    if (error == nullptr) continue;
    try {
      std::rethrow_exception(error);
    } catch (const std::exception& exception) {
      ADD_FAILURE() << exception.what();
    }
  }
  EXPECT_EQ(0u, req->memoryTracker.bytes());
}

TEST_F(AggregateExprTest, requestMemoryBreakerComesFromNodeConfig) {
  LuxirConfig config;
  config.search.request_memory_max_bytes = 1;
  LuxirNode node(config);
  CollectionHelper helper(node);
  helper.index(flatdoc("id", "1", "cat_s", "a", "x_i", 10),
               UpdateMessage::COMMIT);

  auto guard = facetAggregateOverrides();
  forcedRequestMemoryMaxBytes = 0;
  forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
  auto req = localReq(helper.getSearchEngine());
  auto& facet = req->collection("main").facet("configured", "cat_s").limit(1);
  facet.expr("metric", "sum(x_i)");
  req->execute(false);

  EXPECT_FALSE(req->ok());
  EXPECT_NE(req->errorMsg().find(
                "request memory breaker 'facet aggregate state'"),
            std::string::npos);
  EXPECT_NE(req->errorMsg().find("facet 'configured' metric 'metric'"),
            std::string::npos);
  EXPECT_NE(req->errorMsg().find("ceiling of 1 bytes"),
            std::string::npos);
}

TEST_F(AggregateExprTest, rangeFacetFeedsExprChildrenInBindingBlocks) {
  CollectionHelper helper;
  for (int64_t i = 0; i < 70; i++) {
    helper.index(flatdoc("id", std::to_string(i), "bucket_i", i,
                         "x_i", i + 1),
                 i == 34 || i == 69 ? UpdateMessage::COMMIT
                                    : UpdateMessage::NO_COMMIT);
  }

  size_t blocks = 0;
  auto guard = facetAggregateOverrides();
  // Column metrics would otherwise join the count pass.
  forcedFacetSubOpInline = FacetSubOpInlineMode::SORT_KEY_ONLY;
  forcedRangeFacetBucketDomainByteBudget = 1;
  forcedRangeFacetBindingStateChunkBytes = 64 * 1024;
  facetBucketBlockCounter = &blocks;
  auto run = [&](std::string_view expression, int64_t multiplier) {
    auto req = localReq(helper.getSearchEngine());
    auto& facet = req->collection("main").rangeFacet("ranges", "bucket_i")
        .range(0, 70, 1).mincount(0);
    facet.expr("metric", expression);
    req->execute(false);

    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const auto* result =
        req->responses[0]->proto.ops.at("ranges")->facetResult();
    EXPECT_NE(nullptr, result);
    if (result != nullptr) {
      const auto& values =
          std::get<api::ArrVal>(result->ops.at("metric")->kind).v;
      EXPECT_EQ(70u, values.size());
      for (size_t i = 0; i < values.size(); i++) {
        EXPECT_EQ(((int64_t)i + 1) * multiplier, values[i].asInt());
      }
    }
  };

  run("sum(x_i)", 1);
  EXPECT_EQ(1u, blocks);

  std::string heavyExpression;
  for (int i = 0; i < 100; i++) {
    if (!heavyExpression.empty()) heavyExpression += "+";
    heavyExpression += "sum(x_i)";
  }
  blocks = 0;
  run(heavyExpression, 100);
  EXPECT_EQ(1u, blocks);
  disableAggregateSharingForTests = true;
  blocks = 0;
  run(heavyExpression, 100);
  EXPECT_GT(blocks, 1u);
}

// Column metrics under int field facets and range facets join the count pass
// (keyed batches, whole zones as runs) and match the bucket-domain feed and
// the per-document inline path, NaN counts included. run_i holds runs of 600
// documents in a run-length block, so its runs start off a 64-document word.
TEST_F(AggregateExprTest, fieldAndRangeFacetsFoldColumnMetricsIntoCountPass) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  constexpr std::array<int64_t, 8> runValues{5, 900000, 37, 400000, 123456, 7, 650000, 222222};
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 1500; i++) {
      int id = segment * 1500 + i;
      // x_i is missing on every fifth doc; y_d (exact quarters) is NaN on
      // every ninth; seq_i and when_dt (one per minute) are time-ordered.
      double y = id % 9 == 0 ? std::numeric_limits<double>::quiet_NaN() : (id % 40) / 4.0;
      Doc doc = flatdoc("id", std::to_string(id), "bucket_i", (int64_t)(id % 7),
          "seq_i", (int64_t)(id / 600), "run_i", runValues[(size_t)id / 600], "y_d", y,
          "when_dt", (int64_t)(1704067200000LL + (int64_t)id * 60000),
          "tags_is", std::vector<int64_t>{id % 3, id % 3 + 1});
      if (id % 5 != 0) doc.push_back(NameVal{"x_i", (int64_t)(id % 101 - 50)});
      docs.push_back(std::move(doc));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  for (auto& segment : helper.getIndexWriter()->snapshots.readers.getReader()->segments()) {
    IntColReader column(segment.postingsReader(), *segment.postingsReader().fieldInfo("run_i"));
    ASSERT_EQ((int)NumBlockKind::RUNS, (int)column.blockInfo(0).kind());
  }
  auto guard = facetAggregateOverrides();
  auto stats = [](std::string_view f) {
    std::string s(f);
    // sum(count(f)) and value_count(f) both run as value counts of f.
    return "{\"n\":\"sum(count(" + s + "))\",\"vc\":\"value_count(" + s + ")\",\"lo\":\"min(" + s
        + ")\",\"hi\":\"max(" + s + ")\",\"mean\":\"avg(" + s + ")\",\"total\":\"sum(" + s + ")\"}";
  };
  auto facet = [](std::string_view body, const std::string& ops, std::string_view query = "") {
    return std::string("{") + (query.empty() ? "" : "\"query\":\"" + std::string(query) + "\",")
        + "\"ops\":{\"f\":{" + std::string(body) + ",\"ops\":" + ops + "}}}}";
  };
  struct Case {
    std::string json;
    bool inlined;
    bool keyed;
    bool runs;
  };
  std::vector<Case> cases{
    {facet(R"("field_facet":{"field":"bucket_i","limit":2)", stats("x_i")), true, true, false},
    {facet(R"("field_facet":{"field":"bucket_i","limit":1,"sort":[{"expr":"total","dir":"desc"}])", stats("y_d")), true, true, false},
    {facet(R"("field_facet":{"field":"tags_is","limit":-1)", stats("y_d")), true, false, false},
    // A multi-valued int facet folds per document; seven values over a
    // one-bucket page fold the returned bucket after the count.
    {facet(R"("field_facet":{"field":"bucket_i","limit":1)", stats("x_i")), true, true, false},
    {facet(R"("range_facet":{"field":"bucket_i","start":0,"end":9,"gap":2,"mincount":0)", stats("x_i")), true, true, false},
    {facet(R"("range_facet":{"field":"bucket_i","start":1,"end":6,"gap":1)", stats("y_d"), "x_i:[0 TO *]"), true, true, false},
    {facet(R"("range_facet":{"field":"tags_is","start":0,"end":4,"gap":1)", stats("x_i")), true, true, false},
    {facet(R"("range_facet":{"field":"bucket_i","bounds":"data","gap":2)", stats("x_i")), true, true, false},
    {facet(R"("range_facet":{"field":"tags_is","bounds":"data","gap":1)", stats("y_d"), "x_i:[0 TO *]"), true, true, false},
    {facet(R"("range_facet":{"field":"seq_i","start":0,"end":8,"gap":1)", stats("y_d")), true, true, true},
    {facet(R"("range_facet":{"field":"seq_i","start":0,"end":8,"gap":2)", stats("x_i"), "bucket_i:[0 TO 4]"), true, true, true},
    {facet(R"("range_facet":{"field":"when_dt","start":"2024-01-01","end":"2024-01-05","gap":86400000)", stats("y_d")), true, true, true},
    {facet(R"("range_facet":{"field":"when_dt","bounds":"data","calendar_gap":{"n":1,"unit":"day"})", stats("x_i")), true, true, true},
    // Whole runs of a run-length block, under no domain, a bitset and an array.
    {facet(R"("range_facet":{"field":"run_i","start":0,"end":1000000,"gap":250000)", stats("y_d")), true, true, true},
    {facet(R"("range_facet":{"field":"run_i","start":0,"end":1000000,"gap":250000)", stats("x_i"), "bucket_i:[0 TO 4]"), true, true, true},
    {facet(R"("range_facet":{"field":"run_i","start":0,"end":1000000,"gap":250000)", stats("x_i"), "bucket_i:3"), true, true, true},
    // An expression input keeps the bucket-domain feed.
    {facet(R"("range_facet":{"field":"bucket_i","start":0,"end":9,"gap":3)", R"json({"m":"sum(x_i*2)"})json"), false, false, false},
  };
  for (auto& [json, inlined, keyed, runs] : cases) {
    SCOPED_TRACE(json);
    struct Run {
      SketchResults values;
      size_t tables;
      size_t batches;
      int64_t zoneRuns;
    };
    auto run = [&](FacetSubOpInlineMode mode, bool perDoc) {
      SearchOverridesGuard modeGuard(forcedFacetSubOpInline, inlineFacetEntryStatsForTests,
                                     disableKeyedInlineBatchesForTests);
      forcedFacetSubOpInline = mode;
      disableKeyedInlineBatchesForTests = perDoc;
      InlineFacetEntryStats entryStats;
      inlineFacetEntryStatsForTests = &entryStats;
      AggregateExecutionStats executionStats;
      SkipStatsScope skips;
      auto values = runSharedSketchRequest(helper, json, executionStats).values;
      return Run{std::move(values),
                 entryStats.denseTables.load() + entryStats.sparseTables.load(),
                 entryStats.keyedBatches.load(), (int64_t)SkipStats::rangeFacetZoneRuns};
    };
    Run domains = run(FacetSubOpInlineMode::SORT_KEY_ONLY, false);
    Run fused = run(FacetSubOpInlineMode::AUTO, false);
    Run perDoc = run(FacetSubOpInlineMode::AUTO, true);
    EXPECT_FALSE(fused.values.empty());
    EXPECT_EQ(domains.values, fused.values);
    EXPECT_EQ(domains.values, perDoc.values);
    EXPECT_EQ(inlined, fused.tables > 0);
    EXPECT_EQ(keyed, fused.batches > 0);
    if (runs) {
      EXPECT_GT(fused.zoneRuns, 0);
    }
  }
}

TEST_F(AggregateExprTest, denseTableHugePageBoundaryAndReuse) {
  RequestMemTracker tracker(0);
  for (size_t bytes : {bigBufferFloor - 8, bigBufferFloor, bigBufferFloor + 8}) {
    for (int reuse = 0; reuse < 2; ++reuse) {
      {
        FacetEntryTable table;
        int64_t keys = (int64_t)(bytes / sizeof(int64_t));
        table.configure({}, tracker, keys, "dense boundary", nullptr);
        table.initialize(3, true, false);
        EXPECT_EQ(tracker.bytes(), bigBufferStorage(bytes) + 3 * sizeof(int64_t));
        for (int64_t key : {int64_t{0}, keys / 2, keys - 1}) {
          auto* entry = table.resolveEntry(key);
          EXPECT_EQ(loadUnaligned<int64_t>(entry), 0);
          table.touchEntry(entry, 0);
          table.touchEntry(entry, 1);
          EXPECT_EQ(loadUnaligned<int64_t>(entry), 2);
        }
      }
      EXPECT_EQ(tracker.bytes(), 0);
    }
  }
}

TEST_F(AggregateExprTest, dateUnitsSurviveAggregateAndBucketResults) {
  CollectionHelper helper;
  SchemaBuilder builder;
  for (auto name : {"stamp", "absent"}) {
    auto& field = builder.field(name);
    field.type = api::FieldDef::FieldClass::DATE;
    field.unit = api::FieldDef::DateUnit::NS;
  }
  builder.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "stamp", 1, "when_dt", 1, "cat_s", "a"),
      flatdoc("id", "b", "stamp", 4, "when_dt", 2, "cat_s", "a")},
      UpdateMessage::COMMIT).success);
  auto schema = helper.collection().getSchema();
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ArenaOwner memory;
  struct Example { const char* expression; double expected; bool floating; ValueNature nature; };
  for (const auto& example : {
      Example{"min(stamp)", 1, false, ValueNature::DATE_NS},
      {"max(stamp)", 4, false, ValueNature::DATE_NS},
      {"avg(stamp)", 2.5, true, ValueNature::DATE_NS},
      {"percentile(stamp,50)", 2.5, true, ValueNature::DATE_NS},
      {"avg(stamp)+1", 3.5, true, ValueNature::DATE_NS},
      {"avg(stamp+1)", 3.5, true, ValueNature::DATE_NS},
      {"min(min(stamp),max(stamp))", 1, false, ValueNature::DATE_NS},
      {"max(min(stamp),max(stamp))", 4, false, ValueNature::DATE_NS},
      {"min(def(absent,stamp))", 1, false, ValueNature::DATE_NS},
      {"min(def(absent,7))", 7, false, ValueNature::DATE_NS},
      {"max(stamp)-min(stamp)", 3, false, ValueNature::NUMBER},
      {"avg(stamp)-min(stamp)", 1.5, true, ValueNature::NUMBER},
      {"min(stamp)-max(when_dt)", -1999999, false, ValueNature::NUMBER},
      {"max(when_dt)-max(stamp)", 1999996, false, ValueNature::NUMBER},
      {"avg(when_dt)-avg(stamp)", 1499997.5, true, ValueNature::NUMBER},
      {"avg(def(absent,when_dt))", 1500000, true, ValueNature::DATE_NS},
      {"avg(def(when_dt,stamp))", 1500000, true, ValueNature::DATE_NS},
      {"min(min(stamp,when_dt))", 1, false, ValueNature::DATE_NS},
      {"max(max(when_dt,stamp))", 2000000, false, ValueNature::DATE_NS},
      {"min(min(stamp),min(when_dt))", 1, false, ValueNature::DATE_NS},
      {"max(when_dt) > max(stamp)", 1, false, ValueNature::NUMBER},
      {"max(when_dt) >= max(stamp)", 1, false, ValueNature::NUMBER},
      {"max(when_dt) < max(stamp)", 0, false, ValueNature::NUMBER},
      {"max(when_dt) <= max(stamp)", 0, false, ValueNature::NUMBER},
      {"max(when_dt) == max(stamp)", 0, false, ValueNature::NUMBER},
      {"max(when_dt) != max(stamp)", 1, false, ValueNature::NUMBER},
      {"max(stamp) < max(when_dt)", 1, false, ValueNature::NUMBER},
      {"max(stamp) <= max(when_dt)", 1, false, ValueNature::NUMBER},
      {"max(stamp) > max(when_dt)", 0, false, ValueNature::NUMBER},
      {"max(stamp) >= max(when_dt)", 0, false, ValueNature::NUMBER},
      {"max(stamp) == max(when_dt)", 0, false, ValueNature::NUMBER},
      {"max(stamp) != max(when_dt)", 1, false, ValueNature::NUMBER},
      {"max(max(when_dt),max(stamp)) == max(when_dt)", 1, false, ValueNature::NUMBER},
      {"avg(when_dt) > avg(stamp)", 1, false, ValueNature::NUMBER},
      {"max(when_dt) == max(stamp) + 1999996", 1, false, ValueNature::NUMBER},
      {"max(avg(when_dt),avg(stamp))", 1500000, true, ValueNature::DATE_NS}}) {
    SCOPED_TRACE(example.expression);
    auto* program = parseAggregate(memory, *schema, example.expression);
    EXPECT_EQ(example.nature, program->root().nature);
    BucketScalar result = evaluate(*program, *reader, reader->segments()[0]);
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(example.nature, result.nature);
    EXPECT_EQ(example.floating ? BucketValueType::DOUBLE : BucketValueType::INT128, result.type);
    EXPECT_DOUBLE_EQ(example.expected, example.floating ? result.doubleValue : (double)result.intValue);
  }
  expectParseError(memory, *schema, "sum(stamp)", "cannot aggregate a DATE");
  expectParseError(memory, *schema, "max(stamp)+min(when_dt)", "cannot add two DATE");

  // The same native ns values must survive dense, keyed, replay and shared
  // aggregate execution, including a DOUBLE date with a fractional tick.
  auto guard = facetAggregateOverrides();
  for (auto feed : {FacetFeedStrategy::BUCKET_DOMAINS, FacetFeedStrategy::STRING_COLUMN_REPLAY}) {
    forcedFacetFeedStrategy = feed;
    for (bool separate : {false, true}) {
      disableAggregateSharingForTests = separate;
      disableDenseFacetStateForTests = separate;
      auto req = localReq(helper.getSearchEngine());
      auto& root = req->collection("main");
      root.expr("mid", "avg(stamp)");
      root.expr("pct", "percentile(stamp,50)");
      auto& facet = root.facet("f", "cat_s").limit(-1);
      facet.expr("mid", "avg(stamp)");
      facet.expr("lo", "min(stamp)");
      facet.expr("hi", "max(stamp)");
      req->execute();
      ASSERT_OK(req);
      EXPECT_DOUBLE_EQ(2.5, req->scalar<double>("mid"));
      EXPECT_DOUBLE_EQ(2.5, req->scalar<double>("pct"));
      auto& result = *req->responses[0]->proto.ops.at("f")->facetResult();
      EXPECT_DOUBLE_EQ(2.5, std::get<api::ArrVal>(result.ops.at("mid")->kind).v[0].asDouble());
      EXPECT_EQ(1, std::get<api::ArrVal>(result.ops.at("lo")->kind).v[0].asInt());
      EXPECT_EQ(4, std::get<api::ArrVal>(result.ops.at("hi")->kind).v[0].asInt());
    }
  }
}

TEST_F(AggregateExprTest, dateUnitIsPartOfProducerIdentityAndSameUnitTreesAreUnconverted) {
  ArenaOwner memory;
  auto base = Schema::createDefaultSchema();
  AggregateProgram* millis = nullptr;
  AggregateProgram combined(*memory.arena);
  for (bool nanos : {false, true}) {
    SchemaBuilder builder;
    auto& field = builder.field("stamp");
    field.type = api::FieldDef::FieldClass::DATE;
    field.unit = nanos ? api::FieldDef::DateUnit::NS : api::FieldDef::DateUnit::MS;
    auto schema = builder.build(base.get());
    auto* program = parseAggregate(memory, *schema, "max(stamp)-min(stamp)");
    ASSERT_EQ(3u, program->nodes.size());
    EXPECT_EQ(AggregateNodeKind::FUNCTION, program->root().kind);
    EXPECT_EQ(ValueFunctionRegistry::find("sub"), program->root().function);
    EXPECT_EQ(2, program->root().childCount);
    EXPECT_EQ(0, program->root().children[0]);
    EXPECT_EQ(1, program->root().children[1]);
    for (int i = 0; i < 2; i++) {
      EXPECT_EQ(AggregateNodeKind::AGGREGATE, program->nodes[i].kind);
      EXPECT_EQ(nanos ? ValueNature::DATE_NS : ValueNature::DATE_MS, program->nodes[i].nature);
      EXPECT_EQ(1u, program->producers[i].input->nodes.size());
    }
    EXPECT_EQ(ValueNature::NUMBER, program->root().nature);
    const auto& producer = program->producers[0];
    uint32_t index = combined.addProducer(producer);
    EXPECT_EQ(nanos ? 1u : 0u, index);
    EXPECT_EQ(index, combined.addProducer(producer));
    if (!nanos) millis = program;
    else {
      EXPECT_FALSE(producer.sameState(millis->producers[0]));
      // Even with matching output metadata, input identity includes the unit.
      AggregateProducer differentInput = producer;
      differentInput.resolved.nature = millis->producers[0].resolved.nature;
      EXPECT_FALSE(differentInput.sameState(millis->producers[0]));
      AggregateProducer differentOutput = millis->producers[0];
      differentOutput.resolved.nature = producer.resolved.nature;
      EXPECT_FALSE(differentOutput.sameState(millis->producers[0]));
    }
  }
}

TEST_F(AggregateExprTest, wholeSegmentMetricsUseColumnSummaries) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  std::mt19937_64 random(5);
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 1500; i++) {
      int doc = segment * 1500 + i;
      double fare = i % 97 == 5 ? std::numeric_limits<double>::quiet_NaN() : (double)(random() % 100000) / 8;
      Doc d = flatdoc("id", std::to_string(doc), "n_i", (int64_t)(random() % 2000001) - 1000000,
          "t_dt", (int64_t)1700000000000 + (int64_t)(random() % 100000000), "x_d", fare,
          "y_f", (float)fare);
      if (i % 3 == 0) d = flatdoc("id", std::to_string(doc), "n_i", (int64_t)i, "s_i", (int64_t)(i * 7),
          "t_dt", (int64_t)1700000000000 + i, "x_d", fare, "y_f", (float)fare);
      docs.push_back(d);
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  // A segment without the fields, and one deleted doc in the second segment.
  std::vector<Doc> bare;
  for (int i = 0; i < 300; i++) bare.push_back(flatdoc("id", "bare" + std::to_string(i)));
  helper.indexAll(bare, UpdateMessage::COMMIT);
  ASSERT_TRUE(helper.deleteById("1503", UpdateMessage::COMMIT).success);

  std::array<std::string, 5> fields{"n_i", "s_i", "t_dt", "x_d", "y_f"};
  auto walked = runColumnMetrics(helper, fields, false);
  auto summarized = runColumnMetrics(helper, fields, true);
  EXPECT_EQ(walked.values, summarized.values);
  EXPECT_EQ(walked.warnings, summarized.warnings);
  EXPECT_EQ(0u, walked.summaryLeaves);
  // n_i, t_dt and both floating minima cover three clean leaves in segment
  // one and two in segment two. Every leaf has NaNs, so max walks. Only the
  // unfiltered segment can summarize its sparse integer column.
  EXPECT_EQ((4 + 3 + 2) * (3u + 2u) + 4u, summarized.summaryLeaves);

  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  walked = runColumnMetrics(helper, fields, false);
  summarized = runColumnMetrics(helper, fields, true);
  EXPECT_EQ(walked.values, summarized.values);
  EXPECT_EQ(walked.warnings, summarized.warnings);
  EXPECT_EQ((4 + 3 + 2) * 6u + 4 * 2u, summarized.summaryLeaves);
}

// min(min(f)) and its kin over a multi-valued field answer from the bounds and
// leaf zones of the column, whether or not documents hold several values.
TEST_F(AggregateExprTest, multiValuedReducersUseColumnSummaries) {
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  struct Values { std::vector<int64_t> n; std::vector<double> x; };
  auto one = [](int i) { return Values{{i * 37 % 1000 - 400}, {i % 5 == 0 ? -0.0 : i * 0.5 - 90}}; };
  auto two = [&](int i) {
    auto v = one(i);
    if (i % 3 == 0) { v.n.push_back(2000 + i); v.x.push_back(3000.5 + i); }
    return v;
  };
  auto withNaN = [&](int i) { auto v = two(i); if (i % 200 == 7) v.x = {nan}; if (i == 9) v.x = {nan, 1.0}; return v; };
  auto zeros = [](int i) { return Values{{i % 2, 0}, i % 2 ? std::vector<double>{0.0, -0.0} : std::vector<double>{-0.0, 0.0}}; };
  auto allNaN = [&](int) { return Values{{1}, {nan}}; };
  const std::vector<std::string> direct{"min(min(F))", "max(max(F))"};
  const std::vector<std::string> crossed{"max(min(F))", "min(max(F))", "min(sum(F))", "sum(sum(F))",
                                         "sum(min(F))", "avg(max(F))"};
  for (bool array : {false, true}) {
    auto check = [&](std::string_view label, auto values, bool missing, bool deletes, std::string_view query,
                     std::string_view field, const std::vector<std::string>& ops, bool summarizes) {
      SCOPED_TRACE(std::format("{} array={} query={} field={}", label, array, query, field));
      CollectionHelper helper;
      helper.clear();
      SchemaBuilder schema;
      for (auto [name, type] : {std::pair{"n_is", api::FieldDef::FieldClass::INT},
               {"x_ds", api::FieldDef::FieldClass::DOUBLE}, {"y_fs", api::FieldDef::FieldClass::FLOAT}}) {
        auto& def = schema.field(name);
        def.type = type;
        def.multi = array ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
      }
      schema.set(helper.collection());
      std::vector<Doc> docs;
      for (int i = 0; i < 1100; i++) {
        Doc doc = flatdoc("id", std::to_string(i), "tag_s", i < 1024 ? "low" : "high");
        if (!missing || i % 4 != 1) {
          Values v = values(i);
          doc.push_back({"n_is", v.n});
          doc.push_back({"x_ds", v.x});
          doc.push_back({"y_fs", v.x});
        }
        docs.push_back(doc);
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
      if (deletes) {
        ASSERT_TRUE(helper.deleteById("3", UpdateMessage::COMMIT).success);
      }
      auto run = [&](bool summaries, size_t& leaves) {
        SearchOverridesGuard guard(aggregateExecutionStatsForTests, disableColumnSummaryAggregatesForTests);
        AggregateExecutionStats stats;
        aggregateExecutionStatsForTests = &stats;
        disableColumnSummaryAggregatesForTests = !summaries;
        std::string json = "{";
        for (std::string op : ops) {
          op.replace(op.find('F'), 1, field);
          json += std::format("{}\"m{}\":\"{}\"", json.size() == 1 ? "" : ",", json.size(), op);
        }
        auto req = localReq(helper.getSearchEngine());
        parseQueryRequest(api::build::arenaStr(req->mr, std::format(
            R"({{"ops":{{"q":{{"top_docs":{{"query":{{"expr":"{}"}},"limit":0,"ops":{}}}}}}}}})", query, json + "}")),
            req->rawRequest(), req->mr);
        req->collection("main").execute(false);
        EXPECT_TRUE(req->ok()) << req->errorMsg();
        leaves = stats.summaryLeaves.load();
        return req->ok() ? canonicalJsonText(renderSearchResponseBody(req->responses[0]->proto)) : std::string();
      };
      size_t walked = 0, summarized = 0;
      auto expected = run(false, walked);
      EXPECT_EQ(expected, run(true, summarized));
      EXPECT_EQ(0u, walked);
      EXPECT_EQ(summarizes, summarized > 0);
    };
    for (std::string_view field : {"n_is", "x_ds", "y_fs"}) {
      bool floating = field != "n_is";
      check("one", one, false, false, "*:*", field, direct, true);
      check("one", one, false, false, "*:*", field, crossed, true);
      check("one", one, false, true, "*:*", field, direct, true);
      check("one", one, false, false, "tag_s:low", field, direct, true);
      check("one", one, true, false, "*:*", field, direct, true);
      check("one", one, true, false, "tag_s:low", field, direct, false);
      check("two", two, false, false, "*:*", field, crossed, false);
      check("two", two, false, true, "*:*", field, direct, false);
      check("two", two, false, false, "tag_s:low", field, direct, false);
      check("two", two, true, false, "*:*", field, crossed, false);
      // std::min over an array keeps the first of 0.0 and -0.0, which bounds
      // cannot tell, so a floating array column is walked.
      check("two", two, false, false, "*:*", field, direct, !(array && floating));
      check("two", two, true, false, "*:*", field, direct, !(array && floating));
      check("zeros", zeros, false, false, "*:*", field, direct, !(array && floating));
      check("nan", withNaN, false, false, "*:*", field, direct, !(array && floating));
      check("all nan", allNaN, false, false, "*:*", field, direct, true);
    }
  }
}

TEST_F(AggregateExprTest, columnSummariesKeepFailureSemantics) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  double nan = std::bit_cast<double>(uint64_t{0xfff8000000000123});
  double inf = std::numeric_limits<double>::infinity();
  double large = std::numeric_limits<double>::max();
  std::vector<Doc> docs;
  for (int i = 0; i < 1200; i++) {
    // The finite prefix overflows sequentially but cancels across four lanes.
    double overflow = i == 0 || i == 2 ? large : i == 3 || i == 4 ? -large : 0;
    // A partial sum of the second leaf would lose the final 1.
    double rounded = i == 0 ? 0x1p60 : i == 512 ? -0x1p60 : i == 513 ? 1 : 0;
    double x = i == 700 ? inf : i == 3 ? 0.0 : i == 4 ? -0.0 : (double)(i % 11) - 5;
    docs.push_back(flatdoc("id", std::to_string(i), "x_d", x, "nan_d", nan,
        "z_f", i % 2 ? 0.0f : -0.0f, "big_i", i % 2 ? INT64_MAX : INT64_MIN + 1,
        "overflow_d", overflow, "rounded_d", rounded));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);
  std::array<std::string, 6> fields{"x_d", "nan_d", "z_f", "big_i", "overflow_d", "rounded_d"};
  auto walked = runColumnMetrics(helper, fields, false);
  auto summarized = runColumnMetrics(helper, fields, true);
  EXPECT_EQ(walked.values, summarized.values);
  EXPECT_EQ(walked.warnings, summarized.warnings);
  EXPECT_EQ(3u * (5 * 2 + 4), summarized.summaryLeaves);
  EXPECT_FALSE(summarized.warnings.empty());
  auto isNull = [&](const char* name) { return std::holds_alternative<std::monostate>(summarized.values.at(name)); };
  auto number = [&](const char* name) { return std::bit_cast<double>(std::get<uint64_t>(summarized.values.at(name))); };
  EXPECT_TRUE(isNull("sum_overflow_d"));
  EXPECT_TRUE(isNull("avg_overflow_d"));
  EXPECT_EQ(1.0, number("sum_rounded_d"));
  EXPECT_TRUE(isNull("sum_x_d"));
  EXPECT_TRUE(isNull("avg_x_d"));
  EXPECT_EQ(inf, number("max_x_d"));
  for (const char* name : {"sum_nan_d", "avg_nan_d", "min_nan_d", "max_nan_d"}) EXPECT_TRUE(isNull(name));
  EXPECT_TRUE(std::signbit(number("min_z_f")));
  EXPECT_FALSE(std::signbit(number("max_z_f")));
}

TEST_F(AggregateExprTest, constantBoundsSumInInt128) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  AggregateAccumulator accumulator(*parseAggregate(memory, *schema, "sum(x_i)"));
  ASSERT_TRUE(accumulator.addColumnRange(0, FieldType::INT, {INT64_MIN, INT64_MIN}, 512, std::nullopt));
  EXPECT_EQ(AggregateFailure::INT64_OUTPUT_OVERFLOW, accumulator.finish().failure);
  ASSERT_TRUE(accumulator.addColumnRange(0, FieldType::INT, {INT64_MAX, INT64_MAX}, 512, std::nullopt));
  auto result = accumulator.finish();
  ASSERT_TRUE(result.valid);
  EXPECT_EQ((__int128)-512, result.intValue);
}

TEST_F(AggregateExprTest, filteredColumnRangesFoldOnlyCoveredLeaves) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  constexpr int32_t tailStart = 2 * NumColumnFormat::BLOCK_SIZE;
  for (int64_t i = 0; i < tailStart + 7; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "rank_i", i, "x_i", i * i,
                           "y_d", (double)i * 0.5, "pick_i", (int64_t)(i == 7 || i >= tailStart)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("1100", UpdateMessage::COMMIT).success);
  auto check = [&](std::string_view query, size_t expectedLeaves) {
    SCOPED_TRACE(query);
    // Each field's metrics share one walk. On y_d only min and max take
    // leaf ranges; a covered leaf is decoded once for sum, avg and count.
    std::string json = R"json({"ops":{"q":{"top_docs":{"limit":0,"query":")json" + std::string(query)
        + R"json(","ops":{"s":"sum(x_i)","a":"avg(x_i)","l":"min(x_i)","h":"max(x_i)",
        "n":"sum(count(x_i))","ys":"sum(y_d)","ya":"avg(y_d)","yl":"min(y_d)","yh":"max(y_d)",
        "yn":"sum(count(y_d))"}}}}})json";
    SearchOverridesGuard guard(disableColumnSummaryAggregatesForTests, disableAggregateSharingForTests);
    AggregateExecutionStats walkStats, stats, unsharedStats;
    disableColumnSummaryAggregatesForTests = true;
    auto walked = runSharedSketchRequest(helper, json, walkStats);
    disableColumnSummaryAggregatesForTests = false;
    auto summarized = runSharedSketchRequest(helper, json, stats);
    disableAggregateSharingForTests = true;
    auto unshared = runSharedSketchRequest(helper, json, unsharedStats);
    EXPECT_EQ(10u, walked.values.size());
    EXPECT_EQ(walked.values, summarized.values);
    EXPECT_EQ(unshared.values, summarized.values);
    EXPECT_EQ(8u, stats.followers.load());
    EXPECT_EQ(6 * expectedLeaves, stats.summaryLeaves.load());
    EXPECT_EQ(6 * expectedLeaves, unsharedStats.summaryLeaves.load());
  };
  // Two covered leaves, a delete in a third, and two partial edges.
  check("rank_i:[400 TO 2200]", 2);
  // Sparse array: one point, then all seven docs of the final leaf two blocks later.
  check("pick_i:1", 1);
  check("rank_i:[8193 TO 8198]", 0);
}

// Under a range filter on their own column, min and max come from the range's
// first and last points: the values, the count and the segments without a match
// are those of the walk over the filter's documents.
TEST_F(AggregateExprTest, extremesOfTheFilteredRangeReadItsPoints) {
  CollectionHelper helper;
  helper.clear();
  helper.getIndexWriter()->setMergeFactor(100);
  SchemaBuilder schema;
  for (std::string_view name : {"at_l", "at_ls", "other_l"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::INT;
    field.index = api::FieldDef::IndexMode::RANGE;
    field.column = true;
    field.multi = name == "at_ls" ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SINGLE;
  }
  schema.set(helper.collection());
  constexpr int PER_SEGMENT = 3000;
  for (int s = 0; s < 3; s++) {
    std::vector<Doc> docs;
    for (int i = 0; i < PER_SEGMENT; i++) {
      int64_t value = s * 100'000 + (int64_t)i * 7919 % PER_SEGMENT * 10;
      auto doc = flatdoc("id", std::to_string(s) + "_" + std::to_string(i), "other_l", -value);
      if (i % 11) {
        doc.emplace_back("at_l", value);
        doc.emplace_back("at_ls", std::vector<int64_t>{value});
      }
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  SearchOverridesGuard guard(disableColumnSummaryAggregatesForTests, SkipStats::enabled);
  SkipStats::enabled = true;
  // arms: segments read from their points; the bounds of the others miss the range.
  auto check = [&](std::string_view range, std::string_view ops, int64_t arms, bool domains) {
    std::string json = std::format(R"json({{"ops":{{"q":{{"top_docs":{{"limit":0,"query":"{}","ops":{}}}}}}}}})json", range, ops);
    SCOPED_TRACE(json);
    AggregateExecutionStats walkStats, stats;
    disableColumnSummaryAggregatesForTests = true;
    SkipStats::reset();
    auto walked = runSharedSketchRequest(helper, json, walkStats);
    EXPECT_EQ(0, SkipStats::rangeExtremePointsArms);
    disableColumnSummaryAggregatesForTests = false;
    SkipStats::reset();
    auto read = runSharedSketchRequest(helper, json, stats);
    EXPECT_EQ(walked.values, read.values);
    EXPECT_EQ(arms, SkipStats::rangeExtremePointsArms);
    EXPECT_EQ(domains, SkipStats::exactDomainDocSetCollections + SkipStats::exactDomainStreamFallbacks > 0);
  };
  for (std::string field : {"at_l", "at_ls"}) {
    // A multi field is reduced per document first.
    auto metric = [&](std::string_view name) {
      return field == "at_l" ? std::format("{}({})", name, field) : std::format("{0}({0}({1}))", name, field);
    };
    std::string both = std::format(R"json({{"l":"{}","h":"{}"}})json", metric("min"), metric("max"));
    std::string one = std::format(R"json({{"span":"{} - {}"}})json", metric("max"), metric("min"));
    for (auto [range, arms] : {std::pair{"[15 TO 100015]", 2}, {"[105 TO 14995]", 1}, {"[* TO *]", 3},
                               {"[200000 TO *]", 1}, {"[50000 TO 60000]", 0}, {"[11 TO 19]", 1}}) {
      check(field + ":" + range, one, arms, false);
      // Reducers do not fuse: each op reads the points for itself.
      check(field + ":" + range, both, field == "at_l" ? arms : 2 * arms, false);
    }
    // Another metric or another column reads the documents.
    check(field + ":[15 TO 100015]", std::format(R"json({{"s":"{} + {}"}})json", metric("sum"), metric("max")), 0, true);
    check(field + ":[15 TO 100015]", R"json({"o":"min(other_l)"})json", 0, true);
  }
  // So does a segment with deletes, or with a document of several values.
  ASSERT_TRUE(helper.deleteById("1_1", UpdateMessage::COMMIT).success);
  check("at_l:[15 TO 100015]", R"json({"span":"max(at_l) - min(at_l)"})json", 1, true);
  ASSERT_TRUE(helper.indexAll(std::array{flatdoc("id", "several", "at_ls", vec_i(20, 300))}, UpdateMessage::COMMIT).success);
  check("at_ls:[15 TO 100015]", R"json({"span":"max(max(at_ls)) - min(min(at_ls))"})json", 1, true);
}

TEST_F(AggregateExprTest, columnBatchWalkMatchesDocWalk) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  SchemaBuilder schema;
  auto& array = schema.field("arr_is");
  array.type = api::FieldDef::FieldClass::INT;
  array.multi = api::FieldDef::MultiMode::ARRAY;
  schema.set(helper.collection());
  double nan = std::numeric_limits<double>::quiet_NaN();
  int64_t id = 0;
  __int128 denseSum = 0;
  for (int32_t size : {5000, 700}) {
    std::vector<Doc> docs;
    for (int32_t i = 0; i < size; i++, id++) {
      int64_t dense = (int64_t)i * 7919 % 10007 - 5000;
      // Repeats, which an array keeps and a set drops.
      std::vector<int64_t> values((size_t)(i % 4), (int64_t)(i % 9) - 4);
      double x = i % 97 == 0 ? nan : i % 11 == 0 ? (i % 2 ? -0.0 : 0.0) : (double)i / 7 - 300;
      Doc doc = flatdoc("id", std::to_string(id), "dense_i", dense, "bucket_i", i % 4,
          "x_d", x, "y_f", (float)x, "when_dt", (int64_t)i * 1000,
          "arr_is", values, "set_is", values);
      if (i % 5 != 0) doc = flatdoc("id", std::to_string(id), "dense_i", dense, "bucket_i", i % 4,
          "x_d", x, "y_f", (float)x, "when_dt", (int64_t)i * 1000,
          "arr_is", values, "set_is", values, "sparse_i", i);
      docs.push_back(std::move(doc));
      if (id == 3) continue;  // deleted below
      denseSum += dense;
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  ASSERT_TRUE(helper.deleteById("3", UpdateMessage::COMMIT).success);

  std::string ops = R"x({"min_when_dt":"min(when_dt)","max_when_dt":"max(when_dt)")x";
  auto add = [&](const char* function, const char* field, const char* arguments = "") {
    ops += std::string(",\"") + function + "_" + field + "\":\"" + function + "(" + field
        + arguments + ")\"";
  };
  for (const char* field : {"dense_i", "sparse_i", "x_d", "y_f"}) {
    for (const char* function : {"sum", "avg", "min", "max"}) add(function, field);
  }
  // Multi-valued columns reach the column walk through cardinality, which
  // flattens them; percentile sees the values in order.
  for (const char* field : {"set_is", "arr_is", "dense_i"}) add("cardinality", field);
  add("percentile", "x_d", ",90");
  ops += "}";
  auto filtered = [&](const char* query) {
    return std::string(R"({"ops":{"q":{"top_docs":{"limit":0,"query":")") + query
        + R"(","ops":)" + ops + "}}}}";
  };
  SearchOverridesGuard guard(disableColumnBatchWalkForTests);
  // All docs, a bitset domain (half of them) and an array domain (a few).
  for (const std::string& json : {R"({"ops":)" + ops + "}", filtered("bucket_i:[0 TO 1]"),
                                  filtered("dense_i:[0 TO 30]")}) {
    SCOPED_TRACE(json);
    AggregateExecutionStats docStats, batchStats;
    disableColumnBatchWalkForTests = true;
    auto docWalk = runSharedSketchRequest(helper, json, docStats);
    disableColumnBatchWalkForTests = false;
    auto batchWalk = runSharedSketchRequest(helper, json, batchStats);
    EXPECT_EQ(22u, batchWalk.values.size());
    EXPECT_EQ(docWalk.values, batchWalk.values);
  }
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"ops":)" + ops + "}", req->rawRequest(), req->mr);
  req->collection("main");
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ((int64_t)denseSum, req->scalar<int64_t>("sum_dense_i"));
  EXPECT_EQ(9, req->scalar<int64_t>("cardinality_arr_is"));
}

// The raw batch kernels reduce a batch at a time and keep the per-value
// failure and missing semantics.
TEST_F(AggregateExprTest, rawBatchKernelsKeepFailureSemantics) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto run = [&](std::string_view expression, std::span<const int64_t> raw,
                 FieldType::Type type) {
    AggregateAccumulator accumulator(*parseAggregate(memory, *schema, expression));
    accumulator.addRawBatch(0, raw, type);
    return accumulator.finish();
  };
  // The partial sums leave int64 but the int128 total is exact.
  constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
  constexpr int64_t MIN = std::numeric_limits<int64_t>::min();
  std::array<int64_t, 4> extremes{MAX, MAX, MIN, MIN};
  EXPECT_EQ((__int128)-2, run("sum(x_i)", extremes, FieldType::INT).intValue);
  EXPECT_DOUBLE_EQ(-0.5, run("avg(x_i)", extremes, FieldType::INT).doubleValue);
  EXPECT_EQ(MIN, (int64_t)run("min(x_i)", extremes, FieldType::INT).intValue);
  EXPECT_EQ(MAX, (int64_t)run("max(x_i)", extremes, FieldType::INT).intValue);

  double inf = std::numeric_limits<double>::infinity();
  double nan = std::numeric_limits<double>::quiet_NaN();
  auto encode = [](std::initializer_list<double> values) {
    std::vector<int64_t> raw;
    for (double v : values) raw.push_back(doubleToSortableInt64(v));
    return raw;
  };
  auto withInf = encode({1.0, nan, inf, 2.0});
  EXPECT_EQ(AggregateFailure::NON_FINITE_SUM, run("sum(x_d)", withInf, FieldType::DOUBLE).failure);
  EXPECT_EQ(AggregateFailure::NON_FINITE_AVERAGE,
            run("avg(x_d)", withInf, FieldType::DOUBLE).failure);
  EXPECT_EQ(1.0, run("min(x_d)", withInf, FieldType::DOUBLE).doubleValue);
  EXPECT_EQ(inf, run("max(x_d)", withInf, FieldType::DOUBLE).doubleValue);
  auto overflow = encode({std::numeric_limits<double>::max(), std::numeric_limits<double>::max(), -inf});
  EXPECT_EQ(AggregateFailure::NON_FINITE_SUM, run("sum(x_d)", overflow, FieldType::DOUBLE).failure);
  for (const char* expression : {"sum(x_d)", "avg(x_d)", "min(x_d)", "max(x_d)"}) {
    BucketScalar result = run(expression, encode({nan, nan}), FieldType::DOUBLE);
    EXPECT_FALSE(result.valid) << expression;
    EXPECT_EQ(AggregateFailure::NONE, result.failure) << expression;
  }
  std::vector<int64_t> floats;
  for (float v : {2.5f, (float)-inf, std::numeric_limits<float>::quiet_NaN()}) {
    floats.push_back(floatToSortableInt32(v));
  }
  EXPECT_EQ(-inf, run("min(x_f)", floats, FieldType::FLOAT).doubleValue);
  EXPECT_EQ(2.5, run("max(x_f)", floats, FieldType::FLOAT).doubleValue);

  // A batch sums left to right, as one value at a time would.
  std::mt19937_64 random(3);
  std::uniform_real_distribution<double> spread(-1e6, 1e6);
  std::vector<double> values;
  for (int i = 0; i < 3000; i++) values.push_back(spread(random) * (i % 7 ? 1 : 1e-9));
  std::vector<int64_t> raw;
  for (double v : values) raw.push_back(doubleToSortableInt64(v));
  auto* sum = parseAggregate(memory, *schema, "sum(x_d)");
  AggregateAccumulator batch(*sum), single(*sum);
  batch.addRawBatch(0, raw, FieldType::DOUBLE);
  for (double v : values) single.add(0, ValueResult::floating(v));
  EXPECT_EQ(std::bit_cast<uint64_t>(single.finish().doubleValue),
            std::bit_cast<uint64_t>(batch.finish().doubleValue));
}

TEST_F(AggregateExprTest, rawBatchReportsFirstFailureAtCountLimit) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto run = [&](const char* expression, ValueResult seed, FieldType::Type type,
                 std::initializer_list<int64_t> batch) {
    AggregateAccumulator acc(*parseAggregate(memory, *schema, expression));
    acc.add(0, seed);
    // count = 2 * count + 1 each round, reaching UINT64_MAX.
    for (int i = 0; i < 63; ++i) {
      AggregateAccumulator::merge(&acc, &acc);
      acc.add(0, seed);
    }
    acc.addRawBatch(0, batch, type);
    return acc.finish().failure;
  };
  for (const char* expression : {"sum(x_i)", "avg(x_i)"}) {
    EXPECT_EQ(AggregateFailure::COUNT_OVERFLOW, run(expression, ValueResult::integer(INT64_MIN),
              FieldType::INT, {INT64_MIN, INT64_MIN})) << expression;
  }
  int64_t inf = doubleToSortableInt64(std::numeric_limits<double>::infinity());
  int64_t nan = doubleToSortableInt64(std::numeric_limits<double>::quiet_NaN());
  for (const char* expression : {"sum(x_d)", "avg(x_d)"}) {
    EXPECT_EQ(AggregateFailure::COUNT_OVERFLOW, run(expression, ValueResult::floating(0),
              FieldType::DOUBLE, {nan, 0, inf})) << expression;
  }
  EXPECT_EQ(AggregateFailure::NON_FINITE_SUM, run("sum(x_d)", ValueResult::floating(0),
            FieldType::DOUBLE, {nan, inf, 0}));
  EXPECT_EQ(AggregateFailure::NONE, run("sum(x_d)", ValueResult::floating(0),
            FieldType::DOUBLE, {nan}));
}

// Double min prefers -0.0 and max +0.0 on every route, whatever the order
// the zeros arrive in.
TEST_F(AggregateExprTest, doubleExtremesOrderSignedZeros) {
  auto schema = Schema::createDefaultSchema();
  ArenaOwner memory;
  auto* minimum = parseAggregate(memory, *schema, "min(x_d)");
  auto* maximum = parseAggregate(memory, *schema, "max(x_d)");
  for (bool negativeFirst : {false, true}) {
    double first = negativeFirst ? -0.0 : 0.0;
    double second = -first;
    std::array<int64_t, 2> raw{doubleToSortableInt64(first), doubleToSortableInt64(second)};
    AggregateAccumulator rawMin(*minimum), rawMax(*maximum), pointMin(*minimum), pointMax(*maximum);
    rawMin.addRawBatch(0, raw, FieldType::DOUBLE);
    rawMax.addRawBatch(0, raw, FieldType::DOUBLE);
    for (double v : {first, second}) {
      pointMin.add(0, ValueResult::floating(v));
      pointMax.add(0, ValueResult::floating(v));
    }
    for (auto* accumulator : {&rawMin, &pointMin}) {
      EXPECT_TRUE(std::signbit(accumulator->finish().doubleValue)) << negativeFirst;
    }
    for (auto* accumulator : {&rawMax, &pointMax}) {
      EXPECT_FALSE(std::signbit(accumulator->finish().doubleValue)) << negativeFirst;
    }
  }

  // Across segments (merge) and in a facet bucket (keyed raw values).
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  helper.indexAll({flatdoc("id", "a", "zp_d", 0.0, "zn_d", -0.0, "cat_s", "c")},
                  UpdateMessage::COMMIT);
  helper.indexAll({flatdoc("id", "b", "zp_d", 0.0, "zn_d", -0.0, "cat_s", "c"),
                   flatdoc("id", "c", "zp_d", -0.0, "zn_d", 0.0, "cat_s", "c")},
                  UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("min", "min(zp_d)");
  root.expr("max", "max(zn_d)");
  auto& facet = root.facet("by_cat", "cat_s").limit(-1);
  facet.expr("min", "min(zp_d)");
  facet.expr("max", "max(zn_d)");
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_TRUE(std::signbit(req->scalar<double>("min")));
  EXPECT_FALSE(std::signbit(req->scalar<double>("max")));
  const auto* result = req->responses[0]->proto.ops.at("by_cat")->facetResult();
  ASSERT_NE(nullptr, result);
  EXPECT_TRUE(std::signbit(std::get<api::ArrVal>(result->ops.at("min")->kind).v.at(0).asDouble()));
  EXPECT_FALSE(std::signbit(std::get<api::ArrVal>(result->ops.at("max")->kind).v.at(0).asDouble()));
}

// A multi-valued numeric column holding one value per document in a segment
// binds its reducers (sum, min, max, avg) to that value. Results match the
// per-document array path and a single-valued field with the same data, at
// the root, per facet bucket (every inline mode and feed), and in value
// programs used for sorting and rescoring; a segment with a document holding
// two values falls back.
TEST_F(AggregateExprTest, singleValueSegmentsBindReducersToTheColumn) {
  CollectionHelper helper;
  helper.clear();
  helper.getIndexWriter()->setMergeFactor(100);
  int next = 0;
  auto addSegment = [&](int docs, bool twoValues) {
    std::vector<Doc> batch;
    for (int i = 0; i < docs; i++, next++) {
      Doc doc = flatdoc("id", std::to_string(next), "cat_s", next % 3 == 0 ? "a" : next % 3 == 1 ? "b" : "c");
      if (next % 7 != 3) {  // some documents lack the fields
        double x = next % 11 == 5 ? -0.0 : (next % 2 ? -1.0 : 1.0) * (0.1 * next + 1e-3 * (next % 13));
        int64_t n = (next % 2 ? -1 : 1) * (int64_t)next * 1000003;
        float f = (float)x;
        doc.push_back({"a_d", x});
        doc.push_back({"n_i", n});
        doc.push_back({"f_f", (double)f});
        bool two = twoValues && i == docs / 2;
        doc.push_back({"a_ds", two ? std::vector<double>{x, x + 0.5} : std::vector<double>{x}});
        doc.push_back({"n_is", two ? vec_i(n, n + 7) : vec_i(n)});
        doc.push_back({"f_fs", two ? std::vector<double>{(double)f, (double)f + 0.5} : std::vector<double>{(double)f}});
      }
      batch.push_back(doc);
    }
    ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
  };
  addSegment(40, false);
  addSegment(25, false);
  addSegment(30, false);
  ASSERT_TRUE(helper.deleteByIds({"2", "45", "80"}, UpdateMessage::COMMIT).success);

  // {multi-valued expression, single-valued expression}
  const std::vector<std::pair<std::string, std::string>> metrics{
      {"sum(sum(a_ds))", "sum(a_d)"},
      {"sum(sum(a_ds)) / sum(count(a_ds))", "sum(a_d) / sum(count(a_d))"},
      {"max(max(a_ds))", "max(a_d)"},
      {"min(min(a_ds))", "min(a_d)"},
      {"avg(sum(a_ds))", "avg(a_d)"},
      {"sum(avg(a_ds))", "sum(a_d + 0.0)"},
      {"max(min(a_ds) * 2 + 1)", "max(a_d * 2 + 1)"},
      {"sum(sum(n_is))", "sum(n_i)"},
      {"max(max(n_is))", "max(n_i)"},
      {"min(min(n_is))", "min(n_i)"},
      {"avg(max(n_is))", "avg(n_i)"},
      {"sum(sum(f_fs))", "sum(f_f)"},
      {"max(max(f_fs))", "max(f_f)"},
      // A counting state reads raw inputs as counts, so these keep the array
      // path and count the documents with a value.
      {"value_count(max(n_is))", "value_count(n_i)"},
      {"value_count(sum(a_ds))", "value_count(a_d)"},
  };
  auto opsJson = [&](bool multi) {
    std::string ops;
    for (size_t i = 0; i < metrics.size(); i++) {
      if (i) ops += ",";
      ops += "\"m" + std::to_string(i) + "\":\"" + (multi ? metrics[i].first : metrics[i].second) + "\"";
    }
    return "{" + ops + "}";
  };
  auto run = [&](bool multi, bool fast, FacetSubOpInlineMode mode, FacetFeedStrategy feed) {
    SearchOverridesGuard guard(forcedFacetSubOpInline, forcedFacetFeedStrategy);
    forcedFacetSubOpInline = mode;
    forcedFacetFeedStrategy = feed;
    BoundValueProgram::disableSingleValueColumnsForTests = !fast;
    auto ops = opsJson(multi);
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(api::build::arenaStr(req->mr, R"({"limit":0,"ops":)" + ops.substr(0, ops.size() - 1)
        + R"(,"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":)" + ops + "}}}}"),
        req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    BoundValueProgram::disableSingleValueColumnsForTests = false;
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->ok() ? canonicalJsonText(renderSearchResponseBody(req->responses[0]->proto)) : std::string();
  };
  using Mode = FacetSubOpInlineMode;
  using Feed = FacetFeedStrategy;
  const std::vector<std::pair<Mode, Feed>> routes{
      {Mode::AUTO, Feed::AUTO}, {Mode::ALL, Feed::AUTO},
      {Mode::SORT_KEY_ONLY, Feed::BUCKET_DOMAINS}, {Mode::SORT_KEY_ONLY, Feed::STRING_COLUMN_REPLAY}};
  auto sortAndRescore = [&](std::string_view sort, std::string_view rescore, bool fast) {
    BoundValueProgram::disableSingleValueColumnsForTests = !fast;
    auto req = localReq(helper.getSearchEngine());
    auto& root = req->collection("main");
    auto& sorted = root.topDocs("sorted").allQuery().limit(-1).fields({"id"});
    qb::sort(sorted, sort, qb::DESC);
    qb::sort(sorted, "id", qb::ASC);
    root.topDocs("rescored").exprQuery(
        "rescore(n_i:*, expr=" + std::string(rescore) + ")").limit(-1).fields({"id"}).getScores();
    req->execute(false);
    BoundValueProgram::disableSingleValueColumnsForTests = false;
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->ok() ? renderSearchResponseBody(req->responses[0]->proto) : std::string();
  };
  auto boundSingle = [&](std::string_view expression) {
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    google::protobuf::Arena arena;
    ValueExprOptions options{helper.collection().getSchema().get(), {}};
    auto* program = ValueExprParser(options, arena).parse(expression);
    MemPool pool;
    std::vector<bool> single;
    for (auto& segment : reader->segments()) {
      auto* bound = program->bind(pool, segment, program->resolveFields(pool, *reader));
      single.push_back(bound->nodes[program->rootNode].singleValueColumn != UINT32_MAX);
    }
    return single;
  };

  EXPECT_EQ((std::vector<bool>{true, true, true}), boundSingle("max(a_ds)"));
  EXPECT_EQ((std::vector<bool>{true, true, true}), boundSingle("sum(n_is)"));
  for (auto [mode, feed] : routes) {
    SCOPED_TRACE((int)mode * 10 + (int)feed);
    auto expected = run(true, false, mode, feed);
    EXPECT_EQ(expected, run(true, true, mode, feed));
    EXPECT_EQ(expected, run(false, true, mode, feed));
  }
  // The single-valued sort keys are expressions too, so both sort the same way.
  for (auto [multi, single] : {std::pair{"max(a_ds)", "max(a_d, a_d)"}, {"sum(n_is)", "(n_i + 0)"}}) {
    SCOPED_TRACE(multi);
    auto expected = sortAndRescore(multi, std::string(multi) + " * 2 + 1", false);
    EXPECT_EQ(expected, sortAndRescore(multi, std::string(multi) + " * 2 + 1", true));
    EXPECT_EQ(expected, sortAndRescore(single, std::string(single) + " * 2 + 1", true));
  }

  // A segment where one document holds two values reads the arrays.
  addSegment(20, true);
  EXPECT_EQ((std::vector<bool>{true, true, true, false}), boundSingle("max(a_ds)"));
  for (auto [mode, feed] : routes) {
    SCOPED_TRACE((int)mode * 10 + (int)feed);
    EXPECT_EQ(run(true, false, mode, feed), run(true, true, mode, feed));
  }
  EXPECT_EQ(sortAndRescore("max(a_ds)", "avg(a_ds) * 2 + 1", false),
            sortAndRescore("max(a_ds)", "avg(a_ds) * 2 + 1", true));
}

// A range facet folds the reducers a stats aggregation sends for a
// multi-valued numeric field (min(min(f)), sum(sum(f)), sum(count(f)), ...)
// into its count pass: keyed batches in the segments where f holds one value
// per document, per document where a document holds several, and the result
// of the bucket-domain feed either way, serial or parallel. A floating sum,
// whose segment merges round by schedule, keeps the bucket-domain feed.
TEST_F(AggregateExprTest, countPassFoldsReducersOverSingleValueSegments) {
  CollectionHelper helper;
  helper.clear();
  helper.getIndexWriter()->setMergeFactor(100);
  int next = 0;
  auto addSegment = [&](int docs, bool twoValues) {
    std::vector<Doc> batch;
    for (int i = 0; i < docs; i++, next++) {
      Doc doc = flatdoc("id", std::to_string(next), "b_i", (int64_t)(next % 6));
      if (next % 7 != 3) {  // some documents lack the fields
        int64_t n = (next % 2 ? -1 : 1) * (int64_t)next * 1000003;
        double x = 0.25 * (next % 17) - 2;  // sums are exact in any order
        bool two = twoValues && i == docs / 2;
        doc.push_back({"n_is", two ? vec_i(n, n + 7) : vec_i(n)});
        doc.push_back({"a_ds", two ? std::vector<double>{x, x + 0.5} : std::vector<double>{x}});
      }
      batch.push_back(doc);
    }
    ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
  };
  addSegment(300, false);
  addSegment(200, false);
  ASSERT_TRUE(helper.deleteByIds({"2", "45", "280"}, UpdateMessage::COMMIT).success);

  auto guard = facetAggregateOverrides();
  auto stats = [](std::string_view f) {
    std::string s(f);
    return "{\"lo\":\"min(min(" + s + "))\",\"hi\":\"max(max(" + s + "))\",\"total\":\"sum(sum(" + s
        + "))\",\"n\":\"sum(count(" + s + "))\",\"mean\":\"sum(sum(" + s + ")) / sum(count(" + s + "))\"}";
  };
  struct Run {
    SketchResults values;
    size_t tables;
    size_t batches;
  };
  auto run = [&](const std::string& json, FacetSubOpInlineMode mode, int parallel) {
    SearchOverridesGuard modeGuard(forcedFacetSubOpInline, inlineFacetEntryStatsForTests);
    forcedFacetSubOpInline = mode;
    InlineFacetEntryStats entryStats;
    inlineFacetEntryStatsForTests = &entryStats;
    AggregateExecutionStats executionStats;
    auto values = runSharedSketchRequest(helper, json, executionStats, parallel).values;
    return Run{std::move(values), entryStats.denseTables.load() + entryStats.sparseTables.load(),
               entryStats.keyedBatches.load()};
  };
  const std::vector<std::string> facets{
      R"("range_facet":{"field":"b_i","start":0,"end":6,"gap":2)",
      R"("range_facet":{"field":"b_i","bounds":"data","gap":1)",
      R"("field_facet":{"field":"b_i","limit":-1)"};
  auto check = [&](bool keyed) {
    for (const auto& facet : facets) {
      for (auto field : {"n_is", "a_ds"}) {
        std::string json = "{\"ops\":{\"f\":{" + facet + ",\"ops\":" + stats(field) + "}}}}";
        SCOPED_TRACE(json);
        Run domains = run(json, FacetSubOpInlineMode::SORT_KEY_ONLY, 1);
        Run fused = run(json, FacetSubOpInlineMode::AUTO, 1);
        EXPECT_FALSE(fused.values.empty());
        EXPECT_EQ(domains.values, fused.values);
        EXPECT_EQ(domains.values, run(json, FacetSubOpInlineMode::AUTO, -1).values);
        EXPECT_EQ(0u, domains.tables);
        EXPECT_GT(fused.tables, 0u);
        EXPECT_EQ(keyed, fused.batches > 0);
      }
      // A mean is a sum and a value count in one op: alone in the facet, it
      // joins the count pass by itself.
      std::string json = "{\"ops\":{\"f\":{" + facet
          + ",\"ops\":{\"mean\":\"sum(sum(n_is)) / sum(count(n_is))\"}}}}}";
      SCOPED_TRACE(json);
      Run domains = run(json, FacetSubOpInlineMode::SORT_KEY_ONLY, 1);
      Run fused = run(json, FacetSubOpInlineMode::AUTO, 1);
      EXPECT_FALSE(fused.values.empty());
      EXPECT_EQ(domains.values, fused.values);
      EXPECT_EQ(domains.values, run(json, FacetSubOpInlineMode::AUTO, -1).values);
      EXPECT_EQ(0u, domains.tables);
      EXPECT_GT(fused.tables, 0u);
      EXPECT_EQ(keyed, fused.batches > 0);
    }
  };
  check(true);
  // One document with two values: that segment folds per document.
  addSegment(100, true);
  check(true);
  // Every segment with such a document: no keyed batch is left.
  helper.clear();
  next = 0;
  addSegment(120, true);
  addSegment(80, true);
  check(false);
}
