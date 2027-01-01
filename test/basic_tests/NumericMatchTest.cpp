// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include "luxir/index/SegmentMerger.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/query/TermQuery.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {
using FC = api::FieldDef::FieldClass;
using IM = api::FieldDef::IndexMode;
using MM = api::FieldDef::MultiMode;

std::vector<std::string> queryIds(CollectionHelper& helper, std::string_view field,
                                 int kind, std::string_view lo, std::string_view hi = {}) {
  auto req = localReq(helper.getSearchEngine());
  auto& top = req->collection("main").topDocs("q").fields({"id"}).limit(100).countLimit();
  if (kind == 0) top.matchQuery(field, lo);
  else if (kind == 1) {
    const std::array<std::string, 2> values = {std::string(lo), std::string(hi)};
    top.rawQuery() = qb::anyOf(top.mr(), field, values);
  } else if (kind == 3) {
    auto& mr = top.mr();
    auto exact = [&](std::string_view value) {
      auto* bound = qb::valStr(mr, value);
      return qb::range(mr, field, bound, nullptr, bound, nullptr);
    };
    top.rawQuery() = qb::boolean(mr, {}, {exact(lo), exact(hi)}, {}, {});
  } else {
    top.rawQuery() = qb::range(top.mr(), field, qb::valStr(top.mr(), lo), nullptr,
                               qb::valStr(top.mr(), hi), nullptr);
  }
  req->execute();
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  std::vector<std::string> ids;
  for (const auto& doc : req->getDocs()) ids.push_back(std::get<std::string>(*find(doc, "id")));
  EXPECT_EQ((int64_t)ids.size(), req->getMatchCount());
  std::sort(ids.begin(), ids.end());
  return ids;
}
} // namespace

class NumericMatchTest : public LuxirTest {};

TEST_F(NumericMatchTest, termOrderAndRoundTrip) {
  std::string previous;
  for (int64_t value : {INT64_MIN, (int64_t)-100, (int64_t)-1, (int64_t)0,
                        (int64_t)1, (int64_t)100, INT64_MAX}) {
    auto bytes = encodeNumericTerm(value);
    std::string term(bytes.data(), bytes.size());
    EXPECT_EQ(value, decodeNumericTerm(term));
    if (!previous.empty()) { EXPECT_LT(previous, term); }
    previous = term;
  }
}

TEST_F(NumericMatchTest, modesAgreeAcrossFlushDeleteAndMerge) {
  for (auto type : {FC::INT, FC::FLOAT, FC::DOUBLE, FC::DATE}) {
    for (auto multi : {MM::SINGLE, MM::SET, MM::ARRAY}) {
      SCOPED_TRACE((int)type);
      SCOPED_TRACE((int)multi);
      CollectionHelper helper;
      helper.clear();
      SchemaBuilder schema;
      for (auto [name, index] : {std::pair{"n", IM::NONE}, {"r", IM::RANGE}, {"m", IM::MATCH}}) {
        auto& f = schema.field(name);
        f.type = type;
        f.index = index;
        f.multi = multi;
        if (type == FC::DATE && multi == MM::ARRAY) f.unit = api::FieldDef::DateUnit::NS;
      }
      schema.set(helper.collection());
      auto writer = helper.getIndexWriter();
      writer->setMergeFactor(1000);
      bool integral = type == FC::INT || type == FC::DATE;
      const char* negative = integral ? "-2" : "-2.5";
      const char* positive = integral ? "1" : "1.5";
      const double values[] = {integral ? -2 : -2.5, -0.0, 0.0, integral ? 1 : 1.5, 7};
      for (int i = 0; i < 24; i++) {
        Doc doc = flatdoc("id", std::to_string(i));
        if (i % 7 != 0) for (auto name : {"n", "r", "m"}) {
          double value = values[i % 5];
          if (multi == MM::SINGLE) {
            if (integral) doc.push_back({name, (int64_t)value});
            else doc.push_back({name, value});
          } else {
            double other = values[(i + 1) % 5];
            if (integral) doc.push_back({name, vec_i((int64_t)value, (int64_t)other, (int64_t)value)});
            else doc.push_back({name, vec(value, other, value)});
          }
        }
        ASSERT_TRUE(helper.index(doc, i == 11 || i == 23 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT).success);
      }
      for (int stage = 0; stage < 3; stage++) {
        SCOPED_TRACE(stage);
        for (auto value : {"-9", negative, "-0", "0", positive, "7", "99"}) {
          auto expected = queryIds(helper, "n", 0, value);
          EXPECT_EQ(expected, queryIds(helper, "r", 0, value));
          EXPECT_EQ(expected, queryIds(helper, "m", 0, value));
        }
        for (auto [lo, hi] : {std::pair{"-9", "99"}, {"-2", "1"}, {"-0", "0"}, {"2", "6"}}) {
          for (int kind : {1, 2}) {
            auto expected = queryIds(helper, "n", kind == 1 ? 3 : 2, lo, hi);
            if (kind == 1) {
              EXPECT_EQ(expected, queryIds(helper, "n", kind, lo, hi));
            }
            EXPECT_EQ(expected, queryIds(helper, "r", kind, lo, hi));
            EXPECT_EQ(expected, queryIds(helper, "m", kind, lo, hi));
          }
        }
        if (stage == 0) { ASSERT_TRUE(helper.deleteById("3", UpdateMessage::COMMIT).success); }
        if (stage == 1) {
          CollectionHelper::UpdateBuilder merge;
          merge.commit(true, 1);
          ASSERT_TRUE(helper.submit(merge).success);
          ASSERT_EQ(1u, helper.durableSegmentCount());
        }
      }
    }
  }
}

TEST_F(NumericMatchTest, rareLeadUsesPostingsAndCandidateFilterUsesColumn) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& f = schema.field("m");
  f.type = FC::INT;
  f.index = IM::MATCH;
  f.multi = MM::SINGLE;
  schema.set(helper.collection());
  std::vector<Doc> docs;
  for (int i = 0; i < 1024; i++) docs.push_back(flatdoc("m", i % 400 == 0 ? 9 : i % 400 == 1 ? 8 : 0));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  MemPool pool;
  Query::Context context(pool, *reader);
  NumericPredicateQuery query("m", 9, 9);
  auto* weight = query.createWeight(context, Query::NEED_SCORES);
  auto* supplier = weight->scorerSupplier(pool, segment);
  ASSERT_NE(nullptr, supplier);
  EXPECT_EQ(3, supplier->cost());
  EXPECT_EQ(3, QueryPrep::supplierCount(supplier));
  EXPECT_TRUE(supplier->membershipWork(segment.maxDoc()).knownMatches);
  for (bool lead : {true, false}) {
    SkipStatsScope stats;
    auto planContext = supplier->makePlanContext(Query::Demand::fromLeadCost(lead ? INT64_MAX : 1));
    if (!lead) planContext.membershipConsumption = Query::MembershipConsumption::CANDIDATES;
    auto* plan = supplier->resolve(pool, planContext);
    EXPECT_EQ(Query::ClauseShape::DIRECT, plan->shape().windowFillClause);
    EXPECT_EQ(lead ? Query::ReportedTwoPhase::NO : Query::ReportedTwoPhase::YES,
              plan->shape().reportedTwoPhase);
    auto* scorer = plan->build(pool);
    EXPECT_EQ(lead ? 1 : 0, SkipStats::numericPredicatePostingsArms);
    EXPECT_EQ(lead ? 0 : 1, SkipStats::numericPredicateSparseVerifyArms);
    if (lead) { EXPECT_NE(nullptr, dynamic_cast<NumericPredicateQuery::PostingsScorer*>(scorer)); }
    EXPECT_EQ(0, scorer->next());
    EXPECT_FLOAT_EQ(1, scorer->score());
    EXPECT_EQ(400, scorer->advance(1));
    if (lead) {
      scorer->reset();
      std::array<uint64_t, 8> words{};
      scorer->fillScoredWindowBits(words, 0, 512);
      EXPECT_EQ(1ULL, words[0]);
      EXPECT_EQ(1ULL << 16, words[6]);
      words.fill(0);
      scorer->fillWindowBits(words, 512, 1024);
      EXPECT_EQ(1ULL << 32, words[4]);
    }
  }
  for (auto [lo, hi] : {std::pair<int64_t, int64_t>{8, 9}, {0, 8}}) {
    NumericPredicateQuery range("m", lo, hi);
    auto* rangeWeight = range.createWeight(context, Query::NEED_SCORES);
    auto* rangeSupplier = rangeWeight->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, rangeSupplier);
    SkipStatsScope stats;
    auto* scorer = buildScorerForTests(pool, *rangeSupplier, INT64_MAX);
    EXPECT_EQ(1, SkipStats::numericPredicatePostingsArms);
    EXPECT_EQ(lo == 8, dynamic_cast<NumericPredicateQuery::PointsArrayScorer*>(scorer) != nullptr);
    EXPECT_EQ(lo == 0, dynamic_cast<NumericPredicateQuery::PointsBitScorer*>(scorer) != nullptr);
    int count = 0;
    for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
      EXPECT_FLOAT_EQ(1, scorer->score());
      count++;
    }
    EXPECT_EQ(lo == 8 ? 6 : 1021, count);
  }

}

// A dense flag's column fills cheaper than its postings; a rare one's, or one
// with documents that have no value, does not.
// Either way the postings are kept for the exact count.
TEST_F(NumericMatchTest, denseFlagFillsFromTheColumn) {
  constexpr int N = 8192;
  CollectionHelper helper;
  SchemaBuilder schema;
  constexpr std::array<const char*, 3> FLAGS = {"half", "rare", "gaps"};
  for (auto name : FLAGS) {
    auto& f = schema.field(name);
    f.type = FC::INT;
    f.index = IM::MATCH;
    f.multi = MM::SINGLE;
  }
  schema.set(helper.collection());
  SplitMix64 rng(7);
  std::vector<Doc> docs;
  std::array<std::vector<int32_t>, 3> expected;
  for (int i = 0; i < N; i++) {
    bool valued = i % 10 != 0;
    std::array<int, 3> flag{(int)rng.rint(2), i % 500 == 3, valued && rng.rint(2) != 0};
    docs.push_back(flatdoc("half", flag[0], "rare", flag[1]));
    if (valued) docs.back().push_back({"gaps", (int64_t)flag[2]});
    for (size_t f = 0; f < 3; f++) if (flag[f]) expected[f].push_back(i);
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments()[0];
  for (size_t f = 0; f < 3; f++) {
    SCOPED_TRACE(f);
    MemPool pool;
    Query::Context context(pool, *reader);
    NumericPredicateQuery query(FLAGS[f], 1, 1);
    auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    EXPECT_EQ((int64_t)expected[f].size(), supplier->cost());
    auto plan = supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, {});
    ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
    SkipStatsScope stats;
    auto* bulk = supplier->buildBulk(pool, plan);
    EXPECT_EQ(f == 0 ? 1 : 0, SkipStats::numericPredicateZoneArms);
    EXPECT_EQ(f == 0 ? 0 : 1, SkipStats::numericPredicatePostingsArms);
    DocSetBuilder matches(segment.maxDoc());
    int64_t count = 0;
    for (int32_t cursor = 0; cursor < N;) {
      cursor = bulk->countNextWindow(count, &matches, nullptr, cursor, N);
    }
    EXPECT_EQ((int64_t)expected[f].size(), count);
    auto docs = matches.build();
    for (int32_t doc : expected[f]) ASSERT_TRUE(docs->get(doc)) << doc;
  }
}

// A flag leading a window conjunction is filled, not pulled a document at a
// time, so it takes the column where its postings cost more than two fills.
TEST_F(NumericMatchTest, leadingFlagIsPricedByItsWindows) {
  constexpr int N = 65536;
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto name : {"tenth", "hundredth"}) {
    auto& f = schema.field(name);
    f.type = FC::INT;
    f.index = IM::MATCH;
    f.multi = MM::SINGLE;
  }
  schema.set(helper.collection());
  SplitMix64 rng(7);
  std::vector<Doc> docs;
  std::array<int64_t, 2> expected{};
  for (int i = 0; i < N; i++) {
    std::array<int, 2> flag{rng.rint(10) == 0, rng.rint(100) == 0};
    bool half = rng.rint(2) != 0;
    docs.push_back(flatdoc("tenth", flag[0], "hundredth", flag[1], "body_w", half ? "half" : "other"));
    for (size_t f = 0; f < 2; f++) expected[f] += flag[f] && half;
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments()[0];
  for (size_t f = 0; f < 2; f++) {
    SCOPED_TRACE(f);
    MemPool pool;
    Query::Context context(pool, *reader);
    NumericPredicateQuery flag(f ? "hundredth" : "tenth", 1, 1);
    TermQuery half("body_w", "half");
    std::array<Query*, 1> required{&half}, filters{&flag};
    BooleanQuery query(required, {}, {}, filters);
    auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    auto plan = supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, {});
    ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
    SkipStatsScope stats;
    auto* bulk = supplier->buildBulk(pool, plan);
    EXPECT_EQ(f == 0 ? 1 : 0, SkipStats::numericPredicateZoneArms);
    EXPECT_EQ(f == 0 ? 0 : 1, SkipStats::numericPredicatePostingsArms);
    int64_t count = 0;
    for (int32_t cursor = 0; cursor < N;) {
      cursor = bulk->countNextWindow(count, nullptr, nullptr, cursor, N);
    }
    EXPECT_EQ(expected[f], count);
  }
}

// Sources written before and after a change of index mode merge into the
// structures the current schema asks for, as if every document had been
// indexed under it.
TEST_F(NumericMatchTest, mergeFollowsCurrentIndexMode) {
  const std::array modes{IM::NONE, IM::MATCH, IM::RANGE};
  for (auto type : {FC::INT, FC::DOUBLE, FC::DATE, FC::DECIMAL}) for (auto multi : {MM::SINGLE, MM::SET, MM::ARRAY})
  for (auto from : modes) for (auto to : modes) for (bool sorted : {false, true}) {
    SCOPED_TRACE(std::format("type={} multi={} from={} to={} sorted={}", (int)type, (int)multi, (int)from, (int)to, sorted));
    CollectionHelper helper;
    helper.clear();
    auto setMode = [&](IM mode) {
      SchemaBuilder schema;
      // "m" changes mode; "n" and "c" keep theirs from the start.
      for (auto [name, index] : {std::pair{"m", mode}, {"n", IM::NONE}, {"c", to}}) {
        auto& f = schema.field(name);
        f.type = type;
        f.index = index;
        f.multi = multi;
        if (type == FC::DECIMAL) f.scale = 2;
      }
      auto& rank = schema.field("rank");
      rank.type = FC::INT;
      if (sorted) schema.indexSort("rank");
      schema.set(helper.collection());
    };
    setMode(from);
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(1000);
    const double values[] = {-3, -0.0, 0.0, 5, 9e14, 7};
    for (int i = 0; i < 24; i++) {
      if (i == 16) setMode(to);
      Doc doc = flatdoc("id", std::to_string(i), "rank", i * 7 % 24);
      double value = i == 9 ? 42 : values[i % 6], other = values[(i + 1) % 6];
      if (i % 7 != 0) for (auto name : {"m", "n", "c"}) {
        if (type == FC::DOUBLE) {
          if (multi == MM::SINGLE) doc.push_back({name, value});
          else doc.push_back({name, vec(value, other, value)});
        } else {
          if (multi == MM::SINGLE) doc.push_back({name, (int64_t)value});
          else doc.push_back({name, vec_i((int64_t)value, (int64_t)other, (int64_t)value)});
        }
      }
      ASSERT_TRUE(helper.index(doc, i % 8 == 7 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT).success);
    }
    // Document 9 is the only one holding 42.
    for (auto id : {"3", "9", "20"}) ASSERT_TRUE(helper.deleteById(id, UpdateMessage::COMMIT).success);
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    ASSERT_TRUE(helper.submit(merge).success);

    auto reader = writer->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
    const auto* changed = reader->field("m").at(0);
    const auto* control = reader->field("c").at(0);
    EXPECT_EQ(to == IM::MATCH, changed->terms() != nullptr);
    EXPECT_EQ(to == IM::RANGE, changed->points() != nullptr);
    EXPECT_EQ(control->flags, changed->flags);
    EXPECT_EQ(control->indexedTotals().numTerms, changed->indexedTotals().numTerms);
    EXPECT_EQ(control->indexedTotals().sumDocFreq, changed->indexedTotals().sumDocFreq);
    for (auto value : {"-3", "0", "5", "7", "42", "900000000000000"}) {
      SkipStatsScope stats;
      auto actual = queryIds(helper, "m", 0, value);
      if (to != IM::MATCH) { EXPECT_EQ(0, SkipStats::numericPredicatePostingsTerms); }
      EXPECT_EQ(queryIds(helper, "n", 0, value), actual) << value;
    }
    for (int kind : {1, 2}) EXPECT_EQ(queryIds(helper, "n", kind, "0", "7"), queryIds(helper, "m", kind, "0", "7"));

    MemPool pool;
    Query::Context context(pool, *reader);
    int64_t seven = type == FC::DOUBLE ? doubleToSortableInt64(7) : type == FC::DECIMAL ? 700 : 7;
    NumericPredicateQuery query("m", seven, seven);
    if (to == IM::MATCH && changed->terms()) {
      query.forcedArm = NumericPredicateQuery::ScorerArm::POSTINGS;
      auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, reader->segments()[0]);
      ASSERT_NE(nullptr, supplier);
      auto* scorer = buildScorerForTests(pool, *supplier, INT64_MAX);
      size_t count = 0;
      while (scorer->next() != PostingsReader::END) count++;
      EXPECT_EQ(queryIds(helper, "n", 0, "7").size(), count);
    }
  }
}

TEST_F(NumericMatchTest, rebuiltIndexesKeepValuesFromRankedSourcesUnderScalarSchema) {
  for (auto mode : {IM::MATCH, IM::RANGE}) {
    SCOPED_TRACE((int)mode);
    CollectionHelper helper;
    helper.clear();
    auto setField = [&](IM index, MM multi) {
      SchemaBuilder schema;
      auto& field = schema.field("m");
      field.type = FC::INT;
      field.index = index;
      field.multi = multi;
      schema.set(helper.collection());
    };
    helper.getIndexWriter()->setMergeFactor(1000);
    setField(IM::NONE, MM::ARRAY);
    ASSERT_TRUE(helper.index(flatdoc("id", "array", "m", vec_i(9, 11)), UpdateMessage::COMMIT).success);
    setField(mode, MM::SINGLE);
    ASSERT_TRUE(helper.index(flatdoc("id", "scalar", "m", 7), UpdateMessage::COMMIT).success);
    CollectionHelper::UpdateBuilder merge;
    ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
    const auto* field = reader->field("m").at(0);
    ASSERT_TRUE(field && field->endValueRanks());
    EXPECT_EQ(mode == IM::MATCH, field->terms() != nullptr);
    EXPECT_EQ(mode == IM::RANGE, field->points() != nullptr);
    EXPECT_EQ(std::vector<std::string>{"array"}, queryIds(helper, "m", mode == IM::MATCH ? 0 : 2, "11", "11"));
  }
}

// Without a definition, a merge keeps postings only if every source has them.
TEST_F(NumericMatchTest, mergeWithoutDefinitionKeepsSourceStructures) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  auto setMode = [&](std::optional<IM> mode) {
    SchemaBuilder schema;
    schema.field("other").type = FC::INT;
    for (auto [name, index] : {std::pair{"mixed", mode}, {"match", mode ? std::optional(IM::MATCH) : std::nullopt}}) {
      if (!index) continue;
      auto& f = schema.field(name);
      f.type = FC::INT;
      f.index = *index;
    }
    schema.replaceAll(helper.collection());
  };
  int id = 0;
  for (auto mode : {IM::NONE, IM::MATCH}) {
    setMode(mode);
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(id++), "mixed", 1, "match", 1), UpdateMessage::COMMIT).success);
  }
  setMode({});
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  auto reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  EXPECT_EQ(nullptr, reader->field("mixed").at(0)->terms());
  EXPECT_NE(nullptr, reader->field("match").at(0)->terms());
}

// Template and nested fields resolve to their definition by full name.
TEST_F(NumericMatchTest, mergeFollowsTemplateAndNestedIndexMode) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  int id = 0;
  for (auto mode : {IM::NONE, IM::MATCH}) {
    SchemaBuilder schema;
    schema.field("items").type = FC::NESTED;
    for (auto* f : {&schema.templ("_tm"), &schema.field("items.price")}) {
      f->type = FC::INT;
      f->index = mode;
    }
    schema.set(helper.collection());
    CollectionHelper::UpdateBuilder update;
    auto json = std::format(R"({{"id":"{}","x_tm":7,"items":[{{"price":7}},{{"price":8}}]}})", id++);
    update.addRaw([&](api::Map& doc, std::pmr::memory_resource& mr) { EXPECT_TRUE(api::read_json(doc, json, mr)); });
    update.commit();
    ASSERT_TRUE(helper.submit(update).success);
  }
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  auto reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  EXPECT_EQ(1, reader->field("x_tm").at(0)->indexedTotals().numTerms);
  const auto* price = reader->segments()[0].segmentCore().spaceReader("items")->fieldInfo("items.price");
  ASSERT_NE(nullptr, price);
  EXPECT_EQ(2, price->indexedTotals().numTerms);
  EXPECT_EQ(4, price->indexedTotals().sumDocFreq);
}

namespace {
constexpr int BUDGET_VALUES = 50000;  // per segment

void setFieldMode(CollectionHelper& helper, IM mode) {
  SchemaBuilder schema;
  auto& f = schema.field("m");
  f.type = FC::INT;
  f.index = mode;
  schema.set(helper.collection());
}

void addBudgetSegment(CollectionHelper& helper) {
  std::vector<Doc> docs;
  for (int i = 0; i < BUDGET_VALUES; i++) docs.push_back(flatdoc("m", i));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
}

// The working set of merging field "m" of every segment under the current schema.
int64_t mergeCost(CollectionHelper& helper) {
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  std::vector<SegmentMerger::FieldCostSource> sources;
  SegmentMerger::FieldCostContext context;
  for (size_t i = 0; i < reader->segments().size(); i++) {
    int32_t rows = reader->segments()[i].maxDoc();
    sources.push_back({reader->field("m").at(i), rows, rows});
    context.mergedMaxDoc += rows;
  }
  context.rootMaxDoc = context.mergedMaxDoc;
  context.currentType = schema->getFieldTypePtr("m");
  return SegmentMerger::estimateFieldCost(sources, context);
}

int64_t countMatches(CollectionHelper& helper, std::string_view value) {
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").limit(1).countLimit().matchQuery("m", value);
  req->execute();
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return req->getMatchCount();
}
}  // namespace

// An index that does not fit the limit is left out rather than the merge, and
// a later merge can build it. The limit is the working set of a merge within
// caps, or the RAM budget of any merge.
TEST_F(NumericMatchTest, unaffordableIndexIsLeftOut) {
  for (auto mode : {IM::MATCH, IM::RANGE}) for (bool caps : {true, false}) {
    SCOPED_TRACE(std::format("mode={} caps={}", (int)mode, caps));
    CollectionHelper helper;
    helper.clear();
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(1000);
    setFieldMode(helper, IM::NONE);
    for (int i = 0; i < 2; i++) addBudgetSegment(helper);
    setFieldMode(helper, mode);
    auto& budget = helper.getNode().getIndexRamBudget();
    auto total = budget.totalBytes();
    auto restore = scope_guard([&] { budget.setTotalBytes(total); });
    if (caps) writer->maxMergeWorkingSetBytes = mergeCost(helper) - 1;
    else budget.setTotalBytes(mergeCost(helper) - 1);
    auto merge = [&](bool built) {
      CollectionHelper::UpdateBuilder update;
      update.commit(true, 1, caps);
      auto result = helper.submit(update);
      ASSERT_TRUE(result.success) << result.error_message;
      auto reader = writer->snapshots.readers.getReader();
      ASSERT_EQ(1u, reader->segments().size());
      EXPECT_EQ(built && mode == IM::MATCH, reader->field("m").at(0)->terms() != nullptr);
      EXPECT_EQ(built && mode == IM::RANGE, reader->field("m").at(0)->points() != nullptr);
    };
    merge(false);
    EXPECT_EQ(2, countMatches(helper, "77"));
    writer->maxMergeWorkingSetBytes = 0;
    budget.setTotalBytes(total);
    addBudgetSegment(helper);
    merge(true);
    EXPECT_EQ(3, countMatches(helper, "77"));
  }
}

// A merge parked on what it needs runs once a definition lowers that.
TEST_F(NumericMatchTest, schemaChangeReleasesParkedMerge) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  for (auto mode : {IM::NONE, IM::RANGE}) {
    setFieldMode(helper, mode);
    addBudgetSegment(helper);
  }
  auto& budget = helper.getNode().getIndexRamBudget();
  auto total = budget.totalBytes();
  auto restore = scope_guard([&] { budget.setTotalBytes(total); });
  // Selection admits the field alone; the merge also needs output buffers.
  budget.setTotalBytes(mergeCost(helper));
  writer->setMergeFactor(2);
  auto wait = [](auto&& done) {
    for (int i = 0; i < 1000 && !done(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return done();
  };
  ASSERT_TRUE(wait([&] { return writer->testMergeHold().stalls == 1; }));
  EXPECT_EQ(2u, writer->snapshots.readers.getReader()->segments().size());
  setFieldMode(helper, IM::NONE);
  ASSERT_TRUE(wait([&] { return helper.durableSegmentCount() == 1; }));
  EXPECT_EQ(nullptr, writer->snapshots.readers.getReader()->field("m").at(0)->points());
  EXPECT_EQ(2, countMatches(helper, "77"));
}

TEST_F(NumericMatchTest, mergeCostCountsPostingsBuiltFromColumn) {
  constexpr int N = 4096;
  CollectionHelper helper;
  auto setMode = [&](IM mode) {
    SchemaBuilder schema;
    auto& f = schema.field("m");
    f.type = FC::INT;
    f.index = mode;
    return schema.set(helper.collection());
  };
  setMode(IM::NONE);
  std::vector<Doc> docs;
  for (int i = 0; i < N; i++) docs.push_back(flatdoc("m", i));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto schema = setMode(IM::MATCH);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  std::vector<SegmentMerger::FieldCostSource> sources{{reader->field("m").at(0), N, N}};
  SegmentMerger::FieldCostContext context;
  context.mergedMaxDoc = context.rootMaxDoc = N;
  int64_t column = SegmentMerger::estimateFieldCost(sources, context);
  context.currentType = schema->getFieldTypePtr("m");
  EXPECT_GE(SegmentMerger::estimateFieldCost(sources, context), column + N * MergeCostModel::SYNTHESIZED_POINT_BYTES);
}

TEST_F(NumericMatchTest, dictionaryResolutionIsBoundedByColumnScan) {
  constexpr int N = 4096;
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto [name, mode] : {std::pair{"n", IM::NONE}, {"m", IM::MATCH}}) {
    auto& f = schema.field(name);
    f.type = FC::INT;
    f.index = mode;
    f.multi = MM::SINGLE;
  }
  schema.set(helper.collection());
  std::vector<Doc> docs;
  for (int i = 0; i < N; i++) docs.push_back(flatdoc("n", i, "m", i));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments()[0];
  auto collect = [](Query::Scorer* scorer) {
    std::vector<int32_t> result;
    for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
      result.push_back(doc);
    }
    return result;
  };
  for (auto [lo, hi] : {std::pair<int64_t, int64_t>{0, N - 2}, {-1, N}, {100, 100}}) {
    SCOPED_TRACE(lo);
    SCOPED_TRACE(hi);
    auto poolGuard = MemPool::threadLocalPoolGuard();
    auto& pool = poolGuard.pool();
    Query::Context context(pool, *reader);
    NumericPredicateQuery match("m", lo, hi), none("n", lo, hi);
    SkipStatsScope stats;
    auto* supplier = match.createWeight(context, 0)->scorerSupplier(pool, segment);
    auto* twin = none.createWeight(context, 0)->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    ASSERT_NE(nullptr, twin);
    bool narrow = lo == hi;
    if (lo < 0) {
      EXPECT_EQ(0, SkipStats::numericPredicatePostingsTerms);
    } else if (narrow) {
      EXPECT_EQ(1, SkipStats::numericPredicatePostingsTerms);
    } else {
      // The metadata term bound rejects this range before opening terms.
      EXPECT_EQ(0, SkipStats::numericPredicatePostingsTerms);
    }
    auto actual = collect(buildScorerForTests(pool, *supplier, INT64_MAX));
    EXPECT_EQ(narrow ? 1 : 0, SkipStats::numericPredicatePostingsArms);
    EXPECT_EQ(collect(buildScorerForTests(pool, *twin, INT64_MAX)), actual);
    EXPECT_EQ((int64_t)actual.size(), QueryPrep::supplierCount(supplier));
    if (!narrow) { EXPECT_EQ(twin->cost(), supplier->cost()); }
  }
}
