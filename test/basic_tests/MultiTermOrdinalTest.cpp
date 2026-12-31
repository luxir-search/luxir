// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Multi-term filters that verify candidates in a string field's ordinal
// column instead of building the union of their postings.

#include <gtest/gtest.h>

#include <array>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "luxir/query/BooleanWeight.h"
#include "luxir/query/MultiTermQuery.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/QueryBuilder.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/query/TermRangeQuery.h"
#include "luxir/search/FilterCache.h"
#include "luxir/server/LuxirNode.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/MembershipAsks.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Consumption = Query::MembershipConsumption;
using ScorerMode = MultiTermQuery::Weight::ScorerMode;

constexpr int32_t DOCS = 20000;
constexpr int32_t TERMS = 200;

// On RAM storage, whose files are direct images, as the ordinal arm requires.
class MultiTermOrdinalTest : public LuxirTest {
protected:
  std::unique_ptr<LuxirNode> node;
  std::unique_ptr<CollectionHelper> helper;
  std::shared_ptr<IndexReader> reader;
  std::vector<std::string> names;

  static int32_t shuffled(int32_t doc) { return (int32_t)((int64_t)doc * 7919 % DOCS) * TERMS / DOCS; }
  static int32_t sorted(int32_t doc) { return doc * TERMS / DOCS; }
  static bool missing(int32_t doc) { return doc % 4 == 1; }
  static bool inLead(int32_t doc) { return doc % 200 == 7; }

  void SetUp() override {
    LuxirTest::SetUp();
    LuxirConfig config;
    config.store.backend = "ram";
    node = std::make_unique<LuxirNode>(config);
    helper = std::make_unique<CollectionHelper>(*node);
    SchemaBuilder schema;
    auto& plain = schema.field("plain");
    plain.type = api::FieldDef::FieldClass::STRING;
    plain.index = api::FieldDef::IndexMode::MATCH;
    plain.column = false;
    schema.set(helper->collection());
    for (int32_t t = 0; t < TERMS; t++) names.push_back("v" + std::to_string(1000 + t));

    auto writer = helper->getIndexWriter();
    writer->setMergeFactor(1000);
    writer->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
    auto& inverter = writer->obtainInverter();
    auto& id = inverter.getIndexHandler("id");
    auto& full = inverter.getIndexHandler("full_s");
    auto& sparse = inverter.getIndexHandler("sparse_s");
    auto& runs = inverter.getIndexHandler("runs_s");
    auto& plainValues = inverter.getIndexHandler("plain");
    auto& multi = inverter.getIndexHandler("multi_ss");
    auto& body = inverter.getIndexHandler("body_w");
    for (int32_t doc = 0; doc < DOCS; doc++) {
      std::string_view value = names[(size_t)shuffled(doc)];
      std::array<std::string_view, 2> pair{value, names[(size_t)sorted(doc)]};
      inverter.startDoc();
      std::string name = std::to_string(doc);
      id.index(inverter, std::string_view(name));
      full.index(inverter, value);
      if (!missing(doc)) sparse.index(inverter, value);
      runs.index(inverter, pair[1]);
      plainValues.index(inverter, value);
      multi.index(inverter, std::span<const std::string_view>(pair));
      std::string text = std::string(value) + (inLead(doc) ? " lead" : "");
      body.index(inverter, std::string_view(text));
      inverter.finishDoc();
    }
    writer->releaseInverter(inverter, true);
    helper->commit();
    reader = std::make_shared<IndexReader>(writer->dir);
    ASSERT_EQ(1u, reader->segments().size());
  }

  void TearDown() override {
    reader.reset();
    helper.reset();
    node.reset();
    LuxirTest::TearDown();
  }

  static Query::PlanContext planContext(Query::ScorerSupplier& supplier, Consumption consumption,
                                        int64_t candidates, ScorerMode mode = ScorerMode::AUTO) {
    auto context = supplier.makePlanContext(Query::Demand::fromCandidatesAndSpan(
        candidates, DOCS, Query::ExecutionUse::COUNT_WINDOWS));
    context.membershipConsumption = consumption;
    context.multiTermScorerMode = mode;
    return context;
  }

  // Whether the plan for `context` verifies ordinals. Its description, shape
  // and scorer must agree.
  static bool verifies(MemPool& pool, Query::ScorerSupplier& supplier, const Query::PlanContext& context) {
    supplier.fillExpansionMemo(context);
    auto described = supplier.describeScorer(context);
    auto* plan = supplier.resolve(pool, context);
    EXPECT_EQ(described.membershipConsumption, plan->shape().membershipConsumption);
    EXPECT_EQ(Query::ClauseShape::DIRECT, plan->shape().windowFillClause);
    EXPECT_TRUE(plan->supportsReset());
    SkipStatsScope stats;
    bool ordinal = dynamic_cast<MultiTermQuery::OrdinalScorer*>(plan->build(pool)) != nullptr;
    EXPECT_EQ(ordinal ? 1 : 0, SkipStats::multitermOrdinalVerifies);
    if (ordinal) { EXPECT_EQ(0, SkipStats::multitermUnionBuilds); }
    if (context.membershipConsumption == Consumption::EITHER) {
      EXPECT_EQ(ordinal ? Consumption::CANDIDATES : Consumption::WINDOWS, described.membershipConsumption);
    }
    return ordinal;
  }
};

std::vector<int32_t> pullAll(Query::Scorer& scorer) {
  std::vector<int32_t> docs;
  for (int32_t doc = scorer.next(); doc != PostingsReader::END; doc = scorer.next()) docs.push_back(doc);
  return docs;
}

TEST_F(MultiTermOrdinalTest, matchesTheUnion) {
  std::vector<std::string_view> scattered{"absent", names[0], names[63], names[64], names[130], names[199], "w"};
  struct Field { std::string_view name; int32_t (*term)(int32_t); bool gaps; };
  for (auto [field, term, gaps] : {Field{"full_s", shuffled, false}, Field{"sparse_s", shuffled, true},
                                   Field{"runs_s", sorted, false}}) {
    TermInSetQuery set(field, scattered);
    TermRangeQuery range(field, names[0], true, names[70], true);
    PrefixQuery prefix(field, "v11");  // terms 100 to 199
    MemPool queries;
    auto schema = helper->collection().getSchema();
    auto* wildcard = QueryBuilder(queries, *schema, CoerceContext{}).createWildcardQuery(field, "v1*5");
    struct Case { Query* query; bool (*accepts)(int32_t); };
    for (auto [query, accepts] : {
        Case{&set, [](int32_t t) { return t == 0 || t == 63 || t == 64 || t == 130 || t == 199; }},
        Case{&range, [](int32_t t) { return t <= 70; }},
        Case{&prefix, [](int32_t t) { return t >= 100; }},
        Case{wildcard, [](int32_t t) { return t % 10 == 5; }}}) {
      SCOPED_TRACE(::testing::Message() << field << " query=" << (int)query->getKind());
      std::vector<int32_t> expected;
      for (int32_t doc = 0; doc < DOCS; doc++) {
        if (accepts(term(doc)) && !(gaps && missing(doc))) expected.push_back(doc);
      }
      MemPool pool;
      std::deque<Query::Context> contexts;
      auto build = [&](ScorerMode mode) {
        // A union that one plan of a request builds serves its later ones.
        auto& context = contexts.emplace_back(pool, *reader);
        auto* supplier = query->createWeight(context, 0)->scorerSupplier(pool, reader->segments()[0]);
        return supplier->resolve(pool, planContext(*supplier, Consumption::CANDIDATES, 100, mode))->build(pool);
      };
      EXPECT_EQ(expected, pullAll(*build(ScorerMode::FORCE_EAGER)));
      auto* scorer = build(ScorerMode::FORCE_ORDINAL);
      ASSERT_NE(nullptr, dynamic_cast<MultiTermQuery::OrdinalScorer*>(scorer));
      EXPECT_EQ(expected, pullAll(*scorer));
      for (uint32_t seed = 0; seed < 8; seed++) {
        scorer->reset();
        checkMembershipAsks(*scorer, expected, DOCS, seed);
      }
      scorer->reset();
      EXPECT_EQ(expected, pullAll(*scorer));
    }
  }
}

TEST_F(MultiTermOrdinalTest, verifiesFewCandidatesOnly) {
  MemPool pool;
  Query::Context context(pool, *reader);
  auto& segment = reader->segments()[0];
  TermRangeQuery range("full_s", names[0], true, names[99], true);
  auto* supplier = range.createWeight(context, 0)->scorerSupplier(pool, segment);
  for (auto consumption : {Consumption::EITHER, Consumption::CANDIDATES}) {
    EXPECT_TRUE(verifies(pool, *supplier, planContext(*supplier, consumption, 100)));
    auto survivors = planContext(*supplier, consumption, DOCS);
    survivors.demand.expectedCandidates = 100;
    EXPECT_TRUE(verifies(pool, *supplier, survivors));
    // A plan that comes before does not know about the few candidates.
    Query::Context other(pool, *reader);
    auto* filled = range.createWeight(other, 0)->scorerSupplier(pool, segment);
    filled->fillExpansionMemo(planContext(*filled, Consumption::WINDOWS, DOCS));
    EXPECT_TRUE(verifies(pool, *filled, planContext(*filled, consumption, 100)));
    // With many the union is built, and is there then for a few as well.
    EXPECT_FALSE(verifies(pool, *filled, planContext(*filled, consumption, DOCS)));
    EXPECT_FALSE(verifies(pool, *filled, planContext(*filled, consumption, 100)));
    // A spilled expansion already has its bitset.
    auto spilled = planContext(*supplier, consumption, 100);
    spilled.multiTermMaxLazyStateBytes = 0;
    EXPECT_FALSE(verifies(pool, *supplier, spilled));
  }
  EXPECT_FALSE(verifies(pool, *supplier, planContext(*supplier, Consumption::WINDOWS, 100, ScorerMode::FORCE_ORDINAL)));

  // No column, a value list per doc, and text.
  for (std::string_view field : {"plain", "multi_ss", "body_w"}) {
    SCOPED_TRACE(field);
    PrefixQuery prefix(field, "v10");
    auto* other = prefix.createWeight(context, 0)->scorerSupplier(pool, segment);
    EXPECT_FALSE(verifies(pool, *other, planContext(*other, Consumption::EITHER, 100, ScorerMode::FORCE_ORDINAL)));
  }
}

TEST_F(MultiTermOrdinalTest, countsUnderASparseLead) {
  int64_t expected = 0;
  for (int32_t doc = 0; doc < DOCS; doc++) expected += inLead(doc) && shuffled(doc) < 100;
  ASSERT_GT(expected, 0);
  MemPool pool;
  Query::Context context(pool, *reader);
  TermQuery lead("body_w", "lead");
  PrefixQuery prefix("full_s", "v10");  // terms 0 to 99
  std::array<Query*, 1> required{&lead}, filters{&prefix};
  BooleanQuery query(required, {}, {}, filters);
  auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, reader->segments()[0]);
  SkipStatsScope stats;
  auto plan = supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, {});
  ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
  auto* bulk = supplier->buildBulk(pool, plan);
  int64_t count = 0;
  for (int32_t doc = 0; doc < DOCS;) doc = bulk->countNextWindow(count, nullptr, nullptr, doc, DOCS);
  EXPECT_EQ(expected, count);
  EXPECT_EQ(1, SkipStats::multitermOrdinalVerifies);
  EXPECT_EQ(0, SkipStats::multitermUnionBuilds);
}

TEST_F(MultiTermOrdinalTest, countsWithDeletes) {
  std::vector<std::string> deleted;
  int64_t expected = 0;
  for (int32_t doc = 0; doc < DOCS; doc++) {
    if (doc % 3 == 0) deleted.push_back(std::to_string(doc));
    else expected += inLead(doc) && shuffled(doc) < 100;
  }
  ASSERT_GT(expected, 0);
  ASSERT_TRUE(helper->deleteByIds(deleted, UpdateMessage::COMMIT).success);
  {
    auto view = helper->getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, view->segments().size());
    ASSERT_TRUE(view->segments()[0].mayHaveDeletes());
  }
  SearchOverridesGuard guard(MultiTermQuery::Weight::scorerModeForTests);
  for (auto mode : {ScorerMode::FORCE_EAGER, ScorerMode::FORCE_ORDINAL, ScorerMode::AUTO}) {
    SCOPED_TRACE((int)mode);
    MultiTermQuery::Weight::scorerModeForTests = mode;
    SkipStatsScope stats;
    auto req = localReq(helper->getSearchEngine());
    api::Query filter;
    auto& prefix = filter.kind.emplace<api::PrefixQuery>();
    prefix.field = "full_s";
    prefix.prefix = "v10";  // terms 0 to 99
    req->collection("main").topDocs("q").matchQuery("body_w", "lead").filter(filter).countLimit().limit(0);
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(expected, req->getMatchCount());
    EXPECT_EQ(mode == ScorerMode::FORCE_EAGER ? 0 : 1, SkipStats::multitermOrdinalVerifies);
  }
}

}  // namespace
