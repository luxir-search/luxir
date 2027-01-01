// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/TestUtils.h"
#include "test/SchemaBuilder.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/query/AutomatonQuery.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/DisMaxQuery.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/FuzzyQuery.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/MinScoreQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/ParseContext.h"
#include "luxir/query/PhrasePrefixQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/QueryPruning.h"
#include "luxir/query/RescoreQuery.h"
#include "luxir/query/ProtobufQueryParser.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/search/ProtobufSearchParser.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/util/automaton/WildcardCompiler.h"
#include "luxir/value/ValueExprParser.h"

namespace luxir::test {
namespace {

#ifndef NDEBUG

class ReadDeclarationTest : public LuxirTest {
protected:
  CollectionHelper docs;
  bool previous = Query::verifyReadDeclarationsForTests;

  void SetUp() override {
    LuxirTest::SetUp();
    Query::verifyReadDeclarationsForTests = true;
    ASSERT_TRUE(docs.index(flatdoc("id", "one", "body_w", "alpha beta gamma"),
                           UpdateMessage::COMMIT).success);
  }

  void TearDown() override {
    ReadVerification::suppressForTests(std::nullopt);
    Query::verifyReadDeclarationsForTests = previous;
    LuxirTest::TearDown();
  }

  std::shared_ptr<IndexReader> reader() { return docs.getIndexWriter()->snapshots.readers.getReader(); }

  static uint8_t products(const ReadVerification& reads, const Query& query,
                          const Query::PlanningContext& planning, int32_t flags,
                          std::string_view term) {
    const auto& demands = reads.demands(query, planning, flags);
    auto found = demands.find({&planning, "body_w", term});
    return found == demands.end() ? 0 : found->second.products;
  }
};

TEST_F(ReadDeclarationTest, BooleanModesAndExclusion) {
  auto view = reader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  TermQuery alpha("body_w", "alpha");
  TermQuery beta("body_w", "beta");
  TermQuery gamma("body_w", "gamma");
  Query* required[] = {&alpha};
  Query* optional[] = {&beta};
  Query* excluded[] = {&gamma};
  BooleanQuery query(required, optional, excluded, {});
  query.validateLogical(planning);
  ReadVerification reads(false);
  reads.root(query, planning, 0);
  reads.root(query, planning, Query::NEED_SCORES);
  EXPECT_EQ(0, products(reads, query, planning, 0, "beta"));
  EXPECT_EQ(TERM_STATS | TERM_DOCS, products(reads, query, planning, 0, "gamma"));
  EXPECT_EQ(TERM_STATS | TERM_DOCS | FIELD_NORMS,
            products(reads, query, planning, Query::NEED_SCORES, "beta"));
  context.createRootWeight(query, 0);
  context.createRootWeight(query, Query::NEED_SCORES);
  EXPECT_GT(reads.countsFor(QueryKind::TERM).lookupsChecked, 0u);
}

TEST_F(ReadDeclarationTest, PhraseFilterAndScoreWrappers) {
  auto view = reader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  TermQuery alpha("body_w", "alpha", Similarity::TermStats{});
  std::string_view words[] = {"beta", "gamma"};
  int32_t positions[] = {0, 1};
  PhraseQuery phrase("body_w", words, positions);
  Query* filter[] = {&phrase};
  Query* required[] = {&alpha};
  BooleanQuery query(required, {}, {}, filter);
  ConstantScoreQuery constant(&alpha);
  MinScoreQuery minimum(&alpha, 0.1f);
  ValueExprOptions options;
  options.schema = view->schema().get();
  RescoreQuery scored(&alpha, ValueExprParser(options, context.arena()).parse("add(score,1)"));
  RescoreQuery unscored(&alpha, ValueExprParser(options, context.arena()).parse("1"));
  ReadVerification reads(false);
  for (const auto& [root, flags, wantedNorms] : std::initializer_list<std::tuple<Query*, int32_t, bool>>{
           {&query, Query::NEED_SCORES, true},
           {&alpha, 0, false},
           {&constant, Query::NEED_SCORES, false},
           {&minimum, Query::EXCLUSION_WINDOW_FILL, true},
           {&scored, Query::NEED_SCORES, true},
           {&scored, 0, false},
           {&unscored, Query::NEED_SCORES, false}}) {
    root->validateLogical(planning);
    reads.root(*root, planning, flags);
    EXPECT_EQ(TERM_STATS | TERM_DOCS | (wantedNorms ? FIELD_NORMS : 0),
              products(reads, *root, planning, flags, "alpha"));
    context.createRootWeight(*root, flags);
  }
  EXPECT_EQ(TERM_STATS | TERM_DOCS | TERM_POSITIONS,
            products(reads, query, planning, Query::NEED_SCORES, "beta"));
}

TEST_F(ReadDeclarationTest, ScoredMandatoryCacheAndDisMax) {
  auto view = reader();
  ASSERT_TRUE(view->filterCache() && view->filterCache()->enabled());
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  TermQuery alpha("body_w", "alpha");
  TermQuery beta("body_w", "beta");
  ConstantScoreQuery constant(&alpha, 2);
  Query* required[] = {&constant, &beta};
  BooleanQuery conjunction(required, {}, {}, {});
  ReadVerification reads(false);
  conjunction.validateLogical(planning);
  reads.root(conjunction, planning, Query::NEED_SCORES);
  context.createRootWeight(conjunction, Query::NEED_SCORES);
  // Alpha's main and cache weights each look up its field and term. Beta
  // has only its scored weight.
  EXPECT_EQ(6u, reads.countsFor(QueryKind::TERM).lookupsChecked);
  Query* disjuncts[] = {&alpha, &beta};
  auto* dismax = DisMaxQuery::make(pool, disjuncts, 0.5f);
  dismax->validateLogical(planning);
  for (int32_t flags : {0, Query::NEED_SCORES}) {
    reads.root(*dismax, planning, flags);
    EXPECT_EQ(TERM_STATS | TERM_DOCS | (flags ? FIELD_NORMS : 0),
              products(reads, *dismax, planning, flags, "alpha"));
    context.createRootWeight(*dismax, flags);
  }
}

TEST_F(ReadDeclarationTest, TermSetDeclaresItsTermsUntilTheCap) {
  auto view = reader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  std::string_view few[] = {"alpha", "gamma", "zeta"};
  std::vector<std::string> names;
  for (size_t i = 0; i <= TermInSetQuery::MAX_DECLARED_TERMS; ++i) names.push_back(std::format("beta{:05d}", i));
  std::vector<std::string_view> many(names.begin(), names.end());
  TermInSetQuery small("body_w", few), large("body_w", many);
  ReadVerification reads(false);
  for (auto* query : {&small, &large}) {
    query->validateLogical(planning);
    reads.root(*query, planning, Query::NEED_SCORES);
    const auto& demands = reads.demands(*query, planning, Query::NEED_SCORES);
    EXPECT_TRUE(demands.contains({&planning, "body_w", std::nullopt}));
    EXPECT_EQ(query == &small ? TERM_STATS | TERM_DOCS : 0, products(reads, *query, planning, Query::NEED_SCORES, "zeta"));
    context.createRootWeight(*query, Query::NEED_SCORES);
  }
}

TEST_F(ReadDeclarationTest, CombinedFieldWantsLengthsEvenWithoutAnOwnTerm) {
  auto view = reader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  std::string_view fields[] = {"body_w", "other_w"};
  float weights[] = {1, 1};
  CombinedFieldQuery::Term terms[] = {{0, "alpha"}};
  CombinedFieldQuery query(fields, weights, terms);
  query.validateLogical(planning);
  ReadVerification reads(false);
  for (int32_t flags : {0, Query::NEED_SCORES}) {
    reads.root(query, planning, flags);
    const auto& demands = reads.demands(query, planning, flags);
    EXPECT_EQ(TERM_STATS | TERM_DOCS, products(reads, query, planning, flags, "alpha"));
    auto secondField = demands.find({&planning, "other_w", std::nullopt});
    if (flags) {
      ASSERT_NE(demands.end(), secondField);
      EXPECT_EQ(FIELD_NORMS, secondField->second.products);
      // This fixture has no norms in the second field.
      EXPECT_EQ(1, secondField->second.unusedProducts(0));
    } else {
      EXPECT_EQ(demands.end(), secondField);
    }
    context.createRootWeight(query, flags);
  }
}

TEST_F(ReadDeclarationTest, DeclaredEntryResolvesOnlyOnLookup) {
  auto view = reader();
  MemPool pool;
  TermFactsCache cache(pool, *view);
  auto& field = cache.declareField("body_w");
  cache.declareTerm("body_w", "alpha", TERM_STATS);
  cache.declareTerm("body_w", "alpha", TERM_DOCS);
  cache.declareTerm("body_w", "alphx", TERM_STATS);
  EXPECT_TRUE(field.unresolved());
  EXPECT_TRUE(field.termsEnums.empty());
  EXPECT_TRUE(field.termInfos.at("alpha").unresolved);
  ASSERT_EQ(&field, cache.getCachedFieldInfo("body_w"));
  auto* term = cache.getCachedTerminfo(field, "alpha", TERM_STATS | TERM_DOCS | TERM_POSITIONS);
  ASSERT_NE(nullptr, term);
  EXPECT_FALSE(term->unresolved);
  EXPECT_EQ(TERM_STATS | TERM_DOCS, term->cold->requested->products);
  EXPECT_EQ(TERM_STATS | TERM_DOCS | TERM_POSITIONS, term->available(0));
  EXPECT_EQ(nullptr, cache.getCachedTerminfo(field, "alphx", TERM_STATS | TERM_DOCS | TERM_POSITIONS));
  EXPECT_FALSE(field.termInfos.at("alphx").unresolved);
  EXPECT_EQ(TERM_STATS | TERM_DOCS | TERM_POSITIONS, field.termInfos.at("alphx").available(0));
  cache.declareTerm("body_w", "alphx", FIELD_NORMS);
  EXPECT_EQ(TERM_STATS | FIELD_NORMS, field.termInfos.at("alphx").cold->requested->products);
}

TEST_F(ReadDeclarationTest, DeclaredTermInMissingFieldIsNotFound) {
  auto view = reader();
  MemPool pool;
  TermFactsCache cache(pool, *view);
  auto& field = cache.declareField("missing_w");
  cache.declareTerm("missing_w", "alpha", TERM_STATS);
  EXPECT_TRUE(field.unresolved());
  EXPECT_EQ(nullptr, cache.getCachedFieldInfo("missing_w"));
  EXPECT_FALSE(field.unresolved());
  Similarity::TermStats stats;
  EXPECT_FALSE(cache.lookupTermStats("missing_w", "alpha", stats));
}

TEST_F(ReadDeclarationTest, PhraseMayStopBeforeADeclaredTerm) {
  auto view = reader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  std::string_view words[] = {"alphx", "beta"};
  int32_t positions[] = {0, 1};
  PhraseQuery phrase("body_w", words, positions);
  phrase.validateLogical(planning);
  ReadVerification reads(false);
  reads.root(phrase, planning, 0);
  context.createRootWeight(phrase, 0);
  const auto& demands = reads.demands(phrase, planning, 0);
  EXPECT_TRUE(demands.at({&planning, "body_w", "alphx"}).lookedUp);
  const auto& later = demands.at({&planning, "body_w", "beta"});
  EXPECT_FALSE(later.lookedUp);
  EXPECT_EQ(3, later.unusedProducts(0));
}

TEST_F(ReadDeclarationTest, EmptyRootDefersProofAttribution) {
  auto view = reader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  TermQuery absent("body_w", "zz");
  absent.validateLogical(planning);
  std::vector<std::string> notes;
  planning.proofNotes = &notes;
  planning.opName = "preflight";
  ReadVerification reads(false);
  reads.root(absent, planning, Query::NEED_SCORES);
  EXPECT_TRUE(reads.demands(absent, planning, Query::NEED_SCORES).empty());
  EXPECT_TRUE(notes.empty());
  planning.opName = "weight";
  context.createRootWeight(absent, Query::NEED_SCORES);
  context.createRootWeight(absent, Query::NEED_SCORES);
  ASSERT_EQ(1u, notes.size());
  EXPECT_TRUE(notes.front().starts_with("op weight: empty weight for the collection"));
}

TEST_F(ReadDeclarationTest, JoinProjectsIntoChildViewWithReductionFlags) {
  if (LuxirTest::cachedStorage()) GTEST_SKIP() << "over cached images a join declares its child as its own root";
  CollectionHelper nested("read_declaration_nested");
  SchemaBuilder schema;
  using Type = api::FieldDef::FieldClass;
  schema.field("items").type = Type::NESTED;
  schema.field("items.text").type = Type::TEXT;
  schema.set(nested.collection());
  CollectionHelper::UpdateBuilder input;
  input.addRaw([](auto& doc, auto& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"one","price_i":0,"items":{"text":"alpha"}})", mr));
  });
  input.commit();
  ASSERT_TRUE(nested.submit(input).success);
  CollectionHelper::UpdateBuilder second;
  second.addRaw([](auto& doc, auto& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"two","price_i":1,"items":{"text":"alpha"}})", mr));
  });
  ASSERT_TRUE(nested.submit(second.commit()).success);

  auto req = localReq(nested.getSearchEngine());
  req->reader = nested.getIndexWriter()->snapshots.readers.getReader();
  req->schema = req->reader->schema();
  ParseView view(*req->schema, nullptr, &req->reader, req.get());
  ParseContext parse(req->requestPool, *req->schema, req->arena, CoerceContext{}, "q", nullptr, &view);
  auto& planning = *req->createPlanningContext(*req->reader);
  auto* context = Query::Context::create(&req->arena, planning);
  ReadVerification reads(false);
  for (std::string_view reduction : {"max", "none", "uniform"}) {
    auto child = qb::match(req->mr, "text", "alpha");
    if (reduction == "uniform") child = qb::constantScore(req->mr, child, 2);
    auto wire = qb::toParent(req->mr, "items", child, reduction == "none" ? "none" : "max");
    wire = qb::boolean(req->mr, {wire}, {}, {}, {qb::range(req->mr, "price_i",
        qb::valI64(req->mr, 0), nullptr, qb::valI64(req->mr, 0), nullptr)});
    auto* query = ProtobufQueryParser(parse).parse(wire);
    query->validateLogical(planning);
    reads.root(*query, planning, Query::NEED_SCORES);
    const auto& demands = reads.demands(*query, planning, Query::NEED_SCORES);
    ASSERT_EQ(2u, demands.size());
    for (const auto& [key, demand] : demands) {
      const auto& [declaredPlanning, field, term] = key;
      EXPECT_NE(&planning, declaredPlanning);
      EXPECT_EQ("items", declaredPlanning->topReader.path());
      EXPECT_EQ("items.text", field);
      if (term) {
        EXPECT_EQ("alpha", *term);
        EXPECT_TRUE(demand.docs.all());
        if (reduction == "max") { EXPECT_TRUE(demand.norms.all()); }
        EXPECT_EQ(TERM_STATS | TERM_DOCS | (reduction == "max" ? FIELD_NORMS : 0),
                  demand.products);
      }
    }
    context->createRootWeight(*query, Query::NEED_SCORES);
  }
}

TEST_F(ReadDeclarationTest, ResidentCountOmitsItsDeclarationAndContext) {
  auto req = localReq(docs.getSearchEngine());
  req->reader = reader();
  req->schema = req->reader->schema();
  req->filterUses = std::make_shared<FilterCache::UseRegistry>(req->reader->filterCache(), *req->reader);
  TermQuery alpha("body_w", "alpha");
  TermQuery beta("body_w", "beta");
  Query* required[] = {&alpha, &beta};
  BooleanQuery conjunction(required, {}, {}, {});
  publishWholeMembershipForTests(*req->reader, conjunction);
  auto& top = req->topDocs().countLimit().limit(0);
  top.rawQuery() = qb::boolean(req->mr, {qb::match(req->mr, "body_w", "alpha"),
                                       qb::match(req->mr, "body_w", "beta")});
  auto* root = ProtobufSearchParser(*req).parse();
  auto* op = static_cast<TopDocsReq*>(root->subOps.at("q"));
  ReadFrameBinding reqReads(ReadFrame::independent(&req->readScope));
  req->materialize();
  EXPECT_EQ(nullptr, op->weight);
  EXPECT_EQ(nullptr, op->weightContext);
  EXPECT_FALSE(op->planning.sharedTermFacts->has_value());
}

TEST_F(ReadDeclarationTest, CountAndRankingProjectSeparateModes) {
  auto req = localReq(docs.getSearchEngine());
  req->reader = reader();
  req->schema = req->reader->schema();
  auto& top = req->topDocs().countLimit().limit(1).getScores();
  top.rawQuery() = qb::boolean(req->mr, {qb::match(req->mr, "body_w", "alpha")},
                              {qb::match(req->mr, "body_w", "beta")});
  auto* root = ProtobufSearchParser(*req).parse();
  auto* op = static_cast<TopDocsReq*>(root->subOps.at("q"));
  ReadVerification reads(false);
  ReadFrameBinding reqReads(ReadFrame::independent(&req->readScope));
  req->materialize();
  EXPECT_EQ(TERM_STATS | TERM_DOCS, products(reads, *op->query, op->planning, 0, "alpha"));
  EXPECT_EQ(0, products(reads, *op->query, op->planning, 0, "beta"));
  EXPECT_EQ(TERM_STATS | TERM_DOCS | FIELD_NORMS,
            products(reads, *op->query, op->planning, Query::NEED_SCORES, "beta"));
}

TEST_F(ReadDeclarationTest, MissingSiblingDemandIsCaughtAfterExemptRewrite) {
  auto view = reader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  FuzzyQuery fuzzy("body_w", "alphx", 1, 0);
  PrefixQuery prefix("body_w", "al");
  TermQuery term("body_w", "alpha");
  std::string_view words[] = {"beta", "gamma"};
  int32_t positions[] = {0, 1};
  PhraseQuery phrase("body_w", words, positions);
  Query* clauses[] = {&fuzzy, &prefix, &term, &phrase};
  BooleanQuery query({}, clauses, {}, {});
  query.validateLogical(planning);
  ReadVerification reads(false);
  ReadVerification::suppressForTests(QueryKind::TERM);
  reads.root(query, planning, Query::NEED_SCORES);
  try {
    context.createRootWeight(query, Query::NEED_SCORES);
    FAIL() << "undeclared term lookup succeeded";
  } catch (const std::logic_error& error) {
    EXPECT_NE(std::string_view::npos, std::string_view(error.what()).find("field body_w")) << error.what();
  }
  EXPECT_GT(reads.countsFor(QueryKind::FUZZY).lookupsExempt, 0u);
  // A prefix declares the dictionary it scans, so its lookups are checked.
  EXPECT_GT(reads.countsFor(QueryKind::PREFIX).lookupsChecked, 0u);
}

TEST_F(ReadDeclarationTest, DirectWeightBuildRequiresRootScope) {
  auto view = reader();
  MemPool pool;
  Query::Context context(pool, *view);
  TermQuery term("body_w", "alpha");
  term.validateLogical(context.planningContext());
  ReadVerification reads(false);
  EXPECT_NE(nullptr, context.getCachedFieldInfo("body_w"));
  try {
    term.buildWeight(context, 0);
    FAIL() << "weight built outside a root scope";
  } catch (const std::logic_error& error) {
    EXPECT_TRUE(std::string_view(error.what()).starts_with("weight without a root scope")) << error.what();
  }
}

TEST_F(ReadDeclarationTest, RepeatedPhraseRequiresBothDeclarations) {
  auto view = reader();
  bool previous = std::exchange(BooleanQuery::disableMandatoryCacheForTests, true);
  auto restore = scope_guard([&] { BooleanQuery::disableMandatoryCacheForTests = previous; });
  TermQuery alpha("body_w", "alpha");
  TermQuery gamma("body_w", "gamma");
  std::string_view words[] = {"beta", "gamma"};
  int32_t positions[] = {0, 1};
  PhraseQuery phrase("body_w", words, positions);
  Query* leftTerms[] = {&alpha, &phrase};
  Query* rightTerms[] = {&gamma, &phrase};
  BooleanQuery left(leftTerms, {}, {}, {});
  BooleanQuery right(rightTerms, {}, {}, {});
  Query* alternatives[] = {&left, &right};
  BooleanQuery query({}, alternatives, {}, {});
  for (size_t slot : {0, 1}) {
    SCOPED_TRACE(slot);
    MemPool attemptPool;
    Query::Context attempt(attemptPool, *view);
    auto& attemptPlanning = attempt.planningContext();
    query.validateLogical(attemptPlanning);
    ReadVerification reads(false);
    ReadVerification::suppressForTests(QueryKind::PHRASE, slot);
    reads.root(query, attemptPlanning, Query::NEED_SCORES);
    try {
      attempt.createRootWeight(query, Query::NEED_SCORES);
      FAIL() << "a repeated phrase used its sibling's declaration";
    } catch (const std::logic_error& error) {
      std::string_view message = error.what();
      EXPECT_TRUE(message.starts_with("undeclared lookup")) << message;
      EXPECT_NE(std::string_view::npos, message.find(std::format("root/optional[{}]/mandatory[1]", slot))) << message;
      EXPECT_NE(std::string_view::npos, message.find("field body_w")) << message;
    }
  }
}

TEST_F(ReadDeclarationTest, AnotherRootsDeclarationDoesNotCoverLookups) {
  auto req = localReq(docs.getSearchEngine());
  req->reader = reader();
  req->schema = req->reader->schema();
  auto& planning = *req->createPlanningContext(*req->reader);
  auto& context = *Query::Context::create(&req->arena, planning);
  TermQuery first("body_w", "alpha");
  TermQuery term("body_w", "alpha");
  std::string_view words[] = {"beta", "gamma"};
  int32_t positions[] = {0, 1};
  PhraseQuery phrase("body_w", words, positions);
  Query* clauses[] = {&term, &phrase};
  BooleanQuery second(clauses, {}, {}, {});
  first.validateLogical(planning);
  second.validateLogical(planning);
  ReadDeclarer production;
  production.root(first, planning, 0);
  ReadVerification reads(false);
  reads.root(first, planning, 0);
  context.createRootWeight(first, 0);
  auto* field = (**planning.sharedTermFacts).getCachedFieldInfo("body_w");
  ASSERT_NE(nullptr, field);
  EXPECT_EQ(TERM_STATS | TERM_DOCS, field->termInfos.at("alpha").cold->requested->products);
  ReadVerification::suppressForTests(QueryKind::TERM);
  reads.root(second, planning, 0);
  try {
    context.createRootWeight(second, 0);
    FAIL() << "undeclared term lookup reused another root's declaration";
  } catch (const std::logic_error& error) {
    EXPECT_NE(std::string_view::npos, std::string_view(error.what()).find("field body_w")) << error.what();
  }
}

TEST_F(ReadDeclarationTest, ExternalVerifierDoesNotBorrowAnotherOwnersRoot) {
  auto view = reader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  TermQuery term("body_w", "alpha");
  term.validateLogical(planning);
  ReadVerification reads(false);
  {
    ReadVerification::OwnerScope first(reads);
    reads.root(term, planning, 0);
    EXPECT_NO_THROW(context.createRootWeight(term, 0));
  }
  {
    ReadVerification::OwnerScope second(reads);
    EXPECT_THROW(context.createRootWeight(term, 0), std::logic_error);
  }
  EXPECT_EQ(TERM_STATS | TERM_DOCS, products(reads, term, planning, 0, "alpha"));
}

TEST_F(ReadDeclarationTest, ProductAndMaskChecksArePerRootEvenAfterAnotherRootBindsEverything) {
  CollectionHelper multi("read_masks");
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(multi.index(flatdoc("id", std::to_string(i), "body_w", "alpha beta", "price_i", (int64_t)i),
                            UpdateMessage::COMMIT).success);
  }
  auto view = multi.getIndexWriter()->snapshots.readers.getReader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  TermQuery alpha("body_w", "alpha");
  NumericPredicateQuery price("price_i", 0, 0);
  Query* required[] = {&alpha};
  Query* filter[] = {&price};
  BooleanQuery selected(required, {}, {}, filter);
  alpha.validateLogical(planning); selected.validateLogical(planning);
  ReadVerification reads(false);
  reads.root(alpha, planning, Query::NEED_SCORES);
  reads.root(alpha, planning, 0);
  reads.root(selected, planning, 0);
  context.createRootWeight(alpha, Query::NEED_SCORES);
  auto* field = context.getCachedFieldInfo("body_w");
  {
    ReadVerification::RootScope root(alpha, planning, 0, 1, false);
    EXPECT_THROW(context.getCachedTerminfo(*field, "alpha", TERM_STATS | TERM_DOCS | FIELD_NORMS), std::logic_error);
  }
  {
    ReadVerification::RootScope root(selected, planning, 0, 1, false);
    EXPECT_THROW(context.getCachedTerminfo(*field, "alpha", TERM_STATS | TERM_DOCS), std::logic_error);
  }
  EXPECT_NO_THROW(context.createRootWeight(selected, 0));
  EXPECT_NO_THROW(context.createRootWeight(alpha, 0));
}

TEST_F(ReadDeclarationTest, DictionaryBoundsAndSegmentsBelongToEachOccurrence) {
  CollectionHelper multi("dictionary_masks");
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(multi.index(flatdoc("id", std::to_string(i), "body_w", "alpha beta", "price_i", (int64_t)i),
                            UpdateMessage::COMMIT).success);
  }
  auto view = multi.getIndexWriter()->snapshots.readers.getReader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  PrefixQuery alpha("body_w", "al"), beta("body_w", "be"), all("body_w", "");
  NumericPredicateQuery price("price_i", 0, 0);
  Query* optional[] = {&alpha, &beta};
  Query* filter[] = {&price};
  BooleanQuery selected({}, optional, {}, filter);
  selected.validateLogical(planning);
  all.validateLogical(planning);
  ReadVerification reads(false);
  reads.root(selected, planning, Query::NEED_SCORES);
  reads.root(all, planning, 0);
  auto first = SegmentSet::select(pool, 2, [](size_t i) { return i == 0; });
  TermInterval al{"al", "am"}, be{"be", "bf"};
  {
    ReadVerification::RootScope root(selected, planning, Query::NEED_SCORES, 1, false);
    ReadVerification::EdgeScope edge({Query::ReadEdge::Role::OPTIONAL, 0});
    EXPECT_NE(nullptr, reads.check(planning, "body_w", {}, 0, first, al));
    EXPECT_THROW(reads.check(planning, "body_w", {}, 0, first, be), std::logic_error);
    EXPECT_THROW(reads.check(planning, "body_w", {}, 0, {}, al), std::logic_error);
    EXPECT_THROW(reads.check(planning, "body_w", {}, TERM_DICTIONARY, first), std::logic_error);
  }
  {
    ReadVerification::RootScope root(all, planning, 0, 1, false);
    EXPECT_NE(nullptr, reads.check(planning, "body_w", {}, 0, {}, al));
  }
}

TEST_F(ReadDeclarationTest, AutomatonScansAreVerifiedBeforeGeneratedReads) {
  ASSERT_TRUE(docs.index(flatdoc("id", "digits", "body_w", "0150 01501"), UpdateMessage::COMMIT).success);
  auto view = reader();
  MemPool pool;
  Query::Context context(pool, *view);
  auto& planning = context.planningContext();
  automaton::Budget budget;
  auto prefixDfa = automaton::compileWildcard("0150*", budget);
  auto singleDfa = automaton::compileWildcard("0150", budget);
  auto sparseDfa = automaton::compileWildcard("AB", budget, nullptr, true);
  AutomatonQuery prefix("body_w", AutomatonQuery::Kind::PREFIX, true, "0150", prefixDfa.view(),
                        automaton::ByteDfaKind::PREFIX, "0150", {});
  AutomatonQuery single("body_w", AutomatonQuery::Kind::MATCH, true, "0150", singleDfa.view(),
                        automaton::ByteDfaKind::SINGLE, "0150", {});
  AutomatonQuery sparse("body_w", AutomatonQuery::Kind::MATCH, true, "AB", sparseDfa.view(),
                        automaton::ByteDfaKind::NORMAL, {}, {});
  AutomatonQuery other("body_w", AutomatonQuery::Kind::MATCH, true, "AB", sparseDfa.view(),
                       automaton::ByteDfaKind::NORMAL, {}, {});
  prefix.validateLogical(planning);
  single.validateLogical(planning);
  sparse.validateLogical(planning);
  {
    ReadVerification suppressed(false);
    ReadVerification::suppressForTests(QueryKind::AUTOMATON);
    suppressed.root(prefix, planning, 0);
    suppressed.root(single, planning, Query::NEED_SCORES);
    suppressed.root(sparse, planning, Query::NEED_SCORES);
    EXPECT_THROW(context.createRootWeight(prefix, 0), std::logic_error);
    EXPECT_THROW(context.createRootWeight(single, Query::NEED_SCORES), std::logic_error);
    EXPECT_THROW(context.createRootWeight(sparse, Query::NEED_SCORES), std::logic_error);
    ReadVerification::suppressForTests(std::nullopt);
  }
  {
    ReadVerification checked(false);
    checked.root(prefix, planning, 0);
    checked.root(single, planning, Query::NEED_SCORES);
    checked.root(sparse, planning, Query::NEED_SCORES);
    EXPECT_NO_THROW(context.createRootWeight(prefix, 0));
    EXPECT_NO_THROW(context.createRootWeight(single, Query::NEED_SCORES));
    EXPECT_NO_THROW(context.createRootWeight(sparse, Query::NEED_SCORES));
    ReadVerification::RootScope root(sparse, planning, Query::NEED_SCORES, 1, false);
    EXPECT_NE(nullptr, checked.check(planning, "body_w", {}, 0, {}, {}, &sparse));
    EXPECT_THROW(checked.check(planning, "body_w", {}, 0, {}, {}, &other), std::logic_error);
    EXPECT_THROW(checked.check(planning, "body_w", {}, TERM_DICTIONARY, {}), std::logic_error);
    EXPECT_GE(checked.countsFor(QueryKind::AUTOMATON).lookupsChecked, 4u);
    EXPECT_GT(checked.countsFor(QueryKind::AUTOMATON).lookupsExempt, 0u);
  }
}

TEST_F(ReadDeclarationTest, CachedPairReadsCheckTheirDeclarationAndFinalMask) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"cache"};
  config.store.options = {{"cache", {{"bytes", "32MiB"}}}};
  LuxirNode node(config);
  CollectionHelper helper(node);
  SchemaBuilder schema;
  auto& body = schema.field("body_w");
  body.parent = "_w";
  body.common_grams = 1500;
  schema.set(helper.collection());
  helper.getIndexWriter()->setAutomaticMerges(false);
  for (auto text : {"a b x", "a b c"})
    ASSERT_TRUE(helper.index(flatdoc("id", text, "body_w", text, "other_w", text), UpdateMessage::COMMIT).success);
  auto view = helper.getIndexWriter()->snapshots.readers.getReader();
  for (int mode : {0, 1, 2, 3, 4}) {
    SCOPED_TRACE(mode);
    OperationReadScope scope;
    MemPool pool;
    Query::Context context(pool, *view);
    auto& planning = context.planningContext();
    std::string_view words[] = {"a", "b", "c"};
    int32_t positions[] = {0, 1, 2};
    PhraseQuery phrase("body_w", words, positions);
    PhrasePrefixQuery generated("body_w", std::span(words).first(2), positions, "c", 0, 1);
    TermQuery live("body_w", "a");
    Query* optional[] = {mode >= 3 ? static_cast<Query*>(&generated) : &phrase, &live};
    BooleanQuery root({}, optional, {}, {}, 1);
    root.validateLogical(planning);
    ReadVerification reads(false);
    if (mode == 1) reads.suppressPairsForTests();
    if (mode == 2 || mode == 4) reads.widenFirstOptionalPositionsForTests();
    reads.root(root, planning, Query::NEED_SCORES);
    if (mode == 0 || mode == 3) EXPECT_NO_THROW(context.createRootWeight(root, Query::NEED_SCORES));
    else EXPECT_THROW(context.createRootWeight(root, Query::NEED_SCORES), std::logic_error);
  }
  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    OperationReadScope scope;
    MemPool pool;
    MultiTermBudget budget({.maxPostings = 1});
    Query::Context context(pool, *view, &budget);
    std::string_view words[] = {"a", "b"}, fallbackWords[] = {"x", "a"};
    int32_t positions[] = {0, 1, 2};
    PhraseQuery fallback("body_w", fallbackWords, std::span(positions).first(2));
    PhrasePrefixQuery quote("body_w", words, positions, mode == 1 ? "b" : "c", 0, 1, {}, {},
                            mode == 2 ? nullptr : &fallback);
    auto& planning = context.planningContext();
    quote.validateLogical(planning);
    ReadVerification reads(false);
    reads.root(quote, planning, Query::NEED_SCORES);
    auto* weight = context.createRootWeight(quote, Query::NEED_SCORES);
    EXPECT_EQ(mode == 1 ? 0 : 1, weight->countShortcut(view->segments()[1], nullptr).maxMatches);
  }
  {
    OperationReadScope scope;
    MemPool pool;
    Query::Context context(pool, *view);
    auto& planning = context.planningContext();
    int32_t positions[] = {0};
    TermQuery body("body_w", "c"), other("other_w", "c");
    PhrasePrefixQuery first("body_w", {}, positions, "c", 0, 1, {}, {}, &body);
    PhrasePrefixQuery second("other_w", {}, positions, "c", 0, 1, {}, {}, &other);
    Query* leaves[] = {&first, &second};
    float boosts[] = {1, 1};
    auto* merged = PhrasePrefixQuery::mergeOpenWords(pool, leaves, boosts, 0);
    ASSERT_NE(nullptr, merged);
    merged->validateLogical(planning);
    ReadVerification reads(false);
    reads.root(*merged, planning, Query::NEED_SCORES);
    EXPECT_NO_THROW(context.createRootWeight(*merged, Query::NEED_SCORES));
  }
  for (bool pairs : {false, true}) {
    SCOPED_TRACE(pairs);
    OperationReadScope scope;
    MemPool pool;
    std::optional<TermFactsCache> facts;
    Query::PlanningContext planning(pool, *view);
    planning.sharedTermFacts = &facts;
    planning.commonGrams = pairs;
    std::string_view words[] = {"a", "b"};
    int32_t positions[] = {0, 1, 2};
    PhraseQuery fallback("body_w", words, std::span(positions).first(2));
    PhrasePrefixQuery quote("body_w", words, positions, "zz", 0, 1, {}, {}, &fallback);
    MinScoreQuery scored(&quote, 0.1f);
    scored.validateLogical(planning);
    ReadDeclarer projection(std::pmr::new_delete_resource());
    projection.root(scored, planning, 0);
    auto* field = facts->getCachedFieldInfo("body_w");
    ASSERT_NE(nullptr, field);
    EXPECT_FALSE(field->cold->requested && (field->cold->requested->products & TERM_DICTIONARY));
    EXPECT_TRUE(std::ranges::any_of(projection.guardedReads(), [](const auto& consumer) {
      return std::ranges::any_of(consumer.products, [](const auto& use) {
        return !use.term && use.wanted == (TERM_DICTIONARY | FIELD_NORMS);
      });
    }));
  }
}

TEST_F(ReadDeclarationTest, NestedAllRootAndChangedPlanningRestoreTheOuterDeclarationMask) {
  CollectionHelper multi("nested_read_masks");
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(multi.index(flatdoc("id", std::to_string(i), "body_w", "alpha beta gamma", "price_i", (int64_t)i),
                            UpdateMessage::COMMIT).success);
  }
  auto view = multi.getIndexWriter()->snapshots.readers.getReader();
  MemPool pool;
  Query::PlanningContext planning(pool, *view), independent(pool, *view);
  TermQuery alpha("body_w", "alpha"), beta("body_w", "beta"), gamma("body_w", "gamma");
  NumericPredicateQuery price("price_i", 0, 0);
  Query* required[] = {&alpha, &beta};
  Query* filter[] = {&price};
  BooleanQuery selected(required, {}, {}, filter);
  selected.validateLogical(planning); gamma.validateLogical(planning); gamma.validateLogical(independent);
  // Instrument projection reentrancy using real roots; no synthetic query behavior.
  class NestedReads : public ReadDeclarer {
    Query& nested;
    Query::PlanningContext& other;
    bool entered = false;
  public:
    std::map<std::pair<const Query::PlanningContext*, std::string_view>, SegmentSet> masks;
    NestedReads(Query& nested, Query::PlanningContext& other) : nested(nested), other(other) {}
  private:
    void record(Query::PlanningContext& planning, std::string_view,
                std::optional<std::string_view> term, uint8_t, SegmentSet segments, TermInterval, const AutomatonQuery*) override {
      if (!term) return;
      masks[{&planning, *term}] = segments;
      if (!std::exchange(entered, true)) {
        root(nested, planning, 0);
        child(nested, other, 0);
      }
    }
  } reads(gamma, independent);
  reads.root(selected, planning, 0);
  for (auto term : {"alpha", "beta"}) {
    auto mask = reads.masks.at({&planning, term});
    EXPECT_TRUE(mask.test(0)); EXPECT_FALSE(mask.test(1));
  }
  EXPECT_TRUE(reads.masks.at({&planning, "gamma"}).all());
  EXPECT_TRUE(reads.masks.at({&independent, "gamma"}).all());
}

TEST_F(ReadDeclarationTest, IncludedSetsShareRootStorageAndCombineAcrossWords) {
  CollectionHelper multi("mask_words");
  multi.getIndexWriter()->setMergeFactor(100);
  for (int i = 0; i < 70; ++i) {
    ASSERT_TRUE(multi.index(flatdoc("id", std::to_string(i), "price_i", (int64_t)i), UpdateMessage::COMMIT).success);
  }
  auto view = multi.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(70u, view->segments().size());
  MemPool pool;
  Query::PlanningContext planning(pool, *view);
  QueryPruning pruning;
  NumericPredicateQuery low("price_i", 0, 64), high("price_i", 64, 69);
  auto a = pruning.membership(low, planning).mask.consumers();
  auto b = pruning.membership(high, planning).mask.consumers();
  auto overlap = a.intersect(pool, b);
  EXPECT_TRUE(a.unite(pool, b).all());
  for (size_t i = 0; i < 70; ++i) EXPECT_EQ(i == 64, overlap.test(i));
  EXPECT_EQ(a, a.unite(pool, overlap));
  EXPECT_EQ(a, SegmentSet().intersect(pool, a));
  EXPECT_EQ(a, SegmentSet::empty().unite(pool, a));
  EXPECT_TRUE(a.intersect(pool, SegmentSet::empty()).none());
  ReadDemand demand;
  demand.add(pool, TERM_DOCS | FIELD_NORMS, a);
  EXPECT_EQ(demand.docs, demand.norms);
  demand.add(pool, TERM_DOCS | FIELD_NORMS, b);
  EXPECT_TRUE(demand.docs.all()); EXPECT_TRUE(demand.norms.all()); EXPECT_TRUE(demand.positions.none());
}

#endif

} // namespace
} // namespace luxir::test
