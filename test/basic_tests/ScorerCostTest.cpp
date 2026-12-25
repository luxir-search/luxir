// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "luxir/query/TermQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/BooleanWeight.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/AllQuery.h"
#include "luxir/query/QueryPrep.h"

using namespace luxir;
using namespace luxir::test;

// Single-segment corpus: df(a)=6, df(b)=3, df(c)=1, maxDoc=6.
class ScorerCostTest : public LuxirTest {
public:
  CollectionHelper helper;
  std::shared_ptr<IndexReader> reader;
  MemPool pool;

  ScorerCostTest() {
    helper.index(flatdoc("id", "d0", "body_w", "a b c"), UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d1", "body_w", "a b"), UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d2", "body_w", "a"), UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d3", "body_w", "a"), UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d4", "body_w", "a"), UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d5", "body_w", "b a"), UpdateMessage::COMMIT);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
  }

  int64_t cost(Query* q) {
    Query::Context ctx(pool, *reader);
    auto* weight = q->createWeight(ctx, Query::NEED_SCORES);
    auto& seg = reader->segments()[0];
    // Mirror execution: queries that need a whole-index pass (ForcePrepare, or a
    // boolean that contains one) are scored through their PreparedWeight, so read
    // cost off the prepared supplier - that is the path materialized filters take.
    if (weight->needsPrepare()) {
      Query::Weight::PrepareContext pctx{*reader, std::span<DocSet* const>{}, nullptr, nullptr};
      auto prepared = weight->prepare(pctx);
      return prepared->scorerSupplier(pool, seg)->cost();
    }
    return weight->scorerSupplier(pool, seg)->cost();
  }

  TermQuery* term(std::string_view t) { return pool.make<TermQuery>("body_w", t); }

  std::span<Query*> clauses(std::initializer_list<Query*> qs) {
    auto span = pool.make_span<Query*>(qs.size());
    size_t i = 0;
    for (auto* q : qs) span[i++] = q;
    return span;
  }

  BooleanQuery* boolq(std::span<Query*> mandatory, std::span<Query*> optional, int minShouldMatch = 0) {
    std::span<Query*> none{};
    return pool.make<BooleanQuery>(mandatory, optional, none, none, minShouldMatch);
  }

  BooleanQuery* filterBoolq(std::span<Query*> filter, std::span<Query*> optional,
                            int minShouldMatch = 0) {
    std::span<Query*> none{};
    return pool.make<BooleanQuery>(none, optional, none, filter, minShouldMatch);
  }

  // Build a weight with the given input flags and inspect its computed traits.
  bool isConstant(Query* q, int32_t flags = Query::NEED_SCORES) {
    Query::Context ctx(pool, *reader);
    return q->createWeight(ctx, flags)->isConstantScoring();
  }
};

TEST_F(ScorerCostTest, reorderedSumBoundsCoverFloatScore) {
  auto& segment = reader->segments()[0];
  Query::Context context(pool, *reader);
  AllQuery all;
  auto scorers = pool.make_span<Query::Scorer*>(6);
  for (size_t i = 0; i < scorers.size(); ++i) {
    auto* query = pool.make<ConstantScoreQuery>(&all, i == 0 ? 1.0f : 0x1.4p-24f);
    scorers[i] = query->createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment);
    ASSERT_NE(nullptr, scorers[i]);
  }
  BooleanQuery::MaxScoreDisjunctionScorer scorer(pool, scorers, segment.maxDoc());
  scorer.setMinCompetitiveScore(1.0f);
  ASSERT_EQ(0, scorer.next());
  int32_t upTo = scorer.advanceShallow(0);
  float score = scorer.score();
  EXPECT_EQ(0x1.00000ap0f, score);
  EXPECT_GE(scorer.getMaxScore(upTo), score);
  EXPECT_GE(scorer.refineMaxScore(upTo), score);
  EXPECT_GE(scorer.getScoreBounds(upTo).hi, score);
  EXPECT_GE(scorer.refineScoreBounds(upTo).hi, score);
}

TEST(SumScoreBoundsTest, cancellationUsesMagnitude) {
  constexpr float small = 0x1.4p-24f;
  for (float sign : {1.0f, -1.0f}) {
    BooleanQuery::SumScoreBounds bounds;
    for (float value : {-sign, sign, sign * small, sign * small}) {
      bounds.add(ScoreBounds::exact(value));
    }
    float score = ((sign + sign * small) + sign * small) - sign;
    EXPECT_LE(bounds.bounds().lo, score);
    EXPECT_GE(bounds.bounds().hi, score);
  }
}

TEST(SumScoreBoundsTest, disMaxLowerBoundCoversTieRounding) {
  constexpr float tie = 0x1.000002p-2f;
  constexpr float clause = -0x1.c00002p0f;
  BooleanQuery::DisMaxBounds bounds;
  bounds.add(ScoreBounds::exact(clause));
  EXPECT_LE(bounds.bounds(tie, 1.0 + 5 * 0x1p-24).lo, (1.0f - tie) * clause + tie * clause);
  EXPECT_EQ(clause, bounds.bounds(0.0f, 1.0).lo);
}

TEST_F(ScorerCostTest, docSetSupplierCarriesItsConstantThroughPullAndBulk) {
  auto& segment = reader->segments()[0];
  DocSetBuilder builder(segment.maxDoc());
  builder.add(1); builder.add(4);
  auto docs = builder.build();
  QueryPrep::DocSetSupplier unscored(docs.get(), segment);
  QueryPrep::DocSetSupplier scored(docs.get(), segment, 3.25f);
  for (auto* supplier : {&unscored, &scored}) {
    float expected = supplier == &unscored ? 0.0f : 3.25f;
    EXPECT_EQ(docs.get(), supplier->exactDocSet());
    EXPECT_EQ(2, supplier->cost());
    auto* plan = supplier->resolve(pool, supplier->makePlanContext(
        Query::Demand::fromLeadCost(segment.maxDoc())));
    EXPECT_EQ(Query::DirectScorerKind::DOC_SET, plan->shape().directKind);
    EXPECT_TRUE(plan->supportsReset());
    auto* scorer = plan->build(pool);
    ASSERT_NE(nullptr, scorer);
    EXPECT_EQ(1, scorer->next());
    EXPECT_FLOAT_EQ(expected, scorer->score());
    EXPECT_FLOAT_EQ(expected, scorer->getMaxScore(segment.maxDoc()));
    EXPECT_FLOAT_EQ(expected, scorer->refineMaxScore(segment.maxDoc()));
    auto bounds = scorer->getScoreBounds(segment.maxDoc());
    auto refined = scorer->refineScoreBounds(segment.maxDoc());
    EXPECT_FLOAT_EQ(expected, bounds.lo); EXPECT_FLOAT_EQ(expected, bounds.hi);
    EXPECT_FLOAT_EQ(expected, refined.lo); EXPECT_FLOAT_EQ(expected, refined.hi);
    auto bulkPlan = supplier->planBulk(Query::ExecutionUse::SCORED_WINDOWS, {});
    ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, bulkPlan.available);
    auto* bulk = supplier->buildBulk(pool, bulkPlan);
    ScoreWindow window;
    bulk->scoreNextWindow(window, nullptr, 0, segment.maxDoc(), expected);
    ASSERT_EQ(2, window.size);
    EXPECT_EQ(1, window.docs[0]); EXPECT_EQ(4, window.docs[1]);
    EXPECT_FLOAT_EQ(expected, window.scores[0]);
    EXPECT_FLOAT_EQ(expected, window.scores[1]);
    EXPECT_EQ(2, QueryPrep::supplierCount(supplier));
    auto* countBulk = supplier->buildBulk(pool, bulkPlan);
    int64_t count = 0;
    countBulk->countNextWindow(count, nullptr, nullptr, 0, segment.maxDoc());
    EXPECT_EQ(2, count);
  }
}

TEST_F(ScorerCostTest, weightConstantContributionIsKnownWithoutExecution) {
  Query::Context context(pool, *reader);
  auto* variable = term("a");
  EXPECT_EQ(std::nullopt, variable->createWeight(
      context, Query::NEED_SCORES)->constantContribution());
  EXPECT_EQ(0.0f, variable->createWeight(context, 0)->constantContribution());
  ConstantScoreQuery constant(variable, 3.25f);
  EXPECT_EQ(6.5f, constant.createWeight(
      context, Query::NEED_SCORES, 2.0f)->constantContribution());
  EXPECT_EQ(0.0f, constant.createWeight(context, 0)->constantContribution());
}

TEST_F(ScorerCostTest, termCostIsDocFreq) {
  EXPECT_EQ(6, cost(term("a")));
  EXPECT_EQ(3, cost(term("b")));
  EXPECT_EQ(1, cost(term("c")));
}

TEST_F(ScorerCostTest, phraseCostIsRarestTerm) {
  auto terms = pool.make_span<std::string_view>(2);
  terms[0] = "a";
  terms[1] = "b";
  auto pos = pool.make_span<int32_t>(2);
  pos[0] = 0;
  pos[1] = 1;
  EXPECT_EQ(3, cost(pool.make<PhraseQuery>("body_w", terms, pos)));
}

TEST_F(ScorerCostTest, disjunctionCostIsSumCapped) {
  EXPECT_EQ(4, cost(boolq({}, clauses({term("b"), term("c")}))));
  EXPECT_EQ(6, cost(boolq({}, clauses({term("a"), term("b")}))));
}

TEST_F(ScorerCostTest, conjunctionCostIsRarest) {
  EXPECT_EQ(3, cost(boolq(clauses({term("a"), term("b")}), {})));
}

TEST_F(ScorerCostTest, minShouldMatchCostIsCheapestSubset) {
  EXPECT_EQ(4, cost(boolq({}, clauses({term("a"), term("b"), term("c")}), 2)));
}

TEST_F(ScorerCostTest, constantScoreCostDelegatesToChild) {
  EXPECT_EQ(1, cost(pool.make<ConstantScoreQuery>(term("c"), 1.0f)));
}

TEST_F(ScorerCostTest, nestedBooleanCompositeCost) {
  auto* inner = boolq({}, clauses({term("b"), term("c")}));
  EXPECT_EQ(4, cost(boolq(clauses({term("a"), inner}), {})));
}

TEST_F(ScorerCostTest, filterPlusOptionalCost) {
  // min_match unset: the optional only ranks, so it cannot tighten the
  // estimate - the filter's own cost stands. filter a(6) + optional c(1) -> 6.
  EXPECT_EQ(6, cost(filterBoolq(clauses({term("a")}), clauses({term("c")}))));
  // min_match=1 makes the optional group a constraint; the rare optional caps
  // the estimate again.
  EXPECT_EQ(1, cost(filterBoolq(clauses({term("a")}), clauses({term("c")}), 1)));
}

TEST_F(ScorerCostTest, forcePrepareCostDelegatesToChild) {
  // Exercises the prepared path: ForcePrepare always prepares, and its prepared
  // supplier is the child's.
  EXPECT_EQ(1, cost(pool.make<ForcePrepareQuery>(term("c"))));
}

TEST_F(ScorerCostTest, constantScoreOverPreparingChild) {
  // ConstantScore forwards prepare to a NEEDS_PREPARE child; cost still
  // delegates through the prepared supplier.
  auto* forced = pool.make<ForcePrepareQuery>(term("c"));
  EXPECT_EQ(1, cost(pool.make<ConstantScoreQuery>(forced, 7.5f)));
}

TEST_F(ScorerCostTest, preparedBooleanFilterUsesDocSetCardinality) {
  // A ForcePrepare optional clause forces the boolean through prepare(), so the
  // filter c materializes into a DocSet (card 1) exposed via DocSetSupplier.
  // filter c(1) AND optional a(6) -> 1, proving the filter cost is its
  // cardinality, not maxDoc (which would give 6).
  auto* opt = pool.make<ForcePrepareQuery>(term("a"));
  EXPECT_EQ(1, cost(filterBoolq(clauses({term("c")}), clauses({opt}))));
}

TEST_F(ScorerCostTest, needScoresFlagControlsScoring) {
  Query::Context ctx(pool, *reader);
  auto& seg = reader->segments()[0];
  TermQuery tq("body_w", "a");

  auto* scoredSup = tq.createWeight(ctx, Query::NEED_SCORES)->scorerSupplier(pool, seg);
  auto* unscoredSup = tq.createWeight(ctx, 0)->scorerSupplier(pool, seg);

  // cost() comes from the term's doc count (gathered regardless of scoring
  // setup), not the sim scorer - so skipping scores must not change it.
  EXPECT_EQ(6, scoredSup->cost());
  EXPECT_EQ(scoredSup->cost(), unscoredSup->cost());

  // With NEED_SCORES the term scorer produces a real BM25 score.
  auto* scored = buildScorerForTests(
      pool, *scoredSup, std::numeric_limits<int64_t>::max());
  ASSERT_NE(scored, nullptr);
  scored->next();
  EXPECT_GT(scored->score(), 0.0f);

  // Without it (a filter-style clause) scoring setup is skipped; score() is 0.
  auto* unscored = buildScorerForTests(
      pool, *unscoredSup, std::numeric_limits<int64_t>::max());
  ASSERT_NE(unscored, nullptr);
  unscored->next();
  EXPECT_EQ(0.0f, unscored->score());
  EXPECT_EQ(0.0f, unscored->getMaxScore(PostingsReader::END));
  EXPECT_EQ(0.0f,
            unscored->getMaxScoreForSetup(PostingsReader::END));

  auto phraseTerms = pool.make_span<std::string_view>(2);
  phraseTerms[0] = "a";
  phraseTerms[1] = "b";
  auto phrasePositions = pool.make_span<int32_t>(2);
  phrasePositions[0] = 0;
  phrasePositions[1] = 1;
  PhraseQuery phrase("body_w", phraseTerms, phrasePositions);
  auto* unscoredPhrase = phrase.createWeight(ctx, 0)->createScorer(pool, seg);
  ASSERT_NE(nullptr, unscoredPhrase);
  ASSERT_NE(PostingsReader::END, unscoredPhrase->next());
  EXPECT_EQ(0.0f, unscoredPhrase->score());
  EXPECT_EQ(0.0f,
            unscoredPhrase->getMaxScoreForSetup(PostingsReader::END));
}

TEST_F(ScorerCostTest, constantScoringTrait) {
  // A scored term varies (BM25); AllQuery and constant_score are constant.
  EXPECT_FALSE(isConstant(term("a")));
  EXPECT_TRUE(isConstant(pool.make<ConstantScoreQuery>(term("a"), 1.0f)));
  EXPECT_TRUE(isConstant(pool.make<AllQuery>()));

  // The same term built without scoring always returns score 0.
  EXPECT_TRUE(isConstant(term("a"), 0));

  // Pure-filter booleans score 0; constant mandatory clauses add to a fixed sum.
  std::span<Query*> none{};
  EXPECT_TRUE(isConstant(filterBoolq(clauses({term("a")}), none)));
  EXPECT_TRUE(isConstant(boolq(clauses({pool.make<ConstantScoreQuery>(term("a"), 1.0f),
                                        pool.make<ConstantScoreQuery>(term("b"), 1.0f)}), {})));

  // Optional clauses make the sum depend on which clauses match. A scored
  // mandatory term is also non-constant.
  EXPECT_FALSE(isConstant(boolq({}, clauses({term("a"), term("b")}))));
  EXPECT_FALSE(isConstant(boolq(clauses({term("a")}), {})));

  // Regression: clearing NEED_SCORES on a boolean does not by itself make the
  // boolean constant; children may still produce non-zero scores.
  EXPECT_FALSE(isConstant(boolq({}, clauses({pool.make<ConstantScoreQuery>(term("a"), 1.0f),
                                             pool.make<ConstantScoreQuery>(term("b"), 1.0f)})), 0));
}
