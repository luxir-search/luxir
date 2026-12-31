// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "Query.h"

namespace luxir {

// Decides for one segment whether a candidate doc's stored values match.
class StoredVerifier {
public:
  virtual bool matches(int32_t doc) = 0;

protected:
  ~StoredVerifier() = default;
};

// Approximation: the child's matches. Verification: the stored values.
// Iteration, scores and score bounds come from the child; bounds stay valid
// because verification only removes docs.
class VerifiedScorer final : public Query::Scorer {
  Query::Scorer* child;
  StoredVerifier* verifier;
  int32_t checkedDoc = -1;
  bool checkedMatch = false;

  bool verify(int32_t doc) {
    if (doc == checkedDoc) return checkedMatch;
    checkedDoc = doc;
    checkedMatch = doc != PostingsReader::END && verifier->matches(doc);
    return checkedMatch;
  }

  int32_t nextVerified(int32_t doc) {
    while (doc != PostingsReader::END && !verify(doc)) doc = child->next();
    return doc;
  }

public:
  VerifiedScorer(Query::Scorer* child, StoredVerifier* verifier) : child(child), verifier(verifier) {}

  int32_t next() override { return nextVerified(child->next()); }
  int32_t advance(int32_t target) override { return nextVerified(child->advance(target)); }
  int32_t docId() override { return child->docId(); }

  int32_t approximationNext() override { return child->next(); }
  int32_t approximationAdvance(int32_t target) override { return child->advance(target); }
  int32_t approximationDocId() override { return child->docId(); }
  bool matches() override { return verify(child->docId()); }
  // A stored read and analysis are much more expensive than postings checks.
  float matchCost() override { return child->matchCost() + 1000.0f; }

  int32_t advanceWindow(int32_t min, int32_t max) override {
    if (min >= max) return max;
    int32_t doc = child->advanceWindow(min, max);
    while (doc < max) {
      if (verify(doc)) return doc;
      doc = child->advanceWindow(doc + 1, max);
    }
    return doc;
  }

  int32_t advanceApproximationWindow(int32_t min, int32_t max) override {
    return child->advanceWindow(min, max);
  }

  [[gnu::cold]] void prepareMembership() override { child->prepareMembership(); }

  [[gnu::cold]] void reset() override {
    child->reset();
    checkedDoc = -1;
    checkedMatch = false;
  }

  float score() override { return child->score(); }
  void setMinCompetitiveScore(float minScore) override { child->setMinCompetitiveScore(minScore); }
  float getMaxScore(int32_t upTo) override { return child->getMaxScore(upTo); }
  float refineMaxScore(int32_t upTo) override { return child->refineMaxScore(upTo); }
  ScoreBounds getScoreBounds(int32_t upTo) override { return child->getScoreBounds(upTo); }
  ScoreBounds refineScoreBounds(int32_t upTo) override { return child->refineScoreBounds(upTo); }
  int32_t advanceShallow(int32_t target) override { return child->advanceShallow(target); }
};

// Verifies what the child supplier matches. CreateVerifier makes a verifier in
// the arena for each scorer. Pool-allocated and never destroyed, so it must be
// trivially destructible.
template <typename CreateVerifier>
class VerifiedSupplier final : public Query::ScorerSupplier {
  Query::ScorerSupplier* childSupplier;
  CreateVerifier createVerifier;
  static_assert(std::is_trivially_destructible_v<CreateVerifier>);

  static Query::ScorerShape wrappedShape(const Query::ScorerShape& child) {
    return {
      .matchState = child.matchState,
      .directKind = Query::DirectScorerKind::OTHER,
      .reportedTwoPhase = Query::ReportedTwoPhase::YES,
      .windowFillClause = Query::ClauseShape::NONE,
      .termDisjunctionClause = Query::ClauseShape::NONE,
      .termConjunctionClause = Query::ClauseShape::NONE,
      .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
      .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
      .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
    };
  }

  class Plan final : public Query::ScorerPlan {
    Query::ScorerPlan* childPlan;
    VerifiedSupplier& supplier;

  protected:
    Query::Scorer* buildScorer(MemPool& targetPool) override {
      Query::Scorer* childScorer = childPlan->build(targetPool);
      if (childScorer == nullptr) return nullptr;
      auto* verifier = supplier.createVerifier();
      return targetPool.make<VerifiedScorer>(childScorer, verifier);
    }

  public:
    [[gnu::cold]] bool supportsReset() const noexcept override {
      return childPlan->supportsReset();
    }

    Plan(const Query::PlanContext& planContext, const Query::ScorerShape& shape,
         int64_t cost, Query::ScorerPlan* childPlan, VerifiedSupplier& supplier)
      : Query::ScorerPlan(planContext, shape, cost),
        childPlan(childPlan), supplier(supplier) {}
  };

public:
  VerifiedSupplier(Query::ScorerSupplier* childSupplier,
                   CreateVerifier createVerifier)
    : childSupplier(childSupplier), createVerifier(createVerifier) {}

  int64_t cost() override { return childSupplier->cost(); }

  Query::ScorerShape describeScorer(const Query::PlanContext& buildContext) const override {
    return wrappedShape(childSupplier->describeScorer(buildContext));
  }

  Query::UnresolvedSupplierCause unresolvedScorerCause(
      const Query::PlanContext& buildContext) const override {
    return childSupplier->unresolvedScorerCause(buildContext);
  }

  bool fillExpansionMemo(const Query::PlanContext& buildContext) override {
    return childSupplier->fillExpansionMemo(buildContext);
  }

  Query::ScorerPlan* resolve(MemPool& planPool, const Query::PlanContext& planContext) override {
    Query::ScorerPlan* childPlan = childSupplier->resolve(planPool, planContext);
    assert(childPlan != nullptr);
    return planPool.make<Plan>(planContext, wrappedShape(childPlan->shape()),
                               childPlan->cost(), childPlan, *this);
  }

  Query::PlanContext makePlanContext(const Query::Demand& demand) const override {
    return childSupplier->makePlanContext(demand);
  }
};

} // namespace luxir
