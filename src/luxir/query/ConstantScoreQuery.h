// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <utility>

#include "Query.h"
#include "QueryPrep.h"

namespace luxir {

// Wrapper that preserves a child query's matching docs but assigns the same
// score to each hit. This is also a small example of the compound-query
// prepare contract: create a child Weight, forward needsPrepare(), and wrap
// either the live child Weight or its PreparedWeight at scorer creation time.
class ConstantScoreQuery final : public luxir::Query {
  Query* child;
  ScoreProfile profile;

  static int32_t childFlags(int32_t flags) { return flags & ~NEED_SCORES; }

  // setMinCompetitiveScore is not forwarded to the child: it was built
  // scoreless, so the wrapper owns all score semantics. The exhaustion
  // latch is honored here (unlike leaf constant scorers) because the branch
  // gates a child call, not a leaf's hot decode loop, and ending iteration
  // skips all remaining child work.
  class Scorer final : public Query::ConstantScorer {
    Query::Scorer* child;
    bool exhausted = false;

    void exhaust() override { exhausted = true; }

  public:
    Scorer(Query::Scorer* child, float constantScore)
      : Query::ConstantScorer(constantScore), child(child) {}

    [[gnu::cold]] void prepareMembership() override {
      child->prepareMembership();
    }

    void fillScoredWindowBits(std::span<uint64_t> words,
                              int32_t start, int32_t end) override {
      child->fillScoredWindowBits(words, start, end);
    }

    [[gnu::cold]] void reset() override {
      child->reset();
      exhausted = false;
    }

    int32_t next() override {
      return exhausted ? PostingsReader::END : child->next();
    }

    int32_t advance(int32_t docid) override {
      return exhausted ? PostingsReader::END : child->advance(docid);
    }

    int32_t docId() override {
      return child->docId();
    }

    int32_t advanceApproximationWindow(int32_t min, int32_t max) override {
      return child->advanceApproximationWindow(min, max);
    }

    int32_t advanceWindow(int32_t min, int32_t max) override {
      return child->advanceWindow(min, max);
    }

    void fillWindowBits(std::span<uint64_t> words, int32_t min,
                        int32_t max) override {
      child->fillWindowBits(words, min, max);
    }

    // Matching is exactly the child's, so forward two-phase iteration: a
    // constant_score(range) / constant_score(phrase) clause keeps verifying
    // cheaply in a conjunction instead of forcing its child to iterate fully.
    int32_t approximationNext() override {
      return exhausted ? PostingsReader::END : child->approximationNext();
    }
    int32_t approximationAdvance(int32_t target) override {
      return exhausted ? PostingsReader::END : child->approximationAdvance(target);
    }
    int32_t approximationDocId() override { return child->approximationDocId(); }
    bool matches() override { return child->matches(); }
    float matchCost() override { return child->matchCost(); }
  };

  // Delegates cost to the child supplier and wraps its scorer with the constant
  // score, so a constant_score(...) clause reports the child's real cost to a
  // parent's cost-based planning instead of the default maxDoc.
  class Supplier final : public Query::ScorerSupplier {
    Query::ScorerSupplier* childSupplier;
    float constantScore;
    bool needsScores;

    static Query::PlanContext childContext(Query::PlanContext context) {
      context.membershipConsumption = Query::MembershipConsumption::WINDOWS;
      return context;
    }

    static Query::ScorerShape wrappedShape(
        const Query::ScorerShape& child) {
      return {
        .matchState = child.matchState,
        .directKind = Query::DirectScorerKind::OTHER,
        .reportedTwoPhase = child.reportedTwoPhase,
        .windowFillClause = Query::ClauseShape::NONE,
        .termDisjunctionClause = Query::ClauseShape::NONE,
        .termConjunctionClause = Query::ClauseShape::NONE,
        .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
        .docsOnly = child.docsOnly,
        .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
      };
    }

    class Plan final : public Query::ScorerPlan {
      Query::ScorerPlan* childPlan;
      float constantScore;
      bool needsScores;

    protected:
      Query::Scorer* buildScorer(MemPool& targetPool) override {
        Query::Scorer* childScorer = childPlan->build(targetPool);
        if (childScorer == nullptr) return nullptr;
        return targetPool.make<ConstantScoreQuery::Scorer>(
            childScorer, constantScore);
      }

      DocsOnlyEnum* buildDocsOnlyEnum(MemPool& targetPool) override {
        return childPlan->buildDocsOnly(targetPool);
      }

    public:
      [[gnu::cold]] bool supportsReset() const noexcept override {
        return unscoredResetUse() && !needsScores && childPlan->supportsReset();
      }

      Plan(Supplier& supplier, const Query::PlanContext& planContext,
           const Query::ScorerShape& shape, int64_t cost,
           Query::ScorerPlan* childPlan, float constantScore)
        : Query::ScorerPlan(planContext, shape, cost),
          childPlan(childPlan), constantScore(constantScore),
          needsScores(supplier.needsScores) {}
    };

  public:
    Supplier(Query::ScorerSupplier* childSupplier, float constantScore, bool needsScores)
      : childSupplier(childSupplier), constantScore(constantScore), needsScores(needsScores) {}

    int64_t cost() override { return childSupplier->cost(); }

    MembershipWork membershipWork(int32_t maxDoc) override {
      return childSupplier->membershipWork(maxDoc);
    }

    Query::ScorerShape describeScorer(
        const Query::PlanContext& buildContext) const override {
      return wrappedShape(childSupplier->describeScorer(childContext(buildContext)));
    }

    Query::UnresolvedSupplierCause unresolvedScorerCause(
        const Query::PlanContext& buildContext) const override {
      return childSupplier->unresolvedScorerCause(childContext(buildContext));
    }

    bool fillExpansionMemo(
        const Query::PlanContext& buildContext) override {
      return childSupplier->fillExpansionMemo(childContext(buildContext));
    }

    Query::ScorerPlan* resolve(
        MemPool& planPool,
        const Query::PlanContext& planContext) override {
      Query::ScorerPlan* childPlan =
          childSupplier->resolve(planPool, childContext(planContext));
      assert(childPlan != nullptr);
      return planPool.make<Plan>(
          *this, planContext, wrappedShape(childPlan->shape()),
          childPlan->cost(), childPlan, constantScore);
    }

    Query::PlanContext makePlanContext(
        const Query::Demand& demand) const override {
      return childSupplier->makePlanContext(demand);
    }

    // The child scores nothing, so its windows serve whoever asks only for matches.
    bool childPlansBulk(BulkUse use, const BulkScorerContext& bulkContext) const {
      return bulkContext.requireConstantCount || (!needsScores && isMembershipWindowUse(use));
    }

    BulkPlan planBulk(
        BulkUse use, const BulkScorerContext& bulkContext) override {
      return childPlansBulk(use, bulkContext) ? childSupplier->planBulk(use, bulkContext)
                                              : Query::ScorerSupplier::planBulk(use, bulkContext);
    }

    void recordBulkPlanCommitment(
        BulkUse use, const BulkScorerContext& bulkContext,
        const BulkPlan& plan) override {
      if (childPlansBulk(use, bulkContext)) childSupplier->recordBulkPlanCommitment(use, bulkContext, plan);
    }

    BulkScorer* buildBulk(
        MemPool& targetPool, const BulkPlan& plan) override {
      return childSupplier->buildBulk(targetPool, plan);
    }
  };

public:
  ConstantScoreQuery(Query* child, float constantScore = 1.0f)
    : ConstantScoreQuery(child, ScoreProfile::explicitUniform(constantScore)) {}

  ConstantScoreQuery(Query* child, ScoreProfile profile)
    : Query(QueryKind::CONSTANT_SCORE), child(child),
      profile(profile) {
    assert(profile.kind != ScoreProfile::Kind::VARIABLE);
  }

  bool recoverableAsPredicate() const noexcept override {
    return child->recoverableAsPredicate();
  }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const ConstantScoreQuery&>(other);
    return profile.kind == rhs.profile.kind
        && std::bit_cast<uint32_t>(profile.value)
            == std::bit_cast<uint32_t>(rhs.profile.value)
        && child->equals(*rhs.child);
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(
        Query::hashImpl(), std::bit_cast<uint32_t>(profile.value));
    value = mixHash(value, (uint8_t) profile.kind);
    return mixHash(value, child->hash());
  }

  Query* getChild() const { return child; }
  float getConstantScore() const { return profile.value; }
  ScoreProfile getScoreProfile() const { return profile; }
  std::optional<ValueEnvelope> requiredValueEnvelope(
      std::string_view field) const override {
    return child->requiredValueEnvelope(field);
  }

  MatchState mayMatch(const CatalogSummaryView& view) const override {
    return child->mayMatch(view);
  }
  void validateLogicalImpl(
      PlanningContext& context, float multiplier = 1.0f) const override {
    if (!std::isfinite(profile.value)) {
      throw std::runtime_error("constant score must be finite");
    }
    checkedBoostProduct(multiplier, profile.value);
    child->validateLogical(context, 1.0f);
  }
  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    return child->appendFilterKey(out, ctx);
  }
  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;

  Weight* createWeight(Context& context, int32_t flags,
                       float multiplier = 1.0f) override;

  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;

  class Weight final : public Query::Weight {
    Query::Weight* childWeight = nullptr;
    float constantScore;

    class Prepared final : public Query::Weight::PreparedWeight {
      QueryPrep::PreparedSource child;
      float constantScore;
      bool needsScores;

    public:
      Prepared(QueryPrep::PreparedSource&& child, float constantScore, bool needsScores)
        : child(std::move(child)), constantScore(constantScore), needsScores(needsScores) {}

      Query::Scorer* createScorerImpl(MemPool& targetPool, IndexReader::Segment& segment) override {
        auto* childScorer = QueryPrep::createScorer(targetPool, segment, child.segmentSource());
        if (childScorer == nullptr) return nullptr;
        return targetPool.make<ConstantScoreQuery::Scorer>(childScorer, constantScore);
      }

      Query::ScorerSupplier* scorerSupplierImpl(
          MemPool& targetPool, IndexReader::Segment& segment,
          Query::SupplierExecutionMode executionMode) override {
        auto* childSupplier = child.segmentSource().scorerSupplier(
            targetPool, segment, executionMode);
        if (childSupplier == nullptr) return nullptr;
        return targetPool.make<ConstantScoreQuery::Supplier>(
            childSupplier, constantScore, needsScores);
      }

      void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
        child.releaseSegmentState(segment);
      }

      size_t retainedBytes() const noexcept override {
        return sizeof(*this) + (child.prepared ? child.prepared->retainedBytes() : 0);
      }

      bool outputIsSubsetOfDomain() const noexcept override {
        return child.prepared != nullptr && child.prepared->outputIsSubsetOfDomain();
      }

      PreparedDomainDependence domainDependence() const noexcept override {
        return child.domainDependence;
      }
    };

  public:
    Weight(Context& context, ConstantScoreQuery& query, int32_t flags, float multiplier)
      : Query::Weight(context, query, flags),
        constantScore(constantWhenScored(flags, multiplier, query.getConstantScore())) {
      // The child constrains matches; this wrapper replaces its score.
      childWeight = context.buildForwardedChildWeight(query, *query.child, childFlags(flags), 1.0f);
      // The wrapper is constant-scoring; prepare still follows the child.
      traits |= IS_CONSTANT_SCORING
          | (childWeight->getFlags() & (NEEDS_PREPARE | CONSUMES_DOMAIN | OBSERVED_FILTER_CACHE));
    }

    std::optional<float> constantContribution() const override {
      return constantScore;
    }

    std::unique_ptr<Query::Weight::PreparedWeight> prepareImpl(Query::Weight::PrepareContext& ctx) override {
      QueryPrep::PreparedSource source;
      source.weight = childWeight;
      if (childWeight->needsPrepare()) {
        source.setPrepared(childWeight->prepare(ctx));
      }
      return std::make_unique<Prepared>(std::move(source), constantScore, needsScores());
    }

    Query::Scorer* createScorerImpl(MemPool& targetPool, IndexReader::Segment& segment) override {
      auto* childScorer = QueryPrep::createScorer(targetPool, segment, *childWeight);
      if (childScorer == nullptr) return nullptr;
      return targetPool.make<ConstantScoreQuery::Scorer>(childScorer, constantScore);
    }

    Query::ScorerSupplier* scorerSupplierImpl(
        MemPool& targetPool, IndexReader::Segment& segment,
        Query::SupplierExecutionMode executionMode) override {
      auto* childSupplier = childWeight->scorerSupplier(
          targetPool, segment, executionMode);
      if (childSupplier == nullptr) return nullptr;
      return targetPool.make<ConstantScoreQuery::Supplier>(
          childSupplier, constantScore, needsScores());
    }

    void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
      childWeight->releaseSegmentState(segment);
    }

    bool canShareSegment(IndexReader::Segment& segment) const noexcept override {
      return childWeight->canShareSegment(segment);
    }

    bool shareSegment(IndexReader::Segment& segment) noexcept override {
      return childWeight->shareSegment(segment);
    }

    void unshareSegment(IndexReader::Segment& segment) noexcept override {
      childWeight->unshareSegment(segment);
    }

    bool hasReleasableSegmentState() const noexcept override {
      return childWeight->hasReleasableSegmentState();
    }

    CountShortcut countShortcutImpl(
        IndexReader::Segment& segment, DocSet* domain) override {
      return childWeight->countShortcut(segment, domain);
    }

  };
};

} // namespace luxir
