// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <utility>

#include "BoostQuery.h"
#include "QueryPrep.h"

namespace luxir {

// Debug/testing wrapper that forces a child query through prepare() without
// changing its matches or scores.
class ForcePrepareQuery final : public luxir::Query {
  Query* child;

public:
  static inline std::atomic<int64_t> prepareCallsForTests{0};

  explicit ForcePrepareQuery(Query* child)
    : Query(QueryKind::FORCE_PREPARE), child(child) {}

  bool recoverableAsPredicate() const noexcept override {
    return child->recoverableAsPredicate();
  }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const ForcePrepareQuery&>(other);
    return sameScoringClause(child, rhs.child);
  }

  uint64_t hashImpl() const override {
    return mixHash(Query::hashImpl(), scoringClauseHash(child));
  }

  Query* getChild() const { return child; }

  void validateLogicalImpl(
      PlanningContext& context, float multiplier = 1.0f) const override {
    child->validateLogical(context, multiplier);
    context.requirePreparation();
  }

  std::optional<ValueEnvelope> requiredValueEnvelope(
      std::string_view field) const override {
    return child->requiredValueEnvelope(field);
  }

  MatchState mayMatch(const CatalogSummaryView& view) const override {
    return child->mayMatch(view);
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

    class Prepared final : public Query::Weight::PreparedWeight {
      QueryPrep::PreparedSource child;

    public:
      explicit Prepared(QueryPrep::PreparedSource&& child) : child(std::move(child)) {}

      Query::Scorer* createScorerImpl(MemPool& targetPool, IndexReader::Segment& segment) override {
        return QueryPrep::createScorer(targetPool, segment, child.segmentSource());
      }

      // Pass-through: matches and scores are the child's, so its supplier is too
      // (cost and get both delegate, no wrapping).
      Query::ScorerSupplier* scorerSupplierImpl(
          MemPool& targetPool, IndexReader::Segment& segment,
          Query::SupplierExecutionMode executionMode) override {
        return child.segmentSource().scorerSupplier(
            targetPool, segment, executionMode);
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
    Weight(Context& context, ForcePrepareQuery& query, int32_t flags, float multiplier)
      : Query::Weight(context, query, flags) {
      childWeight = context.buildForwardedChildWeight(query, *query.child, flags, multiplier);
      // Forces prepare; scoring behavior is otherwise the child's.
      traits |= NEEDS_PREPARE
          | (childWeight->getFlags() & (IS_CONSTANT_SCORING | CONSUMES_DOMAIN));
    }

    std::unique_ptr<Query::Weight::PreparedWeight> prepareImpl(Query::Weight::PrepareContext& ctx) override {
      prepareCallsForTests.fetch_add(1, std::memory_order_relaxed);
      QueryPrep::PreparedSource source;
      source.weight = childWeight;
      if (childWeight->needsPrepare()) {
        source.setPrepared(childWeight->prepare(ctx));
      }
      return std::make_unique<Prepared>(std::move(source));
    }

    Query::Scorer* createScorerImpl(MemPool& targetPool, IndexReader::Segment& segment) override {
      return QueryPrep::createScorer(targetPool, segment, *childWeight);
    }

    Query::ScorerSupplier* scorerSupplierImpl(
        MemPool& targetPool, IndexReader::Segment& segment,
        Query::SupplierExecutionMode executionMode) override {
      return childWeight->scorerSupplier(
          targetPool, segment, executionMode);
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
