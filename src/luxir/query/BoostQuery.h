// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include <cmath>
#include <stdexcept>

#include "Query.h"
#include "TermQuery.h"

namespace luxir {

// Query-tree-only score multiplier. Weight creation folds the factor into
// scoring leaves, so there is deliberately no BoostQuery execution object.
class BoostQuery final : public Query {
  Query* child;
  float boost;

public:
  BoostQuery(Query* child, float boost)
    : Query(QueryKind::BOOST), child(child), boost(boost) {
    if (!std::isfinite(boost) || boost < 0.0f) {
      throw std::invalid_argument("query boost must be finite and non-negative");
    }
  }

  bool recoverableAsPredicate() const noexcept override {
    return child->recoverableAsPredicate();
  }

  bool prefersExternalFiltersForTally() const noexcept override {
    return boost > 0.0f && child->prefersExternalFiltersForTally();
  }

  Query* takeFilters(MemPool& pool, std::span<Query*> filter, std::span<Query*> prohibited) const override {
    Query* filtered = child->takeFilters(pool, filter, prohibited);
    if (filtered == nullptr) return nullptr;
    auto* query = pool.make<BoostQuery>(filtered, boost);
    query->markPlannerGenerated();
    return query;
  }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const BoostQuery&>(other);
    return sameScoringClause(this, &rhs);
  }

  uint64_t hashImpl() const override {
    return mixHash(Query::hashImpl(), scoringClauseHash(this));
  }

  Query* getChild() const { return child; }
  bool hasPositionalPrices() const noexcept override { return child->hasPositionalPrices(); }
  float getBoost() const { return boost; }

  std::optional<ValueEnvelope> requiredValueEnvelope(
      std::string_view field) const override {
    return child->requiredValueEnvelope(field);
  }

  MatchState mayMatch(const CatalogSummaryView& view) const override {
    return child->mayMatch(view);
  }

  void validateLogicalImpl(
      PlanningContext& context, float multiplier = 1.0f) const override {
    child->validateLogical(
        context, checkedBoostProduct(multiplier, boost));
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    return child->appendFilterKey(out, ctx);
  }

  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;

  Query::Weight* createWeight(Context& context, int32_t flags,
                              float multiplier = 1.0f) override;

  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;
};

inline const Query* peelBoost(const Query* query, float& boost) {
  if (query->getKind() == QueryKind::BOOST) {
    const auto* boostQuery = static_cast<const BoostQuery*>(query);
    boost = Query::checkedBoostProduct(boost, boostQuery->getBoost());
    return peelBoost(boostQuery->getChild(), boost);
  }
  if (query->getKind() == QueryKind::TERM) {
    const auto* termQuery = static_cast<const TermQuery*>(query);
    boost = Query::checkedBoostProduct(boost, termQuery->getBoost());
  }
  return query;
}

// The peeled core of a mutable clause stays mutable: merged clauses are
// rebuilt around it.
inline Query* peelBoost(Query* query, float& boost) {
  return const_cast<Query*>(peelBoost(static_cast<const Query*>(query), boost));
}

inline bool sameScoringClause(const Query* a, const Query* b) {
  float aBoost = 1.0f;
  float bBoost = 1.0f;
  const Query* aCore = peelBoost(a, aBoost);
  const Query* bCore = peelBoost(b, bBoost);
  return std::bit_cast<uint32_t>(aBoost) == std::bit_cast<uint32_t>(bBoost)
      && aCore->equals(*bCore);
}

inline uint64_t scoringClauseHash(const Query* query) {
  float boost = 1.0f;
  const Query* core = peelBoost(query, boost);
  uint32_t bits = std::bit_cast<uint32_t>(boost);
  return Hash::hash(&bits, sizeof(bits), core->hash());
}

} // namespace luxir
