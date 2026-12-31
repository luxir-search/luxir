// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "LongValuePattern.h"
#include "Query.h"
#include "QueryPrep.h"
#include "luxir/util/automaton/ByteDfa.h"

namespace luxir {

// The candidates whose stored values match a pattern. Constant score, taken
// from the candidates.
class SourceVerifiedQuery final : public Query {
  Query* candidates;
  const LongValuePattern& values;
  automaton::ByteDfaView dfa;

public:
  SourceVerifiedQuery(Query* candidates, const LongValuePattern& values, automaton::ByteDfaView dfa)
    : Query(QueryKind::SOURCE_VERIFIED), candidates(candidates), values(values), dfa(dfa) {}

  Query* getCandidates() const { return candidates; }
  bool recoverableAsPredicate() const noexcept override { return true; }

  // The candidates name the field and the pattern.
  bool equalsSameKind(const Query& other) const override {
    return candidates->equals(*static_cast<const SourceVerifiedQuery&>(other).candidates);
  }

  uint64_t hashImpl() const override { return mixHash(Query::hashImpl(), candidates->hash()); }

  MatchState mayMatch(const CatalogSummaryView& view) const override { return candidates->mayMatch(view); }

  void validateLogicalImpl(PlanningContext& context, float multiplier) const override {
    candidates->validateLogical(context, multiplier);
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out, const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    return candidates->appendFilterKey(out, ctx);
  }

  void declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                    float multiplier) const override;

  Weight* createWeight(Context& context, int32_t flags, float multiplier = 1.0f) override;

  class Weight final : public Query::Weight {
    SourceVerifiedQuery& query;
    Query::Weight* candidates;
    google::protobuf::Arena& arena;

  public:
    Weight(Context& context, SourceVerifiedQuery& query, int32_t flags, float multiplier)
      : Query::Weight(context, query, flags), query(query),
        candidates(context.buildChildWeight(query, *query.candidates, flags, multiplier)),
        arena(context.arena()) {
      assert(!candidates->needsPrepare());
      traits |= IS_CONSTANT_SCORING;
    }

    Query::ScorerSupplier* scorerSupplierImpl(MemPool& targetPool, IndexReader::Segment& segment,
                                              Query::SupplierExecutionMode executionMode) override;

    Query::Scorer* createScorerImpl(MemPool& targetPool, IndexReader::Segment& segment) override {
      auto* supplier = scorerSupplier(targetPool, segment);
      if (supplier == nullptr) return nullptr;
      auto planContext = supplier->makePlanContext(Query::Demand{});
      return supplier->resolve(targetPool, planContext)->build(targetPool);
    }
  };
};

} // namespace luxir
