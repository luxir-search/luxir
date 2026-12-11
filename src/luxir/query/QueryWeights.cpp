// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// createWeight (createFilteredEnum for MultiTermQuery subclasses) for the
// queries without a .cpp of their own. Each is its class's key function; see
// docs/dev/codebase-map.md.

#include <set>

#include "luxir/query/AllQuery.h"
#include "luxir/query/AutomatonQuery.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/BoostQuery.h"
#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/ToParentQuery.h"
#include "luxir/query/ExistsQuery.h"
#include "luxir/query/DisMaxQuery.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/FuzzyQuery.h"
#include "luxir/query/GeoBoxQuery.h"
#include "luxir/query/GeoDistanceQuery.h"
#include "luxir/query/GeoPolygonQuery.h"
#include "luxir/query/MatchNoDocsQuery.h"
#include "luxir/query/MinScoreQuery.h"
#include "luxir/query/MultiTermQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/RangeFieldQuery.h"
#include "luxir/query/RescoreQuery.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/query/SparseQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/query/TermRangeQuery.h"

namespace luxir {

#ifndef NDEBUG
void Query::Weight::assertLogicalDomainConsumption() const {
  assert(luxir::logicalConsumesDomain(owner)
      && "Weight consumes a domain absent from its logical query");
}
#endif

AllQuery::Weight* AllQuery::createWeight(Context& context, int32_t flags,
                                         float multiplier) {
  AllQuery::Weight* weight = context.pool.make<AllQuery::Weight>(
      context, *this, flags, constantWhenScored(flags, multiplier));
  return weight;
}

FilteredTermsEnum* AutomatonQuery::createFilteredEnum(MemPool& pool, TermsEnum& te) {
  switch (classification) {
    case automaton::ByteDfaKind::SINGLE:
      return pool.make<ExactTermTermsEnum>(te, exactOrPrefix);
    case automaton::ByteDfaKind::PREFIX:
    case automaton::ByteDfaKind::ALL:
      return pool.make<PrefixTermsEnum>(te, exactOrPrefix);
    case automaton::ByteDfaKind::NORMAL:
      return pool.make<DfaIntersectEnum>(pool, te, dfa, scanPlan);
    case automaton::ByteDfaKind::NONE:
      assert(false);
  }
  return nullptr;
}

Query::Weight* AutomatonQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  if (!hasScoredRewrite()) {
    return MultiTermQuery::createWeight(context, flags, multiplier);
  }
  // A scored weight rewrites to the union of indexed case variants. Unscored
  // weights of the same query match that union as a constant-score filter once
  // it exists, so the variant scan is charged to the request's budget once;
  // before it, they take the multi-term filter form. The parser builds a
  // query's scored weight before its count weight, so in a ranked request the
  // rewrite exists by then.
  Query*& rewritten = MultiTermQuery::Weight::sharedRewrite(context, *this);
  if ((flags & NEED_SCORES) == 0) {
    if (rewritten == nullptr) return MultiTermQuery::createWeight(context, flags, multiplier);
    auto* filter = context.pool.make<ConstantScoreQuery>(rewritten);
    filter->markPlannerGenerated();
    return context.buildChildWeight(*this, *filter, flags, multiplier);
  }
  if (rewritten == nullptr) rewritten = rewriteCaseVariants(context);
#ifndef NDEBUG
  if (context.logicalValidationActive()) {
    rewritten->validateLogical(context.planningContext(), multiplier);
  }
#endif
  return context.buildChildWeight(*this, *rewritten, flags, multiplier);
}

Query* AutomatonQuery::rewriteCaseVariants(Context& context) {
  // Discover the union across segments before computing shared synonym stats.
  // Unlike fuzzy, case matching promises every alternate, so an operator limit
  // rejects rather than truncates, as this query's filter form does.
  MultiTermBudget& budget = context.multiTermBudget();
  RequestMemResource variantMemory(
      context.planningContext().memoryTracker, field, "multi-term selection");
  std::pmr::set<std::pmr::string> variants(&variantMemory);
  if (auto* fieldInfo = context.getCachedFieldInfo(field)) {
    for (auto& segment : context.topReader.segments()) {
      const auto* segInfo = fieldInfo->segInfos.at(segment);
      if (segInfo == nullptr) continue;
      MemPool scratch;
      TermsEnum te(scratch, segment.postingsReader(), *segInfo);
      auto* filtered = createFilteredEnum(scratch, te);
      filtered->setAllowance(budget.scanAllowance());
      int32_t segmentVariants = 0;
      int64_t segmentPostings = 0;
      while (filtered->next()) {
        if (++segmentVariants > budget.maxExpansions()) {
          budget.throwTooManyExpansions(describe());
        }
        segmentPostings += filtered->terms().docFreq();
        variants.emplace(filtered->termView());
      }
      if (filtered->stoppedAtVisitLimit()) budget.throwTermsExamined(describe());
      if (!budget.chargePostings(segmentPostings)) budget.throwPostings(describe());
    }
  }

  Query* rewritten;
  if (variants.empty()) {
    rewritten = context.pool.make<MatchNoDocsQuery>();
  } else {
    // MATCH patterns are escaped literals. Recover the analyzed/normalized
    // token, without normalizing again, to prefer its own case slightly.
    std::string exactTerm;
    exactTerm.reserve(pattern.size());
    for (size_t p = 0; p < pattern.size(); p++) {
      if (pattern[p] == '\\') p++;
      assert(p < pattern.size());
      exactTerm.push_back(pattern[p]);
    }
    auto terms = context.pool.make_span<CombinedFieldQuery::Term>(variants.size());
    size_t i = 0;
    for (const auto& variant : variants) {
      char* copy = context.pool.alloc(variant.size());
      memcpy(copy, variant.data(), variant.size());
      terms[i++] = {0, std::string_view(copy, variant.size()),
                    std::string_view(variant) == exactTerm ? 1.0f : CASE_ALTERNATE_WEIGHT};
    }
    auto fields = context.pool.make_span<std::string_view>(1);
    auto weights = context.pool.make_span<float>(1);
    fields[0] = field;
    weights[0] = 1.0f;
    rewritten = context.pool.make<CombinedFieldQuery>(fields, weights, terms);
  }
  return rewritten;
}

Query::Weight* BoostQuery::createWeight(Context& context, int32_t flags,
                                        float multiplier) {
  return context.buildForwardedChildWeight(*this, *child, flags, multiplier * boost);
}

Query::Weight* ConstantScoreQuery::createWeight(Context& context, int32_t flags,
                                                float multiplier) {
  return context.pool.make<ConstantScoreQuery::Weight>(context, *this, flags,
                                                       multiplier);
}

std::optional<float> ToParentQuery::uniformScore(Query& query, float multiplier) {
  switch (query.getKind()) {
    case QueryKind::BOOST: {
      auto& boost = (BoostQuery&)query;
      return uniformScore(*boost.getChild(), checkedBoostProduct(multiplier, boost.getBoost()));
    }
    case QueryKind::FORCE_PREPARE:
      return uniformScore(*((ForcePrepareQuery&)query).getChild(), multiplier);
    case QueryKind::TO_PARENT: {
      auto& join = (ToParentQuery&)query;
      if (join.reduction.kind == RowReduction::NONE) return 0.0f;
      if (join.reduction.kind == RowReduction::SUM) return std::nullopt;
      auto child = uniformScore(*join.child);
      return child ? std::optional<float>(*child * multiplier) : std::nullopt;
    }
    case QueryKind::AUTOMATON:
      // Literal case-insensitive matches rewrite to scored alternatives.
      if (((AutomatonQuery&)query).hasScoredRewrite()) return std::nullopt;
      break;
    case QueryKind::BOOLEAN:
    case QueryKind::RESCORE:
      // Compiled addition order and expression conversion determine the
      // rounded result. Quote it from the built scorer, not the tree.
      return std::nullopt;
    default:
      break;
  }
  auto profile = luxir::scoreProfile(query);
  return profile.kind == ScoreProfile::Kind::VARIABLE ? std::nullopt
      : std::optional<float>(multiplier * profile.value);

}

Query::Weight* ToParentQuery::createWeight(Context& context, int32_t flags, float multiplier) {
  return context.pool.make<ToParentQuery::Weight>(context, *this, flags, multiplier);
}

ExistsQuery::Weight* ExistsQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  return context.pool.make<ExistsQuery::Weight>(
      context, *this, flags, Query::constantWhenScored(flags, multiplier));
}

Query::Weight* ForcePrepareQuery::createWeight(Context& context, int32_t flags,
                                               float multiplier) {
  return context.pool.make<ForcePrepareQuery::Weight>(context, *this, flags,
                                                      multiplier);
}

Query* FuzzyQuery::rewriteToDisjunction(Context& context) const {
  CachedFieldInfo* cachedFieldInfo = context.getCachedFieldInfo(getField());
  if (cachedFieldInfo == nullptr) return context.pool.make<MatchNoDocsQuery>();

  MemPool scratch;
  auto candidates = collectCandidates(context, scratch, *cachedFieldInfo);
  truncateCandidates(candidates);
  if (candidates.empty()) return context.pool.make<MatchNoDocsQuery>();

  Similarity::TermStats blendedStats = {};
  for (const ExpansionCandidate& candidate : candidates) {
    blendedStats.docFreq = std::max(
        blendedStats.docFreq, candidate.termStats.docFreq);
    blendedStats.totalTermFreq = std::max(
        blendedStats.totalTermFreq, candidate.termStats.totalTermFreq);
  }

  auto* clauses = context.pool.make_arr<Query*>(candidates.size());
  for (size_t i = 0; i < candidates.size(); i++) {
    const ExpansionCandidate& candidate = candidates[i];
    std::string_view termCopy = copyTerm(context.pool, candidate.term);
    clauses[i] = context.pool.make<TermQuery>(
        getField(), termCopy, blendedStats, getBoost() * candidate.damp);
  }

  return context.pool.make<BooleanQuery>(
      std::span<Query*>{}, std::span<Query*>(clauses, candidates.size()),
      std::span<Query*>{}, std::span<Query*>{});
}

Query& CombinedFieldQuery::membershipQuery(PlanningContext& planning) const {
  // Unscored: the same match set as a disjunction of the per-field terms,
  // which keeps the term planner's docs-only and window-fill routes.
  Query* query;
  if (terms.size() == 1) {
    query = planning.pool.make<TermQuery>(fields[terms[0].field], terms[0].text);
  } else {
    auto clauses = planning.pool.make_span<Query*>(terms.size());
    for (size_t i = 0; i < terms.size(); i++) {
      clauses[i] = planning.pool.make<TermQuery>(fields[terms[i].field], terms[i].text);
    }
    query = planning.pool.make<BooleanQuery>(
        std::span<Query*>{}, clauses, std::span<Query*>{}, std::span<Query*>{});
  }
#ifndef NDEBUG
  if (planning.logicalValidationActive()) query->validateLogical(planning);
#endif
  return *query;
}

Query::Weight* CombinedFieldQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  if (flags & NEED_SCORES) {
    return context.pool.make<CombinedFieldQuery::Weight>(context, *this, flags, multiplier);
  }
  return context.buildChildWeight(*this, membershipQuery(context.planningContext()), flags, multiplier,
                                  {ReadEdge::Role::EQUIVALENT});
}

Query& FuzzyQuery::logicalRewrite(Context& context) const {
  // The kept terms do not depend on flags, so every weight the request builds
  // for this query (ranking, count, domain) reuses one dictionary scan.
  struct Rewrite {
    Query* query;
  };
  Query* rewritten = context.getOrCreateLogicalPlan<Rewrite>(*this, [&]() {
    return context.pool.make<Rewrite>(rewriteToDisjunction(context));
  }).query;
  return *rewritten;
}

Query::Weight* FuzzyQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  Query* rewritten = &logicalRewrite(context);
#ifndef NDEBUG
  if (context.logicalValidationActive()) {
    rewritten->validateLogical(context.planningContext(), multiplier);
  }
#endif
  return context.buildChildWeight(*this, *rewritten, flags, multiplier);
}

Query::Weight* GeoBoxQuery::createWeight(Context& context, int32_t flags,
                                         float multiplier) {
  float score = constantWhenScored(flags, multiplier);
  return context.pool.make<Weight>(context, *this, flags, score);
}

Query::Weight* GeoDistanceQuery::createWeight(Context& context, int32_t flags,
                                              float multiplier) {
  float score = constantWhenScored(flags, multiplier);
  return context.pool.make<Weight>(context, *this, flags, score);
}

Query::Weight* RangeFieldQuery::createWeight(Context& context, int32_t flags,
                                             float multiplier) {
  float score = constantWhenScored(flags, multiplier);
  return context.pool.make<Weight>(context, *this, flags, score);
}

Query::Weight* GeoPolygonQuery::createWeight(Context& context, int32_t flags,
                                             float multiplier) {
  float score = constantWhenScored(flags, multiplier);
  return context.pool.make<Weight>(context, *this, flags, score);
}

Query::Weight* MatchNoDocsQuery::createWeight(Context& context, int32_t flags,
                                              float multiplier) {
  unused(multiplier);
  return context.pool.make<MatchNoDocsQuery::Weight>(context, *this, flags);
}

Query::Weight* MinScoreQuery::createWeight(Context& context, int32_t flags,
                                           float multiplier) {
  return context.pool.make<MinScoreQuery::Weight>(context, *this, flags,
                                                  multiplier);
}

Query::Weight* MultiTermQuery::createWeight(Context& context, int32_t flags,
                                            float multiplier) {
  return context.pool.make<MultiTermQuery::Weight>(context, *this, flags, multiplier);
}

Query::Weight* NumericPredicateQuery::createWeight(Context& context, int32_t flags,
                                                   float multiplier) {
  float score = constantWhenScored(flags, multiplier);
  return context.pool.make<Weight>(context, *this, flags, score);
}

Query::Weight* PhraseQuery::createWeight(Context& context, int32_t flags,
                                         float multiplier) {
  return context.pool.make<PhraseQuery::Weight>(context, *this, flags, multiplier);
}

FilteredTermsEnum* PrefixQuery::createFilteredEnum(MemPool& pool, TermsEnum& te) {
  return pool.make<PrefixTermsEnum>(te, prefix);
}

Query::Weight* RescoreQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  return context.pool.make<RescoreQuery::Weight>(
      context, *this, flags, multiplier);
}


FilteredTermsEnum* TermInSetQuery::createFilteredEnum(MemPool& pool,
                                                      TermsEnum& te) {
  return pool.make<ExplicitTermsEnum>(te, terms);
}

Query::Weight* TermQuery::createWeight(Context& context, int32_t flags,
                                       float multiplier) {
  return context.pool.make<TermQuery::Weight>(context, *this, flags, multiplier);
}

BulkScorer* TermQuery::Weight::Supplier::buildBulk(
    MemPool& targetPool, const BulkPlan& plan) {
  using DirectTermScorer = TermQuery::Scorer;
  assert(plan.available == BulkAnswer::YES);
  assert(!plan.hasConstantCount());
  auto* scorer = dynamic_cast<DirectTermScorer*>(
      weight.createScorer(targetPool, segment));
  if (scorer == nullptr) {
    return nullptr;
  }
  return targetPool.make<TermQuery::TermBulkScorer>(targetPool, scorer, segment.maxDoc());
}

FilteredTermsEnum* TermRangeQuery::createFilteredEnum(MemPool& pool, TermsEnum& te) {
  return pool.make<RangeTermsEnum>(te, lower, includeLower, upper, includeUpper);
}

void TermQuery::visitImpl(QueryVisitor& visitor, Context&, float multiplier) const {
  visitor.term(field, term, checkedBoostProduct(multiplier, boost));
}

void PhraseQuery::visitImpl(QueryVisitor& visitor, Context&, float boost) const {
  visitor.phrase(field, terms, positions, slop, boost);
}

void BooleanQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  auto visitClauses = [&](std::span<Query*> clauses, QueryVisitor::Occur occur, float multiplier) {
    if (clauses.empty()) return;
    if (auto* childVisitor = visitor.sub(occur, *this)) {
      for (const auto* clause : clauses) clause->visit(*childVisitor, context, multiplier);
    }
  };
  visitClauses(mandatory, QueryVisitor::Occur::MUST, boost);
  visitClauses(optional, QueryVisitor::Occur::SHOULD, boost);
  visitClauses(filter, QueryVisitor::Occur::FILTER, 1.0f);
  visitClauses(prohibited, QueryVisitor::Occur::MUST_NOT, 1.0f);
}

void BoostQuery::visitImpl(QueryVisitor& visitor, Context& context, float multiplier) const {
  child->visit(visitor, context, checkedBoostProduct(multiplier, boost));
}

void ConstantScoreQuery::visitImpl(QueryVisitor& visitor, Context& context, float) const {
  if (auto* childVisitor = visitor.sub(QueryVisitor::Occur::FILTER, *this)) {
    child->visit(*childVisitor, context, 1.0f);
  }
}

void DisMaxQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  if (auto* childVisitor = visitor.sub(QueryVisitor::Occur::SHOULD, *this)) {
    for (const auto* disjunct : disjuncts) disjunct->visit(*childVisitor, context, boost);
  }
}

void ForcePrepareQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  child->visit(visitor, context, boost);
}

void RescoreQuery::visitImpl(QueryVisitor& visitor, Context& context, float) const {
  // The value expression can transform scores arbitrarily. Report the matching
  // child's terms with its own scoring multiplier, as used by execution.
  child->visit(visitor, context, 1.0f);
}

void MinScoreQuery::visitImpl(QueryVisitor& visitor, Context& context, float) const {
  child->visit(visitor, context, 1.0f);
}

void CombinedFieldQuery::visitImpl(QueryVisitor& visitor, Context&, float boost) const {
  for (const auto& term : terms) {
    visitor.term(fields[term.field], term.text,
        checkedBoostProduct(boost, weights[term.field] * term.weight));
  }
}

void FuzzyQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  logicalRewrite(context).visit(visitor, context, boost);
}

void AutomatonQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  // Show the representation execution uses. Inspection must not cause an
  // unscored multi-term filter to switch to the scored case-variant rewrite.
  if (automatonKind == Kind::MATCH && caseInsensitive) {
    if (const auto* rewritten = MultiTermQuery::Weight::sharedRewrite(context, *this)) {
      rewritten->visit(visitor, context, boost);
      return;
    }
  }
  visitor.leaf(*this);
}

void TermInSetQuery::visitImpl(QueryVisitor& visitor, Context&, float boost) const {
  for (auto term : terms) visitor.term(field, term, boost);
}

// ALL and NONE have a complete, empty term picture.
void AllQuery::visitImpl(QueryVisitor&, Context&, float) const {}
void MatchNoDocsQuery::visitImpl(QueryVisitor&, Context&, float) const {}

Query::Weight* SparseTermQuery::createWeight(Context& context, int32_t flags,
                                             float multiplier) {
  return context.pool.make<SparseTermQuery::Weight>(context, *this, flags, multiplier);
}

Query::Scorer* SparseTermQuery::Weight::createScorerImpl(
    MemPool& targetPool, IndexReader::Segment& segment) {
  if (cachedTermInfo == nullptr) return nullptr;
  DocsFreqEnum* docsEnum = cachedTermInfo->useDocsEnum<DocsEnumTier::FREQS>(
      targetPool, segment);
  if (docsEnum == nullptr) return nullptr;

  if ((inputFlags & NEED_SCORES) == 0) {
    return targetPool.make<SparseTermQuery::Scorer>(*docsEnum, 0.0f);
  }
  return targetPool.make<SparseTermQuery::Scorer>(targetPool, *docsEnum, boost);
}

} // namespace luxir
