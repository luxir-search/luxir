// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/TypoQuery.h"

namespace luxir {

namespace {
using WeightRole = Query::ReadEdge::Role;

template <class F>
void forEachFilterSource(std::span<ParsedFilter> filters, F&& visit) {
  for (const auto& filter : filters) {
    for (size_t i = 0; i < filter.sourceCount(); i++) visit(*filter.source(i));
  }
}

// Adds a required query to a conjunction that constrains one numeric range at
// most, kept in `sole`; false when it adds any other constraint.
bool addToSoleRange(const Query& query, const NumericPredicateQuery*& sole) {
  if (exactDomainIdentity(query)) return true;
  switch (query.getKind()) {
    case QueryKind::BOOST:
      return addToSoleRange(*static_cast<const BoostQuery&>(query).getChild(), sole);
    case QueryKind::CONSTANT_SCORE:
      return addToSoleRange(*static_cast<const ConstantScoreQuery&>(query).getChild(), sole);
    case QueryKind::BOOLEAN:
      return static_cast<const BooleanQuery&>(query).shapeEveryRequiredClause(
          [&](const Query& clause) { return addToSoleRange(clause, sole); });
    case QueryKind::NUMERIC_PREDICATE: {
      const auto& range = static_cast<const NumericPredicateQuery&>(query);
      if (sole || range.hasMultipleIntervals() || range.forcedArm || range.getHi() < range.getLo()) return false;
      sole = &range;
      return true;
    }
    default:
      return false;
  }
}

// Whether a required query constrains nothing but the values of `field`, each
// clause to one range; their intersection narrows `range`. It is the docs'
// constraint only where a doc holds at most one value.
bool constrainsOnlyRangesOf(const Query& query, std::string_view field,
                            std::optional<Query::ValueEnvelope>& range) {
  if (exactDomainIdentity(query)) return true;
  switch (query.getKind()) {
    case QueryKind::BOOST:
      return constrainsOnlyRangesOf(*static_cast<const BoostQuery&>(query).getChild(), field, range);
    case QueryKind::CONSTANT_SCORE:
      return constrainsOnlyRangesOf(*static_cast<const ConstantScoreQuery&>(query).getChild(), field, range);
    case QueryKind::BOOLEAN:
      return static_cast<const BooleanQuery&>(query).shapeEveryRequiredClause(
          [&](const Query& clause) { return constrainsOnlyRangesOf(clause, field, range); });
    case QueryKind::NUMERIC_PREDICATE: {
      const auto& clause = static_cast<const NumericPredicateQuery&>(query);
      if (clause.getField() != field || clause.hasMultipleIntervals() || clause.forcedArm) return false;
      Query::ValueEnvelope values{clause.getLo(), clause.getHi()};
      range = range ? range->intersect(values) : values;
      return true;
    }
    default:
      return false;
  }
}
} // namespace

void declareFilterReads(ReadDeclarer& reads, std::span<ParsedFilter> filters,
                        Query::PlanningContext& planning, int32_t requestFlags, WeightRole role) {
  int32_t flags = Query::membershipWeightFlags(requestFlags);
  size_t source = 0;
  forEachFilterSource(filters, [&](Query& query) {
    reads.independentRoot(query, planning, flags, {role, source++});
  });
}

std::span<Query::Weight*> buildFilterWeights(
    std::span<ParsedFilter> filters,
    Query::Context& qcontext, int32_t requestFlags, WeightRole role) {
  if (filters.empty()) return {};
  // Filters constrain matches but never contribute to score. Preserve any
  // future request flags, but clear NEED_SCORES.
  int32_t filterFlags = Query::membershipWeightFlags(requestFlags);
  size_t sourceCount = 0;
  for (const auto& filter : filters) {
    sourceCount += filter.sourceCount();
  }
  auto weights = qcontext.pool.make_span<Query::Weight*>(sourceCount);
  size_t source = 0;
  forEachFilterSource(filters, [&](Query& query) {
    weights[source] = qcontext.createRootWeight(query, filterFlags, {role, source});
    ++source;
  });
  assert(source == weights.size());
  return weights;
}

TopDocsReq::TopDocsReq(
    SearchRequest& req, const std::shared_ptr<IndexReader>& view,
    std::string_view name, const ReqTopDocs& topDocsProto,
    Query::PlanningContext& planning, Query* query, Query* resultQuery,
    std::span<ParsedFilter> filters, DomainVariantPlan&& domainVariants,
    CollectionRequirements requirements, int64_t pageEnd, int64_t rowsToKeep, int64_t topCount,
    bool reportCount, ListStep* step, SortPlan&& sortPlan,
    CollapsePlan* collapse, DiversifyPlan* diversify, std::optional<SortPlan>&& headSort,
    Query::ScoreProfile scoreProfile, bool requestNeedsScores,
    Preparation preparation)
  : SearchOp(req, view, name), preparation(preparation), topDocsProto(topDocsProto),
    planning(planning), query(query), resultQuery(resultQuery), filters(filters),
    domainVariants(std::move(domainVariants)), requirements(requirements),
    pageEnd(pageEnd), rowsToKeep(rowsToKeep), topCount(topCount), reportCount(reportCount), step(step),
    sortPlan(std::move(sortPlan)), collapse(collapse),
    diversify(diversify), headSort(std::move(headSort)), scoreProfile(scoreProfile),
    requestNeedsScores(requestNeedsScores) {}

void TopDocsReq::selectSources(SourceSelectionTiming timing) {
  if (!sourceSelection) runSourceSelection(timing);
}

void TopDocsReq::runSourceSelection(SourceSelectionTiming timing) {
  assert(!sourceSelection);
  int32_t requestFlags = preparation.weightFlags;
  if (requestNeedsScores) requestFlags |= Query::NEED_SCORES;
  bool exactCountTopK = preparation.exactCountTopKShape && !preparation.boundedCount;

  FilterCache::Use* cacheFirstMembershipUse = nullptr;
  auto* cache = view->filterCache();
  auto wholeCountWork = [&] {
    return !QueryPrep::disableCanonicalCountFactsForTests
        && planning.filterScope(*query) <= FilterKeyScope::CORE_STABLE
        ? FilterCache::Work::nanoseconds(0) : FilterCache::Work::assumed();
  };
  auto lookupWholeCount = [&](bool needsIds = false) {
    bool scalar = !needsIds && !QueryPrep::disableCanonicalCountFactsForTests
        && planning.filterScope(*query) <= FilterKeyScope::CORE_STABLE;
    bool early = timing == SourceSelectionTiming::EARLY;
    if (scalar && early && !view->path().empty()) {
      // Computing child liveness here can open ownership before bindMappers.
      scalar = std::ranges::all_of(view->segments(), [](const auto& segment) {
        auto [low, high] = segment.liveCountBounds();
        return low == high;
      });
    }
    auto hasDeletes = [early](const auto& segment) {
      return early ? segment.mayHaveDeletes() : segment.hasDeletes();
    };
    scalar = scalar && std::ranges::any_of(view->segments(), [&](const auto& segment) { return !hasDeletes(segment); });
    if (scalar && (preparation.placement != TopDocsPlacement::ROOT_OP
        || std::ranges::any_of(view->segments(), hasDeletes))) {
      return std::optional<FilterCache::ExistingCandidate>{};
    }
    return planning.lookupExistingFilterUse(
        *query, preparation.placement == TopDocsPlacement::ROOT_OP, scalar);
  };
  // Which documents have all words, and their scores, is not in a cached set.
  bool mayOmit = !pins && !mayLackWords();
  if (mayOmit && preparation.pureCountShape && canOmitWeightForCacheFirstMembership(*query)
      && !directCountAvailable(*query, *view)
      && cache != nullptr && cache->enabled()) {
    auto candidate = lookupWholeCount();
    if (candidate.has_value()) {
      cacheFirstMembershipUse = planning.acceptExistingFilterUse(
          std::move(*candidate), FilterCache::AdmissionLane::WHOLE, wholeCountWork());
    }
    if (cacheFirstMembershipUse != nullptr) {
      skipCount(SkipStats::cacheFirstMembershipWeightSkips);
    }
  }

  bool cacheFirstTopKCount = false;
  if (mayOmit && cacheFirstMembershipUse == nullptr
      && preparation.placement == TopDocsPlacement::ROOT_OP
      && !QueryPrep::disableWholeMembershipPlanForTests
      && preparation.exactCountTopKShape
      && (preparation.foldFilters || filters.empty())
      && canOmitWeightForCacheFirstMembership(*query)
      && !directCountAvailable(*query, *view)
      && cache != nullptr && cache->enabled()) {
    auto candidate = lookupWholeCount(scoreProfile.kind != Query::ScoreProfile::Kind::VARIABLE);
    if (candidate.has_value()) {
      cacheFirstMembershipUse = planning.acceptExistingFilterUse(
          std::move(*candidate), FilterCache::AdmissionLane::WHOLE, wholeCountWork());
    }
    cacheFirstTopKCount = cacheFirstMembershipUse != nullptr;
    if (cacheFirstTopKCount) {
      skipCount(SkipStats::cacheFirstTopKCountWeightSkips);
      if (scoreProfile.kind != Query::ScoreProfile::Kind::VARIABLE) {
        skipCount(SkipStats::cacheFirstConstantTopKWeightSkips);
      }
    }
  }

  std::span<FilterCache::Use*> residentExactDomainUses;
  bool cacheFirstExactDomain = false;
  bool constantExactDomainRanking = requirements.needRankedDocs
      && scoreProfile.kind != Query::ScoreProfile::Kind::VARIABLE;
  bool canOmitForExactDomain = mayOmit && collapse == nullptr && diversify == nullptr
      && !preparation.routedFilters
      && preparation.placement == TopDocsPlacement::ROOT_OP
      && requirements.needExactDomain && !sortPlan.useFieldSort
      && (!requirements.needRankedDocs || constantExactDomainRanking)
      && cache != nullptr && cache->enabled();
  if (canOmitForExactDomain) {
    bool domainIdentity = exactDomainIdentity(*preparation.domainQuery);
    auto sourceQueries = req.requestPool.make_span<Query*>(
        (size_t)!domainIdentity + filters.size());
    size_t sourceIndex = 0;
    bool allOmittable = true;
    if (!domainIdentity) {
      sourceQueries[sourceIndex++] = preparation.domainQuery;
      allOmittable =
          canOmitWeightForCacheFirstMembership(*preparation.domainQuery);
    }
    for (size_t i = 0; i < filters.size(); i++) {
      sourceQueries[sourceIndex++] = filters[i].query;
      allOmittable &=
          canOmitWeightForCacheFirstMembership(*filters[i].query);
    }
    if (allOmittable && !sourceQueries.empty()) {
      bool allowReaderStable = sourceQueries.size() == 1;
      residentExactDomainUses = planning.acceptExistingFilterUses(
          sourceQueries, allowReaderStable,
          FilterCache::AdmissionLane::CLAUSE);
      cacheFirstExactDomain = !residentExactDomainUses.empty();
    }
    if (cacheFirstExactDomain) {
      skipCount(SkipStats::cacheFirstExactDomainWeightSkips);
      if (constantExactDomainRanking) {
        skipCount(SkipStats::cacheFirstConstantTopKWeightSkips);
      }
    }
  }

  bool cacheFirstFieldSort = false;
  bool cacheFirstFieldSortShape =
      mayOmit && collapse == nullptr && diversify == nullptr
      && preparation.placement == TopDocsPlacement::ROOT_OP
      && !QueryPrep::disableWholeMembershipPlanForTests
      && requirements.needRankedDocs && sortPlan.useFieldSort
      && (requestFlags & Query::NEED_SCORES) == 0
      && !requirements.needExactDomain
      && (preparation.foldFilters || filters.empty())
      && canOmitWeightForCacheFirstMembership(*query)
      && cache != nullptr && cache->enabled();
  if (cacheFirstFieldSortShape) {
    cacheFirstMembershipUse = planCacheFirstFieldSortWholeMembership(
        *query, planning, true);
    cacheFirstFieldSort = cacheFirstMembershipUse != nullptr;
    if (cacheFirstFieldSort) {
      skipCount(SkipStats::cacheFirstFieldSortWeightSkips);
    }
  }

  bool omitMainWeight = (cacheFirstMembershipUse != nullptr
          && (!cacheFirstTopKCount
              || scoreProfile.kind
                  != Query::ScoreProfile::Kind::VARIABLE))
      || cacheFirstExactDomain || cacheFirstFieldSort;
  bool cacheFirstVariableRanking = cacheFirstTopKCount
      && scoreProfile.kind == Query::ScoreProfile::Kind::VARIABLE;
  int32_t mainWeightFlags = cacheFirstVariableRanking
      ? Query::rankingWeightFlags(requestFlags)
      : requestFlags;
  sourceSelection = SourceSelection{
      .cache = cache,
      .cacheFirstMembershipUse = cacheFirstMembershipUse,
      .residentExactDomainUses = residentExactDomainUses,
      .requestFlags = requestFlags,
      .mainWeightFlags = mainWeightFlags,
      .exactCountTopK = exactCountTopK,
      .constantExactDomainRanking = constantExactDomainRanking,
      .cacheFirstTopKCount = cacheFirstTopKCount,
      .cacheFirstExactDomain = cacheFirstExactDomain,
      .cacheFirstFieldSort = cacheFirstFieldSort,
      .cacheFirstVariableRanking = cacheFirstVariableRanking,
      .omitMainWeight = omitMainWeight,
  };
}

bool TopDocsReq::buildsFilterWeights() const {
  return !preparation.foldFilters && !sourceSelection->cacheFirstExactDomain && !filters.empty();
}

bool TopDocsReq::hasOrdinaryExactDomain() const {
  return !preparation.routedFilters && !sourceSelection->cacheFirstExactDomain
      && requirements.needExactDomain
      && (!requirements.needRankedDocs
          || (sourceSelection->constantExactDomainRanking && !sortPlan.useFieldSort));
}

bool TopDocsReq::buildsSeparateExactDomain() const {
  return preparation.foldFilters || requirements.needRankedDocs;
}

bool TopDocsReq::mayRerouteMainWeight() const {
  return (preparation.allowPruning || sourceSelection->cacheFirstVariableRanking)
      && preparation.foldFilters && !requirements.needExactDomain;
}

bool TopDocsReq::mayComposeExactCountTopK() const {
  return !sourceSelection->cacheFirstTopKCount
      && !disableTopKCountComposition && sourceSelection->exactCountTopK;
}

// Groups in the order of a metric of all their documents have no front, and a list by a
// field needs it for the count alone.
bool TopDocsReq::mayLackWords() const {
  return step != nullptr && step->words != nullptr
      && (collapse == nullptr || topDocsProto.collapse->sort.empty())
      && (reportCount || (requirements.needRankedDocs && !sortPlan.useFieldSort));
}

bool TopDocsReq::hasOwnSegmentState() const {
  bool weights = false;
  if (weightsWithState) weights = !weightsWithState->empty();
  else visitWeights([&](auto* source) { weights = weights || source->hasReleasableSegmentState(); });
  return weights
      || wholeMembershipPlan.hasReleasableSegmentState()
      || exactDomainPlan.hasReleasableSegmentState()
      || domainVariants.hasReleasableSegmentState();
}

void TopDocsReq::dropOwnState(IndexReader::Segment& segment) noexcept {
  auto release = [&](auto* source) { source->releaseSegmentState(segment); };
  if (weightsWithState) std::ranges::for_each(*weightsWithState, release);
  else visitWeights(release);
  wholeMembershipPlan.releaseSegmentState(segment);
  exactDomainPlan.releaseSegmentState(segment);
  domainVariants.releaseSegmentState(segment);
}

void TopDocsReq::declareReads(ReadDeclarer& reads) const {
  assert(sourceSelection);
  const auto& selected = *sourceSelection;
  int32_t membership = Query::membershipWeightFlags(selected.requestFlags);
  int32_t ranking = Query::rankingWeightFlags(selected.requestFlags);
  bool separateFilters = buildsFilterWeights();
  matchKeys->declareTypedValues(reads);
  if (pins) for (const auto& id : pins->indexedIds()) reads.term(planning, "id", id, TERM_DOCS);
  if (preparation.quoteCountQuery) {
    reads.independentRoot(*preparation.quoteCountQuery, planning, membership, {WeightRole::QUOTE_COUNT});
  }
  if (reads.tracksOccurrences()) {
    int32_t flags = membership | (view->hasCachedBaseImages() ? Query::TERM_STATS_ONLY : 0);
    for (size_t i = 0; i < preparation.quoteLeads.size(); ++i)
      reads.independentRoot(*preparation.quoteLeads[i], planning, flags, {WeightRole::QUOTE_LEAD, i});
  }
  if (!selected.omitMainWeight) {
    reads.independentRoot(*query, planning, selected.mainWeightFlags, {WeightRole::MAIN});
    if (preparation.routedFilters)
      reads.independentRoot(*query, planning, membership, {WeightRole::ROUTED_MEMBERSHIP});
    if (mayRerouteMainWeight()) {
      reads.independentRoot(*query, planning, Query::exhaustiveWeightFlags(selected.mainWeightFlags), {WeightRole::EXHAUSTIVE});
    }
    if (mayComposeExactCountTopK() || preparation.splitPositionalRanking) {
      reads.independentRoot(*query, planning, membership, {WeightRole::COMPOSED_COUNT});
      reads.independentRoot(*query, planning, ranking, {WeightRole::COMPOSED_RANKING});
    }
    // Whole count and field-sort reuse the main weight. Whole top-K may
    // construct an independent membership weight and then a ranking weight.
    if (!QueryPrep::disableWholeMembershipPlanForTests
        && preparation.exactCountTopKShape && !separateFilters
        && selected.cacheFirstMembershipUse == nullptr) {
      reads.independentRoot(*query, planning, membership, {WeightRole::WHOLE_MEMBERSHIP});
      if (!preparation.boundedCount)
        reads.independentRoot(*query, planning, ranking, {WeightRole::WHOLE_RANKING});
    }
    if (preparation.boundedCount && !separateFilters
        && selected.cacheFirstMembershipUse == nullptr
        && !preparation.estimateCount && !disableBoundedCountSplit) {
      reads.independentRoot(*query, planning, membership, {WeightRole::BOUNDED_COUNT});
    }
  }
  if (preparation.withoutSelections.query)
    reads.independentRoot(*preparation.withoutSelections.query, planning, membership, {WeightRole::BOUNDED_COUNT});
  if (mayLackWords()) reads.independentRoot(*step->words, planning, membership, {WeightRole::WORDS});
  if (separateFilters || (pins && preparation.foldFilters)) {
    declareFilterReads(reads, filters, planning, selected.requestFlags);
  }
  if (hasOrdinaryExactDomain() && buildsSeparateExactDomain()) {
    reads.independentRoot(*preparation.domainQuery, planning, membership, {WeightRole::EXACT_DOMAIN});
    declareFilterReads(reads, filters, planning, membership, WeightRole::DOMAIN_FILTER);
  }
  domainVariants.declareReads(reads, planning, selected.requestFlags);
}

void TopDocsReq::materialize() {
  if (pins) pins->resolve(req, *view);
  // The check runs after collection, when other lists may also be checking.
  if (openQuote) planning.wordRows();
  matchKeys->simplify(sortPlan);
  selectSources(SourceSelectionTiming::ORDERED);
  const auto& selected = *sourceSelection;
  auto* cache = selected.cache;
  auto* cacheFirstMembershipUse = selected.cacheFirstMembershipUse;
  auto residentExactDomainUses = selected.residentExactDomainUses;
  if (cacheFirstMembershipUse) cacheFirstMembershipUse->replayAcceptedWarnings(record);
  for (auto* use : residentExactDomainUses) use->replayAcceptedWarnings(record);
  int32_t requestFlags = selected.requestFlags;
  int32_t mainWeightFlags = selected.mainWeightFlags;
  bool cacheFirstTopKCount = selected.cacheFirstTopKCount;
  bool cacheFirstFieldSort = selected.cacheFirstFieldSort;
  bool cacheFirstVariableRanking = selected.cacheFirstVariableRanking;
  bool omitMainWeight = selected.omitMainWeight;
  Query::Context* qcontext = nullptr;
  if (omitMainWeight) {
    skipCount(SkipStats::cacheFirstQueryContextsOmitted);
  } else {
    qcontext = Query::Context::create(&req.arena, planning);
    skipCount(SkipStats::queryContextsCreated);
  }
  auto* weight = omitMainWeight
      ? nullptr : qcontext->createRootWeight(*query, mainWeightFlags, {WeightRole::MAIN});
  matchKeys->bindTypedValues();
  Query::Weight* variantMembershipWeight = nullptr;
  if (preparation.routedFilters) {
    assert(weight != nullptr);
    int32_t membershipFlags =
        Query::membershipWeightFlags(requestFlags);
    variantMembershipWeight =
        !weight->needsScores() && !weight->allowsPruning()
            ? weight
            : qcontext->createRootWeight(*query, membershipFlags, {WeightRole::ROUTED_MEMBERSHIP});
  }
  if (cacheFirstTopKCount && weight != nullptr) {
    skipCount(SkipStats::cacheFirstTopKRankingWeights);
  }
  bool sparseFilteredTopKReroute = weight != nullptr
      && mayRerouteMainWeight() && !weight->needsPrepare()
      && admitSparseFilteredTopK(
          *weight, *view, topCount);
  if (sparseFilteredTopKReroute) {
    bool unionFamily = weight->sparseFilteredTopKFamily()
        == Query::Weight::SparseFilteredTopKFamily::UNION;
    mainWeightFlags = Query::exhaustiveWeightFlags(mainWeightFlags);
    weight = qcontext->createRootWeight(*query, mainWeightFlags, {WeightRole::EXHAUSTIVE});
    requestFlags = Query::exhaustiveWeightFlags(requestFlags);
    skipCount(SkipStats::sparseFilteredTopKReroutes);
    if (unionFamily) {
      skipCount(SkipStats::sparseFilteredTopKUnionReroutes);
    }
  }
  if (mayLackWords()) {
    wordsWeight = qcontext->createRootWeight(const_cast<TypoQuery&>(*step->words), Query::membershipWeightFlags(requestFlags),
                                             {WeightRole::WORDS});
  }
  // One pass that ranks and counts leaves nothing to compose.
  bool countsInRanking = weight != nullptr && weight->tallies() && !weight->needsPrepare()
      && requirements.needRankedDocs && !sortPlan.useFieldSort && collapse == nullptr && diversify == nullptr
      && !preparation.estimateCount
      && (requirements.needsCount() || requirements.needExactDomain);
  // A list that could keep every match has no competitive work to save.
  int64_t remainingCapacity = topCount;
  bool splitPositionalRanking = preparation.splitPositionalRanking
      && !cacheFirstTopKCount && weight != nullptr
      && !weight->needsPrepare() && !weight->consumesDomain() && !weight->isConstantScoring()
      && std::ranges::any_of(view->segments(), [&](auto& segment) {
           remainingCapacity -= weight->countShortcut(segment, nullptr).maxMatches;
           return remainingCapacity < 0;
         });
  countsInRanking &= !splitPositionalRanking;
  bool exactCountTopK = selected.exactCountTopK && !countsInRanking && !splitPositionalRanking;
  Query::Weight* countWeight = nullptr;
  Query::Weight* rankingWeight = nullptr;
  bool newComposition = exactCountTopK && weight != nullptr && !weight->canComposeExactCountTopK();
  bool legalComposition = newComposition && topCount <= kExactCountTopKMaxDepth
      && !weight->needsPrepare() && !weight->consumesDomain() && !weight->isConstantScoring();
  bool forceComposition = forceExactCountTopKCompositionForTests && newComposition;
  bool forcedComposition = forceComposition && legalComposition;
  if (forceComposition && !forcedComposition) skipCount(SkipStats::forcedExactCountTopKCapabilityRejects);
  std::span<uint8_t> provedSegments;
  if (legalComposition && !forcedComposition && !disableTopKCountComposition
      && (preparation.foldFilters || filters.empty())
      && !cacheFirstTopKCount && !disableProvedDensityCompositionForTests) {
    for (auto& segment : view->segments()) {
      auto bounds = weight->countShortcut(segment, nullptr);
      int32_t inverse = provedDensityCompositionInverseForTests;
      if (inverse <= 0 || bounds.minimum() <= 0
          || bounds.minimum() * inverse < segment.maxDoc()
          || !weight->mayRankScoresExactly(segment)) continue;
      if (provedSegments.empty()) {
        provedSegments = qcontext->pool.make_span<uint8_t>(view->segments().size());
        std::fill(provedSegments.begin(), provedSegments.end(), 0);
      }
      provedSegments[(size_t)segment.ord] = 1;
    }
  }
  if (splitPositionalRanking || (weight != nullptr && mayComposeExactCountTopK() && !countsInRanking
      && !weight->needsPrepare()
      && (weight->canComposeExactCountTopK() || forcedComposition || !provedSegments.empty())
      // A constant-score ranking pass is bounded only when no collector
      // filter can reject its first K matches. Variable-score composition
      // retains its existing filtered candidate route.
      && (filters.empty() || !weight->isConstantScoring()))) {
    int32_t countFlags =
        Query::membershipWeightFlags(requestFlags);
    int32_t rankingFlags =
        Query::rankingWeightFlags(requestFlags);
    countWeight = qcontext->createRootWeight(*query, countFlags, {WeightRole::COMPOSED_COUNT});
    rankingWeight = qcontext->createRootWeight(*query, rankingFlags, {WeightRole::COMPOSED_RANKING});
  }
  auto filterWeights = buildsFilterWeights()
    ? buildFilterWeights(filters, *qcontext, requestFlags)
    : std::span<Query::Weight*>{};
  if (pins && preparation.foldFilters) {
    foldedPinFilterWeights = buildFilterWeights(filters, *qcontext, requestFlags);
  }
  if (domainVariants.sourceCount() > 0) {
    domainVariants.buildWeights(
        *qcontext, planning, requestFlags);
  }
  Query::Weight* domainQueryWeight = nullptr;
  std::span<Query::Weight*> domainFilterWeights;
  if (hasOrdinaryExactDomain()) {
    if (buildsSeparateExactDomain()) {
      int32_t domainFlags =
          Query::membershipWeightFlags(requestFlags);
      domainQueryWeight =
          qcontext->createRootWeight(*preparation.domainQuery, domainFlags, {WeightRole::EXACT_DOMAIN});
      domainFilterWeights =
          buildFilterWeights(filters, *qcontext, domainFlags, WeightRole::DOMAIN_FILTER);
    } else {
      domainQueryWeight = weight;
      domainFilterWeights = filterWeights;
    }
  }

  Query::Weight* wholeMembershipWeight = nullptr;
  Query::Weight* wholeRankingWeight = nullptr;
  FilterCache::Use* wholeMembershipUse = nullptr;
  bool wholeConstantRanking = false;
  bool pureCount = preparation.pureCountShape && filterWeights.empty();
  // A cached count cannot give the complete count of a relaxed list.
  // Use it when the complete count already has its own pass.
  bool wholeTopKCount = !QueryPrep::disableWholeMembershipPlanForTests
      && !(countsInRanking && wordsWeight != nullptr)
      && preparation.exactCountTopKShape
      && (cacheFirstTopKCount
          || (weight != nullptr && !weight->needsPrepare()))
      && filterWeights.empty();
  bool wholeFieldSort = !QueryPrep::disableWholeMembershipPlanForTests
      && requirements.needRankedDocs && sortPlan.useFieldSort
      && (cacheFirstFieldSort
          || (weight != nullptr && !weight->needsScores()))
      && !requirements.needExactDomain && filterWeights.empty();
  // Nested TopDocs under a match-all parent can inherit the canonical
  // reader domain. Preserve the landed probe there and let
  // probeReaderStable enforce the runtime domain gate. Fusion sources have
  // a different ownership shape and remain excluded.
  bool preparedWhole = weight != nullptr && weight->needsPrepare()
      && preparation.placement != TopDocsPlacement::FUSION_SOURCE
      && (pureCount || wholeFieldSort);
  if (weight != nullptr && weight->needsPrepare() && !preparedWhole) {
    pureCount = false;
    wholeFieldSort = false;
  }
  if (pureCount || wholeTopKCount || wholeFieldSort) {
    if (cacheFirstMembershipUse != nullptr) {
      wholeMembershipUse = cacheFirstMembershipUse;
    } else if (wholeTopKCount && countWeight != nullptr
        && !countWeight->needsScores()
        && !countWeight->allowsPruning()) {
      wholeMembershipWeight = countWeight;
    } else if (pureCount || wholeFieldSort) {
      wholeMembershipWeight = weight;
    } else {
      int32_t membershipFlags =
          Query::membershipWeightFlags(requestFlags);
      wholeMembershipWeight =
          qcontext->createRootWeight(*query, membershipFlags, {WeightRole::WHOLE_MEMBERSHIP});
    }
    if (wholeMembershipWeight != nullptr) {
      assert(!wholeMembershipWeight->needsScores());
      assert(!wholeMembershipWeight->allowsPruning());

      bool everySegmentConstant = wholeMembershipWeight->matchesAllDocs();
      if (!everySegmentConstant) {
        everySegmentConstant = true;
        bool everySegmentEmpty = !view->segments().empty();
        for (auto& segment : view->segments()) {
          DocSet* rootDomain = segment.liveDocSet();
          auto shortcut = wholeMembershipWeight->countShortcut(segment, rootDomain);
          everySegmentEmpty &= shortcut.how == Query::CountHow::METADATA
              && shortcut.maxMatches == 0;
          if (shortcut.how > (preparation.boundedCount
                  ? Query::CountHow::METADATA : Query::COUNT_PROBE_LIMIT)) {
            everySegmentConstant = false;
            break;
          }
        }
        if (!preparation.boundedCount && everySegmentEmpty && hasRequiredConjunction(*query)) {
          everySegmentConstant = false;
        }
      }
      if (!preparation.boundedCount && !everySegmentConstant && cache != nullptr && cache->enabled()) {
        bool acquireUse = !wholeFieldSort || preparedWhole
            || QueryPrep::WholeMembershipPlan::observesFieldSort(
                QueryPrep::WholeMembershipConsumer::FIELD_SORT,
                planning.filterScope(*query), wholeMembershipWeight);
        // An accepted reader-stable value replaces the ANN preparation pass.
        // Its bounded kNN membership is also a valid ladder fallback, while
        // the numeric exact-domain driver still prices exact cardinality per
        // segment. Query-canonical prepared sources may publish raw segment
        // membership through the same lane; preparation alone says nothing
        // about key lifetime.
        if (acquireUse) {
          wholeMembershipUse = qcontext->getFilterUse(
              *query, FilterCache::AdmissionLane::WHOLE);
        }
      }
      // Field-sort constants are useful per segment even without a cache.
      // Prepared membership still requires a cache source and its runtime provenance check.
      if (!everySegmentConstant && wholeMembershipUse == nullptr
          && !(wholeFieldSort && !wholeMembershipWeight->needsPrepare())) {
        wholeMembershipWeight = nullptr;
      }
    }

    if (cacheFirstTopKCount && wholeTopKCount
        && scoreProfile.kind == Query::ScoreProfile::Kind::VARIABLE) {
      assert(weight != nullptr);
      wholeRankingWeight = weight;
    } else if (weight != nullptr && wholeTopKCount
        && wholeMembershipWeight != nullptr
        && !weight->isConstantScoring()) {
      Query::Weight* countFreeRankingWeight = preparation.boundedCount ? weight : rankingWeight;
      if (countFreeRankingWeight == nullptr) {
        int32_t rankingFlags =
            Query::rankingWeightFlags(requestFlags);
        countFreeRankingWeight =
            qcontext->createRootWeight(*query, rankingFlags, {WeightRole::WHOLE_RANKING});
      }
      bool reroute = !preparation.boundedCount && preparation.foldFilters
          && !countFreeRankingWeight->needsPrepare()
          && admitSparseFilteredTopK(
              *countFreeRankingWeight, *view, topCount);
      if (reroute) {
        bool unionFamily = countFreeRankingWeight->sparseFilteredTopKFamily()
            == Query::Weight::SparseFilteredTopKFamily::UNION;
        wholeRankingWeight = weight;
        skipCount(SkipStats::sparseFilteredTopKReroutes);
        if (unionFamily) {
          skipCount(SkipStats::sparseFilteredTopKUnionReroutes);
        }
      } else {
        wholeRankingWeight = countFreeRankingWeight;
      }
    }
    wholeConstantRanking = wholeTopKCount && !cacheFirstVariableRanking
        && (weight == nullptr
                ? scoreProfile.kind
                    != Query::ScoreProfile::Kind::VARIABLE
                : weight->isConstantScoring());
  }

  // A step that another may follow needs a hit threshold independently of the size
  // of its score heap. Use the ranking stream to certify enough hits.
  if (!openQuote && step && rowsToKeep > 0 && topCount > rowsToKeep
      && !requirements.needsCount() && !requirements.needExactDomain
      && !sortPlan.useFieldSort && collapse == nullptr && diversify == nullptr
      && filters.empty() && !preparation.routedFilters && !topDocsProto.min_score
      && weight && weight->allowsPruning() && weight->tallies()
      && !weight->needsPrepare() && !weight->isConstantScoring()) {
    topCount = rowsToKeep;
  }
  if (step && ListStep::mayOpen(step->gates) && step->step == 0 && topCount > 0 && !collapse && !diversify) {
    stepDocs = req.requestPool.make_span<segdoc>((size_t)std::min(step->enough, view->maxDoc()));
  }

  if (preparation.quoteCountQuery) {
    quoteCountWeight = qcontext->createRootWeight(*preparation.quoteCountQuery,
        Query::membershipWeightFlags(requestFlags), {WeightRole::QUOTE_COUNT});
  }
  if (!preparation.quoteLeads.empty()) buildQuoteLeads(*qcontext, requestFlags);
  weightContext = qcontext;
  this->weight = weight;
  this->variantMembershipWeight = variantMembershipWeight;
  this->countWeight = countWeight;
  this->splitPositionalRanking = splitPositionalRanking;
  this->rankingWeight = rankingWeight;
  this->wholeRankingWeight = wholeRankingWeight;
  this->wholeConstantRanking = wholeConstantRanking;
  this->filterWeights = filterWeights;
  sortValues = sortValueEnvelope(sortPlan, query, filters);
  if (fieldSortCanUseMaskedBestFirst(sortPlan) && filterWeights.empty()) {
    std::string_view field = sortPlan.clauses[0].getSortField().getFieldName();
    std::optional<Query::ValueEnvelope> range;
    if (constrainsOnlyRangesOf(*query, field, range) && range) {
      sortValues = range;
      sortsRange = true;
    }
  }

  auto wholeConsumer = sortPlan.useFieldSort
      ? QueryPrep::WholeMembershipConsumer::FIELD_SORT
      : requirements.needRankedDocs
            ? wholeConstantRanking ? QueryPrep::WholeMembershipConsumer::TOP_K_FIRST_IDS
                  : requirements.countLimit >= 0
                        ? QueryPrep::WholeMembershipConsumer::TOP_K_BOUNDED_COUNT
                        : QueryPrep::WholeMembershipConsumer::TOP_K_COUNT
            : QueryPrep::WholeMembershipConsumer::COUNT;
  if (wholeMembershipWeight != nullptr) {
    wholeMembershipPlan = QueryPrep::WholeMembershipPlan(
        *wholeMembershipWeight, wholeMembershipUse,
        planning.filterUses,
        PreparedDomainDependence::QUERY_CANONICAL,
        wholeConsumer);
  } else if (wholeMembershipUse != nullptr) {
    wholeMembershipPlan = QueryPrep::WholeMembershipPlan::acceptedExisting(
        *wholeMembershipUse, planning.filterUses, wholeConsumer);
  }
  if (weight == nullptr) {
    bool acceptedWhole = wholeMembershipUse != nullptr
        && !requirements.needExactDomain
        && ((sortPlan.useFieldSort
                && requirements.needRankedDocs && !requestNeedsScores)
            || (requirements.needsCount()
                && (!requirements.needRankedDocs
                    || scoreProfile.kind
                        != Query::ScoreProfile::Kind::VARIABLE)));
    bool residentExact = !residentExactDomainUses.empty()
        && requirements.needExactDomain && !sortPlan.useFieldSort
        && (!requirements.needRankedDocs
            || scoreProfile.kind != Query::ScoreProfile::Kind::VARIABLE);
    if ((!acceptedWhole && !residentExact) || !filterWeights.empty()) {
      throw std::logic_error(
          "Weight-free TopDocs requires a complete cached source");
    }
  }
  if (!filterWeights.empty()) {
    filterUses = planning.pool.make_span<FilterCache::Use*>(
        filterWeights.size());
    size_t source = 0;
    for (const auto& filter : filters) {
      for (size_t i = 0; i < filter.sourceCount(); i++) {
        filterUses[source++] = planning.getFilterUse(*filter.source(i));
      }
    }
    assert(source == filterWeights.size());
  }
  if (!residentExactDomainUses.empty()) {
    for (auto* use : residentExactDomainUses) {
      exactDomainPlan.addAcceptedExisting(*use);
    }
  } else if (domainQueryWeight != nullptr) {
    if (!domainQueryWeight->matchesAllDocs()) {
      exactDomainPlan.add(
          *domainQueryWeight, planning.getFilterUse(*preparation.domainQuery));
    }
    size_t source = 0;
    for (const auto& filter : filters) {
      assert(!filter.composesUnion());
      for (size_t i = 0; i < filter.sourceCount(); i++) {
        exactDomainPlan.add(
            *domainFilterWeights[source++],
            planning.getFilterUse(*filter.source(i)));
      }
    }
    assert(source == domainFilterWeights.size());
  }

  if (!exactDomainPlan.empty()) {
    const NumericPredicateQuery* range = nullptr;
    bool sole = addToSoleRange(*preparation.domainQuery, range);
    for (const auto& filter : filters) {
      sole = sole && !filter.composesUnion() && addToSoleRange(*filter.query, range);
    }
    if (sole && range) columnRange = {range->getField(), {range->getLo(), range->getHi()}};
  }

  forcedExactCountTopKComposition = forcedComposition && countWeight != nullptr;
  provedDensitySegments = provedSegments;
  boundedCount = preparation.boundedCount && wholeMembershipWeight == nullptr
      && wholeMembershipUse == nullptr;
  if (boundedCount && filterWeights.empty()) {
    int64_t minMatches = 0;
    for (auto& segment : view->segments()) {
      minMatches += weight->countShortcut(segment, nullptr).minimum();
    }
    countLimitProven = minMatches >= requirements.countLimit;
  }
  estimateCount = preparation.estimateCount && boundedCount;
  tallies = countsInRanking && !countLimitProven;
  // A bounded count that metadata does not settle is counted apart from
  // ranking: an unscored pass stops once the total passes the limit, and
  // ranking prunes from its first page instead of holding its threshold
  // until the limit is reached. Constant scoring keeps its windowed drain.
  if (boundedCount && !countLimitProven && !estimateCount && !tallies
      && !disableBoundedCountSplit && weight != nullptr && !weight->needsPrepare()
      && weight->allowsPruning() && !weight->isConstantScoring()) {
    int64_t remaining = requirements.countLimit;
    for (auto& segment : view->segments()) {
      // Metadata bounds may be loose, but a count that cannot pass the
      // limit would only duplicate the held ranking pass.
      auto bound = weight->countShortcut(segment, nullptr).maxMatches;
      if (bound > remaining) {
        boundedCountWeight = qcontext->createRootWeight(
            *query, Query::membershipWeightFlags(requestFlags), {WeightRole::BOUNDED_COUNT});
        break;
      }
      remaining -= bound;
    }
  }
  if (preparation.withoutSelections.query) {
    if (!qcontext) qcontext = Query::Context::create(&req.arena, planning);
    stepCountWeight = qcontext->createRootWeight(
        *preparation.withoutSelections.query, Query::membershipWeightFlags(requestFlags), {WeightRole::BOUNDED_COUNT});
  }
  size_t count = 0;
  visitWeights([&](auto* source) { count += source->hasReleasableSegmentState(); });
  weightsWithState.emplace();
  if (count != 0) {
    weightsWithState = planning.pool.make_span<Query::Weight*>(count);
    count = 0;
    visitWeights([&](auto* source) {
      if (source->hasReleasableSegmentState()) (*weightsWithState)[count++] = source;
    });
  }
  ownSegmentState = hasOwnSegmentState();
}

namespace {
void retainPreparedWindow(RequestMemTracker& tracker,
                          std::pmr::vector<std::shared_ptr<DomainVariantPlan::Reservation>>& charges,
                          const Query::Weight::PreparedWeight* window) {
  if (window) {
    if (auto charge = DomainVariantPlan::reservePreparedWindow(tracker, *window)) {
      charges.push_back(std::move(charge));
    }
  }
}
}  // namespace

template <bool Structural, bool MetricGroups, typename Admission>
void TopDocsReq::CalcBase::prepareAndDispatch(FanoutScope* tg) {
  {
    auto release = scope_guard([&]() noexcept {
      for (auto& segment : thisOp().view->segments()) releaseSegmentState(segment);
    });
    prepareDomains<Structural>(tg);
  }
  dispatch<Structural, MetricGroups, Admission>(tg, requiresWholeIndexPrepare && thisOp().domainVariants.empty()
      ? std::span<const DomainHandle>(effectiveDomains) : std::span<const DomainHandle>(inputDomains));
}

template <bool Structural>
void TopDocsReq::CalcBase::prepareDomains(FanoutScope* tg) {
  auto& op = thisOp();
  auto baseDomains = std::span<DocSet* const>(inputDomainViews.data(), inputDomainViews.size());
  Query::Weight::PrepareContext baseCtx{*op.view, baseDomains, tg, &op.record};
  // The list's own query and filters keep named kNN selections; variants,
  // resets and facet domains below prepare again without.
  baseCtx.keepSelections = true;
  bool routed = !op.domainVariants.empty();
  bool eligibilityOnly = !requiresWholeIndexPrepare;
  bool mainNeedsPrepare = op.weight != nullptr && (op.wholeMembershipPlan.preparesMainWeight(*op.weight) ||
                                                   op.weight->needsPrepare());
  if (routed && !eligibilityOnly) {
    size_t segmentCount = op.view->segments().size();
    preparedRoutedReservations.resize(segmentCount);
    if (mainNeedsPrepare || op.domainVariants.hasConsumingInheritExtras()) {
      preparedRoutedFilters.resize(segmentCount);
    }
    for (size_t i = 0; i < segmentCount; i++) {
      auto& seg = op.view->segments()[i];
      std::string detail = "top_docs '" + std::string(op.name) + "'";
      if (mainNeedsPrepare) detail += " variant 0";
      detail += " segment " + std::to_string(i);
      preparedRoutedReservations[i] = reserveProduction<Structural>(seg.maxDoc(), detail);
      op.planning.filterUses->enableRoutedAccounting(i, op.req.memoryTracker, detail);
    }
  }
  preparedFilterSources = QueryPrep::prepareFilterSources(op.pinFilterWeights(), op.pinFilterUses(), baseCtx);
  if (op.pins) {
    int32_t previous = -1;
    for (const auto& pin : op.pins->resolvedPins()) {
      int32_t ord = pin.doc.segment();
      if (ord == previous) continue;
      preparePinEligibility(op.view->segments()[(size_t)ord], inputDomains[(size_t)ord]);
      previous = ord;
    }
  }
  if (op.pins && op.collapse && !op.pins->resolvedPins().empty()) {
    pinKeys.resize(pinHits.size());
    op.selectPinGroupHeads(pinHits, pinKeys, pinKeyBytes);
  }
  if (eligibilityOnly) return;
  if constexpr (Structural)
    for (const auto& source : preparedFilterSources) {
      retainPreparedWindow(op.req.memoryTracker, structuralReset->preparedCharges, source.prepared.get());
    }

  if (routed) {
    for (size_t i = 0; i < preparedRoutedFilters.size(); i++) {
      preparedRoutedFilters[i] =
          materializeRoutedFilters<Structural>((int32_t)i, baseDomains[i], preparedRoutedReservations[i],
                                               Structural ? &inputDomains[i] : nullptr);
    }
    if (mainNeedsPrepare) {
      for (size_t i = 0; i < op.view->segments().size(); i++) {
        effectiveDomains[i] = op.domainVariants.defaultDomain<Structural>(
            inputDomains[i], preparedRoutedFilters[i], Structural ? &op.req.memoryTracker : nullptr);
        assert(effectiveDomains[i].isDeliverable());
        effectiveDomainViews[i] = effectiveDomains[i].get();
      }
      Query::Weight::PrepareContext queryCtx{
          *op.view, std::span<DocSet* const>(effectiveDomainViews.data(), effectiveDomainViews.size()),
          tg, &op.record};
      queryCtx.keepSelections = true;
      if (op.wholeMembershipPlan.preparesMainWeight(*op.weight)) {
        preparedWeight = op.wholeMembershipPlan.prepareMainWeight(queryCtx);
      } else {
        preparedWeight = op.weight->prepare(queryCtx);
      }
      if constexpr (Structural) {
        retainPreparedWindow(op.req.memoryTracker, structuralReset->preparedCharges, preparedWeight.get());
      }
    }
    prepareMainVariants<Structural>(tg);
    if (mainNeedsPrepare) {
      effectiveDomainViews.clear();
      effectiveDomains.clear();
    }
    if (op.domainVariants.sourceCount() > 0 || op.domainVariants.needsResetParentFilters()) {
      std::vector<DocSet*> liveDomains;
      liveDomains.reserve(op.view->segments().size());
      for (auto& segment : op.view->segments()) {
        liveDomains.push_back(resetBase<Structural>(segment.ord));
      }
      Query::Weight::PrepareContext liveCtx{*op.view,
                                            std::span<DocSet* const>(liveDomains.data(), liveDomains.size()),
                                            tg, &op.record};
      if (op.domainVariants.needsResetParentFilters()) {
        preparedResetFilterSources = QueryPrep::prepareFilterSources(op.filterWeights, op.filterUses, liveCtx);
        if constexpr (Structural)
          for (const auto& source : preparedResetFilterSources) {
            retainPreparedWindow(op.req.memoryTracker, structuralReset->preparedCharges, source.prepared.get());
          }
      }
      prepareDomainQueryVariants<Structural>(std::span<DocSet* const>(liveDomains.data(), liveDomains.size()),
                                             tg);
    }

    return;
  }

  for (size_t i = 0; i < op.view->segments().size(); i++) {
    if (op.filterWeights.empty()) {
      effectiveDomains[i] = inputDomains[i];
    } else {
      effectiveDomains[i] = buildEffectiveDomain<Structural>((int32_t)i, baseDomains[i]);
    }
    assert(effectiveDomains[i].isDeliverable());
    effectiveDomainViews[i] = effectiveDomains[i].get();
  }

  Query::Weight::PrepareContext queryCtx{
      *op.view, std::span<DocSet* const>(effectiveDomainViews.data(), effectiveDomainViews.size()),
      tg, &op.record};
  queryCtx.keepSelections = true;
  if (op.weight != nullptr && op.wholeMembershipPlan.preparesMainWeight(*op.weight)) {
    preparedWeight = op.wholeMembershipPlan.prepareMainWeight(queryCtx);
  } else if (op.weight != nullptr && op.weight->needsPrepare()) {
    preparedWeight = op.weight->prepare(queryCtx);
  }
  if constexpr (Structural) {
    retainPreparedWindow(op.req.memoryTracker, structuralReset->preparedCharges, preparedWeight.get());
  }
}

template <bool Structural>
void TopDocsReq::CalcBase::prepareMainVariants(FanoutScope* tg) {
  auto& op = thisOp();
  if (!op.domainVariants.needsInheritProduction()) return;
  auto segments = op.view->segments();
  if (!preparedWeight || preparedWeight->domainDependence() == PreparedDomainDependence::QUERY_CANONICAL) {
    if (!op.domainVariants.hasConsumingInheritExtras()) return;
    // A consuming child filter needs all of M before segment collection.
    // Replay membership once per leaf and derive each routed match set.
    preparedVariantInheritBases.resize(segments.size());
    for (size_t i = 0; i < segments.size(); i++) {
      const auto& reservation = preparedRoutedReservations[i];
      auto matches = inputDomains[i];
      if (!op.weight->matchesAllDocs()) {
        auto docs = QueryPrep::materialize(variantMembershipSource(), segments[i], matches.get());
        matches = DomainVariantPlan::compose({DomainHandle(std::move(docs)).scoped(segments[i])});
        if (matches.ownsStorage()) {
          if constexpr (Structural) {
            matches = DomainVariantPlan::account(std::move(matches), op.req.memoryTracker, "inherited query matches");
          } else {
            reservation->grow(matches.get()->ramBytesUsed());
          }
        }
      }
      const auto& filters = preparedRoutedFilters[i];
      auto& bases = preparedVariantInheritBases[i];
      bases = op.domainVariants.produceSharedBases<Structural>(
          matches, filters, Structural ? &op.req.memoryTracker : nullptr);
      if constexpr (!Structural) {
        for (auto& base : bases) {
          // The raw matches and the filter sets already have owners and charges.
          if (base.ownsStorage() && base.get() != matches.get()
              && std::ranges::none_of(filters, [&](const auto& filter) { return base.get() == filter.get(); })) {
            reservation->grow(base.get()->ramBytesUsed());
          }
        }
        op.domainVariants.retainReservation(bases, reservation);
      }
    }
    return;
  }

  size_t baseCount = op.domainVariants.inheritBaseCount();
  std::vector<std::vector<DomainHandle>> eligibility(segments.size());
  for (size_t segnum = 0; segnum < segments.size(); segnum++) {
    eligibility[segnum] = op.domainVariants.produceSharedBases<Structural>(
        inputDomains[segnum], preparedRoutedFilters[segnum], Structural ? &op.req.memoryTracker : nullptr);
    assert(eligibility[segnum].size() == baseCount);
  }

  std::vector<size_t> representatives;
  std::vector<size_t> groupForBase(baseCount);
  for (size_t base = 0; base < baseCount; base++) {
    auto found = std::ranges::find_if(representatives, [&](size_t representative) {
      return DomainVariantPlan::sameWholeReaderEffectiveDomain(eligibility, base, representative, segments);
    });
    if (found == representatives.end()) {
      groupForBase[base] = representatives.size();
      representatives.push_back(base);
    } else {
      groupForBase[base] = (size_t)(found - representatives.begin());
    }
  }
  assert(!representatives.empty() && representatives[0] == 0);

  preparedVariantInheritBases.assign(segments.size(), std::vector<DomainHandle>(baseCount));
  std::vector<std::vector<DomainHandle>> groupMatches(representatives.size(),
                                                      std::vector<DomainHandle>(segments.size()));
  for (size_t group = 0; group < representatives.size(); group++) {
    size_t representative = representatives[group];
    std::vector<DocSet*> domainViews(segments.size());
    for (size_t segnum = 0; segnum < segments.size(); segnum++) {
      domainViews[segnum] = eligibility[segnum][representative].get();
    }
    Query::Weight::PreparedWeight* variantWeight;
    std::unique_ptr<Query::Weight::PreparedWeight> ownedWeight;
    std::vector<std::shared_ptr<DomainVariantPlan::Reservation>> variantReservations;
    if (representative == 0) {
      variantWeight = preparedWeight.get();
    } else {
      size_t variant = op.domainVariants.representativeInheritVariant(representative);
      variantReservations.resize(segments.size());
      for (size_t segnum = 0; segnum < segments.size(); segnum++) {
        variantReservations[segnum] = reserveVariantPreparation<Structural>(
            segments[segnum].maxDoc(), "top_docs '" + std::string(op.name) + "' variant " +
                                           std::to_string(variant) + " segment " + std::to_string(segnum));
      }
      Query::Weight::PrepareContext context{*op.view,
                                            std::span<DocSet* const>(domainViews.data(), domainViews.size()),
                                            tg, &op.record};
      ownedWeight = op.weight->prepare(context);
      variantWeight = ownedWeight.get();
    }
    [[maybe_unused]] auto windowCharge = [&] {
      if constexpr (Structural) {
        return ownedWeight ? std::make_shared<DomainVariantPlan::Reservation>(
                                 op.req.memoryTracker, ownedWeight->retainedBytes(),
                                 "top_docs temporary variant window")
                           : nullptr;
      } else
        return nullptr;
    }();
    for (size_t segnum = 0; segnum < segments.size(); segnum++) {
      auto reservation =
          representative == 0 ? preparedRoutedReservations[segnum] : variantReservations[segnum];
      DomainHandle matches(QueryPrep::materialize(*op.weight, variantWeight, segments[segnum],
                                                  eligibility[segnum][representative].get()));
      matches = canonicalLiveDomain(std::move(matches).scoped(segments[segnum]));
      if (matches.ownsStorage()) {
        reservation->grow(matches.get()->ramBytesUsed());
      }
      if constexpr (Structural)
        groupMatches[group][segnum] = std::move(matches).chargedWith(reservation);
      else
        groupMatches[group][segnum] = std::move(matches).retainedWith(reservation);
    }
  }
  for (size_t base = 0; base < baseCount; base++) {
    for (size_t segnum = 0; segnum < segments.size(); segnum++) {
      preparedVariantInheritBases[segnum][base] = groupMatches[groupForBase[base]][segnum];
    }
  }
}

template <bool Structural>
void TopDocsReq::CalcBase::prepareDomainQueryVariants(std::span<DocSet* const> liveDomains,
                                                      FanoutScope* tg) {
  auto& op = thisOp();
  size_t sourceCount = op.domainVariants.sourceCount();
  size_t segmentCount = op.view->segments().size();
  auto segments = op.view->segments();
  std::vector<DocSet*> readerLive;
  for (auto& segment : segments) readerLive.push_back(segment.liveDocSet());
  Query::Weight::PrepareContext liveContext{*op.view, readerLive, tg, &op.record};
  preparedDomainSources = op.domainVariants.preparePredicates(liveContext);
  std::vector<size_t> resetExtraSources;
  for (size_t source = 0; source < sourceCount; source++) {
    if (op.domainVariants.sourceIsResetExtra(source) && !op.domainVariants.sourceWeight(source)->consumesDomain()) {
      resetExtraSources.push_back(source);
    }
  }
  if constexpr (Structural)
    for (const auto& source : preparedDomainSources) {
      retainPreparedWindow(op.req.memoryTracker, structuralReset->preparedCharges, source.prepared.get());
    }

  preparedDomainExtraSets.assign(segmentCount, std::vector<DomainHandle>(sourceCount));
  if (op.domainVariants.needsResetParentFilters()) {
    preparedResetRoutedFilters.resize(segmentCount);
  }
  for (size_t segnum = 0; segnum < segmentCount; segnum++) {
    auto reservation = preparedRoutedReservations[segnum];
    if (op.domainVariants.needsResetParentFilters()) {
      preparedResetRoutedFilters[segnum] =
          materializeResetParentFilters<Structural>((int32_t)segnum, reservation);
    }
    auto& segment = op.view->segments()[segnum];
    for (size_t source : resetExtraSources) {
      DomainHandle set;
      if constexpr (Structural) {
        DomainVariantPlan::SegmentSources sources{*op.view, op.planning, segment, op.req.memoryTracker};
        set = sources.resolve(*op.domainVariants.sourceWeight(source), op.domainVariants.segmentSourceUse(source),
                              resetBaseHandle((int32_t)segnum), &preparedDomainSources[source]);
      } else {
        set = QueryPrep::materializeEffectiveFilter(preparedDomainSources[source], *op.view, segment,
                                                    liveDomains[segnum]);
        if (set.get() != nullptr && set.isDeliverable()) reservation->grow(set.get()->ramBytesUsed());
      }
      preparedDomainExtraSets[segnum][source] = std::move(set).pinnedWith(op.planning.filterUses);
    }
  }

  size_t variantCount = op.domainVariants.variantCount();
  std::vector<std::vector<DomainHandle>> eligibility(segmentCount, std::vector<DomainHandle>(variantCount));
  std::array<bool, DomainVariantPlan::MAX_NON_DEFAULT_VARIANTS + 1> consumingExtras{};
  for (size_t variant = 1; variant < variantCount; variant++) {
    consumingExtras[variant] = op.domainVariants.hasConsumingExtras(variant);
  }
  for (size_t segnum = 0; segnum < segmentCount; segnum++) {
    DomainHandle live = Structural ? resetBaseHandle((int32_t)segnum)
                                   : DomainHandle::pinned(liveDomains[segnum], op.view).scoped(op.view->segments()[segnum]);
    for (size_t variant = 1; variant < variantCount; variant++) {
      if (op.domainVariants.frame(variant) != DomainVariantPlan::Frame::RESET) {
        continue;
      }
      std::vector<DomainHandle> parts;
      parts.push_back(live);
      if (!preparedResetRoutedFilters.empty()) {
        for (size_t filter = 0; filter < preparedResetRoutedFilters[segnum].size(); filter++) {
          if (op.domainVariants.includesFilter(variant, filter)) {
            parts.push_back(preparedResetRoutedFilters[segnum][filter]);
          }
        }
      }
      if (!consumingExtras[variant]) {
        for (size_t source : op.domainVariants.extraSources(variant)) {
          parts.push_back(preparedDomainExtraSets[segnum][source]);
        }
      }
      eligibility[segnum][variant] = Structural || consumingExtras[variant]
          ? DomainVariantPlan::composeTracked(std::move(parts), op.req.memoryTracker)
          : DomainVariantPlan::compose(std::move(parts));
    }
  }

  auto reserve = [&](const IndexReader::Segment& segment) {
    return reserveVariantPreparation<Structural>(segment.maxDoc(),
        "top_docs '" + std::string(op.name) + "' domain source segment " + std::to_string(segment.ord));
  };
  DomainVariantPlan::ScopedSources scoped(op.domainVariants, *op.view, tg, &op.record, op.req.memoryTracker,
                                        reserve, Structural);
  for (size_t variant = 1; variant < variantCount; variant++) {
    if (!consumingExtras[variant]) continue;
    bool reset = op.domainVariants.frame(variant) == DomainVariantPlan::Frame::RESET;
    std::vector<DomainHandle> base;
    base.reserve(segmentCount);
    for (size_t i = 0; i < segmentCount; i++) {
      base.push_back(reset ? eligibility[i][variant]
                           : preparedVariantInheritBases[i][op.domainVariants.inheritBase(variant)]);
      if (!reset && op.pins) base.back() = withPins(segments[i], std::move(base.back()));
    }
    auto filtered = scoped.filter(op.domainVariants.extraSources(variant), base,
        [&](size_t source, size_t i, const DomainHandle& incoming) {
          if (reset) return preparedDomainExtraSets[i][source];
          return materializeDomainSource<Structural>(
              source, (int32_t)i, incoming.get(), preparedRoutedReservations[i], &incoming);
        });
    for (size_t i = 0; i < segmentCount; i++) eligibility[i][variant] = std::move(filtered[i]);
  }

  if constexpr (Structural) {
    preparedDomainVariants = op.domainVariants.prepareResetVariants(
        preparedDomainSources, eligibility, scoped, structuralFinish());
  } else {
    preparedDomainVariants = op.domainVariants.prepareResetVariants(preparedDomainSources, eligibility, scoped);
  }
  for (size_t variant = 1; variant < variantCount; variant++) {
    if (!consumingExtras[variant] || op.domainVariants.frame(variant) != DomainVariantPlan::Frame::INHERIT) continue;
    preparedDomainVariants.ready[variant] = 1;
    for (size_t i = 0; i < segmentCount; i++) {
      preparedDomainVariants.domains[i][variant] =
          std::move(eligibility[i][variant]).retainedWith(preparedRoutedReservations[i]);
    }
  }
}

template void TopDocsReq::CalcBase::prepareAndDispatch<false, false>(FanoutScope*);
template void TopDocsReq::CalcBase::prepareAndDispatch<true, false>(FanoutScope*);
template void TopDocsReq::CalcBase::prepareAndDispatch<false, true>(FanoutScope*);
template void TopDocsReq::CalcBase::prepareAndDispatch<true, true>(FanoutScope*);
template void TopDocsReq::CalcBase::prepareAndDispatch<false, false, DiversifyAdmission>(
    FanoutScope*);
template void TopDocsReq::CalcBase::prepareAndDispatch<true, false, DiversifyAdmission>(
    FanoutScope*);
template void TopDocsReq::CalcBase::prepareDomains<false>(FanoutScope*);
template void TopDocsReq::CalcBase::prepareDomains<true>(FanoutScope*);
template void TopDocsReq::CalcBase::prepareMainVariants<false>(FanoutScope*);
template void TopDocsReq::CalcBase::prepareMainVariants<true>(FanoutScope*);
template void TopDocsReq::CalcBase::prepareDomainQueryVariants<false>(std::span<DocSet* const>,
                                                                      FanoutScope*);
template void TopDocsReq::CalcBase::prepareDomainQueryVariants<true>(std::span<DocSet* const>,
                                                                     FanoutScope*);

}  // namespace luxir
