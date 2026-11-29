// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/ReadDeclarer.h"
#include "DomainVariantPlan.h"
#include "luxir/search/SearchOverrides.h"

namespace luxir {

bool DomainVariantPlan::segmentLocal(bool selectionInPath) const {
  if (selectionInPath) return false;
  for (const auto& source : querySources) {
    if (!source.query->recoverableAsPredicate() || source.weight->needsPrepare()) return false;
  }
  return true;
}

DomainHandle DomainVariantPlan::account(DomainHandle domain, RequestMemTracker& tracker,
                                        std::string_view detail) {
  if (!domain.get() || domain.isCharged()) return domain;
  auto charge = std::make_shared<DomainCharge>(tracker, domain.get()->ramBytesUsed(), detail);
  return freeze(std::move(domain).chargedWith(std::move(charge)));
}

DomainHandle DomainVariantPlan::composeTracked(std::vector<DomainHandle> parts, RequestMemTracker& tracker) {
  std::vector<DomainHandle> distinct;
  DomainHandle identity;
  if (!parts.empty()) identity = DomainHandle().scopedLike(parts[0]);
  for (auto& part : parts) {
    part.assertSameScope(identity);
    if (!part.get()) continue;
    if (std::ranges::any_of(distinct, [&](const auto& old) { return old.get() == part.get(); })) continue;
    distinct.push_back(std::move(part));
  }
  if (distinct.empty()) return identity;
  bool intersection = distinct.size() > 1;
  auto result = compose(std::move(distinct));
  if (intersection && result.ownsStorage()) return account(std::move(result), tracker, "composed segment domain");
  return result;
}

std::vector<DomainHandle> DomainVariantPlan::produceSegment(const SegmentSources& sources,
                                                            DomainHandle inherited, DomainHandle resetBase,
                                                            std::span<const DomainHandle> variantBases,
                                                            std::optional<Frame> onlyFrame) const {
  assert(segmentLocal());
  auto scoped = [&](size_t source, DomainHandle base, Frame) {
    return sources.resolve(*sourceWeight(source), segmentSourceUse(source), std::move(base));
  };
  // A parent-filtered reset can have different bases per variant.
  if (!variantBases.empty()) {
    return produceSegment(std::move(inherited), std::move(resetBase), scoped, sources.tracker,
                          {}, {}, variantBases, onlyFrame);
  }
  std::vector<std::optional<DomainHandle>> resolved(sourceCount() * 2);
  auto resolve = [&](size_t source, DomainHandle base, Frame kind) {
    auto& value = resolved[source * 2 + (kind == Frame::RESET)];
    if (!value) value = scoped(source, std::move(base), kind);
    return *value;
  };
  return produceSegment(std::move(inherited), std::move(resetBase), resolve, sources.tracker, {}, {}, {}, onlyFrame);
}

DocSet* DomainVariantPlan::SegmentSources::membership(
    Query::Weight& weight, FilterCache::Use* use, const QueryPrep::PreparedSource* prepared) const {
  auto route = domainSourceRouteForTests;
  if (route == DomainSourceRoute::PER_DOMAIN || use == nullptr
      || use->scope() == FilterKeyScope::READER_STABLE
      || weight.needsPrepare() || weight.needsScores() || weight.allowsPruning()
      || (prepared && prepared->prepared)) {
    return nullptr;
  }

  assert(&planning.topReader == &reader);
  size_t ord = (size_t)segment.ord;
  use->enableRoutedAccounting(ord, tracker, "segment domain source");
  auto probe = use->probe(ord);
  using Kind = FilterCache::Probe::Kind;
  if (probe.kind() == Kind::HIT) {
    if (domainSourceStatsForTests) domainSourceStatsForTests->borrows++;
    return probe.docSet();
  }
  if (probe.kind() == Kind::BYPASS) {
    if (QueryPrep::disableFilterOwnForTests) return nullptr;
    if (route == DomainSourceRoute::AUTO && probe.rentDomainOnce()) {
      if (domainSourceStatsForTests) domainSourceStatsForTests->rents++;
      return nullptr;
    }
  }

  auto* raw = QueryPrep::populateRawFilter(weight, nullptr, segment, *use, probe);
  assert(raw);
  if (domainSourceStatsForTests) domainSourceStatsForTests->buys++;
  return raw;
}

DomainHandle DomainVariantPlan::SegmentSources::resolve(
    Query::Weight& weight, FilterCache::Use* use, DomainHandle base,
    const QueryPrep::PreparedSource* prepared) const {
  auto* domain = base.get(segment);
  if ((domain && domain->card() == 0) || weight.matchesAllDocs()) return freeze(std::move(base));

  DomainHandle result;
  if (membership(weight, use, prepared)) {
    result = use->effectiveDomain((size_t)segment.ord, reader, domain);
    // Owned intersections are charged here. The Use accounts for its own sets.
    if (result.isDeliverable()) result = account(std::move(result), tracker, "scoped segment source");
    else result = std::move(result).pinnedWith(planning.filterUses);
  } else {
    auto docs = QueryPrep::materialize(weight, prepared ? prepared->prepared.get() : nullptr,
                                      segment, domain ? domain : segment.liveDocSet());
    result = account(DomainHandle(std::move(docs)).scoped(segment), tracker, "scoped segment source");
  }
  assert(result.isDeliverable());
  assert(!domain || result.get());
  return freeze(std::move(result));
}

int64_t DomainVariantPlan::SegmentSources::count(
    Query::Weight& weight, FilterCache::Use* use, const DomainHandle& base,
    const QueryPrep::PreparedSource* prepared) const {
  auto* domain = base.get(segment);
  if (domain && domain->card() == 0) return 0;
  if (weight.matchesAllDocs()) return domain ? domain->card() : segment.numLive();
  if (!domain) domain = segment.liveDocSet();

  if (auto* raw = membership(weight, use, prepared)) {
    // Domains carry liveness, so raw membership counts without a live-composed set.
    assert(!domain || !segment.hasDeletes()
           || DocSet::intersectionCard(domain, segment.liveDocSet()) == domain->card());
    return domain ? DocSet::intersectionCard(raw, domain) : raw->card();
  }

  auto guard = MemPool::threadLocalPoolGuard();
  auto& source = prepared ? prepared->segmentSource() : static_cast<Query::SegmentSource&>(weight);
  auto* supplier = source.scorerSupplier(guard.pool(), segment);
  return QueryPrep::countSegment(guard.pool(), supplier, domain, segment.maxDoc());
}

std::shared_ptr<DomainVariantPlan::Reservation> DomainVariantPlan::reservePreparedWindow(
    RequestMemTracker& tracker, const Query::Weight::PreparedWeight& window) {
  size_t bytes = window.retainedBytes();
  return bytes ? std::make_shared<Reservation>(tracker, bytes, "domain prepared window") : nullptr;
}

std::vector<QueryPrep::PreparedSource> DomainVariantPlan::preparePredicates(
    Query::Weight::PrepareContext& live) const {
  std::vector<QueryPrep::PreparedSource> result(sourceCount());
  std::vector<size_t> sources;
  std::vector<Query::Weight*> weights;
  std::vector<FilterCache::Use*> uses;
  for (size_t source = 0; source < sourceCount(); source++) {
    result[source].weight = sourceWeight(source);
    result[source].cacheUse = sourceUse(source);
    // Predicate membership can be prepared once over the live reader, then
    // restricted to any incoming domain by the segment consumer.
    if (sourceWeight(source)->needsPrepare() && !sourceWeight(source)->consumesDomain()) {
      sources.push_back(source);
      weights.push_back(sourceWeight(source));
      uses.push_back(sourceUse(source));
    }
  }
  auto prepared = QueryPrep::prepareFilterSources(weights, uses, live);
  for (size_t i = 0; i < sources.size(); i++) result[sources[i]] = std::move(prepared[i]);
  return result;
}

std::span<const DomainHandle> DomainVariantPlan::ScopedSources::resolve(
    size_t source, std::span<const DomainHandle> base) {
  auto segments = reader.segments();
  assert(base.size() == segments.size());
  for (const auto& group : groups) {
    if (group.source != source) continue;
    size_t i = 0;
    while (i < segments.size()
           && sameEffectiveDomain(group.base[i].get(), base[i].get(segments[i]), segments[i].maxDoc())) {
      i++;
    }
    if (i == segments.size()) return group.matches;
  }

  std::vector<DocSet*> views;
  views.reserve(base.size());
  bool canonical = true;
  for (size_t i = 0; i < base.size(); i++) {
    auto* docs = base[i].get(segments[i]);
    views.push_back(docs);
    canonical &= docs == segments[i].liveDocSet();
  }
  Query::Weight::PrepareContext context{reader, views, fanout, warnings};
  std::array weights{plan.sourceWeight(source)};
  // Only a canonical live base may read or publish reader-stable membership.
  // Materialization for every other base stays inside this request's group.
  std::array uses{canonical ? plan.sourceUse(source) : nullptr};
  // Admit the whole group before prepare, which can allocate across leaves.
  auto reservations = reserveSegments();
  std::shared_ptr<Reservation> windowCharge;
  auto prepared = QueryPrep::prepareFilterSources(weights, uses, context);
  if (prepared[0].prepared) windowCharge = reservePreparedWindow(tracker, *prepared[0].prepared);
  // Prepared sources can delegate release to shared query state. The caller
  // owns its release protocol. This group's window dies here.
  return groups.emplace_back(Group{source, {base.begin(), base.end()},
      materialize(prepared[0].segmentSource(), base, reservations)}).matches;
}

std::vector<std::shared_ptr<DomainVariantPlan::Reservation>> DomainVariantPlan::ScopedSources::reserveSegments() const {
  auto segments = reader.segments();
  std::vector<std::shared_ptr<Reservation>> reservations;
  reservations.reserve(segments.size());
  for (const auto& segment : segments) reservations.push_back(reserve(segment));
  return reservations;
}

std::vector<DomainHandle> DomainVariantPlan::ScopedSources::materialize(
    Query::SegmentSource& source, std::span<const DomainHandle> base) const {
  return materialize(source, base, reserveSegments());
}

std::vector<DomainHandle> DomainVariantPlan::ScopedSources::materialize(
    Query::SegmentSource& source, std::span<const DomainHandle> base,
    std::span<const std::shared_ptr<Reservation>> reservations) const {
  auto segments = reader.segments();
  assert(base.size() == segments.size());
  std::vector<DomainHandle> result;
  result.reserve(base.size());
  for (size_t i = 0; i < base.size(); i++) {
    auto docs = QueryPrep::materialize(source, segments[i], base[i].get(segments[i]));
    auto matches = canonicalLiveDomain(freeze(DomainHandle(std::move(docs)).scoped(segments[i])));
    const auto& reservation = reservations[i];
    if (matches.ownsStorage()) reservation->grow(matches.get()->ramBytesUsed());
    result.push_back(structural ? std::move(matches).chargedWith(reservation)
                                : std::move(matches).retainedWith(reservation));
  }
  return result;
}

DomainVariantPlan::PreparedResetVariants DomainVariantPlan::prepareResetVariants(
    const std::vector<QueryPrep::PreparedSource>& preparedSources,
    const std::vector<std::vector<DomainHandle>>& eligibility,
    ScopedSources& scoped, const Finish& finish) const {
  assert(preparedSources.size() == sourceCount());
  PreparedResetVariants result{
      std::vector(eligibility.size(), std::vector<DomainHandle>(variantCount())),
      std::vector<uint8_t>(variantCount())};
  for (size_t variant = 1; variant < variantCount(); variant++) {
    if (frame(variant) != Frame::RESET) continue;
    size_t source = resetSource(variant);
    bool consumes = sourceWeight(source)->consumesDomain();
    if (!consumes && !finish && !hasConsumingExtras(variant)) continue;

    std::vector<DomainHandle> base;
    base.reserve(eligibility.size());
    for (const auto& row : eligibility) base.push_back(row[variant]);
    std::vector<DomainHandle> matches;
    if (consumes) {
      auto selected = scoped.resolve(source, base);
      matches.assign(selected.begin(), selected.end());
    } else {
      matches = scoped.materialize(preparedSources[source].segmentSource(), base);
    }
    if (finish) matches = finish(std::move(matches));
    for (size_t i = 0; i < matches.size(); i++) result.domains[i][variant] = std::move(matches[i]);
    result.ready[variant] = 1;
  }
  return result;
}

std::vector<DomainHandle> DomainVariantPlan::ScopedSources::filter(
    std::span<const size_t> sources, std::span<const DomainHandle> base, Predicate predicate) {
  if (sources.empty()) return {base.begin(), base.end()};
  std::vector<std::vector<DomainHandle>> parts;
  parts.reserve(base.size());
  for (const auto& domain : base) parts.push_back({domain});
  for (size_t source : sources) {
    auto* weight = plan.sourceWeight(source);
    if (weight->matchesAllDocs()) continue;
    if (weight->consumesDomain()) {
      auto selected = resolve(source, base);
      for (size_t i = 0; i < base.size(); i++) parts[i].push_back(selected[i]);
    } else {
      for (size_t i = 0; i < base.size(); i++) parts[i].push_back(predicate(source, i, base[i]));
    }
  }
  std::vector<DomainHandle> result;
  result.reserve(base.size());
  for (auto& segment : parts) result.push_back(composeTracked(std::move(segment), tracker));
  return result;
}

std::vector<std::vector<DomainHandle>> DomainVariantPlan::produceBucketDomains(
    IndexReader& reader, Query::PlanningContext& planning, std::span<const DomainHandle> inherited,
    std::span<const DomainHandle> resetBase, FanoutScope* fanout, ExecutionWarnings* warnings,
    RequestMemTracker& tracker, const Finish& finish) const {
  auto segments = reader.segments();
  assert(inherited.size() == segments.size() && resetBase.size() == segments.size());
  std::vector<DocSet*> live;
  for (auto& segment : segments) live.push_back(segment.liveDocSet());
  Query::Weight::PrepareContext context{reader, live, fanout, warnings};
  std::vector<std::shared_ptr<Reservation>> charges;
  auto prepared = preparePredicates(context);
  for (const auto& source : prepared) {
    if (source.prepared) charges.push_back(reservePreparedWindow(tracker, *source.prepared));
  }
  for (size_t i = 0; i < segments.size(); i++) {
    planning.filterUses->enableRoutedAccounting(i, tracker, "bucket domain sources");
  }
  auto predicate = [&](size_t source, size_t segment, const DomainHandle& base) {
    SegmentSources sources{reader, planning, segments[segment], tracker};
    return sources.resolve(*sourceWeight(source), segmentSourceUse(source), base, &prepared[source]);
  };
  // Predicate results can be shared by all resets, even when a local
  // selection has to run on a narrower, parent-filtered base.
  std::vector<std::vector<DomainHandle>> resetPredicates(sourceCount());
  auto resetPredicate = [&](size_t source, size_t segment, const DomainHandle&) {
    auto& sets = resetPredicates[source];
    if (sets.empty()) {
      sets.reserve(segments.size());
      for (size_t i = 0; i < segments.size(); i++) sets.push_back(predicate(source, i, resetBase[i]));
    }
    return sets[segment];
  };
  auto reserve = [&](const IndexReader::Segment& segment) {
    return std::make_shared<Reservation>(tracker, 0, "bucket domain source segment " + std::to_string(segment.ord));
  };
  ScopedSources scoped(*this, reader, fanout, warnings, tracker, reserve, true);
  std::vector<DomainHandle> parentFiltered;
  if (!bucketResetFilters.empty()) parentFiltered = scoped.filter(bucketResetFilters, resetBase, resetPredicate);
  std::vector<std::vector<DomainHandle>> domains(segments.size(), std::vector<DomainHandle>(variantCount()));
  for (size_t i = 0; i < segments.size(); i++) domains[i][0] = inherited[i];
  for (size_t variant = 1; variant < variantCount(); variant++) {
    bool inherit = frame(variant) == Frame::INHERIT;
    auto base = inherit ? inherited
        : variants[variant - 1].bucketParentFilters ? std::span<const DomainHandle>(parentFiltered) : resetBase;
    auto filtered = scoped.filter(extraSources(variant), base,
        inherit ? ScopedSources::Predicate(predicate) : ScopedSources::Predicate(resetPredicate));
    for (size_t i = 0; i < segments.size(); i++) domains[i][variant] = std::move(filtered[i]);
  }

  auto resets = prepareResetVariants(prepared, domains, scoped, finish);
  for (size_t variant = 1; variant < variantCount(); variant++) {
    if (frame(variant) != Frame::RESET) continue;
    for (size_t i = 0; i < segments.size(); i++) {
      domains[i][variant] = resets.ready[variant] ? std::move(resets.domains[i][variant])
          : canonicalLiveDomain(predicate(resetSource(variant), i, domains[i][variant]));
    }
  }
  return domains;
}

bool DomainVariantPlan::addChild(std::string_view key, std::function_ref<bool(size_t)> excluded,
                                 const QuerySpec* resetQuery, bool applyParentFilters,
                                 std::span<const QuerySpec> extraFilters) {
  Frame frame = resetQuery == nullptr ? Frame::INHERIT : Frame::RESET;
  std::vector<uint64_t> included((filterCount + 63) >> 6, 0);
  if (frame == Frame::INHERIT || applyParentFilters) {
    for (size_t i = 0; i < filterCount; i++) {
      if (!excluded(i)) included[i >> 6] |= 1ULL << (i & 63);
    }
  }

  Variant candidate;
  candidate.frame = frame;
  candidate.bucketParentFilters = applyParentFilters && !bucketResetFilters.empty();
  candidate.included = std::move(included);
  if (frame == Frame::INHERIT) {
    candidate.inheritBase = internInheritBase(candidate.included);
  } else {
    candidate.resetSource = internSource(*resetQuery);
  }
  candidate.extraSources.reserve(extraFilters.size());
  for (const auto& filter : extraFilters) {
    candidate.extraSources.push_back(internSource(filter));
  }

  if (candidate.frame == Frame::INHERIT && candidate.inheritBase == 0 && candidate.extraSources.empty()) {
    childRoutes.push_back({key, 0});
    return false;
  }

  auto found = std::find_if(variants.begin(), variants.end(), [&](const Variant& variant) {
    return variant.frame == candidate.frame && variant.included == candidate.included &&
           variant.resetSource == candidate.resetSource && variant.bucketParentFilters == candidate.bucketParentFilters &&
           variant.extraSources == candidate.extraSources;
  });
  size_t variant;
  bool created = found == variants.end();
  if (created) {
    if (variants.size() >= MAX_NON_DEFAULT_VARIANTS) {
      bool domainOverride = resetQuery != nullptr || !extraFilters.empty();
      throw std::runtime_error("op '" + std::string(key) +
                               (domainOverride ? "': domain variant cap 64 exceeded"
                                               : "': routed filter variant cap 64 exceeded"));
    }
    variants.push_back(std::move(candidate));
    if (resetQuery != nullptr || !extraFilters.empty()) {
      domainOverrideCount++;
    }
    variant = variants.size();
  } else {
    variant = (size_t)(found - variants.begin()) + 1;
  }
  childRoutes.push_back({key, (uint8_t)variant});
  return created;
}

void DomainVariantPlan::declareReads(ReadDeclarer& reads, Query::PlanningContext& planning,
                                     int32_t requestFlags) const {
  int32_t flags = Query::membershipWeightFlags(requestFlags);
  for (const auto& source : querySources) reads.root(*source.query, planning, flags);
}

void DomainVariantPlan::buildWeights(Query::Context& context, Query::PlanningContext& planning,
                                     int32_t requestFlags) {
  int32_t filterFlags = Query::membershipWeightFlags(requestFlags);
  for (auto& source : querySources) {
    source.weight = context.createRootWeight(*source.query, filterFlags);
    source.use = planning.getFilterUse(*source.query);
  }
}

}  // namespace luxir
