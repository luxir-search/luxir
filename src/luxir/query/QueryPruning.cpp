// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/QueryPruning.h"

#include <format>
#include <stdexcept>

#include "luxir/query/BooleanQuery.h"
#include "luxir/query/CatalogPredicates.h"
#include "luxir/query/MatchNoDocsQuery.h"
#include "luxir/query/CatalogSummaryView.h"
#include "luxir/query/Query.h"
#include "luxir/query/ReadDeclarer.h"

namespace luxir {

Query::Weight* Query::Context::createRootWeight(Query& query, int32_t flags, float multiplier) {
  if (!planning.pruning) planning.pruning = std::make_shared<QueryPruning>();
  auto& membership = planning.pruning->membership(query, planning);
  auto& mask = membership.mask;
  bool firstWeight = !std::exchange(membership.weightAttempted, true);
  bool mayPrepare = query.mayRequirePreparation();
  bool emptyWeight = !mayPrepare && mask.none();
#ifndef NDEBUG
  ReadVerification::RootScope verify(query, planning, flags, multiplier, emptyWeight);
#endif
  auto previousSegments = std::exchange(consumerSegments, mask.consumers());
  auto restoreSegments = scope_guard([&] { consumerSegments = previousSegments; });
  Query::Weight* weight;
  if (emptyWeight) {
    if (mask.hasExactExclusions() && rootReads) rootReads->noteChildProof(mask);
    weight = pool.make<MatchNoDocsQuery::Weight>(*this, query, flags);
  } else if (topReader.hasCachedBaseImages() && !QueryPruning::disableForTests) {
    auto* previousMembership = std::exchange(cachedMembership, &mask);
    auto restoreMembership = scope_guard([&] { cachedMembership = previousMembership; });
    weight = !mask.proofFinal() || rootReads
        ? buildCachedRoot(query, flags, multiplier, mask)
        : buildDeferredWeight(query, flags, multiplier);
    if (rootReads) rootReads->noteChildProof(mask);
  } else {
    weight = query.buildWeight(*this, flags, multiplier);
  }
  assert(!weight->needsPrepare() || mayPrepare);
  if (mask.prunesAny()) {
    weight->membership = &mask;
    if (firstWeight && planning.proofNotes) {
      auto segments = planning.topReader.segments();
      if (emptyWeight) {
        planning.proofNotes->push_back(std::format("op {}: empty weight for the collection (segment 0, {})",
            planning.opName, weight->proofReason(segments.front())));
      } else {
        for (const auto& segment : segments) {
          if (weight->provenEmpty(segment)) planning.proofNotes->push_back(std::format(
              "op {}: pruned segment {} (ord {}): {}", planning.opName, segment.segInfo.seg_id,
              segment.ord, weight->proofReason(segment)));
        }
      }
    }
  }
  return weight;
}

Query::Weight* Query::Context::buildDeferredWeight(Query& query, int32_t flags, float multiplier) {
  auto* previous = std::exchange(deferredOwner, &query);
  auto restore = scope_guard([&] { deferredOwner = previous; });
  return query.buildWeight(*this, flags, multiplier);
}

Query::Weight* Query::Context::buildCachedRoot(Query& query, int32_t flags, float multiplier,
                                              SegmentMask& mask) {
  RootTermReads pending(mask, query.getKind() != QueryKind::TERM, rootReads);
  auto* previous = std::exchange(rootReads, &pending);
  auto restore = scope_guard([&] { rootReads = previous; });
  auto* weight = buildDeferredWeight(query, flags, multiplier);
  if (!mask.proofFinal() && (!pending.absences.empty() || !pending.childProofs.empty())) {
    auto evidence = [&](const PlanningContext& space, size_t ord, std::string_view field, std::string_view term) {
      using Evidence = QueryPruning::TermEvidence;
      using Status = CachedTermInfo::SegmentFacts::Status;
      auto absent = [&](const TermFactsCache& cache) {
        auto* facts = cache.exactFacts(ord, field, term);
        return facts && facts->status == Status::ABSENT;
      };
      if (&space == &planning && absent(termFacts)) return Evidence::ABSENT;
      if (space.sharedTermFacts && *space.sharedTermFacts) {
        auto& shared = **space.sharedTermFacts;
        if ((&space != &planning || &shared != &termFacts) && absent(shared)) return Evidence::ABSENT;
      }
      // A private child can supply facts its planning space does not publish.
      for (auto* cache : pending.witnessCaches) {
        if (cache != &termFacts && &cache->ownerReader() == &space.topReader && absent(*cache)) return Evidence::ABSENT;
      }
      return Evidence::POSSIBLE;
    };
    for (const auto& segment : topReader.segments()) {
      size_t ord = (size_t)segment.ord;
      if (!mask.test(ord)) continue;
      if (std::ranges::any_of(pending.childProofs, [&](const auto* child) { return child->excludedExactly(ord); })
          || std::ranges::any_of(pending.absences, [&](const auto* witness) {
            auto facts = witness->cold->segments;
            return ord < facts.size() && facts[ord].status == CachedTermInfo::SegmentFacts::Status::ABSENT;
          })) {
        planning.pruning->refine(query, planning, mask, ord, evidence, false);
      }
    }
  }
  if (!mask.proofFinal()) mask.finishProof();
  termFacts.bindProducts(pending);
  for (auto* route = pending.routeHead; route; route = route->next) BooleanQuery::finishExclusionRouting(*route);
  return weight;
}

Query::Weight* Query::Context::buildPreparationFilter(Query& query, int32_t flags) {
  if (hasCatalogRestriction()) return createRootWeight(query, flags);
  return buildIndependentChild(*this, query, flags);
}

Query::Weight* Query::Context::buildIndependentChild(Context& target, Query& query, int32_t flags) {
  if (!rootReads && !target.cachedMembership && target.consumerSegments.all()) return query.buildWeight(target, flags);
  auto* pending = rootReads;
  auto* previous = std::exchange(target.rootReads, pending);
  auto* previousOwner = std::exchange(target.deferredOwner, nullptr);
  auto previousSegments = std::exchange(target.consumerSegments, SegmentSet());
  auto* previousMembership = std::exchange(target.cachedMembership, nullptr);
  bool independent = pending && std::exchange(pending->independent, true);
  auto restore = scope_guard([&] {
    if (pending) pending->independent = independent;
    target.rootReads = previous;
    target.deferredOwner = previousOwner;
    target.consumerSegments = previousSegments;
    target.cachedMembership = previousMembership;
  });
  return query.buildWeight(target, flags);
}

QueryPruning::Membership& QueryPruning::membership(const Query& query, const Query::PlanningContext& planning) {
  auto found = membershipMemo.find({&planning, &query});
  if (found != membershipMemo.end()) return found->second;
  auto segments = planning.topReader.segments();
  SegmentMask mask(segments.size());
  if (!disableForTests) {
    bool describe = planning.proofNotes || planning.profiles;
    std::string reason;
    for (const auto& segment : segments) {
      reason.clear();
      CatalogSummaryView view(*this, planning, segment.ord, describe ? &reason : nullptr);
      if (query.mayMatch(view) != Query::MatchState::EMPTY) continue;
      size_t ord = (size_t)segment.ord;
      mask.excludeCatalog(ord);
      if (describe) {
        if (mask.reasons.empty()) mask.reasons.resize(segments.size());
        mask.reasons[ord] = reason;
      }
    }
  }
  mask.finishCatalog();
  return membershipMemo.emplace(PlanKey{&planning, &query}, Membership{std::move(mask)}).first->second;
}

QueryPruning::Verdict QueryPruning::refine(const Query& query, const Query::PlanningContext& planning,
    SegmentMask& mask, size_t segment, const ExactEvidence& evidence, bool checkPending) {
  if (!mask.test(segment)) return Verdict::EMPTY;
  if (checkPending && query.mayMatch(CatalogSummaryView(*this, planning, (int32_t)segment, nullptr, &evidence, true))
      != Query::MatchState::EMPTY) return Verdict::POSSIBLE;
  bool describe = planning.proofNotes || planning.profiles;
  std::string reason;
  if (query.mayMatch(CatalogSummaryView(*this, planning, (int32_t)segment, describe ? &reason : nullptr, &evidence))
      == Query::MatchState::EMPTY) {
    // The first demand probe can reenter planning and settle this mask.
    if (mask.test(segment)) {
      mask.excludeExact(segment);
      if (describe) {
        if (mask.reasons.empty()) mask.reasons.resize(planning.topReader.segments().size());
        mask.reasons[segment] = std::move(reason);
      }
    }
    return Verdict::EMPTY;
  }
  return checkPending ? Verdict::PENDING : Verdict::POSSIBLE;
}

bool CatalogSummaryView::membershipExcludes(std::string_view field, std::string_view term) const {
  const auto& segment = planning.topReader.segments()[(size_t)ord];
  if (QueryPruning::disableForTests || !segment.hasTermMembership() || !record(field).value_or(nullptr)) return false;
  // record() resolved the field, so its memo holds the physical name. A term is
  // asked about once per segment and field for the request.
  std::string key(fields.find(field)->second->name());
  key.append(1, '\0').append(term).append(1, '\0').append((const char*)&ord, sizeof(ord));
  auto [entry, inserted] = pruning.membershipProofs.try_emplace(std::move(key));
  if (inserted) {
    std::string label;
    entry->second.absent = segment.membershipProvesAbsent(fields.find(field)->second->name(), term, &label);
    entry->second.label = std::move(label);
  }
  if (entry->second.absent && reason != nullptr) reason->assign(entry->second.label);
  return entry->second.absent;
}

std::optional<const DecodedFieldRecord*> CatalogSummaryView::record(std::string_view field) const {
  auto [entry, inserted] = fields.try_emplace(field);
  try {
    if (inserted) {
      auto lookup = planning.topReader.lookupField(field);
      if (!lookup.mismatchedSchemaType) entry->second = lookup.segments;
    }
    if (entry->second) return entry->second->at((size_t)ord);
  } catch (const std::runtime_error&) {
    // An unreadable catalog offers no proof. Execution reports its own errors.
  }
  return std::nullopt;
}

bool TermFactsCache::membershipAbsent(CachedFieldInfo& field, size_t segnum, std::string_view term, CachedTermInfo* node) {
  const auto& segment = reader.segments()[segnum];
  if (QueryPruning::disableForTests || !segment.hasTermMembership() || field.segInfos.at(segnum) == nullptr) return false;
  uint8_t* memo = nullptr;
  if (node != nullptr) {
    // Allocated while the term entry is still below any savepoint that may be rewound.
    auto& answers = node->coldState(pool).membershipAbsence;
    if (answers.empty()) answers = pool.make_span_zeroed<uint8_t>(numSegments());
    memo = &answers[segnum];
    if (*memo != 0) return *memo == 1;
  }
  bool proven = segment.membershipProvesAbsent(field.segInfos.name(), term);
  if (memo != nullptr) *memo = proven ? 1 : 2;
  return proven;
}

bool TermFactsCache::termAbsent(CachedFieldInfo& field, size_t segnum, std::string_view term, CachedTermInfo* node) {
  if (QueryPruning::disableForTests) return false;
  if (!proof::recordExcludesTerm(field.segInfos.at(segnum), term) && !membershipAbsent(field, segnum, term, node)) {
    return false;
  }
  // Staged fields keep no dictionary cursors; their lookups verify proofs themselves.
  if (QueryPruning::verifyTermAbsenceForTests && !field.staged()) {
    auto* terms = getTermsEnum(field, segnum);
    if (terms && terms->seek(term)) {
      throw std::logic_error(std::format("term '{}' of field '{}' found in segment {} proven to lack it",
                                         term, field.segInfos.name(), segnum));
    }
  }
  return true;
}

} // namespace luxir
