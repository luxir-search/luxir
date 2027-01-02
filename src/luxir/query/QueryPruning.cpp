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
#include "luxir/query/TermQuery.h"
#include "luxir/query/TermReadResolver.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/ReadScopeBinding.h"

namespace luxir {

namespace {

// Exact terms of a conjunction that a pin ceiling may make read by postings
// group windows; 0 when it cannot.
size_t windowTerms(Query& query, int32_t flags, const Query::PlanningContext& planning) {
  if (query.getKind() != QueryKind::BOOLEAN || TermReadResolver::disableWindowsForTests) return 0;
  auto* scope = currentReadScope();
  if (!scope || ReadScopeAccess(*scope).pinCeiling() == UINT64_MAX) return 0;
  return static_cast<BooleanQuery&>(query).windowedTermCount(planning, flags & Query::NEED_SCORES);
}

} // namespace

Query::Weight* Query::Context::createRootWeight(Query& query, int32_t flags, float multiplier) {
  if (!planning.pruning) planning.pruning = std::make_shared<QueryPruning>();
  auto& membership = planning.pruning->membership(query, planning, QueryPruning::rootProof(query, planning));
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
  const SegmentUse* rootUse = nullptr;
  if (emptyWeight) {
    if (mask.hasExactExclusions() && useReads && !useReads->independent) useReads->noteChildProof(mask);
    weight = pool.make<MatchNoDocsQuery::Weight>(*this, query, flags);
  } else if (topReader.hasCachedBaseImages() && !QueryPruning::disableForTests) {
    auto* previousMembership = std::exchange(cachedMembership, &mask);
    auto* previousUse = std::exchange(cachedRootUse, nullptr);
    auto restoreMembership = scope_guard([&] {
      cachedMembership = previousMembership;
      cachedRootUse = previousUse;
    });
    weight = !mask.proofFinal() || useReads || windowTerms(query, flags, planning)
        ? buildCachedUse(query, flags, multiplier, &mask)
        : buildDeferredWeight(query, flags, multiplier);
    rootUse = cachedRootUse;
    if (useReads && !useReads->independent) useReads->noteChildProof(mask);
  } else {
    weight = query.buildWeight(*this, flags, multiplier);
  }
  assert(!weight->needsPrepare() || mayPrepare);
  if (mask.prunesAny()) {
#ifndef NDEBUG
    weight->intrinsicMembership = &mask;
#endif
    if (!weight->membership) {
      weight->membership = rootUse ? rootUse : pool.make<SegmentUse>(SegmentUse{&mask});
    }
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
  // A typo query asks for the lists of many spellings, one after another. They are read together,
  // so it needs the frame that other queries skip when their segments are known.
  bool collect = query.getKind() == QueryKind::TYPO;
  if (collect && !useReads) {
    if (cachedMembership && cachedMembership->prunesAny() && !cachedRootUse) {
      cachedRootUse = pool.make<SegmentUse>(SegmentUse{cachedMembership});
    }
    return buildCachedUse(query, flags, multiplier, &planning.pruning->membership(query, planning).mask, cachedRootUse);
  }
  auto* previous = std::exchange(deferredOwner, &query);
  auto restore = scope_guard([&] { deferredOwner = previous; });
  if (!collect) return query.buildWeight(*this, flags, multiplier);
  auto& frame = *useReads;
  bool previousCollect = std::exchange(frame.collectStreams, true);
  auto restoreCollection = scope_guard([&] { frame.collectStreams = previousCollect; });
  return query.buildWeight(*this, flags, multiplier);
}

Query::Weight* Query::Context::buildCachedForward(Query& query, int32_t flags, float multiplier) {
  if (!useReads && cachedMembership && !cachedMembership->prunesAny())
    return buildDeferredWeight(query, flags, multiplier);
  return buildCachedChild(query, flags, multiplier, true);
}

Query::Weight* Query::Context::buildCachedChild(Query& query, int32_t flags, float multiplier, bool inheritsProof) {
  const SegmentUse* inherited = nullptr;
  if (useReads) {
    inherited = useReads->retain(pool);
  } else if (cachedMembership && cachedMembership->prunesAny()) {
    if (!cachedRootUse) cachedRootUse = pool.make<SegmentUse>(SegmentUse{cachedMembership});
    inherited = cachedRootUse;
  }
  auto kind = query.getKind();
  if (inheritsProof || kind == QueryKind::TERM) {
    auto* weight = buildDeferredWeight(query, flags, multiplier);
    if (!weight->membership) weight->membership = inherited;
    return weight;
  }
  auto* mask = planning.pruning->findMask(query, planning);
  if (mask && mask->proofFinal() && !mask->prunesAny()) {
    auto* weight = buildDeferredWeight(query, flags, multiplier);
    if (!weight->membership) weight->membership = inherited;
    return weight;
  }
  size_t requiredTerms = kind == QueryKind::BOOLEAN ? static_cast<BooleanQuery&>(query).requiredExactTermCount(planning) : 0;
  if (!mask && kind != QueryKind::PHRASE && !requiredTerms) mask = &planning.pruning->membership(query, planning).mask;
  return buildCachedUse(query, flags, multiplier, mask, inherited,
                        useReads ? useReads->bindingOwner : nullptr, requiredTerms);
}

Query::Weight* Query::Context::buildCachedUse(Query& query, int32_t flags, float multiplier,
                                             SegmentMask* mask, const SegmentUse* inherited,
                                             TermReadUse* bindingOwner, size_t requiredTermFacts) {
  TermReadUse pending(mask, inherited, query.getKind() != QueryKind::TERM, useReads, bindingOwner);
  skipCount(SkipStats::proofFrames);
  pending.collectRequiredTerms = requiredTermFacts != 0;
  if (!bindingOwner) {
    pending.windowTerms = windowTerms(query, flags, planning);
    if (pending.windowTerms) {
      pending.windowOwner = &query;
      if (flags & NEED_SCORES) {
        auto* lead = static_cast<const BooleanQuery&>(query).windowedScoredLead(planning);
        pending.windowLead = static_cast<const TermQuery*>(lead);
      }
    }
  }
  auto* previous = std::exchange(useReads, &pending);
  auto restore = scope_guard([&] { useReads = previous; });
  auto* weight = buildDeferredWeight(query, flags, multiplier);
  const bool haveWitness = !pending.absences.empty() || !pending.childProofs.empty();
  if (!mask) {
    // Resolving the last dictionary block can have projected this same use.
    mask = planning.pruning->findMask(query, planning);
    using Proof = QueryPruning::InitialProof;
    if (!mask && requiredTermFacts) {
      auto proof = pending.completedTermFacts == requiredTermFacts ? Proof::EXACT_TERMS : Proof::CATALOG;
      mask = &planning.pruning->membership(query, planning, proof).mask;
    } else if (!mask && (haveWitness || pending.needsCatalog || pending.phraseTermMissing)) {
      auto proof = pending.phraseTermMissing ? Proof::EMPTY : Proof::CATALOG;
      mask = &planning.pruning->membership(query, planning, proof).mask;
    }
    pending.setIntrinsic(mask);
  }
  if (mask && !mask->proofFinal() && haveWitness) {
    auto evidence = [&](const PlanningContext& space, size_t ord, std::string_view field, std::string_view term) {
      using Evidence = QueryPruning::TermEvidence;
      using Status = CachedTermInfo::SegmentStatus::Status;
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
      if (!mask->test(ord)) continue;
      if (std::ranges::any_of(pending.childProofs, [&](const auto* child) { return child->excludedExactly(ord); })
          || std::ranges::any_of(pending.absences, [&](const auto* witness) {
            auto facts = witness->cold->segments;
            return ord < facts.size() && facts[ord].status == CachedTermInfo::SegmentStatus::Status::ABSENT;
          })) {
        planning.pruning->refine(query, planning, *mask, ord, evidence, false);
      }
    }
  }
  if (mask && !mask->proofFinal()) mask->finishProof();
  if (pending.retained) pending.retained->settle(pool);
#ifndef NDEBUG
  if (mask && mask->prunesAny()) weight->intrinsicMembership = mask;
#endif
  if (!weight->membership) weight->membership = mask && mask->prunesAny() ? pending.retain(pool) : inherited;
  if (!bindingOwner) {
    termFacts.bindProducts(pending);
    for (auto* route = pending.routeHead; route; route = route->next) BooleanQuery::finishExclusionRouting(*route);
  }
  return weight;
}

void Query::Context::bindStagedFieldNorms(const Query& owner, CachedFieldInfo& field
#ifndef NDEBUG
                                         , const VerifiedRead* verified
#endif
                                         ) {
  if (deferredOwner != &owner || !useReads || useReads->independent || !useReads->defer) {
#ifndef NDEBUG
    if (verified && deferredOwner == &owner && !useReads) verified->checkProducts(FIELD_NORMS, consumerSegments);
#endif
    termFacts.bindFieldNorms(field, consumerSegments);
  } else if (useReads->holdsProducts() || useReads->collectStreams) {
    useReads->add(pool, field, nullptr, {}, FIELD_NORMS
#ifndef NDEBUG
                  , verified
#endif
                  );
  } else {
    auto effective = useReads->use.consumers(pool);
#ifndef NDEBUG
    if (verified) verified->checkProducts(FIELD_NORMS, effective);
#endif
    termFacts.bindFieldNorms(field, effective);
  }
}

void Query::Context::bindSelectedStreams(const Query& owner, std::span<StreamUse> products) {
  // Like a deferred word bind, an independent or standalone use binds here.
  auto* pending = waitsForTermReads(owner) && !useReads->independent ? useReads : nullptr;
  bool defer = pending && (pending->holdsProducts() || pending->collectsSettledProducts());
  auto members = pending && !defer ? pending->use.consumers(pool) : consumerSegments;
  for (auto& product : products) {
#ifndef NDEBUG
    auto term = product.term ? std::optional{product.key} : std::nullopt;
    if (verifyReadDeclarationsForTests) product.declaration = checkRead(product.field->segInfos.name(), term, product.wanted);
#endif
    if (defer) {
      pending->add(pool, *product.field, product.term, product.key, product.wanted
#ifndef NDEBUG
                   , product.declaration
#endif
                   , product.segments);
    } else {
      product.segments = product.segments.intersect(retainedReadMemory(), members);
#ifndef NDEBUG
      if (product.declaration && (!useReads || !useReads->independent))
        product.declaration->checkProducts(product.wanted, product.segments);
#endif
    }
  }
  if (!defer) termFacts.bindReadBatch(products);
}

Query::Weight* Query::Context::buildPreparationFilter(Query& query, int32_t flags, ReadEdge edge) {
  if (hasCatalogRestriction() || (topReader.hasCachedBaseImages() && query.getKind() != QueryKind::TERM)) {
#ifndef NDEBUG
    ReadVerification::EdgeScope verify(edge);
#endif
    return createRootWeight(query, flags);
  }
  return buildIndependentChild(*this, query, flags, edge);
}

Query::Weight* Query::Context::buildIndependentChild(Context& target, Query& query, int32_t flags,
                                                     [[maybe_unused]] ReadEdge edge) {
#ifndef NDEBUG
  ReadVerification::EdgeScope verify(edge);
#endif
  const bool cachedRoot = &target != this && target.topReader.hasCachedBaseImages();
  if (!cachedRoot && !useReads && !target.cachedMembership && target.consumerSegments.all()) {
    return query.buildWeight(target, flags);
  }
  auto* pending = useReads;
  auto* previous = std::exchange(target.useReads, pending);
  auto* previousOwner = std::exchange(target.deferredOwner, nullptr);
  auto previousSegments = std::exchange(target.consumerSegments, SegmentSet());
  auto* previousMembership = std::exchange(target.cachedMembership, nullptr);
  auto* previousUse = std::exchange(target.cachedRootUse, nullptr);
  bool independent = pending && std::exchange(pending->independent, true);
  auto restore = scope_guard([&] {
    if (pending) pending->independent = independent;
    target.useReads = previous;
    target.deferredOwner = previousOwner;
    target.consumerSegments = previousSegments;
    target.cachedMembership = previousMembership;
    target.cachedRootUse = previousUse;
  });
  return cachedRoot ? target.createRootWeight(query, flags) : query.buildWeight(target, flags);
}

void Query::Context::noteRelatedChildProof(const Query& child, const PlanningContext& source) {
  if (!useReads || !source.pruning) return;
  // The mask identifies ordinals to revisit. Only the relation can use its verdict.
  if (auto* mask = source.pruning->findMask(child, source)) useReads->noteChildProof(*mask);
}

QueryPruning::Membership& QueryPruning::membership(const Query& query, const Query::PlanningContext& planning,
                                                   InitialProof proof) {
  auto segments = planning.topReader.segments();
  auto found = membershipMemo.find({&planning, &query});
  if (found != membershipMemo.end()) return found->second;
  SegmentMask mask(segments.size());
  bool describe = planning.proofNotes || planning.profiles;
  if (proof == InitialProof::EMPTY && !describe) {
    mask.finishCatalog();
    for (size_t i = 0; i < segments.size(); ++i) mask.excludeExact(i);
    mask.finishProof();
  } else if ((proof != InitialProof::EXACT_TERMS || describe) && !disableForTests) {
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
  if (!mask.proofFinal()) mask.finishCatalog();
  skipCount(SkipStats::proofMemoEntries);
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
  // record() resolved the field, so its memo holds the physical name.
  auto name = fields.find(field)->second->name();
  std::string key(name);
  key.append(1, '\0').append(term);
  auto& answers = pruning.membershipProofs[std::move(key)];
  if (answers.empty()) answers.resize(planning.topReader.segments().size());
  auto& answer = answers[(size_t)ord];
  // A described proof asks again for its label.
  if (answer == 0 || (answer == 1 && reason != nullptr)) {
    answer = segment.membershipProvesAbsent(name, term, pruning.failedOverlays, reason) ? 1 : 2;
  }
  return answer == 1;
}

std::optional<const DecodedFieldRecord*> CatalogSummaryView::record(std::string_view field) const {
  skipCount(SkipStats::catalogVisits);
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
  bool proven = segment.membershipProvesAbsent(field.segInfos.name(), term, failedOverlays);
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
