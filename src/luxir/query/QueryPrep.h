// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>
#include "Query.h"
#include "DocSetBulkScorer.h"
#include "WindowFillBulkScorer.h"
#include "luxir/search/DocSet.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/thread.h"

namespace luxir::QueryPrep {

inline bool disableDirectPostingsMaterializationForTests = false;
inline bool disableWholeMembershipPlanForTests = false;
inline bool disableWholeMembershipBypassReuseForTests = false;
inline bool disableCanonicalCountFactsForTests = false;
inline bool disableProhibitedCacheForTests = false;
// A/B toggle: restore request-local sparse batch materialization on cache
// bypass instead of preserving the postings supplier as the gather feed.
inline bool disableSparseBatchPostingsFeedForTests = false;

inline std::optional<int64_t> supplierCount(Query::ScorerSupplier* supplier) {
  if (supplier == nullptr) return 0;
  Query::ScorerSupplier::BulkScorerContext context;
  context.requireConstantCount = true;
  auto plan = supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, context);
  return plan.hasConstantCount() ? std::optional<int64_t>(plan.constantCount) : std::nullopt;
}

// Lets countSegment split a count as countMatches does.
struct CountSplit {
  FanoutScope* tg;
  Query::Weight& weight;  // the supplier's source
  IndexReader::Segment& segment;
};
// Count one unscored segment under its effective domain without retaining matches.
int64_t countSegment(MemPool& pool, Query::ScorerSupplier* supplier,
                     DocSet* domain, int32_t maxDoc, const CountSplit* split = nullptr);
// The same with the supplier's plan for COUNT_WINDOWS already made.
int64_t countSegment(MemPool& pool, Query::ScorerSupplier& supplier, const Query::ScorerSupplier::BulkPlan& plan,
                     DocSet* domain, int32_t maxDoc, DocSetBuilder* builder = nullptr,
                     const CountSplit* split = nullptr);

// Counts a segment's matches with a fresh COUNT_WINDOWS bulk scorer or a fresh
// unscored pull scorer (exactly one is set).
struct MatchCounter {
  BulkScorer* bulk = nullptr;
  Query::Scorer* scorer = nullptr;
};

int32_t segmentParts(const FanoutScope* tg, int32_t maxDoc);

// Fan-out starts at the last child, so reverse the indices to walk docs forward.
inline std::pair<int32_t, int32_t> segmentPartRange(int32_t maxDoc, int32_t parts, size_t begin, size_t end) {
  return {DomainPart{parts - (int32_t)end, parts}.docs(maxDoc).first,
          DomainPart{parts - (int32_t)begin - 1, parts}.docs(maxDoc).second};
}

class SegmentShare {
  IndexReader::Segment& segment;
  Query::Weight* first = nullptr;
  Query::Weight* second = nullptr;

public:
  explicit SegmentShare(IndexReader::Segment& segment) : segment(segment) {}
  ~SegmentShare() { reset(); }

  bool start(Query::Weight& weight, Query::Weight* exact = nullptr) noexcept {
    first = &weight;
    second = exact != first ? exact : nullptr;
    if (first->shareSegment(segment) && (!second || second->shareSegment(segment))) return true;
    reset();
    return false;
  }

  void reset() noexcept {
    if (second) std::exchange(second, nullptr)->unshareSegment(segment);
    if (first) std::exchange(first, nullptr)->unshareSegment(segment);
  }
};

inline void runSegmentParts(FanoutScope& parent, int32_t parts, FanoutKind kind,
                            FanoutSize size, auto& makeTask, uint64_t minGrainNs = 0) {
  auto thaw = scope_guard([&]() noexcept { makeTask.sharing.reset(); });
  auto scope = parent.child(false, minGrainNs);
  task_group_fanout(&scope, (size_t)parts, kind, [size](size_t) { return size; }, makeTask);
  scope.join();
  makeTask.sharing.reset();
  // Cancellation of the enclosing task can drop ranges even when join succeeds.
  pollReadRequest();
}

// The document ranges countMatches splits a count into: 1, or at least 3.
// `pull` counts with a pull scorer.
int32_t countParts(FanoutScope* tg, Query::Weight* weight, IndexReader::Segment& segment, int64_t cost,
                   bool pull, DocSet* filter);

// Count a segment's matches that filter accepts, adding them to builder unless
// it is null. A large count is split into document ranges that tg's threads may
// take, if `weight`, the source of `own`, allows sharing. A null weight keeps
// one pass. `cost` is its supplier's cost(). The count and the set do not
// depend on the split.
int64_t countMatches(FanoutScope* tg, Query::Weight* weight, IndexReader::Segment& segment, int64_t cost,
                     MatchCounter own, DocSet* filter, DocSetBuilder* builder = nullptr,
                     const Query::ScorerSupplier::BulkScorerContext& context = {});

// A probe stops before a crossing-leaf walk. Execution may resolve that level
// too, using the resolver's supplier rather than constructing a composite.
template <typename SupplierFor>
inline std::optional<int64_t> resolveCount(
    Query::CountShortcut shortcut, SupplierFor&& supplierFor,
    Query::CountHow through = Query::COUNT_PROBE_LIMIT) {
  if (shortcut.how == Query::CountHow::METADATA) return shortcut.maxMatches;
  if (shortcut.how == Query::CountHow::ITERATE || shortcut.how > through) return std::nullopt;
  assert(shortcut.resolver != nullptr);
  return supplierCount(supplierFor(*shortcut.resolver));
}

inline bool exactCountTopKCandidateDensity(
    int64_t candidates, int32_t maxDoc, int32_t densityInverse) {
  return densityInverse > 0
      && candidates >= std::max<int64_t>(1, (int64_t)maxDoc / densityInverse);
}

inline uint64_t elapsedBuildNanos(
    std::chrono::steady_clock::time_point start) {
  auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - start).count();
  return (uint64_t) elapsed;
}

// Convenience path for callers that just need a scorer and are not doing
// parent-level planning. INT64_MAX means there is no external lead iterator
// constraining scorer construction.
inline Query::Scorer* createScorer(MemPool& targetPool,
                                   IndexReader::Segment& segment,
                                   Query::SegmentSource& source) {
  auto* supplier = source.scorerSupplier(targetPool, segment);
  if (supplier == nullptr) return nullptr;
  Query::Demand demand = Query::Demand::fromLeadCost(
      std::numeric_limits<int64_t>::max());
  Query::ScorerPlan* plan = supplier->resolve(
      targetPool, supplier->makePlanContext(demand));
  return plan->build(targetPool);
}

// Owning prepare result for a child query. If prepared is null, the original
// Weight remains usable through the same SegmentSource path.
struct PreparedSource {
  Query::Weight* weight = nullptr;
  std::unique_ptr<Query::Weight::PreparedWeight> prepared;
  FilterCache::Use* cacheUse = nullptr;
  PreparedDomainDependence domainDependence =
      PreparedDomainDependence::QUERY_CANONICAL;

  Query::SegmentSource& segmentSource() const {
    if (prepared) return *prepared;
    return *weight;
  }

  void releaseSegmentState(IndexReader::Segment& segment) const noexcept {
    if (prepared) prepared->releaseSegmentState(segment);
    if (weight) weight->releaseSegmentState(segment);
  }

  void setPrepared(std::unique_ptr<Query::Weight::PreparedWeight> value) {
    prepared = std::move(value);
    domainDependence = prepared == nullptr
        ? PreparedDomainDependence::QUERY_CANONICAL
        : prepared->domainDependence();
  }
};

inline bool anyNeedsPrepare(std::span<Query::Weight*> weights) {
  for (auto* weight : weights) {
    if (weight->needsPrepare()) return true;
  }
  return false;
}

inline bool anyConsumesDomain(std::span<Query::Weight*> weights) {
  for (auto* weight : weights) {
    if (weight->consumesDomain()) return true;
  }
  return false;
}

inline std::vector<PreparedSource> prepareSources(std::span<Query::Weight*> weights,
                                                  Query::Weight::PrepareContext& ctx) {
  std::vector<PreparedSource> out;
  out.reserve(weights.size());
  for (auto* weight : weights) {
    PreparedSource source;
    source.weight = weight;
    if (weight->needsPrepare()) {
      source.setPrepared(weight->prepare(ctx));
    }
    out.emplace_back(std::move(source));
  }
  return out;
}

inline std::span<const PreparedSource> preparedSpan(const std::vector<PreparedSource>& sources) {
  return {sources.data(), sources.size()};
}

inline std::span<Query::SegmentSource*> liveSources(MemPool& targetPool,
                                                    std::span<Query::Weight*> weights) {
  if (weights.empty()) return {};
  auto sources = targetPool.make_span<Query::SegmentSource*>(weights.size());
  for (size_t i = 0; i < weights.size(); i++) {
    sources[i] = weights[i];
  }
  return sources;
}

inline std::span<Query::SegmentSource*> segmentSources(MemPool& targetPool,
                                                       std::span<const PreparedSource> preparedSources) {
  if (preparedSources.empty()) return {};
  auto sources = targetPool.make_span<Query::SegmentSource*>(preparedSources.size());
  for (size_t i = 0; i < preparedSources.size(); i++) {
    sources[i] = &preparedSources[i].segmentSource();
  }
  return sources;
}

// Collect a ScorerSupplier for each source, keeping a 1:1 mapping with the input
// (a null entry means that source cannot match this segment). Lets a parent plan
// over child costs - and pick lead iterators - before any scorer is built.
inline std::span<Query::ScorerSupplier*> collectSuppliers(MemPool& targetPool,
                                                          IndexReader::Segment& segment,
                                                          std::span<Query::SegmentSource* const> sources,
                                                          Query::SupplierExecutionMode executionMode =
                                                              Query::SupplierExecutionMode::ORDINARY) {
  if (sources.empty()) return {};
  auto* suppliers = targetPool.make_arr<Query::ScorerSupplier*>(sources.size());
  for (size_t i = 0; i < sources.size(); i++) {
    suppliers[i] = sources[i]->scorerSupplier(
        targetPool, segment, executionMode);
  }
  return {suppliers, sources.size()};
}

// ConstantScorer base: exact score, max-score, and score bounds in one place,
// so any formation's bound math can trust this clause regardless of how it
// entered the plan. A filter clause scores 0, but its membership still gates
// the conjunction, so only a set that scores ends itself at the
// min-competitive hint.
class DocSetScorer final : public Query::ConstantScorer {
  DocSet* docs;
  int32_t maxDoc;
  int32_t endDoc;  // maxDoc, or 0 once no later doc can compete
  int32_t doc = -1;
  std::span<int32_t> arrDocs;
  int32_t arrIdx = -1;
  int32_t windowArrIdx = 0;

  int32_t seekBitSet(int32_t target) {
    if (target >= endDoc) {
      return doc = PostingsReader::END;
    }
    const auto& bits = ((BitDocSet*) docs)->bits();
    int32_t found = bits.nextSetBit(target);
    return doc = found == FixedBitSet::MAX_INDEX
        ? PostingsReader::END : found;
  }

protected:
  [[gnu::cold]] void exhaust() override {
    if (!(constantScore > 0.0f)) return;
    endDoc = 0;
    arrDocs = arrDocs.first(std::min(arrDocs.size(), (size_t) std::max(arrIdx + 1, windowArrIdx)));
  }

public:
  DocSetScorer(DocSet* docs, int32_t maxDoc, float score = 0.0f)
      : ConstantScorer(score), docs(docs), maxDoc(maxDoc) {
    reset();
  }

  [[gnu::cold]] void reset() override {
    endDoc = maxDoc;
    if (docs->type == DocSet::ARRAY) arrDocs = ((ArrDocSet*)docs)->docs();
    doc = arrIdx = -1;
    windowArrIdx = 0;
  }

  DocSet* docSet() const { return docs; }

  int32_t next() override {
    if (docs->type == DocSet::ARRAY) {
      arrIdx++;
      doc = arrIdx < (int32_t)arrDocs.size() ? arrDocs[arrIdx] : PostingsReader::END;
      return doc;
    }
    assert(doc != PostingsReader::END);
    return seekBitSet(doc + 1);
  }

  int32_t advance(int32_t docid) override {
    assert(doc < docid);  // strict Scorer contract; callers guard
    if (docs->type == DocSet::ARRAY) {
      // Targets are monotonic for a Scorer, so only the suffix past the cursor
      // is live. Gallop adapts to the step size: a lead re-advancing past a
      // rejected candidate pays one nearby probe, while a non-lead driven by a
      // sparser clause pays O(log distance) instead of visiting every
      // intervening member.
      const int32_t* base = arrDocs.data();
      const int32_t* found = screaming::gallopLowerBound(
          base + arrIdx + 1, base + arrDocs.size(), docid);
      arrIdx = (int32_t) (found - base);
      doc = arrIdx < (int32_t) arrDocs.size() ? arrDocs[(size_t) arrIdx]
                                              : PostingsReader::END;
      return doc;
    }
    return seekBitSet(docid);
  }

  int32_t docId() override { return doc; }

  // Membership seek. Every member is exact, so there is nothing to verify
  // and landing past max is navigation, which the bounded protocol allows:
  // the next member is the caller's lookahead resume point. Answer here
  // rather than through the base class's virtual docId()/advance() pair.
  int32_t advanceWindow(int32_t min, int32_t max) override {
    if (min >= max) return max;
    return doc >= min ? doc : advance(min);
  }

  // Window fills OR membership into caller-owned scratch; the caller clears
  // separate clause scratch and ANDs across conjunctive scorers. The array
  // resume cursor requires windows to arrive in nondecreasing order.
  void fillScoredWindowBits(std::span<uint64_t> words,
                            int32_t start, int32_t end) override {
    fillWindowBits(words, start, end);
  }

  void fillWindowBits(std::span<uint64_t> windowBits, int32_t windowStart,
                      int32_t windowEnd) override {
    assert(windowStart >= 0 && windowEnd >= windowStart && windowEnd <= maxDoc);
    if (windowEnd <= windowStart || windowStart >= endDoc) return;
    if (docs->type == DocSet::ARRAY) {
      const int32_t* base = arrDocs.data();
      const int32_t* end = base + arrDocs.size();
      const int32_t* first = screaming::gallopLowerBound(
          base + windowArrIdx, end, windowStart);
      const int32_t* last = orArrayWindow(windowBits, windowStart, windowEnd, first, end);
      windowArrIdx = (int32_t) (last - base);
      return;
    }

    const auto& source = static_cast<BitDocSet*>(docs)->bits();
    source.orRange(windowBits, windowStart, windowEnd);
  }
};

inline Query::Scorer* createDocSetScorer(MemPool& targetPool, DocSet* docs,
                                         IndexReader::Segment& segment,
                                         float score = 0.0f) {
  if (docs == nullptr || docs->card() == 0) return nullptr;
  return targetPool.make<DocSetScorer>(docs, segment.maxDoc(), score);
}

// Supplier over a pre-materialized filter domain (a prepared boolean's per-segment
// filter result). cost() is the exact domain cardinality, so a parent conjunction
// can order it against the other required clauses - a selective filter should lead
// the iteration rather than always being walked first by clause position.
class DocSetSupplier final : public Query::ScorerSupplier {
  DocSet* docs;
  IndexReader::Segment& segment;
  float score;

  class Plan final : public Query::ScorerPlan {
    DocSetSupplier& supplier;

  protected:
    Query::Scorer* buildScorer(MemPool& targetPool) override {
      return createDocSetScorer(
          targetPool, supplier.docs, supplier.segment, supplier.score);
    }

  public:
    [[gnu::cold]] bool supportsReset() const noexcept override {
      return unscoredResetUse();
    }

    Plan(DocSetSupplier& supplier,
         const Query::PlanContext& planContext,
         const Query::ScorerShape& shape, int64_t cost)
      : Query::ScorerPlan(planContext, shape, cost),
        supplier(supplier) {}
  };

public:
  DocSetSupplier(DocSet* docs, IndexReader::Segment& segment, float score = 0.0f)
      : docs(docs), segment(segment), score(score) {}

  int64_t cost() override { return docs == nullptr ? 0 : (int64_t)docs->card(); }

  Query::ScorerShape describeScorer(
      const Query::PlanContext& buildContext) const override {
    unused(buildContext);
    return {
      .matchState = docs == nullptr || docs->card() == 0
          ? Query::MatchState::EMPTY
          : Query::MatchState::NONEMPTY,
      .directKind = Query::DirectScorerKind::DOC_SET,
      .reportedTwoPhase = Query::ReportedTwoPhase::NO,
      .windowFillClause = Query::ClauseShape::DIRECT,
      .termDisjunctionClause = Query::ClauseShape::NONE,
      .termConjunctionClause = Query::ClauseShape::NONE,
      .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
      .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
      .directDocSet = Query::DirectDocSetAccess::SUPPORTED,
      .membershipConsumption = buildContext.membershipConsumption
              == Query::MembershipConsumption::CANDIDATES
          ? Query::MembershipConsumption::CANDIDATES
          : Query::MembershipConsumption::WINDOWS,
    };
  }

  DocSet* exactDocSet() override { return docs; }

  DocSet* docSet() const { return docs; }

  Query::ScorerPlan* resolve(
      MemPool& planPool,
      const Query::PlanContext& planContext) override {
    return planPool.make<Plan>(
        *this, planContext, describeScorer(planContext), cost());
  }

  BulkPlan planBulk(
      BulkUse use, const BulkScorerContext& bulkContext) override {
    if (bulkContext.requireExactRankingScores) {
      BulkPlan plan;
      plan.rankingScoresExact = BulkAnswer::YES;
      return plan;
    }
    if (bulkContext.requireConstantCount) {
      return {
        BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
        BulkAnswer::NO, nullptr, cost(),
      };
    }
    bool available = cost() != 0
        && !bulkContext.requireFilterConsumption;
    BulkPlan plan{
      available ? BulkAnswer::YES : BulkAnswer::NO,
      available ? BulkAnswer::YES : BulkAnswer::NO,
      BulkAnswer::NO,
      BulkAnswer::NO,
    };
    if (available && isMembershipWindowUse(use)) {
      plan.statelessReposition = BulkAnswer::YES;
    }
    return plan;
  }

  BulkScorer* buildBulk(
      MemPool& targetPool, const BulkPlan& plan) override {
    assert(plan.available == BulkAnswer::YES);
    assert(!plan.hasConstantCount());
    if (docs == nullptr || docs->card() == 0) return nullptr;
    return targetPool.make<DocSetBulkScorer>(
        targetPool, docs, segment.maxDoc(), score);
  }
};

enum class ProhibitedCacheRouteFamily : uint8_t {
  PULL,
  DENSE_COUNT,
  MAX_SCORE,
  CANDIDATE,
};

enum class ProhibitedCacheRoute : uint8_t {
  NONE,
  DENSITY,
  VERIFICATION,
};

enum class ProhibitedCacheOutcome : uint8_t {
  DISABLED,
  ROUTING_BYPASS,
  BYPASS,
  BUILD,
  HIT,
};

inline bool prohibitedDensityRoutesToCache(int64_t cost,
                                           int32_t maxDoc) noexcept {
  return cost > 0 && maxDoc > 0
      && cost > ((int64_t) maxDoc - 1) / kMaskFilterDensityInverse;
}

// Formation-neutral supplier selected at the prohibited-clause cache seam.
// It preserves the complete underlying supplier contract while retaining the
// cache outcome until the Boolean planner commits to a consumption family.
class ProhibitedSupplier final : public Query::ScorerSupplier {
  Query::ScorerSupplier* delegate;
  ProhibitedCacheOutcome outcome;
  uint8_t recordedFamilies = 0;

  void recordOutcome(ProhibitedCacheRouteFamily family) const {
    auto record = [&](int64_t& hits, int64_t& builds, int64_t& bypasses,
                      int64_t& routingBypasses) {
      switch (outcome) {
        case ProhibitedCacheOutcome::DISABLED:
          break;
        case ProhibitedCacheOutcome::ROUTING_BYPASS:
          skipCount(routingBypasses);
          break;
        case ProhibitedCacheOutcome::BYPASS:
          skipCount(bypasses);
          break;
        case ProhibitedCacheOutcome::BUILD:
          skipCount(builds);
          break;
        case ProhibitedCacheOutcome::HIT:
          skipCount(hits);
          break;
      }
    };
    switch (family) {
      case ProhibitedCacheRouteFamily::PULL:
        record(SkipStats::prohibitedCachePullHits,
               SkipStats::prohibitedCachePullBuilds,
               SkipStats::prohibitedCachePullBypasses,
               SkipStats::prohibitedCachePullRoutingBypasses);
        break;
      case ProhibitedCacheRouteFamily::DENSE_COUNT:
        record(SkipStats::prohibitedCacheDenseCountHits,
               SkipStats::prohibitedCacheDenseCountBuilds,
               SkipStats::prohibitedCacheDenseCountBypasses,
               SkipStats::prohibitedCacheDenseCountRoutingBypasses);
        break;
      case ProhibitedCacheRouteFamily::MAX_SCORE:
        record(SkipStats::prohibitedCacheMaxScoreHits,
               SkipStats::prohibitedCacheMaxScoreBuilds,
               SkipStats::prohibitedCacheMaxScoreBypasses,
               SkipStats::prohibitedCacheMaxScoreRoutingBypasses);
        break;
      case ProhibitedCacheRouteFamily::CANDIDATE:
        record(SkipStats::prohibitedCacheCandidateHits,
               SkipStats::prohibitedCacheCandidateBuilds,
               SkipStats::prohibitedCacheCandidateBypasses,
               SkipStats::prohibitedCacheCandidateRoutingBypasses);
        break;
    }
  }

public:
  ProhibitedSupplier(Query::ScorerSupplier* delegate,
                     ProhibitedCacheOutcome outcome)
      : delegate(delegate), outcome(outcome) {
    assert(delegate != nullptr);
  }

  void recordRoute(ProhibitedCacheRouteFamily family) {
    uint8_t bit = (uint8_t)(1U << (uint8_t)family);
    if ((recordedFamilies & bit) != 0) return;
    recordedFamilies |= bit;
    recordOutcome(family);
  }

  int64_t cost() override { return delegate->cost(); }

  MembershipWork membershipWork(int32_t maxDoc) override {
    return delegate->membershipWork(maxDoc);
  }

  Query::ScorerShape describeScorer(
      const Query::PlanContext& buildContext) const override {
    return delegate->describeScorer(buildContext);
  }

  Query::VerificationWork verificationWork(
      const Query::PlanContext& buildContext) const override {
    return delegate->verificationWork(buildContext);
  }

  Query::ScorerPlan* resolve(
      MemPool& planPool, const Query::PlanContext& planContext) override {
    return delegate->resolve(planPool, planContext);
  }

  Query::PlanContext makePlanContext(
      const Query::Demand& demand) const override {
    return delegate->makePlanContext(demand);
  }

  Query::UnresolvedSupplierCause unresolvedScorerCause(
      const Query::PlanContext& buildContext) const override {
    return delegate->unresolvedScorerCause(buildContext);
  }

  bool fillExpansionMemo(
      const Query::PlanContext& buildContext) override {
    return delegate->fillExpansionMemo(buildContext);
  }

  ExactCountTopKCosts exactCountTopKCosts() override {
    return delegate->exactCountTopKCosts();
  }

  DocSet* exactDocSet() override { return delegate->exactDocSet(); }

  ScoreBlockFillKind scoreBlockFillKind() const noexcept override {
    return delegate->scoreBlockFillKind();
  }

  BulkPlan planBulk(
      BulkUse use, const BulkScorerContext& bulkContext) override {
    return delegate->planBulk(use, bulkContext);
  }

  void recordBulkPlanCommitment(
      BulkUse use, const BulkScorerContext& bulkContext,
      const BulkPlan& plan) override {
    delegate->recordBulkPlanCommitment(use, bulkContext, plan);
  }

  BulkScorer* buildBulk(
      MemPool& targetPool, const BulkPlan& plan) override {
    return delegate->buildBulk(targetPool, plan);
  }
};

inline void recordProhibitedCacheRoute(
    Query::ScorerSupplier* supplier, ProhibitedCacheRouteFamily family) {
  if (auto* prohibited = dynamic_cast<ProhibitedSupplier*>(supplier)) {
    prohibited->recordRoute(family);
  }
}

enum class MaterializeMode : uint8_t {
  ORDINARY,
  DOMAIN_DRIVEN,
};

inline std::unique_ptr<DocSet> materialize(Query::ScorerSupplier* supplier,
                                           MemPool& scratch,
                                           IndexReader::Segment& segment,
                                           DocSet* domain,
                                           MaterializeMode materializeMode = MaterializeMode::ORDINARY) {
  DocSetBuilder builder(segment.maxDoc());
  auto drain = [&](BulkScorer& bulk) {
    int64_t count = 0;
    ReadRequestPoll poll;
    for (int32_t cursor = 0;
         cursor != PostingsReader::END && cursor < segment.maxDoc(); ) {
      poll();
      int32_t next = bulk.countNextWindow(
          count, &builder, domain, cursor, segment.maxDoc());
      if (next == PostingsReader::END) break;
      assert(next > cursor);
      cursor = next;
    }
    assert(count == builder.card());
    return builder.build();
  };
  if (supplier != nullptr) {
    bool domainLeads = materializeMode == MaterializeMode::DOMAIN_DRIVEN
        && domain != nullptr && domain->card() < supplier->cost();
    if (!domainLeads) {
      Query::ScorerSupplier::BulkScorerContext bulkContext;
      auto plan = supplier->planBulk(
          Query::ScorerSupplier::BulkUse::COUNT_WINDOWS, bulkContext);
      bool plannedNo =
          plan.available == Query::ScorerSupplier::BulkAnswer::NO;
      if (plannedNo) {
        supplier->recordBulkPlanCommitment(
            Query::ScorerSupplier::BulkUse::COUNT_WINDOWS,
            bulkContext, plan);
      }
      auto* bulk = plannedNo ? nullptr : supplier->buildBulk(scratch, plan);
      if (bulk != nullptr) {
        if (domain == nullptr
            && !disableDirectPostingsMaterializationForTests
            && bulk->appendDocs(builder)) {
          return builder.build();
        }
        return drain(*bulk);
      }
    }

    Query::Demand demand = Query::Demand::fromLeadCost(
        domainLeads ? domain->card() : std::numeric_limits<int64_t>::max());
    Query::ScorerPlan* scorerPlan = supplier->resolve(
        scratch, supplier->makePlanContext(demand));
    auto* scorer = scorerPlan->build(scratch);
    if (scorer == nullptr) {
      return builder.build();
    }
    // Without a bulk plan, such as a range that all values are in.
    if (!domainLeads && scorerPlan->shape().windowFillClause == Query::ClauseShape::DIRECT
        && (domain == nullptr || domain->type == DocSet::Type::BITSET)) {
      return drain(*scratch.make<WindowFillBulkScorer>(scratch, scorer, segment.maxDoc(), 0.0f));
    }
    if (domain == nullptr) {
      for (;;) {
        auto doc = scorer->next();
        if (doc == PostingsReader::END) break;
        builder.add(doc);
      }
    } else if (!domainLeads && domain->type == DocSet::Type::BITSET) {
      const FixedBitSet& bits = ((BitDocSet*) domain)->bits();
      for (;;) {
        auto doc = scorer->next();
        if (doc == PostingsReader::END) break;
        if (bits.get(doc)) {
          builder.add(doc);
        }
      }
    } else {
      // Domain-driven materialization makes the selective eligibility set the
      // lead for either representation. The ordinary ARRAY path is already
      // filter-driven and shares this implementation.
      ReadRequestPoll poll;
      auto consume = [&](int32_t target) {
        poll();
        if (scorer->docId() < target && scorer->advance(target) == PostingsReader::END) {
          return false;
        }
        if (scorer->docId() == target) {
          builder.add(target);
        }
        return true;
      };
      if (domain->type == DocSet::Type::BITSET) {
        const FixedBitSet& bits = ((BitDocSet*) domain)->bits();
        int32_t doc = bits.nextSetBit(0);
        while (doc < segment.maxDoc() && consume(doc)) {
          int32_t next = std::max(doc + 1, scorer->docId());
          if (next >= segment.maxDoc()) break;
          doc = bits.nextSetBit(next);
        }
      } else {
        // The scorer can leap beyond multiple ARRAY entries. Gallop the
        // eligibility cursor to its landing instead of advancing one by one.
        std::span<int32_t> docs = ((ArrDocSet*) domain)->docs();
        const int32_t* p = docs.data();
        const int32_t* end = p + docs.size();
        while (p != end) {
          int32_t target = *p;
          if (!consume(target)) break;
          int32_t landing = scorer->docId();
          p = landing == target
              ? p + 1
              : screaming::gallopLowerBound(p + 1, end, landing);
        }
      }
    }
  }
  return builder.build();
}

inline std::unique_ptr<DocSet> materialize(Query::SegmentSource& source,
                                           IndexReader::Segment& segment,
                                           DocSet* domain,
                                           Query::SupplierExecutionMode executionMode =
                                               Query::SupplierExecutionMode::ORDINARY,
                                           MaterializeMode materializeMode =
                                               MaterializeMode::ORDINARY) {
  // Used from prepare() paths, which can run deep in a work-stealing stack.
  // Use the thread-local pool (its inline buffer lives in TLS, not on this
  // stack frame) rather than a stack-resident MemPool, and keep scorer
  // temporaries out of Query::Context's shared request pool.
  auto guard = MemPool::threadLocalPoolGuard();
  MemPool& scratch = guard.pool();
  auto* supplier = source.scorerSupplier(scratch, segment, executionMode);
  return materialize(supplier, scratch, segment, domain, materializeMode);
}

inline std::unique_ptr<DocSet> materialize(Query::Weight& weight,
                                           Query::Weight::PreparedWeight* prepared,
                                           IndexReader::Segment& segment,
                                           DocSet* domain,
                                           Query::SupplierExecutionMode executionMode =
                                               Query::SupplierExecutionMode::ORDINARY,
                                           MaterializeMode materializeMode =
                                               MaterializeMode::ORDINARY) {
  Query::SegmentSource& source = prepared != nullptr
    ? static_cast<Query::SegmentSource&>(*prepared)
    : static_cast<Query::SegmentSource&>(weight);
  return materialize(source, segment, domain, executionMode, materializeMode);
}

// Prepared source over one pinned whole-reader cache value. This is distinct
// from the raw segment cache path: its DocSets already include reader liveness,
// and callers borrow them directly without a liveDocs composition pass.
class ReaderStablePreparedWeight final
    : public Query::Weight::PreparedWeight {
public:
  enum class CacheOutcome : uint8_t {
    HIT,
    BUILD,
  };

private:
  std::shared_ptr<const FilterCache::ReaderValue> value;
  CacheOutcome cacheOutcome;

public:
  explicit ReaderStablePreparedWeight(
      std::shared_ptr<const FilterCache::ReaderValue> value,
      CacheOutcome cacheOutcome)
    : value(std::move(value)), cacheOutcome(cacheOutcome) {}

  CacheOutcome outcome() const noexcept { return cacheOutcome; }

  DocSet* docSet(IndexReader::Segment& segment) const {
    return value->docSet((size_t) segment.ord,
                         {segment.segInfo.seg_id, segment.maxDoc(), segment.spaceOrdinal()});
  }

  Query::ScorerSupplier* scorerSupplierImpl(
      MemPool& targetPool, IndexReader::Segment& segment,
      Query::SupplierExecutionMode executionMode) override {
    if (executionMode == Query::SupplierExecutionMode::RAW_MEMBERSHIP) {
      throw std::logic_error(
          "raw membership cannot consume reader-stable live membership");
    }
    return targetPool.make<DocSetSupplier>(docSet(segment), segment);
  }

  Query::Scorer* createScorerImpl(
      MemPool& targetPool, IndexReader::Segment& segment) override {
    return createDocSetScorer(targetPool, docSet(segment), segment);
  }

  bool outputIsSubsetOfDomain() const noexcept override { return true; }
  PreparedDomainDependence domainDependence() const noexcept override {
    return PreparedDomainDependence::CANONICAL_READER_DOMAIN;
  }
};

// Filter-only pre-prepare seam. Reader-stable hits replace prepare() with a
// pinned DocSet source. A claimed miss prepares exactly once, materializes the
// complete canonical live domain, and publishes one whole-reader value. Gate
// failures and lost claims take the ordinary nonblocking prepare path.
inline std::vector<PreparedSource> prepareFilterSources(
    std::span<Query::Weight*> weights,
    std::span<FilterCache::Use* const> uses,
    Query::Weight::PrepareContext& ctx) {
  assert(uses.empty() || uses.size() == weights.size());
  std::vector<PreparedSource> out;
  out.reserve(weights.size());
  for (size_t i = 0; i < weights.size(); i++) {
    auto* weight = weights[i];
    auto* use = uses.empty() ? nullptr : uses[i];
    PreparedSource source;
    source.weight = weight;
    source.cacheUse = use;
    if (!weight->needsPrepare()) {
      out.emplace_back(std::move(source));
      continue;
    }

    if (ctx.executionMode == Query::SupplierExecutionMode::ORDINARY
        && use != nullptr && use->scope() == FilterKeyScope::READER_STABLE) {
      auto probe = use->probeReaderStable(ctx.reader, ctx.domainPerSeg);
      std::shared_ptr<const FilterCache::ReaderValue> value;
      ReaderStablePreparedWeight::CacheOutcome outcome =
          ReaderStablePreparedWeight::CacheOutcome::HIT;
      if (probe.kind() == FilterCache::ReaderProbe::Kind::HIT) {
        value = probe.sharedValue();
      } else if (probe.kind() == FilterCache::ReaderProbe::Kind::BUILD) {
        outcome = ReaderStablePreparedWeight::CacheOutcome::BUILD;
        auto buildStart = std::chrono::steady_clock::now();
        WarningCapture capture(ctx.warnings);
        auto buildCtx = ctx;
        buildCtx.warnings = &capture;
        auto prepared = weight->prepare(buildCtx);
        Query::SegmentSource& segmentSource = prepared != nullptr
            ? static_cast<Query::SegmentSource&>(*prepared)
            : static_cast<Query::SegmentSource&>(*weight);
        std::vector<std::unique_ptr<DocSet>> liveExact;
        liveExact.reserve(ctx.reader.segments().size());
        for (size_t segmentOrd = 0;
             segmentOrd < ctx.reader.segments().size(); segmentOrd++) {
          DocSet* canonical = ctx.domainPerSeg.empty()
              ? nullptr : ctx.domainPerSeg[segmentOrd];
          liveExact.push_back(materialize(
              segmentSource, ctx.reader.segments()[segmentOrd], canonical));
        }
        uint64_t buildCostNanos = elapsedBuildNanos(buildStart);
        value = use->publishReaderStable(
            probe, std::move(liveExact), buildCostNanos, std::move(capture).take());
      }
      if (value != nullptr) {
        value->replayWarnings(ctx.warnings);
        source.setPrepared(std::make_unique<ReaderStablePreparedWeight>(
            std::move(value), outcome));
        out.emplace_back(std::move(source));
        continue;
      }
    }

    source.setPrepared(weight->prepare(ctx));
    out.emplace_back(std::move(source));
  }
  return out;
}

inline std::unique_ptr<DocSet> materializeRawFilter(
    Query::Weight& weight, Query::Weight::PreparedWeight* prepared,
    IndexReader::Segment& segment) {
  if (weight.needsScores() || weight.allowsPruning()) {
    throw std::logic_error(
        "raw filter materialization requires NEED_SCORES and ALLOW_PRUNING off");
  }
  // A raw cache value needs the complete segment for its own query. An ancestor's
  // restriction can skip an effective use but cannot certify empty raw membership.
  assert((prepared ? prepared->rawMembershipComplete(segment) : weight.rawMembershipComplete(segment))
      && "raw filter materialization outside its segment scope");
  return materialize(
      weight, prepared, segment, nullptr,
      Query::SupplierExecutionMode::RAW_MEMBERSHIP);
}

// Resolve one prohibited clause after its parse-time density router has made
// the cache-traffic decision. Routed HITs avoid ordinary supplier construction;
// BUILD publishes raw membership; BYPASS constructs the original supplier once.
// The wrapper defers observability until the Boolean planner commits a formation.
inline Query::ScorerSupplier* prohibitedSupplier(
    MemPool& targetPool, const PreparedSource& source,
    IndexReader& reader, IndexReader::Segment& segment,
    bool cacheEnabled, ProhibitedCacheRoute route,
    Query::SupplierExecutionMode executionMode =
        Query::SupplierExecutionMode::ORDINARY) {
  auto ordinary = [&]() {
    return source.segmentSource().scorerSupplier(
        targetPool, segment, executionMode);
  };
  auto wrap = [&](Query::ScorerSupplier* delegate,
                  ProhibitedCacheOutcome outcome) -> Query::ScorerSupplier* {
    return delegate == nullptr ? nullptr
                               : targetPool.make<ProhibitedSupplier>(
                                     delegate, outcome);
  };

  FilterCache::Use* use = source.cacheUse;
  bool routed = route != ProhibitedCacheRoute::NONE;
  if (!cacheEnabled || use == nullptr) {
    return wrap(ordinary(), cacheEnabled && !routed
                                ? ProhibitedCacheOutcome::ROUTING_BYPASS
                                : ProhibitedCacheOutcome::DISABLED);
  }
  if (!routed) {
    return wrap(ordinary(), ProhibitedCacheOutcome::ROUTING_BYPASS);
  }
  if (source.domainDependence
          != PreparedDomainDependence::QUERY_CANONICAL
      || use->scope() == FilterKeyScope::READER_STABLE) {
    return wrap(ordinary(), ProhibitedCacheOutcome::DISABLED);
  }

  // Live membership is no larger than raw, so a resident set whose raw
  // cardinality is below the density gate is left unaccepted.
  auto candidate = use->look((size_t) segment.ord);
  if (candidate && route != ProhibitedCacheRoute::VERIFICATION
      && !prohibitedDensityRoutesToCache(candidate->card(), segment.maxDoc())) {
    return wrap(ordinary(), ProhibitedCacheOutcome::ROUTING_BYPASS);
  }

  {
    auto probe = candidate ? use->accept(std::move(*candidate))
        : use->probe((size_t) segment.ord);
    if (probe.kind() == FilterCache::Probe::Kind::HIT) {
      DocSet* docs = executionMode
              == Query::SupplierExecutionMode::RAW_MEMBERSHIP
          ? probe.docSet()
          : use->effectiveDocSet((size_t) segment.ord, reader);
      if (route == ProhibitedCacheRoute::VERIFICATION
          || (docs != nullptr && prohibitedDensityRoutesToCache(
                  docs->card(), segment.maxDoc()))) {
        auto* selected = targetPool.make<DocSetSupplier>(docs, segment);
        return wrap(selected, ProhibitedCacheOutcome::HIT);
      }
      return wrap(ordinary(), ProhibitedCacheOutcome::ROUTING_BYPASS);
    }
    if (probe.kind() == FilterCache::Probe::Kind::BUILD) {
      auto buildStart = std::chrono::steady_clock::now();
      auto raw = materializeRawFilter(
          *source.weight, source.prepared.get(), segment);
      uint64_t buildCostNanos = elapsedBuildNanos(buildStart);
      use->publishRaw(
          (size_t) segment.ord, probe, std::move(raw), buildCostNanos);
      DocSet* docs = executionMode
              == Query::SupplierExecutionMode::RAW_MEMBERSHIP
          ? use->rawDocSet((size_t) segment.ord)
          : use->effectiveDocSet((size_t) segment.ord, reader);
      if (route == ProhibitedCacheRoute::VERIFICATION
          || (docs != nullptr && prohibitedDensityRoutesToCache(
                  docs->card(), segment.maxDoc()))) {
        auto* selected = targetPool.make<DocSetSupplier>(docs, segment);
        return wrap(selected, ProhibitedCacheOutcome::BUILD);
      }
      return wrap(ordinary(), ProhibitedCacheOutcome::ROUTING_BYPASS);
    }
  }

  // Probe destruction releases the request-local resolving claim before the
  // ordinary supplier can recurse into another cache-aware prohibited clause.
  return wrap(ordinary(), ProhibitedCacheOutcome::BYPASS);
}

struct WholeMembershipResult {
  bool available = false;
  DomainHandle docs;
  int64_t count = 0;
};

enum class WholeMembershipConsumer : uint8_t {
  COUNT,
  TOP_K_COUNT,
  TOP_K_BOUNDED_COUNT,
  TOP_K_FIRST_IDS,
  FIELD_SORT,
};

// Request-owned whole-query membership fact. Cache-routed metadata zeros
// participate in admission; other constant counts precede cache traffic.
// Cache values remain raw and the incoming effective domain is composed once
// at the Use boundary.
class WholeMembershipPlan {
  enum class Source : uint8_t {
    EMPTY,
    WEIGHT,
    ACCEPTED_EXISTING,
  };

  Source source = Source::EMPTY;
  Query::Weight* weight = nullptr;
  FilterCache::Use* cacheUse = nullptr;
  std::shared_ptr<FilterCache::UseRegistry> lifetime;
  PreparedDomainDependence domainDependence =
      PreparedDomainDependence::QUERY_CANONICAL;
  WholeMembershipConsumer consumer = WholeMembershipConsumer::COUNT;
  bool observedFieldSort = false;

  bool scalarCount(IndexReader::Segment& segment, bool canonical) const {
    return !disableCanonicalCountFactsForTests && canonical && !segment.hasDeletes()
        && !isReaderStable()
        && (consumer == WholeMembershipConsumer::COUNT
            || consumer == WholeMembershipConsumer::TOP_K_COUNT
            || consumer == WholeMembershipConsumer::TOP_K_BOUNDED_COUNT);
  }

  struct AcceptedExistingTag {};

  WholeMembershipPlan(
      AcceptedExistingTag, FilterCache::Use& cacheUse,
      std::shared_ptr<FilterCache::UseRegistry> lifetime,
      WholeMembershipConsumer consumer)
    : source(Source::ACCEPTED_EXISTING), cacheUse(&cacheUse),
      lifetime(std::move(lifetime)), consumer(consumer),
      observedFieldSort(observesFieldSort(consumer, cacheUse.scope())) {
    if (!cacheUse.hasAcceptedExisting()) {
      throw std::logic_error(
          "complete source requires an accepted cache use");
    }
  }

  void record(int64_t& countCounter, int64_t& topKCountCounter,
              int64_t& fieldSortCounter) const {
    switch (consumer) {
      case WholeMembershipConsumer::COUNT:
        skipCount(countCounter);
        break;
      case WholeMembershipConsumer::TOP_K_COUNT:
      case WholeMembershipConsumer::TOP_K_BOUNDED_COUNT:
      case WholeMembershipConsumer::TOP_K_FIRST_IDS:
        skipCount(topKCountCounter);
        break;
      case WholeMembershipConsumer::FIELD_SORT:
        skipCount(fieldSortCounter);
        break;
    }
  }

public:
  WholeMembershipPlan() = default;

  static bool observesFieldSort(WholeMembershipConsumer consumer,
      FilterKeyScope scope, const Query::Weight* weight = nullptr) {
    return consumer == WholeMembershipConsumer::FIELD_SORT
        && scope <= FilterKeyScope::CORE_STABLE
        && (weight == nullptr || (!weight->needsPrepare() && !weight->consumesDomain()));
  }

  WholeMembershipPlan(
      Query::Weight& weight, FilterCache::Use* cacheUse,
      std::shared_ptr<FilterCache::UseRegistry> lifetime,
      PreparedDomainDependence domainDependence =
          PreparedDomainDependence::QUERY_CANONICAL,
      WholeMembershipConsumer consumer = WholeMembershipConsumer::COUNT)
    : source(Source::WEIGHT), weight(&weight), cacheUse(cacheUse),
      lifetime(std::move(lifetime)), domainDependence(domainDependence),
      consumer(consumer), observedFieldSort(cacheUse != nullptr
          && observesFieldSort(consumer, cacheUse->scope(), &weight)) {
    if (observedFieldSort) cacheUse->observe();
  }

  static WholeMembershipPlan acceptedExisting(
      FilterCache::Use& cacheUse,
      std::shared_ptr<FilterCache::UseRegistry> lifetime,
      WholeMembershipConsumer consumer = WholeMembershipConsumer::COUNT) {
    return WholeMembershipPlan(
        AcceptedExistingTag{}, cacheUse, std::move(lifetime), consumer);
  }

  void releaseSegmentState(IndexReader::Segment& segment) const noexcept {
    if (weight) weight->releaseSegmentState(segment);
  }

  bool hasReleasableSegmentState() const noexcept {
    return weight && weight->hasReleasableSegmentState();
  }

  bool empty() const { return source == Source::EMPTY; }
  bool hasCacheUse() const { return cacheUse != nullptr; }
  bool isTopKCount() const {
    return consumer == WholeMembershipConsumer::TOP_K_COUNT
        || consumer == WholeMembershipConsumer::TOP_K_BOUNDED_COUNT
        || consumer == WholeMembershipConsumer::TOP_K_FIRST_IDS;
  }
  bool canRecordCount(IndexReader::Segment& segment, DocSet* domain) const {
    return !disableCanonicalCountFactsForTests && cacheUse != nullptr
        && !isFieldSort() && weight != nullptr && !weight->needsPrepare()
        && !weight->consumesDomain()
        && domainDependence == PreparedDomainDependence::QUERY_CANONICAL
        && Query::isCanonicalCountDomain(segment, domain) && !segment.hasDeletes();
  }

  void recordCount(IndexReader::Segment& segment, int64_t count) const {
    if (count >= 0 && count <= segment.maxDoc()
        && cacheUse->recordCardinality((size_t)segment.ord, (int32_t)count)) {
      skipCount(SkipStats::canonicalCountFactsRecorded);
    }
  }

  bool isFieldSort() const {
    return consumer == WholeMembershipConsumer::FIELD_SORT;
  }
  bool isReaderStable() const {
    return cacheUse != nullptr
        && cacheUse->scope() == FilterKeyScope::READER_STABLE;
  }

  bool preparesMainWeight(const Query::Weight& mainWeight) const {
    return source == Source::WEIGHT && weight == &mainWeight
        && weight->needsPrepare()
        && isReaderStable();
  }

  std::unique_ptr<Query::Weight::PreparedWeight> prepareMainWeight(
      Query::Weight::PrepareContext& ctx) const {
    if (weight == nullptr || !preparesMainWeight(*weight)) {
      throw std::logic_error(
          "whole reader membership cannot prepare a different main weight");
    }
    if (domainDependence != PreparedDomainDependence::QUERY_CANONICAL) {
      throw std::logic_error(
          "whole reader membership publication requires a query-canonical source");
    }
    std::array<Query::Weight*, 1> weights{weight};
    std::array<FilterCache::Use*, 1> uses{cacheUse};
    auto sources = prepareFilterSources(weights, uses, ctx);
    assert(sources.size() == 1);
    return std::move(sources[0].prepared);
  }

  void recordFallbackSupplier() const {
    record(SkipStats::wholeCountFallbackSuppliers,
           SkipStats::wholeTopKCountFallbackSuppliers,
           SkipStats::wholeFieldSortFallbackSuppliers);
  }

  template <typename SupplierFor>
  WholeMembershipResult resolve(
      IndexReader& reader, IndexReader::Segment& segment,
      DocSet* incomingDomain, Query::Weight::PreparedWeight* prepared,
      SupplierFor&& supplierFor, int32_t localDensityInverse = 0,
      int32_t localMaxCandidatesPerMatch = 0, FanoutScope* tg = nullptr) const {
    if (source == Source::EMPTY) return {};
    if (source == Source::ACCEPTED_EXISTING) {
      if (auto count = cacheUse->acceptedCardinality((size_t)segment.ord)) {
        skipCount(SkipStats::wholeMembershipCardinalityCounts);
        skipCount(SkipStats::canonicalCountFactsRead);
        return {true, {}, *count};
      }
      DomainHandle docs = cacheUse->effectiveDomain(
          (size_t) segment.ord, reader, incomingDomain).pinnedWith(lifetime);
      if (docs.get() == nullptr) {
        throw std::logic_error(
            "accepted complete membership lost a segment value");
      }
      // The pinned raw value supplies its cardinality. Only membership or
      // noncanonical live counts need a payment deferred by the preflight.
      if (!disableCanonicalCountFactsForTests && !isFieldSort() && !isReaderStable()
          && !scalarCount(segment, Query::isCanonicalCountDomain(segment, incomingDomain))) {
        // First-K ids save a prefix; the assumed production-sized credit overestimates it.
        cacheUse->credit((size_t)segment.ord, FilterCache::Work::assumed());
      }
      record(SkipStats::wholeCountHits, SkipStats::wholeTopKCountHits,
             SkipStats::wholeFieldSortHits);
      int64_t card = docs.get()->card();
      return {true, std::move(docs), card};
    }
    assert(source == Source::WEIGHT && weight != nullptr);
    if (weight->needsPrepare() && isReaderStable()) {
      auto* cached = dynamic_cast<ReaderStablePreparedWeight*>(prepared);
      if (cached == nullptr) return {};
      DocSet* docs = cached->docSet(segment);
      if (cached->outcome()
          == ReaderStablePreparedWeight::CacheOutcome::HIT) {
        record(SkipStats::wholeCountHits, SkipStats::wholeTopKCountHits,
               SkipStats::wholeFieldSortHits);
      } else {
        record(SkipStats::wholeCountBuilds, SkipStats::wholeTopKCountBuilds,
               SkipStats::wholeFieldSortBuilds);
      }
      return {
        true, DomainHandle::pinned(docs, lifetime).scoped(segment), (int64_t) docs->card()
      };
    }

    if (weight->needsPrepare() && (prepared == nullptr
        || prepared->domainDependence() != PreparedDomainDependence::QUERY_CANONICAL)) return {};

    // Unlike countShortcut's general domains, incomingDomain is effective:
    // parent eligibility already includes liveDocs. Match-all can use its
    // cached card even when it is a bucket rather than canonical liveDocs.
    int64_t domainCard = incomingDomain == nullptr ? -1 : incomingDomain->cachedCard();
    auto shortcut = weight->matchesAllDocs() && domainCard >= 0
        ? Query::CountShortcut{domainCard, Query::CountHow::METADATA}
        : weight->countShortcut(segment, incomingDomain);
    auto count = resolveCount(shortcut, std::forward<SupplierFor>(supplierFor));
    // Empty effective counts still need raw residency for Weight omission.
    bool cacheZero = cacheUse != nullptr
        && shortcut.how == Query::CountHow::METADATA && shortcut.maxMatches == 0;
    if (count && !cacheZero) {
      record(SkipStats::wholeCountConstant, SkipStats::wholeTopKCountConstant,
             SkipStats::wholeFieldSortConstant);
      return {true, {}, *count};
    }
    if (cacheUse == nullptr) return {};
    bool canonical = !weight->needsPrepare() && !weight->consumesDomain()
        && domainDependence == PreparedDomainDependence::QUERY_CANONICAL
        && Query::isCanonicalCountDomain(segment, incomingDomain);
    bool scalar = scalarCount(segment, canonical);
    auto cardinality = scalar ? cacheUse->cardinality((size_t)segment.ord) : std::nullopt;
    // Known counts and count-first learning need no membership.
    bool inert = scalar;
    auto probe = inert ? FilterCache::Probe{} : cacheUse->probe((size_t)segment.ord,
        observedFieldSort ? cacheUse->work((size_t)segment.ord).observedOnly().forWholeQuery(canonical)
                            : FilterCache::Work::assumed());
    if (probe.kind() == FilterCache::Probe::Kind::HIT) {
      DomainHandle docs = cacheUse->effectiveDomain(
          (size_t) segment.ord, reader, incomingDomain).pinnedWith(lifetime);
      if (docs.get() == nullptr) return {};
      record(SkipStats::wholeCountHits, SkipStats::wholeTopKCountHits,
             SkipStats::wholeFieldSortHits);
      int64_t card = docs.get()->card();
      return {true, std::move(docs), card};
    }
    if (!inert) cardinality = probe.priorCardinality();
    bool reuse = canonical && cardinality
        && (scalar || !disableWholeMembershipBypassReuseForTests);
    bool build = probe.kind() == FilterCache::Probe::Kind::BUILD;
    if (!build) {
      record(SkipStats::wholeCountBypasses,
             SkipStats::wholeTopKCountBypasses,
             SkipStats::wholeFieldSortBypasses);
      if (reuse && !isFieldSort() && !segment.hasDeletes()) {
        skipCount(SkipStats::wholeMembershipCardinalityCounts);
        if (scalar) skipCount(SkipStats::canonicalCountFactsRead);
        return {true, {}, *cardinality};
      }
    }
    bool local = reuse && isTopKCount() && exactCountTopKCandidateDensity(
            *cardinality, segment.maxDoc(), localDensityInverse)
        && localMaxCandidatesPerMatch > 0
        && (int64_t)*cardinality * localMaxCandidatesPerMatch >= shortcut.maxMatches;
    // Tracked count-first requests learn a scalar without producing a set.
    bool learn = inert && !cardinality && consumer == WholeMembershipConsumer::TOP_K_COUNT
        && cacheUse->tracksCardinality((size_t)segment.ord);
    if (!build && (local || learn) && !cacheZero) {
      auto guard = MemPool::threadLocalPoolGuard();
      auto* supplier = supplierFor(*weight);
      DocSet* domain = incomingDomain ? incomingDomain : segment.liveDocSet();
      CountSplit split{tg, *weight, segment};
      int64_t count = countSegment(guard.pool(), supplier, domain, segment.maxDoc(), &split);
      skipCount(SkipStats::wholeTopKCountLocalCounts);
      if (learn) recordCount(segment, count);
      return {true, {}, count};
    }
    if (build) {
      if (domainDependence
          != PreparedDomainDependence::QUERY_CANONICAL) {
        throw std::logic_error(
            "whole membership publication requires a query-canonical source");
      }
      auto buildStart = std::chrono::steady_clock::now();
      auto raw = materializeRawFilter(*weight, prepared, segment);
      cacheUse->publishRaw(
          (size_t)segment.ord, probe, std::move(raw), elapsedBuildNanos(buildStart));
      record(SkipStats::wholeCountBuilds, SkipStats::wholeTopKCountBuilds,
             SkipStats::wholeFieldSortBuilds);
      DomainHandle docs = cacheUse->effectiveDomain(
          (size_t)segment.ord, reader, incomingDomain).pinnedWith(lifetime);
      if (docs.get() == nullptr) return {};
      int64_t card = docs.get()->card();
      return {
        true, std::move(docs), card
      };
    }

    // Probe destruction releases RequestSlot::resolving before the caller
    // constructs and streams its ordinary fallback supplier.
    if (cacheZero) {
      record(SkipStats::wholeCountConstant, SkipStats::wholeTopKCountConstant,
             SkipStats::wholeFieldSortConstant);
      return {true, {}, 0};
    }
    return {};
  }
};

enum class FilterSupplierMode : uint8_t {
  // Pruned scored TOP_k keeps the calibrated density route: sparse filters
  // remain pull/WAND iterators and do not even touch the cache.
  DENSITY_ROUTED,
  // Exhaustive collection, scored or unscored, values exact filter cost and
  // docs-only iteration. Let an admitted cached DocSet become the required
  // clause at every density; conjunction ordering then chooses the route.
  EXHAUSTIVE_CLAUSE,
  // An exact filtered disjunction can batch sparse filter candidates from a
  // cached DocSet or uncached term postings while preserving the ordinary
  // dense cached-mask route. The caller supplies the sparse-density cutoff;
  // only the middle band stays uncached.
  SPARSE_BATCH
};

inline bool disableFilterOwnForTests = false;
// Request-local construction has to repay its postings gather in the same
// request. The 5M cold-cache sweep found no profitable EXHAUSTIVE_CLAUSE
// endpoint even at 0.11% density: direct postings conjunctions were already
// cheaper. Unscored SPARSE_BATCH repaid it at 0.11% but not 1.02%, giving
// COUNT a 1/256 cutoff. Scored SPARSE_BATCH uses its separately measured
// density inverse supplied by the caller.
inline constexpr int32_t kSparseBatchCountOwnDensityInverse = 256;

inline bool shouldOwnFilterValue(FilterSupplierMode mode, int64_t cost,
                                 int32_t maxDoc,
                                 int32_t sparseBatchDensityInverse) {
  if (disableFilterOwnForTests
      || cost > DocSetBuilder::arrayLimitFor(maxDoc)) {
    return false;
  }
  switch (mode) {
    case FilterSupplierMode::DENSITY_ROUTED:
    case FilterSupplierMode::EXHAUSTIVE_CLAUSE:
      return false;
    case FilterSupplierMode::SPARSE_BATCH:
      return sparseBatchDensityInverse > 0
          && cost <= maxDoc / sparseBatchDensityInverse;
  }
  std::unreachable();
}

inline bool filterDensityRoutesToCache(FilterSupplierMode mode, int64_t cost,
                                        int32_t maxDoc,
                                        int32_t sparseBatchDensityInverse) {
  switch (mode) {
    case FilterSupplierMode::DENSITY_ROUTED:
      return cost >= maxDoc / kMaskFilterDensityInverse;
    case FilterSupplierMode::EXHAUSTIVE_CLAUSE:
      return true;
    case FilterSupplierMode::SPARSE_BATCH:
      return sparseBatchDensityInverse > 0
          && (cost <= maxDoc / sparseBatchDensityInverse
              || cost >= maxDoc / kMaskFilterDensityInverse);
  }
  std::unreachable();
}

inline Query::ScorerSupplier* filterSupplier(
    MemPool& targetPool, const PreparedSource& source,
    IndexReader& reader, IndexReader::Segment& segment,
    FilterSupplierMode mode = FilterSupplierMode::DENSITY_ROUTED,
    int32_t sparseBatchDensityInverse = 0,
    Query::SupplierExecutionMode executionMode =
        Query::SupplierExecutionMode::ORDINARY,
    FilterCache::Work work = FilterCache::Work::assumed(),
    Query::Weight* rawWeight = nullptr, float cachedScore = 0.0f) {
  auto& weight = *source.weight;
  auto* prepared = source.prepared.get();
  auto* use = source.cacheUse;
  Query::SegmentSource& segmentSource = source.segmentSource();
  if (source.domainDependence != PreparedDomainDependence::QUERY_CANONICAL
      && use != nullptr
      && use->scope() != FilterKeyScope::READER_STABLE) {
    use = nullptr;
  }
  if (use != nullptr && use->scope() == FilterKeyScope::READER_STABLE) {
    // The scope is about the cached value, which is live and is only read by
    // prepareFilterSources. A source can have raw membership all the same: the
    // spellings of a text depend on the reader, their documents do not.
    return segmentSource.scorerSupplier(
        targetPool, segment, executionMode);
  }

  if (use != nullptr) {
    auto candidate = use->look((size_t) segment.ord);
    if (candidate && filterDensityRoutesToCache(
            mode, candidate->card(), segment.maxDoc(), sparseBatchDensityInverse)) {
      auto hit = use->accept(std::move(*candidate), work);
      DocSet* docs = executionMode == Query::SupplierExecutionMode::RAW_MEMBERSHIP
          ? hit.docSet() : use->effectiveDocSet((size_t) segment.ord, reader);
      return targetPool.make<DocSetSupplier>(docs, segment, cachedScore);
    }
  }

  // Gate before cache traffic. DENSITY_ROUTED leaves sparse filters on pruned
  // pull/WAND (a cached mask measures 7-16% slower on the 5M sweep).
  // SPARSE_BATCH extends that policy in both directions: its measured sparse
  // side wants the DocSet candidate vector, while the dense side retains the
  // existing cached mask. Exhaustive mode bypasses the pruning-based density
  // policy so exact collection can use a cached DocSet in conjunction
  // planning. On cache bypass, SPARSE_BATCH retains postings for the batch
  // gatherer; admitted cache builds still publish a DocSet, and cache hits
  // borrow one. Sparse entries also populate through facet/domain consumers.
  auto* uncached = segmentSource.scorerSupplier(
      targetPool, segment, executionMode);
  if (uncached == nullptr) return nullptr;
  int64_t cost = uncached->cost();
  if (use == nullptr || !filterDensityRoutesToCache(
          mode, cost, segment.maxDoc(), sparseBatchDensityInverse)) {
    return uncached;
  }

  auto probe = use->probe((size_t) segment.ord, work);
  if (probe.kind() == FilterCache::Probe::Kind::HIT) {
    DocSet* docs = executionMode
            == Query::SupplierExecutionMode::RAW_MEMBERSHIP
        ? probe.docSet()
        : use->effectiveDocSet((size_t) segment.ord, reader);
    return targetPool.make<DocSetSupplier>(docs, segment, cachedScore);
  } else if (probe.kind() == FilterCache::Probe::Kind::BUILD) {
    auto buildStart = std::chrono::steady_clock::now();
    auto raw = materializeRawFilter(
        rawWeight ? *rawWeight : weight, rawWeight ? nullptr : prepared, segment);
    uint64_t buildCostNanos = elapsedBuildNanos(buildStart);
    use->publishRaw(
        (size_t) segment.ord, probe, std::move(raw), buildCostNanos);
  } else {
    if (mode == FilterSupplierMode::SPARSE_BATCH
        && !disableSparseBatchPostingsFeedForTests) {
      return uncached;
    }
    if (work.isUnfunded() || !shouldOwnFilterValue(
            mode, cost, segment.maxDoc(), sparseBatchDensityInverse)) {
      return uncached;
    }
    auto raw = materializeRawFilter(
        rawWeight ? *rawWeight : weight, rawWeight ? nullptr : prepared, segment);
    use->adoptOwnedRaw((size_t) segment.ord, probe, std::move(raw));
  }

  DocSet* docs = executionMode
          == Query::SupplierExecutionMode::RAW_MEMBERSHIP
      ? use->rawDocSet((size_t) segment.ord)
      : use->effectiveDocSet((size_t) segment.ord, reader);
  return targetPool.make<DocSetSupplier>(docs, segment, cachedScore);
}

inline Query::ScorerSupplier* filterSupplier(
    MemPool& targetPool, Query::Weight& weight, FilterCache::Use* use,
    IndexReader& reader, IndexReader::Segment& segment,
    FilterSupplierMode mode = FilterSupplierMode::DENSITY_ROUTED,
    int32_t sparseBatchDensityInverse = 0,
    Query::SupplierExecutionMode executionMode =
        Query::SupplierExecutionMode::ORDINARY,
    FilterCache::Work work = FilterCache::Work::assumed(),
    Query::Weight* rawWeight = nullptr, float cachedScore = 0.0f) {
  PreparedSource source;
  source.weight = &weight;
  source.cacheUse = use;
  return filterSupplier(
      targetPool, source, reader, segment, mode,
      sparseBatchDensityInverse, executionMode, work, rawWeight, cachedScore);
}

struct ExactDomainSource {
  enum class Source : uint8_t {
    WEIGHT,
    ACCEPTED_EXISTING,
  };

  Source source = Source::WEIGHT;
  Query::Weight* weight = nullptr;
  FilterCache::Use* cacheUse = nullptr;
};

struct ExactDomainResult {
  bool available = false;
  DomainHandle docs;
};

// Try the separable exact-DocSet route for one segment. At the root, the
// ordinary exhaustive filter policy may admit/build a source. Beneath an
// explicit parent domain, ordinary observations can fund canonical raw
// sources. Unavailable exact values fall back to streaming through the domain.
inline ExactDomainResult tryExactDomain(
    MemPool& targetPool, std::span<const ExactDomainSource> sources,
    IndexReader& reader, IndexReader::Segment& segment, DocSet* domain) {
  if (domain != nullptr && domain->card() == 0) {
    return {true, DomainHandle::borrowed(domain).scoped(segment)};
  }

  std::vector<DocSet*> sets;
  sets.reserve(sources.size() + (domain == nullptr ? 0 : 1));
  bool allAvailable = true;
  for (const auto& source : sources) {
    if (source.source == ExactDomainSource::Source::ACCEPTED_EXISTING) {
      assert(source.cacheUse != nullptr);
      DocSet* exact = source.cacheUse->effectiveDocSet(
          (size_t) segment.ord, reader);
      if (exact == nullptr) {
        throw std::logic_error(
            "accepted exact-domain source lost a segment value");
      }
      sets.push_back(exact);
      continue;
    }
    if (source.weight == nullptr || source.weight->needsPrepare()) {
      allAvailable = false;
      continue;
    }

    DocSet* exact = nullptr;
    bool matchesNone = false;
    if (domain != nullptr && source.cacheUse != nullptr
        && source.cacheUse->scope() == FilterKeyScope::READER_STABLE) {
      allAvailable = false;
      continue;
    }
    auto work = domain != nullptr && source.cacheUse != nullptr
        ? source.cacheUse->work((size_t)segment.ord).observedOnly()
        : FilterCache::Work::assumed();
    auto* supplier = filterSupplier(
        targetPool, *source.weight, source.cacheUse, reader, segment,
        FilterSupplierMode::EXHAUSTIVE_CLAUSE, 0,
        Query::SupplierExecutionMode::ORDINARY, work);
    if (supplier == nullptr) {
      matchesNone = true;
    } else {
      exact = supplier->exactDocSet();
      if (exact == nullptr) {
        allAvailable = false;
        continue;
      }
    }

    if (matchesNone) {
      DocSetBuilder empty(segment.maxDoc());
      return {true, DomainHandle(empty.build()).scoped(segment)};
    }
    sets.push_back(exact);
  }
  if (!allAvailable) return {};
  if (domain != nullptr) sets.push_back(domain);

  if (sets.empty()) return {true, DomainHandle().scoped(segment)};
  if (sets.size() == 1) {
    return {true, DomainHandle::borrowed(sets[0]).scoped(segment)};
  }
  return {true, DomainHandle(DocSet::intersect(sets)).scoped(segment)};
}

class ExactDomainPlan {
  std::vector<ExactDomainSource> sources;

public:
  void add(Query::Weight& weight, FilterCache::Use* cacheUse) {
    if (cacheUse) cacheUse->observe();
    sources.push_back({ExactDomainSource::Source::WEIGHT, &weight, cacheUse});
  }

  void addAcceptedExisting(FilterCache::Use& cacheUse) {
    if (!cacheUse.hasAcceptedExisting()) {
      throw std::logic_error(
          "resident exact-domain source requires an accepted cache use");
    }
    sources.push_back({
        ExactDomainSource::Source::ACCEPTED_EXISTING, nullptr, &cacheUse});
  }

  void releaseSegmentState(IndexReader::Segment& segment) const noexcept {
    for (const auto& source : sources) {
      if (source.weight) source.weight->releaseSegmentState(segment);
    }
  }

  bool hasReleasableSegmentState() const noexcept {
    return std::ranges::any_of(sources, [](const auto& source) {
      return source.weight && source.weight->hasReleasableSegmentState();
    });
  }

  bool empty() const { return sources.empty(); }

  ExactDomainResult produce(
      MemPool& targetPool, IndexReader& reader,
      IndexReader::Segment& segment, DocSet* domain) const {
    return tryExactDomain(
        targetPool, sources, reader, segment, domain);
  }
};

// Resolve a probe to raw membership. The caller has already chosen to
// materialize on BYPASS and has enabled request accounting if needed.
DocSet* populateRawFilter(Query::Weight& weight, Query::Weight::PreparedWeight* prepared,
                          IndexReader::Segment& segment, FilterCache::Use& use,
                          FilterCache::Probe& probe);

inline DomainHandle borrowedReaderStableMembership(
    const PreparedSource& source, IndexReader::Segment& segment,
    Query::SupplierExecutionMode executionMode = Query::SupplierExecutionMode::ORDINARY) {
  if (executionMode != Query::SupplierExecutionMode::ORDINARY || !source.cacheUse
      || source.cacheUse->scope() != FilterKeyScope::READER_STABLE) return {};
  auto* cached = dynamic_cast<ReaderStablePreparedWeight*>(source.prepared.get());
  return cached ? DomainHandle::borrowed(cached->docSet(segment)).scoped(segment) : DomainHandle{};
}

inline DomainHandle materializeEffectiveFilter(
    const PreparedSource& source, IndexReader& reader,
    IndexReader::Segment& segment, DocSet* domain,
    Query::SupplierExecutionMode executionMode = Query::SupplierExecutionMode::ORDINARY) {
  auto& weight = *source.weight;
  auto* prepared = source.prepared.get();
  auto* use = source.cacheUse;
  // The live documents as they are, instead of a copy.
  if (weight.matchesAllDocs() && !prepared && executionMode == Query::SupplierExecutionMode::ORDINARY) {
    if (domain == nullptr) return DomainHandle().scoped(segment);
    if (auto live = segment.liveDocsShared(); live && domain == &live->docset()) {
      return DomainHandle::pinned(domain, live).scoped(segment);
    }
  }
  if (auto docs = borrowedReaderStableMembership(source, segment, executionMode); docs.get()) {
    assert(domain == nullptr || domain == segment.liveDocSet());
    return docs;
  }
  if (use == nullptr || use->scope() == FilterKeyScope::READER_STABLE
      || source.domainDependence != PreparedDomainDependence::QUERY_CANONICAL) {
    return DomainHandle(materialize(weight, prepared, segment, domain, executionMode)).scoped(segment);
  }

  auto effective = [&]() {
    if (executionMode == Query::SupplierExecutionMode::ORDINARY) {
      return use->effectiveDomain((size_t)segment.ord, reader, domain);
    }
    auto* raw = use->rawDocSet((size_t)segment.ord);
    assert(raw != nullptr);
    if (!domain) return DomainHandle::borrowed(raw).scoped(segment);
    std::array<DocSet*, 2> sets{raw, domain};
    return DomainHandle(DocSet::intersect(sets)).scoped(segment);
  };
  auto probe = use->probe((size_t)segment.ord);
  if (probe.kind() == FilterCache::Probe::Kind::HIT) return effective();
  if (probe.kind() == FilterCache::Probe::Kind::BYPASS) {
    // A non-folded raw materialization is free by-product population. A
    // domain-composed set must never enter the raw cache.
    if (domain == nullptr && use->wasAdmitted() && !weight.needsScores() && !weight.allowsPruning()) {
      auto buildStart = std::chrono::steady_clock::now();
      auto raw = materializeRawFilter(weight, prepared, segment);
      use->offerRaw((size_t)segment.ord, std::move(raw), elapsedBuildNanos(buildStart));
      return effective();
    }
    if (disableFilterOwnForTests || weight.needsScores() || weight.allowsPruning()) {
      return DomainHandle(
          materialize(weight, prepared, segment, domain, executionMode)).scoped(segment);
    }
  }
  populateRawFilter(weight, prepared, segment, *use, probe);
  return effective();
}

inline DomainHandle materializeEffectiveFilter(
    Query::Weight& weight, FilterCache::Use* use, IndexReader& reader,
    IndexReader::Segment& segment, DocSet* domain) {
  PreparedSource source;
  source.weight = &weight;
  source.cacheUse = use;
  return materializeEffectiveFilter(source, reader, segment, domain);
}

inline DomainHandle materializeEffectiveIntersection(
    std::span<const PreparedSource> sources, IndexReader& reader,
    IndexReader::Segment& segment, DocSet* domain,
    Query::SupplierExecutionMode executionMode = Query::SupplierExecutionMode::ORDINARY) {
  std::vector<DomainHandle> sets;
  sets.reserve(sources.size());
  for (auto& source : sources) {
    sets.push_back(materializeEffectiveFilter(source, reader, segment, domain, executionMode));
  }
  return DomainHandle::intersect(sets);
}

// domain AND NOT (union of sources), under the live-filtered domain contract:
// a null domain is every doc of a segment without deletes. Each source is
// materialized inside the domain through its filter cache use, exactly like a
// filter clause, so a cached exclusion is reused rather than re-run. The
// result is never null: callers install it as a required domain supplier.
inline DomainHandle materializeEffectiveExclusion(
    std::span<const PreparedSource> sources, IndexReader& reader,
    IndexReader::Segment& segment, DomainHandle domain) {
  DocSet* base = domain.get(segment);
  assert(base != nullptr || !segment.hasDeletes());
  std::vector<DomainHandle> excluded;
  std::vector<DocSet*> ptrs;
  excluded.reserve(sources.size());
  ptrs.reserve(sources.size());
  for (auto& source : sources) {
    // A reader-stable value holds the exclusion's membership in the canonical
    // live domain it was prepared in, a superset of its restriction to a
    // filtered base. Subtracting that superset removes exactly the excluded
    // docs of the base, so it is borrowed whole instead of being handed a
    // non-canonical domain it cannot honor.
    DomainHandle set = borrowedReaderStableMembership(source, segment);
    if (!set.get()) set = materializeEffectiveFilter(source, reader, segment, base);
    if (set.get() == nullptr) {
      set = DomainHandle(materialize(
          source.segmentSource(), segment, base)).scoped(segment);
    }
    if (set.get()->card() > 0) {
      ptrs.push_back(set.get());
      excluded.push_back(std::move(set));
    }
  }
  if (excluded.empty() && base != nullptr) return domain;
  return DomainHandle(DocSet::andNot(base, ptrs, segment.maxDoc())).scoped(segment);
}

} // namespace luxir::QueryPrep
