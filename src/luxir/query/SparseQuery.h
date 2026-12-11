// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <string_view>

#include "ImpactsIndex.h"
#include "Query.h"
#include "BooleanQuery.h"
#include "MatchNoDocsQuery.h"
#include "luxir/util/Float16.h"
#include "luxir/util/luxir_util.h"

namespace luxir {

// A single-term scorer for sparse vector fields. Scores documents as
//   queryWeight * decodeF16(freq)
// where freq is the f16-encoded document weight stored in the posting's freq
// slot. Block-max bounds use the same f16 decode, giving exact (zero-loss)
// upper bounds for WAND pruning.
class SparseTermQuery final : public luxir::Query {
  std::string_view field;
  std::string_view term;
  float queryWeight;

public:
  class Scorer;

  SparseTermQuery(std::string_view field, std::string_view term,
                  float queryWeight)
      : Query(QueryKind::SPARSE_TERM), field(field), term(term),
        queryWeight(queryWeight) {}

  bool recoverableAsPredicate() const noexcept override { return true; }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const SparseTermQuery&>(other);
    return field == rhs.field && term == rhs.term
        && std::bit_cast<uint32_t>(queryWeight) == std::bit_cast<uint32_t>(rhs.queryWeight);
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), field);
    value = mixHash(value, term);
    return mixHash(value, queryWeight);
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    unused(ctx);
    out.appendString(field);
    out.appendTerm(term);
    return FilterKeyScope::SEGMENT_STABLE;
  }

  void validateLogicalImpl(
      PlanningContext& context, float multiplier) const override {
    unused(context);
    checkedBoostProduct(multiplier, queryWeight);
  }

  std::string_view getField() const { return field; }
  std::string_view getTerm() const { return term; }
  float getQueryWeight() const { return queryWeight; }

  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;

  Query::Weight* createWeight(Context& context, int32_t flags,
                              float multiplier = 1.0f) override;

  class Weight final : public Query::Weight {
    SparseTermQuery& query;
    CachedFieldInfo* cachedFieldInfo = nullptr;
    CachedTermInfo* cachedTermInfo = nullptr;
    float boost;

  public:
    Weight(Context& context, SparseTermQuery& query, int32_t flags,
           float multiplier)
        : Query::Weight(context, query, flags), query(query),
          boost(multiplier * query.getQueryWeight()) {
      if ((flags & NEED_SCORES) == 0) traits |= IS_CONSTANT_SCORING;
      cachedFieldInfo = context.getCachedFieldInfo(query.getField());
      if (cachedFieldInfo != nullptr) {
        cachedTermInfo = context.getDeferredTermInfo(query, *cachedFieldInfo, query.getTerm(), TERM_STATS | TERM_DOCS);
      }
    }

    Query::Scorer* createScorerImpl(MemPool& targetPool, IndexReader::Segment& segment) override;

    CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
      int64_t docs = cachedTermInfo ? cachedTermInfo->docFreq(segment.ord) : 0;
      return countBound(segment, domain, docs, CountHow::METADATA);
    }

    class Supplier final : public Query::ScorerSupplier {
      SparseTermQuery::Weight& weight;
      IndexReader::Segment& segment;

      class Plan final : public Query::ScorerPlan {
        Supplier& supplier;
      protected:
        Query::Scorer* buildScorer(MemPool& targetPool) override {
          return supplier.weight.createScorer(targetPool, supplier.segment);
        }
        Query::Scorer* buildIndependentScorer(MemPool& targetPool) override {
          return supplier.weight.createScorer(targetPool, supplier.segment);
        }
        DocsOnlyEnum* buildDocsOnlyEnum(MemPool& targetPool) override {
          if (supplier.weight.cachedTermInfo == nullptr) return nullptr;
          return supplier.weight.cachedTermInfo
              ->useDocsEnum<DocsEnumTier::DOCS>(targetPool, supplier.segment);
        }
      public:
        Plan(Supplier& supplier, const Query::PlanContext& planContext,
             const Query::ScorerShape& shape, int64_t cost)
          : Query::ScorerPlan(planContext, shape, cost), supplier(supplier) {}
      };

    public:
      Supplier(SparseTermQuery::Weight& weight, IndexReader::Segment& segment)
        : weight(weight), segment(segment) {}

      int64_t cost() override {
        if (weight.cachedTermInfo == nullptr) return 0;
        return weight.cachedTermInfo->docFreq(segment.ord);
      }

      MembershipWork membershipWork(int32_t maxDoc) override {
        unused(maxDoc);
        double df = (double)cost();
        return {df, 16 * df, std::ceil(df / DocsEnumMeta::L1_DOCS), 85, 1024, 8 * df, true};
      }

      ScorerShape describeScorer(const PlanContext& buildContext) const override {
        unused(buildContext);
        return {
          .matchState = weight.cachedTermInfo == nullptr
                  || weight.cachedTermInfo->docFreq(segment.ord) == 0
              ? MatchState::EMPTY : MatchState::NONEMPTY,
          .directKind = DirectScorerKind::OTHER,
          .reportedTwoPhase = ReportedTwoPhase::NO,
          .windowFillClause = ClauseShape::DIRECT,
          .termDisjunctionClause = ClauseShape::NONE,
          .termConjunctionClause = ClauseShape::NONE,
          .independentTerm = IndependentTermAccess::UNSUPPORTED,
          .docsOnly = DocsOnlyAccess::SUPPORTED,
          .directDocSet = DirectDocSetAccess::UNSUPPORTED,
          .membershipConsumption = buildContext.membershipConsumption
                  == MembershipConsumption::CANDIDATES
              ? MembershipConsumption::CANDIDATES
              : MembershipConsumption::WINDOWS,
        };
      }

      ScorerPlan* resolve(MemPool& planPool, const PlanContext& planContext) override {
        return planPool.make<Plan>(*this, planContext, describeScorer(planContext), cost());
      }

      ScoreBlockFillKind scoreBlockFillKind() const noexcept override {
        return ScoreBlockFillKind::BLOCK_ITERATION;
      }
    };

    ScorerSupplier* scorerSupplierImpl(
        MemPool& targetPool, IndexReader::Segment& segment,
        SupplierExecutionMode executionMode) override {
      unused(executionMode);
      return targetPool.make<Supplier>(*this, segment);
    }
  };

  class Scorer final : public Query::Scorer {
  public:
    DocsFreqEnum& docsEnum;
    ImpactsIndex impacts;
    float boost;
    float minCompetitiveScore = 0.0f;
    int32_t shallowBlock = -1;
    int32_t shallowMainGroup = -1;
    int32_t shallowUpTo = -1;
    int32_t shallowTarget = -1;
    float shallowImpact = 0.0f;
    enum class ShallowGranularity { NONE, GROUP, BLOCK };
    ShallowGranularity shallowGranularity = ShallowGranularity::NONE;
    int32_t shallowGroup = -1;
    int64_t skippedImpactBlocks = 0;
    int32_t competitiveUpTo = PostingsReader::END;
    float competitiveBound = 0.0f;
    int32_t competitiveGroupCursor = -1;

    Scorer(DocsFreqEnum& docsEnum, float boost)
        : docsEnum(docsEnum), boost(boost) {
      competitiveBound = std::numeric_limits<float>::infinity();
    }

    Scorer(MemPool& pool, DocsFreqEnum& docsEnum, float boost)
        : Scorer(docsEnum, boost) {
      buildImpacts(pool);
    }

    bool hasImpacts() const { return !impacts.empty(); }

    void buildImpacts(MemPool& pool) {
      impacts.buildSparse(pool, docsEnum, boost);
      competitiveUpTo = PostingsReader::END;
      competitiveBound = hasImpacts() ? 0.0f : std::numeric_limits<float>::infinity();
      competitiveGroupCursor = -1;
    }

    int32_t LUXIR_NOINLINE skipNonCompetitiveBlocks(int32_t doc) {
      if (!hasImpacts() || !(minCompetitiveScore > 0.0f)) {
        competitiveUpTo = PostingsReader::END;
        competitiveBound = hasImpacts() ? 0.0f : std::numeric_limits<float>::infinity();
        return doc;
      }
      while (doc != PostingsReader::END) {
        auto landing = impacts.firstCompetitiveTarget(doc, minCompetitiveScore,
                                                      skippedImpactBlocks,
                                                      competitiveGroupCursor);
        competitiveGroupCursor = landing.group;
        if (landing.doc == PostingsReader::END) return PostingsReader::END;
        competitiveUpTo = landing.lastDoc;
        competitiveBound = landing.impact;
        if (landing.doc <= docsEnum.docId()) return docsEnum.docId();
        doc = docsEnum.advance(landing.doc);
        if (doc <= competitiveUpTo) return doc;
      }
      return doc;
    }

    int32_t competitivePosting(int32_t doc) {
      return doc <= competitiveUpTo ? doc : skipNonCompetitiveBlocks(doc);
    }

    int32_t nextCompetitive() {
      return competitivePosting(docsEnum.nextDoc());
    }

    int32_t advanceCompetitiveFrom(int32_t target) {
      if (!hasImpacts() || !(minCompetitiveScore > 0.0f)) {
        return docsEnum.advance(target);
      }
      return skipNonCompetitiveBlocks(target);
    }

    [[gnu::cold]] void reset() override {
      docsEnum.reset();
      minCompetitiveScore = 0.0f;
      shallowBlock = shallowMainGroup = shallowUpTo = shallowTarget = -1;
      shallowImpact = 0.0f;
      shallowGranularity = ShallowGranularity::NONE;
      shallowGroup = competitiveGroupCursor = -1;
      competitiveUpTo = PostingsReader::END;
      competitiveBound = hasImpacts() ? 0.0f : std::numeric_limits<float>::infinity();
    }

    [[gnu::cold]] void prepareMembership() override {
      docsEnum.prepareMembership();
    }

    int32_t advanceWindow(int32_t min, int32_t max) override {
      if (min >= max) return max;
      int32_t doc = docsEnum.docId();
      return doc < min ? docsEnum.advanceDocOnly(min) : doc;
    }

    int32_t next() override { return nextCompetitive(); }

    int32_t advance(int32_t target) override {
      return docsEnum.advance(target);
    }

    int32_t docId() override { return docsEnum.docId(); }

    float score() override {
      int32_t freq = docsEnum.termFreq();
      return boost * decodeF16((uint16_t)freq);
    }

    int32_t fillScoreBlock(int32_t* docs, float* scores, int32_t count,
                           int32_t upTo) override {
      assert(count >= 0);
      if (count <= 0) return 0;

      if (hasImpacts() && minCompetitiveScore > 0.0f) {
        return fillScoreBlockScalar(docs, scores, count, upTo);
      }

      int32_t filled = 0;
      while (filled < count) {
        auto [blockDocs, blockFreqs] = docsEnum.peekDocFreqBlock();
        int32_t available = (int32_t)blockDocs.size();
        if (available == 0) break;

        int32_t limit = std::min(available, count - filled);
        int32_t used = 0;
        if (blockDocs[(size_t)limit - 1] < upTo) {
          used = limit;
        } else {
          while (used < limit && blockDocs[(size_t)used] < upTo) used++;
        }
        if (used == 0) break;

        for (int32_t i = 0; i < used; i++) {
          docs[filled + i] = blockDocs[(size_t)i];
          scores[filled + i] = boost * decodeF16((uint16_t)blockFreqs[(size_t)i]);
        }
        docsEnum.consumeDocFreqBlock(used);
        filled += used;
        if (used < available) break;
      }
      return filled;
    }

    int32_t fillScoreBlockScalar(int32_t* docs, float* scores, int32_t count,
                                 int32_t upTo) {
      int32_t filled = 0;
      int32_t doc = docsEnum.docId();
      if (doc < 0) {
        doc = nextCompetitive();
      }
      while (filled < count && doc < upTo) {
        docs[filled] = doc;
        int32_t freq = docsEnum.termFreq();
        scores[filled] = boost * decodeF16((uint16_t)freq);
        filled++;
        doc = nextCompetitive();
      }
      return filled;
    }

    void fillWindowBits(std::span<uint64_t> windowBits, int32_t windowStart,
                        int32_t windowEnd) override {
      skipCount(SkipStats::countBulkFillCalls);
      if (windowEnd <= windowStart) return;
      docsEnum.intoBitSet(windowBits, windowStart, windowEnd);
    }

    DocsFreqEnum* windowFilterProbeDocsEnum() override {
      return &docsEnum;
    }

    void setMinCompetitiveScore(float minScore) override {
      bool rose = minScore > minCompetitiveScore;
      minCompetitiveScore = minScore;
      if (!rose || competitiveUpTo < 0) return;
      if (minScore > competitiveBound) {
        competitiveUpTo = -1;
      }
    }

    void resetShallowCursor() {
      shallowBlock = -1;
      shallowMainGroup = -1;
      shallowUpTo = -1;
      shallowImpact = 0.0f;
      shallowGranularity = ShallowGranularity::NONE;
    }

    bool refreshShallowIfParsed() {
      if (shallowGranularity == ShallowGranularity::GROUP && shallowMainGroup >= 0
          && impacts.groupParsed(shallowMainGroup)) {
        int32_t block = impacts.blockContainingInParsedGroup(shallowMainGroup, shallowTarget);
        int32_t last = impacts.groupLastBlock(shallowMainGroup);
        shallowBlock = block > last ? last : block;
        shallowUpTo = impacts.parsedBlockLastDoc(shallowBlock);
        shallowImpact = impacts.parsedBlockImpact(shallowBlock);
        shallowGranularity = ShallowGranularity::BLOCK;
        return true;
      }
      return false;
    }

    int32_t rangeStartDoc() const {
      return shallowGranularity == ShallowGranularity::NONE ? docsEnum.docId() : shallowTarget;
    }

    int32_t rangeStartBlockNoParse(int32_t group, int32_t startDoc) const {
      if (!impacts.groupParsed(group)) return impacts.groupFirstBlock(group);
      int32_t block = impacts.blockContainingInParsedGroup(group, startDoc);
      int32_t last = impacts.groupLastBlock(group);
      return block > last ? last : block;
    }

    int32_t rangeEndBlockNoParse(int32_t group, int32_t upTo) const {
      if (!impacts.groupParsed(group) || upTo > impacts.groupLastDoc(group))
        return impacts.groupLastBlock(group);
      int32_t block = impacts.blockContainingInParsedGroup(group, upTo);
      int32_t last = impacts.groupLastBlock(group);
      return block > last ? last : block;
    }

    float getMaxScore(int32_t upTo) override {
      if (!hasImpacts()) return std::numeric_limits<float>::infinity();
      if (upTo == PostingsReader::END) return impacts.globalMaxImpact();

      refreshShallowIfParsed();

      if (upTo <= shallowUpTo) return shallowImpact;

      int32_t groupCount = impacts.numGroups();
      int32_t startDoc = rangeStartDoc();
      int32_t startGroup = shallowGranularity == ShallowGranularity::NONE
          ? impacts.groupContainingFrom(-1, startDoc) : shallowMainGroup;
      if (startGroup >= groupCount)
        return std::numeric_limits<float>::infinity();

      int32_t upGroup;
      if (upTo <= impacts.groupLastDoc(startGroup)) {
        upGroup = startGroup;
      } else {
        upGroup = impacts.groupContainingFrom(startGroup, upTo);
        if (upGroup >= groupCount) upGroup = groupCount - 1;
      }
      if (upGroup < startGroup) return std::numeric_limits<float>::infinity();

      int32_t startBlock = rangeStartBlockNoParse(startGroup, startDoc);
      int32_t upBlock = rangeEndBlockNoParse(upGroup, upTo);
      if (upBlock < startBlock) return std::numeric_limits<float>::infinity();
      if (startBlock == impacts.groupFirstBlock(startGroup)
          && upBlock == impacts.groupLastBlock(upGroup)) {
        if (upGroup == groupCount - 1) return impacts.maxGroupImpactFrom(startGroup);
        return impacts.maxGroupImpactInRange(startGroup, upGroup);
      }
      return impacts.maxImpactInRangeNoParse(startBlock, upBlock);
    }

    ScoreBounds getScoreBounds(int32_t upTo) override {
      return ScoreBounds::nonNegative(getMaxScore(upTo));
    }

    float refineMaxScore(int32_t upTo) override {
      if (!hasImpacts()) return std::numeric_limits<float>::infinity();
      int32_t startDoc = rangeStartDoc();
      int32_t startBlock = shallowGranularity == ShallowGranularity::BLOCK
          ? shallowBlock
          : impacts.blockContainingFrom(shallowBlock, startDoc);
      if (startBlock >= impacts.blockCount())
        return std::numeric_limits<float>::infinity();

      int32_t upBlock;
      if (upTo <= impacts.parsedBlockLastDoc(startBlock)) {
        upBlock = startBlock;
      } else {
        upBlock = impacts.blockContainingFrom(startBlock, upTo);
        if (upBlock >= impacts.blockCount()) upBlock = impacts.blockCount() - 1;
      }
      if (upBlock < startBlock) return std::numeric_limits<float>::infinity();
      float bound = impacts.maxImpactInRangeParsed(startBlock, upBlock);
      refreshShallowIfParsed();
      return bound;
    }

    ScoreBounds refineScoreBounds(int32_t upTo) override {
      return ScoreBounds::nonNegative(refineMaxScore(upTo));
    }

    float getMaxScoreForSetup(int32_t upTo) override {
      if (!hasImpacts()) return std::numeric_limits<float>::infinity();
      if (upTo == PostingsReader::END) return impacts.globalMaxImpact();
      int32_t startGroup = shallowGroup >= 0
          ? shallowGroup
          : impacts.groupContainingFrom(-1, docsEnum.docId());
      int32_t groupCount = impacts.numGroups();
      if (startGroup >= groupCount)
        return std::numeric_limits<float>::infinity();
      int32_t upGroup;
      if (upTo <= impacts.groupLastDoc(startGroup)) {
        upGroup = startGroup;
      } else {
        upGroup = impacts.groupContainingFrom(startGroup, upTo);
        if (upGroup >= groupCount) upGroup = groupCount - 1;
      }
      if (upGroup < startGroup) return std::numeric_limits<float>::infinity();
      if (upGroup == groupCount - 1) return impacts.maxGroupImpactFrom(startGroup);
      return impacts.maxGroupImpactInRange(startGroup, upGroup);
    }

    int32_t advanceShallowForSetup(int32_t target) override {
      if (!hasImpacts()) return PostingsReader::END;
      shallowGroup = impacts.groupContainingFrom(shallowGroup, target);
      return shallowGroup >= impacts.numGroups() ? PostingsReader::END
                                                 : impacts.groupLastDoc(shallowGroup);
    }

    int32_t advanceShallow(int32_t target) override {
      if (!hasImpacts()) return PostingsReader::END;
      if (target >= shallowTarget && target <= shallowUpTo && !refreshShallowIfParsed()) {
        shallowTarget = target;
        return shallowUpTo;
      }
      shallowTarget = target;
      shallowMainGroup = impacts.groupContainingFrom(shallowMainGroup, target);
      if (shallowMainGroup >= impacts.numGroups()) {
        resetShallowCursor();
        shallowTarget = target;
        return PostingsReader::END;
      }
      if (impacts.groupParsed(shallowMainGroup)) {
        int32_t block = impacts.blockContainingInParsedGroup(shallowMainGroup, target);
        int32_t last = impacts.groupLastBlock(shallowMainGroup);
        shallowBlock = block > last ? last : block;
        shallowUpTo = impacts.parsedBlockLastDoc(shallowBlock);
        shallowImpact = impacts.parsedBlockImpact(shallowBlock);
        shallowGranularity = ShallowGranularity::BLOCK;
      } else {
        shallowBlock = -1;
        shallowUpTo = impacts.groupLastDoc(shallowMainGroup);
        shallowImpact = impacts.maxGroupImpactInRange(shallowMainGroup, shallowMainGroup);
        shallowGranularity = ShallowGranularity::GROUP;
      }
      return shallowUpTo;
    }

    int64_t skippedBlocks() const { return skippedImpactBlocks; }
  };
};


// Top-level sparse vector query. Accepts a set of (term, queryWeight) pairs
// and lowers to a scored disjunction of SparseTermQuery clauses. The existing
// Block-Max WAND / MaxScore machinery handles pruning automatically.
class SparseQuery final : public luxir::Query {
  std::string_view field;
  std::span<const std::string_view> terms;
  std::span<const float> queryWeights;

public:
  SparseQuery(std::string_view field,
              std::span<const std::string_view> terms,
              std::span<const float> queryWeights)
      : Query(QueryKind::SPARSE), field(field), terms(terms),
        queryWeights(queryWeights) {
    assert(terms.size() == queryWeights.size());
  }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const SparseQuery&>(other);
    if (field != rhs.field || terms.size() != rhs.terms.size()) return false;
    for (size_t i = 0; i < terms.size(); i++) {
      if (terms[i] != rhs.terms[i]) return false;
      if (std::bit_cast<uint32_t>(queryWeights[i]) != std::bit_cast<uint32_t>(rhs.queryWeights[i]))
        return false;
    }
    return true;
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), field);
    value = mixHash(value, terms.size());
    for (size_t i = 0; i < terms.size() && i < 4; i++) {
      value = mixHash(value, terms[i]);
      value = mixHash(value, queryWeights[i]);
    }
    return value;
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    unused(ctx);
    return FilterKeyScope::UNCACHEABLE;
  }

  void validateLogicalImpl(
      PlanningContext& context, float multiplier) const override {
    unused(context);
    for (float w : queryWeights) {
      checkedBoostProduct(multiplier, w);
    }
  }

  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;

  Query::Weight* createWeight(Context& context, int32_t flags,
                              float multiplier = 1.0f) override {
    if (terms.empty()) {
      auto* noDocs = context.pool.make<MatchNoDocsQuery>();
      noDocs->markPlannerGenerated();
#ifndef NDEBUG
      if (context.logicalValidationActive()) {
        noDocs->validateLogical(context.planningContext(), multiplier);
      }
#endif
      return noDocs->createWeight(context, flags, multiplier);
    }

    auto clauses = context.pool.make_span<Query*>(terms.size());
    for (size_t i = 0; i < terms.size(); i++) {
      auto* q = context.pool.make<SparseTermQuery>(field, terms[i], queryWeights[i]);
      q->markPlannerGenerated();
#ifndef NDEBUG
      if (context.logicalValidationActive()) {
        q->validateLogical(context.planningContext(), multiplier);
      }
#endif
      clauses[i] = q;
    }
    BooleanQuery::ScorePolicy policy;
    policy.kind = BooleanQuery::ScorePolicy::SUM;
    return BooleanQuery::makeDisjunctionWeight(
        context, *this, clauses, policy, flags, multiplier);
  }
};

} // namespace luxir
