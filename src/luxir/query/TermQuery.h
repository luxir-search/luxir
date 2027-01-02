// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include "ImpactsIndex.h"
#include "Query.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/luxir_util.h"
#include "CatalogPredicates.h"

namespace luxir {

// A clause score rounded on its own before any caller adds it. Without the
// barrier the compiler contracts `sum += boost * score` into an fma, which
// skips the product's rounding, so a boosted clause would add a different
// value on a rescoring path than on a block fill or a pull visit.
inline float roundedClauseScore(float score) {
#if defined(__has_builtin) && __has_builtin(__builtin_assoc_barrier)
  return __builtin_assoc_barrier(score);
#elif defined(__has_builtin) && __has_builtin(__arithmetic_fence)
  return __arithmetic_fence(score);
#else
  return score;
#endif
}

// What dis_max scores for the best and the sum of its parts. Both products are
// rounded, so it is the same number wherever it is computed.
inline float disMaxScore(float best, float sum, float tie) {
  return tie == 0.0f ? best : roundedClauseScore((1.0f - tie) * best) + roundedClauseScore(tie * sum);
}

// BM25 for one document frequency in one field. Segments may differ in whether
// they hold the lengths of a text field.
struct FieldBm25 {
  Similarity::BM25Scorer* scorer = nullptr;
  Similarity::BM25Scorer* normFree = nullptr;  // for segments that left the norms out

  explicit operator bool() const { return scorer != nullptr; }

  // No document of any segment has more.
  float highestScore() const {
    return std::max(scorer->highestScore(), normFree != nullptr ? normFree->highestScore() : 0.0f);
  }

  // shared is a scorer made before for the same statistics, or null.
  static FieldBm25 make(MemPool& pool, const CachedFieldInfo& field, const Similarity::TermStats& stats,
                        Similarity::BM25Scorer* shared = nullptr) {
    return make(pool, field, stats, Similarity(field.bm25), shared);
  }

  static FieldBm25 make(MemPool& pool, const CachedFieldInfo& field, const Similarity::TermStats& stats,
                        Similarity similarity, Similarity::BM25Scorer* shared = nullptr) {
    FieldBm25 made{.scorer = shared};
    // Segments decide norms, as in at(); the schema may no longer list a field
    // that older segments still hold.
    if (made.scorer == nullptr) {
      made.scorer = pool.make<Similarity::BM25Scorer>(similarity.getScorer(
          1.0f, field.fieldStats, stats, field.segInfos.type() == FieldType::TEXT));
    }
    // Only while some segment holds the field as text without norms.
    if (field.segInfos.hasNormFreeText()) {
      made.normFree = pool.make<Similarity::BM25Scorer>(
          similarity.getNormFreeScorer(1.0f, similarity.idf(field.fieldStats, stats)));
    }
    return made;
  }

  static FieldBm25 withIdf(MemPool& pool, const CachedFieldInfo& field, float idf, Similarity similarity) {
    // Segments decide norms, as in at(). STRING and ID never have norms.
    FieldBm25 made{.scorer = pool.make<Similarity::BM25Scorer>(1.0f, similarity.k1, similarity.b, idf,
        similarity.avgFieldLength(field.fieldStats), field.segInfos.type() == FieldType::TEXT)};
    if (field.segInfos.hasNormFreeText()) {
      made.normFree = pool.make<Similarity::BM25Scorer>(similarity.getNormFreeScorer(1.0f, idf));
    }
    return made;
  }

  // For a segment that has the field: its norms, or null, and the scorer.
  std::pair<NormsReader*, const Similarity::BM25Scorer*> at(
      MemPool& pool, IndexReader::Segment& segment, const CachedFieldInfo& field) const {
    const auto* info = field.segInfos.at(segment.ord);
    if (info->norms()) {
#ifndef NDEBUG
      field.assertNormsReady((size_t)segment.ord);
#endif
      return {pool.make<NormsReader>(segment.postingsReader(), *info), scorer};
    }
    // A text segment written without norms (norms: false or index_options: docs).
    if (CachedFieldInfo::normFree(*info)) {
      assert(normFree != nullptr);
      return {nullptr, normFree};
    }
    return {nullptr, scorer};
  }
};

class TermQuery final : public luxir::Query {
protected:
  std::string_view field;
  std::string_view term;
  Similarity::TermStats injectedTermStats = {};
  // Scores a sparse_vector dimension; ignored by other fields.
  Similarity::FeatureFunction feature;
  float boost;
  bool useFrontierBound;
  bool hasInjectedTermStats = false;
public:
  bool recoverableAsPredicate() const noexcept override { return true; }

  class Scorer;
  class TermBulkScorer;
  static inline bool disableScoredBulkForTests = false;
  // An array of up to about one percent of the segment still leads a term
  // with several times as many postings: a window with so few candidates costs
  // more to prepare and decode than they cost to look up.
  static constexpr int32_t kArrayLeadDensityInverse = 96;
  static constexpr int32_t kArrayLeadPostingsRatio = 6;

  TermQuery(std::string_view field, std::string_view term, float boost = 1.0f,
            bool useFrontierBound = true, const Similarity::FeatureFunction& feature = {})
      : Query(QueryKind::TERM), field(field), term(term), feature(feature), boost(boost),
        useFrontierBound(useFrontierBound) {}

  TermQuery(std::string_view field, std::string_view term,
            const Similarity::TermStats& injectedTermStats, float boost = 1.0f,
            bool useFrontierBound = true)
      : Query(QueryKind::TERM), field(field), term(term),
        injectedTermStats(injectedTermStats), boost(boost),
        useFrontierBound(useFrontierBound), hasInjectedTermStats(true) {}

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const TermQuery&>(other);
    return !hasInjectedTermStats && !rhs.hasInjectedTermStats
        && field == rhs.field && term == rhs.term
        && useFrontierBound == rhs.useFrontierBound && feature == rhs.feature;
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), field);
    value = mixHash(value, term);
    value = mixHash(value, (uint8_t) feature.kind);
    value = mixHash(value, useFrontierBound);
    return mixHash(value, hasInjectedTermStats);
  }

  std::string_view getField() const {
    return field;
  }

  std::string_view getTerm() const {
    return term;
  }

  float getBoost() const {
    return boost;
  }

  bool shouldUseFrontierBound() const {
    return useFrontierBound;
  }

  const Similarity::FeatureFunction& getFeature() const {
    return feature;
  }

  bool hasInjectedStats() const {
    return hasInjectedTermStats;
  }

  void validateLogicalImpl(
      PlanningContext& context, float multiplier = 1.0f) const override {
    unused(context);
    checkedBoostProduct(multiplier, boost);
  }

  MatchState mayMatch(const CatalogSummaryView& view) const override {
    return proof::termMatch(view, field, term);
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    unused(ctx);
    out.appendString(field);
    out.appendTerm(term);
    // Membership key: boost, the frontier-bound granularity flag, and
    // injected scoring stats all shape scores or skipping, never which docs
    // contain the term, so score-decorated variants share one entry.
    return FilterKeyScope::SEGMENT_STABLE;
  }

  const Similarity::TermStats& scoringTermStats(const CachedTermInfo& cachedTermInfo) const {
    return hasInjectedTermStats ? injectedTermStats : cachedTermInfo.termStats;
  }

  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;

  Query::Weight* createWeight(Context& context, int32_t flags,
                              float multiplier = 1.0f) override;

  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;

  class Weight final : public Query::Weight {
  protected:
    luxir::CachedFieldInfo* cachedFieldInfo = nullptr;
    luxir::CachedTermInfo* cachedTermInfo = nullptr;
    FieldBm25 bm25;
    const luxir::Similarity::FeatureScorer* featureScorer = nullptr; // sparse_vector fields
    float boost;
    bool sparse = false;
    bool frontierBound = true;
  public:
    Weight(Context& context, TermQuery& query, int32_t flags, float multiplier)
            : Query::Weight(context, query, flags),
              boost(multiplier * query.getBoost()), frontierBound(query.shouldUseFrontierBound()) {
      bool needScores = (flags & NEED_SCORES) != 0;
      // Filter-style terms match normally but always score 0.
      if (!needScores) traits |= IS_CONSTANT_SCORING;
      cachedFieldInfo = context.getCachedFieldInfo(query.getField());
      auto type = FieldType::NONE;
      if (cachedFieldInfo != nullptr) {
        type = cachedFieldInfo->segInfos.type();
        sparse = type == FieldType::SPARSE_VECTOR;
        cachedTermInfo = context.getDeferredTermInfo(query, *cachedFieldInfo, query.getTerm(),
            TERM_STATS | TERM_DOCS | ((needScores && !sparse) ? FIELD_NORMS : 0));
      }
      if (needScores && sparse && cachedTermInfo != nullptr) featureScorer = makeFeatureScorer(context, query);
      // Only set up the BM25 sim scorer when this clause's score is actually
      // read. FuzzyQuery injects blended stats per clause, so those scorers are
      // weight-local; normal term queries keep sharing the cached scorer.
      if (needScores && !sparse && cachedTermInfo != nullptr) {
        bm25 = FieldBm25::make(context.pool, *cachedFieldInfo, query.scoringTermStats(*cachedTermInfo),
                               query.hasInjectedStats() ? nullptr : cachedTermInfo->simScorer);
        if (!query.hasInjectedStats()) cachedTermInfo->simScorer = bm25.scorer;
      }
    }

    // A projected posting list can use another query's score function and
    // the original field's norms. The multiplier is already in the scorer.
    Weight(Context& context, const Query& owner, int32_t flags, CachedFieldInfo& normsField,
           CachedTermInfo& postings, FieldBm25 scorer)
        : Query::Weight(context, owner, flags), cachedFieldInfo(&normsField),
          cachedTermInfo(&postings), bm25(scorer), boost(1.0f) {
      if (!needsScores()) traits |= IS_CONSTANT_SCORING;
    }

    bool docsReady(size_t segment) const { return !cachedTermInfo || (cachedTermInfo->available(segment) & TERM_DOCS); }

    // The default saturation pivot is the weight whose code is the term's mean
    // code over the reader's segments, as Lucene's computePivotFeatureValue.
    const luxir::Similarity::FeatureScorer* makeFeatureScorer(Context& context, const TermQuery& query) {
      using Fn = luxir::Similarity::FeatureFunction::Kind;
      auto fn = query.getFeature();
      if (fn.kind == Fn::LINEAR) {
        static const luxir::Similarity::FeatureScorer linear;
        return &linear;
      }
      if (fn.kind == Fn::SATURATION && fn.pivot == 0.0f) {
        const auto& stats = query.scoringTermStats(*cachedTermInfo);
        int64_t code = stats.docFreq > 0 ? stats.totalTermFreq / stats.docFreq : 1;
        fn.pivot = decodeBinary16((uint16_t) std::clamp<int64_t>(code, 1, 0x7bff));
      }
      return context.pool.make<luxir::Similarity::FeatureScorer>(fn);
    }

    Query::Scorer* createScorerImpl(luxir::MemPool& targetPool, luxir::IndexReader::Segment& segment) override {
      if (cachedTermInfo == nullptr) {
        // term doesn't exist in any segment
        return nullptr;
      }
      luxir::DocsFreqEnum* docsEnum = cachedTermInfo->useDocsEnum<DocsEnumTier::FREQS>(
          targetPool, segment);
      if (docsEnum == nullptr) {
        // term doesn't exist in this segment
        return nullptr;
      }

      if ((inputFlags & NEED_SCORES) == 0) {
        // Matching does not need norms or BM25 when score() is never read.
        return targetPool.make<TermQuery::Scorer>(
            *docsEnum, nullptr, nullptr, boost);
      }

      if (sparse) {
        return targetPool.make<TermQuery::Scorer>(targetPool, *docsEnum, nullptr, featureScorer, boost,
                                                  frontierBound);
      }

      auto [normsReader, simScorer] = bm25.at(targetPool, segment, *cachedFieldInfo);
      return targetPool.make<TermQuery::Scorer>(targetPool, *docsEnum, normsReader,
                                                simScorer, boost,
                                                frontierBound);
    }

    // A missing term is empty under any domain; otherwise docFreq is exact
    // only when eligibility does not restrict the segment.
    CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
      int64_t docs = cachedTermInfo ? cachedTermInfo->docFreq(segment.ord) : 0;
      return countBound(segment, domain, docs, CountHow::METADATA);
    }

    // Per-segment supplier that exposes the term's real cost (its number of docs
    // in this segment) so compound scorers can order leaders by cost. The
    // default supplier reports maxDoc for every clause, which is useless for
    // e.g. the min-should-match lead/tail split.
    class Supplier final : public Query::ScorerSupplier {
      TermQuery::Weight& weight;
      luxir::IndexReader::Segment& segment;

      class Plan final : public Query::ScorerPlan {
        Supplier& supplier;

      protected:
        Query::Scorer* buildScorer(MemPool& targetPool) override {
          return supplier.weight.createScorer(targetPool, supplier.segment);
        }

        Query::Scorer* buildIndependentScorer(
            MemPool& targetPool) override {
          return supplier.weight.createScorer(targetPool, supplier.segment);
        }

        DocsOnlyEnum* buildDocsOnlyEnum(MemPool& targetPool) override {
          if (supplier.weight.cachedTermInfo == nullptr) {
            return nullptr;
          }
          return supplier.weight.cachedTermInfo
              ->useDocsEnum<DocsEnumTier::DOCS>(
                  targetPool, supplier.segment);
        }

      public:
        [[gnu::cold]] bool supportsReset() const noexcept override {
          return unscoredResetUse() && !supplier.weight.needsScores();
        }

        Plan(Supplier& supplier, const Query::PlanContext& planContext,
             const Query::ScorerShape& shape, int64_t cost)
          : Query::ScorerPlan(planContext, shape, cost),
            supplier(supplier) {}
      };

    public:
      Supplier(TermQuery::Weight& weight, luxir::IndexReader::Segment& segment)
        : weight(weight), segment(segment) {}

      int64_t cost() override {
        if (weight.cachedTermInfo == nullptr) return 0;
        return weight.cachedTermInfo->docFreq(segment.ord);
      }

      MembershipWork membershipWork(int32_t maxDoc) override {
        unused(maxDoc);
        double df = (double)cost();
        // Warm exhaustive production costs about 14-16 instructions per
        // dense posting; sparse windows retain roughly 700 instructions of
        // dispatch/navigation. Round upward for admission, not execution.
        return {df, 16 * df, std::ceil(df / DocsEnumMeta::L1_DOCS), 85, 1024, 8 * df, true};
      }

      Query::ScorerShape describeScorer(
          const Query::PlanContext& buildContext) const override {
        unused(buildContext);
        return {
          .matchState = weight.cachedTermInfo == nullptr
                  || weight.cachedTermInfo->docFreq(segment.ord) == 0
              ? Query::MatchState::EMPTY
              : Query::MatchState::NONEMPTY,
          .directKind = Query::DirectScorerKind::TERM,
          .reportedTwoPhase = Query::ReportedTwoPhase::NO,
          .windowFillClause = Query::ClauseShape::DIRECT,
          .termDisjunctionClause = Query::ClauseShape::DIRECT,
          .termConjunctionClause = Query::ClauseShape::DIRECT,
          .independentTerm = Query::IndependentTermAccess::SUPPORTED,
          .docsOnly = Query::DocsOnlyAccess::SUPPORTED,
          .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
          .membershipConsumption = buildContext.membershipConsumption
                  == Query::MembershipConsumption::CANDIDATES
              ? Query::MembershipConsumption::CANDIDATES
              : Query::MembershipConsumption::WINDOWS,
        };
      }

      Query::ScorerPlan* resolve(
          MemPool& planPool,
          const Query::PlanContext& planContext) override {
        return planPool.make<Plan>(
            *this, planContext, describeScorer(planContext), cost());
      }

      ScoreBlockFillKind scoreBlockFillKind() const noexcept override {
        return ScoreBlockFillKind::BLOCK_ITERATION;
      }

      BulkPlan planBulk(
          BulkUse use, const BulkScorerContext& bulkContext) override {
        if (bulkContext.requireExactRankingScores) {
          BulkPlan plan;
          plan.rankingScoresExact = BulkAnswer::YES;
          return plan;
        }
        if (bulkContext.requireConstantCount) {
          if (segment.mayHaveDeletes()) {
            return {
              BulkAnswer::NO, BulkAnswer::NO, BulkAnswer::NO,
              BulkAnswer::NO,
            };
          }
          return {
            BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
            BulkAnswer::NO, nullptr, cost(),
          };
        }
        if (bulkContext.requireFilterConsumption || cost() == 0) return {};
        if (disableScoredBulkForTests && use == BulkUse::SCORED_WINDOWS) return {};
        BulkPlan plan{
          BulkAnswer::YES,
          BulkAnswer::YES,
          BulkAnswer::NO,
          BulkAnswer::NO,
        };
        plan.windowFilterConsumption = WindowFilterConsumption::FILL_OR_PROBE;
        if (bulkContext.requireCanonicalWindowScores && use == BulkUse::SCORED_WINDOWS
            && !weight.sparse && weight.boost > 0.0f) {
          // Point and block scoring use the same kernel for this term.
          plan.windowScores = WindowScores::EXACT_NONNEGATIVE;
        }
        if (!weight.needsScores() && isMembershipWindowUse(use)) {
          plan.statelessReposition = BulkAnswer::YES;
        }
        return plan;
      }

      BulkScorer* buildBulk(
          MemPool& targetPool, const BulkPlan& plan) override;
    };

    Query::ScorerSupplier* scorerSupplierImpl(
        luxir::MemPool& targetPool,
        luxir::IndexReader::Segment& segment,
        Query::SupplierExecutionMode executionMode) override {
      unused(executionMode);
      return targetPool.make<Supplier>(*this, segment);
    }

    bool canShareSegment(IndexReader::Segment&) const noexcept override { return true; }

  };

  class Scorer final : public Query::Scorer {
  public:
    luxir::DocsFreqEnum& docsEnum;
    // The linear kind and norm-free BM25 have no norms iterator.
    // simScorer is absent when scores are not needed; score() is then 0.
    std::optional<luxir::NormsReader::Iterator> normsIter;
    const uint8_t* flatNormsBase = nullptr;
    // CONSTANT or docid-addressed PACKED norms: O(1) by docid, no iterator.
    // CONSTANT also caches its byte in constantNorm (-1 otherwise).
    const luxir::NormsReader* byDocNorms = nullptr;
    int32_t constantNorm = -1;
    const luxir::Similarity::TermScorer* simScorer;
    ImpactsIndex impacts;
    float minCompetitiveScore = 0.0f;
    enum class ShallowGranularity { NONE, GROUP, BLOCK };
    // Shallow cursor: the group or block containing the last advanceShallow
    // target, with its lastDoc/impact cached so repeated targets answer
    // without touching chunks.  GROUP means the group is still unparsed and
    // shallowImpact is the group frontier bound. BLOCK means the group is
    // parsed and shallowImpact is the exact block bound. shallowUpTo is -1
    // whenever the cursor is invalid.
    int32_t shallowBlock = -1;
    int32_t shallowMainGroup = -1;
    int32_t shallowUpTo = -1;
    int32_t shallowTarget = -1;
    float shallowImpact = 0.0f;
    ShallowGranularity shallowGranularity = ShallowGranularity::NONE;
    // Group cursor for the setup-only bound methods; independent of the
    // main shallow cursor above.
    int32_t shallowGroup = -1;
    // Query-time multiplier for boosted term clauses, e.g. fuzzy rewrites.
    float boost;
    int64_t skippedImpactBlocks = 0;
    int32_t competitiveUpTo = PostingsReader::END;
    float competitiveBound = 0.0f;
    // Monotone impact-group resume hint for skipNonCompetitiveBlocks.
    int32_t competitiveGroupCursor = -1;

    Scorer(luxir::DocsFreqEnum& docsEnum, luxir::NormsReader* normsReader,
           const luxir::Similarity::TermScorer* simScorer, float boost = 1.0f,
           bool useFrontierBound = true)
            : docsEnum(docsEnum), simScorer(simScorer), boost(boost) {
      unused(useFrontierBound);
      assert(normsReader == nullptr || simScorer != nullptr);
      if (normsReader != nullptr) {
        normsIter.emplace(*normsReader);
        flatNormsBase = normsReader->flatBase();
        if (normsReader->isConstant()) {
          byDocNorms = normsReader;
          constantNorm = normsReader->constantValue();
        } else if (normsReader->isPackedByDoc()) {
          byDocNorms = normsReader;
        }
      }
      competitiveBound = std::numeric_limits<float>::infinity();
    }

    Scorer(luxir::MemPool& pool, luxir::DocsFreqEnum& docsEnum, luxir::NormsReader* normsReader,
           const luxir::Similarity::TermScorer* simScorer, float boost = 1.0f,
           bool useFrontierBound = true)
            : Scorer(docsEnum, normsReader, simScorer, boost, useFrontierBound) {
      buildImpacts(pool, useFrontierBound);
    }

    [[gnu::cold]] void prepareMembership() override {
      docsEnum.prepareMembership();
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

    bool hasImpacts() const {
      return !impacts.empty();
    }

    void buildImpacts(luxir::MemPool& pool, bool useFrontierBound = true) {
      if (simScorer == nullptr) {
        competitiveUpTo = PostingsReader::END;
        competitiveBound = std::numeric_limits<float>::infinity();
        return;
      }
      impacts.build(pool, docsEnum, *simScorer, boost, useFrontierBound);
      competitiveUpTo = PostingsReader::END;
      competitiveBound = hasImpacts() ? 0.0f : std::numeric_limits<float>::infinity();
      competitiveGroupCursor = -1;
    }

    int32_t blockContaining(int32_t target) const {
      return impacts.blockContaining(target);
    }

    int32_t LUXIR_NOINLINE skipNonCompetitiveBlocks(int32_t doc) {
      if (!hasImpacts() || !(minCompetitiveScore > 0.0f)) {
        competitiveUpTo = PostingsReader::END;
        competitiveBound = hasImpacts() ? 0.0f : std::numeric_limits<float>::infinity();
        return doc;
      }
      // The impacts index resolves the whole hop internally (skipping dead
      // groups on their corner bounds without parsing them); the enum advances
      // ONCE per competitive landing rather than once per block. doc may run
      // ahead of the enum (a window skip hopping from a window boundary); the
      // enum only moves once a landing past its position is known.
      while (doc != PostingsReader::END) {
        skipCount(SkipStats::impactCompetitiveColdLookups);
        auto landing = impacts.firstCompetitiveTarget(doc, minCompetitiveScore,
                                                      skippedImpactBlocks,
                                                      competitiveGroupCursor);
        competitiveGroupCursor = landing.group;
        if (landing.doc == PostingsReader::END) {
          docsEnum.discardRemaining();
          return PostingsReader::END;
        }
        competitiveUpTo = landing.lastDoc;
        competitiveBound = landing.impact;
        if (landing.doc <= docsEnum.docId()) {
          return docsEnum.docId();
        }
        doc = docsEnum.advance(landing.doc);
        if (doc <= competitiveUpTo) {
          return doc;
        }
      }
      return doc;
    }

    // Window-skip advance: move to the first competitive posting at or after
    // target. Unlike advance(), the impacts index resolves the hop first, so
    // the enum lands once on a competitive block instead of decoding the
    // block at target only to hop away from it.
    int32_t advanceCompetitiveFrom(int32_t target) {
      if (!hasImpacts() || !(minCompetitiveScore > 0.0f)) {
        return docsEnum.advance(target);
      }
      return skipNonCompetitiveBlocks(target);
    }

    int32_t competitivePosting(int32_t doc) {
      return doc <= competitiveUpTo ? doc : skipNonCompetitiveBlocks(doc);
    }

    int32_t nextCompetitive() {
      return competitivePosting(docsEnum.nextDoc());
    }

    int32_t next() override {
      return nextCompetitive();
    }

    int32_t advance(int32_t target) override {
      return docsEnum.advance(target);
    }

    // Docs-only strict advance for count-only consumers that also window-fill
    // this scorer: fills switch the enum to docs-only consumption, and the
    // scored advance() may not follow it.
    int32_t advanceDocOnly(int32_t target) {
      return docsEnum.advanceDocOnly(target);
    }

    int32_t advanceScoredProbe(int32_t target) {
      return docsEnum.advanceScoredProbe(target);
    }

    int32_t nextScoredProbe() {
      return docsEnum.advanceScoredProbe(docsEnum.docId() + 1);
    }

    bool matchScoredProbe(int32_t target, float& score) LUXIR_INLINE {
      if (simScorer == nullptr) {
        int32_t doc = docsEnum.docId();
        if (doc < target) {
          doc = docsEnum.advanceScoredProbe(target);
        }
        score = 0.0f;
        return doc == target;
      }
      int32_t tf;
      if (!docsEnum.matchScoredProbe(target, tf)) {
        return false;
      }
      score = scoreDoc(target, tf);
      return true;
    }

    /// doc we are positioned on
    int32_t docId() override {
      return docsEnum.docId();
    }

    int32_t advanceWindow(int32_t min, int32_t max) override {
      if (min >= max) return max;
      int32_t doc = docsEnum.docId();
      // Window fills consume docs without frequencies. Keep bounded probes
      // on that protocol, including a probe after a previous word fill.
      return doc < min ? docsEnum.advanceDocOnly(min) : doc;
    }

    // Keep scoring without flat norms out-of-line at the per-doc score() call site.
    //
    // score() is the vtable target the per-doc disjunction path calls once per
    // matching doc. Keep the norm iterator out-of-line here so scorer code size stays
    // stable. Block scoring (fillScoresFromSpans) deliberately does NOT use this
    // helper, so the block/throughput path still inlines the lookup.
    //
    // Without this NOINLINE, BM_FullTextScoreTopKBulkDisjunction/bulk_few
    // regressed +43.5% in a gcc-release A/B - and bulk_few does not even execute
    // the edit that triggered it; the inliner just re-evaluated the whole TU.
    // This is a fragile codegen workaround, not a fundamental constraint.
    // REVISIT with a future compiler: re-run that benchmark with and without
    // LUXIR_NOINLINE and drop it if the inliner no longer over-pulls.
    // Observed on: g++ (Ubuntu) 16.0.1 20260322 experimental (trunk r16-8246).
    int64_t lookupNorm(int32_t doc) {
      // Flat norms (the common text case) are a direct byte load - same
      // equivalence the block path (fillScoresFromSpans) already relies on.
      if (flatNormsBase != nullptr) {
        return flatNormsBase[doc];
      }
      if (constantNorm >= 0) {
        return constantNorm;
      }
      if (byDocNorms != nullptr) {
        return byDocNorms->packedByDocValue(doc);
      }
      if (normsIter) {
        [[maybe_unused]] int32_t normDoc = normsIter->advance(doc);
        assert(normDoc == doc);
        return normsIter->value();
      }
      // The no-norms scorer's LUT is constant, including code zero. The
      // postings reader also synthesizes zero for norm-free impact headers.
      return 0;
    }

    float LUXIR_NOINLINE scoreWithoutFlatNorms(int32_t doc, int32_t tf) {
      if (simScorer->isFeature()) return simScorer->feature().score(tf, boost);
      return roundedClauseScore(boost * simScorer->bm25().score((float) tf, lookupNorm(doc)));
    }

    float score() override {
      if (simScorer == nullptr) return 0.0f;
      auto docid = docsEnum.docId();
      int32_t tf = docsEnum.termFreq();
      return scoreDoc(docid, tf);
    }

    // Only BM25 has norms, so the flat-norms path (one indexed byte read, kept
    // inline) does not test the scorer kind.
    LUXIR_INLINE float scoreDoc(int32_t doc, int32_t tf) {
      if (flatNormsBase != nullptr) {
        return roundedClauseScore(
            boost * simScorer->bm25().score((float) tf, flatNormsBase[doc]));
      }
      return scoreWithoutFlatNorms(doc, tf);
    }

    static void markCandidate(std::span<uint64_t> matchedWords, int32_t index) {
      if (!matchedWords.empty()) {
        matchedWords[(size_t) (index >> 6)] |= 1ULL << (index & 63);
      }
    }

    int32_t applyToCandidatesImpl(int32_t* docs, float* scores,
                                  int32_t size, bool required,
                                  std::span<uint64_t> matchedWords) {
      assert(size >= 0);
      assert(matchedWords.empty()
          || matchedWords.size() * 64 >= (size_t) size);
      const int64_t advanceCallsBefore = SkipStats::advanceCalls;
      const int64_t wordProbeBeginsBefore = SkipStats::scoredWordProbeAdvances;
      int32_t matches = 0;
      int32_t write = 0;
      int32_t current = docsEnum.docId();
      int32_t i = 0;
      while (i < size) {
        i = leapfrogCandidate(docs, size, i, current);
        if (i == size) {
          break;
        }
        int32_t target = docs[i];
        if (current < target) {
          current = docsEnum.advanceScoredProbe(target);
        }
        bool matched = current == target;
        matches += (int32_t) matched;
        if (matched) {
          markCandidate(matchedWords, i);
        }
        if (matched && simScorer != nullptr) {
          int32_t tf = docsEnum.termFreq();
          scores[i] += scoreDoc(target, tf);
        }
        if (required && matched) {
          if (write != i) {
            docs[write] = docs[i];
            scores[write] = scores[i];
          }
          write++;
        }
        i++;
      }
      if (SkipStats::enabled) {
        const int64_t advances = SkipStats::advanceCalls - advanceCallsBefore;
        const int64_t wordProbeBegins =
            SkipStats::scoredWordProbeAdvances - wordProbeBeginsBefore;
        SkipStats::applyToCandidatesCalls += 1;
        SkipStats::applyToCandidatesCandidates += size;
        SkipStats::applyToCandidatesAdvances += advances;
        SkipStats::applyToCandidatesMatches += matches;
        SkipStats::applyToCandidatesWordProbeBegins += wordProbeBegins;
        SkipStats::applyToCandidatesPlainAdvanceFallbacks += advances - wordProbeBegins;
      }
      return required ? write : size;
    }

    int32_t applyToCandidates(int32_t* docs, float* scores,
                              int32_t size, bool required) override {
      return applyToCandidatesImpl(docs, scores, size, required, {});
    }

    void addToCandidates(int32_t* docs, float* scores, int32_t size,
                         std::span<uint64_t> matchedWords) {
      applyToCandidatesImpl(docs, scores, size, false, matchedWords);
    }

    void addMatchesToCandidates(int32_t* docs, int32_t size,
                                std::span<uint64_t> matchedWords) {
      assert(size >= 0);
      assert(matchedWords.size() * 64 >= (size_t) size);
      int32_t current = docsEnum.docId();
      int32_t i = 0;
      while (i < size) {
        i = leapfrogCandidate(docs, size, i, current);
        if (i == size) {
          break;
        }
        int32_t target = docs[i];
        if (current < target) {
          current = docsEnum.advanceDocOnly(target);
        }
        if (current == target) {
          markCandidate(matchedWords, i);
        }
        i++;
      }
    }

    int32_t retainMatchesToCandidates(int32_t* docs, int32_t size) {
      assert(size >= 0);
      int32_t current = docsEnum.docId();
      int32_t read = 0;
      int32_t write = 0;
      while (read < size) {
        read = leapfrogCandidate(docs, size, read, current);
        if (read == size) {
          break;
        }
        int32_t target = docs[read];
        if (current < target) {
          current = docsEnum.advanceDocOnly(target);
        }
        if (current == target) {
          docs[write++] = target;
        }
        read++;
      }
      return write;
    }

    int32_t firstUnvisitedCompetitive() {
      int32_t doc = docsEnum.docId();
      if (doc < 0 || docsEnum.currentDocConsumed()) {
        return nextCompetitive();
      }
      return doc;
    }

    int32_t fillScoreBlockScalar(int32_t* docs, float* scores, int32_t count, int32_t upTo) {
      assert(count > 0);
      int32_t filled = 0;
      int32_t doc = firstUnvisitedCompetitive();
      while (filled < count && doc < upTo) {
        docs[filled] = doc;
        if (simScorer == nullptr) {
          scores[filled] = 0.0f;
        } else {
          int32_t tf = docsEnum.termFreq();
          scores[filled] = scoreDoc(doc, tf);
        }
        filled++;
        doc = nextCompetitive();
      }
      return filled;
    }

    // normBuf is bounded by the postings block size.
    LUXIR_NO_STACK_PROTECTOR
    void fillScoresFromSpans(float* scores, const int32_t* docs, const int32_t* freqs,
                             int32_t count) {
      if (simScorer == nullptr) {
        std::fill(scores, scores + count, 0.0f);
        return;
      }
      if (flatNormsBase != nullptr) {
        assert(count <= Postings::DOCS_BLOCK_SIZE);
        uint8_t normBuf[Postings::DOCS_BLOCK_SIZE];
        for (int32_t i = 0; i < count; i++) {
          normBuf[i] = flatNormsBase[docs[i]];
        }
        simScorer->bm25().scoreBlock(freqs, normBuf, boost, scores, count);
        return;
      }
      if (simScorer->isFeature()) {
        simScorer->feature().scoreBlock(freqs, boost, scores, count);
        return;
      }
      if (byDocNorms != nullptr) {
        assert(count <= Postings::DOCS_BLOCK_SIZE);
        uint8_t normBuf[Postings::DOCS_BLOCK_SIZE];
        if (constantNorm >= 0) {
          std::fill(normBuf, normBuf + count, (uint8_t) constantNorm);
        } else {
          byDocNorms->byDocValues(docs, count, normBuf);
        }
        simScorer->bm25().scoreBlock(freqs, normBuf, boost, scores, count);
        return;
      }
      for (int32_t i = 0; i < count; i++) {
        scores[i] = scoreFreqWithNorm(freqs[i], lookupNorm(docs[i]));
      }
    }

    int32_t fillScoreBlock(int32_t* docs, float* scores, int32_t count, int32_t upTo) override {
      assert(count >= 0);
      if (count <= 0) {
        return 0;
      }

      // The scalar path owns exact impact-threshold skipping. The block span
      // path is used by BS1, which does not push child term thresholds.
      if (hasImpacts() && minCompetitiveScore > 0.0f) {
        return fillScoreBlockScalar(docs, scores, count, upTo);
      }

      int32_t filled = 0;
      while (filled < count) {
        auto [blockDocs, blockFreqs] = docsEnum.peekDocFreqBlock();
        int32_t available = (int32_t) blockDocs.size();
        if (available == 0) {
          break;
        }

        int32_t limit = std::min(available, count - filled);
        int32_t used = 0;
        if (blockDocs[(size_t) limit - 1] < upTo) {
          used = limit;
        } else {
          while (used < limit && blockDocs[(size_t) used] < upTo) {
            used++;
          }
        }

        if (used == 0) {
          break;
        }
        std::copy_n(blockDocs.data(), used, docs + filled);
        fillScoresFromSpans(scores + filled, blockDocs.data(), blockFreqs.data(), used);
        docsEnum.consumeDocFreqBlock(used);
        filled += used;

        if (used < available) {
          break;
        }
      }
      return filled;
    }

    int32_t fillAcceptedScoreBlock(int32_t* docs, float* scores, int32_t count,
                                   int32_t upTo, DocSetProbe& accepted) override {
      return fillAcceptedScoreBlock(docs, scores, count, upTo, accepted,
                                   [](int32_t) LUXIR_INLINE { return true; });
    }

    int32_t fillAcceptedScoreBlock(int32_t* docs, float* scores, int32_t count,
                                   int32_t upTo, DocSetProbe& accepted, auto&& acceptsOther) {
      assert(count >= 0);
      if (count == 0) return 0;
      const bool competitive = hasImpacts() && minCompetitiveScore > 0.0f;
      if (competitive && firstUnvisitedCompetitive() >= upTo) {
        return 0;
      }

      int32_t filled = 0;
      while (filled < count) {
        auto [blockDocs, blockFreqs] = docsEnum.peekDocFreqBlock();
        if (blockDocs.empty()) break;

        int32_t end = upTo;
        if (competitive) {
          // Scalar fill includes the current posting even if it has no
          // certificate. Subsequent postings must pass nextCompetitive().
          int32_t certified = std::max(blockDocs.front(), competitiveUpTo);
          if (certified < end) end = certified + 1;
        }
        auto span = blockDocs;
        if (span.back() >= end) {
          auto after = screaming::gallopLowerBound(span.data(), span.data() + span.size(), end);
          span = span.first((size_t) (after - span.data()));
        }
        if (span.empty()) break;

        int32_t slots = count - filled;
        int32_t scratchDocs[Postings::DOCS_BLOCK_SIZE];
        int32_t freqs[Postings::DOCS_BLOCK_SIZE];
        // Intersect the whole span, even when only one output slot remains.
        // Use scratch docs only when matches could overflow the output.
        int32_t* matches = slots >= (int32_t) span.size() ? docs + filled : scratchDocs;
        int32_t n = 0;
        accepted.intersect(span, [&](int32_t doc, int32_t index) LUXIR_INLINE {
          if (!acceptsOther(doc)) return;
          matches[n] = doc;
          freqs[n++] = blockFreqs[(size_t) index];
        });
        int32_t used = (int32_t) span.size();
        if (matches == scratchDocs) {
          if (n >= slots) {
            n = slots;
            const int32_t* last = screaming::gallopLowerBound(
                span.data(), span.data() + span.size(), matches[n - 1]);
            used = (int32_t) (last - span.data()) + 1;
          }
          std::copy_n(matches, n, docs + filled);
        }
        if (n != 0) {
          fillScoresFromSpans(scores + filled, docs + filled, freqs, n);
          filled += n;
        }
        docsEnum.consumeDocFreqBlock(used);
        if (competitive ? nextCompetitive() >= upTo : span.size() < blockDocs.size()) break;
      }
      return filled;
    }

    // Consume postings below windowEnd while retaining each posting's
    // frequency at its window-relative doc offset. Unlike fillWindowBits(),
    // this keeps the enum in frequency-capable mode so the same cursor can
    // resume ordinary scored execution after the window.
    void fillWindowBitsAndFreqs(std::span<uint64_t> windowBits,
                                std::span<int32_t> windowFreqs,
                                int32_t windowStart, int32_t windowEnd) {
      assert(windowEnd >= windowStart);
      assert(windowFreqs.size() >= (size_t) (windowEnd - windowStart));
      skipCount(SkipStats::countBulkFillCalls);
      while (windowEnd > windowStart) {
        auto [blockDocs, blockFreqs] = docsEnum.peekDocFreqBlock();
        int32_t available = (int32_t) blockDocs.size();
        if (available == 0) {
          return;
        }

        int32_t used = 0;
        while (used < available && blockDocs[(size_t) used] < windowStart) {
          used++;
        }
        int32_t firstEmit = used;
        while (used < available && blockDocs[(size_t) used] < windowEnd) {
          used++;
        }
        for (int32_t i = firstEmit; i < used; i++) {
          int32_t offset = blockDocs[(size_t) i] - windowStart;
          windowBits[(size_t) (offset >> 6)] |= 1ULL << (offset & 63);
          windowFreqs[(size_t) offset] = blockFreqs[(size_t) i];
        }
        if (used > firstEmit) {
          skipCount(SkipStats::countBulkFillBlocks);
          if (SkipStats::enabled) {
            SkipStats::countBulkFillDocs += used - firstEmit;
          }
        }
        if (used == 0) {
          return;
        }
        docsEnum.consumeDocFreqBlock(used);
        if (used < available) {
          return;
        }
      }
    }

    float scoreFreqWithNorm(int32_t freq, int64_t encodedNorm) const {
      assert(simScorer != nullptr);
      return roundedClauseScore(simScorer->score(freq, encodedNorm, boost));
    }

    void fillWindowBits(std::span<uint64_t> windowBits, int32_t windowStart,
                        int32_t windowEnd) override {
      assert(windowEnd >= windowStart);
      skipCount(SkipStats::countBulkFillCalls);
      if (windowEnd <= windowStart) {
        return;
      }
      docsEnum.intoBitSet(windowBits, windowStart, windowEnd);
    }

    DocsFreqEnum* windowFilterProbeDocsEnum() override {
      return &docsEnum;
    }

    void setMinCompetitiveScore(float minScore) override {
      bool rose = minScore > minCompetitiveScore;
      minCompetitiveScore = minScore;
      if (!rose || competitiveUpTo < 0) {
        return;
      }
      if (minScore > competitiveBound) {
        competitiveUpTo = -1;
        skipCount(SkipStats::impactCertificateInvalidations);
      } else {
        skipCount(SkipStats::impactCertificateSurvivedRises);
      }
    }

    int32_t parsedBlockContainingClamped(int32_t group, int32_t target) const {
      int32_t block = impacts.blockContainingInParsedGroup(group, target);
      int32_t last = impacts.groupLastBlock(group);
      return block > last ? last : block;
    }

    int32_t rangeStartDoc() const {
      return shallowGranularity == ShallowGranularity::NONE ? docsEnum.docId() : shallowTarget;
    }

    void resetShallowCursor() {
      shallowBlock = -1;
      shallowMainGroup = -1;
      shallowUpTo = -1;
      shallowImpact = 0.0f;
      shallowGranularity = ShallowGranularity::NONE;
    }

    void setShallowToParsedBlock(int32_t target, int32_t group) {
      shallowMainGroup = group;
      shallowBlock = parsedBlockContainingClamped(group, target);
      shallowUpTo = impacts.parsedBlockLastDoc(shallowBlock);
      shallowImpact = impacts.parsedBlockImpact(shallowBlock);
      shallowGranularity = ShallowGranularity::BLOCK;
    }

    void setShallowToGroup(int32_t group) {
      shallowMainGroup = group;
      shallowBlock = -1;
      shallowUpTo = impacts.groupLastDoc(group);
      shallowImpact = impacts.maxGroupImpactInRange(group, group);
      shallowGranularity = ShallowGranularity::GROUP;
      skipCount(SkipStats::impactGroupShallowAnswers);
    }

    bool refreshShallowIfParsed() {
      if (shallowGranularity == ShallowGranularity::GROUP && shallowMainGroup >= 0
          && impacts.groupParsed(shallowMainGroup)) {
        setShallowToParsedBlock(shallowTarget, shallowMainGroup);
        return true;
      }
      return false;
    }

    int32_t rangeStartBlockNoParse(int32_t group, int32_t startDoc) const {
      if (!impacts.groupParsed(group)) {
        return impacts.groupFirstBlock(group);
      }
      return parsedBlockContainingClamped(group, startDoc);
    }

    int32_t rangeEndBlockNoParse(int32_t group, int32_t upTo) const {
      if (!impacts.groupParsed(group) || upTo > impacts.groupLastDoc(group)) {
        return impacts.groupLastBlock(group);
      }
      return parsedBlockContainingClamped(group, upTo);
    }

    // Bounds scores over [shallow target, upTo] once advanceShallow() has been
    // called (the Lucene ImpactsDISI contract - callers only score docs at or
    // past their shallow target); before any advanceShallow it bounds from the
    // current doc.  Using the stale current doc to WIDEN the range here made
    // block-max conjunction hops quadratic: the enum stays behind while the
    // target hops ahead, and the widened scan walked every block in between.
    float getMaxScore(int32_t upTo) override {
      if (simScorer == nullptr) return 0.0f;
      if (!hasImpacts()) {
        return std::numeric_limits<float>::infinity();
      }
      if (upTo == PostingsReader::END) {
        return impacts.globalMaxImpact();
      }

      refreshShallowIfParsed();

      // Bound contained in the cached shallow range: answered from the cursor.
      // GROUP is a coarse frontier bound; BLOCK is the exact parsed block
      // bound. A parsed group is refreshed above before this fast path.
      if (upTo <= shallowUpTo) {
        return shallowImpact;
      }

      int32_t groupCount = impacts.numGroups();
      int32_t startDoc = rangeStartDoc();
      int32_t startGroup = shallowGranularity == ShallowGranularity::NONE
          ? impacts.groupContainingFrom(-1, startDoc)
          : shallowMainGroup;
      if (startGroup >= groupCount) {
        return std::numeric_limits<float>::infinity();
      }

      int32_t upGroup;
      if (upTo <= impacts.groupLastDoc(startGroup)) {
        upGroup = startGroup;
      } else {
        upGroup = impacts.groupContainingFrom(startGroup, upTo);
        if (upGroup >= groupCount) {
          upGroup = groupCount - 1;
        }
      }
      if (upGroup < startGroup) {
        return std::numeric_limits<float>::infinity();
      }

      int32_t startBlock = rangeStartBlockNoParse(startGroup, startDoc);
      int32_t upBlock = rangeEndBlockNoParse(upGroup, upTo);
      if (upBlock < startBlock) {
        return std::numeric_limits<float>::infinity();
      }
      if (startBlock == impacts.groupFirstBlock(startGroup)
          && upBlock == impacts.groupLastBlock(upGroup)) {
        if (upGroup == groupCount - 1) {
          return impacts.maxGroupImpactFrom(startGroup);
        }
        return impacts.maxGroupImpactInRange(startGroup, upGroup);
      }
      return impacts.maxImpactInRangeNoParse(startBlock, upBlock);
    }

    ScoreBounds getScoreBounds(int32_t upTo) override {
      return ScoreBounds::nonNegative(getMaxScore(upTo));
    }

    float refineMaxScore(int32_t upTo) override {
      if (simScorer == nullptr) return 0.0f;
      if (!hasImpacts()) {
        return std::numeric_limits<float>::infinity();
      }
      skipCount(SkipStats::impactRefinesTriggered);

      int32_t startDoc = rangeStartDoc();
      int32_t startBlock = shallowGranularity == ShallowGranularity::BLOCK
          ? shallowBlock
          : impacts.blockContainingFrom(shallowBlock, startDoc);
      if (startBlock >= impacts.blockCount()) {
        return std::numeric_limits<float>::infinity();
      }

      int32_t upBlock;
      if (upTo <= impacts.parsedBlockLastDoc(startBlock)) {
        upBlock = startBlock;
      } else {
        upBlock = impacts.blockContainingFrom(startBlock, upTo);
        if (upBlock >= impacts.blockCount()) {
          upBlock = impacts.blockCount() - 1;
        }
      }
      if (upBlock < startBlock) {
        return std::numeric_limits<float>::infinity();
      }
      float bound = impacts.maxImpactInRangeParsed(startBlock, upBlock);
      refreshShallowIfParsed();
      return bound;
    }

    ScoreBounds refineScoreBounds(int32_t upTo) override {
      return ScoreBounds::nonNegative(refineMaxScore(upTo));
    }

    float getMaxScoreForSetup(int32_t upTo) override {
      if (simScorer == nullptr) return 0.0f;
      if (!hasImpacts()) {
        return std::numeric_limits<float>::infinity();
      }
      if (upTo == PostingsReader::END) {
        return impacts.globalMaxImpact();
      }

      int32_t startGroup = shallowGroup >= 0
          ? shallowGroup
          : impacts.groupContainingFrom(-1, docsEnum.docId());
      int32_t groupCount = impacts.numGroups();
      if (startGroup >= groupCount) {
        return std::numeric_limits<float>::infinity();
      }

      int32_t upGroup;
      if (upTo <= impacts.groupLastDoc(startGroup)) {
        upGroup = startGroup;
      } else {
        upGroup = impacts.groupContainingFrom(startGroup, upTo);
        if (upGroup >= groupCount) {
          upGroup = groupCount - 1;
        }
      }
      if (upGroup < startGroup) {
        return std::numeric_limits<float>::infinity();
      }
      if (upGroup == groupCount - 1) {
        return impacts.maxGroupImpactFrom(startGroup);
      }
      return impacts.maxGroupImpactInRange(startGroup, upGroup);
    }

    int32_t advanceShallowForSetup(int32_t target) override {
      if (!hasImpacts()) return PostingsReader::END;
      shallowGroup = impacts.groupContainingFrom(shallowGroup, target);
      return shallowGroup >= impacts.numGroups() ? PostingsReader::END
                                                 : impacts.groupLastDoc(shallowGroup);
    }

    int32_t advanceShallow(int32_t target) override {
      if (!hasImpacts()) {
        return PostingsReader::END;
      }
      // Same-range fast path.  A cached GROUP range is refreshed if another
      // caller refined it since it was cached.
      if (target >= shallowTarget && target <= shallowUpTo && !refreshShallowIfParsed()) {
        shallowTarget = target;
        skipCount(SkipStats::shallowCacheHits);
        return shallowUpTo;
      }
      skipCount(SkipStats::shallowCursorMoves);
      shallowTarget = target;
      shallowMainGroup = impacts.groupContainingFrom(shallowMainGroup, target);
      if (shallowMainGroup >= impacts.numGroups()) {
        resetShallowCursor();
        shallowTarget = target;
        return PostingsReader::END;
      }
      if (impacts.groupParsed(shallowMainGroup)) {
        setShallowToParsedBlock(target, shallowMainGroup);
      } else {
        setShallowToGroup(shallowMainGroup);
      }
      return shallowUpTo;
    }

    int64_t skippedBlocks() const {
      return skippedImpactBlocks;
    }

    /// term frequency for current doc
    int termFreq() {
      return docsEnum.termFreq();
    }

    // make a pusher / visitor for term scorer?

  };

  class TermBulkScorer final : public BulkScorer {
    static constexpr int32_t kWindowSize = DocsEnumMeta::L1_DOCS;
    static constexpr int32_t kWindowWords = kWindowSize / 64;
    static_assert((kWindowSize % 64) == 0);

    TermQuery::Scorer* scorer;
    WindowFilter* windowFilter = nullptr;
    std::span<uint64_t> windowBits;
    std::span<int32_t> outDocs;
    std::span<float> outScores;
    int32_t maxDoc;
    int32_t windowStart = 0;
    int32_t windowEnd = 0;
    float minCompetitiveScore = std::numeric_limits<float>::lowest();
    ArrayDocSetCursor candidates;
    DomainWindow domain;

    void setWindowBounds(int32_t start, int32_t max) {
      windowStart = start;
      windowEnd = start + std::min(kWindowSize, max - start);
    }

    void clearWindowBits() {
      std::fill(windowBits.begin(), windowBits.end(), 0);
    }

    int64_t popCountWindowBits() const {
      int64_t total = 0;
      for (uint64_t bits : windowBits) {
        total += std::popcount(bits);
      }
      return total;
    }

    void prepareOutputWindow(ScoreWindow& out) {
      out.min = windowStart;
      out.max = windowEnd;
      out.size = 0;
      out.docs = outDocs;
      out.scores = outScores;
    }

    bool hasFillFilter() const {
      return windowFilter != nullptr && !windowFilter->probes();
    }

    LUXIR_INLINE bool prepareWindowFilter() {
      return !hasFillFilter() || windowFilter->prepare(windowStart, windowEnd);
    }

    bool arrayLeads(int64_t card) const {
      return filterDensityBelow(card, maxDoc, kMaskFilterDensityInverse)
          || (filterDensityBelow(card, maxDoc, kArrayLeadDensityInverse)
              && card * kArrayLeadPostingsRatio <= scorer->docsEnum.numDocs());
    }

    void compactScores(ScoreWindow& out, int32_t size, WindowFilter* probe) {
      for (int32_t i = 0; i < size; i++) {
        int32_t doc = outDocs[(size_t) i];
        float score = outScores[(size_t) i];
        if (score >= minCompetitiveScore && (probe == nullptr || probe->acceptsProbe(doc))) {
          outDocs[(size_t) out.size] = doc;
          outScores[(size_t) out.size] = score;
          out.size++;
        }
      }
    }

    int32_t scoreArrayWindow(ScoreWindow& out, const ArrDocSet& filter,
                             const DocSet* other, WindowFilter* mask, WindowFilter* probe,
                             int32_t min, int32_t max) {
      // A previous batch may have sought past its end. Keep that landing
      // eligible when it is in range, and skip array IDs before it.
      min = std::max(min, scorer->docId());
      if (min >= max) {
        out.max = max;
        return PostingsReader::END;
      }
      int32_t n = candidates.take(filter, min, max, outDocs, windowEnd,
                                  mask != nullptr && mask->requiresBoundedWindow() ? kWindowSize : max - min);
      windowStart = n == 0 ? min : outDocs.front();
      prepareOutputWindow(out);
      skipCount(SkipStats::termArrayLeadWindows);
      int32_t next = windowEnd >= max ? PostingsReader::END : windowEnd;
      if (n == 0) return PostingsReader::END;
      if (minCompetitiveScore > 0.0f && scorer->hasImpacts()) {
        scorer->advanceShallow(windowStart);
        if (scorer->getMaxScore(windowEnd - 1) < minCompetitiveScore) return next;
      }
      if (mask != nullptr || other != nullptr) {
        DocSetProbe accepted(other);
        if (mask != nullptr) {
          if (!mask->prepare(windowStart, windowEnd)) return next;
          auto words = mask->mask();
          accepted = DocSetProbe(words.words, words.origin);
        }
        int32_t kept = 0;
        accepted.intersect(outDocs.first((size_t) n), [&](int32_t doc, int32_t) LUXIR_INLINE {
          outDocs[(size_t) kept++] = doc;
        });
        if (kept == 0) return next;
        n = kept;
      }
      // Candidate scoring adds to its seed. Preserve negative zero when
      // producing scores and use positive zero for unscored candidates.
      std::fill_n(outScores.begin(), n, scorer->simScorer != nullptr ? -0.0f : 0.0f);
      n = scorer->applyToCandidates(outDocs.data(), outScores.data(), n, true);
      compactScores(out, n, probe);
      return next;
    }

    int32_t fillAcceptedScores(DocSetProbe& accepted, int32_t end) {
      skipCount(SkipStats::termPostingsLeadWindows);
      return scorer->fillAcceptedScoreBlock(outDocs.data(), outScores.data(),
                                            kWindowSize, end, accepted);
    }

    int32_t fillFilteredScores(const DocSet& filter, const DocSet* other, int32_t end) {
      DocSetProbe accepted(&filter);
      if (other == nullptr) return fillAcceptedScores(accepted, end);
      DocSetProbe additional(other);
      skipCount(SkipStats::termPostingsLeadWindows);
      return scorer->fillAcceptedScoreBlock(outDocs.data(), outScores.data(), kWindowSize, end,
                                            accepted, [&](int32_t doc) LUXIR_INLINE {
        return additional.get(doc);
      });
    }

    int32_t fillMaskedScores(DomainWindow::Mask mask, DocSet* filter) {
      if (filter != nullptr) {
        // The incoming domain can carry live docs or a parent restriction.
        if (filter->type == DocSet::BITSET) {
          std::ranges::fill(windowBits, ~0ULL);
          domain.intersect(filter, windowBits, windowStart, windowEnd);
        } else if (!domain.prepareMask(filter, windowBits, windowStart, windowEnd)) {
          return 0;
        }
        mask.intersect(windowBits, windowStart, windowEnd);
        mask = {windowBits, windowStart};
      }
      DocSetProbe accepted(mask.words, mask.origin);
      return fillAcceptedScores(accepted, windowEnd);
    }

    int32_t scoreMatchBoundedWindow(ScoreWindow& out, const DocSet& filter,
                                    const DocSet* other, WindowFilter* probe, int32_t doc, int32_t max) {
      windowStart = doc;
      windowEnd = max;
      int32_t n = fillFilteredScores(filter, other, max);
      if (n == kWindowSize) {
        // Resume after the last accepted posting without decoding ahead.
        windowEnd = outDocs[(size_t) n - 1] + 1;
      }
      prepareOutputWindow(out);
      compactScores(out, n, probe);
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }

    // Shared fill for the exhaustive window paths: the next window from min,
    // as term bits, then the incoming DocSet, then the attached WindowFilter.
    // Returns false when the window is empty before the term is consulted.
    LUXIR_INLINE bool fillFilteredWindowBits(DocSet* filter, int32_t min, int32_t max) {
      if (asArray(filter) == nullptr) {
        setWindowBounds(min, max);
      } else {
        setWindowBounds(std::min(domain.next(filter, min), max), max);
        windowEnd = domain.end(filter, windowStart, windowEnd);
        if (windowStart == windowEnd) return false;
      }
      if (!prepareWindowFilter()) return false;
      clearWindowBits();
      scorer->fillWindowBits(windowBits, windowStart, windowEnd);
      domain.intersect(filter, windowBits, windowStart, windowEnd);
      if (windowFilter != nullptr) {
        windowFilter->intersect(windowBits, windowStart);
      }
      return true;
    }

    void emitWindowBits(ScoreWindow& out) const {
      int32_t innerSize = windowEnd - windowStart;
      for (int32_t word = 0; word < kWindowWords; word++) {
        uint64_t bits = windowBits[(size_t) word];
        while (bits != 0) {
          int32_t bit = (int32_t) std::countr_zero(bits);
          int32_t index = (word << 6) + bit;
          if (index >= innerSize) {
            break;
          }
          assert(out.size < kWindowSize);
          out.docs[(size_t) out.size] = windowStart + index;
          out.size++;
          bits &= bits - 1;
        }
      }
    }

  public:
    TermBulkScorer(MemPool& pool, TermQuery::Scorer* scorer, int32_t maxDoc)
        : scorer(scorer),
          windowBits(pool.make_arr<uint64_t>((size_t) kWindowWords), (size_t) kWindowWords),
          outDocs(pool.make_arr<int32_t>((size_t) kWindowSize), (size_t) kWindowSize),
          outScores(pool.make_arr<float>((size_t) kWindowSize), (size_t) kWindowSize),
          maxDoc(maxDoc) {
    }

    [[gnu::cold]] void prepareMembership() override {
      scorer->prepareMembership();
      if (windowFilter != nullptr) windowFilter->prepareMembership();
    }

    [[gnu::cold]] void reposition(int32_t target) override {
      unused(target);
      assert(target >= 0 && target <= maxDoc);
      scorer->reset();
      // Leave the first posting unconsumed for intoBitSet. Its existing
      // block seek handles target on the first window.
      if (windowFilter != nullptr) windowFilter->reset();
      candidates = {};
      domain = {};
      windowStart = windowEnd = 0;
      minCompetitiveScore = std::numeric_limits<float>::lowest();
    }

    bool attachWindowFilter(WindowFilter* filter) override {
      assert(windowFilter == nullptr);
      windowFilter = filter;
      return true;
    }

    bool appendDocs(DocSetBuilder& builder) override {
      if (windowFilter != nullptr) return false;
      ReadRequestPoll poll;
      for (;;) {
        std::span<const int32_t> docs = scorer->docsEnum.peekDocOnlyBlock();
        if (docs.empty()) {
          return true;
        }
        poll();
        builder.addSorted(docs);
        scorer->docsEnum.consumeDocOnlyBlock((int32_t) docs.size());
      }
    }

    int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                            DocSet* filter, int32_t min, int32_t max) override {
      max = std::min(max, maxDoc);
      if (min >= max) {
        return PostingsReader::END;
      }
      if (filter != nullptr && filter->card() == 0) {
        return PostingsReader::END;
      }

      if (!fillFilteredWindowBits(filter, min, max)) {
        return windowEnd >= max ? PostingsReader::END : windowEnd;
      }
      int32_t wordCard = (int32_t) popCountWindowBits();
      if (domainOut != nullptr && wordCard != 0) {
        skipCount(SkipStats::bulkDomainWindowsFed);
        domainOut->addWindowWords(
            windowBits.data(), windowStart, windowEnd, wordCard);
      }
      count += wordCard;

      if (windowEnd >= max) {
        return PostingsReader::END;
      }
      return windowEnd;
    }

    bool supportsMatchWindows() const override {
      return true;
    }

    int32_t matchNextWindow(ScoreWindow& out, DocSet* filter,
                            int32_t min, int32_t max) override {
      out.min = min;
      out.max = min;
      out.size = 0;
      out.docs = outDocs;
      out.scores = outScores;

      max = std::min(max, maxDoc);
      if (min >= max) {
        return PostingsReader::END;
      }
      if (filter != nullptr && filter->card() == 0) {
        return PostingsReader::END;
      }

      bool filled = fillFilteredWindowBits(filter, min, max);
      out.min = windowStart;
      out.max = windowEnd;
      if (filled) emitWindowBits(out);
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }

    int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min, int32_t max,
                            float minCompetitiveScore) override {
      max = std::min(max, maxDoc);
      out.min = min;
      out.max = min;
      out.size = 0;
      out.docs = outDocs;
      out.scores = outScores;
      if (min >= max) {
        return PostingsReader::END;
      }
      const DocSet* parent = filter;
      auto* attached = windowFilter;
      auto* exact = attached == nullptr ? nullptr : attached->exactDocSet();
      DocSet* other = nullptr;
      if (exact != nullptr) {
        if (filter != exact) {
          other = filter;
          filter = exact;
          if (other != nullptr && (other->type == filter->type ? other->card() < filter->card()
                                                              : other->type == DocSet::ARRAY)) {
            std::swap(filter, other);
          }
        }
        attached = nullptr;
      }
      if ((filter != nullptr && filter->card() == 0) || (other != nullptr && other->card() == 0)) {
        return PostingsReader::END;
      }
      if (minCompetitiveScore > this->minCompetitiveScore) {
        this->minCompetitiveScore = minCompetitiveScore;
        scorer->setMinCompetitiveScore(minCompetitiveScore);
      }

      auto* probe = attached != nullptr && attached->probes() ? attached : nullptr;
      auto* mask = probe == nullptr ? attached : nullptr;
      const auto* array = asArray(filter);
      if (array != nullptr && arrayLeads(filter->card())) {
        return scoreArrayWindow(out, *array, other, mask, probe, min, max);
      }
      if (array != nullptr && exact != nullptr) {
        // Keep the attached set's words separate from the caller's scratch
        // so the restrictions can be intersected before scoring.
        mask = windowFilter;
        if (filter == exact) filter = other;
      }
      bool windowMasked = mask != nullptr || array != nullptr;
      auto nextMember = [&](int32_t from) {
        if (windowFilter != nullptr) from = windowFilter->nextMember(from, max);
        return parent != nullptr && parent != exact ? domain.nextMember(*parent, from, max) : from;
      };

      int32_t doc = scorer->docId();
      if (doc < min) {
        doc = scorer->advanceCompetitiveFrom(min);
      }
      if (!windowMasked && filter != nullptr && doc < max
          && this->minCompetitiveScore == std::numeric_limits<float>::lowest()) {
        int32_t member = nextMember(doc);
        if (doc < member) doc = scorer->advanceCompetitiveFrom(member);
        if (doc < max) return scoreMatchBoundedWindow(out, *filter, other, probe, doc, max);
      }
      while (doc < max) {
        setWindowBounds(doc, max);

        int32_t upTo = scorer->advanceShallow(doc);
        if (upTo != PostingsReader::END) {
          if (upTo < doc) {
            upTo = doc;
          }
          int32_t shallowEnd = upTo >= PostingsReader::END - 1 ? max : upTo + 1;
          windowEnd = std::min(windowEnd, shallowEnd);
        }

        float maxScore = scorer->getMaxScore(windowEnd - 1);
        if (std::isfinite(maxScore)
            && (double) maxScore < (double) this->minCompetitiveScore) {
          if (windowEnd >= max) {
            out.max = max;
            return PostingsReader::END;
          }
          doc = scorer->advanceCompetitiveFrom(windowEnd);
          continue;
        }

        prepareOutputWindow(out);
        if (windowMasked || filter != nullptr) {
          int32_t n = 0;
          if (mask == nullptr || mask->prepare(windowStart, windowEnd)) {
            n = windowMasked
                ? fillMaskedScores(mask != nullptr ? mask->mask() : DomainWindow::Mask{}, filter)
                : fillFilteredScores(*filter, other, windowEnd);
            compactScores(out, n, probe);
          }
          // The block cursor may still point at its last consumed posting.
          // Resume at the range boundary, independent of the enum position.
          // An empty window can be the first of many in a gap between members.
          int32_t next = n == 0 ? nextMember(windowEnd) : windowEnd;
          return next >= max ? PostingsReader::END : next;
        }
        int32_t blockDocs[Postings::DOCS_BLOCK_SIZE];
        float blockScores[Postings::DOCS_BLOCK_SIZE];
        int32_t n = 0;
        while ((n = scorer->fillScoreBlock(blockDocs, blockScores,
                                           Postings::DOCS_BLOCK_SIZE, windowEnd)) > 0) {
          for (int32_t i = 0; i < n; i++) {
            int32_t matchedDoc = blockDocs[i];
            float score = blockScores[i];
            if ((probe == nullptr || probe->acceptsProbe(matchedDoc))
                && score >= this->minCompetitiveScore) {
              assert(out.size < kWindowSize);
              out.docs[(size_t) out.size] = matchedDoc;
              out.scores[(size_t) out.size] = score;
              out.size++;
            }
          }
        }
        return windowEnd >= max ? PostingsReader::END : windowEnd;
      }
      out.max = max;
      return PostingsReader::END;
    }
  };

};

} // namespace luxir
