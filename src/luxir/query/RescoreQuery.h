// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "luxir/query/Query.h"
#include "luxir/util/ApiError.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/value/ValueExpr.h"

namespace luxir {

class RescoreQuery final : public Query {
  Query* child;
  ValueProgram* program;
  std::optional<float> constantOutput;

  // Where a weight finds the codes of a column.
  struct Codes {
    ColumnCodesSearch& search;
    const IndexReader& reader;
  };

  bool childNeedsScore(int32_t flags) const {
    return (flags & NEED_SCORES) != 0 && program->needsScore;
  }
  static int32_t childFlags(int32_t flags, bool needsScore) {
    return needsScore ? flags : flags & ~NEED_SCORES;
  }

  static ValueBounds scoreEnvironment(ScoreBounds bounds) {
    if (!std::isfinite(bounds.lo) || !std::isfinite(bounds.hi)
        || bounds.lo > bounds.hi) {
      return ValueBounds::unbounded(ValueType::DOUBLE);
    }
    ValueBounds out = ValueBounds::floatingRange((double)bounds.lo, (double)bounds.hi);
    out.minAttained = bounds.lo == bounds.hi;
    out.maxAttained = bounds.lo == bounds.hi;
    return out;
  }

  static ScoreBounds outputBounds(const ValueBounds& bounds, float multiplier) {
    if (bounds.certainty != BoundsCertainty::BOUNDED || bounds.mayBeMissing
        || bounds.alwaysMissing || valueArray(bounds.type)
        || bounds.type == ValueType::COLUMN_ONLY) {
      return ScoreBounds::unknown();
    }
    constexpr double MAX_FLOAT = (double)std::numeric_limits<float>::max();
    double low = 0.0;
    double high = 0.0;
    float outLow;
    float outHigh;
    if (bounds.type == ValueType::DOUBLE) {
      low = bounds.doubleMin;
      high = bounds.doubleMax;
      if (!std::isfinite(low) || !std::isfinite(high)
          || low < -MAX_FLOAT || high > MAX_FLOAT) {
        return ScoreBounds::unknown();
      }
      outLow = (float)low;
      outHigh = (float)high;
    } else {
      outLow = (float)bounds.intMin;
      outHigh = (float)bounds.intMax;
    }
    outLow *= multiplier;
    outHigh *= multiplier;
    if (!std::isfinite(outLow) || !std::isfinite(outHigh)) {
      return ScoreBounds::unknown();
    }
    if ((bounds.type == ValueType::DOUBLE && low == high)
        || (bounds.type == ValueType::INT64
            && bounds.intMin == bounds.intMax)) {
      return ScoreBounds::exact(outLow);
    }
    return {
        std::nextafter(outLow, -std::numeric_limits<float>::infinity()),
        std::nextafter(outHigh, std::numeric_limits<float>::infinity())};
  }

  static uint32_t factorNode(const ValueProgram& program);

  static BoundValueProgram* bindExpression(
      MemPool& pool, const ValueProgram& program, IndexReader::Segment& segment,
      ValueFieldInfos fields) {
    auto* expression = program.bind(pool, segment, fields);
    if (expression->bounds(program.rootNode).alwaysMissing) {
      throw RequestError(
          "rescore expression is always missing for a matchable "
          "segment; use def() in the expression or exists() in the "
          "child query");
    }
    return expression;
  }

  static float factorCeiling(const ValueBounds& bounds);

  // The least score of the child that can reach a positive floor with a factor
  // of at most `ceiling`.
  static float childFloor(float floor, float multiplier, double ceiling) {
    return Query::unscaleScoreFloor(Query::unscaleScoreFloor(floor, multiplier), ceiling);
  }

  enum class ConversionError { MISSING, EXPRESSION_RANGE, OUTPUT_RANGE };
  [[noreturn, gnu::cold]] static void throwConversionError(ConversionError error, int32_t doc);

  static LUXIR_INLINE float convertResult(const ValueResult& result, float multiplier, int32_t doc) {
    if (!result.valid) {
      throwConversionError(ConversionError::MISSING, doc);
    }
    constexpr double MAX_FLOAT = (double)std::numeric_limits<float>::max();
    float output;
    if (result.type == ValueType::DOUBLE) {
      double value = result.doubleValue;
      if (!std::isfinite(value) || value < -MAX_FLOAT || value > MAX_FLOAT) {
        throwConversionError(ConversionError::EXPRESSION_RANGE, doc);
      }
      output = (float)value;
    } else {
      output = (float)result.intValue;
    }
    output *= multiplier;
    if (!std::isfinite(output)) {
      throwConversionError(ConversionError::OUTPUT_RANGE, doc);
    }
    return output;
  }

  // Failed zone probes space out by powers of two. A profitable zone
  // restores the normal cadence for either scoring drive.
  struct ColumnWindowBackoff {
    int32_t retry = 0;
    int32_t misses = 0;

    void observe(int32_t doc, bool skipped) {
      constexpr int32_t patience = 32;
      if (skipped) {
        misses = 0;
      } else if (++misses >= patience) {
        int32_t shift = std::min(misses - patience, 8);
        retry = (int32_t)std::min<int64_t>(
            (int64_t)doc + ((int64_t)NumColumnFormat::LEAF_ZONE_SIZE << shift),
            PostingsReader::END);
      }
    }
  };

  static double scalarFactor(const ScalarValueResult& result, ValueType type, int32_t doc);
  class DocumentFloors;
  struct FactorParts;

  class Scorer final : public Query::Scorer {
    Query::Scorer* child;
    BoundValueProgram* expression;
    float multiplier;
    float minCompetitiveScore = -std::numeric_limits<float>::infinity();
    float* documentFloor;
    float ceiling;  // of the factor, for a child that gains by a floor, or none
    ScoreBounds shallowBounds;
    int32_t doc = -1;
    int32_t shallowUpTo = -1;
    int32_t cachedDoc = -1;
    float cachedOutput = 0.0f;
    bool needsChildScore;
    bool pruning;
    bool cacheValid = false;
    bool shallowBoundsValid = false;
    // Set when the expression's columns can bound the skip windows.
    bool columnWindows = false;
    bool columnWindowNew = false;
    int32_t columnWindowFrom = -1;
    int32_t columnWindowEnd = -1;
    ColumnWindowBackoff columnBackoff;

    // The fused program's output for the current doc. False leaves the doc to
    // evalPoint and convertResult, which own every error.
    bool fusedOutput(float childScore, float& output) {
      constexpr double MAX_FLOAT = (double)std::numeric_limits<float>::max();
      double value;
      if (!expression->fusedReady()
          || !expression->evalFused(doc, childScore, value)
          || value < -MAX_FLOAT || value > MAX_FLOAT) {
        return false;
      }
      output = (float)value * multiplier;
      return std::isfinite(output);
    }

    ScoreBounds composeBounds(int32_t upTo, bool refined) {
      ScoreBounds childBounds = refined
          ? child->refineScoreBounds(upTo) : child->getScoreBounds(upTo);
      // A column window narrows the expression only for a range it covers.
      // Other ranges fall back to the column's segment-wide bounds.
      bool windowed = columnWindowFrom >= 0 && upTo >= columnWindowFrom
          && upTo <= columnWindowEnd;
      const ValueBounds& valueBounds = windowed
          ? expression->boundsForColumnWindow(scoreEnvironment(childBounds))
          : expression->boundsForScore(scoreEnvironment(childBounds));
      return outputBounds(valueBounds, multiplier);
    }

    int32_t shallowWindow(int32_t target) {
      int32_t upTo = child->advanceShallow(target);
      if (!columnWindows) return upTo;
      if (target < columnBackoff.retry) {
        // Bounds stay segment-wide, and the window stops at the retry doc
        // so a child offering no blocks of its own still gets there.
        columnWindowFrom = -1;
        return std::min(upTo, columnBackoff.retry - 1);
      }
      if (columnWindowFrom < 0 || target > columnWindowEnd) {
        columnWindowFrom = target;
        columnWindowEnd = expression->columnWindowUpTo(target);
        columnWindowNew = true;
      }
      return std::min(upTo, columnWindowEnd);
    }

    int32_t skipUncompetitive(bool approximation, int32_t candidate) {
      while (candidate != PostingsReader::END && pruning
             && minCompetitiveScore != -std::numeric_limits<float>::infinity()) {
        if (candidate > shallowUpTo) {
          shallowUpTo = shallowWindow(candidate);
          shallowBounds = getScoreBounds(shallowUpTo);
          if (shallowBounds.hi >= minCompetitiveScore) {
            shallowBounds = refineScoreBounds(shallowUpTo);
            // Refinement may parse a coarse impact group. Re-asking shallow
            // lets the child expose the now-known block boundary, so the next
            // candidate does not retain an earlier block's maximum.
            shallowUpTo = shallowWindow(candidate);
            shallowBounds = getScoreBounds(shallowUpTo);
          }
          if (columnWindowNew) {
            columnWindowNew = false;
            columnBackoff.observe(candidate, shallowBounds.hi < minCompetitiveScore);
          }
          shallowBoundsValid = true;
        }
        assert(shallowBoundsValid);
        if (shallowBounds.hi >= minCompetitiveScore) {
          break;
        }
        if (shallowUpTo == PostingsReader::END) {
          candidate = PostingsReader::END;
          break;
        }
        int32_t target = shallowUpTo + 1;
        candidate = approximation
            ? child->approximationAdvance(target) : child->advance(target);
      }
      doc = candidate;
      cacheValid = false;
      return doc;
    }

  public:
    Scorer(Query::Scorer* child, BoundValueProgram* expression,
           float multiplier, bool needsChildScore, bool pruning, float* documentFloor, float ceiling)
      : child(child), expression(expression), multiplier(multiplier), documentFloor(documentFloor), ceiling(ceiling),
        needsChildScore(needsChildScore), pruning(pruning),
        columnWindows(pruning && expression->hasColumnWindows()) {
      expression->boundsForScore(scoreEnvironment(child->getScoreBounds(PostingsReader::END)));
    }

    [[gnu::cold]] void prepareMembership() override {
      child->prepareMembership();
    }

    int32_t next() override {
      return skipUncompetitive(false, child->next());
    }

    int32_t advance(int32_t target) override {
      assert(doc < target);
      return skipUncompetitive(false, child->advance(target));
    }

    int32_t docId() override { return doc; }


    int32_t approximationNext() override {
      return skipUncompetitive(true, child->approximationNext());
    }

    int32_t approximationAdvance(int32_t target) override {
      assert(doc < target);
      return skipUncompetitive(true, child->approximationAdvance(target));
    }

    int32_t approximationDocId() override { return doc; }

    std::span<DocsPosEnum*> approximationEnums() override {
      return child->approximationEnums();
    }

    bool matches() override {
      bool matched = child->matches();
      if (!matched) cacheValid = false;
      return matched;
    }

    bool matchesAt(int32_t target) override {
      doc = target;
      cacheValid = false;
      return child->matchesAt(target);
    }

    float matchCost() override { return child->matchCost(); }

    float score() override;

    void setMinCompetitiveScore(float minScore) override {
      if (!(minScore > minCompetitiveScore)) return;
      minCompetitiveScore = minScore;
      if (documentFloor) *documentFloor = minCompetitiveScore;
      if (ceiling > 0.0f && minCompetitiveScore > 0.0f) {
        child->setMinCompetitiveScore(childFloor(minCompetitiveScore, multiplier, ceiling));
      }
    }

    float getMaxScore(int32_t upTo) override {
      return getScoreBounds(upTo).hi;
    }

    float refineMaxScore(int32_t upTo) override {
      return refineScoreBounds(upTo).hi;
    }

    ScoreBounds getScoreBounds(int32_t upTo) override {
      return composeBounds(upTo, false);
    }

    ScoreBounds refineScoreBounds(int32_t upTo) override {
      return composeBounds(upTo, true);
    }

    int32_t advanceShallow(int32_t target) override {
      shallowUpTo = -1;
      shallowBoundsValid = false;
      columnWindowFrom = -1;
      return child->advanceShallow(target);
    }

    std::string_view pruningBlockerForDebug() const override {
      std::string_view blocker = expression->firstUnboundedNode();
      if (!blocker.empty()) return blocker;
      ScoreBounds output =
          outputBounds(expression->bounds(expression->program.rootNode),
                       multiplier);
      return std::isfinite(output.lo) && std::isfinite(output.hi)
          ? std::string_view{} : expression->program.root().text;
    }
  };

  class BulkScorer;

  class Supplier final : public Query::ScorerSupplier {
    MemPool& pool;
    Query::ScorerSupplier* childSupplier;
    ValueProgram* program;
    ValueFieldInfos fieldInfos;
    IndexReader::Segment* segment;
    float multiplier;
    bool needsChildScore;
    bool pruning;
    bool tallying;
    uint32_t factor;  // that the score is multiplied with, if a floor can use it
    Codes codes;

    struct BulkState : BulkBuildState {
      BulkPlan childPlan;
      BoundValueProgram* expression;
      uint32_t factor;
      float ceiling;
    };

    static BulkScorerContext canonicalContext(BulkScorerContext context) {
      context.requireCanonicalWindowScores = true;
      return context;
    }

    static Query::PlanContext pullChildContext(Query::PlanContext context) {
      context.scoresAfterMembership = true;
      return context;
    }

    class Plan final : public Query::ScorerPlan {
      Query::ScorerPlan* childPlan;
      ValueProgram* program;
      ValueFieldInfos fieldInfos;
      IndexReader::Segment* segment;
      float multiplier;
      bool needsChildScore;
      bool pruning;
      uint32_t factor;
      bool batches;
      Codes codes;

    protected:
      Query::Scorer* buildScorer(MemPool& targetPool) override;

    public:
      Plan(Supplier& supplier,
           const Query::PlanContext& planContext,
           const Query::ScorerShape& shape, int64_t cost,
           Query::ScorerPlan* childPlan, ValueProgram* program,
           IndexReader::Segment* segment, float multiplier,
           bool needsChildScore, bool pruning, uint32_t factor, bool batches)
        : Query::ScorerPlan(
              planContext, shape, cost),
          childPlan(childPlan), program(program), fieldInfos(supplier.fieldInfos), segment(segment),
          multiplier(multiplier), needsChildScore(needsChildScore),
          pruning(pruning), factor(factor), batches(batches), codes(supplier.codes) {}
    };

  public:
    Supplier(MemPool& pool, Query::ScorerSupplier* childSupplier,
             ValueProgram* program, ValueFieldInfos fieldInfos, IndexReader::Segment* segment,
             float multiplier,
             bool needsChildScore, bool pruning, bool tallying, Codes codes)
      : pool(pool), childSupplier(childSupplier), program(program), fieldInfos(fieldInfos), segment(segment),
        multiplier(multiplier), needsChildScore(needsChildScore),
        pruning(pruning), tallying(tallying),
        factor(pruning && needsChildScore && multiplier > 0.0f ? factorNode(*program) : UINT32_MAX), codes(codes) {}

    int64_t cost() override { return childSupplier->cost(); }

    // The scorer forwards its child's approximation enums.
    void approximationCosts(
        MemPool& planPool, const Query::PlanContext& context,
        boost::container::small_vector_base<int64_t>& out) override {
      childSupplier->approximationCosts(planPool, context, out);
    }

    Query::ScorerShape describeScorer(
        const Query::PlanContext& buildContext) const override {
      Query::ScorerShape child = childSupplier->describeScorer(pullChildContext(buildContext));
      return {
        .matchState = child.matchState,
        .directKind = Query::DirectScorerKind::OTHER,
        .reportedTwoPhase = child.reportedTwoPhase,
        .windowFillClause = Query::ClauseShape::NONE,
        .termDisjunctionClause = Query::ClauseShape::NONE,
        .termConjunctionClause = Query::ClauseShape::NONE,
        .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
        .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
        .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
      };
    }

    Query::UnresolvedSupplierCause unresolvedScorerCause(
        const Query::PlanContext& buildContext) const override {
      return childSupplier->unresolvedScorerCause(pullChildContext(buildContext));
    }

    bool fillExpansionMemo(
        const Query::PlanContext& buildContext) override {
      return childSupplier->fillExpansionMemo(pullChildContext(buildContext));
    }

    Query::ScorerPlan* resolve(
        MemPool& planPool,
        const Query::PlanContext& planContext) override {
      auto childContext = pullChildContext(planContext);
      Query::ScorerPlan* childPlan =
          childSupplier->resolve(planPool, childContext);
      assert(childPlan != nullptr);
      // Batching ahead would price matches an enclosing sparse lead never sees.
      bool batches = factor != UINT32_MAX && planContext.demand.candidates >= childSupplier->cost();
      return planPool.make<Plan>(
          *this, planContext, describeScorer(planContext),
          childPlan->cost(), childPlan, program, segment, multiplier,
          needsChildScore, pruning, factor, batches);
    }

    Query::PlanContext makePlanContext(
        const Query::Demand& demand) const override {
      return childSupplier->makePlanContext(demand);
    }

    BulkPlan planBulk(
        BulkUse use, const BulkScorerContext& bulkContext) override;

    void recordBulkPlanCommitment(
        BulkUse use, const BulkScorerContext& bulkContext, const BulkPlan& plan) override;

    luxir::BulkScorer* buildBulk(MemPool& targetPool, const BulkPlan& plan) override;
  };

  static Query::ScorerSupplier* wrapSupplier(
      MemPool& targetPool, IndexReader::Segment& segment,
      Query::SegmentSource& childSource, ValueProgram& program, ValueFieldInfos fieldInfos,
      float multiplier, bool needsChildScore, bool pruning, bool tallying, Codes codes,
      Query::SupplierExecutionMode executionMode) {
    Query::ScorerSupplier* childSupplier =
        childSource.scorerSupplier(targetPool, segment, executionMode);
    if (childSupplier == nullptr) return nullptr;
    return targetPool.make<Supplier>(
        targetPool, childSupplier, &program, fieldInfos, &segment, multiplier, needsChildScore, pruning, tallying, codes);
  }

public:
  RescoreQuery(Query* child, ValueProgram* program,
               std::optional<float> constantOutput = std::nullopt)
    : Query(QueryKind::RESCORE), child(child), program(program),
      constantOutput(constantOutput) {}

  bool recoverableAsPredicate() const noexcept override {
    return child->recoverableAsPredicate();
  }

  bool equalsSameKind(const Query& other) const override {
    unused(other);
    return false;
  }

  uint64_t hashImpl() const override { return Query::hashImpl(); }

  Query* getChild() const { return child; }
  ValueProgram& getProgram() const { return *program; }
  bool hasScoreFactor() const { return factorNode(*program) != UINT32_MAX; }
  bool hasPositionalPrices() const noexcept override {
    return childNeedsScore(NEED_SCORES) && child->hasPositionalPrices();
  }
  bool prefersExternalFiltersForTally() const noexcept override {
    return child->getKind() == QueryKind::TYPO && hasScoreFactor();
  }
  Query* takeFilters(MemPool& pool, std::span<Query*> filter, std::span<Query*> prohibited) const override;
  const std::optional<float>& getConstantOutput() const {
    return constantOutput;
  }

  void validateLogicalImpl(
      PlanningContext& context, float multiplier = 1.0f) const override {
    if (!std::isfinite(multiplier) || multiplier < 0.0f) {
      throw std::runtime_error(
          "rescore multiplier must be finite and non-negative");
    }
    child->validateLogical(context, 1.0f);
  }

  // Rescoring reorders matches; the inner query decides membership. The
  // program may read fields the view never looks up.
  MatchState mayMatch(const CatalogSummaryView& view) const override {
    return child->mayMatch(view);
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    return child->appendFilterKey(out, ctx);
  }

  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;

  Weight* createWeight(Context& context, int32_t flags,
                       float multiplier = 1.0f) override;

  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;

  class Weight final : public Query::Weight {
    Query::Weight* childWeight;
    ValueProgram* program;
    ValueFieldInfos fieldInfos;
    float multiplier;
    bool scored;
    bool needsChildScore;
    bool tallying;
    Codes codes;

    class Prepared final : public Query::Weight::PreparedWeight {
      QueryPrep::PreparedSource child;
      ValueProgram* program;
      ValueFieldInfos fieldInfos;
      float multiplier;
      bool scored;
      bool needsChildScore;
      bool pruning;
      Codes codes;

    public:
      Prepared(QueryPrep::PreparedSource&& child, ValueProgram* program, ValueFieldInfos fieldInfos,
               float multiplier, bool scored, bool needsChildScore,
               bool pruning, Codes codes)
        : child(std::move(child)), program(program), fieldInfos(fieldInfos), multiplier(multiplier),
          scored(scored), needsChildScore(needsChildScore), pruning(pruning), codes(codes) {}

      Query::Scorer* createScorerImpl(
          MemPool& targetPool, IndexReader::Segment& segment) override {
        Query::ScorerSupplier* supplier = scorerSupplier(targetPool, segment);
        if (supplier == nullptr) return nullptr;
        Query::Demand demand = Query::Demand::fromLeadCost(
            std::numeric_limits<int64_t>::max());
        return supplier->resolve(
            targetPool, supplier->makePlanContext(demand))->build(targetPool);
      }

      Query::ScorerSupplier* scorerSupplierImpl(
          MemPool& targetPool, IndexReader::Segment& segment,
          Query::SupplierExecutionMode executionMode) override {
        Query::SegmentSource& source = child.segmentSource();
        if (!scored) {
          return source.scorerSupplier(targetPool, segment, executionMode);
        }
        return wrapSupplier(targetPool, segment, source, *program, fieldInfos, multiplier,
                            needsChildScore, pruning, false, codes, executionMode);
      }

      void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
        child.releaseSegmentState(segment);
      }

      size_t retainedBytes() const noexcept override {
        return sizeof(*this) + (child.prepared ? child.prepared->retainedBytes() : 0);
      }

      bool outputIsSubsetOfDomain() const noexcept override {
        return child.prepared != nullptr
            && child.prepared->outputIsSubsetOfDomain();
      }

      PreparedDomainDependence domainDependence() const noexcept override {
        return child.domainDependence;
      }
    };

  public:
    Weight(Context& context, RescoreQuery& query, int32_t flags,
           float multiplier)
      : Query::Weight(context, query, flags), program(query.program),
        multiplier(multiplier), scored((flags & NEED_SCORES) != 0),
        needsChildScore(query.childNeedsScore(flags)), codes{context.columnCodes(), context.topReader} {
      if (scored) fieldInfos = program->resolveFields(context.pool, context.topReader);
      childWeight = context.buildForwardedChildWeight(query, *query.child, childFlags(flags, needsChildScore), 1.0f);
      bool product = needsChildScore && multiplier > 0.0f && query.hasScoreFactor();
      // Only the typed producer guarantees both tallying and canonical,
      // nonnegative scored windows on every matching segment.
      tallying = product && query.prefersExternalFiltersForTally() && childWeight->tallies();
      traits = childWeight->getFlags() & ~IS_CONSTANT_SCORING;
      if (product) {
        // The child's separate count may have relied on an exact candidate
        // scorer. This wrapper composes through the proved-density route.
        traits &= ~CAN_COMPOSE_EXACT_COUNT_TOPK;
      }
      if (!scored || query.constantOutput.has_value()) {
        traits |= IS_CONSTANT_SCORING;
      }
    }

    bool tallies() const noexcept override { return tallying; }

    std::unique_ptr<Query::Weight::PreparedWeight> prepareImpl(
        Query::Weight::PrepareContext& ctx) override {
      QueryPrep::PreparedSource source;
      source.weight = childWeight;
      if (childWeight->needsPrepare()) {
        source.setPrepared(childWeight->prepare(ctx));
      }
      return std::make_unique<Prepared>(
          std::move(source), program, fieldInfos, multiplier, scored, needsChildScore,
          allowsPruning(), codes);
    }

    Query::Scorer* createScorerImpl(
        MemPool& targetPool, IndexReader::Segment& segment) override {
      Query::ScorerSupplier* supplier = scorerSupplier(targetPool, segment);
      if (supplier == nullptr) return nullptr;
      Query::Demand demand = Query::Demand::fromLeadCost(
          std::numeric_limits<int64_t>::max());
      return supplier->resolve(
          targetPool, supplier->makePlanContext(demand))->build(targetPool);
    }

    Query::ScorerSupplier* scorerSupplierImpl(
        MemPool& targetPool, IndexReader::Segment& segment,
        Query::SupplierExecutionMode executionMode) override {
      if (!scored) {
        return childWeight->scorerSupplier(
            targetPool, segment, executionMode);
      }
      return wrapSupplier(targetPool, segment, *childWeight, *program, fieldInfos,
                          multiplier, needsChildScore, allowsPruning(), tallying,
                          codes, executionMode);
    }

    void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
      childWeight->releaseSegmentState(segment);
    }

    bool hasReleasableSegmentState() const noexcept override {
      return childWeight->hasReleasableSegmentState();
    }

    CountShortcut countShortcutImpl(
        IndexReader::Segment& segment, DocSet* domain) override {
      return childWeight->countShortcut(segment, domain);
    }


    bool childNeedsScoresForTest() const { return childWeight->needsScores(); }
  };
};

} // namespace luxir
