// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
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

  class Scorer final : public Query::Scorer {
    Query::Scorer* child;
    BoundValueProgram* expression;
    float multiplier;
    float minCompetitiveScore = -std::numeric_limits<float>::infinity();
    ScoreBounds shallowBounds;
    int32_t doc = -1;
    int32_t shallowUpTo = -1;
    int32_t cachedDoc = -1;
    uint32_t cachedChildScoreBits = 0;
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
    // Column windows that failed to skip in a row, and the doc before which
    // no new one is attempted (see columnWindowOutcome).
    int32_t columnWindowMisses = 0;
    int32_t columnRetryDoc = 0;

    float convertResult(const ValueResult& result) const {
      if (!result.valid) {
        throw RequestError(fmt::format(
            "rescore expression is missing for matched segment doc {}; use def() "
            "in the expression or exists() in the child query",
            doc));
      }
      constexpr double MAX_FLOAT = (double)std::numeric_limits<float>::max();
      float output;
      if (result.type == ValueType::DOUBLE) {
        double value = result.doubleValue;
        if (!std::isfinite(value) || value < -MAX_FLOAT || value > MAX_FLOAT) {
          throw RequestError(fmt::format(
              "rescore expression result is outside the finite float score range "
              "at segment doc {}",
              doc));
        }
        output = (float)value;
      } else {
        output = (float)result.intValue;
      }
      output *= multiplier;
      if (!std::isfinite(output)) {
        throw RequestError(fmt::format(
            "rescore output is outside the finite float score range at segment doc {}",
            doc));
      }
      return output;
    }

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
      if (target < columnRetryDoc) {
        // Bounds stay segment-wide, and the window stops at the retry doc
        // so a child offering no blocks of its own still gets there.
        columnWindowFrom = -1;
        return std::min(upTo, columnRetryDoc - 1);
      }
      if (columnWindowFrom < 0 || target > columnWindowEnd) {
        columnWindowFrom = target;
        columnWindowEnd = expression->columnWindowUpTo(target);
        columnWindowNew = true;
      }
      return std::min(upTo, columnWindowEnd);
    }

    // Columns whose leaves all reach the threshold (a decay around a common
    // value, say) never skip. Back off so they cost what the child's own
    // windows cost, retrying at growing doc distances.
    void columnWindowOutcome(int32_t candidate, bool skipped) {
      if (!columnWindowNew) return;
      columnWindowNew = false;
      if (skipped) {
        columnWindowMisses = 0;
        return;
      }
      constexpr int32_t PATIENCE = 32;
      constexpr int32_t MAX_BACKOFF_SHIFT = 8;
      if (++columnWindowMisses < PATIENCE) return;
      int32_t shift = std::min(columnWindowMisses - PATIENCE, MAX_BACKOFF_SHIFT);
      columnRetryDoc = (int32_t)std::min<int64_t>(
          (int64_t)candidate + ((int64_t)NumColumnFormat::LEAF_ZONE_SIZE << shift),
          PostingsReader::END);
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
          columnWindowOutcome(candidate, shallowBounds.hi < minCompetitiveScore);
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
           float multiplier, bool needsChildScore, bool pruning)
      : child(child), expression(expression), multiplier(multiplier),
        needsChildScore(needsChildScore), pruning(pruning),
        columnWindows(pruning && expression->hasColumnWindows()) {
      // Re-run env-sensitive validation against the child's actual global
      // interval as part of scorer binding, before any matching begins.
      composeBounds(PostingsReader::END, false);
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

    float score() override {
      if (cacheValid && cachedDoc == doc) {
        return cachedOutput;
      }
      float childScore = needsChildScore ? child->score() : 0.0f;
      uint32_t scoreBits = std::bit_cast<uint32_t>(childScore);
      if (!cacheValid || cachedDoc != doc
          || cachedChildScoreBits != scoreBits) {
        if (!fusedOutput(childScore, cachedOutput)) {
          cachedOutput = convertResult(expression->evalPoint(doc, childScore));
        }
        cachedDoc = doc;
        cachedChildScoreBits = scoreBits;
        cacheValid = true;
      }
      return cachedOutput;
    }

    void setMinCompetitiveScore(float minScore) override {
      minCompetitiveScore = std::max(minCompetitiveScore, minScore);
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

  class Supplier final : public Query::ScorerSupplier {
    Query::ScorerSupplier* childSupplier;
    ValueProgram* program;
    ValueFieldInfos fieldInfos;
    IndexReader::Segment* segment;
    float multiplier;
    bool needsChildScore;
    bool pruning;

    class Plan final : public Query::ScorerPlan {
      Query::ScorerPlan* childPlan;
      ValueProgram* program;
      ValueFieldInfos fieldInfos;
      IndexReader::Segment* segment;
      float multiplier;
      bool needsChildScore;
      bool pruning;

    protected:
      Query::Scorer* buildScorer(MemPool& targetPool) override {
        Query::Scorer* childScorer = childPlan->build(targetPool);
        if (childScorer == nullptr) return nullptr;
        BoundValueProgram* expression =
            program->bind(targetPool, *segment, fieldInfos);
        const ValueBounds& root =
            expression->bounds(program->rootNode);
        if (root.alwaysMissing) {
          throw RequestError(
              "rescore expression is always missing for a matchable "
              "segment; use def() in the expression or exists() in the "
              "child query");
        }
        // The bulk decoder pays a whole frame per access, so it needs visits
        // to a good share of the segment: from the child, and from the
        // consumer, which may offer few candidates (a rare sibling clause).
        // Under pruning the child may skip most of what it would match, so
        // decode by value there.
        int64_t visits = std::min(cost(), demand().candidates);
        expression->prepareFused(targetPool, !pruning && visits >= (int64_t)segment->maxDoc() / 8);
        return targetPool.make<Scorer>(
            childScorer, expression, multiplier, needsChildScore, pruning);
      }

    public:
      Plan(Supplier& supplier,
           const Query::PlanContext& planContext,
           const Query::ScorerShape& shape, int64_t cost,
           Query::ScorerPlan* childPlan, ValueProgram* program,
           IndexReader::Segment* segment, float multiplier,
           bool needsChildScore, bool pruning)
        : Query::ScorerPlan(
              planContext, shape, cost),
          childPlan(childPlan), program(program), fieldInfos(supplier.fieldInfos), segment(segment),
          multiplier(multiplier), needsChildScore(needsChildScore),
          pruning(pruning) {}
    };

  public:
    Supplier(Query::ScorerSupplier* childSupplier,
             ValueProgram* program, ValueFieldInfos fieldInfos, IndexReader::Segment* segment,
             float multiplier,
             bool needsChildScore, bool pruning)
      : childSupplier(childSupplier), program(program), fieldInfos(fieldInfos), segment(segment),
        multiplier(multiplier), needsChildScore(needsChildScore),
        pruning(pruning) {}

    int64_t cost() override { return childSupplier->cost(); }

    // The scorer forwards its child's approximation enums.
    void approximationCosts(
        MemPool& planPool, const Query::PlanContext& context,
        boost::container::small_vector_base<int64_t>& out) override {
      childSupplier->approximationCosts(planPool, context, out);
    }

    Query::ScorerShape describeScorer(
        const Query::PlanContext& buildContext) const override {
      Query::ScorerShape child = childSupplier->describeScorer(buildContext);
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
      return childSupplier->unresolvedScorerCause(buildContext);
    }

    bool fillExpansionMemo(
        const Query::PlanContext& buildContext) override {
      return childSupplier->fillExpansionMemo(buildContext);
    }

    Query::ScorerPlan* resolve(
        MemPool& planPool,
        const Query::PlanContext& planContext) override {
      Query::ScorerPlan* childPlan =
          childSupplier->resolve(planPool, planContext);
      assert(childPlan != nullptr);
      return planPool.make<Plan>(
          *this, planContext, describeScorer(planContext),
          childPlan->cost(), childPlan, program, segment, multiplier,
          needsChildScore, pruning);
    }

    Query::PlanContext makePlanContext(
        const Query::Demand& demand) const override {
      return childSupplier->makePlanContext(demand);
    }

    BulkPlan planBulk(
        BulkUse use, const BulkScorerContext& bulkContext) override {
      if (!bulkContext.requireConstantCount) {
        BulkPlan plan{
          BulkAnswer::NO, BulkAnswer::NO, BulkAnswer::NO,
          BulkAnswer::NO,
        };
        // Candidates are rescored through the child, so only a child that
        // needs no rescoring lets the program compose with an exact count.
        if (use == BulkUse::EXACT_CANDIDATE_SCORING) {
          plan.rankingScoresExact =
              childSupplier->planBulk(use, bulkContext).rankingScoresExact;
        }
        return plan;
      }
      return childSupplier->planBulk(use, bulkContext);
    }
  };

  static Query::ScorerSupplier* wrapSupplier(
      MemPool& targetPool, IndexReader::Segment& segment,
      Query::SegmentSource& childSource, ValueProgram& program, ValueFieldInfos fieldInfos,
      float multiplier, bool needsChildScore, bool pruning,
      Query::SupplierExecutionMode executionMode) {
    Query::ScorerSupplier* childSupplier =
        childSource.scorerSupplier(targetPool, segment, executionMode);
    if (childSupplier == nullptr) return nullptr;
    return targetPool.make<Supplier>(
        childSupplier, &program, fieldInfos, &segment, multiplier, needsChildScore, pruning);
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

    class Prepared final : public Query::Weight::PreparedWeight {
      QueryPrep::PreparedSource child;
      ValueProgram* program;
      ValueFieldInfos fieldInfos;
      float multiplier;
      bool scored;
      bool needsChildScore;
      bool pruning;

    public:
      Prepared(QueryPrep::PreparedSource&& child, ValueProgram* program, ValueFieldInfos fieldInfos,
               float multiplier, bool scored, bool needsChildScore,
               bool pruning)
        : child(std::move(child)), program(program), fieldInfos(fieldInfos), multiplier(multiplier),
          scored(scored), needsChildScore(needsChildScore), pruning(pruning) {}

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
                            needsChildScore, pruning, executionMode);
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
        needsChildScore(query.childNeedsScore(flags)) {
      if (scored) fieldInfos = program->resolveFields(context.pool, context.topReader);
      childWeight = context.buildForwardedChildWeight(query, *query.child, childFlags(flags, needsChildScore), 1.0f);
      traits = childWeight->getFlags() & ~IS_CONSTANT_SCORING;
      if (!scored || query.constantOutput.has_value()) {
        traits |= IS_CONSTANT_SCORING;
      }
    }

    std::unique_ptr<Query::Weight::PreparedWeight> prepareImpl(
        Query::Weight::PrepareContext& ctx) override {
      QueryPrep::PreparedSource source;
      source.weight = childWeight;
      if (childWeight->needsPrepare()) {
        source.setPrepared(childWeight->prepare(ctx));
      }
      return std::make_unique<Prepared>(
          std::move(source), program, fieldInfos, multiplier, scored, needsChildScore,
          allowsPruning());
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
                          multiplier, needsChildScore, allowsPruning(),
                          executionMode);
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
