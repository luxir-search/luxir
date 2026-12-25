// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/RescoreQuery.h"

namespace luxir {

uint32_t RescoreQuery::factorNode(const ValueProgram& program) {
  const ValueNode& root = program.root();
  if (root.kind == ValueNodeKind::FUNCTION && root.opcode == ValueOpcode::MUL) {
    for (size_t i = 0; i < 2; i++) {
      uint32_t factor = root.children[1 - i];
      if (program.nodes[root.children[i]].kind == ValueNodeKind::SCORE
          && !(program.nodes[factor].flags & ValueNode::READS_SCORE)) {
        return factor;
      }
    }
  }
  return UINT32_MAX;
}

float RescoreQuery::factorCeiling(const ValueBounds& bounds) {
  if (bounds.certainty != BoundsCertainty::BOUNDED || bounds.mayBeMissing
      || bounds.alwaysMissing) return -1.0f;
  double low = bounds.type == ValueType::DOUBLE ? bounds.doubleMin : (double)bounds.intMin;
  double high = bounds.type == ValueType::DOUBLE ? bounds.doubleMax : (double)bounds.intMax;
  if (!(low >= 0.0) || !(high <= (double)std::numeric_limits<float>::max())) return -1.0f;
  float ceiling = (float)high;
  if ((double)ceiling < high) {
    ceiling = std::nextafter(ceiling, std::numeric_limits<float>::infinity());
  }
  return ceiling;
}

class RescoreQuery::BulkScorer final : public luxir::BulkScorer {
  luxir::BulkScorer* child;
  BoundValueProgram* expression;
  float multiplier;
  float ceiling;
  uint32_t factor;
  std::optional<double> constant;
  std::span<ScalarValueResult> factors;
  float previousFloor = std::numeric_limits<float>::lowest();
  float translatedFloor = std::numeric_limits<float>::lowest();
  Query::Scorer* boundsScorer;
  float segmentMaxScore;
  ColumnWindowBackoff zoneBackoff;
  int32_t childMax = 0;
  int32_t zoneEnd = -1;
  float zoneFactor = 0.0f;
  float zoneUpper = std::numeric_limits<float>::infinity();
  bool zones;
  bool firstWindow = true;
  bool primeFloor = false;

  struct ScoredRange {
    int32_t min;
    int32_t max;
    float ceiling;
  };

  float upperScore(float score, float factorCeiling) const {
    return score * factorCeiling * multiplier;
  }

  [[gnu::noinline]] void boundScoredRange(ScoredRange& range, float floor) {
    if (range.min < zoneBackoff.retry) {
      // End at the retry point so its first zone does not shorten a bound
      // previously offered to the producer.
      range.max = std::min(range.max, zoneBackoff.retry);
      return;
    }
    while (range.min < range.max) {
      bool newRange = range.min > zoneEnd;
      if (newRange) {
        zoneEnd = expression->columnWindowUpTo(range.min);
        float local = factorCeiling(expression->boundsForColumnWindow(
            factor, ValueBounds::unbounded(ValueType::DOUBLE)));
        zoneFactor = local < 0.0f ? ceiling : std::min(ceiling, local);
        zoneUpper = upperScore(segmentMaxScore, zoneFactor);
        if (zoneUpper >= floor && floor > 0.0f) {
          // The independent cursor only moves forward. Neither this bound
          // nor the zone ceiling is installed as a floor on the producer.
          int32_t upTo = std::min(zoneEnd, range.max - 1);
          boundsScorer->advanceShallow(range.min);
          float localUpper = upperScore(boundsScorer->getScoreBounds(upTo).hi, zoneFactor);
          if (localUpper >= floor) {
            localUpper = upperScore(boundsScorer->refineScoreBounds(upTo).hi, zoneFactor);
          }
          zoneEnd = upTo;
          zoneUpper = std::min(zoneUpper, localUpper);
        }
      }
      if (zoneUpper < floor) {
        zoneBackoff.observe(range.min, true);
        range.min = zoneEnd >= range.max - 1 ? range.max : zoneEnd + 1;
        continue;
      }
      if (newRange && floor > 0.0f) zoneBackoff.observe(range.min, false);
      range.ceiling = zoneFactor;
      if (zoneEnd < range.max - 1) range.max = zoneEnd + 1;
      return;
    }
  }

  float scaleConstant(float score) const {
    return (float)((double)score * *constant) * multiplier;
  }

  [[gnu::noinline]] void rescoreWindow(ScoreWindow& out, float floor) {
    if (SkipStats::enabled) SkipStats::rescoreWindowDocs += out.size;
    int32_t write = 0;
    if (constant) {
      // A double multiply, one narrowing, and then the enclosing boost.
      for (int32_t i = 0; i < out.size; i++) {
        float score = scaleConstant(out.scores[i]);
        if (!(score >= floor)) continue;
        out.docs[write] = out.docs[i];
        out.scores[write++] = score;
      }
    } else if (!factors.empty()) {
      ValueType type = expression->program.nodes[factor].type;
      size_t size = (size_t)out.size;
      for (size_t begin = 0; begin < size; begin += factors.size()) {
        size_t count = std::min(factors.size(), size - begin);
        expression->evalScalarBatch(factor, out.docs.subspan(begin, count), factors.first(count));
        for (size_t i = 0; i < count; i++) {
          size_t read = begin + i;
          int32_t doc = out.docs[read];
          if (!factors[i].valid) {
            convertResult(ValueResult::missing(ValueType::DOUBLE), multiplier, doc);
          }
          double value = type == ValueType::DOUBLE
              ? factors[i].doubleValue : (double)factors[i].intValue;
          float score = (float)((double)out.scores[read] * value) * multiplier;
          if (!(score >= floor)) continue;
          out.docs[write] = doc;
          out.scores[write++] = score;
        }
      }
    } else {
      for (int32_t i = 0; i < out.size; i++) {
        int32_t doc = out.docs[i];
        float score = convertResult(
            expression->evalPoint(doc, out.scores[i]), multiplier, doc);
        if (!(score >= floor)) continue;
        out.docs[write] = doc;
        out.scores[write++] = score;
      }
    }
    out.size = write;
  }

  float childFloor(float floor) {
    if (floor != previousFloor) {
      previousFloor = floor;
      translatedFloor = std::numeric_limits<float>::lowest();
      if (ceiling > 0.0f && floor > 0.0f) {
        float unboosted = Query::unscaleScoreFloor(floor, multiplier);
        translatedFloor = Query::unscaleScoreFloor(unboosted, constant.value_or(ceiling));
      }
    }
    return translatedFloor;
  }

public:
  BulkScorer(luxir::BulkScorer* child, BoundValueProgram* expression,
             float multiplier, float ceiling, uint32_t factor, std::optional<double> constant,
             std::span<ScalarValueResult> factors, Query::Scorer* boundsScorer,
             float segmentMaxScore, bool zones)
    : child(child), expression(expression), multiplier(multiplier),
      ceiling(ceiling), factor(factor), constant(constant), factors(factors),
      boundsScorer(boundsScorer), segmentMaxScore(segmentMaxScore), zones(zones) {}

  void setTopKDepth(int32_t topK, bool allowPruning) override {
    primeFloor = allowPruning && topK <= (int32_t)NumColumnFormat::LEAF_ZONE_SIZE;
    child->setTopKDepth(topK, allowPruning);
  }

  [[gnu::cold]] void prepareMembership() override { child->prepareMembership(); }
  bool supportsMatchWindows() const override { return child->supportsMatchWindows(); }
  bool attachWindowFilter(WindowFilter* filter) override {
    return child->attachWindowFilter(filter);
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min,
                          int32_t max, float floor) override {
    ScoredRange range{min, max, ceiling};
    if (zones && min < max && (floor > 0.0f || (firstWindow && primeFloor))) {
      boundScoredRange(range, floor);
    }
    firstWindow = false;
    if (range.min >= max) {
      out.canonicalScores = false;
      out.min = out.max = max;
      out.size = 0;
      return PostingsReader::END;
    }
    // A producer can retain state for any upper limit it has already seen.
    // If its range crosses the current zone, screen with the segment ceiling.
    assert(childMax <= max);
    if (range.max < childMax) {
      range.max = childMax;
      range.ceiling = ceiling;
    }
    childMax = range.max;
    // Only the segment ceiling can set the child's latched floor.
    int32_t next = child->scoreNextWindow(out, filter, range.min, range.max, childFloor(floor));
    out.canonicalScores = true;
    if (out.size != 0) rescoreWindow(out, floor);
    return range.max < max ? std::min(next, range.max) : next;
  }

  int32_t matchNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max) override {
    assert(childMax <= max);
    childMax = max;
    return child->matchNextWindow(out, filter, min, max);
  }

  int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                          DocSet* filter, int32_t min, int32_t max) override {
    assert(childMax <= max);
    childMax = max;
    return child->countNextWindow(count, domainOut, filter, min, max);
  }
};

Query::ScorerSupplier::BulkPlan RescoreQuery::Supplier::planBulk(
    BulkUse use, const BulkScorerContext& bulkContext) {
  if (use == BulkUse::SCORED_WINDOWS && !bulkContext.requireConstantCount
      && needsChildScore && multiplier > 0.0f) {
    uint32_t factor = factorNode(*program);
    if (factor == UINT32_MAX) return {};
    const ValueNode& value = program->nodes[factor];
    bool fixed = value.kind == ValueNodeKind::CONSTANT || value.kind == ValueNodeKind::VARIABLE;
    int32_t maxDoc = segment->maxDoc();
    // Column work needs enough nearby matches to pay for range probes,
    // window setup and scoring another stream of postings.
    constexpr int64_t docsPerMatch = NumColumnFormat::LEAF_ZONE_SIZE;
    int64_t minMatches = Postings::DOCS_BLOCK_SIZE;
    if (!fixed) minMatches = std::max(minMatches, ((int64_t)maxDoc + docsPerMatch - 1) / docsPerMatch);
    if (childSupplier->cost() < minMatches) return {};
    auto work = childSupplier->membershipWork(maxDoc);
    if (!work.knownMatches || work.matches < minMatches) return {};
    if (fixed) {
      double number = value.type == ValueType::DOUBLE ? value.doubleValue : (double)value.intValue;
      if (!(number >= 0.0)) return {};
    }
    auto childPlan = childSupplier->planBulk(use, canonicalContext(bulkContext));
    if (childPlan.available != BulkAnswer::YES || childPlan.hasConstantCount()
        || childPlan.windowScores != WindowScores::EXACT_NONNEGATIVE) return {};
    BoundValueProgram* expression;
    try {
      expression = program->bind(pool, *segment, fieldInfos);
    } catch (const ValueEvaluationError&) {
      // The pull build owns validation errors for a matchable segment.
      return {};
    }
    float ceiling = factorCeiling(expression->bounds(factor));
    if (ceiling < 0.0f) return {};
    BulkPlan plan;
    plan.available = BulkAnswer::YES;
    plan.supportsMatchWindows = childPlan.supportsMatchWindows;
    plan.consumesFilters = childPlan.consumesFilters;
    plan.windowFilterConsumption = childPlan.windowFilterConsumption;
    plan.buildState = pool.make<BulkState>(BulkState{{this}, childPlan, expression, factor, ceiling});
    return plan;
  }
  if (!bulkContext.requireConstantCount) {
    if (use == BulkUse::COUNT_WINDOWS || use == BulkUse::MATCH_WINDOWS) {
      // A ranked request with a domain consumer (e.g. a facet) builds that
      // domain through membership, then ranks with an independent scorer.
      // Keep the fused pull path if there is no native scored pass.
      if (planBulk(BulkUse::SCORED_WINDOWS, bulkContext).available == BulkAnswer::YES) {
        return childSupplier->planBulk(use, bulkContext);
      }
      return {};
    }
    BulkPlan plan;
    if (use == BulkUse::EXACT_CANDIDATE_SCORING) {
      // This probe selects independent count and ranking. The scored plan
      // can answer it even when the child offers a repair scorer of its own.
      auto rankingContext = bulkContext;
      rankingContext.requireExactRankingScores = false;
      if (bulkContext.requireExactRankingScores
          && planBulk(BulkUse::SCORED_WINDOWS, rankingContext).available == BulkAnswer::YES) {
        plan.rankingScoresExact = BulkAnswer::YES;
      } else {
        plan.rankingScoresExact =
            childSupplier->planBulk(use, bulkContext).rankingScoresExact;
      }
    }
    return plan;
  }
  return childSupplier->planBulk(use, bulkContext);
}

void RescoreQuery::Supplier::recordBulkPlanCommitment(
    BulkUse use, const BulkScorerContext& bulkContext, const BulkPlan& plan) {
  if (use == BulkUse::COUNT_WINDOWS || use == BulkUse::MATCH_WINDOWS) {
    childSupplier->recordBulkPlanCommitment(use, bulkContext, plan);
    return;
  }
  if (use != BulkUse::SCORED_WINDOWS || plan.buildState == nullptr
      || plan.buildState->owner != this) return;
  const auto& state = *static_cast<const BulkState*>(plan.buildState);
  childSupplier->recordBulkPlanCommitment(use, canonicalContext(bulkContext), state.childPlan);
}

luxir::BulkScorer* RescoreQuery::Supplier::buildBulk(MemPool& targetPool, const BulkPlan& plan) {
  if (plan.buildState == nullptr || plan.buildState->owner != this) {
    return childSupplier->buildBulk(targetPool, plan);
  }
  const auto& state = *static_cast<const BulkState*>(plan.buildState);
  auto demand = Query::Demand::fromLeadCost(std::numeric_limits<int64_t>::max());
  auto* validator = childSupplier->resolve(
      targetPool, childSupplier->makePlanContext(demand))->build(targetPool);
  if (validator == nullptr) return nullptr;
  auto* expression = &targetPool == &pool ? state.expression
      : bindExpression(targetPool, *program, *segment, fieldInfos);
  ScoreBounds childBounds = validator->getScoreBounds(PostingsReader::END);
  ScoreBounds output = outputBounds(expression->boundsForScore(scoreEnvironment(childBounds)), multiplier);
  bool finite = std::isfinite(output.lo) && std::isfinite(output.hi);
  std::optional<double> constant;
  const ValueNode& factor = program->nodes[state.factor];
  if (finite && (factor.kind == ValueNodeKind::CONSTANT || factor.kind == ValueNodeKind::VARIABLE)) {
    constant = factor.type == ValueType::DOUBLE ? factor.doubleValue : (double)factor.intValue;
  }
  auto* child = childSupplier->buildBulk(targetPool, state.childPlan);
  if (child == nullptr) return nullptr;
  std::span<ScalarValueResult> factors;
  if (finite && !constant) {
    factors = targetPool.make_span<ScalarValueResult>(BoundValueProgram::SCALAR_BLOCK_SIZE);
  }
  // Sparse posting streams may inspect several column leaves per match.
  // Leave those skips to the child's postings and impacts.
  constexpr int64_t zoneDensityInverse = NumColumnFormat::BULK_SIZE;
  bool zones = finite && state.ceiling > 0.0f && expression->hasColumnWindows()
      && childSupplier->cost() >= ((int64_t)segment->maxDoc() + zoneDensityInverse - 1)
            / zoneDensityInverse;
  return targetPool.make<BulkScorer>(child, expression, multiplier,
                                     finite ? state.ceiling : 0.0f, state.factor, constant, factors,
                                     validator, childBounds.hi, zones);
}

} // namespace luxir
