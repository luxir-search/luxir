// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/RescoreQuery.h"

#include "luxir/query/BooleanQuery.h"
#include "luxir/search/ColumnCodes.h"

namespace luxir {

// A factor changes no match. Below it the filters are beside the clause that
// skips by score, which gets the floors of this factor.
Query* RescoreQuery::takeFilters(MemPool& pool, std::span<Query*> filter, std::span<Query*> prohibited) const {
  if (!hasScoreFactor() || !(child->getKind() == QueryKind::TYPO || child->hasPositionalPrices())) return nullptr;
  auto required = pool.make_span<Query*>(1);
  required[0] = child;
  auto* filtered = pool.make<BooleanQuery>(required, std::span<Query*>{}, pool.copy_span(prohibited), pool.copy_span(filter));
  filtered->markPlannerGenerated();
  auto* query = pool.make<RescoreQuery>(filtered, program, constantOutput);
  query->markPlannerGenerated();
  return query;
}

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

inline LUXIR_INLINE double RescoreQuery::scalarFactor(const ScalarValueResult& result, ValueType type, int32_t doc) {
  if (!result.valid) convertResult(ValueResult::missing(ValueType::DOUBLE), 1.0f, doc);
  return type == ValueType::DOUBLE ? result.doubleValue : (double)result.intValue;
}

// The factors of a product, and the codes of the columns that they read.
struct RescoreQuery::FactorParts {
  struct Part {
    uint32_t node;
    uint32_t column = UINT32_MAX;  // the only one that it reads, if that has codes
    const ColumnCodes* codes = nullptr;
  };
  std::vector<Part> parts;

  // No parts if there are no codes, or if there is no bound.
  FactorParts(const BoundValueProgram& expression, uint32_t factor, ValueFieldInfos fields, const Codes& codes, double scored) {
    const auto& program = expression.program;
    auto split = [&](auto&& self, uint32_t index) -> void {
      const auto& node = program.nodes[index];
      if (node.kind == ValueNodeKind::FUNCTION && node.opcode == ValueOpcode::MUL) {
        for (uint8_t i = 0; i < node.childCount; i++) self(self, node.children[i]);
      } else {
        parts.push_back({index});
      }
    };
    split(split, factor);
    bool coded = false;
    for (Part& part : parts) {
      if (factorCeiling(expression.bounds(part.node)) < 0.0f) {
        parts.clear();
        return;
      }
      size_t columns = 0;
      bool others = false;
      program.walkNodes(part.node, [&](uint32_t index) {
        const auto& node = program.nodes[index];
        if (node.kind == ValueNodeKind::COLUMN) {
          columns++;
          part.column = index;
        }
        others |= node.kind == ValueNodeKind::DOCID || node.plugin != nullptr;
      });
      if (columns != 1 || others || program.nodes[part.column].source) {
        part.column = UINT32_MAX;
        continue;
      }
      const auto* info = fields[part.column].at(*expression.segment);
      if (info) part.codes = codes.search.find(codes.reader, *expression.segment, *info, scored);
      coded |= part.codes != nullptr;
    }
    if (!coded) parts.clear();
  }
};

class RescoreQuery::DocumentFloors final : public ScoreFloorProvider {
public:
  // Where codes are found, for so many matches, if somebody asks for ceilings.
  struct Coming {
    MemPool& pool;
    ValueFieldInfos fields;
    Codes codes;
    double matches;
  };

private:
  BoundValueProgram& expression;
  uint32_t factor;
  const float& outputFloor;
  float multiplier;
  std::span<ScalarValueResult> values;
  mutable std::optional<Coming> coming;
  mutable std::span<const FactorParts::Part> parts;
  mutable std::span<Coded> coded;  // by column
  bool worked = false;

  [[gnu::noinline]] void findCodes() const {
    auto& pool = coming->pool;
    FactorParts from(expression, factor, coming->fields, coming->codes, coming->matches);
    coming.reset();
    parts = pool.copy_span(std::span(from.parts));
    std::vector<uint32_t> columns;
    for (const auto& part : parts) {
      if (part.codes && !std::ranges::contains(columns, part.column)) columns.push_back(part.column);
    }
    coded = pool.make_span<Coded>(columns.size());
  }

public:
  DocumentFloors(BoundValueProgram& expression, uint32_t factor, const float& floor, float multiplier,
                 std::span<ScalarValueResult> values, const Coming& coming)
      : expression(expression), factor(factor), outputFloor(floor), multiplier(multiplier), values(values), coming(coming) {}

  float floor() const override {
    return outputFloor > 0.0f ? Query::unscaleScoreFloor(outputFloor, multiplier) : 0.0f;
  }

  bool hasCeilings() const override {
    if (coming) findCodes();
    return !coded.empty();
  }

  // Holds for any function of the column: it is asked for its bounds with the
  // values of each code.
  std::span<const Coded> ceilings() override {
    if (std::exchange(worked, true)) return coded;
    std::vector<std::array<double, 256>> products;
    std::vector<uint32_t> columns;
    double rest = 1.0;
    for (const auto& part : parts) {
      const double most = factorCeiling(expression.bounds(part.node));
      if (!part.codes) {
        rest *= most;
        continue;
      }
      size_t c = (size_t)(std::ranges::find(columns, part.column) - columns.begin());
      if (c == columns.size()) {
        columns.push_back(part.column);
        products.emplace_back().fill(0.0);  // no document has the other codes
        std::fill_n(products[c].begin(), part.codes->known().size() + 1, 1.0);
        coded[c].byDoc = part.codes->byDoc();
      }
      auto known = part.codes->known();
      for (size_t code = 0; code <= known.size(); code++) {
        std::optional<BoundValueProgram::StoredRange> values;
        if (code < known.size()) {
          if (known[code].min > known[code].max) {
            products[c][code] = 0.0;
            continue;
          }
          values = {known[code].min, known[code].max};
        }
        double ceiling = factorCeiling(expression.boundsForColumnValues(part.node, part.column, values));
        products[c][code] *= ceiling < 0.0 ? most : std::min(most, ceiling);
      }
    }
    for (size_t c = 0; c < coded.size(); c++) {
      for (size_t code = 0; code < products[c].size(); code++) {
        double product = products[c][code] * (c == 0 ? rest : 1.0);
        // Zero stays what it is: no document has the code, or its factor is zero.
        coded[c].highest[code] = product == 0.0 ? 0.0f
            : std::nextafter((float)std::min(product, (double)std::numeric_limits<float>::max()), std::numeric_limits<float>::infinity());
      }
    }
    return coded;
  }

  bool floors(std::span<const int32_t> docs, std::span<float> out) override {
    float unboostedFloor = floor();
    if (!(unboostedFloor > 0.0f)) return false;
    ValueType type = expression.program.nodes[factor].type;
    while (!docs.empty()) {
      size_t count = std::min(docs.size(), values.size());
      expression.evalScalarBatch(factor, docs.first(count), values.first(count));
      for (size_t i = 0; i < count; ++i) {
        assert(values[i].valid);
        double value = type == ValueType::DOUBLE ? values[i].doubleValue : (double)values[i].intValue;
        out[i] = value > 0.0 ? Query::unscaleScoreFloor(unboostedFloor, value)
                             : std::numeric_limits<float>::infinity();
      }
      docs = docs.subspan(count);
      out = out.subspan(count);
    }
    return true;
  }
};

Query::Scorer* RescoreQuery::Supplier::Plan::buildScorer(MemPool& pool) {
  BoundValueProgram* expression = nullptr;
  float* documentFloor = nullptr;
  // A child gets floors only if every match has a factor and a score, so a
  // field that may be missing fails this gate.
  auto ceilingFor = [&](Query::Scorer& child) {
    if (expression == nullptr) expression = bindExpression(pool, *program, *segment, fieldInfos);
    ScoreBounds input = child.getScoreBounds(PostingsReader::END);
    ScoreBounds output = outputBounds(expression->boundsForScore(scoreEnvironment(input)), multiplier);
    return std::isfinite(output.lo) && std::isfinite(output.hi) ? factorCeiling(expression->bounds(factor)) : -1.0f;
  };
  auto makeFloors = [&](Query::Scorer& child) -> ScoreFloorProvider* {
    if (ceilingFor(child) < 0.0f) return nullptr;
    documentFloor = pool.make<float>(-std::numeric_limits<float>::infinity());
    return pool.make<DocumentFloors>(*expression, factor, *documentFloor, multiplier,
        pool.make_span<ScalarValueResult>(BoundValueProgram::SCALAR_BLOCK_SIZE),
        DocumentFloors::Coming{pool, fieldInfos, codes, (double)childPlan->cost()});
  };
  auto* child = batches ? childPlan->build(pool, makeFloors) : childPlan->build(pool);
  if (child == nullptr) return nullptr;
  if (expression == nullptr) expression = bindExpression(pool, *program, *segment, fieldInfos);
  float ceiling = factor != UINT32_MAX && childPlan->shape().competitiveFloorPays ? ceilingFor(*child) : -1.0f;
  // The bulk decoder pays a whole frame per access, so it needs visits to a
  // good share of the segment: from the child, and from the consumer, which
  // may offer few candidates (a rare sibling clause). Under pruning the child
  // may skip most of what it would match, so decode by value there.
  int64_t visits = std::min(cost(), demand().candidates);
  expression->prepareFused(pool, !pruning && visits >= (int64_t)segment->maxDoc() / 8);
  return pool.make<Scorer>(child, expression, multiplier, needsChildScore, pruning, documentFloor, ceiling);
}

class RescoreQuery::BulkScorer final : public luxir::BulkScorer {
  static LUXIR_INLINE float scale(float score, double factor, float multiplier) {
    return (float)((double)score * factor) * multiplier;
  }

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
  int32_t maxDoc;
  enum class Producer : uint8_t { TERM, COMPOUND, TALLY };
  Producer producer;
  ColumnWindowBackoff zoneBackoff;
  int32_t childMax = 0;
  int32_t zoneEnd = -1;
  float zoneFactor = 0.0f;
  float zoneUpper = std::numeric_limits<float>::infinity();
  bool zones;
  bool batchRanking = false;
  ScoreWindow pending;
  int32_t pendingRead = 0;
  int32_t pendingNext = PostingsReader::END;
  float pendingCeiling = 0.0f;
  // Until the first window tells how many matches the filter leaves.
  std::optional<DocumentFloors::Coming> floors;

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
        if (SkipStats::enabled) [[unlikely]] ++SkipStats::rescoreZoneProbes;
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
    return scale(score, *constant, multiplier);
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
          float score = scale(out.scores[read], scalarFactor(factors[i], type, doc), multiplier);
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

  // The raw window has no per-call domain filter. Keep its unread suffix
  // until the collector calls back with the floor after this batch.
  [[gnu::noinline]] int32_t finishBatch(ScoreWindow& out, DocSet* filter,
                                      int32_t min, int32_t max, float floor) {
    int32_t start = pendingRead;
    DocSetProbe accepted(filter);
    out.docs = pending.docs.subspan((size_t)start);
    out.scores = pending.scores.subspan((size_t)start);
    out.min = min;
    out.canonicalScores = true;
    int32_t count = 0;
    while (pendingRead < pending.size && count < (int32_t)factors.size()) {
      int32_t doc = pending.docs[pendingRead];
      if (doc >= max) break;
      float score = pending.scores[pendingRead++];
      if (upperScore(score, pendingCeiling) < floor || !accepted.get(doc)) continue;
      out.docs[count] = doc;
      out.scores[count++] = score;
    }
    out.size = count;
    if (count != 0) rescoreWindow(out, floor);
    if (pendingRead < pending.size) {
      int32_t next = pending.docs[pendingRead];
      out.max = std::min(next, max);
      return next < max ? next : PostingsReader::END;
    }
    out.max = std::min(pending.max, max);
    return pendingNext >= max ? PostingsReader::END : pendingNext;
  }

  float childFloor(float floor) {
    if (floor != previousFloor) {
      previousFloor = floor;
      translatedFloor = ceiling > 0.0f && floor > 0.0f
          ? RescoreQuery::childFloor(floor, multiplier, constant.value_or(ceiling)) : std::numeric_limits<float>::lowest();
    }
    return translatedFloor;
  }

public:
  BulkScorer(luxir::BulkScorer* child, BoundValueProgram* expression,
             float multiplier, float ceiling, uint32_t factor, std::optional<double> constant,
             std::span<ScalarValueResult> factors, Query::Scorer* boundsScorer,
             float segmentMaxScore, int32_t maxDoc, bool termProducer, bool tallying, bool zones)
    : child(child), expression(expression), multiplier(multiplier),
      ceiling(ceiling), factor(factor), constant(constant), factors(factors),
      boundsScorer(boundsScorer), segmentMaxScore(segmentMaxScore), maxDoc(maxDoc),
      producer(tallying ? Producer::TALLY : termProducer ? Producer::TERM : Producer::COMPOUND),
      zones(zones) {}

  void setTopKDepth(int32_t topK, bool allowPruning) override {
    batchRanking = allowPruning && topK > 0 && producer != Producer::TALLY;
    child->setTopKDepth(topK, allowPruning);
  }

  [[gnu::cold]] void prepareMembership() override { child->prepareMembership(); }
  bool supportsMatchWindows() const override { return child->supportsMatchWindows(); }
  bool attachWindowFilter(WindowFilter* filter) override {
    return child->attachWindowFilter(filter);
  }
  bool attachTally(MatchTally* tally) override {
    return producer == Producer::TALLY && child->attachTally(tally);
  }

  void tryDocumentFloors(MemPool& pool, ValueFieldInfos fields, const Codes& codes, double matches) {
    floors.emplace(pool, fields, codes, matches);
  }

  [[gnu::cold]] void attachFloors(DocSet* filter) {
    if (filter != nullptr) floors->matches *= (double)filter->card() / std::max(1, maxDoc);
    child->attachScoreFloors(floors->pool.make<DocumentFloors>(*expression, factor, previousFloor, multiplier, factors, *floors));
    floors.reset();
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min,
                          int32_t max, float floor) override {
    if (min >= max) {
      out.min = out.max = min;
      out.size = 0;
      out.canonicalScores = false;
      return PostingsReader::END;
    }
    if (pendingRead < pending.size) {
      const int32_t* docs = pending.docs.data();
      if (docs[pendingRead] < min) {
        pendingRead = (int32_t)(screaming::gallopLowerBound(
            docs + pendingRead + 1, docs + pending.size, min) - docs);
      }
      if (pendingRead < pending.size) return finishBatch(out, filter, min, max, floor);
    }
    if (floors) attachFloors(filter);
    ScoredRange range{min, max, ceiling};
    // Keep the producer on bounded ranges while the collector fills its
    // heap or holds the floor back to count matches.
    if (zones && (floor > 0.0f || batchRanking)) {
      // A supplied floor can be inclusive, even when it comes from another segment.
      if (upperScore(segmentMaxScore, ceiling) < floor) {
        range.min = max;
      } else {
        boundScoredRange(range, floor);
      }
    }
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
    // A term profits from its native filter at any density. Compound windows
    // amortize an unfiltered read only when at least half the segment is live
    // in the filter. The suffix then supports a different filter on resumption.
    bool batches = batchRanking && !factors.empty()
        && (filter == nullptr
            || (producer == Producer::COMPOUND && filter->type == DocSet::BITSET
                && (int64_t)filter->card() * 2 >= maxDoc));
    auto& raw = batches ? pending : out;
    int32_t next = child->scoreNextWindow(
        raw, batches ? nullptr : filter, range.min, range.max, childFloor(floor));
    if (SkipStats::enabled) SkipStats::rescoreRawDocs += raw.size;
    if (range.max < max) next = std::min(next, range.max);
    if (batches) {
      // A caller can extend the bound while draining this window. An END
      // from the child only exhausts the range it was originally asked for.
      pendingNext = std::min(next, range.max);
      pendingCeiling = range.ceiling;
      pendingRead = 0;
      return finishBatch(out, filter, min, max, floor);
    }
    out.canonicalScores = true;
    if (out.size != 0) rescoreWindow(out, floor);
    return next;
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
    if (!tallying) {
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
    }
    auto childPlan = childSupplier->planBulk(use, canonicalContext(bulkContext));
    if (childPlan.available != BulkAnswer::YES || childPlan.hasConstantCount()
        || childPlan.windowScores != WindowScores::EXACT_NONNEGATIVE) return {};
    BoundValueProgram* expression = nullptr;
    float ceiling = -1.0f;
    if (!tallying) {
      try {
        expression = program->bind(pool, *segment, fieldInfos);
      } catch (const ValueEvaluationError&) {
        // The pull build owns validation errors for a matchable segment.
        return {};
      }
      ceiling = factorCeiling(expression->bounds(factor));
      if (ceiling < 0.0f) return {};
    }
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
  auto* validatorPlan = childSupplier->resolve(targetPool, childSupplier->makePlanContext(demand));
  auto* validator = validatorPlan->build(targetPool);
  if (validator == nullptr) return nullptr;
  auto* expression = state.expression != nullptr && &targetPool == &pool ? state.expression
      : bindExpression(targetPool, *program, *segment, fieldInfos);
  ScoreBounds childBounds = validator->getScoreBounds(PostingsReader::END);
  ScoreBounds output = outputBounds(expression->boundsForScore(scoreEnvironment(childBounds)), multiplier);
  float ceiling = tallying ? factorCeiling(expression->bounds(state.factor)) : state.ceiling;
  // A tally still needs working scored windows when the factor is unsafe
  // to bound. Score every match and let point evaluation report errors.
  bool finite = ceiling >= 0.0f && std::isfinite(output.lo) && std::isfinite(output.hi);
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
  // The producer owns the filtered range for a tally, including matches
  // whose scores cannot enter the heap.
  bool zones = !tallying && finite && ceiling > 0.0f && expression->hasColumnWindows()
      && childSupplier->cost() >= ((int64_t)segment->maxDoc() + zoneDensityInverse - 1)
            / zoneDensityInverse;
  bool termProducer = validatorPlan->shape().directKind == Query::DirectScorerKind::TERM;
  auto* bulk = targetPool.make<BulkScorer>(child, expression, multiplier,
      finite ? ceiling : 0.0f, state.factor, constant, factors,
      validator, childBounds.hi, segment->maxDoc(), termProducer, tallying, zones);
  if (tallying && ceiling > 0.0f && !factors.empty()) {
    bulk->tryDocumentFloors(targetPool, fieldInfos, codes, (double)childSupplier->cost());
  }
  return bulk;
}

} // namespace luxir
