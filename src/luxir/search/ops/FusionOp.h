// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

#include "luxir/api/RequestFlags.h"
#include "SearchOp.h"
#include "TopDocsReq.h"
#include "luxir/query/Query.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/search/DocSet.h"
#include "luxir/search/EmitDocs.h"
#include "luxir/search/MergeableCollector.h"
#include "luxir/search/Reranker.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/thread.h"

namespace luxir {


// Hybrid-search fusion: runs N named source queries (each a full TopDocs)
// across all segments and merges their per-source ranked lists into one
// fused list.  Two methods, both weighted per source:
//  - Reciprocal Rank Fusion: fused_score(d) = sum over sources s of
//    weight_s / (k + rank_s(d)), where rank_s(d) is d's 1-based rank in
//    source s's ranked output (sources without d contribute nothing).  k
//    defaults to 60.
//  - Linear: normalized_s rescales source s's scores over its merged ranked
//    list with that source's Normalizer (see normalize), and `combination`
//    merges each document's weighted per-source values (see combine); the
//    default sums them: fused_score(d) = sum over sources s of
//    weight_s * normalized_s(d).  `missing` sets what a source that did not
//    return d contributes.  Sources rank by relevance score; the parser
//    rejects field-sorted sources.
// Weights default to 1.  The parser resolves Fusion.weights by name and
// drops zero-weight sources, so every source here has a weight > 0.
//
// Fusion keeps every source's evidence per fused document (raw score,
// normalized score, rank; see Calc::SourceCell), which explain_sources
// returns per hit.
//
// Each source is a child TopDocsReq with its rankingSink wired to deliver
// the merged top-K back here.  This means TopDocsReq's per-segment
// scoring/collection machinery is reused as-is (filters, sort modes,
// match-everything optimization) - FusionOp only orchestrates the shared
// filter and the cross-source fusion step.
//
// The Fusion-level filter is computed once per segment and passed to every
// source as its domain.  Per-source filters (if any) are intersected by
// the source's TopDocsReq with the incoming domain.
//
// Sub-ops run over the fused candidate set: every doc in any source ranked
// list after shared and per-source filters, exactly the set found counts.
// Fusion limit and offset do not affect this domain; source ops are rejected.
//
// As a facet bucket child, one independent fusion runs per bucket over that
// bucket's domain and its DocList lands in the bucket's slot (see
// canEmitAsBucketChild).
class FusionOp : public SearchOp {
public:
  enum class Method { RRF, LINEAR };
  using Normalization = api::LinearFusion_::Normalization;
  using Combination = api::LinearFusion_::Combination;
  using Missing = api::LinearFusion_::Missing;

  // Column that explain_sources adds to the fused rows.
  static constexpr std::string_view SOURCES_COLUMN = "_fusion_sources_";

  // One source's linear-fusion score normalization, validated by the parser.
  struct Normalizer {
    Normalization kind = Normalization::MIN_MAX;
    double min = 0, max = 1;          // FIXED
    double scale = 1, midpoint = 0;   // SIGMOID
  };

  const ReqFusion& fusionProto;
  // Each source is a full TopDocsReq parented to this FusionOp.  Their
  // rankingSinks are set by the parser to deliver to FusionOp::Calc.
  std::vector<TopDocsReq*> sources;
  // Fusion weight per source, parallel to `sources`; every entry is > 0.
  std::vector<double> sourceWeights;
  // Linear fusion normalizer per source, parallel to `sources`; empty for RRF.
  std::vector<Normalizer> sourceNormalizers;
  // Linear only: how per-source values combine, and what a source that did
  // not return a document contributes (missingValue, unless SKIP).
  Combination combination = Combination::SUM;
  Missing missing = Missing::ZERO;
  double missingValue = 0;
  int64_t topCount; // Collection depth (offset + page size, capped by maxDoc).
  std::span<ParsedFilter> filters;  // shared fusion-level filters
  std::span<Query::Weight*> filterWeights;
  std::span<FilterCache::Use*> filterUses;
  Method method = Method::RRF;
  int32_t rrfK = 60;  // RRF only
  CollapsePlan* collapse = nullptr;
  std::optional<SortPlan> headSort;
  boost::unordered_flat_map<std::string_view, SearchOp*> groupOps;
  bool diverseSources = false;

  // Takes the wired sources and validated shared filters.
  FusionOp(SearchRequest& req, const std::shared_ptr<IndexReader>& view, std::string_view name, const ReqFusion& fusionProto,
           std::vector<TopDocsReq*>&& sources,
           std::vector<double>&& sourceWeights, int64_t topCount,
           std::span<ParsedFilter> filters, Method method, int32_t rrfK)
    : SearchOp(req, view, name), fusionProto(fusionProto),
      sources(std::move(sources)), sourceWeights(std::move(sourceWeights)),
      topCount(topCount), filters(filters), method(method), rrfK(rrfK) {
    assert(this->sourceWeights.size() == this->sources.size());
  }

  void declareReads(ReadDeclarer& reads) const override;
  // Build the shared-filter weights and uses, reusing the first source's context when present.
  void materialize() override;
  // Bind the decorators against all materialized sources in source order.
  void bindDecorators();
  RerankPlan rerank;
  Query::PlanningContext* rerankPlanning = nullptr;
  void bindRerank();

  bool needsCount() const {
    return fusionProto.count_limit.has_value()
        ? *fusionProto.count_limit != 0
        : (flags & RequestFlags::ESTIMATE_COUNT) != 0;
  }

  // Score normalizations for linear fusion.  Each rewrites one source's
  // merged ranked scores in place.  Callers pass the list after the
  // cross-segment merge, never a per-segment list, so the result does not
  // depend on how documents are partitioned.  Shared rules: list statistics
  // (min, max, norms, mean, stddev) cover the finite scores only and are
  // accumulated in double; NaN contributes 0 (the document stays a
  // candidate); every result is finite.
  static void normalize(const Normalizer& n, std::span<float> scores) {
    switch (n.kind) {
      case Normalization::MIN_MAX: minMaxNormalize(scores); break;
      case Normalization::NONE: noneNormalize(scores); break;
      case Normalization::L2: l2Normalize(scores); break;
      case Normalization::L1: l1Normalize(scores); break;
      case Normalization::MAX: maxNormalize(scores); break;
      case Normalization::Z_SCORE: zScoreNormalize(scores); break;
      case Normalization::DBSF: dbsfNormalize(scores); break;
      case Normalization::FIXED: fixedNormalize(scores, n.min, n.max); break;
      case Normalization::SIGMOID: sigmoidNormalize(scores, n.scale, n.midpoint); break;
    }
  }

  // (score - min) / (max - min), so the source's best document gets 1 and
  // its worst gets 0.  When min and max are equal (a constant-score or
  // single-document list) or absent, every finite score normalizes to 1:
  // each listed document is a top match of its source.  +inf normalizes to 1
  // and -inf to 0.
  static void minMaxNormalize(std::span<float> scores) {
    float lo = std::numeric_limits<float>::infinity();
    float hi = -lo;
    for (float score : scores) {
      if (std::isfinite(score)) {
        lo = std::min(lo, score);
        hi = std::max(hi, score);
      }
    }
    // double: hi - lo can exceed the float range.
    double range = (double)hi - (double)lo;
    for (float& score : scores) {
      if (std::isnan(score)) {
        score = 0;
      } else if (std::isinf(score)) {
        score = score > 0 ? 1.0f : 0.0f;
      } else if (range > 0) {
        score = (float)(((double)score - (double)lo) / range);
      } else {
        score = 1;
      }
    }
  }

  // Raw scores pass through; +inf and -inf saturate to the largest finite
  // float of their sign.
  static void noneNormalize(std::span<float> scores) {
    constexpr float big = std::numeric_limits<float>::max();
    for (float& score : scores) {
      if (std::isnan(score)) score = 0;
      else score = std::clamp(score, -big, big);
    }
  }

  // score / norm, keeping the sign; norm covers the finite scores.  A zero
  // (or absent) norm normalizes every finite score to 0; +inf normalizes to 1
  // and -inf to -1.
  static void divideByNorm(std::span<float> scores, double norm) {
    for (float& score : scores) {
      if (std::isnan(score)) score = 0;
      else if (std::isinf(score)) score = score > 0 ? 1.0f : -1.0f;
      else if (norm > 0) score = (float)((double)score / norm);
      else score = 0;
    }
  }

  // score / sqrt(sum of score^2).
  static void l2Normalize(std::span<float> scores) {
    // A double holds any finite float squared (at most ~1.2e77).
    double sum = 0;
    for (float score : scores) {
      if (std::isfinite(score)) sum += (double)score * (double)score;
    }
    divideByNorm(scores, std::sqrt(sum));
  }

  // score / sum of |score|.
  static void l1Normalize(std::span<float> scores) {
    double sum = 0;
    for (float score : scores) {
      if (std::isfinite(score)) sum += std::abs((double)score);
    }
    divideByNorm(scores, sum);
  }

  // score / max |score|.
  static void maxNormalize(std::span<float> scores) {
    divideByNorm(scores, finiteMaxAbs(scores));
  }

  // max(0, (score - mean) / stddev + Z_SCORE_SHIFT) with the sample
  // standard deviation.  A plain z-score is 0 at the mean, which is where a
  // document the source did not return lands, so every document a source
  // returned below its mean would rank under one it missed.  The shift puts
  // missing documents two standard deviations below the mean instead, the
  // estimate Montague and Aslam (CIKM 2001) use for unretrieved documents
  // with zero-mean unit-variance scores; under a weighted sum that is the
  // same ranking as assigning them -2.  The floor at 0 keeps every result
  // non-negative and a returned document never below a missing one; it only
  // reaches scores more than two standard deviations below the mean.  Fewer
  // than two finite scores or a zero stddev normalizes every finite score to
  // the shift (each sits at the mean).  +inf takes the list's highest
  // result (the shift without a finite score) and -inf normalizes to 0.
  static constexpr double Z_SCORE_SHIFT = 2;
  static void zScoreNormalize(std::span<float> scores) {
    auto [mean, stddev] = finiteMeanStddev(scores);
    auto shifted = [&](float score) {
      double z = stddev > 0 ? ((double)score - mean) / stddev : 0;
      return std::max(0.0, z + Z_SCORE_SHIFT);
    };
    double hi = Z_SCORE_SHIFT;
    bool any = false;
    for (float score : scores) {
      if (!std::isfinite(score)) continue;
      hi = any ? std::max(hi, shifted(score)) : shifted(score);
      any = true;
    }
    for (float& score : scores) {
      if (std::isnan(score)) score = 0;
      else if (std::isinf(score)) score = score > 0 ? (float)hi : 0.0f;
      else score = (float)shifted(score);
    }
  }

  // Distribution-based score fusion (Qdrant's DBSF): min-max between
  // mean - 3 * stddev and mean + 3 * stddev (sample stddev), clamped to
  // [0, 1].  Fewer than two finite scores or a zero stddev normalizes every
  // finite score to 0.5.  +inf normalizes to 1 and -inf to 0.
  static void dbsfNormalize(std::span<float> scores) {
    auto [mean, stddev] = finiteMeanStddev(scores);
    double lo = mean - 3 * stddev;
    double range = 6 * stddev;
    for (float& score : scores) {
      if (std::isnan(score)) score = 0;
      else if (std::isinf(score)) score = score > 0 ? 1.0f : 0.0f;
      else if (range > 0) score = (float)std::clamp(((double)score - lo) / range, 0.0, 1.0);
      else score = 0.5f;
    }
  }

  // (score - lo) / (hi - lo) clamped to [0, 1], with caller bounds hi > lo.
  static void fixedNormalize(std::span<float> scores, double lo, double hi) {
    double range = hi - lo;
    for (float& score : scores) {
      if (std::isnan(score)) score = 0;
      else score = (float)std::clamp(((double)score - lo) / range, 0.0, 1.0);
    }
  }

  // 1 / (1 + exp(-(score - midpoint) / scale)), with caller scale > 0.
  static void sigmoidNormalize(std::span<float> scores, double scale, double midpoint) {
    for (float& score : scores) {
      if (std::isnan(score)) score = 0;
      else score = (float)(1 / (1 + std::exp(-((double)score - midpoint) / scale)));
    }
  }

  // One counted source of a document under linear fusion: its weight and
  // its normalized score (or the missing value).
  struct CombineTerm {
    double weight;
    double value;
  };

  // Combine one document's counted sources, in source order, into its fused
  // score; `found` is how many sources returned the document.  Arithmetic
  // is in double: a weight and a value are finite floats, so no product or
  // sum leaves the double range.  MEDIAN reorders `terms`.
  static double combine(Combination combination, std::span<CombineTerm> terms, int32_t found) {
    if (terms.empty()) return 0;
    double sum = 0, weights = 0;
    switch (combination) {
      case Combination::SUM:
      case Combination::MNZ:
      case Combination::ANZ:
        for (const auto& t : terms) sum += t.weight * t.value;
        if (combination == Combination::MNZ) return sum * (double)found;
        if (combination == Combination::ANZ) return found > 0 ? sum / (double)found : 0;
        return sum;
      case Combination::MAXIMUM:
      case Combination::MINIMUM: {
        double best = terms[0].weight * terms[0].value;
        for (const auto& t : terms.subspan(1)) {
          double v = t.weight * t.value;
          best = combination == Combination::MAXIMUM ? std::max(best, v) : std::min(best, v);
        }
        return best;
      }
      case Combination::MEDIAN: {
        for (auto& t : terms) t.value *= t.weight;
        std::sort(terms.begin(), terms.end(),
                  [](const CombineTerm& a, const CombineTerm& b) { return a.value < b.value; });
        size_t mid = terms.size() / 2;
        return terms.size() % 2 != 0 ? terms[mid].value : (terms[mid - 1].value + terms[mid].value) / 2;
      }
      case Combination::ARITHMETIC_MEAN:
        for (const auto& t : terms) {
          sum += t.weight * t.value;
          weights += t.weight;
        }
        return sum / weights;
      case Combination::GEOMETRIC_MEAN:
        // A zero (or negative) factor makes the weighted product 0.
        for (const auto& t : terms) {
          if (!(t.value > 0)) return 0;
          sum += t.weight * std::log(t.value);
          weights += t.weight;
        }
        return std::exp(sum / weights);
      case Combination::HARMONIC_MEAN:
        // As the value tends to 0 its reciprocal dominates and the mean tends to 0.
        for (const auto& t : terms) {
          if (!(t.value > 0)) return 0;
          sum += t.weight / t.value;
          weights += t.weight;
        }
        return weights / sum;
    }
    return 0;
  }

  // Largest finite |score|, 0 without one.
  static double finiteMaxAbs(std::span<const float> scores) {
    double peak = 0;
    for (float score : scores) {
      if (std::isfinite(score)) peak = std::max(peak, std::abs((double)score));
    }
    return peak;
  }

  // Mean and sample standard deviation of the finite scores (Welford); the
  // stddev is 0 with fewer than two of them.
  static std::pair<double, double> finiteMeanStddev(std::span<const float> scores) {
    double mean = 0, m2 = 0;
    int64_t n = 0;
    for (float score : scores) {
      if (!std::isfinite(score)) continue;
      n++;
      double delta = (double)score - mean;
      mean += delta / (double)n;
      m2 += delta * ((double)score - mean);
    }
    return {mean, n > 1 ? std::sqrt(m2 / (double)(n - 1)) : 0.0};
  }

  void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
    if (segmentStateRetained(segment)) return;
    for (auto* weight : filterWeights) weight->releaseSegmentState(segment);
    for (auto* source : sources) source->releaseSegmentState(segment);
    SearchOp::releaseSegmentState(segment);
    for (auto& [name, child] : groupOps) child->releaseSegmentState(segment);
  }

  bool needsCompleteBucketInput() const override {
    // Fusion gathers all segment inputs before executing its result children.
    return true;
  }

  bool facetBucketSharesSegmentState() const override {
    return std::ranges::any_of(filterWeights, [](const auto* weight) {
             return weight->hasReleasableSegmentState();
           })
        || std::ranges::any_of(sources, [](const TopDocsReq* source) {
             return source->facetBucketSharesSegmentState();
           })
        || SearchOp::facetBucketSharesSegmentState()
        || std::ranges::any_of(groupOps, [](const auto& entry) {
             return entry.second->facetBucketSharesSegmentState();
           });
  }

  // Sources are not in `subOps` (different lifecycle: they deliver via
  // rankingSink rather than emit), so SearchOp::init() does not reach
  // them - walk them explicitly here.
  void init() override {
    SearchOp::init();
    for (auto* src : sources) {
      src->init();
    }
    for (auto& [name, child] : groupOps) child->init();
    for (auto* row : rowOps) row->init();
  }

  class Calc : public SearchOp::Calculator {
  public:
    struct SegdocHash {
      size_t operator()(const segdoc& d) const noexcept {
        return std::hash<int64_t>{}(std::bit_cast<int64_t>(d));
      }
    };

    // One source's evidence for one fused document.
    struct SourceCell {
      float raw = 0;         // the source's score; NaN for a field-sorted source
      float normalized = 0;  // linear: normalized score; RRF: 1 / (k + rank)
      int32_t rank = 0;      // 1-based rank in the source's list; 0 = not returned
    };

    // One sub-calc per source TopDocsReq.  Each is a TopDocsReq::Calc that
    // collects across all segments and ultimately fires its rankingSink,
    // delivering its merged collector to this Calc.
    std::vector<std::unique_ptr<SearchOp::Calculator>> sourceCalcs;

    // Per-source merged collectors, populated by acceptSourceRanking.
    // Index parallel to op.sources.  Null entries mean the empty-index
    // path or an all-segments-empty source.
    std::vector<MergeableCollector*> deliveredCollectors;
    // Fused (segdoc, fused score) list, sorted; backs the emitter's
    // getDoc/getScore callbacks, which can outlive doFusion (paused emitter).
    std::vector<std::pair<segdoc, float>> fusedList;
    // The source union, one row per document in first-seen order: rowDocs
    // holds the document, cells its op.sources.size() SourceCells (row-major),
    // and rowOf maps a document back to its row.  Kept with fusedList: the
    // explain_sources column reads them while the emitter streams.
    std::vector<segdoc> rowDocs;
    std::vector<SourceCell> cells;
    boost::unordered_flat_map<segdoc, uint32_t, SegdocHash> rowOf;

    // Shared filter DocSet per segment, kept alive until fusion emits.
    std::vector<DomainHandle> segFilters;
    std::vector<std::unique_ptr<SearchOp::Calculator>> subCalcs;
    std::vector<DomainHandle> fusedDomains;
    FanoutScope* taskGroup = nullptr;

    bool needsPrepare = false;
    std::atomic<int32_t> preparedDomainsSeen{0};
    std::vector<DomainHandle> baseDomains;
    std::vector<DocSet*> baseDomainViews;
    std::vector<QueryPrep::PreparedSource> preparedFilterSources;

    // Number of sources that have delivered their ranking.  When this hits
    // op.sources.size(), the last delivery launches doFusion.
    std::atomic<int32_t> sourcesDelivered{0};

    Calc(FusionOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = nullptr)
      : SearchOp::Calculator(op, parent, slot, numSlots, structural) {
      auto numSources = op.sources.size();
      auto numSegs = op.view->segments().size();
      sourceCalcs.reserve(numSources);
      deliveredCollectors.assign(numSources, nullptr);
      for (auto* src : op.sources) {
        sourceCalcs.emplace_back(src->createCalculator(this, -1));
      }
      subCalcs.reserve(op.subOps.size());
      for (auto& [key, subOp] : op.subOps) {
        subCalcs.emplace_back(subOp->createCalculator(this, -1));
      }
      segFilters.resize(numSegs);
      for (auto* weight : op.filterWeights) {
        if (weight->needsPrepare()) {
          needsPrepare = true;
          break;
        }
      }
      if (needsPrepare) {
        baseDomains.resize(numSegs);
        baseDomainViews.resize(numSegs);
      }
    }

    FusionOp& thisOp() {
      return static_cast<FusionOp&>(op);
    }

    luxir::api::Val* getTargetForSub(SearchResponse* resp, SearchOp& sub) override {
      auto* ourVal = parent->getTargetForSub(resp, op);
      assert(ourVal != nullptr);
      auto& target = slotTarget<luxir::api::ArrVal>(*ourVal, resp->mr);
      assert(std::holds_alternative<luxir::api::DocList>(target.kind)
             || std::holds_alternative<std::monostate>(target.kind));
      auto& dl = oneofMut<luxir::api::DocList>(target);
      return build::opsSlot(dl.ops, op.subOps.size(), sub.name, resp->mr);
    }

    void calc(FanoutScope* tg, int32_t segnum,
              DomainHandle domain) override {
      assert(domain.isDeliverable());
      if (segnum >= 0) domain.assertScope(op.view->segments()[(size_t)segnum]);
      // Every segment shares the request task group; only the segment-0 (or
      // empty-index) dispatch writes it so there is a single writer.  That
      // dispatch precedes source completion, whose acq_rel counters order the
      // write before doFusion reads it.
      if (segnum <= 0) taskGroup = tg;
      if (needsPrepare) {
        doPrepareDomain(tg, segnum, std::move(domain));
        return;
      }
      doCalc(tg, segnum, domain);
    }

    void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
      if (op.segmentStateRetained(segment)) return;
      for (const auto& source : preparedFilterSources) source.releaseSegmentState(segment);
      for (auto& source : sourceCalcs) source->releaseSegmentState(segment);
      op.releaseSegmentState(segment);
    }

    DomainHandle buildSharedFilter(int32_t segnum, DocSet* domain) {
      auto& op = thisOp();
      if (op.filterWeights.empty()) return DomainHandle().scoped(op.view->segments()[segnum]);

      std::vector<DomainHandle> filterDocSets;
      filterDocSets.reserve(op.filterWeights.size());
      auto& seg = op.view->segments()[segnum];
      auto release = scope_guard([&]() noexcept {
        if (op.segmentStateRetained(seg)) return;
        for (const auto& source : preparedFilterSources) source.releaseSegmentState(seg);
        for (auto* weight : op.filterWeights) weight->releaseSegmentState(seg);
      });
      for (size_t i = 0; i < op.filterWeights.size(); i++) {
        if (i < preparedFilterSources.size()) {
          filterDocSets.push_back(QueryPrep::materializeEffectiveFilter(
              preparedFilterSources[i], *op.view, seg, domain));
        } else {
          filterDocSets.push_back(QueryPrep::materializeEffectiveFilter(
              *op.filterWeights[i], op.filterUses[i],
              *op.view, seg, domain));
        }
      }
      return canonicalLiveDomain(DomainHandle::intersect(filterDocSets).pinnedWith(
          op.sources.front()->planning.filterUses));
    }

    void doPrepareDomain(FanoutScope* tg, int32_t segnum,
                         DomainHandle domain) {
      auto& op = thisOp();
      if (segnum < 0) {
        doCalc(tg, segnum, std::move(domain));
        return;
      }

      baseDomains[(size_t)segnum] = std::move(domain);
      baseDomainViews[(size_t)segnum] = baseDomains[(size_t)segnum].get();
      auto count = preparedDomainsSeen.fetch_add(1, std::memory_order_acq_rel) + 1;
      if (count != (int32_t)op.view->segments().size()) return;

      Query::Weight::PrepareContext baseCtx{
        *op.view,
        std::span<DocSet* const>(baseDomainViews.data(), baseDomainViews.size()),
        tg, &op.req};
      baseCtx.keepSelections = true;  // named kNN fusion filters
      preparedFilterSources = QueryPrep::prepareFilterSources(
          op.filterWeights, op.filterUses, baseCtx);

      for (int32_t i = 0; i < (int32_t)op.view->segments().size(); i++) {
        segFilters[(size_t)i] = buildSharedFilter(i, baseDomainViews[(size_t)i]);
      }

      task_group_fanout(tg, segFilters.size(), [&](size_t i) {
        return [this, tg, i, filter = segFilters[i]]() {
          dispatchSources(tg, (int32_t)i, filter);
        };
      });
    }

    void doCalc(FanoutScope* tg, int32_t segnum,
                DomainHandle domain) {
      auto& op = thisOp();
      if (segnum < 0) {
        // Empty-index case: hand each source a -1 dispatch so they fire
        // their rankingSink with a null collector.  Once all sources have
        // delivered, doFusion writes an empty DocList.
        dispatchSources(tg, -1, {});
        return;
      }

      DomainHandle sharedFilter = std::move(domain);
      if (!op.filterWeights.empty()) {
        segFilters[(size_t)segnum] =
            buildSharedFilter(segnum, sharedFilter.get());
        sharedFilter = segFilters[segnum];
      }

      dispatchSources(tg, segnum, std::move(sharedFilter));
    }

    void dispatchSources(FanoutScope* tg, int32_t segnum,
                         DomainHandle sharedFilter) {
      // Dispatch each source's TopDocsReq::Calc::calc with the shared
      // filter as its domain.  The source will intersect with its own
      // filterWeights, collect top-K, and ultimately invoke rankingSink
      // which lands in acceptSourceRanking below.
      task_group_fanout(segnum < 0 ? nullptr : tg, sourceCalcs.size(),
          [&](size_t i) {
        auto* sourceCalc = sourceCalcs[i].get();
        return [sourceCalc, tg, segnum, sharedFilter]() {
          sourceCalc->accept(tg, segnum, sharedFilter);
        };
      });
    }

    // Called by each source TopDocsReq's rankingSink when its top-K is
    // merged across all segments.  `mc` may be null on the empty-index
    // path.  `idx` is the source's position in op.sources, captured by
    // the parser when wiring the rankingSink.
    void acceptSourceRanking(size_t idx, MergeableCollector* mc) {
      deliveredCollectors[idx] = mc;

      // Release side of this fetch_add publishes the deliveredCollectors[idx]
      // write above; the last thread's acquire side observes all prior
      // publishes, so the plain reads in doFusion see every slot.
      auto finished = sourcesDelivered.fetch_add(1, std::memory_order_acq_rel) + 1;
      if (finished == (int32_t)thisOp().sources.size()) {
        // Inline call matches TopDocsReq::doneCollecting -> fillQueryTopNResponse
        // pattern: emitDocsResponse manages its own task scheduling internally.
        doFusion();
      }
    }

    // Fuse the per-source ranked lists, then emit a fused DocList via the
    // shared streaming emitter.
    virtual void doFusion() { doFusionImpl<false>(); }

    // A collapsed source's ranked group heads, with each head's rank score.
    struct RankedHead {
      segdoc doc;
      float score;
    };
    void appendCollapsedSource(MergeableCollector& collector, std::vector<RankedHead>& heads);
    virtual void finishCollapsedFusion();

    template <bool Diverse>
    void doFusionImpl() {
      auto& op = thisOp();

      // Record every source's evidence per document of the union, one source
      // at a time.  Each delivered collector has already merged every
      // segment, so linear fusion normalizes over the source's whole ranked
      // list.  Every listed doc gets a row, even with a zero contribution, so
      // the candidate set (found and the ops domain) is the union of the
      // source lists for every method.  A possible opt-in on fusion.collapse
      // could instead fuse each source's best rank per group, giving a product
      // credit when its text and vector matches land on different variants.
      size_t numSources = op.sources.size();
      std::vector<float> normalized;
      auto addSource = [&](size_t source, const auto& ranked, bool scored) {
        if (op.method == Method::LINEAR) {
          normalized.clear();
          for (const auto& entry : ranked) normalized.push_back(entry.score);
          normalize(op.sourceNormalizers[source], normalized);
        }
        for (size_t i = 0; i < ranked.size(); i++) {
          auto [it, added] = rowOf.try_emplace(ranked[i].doc, (uint32_t)rowDocs.size());
          if (added) {
            rowDocs.push_back(ranked[i].doc);
            cells.resize(cells.size() + numSources);
          }
          auto& cell = cells[(size_t)it->second * numSources + source];
          if (cell.rank != 0) continue;  // listed twice: keep the better rank
          int32_t rank = (int32_t)i + 1;
          cell.rank = rank;
          cell.raw = scored ? ranked[i].score : std::numeric_limits<float>::quiet_NaN();
          cell.normalized = op.method == Method::LINEAR
              ? normalized[i] : (float)(1.0 / (double)((int64_t)op.rrfK + rank));
        }
      };
      [[maybe_unused]] std::vector<RankedHead> heads;
      for (size_t s = 0; s < numSources; s++) {
        auto* mc = deliveredCollectors[s];
        if (mc == nullptr) continue;
        if constexpr (Diverse) {
          if (op.sources[s]->collapse != nullptr || op.sources[s]->diversify != nullptr) {
            heads.clear();
            appendCollapsedSource(*mc, heads);
            addSource(s, heads, !mc->useFieldSort);
            continue;
          }
        }
        if (mc->useFieldSort) {
          // Field-sorted collectors carry no relevance score; only RRF
          // accepts them.
          assert(op.method == Method::RRF);
          addSource(s, mc->fieldCollector->sort(), false);
        } else {
          addSource(s, mc->scoreCollector->sort(), true);
        }
      }

      // Fused scores are kept in double and narrowed once: a weight and a
      // per-source value are finite floats, so no product or sum of them
      // leaves the double range.  RRF sums weight / (k + rank) in source
      // order; linear fusion combines the counted sources in source order.
      // Sort by fused score desc, segdoc asc as a stable tiebreaker.  A Calc
      // member (not a local): the emitter's getDoc/getScore callbacks read it,
      // and a flow-controlled emitter can outlive this function.  Unbounded
      // normalizations (none, z_score) can sum past the float range; the
      // emitted score saturates at the largest finite float of its sign.
      constexpr double big = std::numeric_limits<float>::max();
      std::vector<CombineTerm> terms;
      terms.reserve(numSources);
      fusedList.reserve(rowDocs.size());
      for (size_t row = 0; row < rowDocs.size(); row++) {
        const SourceCell* rowCells = &cells[row * numSources];
        double score = 0;
        if (op.method == Method::RRF) {
          for (size_t s = 0; s < numSources; s++) {
            if (rowCells[s].rank == 0) continue;
            score += op.sourceWeights[s] / (double)((int64_t)op.rrfK + rowCells[s].rank);
          }
        } else {
          terms.clear();
          int32_t found = 0;
          for (size_t s = 0; s < numSources; s++) {
            if (rowCells[s].rank != 0) {
              found++;
              terms.push_back({op.sourceWeights[s], (double)rowCells[s].normalized});
            } else if (op.missing != Missing::SKIP) {
              terms.push_back({op.sourceWeights[s], op.missingValue});
            }
          }
          score = combine(op.combination, terms, found);
        }
        fusedList.emplace_back(rowDocs[row], (float)std::clamp(score, -big, big));
      }
      std::sort(fusedList.begin(), fusedList.end(),
                [](const auto& a, const auto& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
                });

      if constexpr (Diverse) {
        if (op.collapse != nullptr) {
          finishCollapsedFusion();
          return;
        }
      }
      if (!subCalcs.empty()) {
        std::vector<segdoc> candidates;
        candidates.reserve(fusedList.size());
        for (auto& [doc, score] : fusedList) candidates.push_back(doc);
        std::sort(candidates.begin(), candidates.end());
        const auto& segments = op.view->segments();
        fusedDomains.reserve(segments.size());
        auto doc = candidates.begin();
        for (int32_t segnum = 0; segnum < (int32_t)segments.size(); segnum++) {
          DocSetBuilder builder(segments[segnum].maxDoc());
          while (doc != candidates.end() && doc->segment() == segnum) {
            builder.add(doc->docId());
            ++doc;
          }
          const auto& segment = segments[segnum];
          fusedDomains.push_back(canonicalLiveDomain(DomainHandle(builder.build()).scoped(segment)));
        }
      }

      task_group_fanout(fusedDomains.empty() ? nullptr : taskGroup, subCalcs.size(), [&](size_t i) {
        auto* subCalc = subCalcs[i].get();
        return [this, subCalc]() { subCalc->acceptAll(taskGroup, fusedDomains); };
      });

      RerankedList* ranked = nullptr;
      if (!op.rerank.empty() && op.topCount > 0) {
        ranked = arenaCreate<RerankedList>(op.req.arena, op.req);
        rerankFused(*ranked);
      }
      int64_t numCollected = std::min((int64_t)fusedList.size(), op.topCount);
      int64_t totalHits = (int64_t)rowDocs.size();
      auto getDocList = [this](SearchResponse* resp) -> luxir::api::DocList& {
        return *slotArm<luxir::api::DocList>(resp);
      };
      DocEmission emission = underBucketSlot()
          ? DocEmission::FINAL_RESPONSE : DocEmission::STREAM;
      auto columns = rowColumns();
      if (ranked) columns.insert(columns.end(), ranked->columns.begin(), ranked->columns.end());

      emitDocsResponse(op.req, *op.view, op.flags, getDocList,
        numCollected,
        [this, ranked](int64_t i) { return ranked ? ranked->hits[(size_t)i].doc : fusedList[i].first; },
        [this, ranked](int64_t i) { return ranked ? ranked->hits[(size_t)i].score : fusedList[i].second; },
        totalHits,
        op.fusionProto.fields,
        op.fusionProto.batch_size,
        op.fusionProto.offset,
        op.needsCount(),
        op.fusionProto.get_scores,
        op.fusionProto.document_format,
        // Ranked by the fused score: _sort_ is that score.
        emission, {}, false, false, columns, op.decorators, nullptr);
    }

    // Run the stages over the head of fusedList, with each source's evidence.
    void rerankFused(RerankedList& ranked) {
      auto& op = thisOp();
      size_t numSources = op.sources.size();
      size_t depth = std::min(fusedList.size(), (size_t)std::max(op.topCount, (int64_t)op.rerank.window()));
      ranked.hits.reserve(depth);
      for (size_t i = 0; i < depth; i++) ranked.add(fusedList[i].first, fusedList[i].second);
      constexpr float MISSING = std::numeric_limits<float>::quiet_NaN();
      for (size_t s = 0; s < numSources; s++) {
        auto& source = ranked.addSource(op.sources[s]->name, depth);
        for (size_t i = 0; i < depth; i++) {
          const auto& cell = cells[(size_t)rowOf.find(fusedList[i].first)->second * numSources + s];
          bool returned = cell.rank != 0;
          source.raw[i] = returned ? cell.raw : MISSING;
          source.normalized[i] = returned ? cell.normalized : MISSING;
          source.rank[i] = returned ? (float)cell.rank : MISSING;
        }
      }
      ranked.run(op.req, *op.view, op.rerank, op.fusionProto.offset);
    }

    // The op's row-operation columns, plus the explain_sources column when
    // requested.
    std::vector<ExtraColumn> rowColumns() {
      auto columns = op.rowColumns();
      if (thisOp().fusionProto.explain_sources) {
        columns.push_back({SOURCES_COLUMN, {},
            [this](SearchResponse&, std::span<const segdoc> docs, std::span<const uint32_t> rows,
                   std::span<const float>, std::span<api::Val> values, RequestMemResource& mr) {
              explainSources(docs, rows, values, mr);
            }});
      }
      return columns;
    }

    // Fill values[row] for each of `rows` with docs[row]'s per-source
    // evidence: a map keyed by source name, null where the source did not
    // return the document, else {score, normalized, rank}.
    void explainSources(std::span<const segdoc> docs, std::span<const uint32_t> rows,
                        std::span<api::Val> values, std::pmr::memory_resource& mr) {
      auto& op = thisOp();
      size_t numSources = op.sources.size();
      for (uint32_t row : rows) {
        auto found = rowOf.find(docs[row]);
        if (found == rowOf.end()) continue;
        auto& perSource = values[row].kind.emplace<api::Map>();
        const SourceCell* cell = &cells[(size_t)found->second * numSources];
        for (size_t s = 0; s < numSources; s++, cell++) {
          auto* entry = build::mapSlot<api::Val>(perSource.fields, numSources,
              build::arenaStr(mr, op.sources[s]->name), mr);
          if (cell->rank == 0) {
            entry->kind = google::protobuf::NullValue::NULL_VALUE;
            continue;
          }
          auto& detail = entry->kind.emplace<api::Map>();
          auto* raw = build::mapSlot<api::Val>(detail.fields, 3, "score", mr);
          if (std::isnan(cell->raw)) raw->kind = google::protobuf::NullValue::NULL_VALUE;
          else raw->kind = cell->raw;
          build::mapSlot<api::Val>(detail.fields, 3, "normalized", mr)->kind = cell->normalized;
          build::mapSlot<api::Val>(detail.fields, 3, "rank", mr)->kind = (int64_t)cell->rank;
        }
      }
    }
  };


  Calculator* createCalculator(
      Calculator* parent, int64_t slot = -1, int64_t numSlots = -1,
      const StructuralConstraint* structural = nullptr) override {
    if (collapse != nullptr || diverseSources) {
      return createDiverseCalculator(parent, slot, numSlots, structural);
    }
    return new Calc(*this, parent, slot, numSlots, structural);
  }

  Calculator* createDiverseCalculator(Calculator* parent, int64_t slot, int64_t numSlots,
                                      const StructuralConstraint* structural);

  size_t collapsedResidentBytes() const;

  bool canEmitAsBucketChild() const override { return true; }

  // Sources plus the fusion state retained until the bucket's list is emitted:
  // the fused (segdoc, score) list and the per-source evidence rows can hold
  // the union of every source window.
  size_t facetBucketResidentBytes() const override {
    size_t bytes = saturatingAdd(
        sizeof(Calc),
        view->segments().size() * 2 * sizeof(DomainHandle));
    size_t candidates = 0;
    for (auto* source : sources) {
      bytes = saturatingAdd(bytes, source->facetBucketResidentBytes());
      candidates = saturatingAdd(candidates, (size_t)source->topCount);
    }
    // Per candidate: its fusedList entry, rowDocs entry, rowOf slot (with
    // a control byte), and one SourceCell per source.
    size_t perCandidate = sizeof(std::pair<segdoc, float>) + sizeof(segdoc)
        + sizeof(std::pair<segdoc, uint32_t>) + 1
        + sources.size() * sizeof(Calc::SourceCell);
    bytes = saturatingAdd(bytes, saturatingMultiply(candidates, perCandidate));
    for (const auto& [name, child] : subOps) {
      unused(name);
      bytes = saturatingAdd(bytes, child->facetBucketResidentBytes());
    }
    if (collapse != nullptr) bytes = saturatingAdd(bytes, collapsedResidentBytes());
    bytes = saturatingAdd(bytes, rerank.residentBytes(std::max(topCount, (int64_t)rerank.window()), sources.size()));
    return bytes;
  }
};


}
