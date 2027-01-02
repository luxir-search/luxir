// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

#include "ImpactsIndex.h"
#include "PhraseAnchors.h"
#include "PositionalCover.h"
#include "Query.h"
#include "TermQuery.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/PosEnum.h"
#include "CatalogPredicates.h"
#include "luxir/reader/UnionPosEnum.h"

namespace luxir {

class PhraseQuery final : public Query {
public:
  struct StoredSource {
    const TextFieldType& type;
    std::string_view field;
    std::string_view resource;
    Query& conjunction;

    bool operator==(const StoredSource& rhs) const {
      return field == rhs.field && resource == rhs.resource
          && type.longTerms == rhs.type.longTerms
          && type.analyzer_->canonical == rhs.type.analyzer_->canonical;
    }
  };

private:
  std::string_view field;
  std::span<std::string_view> terms;
  std::span<const int32_t> positions;
  int32_t slop;
  std::optional<StoredSource> storedSource;
  PhraseAnchors anchors;
  std::string_view endColumn;
  // Per-slot term sets of a MultiPhrase-style query (match_phrase_prefix's
  // expanded last slot); empty for a plain phrase. When set, slot i matches
  // any term in slotTerms[i] and terms[i] is slotTerms[i][0].
  std::span<const std::span<const std::string_view>> slotTerms;

public:
  bool recoverableAsPredicate() const noexcept override { return true; }

  static inline bool disableShapesForTests = false;
  static inline bool forceMarkedPositionsForTests = false;

  struct ScorerControls {
    static inline bool countMatchesForTests = false;
    static inline int64_t matchCallsForTests = 0;
    static inline bool disableDocBoundForTests = false;
    static inline bool disableSortForTests = false;
    static inline bool disableRepeatDedupForTests = false;
    static inline bool disableRawBoundsForTests = false;
    static inline bool disableCompetitiveBlocksForTests = false;
    static inline bool disableSloppyGallopForTests = false;
  };

  template<class DocsT, class PosT>
  struct RepeatGroupOver {
    DocsT* docsEnum = nullptr;
    PosT* posEnum = nullptr;
    int32_t* buf = nullptr;
    int32_t cap = 0;
    int32_t count = 0;
    int32_t filled = 0;
    std::span<const int32_t> slots;
  };
  using RepeatGroup = RepeatGroupOver<DocsPosEnum, PosEnum>;

  class ExactMatcher;
  class SloppyMatcher;
  template<bool Sloppy> class MarkedMatcher;
  // Slots read single-term postings unless the query has a multi-term slot;
  // then every slot is a union cursor, so the scorer, matchers, and repeat
  // groups stay one code path.
  template<class MatcherPolicy, class DocsT = DocsPosEnum, class PosT = PosEnum>
  class PhraseScorer;
  class AnyScorer;
  using Scorer = PhraseScorer<ExactMatcher>;
  using SloppyScorer = PhraseScorer<SloppyMatcher>;

private:
  struct EstimateCalculation {
    bool nonempty = false;
    std::vector<int32_t> querySlotSources;
    std::vector<int32_t> conjunctionOrder;
    std::vector<int32_t> slotOrder;
    std::vector<int32_t> slotGroup;
    std::vector<std::vector<int32_t>> groupSlots;
    int64_t approximationCost = 0;
    float matchCost = 0.0f;
  };

  struct EstimateGroup {
    std::span<const int32_t> slots;
  };

  // Demand-independent estimator facts. The memo is segment-pool-owned and
  // intentionally contains only POD spans; the demand-specific window-fill
  // arm belongs to the affine ScorerPlan.
  struct EstimateMemo {
    bool nonempty = false;
    std::span<const int32_t> querySlotSources;
    std::span<const int32_t> conjunctionOrder;
    std::span<const int32_t> slotOrder;
    std::span<const int32_t> slotGroup;
    std::span<const EstimateGroup> groupSlots;
    int64_t approximationCost = 0;
    float matchCost = 0.0f;
  };

  static EstimateCalculation estimate(
      std::span<const TermsEnum::PostingsState* const> states,
      const PositionalSlots& slots, int32_t slop,
      bool disableSort, bool disableRepeatDedup,
      std::span<const uint8_t> multiSlots = {}) {
    auto queryTerms = slots.keys;
    auto queryPositions = slots.positions;
    assert(states.size() == queryTerms.size());
    assert(states.size() == queryPositions.size());
    EstimateCalculation result;
    for (const auto* state : states) {
      if (state == nullptr) return result;
    }
    result.nonempty = true;

    // A multi-term slot never shares an enum with another slot, even one
    // whose (first) term is equal.
    auto isMulti = [&](int32_t slot) {
      return !multiSlots.empty() && multiSlots[(size_t) slot] != 0;
    };
    auto sameSource = [&](int32_t a, int32_t b) {
      return !isMulti(a) && !isMulti(b)
          && (slots.facts.empty() ? queryTerms[(size_t)a] == queryTerms[(size_t)b]
                                 : slots.facts[(size_t)a] == slots.facts[(size_t)b]);
    };
    auto byCost = [&](int32_t a, int32_t b) {
      const auto& sa = *states[(size_t) a];
      const auto& sb = *states[(size_t) b];
      if (sa.docFreq != sb.docFreq) return sa.docFreq < sb.docFreq;
      int64_t ta = sa.totalTermFreq;
      int64_t tb = sb.totalTermFreq;
      if (ta != tb) return ta < tb;
      if (queryTerms[(size_t) a] != queryTerms[(size_t) b]) {
        return queryTerms[(size_t) a] < queryTerms[(size_t) b];
      }
      if (isMulti(a) != isMulti(b)) return isMulti(a) < isMulti(b);
      // An encoded pair and a word can have the same bytes. Facts include
      // dictionary identity, so each source still has its own sort run.
      return !slots.facts.empty() && std::less{}(slots.facts[(size_t)a], slots.facts[(size_t)b]);
    };
    result.slotOrder.resize(states.size());
    for (size_t i = 0; i < result.slotOrder.size(); i++) {
      result.slotOrder[i] = (int32_t) i;
    }
    if (!disableSort) {
      std::stable_sort(
          result.slotOrder.begin(), result.slotOrder.end(), byCost);
    }

    result.querySlotSources.resize(states.size());
    bool dedupRepeats = !disableRepeatDedup || slop > 0;
    if (disableSort) {
      // Preserve the test-only text-order plan. Repeat dedup cannot ride the
      // disabled cost sort, so retain the old first-occurrence fallback.
      for (int32_t i = 0; i < (int32_t) states.size(); i++) {
        int32_t source = i;
        if (dedupRepeats) {
          for (int32_t j = 0; j < i; j++) {
            if (sameSource(j, i)) {
              source = j;
              break;
            }
          }
        }
        result.querySlotSources[(size_t) i] = source;
        if (source == i) result.conjunctionOrder.push_back(i);
      }
    } else {
      // Equal terms share stats and are adjacent in slotOrder. Collapse each
      // run while preserving the minimum query ordinal as its enum source.
      for (size_t begin = 0; begin < result.slotOrder.size();) {
        size_t end = begin + 1;
        if (dedupRepeats) {
          while (end < result.slotOrder.size()
                 && sameSource(result.slotOrder[begin],
                               result.slotOrder[end])) {
            end++;
          }
        }
        int32_t source = result.slotOrder[begin];
        for (size_t i = begin + 1; i < end; i++) {
          source = std::min(source, result.slotOrder[i]);
        }
        for (size_t i = begin; i < end; i++) {
          result.querySlotSources[
              (size_t) result.slotOrder[i]] = source;
        }
        result.conjunctionOrder.push_back(source);
        begin = end;
      }
    }

    result.slotGroup.assign(states.size(), -1);
    auto addRepeatGroup = [&](std::vector<int32_t> members) {
      if (members.size() < 2) return;
      std::sort(members.begin(), members.end(), [&](int32_t a, int32_t b) {
        int32_t aOrdinal = result.slotOrder[(size_t) a];
        int32_t bOrdinal = result.slotOrder[(size_t) b];
        if (queryPositions[(size_t) aOrdinal]
            != queryPositions[(size_t) bOrdinal]) {
          return queryPositions[(size_t) aOrdinal]
              < queryPositions[(size_t) bOrdinal];
        }
        return aOrdinal < bOrdinal;
      });
      int32_t group = (int32_t) result.groupSlots.size();
      for (int32_t slot : members) {
        result.slotGroup[(size_t) slot] = group;
      }
      result.groupSlots.push_back(std::move(members));
    };
    if (disableSort) {
      // Sources are not adjacent in the text-order test plan.
      for (size_t i = 0; i < result.slotOrder.size(); i++) {
        if (result.slotGroup[i] >= 0) continue;
        int32_t source = result.querySlotSources[
            (size_t) result.slotOrder[i]];
        std::vector<int32_t> members;
        for (size_t j = i; j < result.slotOrder.size(); j++) {
          int32_t candidateSource = result.querySlotSources[
              (size_t) result.slotOrder[j]];
          if (candidateSource == source) members.push_back((int32_t) j);
        }
        addRepeatGroup(std::move(members));
      }
    } else {
      for (size_t begin = 0; begin < result.slotOrder.size();) {
        int32_t source = result.querySlotSources[
            (size_t) result.slotOrder[begin]];
        size_t end = begin + 1;
        while (end < result.slotOrder.size()
               && result.querySlotSources[(size_t) result.slotOrder[end]]
                   == source) {
          end++;
        }
        std::vector<int32_t> members;
        members.reserve(end - begin);
        for (size_t i = begin; i < end; i++) {
          members.push_back((int32_t) i);
        }
        addRepeatGroup(std::move(members));
        begin = end;
      }
    }

    assert(!result.conjunctionOrder.empty());
    const auto* approximationState = states[(size_t)
        result.querySlotSources[(size_t) result.conjunctionOrder[0]]];
    result.approximationCost = approximationState->docFreq;
    if (slop > 0) {
      double averageTf = 0.0;
      for (int32_t ordinal : result.slotOrder) {
        const auto& state = *states[(size_t)
            result.querySlotSources[(size_t) ordinal]];
        averageTf += state.docFreq > 0
            ? (double) state.totalTermFreq / (double) state.docFreq
            : 1.0;
      }
      double slotCount = (double) result.slotOrder.size();
      double estimate = slotCount * averageTf
          + (double) result.groupSlots.size() * slotCount;
      result.matchCost = (float) std::min(
          estimate, (double) std::numeric_limits<float>::max());
    } else {
      for (int32_t ordinal : result.slotOrder) {
        const auto& state = *states[(size_t)
            result.querySlotSources[(size_t) ordinal]];
        if (state.docFreq > 0) {
          result.matchCost += (float) state.totalTermFreq
              / (float) state.docFreq;
        } else {
          result.matchCost += 1.0f;
        }
      }
    }
    return result;
  }

  static EstimateMemo* memoizeEstimate(
      MemPool& pool, EstimateCalculation& estimate) {
    auto* memo = pool.make<EstimateMemo>();
    memo->nonempty = estimate.nonempty;
    memo->querySlotSources = pool.copy_span(
        std::span<int32_t>(estimate.querySlotSources));
    memo->conjunctionOrder = pool.copy_span(
        std::span<int32_t>(estimate.conjunctionOrder));
    memo->slotOrder = pool.copy_span(
        std::span<int32_t>(estimate.slotOrder));
    memo->slotGroup = pool.copy_span(
        std::span<int32_t>(estimate.slotGroup));
    auto groups = pool.make_span<EstimateGroup>(estimate.groupSlots.size());
    for (size_t i = 0; i < groups.size(); i++) {
      groups[i].slots = pool.copy_span(
          std::span<int32_t>(estimate.groupSlots[i]));
    }
    memo->groupSlots = groups;
    memo->approximationCost = estimate.approximationCost;
    memo->matchCost = estimate.matchCost;
    return memo;
  }

  // Position-verification price for a windowed exclusion fill, relative to
  // the positive side's cost. A windowed fill verifies positions for every
  // approximation hit in the window; the pull path verifies only the docs
  // that survive the positive leapfrog, so admitting too eagerly loses.
  // MEASURED on the 70-query neg_phrase population (5M corpus): weight 4.0
  // admits 8 and gives class 0.90; 1.0 admits 22 and gives 0.77 with one
  // query at 1.12; 0.25 admits 41 and gives 0.68 but grows a loss tail of
  // seven queries up to 1.53. 1.0 takes most of the win without the tail.
  static constexpr double kExclusionWindowFillPositionWeight = 1.0;

  static bool estimateSupportsWindowFill(
      int64_t approximationCost, float matchCost, int64_t positiveCost) {
    double fillWork = (double) approximationCost
        * (double) std::max(matchCost, 1.0f)
        * kExclusionWindowFillPositionWeight;
    return fillWork <= (double) positiveCost;
  }

public:

  PhraseQuery(std::string_view field, std::span<std::string_view> terms,
              std::span<const int32_t> positions, int32_t slop = 0,
              std::optional<StoredSource> storedSource = std::nullopt,
              PhraseAnchors anchors = {}, std::string_view endColumn = {})
      : Query(QueryKind::PHRASE), field(field), terms(terms),
        positions(positions), slop(slop), storedSource(storedSource), anchors(anchors), endColumn(endColumn) {
    assert(terms.size() == positions.size());
    assert(terms.size() >= 2 || anchors.any());
    assert(slop >= 0);
  }

  // A phrase whose slots each accept a term set (Lucene's MultiPhraseQuery).
  // Every set is nonempty; a slot with one term behaves as a plain slot.
  PhraseQuery(MemPool& pool, std::string_view field,
              std::span<const std::span<const std::string_view>> slotTerms,
              std::span<const int32_t> positions, int32_t slop = 0,
              PhraseAnchors anchors = {}, std::string_view endColumn = {})
      : Query(QueryKind::PHRASE), field(field), positions(positions),
        slop(slop), anchors(anchors), endColumn(endColumn), slotTerms(slotTerms) {
    assert(slotTerms.size() == positions.size());
    assert(slotTerms.size() >= 2 || (anchors.any() && !slotTerms.empty()));
    assert(slop >= 0);
    terms = pool.make_span<std::string_view>(slotTerms.size());
    for (size_t i = 0; i < slotTerms.size(); i++) {
      assert(!slotTerms[i].empty());
      terms[i] = slotTerms[i][0];
    }
  }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const PhraseQuery&>(other);
    if (slotTerms.size() != rhs.slotTerms.size()) return false;
    for (size_t i = 0; i < slotTerms.size(); i++) {
      if (!std::ranges::equal(slotTerms[i], rhs.slotTerms[i])) return false;
    }
    return field == rhs.field && slop == rhs.slop && storedSource == rhs.storedSource
        && anchors == rhs.anchors && endColumn == rhs.endColumn
        && terms.size() == rhs.terms.size()
        && positions.size() == rhs.positions.size()
        && std::equal(terms.begin(), terms.end(), rhs.terms.begin())
        && std::equal(positions.begin(), positions.end(),
                      rhs.positions.begin());
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), field);
    value = mixHash(value, slop);
    if (anchors.any()) {
      value = mixHash(value, anchors.start);
      value = mixHash(value, anchors.end);
      value = mixHash(value, endColumn);
    }
    if (storedSource) {
      value = mixHash(value, storedSource->field);
      value = mixHash(value, storedSource->resource);
      value = mixHash(value, std::string_view(storedSource->type.analyzer_->canonical));
      value = mixHash(value, (int32_t)storedSource->type.longTerms);
    }
    value = mixSampledSequence(
        value, slotTerms,
        [](uint64_t seed, std::span<const std::string_view> slot) {
          return mixHash(seed, slot.size());
        });
    value = mixSampledSequence(
        value, terms,
        [](uint64_t seed, std::string_view term) {
          return mixHash(seed, term);
        });
    return mixSampledSequence(
        value, positions,
        [](uint64_t seed, int32_t position) {
          return mixHash(seed, position);
        });
  }

  [[nodiscard]] std::string_view getField() const { return field; }
  [[nodiscard]] std::span<std::string_view> getTerms() const { return terms; }
  [[nodiscard]] std::span<const int32_t> getPositions() const { return positions; }
  [[nodiscard]] int32_t getSlop() const { return slop; }
  PhraseAnchors getAnchors() const { return anchors; }
  bool wholeWord() const {
    return slop == 0 && anchors.start == 0 && anchors.end == 1
        && terms.size() == 1 && positions.front() == 0 && !hasMultiTermSlots();
  }
  bool singletonPlan(const IndexReader::FieldSegments& source) const;
  bool needsEnds(const DecodedFieldRecord& field) const;

  [[nodiscard]] std::span<const std::span<const std::string_view>> getSlotTerms() const {
    return slotTerms;
  }
  [[nodiscard]] bool hasMultiTermSlots() const { return !slotTerms.empty(); }

  static std::vector<std::span<const std::string_view>> singleTermSlots(
      std::span<const std::string_view> terms) {
    std::vector<std::span<const std::string_view>> slots;
    slots.reserve(terms.size());
    for (const auto& term : terms) slots.emplace_back(&term, 1);
    return slots;
  }

  // Label connected sets of slots that share terms with their smallest slot
  // ordinal. Slots with no overlap get -1. False means there are no groups.
  static bool computeOverlapClasses(std::span<const std::span<const std::string_view>> slots,
                                    std::span<int32_t> classes);

  // A phrase needs every term: one provably absent term empties the segment.
  MatchState mayMatch(const CatalogSummaryView& view) const override {
    MatchState state;
    const auto* record = proof::requireField(view, field, state);
    const auto* bounds = record && !terms.empty() ? proof::dictionary(view, *record, state) : nullptr;
    if (state == MatchState::EMPTY) return state;
    if (anchors.any() && record) {
      const auto* ends = record->valueEnds();
      if (!ends) {
        view.prove("value ends absent");
        return MatchState::EMPTY;
      }
      if (anchors.whole() && slop == 0 && !record->endValueRanks()) {
        int32_t width = anchors.end - anchors.start;
        if (width < ends->bounds.min || width > ends->bounds.max) {
          view.prove("value end bounds disjoint");
          return MatchState::EMPTY;
        }
      }
    }
    if (slotTerms.empty()) {
      for (std::string_view term : terms) {
        if (proof::termMatch(view, field, term, bounds) == MatchState::EMPTY) return MatchState::EMPTY;
      }
    } else {
      // A slot is empty only when every one of its terms is.
      for (auto slot : slotTerms) {
        bool absent = std::ranges::all_of(slot, [&](std::string_view term) {
          return proof::termMatch(view, field, term, bounds) == MatchState::EMPTY;
        });
        if (absent) return MatchState::EMPTY;
      }
    }
    if (record && !FieldType::hasPositions(record->flags)) {
      if (!storedSource) {
        view.prove("phrase positions absent");
        return MatchState::EMPTY;
      }
      if (auto resource = view.record(storedSource->resource); resource && *resource == nullptr) {
        view.prove("stored source absent");
        return MatchState::EMPTY;
      }
    }
    return MatchState::UNKNOWN;
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    unused(ctx);
    out.appendString(field);
    out.appendSize(2 * terms.size() + anchors.any());
    for (std::string_view term : terms) out.appendTerm(term);
    out.appendSize(positions.size());
    for (int32_t position : positions) out.appendInt32(position);
    out.appendInt32(slop);
    out.appendSize(slotTerms.size());
    for (auto slot : slotTerms) {
      out.appendSize(slot.size());
      for (std::string_view term : slot) out.appendTerm(term);
    }
    out.appendInt32(storedSource.has_value());
    if (storedSource) {
      out.appendString(storedSource->field);
      out.appendString(storedSource->resource);
      out.appendString(storedSource->type.analyzer_->canonical);
      out.appendInt32((int32_t)storedSource->type.longTerms);
    }
    if (anchors.any()) {
      out.appendInt32(anchors.start);
      out.appendInt32(anchors.end);
      out.appendString(endColumn);
    }
    return FilterKeyScope::SEGMENT_STABLE;
  }

  void validateLogicalImpl(PlanningContext& context, float multiplier) const override {
    if (anchors.any()) context.topReader.requireValueEnds(field);
    Query::validateLogicalImpl(context, multiplier);
    if (storedSource) storedSource->conjunction.validateLogical(context, multiplier);
  }

  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;

  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;

  bool canUseCommonGrams() const {
    return terms.size() >= 2 && slop == 0 && !anchors.any()
        && (terms.size() != 2 || (positions[0] == 0 && positions[1] == 1))
        && std::ranges::all_of(slotTerms, [](auto slot) { return slot.size() == 1; });
  }

  bool maySelectCachedPhraseStreams(const PlanningContext& planning) const {
    return planning.topReader.hasCachedBaseImages() && planning.commonGrams && !storedSource && canUseCommonGrams();
  }

  class Weight final : public Query::Weight {
    PhraseQuery& query;
    CachedFieldInfo* cachedFieldInfo;
    PositionalSlots words;
    PositionalCover cover;
    Query::Weight* storedWeight = nullptr;
    google::protobuf::Arena* arena = nullptr;
    bool omitPositions = false;
    SegmentSet commonGramSegments = SegmentSet::empty();
    TermQuery::Weight* commonGramWeight = nullptr;

    Query::Scorer* buildMarkedScorer(MemPool& pool, IndexReader::Segment& segment,
                                     const EstimateMemo& estimate);

    // Multi-term mode only: the indexed terms of each slot (terms absent from
    // every segment dropped). The default slots then use union cursors.
    struct SlotTerm {
      std::string_view term;
      CachedTermInfo* info;
    };
    std::span<std::span<SlotTerm>> slotTermInfos;
    // Sloppy multi-term mode only: per query slot, the smallest slot whose
    // term set it shares a term with, transitively, or -1 when it shares none.
    std::span<int32_t> overlapClass;
    Similarity::BM25Scorer* simScorer = nullptr;
    Similarity::BM25Scorer* normFreeScorer = nullptr;  // segments without norms

    friend class PhraseQuery;
    void bindCommonGrams(bool selectStreams);

    CachedTermInfo* wordFacts(size_t slot) const {
      return words.facts.empty() ? slotTermInfos[slot][0].info : words.facts[slot];
    }

    const PositionalSlots& slotsFor(size_t segment) const {
      return cover.slotsFor(words, segment);
    }

    const DecodedFieldRecord* record(const IndexReader::Segment& segment) const {
      return cachedFieldInfo ? cachedFieldInfo->segInfos.at(segment.ord) : nullptr;
    }

    Query::ScorerSupplier* storedSupplier(MemPool& targetPool, IndexReader::Segment& segment,
                                          Query::SupplierExecutionMode executionMode);

    int64_t slotDocFreq(const PositionalSlots& slots, size_t slot, IndexReader::Segment& segment) const {
      return slots.facts.empty() ? slotState(slot, segment).docFreq : slots.facts[slot]->docFreq(segment.ord);
    }

    // A multi-term slot's stats in one segment, summed over its terms. The
    // docFreq is clamped to maxDoc, which the union cannot exceed. Only
    // docFreq and totalTermFreq are filled; docFreq == 0 means the slot has
    // no term in the segment.
    TermsEnum::PostingsState slotState(
        size_t slot, IndexReader::Segment& segment) const {
      TermsEnum::PostingsState state;
      int64_t docFreq = 0;
      for (const auto& [term, termInfo] : slotTermInfos[slot]) {
        const auto* termState = termInfo->statsState((size_t)segment.ord);
        if (termState == nullptr) continue;
        docFreq += termState->docFreq;
        state.totalTermFreq += termState->totalTermFreq;
      }
      state.docFreq = (int32_t) std::min(docFreq, (int64_t) segment.maxDoc());
      return state;
    }

    EstimateCalculation estimateScorer(
        IndexReader::Segment& segment, const PositionalSlots& slots, bool disableSort,
        bool disableRepeatDedup) const {
      if (&slots == &PositionalCover::absent) return {};
      const auto* info = record(segment);
      if (!info || !FieldType::hasPositions(info->flags) || (query.anchors.any() && !info->valueEnds())) return {};
      if (query.terms.empty()) {
        return {.nonempty = true, .querySlotSources = {}, .conjunctionOrder = {},
                .slotOrder = {}, .slotGroup = {}, .groupSlots = {},
                .approximationCost = info->docsWithField, .matchCost = 1.0f};
      }
      std::vector<const TermsEnum::PostingsState*> states;
      states.reserve(slots.keys.size());
      if (!slots.facts.empty()) {
        for (const auto* termInfo : slots.facts) {
          states.push_back(termInfo->statsState((size_t)segment.ord));
        }
        return PhraseQuery::estimate(
            states, slots, query.getSlop(),
            disableSort, disableRepeatDedup);
      }
      std::vector<TermsEnum::PostingsState> summed;
      std::vector<uint8_t> multiSlots;
      summed.reserve(slotTermInfos.size());
      for (size_t i = 0; i < slotTermInfos.size(); i++) {
        summed.push_back(slotState(i, segment));
        multiSlots.push_back(query.getSlotTerms()[i].size() > 1 ? 1 : 0);
      }
      for (const auto& state : summed) {
        states.push_back(state.docFreq > 0 ? &state : nullptr);
      }
      return PhraseQuery::estimate(
          states, slots, query.getSlop(),
          disableSort, disableRepeatDedup, multiSlots);
    }

#ifndef NDEBUG
    template<class DocsT, class PosT>
    void assertConstructionMatchesEstimate(
        IndexReader::Segment& segment, const PositionalSlots& slots, const EstimateMemo& estimate,
        std::span<DocsT*> querySlotEnums,
        std::span<DocsT*> slotEnums,
        std::span<const int32_t> positions,
        std::span<const int32_t> ordinals,
        std::span<DocsT*> conjunctionEnums,
        std::span<const int32_t> slotGroup,
        std::span<RepeatGroupOver<DocsT, PosT>> groups) const {
      assert(estimate.nonempty);
      assert(querySlotEnums.size() == estimate.querySlotSources.size());
      for (size_t i = 0; i < querySlotEnums.size(); i++) {
        int32_t source = estimate.querySlotSources[i];
        assert(querySlotEnums[i] == querySlotEnums[(size_t) source]);
      }
      assert(conjunctionEnums.size() == estimate.conjunctionOrder.size());
      for (size_t i = 0; i < conjunctionEnums.size(); i++) {
        int32_t ordinal = estimate.conjunctionOrder[i];
        assert(conjunctionEnums[i] == querySlotEnums[(size_t) ordinal]);
      }
      assert(conjunctionEnums[0]->numDocs() == estimate.approximationCost);
      assert(slotEnums.size() == estimate.slotOrder.size());
      for (size_t i = 0; i < slotEnums.size(); i++) {
        int32_t ordinal = estimate.slotOrder[i];
        int32_t source = estimate.querySlotSources[(size_t) ordinal];
        TermsEnum::PostingsState state = !slots.facts.empty()
            ? *slots.facts[(size_t) source]->statsState((size_t)segment.ord)
            : slotState((size_t) source, segment);
        assert(slotEnums[i] == querySlotEnums[(size_t) ordinal]);
        assert(slotEnums[i]->numDocs() == state.docFreq);
        assert(slotEnums[i]->totalTermFreq()
               == state.totalTermFreq);
        assert(positions[i] == slots.positions[(size_t) ordinal]);
        assert(ordinals[i] == ordinal);
      }
      assert(std::equal(slotGroup.begin(), slotGroup.end(),
                        estimate.slotGroup.begin(),
                        estimate.slotGroup.end()));
      assert(groups.size() == estimate.groupSlots.size());
      for (size_t i = 0; i < groups.size(); i++) {
        std::span<const int32_t> expected = estimate.groupSlots[i].slots;
        assert(groups[i].docsEnum == slotEnums[(size_t) expected[0]]);
        assert(groups[i].slots.size() == expected.size());
        assert(std::equal(groups[i].slots.begin(), groups[i].slots.end(),
                          expected.begin(), expected.end()));
      }
    }
#endif

  public:
    // A stored cover makes this a candidate for an extra ranking filter.
    // A cold word-only filter is cheap only when its entire positional input
    // fits the caller's small work budget.
    bool cheapMembership(IndexReader::Segment& segment, int64_t positionsBudget) const {
      size_t ord = (size_t)segment.ord;
      bool residentOnly = inputFlags & TERM_STATS_ONLY;
      if (commonGramSegments.test(ord)) return !residentOnly || !commonGramWeight || commonGramWeight->docsReady(ord);
      auto& slots = slotsFor(ord);
      bool paired = &slots != &words;
      if (paired && !residentOnly) return true;
      for (auto* word : slots.facts) {
        const auto* facts = word->statsState(ord);
        if (!facts) return true;
        if (residentOnly
            && (word->available(ord) & (TERM_DOCS | TERM_POSITIONS)) != (TERM_DOCS | TERM_POSITIONS)) return false;
        if (!paired) {
          if (facts->totalTermFreq > positionsBudget) return false;
          positionsBudget -= facts->totalTermFreq;
        }
      }
      return true;
    }

    // What the constructor binds. STATS leaves out slots of several terms, SLOT_STATS has them too.
    enum class Reads { ALL, STATS, SLOT_STATS };

    Weight(Query::Context& context, PhraseQuery& query, int32_t flags, float multiplier, Reads reads = Reads::ALL)
        : Query::Weight(context, query, flags), query(query), words{{}, query.terms, query.positions} {
      bool statsOnly = reads != Reads::ALL;
      bool needScores = (flags & NEED_SCORES) != 0;
      if (!needScores) traits |= IS_CONSTANT_SCORING;
      // Only exact phrases prune on impacts, which is what an exact count
      // composed with a separate ranking pass gains.
      if (needScores && query.getSlop() == 0 && !query.hasMultiTermSlots()) {
        traits |= CAN_COMPOSE_EXACT_COUNT_TOPK;
      }
      cachedFieldInfo = context.getCachedFieldInfo(query.getField());
      if (cachedFieldInfo == nullptr) return;
      if (query.anchors.any()) {
        arena = &context.arena();
        omitPositions = query.singletonPlan(cachedFieldInfo->segInfos);
        if (query.terms.empty()) {
          traits |= IS_CONSTANT_SCORING;
          return;
        }
      }

      Similarity similarity(cachedFieldInfo->bm25);
      double idf = 0.0;
      if (query.hasMultiTermSlots() && reads != Reads::STATS) {
        // Each slot weighs as one term whose docFreq is the sum of its
        // terms' (capped at the field's doc count), so expanding a prefix
        // to more terms does not inflate the phrase's IDF.
        auto slots = query.getSlotTerms();
        slotTermInfos = context.pool.make_span<std::span<SlotTerm>>(slots.size());
        // A slot can have many terms. Once every slot has one, their lists are read together.
        TermReadUse::Uses streams;
        bool together = !statsOnly && cachedFieldInfo->staged();
        uint8_t lists = TERM_DOCS | TERM_POSITIONS | (needScores ? FIELD_NORMS : 0);
        for (size_t i = 0; i < slots.size(); i++) {
          auto infos = context.pool.make_span<SlotTerm>(slots[i].size());
          size_t found = 0;
          Similarity::TermStats slotStats = {};
          for (std::string_view term : slots[i]) {
            CachedTermInfo* info = context.getCachedTerminfo(*cachedFieldInfo, term,
                TERM_STATS | (statsOnly || together ? 0 : lists));
            if (info == nullptr) continue;
            if (together) addStreamUse(streams, {cachedFieldInfo, info, term, nullptr, lists});
            infos[found++] = {term, info};
            slotStats.docFreq += info->termStats.docFreq;
            slotStats.totalTermFreq += info->termStats.totalTermFreq;
          }
          if (found == 0) {
            cachedFieldInfo = nullptr;
            return;
          }
          slotTermInfos[i] = infos.first(found);
          slotStats.docFreq = std::min(
              slotStats.docFreq, cachedFieldInfo->fieldStats.docsWithField);
          idf += similarity.idf(cachedFieldInfo->fieldStats, slotStats);
        }
        if (!streams.empty()) context.bindSelectedStreams(query, streams);
        if (query.getSlop() > 0) {
          auto classes = context.pool.make_span<int32_t>(slots.size());
          if (computeOverlapClasses(slots, classes)) overlapClass = classes;
        }
        if (needScores) {
          simScorer = context.pool.make<Similarity::BM25Scorer>(
              similarity.getScorer(multiplier, cachedFieldInfo->fieldStats, (float) idf));
          if (cachedFieldInfo->segInfos.hasNormFreeText()) {
            normFreeScorer = context.pool.make<Similarity::BM25Scorer>(
                similarity.getNormFreeScorer(multiplier, (float) idf));
          }
        }
        return;
      }

      // With membership overlays, a term no segment can hold empties the phrase: ask for all of them
      // before the statistics lookups, which seek the others in each segment.
      // Not for multi-term slots (above): there a term is one of several.
      if (!(flags & TERM_STATS_ONLY)) for (std::string_view term : query.getTerms()) {
        if (context.termAbsentEverywhere(*cachedFieldInfo, term)) {
          cachedFieldInfo = nullptr;
          return;
        }
      }

      auto facts = context.pool.make_span<CachedTermInfo*>(query.getTerms().size());
      words.facts = facts;
      uint8_t products = statsOnly ? (uint8_t)TERM_STATS
          : TERM_STATS | TERM_DOCS | (omitPositions ? 0 : TERM_POSITIONS) | (needScores ? FIELD_NORMS : 0);
      for (size_t i = 0; i < facts.size(); i++) {
        facts[i] = context.getDeferredTermInfo(query, *cachedFieldInfo, query.getTerms()[i], products);
        if (facts[i] == nullptr) {
          cachedFieldInfo = nullptr;
          return;
        }
        idf += similarity.idf(cachedFieldInfo->fieldStats, facts[i]->termStats);
      }
      if (query.storedSource) {
        storedWeight = context.buildChildWeight(query, query.storedSource->conjunction, flags, multiplier);
        assert(!storedWeight->needsPrepare());
        arena = &context.arena();
      }
      if (needScores) {
        simScorer = context.pool.make<Similarity::BM25Scorer>(
            similarity.getScorer(multiplier, cachedFieldInfo->fieldStats, (float) idf));
        if (cachedFieldInfo->segInfos.hasNormFreeText()) {
          normFreeScorer = context.pool.make<Similarity::BM25Scorer>(
              similarity.getNormFreeScorer(multiplier, (float) idf));
        }
      }
    }

    std::vector<int32_t> querySlotSourcesForTests(
        IndexReader::Segment& segment, bool disableSort = false,
        bool disableRepeatDedup = false) const {
      return estimateScorer(
          segment, slotsFor((size_t)segment.ord), disableSort, disableRepeatDedup).querySlotSources;
    }

    std::vector<int32_t> conjunctionOrderForTests(
        IndexReader::Segment& segment, bool disableSort = false,
        bool disableRepeatDedup = false) const {
      return estimateScorer(
          segment, slotsFor((size_t)segment.ord), disableSort, disableRepeatDedup).conjunctionOrder;
    }

    Query::Scorer* buildScorer(
        MemPool& targetPool, IndexReader::Segment& segment,
        const PositionalSlots& slots, const EstimateMemo& estimate) {
      if (!estimate.nonempty) return nullptr;
      if (query.anchors.any()) return buildMarkedScorer(targetPool, segment, estimate);
      cover.noteUse((size_t)segment.ord);
      return buildPositionalScorer(targetPool, segment, slots, estimate);
    }

    // Typed text needs verification, exact match frequency, and the same
    // candidate bounds and sample blocks as the positional phrase.
    AnyScorer* createWordScorer(MemPool& targetPool, IndexReader::Segment& segment) {
      assert(!query.anchors.any());
      if (provenEmpty(segment)) return nullptr;
      auto estimate = estimateScorer(segment, words, ScorerControls::disableSortForTests,
                                     ScorerControls::disableRepeatDedupForTests);
      if (!estimate.nonempty) return nullptr;
      return buildPositionalScorer(targetPool, segment, words, *memoizeEstimate(targetPool, estimate));
    }

  private:
    AnyScorer* buildPositionalScorer(MemPool& targetPool, IndexReader::Segment& segment,
                                    const PositionalSlots& slots, const EstimateMemo& estimate) {
      if (!slots.facts.empty()) {
        return assembleScorer<DocsPosEnum, PosEnum>(
            targetPool, segment, slots, estimate,
            [&](int32_t slot) -> std::pair<DocsPosEnum*, PosEnum*> {
              DocsPosEnum* docsEnum = slots.facts[(size_t) slot]
                  ->useDocsEnum<DocsEnumTier::POSITIONS>(targetPool, segment);
              assert(docsEnum != nullptr);
              if (docsEnum == nullptr) return {nullptr, nullptr};
              return {docsEnum, targetPool.make<PosEnum>(*docsEnum)};
            });
      }
      return assembleScorer<UnionDocsPosEnum, UnionPosEnum>(
          targetPool, segment, slots, estimate,
          [&](int32_t slot) -> std::pair<UnionDocsPosEnum*, UnionPosEnum*> {
            auto subPos = targetPool.make_span<PosEnum*>(slotTermInfos[(size_t)slot].size());
            size_t count = 0;
            auto* docs = openUnionSlot(targetPool, segment, slot, [&](std::string_view, DocsPosEnum& term) {
              subPos[count++] = targetPool.make<PosEnum>(term);
            });
            if (!docs) return {nullptr, nullptr};
            return {docs, targetPool.make<UnionPosEnum>(targetPool, *docs, subPos.first(count))};
          });
    }

    template<class AddTerm>
    UnionDocsPosEnum* openUnionSlot(MemPool& pool, IndexReader::Segment& segment, int32_t slot, AddTerm addTerm) {
      auto infos = slotTermInfos[(size_t)slot];
      auto subs = pool.make_span<DocsPosEnum*>(infos.size());
      size_t count = 0;
      for (const auto& [term, info] : infos) {
        auto* docs = info->useDocsEnum<DocsEnumTier::POSITIONS>(pool, segment);
        if (!docs) continue;
        subs[count++] = docs;
        addTerm(term, *docs);
      }
      assert(count > 0);
      if (!count) return nullptr;
      auto stats = slotState((size_t)slot, segment);
      return pool.make<UnionDocsPosEnum>(pool, subs.first(count), stats.docFreq, stats.totalTermFreq);
    }

    // Wires per-slot cursors into a scorer per the estimate. openSlot(slot)
    // returns the docs and positions cursors of one source slot.
    template<class DocsT, class PosT, class OpenSlot>
    AnyScorer* assembleScorer(
        MemPool& targetPool, IndexReader::Segment& segment,
        const PositionalSlots& slots, const EstimateMemo& estimate, OpenSlot&& openSlot) {
      auto* fieldInfo = cachedFieldInfo->segInfos.at(segment.ord);
      assert(fieldInfo != nullptr);
      size_t slotCount = slots.positions.size();

      auto querySlotEnums = targetPool.make_span<DocsT*>(slotCount);
      auto querySlotPosEnums = targetPool.make_span<PosT*>(slotCount);
      for (int32_t i = 0; i < (int32_t) slotCount; i++) {
        int32_t source = estimate.querySlotSources[(size_t) i];
        if (source != i) {
          querySlotEnums[(size_t) i] = querySlotEnums[(size_t) source];
          querySlotPosEnums[(size_t) i] =
              querySlotPosEnums[(size_t) source];
          continue;
        }
        auto [docsEnum, posEnum] = openSlot(i);
        if (docsEnum == nullptr) return nullptr;
        querySlotEnums[(size_t) i] = docsEnum;
        querySlotPosEnums[(size_t) i] = posEnum;
      }

      auto conjunctionEnums = targetPool.make_span<DocsT*>(
          estimate.conjunctionOrder.size());
      auto conjunctionPosEnums = targetPool.make_span<PosT*>(
          estimate.conjunctionOrder.size());
      for (size_t i = 0; i < estimate.conjunctionOrder.size(); i++) {
        int32_t ordinal = estimate.conjunctionOrder[i];
        conjunctionEnums[i] = querySlotEnums[(size_t) ordinal];
        conjunctionPosEnums[i] = querySlotPosEnums[(size_t) ordinal];
      }

      auto slotEnums = targetPool.make_span<DocsT*>(
          estimate.slotOrder.size());
      auto slotPosEnums = targetPool.make_span<PosT*>(
          estimate.slotOrder.size());
      auto positions = targetPool.make_span<int32_t>(
          estimate.slotOrder.size());
      auto ordinals = targetPool.make_span<int32_t>(
          estimate.slotOrder.size());
      for (size_t k = 0; k < estimate.slotOrder.size(); k++) {
        int32_t ord = estimate.slotOrder[k];
        slotEnums[k] = querySlotEnums[(size_t) ord];
        slotPosEnums[k] = querySlotPosEnums[(size_t) ord];
        positions[k] = slots.positions[(size_t) ord];
        ordinals[k] = ord;
      }

      std::span<const int32_t> slotGroup = estimate.slotGroup;
      auto groups = targetPool.make_span<RepeatGroupOver<DocsT, PosT>>(
          estimate.groupSlots.size());
      for (size_t g = 0; g < estimate.groupSlots.size(); g++) {
        std::span<const int32_t> groupSlots =
            estimate.groupSlots[g].slots;
        groups[g].docsEnum = slotEnums[(size_t) groupSlots[0]];
        groups[g].posEnum = slotPosEnums[(size_t) groupSlots[0]];
        groups[g].slots = groupSlots;
      }

#ifndef NDEBUG
      assertConstructionMatchesEstimate<DocsT, PosT>(
          segment, slots, estimate, querySlotEnums, slotEnums, positions, ordinals,
          conjunctionEnums, slotGroup, groups);
#endif

      bool needScores = (inputFlags & NEED_SCORES) != 0;
      bool normFree = CachedFieldInfo::normFree(*fieldInfo);
#ifndef NDEBUG
      if (needScores && !normFree) {
        cachedFieldInfo->assertNormsReady((size_t)segment.ord);
      }
#endif
      NormsReader* normsReader = needScores && !normFree
          ? targetPool.make<NormsReader>(segment.postingsReader(), *fieldInfo)
          : nullptr;
      Similarity::BM25Scorer* segmentScorer = normFree ? normFreeScorer : simScorer;
      assert(!needScores || segmentScorer != nullptr);

      // Impacts are per term; a union slot has none, so a multi-term phrase
      // runs without block-max pruning (the doc-level freq bound remains).
      std::span<ImpactsIndex> impacts;
      std::span<int32_t> impactMultiplicities;
      if constexpr (std::is_same_v<DocsT, DocsPosEnum>) {
      if (needScores && segmentScorer != nullptr) {
        auto built = targetPool.make_span<ImpactsIndex>(conjunctionEnums.size());
        auto multiplicities = targetPool.make_span<int32_t>(conjunctionEnums.size());
        bool allBuilt = true;
        for (size_t i = 0; i < conjunctionEnums.size(); i++) {
          DocsPosEnum* docsEnum = conjunctionEnums[i];
          int32_t multiplicity = 0;
          for (DocsPosEnum* slotEnum : slotEnums) {
            if (slotEnum == docsEnum) multiplicity++;
          }
          multiplicities[i] = multiplicity;
          built[i].build(targetPool, *docsEnum, *segmentScorer, 1.0f, true);
          allBuilt &= !built[i].empty();
        }
        impactMultiplicities = multiplicities;
        if (allBuilt) impacts = built;
      }
      }

      using Exact = PhraseScorer<ExactMatcher, DocsT, PosT>;
      using Sloppy = PhraseScorer<SloppyMatcher, DocsT, PosT>;
      if (query.getSlop() > 0) {
        // Overlap classes, renumbered densely and mapped to slot order.
        std::span<int32_t> overlapGroup;
        std::span<std::span<int32_t>> overlaps;
        if (!overlapClass.empty()) {
          size_t slotsInOrder = estimate.slotOrder.size();
          overlapGroup = targetPool.make_span<int32_t>(slotsInOrder);
          std::vector<std::vector<int32_t>> byClass(slotsInOrder);
          for (size_t k = 0; k < slotsInOrder; k++) {
            int32_t cls = overlapClass[(size_t) estimate.slotOrder[k]];
            if (cls >= 0) byClass[(size_t) cls].push_back((int32_t) k);
          }
          std::fill(overlapGroup.begin(), overlapGroup.end(), -1);
          size_t groupCount = (size_t) std::ranges::count_if(
              byClass, [](const auto& members) { return !members.empty(); });
          overlaps = targetPool.make_span<std::span<int32_t>>(groupCount);
          size_t next = 0;
          for (auto& members : byClass) {
            if (members.empty()) continue;
            for (int32_t k : members) overlapGroup[(size_t) k] = (int32_t) next;
            overlaps[next++] = targetPool.copy_span(std::span<int32_t>(members));
          }
        }
        return targetPool.make<Sloppy>(
            targetPool, slotEnums, slotPosEnums, positions, ordinals,
            conjunctionEnums, conjunctionPosEnums, normsReader,
            segmentScorer, impacts, impactMultiplicities, slotGroup, groups,
            estimate.approximationCost, estimate.matchCost, query.getSlop(),
            (inputFlags & EXCLUSION_WINDOW_FILL) != 0, overlapGroup, overlaps);
      }
      return targetPool.make<Exact>(
          targetPool, slotEnums, slotPosEnums, positions, ordinals,
          conjunctionEnums, conjunctionPosEnums, normsReader,
          segmentScorer, impacts, impactMultiplicities, slotGroup, groups,
          estimate.approximationCost, estimate.matchCost, 0,
          (inputFlags & EXCLUSION_WINDOW_FILL) != 0);
    }

  public:
    class Supplier final : public Query::ScorerSupplier {
      enum class ScorerArm : uint8_t {
        EMPTY,
        PULL,
        WINDOW_FILL,
      };

      PhraseQuery::Weight& weight;
      IndexReader::Segment& segment;
      const PositionalSlots& slots;
      std::array<EstimateMemo*, 4> estimateMemos{};

      template<class EstimateType>
      ScorerArm selectArm(
          const EstimateType& estimate,
          const Query::PlanContext& planContext) const {
        if (!estimate.nonempty) return ScorerArm::EMPTY;
        if ((weight.inputFlags & EXCLUSION_WINDOW_FILL) != 0
            && estimateSupportsWindowFill(
                estimate.approximationCost, estimate.matchCost,
                planContext.demand.candidates)) {
          return ScorerArm::WINDOW_FILL;
        }
        return ScorerArm::PULL;
      }

      static Query::ScorerShape shapeFor(ScorerArm arm) {
        return {
          .matchState = arm == ScorerArm::EMPTY
              ? Query::MatchState::EMPTY
              : Query::MatchState::NONEMPTY,
          .directKind = Query::DirectScorerKind::OTHER,
          .reportedTwoPhase = Query::ReportedTwoPhase::YES,
          .windowFillClause = arm == ScorerArm::WINDOW_FILL
              ? Query::ClauseShape::DIRECT
              : Query::ClauseShape::NONE,
          .termDisjunctionClause = Query::ClauseShape::NONE,
          .termConjunctionClause = Query::ClauseShape::NONE,
          .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
          .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
          .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
        };
      }

      const EstimateMemo& estimateMemo(
          MemPool& planPool, const Query::PlanContext& planContext) {
        size_t key = (planContext.phraseDisableSortForTests ? 2u : 0u)
            | (planContext.phraseDisableRepeatDedupForTests ? 1u : 0u);
        EstimateMemo*& memo = estimateMemos[key];
        if (memo == nullptr) {
          EstimateCalculation estimate = weight.estimateScorer(
              segment, slots, planContext.phraseDisableSortForTests,
              planContext.phraseDisableRepeatDedupForTests);
          memo = memoizeEstimate(planPool, estimate);
        }
        return *memo;
      }

      class Plan final : public Query::ScorerPlan {
        Supplier& supplier;
        const EstimateMemo& estimate;
        ScorerArm arm;

      protected:
        Query::Scorer* buildScorer(MemPool& targetPool) override {
          if (arm == ScorerArm::EMPTY) return nullptr;
          Query::Scorer* scorer = supplier.weight.buildScorer(
              targetPool, supplier.segment, supplier.slots, estimate);
          assert(scorer != nullptr);
          return scorer;
        }

      public:
        Plan(Supplier& supplier, const Query::PlanContext& planContext,
             const Query::ScorerShape& shape, int64_t cost,
             const EstimateMemo& estimate, ScorerArm arm)
          : Query::ScorerPlan(
                planContext, shape, cost),
            supplier(supplier), estimate(estimate), arm(arm) {}
      };

    public:
      BulkPlan planBulk(
          BulkUse use, const BulkScorerContext& bulkContext) override {
        BulkPlan plan = Query::ScorerSupplier::planBulk(use, bulkContext);
        if (use == BulkUse::EXACT_CANDIDATE_SCORING
            && weight.needsScores() && weight.query.getSlop() == 0) {
          plan.rankingScoresExact = BulkAnswer::YES;
        }
        return plan;
      }

      Supplier(PhraseQuery::Weight& weight, IndexReader::Segment& segment, const PositionalSlots& slots)
          : weight(weight), segment(segment), slots(slots) {}

      int64_t cost() override {
        if (weight.cachedFieldInfo == nullptr) return 0;
        if (weight.query.terms.empty()) {
          auto* info = weight.record(segment);
          return info && info->valueEnds() ? info->docsWithField : 0;
        }
        int64_t minCost = -1;
        for (size_t i = 0; i < slots.positions.size(); i++) {
          int64_t c = weight.slotDocFreq(slots, i, segment);
          if (c == 0) return 0;
          if (minCost < 0 || c < minCost) minCost = c;
        }
        return minCost < 0 ? 0 : minCost;
      }

      // A two-phase conjunction flattens the phrase into its estimate's
      // conjunction terms.
      void approximationCosts(
          MemPool& planPool, const Query::PlanContext& context,
          boost::container::small_vector_base<int64_t>& out) override {
        const EstimateMemo& estimate = estimateMemo(planPool, context);
        if (!estimate.nonempty || weight.query.terms.empty() || context.disableBooleanTwoPhaseForTests) {
          out.push_back(cost());
          return;
        }
        for (int32_t ordinal : estimate.conjunctionOrder) {
          int32_t source = estimate.querySlotSources[(size_t)ordinal];
          out.push_back(weight.slotDocFreq(slots, (size_t)source, segment));
        }
      }

      Query::ScorerShape describeScorer(
          const Query::PlanContext& buildContext) const override {
        if (buildContext.phraseDisableShapesForTests) return {};
        EstimateCalculation estimate = weight.estimateScorer(
            segment, slots, buildContext.phraseDisableSortForTests,
            buildContext.phraseDisableRepeatDedupForTests);
        return shapeFor(selectArm(estimate, buildContext));
      }

      Query::UnresolvedSupplierCause unresolvedScorerCause(
          const Query::PlanContext& buildContext) const override {
        return buildContext.phraseDisableShapesForTests
            ? Query::UnresolvedSupplierCause::PHRASE
            : Query::UnresolvedSupplierCause::NONE;
      }

      Query::ScorerPlan* resolve(
          MemPool& planPool,
          const Query::PlanContext& planContext) override {
        const EstimateMemo& estimate = estimateMemo(planPool, planContext);
        ScorerArm arm = selectArm(estimate, planContext);
        return planPool.make<Plan>(
            *this, planContext, shapeFor(arm), cost(),
            estimate, arm);
      }

      Query::PlanContext makePlanContext(
          const Query::Demand& demand) const override {
        Query::PlanContext context = scorerBuildContext(demand.candidates);
        context.demand = demand;
        return context;
      }

    };

    CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
      if (commonGramSegments.test((size_t)segment.ord)) {
        auto count = commonGramWeight ? commonGramWeight->countShortcut(segment, domain)
                                      : CountShortcut{0, CountHow::METADATA};
        if (count.how == CountHow::METADATA) cover.noteUse((size_t)segment.ord);
        return count;
      }
      const auto& slots = slotsFor((size_t)segment.ord);
      if (&slots == &PositionalCover::absent) {
        cover.noteUse((size_t)segment.ord);
        return {0, CountHow::METADATA};
      }
      const auto* info = record(segment);
      if (!info || (!FieldType::hasPositions(info->flags) && !storedWeight)) {
        return {0, CountHow::METADATA};
      }
      int64_t ceiling = query.terms.empty() ? info->docsWithField : segment.maxDoc();
      for (size_t i = 0; i < slots.positions.size(); i++) {
        ceiling = std::min(ceiling, slotDocFreq(slots, i, segment));
      }
      return countBound(segment, domain, ceiling);
    }

    Query::ScorerSupplier* scorerSupplierImpl(
        MemPool& targetPool, IndexReader::Segment& segment,
        Query::SupplierExecutionMode executionMode) override {
      if (commonGramSegments.test((size_t)segment.ord)) {
        cover.noteUse((size_t)segment.ord);
        return commonGramWeight ? commonGramWeight->scorerSupplier(targetPool, segment, executionMode) : nullptr;
      }
      const auto* info = record(segment);
      if (info && !FieldType::hasPositions(info->flags)) {
        return storedWeight ? storedSupplier(targetPool, segment, executionMode) : nullptr;
      }
      const auto& slots = slotsFor((size_t)segment.ord);
      if (&slots == &PositionalCover::absent) {
        cover.noteUse((size_t)segment.ord);
        return nullptr;
      }
      return targetPool.make<Supplier>(*this, segment, slots);
    }

    // Slots with several terms sum their postings states per supplier.
    bool canShareSegment(IndexReader::Segment&) const noexcept override {
      return slotTermInfos.empty() && !storedWeight && !query.anchors.any();
    }

    Query::Scorer* createScorerImpl(
        MemPool& targetPool, IndexReader::Segment& segment) override {
      auto* supplier = scorerSupplier(targetPool, segment);
      if (!supplier) return nullptr;
      auto demand = Query::Demand::fromLeadCost(std::numeric_limits<int64_t>::max());
      return supplier->resolve(targetPool, supplier->makePlanContext(demand))->build(targetPool);
    }

    static Query::PlanContext scorerBuildContext(int64_t leadCost) {
      Query::PlanContext planContext =
          Query::PlanContext::fromLeadCost(leadCost);
      planContext.phraseDisableSortForTests =
          ScorerControls::disableSortForTests;
      planContext.phraseDisableRepeatDedupForTests =
          ScorerControls::disableRepeatDedupForTests;
      planContext.phraseDisableShapesForTests =
          PhraseQuery::disableShapesForTests;
      return planContext;
    }
  };

  Weight* createWeight(Context& context, int32_t flags, float multiplier = 1.0f) override;
  Weight* createPositionalWeight(Context& context, int32_t flags, float multiplier = 1.0f);
  // The same weight, with its lists added to `streams`. The caller binds them before it is used.
  Weight* preparePositionalWeight(Context& context, TermReadUse::Uses& streams);

  class ExactMatcher {
    int32_t pos = -1;
    int32_t freq = 0;
    bool freqComplete = true;
    int32_t largestPossiblePos = 0;

    template<class S>
    int32_t doNextPosition(S& scorer, int32_t target) {
      std::span posEnums(scorer.slotPosEnums);  // Local copy: keeps the data pointer out of the scorer in this loop.
      std::span<const int32_t> positions(scorer.positions);
      outer:
      for (;;) {
        if (target > largestPossiblePos) {
          pos = PostingsReader::END;
          return PostingsReader::END;
        }

        for (size_t j = 1; j < posEnums.size(); j++) {
          int32_t adjustedTarget = target + positions[j];
          int32_t p = posEnums[j]->advancePosition((int32_t) adjustedTarget);
          assert(p >= adjustedTarget);
          if (p > adjustedTarget) {
            target = p - positions[j];
            if (target > largestPossiblePos) {
              pos = PostingsReader::END;
              return PostingsReader::END;
            }
            adjustedTarget = target + positions[0];
            p = posEnums[0]->advancePosition(adjustedTarget);
            target = p - positions[0];
            goto outer;
          }
        }
        pos = target;
        freq++;
        return pos;
      }
    }

    template<class S>
    int32_t doNextPositionRepeats(S& scorer, int32_t target) {
      std::span posEnums(scorer.slotPosEnums);  // Local copy: keeps the data pointer out of the scorer in this loop.
      std::span<const int32_t> positions(scorer.positions);
      outer:
      for (;;) {
        if (target > largestPossiblePos) {
          pos = PostingsReader::END;
          return PostingsReader::END;
        }

        for (size_t j = 1; j < posEnums.size(); j++) {
          int32_t adjustedTarget = target + positions[j];
          int32_t p = scorer.repeatSlotAdvance(j, adjustedTarget);
          assert(p >= adjustedTarget);
          if (p > adjustedTarget) {
            target = p - positions[j];
            if (target > largestPossiblePos) {
              pos = PostingsReader::END;
              return PostingsReader::END;
            }
            adjustedTarget = target + positions[0];
            p = scorer.repeatSlotAdvance(0, adjustedTarget);
            target = p - positions[0];
            goto outer;
          }
        }
        pos = target;
        freq++;
        return pos;
      }
    }

  public:
    static constexpr bool IS_SLOPPY = false;

    explicit ExactMatcher(int32_t slop) { unused(slop); }

    template<class S>
    void init(S& scorer) {
      int32_t maxOff = 0;
      for (auto position : scorer.positions) maxOff = std::max(maxOff, position);
      largestPossiblePos = PostingsReader::END - 1 - maxOff;
    }

    template<bool Repeats = false, class S>
    bool firstPositionMatch(S& scorer) {
      freq = 0;
      bool matched;
      if constexpr (Repeats) {
        matched = doNextPositionRepeats(
            scorer, scorer.repeatSlotAdvance(0, scorer.positions[0]) - scorer.positions[0])
            != PostingsReader::END;
      } else {
        matched = doNextPosition(
            scorer, scorer.slotPosEnums[0]->advancePosition(scorer.positions[0]) - scorer.positions[0])
            != PostingsReader::END;
      }
      freqComplete = !matched;
      return matched;
    }

    int32_t matchPosition() const { return pos; }

    template<class S>
    bool nextPositionMatch(S& scorer) {
      return doNextPosition(scorer, scorer.slotPosEnums[0]->nextPosition() - scorer.positions[0])
          != PostingsReader::END;
    }

    template<class S>
    bool matches(S& scorer) {
      freq = 0;
      if (scorer.docid == PostingsReader::END) {
        pos = PostingsReader::END;
        return false;
      }
      if (scorer.minCompetitiveScore > 0.0f && scorer.simScorer != nullptr
          && !ScorerControls::disableDocBoundForTests) {
        int32_t maxFreq = scorer.slotEnums[0]->termFreq();
        for (size_t j = 1; j < scorer.slotEnums.size() && maxFreq > 1; j++) {
          maxFreq = std::min(maxFreq, scorer.slotEnums[j]->termFreq());
        }
        if (scorer.simScorer->score((float) maxFreq, scorer.lookupNorm(scorer.docid))
            < scorer.minCompetitiveScore) {
          skipCount(SkipStats::phraseBoundRejects);
          pos = PostingsReader::END;
          return false;
        }
      }
      skipCount(SkipStats::phraseVerifies);
      for (auto* posEnum : scorer.conjunctionPosEnums) posEnum->startPositions();
      if (scorer.groups.empty()) return firstPositionMatch(scorer);
      scorer.resetRepeatGroups();
      return firstPositionMatch<true>(scorer);
    }

    template<class S>
    int32_t numMatches(S& scorer) {
      while (pos != PostingsReader::END) {
        if (scorer.groups.empty()) {
          doNextPosition(scorer, scorer.slotPosEnums[0]->nextPosition() - scorer.positions[0]);
        } else {
          doNextPositionRepeats(
              scorer, scorer.repeatSlotNext(0) - scorer.positions[0]);
        }
      }
      freqComplete = true;
      return freq;
    }

    template<class S>
    float scoreFreq(S& scorer) {
      if (!freqComplete) numMatches(scorer);
      return (float) freq;
    }

    template<class S>
    float getMaxScore(S& scorer, int32_t upTo) {
      if (scorer.impacts.empty()) return std::numeric_limits<float>::infinity();
      int32_t startDoc = scorer.shallowTarget >= 0 ? scorer.shallowTarget : scorer.docid;
      float maxScore = std::numeric_limits<float>::infinity();
      for (const auto& termImpacts : scorer.impacts) {
        int32_t startBlock = termImpacts.blockContaining(startDoc);
        if (startBlock >= termImpacts.blockCount()) continue;
        int32_t upBlock = termImpacts.blockContaining(upTo);
        if (upBlock >= termImpacts.blockCount()) upBlock = termImpacts.blockCount() - 1;
        if (upBlock < startBlock) continue;
        float termMax = upBlock == termImpacts.blockCount() - 1
            ? termImpacts.maxImpactFrom(startBlock)
            : termImpacts.maxImpactInRange(startBlock, upBlock);
        maxScore = std::min(maxScore, termMax);
      }
      return maxScore;
    }
  };

  class SloppyMatcher {
    int32_t slop;
    std::span<int32_t> actual;
    std::span<int64_t> rebased;
    int64_t endPosition = std::numeric_limits<int64_t>::min();
    int64_t matchLength = std::numeric_limits<int64_t>::max();
    float freq = 0.0f;
    bool positioned = false;
    bool freqComplete = true;

    template<class S>
    bool less(const S& scorer, int32_t a, int32_t b) const {
      if (rebased[(size_t) a] != rebased[(size_t) b]) {
        return rebased[(size_t) a] < rebased[(size_t) b];
      }
      if (scorer.positions[(size_t) a] != scorer.positions[(size_t) b]) {
        return scorer.positions[(size_t) a] < scorer.positions[(size_t) b];
      }
      return scorer.ordinals[(size_t) a] < scorer.ordinals[(size_t) b];
    }

    template<class S>
    std::pair<int32_t, int64_t> minAndCapturedSecond(const S& scorer) const {
      int32_t minSlot = 0;
      for (int32_t i = 1; i < (int32_t) actual.size(); i++) {
        if (less(scorer, i, minSlot)) minSlot = i;
      }
      int32_t second = minSlot == 0 ? 1 : 0;
      for (int32_t i = 0; i < (int32_t) actual.size(); i++) {
        if (i != minSlot && less(scorer, i, second)) second = i;
      }
      return {minSlot, rebased[(size_t) second]};
    }

    template<class S>
    void setPosition(const S& scorer, int32_t slot, int32_t position) {
      actual[(size_t) slot] = position;
      int64_t value = (int64_t) position - (int64_t) scorer.positions[(size_t) slot];
      rebased[(size_t) slot] = value;
      endPosition = std::max(endPosition, value);
    }

    template<class S>
    bool advanceSlot(S& scorer, int32_t slot) {
      int32_t position = scorer.slotGroup[(size_t) slot] < 0
          ? scorer.slotPosEnums[(size_t) slot]->nextPosition()
          : scorer.repeatSlotNext(slot);
      if (position == PostingsReader::END) return false;
      setPosition(scorer, slot, position);
      return true;
    }

    // advanceSlot for nextMatch's walk: hop the active slot over positions
    // that can neither cross capturedSecond nor land within slop of
    // endPosition. Candidate lengths shrink monotonically as the active slot
    // approaches endPosition, so skipped positions all carry lengths above
    // slop - the emission test ignores them and they can never set an
    // emitted matchLength. The capturedSecond+1 cap keeps every crossing
    // position visited. Repeat-group slots pull from a shared buffer and
    // overlap-group slots resolve collisions, so both keep the stepwise walk.
    template<class S>
    bool advanceSlotGallop(S& scorer, int32_t slot, int64_t capturedSecond) {
      if (scorer.slotGroup[(size_t) slot] >= 0 || overlapGroupOf(scorer, slot) >= 0
          || ScorerControls::disableSloppyGallopForTests) {
        return advanceSlot(scorer, slot);
      }
      int64_t targetRebased = std::min(
          endPosition - (int64_t) slop, capturedSecond + 1);
      int64_t targetActual =
          targetRebased + (int64_t) scorer.positions[(size_t) slot];
      if (targetActual <= (int64_t) actual[(size_t) slot] + 1) {
        return advanceSlot(scorer, slot);
      }
      int32_t position = scorer.slotPosEnums[(size_t) slot]->advancePosition(
          (int32_t) std::min(targetActual,
                             (int64_t) PostingsReader::END - 1));
      if (position == PostingsReader::END) return false;
      setPosition(scorer, slot, position);
      return true;
    }

    template<class S>
    static int32_t overlapGroupOf(const S& scorer, int32_t slot) {
      return scorer.overlapGroup.empty() ? -1 : scorer.overlapGroup[(size_t) slot];
    }

    // Two slots that can read the same term must not claim one document
    // position. Repeat-group members share a buffer; overlap-group members
    // (multi-term slots whose term sets intersect another slot's) read
    // separate cursors, so their collisions are found by position alone.
    template<class S>
    int32_t collidingSlot(const S& scorer, int32_t slot) const {
      int32_t group = scorer.slotGroup[(size_t) slot];
      if (group >= 0) {
        for (int32_t other : scorer.groups[(size_t) group].slots) {
          if (other != slot && actual[(size_t) other] == actual[(size_t) slot]) return other;
        }
      }
      int32_t overlap = overlapGroupOf(scorer, slot);
      if (overlap >= 0) {
        for (int32_t other : scorer.overlaps[(size_t) overlap]) {
          if (other != slot && actual[(size_t) other] == actual[(size_t) slot]) return other;
        }
      }
      return -1;
    }

    template<class S>
    int32_t lesserCollision(const S& scorer, int32_t a, int32_t b) const {
      if (rebased[(size_t) a] != rebased[(size_t) b]) {
        return rebased[(size_t) a] < rebased[(size_t) b] ? a : b;
      }
      if (scorer.positions[(size_t) a] != scorer.positions[(size_t) b]) {
        return scorer.positions[(size_t) a] < scorer.positions[(size_t) b] ? a : b;
      }
      return scorer.ordinals[(size_t) a] < scorer.ordinals[(size_t) b] ? a : b;
    }

    template<class S>
    bool resolveCollisions(S& scorer, int32_t& active) {
      for (;;) {
        int32_t collision = collidingSlot(scorer, active);
        if (collision < 0) return true;
        active = lesserCollision(scorer, active, collision);
        if (!advanceSlot(scorer, active)) return false;
      }
    }

    template<class S>
    bool initPositions(S& scorer) {
      endPosition = std::numeric_limits<int64_t>::min();

      for (int32_t slot = 0; slot < (int32_t) scorer.positions.size(); slot++) {
        if (scorer.slotGroup[(size_t) slot] >= 0) continue;
        int32_t position = scorer.slotPosEnums[(size_t) slot]->nextPosition();
        if (position == PostingsReader::END) return false;
        setPosition(scorer, slot, position);
      }
      for (const auto& group : scorer.groups) {
        for (int32_t slot : group.slots) {
          int32_t position = scorer.repeatSlotFirst(slot);
          if (position == PostingsReader::END) return false;
          setPosition(scorer, slot, position);
        }
        for (int32_t j = 1; j < (int32_t) group.slots.size(); j++) {
          int32_t slot = group.slots[(size_t) j];
          for (int32_t k = 0; k < j; k++) {
            if (!advanceSlot(scorer, slot)) return false;
          }
        }
      }
      for (int32_t slot = 0; slot < (int32_t) scorer.slotPosEnums.size(); slot++) {
        if (overlapGroupOf(scorer, slot) < 0) continue;
        int32_t active = slot;
        if (!resolveCollisions(scorer, active)) return false;
      }
      positioned = true;
      return true;
    }

  public:
    // The captured second-min is the cycle's fixed threshold (Lucene's
    // `next`): refreshing it after collision advances coalesces adjacent
    // matches ("a a" over positions 0,1,2 must yield freq 2, not 1).
    //
    // Control-flow note vs Lucene: Lucene keeps driving the originally
    // popped slot after collision resolution (advanceRpts rebinds only
    // locally); this walk continues with the last slot the resolution
    // advanced. Equivalent, given the strictly-increasing per-term
    // position invariant: if resolution ends on a different slot than was
    // popped, that slot pre-advance sat at or past the captured second-min
    // (non-popped slots start at their scan-time positions), so its
    // advance lands strictly past it; and the popped slot stopped being
    // the collision-lesser only by landing past a member itself at or
    // past the captured second-min. Both therefore cross the threshold
    // and take the same done-minimizing branch below.
    template<bool Record = false, class S>
    bool nextMatch(S& scorer) {
      if (!positioned) return false;
      auto [activeStart, capturedSecond] = minAndCapturedSecond(scorer);
      int32_t active = activeStart;
      matchLength = endPosition - rebased[(size_t) active];
      if constexpr (Record) recordMatch(scorer);
      for (;;) {
        // Skipping is only possible while the walk is outside the slop zone,
        // so the in-zone steady state pays one comparison, not a gallop probe.
        bool advanced = matchLength > (int64_t) slop
            ? advanceSlotGallop(scorer, active, capturedSecond)
            : advanceSlot(scorer, active);
        if (!advanced) break;
        if (!resolveCollisions(scorer, active)) break;
        if (rebased[(size_t) active] > capturedSecond) {
          if (matchLength <= (int64_t) slop) return true;
          auto next = minAndCapturedSecond(scorer);
          active = next.first;
          capturedSecond = next.second;
          matchLength = endPosition - rebased[(size_t) active];
          if constexpr (Record) recordMatch(scorer);
        } else {
          int64_t candidateLength = endPosition - rebased[(size_t) active];
          if (candidateLength < matchLength) {
            matchLength = candidateLength;
            if constexpr (Record) recordMatch(scorer);
          }
        }
      }
      positioned = false;
      return matchLength <= (int64_t) slop;
    }

    int32_t positionMatchLength() const { return (int32_t)matchLength; }

  private:
    template<class S>
    void recordMatch(S& scorer) const {
      if (matchLength <= (int64_t)slop) std::ranges::copy(actual, scorer.matchPositions.begin());
    }

    float matchWeight() const {
      return 1.0f / (float) (int64_t(1) + matchLength);
    }

  public:
    static constexpr bool IS_SLOPPY = true;

    explicit SloppyMatcher(int32_t slop) : slop(slop) {}

    template<class S>
    void init(S& scorer) {
      init(scorer.pool->template make_span<int32_t>(scorer.positions.size()),
           scorer.pool->template make_span<int64_t>(scorer.positions.size()));
    }

    void init(std::span<int32_t> actualPositions, std::span<int64_t> rebasedPositions) {
      actual = actualPositions;
      rebased = rebasedPositions;
    }

    template<bool Record = false, class S>
    bool firstPositionMatch(S& scorer) {
      positioned = false;
      if (!initPositions(scorer) || !nextMatch<Record>(scorer)) return false;
      freq = matchWeight();
      freqComplete = false;
      return true;
    }

    template<class S>
    bool matches(S& scorer) {
      freq = 0.0f;
      freqComplete = true;
      positioned = false;
      if (scorer.docid == PostingsReader::END) return false;

      for (const auto& group : scorer.groups) {
        if (group.docsEnum->termFreq() < (int32_t) group.slots.size()) return false;
      }
      if (scorer.minCompetitiveScore > 0.0f && scorer.simScorer != nullptr
          && !ScorerControls::disableDocBoundForTests) {
        int64_t maxFreq = 1;
        for (auto* docsEnum : scorer.slotEnums) {
          maxFreq += (int64_t) docsEnum->termFreq() - 1;
        }
        float boundFreq = S::roundUpToFloat(maxFreq);
        if (scorer.simScorer->score(boundFreq, scorer.lookupNorm(scorer.docid))
            < scorer.minCompetitiveScore) {
          skipCount(SkipStats::phraseBoundRejects);
          return false;
        }
      }
      skipCount(SkipStats::phraseVerifies);
      for (auto* posEnum : scorer.conjunctionPosEnums) posEnum->startPositions();
      scorer.resetRepeatGroups();
      return firstPositionMatch(scorer);
    }

    template<class S>
    float scoreFreq(S& scorer) {
      if (!freqComplete) {
        while (nextMatch(scorer)) freq += matchWeight();
        freqComplete = true;
      }
      return freq;
    }

    // Consumes the remaining matches after matches() and before scoreFreq().
    template<class S>
    int32_t countPositionMatchesForTests(S& scorer) {
      assert(!freqComplete);
      int32_t count = 1;
      while (nextMatch(scorer)) {
        freq += matchWeight();
        count++;
      }
      freqComplete = true;
      return count;
    }

    template<class S>
    float getMaxScore(S& scorer, int32_t upTo) {
      if (scorer.simScorer == nullptr) return 0.0f;
      float tier1 = scorer.simScorer->internalWeight();
      if (scorer.impacts.empty() || ScorerControls::disableRawBoundsForTests) return tier1;
      int32_t startDoc = scorer.shallowTarget >= 0 ? scorer.shallowTarget : scorer.docid;
      int64_t freqBound = 1;
      int32_t normLower = 0;
      for (size_t i = 0; i < scorer.impacts.size(); i++) {
        const ImpactsIndex& termImpacts = scorer.impacts[i];
        int32_t startBlock = termImpacts.blockContaining(startDoc);
        if (startBlock >= termImpacts.blockCount()) return tier1;
        int32_t upBlock = termImpacts.blockContaining(upTo);
        if (upBlock >= termImpacts.blockCount()) upBlock = termImpacts.blockCount() - 1;
        if (upBlock < startBlock) return tier1;
        ImpactsIndex::RawRange raw = termImpacts.rawRangeInRange(startBlock, upBlock);
        if (raw.maxTf <= 0 || raw.minNorm == std::numeric_limits<int32_t>::max()) return tier1;
        freqBound += (int64_t) scorer.impactMultiplicities[i]
            * ((int64_t) raw.maxTf - 1);
        normLower = std::max(normLower, raw.minNorm);
      }
      return scorer.simScorer->score(S::roundUpToFloat(freqBound), normLower);
    }
  };

  // The verification and frequency interface for a positional scorer.
  class AnyScorer : public Query::Scorer {
  public:
    // Sets the bits of the matches in [min, max), counted from base, and returns the next
    // document, a match or not. Without words it stops at a match and returns that.
    virtual int32_t membershipScan(int32_t min, int32_t max, uint64_t* words, int32_t base) = 0;
    // On the current document. Not of a sloppy phrase, which only has a frequency.
    virtual int32_t numMatches() = 0;
  };

  template<class MatcherPolicy, class DocsT, class PosT>
  class PhraseScorer final : public AnyScorer {
    friend MatcherPolicy;
    friend class ExactMatcher;

    std::span<DocsT*> slotEnums;
    std::span<PosT*> slotPosEnums;
    std::span<const int32_t> positions;
    std::span<const int32_t> ordinals;
    std::span<DocsT*> conjunctionEnums;
    std::span<PosT*> conjunctionPosEnums;
    MemPool* pool;
    std::span<const int32_t> slotGroup;
    std::span<RepeatGroupOver<DocsT, PosT>> groups;
    // Sloppy multi-term phrases only: per slot, its overlap group or -1, and
    // each group's slots (see SloppyMatcher::collidingSlot). Empty otherwise.
    std::span<const int32_t> overlapGroup;
    std::span<const std::span<int32_t>> overlaps;
    std::span<int32_t> slotCursor;
    std::optional<NormsReader::Iterator> normsIter;
    Similarity::BM25Scorer* simScorer;
    std::span<ImpactsIndex> impacts;
    std::span<const int32_t> impactMultiplicities;
    MatcherPolicy matcher;
    float minCompetitiveScore = 0.0f;
    // Competitive-block gate certificate (TermQuery shape): lead postings at
    // or below competitiveUpTo may compete; competitiveBound is the certified
    // composed bound, so threshold rises below it keep the certificate.
    int32_t competitiveUpTo = PostingsReader::END;
    float competitiveBound = std::numeric_limits<float>::infinity();
    // Monotone impact-group resume hints, one per conjunction term.
    std::span<int32_t> impactCursors;
    int64_t skippedImpactBlocks = 0;
    int32_t shallowTarget = -1;
    int32_t docid = -1;
    int32_t checkedDocid = -1;
    bool checkedMatch = false;
    float matchCostEstimate = 0.0f;
    int64_t approximationCost;
    bool exclusionWindowFill;
    const uint8_t* flatNormsBase = nullptr;
    // Docid-addressed PACKED norms, decoded without the iterator.
    const NormsReader* packedNorms = nullptr;
    // CONSTANT norms: the one byte, or -1.
    int32_t constantNorm = -1;
    int32_t cachedNormDoc = -1;
    uint8_t cachedNorm = 0;
#ifndef NDEBUG
    int32_t protocol = 0;
#endif

    static LUXIR_INLINE int32_t advanceWord(DocsT& word, int32_t target) {
      if constexpr (std::is_same_v<DocsT, DocsOnlyEnum>) return word.advance(target);
      else return word.advanceInline(target);
    }

    int32_t doNext(int32_t target) {
      auto* firstEnum = conjunctionEnums[0];
      outer:
      for (;;) {
        if constexpr (requires { matcher.nextCandidate(target); }) {
          while (target != PostingsReader::END) {
            int32_t eligible = matcher.nextCandidate(target);
            if (eligible == target) break;
            target = eligible == PostingsReader::END ? eligible : advanceWord(*firstEnum, eligible);
          }
        }
        for (size_t j = 1; j < conjunctionEnums.size(); j++) {
          if (conjunctionEnums[j]->docId() < target) {
            int32_t id = advanceWord(*conjunctionEnums[j], target);
            assert(id >= target);
            if (id > target) {
              target = advanceWord(*firstEnum, id);
              goto outer;
            }
          }
        }
        docid = target;
        return docid;
      }
    }

    // Cold path of the competitive-block gate. Windows are keyed to the LEAD
    // (rarest) term's impact blocks, Lucene mergeImpacts-style: the lead's
    // firstCompetitiveTarget group-hops its dead blocks, and each surviving
    // lead block [doc, windowEnd] is then bounded by the other terms' parse-
    // free range bounds over the same window. The composed exact-phrase bound
    // over a range is min over terms of that term's max impact there (phrase
    // freq <= each term's freq, and the per-term impacts are scored with the
    // phrase's own scorer), so a window whose min falls below the threshold
    // holds no competitive doc. Keying to the lead keeps certificates wide
    // (one cold call per ~128 lead postings), where a min-over-terms window
    // would collapse to the densest term's ~128-posting doc span and put the
    // cold path on every lead posting. Certifies [returned doc, competitiveUpTo].
    LUXIR_NOINLINE int32_t skipNonCompetitiveBlocks(int32_t doc) {
      if (impacts.empty() || !(minCompetitiveScore > 0.0f)) {
        competitiveUpTo = PostingsReader::END;
        competitiveBound = impacts.empty()
            ? std::numeric_limits<float>::infinity() : 0.0f;
        return doc;
      }
      int64_t skippedBefore = skippedImpactBlocks;
      while (doc != PostingsReader::END) {
        skipCount(SkipStats::phraseCompetitiveColdLookups);
        auto landing = impacts[0].firstCompetitiveTarget(
            doc, minCompetitiveScore, skippedImpactBlocks, impactCursors[0]);
        impactCursors[0] = landing.group;
        if (landing.doc == PostingsReader::END) {
          doc = PostingsReader::END;
          break;
        }
        if (landing.doc > doc) {
          doc = conjunctionEnums[0]->advance(landing.doc);
          if (doc > landing.lastDoc) continue;
        }
        int32_t windowEnd = landing.lastDoc;
        float bound = landing.impact;
        for (size_t i = 1; i < impacts.size() && bound >= minCompetitiveScore;
             i++) {
          // Non-lead terms are bounded at GROUP granularity only: group-table
          // reads, never an L0 group parse. A dense term's parse would cost
          // more than the fine bound is worth; the lead's own block impacts
          // carry the fine-grained decisions.
          const ImpactsIndex& termImpacts = impacts[i];
          if (termImpacts.numGroups() == 0) {
            bound = std::min(bound, termImpacts.globalMaxImpact());
            continue;
          }
          int32_t gFrom =
              termImpacts.groupContainingFrom(impactCursors[i], doc);
          impactCursors[i] = gFrom;
          if (gFrom >= termImpacts.numGroups()) {
            continue;  // past this term's impact data: unbounded
          }
          int32_t gTo = termImpacts.groupContainingFrom(gFrom, windowEnd);
          if (gTo >= termImpacts.numGroups()) continue;  // tail unbounded
          bound = std::min(
              bound, termImpacts.maxGroupImpactInRange(gFrom, gTo));
        }
        if (bound >= minCompetitiveScore) {
          competitiveUpTo = windowEnd;
          competitiveBound = bound;
          break;
        }
        skippedImpactBlocks++;
        doc = conjunctionEnums[0]->advance(windowEnd + 1);
      }
      if (SkipStats::enabled) {
        SkipStats::phraseImpactBlocksSkipped +=
            skippedImpactBlocks - skippedBefore;
      }
      return doc;
    }

    int32_t competitiveLead(int32_t doc) {
      if constexpr (MatcherPolicy::IS_SLOPPY) return doc;
      if (ScorerControls::disableCompetitiveBlocksForTests) return doc;
      return doc <= competitiveUpTo ? doc : skipNonCompetitiveBlocks(doc);
    }

    int32_t doApproximationNext() {
      return doNext(competitiveLead(conjunctionEnums[0]->next()));
    }
    int32_t doApproximationAdvance(int32_t target) {
      return doNext(competitiveLead(conjunctionEnums[0]->advance(target)));
    }

    void resetRepeatGroups() {
      for (auto& group : groups) {
        group.count = group.docsEnum->termFreq();
        if (group.count >= group.cap) {
          group.cap = std::max(group.count + 1, group.cap * 2);
          group.buf = pool->make_arr<int32_t>((size_t) group.cap);
        }
        group.filled = 0;
        group.buf[group.count] = PostingsReader::END;
      }
      std::fill(slotCursor.begin(), slotCursor.end(), 0);
    }

    int32_t repeatSlotFirst(int32_t slot) {
      int32_t groupId = slotGroup[(size_t) slot];
      assert(groupId >= 0);
      auto& group = groups[(size_t) groupId];
      while (group.filled == 0 && group.filled < group.count) {
        group.buf[group.filled++] = group.posEnum->nextPosition();
      }
      slotCursor[(size_t) slot] = 0;
      return group.buf[0];
    }

    int32_t repeatSlotAdvance(int32_t slot, int32_t target) {
      int32_t groupId = slotGroup[(size_t) slot];
      if (groupId < 0) return slotPosEnums[(size_t) slot]->advancePosition(target);
      auto& group = groups[(size_t) groupId];
      int32_t idx = slotCursor[(size_t) slot];
      for (;;) {
        while (idx >= group.filled && group.filled < group.count) {
          group.buf[group.filled++] = group.posEnum->nextPosition();
        }
        if (group.buf[idx] >= target) break;
        idx++;
      }
      slotCursor[(size_t) slot] = idx;
      return group.buf[idx];
    }

    int32_t repeatSlotNext(int32_t slot) {
      int32_t groupId = slotGroup[(size_t) slot];
      if (groupId < 0) return slotPosEnums[(size_t) slot]->nextPosition();
      auto& group = groups[(size_t) groupId];
      int32_t idx = slotCursor[(size_t) slot];
      if (idx >= group.count) return PostingsReader::END;
      idx++;
      while (idx >= group.filled && group.filled < group.count) {
        group.buf[group.filled++] = group.posEnum->nextPosition();
      }
      slotCursor[(size_t) slot] = idx;
      return group.buf[idx];
    }

    int64_t lookupNorm(int32_t doc) {
      if (flatNormsBase != nullptr) return flatNormsBase[doc];
      if (constantNorm >= 0) return constantNorm;
      if (packedNorms != nullptr) return packedNorms->packedByDocValue(doc);
      if (!normsIter) return 0;  // norm-free segment: simScorer ignores the norm
      if (doc != cachedNormDoc) {
        int32_t normDoc = normsIter->advance(doc);
        assert(normDoc == doc);
        unused(normDoc);
        cachedNormDoc = doc;
        cachedNorm = normsIter->value();
      }
      return cachedNorm;
    }

    bool doMatches() {
      if (docid == checkedDocid) return checkedMatch;
      checkedDocid = docid;
      checkedMatch = false;
      if (ScorerControls::countMatchesForTests && docid != PostingsReader::END) {
        ScorerControls::matchCallsForTests++;
      }
      checkedMatch = matcher.matches(*this);
      return checkedMatch;
    }

#ifndef NDEBUG
    void markSinglePhase() {
      assert(protocol != 2 && protocol != 3);
      protocol = 1;
    }
    void markTwoPhase() {
      assert(protocol != 1 && protocol != 3);
      protocol = 2;
    }
    void markExternal() {
      assert(protocol != 1 && protocol != 2);
      protocol = 3;
    }
#endif

  public:
    static inline bool& countMatchesForTests = ScorerControls::countMatchesForTests;
    static inline int64_t& matchCallsForTests = ScorerControls::matchCallsForTests;
    static inline bool& disableDocBoundForTests = ScorerControls::disableDocBoundForTests;
    static inline bool& disableSortForTests = ScorerControls::disableSortForTests;
    static inline bool& disableRepeatDedupForTests = ScorerControls::disableRepeatDedupForTests;
    static inline bool& disableRawBoundsForTests = ScorerControls::disableRawBoundsForTests;
    static inline bool& disableCompetitiveBlocksForTests =
        ScorerControls::disableCompetitiveBlocksForTests;
    static inline bool& disableSloppyGallopForTests =
        ScorerControls::disableSloppyGallopForTests;

    static float roundUpToFloat(int64_t value) {
      float rounded = (float) value;
      if ((double) rounded < (double) value) {
        rounded = std::nextafter(rounded, std::numeric_limits<float>::infinity());
      }
      return rounded;
    }

    PhraseScorer(MemPool& targetPool, std::span<DocsT*> slotEnums,
                 std::span<PosT*> slotPosEnums,
                 std::span<const int32_t> positions, std::span<const int32_t> ordinals,
                 std::span<DocsT*> conjunctionEnums,
                 std::span<PosT*> conjunctionPosEnums, NormsReader* normsReader,
                 Similarity::BM25Scorer* simScorer, std::span<ImpactsIndex> impacts,
                 std::span<const int32_t> impactMultiplicities,
                 std::span<const int32_t> slotGroup,
                 std::span<RepeatGroupOver<DocsT, PosT>> groups,
                 int64_t approximationCost, float matchCostEstimate,
                 int32_t slop, bool exclusionWindowFill = false,
                 std::span<const int32_t> overlapGroup = {},
                 std::span<const std::span<int32_t>> overlaps = {})
        : slotEnums(slotEnums), slotPosEnums(slotPosEnums), positions(positions),
          ordinals(ordinals), conjunctionEnums(conjunctionEnums),
          conjunctionPosEnums(conjunctionPosEnums), pool(&targetPool), slotGroup(slotGroup),
          groups(groups), overlapGroup(overlapGroup), overlaps(overlaps),
          simScorer(simScorer), impacts(impacts),
          impactMultiplicities(impactMultiplicities), matcher(slop),
          matchCostEstimate(matchCostEstimate),
          approximationCost(approximationCost),
          exclusionWindowFill(exclusionWindowFill) {
      if (!groups.empty()) slotCursor = targetPool.make_span<int32_t>(slotEnums.size());
      assert(approximationCost == conjunctionEnums[0]->numDocs());
      assert(simScorer != nullptr || normsReader == nullptr);
      if (normsReader != nullptr) {
        normsIter.emplace(*normsReader);
        flatNormsBase = normsReader->flatBase();
        if (normsReader->isConstant()) constantNorm = normsReader->constantValue();
        if (normsReader->isPackedByDoc()) packedNorms = normsReader;
      }
      if (!MatcherPolicy::IS_SLOPPY && !impacts.empty()) {
        competitiveBound = 0.0f;
        impactCursors = targetPool.make_span<int32_t>(impacts.size());
        std::fill(impactCursors.begin(), impactCursors.end(), -1);
      }
      matcher.init(*this);
    }

    int32_t nextApprox() {
#ifndef NDEBUG
      markTwoPhase();
#endif
      return doApproximationNext();
    }
    int32_t advanceApprox(int32_t target) {
#ifndef NDEBUG
      markTwoPhase();
#endif
      return doApproximationAdvance(target);
    }
    bool confirmMatch() {
#ifndef NDEBUG
      markTwoPhase();
#endif
      return doMatches();
    }
    int32_t approximationNext() override {
#ifndef NDEBUG
      markTwoPhase();
#endif
      return doApproximationNext();
    }
    int32_t approximationAdvance(int32_t target) override {
#ifndef NDEBUG
      markTwoPhase();
#endif
      return doApproximationAdvance(target);
    }
    int32_t approximationDocId() override { return docid; }
    // Union cursors are not DocsPosEnums, so a multi-term phrase keeps its
    // approximation private.
    std::span<DocsPosEnum*> approximationEnums() override {
      if constexpr (std::is_same_v<DocsT, DocsPosEnum>) {
        return conjunctionEnums;
      } else {
        return {};
      }
    }
    bool matches() override {
#ifndef NDEBUG
      markTwoPhase();
#endif
      return doMatches();
    }
    bool matchesAt(int32_t doc) override {
#ifndef NDEBUG
      markExternal();
      for (auto* docsEnum : conjunctionEnums) assert(docsEnum->docId() == doc);
#endif
      docid = doc;
      return doMatches();
    }
    float matchCost() override { return matchCostEstimate; }

    void recordWindowFilterCommit(bool supported) const override {
      if (exclusionWindowFill) {
        skipCount(supported ? SkipStats::phraseExclusionWindowAdmits
                            : SkipStats::phraseExclusionWindowRejects);
      }
    }

    // Bounded membership protocol. It never routes through the competitive
    // gate, which is licensed to drop sub-threshold docs. Both entry points
    // share one out-of-line verification loop: another inlined copy changed
    // gcc's inlining of the scored next()/score() paths (phrase TOP_k +0.1-
    // 0.2% instructions), and a per-match call from the fill cost COUNT ~10%.
    [[gnu::noinline]] int32_t membershipScan(int32_t min, int32_t max,
                                             uint64_t* words, int32_t base) override {
#ifndef NDEBUG
      // A terminal membership drain may follow either locally owned
      // iteration protocol. Externally driven enums remain with their owner.
      assert(protocol != 3);
#endif
      if (min >= max) return max;
      if (docid < min) {
        // The successor of a reported match: step instead of seeking.
        doNext(min == docid + 1 ? conjunctionEnums[0]->next()
                                : conjunctionEnums[0]->advance(min));
      }
      while (docid < max) {
        if (doMatches()) {
          if (words == nullptr) return docid;
          int32_t index = docid - base;
          words[(size_t) (index >> 6)] |= 1ULL << (index & 63);
        }
        doNext(conjunctionEnums[0]->next());
      }
      return docid;
    }

    void fillWindowBits(std::span<uint64_t> windowBits, int32_t windowStart,
                        int32_t windowEnd) override {
      skipCount(SkipStats::countBulkFillCalls);
      membershipScan(windowStart, windowEnd, windowBits.data(), windowStart);
    }

    int32_t advanceWindow(int32_t min, int32_t max) override {
      return membershipScan(min, max, nullptr, 0);
    }

    int32_t advanceApproximationWindow(int32_t min, int32_t max) override {
#ifndef NDEBUG
      assert(protocol != 3);
#endif
      if (min >= max) return max;
      if (docid < min) doNext(conjunctionEnums[0]->advance(min));
      return docid;
    }

    int32_t next() override {
#ifndef NDEBUG
      markSinglePhase();
#endif
      if (docid == PostingsReader::END) return PostingsReader::END;
      doApproximationNext();
      for (;;) {
        if (docid == PostingsReader::END) return PostingsReader::END;
        if (doMatches()) return docid;
        doApproximationNext();
      }
    }

    int32_t advance(int32_t target) override {
#ifndef NDEBUG
      markSinglePhase();
#endif
      assert(docid < target);
      doApproximationAdvance(target);
      for (;;) {
        if (docid == PostingsReader::END) return PostingsReader::END;
        if (doMatches()) return docid;
        doApproximationNext();
      }
    }

    int32_t docId() override { return docid; }

    int32_t numMatches() override {
      if constexpr (MatcherPolicy::IS_SLOPPY) {
        assert(false);
        return 0;
      } else return matcher.numMatches(*this);
    }

    int32_t countPositionMatchesForTests() requires MatcherPolicy::IS_SLOPPY {
      return matcher.countPositionMatchesForTests(*this);
    }

    float phraseFreqForTests() { return matcher.scoreFreq(*this); }

    void setMinCompetitiveScore(float minScore) override {
      bool rose = minScore > minCompetitiveScore;
      minCompetitiveScore = minScore;
      if constexpr (!MatcherPolicy::IS_SLOPPY) {
        if (!rose || competitiveUpTo < 0) return;
        if (minScore > competitiveBound) {
          competitiveUpTo = -1;
          skipCount(SkipStats::impactCertificateInvalidations);
        } else {
          skipCount(SkipStats::impactCertificateSurvivedRises);
        }
      }
    }

    float getMaxScore(int32_t upTo) override {
      if (simScorer == nullptr) return 0.0f;
      return matcher.getMaxScore(*this, upTo);
    }

    ScoreBounds getScoreBounds(int32_t upTo) override {
      return ScoreBounds::nonNegative(getMaxScore(upTo));
    }

    ScoreBounds refineScoreBounds(int32_t upTo) override {
      return ScoreBounds::nonNegative(getMaxScore(upTo));
    }

    int32_t advanceShallow(int32_t target) override {
      if (impacts.empty()) return PostingsReader::END;
      shallowTarget = target;
      int32_t upTo = PostingsReader::END;
      for (const auto& termImpacts : impacts) {
        int32_t block = termImpacts.blockContaining(target);
        if (block >= termImpacts.blockCount()) return PostingsReader::END;
        upTo = std::min(upTo, termImpacts.lastDoc(block));
      }
      return upTo;
    }

    template<class State>
    void bindMatcher(State& state) { matcher.bind(state); }

    float score() override {
      if (simScorer == nullptr) return 0.0f;
      if constexpr (requires { matcher.nextCandidate(docid); }) {
      if (normsIter) matcher.countNorm();
    }
      return simScorer->score(matcher.scoreFreq(*this), lookupNorm(docid));
    }
  };
};

} // namespace luxir
