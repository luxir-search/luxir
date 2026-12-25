// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <memory_resource>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "DocSetBulkScorer.h"
#include "MultiTermBudget.h"
#include "PointsMaterialize.h"
#include "PostingsUnion.h"
#include "Query.h"
#include "QueryStats.h"
#include "luxir/reader/FilteredTermsEnum.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/util/screaming.h"
#include "luxir/util/Signal.h"
#include "CatalogPredicates.h"

namespace luxir {

// Base for constant-score queries that union postings from multiple terms in
// one field. Subclasses provide the filtered term iterator.
class MultiTermQuery : public Query {
protected:
  std::string_view field;
  // Positive: per segment, union only the maxExpansions accepted terms with
  // the highest document frequency (ties keep the lower term). Zero: every
  // accepted term. Selection has no upper bound; the operator term cap still
  // applies, and retained-state overflow spills to an eager bitset.
  int32_t maxExpansions;

public:
  bool recoverableAsPredicate() const noexcept override { return true; }

  static inline bool disableDenseFillForTests = false;
  static inline bool disableTruthfulCostForTests = false;

  MultiTermQuery(QueryKind kind, std::string_view field,
                 int32_t maxExpansions = 0)
    : Query(kind), field(field), maxExpansions(maxExpansions) {}

  std::string_view getField() const { return field; }
  int32_t getMaxExpansions() const { return maxExpansions; }

  // Expansions are unknown without the dictionary; only field absence proves
  // emptiness. Subclasses with bounded shapes (prefix, range, set) refine this.
  MatchState mayMatch(const CatalogSummaryView& view) const override {
    return proof::termsMatch(view, field);
  }

  // Build the per-segment filtered term iterator.
  virtual FilteredTermsEnum* createFilteredEnum(MemPool& pool, TermsEnum& te) = 0;

  // False when the terms come from the request itself (TermInSetQuery), so
  // the request size already bounds them; the scan budgets still apply.
  virtual bool capsExpansions() const { return true; }

  // The terms the request names, sorted and unique, when the query declares
  // them as exact lookups (TermInSetQuery). On a field read through the range
  // cache the weight then binds them through the request's term facts, read
  // in the same rounds as term queries, instead of walking the dictionary.
  // Empty when the query enumerates the dictionary.
  virtual std::span<const std::string_view> declaredTerms() const { return {}; }

  // Names the query in limit errors, e.g. "prefix query 'ab' on field 'f'".
  virtual std::string describe() const = 0;

  // True when the filtered enum scans the dictionary rather than seeking
  // terms the request names. A staged dictionary is then declared and held
  // whole in every segment before the per-segment scans start.
  virtual bool scansDictionary() const { return false; }

  void declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                    float multiplier) const override;

  Weight* createWeight(Context& context, int32_t flags,
                       float multiplier = 1.0f) override;

  // Iterates set bits of the membership bitset under a constant score.
  class Scorer final : public Query::ConstantScorer {
    FixedBitSet bits;
    int32_t maxDoc;
    int32_t docid = -1;

    // First set bit at or after `from`, or END when none remain.
    int32_t advanceTo(int32_t from) {
      if (from >= maxDoc) return docid = PostingsReader::END;
      return docid = bits.nextSetBit(from);  // MAX_INDEX == PostingsReader::END when none
    }

  public:
    Scorer(FixedBitSet bits, int32_t maxDoc, float constantScore)
      : Query::ConstantScorer(constantScore), bits(bits), maxDoc(maxDoc) {}

    [[gnu::cold]] void reset() override {
      docid = -1;
      maxDoc = bits.size();
    }

    const uint64_t* bitWordsForTests() const { return bits.words; }

    int32_t next() override {
      if (docid == PostingsReader::END) return docid = PostingsReader::END;
      return advanceTo(docid + 1);
    }
    int32_t advance(int32_t target) override {
      assert(docid < target);  // strict advance
      return advanceTo(target);
    }
    // Exact members need no verification; the next one past max is a
    // lookahead resume point (see QueryPrep::DocSetScorer::advanceWindow).
    int32_t advanceWindow(int32_t min, int32_t max) override {
      if (min >= max) return max;
      return docid >= min ? docid : advanceTo(min);
    }
    int32_t docId() override { return docid; }

    void fillScoredWindowBits(std::span<uint64_t> words,
                              int32_t start, int32_t end) override {
      fillWindowBits(words, start, end);
    }

    void fillWindowBits(std::span<uint64_t> windowBits, int32_t windowStart,
                        int32_t windowEnd) override {
      assert(windowStart >= 0 && windowEnd >= windowStart && windowEnd <= maxDoc);
      bits.orRange(windowBits, windowStart, windowEnd);
    }

    DocsFreqEnum* windowFilterProbeDocsEnum() override { return nullptr; }

  protected:
    void exhaust() override { maxDoc = 0; }
  };

  // Checks each candidate's term in the field's ordinal column, and builds no
  // union. For consumers that ask about candidates: next() reads every doc.
  class OrdinalScorer final : public Query::ConstantScorer {
    OrdColReader::PointOrds ords;
    const uint64_t* accepted;  // bit i: ordinal first + i; null when all are accepted
    uint32_t first;            // the lowest accepted ordinal, at least 1
    uint32_t width;            // the highest one minus first
    int32_t maxDoc;
    int32_t limit;             // maxDoc, or 0 once exhausted
    int32_t docid = -1;        // the last match returned
    int32_t decided = 0;       // docs before it are decided

    // A missing doc's ordinal 0 wraps past width.
    LUXIR_INLINE bool accepts(int32_t doc) {
      uint32_t ord = (uint32_t)ords.ordAt(doc) - first;
      return ord <= width && (accepted == nullptr || (accepted[ord >> 6] >> (ord & 63) & 1) != 0);
    }

  public:
    OrdinalScorer(const OrdColReader& column, const uint64_t* accepted, uint32_t first,
                  uint32_t width, int32_t maxDoc, float constantScore)
      : Query::ConstantScorer(constantScore), ords(column), accepted(accepted), first(first),
        width(width), maxDoc(maxDoc), limit(maxDoc) {
      assert(first > 0);
    }

    [[gnu::cold]] void reset() override {
      docid = -1;
      decided = 0;
      limit = maxDoc;
    }

    int32_t next() override {
      return docid == PostingsReader::END ? docid : advance(docid + 1);
    }
    int32_t advance(int32_t target) override {
      for (int32_t doc = target; doc < limit; doc++) {
        if (accepts(doc)) return docid = decided = doc;
      }
      decided = maxDoc;
      return docid = PostingsReader::END;
    }
    int32_t advanceWindow(int32_t min, int32_t max) override {
      min = std::max(min, decided);
      if (min >= max) return min;
      if (docid >= min) return docid;
      for (int32_t doc = min, end = std::min(max, limit); doc < end; doc++) {
        if (accepts(doc)) return docid = decided = doc;
      }
      return decided = max;
    }
    int32_t docId() override { return docid; }

    void intersectCandidateBits(std::span<uint64_t> words, int32_t min) override {
      for (size_t w = 0; w < words.size(); w++) {
        uint64_t candidates = words[w];
        if (candidates == 0) continue;
        int32_t base = min + (int32_t)(w * 64);
        decided = std::max(decided, base + 63 - (int32_t)std::countl_zero(candidates));
        // Stored once: a branch per candidate would mispredict.
        uint64_t matched = 0;
        for (; candidates != 0; candidates &= candidates - 1) {
          int32_t bit = (int32_t)std::countr_zero(candidates);
          matched |= (uint64_t)accepts(base + bit) << bit;
        }
        words[w] = matched;
      }
    }

    DocsFreqEnum* windowFilterProbeDocsEnum() override { return nullptr; }

  protected:
    void exhaust() override { limit = 0; }
  };

  class Weight final : public Query::Weight {
    enum class ExpansionMode : uint8_t {
      EAGER,
      ORDINAL,
      WINDOWED,
      HEAP,
    };

    struct BitsetPayload {
      uint64_t* words;
    };

    // Dictionary-derived facts only. The retained-state budget changes the
    // facts representation (states versus an already-built bitset), so the
    // named segment memo keeps an exact-budget entry rather than letting the
    // first test context win. EAGER/ORDINAL/WINDOWED/HEAP is selected per
    // resolve and exists only in ScorerPlan.
    struct ExpansionFacts {
      using States = ExpansionStates;
      MemPool statePool;
      MemPool::save_point stateStart = statePool.getSavePoint();
      bool populated = false;
      bool counted = false; // Scalar facts survive membership payload release.
      bool released = false;
      uint64_t refills = 0;
      std::variant<States, BitsetPayload> payload;
      int64_t sumDocFreq = 0;
      // What verifying candidates needs, filled from the states on first use:
      // a query that never asks must not pay for it per term.
      mutable double unionPoints = -1;   // decoding every accepted term's postings
      mutable int64_t firstOrdinal = 0;  // the accepted 0-based term ordinals
      mutable int64_t lastOrdinal = -1;
      size_t termCount = 0;
      size_t maxLazyStateBytes;
      Query::MatchState matchState = Query::MatchState::EMPTY;
      ExpansionFacts* next = nullptr;

      explicit ExpansionFacts(size_t maxLazyStateBytes)
        : maxLazyStateBytes(maxLazyStateBytes) {}

      bool hasBitset() const {
        return std::holds_alternative<BitsetPayload>(payload);
      }

      const States& states() const {
        return std::get<States>(payload);
      }

      void summarizeOrdinals(int32_t maxDoc) const {
        if (unionPoints >= 0) return;
        double points = 0;
        int64_t low = std::numeric_limits<int64_t>::max();
        int64_t high = -1;
        for (const auto& state : states()) {
          points += Weight::unionPoints(state, maxDoc);
          low = std::min(low, state.termOrdinal);
          high = std::max(high, state.termOrdinal);
        }
        unionPoints = points;
        firstOrdinal = low;
        lastOrdinal = high;
      }

      int32_t ordinalSpan() const { return (int32_t)(lastOrdinal - firstOrdinal + 1); }
      // The terms are neighbors in the dictionary, so a range check decides.
      bool contiguous() const { return (int64_t)termCount == ordinalSpan(); }

      uint64_t* bitWords() const {
        return std::get<BitsetPayload>(payload).words;
      }
    };

    // Segment tasks use distinct slots; preparation precedes dispatch and
    // facet bucket bindings sharing a weight run serially. Concurrent use of
    // the same (query, segment), including fill and release, is unsupported.
    // Populated facts are immutable until the executor releases the segment,
    // except for summarizeOrdinals' cache.
    struct ExpansionMemo {
      ExpansionFacts* facts = nullptr;
    };

    // The facts depend on the query and segment only, so every weight a
    // request builds for one query (ranking, count, domain) shares one memo:
    // each segment's dictionary is walked and charged once.
    struct SharedExpansions {
      std::span<ExpansionMemo> memos;
      // A subclass's own rewrite of the query, when it has one (for example a
      // scored case_insensitive match), shared the same way.
      Query* rewrite = nullptr;
    };

    static SharedExpansions& sharedExpansions(
        Context& context, const MultiTermQuery& query) {
      return context.getOrCreateLogicalPlan<SharedExpansions>(query, [&]() {
        auto* shared = context.pool.make<SharedExpansions>();
        shared->memos =
            context.pool.make_span<ExpansionMemo>(context.numSegments());
        return shared;
      });
    }

    MultiTermQuery& query;
    CachedFieldInfo* cachedFieldInfo = nullptr;
    // Bound facts of the query's declared terms in term order, null for a
    // term no segment holds. Empty when expansions walk the dictionary.
    std::span<CachedTermInfo*> declaredTerms;
    float boost;
    bool canUseLazy;
    google::protobuf::Arena& memoArena;
    std::span<ExpansionMemo> expansionMemos;
    MultiTermBudget& budget;
    RequestMemTracker& memoryTracker;
    int32_t expansionCap;

  public:
    // The query's shared rewrite slot (see SharedExpansions::rewrite). The
    // logical plan cache is keyed by query alone, so a subclass keeps its
    // rewrite here rather than under its own plan type.
    static Query*& sharedRewrite(Context& context, const MultiTermQuery& query) {
      return sharedExpansions(context, query).rewrite;
    }

    // Test/bench force switch over the constant-score union scorers. AUTO is
    // the production policy. FORCE_EAGER always selects the eager scorer;
    // forced lazy modes require the lazy preconditions and retained-state
    // budget. Everything else stays eager. FORCE_ORDINAL is AUTO, except that
    // it skips the price wherever AUTO may verify candidates in the column.
    using ScorerMode = Query::PlanContext::MultiTermScorerMode;
    static inline ScorerMode scorerModeForTests = ScorerMode::AUTO;

    // Past this many terms AUTO abandons the all-live-cursors windowed scorer
    // for the heap scorer, whose per-term cost is one retained state instead
    // of a full cursor.
    static constexpr size_t MAX_LAZY_TERMS = 4096;
    // Retained-state budget for the heap scorer; expansions past it (term
    // ranges approaching the whole dictionary) fall back to the eager union.
    // Initial value, not yet measured against a real budget tradeoff.
    // Non-const so tests can pin the spill path without a quarter-million
    // term index.
    static inline size_t maxLazyStateBytes = 32u << 20;

    // Prices in point emissions of 0.8 ns (see PointsMaterialize), fitted from
    // forced arms of BM_StringFilter (1M docs, 2026-12-25). The union, from
    // scored queries under a 100-doc lead, which check next to nothing:
    static constexpr double UNION_TERM_POINTS = 10;     // terms of one doc: 13 with it
    static constexpr double UNION_POSTING_POINTS = 1;   // terms of 1%, 3% and 10% of the docs: 1.0
    static constexpr double UNION_DOCS_PER_POINT = 25;  // two terms of 45%: 24.5 docs per point
    // One check, from counts under a 1% lead: 8 to 13 over seven term sets and
    // ranges. Under a 10% lead it is 3 to 7, so there the union wins too often.
    static constexpr double ORDINAL_CHECK_POINTS = 10;
    // Setting one term's bit, from sets less ranges of 1000 terms: 3 in a
    // dictionary of 10,000 terms, 11 in one of 1M.
    static constexpr double ORDINAL_TERM_POINTS = 5;

    // ORing one term's postings into the bitset. Runs of docs take less than a
    // byte per posting, and decode as fast as they are small. A term in more
    // than a quarter of the docs is stored as words, which cost the same at
    // any density.
    static double unionPoints(const TermsEnum::PostingsState& state, int32_t maxDoc) {
      int64_t units = state.docFreq;
      if (state.docsEnd > state.docsStart) units = std::min(units, state.docsEnd - state.docsStart);
      double points = UNION_POSTING_POINTS * (double)units;
      if (state.docFreq > maxDoc / 4) points = std::min(points, (double)maxDoc / UNION_DOCS_PER_POINT);
      return UNION_TERM_POINTS + points;
    }

    static Query::PlanContext scorerBuildContext(
        const Query::Demand& demand,
        bool phraseDisableSortForTests = false,
        bool phraseDisableRepeatDedupForTests = false,
        bool phraseDisableShapesForTests = false) {
      return {
        .demand = demand,
        .multiTermScorerModeForTests = scorerModeForTests,
        .multiTermMaxLazyStateBytes = maxLazyStateBytes,
        .multiTermDisableDenseFillForTests = disableDenseFillForTests,
        .phraseDisableSortForTests = phraseDisableSortForTests,
        .phraseDisableRepeatDedupForTests =
            phraseDisableRepeatDedupForTests,
        .phraseDisableShapesForTests = phraseDisableShapesForTests,
      };
    }

    static Query::PlanContext scorerBuildContext(
        int64_t leadCost, bool phraseDisableSortForTests = false,
        bool phraseDisableRepeatDedupForTests = false,
        bool phraseDisableShapesForTests = false) {
      return scorerBuildContext(
          Query::Demand::fromLeadCost(leadCost),
          phraseDisableSortForTests,
          phraseDisableRepeatDedupForTests,
          phraseDisableShapesForTests);
    }

    Weight(Context& context, MultiTermQuery& query, int32_t flags, float multiplier)
      : Query::Weight(context, query, flags), query(query),
        boost(constantWhenScored(flags, multiplier)),
        canUseLazy((flags & (NEED_SCORES | ALLOW_PRUNING))
                     == (NEED_SCORES | ALLOW_PRUNING)
                   && scorerModeForTests != ScorerMode::FORCE_EAGER),
        memoArena(context.arena()),
        expansionMemos(sharedExpansions(context, query).memos),
        budget(context.multiTermBudget()),
        memoryTracker(context.planningContext().memoryTracker),
        expansionCap(query.capsExpansions()
            ? budget.maxExpansions() : std::numeric_limits<int32_t>::max()) {
      traits |= IS_CONSTANT_SCORING;  // every match scores the same
      cachedFieldInfo = context.getCachedFieldInfo(query.getField());
      // A resident dictionary is walked forward; a cached one would read a
      // block per term on demand, so the declared terms bind as a term query's.
      if (cachedFieldInfo != nullptr && cachedFieldInfo->staged() && query.maxExpansions == 0) {
        auto terms = query.declaredTerms();
        declaredTerms = context.pool.make_span<CachedTermInfo*>(terms.size());
        for (size_t i = 0; i < terms.size(); ++i) {
          declaredTerms[i] = context.getDeferredTermInfo(query, *cachedFieldInfo, terms[i], TERM_STATS | TERM_DOCS);
        }
      }
      if (cachedFieldInfo != nullptr && query.scansDictionary()) context.bindDictionaries(*cachedFieldInfo);
      // A disjoint count can supply completeness separately from bounded
      // first-K ranking, including when whole-membership caching is bypassed.
      if (needsScores() && !allowsPruning() && cachedFieldInfo != nullptr) {
        for (auto& segment : context.topReader.segments()) {
          auto* info = cachedFieldInfo->segInfos.at(segment);
          if (info != nullptr && info->hasDisjointTermPostings() && !segment.mayHaveDeletes()) {
            traits |= CAN_COMPOSE_EXACT_COUNT_TOPK;
            break;
          }
        }
      }
    }

  private:
    static ExpansionMode chooseAutoMode(
        size_t termCount, size_t maxStateBytes) {
      size_t maxStates =
          maxStateBytes / sizeof(TermsEnum::PostingsState);
      if (termCount > maxStates) return ExpansionMode::EAGER;
      if (termCount > MAX_LAZY_TERMS) return ExpansionMode::HEAP;
      return ExpansionMode::WINDOWED;
    }

    static ExpansionMode chooseMode(
        bool canUseLazy, const Query::PlanContext& buildContext,
        const ExpansionFacts& facts) {
      if (facts.hasBitset()) {
        return ExpansionMode::EAGER;
      }
      if (!canUseLazy) return ExpansionMode::EAGER;
      switch (buildContext.multiTermScorerModeForTests) {
        case ScorerMode::AUTO:
        case ScorerMode::FORCE_ORDINAL:
          return chooseAutoMode(
              facts.termCount,
              buildContext.multiTermMaxLazyStateBytes);
        case ScorerMode::FORCE_EAGER:
          return ExpansionMode::EAGER;
        case ScorerMode::FORCE_WINDOWED:
          return ExpansionMode::WINDOWED;
        case ScorerMode::FORCE_HEAP:
          return ExpansionMode::HEAP;
      }
      std::unreachable();
    }

    // Whether the segment's ordinal column gives each doc's one term, at an
    // address that needs no read. A cached column could add a cold read per
    // candidate, which is not priced.
    bool ordinalsAddressable(IndexReader::Segment& segment) const {
      auto* info = cachedFieldInfo == nullptr ? nullptr : cachedFieldInfo->segInfos.at(segment.ord);
      if (info == nullptr || !info->hasDisjointTermPostings()
          || !OrdColReader::Points::addressableByDoc(*info, segment.maxDoc())) return false;
      auto& core = segment.postingsReader().core();
      auto metadata = info->ordBlockMetadata(segment.maxDoc());
      return !core.isCached(info->ordColumn()->values()) && (!metadata || !core.isCached(metadata));
    }

    // Whether checking the consumer's candidates in the ordinal column beats
    // building the union.
    bool verifiesOrdinals(IndexReader::Segment& segment, const Query::PlanContext& context,
                          const ExpansionFacts& facts) const {
      if (context.membershipConsumption == Query::MembershipConsumption::WINDOWS
          || context.multiTermDisableDenseFillForTests
          || facts.hasBitset() || facts.termCount == 0
          || (context.multiTermScorerModeForTests != ScorerMode::AUTO
              && context.multiTermScorerModeForTests != ScorerMode::FORCE_ORDINAL)
          || !ordinalsAddressable(segment)) return false;
      facts.summarizeOrdinals(segment.maxDoc());
      if (context.multiTermScorerModeForTests == ScorerMode::FORCE_ORDINAL) return true;
      const auto& demand = context.demand;
      double candidates = (double)demand.candidates;
      if (demand.expectedCandidates >= 0) candidates = std::min(candidates, demand.expectedCandidates);
      double verify = PointsMaterialize::verifyPrice(candidates, demand, ORDINAL_CHECK_POINTS);
      if (!facts.contiguous()) {
        verify += ORDINAL_TERM_POINTS * (double)facts.termCount
            + PointsMaterialize::WORD_POINTS * (double)FixedBitSet::sizeInWords(facts.ordinalSpan());
      }
      return verify < facts.unionPoints
          + PointsMaterialize::WORD_POINTS * (double)FixedBitSet::sizeInWords(segment.maxDoc());
    }

    ExpansionMode selectMode(IndexReader::Segment& segment, const Query::PlanContext& context,
                             const ExpansionFacts& facts) const {
      ExpansionMode mode = chooseMode(canUseLazy, context, facts);
      return mode == ExpansionMode::EAGER && verifiesOrdinals(segment, context, facts)
          ? ExpansionMode::ORDINAL : mode;
    }

    static void addPostingsToBitset(
        FixedBitSet& bits, const TermsEnum::PostingsState& state) {
      DocsOnlyEnum docsEnum(state);
      docsEnum.intoBitSet(
          {bits.words, FixedBitSet::sizeInWords(bits.size())}, 0, bits.size());
    }

    // One accepted term competing for a capped expansion. `ord` is the
    // enumeration position, so equal document frequencies keep the lower term
    // and the selection is a pure function of the segment.
    struct TopTerm {
      TermsEnum::PostingsState state;
      size_t ord;
    };

    // Heap order with the weakest candidate (lowest docFreq, then highest
    // ord) on top.
    static bool strongerTerm(const TopTerm& a, const TopTerm& b) {
      if (a.state.docFreq != b.state.docFreq) {
        return a.state.docFreq > b.state.docFreq;
      }
      return a.ord < b.ord;
    }

    // Keep the `limit` accepted terms with the highest docFreq, returned in
    // term order. Only postings states are retained; no postings are decoded.
    static void selectTopTerms(
        FilteredTermsEnum& fenum, size_t limit, std::pmr::vector<TopTerm>& heap) {
      size_t ord = 0;
      while (fenum.next()) {
        TopTerm candidate{fenum.terms().docsState(), ord++};
        if (heap.size() < limit) {
          if (heap.size() == heap.capacity()) {
            heap.reserve(std::min(limit, std::max((size_t) 1, heap.capacity() * 2)));
          }
          heap.push_back(candidate);
          std::push_heap(heap.begin(), heap.end(), strongerTerm);
        } else if (strongerTerm(candidate, heap[0])) {
          std::pop_heap(heap.begin(), heap.end(), strongerTerm);
          heap.back() = candidate;
          std::push_heap(heap.begin(), heap.end(), strongerTerm);
        }
      }
      std::sort(heap.begin(), heap.end(),
                [](const TopTerm& a, const TopTerm& b) { return a.ord < b.ord; });
    }

    static ExpansionFacts* findExpansionFacts(
        const ExpansionMemo& memo, size_t maxLazyStateBytes) {
      for (ExpansionFacts* facts = memo.facts;
           facts != nullptr; facts = facts->next) {
        if (facts->maxLazyStateBytes == maxLazyStateBytes) return facts;
      }
      return nullptr;
    }

    static ExpansionFacts* countedFacts(const ExpansionMemo& memo) {
      for (auto* facts = memo.facts; facts != nullptr; facts = facts->next) {
        if (facts->counted) return facts;
      }
      return nullptr;
    }

    // The next declared term the segment holds, in term order, from the
    // postings its bind published.
    bool nextDeclaredState(IndexReader::Segment& segment, size_t& next,
                           TermsEnum::PostingsState& out) const {
      while (next < declaredTerms.size()) {
        auto* term = declaredTerms[next++];
        if (term == nullptr) continue;
        if (auto* state = term->postingsStates[segment.ord]) {
          out = *state;
          return true;
        }
        // Throws unless the segment lacks the term; builds no enum otherwise.
        term->useDocsEnum<DocsEnumTier::DOCS>(context.pool, segment);
      }
      return false;
    }

    bool fillExpansionMemo(
        MemPool& scratchPool, IndexReader::Segment& segment,
        const Query::PlanContext& buildContext) {
      assert(segment.ord >= 0
             && (size_t) segment.ord < expansionMemos.size());
      ExpansionMemo& memo = expansionMemos[(size_t) segment.ord];
      auto* facts = findExpansionFacts(memo, buildContext.multiTermMaxLazyStateBytes);
      if (facts != nullptr && facts->populated) return false;
      if (facts == nullptr) {
        facts = luxir::arenaCreate<ExpansionFacts>(
            memoArena, buildContext.multiTermMaxLazyStateBytes);
        facts->next = memo.facts;
        memo.facts = facts;
      }
      // Keep the record on failure, but never publish partial state.
      auto cleanup = scope_guard([&]() noexcept {
        if (!facts->populated) facts->statePool.rewind(facts->stateStart, 0);
      });

      size_t maxStates = buildContext.multiTermMaxLazyStateBytes
          / sizeof(TermsEnum::PostingsState);
      ChunkedArray<TermsEnum::PostingsState> states(facts->statePool, maxStates);
      uint64_t* bitWords = nullptr;
      size_t termCount = 0;
      int64_t sumDocFreq = 0;
      if (cachedFieldInfo != nullptr) {
        auto* fieldInfo = cachedFieldInfo->segInfos.at(segment.ord);
        if (fieldInfo != nullptr) {
          auto scratchGuard = scratchPool.rewindScopeGuard();
          FilteredTermsEnum* fenum = nullptr;
          if (declaredTerms.empty()) {
            auto* termsEnum = scratchPool.make<TermsEnum>(
                scratchPool, segment.postingsReader(), *fieldInfo);
            fenum = query.createFilteredEnum(scratchPool, *termsEnum);
            fenum->setAllowance(budget.scanAllowance());
          }
          int64_t unchargedPostings = 0;
          skipCount(SkipStats::multitermExpansions);
          std::optional<RequestMemResource> selectionMemory;
          if (query.maxExpansions > 0) {
            selectionMemory.emplace(memoryTracker, query.getField(), "multi-term selection");
          }
          std::pmr::vector<TopTerm> topTerms(
              selectionMemory ? &*selectionMemory : std::pmr::get_default_resource());
          if (query.maxExpansions > 0) {
            selectTopTerms(*fenum, (size_t) query.maxExpansions, topTerms);
          }
          size_t nextTop = 0;
          size_t nextDeclared = 0;
          auto nextState = [&](TermsEnum::PostingsState& out) {
            if (!fenum) return nextDeclaredState(segment, nextDeclared, out);
            if (query.maxExpansions > 0) {
              if (nextTop == topTerms.size()) return false;
              out = topTerms[nextTop++].state;
              return true;
            }
            if (!fenum->next()) return false;
            out = fenum->terms().docsState();
            return true;
          };
          TermsEnum::PostingsState state;
          while (nextState(state)) {
            termCount++;
            sumDocFreq += state.docFreq;
            if (termCount > (size_t)expansionCap) [[unlikely]] {
              budget.throwTooManyExpansions(query.describe());
            }
            unchargedPostings += state.docFreq;
            if (unchargedPostings >= MultiTermBudget::POSTINGS_SLICE) [[unlikely]] {
              if (!budget.chargePostings(unchargedPostings)) budget.throwPostings(query.describe());
              unchargedPostings = 0;
            }
            if (bitWords != nullptr) {
              FixedBitSet bits(bitWords, segment.maxDoc());
              addPostingsToBitset(bits, state);
              continue;
            }
            if (states.size() < maxStates) {
              states.push_back(state);
              continue;
            }

            size_t nWords = FixedBitSet::sizeInWords(segment.maxDoc());
            skipCount(SkipStats::multitermUnionBuilds);
            bitWords = google::protobuf::Arena::CreateArray<uint64_t>(
                &memoArena, nWords);
            memset(bitWords, 0, nWords * sizeof(uint64_t));
            FixedBitSet bits(bitWords, segment.maxDoc());
            for (const auto& retained : states.view()) {
              addPostingsToBitset(bits, retained);
            }
            addPostingsToBitset(bits, state);
            // No state views have escaped; return all heap blocks at spill.
            facts->statePool.rewind(facts->stateStart, 0);
          }
          if (fenum && fenum->stoppedAtVisitLimit()) {
            budget.throwTermsExamined(query.describe());
          }
          if (!budget.chargePostings(unchargedPostings)) {
            budget.throwPostings(query.describe());
          }
        }
      }

      // The request arena survives every segment-local pool rewind. Each
      // segment publishes into its preallocated ordinal memo.
      if (bitWords != nullptr) {
        facts->payload = BitsetPayload{bitWords};
      } else {
        facts->payload = states.view();
      }
      facts->sumDocFreq = sumDocFreq;
      facts->termCount = termCount;
      facts->matchState = termCount == 0 ? Query::MatchState::EMPTY
                                       : Query::MatchState::NONEMPTY;
      facts->populated = true;
      facts->counted = true;
      if (facts->released) {
        ++facts->refills;
        multitermExpansionRefills.fetch_add(1, std::memory_order_relaxed);
      }
      Signal::emit("multiTermExpanded", &query);
      return true;
    }

    const ExpansionFacts& expansionFacts(
        MemPool& scratchPool, IndexReader::Segment& segment,
        const Query::PlanContext& buildContext) {
      fillExpansionMemo(scratchPool, segment, buildContext);
      ExpansionFacts* facts = findExpansionFacts(
          expansionMemos[(size_t) segment.ord],
          buildContext.multiTermMaxLazyStateBytes);
      assert(facts != nullptr);
      return *facts;
    }

    FixedBitSet materializeEagerBitset(
        MemPool& targetPool, const ExpansionFacts& facts,
        int32_t maxDoc) {
      if (facts.matchState == Query::MatchState::EMPTY) {
        return FixedBitSet(nullptr, 0);
      }
      if (facts.hasBitset()) {
        return FixedBitSet(facts.bitWords(), maxDoc);
      }
      size_t nWords = FixedBitSet::sizeInWords(maxDoc);
      skipCount(SkipStats::multitermUnionBuilds);
      auto* words = (uint64_t*)targetPool.alloc(
          nWords * sizeof(uint64_t), alignof(uint64_t));
      memset(words, 0, nWords * sizeof(uint64_t));
      FixedBitSet bits(words, maxDoc);
      for (const auto& state : facts.states()) {
        addPostingsToBitset(bits, state);
      }
      return bits;
    }

    Query::Scorer* createOrdinalScorer(
        MemPool& targetPool, IndexReader::Segment& segment, const ExpansionFacts& facts) {
      const auto& field = *cachedFieldInfo->segInfos.at(segment.ord);
      auto& reader = segment.postingsReader();
      // The column is addressed by doc, so the docs bitmap stays unread.
      auto* column = targetPool.make<OrdColReader>(
          reader, field, reader.core().slice(field.ordColumn()->values(), PartKind::COLUMN).data());
      assert(facts.firstOrdinal >= 0 && facts.termCount == facts.states().size());
      uint64_t* accepted = nullptr;
      if (!facts.contiguous()) {
        auto words = targetPool.make_span<uint64_t>(FixedBitSet::sizeInWords(facts.ordinalSpan()));
        std::fill(words.begin(), words.end(), 0);
        for (const auto& state : facts.states()) {
          auto bit = (size_t)(state.termOrdinal - facts.firstOrdinal);
          words[bit >> 6] |= 1ULL << (bit & 63);
        }
        accepted = words.data();
      }
      skipCount(SkipStats::multitermOrdinalVerifies);
      // The column numbers terms from 1.
      return targetPool.make<OrdinalScorer>(*column, accepted, (uint32_t)facts.firstOrdinal + 1,
          (uint32_t)facts.ordinalSpan() - 1, segment.maxDoc(), boost);
    }

    Query::Scorer* createScorerFromPlan(
        MemPool& targetPool, IndexReader::Segment& segment,
        const ExpansionFacts& facts, ExpansionMode mode) {
      unused(facts.sumDocFreq);
      if (facts.matchState == Query::MatchState::EMPTY) return nullptr;
      int32_t maxDoc = segment.maxDoc();
      if (mode == ExpansionMode::EAGER) {
        return targetPool.make<MultiTermQuery::Scorer>(
            materializeEagerBitset(targetPool, facts, maxDoc), maxDoc, boost);
      }
      if (mode == ExpansionMode::ORDINAL) return createOrdinalScorer(targetPool, segment, facts);
      const ExpansionFacts::States& states = facts.states();
      assert(facts.termCount == states.size());
      if (mode == ExpansionMode::HEAP) {
        auto enums = targetPool.make_span<DocsOnlyEnum*>(facts.termCount);
        std::fill(enums.begin(), enums.end(), nullptr);
        auto heap = targetPool.make_span<uint64_t>(facts.termCount);
        auto windowBits = targetPool.make_span<uint64_t>(
            (size_t) UnionHeapScorer::WINDOW_WORDS);
        return targetPool.make<UnionHeapScorer>(
            states, enums, heap, windowBits, targetPool, maxDoc, boost);
      }
      if (mode == ExpansionMode::WINDOWED) {
        static_assert(std::is_trivially_destructible_v<DocsOnlyEnum>);
        auto* docsEnums = (DocsOnlyEnum*) targetPool.alloc(
            facts.termCount * sizeof(DocsOnlyEnum), alignof(DocsOnlyEnum));
        auto* nextEnum = docsEnums;
        for (const auto& state : states) {
          new (nextEnum++) DocsOnlyEnum(state);
        }
        auto windowBits =
            targetPool.make_span<uint64_t>((size_t) UnionLazyScorer::WINDOW_WORDS);
        return targetPool.make<UnionLazyScorer>(
            std::span(docsEnums, facts.termCount), windowBits, maxDoc, boost);
      }
      std::unreachable();
    }

    class Supplier final : public Query::ScorerSupplier {
      Weight& weight;
      IndexReader::Segment& segment;
      MemPool& scratchPool;

      struct BulkState : BulkBuildState {
        Query::PlanContext context;

        BulkState(Supplier& supplier, BulkUse use)
          : BulkBuildState{&supplier},
            context(Weight::scorerBuildContext(Query::Demand::fromLeadCost(
                std::numeric_limits<int64_t>::max(), use))) {}
      };

      static Query::ScorerShape shapeFor(
          Query::MatchState matchState, ExpansionMode mode,
          const Query::PlanContext& planContext) {
        bool verifies = mode == ExpansionMode::ORDINAL;
        bool fills = verifies || (mode == ExpansionMode::EAGER
            && !planContext.multiTermDisableDenseFillForTests);
        return {
          .matchState = matchState,
          .directKind = Query::DirectScorerKind::OTHER,
          .reportedTwoPhase = Query::ReportedTwoPhase::NO,
          .windowFillClause = fills ? Query::ClauseShape::DIRECT : Query::ClauseShape::NONE,
          .termDisjunctionClause = Query::ClauseShape::NONE,
          .termConjunctionClause = Query::ClauseShape::NONE,
          .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
          .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
          .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
          .membershipConsumption = verifies || (fills
                  && planContext.membershipConsumption == Query::MembershipConsumption::CANDIDATES)
              ? Query::MembershipConsumption::CANDIDATES
              : Query::MembershipConsumption::WINDOWS,
        };
      }

      class Plan final : public Query::ScorerPlan {
        Supplier& supplier;
        const ExpansionFacts& facts;
        ExpansionMode mode;

      protected:
        Query::Scorer* buildScorer(MemPool& targetPool) override {
          return supplier.weight.createScorerFromPlan(
              targetPool, supplier.segment, facts, mode);
        }

      public:
        [[gnu::cold]] bool supportsReset() const noexcept override {
          return unscoredResetUse() && !supplier.weight.needsScores()
              && (mode == ExpansionMode::EAGER || mode == ExpansionMode::ORDINAL);
        }

        Plan(Supplier& supplier, const Query::PlanContext& planContext,
             const Query::ScorerShape& shape, int64_t cost,
             const ExpansionFacts& facts, ExpansionMode mode)
          : Query::ScorerPlan(planContext, shape, cost),
            supplier(supplier), facts(facts), mode(mode) {}
      };

    public:
      Supplier(Weight& weight, IndexReader::Segment& segment,
               MemPool& scratchPool)
        : weight(weight), segment(segment), scratchPool(scratchPool) {}

      int64_t cost() override {
        auto* facts = countedFacts(weight.expansionMemos[(size_t) segment.ord]);
        if (disableTruthfulCostForTests || facts == nullptr) {
          return segment.maxDoc();
        }
        return std::min<int64_t>(facts->sumDocFreq, segment.maxDoc());
      }

      MembershipWork membershipWork(int32_t maxDoc) override {
        double matches = (double)std::min<int64_t>(cost(), maxDoc);
        // Reposition is available only for the eager and ordinal arms.
        return {matches, 4 * matches, 0, 32, 64};
      }

      Query::ScorerShape describeScorer(
          const Query::PlanContext& buildContext) const override {
        Query::MatchState matchState = Query::MatchState::UNKNOWN;
        ExpansionFacts* facts = findExpansionFacts(
            weight.expansionMemos[(size_t) segment.ord],
            buildContext.multiTermMaxLazyStateBytes);
        if (facts != nullptr && !facts->populated) facts = nullptr;
        if (weight.cachedFieldInfo == nullptr
            || weight.cachedFieldInfo->segInfos.at(segment.ord) == nullptr) {
          matchState = Query::MatchState::EMPTY;
        } else if (facts != nullptr) {
          matchState = facts->matchState;
        }
        if (facts != nullptr) {
          return shapeFor(matchState, weight.selectMode(segment, buildContext, *facts), buildContext);
        }
        bool eagerGuaranteed = !weight.canUseLazy
            || buildContext.multiTermScorerModeForTests
                == ScorerMode::FORCE_EAGER;
        Query::ScorerShape shape = shapeFor(
            matchState, eagerGuaranteed ? ExpansionMode::EAGER : ExpansionMode::WINDOWED, buildContext);
        if (!weight.canUseLazy) return shape;
        switch (buildContext.multiTermScorerModeForTests) {
          case ScorerMode::FORCE_WINDOWED:
          case ScorerMode::FORCE_HEAP:
          case ScorerMode::FORCE_EAGER:
            return shape;
          case ScorerMode::AUTO:
          case ScorerMode::FORCE_ORDINAL:
            // Retained-state overflow may switch AUTO to the eager scorer,
            // which fills windows; keep the answer open until the expansion
            // facts record the actual representation.
            unused(buildContext.multiTermMaxLazyStateBytes);
            if (!buildContext.multiTermDisableDenseFillForTests) {
              shape.windowFillClause = Query::ClauseShape::UNKNOWN;
            }
            return shape;
        }
        std::unreachable();
      }

      Query::UnresolvedSupplierCause unresolvedScorerCause(
          const Query::PlanContext& buildContext) const override {
        return describeScorer(buildContext).hasUnknown()
            ? Query::UnresolvedSupplierCause::MULTITERM
            : Query::UnresolvedSupplierCause::NONE;
      }

      bool fillExpansionMemo(
          const Query::PlanContext& buildContext) override {
        return weight.fillExpansionMemo(
            scratchPool, segment, buildContext);
      }

      Query::ScorerPlan* resolve(
          MemPool& planPool,
          const Query::PlanContext& planContext) override {
        const ExpansionFacts& facts = weight.expansionFacts(
            planPool, segment, planContext);
        ExpansionMode mode = weight.selectMode(segment, planContext, facts);
        return planPool.make<Plan>(
            *this, planContext,
            shapeFor(facts.matchState, mode, planContext), cost(),
            facts, mode);
      }

      Query::PlanContext makePlanContext(
          const Query::Demand& demand) const override {
        return Weight::scorerBuildContext(demand);
      }

      BulkPlan planBulk(
          BulkUse use, const BulkScorerContext& bulkContext) override {
        if (bulkContext.requireConstantCount) {
          auto shortcut = weight.countShortcut(segment, nullptr);
          if (shortcut.how == CountHow::METADATA) {
            return {BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
                    BulkAnswer::NO, nullptr, shortcut.maxMatches};
          }
          if (shortcut.how != CountHow::INDEX_WALK) return {};
          const ExpansionFacts& facts = weight.expansionFacts(
              scratchPool, segment, Weight::scorerBuildContext(
                  Query::Demand::fromLeadCost(
                      std::numeric_limits<int64_t>::max(), use)));
          return {BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
                  BulkAnswer::NO, nullptr, facts.sumDocFreq};
        }
        // Keep pruned consumers on the lazy union. Eager consumers already
        // pay to materialize membership, so preserve that set through COUNT
        // and window collection instead of enumerating its bits again.
        if (weight.canUseLazy || bulkContext.requireFilterConsumption) {
          return {};
        }
        auto* state = scratchPool.make<BulkState>(*this, use);
        return {
          BulkAnswer::YES, BulkAnswer::YES, BulkAnswer::NO,
          BulkAnswer::NO, state, -1, WindowFilterConsumption::NO,
        };
      }

      [[gnu::cold]] bool bulkStateSupportsReposition(const BulkBuildState& state) const noexcept override {
        assert(state.owner == this);
        const auto& plan = static_cast<const BulkState&>(state);
        return !weight.needsScores() && isMembershipWindowUse(plan.context.demand.horizon);
      }

      BulkScorer* buildBulk(
          MemPool& targetPool, const BulkPlan& plan) override {
        assert(plan.available == BulkAnswer::YES);
        assert(!plan.hasConstantCount());
        assert(plan.buildState != nullptr && plan.buildState->owner == this);
        const auto& state = *static_cast<const BulkState*>(plan.buildState);
        const ExpansionFacts& facts = weight.expansionFacts(
            targetPool, segment, state.context);
        FixedBitSet bits = weight.materializeEagerBitset(
            targetPool, facts, segment.maxDoc());
        auto* docs = luxir::arenaCreate<BitDocSet>(weight.memoArena, bits);
        return targetPool.make<DocSetBulkScorer>(
            targetPool, docs, bits.size(), weight.boost);
      }

    };

  public:
    // Disjoint postings make the expansion's docFreq sum exact. A cold sum
    // needs a dictionary walk; a resident sum needs only metadata. Deletes
    // and domains still need iteration.
    CountShortcut countShortcutImpl(IndexReader::Segment& segment,
                                DocSet* domain) override {
      auto* info = cachedFieldInfo == nullptr ? nullptr
          : cachedFieldInfo->segInfos.at(segment.ord);
      if (!info) return {0, CountHow::METADATA};
      if (info->hasDisjointTermPostings()) {
        if (auto* facts = countedFacts(expansionMemos[(size_t) segment.ord])) {
          return countBound(segment, domain, facts->sumDocFreq, CountHow::METADATA);
        }
        auto shortcut = countBound(segment, domain, info->docsWithField, CountHow::INDEX_WALK);
        if (shortcut.how == CountHow::INDEX_WALK) shortcut.resolver = this;
        return shortcut;
      }
      int64_t bound = segment.maxDoc();
      if (info->flags & FieldType::INDEX_DOCS) {
        bound = info->type == FieldType::STRING || info->type == FieldType::ID
            ? info->docsWithField : std::min<int64_t>(bound, info->indexedTotals().sumDocFreq);
      }
      return countBound(segment, domain, bound);
    }

    Query::ScorerSupplier* scorerSupplierImpl(
        MemPool& targetPool, IndexReader::Segment& segment,
        Query::SupplierExecutionMode executionMode) override {
      unused(executionMode);
      return targetPool.make<Supplier>(*this, segment, targetPool);
    }

    Query::Scorer* createScorerImpl(
        MemPool& targetPool, IndexReader::Segment& segment) override {
      auto* supplier = scorerSupplier(targetPool, segment);
      Query::PlanContext planContext = scorerBuildContext(
          std::numeric_limits<int64_t>::max());
      return supplier->resolve(targetPool, planContext)->build(targetPool);
    }

    bool hasReleasableSegmentState() const noexcept override { return true; }

    void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
      for (auto* facts = expansionMemos[(size_t)segment.ord].facts;
           facts != nullptr; facts = facts->next) {
        if (!facts->populated || facts->hasBitset()) continue;
        facts->payload = ExpansionFacts::States{};
        facts->statePool.rewind(facts->stateStart, 0);
        facts->populated = false;
        facts->released = true;
      }
    }

    // Read after segment tasks drain; each segment updates only its own facts.
    uint64_t expansionRefillsForTests() const {
      uint64_t total = 0;
      for (const auto& memo : expansionMemos) {
        for (auto* facts = memo.facts; facts != nullptr; facts = facts->next) {
          total += facts->refills;
        }
      }
      return total;
    }

    bool expansionMemoUsesBitsetForTests(
        const IndexReader::Segment& segment) const {
      ExpansionFacts* facts =
          expansionMemos[(size_t) segment.ord].facts;
      return facts != nullptr && facts->populated && facts->hasBitset();
    }

    size_t expansionMemoRetainedStatesForTests(
        const IndexReader::Segment& segment) const {
      ExpansionFacts* facts =
          expansionMemos[(size_t) segment.ord].facts;
      assert(facts != nullptr);
      return facts->hasBitset() ? 0 : facts->states().size();
    }

    size_t expansionMemoPoolBytesForTests(
        const IndexReader::Segment& segment) const {
      auto* facts = expansionMemos[(size_t)segment.ord].facts;
      assert(facts != nullptr);
      const auto& pool = facts->statePool;
      size_t bytes = pool.allocatedSize();
      for (size_t i = (size_t)pool.bufferIdx + 1; i < pool.buffers.size(); i++) {
        bytes += pool.bufferSize(pool.buffers[i]);
      }
      return bytes;
    }

    size_t expansionMemoHeapBytesForTests(
        const IndexReader::Segment& segment) const {
      size_t bytes = 0;
      for (auto* facts = expansionMemos[(size_t)segment.ord].facts;
           facts != nullptr; facts = facts->next) {
        const auto& pool = facts->statePool;
        bytes += pool.allocatedSize() - MemPool::STATIC_BUFFER_SIZE;
        // allocatedSize() excludes spare blocks kept after a rewind.
        for (size_t i = (size_t)pool.bufferIdx + 1; i < pool.buffers.size(); i++) {
          bytes += pool.bufferSize(pool.buffers[i]);
        }
      }
      return bytes;
    }
  };
};

} // namespace luxir
