// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "DocSetBulkScorer.h"
#include "MultiTermBudget.h"
#include "PointsMaterialize.h"
#include "PostingsUnion.h"
#include "Query.h"
#include "QueryPrep.h"
#include "QueryStats.h"
#include "luxir/reader/FilteredTermsEnum.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/search/DocSet.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/util/screaming.h"
#include "luxir/util/Signal.h"
#include "CatalogPredicates.h"

namespace luxir {

// Base for constant-score queries that union postings from multiple terms in
// one field. Subclasses provide the filtered term iterator.
class PrefixFrequency;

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
  static inline std::atomic<uint64_t> unfilledMemoVetoesForTests = 0;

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
  virtual TermInterval dictionaryInterval(std::string& /* successor */) const { return {}; }
  virtual const AutomatonQuery* dictionaryCover() const { return nullptr; }
  DictionaryBindings bindDictionaryScan(Context& context, CachedFieldInfo& info, bool readerWide = false) const;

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
  // terms the request names. Bind staged dictionary views before scanning.
  virtual bool scansDictionary() const { return false; }

  void declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                    float multiplier) const override;

  Weight* createWeight(Context& context, int32_t flags,
                       float multiplier = 1.0f) override;
  PrefixFrequency declareFrequency(Context& context);
  // A membership witness can stop at the first term. A visitor or an
  // operator limit requires the full scan before the reading is admitted.
  bool findsAnyTerm(Context& context, std::optional<std::function_ref<void(std::string_view)>> visit = {});
  // Dictionary existence alone needs one witness and no expansion admission.
  std::optional<bool> termWitness(Context& context);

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
      assert(windowStart >= 0 && windowEnd >= windowStart && windowEnd <= bits.size());
      if (maxDoc != 0) bits.orRange(windowBits, windowStart, windowEnd);  // 0 when exhausted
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

    // The expansion of one segment: every accepted list is either gathered
    // into a bitset or keeps the state a cursor starts from, and `complete`
    // says the bitset alone is the union. The retained-state budget changes
    // which lists keep a state, so the named segment memo keeps an
    // exact-budget entry rather than letting the first test context win.
    // EAGER/ORDINAL/WINDOWED/HEAP is selected per resolve and exists only
    // in ScorerPlan.
    struct ExpansionFacts final : UnionGatherer {
      using States = ExpansionStates;
      MemPool statePool;
      MemPool::save_point stateStart = statePool.getSavePoint();
      bool populated = false;
      bool counted = false; // Scalar facts survive membership payload release.
      bool released = false;
      uint64_t refills = 0;
      States states;
      std::shared_ptr<RAMBitDocSet> gathered;  // Unchanged once complete; the filter cache may share it.
      size_t gatheredCharge = 0;               // Request memory taken for it.
      bool complete = false;
      int64_t statePostings = 0;
      double active = -1;     // See activeLists().
      int64_t sumDocFreq = 0;
      // What verifying candidates needs, filled from the states on first use:
      // a query that never asks must not pay for it per term.
      double unionPoints = -1;   // decoding every accepted term's postings
      int64_t firstOrdinal = 0;  // the accepted 0-based term ordinals
      int64_t lastOrdinal = -1;
      size_t termCount = 0;
      int32_t maxDoc;
      size_t segmentOrd;
      size_t maxLazyStateBytes;
      FilterCache::Use* use = nullptr;  // Shares the gathered set; null when this fill does not.
      bool timed = false;               // The set may go to the filter cache, which asks for its price.
      uint64_t nanos = 0;               // Then what the dictionary and the postings took so far.
      Query::MatchState matchState = Query::MatchState::EMPTY;
      ExpansionFacts* next = nullptr;
      RequestMemTracker& memory;
      std::string_view field;

      ExpansionFacts(Sharing& sharing, IndexReader::Segment& segment, size_t maxLazyStateBytes,
                     RequestMemTracker& memory, std::string_view field)
        : UnionGatherer(sharing), maxDoc(segment.maxDoc()), segmentOrd((size_t) segment.ord),
          maxLazyStateBytes(maxLazyStateBytes), memory(memory), field(field) {}

      ~ExpansionFacts() { memory.release(gatheredCharge); }

      FineClock::time_point startTiming() const {
        return timed ? FineClock::now() : FineClock::time_point{};
      }

      void stopTiming(FineClock::time_point started) {
        if (!timed) return;
        nanos += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            FineClock::now() - started).count();
      }

      bool tryChargeGathered(Sharing::Write&) {
        size_t bytes = RAMBitDocSet::ramBytesForSize(maxDoc);
        if (gatheredCharge == 0 && memory.tryCharge(bytes)) gatheredCharge = bytes;
        return gatheredCharge != 0;
      }

      bool tryChargeGathered() {
        if (gatheredCharge != 0) return true;
        Sharing::Write write(sharing);
        return tryChargeGathered(write);
      }

      bool hasRoomToGather() const {
        return gatheredCharge != 0 || memory.hasRoom(RAMBitDocSet::ramBytesForSize(maxDoc));
      }

      std::span<uint64_t> gatheredWords(Sharing::Write&) {
        if (gathered == nullptr) {
          if (gatheredCharge == 0) {
            size_t bytes = RAMBitDocSet::ramBytesForSize(maxDoc);
            memory.charge(bytes, "multi-term union", field);
            gatheredCharge = bytes;
          }
          skipCount(SkipStats::multitermUnionBuilds);
          gathered = std::make_shared<RAMBitDocSet>(maxDoc);
        }
        return {gathered->mutableBits().words, FixedBitSet::sizeInWords(maxDoc)};
      }

      void summarizeOrdinals() {
        if (unionPoints >= 0) return;
        Sharing::Write write(sharing);
        double points = 0;
        int64_t low = std::numeric_limits<int64_t>::max();
        int64_t high = -1;
        for (const auto& state : states) {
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

      // Lists that still have a state join the ones gathered before. This
      // writes what the other scorers of the memo read, so a memo has one
      // consumer at a time (see ExpansionMemo).
      void gatherLists(Sharing::Write& write) {
        auto started = startTiming();
        auto words = gatheredWords(write);
        ReadRequestPoll check;
        for (const auto& state : states) {
          check();
          gatherUnionPostings(state, words, maxDoc);
        }
        complete = true;
        stopTiming(started);
      }

      BitDocSet& gatherAll() {
        assert(complete || !sharing.shared);
        if (!complete) {
          if (sharing.shared) throw std::logic_error("cannot gather a shared expansion");
          Sharing::Write write(sharing);
          gatherLists(write);
          offer();
        }
        return *gathered;
      }

      const uint64_t* tryGatherAll() override {
        assert(populated);  // Dropped facts would make an empty set.
        if (sharing.shared) return complete ? gathered->bits().words : nullptr;
        return populated && (complete || tryChargeGathered()) ? gatherAll().bits().words : nullptr;
      }

      void offer() {
        if (use != nullptr && use->takesOffer(segmentOrd)) share();
      }

      // The filter cache shares the bitset itself. A set that is smaller as an
      // array goes in as one, if the request has the memory to make it.
      void share(FilterCache::Probe* probe = nullptr) {
        // The lists bound the number of members, mostly well enough.
        int32_t limit = DocSetBuilder::arrayLimitFor(maxDoc);
        int32_t most = sumDocFreq <= limit ? (int32_t) sumDocFreq : gathered->card();
        if (most > limit) {
          use->offerShared(segmentOrd, gathered, nanos, probe);
          return;
        }
        size_t bytes = DocSetBuilder::estimateBytes(maxDoc, most);
        if (!memory.tryCharge(bytes)) return;
        auto release = scope_guard([&]() noexcept { memory.release(bytes); });
        use->offerShared(segmentOrd, DocSetBuilder::toArray(gathered->bits(), most), nanos, probe);
      }

      // The dictionary was read and its lists were left to cursors, which a
      // repeated request pays again. The time up to here is charged to the
      // key; what the cursors will cost is not. Once the charges reach the
      // price of gathering, gather for the next requests.
      void invest(Sharing::Write& write) {
        auto probe = use->probeUnfinished(
            segmentOrd, FilterCache::Work::nanoseconds((double) nanos),
            (double) gatherCost() * NANOS_PER_POSTING);
        if (probe.kind() != FilterCache::Probe::Kind::BUILD || !tryChargeGathered(write)) return;
        gatherLists(write);
        share(&probe);
      }

      // More costs in postings: consulting a cursor for a window, and taking it
      // from the heap and back.
      static constexpr int64_t CURSOR_COST = 3;
      static constexpr int64_t HEAP_COST = 40;

      // Gathering reads every posting of the states once, and clears and
      // searches the bitset at the price of a posting for two cache lines.
      int64_t gatherCost() const {
        return statePostings + (int64_t) states.size() * LIST_COST + maxDoc / 1024;
      }

      // Gathering the lists after so many windows of the cursors, if as many as
      // leastLeft remain in the segment.
      struct Gathering {
        int32_t cursorWindows = 0;
        int32_t leastLeft = 0;
      };

      // The part of the windows that cost what gathering does by which that
      // price can be wrong, and for which a consumer that may stop early keeps
      // the cursors. Measured with optional clauses, some read to the end and
      // some left early.
      static constexpr double UNCERTAIN = 0.25;

      // How many lists have docs in an average window.
      double activeLists() {
        if (active < 0) {
          Sharing::Write write(sharing);
          double perWindow = 1.0 / (maxDoc / DocsEnumMeta::L1_DOCS + 1);
          active = 0;
          for (const auto& state : states) {
            // Close to 1 - exp(-x).
            double x = std::min((double) state.docFreq * perWindow, 3.4);
            active += 12 * x / (12 + x * (6 + x));
          }
        }
        return active;
      }

      // A consumer that is certain to read clearly more windows than cost what
      // gathering does gets the bitset at once: one that reads every window, or
      // a prefix of the matches alone. What others will read is an estimate
      // that can be far off, so the cursors serve a part of those windows
      // first. Where that part is less than a window, in small segments, there
      // is little to lose. If fewer windows are expected the cursors stay for
      // twice what they may cost, in case the consumer reads on.
      Gathering whenToGather(const Query::PlanContext& context, bool heap) {
        const auto& demand = context.demand;
        double all = maxDoc / DocsEnumMeta::L1_DOCS + 1;
        double postings = (double) statePostings / all;
        double expected = all;
        bool certain = demand.drains;
        if (demand.drains) {
          expected = (double) (std::min<int64_t>(demand.span, maxDoc) / DocsEnumMeta::L1_DOCS + 1);
        } else if (demand.expectedWindows >= 0) {
          expected = demand.expectedWindows;
        } else if (context.prefixSpan <= maxDoc) {
          // A window starts at a match.
          expected = ((double) context.prefixSpan / DocsEnumMeta::L1_DOCS + 1) * postings / (1 + postings);
          certain = !context.prefixUncertain;
        }
        expected = std::min(expected, (double) demand.candidates);
        double lists = heap ? activeLists() * HEAP_COST : (double) states.size() * CURSOR_COST;
        double window = postings + lists + activeLists() * BLOCK_COST;
        double worthIt = (double) gatherCost() / window;
        bool gathers = expected >= worthIt * (1 + UNCERTAIN);
        if (gathers && certain) return {};
        double kept = worthIt * (gathers ? UNCERTAIN : 2);
        // What gathering costs is lost if the consumer stops soon after, so as
        // much has to be left to win. A sparse union skips windows.
        double left = 2 * worthIt * (1 + postings) / postings;
        return {(int32_t) std::min(kept, all), (int32_t) std::min(left, all)};
      }

      void drop(Sharing::Write&) noexcept {
        states = {};
        gathered.reset();
        memory.release(std::exchange(gatheredCharge, 0));
        complete = false;
        statePostings = 0;
        active = -1;
        statePool.rewind(stateStart, 0);
        populated = false;
      }
    };

    // Segment tasks use distinct slots; preparation precedes dispatch and
    // facet bucket bindings sharing a weight run serially. Several threads may
    // use the same (query, segment) only between shareSegment and
    // unshareSegment: the owner freezes the slot, and nothing in it changes.
    // Outside of that, until the executor releases the segment, populated facts
    // change only by gathering the lists that still have a state, which leaves
    // the union and every scorer built over it as they were, and by caches of
    // sums.
    struct ExpansionMemo {
      // What the first supplier read, for all later ones of the request: a set that
      // reaches the filter cache in between leaves out deleted docs, and a scorer
      // opened again could find nothing where the first one had matches.
      enum class Source : uint8_t { UNDECIDED, MEMO, RETAINED, EMPTY };
      UnionGatherer::Sharing sharing;
      ExpansionFacts* facts = nullptr;
      Source source = Source::UNDECIDED;
      DocSet* retained = nullptr;  // Pinned by the request's filter use.
      // Where the docs lists of the scan's terms are, for a cached field (see adviseDocs). Empty: not known.
      std::span<const TermsEnum::DocsSpan> docsSpans;
      bool docsPlanned = false;
      bool docsRunOnly = false;  // pin them one run at a time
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
    DictionaryBindings dictionaries;
    // Bound facts of the query's declared terms in term order, null for a
    // term no segment holds. Empty when expansions walk the dictionary.
    std::span<CachedTermInfo*> declaredTerms;
    float boost;
    bool canUseLazy;
    google::protobuf::Arena& memoArena;
    std::span<ExpansionMemo> expansionMemos;
    MultiTermBudget& budget;
    RequestMemTracker& memoryTracker;
    IndexReader& reader;
    // Membership shared with the filters that name the same terms. Null when
    // the request names every term itself, as looking those up is cheap, and
    // for terms that nobody asked for before.
    FilterCache::Use* use = nullptr;
    int32_t expansionCap;

    // Finds the docs lists that the scan will read in each segment and asks for them without waiting.
    void adviseDocs(Context& context);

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
    // Clearing a bitset over this many docs costs about as much as capturing
    // one retained state and opening its cursor.
    static constexpr size_t DOCS_PER_STATE = 12000;
    static constexpr double NANOS_PER_POSTING = 1;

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
        .multiTermScorerMode = scorerModeForTests,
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
        reader(context.topReader),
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
      if (cachedFieldInfo != nullptr && query.scansDictionary()) {
        dictionaries = query.bindDictionaryScan(context, *cachedFieldInfo);
        auto* cache = reader.filterCache();
        if (cache != nullptr && cache->enabled() && scorerModeForTests == ScorerMode::AUTO) {
          constexpr auto LANE = FilterCache::AdmissionLane::EXPANSION;
          use = context.planningContext().getFilterUse(query, LANE);
          if (use != nullptr && !use->known(LANE)) use = nullptr;
        }
        if (cachedFieldInfo->staged()) adviseDocs(context);
      }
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

    struct Choice {
      ExpansionMode mode;
      ExpansionFacts::Gathering gathering = {};
    };

    // A resolved plan takes the memory for a bitset; a description only asks.
    Choice choose(
        IndexReader::Segment& segment, const Query::PlanContext& buildContext,
        ExpansionFacts& facts, bool resolves) const {
      if (facts.complete) return {ExpansionMode::EAGER};
      if (!canUseLazy) {
        assert(!facts.sharing.shared || facts.matchState == Query::MatchState::EMPTY);
        return {verifiesOrdinals(segment, buildContext, facts) ? ExpansionMode::ORDINAL : ExpansionMode::EAGER};
      }
      if (facts.states.empty()) return {ExpansionMode::WINDOWED};  // No term matches.
      constexpr int32_t NEVER = std::numeric_limits<int32_t>::max();
      switch (buildContext.multiTermScorerMode) {
        case ScorerMode::AUTO:
        case ScorerMode::FORCE_ORDINAL: {
          auto mode = chooseAutoMode(
              facts.states.size(),
              buildContext.multiTermMaxLazyStateBytes);
          if (facts.sharing.shared) return {mode};
          auto gathering = facts.whenToGather(buildContext, mode == ExpansionMode::HEAP);
          // Without the memory for a bitset the cursors do.
          if (facts.cursorWindows >= gathering.cursorWindows
              && (resolves ? facts.tryChargeGathered() : facts.hasRoomToGather())) {
            return {ExpansionMode::EAGER};
          }
          return {mode, gathering};
        }
        case ScorerMode::FORCE_EAGER:
          return {facts.sharing.shared ? ExpansionMode::WINDOWED : ExpansionMode::EAGER, {NEVER}};
        case ScorerMode::FORCE_WINDOWED:
          return {ExpansionMode::WINDOWED, {NEVER}};
        case ScorerMode::FORCE_HEAP:
          return {ExpansionMode::HEAP, {NEVER}};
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
    // building the union. That takes the ordinal, and so the state, of every
    // term.
    bool verifiesOrdinals(IndexReader::Segment& segment, const Query::PlanContext& context,
                          ExpansionFacts& facts) const {
      auto mode = context.multiTermScorerMode;
      if (context.membershipConsumption == Query::MembershipConsumption::WINDOWS
          || context.multiTermDisableDenseFillForTests
          || facts.termCount == 0 || facts.states.size() != facts.termCount
          || (mode != ScorerMode::AUTO && mode != ScorerMode::FORCE_ORDINAL)
          || !ordinalsAddressable(segment)) return false;
      facts.summarizeOrdinals();
      if (mode == ScorerMode::FORCE_ORDINAL) return true;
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
        if (auto* state = term->docsState((size_t)segment.ord)) {
          out = *state;
          return true;
        }
      }
      return false;
    }

    // What a caller wants of an expansion: to read the members, the set of them
    // to keep, or only the sum of the document frequencies.
    enum class Wants : uint8_t { MEMBERS, SET, SUM };

    bool fillExpansionMemo(
        MemPool& scratchPool, IndexReader::Segment& segment,
        const Query::PlanContext& buildContext, FilterCache::Use* use, Wants wants) {
      assert(segment.ord >= 0
             && (size_t) segment.ord < expansionMemos.size());
      ExpansionMemo& memo = expansionMemos[(size_t) segment.ord];
      auto* facts = findExpansionFacts(memo, buildContext.multiTermMaxLazyStateBytes);
      if (facts != nullptr && facts->populated) return false;
      UnionGatherer::Sharing::Write write(memo.sharing);
      if (memo.sharing.shared) throw std::logic_error("an expansion was missing at the segment fork");
      if (facts == nullptr) {
        facts = luxir::arenaCreate<ExpansionFacts>(
            memoArena, memo.sharing, segment, buildContext.multiTermMaxLazyStateBytes, memoryTracker, query.getField());
        facts->next = memo.facts;
        memo.facts = facts;
      }
      // Keep the record on failure, but never publish partial state.
      auto cleanup = scope_guard([&]() noexcept {
        if (!facts->populated) facts->drop(write);
      });

      if (use != nullptr && wants != Wants::SUM && use->cardinality((size_t) segment.ord) == segment.maxDoc()) {
        // Every doc has one of the terms; the cache keeps no set for that.
        auto words = facts->gatheredWords(write);
        std::ranges::fill(words, ~0ULL);
        if (segment.maxDoc() % 64 != 0) words.back() >>= 64 - segment.maxDoc() % 64;
        facts->complete = facts->populated = facts->counted = true;
        facts->sumDocFreq = segment.maxDoc();
        facts->matchState = Query::MatchState::NONEMPTY;
        return true;
      }
      facts->use = use;
      facts->timed = use != nullptr || wants == Wants::SET;
      facts->nanos = 0;
      auto started = facts->startTiming();
      // Setting the docs of a list without a full block costs less than
      // keeping its state, so past a few lists (as many as pay for clearing a
      // bitset) those are gathered as the dictionary is read, and only the
      // longer ones keep a state. Unless few terms are left then: reading the
      // retained lists would cost more than that saves. A forced lazy mode
      // keeps every state, and so does a request without memory for a bitset.
      // So does a filter that may check its candidates in the ordinal column:
      // the caller that comes first does not know how many there will be.
      size_t maxStates = buildContext.multiTermMaxLazyStateBytes
          / sizeof(TermsEnum::PostingsState);
      size_t startAt = maxStates;
      bool gathers = canUseLazy ? buildContext.multiTermScorerMode == ScorerMode::AUTO
          : wants == Wants::SET || !ordinalsAddressable(segment);
      if (wants != Wants::SUM && gathers) {
        startAt = std::min(maxStates, (size_t) segment.maxDoc() / DOCS_PER_STATE);
      }
      ChunkedArray<TermsEnum::PostingsState> first(facts->statePool, maxStates);
      ChunkedArray<TermsEnum::PostingsState> kept(facts->statePool, maxStates);
      std::span<uint64_t> bits;
      bool keep = true;
      int64_t statePostings = 0;
      ReadRequestPoll check;
      auto gather = [&](const TermsEnum::PostingsState& state) {
        check();
        gatherUnionPostings(state, bits, segment.maxDoc());
      };
      auto place = [&](const TermsEnum::PostingsState& state) {
        if (keep && state.docFreq >= Postings::DOCS_BLOCK_SIZE) {
          if (kept.size() < maxStates) {
            kept.push_back(state);
            statePostings += state.docFreq;
            return;
          }
          keep = false;
          for (const auto& longList : kept.view()) gather(longList);
        }
        gather(state);
      };
      size_t termCount = 0;
      int64_t sumDocFreq = 0;
      if (cachedFieldInfo != nullptr) {
        auto* fieldInfo = cachedFieldInfo->segInfos.at(segment.ord);
        if (fieldInfo != nullptr) {
          auto scratchGuard = scratchPool.rewindScopeGuard();
          FilteredTermsEnum* fenum = nullptr;
          TermsEnum::DocsDemand docsDemand;
          if (declaredTerms.empty()) {
            auto* termsEnum = scratchPool.make<TermsEnum>(
                scratchPool, segment.postingsReader(), *fieldInfo, dictionaries.at(segment.ord));
            fenum = query.createFilteredEnum(scratchPool, *termsEnum);
            fenum->setAllowance(budget.scanAllowance());
            if (!memo.docsSpans.empty()) {
              docsDemand = {memo.docsSpans, scratchPool.make_span<ReadView>(memo.docsSpans.size()), memo.docsRunOnly};
              termsEnum->bindDocsDemand(docsDemand);
            }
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
          auto account = [&](size_t terms, int64_t postings) LUXIR_INLINE {
            check();
            termCount += terms;
            sumDocFreq += postings;
            if (termCount > (size_t)expansionCap) [[unlikely]] {
              budget.throwTooManyExpansions(query.describe());
            }
            unchargedPostings += postings;
            if (unchargedPostings >= MultiTermBudget::POSTINGS_SLICE) [[unlikely]] {
              if (!budget.chargePostings(unchargedPostings)) budget.throwPostings(query.describe());
              unchargedPostings = 0;
            }
          };
          auto fewLeft = [&]() {
            if (!fenum) return declaredTerms.size() - nextDeclared < startAt;
            if (query.maxExpansions > 0) return topTerms.size() - nextTop < startAt;
            return fenum->endsWithin((int32_t) startAt);
          };
          TermsEnum::PostingsState state;
          while (nextState(state)) {
            account(1, state.docFreq);
            if (bits.empty()) {
              if (first.size() >= startAt && startAt < maxStates
                  && ((startAt != 0 && fewLeft()) || !facts->tryChargeGathered(write))) {
                startAt = maxStates;
              }
              if (first.size() < startAt) {
                first.push_back(state);
                continue;
              }
              bits = facts->gatheredWords(write);
              for (const auto& retained : first.view()) place(retained);
            }
            place(state);
            if (fenum == nullptr || query.maxExpansions > 0) continue;
            while (fenum->next()) {
              int32_t run = fenum->acceptedRun();
              account((size_t) run, fenum->terms().addShortLists(run, bits, segment.maxDoc(), place));
            }
            break;
          }
          if (fenum && fenum->stoppedAtVisitLimit()) {
            budget.throwTermsExamined(query.describe());
          }
          if (!budget.chargePostings(unchargedPostings)) {
            budget.throwPostings(query.describe());
          }
        }
      }

      if (bits.empty()) {
        facts->states = first.view();
        statePostings = sumDocFreq;
      } else if (keep) {
        facts->states = kept.view();
      }
      facts->complete = !bits.empty() && facts->states.empty();
      // No state view has escaped yet.
      if (facts->complete) facts->statePool.rewind(facts->stateStart, 0);
      facts->statePostings = facts->complete ? 0 : statePostings;
      facts->sumDocFreq = sumDocFreq;
      facts->termCount = termCount;
      facts->matchState = termCount == 0 ? Query::MatchState::EMPTY
                                       : Query::MatchState::NONEMPTY;
      facts->stopTiming(started);
      if (use != nullptr && termCount == 0) {
        use->recordCardinality((size_t) segment.ord, 0);
      } else if (use != nullptr && wants != Wants::SUM) {
        if (facts->complete) facts->offer();
        else facts->invest(write);
      }
      facts->populated = true;
      facts->counted = true;
      if (facts->released) {
        ++facts->refills;
        multitermExpansionRefills.fetch_add(1, std::memory_order_relaxed);
      }
      Signal::emit("multiTermExpanded", &query);
      return true;
    }

    ExpansionFacts& expansionFacts(
        MemPool& scratchPool, IndexReader::Segment& segment,
        const Query::PlanContext& buildContext, FilterCache::Use* use, Wants wants) {
      fillExpansionMemo(scratchPool, segment, buildContext, use, wants);
      ExpansionFacts* facts = findExpansionFacts(
          expansionMemos[(size_t) segment.ord],
          buildContext.multiTermMaxLazyStateBytes);
      assert(facts != nullptr);
      return *facts;
    }

    Query::Scorer* createOrdinalScorer(
        MemPool& targetPool, IndexReader::Segment& segment, ExpansionFacts& facts) {
      const auto& field = *cachedFieldInfo->segInfos.at(segment.ord);
      auto& reader = segment.postingsReader();
      // The column is addressed by doc, so the docs bitmap stays unread.
      auto* column = targetPool.make<OrdColReader>(
          reader, field, reader.core().slice(field.ordColumn()->values(), PartKind::COLUMN).data());
      assert(facts.firstOrdinal >= 0 && facts.termCount == facts.states.size());
      uint64_t* accepted = nullptr;
      if (!facts.contiguous()) {
        auto words = targetPool.make_span<uint64_t>(FixedBitSet::sizeInWords(facts.ordinalSpan()));
        std::fill(words.begin(), words.end(), 0);
        for (const auto& state : facts.states) {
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
        ExpansionFacts& facts, const Choice& choice) {
      if (facts.matchState == Query::MatchState::EMPTY) return nullptr;
      int32_t maxDoc = segment.maxDoc();
      if (choice.mode == ExpansionMode::ORDINAL) return createOrdinalScorer(targetPool, segment, facts);
      if (choice.mode == ExpansionMode::EAGER || facts.complete) {
        return targetPool.make<MultiTermQuery::Scorer>(facts.gatherAll().bits(), maxDoc, boost);
      }
      const ExpansionFacts::States& states = facts.states;
      assert(!states.empty());
      UnionRest rest{facts.gathered == nullptr ? nullptr : facts.gathered->bits().words,
                     facts.sharing.shared ? nullptr : &facts,
                     choice.gathering.cursorWindows, choice.gathering.leastLeft};
      if (choice.mode == ExpansionMode::HEAP) {
        auto enums = targetPool.make_span<DocsOnlyEnum*>(states.size());
        std::fill(enums.begin(), enums.end(), nullptr);
        auto heap = targetPool.make_span<uint64_t>(states.size());
        auto windowBits = targetPool.make_span<uint64_t>(
            (size_t) UnionHeapScorer::WINDOW_WORDS);
        return targetPool.make<UnionHeapScorer>(
            states, enums, heap, windowBits, targetPool, maxDoc, boost, rest);
      }
      if (choice.mode == ExpansionMode::WINDOWED) {
        static_assert(std::is_trivially_destructible_v<DocsOnlyEnum>);
        auto* docsEnums = (DocsOnlyEnum*) targetPool.alloc(
            states.size() * sizeof(DocsOnlyEnum), alignof(DocsOnlyEnum));
        auto* nextEnum = docsEnums;
        for (const auto& state : states) {
          new (nextEnum++) DocsOnlyEnum(state);
        }
        auto windowBits =
            targetPool.make_span<uint64_t>((size_t) UnionLazyScorer::WINDOW_WORDS);
        return targetPool.make<UnionLazyScorer>(
            std::span(docsEnums, states.size()), windowBits, maxDoc, boost, rest);
      }
      std::unreachable();
    }

    class Supplier final : public Query::ScorerSupplier {
      Weight& weight;
      IndexReader::Segment& segment;
      MemPool& scratchPool;
      FilterCache::Use* use;
      Wants wants;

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
        ExpansionFacts& facts;
        Choice choice;

      protected:
        Query::Scorer* buildScorer(MemPool& targetPool) override {
          return supplier.weight.createScorerFromPlan(
              targetPool, supplier.segment, facts, choice);
        }

      public:
        DocSet* exactDocSet() const override {
          return facts.complete ? facts.gathered.get() : nullptr;
        }

        [[gnu::cold]] bool supportsReset() const noexcept override {
          return unscoredResetUse() && !supplier.weight.needsScores()
              && (choice.mode == ExpansionMode::EAGER || choice.mode == ExpansionMode::ORDINAL);
        }

        Plan(Supplier& supplier, const Query::PlanContext& planContext,
             const Query::ScorerShape& shape, int64_t cost,
             ExpansionFacts& facts, const Choice& choice)
          : Query::ScorerPlan(planContext, shape, cost),
            supplier(supplier), facts(facts), choice(choice) {}
      };

    public:
      Supplier(Weight& weight, IndexReader::Segment& segment,
               MemPool& scratchPool, FilterCache::Use* use, Wants wants)
        : weight(weight), segment(segment), scratchPool(scratchPool), use(use), wants(wants) {}

      int64_t cost() override {
        auto* facts = countedFacts(weight.expansionMemos[(size_t) segment.ord]);
        if (disableTruthfulCostForTests || facts == nullptr) {
          return segment.maxDoc();
        }
        return std::min<int64_t>(facts->sumDocFreq, segment.maxDoc());
      }

      int64_t settledCost() override {
        weight.expansionFacts(scratchPool, segment, Weight::scorerBuildContext(Query::Demand{}), use, wants);
        return cost();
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
          return shapeFor(matchState, weight.choose(segment, buildContext, *facts, false).mode, buildContext);
        }
        bool eagerGuaranteed = !weight.canUseLazy
            || buildContext.multiTermScorerMode
                == ScorerMode::FORCE_EAGER;
        Query::ScorerShape shape = shapeFor(
            matchState, eagerGuaranteed ? ExpansionMode::EAGER : ExpansionMode::WINDOWED, buildContext);
        if (!weight.canUseLazy) return shape;
        switch (buildContext.multiTermScorerMode) {
          case ScorerMode::FORCE_WINDOWED:
          case ScorerMode::FORCE_HEAP:
          case ScorerMode::FORCE_EAGER:
            return shape;
          case ScorerMode::AUTO:
          case ScorerMode::FORCE_ORDINAL:
            // Whether AUTO gathers, and so fills windows, depends on the
            // lists; keep the answer open until the expansion facts exist.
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
            scratchPool, segment, buildContext, use, wants);
      }

      Query::ScorerPlan* resolve(
          MemPool& planPool,
          const Query::PlanContext& planContext) override {
        ExpansionFacts& facts = weight.expansionFacts(
            planPool, segment, planContext, use, wants);
        Choice choice = weight.choose(segment, planContext, facts, true);
        return planPool.make<Plan>(
            *this, planContext,
            shapeFor(facts.matchState, choice.mode, planContext), cost(),
            facts, choice);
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
                      std::numeric_limits<int64_t>::max(), use)), this->use, Wants::SUM);
          return {BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
                  BulkAnswer::NO, nullptr, facts.sumDocFreq};
        }
        // Keep pruned consumers on the lazy union, except for the part of
        // their request that sees every match. Eager consumers already
        // pay to materialize membership, so preserve that set through COUNT
        // and window collection instead of enumerating its bits again.
        bool drains = bulkContext.expectedConsumption.drains && scorerModeForTests == ScorerMode::AUTO;
        if ((weight.canUseLazy && !drains) || bulkContext.requireFilterConsumption) {
          return {};
        }
        const auto& memo = weight.expansionMemos[(size_t)segment.ord];
        if (memo.sharing.shared) {
          auto* facts = findExpansionFacts(memo, maxLazyStateBytes);
          if (facts == nullptr || !facts->populated
              || (!facts->complete && facts->matchState != Query::MatchState::EMPTY)) return {};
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
        ExpansionFacts& facts = weight.expansionFacts(
            targetPool, segment, state.context, use, wants);
        if (facts.matchState == Query::MatchState::EMPTY) {
          return targetPool.make<DocSetBulkScorer>(targetPool, &DocSet::emptyInstance(), 0, weight.boost);
        }
        return targetPool.make<DocSetBulkScorer>(
            targetPool, &facts.gatherAll(), segment.maxDoc(), weight.boost);
      }

    };

  public:
    bool canShareSegment(IndexReader::Segment&) const noexcept override { return true; }

    bool shareSegment(IndexReader::Segment& segment) noexcept override {
      if (provenEmpty(segment)) return true;
      auto& memo = expansionMemos[(size_t)segment.ord];
      if (memo.source != ExpansionMemo::Source::RETAINED && memo.source != ExpansionMemo::Source::EMPTY) {
        auto* expected = findExpansionFacts(memo, maxLazyStateBytes);
        if (expected == nullptr || !expected->populated) {
          unfilledMemoVetoesForTests.fetch_add(1, std::memory_order_relaxed);
          return false;
        }
        for (auto* facts = memo.facts; facts != nullptr; facts = facts->next) {
          if (facts->populated && !facts->complete && facts->matchState != Query::MatchState::EMPTY
              && !canUseLazy) return false;
        }
      }
      memo.sharing.shared = true;
      return true;
    }

    void unshareSegment(IndexReader::Segment& segment) noexcept override {
      expansionMemos[(size_t)segment.ord].sharing.shared = false;
    }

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
      // Raw membership still includes deletes and bypasses the source choice.
      if (executionMode == Query::SupplierExecutionMode::RAW_MEMBERSHIP) {
        return targetPool.make<Supplier>(*this, segment, targetPool, nullptr, Wants::SET);
      }
      size_t ord = (size_t)segment.ord;
      auto& memo = expansionMemos[ord];
      using Source = ExpansionMemo::Source;
      if (memo.source == Source::UNDECIDED && !memo.sharing.shared) {
        UnionGatherer::Sharing::Write write(memo.sharing);
        if (use != nullptr) {
          if (auto resident = use->look(ord)) {
            if (use->accept(std::move(*resident), FilterCache::Work::assumed(), false).kind()
                == FilterCache::Probe::Kind::HIT) {
              memo.retained = use->effectiveDocSet(ord, reader);
            }
          }
        }
        if (memo.retained != nullptr) memo.source = Source::RETAINED;
        else if (use != nullptr && use->cardinality(ord) == 0) memo.source = Source::EMPTY;
        else memo.source = Source::MEMO;
      }
      if (memo.source == Source::RETAINED) {
        return targetPool.make<QueryPrep::DocSetSupplier>(memo.retained, segment, boost);
      }
      if (memo.source == Source::EMPTY) return nullptr;
      return targetPool.make<Supplier>(*this, segment, targetPool, use, Wants::MEMBERS);
    }

    Query::Scorer* createScorerImpl(
        MemPool& targetPool, IndexReader::Segment& segment) override {
      auto* supplier = scorerSupplier(targetPool, segment);
      if (supplier == nullptr) return nullptr;
      Query::PlanContext planContext = scorerBuildContext(
          std::numeric_limits<int64_t>::max());
      return supplier->resolve(targetPool, planContext)->build(targetPool);
    }

    // A draining raw consumer can count and offer the already-built union, whose
    // fill was timed because it was raw.
    int32_t countGathered(const IndexReader::Segment& segment, const Query::PlanContext& plan,
                          FilterCache::Use& destination) {
      auto& memo = expansionMemos[(size_t)segment.ord];
      auto* facts = findExpansionFacts(memo, plan.multiTermMaxLazyStateBytes);
      assert(facts && facts->complete && facts->timed);
      UnionGatherer::Sharing::Write write(memo.sharing);
      facts->use = &destination;
      facts->offer();
      return facts->gathered->card();
    }

    bool hasReleasableSegmentState() const noexcept override { return true; }

    void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
      auto& memo = expansionMemos[(size_t)segment.ord];
      UnionGatherer::Sharing::Write write(memo.sharing);
      if (memo.source == ExpansionMemo::Source::MEMO) memo.source = ExpansionMemo::Source::UNDECIDED;
      for (auto* facts = memo.facts; facts != nullptr; facts = facts->next) {
        if (!facts->populated) continue;
        facts->drop(write);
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
      return facts != nullptr && facts->populated && facts->complete;
    }

    size_t expansionTermCountForTests(const IndexReader::Segment& segment) const {
      return expansionMemos[(size_t) segment.ord].facts->termCount;
    }

    size_t expansionMemoRetainedStatesForTests(
        const IndexReader::Segment& segment) const {
      ExpansionFacts* facts =
          expansionMemos[(size_t) segment.ord].facts;
      assert(facts != nullptr);
      return facts->states.size();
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
