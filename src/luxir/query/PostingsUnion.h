// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <algorithm>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <memory_resource>
#include <span>
#include <utility>
#include <vector>

#include "Query.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/reader/WordOccurrence.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/ChunkedArray.h"

namespace luxir {

using ExpansionStates = ChunkedArrayView<TermsEnum::PostingsState>;
static_assert(ExpansionStates::CHUNK_SIZE * sizeof(TermsEnum::PostingsState) == 64 * 1024);

// Full-list gathering can span many windows. Short lists are bounded by df.
void gatherUnionPostings(const TermsEnum::PostingsState& state, std::span<uint64_t> bits, int32_t maxDoc);

// The documents of some lists, to go along with another one.
class ListUnion {
  std::vector<int32_t> few;
  std::unique_ptr<RAMBitDocSet> many;
  int32_t maxDoc;

  static constexpr int64_t SORT_COST = 25;  // of one of some thousand documents
  static int64_t searchCost(int32_t maxDoc) { return maxDoc / 256; }  // of a bitset with few, and to clear it

public:
  // Of a bitset over the segment, in postings: two cache lines are one.
  static int64_t bitsetCost(int32_t maxDoc) { return maxDoc / 1024; }
  // Of what is done with so many documents beside reading their lists.
  static int64_t cost(int32_t maxDoc, int64_t most) { return std::min(most * SORT_COST, searchCost(maxDoc)); }

  // The lists have at most so many documents, added up. If those are few, they are sorted.
  ListUnion(int32_t maxDoc, int64_t most);

  std::span<uint64_t> bits() const;  // empty if they are few
  void add(const TermsEnum::PostingsState& list);
  void add(const DocSet& docs);
  std::unique_ptr<DocSet> build();
};

// Windowed docs-only unions over a set of terms' postings, shared by
// multi-term query expansion (MultiTermQuery) and string-sort competitive
// candidate generation (FieldSortCollector).

// Reads the lists of a union into one bitset over the segment, for all scorers
// that share them.
class UnionGatherer {
public:
  // Who may write what the scorers of one segment read in common.
  struct Sharing {
    bool shared = false;  // Several threads read it: no writer until the owner has joined them.
    #ifndef NDEBUG
    std::atomic<bool> writing = false;
    #endif

    // Held by every writer. Debug builds check that there is one and that nobody shares.
    class Write {
      [[maybe_unused]] Sharing& sharing;
    public:
      explicit Write(Sharing& sharing) : sharing(sharing) {
        assert(!sharing.shared);
        #ifndef NDEBUG
        assert(!sharing.writing.exchange(true));
        #endif
      }
      ~Write() {
        #ifndef NDEBUG
        sharing.writing.store(false);
        #endif
      }
    };
  };
  Sharing& sharing;
  // Costs in postings: gathering a list, and finding and decoding the block of one that has
  // docs in a window.
  static constexpr int64_t LIST_COST = 50;
  static constexpr int64_t BLOCK_COST = 20;

  int32_t cursorWindows = 0;  // Windows that those filled through cursors.

  explicit UnionGatherer(Sharing& sharing) : sharing(sharing) {}
  int32_t countCursorWindow() {
    Sharing::Write write(sharing);
    return cursorWindows++;
  }

  // Null when the request has no memory for the bitset.
  virtual const uint64_t* tryGatherAll() = 0;

protected:
  ~UnionGatherer() = default;
};

// What a union has besides its cursors, and how long it keeps those. What a
// consumer was expected to read can be far off in either direction, so once the
// gatherer counts this many windows it is asked for the bitset, unless fewer
// than leastLeft remain in the segment.
struct UnionRest {
  const uint64_t* gathered = nullptr;  // Members no cursor holds, over the segment, or null.
  UnionGatherer* gatherer = nullptr;   // Null keeps the cursors.
  int32_t cursorWindows = 0;
  int32_t leastLeft = 0;
};

// Shared skeleton of the windowed scorers: set-bit production out of one
// L1-sized doc window, refilled forward-only by the derived class.
// fillWindow(target, end) populates windowBits over [target, windowEnd),
// where windowEnd is at most min(end, target + WINDOW_SIZE), and leaves
// nextWindowTarget at the next docid worth filling a window at (>= windowEnd,
// or >= maxDoc once the postings are exhausted).
template <class Derived, class Base>
class WindowScorer : public Base {
public:
  static constexpr int32_t WINDOW_SIZE = DocsEnumMeta::L1_DOCS;
  static constexpr int32_t WINDOW_WORDS = WINDOW_SIZE / 64;

protected:
  std::span<uint64_t> windowBits;
  int32_t maxDoc;
  int32_t docid = -1;
  int32_t windowStart = -1;
  int32_t windowEnd = -1;
  int32_t nextWindowTarget = -1;
  int32_t answered = 0;  // the docs before it are decided: advanceWindow answers with none of them

  template <class... BaseArgs>
  WindowScorer(std::span<uint64_t> windowBits, int32_t maxDoc, BaseArgs... baseArgs)
    : Base(baseArgs...), windowBits(windowBits), maxDoc(maxDoc) {
    static_assert((WINDOW_SIZE % 64) == 0);
    assert(windowBits.size() == WINDOW_WORDS);
  }

  void startWindow(int32_t target, int32_t end) {
    windowStart = target;
    windowEnd = (int32_t) std::min<int64_t>(end, (int64_t) target + WINDOW_SIZE);
    memset(windowBits.data(), 0, windowBits.size_bytes());
  }

  int32_t findInWindow(int32_t target) const {
    if (target < windowStart || target >= windowEnd) {
      return PostingsReader::END;
    }
    int32_t index = target - windowStart;
    int32_t word = index >> 6;
    uint64_t bits = windowBits[(size_t) word] & (~0ULL << (index & 63));
    if (bits == 0) {
      int32_t words = (windowEnd - windowStart + 63) >> 6;
      word = screaming::nextNonzeroWord(windowBits.data(), word + 1, words);
      if (word == words) return PostingsReader::END;
      bits = windowBits[(size_t) word];
    }
    int32_t found = windowStart + (word << 6) + (int32_t) std::countr_zero(bits);
    return found < windowEnd ? found : PostingsReader::END;
  }

  // OR a slice of the current window into a caller's possibly unaligned window.
  int32_t copyWindow(std::span<uint64_t> out, int32_t base, int32_t from, int32_t to) {
    int32_t last = docid;
    for (int32_t at = from; at < to;) {
      int32_t destination = at - base;
      int32_t offset = destination & 63;
      int32_t count = std::min(64 - offset, to - at);
      int32_t source = at - windowStart;
      int32_t shift = source & 63;
      uint64_t bits = windowBits[(size_t)(source >> 6)] >> shift;
      if (count + shift > 64) bits |= windowBits[(size_t)(source >> 6) + 1] << (64 - shift);
      bits &= ~0ULL >> (64 - count);
      out[(size_t)(destination >> 6)] |= bits << offset;
      if (bits != 0) last = at + 63 - std::countl_zero(bits);
      at += count;
    }
    return last;
  }

  // Seeks the first match at or after target. Windows end at fillEnd, so a
  // membership window decodes only the postings blocks its span covers; with
  // no match before fillEnd, returns a resume point >= fillEnd without moving.
  int32_t seek(int32_t target, int32_t fillEnd = PostingsReader::END) {
    int32_t found = findInWindow(target);
    return found != PostingsReader::END ? docid = found : seekBehindWindow(target, fillEnd);
  }

  LUXIR_NOINLINE int32_t seekBehindWindow(int32_t target, int32_t fillEnd) {
    int32_t end = std::min(maxDoc, fillEnd);
    // Every fill leaves nextWindowTarget valid, and no match before it.
    if (target >= windowStart) target = std::max(target, nextWindowTarget);
    while (target < end) {
      static_cast<Derived*>(this)->fillWindow(target, end);
      assert(target < windowEnd && windowEnd <= end && nextWindowTarget >= windowEnd);
      int32_t found = findInWindow(target);
      if (found != PostingsReader::END) return docid = found;
      target = nextWindowTarget;
    }
    return target >= maxDoc ? docid = PostingsReader::END : target;
  }

public:
  int32_t next() override {
    if (docid == PostingsReader::END) {
      return docid = PostingsReader::END;
    }
    return seek(docid + 1);
  }
  int32_t advance(int32_t target) override {
    assert(docid < target);
    return seek(target);
  }
  int32_t advanceWindow(int32_t min, int32_t max) override {
    if (min >= max) return max;
    min = std::max(min, answered);
    if (min >= max) return min;
    if (docid >= min) return docid;
    return answered = seek(min, max);
  }
  int32_t docId() override { return docid; }

  void fillWindowBits(std::span<uint64_t> bits, int32_t start, int32_t end) override {
    skipCount(SkipStats::countBulkFillCalls);
    int32_t from = std::max({start, answered, docid});
    while (from < end) {
      // An exhausted scorer keeps its doc but has no window.
      int32_t first = docid >= from && docid < windowEnd ? docid : seek(from, end);
      if (first >= end) {
        answered = first;
        break;
      }
      int32_t to = std::min(windowEnd, end);
      docid = copyWindow(bits, start, first, to);
      answered = docid;
      from = to;
    }
  }

protected:
  void resetWindow() {
    docid = windowStart = windowEnd = nextWindowTarget = -1;
    answered = 0;
  }
};

// The ones with a constant score. Beside the cursors they can have a bitset of
// the segment with the members that no cursor holds.
template <class Derived>
class UnionWindowScorer : public WindowScorer<Derived, Query::ConstantScorer> {
  using Window = WindowScorer<Derived, Query::ConstantScorer>;

protected:
  UnionRest rest;
  int32_t gatheredDocs;

  UnionWindowScorer(std::span<uint64_t> windowBits, int32_t maxDoc, float constantScore, const UnionRest& rest)
    : Window(windowBits, maxDoc, constantScore), rest(rest), gatheredDocs(maxDoc) {}

  FixedBitSet gatheredBits() const {
    return FixedBitSet((uint64_t*) rest.gathered, gatheredDocs);
  }

  void startWindow(int32_t target, int32_t end) {
    // While the memo is shared nothing in it may change, so the cursors go on.
    if (auto* gatherer = rest.gatherer; gatherer != nullptr && !gatherer->sharing.shared) {
      if (gatherer->countCursorWindow() >= rest.cursorWindows) [[unlikely]] gatherLists(target);
    }
    Window::startWindow(target, end);
    if (rest.gathered != nullptr) gatheredBits().orRange(this->windowBits, this->windowStart, this->windowEnd);
  }

  LUXIR_NOINLINE void gatherLists(int32_t target) {
    auto* gatherer = std::exchange(rest.gatherer, nullptr);
    if ((this->maxDoc - target) / Window::WINDOW_SIZE < rest.leastLeft) return;
    if (const uint64_t* all = gatherer->tryGatherAll()) {
      rest.gathered = all;
      static_cast<Derived*>(this)->dropCursors();
    }
  }

  // First gathered member past the window, or END.
  int32_t nextGathered() const {
    return rest.gathered == nullptr || this->windowEnd >= gatheredDocs
        ? PostingsReader::END : gatheredBits().nextSetBit(this->windowEnd);
  }

  void exhaust() override { this->maxDoc = this->windowEnd = 0; }
};

// Retains a live docs cursor for every term and consults all of them each
// window. Windows and conjunction-driven advances are monotone, so a postings
// block is decoded at most once.
class UnionLazyScorer final : public UnionWindowScorer<UnionLazyScorer> {
  friend class WindowScorer<UnionLazyScorer, Query::ConstantScorer>;
  friend class UnionWindowScorer<UnionLazyScorer>;

  std::span<DocsOnlyEnum> docsEnums;

  void dropCursors() { docsEnums = {}; }

  void fillWindow(int32_t target, int32_t end) {
    startWindow(target, end);
    nextWindowTarget = windowEnd;

    int32_t firstDocAfterWindow = PostingsReader::END;
    for (auto& docsEnum : docsEnums) {
      int32_t doc = docsEnum.docId();
      if (doc < windowStart) {
        doc = docsEnum.advance(windowStart);
      }
      if (doc >= windowEnd) {
        firstDocAfterWindow = std::min(firstDocAfterWindow, doc);
        continue;
      }
      docsEnum.intoBitSet(windowBits, windowStart, windowEnd);
    }

    bool empty = true;
    for (uint64_t bits : windowBits) {
      if (bits != 0) {
        empty = false;
        break;
      }
    }
    if (empty) {
      nextWindowTarget = std::min({firstDocAfterWindow, nextGathered(), maxDoc});
    }
  }

public:
  UnionLazyScorer(std::span<DocsOnlyEnum> docsEnums,
                  std::span<uint64_t> windowBits, int32_t maxDoc,
                  float constantScore, const UnionRest& rest = {})
    : UnionWindowScorer<UnionLazyScorer>(windowBits, maxDoc, constantScore, rest),
      docsEnums(docsEnums) {}
};

// Heap-gated windowed union for large expansions: terms wait on a min-heap
// keyed by a lower bound on their next doc and are consulted only once the
// window frontier reaches them. Docs cursors are built on first activation,
// so a term whose postings start beyond the consumed docid prefix never
// constructs an enum or decodes a block, and a pulsed single-doc term never
// needs one at all.
//
// narrow() shrinks the set of live terms by ordinal without touching the
// heap: entries whose term ordinal has left the allowed interval are dropped
// when they reach the frontier. Bounds may only narrow.
class UnionHeapScorer final : public UnionWindowScorer<UnionHeapScorer> {
  friend class WindowScorer<UnionHeapScorer, Query::ConstantScorer>;
  friend class UnionWindowScorer<UnionHeapScorer>;

  ExpansionStates states;
  std::span<DocsOnlyEnum*> enums;  // per-term cursor, built on activation
  std::span<uint64_t> heap;        // (next doc << 32) | state index
  size_t heapSize = 0;
  MemPool& enumPool;
  int64_t minAllowedOrd = std::numeric_limits<int64_t>::min();
  int64_t maxAllowedOrd = std::numeric_limits<int64_t>::max();

  static uint64_t entry(int32_t doc, size_t idx) {
    assert(doc >= 0);
    return ((uint64_t) (uint32_t) doc << 32) | (uint32_t) idx;
  }
  static int32_t entryDoc(uint64_t e) { return (int32_t) (e >> 32); }
  static size_t entryIdx(uint64_t e) { return (uint32_t) e; }

  void push(uint64_t e) {
    heap[heapSize++] = e;
    std::push_heap(heap.begin(), heap.begin() + (ptrdiff_t) heapSize,
                   std::greater<uint64_t>());
  }

  uint64_t popTop() {
    std::pop_heap(heap.begin(), heap.begin() + (ptrdiff_t) heapSize,
                  std::greater<uint64_t>());
    return heap[--heapSize];
  }

  void dropCursors() { heapSize = 0; }

  void setWindowBit(int32_t doc) {
    assert(doc >= windowStart && doc < windowEnd);
    const uint32_t index = (uint32_t) (doc - windowStart);
    windowBits[index >> 6] |= 1ULL << (index & 63);
  }

  void fillWindow(int32_t target, int32_t end) {
    startWindow(target, end);

    while (heapSize != 0 && entryDoc(heap[0]) < windowEnd) {
      const uint64_t top = popTop();
      const size_t idx = entryIdx(top);
      const auto& state = states[idx];
      if (state.termOrdinal < minAllowedOrd
          || state.termOrdinal > maxAllowedOrd) {
        // The term left the allowed interval; its entry dies at the frontier.
        continue;
      }
      if (state.docsEnd == state.docsStart) {
        // Pulsed single-doc term: the key is the doc. A key behind the
        // window was strided past by an advance and is dead.
        const int32_t doc = state.pulsedDoc;
        if (doc >= windowStart) {
          setWindowBit(doc);
        }
        continue;
      }
      DocsOnlyEnum* docsEnum = enums[idx];
      int32_t doc;
      if (docsEnum == nullptr) {
        docsEnum = enums[idx] = enumPool.make<DocsOnlyEnum>(state);
        doc = docsEnum->nextDoc();
        assert(doc >= entryDoc(top));  // the key is a lower bound
      } else {
        doc = docsEnum->docId();       // parked exactly on its next doc
      }
      if (doc < windowStart) {
        doc = docsEnum->advance(windowStart);
        if (doc == PostingsReader::END) continue;
      }
      if (doc >= windowEnd) {
        push(entry(doc, idx));
        continue;
      }
      docsEnum->intoBitSet(windowBits, windowStart, windowEnd);
      // intoBitSet leaves the cursor on its last doc below windowEnd with
      // the successor already buffered (or exhausted); park on the
      // successor so the next pop resumes with the current doc unemitted.
      if (docsEnum->docId() == PostingsReader::END) continue;
      doc = docsEnum->nextDoc();
      if (doc == PostingsReader::END) continue;
      push(entry(doc, idx));
    }

    assert(heapSize == 0 || entryDoc(heap[0]) >= windowEnd);
    nextWindowTarget = std::min(heapSize == 0 ? maxDoc : entryDoc(heap[0]), nextGathered());
  }

public:
  UnionHeapScorer(ExpansionStates states,
                  std::span<DocsOnlyEnum*> enums, std::span<uint64_t> heap,
                  std::span<uint64_t> windowBits, MemPool& enumPool,
                  int32_t maxDoc, float constantScore, const UnionRest& rest = {})
    : UnionWindowScorer<UnionHeapScorer>(windowBits, maxDoc, constantScore, rest),
      states(states), enums(enums), heap(heap), enumPool(enumPool) {
    assert(!states.empty());
    assert(states.size() == enums.size());
    assert(states.size() == heap.size());
    heapSize = states.size();
    for (size_t i = 0; i < states.size(); i++) {
      heap[i] = entry(DocsOnlyEnum::firstDocLowerBound(states[i]), i);
    }
    std::make_heap(heap.begin(), heap.end(), std::greater<uint64_t>());
  }

  // Bounds may only narrow; entries outside them are dropped lazily at the
  // window frontier. Returns false (and changes nothing) on a widening
  // attempt, which callers treat as "disable and fall back".
  bool narrow(int64_t minOrd, int64_t maxOrd) {
    assert(minOrd >= minAllowedOrd && maxOrd <= maxAllowedOrd);
    if (minOrd < minAllowedOrd || maxOrd > maxAllowedOrd) return false;
    minAllowedOrd = minOrd;
    maxAllowedOrd = maxOrd;
    return true;
  }

  // First candidate doc at or after target without consuming it: the union's
  // cursor is positioned there, so a following next()/advance() resumes
  // normally. END when no candidates remain.
  int32_t peekAdvance(int32_t target) {
    if (docid >= target) return docid;
    return seek(target);
  }

  // Membership test for a doc at or ahead of the cursor, consuming the
  // stream up to it. Docs must be probed in ascending order.
  bool contains(int32_t doc) {
    if (docid == PostingsReader::END) return false;
    if (docid < doc) seek(doc);
    return docid == doc;
  }
};

// The positions of many terms, the completions of a slot, in the documents that are asked for. They
// are asked for in ascending order, often only some of a segment. Lists with a document in every
// stretch of the segment keep a cursor. For the others a walk finds those of the documents of
// a window and leaves with each list the document where it goes on. So the next walk, wherever
// it starts, only opens the lists that have a document before the end of its window.
// Positions are only read of a document that is asked for.
class PositionalUnion {
  struct Cursor;
  struct Hit {
    int32_t doc;
    uint32_t list;

    auto operator<=>(const Hit&) const = default;
  };
  static constexpr size_t GROUP = 64;

public:
  static constexpr size_t defaultBufferBytes = 16 * 1024 * 1024;
  // A list keeps a cursor if there are no more than these, or with so many documents on average.
  static constexpr size_t FEW_LISTS = 8;
  static constexpr int32_t FREQUENT = 1024;
  // Of a window. The first is small, and so is one after a gap.
  static constexpr int32_t minWindow = DocsEnumMeta::L1_DOCS;
  static constexpr int32_t maxWindow = 32 * DocsEnumMeta::L1_DOCS;
  enum class Route { AUTO, CURSORS, WINDOWS };
  struct Stats {
    uint64_t walks = 0;
    uint64_t advances = 0;
    uint64_t postings = 0;
    uint64_t positions = 0;
    uint64_t peakBytes = 0;
  };

private:
  ExpansionStates states;
  int32_t maxDoc;
  size_t limit;  // hits of a window. One document can have more.
  Route route;
  Stats counts;
  int32_t current = -1;
  int32_t windowStart = 0, windowEnd = 0;
  int32_t width = minWindow;
  size_t at = 0;
  bool opened = false;  // the cursors and what is upcoming
  std::span<const int32_t> batch;  // of the next documents, some of which are read
  size_t batchAt = 0;
  int32_t lastInBatch = -1;
  int32_t lastAsked = -1;
  int64_t offered = 0, asked = 0;
  std::pmr::vector<uint32_t> frequent;  // the lists that keep a cursor
  std::array<uint32_t, 32> sizes{};     // the others by the bits of their number of documents
  double density = 0;                   // their postings per document
  std::pmr::vector<int32_t> upcoming;  // no document of the list is between the last window and this
  std::pmr::vector<int32_t> groups;    // the least of each GROUP
  std::pmr::vector<Hit> hits;
  std::optional<std::pmr::deque<Cursor>> cursors;
  std::pmr::vector<WordOccurrence> row;

  size_t memory() const;
  void add(const Hit& hit);
  void narrow();
  int32_t readList(size_t list);
  int32_t nextInBatch(int32_t doc, size_t& from) const;
  void ask(int32_t doc);
  double left() const;
  double reach(double docs) const;
  int32_t span(int32_t doc) const;
  void open();
  void walk(int32_t doc);

public:
  // Supply an allocation-lifetime request resource to charge the hits,
  // retained cursors, and returned rows, including growth overlap.
  PositionalUnion(ExpansionStates states, int32_t maxDoc, Route route = Route::AUTO,
                  size_t bufferBytes = defaultBufferBytes,
                  std::pmr::memory_resource* memory = std::pmr::get_default_resource());
  ~PositionalUnion();
  PositionalUnion(const PositionalUnion&) = delete;
  PositionalUnion& operator=(const PositionalUnion&) = delete;

  // The next reads are of these documents, up to the last one, and then of any behind it.
  // The span is used until the next call.
  void expect(std::span<const int32_t> docs);

  // Of reading this document, in lists opened, if the last one read was at or before `from`.
  // A document that is asked for here does not have to be read.
  double cost(int32_t doc, int32_t from);
  int32_t lastRead() const { return std::max(current, 0); }

  // Sorted (first, last, ordinal) occurrences until the next read. A single
  // row of any size is allowed even if its output exceeds the buffer budget.
  std::span<const WordOccurrence> read(int32_t doc);
  const Stats& stats() const { return counts; }
};

} // end namespace
