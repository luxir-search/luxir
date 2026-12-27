// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/ClosenessSource.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <tuple>

#include "luxir/query/PostingsUnion.h"
#include "luxir/query/TermFactsCache.h"
#include "luxir/query/ValueIntervals.h"
#include "luxir/reader/FilteredTermsEnum.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/search/WordRows.h"
#include "luxir/util/Signal.h"
#include "luxir/util/thread.h"

namespace luxir {
namespace {

using Kind = ClosenessPlace::Kind;
using Label = ClosenessLabel;
using Shape = Label::Shape;
constexpr int32_t END = PostingsReader::END;

class PostingClosenessSource final : public ClosenessSource {
  class Cursor {
    DocsPosEnum docs;
    PosEnum positions;
    std::vector<int32_t, MemPool::allocator<int32_t>>& hits;
    int32_t read = -1;

  public:
    Cursor(MemPool& pool, const TermsEnum::PostingsState& state)
        : docs(state), positions(docs), hits(*pool.make_vec<int32_t>()) {}

    std::span<const int32_t> at(int32_t doc) {
      if (doc == read) return hits;
      if (docs.docId() < doc) docs.advance(doc);
      hits.clear();
      if (docs.docId() == doc) {
        positions.startPositions<pollReadRequest>();
        for (int32_t p = positions.nextPosition(); p < END; p = positions.nextPosition()) {
          if ((hits.size() & 255) == 0) pollReadRequest();
          hits.push_back(p);
        }
      }
      read = doc;
      return hits;
    }
  };

  struct Term {
    std::string_view word;
    Cursor* cursor;
  };
  struct Member {
    Cursor* cursor;
    Kind kind;
  };
  struct Union {
    const ClosenessLabel* label;
    std::span<const Member> members;
  };
  static constexpr uint32_t NO_ORDINAL = UINT32_MAX;
  struct Ordinals {
    const Label* label;
    uint32_t left;
    uint32_t middle;
    uint32_t exact;
    uint32_t first;
    uint32_t past;
    std::span<const uint32_t> terms;
  };
  struct Walk {
    enum class Plan { BATCH, RANGE, MASK };
    const Label* label;
    ExpansionStates states;
    uint32_t exact;
    Plan plan = Plan::BATCH;
    std::span<const int32_t> mask = {};
    size_t maskAt = 0;
    int32_t rangeEnd = -1;
    std::pmr::vector<int32_t> rangeMask;
    std::unique_ptr<PositionalUnion> ahead = nullptr;
    std::unique_ptr<PositionalUnion> batch = nullptr;

    Walk(const Label* label, ExpansionStates states, uint32_t exact, std::pmr::memory_resource* memory)
        : label(label), states(states), exact(exact), rangeMask(memory) {}
  };
  static constexpr int32_t rangeDocs = 8 * DocsEnumMeta::L1_DOCS;
  struct Extent {
    int32_t first, last;
    Kind kind;
  };
  struct ReadSlot {
    const ClosenessLabel* label;
    std::vector<Extent, MemPool::allocator<Extent>>* places;
  };

  MemPool& pool;
  const IndexReader& reader;
  IndexReader::Segment& segment;
  const DecodedFieldRecord& field;
  const IndexReader::FrequentWords* frequent;
  bool begun;
  Route route;
  ClosenessMask mask;
  ClosenessRangeMask rangeMask;
  WordRowsSearch& rowSearch;
  double savedPostings;
  int64_t candidateEstimate;
  RequestMemResource positionMemory;
  bool tryRows;
  std::span<const int32_t> denseEnds;
  size_t endAt = 0;
  const WordRows* table = nullptr;
  bool decoded = false;
  std::span<const int32_t> candidates;
  std::span<const int32_t> parentCandidates;
  bool competitive = false;
  std::span<const WordOccurrence> rowWords;
  std::vector<WordOccurrence, MemPool::allocator<WordOccurrence>>& rowScratch;
  std::vector<Ordinals, MemPool::allocator<Ordinals>>& ordinalSets;
  std::vector<Walk> walks;
  ValueIntervals<nullptr, nullptr, pollReadRequest> boundaries;
  std::vector<Term, MemPool::allocator<Term>>& cursors;
  std::vector<Union, MemPool::allocator<Union>>& unions;
  std::vector<ReadSlot, MemPool::allocator<ReadSlot>>& read;
  std::vector<ClosenessValue, MemPool::allocator<ClosenessValue>>& ranges;
  std::optional<TermsEnum> dictionary;
  int32_t doc = -1;
  size_t readCount = 0;

  TermsEnum& terms() {
    if (!dictionary) dictionary.emplace(pool, segment.postingsReader(), field);
    return *dictionary;
  }

  template<class Seek>
  Cursor* open(std::string_view word, Seek seek) {
    auto at = std::ranges::lower_bound(cursors, word, {}, &Term::word);
    if (at != cursors.end() && at->word == word) return at->cursor;
    auto bytes = pool.make_span<char>(word.size());
    std::ranges::copy(word, bytes.begin());
    auto state = seek();
    auto* cursor = state && state->hasPositions ? pool.make<Cursor>(pool, *state) : nullptr;
    cursors.insert(at, {std::string_view(bytes.data(), bytes.size()), cursor});
    return cursor;
  }

  Cursor* literal(std::string_view word, CachedTermInfo* bound) {
    return open(word, [&]() -> std::optional<TermsEnum::PostingsState> {
      if (bound) {
        auto state = bound->boundPostings((size_t)segment.ord);
        if (state) return *state ? std::optional(**state) : std::nullopt;
      }
      auto& te = terms();
      return te.seek(word) ? std::optional(te.postingsState()) : std::nullopt;
    });
  }

  std::span<const Member> expansion(const Label& label) {
    ReadRequestPoll check;
    for (const auto& ready : unions) {
      check();
      if (ready.label == &label) return ready.members;
    }
    auto& members = *pool.make_vec<Member>();
    bool pair = label.shape == Shape::BEGUN_SPLIT;
    std::string_view prefix = pair ? label.second : label.term;
    const auto kinds = label.kinds(begun);
    if (label.shape == Shape::TERMS) {
      if (kinds.completion) for (auto word : label.words) {
        if ((members.size() & 255) == 0) pollReadRequest();
        if (auto* cursor = literal(word, nullptr)) members.push_back({cursor, *kinds.completion});
      }
    } else if (!kinds.completion) {
      if (kinds.exact) if (auto* cursor = literal(prefix, pair ? nullptr : label.firstTerm)) {
        members.push_back({cursor, *kinds.exact});
      }
    } else {
      MemPool scratch(pool.upstream_resource());
      TermsEnum dictionary(scratch, segment.postingsReader(), field);
      PrefixTermsEnum matching(dictionary, prefix);
      size_t visited = 0;
      while (matching.next()) {
        if ((visited++ & 255) == 0) pollReadRequest();
        auto word = matching.termView();
        if (auto* cursor = open(word, [&] { return std::optional(dictionary.postingsState()); })) {
          members.push_back({cursor, *kinds.at(kinds.exact && word == prefix)});
        }
      }
    }
    return unions.emplace_back(&label, members).members;
  }

  uint32_t ordinal(std::string_view word) {
    auto& dictionary = terms();
    return dictionary.seek(word) ? (uint32_t)dictionary.ord() : NO_ORDINAL;
  }

  const Ordinals& ordinals(const Label& label) {
    ReadRequestPoll check;
    for (const auto& ready : ordinalSets) {
      check();
      if (ready.label == &label) return ready;
    }
    Ordinals set{&label, NO_ORDINAL, NO_ORDINAL, NO_ORDINAL, 0, 0, {}};
    bool pair = label.shape == Shape::SPLIT || label.shape == Shape::BEGUN_SPLIT;
    if (pair) set.left = ordinal(label.term);
    if (!label.middle.empty()) set.middle = ordinal(label.middle);
    std::string_view word = pair ? label.second : label.term;
    const auto kinds = label.kinds(begun);
    if (label.shape == Shape::TERMS && kinds.completion) {
      auto& found = *pool.make_vec<uint32_t>();
      for (auto term : label.words) {
        pollReadRequest();
        uint32_t ord = ordinal(term);
        if (ord != NO_ORDINAL) found.push_back(ord);
      }
      std::ranges::sort(found, [&](uint32_t a, uint32_t b) { check(); return a < b; });
      set.terms = found;
    } else if (!kinds.completion) {
      if (kinds.exact) set.exact = ordinal(word);
    } else {
      auto& dictionary = terms();
      if (dictionary.seekCeil(word) && std::string_view(dictionary.term()).starts_with(word)) {
        set.first = (uint32_t)dictionary.ord();
        if (kinds.exact && dictionary.term() == word) set.exact = set.first;
        std::string end(word);
        while (!end.empty() && (unsigned char)end.back() == 255) end.pop_back();
        if (!end.empty()) end.back() = (char)((unsigned char)end.back() + 1);
        set.past = (uint32_t)(!end.empty() && dictionary.seekCeil(end) ? dictionary.ord() : dictionary.numTerms());
      }
    }
    return ordinalSets.emplace_back(set);
  }

  std::span<const WordOccurrence> readRow() {
    if (!decoded) {
      rowScratch.resize(table->capacity(doc));
      rowWords = table->read(doc, rowScratch);
      decoded = true;
    }
    return rowWords;
  }

  void readFromRows(const Label& label, auto& out) {
    const auto& set = ordinals(label);
    const auto kinds = label.kinds(begun);
    const auto words = readRow();
    bool pair = label.shape == Shape::SPLIT || label.shape == Shape::BEGUN_SPLIT;
    const int32_t width = label.middle.empty() ? 1 : 2;
    auto wants = [&](uint32_t ord) {
      return ord == set.exact || (set.first <= ord && ord < set.past)
          || std::ranges::binary_search(set.terms, ord);
    };
    auto isAt = [&](int32_t position, uint32_t ord) {
      auto at = std::ranges::lower_bound(words, position, {}, &WordOccurrence::first);
      for (; at != words.end() && at->first == position; ++at) if (at->ordinal == ord) return true;
      return false;
    };
    size_t at = 0;
    for (const auto& word : words) {
      if ((at++ & 255) == 0) pollReadRequest();
      if (!wants(word.ordinal)) continue;
      Kind how = *kinds.at(word.ordinal == set.exact);
      if (!pair) {
        out.push_back({word.first, word.last, how});
      } else if (word.first >= width && (width == 1 || isAt(word.first - 1, set.middle))) {
        auto previous = std::ranges::lower_bound(words, word.first - width, {}, &WordOccurrence::first);
        ReadRequestPoll check;
        for (; previous != words.end() && previous->first == word.first - width; ++previous) {
          check();
          if (previous->ordinal == set.left) out.push_back({previous->first, word.last, how});
        }
      }
    }
  }

  // Charge one unit to open a state for each walk and one per decoded
  // occurrence. Membership to build a reusable mask also costs one unit
  // per candidate. Estimate the number of stripes from the same memory
  // budget the reader uses. A parent's exact batch is already a mask.
  void planWalk(Walk& walk, double positionsPerDoc) {
    if (!parentCandidates.empty() || walk.states.size() <= PositionalUnion::cursorTermLimit) return;
    const auto maxDoc = segment.maxDoc();
    double remaining = maxDoc - doc;
    double batchSize = (double)candidates.size();
    double opportunities = std::max(batchSize, remaining * (double)candidateEstimate / maxDoc);
    // Once there is a floor, use the density of the candidates the scorer
    // is still sending. A singleton has no span from which to estimate it.
    if (competitive && candidates.size() > 1) {
      double span = (double)candidates.back() - candidates.front() + 1;
      opportunities = std::max(batchSize, std::min(opportunities, remaining * batchSize / span));
    }
    double batches = std::ceil(opportunities / batchSize);
    double openings = (double)walk.states.size();
    constexpr double stripeBudget = (double)PositionalUnion::stripePositionBudget(PositionalUnion::defaultBufferBytes);
    auto cost = [&](double walks, double covered, double gather = 0) {
      double decoded = positionsPerDoc * covered;
      return std::max(walks, std::ceil(decoded / stripeBudget)) * openings + decoded + gather;
    };
    double batchCost = cost(batches, opportunities);
    double region = std::min(remaining, (double)rangeDocs);
    double windows = std::min(batches, std::ceil(remaining / region));
    double rangeCost = cost(windows, windows * region);
    double best = std::min(batchCost, rangeCost);
    if (mask && best > openings && batches > 1) {
      auto budget = (int64_t)std::min(remaining, (best - openings) / (1 + positionsPerDoc));
      walk.mask = mask(*walk.label, budget);
      if (!walk.mask.empty()) {
        if (cost(1, (double)walk.mask.size(), (double)walk.mask.size()) < best) {
          walk.plan = Walk::Plan::MASK;
          return;
        }
        walk.mask = {};
      }
    }
    if (rangeCost < batchCost) walk.plan = Walk::Plan::RANGE;
  }

  Walk& walk(const Label& label) {
    ReadRequestPoll check;
    for (auto& existing : walks) {
      check();
      if (existing.label == &label) return existing;
    }
    bool pair = label.shape == Shape::BEGUN_SPLIT;
    std::string_view prefix = pair ? label.second : label.term;
    auto& te = terms();
    ChunkedArray<TermsEnum::PostingsState> states(pool, (size_t)te.numTerms());
    uint32_t exact = NO_ORDINAL;
    const auto kinds = label.kinds(begun);
    double positions = 0;
    auto add = [&] {
      if ((states.size() & 255) == 0) pollReadRequest();
      auto state = te.postingsState();
      if (state.hasPositions) {
        states.push_back(state);
        positions += (double)state.totalTermFreq;
      }
    };
    if (label.shape == Shape::TERMS) {
      for (auto term : label.words) {
        pollReadRequest();
        if (te.seek(term)) add();
      }
    } else {
      PrefixTermsEnum matching(te, prefix);
      while (matching.next()) {
        if (kinds.exact && matching.termView() == prefix) exact = (uint32_t)te.ord();
        add();
      }
    }
    auto& walk = walks.emplace_back(&label, states.view(), exact, &positionMemory);
    planWalk(walk, positions / segment.maxDoc());
    return walk;
  }

  void readFromWalk(const Label& label, std::span<const int32_t> left, auto& out) {
    auto& state = walk(label);
    using Plan = Walk::Plan;
    auto access = route == Route::MASKED ? PositionalUnion::Route::MASKED : PositionalUnion::Route::AUTO;
    auto maxDoc = segment.maxDoc();
    PositionalUnion* positions = nullptr;
    if (state.plan == Plan::MASK) {
      state.maskAt = (size_t)screaming::gallopLowerBound((int64_t)state.maskAt, (int64_t)state.mask.size(),
          doc, [&](int64_t i) { return state.mask[(size_t)i]; });
      if (state.maskAt < state.mask.size() && state.mask[state.maskAt] == doc) {
        if (!state.ahead) {
          state.ahead = std::make_unique<PositionalUnion>(state.states, maxDoc, state.mask.subspan(state.maskAt),
              access, PositionalUnion::defaultBufferBytes, &positionMemory);
        }
        positions = state.ahead.get();
      }
    } else if (state.plan == Plan::RANGE) {
      if (!state.ahead || doc >= state.rangeEnd) {
        state.ahead.reset();
        state.rangeEnd = doc + std::min(rangeDocs, maxDoc - doc);
        state.rangeMask.clear();
        // A sparse band can cover more windows for the same decoding work.
        int32_t maskedEnd = competitive && rangeMask
            ? rangeMask(doc, doc + std::min(16 * rangeDocs, maxDoc - doc), state.rangeMask) : doc;
        if (maskedEnd > doc) {
          Signal::emit("closenessRangeMask");
          state.rangeEnd = maskedEnd;
          state.ahead = std::make_unique<PositionalUnion>(state.states, maxDoc, state.rangeMask, access,
              PositionalUnion::defaultBufferBytes, &positionMemory);
          state.maskAt = 0;
        } else {
          state.rangeMask.clear();
          state.ahead = std::make_unique<PositionalUnion>(state.states, maxDoc, doc, state.rangeEnd, &positionMemory);
        }
      }
      auto& rows = state.rangeMask;
      if (rows.empty()) positions = state.ahead.get();
      else {
        state.maskAt = (size_t)(screaming::gallopLowerBound(rows.data() + state.maskAt,
            rows.data() + rows.size(), doc) - rows.data());
        if (state.maskAt < rows.size() && rows[state.maskAt] == doc) positions = state.ahead.get();
      }
    }
    if (!positions) {
      // A lookahead mask is tied to the floor at which it was made. A
      // caller that still needs a row outside it takes the exact batch route.
      if (state.plan == Plan::RANGE) Signal::emit("closenessOutsideRangeMask");
      const auto docs = parentCandidates.empty() ? candidates : parentCandidates;
      if (!state.batch) state.batch = std::make_unique<PositionalUnion>(state.states, maxDoc, docs,
          access, PositionalUnion::defaultBufferBytes, &positionMemory);
      positions = state.batch.get();
    }
    const auto before = positions->stats();
    const auto matches = positions->read(doc);
    const auto kinds = label.kinds(begun);
    if (SkipStats::enabled) {
      SkipStats::proximityUnionWalks += (int64_t)(positions->stats().walks - before.walks);
      SkipStats::proximityUnionPostings += (int64_t)(positions->stats().postings - before.postings);
    }
    ReadRequestPoll check;
    if (label.shape != Shape::BEGUN_SPLIT) {
      for (const auto& hit : matches) {
        check();
        out.push_back({hit.first, hit.last, *kinds.at(hit.ordinal == state.exact)});
      }
    } else {
      auto next = left.data();
      const auto* end = next + left.size();
      for (const auto& hit : matches) {
        check();
        if (next == end) break;
        next = screaming::gallopLowerBound(next, end, hit.first - 1);
        if (next != end && *next == hit.first - 1) {
          out.push_back({*next, hit.last, *kinds.at(hit.ordinal == state.exact)});
        }
      }
    }
  }

  std::span<const Extent> readLabel(const Label& label) {
    ReadRequestPoll check;
    for (const auto& slot : std::span(read).first(readCount)) {
      check();
      if (slot.label == &label) return *slot.places;
    }
    if (readCount == read.size()) read.emplace_back(nullptr, pool.make_vec<Extent>());
    auto& slot = read[readCount++];
    slot.label = &label;
    auto& out = *slot.places;
    out.clear();
    if (tryRows) {
      tryRows = false;
      table = rowSearch.find(reader, segment, field, savedPostings);
    }
    if (table) {
      readFromRows(label, out);
      return out;
    }
    auto append = [&](Cursor* term, Kind kind) {
      if (!term) return;
      for (int32_t position : term->at(doc)) {
        check();
        out.push_back({position, position, kind});
      }
    };
    if (label.shape == Shape::TERM) {
      append(literal(label.term, label.firstTerm), *label.kinds(begun).exact);
    } else if ((label.shape == Shape::PREFIX || label.shape == Shape::TERMS) && begun && route != Route::CURSORS) {
      readFromWalk(label, {}, out);
    } else if (label.shape == Shape::PREFIX || label.shape == Shape::TERMS) {
      size_t visited = 0;
      for (const auto& member : expansion(label)) {
        if ((visited++ & 255) == 0) pollReadRequest();
        append(member.cursor, member.kind);
      }
    } else if (auto* left = literal(label.term, label.firstTerm)) {
      auto from = left->at(doc);
      if (from.empty()) return out;
      const int32_t width = label.middle.empty() ? 1 : 2;
      std::span<const int32_t> middle;
      if (width == 2) {
        auto* cursor = literal(label.middle, nullptr);
        if (cursor) middle = cursor->at(doc);
        if (middle.empty()) return out;
      }
      auto pair = [&](Cursor* right, Kind kind) {
        if (!right) return;
        auto to = right->at(doc);
        if (to.empty()) return;
        const int32_t* next = to.data();
        const int32_t* end = next + to.size();
        const int32_t* between = middle.data();
        const int32_t* pastMiddle = between + middle.size();
        size_t visited = 0;
        for (int32_t position : from) {
          if ((visited++ & 255) == 0) pollReadRequest();
          if (next == end || position >= END - width) break;
          next = screaming::gallopLowerBound(next, end, position + width);
          if (next == end || *next != position + width) continue;
          if (width == 2) {
            between = screaming::gallopLowerBound(between, pastMiddle, position + 1);
            if (between == pastMiddle || *between != position + 1) continue;
          }
          out.push_back({position, position + width, kind});
        }
      };
      if (label.shape == Shape::SPLIT) pair(literal(label.second, label.secondTerm), *label.kinds(begun).exact);
      else if (begun && route != Route::CURSORS) readFromWalk(label, from, out);
      else {
        size_t visited = 0;
        for (const auto& member : expansion(label)) {
          if ((visited++ & 255) == 0) pollReadRequest();
          pair(member.cursor, member.kind);
        }
      }
    }
    return out;
  }

public:
  PostingClosenessSource(MemPool& pool, const IndexReader& reader, IndexReader::Segment& segment,
                         const DecodedFieldRecord& field, bool ends, bool begun, bool hasBegun,
                         const IndexReader::FrequentWords* frequent, int64_t candidates, WordRowsSearch& rows,
                         double savedPostings, RequestMemTracker& memory, ClosenessMask mask, ClosenessRangeMask rangeMask)
      : pool(pool), reader(reader), segment(segment), field(field), frequent(frequent), begun(begun), route(routeForTests),
        mask(std::move(mask)), rangeMask(std::move(rangeMask)), rowSearch(rows), savedPostings(savedPostings),
        candidateEstimate(std::clamp<int64_t>(candidates, 1, segment.maxDoc())),
        positionMemory(memory, "closeness positions", "closeness"),
        tryRows(route == Route::ROWS || (route == Route::AUTO && begun && hasBegun)),
        rowScratch(*pool.make_vec<WordOccurrence>()), ordinalSets(*pool.make_vec<Ordinals>()),
        boundaries(segment, field, ends, -1, candidates), cursors(*pool.make_vec<Term>()),
        unions(*pool.make_vec<Union>()), read(*pool.make_vec<ReadSlot>()), ranges(*pool.make_vec<ClosenessValue>()) {}

  void batch(std::span<const int32_t> docs, bool withFloor) override {
    candidates = docs;
    competitive = withFloor;
    denseEnds = {};
    endAt = 0;
    ReadRequestPoll check;
    for (auto& walk : walks) {
      check();
      if (parentCandidates.empty()) walk.batch.reset();
    }
  }

  void candidateBatch(std::span<const int32_t> docs) override {
    for (auto& walk : walks) walk.batch.reset();
    parentCandidates = docs;
  }

  bool singleEnds(std::span<int32_t> ends) override {
    if (!boundaries.singleEnds(candidates, ends)) return false;
    denseEnds = ends;
    return true;
  }

  void row(int32_t target) override {
    assert(target >= doc);
    if (target == doc) return;
    readCount = 0;
    decoded = false;
    doc = target;
    ranges.clear();
    if (!denseEnds.empty()) {
      endAt = (size_t)screaming::gallopLowerBound((int64_t)endAt, (int64_t)candidates.size(), doc,
                                               [&](auto i) { return candidates[(size_t)i]; });
      assert(endAt < candidates.size() && candidates[endAt] == doc);
      if (denseEnds[endAt] >= 0) ranges.push_back({0, denseEnds[endAt]});
      return;
    }
    boundaries.visit(doc, [&](int32_t start, int32_t end, bool) {
      if (end >= start) ranges.push_back({start, end});
      return decltype(boundaries)::Match{false};
    });
  }

  std::span<const ClosenessValue> intervals() override { return ranges; }

  void slot(std::span<const PricedClosenessLabel> labels, Places& out) override {
    out.clear();
    ReadRequestPoll check;
    for (const auto& label : labels) {
      check();
      for (const auto extent : readLabel(*label.label)) {
        check();
        out.push_back({extent.first, extent.last, label.price, extent.kind});
      }
    }
    std::ranges::sort(out, [&](const auto& a, const auto& b) {
      check();
      return std::pair(a.first, a.last) < std::pair(b.first, b.last);
    });
  }

  bool frequentLead(int32_t start) override {
    if (frequent == nullptr) return false;
    auto local = frequent->inSegment((size_t)segment.ord);
    if (table) {
      const auto words = readRow();
      auto at = std::ranges::lower_bound(words, start, {}, &WordOccurrence::first);
      ReadRequestPoll check;
      for (; at != words.end() && at->first == start; ++at) {
        check();
        if (std::ranges::binary_search(local, at->ordinal, {}, &IndexReader::FrequentWords::LocalWord::ordinal)) return true;
      }
      return false;
    }
    size_t visited = 0;
    for (const auto& hit : local) {
      if ((visited++ & 255) == 0) pollReadRequest();
      auto* cursor = open(frequent->words[hit.word].term, [&] {
        TermsEnum::OrdinalCursor block;
        terms().seekOrd(hit.ordinal, block);
        return std::optional(terms().postingsState());
      });
      if (cursor) {
        auto found = cursor->at(doc);
        if (found.empty()) continue;
        const auto* next = screaming::gallopLowerBound(found.data(), found.data() + found.size(), start);
        if (next != found.data() + found.size() && *next == start) return true;
      }
    }
    return false;
  }
};

} // namespace

ClosenessSource* postingClosenessSource(MemPool& pool,
    const IndexReader& reader, IndexReader::Segment& segment, const DecodedFieldRecord& field,
    bool ends, bool begun, bool hasBegun, const IndexReader::FrequentWords* frequent,
    int64_t candidates, WordRowsSearch& rows, double savedPostings, RequestMemTracker& memory,
    ClosenessMask mask, ClosenessRangeMask rangeMask) {
  return pool.make_scoped<PostingClosenessSource>(pool, reader, segment, field, ends, begun,
                                             hasBegun, frequent, candidates, rows, savedPostings, memory,
                                             std::move(mask), std::move(rangeMask));
}

} // namespace luxir
