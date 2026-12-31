// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/ClosenessSource.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <optional>
#include <tuple>

#include "luxir/query/PostingsUnion.h"
#include "luxir/query/StoredWords.h"
#include "luxir/query/TermFactsCache.h"
#include "luxir/query/ValueIntervals.h"
#include "luxir/reader/FilteredTermsEnum.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/search/WordRows.h"
#include "luxir/util/Signal.h"
#include "luxir/util/log.h"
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
    uint32_t shortInner;  // the inner ordinal of an adjacent triple
    uint32_t exact;
    uint32_t first;
    uint32_t past;
    std::span<const uint32_t> terms;
    std::span<const std::string_view> words;  // these terms
    std::span<const uint32_t> inner = {};
    std::span<size_t> starts = {};  // forward cursors for a general row
  };
  struct PositionSeek {
    std::span<const int32_t> positions;
    const int32_t* next;
  };
  struct Walk {
    const Label* label;
    std::unique_ptr<PositionalUnion> positions;
    int32_t asked = 0;   // the last document for which the words were asked, whoever gave them
    int32_t before = 0;  // the one before it
    // What texts have cost more than the lists would have since these were read, up to these two.
    double lost = 0, lostBefore = 0;
  };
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
  bool ends;
  bool begun;
  Route route;
  WordRowsSearch& rowSearch;
  double savedPostings;
  RequestMemResource positionMemory;
  bool tryRows;
  std::span<const int32_t> denseEnds;
  size_t endAt = 0;
  const WordRows* table = nullptr;
  bool tryText;
  std::unique_ptr<StoredWords> text;
  double textCost = 0;
  int32_t textDoc = -1;  // textWords are those of this one
  std::span<const std::string_view> textWords;
  std::vector<std::string_view, MemPool::allocator<std::string_view>>& found;
  bool decoded = false;  // rowWords are those of doc
  std::span<const int32_t> candidates;
  std::span<const WordOccurrence> rowWords;
  std::vector<WordOccurrence, MemPool::allocator<WordOccurrence>>& rowScratch;
  std::vector<Ordinals, MemPool::allocator<Ordinals>>& ordinalSets;
  std::vector<Walk> walks;
  ValueIntervals<nullptr, nullptr, pollReadRequest> boundaries;
  std::vector<Term, MemPool::allocator<Term>>& cursors;
  std::vector<Union, MemPool::allocator<Union>>& unions;
  std::vector<ReadSlot, MemPool::allocator<ReadSlot>>& read;
  std::vector<ClosenessValue, MemPool::allocator<ClosenessValue>>& ranges;
  std::span<PositionSeek> phraseScratch;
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
    Ordinals set{&label, NO_ORDINAL, NO_ORDINAL, NO_ORDINAL, 0, 0, {}, {}};
    bool pair = label.shape == Shape::SPLIT || label.shape == Shape::BEGUN_SPLIT;
    if (pair) {
      set.left = ordinal(label.term);
      if (label.row().shortConsecutive()) {
        if (!label.inner.empty()) set.shortInner = ordinal(label.inner.front());
      } else {
        auto inner = pool.make_span<uint32_t>(label.inner.size());
        std::ranges::transform(label.inner, inner.begin(), [&](auto term) { check(); return ordinal(term); });
        set.inner = inner;
        set.starts = pool.make_span<size_t>(label.inner.size() + 1);
      }
    }
    std::string_view word = pair ? label.second : label.term;
    const auto kinds = label.kinds(begun);
    if (label.shape == Shape::TERMS && kinds.completion) {
      auto words = pool.make_span<std::string_view>(label.words.size());
      auto terms = pool.make_span<uint32_t>(words.size());
      std::ranges::copy(label.words, words.begin());
      std::ranges::sort(words, [&](auto a, auto b) { check(); return a < b; });
      size_t found = 0;
      for (auto term : words) {
        pollReadRequest();
        uint32_t ord = ordinal(term);
        if (ord == NO_ORDINAL) continue;
        words[found] = term;
        terms[found++] = ord;
      }
      set.terms = terms.first(found);
      set.words = words.first(found);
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

  // False if the words of the document are only in the postings.
  bool readRow() {
    if (!decoded && table) {
      rowScratch.resize(table->capacity(doc));
      rowWords = table->read(doc, rowScratch);
      decoded = true;
    }
    return decoded;
  }

  bool readTable() {
    if (tryRows) {
      tryRows = false;
      table = rowSearch.find(reader, segment, field, savedPostings);
    }
    return readRow();
  }

  // Whether a text of this price costs less than the lists of a label's words. These are not even
  // looked up as long as all texts cost less than that. After it the text has to cost less than
  // to go on with the lists. They may not have been read for a while. To take them up again costs
  // more then, and has to be earned first.
  bool prefersText(const Label& label, double price, bool priceUnion) {
    if (route == Route::TEXT) return true;
    if (route == Route::MIXED) return doc % 2 == 0;
    constexpr double LOOKUP = 0.1;
    const auto& set = ordinals(label);
    if (textCost + price <= LOOKUP * ((double)(set.past - set.first) + (double)set.terms.size())) return true;
    if (!priceUnion) return false;
    auto& walk = this->walk(label);
    if (walk.asked != doc) {
      walk.before = std::exchange(walk.asked, doc);
      walk.lostBefore = walk.lost;
    }
    const double step = walk.positions->cost(doc, walk.before);
    const double resume = walk.positions->cost(doc, walk.positions->lastRead()) - step;
    walk.lost = std::max(0.0, walk.lostBefore + price - step);
    if (walk.lost <= resume) return true;
    walk.lost = 0;
    return false;
  }

  // Analyzes the text of the document unless its postings are cheaper for this label.
  bool readText(const Label& label, bool priceUnion) {
    if (textDoc == doc) return !textWords.empty();
    double opening = 0;
    if (!text) {
      if (!tryText || !prefersText(label, StoredWords::OPEN_COST, priceUnion)) return false;
      tryText = false;
      text = StoredWords::open(reader, segment, field, &positionMemory);
      if (!text) return false;
      opening = StoredWords::OPEN_COST;
    }
    const double cost = text->cost(doc);
    const bool prefers = prefersText(label, opening + cost, priceUnion);
    textCost += opening;
    if (!prefers) return false;
    textCost += cost;
    try {
      textWords = text->read(doc);
    } catch (const ResourceExhaustedError&) {
      text.reset();
      return false;
    } catch (const std::bad_alloc&) {
      text.reset();
      return false;
    }
    textDoc = doc;
    if (textWords.empty()) return false;
    skipCount(SkipStats::proximityTexts);
    return true;
  }

  std::nullopt_t dropText() {
    static std::atomic_flag reported;
    if (!reported.test_and_set()) {
      LOG_WARN("Stored text in field '{}' disagrees with postings in document {} of segment {} despite matching "
               "analysis fingerprints. Only the postings are used. (Reported once.)",
               std::string_view(field.name), doc, segment.segInfo.seg_id);
    }
    skipCount(SkipStats::proximityOtherTexts);
    text.reset();
    textDoc = -1;
    return std::nullopt;
  }

  // Names come from the text and positions from postings. If the text has no completion,
  // the match that brought this document here still has to be found in the postings.
  std::optional<std::span<const WordOccurrence>> readByText(const Label& label, bool priceUnion = true) {
    if (!readText(label, priceUnion)) return {};
    const auto& set = ordinals(label);
    const auto prefix = label.shape == Shape::BEGUN_SPLIT ? label.second : label.term;
    found.clear();
    size_t visited = 0;
    for (auto word : textWords) {
      if ((visited++ & 255) == 0) pollReadRequest();
      if (label.shape == Shape::TERMS ? std::ranges::binary_search(set.words, word) : word.starts_with(prefix)) found.push_back(word);
    }
    ReadRequestPoll check;
    std::ranges::sort(found, [&](auto a, auto b) { check(); return a < b; });
    rowScratch.clear();
    auto& dictionary = terms();
    for (size_t i = 0, next = 0; i < found.size(); i = next) {
      const auto word = found[i];
      while (++next < found.size() && found[next] == word) {}
      if (!dictionary.seek(word)) return dropText();
      auto state = dictionary.postingsState();
      if (!state.hasPositions) continue;
      skipCount(SkipStats::proximityTextListsRead);
      DocsPosEnum docs(state);
      PosEnum positions(docs);
      if (docs.advance(doc) != doc) return dropText();
      if ((size_t)docs.termFreq() != next - i) return dropText();
      positions.startPositions<pollReadRequest>();
      for (int32_t p = positions.nextPosition(); p < END; p = positions.nextPosition()) {
        if ((rowScratch.size() & 255) == 0) pollReadRequest();
        rowScratch.push_back({p, p, (uint32_t)dictionary.ord()});
      }
    }
    if (rowScratch.empty()) return {};
    std::ranges::sort(rowScratch, [&](const auto& a, const auto& b) { check(); return a < b; });
    return rowScratch;
  }

  void readPhraseFromRows(const Label& label, const Ordinals& set, auto&& emit) {
    if (set.left == NO_ORDINAL || set.exact == NO_ORDINAL || std::ranges::contains(set.inner, NO_ORDINAL)) return;
    std::ranges::fill(set.starts, 0);
    auto row = label.row();
    auto kind = *label.kinds(begun).exact;
    int32_t width = row.width();
    auto words = rowWords;
    auto position = [&](int64_t i) { return words[(size_t)i].first; };
    ReadRequestPoll check;
    for (const auto& word : words) {
      check();
      if (word.ordinal != set.exact || word.first < width) continue;
      int32_t first = word.first - width;
      bool matches = true;
      for (size_t i = 0; i < set.starts.size(); ++i) {
        check();
        auto& start = set.starts[i];
        int32_t wanted = first + row.position(i);
        uint32_t ord = i == 0 ? set.left : set.inner[i - 1];
        start = (size_t)screaming::gallopLowerBound((int64_t)start, (int64_t)words.size(), wanted, position);
        if (start == words.size()) return;
        size_t at = start;
        while (at < words.size() && words[at].first == wanted && words[at].ordinal != ord) {
          check();
          ++at;
        }
        if (at == words.size() || words[at].first != wanted) {
          matches = false;
          break;
        }
        start = at;
      }
      if (matches) emit(Extent{first, word.last, kind});
    }
  }

  void readFromRows(const Label& label, auto&& emit) {
    const auto& set = ordinals(label);
    const auto kinds = label.kinds(begun);
    const auto words = rowWords;
    bool pair = label.shape == Shape::SPLIT || label.shape == Shape::BEGUN_SPLIT;
    if (!set.starts.empty()) return readPhraseFromRows(label, set, emit);
    const int32_t width = label.inner.empty() ? 1 : 2;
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
        emit(Extent{word.first, word.last, how});
      } else if (word.first >= width && (width == 1 || isAt(word.first - 1, set.shortInner))) {
        auto previous = std::ranges::lower_bound(words, word.first - width, {}, &WordOccurrence::first);
        ReadRequestPoll check;
        for (; previous != words.end() && previous->first == word.first - width; ++previous) {
          check();
          if (previous->ordinal == set.left) emit(Extent{previous->first, word.last, how});
        }
      }
    }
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
    auto add = [&] {
      if ((states.size() & 255) == 0) pollReadRequest();
      auto state = te.postingsState();
      if (state.hasPositions) states.push_back(state);
    };
    if (label.shape == Shape::TERMS) {
      for (auto term : label.words) {
        pollReadRequest();
        if (te.seek(term)) add();
      }
    } else {
      PrefixTermsEnum matching(te, prefix);
      while (matching.next()) add();
    }
    auto access = route == Route::WINDOWS ? PositionalUnion::Route::WINDOWS : PositionalUnion::Route::AUTO;
    auto& added = walks.emplace_back(&label, std::make_unique<PositionalUnion>(states.view(), segment.maxDoc(), access,
        PositionalUnion::defaultBufferBytes, &positionMemory));
    added.positions->expect(candidates);
    return added;
  }

  // For any word of a label.
  void readUnion(const Label& label, std::span<const int32_t> left, auto& out) {
    auto matches = readByText(label);
    if (!matches) {
      auto* positions = walk(label).positions.get();
      const auto before = positions->stats();
      matches = positions->read(doc);
      if (SkipStats::enabled) {
        SkipStats::proximityUnionWalks += (int64_t)(positions->stats().walks - before.walks);
        SkipStats::proximityUnionPostings += (int64_t)(positions->stats().postings - before.postings);
      }
    }
    const auto kinds = label.kinds(begun);
    const auto exact = ordinals(label).exact;
    ReadRequestPoll check;
    if (label.shape != Shape::BEGUN_SPLIT) {
      for (const auto& hit : *matches) {
        check();
        out.push_back({hit.first, hit.last, *kinds.at(hit.ordinal == exact)});
      }
    } else {
      auto next = left.data();
      const auto* end = next + left.size();
      for (const auto& hit : *matches) {
        check();
        if (next == end) break;
        next = screaming::gallopLowerBound(next, end, hit.first - 1);
        if (next != end && *next == hit.first - 1) {
          out.push_back({*next, hit.last, *kinds.at(hit.ordinal == exact)});
        }
      }
    }
  }

  void readPhrase(const Label& label, auto& out) {
    auto row = label.row();
    if (phraseScratch.size() < row.size()) {
      phraseScratch = pool.make_span<PositionSeek>(std::max(row.size(), 2 * phraseScratch.size()));
    }
    auto lists = phraseScratch.first(row.size());
    size_t anchor = 0;
    ReadRequestPoll check;
    for (size_t i = 0; i < lists.size(); ++i) {
      check();
      auto* term = literal(row.term(i), i == 0 ? label.firstTerm : i + 1 == lists.size() ? label.secondTerm : nullptr);
      if (!term) return;
      auto hits = term->at(doc);
      if (hits.empty()) return;
      lists[i] = {hits, hits.data()};
      if (hits.size() < lists[anchor].positions.size()) anchor = i;
    }
    auto kind = *label.kinds(begun).exact;
    auto offset = row.position(anchor);
    auto width = row.width();
    for (int32_t position : lists[anchor].positions) {
      check();
      if (position < offset) continue;
      int32_t first = position - offset;
      if (first >= END - width) break;
      bool matches = true;
      for (size_t i = 0; i < lists.size(); ++i) {
        if (i == anchor) continue;
        check();
        auto& list = lists[i];
        int32_t wanted = first + row.position(i);
        const auto* end = list.positions.data() + list.positions.size();
        list.next = screaming::gallopLowerBound(list.next, end, wanted);
        if (list.next == end) return;
        if (*list.next != wanted) {
          matches = false;
          break;
        }
      }
      if (matches) out.push_back({first, first + width, kind});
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
    if (readTable()) {
      readFromRows(label, [&](Extent extent) { out.push_back(extent); });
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
      readUnion(label, {}, out);
    } else if (label.shape == Shape::PREFIX || label.shape == Shape::TERMS) {
      size_t visited = 0;
      for (const auto& member : expansion(label)) {
        if ((visited++ & 255) == 0) pollReadRequest();
        append(member.cursor, member.kind);
      }
    } else if (label.shape == Shape::SPLIT && !label.row().shortConsecutive()) {
      readPhrase(label, out);
    } else if (auto* left = literal(label.term, label.firstTerm)) {
      auto from = left->at(doc);
      if (from.empty()) return out;
      const int32_t width = label.inner.empty() ? 1 : 2;
      std::span<const int32_t> middle;
      if (width == 2) {
        auto* cursor = literal(label.inner.front(), nullptr);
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
      else if (begun && route != Route::CURSORS) readUnion(label, from, out);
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
                         double savedPostings, RequestMemTracker& memory)
      : pool(pool), reader(reader), segment(segment), field(field), frequent(frequent), ends(ends), begun(begun), route(routeForTests),
        rowSearch(rows), savedPostings(savedPostings),
        positionMemory(memory, "closeness positions", "closeness"),
        tryRows(route == Route::ROWS || (route == Route::AUTO && begun && hasBegun)),
        tryText(route == Route::TEXT || route == Route::MIXED || route == Route::AUTO),
        found(*pool.make_vec<std::string_view>()), rowScratch(*pool.make_vec<WordOccurrence>()), ordinalSets(*pool.make_vec<Ordinals>()),
        boundaries(segment, field, ends, -1, candidates), cursors(*pool.make_vec<Term>()),
        unions(*pool.make_vec<Union>()), read(*pool.make_vec<ReadSlot>()), ranges(*pool.make_vec<ClosenessValue>()) {}

  void batch(std::span<const int32_t> docs) override {
    candidates = docs;
    denseEnds = {};
    endAt = 0;
    for (auto& walk : walks) walk.positions->expect(docs);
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

  int32_t slot(std::span<const PricedClosenessLabel> labels, Places& out) override {
    out.clear();
    int32_t widest = 0;
    ReadRequestPoll check;
    for (const auto& label : labels) {
      check();
      auto extents = readLabel(*label.label);
      // All occurrences of a label have the same extent width.
      if (extents.empty()) continue;
      int32_t width = extents.front().last - extents.front().first;
      // A wide row in a multi-valued field needs bounds to earn credit.
      if (width > TextPosition::GAP && !ends && (field.flags & FieldType::MULTI_VALUED)) continue;
      bool checkValues = width > TextPosition::GAP && ranges.size() > 1;
      int64_t value = 0;
      size_t before = out.size();
      for (const auto extent : extents) {
        check();
        if (checkValues) {
          value = screaming::gallopLowerBound(value, (int64_t)ranges.size(), (int64_t)extent.last + 1,
              [&](int64_t i) { return ranges[(size_t)i].end; });
          if ((size_t)value == ranges.size() || extent.first < ranges[(size_t)value].start) continue;
        }
        out.push_back({extent.first, extent.last, label.price, extent.kind});
      }
      if (out.size() != before) widest = std::max(widest, width);
    }
    std::ranges::sort(out, [&](const auto& a, const auto& b) {
      check();
      return std::pair(a.first, a.last) < std::pair(b.first, b.last);
    });
    return widest;
  }

  std::optional<Route> tryDocumentPrefix(const Label& label, Places& out) override {
    assert(label.shape == Shape::PREFIX && begun);
    out.clear();
    if (readTable()) {
      readFromRows(label, [&](Extent extent) {
        out.push_back({extent.first, extent.last, 0, extent.kind});
      });
      return Route::ROWS;
    }
    // The caller can check all the remaining documents in one suffix pass.
    auto matches = readByText(label, false);
    if (!matches) return {};
    auto exact = ordinals(label).exact;
    auto kinds = label.kinds(begun);
    ReadRequestPoll check;
    for (const auto& hit : *matches) {
      check();
      out.push_back({hit.first, hit.last, 0, *kinds.at(hit.ordinal == exact)});
    }
    return Route::TEXT;
  }

  bool frequentLead(int32_t start) override {
    if (frequent == nullptr) return false;
    auto local = frequent->inSegment((size_t)segment.ord);
    if (readRow()) {
      const auto words = rowWords;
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
    int64_t candidates, WordRowsSearch& rows, double savedPostings, RequestMemTracker& memory) {
  return pool.make_scoped<PostingClosenessSource>(pool, reader, segment, field, ends, begun,
                                             hasBegun, frequent, candidates, rows, savedPostings, memory);
}

} // namespace luxir
