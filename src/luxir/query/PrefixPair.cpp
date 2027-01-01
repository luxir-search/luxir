// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "PrefixPair.h"

#include <optional>

#include "ClosenessSource.h"
#include "ImpactsIndex.h"
#include "PositionalCover.h"
#include "PostingsUnion.h"
#include "QueryPrep.h"
#include "luxir/reader/FilteredTermsEnum.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/Signal.h"
#include "luxir/util/thread.h"
#include "luxir/util/ApiError.h"

namespace luxir {
namespace {

using State = TermsEnum::PostingsState;
constexpr int32_t END = PostingsReader::END;
constexpr int32_t WINDOW = DocsEnumMeta::L1_DOCS;

// A list with the positions of its documents.
struct Places {
  DocsPosEnum docs;
  PosEnum positions;

  explicit Places(const State& state) : docs(state), positions(docs) {}
};

struct Literal : Places {
  int32_t offset;

  Literal(const State& state, int32_t offset) : Places(state), offset(offset) {}
};

// Documents that have the literals of a phrase, in order, and in each the positions that the
// last word can take. The suffix lists are read against them one at a time. Few lists have any
// of the documents, so positions are opened only for a hit.
class Candidates {
  static constexpr size_t NONE = (size_t)-1;

  std::pmr::vector<int32_t> docs;
  std::pmr::vector<uint32_t> starts;  // of the positions owed to each, and their end
  std::pmr::vector<uint32_t> owed;  // the low bit marks a position that a list has supplied
  std::pmr::vector<int32_t> counts;  // negative if a word row or text ruled out the document
  // A bit for each candidate, whose number is taken modulo the bits. It turns away nearly
  // all other documents.
  std::pmr::vector<uint64_t> filter;
  size_t remaining = 0;
  size_t range = 0;  // the first document of the range that was asked for last
  bool frequencies;

  size_t find(const int32_t*& at, int32_t doc) const {
    if (!(filter[((size_t)doc >> 6) & (filter.size() - 1)] >> (doc & 63) & 1)) return NONE;
    const auto* end = docs.data() + docs.size();
    at = screaming::gallopLowerBound(at, end, doc);
    return at != end && *at == doc ? (size_t)(at - docs.data()) : NONE;
  }

  bool complete(size_t i) const {
    return frequencies ? (uint32_t)counts[i] == starts[i + 1] - starts[i] : counts[i] != 0;
  }

  // Whether the document needs no later position of the same list. `at` starts at those it is owed.
  bool supply(size_t i, const uint32_t*& at, int32_t position) {
    const auto* end = owed.data() + starts[i + 1];
    uint32_t code = (uint32_t)position << 1;
    at = screaming::gallopLowerBound(at, end, code);
    if (at == end) return true;
    if (*at != code) return false;
    owed[(size_t)(at - owed.data())] |= 1;
    counts[i]++;
    if (!complete(i)) return false;
    remaining--;
    return true;
  }

public:
  Candidates(RequestMemResource& memory, bool frequencies)
    : docs(&memory), starts(1, 0, &memory), owed(&memory), counts(&memory), filter(&memory), frequencies(frequencies) {}

  void clear() {
    pollReadRequest();
    docs.clear();
    range = 0;
    starts.assign(1, 0);
    owed.clear();
  }

  // So many positions fit without makeRoom, of which there may be `most`. One document can have more.
  size_t room(size_t most) const { return std::min(owed.capacity(), most); }
  bool makeRoom(size_t needed, size_t most) {
    if (needed > most && !empty()) return false;
    if (needed > owed.capacity()) owed.reserve(std::max(needed, std::min(most, 2 * owed.capacity())));
    return true;
  }

  // The positions owed to a document come first, in order.
  void owe(int32_t position) { owed.push_back((uint32_t)position << 1); }
  LUXIR_INLINE void add(int32_t doc) {
    if (owed.size() == starts.back()) return;
    docs.push_back(doc);
    starts.push_back((uint32_t)owed.size());
  }

  bool empty() const { return docs.empty(); }
  std::span<const int32_t> documents() const { return docs; }
  size_t positions() const { return owed.size(); }
  bool unfinished() const { return remaining != 0; }
  int32_t last() const { return docs.back(); }

  // All were added. Lists can be read.
  void finish() {
    if (SkipStats::enabled) SkipStats::pairPositionsHeld = std::max(SkipStats::pairPositionsHeld, owed.size());
    counts.assign(docs.size(), 0);
    remaining = docs.size();
    size_t bits = std::min((size_t)(docs.back() - docs.front()) + 1, 16 * docs.size());
    filter.assign(std::bit_ceil(bits / 64 + 1), 0);
    for (int32_t doc : docs) filter[((size_t)doc >> 6) & (filter.size() - 1)] |= 1ULL << (doc & 63);
  }

  // Settle this document from its own sorted suffix positions.
  void check(size_t i, std::span<const ClosenessPlace> places) {
    assert(!frequencies && counts[i] == 0);
    const auto* next = owed.data() + starts[i];
    ReadRequestPoll poll;
    for (const auto& place : places) {
      poll();
      if (supply(i, next, place.first)) break;
    }
    if (counts[i] == 0) {
      counts[i] = -1;
      --remaining;
    }
  }

  // Of a term with a single position.
  void read(int32_t doc, int32_t position) {
    const int32_t* at = docs.data();
    size_t i = find(at, doc);
    if (i == NONE || complete(i)) return;
    const auto* next = owed.data() + starts[i];
    supply(i, next, position);
  }

  // Reads a list, which has no document before `from` that was not read. Returns its first
  // one behind the last candidate.
  int32_t read(const State& state, int32_t from) {
    const int32_t* at = docs.data();
    const int32_t* end = at + docs.size();
    const int32_t last = docs.back();
    if (state.docsStart == state.docsEnd) {
      if (state.pulsedDoc > last) return state.pulsedDoc;
      size_t i = find(at, state.pulsedDoc);
      if (i != NONE && !complete(i)) {
        const auto* next = owed.data() + starts[i];
        PosEnum::visitPulsed(state, [&](int32_t position) { return !supply(i, next, position); });
      }
      return END;
    }
    DocsOnlyEnum list(state);
    std::optional<Places> places;
    int32_t doc = list.advance(std::max(from, docs.front()));
    while (doc <= last) {
      auto block = list.peekDocBlock();
      const int32_t* blockEnd = block.data() + block.size();
      const int32_t behind = block.back();
      const int32_t* past = behind > last ? screaming::gallopLowerBound(block.data(), blockEnd, last + 1) : blockEnd;
      for (int32_t found : std::span(block.data(), past)) {
        size_t i = find(at, found);
        if (i == NONE || complete(i)) continue;
        if (!places) places.emplace(state);
        places->docs.advance(found);
        places->positions.startPositions();
        const auto* next = owed.data() + starts[i];
        for (int32_t p = 0, n = places->docs.termFreq(); p < n; p++) {
          if (supply(i, next, places->positions.nextPosition())) break;
        }
      }
      if (past != blockEnd) return *past;
      // A block that has none of the candidates is not read.
      at = screaming::gallopLowerBound(at, end, behind + 1);
      list.consumeDocBlock((int32_t)block.size());
      doc = at == end ? list.next() : list.advance(*at);
    }
    return doc;
  }

  // The documents of [from, to) to which a list has supplied a position, and how many were.
  // Returns the first one behind them. Ranges come in order, but one can be asked for again.
  template<class Emit>
  int32_t supplied(int32_t from, int32_t to, Emit&& emit) {
    if (docs.empty()) return END;
    if (range > 0 && docs[range - 1] >= from) range = 0;
    const auto* data = docs.data();
    range = (size_t)(screaming::gallopLowerBound(data + range, data + docs.size(), from) - data);
    for (size_t i = range; i < docs.size(); i++) {
      if (counts[i] <= 0) continue;
      if (docs[i] >= to) return docs[i];
      emit(docs[i], counts[i]);
    }
    return END;
  }
};

// The positional slots of a phrase before the last word.
class Literals {
  std::span<Literal*> literals;
  Literal* lead = nullptr;

  bool all(int32_t& doc) {
    for (auto* slot : literals) {
      if (slot == lead) continue;
      if (slot->docs.docId() < doc) slot->docs.advance(doc);
      if (slot->docs.docId() != doc) {
        doc = lead->docs.advance(slot->docs.docId());
        return false;
      }
    }
    return true;
  }

  template <bool Check>
  void owePositions(Candidates& candidates) {
    for (auto* lit : literals) {
      if constexpr (Check) lit->positions.startPositions<pollReadRequest>();
      else lit->positions.startPositions();
    }
    auto* first = literals.front();
    int32_t at = first->positions.nextPosition();
    int32_t previous = -1;
    ReadRequestPoll poll;
    while (at < END - first->offset) {
      if constexpr (Check) poll();
      int32_t base = at + first->offset;
      int32_t wanted = base;
      for (auto* lit : literals.subspan(1)) {
        int32_t position = lit->positions.advancePosition(base - lit->offset);
        if (position >= END - lit->offset) return;
        wanted = position + lit->offset;
        if (wanted != base) break;
      }
      if (wanted == base) {
        if (base != previous) candidates.owe(base);
        previous = base;
        at = first->positions.nextPosition();
      } else {
        at = first->positions.advancePosition(wanted - first->offset);
      }
    }
  }

public:
  Literals(MemPool& pool, std::span<const State* const> states,
           std::span<const int32_t> positions, int32_t prefixPosition)
    : literals(pool.make_span<Literal*>(states.size())) {
    assert(states.size() == positions.size());
    for (size_t i = 0; i < states.size(); i++) {
      literals[i] = pool.make<Literal>(*states[i], prefixPosition - positions[i]);
      if (!lead || literals[i]->docs.numDocs() < lead->docs.numDocs()) lead = literals[i];
    }
  }

  DocsPosEnum& leadingDocs() const { return lead->docs; }

  // `following` is the first document at or after another that is of interest. A top-k read
  // may reject a leading candidate before decoding its positions, using the leading term's
  // frequency and the norm. Stops before a document that could take the positions over `most`,
  // unless it is the first candidate. Returns a document before which it has no more.
  template<bool Check = false, class Following, class Eligible>
  int32_t collect(Candidates& candidates, int32_t from, int32_t to, size_t most, Following&& following, Eligible&& eligible) {
    int32_t doc = std::max(from, lead->docs.docId());
    size_t room = candidates.room(most);
    ReadRequestPoll poll;
    while (doc < to) {
      if constexpr (Check) poll();
      int32_t wanted = following(doc);
      if (wanted >= to) return wanted;
      if (lead->docs.docId() < wanted) {
        doc = lead->docs.advance(wanted);
        if (doc != wanted) continue;
      }
      if (!all(doc)) continue;
      int32_t frequency = lead->docs.termFreq();
      if (eligible(doc, frequency)) {
        // Each owed position uses a distinct position of the leading list,
        // whether it records a word or the first word of a pair.
        size_t needed = candidates.positions() + (size_t)frequency;
        if (needed > room) [[unlikely]] {
          if (!candidates.makeRoom(needed, most)) return doc;
          room = candidates.room(most);
        }
        owePositions<Check>(candidates);
        candidates.add(doc);
      }
      doc = lead->docs.next();
    }
    return doc;
  }
};

// The suffix lists for windows read in order. Each is scheduled in the doc range that has
// its next possible document.
class SuffixLists {
  struct Pending {
    uint32_t link;
    int32_t next;
    int32_t positionOrList;  // Nonnegative for one position, otherwise the complement of a list index.
  };

  struct List {
    int64_t docsStart, docsEnd, posStart, totalTermFreq;
    int32_t docFreq, packedBlockCount, pulsedDoc;
    uint32_t stream;
  };

  struct Streams {
    InputStream docs, positions;
  };

  static_assert((uint64_t)Postings::MAX_TERM_BLOCKS * Postings::TERMS_BLOCK_SIZE <= INT32_MAX);
  static constexpr uint32_t NO_LIST = UINT32_MAX;

  IndexReader::Segment& segment;
  const DecodedFieldRecord& field;
  std::string_view prefix;
  std::pmr::vector<Pending> pending;
  std::pmr::vector<List> lists;
  std::pmr::vector<Streams> streams;
  std::pmr::vector<uint32_t> buckets;
  size_t firstBucket = 0;

  void schedule(uint32_t i, int32_t next) {
    auto& bucket = buckets[(size_t)next / WINDOW];
    pending[i].next = next;
    pending[i].link = std::exchange(bucket, i);
  }

  void init() {
    buckets.assign(((size_t)segment.maxDoc() + WINDOW - 1) / WINDOW, NO_LIST);
    MemPool scratch;
    TermsEnum terms(scratch, segment.postingsReader(), field);
    // The two dictionary bounds give the number of scheduled entries before reading any list.
    auto end = similar::seekPast(terms, prefix) ? terms.ord() : terms.numTerms();
    if (!terms.seekCeil(prefix) || terms.ord() >= end) return;
    pending.reserve((size_t)(end - terms.ord()));
    const field_parts::TermRun* run = nullptr;
    do {
      if ((pending.size() & 255) == 0) pollReadRequest();
      auto state = terms.postingsState();
      int32_t positionOrList = state.pulsedPos - 1;
      if (state.pulsedPos < 0) {
        if (run != &terms.dictionaryRun()) {
          run = &terms.dictionaryRun();
          streams.push_back({state.docIS, state.posIS});
        } else if (!streams.back().docs.ptr()) {
          streams.back().docs = state.docIS;
        }
        positionOrList = ~(int32_t)lists.size();
        lists.push_back({state.docsStart, state.docsEnd, state.posStart, state.totalTermFreq, state.docFreq,
                         state.packedBlockCount, state.pulsedDoc, (uint32_t)(streams.size() - 1)});
      }
      auto i = (uint32_t)pending.size();
      pending.push_back({NO_LIST, 0, positionOrList});
      schedule(i, DocsOnlyEnum::firstDocLowerBound(state));
    } while (terms.ord() + 1 < end && terms.nextTerm());
  }

  State open(const List& list) const {
    const auto& stream = streams[list.stream];
    State state{.docIS = stream.docs, .posIS = stream.positions, .termImpactFrontier = {},
                .docsStart = list.docsStart, .docsEnd = list.docsEnd, .posStart = list.posStart,
                .totalTermFreq = list.totalTermFreq, .docFreq = list.docFreq, .packedBlockCount = list.packedBlockCount,
                .pulsedDoc = list.pulsedDoc, .hasFreqs = true, .hasPositions = true};
    if (state.docsStart != state.docsEnd) state.docIS.seek(state.docsStart);
    state.posIS.seek(state.posStart);
    return state;
  }

public:
  SuffixLists(RequestMemResource& memory, IndexReader::Segment& segment, const DecodedFieldRecord& field, std::string_view prefix)
    : segment(segment), field(field), prefix(prefix), pending(&memory), lists(&memory), streams(&memory), buckets(&memory) {}

  // Every list of the segment in the order of the dictionary, until told to stop.
  template<class Visit>
  static void each(IndexReader::Segment& segment, const DecodedFieldRecord& field, std::string_view prefix, Visit&& visit) {
    MemPool scratch;
    TermsEnum terms(scratch, segment.postingsReader(), field);
    PrefixTermsEnum suffix(terms, prefix);
    size_t visited = 0;
    while (suffix.next()) {
      if ((visited++ & 255) == 0) pollReadRequest();
      if (!visit(terms.postingsState())) return;
    }
  }

  static size_t readOnce(IndexReader::Segment& segment, const DecodedFieldRecord& field, std::string_view prefix,
                         Candidates& candidates) {
    size_t visits = 0;
    each(segment, field, prefix, [&](const State& list) {
      ++visits;
      candidates.read(list, 0);
      return candidates.unfinished();
    });
    return visits;
  }

  // Later candidates come behind these. Returns how many lists it read.
  template <bool Finished = false>
  size_t read(Candidates& candidates) {
    if (candidates.empty()) return 0;
    if (buckets.empty()) init();
    if constexpr (!Finished) candidates.finish();
    int32_t last = candidates.last();
    size_t lastBucket = (size_t)last / WINDOW;
    size_t visits = 0;
    while (candidates.unfinished() && firstBucket <= lastBucket) {
      auto& bucket = buckets[firstBucket];
      uint32_t i = std::exchange(bucket, NO_LIST);
      while (i != NO_LIST) {
        auto entry = pending[i];
        int32_t next = entry.next;
        if (candidates.unfinished() && next <= last) {
          if ((visits++ & 255) == 0) pollReadRequest();
          if (entry.positionOrList < 0) next = candidates.read(open(lists[(size_t)~entry.positionOrList]), next);
          else {
            candidates.read(next, entry.positionOrList);
            next = END;
          }
        }
        if (next != END) schedule(i, next);
        i = entry.link;
      }
      // Lists ahead of the last candidate can still be in this bucket.
      if (firstBucket == lastBucket || bucket != NO_LIST) break;
      firstBucket++;
    }
    return visits;
  }
};

constexpr auto everyDoc = [](int32_t doc) { return doc; };
constexpr auto everyCandidate = [](int32_t, int32_t) { return true; };

// All prices are in postings, like those of UnionGatherer: these are of a position of the left
// word when all are read, which is the same on titles and on pages of text, and of advancing its
// list to a document and opening its positions there. With them the side that is read first was
// the faster one, or lost less than 2 ms, for 9000 pairs on 1M and 28M documents.
constexpr int64_t POSITION_COST = 15;
constexpr int64_t SEEK_COST = 75;
constexpr double OPEN_COST = UnionGatherer::LIST_COST + UnionGatherer::BLOCK_COST;

class PairScorer final : public WindowScorer<PairScorer, Query::Scorer> {
  friend class WindowScorer<PairScorer, Query::Scorer>;

  Literals& literals;
  RequestMemResource memory;
  SuffixLists suffix;
  Candidates candidates;
  const Similarity::BM25Scorer* bm25;
  const NormsReader* norms;
  std::span<float> scores;
  ImpactsIndex impacts;
  float floor = 0.0f;
  int32_t impactGroup = -1;
  int32_t readTo = 0;  // The candidates before it were read.
  int32_t span = 0;    // So many documents were read at once.
  int64_t passed = 0;  // The reader has jumped over so many since.
  double listsCost = 0, positionsCost = 0;  // of the last read

  int32_t norm(int32_t doc) const { return norms ? norms->value(doc) : 0; }

  // Every read opens the suffix lists again, so it takes twice as many documents as the last one
  // if that costs more than the positions that the reader will not ask for: those that he jumps
  // over, and if he can raise the floor, all that were read ahead of it. Otherwise half as many.
  void readFrom(int32_t from) {
    double lost = impacts.empty() ? (double)passed / std::max(span, 1) : 1;
    if (passed >= span) span = WINDOW;
    else if (listsCost >= lost * positionsCost) span = (int32_t)std::min(std::max((int64_t)WINDOW, (int64_t)2 * span), (int64_t)maxDoc);
    else span = std::max(WINDOW, span / 2);
    passed = 0;
    const auto start = from;
    const auto to = (int32_t)std::min((int64_t)from + span, (int64_t)maxDoc);
    // The leading list's frequency bounds the owed positions, so its
    // impacts and its frequency with the actual norm both bound the score.
    auto eligible = [&](int32_t doc, int32_t frequency) {
      return floor == 0 || bm25->score((float)frequency, norm(doc)) >= floor;
    };
    candidates.clear();
    const size_t most = PrefixPair::mostPositions;
    while (from < to) {
      auto end = std::min((int64_t)from + WINDOW, (int64_t)to);
      if (floor > 0 && !impacts.empty()) {
        int64_t skipped = 0;
        auto block = impacts.firstCompetitiveTarget(from, floor, skipped, impactGroup);
        impactGroup = block.group;
        from = block.doc;
        if (from >= to) break;
        end = std::min((int64_t)to, (int64_t)block.lastDoc + 1);
      }
      from = literals.collect(candidates, from, (int32_t)end, most, everyDoc, eligible);
      if (from < end || (!candidates.empty() && candidates.positions() >= most)) break;
    }
    readTo = from;
    span = std::min(span, from - start);
    auto lists = suffix.read(candidates);
    if (SkipStats::enabled) SkipStats::quoteListsRead += (int64_t)lists;
    listsCost = (double)lists * OPEN_COST;
    positionsCost = (double)(candidates.positions() * POSITION_COST);
  }

  void fillWindow(int32_t from, int32_t to) {
    passed += from - std::min(from, std::max(nextWindowTarget, 0));
    startWindow(from, to);
    if (from >= readTo) readFrom(from);
    windowEnd = std::min(windowEnd, readTo);
    auto next = candidates.supplied(from, windowEnd, [&](int32_t doc, int32_t tf) {
      int32_t bit = doc - windowStart;
      windowBits[(size_t)(bit >> 6)] |= 1ULL << (bit & 63);
      if (bm25) scores[(size_t)bit] = bm25->score((float)tf, norm(doc));
    });
    nextWindowTarget = next != END ? next : std::max(windowEnd, readTo);
  }

public:
  PairScorer(MemPool& pool, IndexReader::Segment& segment, const DecodedFieldRecord& field, std::string_view prefix,
             Literals& literals, RequestMemTracker& tracker, const Similarity::BM25Scorer* bm25,
             const NormsReader* norms, bool prunes)
    : WindowScorer(pool.make_span<uint64_t>(WINDOW_WORDS), segment.maxDoc()), literals(literals),
      memory(tracker, (std::string_view)field.name, "open quote"), suffix(memory, segment, field, prefix),
      candidates(memory, bm25 != nullptr), bm25(bm25), norms(norms), scores(bm25 ? pool.make_span<float>(WINDOW) : std::span<float>{}) {
    if (bm25 && prunes) impacts.build(pool, literals.leadingDocs(), *bm25, 1.0f, true);
  }

  float score() override { return bm25 ? scores[(size_t)(docid - windowStart)] : 0.0f; }
  void setMinCompetitiveScore(float score) override { if (!impacts.empty()) floor = score; }
  float getMaxScore(int32_t) override {
    return impacts.empty() ? Query::Scorer::getMaxScore(0) : impacts.globalMaxImpact();
  }
};

int64_t suffixCost(const PairSize& pair) {
  return pair.ends.sum + pair.ends.terms * UnionGatherer::LIST_COST;
}

// The lists that have documents in one of so many equal parts of the segment. Each part opens
// them again.
double openedLists(const PairSize& pair, double parts) {
  return pair.ends.terms * -std::expm1(-(double)pair.ends.sum / std::max(pair.ends.terms, 1) / parts);
}

// The most positions of the left word to hold at a time. The lists are read faster against a part
// of them, but two or three parts do not make up for opening the lists again.
int64_t positionsAtOnce(const PairSize& pair) {
  auto part = (int64_t)PrefixPair::mostPositions;
  return pair.leftPositions > 4 * part ? part : 4 * part;
}

// Of finding the left word in so many documents, or in all of its own.
double advanceCost(const PairSize& pair, double docs) {
  constexpr double SEARCH = 5;
  return docs * SEARCH + std::min(docs, (double)pair.leftDocs / Postings::DOCS_BLOCK_SIZE) * UnionGatherer::BLOCK_COST;
}

// Of all positions of the left word, or of those in a domain.
double leftCost(const PairSize& pair, int32_t maxDoc, int64_t domain) {
  auto all = (double)(pair.leftPositions * POSITION_COST);
  if (domain >= maxDoc) return all;
  return std::min(all, advanceCost(pair, (double)domain) + (double)domain * pair.leftDocs / maxDoc * SEEK_COST);
}

int64_t leftFirstCost(const PairSize& pair, int32_t maxDoc, int64_t domain) {
  double parts = domain < maxDoc ? 1 : 1 + (double)(pair.leftPositions / positionsAtOnce(pair));
  return (int64_t)(leftCost(pair, maxDoc, domain) + (parts - 1) * openedLists(pair, parts) * OPEN_COST);
}

// Beside a left word that is frequent, the documents of the suffix are found first, and the
// positions of the word are read in those only, of which there are so many by chance.
int64_t suffixFirstCost(const PairSize& pair, int32_t maxDoc, int64_t domain) {
  double ends = (double)domain * -std::expm1(-(double)pair.ends.sum / maxDoc);
  double both = ends * pair.leftDocs / maxDoc;
  return suffixCost(pair) + (int64_t)(both * SEEK_COST) + ListUnion::cost(maxDoc, pair.ends.sum);
}

// Of the suffix's positions in the documents that have both words by chance, of so many. About
// 110 ns each on pages of text.
double bothCost(const PairSize& pair, int32_t maxDoc, double docs) {
  constexpr double OPEN_POSITIONS = 25;
  return docs * ((double)pair.ends.sum / maxDoc) * ((double)pair.leftDocs / maxDoc) * OPEN_POSITIONS;
}

// Of the suffix lists for candidates in so many documents side by side.
double listsCost(const PairSize& pair, int32_t maxDoc, int32_t docs) {
  double parts = (double)maxDoc / docs;
  return (double)pair.ends.sum / parts + openedLists(pair, parts) * OPEN_COST;
}

// Of a window in which only the documents of a domain are looked at.
double windowCost(const PairSize& pair, int32_t maxDoc, int64_t domain) {
  int32_t docs = std::min(WINDOW, maxDoc);
  double share = (double)docs / maxDoc;
  return leftCost(pair, maxDoc, domain) * share + listsCost(pair, maxDoc, docs) + bothCost(pair, maxDoc, (double)domain * share);
}

// Of one of so many documents where so many positions were read.
double windowRead(const PairSize& pair, int32_t maxDoc, int32_t docs, size_t positions) {
  double left = std::min(leftCost(pair, maxDoc, maxDoc) * docs / maxDoc, (double)(positions * SEEK_COST));
  return left + listsCost(pair, maxDoc, docs) + bothCost(pair, maxDoc, (double)positions * maxDoc / std::max(pair.leftDocs, 1));
}

// The windows into which a reader is expected to look.
double windowsAhead(int32_t maxDoc, const Query::Demand& demand) {
  double windows = (double)(std::min<int64_t>(demand.span, maxDoc) / WINDOW + 1);
  if (!demand.drains && demand.expectedWindows >= 0) windows = std::min(windows, (double)demand.expectedWindows);
  return std::min(windows, (double)demand.candidates);
}

// Of all documents at once, or of all in a domain that is read first.
int64_t wholeCost(const PairSize& pair, int32_t maxDoc, int64_t domain) {
  return suffixCost(pair) + std::min(leftFirstCost(pair, maxDoc, domain), suffixFirstCost(pair, maxDoc, domain))
      + (int64_t)bothCost(pair, maxDoc, (double)domain) + ListUnion::bitsetCost(maxDoc) + (domain < maxDoc ? domain : 0);
}

// The documents of a segment that have a term with the prefix.
std::unique_ptr<DocSet> readEnds(IndexReader::Segment& segment, const DecodedFieldRecord& field, std::string_view prefix, int64_t most) {
  ListUnion docs(segment.maxDoc(), most);
  auto words = docs.bits();
  if (words.empty()) {
    SuffixLists::each(segment, field, prefix, [&](const State& state) {
      docs.add(state);
      return true;
    });
    return docs.build();
  }
  MemPool pool;
  TermsEnum terms(pool, segment.postingsReader(), field);
  PrefixTermsEnum suffix(terms, prefix);
  size_t visited = 0;
  while (suffix.next()) {
    if ((visited++ & 255) == 0) pollReadRequest();
    terms.addShortLists(suffix.acceptedRun(), words, segment.maxDoc(), [&](const State& list) { docs.add(list); });
  }
  return docs.build();
}

class QuoteWeight final : public Query::Weight {
  CachedFieldInfo& field;
  int32_t prefixPosition;
  std::string_view prefix;
  std::span<const int32_t> upper;  // by segment, documents with the prefix
  PositionalSlots words;
  PositionalCover cover;
  const Similarity::BM25Scorer* sim = nullptr;
  const Similarity::BM25Scorer* normFree = nullptr;

  int64_t cost(IndexReader::Segment& segment) const {
    const auto& slots = cover.slotsFor(words, (size_t)segment.ord);
    if (&slots == &PositionalCover::absent) {
      cover.noteUse((size_t)segment.ord);
      return 0;
    }
    int64_t most = upper[(size_t)segment.ord];
    for (auto* term : slots.facts) most = std::min(most, term ? (int64_t)term->docFreq(segment.ord) : 0);
    return most;
  }

  class Supplier final : public Query::ScorerSupplier {
    QuoteWeight& weight;
    IndexReader::Segment& segment;

    class Plan final : public Query::ScorerPlan {
      const Supplier& supplier;

      Query::Scorer* buildScorer(MemPool& target) override {
        return supplier.weight.createScorer(target, supplier.segment);
      }

    public:
      Plan(const Supplier& supplier, const Query::PlanContext& context, Query::ScorerShape shape, int64_t docs)
        : Query::ScorerPlan(context, shape, docs), supplier(supplier) {}
    };

  public:
    Supplier(QuoteWeight& weight, IndexReader::Segment& segment) : weight(weight), segment(segment) {}
    int64_t cost() override { return weight.cost(segment); }
    Query::ScorerShape describeScorer(const Query::PlanContext& context) const override {
      return {
          .directKind = Query::DirectScorerKind::OTHER,
          .reportedTwoPhase = Query::ReportedTwoPhase::NO,
          .windowFillClause = Query::ClauseShape::DIRECT,
          .termDisjunctionClause = Query::ClauseShape::NONE,
          .termConjunctionClause = Query::ClauseShape::NONE,
          .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
          .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
          .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
          .membershipConsumption = context.membershipConsumption == Query::MembershipConsumption::CANDIDATES
              ? Query::MembershipConsumption::CANDIDATES : Query::MembershipConsumption::WINDOWS,
          .competitiveFloorPays = weight.allowsPruning() && weight.needsScores(),
      };
    }

    Query::ScorerPlan* resolve(MemPool& pool, const Query::PlanContext& context) override {
      return pool.make<Plan>(*this, context, describeScorer(context), cost());
    }
  };

public:
  QuoteWeight(Query::Context& context, const Query& owner, CachedFieldInfo& field,
      std::span<const std::string_view> terms, std::span<const int32_t> positions,
      std::string_view prefix, std::span<const int32_t> upper, int64_t prefixDocFreq, int32_t flags, float multiplier)
    : Query::Weight(context, owner, flags), field(field), prefixPosition(positions.back()), prefix(prefix), upper(upper) {
    assert(!terms.empty() && positions.size() == terms.size() + 1);
    auto facts = context.pool.make_span<CachedTermInfo*>(terms.size());
    words = {facts, terms, positions.first(terms.size())};
    if (!needsScores()) traits |= IS_CONSTANT_SCORING;
    Similarity similarity(field.bm25);
    double idf = 0;
    bool selectStreams = context.topReader.hasCachedBaseImages() && context.planningContext().commonGrams
        && field.segInfos.hasCommonGrams();
    uint8_t products = selectStreams ? (uint8_t)TERM_STATS
        : TERM_STATS | TERM_DOCS | TERM_POSITIONS | (needsScores() ? FIELD_NORMS : 0);
    for (size_t i = 0; i < terms.size(); i++) {
      facts[i] = context.getDeferredTermInfo(owner, field, terms[i], products);
      if (needsScores()) {
        if (auto* term = facts[i]) idf += similarity.idf(field.fieldStats, term->termStats);
      }
    }
    if (selectStreams || (terms.size() >= 2 && context.planningContext().commonGrams)) {
      auto* grams = terms.size() >= 2 ? context.commonGramFacts(field) : nullptr;
      cover.plan(context, field, words, grams, false, selectStreams ? &owner : nullptr, needsScores(), upper);
    }
    if (!needsScores()) return;
    idf += similarity.idf(field.fieldStats, {.docFreq = std::min(prefixDocFreq, field.fieldStats.docsWithField)});
    sim = context.pool.make<Similarity::BM25Scorer>(similarity.getScorer(multiplier, field.fieldStats, (float)idf));
    normFree = context.pool.make<Similarity::BM25Scorer>(similarity.getNormFreeScorer(multiplier, (float)idf));
  }

  Query::Scorer* createScorerImpl(MemPool& pool, IndexReader::Segment& segment) override {
    if (cost(segment) == 0) return nullptr;
    const auto* record = field.segInfos.at(segment);
    if (!record || !FieldType::hasPositions(record->flags)) return nullptr;
    const auto& slots = cover.slotsFor(words, (size_t)segment.ord);
    boost::container::small_vector<const State*, 8> states;
    for (auto* literal : slots.facts) {
      auto state = literal->boundPostings((size_t)segment.ord);
      if (!state || !*state) return nullptr;
      states.push_back(*state);
    }
    auto* literals = pool.make<Literals>(pool, std::span<const State* const>(states), slots.positions, prefixPosition);
    bool hasNorms = sim && !CachedFieldInfo::normFree(*record);
    auto* norms = hasNorms ? pool.make<NormsReader>(segment.postingsReader(), *record) : nullptr;
    cover.noteUse((size_t)segment.ord);
    return pool.make_scoped<PairScorer>(pool, segment, *record, prefix, *literals, context.planningContext().memoryTracker,
                                        hasNorms ? sim : normFree, norms, allowsPruning());
  }

  Query::CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
    return Query::countBound(segment, domain, cost(segment));
  }

  Query::ScorerSupplier* scorerSupplierImpl(MemPool& pool, IndexReader::Segment& segment,
                                           Query::SupplierExecutionMode) override {
    return cost(segment) == 0 ? nullptr : pool.make<Supplier>(*this, segment);
  }
};

constexpr std::array<int32_t, 1> SPLIT_POSITIONS{0};
constexpr int32_t SPLIT_PREFIX_POSITION = 1;

class SplitReader final : public PrefixPair::Reader {
  // While the documents to read can still become few, windows may take so much of the price of all.
  static constexpr double WAIT = 0.1;
  static constexpr double LIST_ENTRY = 10;  // of a list that is made ready for windows

  PrefixPair::Split& split;
  MemPool& pool;
  IndexReader::Segment& segment;
  const DecodedFieldRecord& record;
  CountedSplit::Segment& pair;
  DocSet* set = nullptr;
  bool drains;
  bool refused = false;  // there was no memory for a set
  double ahead;          // windows that are expected
  double window = 0;
  double spent = 0;
  double all;            // of all documents at once
  double some = 0;       // of those in the domain, or of all if it does not pay
  double least = 0;      // of those that are left if a match has all places
  size_t priced = (size_t)-1;  // for so many leads

  // For windows.
  struct Windows {
    RequestMemResource memory;
    Literals literals;
    SuffixLists suffix;
    Candidates candidates;
    std::pmr::vector<int32_t> matches;  // Matches before the last batch of the last requested range.

    Windows(PrefixPair::Split& split, MemPool& pool, IndexReader::Segment& segment, const DecodedFieldRecord& record,
            const State& state)
      : memory(split.memory, (std::string_view)record.name, "prefix pair"),
        literals(pool, std::array{&state}, SPLIT_POSITIONS, SPLIT_PREFIX_POSITION),
        suffix(memory, segment, record, split.right),
        candidates(memory, false), matches(&memory) {}
  };

  State state;
  std::optional<Windows> windows;
  int32_t passed = 0;  // the documents before it were read

  // Others can use a set of all documents too, so one in the domain has to save half of it.
  double domainCost(int64_t most) const {
    double cost = most < segment.maxDoc() ? (double)wholeCost(pair.size, segment.maxDoc(), most) : all;
    return cost < all / 2 ? cost : all;
  }

  int64_t mostIn(size_t leads) const {
    return split.domain && leads > 0 ? split.domain->most(segment, leads) : segment.maxDoc();
  }
  bool hasDomain(size_t leads) const { return split.domain && leads > 0 && leads <= PrefixPair::Domain::MOST_LEADS; }
  PairDocs& inDomain(size_t leads) { return split.inDomain[(size_t)segment.ord * PrefixPair::Domain::MOST_LEADS + leads - 1]; }

  DocSet* readSet(size_t leads) {
    windows.reset();  // Who gets no set starts them again.
    auto* within = leads > 0 ? split.domain->docs(segment, leads) : nullptr;
    auto& docs = within ? inDomain(leads) : pair.docs;
    auto* read = docs.getOrMake(split.memory, segment.maxDoc(), [&] {
      Signal::emit(within ? "begunSplitDomain" : "begunSplitDocs");
      std::array all{PrefixPair::Range{0, segment.maxDoc()}};
      return PrefixPair::read(segment, record, split.left, split.right, all, pair.size, split.memory, within);
    });
    refused = read == nullptr;
    return read;
  }

public:
  SplitReader(PrefixPair::Split& split, MemPool& pool, IndexReader::Segment& segment, const DecodedFieldRecord& record,
              const State& state, const Query::Demand& demand)
      : split(split), pool(pool), segment(segment), record(record), pair(split.counted.segments[(size_t)segment.ord]),
        drains(demand.drains), ahead(windowsAhead(segment.maxDoc(), demand)),
        all((double)wholeCost(pair.size, segment.maxDoc(), segment.maxDoc())), state(state) {}

  DocSet* settle(size_t leads) override {
    if (set || (set = pair.docs.get()) || refused) return set;
    using Docs = PrefixPair::Docs;
    auto how = PrefixPair::docsForTests;
    if (how == Docs::AUTO) {
      if (hasDomain(leads) && (set = inDomain(leads).get())) return set;
      if (priced != leads) {
        some = domainCost(mostIn(leads));
        window = windowCost(pair.size, segment.maxDoc(), mostIn(leads));
        if (priced == (size_t)-1) least = domainCost(mostIn(1));
        priced = leads;
      }
      // Who has gone past what was expected of him goes on for as long again.
      if (some > std::max(ahead * window - spent, spent)) return nullptr;
      if (!drains && leads != 1 && least < some / 2 && spent + window < some * WAIT) return nullptr;
      how = some < all ? Docs::IN_DOMAIN : Docs::WHOLE;
    }
    if (how == Docs::WINDOWS) return nullptr;
    bool within = how == Docs::IN_DOMAIN && mostIn(leads) < segment.maxDoc();
    return set = readSet(within ? leads : 0);
  }

  void read(int32_t from, int32_t to, std::function_ref<int32_t(int32_t)> possible,
            std::function_ref<void(int32_t)> found) override {
    if (!windows) {
      windows.emplace(split, pool, segment, record, state);
      passed = 0;
      spent += LIST_ENTRY * pair.size.ends.terms;
    }
    auto& matches = windows->matches;
    auto& candidates = windows->candidates;
    auto emit = [&](int32_t doc, int32_t) { found(doc); };
    if (from < passed) {
      if (!matches.empty()) {
        auto* end = matches.data() + matches.size();
        auto* at = screaming::gallopLowerBound(matches.data(), end, from);
        for (; at != end && *at < to; ++at) if (possible(*at) == *at) found(*at);
      }
      candidates.supplied(from, to, [&](int32_t doc, int32_t) { if (possible(doc) == doc) found(doc); });
      from = passed;
    }
    if (from >= to) return;
    matches.clear();
    const int32_t start = from;
    do {
      const int32_t batch = from;
      candidates.clear();
      from = windows->literals.collect(candidates, from, to, PrefixPair::mostPositions, possible, everyCandidate);
      if (!candidates.empty()) {
        spent += windowRead(pair.size, segment.maxDoc(), std::min(from, to) - batch, candidates.positions());
      }
      windows->suffix.read(candidates);
      if (from < to) {
        candidates.supplied(start, from, [&](int32_t doc, int32_t) {
          matches.push_back(doc);
          found(doc);
        });
      } else {
        candidates.supplied(start, to, emit);
      }
    } while (from < to);
    passed = to;
  }
};

}  // namespace

std::span<PairDocs> PairDocs::make(Query::Context& context, size_t count) {
  return {arenaCreate<std::unique_ptr<PairDocs[]>>(context.arena(), std::make_unique<PairDocs[]>(count))->get(), count};
}

PairDocs::~PairDocs() {
  if (memory) memory->release(charged);
}

DocSet* PairDocs::publish(RequestMemTracker& tracker, std::shared_ptr<DocSet> all, size_t charge) {
  all->card();  // Readers only read.
  charged = charge;
  memory = &tracker;
  docs = std::move(all);
  made.store(docs.get(), std::memory_order_release);
  return docs.get();
}

DocSet* PairDocs::keep(RequestMemTracker& tracker, std::shared_ptr<DocSet> all) {
  std::lock_guard lock(making);
  if (docs) return docs.get();
  size_t size = all->ramBytesUsed();
  return tracker.tryCharge(size) ? publish(tracker, std::move(all), size) : nullptr;
}

DocSet* PairDocs::getOrMake(RequestMemTracker& tracker, int32_t maxDoc, std::function_ref<std::unique_ptr<DocSet>()> make) {
  std::lock_guard lock(making);
  if (docs) return docs.get();
  // How many there are is not known before they are read.
  size_t most = RAMBitDocSet::ramBytesForSize(maxDoc);
  if (!tracker.tryCharge(most)) return nullptr;
  auto excess = scope_guard([&]() noexcept { tracker.release(most - charged); });
  std::unique_ptr<DocSet> all;
  try {
    all = make();
  } catch (const ResourceExhaustedError&) {
    return nullptr;  // Nobody needs the set.
  }
  size_t size = std::min(most, all->ramBytesUsed());
  return publish(tracker, std::move(all), size);
}

// The suffix lists are read in one pass, or in parts if the positions are too many to be held at
// a time.
std::unique_ptr<DocSet> PrefixPair::read(IndexReader::Segment& segment, const DecodedFieldRecord& field,
    std::string_view left, std::string_view right, std::span<const Range> ranges, const PairSize& size,
    RequestMemTracker& tracker, DocSet* domain) {
  const int32_t maxDoc = segment.maxDoc();
  DocSetBuilder result(maxDoc);
  MemPool pool;
  TermsEnum terms(pool, segment.postingsReader(), field);
  if (ranges.empty() || !terms.seek(left)) return result.build();
  const State state = terms.postingsState();
  std::array states{&state};
  Literals literals(pool, states, SPLIT_POSITIONS, SPLIT_PREFIX_POSITION);
  RequestMemResource memory(tracker, (std::string_view)field.name, "prefix pair");
  Candidates candidates(memory, false);
  const auto most = (size_t)positionsAtOnce(size);
  std::optional<SuffixLists> parts;
  auto match = [&](bool last) {
    if (candidates.empty()) return;
    // One pass is fastest in the order of the file. Between parts each list keeps its place.
    if (last && !parts) {
      candidates.finish();
      SuffixLists::readOnce(segment, field, right, candidates);
    } else {
      if (!parts) parts.emplace(memory, segment, field, right);
      parts->read(candidates);
    }
    candidates.supplied(0, maxDoc, [&](int32_t doc, int32_t) { result.add(doc); });
    candidates.clear();
  };
  auto collect = [&](auto&& following) {
    for (auto [from, to] : ranges) {
      while (from < to) {
        auto end = (int32_t)std::min<int64_t>((int64_t)from + WINDOW, to);
        from = literals.collect(candidates, from, end, most, following, everyCandidate);
        if (from < end || candidates.positions() >= most) match(false);
      }
    }
  };
  // The documents in which to look for the left word.
  std::unique_ptr<DocSet> ends;
  int64_t docs = domain ? domain->card() : maxDoc;
  if (suffixFirstCost(size, maxDoc, docs) < leftFirstCost(size, maxDoc, docs)) {
    ends = readEnds(segment, field, right, size.ends.sum);
    if (domain) {
      std::array both{domain, ends.get()};
      ends = DocSet::intersect(both);
    }
    domain = ends.get();
  }
  if (!domain) {
    collect(everyDoc);
  } else if (const auto* few = asArray(domain)) {
    collect([end = few->docs().data() + few->docs().size(), at = few->docs().data()](int32_t doc) mutable {
      at = screaming::gallopLowerBound(at, end, doc);
      return at == end ? END : *at;
    });
  } else {
    collect([&bits = ((const BitDocSet*)domain)->bits()](int32_t doc) { return bits.nextSetBit(doc); });
  }
  match(true);
  return result.build();
}

void PrefixPair::checkQuote(const IndexReader& reader, IndexReader::Segment& segment, const DecodedFieldRecord& field,
    std::span<const std::string_view> terms, std::span<const int32_t> positions, std::string_view prefix,
    std::span<const int32_t> docs, WordRowsSearch& rows, RequestMemTracker& tracker,
    std::function_ref<void(int32_t)> found) {
  assert(!terms.empty() && positions.size() == terms.size() + 1);
  if (docs.empty() || !FieldType::hasPositions(field.flags)) return;
  RequestMemResource memory(tracker, std::string_view(field.name), "open quote check");
  MemPool pool(&memory);
  TermsEnum dictionary(pool, segment.postingsReader(), field);
  auto states = pool.make_span<State>(terms.size());
  auto lists = pool.make_span<const State*>(terms.size());
  for (size_t i = 0; i < terms.size(); ++i) {
    if (!dictionary.seek(terms[i])) return;
    states[i] = dictionary.postingsState();
    lists[i] = &states[i];
    skipCount(SkipStats::quoteCheckLiteralLists);
  }
  Literals literals(pool, lists, positions.first(terms.size()), positions.back());
  Candidates candidates(memory, false);
  const ClosenessLabel label{.shape = ClosenessLabel::Shape::PREFIX, .term = prefix, .second = {}, .words = {}};
  const std::array slot{PricedClosenessLabel{&label, 0}};
  ClosenessSource::Places places(pool.getAllocator());
  ClosenessSource* source = nullptr;
  using Route = ClosenessSource::Route;
  const auto route = ClosenessSource::routeForTests;
  const bool sourcePostings = route == Route::CURSORS || route == Route::WINDOWS;
  std::optional<SuffixLists> suffix;
  const int32_t to = docs.back() + 1;
  const auto* at = docs.data();
  const auto* end = at + docs.size();
  auto following = [&](int32_t doc) {
    at = screaming::gallopLowerBound(at, end, doc);
    return at == end ? END : *at;
  };
  for (int32_t from = docs.front(); from < to;) {
    candidates.clear();
    from = literals.collect<true>(candidates, from, to, mostPositions, following, everyCandidate);
    if (candidates.empty()) continue;
    // Only these documents have the finished words at the required offsets.
    if (!source) {
      const auto [first, past] = similar::termsWith(dictionary, prefix);
      if (first == past) return;
      source = postingClosenessSource(pool, reader, segment, field, false, true, true, nullptr,
                                      (int64_t)docs.size(), rows, (double)(past - first), tracker);
    }
    candidates.finish();
    auto finished = candidates.documents();
    source->batch(finished);
    for (size_t i = 0; i < finished.size(); ++i) {
      pollReadRequest();
      source->row(finished[i]);
      if (sourcePostings) {
        skipCount(SkipStats::quoteCheckPostingDocs);
        source->slot(slot, places);
      } else {
        auto read = source->tryDocumentPrefix(label, places);
        if (!read) {
          skipCount(SkipStats::quoteCheckPostingDocs);
          continue;
        }
        if (*read == Route::ROWS) skipCount(SkipStats::quoteCheckRowDocs);
        else skipCount(SkipStats::quoteCheckTextDocs);
      }
      candidates.check(i, places);
    }
    if (candidates.unfinished()) {
      size_t read = 0;
      if (from >= to && !suffix) {
        read = SuffixLists::readOnce(segment, field, prefix, candidates);
      } else {
        if (!suffix) suffix.emplace(memory, segment, field, prefix);
        read = suffix->read<true>(candidates);
      }
      if (SkipStats::enabled) SkipStats::quoteListsRead += (int64_t)read;
    }
    candidates.supplied(0, to, [&](int32_t doc, int32_t) { found(doc); });
  }
}

PrefixPair::Split::Split(Query::Context& context, CachedFieldInfo& field, std::string_view left, std::string_view right,
    const CountedSplit& counted, Domain* domain)
  : field(field), left(left), right(right), counted(counted), domain(domain), memory(context.planningContext().memoryTracker),
    inDomain(domain ? PairDocs::make(context, context.numSegments() * Domain::MOST_LEADS) : std::span<PairDocs>{}) {}

PrefixPair::Reader* PrefixPair::Split::open(MemPool& pool, IndexReader::Segment& segment, const Query::Demand& demand) {
  if (counted.upper[(size_t)segment.ord] == 0) return nullptr;
  const auto* record = field.segInfos.at(segment);
  if (!record || !FieldType::hasPositions(record->flags)) return nullptr;
  MemPool scratch;
  TermsEnum terms(scratch, segment.postingsReader(), *record);
  if (!terms.seek(left)) return nullptr;
  return pool.make_scoped<SplitReader>(*this, pool, segment, *record, terms.postingsState(), demand);
}

Query::Weight* PrefixPair::phraseWeight(Query::Context& context, const Query& owner, CachedFieldInfo& field,
    std::span<const std::string_view> terms, std::span<const int32_t> positions, std::string_view prefix,
    std::span<const PrefixUseStats::Segment> frequencies, int64_t prefixDocFreq, int32_t flags, float multiplier) {
  auto upper = context.pool.make_span<int32_t>(frequencies.size());
  std::ranges::transform(frequencies, upper.begin(), [](const auto& stats) { return stats.upper(); });
  return context.pool.make<QuoteWeight>(context, owner, field, terms, positions, prefix, upper, prefixDocFreq, flags, multiplier);
}

}  // namespace luxir
