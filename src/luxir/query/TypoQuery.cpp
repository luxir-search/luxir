// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TypoQuery.h"

#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "ImpactsIndex.h"
#include "PhraseQuery.h"
#include "PostingsUnion.h"
#include "QueryVisitor.h"
#include "ReadDeclarer.h"
#include "ScoreBlockBulkScorer.h"
#include "TermQuery.h"
#include "WindowFillBulkScorer.h"

namespace luxir {
namespace {

constexpr int32_t END = PostingsReader::END;
constexpr float NO_MATCH = -std::numeric_limits<float>::infinity();

// Paths over the places. A path takes an edge over the next ones, or leaves one
// out, which so many of them allow. (A place that has to stay would only allow the
// edges.) What is known of the paths to a place is kept in a row, as far back as
// the longest edge reaches.
struct Paths {
  size_t places;
  size_t required;
  size_t rows = 2;

  explicit Paths(const TypoQuery& query)
      : places(query.getTyped().places.size()), required((size_t)query.requiredPlaces()) {}

  bool all() const { return required == places; }
  size_t omissible() const { return places - required; }
  void reachBack(int32_t edgePlaces) { rows = std::max(rows, (size_t)edgePlaces + 1); }
};

// The best path to a place for each state: how many places were left out or, if
// that makes fewer states, how many were covered.
struct PathStates {
  size_t required;
  bool byOmitted;
  size_t count;

  explicit PathStates(const Paths& paths)
      : required(paths.required), byOmitted(paths.omissible() <= paths.required),
        count((byOmitted ? paths.omissible() : paths.required) + 1) {}

  // The state after leaving a place out. There may be no such state.
  size_t omit(size_t state) const { return byOmitted ? state + 1 : state; }
  size_t take(size_t state, int32_t edgePlaces) const {
    return byOmitted ? state : std::min(state + (size_t)edgePlaces, required);
  }
  // From this one on, the states at the last place are enough.
  size_t enough() const { return byOmitted ? 0 : required; }
};

class TypoWeight final : public Query::Weight {
public:
  // A term of a field that stands for an edge, or a pair of them.
  struct Alternative {
    CachedTermInfo* info;   // null for a pair
    Query::Weight* phrase;  // null for a term
    int32_t field;
    uint8_t readings;
    float weight;    // the field's, times the spelling's discount
    std::array<CachedTermInfo*, 2> halves = {};  // the terms of a pair, for its scores
    FieldBm25 bm25 = {};  // one for all corrections in a field

    // The most it may have in a segment.
    int64_t docFreq(IndexReader::Segment& segment) const {
      return phrase != nullptr ? phrase->countShortcut(segment, nullptr).maxMatches : info->docFreq(segment.ord);
    }
  };

  // As in Spellings, but with the terms of all fields, field by field.
  struct Edge {
    int32_t first;
    int32_t places;
    std::span<const Alternative> alternatives;

    int32_t end() const { return first + places; }
  };

private:
  const TypoQuery& query;
  float multiplier;
  std::span<CachedFieldInfo*> fields;
  std::span<const Edge> edges;
  // For each reading those that allow all that it does.
  std::array<uint8_t, std::size(READINGS)> includedBy = {};

  class Supplier;

public:
  TypoWeight(Query::Context& context, TypoQuery& query, int32_t flags, float multiplier)
      : Query::Weight(context, query, flags), query(query), multiplier(multiplier) {
    bool scored = needsScores();
    if (!scored) traits |= IS_CONSTANT_SCORING;
    MemPool& pool = context.pool;
    const auto& typedFields = query.getTyped().fields;
    fields = pool.make_span<CachedFieldInfo*>(typedFields.size());
    std::ranges::transform(typedFields, fields.begin(), [&](const TypedWords::Field& field) {
      return context.getCachedFieldInfo(field.name);
    });
    std::vector<Edge> found;
    std::vector<Alternative> alternatives;
    for (const Spellings::Edge& edge : query.spellings(context).edges) {
      alternatives.clear();
      for (size_t f = 0; f < fields.size(); f++) {
        FieldBm25 corrections;
        for (const Spelling& s : edge.spellings) {
          if (s.in(f) == Spelling::Presence::ABSENT) continue;
          bool split = s.kind == Spelling::Kind::SPLIT;
          if (split && scored) context.bindDeferredFieldNorms(query, *fields[f]);
          Alternative& a = alternatives.emplace_back(Alternative{
              .info = split ? nullptr : context.getDeferredTermInfo(query, *fields[f], s.term,
                                                                    TERM_STATS | TERM_DOCS | (scored ? FIELD_NORMS : 0)),
              .phrase = split ? &s.phrase(context, typedFields[f].name) : nullptr,
              .field = (int32_t)f, .readings = s.readings, .weight = typedFields[f].weight * s.discount});
          if (!scored) continue;
          if (split) {
            std::ranges::transform(std::array{s.term, s.second}, a.halves.begin(), [&](std::string_view term) {
              return context.getCachedTerminfo(*fields[f], term, TERM_STATS | TERM_DOCS);
            });
          }
          bool shared = s.kind == Spelling::Kind::CORRECTION;
          if (shared && corrections) {
            a.bm25 = corrections;
            continue;
          }
          a.bm25 = FieldBm25::make(pool, *fields[f], {.docFreq = edge.scoredDocFreq(s, f)});
          if (shared) corrections = a.bm25;
        }
      }
      if (!alternatives.empty()) found.push_back({edge.first, edge.places, pool.copy_span(std::span(alternatives))});
    }
    edges = pool.copy_span(std::span(found));
    for (Reading less : READINGS) {
      for (Reading more : READINGS) {
        bool includes = std::ranges::all_of(edges, [&](const Edge& edge) {
          return std::ranges::all_of(edge.alternatives, [&](const Alternative& a) {
            return !(a.readings & bitOf(less)) || (a.readings & bitOf(more));
          });
        });
        if (includes) includedBy[(int)less] |= bitOf(more);
      }
    }
  }

  static constexpr uint8_t bitOf(Reading reading) { return (uint8_t)(1 << (int)reading); }

  const TypoQuery& getQuery() const { return query; }
  std::span<const Edge> getEdges() const { return edges; }

  // If all places are required, a match has them all by one reading. Of those that
  // are asked for, the ones that allow the most are enough: just one if words may be
  // corrected.
  uint8_t widestOf(uint8_t readings) const {
    for (Reading reading : READINGS) {
      if (readings & includedBy[(int)reading] & ~bitOf(reading)) readings &= (uint8_t)~bitOf(reading);
    }
    return readings;
  }

  // What reads them has no reset.
  bool readsPositions() const {
    return std::ranges::any_of(edges, [](const Edge& edge) {
      return std::ranges::any_of(edge.alternatives, [](const Alternative& a) { return a.phrase != nullptr; });
    });
  }
  const CachedFieldInfo& getField(int32_t field) const { return *fields[(size_t)field]; }
  float getMultiplier() const { return multiplier; }

  // How many documents may match in a segment: those of the places that fewest
  // have, of which each match has at least one.
  int64_t mostMatches(IndexReader::Segment& segment) const {
    std::vector<int64_t> docs(query.getTyped().places.size());
    for (const Edge& edge : edges) {
      int64_t inEdge = 0;
      for (const Alternative& a : edge.alternatives) inEdge += a.docFreq(segment);
      for (int32_t p = edge.first; p < edge.end(); p++) docs[(size_t)p] += inEdge;
    }
    std::ranges::sort(docs);
    int64_t most = 0;
    for (size_t p = 0; p <= docs.size() - (size_t)query.requiredPlaces(); p++) most += docs[p];
    return std::min<int64_t>(most, segment.maxDoc());
  }

  Query::Scorer* createScorerImpl(MemPool& pool, IndexReader::Segment& segment) override;
  Query::ScorerSupplier* scorerSupplierImpl(MemPool& pool, IndexReader::Segment& segment,
                                            Query::SupplierExecutionMode mode) override;

  Query::CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
    return Query::countBound(segment, domain, mostMatches(segment));
  }
};

// The documents that match by a reading, window by window, from cursors that read
// no frequencies. The places that fewest documents have lead: only where one of
// them is covered are the other places read, and only as far as there still is a
// document that may match. A window can have another reading than the one before.
//
// What an edge needs of its alternatives is their documents as window bits.
class Matches {
public:
  static constexpr int32_t WINDOW_SIZE = DocsEnumMeta::L1_DOCS;
  using Bits = std::array<uint64_t, WINDOW_SIZE / 64>;
  // Each edge by a reading of its own, where words may be missing.
  static constexpr int ANY = std::size(READINGS);

private:
  struct Term {
    const TermsEnum::PostingsState* state;
    Query::Weight* phrase;                  // null for a term, as state is for a split
    DocsOnlyEnum* docs = nullptr;           // made when a window gets to it, never for a single document
    PhraseQuery::Scorer* pairs = nullptr;  // the same for a split
  };

  struct Edge {
    int32_t first;
    int32_t places;
    size_t begin;  // of its terms, those that most readings allow first
    std::array<size_t, ANY + 1> end;    // of those that each reading allows
    std::array<int64_t, ANY + 1> docs;  // that its terms have by each reading, added up
    Bits* bits;
    int64_t window = 0;   // the last one it was read for
    bool any = false;     // whether it may have a document there
    int reading = ANY;    // the last one it was read by
    int32_t next = 0;     // no unread document by that reading is before it
  };

  struct Place {
    std::span<Edge*> edges;  // that cover it
    int64_t docs = 0;
  };

  MemPool& pool;
  IndexReader::Segment& segment;
  std::span<Term> terms;
  std::span<uint8_t> readings;  // by term: that allow it, one bit each
  std::span<int32_t> next;      // by term: no unread document is before it
  std::span<Edge> edges;        // ordered as in the weight
  // By reading, made for its first window: the one that fewest documents have first.
  std::array<std::span<Place>, ANY + 1> places = {};
  Paths paths;
  // The fewest places that a path to a place leaves out, for each document: a
  // number with its bits in as many planes. One that is too large stays so.
  size_t planes;
  std::span<Bits> omitted;    // row by row
  Bits* found;
  Bits* covered;
  int64_t window = 0;

  int32_t firstUnread(const Term& term) const {
    return term.state != nullptr ? DocsOnlyEnum::firstDocLowerBound(*term.state) : 0;
  }

  // Reads a term's documents of [from, to) and returns the next one.
  int32_t read(Term& term, uint64_t* bits, int32_t base, int32_t from, int32_t to) {
    if (term.phrase != nullptr) {
      if (term.pairs == nullptr) term.pairs = (PhraseQuery::Scorer*)term.phrase->createScorer(pool, segment);
      return term.pairs->membershipScan(from, to, bits, base);
    }
    if (term.state->docsEnd == term.state->docsStart) {
      int32_t bit = term.state->pulsedDoc - base;
      if (term.state->pulsedDoc >= from) bits[bit >> 6] |= 1ULL << (bit & 63);
      return END;
    }
    if (term.docs == nullptr) term.docs = pool.make<DocsOnlyEnum>(*term.state);
    DocsOnlyEnum& docs = *term.docs;
    int32_t doc = docs.docId();
    if (doc < from) doc = docs.advance(from);
    if (doc >= to) return doc;
    docs.intoBitSet({bits, std::tuple_size_v<Bits>}, base, to);
    // It stops on the last document before to.
    return docs.docId() == END ? END : docs.nextDoc();
  }

  void read(Edge& edge, int reading, size_t words, int32_t base, int32_t from, int32_t to) {
    edge.window = window;
    edge.any = false;
    if (edge.reading == reading && edge.next >= to) return;
    edge.reading = reading;
    size_t end = edge.end[(size_t)reading];
    for (size_t t = edge.begin; t < end; t++) {
      if (next[t] >= to || !(readings[t] >> reading & 1)) continue;
      if (!edge.any) std::fill_n(edge.bits->begin(), words, 0);
      next[t] = read(terms[t], edge.bits->data(), base, from, to);
      edge.any = true;
    }
    int32_t least = END;
    for (size_t t = edge.begin; t < end; t++) least = std::min(least, next[t]);
    edge.next = least;
  }

  // Adds the documents that have a place, and returns the first one after them.
  int32_t cover(const Place& place, int reading, Bits& bits, size_t words, int32_t base, int32_t from, int32_t to) {
    int32_t after = END;
    for (Edge* edge : place.edges) {
      if (edge->window != window) read(*edge, reading, words, base, from, to);
      after = std::min(after, edge->next);
      if (edge->any) add(bits, *edge->bits, words);
    }
    return after;
  }

  // Shrinks [from, to) to the documents found, false if there are none.
  static bool narrow(const Bits& bits, size_t words, int32_t base, int32_t& from, int32_t& to) {
    size_t first = 0;
    while (first < words && bits[first] == 0) first++;
    if (first == words) return false;
    size_t last = words - 1;
    while (bits[last] == 0) last--;
    from = base + (int32_t)(first * 64) + std::countr_zero(bits[first]);
    to = base + (int32_t)(last * 64) + 64 - std::countl_zero(bits[last]);
    return true;
  }

  static void add(Bits& to, const Bits& from, size_t words) {
    for (size_t w = 0; w < words; w++) to[w] |= from[w];
  }

  Bits* row(size_t end) { return &omitted[end % paths.rows * planes]; }

  // One place more is left out by the documents without the edge, if there is one.
  void omitUnless(const Edge* edge, Bits* to, const Bits* from, size_t words) {
    Bits carry;
    std::copy_n(from[0].begin(), words, carry.begin());
    for (size_t p = 1; p < planes; p++) {
      for (size_t w = 0; w < words; w++) carry[w] &= from[p][w];
    }
    if (edge != nullptr) add(carry, *edge->bits, words);
    for (size_t w = 0; w < words; w++) carry[w] = ~carry[w];
    for (size_t p = 0; p < planes; p++) {
      for (size_t w = 0; w < words; w++) {
        uint64_t bits = from[p][w];
        to[p][w] = bits ^ carry[w];
        carry[w] &= bits;
      }
    }
  }

  // Documents with the edge take the lesser number of the two.
  void takeLesser(const Edge& edge, Bits* to, const Bits* from, size_t words) {
    Bits less, same;
    std::fill_n(less.begin(), words, 0);
    std::copy_n(edge.bits->begin(), words, same.begin());
    for (size_t p = planes; p-- > 0;) {
      for (size_t w = 0; w < words; w++) {
        uint64_t differs = same[w] & (to[p][w] ^ from[p][w]);
        less[w] |= differs & to[p][w];
        same[w] ^= differs;
      }
    }
    for (size_t p = 0; p < planes; p++) {
      for (size_t w = 0; w < words; w++) to[p][w] ^= (to[p][w] ^ from[p][w]) & less[w];
    }
  }

  // Keeps the documents that have a path over all places.
  void followPaths(Bits& bits, size_t words) {
    for (size_t p = 0; p < planes; p++) std::fill_n(row(0)[p].begin(), words, 0);
    size_t at = 0;
    for (size_t end = 1; end <= paths.places; end++) {
      auto next = [&]() -> const Edge* {
        while (at < edges.size() && (size_t)(edges[at].first + edges[at].places) == end) {
          const Edge& edge = edges[at++];
          if (edge.window == window && edge.any) return &edge;
        }
        return nullptr;
      };
      // The edge over the last place alone comes first.
      const Edge* edge = next();
      bool single = edge != nullptr && edge->places == 1;
      omitUnless(single ? edge : nullptr, row(end), row(end - 1), words);
      for (edge = single ? next() : edge; edge != nullptr; edge = next()) {
        takeLesser(*edge, row(end), row((size_t)edge->first), words);
      }
    }
    // Compares with the most that may be left out, from the highest bit on.
    const Bits* last = row(paths.places);
    Bits same;
    std::copy_n(bits.begin(), words, same.begin());
    std::fill_n(bits.begin(), words, 0);
    for (size_t p = planes; p-- > 0;) {
      bool bit = (paths.omissible() >> p & 1) != 0;
      for (size_t w = 0; w < words; w++) {
        if (bit) bits[w] |= same[w] & ~last[p][w];
        same[w] &= bit ? last[p][w] : ~last[p][w];
      }
    }
    add(bits, same, words);
  }

  std::span<const Place> placesBy(int reading) {
    std::span<Place>& ordered = places[(size_t)reading];
    if (!ordered.empty()) return ordered;
    ordered = pool.make_span<Place>(paths.places);
    std::vector<Edge*> covering;
    for (int32_t p = 0; p < (int32_t)paths.places; p++) {
      covering.clear();
      int64_t docs = 0;
      for (Edge& edge : edges) {
        int64_t inEdge = edge.docs[(size_t)reading];
        if (inEdge == 0 || edge.first > p || edge.first + edge.places <= p) continue;
        covering.push_back(&edge);
        docs += inEdge;
      }
      ordered[(size_t)p] = {pool.copy_span(std::span(covering)), docs};
    }
    std::ranges::stable_sort(ordered, {}, &Place::docs);
    return ordered;
  }

public:
  Matches(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment)
      : pool(pool), segment(segment), paths(weight.getQuery()), found(pool.make<Bits>()), covered(pool.make<Bits>()) {
    std::vector<Term> present;
    std::vector<uint8_t> allowed;
    edges = pool.make_span<Edge>(weight.getEdges().size());
    size_t kept = 0;
    bool joined = false;
    std::vector<const TypoWeight::Alternative*> alternatives;
    for (const TypoWeight::Edge& from : weight.getEdges()) {
      alternatives.clear();
      for (const auto& a : from.alternatives) alternatives.push_back(&a);
      std::ranges::stable_sort(alternatives, std::greater<>(), [](const auto* a) { return std::popcount(a->readings); });
      Edge edge{.first = from.first, .places = from.places, .begin = present.size(), .end = {}, .docs = {}, .bits = nullptr};
      for (const auto* a : alternatives) {
        int64_t docFreq = a->docFreq(segment);
        if (docFreq == 0) continue;
        present.push_back({a->phrase == nullptr ? a->info->docsState((size_t)segment.ord) : nullptr, a->phrase});
        allowed.push_back((uint8_t)(a->readings | 1 << ANY));
        for (size_t r = 0; r <= ANY; r++) {
          if (!(allowed.back() >> r & 1)) continue;
          edge.docs[r] += docFreq;
          edge.end[r] = present.size();
        }
      }
      if (edge.begin == present.size()) continue;
      edge.bits = pool.make<Bits>();
      edges[kept++] = edge;
      paths.reachBack(from.places);
      joined |= from.places > 1;
    }
    edges = edges.first(kept);
    terms = pool.copy_span(std::span(present));
    readings = pool.copy_span(std::span(allowed));
    next = pool.make_span<int32_t>(terms.size());
    std::ranges::transform(terms, next.begin(), [this](const Term& term) { return firstUnread(term); });
    planes = (size_t)std::bit_width(paths.omissible() + 1);
    if (paths.required > 1 && (joined || !paths.all())) omitted = pool.make_span<Bits>(paths.rows * planes);
  }

  // Adds the matches of [from, to) by a reading, or ANY, to out, bit 0 being base,
  // and returns the first document from which on there may be more: to, or a later
  // one. Windows ascend.
  int32_t fill(int reading, uint64_t* out, int32_t base, int32_t from, int32_t to) {
    assert(base <= from && from < to && to - base <= WINDOW_SIZE);
    window++;
    size_t words = (size_t)(to - base + 63) >> 6;
    size_t leads = paths.places - paths.required + 1;
    std::fill_n(found->begin(), words, 0);
    int32_t after = END;
    std::span<const Place> places = placesBy(reading);
    for (const Place& place : places.first(leads)) {
      after = std::min(after, cover(place, reading, *found, words, base, from, to));
    }
    after = std::max(after, to);
    for (const Place& place : places.subspan(leads)) {
      if (!narrow(*found, words, base, from, to)) return after;
      std::fill_n(covered->begin(), words, 0);
      int32_t next = cover(place, reading, *covered, words, base, from, to);
      if (!paths.all()) continue;
      after = std::max(after, next);
      for (size_t w = 0; w < words; w++) (*found)[w] &= (*covered)[w];
    }
    auto isJoin = [this](const Edge& edge) { return edge.places > 1 && edge.window == window && edge.any; };
    if (paths.required > 1 && (!paths.all() || std::ranges::any_of(edges, isJoin))) followPaths(*found, words);
    for (size_t w = 0; w < words; w++) out[w] |= (*found)[w];
    return after;
  }

  void reset() {
    for (Edge& edge : edges) edge.next = 0;
    for (size_t t = 0; t < terms.size(); t++) {
      next[t] = firstUnread(terms[t]);
      assert(terms[t].phrase == nullptr);
      if (terms[t].docs != nullptr) terms[t].docs->reset();
    }
  }
};

// Windows of documents side by side, 1 << shift of them in each.
struct Windows {
  int32_t base = 0;
  int32_t end = 0;
  int shift = 0;

  size_t count() const { return ((size_t)(end - base) + (1u << shift) - 1) >> shift; }
  size_t of(int32_t doc) const { return (size_t)(doc - base) >> shift; }
};

// Where a term may have documents, and the most that one of them can score there. A
// long list tells it by its blocks, or by groups of them. Of a short one, which is
// a single block, the documents are read.
class Outline {
public:
  // Windows are looked at from afar, all of them, and some then from close up.
  enum Distance { FAR, CLOSE };

private:
  std::span<int32_t> docs;  // of a short list
  float highest = 0.0f;     // of any document
  ImpactsIndex impacts;
  // For each distance, the first document or block that is not behind the last
  // windows, and the first group.
  std::array<int32_t, 2> at = {};
  std::array<int32_t, 2> group = {};

  template <class LastDoc, class Highest>
  static void raise(const Windows& windows, int32_t& at, int32_t count, float* to, LastDoc&& lastDoc,
                    Highest&& highest) {
    for (int32_t from = windows.base; at < count; at++) {
      int32_t last = std::min(lastDoc(at), windows.end - 1);
      float here = highest(at);
      for (size_t w = windows.of(from); w <= windows.of(last); w++) to[w] = std::max(to[w], here);
      from = last + 1;
      if (from == windows.end) break;
    }
  }

public:
  Outline(MemPool& pool, const TermsEnum::PostingsState& state, const Similarity::BM25Scorer& bm25, float weight) {
    if (state.docsEnd == state.docsStart) {
      docs = pool.make_span<int32_t>(1);
      docs[0] = state.pulsedDoc;
      highest = roundedClauseScore(weight * bm25.highestScore());
      return;
    }
    auto& list = *pool.make<DocsOnlyEnum>(state);
    impacts.build(pool, list, bm25, weight);
    highest = impacts.globalMaxImpact();
    if (state.docFreq >= Postings::DOCS_BLOCK_SIZE) return;
    docs = pool.make_span<int32_t>((size_t)state.docFreq);
    for (int32_t& doc : docs) doc = list.nextDoc();
  }

  // Raises the score of each window that may have a document. Windows ascend. A list
  // with more than mostBlocks is looked at by groups.
  void raise(const Windows& windows, Distance distance, int64_t mostBlocks, float* to) {
    int32_t& from = at[distance];
    if (!docs.empty()) {
      const int32_t* end = docs.data() + docs.size();
      const int32_t* doc = screaming::gallopLowerBound((const int32_t*)docs.data() + from, end, windows.base);
      for (; doc < end && *doc < windows.end; doc++) {
        float& score = to[windows.of(*doc)];
        score = std::max(score, highest);
      }
      from = (int32_t)(doc - docs.data());
    } else if (impacts.blockCount() > mostBlocks) {
      int32_t& first = group[distance];
      first = impacts.groupContainingFrom(first, windows.base);
      raise(windows, first, impacts.numGroups(), to, [&](int32_t g) { return impacts.groupLastDoc(g); },
            [&](int32_t g) { return impacts.maxGroupImpactInRange(g, g); });
    } else {
      from = impacts.blockContainingFrom(from, windows.base);
      raise(windows, from, impacts.blockCount(), to, [&](int32_t b) { return impacts.lastDoc(b); },
            [&](int32_t b) { return impacts.impact(b); });
    }
  }
};

// The scores of documents, some at a time, from cursors of its own, as the scores
// of a window's documents are wanted only when all of them are known.
//
// The reading with the largest factor comes first. What only further ones allow is
// looked up for the documents alone that can still get a better score by it. To
// know that, an imagined document that has every spelling at its highest score
// goes the same way as the others, in the same order. No operation on the way gives
// less for more, rounding included, so nothing gets a better score by a reading
// than it does. There is one such document for the segment, and one for each window
// that is looked at.
//
// What an edge needs of its alternatives is the scores of given documents, and
// the highest one they can give, anywhere or in a window.
class Prices {
public:
  static constexpr int32_t BATCH = 128;
  using Floats = std::array<float, BATCH>;
  // The most that a document can have by each lane. If words may be missing, the
  // first one stands for all.
  using Limits = std::array<float, std::size(READINGS)>;

private:

  struct PairScorer {
    PhraseQuery::Scorer& phrase;
    const Similarity::BM25Scorer& bm25;
    float weight;
    std::optional<NormsReader::Iterator> norms = {};

    // These may only have both words, in any place.
    int32_t docId() const { return phrase.approximationDocId(); }
    int32_t advance(int32_t target) { return phrase.approximationAdvance(target); }

    bool matches() const { return phrase.matches(); }
    float score() {
      int64_t norm = 0;
      if (norms) {
        norms->advance(docId());
        norm = norms->value();
      }
      return roundedClauseScore(weight * bm25.score((float)phrase.numMatches(), norm));
    }
  };

  struct Term {
    const TypoWeight::Alternative* alternative;
    TermQuery::Scorer* scorer = nullptr;  // made for the first document it may have
    PairScorer* pairs = nullptr;          // the same for a split
    std::array<Outline*, 2> outlines = {};  // its own or those of its halves, made for the first windows
  };

  // The terms of one edge in one field that the same readings allow.
  struct Row {
    int32_t field;
    uint8_t lanes;
    size_t begin;
    size_t end;
    int64_t blocks;      // of the lists of its terms
    int64_t pairs;       // documents that may have one of its splits
    Floats* scores;      // the best one of them for each document
    bool found = false;  // for any document
  };

  struct Edge {
    int32_t first;
    int32_t places;
    size_t begin;  // of its rows, field by field
    size_t end;
    std::array<float, std::size(READINGS)> highest = {};  // by this lane or a later one
  };

  // A reading that may be the best one for some document of the segment.
  struct Lane {
    Reading reading;
    float factor;
  };

  // Documents of a batch that a lane is wanted for.
  struct Wanted {
    int32_t count;
    std::array<int32_t, BATCH> docs;
    std::array<int32_t, BATCH> at;

    // Keeps those that have less than a lane may give them.
    void narrow(const float* scores, float highest) {
      int32_t kept = 0;
      for (int32_t i = 0; i < count; i++) {
        docs[(size_t)kept] = docs[(size_t)i];
        at[(size_t)kept] = at[(size_t)i];
        kept += (int32_t)(scores[at[(size_t)i]] < highest);
      }
      count = kept;
    }
  };

  MemPool& pool;
  const TypoWeight& weight;
  IndexReader::Segment& segment;
  std::span<Term> terms;     // row by row
  std::span<int32_t> next;   // by term: no unread document is before it
  std::span<Row> rows;
  std::span<Edge> edges;
  std::span<Lane> lanes;
  Paths paths;
  PathStates states;
  Limits highest;             // in the segment
  std::array<int64_t, 1 << std::size(READINGS)> termsByLanes = {};  // one bit for each lane
  std::array<int64_t, 1 << std::size(READINGS)> blocksByLanes = {};
  std::array<int64_t, 1 << std::size(READINGS)> pairsByLanes = {};
  std::span<Floats> reached;  // the best paths, row by row, then by state
  // For the scores of one edge.
  Floats price;  // of one field
  Floats best;   // of the fields
  Floats sum;
  Floats part;
  Floats read;   // the part by one reading, if words may be missing
  Wanted batch;
  Wanted wanted;
  float tie;

  Floats& row(size_t end, size_t state) { return reached[end % paths.rows * states.count + state]; }

  TermQuery::Scorer& open(Term& term) {
    if (term.scorer != nullptr) return *term.scorer;
    const auto& a = *term.alternative;
    auto [norms, bm25] = a.bm25.at(pool, segment, weight.getField(a.field));
    auto* docs = a.info->useDocsEnum<DocsEnumTier::FREQS>(pool, segment);
    return *(term.scorer = pool.make<TermQuery::Scorer>(*docs, norms, bm25, a.weight));
  }

  PairScorer& openPairs(Term& term) {
    if (term.pairs != nullptr) return *term.pairs;
    const auto& a = *term.alternative;
    auto [norms, bm25] = a.bm25.at(pool, segment, weight.getField(a.field));
    auto& phrase = *(PhraseQuery::Scorer*)a.phrase->createScorer(pool, segment);
    term.pairs = pool.make<PairScorer>(phrase, *bm25, a.weight);
    if (norms != nullptr) term.pairs->norms.emplace(*norms);
    return *term.pairs;
  }

  static int32_t probe(TermQuery::Scorer& scorer, int32_t doc) { return scorer.advanceScoredProbe(doc); }
  static int32_t probe(PairScorer& scorer, int32_t doc) { return scorer.advance(doc); }
  static bool has(TermQuery::Scorer&) { return true; }
  static bool has(PairScorer& scorer) { return scorer.matches(); }
  static float scoreHere(TermQuery::Scorer& scorer) { return scorer.scoreDoc(scorer.docId(), scorer.docsEnum.termFreq()); }
  static float scoreHere(PairScorer& scorer) { return scorer.score(); }

  // Raises the scores of the wanted documents that a term has, and returns the
  // document where it then stands.
  template <class Scorer>
  static int32_t lookUp(Scorer& scorer, const Wanted& wanted, float* scores) {
    const int32_t* docs = wanted.docs.data();
    int32_t n = wanted.count;
    int32_t doc = scorer.docId();
    int32_t i = 0;
    while ((i = TermQuery::Scorer::leapfrogCandidate(docs, n, i, doc)) < n) {
      if (doc < docs[i]) doc = probe(scorer, docs[i]);
      if (doc == docs[i] && has(scorer)) {
        float& to = scores[wanted.at[(size_t)i]];
        to = std::max(to, scoreHere(scorer));
      }
      if (++i == n) break;
    }
    return doc;
  }

  // The best score of each wanted document that has one of the terms.
  void lookUp(Row& row, const Wanted& wanted, size_t size) {
    row.found = false;
    float* scores = row.scores->data();
    for (size_t t = row.begin; t < row.end; t++) {
      if (next[t] > wanted.docs[(size_t)wanted.count - 1]) continue;
      if (!row.found) std::fill_n(scores, size, NO_MATCH);
      row.found = true;
      next[t] = terms[t].alternative->phrase != nullptr ? lookUp(openPairs(terms[t]), wanted, scores)
          : lookUp(open(terms[t]), wanted, scores);
    }
  }

  // Scores an edge by one reading into part. False if no document has it. Without
  // wanted documents the rows are taken as they are.
  bool scoreEdge(const Edge& edge, size_t lane, const Wanted* wanted, size_t size) {
    bool any = false;
    for (size_t r = edge.begin; r < edge.end;) {
      int32_t field = rows[r].field;
      bool here = false;
      for (; r < edge.end && rows[r].field == field; r++) {
        Row& row = rows[r];
        if (!(row.lanes >> lane & 1)) continue;
        if (wanted != nullptr && std::countr_zero(row.lanes) == (int)lane) lookUp(row, *wanted, size);
        if (!row.found) continue;
        if (!here) std::copy_n(row.scores->begin(), size, price.begin());
        else for (size_t i = 0; i < size; i++) price[i] = std::max(price[i], (*row.scores)[i]);
        here = true;
      }
      if (!here) continue;
      if (!any) {
        std::fill_n(best.begin(), size, NO_MATCH);
        std::fill_n(sum.begin(), size, 0.0f);
      }
      any = true;
      for (size_t i = 0; i < size; i++) {
        best[i] = std::max(best[i], price[i]);
        sum[i] += price[i] > NO_MATCH ? price[i] : 0.0f;
      }
    }
    if (!any) return false;
    for (size_t i = 0; i < size; i++) {
      part[i] = best[i] > NO_MATCH ? disMaxScore(best[i], sum[i], tie) : NO_MATCH;
    }
    return true;
  }

  // Where words may be missing an edge has the best one of its readings. Without
  // documents the rows are taken as they are.
  bool scoreByBestReading(const Edge& edge, const Wanted* docs, size_t size) {
    bool any = false;
    std::fill_n(read.begin(), size, NO_MATCH);
    if (docs != nullptr) wanted = *docs;
    for (size_t l = 0; l < lanes.size(); l++) {
      if (docs != nullptr && l > 0) wanted.narrow(read.data(), edge.highest[l]);
      if (docs != nullptr && wanted.count == 0) break;
      if (!scoreEdge(edge, l, docs != nullptr ? &wanted : nullptr, size)) continue;
      any = true;
      for (size_t i = 0; i < size; i++) read[i] = std::max(read[i], times(lanes[l].factor, part[i]));
    }
    std::copy_n(read.begin(), size, part.begin());
    return any;
  }

  static float times(float factor, float score) {
    return score > NO_MATCH ? roundedClauseScore(factor * score) : NO_MATCH;
  }

  // Without joins there is one path, which takes each place that a document has: no
  // part lowers a score.
  template <class ScoreEdge>
  void addPlaces(float* scores, size_t size, ScoreEdge&& scoreEdge) {
    std::array<int32_t, BATCH> covered;
    std::fill_n(covered.begin(), size, 0);
    std::fill_n(scores, size, 0.0f);
    for (const Edge& edge : edges) {
      if (!scoreEdge(edge)) continue;
      for (size_t i = 0; i < size; i++) {
        bool has = part[i] > NO_MATCH;
        scores[i] += has ? part[i] : 0.0f;
        covered[i] += has;
      }
    }
    for (size_t i = 0; i < size; i++) scores[i] = covered[i] < (int32_t)paths.required ? NO_MATCH : scores[i];
  }

  // The best paths over all places, where scoreEdge gives the part of an edge.
  template <class ScoreEdge>
  void followPaths(float* scores, size_t size, ScoreEdge&& scoreEdge) {
    if (paths.rows == 2) return addPlaces(scores, size, scoreEdge);
    size_t at = 0;
    for (size_t end = 0; end <= paths.places; end++) {
      for (size_t s = 0; s < states.count; s++) {
        std::fill_n(row(end, s).begin(), size, end == 0 && s == 0 ? 0.0f : NO_MATCH);
      }
      for (size_t s = 0; end > 0 && states.omit(s) < states.count; s++) {
        std::copy_n(row(end - 1, s).begin(), size, row(end, states.omit(s)).begin());
      }
      for (; at < edges.size() && (size_t)(edges[at].first + edges[at].places) == end; at++) {
        const Edge& edge = edges[at];
        if (!scoreEdge(edge)) continue;
        for (size_t s = 0; s < states.count; s++) {
          Floats& to = row(end, states.take(s, edge.places));
          const Floats& from = row((size_t)edge.first, s);
          for (size_t i = 0; i < size; i++) to[i] = std::max(to[i], from[i] + part[i]);
        }
      }
    }
    std::fill_n(scores, size, NO_MATCH);
    for (size_t s = states.enough(); s < states.count; s++) {
      const Floats& last = row(paths.places, s);
      for (size_t i = 0; i < size; i++) scores[i] = std::max(scores[i], last[i]);
    }
  }

  // The scores by a lane of documents that have what the rows say.
  void scoreRows(size_t lane, float* scores, size_t size) {
    if (!paths.all()) {
      followPaths(scores, size, [&](const Edge& edge) { return scoreByBestReading(edge, nullptr, size); });
      return;
    }
    followPaths(scores, size, [&](const Edge& edge) { return scoreEdge(edge, lane, nullptr, size); });
    for (size_t i = 0; i < size; i++) scores[i] = times(lanes[lane].factor, scores[i]);
  }

  // The scores of the document that has everything at its highest.
  void imagine() {
    for (Row& row : rows) {
      row.found = true;
      (*row.scores)[0] = NO_MATCH;
      for (size_t t = row.begin; t < row.end; t++) {
        const auto& a = *terms[t].alternative;
        float score = roundedClauseScore(a.weight * a.bm25.highestScore());
        (*row.scores)[0] = std::max((*row.scores)[0], score);
      }
    }
    highest.fill(NO_MATCH);
    for (size_t l = 0; l < limits(); l++) scoreRows(l, &highest[l], 1);
    if (paths.all()) return;
    for (Edge& edge : edges) {
      for (size_t l = lanes.size(); l-- > 0;) {
        edge.highest[l] = scoreEdge(edge, l, nullptr, 1) ? times(lanes[l].factor, part[0]) : NO_MATCH;
        if (l + 1 < lanes.size()) edge.highest[l] = std::max(edge.highest[l], edge.highest[l + 1]);
      }
    }
  }

  // Raises the score of each window where a term may have a document.
  void raise(Term& term, const Windows& windows, Outline::Distance distance, int64_t mostBlocks, float* to) {
    const auto& a = *term.alternative;
    bool split = a.phrase != nullptr;
    if (term.outlines[0] == nullptr) {
      const auto& bm25 = *a.bm25.at(pool, segment, weight.getField(a.field)).second;
      for (size_t i = 0; i <= (size_t)split; i++) {
        auto* info = split ? a.halves[i] : a.info;
        term.outlines[i] = pool.make<Outline>(pool, *info->docsState((size_t)segment.ord), bm25, a.weight);
      }
    }
    if (!split) return term.outlines[0]->raise(windows, distance, mostBlocks, to);
    // A pair is no more frequent than either word.
    Floats halves[2];
    size_t size = windows.count();
    for (size_t i = 0; i < 2; i++) {
      std::fill_n(halves[i].begin(), size, NO_MATCH);
      term.outlines[i]->raise(windows, distance, mostBlocks, halves[i].data());
    }
    for (size_t w = 0; w < size; w++) to[w] = std::max(to[w], std::min(halves[0][w], halves[1][w]));
  }

  // If words may be missing, any lane may give a part.
  bool wantsRow(const Row& row, uint32_t wantedLanes) const { return !paths.all() || (row.lanes & wantedLanes) != 0; }

public:
  Prices(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment)
      : pool(pool), weight(weight), segment(segment), paths(weight.getQuery()), states(paths), tie(weight.getQuery().getTie()) {
    using Alternative = TypoWeight::Alternative;
    auto allows = [](const Alternative& a, Reading reading) { return (a.readings >> (int)reading & 1) != 0; };
    std::vector<std::vector<const Alternative*>> present;  // by edge
    for (const auto& edge : weight.getEdges()) {
      auto& here = present.emplace_back();
      for (const auto& a : edge.alternatives) {
        if (a.docFreq(segment) > 0) here.push_back(&a);
      }
      std::ranges::stable_sort(here, {}, [](const Alternative* a) { return std::pair(a->field, a->readings); });
    }
    // A reading that allows no more than one with a larger factor is never the
    // best one, or not the first one.
    lanes = pool.make_span<Lane>(std::size(READINGS));
    size_t kept = 0;
    for (Reading reading : READINGS) {
      auto allowsMore = [&](const Lane& lane) {
        return std::ranges::any_of(present, [&](const auto& here) {
          return std::ranges::any_of(here, [&](const Alternative* a) {
            return allows(*a, reading) && !allows(*a, lane.reading);
          });
        });
      };
      if (!std::ranges::all_of(lanes.first(kept), allowsMore)) continue;
      lanes[kept++] = {reading, READING_FACTORS[(int)reading] * weight.getMultiplier()};
    }
    lanes = lanes.first(kept);

    std::vector<Term> allTerms;
    std::vector<Row> allRows;
    edges = pool.make_span<Edge>(present.size());
    for (size_t e = 0; e < edges.size(); e++) {
      size_t begin = allRows.size();
      uint8_t readings = 0;
      for (const Alternative* a : present[e]) {
        if (allRows.size() == begin || allRows.back().field != a->field || readings != a->readings) {
          readings = a->readings;
          uint8_t in = 0;
          for (size_t l = 0; l < kept; l++) in |= (uint8_t)((int)allows(*a, lanes[l].reading) << l);
          allRows.push_back({.field = a->field, .lanes = in, .begin = allTerms.size(), .end = allTerms.size(),
                             .blocks = 0, .pairs = 0, .scores = pool.make<Floats>()});
        }
        if (a->phrase != nullptr) {
          allRows.back().pairs += a->docFreq(segment);
          for (auto* half : a->halves) allRows.back().blocks += half->docsState((size_t)segment.ord)->docFreq / Postings::DOCS_BLOCK_SIZE + 1;
        } else {
          allRows.back().blocks += a->docFreq(segment) / Postings::DOCS_BLOCK_SIZE + 1;
        }
        allTerms.push_back({a});
        allRows.back().end++;
      }
      const auto& from = weight.getEdges()[e];
      edges[e] = {.first = from.first, .places = from.places, .begin = begin, .end = allRows.size()};
      paths.reachBack(from.places);
    }
    terms = pool.copy_span(std::span(allTerms));
    rows = pool.copy_span(std::span(allRows));
    next = pool.make_span<int32_t>(terms.size());
    std::ranges::transform(terms, next.begin(), [&](const Term& term) {
      const auto& a = *term.alternative;
      return a.phrase != nullptr ? 0 : DocsOnlyEnum::firstDocLowerBound(*a.info->docsState((size_t)segment.ord));
    });
    for (uint32_t wantedLanes = 1; wantedLanes < termsByLanes.size(); wantedLanes++) {
      for (const Row& row : rows) {
        if (!wantsRow(row, wantedLanes)) continue;
        termsByLanes[wantedLanes] += (int64_t)(row.end - row.begin);
        blocksByLanes[wantedLanes] += row.blocks;
        pairsByLanes[wantedLanes] += row.pairs;
      }
    }
    reached = pool.make_span<Floats>(paths.rows * states.count);
    std::iota(batch.at.begin(), batch.at.end(), 0);
    imagine();
  }

  // How many limits there are.
  size_t limits() const { return paths.all() ? lanes.size() : 1; }
  // Of any document of the segment.
  const Limits& getHighest() const { return highest; }

  // The lanes by which a document can have floor or more.
  uint32_t lanesFrom(const Limits& limits, float floor) const {
    uint32_t from = 0;
    for (size_t l = 0; l < limits.size(); l++) from |= (uint32_t)(limits[l] > NO_MATCH && limits[l] >= floor) << l;
    return from;
  }

  uint8_t readingsOf(uint32_t wantedLanes) const {
    uint8_t readings = 0;
    for (; wantedLanes != 0; wantedLanes &= wantedLanes - 1) {
      readings |= TypoWeight::bitOf(lanes[(size_t)std::countr_zero(wantedLanes)].reading);
    }
    return readings;
  }

  int64_t countTerms(uint32_t wantedLanes) const { return termsByLanes[wantedLanes]; }
  // Of all of their lists that have no more than so many.
  int64_t countBlocks(uint32_t wantedLanes, int64_t mostBlocks) const {
    return std::min(blocksByLanes[wantedLanes], termsByLanes[wantedLanes] * mostBlocks);
  }
  // How many documents at most have a pair of words, whose text has to be read.
  int64_t countPairs(uint32_t wantedLanes) const { return pairsByLanes[wantedLanes]; }

  // The most that a document of each window can have by the wanted lanes. Windows
  // ascend, those from close up among themselves.
  void look(const Windows& windows, Outline::Distance distance, uint32_t wantedLanes, int64_t mostBlocks,
            std::span<Floats> limits) {
    size_t size = windows.count();
    assert(size <= BATCH);
    for (Row& row : rows) {
      row.found = wantsRow(row, wantedLanes);
      if (!row.found) continue;
      std::fill_n(row.scores->begin(), size, NO_MATCH);
      for (size_t t = row.begin; t < row.end; t++) raise(terms[t], windows, distance, mostBlocks, row.scores->data());
    }
    for (size_t l = 0; l < limits.size(); l++) {
      if (wantedLanes >> l & 1) scoreRows(l, limits[l].data(), size);
      else std::fill_n(limits[l].begin(), size, NO_MATCH);
    }
  }

  // Scores n documents, none of which has more than limits, or says that one does
  // not match. They ascend, and are behind those of the calls before. A reading that
  // cannot be the best one, or not give floor, is not looked at to the end, and has
  // no more than it then seems to have.
  void score(const int32_t* docs, int32_t n, float* scores, const Limits& limits, float floor = NO_MATCH,
             Reading* readings = nullptr) {
    assert(0 < n && n <= BATCH);
    size_t size = (size_t)n;
    batch.count = n;
    std::copy_n(docs, size, batch.docs.begin());
    if (!paths.all()) {
      followPaths(scores, size, [&](const Edge& edge) { return scoreByBestReading(edge, &batch, size); });
      return;
    }
    std::fill_n(scores, size, NO_MATCH);
    wanted = batch;
    for (size_t l = 0; l < lanes.size(); l++) {
      float most = *std::max_element(limits.begin() + (ptrdiff_t)l, limits.end());
      if (l > 0) wanted.narrow(scores, most);
      if (wanted.count == 0 || most < floor) break;
      if (SkipStats::enabled) SkipStats::typoDocsByReading[(int)lanes[l].reading] += wanted.count;
      followPaths(read.data(), size, [&](const Edge& edge) { return scoreEdge(edge, l, &wanted, size); });
      for (size_t i = 0; i < size; i++) {
        float score = times(lanes[l].factor, read[i]);
        if (readings != nullptr && score > scores[i]) readings[i] = lanes[l].reading;
        scores[i] = std::max(scores[i], score);
      }
    }
  }
};

// Which windows ahead can still have a document with a given score or more, the
// floor. Terms are looked at for many windows together: what that costs is to open
// them, and to pass over their blocks once.
//
// It is held against what there is to save, which is to read and score matches. How
// many of them are ahead is told by the windows that were read. A look has to cost
// less than the matches it is about, and all looks together no more than they saved
// and a small share of the matches read: a query that nothing can be passed over
// for loses only that share. Without a look windows are taken to have the most that
// there is in the segment.
class Outlook {
  // From afar windows are as wide as those that are read. From close up they are as
  // narrow as a block of a word that is in every other document.
  static constexpr int WIDE = std::countr_zero((uint32_t)Matches::WINDOW_SIZE);
  static constexpr int NARROW = std::countr_zero((uint32_t)Postings::DOCS_BLOCK_SIZE) + 1;
  static constexpr size_t FIRST = 8;  // windows from afar, then four times as many each time
  // Measured in matches: what a term costs, and what each of its blocks does. A list
  // that has more blocks than there are matches is looked at by groups of them.
  static constexpr double TERM = 4;
  static constexpr double BLOCK = 0.25;
  static constexpr double SHARE = 1.0 / 32;

  using Limits = Prices::Limits;

  // Of the looks from one distance, in matches.
  struct Account {
    double spent = 0;
    double saved = 0;
  };

  Prices& prices;
  int32_t maxDoc;
  size_t many = FIRST;
  Account far;
  Account close;
  Windows windows;
  bool looked = false;  // at these windows
  std::array<Prices::Floats, std::size(READINGS)> wide;    // by lane, their limits
  std::array<Prices::Floats, std::size(READINGS)> narrow;  // and of the parts of one
  int64_t docsRead = 0;
  int64_t matchesRead = 0;

  std::span<Prices::Floats> byLane(std::array<Prices::Floats, std::size(READINGS)>& limits) const {
    return std::span(limits).first(prices.limits());
  }

  // Whether to look at docs documents side by side, so many of which are to be read.
  // Then it is paid.
  bool affords(Account& account, uint32_t lanes, double toRead, int64_t docs, int64_t mostBlocks) {
    double cost = (double)prices.countTerms(lanes) * TERM;
    double most = std::min(toRead, account.saved + (double)matchesRead * SHARE - account.spent);
    if (cost <= most) cost += (double)prices.countBlocks(lanes, mostBlocks) * BLOCK * (double)docs / maxDoc;
    if (cost > most && !TypoQuery::lookAheadForTests) return false;
    account.spent += cost;
    return true;
  }

  // Looks at windows from the one with this document on.
  void look(int32_t doc, float floor) {
    uint32_t lanes = prices.lanesFrom(prices.getHighest(), floor);
    windows = {.base = doc >> WIDE << WIDE, .shift = WIDE};
    windows.end = (int32_t)std::min<int64_t>(maxDoc, (int64_t)windows.base + ((int64_t)many << WIDE));
    int64_t mostBlocks = (int64_t)expect(maxDoc);
    looked = affords(far, lanes, expect(windows.end - doc), windows.end - doc, mostBlocks);
    if (!looked) return;
    prices.look(windows, Outline::FAR, lanes, mostBlocks, byLane(wide));
    for (size_t w = 0; w < windows.count(); w++) {
      bool can = false;
      for (size_t l = 0; l < prices.limits(); l++) can |= wide[l][w] >= floor;
      if (!can) far.saved += expect(1 << WIDE);
    }
    many = std::min(many * 4, (size_t)Prices::BATCH);
  }

public:
  // Documents side by side, and the most that one of them can have.
  struct Window {
    int32_t start;
    int32_t end;
    Limits limits;
    uint32_t passed = 0;  // the narrow ones in it that cannot have floor, bit by bit

    // Calls fn(from, to) for each run of parts that can have floor, or of the others.
    template <class Fn>
    void forRuns(bool canHaveFloor, Fn&& fn) const {
      auto can = [this](int32_t doc) { return (passed >> ((doc >> NARROW) - (start >> NARROW)) & 1) == 0; };
      for (int32_t from = start, to = start; from < end; from = to) {
        do to = std::min(end, ((to >> NARROW) + 1) << NARROW);
        while (to < end && can(to) == can(from));
        if (can(from) == canHaveFloor) fn(from, to);
      }
    }
  };

  Outlook(Prices& prices, int32_t maxDoc) : prices(prices), maxDoc(maxDoc) {}

  // How many matches so many documents have, going by those that were read.
  double expect(int64_t docs) const {
    return docsRead == 0 ? 0.0 : (double)docs * (double)matchesRead / (double)docsRead;
  }

  void addRead(int64_t docs, int64_t matches) {
    docsRead += docs;
    matchesRead += matches;
  }

  // The first window that can have floor, or what is left of it from this document
  // on. It is empty if there is none, and longer if nothing was looked at.
  Window next(int32_t from, float floor) {
    Window window = {.start = maxDoc, .end = maxDoc, .limits = prices.getHighest()};
    if (prices.lanesFrom(window.limits, floor) == 0) return window;
    for (int32_t end; from < maxDoc; from = end) {
      if (from >= windows.end) look(from, floor);
      if (!looked) {
        window.start = from;
        break;
      }
      assert(from >= windows.base);
      size_t w = windows.of(from);
      end = (int32_t)std::min<int64_t>(windows.end, windows.base + ((int64_t)(w + 1) << WIDE));
      for (size_t l = 0; l < prices.limits(); l++) window.limits[l] = wide[l][w];
      if (prices.lanesFrom(window.limits, floor) == 0) continue;
      window.start = from;
      window.end = end;
      break;
    }
    return window;
  }

  // Takes a closer look at a window with so many documents to read, and maybe so
  // many matches, if they are enough for it, and says whether it did. What is left
  // has lower limits.
  bool narrowDown(Window& window, double docs, double matches, float floor) {
    uint32_t lanes = prices.lanesFrom(window.limits, floor);
    int32_t size = window.end - window.start;
    int64_t mostBlocks = (int64_t)(docs * maxDoc / size);
    if (!affords(close, lanes, docs, size, mostBlocks)) return false;
    Windows parts = {.base = window.start >> NARROW << NARROW, .end = window.end, .shift = NARROW};
    prices.look(parts, Outline::CLOSE, lanes, mostBlocks, byLane(narrow));
    window.limits.fill(NO_MATCH);
    for (size_t p = 0; p < parts.count(); p++) {
      Limits limits;
      limits.fill(NO_MATCH);
      for (size_t l = 0; l < prices.limits(); l++) limits[l] = narrow[l][p];
      if (prices.lanesFrom(limits, floor) != 0) raise(window.limits, limits);
      else window.passed |= 1u << p;
    }
    close.saved += matches * std::popcount(window.passed) / (double)parts.count();
    return true;
  }

  static void raise(Limits& limits, const Limits& by) {
    for (size_t l = 0; l < limits.size(); l++) limits[l] = std::max(limits[l], by[l]);
  }
};

class TypoScorer final : public WindowScorer<TypoScorer, TypoQuery::Scorer> {
  friend class WindowScorer<TypoScorer, TypoQuery::Scorer>;

  // The first window of a new place is small: a caller that skips along with
  // other clauses wants little of what is there. The next ones grow.
  static constexpr int32_t FIRST_WINDOW = 256;

  MemPool& pool;
  const TypoWeight& weight;
  IndexReader::Segment& segment;
  // One for a window's first reading, and so on; made when it is asked for.
  std::array<Matches*, std::size(READINGS)> matches = {};
  Prices* prices;      // null if unscored
  Outlook* outlook;    // the same
  float floor = NO_MATCH;  // a document that has less is not wanted
  uint32_t lanes = 0;      // by which one of the segment can have it
  bool byOneReading;
  int32_t windowSize = 0;
  Prices::Limits highest = {};  // that a document of the segment can have
  Prices::Limits limits = {};   // the same in the window
  int32_t unvisited = 0;  // the docs before it are visited or passed over
  int32_t scored = -1;
  float currentScore = 0.0f;
  Reading currentReading = Reading::TYPED;

  // Of lanes, or without scores all that there are.
  uint8_t readingsOf(uint32_t lanes) const {
    return prices != nullptr ? prices->readingsOf(lanes) : (uint8_t)((1u << std::size(READINGS)) - 1);
  }

  // Adds the matches by these readings.
  int32_t fill(uint8_t readings, uint64_t* out, int32_t base, int32_t from, int32_t to) {
    int32_t after = END;
    readings = byOneReading ? weight.widestOf(readings) : 1 << Matches::ANY;
    for (size_t i = 0; readings != 0; i++, readings &= (uint8_t)(readings - 1)) {
      if (matches[i] == nullptr) matches[i] = pool.make<Matches>(pool, weight, segment);
      after = std::min(after, matches[i]->fill(std::countr_zero(readings), out, base, from, to));
    }
    return after;
  }

  void clear(int32_t from, int32_t to) {
    for (int32_t at = from - windowStart; at < to - windowStart;) {
      int32_t n = std::min(64 - (at & 63), to - windowStart - at);
      windowBits[(size_t)at >> 6] &= ~(~0ULL >> (64 - n) << (at & 63));
      at += n;
    }
  }

  void fillWindow(int32_t target, int32_t end) {
    windowSize = target == nextWindowTarget ? std::clamp(windowSize * 4, FIRST_WINDOW, WINDOW_SIZE) : FIRST_WINDOW;
    windowStart = target;
    windowEnd = (int32_t)std::min<int64_t>(end, (int64_t)target + windowSize);
    if (floor > 0.0f) return fillFromFloor();
    std::fill_n(windowBits.begin(), (size_t)(windowEnd - windowStart + 63) >> 6, 0);
    limits = highest;
    nextWindowTarget = fill(readingsOf(lanes), windowBits.data(), windowStart, windowStart, windowEnd);
    if (prices != nullptr) outlook->addRead(windowEnd - windowStart, countWindow());
  }

  int64_t countWindow() const {
    int64_t count = 0;
    for (size_t w = 0; w < (size_t)(windowEnd - windowStart + 63) >> 6; w++) count += std::popcount(windowBits[w]);
    return count;
  }

  void fillFromFloor() {
    Outlook::Window window = outlook->next(windowStart, floor);
    if (window.start > windowStart) {
      // An empty window leads there.
      windowBits[0] = 0;
      windowEnd = windowStart + 1;
      nextWindowTarget = window.start;
      if (SkipStats::enabled) SkipStats::typoDocsPassedOver += window.start - windowStart;
      return;
    }
    windowEnd = window.end = std::min(windowEnd, window.end);
    std::fill_n(windowBits.begin(), (size_t)(windowEnd - windowStart + 63) >> 6, 0);
    uint32_t here = prices->lanesFrom(window.limits, floor);
    int32_t docs = windowEnd - windowStart;
    // Documents with a split are found by reading their text, and what is found is
    // scored. Either can be worth a closer look.
    int64_t pairs = prices->countPairs(here);
    bool narrowed = pairs > 0 && outlook->narrowDown(window, (double)pairs * docs / maxDoc, outlook->expect(docs), floor);
    if (narrowed) here = prices->lanesFrom(window.limits, floor);
    // Further on there may be other readings, if not here.
    bool every = here == lanes;
    int32_t after = windowEnd;
    if (window.passed == 0) {
      after = fill(readingsOf(here), windowBits.data(), windowStart, windowStart, windowEnd);
    } else {
      docs = 0;
      window.forRuns(true, [&](int32_t from, int32_t to) {
        int32_t more = fill(readingsOf(here), windowBits.data(), windowStart, from, to);
        if (to == windowEnd) after = more;
        docs += to - from;
      });
    }
    nextWindowTarget = every ? after : windowEnd;
    int64_t found = countWindow();
    outlook->addRead(docs, found);
    if (found > 0 && !narrowed && outlook->narrowDown(window, (double)found, (double)found, floor)) {
      window.forRuns(false, [this](int32_t from, int32_t to) { clear(from, to); });
    }
    limits = window.limits;
  }

  void scoreCurrent() {
    if (scored == docid) return;
    scored = docid;
    // The window may be ahead of the document.
    prices->score(&docid, 1, &currentScore, docid >= windowStart ? limits : highest, floor, &currentReading);
  }

  // Accepted matches are gathered, then scored together. The limits of a batch are
  // those of the windows that it is from.
  template <class Accept>
  int32_t fillBlock(int32_t* docs, float* scores, int32_t count, int32_t upTo, Accept&& accept) {
    upTo = std::min(upTo, maxDoc);
    int32_t from = std::max(unvisited, docid);
    int32_t filled = 0;
    int32_t done = 0;
    Prices::Limits gathered = limits;
    auto score = [&] {
      if (prices != nullptr) prices->score(docs + done, filled - done, scores + done, gathered, floor);
      else std::fill_n(scores + done, filled - done, 0.0f);
      done = filled;
      gathered = limits;
    };
    while (filled < count && from < upTo) {
      if (from >= windowEnd) {
        from = std::max(from, nextWindowTarget);
        if (from >= upTo) break;
        fillWindow(from, upTo);
        Outlook::raise(gathered, limits);
      }
      int32_t doc = findInWindow(from);
      if (doc >= upTo) {
        from = std::min(upTo, windowEnd);
        continue;
      }
      from = doc + 1;
      if (!accept(doc)) continue;
      docs[filled++] = doc;
      if (filled - done == Prices::BATCH) score();
    }
    if (filled > done) score();
    unvisited = std::max(unvisited, from);
    if (filled > 0) docid = docs[filled - 1];
    return filled;
  }

public:
  TypoScorer(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, Prices* prices)
      : WindowScorer(pool.make_span<uint64_t>((size_t)WINDOW_WORDS), segment.maxDoc()),
        pool(pool), weight(weight), segment(segment), prices(prices),
        outlook(prices != nullptr ? pool.make<Outlook>(*prices, segment.maxDoc()) : nullptr),
        byOneReading((size_t)weight.getQuery().requiredPlaces() == weight.getQuery().getTyped().places.size()) {
    if (prices == nullptr) return;
    limits = highest = prices->getHighest();
    lanes = prices->lanesFrom(highest, floor);
  }

  void setMinCompetitiveScore(float score) override {
    if (prices == nullptr || score <= floor) return;
    floor = score;
    lanes = prices->lanesFrom(highest, floor);
  }

  // Of any document. Windows are only looked at for a floor of the scorer's own,
  // which a parent can derive from this.
  float getMaxScore(int32_t) override {
    return prices != nullptr ? std::max(0.0f, *std::ranges::max_element(highest)) : 0.0f;
  }
  float getMaxScoreForSetup(int32_t upTo) override { return getMaxScore(upTo); }
  int32_t advanceShallowForSetup(int32_t target) override { return advanceShallow(target); }
  ScoreBounds getScoreBounds(int32_t upTo) override { return ScoreBounds::nonNegative(getMaxScore(upTo)); }

  int32_t next() override {
    if (docid == END) return END;
    return seek(std::max(docid + 1, unvisited));
  }

  float score() override {
    if (prices == nullptr) return 0.0f;
    scoreCurrent();
    return currentScore;
  }

  std::optional<Reading> reading() override {
    if (prices == nullptr || !byOneReading) return {};
    scoreCurrent();
    return currentReading;
  }

  int32_t fillScoreBlock(int32_t* docs, float* scores, int32_t count, int32_t upTo) override {
    return fillBlock(docs, scores, count, upTo, [](int32_t) { return true; });
  }

  int32_t fillAcceptedScoreBlock(int32_t* docs, float* scores, int32_t count, int32_t upTo,
                                 DocSetProbe& accepted) override {
    return fillBlock(docs, scores, count, upTo, [&](int32_t doc) LUXIR_INLINE { return accepted.get(doc); });
  }

  // The scores tell which candidates match, so no window is read for them.
  LUXIR_NO_STACK_PROTECTOR
  int32_t applyToCandidates(int32_t* docs, float* scores, int32_t size, bool required) override {
    if (prices == nullptr) return Query::Scorer::applyToCandidates(docs, scores, size, required);
    float found[Prices::BATCH];
    int32_t kept = 0;
    for (int32_t i = 0; i < size; i += Prices::BATCH) {
      int32_t n = std::min(size - i, Prices::BATCH);
      prices->score(docs + i, n, found, highest, required ? floor : NO_MATCH);
      for (int32_t j = 0; j < n; j++) {
        if (found[j] == NO_MATCH) continue;
        scores[i + j] += found[j];
        if (!required) continue;
        docs[kept] = docs[i + j];
        scores[kept] = scores[i + j];
        kept++;
      }
    }
    if (size > 0) unvisited = std::max(unvisited, docs[size - 1] + 1);
    return required ? kept : size;
  }

  void fillWindowBits(std::span<uint64_t> words, int32_t start, int32_t end) override {
    skipCount(SkipStats::countBulkFillCalls);
    int32_t limit = std::min(end, maxDoc);
    int32_t from = std::max(start, windowStart);
    for (; from < std::min(limit, windowEnd); from++) {
      from = findInWindow(from);
      if (from >= limit) break;
      words[(size_t)((from - start) >> 6)] |= 1ULL << ((from - start) & 63);
    }
    from = std::max(std::max(start, windowEnd), nextWindowTarget);
    if (from < limit) {
      windowStart = windowEnd = limit;
      limits = highest;
      nextWindowTarget = fill(readingsOf(lanes), words.data(), start, from, limit);
    }
    answered = std::max(answered, limit);
    unvisited = std::max(unvisited, limit);
  }

  // Candidates are looked up together as long as no word of the mask between them is
  // empty: so many documents cost less to read over than to begin again behind them.
  // But a split is looked for in the text of the candidates alone.
  void intersectCandidateBits(std::span<uint64_t> words, int32_t min) override {
    if (weight.readsPositions()) return Query::Scorer::intersectCandidateBits(words, min);
    Matches::Bits found;
    for (size_t begin = 0, end; begin < words.size(); begin = end) {
      end = begin + 1;
      if (words[begin] == 0) continue;
      while (end < words.size() && words[end] != 0 && end - begin < (size_t)WINDOW_WORDS) end++;
      int32_t base = min + (int32_t)begin * 64;
      int32_t last = min + (int32_t)end * 64 - 1 - std::countl_zero(words[end - 1]);
      std::fill_n(found.begin(), end - begin, 0);
      int32_t before = answered;
      fillWindowBits(found, base, last + 1);
      if (base <= docid && docid <= last) found[(size_t)(docid - base) >> 6] |= 1ULL << ((docid - base) & 63);
      for (size_t w = begin; w < end; w++) {
        words[w] &= found[w - begin];
        if (words[w] != 0) docid = std::max(docid, min + (int32_t)w * 64 + 63 - std::countl_zero(words[w]));
      }
      // The last one may be asked about again.
      if (docid != last) continue;
      answered = std::max(before, last);
      // It is in the window, or decided, unless this left an empty one behind it.
      if (windowStart != last + 1 || windowEnd != last + 1) continue;
      windowStart = last;
      windowBits[0] = 1;
    }
  }

  [[gnu::cold]] void reset() override {
    assert(prices == nullptr);
    for (Matches* some : matches) {
      if (some != nullptr) some->reset();
    }
    resetWindow();
    windowSize = unvisited = 0;
  }
};

class TypoWeight::Supplier final : public Query::ScorerSupplier {
  TypoWeight& weight;
  IndexReader::Segment& segment;
  int64_t docs;

  class Plan final : public Query::ScorerPlan {
    Supplier& supplier;

  protected:
    Query::Scorer* buildScorer(MemPool& pool) override {
      return supplier.weight.createScorer(pool, supplier.segment);
    }

  public:
    Plan(Supplier& supplier, const Query::PlanContext& context, const Query::ScorerShape& shape, int64_t cost)
        : Query::ScorerPlan(context, shape, cost), supplier(supplier) {}

    [[gnu::cold]] bool supportsReset() const noexcept override {
      return unscoredResetUse() && supplier.resets();
    }
  };

public:
  Supplier(TypoWeight& weight, IndexReader::Segment& segment, int64_t docs)
      : weight(weight), segment(segment), docs(docs) {}

  int64_t cost() override { return docs; }

  // The scorer can start over: a phrase cannot, and scores go forward only.
  bool resets() const { return !weight.needsScores() && !weight.readsPositions(); }

  Query::ScorerShape describeScorer(const Query::PlanContext&) const override {
    return {
      .matchState = Query::MatchState::NONEMPTY,
      .directKind = Query::DirectScorerKind::OTHER,
      .reportedTwoPhase = Query::ReportedTwoPhase::NO,
      .windowFillClause = Query::ClauseShape::DIRECT,
      .termDisjunctionClause = Query::ClauseShape::NONE,
      .termConjunctionClause = Query::ClauseShape::NONE,
      .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
      .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
      .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
      .competitiveFloorPays = weight.needsScores(),
    };
  }

  Query::ScorerPlan* resolve(MemPool& pool, const Query::PlanContext& context) override {
    return pool.make<Plan>(*this, context, describeScorer(context), cost());
  }

  BulkPlan planBulk(BulkUse use, const BulkScorerContext& context) override {
    if (context.requireExactRankingScores || context.requireConstantCount || context.requireFilterConsumption) {
      return {};
    }
    if (isMembershipWindowUse(use)) {
      return {.available = BulkAnswer::YES, .supportsMatchWindows = BulkAnswer::YES,
              .statelessReposition = resets() ? BulkAnswer::YES : BulkAnswer::NO};
    }
    return {.available = use == BulkUse::SCORED_WINDOWS && weight.needsScores() ? BulkAnswer::YES : BulkAnswer::NO};
  }

  BulkScorer* buildBulk(MemPool& pool, const BulkPlan& plan) override {
    Query::Scorer* scorer = weight.createScorer(pool, segment);
    if (scorer == nullptr) return nullptr;
    if (plan.supportsMatchWindows == BulkAnswer::YES) {
      return pool.make<WindowFillBulkScorer>(pool, scorer, segment.maxDoc(), 0.0f);
    }
    return pool.make<ScoreBlockBulkScorer>(pool, scorer, segment.maxDoc());
  }
};

Query::Scorer* TypoWeight::createScorerImpl(MemPool& pool, IndexReader::Segment& segment) {
  if (mostMatches(segment) == 0) return nullptr;
  Prices* prices = needsScores() ? pool.make<Prices>(pool, *this, segment) : nullptr;
  return pool.make<TypoScorer>(pool, *this, segment, prices);
}

Query::ScorerSupplier* TypoWeight::scorerSupplierImpl(MemPool& pool, IndexReader::Segment& segment,
                                                      Query::SupplierExecutionMode) {
  int64_t docs = mostMatches(segment);
  return docs == 0 ? nullptr : pool.make<Supplier>(*this, segment, docs);
}

} // namespace

TypoQuery::TypoQuery(const TypedWords& typed, float tie, int32_t minMatch)
    : Query(QueryKind::TYPO), typed(typed), tie(tie), minMatch(minMatch) {
  assert(!typed.places.empty());
  assert(typed.rules.splitShare > 0 && typed.rules.splitSample > 0);
  assert(std::ranges::all_of(typed.words, [&](const TypedWords::Word& word) {
    return 0 <= word.first && 1 <= word.places && (size_t)word.end() <= typed.places.size()
        && std::ranges::contains(typed.fields, word.group, &TypedWords::Field::group);
  }));
}

const Spellings& TypoQuery::spellings(Context& context) const {
  struct Chosen {
    const Spellings* spellings;
  };
  return *context.getOrCreateLogicalPlan<Chosen>(*this, [&] {
    return context.pool.make<Chosen>(&Spellings::choose(context, typed));
  }).spellings;
}

bool TypoQuery::equalsSameKind(const Query& other) const {
  const auto& rhs = static_cast<const TypoQuery&>(other);
  return typed == rhs.typed && std::bit_cast<uint32_t>(tie) == std::bit_cast<uint32_t>(rhs.tie)
      && requiredPlaces() == rhs.requiredPlaces();
}

uint64_t TypoQuery::hashImpl() const {
  uint64_t value = mixHash(Query::hashImpl(), std::bit_cast<uint32_t>(tie));
  value = mixHash(value, requiredPlaces());
  for (const auto& field : typed.fields) value = mixHash(value, field.name);
  for (const auto& word : typed.words) value = mixHash(value, word.form);
  return value;
}

void TypoQuery::validateLogicalImpl(PlanningContext&, float multiplier) const {
  // A word more, or a higher score of one, may never make a score lower.
  if (!(tie >= 0.0f && tie <= 1.0f)) {
    throw std::invalid_argument(std::format("the tie of typed words must be between 0 and 1 (got {})", tie));
  }
  for (const auto& field : typed.fields) {
    if (!(field.weight >= 0.0f)) {
      throw std::invalid_argument(std::format("weight of field '{}' must not be negative (got {})", field.name, field.weight));
    }
    checkedBoostProduct(multiplier, field.weight);
  }
}

// Weights and the tie only shape scores. The frequencies of the reader's terms
// decide which spellings there are.
FilterKeyScope TypoQuery::appendFilterKey(FilterKeyBuilder& out, const FilterKeyContext& ctx) const {
  out.appendKind(kind);
  out.appendInt32(requiredPlaces());
  out.appendSize(typed.places.size());
  for (const auto& place : typed.places) out.appendByte((uint8_t)place.next);
  out.appendSize(typed.fields.size());
  for (const auto& field : typed.fields) {
    out.appendString(field.name);
    out.appendInt32(field.group);
  }
  out.appendSize(typed.words.size());
  for (const auto& word : typed.words) {
    out.appendTerm(word.form);
    out.appendInt32(word.group);
    out.appendInt32(word.first);
    out.appendInt32(word.places);
    out.appendByte((uint8_t)word.kind);
    out.appendInt32(word.mark);
  }
  out.appendBool(typed.rules.lengths.has_value());
  if (typed.rules.lengths) {
    out.appendInt32(typed.rules.lengths->first);
    out.appendInt32(typed.rules.lengths->second);
  }
  out.appendInt64(typed.rules.common);
  out.appendInt64(typed.rules.splitCount);
  out.appendInt64(typed.rules.splitShare);
  out.appendInt64(typed.rules.splitSample);
  out.appendByte((uint8_t)typed.rules.loosest);
  out.appendBool(typed.rules.replaceMissing);
  // What is left of the request's allowance may decide as well.
  return ctx.limitedScans ? FilterKeyScope::REQUEST_STABLE : FilterKeyScope::CORE_STABLE;
}

void TypoQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags, float) const {
  for (const auto& field : typed.fields) {
    reads.field(planning, field.name, TERM_DICTIONARY | ((flags & NEED_SCORES) ? FIELD_NORMS : 0));
  }
}

Query::Weight* TypoQuery::createWeight(Context& context, int32_t flags, float multiplier) {
  return context.pool.make<TypoWeight>(context, *this, flags, multiplier);
}

void TypoQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  for (const auto& edge : spellings(context).edges) {
    for (const Spelling& s : edge.spellings) {
      for (size_t f = 0; f < typed.fields.size(); f++) {
        if (s.in(f) == Spelling::Presence::ABSENT) continue;
        float weight = checkedBoostProduct(boost, typed.fields[f].weight * s.discount);
        if (s.kind != Spelling::Kind::SPLIT) {
          visitor.term(typed.fields[f].name, s.term, weight);
          continue;
        }
        std::span<const std::string_view> slots[] = {{&s.term, 1}, {&s.second, 1}};
        static constexpr int32_t POSITIONS[] = {0, 1};
        visitor.phrase(typed.fields[f].name, slots, POSITIONS, 0, weight);
      }
    }
  }
}

} // namespace luxir
