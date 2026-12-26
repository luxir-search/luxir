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
  std::span<const uint8_t> matchReadings;

  class Supplier;

  // If all places are required, a match has them all by one reading. The ones that
  // allow the most are enough: just one if words may be corrected.
  std::vector<uint8_t> widestReadings() const {
    std::vector<uint8_t> widest;
    auto within = [&](uint8_t some, uint8_t more) {
      return std::ranges::all_of(edges, [&](const Edge& edge) {
        return std::ranges::all_of(edge.alternatives, [&](const Alternative& a) {
          return (a.readings & some) == 0 || (a.readings & more) != 0;
        });
      });
    };
    for (Reading reading : READINGS) {
      uint8_t one = (uint8_t)(1 << (int)reading);
      std::erase_if(widest, [&](uint8_t other) { return within(other, one); });
      if (std::ranges::none_of(widest, [&](uint8_t other) { return within(one, other); })) widest.push_back(one);
    }
    return widest;
  }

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
    // Where places may be missing each has a reading of its own.
    bool all = (size_t)query.requiredPlaces() == query.getTyped().places.size();
    std::vector<uint8_t> matching = all ? widestReadings() : std::vector<uint8_t>{0xff};
    matchReadings = pool.copy_span(std::span(matching));
  }

  const TypoQuery& getQuery() const { return query; }
  std::span<const Edge> getEdges() const { return edges; }
  // What documents may match by, each a set of readings.
  std::span<const uint8_t> getMatchReadings() const { return matchReadings; }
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

// The documents that match by some readings, window by window, from cursors that
// read no frequencies. The places that fewest documents have lead: only where one
// of them is covered are the other places read, and only as far as there still is
// a document that may match.
//
// What an edge needs of its alternatives is their documents as window bits.
class Matches {
public:
  static constexpr int32_t WINDOW_SIZE = DocsEnumMeta::L1_DOCS;
  using Bits = std::array<uint64_t, WINDOW_SIZE / 64>;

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
    size_t begin;  // of its terms
    size_t end;
    Bits* bits;
    int64_t window = 0;   // the last one it was read for
    bool any = false;     // whether it may have a document there
    int32_t next = 0;     // no unread document is before it
  };

  struct Place {
    std::span<Edge*> edges;  // that cover it
    int64_t docs = 0;
  };

  MemPool& pool;
  IndexReader::Segment& segment;
  std::span<Term> terms;
  std::span<int32_t> next;    // by term: no unread document is before it
  std::span<Edge> edges;      // ordered as in the weight
  std::span<Place> places;    // the one that fewest documents have first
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

  void read(Edge& edge, size_t words, int32_t base, int32_t from, int32_t to) {
    std::fill_n(edge.bits->begin(), words, 0);
    edge.window = window;
    edge.any = false;
    edge.next = END;
    for (size_t t = edge.begin; t < edge.end; t++) {
      if (next[t] < to) {
        next[t] = read(terms[t], edge.bits->data(), base, from, to);
        edge.any = true;
      }
      edge.next = std::min(edge.next, next[t]);
    }
  }

  // Adds the documents that have a place, and returns the first one after them.
  int32_t cover(const Place& place, Bits& bits, size_t words, int32_t base, int32_t from, int32_t to) {
    int32_t after = END;
    for (Edge* edge : place.edges) {
      if (edge->window != window) read(*edge, words, base, from, to);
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

public:
  Matches(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, uint8_t readings)
      : pool(pool), segment(segment), paths(weight.getQuery()), found(pool.make<Bits>()), covered(pool.make<Bits>()) {
    size_t n = paths.places;
    places = pool.make_span<Place>(n);
    std::vector<Term> present;
    std::vector<int64_t> docs;
    edges = pool.make_span<Edge>(weight.getEdges().size());
    size_t kept = 0;
    bool joined = false;
    for (const TypoWeight::Edge& from : weight.getEdges()) {
      size_t begin = present.size();
      int64_t inEdge = 0;
      for (const auto& a : from.alternatives) {
        if ((a.readings & readings) == 0) continue;
        int64_t docFreq = a.docFreq(segment);
        if (docFreq == 0) continue;
        present.push_back({a.phrase == nullptr ? a.info->docsState((size_t)segment.ord) : nullptr, a.phrase});
        inEdge += docFreq;
      }
      if (begin == present.size()) continue;
      edges[kept++] = {.first = from.first, .places = from.places, .begin = begin, .end = present.size(),
                       .bits = pool.make<Bits>()};
      docs.push_back(inEdge);
      paths.reachBack(from.places);
      joined |= from.places > 1;
    }
    edges = edges.first(kept);
    terms = pool.copy_span(std::span(present));
    next = pool.make_span<int32_t>(terms.size());
    std::ranges::transform(terms, next.begin(), [this](const Term& term) { return firstUnread(term); });
    std::vector<Edge*> covering;
    for (size_t p = 0; p < n; p++) {
      covering.clear();
      places[p] = {};
      for (size_t e = 0; e < kept; e++) {
        if ((size_t)edges[e].first > p || (size_t)(edges[e].first + edges[e].places) <= p) continue;
        covering.push_back(&edges[e]);
        places[p].docs += docs[e];
      }
      places[p].edges = pool.copy_span(std::span(covering));
    }
    std::ranges::stable_sort(places, {}, &Place::docs);
    planes = (size_t)std::bit_width(paths.omissible() + 1);
    if (paths.required > 1 && (joined || !paths.all())) omitted = pool.make_span<Bits>(paths.rows * planes);
  }

  // Adds the matches of [from, to) to out, bit 0 being base, and returns the first
  // document from which on there may be more: to, or a later one. Windows ascend.
  int32_t fill(uint64_t* out, int32_t base, int32_t from, int32_t to) {
    assert(base <= from && from < to && to - base <= WINDOW_SIZE);
    window++;
    size_t words = (size_t)(to - base + 63) >> 6;
    size_t leads = paths.places - paths.required + 1;
    std::fill_n(found->begin(), words, 0);
    int32_t after = END;
    for (const Place& place : places.first(leads)) {
      after = std::min(after, cover(place, *found, words, base, from, to));
    }
    after = std::max(after, to);
    for (const Place& place : places.subspan(leads)) {
      if (!narrow(*found, words, base, from, to)) return after;
      std::fill_n(covered->begin(), words, 0);
      int32_t next = cover(place, *covered, words, base, from, to);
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
    for (size_t t = 0; t < terms.size(); t++) {
      next[t] = firstUnread(terms[t]);
      assert(terms[t].phrase == nullptr);
      if (terms[t].docs != nullptr) terms[t].docs->reset();
    }
  }
};

// The scores of documents, some at a time, from cursors of its own, as the scores
// of a window's documents are wanted only when all of them are known.
//
// The reading with the largest factor comes first. What only further ones allow is
// looked up for the documents alone that can still get a better score by it. To
// know that, an imagined document that has every spelling at its highest score
// goes the same way as the others. No operation on the way gives less for more,
// rounding included, so nothing gets a better score by a reading than it does.
//
// What an edge needs of its alternatives is the scores of given documents, and
// the highest one they can give.
class Prices {
public:
  static constexpr int32_t BATCH = 128;

private:
  using Floats = std::array<float, BATCH>;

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
  };

  // The terms of one edge in one field that the same readings allow.
  struct Row {
    int32_t field;
    uint8_t lanes;
    size_t begin;
    size_t end;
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
    float highest = NO_MATCH;  // by this one or a later one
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

  // Where words may be missing an edge has the best one of its readings.
  bool scoreByBestReading(const Edge& edge, size_t size) {
    bool any = false;
    std::fill_n(read.begin(), size, NO_MATCH);
    wanted = batch;
    for (size_t l = 0; l < lanes.size(); l++) {
      if (l > 0) wanted.narrow(read.data(), edge.highest[l]);
      if (wanted.count == 0) break;
      if (!scoreEdge(edge, l, &wanted, size)) continue;
      any = true;
      for (size_t i = 0; i < size; i++) read[i] = std::max(read[i], times(lanes[l].factor, part[i]));
    }
    std::copy_n(read.begin(), size, part.begin());
    return any;
  }

  static float times(float factor, float score) {
    return score > NO_MATCH ? roundedClauseScore(factor * score) : NO_MATCH;
  }

  // The best paths over all places, where scoreEdge gives the part of an edge.
  template <class ScoreEdge>
  void followPaths(float* scores, size_t size, ScoreEdge&& scoreEdge) {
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

  // The score of the document that has everything at its highest.
  void imagine() {
    for (Row& row : rows) {
      row.found = true;
      (*row.scores)[0] = NO_MATCH;
      for (size_t t = row.begin; t < row.end; t++) {
        const auto& a = *terms[t].alternative;
        float highest = roundedClauseScore(a.weight * a.bm25.highestScore());
        (*row.scores)[0] = std::max((*row.scores)[0], highest);
      }
    }
    for (size_t l = lanes.size(); l-- > 0;) {
      Lane& lane = lanes[l];
      if (paths.all()) {
        followPaths(&lane.highest, 1, [&](const Edge& edge) { return scoreEdge(edge, l, nullptr, 1); });
        lane.highest = times(lane.factor, lane.highest);
        if (l + 1 < lanes.size()) lane.highest = std::max(lane.highest, lanes[l + 1].highest);
        continue;
      }
      for (Edge& edge : edges) {
        edge.highest[l] = scoreEdge(edge, l, nullptr, 1) ? times(lane.factor, part[0]) : NO_MATCH;
        if (l + 1 < lanes.size()) edge.highest[l] = std::max(edge.highest[l], edge.highest[l + 1]);
      }
    }
  }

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
                             .scores = pool.make<Floats>()});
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
    reached = pool.make_span<Floats>(paths.rows * states.count);
    std::iota(batch.at.begin(), batch.at.end(), 0);
    imagine();
  }

  // Scores n documents, or says that one does not match. They ascend, and are
  // behind those of the calls before. A reading that cannot be the best one is not
  // looked at to the end, and has no more than it then seems to have.
  void score(const int32_t* docs, int32_t n, float* scores, Reading* readings = nullptr) {
    assert(0 < n && n <= BATCH);
    size_t size = (size_t)n;
    batch.count = n;
    std::copy_n(docs, size, batch.docs.begin());
    if (!paths.all()) {
      followPaths(scores, size, [&](const Edge& edge) { return scoreByBestReading(edge, size); });
      return;
    }
    std::fill_n(scores, size, NO_MATCH);
    wanted = batch;
    for (size_t l = 0; l < lanes.size(); l++) {
      if (l > 0) wanted.narrow(scores, lanes[l].highest);
      if (wanted.count == 0) break;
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

class TypoScorer final : public WindowScorer<TypoScorer, TypoQuery::Scorer> {
  friend class WindowScorer<TypoScorer, TypoQuery::Scorer>;

  // The first window of a new place is small: a caller that skips along with
  // other clauses wants little of what is there. The next ones grow.
  static constexpr int32_t FIRST_WINDOW = 256;

  std::span<Matches*> matches;
  Prices* prices;  // null if unscored
  bool byOneReading;
  int32_t windowSize = 0;
  int32_t unvisited = 0;  // the docs before it are visited or passed over
  int32_t scored = -1;
  float currentScore = 0.0f;
  Reading currentReading = Reading::TYPED;

  int32_t fill(uint64_t* out, int32_t base, int32_t from, int32_t to) {
    int32_t after = END;
    for (Matches* some : matches) after = std::min(after, some->fill(out, base, from, to));
    return after;
  }

  void fillWindow(int32_t target, int32_t end) {
    windowSize = target == nextWindowTarget ? std::clamp(windowSize * 4, FIRST_WINDOW, WINDOW_SIZE) : FIRST_WINDOW;
    windowStart = target;
    windowEnd = (int32_t)std::min<int64_t>(end, (int64_t)target + windowSize);
    std::fill_n(windowBits.begin(), (size_t)(windowEnd - windowStart + 63) >> 6, 0);
    nextWindowTarget = fill(windowBits.data(), windowStart, windowStart, windowEnd);
  }

  void scoreCurrent() {
    if (scored == docid) return;
    scored = docid;
    prices->score(&docid, 1, &currentScore, &currentReading);
  }

  // Accepted matches are gathered, then scored together.
  template <class Accept>
  int32_t fillBlock(int32_t* docs, float* scores, int32_t count, int32_t upTo, Accept&& accept) {
    upTo = std::min(upTo, maxDoc);
    int32_t from = std::max(unvisited, docid);
    int32_t filled = 0;
    while (filled < count && from < upTo) {
      if (from >= windowEnd) {
        from = std::max(from, nextWindowTarget);
        if (from >= upTo) break;
        fillWindow(from, upTo);
      }
      int32_t doc = findInWindow(from);
      if (doc >= upTo) {
        from = std::min(upTo, windowEnd);
        continue;
      }
      from = doc + 1;
      if (accept(doc)) docs[filled++] = doc;
    }
    unvisited = std::max(unvisited, from);
    if (filled > 0) docid = docs[filled - 1];
    for (int32_t i = 0; i < filled; i += Prices::BATCH) {
      int32_t n = std::min(filled - i, Prices::BATCH);
      if (prices != nullptr) prices->score(docs + i, n, scores + i);
      else std::fill_n(scores + i, n, 0.0f);
    }
    return filled;
  }

public:
  TypoScorer(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, Prices* prices)
      : WindowScorer(pool.make_span<uint64_t>((size_t)WINDOW_WORDS), segment.maxDoc()),
        matches(pool.make_span<Matches*>(weight.getMatchReadings().size())), prices(prices),
        byOneReading((size_t)weight.getQuery().requiredPlaces() == weight.getQuery().getTyped().places.size()) {
    std::ranges::transform(weight.getMatchReadings(), matches.begin(), [&](uint8_t readings) {
      return pool.make<Matches>(pool, weight, segment, readings);
    });
  }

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
      prices->score(docs + i, n, found);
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
      nextWindowTarget = fill(words.data(), start, from, limit);
    }
    answered = std::max(answered, limit);
    unvisited = std::max(unvisited, limit);
  }

  [[gnu::cold]] void reset() override {
    assert(prices == nullptr);
    for (Matches* some : matches) some->reset();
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
