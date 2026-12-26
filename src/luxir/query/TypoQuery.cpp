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
#include "ParseContext.h"
#include "PhraseQuery.h"
#include "PostingsUnion.h"
#include "QueryVisitor.h"
#include "ReadDeclarer.h"
#include "TermQuery.h"
#include "WindowFillBulkScorer.h"
#include "luxir/search/OpRecord.h"
#include "luxir/util/ApiError.h"

namespace luxir {
namespace {

constexpr int32_t END = PostingsReader::END;
constexpr float NO_MATCH = -std::numeric_limits<float>::infinity();
constexpr float OMISSION_FACTORS[] = {1.0f, 0.1f, 0.01f};
static_assert(std::size(OMISSION_FACTORS) == TypoQuery::MAX_OMISSIONS + 1);

// Paths over the places. A path takes an edge over the next ones, or leaves a place
// out that is not needed, if it may leave out one more. What is known of the paths to
// a place is kept in a row, as far back as the longest edge reaches.
struct Paths {
  std::span<const TypedWords::Place> typed;
  size_t required;   // places
  size_t omissions;  // that a document may have nevertheless
  size_t rows = 2;

  explicit Paths(const TypoQuery& query)
      : typed(query.getTyped().places), required((size_t)query.requiredPlaces()), omissions((size_t)query.getOmissions()) {}

  size_t places() const { return typed.size(); }
  bool all() const { return required == places(); }
  size_t omissible() const { return places() - required + omissions; }
  bool mayMiss(size_t place) const { return !typed[place].needed; }
  void reachBack(int32_t edgePlaces) { rows = std::max(rows, (size_t)edgePlaces + 1); }
  bool joins() const { return rows > 2; }
  bool needs() const { return std::ranges::any_of(typed, &TypedWords::Place::needed); }
};

// The paths to a place by how many places they leave out or, if it is just asked
// whether that is few enough and there are fewer states then, by how many they cover.
struct PathStates {
  size_t required;
  bool byOmitted;
  size_t count;

  PathStates(size_t required, size_t omissible, bool exact)
      : required(required), byOmitted(exact || omissible <= required),
        count((byOmitted ? omissible : required) + 1) {}

  // Of all paths that documents may have.
  explicit PathStates(const Paths& paths)
      : PathStates(paths.places() - paths.omissible(), paths.omissible(), paths.omissions > 0) {}

  // The state after leaving a place out. There may be no such state.
  size_t omit(size_t state) const { return byOmitted ? state + 1 : state; }
  size_t take(size_t state, int32_t edgePlaces) const {
    return byOmitted ? state : std::min(state + (size_t)edgePlaces, required);
  }
  // From this one on, the states at the last place are enough.
  size_t enough() const { return byOmitted ? 0 : required; }
};

// Follows the paths place by place, and returns the states at the last one. A cell is
// what is known of a state, for many documents. The edges are ordered by their ends.
//   ops.begin(cell, any)  no path is there, or the one that has no places yet
//   ops.join(to, from)    the paths of both
//   ops.open(edge)        false if no document has it
//   ops.take(to, from)    also those that take the open edge
template <class Cell, class Edge, class Ops>
std::span<Cell> followPaths(const Paths& paths, const PathStates& states, std::span<Cell> cells,
                            std::span<const Edge> edges, Ops&& ops) {
  assert(cells.size() >= paths.rows * states.count);
  auto row = [&](size_t end) { return cells.subspan(end % paths.rows * states.count, states.count); };
  size_t at = 0;
  for (size_t end = 0; end <= paths.places(); end++) {
    std::span<Cell> to = row(end);
    for (size_t s = 0; s < states.count; s++) ops.begin(to[s], end == 0 && s == 0);
    if (end > 0 && paths.mayMiss(end - 1)) {
      for (size_t s = 0; states.omit(s) < states.count; s++) ops.join(to[states.omit(s)], row(end - 1)[s]);
    }
    for (; at < edges.size() && (size_t)(edges[at].first + edges[at].places) == end; at++) {
      const Edge& edge = edges[at];
      if (!ops.open(edge)) continue;
      std::span<Cell> from = row((size_t)edge.first);
      for (size_t s = 0; s < states.count; s++) ops.take(to[states.take(s, edge.places)], from[s]);
    }
  }
  return row(paths.places());
}

// Readings as a set.
constexpr uint8_t bitOf(Reading reading) { return (uint8_t)(1 << (int)reading); }
constexpr uint8_t ALL_READINGS = (uint8_t)((1 << std::size(READINGS)) - 1);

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

  bool tallies() const noexcept override { return needsScores(); }

  // What reads them has no reset.
  bool readsPositions() const {
    return std::ranges::any_of(edges, [](const Edge& edge) {
      return std::ranges::any_of(edge.alternatives, [](const Alternative& a) { return a.phrase != nullptr; });
    });
  }
  const CachedFieldInfo& getField(int32_t field) const { return *fields[(size_t)field]; }
  float getMultiplier() const { return multiplier; }

  // How many documents may match in a segment: those of the places that fewest
  // have, of which each match has at least one, or those of a needed one.
  int64_t mostMatches(IndexReader::Segment& segment) const {
    std::vector<int64_t> docs(query.getTyped().places.size());
    for (const Edge& edge : edges) {
      int64_t inEdge = 0;
      for (const Alternative& a : edge.alternatives) inEdge += a.docFreq(segment);
      for (int32_t p = edge.first; p < edge.end(); p++) docs[(size_t)p] += inEdge;
    }
    int64_t most = segment.maxDoc();
    Paths paths(query);
    for (size_t p = 0; p < docs.size(); p++) {
      if (!paths.mayMiss(p)) most = std::min(most, docs[p]);
    }
    std::ranges::sort(docs);
    return std::min(most, std::accumulate(docs.begin(), docs.begin() + (ptrdiff_t)paths.omissible() + 1, (int64_t)0));
  }

  Query::Scorer* createScorerImpl(MemPool& pool, IndexReader::Segment& segment) override;
  Query::ScorerSupplier* scorerSupplierImpl(MemPool& pool, IndexReader::Segment& segment,
                                            Query::SupplierExecutionMode mode) override;

  Query::CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
    return Query::countBound(segment, domain, mostMatches(segment));
  }
};

// What the documents of a window have of the places, from cursors that read no
// frequencies. The places that fewest documents have are read first, and the others
// only as far as there still is a document that may match.
class Matches {
public:
  static constexpr int32_t WINDOW_SIZE = DocsEnumMeta::L1_DOCS;
  using Bits = std::array<uint64_t, WINDOW_SIZE / 64>;

  // The places that documents may have by any of these readings, and how many of them
  // they may lack.
  struct Wanted {
    uint8_t readings = 0;
    size_t omissible = 0;

    bool operator==(const Wanted&) const = default;
    bool includes(const Wanted& other) const {
      return (other.readings & ~readings) == 0 && other.omissible <= omissible;
    }
  };

private:
  struct Term {
    const TermsEnum::PostingsState* state;
    Query::Weight* phrase;                  // null for a term, as state is for a split
    DocsOnlyEnum* docs = nullptr;           // made when a window gets to it, never for a single document
    PhraseQuery::Scorer* pairs = nullptr;  // the same for a split
  };

  // The terms of an edge that the same readings allow.
  struct Group {
    uint8_t readings;
    size_t begin;
    size_t end;
    int64_t docs;        // that they have, added up
    Bits* bits;
    int64_t window = 0;  // the last one it was read for
    bool any = false;    // whether it may have a document there
    int32_t next = 0;    // no unread document is before it
  };

  struct Edge {
    int32_t first;
    int32_t places;
    std::span<Group> groups;

    int32_t end() const { return first + places; }
  };

  struct Place {
    std::span<Edge*> edges;  // that cover it
    bool needed;
  };

  MemPool& pool;
  const TypoWeight& weight;
  IndexReader::Segment& segment;
  std::span<Term> terms;
  std::span<int32_t> next;  // by term: no unread document is before it
  std::span<Edge> edges;    // ordered as in the weight
  std::span<Place> typed;   // as in the query
  // By the readings that are wanted, made for the first window: the one that fewest
  // documents have first.
  std::array<std::span<Place>, ALL_READINGS + 1> places = {};
  Paths paths;
  PathStates states;
  std::span<Bits> cells;    // of the paths
  std::span<Bits> lacking;  // the documents that lack at most so many of the places read so far
  Bits* covered;
  Bits* part;
  // Of the window that was read last.
  int64_t window = 0;
  Wanted wanted;
  size_t words = 0;
  std::span<const Place> ordered;
  bool none = false;    // no document of it can match
  bool joined = false;  // some may have a join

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

  void read(Group& group, int32_t base, int32_t from, int32_t to) {
    group.window = window;
    group.any = false;
    if (group.next >= to) return;
    group.next = END;
    for (size_t t = group.begin; t < group.end; t++) {
      if (next[t] < to) {
        if (!group.any) std::fill_n(group.bits->begin(), words, 0);
        group.any = true;
        next[t] = read(terms[t], group.bits->data(), base, from, to);
      }
      group.next = std::min(group.next, next[t]);
    }
  }

  // Reads what an edge or a place has by the wanted readings, and returns the next
  // document that has it.
  int32_t read(Edge& edge, int32_t base, int32_t from, int32_t to) {
    int32_t after = END;
    for (Group& group : edge.groups) {
      if (!(group.readings & wanted.readings)) continue;
      if (group.window != window) {
        read(group, base, from, to);
        joined |= group.any && edge.places > 1;
      }
      after = std::min(after, group.next);
    }
    return after;
  }
  int32_t read(const Place& place, int32_t base, int32_t from, int32_t to) {
    int32_t after = END;
    for (Edge* edge : place.edges) after = std::min(after, read(*edge, base, from, to));
    return after;
  }

  // These get the number of words by value. The member has the type of what is written, and
  // would be read again for each word.
  static void add(Bits& to, const Bits& from, size_t words) {
    for (size_t w = 0; w < words; w++) to[w] |= from[w];
  }
  static void keep(Bits& to, const Bits& from, size_t words) {
    for (size_t w = 0; w < words; w++) to[w] &= from[w];
  }

  // Adds what was read of an edge by any of these readings, and says if there is any.
  bool add(const Edge& edge, uint8_t readings, Bits& to) const {
    bool any = false;
    for (const Group& group : edge.groups) {
      if (group.window != window || !group.any || !(group.readings & readings)) continue;
      add(to, *group.bits, words);
      any = true;
    }
    return any;
  }

  // The documents that have a place.
  void cover(const Place& place, uint8_t readings, Bits& to) const {
    std::fill_n(to.begin(), words, 0);
    for (const Edge* edge : place.edges) add(*edge, readings, to);
  }

  // Shrinks [from, to) to the documents found, false if there are none.
  bool narrow(const Bits& bits, int32_t base, int32_t& from, int32_t& to) const {
    size_t first = 0;
    while (first < words && bits[first] == 0) first++;
    if (first == words) return false;
    size_t last = words - 1;
    while (bits[last] == 0) last--;
    from = base + (int32_t)(first * 64) + std::countr_zero(bits[first]);
    to = base + (int32_t)(last * 64) + 64 - std::countl_zero(bits[last]);
    return true;
  }

  // The documents of each state that have a path by these readings.
  std::span<Bits> follow(const PathStates& states, uint8_t readings) {
    struct Ops {
      const Matches& m;
      uint8_t readings;

      void begin(Bits& cell, bool any) { std::fill_n(cell.begin(), m.words, any ? ~0ULL : 0); }
      void join(Bits& to, const Bits& from) { add(to, from, m.words); }
      bool open(const Edge& edge) {
        std::fill_n(m.part->begin(), m.words, 0);
        return m.add(edge, readings, *m.part);
      }
      void take(Bits& to, const Bits& from) {
        for (size_t w = 0, count = m.words; w < count; w++) to[w] |= from[w] & (*m.part)[w];
      }
    };
    return followPaths(paths, states, cells, std::span<const Edge>(edges), Ops{*this, readings});
  }

  std::span<const Place> placesBy(uint8_t readings) {
    std::span<Place>& ordered = places[readings];
    if (!ordered.empty()) return ordered;
    std::vector<int64_t> docs(typed.size());
    for (const Edge& edge : edges) {
      int64_t inEdge = 0;
      for (const Group& group : edge.groups) inEdge += group.readings & readings ? group.docs : 0;
      for (int32_t p = edge.first; p < edge.end(); p++) docs[(size_t)p] += inEdge;
    }
    std::vector<size_t> order(typed.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, {}, [&](size_t p) { return docs[p]; });
    ordered = pool.make_span<Place>(typed.size());
    std::ranges::transform(order, ordered.begin(), [&](size_t p) { return typed[p]; });
    return ordered;
  }

  // Each edge adds itself to its places: there can be a great many of both.
  void findPlaces() {
    std::vector<size_t> begin(paths.places() + 1);
    for (const Edge& edge : edges) {
      for (int32_t p = edge.first; p < edge.end(); p++) begin[(size_t)p + 1]++;
    }
    std::partial_sum(begin.begin(), begin.end(), begin.begin());
    auto covering = pool.make_span<Edge*>(begin.back());
    typed = pool.make_span<Place>(paths.places());
    for (size_t p = 0; p < typed.size(); p++) {
      typed[p] = {covering.subspan(begin[p], begin[p + 1] - begin[p]), !paths.mayMiss(p)};
    }
    for (Edge& edge : edges) {
      for (int32_t p = edge.first; p < edge.end(); p++) covering[begin[(size_t)p]++] = &edge;
    }
  }

public:
  Matches(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment)
      : pool(pool), weight(weight), segment(segment), paths(weight.getQuery()), states(paths),
        covered(pool.make<Bits>()), part(pool.make<Bits>()) {
    std::vector<Term> present;
    edges = pool.make_span<Edge>(weight.getEdges().size());
    size_t kept = 0;
    std::vector<const TypoWeight::Alternative*> alternatives;
    std::vector<Group> groups;
    for (const TypoWeight::Edge& from : weight.getEdges()) {
      alternatives.clear();
      groups.clear();
      for (const auto& a : from.alternatives) {
        if (a.docFreq(segment) > 0) alternatives.push_back(&a);
      }
      if (alternatives.empty()) continue;
      std::ranges::stable_sort(alternatives, {}, &TypoWeight::Alternative::readings);
      for (const auto* a : alternatives) {
        if (groups.empty() || groups.back().readings != a->readings) {
          groups.push_back({.readings = a->readings, .begin = present.size(), .end = 0, .docs = 0, .bits = pool.make<Bits>()});
        }
        present.push_back({a->phrase == nullptr ? a->info->docsState((size_t)segment.ord) : nullptr, a->phrase});
        groups.back().end = present.size();
        groups.back().docs += a->docFreq(segment);
      }
      edges[kept++] = {from.first, from.places, pool.copy_span(std::span(groups))};
      paths.reachBack(from.places);
    }
    edges = edges.first(kept);
    findPlaces();
    terms = pool.copy_span(std::span(present));
    next = pool.make_span<int32_t>(terms.size());
    std::ranges::transform(terms, next.begin(), [this](const Term& term) { return firstUnread(term); });
    if (paths.joins() || !states.byOmitted) cells = pool.make_span<Bits>(paths.rows * states.count);
    lacking = pool.make_span<Bits>(states.byOmitted ? states.count : 1);
  }

  // What a document may have at most.
  Wanted widest() const { return {ALL_READINGS, paths.omissible()}; }

  // Reads the documents of [from, to) that may be wanted, bit 0 being base, and returns
  // the first one from which on there may be more: to, or a later one. Windows ascend.
  int32_t read(Wanted what, int32_t base, int32_t from, int32_t to) {
    assert(base <= from && from < to && to - base <= WINDOW_SIZE);
    window++;
    wanted = what;
    words = (size_t)(to - base + 63) >> 6;
    ordered = placesBy(wanted.readings);
    none = joined = false;
    // Of so many places a match has one. Behind them, or a needed one, there are only
    // the documents that have some.
    size_t leads = wanted.omissible + 1;
    size_t most = states.byOmitted ? wanted.omissible : 0;
    if (!states.byOmitted) std::fill_n(lacking[0].begin(), words, 0);
    bool narrows = false;
    int32_t after = to;
    int32_t afterLeads = END;
    for (size_t p = 0; p < ordered.size(); p++) {
      if (narrows && !narrow(lacking[most], base, from, to)) {
        none = true;
        break;
      }
      const Place& place = ordered[p];
      bool needed = place.needed || wanted.omissible == 0;
      int32_t next = read(place, base, from, to);
      if (needed) after = std::max(after, next);
      if (p < leads) afterLeads = std::min(afterLeads, next);
      if (p + 1 == leads) after = std::max(after, afterLeads);
      if (!states.byOmitted) {
        if (p < leads) for (const Edge* edge : place.edges) add(*edge, wanted.readings, lacking[0]);
        narrows = p + 1 >= leads;
        continue;
      }
      if (p == 0) {
        cover(place, wanted.readings, lacking[0]);
        for (size_t k = 1; k <= most; k++) {
          if (needed) std::copy_n(lacking[0].begin(), words, lacking[k].begin());
          else std::fill_n(lacking[k].begin(), words, ~0ULL);
        }
      } else {
        cover(place, wanted.readings, *covered);
        for (size_t k = most; k > 0; k--) {
          keep(lacking[k], *covered, words);
          if (!needed) add(lacking[k], lacking[k - 1], words);
        }
        keep(lacking[0], *covered, words);
      }
      narrows |= needed || p + 1 >= leads;
    }
    return after;
  }

  // Adds the documents that have all places by one of these readings.
  void addComplete(uint8_t readings, Bits& to) {
    if (none) return;
    readings = weight.widestOf(readings);
    if (!joined && std::has_single_bit(readings) && readings == weight.widestOf(wanted.readings)) {
      return add(to, lacking[0], words);
    }
    for (; readings != 0; readings &= (uint8_t)(readings - 1)) {
      uint8_t reading = (uint8_t)(readings & -readings);
      if (joined) {
        add(to, follow(PathStates(paths.places(), 0, true), reading)[0], words);
        continue;
      }
      Bits all;
      all.fill(~0ULL);
      for (const Place& place : ordered) {
        cover(place, reading, *covered);
        keep(all, *covered, words);
      }
      add(to, all, words);
    }
  }

  // Adds the documents that have as many places as they need, each by any reading.
  void addEnough(Bits& to) {
    if (none) return;
    if (!joined && states.byOmitted) return add(to, lacking[wanted.omissible], words);
    std::span<const Bits> last = follow(states, wanted.readings);
    for (size_t s = states.enough(); s < states.count; s++) add(to, last[s], words);
  }

  // Adds the documents that are not complete, by how many places they lack.
  void addLacking(const Bits& complete, std::span<Bits, TypoQuery::MAX_OMISSIONS> to) {
    if (none) return;
    size_t most = wanted.omissible;
    std::span<const Bits> reached = lacking;
    if (joined) reached = follow(PathStates(paths.places() - most, most, true), wanted.readings);
    for (size_t w = 0, count = words; w < count; w++) {
      uint64_t left = ~complete[w];
      for (size_t k = 1; k <= most; k++) {
        to[k - 1][w] |= reached[k][w] & left;
        left &= ~reached[k][w];
      }
    }
  }

  void reset() {
    for (Edge& edge : edges) {
      for (Group& group : edge.groups) group.next = 0;
    }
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
  // The most that a document can have: with all places by each lane, then with some by
  // how many it lacks. If enough places are any so many, there is one limit for all.
  using Limits = std::array<float, std::size(READINGS) + TypoQuery::MAX_OMISSIONS>;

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
    int32_t count = 0;
    std::array<int32_t, BATCH> docs;
    std::array<int32_t, BATCH> at;

    void add(int32_t doc, int32_t index) {
      docs[(size_t)count] = doc;
      at[(size_t)count++] = index;
    }

    void set(const int32_t* from, int32_t n) {
      count = n;
      std::copy_n(from, n, docs.begin());
      std::iota(at.begin(), at.begin() + n, 0);
    }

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
  std::span<Floats> cells;  // of the paths
  std::span<Floats> parts;  // by edge, the best of all lanes, for documents that lack places
  // For the scores of one edge.
  Floats price;  // of one field
  Floats best;   // of the fields
  Floats sum;
  Floats part;
  Floats read;   // the best paths by one lane
  Wanted complete;  // documents that have all places, or may have
  Wanted lacking;   // those that lack some, or may
  Wanted wanted;    // of both, for one edge
  float tie;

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

  static float times(float factor, float score) {
    return score > NO_MATCH ? roundedClauseScore(factor * score) : NO_MATCH;
  }

  // Raises what an edge gives to documents that lack places by its part by a lane.
  void raisePart(size_t edge, size_t lane, size_t size) {
    Floats& to = parts[edge];
    for (size_t i = 0; i < size; i++) to[i] = std::max(to[i], times(lanes[lane].factor, part[i]));
  }

  // Without joins there is one path, which takes each place that a document has: no
  // part lowers a score.
  template <class OpenPart>
  void addPlaces(float* scores, size_t size, OpenPart&& openPart) {
    std::array<int32_t, BATCH> covered;
    std::fill_n(covered.begin(), size, 0);
    std::fill_n(scores, size, 0.0f);
    for (const Edge& edge : edges) {
      const Floats* open = openPart(edge);
      if (open == nullptr) continue;
      for (size_t i = 0; i < size; i++) {
        bool has = (*open)[i] > NO_MATCH;
        scores[i] += has ? (*open)[i] : 0.0f;
        covered[i] += has;
      }
    }
    for (size_t i = 0; i < size; i++) scores[i] = covered[i] < (int32_t)paths.required ? NO_MATCH : scores[i];
  }

  // The best paths of each state, where openPart gives the parts of an edge or null.
  template <class OpenPart>
  std::span<const Floats> follow(const PathStates& states, size_t size, OpenPart&& openPart) {
    struct Ops {
      size_t size;
      OpenPart& openPart;
      const Floats* part = nullptr;

      void begin(Floats& cell, bool any) { std::fill_n(cell.begin(), size, any ? 0.0f : NO_MATCH); }
      void join(Floats& to, const Floats& from) {
        for (size_t i = 0; i < size; i++) to[i] = std::max(to[i], from[i]);
      }
      bool open(const Edge& edge) { return (part = openPart(edge)) != nullptr; }
      void take(Floats& to, const Floats& from) {
        for (size_t i = 0; i < size; i++) to[i] = std::max(to[i], from[i] + (*part)[i]);
      }
    };
    return followPaths(paths, states, cells, std::span<const Edge>(edges), Ops{size, openPart});
  }

  // The best paths over all places.
  template <class OpenPart>
  void scoreComplete(float* scores, size_t size, OpenPart&& openPart) {
    if (!paths.joins()) return addPlaces(scores, size, openPart);
    std::copy_n(follow(PathStates(paths.places(), 0, true), size, openPart)[0].begin(), size, scores);
  }

  const Floats* bestPart(const Edge& edge) const { return &parts[(size_t)(&edge - edges.data())]; }

  // The best paths over enough places, of the best parts.
  void scoreEnough(float* scores, size_t size) {
    auto openPart = [this](const Edge& edge) { return bestPart(edge); };
    if (!paths.joins() && !paths.needs()) return addPlaces(scores, size, openPart);
    std::span<const Floats> last = follow(states, size, openPart);
    std::fill_n(scores, size, NO_MATCH);
    for (size_t s = states.enough(); s < states.count; s++) {
      for (size_t i = 0; i < size; i++) scores[i] = std::max(scores[i], last[s][i]);
    }
  }

  // The limits of documents that have what the rows say, by the wanted lanes.
  void limitRows(uint32_t wantedLanes, std::span<Floats> limits, size_t size) {
    for (size_t l = 0; l < limits.size(); l++) std::fill_n(limits[l].begin(), size, NO_MATCH);
    for (size_t l = 0; l < wholes(); l++) {
      if (!(wantedLanes >> l & 1)) continue;
      float* to = limits[l].data();
      scoreComplete(to, size, [&](const Edge& edge) { return scoreEdge(edge, l, nullptr, size) ? &part : nullptr; });
      for (size_t i = 0; i < size; i++) to[i] = times(lanes[l].factor, to[i]);
    }
    if (wantedLanes >> wholes() == 0) return;
    for (size_t e = 0; e < edges.size(); e++) {
      std::fill_n(parts[e].begin(), size, NO_MATCH);
      for (size_t l = 0; l < lanes.size(); l++) {
        if (scoreEdge(edges[e], l, nullptr, size)) raisePart(e, l, size);
      }
    }
    if (!paths.all()) return scoreEnough(limits[0].data(), size);
    std::span<const Floats> last = follow(states, size, [this](const Edge& edge) { return bestPart(edge); });
    for (size_t k = 1; k <= paths.omissions; k++) {
      for (size_t i = 0; i < size; i++) limits[wholes() + k - 1][i] = times(OMISSION_FACTORS[k], last[k][i]);
    }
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
    std::array<Floats, std::tuple_size_v<Limits>> limits;
    limitRows((1u << this->limits()) - 1, std::span(limits).first(this->limits()), 1);
    highest.fill(NO_MATCH);
    for (size_t l = 0; l < this->limits(); l++) highest[l] = limits[l][0];
    if (parts.empty()) return;
    for (Edge& edge : edges) {
      for (size_t l = lanes.size(); l-- > 0;) {
        edge.highest[l] = scoreEdge(edge, l, nullptr, 1) ? times(lanes[l].factor, part[0]) : NO_MATCH;
        if (l + 1 < lanes.size()) edge.highest[l] = std::max(edge.highest[l], edge.highest[l + 1]);
      }
    }
  }

  // The documents that an edge has to be looked up for by a lane: those with all
  // places that may still have more by it, and of the others those whose part may.
  const Wanted& wantedFor(size_t edge, size_t lane) {
    if (lacking.count == 0) return complete;
    wanted.count = 0;
    float most = edges[edge].highest[lane];
    for (int32_t c = 0, l = 0; c < complete.count || l < lacking.count;) {
      int32_t nextComplete = c < complete.count ? complete.at[(size_t)c] : BATCH;
      int32_t nextLacking = l < lacking.count ? lacking.at[(size_t)l] : BATCH;
      int32_t at = std::min(nextComplete, nextLacking);
      if (nextComplete == at) wanted.add(complete.docs[(size_t)c], at);
      else if (lane == 0 || parts[edge][(size_t)at] < most) wanted.add(lacking.docs[(size_t)l], at);
      c += nextComplete == at;
      l += nextLacking == at;
    }
    return wanted;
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

  // How many of the limits are lanes, for documents that have all places.
  size_t wholes() const { return paths.all() ? lanes.size() : 0; }

  // The lanes of whose rows something is wanted: any, if documents may lack places.
  uint32_t rowsOf(uint32_t wantedLanes) const {
    return wantedLanes >> wholes() != 0 ? (1u << lanes.size()) - 1 : wantedLanes;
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
        if (!(row.lanes & wantedLanes)) continue;
        termsByLanes[wantedLanes] += (int64_t)(row.end - row.begin);
        blocksByLanes[wantedLanes] += row.blocks;
        pairsByLanes[wantedLanes] += row.pairs;
      }
    }
    if (paths.joins() || paths.omissions > 0 || paths.needs()) cells = pool.make_span<Floats>(paths.rows * states.count);
    if (paths.omissible() > 0) parts = pool.make_span<Floats>(edges.size());
    imagine();
  }

  // How many limits there are.
  size_t limits() const { return wholes() + (paths.all() ? paths.omissions : 1); }
  // Of any document of the segment.
  const Limits& getHighest() const { return highest; }

  // The limits by which a document can have its floor or more, as bits: the lanes of
  // those that have all places, and behind them the numbers of places lacked.
  uint32_t lanesFrom(const Limits& limits, float floor) const {
    uint32_t from = 0;
    for (size_t l = 0; l < this->limits(); l++) from |= (uint32_t)(limits[l] > NO_MATCH && limits[l] >= floor) << l;
    return from;
  }

  // What such documents have.
  Matches::Wanted wantedBy(uint32_t wantedLanes) const {
    if (!paths.all()) return {ALL_READINGS, paths.omissible()};
    if (uint32_t most = wantedLanes >> wholes(); most != 0) return {ALL_READINGS, (size_t)std::bit_width(most)};
    Matches::Wanted wanted;
    for (; wantedLanes != 0; wantedLanes &= wantedLanes - 1) {
      wanted.readings |= bitOf(lanes[(size_t)std::countr_zero(wantedLanes)].reading);
    }
    return wanted;
  }
  // By which readings they may have all places.
  uint8_t readingsOf(uint32_t wantedLanes) const {
    return wantedBy(wantedLanes & ((1u << wholes()) - 1)).readings;
  }

  int64_t countTerms(uint32_t wantedLanes) const { return termsByLanes[rowsOf(wantedLanes)]; }
  // Of all of their lists that have no more than so many.
  int64_t countBlocks(uint32_t wantedLanes, int64_t mostBlocks) const {
    return std::min(blocksByLanes[rowsOf(wantedLanes)], termsByLanes[rowsOf(wantedLanes)] * mostBlocks);
  }
  // How many documents at most have a pair of words, whose text has to be read.
  int64_t countPairs(uint32_t wantedLanes) const { return pairsByLanes[rowsOf(wantedLanes)]; }

  // The most that a document of each window can have by the wanted lanes. Windows
  // ascend, those from close up among themselves.
  void look(const Windows& windows, Outline::Distance distance, uint32_t wantedLanes, int64_t mostBlocks,
            std::span<Floats> limits) {
    size_t size = windows.count();
    assert(size <= BATCH);
    for (Row& row : rows) {
      row.found = (row.lanes & rowsOf(wantedLanes)) != 0;
      if (!row.found) continue;
      std::fill_n(row.scores->begin(), size, NO_MATCH);
      for (size_t t = row.begin; t < row.end; t++) raise(terms[t], windows, distance, mostBlocks, row.scores->data());
    }
    limitRows(wantedLanes, limits, size);
  }

  // Scores n documents, none of which has more than limits, or says that one does
  // not match. They ascend, and are behind those of the calls before. A reading that
  // cannot be the best one, or not give the floor, is not looked at to the end, and
  // has no more than it then seems to have. omitted says how many places each document
  // lacks if that is known, which makes it cheaper, or else is told.
  void score(const int32_t* docs, int32_t n, float* scores, const Limits& limits, float floor = NO_MATCH,
             uint8_t* omitted = nullptr, bool known = false, Reading* readings = nullptr) {
    assert(0 < n && n <= BATCH);
    if (SkipStats::enabled) SkipStats::typoDocsScored += n;
    size_t size = (size_t)n;
    bool asks = paths.omissions > 0 && !known;
    complete.count = lacking.count = 0;
    if (paths.omissions == 0) {
      (paths.all() ? complete : lacking).set(docs, n);
    } else {
      for (int32_t i = 0; i < n; i++) {
        bool all = paths.all() && (!known || omitted[i] == 0);
        if (all) complete.add(docs[i], i);
        if (!all || asks) lacking.add(docs[i], i);
      }
    }
    if (lacking.count > 0) {
      for (Floats& part : parts) std::fill_n(part.begin(), size, NO_MATCH);
    }
    std::fill_n(scores, size, NO_MATCH);
    if (asks && omitted != nullptr) std::fill_n(omitted, size, 0);
    for (size_t l = 0; l < lanes.size(); l++) {
      if (complete.count > 0) {
        float most = *std::max_element(limits.begin() + (ptrdiff_t)l, limits.begin() + (ptrdiff_t)wholes());
        if (l > 0) complete.narrow(scores, most);
        if (most < floor && !asks) complete.count = 0;
      }
      if (complete.count == 0 && lacking.count == 0) break;
      if (SkipStats::enabled) SkipStats::typoDocsByReading[(int)lanes[l].reading] += complete.count;
      auto openPart = [&](const Edge& edge) -> const Floats* {
        size_t e = (size_t)(&edge - edges.data());
        const Wanted& docs = wantedFor(e, l);
        if (docs.count == 0 || !scoreEdge(edge, l, &docs, size)) return nullptr;
        if (lacking.count > 0) raisePart(e, l, size);
        return &part;
      };
      if (complete.count == 0) {
        for (const Edge& edge : edges) openPart(edge);
        continue;
      }
      scoreComplete(read.data(), size, openPart);
      for (size_t i = 0; i < size; i++) {
        float score = times(lanes[l].factor, read[i]);
        if (readings != nullptr && score > scores[i]) readings[i] = lanes[l].reading;
        scores[i] = std::max(scores[i], score);
      }
      if (asks) lacking.narrow(scores, std::numeric_limits<float>::lowest());
    }
    if (lacking.count == 0) return;
    if (!paths.all()) return scoreEnough(scores, size);
    std::span<const Floats> last = follow(states, size, [this](const Edge& edge) { return bestPart(edge); });
    for (int32_t i = 0; i < lacking.count; i++) {
      size_t at = (size_t)lacking.at[(size_t)i];
      size_t lacks = known ? omitted[at] : 1;
      while (asks && lacks < paths.omissions && last[lacks][at] == NO_MATCH) lacks++;
      scores[at] = times(OMISSION_FACTORS[lacks], last[lacks][at]);
      if (omitted != nullptr) omitted[at] = (uint8_t)lacks;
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
  int32_t passed = 0;   // the documents before this one cannot have floor
  std::array<Prices::Floats, std::tuple_size_v<Limits>> wide;    // their limits
  std::array<Prices::Floats, std::tuple_size_v<Limits>> narrow;  // and of the parts of one
  int64_t docsRead = 0;
  int64_t matchesRead = 0;

  std::span<Prices::Floats> byLimit(std::array<Prices::Floats, std::tuple_size_v<Limits>>& limits) const {
    return std::span(limits).first(prices.limits());
  }

  Limits limitsOf(const std::array<Prices::Floats, std::tuple_size_v<Limits>>& limits, size_t window) const {
    Limits out;
    out.fill(NO_MATCH);
    for (size_t l = 0; l < prices.limits(); l++) out[l] = limits[l][window];
    return out;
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
    prices.look(windows, Outline::FAR, lanes, mostBlocks, byLimit(wide));
    for (size_t w = 0; w < windows.count(); w++) {
      if (prices.lanesFrom(limitsOf(wide, w), floor) == 0) far.saved += expect(1 << WIDE);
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
  // on. It is empty if there is none, and longer if nothing was looked at. Who reads
  // documents before it nevertheless may ask again from any of them on: the floor rises.
  Window next(int32_t from, float floor) {
    from = std::max(from, passed);
    Window window = {.start = maxDoc, .end = maxDoc, .limits = prices.getHighest()};
    if (prices.lanesFrom(window.limits, floor) == 0) return window;
    for (int32_t end; from < maxDoc; passed = from = end) {
      if (from >= windows.end) look(from, floor);
      if (!looked) {
        window.start = from;
        break;
      }
      assert(from >= windows.base);
      size_t w = windows.of(from);
      end = (int32_t)std::min<int64_t>(windows.end, windows.base + ((int64_t)(w + 1) << WIDE));
      window.limits = limitsOf(wide, w);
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
    prices.look(parts, Outline::CLOSE, lanes, mostBlocks, byLimit(narrow));
    window.limits.fill(NO_MATCH);
    for (size_t p = 0; p < parts.count(); p++) {
      Limits limits = limitsOf(narrow, p);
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

  using Bits = Matches::Bits;

  // The matches of the window by what they have of the places.
  struct Found {
    Bits complete;
    std::array<Bits, TypoQuery::MAX_OMISSIONS> lacking;
  };

  MemPool& pool;
  const TypoWeight& weight;
  IndexReader::Segment& segment;
  const bool all;          // places are required, or as many as omissions allow
  const size_t omissions;
  Matches* matches = nullptr;  // made for the first window
  Prices* prices;      // null if unscored
  Outlook* outlook;    // the same
  Found* found = nullptr;       // null if all matches have all places, and none are counted
  MatchTally* tally = nullptr;
  DocSet* filter = nullptr;     // of the windows, for a caller that takes them whole
  DomainWindow domain;
  float floor = NO_MATCH;  // a document that has less is not wanted
  uint32_t lanes = 0;      // by which one of the segment can have it
  int32_t windowSize = 0;
  bool sorted = false;     // whether the window tells what its documents have
  bool without = false;    // those that lack a place
  Prices::Limits highest = {};  // that a document of the segment can have
  Prices::Limits limits = {};   // the same in the window
  int32_t unvisited = 0;  // the docs before it are visited or passed over
  int32_t scored = -1;
  float currentScore = 0.0f;
  uint8_t currentLacks = 0;
  Reading currentReading = Reading::TYPED;
  std::array<uint8_t, Prices::BATCH> omitted;

  Matches& open() { return matches != nullptr ? *matches : *(matches = pool.make<Matches>(pool, weight, segment)); }
  Bits& window() { return *(Bits*)windowBits.data(); }
  bool looks() const { return floor > 0.0f; }

  // What is wanted by these lanes, or without scores.
  Matches::Wanted wantedBy(uint32_t lanes) {
    if (prices == nullptr) return without ? Matches::Wanted{ALL_READINGS, 0} : open().widest();
    return lanes == 0 ? Matches::Wanted{} : prices->wantedBy(lanes);
  }

  // What the tally needs of every window.
  Matches::Wanted counted() {
    return tally != nullptr && tally->counts() ? open().widest() : Matches::Wanted{};
  }

  static Matches::Wanted both(const Matches::Wanted& a, const Matches::Wanted& b) {
    size_t omissible = std::max(a.omissible, b.omissible);
    return {omissible > 0 ? ALL_READINGS : (uint8_t)(a.readings | b.readings), omissible};
  }

  // Adds the matches of [from, to) to those of the window, in the order that they are
  // asked for: what is wanted for its score, and what else is read.
  int32_t gather(const Matches::Wanted& read, const Matches::Wanted& wanted, int32_t from, int32_t to) {
    int32_t after = open().read(read, windowStart, from, to);
    if (all) matches->addComplete(wanted.readings, window());
    else if (wanted.readings != 0) matches->addEnough(window());
    if (found == nullptr) return after;
    if (!all) {
      matches->addEnough(found->complete);
      return after;
    }
    matches->addComplete(read.readings, found->complete);
    if (omissions == 0) return after;
    if (read.omissible > 0) matches->addLacking(found->complete, found->lacking);
    for (size_t k = 0; k < wanted.omissible; k++) addWindow(found->lacking[k]);
    return after;
  }

  void addWindow(const Bits& bits) {
    for (size_t w = 0; w < words(); w++) windowBits[w] |= bits[w];
  }

  size_t words() const { return (size_t)(windowEnd - windowStart + 63) >> 6; }

  int64_t countIn(const Bits& bits) const {
    int64_t count = 0;
    for (size_t w = 0; w < words(); w++) count += std::popcount(bits[w]);
    return count;
  }

  template <class Fn>
  void forFound(Fn&& fn) {
    fn(window());
    if (found == nullptr) return;
    fn(found->complete);
    if (omissions == 0) return;
    for (Bits& bits : found->lacking) fn(bits);
  }

  void addToTally() {
    // Where a window ends follows from the floor, too: which matches are told apart must not.
    int64_t left = tally->enough - tally->matches;
    size_t most = omissions;
    for (size_t w = 0; most > 0 && w < words(); w++) {
      uint64_t complete = found->complete[w];
      for (size_t k = 0; k < most; k++) found->complete[w] |= found->lacking[k][w];
      uint64_t first = found->complete[w];
      int64_t matches = std::popcount(first);
      for (int64_t n = left; n < matches; n++) first &= ~std::bit_floor(first);
      tally->complete += std::popcount(complete & first);
      left -= std::min(left, matches);
    }
    int64_t card = countIn(found->complete);
    tally->matches += card;
    if (tally->domain != nullptr) tally->domain->addWindowWords(found->complete.data(), windowStart, windowEnd, (int32_t)card);
  }

  // Of a match in the window, how many places it lacks.
  uint8_t lacksIn(int32_t doc) const {
    size_t bit = (size_t)(doc - windowStart);
    for (size_t k = 0; k < omissions; k++) {
      if ((found->lacking[k][bit >> 6] >> (bit & 63) & 1) != 0) return (uint8_t)(k + 1);
    }
    return 0;
  }

  void clear(int32_t from, int32_t to) {
    for (int32_t at = from - windowStart; at < to - windowStart;) {
      int32_t n = std::min(64 - (at & 63), to - windowStart - at);
      windowBits[(size_t)at >> 6] &= ~(~0ULL >> (64 - n) << (at & 63));
      at += n;
    }
  }

  void fillWindow(int32_t target, int32_t end) {
    sorted = true;
    windowSize = target == nextWindowTarget ? std::clamp(windowSize * 4, FIRST_WINDOW, WINDOW_SIZE) : FIRST_WINDOW;
    windowStart = target;
    windowEnd = domain.end(filter, target, (int32_t)std::min<int64_t>(end, (int64_t)target + windowSize));
    Matches::Wanted counted = this->counted();
    bool counts = counted.readings != 0;
    Outlook::Window window{.start = target, .end = windowEnd, .limits = highest};
    uint32_t here = lanes;
    if (looks()) {
      window = outlook->next(target, floor);
      if (window.start > target && !counts) {
        // An empty window leads there.
        windowBits[0] = 0;
        windowEnd = target + 1;
        nextWindowTarget = window.start;
        if (SkipStats::enabled) SkipStats::typoDocsPassedOver += window.start - target;
        return;
      }
      here = window.start > target ? 0 : prices->lanesFrom(window.limits, floor);
      windowEnd = window.end = std::min(windowEnd, window.start > target ? window.start : window.end);
    }
    forFound([this](Bits& bits) { std::fill_n(bits.begin(), words(), 0); });
    int32_t docs = windowEnd - windowStart;
    bool looks = here != 0 && this->looks();
    // Documents with a split are found by reading their text, and what is found is
    // scored. Either can be worth a closer look.
    int64_t pairs = looks && !counts ? prices->countPairs(here) : 0;
    bool narrowed = pairs > 0 && outlook->narrowDown(window, (double)pairs * docs / maxDoc, outlook->expect(docs), floor);
    if (narrowed) here = prices->lanesFrom(window.limits, floor);
    Matches::Wanted wanted = wantedBy(here);
    Matches::Wanted read = both(wanted, counted);
    int32_t after = windowEnd;
    if (window.passed == 0) {
      after = gather(read, wanted, windowStart, windowEnd);
    } else {
      docs = 0;
      window.forRuns(true, [&](int32_t from, int32_t to) {
        int32_t more = gather(read, wanted, from, to);
        if (to == windowEnd) after = more;
        docs += to - from;
      });
    }
    // Further on there may be others that are wanted, if not here.
    nextWindowTarget = read.includes(both(wantedBy(lanes), counted)) ? after : windowEnd;
    if (filter != nullptr) forFound([this](Bits& bits) { domain.intersect(filter, bits, windowStart, windowEnd); });
    if (counts) addToTally();
    limits = window.limits;
    if (prices == nullptr || here == 0) return;
    int64_t many = countIn(this->window());
    outlook->addRead(docs, many);
    if (looks && many > 0 && !narrowed && outlook->narrowDown(window, (double)many, (double)many, floor)) {
      window.forRuns(false, [this](int32_t from, int32_t to) { clear(from, to); });
      limits = window.limits;
    }
  }

  void scoreCurrent() {
    if (scored == docid) return;
    scored = docid;
    // The window may be ahead of the document.
    bool known = sorted && docid >= windowStart;
    if (known) currentLacks = lacksIn(docid);
    prices->score(&docid, 1, &currentScore, known ? limits : highest, floor, &currentLacks, known, &currentReading);
  }

  // Matches are gathered, then scored together. The limits of a batch are those of
  // the windows that it is from. Returns how many there are, and moves from behind
  // what was visited. With whole windows there can be more than count of them.
  template <bool MAY_LACK>
  int32_t fillBlock(int32_t* docs, float* scores, int32_t count, int32_t& from, int32_t upTo, bool whole) {
    int32_t filled = 0;
    int32_t done = 0;
    Prices::Limits gathered = limits;
    auto score = [&] {
      if (prices != nullptr) prices->score(docs + done, filled - done, scores + done, gathered, floor, omitted.data(), true);
      else std::fill_n(scores + done, filled - done, 0.0f);
      done = filled;
      gathered = limits;
    };
    while ((filled < count || (whole && from < windowEnd)) && from < upTo) {
      if (from >= windowEnd) {
        from = domain.next(filter, std::max(from, nextWindowTarget));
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
      if constexpr (MAY_LACK) omitted[(size_t)(filled - done)] = lacksIn(doc);
      docs[filled++] = doc;
      if (filled - done == Prices::BATCH) score();
    }
    if (filled > done) score();
    unvisited = std::max(unvisited, from);
    if (filled > 0) docid = docs[filled - 1];
    return filled;
  }
  int32_t fillBlock(int32_t* docs, float* scores, int32_t count, int32_t& from, int32_t upTo, bool whole) {
    return omissions > 0 ? fillBlock<true>(docs, scores, count, from, upTo, whole) : fillBlock<false>(docs, scores, count, from, upTo, whole);
  }

public:
  TypoScorer(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, Prices* prices)
      : WindowScorer(pool.make_span<uint64_t>((size_t)WINDOW_WORDS), segment.maxDoc()),
        pool(pool), weight(weight), segment(segment), all(Paths(weight.getQuery()).all()),
        omissions((size_t)weight.getQuery().getOmissions()), prices(prices),
        outlook(prices != nullptr ? pool.make<Outlook>(*prices, segment.maxDoc()) : nullptr) {
    if (omissions > 0) found = pool.make<Found>();
    if (prices == nullptr) return;
    limits = highest = prices->getHighest();
    lanes = prices->lanesFrom(highest, floor);
  }

  void setMinCompetitiveScore(float score) override {
    if (prices == nullptr || score <= floor) return;
    floor = score;
    lanes = prices->lanesFrom(highest, floor);
  }

  void onlyComplete() override {
    assert(prices == nullptr && docid < 0);
    without = omissions > 0;
  }

  void setTally(MatchTally* to) {
    tally = to;
    if (found == nullptr) found = pool.make<Found>();
  }

  // The matches of whole windows from min on, about as many as count, and those that
  // the last one has beyond that. Returns how many, and moves min to where to go on.
  int32_t fillWindows(int32_t* docs, float* scores, int32_t count, int32_t& min, int32_t max, DocSet* filter) {
    this->filter = filter;
    min = std::max(min, unvisited);
    return fillBlock(docs, scores, count, min, max, true);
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
    if (!all || lacks() > 0) return {};
    return currentReading;
  }

  int32_t lacks() override {
    if (prices == nullptr) {
      assert(sorted && windowStart <= docid && docid < windowEnd);
      return lacksIn(docid);
    }
    scoreCurrent();
    return currentLacks;
  }

  int32_t fillScoreBlock(int32_t* docs, float* scores, int32_t count, int32_t upTo) override {
    int32_t from = std::max(unvisited, docid);
    return fillBlock(docs, scores, count, from, std::min(upTo, maxDoc), false);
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
      sorted = false;
      nextWindowTarget = open().read(wantedBy(lanes), start, from, limit);
      Bits& to = *(Bits*)words.data();
      if (all) matches->addComplete(matches->widest().readings, to);
      else matches->addEnough(to);
      if (omissions > 0) {
        for (Bits& bits : found->lacking) bits.fill(0);
        matches->addLacking(to, found->lacking);
        for (const Bits& bits : found->lacking) {
          for (size_t w = 0; w < words.size(); w++) words[w] |= bits[w];
        }
      }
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
    if (matches != nullptr) matches->reset();
    resetWindow();
    windowSize = unvisited = 0;
  }
};

// The matches that can be among the first hits, window by window, and what all windows
// hold if that is asked for. The scores to reach are known from the hits before, so the
// first windows have few of them.
class TypoBulkScorer final : public BulkScorer {
  static constexpr int32_t MOST = DocsEnumMeta::L1_DOCS;

  TypoScorer& scorer;
  int32_t maxDoc;
  int32_t wanted = Postings::DOCS_BLOCK_SIZE;
  std::span<int32_t> docs;
  std::span<float> scores;

public:
  TypoBulkScorer(MemPool& pool, TypoScorer& scorer, int32_t maxDoc)
      : scorer(scorer), maxDoc(maxDoc), docs(pool.make_span<int32_t>(2 * MOST)), scores(pool.make_span<float>(2 * MOST)) {}

  bool attachTally(MatchTally* to) override {
    scorer.setTally(to);
    return true;
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min, int32_t max, float minCompetitiveScore) override {
    max = std::min(max, maxDoc);
    out = {.min = min, .max = min, .size = 0, .docs = docs, .scores = scores};
    if (min >= max) return END;
    scorer.setMinCompetitiveScore(minCompetitiveScore);
    int32_t next = min;
    int32_t found = scorer.fillWindows(docs.data(), scores.data(), wanted, next, max, filter);
    wanted = std::min(wanted * 2, MOST);
    for (int32_t i = 0; i < found; i++) {
      if (scores[(size_t)i] < minCompetitiveScore) continue;
      docs[(size_t)out.size] = docs[(size_t)i];
      scores[(size_t)out.size++] = scores[(size_t)i];
    }
    out.max = std::min(next, max);
    return next >= max ? END : next;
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
    if (use != BulkUse::SCORED_WINDOWS || !weight.needsScores()) return {};
    return {.available = BulkAnswer::YES};
  }

  BulkScorer* buildBulk(MemPool& pool, const BulkPlan& plan) override {
    auto* scorer = (TypoScorer*)weight.createScorer(pool, segment);
    if (scorer == nullptr) return nullptr;
    if (plan.supportsMatchWindows == BulkAnswer::YES) {
      return pool.make<WindowFillBulkScorer>(pool, scorer, segment.maxDoc(), 0.0f);
    }
    return pool.make<TypoBulkScorer>(pool, *scorer, segment.maxDoc());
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

TypoQuery::TypoQuery(const TypedWords& typed, float tie, int32_t minMatch, int32_t omissions, SpellingChoice* choice)
    : Query(QueryKind::TYPO), typed(typed), tie(tie), minMatch(minMatch), omissions(omissions),
      needed((int32_t)std::ranges::count_if(typed.places, &TypedWords::Place::needed)), choice(choice) {
  assert(!typed.places.empty());
  assert(typed.rules.splitShare > 0 && typed.rules.splitSample > 0);
  assert(std::ranges::all_of(typed.words, [&](const TypedWords::Word& word) {
    return 0 <= word.first && 1 <= word.places && (size_t)word.end() <= typed.places.size()
        && std::ranges::contains(typed.fields, word.group, &TypedWords::Field::group);
  }));
}

TypoSteps::TypoSteps(ParseContext& context, const TypoQuery::Relax& relax, ListStep* list, int32_t step)
    : context(context), relax(relax), list(list), step(step), choice(list ? &list->spellings : nullptr) {}

Query* TypoSteps::build(ParseContext& context, const StepSlot& steps, std::string_view type, const TypoQuery::Relax& relax,
                        std::function_ref<Query*(TypoSteps& queries)> make) {
  if (relax.below < 0) throw RequestError(std::format("{}: relax.below must not be negative (got {})", type, relax.below));
  if (relax.missing < 0 || relax.missing > TypoQuery::MAX_OMISSIONS) {
    throw RequestError(std::format("{}: relax.missing must be between 0 and {} (got {})", type, TypoQuery::MAX_OMISSIONS,
                                   relax.missing));
  }
  if (relax.below == 0) {
    TypoSteps first(context, relax, nullptr, 0);
    return make(first);
  }
  return steps.build(context, type, "all words with any correction", [&](ListStep* list) -> StepSlot::Form {
    TypoSteps queries(context, relax, list, list ? list->step : 1);
    Query* query = make(queries);
    return {query, queries.goesOn ? relax.below : 0};
  });
}

Query* TypoSteps::add(const TypedWords& typed, float tie, int32_t minMatch, bool mayLack) {
  assert(!mayLack || minMatch == 0);
  SpellingChoice* chosen = nullptr;
  if (list) {
    if (!*choice) *choice = context.pool.make<SpellingChoice>(list->record->budget, *list->record);
    chosen = *choice;
    assert(!chosen->typed || chosen->isFor(typed));
    choice = &chosen->next;
  }
  auto form = [&](int32_t step, int32_t missing) {
    TypedWords ofStep = typed;
    if (step == 0) ofStep.rules.loosest = std::min(typed.rules.loosest, Reading::SPACING);
    return context.pool.make<TypoQuery>(ofStep, tie, minMatch, std::min(step, missing), chosen);
  };
  int32_t missing = mayLack ? relax.missing : 0;
  if (!list) {
    goesOn |= !form(0, missing)->equals(*form(1, missing));
    return form(step, 0);
  }
  auto* query = form(step, missing);
  // A step that cannot find more is left out, and so are those behind it.
  goesOn |= !query->equals(*form(step + 1, missing));
  if (query->getOmissions() > 0) {
    assert(!list->words);
    list->words = query;
  }
  return query;
}

const Spellings& TypoQuery::spellings(Context& context) const {
  struct Chosen {
    const Spellings* spellings;
  };
  return *context.getOrCreateLogicalPlan<Chosen>(*this, [&] {
    return context.pool.make<Chosen>(&Spellings::choose(context, typed, choice));
  }).spellings;
}

bool TypoQuery::equalsSameKind(const Query& other) const {
  const auto& rhs = static_cast<const TypoQuery&>(other);
  return typed == rhs.typed && std::bit_cast<uint32_t>(tie) == std::bit_cast<uint32_t>(rhs.tie)
      && requiredPlaces() == rhs.requiredPlaces() && getOmissions() == rhs.getOmissions();
}

uint64_t TypoQuery::hashImpl() const {
  uint64_t value = mixHash(Query::hashImpl(), std::bit_cast<uint32_t>(tie));
  value = mixHash(value, requiredPlaces());
  value = mixHash(value, getOmissions());
  for (const auto& field : typed.fields) value = mixHash(value, field.name);
  for (const auto& word : typed.words) value = mixHash(value, word.form);
  return value;
}

void TypoQuery::validateLogicalImpl(PlanningContext&, float multiplier) const {
  if (omissions > 0 && minMatch > 0) {
    throw std::invalid_argument("documents may lack words only of those that are all required");
  }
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
  out.appendInt32(getOmissions());
  out.appendSize(typed.places.size());
  for (const auto& place : typed.places) {
    out.appendByte((uint8_t)place.next);
    out.appendBool(place.needed);
  }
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
