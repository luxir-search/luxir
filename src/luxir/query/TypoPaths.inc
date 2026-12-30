// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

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
  bool needs() const { return std::ranges::any_of(typed, [](const auto& place) { return place.needed; }); }
};

// A term can pay for several places, and one edge can cover a run of
// places. Group either sort of overlap before counting distinct tokens.
// Connected components deliberately overestimate what one token can cover.
// A word that is missing between its neighbors has no token of its own.
class MatchLengths {
  struct Word {
    std::string_view bytes;
    size_t edge;
    bool prefix;
  };
  std::vector<Word> words;
  std::vector<std::pair<int32_t, int32_t>> ranges;
  std::vector<int32_t> groups;
  std::vector<int32_t> sizes;
  std::vector<int32_t> missing;  // places without a word, as the text can have their neighbors alone
  int32_t required = 0;
  bool joined = false;

  int32_t root(int32_t place) {
    while (groups[(size_t)place] >= 0) {
      int32_t parent = groups[(size_t)place];
      if (groups[(size_t)parent] >= 0) groups[(size_t)place] = groups[(size_t)parent];
      place = parent;
    }
    return place;
  }

  void connect(int32_t a, int32_t b) {
    a = root(a);
    b = root(b);
    if (a == b) return;
    if (groups[(size_t)a] > groups[(size_t)b]) std::swap(a, b);
    groups[(size_t)a] += groups[(size_t)b];
    groups[(size_t)b] = a;
  }

public:
  void enable(const Paths& paths) {
    required = (int32_t)(paths.required - paths.omissions);
    groups.resize(paths.places());
    sizes.reserve(paths.places());
  }

  bool enabled() const { return required > 1; }
  bool joins() const { return joined; }

  void add(const Spelling& spelling, const Spellings::Edge& edge, size_t field) {
    size_t e = ranges.size();
    if (spelling.kind == Spelling::Kind::NEIGHBORS) {
      if (missing.empty() || missing.back() != edge.first) missing.push_back(edge.first);
    } else if (spelling.kind == Spelling::Kind::COMPLETION && spelling.edits > 0) {
      for (auto term : static_cast<const TermInSetQuery&>(*spelling.prefixes[field]).getTerms()) {
        words.push_back({term, e, false});
      }
    } else {
      words.push_back({spelling.term, e, spelling.kind == Spelling::Kind::COMPLETION});
      if (!spelling.middle.empty()) words.push_back({spelling.middle, e, false});
      if (!spelling.second.empty()) words.push_back({spelling.second, e, spelling.begun});
    }
    joined |= edge.places > 1;
  }

  void end(const Spellings::Edge& edge) { ranges.emplace_back(edge.first, edge.end()); }

  void order() {
    std::ranges::sort(words, {}, [](const Word& word) { return std::pair(word.bytes, !word.prefix); });
  }

  uint8_t bound(size_t forced) {
    auto eligible = [&](size_t e) {
      return !joined || e == forced || ranges[e].second <= ranges[forced].first
          || ranges[e].first >= ranges[forced].second;
    };
    std::ranges::fill(groups, -1);
    for (size_t e = 0; e < ranges.size(); ++e) {
      if (!eligible(e)) continue;
      auto [first, end] = ranges[e];
      for (int32_t p = first + 1; p < end; ++p) connect(first, p);
    }
    for (int32_t place : missing) connect(place - 1, place);
    const Word* cover = nullptr;
    for (const auto& word : words) {
      if (!eligible(word.edge)) continue;
      if (cover && (cover->prefix ? word.bytes.starts_with(cover->bytes) : word.bytes == cover->bytes)) {
        connect(ranges[cover->edge].first, ranges[word.edge].first);
      } else {
        cover = &word;
      }
    }
    sizes.clear();
    for (int32_t size : groups) if (size < 0) sizes.push_back(-size);
    std::ranges::sort(sizes, std::greater<>());
    int32_t covered = 0, tokens = 0;
    for (int32_t size : sizes) {
      covered += size;
      ++tokens;
      if (covered >= required) break;
    }
    return tokens > 1 ? SmallFloat::intToByte4(tokens) : 0;
  }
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
// Some callers do it for each document, with a number of states that is known there.
template <class Cell, class Edge, class Ops>
LUXIR_INLINE inline std::span<Cell> followPaths(const Paths& paths, const PathStates& states, std::span<Cell> cells,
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
constexpr uint8_t allowedFrom(Reading from) { return (uint8_t)((ALL_READINGS << (int)from) & ALL_READINGS); }
