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
