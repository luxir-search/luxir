// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <boost/container/static_vector.hpp>

#include "luxir/reader/TermInterval.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/StrRef.h"
#include "luxir/util/automaton/ByteDfa.h"

namespace luxir {

struct DfaBlockCover {
  static constexpr size_t MAX_PIECES = 64;
  static constexpr size_t KEY_BYTES = PackedTerm::MAX_LEN + 1;
  struct Key {
    char bytes[KEY_BYTES] = {};
    int size = -1;

    void assign(std::optional<std::string_view> key) {
      size = key ? (int)key->size() : -1;
      if (size > 0) std::memcpy(bytes, key->data(), (size_t)size);
    }
    std::optional<std::string_view> view() const {
      if (size < 0) return std::nullopt;
      return std::string_view(bytes, (size_t)size);
    }
  };
  struct Piece {
    Key lower, upper;
    int32_t first, last, end; // Unit ordinals. Last is before padding, end is exclusive.

    TermInterval interval() const { return {lower.view(), upper.view()}; }
  };

  bool whole = false; // Set by the caller when the pieces are not worth it.
  uint32_t floorCalls = 0;
  boost::container::static_vector<Piece, MAX_PIECES> pieces;
};

namespace detail {

template<class Floor, class GuardEnd>
class DfaBlockPlanner {
  using Dfa = automaton::ByteDfaView;
  Dfa dfa;
  int32_t lastUnit;
  uint32_t budget;
  Floor floor;
  GuardEnd guardEnd;
  DfaBlockCover& out;
  ReadRequestPoll poll;
  char key[DfaBlockCover::KEY_BYTES];
  std::vector<uint8_t> total;
  int32_t lastFloor = 0;

  std::string_view prefix(int size) const { return {key, (size_t)size}; }

  static std::optional<std::string_view> successor(std::string_view prefix, char* storage) {
    size_t size = prefix.size();
    while (size && (uint8_t)prefix[size - 1] == 0xff) --size;
    if (!size) return {};
    std::memcpy(storage, prefix.data(), size);
    storage[size - 1] = (char)((uint8_t)storage[size - 1] + 1);
    return std::string_view(storage, size);
  }

  int32_t route(std::string_view target) {
    poll();
    ++out.floorCalls;
    return floor(target);
  }

  static bool totalBytes(std::span<const Dfa::Range> ranges) {
    int next = 0;
    for (const auto& range : ranges) {
      if (range.min != next) return false;
      next = (int)range.max + 1;
    }
    return next == 256;
  }

  bool allContinuationsLive(Dfa::State state) {
    if (!total.empty()) return total[state];
    auto outgoing = dfa.transitions(state);
    if (!totalBytes(outgoing)) return false;
    if (outgoing.size() == 1 && outgoing.front().dest == state) return true;

    // Starting with the states with holes, mark their predecessors too.
    // Built only for a state whose outgoing bytes are already total.
    struct Edge { Dfa::State from; int next; };
    std::vector<int> head(dfa.size(), -1);
    std::vector<Edge> edges;
    std::vector<Dfa::State> dead;
    total.resize(dfa.size());
    for (Dfa::State from = 0; (size_t)from < dfa.size(); ++from) {
      poll();
      auto ranges = dfa.transitions(from);
      total[from] = totalBytes(ranges);
      if (!total[from]) dead.push_back(from);
      for (const auto& range : ranges) {
        edges.push_back({from, head[range.dest]});
        head[range.dest] = (int)edges.size() - 1;
      }
    }
    for (size_t i = 0; i < dead.size(); ++i) {
      poll();
      for (int e = head[dead[i]]; e != -1; e = edges[e].next) {
        auto from = edges[e].from;
        if (std::exchange(total[from], 0)) dead.push_back(from);
      }
    }
    return total[state];
  }

  // Makes room for more by closing the smallest gaps.
  void joinNearPieces() {
    constexpr size_t JOINS = DfaBlockCover::MAX_PIECES / 4;
    auto& pieces = out.pieces;
    boost::container::static_vector<int32_t, DfaBlockCover::MAX_PIECES> gaps;
    for (size_t i = 1; i < pieces.size(); ++i) gaps.push_back(pieces[i].first - pieces[i - 1].end);
    std::ranges::nth_element(gaps, gaps.begin() + (JOINS - 1));
    int32_t widest = gaps[JOINS - 1];
    auto ties = JOINS - (size_t)std::ranges::count_if(gaps, [&](int32_t gap) { return gap < widest; });
    size_t kept = 0;
    for (size_t i = 1; i < pieces.size(); ++i) {
      int32_t gap = pieces[i].first - pieces[kept].end;
      if (gap < widest || (gap == widest && ties)) {
        if (gap == widest) --ties;
        pieces[kept].upper = pieces[i].upper;
        pieces[kept].last = pieces[i].last;
        pieces[kept].end = pieces[i].end;
      } else if (++kept != i) {
        pieces[kept] = pieces[i];
      }
    }
    pieces.resize(kept + 1);
  }

  void mark(int32_t first, int32_t last, std::string_view lower, std::optional<std::string_view> upper) {
    lastFloor = first;
    int32_t end = guardEnd(last);
    if (!out.pieces.empty() && first <= out.pieces.back().end) {
      auto& piece = out.pieces.back();
      piece.last = std::max(piece.last, last);
      piece.end = std::max(piece.end, end);
      piece.upper.assign(upper);
    } else {
      if (out.pieces.size() == DfaBlockCover::MAX_PIECES) joinNearPieces();
      auto& piece = out.pieces.emplace_back();
      piece.lower.assign(lower);
      piece.upper.assign(upper);
      piece.first = first;
      piece.last = last;
      piece.end = end;
    }
  }

  void markRange(int depth, uint8_t a, uint8_t b, int32_t first, int32_t last) {
    char upper[DfaBlockCover::KEY_BYTES];
    key[depth] = (char)b;
    auto bound = successor(prefix(depth + 1), upper);
    key[depth] = (char)a;
    mark(first, last, prefix(depth + 1), bound);
  }

  void visitRange(int depth, uint8_t a, uint8_t b, Dfa::State state, int32_t first, int32_t last) {
    if (first == last || out.floorCalls == budget) {
      markRange(depth, a, b, first, last);
    } else if (a == b) {
      key[depth] = (char)a;
      visit(depth + 1, state, first, last);
    } else {
      uint8_t right = (uint8_t)(((int)a + b) / 2 + 1);
      key[depth] = (char)right;
      auto cut = route(prefix(depth + 1));
      visitRange(depth, a, (uint8_t)(right - 1), state, first, cut);
      visitRange(depth, right, b, state, cut, last);
    }
  }

  void visitChildren(int depth, Dfa::State state, int32_t last) {
    auto ranges = dfa.transitions(state);
    int previousByte = -2;
    int32_t previousEnd = lastFloor;
    for (const auto& range : ranges) {
      // The parent's last floor bounds every unfinished sibling. A previously
      // emitted lower floor can bound the remainder when no calls are left.
      if (budget - out.floorCalls < 2) {
        markRange(depth, range.min, ranges.back().max, lastFloor, last);
        return;
      }
      key[depth] = (char)range.min;
      auto first = previousByte + 1 == range.min ? previousEnd : route(prefix(depth + 1));
      int32_t end = last;
      if (range.max != 255) {
        key[depth] = (char)(range.max + 1);
        end = route(prefix(depth + 1));
      }
      visitRange(depth, range.min, range.max, range.dest, first, end);
      previousByte = range.max;
      previousEnd = end;
    }
  }

  void visit(int depth, Dfa::State state, int32_t first, int32_t last) {
    if (last - first < 2 || depth == (int)sizeof(key) || out.floorCalls == budget
        || allContinuationsLive(state)) {
      char upper[DfaBlockCover::KEY_BYTES];
      mark(first, last, prefix(depth), successor(prefix(depth), upper));
      return;
    }
    mark(first, first, prefix(depth), prefix(depth));
    visitChildren(depth, state, last);
  }

public:
  DfaBlockPlanner(Dfa dfa, int32_t units, uint32_t budget, Floor floor, GuardEnd guardEnd, DfaBlockCover& out)
      : dfa(dfa), lastUnit(units - 1), budget(budget), floor(floor), guardEnd(guardEnd), out(out) {}

  void run() {
    pollReadRequest();
    if (dfa.isMatch(dfa.start())) visit(0, dfa.start(), 0, lastUnit);
    else visitChildren(0, dfa.start(), lastUnit);
  }
};

} // namespace detail

template<class Floor, class GuardEnd>
void planDfaBlockCover(automaton::ByteDfaView dfa, int32_t units, uint32_t floorBudget,
                       Floor floor, GuardEnd guardEnd, DfaBlockCover& out) {
  detail::DfaBlockPlanner(dfa, units, floorBudget, floor, guardEnd, out).run();
}

} // namespace luxir
