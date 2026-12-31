// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <functional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "luxir/query/PhraseQuery.h"

namespace luxir {

// All phrases on a field share one set of lists. Register the matchers before
// filling a document's lists. Term bytes are borrowed for the lifetime of this
// table. Positions are nonnegative, strictly increasing, and below END.
class PhrasePositionLists {
  friend class ListPhraseMatcher;

  std::unordered_map<std::string_view, size_t> ordinals;
  std::vector<std::vector<int32_t>> lists;

  size_t addTerm(std::string_view term);

public:
  std::vector<int32_t>* find(std::string_view term);
  void clear();
};

// Document-local access to the same position walks used by PhraseScorer.
class ListPhraseMatcher {
  friend class PhraseQuery::ExactMatcher;
  friend class PhraseQuery::SloppyMatcher;

  struct ListPositionCursor {
    std::span<const int32_t> values;
    int32_t current;
    size_t next = 1;

    int32_t advancePosition(int32_t target);
  };

  class SlotCursor {
    // The smallest unconsumed position across the slot's lists is at the root.
    std::vector<ListPositionCursor> heap;
    int32_t current = -1;

    static bool later(const ListPositionCursor& a, const ListPositionCursor& b) {
      return a.current > b.current;
    }

  public:
    explicit SlotCursor(size_t termCount) { heap.reserve(termCount); }
    bool start(std::span<const size_t> terms, const std::vector<std::vector<int32_t>>& lists,
               int32_t lower, int32_t upper);
    void singleton(std::span<const int32_t> point);
    int32_t nextPosition();
    int32_t advancePosition(int32_t target);
  };

  struct Group { std::vector<int32_t> slots; };

  const PhrasePositionLists& lists;
  std::vector<int32_t> positions;
  std::vector<int32_t> ordinals;  // Matcher order is query order.
  std::vector<std::vector<size_t>> slotTerms;  // Shared list ordinals per slot.
  std::vector<SlotCursor> cursors;
  std::vector<SlotCursor*> slotPosEnums;
  std::vector<int32_t> slotGroup;
  std::vector<Group> groups;
  std::vector<int32_t> overlapGroup;
  std::vector<std::vector<int32_t>> overlaps;
  PhraseQuery::ExactMatcher exact;
  PhraseQuery::SloppyMatcher sloppy;
  bool isSloppy;
  std::vector<int32_t> actual;
  std::vector<int64_t> rebased;
  PhraseAnchors anchors;
  int32_t boundaries[2];
  std::vector<int32_t> matchPositions;  // Saved before the walk advances beyond a match.

  int32_t repeatSlotFirst(int32_t slot) { return repeatSlotNext(slot); }
  int32_t repeatSlotNext(int32_t slot) { return cursors[(size_t)slot].nextPosition(); }
  bool start(int32_t lower, int32_t upper);

public:
  ListPhraseMatcher(PhrasePositionLists& lists,
                    std::span<const std::span<const std::string_view>> slots,
                    std::span<const int32_t> positions, int32_t slop, PhraseAnchors anchors = {});
  ListPhraseMatcher(const ListPhraseMatcher&) = delete;
  ListPhraseMatcher& operator=(const ListPhraseMatcher&) = delete;

  bool matches(int32_t lower = 0, int32_t upper = PostingsReader::END);

  // The list must come from this matcher's shared position lists.
  bool takesTerm(size_t slot, const std::vector<int32_t>* list) const {
    return std::ranges::binary_search(slotTerms[slot], (size_t)(list - lists.lists.data()));
  }

  // Each callback receives positions in query order, valid during the call,
  // and the match length. Each slot advances monotonically within this call.
  // Exact matches have length zero.
  void forEachMatch(std::function_ref<void(std::span<const int32_t>, int32_t)> report,
                    int32_t lower = 0, int32_t upper = PostingsReader::END);
};

} // namespace luxir
