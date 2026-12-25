// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/ListPhraseMatcher.h"

#include <numeric>

namespace luxir {

size_t PhrasePositionLists::addTerm(std::string_view term) {
  auto [it, inserted] = ordinals.try_emplace(term, lists.size());
  if (inserted) lists.emplace_back();
  return it->second;
}

std::vector<int32_t>* PhrasePositionLists::find(std::string_view term) {
  auto it = ordinals.find(term);
  return it == ordinals.end() ? nullptr : &lists[it->second];
}

void PhrasePositionLists::clear() {
  for (auto& list : lists) list.clear();
}

int32_t ListPhraseMatcher::ListPositionCursor::advancePosition(int32_t target) {
  if (current >= target) return current;
  if (next < values.size() && values[next] < target) {
    next = (size_t)screaming::gallopLowerBound((int64_t)next, (int64_t)values.size(), target,
                                              [&](int64_t i) { return values[(size_t)i]; });
  }
  return current = next < values.size() ? values[next++] : PostingsReader::END;
}

bool ListPhraseMatcher::SlotCursor::start(std::span<const size_t> terms,
                                         const std::vector<std::vector<int32_t>>& lists) {
  current = -1;
  heap.clear();
  for (size_t term : terms) {
    const auto& values = lists[term];
    if (!values.empty()) heap.push_back({values, values.front()});
  }
  std::make_heap(heap.begin(), heap.end(), later);
  return !heap.empty();
}

int32_t ListPhraseMatcher::SlotCursor::nextPosition() {
  return current == PostingsReader::END ? current : advancePosition(current + 1);
}

int32_t ListPhraseMatcher::SlotCursor::advancePosition(int32_t target) {
  if (current >= target) return current;
  if (heap.size() == 1) return current = heap.front().advancePosition(target);
  while (!heap.empty() && heap.front().current < target) {
    std::pop_heap(heap.begin(), heap.end(), later);
    if (heap.back().advancePosition(target) == PostingsReader::END) {
      heap.pop_back();
    } else {
      std::push_heap(heap.begin(), heap.end(), later);
    }
  }
  return current = heap.empty() ? PostingsReader::END : heap.front().current;
}

ListPhraseMatcher::ListPhraseMatcher(PhrasePositionLists& lists,
                                     std::span<const std::span<const std::string_view>> slots,
                                     std::span<const int32_t> positions, int32_t slop)
    : lists(lists), positions(positions.begin(), positions.end()), ordinals(slots.size()),
      slotTerms(slots.size()), slotGroup(slots.size(), -1), exact(0), sloppy(slop),
      isSloppy(slop > 0 && slots.size() > 1), matchPositions(slots.size()) {
  assert(!slots.empty() && slots.size() == positions.size());
  assert(slop >= 0);
  std::iota(ordinals.begin(), ordinals.end(), 0);
  cursors.reserve(slots.size());
  slotPosEnums.reserve(slots.size());
  for (size_t slot = 0; slot < slots.size(); slot++) {
    assert(!slots[slot].empty());
    for (auto term : slots[slot]) slotTerms[slot].push_back(lists.addTerm(term));
    std::ranges::sort(slotTerms[slot]);
    slotPosEnums.push_back(&cursors.emplace_back(slots[slot].size()));
  }

  if (!isSloppy) {
    if (slots.size() == 1) this->positions[0] = 0;
    exact.init(*this);
    return;
  }

  // Identical singleton slots use the repeat groups' ordered initialization.
  // Each repeat cursor reads its own copy of the same position stream.
  std::unordered_map<size_t, Group> byTerm;
  for (size_t slot = 0; slot < slots.size(); slot++) {
    if (slotTerms[slot].size() == 1) byTerm[slotTerms[slot][0]].slots.push_back((int32_t)slot);
  }
  for (auto& entry : byTerm) {
    auto& group = entry.second;
    if (group.slots.size() < 2) continue;
    std::ranges::stable_sort(group.slots, {}, [&](int32_t slot) { return positions[(size_t)slot]; });
    for (int32_t slot : group.slots) slotGroup[(size_t)slot] = (int32_t)groups.size();
    groups.push_back(std::move(group));
  }

  if (std::ranges::any_of(slots, [](auto slot) { return slot.size() > 1; })) {
    overlapGroup.resize(slots.size());
    if (PhraseQuery::computeOverlapClasses(slots, overlapGroup)) {
      overlaps.resize(slots.size());
      for (size_t slot = 0; slot < slots.size(); slot++) {
        int32_t group = overlapGroup[slot];
        if (group >= 0) overlaps[(size_t)group].push_back((int32_t)slot);
      }
    } else {
      overlapGroup.clear();
    }
  }
  actual.resize(slots.size());
  rebased.resize(slots.size());
  sloppy.init(actual, rebased);
}

bool ListPhraseMatcher::start() {
  for (size_t slot = 0; slot < cursors.size(); slot++) {
    if (!cursors[slot].start(slotTerms[slot], lists.lists)) return false;
  }
  return true;
}

bool ListPhraseMatcher::matches() {
  if (!start()) return false;
  return isSloppy ? sloppy.firstPositionMatch(*this) : exact.firstPositionMatch(*this);
}

void ListPhraseMatcher::forEachMatch(std::function_ref<void(std::span<const int32_t>, int32_t)> report) {
  if (!start()) return;
  if (isSloppy) {
    if (!sloppy.firstPositionMatch<true>(*this)) return;
    do {
      report(matchPositions, sloppy.positionMatchLength());
    } while (sloppy.nextMatch<true>(*this));
  } else {
    if (!exact.firstPositionMatch(*this)) return;
    do {
      for (size_t i = 0; i < positions.size(); i++) matchPositions[i] = exact.matchPosition() + positions[i];
      report(matchPositions, 0);
    } while (exact.nextPositionMatch(*this));
  }
}

} // namespace luxir
