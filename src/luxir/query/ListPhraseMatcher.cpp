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
                                         const std::vector<std::vector<int32_t>>& lists,
                                         int32_t lower, int32_t upper) {
  current = -1;
  heap.clear();
  for (size_t term : terms) {
    std::span<const int32_t> values = lists[term];
    auto find = [&](int64_t first, int32_t key) {
      return screaming::gallopLowerBound(first, (int64_t)values.size(), key,
                                       [&](int64_t i) { return values[(size_t)i]; });
    };
    auto start = lower == 0 ? 0 : find(0, lower);
    auto end = upper == PostingsReader::END ? (int64_t)values.size() : find(start, upper);
    if (start < end) heap.push_back({values.subspan((size_t)start, (size_t)(end - start)), values[(size_t)start]});
  }
  std::make_heap(heap.begin(), heap.end(), later);
  return !heap.empty();
}

void ListPhraseMatcher::SlotCursor::singleton(std::span<const int32_t> point) {
  current = -1;
  heap.clear();
  heap.push_back({point, point.front()});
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
                                     std::span<const int32_t> positions, int32_t slop, PhraseAnchors anchors)
    : lists(lists), positions(positions.begin(), positions.end()),
      slotTerms(slots.size()), exact(0), sloppy(slop), anchors(anchors) {
  assert(!slots.empty() && slots.size() == positions.size());
  assert(slop >= 0);
  if (anchors.hasStart()) this->positions.push_back(anchors.start);
  if (anchors.hasEnd()) this->positions.push_back(anchors.end);
  size_t count = this->positions.size();
  isSloppy = slop > 0 && count > 1;
  matchPositions.resize(count);
  ordinals.resize(count);
  slotGroup.resize(count, -1);
  std::iota(ordinals.begin(), ordinals.end(), 0);
  cursors.reserve(count);
  slotPosEnums.reserve(count);
  for (size_t slot = 0; slot < slots.size(); slot++) {
    assert(!slots[slot].empty());
    for (auto term : slots[slot]) slotTerms[slot].push_back(lists.addTerm(term));
    std::ranges::sort(slotTerms[slot]);
    slotPosEnums.push_back(&cursors.emplace_back(slots[slot].size()));
  }

  while (slotPosEnums.size() < count) slotPosEnums.push_back(&cursors.emplace_back(1));

  if (!isSloppy) {
    if (count == 1) this->positions[0] = 0;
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
    overlapGroup.resize(count, -1);
    if (PhraseQuery::computeOverlapClasses(slots, std::span(overlapGroup).first(slots.size()))) {
      overlaps.resize(slots.size());
      for (size_t slot = 0; slot < slots.size(); slot++) {
        int32_t group = overlapGroup[slot];
        if (group >= 0) overlaps[(size_t)group].push_back((int32_t)slot);
      }
    } else {
      overlapGroup.clear();
    }
  }
  actual.resize(count);
  rebased.resize(count);
  sloppy.init(actual, rebased);
}

bool ListPhraseMatcher::start(int32_t lower, int32_t upper) {
  for (size_t slot = 0; slot < slotTerms.size(); slot++) {
    if (!cursors[slot].start(slotTerms[slot], lists.lists, lower, upper)) return false;
  }
  boundaries[0] = lower;
  boundaries[1] = upper;
  size_t slot = slotTerms.size();
  if (anchors.hasStart()) cursors[slot++].singleton(std::span(boundaries).first(1));
  if (anchors.hasEnd()) cursors[slot].singleton(std::span(boundaries).last(1));
  return true;
}

bool ListPhraseMatcher::matches(int32_t lower, int32_t upper) {
  if (!start(lower, upper)) return false;
  return isSloppy ? sloppy.firstPositionMatch(*this) : exact.firstPositionMatch(*this);
}

void ListPhraseMatcher::forEachMatch(std::function_ref<void(std::span<const int32_t>, int32_t)> report,
                                     int32_t lower, int32_t upper) {
  if (!start(lower, upper)) return;
  auto words = std::span<int32_t>(matchPositions).first(slotTerms.size());
  if (isSloppy) {
    if (!sloppy.firstPositionMatch<true>(*this)) return;
    do {
      report(words, sloppy.positionMatchLength());
    } while (sloppy.nextMatch<true>(*this));
  } else {
    if (!exact.firstPositionMatch(*this)) return;
    do {
      for (size_t i = 0; i < words.size(); i++) words[i] = exact.matchPosition() + positions[i];
      report(words, 0);
    } while (exact.nextPositionMatch(*this));
  }
}

} // namespace luxir
