// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadServiceQueue.h"

#include <cassert>
#include <iterator>
#include <optional>

namespace luxir {

ReadQueueLink* ReadServiceQueue::findLane(Lanes& lanes, const ReadContext* context, ReadQueueLink** before) noexcept {
  ReadQueueLink* ahead = nullptr;
  for (ReadQueueLink* first = lanes.head; first; ahead = first, first = first->nextLane) {
    if (first->laneContext != context) continue;
    if (before) *before = ahead;
    return first;
  }
  return nullptr;
}

void ReadServiceQueue::appendLane(Lanes& lanes, ReadQueueLink* first) noexcept {
  first->nextLane = nullptr;
  if (lanes.tail) lanes.tail->nextLane = first;
  else lanes.head = first;
  lanes.tail = first;
}

ReadQueueLink* ReadServiceQueue::takeFirst(Lanes& lanes, ReadQueueLink* before, ReadQueueLink* first,
                                           bool rotate) noexcept {
  ReadQueueLink* follower = first->next;
  ReadQueueLink* after = first->nextLane;
  if (follower) {
    follower->laneTail = first->laneTail;
    if (rotate && after) {
      if (before) before->nextLane = after;
      else lanes.head = after;
      appendLane(lanes, follower);
    } else {
      follower->nextLane = after;
      if (before) before->nextLane = follower;
      else lanes.head = follower;
      if (lanes.tail == first) lanes.tail = follower;
    }
  } else {
    if (before) before->nextLane = after;
    else lanes.head = after;
    if (lanes.tail == first) lanes.tail = before;
  }
  first->next = first->nextLane = first->laneTail = nullptr;
  first->queued = false;
  --count;
  return first;
}

void ReadServiceQueue::push(ReadQueueLink* entry) noexcept {
  assert(!entry->queued);
  Lanes& into = lanes(entry->cls);
  entry->next = entry->nextLane = nullptr;
  entry->queued = true;
  ++count;
  // Entries come in runs from one reader, so its lane is most often the last one.
  ReadQueueLink* first = into.tail && into.tail->laneContext == entry->laneContext ? into.tail
                                                                          : findLane(into, entry->laneContext, nullptr);
  if (first) {
    first->laneTail->next = entry;
    first->laneTail = entry;
    entry->laneTail = nullptr;
  } else {
    entry->laneTail = entry;
    appendLane(into, entry);
  }
}

void ReadServiceQueue::pushFront(ReadQueueLink* entry) noexcept {
  assert(!entry->queued);
  Lanes& into = lanes(entry->cls);
  entry->queued = true;
  ++count;
  ReadQueueLink* before = nullptr;
  if (ReadQueueLink* first = findLane(into, entry->laneContext, &before)) {
    if (before) before->nextLane = first->nextLane;
    else into.head = first->nextLane;
    if (into.tail == first) into.tail = before;
    entry->next = first;
    entry->laneTail = first->laneTail;
    first->nextLane = first->laneTail = nullptr;
  } else {
    entry->next = nullptr;
    entry->laneTail = entry;
  }
  entry->nextLane = into.head;
  into.head = entry;
  if (!into.tail) into.tail = entry;
}

ReadQueueLink* ReadServiceQueue::pop(bool requiredOnly) noexcept {
  Lanes& metadata = lanes(ReadClass::METADATA);
  Lanes& data = lanes(ReadClass::DATA);
  Lanes& advice = lanes(ReadClass::ADVICE);
  Lanes* required = metadata.head ? &metadata : data.head ? &data : nullptr;
  if (requiredOnly) return required ? takeFirst(*required, nullptr, required->head, true) : nullptr;
  Lanes* from = required;
  if (!advice.head) {
    requiredTurns = 0;
    if (!required) return nullptr;
  } else if (!required || ++requiredTurns >= kAdviceTurn) {
    requiredTurns = 0;
    from = &advice;
  }
  return takeFirst(*from, nullptr, from->head, true);
}

ReadQueueLink* ReadServiceQueue::popExpired(bool adviceOnly) noexcept {
  std::optional<ReadContext::Clock::time_point> now;
  for (size_t c = adviceOnly ? (size_t)ReadClass::ADVICE : 0; c < std::size(classes); ++c) {
    ReadQueueLink* before = nullptr;
    for (ReadQueueLink* first = classes[c].head; first; before = first, first = first->nextLane) {
      const ReadContext* context = first->laneContext;
      if (!context) continue;
      bool expired = context->stop.stop_requested();
      if (!expired && context->deadline != ReadContext::Clock::time_point::max()) {
        if (!now) now = ReadContext::Clock::now();
        expired = *now >= context->deadline;
      }
      if (expired) return takeFirst(classes[c], before, first, false);
    }
  }
  return nullptr;
}

void ReadServiceQueue::remove(ReadQueueLink* entry) noexcept {
  assert(entry->queued);
  Lanes& from = lanes(entry->cls);
  ReadQueueLink* before = nullptr;
  ReadQueueLink* first = findLane(from, entry->laneContext, &before);
  assert(first);
  if (first == entry) {
    takeFirst(from, before, first, false);
    return;
  }
  ReadQueueLink* at = first;
  while (at->next != entry) at = at->next;
  at->next = entry->next;
  if (first->laneTail == entry) first->laneTail = at;
  entry->next = nullptr;
  entry->queued = false;
  --count;
}

void ReadServiceQueue::reclass(ReadQueueLink* entry, ReadClass cls, const ReadContext* context) noexcept {
  if (entry->cls == cls && entry->laneContext == context) return;
  bool queued = entry->queued;
  if (queued) remove(entry);
  entry->cls = cls;
  entry->laneContext = context;
  if (queued) push(entry);
}

} // namespace luxir
