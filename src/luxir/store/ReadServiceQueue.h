// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include "ReadSource.h"

namespace luxir {

// Which queued source reads go first (see ReadOp): metadata a reader waits on, then data a reader waits
// on, then advice.
enum class ReadClass : uint8_t { METADATA, DATA, ADVICE };

constexpr ReadClass readClass(bool advisory, bool metadata) noexcept {
  return advisory ? ReadClass::ADVICE : metadata ? ReadClass::METADATA : ReadClass::DATA;
}
inline ReadClass readClass(const ReadOp& op) noexcept { return readClass(op.advisory, op.metadata); }

// The links of one queued read. The queue owns them while `queued`; its owner's lock covers them.
struct ReadQueueLink {
  ReadQueueLink* next = nullptr;         // The next entry of its lane.
  ReadQueueLink* nextLane = nullptr;     // First entry of a lane: the first entry of the next lane.
  ReadQueueLink* laneTail = nullptr;     // First entry of a lane: its last entry.
  const ReadContext* laneContext = nullptr;  // Names its lane, with cls. Queued entries keep it alive.
  ReadClass cls = ReadClass::DATA;
  bool queued = false;
};

// Order of service for reads waiting on a source's workers. Classes go in ReadClass order, except that
// advice takes every kAdviceTurn-th turn while required reads wait: a required read can join an advisory
// op that is already queued, so advice may wait but not stall. Within a class each context has a lane
// and lanes take turns, so a reader's long queue does not hold back another reader's next read; within
// a lane, first in first out. Allocates nothing and does not lock.
class ReadServiceQueue {
  struct Lanes {
    ReadQueueLink* head = nullptr;  // First entries of the class's lanes, in turn order.
    ReadQueueLink* tail = nullptr;
  };
  Lanes classes[3];
  size_t count = 0;
  uint32_t requiredTurns = 0;  // Turns taken by required reads since advice last went.

  Lanes& lanes(ReadClass cls) noexcept { return classes[(size_t)cls]; }
  // The lane of (cls, context), or null; *before* is the lane ahead of it, or null when it is first.
  ReadQueueLink* findLane(Lanes& lanes, const ReadContext* context, ReadQueueLink** before) noexcept;
  // Takes the first entry of a lane. Its next entry heads the lane, in the same place or, to give the
  // other lanes their turn, last.
  ReadQueueLink* takeFirst(Lanes& lanes, ReadQueueLink* before, ReadQueueLink* first, bool rotate) noexcept;
  void appendLane(Lanes& lanes, ReadQueueLink* first) noexcept;
public:
  static constexpr uint32_t kAdviceTurn = 4;

  bool empty() const noexcept { return !count; }
  size_t size() const noexcept { return count; }
  // Last in its lane; a new lane goes last in its class. Set cls and context first.
  void push(ReadQueueLink* entry) noexcept;
  // First in its lane, and its lane first in its class: work resumed or retried keeps its place.
  void pushFront(ReadQueueLink* entry) noexcept;
  // The next entry in order of service, or null when empty. With requiredOnly, the next required entry
  // (advice keeps its turn), or null when there is none.
  ReadQueueLink* pop(bool requiredOnly = false) noexcept;
  // The first queued entry of a class that match accepts, or null. Walks every lane of the class.
  template <class Match> ReadQueueLink* find(ReadClass cls, Match&& match) noexcept {
    for (ReadQueueLink* first = lanes(cls).head; first; first = first->nextLane) {
      for (ReadQueueLink* at = first; at; at = at->next) {
        if (match(*at)) return at;
      }
    }
    return nullptr;
  }
  // An entry whose context has expired (ReadContext), of any class or only advice; else null. Its
  // reader no longer waits for it.
  ReadQueueLink* popExpired(bool adviceOnly) noexcept;
  void remove(ReadQueueLink* entry) noexcept;
  // Gives an entry a new class or context: a queued one moves to the end of its new lane. Call before
  // the old context can be released.
  void reclass(ReadQueueLink* entry, ReadClass cls, const ReadContext* context) noexcept;
};

} // namespace luxir
