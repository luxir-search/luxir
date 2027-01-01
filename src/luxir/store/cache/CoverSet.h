// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace luxir::cache {

class Budget;

// For one pin account: how many ledger records hold each chunk, per file. A request is charged for a
// chunk when its count leaves zero and credited when it returns there, so a chunk two rounds retain is
// charged once. Kept as the ends of the records: memory is bounded by live records, and remove() never
// allocates. Its memory is reserved from the budget before it is allocated. Not thread safe; the
// owner's lock serializes it.
//
// Most records of a request are small and overlap nothing. Such a record does not go into the sorted
// bounds at once: it waits in a list, and a small filter says whether a later record can touch a
// waiting one. The count is still exact: a record waits only when nothing holds any of its chunks,
// and whatever could overlap a waiting record first moves all of them into the bounds.
class CoverSet {
public:
  // Chunks that changed between held and not held, and whether the range's last chunk was one of them.
  struct Delta {
    uint32_t chunks;
    bool last;
  };
private:
  // The count holds from start to the next bound's start. refs counts the record ends that sit at start.
  struct Bound {
    uint32_t start;
    uint32_t count;
    uint32_t refs;
  };
  static constexpr uint32_t kInline = 4;
  static constexpr uint32_t kNoFile = 0xffffffffu;
  struct FileBounds {
    uint32_t file = kNoFile;
    uint32_t size = 0;
    uint32_t capacity = kInline;
    uint32_t waitingCount = 0;  // Waiting records of this file; their bounds already have room here.
    uint32_t waitingFirst = 0;  // The chunks the waiting records lie within.
    uint32_t waitingLast = 0;
    // Chunks that no record in the bounds holds, around the last small record that was looked up: its
    // neighbours need no search. Empty when gapFirst > gapLast, and after any record enters the bounds.
    uint32_t gapFirst = 1;
    uint32_t gapLast = 0;
    Bound* heap = nullptr;  // Used once capacity exceeds kInline.
    Bound local[kInline];
    Bound* data() noexcept { return capacity == kInline ? local : heap; }
  };
  // A small record that overlapped nothing when it was added.
  struct Waiting {
    uint32_t file;
    uint32_t first;
    uint32_t last;
  };
  static constexpr uint32_t kSmallChunks = 4;    // Records up to this long may wait.
  static constexpr uint32_t kFilterBits = 2048;
  Budget* budget;               // Where table and array bytes are reserved; null reserves nothing.
  FileBounds* table = nullptr;  // Open addressing by file id; entries are only dropped by clear().
  uint32_t tableSize = 0;       // Zero or a power of two.
  uint32_t tableUsed = 0;
  FileBounds* recent = nullptr; // The entry the last call used: a request's pins cluster by file.
  Bound* spare = nullptr;       // One heap array kept across clear(), so a reused owner does not allocate.
  uint32_t spareCapacity = 0;
  Waiting* waiting = nullptr;   // Kept across clear() too.
  uint32_t waitingSize = 0;
  uint32_t waitingCapacity = 0;
  uint64_t filter[kFilterBits / 64] = {};  // A bit for each chunk of each waiting record, by hash. No false "clear".

  FileBounds* find(uint32_t file) noexcept;
  FileBounds& findOrCreate(uint32_t file);
  Delta addOverlapping(FileBounds& entry, uint32_t at, uint32_t first, uint32_t last) noexcept;
  Delta addExact(FileBounds& entry, uint32_t first, uint32_t last) noexcept;
  void growWaiting();
  void flush() noexcept;
  void reserve(FileBounds& bounds, uint32_t size);
  static uint32_t filterBit(uint32_t file, uint32_t chunk) noexcept {
    return ((file * 0x9E3779B1u) ^ (chunk * 0x85EBCA6Bu)) >> 21;  // Eleven bits: kFilterBits.
  }
  bool overlapsWaiting(uint32_t file, uint32_t first, uint32_t last) const noexcept {
    for (uint32_t i = 0; i < waitingSize; ++i) {
      if (waiting[i].file == file && waiting[i].first <= last && first <= waiting[i].last) return true;
    }
    return false;
  }
  void giveBack(Bound* array, uint32_t capacity) noexcept;
  // The first bound at or after start. Branch free: the position is data, not a prediction.
  static uint32_t lowerBound(const Bound* bounds, uint32_t size, uint32_t start) noexcept {
    if (!size) return 0;
    const Bound* base = bounds;
    while (size > 1) {
      uint32_t half = size / 2;
      base += base[half - 1].start < start ? half : 0;
      size -= half;
    }
    return (uint32_t)(base - bounds) + (base->start < start ? 1 : 0);
  }
public:
  explicit CoverSet(Budget* budget = nullptr) noexcept : budget(budget) {}
  ~CoverSet();
  CoverSet(const CoverSet&) = delete;
  CoverSet& operator=(const CoverSet&) = delete;
  // One more record holds [first, last]. Strong exception guarantee; throws MetaFull when the budget
  // refuses the memory it would need.
  Delta add(uint32_t file, uint32_t first, uint32_t last) {
    FileBounds& entry = recent && recent->file == file ? *recent : findOrCreate(file);
    // Room for this record's two bounds and for those of every waiting record of the file, so that
    // moving them into the bounds later needs no memory.
    uint32_t room = entry.size + 2 * (entry.waitingCount + 1);
    if (room > entry.capacity) reserve(entry, room);
    if (last - first < kSmallChunks) {
      bool mayTouchWaiting = false;
      for (uint32_t c = first; c <= last; ++c) {
        uint32_t bit = filterBit(file, c);
        mayTouchWaiting |= (filter[bit >> 6] >> (bit & 63)) & 1;
      }
      if (!mayTouchWaiting || !overlapsWaiting(file, first, last)) {
        bool unheld = entry.gapFirst <= first && last <= entry.gapLast;
        if (!unheld) {
          const Bound* b = entry.data();
          uint32_t n = entry.size;
          uint32_t i = lowerBound(b, n, first);
          unheld = (i == n || b[i].start > last) && (!i || !b[i - 1].count);
          if (unheld) {
            entry.gapFirst = i ? b[i - 1].start : 0;
            entry.gapLast = i == n ? 0xffffffffu : b[i].start - 1;
          }
        }
        if (unheld) {
          // Nothing holds any of its chunks: no record in the bounds and none that waits. It waits too.
          if (waitingSize == waitingCapacity) growWaiting();
          waiting[waitingSize++] = Waiting{file, first, last};
          for (uint32_t c = first; c <= last; ++c) {
            uint32_t bit = filterBit(file, c);
            filter[bit >> 6] |= (uint64_t)1 << (bit & 63);
          }
          if (!entry.waitingCount++) {
            entry.waitingFirst = first;
            entry.waitingLast = last;
          } else {
            if (first < entry.waitingFirst) entry.waitingFirst = first;
            if (last > entry.waitingLast) entry.waitingLast = last;
          }
          return Delta{last - first + 1, true};
        }
        // It overlaps records in the bounds only, and they hold the exact counts for it.
        return addExact(entry, first, last);
      }
      flush();
    } else if (entry.waitingCount && first <= entry.waitingLast && entry.waitingFirst <= last) {
      flush();  // A long record may cover waiting ones: count them in the bounds first.
    }
    return addExact(entry, first, last);
  }
  // Exactly undoes one earlier add() of the same range.
  Delta remove(uint32_t file, uint32_t first, uint32_t last) noexcept;
  uint32_t held(uint32_t file, uint32_t first, uint32_t last) noexcept;  // Chunks of the range some record holds.
  void clear() noexcept;
  bool empty() const noexcept;
  size_t bounds() const noexcept;  // Total bounds held, for tests of the memory bound.
};

} // namespace luxir::cache
