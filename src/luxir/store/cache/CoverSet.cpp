// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CoverSet.h"

#include "CacheBudget.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <new>

namespace luxir::cache {

static inline uint32_t slotOf(uint32_t file, uint32_t mask) noexcept {
  uint32_t h = file * 0x9E3779B1u;
  return (h ^ (h >> 15)) & mask;
}

CoverSet::~CoverSet() {
  clear();
  if (waiting) {
    ::operator delete(waiting);
    if (budget) budget->releaseMeta((uint64_t)waitingCapacity * sizeof(Waiting));
  }
  giveBack(spare, spareCapacity);
  if (table) {
    delete[] table;
    if (budget) budget->releaseMeta((uint64_t)tableSize * sizeof(FileBounds));
  }
}

void CoverSet::giveBack(Bound* array, uint32_t capacity) noexcept {
  if (!array) return;
  ::operator delete(array);
  if (budget) budget->releaseMeta((uint64_t)capacity * sizeof(Bound));
}

void CoverSet::clear() noexcept {
  FileBounds* only = recent;
  recent = nullptr;
  if (waitingSize) {
    waitingSize = 0;
    std::memset(filter, 0, sizeof(filter));
  }
  if (!tableUsed) return;
  auto drop = [this](FileBounds& entry) noexcept {
    if (entry.capacity != kInline) {
      // The largest array of modest size stays for the owner's next use.
      if (entry.capacity > spareCapacity && entry.capacity <= 4096) {
        giveBack(spare, spareCapacity);
        spare = entry.heap;
        spareCapacity = entry.capacity;
      } else {
        giveBack(entry.heap, entry.capacity);
      }
    }
    entry = FileBounds{};
  };
  if (tableUsed == 1 && only) {
    drop(*only);  // One file, as in most requests: no walk over the table.
  } else {
    for (uint32_t i = 0; i < tableSize; ++i) {
      if (table[i].file != kNoFile) drop(table[i]);
    }
  }
  tableUsed = 0;
  if (tableSize > 64) {  // A pooled owner keeps a small table and gives a large one back.
    delete[] table;
    if (budget) budget->releaseMeta((uint64_t)tableSize * sizeof(FileBounds));
    table = nullptr;
    tableSize = 0;
  }
}

bool CoverSet::empty() const noexcept { return bounds() == 0; }

size_t CoverSet::bounds() const noexcept {
  size_t total = (size_t)waitingSize * 2;
  for (uint32_t i = 0; i < tableSize; ++i) total += table[i].size;
  return total;
}

void CoverSet::growWaiting() {
  uint32_t grown = waitingCapacity ? waitingCapacity * 2 : 64;
  uint64_t bytes = (uint64_t)grown * sizeof(Waiting);
  if (budget && !budget->tryReserveMeta(bytes)) throw MetaFull(bytes);
  Waiting* next = (Waiting*)::operator new((size_t)bytes, std::nothrow);
  if (!next) {
    if (budget) budget->releaseMeta(bytes);
    throw std::bad_alloc();
  }
  if (waiting) {
    std::memcpy(next, waiting, (size_t)waitingSize * sizeof(Waiting));
    ::operator delete(waiting);
    if (budget) budget->releaseMeta((uint64_t)waitingCapacity * sizeof(Waiting));
  }
  waiting = next;
  waitingCapacity = grown;
}

// Moves every waiting record into the bounds. Allocates nothing: add() kept their room.
void CoverSet::flush() noexcept {
  for (uint32_t i = 0; i < waitingSize; ++i) {
    FileBounds* entry = find(waiting[i].file);
    addExact(*entry, waiting[i].first, waiting[i].last);
    entry->waitingCount = 0;
  }
  waitingSize = 0;
  std::memset(filter, 0, sizeof(filter));
}

// One more record in the sorted bounds. The entry has room for two more bounds.
CoverSet::Delta CoverSet::addExact(FileBounds& entry, uint32_t first, uint32_t last) noexcept {
  entry.gapFirst = 1;  // What was known to be unheld may not be any more.
  entry.gapLast = 0;
  Bound* b = entry.data();
  uint32_t n = entry.size;
  uint32_t end = last + 1;
  uint32_t i = lowerBound(b, n, first);
  if ((i == n || b[i].start > end) && (!i || !b[i - 1].count)) {
    // The range lies in unheld space and touches no bound. Both ends go in with one move.
    std::memmove(b + i + 2, b + i, (size_t)(n - i) * sizeof(Bound));
    b[i] = Bound{first, 1, 1};
    b[i + 1] = Bound{end, 0, 1};
    entry.size = n + 2;
    return Delta{end - first, true};
  }
  return addOverlapping(entry, i, first, last);
}

CoverSet::FileBounds* CoverSet::find(uint32_t file) noexcept {
  if (!tableSize) return nullptr;
  uint32_t mask = tableSize - 1;
  for (uint32_t i = slotOf(file, mask);; i = (i + 1) & mask) {
    if (table[i].file == file) return &table[i];
    if (table[i].file == kNoFile) return nullptr;
  }
}

CoverSet::FileBounds& CoverSet::findOrCreate(uint32_t file) {
  if (recent && recent->file == file) return *recent;
  if (FileBounds* found = find(file)) return *(recent = found);
  if (tableUsed * 2 >= tableSize) {
    uint32_t grown = tableSize ? tableSize * 2 : 8;
    uint64_t bytes = (uint64_t)grown * sizeof(FileBounds);
    if (budget && !budget->tryReserveMeta(bytes)) throw MetaFull(bytes);
    FileBounds* next = new (std::nothrow) FileBounds[grown];
    if (!next) {
      if (budget) budget->releaseMeta(bytes);
      throw std::bad_alloc();
    }
    for (uint32_t i = 0; i < tableSize; ++i) {
      if (table[i].file == kNoFile) continue;
      uint32_t slot = slotOf(table[i].file, grown - 1);
      while (next[slot].file != kNoFile) slot = (slot + 1) & (grown - 1);
      next[slot] = table[i];
    }
    delete[] table;
    if (budget) budget->releaseMeta((uint64_t)tableSize * sizeof(FileBounds));
    table = next;
    tableSize = grown;
    recent = nullptr;
  }
  uint32_t mask = tableSize - 1;
  uint32_t slot = slotOf(file, mask);
  while (table[slot].file != kNoFile) slot = (slot + 1) & mask;
  table[slot].file = file;
  ++tableUsed;
  return *(recent = &table[slot]);
}

void CoverSet::reserve(FileBounds& bounds, uint32_t size) {
  if (size <= bounds.capacity) return;
  uint32_t grown = bounds.capacity * 2 > size ? bounds.capacity * 2 : size;
  Bound* next;
  if (spare && spareCapacity >= grown) {
    next = spare;
    grown = spareCapacity;
    spare = nullptr;
    spareCapacity = 0;
  } else {
    uint64_t bytes = (uint64_t)grown * sizeof(Bound);
    if (budget && !budget->tryReserveMeta(bytes)) throw MetaFull(bytes);
    next = (Bound*)::operator new((size_t)bytes, std::nothrow);
    if (!next) {
      if (budget) budget->releaseMeta(bytes);
      throw std::bad_alloc();
    }
  }
  std::memcpy(next, bounds.data(), (size_t)bounds.size * sizeof(Bound));
  if (bounds.capacity != kInline) giveBack(bounds.heap, bounds.capacity);
  bounds.heap = next;
  bounds.capacity = grown;
}

// The range meets held space or an existing bound. Capacity for two more bounds is already reserved.
CoverSet::Delta CoverSet::addOverlapping(FileBounds& entry, uint32_t i, uint32_t first, uint32_t last) noexcept {
  Bound* b = entry.data();
  uint32_t n = entry.size;
  uint32_t end = last + 1;
  if (i < n && b[i].start == first) {
    ++b[i].refs;
  } else {
    std::memmove(b + i + 1, b + i, (size_t)(n - i) * sizeof(Bound));
    b[i] = Bound{first, i ? b[i - 1].count : 0, 1};
    ++n;
  }
  Delta delta = {0, false};
  uint32_t j = i;
  while (j + 1 < n && b[j + 1].start <= last) {
    if (b[j].count++ == 0) delta.chunks += b[j + 1].start - b[j].start;
    ++j;
  }
  if (j + 1 < n && b[j + 1].start == end) {
    ++b[j + 1].refs;
  } else {
    std::memmove(b + j + 2, b + j + 1, (size_t)(n - j - 1) * sizeof(Bound));
    b[j + 1] = Bound{end, b[j].count, 1};
    ++n;
  }
  if (b[j].count++ == 0) {
    delta.chunks += end - b[j].start;
    delta.last = true;
  }
  entry.size = n;
  return delta;
}

uint32_t CoverSet::held(uint32_t file, uint32_t first, uint32_t last) noexcept {
  if (waitingSize) flush();
  FileBounds* entry = find(file);
  if (!entry) return 0;
  const Bound* b = entry->data();
  uint32_t n = entry->size;
  uint32_t chunks = 0;
  uint32_t i = lowerBound(b, n, first);
  // The last bound always ends held space, so a held one has a successor.
  for (i = i ? i - 1 : 0; i < n && b[i].start <= last; ++i) {
    if (!b[i].count) continue;
    uint32_t from = std::max(first, b[i].start);
    uint32_t end = std::min(last + 1, b[i + 1].start);
    if (end > from) chunks += end - from;
  }
  return chunks;
}

CoverSet::Delta CoverSet::remove(uint32_t file, uint32_t first, uint32_t last) noexcept {
  if (waitingSize) flush();  // The record may be a waiting one; in the bounds it is found either way.
  FileBounds* entry = find(file);
  assert(entry);
  Bound* b = entry->data();
  uint32_t n = entry->size;
  uint32_t end = last + 1;
  uint32_t i = lowerBound(b, n, first);
  assert(i + 1 < n && b[i].start == first);
  Delta delta = {0, false};
  uint32_t j = i;
  while (b[j + 1].start <= last) {
    if (--b[j].count == 0) delta.chunks += b[j + 1].start - b[j].start;
    ++j;
  }
  assert(b[j + 1].start == end);
  if (--b[j].count == 0) {
    delta.chunks += end - b[j].start;
    delta.last = true;
  }
  // A bound no record ends at separates equal counts, so it can go. The higher index first.
  if (--b[j + 1].refs == 0) {
    std::memmove(b + j + 1, b + j + 2, (size_t)(n - j - 2) * sizeof(Bound));
    --n;
  }
  if (--b[i].refs == 0) {
    std::memmove(b + i, b + i + 1, (size_t)(n - i - 1) * sizeof(Bound));
    --n;
  }
  entry->size = n;
  return delta;
}

} // namespace luxir::cache
