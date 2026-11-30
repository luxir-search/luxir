// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>
#include <new>
#include "luxir/store/ReadAccounts.h"

namespace luxir::cache {

// Engine bookkeeping could not be reserved. Internal: the engine answers it with its one reclaim
// attempt and, if that does not help, a CacheFullError.
struct MetaFull : std::bad_alloc {
  uint64_t bytes;
  explicit MetaFull(uint64_t bytes) noexcept : bytes(bytes) {}
};

// The hard cap. Every byte the core allocates is reserved here before it is allocated: chunk data,
// per-file state, and the engine's own bookkeeping. Bookkeeping is also reserved from the allocation
// account the engine was built with; file data and state go to each file's own account.
//
// Bookkeeping is small and its failure is a failed ledger or a failed pin of resident bytes, so a
// part of the cap is kept for it: data stops short of the cap by whatever of that part bookkeeping
// has not taken yet. Past that part, bookkeeping competes with data like any reservation.
class Budget {
  uint64_t capacityBytes = 0;                // Zero: no cap of the core's own.
  uint64_t floorBytes = 0;                   // Of the cap: what data leaves to bookkeeping.
  AllocationAccount* metaAccount = nullptr;  // May be null.
  // Written by every fill and eviction, so apart from what pins read.
  alignas(64) std::atomic<int64_t> chargedBytes = 0;
  std::atomic<int64_t> peakBytes = 0;
  std::atomic<uint64_t> metaBytes = 0;       // Of chargedBytes: engine bookkeeping.
public:
  void configure(uint64_t capacity, uint64_t floor, AllocationAccount* account) noexcept {
    capacityBytes = capacity;
    floorBytes = floor < capacity / 2 ? floor : capacity / 2;
    metaAccount = account;
  }
  uint64_t capacity() const noexcept { return capacityBytes; }
  int64_t charged() const noexcept { return chargedBytes.load(); }
  int64_t peak() const noexcept { return peakBytes.load(std::memory_order_relaxed); }
  uint64_t meta() const noexcept { return metaBytes.load(std::memory_order_relaxed); }
  // What data may reach: the cap, less the part of the bookkeeping floor that is still unused.
  int64_t dataLimit() const noexcept {
    uint64_t held = metaBytes.load(std::memory_order_relaxed);
    return (int64_t)(capacityBytes - (floorBytes > held ? floorBytes - held : 0));
  }
  // What data can still take: what the background coordinator keeps above its reserve.
  int64_t headroom() const noexcept { return dataLimit() - chargedBytes.load(); }

  // Data and per-file state, against the core's cap only. All or nothing.
  bool tryReserve(uint64_t bytes) noexcept { return take(bytes, dataLimit()); }
  void release(uint64_t bytes) noexcept { chargedBytes.fetch_sub((int64_t)bytes); }

  // Engine bookkeeping: the cap, then the engine's account. Never reclaims, so it may run under a lock.
  bool tryReserveMeta(uint64_t bytes) noexcept {
    if (!take(bytes, (int64_t)capacityBytes)) return false;
    if (metaAccount && !metaAccount->tryReserve(bytes)) {
      release(bytes);
      return false;
    }
    metaBytes.fetch_add(bytes, std::memory_order_relaxed);
    return true;
  }
  void releaseMeta(uint64_t bytes) noexcept {
    if (!bytes) return;
    if (metaAccount) metaAccount->release(bytes);
    release(bytes);
    metaBytes.fetch_sub(bytes, std::memory_order_relaxed);
  }
private:
  bool take(uint64_t bytes, int64_t limit) noexcept {
    int64_t now;
    if (capacityBytes) {
      int64_t current = chargedBytes.load(std::memory_order_relaxed);
      do {
        if (current + (int64_t)bytes > limit) return false;
      } while (!chargedBytes.compare_exchange_weak(current, current + (int64_t)bytes));
      now = current + (int64_t)bytes;
    } else {
      now = chargedBytes.fetch_add((int64_t)bytes) + (int64_t)bytes;
    }
    int64_t seen = peakBytes.load(std::memory_order_relaxed);
    while (now > seen && !peakBytes.compare_exchange_weak(seen, now, std::memory_order_relaxed)) {}
    return true;
  }
};

} // namespace luxir::cache
