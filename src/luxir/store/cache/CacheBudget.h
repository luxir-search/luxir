// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <new>
#include "CacheOptions.h"
#include "luxir/store/ReadAccounts.h"

namespace luxir::cache {

// Engine bookkeeping could not be reserved. Internal: the engine answers it with bounded reclaim
// attempts and, if those do not help, a CacheFullError.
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
//
// With overflow reads the cap can be full of pins and still not stop a reader, which then needs a
// little bookkeeping to go on: overdraftBytes(capacity) more, for bookkeeping and file state only,
// and only after a reclaim attempt. Data never takes it, so everything charged stays under the sum.
class Budget {
  uint64_t capacityBytes = 0;                // Zero: no cap of the core's own.
  uint64_t floorBytes = 0;                   // Of the cap: what data leaves to bookkeeping.
  void* pressureOwner = nullptr; // Engine receiving changes that can lower available headroom.
  void (*pressure)(void*) noexcept = nullptr; // Notification only: never reclaims under an account or core lock.
  void (*metaReturning)(void*) noexcept = nullptr; // Test-only pause between the two metadata-return updates.
  AllocationAccount* metaAccount = nullptr;  // May be null.
  std::atomic<bool> overdraftAllowed = false;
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
  void onPressure(void* owner, void (*notify)(void*) noexcept,
                  void (*returning)(void*) noexcept = nullptr) noexcept {
    pressureOwner = owner;
    pressure = notify;
    metaReturning = returning;
  }
  void allowOverdraft() noexcept { overdraftAllowed.store(true, std::memory_order_relaxed); }
  uint64_t capacity() const noexcept { return capacityBytes; }
  int64_t charged() const noexcept { return chargedBytes.load(); }
  int64_t peak() const noexcept { return peakBytes.load(std::memory_order_relaxed); }
  uint64_t meta() const noexcept { return metaBytes.load(std::memory_order_relaxed); }
  // What data may reach: the cap, less the part of the bookkeeping floor that is still unused.
  int64_t dataLimit() const noexcept {
    uint64_t held = metaBytes.load();
    return (int64_t)(capacityBytes - (floorBytes > held ? floorBytes - held : 0));
  }
  // The waker and sleeper evaluate this same SC expression. Both charge increases and metadata
  // decreases can lower it and notify after their update. If either update is missed before arming,
  // the post-arm loads see it; if after, its notification sees the armed flag. A mixed observation
  // can overstate headroom only until another lowering update, which also participates in that order.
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
    metaBytes.fetch_add(bytes);
    return true;
  }
  // The same, taking first from `credit`: charge a reclaim pass handed to this asker, already counted.
  // Sets accountRefused when the engine's account, not the cap, refused.
  bool tryReserveMeta(uint64_t bytes, uint64_t& credit, bool& accountRefused) noexcept {
    uint64_t from = std::min(credit, bytes);
    accountRefused = false;
    if (from < bytes && !take(bytes - from, (int64_t)capacityBytes)) return false;
    if (metaAccount && !metaAccount->tryReserve(bytes)) {
      release(bytes - from);
      accountRefused = true;
      return false;
    }
    credit -= from;
    metaBytes.fetch_add(bytes);
    return true;
  }
  // Per-file state and bookkeeping past the cap. False when no overdraft was allowed, or it is used up.
  bool tryOverdraft(uint64_t bytes) noexcept {
    return overdraftAllowed.load(std::memory_order_relaxed)
        && take(bytes, (int64_t)(capacityBytes + overdraftBytes(capacityBytes)));
  }
  bool tryOverdraftMeta(uint64_t bytes) noexcept {
    if (!tryOverdraft(bytes)) return false;
    if (metaAccount && !metaAccount->tryReserve(bytes)) {
      release(bytes);
      return false;
    }
    metaBytes.fetch_add(bytes);
    return true;
  }
  void releaseMeta(uint64_t bytes) noexcept {
    if (!bytes) return;
    if (metaAccount) metaAccount->release(bytes);
    release(bytes);
    if (metaReturning) metaReturning(pressureOwner);
    metaBytes.fetch_sub(bytes);
    if (pressure) pressure(pressureOwner); // The final component can expose pressure hidden by the charge return.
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
    if (pressure) pressure(pressureOwner);
    return true;
  }
};

// Exact charge for an allocation, including shared control blocks and overlapping vector capacities.
template <class T>
struct MetaAllocator {
  using value_type = T;
  Budget* budget;
  explicit MetaAllocator(Budget& budget) noexcept : budget(&budget) {}
  template <class U> MetaAllocator(const MetaAllocator<U>& other) noexcept : budget(other.budget) {}
  T* allocate(size_t count) {
    if (count > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length();
    size_t bytes = count * sizeof(T);
    if (!budget->tryReserveMeta(bytes)) throw MetaFull(bytes);
    try { return std::allocator<T>().allocate(count); }
    catch (...) { budget->releaseMeta(bytes); throw; }
  }
  void deallocate(T* pointer, size_t count) noexcept {
    std::allocator<T>().deallocate(pointer, count);
    budget->releaseMeta(count * sizeof(T));
  }
  template <class U> bool operator==(const MetaAllocator<U>& other) const noexcept { return budget == other.budget; }
};

} // namespace luxir::cache
