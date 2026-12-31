// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>

namespace luxir {

enum class ReadRole : uint8_t { REQUEST, OPERATION, PERSISTENT };

// Shared object identity defines one recorded entitlement: its union of retained chunks.
// Headroom requests are uncharged while their tickets prevent eviction.
class PinAccount {
public:
  virtual ~PinAccount() = default;
  virtual void charge(uint64_t bytes) = 0;  // All or nothing; may throw, and never invokes reclaim.
  virtual void release(uint64_t bytes) noexcept = 0;
  virtual bool allowsResidentRead() const noexcept { return false; }
  virtual uint64_t pinCeiling() const noexcept { return UINT64_MAX; }
  virtual uint64_t pinnedBytes() const noexcept { return 0; } // Charged now, for planning under the ceiling.
};

// Per-request cap on the bytes that advisory (read-ahead) declarations may ask for, across rounds.
// Required reads never consult it; past the cap, advice is dropped and the data is read on demand.
class AdviceBudget {
  std::atomic<uint64_t> declared = 0;
  uint64_t limit;  // Zero means unlimited.
public:
  explicit AdviceBudget(uint64_t limit = 0) : limit(limit) {}
  bool take(uint64_t bytes) noexcept {
    if (limit == 0) return true;
    auto before = declared.load(std::memory_order_relaxed);
    do {
      if (before >= limit || bytes > limit - before) return false;
    } while (!declared.compare_exchange_weak(before, before + bytes, std::memory_order_relaxed));
    return true;
  }
  uint64_t bytes() const noexcept { return declared.load(std::memory_order_relaxed); }
};

// The cached reads an owner had to wait for: ranges its scopes could not serve from protection
// they already held. Direct images never count. A cache round counts when submitted with at least
// one such range, whatever the cache then does: a range may still be resident, join a fill
// already in flight, or need a source read. Shared by sibling scopes of one owner.
struct ReadCounts {
  std::atomic<uint64_t> rounds = 0;
  std::atomic<uint64_t> ranges = 0;
  std::atomic<uint64_t> bytes = 0;  // The ranges' logical lengths, without slack or chunk rounding.
  void count(uint64_t roundRanges, uint64_t roundBytes) noexcept {
    rounds.fetch_add(1, std::memory_order_relaxed);
    ranges.fetch_add(roundRanges, std::memory_order_relaxed);
    bytes.fetch_add(roundBytes, std::memory_order_relaxed);
  }
};

// Actual data, metadata and staging allocations, independent of any request's pin entitlement.
class AllocationAccount {
public:
  virtual ~AllocationAccount() = default;
  virtual bool tryReserve(uint64_t bytes) noexcept = 0;  // Bounded, all or nothing, no reclaim.
  virtual void release(uint64_t bytes) noexcept = 0;
};

} // namespace luxir
