// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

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
};

// Actual data, metadata and staging allocations, independent of any request's pin entitlement.
class AllocationAccount {
public:
  virtual ~AllocationAccount() = default;
  virtual bool tryReserve(uint64_t bytes) noexcept = 0;  // Bounded, all or nothing, no reclaim.
  virtual void release(uint64_t bytes) noexcept = 0;
};

} // namespace luxir
