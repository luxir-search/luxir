// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace luxir {

enum class ReadRole : uint8_t { REQUEST, OPERATION, PERSISTENT };

// Shared object identity defines one entitlement; the core computes its union of retained chunks.
class PinAccount {
public:
  virtual ~PinAccount() = default;
  virtual void charge(uint64_t bytes) = 0;  // All or nothing; may throw, and never invokes reclaim.
  virtual void release(uint64_t bytes) noexcept = 0;
};

// Actual data, metadata and staging allocations, independent of any request's pin entitlement.
class AllocationAccount {
public:
  virtual ~AllocationAccount() = default;
  virtual bool tryReserve(uint64_t bytes) noexcept = 0;  // Bounded, all or nothing, no reclaim.
  virtual void release(uint64_t bytes) noexcept = 0;
};

} // namespace luxir
