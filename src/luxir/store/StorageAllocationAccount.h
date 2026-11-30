// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ReadAccounts.h"
#include "StorageMemory.h"

namespace luxir {

class StorageAllocationAccount final : public AllocationAccount {
  std::shared_ptr<StorageMemory> memory; // Keeps the node/tenant/incarnation chain alive with its allocations.
public:
  explicit StorageAllocationAccount(std::shared_ptr<StorageMemory> memory) : memory(std::move(memory)) {
    if (!this->memory) throw std::invalid_argument("storage allocation account needs memory");
  }
  bool tryReserve(uint64_t bytes) noexcept override { return memory->tryReserve(bytes); }
  void release(uint64_t bytes) noexcept override { memory->release(bytes); }
};

} // namespace luxir
