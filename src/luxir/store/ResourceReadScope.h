// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ReadScope.h"

namespace luxir {

// Non-request owners have no pin entitlement; cache allocations still face the storage budget.
class ResourceReadScope : private PinAccount {
public:
  // The alias has no control block; all scope users join before this owner is destroyed.
  ReadScope scope;
  explicit ResourceReadScope(ReadRole role, ReadContextPtr context = {})
      : scope(role, std::shared_ptr<PinAccount>(std::shared_ptr<PinAccount>(), this), std::move(context)) {}
private:
  void charge(uint64_t) override {}
  void release(uint64_t) noexcept override {}
};

} // namespace luxir
