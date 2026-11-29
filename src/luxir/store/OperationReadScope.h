// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ReadScope.h"

namespace luxir {

// An operation has no request entitlement; cache allocations still face the storage budget.
class OperationReadScope final : private PinAccount {
public:
  // The alias has no control block; all scope users join before this owner is destroyed.
  ReadScope scope;
  OperationReadScope() : scope(ReadRole::OPERATION, std::shared_ptr<PinAccount>(std::shared_ptr<PinAccount>(), this)) {}
private:
  void charge(uint64_t) override {}
  void release(uint64_t) noexcept override {}
};

} // namespace luxir
