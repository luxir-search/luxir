// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ResourceReadScope.h"

namespace luxir {

// An operation has no request entitlement; cache allocations still face the storage budget.
class OperationReadScope final : public ResourceReadScope {
public:
  OperationReadScope() : ResourceReadScope(ReadRole::OPERATION) {}
};

} // namespace luxir
