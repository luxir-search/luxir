// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <optional>
#include "OperationReadScope.h"
#include "ReadScopeAccess.h"
#include "ReadScopeBinding.h"

namespace luxir {

// Pins released together with this object, before the running request ends.
// They are the request's: charged against its pin limit and seen in its peak.
// Outside a request they belong to an operation.
class ShortReadScope {
  std::optional<ReadScopeAccess::LocalRead> request;
  std::unique_ptr<OperationReadScope> operation;  // optional trips -Wmaybe-uninitialized (GCC 16)
public:
  ShortReadScope() {
    if (auto* current = currentReadScope()) {
      ReadScopeAccess access(*current);
      request.emplace(access);
    } else {
      operation = std::make_unique<OperationReadScope>();
    }
  }
  ReadScope& scope() { return request ? request->scope : operation->scope; }
};

} // namespace luxir
