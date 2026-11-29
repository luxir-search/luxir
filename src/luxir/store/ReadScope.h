// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <memory>
#include <optional>
#include "ReadAccounts.h"
#include "ReadTypes.h"

namespace luxir {

class ReadRound;

class ReadScope {
  struct Impl;
  std::atomic<Impl*> impl = nullptr;  // Published on the first cached pin; owned until joined destruction.
  ReadRole scopeRole;
  std::shared_ptr<PinAccount> account;
  friend class ReadRound;
  friend class ReadScopeAccess;
public:
  using Role = ReadRole;
  ReadScope(Role role, std::shared_ptr<PinAccount> account);
  ~ReadScope() noexcept;  // All users and pending operations must have joined.
  ReadScope(const ReadScope&) = delete;
  ReadScope& operator=(const ReadScope&) = delete;
  ReadScope(ReadScope&&) = delete;
  ReadScope& operator=(ReadScope&&) = delete;
  std::optional<ReadView> tryPin(ReadRange range);
  ReadView pin(ReadRange range);
};

} // namespace luxir
