// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include "ReadAccounts.h"
#include "ReadSource.h"
#include "ReadTypes.h"

namespace luxir {

namespace cache { class ScopeOwner; }
class ReadRound;

// Caller storage for a scope's first cache owner, so that admitting it allocates nothing. It must
// outlive the scope. An engine that cannot place its owner there, and every further engine, allocates.
struct ReadOwnerStorage {
  alignas(std::max_align_t) unsigned char bytes[192];  // A headroom owner holds a mutex: 64 bytes under libc++ on macOS.
};

class ReadScope {
  using Impl = cache::ScopeOwner;
  std::atomic<Impl*> impl = nullptr;  // Published on the first cached pin; owned until joined destruction.
  Impl* lent = nullptr;  // A stage's borrowed headroom owner of its request; never owned or replaced.
  ReadRole scopeRole;
  std::shared_ptr<PinAccount> account;
  ReadContextPtr readContext;  // Handed to the sources of fills this scope starts; may be null.
  AdviceBudget* adviceBudget = nullptr;  // Non-owning; the request outlives its scopes.
  ReadOwnerStorage* ownerStorage = nullptr;  // Non-owning; holds impl when admission placed it there.
  ReadCounts* counts = nullptr;  // Optional; outlives the scope.
  friend class ReadRound;
  friend class ReadScopeAccess;
  friend struct ScopedReadPin;
public:
  using Role = ReadRole;
  struct Stage {};
  ReadScope(Role role, std::shared_ptr<PinAccount> account, ReadContextPtr context = {},
            AdviceBudget* adviceBudget = nullptr, ReadOwnerStorage* ownerStorage = nullptr,
            ReadCounts* counts = nullptr);
  // A stage of `request`, which outlives it: same role, account, context, advice budget and read
  // counts. A headroom pin holds nothing of its own, so a stage borrows the request's admitted
  // headroom owner for that engine instead of enrolling again; recorded pins still release with the stage.
  ReadScope(Stage, const ReadScope& request);
  ~ReadScope() noexcept;  // All users and pending operations must have joined.
  ReadScope(const ReadScope&) = delete;
  ReadScope& operator=(const ReadScope&) = delete;
  ReadScope(ReadScope&&) = delete;
  ReadScope& operator=(ReadScope&&) = delete;
  std::optional<ReadView> tryPin(ReadRange range);
  ReadView pin(ReadRange range);
  bool takeAdvice(uint64_t bytes) const noexcept;
  const char* protection() const; // Profile-only: none, headroom, recorded or mixed across cached engines.
  const ReadContextPtr& context() const noexcept { return readContext; }
};

} // namespace luxir
