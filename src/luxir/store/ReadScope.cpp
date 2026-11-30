// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadScopeAccess.h"
#include "CacheRound.h"
#include "InputFile.h"
#include "StorageReadError.h"
#include "cache/PinPath.h"

namespace luxir {

ReadScope::Impl::Entry::Entry(std::shared_ptr<cache::CacheCore> core, ReadRole role,
                            const std::shared_ptr<PinAccount>& account)
    : core(std::move(core)), ledger(this->core->createLedger(role, account)), pin(cache::pinLedger(*ledger)) {}

ReadScope::Impl& ReadScope::Impl::create(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core) {
  auto publish = [&](Impl* result) {
    if (scope.impl.exchange(result, std::memory_order_release) == waiting()) scope.impl.notify_all();
  };
  for (;;) {
    auto result = scope.impl.load(std::memory_order_acquire);
    if (result == creating()) {
      if (!scope.impl.compare_exchange_weak(result, waiting(), std::memory_order_acquire)) continue;
      result = waiting();
    }
    if (result == waiting()) {
      scope.impl.wait(result, std::memory_order_acquire);
    } else if (result) return *result;
    else if (scope.impl.compare_exchange_weak(result, creating(), std::memory_order_acquire)) {
      try {
        result = new Impl(scope, core);
        publish(result);
        return *result;
      } catch (...) {
        publish(nullptr);
        throw;
      }
    }
  }
}

ReadScope::Impl::Entry& ReadScope::Impl::other(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core) {
  std::lock_guard lock(mutex);
  for (auto& entry : engines) if (entry.core == core) return entry;
  return engines.emplace_back(core, scope.scopeRole, scope.account);
}

ReadScope::ReadScope(Role role, std::shared_ptr<PinAccount> account) : scopeRole(role), account(std::move(account)) {}
ReadScope::~ReadScope() noexcept { delete impl.load(std::memory_order_relaxed); }

std::optional<ReadView> ReadScope::tryPin(ReadRange range) {
  auto extent = range.extent();
  if (!extent.length()) return ReadView();
  auto& file = range.file();
  if (file.directImage) return file.directView(extent.offset(), extent.length());
  try { return ReadScopeAccess::tryPin(*this, file, extent, range.kind()); }
  catch (...) { rethrowStorageReadError(); }
}

ReadView ReadScope::pin(ReadRange range) {
  auto extent = range.extent();
  if (!extent.length()) return {};
  auto& file = range.file();
  if (file.directImage) return file.directView(extent.offset(), extent.length());
  try { return ReadScopeAccess::pin(*this, file, extent, range.kind()); }
  catch (...) { rethrowStorageReadError(); }
}

ReadView ReadScopeAccess::fill(ReadScope& scope, Entry& owner, InputFile& file, ReadExtent extent, PartKind kind) {
  cache::Round round(owner.core, owner.ledger, scope.scopeRole, scope.account);
  auto slot = round.require({file.imageState, extent, kind});
  round.submit();
  round.wait();
  if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
  auto view = round.view(slot);
  round.adopt();
  return view;
}

} // namespace luxir
