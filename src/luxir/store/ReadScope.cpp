// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadScopeState.h"
#include "CacheRound.h"
#include "InputFile.h"
#include "StorageReadError.h"
#include "cache/PinPath.h"

namespace luxir {

ReadScope::Impl::Entry::Entry(std::shared_ptr<cache::CacheCore> core, ReadRole role,
                            const std::shared_ptr<PinAccount>& account)
    : core(std::move(core)), ledger(this->core->createLedger(role, account)), pin(cache::pinLedger(*ledger)) {}

ReadScope::ReadScope(Role role, std::shared_ptr<PinAccount> account) : scopeRole(role), account(std::move(account)) {}
ReadScope::~ReadScope() noexcept { delete impl.load(std::memory_order_relaxed); }

std::optional<ReadView> ReadScope::tryPin(ReadRange range) {
  auto extent = range.extent();
  if (!extent.length()) return ReadView();
  auto& file = range.file();
  if (file.directImage) return file.directView(extent.offset(), extent.length());
  try {
    file.checkRead(extent, range.kind());
    auto& owner = Impl::ensure(*this).get(file.imageCore);
    if (file.pinImage && owner.pin) {
      if (auto view = cache::tryPinInline(*owner.pin, *file.pinImage, extent)) return view;
    }
    return owner.core->tryPin(*owner.ledger, *file.imageState, extent, range.kind());
  } catch (...) { rethrowStorageReadError(); }
}

ReadView ReadScope::pin(ReadRange range) {
  auto extent = range.extent();
  if (!extent.length()) return {};
  auto& file = range.file();
  if (file.directImage) return file.directView(extent.offset(), extent.length());
  try {
    file.checkRead(extent, range.kind());
    auto& state = Impl::ensure(*this);
    auto& owner = state.get(file.imageCore);
    if (file.pinImage && owner.pin) {
      if (auto view = cache::tryPinInline(*owner.pin, *file.pinImage, extent)) return *view;
    }
    if (auto view = owner.core->tryPin(*owner.ledger, *file.imageState, extent, range.kind())) return *view;
    cache::Round round(owner.core, owner.ledger, state.role, state.account);
    auto slot = round.require({file.imageState, extent, range.kind()});
    round.submit();
    round.wait();
    if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
    auto view = round.view(slot);
    round.adopt();
    return view;
  } catch (...) { rethrowStorageReadError(); }
}

} // namespace luxir
