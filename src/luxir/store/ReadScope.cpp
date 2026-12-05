// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadScopeAccess.h"
#include "CacheRound.h"
#include "InputFile.h"
#include "StorageReadError.h"
#include "cache/CachedInputFile.h"
#include "cache/PinPath.h"

namespace luxir {

ReadScopeAccess::Entry& ReadScopeAccess::create(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core) {
  using Impl = cache::ScopeOwner;
  auto creating = [] { return reinterpret_cast<Impl*>(1); };
  auto waiting = [] { return reinterpret_cast<Impl*>(2); };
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
        result = core->admit(core, scope.scopeRole, scope.account);
        publish(result);
        return *result;
      } catch (...) {
        publish(nullptr);
        throw;
      }
    }
  }
}

ReadScope::ReadScope(Role role, std::shared_ptr<PinAccount> account, ReadContextPtr context)
    : scopeRole(role), account(std::move(account)), readContext(std::move(context)) {}
ReadScope::~ReadScope() noexcept { delete impl.load(std::memory_order_relaxed); }

const char* ReadScope::protection() const {
  auto* state = impl.load(std::memory_order_acquire);
  // Request profiles are read after joined work, not during first-entry publication.
  assert((uintptr_t)state != 1 && (uintptr_t)state != 2);
  return state ? state->protection() : "none";
}

std::optional<ReadView> ReadScope::tryPin(ReadRange range) {
  auto extent = range.extent();
  if (!extent.length()) return ReadView();
  auto& file = range.file();
  if (file.directImage) return file.directView(extent.offset(), extent.length());
  try { return ReadScopeAccess::tryPin(*this, file, extent, range.kind()); }
  catch (...) { rethrowStorageReadError(); }
}

std::optional<ReadView> ReadScopeAccess::tryPin(const ReadRange& range) {
  auto extent = range.extent();
  if (!extent.length()) return ReadView();
  auto& file = range.file();
  if (file.directImage) return file.directView(extent.offset(), extent.length());
  try {
    check(file, extent, range.kind());
    return tryChecked(owner(file), file, extent, range.kind());
  } catch (...) { rethrowStorageReadError(); }
}

ReadScopeAccess::HeadroomFile ReadScopeAccess::headroomFile(InputFile& file) try {
  HeadroomFile result;
  if (!allowsResidentRead() || !file.pinImage) return result;
  auto& entry = owner(file);
  if (!entry.headroom()) return result;
  auto* nodes = entry.pinNodes();
  if (!nodes) return result;
  auto* image = file.pinImage;
  if (image->nodes != nodes) throw std::invalid_argument("cache: file belongs to another cache");
  if (image->size != file.imageBytes) throw std::invalid_argument("cache: the extent names another file size");
  result.file = &file;
  result.image = image;
  result.checksParts = dynamic_cast<CachedInputFile*>(&file) == nullptr;
  return result;
} catch (...) { rethrowStorageReadError(); }

void ReadScopeAccess::check(InputFile& file, uint64_t offset, uint64_t bytes, PartKind kind) {
  check(file, extent(file, offset, bytes), kind);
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
  cache::Round round(owner.core, owner.getLedger(scope.scopeRole, scope.account), scope.scopeRole, scope.account,
                     scope.readContext);
  auto slot = round.require({file.imageState, extent, kind});
  round.submit();
  round.wait();
  if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
  auto view = round.view(slot);
  round.adopt();
  return view;
}

} // namespace luxir
