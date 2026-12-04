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

ReadScope::ReadScope(Role role, std::shared_ptr<PinAccount> account) : scopeRole(role), account(std::move(account)) {}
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

void ReadScopeAccess::ItemRead::open(ReadScopeAccess& pins, InputFile& input, uint32_t slots) try {
  assert(!file && (slots == 1 || slots == 2));
  auto* image = input.pinImage;
  if (!pins.allowsResidentRead() || !image) return;
  auto& entry = pins.owner(input);
  auto* nodes = entry.pinNodes();
  if (!nodes) return;
  if (image->nodes != nodes) throw std::invalid_argument("cache: file belongs to another cache");
  if (image->size != input.imageBytes) throw std::invalid_argument("cache: the extent names another file size");
  if (entry.headroom()) headroom = image;
  // A record never covers a chunk larger than its bound: such a file keeps ordinary pins.
  else if (image->chunkBytes() > cache::kResidentReadBytes || !entry.pin ||
           !records.tryCheckout(*entry.ledger, *input.imageState, slots)) return;
  file = &input;
  checksParts = dynamic_cast<CachedInputFile*>(&input) == nullptr;
} catch (...) { rethrowStorageReadError(); }

template<bool Promote>
const char* ReadScopeAccess::ItemRead::bindRecorded(const ReadPart& part, uint64_t start, uint64_t bytes) try {
  uint64_t offset = checkedOffset(part, start, bytes);
  if constexpr (Promote) return records.tryBindCurrent(offset, bytes);
  return records.tryBindScratch(offset, bytes);
} catch (...) {
  records.resetScratch();
  rethrowStorageReadError();
}

template const char* ReadScopeAccess::ItemRead::bindRecorded<false>(const ReadPart&, uint64_t, uint64_t);
template const char* ReadScopeAccess::ItemRead::bindRecorded<true>(const ReadPart&, uint64_t, uint64_t);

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
  cache::Round round(owner.core, owner.getLedger(scope.scopeRole, scope.account), scope.scopeRole, scope.account);
  auto slot = round.require({file.imageState, extent, kind});
  round.submit();
  round.wait();
  if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
  auto view = round.view(slot);
  round.adopt();
  return view;
}

} // namespace luxir
