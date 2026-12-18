// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ScopeOwner.h"

namespace luxir::cache {
namespace {
class RecordedScope final : public ScopeOwner {
public:
  RecordedScope(const std::shared_ptr<CacheCore>& core, CacheCore& factory, ReadRole role,
                const std::shared_ptr<PinAccount>& account)
      : ScopeOwner(core, factory.createLedger(role, account)) { pin = nullptr; }
  ~RecordedScope() override { core->release(*ledger); }
};
}

ScopeOwner* CacheCore::admit(const std::shared_ptr<CacheCore>& self, ReadRole role,
                            const std::shared_ptr<PinAccount>& account) {
  return new RecordedScope(self, *this, role, account);
}
void ScopeOwner::releaseOthers() noexcept {
  while (others) {
    auto* held = others;
    others = held->next;
    delete held;
  }
}
ScopeOwner* ScopeOwner::findOther(const std::shared_ptr<CacheCore>& target) const {
  for (auto* owner = others; owner; owner = owner->next) if (owner->core == target) return owner;
  return nullptr;
}
ScopeOwner* ScopeOwner::find(const std::shared_ptr<CacheCore>& target) {
  if (core == target) return this;
  std::lock_guard lock(mutex);
  return findOther(target);
}
ScopeOwner& ScopeOwner::other(ReadRole role, const std::shared_ptr<PinAccount>& account,
                              const std::shared_ptr<CacheCore>& target) {
  std::lock_guard lock(mutex);
  if (auto* owner = findOther(target)) return *owner;
  auto* owner = target->admit(target, role, account);
  owner->next = others;
  others = owner;
  return *owner;
}
std::optional<ReadView> ScopeOwner::tryPin(FileState& file, ReadExtent extent, PartKind kind) {
  return core->tryPin(*ledger, file, extent, kind);
}
void ScopeOwner::advise(std::span<const CacheRead> reads, RequestControl* caller,
                        const ReadContextPtr& context) noexcept {
  (void)core->submit(*ledger, {}, reads, {}, caller, context);
}
const char* ScopeOwner::protection() {
  unsigned modes = headroom() ? 1 : 2;
  std::lock_guard lock(mutex);
  for (auto* owner = others; owner; owner = owner->next) modes |= owner->headroom() ? 1 : 2;
  return modes == 3 ? "mixed" : modes == 1 ? "headroom" : "recorded";
}
} // namespace luxir::cache
