// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mutex>
#include "CacheCore.h"

namespace luxir::cache {
struct PinLedger;
struct NodeTable;

// Caller-owned scope storage, constructed by its core; recording has no headroom tail.
class ScopeOwner {
public:
  std::shared_ptr<CacheCore> core;
  std::shared_ptr<Ledger> ledger;
  PinLedger* pin; // Recorded fast path only; the selected constructor initializes it before publication.
  // Headroom fast path only: the engine's pin nodes. Its ticket protects whatever is resident there.
  const NodeTable* residentNodes = nullptr;
protected:
  std::mutex mutex; // Serializes extra engines, or a headroom owner's cold ledger materialization.
private:
  ScopeOwner* others = nullptr; // Stable owners of additional engines, inserted under mutex.
  ScopeOwner* next = nullptr; // Intrusive link owned by the first scope owner; no second node allocation.
  void releaseOthers() noexcept;
  ScopeOwner* findOther(const std::shared_ptr<CacheCore>& target) const; // Caller holds the mutex.
  ScopeOwner& other(ReadRole role, const std::shared_ptr<PinAccount>& account,
                    const std::shared_ptr<CacheCore>& core);
protected:
  ScopeOwner(const std::shared_ptr<CacheCore>& core, std::shared_ptr<Ledger> ledger)
      : core(core), ledger(std::move(ledger)) {}
public:
  [[gnu::always_inline]] virtual ~ScopeOwner() { if (others) releaseOthers(); }
  bool headroom() const noexcept { return residentNodes != nullptr; }
  virtual const NodeTable* pinNodes() const noexcept { return nullptr; }
  virtual const std::shared_ptr<Ledger>& getLedger(ReadRole, const std::shared_ptr<PinAccount>&) { return ledger; }
  virtual std::optional<ReadView> tryPin(FileState& file, ReadExtent extent, PartKind kind);
  virtual void advise(std::span<const CacheRead> reads, RequestControl* caller = nullptr,
      const ReadContextPtr& context = {}) noexcept;
  const char* protection();
  ScopeOwner* find(const std::shared_ptr<CacheCore>& target);
  ScopeOwner& get(ReadRole role, const std::shared_ptr<PinAccount>& account,
                  const std::shared_ptr<CacheCore>& target) {
    if (core == target) return *this;
    return other(role, account, target);
  }
};
static_assert(sizeof(std::mutex) != 40 || sizeof(void*) != 8 || sizeof(ScopeOwner) == 112,
              "recording keeps the original scope allocation size");
} // namespace luxir::cache
