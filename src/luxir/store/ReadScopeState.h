// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <list>
#include <mutex>
#include "CacheCore.h"
#include "ReadScope.h"

namespace luxir {
namespace cache { struct PinLedger; }

// Lazily created cached ledgers shared by a scope's callers and its rounds.
struct ReadScope::Impl {
  struct Entry {
    std::shared_ptr<cache::CacheCore> core;
    std::shared_ptr<cache::Ledger> ledger;
    cache::PinLedger* pin = nullptr; // Borrowed hot fields, retained by ledger; null for other engines.
    Entry(std::shared_ptr<cache::CacheCore> core, ReadRole role, const std::shared_ptr<PinAccount>& account);
    ~Entry() { core->release(*ledger); }
  };
  ReadRole role;
  std::shared_ptr<PinAccount> account;
private:
  std::atomic<Entry*> first = nullptr;  // The usual single-engine lookup needs no lock or reference increment.
  std::mutex mutex;
  std::list<Entry> engines;  // Stable entries survive concurrent insertion of another engine.
public:
  Impl(ReadRole role, std::shared_ptr<PinAccount> account) : role(role), account(std::move(account)) {}
  Entry& get(const std::shared_ptr<cache::CacheCore>& core) {
    if (auto entry = first.load(std::memory_order_acquire); entry && entry->core == core) return *entry;
    std::lock_guard lock(mutex);
    for (auto& entry : engines) if (entry.core == core) return entry;
    auto& entry = engines.emplace_back(core, role, account);
    if (!first.load(std::memory_order_relaxed)) first.store(&entry, std::memory_order_release);
    return entry;
  }
  static Impl& ensure(ReadScope& scope) {
    auto result = scope.impl.load(std::memory_order_acquire);
    if (!result) {
      auto fresh = std::make_unique<Impl>(scope.scopeRole, scope.account);
      if (scope.impl.compare_exchange_strong(result, fresh.get(), std::memory_order_acq_rel, std::memory_order_acquire)) {
        result = fresh.release();
      }
    }
    return *result;
  }
};

} // namespace luxir
