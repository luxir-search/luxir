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
  Entry first; // The usual single engine needs neither a list allocation nor a mutex.
private:
  std::mutex mutex;
  std::list<Entry> engines; // Other engines have stable entries through concurrent insertion.
  static Impl* creating() noexcept { return reinterpret_cast<Impl*>(1); } // No duplicate ledgers during first construction.
  static Impl* waiting() noexcept { return reinterpret_cast<Impl*>(2); } // Notify only when a contender marked initialization.
  static Impl& create(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core);
  Entry& other(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core);
public:
  Impl(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core)
      : first(core, scope.scopeRole, scope.account) {}
  Entry& get(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core) {
    if (first.core == core) return first;
    return other(scope, core);
  }
  static Impl& ensure(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core) {
    auto result = scope.impl.load(std::memory_order_acquire);
    if ((uintptr_t)result > 2) return *result;
    return create(scope, core);
  }
};

} // namespace luxir
