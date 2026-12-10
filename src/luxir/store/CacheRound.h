// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <mutex>
#include <vector>
#include "CacheCore.h"

namespace luxir::cache {

// One engine's frontier; the public ReadRound will group these across engines.
class Round {
  enum class Phase { BUILDING, SUBMITTED, SETTLED, ADOPTED };
  struct Results;
  std::shared_ptr<CacheCore> core;
  std::shared_ptr<Ledger> parent;
  std::shared_ptr<Ledger> ledger;
  std::shared_ptr<Results> results;
  CacheDone completion;  // Prepared before issue so submit cannot fail constructing its callback.
  ReadContextPtr context;
  std::vector<CacheRead> required;
  std::vector<CacheRead> advisory;
  Phase phase = Phase::BUILDING;
  void checkSettled() const;
  bool reread(std::unique_lock<std::mutex>& lock) noexcept;
public:
  Round(std::shared_ptr<CacheCore> core, std::shared_ptr<Ledger> parent,
        ReadRole role, std::shared_ptr<PinAccount> account, ReadContextPtr context = {});
  ~Round() noexcept;
  Round(const Round&) = delete;
  Round& operator=(const Round&) = delete;
  Round(Round&&) = delete;
  Round& operator=(Round&&) = delete;
  size_t require(CacheRead read);
  void advise(CacheRead read);
  void submit() noexcept;
  void wait() noexcept;
  bool ok(size_t slot) const;
  ReadView view(size_t slot) const;
  std::exception_ptr error(size_t slot) const;
  void adopt() noexcept;
};

} // namespace luxir::cache
