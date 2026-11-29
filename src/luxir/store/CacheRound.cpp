// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheRound.h"

#include <cassert>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace luxir::cache {

struct Round::Results {
  struct Slot {
    ReadView view;
    std::exception_ptr error;
    bool done = false;
  };
  std::mutex mutex;
  std::condition_variable changed;
  std::vector<Slot> slots;
  size_t settled = 0;
  std::function<void()> ready;  // Optional storage completion for the legacy asynchronous bridge.

  void complete(size_t slot, ReadView view, std::exception_ptr error) noexcept {
    std::function<void()> call;
    {
      std::lock_guard lock(mutex);
      if (slot >= slots.size() || slots[slot].done) std::terminate();
      slots[slot] = {view, error, true};
      if (++settled == slots.size()) call = std::move(ready);
      changed.notify_all();
    }
    if (call) call();
  }
};

Round::Round(std::shared_ptr<CacheCore> core, std::shared_ptr<Ledger> parent,
             ReadRole role, std::shared_ptr<PinAccount> account, std::function<void()> settled)
    : core(std::move(core)), parent(std::move(parent)), results(std::make_shared<Results>()) {
  if (!this->core || !this->parent) throw std::invalid_argument("round needs an engine and parent ledger");
  results->ready = std::move(settled);
  completion = [results = results](size_t slot, ReadView view, std::exception_ptr error) noexcept {
    results->complete(slot, view, error);
  };
  ledger = this->core->createLedger(role, std::move(account), this->parent);
}

Round::~Round() noexcept {
  if (phase == Phase::SUBMITTED) wait();
  if (phase != Phase::ADOPTED) core->release(*ledger);
}

size_t Round::require(CacheRead read) {
  if (phase != Phase::BUILDING) throw std::logic_error("require after round submission");
  results->slots.emplace_back();
  try { required.push_back(std::move(read)); }
  catch (...) { results->slots.pop_back(); throw; }
  return required.size() - 1;
}

void Round::advise(CacheRead read) {
  if (phase != Phase::BUILDING) throw std::logic_error("advise after round submission");
  advisory.push_back(std::move(read));
}

void Round::submit() noexcept {
  assert(phase == Phase::BUILDING);
  phase = Phase::SUBMITTED;
  core->submit(*ledger, required, advisory, std::move(completion));
  if (required.empty() && results->ready) {
    auto ready = std::move(results->ready);
    ready();
  }
}

void Round::wait() noexcept {
  assert(phase != Phase::BUILDING);
  if (phase != Phase::SUBMITTED) return;
  std::unique_lock lock(results->mutex);
  results->changed.wait(lock, [&] { return results->settled == results->slots.size(); });
  phase = Phase::SETTLED;
}

void Round::checkSettled() const {
  if (phase != Phase::SETTLED && phase != Phase::ADOPTED) throw std::logic_error("round is not settled");
}

bool Round::ok(size_t slot) const {
  checkSettled();
  return !results->slots.at(slot).error;
}

ReadView Round::view(size_t slot) const {
  if (!ok(slot)) throw std::logic_error("failed round slot has no view");
  return results->slots.at(slot).view;
}

std::exception_ptr Round::error(size_t slot) const {
  if (ok(slot)) throw std::logic_error("successful round slot has no error");
  return results->slots.at(slot).error;
}

void Round::adopt() noexcept {
  assert(phase == Phase::SETTLED);
  core->adopt(*parent, *ledger);
  phase = Phase::ADOPTED;
}

} // namespace luxir::cache
