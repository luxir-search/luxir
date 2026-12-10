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

  void complete(size_t slot, ReadView view, std::exception_ptr error) noexcept {
    std::lock_guard lock(mutex);
    if (slot >= slots.size() || slots[slot].done) std::terminate();
    slots[slot] = {view, error, true};
    ++settled;
    changed.notify_all();
  }
};

Round::Round(std::shared_ptr<CacheCore> core, std::shared_ptr<Ledger> parent,
             ReadRole role, std::shared_ptr<PinAccount> account, ReadContextPtr context)
    : core(std::move(core)), parent(std::move(parent)), results(std::make_shared<Results>()),
      context(std::move(context)) {
  if (!this->core || !this->parent) throw std::invalid_argument("round needs an engine and parent ledger");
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
  core->submit(*ledger, required, advisory, std::move(completion), context);
}

void Round::wait() noexcept {
  assert(phase != Phase::BUILDING);
  if (phase != Phase::SUBMITTED) return;
  std::unique_lock lock(results->mutex);
  do results->changed.wait(lock, [&] { return results->settled == results->slots.size(); });
  while (reread(lock));
  phase = Phase::SETTLED;
}

// A slot that joined a fill whose source gave up on another reader's expired context failed for that
// reader, not this one: while this round's own context holds, read such slots again in a new fill.
bool Round::reread(std::unique_lock<std::mutex>& lock) noexcept {
  if (context && context->expired()) return false;
  try {
    std::vector<size_t> slots;
    for (size_t i = 0; i < results->slots.size(); ++i) {
      auto& error = results->slots[i].error;
      if (!error) continue;
      try { std::rethrow_exception(error); }
      catch (const ReadAbandonedError&) { slots.push_back(i); }
      catch (...) {}
    }
    if (slots.empty()) return false;
    std::vector<CacheRead> again;
    again.reserve(slots.size());
    for (auto slot : slots) again.push_back(required[slot]);
    CacheDone done = [results = results, slots](size_t slot, ReadView view, std::exception_ptr error) noexcept {
      results->complete(slots[slot], view, error);
    };
    for (auto slot : slots) results->slots[slot] = {};
    results->settled -= slots.size();
    lock.unlock();  // The core may complete inline.
    core->submit(*ledger, again, {}, std::move(done), context);
    lock.lock();
    return true;
  } catch (...) {
    return false;  // Allocation failed before any slot was reset: the abandoned errors stand.
  }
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
