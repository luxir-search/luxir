// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheRound.h"

#include <cassert>
#include <stdexcept>
#include <utility>

namespace luxir::cache {

Round::Round(std::shared_ptr<CacheCore> core, std::shared_ptr<Ledger> parent,
             ReadRole role, std::shared_ptr<PinAccount> account, RequestControl* caller, ReadContextPtr context)
    : core(std::move(core)), parent(std::move(parent)), caller(caller), context(std::move(context)) {
  if (!this->core || !this->parent) throw std::invalid_argument("round needs an engine and parent ledger");
  ledger = this->core->createLedger(role, std::move(account), this->parent);
}

Round::~Round() noexcept { discard(); }

void Round::discard() noexcept {
  if (phase == Phase::DISCARDED) return;
  bool adopted = phase == Phase::ADOPTED;
  phase = Phase::DISCARDED;
  if (pending) pending->dropPending();
  if (!adopted) core->release(*ledger);
  pending.reset();
  required.clear();
  advisory.clear();
  ledger.reset();
  parent.reset();
}

size_t Round::require(CacheRead read) {
  if (phase != Phase::BUILDING) throw std::logic_error("require after round submission");
  results.emplace_back();
  try { required.push_back(std::move(read)); }
  catch (...) { results.pop_back(); throw; }
  return required.size() - 1;
}

void Round::advise(CacheRead read) {
  if (phase != Phase::BUILDING) throw std::logic_error("advise after round submission");
  advisory.push_back(std::move(read));
}

void Round::submit() noexcept {
  assert(phase == Phase::BUILDING);
  phase = Phase::SUBMITTED;
  auto submitted = core->submit(*ledger, required, advisory, results, caller, context);
  pending = std::move(submitted.pending);
  if (submitted.interruption != RequestControl::StopReason::NONE) {
    assert(caller && caller->latchedReason() == submitted.interruption);
    interrupt(submitted.interruption);
    return;
  }
  if (submitted.error) {
    for (auto& slot : results) slot.error = submitted.error;
  }
}

void Round::interrupt(RequestControl::StopReason reason) noexcept {
  interrupted = reason;
  discard();
}

void Round::finish(size_t slot) try {
  if (interrupted != RequestControl::StopReason::NONE) throw RequestInterrupted(interrupted);
  if (!pending) return;
  assert(phase == Phase::SUBMITTED && slot == nextSlot);
  pending->finish(slot, results[slot], caller);
  reread(slot);
  if (++nextSlot == results.size()) pending.reset();
} catch (const RequestInterrupted& stop) {
  interrupt(stop.reason);
  throw;
}

void Round::wait() try {
  if (interrupted != RequestControl::StopReason::NONE) throw RequestInterrupted(interrupted);
  assert(phase != Phase::BUILDING);
  if (phase != Phase::SUBMITTED) return;
  while (pending) finish(nextSlot);
  if (caller) caller->check();
  phase = Phase::SETTLED;
} catch (const RequestInterrupted& stop) {
  interrupt(stop.reason);
  throw;
}

// A slot that joined a fill whose source gave up on another reader's expired context failed for that
// reader, not this one: while this round's own context holds, read it again in a new fill. A fill this
// round starts carries its own context, so this ends once that expires.
void Round::reread(size_t slot) {
  auto& result = results[slot];
  while (result.error && !(context && context->expired())) {
    try { std::rethrow_exception(result.error); }
    catch (const ReadAbandonedError&) {}
    catch (...) { return; }
    result = {};
    auto again = core->submit(*ledger, {&required[slot], 1}, {}, {&result, 1}, caller, context);
    if (again.interruption != RequestControl::StopReason::NONE) throw RequestInterrupted(again.interruption);
    if (again.error) result.error = again.error;
    else if (again.pending) again.pending->finish(0, result, caller);
  }
}

void Round::checkSettled() const {
  if (phase != Phase::SETTLED && phase != Phase::ADOPTED) throw std::logic_error("round is not settled");
}

bool Round::ok(size_t slot) const {
  checkSettled();
  return !results.at(slot).error;
}

ReadView Round::view(size_t slot) const {
  if (!ok(slot)) throw std::logic_error("failed round slot has no view");
  return results.at(slot).view;
}

std::exception_ptr Round::error(size_t slot) const {
  if (ok(slot)) throw std::logic_error("successful round slot has no error");
  return results.at(slot).error;
}

void Round::adopt() noexcept {
  if (phase != Phase::SETTLED) std::terminate();
  core->adopt(*parent, *ledger);
  phase = Phase::ADOPTED;
}

} // namespace luxir::cache
