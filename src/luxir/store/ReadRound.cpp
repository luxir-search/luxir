// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadRound.h"
#include "ReadScopeAccess.h"
#include "CacheRound.h"
#include "InputFile.h"
#include "ReadScopeBinding.h"
#include "StorageReadError.h"
#include <cassert>
#include <vector>

namespace luxir {

struct ReadRound::Impl {
  enum class Phase { BUILDING, SUBMITTED, SETTLED, ADOPTED, DISCARDED };
  struct Group {
    cache::ScopeOwner* owner;
    std::unique_ptr<cache::Round> round;
    std::vector<cache::CacheRead> advice; // Advisory-only groups do not materialize a headroom ledger.
  };
  struct Slot {
    cache::Round* round = nullptr;
    size_t index = 0;
    ReadView direct;
  };
  ReadScope& scope;
  Phase phase = Phase::BUILDING;
  bool captured = false;  // A captured null caller also survives changes to the ambient frame.
  RequestControl* caller = nullptr;
  RequestControl::StopReason interrupted = RequestControl::StopReason::NONE;
  std::vector<Group> groups;
  std::vector<Slot> slots;
  std::vector<ReadRange> directAdvice;  // Borrows files through submission, like direct required views.
  uint64_t cachedRanges = 0;  // Required slots handed to a cache, for the scope's ReadCounts.
  uint64_t cachedBytes = 0;
  explicit Impl(ReadScope& scope) : scope(scope) {}
  void building() const {
    if (phase != Phase::BUILDING) throw std::logic_error("round already submitted");
  }
  const Slot& settled(size_t slot) const {
    if (phase != Phase::SETTLED && phase != Phase::ADOPTED) throw std::logic_error("round is not settled");
    return slots.at(slot);
  }
  void captureCaller() noexcept {
    if (!captured) {
      caller = currentReadFrame.caller;
      captured = true;
    }
  }
  Group& group(InputFile& file) {
    for (auto& group : groups) if (group.owner->core == file.imageCore) return group;
    auto& owner = ReadScopeAccess::owner(scope, file);
    groups.push_back({&owner, {}, {}});
    return groups.back();
  }
  cache::Round& required(InputFile& file) {
    auto& batch = group(file);
    if (!batch.round) {
      auto& owner = *batch.owner;
      batch.round = std::make_unique<cache::Round>(owner.core, owner.getLedger(scope.scopeRole, scope.account),
                                                   scope.scopeRole, scope.account, caller, scope.readContext);
    }
    return *batch.round;
  }
};

ReadRound::ReadRound(ReadScope& scope) : impl(std::make_unique<Impl>(scope)) {}
ReadRound::~ReadRound() noexcept = default;

size_t ReadRound::require(ReadRange range) try {
  impl->building();
  auto& file = range.file();
  auto extent = range.extent();
  Impl::Slot slot;
  if (extent.length()) {
    if (file.directImage) slot.direct = file.directView(extent.offset(), extent.length());
    else {
      impl->captureCaller();
      file.checkRead(extent, range.kind());
      slot.round = &impl->required(file);
    }
  }
  impl->slots.push_back(slot);
  if (slot.round) {
    try { impl->slots.back().index = slot.round->require({file.imageState, extent, range.kind(), range.onePass()}); }
    catch (...) { impl->slots.pop_back(); throw; }
    impl->cachedRanges++;
    impl->cachedBytes += extent.length();
  }
  return impl->slots.size() - 1;
} catch (...) { rethrowStorageReadError(); }

void ReadRound::advise(ReadRange range) {
  impl->building();
  auto& file = range.file();
  if (!range.extent().length()) return;
  // Operation scopes opened under a request charge that request's budget.
  auto* budget = impl->scope.adviceBudget;
  if (!budget) {
    if (auto* ambient = currentReadScope()) budget = ambient->adviceBudget;
  }
  if (budget && !budget->take(range.extent().length())) return;  // Over the cap: read on demand.
  if (file.directImage) {
    try { impl->directAdvice.push_back(range); }
    catch (...) { /* Advice is optional, including its plan allocation. */ }
    return;
  }
  impl->captureCaller();
  file.checkRead(range.extent(), range.kind());
  try { impl->group(file).advice.push_back({file.imageState, range.extent(), range.kind(), range.onePass()}); }
  catch (...) { /* Advisory admission, including ledger allocation, never fails demand. */ }
}

void ReadRound::submit() noexcept {
  assert(impl->phase == Impl::Phase::BUILDING);
  impl->phase = Impl::Phase::SUBMITTED;
  auto stopped = [&] {
    if (!impl->caller) return false;
    impl->interrupted = impl->caller->observe();
    if (impl->interrupted == RequestControl::StopReason::NONE) return false;
    discard();
    return true;
  };
  if (!impl->directAdvice.empty() && stopped()) return;
  for (auto range : impl->directAdvice) {
    try { range.file().adviseDirect(range.extent()); }
    catch (...) { /* A failed hint never fails the round. */ }
  }
  for (auto& group : impl->groups) {
    if (group.round) {
      for (auto& advice : group.advice) {
        try { group.round->advise(std::move(advice)); }
        catch (...) { /* An advisory slot never fails required submission. */ }
      }
      group.round->submit();
    } else {
      auto& owner = *group.owner;
      owner.advise(group.advice, impl->caller, impl->scope.readContext);
    }
    if (stopped()) return;
  }
  // A round discarded for a stopped request returned above and is not counted.
  if (impl->cachedRanges && impl->scope.counts) impl->scope.counts->count(impl->cachedRanges, impl->cachedBytes);
}

void ReadRound::discard() noexcept {
  if (impl->phase == Impl::Phase::ADOPTED) return;
  impl->phase = Impl::Phase::DISCARDED;
  impl->groups.clear();
  impl->slots.clear();
  impl->directAdvice.clear();
}

void ReadRound::wait() try {
  if (impl->interrupted != RequestControl::StopReason::NONE) throw RequestInterrupted(impl->interrupted);
  assert(impl->phase != Impl::Phase::BUILDING);
  if (impl->phase != Impl::Phase::SUBMITTED) return;
  if (impl->groups.size() > 1) {
    for (const auto& slot : impl->slots) if (slot.round) slot.round->finish(slot.index);
    for (auto& group : impl->groups) if (group.round) group.round->wait();
    if (impl->caller) impl->caller->check();
  } else if (!impl->groups.empty() && impl->groups.front().round) {
    // The only cached round checks before settling.
    impl->groups.front().round->wait();
  } else if (impl->caller) {
    impl->caller->check();
  }
  impl->phase = Impl::Phase::SETTLED;
} catch (const RequestInterrupted& stop) {
  impl->interrupted = stop.reason;
  discard();
  throw;
}

bool ReadRound::ok(size_t slot) const {
  auto& result = impl->settled(slot);
  return !result.round || result.round->ok(result.index);
}
ReadView ReadRound::view(size_t slot) const try {
  auto& result = impl->settled(slot);
  return result.round ? result.round->view(result.index) : result.direct;
} catch (...) { rethrowStorageReadError(); }
std::exception_ptr ReadRound::error(size_t slot) const {
  auto& result = impl->settled(slot);
  if (!result.round) throw std::logic_error("successful round slot has no error");
  return storageReadError(result.round->error(result.index));
}
void ReadRound::adopt() noexcept {
  assert(impl->phase == Impl::Phase::SETTLED);
  for (auto& group : impl->groups) if (group.round) group.round->adopt();
  impl->phase = Impl::Phase::ADOPTED;
}

} // namespace luxir
