// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheEngine.h"
#include <utility>

namespace luxir::cache {
namespace {
uint64_t steadyNs() noexcept {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
}

HeadroomTicket::HeadroomTicket(HeadroomTicket&& other) noexcept
    : engine(std::exchange(other.engine, nullptr)) {
  if (engine) { generation = other.generation; stripe = other.stripe; }
}
HeadroomTicket& HeadroomTicket::operator=(HeadroomTicket&& other) noexcept {
  if (this != &other) {
    reset();
    engine = std::exchange(other.engine, nullptr);
    if (engine) { generation = other.generation; stripe = other.stripe; }
  }
  return *this;
}
void HeadroomTicket::resetActive() noexcept {
  if (auto* held = std::exchange(engine, nullptr)) held->leaveHeadroom(generation, stripe);
}
void HeadroomTicket::absorb(HeadroomTicket& other) noexcept {
  if (!other.engine) return;
  assert(!engine || engine == other.engine);
  if (!engine) { *this = std::move(other); return; }
  if (other.generation < generation) {
    std::swap(generation, other.generation);
    std::swap(stripe, other.stripe);
  }
  other.reset();
}

// Increment before validation; switch/epoch advance before scanning. In the single SC order a
// successful entrant is counted, or its final decrement precedes the scan. An increment missed by
// the scan fails validation before borrowing bytes. Full generations prevent a two-bank ABA.
bool Engine::enterHeadroom(HeadroomTicket& ticket) {
  assert(!ticket.active());
  for (;;) {
    uint64_t gate = headroomGate.load();
    if (gate & 1) return false;
    uint32_t home = threadShard();
    hook(HookPoint::HEADROOM_ENTER);
    uint64_t generation = gate >> 1;
    headroomCounts[generation & 1][home].count.fetch_add(1);
    // Roll back even a throwing hook; publication happens only after successful validation.
    HeadroomTicket candidate;
    candidate.engine = this;
    candidate.generation = generation;
    candidate.stripe = home;
    hook(HookPoint::HEADROOM_VALIDATE);
    if (headroomGate.load() != gate) continue;
    ticket = std::move(candidate);
    return true;
  }
}

void Engine::leaveHeadroom(uint64_t generation, uint32_t home) noexcept {
  auto previous = headroomCounts[generation & 1][home].count.fetch_sub(1);
  assert(previous);
  (void)previous;
  // The common exit has one counter RMW and one plain atomic load, without a global-line write.
  if (headroomWaiting.load(std::memory_order_seq_cst)) {
    kick.fetch_add(1);
    kick.notify_one();
  }
}

uint64_t Engine::headroomCount(uint32_t bank) const noexcept {
  uint64_t count = 0;
  for (const auto& stripe : headroomCounts[bank]) count += stripe.count.load();
  return count;
}

void Engine::switchHeadroom(HeadroomSwitch reason) noexcept {
  if (!opts.evict || !opts.headroom) return;
  uint64_t gate = headroomGate.load();
  if (gate & 1) return;
  uint64_t started = steadyNs(); // The coordinator can finish the drain as soon as the gate changes.
  while (!(gate & 1)) {
    if (!headroomGate.compare_exchange_weak(gate, gate | 1)) continue;
    switchedWhy.store(reason, std::memory_order_relaxed);
    switchedAt.store(started, std::memory_order_release);
    kick.fetch_add(1);
    kick.notify_one();
    return;
  }
}

bool Engine::finishDrain() noexcept {
  if (headroomDrained.load(std::memory_order_acquire)) return true;
  if (!(headroomGate.load() & 1)) return false;
  if (!drainHookSeen) { drainHookSeen = true; hook(HookPoint::HEADROOM_SWITCH); }
  if (headroomCount(0) || headroomCount(1)) return false;
  drainedAt.store(steadyNs(), std::memory_order_relaxed);
  headroomDrained.store(true, std::memory_order_release);
  wakeCoordinator(); // Foreground completion invalidates a background count predicate.
  return true;
}

void Engine::progressGrace() noexcept {
  if (headroomGate.load() & 1) {
    if (finishDrain()) { gracePending = 0; graceDone = UINT64_MAX; }
    return;
  }
  if (gracePending) {
    if (headroomCount((uint32_t)((gracePending - 1) & 1))) return;
    graceDone = gracePending;
    gracePending = 0;
    wakeCoordinator();
  }
  bool pending = false;
  for (FileImpl* file = closedHead; file; file = file->closeNext) {
    if (file->closing.load() && file->closeEpoch > graceDone) { pending = true; break; }
  }
  if (!pending) return;
  uint64_t gate = headroomGate.load();
  if (gate & 1) return;
  // Every close already in the batch precedes this CAS; new closes hold reclaimMu and wait.
  if (gate > UINT64_MAX - 2) std::terminate();
  if (!headroomGate.compare_exchange_strong(gate, gate + 2)) return;
  gracePending = (gate >> 1) + 1;
  wakeCoordinator(); // A bank now denotes a different full generation.
  hook(HookPoint::HEADROOM_GRACE);
  if (!headroomCount((uint32_t)((gracePending - 1) & 1))) {
    graceDone = gracePending;
    gracePending = 0;
    wakeCoordinator();
  }
}

// Only headroom protection allocates this control block. The aliased pointer still names the
// declared parent; previous retains that parent's ownership without changing joined-parent rules.
struct Protection {
  HeadroomTicket ticket;
  std::shared_ptr<LedgerImpl> previous; // Retains the declared parent behind the aliasing ownership slot.
  void operator()(LedgerImpl*) noexcept { ticket.reset(); previous.reset(); }
};

template <class T> struct ProtectionAllocator {
  using value_type = T;
  Engine* engine; // The containing live ledger outlasts control-block deallocation and its budget return.
  explicit ProtectionAllocator(Engine* engine) noexcept : engine(engine) {}
  template <class U> ProtectionAllocator(const ProtectionAllocator<U>& other) noexcept : engine(other.engine) {}
  T* allocate(size_t count) {
    if (count > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
    size_t bytes = count * sizeof(T);
    engine->reserveMeta(bytes);
    try { return static_cast<T*>(::operator new(bytes)); }
    catch (...) { engine->budget.releaseMeta(bytes); throw; }
  }
  void deallocate(T* memory, size_t count) noexcept {
    ::operator delete(memory);
    engine->budget.releaseMeta(count * sizeof(T));
  }
  template <class U> bool operator==(const ProtectionAllocator<U>& other) const noexcept { return engine == other.engine; }
};

void Engine::attachTicket(LedgerImpl& ledger, HeadroomTicket& ticket) {
  // Allocation must succeed before moving the enrollment: a failed materialization keeps the
  // facade's ticket and every view it protects. No ticket or allocation on recorded owners.
  std::shared_ptr<LedgerImpl> anchor(nullptr, Protection{}, ProtectionAllocator<LedgerImpl>(this));
  auto* protection = std::get_deleter<Protection>(anchor);
  protection->ticket = std::move(ticket);
  ledger.parent = std::move(anchor);
}

std::shared_ptr<LedgerImpl> Engine::adoptTicket(LedgerImpl& parent, LedgerImpl& round) noexcept {
  auto* donor = std::get_deleter<Protection>(round.parent);
  if (!donor) return {}; // Joined donor ownership is stable; ordinary rounds take no protection lock.
  SpinGuard lock(protectionMu);
  if (auto* held = std::get_deleter<Protection>(parent.parent)) {
    held->ticket.absorb(donor->ticket);
    return {};
  }
  // Retain the donor's original parent until adoption is entirely finished, even if that is the
  // recipient's only shared owner. Transfer the control block without allocating or dropping a count.
  auto keepParent = std::move(donor->previous);
  auto* declaredParent = parent.parent.get();
  donor->previous = std::move(parent.parent);
  hook(HookPoint::TICKET_DETACHED);
  parent.parent = std::shared_ptr<LedgerImpl>(std::move(round.parent), declaredParent);
  return keepParent;
}

} // namespace luxir::cache
