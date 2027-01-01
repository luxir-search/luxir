// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheEngine.h"
#include "luxir/store/ReadScopeBinding.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <functional>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>

// Rounds: claiming missing chunks, the source reads that fill them, and the settling of required slots.
//
// A chunk leaves ABSENT only under its file's loadMu, together with the fetch that will fill it, so an
// ask that meets a LOADING chunk always finds that fetch and waits on it: one read per chunk however
// many asks want it. A required slot keeps a pending record in its round's ledger from before it looks
// at any state, so chunks it saw resident, and chunks its fetches publish, stay until it settles.

namespace luxir::cache {

struct Engine::Plan {
  Fetch* head = nullptr;  // Private queue of claimed work, spliced into the file queue under loadMu.
  Fetch* tail = nullptr;  // Can still grow until the plan is queued.
  uint64_t loading = 0;   // What its fetches claimed: loading, but not issued until the plan is queued.
};

struct LoadSubmission final : CacheSubmission {
  LedgerImpl& ledger;  // Borrowed from the owner through finish or discard.
  uint64_t metaBytes;  // Storage for this object and its demand array.
  size_t base;         // The first slot with a demand: every slot before it settled before this existed.
  size_t pending = 0;  // Slots with dependencies that have yet to finish.
  std::vector<Demand> demands;  // Slots from base on. Fixed at construction: live demand storage never moves.
  ReadContextPtr context;       // For the slots that overflow.

  LoadSubmission(LedgerImpl& ledger, uint64_t metaBytes, size_t base, size_t slots, ReadContextPtr context)
      : ledger(ledger), metaBytes(metaBytes), base(base), demands(slots - base), context(std::move(context)) {}

  Demand& demandOf(size_t slot) noexcept { return demands[slot - base]; }

  void finish(size_t slot, CacheResult& result, RequestControl* caller) override {
    if (slot < base) return;
    Demand& demand = demandOf(slot);
    if (demand.dependencies().empty() && !demand.pastCache) return;
    // Keep a planning error first, then the first failing dependency in extent order.
    for (const auto& dependency : demand.dependencies()) {
      auto error = dependency->wait(caller);
      if (!demand.error) demand.error = std::move(error);
    }
    if (caller) caller->check();
    if (!ledger.engine->settle(ledger, demand, result, caller, context)) caller->check();
    demand.clearDependencies();
    demand.handle.reset();
    --pending;
  }

  void dropPrepared() noexcept {
    if (!ledger.unrecorded) {
      SpinGuard lock(ledger.pin.group->mu);
      for (auto& demand : demands) if (demand.node) ledger.engine->dropPending(ledger, demand);
    }
    pending = 0;
  }

  void dropPending() noexcept override {
    if (pending) dropPrepared();
  }

  void discard() noexcept override {
    dropPending();
    LedgerImpl& owner = ledger;
    Engine& engine = *owner.engine;
    uint64_t bytes = metaBytes;
    delete this;
    engine.budget.releaseMeta(bytes);
#ifndef NDEBUG
    owner.liveSubmissions.fetch_sub(1, std::memory_order_relaxed);
#endif
  }
};

Failure classify(const std::exception_ptr& error) noexcept {
  try {
    std::rethrow_exception(error);
  } catch (const ReadExpiredError&) {
    return Failure::EXPIRED;
  } catch (const std::system_error& e) {
    return e.code() == std::errc::resource_unavailable_try_again ? Failure::TRANSIENT : Failure::OTHER;
  } catch (...) {
    return Failure::OTHER;
  }
}

namespace {

// Allowance for the fetch and its active map entry. The outcome allocation is charged separately
// at its exact size. Include its estimated size when sizing a reclaim pass.
constexpr uint64_t kFetchBytes = sizeof(Fetch) + 64;
constexpr uint64_t kOutcomeEstimate = sizeof(FetchOutcome) + 4 * sizeof(void*);

uint64_t fetchBytes(const FileImpl& file, const Fetch& fetch) noexcept {
  uint64_t offset = (uint64_t)fetch.first << file.pin.shift;
  return std::min((uint64_t)fetch.count << file.pin.shift, file.pin.size - offset);
}

// The inline completion for this file lets its outer issuer continue the loop.
thread_local FileImpl* pumpingFile = nullptr;

} // namespace

void Engine::waitFreeing(const uint64_t* states, uint32_t chunk) noexcept {
  stateWaiters.fetch_add(1);
  for (;;) {
    uint32_t seen = freeSeq.load();
    if (stateAt(states, chunk) != FREEING) break;
    freeSeq.wait(seen);
  }
  stateWaiters.fetch_sub(1);
}

void Engine::wakeFreeing() noexcept {
  if (stateWaiters.load() > 0) {
    freeSeq.fetch_add(1);
    freeSeq.notify_all();
  }
}

// What the demand's own request holds. Under the group's lock.
static uint64_t ownPinnedLocked(const Demand& demand) noexcept { return demand.group ? demand.group->charged : 0; }

template <class Lock>
bool Engine::reclaimDemand(Demand& demand, uint64_t needed, uint64_t target, bool handOff, Refusal refusal,
                           uint64_t ownLoading, Lock& lock, RequestControl* caller) noexcept {
  uint64_t own = 0;
  if constexpr (std::is_same_v<Lock, std::unique_lock<SpinLock>>) {
    own = ownPinnedLocked(demand);  // The lock held here is the group's.
    lock.unlock();
  } else {
    lock.unlock();
    if (demand.group) {
      SpinGuard guard(demand.group->mu);
      own = ownPinnedLocked(demand);
    }
  }
  demand.admission.passes = !demand.mustWait && overflow.enabled() ? demand.passes : 0;
  bool again = admit(demand.admission, needed, target, handOff, refusal, own, ownLoading, caller);
  lock.lock();
  return again;
}

// All dependencies are ready. Only the owner may settle its pending record.
bool Engine::settle(LedgerImpl& ledger, Demand& demand, CacheResult& result, RequestControl* caller,
                    const ReadContextPtr& context) noexcept {
  if (demand.pastCache) return serveOverflow(ledger, demand, result, caller, context);
  std::exception_ptr error = std::move(demand.error);
  if (demand.node) {
    FileImpl& file = *demand.file;
    std::unique_lock lock(ledger.pin.group->mu);
    ChunkRange range = {demand.first, demand.last, CoverIndex::key(file.pin.id, demand.first)};
    // Keep the pending record and both promises through reclaim. The record protects the loaded
    // bytes, and the index may have moved or gained coverage while the group lock was dropped.
    while (!error) {
      auto* slot = ledger.pin.index.probe(range.key);
      if ((slot->key() == range.key && slot->last() >= range.last) ||
          (ledger.pin.parentIndex && ledger.pin.parentIndex->covers(range.key, range.last))) break;
      if (!file.pin.residentOrRescue(range.first, range.last)) {
        error = std::make_exception_ptr(std::logic_error("cache: loaded coverage is not resident"));
        break;
      }
      try {
        // The same step that ends a pin of resident bytes: charge, then publish or fold.
        bool kept = commitRecord(ledger.pin, file.pin, demand.node, demand.rec, range, slot);
        ledger.pin.index.unpromise(1);
        if (demand.promised) {
          if (kept) ++ledger.pin.promises;
          else ledger.pin.parentIndex->unpromise(1);
        }
        demand.node = nullptr;
        break;
      } catch (const MetaFull& full) {
        bool again = reclaimDemand(demand, full.bytes, full.bytes, false, Refusal::UNKNOWN, 0, lock, caller);
        // A wait the request's deadline or cancellation ended is an interruption, not a full cache.
        if (caller && caller->observe() != RequestControl::StopReason::NONE) return false;
        if (again) continue;
        if (!demand.mustWait && demand.admission.passes) {
          // Its protection stays meanwhile: without scratch space it goes on waiting for room here.
          lock.unlock();
          demand.pastCache = true;
          bool waits = true;
          try {
            waits = !startOverflow(ledger, {&demand, 1}, true, caller, context).empty();
          } catch (...) {
            demand.error = std::current_exception();
            waits = false;
          }
          lock.lock();
          if (!waits) break;
          demand.mustWait = true;
          demand.admission = {};
          continue;
        }
        try {
          throwFull(full.bytes, demand.admission);
        } catch (...) {
          error = std::current_exception();
        }
      } catch (...) {
        error = std::current_exception();
      }
    }
    if (demand.node) dropPending(ledger, demand);
  }
  if (demand.pastCache || (!demand.mustWait && refusedForRoom(error))) {
    return serveOverflow(ledger, demand, result, caller, context);
  }
  if (!error && demand.length && ledger.unrecorded &&
      !demand.file->pin.rangeResident(demand.first, demand.last)) {
    error = std::make_exception_ptr(std::logic_error("cache: loaded headroom coverage is not resident"));
  }
  if (error) result.error = std::move(error);
  else if (demand.length) result.view = ReadView(demand.file->pin.base + demand.offset, (size_t)demand.length);
  return true;
}

// Walks one ask's chunks under the file's loadMu and makes every missing one somebody's to load.
// A required ask (demand set) waits on each fetch it needs; an advisory one only starts what fits.
// Throws to fail a required ask; whatever was claimed before still loads.
void Engine::planAsk(FileImpl& file, std::unique_lock<std::mutex>& lock, Plan& plan, uint32_t first, uint32_t last,
                     Demand* demand, bool metadata, bool onePass, const ReadContextPtr& context,
                     const std::shared_ptr<FileState>& handle, RequestControl* caller) {
  // What the ask brings to a fetch it starts, grows or joins: ops the fetch has yet to issue say so.
  // The first demand to reach advice that has issued no op takes it over, context included; an op in
  // flight keeps the context it was issued with alive.
  // A queued fetch moves to its new place in the file's queue, before its old context can go.
  // A demand that joins an op issued as advice asks the source to serve that op as required: the source
  // may hold it queued behind other advice.
  auto serve = [&](Fetch& fetch, bool started) noexcept {
    bool takeOver = started || (demand && fetch.advisory && !fetch.issued);
    if (demand && fetch.advisory && fetch.adviceOp) {
      uint64_t offset = ((uint64_t)fetch.first << shift) + fetch.done;
      ReadOp op = {offset, fetch.issued, file.pin.base + offset, false, fetch.metadata || metadata, fetch.context.get()};
      file.source->promote(op);
    }
    if (demand) fetch.advisory = false;
    if (metadata) fetch.metadata = true;
    if (started) fetch.onePass = onePass;
    else if (!onePass) fetch.onePass = false;  // Shared with an ordinary read: kept like one.
    file.queue.reclass(&fetch, readClass(fetch.advisory, fetch.metadata), takeOver ? context.get() : fetch.context.get());
    if (takeOver) fetch.context = context;
  };
  const uint64_t fetchMetaBytes = kFetchBytes + file.queuedBytes;
  const uint64_t estimatedFetchBytes = fetchMetaBytes + kOutcomeEstimate;
  // Credit a pass hands this ask lasts until its next reservation, and goes back on every way out.
  struct CreditHold {
    Engine& engine;
    Demand* demand;
    ~CreditHold() { if (demand) engine.dropCredit(demand->admission); }
  } creditHold{*this, demand};
  auto retry = [&](uint64_t needed, uint64_t target, bool handOff, Refusal refusal) {
    bool again = reclaimDemand(*demand, needed, target, handOff, refusal, plan.loading, lock, caller);
    if (caller) caller->check();
    if (!again) throwFull(needed, demand->admission);
  };
  auto retryRun = [&](uint64_t needed, uint32_t c, uint32_t end, bool extend, Refusal refusal) {
    // Include the full remaining span: the pass can select protected pages or discard stale ones.
    uint64_t target = file.pin.chargeFor(c, last + 1);
    uint64_t remaining = (uint64_t)last + 1 - end;
    uint64_t fetches = (!extend) + (remaining + file.readChunks - 1) / file.readChunks;
    uint64_t fetchCharges;
    if (__builtin_mul_overflow(fetches, estimatedFetchBytes, &fetchCharges) ||
        __builtin_add_overflow(target, fetchCharges, &target)) target = UINT64_MAX;
    retry(needed, target, true, refusal);
  };
  auto needsDependency = [&](const Fetch* fetch) {
    return demand && (!fetch || demand->dependencies().empty() || demand->dependencies().back() != fetch->outcome);
  };
  auto prepareDependency = [&] {
    try {
      demand->reserveDependency(budget);
      return true;
    } catch (const MetaFull& full) {
      // An existing fill can complete while unlocked. Start again at the same chunk.
      retry(full.bytes, full.bytes, false, Refusal::UNKNOWN);
      return false;
    }
  };
  uint64_t* states = file.pin.states;
  for (uint64_t at = first; at <= last;) {
    uint32_t c = (uint32_t)at;
    uint8_t seen = stateAt(states, c);
    if (seen == RESIDENT) {
      if (!onePass) file.pin.makeOrdinary(c, c);
      ++at;
      continue;
    }
    if (caller) caller->check();
    if (seen == RETIRED) {
      // The slot's record is in place, so it may take the chunk back. An advisory ask holds nothing.
      if (!demand) ++at;
      else if (moveState(states, c, RETIRED, RESIDENT)) {
        counters.rescues.fetch_add(1, std::memory_order_relaxed);
        ++at;
      }
      continue;
    }
    if (seen == FREEING) {
      if (!demand) {
        ++at;
        continue;
      }
      lock.unlock();  // Bounded: the coordinator is discarding this chunk and publishes the outcome next.
      waitFreeing(states, c);
      lock.lock();
      continue;
    }
    if (seen == LOADING) {
      Fetch* fetch = file.fetchAt(c);
      if (needsDependency(fetch)) {
        if (!prepareDependency()) continue;
        demand->addDependency(fetch->outcome);
        if (fetch != plan.tail) counters.joins.fetch_add(1, std::memory_order_relaxed);
      }
      serve(*fetch, false);
      at = (uint64_t)fetch->first + fetch->count;
      continue;
    }
    // ABSENT or STALE: missing. An absent chunk stays absent while loadMu is held; a stale one, whose
    // memory is still charged, can at any moment be taken by the coordinator for another discard.
    if (file.expired) {
      if (demand) std::rethrow_exception(file.expired);
      return;
    }
    uint32_t limit = (uint32_t)std::min<uint64_t>(last, at + file.readChunks - 1);
    uint32_t end = c;
    uint64_t need = 0;  // What the run's absent chunks must reserve. Stale ones bring their charge.
    for (; end <= limit; ++end) {
      uint8_t state = stateAt(states, end);
      if (state == ABSENT) need += file.pin.chargeFor(end, end + 1);
      else if (state != STALE) break;
    }
    if (end == c) continue;  // The coordinator took it between the two looks.

    // Grow the plan's last fetch when the run touches it, or lies a small gap of absent chunks past it:
    // within the source's gap, or within the amplification allowed for what the fetch was asked.
    uint32_t runFirst = c;
    bool extend = false;
    if (const Fetch* tail = plan.tail) {
      uint32_t tailEnd = tail->first + tail->count;
      uint32_t merged = end - tail->first;
      if (tailEnd <= c && merged <= file.readChunks) {
        if (tailEnd == c) {
          extend = true;
        } else if (c - tailEnd <= file.gapChunks
                   || (double)merged <= opts.mergeAmplification * (double)(tail->asked + (end - c))) {
          extend = true;
          for (uint32_t gap = tailEnd; gap < c && extend; ++gap) extend = stateAt(states, gap) == ABSENT;
          if (extend) runFirst = tailEnd;
        }
      }
    }
    if (needsDependency(extend ? plan.tail : nullptr) && !prepareDependency()) continue;
    uint64_t gapBytes = runFirst != c ? file.pin.chargeFor(runFirst, c) : 0;
    uint64_t* credit = demand ? &demand->admission.credit : nullptr;
    Refusal refusal = Refusal::CAP;
    auto reserveRun = [&]() noexcept {
      uint64_t bytes = need + gapBytes + (extend ? 0 : fetchMetaBytes);
      // Advice stops short of the background reserve's lower half: the room demands reclaim into.
      if (!demand && advisoryFloor && budget.headroom() < (int64_t)(bytes + advisoryFloor)) return false;
      uint64_t before = credit ? *credit : 0;
      if (!reserve(file, need + gapBytes, credit, &refusal)) return false;
      bool byAccount = false;
      bool reserved = extend || (credit ? budget.tryReserveMeta(fetchMetaBytes, *credit, byAccount)
                                        : budget.tryReserveMeta(fetchMetaBytes));
      if (!reserved) {
        refusal = byAccount ? Refusal::ACCOUNT : Refusal::CAP;
        // As unreserve, except that what the run drew from the credit goes back to the credit.
        uint64_t drawn = credit ? before - *credit : 0;
        if (file.account) file.account->release(need + gapBytes);
        budget.release(need + gapBytes - drawn);
        file.chargedBytes.fetch_sub(need + gapBytes, std::memory_order_relaxed);
        if (credit) *credit = before;
        return false;
      }
      if (demand) admitted(demand->admission);  // Leftover credit is for whoever needs it, the outcome included.
      return true;
    };
    bool reserved = reserveRun();
    if (!reserved && runFirst != c) {  // No room to read through the gap; the run alone may still fit.
      runFirst = c;
      extend = false;
      gapBytes = 0;
      // The fresh run can need a dependency even if the extension did not.
      if (demand && !prepareDependency()) continue;
      reserved = reserveRun();
    }
    if (!reserved) {
      if (!demand) {
        counters.advisoryDropped.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      retryRun(need + (extend ? 0 : estimatedFetchBytes), c, end, extend, refusal);
      continue;
    }
    Fetch* fetch = extend ? plan.tail : nullptr;
    if (!extend) {
      try {
        auto fresh = std::make_unique<Fetch>(*this, handle, c);
        fresh->outcome = std::allocate_shared<FetchOutcome>(MetaAllocator<FetchOutcome>(budget));
        file.active.emplace(c, fresh.get());
        fetch = fresh.release();
      } catch (const MetaFull& full) {
        unreserve(file, need);
        budget.releaseMeta(fetchMetaBytes);
        if (!demand) {
          counters.advisoryDropped.fetch_add(1, std::memory_order_relaxed);
          return;
        }
        retryRun(need + fetchMetaBytes + full.bytes, c, end, false, Refusal::UNKNOWN);
        continue;
      } catch (...) {
        unreserve(file, need);
        budget.releaseMeta(fetchMetaBytes);
        throw;
      }
      fetch->metaBytes = fetchMetaBytes;
    }
    // Claim. The gap and the absent chunks are certain; a stale chunk the coordinator took in the
    // meantime ends the run, and what was reserved for the chunks after it goes back.
    uint64_t unused = need;
    uint32_t claimed = runFirst;
    for (; claimed < c; ++claimed) moveOwnedState(states, claimed, ABSENT, LOADING);
    for (; claimed < end; ++claimed) {
      uint64_t charge = file.pin.chargeFor(claimed, claimed + 1);
      if (unused >= charge && moveState(states, claimed, ABSENT, LOADING)) {
        unused -= charge;
      } else if (moveState(states, claimed, STALE, LOADING)) {
        // Its memory is still there and still charged: the fetch inherits both, also if it is
        // cancelled before its first op.
        fetch->wrote = true;
        depopulate(file, claimed, 1);
        file.staleChunks.fetch_sub(1, std::memory_order_relaxed);
        counters.staleChunks.fetch_sub(1, std::memory_order_relaxed);
      } else {
        break;
      }
    }
    if (unused) unreserve(file, unused);
    if (claimed == runFirst) {  // The first chunk was the one that went: look at it again.
      if (!extend) {
        file.active.erase(fetch->first);
        deleteFetch(fetch);
      }
      continue;
    }
    if (!extend) {
      if (plan.tail) plan.tail->planNext = fetch;
      else plan.head = fetch;
      plan.tail = fetch;
    }
    uint64_t claimedBytes = file.pin.chargeFor(runFirst, claimed);
    fetch->count = claimed - fetch->first;
    fetch->asked += claimed > c ? claimed - c : 0;
    loadingBytes.fetch_add(claimedBytes);
    plan.loading += claimedBytes;
    if (gapBytes) counters.gapBytes.fetch_add(gapBytes, std::memory_order_relaxed);
    if (claimed > c && needsDependency(fetch)) demand->addDependency(fetch->outcome);
    serve(*fetch, !extend);
    at = std::max<uint64_t>(claimed, at);
  }
}

SubmitResult Engine::submit(LedgerImpl* ledger, std::span<const CacheRead> required,
    std::span<const CacheRead> advisory, std::span<CacheResult> results, RequestControl* caller,
    const ReadContextPtr& context) noexcept {
  assert(required.size() == results.size() && (required.empty() || ledger));
  struct Ask {
    FileImpl* file;
    uint32_t first;
    uint32_t last;
    uint32_t index;
    bool advisory;
    bool metadata;
    bool onePass;
  };
  SubmitResult submitted;
  LoadSubmission* owner = nullptr;
  auto interrupted = [&] {
    if (!caller) return false;
    submitted.interruption = caller->observe();
    if (submitted.interruption == RequestControl::StopReason::NONE) return false;
    // Drop every pending record on abandon, including asks beyond the planning cursor.
    if (owner) owner->dropPrepared();
    return true;
  };
  if (interrupted()) return submitted;

  // Fills a required slot's demand and says whether it has chunks to load. It reads only what needs
  // no protection first: the ledger's own coverage, or residency under a headroom ticket.
  auto needsLoad = [&](size_t i, Demand& demand) {
    const CacheRead& read = required[i];
    FileImpl* file = static_cast<FileImpl*>(read.file.get());
    if (!file) throw std::invalid_argument("cache read without a file");
    if (file->pin.nodes != &nodes) throw std::invalid_argument("cache: the file belongs to another cache");
    if (read.extent.fileSize() != file->pin.size) throwSizeMismatch();
    demand.file = file;
    demand.offset = read.extent.offset();
    demand.length = read.extent.length();
    demand.metadata = isMetadata(read.kind);
    uint64_t protectedBytes = read.extent.protectedLength();
    if (!protectedBytes) return false;
    ChunkRange range = chunksOf(file->pin, demand.offset, protectedBytes);
    demand.first = range.first;
    demand.last = range.last;
    if (!read.onePass) file->pin.makeOrdinary(range.first, range.last);
    return ledger->unrecorded ? !file->pin.rangeResident(range.first, range.last)
                              : !ledger->pin.holds(range.key, range.last);
  };
  // The protected chunks of an advisory read, or nothing when it is not this cache's to load.
  auto adviceRange = [&](const CacheRead& read) -> std::optional<ChunkRange> {
    FileImpl* file = static_cast<FileImpl*>(read.file.get());
    if (!file || file->pin.nodes != &nodes || read.extent.fileSize() != file->pin.size) return std::nullopt;
    uint64_t protectedBytes = read.extent.protectedLength();
    if (!protectedBytes) return std::nullopt;
    return chunksOf(file->pin, read.extent.offset(), protectedBytes);
  };

  // Slots the ledger already covers, and slots that fail before reading any state, settle first and
  // with nothing reserved: a submit with nothing to load allocates nothing. The first slot to load
  // ends the run; from there on every slot has a demand in the owner.
  size_t base = 0;
  for (; base < required.size(); ++base) {
    Demand demand;
    try {
      if (needsLoad(base, demand)) break;
    } catch (...) {
      demand.error = std::current_exception();
    }
    settle(*ledger, demand, results[base], caller, context);  // No record, so nothing to interrupt.
  }
  size_t misses = required.size() - base;
  if (!misses) {
    bool advise = false;
    for (const CacheRead& read : advisory) {
      auto range = adviceRange(read);
      if (range && !static_cast<FileImpl*>(read.file.get())->pin.rangeResident(range->first, range->last)) {
        advise = true;
        break;
      }
    }
    if (!advise) return submitted;
  }

  // The call's own bookkeeping is reserved like everything else: the list of asks for its duration,
  // the slots until the last has settled. What the list reserved goes back when the list is gone:
  // the hold is declared before the list, so on every way out it is destroyed after it.
  struct AskHold {
    Budget& budget;
    uint64_t bytes = 0;
    ~AskHold() { budget.releaseMeta(bytes); }
  } askHold{budget};
  std::vector<Ask> asks;
  uint64_t askBytes = (uint64_t)(misses + advisory.size()) * sizeof(Ask);
  uint64_t slotBytes = misses ? sizeof(LoadSubmission) + (uint64_t)misses * sizeof(Demand) : 0;
  bool reserved = false;
  try {
    if (!misses) {
      if (!budget.tryReserveMeta(askBytes)) {
        counters.advisoryDropped.fetch_add(advisory.size(), std::memory_order_relaxed);
        return submitted;
      }
    } else reserveMeta(askBytes + slotBytes);
    reserved = true;
    askHold.bytes = askBytes;
    asks.reserve(misses + advisory.size());
    if (misses) {
      auto fresh = std::make_unique<LoadSubmission>(*ledger, slotBytes, base, required.size(), context);
      owner = fresh.release();
#ifndef NDEBUG
      ledger->liveSubmissions.fetch_add(1, std::memory_order_relaxed);
#endif
      submitted.pending.reset(owner);
    }
  } catch (...) {
    if (reserved) budget.releaseMeta(slotBytes);
    if (!misses) {
      counters.advisoryDropped.fetch_add(advisory.size(), std::memory_order_relaxed);
      return submitted;
    }
    // The slots that settled above keep their results.
    submitted.error = std::current_exception();
    return submitted;
  }

  // Recorded slots publish protection before reading state; headroom slots use their inherited ticket.
  // A slot with nothing to load settles here.
  for (size_t i = base; i < required.size(); ++i) {
    Demand& demand = owner->demandOf(i);
    bool planned = false;
    try {
      if (needsLoad(i, demand)) {
        demand.handle = required[i].file;
        if (!ledger->unrecorded) demand.group = ledger->pin.group;
        demand.exceedsRoom = exceedsRoom(demand);
        if (demand.exceedsRoom || findOverflow(*ledger, *demand.file, demand.first, demand.last)) {
          demand.pastCache = true;
          ++owner->pending;
          continue;
        }
        if (!ledger->unrecorded) appendPending(*ledger, demand);
        asks.push_back(Ask{demand.file, demand.first, demand.last, (uint32_t)i, false, isMetadata(required[i].kind),
                           required[i].onePass});
        planned = true;
      }
    } catch (...) {
      demand.error = std::current_exception();
    }
    if (!planned && !settle(*ledger, demand, results[i], caller, context)) {
      interrupted();
      return submitted;
    }
  }
  for (size_t i = 0; i < advisory.size(); ++i) {
    const CacheRead& read = advisory[i];
    auto range = adviceRange(read);
    if (!range) continue;
    asks.push_back(Ask{static_cast<FileImpl*>(read.file.get()), range->first, range->last, (uint32_t)i, true,
                       isMetadata(read.kind), read.onePass});
  }

  bool crowded = false;  // An ask found no room: the ones after it do not look long.
  // Plans and issues the asks. False when the request was interrupted.
  auto plan = [&] {
    // By file, then by offset: neighbouring runs of different asks become one op.
    std::sort(asks.begin(), asks.end(), [](const Ask& a, const Ask& b) {
      return a.file != b.file ? std::less<FileImpl*>()(a.file, b.file) : a.first < b.first;
    });
    for (size_t begin = 0; begin < asks.size();) {
      size_t end = begin;
      while (end < asks.size() && asks[end].file == asks[begin].file) ++end;
      FileImpl& file = *asks[begin].file;
      {
        Plan plan;
        std::unique_lock<std::mutex> lock(file.loadMu);
        for (size_t k = begin; k < end; ++k) {
          const Ask& ask = asks[k];
          Demand* demand = ask.advisory ? nullptr : &owner->demandOf(ask.index);
          if (demand && crowded) demand->passes = 1;
          const std::shared_ptr<FileState>& handle = ask.advisory ? advisory[ask.index].file : required[ask.index].file;
          try {
            planAsk(file, lock, plan, ask.first, ask.last, demand, ask.metadata, ask.onePass, context, handle, caller);
          } catch (const RequestInterrupted&) {
            break;
          } catch (...) {
            if (demand) demand->error = std::current_exception();
          }
          if (demand && refusedForRoom(demand->error)) {
            demand->error = nullptr;
            crowded = true;
            lock.unlock();  // A group's lock is not taken under loadMu.
            overflowLater(*ledger, *demand);
            lock.lock();
          }
        }
        for (Fetch* fetch = plan.head; fetch;) {
          Fetch* next = std::exchange(fetch->planNext, nullptr);
          file.queue.push(fetch);
          fetch = next;
        }
      }
      pump(file);
      if (interrupted()) return false;
      for (size_t k = begin; k < end; ++k) {
        const Ask& ask = asks[k];
        if (ask.advisory) continue;
        Demand& demand = owner->demandOf(ask.index);
        if (!demand.dependencies().empty() || demand.pastCache) ++owner->pending;
        else if (!settle(*ledger, demand, results[ask.index], caller, context)) {
          interrupted();
          return false;
        }
      }
      begin = end;
    }
    return true;
  };
  if (!plan()) return submitted;
  if (owner) {
    try {
      std::vector<Demand*> waiting = startOverflow(*ledger, owner->demands, true, caller, context);
      if (!waiting.empty()) {
        // There is no scratch space for these, so they wait for room as they would without a directory.
        asks.clear();
        for (Demand* demand : waiting) {
          size_t i = base + (size_t)(demand - owner->demands.data());
          --owner->pending;
          demand->mustWait = true;
          demand->admission = {};
          try {
            if (!ledger->unrecorded) appendPending(*ledger, *demand);
            asks.push_back(Ask{demand->file, demand->first, demand->last, (uint32_t)i, false, demand->metadata,
                               required[i].onePass});
          } catch (...) {
            demand->error = std::current_exception();
            settle(*ledger, *demand, results[i], caller, context);
          }
        }
        if (!plan()) return submitted;
        // Space may have come back while they waited.
        startOverflow(*ledger, owner->demands, false, caller, context);
      }
    } catch (const RequestInterrupted&) {
      interrupted();
      return submitted;
    } catch (...) {  // No memory to group them in: each starts its own when it is served.
    }
  }
  if (owner && !owner->pending) submitted.pending.reset();
  return submitted;
}

// Issues queued fetches up to the source's concurrency. While advice holds a slot, a required fetch may
// issue one op more: the source can hold an advisory op queued behind other advice, and a required read
// must not wait for it to come out. The caller keeps the file alive.
void Engine::pump(FileImpl& file) noexcept {
  if (pumpingFile == &file) return;  // An inline completion: the loop below, further up this stack, goes on.
  ReadFrameBinding binding(ReadFrame::independent());
  FileImpl* outer = pumpingFile;
  pumpingFile = &file;
  {
    std::unique_lock<std::mutex> lock(file.loadMu);
    while (!file.queue.empty() || file.overflowHead) {
      if (file.expired) {
        auto overflowed = expireOverflow(file);
        Fetch* cancelled = nullptr;
        while (auto* queued = static_cast<Fetch*>(file.queue.pop())) {
          queued->planNext = cancelled;
          cancelled = queued;
        }
        std::exception_ptr error = file.expired;
        lock.unlock();
        releaseOverflowChain(std::move(overflowed));
        while (cancelled) {
          Fetch* queued = cancelled;
          cancelled = std::exchange(queued->planNext, nullptr);
          failFetch(file, queued, false, error);
        }
        break;
      }
      // Advice that is still advisory has no reader waiting on it; once its context has expired,
      // none will. Give it back unread.
      if (auto* stale = static_cast<Fetch*>(file.queue.popExpired(true))) {
        std::exception_ptr error;
        try { stale->context->check(); } catch (...) { error = std::current_exception(); }
        lock.unlock();
        counters.advisoryDropped.fetch_add(1, std::memory_order_relaxed);
        failFetch(file, stale, false, error);
        lock.lock();
        continue;
      }
      if (file.hold) break;
      bool full = file.inflight >= file.concurrency;
      if (full && (!file.adviceInflight || file.inflight > file.concurrency)) break;
      if (file.overflowHead
          && (file.queue.empty() || std::exchange(file.overflowTurn, !file.overflowTurn))) {
        if (pumpOverflow(file, lock)) continue;
        if (file.queue.empty()) break;
      }
      auto* fetch = static_cast<Fetch*>(file.queue.pop(full));
      if (!fetch) break;  // Full, and only advice is queued.
      ++file.inflight;
      fetch->adviceOp = fetch->advisory;
      if (fetch->adviceOp) ++file.adviceInflight;
      // One op for the whole run, unless the source's limit is under a chunk: then the next piece.
      uint64_t offset = ((uint64_t)fetch->first << shift) + fetch->done;
      uint64_t bytes = fetchBytes(file, *fetch) - fetch->done;
      if (file.maxOpBytes && bytes > file.maxOpBytes) bytes = file.maxOpBytes;
      fetch->issued = bytes;
      fetch->wrote = true;
      ReadOp op = {offset, bytes, file.pin.base + offset, fetch->advisory, fetch->metadata, fetch->context.get()};
      lock.unlock();
      // The source may complete the op before read() returns, on this thread.
      // std::function stores a reference_wrapper without allocating. Completion may delete it.
      file.source->read(std::span<const ReadOp>(&op, 1), std::ref(*fetch));
      lock.lock();
    }
  }
  pumpingFile = outer;
}

void Engine::deleteFetch(Fetch* fetch) noexcept {
  uint64_t bytes = fetch->metaBytes;
  delete fetch;
  budget.releaseMeta(bytes);
}

void Fetch::operator()(size_t, std::exception_ptr error) noexcept {
  engine.onRead(this, std::move(error));
}

void Engine::onRead(Fetch* fetch, std::exception_ptr error) noexcept {
  ReadFrameBinding binding(ReadFrame::independent());
  // Held to the end of this call: once the fetch is back in the queue another thread can finish and
  // delete it, and its handle may be the last thing that keeps the file's state alive.
  std::shared_ptr<FileState> keep = fetch->handle;
  FileImpl& file = static_cast<FileImpl&>(*keep);
  uint32_t first = fetch->first;
  uint32_t count = fetch->count;
  uint64_t bytes = file.pin.chargeFor(first, first + count);
  if (!error) {
    bool more;
    {
      std::lock_guard<std::mutex> lock(file.loadMu);
      fetch->done += fetch->issued;
      more = fetch->done < fetchBytes(file, *fetch);
      --file.inflight;
      if (std::exchange(fetch->adviceOp, false)) --file.adviceInflight;
      file.hold = false;
      if (more) {  // The source takes less than a chunk at a time: the rest goes first in its lane and class.
        file.queue.pushFront(fetch);
      } else {
        hook(HookPoint::FILL_PUBLISHING);
        publish(file, first, first + count, fetch->onePass);
        hook(HookPoint::FILL_PUBLISHED);
        file.active.erase(first);
      }
    }
    if (more) {
      pump(file);
      return;
    }
    loadingBytes.fetch_sub(bytes);
    counters.fetches.fetch_add(1, std::memory_order_relaxed);
    counters.fetchBytes.fetch_add(bytes, std::memory_order_relaxed);
    auto outcome = std::move(fetch->outcome);
    deleteFetch(fetch);
    outcome->publish();
    pump(file);
    return;
  }

  Failure failure = classify(error);
  std::exception_ptr savedExpiry;
  if (failure != Failure::OTHER) {
    std::unique_lock<std::mutex> lock(file.loadMu);
    if (failure == Failure::EXPIRED && !file.expired) file.expired = error;
    savedExpiry = file.expired;
    if (!savedExpiry && fetch->retries < opts.transientRetries) {
      // One bounded policy for the shared fetch, however many slots wait on it.
      ++fetch->retries;
      counters.fetchRetries.fetch_add(1, std::memory_order_relaxed);
      --file.inflight;
      if (std::exchange(fetch->adviceOp, false)) --file.adviceInflight;
      file.queue.pushFront(fetch);
      bool alone = file.inflight == 0;
      file.hold = !alone;  // With ops in flight, the next completion reissues it.
      lock.unlock();
      // From here the fetch is not this call's any more.
      if (alone) {
        hook(HookPoint::RETRY_QUEUED);
        pump(file);
      }
      return;
    }
  }
  if (savedExpiry) error = std::move(savedExpiry);  // A source exception can run cleanup on destruction.

  counters.fetchFailures.fetch_add(1, std::memory_order_relaxed);
  failFetch(file, fetch, true, error);
  pump(file);
}

// Partial data is never resident. A fetch that fails gives its chunks back: their memory is
// discarded first, and a chunk whose memory would not go stays charged and becomes STALE.
void Engine::failFetch(FileImpl& file, Fetch* failed, bool inFlight, const std::exception_ptr& error) noexcept {
  uint32_t from = failed->first;
  uint32_t chunks = failed->count;
  uint64_t charge = file.pin.chargeFor(from, from + chunks);
  bool gone = !failed->wrote || discard(file, from, chunks);
  {
    std::lock_guard<std::mutex> lock(file.loadMu);
    for (uint32_t x = 0; x < chunks; ++x) moveOwnedState(file.pin.states, from + x, LOADING, gone ? ABSENT : STALE);
    if (!gone) {
      for (uint32_t x = 0; x < chunks; ++x) {
        std::atomic_ref<uint32_t> populated(file.blockPopulated[(from + x) >> kBlockShift]);
        populated.fetch_add(1, std::memory_order_relaxed);
      }
      file.populatedChunks.fetch_add(chunks, std::memory_order_relaxed);
    }
    file.active.erase(from);
    if (inFlight) {
      --file.inflight;
      if (std::exchange(failed->adviceOp, false)) --file.adviceInflight;
      file.hold = false;
    }
  }
  loadingBytes.fetch_sub(charge);
  if (gone) {
    unreserve(file, charge);
  } else {
    counters.discardFailures.fetch_add(1, std::memory_order_relaxed);
    counters.staleChunks.fetch_add(chunks, std::memory_order_relaxed);
    file.staleChunks.fetch_add(chunks, std::memory_order_relaxed);
  }
  auto outcome = std::move(failed->outcome);
  deleteFetch(failed);
  outcome->publish(error);
}

} // namespace luxir::cache
