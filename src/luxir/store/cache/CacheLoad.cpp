// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheEngine.h"
#include "luxir/store/ReadScopeBinding.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <functional>
#include <stdexcept>
#include <system_error>

// Rounds: claiming missing chunks, the source reads that fill them, and the settling of required slots.
//
// A chunk leaves ABSENT only under its file's loadMu, together with the fetch that will fill it, so an
// ask that meets a LOADING chunk always finds that fetch and waits on it: one read per chunk however
// many asks want it. A required slot keeps a pending record in its round's ledger from before it looks
// at any state, so chunks it saw resident, and chunks its fetches publish, stay until it settles.

namespace luxir::cache {

struct Engine::Plan {
  Fetch* tail = nullptr;        // The fetch this plan created last. Not yet issued, so it can still grow.
  std::vector<Fetch*> created;  // In the order they are issued.
};

namespace {

enum class Failure { TRANSIENT, EXPIRED, OTHER };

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

// What one fetch reserves of the engine's bookkeeping: itself, its place in the file's map, room for
// two waiters and its place in the plan that creates it.
constexpr uint64_t kFetchBytes = sizeof(Fetch) + 64 + 2 * sizeof(Demand*) + 3 * sizeof(Fetch*);

// The slot settles only after this fetch completes. Throws MetaFull when the list cannot grow.
void attach(Budget& budget, Fetch& fetch, Demand& demand) {
  if (!fetch.waiters.empty() && fetch.waiters.back() == &demand) return;
  if (fetch.waiters.size() == fetch.waiters.capacity()) {
    // The whole new list is reserved: the old one exists until its entries are copied.
    uint64_t old = (uint64_t)fetch.waiters.capacity() * sizeof(Demand*);
    size_t grown = std::max<size_t>(2, fetch.waiters.capacity() * 2);
    uint64_t bytes = (uint64_t)grown * sizeof(Demand*);
    if (!budget.tryReserveMeta(bytes)) throw MetaFull(bytes);
    try {
      fetch.waiters.reserve(grown);
    } catch (...) {
      budget.releaseMeta(bytes);
      throw;
    }
    budget.releaseMeta(old);
    fetch.metaBytes += bytes - old;
  }
  fetch.waiters.push_back(&demand);
  demand.outstanding.fetch_add(1);
}

uint64_t fetchBytes(const FileImpl& file, const Fetch& fetch) noexcept {
  uint64_t offset = (uint64_t)fetch.first << file.pin.shift;
  return std::min((uint64_t)fetch.count << file.pin.shift, file.pin.size - offset);
}

// Per thread, and for every engine at once, since one engine's source may complete another engine's
// read on this stack: the file whose queue this thread is issuing from, how deep it is in pump()
// calls, and the slots that settled meanwhile. A slot that settles inside a pump is not completed
// there: its callback runs after the outermost pump has returned, with nothing of any core on the
// stack below it, and through the engine the slot belongs to.
thread_local FileImpl* pumpingFile = nullptr;
thread_local uint32_t pumpDepth = 0;
thread_local Demand* deferredHead = nullptr;
thread_local Demand* deferredTail = nullptr;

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

void Engine::failDemand(Demand& demand, std::exception_ptr error) noexcept {
  SpinGuard lock(demand.errorMu);
  if (!demand.error) demand.error = std::move(error);
}

void Engine::demandDone(Demand& demand, std::exception_ptr error) noexcept {
  if (error) failDemand(demand, std::move(error));
  if (demand.outstanding.fetch_sub(1) != 1) return;
  if (!pumpDepth) {
    settle(demand);
    return;
  }
  demand.deferred = nullptr;
  if (deferredTail) deferredTail->deferred = &demand;
  else deferredHead = &demand;
  deferredTail = &demand;
}

template <class Lock>
bool Engine::reclaimDemand(Demand& demand, uint64_t needed, Lock& lock) noexcept {
  if (!opts.evict || demand.attempted) return false;
  demand.attempted = true;
  lock.unlock();
  auto attempt = reclaimFor(needed);
  demand.observedPinned = attempt.restoredBytes;
  demand.drainBlocked = attempt.drainBlocked;
  lock.lock();
  return true;
}

// Everything the slot waited for has completed. Exactly once per slot.
void Engine::settle(Demand& demand) noexcept {
  Submission* owner = demand.owner;
  LedgerImpl& ledger = *owner->ledger;
  // To the end of this call: the callback may let go of the ledger and of every other handle, and
  // what follows it still uses the engine.
  std::shared_ptr<FileState> keep = std::move(demand.handle);
  std::exception_ptr error = demand.error;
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
        if (reclaimDemand(demand, full.bytes, lock)) continue;
        try {
          throwFull(full.bytes, demand.observedPinned, demand.attempted, demand.drainBlocked);
        } catch (...) {
          error = std::current_exception();
        }
      } catch (...) {
        error = std::current_exception();
      }
    }
    if (demand.node) dropPending(ledger, demand);
  }
  if (!error && demand.length && ledger.unrecorded &&
      !demand.file->pin.rangeResident(demand.first, demand.last)) {
    error = std::make_exception_ptr(std::logic_error("cache: loaded headroom coverage is not resident"));
  }
  ReadView view;
  if (!error) view = ReadView(demand.file->pin.base + demand.offset, (size_t)demand.length);
  withReadFrame(ReadFrame::independent(), [&] { owner->done(demand.slot, view, error); });
  if (owner->live.fetch_sub(1) == 1) {
    uint64_t bytes = owner->metaBytes;
    delete owner;
    budget.releaseMeta(bytes);
  }
}

// Walks one ask's chunks under the file's loadMu and makes every missing one somebody's to load.
// A required ask (demand set) waits on each fetch it needs; an advisory one only starts what fits.
// Throws to fail a required ask; whatever was claimed before still loads.
void Engine::planAsk(FileImpl& file, std::unique_lock<std::mutex>& lock, Plan& plan, uint32_t first, uint32_t last,
                     Demand* demand, const std::shared_ptr<FileState>& handle) {
  auto attachDemand = [&](Fetch& fetch) {
    try {
      attach(budget, fetch, *demand);
      return true;
    } catch (const MetaFull& full) {
      // A retry must find the fetch again. Even an external fetch can complete while unlocked.
      if (reclaimDemand(*demand, full.bytes, lock)) return false;
      throwFull(full.bytes, demand->observedPinned, demand->attempted, demand->drainBlocked);
    }
  };
  const uint64_t fetchMetaBytes = kFetchBytes + file.queuedBytes;
  uint64_t* states = file.pin.states;
  for (uint64_t at = first; at <= last;) {
    uint32_t c = (uint32_t)at;
    uint8_t seen = stateAt(states, c);
    if (seen == RESIDENT) {
      ++at;
      continue;
    }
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
      if (demand) {
        if (!attachDemand(*fetch)) continue;
        if (fetch != plan.tail) counters.joins.fetch_add(1, std::memory_order_relaxed);
      }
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

    // Grow the plan's last fetch when the run touches it, or lies a small gap of absent chunks past it.
    Fetch* fetch = plan.tail;
    uint32_t runFirst = c;
    bool extend = false;
    if (fetch) {
      uint32_t tailEnd = fetch->first + fetch->count;
      uint32_t merged = end - fetch->first;
      if (tailEnd <= c && merged <= file.readChunks) {
        if (tailEnd == c) {
          extend = true;
        } else if ((double)merged <= opts.mergeAmplification * (double)(fetch->asked + (end - c))) {
          extend = true;
          for (uint32_t gap = tailEnd; gap < c && extend; ++gap) extend = stateAt(states, gap) == ABSENT;
          if (extend) runFirst = tailEnd;
        }
      }
    }
    uint64_t gapBytes = runFirst != c ? file.pin.chargeFor(runFirst, c) : 0;
    auto reserveRun = [&]() noexcept {
      if (!reserve(file, need + gapBytes)) return false;
      if (!extend && !budget.tryReserveMeta(fetchMetaBytes)) {
        unreserve(file, need + gapBytes);
        return false;
      }
      return true;
    };
    bool reserved = reserveRun();
    if (!reserved && runFirst != c) {  // No room to read through the gap; the run alone may still fit.
      runFirst = c;
      extend = false;
      gapBytes = 0;
      reserved = reserveRun();
    }
    if (!reserved) {
      if (!demand) {
        counters.advisoryDropped.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      uint64_t needed = need + (extend ? 0 : fetchMetaBytes);
      // Include the full remaining span: the pass can select protected pages or discard stale ones.
      uint64_t target = file.pin.chargeFor(c, last + 1);
      uint64_t remaining = (uint64_t)last + 1 - end;
      uint64_t fetches = (!extend) + (remaining + file.readChunks - 1) / file.readChunks;
      uint64_t fetchCharges;
      if (__builtin_mul_overflow(fetches, fetchMetaBytes, &fetchCharges) ||
          __builtin_add_overflow(target, fetchCharges, &target)) target = UINT64_MAX;
      if (reclaimDemand(*demand, target, lock)) continue;
      throwFull(needed, demand->observedPinned, demand->attempted, demand->drainBlocked);
    }
    if (!extend) {
      try {
        plan.created.reserve(plan.created.size() + 1);
        std::unique_ptr<Fetch> fresh(new Fetch(*this, handle, c));
        fresh->waiters.reserve(2);
        file.active.emplace(c, fresh.get());
        fetch = fresh.release();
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
      plan.created.push_back(fetch);
      plan.tail = fetch;
    }
    uint64_t claimedBytes = file.pin.chargeFor(runFirst, claimed);
    fetch->count = claimed - fetch->first;
    fetch->asked += claimed > c ? claimed - c : 0;
    loadingBytes.fetch_add(claimedBytes);
    if (gapBytes) counters.gapBytes.fetch_add(gapBytes, std::memory_order_relaxed);
    if (demand && claimed > c && !attachDemand(*fetch)) continue;
    at = std::max<uint64_t>(claimed, at);
  }
}

void Engine::submit(LedgerImpl* ownerLedger, std::span<const CacheRead> required, std::span<const CacheRead> advisory,
                    CacheDone done) noexcept {
  struct Ask {
    FileImpl* file;
    uint32_t first;
    uint32_t last;
    uint32_t index;
    bool advisory;
  };
  // The call's own bookkeeping is reserved like everything else: the list of asks for its duration,
  // the slots until the last has settled. What the list reserved goes back when the list is gone:
  // the hold is declared before the list, so on every way out it is destroyed after it.
  struct AskHold {
    Budget& budget;
    uint64_t bytes = 0;
    ~AskHold() { budget.releaseMeta(bytes); }
  } askHold{budget};
  Submission* owner = nullptr;
  std::vector<Ask> asks;
  uint64_t askBytes = (uint64_t)(required.size() + advisory.size()) * sizeof(Ask);
  uint64_t slotBytes = required.empty() ? 0 : sizeof(Submission) + (uint64_t)required.size() * sizeof(Demand);
  bool reserved = false;
  try {
    if (required.empty()) {
      if (!budget.tryReserveMeta(askBytes)) {
        counters.advisoryDropped.fetch_add(advisory.size(), std::memory_order_relaxed);
        return;
      }
    } else reserveMeta(askBytes + slotBytes);
    reserved = true;
    askHold.bytes = askBytes;
    asks.reserve(required.size() + advisory.size());
    if (!required.empty()) {
      std::unique_ptr<Submission> fresh(new Submission());
      fresh->demands.reset(new Demand[required.size()]);
      owner = fresh.release();
    }
  } catch (...) {
    if (reserved) budget.releaseMeta(slotBytes);  // The slots, if they were made at all, are gone again.
    if (required.empty()) counters.advisoryDropped.fetch_add(advisory.size(), std::memory_order_relaxed);
    std::exception_ptr error = std::current_exception();
    ReadFrameBinding binding(ReadFrame::independent());
    for (size_t i = 0; i < required.size(); ++i) done(i, ReadView(), error);
    return;
  }
  if (owner) {
    assert(ownerLedger);
    owner->ledger = ownerLedger;
    owner->done = std::move(done);
    owner->metaBytes = slotBytes;
    owner->live.store((uint32_t)required.size() + 1);
  }

  // Recorded slots publish protection before reading state; headroom slots use their inherited ticket.
  // A slot with nothing to load settles here.
  for (size_t i = 0; i < required.size(); ++i) {
    LedgerImpl& ledger = *ownerLedger;
    Demand& demand = owner->demands[i];
    demand.owner = owner;
    demand.slot = (uint32_t)i;
    const CacheRead& read = required[i];
    bool planned = false;
    try {
      FileImpl* file = static_cast<FileImpl*>(read.file.get());
      if (!file) throw std::invalid_argument("cache read without a file");
      if (file->pin.nodes != &nodes) throw std::invalid_argument("cache: the file belongs to another cache");
      if (read.extent.fileSize() != file->pin.size) throwSizeMismatch();
      demand.file = file;
      demand.offset = read.extent.offset();
      demand.length = read.extent.length();
      uint64_t protectedBytes = read.extent.protectedLength();
      if (protectedBytes) {
        ChunkRange range = chunksOf(file->pin, demand.offset, protectedBytes);
        demand.first = range.first;
        demand.last = range.last;
        if ((ledger.unrecorded && !file->pin.rangeResident(range.first, range.last)) ||
            (!ledger.unrecorded && !ledger.pin.holds(range.key, range.last))) {
          demand.handle = read.file;
          if (!ledger.unrecorded) appendPending(ledger, demand);
          asks.push_back(Ask{file, demand.first, demand.last, (uint32_t)i, false});
          planned = true;
        }
      }
    } catch (...) {
      failDemand(demand, std::current_exception());
    }
    if (!planned) demandDone(demand, nullptr);
  }
  for (size_t i = 0; i < advisory.size(); ++i) {
    const CacheRead& read = advisory[i];
    FileImpl* file = static_cast<FileImpl*>(read.file.get());
    if (!file || file->pin.nodes != &nodes || read.extent.fileSize() != file->pin.size) continue;
    uint64_t protectedBytes = read.extent.protectedLength();
    if (!protectedBytes) continue;
    ChunkRange range = chunksOf(file->pin, read.extent.offset(), protectedBytes);
    asks.push_back(Ask{file, range.first, range.last, (uint32_t)i, true});
  }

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
        Demand* demand = ask.advisory ? nullptr : &owner->demands[ask.index];
        const std::shared_ptr<FileState>& handle = ask.advisory ? advisory[ask.index].file : required[ask.index].file;
        try {
          planAsk(file, lock, plan, ask.first, ask.last, demand, handle);
        } catch (...) {
          if (demand) failDemand(*demand, std::current_exception());
        }
      }
      for (Fetch* fetch : plan.created) {
        if (file.queueTail) file.queueTail->next = fetch;
        else file.queueHead = fetch;
        file.queueTail = fetch;
      }
    }
    pump(file);
    for (size_t k = begin; k < end; ++k) {
      if (!asks[k].advisory) demandDone(owner->demands[asks[k].index], nullptr);  // Planning is over.
    }
    begin = end;
  }
  if (owner && owner->live.fetch_sub(1) == 1) {
    uint64_t bytes = owner->metaBytes;
    delete owner;
    budget.releaseMeta(bytes);
  }
}

// Issues queued fetches up to the source's concurrency. The caller keeps the file alive.
void Engine::pump(FileImpl& file) noexcept {
  if (pumpingFile == &file) return;  // An inline completion: the loop below, further up this stack, goes on.
  ReadFrameBinding binding(ReadFrame::independent());
  FileImpl* outer = pumpingFile;
  pumpingFile = &file;
  ++pumpDepth;
  {
    std::unique_lock<std::mutex> lock(file.loadMu);
    while (file.queueHead) {
      if (file.expired) {
        Fetch* cancelled = file.queueHead;
        file.queueHead = file.queueTail = nullptr;
        std::exception_ptr error = file.expired;
        lock.unlock();
        while (cancelled) {
          Fetch* queued = cancelled;
          cancelled = queued->next;
          failFetch(file, queued, false, error);
          deleteFetch(queued);
        }
        break;
      }
      if (file.hold || file.inflight >= file.concurrency) break;
      Fetch* fetch = file.queueHead;
      file.queueHead = fetch->next;
      if (!file.queueHead) file.queueTail = nullptr;
      fetch->next = nullptr;
      ++file.inflight;
      // One op for the whole run, unless the source's limit is under a chunk: then the next piece.
      uint64_t offset = ((uint64_t)fetch->first << shift) + fetch->done;
      uint64_t bytes = fetchBytes(file, *fetch) - fetch->done;
      if (file.maxOpBytes && bytes > file.maxOpBytes) bytes = file.maxOpBytes;
      fetch->issued = bytes;
      fetch->wrote = true;
      ReadOp op = {offset, bytes, file.pin.base + offset};
      lock.unlock();
      // The source may complete the op before read() returns, on this thread.
      // std::function stores a reference_wrapper without allocating. Completion may delete it.
      file.source->read(std::span<const ReadOp>(&op, 1), std::ref(*fetch));
      lock.lock();
    }
  }
  pumpingFile = outer;
  if (--pumpDepth) return;
  // Completions wait until nothing of any file's issuing is on the stack: a callback may then submit
  // another read of the same file like any other caller. A slot in this queue may be another
  // engine's: it settles through its own, which its handle keeps alive until it has.
  while (Demand* demand = deferredHead) {
    deferredHead = demand->deferred;
    if (!deferredHead) deferredTail = nullptr;
    demand->owner->ledger->engine->settle(*demand);
  }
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
  std::vector<Demand*> waiters;
  if (!error) {
    bool more;
    {
      std::lock_guard<std::mutex> lock(file.loadMu);
      fetch->done += fetch->issued;
      more = fetch->done < fetchBytes(file, *fetch);
      --file.inflight;
      file.hold = false;
      if (more) {  // The source takes less than a chunk at a time: the rest goes first in the queue.
        fetch->next = file.queueHead;
        file.queueHead = fetch;
        if (!file.queueTail) file.queueTail = fetch;
      } else {
        hook(HookPoint::FILL_PUBLISHING);
        publish(file, first, first + count);
        hook(HookPoint::FILL_PUBLISHED);
        file.active.erase(first);
        waiters.swap(fetch->waiters);
      }
    }
    if (more) {
      pump(file);
      return;
    }
    loadingBytes.fetch_sub(bytes);
    counters.fetches.fetch_add(1, std::memory_order_relaxed);
    counters.fetchBytes.fetch_add(bytes, std::memory_order_relaxed);
    for (Demand* demand : waiters) demandDone(*demand, nullptr);
    std::vector<Demand*>().swap(waiters);  // The fetch's list, which its reservation still stands for.
    pump(file);
    deleteFetch(fetch);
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
      fetch->next = file.queueHead;
      file.queueHead = fetch;
      if (!file.queueTail) file.queueTail = fetch;
      bool alone = file.inflight == 0;
      file.hold = !alone;  // With ops in flight, the next completion reissues it.
      lock.unlock();
      // From here the fetch is not this call's any more.
      if (alone) {
        std::this_thread::sleep_for(opts.retryDelay);
        pump(file);
      }
      return;
    }
  }
  if (savedExpiry) error = std::move(savedExpiry);  // A source exception can run cleanup on destruction.

  counters.fetchFailures.fetch_add(1, std::memory_order_relaxed);
  failFetch(file, fetch, true, error);
  pump(file);
  deleteFetch(fetch);
}

// Partial data is never resident. A fetch that fails gives its chunks back: their memory is
// discarded first, and a chunk whose memory would not go stays charged and becomes STALE.
void Engine::failFetch(FileImpl& file, Fetch* failed, bool inFlight, const std::exception_ptr& error) noexcept {
  uint32_t from = failed->first;
  uint32_t chunks = failed->count;
  uint64_t charge = file.pin.chargeFor(from, from + chunks);
  bool gone = !failed->wrote || discard(file, from, chunks);
  std::vector<Demand*> waiting;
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
      file.hold = false;
    }
    waiting.swap(failed->waiters);
  }
  loadingBytes.fetch_sub(charge);
  if (gone) {
    unreserve(file, charge);
  } else {
    counters.discardFailures.fetch_add(1, std::memory_order_relaxed);
    counters.staleChunks.fetch_add(chunks, std::memory_order_relaxed);
    file.staleChunks.fetch_add(chunks, std::memory_order_relaxed);
  }
  for (Demand* demand : waiting) demandDone(*demand, error);
}

} // namespace luxir::cache
