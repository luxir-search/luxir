// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheEngine.h"

#include <algorithm>
#include <chrono>
#include <cstring>

// The reclaim coordinator: one pass at a time, under reclaimMu, on the background thread or on the
// thread of a required ask that found the caps reached. The same role tears down closed files.

namespace luxir::cache {

namespace {
uint64_t nanosSince(std::chrono::steady_clock::time_point start) noexcept {
  auto elapsed = std::chrono::steady_clock::now() - start;
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
}
} // namespace

// RESIDENT -> RETIRED, and into the pass's victims.
bool Engine::retire(FileImpl& file, uint32_t c, uint64_t& bytes) noexcept {
  uint32_t group = c >> 6;
  {
    // The summary bit goes before the chunk does, under the stripe that also guards setting it.
    SpinGuard lock(stripe(file, group));
    bool whole = ((uint64_t)group << 6) + 64 <= file.pin.chunks;
    if (whole) std::atomic_ref<uint64_t>(file.pin.summary[group >> 6]).fetch_and(~((uint64_t)1 << (group & 63)));
    if (!moveState(file.pin.states, c, RESIDENT, RETIRED)) return false;
  }
  victims[victimCount++] = ((uint64_t)file.pin.id << 32) | c;
  bytes += file.pin.chargeFor(c, c + 1);
  return true;
}

void Engine::finishedReading(FileImpl& file, uint32_t first, uint32_t last) noexcept {
  std::lock_guard<std::mutex> lock(finishedMu);
  if (finishedCount == kFinishedRanges) {
    finishedHead = (finishedHead + 1) % kFinishedRanges;
    finishedCount--;
  }
  finished[(finishedHead + finishedCount++) % kFinishedRanges] = {file.pin.id, first, last};
}

// Takes what one-pass readers finished with, oldest first, before the clock looks at anything. A chunk
// that an ordinary read hit since its fill, or that is resident for one, is the clock's.
void Engine::selectFinished(uint64_t targetBytes, uint64_t& bytes) noexcept {
  while (bytes < targetBytes && victimCount < victimCapacity) {
    FinishedRange range;
    {
      std::lock_guard<std::mutex> lock(finishedMu);
      if (!finishedCount) return;
      range = finished[finishedHead];
      finishedHead = (finishedHead + 1) % kFinishedRanges;
      finishedCount--;
    }
    FileImpl* file = fileAt(range.file);
    if (!file) continue;
    uint32_t c = range.first;
    for (; c <= range.last && bytes < targetBytes && victimCount < victimCapacity; ++c) {
      if (stateAt(file->pin.states, c, std::memory_order_relaxed) != RESIDENT) continue;
      if (!(std::atomic_ref<uint8_t>(file->pin.ages[c]).load(std::memory_order_relaxed) & kOnePass)) continue;
      if (retire(*file, c, bytes)) finishedEvictions.fetch_add(1, std::memory_order_relaxed);
    }
    if (c <= range.last) {
      std::lock_guard<std::mutex> lock(finishedMu);
      if (finishedCount == kFinishedRanges) return;  // Refilled meanwhile: this is the oldest, so forget it.
      finishedHead = (finishedHead + kFinishedRanges - 1) % kFinishedRanges;
      finished[finishedHead] = {range.file, c, range.last};
      finishedCount++;
      return;
    }
  }
}

void Engine::forgetFinished(uint32_t file) noexcept {
  std::lock_guard<std::mutex> lock(finishedMu);
  uint32_t kept = 0;
  for (uint32_t i = 0; i < finishedCount; ++i) {
    FinishedRange range = finished[(finishedHead + i) % kFinishedRanges];
    if (range.file != file) finished[(finishedHead + kept++) % kFinishedRanges] = range;
  }
  finishedCount = kept;
}

// Moves the clock hand over populated chunks until the victims hold targetBytes. A chunk with an age
// is made one sweep older and passed over, so a second lap takes what nothing touched in between. A
// stale chunk, which no pin can hold, gets another try at its discard on the spot.
void Engine::selectVictims(uint64_t targetBytes, bool respectAge, uint64_t& bytes, uint64_t& freed) noexcept {
  uint32_t slots = slotCount.load(std::memory_order_acquire);
  if (!slots) return;
  auto full = [&] { return bytes + freed >= targetBytes || victimCount >= victimCapacity; };
  uint64_t visits = 0;
  uint64_t maxVisits = (uint64_t)slots * 2 + 1;
  while (!full() && visits < maxVisits) {
    if (handSlot >= slots) {
      handSlot = 0;
      handChunk = 0;
    }
    FileImpl* file = fileAt(handSlot);
    if (!file || !file->populatedChunks.load(std::memory_order_relaxed)) {
      ++handSlot;
      handChunk = 0;
      ++visits;
      continue;
    }
    uint64_t* states = file->pin.states;
    uint64_t c = handChunk;
    while (c < file->pin.chunks && !full()) {
      uint64_t blockEnd = std::min<uint64_t>(file->pin.chunks, ((c >> kBlockShift) + 1) << kBlockShift);
      if (!std::atomic_ref<uint32_t>(file->blockPopulated[c >> kBlockShift]).load(std::memory_order_relaxed)) {
        c = blockEnd;
        continue;
      }
      for (; c < blockEnd && !full(); ++c) {
        uint8_t state = stateAt(states, c, std::memory_order_relaxed);
        if (state == STALE) {
          if (!moveState(states, c, STALE, FREEING)) continue;  // A fill claimed it first.
          uint64_t charge = file->pin.chargeFor((uint32_t)c, (uint32_t)c + 1);
          if (discard(*file, (uint32_t)c, 1)) {
            moveOwnedState(states, c, FREEING, ABSENT);
            depopulate(*file, (uint32_t)c, 1);
            file->staleChunks.fetch_sub(1, std::memory_order_relaxed);
            counters.staleChunks.fetch_sub(1, std::memory_order_relaxed);
            releaseFreed(*file, charge);
            freed += charge;
          } else {
            moveOwnedState(states, c, FREEING, STALE);
            counters.discardFailures.fetch_add(1, std::memory_order_relaxed);
          }
          wakeFreeing();
          continue;
        }
        if (state != RESIDENT) continue;
        if (respectAge) {
          std::atomic_ref<uint8_t> age(file->pin.ages[c]);
          uint8_t sweeps = age.load(std::memory_order_relaxed);
          if (sweeps & ~kOnePass) {
            age.store((uint8_t)(sweeps - 1), std::memory_order_relaxed);
            continue;
          }
        }
        retire(*file, (uint32_t)c, bytes);
      }
    }
    if (c >= file->pin.chunks) {
      ++handSlot;
      handChunk = 0;
      ++visits;
    } else {
      handChunk = (uint32_t)c;
    }
  }
}

// Reads one node's records under its currently published group or private lock.
template <bool Hooks, class Visit> void Engine::scanNode(Node* node, Visit&& visit) noexcept {
  for (;;) {
    SpinLock* lock = node->lock.load();
    if (!lock) return;  // Pooled. Its next owner publishes records after this pass retired.
    if constexpr (Hooks) hook(HookPoint::SCAN_LOCK_LOADED);
    lock->lock();
    if (node->lock.load() != lock) {  // Adopted or recycled while this waited.
      lock->unlock();
      continue;
    }
    uint32_t used = node->used;
    for (uint32_t i = 0; i < used; ++i) {
      if (node->recs[i].file != kNoFile) visit(node->recs[i]);
    }
    lock->unlock();
    counters.scannedRecords.fetch_add(used, std::memory_order_relaxed);
    return;
  }
}

// Every node the table held when this began. The count is read here, after the caller's retirement:
// a node that enters the table later, like a record appended later, belongs to an asker that will
// see RETIRED. Needs no memory.
template <class Visit> void Engine::scanNodes(bool hooks, Visit&& visit) noexcept {
  uint32_t count = nodes.count.load();
  if (hooks && opts.testHook) {
    hook(HookPoint::PASS_SNAPSHOT);
    for (uint32_t id = 0; id < count; ++id) {
      scanNode<true>(nodes.at(id), visit);
      hook(HookPoint::SCAN_NODE);
    }
  } else {
    for (uint32_t id = 0; id < count; ++id) scanNode<false>(nodes.at(id), visit);
  }
  counters.scannedNodes.fetch_add(count, std::memory_order_relaxed);
}

// Replaces both buffers by larger ones. The new arrays are reserved in full while the old ones still
// exist, and the old reservation goes when they do; a refusal, by the budget or by the allocator,
// leaves everything as it was, the reservation included. A reservation is released only after the
// memory it stood for is freed, here as everywhere in the core.
void Engine::growPassBuffers(size_t want) noexcept {
  if (want <= victimCapacity) return;
  uint64_t bytes = (uint64_t)want * (sizeof(uint64_t) + 1);
  if (!budget.tryReserveMeta(bytes)) return;
  std::unique_ptr<uint64_t[]> nextVictims(new (std::nothrow) uint64_t[want]);
  std::unique_ptr<uint8_t[]> nextCovered(new (std::nothrow) uint8_t[want]);
  if (!nextVictims || !nextCovered) {
    nextVictims.reset();  // Whichever of the two exists goes before its reservation does.
    nextCovered.reset();
    budget.releaseMeta(bytes);
    return;
  }
  victims = std::move(nextVictims);  // No pass is running: there is nothing to carry over.
  covered = std::move(nextCovered);
  budget.releaseMeta(passBufferBytes);
  passBufferBytes = bytes;
  victimCapacity = want;
}

// Gives a pass's freed bytes back, except what its asker still wants: that stays charged, and the asker
// takes it as credit, so no other reservation can take it between the pass and the asker's retry.
void Engine::releaseFreed(FileImpl& file, uint64_t bytes) noexcept {
  uint64_t keep = std::min(bytes, claimWant - claimed);
  claimed += keep;
  if (file.account) file.account->release(bytes);
  budget.release(bytes - keep);
  file.chargedBytes.fetch_sub(bytes, std::memory_order_relaxed);
}

// Retires up to targetBytes. When what one-pass readers finished with covers neededBytes it stops there:
// a batch saves passes, which is no reason to evict data in use. clockOnly leaves the finished ranges alone.
PassResult Engine::pass(uint64_t neededBytes, uint64_t targetBytes, bool force, bool clockOnly) noexcept {
  PassResult result;
  claimed = 0;
  if (!opts.evict) return result;
  if (!finishDrain()) { result.drainBlocked = true; return result; }
  auto started = std::chrono::steady_clock::now();
  counters.passes.fetch_add(1, std::memory_order_relaxed);
  victimCount = 0;
  // The buffers for one batch were reserved with the engine. A larger target gets larger buffers when
  // the budget has room for them, and otherwise the batch it can have.
  growPassBuffers((size_t)(targetBytes >> shift) + 2);
  uint64_t bytes = 0;
  uint64_t staleFreed = 0;
  hook(HookPoint::PASS_RETIRING);
  if (!clockOnly) selectFinished(targetBytes, bytes);
  result.finishedOnly = bytes && bytes >= neededBytes;
  if (!result.finishedOnly) selectVictims(targetBytes, true, bytes, staleFreed);
  if (!result.finishedOnly && force && bytes + staleFreed < targetBytes) selectVictims(targetBytes, false, bytes, staleFreed);
  result.freedBytes = staleFreed;
  result.claimedBytes = claimed;
  hook(HookPoint::PASS_RETIRED);
  if (!victimCount) {
    hook(HookPoint::PASS_END);
    return result;
  }
  result.retiredBytes = bytes;
  counters.retiredChunks.fetch_add(victimCount, std::memory_order_relaxed);
  uint64_t* victimsBegin = victims.get();
  uint64_t* victimsEnd = victimsBegin + victimCount;
  std::sort(victimsBegin, victimsEnd);
  std::memset(covered.get(), 0, victimCount);

  auto scanStarted = std::chrono::steady_clock::now();
  scanNodes(true, [&](const Rec& record) {
    uint64_t low = ((uint64_t)record.file << 32) | record.first;
    uint64_t high = ((uint64_t)record.file << 32) | record.last;
    const uint64_t* it = std::lower_bound(victimsBegin, victimsEnd, low);
    for (; it != victimsEnd && *it <= high; ++it) covered[(size_t)(it - victimsBegin)] = 1;
  });
  counters.scanNs.fetch_add(nanosSince(scanStarted), std::memory_order_relaxed);
  hook(HookPoint::PASS_SCANNED);

  uint64_t discardNs = 0;
  size_t count = victimCount;
  for (size_t i = 0; i < count;) {
    FileImpl& file = *fileAt((uint32_t)(victims[i] >> 32));
    uint64_t* states = file.pin.states;
    uint32_t c = (uint32_t)victims[i];
    // Kept when a record covers it, or when an asker took it back before this could mark it freeing.
    bool keep = covered[i] || !moveState(states, c, RETIRED, FREEING);
    if (keep) {
      {
        SpinGuard lock(stripe(file, c >> 6));
        moveState(states, c, RETIRED, RESIDENT);
        std::atomic_ref<uint8_t> age(file.pin.ages[c]);
        uint8_t was = age.load(std::memory_order_relaxed);
        age.store((uint8_t)((was & kOnePass) | std::min<uint32_t>(opts.restoredSkips, 127)), std::memory_order_relaxed);
        setSummaryLocked(file, c >> 6);
      }
      result.restoredBytes += file.pin.chargeFor(c, c + 1);
      counters.restoredChunks.fetch_add(1, std::memory_order_relaxed);
      ++i;
      continue;
    }
    // A run of adjacent unpinned victims goes with one discard.
    size_t j = i + 1;
    while (j < count && victims[j] == victims[j - 1] + 1 && !covered[j]) {
      if (!moveState(states, (uint32_t)victims[j], RETIRED, FREEING)) break;
      ++j;
    }
    uint32_t run = (uint32_t)(j - i);
    hook(HookPoint::PASS_FREEING);
    auto discardStarted = std::chrono::steady_clock::now();
    bool discarded = discard(file, c, run);
    discardNs += nanosSince(discardStarted);
    hook(HookPoint::PASS_DISCARDED);
    uint64_t runBytes = file.pin.chargeFor(c, c + run);
    // Absent once the memory is gone. If it would not go, the chunks stay charged and are STALE: no
    // ask may take them for an ordinary miss and reserve the same memory a second time.
    for (uint32_t x = 0; x < run; ++x) moveOwnedState(states, c + x, FREEING, discarded ? ABSENT : STALE);
    wakeFreeing();
    file.residentBytes.fetch_sub(runBytes, std::memory_order_relaxed);
    counters.residentBytes.fetch_sub(runBytes, std::memory_order_relaxed);
    if (discarded) {
      depopulate(file, c, run);
      counters.discardedChunks.fetch_add(run, std::memory_order_relaxed);
      releaseFreed(file, runBytes);  // Only now: the memory is gone.
      result.freedBytes += runBytes;
    } else {
      counters.discardFailures.fetch_add(1, std::memory_order_relaxed);
      counters.staleChunks.fetch_add(run, std::memory_order_relaxed);
      file.staleChunks.fetch_add(run, std::memory_order_relaxed);
    }
    i = j;
  }
  result.claimedBytes = claimed;
  counters.discardNs.fetch_add(discardNs, std::memory_order_relaxed);
  counters.passNs.fetch_add(nanosSince(started), std::memory_order_relaxed);
  hook(HookPoint::PASS_END);
  return result;
}

PassResult Engine::reclaimFor(uint64_t needed, uint64_t claim) noexcept {
  switchHeadroom(HeadroomSwitch::REQUIRED);
  counters.admissionAttempts.fetch_add(1, std::memory_order_relaxed);
  PassResult result;
  {
    std::lock_guard<std::mutex> lock(reclaimMu);
    claimWant = claim;
    uint64_t target = std::max(needed, opts.reclaimBatchBytes);
    result = pass(needed, target, true);
    if (result.finishedOnly && result.freedBytes < needed) {
      // Some of it is still pinned, by another reader of the same data. This one turns the clock.
      auto first = result;
      claimWant = claim - std::min(claim, first.claimedBytes);
      result = pass(needed - first.freedBytes, target, true, true);
      result.retiredBytes += first.retiredBytes;
      result.restoredBytes += first.restoredBytes;
      result.freedBytes += first.freedBytes;
      result.claimedBytes += first.claimedBytes;
    }
    claimWant = 0;
    drainClosedLocked(false);
  }
  hook(HookPoint::ADMISSION_RECLAIMED);
  return result;
}

uint64_t Engine::reclaimNow(uint64_t targetBytes, bool force) {
  switchHeadroom(HeadroomSwitch::EXPLICIT);
  std::lock_guard<std::mutex> lock(reclaimMu);
  PassResult result = pass(targetBytes, targetBytes, force);
  drainClosedLocked(false);
  return result.freedBytes;
}

void Engine::settleClosed() {
  std::lock_guard<std::mutex> lock(reclaimMu);
  drainClosedLocked(true);
}

// Frees every closed file no ledger record names any more. A record keeps its file's state alive
// without counting references on the pin path: the price is this scan when a file closes. A file
// whose records were seen stays, findable by its identity, and is looked at again when a ledger that
// names a closed file is released (all == true) or when it is closed again. A state that an open
// revived in the meantime simply leaves the list; it cannot be closed again during the scan, since a
// close waits for reclaimMu. A state with a box whose close is still on its way stays for that close.
void Engine::drainClosedLocked(bool all) noexcept {
  progressGrace();
  FileImpl* list;
  {
    std::lock_guard<std::mutex> lock(closingMu);
    list = closedHead;
    closedHead = nullptr;
  }
  if (!list) return;
  FileImpl* candidates = nullptr;
  FileImpl* kept = nullptr;
  {
    std::lock_guard<std::mutex> lock(filesMu);
    while (list) {
      FileImpl* file = list;
      list = file->closeNext;
      if (file->closeEpoch <= graceDone && (all || !file->pinnedSeen)) {
        file->pinnedMark = false;
        file->closeNext = candidates;
        candidates = file;
      } else {
        file->closeNext = kept;
        kept = file;
      }
    }
  }
  FileImpl* doomed = nullptr;
  if (candidates) {
    scanNodes(false, [&](const Rec& record) {
      FileImpl* file = fileAt(record.file);
      if (file && file->closing.load(std::memory_order_relaxed)) file->pinnedMark = true;
    });
    std::lock_guard<std::mutex> lock(filesMu);
    while (candidates) {
      FileImpl* file = candidates;
      candidates = file->closeNext;
      bool closed = file->closing.load();
      if (closed && !file->boxes && !file->pinnedMark) {
        // No handle, no box, no record, and none can appear: out of the tables under the lock an open needs.
        auto it = byIdentity.find(file->identity);
        if (it != byIdentity.end() && it->second == file) byIdentity.erase(it);
        std::atomic<FileImpl*>* block = slotBlocks[file->pin.id >> kSlotBlockBits].load(std::memory_order_relaxed);
        block[file->pin.id & ((1u << kSlotBlockBits) - 1)].store(nullptr);
        forgetFinished(file->pin.id);
        freeSlots.push_back(file->pin.id);  // Capacity was reserved when the slot was first taken.
        closedFiles.fetch_sub(1);
        file->closeNext = doomed;
        doomed = file;
      } else {
        // Revived, awaited by a late close, or still named by a record.
        file->pinnedSeen = closed && file->pinnedMark;
        file->closeNext = kept;
        kept = file;
      }
    }
  }
  {
    std::lock_guard<std::mutex> lock(closingMu);
    while (kept) {
      FileImpl* file = kept;
      kept = file->closeNext;
      if (!file->closing.load()) {  // Open again: not a closed file any more.
        file->listed = false;
        continue;
      }
      file->closeNext = closedHead;
      closedHead = file;
    }
  }
  uint64_t waitingBytes = 0;
  for (FileImpl* file = closedHead; file; file = file->closeNext) {
    if (file->closeEpoch > graceDone) waitingBytes += file->chargedBytes.load(std::memory_order_relaxed);
  }
  closedGraceBytes.store(waitingBytes, std::memory_order_relaxed);
  while (doomed) {
    FileImpl* file = doomed;
    doomed = file->closeNext;
    destroyFile(file);
  }
}

void Engine::reclaimLoop() noexcept {
  auto backoff = std::chrono::microseconds(0);
  while (!stopping.load()) {
    uint32_t seen = kick.load();
    int waitBank = -1; // Two means both banks: the one-way pressure drain.
    bool needsPass = false;
    PassResult result;
    {
      std::lock_guard<std::mutex> lock(reclaimMu);
      drainClosedLocked(false);
      if ((headroomGate.load() & 1) && !headroomDrained.load()) waitBank = 2;
      else if (gracePending) waitBank = (int)((gracePending - 1) & 1);
      needsPass = reserveLow() && finishDrain();
      // Back up to the reserve in one pass when fills outran the batch: each pass scans every ledger node.
      if (needsPass) {
        auto low = (uint64_t)((int64_t)opts.reclaimReserveBytes - budget.headroom());
        result = pass(low, std::max<uint64_t>(opts.reclaimBatchBytes, low), false);
      }
    }
    if (needsPass) {
      if (result.freedBytes) backoff = std::chrono::microseconds(0);
      else {
        backoff = backoff.count() ? std::min(backoff * 2, std::chrono::microseconds(20000))
                                 : std::chrono::microseconds(200);
        std::this_thread::sleep_for(backoff);
      }
      continue;
    }
    if (opts.testHook && kick.load() == seen) hook(waitBank >= 0 ? HookPoint::HEADROOM_ARM : HookPoint::PRESSURE_ARM);
    sleeping.store(true);
    if (waitBank >= 0) headroomWaiting.store(true);
    // One arm/recheck/wait discipline: an event before arming is observed by this SC predicate
    // check; an event after the check observes the armed flag and changes kick before notifying.
    // A headroom drain or close grace waits on its counts, even if the budget is already low.
    // Every grace seal/completion and drain completion changes kick, including foreground work:
    // a saved bank cannot remain a wait predicate after its full generation or state changed.
    bool waiting = waitBank == 2 ? headroomCount(0) || headroomCount(1)
        : waitBank >= 0 ? headroomCount((uint32_t)waitBank) != 0 : !reserveLow();
    if (waiting && !stopping.load()) {
      // This hook reaches the notification-dependent window only with the sampled sequence current.
      if (opts.testHook && kick.load() == seen) hook(waitBank >= 0 ? HookPoint::HEADROOM_WAIT : HookPoint::PRESSURE_WAIT);
      kick.wait(seen);
    }
    if (waitBank >= 0) headroomWaiting.store(false);
    sleeping.store(false);
  }
}

} // namespace luxir::cache
