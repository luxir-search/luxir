// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

namespace luxir::cache {

// Named points of the slow paths, for tests that force an interleaving. No pin group, file or
// registry lock is held except at META_RETURN. PASS, SCAN, CLOSE_MARKED, HEADROOM_SWITCH and HEADROOM_GRACE run with the
// coordinator mutex held: a hook there may pin, submit, adopt and release, but it must not run a
// pass, close a file's last handle, or release a ledger that names a closed file. TICKET_DETACHED
// holds protectionMu: it may pin, but not adopt. META_RETURN may hold any core lock: it must neither
// reenter the core nor throw; a test must choose a lock-free caller before pausing it.
enum class HookPoint : uint8_t {
  PIN_PREPARE,     // Before choosing immutable record topology and growing a node or index; no lock held.
  TICKET_DETACHED, // Ticket adoption has moved the recipient's parent ownership, before restoring its alias.
  META_RETURN,     // Charged bytes returned, before the metadata component of the pressure predicate changes.
  PIN_SLOW,        // tryPin found no coverage in its ledger and has not yet recorded the pin.
  OPEN_BUILT,      // open() looked up its identity, found nothing and built a state it has not yet published.
  CLOSE_BEGIN,     // A handle's last reference is gone; its close has not taken any lock yet.
  CLOSE_MARKED,    // The close marked its state as without a handle; the state is not yet looked at.
  FILL_PUBLISHING,   // Final bytes written; loadMu held, before the first lane becomes resident.
  FILL_PUBLISHED,    // Resident states and summary published; loadMu held.
  PASS_RETIRING,    // Before victim selection takes any chunk-group stripe.
  PASS_RETIRED,    // Victims are retired; the node table is not yet read.
  PASS_SNAPSHOT,   // The node count is read; no ledger node is scanned yet.
  SCAN_LOCK_LOADED, // The scanner has a published lock pointer but has not locked it yet.
  SCAN_NODE,       // One more node has been scanned; others have not.
  PASS_SCANNED,    // Every node is scanned; no victim is resolved yet.
  PASS_FREEING,    // A run of unpinned victims is marked freeing; its memory is not yet discarded.
  PASS_DISCARDED,  // The run's memory is discarded; its chunks are not yet published absent.
  PASS_END,
  HEADROOM_ENTER,  // Before the tentative stripe increment.
  HEADROOM_VALIDATE, // After increment, before validating the full gate generation.
  HEADROOM_SWITCH, // The coordinator observes recording mode, before the drain scan.
  HEADROOM_ARM,    // After a failed drain/grace scan, before arming; no lock is held.
  HEADROOM_WAIT,   // Armed, final count check nonzero, sampled kick current; immediately before wait.
  PRESSURE_ARM,    // Background reserve was sufficient, before arming; no lock is held.
  PRESSURE_WAIT,   // Armed, final reserve check sufficient, sampled kick current; immediately before wait.
  HEADROOM_GRACE,  // A close batch was sealed and the generation advanced; reclaimMu is held.
  ADMISSION_RECLAIMED, // A required admission spent its reclaim attempt; no lock is held.
  RETRY_QUEUED        // A lone transient read was requeued; no lock is held.
};

// What bookkeeping may take over a cap of `capacity` bytes once an overflow directory is set.
constexpr uint64_t overdraftBytes(uint64_t capacity) noexcept {
  return std::max<uint64_t>(capacity / 64, 256 * 1024);
}

// What reads past the cache may take of the disk they go to.
struct OverflowLimits {
  // Held at once. Files that ended may take as much again until the disk frees them. Zero: nothing is
  // read past the cache.
  uint64_t maxBytes = UINT64_MAX;
  uint64_t freeBytes = 0;          // Left free on the disk.
};

struct CacheOptions {
  uint64_t chunkBytes = 64 * 1024;  // Power of two, and a multiple of the page size.
  // Hard cap on everything the core allocates: data, per-file state, and its own bookkeeping
  // (ledgers, record nodes, pin groups, tables, queued work). Zero leaves the cap to the allocation
  // accounts alone, and then no background reserve is kept.
  uint64_t capacityBytes = 0;
  // The part of the cap that file data leaves to the core's bookkeeping, so that a new ledger or a pin
  // of resident bytes does not have to evict, and cannot fail, just because data filled the cap.
  // Bookkeeping beyond it competes with data. Zero: 1/256 of the cap.
  uint64_t bookkeepingReserveBytes = 0;
  bool headroom = true; // REQUEST roots may omit records until the first pressure switch.
  uint64_t headroomReserveBytes = 0; // Zero means capacityBytes / 8; not a second capacity reservation.
  bool evict = true;  // False is the bring-up mode: every cap is enforced and nothing is evicted.
  uint64_t reclaimBatchBytes = 16 * 1024 * 1024;  // Victims one coordinator pass retires.
  // Headroom the background coordinator keeps under capacityBytes. Zero disables background eviction;
  // the headroom coordinator still services pressure drains and closed-file grace periods.
  uint64_t reclaimReserveBytes = 64 * 1024 * 1024;
  // How long a required ask that finds the cap reached keeps reclaiming and waiting for fills, pins
  // and other asks to give room back before it fails, unless its request's deadline comes first. A read
  // that can go past the cache does not wait, unless there is no scratch space for it.
  uint64_t admissionWaitMs = 2000;
  uint32_t restoredSkips = 8;  // Sweeps of the clock hand that pass over a chunk a scan found pinned.
  uint64_t maxReadBytes = 4 * 1024 * 1024;  // Size cap of one source op, merged runs included.
  double mergeAmplification = 1.25;  // Bytes read over bytes asked that a merge across a gap may reach.
  uint64_t mergeGapBytes = 0;  // A gap a merge reads through whatever it amplifies. Zero: the source's.
  uint32_t transientRetries = 3;  // Reissues of one shared fetch whose op reported EAGAIN.
  std::function<void(HookPoint)> testHook;  // Called at each HookPoint when set.
  std::function<bool()> testFailDiscard;    // When set and true, the next discard of chunk memory fails.
};

enum class HeadroomSwitch : uint8_t { NONE, RESERVE, REQUIRED, EXPLICIT };
inline const char* switchName(HeadroomSwitch reason) noexcept {
  switch (reason) {
    case HeadroomSwitch::RESERVE: return "reserve";
    case HeadroomSwitch::REQUIRED: return "required_admission";
    case HeadroomSwitch::EXPLICIT: return "explicit_reclaim";
    default: return "none";
  }
}

// A required ask did not fit: bounded reclaim freed too little, or the headroom drain prevented it.
// With an overflow directory such an ask is read past the cache, and this is left for scratch space that
// is used up or does not work, and for bookkeeping past its overdraft.
class CacheFullError : public std::runtime_error {
  uint64_t neededBytes;
  uint64_t budgetBytes;
  uint64_t chargedBytes;
  uint64_t loadingBytes;
  uint64_t pinnedBytes;
  bool didScan;
  bool drain; // Reclamation was unavailable while unrecorded owners drained.
public:
  CacheFullError(uint64_t needed, uint64_t budget, uint64_t charged, uint64_t loading, uint64_t pinnedObserved,
                 bool scanned, bool draining = false, const std::string& detail = {});
  uint64_t needed() const noexcept { return neededBytes; }
  uint64_t budget() const noexcept { return budgetBytes; }  // Zero when an allocation account refused, not the core.
  uint64_t charged() const noexcept { return chargedBytes; }
  uint64_t loading() const noexcept { return loadingBytes; }
  // Bytes the reclaim attempt retired and found pinned. Observed by that one scan, not a total.
  uint64_t pinnedObserved() const noexcept { return pinnedBytes; }
  bool draining() const noexcept { return drain; }
  bool scanned() const noexcept { return didScan; }  // False when eviction is off or a headroom drain prevented a scan.
};

// A snapshot of counters for tests, measurement and diagnostics. Each field is read on its own.
struct CacheStats {
  bool headroom = false;
  bool draining = false;
  uint64_t headroomReserveBytes = 0;
  uint64_t headroomRequests = 0;
  uint64_t switchTimeNs = 0; // Steady-clock timestamp; zero before switching.
  HeadroomSwitch switchReason = HeadroomSwitch::NONE;
  uint64_t drainNs = 0; // Elapsed while draining, final once drained.
  uint64_t drainAdmissionFailures = 0;
  uint64_t closedGraceBytes = 0;
  uint64_t ledgerCreations = 0; // Debug diagnostics only; no per-ledger release-build counter work.

  uint64_t chargedBytes = 0;      // Everything now charged: data, file state and engine bookkeeping.
  uint64_t peakChargedBytes = 0;
  uint64_t engineBytes = 0;       // Of chargedBytes: the engine's own bookkeeping.
  uint64_t staleChunks = 0;       // Chunks whose memory could not be discarded: charged, not readable.
  uint64_t loadingBytes = 0;
  uint64_t residentBytes = 0;
  uint64_t files = 0;             // File states alive, including ones waiting for records or close grace.
  uint64_t ledgerNodes = 0;       // Ledger and item nodes ever created; idle ones stay pooled.
  uint64_t ledgerGroups = 0;      // Pin groups ever created; idle ones stay pooled.
  uint64_t fetches = 0;           // Source ops completed.
  uint64_t fetchBytes = 0;
  uint64_t fetchFailures = 0;
  uint64_t fetchRetries = 0;
  uint64_t joins = 0;             // Required asks that waited on a fetch another ask started.
  uint64_t gapBytes = 0;          // Bytes read only because a merge crossed them.
  uint64_t advisoryDropped = 0;   // Advice not read: no room, or its context expired while queued.
  uint64_t admissionAttempts = 0; // Reclaim attempts run for a required ask.
  uint64_t admissionWaits = 0;    // Of those, attempts made after waiting for room: the first did not fit.
  uint64_t admissionFailures = 0; // Asks the cache refused, whether or not they were then read past it.
  uint64_t overflowReads = 0;     // Required reads served past the cache.
  uint64_t overflowBytes = 0;     // Source bytes those reads took.
  uint64_t overflowLiveBytes = 0; // Disk space overflow reads hold now. Not charged to the cap.
  uint64_t finishedEvictions = 0; // Chunks retired first because their one-pass reader was done.
  uint64_t rescues = 0;           // Retired chunks an asker took back.
  uint64_t passes = 0;
  uint64_t passNs = 0;
  uint64_t scanNs = 0;
  uint64_t discardNs = 0;
  uint64_t retiredChunks = 0;
  uint64_t restoredChunks = 0;    // Retired chunks a pass kept: pinned or rescued.
  uint64_t discardedChunks = 0;
  uint64_t discardFailures = 0;
  uint64_t scannedNodes = 0;
  uint64_t scannedRecords = 0;
  uint64_t itemCheckouts = 0;        // Item loans taken: one per recording file-bound item read.
  uint64_t itemCheckoutDeclines = 0; // Checkouts refused because no record node could be had.
  uint64_t itemLoans = 0;            // Item loans open now.
  // Sum over pool shards of each shard's peak of open loans: a bound on how many were open at
  // once. Threads keep to their own shard, so with fewer threads than shards it is the sum of
  // each thread's peak.
  uint64_t itemLoanPeak = 0;
};

} // namespace luxir::cache
