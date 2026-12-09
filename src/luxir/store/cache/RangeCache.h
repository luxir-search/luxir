// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include "CacheOptions.h"
#include "luxir/store/CacheCore.h"

namespace luxir::cache {

class Engine;

// The production cache core. One address per file byte: each cached file has an anonymous address
// reservation, positional reads fill fixed chunks of it in place, and unpinned chunks are discarded
// under pressure. Recording pins use the asker's ledger. Headroom requests defer retirement until
// their tickets drain; then one coordinator retires chunks, scans ledgers and discards uncovered bytes.
//
// File handles, ledgers and reads in flight each keep the engine's state alive: any of them may
// outlive the RangeCache object, which then only stops the background coordinator.
//
// Completions (CacheDone). A required slot's callback runs exactly once: before submit() returns, on
// a source thread, or on another submitter's thread that completed a read the slot shared. No lock of
// the core is held, and a completion that falls due while a core is issuing reads on this thread is
// delivered after that issuing has returned, through the engine the slot belongs to; so a callback
// may call tryPin and submit, also for the same file. That is what this core tolerates, not an
// invitation: the contract in CacheCore.h stands, a callback publishes and returns and never waits
// for source I/O.
class RangeCache final : public CacheCore {
  std::shared_ptr<Engine> engine;
public:
  // Cache-owned allocations are under options.capacityBytes; caller-owned scopes are outside it.
  // Bookkeeping (ledgers, record
  // nodes, pin groups, tables, queued work) is also reserved from `metadata` before it is allocated;
  // file data and per-file state from the account given to open(). The constructor throws
  // CacheFullError when the engine's fixed bookkeeping does not fit.
  explicit RangeCache(CacheOptions options = {}, std::shared_ptr<AllocationAccount> metadata = {});
  ~RangeCache() override;  // Stops the background coordinator.
  RangeCache(const RangeCache&) = delete;
  RangeCache& operator=(const RangeCache&) = delete;

  ScopeOwner* admit(const std::shared_ptr<CacheCore>& self, ReadRole role,
      const std::shared_ptr<PinAccount>& account) override;

  // One state per identity for as long as a handle, a ledger record or a read in flight retains it:
  // an open in that time returns the same state, also when no handle was left, and must agree on
  // size. The first open supplies the source and the allocation account the state keeps.
  std::shared_ptr<FileState> open(const ReadIdentity& identity, uint64_t size,
      std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) override;
  // A null account pins without any entitlement accounting. A child shares its parent's pin group: it
  // takes no record and no charge for coverage the parent holds, and its adoption allocates nothing.
  // Root ledgers created separately with one account still share that account's union. Throws
  // CacheFullError when the ledger's own bookkeeping does not fit under the cap, and
  // std::invalid_argument for a parent of another engine, role or account, or one already released.
  std::shared_ptr<Ledger> createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
      std::shared_ptr<Ledger> parent = {}) override;
  std::optional<ReadView> tryPin(Ledger& ledger, FileState& file, ReadExtent extent, PartKind kind) override;
  void submit(Ledger& round, std::span<const CacheRead> required,
      std::span<const CacheRead> advisory, CacheDone done, const ReadContextPtr& context) noexcept override;
  void adopt(Ledger& parent, Ledger& round) noexcept override;
  void release(Ledger& ledger) noexcept override;

  CacheStats stats() const;
  // Runs one coordinator pass now, whatever the headroom, and returns the bytes it freed. With force
  // the pass also retires chunks the clock would still skip.
  uint64_t reclaim(uint64_t targetBytes, bool force = false);
  // Finishes the teardown of every closed file that no ledger record still names.
  void settle();
  // The ledger's nodes and live records, for tests of the memory bound.
  size_t ledgerNodes(const Ledger& ledger) const;
  size_t ledgerRecords(const Ledger& ledger) const;
  // Which of the account buckets an account falls in, for tests that need accounts to share one.
  static size_t accountBucket(const PinAccount* account) noexcept;
};

} // namespace luxir::cache
