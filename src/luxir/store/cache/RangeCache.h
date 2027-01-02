// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <memory>
#include <string>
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
// A completed fill publishes its outcome independently of the owning round. Only the owner
// finishes required slots or discards their pending protection.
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
  // Where required reads go that the cache cannot admit (see OverflowFiles). The first directory set
  // stays, except that a fallback gives way to one that is none. Without one, such a read fails with
  // CacheFullError. True when the path is newly in use.
  bool setOverflowDirectory(const std::filesystem::path& path, bool fallback = false, OverflowLimits limits = {});
  uint64_t dataCapacity() const noexcept override;
  uint64_t readThroughBytes(FileState& file) const noexcept override;
  uint64_t chunkBytes(FileState& file) const noexcept override;

  ScopeOwner* admit(const std::shared_ptr<CacheCore>& self, ReadRole role,
      const std::shared_ptr<PinAccount>& account) override;
  ScopeOwner* admitInto(const std::shared_ptr<CacheCore>& self, ReadRole role,
      const std::shared_ptr<PinAccount>& account, ReadOwnerStorage& storage) override;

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
  SubmitResult submit(Ledger& round, std::span<const CacheRead> required,
      std::span<const CacheRead> advisory, std::span<CacheResult> results, RequestControl* caller = nullptr,
      const ReadContextPtr& context = {}) noexcept override;
  void adopt(Ledger& parent, Ledger& round) noexcept override;
  void release(Ledger& ledger) noexcept override;
  void finishedReading(FileState& file, ReadExtent extent) noexcept override;

  CacheStats stats() const;
  // Runs one coordinator pass now, whatever the headroom, and returns the bytes it freed. With force
  // the pass also retires chunks the clock would still skip.
  uint64_t reclaim(uint64_t targetBytes, bool force = false);
  // Finishes the teardown of every closed file that no ledger record still names.
  void settle();
  // The ledger's nodes and live records, for tests of the memory bound.
  size_t ledgerNodes(const Ledger& ledger) const;
  size_t ledgerRecords(const Ledger& ledger) const;
  size_t parkedWaitersForTests(FileState& file) const;
  // Which of the account buckets an account falls in, for tests that need accounts to share one.
  static size_t accountBucket(const PinAccount* account) noexcept;
};

// Each open cached file reserves address space the size of the file. MAP_NORESERVE keeps that free
// of commit charge under heuristic overcommit, and cgroup memory limits count only the pages reads
// fill. Two host settings count the reservation itself, and then opening a large index fails with
// ENOMEM: strict overcommit (vm.overcommit_memory=2), and an address space limit (RLIMIT_AS). Says
// which of them applies, or nothing when neither does. overcommitMode is -1 when unknown;
// addressSpaceBytes is UINT64_MAX when unlimited.
std::string reservationLimits(int overcommitMode, uint64_t addressSpaceBytes);
// The same for this process, from /proc/sys/vm/overcommit_memory and getrlimit(RLIMIT_AS).
std::string reservationLimits();

} // namespace luxir::cache
