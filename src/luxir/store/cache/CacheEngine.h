// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Internal to the cache core: the engine behind RangeCache. Nothing outside store/cache includes this.
//
// The recording pin protocol. A chunk is ABSENT, LOADING, RESIDENT, RETIRED, FREEING or STALE. A pin is a
// record {file, first chunk, last chunk} in a node of the asker's ledger, appended under the lock of
// the ledger's pin group BEFORE the asker looks at the chunk states. The one reclaim coordinator moves
// a batch of victims RESIDENT -> RETIRED, THEN reads how many nodes the node table holds, THEN reads
// every one of them under its published lock. A victim some record covers goes back to RESIDENT; the rest
// go RETIRED -> FREEING, are discarded, and only then become ABSENT and give their charge back. So an
// asker whose record the scan missed appended it after the retirement and sees a state that is not
// RESIDENT: it takes a RETIRED chunk back (the coordinator's move to FREEING then fails and the chunk
// is kept) and reports a miss for anything else. Passes are serialized, which is what makes the
// take-back safe. The retirement, the node count, a node's lock pointer and every state read are
// sequentially consistent operations; the argument needs their single order.
//
// A recorded ItemRead borrows a pooled node outside the ledger. It publishes one or two slots
// under the node's own lock before reading states. The same scan and take-back proof applies to
// each replacement. Unlock after a slot's last use (overwrite or reset) orders those loads before
// a scan that sees the record gone. The node and lock outlive scans delayed across detach and reuse.
//
// Headroom REQUEST roots instead enter a striped generation before validating the gate. Their
// resident checks publish no records: retirement waits for both banks after the one-way switch.
// Closed files wait for their sealed generation even before the pressure switch. CacheHeadroom.cpp
// states the entry/scan argument; all retirement and file teardown pass through that same gate.
// Pin mode is immutable and is distinct from protection ownership: a recording owner may adopt a
// headroom ticket, and a headroom owner may adopt recorded coverage and its charges. Each owner
// releases both kinds of protection after all users and descendants have joined and submissions are gone.
// Children borrow their active parent's protection, as CacheCore requires; there is no early-parent
// release or descendant counter. Ordinary ledgers carry no ticket fields; the parent ownership slot
// carries a ticket control block only after headroom enrollment or adoption. Independent tickets
// move to the adopting ledger without a gap, including from a child into its parent. No parent may
// be released before its children. Pin topology always uses pin.host, never the mutable ownership slot.
//
// Lock order: reclaimMu, then filesMu. A file's loadMu, then a chunk group stripe. An account bucket,
// then a pin group. Cold protection adoption takes protectionMu before any pin group.
// A shard's pool lock is taken alone, or under selfMu when the engine is let go.
// Account calls run under locks and must not call back into the core: PinAccount::charge under the
// pin group's lock; a file's AllocationAccount under that file's loadMu, under filesMu or under
// reclaimMu; and the engine's own AllocationAccount, which every piece of bookkeeping is reserved
// from, under any of the core's locks. No lock is held across a source read, outcome publication or
// PinAccount::release, nor across a test hook except those the hook points name.

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>
#include "CacheOptions.h"
#include "CacheOverflow.h"
#include "PinPath.h"
#include "Headroom.h"
#include "luxir/store/FetchOutcome.h"
#include "luxir/store/ReadServiceQueue.h"

namespace luxir::cache {

inline constexpr uint32_t kShards = 64;
inline constexpr uint32_t kStripes = 1024;
inline constexpr uint32_t kBlockShift = 12;  // Chunks per populated-count block.

class Engine;
class FileImpl;
struct Demand;
struct OverflowRead;
struct OverflowOp;
template <class T> struct ProtectionAllocator;

// Chunks a ledger got past the cache. The handle keeps the file's id, which the views are found by.
struct OverflowView {
  std::shared_ptr<FileState> file;
  std::shared_ptr<void> space;   // See OverflowFiles::Block.
  std::shared_ptr<void> charge;  // See OverflowCharge.
  const char* data;  // Where chunk `first` begins.
  uint32_t first;
  uint32_t last;
};
// One demand's part in an overflow read.
struct OverflowReader {
  std::shared_ptr<OverflowRead> read;  // While a demand has it, somebody waits for the read.
  std::shared_ptr<void> charge;
};
using OverflowViews = std::multimap<uint64_t, OverflowView>;  // By CoverIndex::key. A view handed out never goes early.

// Allocated from the engine's pool of ledger blocks, which also counts it: the engine outlives every
// ledger, whatever happens to the RangeCache object.
class LedgerImpl final : public Ledger {
public:
  Engine* engine;
  // Ownership changes at adoption under protectionMu; its alias names the declared parent. Topology uses pin.host.
  std::shared_ptr<LedgerImpl> parent;
  std::shared_ptr<PinAccount> account;
  uint32_t shard = 0;     // The creating thread's shard: where its group and nodes are pooled.
  ReadRole role;
  bool released = false;  // Released, or adopted by a parent that now owns the nodes.
  bool unrecorded = false; // Immutable pin mode; protection may include either kind after adoption.
  std::unique_ptr<OverflowViews> overflow; // Null until a read of the ledger overflows. Under overflowMu.
#ifndef NDEBUG
  std::atomic<uint64_t> liveSubmissions = 0; // Live submissions borrowing this ledger, for tests.
#endif
  PinLedger pin;
  LedgerImpl(Engine& engine, ReadRole role, std::shared_ptr<PinAccount> account) noexcept
      : engine(&engine), account(std::move(account)), role(role) {}
  ~LedgerImpl() override;  // Releases a ledger its owner forgot, so its pins do not stay forever.
};

// What one ledger block holds: a LedgerImpl and the control block of its shared_ptr. A shard keeps a
// few for the requests its thread serves next; the rest are freed, since nothing else points at them.
inline constexpr size_t kLedgerBlockBytes = (sizeof(LedgerImpl) + 64 + 63) & ~(size_t)63;
inline constexpr uint32_t kPooledLedgers = 64;

// One source read at a time for a run of chunks this fetch moved to LOADING: it publishes them
// resident, or gives them back.
struct Fetch : ReadQueueLink {  // Queued with an op to issue: the file's queue, under loadMu.
  Engine& engine;                    // Kept alive by the handle.
  std::shared_ptr<FileState> handle;  // Keeps the file's cache state alive until the fetch is gone.
  uint32_t first;
  uint32_t count = 0;
  uint32_t asked = 0;      // Chunks some ask wanted; the rest were merged across.
  uint32_t retries = 0;
  uint64_t done = 0;       // Bytes read so far: a source whose op limit is under a chunk needs several ops.
  uint64_t issued = 0;     // Bytes of the op in flight.
  bool wrote = false;      // An op was issued, or a stale chunk taken over: the chunks' memory may hold pages.
  bool advisory = true;    // No required slot waits on it yet; the next op it issues says so. Under loadMu.
  bool adviceOp = false;   // Its op in flight was issued as advice. Under loadMu.
  bool metadata = false;   // Some ask it serves reads metadata. Under loadMu.
  ReadContextPtr context;  // Its starter's, or the first demand's to join it as unissued advice. Under loadMu.
  uint64_t metaBytes = 0;  // Reserved for the fetch and one source work item.
  bool onePass = false;    // Every ask so far was CacheRead::onePass. Under loadMu.
  Fetch* planNext = nullptr;      // The plan that made it, until the plan joins the file's queue.
  std::shared_ptr<FetchOutcome> outcome;  // Shared with demands that joined this fill.
  Fetch(Engine& engine, std::shared_ptr<FileState> handle, uint32_t first) noexcept
      : engine(engine), handle(std::move(handle)), first(first) {}
  void operator()(size_t, std::exception_ptr error) noexcept;
};

class alignas(64) FileImpl final : public FileState {
public:
  PinFile pin;  // Read by every pin; never written after open.

  // Written by fills and evictions from here on, so a new cache line starts.
  alignas(64) uint32_t* blockPopulated = nullptr;  // Populated chunks per block, for the clock hand.
  std::atomic<uint64_t> populatedChunks = 0;       // Resident, retired or stale: what holds memory.
  std::atomic<uint64_t> chargedBytes = 0;          // Data and per-file state charged for this file.
  std::atomic<uint64_t> residentBytes = 0;         // Its share of the engine's resident count.
  std::atomic<uint64_t> staleChunks = 0;           // Its share of the engine's stale count.

  // Loading. All under loadMu.
  std::mutex loadMu;
  std::map<uint32_t, Fetch*> active;  // Fetches queued or in flight, by first chunk.
  ReadServiceQueue queue;      // Fetches with an op to issue, by class and context.
  uint32_t inflight = 0;       // Ops issued and not completed.
  uint32_t adviceInflight = 0; // Of those, ops issued as advice.
  bool hold = false;           // A queue-full retry waits for the next completion of this file.
  std::exception_ptr expired;  // Set once the source proves the file gone: missing chunks stay missing.
  std::shared_ptr<OverflowRead> overflowHead;  // Reads past the cache with ops to issue, linked in turn.
  OverflowRead* overflowTail = nullptr;
  uint32_t overflowInflight = 0;  // Of `inflight`.
  bool overflowTurn = false;      // Fetches and overflow reads take turns.

  // Fixed at open.
  uint32_t concurrency = 1;
  uint32_t readChunks = 1;     // Chunks one fetch may span.
  uint32_t gapChunks = 0;      // Missing chunks a fetch reads through to reach the next run.
  uint64_t maxOpBytes = 0;     // The source's limit for one op when it is under a chunk; else zero.
  uint64_t mapBytes = 0;
  void* meta = nullptr;        // One allocation behind states, ages, summary and blockPopulated.
  uint64_t metaBytes = 0;
  bool metaMapped = false;
  uint32_t queuedBytes = 0;    // Extra source storage reserved once per fetch.
  uint64_t stateCharge = 0;    // What open reserved for this object, its state and its identity.
  ReadIdentity identity;
  std::shared_ptr<ReadSource> source;
  std::shared_ptr<AllocationAccount> account;

  // Lifetime. Under the engine's filesMu unless said otherwise. The state is destroyed only under
  // reclaimMu, after its close grace, when no handle box is left and no ledger record names it.
  std::weak_ptr<FileState> handle;     // What repeated opens share. Empty once the last handle is gone.
  uint32_t handleGeneration = 0;       // Counts the handles made for this state: only the newest one's close marks it.
  uint32_t boxes = 0;                  // Handle boxes made whose close has not yet counted itself out.
  std::atomic<bool> closing = false;   // No handle is alive; records or headroom owners may still name it.
  bool listed = false;                 // In the closed list. Under closingMu.
  bool pinnedSeen = false;             // The last closing scan found a record naming the file. Under reclaimMu.
  uint64_t closeEpoch = 0; // Required close generation plus one; zero after the pressure drain. Under reclaimMu.
  bool pinnedMark = false;             // The running closing scan found one. Under reclaimMu.
  FileImpl* closeNext = nullptr;

  FileImpl() = default;
  ~FileImpl() override;
  // What a file of this size needs for its state, before anything is allocated.
  static uint64_t stateBytes(uint64_t size, uint32_t shift);
  // Reserves the address range and the chunk state. Throws, leaving the destructor to clean up.
  void reserve(const ReadIdentity& identity, uint64_t size, uint32_t shift);
  Fetch* fetchAt(uint32_t chunk) noexcept;
};

struct LoadSubmission;

// What a source's error means for the read that got it.
enum class Failure { TRANSIENT, EXPIRED, OTHER };
Failure classify(const std::exception_ptr& error) noexcept;

// What refused a reservation: the core's cap, an allocation account, or the caller cannot tell.
enum class Refusal : uint8_t { CAP, ACCOUNT, UNKNOWN };

// An ask that can be read past the cache runs so many passes first: one sees a single batch of chunks,
// which can be all pinned. Once a submission went past the cache, its next asks run only one.
inline constexpr uint32_t kPassesBeforeOverflow = 4;

// The reclaim attempts of an asker's required reservations. Each reservation's first attempt runs at
// once. Later ones wait first, for fills to finish, pins to go and other asks to take what they
// reserved, and stop at the engine's admission wait (counted from the asker's first attempt), at the
// request's deadline, or as soon as waiting cannot help. Engine::admitted ends one reservation.
struct Admission {
  uint32_t attempts = 0;        // Of every reservation.
  bool waiting = false;         // The current reservation already had its immediate attempt.
  uint32_t passes = 0;          // Of an ask that can read past the cache: it runs so many and does not wait.
  bool drainBlocked = false;    // The last attempt could not scan, even if the drain has since completed.
  bool retriedRoom = false;     // The current reservation retried once without a pass because room was there.
  uint64_t observedPinned = 0;  // What the last attempt's scan found pinned.
  uint64_t freed = 0;           // What the last attempt's pass gave back.
  // Charge a pass handed to this asker instead of to the budget, which no other ask can take. Its next
  // reservation draws on it first; what is left goes back to the budget with Engine::dropCredit.
  uint64_t credit = 0;
  std::chrono::steady_clock::time_point started;
};

// One required slot of a submit() call, touched only by its owner.
struct Demand {
  static constexpr size_t inlineCapacity = 2;
  static constexpr uint8_t spilled = inlineCapacity + 1;
  using Dependency = std::shared_ptr<FetchOutcome>;
  using Inline = std::array<Dependency, inlineCapacity>;
  using Overflow = std::vector<Dependency, MetaAllocator<Dependency>>;

  std::shared_ptr<FileState> handle;  // Keeps the file's cache state alive through settlement.
  FileImpl* file = nullptr;
  uint64_t offset = 0;
  uint64_t length = 0;
  uint32_t first = 0;      // The protected chunks, slack included.
  uint32_t last = 0;
  Node* node = nullptr;    // Where the slot's pending record sits; null when it needs none.
  uint32_t rec = 0;
  bool promised = false;   // The record holds a promise of room in the parent's index.
  bool metadata = false;   // See isMetadata.
  bool pastCache = false;  // The cache has no room for it: finish() takes it from an overflow read.
  bool exceedsRoom = false;  // See Engine::exceedsRoom.
  bool mustWait = false;     // There was no scratch space for it: it waits for room in the cache.
  uint32_t passes = kPassesBeforeOverflow;  // See Admission::passes.
  const char* overflowData = nullptr;  // Its first chunk, in an overflow view the request already held.
  OverflowReader overflowRead;  // Shared with its neighbours.
  uint8_t inlineSize = 0;  // Number of live inline entries, or spilled when overflow is active.
  Group* group = nullptr;  // The ledger's pin group, whose charge is what the request itself holds.
  Admission admission;     // Shared by fetch planning and settlement.
  std::exception_ptr error;  // The first failure.
  union {  // Distinct fetch outcomes in extent order.
    Inline local = {};
    Overflow overflow;
  };

  Demand() noexcept {}
  Demand(const Demand&) = delete;
  ~Demand() {
    if (inlineSize == spilled) std::destroy_at(&overflow);
    else std::destroy_at(&local);
  }

  std::span<const Dependency> dependencies() const noexcept {
    if (inlineSize == spilled) return overflow;
    return std::span(local.data(), inlineSize);
  }

  void reserveDependency(Budget& budget) {
    if (inlineSize == spilled) {
      if (overflow.size() == overflow.capacity()) overflow.reserve(overflow.size() * 2);
    } else if (inlineSize == inlineCapacity) {
      auto fresh = Overflow(MetaAllocator<Dependency>(budget));
      fresh.reserve(2 * inlineCapacity);
      for (auto& dependency : local) fresh.push_back(std::move(dependency));
      std::destroy_at(&local);
      std::construct_at(&overflow, std::move(fresh));
      inlineSize = spilled;
    }
  }

  void addDependency(const Dependency& dependency) noexcept {
    if (inlineSize == spilled) {
      assert(overflow.size() < overflow.capacity());
      overflow.push_back(dependency);
    } else {
      assert(inlineSize < inlineCapacity);
      local[inlineSize++] = dependency;
    }
  }

  void clearDependencies() noexcept {
    if (inlineSize == spilled) {
      std::destroy_at(&overflow);
      std::construct_at(&local);
    } else {
      for (size_t i = 0; i < inlineSize; ++i) local[i].reset();
    }
    inlineSize = 0;
  }
};

struct PassResult {
  uint64_t retiredBytes = 0;
  uint64_t restoredBytes = 0;  // Found pinned, or taken back by an asker.
  uint64_t freedBytes = 0;
  uint64_t claimedBytes = 0;  // Of freedBytes: kept charged for the asker that ran the pass.
  bool drainBlocked = false;
  bool finishedOnly = false; // What one-pass readers finished with covered the need: the clock stood still.
};

// Where the independently created root ledgers of one pin account find the account's group. A bucket
// is one cache line under its own lock, chosen by the account's address. An account is entered with
// its first root and removed with its last, one of each per request, and an allocator hands a thread
// the same few addresses again and again: a thread mostly comes back to lines no other thread writes.
struct alignas(64) AccountBucket {
  struct Entry {
    PinAccount* account;  // Null: free.
    Group* group;
  };
  static constexpr uint32_t kInline = 3;
  SpinLock mu;
  uint32_t moreCapacity = 0;  // Entries in `more`. Under mu, as all below.
  Entry first[kInline] = {};
  Entry* more = nullptr;      // Where further accounts of the bucket go. Kept until the engine dies.

  Group* find(const PinAccount* account) const noexcept {
    for (const Entry& entry : first) {
      if (entry.account == account) return entry.group;
    }
    for (uint32_t i = 0; i < moreCapacity; ++i) {
      if (more[i].account == account) return more[i].group;
    }
    return nullptr;
  }
  // The account is not present. Throws MetaFull when more room cannot be reserved.
  void insert(PinAccount* account, Group* group, Budget& budget, bool overdraw) {
    for (Entry& entry : first) {
      if (!entry.account) {
        entry = Entry{account, group};
        return;
      }
    }
    for (uint32_t i = 0; i < moreCapacity; ++i) {
      if (!more[i].account) {
        more[i] = Entry{account, group};
        return;
      }
    }
    // The whole new array is reserved: the old one exists until its entries are copied.
    uint32_t grown = moreCapacity ? moreCapacity * 2 : 4;
    uint64_t bytes = (uint64_t)grown * sizeof(Entry);
    if (!budget.tryReserveMeta(bytes) && !(overdraw && budget.tryOverdraftMeta(bytes))) throw MetaFull(bytes);
    Entry* next = new (std::nothrow) Entry[grown]();
    if (!next) {
      budget.releaseMeta(bytes);
      throw std::bad_alloc();
    }
    for (uint32_t i = 0; i < moreCapacity; ++i) next[i] = more[i];
    next[moreCapacity] = Entry{account, group};
    delete[] more;
    budget.releaseMeta((uint64_t)moreCapacity * sizeof(Entry));
    more = next;
    moreCapacity = grown;
  }
  void erase(const PinAccount* account) noexcept {
    for (Entry& entry : first) {
      if (entry.account == account) {
        entry = Entry{nullptr, nullptr};
        return;
      }
    }
    for (uint32_t i = 0; i < moreCapacity; ++i) {
      if (more[i].account == account) {
        more[i] = Entry{nullptr, nullptr};
        return;
      }
    }
  }
};
static_assert(sizeof(AccountBucket) == 64, "an account bucket is one cache line");
inline constexpr uint32_t kAccountBucketBits = 11;

class Engine {
  template <class T> friend struct ProtectionAllocator;
  friend class ItemRecords;
  friend struct LoadSubmission;
  friend void Fetch::operator()(size_t, std::exception_ptr) noexcept;
  struct alignas(64) Shard {
    SpinLock mu;
    std::atomic<Node*> freeNodes = nullptr;    // Pooled nodes. Changed under mu; peeked without it.
    std::atomic<Group*> freeGroups = nullptr;  // Pooled groups, likewise.
    std::atomic<uint32_t> lastDonor = 0;       // The shard that last had spare nodes when this one had none.
    std::atomic<void*> freeLedgers = nullptr;  // Pooled ledger blocks, chained through their first word.
    uint32_t pooledLedgers = 0;                // How many: at most kPooledLedgers. Under mu.
    std::atomic<uint64_t> ledgerCreations = 0; // Creation attempts, updated under mu without a shared RMW.
    int64_t liveLedgers = 0;                   // Ledgers created here and not yet destroyed. Under mu.
    // Item loans by the shard of the thread that took them, which also returns them. Relaxed
    // atomics on the shard's own line: no RMW shared between threads that keep to their shards.
    std::atomic<uint64_t> itemCheckouts = 0, itemDeclines = 0;
    std::atomic<int64_t> itemLoans = 0, itemLoanPeak = 0;
  };
  struct alignas(16) Stripe : SpinLock {};
  // Counters. Relaxed atomics: written on slow paths, read by stats().
  struct Counters {
    std::atomic<uint64_t> fetches = 0, fetchBytes = 0, fetchFailures = 0, fetchRetries = 0, joins = 0, gapBytes = 0;
    std::atomic<uint64_t> advisoryDropped = 0, admissionAttempts = 0, admissionWaits = 0, admissionFailures = 0, rescues = 0;
    std::atomic<uint64_t> passes = 0, passNs = 0, scanNs = 0, discardNs = 0, retiredChunks = 0, restoredChunks = 0;
    std::atomic<uint64_t> discardedChunks = 0, discardFailures = 0, scannedNodes = 0, scannedRecords = 0;
    std::atomic<uint64_t> overflowReads = 0, overflowBytes = 0;
    std::atomic<uint64_t> files = 0, ledgerNodes = 0, ledgerGroups = 0, residentBytes = 0, staleChunks = 0;
  };
  // Stable tables that grow by whole blocks and are read without a lock: file id -> state, node id -> node.
  static constexpr uint32_t kSlotBlockBits = 10;
  static constexpr uint32_t kSlotBlocks = 1024;

  CacheOptions opts;
  uint32_t shift;
  uint64_t pageBytes;
  uint64_t fixedBytes = 0;  // Reserved at construction: this object, the stripes, the account buckets.
  std::shared_ptr<AllocationAccount> metaAccount;

  Budget budget;
  std::atomic<uint64_t> loadingBytes = 0;

  // Files.
  alignas(64) std::mutex filesMu;
  std::unordered_map<ReadIdentity, FileImpl*, ReadIdentityHash> byIdentity;  // Under filesMu.
  std::atomic<std::atomic<FileImpl*>*> slotBlocks[kSlotBlocks];  // Blocks are never freed while the engine lives.
  std::vector<uint32_t> freeSlots;       // Under filesMu.
  std::atomic<uint32_t> slotCount = 0;   // File ids ever handed out.

  // Ledgers.
  Shard shards[kShards];
  std::unique_ptr<AccountBucket[]> accounts;  // 1 << kAccountBucketBits of them.
  std::unique_ptr<Stripe[]> stripes;     // Serialize summary bits against retirement, by file and chunk group.
  std::mutex nodesMu;                    // Serializes additions to the two lists below.
  NodeTable nodes;                       // Every record node, by id; its count is what a pass reads.
  Group* allGroups = nullptr;            // Every group ever created, chained through allNext. Under nodesMu.
  std::atomic<uint64_t> ledgerBlocks = 0;  // Ledger blocks that exist; all are pooled when the engine dies.

  // Lifetime. Ledgers keep the engine alive without a reference count that every thread would write:
  // the engine holds itself until the facade is gone and the shards count no ledger. Once the facade
  // is gone, whoever may be the last user counts itself as leaving before its ledger stops counting,
  // and the last of those to pass selfMu with no ledger left lets the engine go.
  std::mutex selfMu;
  std::shared_ptr<Engine> selfHold;      // Under selfMu.
  std::atomic<bool> stopped = false;     // The facade is gone: no ledger is created any more.
  std::atomic<uint32_t> leaving = 0;     // Callers on their way to letGo().

  // Gate low bit is recording; upper bits are the full generation. A ticket's bank is generation & 1.
  struct alignas(64) HeadroomStripe { std::atomic<uint64_t> count = 0; };
  HeadroomStripe headroomCounts[2][kShards]; // Never reset: full-generation validation rejects delayed entrants.
  std::atomic<uint64_t> headroomGate = 0; // SC admission/close/switch order; recording is sticky.
  std::atomic<bool> headroomDrained = false; // Release-publishes the completed two-bank scan; never clears.
  std::atomic<bool> headroomWaiting = false; // Exit only loads this unless a coordinator is waiting.
  std::atomic<uint64_t> switchedAt = 0; // Steady time before the successful gate CAS, published with its reason.
  std::atomic<uint64_t> drainedAt = 0; // Completion time, published before headroomDrained.
  std::atomic<HeadroomSwitch> switchedWhy = HeadroomSwitch::NONE; // Written only by the successful switcher.
  std::atomic<uint64_t> drainFailures = 0; // Refusals whose reclaim attempt was prevented by the drain.
  uint64_t headroomGap = 0; // Immutable effective switch threshold, including the background reserve.
  uint64_t advisoryFloor = 0; // Immutable: headroom advice leaves to required asks.
  uint64_t gracePending = 0; // Generation plus one of the one sealed close batch. Under reclaimMu.
  uint64_t graceDone = 0; // Highest completed close generation plus one. Under reclaimMu.
  std::atomic<uint64_t> closedGraceBytes = 0; // Last coordinator observation of closed files awaiting grace.
  bool drainHookSeen = false; // Coordinator hook runs once per switch, outside source/account locks.

  uint64_t headroomCount(uint32_t bank) const noexcept;
  bool finishDrain() noexcept; // Under reclaimMu; never waits.
  void progressGrace() noexcept; // Under reclaimMu; serializes close batches, never waits.
  SpinLock protectionMu; // Cold ticket transfer and first recorded group on an unrecorded owner.
  std::shared_ptr<LedgerImpl> adoptTicket(LedgerImpl& parent, LedgerImpl& round) noexcept;
  void attachTicket(LedgerImpl& ledger, HeadroomTicket& ticket);

  // Reclaim. Everything here is under reclaimMu unless it is atomic.
  std::mutex reclaimMu;                  // The coordinator role: one pass or file teardown at a time.
  // The running pass's victims, file id << 32 | chunk, sorted, and for each whether a record covers
  // it. Two arrays of one capacity, replaced together and reserved in full before they are allocated.
  std::unique_ptr<uint64_t[]> victims;
  std::unique_ptr<uint8_t[]> covered;
  size_t victimCount = 0;
  size_t victimCapacity = 0;             // Victims a pass may hold.
  uint64_t passBufferBytes = 0;          // Reserved for the two arrays: what they hold now.
  uint32_t handSlot = 0;                 // The clock hand.
  uint32_t handChunk = 0;
  uint64_t claimWant = 0;                // What the running pass keeps charged for its asker.
  uint64_t claimed = 0;                  // Of that, what it has kept so far.
  std::mutex closingMu;
  FileImpl* closedHead = nullptr;        // Files without handles, not yet destroyed. Under closingMu.
  std::atomic<uint32_t> closedFiles = 0;
  // What one-pass readers finished with, oldest first. A full ring forgets its oldest range, whose
  // chunks then age like any other, so readers of a cache without pressure cost no more than this.
  static constexpr uint32_t kFinishedRanges = 1024;
  struct FinishedRange { uint32_t file, first, last; };
  std::mutex finishedMu;
  std::array<FinishedRange, kFinishedRanges> finished;  // Ring. Under finishedMu, as the next two.
  uint32_t finishedHead = 0;
  uint32_t finishedCount = 0;
  std::atomic<uint64_t> finishedEvictions = 0;
  void selectFinished(uint64_t targetBytes, uint64_t& bytes) noexcept;
  void forgetFinished(uint32_t file) noexcept;  // Before the file's id can be another's.
  bool retire(FileImpl& file, uint32_t chunk, uint64_t& bytes) noexcept;
  std::atomic<uint32_t> stateWaiters = 0;  // Threads waiting for a FREEING chunk's outcome.
  std::atomic<uint32_t> freeSeq = 0;       // Bumped when FREEING chunks change state while someone waits.
  bool background = false; // A coordinator handles the reserve or headroom close grace.
  std::thread reclaimer;
  std::atomic<uint32_t> kick = 0; // Wait sequence: every delivered event changes it before notifying.
  std::atomic<bool> sleeping = false; // SC arm for pressure; followed by a budget recheck before wait.
  std::atomic<bool> stopping = false;

  Counters counters;

  // Budget and admission.
  // Takes from `credit` first, when given: charge a pass handed to the asker. Says what refused.
  bool reserve(FileImpl& file, uint64_t bytes, uint64_t* credit = nullptr, Refusal* refusal = nullptr) noexcept;
  bool overdraft(FileImpl& file, uint64_t bytes) noexcept;  // Per-file state, from the bookkeeping overdraft.
  void unreserve(FileImpl& file, uint64_t bytes) noexcept;
  // With bounded reclaim attempts, then from the overdraft; throws CacheFullError.
  void reserveMeta(uint64_t bytes);
  // A reclaim attempt for a reservation of `needed` bytes that `refusal` refused, after waiting when it
  // is not the reservation's first: false when no attempt should be made and the reservation fails.
  // The pass frees up to `target` and, with `handOff`, keeps what the credit lacks of `needed` charged
  // as the admission's credit. Waiting cannot free what the asker's own request holds: `ownPinned`, and
  // `ownLoading`, fills it claimed that are not issued until it is done planning. No lock may be held.
  bool admit(Admission& admission, uint64_t needed, uint64_t target, bool handOff, Refusal refusal,
             uint64_t ownPinned, uint64_t ownLoading, RequestControl* caller) noexcept;
  void dropCredit(Admission& admission) noexcept {
    budget.release(admission.credit);
    admission.credit = 0;
  }
  // The reservation fit: the next one starts with an immediate attempt; the wait bound carries on.
  void admitted(Admission& admission) noexcept {
    dropCredit(admission);
    admission.waiting = false;
    admission.retriedRoom = false;
  }
  [[noreturn]] void throwFull(uint64_t needed, const Admission& admission);
  bool reserveLow() const noexcept {
    return opts.evict && opts.capacityBytes && opts.reclaimReserveBytes &&
        budget.headroom() < (int64_t)opts.reclaimReserveBytes;
  }
  void maybeKick() noexcept;
  PassResult reclaimFor(uint64_t needed, uint64_t claim = 0) noexcept;

  // Files.
  FileImpl* fileAt(uint32_t id) const noexcept;
  std::shared_ptr<FileState> makeHandle(const std::shared_ptr<Engine>& self, FileImpl* file, uint32_t generation);
  Stripe& stripe(const FileImpl& file, uint32_t group) noexcept {
    return stripes[(file.pin.id * 0x9E3779B1u + group) & (kStripes - 1)];
  }
  void setSummaryLocked(FileImpl& file, uint32_t group) noexcept;
  void publish(FileImpl& file, uint32_t first, uint32_t end, bool onePass) noexcept;
  bool discard(FileImpl& file, uint32_t first, uint32_t count) noexcept;
  void depopulate(FileImpl& file, uint32_t first, uint32_t count) noexcept;
  void destroyFile(FileImpl* file) noexcept;
  void drainClosedLocked(bool all) noexcept;

  // Ledgers.
  static uint32_t threadShard() noexcept;
  enum class NodeGrowth { REQUIRED, OPTIONAL };
  Node* acquireNode(uint32_t home, NodeGrowth growth);
  void recycleNode(Node* node, uint32_t home) noexcept;
  Group* acquireGroupLocked(Shard& shard) noexcept;
  Group* acquireGroup(uint32_t home);
  void recycleGroupLocked(Shard& shard, Group* group) noexcept;
  void appendPending(LedgerImpl& ledger, Demand& demand);
  void dropPending(LedgerImpl& ledger, Demand& demand) noexcept;
  void prepareLedger(LedgerImpl& ledger);
  void absorbLocked(LedgerImpl& into, Group& group, Node* node, uint32_t slot) noexcept;
  std::optional<ReadView> pinSlow(LedgerImpl& ledger, FileImpl& file, const ReadExtent& extent);

  // Loading.
  struct Plan;
  template <class Lock> bool reclaimDemand(Demand& demand, uint64_t needed, uint64_t target, bool handOff,
                                           Refusal refusal, uint64_t ownLoading, Lock& lock,
                                           RequestControl* caller) noexcept;
  void planAsk(FileImpl& file, std::unique_lock<std::mutex>& lock, Plan& plan, uint32_t first, uint32_t last,
               Demand* demand, bool metadata, bool onePass, const ReadContextPtr& context,
               const std::shared_ptr<FileState>& handle, RequestControl* caller);
  void pump(FileImpl& file) noexcept;
  void onRead(Fetch* fetch, std::exception_ptr error) noexcept;
  void failFetch(FileImpl& file, Fetch* fetch, bool inFlight, const std::exception_ptr& error) noexcept;
  void deleteFetch(Fetch* fetch) noexcept;
  bool settle(LedgerImpl& ledger, Demand& demand, CacheResult& result, RequestControl* caller,
              const ReadContextPtr& context) noexcept;
  void waitFreeing(const uint64_t* states, uint32_t chunk) noexcept;
  void wakeFreeing() noexcept;

  // Required reads the cache has no room for. See OverflowFiles.
  OverflowFiles overflow;
  std::mutex overflowMu;  // Every ledger's views. Taken before protectionMu, and no other lock under it.
  std::atomic<uint64_t> overflowLedgers = 0;  // Ledgers with views: without any, nothing looks for one.
  bool refusedForRoom(const std::exception_ptr& error) const noexcept;  // And an overflow read can serve it.
  bool exceedsRoom(const Demand& demand) const noexcept;
  void overflowLater(LedgerImpl& ledger, Demand& demand) noexcept;
  const char* findOverflow(LedgerImpl& ledger, const FileImpl& file, uint32_t first, uint32_t last) noexcept;
  OverflowReader queueOverflow(LedgerImpl& ledger, const Demand& demand, uint32_t last, bool metadata,
                               const ReadContextPtr& context);
  void queueOverflowLocked(FileImpl& file, std::shared_ptr<OverflowRead> read, bool front) noexcept;
  bool pumpOverflow(FileImpl& file, std::unique_lock<std::mutex>& lock) noexcept;
  std::shared_ptr<OverflowRead> expireOverflow(FileImpl& file) noexcept;
  static void releaseOverflowChain(std::shared_ptr<OverflowRead> chain) noexcept;
  std::vector<Demand*> startOverflow(LedgerImpl& ledger, std::span<Demand> demands, bool retry,
                                     RequestControl* caller, const ReadContextPtr& context);
  void refuseOverflow(Demand& demand, const OverflowUnavailable& reason) noexcept;
  bool serveOverflow(LedgerImpl& ledger, Demand& demand, CacheResult& result, RequestControl* caller,
                     const ReadContextPtr& context) noexcept;
  void keepOverflow(LedgerImpl& ledger, std::unique_ptr<OverflowViews> views) noexcept;
  std::unique_ptr<OverflowViews> takeOverflow(LedgerImpl& ledger) noexcept;

  // Reclaim.
  PassResult pass(uint64_t neededBytes, uint64_t targetBytes, bool force, bool clockOnly = false) noexcept;
  void releaseFreed(FileImpl& file, uint64_t bytes) noexcept;  // Under reclaimMu: what a pass frees.
  void selectVictims(uint64_t targetBytes, bool respectAge, uint64_t& bytes, uint64_t& freed) noexcept;
  template <bool Hooks, class Visit> void scanNode(Node* node, Visit&& visit) noexcept;
  template <class Visit> void scanNodes(bool hooks, Visit&& visit) noexcept;
  void reclaimLoop() noexcept;
  void wakeCoordinator() noexcept { kick.fetch_add(1); kick.notify_one(); }
  void growPassBuffers(size_t want) noexcept;  // Between passes. Leaves the buffers as they are when it cannot.
  void hook(HookPoint point) { if (opts.testHook) opts.testHook(point); }

public:
  Engine(CacheOptions options, std::shared_ptr<AllocationAccount> metaAccount);
  uint64_t dataCapacity() const noexcept { return opts.capacityBytes; }
  bool headroomOpen() const noexcept { return !(headroomGate.load() & 1); }
  bool enterHeadroom(HeadroomTicket& ticket); // Cold enrollment after the open-gate check.
  const NodeTable* pinNodes() const noexcept { return &nodes; }
  void leaveHeadroom(uint64_t generation, uint32_t stripe) noexcept;
  void switchHeadroom(HeadroomSwitch reason) noexcept;

  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  void arm(const std::shared_ptr<Engine>& self);  // After construction: lets ledgers keep the engine alive.
  void stop() noexcept;                           // The facade is going: no new ledgers, no background thread.

  std::shared_ptr<FileState> open(const std::shared_ptr<Engine>& self, const ReadIdentity& identity, uint64_t size,
      std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account);
  void closeFile(FileImpl* file, uint32_t generation) noexcept;  // The last handle of that generation is gone.
  // Admission is already decided: a supplied active ticket means headroom; children inherit.
  std::shared_ptr<Ledger> createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
                                       std::shared_ptr<Ledger> parent, HeadroomTicket* ticket = nullptr);
  // The seam's pin is the inline path, then whatever that left to the engine. Nothing else.
  std::optional<ReadView> tryPin(LedgerImpl& ledger, FileImpl& file, const ReadExtent& extent) {
    if (ledger.unrecorded) return pinSlow(ledger, file, extent);
    if (std::optional<ReadView> view = tryPinInline(ledger.pin, file.pin, extent)) return view;
    return pinSlow(ledger, file, extent);
  }
  [[noreturn]] static void throwSizeMismatch();
  SubmitResult submit(LedgerImpl* ledger, std::span<const CacheRead> required, std::span<const CacheRead> advisory,
                      std::span<CacheResult> results, RequestControl* caller = nullptr, const ReadContextPtr& context = {}) noexcept;
  void adopt(LedgerImpl& parent, LedgerImpl& round) noexcept;
  void release(LedgerImpl& ledger) noexcept;
  void forgetLedger(LedgerImpl& ledger) noexcept;  // From its destructor: gives back what it reserved.
  void* newLedgerBlock();
  // A ledger's block goes back to its pool: the last use of the engine on that ledger's behalf. Static,
  // because it may be what lets the engine go.
  static void ledgerGone(Engine* engine, void* block, uint32_t shard) noexcept;
  static void letGo(Engine* engine) noexcept;
  AccountBucket& bucketOf(const PinAccount* account) noexcept { return accounts[bucketIndex(account)]; }

  bool setOverflowDirectory(const std::filesystem::path& path, bool fallback, OverflowLimits limits);
  void onOverflow(OverflowOp& op, std::exception_ptr error) noexcept;  // An overflow read's op completed.
  CacheStats stats() const;
  void finishedReading(FileImpl& file, uint32_t first, uint32_t last) noexcept;
  uint64_t reclaimNow(uint64_t targetBytes, bool force);
  void settleClosed();
  static size_t bucketIndex(const PinAccount* account) noexcept {
    return (size_t)(((uintptr_t)account * 0x9E3779B97F4A7C15ull) >> (64 - kAccountBucketBits));
  }
  static size_t ledgerNodes(const LedgerImpl& ledger);
  static size_t ledgerRecords(const LedgerImpl& ledger);
};

} // namespace luxir::cache
