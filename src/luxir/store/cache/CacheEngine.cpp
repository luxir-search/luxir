// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheEngine.h"
#include "luxir/store/ReadScope.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <system_error>
#include <unistd.h>

#include "RangeCache.h"
#include "luxir/store/ScopeOwner.h"

namespace luxir::cache {

CacheFullError::CacheFullError(uint64_t needed, uint64_t budget, uint64_t charged, uint64_t loading,
                               uint64_t pinnedObserved, bool scanned, bool draining,
                               const std::string& detail)
    : std::runtime_error(std::string(draining ? "cache full during headroom drain: needed " : "cache full: needed ") + std::to_string(needed) + " bytes, budget " + std::to_string(budget)
          + ", charged " + std::to_string(charged) + ", loading " + std::to_string(loading)
          + (scanned ? ", pinned (observed by one reclaim scan) " + std::to_string(pinnedObserved)
                     : std::string(", pinned not observed: no reclaim scan ran")) + detail),
      neededBytes(needed), budgetBytes(budget), chargedBytes(charged), loadingBytes(loading),
      pinnedBytes(pinnedObserved), didScan(scanned), drain(draining) {}

std::string reservationLimits(int overcommitMode, uint64_t addressSpaceBytes) {
  std::string limits;
  if (overcommitMode == 2) {
    limits = "vm.overcommit_memory=2 (strict accounting) charges each cached file's address reservation, the "
             "size of the file, to the commit limit";
  }
  if (addressSpaceBytes != UINT64_MAX) {
    if (!limits.empty()) limits += "; ";
    limits += "RLIMIT_AS (ulimit -v) is " + std::to_string(addressSpaceBytes) +
              " bytes, and each open cached file reserves address space the size of the file";
  }
  return limits;
}

std::string reservationLimits() {
  int mode = -1;
  if (FILE* f = std::fopen("/proc/sys/vm/overcommit_memory", "r")) {
    if (std::fscanf(f, "%d", &mode) != 1) mode = -1;
    std::fclose(f);
  }
  uint64_t addressSpace = UINT64_MAX;
  struct rlimit limit;
  if (::getrlimit(RLIMIT_AS, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY) addressSpace = (uint64_t)limit.rlim_cur;
  return reservationLimits(mode, addressSpace);
}

namespace {
// ENOMEM from a reservation names the host setting behind it, when one applies.
[[noreturn]] void throwReservationFailed(int error, const char* what, uint64_t bytes) {
  std::string message = std::string(what) + " of " + std::to_string(bytes) + " bytes";
  if (error == ENOMEM) {
    std::string limits = reservationLimits();
    if (!limits.empty()) message += " (" + limits + ")";
  }
  throw std::system_error(error, std::generic_category(), message);
}
} // namespace

// ---- CoverIndex

CoverIndex::Empty CoverIndex::empty;

CoverIndex::Table* CoverIndex::allocate(uint32_t bits) noexcept {
  if (bits > 28) return nullptr;
  size_t bytes = (size_t)tableBytes(bits);
  void* raw = ::operator new(bytes, std::nothrow);
  if (!raw) return nullptr;
  std::memset(raw, 0, bytes);
  Table* fresh = static_cast<Table*>(raw);
  fresh->bits = bits;
  return fresh;
}

void CoverIndex::install(Table* fresh) noexcept {
  Table* current = table.load(std::memory_order_relaxed);
  const Slot* from = current->slots();
  Slot* to = fresh->slots();
  uint32_t mask = (1u << fresh->bits) - 1;
  for (size_t i = 0, end = (size_t)1 << current->bits; i < end; ++i) {
    // Readers may be looking at the old slot: its key and last are read as they read them, one by
    // one. The new table is nobody's yet.
    uint64_t key = from[i].key();
    if (!key) continue;
    uint32_t slot = home(key, fresh->bits);
    while (to[slot].key()) slot = (slot + 1) & mask;
    to[slot].ref = from[i].ref;
    to[slot].setLast(from[i].last(), std::memory_order_relaxed);
    to[slot].setKey(key, std::memory_order_relaxed);
  }
  fresh->used = current->used;
  fresh->older = grown;
  grown = fresh;
  table.store(fresh, std::memory_order_release);
}

uint64_t CoverIndex::release() noexcept {
  table.store(&empty.head, std::memory_order_release);
  uint64_t bytes = 0;
  while (grown) {
    Table* older = grown->older;
    bytes += tableBytes(grown->bits);
    ::operator delete(grown);
    grown = older;
  }
  return bytes;
}

// ---- PinFile

bool PinFile::rangeResidentLarge(uint32_t first, uint32_t last) const noexcept {
  if (last - first < 64) return statesResident(first, last);
  uint32_t groupFirst = (uint32_t)(((uint64_t)first + 63) >> 6);  // Whole groups [groupFirst, groupEnd).
  uint32_t groupEnd = (uint32_t)(((uint64_t)last + 1) >> 6);
  if (groupFirst >= groupEnd) return statesResident(first, last);
  if ((groupFirst << 6) > first && !statesResident(first, (groupFirst << 6) - 1)) return false;
  for (uint32_t group = groupFirst; group < groupEnd;) {
    uint64_t word = loadWord(summary + (group >> 6));
    uint32_t low = group & 63;
    uint32_t high = std::min<uint32_t>(64, low + (groupEnd - group));
    uint64_t mask = (high == 64 ? ~(uint64_t)0 : (((uint64_t)1 << high) - 1)) & ~(((uint64_t)1 << low) - 1);
    if ((word & mask) != mask) {
      // A group without its bit can still be resident: the bit is set again only when someone looks.
      for (uint32_t g = group; g < group + (high - low); ++g) {
        if (!((word >> (g & 63)) & 1) && !groupResident(g)) return false;
      }
    }
    group += high - low;
  }
  return ((uint64_t)groupEnd << 6) > last || statesResident(groupEnd << 6, last);
}

bool PinFile::rangeResidentOrRescue(uint32_t first, uint32_t last) noexcept {
  if (rangeResident(first, last)) return true;
  for (uint64_t c = first; c <= last; ++c) {
    for (;;) {
      uint8_t seen = stateAt(states, c);
      if (seen == RESIDENT) break;
      if (seen != RETIRED) return false;
      if (moveState(states, c, RETIRED, RESIDENT)) {
        rescues->fetch_add(1, std::memory_order_relaxed);
        break;
      }
    }
  }
  return true;
}

// ---- FileImpl

FileImpl::~FileImpl() {
  if (pin.base) ::munmap(pin.base, mapBytes);
  if (meta) {
    if (metaMapped) ::munmap(meta, metaBytes);
    else ::operator delete(meta);
  }
}

namespace {
struct StateLayout {
  uint64_t chunks;
  uint64_t stateWords;
  uint64_t ageBytes;
  uint64_t summaryWords;
  uint64_t blocks;
  uint64_t bytes;
};
StateLayout stateLayout(uint64_t size, uint32_t shift) noexcept {
  StateLayout layout;
  uint64_t chunk = (uint64_t)1 << shift;
  layout.chunks = (size >> shift) + ((size & (chunk - 1)) ? 1 : 0);
  layout.stateWords = (layout.chunks + 7) >> 3;
  layout.ageBytes = (layout.chunks + 7) & ~(uint64_t)7;
  layout.summaryWords = ((layout.chunks >> 6) + 63) >> 6;
  layout.blocks = (layout.chunks + ((uint64_t)1 << kBlockShift) - 1) >> kBlockShift;
  uint64_t blockBytes = (layout.blocks * 4 + 7) & ~(uint64_t)7;
  layout.bytes = layout.stateWords * 8 + layout.ageBytes + layout.summaryWords * 8 + blockBytes;
  return layout;
}
// What an identity costs where it is kept: the string objects and what they hold on the heap.
uint64_t identityBytes(const ReadIdentity& identity) noexcept {
  uint64_t bytes = sizeof(ReadIdentity);
  for (const std::string* part : {&identity.backend, &identity.nameSpace, &identity.incarnation, &identity.version}) {
    if (part->size() >= 16) bytes += part->size() + 1;
  }
  return bytes;
}
} // namespace

uint64_t FileImpl::stateBytes(uint64_t size, uint32_t shift) { return stateLayout(size, shift).bytes; }

void FileImpl::reserve(const ReadIdentity& fileIdentity, uint64_t fileSize, uint32_t chunkShift) {
  identity = fileIdentity;
  pin.size = fileSize;
  pin.shift = chunkShift;
  StateLayout layout = stateLayout(fileSize, chunkShift);
  if (layout.chunks >= 0xffffffffull) throw std::length_error("cached file has too many chunks");
  pin.chunks = (uint32_t)layout.chunks;
  uint64_t page = (uint64_t)::sysconf(_SC_PAGESIZE);
  if (fileSize > ~(uint64_t)0 - page) throw std::length_error("cached file is too large");
  mapBytes = (fileSize + page - 1) & ~(page - 1);
  if (mapBytes) {
    // Address space only: pages appear as reads fill them and go again when a chunk is discarded.
    int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
    void* mapped = ::mmap(nullptr, mapBytes, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (mapped == MAP_FAILED) throwReservationFailed(errno, "cache address reservation", mapBytes);
    pin.base = (char*)mapped;
#ifdef MADV_NOHUGEPAGE
    ::madvise(pin.base, mapBytes, MADV_NOHUGEPAGE);  // A huge page would span chunks that are discarded apart.
#endif
#ifdef MADV_DONTDUMP
    ::madvise(pin.base, mapBytes, MADV_DONTDUMP);
#endif
    uint64_t tail = fileSize - ((uint64_t)(pin.chunks - 1) << chunkShift);
    pin.tailCharge = (uint32_t)((tail + page - 1) & ~(page - 1));
  }
  if (!pin.chunks) return;
  metaBytes = layout.bytes;
  if (metaBytes > 64 * 1024) {
    // Zero pages on demand: the state of a large file costs memory only where chunks are used.
    void* mapped = ::mmap(nullptr, metaBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped == MAP_FAILED) throwReservationFailed(errno, "cache chunk state", metaBytes);
    meta = mapped;
    metaMapped = true;
  } else {
    meta = ::operator new((size_t)metaBytes);
    std::memset(meta, 0, (size_t)metaBytes);
  }
  // Zeroed storage in which four arrays of plain integers begin their lives here, with the zeros as
  // their values: ABSENT and every counter are zero. All later access is through std::atomic_ref, so
  // the arrays never need objects of atomic type.
  char* at = (char*)meta;
  pin.states = startArray<uint64_t>(at, (size_t)layout.stateWords);
  at += layout.stateWords * 8;
  pin.ages = startArray<uint8_t>(at, (size_t)layout.ageBytes);
  at += layout.ageBytes;
  pin.summary = startArray<uint64_t>(at, (size_t)layout.summaryWords);
  at += layout.summaryWords * 8;
  blockPopulated = startArray<uint32_t>(at, (size_t)layout.blocks);
}

Fetch* FileImpl::fetchAt(uint32_t chunk) noexcept {
  auto it = active.upper_bound(chunk);
  assert(it != active.begin());
  --it;
  assert(chunk - it->second->first < it->second->count);
  return it->second;
}

// ---- Engine: construction

uint32_t Engine::threadShard() noexcept {
  static std::atomic<uint32_t> next = 0;
  thread_local uint32_t mine = next.fetch_add(1, std::memory_order_relaxed) & (kShards - 1);
  return mine;
}

Engine::Engine(CacheOptions options, std::shared_ptr<AllocationAccount> account)
    : opts(std::move(options)), metaAccount(std::move(account)) {
  pageBytes = (uint64_t)::sysconf(_SC_PAGESIZE);
  uint64_t chunk = opts.chunkBytes;
  if (chunk < pageBytes || (chunk & (chunk - 1)) || chunk > ((uint64_t)1 << 30)) {
    throw std::invalid_argument("cache chunk size must be a power of two between the page size and 1 GiB");
  }
  if (!(opts.mergeAmplification >= 1.0)) throw std::invalid_argument("cache merge amplification is below one");
  if (!opts.maxReadBytes) throw std::invalid_argument("cache read size must be positive");
  if (!opts.reclaimBatchBytes) opts.reclaimBatchBytes = opts.chunkBytes;
  shift = (uint32_t)__builtin_ctzll(opts.chunkBytes);
  uint64_t floor = opts.bookkeepingReserveBytes ? opts.bookkeepingReserveBytes : opts.capacityBytes / 256;
  budget.configure(opts.capacityBytes, floor, metaAccount.get());
  if (opts.capacityBytes && opts.headroomReserveBytes >= opts.capacityBytes) {
    throw std::invalid_argument("headroom reserve must be below cache capacity");
  }
  headroomGap = opts.capacityBytes ? std::max(opts.reclaimReserveBytes,
      opts.headroomReserveBytes ? opts.headroomReserveBytes : opts.capacityBytes / 8) : 0;
  if (opts.evict && opts.capacityBytes) advisoryFloor = std::min(opts.reclaimReserveBytes, opts.capacityBytes / 16) / 2;
  opts.admissionWaitMs = std::min<uint64_t>(opts.admissionWaitMs, 24ull * 3600 * 1000);
  if (!opts.headroom) { headroomGate.store(1); headroomDrained.store(true); graceDone = UINT64_MAX; }
  for (auto& block : slotBlocks) block.store(nullptr, std::memory_order_relaxed);

  // The engine's own fixed memory is under the cap like everything else, and reserved first.
  size_t victimSlots = (size_t)(opts.reclaimBatchBytes >> shift) + 2;
  uint64_t batchBytes = (uint64_t)victimSlots * (sizeof(uint64_t) + 1);
  fixedBytes = sizeof(Engine) + (uint64_t)kStripes * sizeof(Stripe) + (sizeof(AccountBucket) << kAccountBucketBits);
  if (!budget.tryReserveMeta(fixedBytes)) throwFull(fixedBytes + batchBytes, Admission());
  try {
    stripes.reset(new Stripe[kStripes]);
    accounts.reset(new AccountBucket[(size_t)1 << kAccountBucketBits]);
    growPassBuffers(victimSlots);  // A pass must be able to hold one batch.
    if (victimCapacity < victimSlots) throwFull(fixedBytes + batchBytes, Admission());
    background = opts.headroom || (opts.evict && opts.capacityBytes && opts.reclaimReserveBytes);
    budget.onPressure(this, [](void* owner) noexcept { static_cast<Engine*>(owner)->maybeKick(); },
        opts.testHook ? +[](void* owner) noexcept { static_cast<Engine*>(owner)->hook(HookPoint::META_RETURN); } : nullptr);
    maybeKick();
    if (background) reclaimer = std::thread([this]() noexcept { reclaimLoop(); });
  } catch (...) {
    stripes.reset();
    accounts.reset();
    victims.reset();
    covered.reset();
    budget.releaseMeta(fixedBytes + passBufferBytes);
    throw;
  }
}

void Engine::arm(const std::shared_ptr<Engine>& self) {
  std::lock_guard<std::mutex> lock(selfMu);
  selfHold = self;
}

void Engine::stop() noexcept {
  if (reclaimer.joinable()) {
    stopping.store(true);
    kick.fetch_add(1);
    kick.notify_all();
    reclaimer.join();
  }
  leaving.fetch_add(1);
  stopped.store(true);
  letGo(this);
}

// The caller is counted in `leaving`, which is what keeps the engine alive for it up to the unlock.
void Engine::letGo(Engine* engine) noexcept {
  std::shared_ptr<Engine> last;
  {
    std::lock_guard<std::mutex> lock(engine->selfMu);
    bool idle = true;
    for (Shard& shard : engine->shards) {
      SpinGuard guard(shard.mu);
      if (shard.liveLedgers != 0) {
        idle = false;
        break;
      }
    }
    // A ledger still alive comes here later. With none, another caller on its way here finds the
    // same, so the last one out is the one that lets go.
    if (engine->leaving.fetch_sub(1) == 1 && idle) last.swap(engine->selfHold);
  }
  // `last` goes here, and with it possibly the engine: nothing of it is touched after the unlock.
}

void Engine::ledgerGone(Engine* engine, void* block, uint32_t home) noexcept {
  Shard& shard = engine->shards[home];
  bool mayBeLast = false;
  // Under the shard's lock. stop() says that it stopped and then looks at the counts under these
  // locks: it sees this ledger gone, or this thread sees that it stopped and is counted as leaving
  // before the count can be seen.
  auto leave = [&]() noexcept {
    --shard.liveLedgers;
    mayBeLast = engine->stopped.load();
    if (mayBeLast) engine->leaving.fetch_add(1);
  };
  bool pooled;
  {
    SpinGuard lock(shard.mu);
    pooled = shard.pooledLedgers < kPooledLedgers;
    if (pooled) {
      *static_cast<void**>(block) = shard.freeLedgers.load(std::memory_order_relaxed);
      shard.freeLedgers.store(block, std::memory_order_relaxed);
      ++shard.pooledLedgers;
      leave();
    }
  }
  if (!pooled) {  // The pool has its share: the block goes back to the system while the ledger still counts.
    ::operator delete(block, std::align_val_t(64));
    engine->budget.releaseMeta(kLedgerBlockBytes);
    engine->ledgerBlocks.fetch_sub(1, std::memory_order_relaxed);
    SpinGuard lock(shard.mu);
    leave();
  }
  if (mayBeLast) letGo(engine);
}

void* Engine::newLedgerBlock() {
  reserveMeta(kLedgerBlockBytes);
  void* block = ::operator new(kLedgerBlockBytes, std::align_val_t(64), std::nothrow);
  if (!block) {
    budget.releaseMeta(kLedgerBlockBytes);
    throw std::bad_alloc();
  }
  ledgerBlocks.fetch_add(1, std::memory_order_relaxed);
  return block;
}

Engine::~Engine() {
  if (reclaimer.joinable()) {
    stopping.store(true);
    kick.fetch_add(1);
    kick.notify_all();
    reclaimer.join();
  }
  // Nothing holds the engine any more: no handle, no read in flight, no ledger. So no record names
  // any file, and every state that waited for its records goes now.
  while (closedHead) {
    FileImpl* file = closedHead;
    closedHead = file->closeNext;
    destroyFile(file);
  }
  uint32_t nodeCount = nodes.count.load();
  for (uint32_t id = 0; id < nodeCount; ++id) delete nodes.at(id);
  uint64_t pooled = (uint64_t)nodeCount * sizeof(Node);
  for (auto& block : nodes.blocks) {
    if (std::atomic<Node*>* nodeBlock = block.load(std::memory_order_relaxed)) {
      delete[] nodeBlock;
      pooled += ((uint64_t)sizeof(std::atomic<Node*>)) << NodeTable::kBlockBits;
    }
  }
  while (allGroups) {
    Group* group = allGroups;
    allGroups = group->allNext;
    delete group;
    pooled += sizeof(Group);
  }
  for (size_t i = 0; i < (size_t)1 << kAccountBucketBits; ++i) {
    pooled += (uint64_t)accounts[i].moreCapacity * sizeof(AccountBucket::Entry);
    delete[] accounts[i].more;
  }
  for (Shard& shard : shards) {
    while (void* block = shard.freeLedgers.load(std::memory_order_relaxed)) {
      shard.freeLedgers.store(*static_cast<void**>(block), std::memory_order_relaxed);
      ::operator delete(block, std::align_val_t(64));
    }
  }
  pooled += ledgerBlocks.load() * kLedgerBlockBytes;
  for (auto& block : slotBlocks) {
    if (std::atomic<FileImpl*>* slotBlock = block.load(std::memory_order_relaxed)) {
      delete[] slotBlock;
      pooled += ((uint64_t)sizeof(std::atomic<FileImpl*>)) << kSlotBlockBits;
    }
  }
  pooled += (uint64_t)slotCount.load() * 12;
  // What the reservation below stood for goes first. (This object itself cannot.)
  stripes.reset();
  accounts.reset();
  victims.reset();
  covered.reset();
  std::vector<uint32_t>().swap(freeSlots);
  budget.releaseMeta(pooled + fixedBytes + passBufferBytes);
  assert(budget.meta() == 0);
}

void Engine::throwSizeMismatch() { throw std::invalid_argument("cache: the extent names another file size"); }

void Engine::throwFull(uint64_t needed, const Admission& admission) {
  uint64_t observedPinned = admission.observedPinned;
  bool attempted = admission.attempts != 0;
  bool drainBlocked = admission.drainBlocked;
  counters.admissionFailures.fetch_add(1, std::memory_order_relaxed);
  uint64_t charged = (uint64_t)std::max<int64_t>(0, budget.charged());
  switchHeadroom(HeadroomSwitch::REQUIRED);
  bool draining = drainBlocked || ((headroomGate.load() & 1) && !headroomDrained.load(std::memory_order_acquire)
      && (headroomCount(0) || headroomCount(1)));
  bool scanned = attempted && !draining;
  if (draining) drainFailures.fetch_add(1, std::memory_order_relaxed);
  throw CacheFullError(needed, opts.capacityBytes, charged, loadingBytes.load(), observedPinned, scanned, draining,
                       overflow.brokenReason());
}

// ---- Engine: budget

bool Engine::reserve(FileImpl& file, uint64_t bytes, uint64_t* credit, Refusal* refusal) noexcept {
  uint64_t from = credit ? std::min(*credit, bytes) : 0;
  if (refusal) *refusal = Refusal::CAP;
  if (from < bytes && !budget.tryReserve(bytes - from)) return false;
  if (file.account && !file.account->tryReserve(bytes)) {
    budget.release(bytes - from);
    if (refusal) *refusal = Refusal::ACCOUNT;
    return false;
  }
  if (credit) *credit -= from;
  file.chargedBytes.fetch_add(bytes, std::memory_order_relaxed);
  return true;
}

bool Engine::overdraft(FileImpl& file, uint64_t bytes) noexcept {
  if (!budget.tryOverdraft(bytes)) return false;
  if (file.account && !file.account->tryReserve(bytes)) {
    budget.release(bytes);
    return false;
  }
  file.chargedBytes.fetch_add(bytes, std::memory_order_relaxed);
  return true;
}

void Engine::unreserve(FileImpl& file, uint64_t bytes) noexcept {
  if (!bytes) return;
  if (file.account) file.account->release(bytes);
  budget.release(bytes);
  file.chargedBytes.fetch_sub(bytes, std::memory_order_relaxed);
}

void Engine::reserveMeta(uint64_t bytes) {
  if (budget.tryReserveMeta(bytes)) return;
  Admission admission;
  Refusal refusal = metaAccount && budget.headroom() >= (int64_t)bytes ? Refusal::UNKNOWN : Refusal::CAP;
  while (admit(admission, bytes, bytes, true, refusal, 0, 0, nullptr)) {
    bool byAccount = false;
    bool done = budget.tryReserveMeta(bytes, admission.credit, byAccount);
    dropCredit(admission);
    // Pins can hold the whole cap, and reading past the cache takes bookkeeping too: one pass, then
    // the overdraft, before any wait.
    if (done || budget.tryOverdraftMeta(bytes)) return;
    refusal = byAccount ? Refusal::ACCOUNT : Refusal::CAP;
  }
  if (budget.tryOverdraftMeta(bytes)) return;
  throwFull(bytes, admission);
}

bool Engine::setOverflowDirectory(const std::filesystem::path& path, bool fallback, OverflowLimits limits) {
  if (!overflow.setDirectory(path, fallback, limits)) return false;
  budget.allowOverdraft();
  return true;
}

// Whether the demand's chunks cannot all be pinned at once, however much is evicted: then loading them
// into the cache would only throw out what others use. What the request holds of them counts once.
bool Engine::exceedsRoom(const Demand& demand) const noexcept {
  if (!opts.capacityBytes || !overflow.enabled()) return false;
  uint64_t limit = (uint64_t)std::max<int64_t>(0, budget.dataLimit() - (int64_t)budget.meta());
  uint64_t bytes = demand.file->pin.chargeFor(demand.first, demand.last + 1);
  if (bytes > limit) return true;
  if (!demand.group || !demand.group->account) return false;
  SpinGuard lock(demand.group->mu);
  uint64_t own = demand.group->charged;
  if (bytes <= limit - std::min(limit, own)) return false;
  uint64_t held = (uint64_t)demand.group->cover.held(demand.file->pin.id, demand.first, demand.last) << shift;
  return own + bytes > limit + std::min(bytes, held);
}

bool Engine::admit(Admission& admission, uint64_t needed, uint64_t target, bool handOff, Refusal refusal,
                   uint64_t ownPinned, uint64_t ownLoading, RequestControl* caller) noexcept {
  using Clock = std::chrono::steady_clock;
  if (!opts.evict || admission.drainBlocked) return false;  // A drain refuses by design: it does not wait.
  // An account's refusal is not this cap's to relieve; reclaim lowers the charge both hold, once.
  if (refusal == Refusal::ACCOUNT && admission.waiting) return false;
  auto now = Clock::now();
  if (!admission.attempts) admission.started = now;
  if (admission.waiting) {
    // Waiting helps only while something other than the request itself can give room back: a fill
    // that will finish, a pass that still frees, or pins held by others.
    if (!opts.capacityBytes) return false;
    // Room under the cap when the caller cannot tell what refused: it came back since, so retry once
    // without a pass, or an allocation account refused.
    if (refusal == Refusal::UNKNOWN && budget.headroom() >= (int64_t)needed) {
      return !std::exchange(admission.retriedRoom, true);
    }
    uint64_t room = (uint64_t)std::max<int64_t>(0, budget.dataLimit());
    uint64_t own = ownPinned + ownLoading;
    if (own >= room || needed > room - own) return false;
    uint64_t loading = loadingBytes.load();
    bool othersLoading = loading > ownLoading;
    // Nothing freed and nothing else in flight: wait only for pins the pass saw beyond the request's own.
    // (A pass sees one batch of victims, so a request pinning more than a batch on a cache pinned full
    // can still fail here: the old fast failure.)
    if (!othersLoading && !admission.freed && admission.observedPinned <= ownPinned) return false;
    auto limit = admission.started + std::chrono::milliseconds(opts.admissionWaitMs);
    if (caller) limit = std::min(limit, caller->stopDeadline());
    if (now >= limit) return false;
    if (caller && caller->observe() != RequestControl::StopReason::NONE) return false;
    // Partial credit goes back first: an asker that sleeps holds nothing another could finish with.
    dropCredit(admission);
    if (admission.passes) {
      // Waiting would only decide whether what is read is kept, and the next ask would wait again.
      if (admission.attempts >= admission.passes) return false;
    } else {
      // Background passes and fills run meanwhile; the next attempt runs a pass of its own.
      auto pause = std::chrono::microseconds(100 << std::min<uint32_t>(admission.attempts, 8));
      std::this_thread::sleep_for(std::min<Clock::duration>(pause, limit - now));
      counters.admissionWaits.fetch_add(1, std::memory_order_relaxed);
    }
  }
  admission.waiting = true;
  ++admission.attempts;
  uint64_t claim = handOff ? needed - std::min(admission.credit, needed) : 0;
  PassResult attempt = reclaimFor(target, claim);
  admission.observedPinned = attempt.restoredBytes;
  admission.drainBlocked = attempt.drainBlocked;
  admission.freed = attempt.freedBytes;
  admission.credit += attempt.claimedBytes;
  return true;
}

void Engine::maybeKick() noexcept {
  if (opts.headroom && opts.evict && opts.capacityBytes && budget.headroom() <= (int64_t)headroomGap) {
    switchHeadroom(HeadroomSwitch::RESERVE);
  }
  if (reserveLow() && sleeping.load()) {
    kick.fetch_add(1);
    kick.notify_one();
  }
}

// ---- Engine: files

FileImpl* Engine::fileAt(uint32_t id) const noexcept {
  std::atomic<FileImpl*>* block = slotBlocks[id >> kSlotBlockBits].load(std::memory_order_acquire);
  return block ? block[id & ((1u << kSlotBlockBits) - 1)].load(std::memory_order_acquire) : nullptr;
}

namespace {
template <class Run> struct AtExit {
  Run run;
  ~AtExit() { run(); }
};

// What a file handle really owns: the engine, and the duty to report that the handle is gone. The
// state itself belongs to the engine's tables. Allocated before it is given its file, so a failed
// allocation closes nothing. A state's charge holds the bytes of one box; each further box that
// exists at the same time, because the close of the one before it has not finished, reserves its own.
constexpr uint64_t kHandleBytes = 64;
struct HandleBox {
  std::shared_ptr<Engine> engine;  // File handles and reads in flight may outlive the RangeCache.
  FileImpl* file = nullptr;
  uint32_t generation = 0;
  ~HandleBox() {
    if (file) engine->closeFile(file, generation);
  }
};
} // namespace

std::shared_ptr<FileState> Engine::makeHandle(const std::shared_ptr<Engine>& self, FileImpl* file,
                                              uint32_t generation) {
  std::shared_ptr<HandleBox> box = std::make_shared<HandleBox>();
  box->engine = self;
  box->file = file;
  box->generation = generation;
  ++file->boxes;  // Under filesMu. From here the box's close is certain to come.
  return std::shared_ptr<FileState>(std::move(box), file);
}

std::shared_ptr<FileState> Engine::open(const std::shared_ptr<Engine>& self, const ReadIdentity& identity,
    uint64_t size, std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) {
  if (!source) throw std::invalid_argument("cache open needs a source");
  if (source->size() != size || !(source->identity() == identity)) {
    throw std::invalid_argument("cache open: the source disagrees on identity or size");
  }
  // The one state of an identity, for as long as a handle, a ledger record or a read retains it. A
  // state whose last handle is gone but which records still name is found here and gets a new handle.
  // Sets refused, and returns nothing, when that handle's box finds no room.
  bool overdraw = false;  // The handle's box may take from the bookkeeping overdraft.
  auto existing = [&](bool& refused) -> std::shared_ptr<FileState> {  // Under filesMu.
    auto it = byIdentity.find(identity);
    if (it == byIdentity.end()) return nullptr;
    FileImpl* file = it->second;
    if (file->pin.size != size) throw std::invalid_argument("cache open: conflicting size for one identity");
    if (std::shared_ptr<FileState> live = file->handle.lock()) return live;
    // The handle before this one is gone, but its box may not have finished closing yet.
    bool second = file->boxes != 0;
    if (second && !reserve(*file, kHandleBytes) && !(overdraw && overdraft(*file, kHandleBytes))) {
      refused = true;
      return nullptr;
    }
    std::shared_ptr<FileState> handle;
    try {
      handle = makeHandle(self, file, file->handleGeneration + 1);
    } catch (...) {
      if (second) unreserve(*file, kHandleBytes);
      throw;
    }
    ++file->handleGeneration;  // The old box's close, if it has not run yet, now finds itself stale.
    file->handle = handle;
    if (file->closing.exchange(false)) closedFiles.fetch_sub(1);
    return handle;
  };
  // A reclaim pass cannot run under filesMu: a refused box drops the lock for each attempt, then
  // looks again, since the state may have gone, or gained a handle, meanwhile.
  auto reopen = [&](std::unique_lock<std::mutex>& lock) -> std::shared_ptr<FileState> {
    bool refused = false;
    std::shared_ptr<FileState> found = existing(refused);
    if (!refused) return found;
    Admission admission;
    for (;;) {
      lock.unlock();
      bool again = admit(admission, kHandleBytes, kHandleBytes, false, Refusal::UNKNOWN, 0, 0, nullptr);
      lock.lock();
      if (!again) break;
      refused = false;
      overdraw = true;  // One pass, then the overdraft, before any wait.
      found = existing(refused);
      if (!refused) return found;
    }
    refused = false;
    overdraw = true;
    if (std::shared_ptr<FileState> last = existing(refused); !refused) return last;
    throwFull(kHandleBytes, admission);
  };
  {
    std::unique_lock<std::mutex> lock(filesMu);
    if (std::shared_ptr<FileState> found = reopen(lock)) return found;
  }

  ReadSource::Shape shape = source->shape();

  // Built outside the lock: its reservations may run a reclaim pass. Everything is reserved before
  // it is allocated: the object and its chunk state from the file's account, its place in the file
  // table from the engine's.
  // With 64 bytes for the identity map's node, and the box behind one handle.
  uint64_t charge = sizeof(FileImpl) + FileImpl::stateBytes(size, shift) + 2 * identityBytes(identity) + 64 +
                    kHandleBytes;
  Refusal refusal = Refusal::CAP;
  auto take = [&](uint64_t& credit) noexcept {
    uint64_t from = std::min(credit, charge);
    refusal = Refusal::CAP;
    if (from < charge && !budget.tryReserve(charge - from)) return false;
    if (account && !account->tryReserve(charge)) {
      budget.release(charge - from);
      refusal = Refusal::ACCOUNT;
      return false;
    }
    credit -= from;
    return true;
  };
  auto overdrawn = [&]() noexcept {
    if (!budget.tryOverdraft(charge)) return false;
    if (!account || account->tryReserve(charge)) return true;
    budget.release(charge);
    return false;
  };
  uint64_t none = 0;
  if (!take(none)) {
    Admission admission;
    bool taken = false;
    while (!taken && admit(admission, charge, charge, true, refusal, 0, 0, nullptr)) {
      taken = take(admission.credit);
      dropCredit(admission);
      if (!taken) taken = overdrawn();
    }
    if (!taken) taken = overdrawn();
    if (!taken) throwFull(charge, admission);
  }
  uint64_t slotBytes = 0;  // Engine bookkeeping reserved for the slot this file may add to the table.
  std::unique_ptr<FileImpl> file;
  // A state that was built and not published goes first, then what was reserved for it. Both on the
  // way out of this function, after filesMu is dropped: destroying the state lets go of the caller's
  // source.
  bool discardBuilt = false;
  AtExit unbuilt{[&]() noexcept {
    if (!discardBuilt) return;
    file.reset();
    if (account) account->release(charge);
    budget.release(charge);
    budget.releaseMeta(slotBytes);
  }};
  uint64_t blockBytes = ((uint64_t)sizeof(std::atomic<FileImpl*>)) << kSlotBlockBits;
  try {
    slotBytes = blockBytes + 12;
    try {
      reserveMeta(slotBytes);  // A slot of the free list and, at most, a new block of the table; trimmed below.
    } catch (...) {
      slotBytes = 0;
      throw;
    }
    file.reset(new FileImpl());
    file->reserve(identity, size, shift);
  } catch (...) {
    discardBuilt = true;
    throw;
  }
  file->pin.rescues = &counters.rescues;
  file->pin.nodes = &nodes;
  file->source = std::move(source);
  file->concurrency = std::max<uint32_t>(1, shape.concurrency);
  file->queuedBytes = shape.queuedBytes;
  uint64_t readBytes = opts.maxReadBytes;
  if (shape.preferredBytes && shape.preferredBytes < readBytes) readBytes = shape.preferredBytes;
  if (shape.maxBytes && shape.maxBytes < readBytes) readBytes = shape.maxBytes;
  file->readChunks = (uint32_t)std::max<uint64_t>(1, readBytes >> shift);
  uint64_t gapBytes = opts.mergeGapBytes ? opts.mergeGapBytes : shape.gapBytes;
  file->gapChunks = (uint32_t)std::min<uint64_t>(file->readChunks, gapBytes >> shift);
  // A preference may be rounded up to a chunk. The source's maximum may not: a chunk is then read
  // with several ops and published when the last has completed.
  if (shape.maxBytes && shape.maxBytes < opts.chunkBytes) file->maxOpBytes = shape.maxBytes;
  hook(HookPoint::OPEN_BUILT);

  std::shared_ptr<FileState> handle;
  uint32_t id = 0;
  bool reused = false;
  {
    std::unique_lock<std::mutex> lock(filesMu);
    try {
      // Another open of the identity may have published meanwhile. The size is checked again.
      if (std::shared_ptr<FileState> found = reopen(lock)) {
        discardBuilt = true;
        return found;
      }
      reused = !freeSlots.empty();
      std::atomic<FileImpl*>* newBlock = nullptr;
      if (reused) {
        id = freeSlots.back();
      } else {
        id = slotCount.load(std::memory_order_relaxed);
        if (id >= (kSlotBlocks << kSlotBlockBits)) throw std::length_error("too many cached files");
        // Room for every slot ever handed out, so giving one back can never fail.
        size_t slotsOut = (size_t)id + 1;
        if (freeSlots.capacity() < slotsOut) freeSlots.reserve(std::max(slotsOut, freeSlots.capacity() * 2));
        if (!slotBlocks[id >> kSlotBlockBits].load(std::memory_order_relaxed)) {
          newBlock = new std::atomic<FileImpl*>[1u << kSlotBlockBits]();
        }
      }
      try {
        byIdentity.emplace(identity, file.get());
        try {
          handle = makeHandle(self, file.get(), 1);
        } catch (...) {
          byIdentity.erase(identity);
          throw;
        }
      } catch (...) {
        delete[] newBlock;
        throw;
      }
      // Nothing below can fail. Keep of the bookkeeping reservation what the table now holds.
      uint64_t kept = (reused ? 0 : 12) + (newBlock ? blockBytes : 0);
      budget.releaseMeta(slotBytes - kept);
      slotBytes = 0;
      if (newBlock) slotBlocks[id >> kSlotBlockBits].store(newBlock, std::memory_order_release);
      if (reused) freeSlots.pop_back();
      else slotCount.store(id + 1, std::memory_order_release);
    } catch (...) {
      discardBuilt = true;
      throw;
    }
    FileImpl* raw = file.release();
    raw->pin.id = id;
    raw->account = std::move(account);
    raw->stateCharge = charge;
    raw->chargedBytes.store(charge, std::memory_order_relaxed);
    raw->handleGeneration = 1;
    raw->handle = handle;
    slotBlocks[id >> kSlotBlockBits].load(std::memory_order_relaxed)[id & ((1u << kSlotBlockBits) - 1)].store(raw);
    counters.files.fetch_add(1, std::memory_order_relaxed);
  }
  return handle;
}

// The box of one handle is going. Destroying a state needs reclaimMu, which this holds from before
// it counts its box out to the end: no scan can free the state under the close that is looking at
// it, and a close that arrives late, after a newer handle has come and gone, still finds the state.
void Engine::closeFile(FileImpl* file, uint32_t generation) noexcept {
  hook(HookPoint::CLOSE_BEGIN);
  std::lock_guard<std::mutex> pass(reclaimMu);
  {
    std::lock_guard<std::mutex> lock(filesMu);
    if (--file->boxes) unreserve(*file, kHandleBytes);  // It was a box beside another: its own bytes go.
    if (generation == file->handleGeneration) {
      // The newest handle is gone. The weak handle goes too: it would keep the old control block,
      // and through it the engine, alive for as long as the state waits for its records.
      file->handle.reset();
      file->closing.store(true);
      closedFiles.fetch_add(1);
    }
    if (!file->closing.load()) return;  // A later open gave the state a handle that is alive.
    file->closeEpoch = headroomDrained.load() ? 0 : (headroomGate.load() >> 1) + 1;
    file->pinnedSeen = false;           // What a scan saw before this close says nothing now.
  }
  hook(HookPoint::CLOSE_MARKED);
  {
    std::lock_guard<std::mutex> lock(closingMu);
    if (!file->listed) {
      file->listed = true;
      file->closeNext = closedHead;
      closedHead = file;
    }
  }
  drainClosedLocked(false);
  kick.fetch_add(1);
  kick.notify_one();
}

// The state is out of every table. Unmaps, then gives the charges back: only now the memory is gone.
void Engine::destroyFile(FileImpl* file) noexcept {
  uint64_t bytes = file->chargedBytes.load();
  counters.residentBytes.fetch_sub(file->residentBytes.load(), std::memory_order_relaxed);
  counters.staleChunks.fetch_sub(file->staleChunks.load(), std::memory_order_relaxed);
  std::shared_ptr<AllocationAccount> account = std::move(file->account);
  delete file;
  if (bytes) {
    if (account) account->release(bytes);
    budget.release(bytes);
  }
  counters.files.fetch_sub(1, std::memory_order_relaxed);
}

void Engine::setSummaryLocked(FileImpl& file, uint32_t group) noexcept {
  if (((uint64_t)group << 6) + 64 <= file.pin.chunks && file.pin.groupResident(group)) {
    std::atomic_ref<uint64_t>(file.pin.summary[group >> 6]).fetch_or((uint64_t)1 << (group & 63));
  }
}

// LOADING -> RESIDENT for [first, end). Under the file's loadMu.
void Engine::publish(FileImpl& file, uint32_t first, uint32_t end, bool onePass) noexcept {
  uint8_t age = onePass ? (uint8_t)(kOnePass | 1) : 1;
  for (uint32_t c = first; c < end;) {
    uint32_t group = c >> 6;
    uint32_t groupEnd = (uint32_t)std::min<uint64_t>(end, ((uint64_t)group + 1) << 6);
    SpinGuard lock(stripe(file, group));
    for (uint32_t i = c; i < groupEnd; ++i) {
      std::atomic_ref<uint8_t>(file.pin.ages[i]).store(age, std::memory_order_relaxed);
      moveOwnedState(file.pin.states, i, LOADING, RESIDENT);
    }
    setSummaryLocked(file, group);
    // A group lies in one block.
    std::atomic_ref<uint32_t>(file.blockPopulated[c >> kBlockShift]).fetch_add(groupEnd - c, std::memory_order_relaxed);
    c = groupEnd;
  }
  file.populatedChunks.fetch_add(end - first, std::memory_order_relaxed);
  uint64_t bytes = file.pin.chargeFor(first, end);
  file.residentBytes.fetch_add(bytes, std::memory_order_relaxed);
  counters.residentBytes.fetch_add(bytes, std::memory_order_relaxed);
}

// Gives the chunks' memory back to the system. False when it could not: the pages may still be there.
bool Engine::discard(FileImpl& file, uint32_t first, uint32_t count) noexcept {
  if (opts.testFailDiscard && opts.testFailDiscard()) return false;
  uint64_t offset = (uint64_t)first << shift;
  uint64_t bytes = std::min((uint64_t)count << shift, file.mapBytes - offset);
  return ::madvise(file.pin.base + offset, bytes, MADV_DONTNEED) == 0;
}

void Engine::depopulate(FileImpl& file, uint32_t first, uint32_t count) noexcept {
  for (uint32_t x = 0; x < count; ++x) {
    std::atomic_ref<uint32_t>(file.blockPopulated[(first + x) >> kBlockShift]).fetch_sub(1, std::memory_order_relaxed);
  }
  file.populatedChunks.fetch_sub(count, std::memory_order_relaxed);
}

// ---- Engine: ledgers

// Pools are per shard, and a ledger gives back to the shard it took from. Adoption and release on
// other threads still move nodes and groups between shards, so an empty shard looks at the others
// before it makes a new one: the pools then hold what was live at the peak, not what ever moved.
Node* Engine::acquireNode(uint32_t home, NodeGrowth growth) {
  Shard& shard = shards[home];
  auto take = [](Shard& from) -> Node* {
    if (!from.freeNodes.load(std::memory_order_relaxed)) return nullptr;
    SpinGuard lock(from.mu);
    Node* node = from.freeNodes.load(std::memory_order_relaxed);
    if (node) {
      from.freeNodes.store(node->next, std::memory_order_relaxed);
      node->next = nullptr;
    }
    return node;
  };
  if (Node* node = take(shard)) return node;
  uint32_t donor = shard.lastDonor.load(std::memory_order_relaxed);
  for (uint32_t k = 0; k < kShards; ++k) {
    uint32_t other = (donor + k) & (kShards - 1);
    if (Node* node = take(shards[other])) {
      shard.lastDonor.store(other, std::memory_order_relaxed);
      return node;
    }
  }
  // A new node, and when the table needs one a new block of it: each reserved before it is allocated
  // and kept for the engine's life. The block is reserved and made outside the lock, then offered.
  auto reserve = [&](uint64_t bytes) {
    if (growth == NodeGrowth::OPTIONAL) return budget.tryReserveMeta(bytes);
    reserveMeta(bytes);
    return true;
  };
  uint64_t blockBytes = ((uint64_t)sizeof(std::atomic<Node*>)) << NodeTable::kBlockBits;
  if (!reserve(sizeof(Node))) return nullptr;
  Node* node = new (std::nothrow) Node();
  std::atomic<Node*>* spare = nullptr;
  bool full = false;
  bool entered = false;
  try {
    while (node && !full && !entered) {
      {
        std::lock_guard<std::mutex> lock(nodesMu);
        uint32_t id = nodes.count.load(std::memory_order_relaxed);
        full = id >= (NodeTable::kBlocks << NodeTable::kBlockBits);
        if (full) break;
        std::atomic<Node*>* block = nodes.blocks[id >> NodeTable::kBlockBits].load(std::memory_order_relaxed);
        if (!block && spare) {
          block = spare;
          spare = nullptr;
          nodes.blocks[id >> NodeTable::kBlockBits].store(block, std::memory_order_release);
        }
        if (block) {
          node->id = id;
          block[id & ((1u << NodeTable::kBlockBits) - 1)].store(node, std::memory_order_release);
          // In the table before it can hold a record: a pass that reads the count earlier retired earlier.
          nodes.count.store(id + 1);
          counters.ledgerNodes.fetch_add(1, std::memory_order_relaxed);
          entered = true;
        }
      }
      if (entered || spare) continue;  // Done, or another thread used the place the spare was made for.
      if (!reserve(blockBytes)) break;
      spare = new (std::nothrow) std::atomic<Node*>[1u << NodeTable::kBlockBits]();
      if (!spare) {
        budget.releaseMeta(blockBytes);
        break;
      }
    }
  } catch (...) {
    if (spare) {
      delete[] spare;
      budget.releaseMeta(blockBytes);
    }
    delete node;
    budget.releaseMeta(sizeof(Node));
    throw;
  }
  if (spare) {  // The table got its block from another thread meanwhile.
    delete[] spare;
    budget.releaseMeta(blockBytes);
  }
  if (entered) return node;
  delete node;
  budget.releaseMeta(sizeof(Node));
  if (growth == NodeGrowth::OPTIONAL) return nullptr;
  if (full) throw std::length_error("too many ledger nodes");
  throw std::bad_alloc();
}

void Engine::recycleNode(Node* node, uint32_t home) noexcept {
  Shard& shard = shards[home];
  SpinGuard lock(shard.mu);
  node->next = shard.freeNodes.load(std::memory_order_relaxed);
  shard.freeNodes.store(node, std::memory_order_relaxed);
}

void ResidentBorrow::reset() noexcept {
  if (!node) return;
  SpinGuard lock(group->mu);
  removeRecord(node, slot);
  node = nullptr;
}

std::expected<ReadView, ResidentBorrow::Decline> ResidentBorrow::tryBind(
    PinLedger& ledger, PinFile& file, const ReadExtent& extent, bool entitled) {
  assert(!node && extent.length() && file.nodes == ledger.nodes && file.size == extent.fileSize());
  auto [first, last] = file.protectedChunks(extent.offset(), extent.end());
  ReadView view(file.base + extent.offset(), extent.length());
  if (ledger.holds(file, first, last)) return view;
  if (!entitled || !file.fitsResidentSlot(first, last)) return std::unexpected(Decline::NEEDS_CHARGE);
  SpinGuard lock(ledger.group->mu);
  Node* available = ledger.host->room;  // Only nodes with a free record are on this list.
  if (!available) return std::unexpected(Decline::NEEDS_CHARGE);
  uint32_t at = appendRecord(available, file.id, first, last);
  if (!file.residentOrRescue(first, last)) {
    removeRecord(available, at);
    return std::unexpected(Decline::MISS);
  }
  group = ledger.group;
  node = available;
  slot = at;
  file.touch(first, last);
  return view;
}

bool ItemRecords::tryCheckout(Ledger& native, FileState& file, uint32_t slots) noexcept {
  assert(!node);
  assert(slots == 1 || slots == 2);
  auto* ledger = dynamic_cast<LedgerImpl*>(&native);
  auto* pin = pinFile(file);
  if (!ledger || ledger->unrecorded || ledger->released || !pin || pin->nodes != ledger->pin.nodes) return false;
  engine = ledger->engine;
  home = Engine::threadShard();
  node = engine->acquireNode(home, Engine::NodeGrowth::OPTIONAL);
  auto& shard = engine->shards[home];
  if (!node) {
    shard.itemDeclines.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  shard.itemCheckouts.fetch_add(1, std::memory_order_relaxed);
  int64_t open = shard.itemLoans.fetch_add(1, std::memory_order_relaxed) + 1;
  int64_t peak = shard.itemLoanPeak.load(std::memory_order_relaxed);
  while (open > peak && !shard.itemLoanPeak.compare_exchange_weak(peak, open, std::memory_order_relaxed)) {}
  image = pin;
  SpinGuard guard(node->itemLock);
  assert(!node->lock.load() && !node->used && !node->live && node->freeHead == kNoRec && !node->next);
  node->recs[0] = node->recs[1] = {kNoFile, 0, 0};
  node->used = slots;
  node->lock.store(&node->itemLock);
  return true;
}

const char* ItemRecords::declineScratch() noexcept {
  resetScratch();
  return nullptr;
}

void ItemRecords::reset() noexcept {
  if (!node) return;
  SpinGuard guard(node->itemLock);
  node->recs[0].file = node->recs[1].file = kNoFile;
  published[0].first = published[1].first = UINT32_MAX;
}

ItemRecords::~ItemRecords() {
  if (!node) return;
  {
    SpinGuard guard(node->itemLock);
    node->recs[0].file = node->recs[1].file = kNoFile;
    node->used = 0;
    node->lock.store(nullptr);
  }
  // live and freeHead never participate in a private borrow and still have their pooled values.
  engine->shards[home].itemLoans.fetch_sub(1, std::memory_order_relaxed);
  engine->recycleNode(node, home);
}

Group* Engine::acquireGroupLocked(Shard& shard) noexcept {
  Group* group = shard.freeGroups.load(std::memory_order_relaxed);
  if (group) shard.freeGroups.store(group->next, std::memory_order_relaxed);
  return group;
}

void Engine::recycleGroupLocked(Shard& shard, Group* group) noexcept {
  group->account = nullptr;
  group->ledgers = 0;
  group->next = shard.freeGroups.load(std::memory_order_relaxed);
  shard.freeGroups.store(group, std::memory_order_relaxed);
}

Group* Engine::acquireGroup(uint32_t home) {
  Shard& shard = shards[home];
  {
    SpinGuard lock(shard.mu);
    if (Group* group = acquireGroupLocked(shard)) return group;
  }
  for (uint32_t k = 1; k < kShards; ++k) {
    Shard& other = shards[(home + k) & (kShards - 1)];
    if (!other.freeGroups.load(std::memory_order_relaxed)) continue;
    SpinGuard lock(other.mu);
    if (Group* group = acquireGroupLocked(other)) return group;
  }
  reserveMeta(sizeof(Group));
  Group* group = new (std::nothrow) Group(&budget);
  if (!group) {
    budget.releaseMeta(sizeof(Group));
    throw std::bad_alloc();
  }
  {
    std::lock_guard<std::mutex> lock(nodesMu);
    group->allNext = allGroups;
    allGroups = group;
  }
  counters.ledgerGroups.fetch_add(1, std::memory_order_relaxed);
  return group;
}

namespace {
// Hands allocate_shared the block createLedger already took from the pool, and puts it back when the
// control block dies. Trivial to copy: no reference count is touched on the way.
template <class T> struct LedgerAllocator {
  using value_type = T;
  Engine* engine;
  uint32_t shard;
  void* ready;
  LedgerAllocator(Engine* engine, uint32_t shard, void* ready) noexcept : engine(engine), shard(shard), ready(ready) {}
  template <class U> LedgerAllocator(const LedgerAllocator<U>& other) noexcept
      : engine(other.engine), shard(other.shard), ready(other.ready) {}
  T* allocate(size_t) noexcept {
    static_assert(sizeof(T) <= kLedgerBlockBytes && alignof(T) <= 64, "a ledger and its control block fit one block");
    return static_cast<T*>(ready);
  }
  void deallocate(T* block, size_t) noexcept { Engine::ledgerGone(engine, block, shard); }
  template <class U> bool operator==(const LedgerAllocator<U>& other) const noexcept { return engine == other.engine; }
};
} // namespace

std::shared_ptr<Ledger> Engine::createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
                                             std::shared_ptr<Ledger> parent, HeadroomTicket* inherited) {
  LedgerImpl* up = nullptr;
  if (parent) {
    up = dynamic_cast<LedgerImpl*>(parent.get());
    if (!up || up->engine != this || up->released || up->role != role || up->account != account) {
      throw std::invalid_argument("cache: a child ledger needs a live parent of the same engine, role and pin account");
    }
  }
  bool unrecorded = up ? up->unrecorded : inherited && inherited->active();
  // The ledger's block, and for a root its group and its first node, come from the creating thread's
  // pool under one lock and go back to it, so in the steady state a ledger allocates nothing, reserves
  // nothing, and its memory stays with one core.
  uint32_t home = threadShard();
  Shard& shard = shards[home];
  void* block;
  Group* fresh = nullptr;
  Node* node = nullptr;
  {
    SpinGuard lock(shard.mu);
    block = shard.freeLedgers.load(std::memory_order_relaxed);
    if (block) {
      shard.freeLedgers.store(*static_cast<void**>(block), std::memory_order_relaxed);
      --shard.pooledLedgers;
    }
#ifndef NDEBUG
    shard.ledgerCreations.store(shard.ledgerCreations.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
#endif
    ++shard.liveLedgers;  // From here the engine cannot go; ledgerGone() takes it back.
    if (!up && !unrecorded) {
      fresh = acquireGroupLocked(shard);
      node = shard.freeNodes.load(std::memory_order_relaxed);
      if (node) {
        shard.freeNodes.store(node->next, std::memory_order_relaxed);
        node->next = nullptr;
      }
    }
  }
  auto putBack = [&]() noexcept {
    SpinGuard lock(shard.mu);
    if (fresh) recycleGroupLocked(shard, fresh);
    if (node) {
      node->next = shard.freeNodes.load(std::memory_order_relaxed);
      shard.freeNodes.store(node, std::memory_order_relaxed);
    }
    fresh = nullptr;
    node = nullptr;
  };
  try {
    if (!up && !unrecorded && !fresh) fresh = acquireGroup(home);
    if (!block) block = newLedgerBlock();
  } catch (...) {
    putBack();
    SpinGuard lock(shard.mu);
    if (block) {
      *static_cast<void**>(block) = shard.freeLedgers.load(std::memory_order_relaxed);
      shard.freeLedgers.store(block, std::memory_order_relaxed);
      ++shard.pooledLedgers;
    }
    --shard.liveLedgers;  // The facade is alive, so nothing waits for this count.
    throw;
  }
  std::shared_ptr<LedgerImpl> ledger =
      std::allocate_shared<LedgerImpl>(LedgerAllocator<LedgerImpl>(this, home, block), *this, role, std::move(account));
  ledger->pin.inlinePins = !opts.testHook;
  ledger->pin.nodes = &nodes;
  ledger->shard = home;
  if (unrecorded) {
    ledger->unrecorded = true;
    if (up) ledger->parent = std::static_pointer_cast<LedgerImpl>(std::move(parent));
    else attachTicket(*ledger, *inherited);
    return ledger;
  }
  if (up) {
    // A child shares its parent's entitlement: the same group, the same lock, the same cover set. It
    // reads the parent's index for what the parent holds and is promised room there for adoption.
    Group* group = up->pin.group;
    {
      SpinGuard lock(group->mu);
      ++group->ledgers;
    }
    ledger->pin.group = group;
    ledger->pin.parentIndex = &up->pin.index;
    ledger->pin.host = &up->pin;
    ledger->parent = std::static_pointer_cast<LedgerImpl>(std::move(parent));
    return ledger;
  }
  PinAccount* key = ledger->account.get();
  Group* group = nullptr;
  if (!key) {
    fresh->ledgers = 1;
    group = fresh;
    fresh = nullptr;
  } else {
    // Independent root ledgers of one account find each other through a bucket any thread can reach.
    AccountBucket& bucket = bucketOf(key);
    Admission admission;
    bool overdraw = false;
    while (!group) {
      uint64_t needed = 0;
      try {
        SpinGuard lock(bucket.mu);
        group = bucket.find(key);
        if (!group) {
          bucket.insert(key, fresh, budget, overdraw);
          fresh->account = key;
          fresh->ledgers = 1;  // Nobody can reach the group before the bucket's lock is dropped.
          group = fresh;
          fresh = nullptr;
        } else {
          SpinGuard groupLock(group->mu);
          ++group->ledgers;
        }
      } catch (const MetaFull& full) {
        needed = full.bytes;  // The map could not grow under its lock. Reclaim outside it.
      } catch (...) {
        putBack();
        throw;
      }
      if (group) break;
      if (admission.attempts && !std::exchange(overdraw, true)) continue;  // Before any wait.
      if (!admit(admission, needed, needed, false, Refusal::UNKNOWN, 0, 0, nullptr)) {
        if (!std::exchange(overdraw, true)) continue;
        putBack();
        throwFull(needed, admission);
      }
    }
  }
  ledger->pin.group = group;
  if (node) {  // Ready for the first record. Its lock pointer is set before it can hold one.
    node->lock.store(&group->mu);
    linkNode(ledger->pin, node);
    node = nullptr;
  }
  if (fresh) putBack();  // The account already had its group.
  return ledger;
}

LedgerImpl::~LedgerImpl() {
  if (!released) engine->release(*this);
  engine->forgetLedger(*this);
}

void Engine::forgetLedger(LedgerImpl& ledger) noexcept {
  budget.releaseMeta(ledger.pin.index.release());
}

// Gives the ledger what its next record needs: a node with a free slot, room in its index, and for a
// child room in its parent's index. All of it is acquired outside the group lock, where a reservation
// may run its reclaim attempt. Throws CacheFullError when the memory cannot be had.
void Engine::prepareLedger(LedgerImpl& ledger) {
  Group& group = *ledger.pin.group;
  hook(HookPoint::PIN_PREPARE);
  PinLedger& host = *ledger.pin.host; // Immutable topology; parent ownership may change at adoption.
  bool needNode;
  uint32_t ownBits = 0;
  uint32_t parentBits = 0;
  {
    SpinGuard lock(group.mu);
    needNode = !host.room;
    if (!ledger.pin.index.roomFor(1)) {
      ownBits = ledger.pin.index.bitsToGrow();
      if (!ownBits) ledger.pin.index.useFirst();
    }
    if (ledger.pin.parentIndex && !ledger.pin.parentIndex->roomFor(1)) {
      parentBits = ledger.pin.parentIndex->bitsToGrow();
      if (!parentBits) ledger.pin.parentIndex->useFirst();
    }
  }
  if (needNode) {
    Node* fresh = acquireNode(ledger.shard, NodeGrowth::REQUIRED);
    fresh->lock.store(&group.mu);
    bool linked;
    {
      SpinGuard lock(group.mu);
      linked = !host.room;
      if (linked) linkNode(host, fresh);
    }
    if (!linked) {  // Another thread of the ledger made room first.
      fresh->lock.store(nullptr);
      recycleNode(fresh, ledger.shard);
    }
  }
  auto grow = [&](CoverIndex& index, uint32_t bits) {
    uint64_t bytes = CoverIndex::tableBytes(bits);
    reserveMeta(bytes);
    CoverIndex::Table* fresh = CoverIndex::allocate(bits);
    if (!fresh) {
      budget.releaseMeta(bytes);
      throw std::bad_alloc();
    }
    bool installed;
    {
      SpinGuard lock(group.mu);
      installed = index.bitsToGrow() == bits;
      if (installed) index.install(fresh);
    }
    if (!installed) {  // Another thread grew it meanwhile.
      ::operator delete(fresh);
      budget.releaseMeta(bytes);
    }
  };
  if (ownBits) grow(ledger.pin.index, ownBits);
  if (parentBits) grow(*ledger.pin.parentIndex, parentBits);
}

// Puts a required slot's record in the ledger's log, with the room its settling will need: a slot of
// its own index, and for a child a slot of the parent's. The record protects its chunks from the
// moment the group lock is dropped; whether they are resident is the caller's next question.
void Engine::appendPending(LedgerImpl& ledger, Demand& demand) {
  Group& group = *ledger.pin.group;
  for (;;) {
    {
      SpinGuard lock(group.mu);
      Node* head = ledger.pin.host->room;
      if (head && ledger.pin.index.promise()) {
        if (!ledger.pin.parentIndex || ledger.pin.parentIndex->promise()) {
          demand.node = head;
          demand.rec = appendRecord(head, demand.file->pin.id, demand.first, demand.last);
          demand.promised = ledger.pin.parentIndex != nullptr;
          return;
        }
        ledger.pin.index.unpromise(1);
      }
    }
    prepareLedger(ledger);
  }
}

// Group lock held. Takes a pending record out again, with the room it held.
void Engine::dropPending(LedgerImpl& ledger, Demand& demand) noexcept {
  removeRecord(demand.node, demand.rec);
  ledger.pin.index.unpromise(1);
  if (demand.promised) ledger.pin.parentIndex->unpromise(1);
  demand.node = nullptr;
}

// What the inline path left to the engine: a wrong size, a miss, a ledger whose pins a test watches,
// or memory that has to be found. It holds no step of the pin itself: it calls pinResident() again
// and, when that step asks for memory, provides it.
std::optional<ReadView> Engine::pinSlow(LedgerImpl& ledger, FileImpl& file, const ReadExtent& extent) {
  if (file.pin.nodes != &nodes || ledger.engine != this) {
    throw std::invalid_argument("cache: the ledger or the file belongs to another cache");
  }
  if (extent.fileSize() != file.pin.size) throwSizeMismatch();
  if (ledger.unrecorded) return tryPinHeadroom(&nodes, file.pin, extent);
  ChunkRange range = chunksOf(file.pin, extent.offset(), extent.protectedLength());  // Not empty: that was answered.
  Admission admission;
  admission.passes = overflow.enabled() ? kPassesBeforeOverflow : 0;
  for (;;) {
    hook(HookPoint::PIN_SLOW);
    try {
      PinStep step = pinResident(ledger.pin, file.pin, range);
      if (step == PinStep::DONE) return ReadView(file.pin.base + extent.offset(), (size_t)extent.length());
      if (step == PinStep::MISS) return std::nullopt;
      prepareLedger(ledger);  // A node, or a larger index.
    } catch (const MetaFull& full) {
      // The account's cover set could not grow under the lock. Reclaim outside it.
      if (!admit(admission, full.bytes, full.bytes, false, Refusal::UNKNOWN, 0, 0, nullptr)) {
        if (admission.passes) return std::nullopt;  // A miss: the required read that follows can overflow.
        throwFull(full.bytes, admission);
      }
    }
  }
}

// Group locks held. One record of an adopted round becomes the parent's: dropped when the parent's
// own record already covers it, folded into the parent's record when it only reaches further, and
// otherwise entered in the parent's index. Nothing is allocated: a child was promised its entries'
// room when it pinned, and a round that was not a child is indexed only as far as there is room.
void Engine::absorbLocked(LedgerImpl& into, Group& group, Node* node, uint32_t at) noexcept {
  Rec record = node->recs[at];
  uint64_t key = CoverIndex::key(record.file, record.first);
  CoverIndex::Slot* slot = into.pin.index.find(key);
  if (slot) {
    Rec& older = nodes.record(slot->ref);
    if (older.last >= record.last) {
      // The parent's own record keeps every chunk held and charged; this one only repeated it.
      if (group.account) group.cover.remove(record.file, record.first, record.last);
      removeRecord(node, at);
    } else {
      // The parent's record takes over the chunks only this one held. That moves their protection to
      // another node while a pass may be between the two: it may have read the parent's node before
      // the record grew and may read this one after its record is gone. So, as for any pin: put the
      // coverage in place, then look. A chunk that pass retired is taken back here, and since this
      // record held it until now, none can have gone further than retired.
      uint32_t from = older.last + 1;
      if (group.account) group.cover.remove(record.file, record.first, older.last);
      older.last = record.last;
      CoverIndex::extend(slot, record.last, slot->ref);
      removeRecord(node, at);
      bool held = fileAt(record.file)->pin.residentOrRescue(from, record.last);
      assert(held);
      (void)held;
    }
    return;
  }
  if (into.pin.index.roomFor(1)) {
    into.pin.index.fill(into.pin.index.probe(key), key, record.last, (node->id << kNodeSlotBits) | at);
  }
}

void Engine::adopt(LedgerImpl& parent, LedgerImpl& round) noexcept {
  if (&parent == &round || round.released) return;
  if (parent.engine != this || round.engine != this || parent.released || parent.role != round.role
      || parent.account != round.account || (round.parent && round.parent.get() != &parent)) {
    std::fputs("luxir cache: adopt() across engines, roles, pin accounts or parents\n", stderr);
    std::abort();
  }
  if (auto views = takeOverflow(round)) keepOverflow(parent, std::move(views));
  auto keepParent = adoptTicket(parent, round);
  if (!round.pin.group) {
    round.released = true;
    round.parent.reset();
    return;
  }
  if (parent.unrecorded) {
    // Independent recorded donors can arrive concurrently at an unrecorded parent. Publish its
    // first group once; ordinary headroom child adoption returned above and takes no lock here.
    SpinGuard protection(protectionMu);
    if (!parent.pin.group) {
      SpinGuard lock(round.pin.group->mu);
      parent.pin.group = round.pin.group;
      ++parent.pin.group->ledgers;
    }
  }
  Group* into = parent.pin.group;
  Group* from = round.pin.group;
  Node* idle = nullptr;
  into->mu.lock();
  if (from != into) from->mu.lock();
  if (round.pin.parentIndex) {
    // The promises cover records the child wrote into the parent's nodes.
    parent.pin.index.unpromise(round.pin.promises);
    round.pin.promises = 0;
    round.pin.index.each([&](CoverIndex::Slot& entry) {
      auto* node = nodes.at(entry.ref >> kNodeSlotBits);
      if (node->host == &parent.pin) {
        absorbLocked(parent, *into, node, entry.ref & ((1u << kNodeSlotBits) - 1));
      }
    });
  }
  // A child can own nodes through earlier adoptions. Transfer their records here, including any
  // that did not fit in the donor's index.
  if ((round.pin.room || round.pin.full) && !parent.pin.index.roomFor(0)) parent.pin.index.useFirst();
  while (Node* node = round.pin.room ? round.pin.room : round.pin.full) {
    for (uint32_t i = 0; i < node->used; ++i) {
      if (node->recs[i].file != kNoFile) absorbLocked(parent, *into, node, i);
    }
    unlinkNode(node);
    if (!node->live) {
      node->used = 0;
      node->freeHead = kNoRec;
      node->lock.store(nullptr);
      node->next = idle;
      idle = node;
    } else {
      // The node keeps its record IDs when ownership and the group's lock change.
      if (from != into) node->lock.store(&into->mu);
      linkNode(parent.pin, node);
    }
  }
  if (from == into) --into->ledgers;
  else from->ledgers = 0;
  if (from != into) from->mu.unlock();
  into->mu.unlock();
  round.released = true;
  round.pin.group = nullptr;
  round.pin.index.forget();
  while (idle) {
    Node* next = idle->next;
    recycleNode(idle, round.shard);
    idle = next;
  }
  if (from != into) {
    Shard& shard = shards[round.shard];
    SpinGuard lock(shard.mu);
    recycleGroupLocked(shard, from);
  }
  round.parent.reset();
}

void Engine::release(LedgerImpl& ledger) noexcept {
  if (ledger.released) return;
  ledger.released = true;
  takeOverflow(ledger);
  Group* group = ledger.pin.group;
  ledger.pin.group = nullptr;
  if (!group) { ledger.parent.reset(); return; }
  PinAccount* account = group->account;
  uint64_t freed = 0;
  // A closed file waits for the records that name it. Looked at before and after the records go, so a
  // close that scanned this ledger in between is not left waiting.
  bool watching = closedFiles.load() != 0;
  bool namesClosed = false;
  bool recycle = false;  // The group has no ledger left.
  Node* chain = nullptr;
  {
    SpinGuard lock(group->mu);
    if (ledger.pin.parentIndex) {
      // A child that was not adopted: its records come out of the parent's nodes, one per entry of
      // its index, and the room it was promised in the parent's index is free again.
      ledger.pin.parentIndex->unpromise(ledger.pin.promises);
      ledger.pin.promises = 0;
      ledger.pin.index.each([&](CoverIndex::Slot& entry) {
        Node* node = nodes.at(entry.ref >> kNodeSlotBits);
        uint32_t at = entry.ref & ((1u << kNodeSlotBits) - 1);
        Rec record = node->recs[at];
        FileImpl* file = fileAt(record.file);
        if (account) {
          CoverSet::Delta delta = group->cover.remove(record.file, record.first, record.last);
          freed += file->pin.chargeFor(delta, record.last);
        }
        if (watching && file->closing.load(std::memory_order_relaxed)) namesClosed = true;
        removeRecord(node, at);
      });
    }
    bool alone = account && group->ledgers == 1;  // Nothing else of the account retains anything.
    while (Node* node = ledger.pin.room ? ledger.pin.room : ledger.pin.full) {
      if ((account && !alone) || watching) {
        for (uint32_t i = 0; i < node->used; ++i) {
          const Rec& record = node->recs[i];
          if (record.file == kNoFile) continue;
          FileImpl* file = fileAt(record.file);
          if (account && !alone) {
            CoverSet::Delta delta = group->cover.remove(record.file, record.first, record.last);
            freed += file->pin.chargeFor(delta, record.last);
          }
          if (watching && file->closing.load(std::memory_order_relaxed)) namesClosed = true;
        }
      }
      unlinkNode(node);
      node->used = 0;
      node->live = 0;
      node->freeHead = kNoRec;
      node->lock.store(nullptr, std::memory_order_release);
      node->next = chain;
      chain = node;
    }
    if (alone) {
      freed = group->charged;
      group->cover.clear();
    }
    group->charged -= freed;
    // A group without an account ends with its last ledger; a child of an accounted root just leaves.
    if (!account) recycle = --group->ledgers == 0;
    else if (ledger.pin.parentIndex) --group->ledgers;
    ledger.pin.index.forget();
  }
  if (freed) account->release(freed);
  if (account && !ledger.pin.parentIndex) {  // A root: the account leaves its bucket with the group's last ledger.
    AccountBucket& bucket = bucketOf(account);
    SpinGuard lock(bucket.mu);
    SpinGuard groupLock(group->mu);
    recycle = --group->ledgers == 0;
    if (recycle) bucket.erase(account);
  }
  {
    Shard& shard = shards[ledger.shard];
    SpinGuard lock(shard.mu);
    while (chain) {
      Node* next = chain->next;
      chain->next = shard.freeNodes.load(std::memory_order_relaxed);
      shard.freeNodes.store(chain, std::memory_order_relaxed);
      chain = next;
    }
    if (recycle) recycleGroupLocked(shard, group);
  }
  if (namesClosed || (!watching && closedFiles.load() != 0)) {
    std::lock_guard<std::mutex> lock(reclaimMu);
    drainClosedLocked(true);
  }
  ledger.parent.reset();
}

size_t Engine::ledgerNodes(const LedgerImpl& ledger) {
  if (!ledger.pin.group) return 0;
  SpinGuard lock(ledger.pin.group->mu);
  size_t count = 0;
  for (auto* head : {ledger.pin.room, ledger.pin.full}) {
    for (Node* node = head; node; node = node->next) ++count;
  }
  return count;
}

size_t Engine::ledgerRecords(const LedgerImpl& ledger) {
  if (!ledger.pin.group) return 0;
  SpinGuard lock(ledger.pin.group->mu);
  size_t count = ledger.pin.promises;  // The child's records in its parent's nodes.
  for (auto* head : {ledger.pin.room, ledger.pin.full}) {
    for (Node* node = head; node; node = node->next) count += node->live;
  }
  return count;
}

CacheStats Engine::stats() const {
  CacheStats s;
  auto get = [](const std::atomic<uint64_t>& value) { return value.load(std::memory_order_relaxed); };
  s.headroom = !(headroomGate.load() & 1);
  s.draining = !s.headroom && !headroomDrained.load(std::memory_order_acquire);
  s.headroomRequests = headroomCount(0) + headroomCount(1);
  s.headroomReserveBytes = headroomGap;
  s.switchTimeNs = switchedAt.load(std::memory_order_acquire);
  s.switchReason = switchedWhy.load(std::memory_order_relaxed);
  uint64_t end = drainedAt.load(std::memory_order_relaxed);
  if (!end) end = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  if (s.switchTimeNs && end >= s.switchTimeNs) s.drainNs = end - s.switchTimeNs;
  s.drainAdmissionFailures = drainFailures.load(std::memory_order_relaxed);
  s.closedGraceBytes = closedGraceBytes.load(std::memory_order_relaxed);
#ifndef NDEBUG
  for (const auto& shard : shards) s.ledgerCreations += shard.ledgerCreations.load(std::memory_order_relaxed);
#endif
  int64_t loans = 0;
  for (const auto& shard : shards) {
    s.itemCheckouts += shard.itemCheckouts.load(std::memory_order_relaxed);
    s.itemCheckoutDeclines += shard.itemDeclines.load(std::memory_order_relaxed);
    loans += shard.itemLoans.load(std::memory_order_relaxed);
    s.itemLoanPeak += (uint64_t)shard.itemLoanPeak.load(std::memory_order_relaxed);
  }
  s.itemLoans = (uint64_t)std::max<int64_t>(0, loans);
  s.chargedBytes = (uint64_t)std::max<int64_t>(0, budget.charged());
  s.peakChargedBytes = (uint64_t)std::max<int64_t>(0, budget.peak());
  s.engineBytes = budget.meta();
  s.staleChunks = get(counters.staleChunks);
  s.loadingBytes = loadingBytes.load();
  s.residentBytes = get(counters.residentBytes);
  s.files = get(counters.files);
  s.ledgerNodes = get(counters.ledgerNodes);
  s.ledgerGroups = get(counters.ledgerGroups);
  s.fetches = get(counters.fetches);
  s.fetchBytes = get(counters.fetchBytes);
  s.fetchFailures = get(counters.fetchFailures);
  s.fetchRetries = get(counters.fetchRetries);
  s.joins = get(counters.joins);
  s.gapBytes = get(counters.gapBytes);
  s.advisoryDropped = get(counters.advisoryDropped);
  s.admissionAttempts = get(counters.admissionAttempts);
  s.admissionWaits = get(counters.admissionWaits);
  s.admissionFailures = get(counters.admissionFailures);
  s.overflowReads = get(counters.overflowReads);
  s.overflowBytes = get(counters.overflowBytes);
  s.overflowLiveBytes = overflow.liveBytes();
  s.rescues = get(counters.rescues);
  s.finishedEvictions = get(finishedEvictions);
  s.passes = get(counters.passes);
  s.passNs = get(counters.passNs);
  s.scanNs = get(counters.scanNs);
  s.discardNs = get(counters.discardNs);
  s.retiredChunks = get(counters.retiredChunks);
  s.restoredChunks = get(counters.restoredChunks);
  s.discardedChunks = get(counters.discardedChunks);
  s.discardFailures = get(counters.discardFailures);
  s.scannedNodes = get(counters.scannedNodes);
  s.scannedRecords = get(counters.scannedRecords);
  return s;
}

// ---- The inline path's way in, and RangeCache

void throwForeignExtent(const NodeTable* nodes, const PinFile& file) {
  if (file.nodes != nodes) throw std::invalid_argument("cache: file belongs to another cache");
  Engine::throwSizeMismatch();
}

PinFile* pinFile(FileState& state) noexcept {
  FileImpl* file = dynamic_cast<FileImpl*>(&state);
  return file ? &file->pin : nullptr;
}

PinLedger* pinLedger(Ledger& ledger) noexcept {
  LedgerImpl* impl = dynamic_cast<LedgerImpl*>(&ledger);
  return impl && !impl->unrecorded ? &impl->pin : nullptr;
}

#ifndef NDEBUG
uint64_t ledgerLiveSubmissions(Ledger& ledger) noexcept {
  return static_cast<LedgerImpl&>(ledger).liveSubmissions.load(std::memory_order_relaxed);
}
#endif

namespace {
// The recording allocation stays at the pre-headroom size and contains no ticket state.
class RecordedScope final : public ScopeOwner {
public:
  RecordedScope(const std::shared_ptr<CacheCore>& core, Engine& engine, ReadRole role,
                const std::shared_ptr<PinAccount>& account)
      : ScopeOwner(core, engine.createLedger(role, account, {})) {
    pin = &static_cast<LedgerImpl&>(*ledger).pin;
  }
  const NodeTable* pinNodes() const noexcept override { return pin->nodes; }
  ~RecordedScope() override {
    auto& held = static_cast<LedgerImpl&>(*ledger);
    held.engine->release(held);
  }
};
static_assert(sizeof(RecordedScope) == sizeof(ScopeOwner));

class HeadroomScope final : public ScopeOwner {
  Engine* engine; // The base's core keeps it alive through ledger and ticket destruction.
  HeadroomTicket ticket; // Moves into ledger protection on the first required miss.
  std::atomic<bool> ready = false; // Release-publishes one materialization to concurrent first misses.
public:
  HeadroomScope(const std::shared_ptr<CacheCore>& core, Engine& engine, HeadroomTicket ticket)
      : ScopeOwner(core, {}), engine(&engine), ticket(std::move(ticket)) {
    pin = nullptr;
    residentNodes = engine.pinNodes();
  }
  ~HeadroomScope() override { if (ledger) engine->release(static_cast<LedgerImpl&>(*ledger)); }
  const NodeTable* pinNodes() const noexcept override { return engine->pinNodes(); }
  const std::shared_ptr<Ledger>& getLedger(ReadRole role, const std::shared_ptr<PinAccount>& account) override {
    if (!ready.load(std::memory_order_acquire)) {
      std::lock_guard lock(mutex);
      if (!ledger) {
        ledger = engine->createLedger(role, account, {}, &ticket);
        ready.store(true, std::memory_order_release);
      }
    }
    return ledger;
  }
  std::optional<ReadView> tryPin(FileState& state, ReadExtent extent, PartKind) override {
    return tryPinResident(residentNodes, static_cast<FileImpl&>(state).pin, extent);
  }
  void advise(std::span<const CacheRead> reads, RequestControl* caller,
              const ReadContextPtr& context) noexcept override {
    engine->submit(nullptr, {}, reads, {}, caller, context);
  }
};
// In the caller's storage when given, else on the heap.
template <class Owner, class... Args>
ScopeOwner* place(ReadOwnerStorage* storage, Args&&... args) {
  static_assert(sizeof(Owner) <= sizeof(ReadOwnerStorage) && alignof(Owner) <= alignof(ReadOwnerStorage));
  if (storage) return new (storage->bytes) Owner(std::forward<Args>(args)...);
  return new Owner(std::forward<Args>(args)...);
}
// Enrollment, ticket construction and its unwind state are absent from the closed-gate path.
[[gnu::noinline]] ScopeOwner* admitHeadroom(const std::shared_ptr<CacheCore>& core, Engine& engine, ReadRole role,
                                           const std::shared_ptr<PinAccount>& account, ReadOwnerStorage* storage) {
  HeadroomTicket ticket;
  if (engine.enterHeadroom(ticket)) return place<HeadroomScope>(storage, core, engine, std::move(ticket));
  return place<RecordedScope>(storage, core, engine, role, account);
}
ScopeOwner* admitOwner(const std::shared_ptr<CacheCore>& self, Engine& engine, ReadRole role,
                       const std::shared_ptr<PinAccount>& account, ReadOwnerStorage* storage) {
  if (role == ReadRole::REQUEST && engine.headroomOpen()) return admitHeadroom(self, engine, role, account, storage);
  return place<RecordedScope>(storage, self, engine, role, account);
}
}

ScopeOwner* RangeCache::admit(const std::shared_ptr<CacheCore>& self, ReadRole role,
                            const std::shared_ptr<PinAccount>& account) {
  return admitOwner(self, *engine, role, account, nullptr);
}
ScopeOwner* RangeCache::admitInto(const std::shared_ptr<CacheCore>& self, ReadRole role,
                                  const std::shared_ptr<PinAccount>& account, ReadOwnerStorage& storage) {
  return admitOwner(self, *engine, role, account, &storage);
}

RangeCache::RangeCache(CacheOptions options, std::shared_ptr<AllocationAccount> metadata)
    : engine(std::make_shared<Engine>(std::move(options), std::move(metadata))) {
  engine->arm(engine);
}

RangeCache::~RangeCache() { engine->stop(); }

bool RangeCache::setOverflowDirectory(const std::filesystem::path& path, bool fallback, OverflowLimits limits) {
  return engine->setOverflowDirectory(path, fallback, limits);
}

uint64_t RangeCache::dataCapacity() const noexcept { return engine->dataCapacity(); }

uint64_t RangeCache::chunkBytes(FileState& file) const noexcept {
  return static_cast<FileImpl&>(file).pin.chunkBytes();
}

uint64_t RangeCache::readThroughBytes(FileState& file) const noexcept {
  auto& impl = static_cast<FileImpl&>(file);
  return (uint64_t)impl.gapChunks << impl.pin.shift;
}

std::shared_ptr<FileState> RangeCache::open(const ReadIdentity& identity, uint64_t size,
    std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) {
  return engine->open(engine, identity, size, std::move(source), std::move(account));
}

std::shared_ptr<Ledger> RangeCache::createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
                                                 std::shared_ptr<Ledger> parent) {
  if (!parent && role == ReadRole::REQUEST && engine->headroomOpen()) {
    HeadroomTicket ticket;
    engine->enterHeadroom(ticket);
    return engine->createLedger(role, std::move(account), {}, &ticket);
  }
  return engine->createLedger(role, std::move(account), std::move(parent));
}

std::optional<ReadView> RangeCache::tryPin(Ledger& ledger, FileState& file, ReadExtent extent, PartKind) {
  return engine->tryPin(static_cast<LedgerImpl&>(ledger), static_cast<FileImpl&>(file), extent);
}

SubmitResult RangeCache::submit(Ledger& round, std::span<const CacheRead> required,
    std::span<const CacheRead> advisory, std::span<CacheResult> results, RequestControl* caller,
    const ReadContextPtr& context) noexcept {
  return engine->submit(static_cast<LedgerImpl*>(&round), required, advisory, results, caller, context);
}

void RangeCache::adopt(Ledger& parent, Ledger& round) noexcept {
  engine->adopt(static_cast<LedgerImpl&>(parent), static_cast<LedgerImpl&>(round));
}

void RangeCache::release(Ledger& ledger) noexcept { engine->release(static_cast<LedgerImpl&>(ledger)); }

CacheStats RangeCache::stats() const { return engine->stats(); }
uint64_t RangeCache::reclaim(uint64_t targetBytes, bool force) { return engine->reclaimNow(targetBytes, force); }
void RangeCache::finishedReading(FileState& file, ReadExtent extent) noexcept {
  auto& impl = static_cast<FileImpl&>(file);
  if (!extent.length()) return;
  engine->finishedReading(impl, (uint32_t)(extent.offset() >> impl.pin.shift), (uint32_t)((extent.end() - 1) >> impl.pin.shift));
}
void RangeCache::settle() { engine->settleClosed(); }
size_t RangeCache::accountBucket(const PinAccount* account) noexcept { return Engine::bucketIndex(account); }
size_t RangeCache::ledgerNodes(const Ledger& ledger) const {
  return Engine::ledgerNodes(static_cast<const LedgerImpl&>(ledger));
}
size_t RangeCache::ledgerRecords(const Ledger& ledger) const {
  return Engine::ledgerRecords(static_cast<const LedgerImpl&>(ledger));
}
size_t RangeCache::parkedWaitersForTests(FileState& input) const {
  auto& file = static_cast<FileImpl&>(input);
  std::lock_guard lock(file.loadMu);
  size_t count = 0;
  for (auto& [first, fetch] : file.active) count += fetch->outcome->parkedCountForTests();
  return count;
}

} // namespace luxir::cache
