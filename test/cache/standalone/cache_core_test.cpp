// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Tests of the production cache through the CacheCore interface. The isolated executable owns
// its allocator replacements.
//
// Ordering tests force named steps, either reentrantly or with another thread held at a hook.
// Stress tests add repeated concurrent pins, adoption and reclamation.

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <random>
#include <semaphore>
#include <string>
#include <thread>
#include <vector>
#include <gtest/gtest.h>
#include "TestSupport.h"
#include "luxir/store/CacheRound.h"
#include "luxir/store/FetchOutcome.h"
#include "luxir/store/PreadReadSource.h"
#include "luxir/store/cache/CoverSet.h"
#include "luxir/store/cache/PinPath.h"
#include "luxir/store/cache/RangeCache.h"
#include "luxir/store/ScopeOwner.h"

#include <sys/mman.h>
#include <unistd.h>

using namespace luxir;
using namespace luxir::cache;
using namespace luxir::cachetest;

// Counts this thread's allocations through operator new while a test asks for it: "allocates
// nothing" is checked against the allocator, not against an account.
// (The replacements pair malloc with free, which GCC cannot see through once they are inlined.)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
thread_local bool countingNews = false;
thread_local size_t newCalls = 0;
// The same replacements can refuse one allocation, by its number among those counted: every heap
// allocation of the core goes through operator new, so every one of them can be made to fail.
thread_local long failNewAt = -1;  // While counting: the allocation with this number fails. Negative: none.
static bool refuseNew() noexcept {
  if (!countingNews) return false;
  return (long)newCalls++ == failNewAt;
}
// And they can say how much of what one thread allocated since some moment is still allocated: while
// that thread tracks, its allocations are kept in a small table by address, with the size asked for.
// For single-threaded stretches of a test only.
thread_local bool trackingNews = false;
struct TrackedNew {
  void* at;
  size_t size;
};
static TrackedNew trackedNews[8192];
static size_t trackedCount = 0;      // Entries in use.
static uint64_t trackedBytes = 0;    // Their sizes.
static bool trackedOverflow = false;
static void startTrackingNews() noexcept {
  trackedCount = 0;
  trackedBytes = 0;
  trackedOverflow = false;
  for (auto& entry : trackedNews) entry.at = nullptr;
  trackingNews = true;
}

static void* track(void* memory, std::size_t size) noexcept {
  if (!trackingNews || !memory) return memory;
  for (TrackedNew& entry : trackedNews) {
    if (entry.at) continue;
    entry = TrackedNew{memory, size};
    ++trackedCount;
    trackedBytes += size;
    return memory;
  }
  trackedOverflow = true;
  return memory;
}
static void untrack(void* memory) noexcept {
  if (!trackedCount || !memory) return;
  for (TrackedNew& entry : trackedNews) {
    if (entry.at != memory) continue;
    trackedBytes -= entry.size;
    --trackedCount;
    entry.at = nullptr;
    return;
  }
}
void* operator new(std::size_t size) {
  if (refuseNew()) throw std::bad_alloc();
  if (void* memory = std::malloc(size ? size : 1)) return track(memory, size);
  throw std::bad_alloc();
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  if (refuseNew()) return nullptr;
  return track(std::malloc(size ? size : 1), size);
}
void* operator new(std::size_t size, std::align_val_t align) {
  if (refuseNew()) throw std::bad_alloc();
  size_t alignment = (size_t)align;
  if (void* memory = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment)) {
    return track(memory, size);
  }
  throw std::bad_alloc();
}
void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
  if (refuseNew()) return nullptr;
  size_t alignment = (size_t)align;
  return track(std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment), size);
}
static void freeNew(void* memory) noexcept {
  untrack(memory);
  std::free(memory);
}
// The array forms too: left to the library they reach the functions above, but a sanitizer puts its
// own in their place, and then an array allocation of the core would be neither counted nor refused.
void* operator new[](std::size_t size) { return operator new(size); }
void* operator new[](std::size_t size, const std::nothrow_t& tag) noexcept { return operator new(size, tag); }
void* operator new[](std::size_t size, std::align_val_t align) { return operator new(size, align); }
void* operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t& tag) noexcept {
  return operator new(size, align, tag);
}
void operator delete[](void* memory) noexcept { freeNew(memory); }
void operator delete[](void* memory, std::size_t) noexcept { freeNew(memory); }
void operator delete[](void* memory, std::align_val_t) noexcept { freeNew(memory); }
void operator delete[](void* memory, std::size_t, std::align_val_t) noexcept { freeNew(memory); }
void operator delete[](void* memory, const std::nothrow_t&) noexcept { freeNew(memory); }
void operator delete[](void* memory, std::align_val_t, const std::nothrow_t&) noexcept { freeNew(memory); }
void operator delete(void* memory) noexcept { freeNew(memory); }
void operator delete(void* memory, std::size_t) noexcept { freeNew(memory); }
void operator delete(void* memory, std::align_val_t) noexcept { freeNew(memory); }
void operator delete(void* memory, std::size_t, std::align_val_t) noexcept { freeNew(memory); }
void operator delete(void* memory, const std::nothrow_t&) noexcept { freeNew(memory); }
void operator delete(void* memory, std::align_val_t, const std::nothrow_t&) noexcept { freeNew(memory); }

namespace {

constexpr uint64_t kChunk = 4096;

class CacheCoreTest : public testing::Test {
protected:
  void SetUp() override {
    if (::sysconf(_SC_PAGESIZE) != (long)kChunk) {
      GTEST_SKIP() << "The cache tests require 4 KiB pages";
    }
  }
};

CacheOptions smallOptions() {
  CacheOptions options;
  options.headroom = false;
  options.chunkBytes = kChunk;
  options.reclaimReserveBytes = 0;  // No background thread: every pass in these tests is explicit.
  return options;
}

using Slot = CacheResult;

// Exercise the core seam directly with an existing ledger, including independent root ledgers.
struct Round {
  std::vector<Slot> slots;
  SubmissionHandle pending;

  explicit Round(size_t count) : slots(count) {}

  void submit(CacheCore& core, Ledger& ledger, std::span<const CacheRead> reads,
              std::span<const CacheRead> advice = {}) {
    auto submitted = core.submit(ledger, reads, advice, slots);
    if (submitted.error) for (auto& slot : slots) slot.error = submitted.error;
    pending = std::move(submitted.pending);
  }
  void wait() {
    if (!pending) return;
    for (size_t i = 0; i < slots.size(); ++i) pending->finish(i, slots[i]);
    pending.reset();
  }
};

struct Fixture {
  std::function<void(HookPoint)> onHook;
  std::shared_ptr<CapAllocation> alloc = std::make_shared<CapAllocation>();   // File data and per-file state.
  std::shared_ptr<CapAllocation> engine = std::make_shared<CapAllocation>();  // The engine's own bookkeeping.
  std::unique_ptr<RangeCache> cache;

  explicit Fixture(CacheOptions options = smallOptions(), bool hooked = true) {
    // With a hook installed every pin that is not a hit goes through the engine's slow path, where the
    // hook can see it; without one the same pin runs inline.
    if (hooked) options.testHook = [this](HookPoint point) { if (onHook) onHook(point); };
    cache = std::make_unique<RangeCache>(std::move(options), engine);
  }
  uint64_t charged() const { return alloc->used.load() + engine->used.load(); }
  std::shared_ptr<FileState> open(const std::shared_ptr<GateSource>& source) {
    return cache->open(source->identity(), source->size(), source, alloc);
  }
  std::shared_ptr<Ledger> ledger(std::shared_ptr<PinAccount> account = nullptr, ReadRole role = ReadRole::REQUEST) {
    return cache->createLedger(role, std::move(account));
  }
  static CacheRead want(const std::shared_ptr<FileState>& file, const GateSource& source, uint64_t offset, uint64_t length) {
    return CacheRead{file, ReadExtent(source.size(), offset, length), PartKind::DOCS};
  }
  std::optional<ReadView> tryPin(Ledger& ledger, const std::shared_ptr<FileState>& file, const GateSource& source,
                                 uint64_t offset, uint64_t length) {
    return cache->tryPin(ledger, *file, ReadExtent(source.size(), offset, length), PartKind::DOCS);
  }
  Slot pin(Ledger& ledger, const std::shared_ptr<FileState>& file, const GateSource& source, uint64_t offset,
           uint64_t length) {
    Round round(1);
    CacheRead read = want(file, source, offset, length);
    round.submit(*cache, ledger, std::span(&read, 1));
    round.wait();
    return round.slots[0];
  }
  // Loads [offset, offset + length) and leaves it resident and unpinned.
  void warm(const std::shared_ptr<FileState>& file, const GateSource& source, uint64_t offset, uint64_t length) {
    auto scratch = ledger();
    Slot slot = pin(*scratch, file, source, offset, length);
    EXPECT_TRUE(!slot.error);
    cache->release(*scratch);
  }
};

// What an engine with these options charges before any file or ledger exists.
uint64_t engineOverhead(CacheOptions options) {
  options.capacityBytes = 0;
  options.reclaimReserveBytes = 0;
  RangeCache probe(options);
  return probe.stats().chargedBytes;
}

bool viewOk(const Slot& slot, uint64_t offset, uint64_t length) {
  return !slot.error && slot.view.size() == length && checkPattern(slot.view.data(), offset, length);
}

template <class E> bool failedWith(const std::exception_ptr& error) {
  if (!error) return false;
  try {
    std::rethrow_exception(error);
  } catch (const E&) {
    return true;
  } catch (...) {
    return false;
  }
}

// ---- Addresses, slack, the basic round trip

TEST_F(CacheCoreTest, miss_load_hit) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("basic", kChunk * 40 + 100);
  auto file = fx.open(source);
  auto pins = std::make_shared<CountingPins>();
  auto ledger = fx.ledger(pins);
  EXPECT_TRUE(!fx.tryPin(*ledger, file, *source, 5000, 300));
  EXPECT_EQ(source->ops(), (uint64_t)0);  // tryPin issues no I/O.
  Slot loaded = fx.pin(*ledger, file, *source, 5000, 300);
  EXPECT_TRUE(viewOk(loaded, 5000, 300));
  EXPECT_EQ((uintptr_t)loaded.view.data() % 16, (uintptr_t)(5000 % 16));
  EXPECT_EQ(pins->held.load(), kChunk);
  auto again = fx.tryPin(*ledger, file, *source, 5000, 300);
  EXPECT_TRUE(again && again->data() == loaded.view.data());
  EXPECT_EQ(pins->held.load(), kChunk);  // Coverage the ledger holds costs nothing more.
  auto inside = fx.tryPin(*ledger, file, *source, 5010, 20);
  EXPECT_TRUE(inside && inside->data() == loaded.view.data() + 10);  // One address per file byte.
  EXPECT_EQ(pins->held.load(), kChunk);
  auto other = fx.ledger();
  auto shared = fx.tryPin(*other, file, *source, 5000, 300);
  EXPECT_TRUE(shared && shared->data() == loaded.view.data());
  EXPECT_EQ(source->ops(), (uint64_t)1);
  auto empty = fx.tryPin(*ledger, file, *source, 9000, 0);
  EXPECT_TRUE(empty && empty->empty());
  EXPECT_EQ(fx.cache->ledgerRecords(*ledger), (size_t)1);
  fx.cache->release(*ledger);
  fx.cache->release(*other);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
}

TEST_F(CacheCoreTest, wrong_file_size_is_rejected) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("size", kChunk * 4);
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  bool threw = false;
  try {
    fx.cache->tryPin(*ledger, *file, ReadExtent(kChunk * 5, 0, 10), PartKind::DOCS);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
  Round round(2);
  CacheRead reads[2] = {CacheRead{file, ReadExtent(kChunk * 5, 0, 10), PartKind::DOCS}, fx.want(file, *source, 100, 10)};
  round.submit(*fx.cache, *ledger, reads);
  round.wait();
  EXPECT_TRUE(failedWith<std::invalid_argument>(round.slots[0].error));
  EXPECT_TRUE(viewOk(round.slots[1], 100, 10));  // Slots are independent.
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, slack_crosses_a_chunk_boundary) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("slack", kChunk * 16);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 16);
  auto pins = std::make_shared<CountingPins>();
  auto ledger = fx.ledger(pins);
  // Ends 8 bytes before chunk 3: the 16 bytes of slack reach into chunk 3, so it is pinned too.
  uint64_t offset = kChunk * 3 - 108;
  auto view = fx.tryPin(*ledger, file, *source, offset, 100);
  EXPECT_TRUE(view.has_value());
  EXPECT_EQ(pins->held.load(), kChunk * 2);
  fx.cache->reclaim(kChunk * 16, true);
  CacheStats stats = fx.cache->stats();
  EXPECT_EQ(stats.restoredChunks, (uint64_t)2);
  EXPECT_EQ(stats.discardedChunks, (uint64_t)14);
  EXPECT_TRUE(checkPattern(view->data(), offset, 100 + 16));  // The slack is readable file data.
  auto probe = fx.ledger();
  EXPECT_TRUE(fx.tryPin(*probe, file, *source, kChunk * 3, 8).has_value());
  EXPECT_TRUE(!fx.tryPin(*probe, file, *source, kChunk * 4, 8).has_value());
  EXPECT_TRUE(!fx.tryPin(*probe, file, *source, kChunk, 8).has_value());
  fx.cache->release(*probe);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, slack_stops_at_end_of_file) {
  CacheOptions options = smallOptions();
  options.chunkBytes = kChunk * 2;
  Fixture fx(options);
  uint64_t size = kChunk * 2 * 3 + 100;  // Four chunks; the last holds 100 bytes on one page.
  auto source = std::make_shared<GateSource>("eof", size);
  auto file = fx.open(source);
  uint64_t meta = fx.alloc->used.load();
  auto pins = std::make_shared<CountingPins>();
  auto ledger = fx.ledger(pins);
  Slot tail = fx.pin(*ledger, file, *source, size - 50, 50);
  EXPECT_TRUE(viewOk(tail, size - 50, 50));
  EXPECT_EQ(pins->held.load(), kChunk);              // The tail chunk is charged for its one page.
  EXPECT_EQ(fx.alloc->used.load() - meta, kChunk);
  Slot near = fx.pin(*ledger, file, *source, size - 10, 5);  // Five bytes of slack exist, not sixteen.
  EXPECT_TRUE(viewOk(near, size - 10, 5));
  EXPECT_EQ(source->ops(), (uint64_t)1);
  auto issued = source->log();
  ASSERT_FALSE(issued.empty());
  EXPECT_EQ(issued[0].length, (uint64_t)100);  // The read stops at the file's end.
  Slot whole = fx.pin(*ledger, file, *source, 0, size);
  EXPECT_TRUE(viewOk(whole, 0, size));
  EXPECT_EQ(pins->held.load(), kChunk * 2 * 3 + kChunk);
  fx.cache->release(*ledger);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
  file.reset();
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// ---- The pin and retire orderings, each forced

struct Ordering {
  Fixture fx;
  std::shared_ptr<GateSource> source = std::make_shared<GateSource>("order", kChunk * 8);
  std::shared_ptr<FileState> file;
  std::shared_ptr<Ledger> asker;
  std::optional<ReadView> seen;
  bool asked = false;
  Ordering() {
    file = fx.open(source);
    fx.warm(file, *source, 0, kChunk * 8);
    asker = fx.ledger();
  }
  // Runs the ask for chunk 2 at the given point of the first pass.
  void askAt(HookPoint point) {
    fx.onHook = [this, point](HookPoint at) {
      if (at != point || asked) return;
      asked = true;
      seen = fx.tryPin(*asker, file, *source, kChunk * 2 + 10, 100);
    };
  }
  bool chunkTwoResident() {
    auto probe = fx.ledger();
    bool resident = fx.tryPin(*probe, file, *source, kChunk * 2, 8).has_value();
    fx.cache->release(*probe);
    return resident;
  }
};

TEST_F(CacheCoreTest, order_pin_before_retirement_is_restored) {
  Ordering o;
  auto view = o.fx.tryPin(*o.asker, o.file, *o.source, kChunk * 2 + 10, 100);
  EXPECT_TRUE(view.has_value());
  o.fx.cache->reclaim(kChunk * 8, true);
  CacheStats stats = o.fx.cache->stats();
  EXPECT_EQ(stats.retiredChunks, (uint64_t)8);
  EXPECT_EQ(stats.restoredChunks, (uint64_t)1);
  EXPECT_EQ(stats.discardedChunks, (uint64_t)7);
  EXPECT_TRUE(checkPattern(view->data(), kChunk * 2 + 10, 100));
  EXPECT_TRUE(o.chunkTwoResident());
  o.fx.cache->release(*o.asker);
}

TEST_F(CacheCoreTest, order_pin_after_retirement_before_the_scan) {
  Ordering o;
  o.askAt(HookPoint::PASS_RETIRED);
  o.fx.cache->reclaim(kChunk * 8, true);
  EXPECT_TRUE(o.asked && o.seen.has_value());  // The asker took the retired chunk back, and the scan saw its record.
  CacheStats stats = o.fx.cache->stats();
  EXPECT_EQ(stats.rescues, (uint64_t)1);
  EXPECT_EQ(stats.restoredChunks, (uint64_t)1);
  EXPECT_EQ(stats.discardedChunks, (uint64_t)7);
  EXPECT_TRUE(checkPattern(o.seen->data(), kChunk * 2 + 10, 100));
  o.fx.cache->release(*o.asker);
}

TEST_F(CacheCoreTest, order_pin_after_the_scan_takes_the_chunk_back) {
  Ordering o;
  o.askAt(HookPoint::PASS_SCANNED);
  o.fx.cache->reclaim(kChunk * 8, true);
  // The scan found no record, but the coordinator's move to FREEING lost to the asker's take-back.
  EXPECT_TRUE(o.asked && o.seen.has_value());
  CacheStats stats = o.fx.cache->stats();
  EXPECT_EQ(stats.rescues, (uint64_t)1);
  EXPECT_EQ(stats.restoredChunks, (uint64_t)1);
  EXPECT_EQ(stats.discardedChunks, (uint64_t)7);
  EXPECT_TRUE(checkPattern(o.seen->data(), kChunk * 2 + 10, 100));
  EXPECT_TRUE(o.chunkTwoResident());
  o.fx.cache->release(*o.asker);
}

TEST_F(CacheCoreTest, order_pin_while_freeing_is_a_miss) {
  Ordering o;
  o.askAt(HookPoint::PASS_FREEING);
  o.fx.cache->reclaim(kChunk * 8, true);
  EXPECT_TRUE(o.asked && !o.seen.has_value());
  EXPECT_EQ(o.fx.cache->ledgerRecords(*o.asker), (size_t)0);  // A miss leaves no record behind.
  EXPECT_TRUE(!o.chunkTwoResident());
  Slot again = o.fx.pin(*o.asker, o.file, *o.source, kChunk * 2 + 10, 100);
  EXPECT_TRUE(viewOk(again, kChunk * 2 + 10, 100));  // A fresh load, not the discarded page.
  o.fx.cache->release(*o.asker);
}

TEST_F(CacheCoreTest, item_record_rescues_before_and_after_the_scan_but_not_while_freeing) {
  for (auto gate : {HookPoint::PASS_RETIRED, HookPoint::PASS_SCANNED, HookPoint::PASS_FREEING}) {
    Ordering o;
    ItemRecords items;
    const char* bytes = nullptr;
    auto nodes = o.fx.cache->stats().ledgerNodes;
    o.fx.onHook = [&](HookPoint at) {
      if (at != gate || o.asked) return;
      o.asked = true;
      EXPECT_TRUE(items.tryCheckout(*o.asker, *o.file, 1));
      if (items) bytes = items.tryBindScratch(kChunk * 2, 32);
    };
    bool kept = gate != HookPoint::PASS_FREEING;
    EXPECT_EQ(o.fx.cache->reclaim(kChunk * 8, true), (kept ? 7 : 8) * kChunk);
    EXPECT_TRUE(o.asked);
    EXPECT_EQ(o.fx.cache->stats().ledgerNodes, nodes + 1);
    EXPECT_EQ(o.fx.cache->ledgerRecords(*o.asker), 0u);
    EXPECT_EQ(o.fx.cache->stats().rescues, (uint64_t)kept);
    EXPECT_TRUE((bytes != nullptr) == kept);
    if (bytes) {
      EXPECT_TRUE(checkPattern(bytes, kChunk * 2, 32));
    }
    items.reset();
    EXPECT_EQ(o.fx.cache->reclaim(kChunk, true), kept ? kChunk : 0);
  }
}

TEST_F(CacheCoreTest, item_record_reuse_reads_a_retired_chunk_without_taking_it_back) {
  Ordering o;
  ItemRecords items;
  EXPECT_TRUE(items.tryCheckout(*o.asker, *o.file, 1));
  if (!items) return;
  auto* first = items.tryBindScratch(2 * kChunk, 32);
  EXPECT_TRUE(first);
  if (!first) return;
  std::binary_semaphore scanning(0), reused(0);
  bool paused = false;
  o.fx.onHook = [&](HookPoint point) {
    if (point == HookPoint::SCAN_LOCK_LOADED && !paused) {
      paused = true;
      scanning.release();
      reused.acquire();
    }
  };
  auto rescues = o.fx.cache->stats().rescues;
  uint64_t freed = 0;
  std::thread pass([&] { freed = o.fx.cache->reclaim(8 * kChunk, true); });
  bool sawScan = scanning.try_acquire_for(std::chrono::seconds(5));
  EXPECT_TRUE(sawScan);
  if (!sawScan) {
    reused.release();
    pass.join();
    return;
  }
  EXPECT_EQ(stateAt(pinFile(*o.file)->states, 2), RETIRED);
  auto* again = items.tryBindScratch(2 * kChunk + 16, 32);
  EXPECT_TRUE(again == first + 16);
  EXPECT_EQ(stateAt(pinFile(*o.file)->states, 2), RETIRED);
  EXPECT_TRUE(again && checkPattern(again, 2 * kChunk + 16, 32));
  reused.release();
  pass.join();
  EXPECT_EQ(freed, 7 * kChunk);
  EXPECT_EQ(o.fx.cache->stats().rescues, rescues);
  EXPECT_TRUE(again && checkPattern(again, 2 * kChunk + 16, 32));
  EXPECT_TRUE(items.tryBindScratch(2 * kChunk + 32, 32) == first + 32);
  o.fx.onHook = {};
  items.reset();
  EXPECT_EQ(o.fx.cache->reclaim(kChunk, true), kChunk);
  EXPECT_TRUE(!items.tryBindScratch(2 * kChunk + 16, 32));
}

TEST_F(CacheCoreTest, item_promotion_reuses_current_without_swapping_and_can_promote_scratch) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("item-promote-reuse", 4 * kChunk);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, 4 * kChunk);
  auto owner = fx.ledger();
  ItemRecords items;
  EXPECT_TRUE(items.tryCheckout(*owner, *file, 2));
  auto* current = items.tryBindCurrent(0, 32);
  EXPECT_TRUE(current && items.tryBindScratch(2 * kChunk, 32));
  EXPECT_TRUE(current && items.tryBindCurrent(16, 32) == current + 16);
  auto* scratch = items.tryBindScratch(3 * kChunk, 32);
  EXPECT_TRUE(scratch);
  EXPECT_EQ(fx.cache->reclaim(4 * kChunk, true), 2 * kChunk);
  EXPECT_TRUE(current && checkPattern(current, 0, 32));
  EXPECT_TRUE(scratch && items.tryBindCurrent(3 * kChunk + 16, 32) == scratch + 16);
  items.resetScratch();
  EXPECT_EQ(fx.cache->reclaim(4 * kChunk, true), kChunk);
  EXPECT_TRUE(!items.tryBindScratch(0, 32));
  EXPECT_TRUE(scratch && checkPattern(scratch, 3 * kChunk, 32));
}

TEST_F(CacheCoreTest, item_node_returns_to_a_ledger_while_the_scan_holds_its_old_lock_pointer) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("item-reuse", 2 * kChunk);
  auto file = fx.open(source);
  auto owner = fx.ledger();
  fx.warm(file, *source, 0, 2 * kChunk);
  std::optional<ItemRecords> items(std::in_place);
  EXPECT_TRUE(items->tryCheckout(*owner, *file, 2));
  EXPECT_TRUE(items->tryBindScratch(0, 64));
  auto nodes = fx.cache->stats().ledgerNodes;
  EXPECT_EQ(nodes, 1u);
  std::binary_semaphore loaded(0), replaced(0);
  int loads = 0;
  fx.onHook = [&](HookPoint point) {
    if (point == HookPoint::SCAN_LOCK_LOADED && ++loads == 1) {
      loaded.release();
      replaced.acquire();
    }
  };
  uint64_t freed = 0;
  std::thread pass([&] { freed = fx.cache->reclaim(2 * kChunk, true); });
  loaded.acquire();
  items.reset();
  auto next = fx.ledger();
  auto view = fx.tryPin(*next, file, *source, kChunk, 64);
  replaced.release();
  pass.join();
  EXPECT_EQ(loads, 2);
  EXPECT_EQ(fx.cache->stats().ledgerNodes, nodes);
  EXPECT_EQ(freed, kChunk);
  EXPECT_TRUE(view && checkPattern(view->data(), kChunk, 64));
}

TEST_F(CacheCoreTest, item_checkout_returns_its_node_reservation_when_the_table_cannot_grow) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("item-table-limit", kChunk);
  auto file = fx.open(source);
  auto owner = fx.ledger();
  auto used = fx.engine->used.load();
  auto before = fx.cache->stats();
  fx.engine->limit = used + sizeof(Node);
  ItemRecords items;
  EXPECT_TRUE(!items.tryCheckout(*owner, *file, 1));
  EXPECT_EQ(fx.engine->used.load(), used);
  auto after = fx.cache->stats();
  EXPECT_EQ(after.ledgerNodes, 0u);
  EXPECT_EQ(after.admissionAttempts, before.admissionAttempts);
  EXPECT_EQ(after.itemCheckoutDeclines, before.itemCheckoutDeclines + 1);
  EXPECT_EQ(after.itemCheckouts, before.itemCheckouts);
  EXPECT_EQ(after.itemLoans, 0u);
}

TEST_F(CacheCoreTest, item_checkouts_count_loans_and_their_peak) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("item-counts", 2 * kChunk);
  auto file = fx.open(source);
  auto owner = fx.ledger();
  {
    ItemRecords first, second;
    EXPECT_TRUE(first.tryCheckout(*owner, *file, 1));
    EXPECT_TRUE(second.tryCheckout(*owner, *file, 2));
    auto open = fx.cache->stats();
    EXPECT_EQ(open.itemCheckouts, 2u);
    EXPECT_EQ(open.itemLoans, 2u);
    EXPECT_EQ(open.itemLoanPeak, 2u);
  }
  {
    ItemRecords again;
    EXPECT_TRUE(again.tryCheckout(*owner, *file, 1));
  }
  auto after = fx.cache->stats();
  EXPECT_EQ(after.itemCheckouts, 3u);
  EXPECT_EQ(after.itemLoans, 0u);
  EXPECT_EQ(after.itemLoanPeak, 2u);
  EXPECT_EQ(after.itemCheckoutDeclines, 0u);
}

TEST_F(CacheCoreTest, item_slots_reject_slack_holes_and_release_independently) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("item-slack", 4 * kChunk);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk - kReadViewSlack);
  fx.warm(file, *source, 3 * kChunk, 32);
  auto pins = std::make_shared<CountingPins>();
  auto owner = fx.ledger(pins);
  ItemRecords items;
  EXPECT_TRUE(items.tryCheckout(*owner, *file, 2));
  auto* first = items.tryBindCurrent(0, 32);
  EXPECT_TRUE(!items.tryBindCurrent(kChunk - 1, 1)); // The logical byte is covered and its slack is not.
  EXPECT_TRUE(first && items.tryBindScratch(3 * kChunk, 32));
  EXPECT_TRUE(!items.tryBindScratch(kChunk - 1, 1));
  EXPECT_EQ(pins->held.load(), 0u);
  EXPECT_EQ(fx.cache->reclaim(4 * kChunk, true), kChunk);
  EXPECT_TRUE(!items.tryBindScratch(3 * kChunk, 32));
  EXPECT_TRUE(first && checkPattern(first, 0, 32));
  items.reset();
  EXPECT_EQ(fx.cache->reclaim(4 * kChunk, true), kChunk);
}

TEST_F(CacheCoreTest, item_record_bound_counts_real_pages_at_eof) {
  auto options = smallOptions();
  options.chunkBytes = 1024 * 1024;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("item-tail", options.chunkBytes + 53);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, source->size());
  auto owner = fx.ledger();
  ItemRecords items;
  EXPECT_TRUE(items.tryCheckout(*owner, *file, 1));
  auto* tail = items.tryBindScratch(source->size() - 1, 1);
  EXPECT_TRUE(tail && checkPattern(tail, source->size() - 1, 1));
  EXPECT_TRUE(!items.tryBindScratch(0, 1));
  EXPECT_EQ(fx.cache->reclaim(2 * options.chunkBytes, true), options.chunkBytes + kChunk);
}

TEST_F(CacheCoreTest, order_pin_after_the_discard_is_a_miss) {
  Ordering o;
  o.askAt(HookPoint::PASS_DISCARDED);
  o.fx.cache->reclaim(kChunk * 8, true);
  EXPECT_TRUE(o.asked && !o.seen.has_value());
  EXPECT_EQ(o.fx.cache->stats().discardedChunks, (uint64_t)8);
  o.fx.cache->release(*o.asker);
}

TEST_F(CacheCoreTest, order_required_ask_waits_out_a_freeing_chunk) {
  Ordering o;
  Round round(1);
  std::atomic<bool> submitted = false;
  std::thread asker;
  o.fx.onHook = [&](HookPoint at) {
    if (at != HookPoint::PASS_FREEING || o.asked) return;
    o.asked = true;
    asker = std::thread([&] {
      CacheRead read = Fixture::want(o.file, *o.source, kChunk * 2 + 10, 100);
      round.submit(*o.fx.cache, *o.asker, std::span(&read, 1));
      submitted = true;
    });
    // Give the ask time to reach the freeing chunk. Either order is correct; this one is the wait.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_TRUE(!submitted);
  };
  uint64_t before = o.source->ops();
  o.fx.cache->reclaim(kChunk * 8, true);
  asker.join();
  round.wait();
  EXPECT_TRUE(viewOk(round.slots[0], kChunk * 2 + 10, 100));
  EXPECT_EQ(o.source->ops(), before + 1);  // Loaded again after the discard, once.
  o.fx.cache->release(*o.asker);
}

TEST_F(CacheCoreTest, order_pass_between_the_ask_and_its_record_is_a_miss) {
  // Whatever the asker knew before its record was in place is worthless: here a whole pass runs in between.
  Ordering o;
  o.fx.onHook = [&](HookPoint at) {
    if (at != HookPoint::PIN_SLOW || o.asked) return;
    o.asked = true;
    o.fx.cache->reclaim(kChunk * 8, true);
  };
  auto view = o.fx.tryPin(*o.asker, o.file, *o.source, kChunk * 2 + 10, 100);
  EXPECT_TRUE(o.asked && !view.has_value());
  EXPECT_EQ(o.fx.cache->stats().discardedChunks, (uint64_t)8);
  EXPECT_EQ(o.fx.cache->ledgerRecords(*o.asker), (size_t)0);
  o.fx.cache->release(*o.asker);
}

TEST_F(CacheCoreTest, order_large_pin_after_retirement_takes_every_chunk_back) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("large", kChunk * 256);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 256);
  auto asker = fx.ledger();
  std::optional<ReadView> seen;
  bool asked = false;
  fx.onHook = [&](HookPoint at) {
    if (at != HookPoint::PASS_RETIRED || asked) return;
    asked = true;
    seen = fx.tryPin(*asker, file, *source, 0, kChunk * 200);  // Every summary bit is clear by now.
  };
  fx.cache->reclaim(kChunk * 256, true);
  EXPECT_TRUE(asked && seen.has_value());
  EXPECT_EQ(fx.cache->stats().rescues, (uint64_t)201);
  EXPECT_EQ(fx.cache->stats().discardedChunks, (uint64_t)55);
  EXPECT_TRUE(seen && checkPattern(seen->data(), 0, kChunk * 200));
  fx.cache->release(*asker);
}

TEST_F(CacheCoreTest, a_discarded_group_is_not_reported_resident) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("summary", kChunk * 256);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 256);
  auto reader = fx.ledger();
  auto whole = fx.tryPin(*reader, file, *source, 0, kChunk * 200);  // Answered from the summary.
  EXPECT_TRUE(whole && checkPattern(whole->data(), 0, kChunk * 200));
  fx.cache->release(*reader);
  fx.cache->reclaim(kChunk * 256, true);
  EXPECT_EQ(fx.cache->stats().discardedChunks, (uint64_t)256);
  reader = fx.ledger();
  EXPECT_TRUE(!fx.tryPin(*reader, file, *source, 0, kChunk * 200).has_value());
  // All but one chunk of a group is not the group.
  fx.warm(file, *source, 0, kChunk * 70 - 16);  // Chunks 0 to 69: without the 16, slack would bring in 70.
  fx.warm(file, *source, kChunk * 71, kChunk * 185);
  EXPECT_TRUE(!fx.tryPin(*reader, file, *source, 0, kChunk * 200).has_value());
  EXPECT_TRUE(fx.tryPin(*reader, file, *source, kChunk * 71, kChunk * 100).has_value());
  fx.warm(file, *source, kChunk * 70, 8);
  whole = fx.tryPin(*reader, file, *source, 0, kChunk * 200);
  EXPECT_TRUE(whole && checkPattern(whole->data(), 0, kChunk * 200));
  // One unpinned chunk of a summarized group goes: the large ask must notice.
  fx.cache->release(*reader);
  reader = fx.ledger();
  EXPECT_TRUE(fx.tryPin(*reader, file, *source, 0, kChunk * 100 - 16).has_value());       // Chunks 0 to 99.
  EXPECT_TRUE(fx.tryPin(*reader, file, *source, kChunk * 101, kChunk * 155 - 16).has_value());  // 101 to 255.
  fx.cache->reclaim(kChunk * 256, true);
  auto probe = fx.ledger();
  EXPECT_TRUE(!fx.tryPin(*probe, file, *source, 0, kChunk * 200).has_value());
  EXPECT_TRUE(fx.tryPin(*probe, file, *source, 0, kChunk * 100 - 16).has_value());
  fx.cache->release(*probe);
  fx.cache->release(*reader);
}

TEST_F(CacheCoreTest, restored_chunks_are_skipped_and_keep_their_summary) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("restore", kChunk * 256);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 256);
  auto holder = fx.ledger();
  auto view = fx.tryPin(*holder, file, *source, 0, kChunk * 200);
  EXPECT_TRUE(view.has_value());
  fx.cache->reclaim(kChunk * 256, true);
  CacheStats first = fx.cache->stats();
  EXPECT_EQ(first.restoredChunks, (uint64_t)201);  // 200 chunks and the one the slack reaches.
  EXPECT_EQ(first.discardedChunks, (uint64_t)55);
  auto reader = fx.ledger();
  auto whole = fx.tryPin(*reader, file, *source, 0, kChunk * 200);
  EXPECT_TRUE(whole && checkPattern(whole->data(), 0, kChunk * 200));
  // An ordinary pass now walks past what the scan found pinned.
  fx.cache->reclaim(kChunk * 256, false);
  CacheStats second = fx.cache->stats();
  EXPECT_EQ(second.retiredChunks, first.retiredChunks);
  // After enough sweeps it looks again, and restores again.
  for (int i = 0; i < 12; ++i) fx.cache->reclaim(kChunk * 256, false);
  CacheStats third = fx.cache->stats();
  EXPECT_TRUE(third.retiredChunks > second.retiredChunks);
  EXPECT_EQ(third.discardedChunks, first.discardedChunks);
  EXPECT_TRUE(checkPattern(view->data(), 0, kChunk * 200));
  fx.cache->release(*reader);
  fx.cache->release(*holder);
}

// ---- Adoption and release against a running pass

TEST_F(CacheCoreTest, adoption_while_the_coordinator_scans) {
  for (HookPoint point : {HookPoint::PASS_RETIRED, HookPoint::PASS_SNAPSHOT}) {
    Fixture fx;
    auto source = std::make_shared<GateSource>("adopt", kChunk * 8);
    auto file = fx.open(source);
    auto pins = std::make_shared<CountingPins>();
    auto parent = fx.ledger(pins);
    auto round = fx.ledger(pins);
    Slot first = fx.pin(*parent, file, *source, 0, 100);
    Slot second = fx.pin(*round, file, *source, kChunk * 5, 100);
    EXPECT_TRUE(!first.error && !second.error);
    uint64_t charged = pins->held.load();
    EXPECT_EQ(charged, kChunk * 2);
    bool adopted = false;
    fx.onHook = [&](HookPoint at) {
      if (at != point || adopted) return;
      adopted = true;
      fx.cache->adopt(*parent, *round);
    };
    fx.cache->reclaim(kChunk * 8, true);
    EXPECT_TRUE(adopted);
    EXPECT_EQ(pins->held.load(), charged);  // Adoption changes no charge.
    EXPECT_EQ(fx.cache->stats().discardedChunks, (uint64_t)0);
    EXPECT_EQ(fx.cache->stats().restoredChunks, (uint64_t)2);
    EXPECT_TRUE(checkPattern(second.view.data(), kChunk * 5, 100));
    auto again = fx.tryPin(*parent, file, *source, kChunk * 5, 100);  // The parent now holds it.
    EXPECT_TRUE(again && again->data() == second.view.data());
    EXPECT_EQ(fx.cache->ledgerNodes(*parent), (size_t)2);
    fx.cache->release(*parent);
    EXPECT_EQ(pins->held.load(), (uint64_t)0);
    fx.cache->reclaim(kChunk * 8, true);
    EXPECT_EQ(fx.cache->stats().discardedChunks, (uint64_t)2);
  }
}

TEST_F(CacheCoreTest, adoption_without_an_account_moves_the_node_to_the_parent) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("adopt2", kChunk * 8);
  auto file = fx.open(source);
  auto parent = fx.ledger();
  auto round = fx.ledger();
  Slot slot = fx.pin(*round, file, *source, kChunk * 3, 100);
  EXPECT_TRUE(!slot.error);
  fx.cache->adopt(*parent, *round);
  round.reset();  // The round's handle may die; the parent owns the node.
  fx.cache->reclaim(kChunk * 8, true);
  EXPECT_EQ(fx.cache->stats().restoredChunks, (uint64_t)1);
  EXPECT_TRUE(checkPattern(slot.view.data(), kChunk * 3, 100));
  fx.cache->release(*parent);
  fx.cache->reclaim(kChunk * 8, true);
  EXPECT_EQ(fx.cache->stats().discardedChunks, (uint64_t)1);
}

TEST_F(CacheCoreTest, release_racing_a_scan) {
  // Released before the scan reads the ledger: the chunk goes. Released after: it was kept, and goes next time.
  for (HookPoint point : {HookPoint::PASS_SNAPSHOT, HookPoint::PASS_SCANNED}) {
    Fixture fx;
    auto source = std::make_shared<GateSource>("release", kChunk * 8);
    auto file = fx.open(source);
    auto pins = std::make_shared<CountingPins>();
    auto ledger = fx.ledger(pins);
    EXPECT_TRUE(!fx.pin(*ledger, file, *source, kChunk, 100).error);
    bool released = false;
    fx.onHook = [&](HookPoint at) {
      if (at != point || released) return;
      released = true;
      fx.cache->release(*ledger);
    };
    fx.cache->reclaim(kChunk * 8, true);
    EXPECT_TRUE(released);
    EXPECT_EQ(pins->held.load(), (uint64_t)0);
    bool before = point == HookPoint::PASS_SNAPSHOT;
    EXPECT_EQ(fx.cache->stats().discardedChunks, (uint64_t)(before ? 1 : 0));
    EXPECT_EQ(fx.cache->stats().restoredChunks, (uint64_t)(before ? 0 : 1));
    fx.cache->reclaim(kChunk * 8, true);
    EXPECT_EQ(fx.cache->stats().discardedChunks, (uint64_t)1);
  }
}

// ---- Accounting

TEST_F(CacheCoreTest, the_request_is_charged_for_the_union) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("union", kChunk * 16);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 16);
  auto pins = std::make_shared<CountingPins>();
  auto scope = fx.ledger(pins);
  auto roundA = fx.ledger(pins);
  auto roundB = fx.ledger(pins);
  auto stranger = fx.ledger(std::make_shared<CountingPins>());
  EXPECT_TRUE(fx.tryPin(*roundA, file, *source, 0, kChunk * 2 - 100).has_value());      // Chunks 0, 1.
  EXPECT_EQ(pins->held.load(), kChunk * 2);
  EXPECT_TRUE(fx.tryPin(*scope, file, *source, kChunk + 10, 100).has_value());          // Chunk 1: already retained.
  EXPECT_EQ(pins->held.load(), kChunk * 2);
  EXPECT_TRUE(fx.tryPin(*roundB, file, *source, kChunk + 20, kChunk * 3 - 100).has_value());  // Chunks 1, 2, 3.
  EXPECT_EQ(pins->held.load(), kChunk * 4);
  EXPECT_TRUE(fx.tryPin(*stranger, file, *source, 0, kChunk * 4).has_value());          // Another request pays for itself.
  EXPECT_EQ(pins->held.load(), kChunk * 4);
  fx.cache->adopt(*scope, *roundA);
  EXPECT_EQ(pins->held.load(), kChunk * 4);
  fx.cache->release(*roundB);  // Unadopted: only chunks 2 and 3 were its alone.
  EXPECT_EQ(pins->held.load(), kChunk * 2);
  // A round that only repeats what the scope holds is absorbed: one record, one count, the same charge.
  auto roundC = fx.ledger(pins);
  EXPECT_TRUE(fx.tryPin(*roundC, file, *source, kChunk + 10, 100).has_value());
  fx.cache->adopt(*scope, *roundC);
  EXPECT_EQ(pins->held.load(), kChunk * 2);
  auto roundD = fx.ledger(pins);
  EXPECT_TRUE(fx.tryPin(*roundD, file, *source, kChunk * 9, 100).has_value());
  EXPECT_EQ(pins->held.load(), kChunk * 3);
  fx.cache->release(*scope);  // Not the account's last ledger: exactly the scope's coverage is credited.
  EXPECT_EQ(pins->held.load(), kChunk);
  fx.cache->release(*roundD);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
  fx.cache->release(*stranger);
}

TEST_F(CacheCoreTest, a_refused_charge_leaves_no_pin) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("refuse", kChunk * 16);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 16);
  auto pins = std::make_shared<CountingPins>();
  pins->limit = kChunk * 3;
  auto ledger = fx.ledger(pins);
  EXPECT_TRUE(fx.tryPin(*ledger, file, *source, 0, kChunk * 2 - 100).has_value());
  bool threw = false;
  try {
    fx.tryPin(*ledger, file, *source, kChunk * 4, kChunk * 3);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
  EXPECT_EQ(pins->held.load(), kChunk * 2);
  EXPECT_EQ(fx.cache->ledgerRecords(*ledger), (size_t)1);
  Slot slot = fx.pin(*ledger, file, *source, kChunk * 4, kChunk * 3);  // The same refusal through a round.
  EXPECT_TRUE(failedWith<std::runtime_error>(slot.error));
  EXPECT_EQ(fx.cache->ledgerRecords(*ledger), (size_t)1);
  EXPECT_TRUE(fx.tryPin(*ledger, file, *source, kChunk * 2, 100).has_value());  // One more chunk still fits.
  EXPECT_EQ(pins->held.load(), kChunk * 3);
  fx.cache->reclaim(kChunk * 16, true);
  EXPECT_EQ(fx.cache->stats().restoredChunks, (uint64_t)3);  // Nothing of the refused pin is held.
  fx.cache->release(*ledger);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
}

TEST_F(CacheCoreTest, ledger_memory_follows_coverage_not_asks) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("bound", kChunk * 4096);
  source->logging = false;
  auto file = fx.open(source);
  auto pins = std::make_shared<CountingPins>();
  auto scope = fx.ledger(pins);
  // Many passes over more distinct parts than any fixed-size table would remember.
  for (int pass = 0; pass < 20; ++pass) {
    for (uint64_t part = 0; part < 1500; ++part) {
      uint64_t offset = part * 2 * kChunk + 7;
      if (pass == 0) {
        EXPECT_TRUE(!fx.pin(*scope, file, *source, offset, 200).error);
      }
      else EXPECT_TRUE(fx.tryPin(*scope, file, *source, offset, 200).has_value());
    }
  }
  EXPECT_EQ(fx.cache->ledgerRecords(*scope), (size_t)1500);
  EXPECT_EQ(pins->held.load(), kChunk * 1500);
  size_t nodes = fx.cache->ledgerNodes(*scope);
  uint64_t created = fx.cache->stats().ledgerNodes;
  // The same part required in many adopted rounds adds nothing.
  for (int i = 0; i < 200; ++i) {
    auto round = fx.ledger(pins);
    EXPECT_TRUE(!fx.pin(*round, file, *source, 7, 200).error);
    EXPECT_TRUE(!fx.pin(*round, file, *source, 2 * kChunk + 7, 200).error);
    fx.cache->adopt(*scope, *round);
  }
  EXPECT_EQ(fx.cache->ledgerNodes(*scope), nodes);
  EXPECT_EQ(fx.cache->ledgerRecords(*scope), (size_t)1500);
  EXPECT_TRUE(fx.cache->stats().ledgerNodes <= created + 1);  // The rounds reused one recycled node.
  EXPECT_EQ(pins->held.load(), kChunk * 1500);
  // A round that adds coverage hands its node over.
  auto round = fx.ledger(pins);
  EXPECT_TRUE(!fx.pin(*round, file, *source, kChunk * 4000, 200).error);
  fx.cache->adopt(*scope, *round);
  EXPECT_EQ(fx.cache->ledgerNodes(*scope), nodes + 1);
  EXPECT_EQ(pins->held.load(), kChunk * 1501);
  fx.cache->release(*scope);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
}

TEST_F(CacheCoreTest, pools_hold_the_peak_not_the_traffic) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("pools", kChunk * 512);
  source->logging = false;
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 512);
  auto request = [&](std::shared_ptr<PinAccount> pins) {
    auto ledger = fx.ledger(std::move(pins));
    for (uint64_t i = 0; i < 200; ++i) EXPECT_TRUE(fx.tryPin(*ledger, file, *source, i * 2 * kChunk, 100).has_value());
    return ledger;
  };
  // One request after another on one thread, with and without an account.
  for (int i = 0; i < 500; ++i) fx.cache->release(*request(i % 2 ? std::make_shared<CountingPins>() : nullptr));
  uint64_t afterSerial = fx.cache->stats().ledgerNodes;
  EXPECT_TRUE(afterSerial <= 6);  // 200 records are three nodes; the two kinds of request pool apart.
  // Created and pinned on one thread, released on another: nodes drift between pools and must come back.
  for (int i = 0; i < 300; ++i) {
    auto ledger = request(nullptr);
    std::thread other([&] { fx.cache->release(*ledger); });
    other.join();
  }
  EXPECT_TRUE(fx.cache->stats().ledgerNodes <= afterSerial + 3);
  // Rounds made on other threads and adopted here.
  auto scope = fx.ledger();
  for (int i = 0; i < 300; ++i) {
    std::shared_ptr<Ledger> round;
    std::thread other([&] {
      round = fx.ledger();
      EXPECT_TRUE(fx.tryPin(*round, file, *source, (uint64_t)(i % 7) * 2 * kChunk, 100).has_value());
    });
    other.join();
    fx.cache->adopt(*scope, *round);
  }
  EXPECT_TRUE(fx.cache->ledgerNodes(*scope) <= 8);  // Its own, and one for each of the seven distinct records.
  EXPECT_TRUE(fx.cache->stats().ledgerNodes <= afterSerial + 12);
  fx.cache->release(*scope);
}

// The union accounting on its own, against a table of chunk counts: random small and long records
// over a few files, added, removed in any order, cleared. Every answer must match.
TEST_F(CacheCoreTest, cover_set_counts_like_a_table_of_chunks) {
  std::mt19937_64 random(20261129);
  struct Record {
    uint32_t file, first, last;
  };
  size_t mismatches = 0;
  for (int round = 0; round < 400; ++round) {
    CoverSet cover;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> counts;
    std::vector<Record> records;
    auto remove = [&](size_t index) {
      Record r = records[index];
      records[index] = records.back();
      records.pop_back();
      CoverSet::Delta delta = cover.remove(r.file, r.first, r.last);
      uint32_t freed = 0;
      bool lastFreed = false;
      for (uint32_t c = r.first; c <= r.last; ++c) {
        if (--counts[{r.file, c}] == 0) {
          ++freed;
          lastFreed = lastFreed || c == r.last;
        }
      }
      if (delta.chunks != freed || delta.last != lastFreed) ++mismatches;
    };
    int steps = 20 + (int)(random() % 500);
    for (int step = 0; step < steps; ++step) {
      uint32_t what = (uint32_t)(random() % 100);
      if (what < 62 || records.empty()) {
        // Mostly short records, like pieces; some long, like whole parts; all in a space small enough to collide.
        Record r;
        r.file = (uint32_t)(random() % 3);
        r.first = (uint32_t)(random() % (round % 2 ? 2000 : 150));
        r.last = r.first + (uint32_t)(random() % 4 ? random() % 4 : random() % 300);
        CoverSet::Delta delta = cover.add(r.file, r.first, r.last);
        uint32_t fresh = 0;
        bool lastFresh = false;
        for (uint32_t c = r.first; c <= r.last; ++c) {
          if (counts[{r.file, c}]++ == 0) {
            ++fresh;
            lastFresh = lastFresh || c == r.last;
          }
        }
        if (delta.chunks != fresh || delta.last != lastFresh) ++mismatches;
        records.push_back(r);
      } else if (what < 98) {
        remove((size_t)(random() % records.size()));
      } else {
        cover.clear();
        counts.clear();
        records.clear();
      }
    }
    while (!records.empty()) remove(records.size() - 1);
    if (!cover.empty()) ++mismatches;
  }
  EXPECT_EQ(mismatches, (size_t)0);
}

// ---- Admission

// A cap that leaves room for twenty chunks beyond the engine's fixed bookkeeping and a little slack
// for the file's state, a ledger and its first node.
constexpr uint64_t kSlack = 64 * 1024;
uint64_t capForTwentyChunks(const CacheOptions& options) { return engineOverhead(options) + kSlack + kChunk * 20; }

TEST_F(CacheCoreTest, admission_under_an_all_pinned_cache) {
  CacheOptions options = smallOptions();
  options.capacityBytes = capForTwentyChunks(options);
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("full", kChunk * 64);
  auto file = fx.open(source);
  auto holder = fx.ledger();
  uint64_t loaded = 0;
  Slot last;
  for (; loaded < 64; ++loaded) {
    last = fx.pin(*holder, file, *source, loaded * kChunk, 100);
    if (last.error) break;
  }
  EXPECT_TRUE(loaded >= 20 && loaded <= 20 + kSlack / kChunk);  // Everything else the core holds is under the same cap.
  bool full = false;
  try {
    std::rethrow_exception(last.error);
  } catch (const CacheFullError& e) {
    full = true;
    EXPECT_TRUE(e.needed() >= kChunk && e.needed() < kChunk + 1024);  // A chunk and the bookkeeping of its read.
    EXPECT_EQ(e.budget(), options.capacityBytes);
    EXPECT_TRUE(e.charged() <= e.budget() && e.charged() + e.needed() > e.budget());
    EXPECT_EQ(e.loading(), (uint64_t)0);
    EXPECT_TRUE(e.scanned());
    EXPECT_EQ(e.pinnedObserved(), loaded * kChunk);  // The attempt retired everything and found it all pinned.
  } catch (...) {
  }
  EXPECT_TRUE(full);
  CacheStats stats = fx.cache->stats();
  EXPECT_TRUE(stats.admissionAttempts >= 1);
  EXPECT_TRUE(stats.admissionFailures >= 1);
  EXPECT_EQ(stats.discardedChunks, (uint64_t)0);
  EXPECT_TRUE(stats.peakChargedBytes <= options.capacityBytes);
  // An advisory ask that cannot be reserved is dropped, without an attempt.
  CacheRead advice = fx.want(file, *source, 40 * kChunk, 100);
  auto idle = fx.ledger();
  uint64_t attempts = fx.cache->stats().admissionAttempts;
  fx.cache->submit(*idle, {}, std::span<const CacheRead>(&advice, 1), {});
  EXPECT_EQ(fx.cache->stats().advisoryDropped, (uint64_t)1);
  EXPECT_EQ(fx.cache->stats().admissionAttempts, attempts);
  // What was pinned is intact, and once it is unpinned the same ask fits after one attempt.
  EXPECT_TRUE(fx.tryPin(*holder, file, *source, 0, 100).has_value());
  fx.cache->release(*holder);
  Slot fits = fx.pin(*idle, file, *source, 40 * kChunk, 100);
  EXPECT_TRUE(viewOk(fits, 40 * kChunk, 100));
  EXPECT_TRUE(fx.cache->stats().discardedChunks > 0);
  fx.cache->release(*idle);
}

TEST_F(CacheCoreTest, one_reclaim_pass_covers_all_remaining_fetch_charges) {
  enum class SecondChunk { ABSENT, RESIDENT, STALE };
  for (SecondChunk second : {SecondChunk::ABSENT, SecondChunk::RESIDENT, SecondChunk::STALE}) {
    bool cold = second == SecondChunk::ABSENT;
    bool stale = second == SecondChunk::STALE;
    bool failDiscard = false;
    CacheOptions options = smallOptions();
    options.reclaimBatchBytes = (cold ? 18 : 1) * kChunk;
    options.testFailDiscard = [&] { return failDiscard; };
    Fixture fx(options);
    auto source = std::make_shared<GateSource>("fetch charges", 64 * kChunk);
    source->form = {0, kChunk, 4, 104};
    auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
    auto ledger = fx.ledger();
    uint64_t anchor = 63 * kChunk;  // The setup record is past the unpinned victim run.
    EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, anchor, 100), anchor, 100));
    uint64_t warmFirst = stale ? 2 : 1;
    uint64_t warmEnd = cold ? 23 : 4;
    fx.warm(file, *source, warmFirst * kChunk, (warmEnd - warmFirst) * kChunk - 16);
    if (stale) {
      failDiscard = true;
      source->fault = [](const ReadOp&, uint64_t) { return std::make_exception_ptr(std::runtime_error("injected")); };
      EXPECT_TRUE(failedWith<std::runtime_error>(fx.pin(*ledger, file, *source, kChunk, 100).error));
      EXPECT_EQ(fx.cache->stats().staleChunks, (uint64_t)1);
      source->fault = nullptr;
      failDiscard = false;
    }
    // One shared account caps data and metadata, with room for a one-slot submit's setup and well
    // under a chunk more. A covered submit reserves nothing, so it cannot price the setup.
    fx.engine->peak.store(fx.engine->used.load());
    EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, anchor, 100), anchor, 100));
    EXPECT_EQ(fx.engine->peak.load(), fx.engine->used.load());
    fx.engine->limit = fx.engine->used.load() + 1024;

    auto before = fx.cache->stats();
    auto issued = source->ops();
    // The mixed asks can restore a resident chunk or lose a stale chunk's data charge during reclaim.
    uint64_t start = cold ? 32 * kChunk : 0;
    uint64_t length = (cold ? 18 : 2) * kChunk - 16;
    EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, start, length), start, length));
    auto after = fx.cache->stats();
    uint64_t discarded = cold ? 20 : 2;
    uint64_t restored = second == SecondChunk::RESIDENT;
    EXPECT_EQ(after.admissionAttempts, before.admissionAttempts + 1);
    EXPECT_EQ(after.retiredChunks, before.retiredChunks + discarded + restored);
    EXPECT_EQ(after.restoredChunks, before.restoredChunks + restored);
    EXPECT_EQ(after.discardedChunks, before.discardedChunks + discarded);
    EXPECT_EQ(after.staleChunks, (uint64_t)0);
    EXPECT_EQ(source->ops(), issued + (cold ? 18 : 1 + stale));
    fx.cache->release(*ledger);
  }
}

TEST_F(CacheCoreTest, reclaim_sizes_a_fragmented_suffix_like_a_contiguous_one) {
  for (bool fragmented : {true, false}) {
    CacheOptions options = smallOptions();
    options.reclaimBatchBytes = (fragmented ? 26 : 512) * kChunk;
    Fixture fx(options);
    uint64_t chunks = fragmented ? 64 : 1024;
    auto source = std::make_shared<GateSource>("reclaim suffix", chunks * kChunk);
    source->form = {0, 32 * kChunk, 4, fragmented ? 104u : 128u * 1024};
    // Isolate pass sizing from overflow charges in the fragmented case.
    auto file = fragmented ? fx.open(source) : fx.cache->open(source->identity(), source->size(), source, fx.engine);
    auto ledger = fx.ledger();
    uint64_t anchor = (chunks - 1) * kChunk;
    EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, anchor, 1), anchor, 1));
    if (fragmented) {
      for (uint64_t i = 1; i < 26; i += 2) fx.warm(file, *source, i * kChunk, 1);
      fx.warm(file, *source, 26 * kChunk, 15 * kChunk - 16);
    } else {
      fx.warm(file, *source, 256 * kChunk, 640 * kChunk - 16);
    }
    // The fragmented case caps file allocations, which do not pay for submit setup.
    if (fragmented) fx.alloc->limit = fx.alloc->used.load();
    else fx.engine->limitAfterNextReservation = true;
    auto before = fx.cache->stats();
    auto length = (fragmented ? 26 : 256) * kChunk - 16;
    EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, 0, length), 0, length));
    auto after = fx.cache->stats();
    EXPECT_EQ(after.admissionAttempts - before.admissionAttempts, 1u);
    EXPECT_EQ(after.fetches - before.fetches, fragmented ? 13u : 8u);
    EXPECT_EQ(after.restoredChunks - before.restoredChunks, fragmented ? 13u : 0u);
    EXPECT_EQ(after.discardedChunks - before.discardedChunks, fragmented ? 14u : 513u);
    fx.cache->release(*ledger);
  }
}

TEST_F(CacheCoreTest, reclaim_keeps_an_optional_gap_unaffordable_after_a_fragmented_refusal) {
  for (uint64_t credit : {64 * kChunk, 65 * kChunk, 66 * kChunk, 67 * kChunk, 68 * kChunk - 1}) {
    CacheOptions options = smallOptions();
    options.reclaimBatchBytes = kChunk;
    Fixture fx(options);
    auto source = std::make_shared<GateSource>("fragmented suffix after a gap", 128 * kChunk);
    source->form = {0, 128 * kChunk, 4, (uint32_t)kChunk};
    auto file = fx.open(source);
    fx.warm(file, *source, 0, 24 * kChunk - 16);
    for (uint64_t page = 109; page < 119; page += 2) fx.warm(file, *source, page * kChunk, 1);
    auto ledger = fx.ledger();
    fx.alloc->limit = fx.alloc->used.load() + credit;
    auto before = fx.cache->stats();
    CacheRead reads[] = {fx.want(file, *source, 24 * kChunk, 64 * kChunk - 16),
                         fx.want(file, *source, 105 * kChunk, 14 * kChunk - 16)};
    Round round(2);
    round.submit(*fx.cache, *ledger, reads);
    round.wait();
    for (size_t i = 0; i < 2; ++i) EXPECT_TRUE(viewOk(round.slots[i], reads[i].extent.offset(), reads[i].extent.length()));
    auto after = fx.cache->stats();
    EXPECT_EQ(after.admissionAttempts - before.admissionAttempts, 1u);
    EXPECT_EQ(after.retiredChunks - before.retiredChunks, 17u);
    EXPECT_EQ(after.restoredChunks, before.restoredChunks);
    EXPECT_EQ(after.discardedChunks - before.discardedChunks, 17u);
    EXPECT_EQ(after.gapBytes, before.gapBytes);
    EXPECT_EQ(after.fetches - before.fetches, 7u);
    EXPECT_EQ(after.joins, before.joins);
    fx.cache->release(*ledger);
  }
}

TEST_F(CacheCoreTest, reclaim_keeps_the_paid_queue_charge_of_a_contiguous_extension) {
  CacheOptions options = smallOptions();
  options.reclaimBatchBytes = kChunk;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("paid extension", 40 * kChunk);
  source->form = {0, 2 * kChunk, 4, 128u * 1024};
  auto file = fx.open(source);
  fx.warm(file, *source, 2 * kChunk, 34 * kChunk - 16);
  auto ledger = fx.ledger();
  fx.alloc->limit = fx.alloc->used.load() + kChunk;
  auto before = fx.cache->stats();
  CacheRead reads[] = {fx.want(file, *source, 0, 1), fx.want(file, *source, kChunk, 1)};
  Round round(2);
  round.submit(*fx.cache, *ledger, reads);
  round.wait();
  EXPECT_TRUE(viewOk(round.slots[0], 0, 1));
  EXPECT_TRUE(viewOk(round.slots[1], kChunk, 1));
  auto after = fx.cache->stats();
  EXPECT_EQ(after.admissionAttempts - before.admissionAttempts, 1u);
  EXPECT_EQ(after.discardedChunks - before.discardedChunks, 1u);
  EXPECT_EQ(after.fetches - before.fetches, 1u);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, prepaid_dependency_admits_a_pure_join_without_reclaim) {
  CacheOptions options = smallOptions();
  options.reclaimBatchBytes = kChunk;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("pure join", 600 * kChunk);
  source->form = {0, 256 * kChunk, 4, 0};
  auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
  EXPECT_EQ(fx.cache->reclaim(256 * kChunk, true), 0u);  // Grow the victim buffer before tightening the account.
  fx.warm(file, *source, 256 * kChunk, 264 * kChunk - 16);
  auto ledger = fx.ledger();
  source->gated = true;
  auto read = fx.want(file, *source, 0, 256 * kChunk - 16);
  CacheRead reads[] = {read, read};
  Round held(2);
  held.submit(*fx.cache, *ledger, reads);
  EXPECT_EQ(source->held(), 1u);
  fx.engine->limitAfterNextReservation = true;
  auto before = fx.cache->stats();
  Round joined(1);
  joined.submit(*fx.cache, *ledger, std::span(&read, 1));
  auto after = fx.cache->stats();
  EXPECT_EQ(after.admissionAttempts, before.admissionAttempts);
  EXPECT_EQ(after.discardedChunks, before.discardedChunks);
  EXPECT_EQ(source->release(), 1u);
  held.wait();
  joined.wait();
  for (const auto& slot : held.slots) EXPECT_TRUE(viewOk(slot, 0, read.extent.length()));
  EXPECT_TRUE(viewOk(joined.slots[0], 0, read.extent.length()));
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, prepaid_dependency_admits_a_join_with_resident_chunks) {
  for (bool residentTail : {false, true}) {
    CacheOptions options = smallOptions();
    options.reclaimBatchBytes = kChunk;
    Fixture fx(options);
    auto source = std::make_shared<GateSource>("join with a resident prefix", (residentTail ? 5 : 4) * kChunk);
    source->form = {0, kChunk, 4, 0};
    auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
    if (residentTail) {
      EXPECT_EQ(fx.cache->reclaim(5 * kChunk, true), 0u);
    }
    fx.warm(file, *source, 0, 1);
    if (residentTail) {
      fx.warm(file, *source, kChunk, 1);
      fx.warm(file, *source, 3 * kChunk, 1);
      fx.warm(file, *source, 4 * kChunk, 1);
    } else {
      fx.warm(file, *source, 2 * kChunk, 1);
    }
    auto ledger = fx.ledger();
    source->gated = true;
    uint64_t loading = (residentTail ? 2 : 1) * kChunk;
    auto read = fx.want(file, *source, loading, 1);
    Round held(1);
    held.submit(*fx.cache, *ledger, std::span(&read, 1));
    EXPECT_EQ(source->held(), 1u);
    fx.engine->limitAfterNextReservation = true;
    auto before = fx.cache->stats();
    auto whole = fx.want(file, *source, 0, (residentTail ? 4 : 2) * kChunk - 16);
    Round joined(1);
    joined.submit(*fx.cache, *ledger, std::span(&whole, 1));
    auto after = fx.cache->stats();
    EXPECT_EQ(after.admissionAttempts, before.admissionAttempts);
    EXPECT_EQ(after.restoredChunks, before.restoredChunks);
    EXPECT_EQ(after.discardedChunks, before.discardedChunks);
    EXPECT_EQ(after.joins - before.joins, 1u);
    EXPECT_EQ(source->release(), 1u);
    held.wait();
    joined.wait();
    EXPECT_TRUE(viewOk(held.slots[0], loading, 1));
    EXPECT_TRUE(viewOk(joined.slots[0], 0, whole.extent.length()));
    fx.cache->release(*ledger);
  }
}

TEST_F(CacheCoreTest, prepaid_dependency_admits_a_join_with_a_pinned_victim) {
  CacheOptions options = smallOptions();
  options.reclaimBatchBytes = kChunk;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("join with a pinned victim", 3 * kChunk);
  source->form = {0, kChunk, 4, 0};
  auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
  auto pinned = fx.ledger();
  EXPECT_TRUE(viewOk(fx.pin(*pinned, file, *source, kChunk, 1), kChunk, 1));
  fx.warm(file, *source, 2 * kChunk, 1);
  auto ledger = fx.ledger();
  source->gated = true;
  auto read = fx.want(file, *source, 0, 1);
  Round held(1);
  held.submit(*fx.cache, *ledger, std::span(&read, 1));
  EXPECT_EQ(source->held(), 1u);
  fx.engine->limitAfterNextReservation = true;
  auto before = fx.cache->stats();
  Round joined(1);
  joined.submit(*fx.cache, *ledger, std::span(&read, 1));
  auto after = fx.cache->stats();
  EXPECT_EQ(after.admissionAttempts, before.admissionAttempts);
  EXPECT_EQ(after.discardedChunks, before.discardedChunks);
  EXPECT_EQ(after.joins - before.joins, 1u);
  EXPECT_EQ(source->release(), 1u);
  held.wait();
  joined.wait();
  EXPECT_TRUE(viewOk(held.slots[0], 0, 1));
  EXPECT_TRUE(viewOk(joined.slots[0], 0, 1));
  fx.cache->release(*ledger);
  fx.cache->release(*pinned);
}

TEST_F(CacheCoreTest, reclaim_funds_a_cold_suffix_after_a_large_resident_prefix) {
  CacheOptions options = smallOptions();
  options.reclaimBatchBytes = 16 * kChunk;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("large resident prefix", 4120 * kChunk);
  source->form = {0, 32 * kChunk, 4, 0};
  auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
  fx.warm(file, *source, 0, 4104 * kChunk - 16);
  auto ledger = fx.ledger();
  fx.engine->limit = fx.engine->used.load() + 12 * kChunk;
  auto before = fx.cache->stats();
  auto length = (4120 - 8) * kChunk - 16;
  EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, 8 * kChunk, length), 8 * kChunk, length));
  auto after = fx.cache->stats();
  EXPECT_EQ(after.admissionAttempts - before.admissionAttempts, 1u);
  EXPECT_EQ(after.discardedChunks - before.discardedChunks, 8u);
  EXPECT_EQ(after.engineBytes, before.engineBytes);  // The pass uses its original victim buffers.
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, reclaim_pays_for_required_runs_across_an_optional_gap) {
  for (bool tight : {true, false}) {
    CacheOptions options = smallOptions();
    options.reclaimBatchBytes = kChunk;
    Fixture fx(options);
    auto source = std::make_shared<GateSource>("optional gap", 200 * kChunk);
    source->form = {0, 256 * kChunk, 4, 0};
    auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
    EXPECT_EQ(fx.cache->reclaim(34 * kChunk, true), 0u);  // Allow a regression to select all 34 victims.
    fx.warm(file, *source, 161 * kChunk, 34 * kChunk - 16);
    auto ledger = fx.ledger();
    // Room for the required run and the round's bookkeeping, but not for the second run's chunk: only
    // that run needs a reclaim. Half a chunk, not an exact byte count, so the size of a fetch's
    // bookkeeping does not decide which run pays.
    if (tight) fx.engine->limit = fx.engine->used.load() + 128 * kChunk + kChunk / 2;
    auto before = fx.cache->stats();
    CacheRead reads[] = {fx.want(file, *source, 0, 128 * kChunk - 16), fx.want(file, *source, 160 * kChunk, 1)};
    Round round(2);
    round.submit(*fx.cache, *ledger, reads);
    round.wait();
    EXPECT_TRUE(viewOk(round.slots[0], 0, reads[0].extent.length()));
    EXPECT_TRUE(viewOk(round.slots[1], reads[1].extent.offset(), 1));
    auto after = fx.cache->stats();
    EXPECT_EQ(after.admissionAttempts - before.admissionAttempts, tight ? 1u : 0u);
    EXPECT_EQ(after.discardedChunks - before.discardedChunks, tight ? 2u : 0u);
    EXPECT_EQ(after.gapBytes - before.gapBytes, tight ? 0 : 32 * kChunk);
    EXPECT_EQ(after.fetches - before.fetches, tight ? 2u : 1u);
    fx.cache->release(*ledger);
  }
}

TEST_F(CacheCoreTest, reclaim_can_use_a_cheaper_merge_when_a_fresh_fetch_will_not_fit) {
  CacheOptions options = smallOptions();
  options.reclaimBatchBytes = kChunk;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("optional gap with a high queue charge", 8 * kChunk);
  constexpr uint32_t queueBytes = 128 * 1024;
  source->form = {0, 8 * kChunk, 4, queueBytes};
  auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
  fx.warm(file, *source, 5 * kChunk, 3 * kChunk - 16);
  auto ledger = fx.ledger();
  fx.engine->limit = fx.engine->used.load() + 3 * kChunk + queueBytes + 552;
  auto before = fx.cache->stats();
  CacheRead reads[] = {fx.want(file, *source, 0, 3 * kChunk - 16), fx.want(file, *source, 4 * kChunk, 1)};
  Round round(2);
  round.submit(*fx.cache, *ledger, reads);
  round.wait();
  EXPECT_TRUE(viewOk(round.slots[0], 0, reads[0].extent.length()));
  EXPECT_TRUE(viewOk(round.slots[1], reads[1].extent.offset(), 1));
  auto after = fx.cache->stats();
  EXPECT_EQ(after.admissionAttempts - before.admissionAttempts, 1u);
  EXPECT_EQ(after.discardedChunks - before.discardedChunks, 3u);
  EXPECT_EQ(after.gapBytes - before.gapBytes, kChunk);
  EXPECT_EQ(after.fetches - before.fetches, 1u);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, reclaim_extends_before_reserving_a_later_fetch) {
  CacheOptions options = smallOptions();
  options.reclaimBatchBytes = kChunk;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("gap before a later fetch", 50 * kChunk);
  constexpr uint32_t queueBytes = 128 * 1024;
  source->form = {0, 8 * kChunk, 4, queueBytes};
  auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
  EXPECT_EQ(fx.cache->reclaim(80 * kChunk, true), 0u);
  fx.warm(file, *source, 8 * kChunk, 1);
  fx.warm(file, *source, 10 * kChunk, 40 * kChunk - 16);
  auto ledger = fx.ledger();
  fx.engine->limit = fx.engine->used.load() + queueBytes + 5 * kChunk;
  auto before = fx.cache->stats();
  CacheRead reads[] = {fx.want(file, *source, 0, 3 * kChunk - 16),
                       fx.want(file, *source, 4 * kChunk, 6 * kChunk - 16)};
  Round round(2);
  round.submit(*fx.cache, *ledger, reads);
  round.wait();
  EXPECT_TRUE(viewOk(round.slots[0], 0, reads[0].extent.length()));
  EXPECT_TRUE(viewOk(round.slots[1], reads[1].extent.offset(), reads[1].extent.length()));
  auto after = fx.cache->stats();
  EXPECT_EQ(after.admissionAttempts - before.admissionAttempts, 1u);
  EXPECT_EQ(after.restoredChunks - before.restoredChunks, 1u);
  EXPECT_EQ(after.discardedChunks - before.discardedChunks, 40u);
  EXPECT_EQ(after.gapBytes - before.gapBytes, kChunk);
  EXPECT_EQ(after.fetches - before.fetches, 2u);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, reclaim_uses_file_credit_to_extend_across_a_gap) {
  CacheOptions options = smallOptions();
  options.reclaimBatchBytes = kChunk;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("gap paid by the file account", 56 * kChunk);
  source->form = {0, 64 * kChunk, 4, 32u * 1024};
  auto file = fx.open(source);
  EXPECT_EQ(fx.cache->reclaim(80 * kChunk, true), 0u);
  fx.warm(file, *source, 46 * kChunk, 10 * kChunk - 16);
  auto ledger = fx.ledger();
  fx.alloc->limit = fx.alloc->used.load() + 36 * kChunk + 2048;
  fx.engine->limit = fx.engine->used.load() + 48 * 1024;
  auto before = fx.cache->stats();
  CacheRead reads[] = {fx.want(file, *source, 0, 36 * kChunk - 16), fx.want(file, *source, 45 * kChunk, 1)};
  Round round(2);
  round.submit(*fx.cache, *ledger, reads);
  round.wait();
  EXPECT_TRUE(viewOk(round.slots[0], 0, reads[0].extent.length()));
  EXPECT_TRUE(viewOk(round.slots[1], reads[1].extent.offset(), 1));
  auto after = fx.cache->stats();
  EXPECT_EQ(after.admissionAttempts - before.admissionAttempts, 1u);
  EXPECT_EQ(after.discardedChunks - before.discardedChunks, 10u);
  EXPECT_EQ(after.gapBytes - before.gapBytes, 9 * kChunk);
  EXPECT_EQ(after.fetches - before.fetches, 1u);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, planning_error_wins_over_a_join_that_failed_during_reclaim) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("join failure during reclaim", 3 * kChunk);
  source->form = {0, kChunk, 1, 0};
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  source->gated = true;
  auto first = fx.want(file, *source, 0, 1);
  Round a(1);
  a.submit(*fx.cache, *ledger, std::span(&first, 1));
  EXPECT_EQ(source->held(), 1u);
  fx.alloc->limit = fx.alloc->used.load();
  auto io = readSourceError(source->identity(), EIO);
  source->fault = [&](const ReadOp&, uint64_t) { return io; };
  fx.onHook = [&](HookPoint point) {
    if (point == HookPoint::ADMISSION_RECLAIMED) {
      EXPECT_EQ(source->release(1), 1u);
      fx.alloc->limit = fx.alloc->used.load();
    }
  };
  auto whole = fx.want(file, *source, 0, 2 * kChunk - 16);
  Round b(1);
  b.submit(*fx.cache, *ledger, std::span(&whole, 1));
  EXPECT_EQ(source->held(), 0u);
  b.wait();
  EXPECT_TRUE(failedWith<CacheFullError>(b.slots[0].error));
  a.wait();
  EXPECT_TRUE(a.slots[0].error == io);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, a_failed_contiguous_extension_reports_its_data_charge) {
  CacheOptions options = smallOptions();
  options.evict = false;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("extension charge", 8 * kChunk);
  source->form = {0, 2 * kChunk, 4, 104};
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  fx.alloc->limit = fx.alloc->used.load() + kChunk;
  CacheRead reads[] = {fx.want(file, *source, 0, 100), fx.want(file, *source, kChunk, 100)};
  Round round(2);
  round.submit(*fx.cache, *ledger, reads);
  round.wait();
  EXPECT_TRUE(viewOk(round.slots[0], 0, 100));
  EXPECT_TRUE(failedWith<CacheFullError>(round.slots[1].error));
  try {
    if (round.slots[1].error) std::rethrow_exception(round.slots[1].error);
  } catch (const CacheFullError& error) {
    EXPECT_EQ(error.needed(), kChunk);
  }
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, eviction_off_enforces_the_cap_and_evicts_nothing) {
  CacheOptions options = smallOptions();
  options.capacityBytes = capForTwentyChunks(options);
  options.evict = false;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("bringup", kChunk * 64);
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  uint64_t loaded = 0;
  Slot last;
  for (; loaded < 64; ++loaded) {
    last = fx.pin(*ledger, file, *source, loaded * kChunk, 100);
    if (last.error) break;
  }
  EXPECT_TRUE(loaded >= 20 && loaded <= 20 + kSlack / kChunk);
  bool full = false;
  try {
    std::rethrow_exception(last.error);
  } catch (const CacheFullError& e) {
    full = true;
    EXPECT_TRUE(!e.scanned());
  } catch (...) {
  }
  EXPECT_TRUE(full);
  fx.cache->release(*ledger);
  auto later = fx.ledger();
  EXPECT_TRUE(failedWith<CacheFullError>(fx.pin(*later, file, *source, 40 * kChunk, 100).error));  // Unpinned, still kept.
  EXPECT_TRUE(fx.tryPin(*later, file, *source, 0, 100).has_value());
  EXPECT_EQ(fx.cache->stats().passes, (uint64_t)0);
  EXPECT_EQ(fx.cache->stats().admissionAttempts, (uint64_t)0);
  fx.cache->release(*later);
}

// ---- One-pass reads

struct ScanFixture : Fixture {
  static constexpr uint64_t kWindow = 8, kHot = 24, kCap = 80;  // In chunks.
  std::shared_ptr<GateSource> hot = std::make_shared<GateSource>("hot", kChunk * kHot);
  std::shared_ptr<GateSource> big = std::make_shared<GateSource>("big", kChunk * kCap * 10);
  std::shared_ptr<FileState> hotFile, bigFile;
  uint64_t cap;

  static CacheOptions options() {
    auto options = smallOptions();
    options.capacityBytes = engineOverhead(options) + kChunk * kCap;
    options.reclaimBatchBytes = kChunk * kWindow;
    return options;
  }
  ScanFixture() : Fixture(options()), cap(options().capacityBytes) {
    hotFile = open(hot);
    bigFile = open(big);
    for (uint64_t c = 0; c < kHot; c++) warm(hotFile, *hot, c * kChunk, 100);
  }
  CacheRead window(uint64_t w, bool onePass) const {
    auto read = want(bigFile, *big, w * kWindow * kChunk, kWindow * kChunk);
    read.onePass = onePass;
    return read;
  }
  // Reads the big file a window at a time, one ahead, as a flat vector scan does. `each` runs with the
  // window pinned.
  void scan(bool onePass, const std::function<void(uint64_t)>& each = {}) {
    uint64_t windows = big->size() / (kWindow * kChunk);
    std::shared_ptr<Ledger> held;
    for (uint64_t w = 0; w < windows; w++) {
      if (held) cache->release(*held);
      held = ledger();
      Round round(1);
      CacheRead read = window(w, onePass), ahead = window(std::min(w + 1, windows - 1), onePass);
      round.submit(*cache, *held, std::span(&read, 1), std::span(&ahead, 1));
      round.wait();
      ASSERT_TRUE(viewOk(round.slots[0], w * kWindow * kChunk, kWindow * kChunk));
      if (onePass && w) cache->finishedReading(*bigFile, window(w - 1, true).extent);
      EXPECT_LE(charged(), cap);
      if (each) each(w);
    }
    cache->release(*held);
    if (onePass) cache->finishedReading(*bigFile, window(windows - 1, true).extent);
  }
};

// Ten capacities go past; what other readers use stays. As ordinary reads the same scan displaces it.
TEST_F(CacheCoreTest, a_one_pass_scan_keeps_the_rest_of_the_cache) {
  for (bool onePass : {true, false}) {
    ScanFixture fx;
    uint64_t before = fx.hot->ops();
    fx.scan(onePass);
    for (uint64_t c = 0; c < fx.kHot; c++) fx.warm(fx.hotFile, *fx.hot, c * kChunk, 100);
    if (onePass) {
      EXPECT_EQ(fx.hot->ops(), before);
      EXPECT_GT(fx.cache->stats().finishedEvictions, fx.kCap * 8);
    } else {
      EXPECT_GT(fx.hot->ops(), before);
      EXPECT_EQ(fx.cache->stats().finishedEvictions, (uint64_t)0);
    }
  }
}

// An ordinary read that joins the scan's fill, or that hits its chunk afterwards, keeps the chunk.
TEST_F(CacheCoreTest, an_ordinary_read_keeps_what_a_one_pass_scan_loaded) {
  ScanFixture fx;
  auto first = fx.window(0, true);
  auto scan = fx.ledger(), reader = fx.ledger();
  fx.big->gated = true;
  Round scanned(1), joined(1);
  scanned.submit(*fx.cache, *scan, std::span(&first, 1));
  CacheRead ordinary = fx.want(fx.bigFile, *fx.big, 0, fx.kWindow * kChunk);
  joined.submit(*fx.cache, *reader, std::span(&ordinary, 1));
  fx.big->gated = false;
  fx.big->release();
  scanned.wait();
  joined.wait();
  ASSERT_TRUE(viewOk(joined.slots[0], 0, fx.kWindow * kChunk));
  fx.cache->release(*scan);
  fx.cache->release(*reader);
  auto second = fx.window(1, true);
  auto ledger = fx.ledger();
  Round round(1);
  round.submit(*fx.cache, *ledger, std::span(&second, 1));
  round.wait();
  fx.cache->release(*ledger);
  // Two kinds of hit, inside the second window: a round's and a direct pin's.
  fx.warm(fx.bigFile, *fx.big, 10 * kChunk, 100);
  auto direct = fx.ledger();
  EXPECT_TRUE(fx.tryPin(*direct, fx.bigFile, *fx.big, 12 * kChunk, 100).has_value());
  fx.cache->release(*direct);
  fx.cache->finishedReading(*fx.bigFile, first.extent);
  fx.cache->finishedReading(*fx.bigFile, second.extent);
  fx.cache->reclaim(4 * kChunk);
  auto check = fx.ledger();
  for (uint64_t c : {0, 1, 2, 3, 4, 5, 6, 7, 10, 12}) {
    EXPECT_TRUE(fx.tryPin(*check, fx.bigFile, *fx.big, c * kChunk, 100).has_value()) << c;
  }
  for (uint64_t c : {9, 11, 13}) EXPECT_FALSE(fx.tryPin(*check, fx.bigFile, *fx.big, c * kChunk, 100).has_value()) << c;
  EXPECT_EQ(fx.cache->stats().finishedEvictions, (uint64_t)4);
  fx.cache->release(*check);
}

// Without pressure nothing leaves: a second pass over data that fits reads nothing, and a range named
// again and again costs no memory. A pinned chunk survives being named.
TEST_F(CacheCoreTest, finished_ranges_are_only_a_hint) {
  ScanFixture fx;
  auto read = fx.window(0, true);
  auto ledger = fx.ledger();
  Round round(1);
  round.submit(*fx.cache, *ledger, std::span(&read, 1));
  round.wait();
  uint64_t charged = fx.charged(), ops = fx.big->ops();
  for (int i = 0; i < 5000; i++) fx.cache->finishedReading(*fx.bigFile, read.extent);
  EXPECT_EQ(fx.charged(), charged);
  fx.cache->reclaim(4 * kChunk);
  EXPECT_TRUE(viewOk(round.slots[0], 0, fx.kWindow * kChunk));
  fx.cache->release(*ledger);
  auto again = fx.ledger();
  EXPECT_TRUE(fx.tryPin(*again, fx.bigFile, *fx.big, 0, fx.kWindow * kChunk).has_value());
  EXPECT_EQ(fx.big->ops(), ops);
  fx.cache->release(*again);
}

// Finished ranges go with their file: a file that gets its id next is not evicted by them, whatever its size.
TEST_F(CacheCoreTest, finished_ranges_do_not_outlive_their_file) {
  Fixture fx;
  auto large = std::make_shared<GateSource>("large", kChunk * 4000);
  auto file = fx.open(large);
  CacheRead read = fx.want(file, *large, 3900 * kChunk, 8 * kChunk);
  read.onePass = true;
  auto ledger = fx.ledger();
  Round round(1);
  round.submit(*fx.cache, *ledger, std::span(&read, 1));
  round.wait();
  fx.cache->release(*ledger);
  ledger.reset();
  fx.cache->finishedReading(*file, read.extent);
  fx.cache->finishedReading(*file, ReadExtent(large->size(), 0, 2 * kChunk));
  read.file.reset();
  file.reset();
  fx.cache->settle();
  auto small = std::make_shared<GateSource>("small", kChunk * 2);
  auto next = fx.open(small);
  read = fx.want(next, *small, 0, 2 * kChunk);
  read.onePass = true;
  auto reader = fx.ledger();
  Round again(1);
  again.submit(*fx.cache, *reader, std::span(&read, 1));
  again.wait();
  fx.cache->release(*reader);
  fx.cache->reclaim(kChunk);
  EXPECT_EQ(fx.cache->stats().finishedEvictions, (uint64_t)0);
}

// What one scan is done with may still be pinned by another scan of the same data. A pass that gets nothing
// from those chunks turns the clock instead of failing the ask.
TEST_F(CacheCoreTest, finished_but_pinned_chunks_do_not_fail_an_admission) {
  ScanFixture fx;
  auto other = fx.ledger();
  uint64_t pinned = 48;
  for (uint64_t w = 0; w < pinned / fx.kWindow; w++) {
    CacheRead read = fx.window(w, true);
    Round round(1);
    round.submit(*fx.cache, *other, std::span(&read, 1));
    round.wait();
    ASSERT_FALSE(round.slots[0].error);
  }
  for (int again = 0; again < 20; again++) {
    for (uint64_t c = 0; c < pinned; c++) {
      fx.cache->finishedReading(*fx.bigFile, ReadExtent(fx.big->size(), c * kChunk, kChunk));
    }
  }
  // The rest of the cache is the hot set, unpinned: asks succeed at its expense.
  for (uint64_t w = 10; w < 13; w++) {
    CacheRead read = fx.window(w, true);
    auto ledger = fx.ledger();
    Round round(1);
    round.submit(*fx.cache, *ledger, std::span(&read, 1));
    round.wait();
    EXPECT_TRUE(viewOk(round.slots[0], w * fx.kWindow * kChunk, fx.kWindow * kChunk)) << w;
    fx.cache->release(*ledger);
  }
  EXPECT_EQ(fx.cache->stats().admissionWaits, (uint64_t)0);
  fx.cache->release(*other);
}

// Scans of the same file and of their own, with ordinary readers and the background thread, under pressure.
TEST_F(CacheCoreTest, concurrent_one_pass_scans) {
  auto options = smallOptions();
  options.capacityBytes = engineOverhead(options) + kChunk * 600;
  options.reclaimReserveBytes = 64 * kChunk;
  options.reclaimBatchBytes = 16 * kChunk;
  Fixture fx(options, false);
  auto hot = std::make_shared<GateSource>("hot", kChunk * 100);
  auto hotFile = fx.open(hot);
  std::vector<std::shared_ptr<GateSource>> sources;
  std::vector<std::shared_ptr<FileState>> files;
  for (int i = 0; i < 3; i++) {
    sources.push_back(std::make_shared<GateSource>("scan" + std::to_string(i), kChunk * 3000));
    files.push_back(fx.open(sources.back()));
  }
  std::atomic<bool> stop = false;
  std::atomic<uint64_t> bad = 0;
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; t++) threads.emplace_back([&, t] {
    size_t f = (size_t)std::min(t, 2);  // The last two scan the same file.
    const auto& source = *sources[f];
    std::shared_ptr<Ledger> held;
    for (uint64_t c = 0; c < 3000; c += 8) {
      auto ledger = fx.ledger();
      CacheRead read = fx.want(files[f], source, c * kChunk, 8 * kChunk);
      read.onePass = true;
      Round round(1);
      round.submit(*fx.cache, *ledger, std::span(&read, 1));
      round.wait();
      if (!viewOk(round.slots[0], c * kChunk, 8 * kChunk)) bad++;
      fx.cache->release(*ledger);
      fx.cache->finishedReading(*files[f], read.extent);
    }
  });
  std::thread reader([&] {
    for (uint64_t i = 0; !stop; i++) {
      auto ledger = fx.ledger();
      uint64_t c = i * 37 % 99;
      if (!viewOk(fx.pin(*ledger, hotFile, *hot, c * kChunk, 100), c * kChunk, 100)) bad++;
      fx.cache->release(*ledger);
    }
  });
  for (auto& thread : threads) thread.join();
  stop = true;
  reader.join();
  EXPECT_EQ(bad.load(), (uint64_t)0);
  EXPECT_GT(fx.cache->stats().finishedEvictions, (uint64_t)0);
  EXPECT_LE(fx.cache->stats().peakChargedBytes, options.capacityBytes);
}

// A failed source read fails its window and nothing else; the pins and the charge go back.
TEST_F(CacheCoreTest, a_failed_one_pass_read_leaves_nothing_behind) {
  ScanFixture fx;
  auto read = fx.window(0, true);
  uint64_t charged = fx.charged();
  fx.big->fault = [](const ReadOp&, uint64_t) { return std::make_exception_ptr(std::runtime_error("injected")); };
  auto ledger = fx.ledger();
  Round round(1);
  round.submit(*fx.cache, *ledger, std::span(&read, 1));
  round.wait();
  EXPECT_TRUE(failedWith<std::runtime_error>(round.slots[0].error));
  fx.cache->release(*ledger);
  ledger.reset();
  fx.cache->finishedReading(*fx.bigFile, read.extent);
  EXPECT_LE(fx.charged(), charged);
  fx.big->fault = nullptr;
  fx.scan(true);
}

TEST_F(CacheCoreTest, the_allocation_account_is_a_cap_too) {
  Fixture fx;
  fx.alloc->limit = kChunk * 12;
  auto source = std::make_shared<GateSource>("node", kChunk * 64);
  auto file = fx.open(source);
  auto holder = fx.ledger();
  uint64_t loaded = 0;
  Slot last;
  for (; loaded < 64; ++loaded) {
    last = fx.pin(*holder, file, *source, loaded * kChunk, 100);
    if (last.error) break;
  }
  EXPECT_TRUE(loaded >= 8 && loaded < 12);
  EXPECT_TRUE(failedWith<CacheFullError>(last.error));
  EXPECT_TRUE(fx.alloc->peak.load() <= kChunk * 12);
  EXPECT_EQ(fx.charged(), fx.cache->stats().chargedBytes);
  fx.cache->release(*holder);
  // Unpinned now: the attempt makes room under the account's limit.
  auto next = fx.ledger();
  EXPECT_TRUE(!fx.pin(*next, file, *source, 50 * kChunk, 100).error);
  EXPECT_TRUE(fx.alloc->peak.load() <= kChunk * 12);
  fx.cache->release(*next);
  file.reset();
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// ---- Loading: joins, merges, concurrency, failures

TEST_F(CacheCoreTest, concurrent_demand_joins_one_read) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("join", kChunk * 16);
  auto file = fx.open(source);
  source->gated = true;
  auto first = fx.ledger();
  auto second = fx.ledger();
  auto third = fx.ledger();
  Round a(1), b(1);
  CacheRead read = fx.want(file, *source, kChunk * 3 + 5, 100);
  // Advice starts the read; two demands meet it in flight.
  fx.cache->submit(*first, {}, std::span<const CacheRead>(&read, 1), {});
  a.submit(*fx.cache, *first, std::span<const CacheRead>(&read, 1), {});
  b.submit(*fx.cache, *second, std::span<const CacheRead>(&read, 1), {});
  EXPECT_EQ(source->ops(), (uint64_t)1);
  EXPECT_TRUE(a.pending && b.pending);
  EXPECT_TRUE(!fx.tryPin(*third, file, *source, kChunk * 3 + 5, 100).has_value());  // Loading coverage is a miss.
  EXPECT_EQ(source->release(), (size_t)1);
  a.wait(); b.wait();
  EXPECT_TRUE(viewOk(a.slots[0], kChunk * 3 + 5, 100) && viewOk(b.slots[0], kChunk * 3 + 5, 100));
  EXPECT_EQ(fx.cache->stats().joins, (uint64_t)2);
  EXPECT_EQ(fx.cache->stats().fetches, (uint64_t)1);
  for (auto& ledger : {first, second, third}) fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, runs_merge_only_across_owned_missing_chunks) {
  CacheOptions options = smallOptions();
  options.maxReadBytes = kChunk * 16;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("merge", kChunk * 256);
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  auto ops = [&] {
    auto log = source->log();
    source->clearLog();
    return log;
  };
  {  // Neighbouring asks of one round become one op, whatever order they were given in.
    Round round(3);
    CacheRead reads[3] = {fx.want(file, *source, kChunk * 2, kChunk - 16), fx.want(file, *source, 0, kChunk - 16),
                          fx.want(file, *source, kChunk, kChunk - 16)};
    round.submit(*fx.cache, *ledger, reads);
    round.wait();
    auto log = ops();
    EXPECT_EQ(log.size(), (size_t)1);
    EXPECT_TRUE(log.size() == 1 && log[0].offset == 0 && log[0].length == kChunk * 3);
    for (auto& slot : round.slots) EXPECT_TRUE(!slot.error);
  }
  {  // A one-chunk gap between two four-chunk runs: 9 read for 8 asked is within 1.25.
    Round round(2);
    CacheRead reads[2] = {fx.want(file, *source, kChunk * 10, kChunk * 4 - 16), fx.want(file, *source, kChunk * 15, kChunk * 4 - 16)};
    round.submit(*fx.cache, *ledger, reads);
    round.wait();
    auto log = ops();
    EXPECT_TRUE(log.size() == 1 && log[0].offset == kChunk * 10 && log[0].length == kChunk * 9);
    EXPECT_EQ(fx.cache->stats().gapBytes, kChunk);
    auto probe = fx.ledger();
    EXPECT_TRUE(fx.tryPin(*probe, file, *source, kChunk * 14, 8).has_value());  // The gap chunk is resident, unpinned.
    fx.cache->release(*probe);
  }
  {  // A wider gap is not read through.
    Round round(2);
    CacheRead reads[2] = {fx.want(file, *source, kChunk * 30, kChunk - 16), fx.want(file, *source, kChunk * 33, kChunk - 16)};
    round.submit(*fx.cache, *ledger, reads);
    round.wait();
    EXPECT_EQ(ops().size(), (size_t)2);
  }
  {  // Never through a resident chunk: chunk 45 is already here.
    fx.warm(file, *source, kChunk * 45, 8);
    ops();
    Slot slot = fx.pin(*ledger, file, *source, kChunk * 40, kChunk * 10 - 16);
    EXPECT_TRUE(viewOk(slot, kChunk * 40, kChunk * 10 - 16));
    auto log = ops();
    EXPECT_TRUE(log.size() == 2 && log[0].offset == kChunk * 40 && log[0].length == kChunk * 5
          && log[1].offset == kChunk * 46 && log[1].length == kChunk * 4);
  }
  {  // Never through a loading chunk: the ask waits for the other fetch and reads around it.
    source->gated = true;
    CacheRead advice = fx.want(file, *source, kChunk * 65, 8);
    fx.cache->submit(*ledger, {}, std::span<const CacheRead>(&advice, 1), {});
    Round round(1);
    CacheRead read = fx.want(file, *source, kChunk * 60, kChunk * 10 - 16);
    round.submit(*fx.cache, *ledger, std::span<const CacheRead>(&read, 1), {});
    auto log = ops();
    EXPECT_TRUE(log.size() == 3 && log[0].offset == kChunk * 65 && log[0].length == kChunk
          && log[1].offset == kChunk * 60 && log[1].length == kChunk * 5
          && log[2].offset == kChunk * 66 && log[2].length == kChunk * 4);
    EXPECT_EQ(source->release((size_t)-1, true), (size_t)3);  // Newest first.
    source->gated = false;
    round.wait();
    EXPECT_TRUE(viewOk(round.slots[0], kChunk * 60, kChunk * 10 - 16));
  }
  {  // A long run is split at the size cap.
    Slot slot = fx.pin(*ledger, file, *source, kChunk * 100, kChunk * 40 - 16);
    EXPECT_TRUE(viewOk(slot, kChunk * 100, kChunk * 40 - 16));
    auto log = ops();
    EXPECT_TRUE(log.size() == 3 && log[0].length == kChunk * 16 && log[1].length == kChunk * 16 && log[2].length == kChunk * 8);
  }
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, runs_merge_across_the_source_gap) {
  CacheOptions options = smallOptions();
  options.maxReadBytes = kChunk * 16;
  for (bool knob : {false, true}) {
    if (knob) options.mergeGapBytes = kChunk * 2;  // Overrides a source that declares no gap.
    Fixture fx(options);
    auto source = std::make_shared<GateSource>("gap", kChunk * 256);
    source->form = {0, 0, 64, 0, knob ? 0 : kChunk * 2};  // Reads through up to two missing chunks.
    auto file = fx.open(source);
    auto pins = std::make_shared<CountingPins>();
    auto ledger = fx.ledger(pins);
    // One chunk at each of count places, stride chunks apart: the ops the round issued.
    auto asks = [&](uint64_t first, size_t count, uint64_t stride) {
      Round round(count);
      std::vector<CacheRead> reads;
      for (size_t i = 0; i < count; ++i) reads.push_back(fx.want(file, *source, (first + i * stride) * kChunk, kChunk - 16));
      round.submit(*fx.cache, *ledger, reads);
      round.wait();
      for (size_t i = 0; i < count; ++i) EXPECT_TRUE(viewOk(round.slots[i], (first + i * stride) * kChunk, kChunk - 16));
      auto log = source->log();
      source->clearLog();
      return log;
    };
    {  // Every other chunk: one op, where a ratio of 1.25 would issue eight. Only the asked chunks pin.
      auto log = asks(0, 8, 2);
      EXPECT_TRUE(log.size() == 1 && log[0].offset == 0 && log[0].length == kChunk * 15);
      EXPECT_EQ(fx.cache->stats().gapBytes, kChunk * 7);
      EXPECT_EQ(pins->held.load(), kChunk * 8);
    }
    EXPECT_EQ(asks(20, 4, 4).size(), (size_t)4);  // A three-chunk gap is past the limit.
    {  // A resident chunk in the gap ends the merge.
      fx.warm(file, *source, kChunk * 41, 8);
      source->clearLog();
      EXPECT_EQ(asks(40, 2, 2).size(), (size_t)2);
    }
    {  // Merged runs still split at the size cap.
      auto log = asks(100, 16, 2);
      EXPECT_TRUE(log.size() == 2 && log[0].length == kChunk * 15 && log[1].length == kChunk * 15);
    }
    fx.cache->release(*ledger);
  }
}

TEST_F(CacheCoreTest, source_concurrency_is_respected) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("conc", kChunk * 64);
  source->form = {0, kChunk, 2};  // One chunk per op, two ops in flight.
  auto file = fx.open(source);
  source->gated = true;
  auto ledger = fx.ledger();
  Round round(1);
  CacheRead read = fx.want(file, *source, 0, kChunk * 8 - 16);
  round.submit(*fx.cache, *ledger, std::span<const CacheRead>(&read, 1), {});
  EXPECT_EQ(source->held(), (size_t)2);  // The other six stay queued inside the core.
  for (int done = 0; done < 8; ++done) {
    EXPECT_TRUE(round.pending);
    EXPECT_EQ(source->release(1), (size_t)1);
  }
  EXPECT_EQ(source->held(), (size_t)0);
  EXPECT_EQ(source->ops(), (uint64_t)8);
  EXPECT_EQ(source->peak(), (uint32_t)2);
  round.wait();
  EXPECT_TRUE(viewOk(round.slots[0], 0, kChunk * 8 - 16));
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, partial_fill_failure) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("fail", kChunk * 64);
  source->form = {0, kChunk * 2, 8};  // Two chunks per op.
  auto file = fx.open(source);
  uint64_t baseline = fx.alloc->used.load();
  auto pins = std::make_shared<CountingPins>();
  auto ledger = fx.ledger(pins);
  // Slot 0 needs three ops and the middle one fails; slot 1 is elsewhere and succeeds.
  source->fault = [](const ReadOp& op, uint64_t) -> std::exception_ptr {
    return op.offset == kChunk * 2 ? std::make_exception_ptr(std::runtime_error("injected")) : nullptr;
  };
  Round round(2);
  CacheRead reads[2] = {fx.want(file, *source, 0, kChunk * 6 - 16), fx.want(file, *source, kChunk * 20, 100)};
  round.submit(*fx.cache, *ledger, reads);
  round.wait();
  EXPECT_TRUE(failedWith<std::runtime_error>(round.slots[0].error));
  EXPECT_TRUE(viewOk(round.slots[1], kChunk * 20, 100));
  EXPECT_EQ(pins->held.load(), kChunk);  // Only the slot that succeeded holds anything.
  EXPECT_EQ(fx.cache->ledgerRecords(*ledger), (size_t)1);
  // The failed run is absent and uncharged; its neighbours loaded and stay as unpinned bytes.
  EXPECT_EQ(fx.alloc->used.load() - baseline, kChunk * 5);
  EXPECT_EQ(fx.cache->stats().loadingBytes, (uint64_t)0);
  auto probe = fx.ledger();
  EXPECT_TRUE(fx.tryPin(*probe, file, *source, 0, kChunk).has_value());
  EXPECT_TRUE(!fx.tryPin(*probe, file, *source, kChunk * 2, 8).has_value());
  EXPECT_TRUE(fx.tryPin(*probe, file, *source, kChunk * 4, 8).has_value());
  fx.cache->release(*probe);
  // A retry is a fresh acquisition: one read of exactly the missing run, and no trace of the partial write.
  source->fault = nullptr;
  source->clearLog();
  Slot retry = fx.pin(*ledger, file, *source, 0, kChunk * 6 - 16);
  EXPECT_TRUE(viewOk(retry, 0, kChunk * 6 - 16));
  auto log = source->log();
  EXPECT_TRUE(log.size() == 1 && log[0].offset == kChunk * 2 && log[0].length == kChunk * 2);
  EXPECT_EQ(fx.cache->stats().fetchFailures, (uint64_t)1);
  fx.cache->release(*ledger);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
}

TEST_F(CacheCoreTest, failure_reaches_every_waiter_once) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("waiters", kChunk * 16);
  auto file = fx.open(source);
  source->gated = true;
  source->fault = [](const ReadOp&, uint64_t number) -> std::exception_ptr {
    return number == 0 ? std::make_exception_ptr(std::runtime_error("injected")) : nullptr;
  };
  auto first = fx.ledger();
  auto second = fx.ledger();
  Round a(1), b(1);
  CacheRead read = fx.want(file, *source, kChunk, 100);
  a.submit(*fx.cache, *first, std::span<const CacheRead>(&read, 1), {});
  b.submit(*fx.cache, *second, std::span<const CacheRead>(&read, 1), {});
  EXPECT_EQ(source->release(), (size_t)1);
  source->gated = false;
  auto fresh = fx.ledger();
  EXPECT_TRUE(viewOk(fx.pin(*fresh, file, *source, kChunk, 100), kChunk, 100));
  a.wait(); b.wait();
  EXPECT_TRUE(failedWith<std::runtime_error>(a.slots[0].error));
  EXPECT_TRUE(failedWith<std::runtime_error>(b.slots[0].error));
  EXPECT_EQ(fx.cache->ledgerRecords(*first) + fx.cache->ledgerRecords(*second), (size_t)0);
  fx.cache->release(*fresh);
  fx.cache->release(*first);
  fx.cache->release(*second);
}

TEST_F(CacheCoreTest, a_transient_read_is_retried_a_bounded_number_of_times) {
  CacheOptions options = smallOptions();
  options.transientRetries = 3;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("again", kChunk * 16);
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  auto again = [] { return std::make_exception_ptr(std::system_error(EAGAIN, std::generic_category(), "queue full")); };
  uint64_t refusals = 3;
  source->fault = [&](const ReadOp&, uint64_t number) -> std::exception_ptr { return number < refusals ? again() : nullptr; };
  Slot slot = fx.pin(*ledger, file, *source, kChunk, 100);
  EXPECT_TRUE(viewOk(slot, kChunk, 100));
  EXPECT_EQ(source->ops(), (uint64_t)4);
  EXPECT_EQ(fx.cache->stats().fetchRetries, (uint64_t)3);
  // One refusal more than the policy allows fails the shared fetch, with the source's error.
  refusals = source->ops() + 4;
  Slot refused = fx.pin(*ledger, file, *source, kChunk * 5, 100);
  EXPECT_TRUE(failedWith<std::system_error>(refused.error));
  EXPECT_EQ(source->ops(), (uint64_t)8);
  EXPECT_EQ(fx.cache->stats().fetchRetries, (uint64_t)6);
  EXPECT_TRUE(!fx.tryPin(*ledger, file, *source, kChunk * 5, 100).has_value());
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, retries_wait_for_a_completion_when_ops_are_in_flight) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("again2", kChunk * 16);
  source->form = {0, kChunk, 4};
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  source->gated = true;
  Round round(1);
  CacheRead read = fx.want(file, *source, 0, kChunk * 3 - 16);
  round.submit(*fx.cache, *ledger, std::span<const CacheRead>(&read, 1), {});
  EXPECT_EQ(source->held(), (size_t)3);
  // The first completion is a refusal: with two ops still in flight it is requeued, not reissued at once.
  source->fault = [](const ReadOp&, uint64_t number) -> std::exception_ptr {
    return number == 0 ? std::make_exception_ptr(std::system_error(EAGAIN, std::generic_category(), "queue full")) : nullptr;
  };
  EXPECT_EQ(source->release(1), (size_t)1);
  EXPECT_EQ(source->held(), (size_t)2);
  EXPECT_EQ(source->release(1), (size_t)1);  // This completion paces the reissue.
  EXPECT_EQ(source->held(), (size_t)2);
  EXPECT_EQ(source->release(), (size_t)2);
  round.wait();
  EXPECT_TRUE(viewOk(round.slots[0], 0, kChunk * 3 - 16));
  EXPECT_EQ(source->ops(), (uint64_t)4);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, queued_source_bytes_are_reserved_once_per_planned_fetch) {
  const uint64_t fetches = 32;
  const uint32_t queuedBytes = 112;
  auto run = [&](uint32_t extra) {
    Fixture fx;
    auto source = std::make_shared<GateSource>("queued bytes", fetches * kChunk);
    source->form = {0, kChunk / 2, 4, extra};
    source->gated = true;
    auto file = fx.open(source);
    source->form.queuedBytes = 0;  // The reservation uses the shape captured at open.
    auto first = fx.ledger(), second = fx.ledger();
    std::vector<CacheRead> reads;
    for (uint64_t i = 0; i < fetches; ++i) reads.push_back(fx.want(file, *source, i * kChunk, 1));
    Round round(fetches), join(1);
    auto before = fx.engine->used.load();
    round.submit(*fx.cache, *first, reads, {});
    EXPECT_EQ(source->held(), 4u);
    EXPECT_EQ(fx.cache->stats().loadingBytes, fetches * kChunk);
    uint64_t planned = fx.engine->used.load() - before;
    EXPECT_EQ(fx.engine->used.load(), fx.cache->stats().engineBytes);
    join.submit(*fx.cache, *second, std::span(reads).first(1), {});
    auto joined = fx.engine->used.load() - before;
    source->fault = [](const ReadOp&, uint64_t n) {
      return n == 0 ? std::make_exception_ptr(std::system_error(EAGAIN, std::generic_category())) : nullptr;
    };
    EXPECT_EQ(source->release(2), 2u);  // Requeue a refused op and complete one half of another fetch.
    EXPECT_EQ(fx.cache->stats().fetchRetries, 1u);
    EXPECT_EQ(fx.cache->stats().loadingBytes, fetches * kChunk);
    EXPECT_EQ(fx.engine->used.load(), before + joined);
    source->release();
    EXPECT_EQ(source->ops(), 2 * fetches + 1);
    EXPECT_EQ(fx.cache->stats().loadingBytes, 0u);
    round.wait(); join.wait();
    uint64_t settled = fx.engine->used.load() - before;
    EXPECT_TRUE(viewOk(join.slots[0], 0, 1));
    for (uint64_t i = 0; i < fetches; ++i) {
      EXPECT_TRUE(viewOk(round.slots[i], i * kChunk, 1));
    }
    fx.cache->release(*first);
    fx.cache->release(*second);
    first.reset(); second.reset(); reads.clear(); file.reset();
    fx.cache.reset();
    EXPECT_EQ(fx.charged(), 0u);
    return std::array{planned, joined, settled};
  };
  auto base = run(0), charged = run(queuedBytes);
  EXPECT_EQ(charged[0] - base[0], fetches * queuedBytes);
  EXPECT_EQ(charged[1] - base[1], fetches * queuedBytes);
  EXPECT_EQ(charged[2], base[2]);
}

TEST_F(CacheCoreTest, refused_source_metadata_rolls_back_data_reservation) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("metadata refusal", 4 * kChunk);
  source->form.queuedBytes = 1 << 20;
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  auto before = fx.cache->stats();
  auto fileBytes = fx.alloc->used.load();
  fx.engine->limit = before.engineBytes + (1 << 18);
  Slot slot = fx.pin(*ledger, file, *source, 0, 1);
  EXPECT_TRUE(failedWith<CacheFullError>(slot.error));
  if (failedWith<CacheFullError>(slot.error)) {
    try { std::rethrow_exception(slot.error); }
    catch (const CacheFullError& error) { EXPECT_TRUE(error.needed() > source->form.queuedBytes + kChunk); }
  }
  EXPECT_EQ(source->ops(), 0u);
  EXPECT_EQ(fx.cache->stats().loadingBytes, 0u);
  auto after = fx.cache->stats();
  EXPECT_EQ(fx.alloc->used.load(), fileBytes);
  EXPECT_EQ(fx.charged(), after.chargedBytes);
  EXPECT_TRUE(after.engineBytes - before.engineBytes < source->form.queuedBytes);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, pread_node_allocation_failure_keeps_the_completion) {
  char path[] = "/tmp/luxir-pread-node-XXXXXX";
  int fd = ::mkstemp(path);
  EXPECT_TRUE(fd >= 0);
  if (fd < 0) return;
  EXPECT_EQ(::ftruncate(fd, 1), 0);
  ::close(fd);
  auto pool = std::make_shared<ReadIOPool>(1);
  PreadReadSource source(path, pool, {"test", "ns", "1", ""});
  ::unlink(path);
  char dest = '?';
  ReadOp op = {0, 1, &dest};
  int calls = 0;
  size_t index = 1;
  std::exception_ptr error;
  ReadDone done = [&](size_t i, std::exception_ptr failure) noexcept {
    ++calls;
    index = i;
    error = std::move(failure);
  };
  newCalls = 0;
  failNewAt = 0;
  countingNews = true;
  source.read(std::span(&op, 1), std::move(done));
  countingNews = false;
  failNewAt = -1;
  EXPECT_EQ(newCalls, 1u);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(index, 0u);
  EXPECT_TRUE(failedWith<std::bad_alloc>(error));
  EXPECT_EQ(dest, '?');
}

TEST_F(CacheCoreTest, pread_releases_its_reported_queue_node_before_completion) {
  char path[] = "/tmp/luxir-pread-node-XXXXXX";
  int fd = ::mkstemp(path);
  EXPECT_TRUE(fd >= 0);
  if (fd < 0) return;
  EXPECT_EQ(::ftruncate(fd, 1), 0);
  ::close(fd);
  std::binary_semaphore parked(0), resume(0);
  char dest = '?';
  size_t remaining = 1;
  {
    auto pool = std::make_shared<ReadIOPool>(1);
    PreadReadSource source(path, pool, {"test", "ns", "1", ""});
    ::unlink(path);
    if (!pool->enqueue([&] { parked.release(); resume.acquire(); })) {
      EXPECT_TRUE(false);
      return;
    }
    parked.acquire();
    ReadOp op = {0, 1, &dest};
    ReadDone done = [&](size_t i, std::exception_ptr error) noexcept {
      remaining = trackedCount;
      EXPECT_TRUE(i == 0 && !error);
    };
    startTrackingNews();
    source.read(std::span(&op, 1), std::move(done));
    trackingNews = false;
    EXPECT_EQ(trackedCount, 1u);
    EXPECT_EQ(trackedBytes, source.shape().queuedBytes);
    resume.release();
  }
  EXPECT_EQ(remaining, 0u);
  EXPECT_EQ(dest, '\0');
}

TEST_F(CacheCoreTest, expiry_is_terminal_for_missing_chunks_only) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("expire", kChunk * 64);
  source->form = {0, kChunk, 1};  // One op at a time, so later ops wait inside the core.
  auto file = fx.open(source);
  auto pins = std::make_shared<CountingPins>();
  auto ledger = fx.ledger(pins);
  Slot before = fx.pin(*ledger, file, *source, 0, 100);
  EXPECT_TRUE(viewOk(before, 0, 100));
  uint64_t charged = fx.alloc->used.load();
  source->gated = true;
  source->fault = [&](const ReadOp&, uint64_t) { return readSourceError(source->identity(), ESTALE); };
  Round round(2);
  CacheRead reads[2] = {fx.want(file, *source, kChunk * 4, kChunk * 3 - 16), fx.want(file, *source, kChunk * 20, 100)};
  round.submit(*fx.cache, *ledger, reads, {});
  EXPECT_EQ(source->held(), (size_t)1);
  uint64_t issued = source->ops();
  EXPECT_EQ(source->release(), (size_t)1);
  round.wait();
  // The first op proved the file gone: the three ops still queued fail without being issued.
  EXPECT_EQ(source->ops(), issued);
  for (auto& slot : round.slots) {
    bool expired = false;
    try {
      if (slot.error) std::rethrow_exception(slot.error);
    } catch (const ReadExpiredError& e) {
      expired = e.identity() == source->identity() && e.code().value() == ESTALE;
    } catch (...) {
    }
    EXPECT_TRUE(expired);
  }
  EXPECT_EQ(fx.alloc->used.load(), charged);
  EXPECT_EQ(fx.cache->stats().loadingBytes, (uint64_t)0);
  // Later asks for missing bytes fail at once, with no read.
  Slot later = fx.pin(*ledger, file, *source, kChunk * 40, 100);
  EXPECT_TRUE(failedWith<ReadExpiredError>(later.error));
  EXPECT_EQ(source->ops(), issued);
  // Resident bytes stay served, to this ledger and to new ones.
  auto fresh = fx.ledger();
  EXPECT_TRUE(fx.tryPin(*fresh, file, *source, 0, 100).has_value());
  EXPECT_TRUE(viewOk(fx.pin(*fresh, file, *source, 0, 100), 0, 100));
  EXPECT_TRUE(checkPattern(before.view.data(), 0, 100));
  EXPECT_EQ(pins->held.load(), kChunk);
  fx.cache->release(*fresh);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, advisory_work_never_pins_and_outlives_its_round) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("advise", kChunk * 16);
  auto file = fx.open(source);
  source->gated = true;
  {
    auto round = fx.ledger(std::make_shared<CountingPins>());
    CacheRead advice = fx.want(file, *source, kChunk * 2, kChunk * 2 - 16);
    auto submitted = fx.cache->submit(*round, {}, std::span(&advice, 1), {});
    EXPECT_TRUE(!submitted.pending && !submitted.error);
    EXPECT_EQ(fx.cache->ledgerRecords(*round), (size_t)0);
    fx.cache->release(*round);
  }  // The ledger is gone before the read completes.
  EXPECT_EQ(source->release(), (size_t)1);
  auto reader = fx.ledger();
  EXPECT_TRUE(fx.tryPin(*reader, file, *source, kChunk * 2, kChunk * 2 - 16).has_value());
  fx.cache->release(*reader);
  fx.cache->reclaim(kChunk * 16, true);
  EXPECT_EQ(fx.cache->stats().discardedChunks, (uint64_t)2);  // Nothing held it.
  // A failed advisory read fails nothing.
  source->fault = [](const ReadOp&, uint64_t) { return std::make_exception_ptr(std::runtime_error("injected")); };
  CacheRead advice = fx.want(file, *source, kChunk * 9, 100);
  auto round = fx.ledger();
  fx.cache->submit(*round, {}, std::span<const CacheRead>(&advice, 1), {});
  EXPECT_EQ(source->release(), (size_t)1);
  EXPECT_TRUE(!fx.tryPin(*round, file, *source, kChunk * 9, 100).has_value());
  fx.cache->release(*round);
}

// ---- Files

TEST_F(CacheCoreTest, repeated_opens_share_one_state) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("same", kChunk * 16);
  auto first = fx.open(source);
  auto twin = std::make_shared<GateSource>("same", kChunk * 16);  // Another handle of the same immutable file.
  auto second = fx.open(twin);
  EXPECT_TRUE(first.get() == second.get());
  fx.warm(first, *source, 0, kChunk);
  auto ledger = fx.ledger();
  EXPECT_TRUE(fx.tryPin(*ledger, second, *twin, 0, 100).has_value());
  EXPECT_EQ(twin->ops(), (uint64_t)0);
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)1);
  // The same identity with another size is an error, as is a source that disagrees with what is opened.
  auto liar = std::make_shared<GateSource>("same", kChunk * 17);
  bool conflict = false;
  try {
    fx.open(liar);
  } catch (const std::invalid_argument&) {
    conflict = true;
  }
  EXPECT_TRUE(conflict);
  bool mismatch = false;
  try {
    fx.cache->open(source->identity(), kChunk * 15, source, fx.alloc);
  } catch (const std::invalid_argument&) {
    mismatch = true;
  }
  EXPECT_TRUE(mismatch);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, a_reservation_that_fails_fails_the_open) {
  {
    // With 1 GiB chunks a file can pass the chunk-count limit and still exceed the address space.
    CacheOptions options = smallOptions();
    options.chunkBytes = (uint64_t)1 << 30;
    Fixture big(options);
    auto huge = std::make_shared<GateSource>("huge", (uint64_t)1 << 50);
    huge->dry = true;
    bool refused = false;
    try {
      big.open(huge);
    } catch (const std::system_error& e) {
      refused = e.code().value() == ENOMEM;
    }
    EXPECT_TRUE(refused);
    EXPECT_EQ(big.cache->stats().files, (uint64_t)0);
    EXPECT_EQ(big.alloc->used.load(), (uint64_t)0);
    EXPECT_EQ(big.cache->stats().chargedBytes, big.engine->used.load());  // Only the engine's own fixed part.
  }
  Fixture fx;
  auto tooMany = std::make_shared<GateSource>("many", (uint64_t)1 << 62);
  tooMany->dry = true;
  bool refused = false;
  try {
    fx.open(tooMany);
  } catch (const std::length_error&) {
    refused = true;
  }
  EXPECT_TRUE(refused);
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)0);
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
  // A large file that fits the address space costs only its chunk state until bytes are read.
  auto large = std::make_shared<GateSource>("large", (uint64_t)1 << 40);
  auto file = fx.open(large);
  auto ledger = fx.ledger();
  uint64_t offset = ((uint64_t)1 << 40) - 5000;
  EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *large, offset, 4000), offset, 4000));
  EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *large, 12345, 100), 12345, 100));
  fx.cache->reclaim(kChunk * 16, true);
  EXPECT_EQ(fx.cache->stats().restoredChunks, (uint64_t)3);
  fx.cache->release(*ledger);
  fx.cache->reclaim(kChunk * 16, true);
  EXPECT_EQ(fx.cache->stats().discardedChunks, (uint64_t)3);
  file.reset();
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
  // An empty file opens and pins nothing.
  auto none = std::make_shared<GateSource>("none", 0);
  auto empty = fx.open(none);
  auto reader = fx.ledger();
  auto view = fx.tryPin(*reader, empty, *none, 0, 0);
  EXPECT_TRUE(view && view->empty());
  fx.cache->release(*reader);
}

// Review item 3. One image per identity for as long as anything retains it: here only a ledger record
// does. The first version of this test required the opposite (a second, cold state on reopen).
TEST_F(CacheCoreTest, a_ledger_record_keeps_the_one_state_of_its_identity) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("alive", kChunk * 16);
  auto file = fx.open(source);
  auto pins = std::make_shared<CountingPins>();
  auto ledger = fx.ledger(pins);
  Slot slot = fx.pin(*ledger, file, *source, kChunk * 3, 500);
  EXPECT_TRUE(viewOk(slot, kChunk * 3, 500));
  fx.warm(file, *source, kChunk * 8, 100);
  FileState* old = file.get();
  uint64_t charged = fx.alloc->used.load();
  file.reset();  // The last handle. The view must stay valid: the ledger's record names the file.
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)1);
  EXPECT_EQ(fx.alloc->used.load(), charged);
  EXPECT_TRUE(checkPattern(slot.view.data(), kChunk * 3, 500));
  // A conflicting size is still a conflict, though no handle is left to notice.
  auto liar = std::make_shared<GateSource>("alive", kChunk * 17);
  bool conflict = false;
  try {
    fx.open(liar);
  } catch (const std::invalid_argument&) {
    conflict = true;
  }
  EXPECT_TRUE(conflict);
  // Opened again, the identity is the same state: same bytes at the same addresses, no second charge.
  auto reopened = fx.open(source);
  EXPECT_TRUE(reopened.get() == old);
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)1);
  EXPECT_EQ(fx.alloc->used.load(), charged);
  auto other = fx.ledger();
  uint64_t reads = source->ops();
  auto shared = fx.tryPin(*other, reopened, *source, kChunk * 3, 500);
  EXPECT_TRUE(shared && shared->data() == slot.view.data());
  EXPECT_TRUE(fx.tryPin(*other, reopened, *source, kChunk * 8, 100).has_value());  // The unpinned chunk is still here too.
  EXPECT_EQ(source->ops(), reads);
  fx.cache->release(*other);
  // Closed again while the first record still names it, then the record goes: now the state does.
  reopened.reset();
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)1);
  EXPECT_TRUE(checkPattern(slot.view.data(), kChunk * 3, 500));
  fx.cache->release(*ledger);
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)0);
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
  // And only now is the identity free for a state of another size.
  auto resized = fx.open(liar);
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)1);
}

TEST_F(CacheCoreTest, item_record_keeps_a_closed_identity_until_reopen) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("item alive", 3 * kChunk);
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  fx.warm(file, *source, kChunk, 32);
  const char* data = nullptr;
  {
    ItemRecords item;
    EXPECT_TRUE(item.tryCheckout(*ledger, *file, 1));
    if (!item) return;
    data = item.tryBindScratch(kChunk, 32);
    EXPECT_TRUE(data);
    if (!data) return;
    auto* old = file.get();
    file.reset();
    fx.cache->settle();
    EXPECT_EQ(fx.cache->stats().files, 1u);
    EXPECT_TRUE(checkPattern(data, kChunk, 32));
    file = fx.open(source);
    EXPECT_TRUE(file.get() == old);
    EXPECT_TRUE(item.tryBindScratch(kChunk, 32) == data);
    EXPECT_EQ(fx.cache->reclaim(3 * kChunk, true), 0u);
  }
  EXPECT_EQ(fx.cache->reclaim(3 * kChunk, true), kChunk);
  file.reset();
  fx.cache->settle();
  EXPECT_EQ(fx.cache->stats().files, 0u);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, a_read_in_flight_keeps_the_file_state_alive) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("flight", kChunk * 16);
  auto file = fx.open(source);
  source->gated = true;
  auto ledger = fx.ledger();
  CacheRead advice = fx.want(file, *source, kChunk, 100);
  fx.cache->submit(*ledger, {}, std::span<const CacheRead>(&advice, 1), {});
  advice.file.reset();
  file.reset();
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)1);
  EXPECT_EQ(source->release(), (size_t)1);  // Completes into the state, then lets it go.
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)0);
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
  fx.cache->release(*ledger);
}

// ---- The fix round: the findings of the review of 2026-11-29, each as a test

std::exception_ptr queueFull() {
  return std::make_exception_ptr(std::system_error(EAGAIN, std::generic_category(), "queue full"));
}

// Whether the page at this address holds memory.
bool inCore(const char* address) {
  unsigned char state = 0;
  void* page = (void*)((uintptr_t)address & ~(uintptr_t)4095);
  return ::mincore(page, 4096, &state) == 0 && (state & 1);
}

TEST_F(CacheCoreTest, a_retry_keeps_the_file_alive_during_reentry) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("retrylife", kChunk * 16);
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  CacheRead advice = fx.want(file, *source, kChunk, 100);
  source->gated = true;
  source->fault = [](const ReadOp&, uint64_t number) { return number == 0 ? queueFull() : nullptr; };
  fx.cache->submit(*ledger, {}, std::span(&advice, 1), {});
  EXPECT_EQ(source->held(), (size_t)1);
  source->gated = false;

  std::binary_semaphore queued(0), proceed(0);
  fx.onHook = [&](HookPoint point) {
    if (point == HookPoint::RETRY_QUEUED) {
      queued.release();
      proceed.acquire();
    }
  };
  std::thread retrying([&] { EXPECT_EQ(source->release(1), (size_t)1); });
  bool reached = queued.try_acquire_for(std::chrono::seconds(10));
  EXPECT_TRUE(reached);
  if (reached) {
    // This submit issues and finishes the requeued fetch while the first completion is paused.
    fx.cache->submit(*ledger, {}, std::span(&advice, 1), {});
    EXPECT_EQ(fx.cache->stats().fetches, 1u);
    EXPECT_EQ(fx.cache->stats().loadingBytes, 0u);
    advice.file.reset();
    file.reset();
    EXPECT_EQ(fx.cache->stats().files, 1u);  // Only the paused completion keeps the file open.
  }
  proceed.release();
  retrying.join();
  if (reached) {
    EXPECT_EQ(fx.cache->stats().files, 0u);
    EXPECT_EQ(fx.alloc->used.load(), 0u);
  }
  EXPECT_EQ(source->ops(), 2u);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, a_throwing_shape_leaves_open_accounts_unchanged) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("shape", kChunk * 16);
  uint64_t fileBytes = fx.alloc->used.load();
  uint64_t engineBytes = fx.engine->used.load();
  source->failShape = true;
  bool threw = false;
  try {
    fx.open(source);
  } catch (const std::runtime_error& error) {
    threw = std::string_view(error.what()) == "injected shape failure";
  }
  EXPECT_TRUE(threw);
  EXPECT_EQ(fx.cache->stats().files, 0u);
  EXPECT_EQ(fx.alloc->used.load(), fileBytes);
  EXPECT_EQ(fx.engine->used.load(), engineBytes);
}

// Review item 3, second half. Two opens of one identity that both found nothing: the one that
// publishes second must check the size against the winner, as the first lookup does.
TEST_F(CacheCoreTest, opens_that_race_agree_on_size_or_fail) {
  for (bool sameSize : {true, false}) {
    Fixture fx;
    auto source = std::make_shared<GateSource>("race", kChunk * 16);
    auto rival = std::make_shared<GateSource>("race", sameSize ? kChunk * 16 : kChunk * 17);
    std::shared_ptr<FileState> second;
    bool raced = false;
    fx.onHook = [&](HookPoint at) {
      if (at != HookPoint::OPEN_BUILT || raced) return;
      raced = true;
      second = fx.open(rival);  // The other open publishes first.
    };
    std::shared_ptr<FileState> first;
    bool conflict = false;
    try {
      first = fx.open(source);
    } catch (const std::invalid_argument&) {
      conflict = true;
    }
    EXPECT_TRUE(raced && second);
    if (sameSize) {
      EXPECT_TRUE(first && first.get() == second.get());
    } else {
      EXPECT_TRUE(conflict && !first);
    }
    EXPECT_EQ(fx.cache->stats().files, (uint64_t)1);
    EXPECT_TRUE(fx.alloc->used.load() > 0);
    first.reset();
    second.reset();
    EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);  // The loser's state and its charges went when it lost.
    EXPECT_EQ(fx.cache->stats().chargedBytes, fx.engine->used.load());
  }
}

// Review item 4. Every allocation of the core is under the cap, also the ones that hold no data.
TEST_F(CacheCoreTest, ledgers_alone_cannot_exceed_the_cap) {
  CacheOptions options = smallOptions();
  options.capacityBytes = engineOverhead(options) + 512 * 1024;
  Fixture fx(options);
  std::vector<std::shared_ptr<Ledger>> ledgers;
  bool refused = false;
  for (int i = 0; i < 20000 && !refused; ++i) {
    try {
      ledgers.push_back(fx.ledger());
    } catch (const CacheFullError&) {
      refused = true;
    }
  }
  EXPECT_TRUE(refused);
  EXPECT_TRUE(ledgers.size() > 100 && ledgers.size() < 4000);
  CacheStats full = fx.cache->stats();
  EXPECT_TRUE(full.peakChargedBytes <= options.capacityBytes);
  // Released and destroyed, the ledgers leave their groups pooled and charged, and their thread's
  // shard keeps a few of their blocks; the other blocks go back. The same number fits again, exactly.
  size_t held = ledgers.size();
  for (auto& ledger : ledgers) fx.cache->release(*ledger);
  ledgers.clear();
  EXPECT_TRUE(fx.cache->stats().chargedBytes + (held - 64) * 1024 < full.chargedBytes);
  for (size_t i = 0; i < held; ++i) ledgers.push_back(fx.ledger());
  CacheStats again = fx.cache->stats();
  EXPECT_EQ(again.chargedBytes, full.chargedBytes);
  EXPECT_EQ(again.ledgerGroups, full.ledgerGroups);
  EXPECT_EQ(again.ledgerNodes, full.ledgerNodes);
  for (auto& ledger : ledgers) fx.cache->release(*ledger);
  ledgers.clear();
  // A thread's next requests come out of what its last ones left: not one reservation, not one byte.
  auto requests = [&] {
    for (int i = 0; i < 16; ++i) ledgers.push_back(fx.ledger(std::make_shared<CountingPins>()));
    for (auto& ledger : ledgers) fx.cache->release(*ledger);
    ledgers.clear();
  };
  requests();
  uint64_t reservations = fx.engine->attempts.load();
  uint64_t charged = fx.cache->stats().chargedBytes;
  for (int i = 0; i < 50; ++i) requests();
  EXPECT_EQ(fx.engine->attempts.load(), reservations);
  EXPECT_EQ(fx.cache->stats().chargedBytes, charged);
}

// Data that fills the cap stops short of it by the part kept for bookkeeping: new ledgers and pins of
// resident bytes still fit, here with eviction off, so that nothing could have made room for them.
TEST_F(CacheCoreTest, data_at_the_cap_leaves_room_for_bookkeeping) {
  CacheOptions options = smallOptions();
  options.evict = false;
  uint64_t fixed = engineOverhead(options);
  options.bookkeepingReserveBytes = fixed + 256 * 1024;
  options.capacityBytes = fixed + 256 * 1024 + 1024 * kChunk + kSlack;
  Fixture fx(options, false);
  auto source = std::make_shared<GateSource>("floor", kChunk * 2048);
  source->logging = false;
  auto file = fx.open(source);
  uint64_t loaded = 0;
  for (; loaded < 2048; ++loaded) {
    auto loader = fx.ledger();
    Slot slot = fx.pin(*loader, file, *source, loaded * kChunk, 100);
    fx.cache->release(*loader);
    if (slot.error) break;
  }
  EXPECT_TRUE(loaded >= 1000 && loaded <= 1024 + kSlack / kChunk);  // Data took its share and was refused the rest.
  CacheStats full = fx.cache->stats();
  EXPECT_TRUE(full.chargedBytes + 200 * 1024 <= options.capacityBytes);
  // Sixteen requests arrive, each with an account and pins of resident bytes: none is refused.
  std::vector<std::shared_ptr<Ledger>> ledgers;
  bool refused = false;
  try {
    for (int i = 0; i < 16; ++i) {
      ledgers.push_back(fx.ledger(std::make_shared<CountingPins>()));
      for (uint64_t c = 0; c < 32; ++c) {
        EXPECT_TRUE(fx.tryPin(*ledgers.back(), file, *source, (c * 31 + (uint64_t)i) * kChunk, 100).has_value());
      }
    }
  } catch (const CacheFullError&) {
    refused = true;
  }
  EXPECT_TRUE(!refused);
  EXPECT_TRUE(fx.cache->stats().peakChargedBytes <= options.capacityBytes);
  // And data still cannot have what is left of the reserve.
  auto late = fx.ledger();
  EXPECT_TRUE(fx.pin(*late, file, *source, 2047 * kChunk, 100).error != nullptr);
  fx.cache->release(*late);
  for (auto& ledger : ledgers) fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, bookkeeping_is_exhausted_without_filling_data) {
  CacheOptions options = smallOptions();
  options.evict = false;
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("meta", kChunk * 4096);
  source->logging = false;
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 4096);
  auto pins = std::make_shared<CountingPins>();
  auto ledger = fx.ledger(pins);
  EXPECT_TRUE(fx.tryPin(*ledger, file, *source, 0, 100).has_value());
  // Room for a few more nodes, not for the ledger's next index table.
  fx.engine->limit = fx.engine->used.load() + 6 * 1024;
  uint64_t data = fx.alloc->used.load();
  uint64_t pinned = 1;
  bool refused = false;
  for (uint64_t i = 1; i < 4096 && !refused; ++i) {
    try {
      EXPECT_TRUE(fx.tryPin(*ledger, file, *source, i * kChunk, 100).has_value());
      ++pinned;
    } catch (const CacheFullError& full) {
      refused = true;
      EXPECT_TRUE(!full.scanned());
    }
  }
  EXPECT_TRUE(refused && pinned > 50 && pinned < 1000);
  EXPECT_EQ(fx.alloc->used.load(), data);          // The data account was not touched.
  EXPECT_TRUE(fx.engine->peak.load() <= fx.engine->limit);
  // The refused pin left nothing behind, and refusing it again and again grows nothing.
  EXPECT_EQ(pins->held.load(), pinned * kChunk);
  EXPECT_EQ(fx.cache->ledgerRecords(*ledger), (size_t)pinned);
  uint64_t used = fx.engine->used.load();
  for (int k = 0; k < 200; ++k) {
    bool again = false;
    try {
      fx.tryPin(*ledger, file, *source, pinned * kChunk, 100);
    } catch (const CacheFullError&) {
      again = true;
    }
    EXPECT_TRUE(again);
  }
  EXPECT_EQ(fx.cache->ledgerRecords(*ledger), (size_t)pinned);
  EXPECT_EQ(fx.engine->used.load(), used);
  EXPECT_EQ(pins->held.load(), pinned * kChunk);
  EXPECT_TRUE(fx.tryPin(*ledger, file, *source, 0, 100).has_value());  // What it holds, it still finds.
  // Pool reuse: the next ledger pins as much with the nodes and the cover array the first left.
  uint64_t nodes = fx.cache->stats().ledgerNodes;
  fx.cache->release(*ledger);
  ledger.reset();
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
  auto next = fx.ledger(pins);
  for (uint64_t i = 0; i < pinned; ++i) EXPECT_TRUE(fx.tryPin(*next, file, *source, i * kChunk, 100).has_value());
  EXPECT_EQ(fx.cache->stats().ledgerNodes, nodes);
  EXPECT_TRUE(fx.engine->peak.load() <= fx.engine->limit);
  fx.cache->release(*next);
  next.reset();
  file.reset();
  fx.cache.reset();
  EXPECT_EQ(fx.engine->used.load(), (uint64_t)0);  // The engine gives all of its bookkeeping back.
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// Review item 5, first half. Adoption transfers nodes; it must not allocate, whatever it has to index.
TEST_F(CacheCoreTest, adoption_allocates_nothing) {
  for (bool parented : {true, false}) {
    Fixture fx;
    auto source = std::make_shared<GateSource>("adoptalloc", kChunk * 4096);
    source->logging = false;
    auto file = fx.open(source);
    fx.warm(file, *source, 0, kChunk * 4096);
    auto pins = std::make_shared<CountingPins>();
    std::shared_ptr<Ledger> scope = fx.ledger(pins);
    EXPECT_TRUE(fx.tryPin(*scope, file, *source, 0, 100).has_value());
    for (int rounds = 0; rounds < 3; ++rounds) {
      auto round = fx.cache->createLedger(ReadRole::REQUEST, pins, parented ? scope : nullptr);
      // More new entries than the scope's index has room for when the round begins.
      for (uint64_t i = 0; i < 300; ++i) {
        EXPECT_TRUE(fx.tryPin(*round, file, *source, (1 + rounds * 300 + i) * 2 * kChunk, 100).has_value());
      }
      uint64_t reservations = fx.engine->attempts.load() + fx.alloc->attempts.load();
      countingNews = true;
      newCalls = 0;
      fx.cache->adopt(*scope, *round);
      countingNews = false;
      EXPECT_EQ(newCalls, (size_t)0);
      EXPECT_EQ(fx.engine->attempts.load() + fx.alloc->attempts.load(), reservations);
      EXPECT_EQ(pins->held.load(), kChunk * (1 + (rounds + 1) * 300));
    }
    // Everything adopted is the scope's. Asking for it again takes no charge, and at most one more
    // record for an entry that an unparented round could not have indexed without allocating.
    size_t records = fx.cache->ledgerRecords(*scope);
    EXPECT_EQ(records, (size_t)901);
    for (int pass = 0; pass < 3; ++pass) {
      for (uint64_t i = 0; i < 900; ++i) EXPECT_TRUE(fx.tryPin(*scope, file, *source, (1 + i) * 2 * kChunk, 100).has_value());
      if (pass == 0) records = fx.cache->ledgerRecords(*scope);
    }
    EXPECT_TRUE(records <= (parented ? (size_t)901 : (size_t)1802));
    EXPECT_EQ(fx.cache->ledgerRecords(*scope), records);
    EXPECT_EQ(pins->held.load(), kChunk * 901);
    fx.cache->reclaim(kChunk * 4096, true);
    EXPECT_EQ(fx.cache->stats().restoredChunks, (uint64_t)901);
    fx.cache->release(*scope);
    EXPECT_EQ(pins->held.load(), (uint64_t)0);
  }
}

// Review item 5, second half. Asks [i, j] for every i and growing j: one record per start, not one
// per ask.
TEST_F(CacheCoreTest, records_follow_starts_not_asks) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("starts", kChunk * 64);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 64);
  auto pins = std::make_shared<CountingPins>();
  std::shared_ptr<Ledger> scope = fx.ledger(pins);
  const uint64_t starts = 40;
  size_t asks = 0;
  for (uint64_t j = 0; j < starts; ++j) {
    for (uint64_t i = 0; i <= j; ++i, ++asks) {
      uint64_t offset = i * kChunk, length = (j - i) * kChunk + 100;  // Chunks i to j.
      // Half directly, half through a child round that is adopted: both must fold into the same record.
      if ((i + j) % 2) {
        auto view = fx.tryPin(*scope, file, *source, offset, length);
        EXPECT_TRUE(view && checkPattern(view->data(), offset, length));
      } else {
        auto round = fx.cache->createLedger(ReadRole::REQUEST, pins, scope);
        EXPECT_TRUE(viewOk(fx.pin(*round, file, *source, offset, length), offset, length));
        fx.cache->adopt(*scope, *round);
      }
    }
  }
  EXPECT_EQ(asks, (size_t)820);
  EXPECT_TRUE(fx.cache->ledgerRecords(*scope) <= starts);
  EXPECT_TRUE(fx.cache->ledgerNodes(*scope) <= 2);
  EXPECT_EQ(pins->held.load(), kChunk * starts);
  // The one record per start still holds everything its asks were given.
  fx.cache->reclaim(kChunk * 64, true);
  EXPECT_EQ(fx.cache->stats().restoredChunks, starts);
  auto whole = fx.tryPin(*scope, file, *source, 0, kChunk * (starts - 1) + 100);
  EXPECT_TRUE(whole && checkPattern(whole->data(), 0, kChunk * (starts - 1) + 100));
  fx.cache->release(*scope);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
}

TEST_F(CacheCoreTest, expiry_discards_partial_reads_in_either_completion_order) {
  for (bool expiryFirst : {false, true}) {
    Fixture fx;
    auto source = std::make_shared<GateSource>("retryexpire", kChunk * 16);
    source->form = {0, kChunk, 2, 112};
    auto file = fx.open(source);
    auto ledger = fx.ledger();
    Slot anchor = fx.pin(*ledger, file, *source, 0, 100);
    EXPECT_TRUE(viewOk(anchor, 0, 100));
    const char* base = anchor.view.data();
    uint64_t fileBytes = fx.alloc->used.load();
    uint64_t engineBytes = fx.engine->used.load();
    source->gated = true;
    Round round(3);
    CacheRead reads[] = {fx.want(file, *source, kChunk * 4, 100), fx.want(file, *source, kChunk * 9, 100),
                         fx.want(file, *source, kChunk * 4, 100)};
    round.submit(*fx.cache, *ledger, reads, {});
    EXPECT_EQ(source->held(), (size_t)2);
    uint64_t issued = source->ops();
    auto expired = readSourceError(source->identity(), ESTALE);
    source->fault = [&](const ReadOp& op, uint64_t) { return op.offset == kChunk * 4 ? queueFull() : expired; };
    EXPECT_EQ(source->release(1, expiryFirst), (size_t)1);
    if (!expiryFirst) {  // The refused read is waiting for its retry.
      EXPECT_TRUE(inCore(base + kChunk * 4));
    }
    EXPECT_EQ(source->release(1), (size_t)1);
    round.wait();
    EXPECT_EQ(source->ops(), issued);
    EXPECT_EQ(fx.cache->stats().fetchRetries, expiryFirst ? 0u : 1u);
    for (const auto& slot : round.slots) EXPECT_TRUE(slot.error == expired);
    EXPECT_TRUE(!inCore(base + kChunk * 4) && !inCore(base + kChunk * 9));
    EXPECT_TRUE(inCore(base));
    EXPECT_EQ(fx.cache->stats().loadingBytes, 0u);
    EXPECT_EQ(fx.alloc->used.load(), fileBytes);
    EXPECT_EQ(fx.engine->used.load(), engineBytes);
    source->fault = [expired](const ReadOp&, uint64_t) { return expired; };
    source->release();  // Drain an unexpected reissue on regression.
    fx.cache->release(*ledger);
  }
}

TEST_F(CacheCoreTest, expiry_cancels_a_split_remainder) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("splitexpire", kChunk * 16);
  source->form = {0, kChunk / 2, 2, 112};
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  source->gated = true;
  auto expired = readSourceError(source->identity(), ESTALE);
  source->fault = [&](const ReadOp& op, uint64_t) { return op.offset ? nullptr : expired; };
  Round round(2);
  CacheRead reads[] = {fx.want(file, *source, 0, 100), fx.want(file, *source, kChunk, 100)};
  round.submit(*fx.cache, *ledger, reads, {});
  EXPECT_EQ(source->release(), (size_t)2);
  round.wait();
  EXPECT_EQ(source->ops(), 2u);
  for (const auto& slot : round.slots) EXPECT_TRUE(slot.error == expired);
  EXPECT_EQ(fx.cache->stats().loadingBytes, 0u);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, expiry_cancels_a_plan_published_after_reclaim) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("planexpire", 16 * kChunk);
  source->form = {0, kChunk, 2, 112};
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, 12 * kChunk, 100), 12 * kChunk, 100));
  uint64_t fileBytes = fx.alloc->used.load();
  uint64_t engineBytes = fx.engine->used.load();
  source->gated = true;
  auto expired = readSourceError(source->identity(), ESTALE);
  source->fault = [expired](const ReadOp&, uint64_t) { return expired; };
  CacheRead advice = fx.want(file, *source, 0, 100);
  fx.cache->submit(*ledger, {}, std::span(&advice, 1), {});

  uint64_t issued = source->ops();

  // The second chunk runs out of room while the first is still in the private plan.
  fx.alloc->limit = fx.alloc->used.load() + kChunk;
  fx.onHook = [&](HookPoint point) {
    if (point == HookPoint::ADMISSION_RECLAIMED) {
      EXPECT_EQ(source->release(1), (size_t)1);
    }
  };
  Round round(1);
  CacheRead read = fx.want(file, *source, 4 * kChunk, 2 * kChunk - 16);
  round.submit(*fx.cache, *ledger, std::span(&read, 1));
  round.wait();
  EXPECT_EQ(source->ops(), issued);
  EXPECT_TRUE(round.slots[0].error == expired);
  EXPECT_EQ(fx.cache->stats().loadingBytes, 0u);
  EXPECT_EQ(fx.alloc->used.load(), fileBytes);
  EXPECT_EQ(fx.engine->used.load(), engineBytes);
  source->release();  // Drain an unexpected late issue on regression.
  fx.cache->release(*ledger);
}

// Review item 7. A ledger, like a file handle and a read in flight, keeps the engine's state alive.
TEST_F(CacheCoreTest, ledgers_and_reads_may_outlive_the_cache_object) {
  auto options = smallOptions();
  auto make = [&](const std::shared_ptr<CapAllocation>& engine) {
    return std::make_unique<RangeCache>(options, engine);
  };
  {  // An empty ledger nobody released.
    auto engine = std::make_shared<CapAllocation>();
    auto cache = make(engine);
    auto ledger = cache->createLedger(ReadRole::REQUEST, nullptr);
    cache.reset();
    ledger.reset();
    EXPECT_EQ(engine->used.load(), (uint64_t)0);
  }
  {  // A ledger whose record is all that keeps a closed file's state.
    auto engine = std::make_shared<CapAllocation>();
    auto alloc = std::make_shared<CapAllocation>();
    auto cache = make(engine);
    auto source = std::make_shared<GateSource>("outlive", kChunk * 8);
    auto file = cache->open(source->identity(), source->size(), source, alloc);
    auto pins = std::make_shared<CountingPins>();
    auto ledger = cache->createLedger(ReadRole::REQUEST, pins);
    Round round(1);
    CacheRead read = Fixture::want(file, *source, kChunk * 2, 300);
    round.submit(*cache, *ledger, std::span(&read, 1));
    round.wait();
    EXPECT_TRUE(viewOk(round.slots[0], kChunk * 2, 300));
    read.file.reset();
    file.reset();
    cache.reset();
    EXPECT_TRUE(checkPattern(round.slots[0].view.data(), kChunk * 2, 300));
    EXPECT_TRUE(alloc->used.load() > 0);
    ledger.reset();  // Releases itself, and with its record the file's state and the engine go.
    EXPECT_EQ(pins->held.load(), (uint64_t)0);
    EXPECT_EQ(alloc->used.load(), (uint64_t)0);
    EXPECT_EQ(engine->used.load(), (uint64_t)0);
  }
  {  // A read in flight, with a slot waiting on it.
    auto engine = std::make_shared<CapAllocation>();
    auto alloc = std::make_shared<CapAllocation>();
    auto cache = make(engine);
    auto source = std::make_shared<GateSource>("outlive2", kChunk * 8);
    auto file = cache->open(source->identity(), source->size(), source, alloc);
    auto ledger = cache->createLedger(ReadRole::REQUEST, nullptr);
    source->gated = true;
    Round round(1);
    CacheRead read = Fixture::want(file, *source, kChunk * 5, 300);
    round.submit(*cache, *ledger, std::span(&read, 1));
    read.file.reset();
    file.reset();
    cache.reset();
    EXPECT_TRUE(round.pending);
    EXPECT_EQ(source->release(), (size_t)1);
    round.wait();
    EXPECT_TRUE(viewOk(round.slots[0], kChunk * 5, 300));
    ledger.reset();
    EXPECT_EQ(alloc->used.load(), (uint64_t)0);
    EXPECT_EQ(engine->used.load(), (uint64_t)0);
  }
  // Many ledgers, made on several threads, that die together after the cache object: every one of
  // them may be the engine's last user, and exactly one of them is.
  for (int round = 0; round < 200; ++round) {
    auto engine = std::make_shared<CapAllocation>();
    auto cache = make(engine);
    constexpr int kThreads = 4;
    std::vector<std::shared_ptr<Ledger>> ledgers[kThreads];
    std::atomic<int> ready = 0;
    std::atomic<bool> go = false;
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t] {
        for (int i = 0; i < 3; ++i) ledgers[t].push_back(cache->createLedger(ReadRole::REQUEST, nullptr));
        ready.fetch_add(1);
        while (!go.load()) std::this_thread::yield();
        ledgers[t].clear();
      });
    }
    while (ready.load() != kThreads) std::this_thread::yield();
    cache.reset();
    go.store(true);
    for (auto& thread : threads) thread.join();
    EXPECT_EQ(engine->used.load(), (uint64_t)0);
  }
}

// Review item 8. A source's maximum is a maximum: a chunk larger than it is read in several ops.
TEST_F(CacheCoreTest, a_source_maximum_under_a_chunk_is_respected) {
  for (uint64_t maximum : {(uint64_t)1000, kChunk / 4, kChunk + 1000}) {
    Fixture fx;
    uint64_t size = kChunk * 16 + 300;
    auto source = std::make_shared<GateSource>("maximum", size);
    source->form = {0, maximum, 2};
    auto file = fx.open(source);
    auto ledger = fx.ledger();
    Slot whole = fx.pin(*ledger, file, *source, 0, size);
    EXPECT_TRUE(viewOk(whole, 0, size));
    uint64_t bytes = 0;
    bool within = true;
    for (const auto& op : source->log()) {
      within = within && op.length <= maximum;
      bytes += op.length;
    }
    EXPECT_TRUE(within);
    EXPECT_EQ(bytes, size);
    EXPECT_TRUE(source->peak() <= 2);
    // A failure in the middle of a chunk's ops fails the chunk and leaves nothing of it.
    fx.cache->release(*ledger);
    fx.cache->reclaim(kChunk * 32, true);
    ledger = fx.ledger();
    uint64_t before = fx.alloc->used.load();
    source->fault = [&](const ReadOp& op, uint64_t) -> std::exception_ptr {
      return op.offset > kChunk * 3 ? std::make_exception_ptr(std::runtime_error("injected")) : nullptr;
    };
    Slot refused = fx.pin(*ledger, file, *source, kChunk * 3, 100);
    if (maximum < kChunk) {
      EXPECT_TRUE(failedWith<std::runtime_error>(refused.error));
      EXPECT_EQ(fx.alloc->used.load(), before);
      EXPECT_TRUE(!fx.tryPin(*ledger, file, *source, kChunk * 3, 100).has_value());
    }
    source->fault = nullptr;
    EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, kChunk * 3, 100), kChunk * 3, 100));
    fx.cache->release(*ledger);
  }
}

// Review item 9. Memory that would not go stays charged, once, until it does go or is filled again.
TEST_F(CacheCoreTest, a_failed_discard_keeps_one_charge) {
  CacheOptions options = smallOptions();
  bool failing = false;
  options.testFailDiscard = [&] { return failing; };
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("stale", kChunk * 16);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 4 - 16);  // Chunks 0 to 3.
  uint64_t loaded = fx.alloc->used.load();
  failing = true;
  EXPECT_EQ(fx.cache->reclaim(kChunk * 16, true), (uint64_t)0);
  EXPECT_TRUE(fx.cache->stats().discardFailures >= 1);
  EXPECT_EQ(fx.cache->stats().staleChunks, (uint64_t)4);
  EXPECT_EQ(fx.alloc->used.load(), loaded);  // Still allocated, so still charged.
  auto probe = fx.ledger();
  EXPECT_TRUE(!fx.tryPin(*probe, file, *source, kChunk, 100).has_value());  // And not readable.
  // A fill takes the chunk with the charge it still has: one allocation, one charge.
  for (int round = 0; round < 5; ++round) {
    EXPECT_TRUE(viewOk(fx.pin(*probe, file, *source, kChunk, 100), kChunk, 100));
    EXPECT_EQ(fx.alloc->used.load(), loaded);
    EXPECT_EQ(fx.cache->stats().staleChunks, (uint64_t)3);
    fx.cache->release(*probe);
    probe = fx.ledger();
    EXPECT_EQ(fx.cache->reclaim(kChunk * 16, true), (uint64_t)0);  // Fails again: stale again, charged as before.
    EXPECT_EQ(fx.cache->stats().staleChunks, (uint64_t)4);
    EXPECT_EQ(fx.alloc->used.load(), loaded);
  }
  // A failed fill whose memory will not go either.
  source->fault = [](const ReadOp&, uint64_t) { return std::make_exception_ptr(std::runtime_error("injected")); };
  EXPECT_TRUE(failedWith<std::runtime_error>(fx.pin(*probe, file, *source, kChunk * 8, 100).error));
  EXPECT_EQ(fx.cache->stats().staleChunks, (uint64_t)5);
  EXPECT_EQ(fx.alloc->used.load(), loaded + kChunk);
  source->fault = nullptr;
  EXPECT_TRUE(viewOk(fx.pin(*probe, file, *source, kChunk * 8, 100), kChunk * 8, 100));
  EXPECT_EQ(fx.alloc->used.load(), loaded + kChunk);
  fx.cache->release(*probe);
  // Once the discard works again a pass frees the stale chunks without a scan, and their charge with them.
  failing = false;
  EXPECT_EQ(fx.cache->reclaim(kChunk * 16, true), kChunk * 5);
  EXPECT_EQ(fx.cache->stats().staleChunks, (uint64_t)0);
  EXPECT_EQ(fx.alloc->used.load(), loaded - kChunk * 4);
  file.reset();
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// Item B of the fix round. A child ledger shares its parent's entitlement and relies on what the
// parent already holds.
TEST_F(CacheCoreTest, a_child_relies_on_what_its_parent_holds) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("child", kChunk * 32);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 32);
  auto pins = std::make_shared<CountingPins>();
  std::shared_ptr<Ledger> scope = fx.ledger(pins);
  auto held = fx.tryPin(*scope, file, *source, 100, kChunk * 2);  // Chunks 0 to 2.
  EXPECT_TRUE(held.has_value());
  EXPECT_EQ(pins->held.load(), kChunk * 3);
  auto child = fx.cache->createLedger(ReadRole::REQUEST, pins, scope);
  auto again = fx.tryPin(*child, file, *source, 100, kChunk * 2);
  EXPECT_TRUE(again && again->data() == held->data());
  Slot through = fx.pin(*child, file, *source, 200, kChunk);  // Inside it, through a round's submit.
  EXPECT_TRUE(viewOk(through, 200, kChunk));
  EXPECT_EQ(fx.cache->ledgerRecords(*child), (size_t)0);  // No record,
  EXPECT_EQ(fx.cache->ledgerNodes(*child), (size_t)0);
  EXPECT_EQ(pins->held.load(), kChunk * 3);               // and no charge.
  // New coverage is the child's own until it is adopted.
  EXPECT_TRUE(fx.tryPin(*child, file, *source, kChunk * 8, 100).has_value());
  EXPECT_EQ(fx.cache->ledgerRecords(*child), (size_t)1);
  EXPECT_EQ(pins->held.load(), kChunk * 4);
  fx.cache->adopt(*scope, *child);
  EXPECT_EQ(pins->held.load(), kChunk * 4);
  EXPECT_EQ(fx.cache->ledgerRecords(*scope), (size_t)2);
  // A child that is released instead gives back what was its alone.
  auto dropped = fx.cache->createLedger(ReadRole::REQUEST, pins, scope);
  EXPECT_TRUE(fx.tryPin(*dropped, file, *source, kChunk * 12, 100).has_value());
  EXPECT_TRUE(fx.tryPin(*dropped, file, *source, kChunk * 8, 100).has_value());
  EXPECT_EQ(fx.cache->ledgerRecords(*dropped), (size_t)1);
  EXPECT_EQ(pins->held.load(), kChunk * 5);
  fx.cache->release(*dropped);
  EXPECT_EQ(pins->held.load(), kChunk * 4);
  fx.cache->reclaim(kChunk * 32, true);
  EXPECT_EQ(fx.cache->stats().restoredChunks, (uint64_t)4);
  // A child has its parent's role, account and engine.
  auto refuses = [&](ReadRole role, std::shared_ptr<PinAccount> account) {
    try {
      fx.cache->createLedger(role, std::move(account), scope);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  EXPECT_TRUE(refuses(ReadRole::OPERATION, pins));
  EXPECT_TRUE(refuses(ReadRole::REQUEST, std::make_shared<CountingPins>()));
  EXPECT_TRUE(refuses(ReadRole::REQUEST, nullptr));
  fx.cache->release(*scope);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
}

void checkAdoptedRecordsReclaim(Fixture& fx, Ledger& owner, const CountingPins& pins,
                                std::shared_ptr<FileState>& file, uint64_t chunks,
                                uint64_t retainedHoles = 0, uint64_t remainingHoles = 0) {
  EXPECT_EQ(pins.held.load(), chunks * kChunk);
  auto before = fx.cache->stats();
  EXPECT_EQ(fx.cache->reclaim(chunks * kChunk, true), 0u);
  auto protectedStats = fx.cache->stats();
  EXPECT_EQ(protectedStats.scannedRecords - before.scannedRecords, chunks + retainedHoles);
  fx.cache->release(owner);
  EXPECT_EQ(pins.held.load(), 0u);
  EXPECT_EQ(fx.cache->reclaim(chunks * kChunk, true), chunks * kChunk);
  EXPECT_EQ(fx.cache->stats().scannedRecords - protectedStats.scannedRecords, remainingHoles);
  file.reset();
  fx.cache->settle();
  EXPECT_EQ(fx.cache->stats().files, 0u);
  EXPECT_EQ(fx.alloc->used.load(), 0u);
}

TEST_F(CacheCoreTest, adoption_transfers_nodes_owned_by_a_declared_child) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("owned grandchild record", kChunk);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, 1);
  auto pins = std::make_shared<CountingPins>();
  auto root = fx.ledger(pins);
  auto child = fx.cache->createLedger(ReadRole::REQUEST, pins, root);
  auto grandchild = fx.cache->createLedger(ReadRole::REQUEST, pins, child);
  EXPECT_TRUE(fx.tryPin(*grandchild, file, *source, 0, 1));
  auto* node = pinLedger(*child)->room;
  EXPECT_TRUE(node && node->host == pinLedger(*child));
  fx.cache->adopt(*child, *grandchild);
  grandchild.reset();
  fx.cache->adopt(*root, *child);
  child.reset();
  EXPECT_TRUE(node && node->host == pinLedger(*root));
  EXPECT_EQ(fx.cache->ledgerRecords(*root), 1u);
  checkAdoptedRecordsReclaim(fx, *root, *pins, file, 1);
}

TEST_F(CacheCoreTest, adoption_relinks_a_full_grandchild_node_before_reusing_its_host) {
  Fixture fx;
  constexpr uint64_t chunks = 81;
  auto source = std::make_shared<GateSource>("recycled host", chunks * kChunk);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, chunks * kChunk);
  auto pins = std::make_shared<CountingPins>();
  auto root = fx.ledger(pins);
  auto parent = fx.cache->createLedger(ReadRole::REQUEST, pins, root);
  auto child = fx.cache->createLedger(ReadRole::REQUEST, pins, parent);
  auto grandchild = fx.cache->createLedger(ReadRole::REQUEST, pins, child);
  EXPECT_TRUE(fx.tryPin(*parent, file, *source, 0, 1));
  for (uint64_t i = 1; i < chunks; ++i) EXPECT_TRUE(fx.tryPin(*grandchild, file, *source, i * kChunk, 1));
  auto* node = pinLedger(*child)->full;
  EXPECT_TRUE(node && node->host == pinLedger(*child));
  fx.cache->adopt(*child, *grandchild);
  grandchild.reset();
  fx.cache->adopt(*parent, *child);
  EXPECT_TRUE(node && node->host == pinLedger(*parent) && node == pinLedger(*parent)->full);
  auto childAddress = (uintptr_t)child.get();
  child.reset();
  auto reused = fx.ledger(pins);
  EXPECT_EQ((uintptr_t)reused.get(), childAddress);
  auto* room = pinLedger(*reused)->room;
  checkAdoptedRecordsReclaim(fx, *parent, *pins, file, chunks, 0, 1);  // One empty slot in the live root.
  EXPECT_TRUE(pinLedger(*reused)->room == room && !pinLedger(*reused)->full);
  EXPECT_TRUE(node && !node->host);
}

TEST_F(CacheCoreTest, a_recorded_child_can_receive_unindexed_owned_records) {
  Fixture fx;
  constexpr uint64_t chunks = 98;
  auto source = std::make_shared<GateSource>("independent donor", chunks * kChunk);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, chunks * kChunk);
  auto pins = std::make_shared<CountingPins>();
  auto root = fx.ledger(pins);
  auto child = fx.cache->createLedger(ReadRole::REQUEST, pins, root);
  auto donor = fx.ledger(pins);
  EXPECT_TRUE(fx.tryPin(*child, file, *source, 0, 1));
  for (uint64_t i = 1; i < chunks; ++i) EXPECT_TRUE(fx.tryPin(*donor, file, *source, i * kChunk, 1));
  auto* full = pinLedger(*donor)->full;
  auto* room = pinLedger(*donor)->room;
  auto reservations = fx.engine->attempts.load();
  fx.cache->adopt(*child, *donor);
  donor.reset();
  EXPECT_EQ(fx.engine->attempts.load(), reservations);
  EXPECT_EQ(pinLedger(*child)->index.entries(), 96u);
  EXPECT_EQ(fx.cache->ledgerRecords(*child), chunks);
  EXPECT_TRUE(full && room && full->host == pinLedger(*child) && room->host == pinLedger(*child));
  constexpr uint32_t duplicate = kNodeRecs;
  EXPECT_TRUE(!pinLedger(*child)->index.find(CoverIndex::key(pinFile(*file)->id, duplicate)));
  EXPECT_TRUE(fx.tryPin(*root, file, *source, duplicate * kChunk, 1));
  fx.cache->adopt(*root, *child);
  child.reset();
  EXPECT_TRUE(full && room && full->host == pinLedger(*root) && room->host == pinLedger(*root));
  EXPECT_EQ(fx.cache->ledgerRecords(*root), chunks);
  checkAdoptedRecordsReclaim(fx, *root, *pins, file, chunks, 1);  // The fold left one hole.
}

TEST_F(CacheCoreTest, the_owner_can_read_the_same_file_again) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("reenter", kChunk * 16);
  source->form = {0, kChunk, 1};
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  source->gated = true;
  CacheRead reads[] = {fx.want(file, *source, kChunk * 2, 100), fx.want(file, *source, kChunk * 9, 100)};
  Round round(2);
  round.submit(*fx.cache, *ledger, reads);
  EXPECT_EQ(source->held(), 1u);
  source->gated = false;               // The queued read completes inside read().
  EXPECT_EQ(source->release(1), 1u);
  round.wait();
  EXPECT_TRUE(viewOk(round.slots[0], kChunk * 2, 100));
  EXPECT_TRUE(viewOk(round.slots[1], kChunk * 9, 100));
  EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, kChunk * 12, 100), kChunk * 12, 100));
  fx.cache->release(*ledger);
}

// The review's ordering audit asked for barriers inside the scan. Adoption after each node the scan
// has read: whichever node holds the round's record then, the scan must find it once it gets there.
TEST_F(CacheCoreTest, adoption_between_the_nodes_of_a_scan) {
  for (int after = 0; after < 5; ++after) {
    for (bool parented : {true, false}) {
      Fixture fx;
      auto source = std::make_shared<GateSource>("scanstep", kChunk * 16);
      auto file = fx.open(source);
      auto pins = std::make_shared<CountingPins>();
      std::shared_ptr<Ledger> parent = fx.ledger(pins);
      auto filler = fx.ledger();  // So that the two ledgers' nodes are not neighbours in the table.
      EXPECT_TRUE(!fx.pin(*parent, file, *source, 0, 100).error);
      EXPECT_TRUE(!fx.pin(*filler, file, *source, kChunk * 2, 100).error);
      auto round = fx.cache->createLedger(ReadRole::REQUEST, pins, parented ? parent : nullptr);
      Slot kept = fx.pin(*round, file, *source, kChunk * 5, 100);
      EXPECT_TRUE(!kept.error);
      int scanned = 0;
      bool adopted = false;
      fx.onHook = [&](HookPoint at) {
        if (at != HookPoint::SCAN_NODE || adopted || scanned++ != after) return;
        adopted = true;
        fx.cache->adopt(*parent, *round);
      };
      fx.cache->reclaim(kChunk * 16, true);
      if (!adopted) fx.cache->adopt(*parent, *round);
      EXPECT_EQ(fx.cache->stats().discardedChunks, (uint64_t)0);
      EXPECT_EQ(fx.cache->stats().restoredChunks, (uint64_t)3);
      EXPECT_TRUE(checkPattern(kept.view.data(), kChunk * 5, 100));
      auto again = fx.tryPin(*parent, file, *source, kChunk * 5, 100);
      EXPECT_TRUE(again && again->data() == kept.view.data());
      EXPECT_EQ(pins->held.load(), kChunk * 2);
      fx.cache->release(*filler);
      fx.cache->release(*parent);
      EXPECT_EQ(pins->held.load(), (uint64_t)0);
    }
  }
}

// Found by the threaded test below, then pinned down here. A child's record reaches further than its
// parent's record for the same start; adoption folds it into the parent's, which sits in another node.
// A pass that has read the parent's node and not yet the child's would find the extra chunks in neither.
TEST_F(CacheCoreTest, adopting_an_extension_between_the_nodes_of_a_scan) {
  for (int after = 0; after < 5; ++after) {
    Fixture fx;
    auto source = std::make_shared<GateSource>("extendscan", kChunk * 512);
    source->logging = false;
    auto file = fx.open(source);
    fx.warm(file, *source, 0, kChunk * 512);
    auto pins = std::make_shared<CountingPins>();
    std::shared_ptr<Ledger> parent = fx.ledger(pins);
    // The parent's record for chunk 0, then enough records to fill that node, so that the child's
    // record for the same start lands in the next one.
    EXPECT_TRUE(fx.tryPin(*parent, file, *source, 0, 100).has_value());
    for (uint64_t i = 1; i < 80; ++i) EXPECT_TRUE(fx.tryPin(*parent, file, *source, (100 + i) * kChunk, 100).has_value());
    EXPECT_EQ(fx.cache->ledgerNodes(*parent), (size_t)1);
    auto child = fx.cache->createLedger(ReadRole::REQUEST, pins, parent);
    auto view = fx.tryPin(*child, file, *source, 0, kChunk * 5);  // Chunks 0 to 5.
    EXPECT_TRUE(view.has_value());
    EXPECT_EQ(fx.cache->ledgerNodes(*parent), (size_t)2);
    EXPECT_EQ(pins->held.load(), kChunk * 85);
    int scanned = 0;
    bool adopted = false;
    fx.onHook = [&](HookPoint at) {
      if (at != HookPoint::SCAN_NODE || adopted || scanned++ != after) return;
      adopted = true;
      fx.cache->adopt(*parent, *child);
    };
    fx.cache->reclaim(kChunk * 512, true);
    if (!adopted) fx.cache->adopt(*parent, *child);
    EXPECT_EQ(fx.cache->stats().restoredChunks, (uint64_t)85);  // Every pinned chunk, the five extra ones included.
    EXPECT_TRUE(view && checkPattern(view->data(), 0, kChunk * 5));
    EXPECT_EQ(fx.cache->ledgerRecords(*parent), (size_t)80);
    EXPECT_EQ(pins->held.load(), kChunk * 85);
    fx.cache->release(*parent);
    EXPECT_EQ(pins->held.load(), (uint64_t)0);
  }
}

// ---- Threads

// Many threads pin through ONE ledger while a coordinator retires everything it can, over and over.
// Every view is checked when it is taken and again at the end, and the account must hold exactly the union.
TEST_F(CacheCoreTest, many_threads_on_one_ledger) {
  CacheOptions options = smallOptions();
  options.capacityBytes = kChunk * 3000;
  Fixture fx(options);
  const uint64_t chunks = 2048;
  auto source = std::make_shared<GateSource>("threads", kChunk * chunks);
  source->logging = false;
  auto file = fx.open(source);
  auto pins = std::make_shared<CountingPins>();
  auto shared = fx.ledger(pins);
  std::atomic<bool> stop = false;
  std::atomic<uint64_t> passes = 0;
  std::thread coordinator([&] {
    while (!stop.load()) {
      fx.cache->reclaim(kChunk * chunks, true);
      passes.fetch_add(1);
    }
  });
  std::thread churn([&] {  // Other requests come and go on the same chunks.
    std::mt19937_64 random(99);
    while (!stop.load()) {
      auto mine = fx.ledger(std::make_shared<CountingPins>());
      for (int i = 0; i < 20; ++i) {
        uint64_t offset = (random() % (chunks - 4)) * kChunk + random() % 1000;
        Slot slot = fx.pin(*mine, file, *source, offset, 3000);
        EXPECT_TRUE(viewOk(slot, offset, 3000));
      }
      fx.cache->release(*mine);
    }
  });
  struct Held {
    const char* data;
    uint64_t offset;
    uint64_t length;
  };
  const int threads = 8;
  std::vector<std::vector<Held>> held(threads);
  std::vector<std::thread> pinners;
  for (int t = 0; t < threads; ++t) {
    pinners.emplace_back([&, t] {
      std::mt19937_64 random(1000 + t);
      for (int i = 0; i < 4000; ++i) {
        // A third of the file, so threads overlap heavily and repeat each other's asks.
        uint64_t offset = (random() % (chunks / 3)) * kChunk + random() % 3000;
        // Mostly small; some long enough to be answered from the residency summary.
        uint64_t length = 1 + random() % (i % 50 == 0 ? kChunk * 300 : kChunk * 2);
        auto view = fx.tryPin(*shared, file, *source, offset, length);
        const char* data;
        if (view) {
          data = view->data();
        } else {
          Slot slot = fx.pin(*shared, file, *source, offset, length);
          if (slot.error) {
            ADD_FAILURE() << "required ask failed under churn";
            continue;
          }
          data = slot.view.data();
        }
        if (!checkPattern(data, offset, length)) {
          ADD_FAILURE() << "bad bytes at pin time";
        }
        held[t].push_back(Held{data, offset, length});
      }
    });
  }
  for (auto& thread : pinners) thread.join();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));  // A few more passes over the finished set.
  stop.store(true);
  coordinator.join();
  churn.join();
  std::vector<bool> covered(chunks, false);
  std::vector<uint64_t> ranges;  // Distinct {first chunk, last chunk} asked.
  size_t bad = 0, asks = 0;
  for (auto& list : held) {
    for (const Held& h : list) {
      if (!checkPattern(h.data, h.offset, h.length)) ++bad;
      uint64_t end = std::min(h.offset + h.length + 16, kChunk * chunks);
      for (uint64_t c = h.offset / kChunk; c <= (end - 1) / kChunk; ++c) covered[c] = true;
      ranges.push_back((h.offset / kChunk) << 32 | (end - 1) / kChunk);
      ++asks;
    }
  }
  std::sort(ranges.begin(), ranges.end());
  ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
  EXPECT_EQ(bad, (size_t)0);  // Nothing pinned was ever discarded.
  uint64_t unionChunks = 0;
  for (bool c : covered) unionChunks += c;
  EXPECT_EQ(pins->held.load(), unionChunks * kChunk);
  EXPECT_TRUE(passes.load() > 10);
  EXPECT_TRUE(fx.cache->stats().peakChargedBytes <= options.capacityBytes);
  size_t records = fx.cache->ledgerRecords(*shared);
  std::vector<uint64_t> starts;
  for (uint64_t range : ranges) starts.push_back(range >> 32);
  starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
  EXPECT_TRUE(records <= starts.size());  // One record for each chunk an ask started in, however far the asks reached.
  std::printf("    (%zu asks, %zu distinct ranges, %zu records, %llu chunks held, %llu passes, %llu rescued)\n", asks,
              ranges.size(), records, (unsigned long long)unionChunks, (unsigned long long)passes.load(),
              (unsigned long long)fx.cache->stats().rescues);
  fx.cache->release(*shared);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
  fx.cache->reclaim(kChunk * chunks, true);
  file.reset();
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// Rounds on several threads, adopted into one scope, under a background coordinator and a tight cap.
TEST_F(CacheCoreTest, rounds_adoption_and_background_reclaim_under_pressure) {
  CacheOptions options = smallOptions();
  options.capacityBytes = kChunk * 600;
  options.reclaimReserveBytes = kChunk * 64;
  options.reclaimBatchBytes = kChunk * 32;
  Fixture fx(options);
  const uint64_t chunks = 4096;
  std::vector<std::shared_ptr<GateSource>> sources;
  std::vector<std::shared_ptr<FileState>> files;
  for (int i = 0; i < 4; ++i) {
    sources.push_back(std::make_shared<GateSource>("pressure" + std::to_string(i), kChunk * chunks + 77 * i));
    sources.back()->logging = false;
    files.push_back(fx.open(sources.back()));
  }
  std::atomic<uint64_t> full = 0, pinned = 0;
  std::vector<std::thread> workers;
  for (int t = 0; t < 8; ++t) {
    workers.emplace_back([&, t] {
      std::mt19937_64 random(7 + t);
      for (int request = 0; request < 300; ++request) {
        auto pins = std::make_shared<CountingPins>();
        // Under a hard cap that covers the core's own bookkeeping, even a ledger can be refused.
        std::shared_ptr<Ledger> scope;
        try {
          scope = fx.ledger(pins);
        } catch (const CacheFullError&) {
          full.fetch_add(1);
          continue;
        }
        struct Held {
          const char* data;
          uint64_t offset;
          uint64_t length;
        };
        std::vector<Held> held;
        for (int r = 0; r < 4; ++r) {
          std::shared_ptr<Ledger> round;
          try {  // Rounds of both kinds: children of the scope, and independent ledgers of its account.
            round = fx.cache->createLedger(ReadRole::REQUEST, pins, r % 2 ? scope : nullptr);
          } catch (const CacheFullError&) {
            full.fetch_add(1);
            continue;
          }
          Round slots(6);
          std::vector<CacheRead> reads;
          std::vector<CacheRead> advice;
          for (int i = 0; i < 6; ++i) {
            int f = (int)(random() % 4);
            uint64_t offset = random() % (kChunk * (chunks - 8));
            uint64_t length = 1 + random() % (kChunk * 3);
            reads.push_back(Fixture::want(files[f], *sources[f], offset, length));
            if (i == 0) advice.push_back(Fixture::want(files[f], *sources[f], offset + kChunk * 4, kChunk));
          }
          slots.submit(*fx.cache, *round, reads, advice);
          slots.wait();
          bool keep = random() % 4 != 0;
          for (int i = 0; i < 6; ++i) {
            const Slot& slot = slots.slots[i];
            if (slot.error) {
              if (failedWith<CacheFullError>(slot.error)) full.fetch_add(1);
              else ADD_FAILURE() << "unexpected slot error";
              continue;
            }
            uint64_t offset = reads[i].extent.offset(), length = reads[i].extent.length();
            if (!checkPattern(slot.view.data(), offset, length)) {
              ADD_FAILURE() << "bad bytes at settle";
            }
            pinned.fetch_add(1);
            if (keep) held.push_back(Held{slot.view.data(), offset, length});
          }
          if (keep) fx.cache->adopt(*scope, *round);
          else fx.cache->release(*round);
        }
        for (const Held& h : held) {
          if (!checkPattern(h.data, h.offset, h.length)) {
            ADD_FAILURE() << "an adopted view lost its bytes";
          }
        }
        fx.cache->release(*scope);
        if (pins->held.load() != 0) {
          ADD_FAILURE() << "pin account not balanced at release";
        }
      }
    });
  }
  for (auto& thread : workers) thread.join();
  CacheStats stats = fx.cache->stats();
  EXPECT_TRUE(stats.peakChargedBytes <= options.capacityBytes);
  EXPECT_TRUE(fx.alloc->peak.load() <= options.capacityBytes);
  EXPECT_TRUE(stats.discardedChunks > 1000);
  EXPECT_TRUE(pinned.load() > 20000);
  EXPECT_EQ(stats.loadingBytes, (uint64_t)0);
  std::printf("    (%llu pins, %llu refused at the cap, %llu passes, %llu chunks discarded, %llu rescued)\n",
              (unsigned long long)pinned.load(), (unsigned long long)full.load(), (unsigned long long)stats.passes,
              (unsigned long long)stats.discardedChunks, (unsigned long long)stats.rescues);
  files.clear();
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)0);
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// Child rounds are adopted into a scope while other threads pin through that scope and a coordinator
// retires everything it can. The review's ordering audit named this combination as untested.
TEST_F(CacheCoreTest, rounds_adopted_while_others_pin_through_the_scope) {
  CacheOptions options = smallOptions();
  Fixture fx(options);
  const uint64_t chunks = 2048;
  auto source = std::make_shared<GateSource>("adoptthreads", kChunk * chunks);
  source->logging = false;
  auto file = fx.open(source);
  auto pins = std::make_shared<CountingPins>();
  std::shared_ptr<Ledger> scope = fx.ledger(pins);
  std::atomic<bool> stop = false;
  std::atomic<uint64_t> passes = 0;
  std::thread coordinator([&] {
    while (!stop.load()) {
      fx.cache->reclaim(kChunk * chunks, true);
      passes.fetch_add(1);
    }
  });
  struct Held {
    const char* data;
    uint64_t offset;
    uint64_t length;
  };
  const int threads = 6;
  std::vector<std::vector<Held>> held(threads);
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; ++t) {
    workers.emplace_back([&, t] {
      std::mt19937_64 random(500 + t);
      for (int i = 0; i < 1500; ++i) {
        uint64_t offset = (random() % (chunks / 2)) * kChunk + random() % 3000;
        uint64_t length = 1 + random() % (i % 40 == 0 ? kChunk * 100 : kChunk * 3);
        const char* data = nullptr;
        if (t % 2) {  // Through the scope itself.
          auto view = fx.tryPin(*scope, file, *source, offset, length);
          if (view) {
            data = view->data();
          } else {
            Slot slot = fx.pin(*scope, file, *source, offset, length);
            if (!slot.error) data = slot.view.data();
          }
        } else {      // Through a child round, adopted or dropped.
          auto round = fx.cache->createLedger(ReadRole::REQUEST, pins, scope);
          Slot slot = fx.pin(*round, file, *source, offset, length);
          bool keep = random() % 4 != 0;
          if (!slot.error && keep) data = slot.view.data();
          if (!slot.error && !checkPattern(slot.view.data(), offset, length)) {
            ADD_FAILURE() << "bad bytes in a round";
          }
          if (keep) fx.cache->adopt(*scope, *round);
          else fx.cache->release(*round);
          if (slot.error) {
            ADD_FAILURE() << "required ask failed";
          }
        }
        if (!data) continue;
        if (!checkPattern(data, offset, length)) {
          ADD_FAILURE() << "bad bytes at pin time";
        }
        held[t].push_back(Held{data, offset, length});
      }
    });
  }
  for (auto& worker : workers) worker.join();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  stop.store(true);
  coordinator.join();
  std::vector<bool> covered(chunks, false);
  std::vector<uint64_t> starts;
  size_t bad = 0;
  for (auto& list : held) {
    for (const Held& h : list) {
      if (!checkPattern(h.data, h.offset, h.length)) ++bad;
      uint64_t end = std::min(h.offset + h.length + 16, kChunk * chunks);
      for (uint64_t c = h.offset / kChunk; c <= (end - 1) / kChunk; ++c) covered[c] = true;
      starts.push_back(h.offset / kChunk);
    }
  }
  EXPECT_EQ(bad, (size_t)0);
  uint64_t unionChunks = 0;
  for (bool c : covered) unionChunks += c;
  EXPECT_EQ(pins->held.load(), unionChunks * kChunk);  // Dropped rounds gave back exactly what was theirs alone.
  std::sort(starts.begin(), starts.end());
  starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
  size_t records = fx.cache->ledgerRecords(*scope);
  EXPECT_TRUE(records <= starts.size());
  EXPECT_TRUE(passes.load() > 10);
  std::printf("    (%zu starts, %zu records, %zu nodes, %llu chunks held, %llu passes, %llu rescued)\n", starts.size(),
              records, fx.cache->ledgerNodes(*scope), (unsigned long long)unionChunks,
              (unsigned long long)passes.load(), (unsigned long long)fx.cache->stats().rescues);
  fx.cache->release(*scope);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
  fx.cache->reclaim(kChunk * chunks, true);
  file.reset();
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}


// ---- Second review: close hand-off

// A state that was closed while pinned, opened again, lost its pins while that handle lived and is
// then closed again has nothing left to wait for: the close itself frees it. What a scan saw at the
// first close says nothing about the second.
TEST_F(CacheCoreTest, a_state_closed_again_after_its_pins_went_is_freed) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("reclose", kChunk * 16);
  auto file = fx.open(source);
  auto ledger = fx.ledger(std::make_shared<CountingPins>());
  EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, kChunk * 3, 100), kChunk * 3, 100));
  file.reset();  // Closed while pinned: it stays.
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)1);
  file = fx.open(source);
  fx.cache->release(*ledger);  // The pins go while a handle is alive: no closed file to look at.
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)1);
  file.reset();
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)0);  // Without settle().
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// The same state, with another thread draining closed files between the close's mark and the rest
// of the close. The state was on the closed list since its first close; the drain must not be able
// to free it under the close that is still looking at it.
TEST_F(CacheCoreTest, a_close_cannot_lose_its_state_to_a_drain) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("closerace", kChunk * 16);
  auto file = fx.open(source);
  auto ledger = fx.ledger();
  EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, kChunk * 3, 100), kChunk * 3, 100));
  file.reset();
  file = fx.open(source);
  fx.cache->release(*ledger);
  std::atomic<int> marked = 0;
  std::atomic<bool> drained = false;
  bool drainedUnderTheClose = false;
  std::thread drainer([&] {
    marked.wait(0);
    fx.cache->settle();
    drained.store(true);
  });
  fx.onHook = [&](HookPoint point) {
    if (point != HookPoint::CLOSE_MARKED || marked.load()) return;
    marked.store(1);
    marked.notify_all();
    // Long enough for a drain that is not held back to finish.
    for (int i = 0; i < 200 && !drained.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    drainedUnderTheClose = drained.load();
  };
  file.reset();
  drainer.join();
  fx.onHook = nullptr;
  EXPECT_EQ(marked.load(), 1);
  EXPECT_TRUE(!drainedUnderTheClose);
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)0);
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// A close that arrives late: its handle's last reference went, then the state was opened again and
// that newer handle went too, all before the first close took a lock. The state must wait for it,
// and the second handle's box, alive beside the first, is charged while it is.
TEST_F(CacheCoreTest, a_late_close_still_finds_its_state) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("lateclose", kChunk * 16);
  auto file = fx.open(source);
  FileState* state = file.get();
  uint64_t charged = fx.alloc->used.load();
  std::atomic<int> began = 0;
  std::atomic<int> resume = 0;
  std::thread::id late;
  fx.onHook = [&](HookPoint point) {
    if (point != HookPoint::CLOSE_BEGIN || std::this_thread::get_id() != late) return;
    began.store(1);
    began.notify_all();
    resume.wait(0);
  };
  std::thread closer([&, handle = std::move(file)]() mutable {
    late = std::this_thread::get_id();
    handle.reset();  // Stops at the hook, before any lock.
  });
  began.wait(0);
  auto again = fx.open(source);  // The same state: its old handle is gone, its old box is not.
  EXPECT_TRUE(again.get() == state);
  EXPECT_EQ(fx.alloc->used.load(), charged + 64);  // Two boxes exist.
  again.reset();
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)1);  // Closed, but the late close is still to come.
  EXPECT_TRUE(fx.alloc->used.load() >= charged);
  resume.store(1);
  resume.notify_all();
  closer.join();
  fx.onHook = nullptr;
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)0);
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// The same late close, with no room left for the second box: the reopen drops filesMu for its one
// reclaim attempt and gets the box from what the attempt frees.
TEST_F(CacheCoreTest, a_reopen_with_no_room_for_its_box_reclaims_once) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("reopenfull", kChunk * 4);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 4);  // Resident and unpinned: what a pass can take.
  FileState* state = file.get();
  std::atomic<int> began = 0;
  std::atomic<int> resume = 0;
  std::thread::id late;
  fx.onHook = [&](HookPoint point) {
    if (point != HookPoint::CLOSE_BEGIN || std::this_thread::get_id() != late) return;
    began.store(1);
    began.notify_all();
    resume.wait(0);
  };
  std::thread closer([&, handle = std::move(file)]() mutable {
    late = std::this_thread::get_id();
    handle.reset();
  });
  began.wait(0);
  fx.alloc->limit = fx.alloc->used.load();
  uint64_t attempts = fx.cache->stats().admissionAttempts;
  std::shared_ptr<FileState> again;
  try {
    again = fx.open(source);
  } catch (const CacheFullError&) {
  }
  EXPECT_TRUE(again.get() == state);
  EXPECT_EQ(fx.cache->stats().admissionAttempts, attempts + 1);
  EXPECT_TRUE(fx.cache->stats().discardedChunks > 0);
  fx.alloc->limit = ~(uint64_t)0;
  again.reset();
  resume.store(1);
  resume.notify_all();
  closer.join();
  fx.onHook = nullptr;
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)0);
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// A submit whose required slots are all covered, by the ledger or in headroom by residency, settles
// them without reserving or allocating any bookkeeping.
TEST_F(CacheCoreTest, a_covered_submit_reserves_no_bookkeeping) {
  for (bool headroom : {false, true}) {
    auto options = smallOptions();
    options.headroom = headroom;
    Fixture fx(options, false);
    auto source = std::make_shared<GateSource>("covered", kChunk * 8);
    auto file = fx.open(source);
    fx.warm(file, *source, 0, kChunk * 6);
    auto ledger = fx.ledger();
    EXPECT_EQ(pinLedger(*ledger) == nullptr, headroom);
    EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, 100, kChunk * 3), 100, kChunk * 3));
    std::array<CacheRead, 2> reads = {fx.want(file, *source, 200, kChunk * 2), fx.want(file, *source, 300, 10)};
    CacheRead advice = fx.want(file, *source, kChunk * 5, 10);  // Resident: nothing to advise.
    std::array<Slot, 2> slots;
    uint64_t reservations = fx.engine->attempts.load() + fx.alloc->attempts.load();
    auto submitted = fx.cache->submit(*ledger, reads, std::span(&advice, 1), slots);
    EXPECT_EQ(fx.engine->attempts.load() + fx.alloc->attempts.load(), reservations);
    EXPECT_TRUE(!submitted.pending && !submitted.error);
    EXPECT_TRUE(viewOk(slots[0], 200, kChunk * 2));
    EXPECT_TRUE(viewOk(slots[1], 300, 10));
    // A miss after covered slots still loads, and the covered ones keep their views.
    std::array<CacheRead, 2> mixed = {fx.want(file, *source, 400, 10), fx.want(file, *source, kChunk * 7, 10)};
    Round round(2);
    round.submit(*fx.cache, *ledger, mixed);
    round.wait();
    EXPECT_TRUE(viewOk(round.slots[0], 400, 10));
    EXPECT_TRUE(viewOk(round.slots[1], kChunk * 7, 10));
    fx.cache->release(*ledger);
  }
}

// B's fill becomes ready inside A's source read. Each owner settles independently.
TEST_F(CacheCoreTest, nested_inline_cross_core_reads) {
  Fixture a(smallOptions(), false);
  Fixture b(smallOptions(), false);
  auto sourceA = std::make_shared<GateSource>("mine", kChunk * 32);
  auto sourceB = std::make_shared<GateSource>("theirs", kChunk * 32);
  auto fileA = a.open(sourceA);
  auto fileB = b.open(sourceB);
  auto ledgerA = a.ledger();
  auto ledgerB = b.ledger();
  // Both ledgers get their node and index now, so that what follows reserves only what a read needs.
  EXPECT_TRUE(viewOk(a.pin(*ledgerA, fileA, *sourceA, 0, 100), 0, 100));
  EXPECT_TRUE(viewOk(b.pin(*ledgerB, fileB, *sourceB, 0, 100), 0, 100));
  for (int extending = 0; extending < 2; ++extending) {
    uint64_t idleA = a.engine->used.load();
    uint64_t idleB = b.engine->used.load();
    // B's read is in flight and held. The second time it reaches one chunk past a record B has.
    sourceB->gated = true;
    uint64_t offsetB = kChunk * 3;
    uint64_t lengthB = extending ? kChunk + 100 : 100;
    Round roundB(1);
    CacheRead readB = Fixture::want(fileB, *sourceB, offsetB, lengthB);
    roundB.submit(*b.cache, *ledgerB, std::span<const CacheRead>(&readB, 1), {});
    EXPECT_TRUE(roundB.pending);
    EXPECT_TRUE(b.engine->used.load() > idleB);
    int delivered = 0;
    sourceA->fault = [&](const ReadOp&, uint64_t) {
      sourceB->gated = false;
      delivered += (int)sourceB->release();
      return std::exception_ptr();
    };
    Round roundA(1);
    CacheRead readA = Fixture::want(fileA, *sourceA, kChunk * (5 + 4 * (uint64_t)extending), 100);
    roundA.submit(*a.cache, *ledgerA, std::span<const CacheRead>(&readA, 1), {});
    sourceA->fault = nullptr;
    EXPECT_EQ(delivered, 1);
    roundA.wait(); roundB.wait();
    EXPECT_TRUE(viewOk(roundA.slots[0], kChunk * (5 + 4 * (uint64_t)extending), 100));
    EXPECT_TRUE(viewOk(roundB.slots[0], offsetB, lengthB));
    EXPECT_EQ(a.engine->used.load(), idleA);
    EXPECT_EQ(b.engine->used.load(), idleB);
    EXPECT_EQ(b.cache->ledgerRecords(*ledgerB), (size_t)2);  // Chunk 0, and one record from chunk 3, grown in place.
  }
  a.cache->release(*ledgerA);
  b.cache->release(*ledgerB);
}

// ---- Second review: a stale chunk's refill that is cancelled before its first op

TEST_F(CacheCoreTest, a_cancelled_refill_of_a_stale_chunk_gives_its_memory_back_first) {
  CacheOptions options = smallOptions();
  bool failing = false;
  options.testFailDiscard = [&] { return failing; };
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("stalecancel", kChunk * 16);
  source->form = {0, kChunk, 1};  // One op at a time: a second read waits in the queue.
  auto file = fx.open(source);
  auto first = fx.ledger();
  Slot warmed = fx.pin(*first, file, *source, 0, 100);
  EXPECT_TRUE(viewOk(warmed, 0, 100));
  const char* base = warmed.view.data();
  fx.cache->release(*first);
  failing = true;
  EXPECT_EQ(fx.cache->reclaim(kChunk * 16, true), (uint64_t)0);  // The discard fails: stale, charged, still there.
  EXPECT_EQ(fx.cache->stats().staleChunks, (uint64_t)1);
  EXPECT_TRUE(inCore(base));
  uint64_t charged = fx.alloc->used.load();
  failing = false;
  // Another read is in flight and held. The stale chunk's refill takes the chunk over and waits
  // behind it, without an op of its own yet.
  source->gated = true;
  auto ledger = fx.ledger();
  Round other(1);
  Round refill(1);
  CacheRead readOther = fx.want(file, *source, kChunk * 8, 100);
  CacheRead readRefill = fx.want(file, *source, 0, 100);
  other.submit(*fx.cache, *ledger, std::span<const CacheRead>(&readOther, 1), {});
  refill.submit(*fx.cache, *ledger, std::span<const CacheRead>(&readRefill, 1), {});
  EXPECT_EQ(source->held(), (size_t)1);
  EXPECT_EQ(fx.cache->stats().staleChunks, (uint64_t)0);
  EXPECT_EQ(fx.alloc->used.load(), charged + kChunk);  // The other read's chunk; the refill reserved nothing.
  // The read in flight learns that the file is gone: everything queued is cancelled.
  source->fault = [&](const ReadOp&, uint64_t) { return readSourceError(source->identity(), ESTALE); };
  EXPECT_EQ(source->release(), (size_t)1);
  other.wait(); refill.wait();
  EXPECT_TRUE(failedWith<ReadExpiredError>(other.slots[0].error));
  EXPECT_TRUE(failedWith<ReadExpiredError>(refill.slots[0].error));
  // The cancelled refill held pages it had inherited. They go before their charge does.
  EXPECT_TRUE(!inCore(base));
  EXPECT_EQ(fx.alloc->used.load(), charged - kChunk);
  EXPECT_EQ(fx.cache->stats().staleChunks, (uint64_t)0);
  fx.cache->release(*ledger);
  readOther.file.reset();
  readRefill.file.reset();
  file.reset();
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
}

// ---- Second review: the inline path and the seam are one pin

// The same asks through the seam alone, through the seam of a core that pins inline, and through the
// inline function with the seam behind it, as the facade will call it: the same answers, the same
// records, the same charges, ask by ask. The first core has a test hook, which sends every pin that
// is not an index hit through the engine's slow path.
TEST_F(CacheCoreTest, the_seam_and_the_inline_path_pin_alike) {
  struct Way {
    Fixture fx;
    std::shared_ptr<GateSource> source;
    std::shared_ptr<FileState> file;
    std::shared_ptr<CountingPins> pins = std::make_shared<CountingPins>();
    std::shared_ptr<Ledger> scope;
    std::shared_ptr<Ledger> child;
    bool direct;
    Way(bool hooked, bool direct) : fx(smallOptions(), hooked), direct(direct) {
      source = std::make_shared<GateSource>("alike", kChunk * 512);
      source->logging = false;
      file = fx.open(source);
      fx.warm(file, *source, 0, kChunk * 300);  // The rest stays cold: asks there miss.
      scope = fx.ledger(pins);
      child = fx.cache->createLedger(ReadRole::REQUEST, pins, scope);
    }
    std::optional<ReadView> ask(Ledger& ledger, uint64_t offset, uint64_t length) {
      ReadExtent extent(source->size(), offset, length);
      if (direct) {
        if (auto view = tryPinInline(*pinLedger(ledger), *pinFile(*file), extent)) return view;
      }
      return fx.cache->tryPin(ledger, *file, extent, PartKind::DOCS);
    }
  };
  Way seam(true, false);
  Way inlined(false, false);
  Way facade(false, true);
  Way* ways[3] = {&seam, &inlined, &facade};
  std::mt19937_64 random(20261130);
  size_t differences = 0;
  size_t hits = 0;
  size_t misses = 0;
  uint64_t lastStart = 0;
  for (int i = 0; i < 6000; ++i) {
    // Short pieces, whole runs, asks that begin where an earlier one began and reach further, repeats,
    // and asks into the cold part.
    uint64_t start = random() % 5 == 0 ? lastStart : (random() % 340) * kChunk + (random() % 8) * 512;
    uint64_t length = random() % 4 == 0 ? 1 + random() % (kChunk * 24) : 1 + random() % 3000;
    if (start + length > kChunk * 512) length = kChunk * 512 - start;
    lastStart = start;
    bool throughChild = random() % 3 == 0;
    std::optional<ReadView> answers[3];
    for (int w = 0; w < 3; ++w) {
      Way& way = *ways[w];
      answers[w] = way.ask(throughChild ? *way.child : *way.scope, start, length);
    }
    if (answers[0]) {
      ++hits;
      if (!checkPattern(answers[0]->data(), start, length)) ++differences;
    } else {
      ++misses;
    }
    for (int w = 1; w < 3; ++w) {
      Way& way = *ways[w];
      if (answers[w].has_value() != answers[0].has_value()) ++differences;
      if (answers[w] && answers[0] && answers[w]->size() != answers[0]->size()) ++differences;
      if (answers[w] && !checkPattern(answers[w]->data(), start, length)) ++differences;
      if (way.pins->held.load() != seam.pins->held.load()) ++differences;
      if (way.pins->charges.load() != seam.pins->charges.load()) ++differences;
      if (way.fx.cache->ledgerRecords(*way.scope) != seam.fx.cache->ledgerRecords(*seam.scope)) ++differences;
      if (way.fx.cache->ledgerRecords(*way.child) != seam.fx.cache->ledgerRecords(*seam.child)) ++differences;
    }
    if (i % 1500 == 1499) {  // The children are adopted and made anew now and then.
      for (Way* way : ways) {
        way->fx.cache->adopt(*way->scope, *way->child);
        way->child = way->fx.cache->createLedger(ReadRole::REQUEST, way->pins, way->scope);
      }
    }
  }
  EXPECT_EQ(differences, (size_t)0);
  EXPECT_TRUE(hits > 3000 && misses > 300);
  EXPECT_TRUE(seam.fx.cache->ledgerRecords(*seam.scope) > 100);
  for (Way* way : ways) {
    way->fx.cache->release(*way->child);
    way->fx.cache->release(*way->scope);
    EXPECT_EQ(way->pins->held.load(), (uint64_t)0);
  }
}

// A file state and a ledger of two different caches: the facade must never pair them, and if it
// does, both paths say so instead of pinning through another engine's tables.
TEST_F(CacheCoreTest, a_file_of_another_cache_is_refused) {
  Fixture a(smallOptions(), false);
  Fixture b(smallOptions(), false);
  auto source = std::make_shared<GateSource>("foreign", kChunk * 16);
  auto file = b.open(source);
  b.warm(file, *source, 0, kChunk * 4);
  // The ledger is in use, with a node and an index, and its own cache has a file with the same id.
  auto own = std::make_shared<GateSource>("own", kChunk * 16);
  auto ownFile = a.open(own);
  auto ledger = a.ledger();
  EXPECT_TRUE(viewOk(a.pin(*ledger, ownFile, *own, 0, 100), 0, 100));
  ReadExtent extent(source->size(), kChunk * 2, 100);
  EXPECT_TRUE(!tryPinInline(*pinLedger(*ledger), *pinFile(*file), extent).has_value());
  bool refused = false;
  try {
    a.cache->tryPin(*ledger, *file, extent, PartKind::DOCS);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  EXPECT_TRUE(refused);
  EXPECT_TRUE(failedWith<std::invalid_argument>(a.pin(*ledger, file, *source, kChunk * 2, 100).error));
  EXPECT_EQ(a.cache->ledgerRecords(*ledger), (size_t)1);
  a.cache->release(*ledger);
}

// ---- Second review: growth reserves the whole new allocation

// The least the engine's account must still allow for `attempt` to succeed. A refused attempt has
// to leave nothing behind, so it can simply be made again with more.
template <class Attempt> uint64_t headroomFor(Fixture& fx, Attempt&& attempt) {
  uint64_t base = fx.engine->used.load();
  uint64_t found = ~(uint64_t)0;
  for (uint64_t extra = 0; extra <= 64 * 1024 && found == ~(uint64_t)0; extra += 8) {
    fx.engine->limit = base + extra;
    if (attempt()) found = extra;
    else if (fx.engine->used.load() != base) {
      ADD_FAILURE() << "a refused attempt left a reservation";
    }
  }
  fx.engine->limit = ~(uint64_t)0;
  return found;
}

// A bucket of the account table that outgrows its array: while the entries are copied both arrays
// exist, so both are reserved.
TEST_F(CacheCoreTest, an_account_bucket_reserves_its_new_array_whole) {
  CacheOptions options = smallOptions();
  options.evict = false;  // A refusal is then a refusal, with no pass in between.
  Fixture fx(options, false);
  // Eight accounts that fall in one bucket: three sit in the bucket itself, four fill its first
  // array, and the eighth makes that array grow from four entries to eight.
  std::vector<std::shared_ptr<CountingPins>> made;
  std::vector<std::shared_ptr<CountingPins>> same;
  for (int i = 0; i < 200000 && same.size() < 8; ++i) {
    made.push_back(std::make_shared<CountingPins>());
    size_t bucket = RangeCache::accountBucket(made.back().get());
    same.clear();
    for (auto& account : made) {
      if (RangeCache::accountBucket(account.get()) == bucket) same.push_back(account);
    }
    if (made.size() < 8) same.clear();
  }
  EXPECT_EQ(same.size(), (size_t)8);
  if (same.size() != 8) return;
  // Blocks and groups for eight ledgers are in the pools already, so only the bucket needs memory.
  {
    std::vector<std::shared_ptr<Ledger>> warm;
    for (int i = 0; i < 8; ++i) warm.push_back(fx.ledger());
    for (auto& ledger : warm) fx.cache->release(*ledger);
  }
  std::vector<std::shared_ptr<Ledger>> ledgers;
  for (int i = 0; i < 7; ++i) ledgers.push_back(fx.ledger(same[(size_t)i]));
  uint64_t before = fx.engine->used.load();
  uint64_t needed = headroomFor(fx, [&] {
    try {
      ledgers.push_back(fx.ledger(same[7]));
      return true;
    } catch (const CacheFullError&) {
      return false;
    }
  });
  const uint64_t entry = 2 * sizeof(void*);
  EXPECT_EQ(needed, 8 * entry);                              // The new array, all of it.
  EXPECT_EQ(fx.engine->used.load(), before + 4 * entry);     // The old one is gone and uncharged.
  for (auto& ledger : ledgers) fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, dependency_growth_reserves_before_claim_and_can_spend_the_reclaim_pass) {
  // Fit the two prepaid joins. Refuse overflow before claiming the third chunk.
  for (bool evict : {false, true}) {
    CacheOptions options = smallOptions();
    options.evict = evict;
    options.reclaimBatchBytes = 2 * kChunk;
    Fixture fx(options, false);
    auto source = std::make_shared<GateSource>("dependency growth", 64 * kChunk);
    source->form = {0, kChunk, 2, 112};
    auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
    auto ledger = fx.ledger();
    uint64_t anchor = 63 * kChunk;  // The pinned setup record is beyond the pass's victims.
    EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, anchor, 1), anchor, 1));
    fx.warm(file, *source, kChunk, 2 * kChunk - 16);
    auto idleEngine = fx.cache->stats().engineBytes;
    source->gated = true;
    auto held = fx.want(file, *source, 30 * kChunk, 2 * kChunk - 16);
    fx.cache->submit(*ledger, {}, std::span(&held, 1), {});
    EXPECT_EQ(source->held(), 2u);

    auto idle = fx.engine->used.load();
    fx.engine->peak.store(idle);
    {
      Round joined(1);
      joined.submit(*fx.cache, *ledger, std::span(&held, 1));
      EXPECT_TRUE(joined.pending);
    }
    fx.engine->limit = fx.engine->peak.load();
    EXPECT_EQ(fx.engine->used.load(), idle);
    auto before = fx.cache->stats();
    auto read = fx.want(file, *source, held.extent.offset(), 3 * kChunk - 16);
    Round round(1);
    round.submit(*fx.cache, *ledger, std::span(&read, 1));
    // The held ops are advice, so an admitted third chunk is issued beside them.
    EXPECT_EQ(source->held(), evict ? 3u : 2u);
    EXPECT_EQ(fx.cache->stats().loadingBytes, (evict ? 3u : 2u) * kChunk);
    source->gated = false;
    EXPECT_EQ(source->release(), evict ? 3u : 2u);
    round.wait();
    auto after = fx.cache->stats();
    EXPECT_EQ(after.loadingBytes, 0u);
    EXPECT_EQ(after.admissionAttempts, before.admissionAttempts + evict);
    if (evict) {
      EXPECT_TRUE(viewOk(round.slots[0], read.extent.offset(), read.extent.length()));
      EXPECT_EQ(after.discardedChunks, before.discardedChunks + 2);
    } else {
      EXPECT_TRUE(failedWith<CacheFullError>(round.slots[0].error));
      try {
        if (round.slots[0].error) std::rethrow_exception(round.slots[0].error);
      } catch (const CacheFullError& error) {
        EXPECT_EQ(error.needed(), 64u);  // Four outcome references on the first spill.
      }
      EXPECT_EQ(fx.cache->ledgerRecords(*ledger), 1u);
      EXPECT_EQ(after.fetches, before.fetches + 2);
      EXPECT_EQ(after.engineBytes, idleEngine);
    }
    fx.cache->release(*ledger);
  }
}

template<class IsReady>
bool waitUntil(IsReady ready) {
  using namespace std::chrono_literals;
  auto until = std::chrono::steady_clock::now() + 5s;
  while (!ready() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(100us);
  return ready();
}

struct OutcomeWaitGate {
  FetchOutcome::WaitPoint point;
  std::binary_semaphore entered = std::binary_semaphore(0);
  std::binary_semaphore resume = std::binary_semaphore(0);
  std::binary_semaphore acquiring = std::binary_semaphore(0);
  std::binary_semaphore acquire = std::binary_semaphore(0);
};

TEST_F(CacheCoreTest, stopped_outcome_wait_skips_registration) {
  for (bool ready : {false, true}) {
    FetchOutcome outcome;
    if (ready) outcome.publish();
    std::stop_source stop;
    RequestControl control;
    control.bindCancellation(stop.get_token());
    stop.request_stop();
    try { outcome.wait(&control); EXPECT_TRUE(false); }
    catch (const RequestInterrupted& e) { EXPECT_TRUE(e.reason == RequestControl::StopReason::EXTERNAL_STOP); }
    EXPECT_EQ(0u, outcome.parkedCountForTests());
  }
}

TEST_F(CacheCoreTest, controlled_outcome_wait_races_exchange_and_post) {
  using namespace std::chrono_literals;
  using Reason = RequestControl::StopReason;
  using Point = FetchOutcome::WaitPoint;
  auto error = std::make_exception_ptr(std::runtime_error("late read failure"));
  for (auto point : {Point::BEFORE_REGISTER, Point::REGISTERED, Point::ACQUIRED}) {
    for (bool stopWins : {false, true}) {
      FetchOutcome outcome;
      RequestControl control;
      std::stop_source stop;
      control.bindCancellation(stop.get_token());
      OutcomeWaitGate gate{point};
      std::binary_semaphore left(0);
      std::jthread other([&] { EXPECT_TRUE(outcome.wait() == error); });
      EXPECT_TRUE(waitUntil([&] { return outcome.parkedCountForTests() == 1; }));
      std::jthread waiter([&] {
        FetchOutcome::WaitProbe probe = {&gate, [](void* context, Point seen) noexcept {
          auto& gate = *static_cast<OutcomeWaitGate*>(context);
          if (seen == Point::BEFORE_ACQUIRE && gate.point == Point::ACQUIRED) {
            gate.acquiring.release();
            gate.acquire.acquire();
          }
          if (seen == gate.point) {
            gate.entered.release();
            gate.resume.acquire();
          }
        }};
        FetchOutcome::waitProbeForTests = &probe;
        try {
          EXPECT_TRUE(outcome.wait(&control) == error);
          EXPECT_TRUE(!stopWins);
        } catch (const RequestInterrupted& e) {
          EXPECT_TRUE(stopWins && e.reason == Reason::EXTERNAL_STOP);
        }
        FetchOutcome::waitProbeForTests = nullptr;
        left.release();
      });
      auto leave = [&] {
        if (stopWins) stop.request_stop();
        gate.resume.release();
        EXPECT_TRUE(left.try_acquire_for(5s));
        if (!stopWins) stop.request_stop();
      };
      if (point == Point::ACQUIRED) {
        EXPECT_TRUE(gate.acquiring.try_acquire_for(5s));
        EXPECT_EQ(2u, outcome.parkedCountForTests());
        outcome.publish(error);
        gate.acquire.release();
        EXPECT_TRUE(gate.entered.try_acquire_for(5s));
        leave();
      } else {
        EXPECT_TRUE(gate.entered.try_acquire_for(5s));
        EXPECT_EQ(point == Point::REGISTERED ? 2u : 1u, outcome.parkedCountForTests());
        outcome.publish(error, leave);
      }
      EXPECT_TRUE(outcome.wait() == error);
    }
  }
}

TEST_F(CacheCoreTest, parked_owner_leaves_during_lane_publication) {
  using namespace std::chrono_literals;
  for (auto point : {HookPoint::FILL_PUBLISHING, HookPoint::FILL_PUBLISHED}) {
    Fixture fx;
    auto source = std::make_shared<GateSource>("publication while stopping", kChunk);
    source->gated = true;
    auto file = fx.open(source);
    std::stop_source stop;
    std::binary_semaphore left(0);
    fx.onHook = [&](HookPoint observed) {
      if (observed == point) {
        stop.request_stop();
        EXPECT_TRUE(left.try_acquire_for(5s));  // The producer still holds loadMu.
      }
    };
    std::jthread waiter([&] {
      auto ledger = fx.ledger();
      RequestControl control;
      control.bindCancellation(stop.get_token());
      {
        auto core = std::shared_ptr<CacheCore>(std::shared_ptr<CacheCore>(), fx.cache.get());
        luxir::cache::Round round(core, ledger, ReadRole::REQUEST, {}, &control);
        round.require(fx.want(file, *source, 0, 1));
        round.submit();
        try {
          round.wait();
          EXPECT_TRUE(false);
        } catch (const RequestInterrupted& e) {
          EXPECT_TRUE(e.reason == RequestControl::StopReason::EXTERNAL_STOP);
        }
        EXPECT_EQ(fx.cache->ledgerRecords(*ledger), 0u);
      }
      fx.cache->release(*ledger);
      left.release();
    });
    bool registered = waitUntil([&] { return fx.cache->parkedWaitersForTests(*file) == 1 && source->held() == 1; });
    EXPECT_TRUE(registered);
    if (!registered) stop.request_stop();
    EXPECT_EQ(1u, source->release());
    waiter.join();
    fx.onHook = nullptr;
    auto later = fx.ledger();
    EXPECT_TRUE(viewOk(fx.pin(*later, file, *source, 0, 1), 0, 1));
    EXPECT_EQ(1u, source->ops());
    fx.cache->release(*later);
  }
}

TEST_F(CacheCoreTest, admission_reclaim_observes_stop_before_claiming_again) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("stop during reclaim", 2 * kChunk);
  source->form = {0, kChunk, 1, 0};
  auto file = fx.open(source);
  fx.warm(file, *source, kChunk, 1);
  fx.alloc->limit = fx.alloc->used.load();
  auto ledger = fx.ledger();
  std::stop_source stop;
  RequestControl control;
  control.bindCancellation(stop.get_token());
  fx.onHook = [&](HookPoint point) {
    if (point == HookPoint::ADMISSION_RECLAIMED) stop.request_stop();
  };
  auto core = std::shared_ptr<CacheCore>(std::shared_ptr<CacheCore>(), fx.cache.get());
  {
    luxir::cache::Round round(core, ledger, ReadRole::REQUEST, {}, &control);
    round.require(fx.want(file, *source, 0, 1));
    round.submit();
    try { round.wait(); EXPECT_TRUE(false); }
    catch (const RequestInterrupted& e) { EXPECT_TRUE(e.reason == RequestControl::StopReason::EXTERNAL_STOP); }
  }
  EXPECT_EQ(1u, source->ops());
  EXPECT_EQ(0u, fx.cache->stats().loadingBytes);
  EXPECT_EQ(0u, fx.cache->ledgerRecords(*ledger));
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, stopped_owner_leaves_charge_to_the_failed_discard) {
  using namespace std::chrono_literals;
  CacheOptions options = smallOptions();
  options.testFailDiscard = [] { return true; };
  Fixture fx(options);
  auto source = std::make_shared<GateSource>("failed discard after departure", kChunk);
  source->gated = true;
  auto file = fx.open(source);
  auto idle = fx.alloc->used.load();
  std::stop_source stop;
  std::binary_semaphore left(0);
  std::jthread waiter([&] {
    auto ledger = fx.ledger();
    RequestControl control;
    control.bindCancellation(stop.get_token());
    auto core = std::shared_ptr<CacheCore>(std::shared_ptr<CacheCore>(), fx.cache.get());
    {
      luxir::cache::Round round(core, ledger, ReadRole::REQUEST, {}, &control);
      round.require(fx.want(file, *source, 0, 1));
      round.submit();
      try { round.wait(); EXPECT_TRUE(false); }
      catch (const RequestInterrupted& e) { EXPECT_TRUE(e.reason == RequestControl::StopReason::EXTERNAL_STOP); }
    }
    fx.cache->release(*ledger);
    left.release();
  });
  EXPECT_TRUE(waitUntil([&] { return fx.cache->parkedWaitersForTests(*file) == 1; }));
  EXPECT_TRUE(waitUntil([&] { return source->held() == 1; }));
  stop.request_stop();
  EXPECT_TRUE(left.try_acquire_for(5s));
  source->fault = [&](auto&, uint64_t) { return readSourceError(source->identity(), EIO); };
  EXPECT_EQ(1u, source->release());
  waiter.join();
  EXPECT_EQ(idle + kChunk, fx.alloc->used.load());
  EXPECT_EQ(1u, fx.cache->stats().staleChunks);
  EXPECT_EQ(0u, fx.cache->stats().loadingBytes);
  source->fault = nullptr;
  source->gated = false;
  auto later = fx.ledger();
  EXPECT_TRUE(viewOk(fx.pin(*later, file, *source, 0, 1), 0, 1));
  EXPECT_EQ(idle + kChunk, fx.alloc->used.load());
  fx.cache->release(*later);
}

TEST_F(CacheCoreTest, resident_borrow_reuses_the_last_slot_on_the_room_list) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("borrow last record", 81 * kChunk);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, 80 * kChunk - 16);
  auto ledger = fx.ledger();
  for (uint64_t at = 0; at < 79 * kChunk; at += kChunk) EXPECT_TRUE(fx.tryPin(*ledger, file, *source, at, 1));
  auto& pin = *pinLedger(*ledger);
  auto* node = pin.room;
  EXPECT_TRUE(node && !pin.full);
  EXPECT_EQ(79u, fx.cache->ledgerRecords(*ledger));
  ResidentBorrow first, second;
  auto tryBorrow = [&](ResidentBorrow& borrow, uint64_t chunk) {
    return borrow.tryBind(pin, *pinFile(*file), ReadExtent(source->size(), chunk * kChunk, 1), true);
  };
  auto miss = tryBorrow(first, 80);
  EXPECT_TRUE(!miss && miss.error() == ResidentBorrow::Decline::MISS);
  EXPECT_TRUE(pin.room == node && !pin.full);
  EXPECT_TRUE(tryBorrow(first, 79));
  EXPECT_TRUE(!pin.room && pin.full == node);
  // No free record: the caller pins through a child ledger instead, so this is not a miss.
  auto full = tryBorrow(second, 79);
  EXPECT_TRUE(!full && full.error() == ResidentBorrow::Decline::NEEDS_CHARGE);
  first.reset();
  EXPECT_TRUE(pin.room == node && !pin.full);
  EXPECT_TRUE(tryBorrow(second, 79));
  EXPECT_TRUE(!pin.room && pin.full == node);
  second.reset();
  EXPECT_EQ(79u, fx.cache->ledgerRecords(*ledger));
  EXPECT_TRUE(pin.room == node && !pin.full);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, attachment_relooks_up_a_fetch_after_unlocked_reclaim) {
  Fixture fx;
  auto source = std::make_shared<GateSource>("join retry", 8 * kChunk);
  source->form = {0, kChunk, 4, 0};
  auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
  auto ledger = fx.ledger();
  EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, 0, 1), 0, 1));
  fx.warm(file, *source, kChunk, 1);
  source->gated = true;
  auto held = fx.want(file, *source, 5 * kChunk, 3 * kChunk - 16);
  fx.cache->submit(*ledger, {}, std::span(&held, 1), {});
  fx.engine->peak.store(fx.engine->used.load());
  EXPECT_TRUE(viewOk(fx.pin(*ledger, file, *source, 0, 1), 0, 1));
  fx.engine->limit = fx.engine->peak.load();  // Setup and two joins fit, overflow does not.
  fx.onHook = [&](HookPoint point) {
    if (point == HookPoint::ADMISSION_RECLAIMED) {
      EXPECT_EQ(source->release(), 3u);
    }
  };
  auto before = fx.cache->stats();
  Round round(1);
  round.submit(*fx.cache, *ledger, std::span(&held, 1));
  EXPECT_EQ(fx.cache->stats().admissionAttempts, before.admissionAttempts + 1);
  round.wait();
  EXPECT_TRUE(viewOk(round.slots[0], held.extent.offset(), held.extent.length()));
  EXPECT_EQ(fx.cache->stats().loadingBytes, 0u);
  fx.cache->release(*ledger);
}

TEST_F(CacheCoreTest, settlement_reclaims_with_the_child_record_published) {
  enum class Case { ADOPT, COVERED_BY_PARENT, PINNED, RECLAIMED_DURING_PLANNING };
  for (auto scenario : {Case::ADOPT, Case::COVERED_BY_PARENT, Case::PINNED, Case::RECLAIMED_DURING_PLANNING}) {
    Fixture fx;
    auto source = std::make_shared<GateSource>("cover retry", 10 * kChunk);
    auto file = fx.cache->open(source->identity(), source->size(), source, fx.engine);
    auto pins = std::make_shared<CountingPins>();
    auto parent = fx.ledger(pins);
    for (uint64_t offset : {0u, 2u}) {
      EXPECT_TRUE(viewOk(fx.pin(*parent, file, *source, offset * kChunk, 100), offset * kChunk, 100));
    }
    auto child = fx.cache->createLedger(ReadRole::REQUEST, pins, parent);
    source->gated = true;
    uint64_t submissionAndFetch = 0;
    if (scenario != Case::PINNED) {
      // Load one evictable victim. The same one-chunk submit with no pin account gives
      // the transient bookkeeping cost without needing to know Ask or Fetch sizes.
      auto warmer = fx.ledger();
      EXPECT_TRUE(fx.tryPin(*warmer, file, *source, 0, 100));
      auto base = fx.engine->used.load();
      fx.engine->peak.store(base);
      auto read = Fixture::want(file, *source, 8 * kChunk, 100);
      Round warm(1);
      warm.submit(*fx.cache, *warmer, std::span(&read, 1), {});
      submissionAndFetch = fx.engine->peak.load() - base - kChunk;
      EXPECT_EQ(source->release(), (size_t)1);
      warm.wait();
      EXPECT_TRUE(viewOk(warm.slots[0], 8 * kChunk, 100));
      fx.cache->release(*warmer);
    }
    auto before = fx.cache->stats();
    auto baseline = fx.engine->used.load();
    auto ops = source->ops();
    bool reclaimedDuringPlanning = scenario == Case::RECLAIMED_DURING_PLANNING;
    if (reclaimedDuringPlanning) fx.engine->limit = baseline + submissionAndFetch;
    int retiredWhileSettling = 0;
    bool parentCovered = false;
    auto& image = *pinFile(*file);
    fx.onHook = [&](HookPoint point) {
      if (point == HookPoint::PASS_RETIRED && stateAt(image.states, 5) == RETIRED) {
        ++retiredWhileSettling;
        EXPECT_TRUE(checkPattern(image.base + 5 * kChunk, 5 * kChunk, 100));
      }
      if (point == HookPoint::ADMISSION_RECLAIMED && scenario == Case::COVERED_BY_PARENT && !parentCovered) {
        parentCovered = true;
        EXPECT_TRUE(fx.tryPin(*parent, file, *source, 5 * kChunk, 100));
      }
    };
    auto read = Fixture::want(file, *source, 5 * kChunk, 100);
    Round round(1);
    round.submit(*fx.cache, *child, std::span(&read, 1), {});
    EXPECT_EQ(source->held(), (size_t)1);
    auto submitted = fx.cache->stats();
    EXPECT_EQ(submitted.admissionAttempts, before.admissionAttempts + reclaimedDuringPlanning);
    EXPECT_EQ(submitted.passes, before.passes + reclaimedDuringPlanning);
    // The third disjoint record needs more than the cover set's four inline bounds.
    EXPECT_EQ(source->release(), (size_t)1);
    fx.engine->limit = fx.engine->used.load();
    round.wait();
    fx.onHook = {};
    const auto& slot = round.slots[0];
    auto after = fx.cache->stats();
    EXPECT_EQ(after.admissionAttempts, submitted.admissionAttempts + 1);
    EXPECT_EQ(after.passes, submitted.passes + 1);
    EXPECT_EQ(retiredWhileSettling, 1);
    EXPECT_EQ(source->ops(), ops + 1);
    EXPECT_EQ(after.loadingBytes, 0u);
    if (scenario == Case::PINNED || reclaimedDuringPlanning) {
      EXPECT_TRUE(failedWith<CacheFullError>(slot.error));
      try { if (slot.error) std::rethrow_exception(slot.error); }
      catch (const CacheFullError& error) {
        EXPECT_TRUE(error.scanned());
        EXPECT_EQ(error.pinnedObserved(), 3 * kChunk);
      }
      EXPECT_EQ(after.engineBytes, before.engineBytes);
      EXPECT_EQ(fx.engine->used.load(), baseline + (reclaimedDuringPlanning ? 0 : kChunk));
      EXPECT_EQ(fx.cache->ledgerRecords(*child), (size_t)0);
      EXPECT_EQ(pins->held.load(), 2 * kChunk);
      fx.engine->limit = ~(uint64_t)0;
      // The failed pending record is gone before either ledger is released.
      EXPECT_EQ(fx.cache->reclaim(10 * kChunk, true), kChunk);
      fx.cache->release(*child);
    } else {
      EXPECT_TRUE(viewOk(slot, 5 * kChunk, 100));
      EXPECT_EQ(pins->held.load(), 3 * kChunk);
      EXPECT_EQ(fx.cache->ledgerRecords(*child), parentCovered ? 0u : 1u);
      EXPECT_EQ(after.discardedChunks, before.discardedChunks + 1);
      fx.cache->adopt(*parent, *child);
      EXPECT_EQ(fx.cache->ledgerRecords(*parent), (size_t)3);
      EXPECT_EQ(pins->held.load(), 3 * kChunk);
    }
    EXPECT_EQ(pins->charges.load(), (scenario == Case::ADOPT || parentCovered) ? 3u : 2u);
    fx.cache->release(*parent);
    EXPECT_EQ(pins->held.load(), 0u);
  }
}

// A pass asked for more than a batch wants larger buffers. They are reserved whole before they are
// allocated, and a refusal, by the account or by the allocator, leaves buffers and reservation alone,
// however often it happens.
TEST_F(CacheCoreTest, pass_buffers_grow_whole_or_not_at_all) {
  Fixture fx(smallOptions(), false);
  auto source = std::make_shared<GateSource>("passbuf", kChunk * 64);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, kChunk * 8);
  const uint64_t slot = sizeof(uint64_t) + 1;
  const uint64_t have = (smallOptions().reclaimBatchBytes / kChunk + 2) * slot;  // What the engine was built with.
  const uint64_t target = 4 * smallOptions().reclaimBatchBytes;
  const uint64_t want = (target / kChunk + 2) * slot;
  uint64_t before = fx.cache->stats().engineBytes;
  // Room for the difference is not room for the new buffers while the old ones exist.
  fx.engine->limit = fx.engine->used.load() + (want - have) + 64;
  fx.cache->reclaim(target, true);
  EXPECT_EQ(fx.cache->stats().engineBytes, before);
  fx.engine->limit = ~(uint64_t)0;
  // The allocator refuses, three times over: nothing is kept for buffers that do not exist.
  for (int round = 0; round < 3; ++round) {
    fx.warm(file, *source, 0, kChunk * 8);
    countingNews = true;
    newCalls = 0;
    failNewAt = 0;
    fx.cache->reclaim(target, true);
    countingNews = false;
    failNewAt = -1;
    EXPECT_TRUE(newCalls >= 1);
    EXPECT_EQ(fx.cache->stats().engineBytes, before);
  }
  fx.warm(file, *source, 0, kChunk * 8);
  fx.cache->reclaim(target, true);
  EXPECT_EQ(fx.cache->stats().engineBytes, before + want - have);
  EXPECT_TRUE(fx.engine->peak.load() >= fx.engine->used.load());
  file.reset();
}

// The rule behind the hard cap at the moment it can break: a reservation goes back only after the
// memory it stood for is freed. While one of these watches, every allocation the test's thread makes
// is tracked, and at each release to the engine's account what stays reserved since the watch began
// must still cover what stays allocated since then. With `files` the file account is watched as
// well and counts with the engine's: for calls that allocate a file's state. (Not for calls that
// give back what was reserved before the watch began: those move bytes it did not see allocated.)
struct ReleaseWatch {
  static constexpr uint64_t kSlack = 4096;  // Array cookies, a test source's queue: nothing near a buffer.
  Fixture& fx;
  bool files;
  uint64_t base;
  uint64_t worst = 0;  // The most that was allocated beyond what was still reserved.
  size_t releases = 0;
  uint64_t reserved() const { return fx.engine->used.load() + (files ? fx.alloc->used.load() : 0); }
  explicit ReleaseWatch(Fixture& fx, bool files = false) : fx(fx), files(files), base(reserved()) {
    auto releasing = [this](uint64_t bytes) {
      ++releases;
      uint64_t after = reserved() - bytes;
      uint64_t held = after > base ? after - base : 0;
      if (trackedBytes > held + kSlack && trackedBytes - held > worst) worst = trackedBytes - held;
    };
    fx.engine->releasing = releasing;
    if (files) fx.alloc->releasing = releasing;
    startTrackingNews();
  }
  ~ReleaseWatch() {
    trackingNews = false;
    fx.engine->releasing = nullptr;
    fx.alloc->releasing = nullptr;
    trackedCount = 0;
  }
};

TEST_F(CacheCoreTest, a_reservation_goes_back_only_after_its_memory) {
  // A pass that wants larger buffers, with the first and then the second of the two allocations
  // refused: the one that was made is freed before the reservation for both is released.
  {
    Fixture fx(smallOptions(), false);
    auto source = std::make_shared<GateSource>("freefirst", kChunk * 64);
    auto file = fx.open(source);
    for (long refused = 0; refused < 2; ++refused) {
      fx.warm(file, *source, 0, kChunk * 8);
      ReleaseWatch watch(fx);
      countingNews = true;
      newCalls = 0;
      failNewAt = refused;
      fx.cache->reclaim(4 * smallOptions().reclaimBatchBytes, true);
      countingNews = false;
      failNewAt = -1;
      EXPECT_TRUE(newCalls >= 2);
      EXPECT_TRUE(watch.releases >= 1);
      EXPECT_EQ(watch.worst, (uint64_t)0);
      EXPECT_TRUE(!trackedOverflow);
    }
  }
  // An open that fails after it has built the file's state, at each allocation in turn: the state,
  // 33 KiB of chunk bookkeeping here, is destroyed before what the two accounts reserved goes back.
  {
    Fixture fx(smallOptions(), false);
    auto source = std::make_shared<GateSource>("freefirst-open", kChunk * 16384);
    size_t refusedOpens = 0;
    for (long refused = 0; refused < 64; ++refused) {
      std::shared_ptr<FileState> file;
      bool opened = false;
      {
        ReleaseWatch watch(fx, true);
        countingNews = true;
        newCalls = 0;
        failNewAt = refused;
        try {
          file = fx.open(source);
          opened = true;
        } catch (const std::bad_alloc&) {
          ++refusedOpens;
        }
        countingNews = false;
        failNewAt = -1;
        EXPECT_EQ(watch.worst, (uint64_t)0);
        EXPECT_TRUE(!trackedOverflow);
      }
      if (opened) break;
      EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
    }
    EXPECT_TRUE(refusedOpens >= 3);
  }
  // A submit of many reads: its list of asks and its slots are large. Ordinary, with the slots'
  // allocations refused, and with a read that completes before the owner finishes its slots.
  for (int how = 0; how < 4; ++how) {
    Fixture fx(smallOptions(), false);
    auto source = std::make_shared<GateSource>("freefirst", kChunk * 64);
    source->logging = false;
    auto file = fx.open(source);
    fx.warm(file, *source, 0, kChunk * 8);
    auto ledger = fx.ledger();
    constexpr size_t kReads = 3000;
    std::vector<CacheRead> reads;
    bool later = how == 3;
    // Resident bytes, or for the last case 3000 slots that all wait for one cold chunk.
    for (size_t i = 0; i < kReads; ++i) {
      uint64_t offset = later ? kChunk * 20 + (i % 500) * 8 : (i % 8) * kChunk + (i / 8) * 8;
      reads.push_back(Fixture::want(file, *source, offset, 16));
    }
    Round round(kReads);
    if (later) source->gated = true;
    {
      ReleaseWatch watch(fx);
      countingNews = how == 1 || how == 2;
      newCalls = 0;
      failNewAt = how;  // 1: the Submission. 2: its slots. Otherwise none (allocation 0 is the list).
      round.submit(*fx.cache, *ledger, reads);
      countingNews = false;
      failNewAt = -1;
      if (later) {
        EXPECT_TRUE(round.pending);
        source->gated = false;
        EXPECT_EQ(source->release(), (size_t)1);
      }
      round.wait();
      EXPECT_TRUE(watch.releases >= 1);
      EXPECT_EQ(watch.worst, (uint64_t)0);
      EXPECT_TRUE(!trackedOverflow);
    }
    size_t refused = 0;
    for (const Slot& slot : round.slots) {
      refused += slot.error != nullptr;
    }
    EXPECT_EQ(refused, how == 1 || how == 2 ? kReads : (size_t)0);
    fx.cache->release(*ledger);
  }
}

// Every heap allocation of the core, refused in turn. One request-shaped scenario is run again and
// again, each time with the next allocation failing: whatever was asked for either works or fails
// cleanly, nothing is left pinned or charged, and the engine gives back every byte it reserved (its
// destructor asserts that for its own bookkeeping).
TEST_F(CacheCoreTest, any_one_allocation_may_fail) {
  size_t refused = 0;
  size_t surfaced = 0;
  for (long failing = 0;; ++failing) {
    bool fired;
    {
      Fixture fx(smallOptions(), false);
      auto source = std::make_shared<GateSource>("oom", kChunk * 512);
      source->form.queuedBytes = 112;
      source->logging = false;
      auto pins = std::make_shared<CountingPins>();
      std::shared_ptr<FileState> file;
      std::vector<std::shared_ptr<Ledger>> ledgers;
      std::vector<std::unique_ptr<Round>> rounds;
      size_t bad = 0;
      // The core is entered only through this: allocations are counted, and refused, inside it alone.
      auto core = [&](auto&& call) {
        countingNews = true;
        try {
          call();
        } catch (const std::bad_alloc&) {
          ++surfaced;
        } catch (const CacheFullError&) {
          ++surfaced;
        }
        countingNews = false;
      };
      newCalls = 0;
      failNewAt = failing;
      core([&] { file = fx.open(source); });
      if (file) {
        auto ledger = [&](std::shared_ptr<Ledger> parent) {
          std::shared_ptr<Ledger> made;
          core([&] { made = fx.cache->createLedger(ReadRole::REQUEST, pins, std::move(parent)); });
          if (made) ledgers.push_back(made);
          return made;
        };
        auto load = [&](Ledger& into, uint64_t offset, uint64_t length) {
          rounds.push_back(std::make_unique<Round>(1));
          CacheRead read = Fixture::want(file, *source, offset, length);
          core([&] { rounds.back()->submit(*fx.cache, into, std::span(&read, 1)); rounds.back()->wait(); });
          Slot& slot = rounds.back()->slots[0];
          if (!slot.error && !checkPattern(slot.view.data(), offset, length)) ++bad;
        };
        auto pin = [&](Ledger& into, uint64_t offset, uint64_t length) {
          std::optional<ReadView> view;
          core([&] { view = fx.cache->tryPin(into, *file, ReadExtent(source->size(), offset, length), PartKind::DOCS); });
          if (view && !checkPattern(view->data(), offset, length)) ++bad;
        };
        if (auto scope = ledger(nullptr)) {
          load(*scope, 0, kChunk * 200);                                    // One long read.
          for (uint64_t i = 0; i < 130; ++i) pin(*scope, i * kChunk, 100);  // Past one node and one index table.
          pin(*scope, kChunk * 3, kChunk * 4);                              // An extension.
          load(*scope, kChunk * 300, 100);
          load(*scope, kChunk * 300, kChunk + 100);                         // An extension that loads.
          if (auto child = ledger(scope)) {
            for (uint64_t i = 0; i < 40; ++i) pin(*child, (150 + i) * kChunk, 100);
            load(*child, kChunk * 400, 100);
            fx.cache->adopt(*scope, *child);
          }
          if (auto round = ledger(nullptr)) {  // Not a child: adopted by node.
            for (uint64_t i = 0; i < 10; ++i) pin(*round, (190 + i) * kChunk, 100);
            fx.cache->adopt(*scope, *round);
          }
          core([&] { fx.cache->reclaim(4 * smallOptions().reclaimBatchBytes, true); });  // Larger pass buffers.
          std::shared_ptr<FileState> again;
          core([&] { again = fx.open(source); });
        }
      }
      fired = newCalls > (size_t)failing;
      failNewAt = -1;
      for (auto& ledger : ledgers) fx.cache->release(*ledger);
      ledgers.clear();
      EXPECT_EQ(bad, (size_t)0);
      EXPECT_EQ(pins->held.load(), (uint64_t)0);
      file.reset();
      fx.cache->settle();
      EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
      std::shared_ptr<CapAllocation> engine = fx.engine;
      fx.cache.reset();
      EXPECT_EQ(engine->used.load(), (uint64_t)0);
    }
    if (!fired) break;
    ++refused;
  }
  EXPECT_TRUE(refused > 20);
  EXPECT_TRUE(surfaced > 5);
  std::printf("    (%zu allocations refused in turn, %zu refusals surfaced as an exception)\n", refused, surfaced);
}

} // namespace

TEST_F(CacheCoreTest, headroom_never_enrolls_operation_or_persistent_ledgers) {
  auto options = smallOptions(); options.headroom = true;
  std::atomic<uint32_t> entries = 0;
  options.testHook = [&](HookPoint at) { if (at == HookPoint::HEADROOM_ENTER) entries.fetch_add(1); };
  Fixture fx(options, false);
  auto source = std::make_shared<GateSource>("roles", kChunk);
  auto file = fx.open(source);
  for (auto role : {ReadRole::OPERATION, ReadRole::PERSISTENT}) {
    auto pins = std::make_shared<CountingPins>();
    auto owner = fx.ledger(pins, role);
    auto child = fx.cache->createLedger(role, pins, owner);
    EXPECT_TRUE(pinLedger(*owner) != nullptr);
    EXPECT_TRUE(pinLedger(*child) != nullptr);
    EXPECT_TRUE(viewOk(fx.pin(*owner, file, *source, 0, 1), 0, 1));
    EXPECT_TRUE(fx.tryPin(*child, file, *source, 0, 1));
    EXPECT_EQ(fx.cache->ledgerRecords(*child), (size_t)0);
    EXPECT_EQ(pins->held.load(), kChunk);
    fx.cache->release(*child); fx.cache->release(*owner);
    EXPECT_EQ(pins->held.load(), (uint64_t)0);
  }
  EXPECT_TRUE(fx.cache->stats().headroom);
  EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)0);
  EXPECT_EQ(entries.load(), (uint32_t)0);
}

TEST_F(CacheCoreTest, headroom_materialization_reserves_only_its_protection_and_preserves_it_on_failure) {
  auto options = smallOptions(); options.headroom = true;
  Fixture fx(options, false);
  // Put the ordinary ledger block in the pool so only the protection control block needs memory.
  { auto warm = fx.ledger({}, ReadRole::OPERATION); fx.cache->release(*warm); }
  std::shared_ptr<CacheCore> borrowed(std::shared_ptr<CacheCore>(), fx.cache.get()); // Fixture outlives this facade owner.
  std::unique_ptr<ScopeOwner> owner(fx.cache->admit(borrowed, ReadRole::REQUEST, {}));
  EXPECT_TRUE(owner->headroom()); EXPECT_TRUE(!owner->ledger); EXPECT_TRUE(!owner->pin);
  uint64_t before = fx.engine->used.load();
  fx.engine->limit = before;
  bool refused = false;
  try { owner->getLedger(ReadRole::REQUEST, {}); } catch (const CacheFullError&) { refused = true; }
  EXPECT_TRUE(refused); EXPECT_TRUE(!owner->ledger);
  EXPECT_EQ(fx.engine->used.load(), before);
  EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)1);
  fx.engine->limit = UINT64_MAX;
  countingNews = true; newCalls = 0; failNewAt = 0;
  refused = false;
  try { owner->getLedger(ReadRole::REQUEST, {}); } catch (const std::bad_alloc&) { refused = true; }
  countingNews = false; failNewAt = -1;
  EXPECT_TRUE(refused); EXPECT_TRUE(!owner->ledger);
  EXPECT_EQ(fx.engine->used.load(), before);
  EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)1);
  auto& ledger = owner->getLedger(ReadRole::REQUEST, {});
  EXPECT_TRUE(ledger); EXPECT_TRUE(!pinLedger(*ledger));
  EXPECT_TRUE(fx.engine->used.load() > before);
  owner.reset();
  EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)0);
  EXPECT_EQ(fx.engine->used.load(), before);
}

TEST_F(CacheCoreTest, headroom_entry_switch_orderings) {
  for (auto where : {HookPoint::HEADROOM_ENTER, HookPoint::HEADROOM_VALIDATE}) {
    auto options = smallOptions(); options.headroom = true;
    RangeCache* cache = nullptr;
    std::atomic<bool> armed = false;
    options.testHook = [&](HookPoint at) {
      if (at == where && armed.exchange(false)) cache->reclaim(kChunk, true);
    };
    Fixture fx(options, false); cache = fx.cache.get();
    auto source = std::make_shared<GateSource>("headroom", kChunk);
    auto file = fx.open(source);
    fx.warm(file, *source, 0, 1);
    armed.store(true);
    auto root = fx.ledger();
    EXPECT_TRUE(pinLedger(*root) != nullptr);
    EXPECT_EQ(cache->stats().headroomRequests, (uint64_t)0);
    auto view = fx.tryPin(*root, file, *source, 0, 1);
    if (where == HookPoint::HEADROOM_ENTER) {
      EXPECT_TRUE(!view);
    }
    if (view) {
      EXPECT_TRUE(checkPattern(view->data(), 0, 1));
    }
    cache->release(*root);
  }
}

TEST_F(CacheCoreTest, headroom_full_generation_rejects_bank_aba) {
  auto options = smallOptions(); options.headroom = true;
  RangeCache* cache = nullptr;
  std::function<void()> advance;
  std::atomic<bool> armed = false;
  std::atomic<uint32_t> enters = 0;
  options.testHook = [&](HookPoint at) {
    if (at == HookPoint::HEADROOM_ENTER) {
      enters.fetch_add(1);
      if (armed.exchange(false)) advance();
    }
  };
  Fixture fx(options, false); cache = fx.cache.get();
  auto source = std::make_shared<GateSource>("headroom", kChunk);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, 1);
  advance = [&] {
    for (int i = 0; i < 2; ++i) {
      auto another = std::make_shared<GateSource>(std::to_string(i), kChunk);
      auto closed = fx.open(another);
      closed.reset(); cache->settle();
    }
  };
  enters.store(0);
  armed.store(true);
  auto root = fx.ledger();
  EXPECT_EQ(enters.load(), (uint32_t)2); // Bank parity matched, but the full generation forced a retry.
  EXPECT_TRUE(pinLedger(*root) == nullptr);
  EXPECT_EQ(cache->stats().headroomRequests, (uint64_t)1);
  EXPECT_TRUE(fx.tryPin(*root, file, *source, 0, 1));
  cache->release(*root);
  EXPECT_EQ(cache->stats().headroomRequests, (uint64_t)0);
}

namespace {
// A one-shot pause with no engine lock held at the ARM/WAIT hooks. Declared before the engine.
struct CoordinatorPause {
  HookPoint point;
  std::atomic<bool> armed = false;
  std::binary_semaphore arrived = std::binary_semaphore(0);
  std::binary_semaphore proceed = std::binary_semaphore(0);
  explicit CoordinatorPause(HookPoint point) : point(point) {}
  void hook(HookPoint at) {
    if (at == point && armed.exchange(false)) {
      arrived.release();
      proceed.acquire();
    }
  }
  bool reached() { return arrived.try_acquire_for(std::chrono::seconds(5)); }
};

template<class Predicate> bool eventually(Predicate predicate) {
  auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= end) return false;
    std::this_thread::yield();
  }
  return true;
}
}

TEST_F(CacheCoreTest, headroom_ticket_adoption_does_not_change_slow_pin_topology) {
  CoordinatorPause preparing(HookPoint::PIN_PREPARE), adopting(HookPoint::TICKET_DETACHED);
  std::atomic<bool> watching = false, retried = false, pinned = false;
  std::atomic<uint32_t> preparations = 0;
  std::binary_semaphore retry(0);
  auto options = smallOptions(); options.headroom = true;
  options.testHook = [&](HookPoint at) {
    if (at == HookPoint::PIN_PREPARE && watching.load() && preparations.fetch_add(1) == 1) {
      retried.store(true);
      retry.acquire(); // A wrong host must fail the check without allocating nodes in a loop.
    }
    preparing.hook(at); adopting.hook(at);
  };
  Fixture fx(options, false);
  auto source = std::make_shared<GateSource>("adopting", (2 * kNodeRecs + 2) * kChunk);
  auto file = fx.open(source);
  fx.warm(file, *source, 0, source->size());
  auto pins = std::make_shared<CountingPins>();
  auto donor = fx.ledger(pins);
  auto saved = fx.tryPin(*donor, file, *source, 0, 1);
  EXPECT_TRUE(saved);
  fx.cache->reclaim(kChunk, true);
  auto parent = fx.ledger(pins);
  auto child = fx.cache->createLedger(ReadRole::REQUEST, pins, parent);
  for (uint64_t i = 0; i < kNodeRecs; ++i) EXPECT_TRUE(fx.tryPin(*parent, file, *source, 2 * i * kChunk, 1));
  EXPECT_EQ(fx.cache->ledgerNodes(*parent), (size_t)1);
  watching.store(true); preparing.armed.store(true);
  std::optional<ReadView> view;
  std::thread pinning([&] {
    view = fx.tryPin(*child, file, *source, 2 * kNodeRecs * kChunk, 1);
    pinned.store(true);
  });
  bool reached = preparing.reached(); EXPECT_TRUE(reached);
  if (!reached) { preparing.proceed.release(); retry.release(); pinning.join(); return; }
  adopting.armed.store(true);
  std::thread adoption([&] { fx.cache->adopt(*child, *donor); });
  reached = adopting.reached(); EXPECT_TRUE(reached);
  preparing.proceed.release();
  EXPECT_TRUE(eventually([&] { return pinned.load() || retried.load(); }));
  EXPECT_TRUE(pinned.load()); // Finish while the child's declared-parent ownership slot is still empty.
  adopting.proceed.release(); adoption.join(); retry.release(); pinning.join();
  EXPECT_TRUE(view && checkPattern(view->data(), 2 * kNodeRecs * kChunk, 1));
  EXPECT_EQ(fx.cache->ledgerNodes(*parent), (size_t)2);
  EXPECT_EQ(fx.cache->ledgerNodes(*child), (size_t)0);
  EXPECT_TRUE(saved && checkPattern(saved->data(), 0, 1));
  fx.cache->release(*child); fx.cache->release(*parent);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
}

TEST_F(CacheCoreTest, metadata_return_notifies_a_reserve_crossing_hidden_by_split_accounting) {
  CoordinatorPause arm(HookPoint::PRESSURE_ARM), waiting(HookPoint::PRESSURE_WAIT), returning(HookPoint::META_RETURN);
  auto options = smallOptions();
  options.capacityBytes = 8ULL << 20;
  options.bookkeepingReserveBytes = 2ULL << 20;
  options.reclaimReserveBytes = 1ULL << 20;
  options.reclaimBatchBytes = 256 * kChunk;
  options.testHook = [&](HookPoint at) { arm.hook(at); waiting.hook(at); returning.hook(at); };
  arm.armed.store(true);
  Fixture fx(options, false);
  auto source = std::make_shared<GateSource>("split_budget", options.capacityBytes);
  auto file = fx.open(source);
  bool reached = arm.reached(); EXPECT_TRUE(reached);
  if (!reached) { arm.proceed.release(); return; }
  constexpr uint64_t initial = 512 * kChunk;
  fx.warm(file, *source, 0, initial - kReadViewSlack);
  auto metadata = fx.ledger();
  for (uint64_t i = 0; i < 256; ++i) EXPECT_TRUE(fx.tryPin(*metadata, file, *source, 2 * i * kChunk, 1));
  auto filler = fx.ledger();
  EXPECT_TRUE(fx.tryPin(*filler, file, *source, 0, 1)); // Prime its node and index before the decisive reservation.
  fx.cache->release(*metadata); // Its grown index is freed by destruction, outside every engine lock.
  auto before = fx.cache->stats();
  EXPECT_TRUE(before.engineBytes < options.bookkeepingReserveBytes);
  uint64_t available = options.capacityBytes - options.bookkeepingReserveBytes - (before.chargedBytes - before.engineBytes);
  uint64_t more = (available - options.reclaimReserveBytes - 1) / kChunk * kChunk;
  fx.warm(file, *source, initial, more - kReadViewSlack);
  before = fx.cache->stats();
  available = options.capacityBytes - options.bookkeepingReserveBytes - (before.chargedBytes - before.engineBytes);
  EXPECT_TRUE(available > options.reclaimReserveBytes && available <= options.reclaimReserveBytes + kChunk);
  returning.armed.store(true);
  std::thread dropping([&] { metadata.reset(); });
  reached = returning.reached(); EXPECT_TRUE(reached);
  if (!reached) { returning.proceed.release(); arm.proceed.release(); dropping.join(); return; }
  EXPECT_TRUE(before.chargedBytes - fx.cache->stats().chargedBytes > kChunk);
  EXPECT_TRUE(viewOk(fx.pin(*filler, file, *source, initial + more, 1), initial + more, 1));
  EXPECT_EQ(fx.cache->stats().admissionAttempts, (uint64_t)0);
  waiting.armed.store(true); arm.proceed.release();
  reached = waiting.reached(); EXPECT_TRUE(reached); // The post-arm check still sees inflated headroom.
  returning.proceed.release(); dropping.join(); // The final component must wake this armed wait.
  waiting.proceed.release();
  EXPECT_TRUE(eventually([&] { return fx.cache->stats().discardedChunks != 0; })); // Observe only; no second waker.
  fx.cache->release(*filler);
}

TEST_F(CacheCoreTest, headroom_last_exit_closes_pressure_and_grace_wait_windows) {
  for (bool closeGrace : {false, true}) for (auto where : {HookPoint::HEADROOM_ARM, HookPoint::HEADROOM_WAIT}) {
    CoordinatorPause pause(where);
    auto options = smallOptions(); options.headroom = true;
    options.testHook = [&](HookPoint at) { pause.hook(at); };
    Fixture fx(options, false);
    auto source = std::make_shared<GateSource>("old", kChunk);
    auto file = fx.open(source);
    auto root = fx.ledger();
    auto saved = fx.pin(*root, file, *source, 0, 1);
    EXPECT_TRUE(viewOk(saved, 0, 1));
    auto newerSource = std::make_shared<GateSource>("newer", kChunk);
    auto newerFile = fx.open(newerSource);
    fx.warm(newerFile, *newerSource, 0, 1);
    pause.armed.store(true);
    if (closeGrace) file.reset();
    else fx.cache->reclaim(kChunk, true);
    bool reached = pause.reached(); EXPECT_TRUE(reached);
    if (!reached) { pause.proceed.release(); return; }
    // Enter after the sealed generation. This owner must not delay the old file's destruction.
    auto newer = fx.ledger();
    auto held = fx.tryPin(*newer, newerFile, *newerSource, 0, 1);
    EXPECT_TRUE(held && checkPattern(held->data(), 0, 1));
    std::thread leaving([&] { fx.cache->release(*root); });
    leaving.join(); // Exit is after a nonzero final recheck for WAIT, before arming for ARM.
    pause.proceed.release();
    // No reclaim/settle/close call can supply a second notification after the last exit.
    EXPECT_TRUE(eventually([&] { return closeGrace ? fx.cache->stats().files == 1 : !fx.cache->stats().draining; }));
    EXPECT_EQ(fx.cache->stats().headroomRequests, closeGrace ? (uint64_t)1 : (uint64_t)0);
    fx.cache->release(*newer);
  }
}

TEST_F(CacheCoreTest, headroom_foreground_grace_advance_invalidates_a_reused_wait_bank) {
  CoordinatorPause pause(HookPoint::HEADROOM_ARM);
  auto options = smallOptions(); options.headroom = true;
  options.testHook = [&](HookPoint at) { pause.hook(at); };
  Fixture fx(options, false);
  auto aSource = std::make_shared<GateSource>("batch_a", kChunk);
  auto bSource = std::make_shared<GateSource>("batch_b", kChunk);
  auto liveSource = std::make_shared<GateSource>("live", kChunk);
  auto a = fx.open(aSource), b = fx.open(bSource), live = fx.open(liveSource);
  auto r0 = fx.ledger();
  EXPECT_TRUE(viewOk(fx.pin(*r0, a, *aSource, 0, 1), 0, 1));
  fx.warm(b, *bSource, 0, 1); fx.warm(live, *liveSource, 0, 1);
  pause.armed.store(true);
  a.reset(); // Seal generation zero, held by R0.
  bool reached = pause.reached(); EXPECT_TRUE(reached);
  if (!reached) { pause.proceed.release(); return; }
  auto r1 = fx.ledger();
  EXPECT_TRUE(fx.tryPin(*r1, b, *bSource, 0, 1));
  b.reset(); // Queue the next batch and its kick while the coordinator is paused.
  pause.armed.store(true); pause.proceed.release();
  reached = pause.reached(); EXPECT_TRUE(reached); // Resample that kick, still waiting on bank zero.
  if (!reached) { pause.proceed.release(); return; }
  std::thread firstExit([&] { fx.cache->release(*r0); }); firstExit.join();
  fx.cache->settle(); // Complete generation zero; seal generation one while R1 keeps it pending.
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)2);
  auto r2 = fx.ledger(); // Generation two reuses the old saved bank zero.
  auto saved = fx.tryPin(*r2, live, *liveSource, 0, 1);
  EXPECT_TRUE(saved);
  std::thread secondExit([&] { fx.cache->release(*r1); }); secondExit.join();
  pause.proceed.release();
  EXPECT_TRUE(eventually([&] { return fx.cache->stats().files == 1; })); // No further settle, close or reclaim.
  EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)1);
  EXPECT_TRUE(saved && checkPattern(saved->data(), 0, 1));
  fx.cache->release(*r2);
}

TEST_F(CacheCoreTest, recording_reservation_closes_both_pressure_wait_windows) {
  for (auto where : {HookPoint::PRESSURE_ARM, HookPoint::PRESSURE_WAIT}) {
    CoordinatorPause pause(where);
    auto options = smallOptions();
    options.capacityBytes = 8ULL << 20;
    options.reclaimReserveBytes = 1ULL << 20;
    options.reclaimBatchBytes = 256 * kChunk;
    options.testHook = [&](HookPoint at) { pause.hook(at); };
    pause.armed.store(true); // Pause the fresh coordinator: no trigger event can invalidate its sampled kick.
    Fixture fx(options, false);
    auto source = std::make_shared<GateSource>("pressure", options.capacityBytes);
    auto file = fx.open(source);
    bool reached = pause.reached(); EXPECT_TRUE(reached);
    if (!reached) { pause.proceed.release(); return; }
    uint64_t before = fx.cache->stats().chargedBytes;
    uint64_t bytes = ((options.capacityBytes - options.reclaimReserveBytes - before) / kChunk + 1) * kChunk;
    // This real fill crosses the reserve, but stays below the cap; no foreground reclaim can help.
    fx.warm(file, *source, 0, bytes);
    EXPECT_EQ(fx.cache->stats().admissionAttempts, (uint64_t)0);
    EXPECT_TRUE(fx.cache->stats().chargedBytes > options.capacityBytes - options.reclaimReserveBytes);
    pause.proceed.release();
    EXPECT_TRUE(eventually([&] { return fx.cache->stats().discardedChunks != 0; }));
  }
}

TEST_F(CacheCoreTest, headroom_sealing_reopen_reclose_and_slot_reuse) {
  CoordinatorPause pause(HookPoint::HEADROOM_GRACE);
  auto options = smallOptions(); options.headroom = true;
  options.testHook = [&](HookPoint at) { pause.hook(at); };
  Fixture fx(options, false);
  auto source = std::make_shared<GateSource>("sealed", kChunk);
  auto file = fx.open(source);
  uint32_t id = pinFile(*file)->id;
  auto old = fx.ledger();
  auto saved = fx.pin(*old, file, *source, 0, 1);
  pause.armed.store(true);
  std::thread closing([&] { file.reset(); });
  bool reached = pause.reached(); EXPECT_TRUE(reached);
  if (!reached) { pause.proceed.release(); closing.join(); return; }
  // Reopen during sealing, under filesMu but before the closing scan resumes under reclaimMu.
  auto reopened = fx.open(source);
  EXPECT_EQ(pinFile(*reopened)->id, id);
  auto newer = fx.ledger();
  auto again = fx.tryPin(*newer, reopened, *source, 0, 1);
  EXPECT_TRUE(again && again->data() == saved.view.data());
  auto other = fx.open(std::make_shared<GateSource>("not_reused", kChunk));
  EXPECT_TRUE(pinFile(*other)->id != id);
  pause.proceed.release(); closing.join();
  fx.cache->release(*old);
  reopened.reset(); fx.cache->settle();
  auto probe = fx.open(std::make_shared<GateSource>("still_not_reused", kChunk));
  EXPECT_TRUE(pinFile(*probe)->id != id); // The reclose cannot use the already completed old generation.
  EXPECT_TRUE(viewOk(saved, 0, 1));
  fx.cache->release(*newer);
  EXPECT_TRUE(eventually([&] { return fx.cache->stats().files == 2; }));
  auto reusedSource = std::make_shared<GateSource>("reused", 2 * kChunk);
  auto reused = fx.open(reusedSource);
  EXPECT_EQ(pinFile(*reused)->id, id);
  auto owner = fx.ledger();
  EXPECT_TRUE(!fx.tryPin(*owner, reused, *reusedSource, 0, 1));
  EXPECT_TRUE(viewOk(fx.pin(*owner, reused, *reusedSource, kChunk, 1), kChunk, 1));
  fx.cache->release(*owner);
}

TEST_F(CacheCoreTest, headroom_descendants_borrow_an_active_parent_until_joined) {
  auto options = smallOptions(); options.headroom = true;
  Fixture fx(options, false);
  auto source = std::make_shared<GateSource>("joined", kChunk);
  auto file = fx.open(source);
  auto root = fx.ledger();
  fx.cache->reclaim(kChunk, true);
  auto child = fx.cache->createLedger(ReadRole::REQUEST, {}, root);
  auto grandchild = fx.cache->createLedger(ReadRole::REQUEST, {}, child);
  EXPECT_TRUE(pinLedger(*grandchild) == nullptr);
  auto saved = fx.pin(*grandchild, file, *source, 0, 1);
  file.reset(); fx.cache.reset();
  EXPECT_TRUE(viewOk(saved, 0, 1));
  grandchild.reset(); child.reset(); root.reset(); // Join in the order required by CacheCore.
  EXPECT_EQ(fx.alloc->used.load(), (uint64_t)0);
  EXPECT_EQ(fx.engine->used.load(), (uint64_t)0);
}

TEST_F(CacheCoreTest, headroom_cross_mode_adoption_keeps_ticket_and_recorded_charges) {
  for (bool intoHeadroom : {false, true}) {
    auto options = smallOptions(); options.headroom = true;
    Fixture fx(options, false);
    auto source = std::make_shared<GateSource>("headroom", 2 * kChunk);
    auto file = fx.open(source);
    auto pins = std::make_shared<CountingPins>();
    auto old = fx.ledger(pins);
    auto saved = fx.pin(*old, file, *source, 0, 1);
    EXPECT_TRUE(viewOk(saved, 0, 1));
    fx.cache->reclaim(kChunk, true);
    auto recorded = fx.ledger(pins);
    EXPECT_TRUE(viewOk(fx.pin(*recorded, file, *source, kChunk, 1), kChunk, 1));
    auto& parent = intoHeadroom ? old : recorded;
    auto& round = intoHeadroom ? recorded : old;
    newCalls = 0; countingNews = true;
    fx.cache->adopt(*parent, *round);
    countingNews = false;
    EXPECT_EQ(newCalls, (size_t)0);
    round.reset();
    file.reset();
    EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)1);
    EXPECT_EQ(pins->held.load(), kChunk);
    EXPECT_TRUE(checkPattern(saved.view.data(), 0, 1));
    EXPECT_EQ(pinLedger(*parent) == nullptr, intoHeadroom);
    fx.cache->release(*parent);
    EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)0);
    EXPECT_EQ(pins->held.load(), (uint64_t)0);
  }
}

TEST_F(CacheCoreTest, headroom_child_transfers_independently_recorded_coverage_to_its_parent) {
  auto options = smallOptions(); options.headroom = true;
  Fixture fx(options, false);
  auto pins = std::make_shared<CountingPins>();
  auto root = fx.ledger(pins);
  fx.cache->reclaim(kChunk, true);
  auto child = fx.cache->createLedger(ReadRole::REQUEST, pins, root);
  auto donor = fx.ledger(pins);
  auto source = std::make_shared<GateSource>("adopted", kChunk);
  auto file = fx.open(source);
  auto view = fx.pin(*donor, file, *source, 0, 1);
  fx.cache->adopt(*child, *donor); donor.reset();
  fx.cache->adopt(*root, *child); child.reset();
  file.reset();
  EXPECT_EQ(pins->held.load(), kChunk);
  EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)1);
  EXPECT_TRUE(viewOk(view, 0, 1));
  fx.cache->release(*root);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
}

TEST_F(CacheCoreTest, adopting_a_ticket_keeps_the_declared_parent_alive_until_the_join_finishes) {
  auto options = smallOptions(); options.headroom = true;
  Fixture fx(options, false);
  auto donor = fx.ledger();
  fx.cache->reclaim(kChunk, true);
  auto parent = fx.ledger();
  auto child = fx.cache->createLedger(ReadRole::REQUEST, {}, parent);
  auto source = std::make_shared<GateSource>("sole_parent", kChunk);
  auto file = fx.open(source);
  EXPECT_TRUE(viewOk(fx.pin(*child, file, *source, 0, 1), 0, 1));
  fx.cache->adopt(*child, *donor); donor.reset();
  auto* joined = parent.get();
  parent.reset(); // Its child owns the last shared reference; no explicit parent release.
  fx.cache->adopt(*joined, *child);
  EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)0);
  EXPECT_EQ(fx.cache->ledgerRecords(*child), (size_t)0);
  child.reset();
}

TEST_F(CacheCoreTest, recording_descendants_transfer_an_adopted_headroom_ticket_at_join) {
  auto options = smallOptions(); options.headroom = true;
  Fixture fx(options, false);
  auto source = std::make_shared<GateSource>("adopted_ticket", kChunk);
  auto file = fx.open(source);
  auto donor = fx.ledger();
  auto saved = fx.pin(*donor, file, *source, 0, 1);
  fx.cache->reclaim(kChunk, true);
  auto root = fx.ledger();
  auto child = fx.cache->createLedger(ReadRole::REQUEST, {}, root);
  auto grandchild = fx.cache->createLedger(ReadRole::REQUEST, {}, child);
  fx.cache->adopt(*grandchild, *donor); donor.reset();
  fx.cache->adopt(*child, *grandchild); grandchild.reset();
  fx.cache->adopt(*root, *child); child.reset();
  file.reset();
  EXPECT_TRUE(pinLedger(*root) != nullptr);
  EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)1);
  EXPECT_TRUE(viewOk(saved, 0, 1));
  fx.cache->release(*root);
  EXPECT_TRUE(eventually([&] { return fx.cache->stats().files == 0; }));
}

TEST_F(CacheCoreTest, headroom_parent_adopts_concurrent_recorded_roots) {
  auto options = smallOptions(); options.headroom = true;
  Fixture fx(options, false);
  auto pins = std::make_shared<CountingPins>();
  auto parent = fx.ledger(pins);
  fx.cache->reclaim(kChunk, true);
  auto source = std::make_shared<GateSource>("adopted", 8 * kChunk);
  auto file = fx.open(source);
  std::vector<std::shared_ptr<Ledger>> donors;
  for (int i = 0; i < 8; ++i) {
    auto donor = fx.ledger(pins);
    EXPECT_TRUE(viewOk(fx.pin(*donor, file, *source, i * kChunk, 1), i * kChunk, 1));
    donors.push_back(std::move(donor));
  }
  std::barrier start(8);
  std::vector<std::thread> threads;
  for (auto& donor : donors) threads.emplace_back([&, from = donor] {
    start.arrive_and_wait();
    fx.cache->adopt(*parent, *from);
  });
  for (auto& thread : threads) thread.join();
  donors.clear();
  EXPECT_EQ(pins->held.load(), 8 * kChunk);
  EXPECT_EQ(fx.cache->ledgerRecords(*parent), (size_t)8);
  fx.cache->release(*parent);
  EXPECT_EQ(pins->held.load(), (uint64_t)0);
}

TEST_F(CacheCoreTest, headroom_adoption_coalesces_different_close_generations) {
  auto options = smallOptions(); options.headroom = true;
  Fixture fx(options, false);
  auto source = std::make_shared<GateSource>("older", kChunk);
  auto file = fx.open(source);
  auto older = fx.ledger();
  auto saved = fx.pin(*older, file, *source, 0, 1);
  file.reset(); fx.cache->settle(); // Seal the old bank before the second root enrolls.
  auto newer = fx.ledger();
  auto newSource = std::make_shared<GateSource>("newer", kChunk);
  auto newFile = fx.open(newSource);
  auto newSaved = fx.pin(*newer, newFile, *newSource, 0, 1);
  newFile.reset();
  newCalls = 0; countingNews = true;
  fx.cache->adopt(*newer, *older);
  countingNews = false;
  EXPECT_EQ(newCalls, (size_t)0);
  older.reset(); fx.cache->settle();
  EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)1);
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)2);
  EXPECT_TRUE(viewOk(saved, 0, 1)); EXPECT_TRUE(viewOk(newSaved, 0, 1));
  fx.cache->release(*newer);
  fx.cache->settle(); fx.cache->settle(); // The deferred second close batch has its own grace.
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)0);
}

TEST_F(CacheCoreTest, headroom_threads_pin_closed_file_through_switch) {
  auto options = smallOptions(); options.headroom = true;
  Fixture fx(options, false);
  auto source = std::make_shared<GateSource>("headroom", 16 * kChunk);
  auto file = fx.open(source);
  auto root = fx.ledger();
  EXPECT_TRUE(viewOk(fx.pin(*root, file, *source, 0, source->size()), 0, source->size()));
  auto* raw = file.get();
  std::atomic<bool> start = false;
  std::atomic<uint32_t> bad = 0;
  std::vector<std::thread> threads;
  for (int worker = 0; worker < 4; ++worker) threads.emplace_back([&, worker] {
    while (!start.load()) std::this_thread::yield();
    for (int i = 0; i < 2000; ++i) {
      uint64_t at = (uint64_t)((i + worker) % 15) * kChunk + kChunk - 1;
      auto view = fx.cache->tryPin(*root, *raw, ReadExtent(source->size(), at, 1), PartKind::DOCS);
      if (!view || !checkPattern(view->data(), at, 17)) bad.fetch_add(1);
    }
  });
  file.reset();
  start.store(true);
  EXPECT_EQ(fx.cache->reclaim(source->size(), true), (uint64_t)0);
  for (auto& thread : threads) thread.join();
  EXPECT_EQ(bad.load(), (uint32_t)0);
  fx.cache->release(*root);
  fx.cache->settle();
  EXPECT_EQ(fx.cache->stats().files, (uint64_t)0);
}

TEST_F(CacheCoreTest, headroom_admission_remembers_the_blocked_attempt_after_the_drain_finishes) {
  auto options = smallOptions(); options.headroom = true;
  RangeCache* cache = nullptr;
  std::shared_ptr<Ledger> old;
  std::atomic<bool> armed = false;
  options.testHook = [&](HookPoint point) {
    if (point == HookPoint::ADMISSION_RECLAIMED && armed.exchange(false)) {
      cache->release(*old);
      cache->settle();
    }
  };
  Fixture fx(options, false); cache = fx.cache.get();
  auto source = std::make_shared<GateSource>("drain", 2 * kChunk);
  auto file = fx.open(source);
  old = fx.ledger();
  EXPECT_TRUE(viewOk(fx.pin(*old, file, *source, 0, 1), 0, 1));
  cache->reclaim(kChunk, true);
  auto recorded = fx.ledger();
  fx.alloc->limit = fx.alloc->used.load();
  armed.store(true);
  auto refusal = fx.pin(*recorded, file, *source, kChunk, 1);
  EXPECT_TRUE(refusal.error);
  try { if (refusal.error) std::rethrow_exception(refusal.error); }
  catch (const CacheFullError& error) { EXPECT_TRUE(error.draining()); EXPECT_TRUE(!error.scanned()); }
  EXPECT_TRUE(!cache->stats().draining);
  EXPECT_EQ(cache->stats().drainAdmissionFailures, (uint64_t)1);
}

TEST_F(CacheCoreTest, headroom_throwing_entry_rolls_back_and_no_evict_never_switches) {
  auto options = smallOptions(); options.headroom = true; options.evict = false;
  std::atomic<bool> fail = true;
  options.testHook = [&](HookPoint point) {
    if (point == HookPoint::HEADROOM_VALIDATE && fail.exchange(false)) throw std::runtime_error("entry failed");
  };
  Fixture fx(options, false);
  bool threw = false;
  try { fx.ledger(); } catch (const std::runtime_error&) { threw = true; }
  EXPECT_TRUE(threw);
  EXPECT_EQ(fx.cache->stats().headroomRequests, (uint64_t)0);
  auto root = fx.ledger();
  EXPECT_EQ(fx.cache->reclaim(kChunk, true), (uint64_t)0);
  EXPECT_TRUE(fx.cache->stats().headroom);
  auto source = std::make_shared<GateSource>("bounded", kChunk);
  auto file = fx.open(source);
  fx.alloc->limit = fx.alloc->used.load();
  EXPECT_TRUE(fx.pin(*root, file, *source, 0, 1).error);
  EXPECT_TRUE(fx.cache->stats().headroom); // A required refusal does not switch when eviction is disabled.
  fx.cache->release(*root);
}
