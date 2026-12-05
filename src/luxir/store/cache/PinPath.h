// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The hot representation of a RangeCache pin, and the pin itself as inline code: what the storage
// facade needs to pin resident bytes without crossing the virtual CacheCore seam. Private to the
// storage layer; reader code never includes this.
//
// The protocol is stated in CacheEngine.h. In recording mode a pin is a record in a node of the
// asker's ledger, put there under the lock of the ledger's pin group BEFORE the chunk states are read.
//
// There is one implementation of each step, and it is in this file: appendRecord() puts a record in
// a node, commitRecord() charges and publishes it, pinResident() is the whole pin of resident bytes,
// and tryPinInline() is the whole fast path. The engine's virtual tryPin is tryPinInline() followed
// by a slow path that holds no step of its own: it supplies memory and calls pinResident() again. The
// load path appends and commits its records with the same two functions. An enrolled headroom
// context uses only the residency check; its ticket keeps retirement and file teardown behind it.

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>
#include <version>
#include "CacheBudget.h"
#include "CacheOptions.h"
#include "CoverSet.h"
#include "luxir/store/CacheCore.h"

namespace luxir::cache {

inline void cpuRelax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}

class SpinLock {
  std::atomic<bool> held = false;
public:
  void lock() noexcept {
    for (uint32_t spins = 0;; ++spins) {
      if (!held.exchange(true, std::memory_order_acquire)) return;
      while (held.load(std::memory_order_relaxed)) {
        if (spins < 200) cpuRelax();
        else std::this_thread::yield();
        ++spins;
      }
    }
  }
  void unlock() noexcept { held.store(false, std::memory_order_release); }
};

class SpinGuard {
  SpinLock& lock;
public:
  explicit SpinGuard(SpinLock& lock) noexcept : lock(lock) { lock.lock(); }
  ~SpinGuard() { lock.unlock(); }
  SpinGuard(const SpinGuard&) = delete;
  SpinGuard& operator=(const SpinGuard&) = delete;
};

// Integers that threads share are plain objects reached through std::atomic_ref, and while such a
// reference may exist every access to the object goes through one: none of them is read or written
// directly anywhere. The reference needs the object aligned for it.
static_assert(std::atomic_ref<uint64_t>::required_alignment <= alignof(uint64_t), "atomic_ref needs more alignment");
static_assert(std::atomic_ref<uint32_t>::required_alignment <= alignof(uint32_t), "atomic_ref needs more alignment");
static_assert(std::atomic_ref<uint8_t>::required_alignment <= alignof(uint8_t), "atomic_ref needs more alignment");

// Begins the lifetime of `count` integers in storage that holds their bytes already (zeros from the
// system), and keeps the bytes: std::start_lifetime_as_array where the library has it. Elsewhere, what
// that function is specified to be equivalent to: a move of the storage onto itself, which implicitly
// creates the objects and for which a compiler emits nothing.
template <class T> T* startArray(void* storage, size_t count) noexcept {
  assert(((uintptr_t)storage & (alignof(T) - 1)) == 0);
#ifdef __cpp_lib_start_lifetime_as
  return std::start_lifetime_as_array<T>(storage, count);
#else
  return std::launder(static_cast<T*>(std::memmove(storage, storage, count * sizeof(T))));
#endif
}

// STALE: the chunk's memory could not be discarded. It is still charged, holds nothing readable, and
// is the next thing a fill or a pass reuses.
enum ChunkState : uint8_t { ABSENT = 0, LOADING = 1, RESIDENT = 2, RETIRED = 3, FREEING = 4, STALE = 5 };

inline constexpr uint32_t kNoFile = 0xffffffffu;
inline constexpr uint32_t kNoRec = 0xffffffffu;
inline constexpr uint32_t kNodeRecs = 80;
inline constexpr uint32_t kNodeSlotBits = 7;  // Bits of a record reference that name the slot in its node.

// Eight byte lanes per atomic word, with state in bits 0..2 and readers in bits 3..7.
// State transitions compare a raw zero-reader lane. Logical state readers ignore the count.
inline constexpr uint8_t kStateMask = 7;
inline constexpr uint8_t kReaderUnit = 8;
inline constexpr uint8_t kReaderMask = 0xf8;
inline constexpr uint64_t kEveryLaneState = 0x0707070707070707ull;
inline constexpr uint64_t kEveryLaneResident = 0x0202020202020202ull;
inline constexpr uint64_t kResidentReadBytes = 512 * 1024;

inline uint64_t loadWord(const uint64_t* word, std::memory_order order = std::memory_order_seq_cst) noexcept {
  return std::atomic_ref<uint64_t>(*const_cast<uint64_t*>(word)).load(order);
}
inline uint8_t rawStateAt(const uint64_t* words, uint64_t chunk,
                          std::memory_order order = std::memory_order_seq_cst) noexcept {
  return (uint8_t)(loadWord(words + (chunk >> 3), order) >> ((chunk & 7) * 8));
}
inline uint8_t stateAt(const uint64_t* words, uint64_t chunk,
                       std::memory_order order = std::memory_order_seq_cst) noexcept {
  return rawStateAt(words, chunk, order) & kStateMask;
}
// Moves one exact zero-reader lane, preserving all sibling states and counts.
inline bool moveState(uint64_t* words, uint64_t chunk, ChunkState from, ChunkState to) noexcept {
  std::atomic_ref<uint64_t> word(words[chunk >> 3]);
  uint32_t shift = (uint32_t)(chunk & 7) * 8;
  uint64_t seen = word.load();
  for (;;) {
    if ((uint8_t)(seen >> shift) != from) return false;
    uint64_t next = (seen & ~((uint64_t)0xff << shift)) | ((uint64_t)to << shift);
    if (word.compare_exchange_weak(seen, next)) return true;
  }
}
inline void moveOwnedState(uint64_t* words, uint64_t chunk, ChunkState from, ChunkState to) noexcept {
  if (!moveState(words, chunk, from, to)) std::terminate();
}

// One pin: the chunks [first, last] of a file. A removed slot has file == kNoFile.
struct Rec {
  uint32_t file;
  uint32_t first;
  uint32_t last;
};

// A stable block of pin records, entered once in the engine's node table and read by the coordinator.
// Ledgers chain them and can adopt them. An item loan owns a detached node.
struct alignas(64) Node {
  std::atomic<SpinLock*> lock = nullptr;  // The owning group or private lock; null while pooled.
  uint32_t id = 0;             // Its place in the node table: with a slot, the name of a record.
  uint32_t used = 0;           // Slots handed out, removed ones included. Under the lock, as all below.
  uint32_t live = 0;
  uint32_t freeHead = kNoRec;  // Removed slots, chained through Rec::first.
  Node* next = nullptr;        // The owning ledger's chain, or the pool's free list.
  Rec recs[kNodeRecs];
  SpinLock itemLock;           // In tail padding, with a stable address even after recycle.
};
static_assert(sizeof(Node) == 1024);

// Every record node the engine ever made, by id. It grows by blocks; a block, and a node once it is
// entered, stay for the engine's life. The count is what a pass reads after it has retired.
struct NodeTable {
  static constexpr uint32_t kBlockBits = 12;
  static constexpr uint32_t kBlocks = 1024;
  std::atomic<std::atomic<Node*>*> blocks[kBlocks];
  std::atomic<uint32_t> count = 0;
  NodeTable() noexcept {
    for (auto& block : blocks) block.store(nullptr, std::memory_order_relaxed);
  }
  Node* at(uint32_t id) const noexcept {
    return blocks[id >> kBlockBits].load(std::memory_order_acquire)[id & ((1u << kBlockBits) - 1)].load(
        std::memory_order_acquire);
  }
  // The record a reference names: node id << kNodeSlotBits | slot. Under its group's lock.
  Rec& record(uint32_t ref) const noexcept { return at(ref >> kNodeSlotBits)->recs[ref & ((1u << kNodeSlotBits) - 1)]; }
};

// What one pin account retains: the ledgers that share the account, under one lock. A ledger with no
// account has a private group, which only supplies the lock; a child ledger shares its parent's.
// Pooled and never freed while the engine lives, because the coordinator can hold a stale pointer to
// the lock.
struct alignas(64) Group {
  SpinLock mu;
  PinAccount* account = nullptr;
  uint32_t ledgers = 0;   // Ledgers that share the group. Under mu.
  uint64_t charged = 0;   // Bytes charged to the account and not yet released. Under mu.
  CoverSet cover;         // Per chunk, how many records of the group hold it. Under mu.
  Group* next = nullptr;  // The pool's free list.
  Group* allNext = nullptr;  // Every group the engine ever made, for its destructor.
  explicit Group(Budget* budget) noexcept : cover(budget) {}
};

// What one ledger already holds, by {file, first chunk}: the last chunk its record for that start
// reaches, and where the record is. A later ask for coverage inside it needs no record, no lock and no
// charge. Readers are lock free; writers hold the group lock. Entries are never removed, and a replaced
// table stays allocated until the ledger dies, so a reader's probe of either table stays valid.
class CoverIndex {
public:
  // One entry. Lock-free readers hold atomic references to its key and its last chunk, so no code
  // may touch those two any other way: they are private, and these functions are the only access.
  // Writers, under the group lock, use the same functions with relaxed order.
  class Slot {
    uint64_t keyWord;    // Zero is empty.
    uint32_t lastChunk;  // The last chunk the ledger's record with this key holds. Only grows.
  public:
    uint32_t ref;        // That record: node id << kNodeSlotBits | slot. Writers only.
    Slot() = default;    // Slots live in zeroed storage; a copy would read the two words plainly.
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    uint64_t key(std::memory_order order = std::memory_order_relaxed) const noexcept {
      return std::atomic_ref<uint64_t>(const_cast<uint64_t&>(keyWord)).load(order);
    }
    uint32_t last(std::memory_order order = std::memory_order_relaxed) const noexcept {
      return std::atomic_ref<uint32_t>(const_cast<uint32_t&>(lastChunk)).load(order);
    }
    void setKey(uint64_t key, std::memory_order order) noexcept {
      std::atomic_ref<uint64_t>(keyWord).store(key, order);
    }
    void setLast(uint32_t last, std::memory_order order) noexcept {
      std::atomic_ref<uint32_t>(lastChunk).store(last, order);
    }
  };
  struct Table {
    uint32_t bits;
    uint32_t used;
    Table* older;
    Slot* slots() noexcept { return reinterpret_cast<Slot*>(this + 1); }
    const Slot* slots() const noexcept { return reinterpret_cast<const Slot*>(this + 1); }
  };
  static constexpr uint32_t kFirstBits = 7;  // 96 entries before the first growth.
private:
  struct Empty {
    Table head = {1, 0, nullptr};
    Slot slots[2] = {};
  };
  static Empty empty;  // What every index points at before its first insert: two empty slots, never written.
  // The ledger's own first table: raw bytes that nothing touches until the first insert.
  alignas(8) unsigned char firstBytes[sizeof(Table) + (sizeof(Slot) << kFirstBits)];
  std::atomic<Table*> table = &empty.head;
  Table* grown = nullptr;  // The newest heap table, for release().
  uint32_t promised = 0;   // Slots that child ledgers may fill at adoption. Under the group lock.

  static uint32_t home(uint64_t key, uint32_t bits) noexcept {
    return (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> (64 - bits));
  }
public:
  CoverIndex() noexcept {}  // firstBytes deliberately left as they are.
  CoverIndex(const CoverIndex&) = delete;
  CoverIndex& operator=(const CoverIndex&) = delete;
  static uint64_t key(uint32_t file, uint32_t first) noexcept { return ((uint64_t)(file + 1) << 32) | first; }
  static uint64_t tableBytes(uint32_t bits) noexcept { return sizeof(Table) + ((uint64_t)sizeof(Slot) << bits); }

  bool covers(uint64_t key, uint32_t last) const noexcept {
    const Table* current = table.load(std::memory_order_acquire);
    const Slot* slots = current->slots();
    uint32_t mask = (1u << current->bits) - 1;
    for (uint32_t i = home(key, current->bits);; i = (i + 1) & mask) {
      uint64_t found = slots[i].key(std::memory_order_acquire);
      if (found == key) return slots[i].last(std::memory_order_acquire) >= last;
      if (!found) return false;
    }
  }

  // Everything below: writers, under the group lock.

  // True when `more` entries, beyond what children were promised, fit without a larger table.
  bool roomFor(uint32_t more) const noexcept {
    const Table* current = table.load(std::memory_order_relaxed);
    return current != &empty.head && ((uint64_t)current->used + promised + more) * 4 <= ((uint64_t)3 << current->bits);
  }
  // The slot that holds the key, or the empty slot where it would go. Needs roomFor(1).
  Slot* probe(uint64_t key) noexcept {
    Table* current = table.load(std::memory_order_relaxed);
    Slot* slots = current->slots();
    uint32_t mask = (1u << current->bits) - 1;
    uint32_t i = home(key, current->bits);
    for (uint64_t found; (found = slots[i].key()) != 0 && found != key;) i = (i + 1) & mask;
    return &slots[i];
  }
  // The slot that holds the key, or null. Needs nothing.
  Slot* find(uint64_t key) noexcept {
    Table* current = table.load(std::memory_order_relaxed);
    Slot* slots = current->slots();
    uint32_t mask = (1u << current->bits) - 1;
    for (uint32_t i = home(key, current->bits);; i = (i + 1) & mask) {
      uint64_t found = slots[i].key();
      if (found == key) return &slots[i];
      if (!found) return nullptr;
    }
  }
  // Publishes a new entry in the empty slot probe() returned.
  void fill(Slot* slot, uint64_t key, uint32_t last, uint32_t ref) noexcept {
    slot->ref = ref;
    slot->setLast(last, std::memory_order_relaxed);
    slot->setKey(key, std::memory_order_release);  // With its last chunk in place.
    ++table.load(std::memory_order_relaxed)->used;
  }
  // The entry's record now reaches further, or is another record.
  static void extend(Slot* slot, uint32_t last, uint32_t ref) noexcept {
    slot->ref = ref;
    if (slot->last() < last) slot->setLast(last, std::memory_order_release);
  }
  // A child ledger takes, or gives back, room for entries it may hand over at adoption.
  bool promise() noexcept {
    if (!roomFor(1)) return false;
    ++promised;
    return true;
  }
  void unpromise(uint32_t count) noexcept { promised -= count; }

  // The bits of the table that would give room; zero when the first table only needs bringing into use.
  uint32_t bitsToGrow() const noexcept {
    const Table* current = table.load(std::memory_order_relaxed);
    return current == &empty.head ? 0 : current->bits + 2;
  }
  // Brings the ledger's own table into use. No allocation.
  void useFirst() noexcept {
    if (table.load(std::memory_order_relaxed) != &empty.head) return;
    std::memset(firstBytes, 0, sizeof(firstBytes));  // The one initialization of the first table.
    Table* first = reinterpret_cast<Table*>(firstBytes);
    first->bits = kFirstBits;
    table.store(first, std::memory_order_release);
  }
  // roomFor(more), after bringing the first table into use when that is all it takes.
  bool makeRoom(uint32_t more) noexcept {
    if (roomFor(more)) return true;
    if (table.load(std::memory_order_relaxed) != &empty.head) return false;
    useFirst();
    return roomFor(more);
  }
  static Table* allocate(uint32_t bits) noexcept;  // A zeroed heap table, or null. Outside any lock.
  void install(Table* fresh) noexcept;         // Rehashes into a larger table and publishes it.
  // Every entry of the index. Under the group lock.
  template <class Visit> void each(Visit&& visit) {
    Table* current = table.load(std::memory_order_relaxed);
    Slot* slots = current->slots();
    for (size_t i = 0, end = (size_t)1 << current->bits; i < end; ++i) {
      if (slots[i].key()) visit(slots[i]);
    }
  }
  uint32_t entries() const noexcept { return table.load(std::memory_order_relaxed)->used; }
  // The ledger holds nothing any more: every later ask misses here and takes the slow path.
  void forget() noexcept { table.store(&empty.head, std::memory_order_release); }
  // Frees the heap tables and returns the bytes they held.
  uint64_t release() noexcept;
};

// The fields of a cached file that a pin reads. None is written after open.
enum class ReaderDecline : uint8_t { NONE, NONRESIDENT, SATURATED, CONTENTION };
inline constexpr unsigned kReaderAttempts = 256;
inline constexpr uint64_t kEveryLaneReader = 0x0808080808080808ull;

inline uint64_t readerUnits(uint32_t first, uint32_t last) noexcept {
  return (kEveryLaneReader << ((first & 7) * 8)) & (kEveryLaneReader >> ((7 - (last & 7)) * 8));
}

template<bool Single> inline ReaderDecline readerState(uint64_t seen, uint64_t units, uint32_t laneShift) noexcept {
  if constexpr (Single) {
    uint8_t lane = (uint8_t)(seen >> laneShift);
    if ((lane & kStateMask) != RESIDENT) return ReaderDecline::NONRESIDENT;
    if (lane >= 31 * kReaderUnit) return ReaderDecline::SATURATED;
  } else {
    if ((seen & (units - (units >> 3))) != units >> 2) return ReaderDecline::NONRESIDENT;
    // Fold the five reader bits at each selected lane into its reader-unit bit.
    uint64_t pairs = seen & (seen >> 1);
    if (pairs & (pairs >> 2) & (seen >> 4) & units) return ReaderDecline::SATURATED;
  }
  return ReaderDecline::NONE;
}

template<bool Single, bool Hooks>
[[gnu::noinline]] ReaderDecline retryReaders(std::atomic_ref<uint64_t> word, uint64_t units, uint64_t seen,
    const std::function<void(HookPoint)>* hook, uint32_t laneShift) noexcept {
  for (unsigned attempt = 1; attempt < kReaderAttempts; ++attempt) {
    auto decline = readerState<Single>(seen, units, laneShift);
    if (decline != ReaderDecline::NONE) return decline;
    if constexpr (Hooks) (*hook)(HookPoint::READER_BEFORE_CAS);
    if (word.compare_exchange_weak(seen, seen + units)) {
      if constexpr (Hooks) (*hook)(HookPoint::READER_AFTER_CAS);
      return ReaderDecline::NONE;
    }
    cpuRelax();
  }
  auto decline = readerState<Single>(seen, units, laneShift);
  return decline == ReaderDecline::NONE ? ReaderDecline::CONTENTION : decline;
}

template<bool Single, bool Hooks>
[[gnu::always_inline]] inline ReaderDecline acquireReaders(uint64_t& state,
    std::conditional_t<Single, uint32_t, uint64_t> selection,
    const std::function<void(HookPoint)>* hook) noexcept {
  uint32_t laneShift = 0;
  uint64_t units = selection;
  if constexpr (Single) {
    laneShift = selection * 8;
    units = (uint64_t)kReaderUnit << laneShift;
  }
  std::atomic_ref<uint64_t> word(state);
  uint64_t seen = word.load();
  auto decline = readerState<Single>(seen, units, laneShift);
  if (decline != ReaderDecline::NONE) return decline;
  if constexpr (Hooks) (*hook)(HookPoint::READER_BEFORE_CAS);
  if (!word.compare_exchange_weak(seen, seen + units)) [[unlikely]] {
    return retryReaders<Single, Hooks>(word, units, seen, hook, laneShift);
  }
  if constexpr (Hooks) (*hook)(HookPoint::READER_AFTER_CAS);
  return ReaderDecline::NONE;
}

template<bool Hooks>
[[gnu::always_inline]] inline void releaseReaders(uint64_t& state, uint64_t units,
    const std::function<void(HookPoint)>* hook) noexcept {
  if constexpr (Hooks) (*hook)(HookPoint::READER_BEFORE_RELEASE);
  auto old = std::atomic_ref<uint64_t>(state).fetch_sub(units);
  // Each held lane is resident and nonzero, so subtraction cannot borrow from its neighbor.
  assert((old & (units - (units >> 3))) == units >> 2);
  assert(((old | (old >> 1) | (old >> 2) | (old >> 3) | (old >> 4)) & units) == units);
  (void)old;
  if constexpr (Hooks) (*hook)(HookPoint::READER_AFTER_RELEASE);
}

struct PinFile {
  char* base = nullptr;        // The reservation: file byte i lives at base + i.
  uint64_t size = 0;
  uint32_t id = kNoFile;       // Slot in the engine's file table; names the file in ledger records.
  uint32_t shift = 0;          // log2 of the chunk size.
  uint32_t chunks = 0;
  uint32_t tailCharge = 0;     // Bytes charged for the last chunk: its pages.
  uint64_t* states = nullptr;  // Eight state/count lanes per word.
  uint64_t* summary = nullptr; // One bit per whole group of 64 chunks: all resident.
  uint8_t* ages = nullptr;     // Sweeps of the clock hand a resident chunk still survives.
  std::atomic<uint64_t>* rescues = nullptr;  // The engine's count of chunks an asker took back.
  const NodeTable* nodes = nullptr;          // The engine's node table: which engine the file belongs to.

  const std::function<void(HookPoint)>* readHook = nullptr; // Set only for tests.

  uint64_t chunkBytes() const noexcept { return (uint64_t)1 << shift; }
  // The nonempty tail determines the inclusive end, including decoder slack.
  std::pair<uint32_t, uint32_t> protectedChunks(uint64_t start, uint64_t logicalEnd) const noexcept {
    // Native files have at most uint32_t chunks of at most 1 GiB.
    auto lastByte = std::min(logicalEnd + kReadViewSlack - 1, size - 1);
    return {(uint32_t)(start >> shift), (uint32_t)(lastByte >> shift)};
  }
  // The bytes charged for the chunks [first, end).
  uint64_t chargeFor(uint32_t first, uint32_t end) const noexcept {
    return ((uint64_t)(end - first) << shift) - (end == chunks ? chunkBytes() - tailCharge : 0);
  }
  uint64_t chargeFor(CoverSet::Delta delta, uint32_t last) const noexcept {
    return ((uint64_t)delta.chunks << shift) - (delta.last && last + 1 == chunks ? chunkBytes() - tailCharge : 0);
  }
  static bool residentWord(uint64_t difference) noexcept {
    if (!difference) [[likely]] return true;
    return !(difference & kEveryLaneState);
  }
  bool statesResident(uint32_t first, uint32_t last) const noexcept {
    uint64_t word = first >> 3;
    uint64_t lastWord = last >> 3;
    uint64_t head = ~(uint64_t)0 << ((first & 7) * 8);
    uint64_t tail = ~(uint64_t)0 >> ((7 - (last & 7)) * 8);
    if (word == lastWord) return residentWord((loadWord(states + word) ^ kEveryLaneResident) & head & tail);
    if (!residentWord((loadWord(states + word) ^ kEveryLaneResident) & head)) return false;
    for (++word; word < lastWord; ++word) {
      if (!residentWord(loadWord(states + word) ^ kEveryLaneResident)) return false;
    }
    return residentWord((loadWord(states + lastWord) ^ kEveryLaneResident) & tail);
  }
  bool groupResident(uint32_t group) const noexcept {
    const uint64_t* at = states + ((uint64_t)group << 3);
    for (uint32_t i = 0; i < 8; ++i) {
      if (!residentWord(loadWord(at + i) ^ kEveryLaneResident)) return false;
    }
    return true;
  }
  bool rangeResidentLarge(uint32_t first, uint32_t last) const noexcept; // Through the summary.
  bool rangeResident(uint32_t first, uint32_t last) const noexcept {
    if (first == last) {
      uint8_t lane = rawStateAt(states, first);
      if (lane == RESIDENT) [[likely]] return true;
      return (lane & kStateMask) == RESIDENT;
    }
    return rangeResidentLarge(first, last);
  }
  bool rangeResidentOrRescue(uint32_t first, uint32_t last) noexcept;
  // The caller's record is in place. True when every chunk was seen RESIDENT after that, taking back
  // any the coordinator had retired.
  bool residentOrRescue(uint32_t first, uint32_t last) noexcept {
    if (first == last && rawStateAt(states, first) == RESIDENT) return true;  // Most pins are one chunk.
    return rangeResidentOrRescue(first, last);
  }
  // Small pins keep their chunks young; large ones rely on the restore skip.
  void touch(uint32_t first, uint32_t last) noexcept {
    if (last - first >= 4) return;
    for (uint64_t c = first; c <= last; ++c) touchOne((uint32_t)c);
  }
  void touchOne(uint32_t chunk) noexcept {
    std::atomic_ref<uint8_t> age(ages[chunk]);
    if (!age.load(std::memory_order_relaxed)) age.store(1, std::memory_order_relaxed);
  }
};

class Engine;

// A synchronous loan outside all ledger chains. One or two slots hold at most 512 KiB each,
// until overwritten, reset before a wait, or destroyed. The caller's open file must outlive the
// loan and keep the engine alive through node return. Publish under the node lock, then look:
// a pass that misses this record retired first, and a successful take-back wins its RETIRED-to-FREEING race.
class ItemRecords {
  Engine* engine = nullptr; // Borrowed through the caller's open file.
  PinFile* image = nullptr; // Immutable native geometry for the bound file.
  Node* node = nullptr; // Non-null while this cursor owns the node's loan.
  uint32_t home = 0; // The worker's pool shard, independent of the request ledger's shard.
  uint32_t maxChunks = 0; // Full chunks that fit the byte limit.
  uint32_t spare = 0; // The slot that can be replaced without losing the current view.

  struct Published {
    uint32_t first = UINT32_MAX; // Empty. Every real first chunk is smaller.
    uint32_t last = 0; // Inclusive last protected chunk.

    bool covers(uint32_t from, uint32_t through) const noexcept {
      return first <= from && through <= last;
    }
  };
  Published published[2]; // Single-writer copies of the successfully published slots.

  [[gnu::cold]] const char* declineScratch() noexcept;
  // The caller holds the node lock and has already published the scratch record.
  [[gnu::cold]] bool rescueScratch(uint32_t first, uint32_t last) noexcept;

  template<bool Promote>
  [[gnu::always_inline]] const char* tryBind(uint64_t offset, uint64_t bytes) noexcept {
    auto& file = *image;
    assert(bytes && offset <= file.size && bytes <= file.size - offset);
    if constexpr (Promote) assert(node->used == 2);
    auto [first, last] = file.protectedChunks(offset, offset + bytes);
    // A pass can retire these chunks but must restore them while the record is published.
    // Reuse needs no age hint: the record keeps them live, and restore refreshes their age.
    if constexpr (Promote) {
      if (published[spare ^ 1].covers(first, last)) return file.base + offset;
    }
    if (published[spare].covers(first, last)) {
      if constexpr (Promote) spare ^= 1;
      return file.base + offset;
    }
    if (last - first >= maxChunks && file.chargeFor(first, last + 1) > kResidentReadBytes) [[unlikely]] {
      return declineScratch();
    }
    {
      SpinGuard guard(node->itemLock);
      node->recs[spare] = {file.id, first, last};
      if (first != last || rawStateAt(file.states, first) != RESIDENT) [[unlikely]] {
        if (!rescueScratch(first, last)) return nullptr;
      }
    }
    published[spare] = {first, last};
    if constexpr (Promote) spare ^= 1;
    file.touch(first, last);
    return file.base + offset;
  }

public:
  ItemRecords() = default;
  ItemRecords(const ItemRecords&) = delete;
  ItemRecords& operator=(const ItemRecords&) = delete;
  ~ItemRecords();
  explicit operator bool() const noexcept { return node != nullptr; }
  bool tryCheckout(Ledger& ledger, FileState& file, uint32_t slots) noexcept;
  void resetScratch() noexcept {
    SpinGuard guard(node->itemLock);
    node->recs[spare].file = kNoFile;
    published[spare].first = UINT32_MAX;
  }
  void reset() noexcept;
  [[gnu::always_inline]] const char* tryBindScratch(uint64_t offset, uint64_t bytes) noexcept {
    return tryBind<false>(offset, bytes);
  }
  [[gnu::always_inline]] const char* tryBindCurrent(uint64_t offset, uint64_t bytes) noexcept {
    return tryBind<true>(offset, bytes);
  }
};

// The recorded state, absent altogether on the facade's warm headroom path.
struct PinLedger {
  Group* group = nullptr;
  Node* head = nullptr; // Newest node, where records are appended. Under the group lock.
  PinLedger* host = this; // Immutable: a child's records occupy its parent's nodes until adoption or release.
  CoverIndex* parentIndex = nullptr; // Coverage the child may borrow, and room promised for adoption.
  const NodeTable* nodes = nullptr; // Engine identity and stable node lookup.
  uint32_t promises = 0; // Entries promised in the parent's index, under the group lock.
  bool inlinePins = true; // False when a test hook observes the slow pin path.
  CoverIndex index;
  // What this ledger, or the parent it may rely on, already holds.
  bool holds(uint64_t key, uint32_t last) const noexcept {
    return index.covers(key, last) || (parentIndex && parentIndex->covers(key, last));
  }
};

// The chunks an extent's protected bytes lie in, and the key of a record that starts there.
struct ChunkRange {
  uint32_t first;
  uint32_t last;
  uint64_t key;
};
inline ChunkRange chunksOf(const PinFile& file, uint64_t offset, uint64_t protectedBytes) noexcept {
  uint32_t first = (uint32_t)(offset >> file.shift);
  return ChunkRange{first, (uint32_t)((offset + protectedBytes - 1) >> file.shift), CoverIndex::key(file.id, first)};
}

// appendRecord(), removeRecord() and commitRecord() run under the group lock of the ledger they work
// for; pinResident() takes it.

inline bool hasRecordRoom(const Node* node) noexcept {
  return node && (node->used < kNodeRecs || node->freeHead != kNoRec);
}

// Puts a record in a node that has room, and returns its slot. From the moment the lock is dropped
// the record protects its chunks; whether they are resident is the next thing its owner looks at.
inline uint32_t appendRecord(Node* node, uint32_t file, uint32_t first, uint32_t last) noexcept {
  uint32_t at;
  if (node->freeHead != kNoRec) {
    at = node->freeHead;
    node->freeHead = node->recs[at].first;
  } else {
    at = node->used++;
  }
  node->recs[at] = Rec{file, first, last};
  ++node->live;
  return at;
}

inline void removeRecord(Node* node, uint32_t slot) noexcept {
  node->recs[slot] = Rec{kNoFile, node->freeHead, 0};
  node->freeHead = slot;
  --node->live;
}

// The record is in its node and its chunks were seen resident after that, under this same hold of
// the lock. Charges the account for what the record newly retains, then publishes it: in `slot`, the
// index's place for the key, when that is empty. When the ledger already has a record for the same
// start that ends earlier, that record grows in place and this one goes: one record per start,
// however the asks arrived. Returns whether the record stays. A throw (the account's refusal, or
// MetaFull from its cover set) removes the record.
//
// Growing the older record moves protection to another node, which a running pass may already have
// read. It is safe here because the look at the chunk states is in this same critical section: a pass
// that read either node before it had retired before the look, so the look took its victims back.
inline bool commitRecord(PinLedger& ledger, PinFile& file, Node* node, uint32_t at, const ChunkRange& range,
                         CoverIndex::Slot* slot) {
  Group& group = *ledger.group;
  if (group.account) {
    bool added = false;
    try {
      CoverSet::Delta delta = group.cover.add(file.id, range.first, range.last);
      added = true;
      uint64_t bytes = file.chargeFor(delta, range.last);
      if (bytes) {
        group.account->charge(bytes);
        group.charged += bytes;
      }
    } catch (...) {
      if (added) group.cover.remove(file.id, range.first, range.last);
      removeRecord(node, at);
      throw;
    }
  }
  if (slot->key() != range.key) {
    ledger.index.fill(slot, range.key, range.last, (node->id << kNodeSlotBits) | at);
    return true;
  }
  Rec& older = ledger.nodes->record(slot->ref);
  // The new record's count is on every chunk of the older one, so this frees nothing.
  if (group.account) group.cover.remove(file.id, range.first, older.last);
  older.last = range.last;
  removeRecord(node, at);
  CoverIndex::extend(slot, range.last, slot->ref);
  return false;
}

enum class PinStep : uint8_t {
  DONE,  // The coverage is held: by a record just validated, or one that was already there.
  MISS,  // Some chunk is absent, loading or being freed. No record is left.
  SLOW   // Needs memory only the engine can get: a node, or a larger index. Nothing was changed.
};

// The pin of bytes that are resident, for a ledger that does not hold them yet: record, look, charge,
// publish, all inside one hold of the group's lock. Throws what the pin account's charge throws, and
// MetaFull when the account's cover set cannot grow; either way no record is left.
inline PinStep pinResident(PinLedger& ledger, PinFile& file, const ChunkRange& range) {
  Group& group = *ledger.group;
  group.mu.lock();
  Node* head = ledger.host->head;
  // Whatever needs memory is settled before the record goes in.
  if (!hasRecordRoom(head) || !ledger.index.makeRoom(1)) {
    group.mu.unlock();
    return PinStep::SLOW;
  }
  CoverIndex::Slot* slot = ledger.index.probe(range.key);
  bool fresh = slot->key() != range.key;  // No record of the ledger starts here yet.
  if (!fresh && slot->last() >= range.last) {  // Another thread of the ledger got here first.
    group.mu.unlock();
    return PinStep::DONE;
  }
  bool promised = false;
  if (ledger.parentIndex) {
    if (ledger.parentIndex->covers(range.key, range.last)) {
      group.mu.unlock();
      return PinStep::DONE;
    }
    if (fresh) {  // A new entry needs its place in the parent's index for the day it is adopted.
      if (!ledger.parentIndex->makeRoom(1) || !ledger.parentIndex->promise()) {
        group.mu.unlock();
        return PinStep::SLOW;
      }
      promised = true;
    }
  }
  uint32_t at = appendRecord(head, file.id, range.first, range.last);
  // Append, then look: a coordinator that retires these chunks from here on finds the record.
  bool resident = file.residentOrRescue(range.first, range.last);
  bool kept = false;
  if (!resident) {
    removeRecord(head, at);
  } else {
    try {
      kept = commitRecord(ledger, file, head, at, range, slot);
    } catch (...) {
      if (promised) ledger.parentIndex->unpromise(1);
      group.mu.unlock();
      throw;
    }
  }
  if (promised) {
    if (kept) ++ledger.promises;
    else ledger.parentIndex->unpromise(1);
  }
  group.mu.unlock();
  if (!resident) return PinStep::MISS;
  file.touch(range.first, range.last);
  return PinStep::DONE;
}

// A headroom ticket already protects any resident bytes from reclaim.
inline const char* residentAddress(const PinFile& file, uint64_t start, uint64_t end) noexcept {
  assert(start < end && end <= file.size);
  auto [first, last] = file.protectedChunks(start, end);
  return file.rangeResident(first, last) ? file.base + start : nullptr;
}

// The whole fast path, and the first half of the engine's own tryPin. A view when the ledger holds
// the bytes or they are resident and could be pinned here; nullopt for everything the engine has to
// answer: a miss, a mismatched size, memory that has to be found, a ledger whose pins a test watches.
[[gnu::always_inline]] inline std::optional<ReadView> tryPinInline(
    PinLedger& ledger, PinFile& file, const ReadExtent& extent) {
  if (extent.fileSize() != file.size || file.nodes != ledger.nodes) return std::nullopt;
  uint64_t protectedBytes = extent.protectedLength();
  if (!protectedBytes) return ReadView(file.base + extent.offset(), 0);
  ChunkRange range = chunksOf(file, extent.offset(), protectedBytes);
  if (!ledger.holds(range.key, range.last)) {
    if (!ledger.inlinePins) return std::nullopt;
    try {
      if (pinResident(ledger, file, range) != PinStep::DONE) return std::nullopt;
    } catch (const MetaFull&) {
      return std::nullopt; // The engine answers this with its reclaim attempt.
    }
  }
  return ReadView(file.base + extent.offset(), (size_t)extent.length());
}
inline std::optional<ReadView> tryPinHeadroom(
    const NodeTable* nodes, PinFile& file, const ReadExtent& extent) {
  if (extent.fileSize() != file.size || file.nodes != nodes) return std::nullopt;
  if (!extent.length()) return ReadView(file.base + extent.offset(), 0);
  if (auto* data = residentAddress(file, extent.offset(), extent.end())) return ReadView(data, (size_t)extent.length());
  return std::nullopt;
}

// What the facade keeps beside a FileState and a Ledger to use the inline path. Null when the
// object is not a recorded RangeCache owner. The two must come from the same RangeCache.
PinFile* pinFile(FileState& state) noexcept;
PinLedger* pinLedger(Ledger& ledger) noexcept;

} // namespace luxir::cache
