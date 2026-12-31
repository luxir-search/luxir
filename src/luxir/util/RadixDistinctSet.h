// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <memory_resource>
#include <vector>
#include <boost/unordered/unordered_flat_set.hpp>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#include "luxir/util/luxir_util.h"

namespace luxir {

// Nonzero replaces the distinct-key count at which a set switches to buffers,
// so tests reach the partitioned path with small inputs.
inline size_t radixDistinctSpillForTests = 0;

// Exact distinct-key state that workers fill independently and then union.
//
// A worker starts with one hash set. Once that set outgrows the cache, its
// keys move into PARTS append-only buffers chosen by hash bits, and later
// keys are appended without hashing into a large table. Buffers are
// deduplicated as they grow; if that shows the stream repeating, they fold
// back into one set for good. Merging two states appends buffers, then
// checks them as inserts do. The distinct keys are produced at the
// end, one partition at a time: each partition's set stays cache-sized, and
// partitions are independent, so a merged state builds them in parallel.
//
// Compared with one set per worker unioned pairwise, this avoids the serial
// insert of every key into an ever larger table on the merging thread, and
// the rehash peaks of that table.
//
// K must be trivially copyable. Buffers may hold duplicates; every consumer
// either deduplicates (forEachDistinct, distinctCount) or tolerates them
// (forEachEntry).
template <typename K, typename Hash = boost::hash<K>>
class RadixDistinctSet {
public:
  using Set = boost::unordered_flat_set<K, Hash, std::equal_to<K>, std::pmr::polymorphic_allocator<K>>;
  static constexpr uint32_t BITS = 10;
  static constexpr size_t PARTS = (size_t)1 << BITS;
  // Smallest buffer that is checked for duplicates.
  static constexpr uint32_t MIN_CHECK = 256;

private:
  using Buffer = std::pmr::vector<K>;
  // Distinct keys in the first set before it switches to buffers. A set
  // this size (8 MiB of int64 keys) still merges and absorbs repeats well,
  // so medium-cardinality streams that repeat across workers stay sets.
  static constexpr size_t SPILL = (size_t)1 << 19;
  // A buffer is deduplicated in place when it grows to GROWTH times the
  // keys it kept at the last check, so duplicates stay within GROWTH times
  // the distinct keys. A check that finds almost no duplicates waits longer
  // (UNIQUE_GROWTH): a unique stream pays little for checks it does not
  // need, while a stream that starts repeating is checked, and folds, soon.
  static constexpr uint32_t GROWTH = 4;
  static constexpr uint32_t UNIQUE_GROWTH = 8;
  // Partitions whose compaction removed at least half their entries before
  // the buffers fold back into one set: the stream repeats after all, and a
  // set absorbs repeats without storing them.
  static constexpr size_t FOLD_AFTER = PARTS / 16;

  std::pmr::memory_resource* resource;
  Set first;
  size_t spillAt = radixDistinctSpillForTests ? radixDistinctSpillForTests : SPILL;
  std::pmr::vector<Buffer> parts;
  std::pmr::vector<uint32_t> checkAt;
  size_t buffered = 0;
  size_t repeatingParts = 0;
  bool merged = false;

  static size_t partition(const K& key) {
    uint64_t x = (uint64_t)Hash{}(key);
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (size_t)(x >> (64 - BITS));
  }

  [[gnu::cold, gnu::noinline]] void spill() {
    if (!parts.empty()) return;
    parts.resize(PARTS); // uses-allocator construction: each buffer draws from resource
    checkAt.assign(PARTS, UINT32_MAX);
    for (const auto& key : first) append(key);
    Set(resource).swap(first);
    for (size_t p = 0; p < PARTS; p++) checkAt[p] = threshold(parts[p].size());
  }

  static uint32_t threshold(size_t size, uint32_t growth = GROWTH) {
    return (uint32_t)std::clamp<size_t>(size * growth, MIN_CHECK, UINT32_MAX);
  }

  void append(const K& key) {
    size_t p = partition(key);
    auto& buffer = parts[p];
    buffer.push_back(key);
    buffered++;
    if (buffer.size() >= checkAt[p]) [[unlikely]] compact(p);
  }

  // Keeps the buffered path out of callers' set-insert loops.
  [[gnu::noinline]] void appendOutOfLine(const K& key) { append(key); }

  [[gnu::cold, gnu::noinline]] void compact(size_t p) {
    auto& buffer = parts[p];
    size_t before = buffer.size();
    Set distinct(buffer.begin(), buffer.end(), 0, Hash{}, std::equal_to<K>{}, resource);
    if (distinct.size() * 2 > before) {
      checkAt[p] = threshold(before, distinct.size() * 8 > before * 7 ? UNIQUE_GROWTH : GROWTH);
      return;
    }
    buffer.assign(distinct.begin(), distinct.end());
    buffered -= before - buffer.size();
    if (++repeatingParts >= FOLD_AFTER) { fold(); return; }
    checkAt[p] = threshold(buffer.size());
  }

  // Returns to a single set for good.
  [[gnu::cold, gnu::noinline]] void fold() {
    Set all(resource);
    all.reserve(buffered / 2); // buffers hold up to GROWTH copies per key
    for (const auto& buffer : parts) all.insert(buffer.begin(), buffer.end());
    first.swap(all);
    decltype(parts)(resource).swap(parts);
    decltype(checkAt)(resource).swap(checkAt);
    buffered = 0;
    spillAt = SIZE_MAX;
  }

  template <typename F>
  void eachPart(bool parallel, F&& f) const {
    if (parallel) {
      oneapi::tbb::this_task_arena::isolate([&] {
        oneapi::tbb::parallel_for(size_t(0), PARTS, [&](size_t p) { f(p); });
      });
    } else for (size_t p = 0; p < PARTS; p++) f(p);
  }

public:
  explicit RadixDistinctSet(std::pmr::memory_resource* resource = std::pmr::get_default_resource())
      : resource(resource), first(resource), parts(resource), checkAt(resource) {}

  // Inlined into callers' collection loops, as the plain set insert was.
  LUXIR_INLINE void insert(const K& key) {
    if (!parts.empty()) [[unlikely]] { appendOutOfLine(key); return; }
    if (first.insert(key).second && first.size() >= spillAt) [[unlikely]] spill();
  }

  // Adds other's keys to this state. Callers pass the larger state as
  // `this`; entries() is the size to compare.
  void merge(const RadixDistinctSet& other) {
    if (other.empty()) return;
    merged = true;
    if (parts.empty()) {
      // Two sets merge as sets, as does any state that folded. A partitioned
      // input keeps the union partitioned for the parallel distinct pass.
      bool partitionUnion = spillAt != SIZE_MAX && !other.parts.empty();
      if (!partitionUnion) {
        first.insert(other.first.begin(), other.first.end());
        for (const auto& buffer : other.parts) first.insert(buffer.begin(), buffer.end());
        return;
      }
      spill();
    }
    // Bulk appends skip compaction checks: appending must not fold mid-loop.
    for (const auto& key : other.first) {
      parts[partition(key)].push_back(key);
      buffered++;
    }
    if (!other.parts.empty()) for (size_t p = 0; p < PARTS; p++) {
      parts[p].insert(parts[p].end(), other.parts[p].begin(), other.parts[p].end());
      buffered += other.parts[p].size();
    }
    // Now run the checks the appends skipped. Workers that saw the same keys
    // would otherwise leave one copy per worker in the union.
    for (size_t p = 0; p < PARTS && !parts.empty(); p++) {
      if (parts[p].size() >= checkAt[p]) compact(p);
    }
  }

  // Keys held, counting duplicates still in buffers.
  size_t entries() const { return first.size() + buffered; }
  bool empty() const { return entries() == 0; }

  void swap(RadixDistinctSet& other) {
    assert(resource == other.resource);
    first.swap(other.first);
    std::swap(spillAt, other.spillAt);
    parts.swap(other.parts);
    checkAt.swap(other.checkAt);
    std::swap(buffered, other.buffered);
    std::swap(repeatingParts, other.repeatingParts);
    std::swap(merged, other.merged);
  }

  // Every held key, duplicates included, on the calling thread.
  template <typename F>
  void forEachEntry(F&& f) const {
    for (const auto& key : first) f(key);
    for (const auto& buffer : parts) for (const auto& key : buffer) f(key);
  }

  // Calls f(const Set&) once per partition with that partition's distinct
  // keys; the sets are disjoint. A merged state runs the partitions on the
  // current task arena, so f may run concurrently with itself.
  template <typename F>
  void forEachDistinct(F&& f) const {
    if (parts.empty()) { f(first); return; }
    eachPart(merged, [&](size_t p) {
      const auto& buffer = parts[p];
      if (buffer.empty()) return;
      Set distinct(buffer.begin(), buffer.end(), 0, Hash{}, std::equal_to<K>{}, resource);
      f(distinct);
    });
  }

  size_t distinctCount() const {
    if (parts.empty()) return first.size();
    std::atomic<size_t> total = 0;
    forEachDistinct([&](const Set& distinct) { total.fetch_add(distinct.size(), std::memory_order_relaxed); });
    return total.load();
  }

  bool partitioned() const { return !parts.empty(); }
};

} // namespace luxir
