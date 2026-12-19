// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

#include "LinearPack.h"
#include "OrdColumnFormat.h"
#include "luxir/store/OutputStream.h"

namespace luxir {

// Collects the distinct values of a column-only string column into a sorted
// dictionary. A value's insertion id is its position in first-seen order;
// finish() sorts the entries and maps each insertion id to its entry ordinal.
// Entries are copied, so values need only live for the call that adds them.
// Adding stops once the entries pass a byte limit, which bounds the memory a
// column that should stay plain can take; builders skip a near-unique column
// before building (DictionarySample).
class StringDictionary {
public:
  // A dictionary never holds more entries, or entry bytes, than this while it is built.
  static constexpr uint64_t MAX_ENTRY_BYTES = 16ull << 20;
  static constexpr uint64_t MAX_ENTRIES = 1ull << 20;
  // Build memory per entry beside its bytes, at its peak: the hash slots just
  // after they double (58), the entry views with vector slack (32), and the
  // order, ordinals and sorted views of finish() (24).
  static constexpr uint64_t ENTRY_OVERHEAD_BYTES = 114;

private:
  static constexpr size_t CHUNK_BYTES = 64 << 10;
  boost::unordered_flat_map<std::string_view, uint32_t> ids;
  std::vector<std::unique_ptr<char[]>> chunks;
  char* chunk = nullptr;  // The chunk shared by short entries.
  size_t chunkUsed = 0;
  size_t chunkSize = 0;
  uint64_t chunkBytes = 0;  // Allocated for entries so far, kept after an overflow.
  std::vector<std::string_view> entries;  // First-seen order, then sorted.
  std::vector<uint32_t> ords;             // Insertion id -> entry ordinal.
  uint64_t distinct = 0;
  uint64_t entryBytes = 0;
  uint64_t limit;
  bool overflowed = false;
  bool sorted = false;

  std::string_view copy(std::string_view value) {
    if (value.empty()) return {};
    char* target;
    if (value.size() > CHUNK_BYTES / 4) {
      // A chunk of its own, so a shared chunk never wastes more than a quarter.
      target = allocate(value.size());
    } else {
      if (chunkSize - chunkUsed < value.size()) {
        chunk = allocate(CHUNK_BYTES);
        chunkSize = CHUNK_BYTES;
        chunkUsed = 0;
      }
      target = chunk + chunkUsed;
      chunkUsed += value.size();
    }
    memcpy(target, value.data(), value.size());
    return {target, value.size()};
  }

  char* allocate(size_t bytes) {
    chunks.push_back(std::make_unique<char[]>(bytes));
    chunkBytes += bytes;
    return chunks.back().get();
  }

public:
  explicit StringDictionary(uint64_t limitBytes) : limit(std::min(limitBytes, MAX_ENTRY_BYTES)) {}

  // The value's insertion id, or nullopt once the entries pass the limit.
  std::optional<uint32_t> add(std::string_view value) {
    assert(!sorted);
    if (overflowed) return std::nullopt;
    if (auto it = ids.find(value); it != ids.end()) return it->second;
    if (value.size() > limit - entryBytes || entries.size() == MAX_ENTRIES) {
      overflowed = true;
      ids = decltype(ids)();
      entries = decltype(entries)();
      chunks = decltype(chunks)();
      return std::nullopt;
    }
    entryBytes += value.size();
    distinct++;
    auto id = (uint32_t)entries.size();
    auto stored = copy(value);
    entries.push_back(stored);
    ids.emplace(stored, id);
    return id;
  }

  // The insertion id of a value added before, if any.
  std::optional<uint32_t> find(std::string_view value) const {
    auto it = ids.find(value);
    if (it == ids.end()) return std::nullopt;
    return it->second;
  }

  bool full() const noexcept { return overflowed; }
  uint64_t size() const noexcept { return distinct; }
  uint64_t bytes() const noexcept { return entryBytes; }
  // The most memory the build has taken, also after it overflowed.
  uint64_t buildBytes() const noexcept { return chunkBytes + distinct * ENTRY_OVERHEAD_BYTES; }

  // Sorts the entries; entry ordinals are valid afterwards.
  void finish() {
    assert(!overflowed && !sorted);
    std::vector<uint32_t> order(entries.size());
    for (uint32_t i = 0; i < order.size(); i++) order[i] = i;
    std::ranges::sort(order, [&](uint32_t a, uint32_t b) { return entries[a] < entries[b]; });
    ords.resize(order.size());
    std::vector<std::string_view> byOrd(order.size());
    for (uint32_t ord = 0; ord < order.size(); ord++) {
      ords[order[ord]] = ord;
      byOrd[ord] = entries[order[ord]];
    }
    entries = std::move(byOrd);
    sorted = true;
  }

  uint32_t ord(uint32_t insertionId) const {
    assert(sorted);
    return ords[insertionId];
  }

  std::span<const std::string_view> sortedEntries() const {
    assert(sorted);
    return entries;
  }

  // The most bytes a dictionary over values of `plainBytes` plain bytes may
  // take, entries and ordinals together, to be written (pays). Building one
  // stops past it too. The one place to tune the threshold.
  static uint64_t budget(uint64_t plainBytes) noexcept { return plainBytes / 2; }

  // Memory a dictionary over values of `plainBytes` bytes, with at most
  // `entries` distinct ones, can take while it is built.
  static uint64_t buildBytesBound(uint64_t plainBytes, uint64_t entries) {
    auto entryBytes = std::min(budget(plainBytes), MAX_ENTRY_BYTES);
    return entryBytes + entryBytes / 3 + CHUNK_BYTES + std::min(entries, MAX_ENTRIES) * ENTRY_OVERHEAD_BYTES;
  }

  // Bytes of the ordinals for `values` values over `entries` entries, at most.
  static uint64_t ordBytesBound(uint64_t values, uint64_t entries) {
    if (entries <= 1) return 0;
    return (uint64_t)OrdColumnFormat::directBytes(values, (uint8_t)std::bit_width(entries - 1))
        + OrdColumnFormat::metadataBytes(values);
  }

  // A dictionary is written when its entries and ordinals fit the budget, at
  // most half the plain value bytes for now. Dictionary reads measure as fast
  // as plain ones or faster, so the threshold is conservative: it keeps the
  // build cost, and merges that rebuild the dictionary, to columns that save
  // much. Columns that would save less stay plain.
  static bool pays(uint64_t entryBytes, uint64_t entries, uint64_t values, uint64_t plainBytes) {
    return entryBytes + ordBytesBound(values, entries) <= budget(plainBytes);
  }
};

// Judges, before a dictionary is built, whether a column is near-unique (ids,
// UUIDs), from a sample spread over the whole column: one 16-value tile in
// every 16, at a position that varies from group to group, so 1/16 of the
// values. A sample of the column's start misjudged columns whose repeats are
// far apart (values cycling through more of them than the start holds). The
// column is near-unique when repeats are rare among the sampled values both
// by count and by bytes (at most 1/64 each). Small columns sample a larger
// share, about MIN_SAMPLE values, and columns of at most 2 * MIN_SAMPLE values
// are not sampled: building their dictionary costs about as much.
// A reader that fetches the column in whole pages asks for longer tiles, so
// the sample reads about its share of the column and not every page.
class DictionarySample {
public:
  static constexpr uint64_t TILE_VALUES = 16;
  static constexpr uint64_t GROUP_TILES = 16;
  static constexpr uint64_t MIN_SAMPLE = 4096;
  // Longer tiles still leave at least this many groups across the column.
  static constexpr uint64_t MIN_GROUPS = 16;

private:
  StringDictionary seen;
  uint64_t groupTiles;  // Tiles per group, one of them sampled.
  uint64_t tileValues;  // Values per tile.
  uint64_t values = 0;
  uint64_t bytes = 0;
  uint64_t repeats = 0;
  uint64_t repeatBytes = 0;

  // The sampled tile of group `group`: fixed per group, so a column samples the same values on every run.
  uint64_t sampledTile(uint64_t group) const noexcept {
    uint64_t x = group + 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return (x ^ (x >> 31)) % groupTiles;
  }

public:
  // A sample of a column of `columnValues` values and `plainBytes` plain bytes.
  // Sampled distinct bytes past the dictionary budget mean the dictionary
  // cannot pay either, which also ends the sample. `tileBytes`, when set,
  // lengthens tiles to about that many plain bytes, within MIN_GROUPS.
  DictionarySample(uint64_t columnValues, uint64_t plainBytes, uint64_t tileBytes = 0)
      : seen(StringDictionary::budget(plainBytes)),
        groupTiles(std::clamp<uint64_t>(columnValues / MIN_SAMPLE, 1, GROUP_TILES)),
        tileValues(TILE_VALUES) {
    if (tileBytes && columnValues) {
      uint64_t valueBytes = std::max<uint64_t>(1, plainBytes / columnValues);
      uint64_t spread = columnValues / (groupTiles * MIN_GROUPS);
      tileValues = std::max(TILE_VALUES, std::min(tileBytes / valueBytes, spread));
    }
  }

  // Whether the column is sampled at all.
  bool active() const noexcept { return groupTiles > 1; }

  // Whether value rank `rank` falls in a sampled tile.
  bool sampled(uint64_t rank) const noexcept {
    uint64_t tile = rank / tileValues;
    return tile % groupTiles == sampledTile(tile / groupTiles);
  }

  // Calls fn(begin, end) for every run of sampled value ranks within [from, to), in order.
  template <typename Fn>
  void forEachRun(uint64_t from, uint64_t to, Fn&& fn) const {
    for (uint64_t tile = from / tileValues; tile * tileValues < to; tile++) {
      if (tile % groupTiles != sampledTile(tile / groupTiles)) continue;
      uint64_t begin = std::max(from, tile * tileValues), end = std::min(to, (tile + 1) * tileValues);
      if (begin < end) fn(begin, end);
    }
  }

  // Adds a sampled value. Returns false once the sample has rejected the
  // column (rejects); later values may then be skipped.
  bool add(std::string_view value) {
    if (seen.full()) return false;
    auto before = seen.size();
    if (!seen.add(value)) return false;
    values++;
    bytes += value.size();
    if (seen.size() == before) {
      repeats++;
      repeatBytes += value.size();
    }
    return true;
  }

  // Whether the column should stay plain, without building its dictionary:
  // it is near-unique, or the sample alone passed the dictionary budget.
  bool rejects() const noexcept {
    return seen.full() || (repeats * 64 < values && repeatBytes * 64 <= bytes);
  }

  // The most memory the sample has taken.
  uint64_t buildBytes() const noexcept { return seen.buildBytes(); }
};

// Streams entry ordinals in value-rank order as OrdColumnFormat predicted
// blocks: every block's packed residuals, then one descriptor per block.
class DictionaryOrdsWriter {
  OutputStream& out;
  uint64_t start;
  std::array<uint32_t, OrdColumnFormat::BLOCK_SIZE> block;
  uint32_t count = 0;
  std::vector<OrdColumnFormat::PredictedBlockInfo> infos;

  void flush() {
    if (count == 0) return;
    auto plan = OrdColumnFormat::planBlock(std::span<const uint32_t>(block.data(), count));
    plan.info.payloadOffset = out.size() - start;
    if (plan.info.bits != 0) {
      LinearPack::Writer writer(out, plan.info.bits);
      for (uint32_t i = 0; i < count; i++) writer.append(OrdColumnFormat::residual(plan.info, i, block[i]));
      writer.finish(false);  // blocks are contiguous; segment files reserve the pad
    }
    infos.push_back(plan.info);
    count = 0;
  }

public:
  explicit DictionaryOrdsWriter(OutputStream& out) : out(out), start(out.size()) {}

  void add(uint32_t ord) {
    block[count++] = ord;
    if (count == OrdColumnFormat::BLOCK_SIZE) flush();
  }

  void finish() {
    flush();
    for (const auto& info : infos) out.write(&info, sizeof(info));
  }
};

} // namespace luxir
