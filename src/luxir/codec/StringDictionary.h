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
// column that should stay plain can take; builders also stop early on a
// near-unique column (nearUnique).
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

  // Whether the values seen so far look near-unique (ids, UUIDs), which ends a
  // build early. It checks once, after the first max(4096, values / 16) of
  // `values` values, and stops only when nearly all of them were distinct. A
  // looser rule misfires: values drawn uniformly from n/4 distinct ones pay,
  // yet more than 7/8 of the first n/16 are distinct.
  bool nearUnique(uint64_t seen, uint64_t values) const noexcept {
    return seen == std::max<uint64_t>(4096, values / 16) && size() * 64 > seen * 63;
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
