// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "OrdColReader.h"
#include "OrdinalReadObserver.h"
#include "luxir/store/ReadScopeAccess.h"

namespace luxir {

// A scalar reader on one typed payload. Only the current logical window is reusable.
// The metadata view outlives the cursor. An exception from ordAt ends the cursor's use.
class OrdColReader::Points::Cursor {
  const Points& points;
  SegmentCore& core;
  ReadScopeAccess& pins;
  std::optional<ReadPart> part; // Opened with the first nonempty window.
  ReadScopeAccess::ItemRead item;
  ReadScopeAccess::ScopedPin local; // Fallback for the active view.
  const ReadPart* fastPart = nullptr; // Set while native binds own the window.
  const char* window = nullptr;
  uint64_t windowStart = 0; // Relative to the payload.
  uint64_t windowEnd = 0; // Exclusive logical end, excluding decoder slack.
  uint32_t mask;
  int64_t lastIndex = -1;
  int32_t lastOrd = 0; // Includes a repeated miss.
  CheckedBlock predictionInfo;

  [[gnu::noinline]] void open() {
    part.emplace(core.part(points.values, PartKind::COLUMN));
    if (core.isCached(points.values)) {
      item.open(pins, part->whole().file(), 1);
    }
  }

  [[gnu::noinline]] const char* replace(uint64_t start, uint64_t bytes, bool attempted) {
    if (!part) open();
    local.reset();
    if (!attempted) {
      if (auto* data = item.tryBindScratch(*part, start, bytes)) {
        fastPart = &*part;
        return data;
      }
    }
    fastPart = nullptr;
    return item.bindScoped(pins, local, *part, start, bytes);
  }

  [[gnu::always_inline]] const char* bind(uint64_t start, uint64_t bytes) {
    uint64_t end = start + bytes;
    if (end <= windowEnd && start >= windowStart) return window + (start - windowStart);
    auto* native = fastPart;
    auto* data = native ? item.tryBindScratch(*native, start, bytes) : nullptr;
    if (!data) [[unlikely]] data = replace(start, bytes, native != nullptr);
    if (!data) [[unlikely]] {
      windowEnd = 0;
      return nullptr;
    }
    window = data;
    windowStart = start;
    windowEnd = end;
    if (auto* observer = ordinalReadObserver.load(std::memory_order_acquire)) [[unlikely]] {
      if (core.isCached(points.values)) (*observer)(part->subrange(start, bytes));
    }
    return data;
  }

  template<bool Predicted>
  [[gnu::always_inline]] int32_t select(uint64_t rank, uint32_t bits, uint64_t payload) {
    uint32_t value = 0;
    if (bits) {
      uint64_t bit = rank * bits;
      uint32_t shift = (uint32_t)bit & 7;
      auto* data = bind(payload + (bit >> 3), (shift + bits + 7) >> 3);
      if (!data) return lastOrd = MISS;
      value = (uint32_t)LinearPack::select64AtBit(data, shift, Predicted ? predictionInfo.mask() : mask);
    }
    if constexpr (Predicted) return lastOrd = points.predictedOrd((uint32_t)rank, predictionInfo, value);
    else return lastOrd = points.checkedDirectOrd(value);
  }

  // A RUNS block binds whole (Points::runWindow).
  [[gnu::noinline]] int32_t selectRun(uint32_t rank) {
    const auto& info = predictionInfo.record();
    uint32_t span = points.blockSpan(predictionInfo.block());
    const char* payload = nullptr;
    if (info.bits) {
      payload = bind(info.payloadOffset, OrdColumnFormat::blockBytes(info, span));
      if (!payload) return lastOrd = MISS;
    }
    return lastOrd = points.predictedOrd(
        rank, predictionInfo, OrdColumnFormat::residualAt(info, payload, span, rank, predictionInfo.mask()));
  }

  [[gnu::always_inline]] int32_t selectPredicted(uint64_t index) {
    if ((int64_t)index == lastIndex) return lastOrd;
    lastIndex = index;
    const auto& info = predictionInfo.record();
    if (points.runs) [[unlikely]] return selectRun(index % BLOCK_SIZE);
    return select<true>(index % BLOCK_SIZE, info.bits, info.payloadOffset);
  }

public:
  static constexpr int32_t MISS = -1;
  class Bound;
  class Selected;

  Cursor(const Points& points, SegmentCore& core, ReadScopeAccess& pins)
      : points(points), core(core), pins(pins), mask(LinearPack::mask32(points.width)) {}

  std::optional<CheckedBlock> prediction() const {
    if (auto* block = predictionInfo.previous()) return *block;
    return {};
  }

  // The record supplies the block coordinate. The caller supplies a rank within it.
  int32_t ordInBlock(const CheckedBlock& block, uint32_t rank) {
    if (rank >= BLOCK_SIZE) [[unlikely]] points.invalid("encoded index outside the prediction block");
    uint64_t index = points.checkedIndex(block.block() * BLOCK_SIZE + rank);
    if (predictionInfo.block() != block.block()) predictionInfo = block;
    return selectPredicted(index);
  }

  [[gnu::always_inline]] int32_t ordAt(int64_t index) {
    uint64_t rank = points.checkedIndex(index);
    if (index == lastIndex) return lastOrd;
    lastIndex = index;
    return select<false>(rank, points.width, 0);
  }
};

class OrdColReader::Points::Cursor::Bound : public Cursor {
  Predictions table; // Metadata remains live for this cursor.

public:
  Bound(SegmentCore& core, ReadScopeAccess& pins, Predictions table)
      : Cursor(table.geometry(), core, pins), table(table) {}

  [[gnu::always_inline]] int32_t ordAt(int64_t index) {
    uint64_t rank = points.checkedIndex(index);
    table.seek(predictionInfo, rank / BLOCK_SIZE);
    return selectPredicted(rank);
  }
};

// The same scratch loan reads a selected record and then its residual payload.
class OrdColReader::Points::Cursor::Selected : public Cursor {
  ReadPart records;
  bool recordMiss = false; // The first record hole leaves the rest of the run to the coordinator.

public:
  Selected(const Points& points, SegmentCore& core, ReadScopeAccess& pins)
      : Cursor(points, core, pins), records(core.part(points.metadataSlice(), PartKind::COLUMN_INDEX)) {}

  bool needsRecord() const { return recordMiss; }

  int32_t ordAt(int64_t index) {
    if (recordMiss) return MISS;
    uint64_t rank = points.checkedIndex(index);
    uint64_t block = rank / BLOCK_SIZE;
    if (predictionInfo.block() != block) {
      if (!part) open();
      windowEnd = 0;
      local.reset();
      uint64_t start = block * sizeof(PredictedBlockInfo);
      auto range = records.subrange(start, sizeof(PredictedBlockInfo));
      auto* bytes = item.tryBindScoped(pins, local, records, start, sizeof(PredictedBlockInfo));
      if (!bytes) {
        recordMiss = true;
        return MISS;
      }
      observeOrdinalRead([&] { return range; });
      predictionInfo = points.decodeRecord(block, ReadView(bytes, sizeof(PredictedBlockInfo)), predictionInfo.previous());
      item.resetScratch();
      local.reset();
    }
    return selectPredicted(rank);
  }
};

} // namespace luxir
