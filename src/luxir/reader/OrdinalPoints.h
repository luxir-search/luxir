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
  const char* window = nullptr;
  uint64_t windowStart = 0; // Relative to the payload.
  uint64_t windowEnd = 0; // Exclusive logical end, excluding decoder slack.
  uint32_t mask;
  int64_t lastIndex = -1;
  int32_t lastOrd = 0; // Includes a repeated miss.
  std::optional<CheckedBlock> predictionInfo; // Owns the last validated record.

  [[gnu::noinline]] void open() {
    part.emplace(core.part(points.values, PartKind::COLUMN));
    if (core.isCached(points.values)) item.open(pins, part->whole().file(), 1);
  }

  [[gnu::noinline]] const char* pin(uint64_t start, uint64_t bytes) {
    auto view = pins.tryPin(part->subrange(start, bytes));
    if (!view) return nullptr;
    if (view->size() != bytes || !view->data()) [[unlikely]] {
      points.invalid("ordinal point view does not match its extent");
    }
    return view->data();
  }

  [[gnu::always_inline]] const char* bind(uint64_t start, uint64_t bytes) {
    uint64_t end = start + bytes;
    if (end <= windowEnd && start >= windowStart) return window + (start - windowStart);
    if (!part) [[unlikely]] open();
    auto* data = item.tryBindScratch(*part, start, bytes, [&] { return pin(start, bytes); });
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
      value = (uint32_t)LinearPack::select64AtBit(data, shift, mask);
    }
    if constexpr (Predicted) return lastOrd = points.predictedOrd((uint32_t)rank, *predictionInfo, value);
    else return lastOrd = points.checkedOrd(value);
  }

  void use(const CheckedBlock& block) {
    predictionInfo = block;
    mask = LinearPack::mask32(block.record().bits);
  }

public:
  static constexpr int32_t MISS = -1;
  class Bound;

  Cursor(const Points& points, SegmentCore& core, ReadScopeAccess& pins)
      : points(points), core(core), pins(pins), mask(LinearPack::mask32(points.width)) {}

  const std::optional<CheckedBlock>& prediction() const { return predictionInfo; }

  // The record supplies the block coordinate. The caller supplies a rank within it.
  int32_t ordInBlock(const CheckedBlock& block, uint32_t rank) {
    if (rank >= BLOCK_SIZE) [[unlikely]] points.invalid("encoded index outside the prediction block");
    uint64_t index = points.checkedIndex(block.block() * BLOCK_SIZE + rank);
    if ((int64_t)index == lastIndex) return lastOrd;
    lastIndex = index;
    if (!predictionInfo || predictionInfo->block() != block.block()) use(block);
    return select<true>(rank, block.record().bits, block.record().payloadOffset);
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
    if (index == lastIndex) return lastOrd;
    lastIndex = index;
    uint64_t block = rank / BLOCK_SIZE;
    if (!predictionInfo || block != predictionInfo->block()) {
      use(table.blockAt(block, predictionInfo ? &*predictionInfo : nullptr));
    }
    const auto& info = predictionInfo->record();
    return select<true>(rank % BLOCK_SIZE, info.bits, info.payloadOffset);
  }
};

} // namespace luxir
