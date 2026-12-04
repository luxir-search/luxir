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
  std::optional<Predictions> predictions; // Bound to durable metadata for the run.
  std::optional<ReadPart> part; // Opened with the first nonempty window.
  ReadScopeAccess::ItemRead item;
  const char* window = nullptr;
  uint64_t windowStart = 0; // Relative to the payload.
  uint64_t windowEnd = 0; // Exclusive logical end, excluding decoder slack.
  uint32_t mask;
  int32_t lastDoc = -1;
  int32_t lastOrd = 0; // Includes a repeated miss.
  uint32_t predictionBlock = UINT32_MAX; // The last validated metadata record.
  PredictedBlockInfo predictionInfo{};

  [[gnu::noinline]] void open() {
    part.emplace(core.part(points.values, PartKind::COLUMN));
    if (core.isCached(points.values)) item.open(pins, part->whole().file(), 1);
  }

  [[gnu::noinline]] const char* pin(uint64_t start, uint64_t bytes) {
    auto view = pins.tryPin(part->subrange(start, bytes));
    if (!view) return nullptr;
    if (view->size() != bytes || !view->data()) [[unlikely]] {
      throw std::out_of_range("ordinal point view does not match its extent");
    }
    return view->data();
  }

  [[gnu::always_inline]] const char* bind(uint64_t start, uint64_t bytes) {
    uint64_t end = start + bytes;
    if (end <= windowEnd && start >= windowStart) return window + (start - windowStart);
    if (!part) [[unlikely]] open();
    auto* data = item.tryBindScratch(*part, start, bytes, [&] { return pin(start, bytes); });
    window = data;
    windowStart = start;
    windowEnd = data ? end : 0;
    if (data) {
      if (auto* observer = ordinalReadObserver.load(std::memory_order_acquire)) [[unlikely]] {
        if (core.isCached(points.values)) (*observer)(part->subrange(start, bytes));
      }
    }
    return data;
  }

public:
  static constexpr int32_t MISS = -1;

  Cursor(const Points& points, SegmentCore& core, ReadScopeAccess& pins, ReadView metadata)
      : points(points), core(core), pins(pins), mask(LinearPack::mask32(points.width)) {
    if (points.predicted()) predictions.emplace(points.bindMetadata(metadata));
  }

  const PredictedBlockInfo& prediction() const { return predictionInfo; }

  template<bool Predicted>
  [[gnu::always_inline]] int32_t ordAt(int32_t doc) {
    assert(doc >= 0 && (uint64_t)doc < points.count);
    if (doc == lastDoc) return lastOrd;
    uint64_t rank = doc;
    uint64_t payload = 0;
    uint32_t bits = points.width;
    if constexpr (Predicted) {
      uint32_t block = (uint32_t)doc / BLOCK_SIZE;
      if (block != predictionBlock) {
        predictionInfo = predictions->blockAt(block);
        predictionBlock = block;
        mask = LinearPack::mask32(predictionInfo.bits);
      }
      bits = predictionInfo.bits;
      payload = predictionInfo.payloadOffset;
      rank %= BLOCK_SIZE;
    }
    uint32_t value = 0;
    if (bits) {
      uint64_t bit = rank * bits;
      uint32_t shift = (uint32_t)bit & 7;
      auto* data = bind(payload + (bit >> 3), (shift + bits + 7) >> 3);
      if (!data) {
        lastDoc = doc;
        return lastOrd = MISS;
      }
      value = (uint32_t)LinearPack::select64AtBit(data, shift, mask);
    }
    lastDoc = doc;
    if constexpr (Predicted) return lastOrd = points.predictedOrd(doc, predictionInfo, value);
    else return lastOrd = points.checkedOrd(value);
  }
};

} // namespace luxir
