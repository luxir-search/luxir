// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "NumColumn.h"
#include "luxir/reader/ReaderErrors.h"

namespace luxir {

class NumericPointBlock {
  const NumBlockInfo& info; // Borrowed from the descriptor table.
  uint32_t count; // Includes the short final block's actual value count.

public:
  NumericPointBlock(const NumBlockInfo& info, uint32_t count, uint64_t payloadBytes,
                    const SegmentReadContext& context)
      : info(info), count(count) {
    if (!info.forPacked() && info.bits() != NumBlockInfo::RAW_BITS) {
      context.invalid("invalid numeric block width");
    }
    if (!info.gcd) context.invalid("invalid numeric block GCD");
    auto offset = info.payloadOffset();
    if (offset > payloadBytes || encodedNumericBlockBytes(info, count) > payloadBytes - offset) {
      context.invalid("numeric block exceeds its encoded column");
    }
  }

  static NumericPointBlock monotonic(const NumBlockInfo& info, uint32_t count, uint64_t payloadBytes,
                                    const SegmentReadContext& context) {
    if (info.gcd != 1) context.invalid("invalid monotonic endpoint block encoding");
    return NumericPointBlock(info, count, payloadBytes, context);
  }

  uint64_t payloadOffset() const { return info.payloadOffset(); }

  static uint64_t blockBase(uint64_t rank) {
    return rank - rank % NumColumnFormat::BLOCK_SIZE;
  }

  // The exclusive end and next sorted rank belong to the same validated block.
  bool touches(uint32_t end, uint32_t next) const {
    assert(end <= count && next < count);
    if (next <= end) return true;
    auto bits = info.bits();
    return info.forPacked() && (next * bits >> 3) <= LinearPack::packedByteSize(end, bits);
  }

  LinearPack::Window window(uint32_t first, uint32_t end) const {
    assert(first < end && end <= count);
    if (info.forPacked()) return LinearPack::window(count, first, end, info.bits());
    return {first, end, first * sizeof(int64_t), (end - first) * sizeof(int64_t), info.bits(), 0};
  }

  void decode(ReadView bytes, const LinearPack::Window& window, auto&& ranks) const {
    decode(info, bytes, window, ranks);
  }

  // The planner has already checked the descriptor and built the window.
  static void decode(const NumBlockInfo& info, ReadView bytes, const LinearPack::Window& window, auto&& ranks) {
    if (info.forPacked()) {
      auto packed = window.bind(bytes);
      ranks([&](uint32_t rank) { return NumColumn::reconstruct(info, rank, packed.select64(rank)); });
    } else {
      ranks([&](uint32_t rank) { return loadUnaligned<int64_t>(bytes.data() + (rank - window.first) * sizeof(int64_t)); });
    }
  }
};

} // namespace luxir
