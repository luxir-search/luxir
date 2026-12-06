// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "FieldParts.h"
#include "luxir/codec/NumColumnPoints.h"
#include "luxir/util/screaming.h"

namespace luxir {

// Exact reads of the monotonic end-value ranks of a nonempty field.
class MonotonicPoints {
  field_parts::Slice slice;
  uint64_t split; // Payload bytes before the descriptor suffix.
  uint32_t count; // Number of present documents, not the number of values.
  SegmentReadContext context;

public:
  MonotonicPoints(field_parts::Slice slice, uint32_t count, SegmentReadContext context)
      : slice(slice), count(count), context(context) {
    auto bytes = field_parts::monotonicBlocksBytes(slice, count);
    if (!count || !bytes) context.invalid("invalid monotonic index layout");
    split = *bytes;
  }

  field_parts::Slice descriptors() const { return slice.subSlice(split, slice.bytes - split); }
  field_parts::Slice payload() const { return slice.subSlice(0, split); }

  std::span<const NumBlockInfo> table(ReadView view) const {
    if (view.size() != descriptors().bytes || (uintptr_t)view.data() % alignof(NumBlockInfo)) {
      context.invalid("invalid monotonic descriptor view");
    }
    return {(const NumBlockInfo*)view.data(), view.size() / sizeof(NumBlockInfo)};
  }

  // Emit the endpoints of each selected interval in increasing order, including
  // the terminal endpoint. The first start is implicit and duplicates share reads.
  void endpointRanks(size_t rows, auto&& rankAt, auto&& emit) const {
    if (!rows) return;
    uint32_t next = 0;
    for (size_t i = 0; i < rows; ++i) {
      uint32_t rank = rankAt(i);
      if (rank >= count || (i && rank + 1 < next)) context.invalid("document rank outside monotonic index");
      if (rank && rank - 1 >= next) emit(rank - 1);
      if (rank >= next) emit(rank);
      next = rank + 1;
    }
    if (next < count) emit(count - 1);
  }

  NumericPointBlock block(uint32_t index, const NumBlockInfo& info) const {
    uint64_t base = (uint64_t)index * NumColumnFormat::BLOCK_SIZE;
    if (base >= count) context.invalid("endpoint block outside monotonic index");
    auto size = (uint32_t)std::min<uint64_t>(NumColumnFormat::BLOCK_SIZE, count - base);
    return NumericPointBlock::monotonic(info, size, split, context);
  }

  // Ranks are the increasing, distinct output of endpointRanks. Bind each
  // descriptor once and separate gaps that would otherwise demand extra bytes.
  bool walk(std::span<const uint32_t> ranks, auto&& descriptor, auto&& visit) const {
    constexpr auto blockSize = NumColumnFormat::BLOCK_SIZE;
    for (size_t at = 0; at < ranks.size();) {
      uint32_t index = ranks[at] / blockSize;
      uint32_t base = index * blockSize;
      auto limit = (size_t)screaming::gallopLowerBound((int64_t)at + 1, (int64_t)ranks.size(), base + blockSize,
          [&](int64_t i) { return ranks[i]; });
      const auto& info = descriptor(index);
      auto locator = block(index, info);
      do {
        size_t first = at++;
        uint32_t last = ranks[first] - base + 1;
        while (at < limit && locator.touches(last, ranks[at] - base)) {
          last = ranks[at++] - base + 1;
        }
        if (!visit(index, info, locator.window(ranks[first] - base, last), first, at)) return false;
      } while (at < limit);
    }
    return true;
  }

  class Check {
    const MonotonicPoints& points;
    int64_t limit; // Total number of values in the number column.
    uint32_t prior = 0; // Previous endpoint index plus one, initially E[-1].
    int64_t end = 0;

  public:
    Check(const MonotonicPoints& points, int64_t numValues) : points(points), limit(numValues) {}

    void observe(uint32_t rank, int64_t endpoint) {
      if (rank >= points.count || rank < prior || endpoint < end || endpoint > limit ||
          endpoint - end < rank + 1 - prior) {
        points.context.invalid("invalid monotonic endpoint gap");
      }
      if (rank + 1 == points.count && endpoint != limit) {
        points.context.invalid("last end-value rank differs from the number of values");
      }
      prior = rank + 1;
      end = endpoint;
    }

    void finish() const {
      if (prior != points.count) points.context.invalid("missing terminal endpoint");
    }
  };
};

} // namespace luxir
