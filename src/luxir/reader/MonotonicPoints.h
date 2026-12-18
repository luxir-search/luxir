// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "FieldParts.h"
#include "luxir/codec/NumColumnPoints.h"
#include "luxir/util/screaming.h"

namespace luxir {

// Exact reads of a monotonic column of value ends or byte ends.
template<class Rank>
class MonotonicPoints {
  field_parts::Slice slice;
  uint64_t split; // Payload bytes before the descriptor suffix.
  Rank count;
  SegmentReadContext context;

public:
  enum class Increment : uint8_t { ZERO = 0, ONE = 1 };

  static bool validGap(uint64_t ranks, int64_t from, int64_t to, Increment increment) {
    return to >= from && (increment == Increment::ZERO || (uint64_t)(to - from) >= ranks);
  }

  MonotonicPoints(field_parts::Slice slice, Rank count, SegmentReadContext context)
      : slice(slice), count(count), context(context) {
    if (!count || count > (uint64_t)INT64_MAX) context.invalid("invalid monotonic index count");
    auto bytes = field_parts::monotonicBlocksBytes(slice, (int64_t)count);
    if (!bytes) context.invalid("invalid monotonic index layout");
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
    Rank next = 0;
    for (size_t i = 0; i < rows; ++i) {
      Rank rank = rankAt(i);
      if (rank >= count || (i && rank + 1 < next)) context.invalid("document rank outside monotonic index");
      if (rank && rank - 1 >= next) emit(rank - 1);
      if (rank >= next) emit(rank);
      next = rank + 1;
    }
    if (next < count) emit(count - 1);
  }

  uint64_t descriptorOffset(Rank index) const {
    if (index > (count - 1) / NumColumnFormat::BLOCK_SIZE) context.invalid("endpoint block outside monotonic index");
    return (uint64_t)index * sizeof(NumBlockInfo);
  }

  NumericPointBlock block(Rank index, const NumBlockInfo& info) const {
    if (index > (count - 1) / NumColumnFormat::BLOCK_SIZE) context.invalid("endpoint block outside monotonic index");
    Rank base = index * NumColumnFormat::BLOCK_SIZE;
    auto size = (uint32_t)std::min<uint64_t>(NumColumnFormat::BLOCK_SIZE, count - base);
    return NumericPointBlock::monotonic(info, size, split, context);
  }

  // Ranks are the increasing, distinct output of endpointRanks. Bind each
  // descriptor once and separate gaps that would otherwise demand extra bytes.
  struct NoPoll { void operator()(size_t) const {} };

  template<class Poll = NoPoll>
  bool walk(std::span<const Rank> ranks, auto&& descriptor, auto&& visit, Poll poll = {}) const {
    constexpr auto blockSize = NumColumnFormat::BLOCK_SIZE;
    for (size_t at = 0; at < ranks.size();) {
      Rank index = ranks[at] / blockSize;
      Rank base = index * blockSize;
      auto limit = (size_t)screaming::gallopLowerBound((int64_t)at + 1, (int64_t)ranks.size(), (uint64_t)base + blockSize,
          [&](int64_t i) { return ranks[i]; });
      const auto& info = descriptor(index);
      auto locator = block(index, info);
      do {
        size_t first = at++;
        poll(first);
        uint32_t last = (uint32_t)(ranks[first] - base + 1);
        while (at < limit && locator.touches(last, (uint32_t)(ranks[at] - base))) {
          poll(at);
          last = (uint32_t)(ranks[at++] - base + 1);
        }
        if (!visit(index, info, locator.window((uint32_t)(ranks[first] - base), last), first, at)) return false;
      } while (at < limit);
    }
    return true;
  }

  class Check {
    const MonotonicPoints& points;
    int64_t limit; // Total values or bytes.
    Increment increment;
    Rank prior = 0; // Previous endpoint index plus one, initially E[-1].
    int64_t end = 0;

  public:
    Check(const MonotonicPoints& points, int64_t limit, Increment increment)
        : points(points), limit(limit), increment(increment) {}

    void observe(Rank rank, int64_t endpoint) {
      if (rank >= points.count || rank < prior || endpoint > limit ||
          !validGap(rank + 1 - prior, end, endpoint, increment)) {
        points.context.invalid("invalid monotonic endpoint gap");
      }
      if (rank + 1 == points.count && endpoint != limit) {
        points.context.invalid(increment == Increment::ONE ? "last end-value rank differs from the number of values"
                                                           : "last byte end differs from the byte length");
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
