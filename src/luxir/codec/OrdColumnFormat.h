// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "BlockRuns.h"
#include "LinearFit.h"
#include "LinearPack.h"
#include "luxir/util/encoding.h"

namespace luxir {

struct OrdColumnFormat {
  static constexpr uint32_t BLOCK_SIZE = 4096;
  static constexpr uint32_t BULK_SIZE = 128;
  static constexpr uint8_t BLOCK_SLOPE_SHIFT = 14;
  static constexpr uint8_t SINGLE_FIT_SLOPE_SHIFT = 31;

  // The descriptor of a PREDICTED or RUNS block. In a RUNS block `runs` counts
  // its maximal runs of one ordinal. The payload is then their layout
  // (BlockRuns) and one packed residual per run, against a flat line at the
  // block's lowest ordinal; a block of one run has no payload. A PREDICTED
  // block has one residual per value and `runs` 0.
  struct PredictedBlockInfo {
    uint64_t payloadOffset;
    int64_t intercept;
    int64_t scaledSlope;
    uint8_t bits;
    uint8_t padding = 0;
    uint16_t runs = 0;
    uint8_t reserved[4] = {};
  };
  static_assert(sizeof(PredictedBlockInfo) == 32);

  // Bits per DIRECT value: an entry stores its ordinal less `minOrdinal`, and
  // numTerms is the highest ordinal (zero is reserved).
  static uint8_t directWidth(uint64_t numTerms, uint32_t minOrdinal) noexcept {
    return numTerms > minOrdinal ? (uint8_t)std::bit_width(numTerms - minOrdinal) : 0;
  }

  // Bound on a PREDICTED block's residual width over ordinals 1..numTerms:
  // a constant prediction at the block's lowest ordinal leaves residuals of at
  // most numTerms - 1, whatever ordinal the column starts from.
  static uint8_t predictedWidth(uint64_t numTerms) noexcept {
    return numTerms > 1 ? (uint8_t)std::bit_width(numTerms - 1) : 0;
  }

  // DIRECT values and the maximum payload of PREDICTED values.
  static __uint128_t directBytes(uint64_t count, uint8_t width) noexcept {
    return ceilDiv((__uint128_t)count * width, (__uint128_t)CHAR_BIT);
  }

  // PREDICTED and RUNS block descriptors start immediately after the payload.
  static uint64_t metadataBytes(uint64_t count) noexcept {
    return (count / BLOCK_SIZE + (count % BLOCK_SIZE != 0)) * sizeof(PredictedBlockInfo);
  }

  struct PredictedBlockPlan {
    PredictedBlockInfo info{};
    uint64_t count = 0;
  };

  static int64_t predict(int64_t intercept, int64_t scaledSlope,
                         uint64_t rank, uint8_t slopeShift) {
    return LinearFit::predict(intercept, scaledSlope, rank, slopeShift);
  }

  static int64_t predict(const PredictedBlockInfo& info, uint64_t rank,
                         uint8_t slopeShift = BLOCK_SLOPE_SHIFT) {
    return predict(info.intercept, info.scaledSlope, rank, slopeShift);
  }

  static uint64_t residual(const PredictedBlockInfo& info,
                           uint64_t rank, uint64_t value,
                           uint8_t slopeShift = BLOCK_SLOPE_SHIFT) {
    __int128 result = (__int128)value - predict(info, rank, slopeShift);
    assert(result >= 0 && result <= std::numeric_limits<uint64_t>::max());
    return (uint64_t)result;
  }

  static std::optional<int64_t> endpointSlope(int64_t first, int64_t last,
                                               uint64_t count,
                                               uint8_t slopeShift) {
    return LinearFit::endpointSlope(first, last, count, slopeShift);
  }

  static std::optional<PredictedBlockInfo> finishPlan(
      int64_t intercept, int64_t scaledSlope,
      __int128 minError, __int128 maxError) {
    auto fit = LinearFit::finishPlan(intercept, scaledSlope, minError, maxError);
    if (!fit) return std::nullopt;
    PredictedBlockInfo info{};
    info.intercept = fit->intercept;
    info.scaledSlope = fit->scaledSlope;
    info.bits = fit->bits;
    return info;
  }

  template <class T>
  static std::optional<PredictedBlockInfo> evaluate(
      std::span<const T> values, int64_t intercept, int64_t scaledSlope,
      uint8_t slopeShift) {
    auto fit = LinearFit::evaluate(values, intercept, scaledSlope, slopeShift);
    if (!fit) return std::nullopt;
    PredictedBlockInfo info{};
    info.intercept = fit->intercept;
    info.scaledSlope = fit->scaledSlope;
    info.bits = fit->bits;
    return info;
  }

  template <class T>
  static std::optional<PredictedBlockInfo> planLinearFit(
      std::span<const T> values, uint8_t slopeShift) {
    auto fit = LinearFit::planLinearFit(values, slopeShift);
    if (!fit) return std::nullopt;
    PredictedBlockInfo info{};
    info.intercept = fit->intercept;
    info.scaledSlope = fit->scaledSlope;
    info.bits = fit->bits;
    return info;
  }

  // A PREDICTED value from an untrusted descriptor, wrapping rather than
  // overflowing: the scaled term has magnitude <= 2^61 and the intercept
  // <= 2^63, so adding a uint32 residual cannot wrap a negative result into
  // the legal uint32 range. Only the low word of the shifted product is needed.
  [[gnu::always_inline]] static uint64_t reconstruct(const PredictedBlockInfo& info, uint32_t rank, uint32_t residual) {
    static_assert(BLOCK_SIZE <= 1u << (BLOCK_SLOPE_SHIFT - 2));
    return (uint64_t)(((__int128)rank * info.scaledSlope) >> BLOCK_SLOPE_SHIFT) + (uint64_t)info.intercept + residual;
  }

  // Whether every value at ranks [first, last] of a PREDICTED block lies in
  // [minimum, minimum + range], whatever its residuals: the line is monotonic,
  // so its ends bound the predictions. The descriptor must be checked.
  static bool predictionsInRange(const PredictedBlockInfo& info, uint32_t first, uint32_t last,
                                 uint32_t minimum, uint32_t range) {
    auto at = [&](uint32_t rank) {
      return (__int128)info.intercept + (((__int128)rank * info.scaledSlope) >> BLOCK_SLOPE_SHIFT);
    };
    __int128 low = at(first), high = at(last);
    if (low > high) std::swap(low, high);
    return low >= minimum && high + LinearPack::mask32(info.bits) <= (__int128)minimum + range;
  }

  // Whether a decoded ordinal lies in [minimum, minimum + range].
  [[gnu::always_inline]] static bool ordInRange(uint64_t ordinal, uint32_t minimum, uint32_t range) {
    return ordinal - minimum <= range;
  }

  // Payload bytes of a block of `span` values.
  static uint64_t blockBytes(const PredictedBlockInfo& info, uint64_t span) {
    if (info.runs == 0) return LinearPack::packedByteSize(span, info.bits);
    if (info.runs == 1) return 0;
    return BlockRuns::bytes((uint32_t)span, info.runs) + LinearPack::packedByteSize(info.runs, info.bits);
  }

  // The residual at `rank` of a checked block of `span` values. `payload` is
  // the block's; a 0-bit block does not read it, and a RUNS block is 0-bit
  // exactly when it is one run (invalidBlock). A damaged run layout still
  // selects a residual of the block (BlockRuns::runAt).
  [[gnu::always_inline]] static uint32_t residualAt(const PredictedBlockInfo& info, const char* payload,
                                                    uint32_t span, uint32_t rank, uint32_t mask) {
    if (info.runs != 0) [[unlikely]] return runResidualAt(info, payload, span, rank, mask);
    return info.bits ? LinearPack::select32(payload, rank, info.bits, mask) : 0;
  }

  LUXIR_NOINLINE static uint32_t runResidualAt(const PredictedBlockInfo& info, const char* payload,
                                               uint32_t span, uint32_t rank, uint32_t mask) {
    if (!info.bits) return 0;
    uint32_t run = BlockRuns(payload, span, info.runs).runAt(rank);
    return LinearPack::select32(payload + BlockRuns::bytes(span, info.runs), run, info.bits, mask);
  }

  // Bound on the payload of a RUNS column of `count` values whose residuals
  // take at most `width` bits: every value its own run.
  static __uint128_t runsBytesBound(uint64_t count, uint8_t width) noexcept {
    __uint128_t blocks = ceilDiv((__uint128_t)count, (__uint128_t)BLOCK_SIZE);
    return blocks * (BLOCK_SIZE / BlockRuns::FRAME * sizeof(uint16_t) + 1) + (__uint128_t)count * sizeof(uint16_t)
        + directBytes(count, width);
  }

  // Why the descriptor of a block of `span` values does not fit a payload of
  // `payloadBytes`, or null when it does. `runs` is whether the column is RUNS.
  static const char* invalidBlock(const PredictedBlockInfo& info, uint64_t span, uint64_t payloadBytes,
                                  bool runs = false) {
    if (info.bits > 32 || info.payloadOffset > payloadBytes) return "invalid prediction width or payload offset";
    if (!runs) {
      if (info.runs != 0) return "run count in a prediction block";
    } else if (info.runs == 0 || info.runs > span || info.scaledSlope != 0 || (info.runs == 1) != (info.bits == 0)) {
      return "invalid run count";
    }
    if (blockBytes(info, span) > payloadBytes - info.payloadOffset) {
      return "prediction block exceeds the payload";
    }
    return nullptr;
  }

  // Bounds [lo, hi] on the values of a PREDICTED block of `count` values,
  // from its descriptor alone: the prediction's endpoints, the top one plus
  // the largest residual.
  static std::pair<int64_t, int64_t> blockBounds(const PredictedBlockInfo& info, uint64_t count) {
    int64_t first = predict(info, 0), last = predict(info, count - 1);
    return {std::min(first, last), std::max(first, last) + (int64_t)LinearPack::mask32(info.bits)};
  }

  template <class T>
  static PredictedBlockPlan planBlock(std::span<const T> values) {
    static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>);
    assert(!values.empty() && values.size() <= BLOCK_SIZE);
    auto constant = evaluate(values, (int64_t)values.front(), 0,
                             BLOCK_SLOPE_SHIFT);
    assert(constant);
    auto linear = planLinearFit(values, BLOCK_SLOPE_SHIFT);

    PredictedBlockPlan plan;
    plan.info = linear && linear->bits < constant->bits ? *linear : *constant;
    plan.count = values.size();
    return plan;
  }

  // The descriptor of `values` as a RUNS block, its payload offset unset.
  static PredictedBlockInfo planRuns(std::span<const uint32_t> values) {
    static_assert(BlockRuns::FRAME == BULK_SIZE && BLOCK_SIZE <= BlockRuns::MAX_COUNT);
    assert(!values.empty() && values.size() <= BLOCK_SIZE);
    auto [lowest, highest] = std::ranges::minmax(values);
    PredictedBlockInfo info{};
    info.intercept = lowest;
    info.bits = (uint8_t)std::bit_width(highest - lowest);
    info.runs = (uint16_t)BlockRuns::countRuns(values);
    return info;
  }

  // A RUNS column must average this many values per run. A point read of a
  // run column searches its frame's runs where a direct read is one load, so
  // a column with shorter runs reads slower than direct where readers fetch
  // single values (sorts, top-doc values, sparse domains).
  static constexpr uint64_t MIN_AVERAGE_RUN = 16;

  // Runs of this many values on average (a sorted or clustered column) are
  // worth taking for the run walk alone, as in the numeric planner
  // (NumBlockPlanner::RUNS_LONG_LENGTH).
  static constexpr uint64_t LONG_AVERAGE_RUN = BlockRuns::FRAME;

  // Whether a column of `count` values in `runs` runs, `runsBytes` as RUNS,
  // takes RUNS over the `otherBytes` layout. Long runs may cost a quarter
  // bit per value more: PREDICTED can be nearly empty for them too, with 0-bit
  // blocks where they follow a line (batches of one size). Shorter ones must
  // halve the column. A DIRECT column of no bytes, every doc with the one
  // term, stays: its reads touch no column bytes at all.
  static bool preferRuns(uint64_t count, uint64_t runs, uint64_t runsBytes, uint64_t otherBytes) {
    if (otherBytes == 0) return false;
    if (runs * LONG_AVERAGE_RUN <= count) return runsBytes <= otherBytes + count / 32;
    return runs * MIN_AVERAGE_RUN <= count && runsBytes * 2 <= otherBytes;
  }
};

} // namespace luxir
