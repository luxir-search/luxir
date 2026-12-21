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

#include "LinearFit.h"
#include "LinearPack.h"
#include "luxir/util/encoding.h"

namespace luxir {

struct OrdColumnFormat {
  static constexpr uint32_t BLOCK_SIZE = 4096;
  static constexpr uint32_t BULK_SIZE = 128;
  static constexpr uint8_t BLOCK_SLOPE_SHIFT = 14;
  static constexpr uint8_t SINGLE_FIT_SLOPE_SHIFT = 31;

  struct PredictedBlockInfo {
    uint64_t payloadOffset;
    int64_t intercept;
    int64_t scaledSlope;
    uint8_t bits;
    uint8_t padding[7] = {};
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

  // PREDICTED block descriptors start immediately after the payload.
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

  // Why the descriptor of a PREDICTED block of `span` values does not fit a
  // payload of `payloadBytes`, or null when it does.
  static const char* invalidBlock(const PredictedBlockInfo& info, uint64_t span, uint64_t payloadBytes) {
    if (info.bits > 32 || info.payloadOffset > payloadBytes) return "invalid prediction width or payload offset";
    if (LinearPack::packedByteSize(span, info.bits) > payloadBytes - info.payloadOffset) {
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
};

} // namespace luxir
