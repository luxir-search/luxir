// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

#include "LinearFit.h"
#include "LinearPack.h"
#include "luxir/util/encoding.h"
#include "luxir/util/luxir_util.h"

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

  // Ordinal zero is reserved, so numTerms is the highest encoded ordinal.
  static uint8_t width(uint64_t numTerms) noexcept { return (uint8_t)std::bit_width(numTerms); }

  // DIRECT values and the maximum payload of PREDICTED values.
  static __uint128_t directBytes(uint64_t count, uint8_t width) noexcept {
    return ceilDiv((__uint128_t)count * width, (__uint128_t)CHAR_BIT);
  }

  // A RUNS block's descriptor: its layout and run values start at
  // payloadOffset; run r's ordinal is base plus the r-th `bits`-wide packed
  // value (base itself when bits is 0).
  struct RunBlockInfo {
    uint64_t payloadOffset;
    uint32_t base;
    uint16_t runs;
    uint8_t bits;
    uint8_t padding = 0;
  };
  static_assert(sizeof(RunBlockInfo) == 16);

  static uint64_t blockCount(uint64_t count) noexcept {
    return count / BLOCK_SIZE + (count % BLOCK_SIZE != 0);
  }

  // PREDICTED and RUNS block descriptors start immediately after the payload.
  static uint64_t metadataBytes(uint64_t count, bool runs = false) noexcept {
    return blockCount(count) * (runs ? sizeof(RunBlockInfo) : sizeof(PredictedBlockInfo));
  }

  // The run structure of one RUNS block: its values as maximal runs of one
  // ordinal. Layout, all unaligned little-endian uint16:
  //   frames(count) entries: the run that holds each FRAME-aligned rank, a
  //     skip table that bounds a point read's search to one frame's runs
  //   runs entries: each run's end rank (exclusive), ascending, the last count
  // then the run values, packed. The layout matches the numeric run block's,
  // so the two can share one implementation.
  class BlockRuns {
    const char* data = nullptr;
    uint32_t count = 0;
    uint32_t runs = 0;

    uint32_t first(uint32_t frame) const {
      return loadUnaligned<uint16_t>(data + frame * sizeof(uint16_t));
    }

  public:
    static constexpr uint32_t FRAME = BULK_SIZE;

    static uint32_t frames(uint32_t count) { return (count + FRAME - 1) / FRAME; }

    static uint64_t bytes(uint32_t count, uint32_t runs) {
      return (uint64_t)(frames(count) + runs) * sizeof(uint16_t);
    }

    BlockRuns() = default;
    BlockRuns(const char* data, uint32_t count, uint32_t runs)
        : data(data), count(count), runs(runs) {
      assert(count > 0 && count <= BLOCK_SIZE && runs > 0 && runs <= count);
    }

    uint32_t size() const { return runs; }

    // Run r holds ranks [begin(r), end(r)).
    uint32_t end(uint32_t run) const {
      assert(run < runs);
      return loadUnaligned<uint16_t>(data + (frames(count) + run) * sizeof(uint16_t));
    }

    uint32_t begin(uint32_t run) const { return run == 0 ? 0 : end(run - 1); }

    // The run holding `rank`: from the run holding its frame's first rank, a
    // scan of the next few run ends (one or two on average once runs average
    // MIN_AVERAGE_RUN values), then a bisection for a frame of many short
    // runs.
    uint32_t runAt(uint32_t rank) const {
      assert(rank < count);
      uint32_t lo = first(rank / FRAME);
      for (uint32_t i = 0; i < 8; i++, lo++) {
        if (end(lo) > rank) return lo;
      }
      uint32_t hi = runs - 1;
      while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (end(mid) <= rank) lo = mid + 1;
        else hi = mid;
      }
      return lo;
    }

    // Writer side: appends the layout of `values` to `out`, and each run's
    // value to `runValues`.
    template <class T>
    static void encode(std::span<const T> values, std::vector<char>& out,
                       std::vector<T>& runValues) {
      assert(!values.empty() && values.size() <= BLOCK_SIZE);
      uint32_t n = (uint32_t)values.size();
      runValues.clear();
      std::vector<uint16_t> ends;
      std::vector<uint16_t> firsts(frames(n));
      for (uint32_t i = 0; i < n; i++) {
        if (i == 0 || values[i] != values[i - 1]) {
          if (i > 0) ends.push_back((uint16_t)i);
          runValues.push_back(values[i]);
        }
        if (i % FRAME == 0) firsts[i / FRAME] = (uint16_t)(runValues.size() - 1);
      }
      ends.push_back((uint16_t)n);
      size_t at = out.size();
      out.resize(at + (firsts.size() + ends.size()) * sizeof(uint16_t));
      memcpy(out.data() + at, firsts.data(), firsts.size() * sizeof(uint16_t));
      memcpy(out.data() + at + firsts.size() * sizeof(uint16_t), ends.data(),
             ends.size() * sizeof(uint16_t));
    }
  };

  // What one block costs as runs: its run count and the range of its run
  // values, gathered in the planning pass.
  struct RunBlockPlan {
    uint32_t count = 0;
    uint32_t runs = 0;
    uint32_t min = UINT32_MAX;
    uint32_t max = 0;

    uint8_t bits() const { return (uint8_t)std::bit_width(max - min); }

    // Descriptor, layout and packed run values.
    uint64_t bytes() const {
      return sizeof(RunBlockInfo) + BlockRuns::bytes(count, runs)
          + LinearPack::packedByteSize(runs, bits());
    }
  };

  template <class T>
  static RunBlockPlan planRuns(std::span<const T> values) {
    assert(!values.empty() && values.size() <= BLOCK_SIZE);
    RunBlockPlan plan;
    plan.count = (uint32_t)values.size();
    T previous = values[0];
    plan.runs = 1;
    plan.min = plan.max = (uint32_t)previous;
    for (size_t i = 1; i < values.size(); i++) {
      T value = values[i];
      if (value != previous) {
        plan.runs++;
        plan.min = std::min(plan.min, (uint32_t)value);
        plan.max = std::max(plan.max, (uint32_t)value);
        previous = value;
      }
    }
    return plan;
  }

  // A RUNS column must average this many values per run. A point read of a
  // run column searches its frame's runs where a direct read is one load, so
  // a column with shorter runs reads slower than direct where readers fetch
  // single values (sorts, top-doc values, sparse domains); the bound keeps
  // the search to one or two candidates on average.
  static constexpr uint64_t MIN_AVERAGE_RUN = 16;

  // Whether a column of `count` values in `runs` runs, `runsBytes` as RUNS,
  // takes RUNS over the `otherBytes` layout: long runs on average, and at
  // most half the size, so no column grows and a run walk visits at most a
  // sixteenth as many runs as values.
  static bool preferRuns(uint64_t count, uint64_t runs, uint64_t runsBytes,
                         uint64_t otherBytes) {
    return runs * MIN_AVERAGE_RUN <= count && runsBytes * 2 <= otherBytes;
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
