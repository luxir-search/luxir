// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <expected>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "LinearFit.h"
#include "Codec.h"
#include "luxir/util/encoding.h"
#include "luxir/util/NumericUtils.h"

namespace luxir {

// Naturally aligned, and read in place off the mapping: every writer 8-aligns
// the block-meta array (NumColumnWriter::finish), and every reader asserts it
// on construction.  Anything that relocates a finished column has to preserve
// that - OrdMap appends columns into one buffer and pads to 8 for exactly this
// reason.  Do not make this LUXIR_UNALIGNED to paper over a new relocator;
// pad the relocator instead, or the assert will point at it.
struct NumBlockInfo {
  // Payload offset in the low 56 bits, packed width in the top 8. One load
  // yields both, and it lands the descriptor on 32 bytes: two per cache line,
  // never straddling one, indexed by a shift. 2^56 bytes of payload per column
  // is not a limit anything can reach.
  //
  // A general block can use gcd and scaledSlope together - a sorted
  // day-granularity date column is a ramp over values sharing a divisor - so
  // the two are separate fields. Monotonic columns pin gcd to 1 and
  // NumColumnT<false> never reads it.
  uint64_t offsetAndBits = 0;
  uint64_t baseBits = 0;
  uint64_t gcd = 1;
  int64_t scaledSlope = 0;

  static constexpr uint64_t OFFSET_MASK = (1ULL << 56) - 1;
  static constexpr uint8_t MAX_PACKED_BITS = 57;
  static constexpr uint8_t RAW_BITS = 64;

  uint64_t payloadOffset() const {
    return offsetAndBits & OFFSET_MASK;
  }

  uint8_t bits() const {
    return (uint8_t)(offsetAndBits >> 56);
  }

  bool forPacked() const {
    return bits() <= MAX_PACKED_BITS;
  }

  bool linearFit() const {
    return forPacked() && scaledSlope != 0;
  }

  // Packed values are (value - min) / gcd, directly comparable with bounds
  // transformed into that residual domain.
  bool residualComparable() const {
    return forPacked() && bits() <= 32 && scaledSlope == 0;
  }

  void setPayload(uint64_t payloadOffset, uint8_t bits) {
    assert(payloadOffset <= OFFSET_MASK);
    offsetAndBits = payloadOffset | ((uint64_t)bits << 56);
  }
};
static_assert(sizeof(NumBlockInfo) == 32);
// Readers locate the zone array at metaOff + nBlocks * sizeof(NumBlockInfo),
// while the writer aligns it to 8. Both agree only while the descriptor is a
// multiple of 8; otherwise the writer inserts padding the reader never skips.
static_assert(sizeof(NumBlockInfo) % 8 == 0);

struct NumBlockZone {
  int64_t min = 0;
  int64_t max = 0;
};
static_assert(sizeof(NumBlockZone) == 16);

// What a numeric column's index stores per leaf after the leaf zones, a pure
// function of the field type (numericLeafSumKind). INT: the wrapping int64 sum
// of the leaf's values. FLOAT32 / FLOAT64: the bits of the double sum of the
// decoded values (NumColumnFormat::leafSum fixes the order), or a quiet NaN
// when the leaf holds a non-finite value or the sum overflows. NONE: no array.
enum class LeafSumKind : uint8_t { NONE, INT, FLOAT32, FLOAT64 };

// Value statistics over a rank range, folded as a walk over the same ranks
// in rank order folds them, except that a floating sum adds leaf partial
// sums. Floats skip NaN like the aggregate states do.
struct NumColumnSummary {
  LeafSumKind kind = LeafSumKind::NONE;
  uint64_t count = 0;  // values that take part: the non-NaN ones for floats
  __int128 intSum = 0;  // INT
  int64_t intMin = 0, intMax = 0;  // INT, when count > 0
  double doubleSum = 0.0;  // FLOAT32 / FLOAT64, stops at the first non-finite
  double doubleMin = 0.0, doubleMax = 0.0;  // FLOAT32 / FLOAT64, when count > 0
  bool nonFinite = false;  // the floating sum met +-Inf or overflowed
};

struct NumColumnFormat {
  static constexpr uint32_t BLOCK_SIZE = 4096;
  static constexpr uint32_t BULK_SIZE = 128;
  // Leaf zone granularity: exact min/max bounds are also kept per 512
  // values, one level under the whole-block zones, so bound consumers can
  // prune at ~1/8 block spans (the irreducible gather under block bounds is
  // ~k * granularity docs). Leaves nest in blocks and decode frames, and
  // stay word-aligned for masked gathers.
  static constexpr uint32_t LEAF_ZONE_SIZE = 512;
  static constexpr uint32_t LEAVES_PER_BLOCK = BLOCK_SIZE / LEAF_ZONE_SIZE;
  static_assert(BLOCK_SIZE % LEAF_ZONE_SIZE == 0);
  static_assert(LEAF_ZONE_SIZE % BULK_SIZE == 0);
  static_assert(LEAF_ZONE_SIZE % 64 == 0);

  // Fixed-point slope: scaledSlope = round(slope * 2^SLOPE_SHIFT), so the
  // rounding error is under 2^-(SLOPE_SHIFT+1) per rank and the drift across a
  // whole block is under BLOCK_SIZE * 2^-(SLOPE_SHIFT+1). Residuals are
  // integers, so drift below 1 widens their range by at most one and usually
  // not at all - which puts the point of diminishing returns at
  // log2(BLOCK_SIZE)+1. We take one bit past it (scale = 4 * BLOCK_SIZE, drift
  // under 1/8) and no more: extra bits buy nothing measurable and cost
  // headroom, because endpointSlope has to hold slope * 2^SLOPE_SHIFT in an
  // int64 and falls back to the constant fit when it cannot. Derived from
  // BLOCK_SIZE so retuning the block size cannot silently break the bound.
  static constexpr uint8_t SLOPE_SHIFT =
      (uint8_t)(std::bit_width(BLOCK_SIZE) + 1);
  static_assert(BLOCK_SIZE <= (1u << SLOPE_SHIFT), "block drift must stay < 1");
  static constexpr uint8_t MAX_PACKED_BITS = NumBlockInfo::MAX_PACKED_BITS;
  static constexpr uint8_t RAW_BITS = NumBlockInfo::RAW_BITS;
  static constexpr uint8_t MIN_LINEAR_BITS_SAVED = 1;

  static int64_t blockCount(int64_t numValues) {
    return numValues / BLOCK_SIZE + (numValues % BLOCK_SIZE != 0);
  }

  static bool validBlockBytes(uint64_t bytes, int64_t numValues) noexcept {
    // Raw blocks use eight bytes per value plus alignment padding.
    return bytes <= (__uint128_t)numValues * sizeof(int64_t)
        + (__uint128_t)blockCount(numValues) * (MAX_ALIGN - 1);
  }

  // Absolute start of a numeric column's index, after any alignment padding.
  static uint64_t indexOffset(uint64_t blocksEnd) noexcept {
    return alignUp(blocksEnd, MAX_ALIGN);
  }

  // Length of the padded values extent before the monotonic metadata suffix.
  static std::optional<uint64_t> monotonicSplit(uint64_t offset, uint64_t bytes, int64_t numValues) noexcept {
    if (numValues < 0 || bytes > UINT64_MAX - offset) return {};
    uint64_t metadataBytes = (uint64_t)blockCount(numValues) * sizeof(NumBlockInfo);
    if (metadataBytes > bytes) return {};
    auto valuesBytes = bytes - metadataBytes;
    // The metadata start is aligned, including for a zero-value index.
    if ((offset + valuesBytes) % MAX_ALIGN || !validBlockBytes(valuesBytes, numValues)) return {};
    return valuesBytes;
  }

  static int64_t leafOffset(int64_t numBlocks) {
    return numBlocks * (int64_t)(sizeof(NumBlockInfo) + sizeof(NumBlockZone));
  }

  // A FLOAT32 / FLOAT64 column value as the double that aggregates read.
  static double floatingValue(LeafSumKind kind, int64_t raw) {
    assert(kind == LeafSumKind::FLOAT32 || kind == LeafSumKind::FLOAT64);
    return kind == LeafSumKind::FLOAT32 ? (double)sortableInt32ToFloat((int32_t)raw)
                                        : sortableInt64ToDouble(raw);
  }

  static constexpr int64_t UNUSABLE_FLOAT_SUM = 0x7ff8000000000000LL;

  // The persisted leaf sum of one leaf's values (see LeafSumKind), given the
  // leaf's zone. A float leaf with finite zone extremes holds only finite
  // values. Its sum adds four interleaved lanes, so the adds do not wait on
  // one another; any fixed order serves, as readers accept rounding.
  static int64_t leafSum(LeafSumKind kind, std::span<const int64_t> values, NumBlockZone zone) {
    assert(kind != LeafSumKind::NONE);
    if (kind == LeafSumKind::INT) {
      uint64_t sum = 0;
      for (int64_t value : values) sum += (uint64_t)value;
      return (int64_t)sum;
    }
    if (!std::isfinite(floatingValue(kind, zone.min)) || !std::isfinite(floatingValue(kind, zone.max))) {
      return UNUSABLE_FLOAT_SUM;
    }
    auto sumLanes = [&](auto decode) {
      double lanes[4] = {};
      size_t i = 0;
      for (; i + 4 <= values.size(); i += 4) {
        for (size_t lane = 0; lane < 4; lane++) lanes[lane] += decode(values[i + lane]);
      }
      double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
      for (; i < values.size(); i++) sum += decode(values[i]);
      return sum;
    };
    double sum = kind == LeafSumKind::FLOAT32
        ? sumLanes([](int64_t raw) { return (double)sortableInt32ToFloat((int32_t)raw); })
        : sumLanes([](int64_t raw) { return sortableInt64ToDouble(raw); });
    return std::isfinite(sum) ? std::bit_cast<int64_t>(sum) : UNUSABLE_FLOAT_SUM;
  }

  struct RankBounds {
    // Ranks outside [checkBegin, checkEnd) cannot match; those in
    // [insideBegin, insideEnd) all match. Ranks are relative to the block.
    uint32_t checkBegin, checkEnd;
    uint32_t insideBegin, insideEnd;
  };

  struct ResidualBounds {
    // Inclusive; lower > upper represents an empty interval.
    uint32_t lower;
    uint32_t upper;

    static constexpr ResidualBounds empty() { return {1, 0}; }
  };

  struct BlockPlan {
    NumBlockInfo info;
    NumBlockZone zone;
    // Exact per-512-value bounds, computed in the same extrema pass before
    // the RAW/packed choice - RAW blocks carry ordinary leaf zones.
    NumBlockZone leafZones[LEAVES_PER_BLOCK];
    uint32_t leafCount = 0;
    LinearFit::Plan fit;
    uint64_t count = 0;
    // Held outside info until the writer knows the payload offset; the two
    // share a word on disk.
    uint8_t bits = 0;

    bool raw() const {
      return bits > MAX_PACKED_BITS;
    }
  };

  // useGcd == false skips the common-divisor scan and pins gcd to 1. Monotonic
  // columns pass false: the slope already carries any regular step, so gcd only
  // buys bits when the residuals themselves share a divisor - rare - and it
  // costs a load and a multiply on every point read of the hottest columns in
  // the engine (endValueRank and endOffset, read twice per doc).
  // leafZones == false skips the per-leaf extrema pass for writers that never
  // persist zones (monotonic sidecars), whose finish() drops them anyway.
  template<class Values>
  static BlockPlan planBlock(const Values& values, std::vector<uint64_t>& quotients,
                            bool useGcd = true, bool leafZones = true) {
    assert(!values.empty() && values.size() <= BLOCK_SIZE);

    auto [minIt, maxIt] = std::minmax_element(values.begin(), values.end());
    int64_t min = *minIt;
    int64_t max = *maxIt;

    uint64_t gcd = 0;
    if (useGcd) {
      for (int64_t value : values) {
        if (gcd == 1) break;
        gcd = std::gcd(gcd, (uint64_t)value - (uint64_t)min);
      }
    }
    if (gcd == 0) gcd = 1;

    BlockPlan plan;
    plan.info.gcd = gcd;
    plan.zone = {min, max};
    plan.count = values.size();
    if (leafZones) {
      for (size_t leafStart = 0; leafStart < values.size();
           leafStart += LEAF_ZONE_SIZE) {
        size_t leafEnd = std::min(leafStart + LEAF_ZONE_SIZE, values.size());
        auto [leafMinIt, leafMaxIt] = std::minmax_element(
            values.begin() + (ptrdiff_t)leafStart,
            values.begin() + (ptrdiff_t)leafEnd);
        plan.leafZones[plan.leafCount++] = {*leafMinIt, *leafMaxIt};
      }
    }

    uint64_t range = ((uint64_t)max - (uint64_t)min) / gcd;
    if (std::bit_width(range) > MAX_PACKED_BITS) {
      plan.bits = RAW_BITS;
      return plan;
    }

    quotients.resize(values.size());
    for (size_t i = 0; i < values.size(); i++) {
      quotients[i] = ((uint64_t)values[i] - (uint64_t)min) / gcd;
      assert(quotients[i] <= range);
    }
    std::span<const uint64_t> q(quotients.data(), quotients.size());

    auto constant = LinearFit::evaluate(q, 0, 0, SLOPE_SHIFT);
    assert(constant);
    auto linear = LinearFit::planLinearFit(q, SLOPE_SHIFT);
    plan.fit = linear &&
        constant->bits >= linear->bits + MIN_LINEAR_BITS_SAVED
        ? *linear : *constant;

    plan.info.baseBits = (uint64_t)min +
        gcd * (uint64_t)plan.fit.intercept;
    plan.info.scaledSlope = plan.fit.scaledSlope;
    plan.bits = plan.fit.bits;
    // Constant blocks must reconstruct as min + gcd * residual: the residual is
    // then exactly (value - min) / gcd, which is what lets range queries
    // compare packed residuals against transformed bounds instead of decoding.
    // Holds because q contains 0 at the block minimum, so a zero-slope fit
    // lowers its intercept to 0. Asserted because the range query's
    // residual-domain path silently returns wrong matches if it ever stops
    // holding.
    assert(plan.info.scaledSlope != 0 || plan.info.baseBits == (uint64_t)min);
    return plan;
  }

  // Leaf visit orders, persisted after the leaf zones. A field sort over the
  // column visits leaves best bound first, and that bound is a pure function
  // of the leaf zones and the sort direction - never of the query - so the
  // writer sorts once instead of every query rederiving the order. `out`
  // receives the leaf ids ascending by (zone.min, leaf), the ascending-sort
  // order, or with `byMaxDescending`, descending by zone.max with ties by
  // ascending leaf: ascending ~max, the descending transformed key. The leaf
  // id tie-break is doc order for dense columns.
  static void leafVisitOrder(std::span<const NumBlockZone> leafZones,
                             bool byMaxDescending, std::span<uint32_t> out) {
    assert(out.size() == leafZones.size());
    assert(leafZones.size() <= std::numeric_limits<uint32_t>::max());
    std::iota(out.begin(), out.end(), 0u);
    if (byMaxDescending) {
      std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) {
        int64_t ka = leafZones[a].max;
        int64_t kb = leafZones[b].max;
        return ka != kb ? ka > kb : a < b;
      });
    } else {
      std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) {
        int64_t ka = leafZones[a].min;
        int64_t kb = leafZones[b].min;
        return ka != kb ? ka < kb : a < b;
      });
    }
  }

  // Value sketch, persisted after the leaf visit orders: points (rank,
  // value) of the column's values in sorted order, ranks strictly
  // increasing from 0 (the minimum) to numValues - 1 (the maximum). A field
  // sort reads it to estimate where its k-th best key falls (ValueSketch),
  // which sits in a tail of the distribution whenever k is small next to
  // the domain, so the tails are exact: every rank within SKETCH_DENSE of
  // either end, then ranks spaced at most 1/32 of their distance from that
  // end, through SKETCH_TAIL. Past the tails a systematic sample - the
  // values at every stride-th position in column order, the stride doubling
  // to keep between SKETCH_SAMPLES and 2 * SKETCH_SAMPLES - 1 of them - places
  // a point per sampled value at its expected rank. A 5M-value column keeps
  // about 2,700 points (43 KB). The tails cost the writer amortized O(1) per
  // value (candidate buffers trimmed by selection) and 512 KB while writing,
  // so only the columns field-sort planning reads persist one
  // (NumColumnWriter); the rest write an empty sketch.
  static constexpr int64_t SKETCH_DENSE = 64;
  static constexpr int64_t SKETCH_TAIL = 16384;
  static constexpr int64_t SKETCH_SAMPLES = 1024;

  struct SketchPoint {
    int64_t rank;
    int64_t value;
  };
  static_assert(sizeof(SketchPoint) == 16);

  // The ranks a tail keeps, in increasing distance from its end: every one
  // below SKETCH_DENSE, then steps of the largest power of two at most 1/32
  // of the distance, then the tail's last rank.
  static std::vector<int64_t> tailRanks(int64_t depth) {
    static_assert(SKETCH_DENSE == 64, "the step reaches 2 at rank 64");
    std::vector<int64_t> ranks;
    for (int64_t r = 0; r < depth;
         r += std::max<int64_t>(1, (int64_t)std::bit_floor((uint64_t)r / 32))) {
      ranks.push_back(r);
    }
    if (!ranks.empty() && ranks.back() != depth - 1) {
      ranks.push_back(depth - 1);
    }
    return ranks;
  }

  // The `depth` least values of a stream under `before`: candidates are
  // appended while they could still rank within depth, and selection trims
  // them back to depth whenever they reach twice that.
  template <typename Before>
  class TailBuffer {
    std::vector<int64_t> candidates;
    int64_t depth;
    int64_t threshold = 0;
    bool trimmed = false;

    void trim() {
      std::nth_element(candidates.begin(),
                       candidates.begin() + (ptrdiff_t)(depth - 1),
                       candidates.end(), Before());
      candidates.resize((size_t)depth);
      threshold = candidates.back();
      trimmed = true;
    }

  public:
    explicit TailBuffer(int64_t depth) : depth(depth) {}

    void add(int64_t value) {
      if (trimmed && Before()(threshold, value)) return;
      candidates.push_back(value);
      if ((int64_t)candidates.size() == 2 * depth) {
        // The selected depth-th value bounds every later candidate.
        trim();
      }
    }

    // Least first, at most depth of them (consumes the buffer).
    std::vector<int64_t> finish() {
      if ((int64_t)candidates.size() > depth) trim();
      std::sort(candidates.begin(), candidates.end(), Before());
      return std::move(candidates);
    }
  };

  class ValueSketcher {
    TailBuffer<std::less<int64_t>> low{SKETCH_TAIL};
    TailBuffer<std::greater<int64_t>> high{SKETCH_TAIL};
    std::vector<int64_t> sample;
    int64_t stride = 1;
    // Offset of the next sampled position from the start of the next add().
    int64_t next = 0;
    int64_t count = 0;

    void addSample(std::span<const int64_t> values) {
      int64_t i = next;
      for (; i < (int64_t)values.size(); i += stride) {
        sample.push_back(values[(size_t)i]);
        if ((int64_t)sample.size() == 2 * SKETCH_SAMPLES) {
          // Keep the even entries: the positions that are multiples of the
          // doubled stride. The next sampled position, (2 * SKETCH_SAMPLES)
          // * stride, is one of them, so it is reached with the old stride.
          for (int64_t j = 0; j < SKETCH_SAMPLES; j++) {
            sample[(size_t)j] = sample[(size_t)(2 * j)];
          }
          sample.resize((size_t)SKETCH_SAMPLES);
          i += stride;
          stride *= 2;
          i -= stride;
        }
      }
      next = i - (int64_t)values.size();
    }

  public:
    // Continues the value stream with `values`.
    void add(std::span<const int64_t> values) {
      for (int64_t value : values) {
        low.add(value);
        high.add(value);
      }
      addSample(values);
      count += (int64_t)values.size();
    }

    // The sketch's points, by rank (consumes the sketcher).
    std::vector<SketchPoint> finish() {
      std::vector<int64_t> least = low.finish();
      std::vector<int64_t> greatest = high.finish();
      std::vector<SketchPoint> points;
      if (count == 0) return points;
      // Each tail's ranks, from its own end; a column under twice the tail
      // depth has the two overlap, and either buffer holds the value there.
      int64_t lowDepth = (int64_t)least.size();
      int64_t highStart = count - (int64_t)greatest.size();
      std::vector<int64_t> ranks = tailRanks(lowDepth);
      for (int64_t r : tailRanks((int64_t)greatest.size())) {
        ranks.push_back(count - 1 - r);
      }
      std::sort(ranks.begin(), ranks.end());
      ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
      for (int64_t rank : ranks) {
        points.push_back({rank, rank < lowDepth
                                    ? least[(size_t)rank]
                                    : greatest[(size_t)(count - 1 - rank)]});
      }
      // The bulk between the tails, from the sample at its expected ranks.
      if (highStart > lowDepth) {
        std::sort(sample.begin(), sample.end());
        int64_t m = (int64_t)sample.size();
        std::vector<SketchPoint> bulk;
        for (int64_t j = 0; j < m; j++) {
          int64_t rank =
              (int64_t)(((double)j + 0.5) * (double)count / (double)m);
          int64_t value = sample[(size_t)j];
          if (rank < lowDepth || rank >= highStart || value < least.back()
              || value > greatest.back()
              || (!bulk.empty() && rank <= bulk.back().rank)) {
            continue;
          }
          bulk.push_back({rank, value});
        }
        auto at = std::lower_bound(
            points.begin(), points.end(), highStart,
            [](const SketchPoint& p, int64_t rank) { return p.rank < rank; });
        points.insert(at, bulk.begin(), bulk.end());
      }
      return points;
    }
  };

  // Read view of a persisted value sketch over `population` values: the
  // nondecreasing value-at-rank polyline through its points. Between two
  // points the unseen values spread evenly (equal points make a run of
  // ties), and points at adjacent ranks count exactly. Ranks are
  // fractional, so countBelow and valueAt are inverses up to rounding to
  // whole values.
  class ValueSketch {
    const char* points = nullptr;  // `count` SketchPoints, unaligned
    int64_t count = 0;
    int64_t population = 0;

    static double span(int64_t lo, int64_t hi) {
      return (double)((uint64_t)hi - (uint64_t)lo);
    }

  public:
    ValueSketch() = default;
    ValueSketch(const char* points, int64_t count, int64_t population)
        : points(points), count(count), population(population) {
      assert(count > 0 && count <= population);
      assert(point(0).rank == 0 && point(count - 1).rank == population - 1);
    }

    bool empty() const { return count == 0; }
    int64_t size() const { return count; }
    int64_t values() const { return population; }

    SketchPoint point(int64_t i) const {
      assert(i >= 0 && i < count);
      SketchPoint p;
      memcpy(&p, points + i * (int64_t)sizeof(p), sizeof(p));
      return p;
    }

    // Expected number of values strictly below v.
    double countBelow(int64_t v) const {
      assert(!empty());
      if (v <= point(0).value) return 0;
      // The first point at or above v.
      int64_t lo = 0;
      int64_t hi = count;
      while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (point(mid).value < v) lo = mid + 1;
        else hi = mid;
      }
      if (lo == 0) return 0;
      if (lo == count) return (double)population;
      SketchPoint a = point(lo - 1);
      SketchPoint b = point(lo);
      // Ranks through a hold values below v, rank b's does not.
      double below = (double)a.rank
          + (double)(b.rank - a.rank) * span(a.value, v)
              / span(a.value, b.value);
      return std::clamp(below, (double)a.rank + 1, (double)b.rank);
    }

    // The value at fractional rank r, clamped to [0, population - 1].
    int64_t valueAt(double r) const {
      assert(!empty());
      if (r <= 0) return point(0).value;
      if (r >= (double)(population - 1)) return point(count - 1).value;
      // The last point at or below rank r.
      int64_t lo = 0;
      int64_t hi = count - 1;
      while (lo < hi) {
        int64_t mid = lo + (hi - lo + 1) / 2;
        if ((double)point(mid).rank <= r) lo = mid;
        else hi = mid - 1;
      }
      SketchPoint a = point(lo);
      SketchPoint b = point(lo + 1);
      // Adjacent ranks hold no value between them.
      if (b.rank == a.rank + 1) return r < (double)b.rank ? a.value : b.value;
      double offset = (r - (double)a.rank) / (double)(b.rank - a.rank)
          * span(a.value, b.value);
      uint64_t step = std::min<uint64_t>(
          (uint64_t)offset, (uint64_t)b.value - (uint64_t)a.value);
      return (int64_t)((uint64_t)a.value + step);
    }
  };

  // Read view of a column's leaf metadata as NumColumnWriter::finish lays
  // it out after the block zones: the leaf zones, the leaf sums (absent for
  // LeafSumKind::NONE), the two leaf visit orders (leafVisitOrder), and the
  // value sketch. Copyable, so a planner can keep one per segment; valid
  // while the column's bytes are.
  class LeafMeta {
    // The sums pointer took the place of a stored leaf count, keeping the
    // size: IntColReader embeds a LeafMeta, and per-document value bindings
    // hold IntColReaders by value next to their decode buffers, where a
    // larger reader measurably slowed per-document column reads.
    const char* zones = nullptr;  // NumBlockZones, then sums, then orders
    const char* sums = nullptr;  // int64 per leaf, or null
    int64_t values = 0;
    ValueSketch sketch;

    int64_t count() const { return leafCount(values); }

    int64_t orderAt(int64_t order, int64_t rank) const {
      int64_t leaves = count();
      assert(rank >= 0 && rank < leaves);
      const char* orders = (sums ? sums : zones) + leaves * (int64_t)(sums ? sizeof(int64_t) : sizeof(NumBlockZone));
      uint32_t leaf;
      memcpy(&leaf, orders + (order * leaves + rank) * (int64_t)sizeof(leaf),
             sizeof(leaf));
      return leaf;
    }

  public:
    static int64_t leafSumBytes(int64_t leafCount, LeafSumKind kind) {
      return kind == LeafSumKind::NONE ? 0 : leafCount * (int64_t)sizeof(int64_t);
    }

    static int64_t sketchOffset(int64_t leafCount, LeafSumKind kind) {
      return leafCount * (int64_t)(sizeof(NumBlockZone) + 2 * sizeof(uint32_t))
          + leafSumBytes(leafCount, kind);
    }

    static int64_t sketchPointsBytes(uint32_t points) {
      return points * (int64_t)sizeof(SketchPoint);
    }

    static int64_t leafCount(int64_t numValues) {
      return numValues / LEAF_ZONE_SIZE + (numValues % LEAF_ZONE_SIZE != 0);
    }

    static uint64_t minimumIndexBytes(int64_t numValues, LeafSumKind kind) {
      // A nonempty index ends with a uint32 sketch count and its points.
      return leafOffset(blockCount(numValues)) + sketchOffset(leafCount(numValues), kind)
          + (numValues ? sizeof(uint32_t) : 0);
    }

    static bool validIndexSize(uint64_t bytes, int64_t numValues, LeafSumKind kind) {
      auto minimum = minimumIndexBytes(numValues, kind);
      if (bytes < minimum) return false;
      auto sketchBytes = bytes - minimum;
      return sketchBytes % sizeof(SketchPoint) == 0 && sketchBytes / sizeof(SketchPoint) <= (uint64_t)numValues;
    }

    // Populations of value ranks, not documents. The OUTSIDE population is
    // exact at leaf granularity; bounded intervals can leave INSIDE uncertain.
    struct RangeSummary {
      int64_t outside = 0;
      int64_t insideLower = 0;
      int64_t insideUpper = 0;
    };

    LeafMeta() = default;

    // The index contains block metadata, block zones and leaf metadata.
    static std::expected<LeafMeta, const char*> decode(std::span<const char> index, int64_t numValues,
                                                       LeafSumKind kind);

    int64_t numLeafZones() const { return count(); }

    bool hasLeafSums() const { return sums != nullptr; }

    // The persisted sum of leaf `leaf` (see LeafSumKind). Requires hasLeafSums().
    int64_t leafSum(int64_t leaf) const {
      assert(sums && leaf >= 0 && leaf < count());
      int64_t sum;
      memcpy(&sum, sums + leaf * (int64_t)sizeof(sum), sizeof(sum));
      return sum;
    }

    NumBlockZone leafZone(int64_t leaf) const {
      assert(leaf >= 0 && leaf < count());
      NumBlockZone zone;
      memcpy(&zone, zones + leaf * (int64_t)sizeof(zone), sizeof(zone));
      return zone;
    }

    // The leaf at `rank` ascending by (zone.min, leaf), and descending by
    // zone.max with ties by ascending leaf.
    int64_t leafByMinAscending(int64_t rank) const { return orderAt(0, rank); }
    int64_t leafByMaxDescending(int64_t rank) const {
      return orderAt(1, rank);
    }

    RangeSummary summarizeRange(int64_t lo, int64_t hi) const {
      assert(lo <= hi);
      int64_t leaves = count();
      if (leaves == 0) return {};
      // Independent boundary searches, not forward traversal of leaf ranks.
      auto prefixCount = [&](auto predicate) {
        int64_t begin = 0, end = leaves;
        while (begin < end) {
          int64_t mid = begin + (end - begin) / 2;
          if (predicate(mid)) begin = mid + 1;
          else end = mid;
        }
        return begin;
      };
      NumBlockZone tail = leafZone(leaves - 1);
      int64_t padding = leaves * LEAF_ZONE_SIZE - values;
      auto population = [&](int64_t n, bool includesTail) {
        return n * LEAF_ZONE_SIZE - (includesTail ? padding : 0);
      };
      int64_t below = population(leaves - prefixCount([&](int64_t rank) {
        return leafZone(leafByMaxDescending(rank)).max >= lo;
      }), tail.max < lo);
      int64_t above = population(leaves - prefixCount([&](int64_t rank) {
        return leafZone(leafByMinAscending(rank)).min <= hi;
      }), tail.min > hi);
      int64_t maxInside = population(leaves - prefixCount([&](int64_t rank) {
        return leafZone(leafByMaxDescending(rank)).max > hi;
      }), tail.max <= hi);
      int64_t minInside = population(leaves - prefixCount([&](int64_t rank) {
        return leafZone(leafByMinAscending(rank)).min < lo;
      }), tail.min >= lo);
      return {below + above,
          std::max<int64_t>(0, maxInside + minInside - values),
          std::min(maxInside - below, minInside - above)};
    }

    // Empty for a column without values or written without a sketch.
    const ValueSketch& valueSketch() const { return sketch; }
  };

  static uint64_t residual(const BlockPlan& plan, uint64_t rank,
                           uint64_t quotient) {
    assert(!plan.raw());
    return LinearFit::residual(plan.fit, rank, quotient, SLOPE_SHIFT);
  }

  // rank * scaledSlope overflows int64 for a wide block (rank < 2^12 against a
  // slope that can reach ~2^58), but the shifted result always fits. A 64x64
  // multiply already produces 128 bits in a register pair, so taking the wide
  // product costs the shift-combine and nothing else - cheaper than splitting
  // the slope into whole and fractional parts, which needs two multiplies.
  // This is also verbatim what LinearFit::predict computes on the write side,
  // so the two cannot drift.
  static int64_t slopeTerm(uint64_t rank, int64_t scaledSlope) {
    return (int64_t)(((__int128)(int64_t)rank * scaledSlope) >> SLOPE_SHIFT);
  }

  // Values lie in [L(rank), L(rank) + gcd * (2^bits - 1)] with L monotonic.
  // Partitioning those envelopes gives conservative check and inside runs.
  // Recover the signed intercept from rank zero: planBlock chooses a linear
  // fit only when it saves a bit, so gcd * residual0 fits uint64 and equals
  // (value0 - baseBits) mod 2^64 even when the persisted base wraps.
  static std::optional<RankBounds> linearRankBounds(
      const NumBlockInfo& block, int64_t value0, uint32_t count,
      int64_t lo, int64_t hi) {
    assert(count > 0 && count <= BLOCK_SIZE);
    if (!block.linearFit()) return std::nullopt;
    if (hi < lo) return RankBounds{0, 0, 0, 0};
    uint64_t gcd = block.gcd;
    assert(gcd != 0);
    __int128 spread = (__int128)gcd * (__int128)((1ULL << block.bits()) - 1);
    if (spread > (__int128)UINT64_MAX) return std::nullopt;
    uint64_t scaledResidual0 = (uint64_t)value0 - block.baseBits;
    assert(scaledResidual0 % gcd == 0);
    __int128 intercept = (__int128)value0 - (__int128)scaledResidual0;
    int64_t slope = block.scaledSlope;
    auto lower = [&](uint32_t rank) {
      return intercept + (__int128)gcd * (__int128)slopeTerm(rank, slope);
    };
    auto upper = [&](uint32_t rank) { return lower(rank) + spread; };
    // First rank where pred stops holding; pred must hold on a prefix.
    auto partition = [count](auto pred) {
      uint32_t first = 0;
      uint32_t last = count;
      while (first < last) {
        uint32_t mid = first + (last - first) / 2;
        if (pred(mid)) first = mid + 1;
        else last = mid;
      }
      return first;
    };
    RankBounds bounds;
    if (slope > 0) {
      bounds.checkBegin = partition([&](uint32_t r) { return upper(r) < lo; });
      bounds.checkEnd = partition([&](uint32_t r) { return lower(r) <= hi; });
      bounds.insideBegin = partition([&](uint32_t r) { return lower(r) < lo; });
      bounds.insideEnd = partition([&](uint32_t r) { return upper(r) <= hi; });
    } else {
      bounds.checkBegin = partition([&](uint32_t r) { return lower(r) > hi; });
      bounds.checkEnd = partition([&](uint32_t r) { return upper(r) >= lo; });
      bounds.insideBegin = partition([&](uint32_t r) { return upper(r) > hi; });
      bounds.insideEnd = partition([&](uint32_t r) { return lower(r) >= lo; });
    }
    bounds.checkEnd = std::max(bounds.checkBegin, bounds.checkEnd);
    bounds.insideBegin = std::clamp(
        bounds.insideBegin, bounds.checkBegin, bounds.checkEnd);
    bounds.insideEnd = std::clamp(
        bounds.insideEnd, bounds.insideBegin, bounds.checkEnd);
    return bounds;
  }

  // Constant FOR blocks reconstruct as signed base + gcd * residual. Unsigned
  // distances cover the full INT64 span; quotient+remainder gives ceil without
  // overflow. Clip before narrowing so empty lattice intervals stay empty.
  static ResidualBounds residualBounds(
      const NumBlockInfo& block, int64_t lo, int64_t hi) {
    assert(block.residualComparable() && block.gcd != 0);
    int64_t base = (int64_t)block.baseBits;
    if (hi < lo || hi < base) return ResidualBounds::empty();
    uint64_t lower = 0;
    if (lo > base) {
      uint64_t delta = (uint64_t)lo - (uint64_t)base;
      lower = delta / block.gcd + (delta % block.gcd != 0);
    }
    uint64_t upper = std::min<uint64_t>(
        ((uint64_t)hi - (uint64_t)base) / block.gcd,
        (1ULL << block.bits()) - 1);
    if (lower > upper) return ResidualBounds::empty();
    return {(uint32_t)lower, (uint32_t)upper};
  }
};

inline std::expected<NumColumnFormat::LeafMeta, const char*> NumColumnFormat::LeafMeta::decode(
    std::span<const char> index, int64_t numValues, LeafSumKind kind) {
  LeafMeta result;
  result.values = numValues;
  int64_t count = leafCount(numValues);
  if (count == 0) return result;
  auto leafStart = (uint64_t)leafOffset(blockCount(numValues));
  auto sketchStart = leafStart + sketchOffset(count, kind);
  if (sketchStart > index.size() || index.size() - sketchStart < sizeof(uint32_t)) {
    return std::unexpected("truncated numeric index");
  }
  uint32_t points;
  memcpy(&points, index.data() + sketchStart, sizeof(points));
  if ((uint64_t)points > (uint64_t)numValues
      || index.size() - sketchStart - sizeof(points) != (uint64_t)sketchPointsBytes(points)) {
    return std::unexpected("invalid numeric sketch size");
  }
  result.zones = index.data() + leafStart;
  if (kind != LeafSumKind::NONE) result.sums = result.zones + count * (int64_t)sizeof(NumBlockZone);
  if (points) result.sketch = ValueSketch(index.data() + sketchStart + sizeof(points), points, numValues);
  return result;
}

} // namespace luxir
