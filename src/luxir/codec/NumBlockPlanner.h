// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include "BlockRuns.h"
#include "NumColumnFormat.h"

namespace luxir {

// Write-side choice among the block kinds (NumBlockKind) for one block of a
// general column that opted in (NumColumnFormat::BlockCodecs). It starts
// from the FOR plan NumColumnFormat::planBlock made and switches to another
// kind only when that kind's estimated size is strictly smaller. Zones are
// left alone: they bound the stored values, whatever the kind.
//
// Payload layouts, all bit-packing through LinearPack:
//   DICT         dictSize() int64 entries ascending, then n codes at bits()
//   ALP_*        n slots at bits(), n - baseBits (0 for an exception), then
//                exceptions() uint16 ranks ascending and their int64 values
//   FOR_PATCHED  n slots at bits(), (value - baseBits) / gcd (0 for an
//                exception), then the exceptions as for ALP
//   RUNS         the run layout (BlockRuns), then runCount() slots at bits(),
//                (run value - baseBits) / gcd, or at RAW_BITS the run values
//                as plain int64s
class NumBlockPlanner {
public:
  using ValueDomain = NumColumnFormat::ValueDomain;
  static constexpr uint32_t BULK_SIZE = NumColumnFormat::BULK_SIZE;
  static constexpr uint8_t MAX_PACKED_BITS = NumColumnFormat::MAX_PACKED_BITS;

  // The other kinds are only weighed for blocks of at least one decode
  // frame: a smaller (tail) block cannot save enough to matter, and tiny
  // columns keep the plain layout.
  static constexpr uint32_t MIN_CODEC_BLOCK = BULK_SIZE;
  // DICT codes stay at most 8 bits, and the dictionary at most 2 KB.
  static constexpr uint32_t MAX_DICT_SIZE = NumColumnFormat::MAX_DICT_SIZE;
  // ALP picks its exponent pair on this many evenly spaced values, then
  // encodes the whole block with the winner.
  static constexpr uint32_t ALP_SAMPLE = 64;
  // An exception costs its uint16 rank and its int64 value.
  static constexpr uint64_t EXCEPTION_BITS = 16 + 64;
  // FOR_PATCHED patches at most this many values of a block, the least and
  // greatest ones.
  static constexpr uint32_t MAX_PATCHES = 128;
  // Every kind but FOR point-reads slower (IntColBM BM_NumColumnKind), so
  // each must save at least this many bits per value over the FOR plan to be
  // chosen: a cost model for the point reads that sorts and sparse walks
  // make. DICT reads its entry through the code (about 1.3x FOR), patched
  // kinds search their exceptions only at a 0 slot (about 1.6x), ALP divides
  // by 10^e (2.5-5x).
  static constexpr uint64_t DICT_MIN_SAVED_BITS = 1;
  static constexpr uint64_t PATCHED_MIN_SAVED_BITS = 2;
  static constexpr uint64_t ALP_MIN_SAVED_BITS = 8;
  // A RUNS point read searches the runs of its 128-value frame (BlockRuns),
  // so RUNS needs runs averaging at least this long: then a frame has a
  // handful of runs on average, and the search stays a few compares.
  static constexpr uint32_t RUNS_MIN_LENGTH = 8;
  // That search, and a frame decode that fills run by run, cost two to three
  // times a FOR read whatever FOR's width, which filters verifying a lead's
  // candidates pay per document. So runs shorter than a frame on average
  // must save this much: where FOR packs the block in a bit or two a value
  // (a flag set here and there) they have next to nothing to save for it.
  // Runs of a frame or more (a sorted or clustered column) are found from
  // the skip entry with one compare at most, and need only be smaller.
  static constexpr uint64_t RUNS_MIN_SAVED_BITS = 2;
  static constexpr uint32_t RUNS_LONG_LENGTH = NumColumnFormat::BULK_SIZE;

  // A non-FOR plan's payload, and scratch reused across blocks.
  struct Payload {
    std::vector<int64_t> runValues;  // RUNS, one per run
    std::vector<char> runLayout;     // RUNS, the BlockRuns bytes
    std::vector<int64_t> dict;       // DICT entries
    // DICT's open-addressed table of the block's distinct values, kept from
    // planning so encoding maps each value to its code by one probe.
    int64_t dictTable[2 * NumColumnFormat::MAX_DICT_SIZE];
    uint16_t dictCode[2 * NumColumnFormat::MAX_DICT_SIZE];
    bool dictUsed[2 * NumColumnFormat::MAX_DICT_SIZE];
    std::vector<uint64_t> slots;
    std::vector<uint16_t> positions;
    std::vector<int64_t> exceptions;
    std::vector<int64_t> sorted;
    std::vector<double> numbers;
    std::vector<uint8_t> scalable;
    std::vector<char> bytes;         // the encoded block, for the writer
  };

  static size_t workspaceBytes(size_t n, ValueDomain domain) {
    if (n < MIN_CODEC_BLOCK) return 0;
    size_t exceptions = std::bit_ceil(domain == ValueDomain::INT
        ? std::min(n / 8, (size_t)MAX_PATCHES) : n * sizeof(int64_t) / (sizeof(uint16_t) + sizeof(int64_t)));
    size_t runs = std::bit_ceil(n / RUNS_MIN_LENGTH);
    size_t runValues = runs * sizeof(int64_t);
    size_t runLayout = 2 * BlockRuns::bytes((uint32_t)n, (uint32_t)(n / RUNS_MIN_LENGTH));
    size_t dict = std::bit_ceil(std::min(n, (size_t)MAX_DICT_SIZE)) * sizeof(int64_t);
    size_t positions = exceptions * sizeof(uint16_t);
    size_t outliers = exceptions * sizeof(int64_t);
    // Slots and selection scratch are each sized to a whole block. The
    // byte buffer grows incrementally, up to twice a raw block plus its tail.
    size_t encoded = 2 * (n * sizeof(int64_t) + LinearPack::TAIL_PAD);
    size_t retained = runValues + runLayout + dict + positions + outliers + encoded + 2 * n * sizeof(int64_t);
    if (domain != ValueDomain::INT) retained += n * (sizeof(double) + sizeof(uint8_t));
    // At most one payload vector has both buffers live. RUNS also borrows
    // temporary ends and frame starts while building its layout.
    size_t runsScratch = (runs + ceilDiv(n, (size_t)BULK_SIZE)) * sizeof(uint16_t);
    return retained + std::max({runValues / 2, runLayout / 2 + runsScratch, dict / 2,
                               positions / 2, outliers / 2, encoded / 2});
  }

  static LUXIR_NOINLINE void plan(std::span<const int64_t> values,
                   NumColumnFormat::BlockPlan& plan, ValueDomain domain,
                   Payload& payload) {
    uint64_t n = values.size();
    if (n < MIN_CODEC_BLOCK) return;
    assert(plan.kind == NumBlockKind::FOR);
    uint64_t best = n * (plan.raw() ? NumColumnFormat::RAW_BITS : plan.bits);
    NumBlockKind choice = NumBlockKind::FOR;
    // A kind competes with the FOR plan only if it saves its minimum
    // (*_MIN_SAVED_BITS per value); among those that do, the smallest wins.
    uint64_t forCost = best;
    auto consider = [&](std::optional<uint64_t> cost, NumBlockKind kind,
                        uint64_t minSavedBits) {
      if (cost && *cost + n * minSavedBits <= forCost && *cost < best) {
        best = *cost;
        choice = kind;
      }
    };

    // One pass prices what the cheap statistics settle: the block's runs,
    // and whether patching can narrow the frame at all (most blocks it
    // cannot). Kinds are then planned cheapest to rule out first, and one
    // whose least possible cost cannot win is not planned.
    BlockStats stats = blockStats(values, plan);
    // RUNS carries its own skip entry per frame; its runs average at least
    // RUNS_MIN_LENGTH values, which is its point-read bound.
    uint8_t runsBits = 0;
    consider(planRuns(values, plan, stats.runs, runsBits), NumBlockKind::RUNS,
             (uint64_t)stats.runs * RUNS_LONG_LENGTH <= n ? 0 : RUNS_MIN_SAVED_BITS);
    // A dictionary of at least two entries costs a bit per value and two
    // entries, and must save DICT_MIN_SAVED_BITS more.
    uint8_t dictBits = 0;
    uint64_t dictLeast = n * (1 + DICT_MIN_SAVED_BITS) + 2 * 64;
    if (dictLeast <= forCost && n + 2 * 64 < best) {
      uint64_t maxCost = std::min(best - 1, forCost - n * DICT_MIN_SAVED_BITS);
      consider(planDict(values, maxCost, payload, dictBits), NumBlockKind::DICT,
               DICT_MIN_SAVED_BITS);
    }
    PatchPlan patch;
    if (stats.patchable) {
      consider(planPatched(values, plan, payload, patch, forCost - n * PATCHED_MIN_SAVED_BITS),
               NumBlockKind::FOR_PATCHED, PATCHED_MIN_SAVED_BITS);
    }
    // ALP encodes into the payload as it plans, so it goes last.
    std::optional<AlpPlan> alp;
    if (domain != ValueDomain::INT) {
      NumBlockKind kind = domain == ValueDomain::FLOAT
          ? NumBlockKind::ALP_FLOAT : NumBlockKind::ALP_DOUBLE;
      alp = planAlp(values, kind, payload,
                    std::min(best, forCost - std::min(forCost, n * ALP_MIN_SAVED_BITS) + 1));
      if (alp) consider(alp->cost, kind, ALP_MIN_SAVED_BITS);
    }
    if (choice == NumBlockKind::FOR) return;

    payload.slots.resize(n);
    if (!alp || choice != alp->kind) {
      payload.positions.clear();
      payload.exceptions.clear();
    }
    plan.kind = choice;
    uint64_t forGcd = plan.info.gcd;
    plan.info.gcd = 1;
    plan.info.scaledSlope = 0;
    switch (choice) {
    case NumBlockKind::FOR:
      break;
    case NumBlockKind::DICT:
      plan.bits = dictBits;
      plan.info.baseBits = 0;
      plan.info.gcd = payload.dict.size();
      // Codes by value order: each entry's table slot takes its rank.
      for (size_t code = 0; code < payload.dict.size(); code++) {
        payload.dictCode[dictSlot(payload, payload.dict[code])] = (uint16_t)code;
      }
      for (size_t i = 0; i < n; i++) {
        payload.slots[i] = payload.dictCode[dictSlot(payload, values[i])];
      }
      break;
    case NumBlockKind::FOR_PATCHED:
      encodePatched(values, patch, plan, payload);
      break;
    case NumBlockKind::RUNS:
      encodeRuns(values, forGcd, runsBits, plan, payload);
      break;
    case NumBlockKind::ALP_DOUBLE:
    case NumBlockKind::ALP_FLOAT:
      // planAlp already left the slots and exceptions in the payload.
      plan.bits = alp->bits;
      plan.info.baseBits = (uint64_t)alp->minN;
      plan.info.gcd = (uint64_t)alp->e | ((uint64_t)alp->f << 8);
      plan.info.scaledSlope = (int64_t)payload.positions.size();
      break;
    }
    assert(std::ranges::all_of(payload.slots, [&](uint64_t slot) {
      return plan.bits == NumColumnFormat::RAW_BITS || std::bit_width(slot) <= plan.bits;
    }));
  }

private:
  // RUNS: the block's maximal runs of equal values, their ends uint16 with a
  // per-frame skip entry (BlockRuns), their values on the FOR plan's
  // constant frame (its base and gcd). Sorted or clustered columns, such
  // as an index sorted on the field, are what it is for.
  // The run values take the FOR frame's width, or RAW_BITS (plain int64s)
  // in a block too wide to pack, such as doubles of both signs.
  static std::optional<uint64_t> planRuns(std::span<const int64_t> values,
                                          const NumColumnFormat::BlockPlan& plan,
                                          uint32_t runs, uint8_t& bits) {
    if (plan.zone.min == plan.zone.max) return std::nullopt;
    uint64_t n = values.size();
    assert(runs == BlockRuns::countRuns(values));
    if ((uint64_t)runs * RUNS_MIN_LENGTH > n) return std::nullopt;
    bits = plan.raw() ? NumColumnFormat::RAW_BITS
        : (uint8_t)std::bit_width(
              ((uint64_t)plan.zone.max - (uint64_t)plan.zone.min) / plan.info.gcd);
    return 8 * BlockRuns::bytes((uint32_t)n, runs) + (uint64_t)runs * bits;
  }

  static void encodeRuns(std::span<const int64_t> values, uint64_t gcd, uint8_t bits,
                         NumColumnFormat::BlockPlan& plan, Payload& payload) {
    uint64_t base = (uint64_t)plan.zone.min;
    payload.runLayout.clear();
    BlockRuns::encode(values, payload.runLayout, payload.runValues);
    if (bits == NumColumnFormat::RAW_BITS) gcd = 1;
    payload.slots.clear();
    for (int64_t value : payload.runValues) {
      payload.slots.push_back(((uint64_t)value - base) / gcd);
    }
    plan.bits = bits;
    plan.info.baseBits = base;
    plan.info.gcd = gcd;
    plan.info.scaledSlope = (int64_t)payload.runValues.size();
  }

  static constexpr uint32_t DICT_SLOTS = 2 * MAX_DICT_SIZE;

  // The DICT table slot that holds `value`, or the free one where it goes.
  static uint32_t dictSlot(const Payload& payload, int64_t value) {
    constexpr int SHIFT = 64 - std::countr_zero(DICT_SLOTS);
    uint32_t slot = (uint32_t)(((uint64_t)value * 0x9E3779B97F4A7C15ULL) >> SHIFT);
    while (payload.dictUsed[slot] && payload.dictTable[slot] != value) {
      slot = (slot + 1) & (DICT_SLOTS - 1);
    }
    return slot;
  }

  // DICT codes keep value order. Its cost can only grow as the table
  // discovers distinct values, so stop as soon as it cannot win.
  static std::optional<uint64_t> planDict(
      std::span<const int64_t> values, uint64_t maxCost,
      Payload& payload, uint8_t& bits) {
    std::fill_n(payload.dictUsed, DICT_SLOTS, false);
    std::vector<int64_t>& dict = payload.dict;
    dict.clear();
    for (int64_t value : values) {
      uint32_t slot = dictSlot(payload, value);
      if (payload.dictUsed[slot]) continue;
      size_t count = dict.size() + 1;
      uint64_t cost = values.size() * std::bit_width(count - 1) + count * 64;
      if (count > MAX_DICT_SIZE || cost > maxCost) return std::nullopt;
      payload.dictUsed[slot] = true;
      payload.dictTable[slot] = value;
      dict.push_back(value);
    }
    if (dict.size() < 2) return std::nullopt;
    std::sort(dict.begin(), dict.end());
    bits = (uint8_t)std::bit_width(dict.size() - 1);
    return values.size() * bits + dict.size() * 64;
  }

  struct PatchPlan {
    int64_t lo = 0;
    int64_t hi = 0;
    uint64_t gcd = 1;
    uint8_t bits = 0;
  };

  // FOR_PATCHED: the constant FOR frame over [lo, hi], with every value
  // outside it patched. A single outlier otherwise sets the width for the
  // whole block. The frame keeps the block's gcd (every value is congruent
  // to the block minimum, so to lo too) and is chosen exactly, not on a
  // sample: for c = 0..MAX_PATCHES patches split as the i least and c - i
  // greatest values, the width of [sorted[i], sorted[n - 1 - (c - i)]],
  // at n * width + c * EXCEPTION_BITS bits. Only the MAX_PATCHES + 1 least
  // and greatest values need ordering, so selection keeps this linear.
  static std::optional<uint64_t> planPatched(
      std::span<const int64_t> values, const NumColumnFormat::BlockPlan& plan,
      Payload& payload, PatchPlan& patch, uint64_t maxCost) {
    uint64_t n = values.size();
    uint32_t maxPatches = (uint32_t)std::min<uint64_t>(MAX_PATCHES, n / 8);
    uint64_t gcd = plan.info.gcd;
    assert(gcd != 0);
    std::vector<int64_t>& s = payload.sorted;
    s.assign(values.begin(), values.end());
    size_t edge = maxPatches + 1;
    std::nth_element(s.begin(), s.begin() + (ptrdiff_t)(edge - 1), s.end());
    std::sort(s.begin(), s.begin() + (ptrdiff_t)edge);
    std::nth_element(s.begin() + (ptrdiff_t)edge,
                     s.end() - (ptrdiff_t)edge, s.end());
    std::sort(s.end() - (ptrdiff_t)edge, s.end());

    // Every candidate keeps this central interval. Reject it at its
    // minimum possible width and exception cost before trying every split.
    uint64_t coreRange = ((uint64_t)s[n - edge] - (uint64_t)s[edge - 1]) / gcd;
    if (n * std::bit_width(coreRange) + EXCEPTION_BITS > maxCost) return std::nullopt;

    std::optional<uint64_t> best;
    for (uint32_t c = 1; c <= maxPatches; c++) {
      uint64_t patchCost = (uint64_t)c * EXCEPTION_BITS;
      if (best && patchCost >= *best) break;
      for (uint32_t i = 0; i <= c; i++) {
        int64_t lo = s[i];
        int64_t hi = s[n - 1 - (c - i)];
        uint64_t range = ((uint64_t)hi - (uint64_t)lo) / gcd;
        int width = std::bit_width(range);
        if (width > MAX_PACKED_BITS) continue;
        uint64_t cost = n * (uint64_t)width + patchCost;
        if (!best || cost < *best) {
          best = cost;
          patch = {lo, hi, gcd, (uint8_t)width};
        }
      }
    }
    return best;
  }

  struct BlockStats {
    uint32_t runs = 0;
    bool patchable = false;
  };

  // The block's run count, and whether FOR_PATCHED is worth planning, in
  // one pass. A RAW block is always weighed for patching: outliers can be
  // what makes its range exceed MAX_PACKED_BITS. A packed one of width w
  // can win only if patching saves PATCHED_MIN_SAVED_BITS plus room for
  // at least one exception. If both tails have more than maxPatches values,
  // a frame cannot fit below the resulting width even after trimming.
  static BlockStats blockStats(std::span<const int64_t> values,
                               const NumColumnFormat::BlockPlan& plan) {
    BlockStats stats;
    uint64_t n = values.size();
    uint32_t maxPatches = (uint32_t)std::min<uint64_t>(MAX_PATCHES, n / 8);
    uint32_t runs = 1;
    if (plan.raw() || plan.bits <= PATCHED_MIN_SAVED_BITS) {
      for (size_t i = 1; i < n; i++) runs += values[i] != values[i - 1];
      stats.runs = runs;
      stats.patchable = plan.raw();
      return stats;
    }
    uint64_t gcd = plan.info.gcd;
    uint64_t min = (uint64_t)plan.zone.min;
    uint64_t range = ((uint64_t)plan.zone.max - min) / gcd;
    uint64_t firstTooWide = uint64_t(1) << (plan.bits - PATCHED_MIN_SAVED_BITS - 1);
    uint64_t a = (range - firstTooWide) / 2;
    // In value units, so the pass has no division: q <= a exactly when
    // v - min <= a * gcd + gcd - 1, and q >= range - a when v - min >=
    // (range - a) * gcd.
    uint64_t lowLimit = a * gcd + (gcd - 1);
    uint64_t highLimit = (range - a) * gcd;
    uint64_t low = (uint64_t)values[0] - min <= lowLimit;
    uint64_t high = (uint64_t)values[0] - min >= highLimit;
    for (size_t i = 1; i < n; i++) {
      uint64_t d = (uint64_t)values[i] - min;
      low += d <= lowLimit;
      high += d >= highLimit;
      runs += values[i] != values[i - 1];
    }
    stats.runs = runs;
    stats.patchable = low <= maxPatches || high <= maxPatches;
    return stats;
  }

  static void encodePatched(std::span<const int64_t> values,
                            const PatchPlan& patch,
                            NumColumnFormat::BlockPlan& plan,
                            Payload& payload) {
    uint64_t gcd = patch.gcd;
    plan.bits = patch.bits;
    plan.info.baseBits = (uint64_t)patch.lo;
    for (size_t i = 0; i < values.size(); i++) {
      int64_t v = values[i];
      if (v < patch.lo || v > patch.hi) {
        payload.slots[i] = 0;
        payload.positions.push_back((uint16_t)i);
        payload.exceptions.push_back(v);
        continue;
      }
      payload.slots[i] = ((uint64_t)v - (uint64_t)patch.lo) / gcd;
    }
    assert(!payload.positions.empty());
    plan.info.gcd = gcd;
    plan.info.scaledSlope = (int64_t)payload.positions.size();
  }

  // The number a stored value stands for; false when it has none ALP can
  // scale (an out-of-range FLOAT pattern).
  static bool alpValue(int64_t stored, NumBlockKind kind, double& value) {
    if (kind == NumBlockKind::ALP_DOUBLE) {
      value = sortableInt64ToDouble(stored);
      return true;
    }
    if (stored < std::numeric_limits<int32_t>::min()
        || stored > std::numeric_limits<int32_t>::max()) {
      return false;
    }
    value = (double)sortableInt32ToFloat((int32_t)stored);
    return true;
  }

  // n for `value` at (e, f), or false if the value is an exception there:
  // the decode must reproduce the stored bits exactly (the round-trip
  // check that makes ALP lossless). The range test also rejects NaN and
  // the infinities.
  static bool alpEncode(double value, int64_t stored, uint8_t e, uint8_t f,
                        NumBlockKind kind, int64_t& n) {
    double scaled = value * NumColumnFormat::ALP_POW10[e]
        / NumColumnFormat::ALP_POW10[f];
    if (!(std::fabs(scaled) <= NumColumnFormat::ALP_MAX_SCALED)) return false;
    n = (int64_t)std::round(scaled);
    return NumColumnFormat::alpDecode(n, e, f, kind) == stored;
  }

  struct AlpPlan {
    NumBlockKind kind = NumBlockKind::ALP_DOUBLE;
    uint8_t e = 0;
    uint8_t f = 0;
    uint8_t bits = 0;
    int64_t minN = 0;
    uint64_t cost = 0;
  };

  // Chooses (e, f) on a sample by estimated size, then, when that beats
  // `budget`, encodes the block: the payload receives each value's slot (0
  // for exceptions) and the exceptions' ranks and stored values.
  static std::optional<AlpPlan> planAlp(std::span<const int64_t> values,
                                        NumBlockKind kind, Payload& payload,
                                        uint64_t budget) {
    uint8_t maxExponent = kind == NumBlockKind::ALP_FLOAT
        ? NumColumnFormat::ALP_MAX_EXPONENT_FLOAT
        : NumColumnFormat::ALP_MAX_EXPONENT_DOUBLE;
    size_t n = values.size();
    payload.numbers.resize(n);
    payload.scalable.resize(n);
    for (size_t i = 0; i < n; i++) {
      payload.scalable[i] = alpValue(values[i], kind, payload.numbers[i]);
    }

    // Sizes one (e, f) over every stride-th value.
    auto measure = [&](uint8_t e, uint8_t f, size_t stride, int64_t& lo,
                       uint64_t& exceptions) {
      int64_t hi = 0;
      bool any = false;
      exceptions = 0;
      for (size_t i = 0; i < n; i += stride) {
        int64_t scaled;
        if (!payload.scalable[i]
            || !alpEncode(payload.numbers[i], values[i], e, f, kind,
                          scaled)) {
          exceptions++;
          continue;
        }
        if (!any || scaled < lo) lo = scaled;
        if (!any || scaled > hi) hi = scaled;
        any = true;
      }
      if (!any) lo = 0;
      return any ? (uint8_t)std::bit_width((uint64_t)hi - (uint64_t)lo)
                 : (uint8_t)0;
    };

    size_t stride = std::max<size_t>(1, n / ALP_SAMPLE);
    uint64_t sampled = (n + stride - 1) / stride;
    AlpPlan best;
    best.kind = kind;
    bool found = false;
    for (uint8_t e = 0; e <= maxExponent; e++) {
      for (uint8_t f = 0; f <= e; f++) {
        int64_t lo = 0;
        uint64_t exceptions = 0;
        uint8_t bits = measure(e, f, stride, lo, exceptions);
        if (exceptions == sampled) continue;
        uint64_t cost = sampled * bits + exceptions * EXCEPTION_BITS;
        if (!found || cost < best.cost) {
          best.e = e;
          best.f = f;
          best.cost = cost;
          found = true;
        }
      }
    }
    if (!found) return std::nullopt;

    uint64_t exceptions = 0;
    best.bits = measure(best.e, best.f, 1, best.minN, exceptions);
    if (best.bits > MAX_PACKED_BITS) return std::nullopt;
    best.cost = n * best.bits + exceptions * EXCEPTION_BITS;
    if (best.cost >= budget) return best;

    payload.slots.resize(n);
    payload.positions.clear();
    payload.exceptions.clear();
    for (size_t i = 0; i < n; i++) {
      int64_t scaled;
      if (!payload.scalable[i]
          || !alpEncode(payload.numbers[i], values[i], best.e, best.f, kind,
                        scaled)) {
        payload.slots[i] = 0;
        payload.positions.push_back((uint16_t)i);
        payload.exceptions.push_back(values[i]);
        continue;
      }
      payload.slots[i] = (uint64_t)scaled - (uint64_t)best.minN;
    }
    assert(payload.positions.size() == exceptions);
    return best;
  }
};

} // namespace luxir
