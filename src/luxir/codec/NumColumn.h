// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "luxir/codec/BlockRuns.h"
#include "luxir/codec/NumColumnFormat.h"
#include "luxir/codec/LinearPack.h"

namespace luxir {

// Decode of the block kinds other than FOR (NumBlockKind; layouts in
// NumBlockPlanner). Only general columns write them, so only NumColumnT<true>
// reaches here. `count` is the block's value count, which locates what
// follows the packed slots.
class NumBlockCodecs {
  static constexpr uint32_t BULK_SIZE = NumColumnFormat::BULK_SIZE;

  // The first exception at or after rankInBlock.
  static uint64_t lowerException(const char* ranks, uint64_t exceptions,
                                 uint64_t rankInBlock) {
    uint64_t lo = 0;
    uint64_t hi = exceptions;
    while (lo < hi) {
      uint64_t mid = lo + (hi - lo) / 2;
      if (loadUnaligned<uint16_t>(ranks + mid * sizeof(uint16_t)) < rankInBlock) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

public:
  // The packed slots: DICT codes, ALP scaled integers, FOR_PATCHED
  // residuals, RUNS run values.
  static const char* slots(const NumBlockInfo& info, const char* payload,
                           uint64_t count) {
    switch (info.kind()) {
    case NumBlockKind::DICT:
      return payload + info.dictSize() * sizeof(int64_t);
    case NumBlockKind::RUNS:
      return payload + BlockRuns::bytes((uint32_t)count, (uint32_t)info.runCount());
    default:
      return payload;
    }
  }

  // A patched block's exceptions: their ranks, then their values.
  static const char* exceptionTail(const NumBlockInfo& info, const char* payload,
                                   uint64_t count) {
    return payload + LinearPack::packedByteSize(count, info.bits());
  }

  // Calls f(rankInBlock, value) for each of the `exceptions` exceptions at
  // `tail` in [rankInBlock, rankInBlock + n), by rank. Every rank passed
  // lies in that interval whatever the tail holds, so a caller may index
  // n values by it: the search assumes ascending ranks, and stops at the
  // first rank outside the interval, on either side.
  template <class F>
  static void forEachException(const char* tail, uint64_t exceptions,
                               uint64_t rankInBlock, uint64_t n, F&& f) {
    const char* values = tail + exceptions * sizeof(uint16_t);
    for (uint64_t x = lowerException(tail, exceptions, rankInBlock);
         x < exceptions; x++) {
      uint64_t rank = loadUnaligned<uint16_t>(tail + x * sizeof(uint16_t));
      if (rank - rankInBlock >= n) break;
      f(rank, loadUnaligned<int64_t>(values + x * sizeof(int64_t)));
    }
  }

  template <class F>
  static void forEachException(const NumBlockInfo& info, const char* payload,
                               uint64_t count, uint64_t rankInBlock,
                               uint64_t n, F&& f) {
    uint64_t exceptions = info.exceptions();
    if (exceptions == 0) return;
    forEachException(exceptionTail(info, payload, count), exceptions, rankInBlock, n, f);
  }

  // Whether the `exceptions` ranks at `tail` are strictly ascending and
  // below `count`, as a writer leaves them.
  static bool validExceptions(const char* tail, uint64_t exceptions, uint64_t count) {
    int64_t previous = -1;
    for (uint64_t x = 0; x < exceptions; x++) {
      int64_t rank = loadUnaligned<uint16_t>(tail + x * sizeof(uint16_t));
      if (rank <= previous) return false;
      previous = rank;
    }
    return previous < (int64_t)count;
  }

  // Whether the payload of a block of another kind than FOR, whose extent
  // encodedNumericBlockBytes has passed, holds the structure its decoders
  // walk: a RUNS block's layout (BlockRuns::valid), a patched block's
  // exception ranks. One pass over the runs or the exceptions, for readers
  // that check what they read. DICT codes are one per value and are not
  // checked here: decodes bound each code by the dictionary instead.
  static bool validStructure(const NumBlockInfo& info, const char* payload, uint64_t count) {
    if (info.kind() == NumBlockKind::RUNS) return runs(info, payload, count).valid();
    uint64_t exceptions = info.exceptions();
    return exceptions == 0 || validExceptions(exceptionTail(info, payload, count), exceptions, count);
  }

  // A DICT block's entry for `code`. A code past the dictionary, which no
  // writer produces, reads its last entry, so the load stays inside the
  // block.
  static int64_t dictEntry(const char* payload, uint64_t dictSize, uint64_t code) {
    return loadUnaligned<int64_t>(payload + std::min(code, dictSize - 1) * sizeof(int64_t));
  }

  // n slots from the frame-aligned rankInBlock.
  static void unpackSlots(const char* packed, uint64_t rankInBlock,
                          uint32_t n, uint8_t bits, uint64_t* out) {
    assert(rankInBlock % BULK_SIZE == 0 && n <= BULK_SIZE);
    if (bits <= 32) {
      uint32_t narrow[BULK_SIZE];
      LinearPack::unpack128(packed, rankInBlock, n, bits,
                            LinearPack::mask32(bits), narrow);
      for (uint32_t i = 0; i < n; i++) out[i] = narrow[i];
      return;
    }
    LinearPack::unpack128(packed, rankInBlock, n, bits,
                          LinearPack::mask64(bits), out);
  }

  static BlockRuns runs(const NumBlockInfo& info, const char* payload,
                        uint64_t count) {
    return BlockRuns(payload, (uint32_t)count, (uint32_t)info.runCount());
  }

  // The value of run `run` of a RUNS block.
  static int64_t runValue(const NumBlockInfo& info, const char* packed,
                          uint32_t run) {
    uint8_t bits = info.bits();
    if (bits == NumColumnFormat::RAW_BITS) {
      return loadUnaligned<int64_t>(packed + run * sizeof(int64_t));
    }
    return (int64_t)(info.baseBits
        + info.gcd * LinearPack::select64(packed, run, bits, LinearPack::mask64(bits)));
  }

  // f(begin, end, value) for each run of a RUNS block that meets in-block
  // ranks [begin, end), clipped to them.
  template <class F>
  LUXIR_INLINE static void forEachRun(const NumBlockInfo& info, const char* payload,
                                      uint64_t count, uint32_t begin, uint32_t end,
                                      F&& f) {
    assert(info.kind() == NumBlockKind::RUNS);
    const char* packed = slots(info, payload, count);
    runs(info, payload, count).forEach(begin, end,
        [&](uint32_t run, uint32_t from, uint32_t to) LUXIR_INLINE {
          f(from, to, runValue(info, packed, run));
        });
  }

  // Reached only out of line (NumColumnT::codecValueAt, valuesAt): the FOR
  // point read is the hot one, and must stay small enough to inline into
  // per-doc loops.
  static int64_t valueAt(const NumBlockInfo& info, const char* payload,
                         uint64_t count, uint64_t rankInBlock) {
    NumBlockKind kind = info.kind();
    if (kind == NumBlockKind::RUNS) {
      uint32_t runCount = (uint32_t)info.runCount();
      BlockRuns blockRuns(payload, (uint32_t)count, runCount);
      return runValue(info, payload + BlockRuns::bytes((uint32_t)count, runCount),
                      blockRuns.runAt((uint32_t)rankInBlock));
    }
    const char* packed = slots(info, payload, count);
    uint8_t bits = info.bits();
    uint64_t slot = LinearPack::select64(packed, rankInBlock, bits,
                                         LinearPack::mask64(bits));
    if (kind == NumBlockKind::DICT) {
      return dictEntry(payload, info.dictSize(), slot);
    }
    // An exception's own slot reads 0, so only a 0 slot searches them.
    if (slot == 0) [[unlikely]] {
      std::optional<int64_t> exception;
      forEachException(info, payload, count, rankInBlock, 1,
                       [&](uint64_t, int64_t value) { exception = value; });
      if (exception) return *exception;
    }
    return patchedValue(info, slot);
  }

  // The value a patched block's slot stands for, off its exceptions.
  static int64_t patchedValue(const NumBlockInfo& info, uint64_t slot) {
    NumBlockKind kind = info.kind();
    if (kind == NumBlockKind::FOR_PATCHED) {
      return (int64_t)(info.baseBits + info.gcd * slot);
    }
    return NumColumnFormat::alpDecode((int64_t)(info.baseBits + slot),
                                      info.alpExponent(), info.alpFactor(),
                                      kind);
  }

  // The values at rankInBlock - 1 and rankInBlock (> 0).
  LUXIR_NOINLINE static std::pair<int64_t, int64_t> valuesAt(const NumBlockInfo& info,
                                                             const char* payload,
                                                             uint64_t count,
                                                             uint64_t rankInBlock) {
    assert(rankInBlock > 0);
    return {valueAt(info, payload, count, rankInBlock - 1),
            valueAt(info, payload, count, rankInBlock)};
  }

  // The n values from the frame-aligned rankInBlock.
  static void decodeFrame(const NumBlockInfo& info, const char* payload,
                          uint64_t count, uint64_t rankInBlock, uint32_t n,
                          int64_t* out) {
    assert(rankInBlock + n <= count);
    if (info.kind() == NumBlockKind::RUNS) {
      forEachRun(info, payload, count, (uint32_t)rankInBlock,
                 (uint32_t)(rankInBlock + n),
                 [&](uint32_t from, uint32_t to, int64_t value) {
                   std::fill(out + (from - rankInBlock), out + (to - rankInBlock), value);
                 });
      return;
    }
    uint64_t slots[BULK_SIZE];
    unpackSlots(NumBlockCodecs::slots(info, payload, count), rankInBlock, n,
                info.bits(), slots);
    switch (info.kind()) {
    case NumBlockKind::DICT: {
      uint64_t dictSize = info.dictSize();
      for (uint32_t i = 0; i < n; i++) {
        out[i] = dictEntry(payload, dictSize, slots[i]);
      }
      return;
    }
    case NumBlockKind::FOR_PATCHED: {
      uint64_t base = info.baseBits;
      uint64_t gcd = info.gcd;
      for (uint32_t i = 0; i < n; i++) out[i] = (int64_t)(base + gcd * slots[i]);
      break;
    }
    default: {
      // ALP: branch free over the slots, with the scale hoisted so the loop
      // vectorizes; the exceptions are patched in after.
      assert(info.kind() == NumBlockKind::ALP_DOUBLE
             || info.kind() == NumBlockKind::ALP_FLOAT);
      double factor = NumColumnFormat::ALP_POW10[info.alpFactor()];
      double exponent = NumColumnFormat::ALP_POW10[info.alpExponent()];
      uint64_t base = info.baseBits;
      if (info.kind() == NumBlockKind::ALP_FLOAT) {
        for (uint32_t i = 0; i < n; i++) {
          out[i] = NumColumnFormat::alpDecodeFloat(
              NumColumnFormat::alpNumber((int64_t)(base + slots[i])), factor,
              exponent);
        }
      } else {
        for (uint32_t i = 0; i < n; i++) {
          out[i] = NumColumnFormat::alpDecodeDouble(
              NumColumnFormat::alpNumber((int64_t)(base + slots[i])), factor,
              exponent);
        }
      }
      break;
    }
    }
    forEachException(info, payload, count, rankInBlock, n,
                     [&](uint64_t rank, int64_t value) {
                       out[rank - rankInBlock] = value;
                     });
  }

  // The slots of a slotComparable non-FOR block that decode into [lo, hi]
  // (exceptions aside): every such kind decodes nondecreasingly in its
  // slot, so the slots form one interval.
  static NumColumnFormat::ResidualBounds slotBounds(
      const NumBlockInfo& info, const char* payload, int64_t lo, int64_t hi) {
    assert(info.slotComparable() && info.kind() != NumBlockKind::FOR);
    using Bounds = NumColumnFormat::ResidualBounds;
    if (hi < lo) return Bounds::empty();
    uint8_t bits = info.bits();
    NumBlockKind kind = info.kind();
    if (kind == NumBlockKind::FOR_PATCHED) {
      return NumColumnFormat::latticeBounds(info.baseBits, info.gcd, bits, lo,
                                            hi);
    }
    // The first slot below `limit` (a power of two at most 2^32) whose
    // value is not before v.
    auto partition = [](uint64_t limit, auto before) {
      uint64_t first = 0;
      uint64_t last = limit;
      while (first < last) {
        uint64_t mid = first + (last - first) / 2;
        if (before(mid)) first = mid + 1;
        else last = mid;
      }
      return first;
    };
    uint64_t lower, end;
    if (kind == NumBlockKind::DICT) {
      auto entry = [&](uint64_t code) {
        return loadUnaligned<int64_t>(payload + code * sizeof(int64_t));
      };
      uint64_t size = info.dictSize();
      lower = partition(size, [&](uint64_t c) { return entry(c) < lo; });
      end = partition(size, [&](uint64_t c) { return entry(c) <= hi; });
    } else {
      uint64_t limit = 1ULL << bits;
      auto value = [&](uint64_t slot) {
        return NumColumnFormat::alpDecode((int64_t)(info.baseBits + slot),
                                          info.alpExponent(),
                                          info.alpFactor(), kind);
      };
      lower = partition(limit, [&](uint64_t s) { return value(s) < lo; });
      end = partition(limit, [&](uint64_t s) { return value(s) <= hi; });
    }
    if (lower >= end) return Bounds::empty();
    return {(uint32_t)lower, (uint32_t)(end - 1)};
  }
};

// The payload bytes of a block of `count` values, from its descriptor
// alone: the extent every reader checks before it reads the block in place
// or through a window. SIZE_MAX, which no extent check passes, for a
// descriptor no writer produces (an unknown kind, or widths, counts or ALP
// scales out of range), so a corrupt descriptor fails there instead of
// steering a decode outside its block.
inline size_t encodedNumericBlockBytes(const NumBlockInfo& info, size_t count) noexcept {
  constexpr size_t INVALID = SIZE_MAX;
  constexpr size_t EXCEPTION_BYTES = sizeof(uint16_t) + sizeof(int64_t);
  uint8_t bits = info.bits();
  if (info.forPacked()) return LinearPack::packedByteSize(count, bits);
  if (info.raw()) return count * sizeof(int64_t);
  switch (info.kind()) {
  case NumBlockKind::DICT: {
    uint64_t size = info.dictSize();
    if (bits > 8 || size == 0 || size > NumColumnFormat::MAX_DICT_SIZE || (size - 1) >> bits) return INVALID;
    return size * sizeof(int64_t) + LinearPack::packedByteSize(count, bits);
  }
  case NumBlockKind::RUNS: {
    uint64_t runs = info.runCount();
    if (info.gcd == 0 || runs == 0 || runs > count || count > BlockRuns::MAX_COUNT) return INVALID;
    if (bits != NumBlockInfo::RAW_BITS && bits > NumBlockInfo::MAX_PACKED_BITS) return INVALID;
    size_t values = bits == NumBlockInfo::RAW_BITS ? runs * sizeof(int64_t) : LinearPack::packedByteSize(runs, bits);
    return BlockRuns::bytes((uint32_t)count, (uint32_t)runs) + values;
  }
  case NumBlockKind::FOR_PATCHED:
    if (info.gcd == 0) return INVALID;
    [[fallthrough]];
  case NumBlockKind::ALP_DOUBLE:
  case NumBlockKind::ALP_FLOAT: {
    if (bits > NumBlockInfo::MAX_PACKED_BITS || info.exceptions() > count) return INVALID;
    if (info.kind() != NumBlockKind::FOR_PATCHED) {
      uint8_t limit = info.kind() == NumBlockKind::ALP_FLOAT ? NumColumnFormat::ALP_MAX_EXPONENT_FLOAT
                                                             : NumColumnFormat::ALP_MAX_EXPONENT_DOUBLE;
      if ((info.gcd >> 16) != 0 || info.alpExponent() > limit || info.alpFactor() > info.alpExponent()) {
        return INVALID;
      }
    }
    return LinearPack::packedByteSize(count, bits) + info.exceptions() * EXCEPTION_BYTES;
  }
  default:
    return INVALID;
  }
}

// Shared numeric-column physical decode layer. Descriptors are read in place.
//
// The block-meta array must be 8-aligned - NumBlockInfo is a naturally aligned
// struct read straight off the mapping. NumColumnWriter::finish aligns it in
// the stream, so anything that RELOCATES a finished column has to preserve
// that; OrdMap appends columns into one buffer and pads to 8 (OrdMapImpl.h).
// The constructors assert it so a new relocator fails loudly rather than
// silently reading misaligned descriptors.
//
// WithGcd is a compile-time property of the column, not of a block: monotonic
// columns are written with gcd pinned to 1 (the slope carries any regular
// step), so their decode drops the field load and the multiply entirely rather
// than branching around them.
template <bool WithGcd>
class NumColumnT {
public:
  static constexpr uint32_t BLOCK_SIZE = NumColumnFormat::BLOCK_SIZE;
  static constexpr uint32_t BULK_SIZE = NumColumnFormat::BULK_SIZE;
  static constexpr int64_t ENDINDEX = std::numeric_limits<int64_t>::max();

private:
  friend class NumericPointBlock;

  const char* blocks = nullptr;
  const char* blockMeta = nullptr;
  int64_t nValues = 0;

  template<bool CheckGcd = true>
  static int64_t reconstruct(const NumBlockInfo& info, uint64_t rankInBlock,
                             uint64_t residual) {
    // Constant blocks are the common case for unordered numeric data, and
    // slopeTerm costs two multiplies that produce zero for them. The test is
    // per-block-shaped so it predicts; decodeFrame splits the same way.
    uint64_t scaled = residual;
    if (info.scaledSlope != 0) {
      scaled += (uint64_t)NumColumnFormat::slopeTerm(rankInBlock,
                                                     info.scaledSlope);
    }
    if constexpr (WithGcd) {
      return (int64_t)(info.baseBits + info.gcd * scaled);
    } else {
      if constexpr (CheckGcd) assert(info.gcd == 1);
      return (int64_t)(info.baseBits + scaled);
    }
  }

public:
  NumColumnT() = default;

  NumColumnT(const char* blocks, const char* blockMeta, int64_t nValues)
      : blocks(blocks), blockMeta(blockMeta), nValues(nValues) {
    // Descriptors are read in place, so a relocated column that lost its
    // 8-alignment lands here rather than in a misaligned load downstream.
    assert(((uintptr_t)blockMeta & (alignof(NumBlockInfo) - 1)) == 0);
  }

  bool has_value() const noexcept { return blocks != nullptr; }

  int64_t numValues() const {
    return nValues;
  }

  // Bytes before the block directory, including alignment padding.
  uint64_t payloadBytes() const { return (uint64_t)(blockMeta - blocks); }

  // Packed payload, alignment and block directory; excludes optional zones.
  uint64_t blockBytes() const {
    return payloadBytes() + (uint64_t)numBlocks() * sizeof(NumBlockInfo);
  }

  int64_t numBlocks() const {
    return (nValues + BLOCK_SIZE - 1) / BLOCK_SIZE;
  }

  // Read in place. NumBlockInfo is unaligned, so field access compiles to the
  // same loads a copy would make, without materializing the struct.
  const NumBlockInfo& blockInfo(int64_t blockNum) const {
    assert(blockNum >= 0 && blockNum < numBlocks());
    return ((const NumBlockInfo*)blockMeta)[blockNum];
  }

  std::optional<std::pair<uint64_t, uint64_t>> affineBlock(int64_t blockNum) const {
    const auto& info = blockInfo(blockNum);
    if (!info.forPacked() || info.bits() != 0 || ((uint64_t)info.scaledSlope & ((1ULL << NumColumnFormat::SLOPE_SHIFT) - 1))) return {};
    uint64_t step = (uint64_t)(info.scaledSlope >> NumColumnFormat::SLOPE_SHIFT);
    if constexpr (WithGcd) step *= info.gcd;
    return std::pair(info.baseBits, step);
  }

  int32_t valuesInBlock(int64_t blockNum) const {
    assert(blockNum >= 0 && blockNum < numBlocks());
    int64_t start = blockNum * (int64_t)BLOCK_SIZE;
    return (int32_t)std::min<int64_t>(BLOCK_SIZE, nValues - start);
  }

  // Block `blockNum`'s payload.
  const char* blockPayload(int64_t blockNum) const {
    return blocks + blockInfo(blockNum).payloadOffset();
  }


  // Rank intervals this block's encoding proves cannot match / all match
  // [lo, hi]; nullopt when the encoding proves nothing beyond its zones.
  std::optional<NumColumnFormat::RankBounds> rankBounds(
      int64_t blockNum, int64_t lo, int64_t hi) const {
    const auto& info = blockInfo(blockNum);
    if (!info.linearFit()) return std::nullopt;
    return NumColumnFormat::linearRankBounds(
        info, valueAt(blockNum * (int64_t)BLOCK_SIZE),
        (uint32_t)valuesInBlock(blockNum), lo, hi);
  }

  // The other kinds read out of line (codecValueAt), so the FOR read stays a
  // few instructions, and it is inlined wherever it is called: a filter's
  // per-document loops otherwise call it with the column's pointers reloaded
  // for every document.
  template<bool CheckGcd = true>
  LUXIR_INLINE int64_t valueAt(int64_t rank) const {
    assert(rank >= 0 && rank < nValues);
    uint64_t rankInBlock = (uint64_t)rank % BLOCK_SIZE;
    const NumBlockInfo& info =
        blockInfo((int64_t)((uint64_t)rank / BLOCK_SIZE));
    const char* payload = blocks + info.payloadOffset();
    if (!info.forPacked()) [[unlikely]] {
      if constexpr (WithGcd) {
        if (!info.raw()) return codecValueAt(rank);
      }
      assert(info.raw());
      return loadUnaligned<int64_t>(payload + rankInBlock * sizeof(int64_t));
    }
    uint64_t residual = LinearPack::select64(
        payload, rankInBlock, info.bits(), LinearPack::mask64(info.bits()));
    return reconstruct<CheckGcd>(info, rankInBlock, residual);
  }

  // valueAt in a block of the other kinds: out of line, so the FOR point
  // read stays a few instructions wherever it inlines.
  LUXIR_NOINLINE int64_t codecValueAt(int64_t rank) const {
    int64_t blockNum = rank / BLOCK_SIZE;
    const NumBlockInfo& info = blockInfo(blockNum);
    return NumBlockCodecs::valueAt(info, blocks + info.payloadOffset(),
                                   (uint64_t)valuesInBlock(blockNum),
                                   (uint64_t)rank % BLOCK_SIZE);
  }

  // Values at rank-1 and rank, with rank-1 defined as 0 at rank 0. This is how
  // monotonic columns are actually read - a doc's value range is the adjacent
  // pair - and the two ranks share a block except at a boundary, so resolve the
  // descriptor once instead of paying for it twice.
  template<bool CheckGcd = true>
  std::pair<int64_t, int64_t> valuesAt(int64_t rank) const {
    assert(rank >= 0 && rank < nValues);
    // Both cases where the pair does not share a descriptor: rank 0, which has
    // no predecessor, and a block boundary, where rank - 1 is the previous
    // block's last value. rank 0 has rankInBlock 0, so one test covers both.
    // Only rank 0 yields 0; a boundary reads each side normally.
    uint64_t rankInBlock = (uint64_t)rank % BLOCK_SIZE;
    if (rankInBlock == 0) {
      return {rank > 0 ? valueAt<CheckGcd>(rank - 1) : 0, valueAt<CheckGcd>(rank)};
    }
    const NumBlockInfo& info =
        blockInfo((int64_t)((uint64_t)rank / BLOCK_SIZE));
    const char* payload = blocks + info.payloadOffset();
    if (!info.forPacked()) {
      if constexpr (WithGcd) {
        if (!info.raw()) {
          return NumBlockCodecs::valuesAt(
              info, payload,
              (uint64_t)valuesInBlock((int64_t)((uint64_t)rank / BLOCK_SIZE)),
              rankInBlock);
        }
      }
      assert(info.raw());
      int64_t pair[2];
      memcpy(pair, payload + (rankInBlock - 1) * sizeof(int64_t), sizeof(pair));
      return {pair[0], pair[1]};
    }
    uint64_t mask = LinearPack::mask64(info.bits());
    uint64_t prev = LinearPack::select64(payload, rankInBlock - 1, info.bits(), mask);
    uint64_t cur = LinearPack::select64(payload, rankInBlock, info.bits(), mask);
    return {reconstruct<CheckGcd>(info, rankInBlock - 1, prev),
            reconstruct<CheckGcd>(info, rankInBlock, cur)};
  }

  // Decode a slotComparable block's packed slots without restoring values:
  // FOR residuals, DICT codes, ALP scaled integers less their least,
  // FOR_PATCHED residuals (0 at an exception). Returns the global rank of
  // out[0] and the number of valid values in count.
  int64_t decodeResidualFrame(int64_t rank, uint32_t* out,
                              uint32_t& count) const {
    assert(rank >= 0 && rank < nValues);
    int64_t start = rank / BULK_SIZE * BULK_SIZE;
    int64_t blockNum = start / BLOCK_SIZE;
    const auto& info = blockInfo(blockNum);
    assert(info.slotComparable());
    count = (uint32_t)std::min<int64_t>(BULK_SIZE, nValues - start);
    const char* packed = blocks + info.payloadOffset();
    if constexpr (WithGcd) {
      // A DICT block's dictionary comes before its codes.
      if (!info.forPacked()) [[unlikely]] {
        if (info.kind() == NumBlockKind::DICT) packed += info.dictSize() * sizeof(int64_t);
      }
    }
    LinearPack::unpack128(packed, (uint64_t)start % BLOCK_SIZE, count,
                          info.bits(), LinearPack::mask32(info.bits()), out);
    return start;
  }

  // The slots of a slotComparable block whose values (exceptions aside) lie
  // in [lo, hi], as an interval; nullopt for a block that is not.
  std::optional<NumColumnFormat::ResidualBounds> slotBounds(
      int64_t blockNum, int64_t lo, int64_t hi) const {
    const auto& info = blockInfo(blockNum);
    if (!info.slotComparable()) return std::nullopt;
    if (info.residualComparable()) {
      return NumColumnFormat::residualBounds(info, lo, hi);
    }
    if constexpr (WithGcd) {
      return NumBlockCodecs::slotBounds(info, blocks + info.payloadOffset(),
                                        lo, hi);
    }
    assert(false);
    return std::nullopt;
  }

  // f(slot, value) for each slot value of a slotComparable block of a few
  // bits, by the value it decodes to, exceptions aside: every width's worth of
  // them, or a DICT block's codes.
  template <class F>
  void forEachSlotValue(int64_t blockNum, F&& f) const {
    const NumBlockInfo& info = blockInfo(blockNum);
    assert(info.slotComparable());
    uint32_t count = 1u << info.bits();
    if (info.residualComparable()) {
      for (uint32_t slot = 0; slot < count; slot++) f(slot, reconstruct(info, 0, slot));
    } else if constexpr (WithGcd) {
      if (info.kind() == NumBlockKind::DICT) {
        auto entries = dictionary(blockNum);
        for (uint32_t code = 0; code < entries.size(); code++) f(code, entries[code]);
      } else {
        for (uint32_t slot = 0; slot < count; slot++) f(slot, NumBlockCodecs::patchedValue(info, slot));
      }
    }
  }

  // A DICT block's dictionary: its distinct values, ascending, indexed by
  // the codes decodeResidualFrame yields.
  class Dictionary {
    const char* entries;
    uint32_t count;

  public:
    Dictionary(const char* entries, uint32_t count) : entries(entries), count(count) {}
    uint32_t size() const { return count; }
    int64_t operator[](uint32_t code) const {
      assert(code < count);
      return loadUnaligned<int64_t>(entries + code * sizeof(int64_t));
    }
  };

  Dictionary dictionary(int64_t blockNum) const {
    const NumBlockInfo& info = blockInfo(blockNum);
    assert(info.kind() == NumBlockKind::DICT);
    return {blocks + info.payloadOffset(), (uint32_t)info.dictSize()};
  }

  // Whether block `blockNum` yields its values as runs (forEachRun): a RUNS
  // block, or a constant one.
  bool runShaped(int64_t blockNum) const {
    return blockInfo(blockNum).runShaped();
  }

  // f(begin, end, value) for each run of equal values over ranks [begin,
  // end), clipped to them, in rank order; [begin, end) lies in one
  // runShaped block. A run here is the stored run (RUNS) or the whole
  // block (constant), so adjacent calls can repeat a value.
  template <class F>
  LUXIR_INLINE void forEachRun(int64_t begin, int64_t end, F&& f) const {
    assert(begin >= 0 && begin < end && end <= nValues);
    int64_t blockNum = begin / BLOCK_SIZE;
    int64_t blockStart = blockNum * (int64_t)BLOCK_SIZE;
    assert(end <= blockStart + valuesInBlock(blockNum));
    const NumBlockInfo& info = blockInfo(blockNum);
    assert(info.runShaped());
    if (info.constant()) {
      f(begin, end, (int64_t)info.baseBits);
      return;
    }
    if constexpr (WithGcd) {
      NumBlockCodecs::forEachRun(info, blocks + info.payloadOffset(),
          (uint64_t)valuesInBlock(blockNum), (uint32_t)(begin - blockStart),
          (uint32_t)(end - blockStart),
          [&](uint32_t from, uint32_t to, int64_t value) LUXIR_INLINE {
            f(blockStart + from, blockStart + to, value);
          });
    }
  }

  // Calls f(rank, value) for each exception of a patched block in [rank,
  // rank + n), all in one block, by rank.
  template <class F>
  void forEachException(int64_t rank, uint32_t n, F&& f) const {
    assert(rank >= 0 && rank + n <= nValues);
    int64_t blockNum = rank / BLOCK_SIZE;
    const auto& info = blockInfo(blockNum);
    if constexpr (WithGcd) {
      if (info.exceptions() == 0) return;
      int64_t blockStart = blockNum * (int64_t)BLOCK_SIZE;
      NumBlockCodecs::forEachException(
          info, blocks + info.payloadOffset(),
          (uint64_t)valuesInBlock(blockNum), (uint64_t)(rank - blockStart), n,
          [&](uint64_t rankInBlock, int64_t value) {
            f(blockStart + (int64_t)rankInBlock, value);
          });
    } else {
      assert(info.exceptions() == 0);
    }
  }

  // Maximum span per requested value for choosing frame decode over point reads.
  static constexpr int64_t MAX_DOCS_PER_VALUE = LinearPack::HAS_VECTOR_UNPACK32 ? 16 : 8;

  // Decode the 128-aligned frame containing rank. Returns the global rank of
  // out[0] and stores the number of valid values in count.
  //
  // Deliberately out of line. This runs once per 128 values, but it carries
  // every format variant (raw, packed-narrow with three scale-loop shapes,
  // packed-wide, the other block kinds), so inlining it into a caller's
  // per-value loop bloats that loop and spills its cursor state to the
  // stack. Measured on dense numeric faceting: inlined, the per-value path
  // reloads the frame bounds from stack every iteration and the whole
  // facet is ~25% slower.
  LUXIR_NOINLINE int64_t decodeFrame(int64_t rank, int64_t* out,
                                     uint32_t& count) const {
    assert(rank >= 0 && rank < nValues);
    int64_t start = rank / BULK_SIZE * BULK_SIZE;
    int64_t blockNum = start / BLOCK_SIZE;
    uint64_t rankInBlock = (uint64_t)start % BLOCK_SIZE;
    const NumBlockInfo& info = blockInfo(blockNum);
    count = (uint32_t)std::min<int64_t>(BULK_SIZE, nValues - start);
    const char* payload = blocks + info.payloadOffset();

    if (!info.forPacked()) {
      if constexpr (WithGcd) {
        if (!info.raw()) {
          codecDecodeFrame(start, out, count);
          return start;
        }
      }
      assert(info.raw());
      memcpy(out, payload + rankInBlock * sizeof(int64_t),
             count * sizeof(int64_t));
      return start;
    }

    if (info.bits() <= 32) {
      uint32_t residuals[BULK_SIZE];
      LinearPack::unpack128(payload, rankInBlock, count, info.bits(),
                            LinearPack::mask32(info.bits()), residuals);
      if (info.gcd == 1 && info.scaledSlope == 0) {
        for (uint32_t i = 0; i < count; i++) {
          out[i] = (int64_t)(info.baseBits + residuals[i]);
        }
      } else if (info.scaledSlope == 0) {
        for (uint32_t i = 0; i < count; i++) {
          out[i] = (int64_t)(info.baseBits +
              info.gcd * (uint64_t)residuals[i]);
        }
      } else {
        for (uint32_t i = 0; i < count; i++) {
          out[i] = reconstruct(info, rankInBlock + i, residuals[i]);
        }
      }
      return start;
    }

    uint64_t mask = LinearPack::mask64(info.bits());
    for (uint32_t i = 0; i < count; i++) {
      uint64_t residual = LinearPack::select64(
          payload, rankInBlock + i, info.bits(), mask);
      out[i] = reconstruct(info, rankInBlock + i, residual);
    }
    return start;
  }

  // decodeFrame for a block of the other kinds, from the frame-aligned
  // `start`: out of line, so their slot buffers and loops stay out of the
  // FOR decode's frame and prologue.
  LUXIR_NOINLINE void codecDecodeFrame(int64_t start, int64_t* out, uint32_t count) const {
    int64_t blockNum = start / BLOCK_SIZE;
    const NumBlockInfo& info = blockInfo(blockNum);
    NumBlockCodecs::decodeFrame(info, blocks + info.payloadOffset(), (uint64_t)valuesInBlock(blockNum),
                                (uint64_t)start % BLOCK_SIZE, count, out);
  }

  class Bulk {
    // Place the decode destination on a cache-line boundary. Cursor state
    // follows the buffer so adding fields cannot shift its frames.
    alignas(64) int64_t decoded[BULK_SIZE];
    const NumColumnT& column;
    int64_t index_ = -1;
    int64_t decodedStart = -1;
    uint32_t decodedCount = 0;

    LUXIR_INLINE bool contains(int64_t rank) const {
      return (uint64_t)rank - (uint64_t)decodedStart < decodedCount;
    }

    void decode(int64_t index) {
      decodedStart = column.decodeFrame(index, decoded, decodedCount);
    }

  public:
    explicit Bulk(const NumColumnT& column) : column(column) {}

    int64_t index() const {
      return index_;
    }

    int64_t value() const {
      assert(contains(index_));
      return decoded[index_ - decodedStart];
    }

    int64_t next() {
      if (++index_ >= column.numValues()) {
        index_ = ENDINDEX;
        return index_;
      }
      if (!contains(index_)) decode(index_);
      return index_;
    }

    int64_t advance(int64_t target) {
      assert(target > index_);
      index_ = target;
      if (index_ >= column.numValues()) {
        index_ = ENDINDEX;
        return index_;
      }
      if (!contains(index_)) decode(index_);
      return index_;
    }

    // Always inlined, like the doc iterator's advance: the column walks call
    // it once per value, and only the frame decode belongs out of line.
    LUXIR_INLINE int64_t valueAt(int64_t index) {
      assert(index >= 0 && index < column.numValues());
      uint64_t offset = (uint64_t)index - (uint64_t)decodedStart;
      if (offset >= decodedCount) {
        decode(index);
        offset = (uint64_t)index - (uint64_t)decodedStart;
      }
      return decoded[offset];
    }

    // The decoded values from index on, at least one.
    LUXIR_INLINE std::span<const int64_t> valuesFrom(int64_t index) {
      assert(index >= 0 && index < column.numValues());
      if (!contains(index)) decode(index);
      size_t offset = (size_t)(index - decodedStart);
      return {decoded + offset, decodedCount - offset};
    }

    void read(int64_t first, std::span<int64_t> out) {
      assert(first >= 0 && first <= column.numValues()
          && out.size() <= (size_t)(column.numValues() - first));
      while (!out.empty()) {
        size_t count;
        if ((first & (BULK_SIZE - 1)) == 0 && out.size() >= BULK_SIZE) {
          // A complete frame can decode directly into the destination.
          uint32_t frameCount;
          column.decodeFrame(first, out.data(), frameCount);
          assert(frameCount == BULK_SIZE);
          count = BULK_SIZE;
        } else {
          // A destination block boundary can split this frame.
          if (!contains(first)) decode(first);
          size_t offset = (size_t)(first - decodedStart);
          count = std::min(out.size(), decodedCount - offset);
          std::memcpy(out.data(), decoded + offset, count * sizeof(int64_t));
        }
        first += (int64_t)count;
        out = out.subspan(count);
      }
    }
  };
};

// General numeric columns: values are arbitrary, so a per-block common divisor
// is worth finding (coarse-granularity dates are the shape that pays for it).
using NumColumn = NumColumnT<true>;

// Point reads at scattered ranks of one DICT block, or of one RUNS block of
// at most MAX_RUNS runs, with the block's descriptor read once: a DICT read
// is a code select and an entry load, and a RUNS read counts the run ends at
// or below the rank against ends held in registers, then loads the run's
// value - no search, and no load the next read waits on. A walk under a
// sparse array domain opens one per block of those kinds it point-reads
// (walkIntColZones); NumColumn::valueAt reads the same values.
class NumBlockPointReader {
public:
  static constexpr uint32_t MAX_RUNS = 32;

private:
  // RUNS: run ends (exclusive) as int16 lanes, INT16_MAX past the last run.
  // Unaligned, so a walk that keeps a reader needs no realigned frame.
  int16_t ends[MAX_RUNS];
  const char* slots = nullptr;  // DICT codes or RUNS values
  const char* dict = nullptr;   // DICT entries
  uint64_t base = 0;
  uint64_t gcd = 1;
  // The last DICT entry or RUNS run: a read is bounded by it, so damaged
  // codes or ends cannot move it outside the block.
  uint32_t last = 0;
  uint8_t bits = 0;
  bool runs = false;

  // The run holding rankInBlock: the ends at or below it.
  LUXIR_INLINE uint32_t runAt(uint32_t rankInBlock) const {
#if defined(__AVX2__)
    __m256i rank = _mm256_set1_epi16((int16_t)rankInBlock);
    __m256i low = _mm256_loadu_si256((const __m256i*)ends);
    __m256i high = _mm256_loadu_si256((const __m256i*)(ends + 16));
    uint32_t above = (uint32_t)std::popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(low, rank)))
        + (uint32_t)std::popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(high, rank)));
    return MAX_RUNS - above / 2;
#else
    uint32_t run = 0;
    for (uint32_t i = 0; i < MAX_RUNS; i++) run += ends[i] <= (int16_t)rankInBlock;
    return run;
#endif
  }

  // Loads the runCount <= MAX_RUNS uint16 ends at `at` (BlockRuns), and
  // INT16_MAX past them. The AVX2 loads mask by 32-bit element, so they
  // touch no byte past the ends' last pair; a lane past the last end
  // that the pair still covers is replaced like the others.
  void loadEnds(const char* at, uint32_t runCount) {
#if defined(__AVX2__)
    __m256i pairs = _mm256_set1_epi32((int32_t)((runCount + 1) / 2));
    __m256i lowMask = _mm256_cmpgt_epi32(pairs, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256i highMask = _mm256_cmpgt_epi32(pairs, _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15));
    __m256i low = _mm256_maskload_epi32((const int*)at, lowMask);
    __m256i high = _mm256_maskload_epi32((const int*)(at + 32), highMask);
    __m256i last = _mm256_set1_epi16((int16_t)(runCount - 1));
    __m256i past = _mm256_set1_epi16(INT16_MAX);
    __m256i lowPast = _mm256_cmpgt_epi16(
        _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), last);
    __m256i highPast = _mm256_cmpgt_epi16(
        _mm256_setr_epi16(16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31), last);
    _mm256_storeu_si256((__m256i*)ends, _mm256_blendv_epi8(low, past, lowPast));
    _mm256_storeu_si256((__m256i*)(ends + 16), _mm256_blendv_epi8(high, past, highPast));
#else
    for (uint32_t r = 0; r < MAX_RUNS; r++) {
      ends[r] = r < runCount ? (int16_t)loadUnaligned<uint16_t>(at + r * sizeof(uint16_t)) : INT16_MAX;
    }
#endif
  }

public:
  // Prepares block `blockNum`; false for a block of another kind or a RUNS
  // block of more runs, which NumColumn::valueAt reads instead.
  bool open(const NumColumn& column, int64_t blockNum) {
    const NumBlockInfo& info = column.blockInfo(blockNum);
    const char* payload = column.blockPayload(blockNum);
    bits = info.bits();
    if (info.kind() == NumBlockKind::DICT) {
      runs = false;
      dict = payload;
      slots = payload + info.dictSize() * sizeof(int64_t);
      last = (uint32_t)info.dictSize() - 1;
      return true;
    }
    if (info.kind() != NumBlockKind::RUNS || info.runCount() > MAX_RUNS) return false;
    uint32_t count = (uint32_t)column.valuesInBlock(blockNum);
    uint32_t runCount = (uint32_t)info.runCount();
    loadEnds(payload + BlockRuns::frames(count) * sizeof(uint16_t), runCount);
    runs = true;
    slots = payload + BlockRuns::bytes(count, runCount);
    last = runCount - 1;
    base = info.baseBits;
    gcd = info.gcd;
    return true;
  }

  LUXIR_INLINE int64_t valueAt(uint32_t rankInBlock) const {
    if (runs) {
      uint32_t run = std::min(runAt(rankInBlock), last);
      if (bits == NumColumnFormat::RAW_BITS) {
        return loadUnaligned<int64_t>(slots + run * sizeof(int64_t));
      }
      return (int64_t)(base + gcd * LinearPack::select64(slots, run, bits, LinearPack::mask64(bits)));
    }
    uint64_t code = LinearPack::select64(slots, rankInBlock, bits, LinearPack::mask64(bits));
    return loadUnaligned<int64_t>(dict + std::min<uint64_t>(code, last) * sizeof(int64_t));
  }
};
// Monotonic columns: written with gcd pinned to 1, so the decode drops it.
using MonoColumn = NumColumnT<false>;


} // namespace luxir
