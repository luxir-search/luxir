// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "NumColumn.h"
#include "luxir/reader/ReaderErrors.h"

namespace luxir {

// Point reads of one checked numeric block through a byte window. A FOR
// block (packed or raw) is read through the exact bytes its ranks occupy.
// A point read of another kind (NumBlockKind) needs more than its slot, and
// a window is one byte interval, so it spans:
//   DICT         the dictionary and the codes of every rank before the
//                window's end: the block's first bytes
//   ALP_*,       the slots of its ranks, as FOR, in a block without
//   FOR_PATCHED  exceptions; in one with exceptions, from those slots
//                through the exceptions that end the block
//   RUNS         the block: only its layout says which run value a rank
//                reads. The writer bounds a run block's size
//                (NumBlockPlanner::RUNS_MIN_LENGTH: about 5 KB at most).
// What a window holds beyond its slots is checked when it is decoded: a
// dictionary code inside its dictionary, a run layout and exception ranks
// as a writer leaves them.
class NumericPointBlock {
  const NumBlockInfo& info; // Borrowed from the descriptor table.
  uint32_t count; // Includes the short final block's actual value count.
  SegmentReadContext context;

  bool forFrame() const { return info.forPacked() || info.raw(); }

  // The slots of a block of another kind read by their ranks alone, as a
  // FOR block's residuals are: a patched block without exceptions.
  bool slotsAlone() const { return info.patched() && info.exceptions() == 0; }

  static constexpr size_t EXCEPTION_BYTES = sizeof(uint16_t) + sizeof(int64_t);

  // Out of line: FOR and raw blocks decode without it.
  template <class Ranks>
  LUXIR_NOINLINE static void decodeCodec(const NumBlockInfo& info, ReadView bytes, const LinearPack::Window& window,
                                         uint32_t count, const SegmentReadContext& context, Ranks&& ranks) {
    const char* payload = bytes.data();
    switch (info.kind()) {
    case NumBlockKind::DICT: {
      uint64_t dictSize = info.dictSize();
      uint64_t dictBytes = dictSize * sizeof(int64_t);
      if (window.offset != 0 || bytes.size() != window.bytes || bytes.size() < dictBytes) {
        context.invalid("numeric dictionary window does not match its block");
      }
      uint8_t bits = info.bits();
      uint64_t mask = LinearPack::mask64(bits);
      ranks([&](uint32_t rank) {
        assert(rank < window.end);
        uint64_t code = LinearPack::select64(payload + dictBytes, rank, bits, mask);
        if (code >= dictSize) [[unlikely]] context.invalid("numeric dictionary code outside its dictionary");
        return loadUnaligned<int64_t>(payload + code * sizeof(int64_t));
      });
      return;
    }
    case NumBlockKind::RUNS: {
      uint64_t values = window.end;
      if (window.first != 0 || window.offset != 0 || bytes.size() != encodedNumericBlockBytes(info, values)) {
        context.invalid("numeric run window does not match its block");
      }
      if (!NumBlockCodecs::validStructure(info, payload, values)) context.invalid("invalid numeric run layout");
      ranks([&](uint32_t rank) {
        assert(rank < values);
        return NumBlockCodecs::valueAt(info, payload, values, rank);
      });
      return;
    }
    default: {
      // Patched kinds. The exceptions end the block, and so the window.
      uint64_t exceptions = info.exceptions();
      if (bytes.size() < exceptions * EXCEPTION_BYTES) context.invalid("numeric exception window does not match its block");
      const char* tail = payload + bytes.size() - exceptions * EXCEPTION_BYTES;
      if (exceptions != 0 && !NumBlockCodecs::validExceptions(tail, exceptions, count)) {
        context.invalid("invalid numeric exception ranks");
      }
      auto packed = window.bind(bytes);
      ranks([&](uint32_t rank) {
        uint64_t slot = packed.select64(rank);
        // An exception's own slot reads 0, so only a 0 slot searches them.
        if (slot == 0 && exceptions != 0) {
          std::optional<int64_t> exception;
          NumBlockCodecs::forEachException(tail, exceptions, rank, 1, [&](uint64_t, int64_t value) { exception = value; });
          if (exception) return *exception;
        }
        return NumBlockCodecs::patchedValue(info, slot);
      });
      return;
    }
    }
  }

public:
  NumericPointBlock(const NumBlockInfo& info, uint32_t count, uint64_t payloadBytes,
                    const SegmentReadContext& context)
      : info(info), count(count), context(context) {
    if (forFrame() && !info.gcd) context.invalid("invalid numeric block GCD");
    // Also rejects a FOR width between the packed widths and RAW, and a
    // descriptor of another kind whose fields that kind cannot hold.
    auto bytes = encodedNumericBlockBytes(info, count);
    if (bytes == SIZE_MAX) {
      context.invalid(info.kind() == NumBlockKind::FOR ? "invalid numeric block width" : "invalid numeric block kind");
    }
    auto offset = info.payloadOffset();
    if (offset > payloadBytes || bytes > payloadBytes - offset) {
      context.invalid("numeric block exceeds its encoded column");
    }
  }

  // Monotonic columns are FOR only (NumColumnT<false> decodes no other
  // kind), with gcd pinned to 1.
  static NumericPointBlock monotonic(const NumBlockInfo& info, uint32_t count, uint64_t payloadBytes,
                                    const SegmentReadContext& context) {
    if (info.gcd != 1 || (!info.forPacked() && !info.raw())) {
      context.invalid("invalid monotonic endpoint block encoding");
    }
    return NumericPointBlock(info, count, payloadBytes, context);
  }

  uint64_t payloadOffset() const { return info.payloadOffset(); }

  static uint64_t blockBase(uint64_t rank) {
    return rank - rank % NumColumnFormat::BLOCK_SIZE;
  }

  // The exclusive end and next sorted rank belong to the same validated block.
  // A window of another kind that spans more than its slots (the class
  // comment) takes every rank of its block: a second window would read the
  // shared bytes again.
  bool touches(uint32_t end, uint32_t next) const {
    assert(end <= count && next < count);
    if (next <= end) return true;
    if (info.raw()) return false;
    if (!info.forPacked() && !slotsAlone()) return true;
    auto bits = info.bits();
    return (next * bits >> 3) <= LinearPack::packedByteSize(end, bits);
  }

  LinearPack::Window window(uint32_t first, uint32_t end) const {
    assert(first < end && end <= count);
    if (info.forPacked()) return LinearPack::window(count, first, end, info.bits());
    if (info.raw()) return {first, end, first * sizeof(int64_t), (end - first) * sizeof(int64_t), info.bits(), 0};
    switch (info.kind()) {
    case NumBlockKind::DICT: {
      auto codes = LinearPack::window(count, 0, end, info.bits());
      codes.bytes += info.dictSize() * sizeof(int64_t);
      return codes;
    }
    case NumBlockKind::RUNS:
      return {0, count, 0, encodedNumericBlockBytes(info, count), info.bits(), 0};
    default: {
      auto slots = LinearPack::window(count, first, end, info.bits());
      if (info.exceptions() != 0) slots.bytes = encodedNumericBlockBytes(info, count) - slots.offset;
      return slots;
    }
    }
  }

  // Whether `half`, a window over some of `parent`'s ranks, is worth
  // reading after `parent` was refused. A window that spans more than its
  // slots can keep its parent's whole extent, and the same read would be
  // refused again; a window of slots alone always narrows toward one slot.
  bool narrows(const LinearPack::Window& half, const LinearPack::Window& parent) const {
    return forFrame() || slotsAlone() || half.bytes < parent.bytes;
  }

  void decode(ReadView bytes, const LinearPack::Window& window, auto&& ranks) const {
    decode(info, bytes, window, ranks, count, context);
  }

  // The planner has already checked the descriptor and built the window.
  // `count` is the block's value count, which bounds a patched block's
  // exception ranks; a FOR block needs neither it nor `context`.
  static void decode(const NumBlockInfo& info, ReadView bytes, const LinearPack::Window& window, auto&& ranks,
                     uint32_t count = NumColumnFormat::BLOCK_SIZE, const SegmentReadContext& context = {}) {
    if (info.forPacked()) {
      auto packed = window.bind(bytes);
      ranks([&](uint32_t rank) { return NumColumn::reconstruct(info, rank, packed.select64(rank)); });
    } else if (!info.raw()) {
      decodeCodec(info, bytes, window, count, context, ranks);
    } else {
      ranks([&](uint32_t rank) { return loadUnaligned<int64_t>(bytes.data() + (rank - window.first) * sizeof(int64_t)); });
    }
  }
};

} // namespace luxir
