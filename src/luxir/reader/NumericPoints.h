// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "DocsReader.h"
#include "OrdinalReadObserver.h"
#include "luxir/codec/NumColumn.h"
#include "luxir/store/ReadScopeAccess.h"

namespace luxir {

// Catalog-only access to a single-valued numeric column, one value at a time.
// The block directory (32 bytes per 4096 values) and a sparse column's docs
// bitmap are read whole; a value reads only the bytes that hold it.
class NumericPoints {
public:
  static constexpr uint32_t BLOCK_SIZE = NumColumnFormat::BLOCK_SIZE;

  field_parts::Slice payload; // Value blocks and the padding before the index.
  field_parts::Slice directory; // Block descriptors at the start of the index.
  field_parts::Slice bitmap; // Docs bitmap of a sparse column, else empty.
  uint64_t blocksBytes;
  int64_t count; // One value per doc with the field.
  int32_t maxDoc;

  struct Window {
    uint64_t start, bytes; // Relative to the payload.
    uint32_t shift; // First bit of a packed value within the window.
  };

  static bool supports(const DecodedFieldRecord& field) {
    return field.numberColumn() && !field.endValueRanks() && field.docsWithField > 0 &&
        field.numValues == field.docsWithField;
  }

  NumericPoints(const DecodedFieldRecord& field, int32_t maxDoc)
      : blocksBytes(field.numberColumn()->blocksBytes), count(field.numValues), maxDoc(maxDoc) {
    assert(supports(field));
    const auto& column = *field.numberColumn();
    auto index = column.index();
    payload = {column.location, index.location.offset() - column.location.offset()};
    uint64_t descriptors = (uint64_t)NumColumnFormat::blockCount(count) * sizeof(NumBlockInfo);
    if (descriptors > index.bytes) throw SegmentCorruptError("numeric block directory exceeds its index");
    directory = index.subSlice(0, descriptors);
    if (field.docsWithField != maxDoc) bitmap = field.docsBitmap();
  }

  bool dense() const { return !bitmap; }

  // The directory bound for a run. Each descriptor is checked against the payload once it is used.
  class Blocks {
    const NumericPoints* points = nullptr;
    const char* descriptors = nullptr;

  public:
    Blocks() = default;
    Blocks(const NumericPoints& points, ReadView view) : points(&points), descriptors(view.data()) {
      if (view.size() != points.directory.bytes || !view.data()) {
        throw std::out_of_range("numeric directory view does not match its extent");
      }
    }

    NumBlockInfo blockAt(int64_t block) const {
      assert(block >= 0 && block * BLOCK_SIZE < points->count);
      NumBlockInfo info;
      memcpy(&info, descriptors + block * sizeof(info), sizeof(info));
      uint64_t values = std::min<int64_t>(BLOCK_SIZE, points->count - block * BLOCK_SIZE);
      auto bits = info.bits();
      if (bits > NumColumnFormat::MAX_PACKED_BITS && bits != NumBlockInfo::RAW_BITS) {
        throw SegmentCorruptError("invalid numeric block width");
      }
      uint64_t bytes = info.forPacked() ? LinearPack::packedByteSize(values, bits) : values * sizeof(int64_t);
      if (info.payloadOffset() > points->blocksBytes || bytes > points->blocksBytes - info.payloadOffset()) {
        throw SegmentCorruptError("numeric block exceeds its encoded column");
      }
      return info;
    }
  };

  // The bytes that hold one value of a checked block.
  static Window window(int64_t rank, const NumBlockInfo& info) {
    uint64_t within = (uint64_t)rank % BLOCK_SIZE;
    if (!info.forPacked()) return {info.payloadOffset() + within * sizeof(int64_t), sizeof(int64_t), 0};
    uint64_t bit = within * info.bits();
    uint32_t shift = (uint32_t)bit & 7;
    return {info.payloadOffset() + (bit >> 3), info.bits() ? (shift + info.bits() + 7) >> 3 : 0, shift};
  }

  static int64_t value(int64_t rank, const NumBlockInfo& info, const char* data, uint32_t shift) {
    return NumColumn::pointValue(info, (uint64_t)rank % BLOCK_SIZE, data, shift);
  }

  class Cursor;
};

// A scalar reader on one typed payload. Only the current window is reusable,
// unless the cursor was given the whole payload. Views outlive the cursor.
class NumericPoints::Cursor {
  const NumericPoints& points;
  SegmentCore& core;
  ReadScopeAccess& pins;
  Blocks blocks;
  std::optional<ReadPart> part; // Opened with the first nonempty window.
  ReadScopeAccess::ItemRead item;
  const char* window = nullptr;
  uint64_t windowStart = 0; // Relative to the payload.
  uint64_t windowEnd = 0;
  int64_t currentBlock = -1;
  NumBlockInfo info{};

  [[gnu::noinline]] void open() {
    part.emplace(core.part(points.payload, PartKind::COLUMN));
    if (core.isCached(points.payload)) item.open(pins, part->whole().file(), 1);
  }

  [[gnu::noinline]] const char* pin(uint64_t start, uint64_t bytes) {
    auto view = pins.tryPin(part->subrange(start, bytes));
    if (!view) return nullptr;
    if (view->size() != bytes || !view->data()) [[unlikely]] {
      throw std::out_of_range("numeric point view does not match its extent");
    }
    return view->data();
  }

  [[gnu::always_inline]] const char* bind(uint64_t start, uint64_t bytes) {
    uint64_t end = start + bytes;
    if (end <= windowEnd && start >= windowStart) return window + (start - windowStart);
    if (!part) [[unlikely]] open();
    auto* data = item.tryBindScratch(*part, start, bytes, [&] { return pin(start, bytes); });
    if (!data) [[unlikely]] {
      windowEnd = 0;
      return nullptr;
    }
    window = data;
    windowStart = start;
    windowEnd = end;
    observeOrdinalRead([&] { return part->subrange(start, bytes); });
    return data;
  }

public:
  // `whole`, when given, is the bound payload and every read hits it.
  Cursor(const NumericPoints& points, SegmentCore& core, ReadScopeAccess& pins, ReadView directory,
         const char* whole = nullptr)
      : points(points), core(core), pins(pins), blocks(points, directory) {
    if (whole) {
      window = whole;
      windowEnd = points.blocksBytes;
    }
  }

  const NumBlockInfo& block() const { return info; }

  // False when the value's bytes are not resident.
  [[gnu::always_inline]] bool tryValue(int64_t rank, int64_t& value) {
    assert(rank >= 0 && rank < points.count);
    int64_t block = rank / BLOCK_SIZE;
    if (block != currentBlock) {
      info = blocks.blockAt(block);
      currentBlock = block;
    }
    auto [start, bytes, shift] = NumericPoints::window(rank, info);
    const char* data = nullptr;
    if (bytes) {
      data = bind(start, bytes);
      if (!data) return false;
    }
    value = NumericPoints::value(rank, info, data, shift);
    return true;
  }
};

} // namespace luxir
