// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <bit>
#include <cassert>
#include <tuple>
#include <utility>
#include "luxir/reader/ReaderErrors.h"
#include "luxir/store/InputFile.h"
#include "luxir/store/OperationReadScope.h"

namespace luxir {

// One replaceable storage pin per active column stream. Larger individual
// values are contiguous for the caller; ordinary reads share a 64 KiB page.
class ColumnRange {
  std::optional<ReadPart> part;
  std::optional<OperationReadScope> pin;
  uint64_t begin = 0, size = 0;
  uint64_t page = PAGE_BYTES;
  ReadView data;
public:
  static constexpr uint64_t PAGE_BYTES = 64 << 10;

  ColumnRange() = default;
  // A larger power of two makes fewer, longer reads of a cold file.
  explicit ColumnRange(uint64_t page) : page(page) { assert(std::has_single_bit(page) && page >= PAGE_BYTES); }

  // What read() pins to serve [offset, offset + bytes) of a column of `size`
  // bytes: start and length.
  static std::pair<uint64_t, uint64_t> extent(uint64_t offset, uint64_t bytes, uint64_t size,
                                              uint64_t page = PAGE_BYTES) {
    uint64_t start = offset & ~(page - 1);
    return {start, std::min(size - start, std::max(page, offset - start + bytes))};
  }

  void bind(ReadPart input) { part = input; size = input.whole().extent().length(); }
  ReadView read(uint64_t offset, uint64_t bytes) {
    if (offset > size || bytes > size - offset) throw SegmentCorruptError("value range exceeds its column");
    if (!bytes) return {};
    if (offset < begin || offset + bytes > begin + data.size()) {
      uint64_t n;
      std::tie(begin, n) = extent(offset, bytes, size, page);
      data = {};
      data = pin.emplace().scope.pin(part->subrange(begin, n));
    }
    return data.subspan(offset - begin, bytes);
  }
};

} // namespace luxir
