// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <bit>
#include <cassert>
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

  void bind(ReadPart input) { part = input; size = input.whole().extent().length(); }
  ReadView read(uint64_t offset, uint64_t bytes) {
    if (offset > size || bytes > size - offset) throw SegmentCorruptError("value range exceeds its column");
    if (!bytes) return {};
    if (offset < begin || offset + bytes > begin + data.size()) {
      begin = offset & ~(page - 1);
      uint64_t n = std::min(size - begin, std::max(page, offset - begin + bytes));
      data = {};
      data = pin.emplace().scope.pin(part->subrange(begin, n));
    }
    return data.subspan(offset - begin, bytes);
  }
};

} // namespace luxir
