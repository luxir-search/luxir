// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "Postings.h"

namespace luxir {

// The group bodies are followed by packed frontiers and fixed-width entries.
// Every entry starts with lastDoc (4 bytes) and the term-relative body offset (5).
// Positions add cumulative tf (6 bytes). Freqs add the frontier end offset (4).
struct PostingsGroupTable {
  static constexpr int32_t BLOCKS_PER_GROUP = 32;
  static constexpr int32_t DOCS_PER_GROUP = BLOCKS_PER_GROUP * Postings::DOCS_BLOCK_SIZE;

  static constexpr int32_t entryBytes(bool freqs, bool positions) {
    return 9 + (positions ? 6 : 0) + (freqs ? 4 : 0);
  }

  // Use the boundary immediately after an entry with frequencies.
  static uint32_t frontierEnd(const char* entryEnd) {
    return (uint32_t) read<4>(entryEnd - 4);
  }

  static int32_t groupCount(int32_t df) {
    return df < Postings::DOCS_BLOCK_SIZE
        ? 0 : (int32_t) (((uint32_t) df + DOCS_PER_GROUP - 1) / DOCS_PER_GROUP);
  }

  static int64_t metadataBytes(int32_t df, bool freqs, bool positions, uint32_t frontierBytes) {
    int32_t groups = groupCount(df);
    return (int64_t) groups * entryBytes(freqs, positions) + frontierBytes;
  }

  template <int Bytes>
  static uint64_t read(const char* p) {
    static_assert(Bytes > 0 && Bytes < 8);
    static_assert(std::endian::native == std::endian::little);
    // Exact-width loads also work at the end of a mapped range.
    if constexpr (Bytes == 4) {
      uint32_t value;
      memcpy(&value, p, sizeof(value));
      return value;
    } else if constexpr (Bytes == 2) {
      uint16_t value;
      memcpy(&value, p, sizeof(value));
      return value;
    } else if constexpr (Bytes > 4) {
      return read<4>(p) | (read<Bytes - 4>(p + 4) << 32);
    } else if constexpr (Bytes == 3) {
      return read<2>(p) | (read<1>(p + 2) << 16);
    } else {
      return (uint8_t) *p;
    }
  }

  template <int Bytes>
  static void append(std::vector<char>& out, uint64_t value) {
    static_assert(Bytes < 8);
    if (value >= ((uint64_t) 1 << (8 * Bytes))) {
      throw std::overflow_error("postings group table value exceeds format width");
    }
    for (int i = 0; i < Bytes; i++) out.push_back((char) (value >> (8 * i)));
  }
};

} // namespace luxir
