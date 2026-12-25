// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <bit>
#include <vector>
#include "luxir/codec/LinearPack.h"
#include "luxir/util/screaming.h"

namespace luxir {

// Blocked Elias-Fano. Each 64-rank block chooses the smallest low width
// for which its high parts fit in [0,63]. Bit (high + rankInBlock) in two
// words encodes the high part. Select needs at most one popcount and one
// word select, including for widely separated or out-of-order lookups.
class MonotoneDestinations {
  struct Block {
    uint64_t upper[2]{};
    uint32_t base = 0;
    uint32_t offset = 0; // Width until layout(), then starting low word.
  };
  std::vector<Block> blocks;
  std::vector<uint64_t> lows;

public:
  static size_t directoryBytes(size_t count) {
    return sizeof(MonotoneDestinations) + ((count + 63) / 64 + 1) * sizeof(Block);
  }
  explicit MonotoneDestinations(int32_t count) : blocks(((size_t)count + 63) / 64 + 1) {}
  void endpoints(int32_t rank, int32_t dest, int32_t count) {
    auto& block = blocks[rank >> 6];
    if (!(rank & 63)) block.base = dest;
    if ((rank & 63) == 63 || rank + 1 == count)
      block.offset = std::bit_width(((uint32_t)dest - block.base) >> 6);
  }
  size_t layout() {
    uint32_t offset = 0;
    for (auto& block : blocks) {
      auto width = block.offset;
      block.offset = offset;
      offset += width;
    }
    // select32's last unaligned load may read seven bytes past the lows.
    return offset ? (size_t)offset + 1 : 0;
  }
  void allocate(size_t words) { lows.resize(words); }
  void add(int32_t rank, int32_t destination) {
    auto index = rank >> 6;
    auto& block = blocks[index];
    uint32_t in = rank & 63, delta = (uint32_t)destination - block.base;
    auto width = blocks[index + 1].offset - block.offset;
    uint32_t bit = in + (delta >> width);
    block.upper[bit >> 6] |= UINT64_C(1) << (bit & 63);
    if (!width) return;
    uint64_t low = delta & LinearPack::mask32(width);
    uint32_t shift = in * width;
    auto word = block.offset + (shift >> 6);
    auto offset = shift & 63;
    lows[word] |= low << offset;
    if (offset + width > 64) lows[word + 1] |= low >> (64 - offset);
  }
  int32_t select(int32_t rank) const {
    uint32_t in = rank & 63;
    auto index = rank >> 6;
    const auto& block = blocks[index];
    auto width = blocks[index + 1].offset - block.offset;
    uint32_t first = std::popcount(block.upper[0]);
    bool second = in >= first;
    uint32_t bit = (second ? 64 : 0) + screaming::BitSet::selectInWord(
        block.upper[second], second ? in - first : in);
    auto low = width ? LinearPack::select32((const char*)(lows.data() + block.offset),
                                            in, width, LinearPack::mask32(width)) : 0;
    return (int32_t)(block.base + ((bit - in) << width) + low);
  }
  size_t bytes() const {
    return sizeof(*this) + blocks.capacity() * sizeof(Block) + lows.capacity() * sizeof(uint64_t);
  }
};

} // namespace luxir
