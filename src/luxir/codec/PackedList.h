// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

#include "luxir/codec/LinearPack.h"

namespace luxir {

// A short list of unsigned integers inside a larger entry:
//
//   u8 width, then every value at that many bits (LinearPack without tail pad)
//
// The entry's reader knows the count. Any value can be read alone, and no read
// goes past the list, so it can end a buffer. Columns and postings, which are
// decoded in bulk and reserve slack at the end of a file, use LinearPack itself.
class PackedList {
  std::string_view bytes;
  uint8_t width = 0;

  PackedList(std::string_view bytes, uint8_t width) : bytes(bytes), width(width) {}

public:
  static constexpr uint64_t MAX_VALUE = LinearPack::mask64(LinearPack::MAX_BITS);

  PackedList() = default;

  static uint64_t byteSize(uint64_t count, uint64_t max) {
    assert(max <= MAX_VALUE);
    return 1 + LinearPack::packedByteSize(count, (uint8_t)std::bit_width(max));
  }

  // fill calls its argument once for each of count values, none above max.
  template<class Fill>
  static void append(std::string& out, uint64_t count, uint64_t max, Fill&& fill) {
    auto begin = out.size();
    out.resize(begin + byteSize(count, max));
    auto width = (uint8_t)std::bit_width(max);
    out[begin] = (char)width;
    LinearPack::Writer writer(out.data() + begin + 1, width);
    fill([&](uint64_t value) { writer.append(value); });
    writer.finish(false);
  }

  // Read a list of count values. Advances p past it.
  static PackedList read(const char*& p, uint64_t count) {
    auto width = (uint8_t)*p++;
    std::string_view bytes(p, LinearPack::packedByteSize(count, width));
    p += bytes.size();
    return {bytes, width};
  }

  uint64_t operator[](uint64_t i) const {
    if (!width) return 0;
    uint64_t bit = i * width;
    auto at = (size_t)(bit >> 3);
    assert(at < bytes.size());
    uint64_t word = 0;
    std::memcpy(&word, bytes.data() + at, std::min(bytes.size() - at, sizeof(word)));
    return (word >> (bit & 7)) & LinearPack::mask64(width);
  }
};

}  // namespace luxir
