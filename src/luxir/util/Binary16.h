// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include <cassert>
#include <cstdint>
#include <stdfloat>

namespace luxir {

inline constexpr double MAX_BINARY16 = 65504.0;

// Positive finite weights up to MAX_BINARY16 use the binary16 bits as an
// ordered postings code. Values that would round to zero take the smallest code.
inline uint16_t encodePositiveBinary16(double value) {
  assert(value > 0 && value <= MAX_BINARY16);
  uint16_t code = std::bit_cast<uint16_t>((std::float16_t) value);
  return code == 0 ? 0x0001 : code;
}

inline float decodeBinary16(uint16_t code) {
  return (float) std::bit_cast<std::float16_t>(code);
}

}
