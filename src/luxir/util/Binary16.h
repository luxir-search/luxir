// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include <cstdint>
#include <stdfloat>

namespace luxir {

// Positive finite weights use the binary16 bits as an ordered postings code.
inline uint16_t encodePositiveBinary16(double value) {
  if (value > 65504.0) return 0x7bff;
  uint16_t code = std::bit_cast<uint16_t>((std::float16_t) value);
  return code == 0 ? 0x0001 : code;
}

inline float decodeBinary16(uint16_t code) {
  return (float) std::bit_cast<std::float16_t>(code);
}

}
