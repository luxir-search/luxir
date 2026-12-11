// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>

namespace luxir {

// IEEE 754 half-precision (f16) encode/decode for strictly positive sparse
// weights. For positive floats the f16 bit pattern is monotonically ordered:
//   bits(a) < bits(b)  <=>  float(a) < float(b)
// This lets the postings freq slot store f16-encoded weights and reuse
// block-max freq for exact upper bounds without a new on-disk codec.

// Decode zero or a positive finite f16 pattern in [0x0000, 0x7BFF].
constexpr float decodeF16(uint16_t bits) {
  assert(bits <= 0x7BFF);
  if (bits == 0) return 0.0f;
  uint32_t exp5 = (bits >> 10) & 0x1F;
  uint32_t frac10 = bits & 0x3FF;

  uint32_t f32bits;
  if (exp5 == 0) {
    // subnormal f16: value = 2^-14 * (frac / 1024)
    // normalize: find leading 1 in frac10
    int shift = std::countl_zero(frac10) - (32 - 10);
    frac10 = (frac10 << (shift + 1)) & 0x3FF;
    uint32_t f32exp = 127 - 15 - shift;
    f32bits = (f32exp << 23) | (frac10 << 13);
  } else {
    // normal: rebias exponent from f16 bias (15) to f32 bias (127)
    uint32_t f32exp = (uint32_t)(exp5 - 15 + 127);
    f32bits = (f32exp << 23) | (frac10 << 13);
  }
  return std::bit_cast<float>(f32bits);
}

// Encode a positive finite float32 to an f16 bit pattern.
// Caller must ensure val > 0 and isfinite(val).
// Returns a bit pattern in [0x0001, 0x7BFF]. Rounds to nearest, ties to even.
// Tiny positives that round to f16 zero are clamped to 0x0001 (smallest
// subnormal). Values above f16 max (65504) are capped to 0x7BFF (no inf).
inline uint16_t encodeF16(float val) {
  assert(val > 0.0f && std::isfinite(val));
  uint32_t bits = std::bit_cast<uint32_t>(val);
  uint32_t f32exp = (bits >> 23) & 0xFF;
  uint32_t f32frac = bits & 0x7FFFFF;

  int32_t unbiased = (int32_t)f32exp - 127;

  // Too large for f16: clamp to max finite f16 (0x7BFF = 65504)
  if (unbiased > 15) {
    return 0x7BFF;
  }

  uint16_t result;

  if (unbiased >= -14) {
    // Normal f16 range: exponent maps to [1, 30]
    uint32_t f16exp = (uint32_t)(unbiased + 15);
    // Round the 23-bit fraction to 10 bits (round to nearest, ties to even)
    uint32_t truncated = f32frac >> 13;
    uint32_t remainder = f32frac & 0x1FFF;
    uint32_t midpoint = 0x1000;
    if (remainder > midpoint || (remainder == midpoint && (truncated & 1))) {
      truncated++;
      if (truncated > 0x3FF) {
        truncated = 0;
        f16exp++;
        if (f16exp > 30) {
          return 0x7BFF;  // overflow to max finite
        }
      }
    }
    result = (uint16_t)((f16exp << 10) | truncated);
  } else if (unbiased >= -24) {
    // Subnormal f16 range: exponent is 0, significand encodes the value
    // f16 subnormal: value = 2^-14 * (frac / 1024)
    // The f32 significand (1.frac) needs to be shifted right to align
    uint32_t fullFrac = f32frac | 0x800000;  // implicit leading 1
    // subnFrac = fullFrac * 2^(unbiased+1), all negative => right-shift
    int32_t shiftAmt = -unbiased - 1;
    assert(shiftAmt >= 14 && shiftAmt <= 23);

    // For rounding: get the truncated value and the remainder
    uint32_t truncated = fullFrac >> shiftAmt;
    uint32_t remainderMask = (1u << shiftAmt) - 1;
    uint32_t remainder = fullFrac & remainderMask;
    uint32_t halfway = 1u << (shiftAmt - 1);
    if (remainder > halfway || (remainder == halfway && (truncated & 1))) {
      truncated++;
    }
    if (truncated > 0x3FF) {
      // rounded up to smallest normal
      result = 0x0400;
    } else {
      result = (uint16_t)truncated;
    }
  } else {
    // Way too small for even f16 subnormal -- clamp to smallest positive
    return 0x0001;
  }

  return result;
}

// Compile-time monotonicity spot check: a few representative points.
static_assert(decodeF16(0x0001) > 0.0f);
static_assert(decodeF16(0x0001) < decodeF16(0x0002));
static_assert(decodeF16(0x03FF) < decodeF16(0x0400));  // max subnormal < min normal
static_assert(decodeF16(0x3C00) == 1.0f);               // 1.0 in f16
static_assert(decodeF16(0x7BFF) == 65504.0f);           // max finite f16

} // namespace luxir
