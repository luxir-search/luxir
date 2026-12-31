// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "NormsReader.h"

#include <cstring>

#if defined(__SSE4_1__)
#include <immintrin.h>
#endif

namespace luxir {
namespace {

#if defined(__SSE4_1__)
template<int BITS>
__m128i unpackCodes(uint64_t codes) {
  __m128i bytes = _mm_cvtsi64_si128((int64_t)codes);
  if constexpr (BITS == 1) {
    bytes = _mm_shuffle_epi8(bytes, _mm_set_epi64x(0x0101010101010101, 0));
    const auto positions = _mm_set1_epi64x((int64_t)0x8040201008040201ULL);
    const auto zero = _mm_cmpeq_epi8(_mm_and_si128(bytes, positions), _mm_setzero_si128());
    return _mm_andnot_si128(zero, _mm_set1_epi8(1));
  } else {
    bytes = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));
    if constexpr (BITS == 2) bytes = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 2));
    return _mm_and_si128(bytes, _mm_set1_epi8((1 << BITS) - 1));
  }
}

template<int BITS>
int32_t packedMinimum(const uint8_t* codes, const uint8_t* table, int32_t count, uint64_t mask) {
  const auto decode = _mm_loadu_si128((const __m128i*)table);
  const auto positions = _mm_set1_epi64x((int64_t)0x8040201008040201ULL);
  constexpr uint64_t repeat = 0x0101010101010101ULL;
  auto least = _mm_set1_epi8(-1);
  for (int32_t offset = 0; mask; mask >>= 16, offset += 16) {
    uint16_t selected = (uint16_t)mask;
    if (!selected) continue;
    uint64_t packed = 0;
    std::memcpy(&packed, codes + offset * BITS / 8,
                (size_t)((std::min(count - offset, 16) * BITS + 7) / 8));
    const auto norm = _mm_shuffle_epi8(decode, unpackCodes<BITS>(packed));
    const auto spread = _mm_set_epi64x((int64_t)((selected >> 8) * repeat), (int64_t)((uint8_t)selected * repeat));
    const auto absent = _mm_cmpeq_epi8(_mm_and_si128(spread, positions), _mm_setzero_si128());
    least = _mm_min_epu8(least, _mm_or_si128(norm, absent));
  }
  least = _mm_min_epu8(least, _mm_srli_si128(least, 8));
  least = _mm_min_epu8(least, _mm_srli_si128(least, 4));
  least = _mm_min_epu8(least, _mm_srli_si128(least, 2));
  least = _mm_min_epu8(least, _mm_srli_si128(least, 1));
  return _mm_cvtsi128_si32(least) & 255;
}
#endif

} // namespace

int32_t NormsReader::minimum(int32_t doc, uint64_t mask) const {
  assert(doc >= 0 && doc < maxDoc && (doc & 63) == 0);
  int32_t count = std::min(64, maxDoc - doc);
  mask &= ~0ULL >> (64 - count);
  if (!mask) return 256;
  if (!values) return 0;
  if (byDoc && mode == NormsMode::CONSTANT) return constant;
  int32_t least = 256;
  if (byDoc) {
#if defined(__SSE4_1__)
    if (isPacked() && std::popcount(mask) > 4) {
      const auto* codes = values + (doc >> codeShift);
      switch (bitsLog) {
        case 0: return packedMinimum<1>(codes, table, count, mask);
        case 1: return packedMinimum<2>(codes, table, count, mask);
        default: return packedMinimum<4>(codes, table, count, mask);
      }
    }
#endif
    for (; mask; mask &= mask - 1) {
      least = std::min(least, (int32_t)byDocValue(doc + std::countr_zero(mask)));
    }
  } else {
    auto members = docs.bitmapIterator();
    while (mask) {
      int32_t found = members.advance(doc + std::countr_zero(mask));
      if (found - doc >= count) break;
      int32_t bit = found - doc;
      if ((mask >> bit) & 1) least = std::min(least, (int32_t)valueAtRank(members.rank()));
      mask &= ~1ULL << bit;
    }
  }
  return least;
}

} // namespace luxir
