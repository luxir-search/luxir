// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Substring test for short strings such as dictionary terms, where the call
// and setup of memmem cost more than the search. Compares the literal's first
// and last byte at every start position of a vector at once, then the bytes
// between them. Compile-time dispatch on the target ISA, like AsciiScan.h; the
// scalar loop is always compiled so tests can check the vector paths against it.

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace luxir {

class LiteralSearch {
  [[gnu::always_inline]] static bool middleMatches(const char* p, std::string_view literal) {
    return literal.size() <= 2 || memcmp(p + 1, literal.data() + 1, literal.size() - 2) == 0;
  }

public:
#if defined(__AVX2__)
  static constexpr int32_t LANES = 32;
#elif defined(__SSE2__)
  static constexpr int32_t LANES = 16;
#else
  static constexpr int32_t LANES = 1;
#endif
  // Readable bytes find() needs past the end of the text, whatever their value.
  static constexpr size_t OVERREAD = (size_t)LANES - 1;

  [[gnu::always_inline]] static int32_t findScalar(const char* text, int32_t length, std::string_view literal) {
    const int32_t last = (int32_t)literal.size() - 1;
    for (int32_t i = 0; i < length - last; i++) {
      if (text[i] == literal.front() && text[i + last] == literal.back()
          && middleMatches(text + i, literal)) {
        return i;
      }
    }
    return -1;
  }

  // Offset of the first occurrence of the nonempty `literal` in the text, or -1.
  [[gnu::always_inline]] static int32_t find(const char* text, int32_t length, std::string_view literal) {
    assert(!literal.empty());
#if defined(__AVX2__) || defined(__SSE2__)
    const int32_t last = (int32_t)literal.size() - 1;
    const int32_t starts = length - last;
    for (int32_t i = 0; i < starts; i += LANES) {
      uint32_t mask = candidates(text + i, last, literal);
      if (starts - i < LANES) mask &= (1u << (starts - i)) - 1u;
      for (; mask != 0; mask &= mask - 1) {
        int32_t at = i + std::countr_zero(mask);
        if (middleMatches(text + at, literal)) return at;
      }
    }
    return -1;
#else
    return findScalar(text, length, literal);
#endif
  }

private:
#if defined(__AVX2__)
  [[gnu::always_inline]] static uint32_t candidates(const char* p, int32_t last, std::string_view literal) {
    __m256i a = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)p),
                                  _mm256_set1_epi8(literal.front()));
    __m256i b = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(p + last)),
                                  _mm256_set1_epi8(literal.back()));
    return (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(a, b));
  }
#elif defined(__SSE2__)
  [[gnu::always_inline]] static uint32_t candidates(const char* p, int32_t last, std::string_view literal) {
    __m128i a = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*)p), _mm_set1_epi8(literal.front()));
    __m128i b = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*)(p + last)),
                               _mm_set1_epi8(literal.back()));
    return (uint32_t)_mm_movemask_epi8(_mm_and_si128(a, b));
  }
#endif
};

} // namespace luxir
