// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermHeadsKernel.h"

#include <algorithm>
#include <cstring>
#include <iterator>

#include "luxir/util/luxir_util.h"

// The x86 target regions are GCC's; other compilers get the word kernel.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define LUXIR_HEADS_X86
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define LUXIR_HEADS_NEON
#include <arm_neon.h>
#endif

namespace luxir::heads {

Ranges::Ranges() = default;
Ranges::~Ranges() = default;

void Ranges::add(uint32_t lo, uint32_t hi, int32_t edits) {
  if (!ranges.empty() && ranges.back().hi == lo && ranges.back().edits == edits) ranges.back().hi = hi;
  else ranges.push_back({lo, hi, edits});
}

void Ranges::merge(const Ranges& other) {
  if (other.ranges.empty()) return;
  std::vector<Range> both;
  both.reserve(ranges.size() + other.ranges.size());
  std::ranges::merge(ranges, other.ranges, std::back_inserter(both), {}, &Range::lo, &Range::lo);
  ranges.clear();
  for (const Range& range : both) add(range.lo, range.hi, range.edits);
}

namespace {

// Eight lanes in a 64-bit word: the kernel every CPU has.
namespace words {

using Vec = uint64_t;
using Mask = uint64_t;  // All bits of a lane set, or none.
constexpr size_t W = 8;
constexpr int LANE_SHIFT = 3;
constexpr Mask NONE = 0;
constexpr uint64_t ONES = 0x0101010101010101;
constexpr uint64_t TOPS = 0x8080808080808080;

inline LUXIR_INLINE Vec load(const uint8_t* p) {
  Vec v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
inline LUXIR_INLINE void store(uint8_t* p, Vec v) { std::memcpy(p, &v, sizeof(v)); }
inline LUXIR_INLINE Vec splat(uint8_t x) { return ONES * x; }
inline LUXIR_INLINE Vec add(Vec a, Vec b) { return a + b; }
// The lanes whose top bit is set in `tops`, which has no other bits.
inline LUXIR_INLINE Mask widen(uint64_t tops) { return (tops - (tops >> 7)) | tops; }
inline LUXIR_INLINE Vec pick(Mask m, Vec a, Vec b) { return b ^ ((a ^ b) & m); }
inline LUXIR_INLINE Vec least(Vec a, Vec b) { return pick(widen(((a | TOPS) - b) & TOPS), b, a); }
inline LUXIR_INLINE Mask equal(Vec a, Vec b) {
  uint64_t x = a ^ b;
  return widen(~(((x & ~TOPS) + ~TOPS) | x) & TOPS);
}
inline LUXIR_INLINE Mask both(Mask m, Mask n) { return m & n; }
inline LUXIR_INLINE uint64_t within(Vec v, uint8_t limit) { return ((splat(limit) | TOPS) - v) & TOPS; }
inline LUXIR_INLINE uint64_t flags(Mask m) { return m & TOPS; }

#include "TermHeadsKernelBody.inl"

} // namespace words

#ifdef LUXIR_HEADS_X86
#pragma GCC push_options
#pragma GCC target("avx2")
namespace avx2 {

using Vec = __m256i;
using Mask = __m256i;
constexpr size_t W = 32;
constexpr int LANE_SHIFT = 0;
#define NONE _mm256_setzero_si256()

inline LUXIR_INLINE Vec load(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }
inline LUXIR_INLINE void store(uint8_t* p, Vec v) { _mm256_storeu_si256((__m256i*)p, v); }
inline LUXIR_INLINE Vec splat(uint8_t x) { return _mm256_set1_epi8((char)x); }
inline LUXIR_INLINE Vec add(Vec a, Vec b) { return _mm256_add_epi8(a, b); }
inline LUXIR_INLINE Vec least(Vec a, Vec b) { return _mm256_min_epu8(a, b); }
inline LUXIR_INLINE Mask equal(Vec a, Vec b) { return _mm256_cmpeq_epi8(a, b); }
inline LUXIR_INLINE Mask both(Mask m, Mask n) { return _mm256_and_si256(m, n); }
inline LUXIR_INLINE Vec pick(Mask m, Vec a, Vec b) { return _mm256_blendv_epi8(b, a, m); }
inline LUXIR_INLINE uint64_t flags(Mask m) { return (uint32_t)_mm256_movemask_epi8(m); }
inline LUXIR_INLINE uint64_t within(Vec v, uint8_t limit) {
  return flags(_mm256_cmpgt_epi8(splat((uint8_t)(limit + 1)), v));
}

#include "TermHeadsKernelBody.inl"

#undef NONE
} // namespace avx2
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx2,avx512f,avx512bw")
namespace avx512 {

using Vec = __m512i;
using Mask = __mmask64;
constexpr size_t W = 64;
constexpr int LANE_SHIFT = 0;
constexpr Mask NONE = 0;

inline LUXIR_INLINE Vec load(const uint8_t* p) { return _mm512_loadu_si512(p); }
inline LUXIR_INLINE void store(uint8_t* p, Vec v) { _mm512_storeu_si512(p, v); }
inline LUXIR_INLINE Vec splat(uint8_t x) { return _mm512_set1_epi8((char)x); }
inline LUXIR_INLINE Vec add(Vec a, Vec b) { return _mm512_add_epi8(a, b); }
inline LUXIR_INLINE Vec least(Vec a, Vec b) { return _mm512_min_epu8(a, b); }
inline LUXIR_INLINE Mask equal(Vec a, Vec b) { return _mm512_cmpeq_epi8_mask(a, b); }
inline LUXIR_INLINE Mask both(Mask m, Mask n) { return m & n; }
inline LUXIR_INLINE Vec pick(Mask m, Vec a, Vec b) { return _mm512_mask_blend_epi8(m, b, a); }
inline LUXIR_INLINE uint64_t flags(Mask m) { return m; }
inline LUXIR_INLINE uint64_t within(Vec v, uint8_t limit) { return _mm512_cmple_epu8_mask(v, splat(limit)); }

#include "TermHeadsKernelBody.inl"

} // namespace avx512
#pragma GCC pop_options
#endif

#ifdef LUXIR_HEADS_NEON
namespace neon {

using Vec = uint8x16_t;
using Mask = uint8x16_t;
constexpr size_t W = 16;
constexpr int LANE_SHIFT = 2;
#define NONE vdupq_n_u8(0)

inline LUXIR_INLINE Vec load(const uint8_t* p) { return vld1q_u8(p); }
inline LUXIR_INLINE void store(uint8_t* p, Vec v) { vst1q_u8(p, v); }
inline LUXIR_INLINE Vec splat(uint8_t x) { return vdupq_n_u8(x); }
inline LUXIR_INLINE Vec add(Vec a, Vec b) { return vaddq_u8(a, b); }
inline LUXIR_INLINE Vec least(Vec a, Vec b) { return vminq_u8(a, b); }
inline LUXIR_INLINE Mask equal(Vec a, Vec b) { return vceqq_u8(a, b); }
inline LUXIR_INLINE Mask both(Mask m, Mask n) { return vandq_u8(m, n); }
inline LUXIR_INLINE Vec pick(Mask m, Vec a, Vec b) { return vbslq_u8(m, a, b); }
// Narrowing by four bits leaves a nibble per lane; one bit of it is the flag.
inline LUXIR_INLINE uint64_t flags(Mask m) {
  auto nibbles = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
  return vget_lane_u64(vreinterpret_u64_u8(nibbles), 0) & 0x8888888888888888;
}
inline LUXIR_INLINE uint64_t within(Vec v, uint8_t limit) { return flags(vcleq_u8(v, vdupq_n_u8(limit))); }

#include "TermHeadsKernelBody.inl"

#undef NONE
} // namespace neon
#endif

constexpr Kernel levels[] = {
  {"words", words::scan},
#ifdef LUXIR_HEADS_X86
  {"avx2", avx2::scan},
  {"avx512", avx512::scan},
#elif defined(LUXIR_HEADS_NEON)
  {"neon", neon::scan},
#endif
};

} // namespace

std::span<const Kernel> supported() {
#ifdef LUXIR_HEADS_X86
  static const auto available = [] {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2")) return std::span<const Kernel>(levels, 1);
    bool wide = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    return std::span<const Kernel>(levels, wide ? 3 : 2);
  }();
  return available;
#else
  return levels;
#endif
}

} // namespace luxir::heads
