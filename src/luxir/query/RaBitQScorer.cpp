// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "RaBitQScorer.h"

#include "luxir/util/luxir_util.h"
#include <faiss/utils/distances.h>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define LUXIR_RABITQ_X86
#include <immintrin.h>
#elif defined(__x86_64__) || defined(__SSE4_1__)
#include <xmmintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define LUXIR_RABITQ_NEON
#include <arm_neon.h>
#endif

namespace luxir {
namespace rabitq {

// Plane layout and entry points for one level.
struct Kernels {
  RaBitQScorer::Level level;
  size_t chunkBytes;
  // The last SIMD chunk may be partial, so there are no scalar tail words.
  bool maskedChunks;
  void (*setList)(State&, const float*);  // quantizes; planes are packed separately
  void (*packPlanes)(const State&);
  Counts (*counts)(const State&, const uint8_t*);
  void (*score)(const State&, const uint8_t*, size_t, const uint16_t*, size_t, float*);
  void (*scoreSelected)(const State&, const uint8_t*, size_t, const uint16_t*, size_t, float*);
};


// The block kernel's entry points; it shares no plane layout with the levels.
struct BlockKernels {
  void (*buildTables)(const uint8_t* quantized, size_t codeBytes, uint8_t* tables);
  // Integer dots of the 32 rows of a block with the query tables.
  void (*dots)(const uint8_t* nibbles, const uint8_t* tables, size_t pairs, uint32_t* dots);
  void (*score)(const State&, const RaBitQBlockLayout&, const uint8_t* blocks, size_t count, float* out);
};

}  // namespace rabitq
namespace {

using Level = RaBitQScorer::Level;
using rabitq::Counts;
using rabitq::BlockKernels;
using rabitq::Kernels;
using rabitq::State;

constexpr size_t PREFETCH_ROWS = 6;

#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
constexpr bool FUSED = true;
#else
constexpr bool FUSED = false;
#endif

// The estimate from a row's integer counts and factors. With FMA, the two
// fused steps are the ones contraction gave this expression before the file
// was built with -ffp-contract=off; the block kernel's vector form matches.
template <bool IP>
inline LUXIR_INLINE float estimate(float dot, float sum, float orMinusC, float dpMultiplier,
                                   const rabitq::Factors& f) {
  float finalDot, preDist;
  if constexpr (FUSED) {
    finalDot = std::fma(f.c1, dot, f.c2 * sum) - f.c34;
    preDist = std::fma(-(2 * dpMultiplier), finalDot, orMinusC + f.queryToCentroidSqr);
  } else {
    finalDot = f.c1 * dot + f.c2 * sum - f.c34;
    preDist = orMinusC + f.queryToCentroidSqr - 2 * dpMultiplier * finalDot;
  }
  return IP ? -0.5f * (preDist - f.queryNormSqr) : preDist;
}

namespace reference {

void buildTables(const uint8_t* quantized, size_t codeBytes, uint8_t* tables) {
  for (size_t p = 0; p < codeBytes; p++)
    for (int h = 0; h < 2; h++)
      for (int v = 0; v < 16; v++) {
        uint32_t sum = 0;
        for (int k = 0; k < 4; k++) if ((v >> k) & 1) sum += quantized[8 * p + 4 * h + k];
        tables[32 * p + 16 * h + v] = (uint8_t)sum;
      }
}

void dots(const uint8_t* nibbles, const uint8_t* tables, size_t pairs, uint32_t* out) {
  for (size_t j = 0; j < RaBitQBlockLayout::ROWS; j++) {
    size_t column = j % 16, shift = j < 16 ? 0 : 4;
    uint32_t dot = 0;
    for (size_t p = 0; p < pairs; p++)
      for (size_t h = 0; h < 2; h++) {
        const uint8_t* half = nibbles + 32 * p + 16 * h;
        dot += tables[32 * p + 16 * h + ((half[column] >> shift) & 0x0f)];
      }
    out[j] = dot;
  }
}

template <bool IP>
void combine(const uint32_t* rowDots, const uint8_t* block, const RaBitQBlockLayout& layout,
             const rabitq::Factors& f, float* out) {
  for (size_t k = 0; k < RaBitQBlockLayout::ROWS; k++) {
    float orMinusC, dp;
    uint16_t bits;
    std::memcpy(&orMinusC, block + layout.orMinusCOffset() + k * sizeof(float), sizeof(float));
    std::memcpy(&dp, block + layout.dpMultiplierOffset() + k * sizeof(float), sizeof(float));
    std::memcpy(&bits, block + layout.popcountOffset() + k * sizeof(uint16_t), sizeof(bits));
    out[k] = estimate<IP>((float)(int64_t)rowDots[k], (float)bits, orMinusC, dp, f);
  }
}

template <bool IP>
void scoreImpl(const State& state, const RaBitQBlockLayout& layout, const uint8_t* blocks, size_t count, float* out) {
  uint32_t rowDots[RaBitQBlockLayout::ROWS];
  for (size_t b = 0, n = RaBitQBlockLayout::blocks(count); b < n; b++) {
    const uint8_t* block = blocks + b * layout.bytes;
    dots(block, state.tables, state.codeBytes, rowDots);
    combine<IP>(rowDots, block, layout, state.factors, out + b * RaBitQBlockLayout::ROWS);
  }
}

void score(const State& state, const RaBitQBlockLayout& layout, const uint8_t* blocks, size_t count, float* out) {
  if (state.innerProduct) scoreImpl<true>(state, layout, blocks, count, out);
  else scoreImpl<false>(state, layout, blocks, count, out);
}

constexpr BlockKernels blockKernels = {buildTables, dots, score};

}  // namespace reference

#ifndef LUXIR_RABITQ_NEON
namespace generic {

constexpr Level LEVEL = Level::GENERIC;
constexpr size_t CHUNK_BYTES = 0;
constexpr bool MASKED_CHUNKS = false;

// The baseline has only word tails. On x86, residual min/max still uses SSE.
#if defined(__x86_64__) || defined(__SSE4_1__)
inline LUXIR_INLINE size_t minMaxPrefix(const float* values, size_t n, float& minValue, float& maxValue) {
  size_t i = 0;
  if (n >= 4) {
    __m128 lo = _mm_loadu_ps(values), hi = lo;
    for (i = 4; i + 4 <= n; i += 4) {
      __m128 v = _mm_loadu_ps(values + i);
      lo = _mm_min_ps(lo, v);
      hi = _mm_max_ps(hi, v);
    }
    lo = _mm_min_ps(lo, _mm_movehl_ps(lo, lo));
    hi = _mm_max_ps(hi, _mm_movehl_ps(hi, hi));
    minValue = _mm_cvtss_f32(_mm_min_ss(lo, _mm_shuffle_ps(lo, lo, 1)));
    maxValue = _mm_cvtss_f32(_mm_max_ss(hi, _mm_shuffle_ps(hi, hi, 1)));
  }
  return i;
}
#else
inline LUXIR_INLINE size_t minMaxPrefix(const float*, size_t, float&, float&) { return 0; }
#endif

// Word kernels have no SIMD chunks to score.
struct ChunkOps {
  LUXIR_INLINE explicit ChunkOps(size_t) {}

  template <int QB>
  LUXIR_INLINE void score(const uint8_t*, const uint8_t*, size_t, uint64_t& dot, uint64_t& sum) const {
    dot = 0;
    sum = 0;
  }
};

#include "RaBitQScorerBody.inl"

}  // namespace generic
#else
namespace neon {

constexpr Level LEVEL = Level::NEON;
constexpr size_t CHUNK_BYTES = 16;
constexpr bool MASKED_CHUNKS = false;

inline LUXIR_INLINE size_t minMaxPrefix(const float* values, size_t n, float& minValue, float& maxValue) {
  size_t i = 0;
  if (n >= 4) {
    float32x4_t lo = vld1q_f32(values), hi = lo;
    for (i = 4; i + 4 <= n; i += 4) {
      float32x4_t v = vld1q_f32(values + i);
      lo = vminq_f32(lo, v);
      hi = vmaxq_f32(hi, v);
    }
    minValue = vminvq_f32(lo);
    maxValue = vmaxvq_f32(hi);
  }
  return i;
}

// NEON popcount for full 16-byte chunks.
struct ChunkOps {
  LUXIR_INLINE explicit ChunkOps(size_t) {}

  static LUXIR_INLINE uint8x16_t horner(uint8x16_t code, const uint8_t* plane, int count) {
    uint8x16_t acc = vdupq_n_u8(0);
    for (int p = count - 1; p >= 0; p--) {
      uint8x16_t bits = vcntq_u8(vandq_u8(code, vld1q_u8(plane + (size_t)p * CHUNK_BYTES)));
      acc = vaddq_u8(vaddq_u8(acc, acc), bits);
    }
    return acc;
  }
  template <int QB>
  LUXIR_INLINE void score(const uint8_t* code, const uint8_t* plane, size_t chunks, uint64_t& dot, uint64_t& sum) const {
    uint32_t low4 = 0, high4 = 0, bits = 0;
    constexpr int lowPlanes = std::min(QB, 4);
    for (size_t c = 0; c < chunks; c++, plane += QB * CHUNK_BYTES) {
      uint8x16_t row = vld1q_u8(code + c * CHUNK_BYTES);
      low4 += vaddlvq_u8(horner(row, plane, lowPlanes));
      if constexpr (QB > 4) high4 += vaddlvq_u8(horner(row, plane + 4 * CHUNK_BYTES, QB - 4));
      bits += vaddlvq_u8(vcntq_u8(row));
    }
    dot = (uint64_t)low4 + ((uint64_t)high4 << 4);
    sum = bits;
  }
};

#include "RaBitQScorerBody.inl"

}  // namespace neon
#endif

#ifdef LUXIR_RABITQ_X86
// The included definitions inherit this level's target and internal linkage.
#pragma GCC push_options
#pragma GCC target("avx2")
namespace avx2 {

constexpr Level LEVEL = Level::AVX2;
constexpr size_t CHUNK_BYTES = 32;
constexpr bool MASKED_CHUNKS = false;

inline LUXIR_INLINE size_t minMaxPrefix(const float* values, size_t n, float& minValue, float& maxValue) {
  size_t i = 0;
  if (n >= 8) {
    __m256 lo = _mm256_loadu_ps(values), hi = lo;
    for (i = 8; i + 8 <= n; i += 8) {
      __m256 v = _mm256_loadu_ps(values + i);
      lo = _mm256_min_ps(lo, v);
      hi = _mm256_max_ps(hi, v);
    }
    __m128 l = _mm_min_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1));
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1));
    l = _mm_min_ps(l, _mm_movehl_ps(l, l));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    minValue = _mm_cvtss_f32(_mm_min_ss(l, _mm_shuffle_ps(l, l, 1)));
    maxValue = _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps(h, h, 1)));
  }
  return i;
}

// Nibble-table popcount for full 32-byte chunks.
struct ChunkOps {
  // Nibble popcount table, repeated in each 128-bit lane.
  __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                                 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
  // Selects the low nibble of each byte.
  __m256i low = _mm256_set1_epi8(0x0f);

  LUXIR_INLINE explicit ChunkOps(size_t) {}

  LUXIR_INLINE __m256i popBytes(__m256i x) const {
    __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(x, low));
    __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), low));
    return _mm256_add_epi8(lo, hi);
  }
  static LUXIR_INLINE uint64_t sum64(__m256i x) {
    __m128i s = _mm_add_epi64(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    return (uint64_t)_mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s)));
  }
  // Weighted counts of the planes in bytes, most significant plane first. Four
  // planes of 8 bits weigh at most 8 * 15, which fits.
  LUXIR_INLINE __m256i horner(__m256i code, const __m256i* plane, int count) const {
    __m256i acc = _mm256_setzero_si256();
    for (int p = count - 1; p >= 0; p--) {
      __m256i bits = popBytes(_mm256_and_si256(code, _mm256_load_si256(plane + p)));
      acc = _mm256_add_epi8(_mm256_add_epi8(acc, acc), bits);
    }
    return _mm256_sad_epu8(acc, _mm256_setzero_si256());
  }
  template <int QB>
  LUXIR_INLINE void score(const uint8_t* code, const uint8_t* planes, size_t chunks, uint64_t& dot, uint64_t& sum) const {
    const __m256i* plane = (const __m256i*)planes;
    __m256i low4 = _mm256_setzero_si256(), high4 = _mm256_setzero_si256(), bits = _mm256_setzero_si256();
    constexpr int lowPlanes = std::min(QB, 4);
    for (size_t c = 0; c < chunks; c++, plane += QB) {
      __m256i row = _mm256_loadu_si256((const __m256i*)(code + c * CHUNK_BYTES));
      low4 = _mm256_add_epi64(low4, horner(row, plane, lowPlanes));
      if constexpr (QB > 4) high4 = _mm256_add_epi64(high4, horner(row, plane + 4, QB - 4));
      bits = _mm256_add_epi64(bits, _mm256_sad_epu8(popBytes(row), _mm256_setzero_si256()));
    }
    dot = sum64(low4);
    if constexpr (QB > 4) dot += sum64(high4) << 4;
    sum = sum64(bits);
  }

  static LUXIR_INLINE void packChunk(const uint8_t*& in, uint8_t*& out, size_t qb, size_t) {
    for (size_t batch = 0; batch < CHUNK_BYTES; batch += 4, in += 32) {
      __m256i q = _mm256_loadu_si256((const __m256i*)in);
      for (size_t p = 0; p < qb; p++) {
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(q, (int)(7 - p)));
        std::memcpy(out + p * CHUNK_BYTES + batch, &mask, sizeof(mask));
      }
    }
    out += qb * CHUNK_BYTES;
  }
};

#include "RaBitQScorerBody.inl"

}  // namespace avx2

// The block kernel. Included in the AVX2 target region.
namespace block {

// Lookup tables of a block kernel step reach 4 * 15 per entry, so four of
// them add up in a byte. A u16 lane takes a segment of at most this many code
// bytes (two lanes fold into one row sum): 512 * 2 * 60 < 65536.
constexpr size_t SEGMENT_PAIRS = 512;

// Index vectors that broadcast and mask the quantized query in one shuffle:
// entry v of group h picks dimension 4h + k where bit k of v is set, and an
// index with the high bit set yields zero (pshufb and tbl alike).
struct TableSelect {
  alignas(32) uint8_t index[4][32];
};
constexpr TableSelect makeTableSelect() {
  TableSelect s{};
  for (int k = 0; k < 4; k++)
    for (int h = 0; h < 2; h++)
      for (int v = 0; v < 16; v++) s.index[k][16 * h + v] = (v >> k) & 1 ? (uint8_t)(4 * h + k) : 0x80;
  return s;
}
constexpr TableSelect TABLE_SELECT = makeTableSelect();

// Subset sums of each 4-dimension group: 32 bytes per code byte p, [group 2p
// | group 2p + 1], entry v the sum of the quantized values of the group's
// dimensions whose bit is set in v. Query bits 1 to 4, so entries fit a byte.
void buildTables(const uint8_t* quantized, size_t codeBytes, uint8_t* tables) {
  __m256i select[4];
  for (int k = 0; k < 4; k++) select[k] = _mm256_load_si256((const __m256i*)TABLE_SELECT.index[k]);
  for (size_t p = 0; p < codeBytes; p++) {
    __m256i q = _mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*)(quantized + 8 * p)));
    __m256i t = _mm256_add_epi8(
        _mm256_add_epi8(_mm256_shuffle_epi8(q, select[0]), _mm256_shuffle_epi8(q, select[1])),
        _mm256_add_epi8(_mm256_shuffle_epi8(q, select[2]), _mm256_shuffle_epi8(q, select[3])));
    _mm256_storeu_si256((__m256i*)(tables + 32 * p), t);
  }
}

// Integer dots of the 32 rows of a block with the query tables.
void dots(const uint8_t* nibbles, const uint8_t* tables, size_t pairs, uint32_t* out) {
  const __m256i low = _mm256_set1_epi8(0x0f), even = _mm256_set1_epi16(0x00ff), zero = _mm256_setzero_si256();
  __m256i total[4] = {zero, zero, zero, zero};
  for (size_t begin = 0; begin < pairs; begin += SEGMENT_PAIRS) {
    size_t end = std::min(pairs, begin + SEGMENT_PAIRS);
    // u16 sums by even and odd byte: lane 0 has group 2p, lane 1 group 2p + 1.
    __m256i loEven = zero, loOdd = zero, hiEven = zero, hiOdd = zero;
    for (size_t p = begin; p < end;) {
      size_t stop = std::min(end, p + 4);
      __m256i lo = zero, hi = zero;
      for (; p < stop; p++) {
        __m256i x = _mm256_loadu_si256((const __m256i*)(nibbles + 32 * p));
        __m256i t = _mm256_loadu_si256((const __m256i*)(tables + 32 * p));
        lo = _mm256_add_epi8(lo, _mm256_shuffle_epi8(t, _mm256_and_si256(x, low)));
        hi = _mm256_add_epi8(hi, _mm256_shuffle_epi8(t, _mm256_and_si256(_mm256_srli_epi16(x, 4), low)));
      }
      loEven = _mm256_add_epi16(loEven, _mm256_and_si256(lo, even));
      loOdd = _mm256_add_epi16(loOdd, _mm256_srli_epi16(lo, 8));
      hiEven = _mm256_add_epi16(hiEven, _mm256_and_si256(hi, even));
      hiOdd = _mm256_add_epi16(hiOdd, _mm256_srli_epi16(hi, 8));
    }
    // Fold the two groups, then interleave even and odd rows into row order.
    auto fold = [](__m256i v) LUXIR_INLINE {
      return _mm_add_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    };
    __m128i le = fold(loEven), lo = fold(loOdd), he = fold(hiEven), ho = fold(hiOdd);
    __m128i rows[4] = {_mm_unpacklo_epi16(le, lo), _mm_unpackhi_epi16(le, lo),
                       _mm_unpacklo_epi16(he, ho), _mm_unpackhi_epi16(he, ho)};
    for (int k = 0; k < 4; k++) total[k] = _mm256_add_epi32(total[k], _mm256_cvtepu16_epi32(rows[k]));
  }
  for (int k = 0; k < 4; k++) _mm256_storeu_si256((__m256i*)(out + 8 * k), total[k]);
}

// Estimates of the 32 rows of a block, in the float order of estimate().
template <bool IP>
void combine(const uint32_t* rowDots, const uint8_t* block, const RaBitQBlockLayout& layout,
                  const rabitq::Factors& f, float* LUXIR_RESTRICT out) {
  const uint8_t* orMinusC = block + layout.orMinusCOffset();
  const uint8_t* dpMultiplier = block + layout.dpMultiplierOffset();
  const uint8_t* popcount = block + layout.popcountOffset();
  const __m256 c1 = _mm256_set1_ps(f.c1), c2 = _mm256_set1_ps(f.c2), c34 = _mm256_set1_ps(f.c34);
  const __m256 toCentroid = _mm256_set1_ps(f.queryToCentroidSqr), norm = _mm256_set1_ps(f.queryNormSqr);
  for (size_t k = 0; k < RaBitQBlockLayout::ROWS; k += 8) {
    __m256 dot = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(rowDots + k)));
    __m256 sum = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(
        _mm_loadu_si128((const __m128i*)(popcount + k * sizeof(uint16_t)))));
    __m256 dp = _mm256_loadu_ps((const float*)(dpMultiplier + k * sizeof(float)));
    __m256 base = _mm256_add_ps(_mm256_loadu_ps((const float*)(orMinusC + k * sizeof(float))), toCentroid);
    __m256 twice = _mm256_add_ps(dp, dp);
#if defined(__FMA__)
    __m256 finalDot = _mm256_sub_ps(_mm256_fmadd_ps(c1, dot, _mm256_mul_ps(c2, sum)), c34);
    __m256 preDist = _mm256_fnmadd_ps(twice, finalDot, base);
#else
    __m256 finalDot = _mm256_sub_ps(_mm256_add_ps(_mm256_mul_ps(c1, dot), _mm256_mul_ps(c2, sum)), c34);
    __m256 preDist = _mm256_sub_ps(base, _mm256_mul_ps(twice, finalDot));
#endif
    if constexpr (IP) preDist = _mm256_mul_ps(_mm256_set1_ps(-0.5f), _mm256_sub_ps(preDist, norm));
    _mm256_storeu_ps(out + k, preDist);
  }
}

template <bool IP>
void scoreImpl(const State& state, const RaBitQBlockLayout& layout, const uint8_t* blocks, size_t count, float* out) {
  uint32_t rowDots[RaBitQBlockLayout::ROWS];
  for (size_t b = 0, n = RaBitQBlockLayout::blocks(count); b < n; b++) {
    const uint8_t* block = blocks + b * layout.bytes;
    dots(block, state.tables, state.codeBytes, rowDots);
    combine<IP>(rowDots, block, layout, state.factors, out + b * RaBitQBlockLayout::ROWS);
  }
}

void score(const State& state, const RaBitQBlockLayout& layout, const uint8_t* blocks, size_t count, float* out) {
  if (state.innerProduct) scoreImpl<true>(state, layout, blocks, count, out);
  else scoreImpl<false>(state, layout, blocks, count, out);
}

constexpr BlockKernels blockKernels = {buildTables, dots, score};

}  // namespace block
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx2,avx512f,avx512bw,avx512vpopcntdq")
namespace avx512 {

constexpr Level LEVEL = Level::AVX512;
constexpr size_t CHUNK_BYTES = 64;
constexpr bool MASKED_CHUNKS = true;

using avx2::minMaxPrefix;

// Vector popcount for 64-byte chunks with a masked final load.
struct ChunkOps {
  // Valid row bytes in the final chunk.
  __mmask64 lastMask;

  LUXIR_INLINE explicit ChunkOps(size_t codeBytes)
      : lastMask(codeBytes % CHUNK_BYTES ? ((uint64_t)1 << (codeBytes % CHUNK_BYTES)) - 1 : ~(uint64_t)0) {}

  template <int QB>
  LUXIR_INLINE void score(const uint8_t* code, const uint8_t* planes, size_t chunks, uint64_t& dot, uint64_t& sum) const {
    const __m512i* plane = (const __m512i*)planes;
    __m512i weighted = _mm512_setzero_si512(), bits = _mm512_setzero_si512();
    auto add = [&](__m512i row) LUXIR_INLINE {
      __m512i acc = _mm512_setzero_si512();
      for (int p = QB - 1; p >= 0; p--) {
        __m512i count = _mm512_popcnt_epi64(_mm512_and_si512(row, _mm512_load_si512(plane + p)));
        acc = _mm512_add_epi64(_mm512_add_epi64(acc, acc), count);
      }
      weighted = _mm512_add_epi64(weighted, acc);
      bits = _mm512_add_epi64(bits, _mm512_popcnt_epi64(row));
      plane += QB;
    };
    // Mask only the last chunk, which can run into the factor bytes or past the
    // code: a masked load of every chunk costs 2x per code at 1536 dimensions.
    for (size_t c = 0; c + 1 < chunks; c++) add(_mm512_loadu_si512(code + c * CHUNK_BYTES));
    add(_mm512_maskz_loadu_epi8(lastMask, code + (chunks - 1) * CHUNK_BYTES));
    // One reduction for both: dot in the even lanes, sum in the odd.
    __m512i both = _mm512_add_epi64(_mm512_unpacklo_epi64(weighted, bits), _mm512_unpackhi_epi64(weighted, bits));
    __m256i half = _mm256_add_epi64(_mm512_castsi512_si256(both), _mm512_extracti64x4_epi64(both, 1));
    __m128i pair = _mm_add_epi64(_mm256_castsi256_si128(half), _mm256_extracti128_si256(half, 1));
    dot = (uint64_t)_mm_cvtsi128_si64(pair);
    sum = (uint64_t)_mm_extract_epi64(pair, 1);
  }

  static LUXIR_INLINE void packChunk(const uint8_t*& in, uint8_t*& out, size_t qb, size_t dimsLeft) {
    // Only load groups that contain dimensions. Quantized is padded to 64
    // dimensions, while the planes are padded to a whole 512-dimension chunk.
    for (size_t batch = 0; batch < CHUNK_BYTES && batch * 8 < dimsLeft; batch += 8, in += 64) {
      __m512i q = _mm512_loadu_si512(in);
      for (size_t p = 0; p < qb; p++) {
        uint64_t mask = (uint64_t)_mm512_movepi8_mask(_mm512_slli_epi16(q, (int)(7 - p)));
        std::memcpy(out + p * CHUNK_BYTES + batch, &mask, sizeof(mask));
      }
    }
    out += qb * CHUNK_BYTES;
  }
};

#include "RaBitQScorerBody.inl"

}  // namespace avx512
#pragma GCC pop_options
#endif

constexpr Kernels levels[] = {
#ifdef LUXIR_RABITQ_NEON
  neon::kernels,
#else
  generic::kernels,
#ifdef LUXIR_RABITQ_X86
  avx2::kernels,
  avx512::kernels,
#endif
#endif
};

// A code of at most two 64-bit words scores faster with popcount words than
// with one masked 64-byte chunk and its reduction (Zen 5, 4 query bits: 1.9
// against 2.6 ns per code at 64 dims, 2.3 against 2.5 at 128), so BEST takes
// the first level for those and the last for longer codes.
constexpr size_t WORD_LEVEL_CODE_BYTES = 16;

// BEST takes the AVX2 block kernel wherever the CPU has it, whatever row level
// the code size picks.
const BlockKernels* selectBlockKernels(Level level) {
#ifdef LUXIR_RABITQ_X86
  if (level == Level::AVX2 || level == Level::AVX512
      || (level == Level::BEST && RaBitQScorer::supported().size() > 1)) {
    return &block::blockKernels;
  }
#endif
  return &reference::blockKernels;
}

const Kernels* selectKernels(Level level, size_t codeBytes) {
  auto available = RaBitQScorer::supported();
  if (level == Level::BEST) level = codeBytes <= WORD_LEVEL_CODE_BYTES ? available.front() : available.back();
  else if (std::find(available.begin(), available.end(), level) == available.end())
    throw std::invalid_argument("Unsupported RaBitQ kernel level");
  for (const auto& kernels : levels) {
    if (kernels.level == level) return &kernels;
  }
  std::unreachable();
}

}  // namespace

void RaBitQBlockLayout::pack(const uint8_t* codes, size_t codeSize, size_t count, uint8_t* out) const {
  assert(count <= ROWS);
  std::memset(out, 0, bytes);
  auto nibble = [&](size_t row, size_t p, size_t h) -> uint8_t {
    return row < count ? (codes[row * codeSize + p] >> (4 * h)) & 0x0f : 0;
  };
  for (size_t p = 0; p < codeBytes; p++)
    for (size_t h = 0; h < 2; h++)
      for (size_t j = 0; j < 16; j++)
        out[32 * p + 16 * h + j] = (uint8_t)(nibble(j, p, h) | nibble(j + 16, p, h) << 4);
  for (size_t row = 0; row < count; row++) {
    const uint8_t* code = codes + row * codeSize;
    uint32_t bits = 0;
    for (size_t p = 0; p < codeBytes; p++) bits += (uint32_t)std::popcount((unsigned)code[p]);
    auto popcount = (uint16_t)bits;
    std::memcpy(out + orMinusCOffset() + row * sizeof(float), code + codeBytes, sizeof(float));
    std::memcpy(out + dpMultiplierOffset() + row * sizeof(float), code + codeBytes + sizeof(float), sizeof(float));
    std::memcpy(out + popcountOffset() + row * sizeof(uint16_t), &popcount, sizeof(popcount));
  }
}

bool RaBitQBlockLayout::bit(const uint8_t* block, size_t row, size_t dim) const {
  uint8_t byte = block[32 * (dim / 8) + 16 * ((dim / 4) % 2) + row % 16];
  return ((row < 16 ? byte : byte >> 4) >> (dim % 4)) & 1;
}

bool RaBitQScorer::blockKernel(int32_t queryBits) {
#ifdef LUXIR_RABITQ_X86
  return blockQueryBits(queryBits) && supported().back() == Level::AVX2;
#else
  (void)queryBits;
  return false;
#endif
}

std::span<const RaBitQScorer::Level> RaBitQScorer::supported() {
#ifdef LUXIR_RABITQ_X86
  // Each level also needs everything the one before it does, so the supported
  // levels are a prefix of this list.
  static constexpr Level ids[] = {Level::GENERIC, Level::AVX2, Level::AVX512};
  static const size_t count = [] {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("popcnt")) return (size_t)1;
    bool wide = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vpopcntdq");
    return (size_t)(wide ? 3 : 2);
  }();
  return std::span<const Level>(ids, count);
#else
  return std::span<const Level>(&levels[0].level, 1);
#endif
}

RaBitQScorer::RaBitQScorer(int32_t dims, int32_t queryBits, bool innerProduct, const float* query, Level level,
                           bool blocks)
    : kernels(selectKernels(level, ((size_t)dims + 7) / 8)),
      blockKernels(blocks && blockQueryBits(queryBits) ? selectBlockKernels(level) : nullptr),
      state{.query = query, .dims = (size_t)dims, .codeBytes = ((size_t)dims + 7) / 8, .queryBits = queryBits,
            .innerProduct = innerProduct, .invSqrtDims = 1.0f / std::sqrt((float)dims),
            .maxCode = (float)((1 << queryBits) - 1), .factors = {}},
      layout((size_t)dims) {
  assert(!blocks || RaBitQBlockLayout::supports(dims));
  assert(dims > 0 && queryBits >= 1 && queryBits <= 8);
  size_t chunk = kernels->chunkBytes;
  if (chunk != 0) state.chunks = (state.codeBytes + (kernels->maskedChunks ? chunk - 1 : 0)) / chunk;
  if (!kernels->maskedChunks) state.tailWords = (state.codeBytes - state.chunks * chunk + 7) / 8;
  constexpr size_t ALIGN = 64;
  size_t residualBytes = (state.dims * sizeof(float) + ALIGN - 1) & ~(ALIGN - 1);
  // Whole 64-bit groups, so packPlanes can load past the last dimension.
  size_t quantizedBytes = (state.dims + 7 + ALIGN - 1) & ~(ALIGN - 1);
  size_t planeBytes = ((state.chunks * chunk + state.tailWords * 8) * (size_t)queryBits + ALIGN - 1) & ~(ALIGN - 1);
  size_t tableBytes = blockKernels != nullptr ? state.codeBytes * RaBitQBlockLayout::ROWS : 0;
  storage = std::make_unique_for_overwrite<uint8_t[]>(residualBytes + quantizedBytes + planeBytes + tableBytes + ALIGN);
  uint8_t* base = storage.get() + (ALIGN - (uintptr_t)storage.get() % ALIGN) % ALIGN;
  state.residual = (float*)base;
  state.quantized = base + residualBytes;
  state.planes = state.quantized + quantizedBytes;
  state.tables = state.planes + planeBytes;
  std::memset(state.quantized, 0, quantizedBytes + planeBytes + tableBytes);
  if (innerProduct) state.factors.queryNormSqr = faiss::fvec_norm_L2sqr(query, state.dims);
}

void RaBitQScorer::prepare(int wanted) const {
  if (blockKernels == nullptr) wanted &= ROW_KERNEL;
  if (wanted & ~prepared & ROW_KERNEL) kernels->packPlanes(state);
  if (wanted & ~prepared & BLOCK_KERNEL) blockKernels->buildTables(state.quantized, state.codeBytes, state.tables);
  prepared |= wanted;
}

uint8_t RaBitQScorer::planeByte(int32_t plane, size_t index) const {
  prepare(ROW_KERNEL);
  size_t qb = (size_t)state.queryBits;
  size_t chunk = kernels->chunkBytes;
  size_t chunkBytes = state.chunks * chunk;
  if (index < chunkBytes)
    return state.planes[(index / chunk) * qb * chunk + (size_t)plane * chunk + index % chunk];
  index -= chunkBytes;
  return state.planes[chunkBytes * qb + (index / 8) * qb * 8 + (size_t)plane * 8 + index % 8];
}

void RaBitQScorer::setList(const float* centroid, int wanted) {
  kernels->setList(state, centroid);
  prepared = 0;
  prepare(wanted);
}

RaBitQScorer::Counts RaBitQScorer::counts(const uint8_t* code) const {
  prepare(ROW_KERNEL);
  return kernels->counts(state, code);
}

void RaBitQScorer::score(const uint8_t* codes, size_t codeSize, size_t count, float* out) const {
  prepare(ROW_KERNEL);
  kernels->score(state, codes, codeSize, nullptr, count, out);
}

void RaBitQScorer::score(const uint8_t* codes, size_t codeSize, const uint16_t* rows, size_t count, float* out) const {
  prepare(ROW_KERNEL);
  kernels->scoreSelected(state, codes, codeSize, rows, count, out);
}

void RaBitQScorer::blockDots(const uint8_t* block, uint32_t* dots) const {
  assert(blockKernels != nullptr);
  prepare(BLOCK_KERNEL);
  blockKernels->dots(block, state.tables, state.codeBytes, dots);
}

void RaBitQScorer::scoreBlocks(const uint8_t* blocks, size_t count, float* out) const {
  assert(blockKernels != nullptr);
  prepare(BLOCK_KERNEL);
  blockKernels->score(state, layout, blocks, count, out);
}

RaBitQScorer::BlockWork RaBitQScorer::score(const uint8_t* codes, size_t codeSize, const uint8_t* blocks,
                                            const uint16_t* rows, size_t count, float* out) const {
  assert(count <= BLOCK_ROWS);
  constexpr size_t ROWS = RaBitQBlockLayout::ROWS;
  const size_t minRows = blockMinRows((int32_t)state.dims);
  if (count < minRows) {
    // No block can be dense.
    if (count != 0) score(codes, codeSize, rows, count, out);
    return {};
  }
  // Rows ascend: the last row of a block stores where the block ends, a
  // store per selected row and no branch; blocks without rows then take the
  // end of the block before.
  uint16_t starts[BLOCK_ROWS / ROWS + 1] = {};
  for (size_t i = 0; i < count; i++) starts[rows[i] / ROWS + 1] = (uint16_t)(i + 1);
  const size_t blockCount = rows[count - 1] / ROWS + 1;
  for (size_t b = 1; b <= blockCount; b++) starts[b] = std::max(starts[b], starts[b - 1]);
  return score(codes, codeSize, blocks, rows, starts, blockCount, out);
}

RaBitQScorer::BlockWork RaBitQScorer::score(const uint8_t* codes, size_t codeSize, const uint8_t* blocks,
                                            const uint16_t* rows, const uint16_t* blockStarts, size_t blockCount,
                                            float* out) const {
  assert(blockKernels != nullptr && blockCount <= BLOCK_ROWS / RaBitQBlockLayout::ROWS);
  constexpr size_t ROWS = RaBitQBlockLayout::ROWS;
  const size_t minRows = blockMinRows((int32_t)state.dims);
  const size_t count = blockStarts[blockCount];
  BlockWork work;
  if (count == 0) return work;
  uint32_t dense = 0;
  if (count >= minRows) {
    for (size_t b = 0; b < blockCount; b++)
      dense |= (uint32_t)((size_t)(blockStarts[b + 1] - blockStarts[b]) >= minRows) << b;
  }
  // Most filtered steps have no dense block: the row kernel alone.
  if (dense == 0) {
    score(codes, codeSize, rows, count, out);
    return work;
  }
  // Dense blocks score whole; the rows of the others, contiguous runs of
  // `rows`, go to the row kernel together and come back in the same runs.
  alignas(32) float scores[ROWS];
  uint16_t sparse[BLOCK_ROWS];
  size_t sparseCount = 0;
  for (size_t b = 0; b < blockCount; b++) {
    size_t begin = blockStarts[b], end = blockStarts[b + 1];
    if ((dense >> b) & 1) {
      scoreBlocks(blocks + b * layout.bytes, ROWS, scores);
      for (size_t k = begin; k < end; k++) out[k] = scores[rows[k] % ROWS];
      work.blocks++;
      work.rows += end - begin;
    } else {
      std::memcpy(sparse + sparseCount, rows + begin, (end - begin) * sizeof(uint16_t));
      sparseCount += end - begin;
    }
  }
  if (sparseCount != 0) {
    alignas(64) float scored[BLOCK_ROWS];
    score(codes, codeSize, sparse, sparseCount, scored);
    for (size_t b = 0, at = 0; b < blockCount; b++) {
      size_t begin = blockStarts[b], end = blockStarts[b + 1];
      if ((dense >> b) & 1) continue;
      std::memcpy(out + begin, scored + at, (end - begin) * sizeof(float));
      at += end - begin;
    }
  }
  return work;
}

}  // namespace luxir
