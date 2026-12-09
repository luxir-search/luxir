// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Shared RaBitQ kernel body. Included inside each level's namespace and
// target region, which supply the chunk layout, ChunkOps and minMaxPrefix.

inline LUXIR_INLINE uint64_t load64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// Query values are finite. SIMD min/max may choose a different signed zero,
// which only changes the sign of a zero c2 and leaves estimates unchanged.
inline LUXIR_INLINE void minMax(const float* values, size_t n, float& low, float& high) {
  low = high = values[0];
  for (size_t i = minMaxPrefix(values, n, low, high); i < n; i++) {
    low = values[i] < low ? values[i] : low;
    high = high < values[i] ? values[i] : high;
  }
}

// Scorer definition: round (residual - low) / delta half up and clamp to the
// query-code range. Constant residuals map to zero (0 * inf becomes NaN, then
// the first comparison selects zero). The half test has no rounding of its own.
// Auto-vectorized under the enclosing level's target.
LUXIR_NOINLINE uint32_t quantize(const float* LUXIR_RESTRICT residual, size_t n, float low, float scale,
                                  float maxCode, uint8_t* LUXIR_RESTRICT out) {
  uint32_t sum = 0;
  for (size_t i = 0; i < n; i++) {
    float x = (residual[i] - low) * scale;
    x = x >= 0 ? x : 0;
    x = x < maxCode ? x : maxCode;
    int32_t truncated = (int32_t)x;
    int32_t code = truncated + (x - (float)truncated >= 0.5f ? 1 : 0);
    out[i] = (uint8_t)code;
    sum += (uint32_t)code;
  }
  return sum;
}

// Transposes 8 bytes and 8 bit planes: on return byte p holds bit p of each
// input byte, the input's first byte in the lowest bit.
inline LUXIR_INLINE uint64_t transposeBits(uint64_t x) {
  uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
  x ^= t ^ (t << 7);
  t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
  x ^= t ^ (t << 14);
  t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
  return x ^ t ^ (t << 28);
}

// FAISS packs one bit at a time; the word path here takes eight dimensions
// at a time and vector packers take 32 or 64.
template <typename Ops>
void packPlanes(const State& state, const uint8_t* in, uint8_t* out, size_t qb) {
  auto packUnit = [&](size_t unit, size_t dimsLeft) {
    for (size_t byte = 0; byte < unit; byte++, in += 8) {
      if (byte * 8 >= dimsLeft) {
        for (size_t p = 0; p < qb; p++) out[p * unit + byte] = 0;
        continue;
      }
      uint64_t x = transposeBits(load64(in));
      for (size_t p = 0; p < qb; p++, x >>= 8) out[p * unit + byte] = (uint8_t)x;
    }
    out += qb * unit;
  };
  size_t left = state.dims;
  if constexpr (CHUNK_BYTES != 0) {
    for (size_t c = 0; c < state.chunks; c++, left = left > CHUNK_BYTES * 8 ? left - CHUNK_BYTES * 8 : 0) {
      if constexpr (requires { Ops::packChunk(in, out, qb, left); }) {
        Ops::packChunk(in, out, qb, left);
      } else {
        packUnit(CHUNK_BYTES, left);
      }
    }
  }
  for (size_t w = 0; w < state.tailWords; w++, left = left > 64 ? left - 64 : 0) packUnit(8, left);
}

void setList(State& state, const float* centroid) {
  const size_t dims = state.dims;
  auto& factors = state.factors;
  factors.queryToCentroidSqr = faiss::fvec_L2sqr(state.query, centroid, dims);
  state.gError = std::sqrt(factors.queryToCentroidSqr);
  float* LUXIR_RESTRICT r = state.residual;
  const float* LUXIR_RESTRICT q = state.query;
  const float* LUXIR_RESTRICT c = centroid;
  for (size_t i = 0; i < dims; i++) r[i] = q[i] - c[i];
  float low, high;
  minMax(r, dims, low, high);
  float delta = (high - low) / state.maxCode;
  uint32_t sum = quantize(r, dims, low, 1.0f / delta, state.maxCode, state.quantized);
  packPlanes<ChunkOps>(state, state.quantized, state.planes, (size_t)state.queryBits);
  factors.c1 = 2 * delta * state.invSqrtDims;
  factors.c2 = 2 * low * state.invSqrtDims;
  factors.c34 = state.invSqrtDims * (delta * (float)sum + (float)dims * low);
  if (state.codeBits > 1) {
    auto& e = state.extendedFactors;
    e.low = low;
    e.base = state.innerProduct ? faiss::fvec_inner_product(state.query, centroid, dims) : factors.queryToCentroidSqr;
    state.extendedReady = state.queryBits == RaBitQScorer::EXTENDED_QUERY_BITS;
    if (state.extendedReady) {
      e.delta = delta;
      e.sum = sum;
    } else {
      state.extendedHigh = high;
    }
  }
}

void prepareExtended(State& state) {
  if (state.extendedReady) return;
  constexpr float MAX_EXTENDED = (float)((1 << RaBitQScorer::EXTENDED_QUERY_BITS) - 1);
  auto& e = state.extendedFactors;
  e.delta = (state.extendedHigh - e.low) / MAX_EXTENDED;
  e.sum = quantize(state.residual, state.dims, e.low, 1.0f / e.delta, MAX_EXTENDED, state.extendedQuantized);
  packPlanes<ChunkOps>(state, state.extendedQuantized, state.extendedPlanes, RaBitQScorer::EXTENDED_QUERY_BITS);
  state.extendedReady = true;
}

template <int QB>
inline LUXIR_INLINE Counts countCode(const State& state, const uint8_t* code, const uint8_t* planes,
                                      const ChunkOps& ops) {
  size_t codeBytes = state.codeBytes, chunks = state.chunks, tailWords = state.tailWords;
  uint64_t dot = 0, sum = 0;
  if constexpr (CHUNK_BYTES != 0) {
    if (chunks != 0) ops.score<QB>(code, planes, chunks, dot, sum);
  }
  if constexpr (!MASKED_CHUNKS) {
    // Only the last word can overlap the factor bytes. Planes are zero there.
    const uint64_t lastMask = codeBytes % 8 == 0 ? ~(uint64_t)0 : ((uint64_t)1 << (codeBytes % 8 * 8)) - 1;
    const uint8_t* plane = planes + chunks * CHUNK_BYTES * QB;
    for (size_t w = 0; w < tailWords; w++, plane += QB * sizeof(uint64_t)) {
      uint64_t row = load64(code + chunks * CHUNK_BYTES + w * sizeof(uint64_t));
      for (int p = 0; p < QB; p++)
        dot += (uint64_t)std::popcount(row & load64(plane + (size_t)p * sizeof(uint64_t))) << p;
      sum += (uint64_t)std::popcount(w + 1 == tailWords ? row & lastMask : row);
    }
  }
  return {dot, sum};
}

Counts counts(const State& state, const uint8_t* code) {
  const ChunkOps ops(state.codeBytes);
  switch (state.queryBits) {
    case 1: return countCode<1>(state, code, state.planes, ops);
    case 2: return countCode<2>(state, code, state.planes, ops);
    case 3: return countCode<3>(state, code, state.planes, ops);
    case 4: return countCode<4>(state, code, state.planes, ops);
    case 5: return countCode<5>(state, code, state.planes, ops);
    case 6: return countCode<6>(state, code, state.planes, ops);
    case 7: return countCode<7>(state, code, state.planes, ops);
    default: return countCode<8>(state, code, state.planes, ops);
  }
}

// Sum of query[i] * code[i] and of code[i] over n bytes: the byte plane of
// 9-bit codes, whose 8 extra bits are one byte per dimension.
LUXIR_NOINLINE void byteDot(const uint8_t* LUXIR_RESTRICT query, const uint8_t* LUXIR_RESTRICT code, size_t n,
                            uint64_t& dot, uint64_t& sum) {
  size_t i = 0;
  dot = 0;
  sum = 0;
#if defined(__AVX2__)
  // 16-bit products, pairwise summed into 32-bit lanes: at most 4 * 255^2
  // per lane and step, so the lanes are widened every 4096 steps.
  __m256i dots = _mm256_setzero_si256(), sums = _mm256_setzero_si256();
  while (i + 32 <= n) {
    __m256i acc = _mm256_setzero_si256();
    for (size_t steps = 0; steps < 4096 && i + 32 <= n; steps++, i += 32) {
      __m256i q = _mm256_loadu_si256((const __m256i*)(query + i));
      __m256i c = _mm256_loadu_si256((const __m256i*)(code + i));
      __m256i lo = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(q)),
                                     _mm256_cvtepu8_epi16(_mm256_castsi256_si128(c)));
      __m256i hi = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(q, 1)),
                                     _mm256_cvtepu8_epi16(_mm256_extracti128_si256(c, 1)));
      acc = _mm256_add_epi32(acc, _mm256_add_epi32(lo, hi));
      sums = _mm256_add_epi64(sums, _mm256_sad_epu8(c, _mm256_setzero_si256()));
    }
    dots = _mm256_add_epi64(dots, _mm256_add_epi64(_mm256_cvtepu32_epi64(_mm256_castsi256_si128(acc)),
                                                   _mm256_cvtepu32_epi64(_mm256_extracti128_si256(acc, 1))));
  }
  auto reduce = [](__m256i x) {
    __m128i r = _mm_add_epi64(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    return (uint64_t)_mm_cvtsi128_si64(_mm_add_epi64(r, _mm_unpackhi_epi64(r, r)));
  };
  dot = reduce(dots);
  sum = reduce(sums);
#elif defined(__ARM_NEON)
  uint64x2_t dots = vdupq_n_u64(0), sums = vdupq_n_u64(0);
  while (i + 16 <= n) {
    // The 16-bit code sums take 2 * 255 per lane and step: widen every 128.
    uint32x4_t acc = vdupq_n_u32(0);
    uint16x8_t codeSum = vdupq_n_u16(0);
    for (size_t steps = 0; steps < 128 && i + 16 <= n; steps++, i += 16) {
      uint8x16_t q = vld1q_u8(query + i), c = vld1q_u8(code + i);
      acc = vpadalq_u16(acc, vmull_u8(vget_low_u8(q), vget_low_u8(c)));
      acc = vpadalq_u16(acc, vmull_high_u8(q, c));
      codeSum = vpadalq_u8(codeSum, c);
    }
    dots = vpadalq_u32(dots, acc);
    sums = vpadalq_u32(sums, vpaddlq_u16(codeSum));
  }
  dot = vaddvq_u64(dots);
  sum = vaddvq_u64(sums);
#endif
  for (; i < n; i++) {
    dot += (uint64_t)query[i] * code[i];
    sum += code[i];
  }
}

Counts extendedCounts(State& state, const uint8_t* sign, const uint8_t* extra) {
  assert(state.codeBits > 1);
  prepareExtended(state);
  const ChunkOps ops(state.codeBytes);
  // The sign bit is the top bit of the code value, plane p its bit p.
  auto [dot, sum] = countCode<RaBitQScorer::EXTENDED_QUERY_BITS>(state, sign, state.extendedPlanes, ops);
  int32_t extraBits = state.codeBits - 1;
  dot <<= extraBits;
  sum <<= extraBits;
  if (extraBits == 8) {
    uint64_t byteDots, byteSums;
    byteDot(state.extendedQuantized, extra, state.dims, byteDots, byteSums);
    return {dot + byteDots, sum + byteSums};
  }
  for (int32_t p = 0; p < extraBits; p++) {
    auto plane = countCode<RaBitQScorer::EXTENDED_QUERY_BITS>(state, extra + (size_t)p * state.codeBytes,
                                                              state.extendedPlanes, ops);
    dot += plane.dot << p;
    sum += plane.popcount << p;
  }
  return {dot, sum};
}

template <int QB, bool IP, bool Selected>
LUXIR_NOINLINE void scoreBlock(const State& state, const uint8_t* codes, size_t codeSize, const uint16_t* rows,
                               size_t count, float* LUXIR_RESTRICT out) {
  const size_t binary = state.codeBytes;
  const ChunkOps ops(binary);
  const auto& factors = state.factors;
  const float c1 = factors.c1, c2 = factors.c2, c34 = factors.c34;
  const float queryToCentroid = factors.queryToCentroidSqr, queryNorm = factors.queryNormSqr;
  for (size_t i = 0; i < count; i++) {
    const uint8_t* code = codes + (Selected ? (size_t)rows[i] : i) * codeSize;
    // Filtered rows skip unevenly, out of the hardware prefetcher's reach.
    if constexpr (Selected) {
      if (i + PREFETCH_ROWS < count) {
        const uint8_t* next = codes + (size_t)rows[i + PREFETCH_ROWS] * codeSize;
        __builtin_prefetch(next);
        __builtin_prefetch(next + codeSize - 1);
      }
    }
    auto [dot, sum] = countCode<QB>(state, code, state.planes, ops);
    float orMinusC, dpMultiplier;
    std::memcpy(&orMinusC, code + binary, sizeof(float));
    std::memcpy(&dpMultiplier, code + binary + sizeof(float), sizeof(float));
    // Through int64: unsigned 64-bit to float is slow without AVX-512.
    float finalDot = c1 * (float)(int64_t)dot + c2 * (float)(int64_t)sum - c34;
    float preDist = orMinusC + queryToCentroid - 2 * dpMultiplier * finalDot;
    out[i] = IP ? -0.5f * (preDist - queryNorm) : preDist;
  }
}

template <bool Selected>
void dispatch(const State& state, const uint8_t* codes, size_t codeSize, const uint16_t* rows,
              size_t count, float* out) {
  auto run = [&]<int QB>() {
    if (state.innerProduct) scoreBlock<QB, true, Selected>(state, codes, codeSize, rows, count, out);
    else scoreBlock<QB, false, Selected>(state, codes, codeSize, rows, count, out);
  };
  switch (state.queryBits) {
    case 1: run.template operator()<1>(); break;
    case 2: run.template operator()<2>(); break;
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    case 5: run.template operator()<5>(); break;
    case 6: run.template operator()<6>(); break;
    case 7: run.template operator()<7>(); break;
    default: run.template operator()<8>(); break;
  }
}

constexpr Kernels kernels = {LEVEL, CHUNK_BYTES, MASKED_CHUNKS, setList, prepareExtended, counts, extendedCounts,
                             dispatch<false>, dispatch<true>};
