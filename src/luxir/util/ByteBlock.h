// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

// The x86 target regions are GCC's; other compilers get the portable block. A block of a
// region is for functions of a region that has as much.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define LUXIR_BYTES_X86
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define LUXIR_BYTES_NEON
#include <arm_neon.h>
#endif

#include "luxir/util/luxir_util.h"

namespace luxir {

// What is known by a code of one byte.
struct alignas(64) ByteTable : std::array<uint8_t, 256> {};

// 64 bytes side by side, one for each document of a word of a mask. This one is for any
// CPU, and says what the others below have to do.
struct PortableByteBlock {
  static constexpr bool GATHERS_AT_ONCE = false;
  std::array<uint8_t, 64> bytes;

  static PortableByteBlock fill(uint8_t value) {
    PortableByteBlock to;
    to.bytes.fill(value);
    return to;
  }
  static PortableByteBlock load(const uint8_t* from) {
    PortableByteBlock to;
    std::memcpy(to.bytes.data(), from, 64);
    return to;
  }
  void store(uint8_t* to) const { std::memcpy(to, bytes.data(), 64); }
  // Moves the bytes that the mask has next to each other, in order. Others are not read.
  // There has to be room for 64.
  static void gather(const uint8_t* from, uint64_t mask, uint8_t* to) {
    for (; mask; mask &= mask - 1) *to++ = from[std::countr_zero(mask)];
  }
  // The entries of the codes that the mask has, and 0 for the others.
  static PortableByteBlock look(const ByteTable& table, const PortableByteBlock& codes, uint64_t mask) {
    auto to = fill(0);
    for (; mask; mask &= mask - 1) {
      auto i = (size_t)std::countr_zero(mask);
      to.bytes[i] = table[codes.bytes[i]];
    }
    return to;
  }
  friend PortableByteBlock most(PortableByteBlock a, const PortableByteBlock& b) {
    for (size_t i = 0; i < 64; i++) a.bytes[i] = std::max(a.bytes[i], b.bytes[i]);
    return a;
  }
  // No more than 255.
  friend PortableByteBlock add(PortableByteBlock a, const PortableByteBlock& b) {
    for (size_t i = 0; i < 64; i++) a.bytes[i] = (uint8_t)std::min(255, a.bytes[i] + b.bytes[i]);
    return a;
  }
  friend uint64_t atLeast(const PortableByteBlock& a, const PortableByteBlock& b) {
    uint64_t to = 0;
    for (size_t i = 0; i < 64; i++) to |= (uint64_t)(a.bytes[i] >= b.bytes[i]) << i;
    return to;
  }
};

#ifdef LUXIR_BYTES_X86
#pragma GCC push_options
#pragma GCC target("avx2")

struct Avx2ByteBlock {
  static constexpr bool GATHERS_AT_ONCE = false;
  __m256i bytes[2];

  static LUXIR_INLINE inline Avx2ByteBlock fill(uint8_t value) {
    auto all = _mm256_set1_epi8((char)value);
    return {{all, all}};
  }
  static LUXIR_INLINE inline Avx2ByteBlock load(const uint8_t* from) {
    return {{_mm256_loadu_si256((const __m256i*)from), _mm256_loadu_si256((const __m256i*)(from + 32))}};
  }
  LUXIR_INLINE inline void store(uint8_t* to) const {
    for (size_t i = 0; i < 2; i++) _mm256_storeu_si256((__m256i*)(to + i * 32), bytes[i]);
  }
  static LUXIR_INLINE inline void gather(const uint8_t* from, uint64_t mask, uint8_t* to) {
    PortableByteBlock::gather(from, mask, to);
  }
  // A row of 16 entries at a time, up to the row of the highest code that is asked for, as
  // lengths have low ones. Codes of other rows get their top bit set, and with that 0.
  static LUXIR_INLINE inline Avx2ByteBlock look(const ByteTable& table, const Avx2ByteBlock& codes, uint64_t mask) {
    const __m256i wanted[2] = {spread((uint32_t)mask), spread((uint32_t)(mask >> 32))};
    auto known = codes;
    for (size_t i = 0; i < 2; i++) known.bytes[i] = _mm256_and_si256(known.bytes[i], wanted[i]);
    auto to = fill(0);
    const auto others = _mm256_set1_epi8(0x70);
    const int last = highestOf(known) >> 4;
    for (int r = 0; r <= last; r++) {
      auto row = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)(table.data() + r * 16)));
      auto here = _mm256_set1_epi8((char)(r << 4));
      for (size_t i = 0; i < 2; i++) {
        auto at = _mm256_adds_epu8(_mm256_xor_si256(known.bytes[i], here), others);
        to.bytes[i] = _mm256_or_si256(to.bytes[i], _mm256_shuffle_epi8(row, at));
      }
    }
    for (size_t i = 0; i < 2; i++) to.bytes[i] = _mm256_and_si256(to.bytes[i], wanted[i]);
    return to;
  }
  friend LUXIR_INLINE inline Avx2ByteBlock most(Avx2ByteBlock a, const Avx2ByteBlock& b) {
    for (size_t i = 0; i < 2; i++) a.bytes[i] = _mm256_max_epu8(a.bytes[i], b.bytes[i]);
    return a;
  }
  friend LUXIR_INLINE inline Avx2ByteBlock add(Avx2ByteBlock a, const Avx2ByteBlock& b) {
    for (size_t i = 0; i < 2; i++) a.bytes[i] = _mm256_adds_epu8(a.bytes[i], b.bytes[i]);
    return a;
  }
  friend LUXIR_INLINE inline uint64_t atLeast(const Avx2ByteBlock& a, const Avx2ByteBlock& b) {
    uint64_t to = 0;
    for (size_t i = 0; i < 2; i++) {
      auto is = _mm256_cmpeq_epi8(_mm256_max_epu8(a.bytes[i], b.bytes[i]), a.bytes[i]);
      to |= (uint64_t)(uint32_t)_mm256_movemask_epi8(is) << (i * 32);
    }
    return to;
  }

private:
  static LUXIR_INLINE inline int highestOf(const Avx2ByteBlock& block) {
    auto high = _mm256_max_epu8(block.bytes[0], block.bytes[1]);
    // There is an instruction for the lowest of 8 words. Each gets the lower one of two bytes.
    auto turned = _mm_xor_si128(_mm_max_epu8(_mm256_castsi256_si128(high), _mm256_extracti128_si256(high, 1)), _mm_set1_epi8(-1));
    auto words = _mm_and_si128(_mm_min_epu8(turned, _mm_srli_epi16(turned, 8)), _mm_set1_epi16(255));
    return 255 - (_mm_cvtsi128_si32(_mm_minpos_epu16(words)) & 255);
  }
  // A byte of ones for each bit.
  static LUXIR_INLINE inline __m256i spread(uint32_t mask) {
    const auto from = _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303);
    const auto bit = _mm256_set1_epi64x((int64_t)0x8040201008040201);
    auto copies = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)mask), from);
    return _mm256_cmpeq_epi8(_mm256_and_si256(copies, bit), bit);
  }
};

#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target("avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2")

struct VbmiByteBlock {
  static constexpr bool GATHERS_AT_ONCE = true;
  __m512i bytes;

  static LUXIR_INLINE inline VbmiByteBlock fill(uint8_t value) { return {_mm512_set1_epi8((char)value)}; }
  static LUXIR_INLINE inline VbmiByteBlock load(const uint8_t* from) { return {_mm512_loadu_si512(from)}; }
  LUXIR_INLINE inline void store(uint8_t* to) const { _mm512_storeu_si512(to, bytes); }
  static LUXIR_INLINE inline void gather(const uint8_t* from, uint64_t mask, uint8_t* to) {
    _mm512_storeu_si512(to, _mm512_maskz_compress_epi8(mask, _mm512_maskz_loadu_epi8(mask, from)));
  }
  static LUXIR_INLINE inline VbmiByteBlock look(const ByteTable& table, VbmiByteBlock codes, uint64_t mask) {
    const uint8_t* t = table.data();
    auto low = _mm512_permutex2var_epi8(_mm512_load_si512(t), codes.bytes, _mm512_load_si512(t + 64));
    auto high = _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), codes.bytes, _mm512_load_si512(t + 192));
    return {_mm512_maskz_mov_epi8(mask, _mm512_mask_blend_epi8(_mm512_movepi8_mask(codes.bytes), low, high))};
  }
  friend LUXIR_INLINE inline VbmiByteBlock most(VbmiByteBlock a, VbmiByteBlock b) { return {_mm512_max_epu8(a.bytes, b.bytes)}; }
  friend LUXIR_INLINE inline VbmiByteBlock add(VbmiByteBlock a, VbmiByteBlock b) { return {_mm512_adds_epu8(a.bytes, b.bytes)}; }
  friend LUXIR_INLINE inline uint64_t atLeast(VbmiByteBlock a, VbmiByteBlock b) { return _mm512_cmpge_epu8_mask(a.bytes, b.bytes); }
};

#pragma GCC pop_options
#endif

#ifdef LUXIR_BYTES_NEON

struct NeonByteBlock {
  static constexpr bool GATHERS_AT_ONCE = false;
  uint8x16_t bytes[4];

  static LUXIR_INLINE inline NeonByteBlock fill(uint8_t value) {
    auto all = vdupq_n_u8(value);
    return {{all, all, all, all}};
  }
  static LUXIR_INLINE inline NeonByteBlock load(const uint8_t* from) {
    return {{vld1q_u8(from), vld1q_u8(from + 16), vld1q_u8(from + 32), vld1q_u8(from + 48)}};
  }
  LUXIR_INLINE inline void store(uint8_t* to) const {
    for (size_t i = 0; i < 4; i++) vst1q_u8(to + i * 16, bytes[i]);
  }
  static LUXIR_INLINE inline void gather(const uint8_t* from, uint64_t mask, uint8_t* to) {
    PortableByteBlock::gather(from, mask, to);
  }
  // A lookup gives 0 for an index that is behind its 64 entries.
  static LUXIR_INLINE inline NeonByteBlock look(const ByteTable& table, const NeonByteBlock& codes, uint64_t mask) {
    auto to = fill(0);
    for (size_t q = 0; q < 4; q++) {
      auto entries = vld1q_u8_x4(table.data() + q * 64);
      auto before = vdupq_n_u8((uint8_t)(q * 64));
      for (size_t i = 0; i < 4; i++) {
        to.bytes[i] = vorrq_u8(to.bytes[i], vqtbl4q_u8(entries, vsubq_u8(codes.bytes[i], before)));
      }
    }
    for (size_t i = 0; i < 4; i++) {
      auto bits = vcombine_u8(vdup_n_u8((uint8_t)(mask >> (i * 16))), vdup_n_u8((uint8_t)(mask >> (i * 16 + 8))));
      to.bytes[i] = vandq_u8(to.bytes[i], vtstq_u8(bits, bit()));
    }
    return to;
  }
  friend LUXIR_INLINE inline NeonByteBlock most(NeonByteBlock a, const NeonByteBlock& b) {
    for (size_t i = 0; i < 4; i++) a.bytes[i] = vmaxq_u8(a.bytes[i], b.bytes[i]);
    return a;
  }
  friend LUXIR_INLINE inline NeonByteBlock add(NeonByteBlock a, const NeonByteBlock& b) {
    for (size_t i = 0; i < 4; i++) a.bytes[i] = vqaddq_u8(a.bytes[i], b.bytes[i]);
    return a;
  }
  friend LUXIR_INLINE inline uint64_t atLeast(const NeonByteBlock& a, const NeonByteBlock& b) {
    uint8x16_t is[4];
    for (size_t i = 0; i < 4; i++) is[i] = vandq_u8(vcgeq_u8(a.bytes[i], b.bytes[i]), bit());
    auto sum = vpaddq_u8(vpaddq_u8(is[0], is[1]), vpaddq_u8(is[2], is[3]));
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(sum, sum)), 0);
  }

private:
  static LUXIR_INLINE inline uint8x16_t bit() { return vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201)); }
};

#endif

} // namespace luxir
