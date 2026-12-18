// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace luxir {
namespace rabitq {

// Coefficients for one query and list centroid.
struct Factors {
  // Coefficients for the weighted query count, row popcount and constant term.
  float c1 = 0, c2 = 0, c34 = 0;
  float queryToCentroidSqr = 0, queryNormSqr = 0;
};

// Integer terms of the one-bit estimate, before applying the factors.
struct Counts {
  // Sum of quantized query values where the row bit is set.
  uint64_t dot = 0;
  uint64_t popcount = 0;
};

// The extended stage's 8-bit query: values are low + delta * code.
struct ExtendedFactors {
  float delta = 0, low = 0;
  // ||q - c||^2 for L2, <q, c> for inner product.
  float base = 0;
  uint64_t sum = 0;
};

// Query and list state shared by all kernel levels.
struct State {
  const float* query;
  size_t dims;
  // Bytes of one row's binary code, excluding its float factors.
  size_t codeBytes;
  // Full SIMD chunks (the last may be masked) followed by 64-bit words.
  size_t chunks = 0, tailWords = 0;
  int32_t queryBits;
  // Bits per code, 1 to 9; above 1 the scorer also prepares the extended stage.
  int32_t codeBits = 1;
  bool innerProduct;
  float invSqrtDims;
  // Largest quantized query value.
  float maxCode;
  // FAISS's g_error: L2 distance from the query to the current centroid.
  float gError = 0;
  Factors factors;
  ExtendedFactors extendedFactors;
  // Most lists pass no row through the gate: quantize for them on demand.
  bool extendedReady = true;
  float extendedHigh = 0;
  float* residual = nullptr;
  uint8_t* quantized = nullptr;
  // Planes grouped by SIMD chunk, then by tail word.
  uint8_t* planes = nullptr;
  // The 8-bit quantization and its planes, or the 1-bit pass's when it has 8
  // query bits.
  uint8_t* extendedQuantized = nullptr;
  uint8_t* extendedPlanes = nullptr;
};

struct Kernels;

}  // namespace rabitq

// Replacement for faiss::RaBitQDistanceComputerQ::distance_to_code_1bit
// on non-centered 1-bit codes with 1 to 8 query bits, under L2 or inner product.
//
// Quantizes each residual by rounding (value - low) / delta half up, clamped
// to [0, 2^queryBits - 1]; constant residuals quantize to zero. Float estimates
// may vary with compiler contraction and kernel level.
//
// One instance serves one scan task. The constructor binds the kernel level
// and allocates its query layout; setList() re-quantizes into those buffers.
// GCC x86-64 builds select a level at run time. Scoring dispatches once per
// block of rows.
//
// With 2 to 9 code bits it also replaces distance_to_code_full on the split
// rows of RaBitQLayout: the extended estimate is the integer inner product of
// all code bit planes with an 8-bit quantization of the residual, whatever the
// 1-bit pass's query bits (9-bit codes multiply their extra byte instead).
// FAISS multiplies float residuals, so the extended estimates agree with it
// within 8-bit query-quantization error.
class RaBitQScorer {
  // The level fixes the plane layout for the lifetime of the scorer.
  const rabitq::Kernels* kernels;
  rabitq::State state;
  // One allocation holds the residual, quantized bytes and planes, and for
  // extended codes the 8-bit quantization and its planes.
  std::unique_ptr<uint8_t[]> storage;

public:
  using Factors = rabitq::Factors;
  using Counts = rabitq::Counts;
  using ExtendedFactors = rabitq::ExtendedFactors;
  static constexpr int32_t EXTENDED_QUERY_BITS = 8;

  // BEST is the fastest supported level for the code size: the first level
  // for codes of at most two 64-bit words, the last otherwise.
  enum class Level { GENERIC, AVX2, AVX512, NEON, BEST };
  // Row offsets fit in 16 bits: the scan selects at most one block of rows.
  static constexpr size_t BLOCK_ROWS = 256;

  // Levels available on this CPU, widest last.
  static std::span<const Level> supported();
  RaBitQScorer(int32_t dims, int32_t queryBits, bool innerProduct, const float* query, Level level = Level::BEST,
               int32_t codeBits = 1);

  // Prepares for the codes of the list with this (rotated-space) centroid.
  void setList(const float* centroid);

  float queryToCentroid() const { return state.gError; }
  const Factors& listFactors() const { return state.factors; }
  // The extended stage's own quantization, which extended() runs on its first
  // row in a list. Factors and values are those of the last prepared list.
  void prepareExtended();
  const ExtendedFactors& listExtendedFactors() const { return state.extendedFactors; }
  // Quantized values, planes and the scoring kernel's integer counts; for tests.
  uint8_t quantizedValue(size_t index) const { return state.quantized[index]; }
  uint8_t extendedQuantizedValue(size_t index) const { return state.extendedQuantized[index]; }
  Counts counts(const uint8_t* code) const;
  uint8_t planeByte(int32_t plane, size_t index) const;
  // Over all code bits: dot = sum of code value * 8-bit query value, popcount =
  // sum of code values. `sign` and `extra` are one row's RaBitQLayout regions.
  Counts extendedCounts(const uint8_t* sign, const uint8_t* extra);

  // FAISS's full multi-bit estimate of one row, without its L2 clamp at zero.
  float extended(const uint8_t* sign, const uint8_t* extra);

  // out[i] = estimated distance of row i, for `count` rows at `codes`.
  void score(const uint8_t* codes, size_t codeSize, size_t count, float* out) const;
  // out[i] = estimated distance of row `rows[i]`.
  void score(const uint8_t* codes, size_t codeSize, const uint16_t* rows, size_t count, float* out) const;
};

}  // namespace luxir
