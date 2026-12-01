// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

#include "luxir/schema/FieldType.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/luxir_util.h"

// Reductions over one batch of raw column values (as an int column stores
// them) for the metric accumulators' raw batch entry points. Each is a plain
// loop over the batch that the compiler can vectorize, kept out of line so
// the accumulator translation unit's inlining budget does not pay for them.
namespace luxir::raw_kernels {

// The exact sum of the values. Each splits into a signed high and an unsigned
// low 32-bit lane, and neither lane sum can overflow below 2^31 values.
LUXIR_NOINLINE inline __int128 sumInt64(std::span<const int64_t> values) {
  assert(values.size() < (size_t{1} << 31));
  uint64_t lo = 0;
  int64_t hi = 0;
  for (int64_t v : values) {
    lo += (uint32_t)v;
    hi += v >> 32;
  }
  return ((__int128)hi << 32) + (__int128)lo;
}

// The least (or greatest) value of a nonempty span.
template <bool Minimum>
LUXIR_NOINLINE int64_t extremeInt64(std::span<const int64_t> values) {
  assert(!values.empty());
  int64_t extreme = values[0];
  for (int64_t v : values) extreme = Minimum ? std::min(extreme, v) : std::max(extreme, v);
  return extreme;
}

// No sortable FLOAT or DOUBLE encodes to it: it would be a negative NaN, and
// NaN is stored canonical.
constexpr int64_t NO_SORTABLE = std::numeric_limits<int64_t>::min();

// The sortable encoding of +Inf in a FLOAT or DOUBLE column. Every stored
// encoding above it is the canonical NaN.
inline int64_t sortableInfinity(FieldType::Type columnType) {
  return columnType == FieldType::FLOAT
      ? (int64_t)floatToSortableInt32(std::numeric_limits<float>::infinity())
      : doubleToSortableInt64(std::numeric_limits<double>::infinity());
}

// The least (or greatest) non-NaN value of sortable FLOAT or DOUBLE
// encodings, still encoded, or NO_SORTABLE when every value is NaN. The
// encoding orders -0.0 below +0.0, so a min prefers -0.0 and a max +0.0.
template <bool Minimum>
LUXIR_NOINLINE int64_t extremeSortable(std::span<const int64_t> values,
                                       FieldType::Type columnType) {
  int64_t infinity = sortableInfinity(columnType);
#ifndef NDEBUG
  int64_t nan = columnType == FieldType::FLOAT
      ? (int64_t)floatToSortableInt32(std::numeric_limits<float>::quiet_NaN())
      : doubleToSortableInt64(std::numeric_limits<double>::quiet_NaN());
  for (int64_t v : values) assert(v <= infinity || v == nan);
#endif
  if constexpr (Minimum) {
    // NaN sorts above +Inf, so it is the least only when every value is NaN.
    int64_t extreme = std::numeric_limits<int64_t>::max();
    for (int64_t v : values) extreme = std::min(extreme, v);
    return extreme > infinity ? NO_SORTABLE : extreme;
  } else {
    int64_t extreme = NO_SORTABLE;
    for (int64_t v : values) extreme = std::max(extreme, v > infinity ? NO_SORTABLE : v);
    return extreme;
  }
}

// Adds the non-NaN values of sortable FLOAT or DOUBLE encodings to sum, left
// to right, and returns how many there were. A NaN adds -0.0, the identity of
// double addition (+0.0 is not: -0.0 + +0.0 is +0.0), so the sum is
// bit-identical to one that skips it.
LUXIR_NOINLINE inline uint64_t sumSortable(std::span<const int64_t> values,
                                           FieldType::Type columnType, double& sum) {
  constexpr size_t CHUNK = 256;
  double decoded[CHUNK];
  double s = sum;
  uint64_t count = 0;
  for (size_t begin = 0; begin < values.size(); begin += CHUNK) {
    size_t n = std::min(CHUNK, values.size() - begin);
    const int64_t* in = values.data() + begin;
    if (columnType == FieldType::FLOAT) {
      for (size_t i = 0; i < n; i++) decoded[i] = (double)sortableInt32ToFloat((int32_t)in[i]);
    } else {
      assert(columnType == FieldType::DOUBLE);
      for (size_t i = 0; i < n; i++) decoded[i] = sortableInt64ToDouble(in[i]);
    }
    for (size_t i = 0; i < n; i++) {
      bool nan = std::isnan(decoded[i]);
      s += nan ? -0.0 : decoded[i];
      count += !nan;
    }
  }
  sum = s;
  return count;
}

} // namespace luxir::raw_kernels
