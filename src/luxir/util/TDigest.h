// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <numbers>
#include <span>
#include <vector>

#include <boost/sort/pdqsort/pdqsort.hpp>

#include "luxir/util/NumericUtils.h"
#include "luxir/util/luxir_util.h"

namespace luxir {

// Radix crosses pdqsort_branchless near 96 random doubles on Zen 5, and
// earlier for integer-valued doubles.
inline constexpr size_t TDIGEST_MIN_RADIX = 96;

// Sorts finite doubles without -0.0 ascending. Equal values then have
// identical bits, so every correct sort gives the same sequence. Short
// inputs use a branchless comparison sort; longer ones that are not already
// in order, either way, an LSD radix sort over the order-preserving bit
// patterns, 8-bit digits, skipping digits that are equal across all values.
inline void sortFiniteDoubles(std::span<double> values) {
  const size_t n = values.size();
  if (n < TDIGEST_MIN_RADIX) {
    boost::sort::pdqsort_branchless(values.begin(), values.end());
    return;
  }
  if (std::is_sorted(values.begin(), values.end())) return;
  if (std::is_sorted(values.rbegin(), values.rend())) {
    std::reverse(values.begin(), values.end());
    return;
  }
  assert(n <= std::numeric_limits<uint32_t>::max()); // 32-bit counts

  // Keys overwrite the values in place and passes alternate between that
  // array and one scratch array. Each worker thread keeps scratch for the
  // largest input it has sorted (a merge can sort nearly twice bufferLimit()
  // values), plus vector growth slack, outside request accounting.
  static thread_local std::vector<double> scratch;
  if (scratch.size() < n) scratch.resize(n);
  double* src = values.data();
  double* dst = scratch.data();
  constexpr uint64_t SIGN = 1ULL << 63;
  // Keys are not valid doubles: move them as bytes.
  auto load = [](const double* slot) {
    uint64_t key;
    std::memcpy(&key, slot, sizeof(key));
    return key;
  };
  uint32_t counts[8][256]{};
  for (size_t i = 0; i < n; i++) {
    uint64_t key = (uint64_t)sortableDoubleBits(std::bit_cast<int64_t>(values[i])) ^ SIGN;
    std::memcpy(src + i, &key, sizeof(key));
    for (int digit = 0; digit < 8; digit++) counts[digit][(key >> (8 * digit)) & 0xff]++;
  }
  const uint64_t firstKey = load(src);
  for (int digit = 0; digit < 8; digit++) {
    uint32_t* count = counts[digit];
    const int shift = 8 * digit;
    if (count[(firstKey >> shift) & 0xff] == n) continue;
    uint32_t sum = 0;
    for (int bucket = 0; bucket < 256; bucket++) {
      uint32_t c = count[bucket];
      count[bucket] = sum;
      sum += c;
    }
    for (size_t i = 0; i < n; i++) {
      uint64_t key = load(src + i);
      std::memcpy(dst + count[(key >> shift) & 0xff]++, &key, sizeof(key));
    }
    std::swap(src, dst);
  }
  // Decode into the caller's buffer from whichever array holds the last pass.
  for (size_t i = 0; i < n; i++) {
    values[i] = sortableInt64ToDouble((int64_t)(load(src + i) ^ SIGN));
  }
}

// Mergeable quantile sketch: Dunning's merging t-digest with the k1
// (arcsine) scale function.
//
// Values are buffered and folded into weighted centroids, sorted by mean,
// whose sizes shrink toward both tails: a centroid may span at most one unit
// of k(q) = compression / (2 pi) * asin(2q - 1). The digest therefore keeps
// at most about compression centroids, and its quantile error is smallest at
// the extremes. Error is rank error, bounded roughly by
// q(1 - q) * pi / compression per centroid before interpolation; at the
// default compression of 100 a median is typically within 0.2% of rank.
// The minimum and maximum are exact after finish().
//
// While fewer than bufferLimit() values have been added in total the digest
// holds them raw and answers exactly: quantile() interpolates linearly
// between the two closest ranks.
// Equal finite inputs have identical bits after normalizing signed zero.
// Sorting only raw doubles and stably merging fixed runs makes compression
// independent of the sort implementation.
class TDigest {
public:
  static constexpr double DEFAULT_COMPRESSION = 100.0;
  static constexpr double MIN_COMPRESSION = 20.0;
  static constexpr double MAX_COMPRESSION = 1000.0;

  struct Centroid {
    double mean;
    double weight;
  };

  double compression;
  std::pmr::vector<Centroid> centroids; // sorted by mean; empty while exact
  std::pmr::vector<double> buffer;      // raw values not yet folded in
  std::pmr::vector<Centroid> scratch;
  double centroidWeight = 0.0;
  // Every value outside these extrema is still in buffer. Both are exact after finish().
  double min = std::numeric_limits<double>::infinity();
  double max = -std::numeric_limits<double>::infinity();
  bool sortedBuffer = true;

  static size_t bufferLimitFor(double compression) {
    return (size_t)(5.0 * compression);
  }

  explicit TDigest(double compression = DEFAULT_COMPRESSION,
                   std::pmr::memory_resource* resource = std::pmr::get_default_resource())
      : compression(compression), centroids(resource), buffer(resource), scratch(resource) {
    assert(compression >= MIN_COMPRESSION && compression <= MAX_COMPRESSION);
  }

  size_t bufferLimit() const { return bufferLimitFor(compression); }

  // Raw values only: quantiles are exact.
  bool exact() const { return centroids.empty(); }

  double count() const { return centroidWeight + (double)buffer.size(); }

  bool empty() const { return count() == 0.0; }

  // Non-finite values are the caller's responsibility to drop. Forced inline
  // with the fold kept out of line: left to the inliner, feed loops end up
  // calling add() per value.
  LUXIR_INLINE void add(double x) {
    assert(std::isfinite(x));
    x += 0.0; // -0.0 becomes +0.0.
    buffer.push_back(x);
    sortedBuffer = false;
    if (buffer.size() >= bufferLimit()) compress({});
  }

  void merge(const TDigest& other) {
    if (other.empty()) return;
    if (empty()) {
      centroids.assign(other.centroids.begin(), other.centroids.end());
      buffer.assign(other.buffer.begin(), other.buffer.end());
      centroidWeight = other.centroidWeight;
      min = other.min;
      max = other.max;
      sortedBuffer = other.sortedBuffer;
      return;
    }
    min = std::min(min, other.min);
    max = std::max(max, other.max);
    if (other.exact()) {
      for (double x : other.buffer) {
        buffer.push_back(x);
        sortedBuffer = false;
        if (buffer.size() >= bufferLimit()) compress({});
      }
      return;
    }
    buffer.insert(buffer.end(), other.buffer.begin(), other.buffer.end());
    sortedBuffer = false;
    compress(other.centroids);
  }

  // Prepare for quantile(): fold pending values into the
  // centroids, or sort the raw values of an exact digest.
  void finish() {
    if (exact()) {
      sortBuffer();
    } else if (!buffer.empty()) {
      compress({});
    }
  }

  // q in [0, 1]. NaN when empty. Call finish() first.
  double quantile(double q) const {
    assert(q >= 0.0 && q <= 1.0);
    if (empty()) return std::numeric_limits<double>::quiet_NaN();
    if (q == 0.0) return min;
    if (q == 1.0) return max;
    if (exact()) {
      assert(sortedBuffer);
      double position = q * (double)(buffer.size() - 1);
      size_t lo = (size_t)std::floor(position);
      size_t hi = std::min(lo + 1, buffer.size() - 1);
      double fraction = position - (double)lo;
      return interpolate(buffer[lo], buffer[hi], fraction);
    }
    assert(buffer.empty());
    const auto& c = centroids;
    const size_t n = c.size();
    const double total = centroidWeight;
    if (n == 1) return c[0].mean;
    double index = q * total;
    if (index < 1.0) return min;
    // Half of the first centroid lies between min and its mean.
    if (c[0].weight > 1.0 && index < c[0].weight / 2.0) {
      return interpolate(min, c[0].mean,
          (index - 1.0) / (c[0].weight / 2.0 - 1.0));
    }
    if (index > total - 1.0) return max;
    if (c[n - 1].weight > 2.0 && total - index <= c[n - 1].weight / 2.0) {
      return interpolate(max, c[n - 1].mean,
          (total - index - 1.0) / (c[n - 1].weight / 2.0 - 1.0));
    }
    double weightSoFar = c[0].weight / 2.0;
    for (size_t i = 0; i + 1 < n; i++) {
      double dw = (c[i].weight + c[i + 1].weight) / 2.0;
      if (weightSoFar + dw > index) {
        // A singleton centroid is an exact sample: do not smear it.
        double leftUnit = 0.0;
        if (c[i].weight == 1.0) {
          if (index - weightSoFar < 0.5) return c[i].mean;
          leftUnit = 0.5;
        }
        double rightUnit = 0.0;
        if (c[i + 1].weight == 1.0) {
          if (weightSoFar + dw - index <= 0.5) return c[i + 1].mean;
          rightUnit = 0.5;
        }
        double z1 = index - weightSoFar - leftUnit;
        double z2 = weightSoFar + dw - index - rightUnit;
        return weightedAverage(c[i].mean, z2, c[i + 1].mean, z1);
      }
      weightSoFar += dw;
    }
    return interpolate(c[n - 1].mean, max,
                       (index - weightSoFar) / (c[n - 1].weight / 2.0));
  }

  // Folds centroids sorted by mean, with the buffered raw values, in one
  // pass: merging many digests at once without per-digest compression.
  void mergeSorted(std::span<const Centroid> sorted) { compress(sorted); }

private:
  void sortBuffer() {
    if (sortedBuffer) return;
    if (!buffer.empty()) {
      sortFiniteDoubles(buffer);
      min = std::min(min, buffer.front());
      max = std::max(max, buffer.back());
    }
    sortedBuffer = true;
  }

  static double interpolate(double a, double b, double fraction) {
    return std::lerp(a, b, std::clamp(fraction, 0.0, 1.0));
  }

  // (x1 * w1 + x2 * w2) / (w1 + w2), clamped to [x1, x2] against rounding.
  static double weightedAverage(double x1, double w1, double x2, double w2) {
    if (w1 + w2 <= 0.0) return interpolate(x1, x2, 0.5);
    return interpolate(x1, x2, w2 / (w1 + w2));
  }

  // Merge sorted runs in a fixed order: current centroids, extra, raw values.
  // Only raw doubles need sorting; equal values are bit-identical, so their
  // sort order cannot affect the fold.
  LUXIR_NOINLINE void compress(std::span<const Centroid> extra) {
    if (!extra.empty()) {
      scratch.clear();
      scratch.reserve(centroids.size() + extra.size());
      std::merge(centroids.begin(), centroids.end(), extra.begin(), extra.end(),
                 std::back_inserter(scratch),
                 [](const Centroid& a, const Centroid& b) { return a.mean < b.mean; });
      centroids.swap(scratch);
      for (const Centroid& centroid : extra) centroidWeight += centroid.weight;
    }
    sortBuffer();
    const double total = centroidWeight + (double)buffer.size();

    const double normalizer = compression / (2.0 * std::numbers::pi);
    auto weightLimit = [&](double weightSoFar) {
      double q = std::clamp(weightSoFar / total, 0.0, 1.0);
      double kNext = normalizer * std::asin(2.0 * q - 1.0) + 1.0;
      return kNext >= normalizer * std::numbers::pi / 2.0
          ? total : total * (std::sin(kNext / normalizer) + 1.0) / 2.0;
    };
    size_t i = 0, j = 0;
    auto nextCentroid = [&]() {
      if (i < centroids.size() && (j == buffer.size() || centroids[i].mean <= buffer[j])) {
        return centroids[i++];
      }
      return Centroid{buffer[j++], 1.0};
    };
    scratch.clear();
    scratch.reserve((size_t)compression);
    Centroid current = nextCentroid();
    double weightSoFar = 0.0;
    double limit = weightLimit(weightSoFar);
    while (i < centroids.size() || j < buffer.size()) {
      Centroid next = nextCentroid();
      double proposed = current.weight + next.weight;
      if (weightSoFar + proposed <= limit) {
        current.mean = interpolate(current.mean, next.mean, next.weight / proposed);
        current.weight = proposed;
      } else {
        weightSoFar += current.weight;
        limit = weightLimit(weightSoFar);
        scratch.push_back(current);
        current = next;
      }
    }
    scratch.push_back(current);
    centroids.swap(scratch);
    buffer.clear();
    centroidWeight = total;
  }
};

} // namespace luxir
