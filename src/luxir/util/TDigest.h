// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <numbers>
#include <span>
#include <vector>

namespace luxir {

// Sorts finite doubles without -0.0 ascending: the same sequence std::sort
// gives, since equal values have identical bits. An LSD radix sort over the
// order-preserving bit patterns, 8-bit digits, skipping digits that are
// equal across all values; about 3x cheaper than std::sort on random data.
inline void sortFiniteDoubles(std::span<double> values) {
  const size_t n = values.size();
  if (n < 256) {
    std::sort(values.begin(), values.end());
    return;
  }
  if (std::is_sorted(values.begin(), values.end())) return;
  constexpr uint64_t SIGN = 1ULL << 63;
  // Bounded by the largest buffer a digest compresses: not per state.
  static thread_local std::vector<uint64_t> keys;
  if (keys.size() < 2 * n) keys.resize(2 * n);
  uint64_t* src = keys.data();
  uint64_t* dst = keys.data() + n;
  uint32_t counts[8][256];
  std::memset(counts, 0, sizeof(counts));
  for (size_t i = 0; i < n; i++) {
    uint64_t bits = std::bit_cast<uint64_t>(values[i]);
    uint64_t key = bits ^ ((uint64_t)((int64_t)bits >> 63) | SIGN);
    src[i] = key;
    for (int digit = 0; digit < 8; digit++) counts[digit][(key >> (8 * digit)) & 0xff]++;
  }
  for (int digit = 0; digit < 8; digit++) {
    uint32_t* count = counts[digit];
    const int shift = 8 * digit;
    if (count[(src[0] >> shift) & 0xff] == n) continue;
    uint32_t sum = 0;
    for (int bucket = 0; bucket < 256; bucket++) {
      uint32_t c = count[bucket];
      count[bucket] = sum;
      sum += c;
    }
    for (size_t i = 0; i < n; i++) {
      uint64_t key = src[i];
      dst[count[(key >> shift) & 0xff]++] = key;
    }
    std::swap(src, dst);
  }
  for (size_t i = 0; i < n; i++) {
    uint64_t key = src[i];
    values[i] = std::bit_cast<double>(key ^ ((uint64_t)((int64_t)~key >> 63) | SIGN));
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
// min and max are tracked exactly.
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

  // Non-finite values are the caller's responsibility to drop.
  void add(double x) {
    assert(std::isfinite(x));
    x += 0.0; // -0.0 becomes +0.0.
    min = std::min(min, x);
    max = std::max(max, x);
    buffer.push_back(x);
    sortedBuffer = false;
    if (buffer.size() >= bufferLimit()) compress({});
  }

  // Same digest as add() per value. Non-finite values are the caller's
  // responsibility to drop.
  void addBatch(std::span<const double> values) {
    if (values.empty()) return;
    sortedBuffer = false;
    for (;;) {
      size_t limit = bufferLimit();
      if (buffer.size() >= limit) {
        compress({});
        sortedBuffer = false;
        continue;
      }
      if (values.empty()) return;
      size_t take = std::min(values.size(), limit - buffer.size());
      size_t start = buffer.size();
      if (start + take > buffer.capacity()) {
        // Double like push_back, so capacity does not depend on batching.
        size_t grown = std::max<size_t>(1, buffer.capacity());
        while (grown < start + take) grown *= 2;
        buffer.reserve(grown);
      }
      buffer.resize(start + take);
      double* out = buffer.data() + start;
      double lo = min;
      double hi = max;
      for (size_t i = 0; i < take; i++) {
        double x = values[i] + 0.0; // -0.0 becomes +0.0.
        assert(std::isfinite(x));
        lo = x < lo ? x : lo;
        hi = x > hi ? x : hi;
        out[i] = x;
      }
      min = lo;
      max = hi;
      values = values.subspan(take);
    }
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
      if (!sortedBuffer) sortFiniteDoubles(buffer);
      sortedBuffer = true;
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

private:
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
  void compress(std::span<const Centroid> extra) {
    if (!extra.empty()) {
      scratch.clear();
      scratch.reserve(centroids.size() + extra.size());
      std::merge(centroids.begin(), centroids.end(), extra.begin(), extra.end(),
                 std::back_inserter(scratch),
                 [](const Centroid& a, const Centroid& b) { return a.mean < b.mean; });
      centroids.swap(scratch);
      for (const Centroid& centroid : extra) centroidWeight += centroid.weight;
    }
    if (!sortedBuffer) sortFiniteDoubles(buffer);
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
    sortedBuffer = true;
    centroidWeight = total;
  }
};

} // namespace luxir
