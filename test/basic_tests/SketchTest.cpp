// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "luxir/util/HyperLogLog.h"
#include "luxir/util/TDigest.h"

namespace {

using luxir::HyperLogLog;
using luxir::TDigest;

TEST(HyperLogLog, PrecisionFollowsThreshold) {
  EXPECT_EQ(12, HyperLogLog::precisionForThreshold(3000));
  EXPECT_EQ(4, HyperLogLog::precisionForThreshold(0));
  EXPECT_EQ(4, HyperLogLog::precisionForThreshold(5));
  EXPECT_EQ(16, HyperLogLog::precisionForThreshold(40000));
}

TEST(HyperLogLog, ExactBelowThreshold) {
  HyperLogLog sketch(1000);
  EXPECT_EQ(0, sketch.estimate());
  for (int round = 0; round < 3; round++) {
    for (uint64_t i = 0; i < 1000; i++) sketch.add(HyperLogLog::mix(i));
  }
  EXPECT_FALSE(sketch.dense());
  EXPECT_EQ(1000, sketch.estimate());
  sketch.add(HyperLogLog::mix(1000));
  EXPECT_TRUE(sketch.dense());
}

TEST(HyperLogLog, DenseErrorWithinBounds) {
  // p = 12: standard error 1.04 / 64 = 1.6%. Allow about four sigma.
  for (uint64_t distinct : {3500ULL, 20000ULL, 300000ULL, 2000000ULL}) {
    HyperLogLog sketch(3000);
    for (uint64_t i = 0; i < distinct; i++) {
      sketch.add(HyperLogLog::mix(i * 0x9E3779B97F4A7C15ULL + 7));
    }
    double error = std::fabs((double)sketch.estimate() - (double)distinct)
        / (double)distinct;
    EXPECT_LT(error, 0.065) << distinct;
  }
}

TEST(HyperLogLog, SmallRangeWithTinyThreshold) {
  // Threshold 0 is dense from the first value; the estimator must stay
  // accurate where linear counting would be used by plain HyperLogLog.
  HyperLogLog sketch(0);
  ASSERT_EQ(4, sketch.precision);
  for (uint64_t i = 0; i < 3; i++) sketch.add(HyperLogLog::mix(i));
  EXPECT_NEAR(3.0, (double)sketch.estimate(), 1.0);
}

TEST(HyperLogLog, MergeMatchesSingleSketch) {
  std::mt19937_64 rng(42);
  std::vector<uint64_t> hashes(50000);
  for (auto& hash : hashes) hash = HyperLogLog::mix(rng() % 30000);
  HyperLogLog whole(1000);
  for (uint64_t hash : hashes) whole.add(hash);

  // Mixed exact and dense parts in both merge directions.
  HyperLogLog small(1000);
  HyperLogLog big(1000);
  for (size_t i = 0; i < hashes.size(); i++) {
    (i % 100 == 0 ? small : big).add(hashes[i]);
  }
  ASSERT_FALSE(small.dense());
  ASSERT_TRUE(big.dense());
  HyperLogLog left = small;
  left.merge(big);
  HyperLogLog right = big;
  right.merge(small);
  EXPECT_EQ(whole.estimate(), left.estimate());
  EXPECT_EQ(whole.estimate(), right.estimate());
  EXPECT_EQ(whole.registers, left.registers);

  // Exact parts whose union crosses the threshold become dense.
  HyperLogLog a(1000);
  HyperLogLog b(1000);
  for (uint64_t i = 0; i < 800; i++) a.add(HyperLogLog::mix(i));
  for (uint64_t i = 400; i < 1200; i++) b.add(HyperLogLog::mix(i));
  a.merge(b);
  EXPECT_TRUE(a.dense());
  EXPECT_NEAR(1200.0, (double)a.estimate(), 1200 * 0.065);
}

// Largest distance between q and the rank interval x occupies in the data.
double rankError(const std::vector<double>& sorted, double x, double q) {
  auto lo = std::lower_bound(sorted.begin(), sorted.end(), x);
  auto hi = std::upper_bound(sorted.begin(), sorted.end(), x);
  double loRank = (double)(lo - sorted.begin()) / (double)sorted.size();
  double hiRank = (double)(hi - sorted.begin()) / (double)sorted.size();
  if (q < loRank) return loRank - q;
  if (q > hiRank) return q - hiRank;
  return 0.0;
}

TEST(TDigest, ExactForSmallInputs) {
  TDigest digest;
  for (int i = 100; i >= 1; i--) digest.add(i);
  digest.finish();
  ASSERT_TRUE(digest.exact());
  EXPECT_DOUBLE_EQ(1.0, digest.quantile(0.0));
  EXPECT_DOUBLE_EQ(50.5, digest.quantile(0.5));
  EXPECT_DOUBLE_EQ(95.05, digest.quantile(0.95));
  EXPECT_DOUBLE_EQ(100.0, digest.quantile(1.0));

  TDigest one;
  one.add(7.5);
  one.finish();
  EXPECT_DOUBLE_EQ(7.5, one.quantile(0.01));
  EXPECT_DOUBLE_EQ(7.5, one.quantile(0.99));

  TDigest none;
  none.finish();
  EXPECT_TRUE(std::isnan(none.quantile(0.5)));
}

void expectAccurate(TDigest& digest, std::vector<double> data,
                    const char* label) {
  std::sort(data.begin(), data.end());
  digest.finish();
  ASSERT_FALSE(digest.exact());
  EXPECT_LE(digest.centroids.size(), (size_t)digest.compression) << label;
  EXPECT_DOUBLE_EQ(data.front(), digest.quantile(0.0)) << label;
  EXPECT_DOUBLE_EQ(data.back(), digest.quantile(1.0)) << label;
  for (double q : {0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999}) {
    // Tolerance scales with the centroid size the k1 scale allows at q.
    double tolerance = 0.002 + 3.0 * std::sqrt(q * (1.0 - q)) / digest.compression;
    EXPECT_LE(rankError(data, digest.quantile(q), q), tolerance)
        << label << " q=" << q;
  }
}

TEST(TDigest, RankErrorOnRandomData) {
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> uniform(-1000.0, 1000.0);
  std::exponential_distribution<double> skewed(0.01);
  std::uniform_int_distribution<int> fewValues(0, 9);

  std::vector<double> data(200000);
  TDigest a;
  for (auto& x : data) {
    x = uniform(rng);
    a.add(x);
  }
  expectAccurate(a, data, "uniform");

  TDigest b;
  for (auto& x : data) {
    x = skewed(rng);
    b.add(x);
  }
  expectAccurate(b, data, "exponential");

  // Heavy ties: any value inside a run of equal values is a correct answer.
  TDigest c;
  for (auto& x : data) {
    x = fewValues(rng);
    c.add(x);
  }
  expectAccurate(c, data, "ties");
}

TEST(TDigest, MergedPartsKeepAccuracy) {
  std::mt19937_64 rng(11);
  std::lognormal_distribution<double> latency(3.0, 1.0);
  std::vector<double> data;
  TDigest merged;
  // Parts of very different sizes, some still exact when merged.
  for (int part = 0; part < 40; part++) {
    TDigest digest;
    int size = part % 4 == 0 ? 50 : 5000 + part * 100;
    for (int i = 0; i < size; i++) {
      double x = latency(rng);
      data.push_back(x);
      digest.add(x);
    }
    merged.merge(digest);
  }
  EXPECT_DOUBLE_EQ((double)data.size(), merged.count());
  expectAccurate(merged, data, "merged");
}

TEST(TDigest, ExactPartsMergeExactly) {
  TDigest a;
  TDigest b;
  for (int i = 1; i <= 50; i++) a.add(i);
  for (int i = 51; i <= 100; i++) b.add(i);
  a.merge(b);
  a.finish();
  ASSERT_TRUE(a.exact());
  EXPECT_DOUBLE_EQ(50.5, a.quantile(0.5));
  EXPECT_DOUBLE_EQ(1.0, a.min);
  EXPECT_DOUBLE_EQ(100.0, a.max);
}

TEST(TDigest, SingletonCentroidsAndTailBoundaries) {
  TDigest digest;
  digest.centroids = {{0.0, 1.0}, {1.5, 2.0}};
  digest.centroidWeight = 3;
  digest.min = 0;
  digest.max = 2;
  EXPECT_DOUBLE_EQ(0, digest.quantile(0));
  EXPECT_DOUBLE_EQ(1.5, digest.quantile(2.0 / 3.0));
  EXPECT_DOUBLE_EQ(2, digest.quantile(1));
  digest.centroids = {{7.0, 3.0}};
  digest.min = 3;
  digest.max = 9;
  EXPECT_DOUBLE_EQ(7, digest.quantile(0.5));
  EXPECT_DOUBLE_EQ(3, digest.quantile(0));
  EXPECT_DOUBLE_EQ(9, digest.quantile(1));
  digest.centroids = {{0, 10}, {1, 1}, {2, 10}};
  digest.centroidWeight = 21;
  digest.min = 0;
  digest.max = 2;
  for (double rank : {10.0, 10.5, 11.0}) {
    EXPECT_DOUBLE_EQ(1, digest.quantile(rank / 21));
  }
}

TEST(TDigest, CentroidMergesKeepStableTieOrder) {
  TDigest a(1000), b(1000);
  a.centroids = {{0,1}, {1,2}, {1,7}, {2,1}};
  b.centroids = {{0,2}, {1,3}, {1,1}, {2,2}};
  a.centroidWeight = 11;
  b.centroidWeight = 8;
  for (TDigest* digest : {&a, &b}) {
    digest->min = 0;
    digest->max = 2;
    digest->add(1);
  }
  a.merge(b);
  a.finish();
  EXPECT_DOUBLE_EQ(21, a.count());
  // High compression leaves each centroid separate, exposing the tie order.
  std::vector<TDigest::Centroid> expected{
      {0,1}, {0,2}, {1,2}, {1,7}, {1,3}, {1,1}, {1,1}, {1,1}, {2,1}, {2,2}};
  ASSERT_EQ(expected.size(), a.centroids.size());
  for (size_t i = 0; i < a.centroids.size(); i++) {
    EXPECT_DOUBLE_EQ(expected[i].mean, a.centroids[i].mean);
    EXPECT_DOUBLE_EQ(expected[i].weight, a.centroids[i].weight);
  }
}

TEST(TDigest, MixedSignedZerosHaveIdenticalQuantiles) {
  for (int count : {4, 1000}) {
    TDigest a(20), b(20);
    for (int i = 0; i < count; i++) {
      double x = i % 2 == 0 ? -0.0 : 0.0;
      a.add(x);
      b.add(-x);
    }
    a.finish();
    b.finish();
    for (double q : {0.0, 0.25, 0.5, 0.99, 1.0}) {
      EXPECT_EQ(uint64_t{0}, std::bit_cast<uint64_t>(a.quantile(q)));
      EXPECT_EQ(uint64_t{0}, std::bit_cast<uint64_t>(b.quantile(q)));
    }
  }
}

TEST(TDigest, FiniteExtremesDoNotOverflowInterpolation) {
  double extreme = std::numeric_limits<double>::max();
  TDigest raw;
  raw.add(-extreme);
  raw.add(extreme);
  raw.finish();
  EXPECT_DOUBLE_EQ(0, raw.quantile(0.5));
  EXPECT_DOUBLE_EQ(-extreme, raw.quantile(0));
  EXPECT_DOUBLE_EQ(extreme, raw.quantile(1));
  TDigest compressed(20);
  for (int i = 0; i < 1000; i++) compressed.add(i % 2 == 0 ? -extreme : extreme);
  compressed.finish();
  double previous = -extreme;
  for (int i = 0; i <= 1000; i++) {
    double x = compressed.quantile((double)i / 1000);
    EXPECT_TRUE(std::isfinite(x));
    EXPECT_GE(x, previous);
    previous = x;
  }
  EXPECT_DOUBLE_EQ(-extreme, compressed.quantile(0));
  EXPECT_DOUBLE_EQ(extreme, compressed.quantile(1));
}

TEST(TDigest, RadixSortMatchesStdSort) {
  const struct {
    const char* name;
    double (*value)(size_t i, uint64_t bits);
  } inputs[] = {
      {"mixed signs", [](size_t, uint64_t bits) {
        double x = std::bit_cast<double>(bits);
        return std::isfinite(x) ? x + 0.0 : 0.0;
      }},
      {"one varying byte", [](size_t, uint64_t bits) {
        return std::bit_cast<double>(0x3ff0000000000000ULL | ((bits & 0xff) << 24));
      }},
      {"integers", [](size_t, uint64_t bits) { return (double)(bits % 31) - 15.0; }},
      {"negative", [](size_t, uint64_t bits) { return -1.0 / (double)(1 + bits % 1024); }},
      {"ascending", [](size_t i, uint64_t) { return (double)i; }},
      {"descending", [](size_t i, uint64_t) { return -(double)(i + 1); }},
  };
  std::mt19937_64 rng(3);
  const size_t cutoff = luxir::TDIGEST_MIN_RADIX;
  for (size_t n : {cutoff - 1, cutoff, cutoff + 1, size_t{5000}}) {
    for (const auto& input : inputs) {
      std::vector<double> values(n);
      for (size_t i = 0; i < n; i++) values[i] = input.value(i, rng());
      auto expected = values;
      std::sort(expected.begin(), expected.end());
      luxir::sortFiniteDoubles(values);
      EXPECT_EQ(0, std::memcmp(expected.data(), values.data(), n * sizeof(double)))
          << input.name << " n=" << n;
    }
  }
}

TEST(TDigest, ExactWindowEndsAt500) {
  TDigest digest;
  for (int i = 0; i < 499; i++) digest.add(i);
  EXPECT_TRUE(digest.exact());
  digest.add(499);
  EXPECT_FALSE(digest.exact());
}

TEST(TDigest, MergeCombinesCachedAndPendingExtrema) {
  for (int prefix : {2, 500}) {
    std::vector<double> raw(prefix);
    std::iota(raw.begin(), raw.end(), 0.0);
    // With a compressed source the maximum is already folded in and the
    // minimum is still pending.
    raw[1] = 2000.0;
    raw.insert(raw.end(), {1000.0, -10.0});
    TDigest source;
    for (double x : raw) source.add(x);
    ASSERT_EQ(prefix < 500, source.exact());
    auto expected = std::ranges::minmax(raw);
    for (bool emptyTarget : {true, false}) {
      TDigest target;
      if (!emptyTarget) target.add(raw.front());
      target.merge(source);
      target.finish();
      EXPECT_EQ(expected.min, target.quantile(0));
      EXPECT_EQ(expected.max, target.quantile(1));
    }
  }
}

TEST(TDigest, ExactExtremaAfterAppendAndRepeatedFinish) {
  TDigest digest;
  std::vector<double> raw{3.0, -2.0};
  for (double x : raw) digest.add(x);
  digest.finish();
  raw.push_back(8.0);
  digest.add(raw.back());
  auto expected = std::ranges::minmax(raw);
  for (int i = 0; i < 2; i++) {
    digest.finish();
    EXPECT_EQ(expected.min, digest.quantile(0));
    EXPECT_EQ(expected.max, digest.quantile(1));
  }
}

} // namespace
