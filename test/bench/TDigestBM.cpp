// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <memory_resource>
#include <random>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/util/TDigest.h"

using namespace luxir;

namespace {

// Tracks the peak bytes all digests of one run hold at once.
class PeakResource final : public std::pmr::memory_resource {
public:
  size_t current = 0;
  size_t peak = 0;

private:
  void* do_allocate(size_t bytes, size_t alignment) override {
    current += bytes;
    peak = std::max(peak, current);
    return std::pmr::new_delete_resource()->allocate(bytes, alignment);
  }
  void do_deallocate(void* p, size_t bytes, size_t alignment) override {
    current -= bytes;
    std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
  }
  bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
    return this == &other;
  }
};

std::vector<double> digestInput(int64_t n, int kind) {
  std::mt19937_64 random(41);
  std::lognormal_distribution<double> lognormal(3.0, 1.0);
  std::vector<double> values((size_t)n);
  for (int64_t i = 0; i < n; i++) {
    values[(size_t)i] = kind == 0 ? lognormal(random) : kind == 1 ? (double)i : (double)(n - 1 - i);
  }
  return values;
}

// Feeds `values` into groups of `group` consecutive values, one digest per
// group alive at once, as a facet with that many values per bucket does.
void BM_TDigestAdd(benchmark::State& state, int kind, int64_t group) {
  int64_t n = unit_tests ? 20000 : 1000000;
  group = std::min(group, n);
  auto values = digestInput(n, kind);
  PeakResource resource;
  double sink = 0.0;
  for (auto _ : state) {
    std::pmr::vector<TDigest> digests(&resource);
    digests.reserve((size_t)(n / group));
    for (int64_t start = 0; start + group <= n; start += group) {
      auto& digest = digests.emplace_back(TDigest::DEFAULT_COMPRESSION, &resource);
      for (int64_t i = start; i < start + group; i++) digest.add(values[(size_t)i]);
    }
    for (auto& digest : digests) {
      digest.finish();
      sink += digest.quantile(0.99);
    }
  }
  benchmark::DoNotOptimize(sink);
  state.counters["peak_bytes"] = (double)resource.peak;
  state.SetItemsProcessed((int64_t)state.iterations() * n);
}

LUXIR_BENCHMARK_CAPTURE(BM_TDigestAdd, lognormal_1m, 0, 1000000);
LUXIR_BENCHMARK_CAPTURE(BM_TDigestAdd, ramp_1m, 1, 1000000);
LUXIR_BENCHMARK_CAPTURE(BM_TDigestAdd, ramp_down_1m, 2, 1000000);
LUXIR_BENCHMARK_CAPTURE(BM_TDigestAdd, lognormal_groups_10k, 0, 10000);
LUXIR_BENCHMARK_CAPTURE(BM_TDigestAdd, lognormal_groups_2k, 0, 2000);
LUXIR_BENCHMARK_CAPTURE(BM_TDigestAdd, lognormal_groups_20, 0, 20);

} // namespace
