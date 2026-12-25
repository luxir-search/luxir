// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "luxir/util/AtomicMerger.h"
#include "luxir/util/RadixDistinctSet.h"

#include <memory>

#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#include <boost/unordered/unordered_flat_set.hpp>

using namespace luxir;

// Exact distinct count of int64 keys by W workers, each reading a slice of
// the rows. Compares how the partial key sets are combined:
//   pairwise:  one set per worker, unioned two at a time through AtomicMerger
//              (the larger absorbs the smaller), then size().
//   partition: each worker splits its set into P sub-sets by hash bits; after
//              all workers finish, P tasks union partition p across workers.
//   buffered:  each worker appends keys into P buffers (deduplicated by a
//              small per-partition set only when the buffer gets large);
//              P tasks build one presized set per partition.
// Keys: n rows over d distinct values, shuffled across workers.
namespace {

uint64_t mix(uint64_t x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
  return x ^ (x >> 33);
}

using Set = boost::unordered_flat_set<int64_t>;

struct PairwiseData : MergeableData {
  Set keys;
  static PairwiseData* merge(PairwiseData* a, PairwiseData* b) {
    if (a->keys.size() < b->keys.size()) std::swap(a, b);
    a->keys.insert(b->keys.begin(), b->keys.end());
    return a;
  }
};

std::vector<int64_t> makeRows(int64_t n, int64_t d) {
  std::vector<int64_t> rows((size_t)n);
  for (int64_t i = 0; i < n; i++) rows[(size_t)i] = (int64_t)mix(mix((uint64_t)i) % (uint64_t)d + 1);
  return rows;
}

template <typename Body>
void forWorkers(int32_t workers, Body&& body) {
  oneapi::tbb::parallel_for(0, workers, 1, [&](int32_t w) { body(w); }, oneapi::tbb::simple_partitioner());
}

size_t peakBytes = 0;

int64_t pairwise(std::span<const int64_t> rows, int32_t workers) {
  AtomicMerger<PairwiseData> merger;
  std::atomic<size_t> bytes = 0;
  forWorkers(workers, [&](int32_t w) {
    auto* data = merger.obtain();
    size_t begin = rows.size() * (size_t)w / (size_t)workers, end = rows.size() * (size_t)(w + 1) / (size_t)workers;
    for (size_t i = begin; i < end; i++) data->keys.insert(rows[i]);
    bytes += data->keys.bucket_count() * 9;
    merger.release(data);
  });
  auto* result = merger.obtain();
  peakBytes = std::max(bytes.load(), result->keys.bucket_count() * 9);
  int64_t count = (int64_t)result->keys.size();
  delete result;
  return count;
}

int64_t partitioned(std::span<const int64_t> rows, int32_t workers, int32_t bits) {
  size_t parts = (size_t)1 << bits;
  std::vector<std::vector<Set>> local((size_t)workers, std::vector<Set>(parts));
  std::atomic<size_t> bytes = 0;
  forWorkers(workers, [&](int32_t w) {
    auto& sets = local[(size_t)w];
    size_t begin = rows.size() * (size_t)w / (size_t)workers, end = rows.size() * (size_t)(w + 1) / (size_t)workers;
    for (size_t i = begin; i < end; i++) sets[mix((uint64_t)rows[i]) >> (64 - bits)].insert(rows[i]);
    size_t b = 0;
    for (auto& s : sets) b += s.bucket_count() * 9;
    bytes += b;
  });
  peakBytes = bytes.load();
  std::atomic<int64_t> total = 0;
  oneapi::tbb::parallel_for(size_t(0), parts, [&](size_t p) {
    size_t largest = 0;
    for (size_t w = 1; w < (size_t)workers; w++) if (local[w][p].size() > local[largest][p].size()) largest = w;
    auto& into = local[largest][p];
    for (size_t w = 0; w < (size_t)workers; w++) if (w != largest) {
      into.insert(local[w][p].begin(), local[w][p].end());
      Set().swap(local[w][p]);
    }
    total += (int64_t)into.size();
  });
  return total.load();
}

// Buffers flush through a local dedup set once they pass `flush` keys, so
// repeated keys do not grow the buffers without bound.
int64_t buffered(std::span<const int64_t> rows, int32_t workers, int32_t bits, size_t flush) {
  size_t parts = (size_t)1 << bits;
  std::vector<std::vector<std::vector<int64_t>>> buffers((size_t)workers,
      std::vector<std::vector<int64_t>>(parts));
  std::atomic<size_t> bytes = 0;
  forWorkers(workers, [&](int32_t w) {
    auto& own = buffers[(size_t)w];
    Set dedup;
    size_t begin = rows.size() * (size_t)w / (size_t)workers, end = rows.size() * (size_t)(w + 1) / (size_t)workers;
    for (size_t i = begin; i < end; i++) {
      auto& buffer = own[mix((uint64_t)rows[i]) >> (64 - bits)];
      buffer.push_back(rows[i]);
      if (buffer.size() >= flush && (buffer.size() & (buffer.size() - 1)) == 0) {
        dedup.clear();
        dedup.insert(buffer.begin(), buffer.end());
        // Keep the buffer if dedup saves little; the next check is at 2x.
        if (dedup.size() * 2 < buffer.size()) buffer.assign(dedup.begin(), dedup.end());
      }
    }
    size_t b = 0;
    for (auto& v : own) b += v.capacity() * 8;
    bytes += b;
  });
  peakBytes = bytes.load();
  std::atomic<int64_t> total = 0;
  oneapi::tbb::parallel_for(size_t(0), parts, [&](size_t p) {
    size_t n = 0;
    for (auto& own : buffers) n += own[p].size();
    Set set;
    set.reserve(n);
    for (auto& own : buffers) {
      set.insert(own[p].begin(), own[p].end());
      std::vector<int64_t>().swap(own[p]);
    }
    total += (int64_t)set.size();
  });
  return total.load();
}

void BM_DistinctMerge(benchmark::State& state, int32_t strategy) {
  int64_t n = unit_tests ? 20'000 : 32'000'000;
  int64_t d = unit_tests ? n / 4 : state.range(0);
  int32_t workers = (int32_t)state.range(1);
  int32_t bits = (int32_t)state.range(2);
  auto rows = makeRows(n, d);
  oneapi::tbb::task_arena arena(workers);
  int64_t expected = -1;
  for (auto _ : state) {
    int64_t count = arena.execute([&] {
      switch (strategy) {
        case 0: return pairwise(rows, workers);
        case 1: return partitioned(rows, workers, bits);
        default: return buffered(rows, workers, bits, 4096);
      }
    });
    if (expected < 0) expected = count;
    if (count != expected) state.SkipWithError("count changed");
    benchmark::DoNotOptimize(count);
  }
  state.counters["distinct"] = (double)expected;
  state.counters["peak_partial_mb"] = (double)peakBytes / 1e6;
  state.SetItemsProcessed(state.iterations() * n);
}

void distinctMergeArgs(benchmark::Benchmark* b, bool partitionedArgs) {
  for (int64_t d : {32'000'000LL, 2'000'000LL, 250'000LL}) for (int64_t w : {1, 4, 8, 16}) {
    if (!partitionedArgs) b->Args({d, w, 0});
    else for (int64_t bits : {4, 6, 8, 10}) b->Args({d, w, bits});
  }
}

// RadixDistinctSet union of W worker states, merged one at a time into the
// largest as AtomicMerger does. overlap=1: every worker saw every key (the
// same groups in every segment); overlap=0: the keys are split across the
// workers. entries is what the union holds before its distinct pass.
void BM_RadixDistinctUnion(benchmark::State& state) {
  int64_t distinct = unit_tests ? 20'000 : state.range(0);
  int32_t workers = (int32_t)state.range(1);
  bool overlap = state.range(2) != 0;
  size_t savedSpill = radixDistinctSpillForTests;
  if (unit_tests) radixDistinctSpillForTests = 4096;
  size_t entries = 0;
  size_t found = 0;
  for (auto _ : state) {
    state.PauseTiming();
    std::vector<std::unique_ptr<RadixDistinctSet<int64_t>>> states;
    for (int32_t w = 0; w < workers; w++) {
      auto& set = *states.emplace_back(std::make_unique<RadixDistinctSet<int64_t>>());
      int64_t begin = overlap ? 0 : distinct * w / workers;
      int64_t end = overlap ? distinct : distinct * (w + 1) / workers;
      for (int64_t i = begin; i < end; i++) set.insert((int64_t)mix((uint64_t)i + 1));
    }
    state.ResumeTiming();
    for (int32_t w = 1; w < workers; w++) {
      states[0]->merge(*states[(size_t)w]);
      states[(size_t)w].reset();
    }
    entries = states[0]->entries();
    found = states[0]->distinctCount();
    benchmark::DoNotOptimize(found);
  }
  radixDistinctSpillForTests = savedSpill;
  state.counters["entries"] = (double)entries;
  state.counters["distinct"] = (double)found;
}

} // namespace

TUNING_BENCHMARK(BM_RadixDistinctUnion)->Args({1'000'000, 16, 1})->Args({1'000'000, 16, 0})
    ->Args({1'000'000, 32, 1})->UseRealTime()->Unit(benchmark::kMillisecond);
TUNING_BENCHMARK_CAPTURE(BM_DistinctMerge, pairwise, 0)
    ->Apply([](auto* b) { distinctMergeArgs(b, false); })->UseRealTime()->Unit(benchmark::kMillisecond);
TUNING_BENCHMARK_CAPTURE(BM_DistinctMerge, partitioned, 1)
    ->Apply([](auto* b) { distinctMergeArgs(b, true); })->UseRealTime()->Unit(benchmark::kMillisecond);
TUNING_BENCHMARK_CAPTURE(BM_DistinctMerge, buffered, 2)
    ->Apply([](auto* b) { distinctMergeArgs(b, true); })->UseRealTime()->Unit(benchmark::kMillisecond);
