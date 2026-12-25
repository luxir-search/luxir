// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "bench/ThreadPerf.h"

#ifdef __linux__
#include <array>
#include <latch>
#include <thread>

#include "luxir/codec/LinearPack.h"
#include "luxir/search/SearchEngine.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/cache/CachedInputFile.h"
#include "test/CacheTestUtils.h"
#include "test/LocalReq.h"

namespace luxir {
namespace {
const uint64_t chunk = test::minCacheChunk();
constexpr uint32_t maxThreads = 32;
constexpr uint32_t chunksPerLine = 64;

using test::PerfCounts;

enum class Placement { SAME, SIBLINGS, DISJOINT };
enum class Protection { RECORDED, ITEM, DIRECT };

template <Protection protection>
void BM_ResidentRead(benchmark::State& state, Placement placement, bool withReclaimer) {
  uint32_t readers = (uint32_t)state.range(0);
  const uint64_t bytes = (maxThreads * chunksPerLine + 1) * chunk;
  auto data = std::make_shared<char[]>(bytes);
  auto source = std::make_shared<RAMReadSource>(data, bytes, ReadIdentity{"bench", "resident", "file", "1"});
  cache::CacheOptions options;
  options.headroom = false;
  options.chunkBytes = chunk;
  options.reclaimReserveBytes = 0;
  auto core = std::make_shared<cache::RangeCache>(options);
  CachedInputFile file(core, source, {});
  auto directBytes = RAMInputFile::allocate(bytes);
  *directBytes.get() = data[0];
  RAMInputFile direct(std::move(directBytes), bytes);
  auto part = ReadPart::wholeFile(protection == Protection::DIRECT ? (InputFile&)direct : (InputFile&)file, PartKind::STORED);
  ReadScope warm(ReadRole::OPERATION, {});
  // The pass can retire measured chunks, and its scan keeps them. The last chunk
  // is unpinned so the reclaimer also has data it can discard and refill.
  warm.pin(part.subrange(0, bytes - chunk - kReadViewSlack));
  auto warmReclaimRange = part.subrange(bytes - chunk, 1);
  uint64_t work = (uint64_t)state.max_iterations;
  struct alignas(64) Result {
    PerfCounts::Sample perf;
    uint64_t declines = 0;
  };
  std::array<Result, maxThreads> results{};
  std::latch start(readers + (uint32_t)withReclaimer + 1);
  std::atomic<bool> done = false;
  std::thread reclaimer;
  if (withReclaimer) {
    reclaimer = std::thread([&] {
      start.arrive_and_wait();
      while (!done.load(std::memory_order_relaxed)) {
        core->reclaim(chunk, true);
        ReadScope refill(ReadRole::OPERATION, {});
        refill.pin(warmReclaimRange);
      }
    });
  }
  std::vector<std::thread> workers;
  for (uint32_t t = 0; t < readers; ++t) {
    workers.emplace_back([&, t] {
      uint32_t lane = placement == Placement::SAME ? 0 : placement == Placement::SIBLINGS ? t % 8 : t * chunksPerLine;
      auto range = part.subrange(lane * chunk, 1);
      auto consume = [](ReadView view) {
        char byte = view[0];
        benchmark::DoNotOptimize(byte);
      };
      auto request = test::localReq(LuxirTest::luxirNode->getSearchEngine());
      request->setReadPinLimit(0);
      ReadScopeAccess pins(request->readScope);
      if constexpr (protection != Protection::DIRECT) pins.owner(file);
      PerfCounts counters;
      uint64_t missed = 0;
      auto run = [&](auto&& attempt) {
        start.arrive_and_wait();
        bool counted = counters.start();
        for (uint64_t i = 0; i < work; ++i) {
          if (!attempt()) ++missed;
        }
        if (counted) results[t].perf = counters.stop();
      };
      if constexpr (protection == Protection::RECORDED) {
        run([&] {
          auto temporary = request->makeReadScope();
          if (auto view = temporary.tryPin(range)) {
            consume(*view);
            return true;
          }
          return false;
        });
      } else if constexpr (protection == Protection::ITEM) {
        ReadScopeAccess::ItemRead read(pins, file, 1);
        run([&] {
          auto* data = read.tryBindScratch(part, range.extent().offset(), 1);
          if (!data) return false;
          consume(ReadView(data, 1));
          return true;
        });
      } else if constexpr (protection == Protection::DIRECT) {
        auto view = warm.pin(range);
        consume(view);
        run([&] {
          consume(view);
          return true;
        });
      }
      results[t].declines = missed;
    });
  }
  auto started = std::chrono::steady_clock::now();
  start.arrive_and_wait();
  for (auto& worker : workers) worker.join();
  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  done.store(true, std::memory_order_relaxed);
  if (reclaimer.joinable()) reclaimer.join();

  double cycles = 0, instructions = 0;
  uint64_t declines = 0;
  for (uint32_t t = 0; t < readers; ++t) {
    const auto& r = results[t];
    if (!r.perf.running) {
      state.SkipWithError("per-thread hardware counters unavailable");
      return;
    }
    cycles += r.perf.cycles * r.perf.scale();
    instructions += r.perf.instructions * r.perf.scale();
    declines += r.declines;
  }
  for (auto _ : state) state.SetIterationTime(seconds / work);
  uint64_t attempts = work * readers;
  uint64_t successes = attempts - declines;
  if (!successes) {
    state.SkipWithError("every bind declined");
    return;
  }
  state.counters["cycles"] = cycles / successes;
  state.counters["instructions"] = instructions / successes;
  state.counters["decline_pct"] = 100.0 * declines / attempts;
  state.counters["passes"] = core->stats().passes;
}

#define RESIDENT_CELL(arm, mode, placement, reclaim) \
  BENCHMARK_CAPTURE(BM_ResidentRead<Protection::arm>, mode, Placement::placement, reclaim) \
      ->Name("Tuning/BM_ResidentRead/" #arm "/" #mode)->Arg(1)->Arg(8)->Arg(32)->UseManualTime()->Iterations(50'000)

RESIDENT_CELL(RECORDED, same, SAME, false);
RESIDENT_CELL(RECORDED, siblings, SIBLINGS, false);
RESIDENT_CELL(RECORDED, disjoint, DISJOINT, false);
RESIDENT_CELL(RECORDED, same_reclaim, SAME, true);
RESIDENT_CELL(RECORDED, siblings_reclaim, SIBLINGS, true);
RESIDENT_CELL(RECORDED, disjoint_reclaim, DISJOINT, true);
RESIDENT_CELL(ITEM, same, SAME, false);
RESIDENT_CELL(ITEM, disjoint, DISJOINT, false);
#undef RESIDENT_CELL

BENCHMARK_CAPTURE(BM_ResidentRead<Protection::DIRECT>, direct, Placement::SAME, false)
    ->Name("Tuning/BM_ResidentRead/DIRECT/one")->Arg(1)->UseManualTime()->Iterations(50'000);

template<bool Bind, bool Disjoint>
void BM_OrdinalScalarBind(benchmark::State& state) {
  const uint64_t bytes = 4 * chunk;
  constexpr uint32_t width = 12;
  auto data = std::make_shared<char[]>(bytes);
  auto source = std::make_shared<RAMReadSource>(data, bytes, ReadIdentity{"bench", "ordinal-bind", "file", "1"});
  cache::CacheOptions options;
  const char* headroom = std::getenv("LUXIR_BENCH_HEADROOM");
  options.headroom = !headroom || std::string_view(headroom) != "0";
  options.chunkBytes = chunk;
  options.reclaimReserveBytes = 0;
  auto cache = std::make_shared<cache::RangeCache>(options);
  CachedInputFile file(cache, source, {});
  auto part = ReadPart::wholeFile(file, PartKind::COLUMN);
  {
    ReadScope warm(ReadRole::OPERATION, {});
    warm.pin(part.whole());
  }
  auto req = test::localReq(LuxirTest::luxirNode->getSearchEngine());
  ReadScopeAccess pins(req->readScope);
  ReadScopeAccess::ItemRead item(pins, file, 1);
  uint32_t doc = 0;
  uint64_t base = 0;
  bool ok = true;
  PerfCounts counts;
  bool active = counts.start();
  for (auto _ : state) {
    uint64_t bit = (uint64_t)doc * width;
    uint64_t start = base + (bit >> 3);
    uint32_t shift = (uint32_t)bit & 7;
    const char* view;
    if constexpr (Bind) {
      view = item.tryBindScratch(part, start, (shift + width + 7) >> 3);
      if (!view) { ok = false; break; }
    } else {
      view = data.get() + start;
    }
    benchmark::DoNotOptimize(LinearPack::select64AtBit(view, shift, LinearPack::mask32(width)));
    // Stay inside a chunk in the same arm, or alternate two disjoint chunks.
    doc = (doc + 33) & 2047;
    if constexpr (Disjoint) base ^= 2 * chunk;
  }
  auto sample = active ? counts.stop() : PerfCounts::Sample{};
  if (!ok || !sample.running) {
    state.SkipWithError(ok ? "hardware counters unavailable" : "warm ordinal bind declined");
    return;
  }
  state.counters["instructions/window"] = sample.instructions * sample.scale() / state.iterations();
}

BENCHMARK(BM_OrdinalScalarBind<false, false>)->Name("Tuning/BM_OrdinalScalarBind/direct_same")->Iterations(200'000);
BENCHMARK(BM_OrdinalScalarBind<true, false>)->Name("Tuning/BM_OrdinalScalarBind/item_same")->Iterations(200'000);
BENCHMARK(BM_OrdinalScalarBind<false, true>)->Name("Tuning/BM_OrdinalScalarBind/direct_disjoint")->Iterations(200'000);
BENCHMARK(BM_OrdinalScalarBind<true, true>)->Name("Tuning/BM_OrdinalScalarBind/item_disjoint")->Iterations(200'000);

} // namespace
} // namespace luxir
#endif
