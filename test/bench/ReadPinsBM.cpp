// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "bench/luxir_bench.h"
#include "test/BenchmarkReadIndex.h"

using namespace luxir;
using namespace luxir::test;

namespace {
// Each ask names a different chunk; repeated asks exercise the ledger's coverage lookup.
void BM_ReadPins(benchmark::State& state, bool request, bool releasing) {
  constexpr uint64_t chunk = 64 << 10;
  int count = (int)state.range(0);
  int repeats = (int)state.range(1);
  auto ram = std::make_shared<RAMDir>();
  std::string bytes((size_t)(count + 1) * chunk, 'x');
  ram->publishFile("f", std::as_bytes(std::span(bytes)),
                   Directory::PublishMode::CREATE_ONLY);
  cache::CacheOptions options;
  options.capacityBytes = 32 << 20;
  options.reclaimReserveBytes = 0;
  options.evict = false;
  auto core = std::make_shared<cache::RangeCache>(options);
  InputFile file(core, ram->openSource("f"), {});
  auto part = ReadPart::wholeFile(file, PartKind::DOCS);
  { ReadScope warm(ReadRole::OPERATION, {}); warm.pin(part.whole()); }
  std::vector<ReadRange> ranges;
  for (int i = 0; i < count; ++i) ranges.push_back(part.subrange(i * chunk, 1));
  for (auto _ : state) {
    std::optional<LocalReqHandle> req;
    std::optional<ReadScope> unaccounted;
    if (request) req.emplace(localReq(LuxirTest::luxirNode->getSearchEngine()));
    else unaccounted.emplace(ReadRole::REQUEST, nullptr);
    auto& scope = request ? (*req)->readScope : *unaccounted;
    BenchTimer timer(state, !releasing);
    for (int r = 0; r < repeats; ++r) for (auto range : ranges) {
      auto view = scope.pin(range);
      benchmark::DoNotOptimize(view.data());
    }
    if (releasing) timer.start(); else timer.stop();
    req.reset();
    unaccounted.reset();
    timer.stop();
  }
}
BENCHMARK_CAPTURE(BM_ReadPins, request, true, false)->ArgsProduct({{1, 5, 16, 64}, {1, 8}})->UseManualTime();
BENCHMARK_CAPTURE(BM_ReadPins, no_account, false, false)->ArgsProduct({{1, 5, 16, 64}, {1, 8}})->UseManualTime();
BENCHMARK_CAPTURE(BM_ReadPins, release_request, true, true)->Args({1, 1})->Args({5, 1})->Args({16, 1})->Args({64, 1})->UseManualTime();
} // namespace
