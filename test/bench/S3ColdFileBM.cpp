// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Measurement-only: one file read whole and cold through the range cache from S3, with the fault
// proxy adding LUXIR_BENCH_S3_DELAY_MS (30 by default) to every request. Needs the variables that
// tools/versitygw-test prints, and skips without them. Reports the range requests, the most of them
// in flight at once, and the waves those make.

#include "bench/luxir_bench.h"
#include "luxir/store/ReadScope.h"
#include "luxir/store/cache/CacheDirFactory.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/store/object/S3ObjectStore.h"
#include "luxir/util/Uuid.h"
#include "test/S3FaultProxy.h"

#include <atomic>
#include <cstdlib>
#include <thread>

namespace luxir::test {
namespace {

std::string env(const char* name) {
  auto value = std::getenv(name);
  return value ? value : "";
}

void BM_S3ColdFile(benchmark::State& state) {
  S3Options options;
  options.endpoint = env("LUXIR_TEST_S3_ENDPOINT");
  options.bucket = env("LUXIR_TEST_S3_BUCKET");
  if (auto region = env("AWS_REGION"); !region.empty()) options.region = region;
  options.pathStyle = true;
  if (!options.endpoint.starts_with("http://") || options.bucket.empty() || env("AWS_ACCESS_KEY_ID").empty()) {
    state.SkipWithMessage("needs an HTTP S3 fixture: see tools/versitygw-test");
    return;
  }
  auto delay = std::chrono::milliseconds(env("LUXIR_BENCH_S3_DELAY_MS").empty() ? 30 : std::stoi(env("LUXIR_BENCH_S3_DELAY_MS")));
  uint64_t bytes = (uint64_t)(unit_tests ? 4 : state.range(0)) << 20;
  auto prefix = "luxir-bench-" + newUuid() + '/';
  auto writer = std::make_shared<S3ObjectStore>(options);
  std::string data(bytes, 'x');
  writer->put(prefix + "column", std::as_bytes(std::span(data)), ObjectStore::Condition::createOnly());
  double requests = 0, peak = 0, waves = 0;
  for (auto _ : state) {
    state.PauseTiming();
    S3FaultProxy proxy(options.endpoint);
    auto via = options;
    via.endpoint = proxy.endpoint();
    auto store = std::make_shared<S3ObjectStore>(via);
    CacheDirFactory cache(std::make_unique<ObjectDirFactory>(store, "s3", "bench", prefix), bytes + (64 << 20));
    auto file = cache.directory(StorageRoot::AUTHORITATIVE, "")->openFile("column");
    auto opened = store->stats().requests;
    proxy.next(S3FaultProxy::DELAY, (bytes >> 20) + 64, delay);
    std::atomic<bool> reading = true;
    size_t most = 0;
    std::thread sampler([&] {
      while (reading.load()) {
        most = std::max(most, proxy.inFlight());
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    });
    state.ResumeTiming();
    {
      ReadScope scope(ReadRole::OPERATION, {});
      benchmark::DoNotOptimize(scope.pin(ReadPart::wholeFile(*file, PartKind::DOCS).whole()).data());
    }
    state.PauseTiming();
    reading = false;
    sampler.join();
    auto ranges = store->stats().requests - opened;
    requests += (double)ranges;
    peak += (double)most;
    waves += most ? (double)((ranges + most - 1) / most) : 0;
    state.ResumeTiming();
  }
  writer->remove(prefix + "column");
  auto runs = (double)state.iterations();
  state.counters["requests"] = requests / runs;
  state.counters["in_flight"] = peak / runs;
  state.counters["waves"] = waves / runs;
  state.counters["MB"] = (double)bytes / 1e6;
}
LUXIR_BENCHMARK(BM_S3ColdFile)->Arg(100)->Iterations(5)->Unit(benchmark::kMillisecond);

} // namespace
} // namespace luxir::test
