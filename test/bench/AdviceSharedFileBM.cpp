// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// A required read of file X while another request's advice on X fills X's per-file concurrency with
// ops still queued in the source's pool. One delayed source (25 ms, 4 workers, class-ordered
// ReadIOPool) serves every file, as BM_LateColdRead.
//
// Request A advises 4 chunks of each of `files` other files, then (arms absent and overlap) 4 chunks
// of X. Request B then requires 1 byte of X: an absent chunk (absent) or a chunk A's advice is loading
// (overlap). In arm control A does not advise X. load:1 adds a third request that requires 4 chunks of
// each of 20 more files, so required work competes with the advice. Counter small_ms is B's latency.

#include "bench/luxir_bench.h"
#include "luxir/store/CacheRound.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/cache/RangeCache.h"
#include "test/ReadSources.h"

#include <cstring>
#include <stdexcept>
#include <thread>

namespace luxir::test {
namespace {

// A window of one RAM image behind one DelayingReadSource, so the 4 workers and their order of
// service apply across files.
class WindowFile final : public ReadSource {
  std::shared_ptr<DelayingReadSource> delayed;
  uint64_t base, bytes;
  ReadIdentity id;
public:
  WindowFile(std::shared_ptr<DelayingReadSource> delayed, uint64_t base, uint64_t bytes, std::string name)
      : delayed(std::move(delayed)), base(base), bytes(bytes), id{"bench", "advice", std::move(name), ""} {}
  uint64_t size() const override { return bytes; }
  const ReadIdentity& identity() const override { return id; }
  Shape shape() const override { return {0, 0, 4}; }  // As pread: per-file concurrency is the pool's workers.
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    for (size_t i = 0; i < ops.size(); ++i) {
      try {
        auto op = ops[i];
        checkReadOp(op, size());
        op.offset += base;
        delayed->read(std::span(&op, 1), [done, i](size_t, std::exception_ptr error) { done(i, error); });
      } catch (...) { done(i, std::current_exception()); }
    }
  }
  void promote(const ReadOp& op) noexcept override { delayed->promote(op); }  // The pool finds it by dest.
};

enum Arm { CONTROL, ABSENT, OVERLAP };

void BM_RequiredReadBesideAdvice(benchmark::State& state) {
  try {
    auto arm = (Arm)state.range(0);
    bool load = state.range(1) != 0;
    size_t files = (size_t)state.range(2);
    constexpr size_t loadFiles = 20;
    cache::CacheOptions options;
    options.capacityBytes = 256ULL << 20;
    options.chunkBytes = (uint64_t)::getpagesize();
    options.maxReadBytes = options.chunkBytes;  // One op per chunk.
    options.headroom = false;
    options.reclaimReserveBytes = 0;
    options.transientRetries = 0;
    uint64_t chunk = options.chunkBytes;
    uint64_t fileBytes = 8 * chunk;
    size_t total = 1 + files + loadFiles;
    std::shared_ptr<char[]> image(new char[total * fileBytes]);
    std::memset(image.get(), 'x', total * fileBytes);
    auto ram = std::make_shared<RAMReadSource>(image, total * fileBytes, ReadIdentity{"bench", "advice", "image", ""});
    ReadDelay delay;
    delay.latency = std::chrono::milliseconds(25);
    delay.concurrency = 4;
    double smallMs = 0;
    for (auto _ : state) {
      auto delayed = std::make_shared<DelayingReadSource>(ram, delay);
      auto cache = std::make_shared<cache::RangeCache>(options);
      std::vector<std::shared_ptr<cache::FileState>> opened;
      for (size_t i = 0; i < total; ++i) {
        auto source = std::make_shared<WindowFile>(delayed, i * fileBytes, fileBytes, std::to_string(i));
        opened.push_back(cache->open(source->identity(), source->size(), source, {}));
      }
      auto round = [&] {
        return std::make_unique<cache::Round>(cache, cache->createLedger(ReadRole::REQUEST, {}), ReadRole::REQUEST,
                                              std::shared_ptr<PinAccount>(), nullptr, std::make_shared<ReadContext>());
      };
      auto advice = round(), small = round();
      std::unique_ptr<cache::Round> loader;
      if (load) loader = round();
      auto chunks = [&](size_t file, uint64_t offset, uint64_t length) {
        return cache::CacheRead{opened[file], ReadExtent(fileBytes, offset, length), PartKind::DOCS};
      };
      for (size_t i = 1; i <= files; ++i) advice->advise(chunks(i, 0, 4 * chunk));
      if (arm != CONTROL) advice->advise(chunks(0, 0, 4 * chunk));
      for (size_t i = 1 + files; load && i < total; ++i) loader->require(chunks(i, 0, 4 * chunk));
      small->require(chunks(0, arm == OVERLAP ? 0 : 5 * chunk, 1));
      advice->submit();
      if (load) loader->submit();
      auto start = std::chrono::steady_clock::now();
      small->submit();
      small->wait();
      auto finished = std::chrono::steady_clock::now();
      if (!small->ok(0) || small->view(0)[0] != 'x') throw std::runtime_error("small read failed");
      smallMs += std::chrono::duration<double, std::milli>(finished - start).count();
      state.SetIterationTime(std::chrono::duration<double>(finished - start).count());
      if (load) loader->wait();
      advice->wait();
      while (cache->stats().loadingBytes) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    state.counters["small_ms"] = smallMs / (double)state.iterations();
  } catch (const std::exception& error) {
    state.SkipWithError(error.what());
  }
}

// Seconds per sample on a delayed source: measurement only.
BENCHMARK(BM_RequiredReadBesideAdvice)
    ->Name("Tuning/BM_RequiredReadBesideAdvice")
    ->ArgNames({"arm", "load", "files"})
    ->ArgsProduct({{CONTROL, ABSENT, OVERLAP}, {0, 1}, {50}})
    ->Iterations(3)
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

} // namespace
} // namespace luxir::test
