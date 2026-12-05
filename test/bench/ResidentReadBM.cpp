// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "bench/ThreadPerf.h"

#ifdef __linux__
#include <array>
#include <latch>
#include <thread>

#include "luxir/codec/LinearPack.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/search/SearchEngine.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/ResidentRead.h"
#include "luxir/store/cache/CachedInputFile.h"
#include "test/LocalReq.h"

namespace luxir {
namespace {
constexpr uint64_t chunk = 4096;
constexpr uint32_t maxThreads = 32;
constexpr uint32_t chunksPerLine = 64;

using test::PerfCounts;

template<class Read>
void countDecline(Read& read, std::array<uint64_t, 4>& causes) {
  if constexpr (requires { read.lastDecline(); }) ++causes[(size_t)read.lastDecline()];
}

enum class Placement { SAME, SIBLINGS, DISJOINT };
enum class Protection { RESIDENT, RECORDED, ITEM, DIRECT };

template <Protection protection, bool decodeFrame = false>
void BM_ResidentRead(benchmark::State& state, Placement placement, bool withReclaimer, bool crossing = false) {
  uint32_t readers = (uint32_t)state.range(0);
  constexpr uint64_t bytes = (maxThreads * chunksPerLine + 1) * chunk;
  auto data = std::shared_ptr<char[]>(new char[bytes]{});
  size_t frameBytes = 1;
  field_parts::Stored format{};
  if constexpr (decodeFrame) {
    std::string plain(1024, 'x');
    int32_t offset = 4;
    memcpy(plain.data(), &offset, sizeof(offset));
    int32_t size = (int32_t)plain.size();
    std::vector<char> compressed;
    size_t compressedBytes = StoredChunkCompressor().compress(StoredChunkFormat{}, plain, compressed);
    memcpy(data.get(), &size, sizeof(size));
    memcpy(data.get() + sizeof(size), compressed.data(), compressedBytes);
    frameBytes = sizeof(size) + compressedBytes;
    format.numChunks = 1;
    format.maxChunkBytes = size;
  }
  auto source = std::make_shared<RAMReadSource>(data, bytes, ReadIdentity{"bench", "resident", "file", "1"});
  cache::CacheOptions options;
  options.headroom = false;
  options.chunkBytes = chunk;
  options.reclaimReserveBytes = 0;
  auto core = std::make_shared<cache::RangeCache>(options);
  CachedInputFile file(core, source, {});
  auto directBytes = RAMInputFile::allocate(bytes);
  memcpy(directBytes.get(), data.get(), frameBytes);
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
    std::array<uint64_t, 4> causes{};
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
      auto range = part.subrange(lane * chunk + (crossing ? chunk - 1 : 0), frameBytes);
      StoredChunkDecompressor decoder(std::pmr::get_default_resource());
      std::vector<char> decoded;
      auto consume = [&](const auto& view) {
        if constexpr (decodeFrame) {
          auto frame = DecodedStoredChunk::decode({view.data(), view.size()}, {0, 0, 1}, format, nullptr, decoder, decoded);
          char byte = frame.doc(0)[0];
          benchmark::DoNotOptimize(byte);
        } else {
          char byte = view[0];
          benchmark::DoNotOptimize(byte);
        }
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
          auto* data = read.tryBindScratch(part, range.extent().offset(), frameBytes);
          if (!data) return false;
          consume(ReadView(data, frameBytes));
          return true;
        });
      } else if constexpr (protection == Protection::DIRECT) {
        auto view = warm.pin(range);
        consume(view);
        run([&] {
          consume(view);
          return true;
        });
      } else {
        ResidentRead read(pins, range.file());
        run([&] {
          if (auto view = read.tryBind(range)) {
            consume(*view);
            read.reset();
            return true;
          }
          countDecline(read, results[t].causes);
          return false;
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
  std::array<uint64_t, 4> causes{};
  for (uint32_t t = 0; t < readers; ++t) {
    const auto& r = results[t];
    if (!r.perf.running) {
      state.SkipWithError("per-thread hardware counters unavailable");
      return;
    }
    cycles += r.perf.cycles * r.perf.scale();
    instructions += r.perf.instructions * r.perf.scale();
    declines += r.declines;
    for (size_t i = 0; i < causes.size(); ++i) causes[i] += r.causes[i];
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
  state.counters["nonresident"] = causes[1];
  state.counters["saturated"] = causes[2];
  state.counters["contention"] = causes[3];
}

#define RESIDENT_CELL(arm, mode, placement, reclaim) \
  BENCHMARK_CAPTURE(BM_ResidentRead<Protection::arm>, mode, Placement::placement, reclaim) \
      ->Name("Tuning/BM_ResidentRead/" #arm "/" #mode)->Arg(1)->Arg(8)->Arg(32)->UseManualTime()->Iterations(50'000)

RESIDENT_CELL(RESIDENT, same, SAME, false);
RESIDENT_CELL(RESIDENT, siblings, SIBLINGS, false);
RESIDENT_CELL(RESIDENT, disjoint, DISJOINT, false);
RESIDENT_CELL(RESIDENT, same_reclaim, SAME, true);
RESIDENT_CELL(RESIDENT, siblings_reclaim, SIBLINGS, true);
RESIDENT_CELL(RESIDENT, disjoint_reclaim, DISJOINT, true);
RESIDENT_CELL(RECORDED, same, SAME, false);
RESIDENT_CELL(RECORDED, siblings, SIBLINGS, false);
RESIDENT_CELL(RECORDED, disjoint, DISJOINT, false);
RESIDENT_CELL(RECORDED, same_reclaim, SAME, true);
RESIDENT_CELL(RECORDED, siblings_reclaim, SIBLINGS, true);
RESIDENT_CELL(RECORDED, disjoint_reclaim, DISJOINT, true);
RESIDENT_CELL(ITEM, same, SAME, false);
RESIDENT_CELL(ITEM, disjoint, DISJOINT, false);
#undef RESIDENT_CELL

BENCHMARK_CAPTURE(BM_ResidentRead<Protection::RESIDENT>, crossing, Placement::SAME, false, true)
    ->Name("Tuning/BM_ResidentRead/RESIDENT/crossing")->Arg(1)->UseManualTime()->Iterations(50'000);
BENCHMARK_CAPTURE(BM_ResidentRead<Protection::DIRECT>, direct, Placement::SAME, false)
    ->Name("Tuning/BM_ResidentRead/DIRECT/one")->Arg(1)->UseManualTime()->Iterations(50'000);

static void BM_ResidentStoredFrame(benchmark::State& state) {
  BM_ResidentRead<Protection::RESIDENT, true>(state, Placement::SAME, false);
}
TUNING_BENCHMARK(BM_ResidentStoredFrame)->Arg(1)->UseManualTime()->Iterations(50'000);
static void BM_DirectStoredFrame(benchmark::State& state) {
  BM_ResidentRead<Protection::DIRECT, true>(state, Placement::SAME, false);
}
TUNING_BENCHMARK(BM_DirectStoredFrame)->Arg(1)->UseManualTime()->Iterations(50'000);

enum class ResidentOperation { DIRECT, SINGLE, ADJACENT };

template<ResidentOperation operation>
void BM_ResidentReadReuse(benchmark::State& state) {
  bool headroom = state.range(0) != 0;
  constexpr uint64_t bytes = 2 * chunk;
  auto data = std::make_shared<char[]>(bytes);
  auto source = std::make_shared<RAMReadSource>(data, bytes, ReadIdentity{"bench", "resident-reuse", "file", "1"});
  cache::CacheOptions options;
  options.chunkBytes = chunk;
  options.headroom = headroom;
  options.reclaimReserveBytes = 0;
  auto cache = std::make_shared<cache::RangeCache>(options);
  CachedInputFile file(cache, source, {});
  auto whole = ReadPart(file, chunk, 32, PartKind::TERM_BLOCKS).whole();
  auto first = ReadPart(file, chunk, 16, PartKind::TERM_BLOCKS).whole();
  auto second = ReadPart(file, chunk + 16, 16, PartKind::TERM_OFFSETS).whole();
  {
    ReadScope warm(ReadRole::OPERATION, {});
    warm.pin(whole);
  }
  auto req = test::localReq(LuxirTest::luxirNode->getSearchEngine());
  req->setReadPinLimit(0);
  ReadScopeAccess pins(req->readScope);
  ResidentRead read(pins, file);
  auto consume = [](const char* first, const char* second) {
    char a = *first;
    char b = *second;
    benchmark::DoNotOptimize(a);
    benchmark::DoNotOptimize(b);
  };
  const ReadRange* a = &first;
  const ReadRange* b = &second;
  const ReadRange* all = &whole;
  bool ok = true;
  PerfCounts counts;
  bool active = counts.start();
  for (auto _ : state) {
    if constexpr (operation == ResidentOperation::DIRECT) {
      benchmark::DoNotOptimize(all);
      auto* start = data.get() + all->extent().offset();
      consume(start, start + 16);
    } else if constexpr (operation == ResidentOperation::SINGLE) {
      benchmark::DoNotOptimize(all);
      if (auto view = read.tryBind(*all)) consume(view->data(), view->data() + 16);
      else ok = false;
      read.reset();
    } else {
      benchmark::DoNotOptimize(a);
      benchmark::DoNotOptimize(b);
      if (auto views = read.tryBindAdjacent(*a, *b)) consume((*views)[0].data(), (*views)[1].data());
      else ok = false;
      read.reset();
    }
  }
  auto sample = active ? counts.stop() : PerfCounts::Sample{};
  if (!ok || !sample.running) {
    state.SkipWithError(ok ? "hardware counters unavailable" : "warm read declined");
    return;
  }
  state.counters["instructions"] = sample.instructions * sample.scale() / state.iterations();
}

#define REUSE_CELL(name, operation) \
  BENCHMARK(BM_ResidentReadReuse<ResidentOperation::operation>) \
      ->Name("Tuning/BM_ResidentReadReuse/" #name)->ArgName("headroom")->Arg(0)->Arg(1)->Iterations(200'000)
REUSE_CELL(direct, DIRECT);
REUSE_CELL(single, SINGLE);
REUSE_CELL(adjacent, ADJACENT);
#undef REUSE_CELL

template<bool Bind, bool Disjoint>
void BM_OrdinalScalarBind(benchmark::State& state) {
  constexpr uint64_t bytes = 4 * chunk;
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

// Isolated instruction counts for the operations in a successful, one-lane bind.
template<class File>
static bool hasReadHook(File& image) {
  if constexpr (requires { image.readHook; }) return image.readHook != nullptr;
  return false;
}
enum class BindPart { EMPTY, ATOMICS, TYPED, GEOMETRY, DISPATCH, AGE, VIEW, RESET };
template<bool revised, BindPart part>
void BM_ResidentReadPart(benchmark::State& state) {
  constexpr uint64_t bytes = 2 * chunk;
  auto source = std::make_shared<RAMReadSource>(std::make_shared<char[]>(bytes), bytes,
                                                ReadIdentity{"bench", "bind-part", "file", "1"});
  cache::CacheOptions options;
  options.headroom = false;
  options.chunkBytes = chunk;
  options.reclaimReserveBytes = 0;
  auto core = std::make_shared<cache::RangeCache>(options);
  CachedInputFile file(core, source, {});
  auto range = ReadPart(file, chunk, 1, PartKind::STORED).whole();
  ReadScope warm(ReadRole::OPERATION, {});
  warm.pin(range);
  auto handle = core->open(source->identity(), bytes, source, {});
  auto* image = cache::pinFile(*handle);
  InputFile* typed = &file;
  InputFile* bound = &file;
  uint32_t first = 1, last = 1;
  uint64_t* word = image->states;
  uint64_t units = 8 << 8;
  uint32_t maxChunks = 128;
  bool headroom = false;
  uint32_t rest = 0;
  PerfCounts perf;
  bool active = perf.start();
  for (auto _ : state) {
    if constexpr (part == BindPart::ATOMICS) {
      auto ref = std::atomic_ref<uint64_t>(*word);
      auto seen = ref.load();
      bool ok = ref.compare_exchange_strong(seen, seen + units);
      if (ok) ref.fetch_sub(units);
      benchmark::DoNotOptimize(ok);
    } else if constexpr (part == BindPart::TYPED) {
      benchmark::DoNotOptimize(typed);
      benchmark::DoNotOptimize(bound);
      if (typed == bound && range.extent().length()) ReadScopeAccess::check(*typed, range.extent(), range.kind());
    } else if constexpr (part == BindPart::GEOMETRY) {
      const ReadExtent* extent = &range.extent();
      benchmark::DoNotOptimize(extent);
      auto protectedBytes = extent->protectedLength();
      auto chunks = cache::chunksOf(*image, extent->offset(), protectedBytes);
      bool fits;
      if constexpr (revised) {
        fits = chunks.last - chunks.first < maxChunks ||
            image->chargeFor(chunks.first, chunks.last + 1) <= 512 * 1024;
      } else {
        fits = image->chargeFor(chunks.first, chunks.last + 1) <= 512 * 1024;
      }
      benchmark::DoNotOptimize(fits);
      benchmark::DoNotOptimize(chunks.first);
      benchmark::DoNotOptimize(chunks.last);
    } else if constexpr (part == BindPart::DISPATCH) {
      benchmark::DoNotOptimize(headroom);
      if (headroom) benchmark::ClobberMemory();
      if constexpr (!revised) {
        if (hasReadHook(*image)) benchmark::ClobberMemory();
      }
    } else if constexpr (part == BindPart::AGE) {
      benchmark::DoNotOptimize(first);
      if constexpr (revised) {
        std::atomic_ref<uint8_t> age(image->ages[first]);
        if (!age.load(std::memory_order_relaxed)) age.store(1, std::memory_order_relaxed);
      } else {
        benchmark::DoNotOptimize(last);
        image->touch(first, last);
      }
    } else if constexpr (part == BindPart::VIEW) {
      const ReadExtent* extent = &range.extent();
      benchmark::DoNotOptimize(extent);
      std::optional<ReadView> view(ReadView(image->base + extent->offset(), (size_t)extent->length()));
      benchmark::DoNotOptimize(view);
    } else if constexpr (part == BindPart::RESET) {
      if constexpr (revised) {
        benchmark::DoNotOptimize(word);
        benchmark::DoNotOptimize(rest);
        if (word) {
          if (rest) benchmark::ClobberMemory();
          benchmark::DoNotOptimize(units);
        }
      } else {
        benchmark::DoNotOptimize(first);
        benchmark::DoNotOptimize(last);
        for (uint32_t chunk = first; chunk <= last; ++chunk) {
          auto* target = image->states + (chunk >> 3);
          auto decrement = (uint64_t)8 << ((chunk & 7) * 8);
          benchmark::DoNotOptimize(target);
          benchmark::DoNotOptimize(decrement);
        }
      }
    } else {
      benchmark::ClobberMemory();
    }
  }
  auto sample = active ? perf.stop() : PerfCounts::Sample{};
  if (!sample.running) { state.SkipWithError("hardware counters unavailable"); return; }
  state.counters["instructions"] = sample.instructions * sample.scale() / state.iterations();
}

#define BIND_PART(name, revised, part) \
  BENCHMARK(BM_ResidentReadPart<revised, BindPart::part>) \
      ->Name("Tuning/BM_ResidentReadPart/" #name)->Iterations(200'000)
BIND_PART(empty, false, EMPTY);
BIND_PART(atomics, false, ATOMICS);
BIND_PART(typed, false, TYPED);
BIND_PART(geometry_prior, false, GEOMETRY);
BIND_PART(geometry_final, true, GEOMETRY);
BIND_PART(dispatch_prior, false, DISPATCH);
BIND_PART(dispatch_final, true, DISPATCH);
BIND_PART(age_prior, false, AGE);
BIND_PART(age_final, true, AGE);
BIND_PART(view, false, VIEW);
BIND_PART(reset_prior, false, RESET);
BIND_PART(reset_final, true, RESET);
#undef BIND_PART

} // namespace
} // namespace luxir
#endif
