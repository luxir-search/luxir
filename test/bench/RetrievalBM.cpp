// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <mutex>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <latch>
#ifdef __linux__
#include <sched.h>
#endif
#include <numeric>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "bench/luxir_bench.h"
#include "bench/ThreadPerf.h"
#include "luxir/store/RAMReadSource.h"
#include "test/ReadSources.h"
#include "luxir/index/Inverter.h"
#include "luxir/index/OrdColWriter.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/reader/OrdinalReadObserver.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/EmitDocs.h"
#include "luxir/search/RetrievalBatch.h"
#include "luxir/search/RetrievalBatchParts.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/cache/CacheDirectory.h"
#include "luxir/util/Signal.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/util/random.h"
#include "test/BenchmarkReadIndex.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"
#include "test/TestReadScope.h"
#include "test/StrictStorage.h"

using namespace luxir;
using namespace luxir::test;

#ifdef __linux__
template<class Request>
static void runThreaded(benchmark::State& state, const BenchmarkReadIndex& index,
                        const Request& request, unsigned threads, bool withReclaimer,
                        uint64_t chunk = 64 * 1024, bool paced = false) {
  auto engine = index.engine();
  auto shared = engine && !engine->stats().headroom;
  ReadScope hot(ReadRole::OPERATION, {});
  std::shared_ptr<CountingReadSource> source;
  std::unique_ptr<CachedInputFile> churn;
  if (withReclaimer) {
    if (shared) {
      index.protectHot(hot);
    } else {
      // A separate cache supplies background reclaim in mmap and headroom.
      // Reclaim on an enrolled headroom cache would switch that arm to recording.
      cache::CacheOptions options;
      options.headroom = false;
      options.chunkBytes = chunk;
      options.reclaimReserveBytes = 0;
      engine = std::make_shared<cache::RangeCache>(options);
    }
    auto bytes = std::make_shared<char[]>(chunk);
    source = std::make_shared<CountingReadSource>(
        std::make_shared<RAMReadSource>(bytes, chunk, ReadIdentity{"bench", "threaded", "victim", "1"}));
    churn = std::make_unique<CachedInputFile>(engine, source, nullptr);
  }
  auto before = engine ? engine->stats() : cache::CacheStats();
  struct alignas(64) Sample {
    PerfCounts::Sample perf;
    bool ok = true;
    std::chrono::steady_clock::duration elapsed{};
  };
  std::array<Sample, 32> samples{};
  std::atomic<bool> done = false;
  std::latch start(threads + (unsigned)withReclaimer + 1);
  std::thread reclaimer;
  if (withReclaimer) reclaimer = std::thread([&] {
    auto range = ReadPart::wholeFile(*churn, PartKind::CONTROL).whole();
    start.arrive_and_wait();
    do {
      auto started = paced ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
      { ReadScope scope(ReadRole::OPERATION, {}); scope.pin(range); }
      engine->reclaim(chunk, true);
      if (paced) std::this_thread::sleep_until(started + std::chrono::milliseconds(1));
    } while (!done.load(std::memory_order_relaxed));
  });
  auto work = (uint64_t)state.max_iterations;
  auto workerTime = std::chrono::steady_clock::duration::max();
  std::vector<std::thread> workers;
  for (unsigned thread = 0; thread < threads; ++thread) {
    workers.emplace_back([&, thread] {
      PerfCounts counts;
      start.arrive_and_wait();
      auto started = std::chrono::steady_clock::now();
      bool active = counts.start();
      for (uint64_t i = 0; i < work; ++i) {
        auto req = [&] {
          if constexpr (requires { request(index.reader(), thread); }) return request(index.reader(), thread);
          else return request(index.reader());
        }();
        if (!req->ok()) samples[thread].ok = false;
        benchmark::DoNotOptimize(req->docList());
      }
      if (active) samples[thread].perf = counts.stop();
      samples[thread].elapsed = std::chrono::steady_clock::now() - started;
    });
  }
  auto begin = std::chrono::steady_clock::now();
  start.arrive_and_wait();
  for (auto& worker : workers) worker.join();
  auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  done.store(true, std::memory_order_relaxed);
  if (reclaimer.joinable()) reclaimer.join();
  double cycles = 0, instructions = 0;
  for (unsigned t = 0; t < threads; ++t) {
    auto& sample = samples[t];
    if (!sample.ok || !sample.perf.running) {
      state.SkipWithError(sample.ok ? "hardware counters unavailable" : "threaded request failed");
      return;
    }
    workerTime = std::min(workerTime, sample.elapsed);
    cycles += sample.perf.cycles * sample.perf.scale();
    instructions += sample.perf.instructions * sample.perf.scale();
    state.counters[std::format("cycles_t{}", t)] = sample.perf.cycles * sample.perf.scale() / work;
    state.counters[std::format("instructions_t{}", t)] = sample.perf.instructions * sample.perf.scale() / work;
  }
  uint64_t excluded = shared && withReclaimer ? source->snapshot().ops : 0;
  if (!index.stayedWarm(excluded)) {
    state.SkipWithError("source read from a hot page");
    return;
  }
  for (auto _ : state) state.SetIterationTime(elapsed / work);
  state.counters["cycles"] = cycles / (work * threads);
  state.counters["instructions"] = instructions / (work * threads);
  state.counters["min_worker_ms"] = std::chrono::duration<double, std::milli>(workerTime).count();
  state.counters["requests_per_second"] = work * threads / elapsed;
  if (withReclaimer) {
    auto after = engine->stats();
    state.counters["passes"] = after.passes - before.passes;
    state.counters["discarded"] = after.discardedChunks - before.discardedChunks;
    state.counters["scanned_records"] = after.scannedRecords - before.scannedRecords;
  }
}

struct ReclaimPressure {
  uint64_t bytesPerSecond; // Offered byte rate before scanner and reserve limits.
  uint64_t capacity = 0; // Nonzero selects rotation through a bounded index cache.
  unsigned pages = 1; // Rotation repeats each page eight times before moving on.
  uint64_t arrivals = 0; // Offered requests per second, or zero for closed loop.
  bool dedicatedCore = false; // Reserve the scanner's SMT siblings as well.
};

static bool pinBenchmarkThread(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return sched_setaffinity(0, sizeof(set), &set) == 0;
}

static uint64_t threadCpuNanos() {
  timespec cpu;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu) != 0) return 0;
  return 1'000'000'000ULL * cpu.tv_sec + cpu.tv_nsec;
}

// One reclaimer CPU, identical worker placement and open-loop byte offers in both arms.
template<class Request, class Validate>
static void runThreadedPressure(benchmark::State& state, const BenchmarkReadIndex& index,
                        const Request& request, const Validate& validate, unsigned threads,
                        ReclaimPressure pressure) {
  using Clock = std::chrono::steady_clock;
  using namespace std::chrono_literals;
  constexpr uint64_t chunk = 64 * 1024;
  constexpr uint64_t mib = 1024 * 1024;
  constexpr uint64_t victimPool = 256; // Chunks of synthetic cold data cycled through the cache.
  const char* tightPins = std::getenv("LUXIR_BENCH_TWO_CHUNK_PINS");
  uint64_t pinLimit = tightPins && std::string_view(tightPins) == "1" ? 2 * chunk : 0;
  uint64_t nextVictim = 0;
  auto engine = index.engine();
  ASSERT_TRUE(engine && !engine->stats().headroom);

  cpu_set_t allowed;
  std::vector<int> cpus;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &allowed)) cpus.push_back(cpu);
    }
  }
  if (cpus.size() < 2) {
    state.SkipWithError("reclaim pressure needs at least two allowed CPUs");
    return;
  }
  int reclaimerCpu = cpus.back();
  cpus.pop_back();
  if (pressure.dedicatedCore) {
    auto physical = [](int cpu) {
      auto dir = std::format("/sys/devices/system/cpu/cpu{}/topology/", cpu);
      int package = -1, core = -1;
      std::ifstream(dir + "physical_package_id") >> package;
      std::ifstream(dir + "core_id") >> core;
      return std::pair(package, core);
    };
    auto scannerCore = physical(reclaimerCpu);
    if (scannerCore.first >= 0 && scannerCore.second >= 0) {
      std::erase_if(cpus, [&](int cpu) { return physical(cpu) == scannerCore; });
    }
    if (cpus.empty()) {
      state.SkipWithError("reclaim pressure needs a second physical core");
      return;
    }
  }

  ReadScope hot(ReadRole::OPERATION, {});
  std::shared_ptr<CountingReadSource> source;
  std::unique_ptr<CachedInputFile> churn;
  if (!pressure.capacity) {
    index.protectHot(hot);
    auto data = std::make_shared<char[]>(victimPool * chunk);
    source = std::make_shared<CountingReadSource>(
        std::make_shared<RAMReadSource>(data, victimPool * chunk, ReadIdentity{"bench", "pressure", "victim", "1"}));
    churn = std::make_unique<CachedInputFile>(engine, source, nullptr);
  }
  auto before = engine->stats();
  auto work = (uint64_t)state.max_iterations;
  enum { success, pinError, cacheError, otherError, wrongResult, outcomeCount };
  using Outcomes = std::array<uint64_t, outcomeCount>;
  struct alignas(64) Worker {
    std::vector<uint64_t> nanos; // Execute latency for successful, verified requests.
    std::vector<uint64_t> scheduled;
    std::vector<Outcomes> pages;
    uint64_t pinPeak = 0, heapPeak = 0, late = 0, backlog = 0;
    bool placed = false;
  };
  struct Reclaimer {
    uint64_t attempted = 0;
    uint64_t freed = 0;
    uint64_t cpuNanos = 0;
    uint64_t errors = 0;
    bool placed = false;
  } scan;
  std::vector<Worker> samples(threads);
  for (auto& sample : samples) {
    sample.nanos.reserve(work);
    if (pressure.arrivals) sample.scheduled.reserve(work);
    sample.pages.resize(pressure.pages);
  }
  std::atomic<bool> done = false;
  Clock::time_point begin;
  std::barrier start((ptrdiff_t)threads + 2, [&]() noexcept { begin = Clock::now(); });

  std::thread scanner([&] {
    scan.placed = pinBenchmarkThread(reclaimerCpu);
    start.arrive_and_wait();
    auto initialCpu = threadCpuNanos();
    auto offerAt = [&](uint64_t tick) { return tick * pressure.bytesPerSecond / (1000 * chunk); };
    uint64_t previous = 0;
    while (!done.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_until(begin + std::chrono::milliseconds(previous + 1));
      if (done.load(std::memory_order_relaxed)) break;
      auto tick = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - begin).count();
      if (tick <= previous) continue;
      previous = tick;
      // Missed ticks expire. A slow pass cannot increase the next tick's load.
      uint64_t chunks = offerAt(tick) - offerAt(tick - 1);
      try {
        if (churn) {
          auto victims = ReadPart::wholeFile(*churn, PartKind::CONTROL);
          for (uint64_t i = 0; i < chunks && Clock::now() < begin + std::chrono::milliseconds(tick + 1) &&
               !done.load(std::memory_order_relaxed); ++i) {
            // Refill a pool in turn, so the clock always has cold victims beside the pinned index.
            { ReadScope scope(ReadRole::OPERATION, {}); scope.pin(victims.subrange(nextVictim++ % victimPool * chunk, chunk)); }
            scan.attempted += chunk;
            scan.freed += engine->reclaim(chunk, true);
          }
        } else {
          // Maintain free bytes ahead of real demand. The offer is a ceiling when reserve is sufficient.
          uint64_t target = pressure.capacity - 32 * chunk;
          uint64_t charged = engine->stats().chargedBytes;
          if (charged > target) {
            uint64_t bytes = std::min(chunks * chunk, charged - target);
            scan.attempted += bytes;
            scan.freed += engine->reclaim(bytes, true);
          }
        }
      } catch (const std::exception&) {
        ++scan.errors;
      }
    }
    if (initialCpu) scan.cpuNanos = threadCpuNanos() - initialCpu;
  });

  std::vector<std::thread> workers;
  for (unsigned thread = 0; thread < threads; ++thread) {
    workers.emplace_back([&, thread] {
      auto& sample = samples[thread];
      sample.placed = pinBenchmarkThread(cpus[thread % cpus.size()]);
      start.arrive_and_wait();
      for (uint64_t i = 0; i < work; ++i) {
        unsigned page = pressure.pages == 1 ? 0 : (unsigned)((thread * pressure.pages / threads + i / 8) % pressure.pages);
        auto& counts = sample.pages[page];
        try {
          auto due = begin;
          if (pressure.arrivals) {
            due += std::chrono::nanoseconds((i * threads + thread) * 1'000'000'000 / pressure.arrivals);
            if (due > Clock::now()) std::this_thread::sleep_until(due);
          }
          auto started = Clock::now();
          if (pressure.arrivals) {
            auto lag = std::chrono::duration_cast<std::chrono::nanoseconds>(started - due).count();
            uint64_t behind = (uint64_t)std::max<int64_t>(0, lag) * pressure.arrivals / (threads * 1'000'000'000ULL);
            sample.late += behind > 0;
            sample.backlog = std::max(sample.backlog, behind);
          }
          auto req = request(index.reader(), thread, page, pinLimit);
          auto finished = Clock::now();
          auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count();
          auto* docs = req->docList();
          sample.pinPeak = std::max(sample.pinPeak, req->readPinnedPeak());
          sample.heapPeak = std::max(sample.heapPeak, (uint64_t)req->memoryTracker.peak());
          if (!req->ok()) {
            auto code = req->errorCode();
            if (code == "cache_memory_limit") ++counts[cacheError];
            else if (code == "request_pin_limit_exceeded") ++counts[pinError];
            else ++counts[otherError];
          } else if (!docs || !validate(*docs, thread, page)) {
            ++counts[wrongResult];
          } else {
            ++counts[success];
            sample.nanos.push_back(nanos);
            if (pressure.arrivals) {
              sample.scheduled.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(finished - due).count());
            }
          }
          benchmark::DoNotOptimize(req->docList());
        } catch (const CacheMemoryLimitError&) {
          ++counts[cacheError];
        } catch (const cache::CacheFullError&) {
          ++counts[cacheError];
        } catch (const std::exception&) {
          ++counts[otherError];
        }
      }
    });
  }
  start.arrive_and_wait();
  for (auto& worker : workers) worker.join();
  auto elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
  done.store(true, std::memory_order_relaxed);
  scanner.join();

  if (!scan.placed || std::ranges::any_of(samples, [](const Worker& sample) { return !sample.placed; })) {
    state.SkipWithError("failed to set worker or reclaimer affinity");
    return;
  }
  auto after = engine->stats();
  uint64_t churnReads = source ? source->snapshot().ops : 0;
  uint64_t passes = after.passes - before.passes;
  uint64_t scanned = after.scannedRecords - before.scannedRecords;
  uint64_t pinPeak = 0, heapPeak = 0, late = 0, backlog = 0;
  Outcomes totals = {};
  std::vector<Outcomes> pages(pressure.pages);
  std::vector<uint64_t> latency, scheduled;
  latency.reserve(work * threads);
  if (pressure.arrivals) scheduled.reserve(work * threads);
  for (auto& sample : samples) {
    latency.append_range(sample.nanos);
    scheduled.append_range(sample.scheduled);
    pinPeak = std::max(pinPeak, sample.pinPeak);
    heapPeak = std::max(heapPeak, sample.heapPeak);
    late += sample.late;
    backlog = std::max(backlog, sample.backlog);
    for (unsigned page = 0; page < pressure.pages; ++page) {
      for (size_t outcome = 0; outcome < outcomeCount; ++outcome) {
        auto count = sample.pages[page][outcome];
        pages[page][outcome] += count;
        totals[outcome] += count;
      }
    }
  }
  if (const char* path = std::getenv("LUXIR_BENCH_PRESSURE_PAGES"); path && pressure.pages > 1) {
    std::ofstream report(path, std::ios::app);
    for (unsigned page = 0; page < pressure.pages; ++page) {
      report << threads << ',' << pressure.bytesPerSecond << ',' << pinLimit << ',' << page;
      for (auto count : pages[page]) report << ',' << count;
      report << '\n';
    }
    report.close();
    ASSERT_TRUE(report);
  }
  auto percentile = [](std::vector<uint64_t>& values, size_t perThousand) {
    if (values.empty()) return 0ULL;
    auto at = values.begin() + (values.size() * perThousand + 999) / 1000 - 1;
    std::nth_element(values.begin(), at, values.end());
    return (unsigned long long)*at;
  };
  for (auto _ : state) state.SetIterationTime(elapsed / work);
  state.counters["offered_bytes_per_s"] = pressure.bytesPerSecond;
  state.counters["attempted_bytes_per_s"] = scan.attempted / elapsed;
  state.counters["achieved_bytes_per_s"] = scan.freed / elapsed;
  state.counters["scanner_freed_bytes"] = scan.freed;
  state.counters["reclaimer_cpu_ns_per_mib"] = scan.freed ? (double)scan.cpuNanos * mib / scan.freed : 0;
  state.counters["reclaimer_errors"] = scan.errors;
  state.counters["reclaimer_cpu"] = reclaimerCpu;
  state.counters["worker_cpus"] = std::min<size_t>(cpus.size(), threads);
  state.counters["passes"] = passes;
  state.counters["scanned_records"] = scanned;
  state.counters["scanned_slots_per_pass"] = passes ? (double)scanned / passes : 0;
  state.counters["discarded_chunks"] = after.discardedChunks - before.discardedChunks;
  state.counters["scanned_records_per_request"] = (double)scanned / (work * threads);
  state.counters["scanned_nodes_per_request"] = (double)(after.scannedNodes - before.scannedNodes) / (work * threads);
  state.counters["restored_chunks"] = after.restoredChunks - before.restoredChunks;
  state.counters["rescues"] = after.rescues - before.rescues;
  state.counters["demand_reclaim_attempts"] = after.admissionAttempts - before.admissionAttempts;
  state.counters["admission_failures"] = after.admissionFailures - before.admissionFailures;
  state.counters["fetch_joins"] = after.joins - before.joins;
  state.counters["index_source_reads"] = after.fetches - before.fetches - churnReads;
  state.counters["requests_per_second"] = latency.size() / elapsed;
  state.counters["request_errors"] = totals[cacheError] + totals[pinError] + totals[otherError];
  state.counters["request_cache_errors"] = totals[cacheError];
  state.counters["request_pin_errors"] = totals[pinError];
  state.counters["request_pin_peak_bytes"] = pinPeak;
  state.counters["request_pin_limit_bytes"] = pinLimit;
  state.counters["cache_peak_bytes"] = after.peakChargedBytes;
  state.counters["loading_bytes_after"] = after.loadingBytes;
  state.counters["wrong_results"] = totals[wrongResult];
  state.counters["request_p50_ns"] = percentile(latency, 500);
  state.counters["request_p99_ns"] = percentile(latency, 990);
  state.counters["request_p999_ns"] = percentile(latency, 999);
  state.counters["request_heap_peak_bytes"] = heapPeak;
  // Item loans: file-bound reads that record one pin per checkout. The peak is since the index opened.
  state.counters["item_checkouts_per_request"] = (double)(after.itemCheckouts - before.itemCheckouts) / (work * threads);
  state.counters["item_checkout_declines"] = after.itemCheckoutDeclines - before.itemCheckoutDeclines;
  state.counters["item_loan_peak"] = after.itemLoanPeak;
  if (pressure.arrivals) {
    state.counters["offered_requests_per_second"] = pressure.arrivals;
    state.counters["schedule_p50_ns"] = percentile(scheduled, 500);
    state.counters["schedule_p99_ns"] = percentile(scheduled, 990);
    state.counters["schedule_p999_ns"] = percentile(scheduled, 999);
    state.counters["late_requests"] = late;
    state.counters["peak_worker_backlog"] = backlog;
  }
  EXPECT_EQ(0u, totals[wrongResult]);
  EXPECT_EQ(0u, after.loadingBytes);
  EXPECT_EQ(0u, after.itemLoans);
#ifndef NDEBUG
  // The worker join follows destruction of each request's scope and the ReadPins zero-balance assertion.
  state.counters["checked_request_pin_balance"] = 1;
#endif
  if (pinLimit) {
    EXPECT_LE(pinPeak, pinLimit);
  }
  if (pressure.capacity) {
    EXPECT_GT(state.counters["index_source_reads"].value, 0);
  } else {
    EXPECT_TRUE(index.stayedWarm(churnReads));
  }
}
#endif

// Field-retrieval micro-benchmarks over the shared bench index:
//
//   BM_FieldLoad   - a top-100 page retrieval with a fixed, cheap query.
//                    The "none" variant (no fields) is the control: subtract
//                    it to isolate field-loading cost.  ROWS vs COLUMNS
//                    measures the scatter pass on top of the same loaders.
//
//   BM_JsonRender  - renderSearchResponseBody over an already-built
//                    response (built once, outside the timing loop): the
//                    columns->rows transpose vs the rows passthrough.

static constexpr int32_t benchDocs = 10'000'000;
static constexpr const char* shape = "9555";  // 9 segments, 555 docs per segment

static const std::vector<std::string> FIELDS_NONE = {};
static const std::vector<std::string> FIELDS_INT = {"u10k_i"};
static const std::vector<std::string> FIELDS_STR = {"med_u10k_s"};
static const std::vector<std::string> FIELDS_MIXED = {"id", "u10k_i", "short_u10k_s", "med_u10k_s"};

// Build or reuse the standard bench index; returns whether it was reused.
static bool setupIndex(CollectionHelper& helper, int64_t& nDocs) {
  nDocs = luxir::unit_tests ? LuxirTest::scaleTestWork(200) : benchDocs;
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(nDocs, 10, shape, docsPerSeg);
  bool reuse = helper.indexMatchesShape(docsPerSeg);
  if (!reuse) buildBenchIndex(helper, nDocs, docsPerSeg);
  return reuse;
}

// Fixed page query.  At full scale short_u10k_s:"0" matches ~nDocs/10k docs
// (~1k), so collection stays cheap relative to loading; the tiny unit-test
// corpus needs the lower-cardinality field to match anything at all.
static const char* pageQueryField() {
  return luxir::unit_tests ? "short_u10_s" : "short_u10k_s";
}

// Order-sensitive value hash over both carriers of a DocList (columns and
// docs), for the per-iteration determinism assert.
static int64_t fingerprintDocList(const luxir::api::DocList& dl) {
  int64_t h = dl.row_count;
  for (const auto& [name, col] : dl.columns) {
    h = h * 31 + java_string_hashcode(name);
    if (const auto* c = std::get_if<luxir::api::ColStr>(&col.kind)) {
      for (size_t i = 0; i < c->v.size(); i++)
        if (c->v[i] != c->missing_val) h = h * 31 + java_string_hashcode(c->v[i]);
    } else if (const auto* c = std::get_if<luxir::api::ColInt>(&col.kind)) {
      for (size_t i = 0; i < c->v.size(); i++)
        if (c->v[i] != c->missing_val) h = h * 31 + c->v[i];
    }
  }
  for (const auto& row : dl.docs) {
    for (const auto& [name, val] : row.fields) {
      h = h * 31 + java_string_hashcode(name);
      if (const auto* s = std::get_if<std::string_view>(&val->kind)) {
        h = h * 31 + java_string_hashcode(*s);
      } else if (const auto* i = std::get_if<int64_t>(&val->kind)) {
        h = h * 31 + *i;
      }
    }
  }
  return h;
}

// Count successful point windows on a separate request, outside the instruction loop.
static auto samplePointReads(benchmark::State& state, uint64_t chunk, const auto& isPoint, const auto& request) {
  std::mutex mutex;
  uint64_t windows = 0;
  std::set<std::pair<const InputFile*, uint64_t>> chunks;
  OrdinalReadObserver observer = [&](const ReadRange& range) {
    auto extent = range.extent();
    if (range.kind() != PartKind::COLUMN || !isPoint(range)) return;
    std::lock_guard lock(mutex);
    ++windows;
    uint64_t end = extent.offset() + extent.protectedLength();
    for (uint64_t i = extent.offset() / chunk; i <= (end - 1) / chunk; ++i) chunks.emplace(&range.file(), i);
  };
  auto* previous = ordinalReadObserver.exchange(&observer, std::memory_order_acq_rel);
  auto restore = scope_guard([&] { ordinalReadObserver.store(previous, std::memory_order_release); });
  auto sample = request();
  state.counters["rows"] = sample->docList() ? sample->docList()->row_count : 0;
  state.counters["point_windows"] = windows;
  state.counters["point_chunks"] = chunks.size();
  return sample;
}

static auto sampleOrdinalPage(benchmark::State& state, uint64_t columnBytes, uint64_t chunk, const auto& request) {
  return samplePointReads(state, chunk, [&](const ReadRange& range) {
    return range.extent().length() < columnBytes;
  }, request);
}

static void BM_FieldLoad(benchmark::State& state, const std::vector<std::string>& fields,
                         luxir::api::DocFormat format) {
  CollectionHelper helper;
  int64_t nDocs = 0;
  bool reuseIndex = setupIndex(helper, nDocs);
  BenchmarkReadIndex index(*helper.getIndexWriter());

  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->collection("main");
    req->topDocs("q")
        .matchQuery(pageQueryField(), "0")
        .fields(std::span<const std::string>(fields))
        .documentFormat(format)
        .limit(100);
    req->execute(false);
    return req;
  };

  auto direct = request(helper.getIndexWriter()->snapshots.readers.getReader());
  ASSERT_OK(direct);
  ASSERT_NE(direct->docList("q"), nullptr);
  int64_t fp = fingerprintDocList(*direct->docList("q"));
#ifdef __linux__
  PerfCounts counts;
  bool active = counts.start();
#endif
  for (auto _ : state) {
    auto req = request(index.reader());
    ASSERT_OK(req);
    const auto* dl = req->docList("q");
    ASSERT_NE(dl, nullptr);
    int64_t ret = fingerprintDocList(*dl);
    benchmark::DoNotOptimize(ret);
    ASSERT_EQ(fp, ret);
  }

#ifdef __linux__
  if (active) {
    auto sample = counts.stop();
    if (sample.running) state.counters["instructions/request"] = sample.instructions * sample.scale() / state.iterations();
  }
#endif
  std::vector<ReadRange> columns;
  for (auto& segment : index.reader()->segments()) {
    auto& postings = segment.postingsReader();
    auto add = [&](const DecodedFieldRecord* field) {
      if (field && OrdColReader::Points::addressableByDoc(*field, postings.maxDoc())) {
        auto values = field->ordColumn()->values();
        if (values.bytes) columns.push_back(postings.core().part(values, PartKind::COLUMN).whole());
      }
    };
    if (fields.empty()) {
      for (int32_t i = 0; i < postings.numFields(); ++i) add(postings.fieldInfo(i));
    } else {
      for (const auto& name : fields) add(postings.fieldInfo(name));
    }
  }
  auto sample = samplePointReads(state, 64 * 1024, [&](const ReadRange& range) {
    auto extent = range.extent();
    return std::ranges::any_of(columns, [&](const ReadRange& column) {
      auto parent = column.extent();
      return &column.file() == &range.file() && extent.length() < parent.length() &&
             extent.offset() >= parent.offset() && extent.end() <= parent.end();
    });
  }, [&] { return request(index.reader()); });
  ASSERT_OK(sample);
  if (!index.stayedWarm()) state.SkipWithError("cache fetched during warm measurement");
  state.counters["fp"] = fp;
  state.counters["reused"] = reuseIndex;
  state.counters["rate"] = benchmark::Counter(state.iterations(), benchmark::Counter::kIsRate);
}

// Separate corpus: the standard root benchmark index stays reusable. Each
// root has eight small children, or one root has a 4096-row family. The root
// twins retain comparable payloads as multi-valued fields without objects.
enum class NestedSelection { WHOLE, FIELD, DEEP, OWNER, FLAT };

static void BM_NestedFieldLoad(benchmark::State& state, NestedSelection selection,
                                luxir::api::DocFormat format) {
  int children = (int)state.range(0);
  bool large = children > 8;
  int roots = large ? 1 : (luxir::unit_tests ? LuxirTest::scaleTestWork(100) : 1000);
  CollectionHelper helper("retrieval_nested");
  helper.clear();
  SchemaBuilder schema;
  auto& notes = schema.field("notes_w");
  notes.type = api::FieldDef::FieldClass::TEXT;
  notes.multi = api::FieldDef::MultiMode::ARRAY;
  notes.stored = true;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder input;
  for (int root = 0; root < roots; root++) {
    std::string items, colors, texts, materials;
    for (int child = 0; child < children; child++) {
      auto color = "color" + std::to_string(child);
      auto material = "material" + std::to_string(child);
      std::string text = "a stored item description " + std::to_string(child);
      if (child) { items += ','; colors += ','; texts += ','; materials += ','; }
      items += "{\"color_s\":\"" + color + "\",\"text_w\":\"" + text
          + "\",\"parts_nested\":[{\"material_s\":\"" + material + "\"}]}";
      colors += "\"" + color + "\"";
      texts += "\"" + text + "\"";
      materials += "\"" + material + "\"";
    }
    std::string json = "{\"id\":\"" + std::to_string(root) + "\",\"items_nested\":[" + items
        + "],\"colors_ss\":[" + colors + "],\"notes_w\":[" + texts + "],\"materials_ss\":[" + materials + "]}";
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit();
  ASSERT_TRUE(helper.submit(input).success);
  std::vector<std::string> fields;
  switch (selection) {
    case NestedSelection::WHOLE: fields = {"items_nested"}; break;
    case NestedSelection::FIELD: fields = {"items_nested.color_s"}; break;
    case NestedSelection::DEEP: fields = {"items_nested.parts_nested.material_s"}; break;
    case NestedSelection::OWNER: fields = {"color_s", "/id"}; break;
    case NestedSelection::FLAT: fields = {"colors_ss", "notes_w", "materials_ss"}; break;
  }
  // One response batch holds at most 256 rows.
  int limit = large ? (selection == NestedSelection::OWNER ? 256 : 1) : 100;
  std::optional<BenchmarkReadIndex> benchmarkReads;
  if (selection == NestedSelection::OWNER && !benchmarkReadMode().empty()) {
    benchmarkReads.emplace(*helper.getIndexWriter());
  }
  int64_t fp = -1;
  for (auto _ : state) {
    auto req = localReq(helper.getSearchEngine());
    if (benchmarkReads) req->reader = benchmarkReads->reader();
    auto& op = req->collection("retrieval_nested").topDocs("q").allQuery()
        .fields(std::span<const std::string>(fields)).documentFormat(format).limit(limit).batchSize(limit);
    if (selection == NestedSelection::OWNER) op.rawOp().domain.emplace().to = "items_nested";
    req->execute(false);
    ASSERT_OK(req);
    const auto* docs = req->docList("q");
    ASSERT_NE(nullptr, docs);
    ASSERT_EQ(std::min(limit, selection == NestedSelection::OWNER ? roots * children : roots), docs->row_count);
    auto value = fingerprintDocList(*docs);
    benchmark::DoNotOptimize(docs);
    if (fp != -1) { ASSERT_EQ(fp, value); }
    fp = value;
  }
  if (benchmarkReads && !benchmarkReads->stayedWarm()) state.SkipWithError("cache fetched during warm measurement");
  state.counters["fp"] = fp;
  state.counters["children"] = children;
  state.counters["rate"] = benchmark::Counter(state.iterations(), benchmark::Counter::kIsRate);
}

template<class Request>
static void measurePage(benchmark::State& state, const Request& request) {
#ifdef __linux__
  PerfCounts counts;
  bool active = counts.start();
#endif
  for (auto _ : state) {
    auto req = request();
    benchmark::DoNotOptimize(req->docList());
  }
#ifdef __linux__
  if (active) {
    auto sample = counts.stop();
    if (sample.running) state.counters["instructions/request"] = sample.instructions * sample.scale() / state.iterations();
  }
#endif
}

template<class Request>
static void measurePage(benchmark::State& state, const BenchmarkReadIndex& index, const Request& request) {
  measurePage(state, [&] { return request(index.reader()); });
  if (!index.stayedWarm()) state.SkipWithError("cache fetched during warm measurement");
}

using OrdFixtureFormat = OrdColWriter::FormatOverride;

static constexpr int32_t stringShapeDocs = 49160;

static int32_t stringShapePageIndex(int32_t doc, bool shuffled) {
  if (!shuffled) return doc;
  return ((doc / 10 * 2399) % (stringShapeDocs / 10)) * 10 + doc % 10;
}

static bool stringShapePresent(std::string_view field, int32_t doc) {
  if (field == "rank_low") return doc % 10 == 0;
  if (field == "rank_near") return (doc % 100 * 37) % 100 < 49;
  if (field == "rank_half") return doc % 10 < 5;
  if (field == "tags_array") return doc % 10 == 0;
  return true;
}

static void buildStringShape(CollectionHelper& helper, OrdFixtureFormat format) {
  if (helper.indexMatchesShape(std::array{stringShapeDocs})) return;
  helper.clear();
  SchemaBuilder schema;
  for (auto name : {"rank_low", "rank_near", "rank_half", "tags_set", "tags_array"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::STRING;
    field.column = true;
    if (std::string_view(name) == "tags_set") field.multi = api::FieldDef::MultiMode::SET;
    if (std::string_view(name) == "tags_array") field.multi = api::FieldDef::MultiMode::ARRAY;
  }
  schema.set(helper.collection());
  std::vector<Doc> docs;
  docs.reserve(stringShapeDocs);
  for (int32_t doc = 0; doc < stringShapeDocs; ++doc) {
    auto id = std::format("{:05}", doc);
    int32_t shuffled = stringShapePageIndex(doc, true);
    auto row = flatdoc("id", id, "cluster10_s", doc < 10 ? "yes" : "no",
                       "cluster100_s", doc < 100 ? "yes" : "no",
                       "shuffle10_s", shuffled < 10 ? "yes" : "no",
                       "shuffle100_s", shuffled < 100 ? "yes" : "no",
                       "num_i", (int64_t)(doc % 1024), "label_s", id.substr(0, 2));
    if (stringShapePresent("rank_low", doc)) row.emplace_back("rank_low", doc ? id : std::string());
    if (stringShapePresent("rank_near", doc)) {
      row.emplace_back("rank_near", std::format("{:05}", doc * 2399 % stringShapeDocs));
    }
    if (stringShapePresent("rank_half", doc)) row.emplace_back("rank_half", id);
    if (format == OrdFixtureFormat::AUTO) {
      row.emplace_back("tags_set", doc % 10 ? vecs("a") : vecs("z", "a", "c", "b"));
      if (stringShapePresent("tags_array", doc)) {
        int32_t count = doc == 0 ? 8193 : doc == 10 ? 1024 : doc % 30 == 0 ? 32 : 4;
        std::vector<std::string> tags;
        for (int32_t i = 0; i < count; ++i) tags.push_back(std::to_string((i & 1) ? 1 : (doc + 17) % 731));
        row.emplace_back("tags_array", std::move(tags));
      }
    }
    docs.push_back(std::move(row));
  }
  auto previous = OrdColWriter::setFormatOverrideForTests(format);
  auto restore = scope_guard([&] { OrdColWriter::setFormatOverrideForTests(previous); });
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
}

static void BM_FieldLoad(benchmark::State& state, const char* name, OrdFixtureFormat encoding,
                         bool shuffled, bool mixed, api::DocFormat format, int32_t hits) {
  auto suffix = encoding == OrdFixtureFormat::DIRECT ? "direct" :
      encoding == OrdFixtureFormat::PREDICTED ? "predicted" : "auto";
  CollectionHelper helper(std::string("bench_string_shapes_") + suffix);
  buildStringShape(helper, encoding);
  auto writer = helper.getIndexWriter();
  auto direct = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, direct->segments().size());
  auto& postings = direct->segments().front().postingsReader();
  const auto* info = postings.fieldInfo(name);
  ASSERT_TRUE(info && info->ordColumn());
  const auto& ord = *info->ordColumn();
  bool tags = std::string_view(name).starts_with("tags_");
  bool docIndexed = std::string_view(name) == "rank_half";
  ASSERT_EQ(tags, info->endValueRanks().has_value());
  ASSERT_EQ(docIndexed ? field_parts::OrdIndexing::DOC_ID : field_parts::OrdIndexing::RANK, ord.indexing);
  bool predicted = encoding == OrdFixtureFormat::PREDICTED ||
      (encoding == OrdFixtureFormat::AUTO && !tags);
  ASSERT_EQ(predicted ? field_parts::OrdMode::PREDICTED : field_parts::OrdMode::DIRECT, ord.mode);
  DocsReader docs(postings, *info);
  OrdColReader values(postings, *info);
  std::vector<int32_t> selected;
  int32_t present = 0;
  bool differentRank = false;
  std::set<int64_t> blocks;
  int32_t total = 0;
  std::vector<std::vector<std::string>> expectedValues;
  for (int32_t doc = 0; doc < stringShapeDocs; ++doc) {
    bool expected = stringShapePresent(name, doc);
    total += expected;
    if (stringShapePageIndex(doc, shuffled) >= hits) continue;
    selected.push_back(doc);
    auto& row = expectedValues.emplace_back();
    int32_t rank = docs.rankOf(doc);
    ASSERT_EQ(expected, rank >= 0);
    if (!expected) continue;
    ++present;
    differentRank |= rank != doc;
    if (tags) {
      if (std::string_view(name) == "tags_set") {
        row = doc % 10 ? vecs("a") : vecs("a", "b", "c", "z");
      } else {
        int32_t count = doc == 0 ? 8193 : doc == 10 ? 1024 : doc % 30 == 0 ? 32 : 4;
        for (int32_t i = 0; i < count; ++i) row.push_back(std::to_string((i & 1) ? 1 : (doc + 17) % 731));
      }
      auto [begin, end] = values.getStartEndValueRank(rank);
      ASSERT_EQ(row.size(), end - begin);
      for (auto i = begin / values.BLOCK_SIZE; i <= (end - 1) / values.BLOCK_SIZE; ++i) blocks.insert(i);
    } else {
      row.push_back(std::string_view(name) == "rank_near" ? std::format("{:05}", doc * 2399 % stringShapeDocs) :
                    doc == 0 && std::string_view(name) == "rank_low" ? std::string() : std::format("{:05}", doc));
      blocks.insert((docIndexed ? doc : rank) / values.BLOCK_SIZE);
    }
  }
  ASSERT_EQ(total, info->docsWithField);
  ASSERT_EQ((size_t)hits, selected.size());
  std::string_view field(name);
  size_t expectedBlocks = 1;
  int32_t expectedPresent = hits;
  if (field == "rank_low") {
    expectedBlocks = shuffled ? 2 : 1;
    expectedPresent = hits / 10;
  } else if (field == "rank_near") {
    expectedBlocks = shuffled ? 3 : 1;
    expectedPresent = shuffled ? 51 : 6;
  } else if (field == "rank_half") {
    expectedBlocks = 4;
    expectedPresent = 50;
  } else if (field == "tags_array") {
    expectedBlocks = 7;
    expectedPresent = 10;
  }
  ASSERT_EQ(expectedPresent, present);
  ASSERT_EQ(field != "tags_set" && !(hits == 10 && field == "rank_low"), differentRank);
  ASSERT_EQ(expectedBlocks, blocks.size());
  auto metadata = info->ordBlockMetadata(postings.maxDoc());
  uint8_t maxWidth = 0;
  if (predicted) {
    auto table = postings.core().slice(metadata, PartKind::COLUMN_INDEX);
    for (auto block : blocks) {
      OrdColumnFormat::PredictedBlockInfo record;
      memcpy(&record, table.data() + block * sizeof(record), sizeof(record));
      if (field == "rank_low") {
        ASSERT_EQ(0, record.bits);
      } else {
        ASSERT_EQ(15, record.bits);
      }
      maxWidth = std::max(maxWidth, record.bits);
    }
  }

  BenchmarkReadIndex index(*writer);
  std::vector<std::string> fields = {name};
  if (mixed) fields.insert(fields.end(), {"id", "num_i", "label_s"});
  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    const char* page = shuffled ? (hits == 10 ? "shuffle10_s" : "shuffle100_s") :
                                 (hits == 10 ? "cluster10_s" : "cluster100_s");
    req->topDocs().matchQuery(page, "yes").fields(fields).limit(hits).documentFormat(format);
    req->execute(-2);
    return req;
  };
  auto extract = [&](const api::DocList& list) {
    std::vector<std::vector<std::string_view>> rows;
    if (format == api::DocFormat::ROWS) {
      for (const auto& row : list.docs) {
        auto* entry = row.fields.find(name);
        if (!entry) rows.emplace_back();
        else if (tags) {
          auto v = std::get<api::ArrStr>((*entry)->kind).v;
          rows.emplace_back(v.begin(), v.end());
        } else rows.push_back({std::get<std::string_view>((*entry)->kind)});
      }
    } else if (tags) {
      for (const auto& row : std::get<api::ArrArrStr>(list.columns.at(name).kind).v) {
        rows.emplace_back(row.v.begin(), row.v.end());
      }
    } else {
      const auto& col = std::get<api::ColStr>(list.columns.at(name).kind);
      for (auto v : col.v) rows.push_back(v == col.missing_val ? std::vector<std::string_view>() :
                                                               std::vector<std::string_view>{v});
    }
    return rows;
  };
  {
    auto expected = request(direct);
    auto actual = request(index.reader());
    ASSERT_OK(expected);
    ASSERT_OK(actual);
    auto assertPage = [&](const api::DocList& page) {
      auto rows = extract(page);
      ASSERT_EQ(expectedValues.size(), rows.size());
      for (size_t i = 0; i < rows.size(); ++i) {
        ASSERT_TRUE(std::ranges::equal(expectedValues[i], rows[i]));
        if (!mixed) continue;
        auto id = std::format("{:05}", selected[i]);
        auto label = id.substr(0, 2);
        if (format == api::DocFormat::ROWS) {
          const auto& fields = page.docs[i].fields;
          ASSERT_EQ(id, std::get<std::string_view>((*fields.find("id"))->kind));
          ASSERT_EQ(label, std::get<std::string_view>((*fields.find("label_s"))->kind));
          ASSERT_EQ(selected[i] % 1024, std::get<int64_t>((*fields.find("num_i"))->kind));
        } else {
          ASSERT_EQ(id, std::get<api::ColStr>(page.columns.at("id").kind).v[i]);
          ASSERT_EQ(label, std::get<api::ColStr>(page.columns.at("label_s").kind).v[i]);
          ASSERT_EQ(selected[i] % 1024, std::get<api::ColInt>(page.columns.at("num_i").kind).v[i]);
        }
      }
    };
    assertPage(*expected->docList());
    assertPage(*actual->docList());
  }
  if (field == "rank_low" && hits == 10 && encoding == OrdFixtureFormat::DIRECT) {
    for (const auto& view : {direct, index.reader()}) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = view;
      req->topDocs().matchQuery("cluster100_s", "yes").fields(fields).offset(10).limit(10).documentFormat(format);
      req->execute(-2);
      ASSERT_OK(req);
      auto rows = extract(*req->docList());
      ASSERT_EQ(10u, rows.size());
      ASSERT_EQ(1u, rows[0].size());
      ASSERT_EQ("00010", rows[0][0]);
      for (size_t i = 1; i < rows.size(); ++i) ASSERT_TRUE(rows[i].empty());
    }
  }
  state.counters["present_rows"] = present;
  state.counters["encoded_blocks"] = blocks.size();
  state.counters["predicted"] = predicted;
  state.counters["selected_max_residual_bits"] = maxWidth;
  state.counters["prediction_bytes"] = metadata.bytes;
  state.counters["payload_bytes"] = ord.valuesBytes;
  measurePage(state, index, request);
}

// Retrieval-only source measurements. Build outside timing and verify every warm repeat.
static void BM_ColdRankPage(benchmark::State& state, OrdFixtureFormat encoding, const char* field,
                            bool wide, bool mixed, bool mappedDictionary = false) {
  if (luxir::unit_tests) {
    state.SkipWithMessage("cold rank source matrix runs in benchmark mode");
    return;
  }
  int32_t segments = (int32_t)state.range(0);
  int32_t segmentDocs = wide ? 491520 : 49152;
  auto name = std::format("cold_rank_{}_{}", (int)encoding, wide);
  CollectionHelper helper(name);
  auto writer = helper.getIndexWriter();
  std::vector<int32_t> shape(10, segmentDocs);
  if (!helper.indexMatchesShape(shape)) {
    helper.clear();
    writer = helper.getIndexWriter();
    writer->setMergeFactor(32);
    writer->perInverterRamBytes = 512ULL << 20;
    auto previous = OrdColWriter::setFormatOverrideForTests(encoding);
    auto restore = scope_guard([&] { OrdColWriter::setFormatOverrideForTests(previous); });
    std::vector<Doc> docs;
    docs.reserve(segmentDocs);
    for (int32_t doc = 0; doc < segmentDocs; ++doc) {
      auto row = flatdoc("id", std::to_string(doc));
      if (doc % 4 == 0) {
        int32_t key = (doc / 4 * 2399) % (segmentDocs / 4);
        SplitMix64 random(key);
        row.emplace_back("small_s", std::format("{:04}", key % 1024));
        auto term = std::format("{:05}-{:016x}{:016x}", key, random(), random());
        if (wide) std::format_to(std::back_inserter(term), "{:016x}{:016x}", random(), random());
        row.emplace_back("large_s", std::move(term));
      }
      docs.push_back(std::move(row));
    }
    for (int32_t segment = 0; segment < 10; ++segment) {
      for (int32_t doc = 0; doc < segmentDocs; ++doc) docs[doc][0].val = std::to_string(segment * segmentDocs + doc);
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto source = std::shared_ptr<Directory>(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(10u, direct->segments().size());
  auto& oracle = direct->segments().front().postingsReader();
  auto& info = *oracle.fieldInfo(field);
  bool dense = std::string_view(field) == "id";
  bool predicted = encoding == OrdFixtureFormat::PREDICTED;
  ASSERT_EQ(predicted, info.ordColumn()->mode == field_parts::OrdMode::PREDICTED);
  ASSERT_FALSE(info.endValueRanks());
  if (!dense) {
    ASSERT_EQ(field_parts::OrdIndexing::RANK, info.ordColumn()->indexing);
    ASSERT_EQ(std::string_view(field) == "small_s",
              retrieval::demandWholeDictionary(info.terms()->dictionaryBlocks(), info.termBlockOffsets()));
    ASSERT_EQ(!wide || std::string_view(field) == "small_s", info.termBlockOffsets().bytes <= retrieval::WHOLE_OFFSETS_BYTES);
  }

  std::vector<segdoc> hits;
  std::array<RowIndex, 10> order;
  std::iota(order.begin(), order.end(), 0);
  for (int32_t i = 0; i < 10; ++i) hits.emplace_back(i * segments / 10, segmentDocs / 3 + i * 640);
  auto project = [&](const auto& index, bool cached) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    ReadFrameBinding binding({&req->readScope, &req->control});
    RetrievalBatch batch(*req);
    std::array<std::string_view, 20> values{};
    std::array<uint8_t, 20> present{};
    size_t output = 0;
    for (auto fieldName : {mixed ? "id" : field, mixed ? field : ""}) {
      if (!*fieldName) break;
      auto& type = *index->schema()->getFieldTypePtr(fieldName);
      for (int32_t segment = 0; segment < segments; ++segment) {
        auto selected = std::span(order).subspan(segment * 10 / segments, 10 / segments);
        auto* record = index->segments()[segment].postingsReader().fieldInfo(fieldName);
        auto target = std::span(values).subspan(output, 10);
        if (cached) {
          loadCachedStrColForSegment(*req, *index, record, type, selected, hits, target, {}, present.data() + output,
                                     req->mr, NativeValueOutput(), batch);
        } else {
          loadStrColForSegment(*req, *index, record, type, selected, hits, target, {}, present.data() + output,
                               req->mr, NativeValueOutput());
        }
      }
      output += 10;
    }
    batch.resolve();
    EXPECT_EQ(0u, req->readPinnedBytes());
    EXPECT_TRUE(std::ranges::all_of(std::span(present).first(output), [](uint8_t flag) { return flag == 1; }));
    return std::vector<std::string>(values.begin(), values.begin() + output);
  };
  auto expected = project(direct, false);

  class SourceDirectory : public StrictDirectory {
    std::string mapped;
  public:
    SourceDirectory(std::shared_ptr<Directory> source, std::shared_ptr<StrictStorageCounters> counts, std::string mapped)
        : StrictDirectory(std::move(source), std::move(counts), StrictWholeFiles::DENY), mapped(std::move(mapped)) {}
    std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options) override {
      return name == mapped ? delegate->openFile(name, options) : StrictDirectory::openFile(name, options);
    }
  };
  std::string mapped;
  if (mappedDictionary) {
    auto file = info.terms()->dictionaryBlocks().location.filenum();
    ASSERT_NE(file, info.ordColumn()->location.filenum());
    ASSERT_NE(file, info.docsBitmap().location.filenum());
    mapped = Postings::getIndexFileName(oracle.core().segmentName(), file);
  }
  uint64_t waves = 0, waits = 0, calls = 0, ops = 0, bytes = 0;
  for (auto _ : state) {
    state.PauseTiming();
    auto old = std::exchange(StrictStorageCounters::productionEngine, true);
    auto counts = std::make_shared<StrictStorageCounters>(4096, 1.0);
    StrictStorageCounters::productionEngine = old;
    SourceDirectory directory(source, counts, mapped);
    auto cached = std::make_shared<IndexReader>(directory, snapshot);
    uint64_t beforeCalls = counts->sourceCalls(), beforeOps = counts->sourceReads(), beforeBytes = counts->sourceBytes();
    std::vector<uint64_t> submitted;
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
      submitted.push_back(counts->sourceReads());
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("retrievalReadWave"); });
    state.ResumeTiming();
    auto actual = project(cached, true);
    state.PauseTiming();
    EXPECT_EQ(expected, actual);
    waves += submitted.size();
    submitted.push_back(counts->sourceReads());
    waits += std::ranges::count_if(submitted | std::views::pairwise, [](const auto& pair) {
      return std::get<0>(pair) != std::get<1>(pair);
    });
    calls += counts->sourceCalls() - beforeCalls;
    ops += counts->sourceReads() - beforeOps;
    bytes += counts->sourceBytes() - beforeBytes;
    auto warmCalls = counts->sourceCalls(), warmBytes = counts->sourceBytes();
    EXPECT_EQ(expected, project(cached, true));
    EXPECT_EQ(warmCalls, counts->sourceCalls());
    EXPECT_EQ(warmBytes, counts->sourceBytes());
    state.ResumeTiming();
  }
  state.counters["waves"] = (double)waves / state.iterations();
  state.counters["waits"] = (double)waits / state.iterations();
  state.counters["source_calls"] = (double)calls / state.iterations();
  state.counters["source_ops"] = (double)ops / state.iterations();
  state.counters["source_bytes"] = (double)bytes / state.iterations();
}

#define COLD_RANK(Name, Mode, Field, Wide, Mixed) \
  LUXIR_BENCHMARK_CAPTURE(BM_ColdRankPage, Name, OrdFixtureFormat::Mode, Field, Wide, Mixed, false)->Arg(1)->Arg(10)
COLD_RANK(direct_small, DIRECT, "small_s", false, false);
COLD_RANK(direct_offsets, DIRECT, "large_s", false, false);
COLD_RANK(direct_wide, DIRECT, "large_s", true, false);
COLD_RANK(predicted_small, PREDICTED, "small_s", false, false);
COLD_RANK(predicted_offsets, PREDICTED, "large_s", false, false);
COLD_RANK(predicted_wide, PREDICTED, "large_s", true, false);
#undef COLD_RANK
LUXIR_BENCHMARK_CAPTURE(BM_ColdRankPage, predicted_mapped_dictionary,
    OrdFixtureFormat::PREDICTED, "large_s", true, false, true)->Arg(1);
LUXIR_BENCHMARK_CAPTURE(BM_ColdRankPage, direct_dense_control,
    OrdFixtureFormat::DIRECT, "id", false, false, false)->Arg(10);
LUXIR_BENCHMARK_CAPTURE(BM_ColdRankPage, direct_mixed,
    OrdFixtureFormat::DIRECT, "small_s", false, true, false)->Arg(10);
LUXIR_BENCHMARK_CAPTURE(BM_ColdRankPage, predicted_dense_control,
    OrdFixtureFormat::PREDICTED, "id", false, false, false)->Arg(10);
LUXIR_BENCHMARK_CAPTURE(BM_ColdRankPage, predicted_mixed,
    OrdFixtureFormat::PREDICTED, "large_s", false, true, false)->Arg(10);
LUXIR_BENCHMARK_CAPTURE(BM_ColdRankPage, predicted_wide_mixed,
    OrdFixtureFormat::PREDICTED, "large_s", true, true, false)->Arg(10);

static constexpr int32_t directArrayDocsPerSegment = 196608;
static constexpr int32_t directArrayColdHit = 17884;
static constexpr int32_t predictedArraySparseColdHit = directArrayColdHit + (int32_t)screaming::BitSet::BUCKET_SIZE;
static constexpr std::array directArrayFieldNames{"dense0", "dense1", "dense2", "sparse0", "sparse1", "sparse2"};

enum class ColdArrayEncoding { DIRECT, ZERO, RESIDUAL };

static void prepareColdDirectArrays(CollectionHelper& helper, int tier, std::span<const int32_t> shape,
                                    ColdArrayEncoding encoding = ColdArrayEncoding::DIRECT) {
  helper.getIndexWriter()->setMergeFactor(32);
  if (helper.indexMatchesShape(shape)) return;
  constexpr auto docsPerSegment = directArrayDocsPerSegment;
  constexpr auto names = directArrayFieldNames;
  auto vocabulary = std::array{257, 16381, 100003}[tier];
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(32);
  writer->perInverterRamBytes = 512ULL << 20;
  SchemaBuilder schema;
  for (auto name : names) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::STRING;
    field.multi = api::FieldDef::MultiMode::ARRAY;
    field.column = true;
  }
  schema.set(helper.collection());
  auto format = encoding == ColdArrayEncoding::DIRECT ? OrdFixtureFormat::DIRECT : OrdFixtureFormat::PREDICTED;
  auto saved = OrdColWriter::setFormatOverrideForTests(format);
  auto restore = scope_guard([&] { OrdColWriter::setFormatOverrideForTests(saved); });
  std::vector<std::string> terms;
  for (int32_t key = 0; key < vocabulary; ++key) {
    SplitMix64 random(key);
    terms.push_back(std::format("{:06}-{:016x}{:016x}", key, random(), random()));
  }
  std::vector<Doc> docs;
  docs.reserve(docsPerSegment);
  std::array<uint64_t, names.size()> written{};
  for (int32_t doc = 0; doc < docsPerSegment; ++doc) {
    auto row = flatdoc("id", std::to_string(doc));
    for (size_t i = 0; i < names.size(); ++i) {
      int32_t stride = i < 3 ? 1 : 4;
      if (doc % stride) continue;
      int32_t selectedDoc = encoding != ColdArrayEncoding::DIRECT && stride == 4
          ? predictedArraySparseColdHit : directArrayColdHit;
      auto rank = doc / stride;
      SplitMix64 random(rank + i * 51);
      bool terminal = rank >= docsPerSegment / stride - 4096;
      auto size = terminal ? 2 : 2 + random() % 4;
      if (tier == 2 && stride == 4 && doc != selectedDoc && !terminal) size += 4;
      if (encoding != ColdArrayEncoding::DIRECT && doc == selectedDoc) size = 4;
      // Move selected zero-width records away from the adjacent end table.
      if (encoding == ColdArrayEncoding::ZERO && doc < 4096 && i % 3 == 0) size += stride * 160;
      std::vector<std::string> values;
      for (size_t j = 0; j < size; ++j) {
        uint64_t key = (rank * 2399 + j * 2137) % vocabulary;
        if (encoding == ColdArrayEncoding::ZERO) {
          auto at = written[i]++;
          auto block = at / OrdColReader::BLOCK_SIZE;
          if ((uint32_t)vocabulary <= OrdColReader::BLOCK_SIZE) {
            key = block % vocabulary;
          } else {
            auto base = std::min(block * OrdColReader::BLOCK_SIZE % vocabulary,
                                 (uint64_t)vocabulary - OrdColReader::BLOCK_SIZE);
            key = base + at % OrdColReader::BLOCK_SIZE;
          }
        }
        values.push_back(terms[key]);
      }
      row.emplace_back(names[i], std::move(values));
    }
    docs.push_back(std::move(row));
  }
  for (int32_t segment = 0; segment < (int32_t)shape.size(); ++segment) {
    for (int32_t doc = 0; doc < docsPerSegment; ++doc) docs[doc][0].val = std::to_string(segment * docsPerSegment + doc);
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
}

static void BM_ColdDirectArrays(benchmark::State& state, int tier, bool sparse,
                               ColdArrayEncoding encoding = ColdArrayEncoding::DIRECT) {
  if (luxir::unit_tests) {
    state.SkipWithMessage("cold physical array matrix runs in benchmark mode");
    return;
  }
  const char* chunkSetting = std::getenv("LUXIR_ARRAY_COLD_CHUNK");
  uint64_t chunk = chunkSetting ? std::stoull(chunkSetting) : 4096;
  int32_t fields = (int32_t)state.range(0);
  int32_t segments = (int32_t)state.range(1);
  // The middle sparse container is separated from the end table and the bitmap tail.
  int32_t selectedDoc = encoding != ColdArrayEncoding::DIRECT && sparse ? predictedArraySparseColdHit : directArrayColdHit;
  constexpr auto names = directArrayFieldNames;
  std::string name = encoding == ColdArrayEncoding::DIRECT
      ? (tier == 2 ? "cold_direct_array_2_wide" : std::format("cold_direct_array_{}", tier))
      : std::format("cold_physical_predicted_array_{}_{}", (int)encoding, tier);
  CollectionHelper helper(name);
  std::array<int32_t, 10> shape;
  shape.fill(directArrayDocsPerSegment);
  prepareColdDirectArrays(helper, tier, shape, encoding);
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto source = std::shared_ptr<Directory>(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(shape.size(), direct->segments().size());
  std::vector<segdoc> hits;
  std::vector<RowIndex> rows;
  std::vector<ReadExtent> predictionTables;
  for (int32_t segment = 0; segment < segments; ++segment) {
    hits.emplace_back(segment, selectedDoc);
    rows.push_back((RowIndex)segment);
    for (int32_t f = 0; f < fields; ++f) {
      auto& reader = direct->segments()[segment].postingsReader();
      const auto& field = *reader.fieldInfo(names[(sparse ? 3 : 0) + f]);
      bool predicted = encoding != ColdArrayEncoding::DIRECT;
      ASSERT_EQ(predicted ? field_parts::OrdMode::PREDICTED : field_parts::OrdMode::DIRECT, field.ordColumn()->mode);
      ASSERT_TRUE(field.endValueRanks());
      if (predicted) {
        OrdColReader::Points points(field, reader.core(), reader.maxDoc());
        predictionTables.push_back(reader.core().part(points.metadataSlice(), PartKind::COLUMN_INDEX).whole().extent());
        auto records = points.bindMetadata(reader.core().slice(points.metadataSlice(), PartKind::COLUMN_INDEX));
        DocsReader present(reader, field);
        auto ends = MonoReader::openEndValueRanks(reader, field);
        auto [first, end] = ends.valuesAt(present.rankOf(selectedDoc));
        for (uint64_t block = first / OrdColReader::BLOCK_SIZE; block <= (uint64_t)(end - 1) / OrdColReader::BLOCK_SIZE; ++block) {
          ASSERT_EQ(encoding == ColdArrayEncoding::ZERO, records.blockAt(block).record().bits == 0);
        }
      }
      ASSERT_EQ(sparse, (bool)field.docsBitmap());
      ASSERT_EQ(tier == 0, retrieval::demandWholeDictionary(field.terms()->dictionaryBlocks(), field.termBlockOffsets()));
      ASSERT_EQ(tier < 2, field.termBlockOffsets().bytes <= retrieval::WHOLE_OFFSETS_BYTES);
    }
  }
  auto project = [&](const auto& index, bool cached) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    ReadFrameBinding binding({&req->readScope, &req->control});
    RetrievalBatch batch(*req);
    std::vector<std::vector<api::ArrStr>> values(fields, std::vector<api::ArrStr>(hits.size()));
    for (int32_t f = 0; f < fields; ++f) {
      auto name = names[(sparse ? 3 : 0) + f];
      auto& type = *index->schema()->getFieldTypePtr(name);
      for (int32_t segment = 0; segment < segments; ++segment) {
        auto selected = std::span(rows).subspan(segment, 1);
        auto* field = index->segments()[segment].postingsReader().fieldInfo(name);
        if (cached) {
          loadCachedStrColForSegment(*req, *index, field, type, selected, hits, {}, values[f], nullptr,
                                     req->mr, NativeValueOutput(), batch);
        } else {
          loadStrColForSegment(*req, *index, field, type, selected, hits, {}, values[f], nullptr,
                               req->mr, NativeValueOutput());
        }
      }
    }
    batch.resolve();
    EXPECT_EQ(0u, req->readPinnedBytes());
    std::vector<std::vector<std::string>> output;
    for (const auto& field : values) for (const auto& hit : field) output.emplace_back(hit.v.begin(), hit.v.end());
    return output;
  };
  class DelayedDirectory : public DelegatingDirectory {
  public:
    using DelegatingDirectory::DelegatingDirectory;
    std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options) override {
      auto read = delegate->openSource(name, options);
      if (!read) return {};
      return std::make_shared<DelayingReadSource>(std::move(read),
          ReadDelay{.latency = std::chrono::microseconds(75), .concurrency = 4});
    }
  };
  auto cachedSource = source;
  if (std::getenv("LUXIR_ARRAY_COLD_DELAY")) cachedSource = std::make_shared<DelayedDirectory>(source);
  auto expected = project(direct, false);
  size_t selectedValues = 0;
  for (const auto& hit : expected) selectedValues += hit.size();
  // Each value could name a different dictionary block.
  ASSERT_LE(selectedValues, 128u);
  uint64_t waits = 0, calls = 0, ops = 0, bytes = 0;
  auto* ticket = std::getenv("LUXIR_BENCH_HEADROOM");
  bool headroom = ticket && std::string_view(ticket) == "1";
  bool trace = std::getenv("LUXIR_ARRAY_COLD_TRACE");
  for (auto _ : state) {
    state.PauseTiming();
    auto old = std::exchange(StrictStorageCounters::productionEngine, true);
    auto counts = std::make_shared<StrictStorageCounters>(chunk, 1., headroom);
    StrictStorageCounters::productionEngine = old;
    std::vector<uint64_t> submissions;
    if (trace) counts->observeChecks([&](std::string_view file, ReadExtent extent, PartKind kind) {
      std::fprintf(stderr, "check %zu %u %.*s %llu+%llu\n", submissions.size(), (unsigned)kind,
          (int)file.size(), file.data(), (unsigned long long)extent.offset(), (unsigned long long)extent.length());
    });
    StrictDirectory directory(cachedSource, counts, StrictWholeFiles::DENY);
    auto index = std::make_shared<IndexReader>(directory, snapshot);
    bool joins = headroom && tier < 2;
    if (joins) for (const auto& segment : std::span(index->segments()).first(segments)) {
      auto& reader = segment.postingsReader();
      for (int32_t f = 0; f < fields; ++f) {
        const auto& record = *reader.fieldInfo(names[(sparse ? 3 : 0) + f]);
        auto table = record.termBlockOffsets();
        auto blocks = record.terms()->dictionaryBlocks();
        auto part = tier == 0 ? field_parts::Slice{blocks.location, blocks.bytes + table.bytes} : table;
        joins &= ReadScopeAccess::fitsOneChunk(reader.core().part(part,
            tier == 0 ? PartKind::TERM_BLOCKS : PartKind::TERM_OFFSETS).whole());
      }
    }
    const std::array start{counts->sourceCalls(), counts->sourceReads(), counts->sourceBytes()};
    size_t lastPrediction = 0;
    size_t firstPayload = 0;
    counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
      for (const auto& read : reads) {
        if (trace) std::fprintf(stderr, "submit %zu %u %llu+%llu\n", submissions.size(), (unsigned)read.kind,
            (unsigned long long)read.extent.offset(), (unsigned long long)read.extent.length());
        if (read.kind == PartKind::COLUMN_INDEX && std::ranges::any_of(predictionTables, [&](ReadExtent table) {
          return table.fileSize() == read.extent.fileSize() && table.offset() <= read.extent.offset() &&
                 table.end() >= read.extent.end();
        })) lastPrediction = submissions.size();
        if (read.kind == PartKind::COLUMN && !firstPayload) firstPayload = submissions.size();
      }
    });
    auto clear = scope_guard([&] {
      counts->observeChecks({});
      counts->observeRounds({});
    });
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
      submissions.push_back(counts->sourceReads());
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("retrievalReadWave"); });
    state.ResumeTiming();
    auto actual = project(index, true);
    state.PauseTiming();
    EXPECT_EQ(expected, actual);
    submissions.push_back(counts->sourceReads());
    auto active = std::ranges::count_if(submissions | std::views::pairwise, [](auto pair) {
      return std::get<0>(pair) != std::get<1>(pair);
    });
    int extra = !joins && tier < 2 ? 1 : 0;
    int residual = encoding == ColdArrayEncoding::RESIDUAL ? 1 : 0;
    // The 4 KiB layout separates the bitmap, ends, ordinals and dictionary dependencies.
    if (chunk == 4096) {
      EXPECT_EQ(3 + tier + extra + residual + (sparse ? 2 : 0), active);
    }
    if (encoding == ColdArrayEncoding::ZERO) {
      EXPECT_EQ(0u, firstPayload);
    }
    if (encoding == ColdArrayEncoding::RESIDUAL && lastPrediction && firstPayload) {
      EXPECT_LT(lastPrediction, firstPayload);
    }
    waits += active;
    calls += counts->sourceCalls() - start[0];
    ops += counts->sourceReads() - start[1];
    bytes += counts->sourceBytes() - start[2];
    auto warm = counts->sourceCalls();
    EXPECT_EQ(expected, project(index, true));
    EXPECT_EQ(warm, counts->sourceCalls());
    state.ResumeTiming();
  }
  state.counters["waits"] = (double)waits / state.iterations();
  state.counters["source_calls"] = (double)calls / state.iterations();
  state.counters["source_ops"] = (double)ops / state.iterations();
  state.counters["source_bytes"] = (double)bytes / state.iterations();
}

#define COLD_ARRAY(Name, Tier, Sparse, ...) \
  LUXIR_BENCHMARK_CAPTURE(BM_ColdDirectArrays, Name, Tier, Sparse __VA_OPT__(,) __VA_ARGS__)->ArgsProduct({{1, 3}, {1, 2, 10}})
COLD_ARRAY(dense_small, 0, false);
COLD_ARRAY(dense_offsets, 1, false);
COLD_ARRAY(dense_wide, 2, false);
COLD_ARRAY(sparse_small, 0, true);
COLD_ARRAY(sparse_offsets, 1, true);
COLD_ARRAY(sparse_wide, 2, true);
COLD_ARRAY(dense_small_zero, 0, false, ColdArrayEncoding::ZERO);
COLD_ARRAY(dense_offsets_zero, 1, false, ColdArrayEncoding::ZERO);
COLD_ARRAY(dense_wide_zero, 2, false, ColdArrayEncoding::ZERO);
COLD_ARRAY(sparse_small_zero, 0, true, ColdArrayEncoding::ZERO);
COLD_ARRAY(sparse_offsets_zero, 1, true, ColdArrayEncoding::ZERO);
COLD_ARRAY(sparse_wide_zero, 2, true, ColdArrayEncoding::ZERO);
COLD_ARRAY(dense_small_residual, 0, false, ColdArrayEncoding::RESIDUAL);
COLD_ARRAY(dense_offsets_residual, 1, false, ColdArrayEncoding::RESIDUAL);
COLD_ARRAY(dense_wide_residual, 2, false, ColdArrayEncoding::RESIDUAL);
COLD_ARRAY(sparse_small_residual, 0, true, ColdArrayEncoding::RESIDUAL);
COLD_ARRAY(sparse_offsets_residual, 1, true, ColdArrayEncoding::RESIDUAL);
COLD_ARRAY(sparse_wide_residual, 2, true, ColdArrayEncoding::RESIDUAL);
#undef COLD_ARRAY

static void BM_IdPage(benchmark::State& state, int hits, int suffixBytes, bool clustered = false, bool directColumn = false,
                      bool residual = false, bool forcePoints = false,
                      unsigned threads = 0, bool reclaim = false, bool countPoints = false) {
  CollectionHelper helper("retrieval_scattered");
  helper.clear();
  std::vector<Doc> docs;
  std::vector<std::string> expected;
  SplitMix64 rng(42);
  constexpr int blockSize = Postings::TERMS_BLOCK_SIZE;
  for (int i = 0; i < 3200; ++i) {
    // The numeric prefix determines ordinals even with an incompressible suffix.
    int key = residual && i % 4 < 2 ? i ^ 1 : i;
    auto id = std::format("id-{:05}", key);
    for (int left = suffixBytes; left > 0; left -= 16) {
      id += std::format("{:016x}", rng()).substr(0, std::min(left, 16));
    }
    int block = i / blockSize;
    bool hit = clustered ? i >= 40 * blockSize && i < 40 * blockSize + hits
                         : i % blockSize == 0 && block % (100 / hits) == 4 % (100 / hits);
    if (hit) expected.push_back(id);
    docs.push_back(flatdoc("id", id, "body_w", hit ? "needle" : "filler"));
  }
  {
    using Settings = OrdColWriterSettings;
    auto previous = Settings::setFormatOverrideForTests(
        directColumn ? Settings::FormatOverride::DIRECT
                     : residual ? Settings::FormatOverride::PREDICTED : Settings::FormatOverride::AUTO);
    auto restore = scope_guard([&] { Settings::setFormatOverrideForTests(previous); });
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  BenchmarkReadIndex index(*helper.getIndexWriter());
  ASSERT_EQ(1u, index.reader()->segments().size());
  const auto& idField = *index.reader()->segments().front().postingsReader().fieldInfo("id");
  ASSERT_EQ(directColumn ? field_parts::OrdMode::DIRECT : field_parts::OrdMode::PREDICTED,
            idField.ordColumn()->mode);
  if (!directColumn) {
    ASSERT_EQ(residual, idField.ordColumn()->valuesBytes != 0);
  }
  state.counters["ordinal_width"] = directColumn ? OrdColumnFormat::directWidth(idField.indexedTotals().numTerms, 1) : 0;
  auto dictionaryBytes = idField.terms()->dictionaryBytes + idField.termBlockOffsets().bytes;
  ASSERT_EQ(100, idField.termBlockCount());
  if (!suffixBytes) { ASSERT_LE(dictionaryBytes, 64 * 1024u); }
  if (suffixBytes == 24) { ASSERT_GT(dictionaryBytes, 64 * 1024u); ASSERT_LE(dictionaryBytes, 128 * 1024u); }
  if (suffixBytes == 56) { ASSERT_GT(dictionaryBytes, 128 * 1024u); ASSERT_LE(dictionaryBytes, 256 * 1024u); }
  if (suffixBytes == 96) { ASSERT_GT(dictionaryBytes, 256 * 1024u); }
  state.counters["id_dictionary_bytes"] = dictionaryBytes;
  state.counters["hit_blocks"] = clustered ? (hits + blockSize - 1) / blockSize : hits;
  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->testForceOrdinalPoints = forcePoints;
    req->topDocs().matchQuery("body_w", "needle").fields({"id"}).limit(hits).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  auto direct = request(helper.getIndexWriter()->snapshots.readers.getReader());
  ASSERT_OK(direct);
  ASSERT_EQ((size_t)hits, expected.size());
  auto directIds = std::get<api::ColStr>(direct->docList()->columns.at("id").kind).v;
  ASSERT_TRUE(std::ranges::equal(expected, directIds));
  auto check = countPoints ? sampleOrdinalPage(state, idField.ordColumn()->valuesBytes, 64 * 1024, [&] {
    return request(index.reader());
  }) : request(index.reader());
  ASSERT_OK(check);
  auto ids = std::get<api::ColStr>(check->docList()->columns.at("id").kind).v;
  ASSERT_TRUE(std::ranges::equal(directIds, ids));
#ifdef __linux__
  if (threads) {
    runThreaded(state, index, request, threads, reclaim);
    return;
  }
#endif
  measurePage(state, index, request);
}

static void BM_ScatteredIds(benchmark::State& state) {
  BM_IdPage(state, 10, 0);
}
LUXIR_BENCHMARK(BM_ScatteredIds);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, scattered10_large, 10, 96);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, scattered100_small, 100, 0);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, scattered100_medium128, 100, 24);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, scattered100_medium256, 100, 56);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, scattered100_large, 100, 96);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, clustered10_small, 10, 0, true);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, clustered100_small, 100, 0, true);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, clustered10_large, 10, 96, true);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, clustered100_large, 100, 96, true);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, direct10_large, 10, 96, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, direct100_small, 100, 0, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, direct100_large, 100, 96, false, true);

namespace {
constexpr int idPageHits = 100;
constexpr int idPageCount = 32;
constexpr int sparseBandBlocks = 1536;

enum class IdCorpus { SMALL, LARGE, MID, SPARSE };

struct IdPageHit {
  int ordinal;
  std::string id;
};

using IdPages = std::array<std::vector<IdPageHit>, idPageCount>;

IdPages buildShuffledIds(CollectionHelper& helper, IdCorpus corpus) {
  bool sparse = corpus == IdCorpus::SPARSE;
  constexpr int blockSize = Postings::TERMS_BLOCK_SIZE;
  int count = sparse ? idPageHits * sparseBandBlocks * blockSize
                     : corpus == IdCorpus::MID ? 16'384 : idPageCount * idPageHits;
  std::vector<int> ordinals(count);
  std::iota(ordinals.begin(), ordinals.end(), 0);
  SplitMix64 rng(42);
  for (int i = count - 1; i > 0; --i) std::swap(ordinals[i], ordinals[rng.rint(i + 1)]);

  IdPages pages;
  std::array<std::string, idPageCount> queries;
  for (int i = 0; i < idPageCount; ++i) queries[i] = std::format("page{}", i);
  constexpr size_t batchSize = 16'384;
  std::vector<Doc> docs;
  docs.reserve(std::min((size_t)count, batchSize));
  int doc = 0;
  for (int shuffled : ordinals) {
    // The whole-dictionary control retains the original lexicographic layout.
    int ordinal = corpus == IdCorpus::SMALL ? doc : shuffled;
    auto id = std::format("id-{:0{}}", ordinal, sparse ? 7 : 5);
    if (corpus == IdCorpus::LARGE || corpus == IdCorpus::MID) {
      for (int j = 0; j < 6; ++j) std::format_to(std::back_inserter(id), "{:016x}", rng());
    } else if (sparse) {
      std::format_to(std::back_inserter(id), "{:08x}", (uint32_t)rng());
    }
    int page = (corpus == IdCorpus::SMALL ? shuffled : doc) % idPageCount;
    if (corpus == IdCorpus::MID && doc >= idPageHits * idPageCount) page = idPageCount;
    ++doc;
    if (sparse) {
      // Each page takes a different block in each band of the packed offset table.
      int inBand = (ordinal / blockSize) % sparseBandBlocks - 512;
      page = ordinal % blockSize == 0 && inBand >= 0 && inBand % 16 == 0 ? inBand / 16 : idPageCount;
    }
    if (page < idPageCount) {
      pages[page].push_back({ordinal, id});
      docs.push_back(flatdoc("id", std::move(id), "body_w", queries[page]));
    } else {
      docs.push_back(flatdoc("id", std::move(id)));
    }
    if (docs.size() == batchSize) {
      if (!helper.indexAll(docs).success) throw std::runtime_error("indexing shuffled ID batch failed");
      docs.clear();
    }
  }
  if (!docs.empty() && !helper.indexAll(docs).success) throw std::runtime_error("indexing shuffled ID tail failed");
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  if (!helper.submit(merge).success) throw std::runtime_error("committing shuffled ID fixture failed");
  return pages;
}

const IdPages& largeIdFixture(CollectionHelper& helper, IdCorpus corpus) {
  // The node owns the index. Only expected pages survive between cells here.
  if (corpus == IdCorpus::SPARSE) {
    static const IdPages sparse = [&] {
      helper.clear();
      return buildShuffledIds(helper, corpus);
    }();
    return sparse;
  }
  static const IdPages mid = [&] {
    helper.clear();
    return buildShuffledIds(helper, corpus);
  }();
  return mid;
}

void BM_ShuffledIds(benchmark::State& state, IdCorpus corpus, int hits, unsigned threads = 0,
                    bool ownPage = false, bool reclaim = false, bool project = true, bool paced = false) {
  bool sparse = corpus == IdCorpus::SPARSE;
  bool mid = corpus == IdCorpus::MID;
  CollectionHelper helper(sparse ? "retrieval_sparse_ids" : mid ? "retrieval_mid_ids" : "retrieval_shuffled_ids");
  IdPages smallPages;
  const IdPages* pages = nullptr;
  if (sparse || mid) {
    pages = &largeIdFixture(helper, corpus);
  } else {
    helper.clear();
    smallPages = buildShuffledIds(helper, corpus);
    pages = &smallPages;
  }
  auto writer = helper.getIndexWriter();
  auto direct = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, direct->segments().size());
  auto& postings = direct->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("id");
  auto dictionary = field.terms()->dictionaryBlocks();
  auto offsets = field.termBlockOffsets();
  state.counters["dictionary_bytes"] = dictionary.bytes;
  state.counters["offset_table_bytes"] = offsets.bytes;
  ASSERT_EQ(corpus == IdCorpus::SMALL, dictionary.bytes + offsets.bytes <= 64 * 1024);
  if (mid) {
    ASSERT_GT(dictionary.bytes, 1024 * 1024u);
    ASSERT_LE(dictionary.bytes + offsets.bytes, 4 * 1024 * 1024u);
  }
  uint64_t chunk = sparse ? 4096 : 64 * 1024;
  BenchmarkReadIndex index(*writer, benchmarkReadMode(), chunk);
  std::array<std::string, idPageCount> queries;
  auto request = [&](const std::shared_ptr<IndexReader>& reader, unsigned page) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery("body_w", queries[page]).fields({project ? "id" : "_score_"})
        .limit(hits).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  MemPool pool;
  TermsEnum terms(pool, postings, field);
  auto addChunks = [&](std::set<uint64_t>& chunks, field_parts::Slice slice) {
    auto extent = postings.core().part(slice, PartKind::CONTROL).whole().extent();
    if (!extent.length()) return;
    auto limit = (extent.offset() + extent.protectedLength() - 1) / chunk;
    for (uint64_t c = extent.offset() / chunk; c <= limit; ++c) chunks.insert(c);
  };
  std::set<int> allBlocks;
  std::set<std::set<int>> pageBlocks;
  unsigned nPages = ownPage ? threads : 1;
  size_t minPayload = SIZE_MAX, minOffsets = SIZE_MAX, minBlocks = SIZE_MAX;
  for (unsigned page = 0; page < nPages; ++page) {
    queries[page] = std::format("page{}", page);
    const auto& expected = (*pages)[page];
    ASSERT_EQ((size_t)idPageHits, expected.size());
    for (const auto& reader : {direct, index.reader()}) {
      auto check = request(reader, page);
      ASSERT_OK(check);
      ASSERT_EQ(hits, check->docList()->row_count);
      if (project) {
        auto ids = std::get<api::ColStr>(check->docList()->columns.at("id").kind).v;
        ASSERT_TRUE(std::ranges::equal(expected | std::views::take(hits) | std::views::transform(&IdPageHit::id), ids));
      }
    }
    std::set<int> blocks;
    std::set<uint64_t> payloadChunks, offsetChunks;
    for (const auto& hit : expected | std::views::take(hits)) {
      int block = terms.blockForOrd(hit.ordinal).ordinal;
      blocks.insert(block);
      addChunks(payloadChunks, terms.blockPart(block).slice);
      auto [start, bytes] = terms.offsetWindow(block, terms.offsetBit(block));
      addChunks(offsetChunks, offsets.subSlice(start, bytes));
    }
    if (sparse) {
      ASSERT_EQ((size_t)hits, blocks.size());
      ASSERT_GE(payloadChunks.size(), (size_t)hits);
      ASSERT_GE(offsetChunks.size(), (size_t)hits);
    } else if (corpus == IdCorpus::LARGE) {
      ASSERT_GE(payloadChunks.size(), hits == 10 ? 4u : 5u);
    } else if (mid) {
      ASSERT_GE(payloadChunks.size(), hits == 10 ? 5u : 16u);
    }
    allBlocks.insert(blocks.begin(), blocks.end());
    ASSERT_TRUE(pageBlocks.insert(blocks).second);
    minPayload = std::min(minPayload, payloadChunks.size());
    minOffsets = std::min(minOffsets, offsetChunks.size());
    minBlocks = std::min(minBlocks, blocks.size());
  }
  state.counters["payload_chunks"] = minPayload;
  state.counters["offset_chunks"] = minOffsets;
  state.counters["hit_blocks"] = minBlocks;
  state.counters["all_worker_blocks"] = allBlocks.size();
  if (sparse) { ASSERT_EQ((size_t)hits * nPages, allBlocks.size()); }
#ifdef __linux__
  if (threads) {
    runThreaded(state, index, [&](const auto& reader, unsigned thread) {
      return request(reader, ownPage ? thread : 0);
    }, threads, reclaim, chunk, paced);
    return;
  }
#endif
  measurePage(state, index, [&](const auto& reader) { return request(reader, 0); });
}
} // namespace

LUXIR_BENCHMARK_CAPTURE(BM_ShuffledIds, large10, IdCorpus::LARGE, 10);
LUXIR_BENCHMARK_CAPTURE(BM_ShuffledIds, large100, IdCorpus::LARGE, 100);
TUNING_BENCHMARK_CAPTURE(BM_ShuffledIds, sparse10, IdCorpus::SPARSE, 10)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_ShuffledIds, sparse100, IdCorpus::SPARSE, 100)->UseRealTime();

TUNING_BENCHMARK_CAPTURE(BM_ShuffledIds, mid10, IdCorpus::MID, 10)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_ShuffledIds, mid100, IdCorpus::MID, 100)->UseRealTime();

static void BM_ShuffledIdScore(benchmark::State& state, IdCorpus corpus, int hits) {
  BM_ShuffledIds(state, corpus, hits, 0, false, false, false);
}
#define ID_SCORE_CELL(name, corpus, hits) \
  BENCHMARK_CAPTURE(BM_ShuffledIdScore, name, IdCorpus::corpus, hits) \
      ->Name("Tuning/BM_ShuffledIds/" #name "_score")->UseRealTime()
ID_SCORE_CELL(large10, LARGE, 10);
ID_SCORE_CELL(large100, LARGE, 100);
ID_SCORE_CELL(mid10, MID, 10);
ID_SCORE_CELL(mid100, MID, 100);
ID_SCORE_CELL(sparse10, SPARSE, 10);
ID_SCORE_CELL(sparse100, SPARSE, 100);
#undef ID_SCORE_CELL

#ifdef __linux__
namespace {
enum class CursorTrace { COVER, HELD, FRESH, REWIND, FRESH_PAIR, SLACK, MISSING_NEIGHBOUR };

template<bool PackedPair>
[[gnu::noinline]] void bindDirectCursorBlock(TermsEnum& cursor, ReadView blocks, const char* offsets, int ordinal) {
  auto block = cursor.blockForOrd(ordinal);
  uint64_t firstBit = cursor.offsetBit(block.ordinal);
  if constexpr (PackedPair) {
    auto [start, bytes] = cursor.offsetWindow(block.ordinal, firstBit);
    assert(bytes);
    (void)bytes;
    offsets += start;
    firstBit &= 7;
  }
  auto [start, bytes] = cursor.blockExtent(block.ordinal, offsets, firstBit);
  cursor.bindBlock(block, blocks.subspan(start, bytes));
  cursor.advanceOrdInBlock(ordinal);
}

void BM_DictionaryCursorTrace(benchmark::State& state, CursorTrace shape) {
  bool cover = shape == CursorTrace::COVER;
  bool freshPair = shape == CursorTrace::FRESH_PAIR;
  bool missing = shape == CursorTrace::MISSING_NEIGHBOUR;
  bool crossing = shape == CursorTrace::SLACK || missing;
  bool largeTable = freshPair || crossing;
  CollectionHelper helper(cover ? "retrieval_cursor_cover" : largeTable ? "retrieval_sparse_ids" : "retrieval_mid_ids");
  const IdPages* pages = nullptr;
  if (cover) {
    helper.clear();
    buildShuffledIds(helper, IdCorpus::LARGE);
  } else {
    pages = &largeIdFixture(helper, largeTable ? IdCorpus::SPARSE : IdCorpus::MID);
  }
  auto writer = helper.getIndexWriter();
  auto direct = writer->snapshots.readers.getReader();
  auto& oracle = direct->segments().front().postingsReader();
  const auto& field = *oracle.fieldInfo("id");
  auto blocks = field.terms()->dictionaryBlocks();
  auto offsets = field.termBlockOffsets();
  ASSERT_EQ(largeTable, offsets.bytes > 8192u);
  uint64_t chunk = largeTable ? 4096 : 64 * 1024;
  constexpr int termsPerBlock = Postings::TERMS_BLOCK_SIZE;
  MemPool pool;
  TermsEnum geometry(pool, oracle, field);
  std::map<uint64_t, std::vector<int>> groups;
  int slackBlock = -1;
  uint64_t slackChunk = 0;
  if (!freshPair) {
    for (int block = 0; block < field.termBlockCount() - 1; ++block) {
      auto slice = geometry.blockPart(block).slice;
      uint64_t first = slice.location.offset() / chunk;
      uint64_t last = (slice.end().offset() + kReadViewSlack - 1) / chunk;
      if (first == last) {
        groups[first].push_back(block * termsPerBlock);
      } else if (crossing && first >= blocks.location.offset() / chunk + 4 &&
                 first + 1 == last && slice.end().offset() <= last * chunk &&
                 groups.contains(first) && groups.at(first).size() >= 2 &&
                 (last + 1) * chunk < offsets.location.offset()) {
        slackBlock = block * termsPerBlock;
        slackChunk = first;
        break;
      }
    }
  }
  if (!largeTable) { ASSERT_GE(groups.size(), 3u); }
  std::vector<int> trace;
  if (freshPair) {
    std::set<uint64_t> payloadChunks, pairChunks;
    for (const auto& hit : pages->front() | std::views::take(6)) {
      auto block = geometry.blockForOrd(hit.ordinal).ordinal;
      auto [start, bytes] = geometry.offsetWindow(block, geometry.offsetBit(block));
      ASSERT_GT(bytes, 0u);
      pairChunks.insert((offsets.location.offset() + start) / chunk);
      payloadChunks.insert(geometry.blockPart(block).slice.location.offset() / chunk);
      trace.push_back(hit.ordinal);
    }
    ASSERT_EQ(trace.size(), pairChunks.size());
    ASSERT_EQ(trace.size(), payloadChunks.size());
  } else if (crossing) {
    ASSERT_GE(slackBlock, 0);
    trace = {groups.at(slackChunk).front(), slackBlock};
    if (missing) {
      trace.push_back(groups.at(slackChunk)[1]);
      trace.push_back(slackBlock);
    }
  } else if (shape == CursorTrace::HELD) {
    auto it = std::ranges::find_if(groups, [](const auto& group) { return group.second.size() >= 4; });
    ASSERT_NE(it, groups.end());
    trace.assign(it->second.begin(), it->second.begin() + 4);
  } else if (shape == CursorTrace::REWIND) {
    int a = groups.begin()->second.front();
    int b = std::next(groups.begin())->second.front();
    trace = {a + 5, a + 2, a + 2, b + 4, a + 1};
  } else {
    for (const auto& [_, ords] : groups) {
      trace.push_back(ords.front());
      if (trace.size() == 6) break;
    }
  }

  auto count = [&](auto&& seek) {
    for (int ordinal : trace) (void)seek(ordinal); // Establish the cursor before counting.
    PerfCounts perf;
    bool active = perf.start();
    for (auto _ : state) {
      for (int ordinal : trace) {
        auto term = seek(ordinal);
        benchmark::DoNotOptimize(term);
      }
    }
    auto sample = active ? perf.stop() : PerfCounts::Sample{};
    if (!sample.running) {
      state.SkipWithError("hardware counters unavailable");
      return;
    }
    double steps = state.iterations() * trace.size();
    state.counters["instructions/step"] = sample.instructions * sample.scale() / steps;
    state.counters["cycles/step"] = sample.cycles * sample.scale() / steps;
    state.counters["steps/trace"] = trace.size();
  };

  if (missing && benchmarkReadMode().starts_with("cache-")) {
    const char* mode = std::getenv("LUXIR_BENCH_HEADROOM");
    cache::CacheOptions options;
    options.chunkBytes = chunk;
    options.capacityBytes = 64ULL << 20;
    options.reclaimReserveBytes = 0;
    options.headroom = !mode || std::string_view(mode) != "0";
    auto memory = std::make_shared<StorageMemory>();
    auto storage = std::make_shared<CacheStorage>(options, memory);
    auto snapshot = *writer->snapshots.snapshot();
    snapshot.openCores.clear();
    auto source = std::shared_ptr<Directory>(writer, &writer->dir);
    CacheDirectory dir(source, storage, memory->child("cursor-miss")->child(snapshot.id.incarnation));
    auto reader = std::make_shared<IndexReader>(dir, snapshot);
    auto& postings = reader->segments().front().postingsReader();
    {
      TestReadScope warm;
      seg_location location(blocks.location.filenum(), slackChunk * chunk);
      postings.core().slice({location, chunk - kReadViewSlack}, PartKind::CONTROL);
      postings.core().slice(offsets, PartKind::TERM_OFFSETS);
    }
    auto reads = storage->engine()->stats().fetches;
    auto request = localReq(helper.getSearchEngine());
    request->reader = reader;
    RetrievalBatch batch(*request);
    RetrievalBatch::Dictionary cursor(batch, pool, postings, *postings.fieldInfo("id"), 1);
    ASSERT_TRUE(cursor.seekOrd(trace.front()));
    ASSERT_FALSE(cursor.seekOrd(trace[1]));
    ASSERT_TRUE(cursor.seekOrd(trace.front()));
    count([&](int ordinal) {
      return cursor.seekOrd(ordinal) ? cursor.term() : std::string_view();
    });
    batch.finish(cursor);
    ASSERT_EQ(reads, storage->engine()->stats().fetches);
    return;
  }

  BenchmarkReadIndex index(*writer, benchmarkReadMode(), chunk);
  auto& reader = index.reader()->segments().front().postingsReader();
  const auto& record = *reader.fieldInfo("id");
  if (index.engine()) {
    auto request = localReq(helper.getSearchEngine());
    request->reader = index.reader();
    RetrievalBatch batch(*request);
    RetrievalBatch::Dictionary cursor(batch, pool, reader, record, 100);
    for (int ordinal : trace) {
      geometry.seekOrd(ordinal);
      ASSERT_TRUE(cursor.seekOrd(ordinal));
      ASSERT_EQ((std::string_view)geometry.term(), cursor.term());
    }
    count([&](int ordinal) {
      if (!cursor.seekOrd(ordinal)) throw std::runtime_error("resident dictionary trace declined");
      return cursor.term();
    });
    batch.finish(cursor);
  } else {
    TermsEnum cursor(pool, reader, record, TermsEnum::Exact());
    ReadView payload = reader.core().slice(blocks, PartKind::TERM_BLOCKS);
    ReadView routing = reader.core().slice(offsets, PartKind::TERM_OFFSETS);
    auto runDirect = [&]<bool PackedPair> {
      count([&](int ordinal) {
        if (!cursor.seekOrdInBoundBlock(ordinal)) {
          bindDirectCursorBlock<PackedPair>(cursor, payload, routing.data(), ordinal);
        }
        return (std::string_view)cursor.term();
      });
    };
    if (largeTable) runDirect.template operator()<true>();
    else runDirect.template operator()<false>();
  }
  if (!index.stayedWarm()) state.SkipWithError("source read from a hot dictionary trace");
}
} // namespace

TUNING_BENCHMARK_CAPTURE(BM_DictionaryCursorTrace, cover, CursorTrace::COVER)->Iterations(200'000);
TUNING_BENCHMARK_CAPTURE(BM_DictionaryCursorTrace, held, CursorTrace::HELD)->Iterations(200'000);
TUNING_BENCHMARK_CAPTURE(BM_DictionaryCursorTrace, fresh, CursorTrace::FRESH)->Iterations(200'000);
TUNING_BENCHMARK_CAPTURE(BM_DictionaryCursorTrace, rewind, CursorTrace::REWIND)->Iterations(200'000);
TUNING_BENCHMARK_CAPTURE(BM_DictionaryCursorTrace, fresh_pair, CursorTrace::FRESH_PAIR)->Iterations(200'000);
TUNING_BENCHMARK_CAPTURE(BM_DictionaryCursorTrace, slack, CursorTrace::SLACK)->Iterations(200'000);
TUNING_BENCHMARK_CAPTURE(BM_DictionaryCursorTrace, missing_neighbour, CursorTrace::MISSING_NEIGHBOUR)->Iterations(200'000);
#endif

static void BM_OrdinalPoints(benchmark::State& state, bool direct, bool force, int rows = 100) {
  BM_IdPage(state, rows, 0, false, direct, !direct, force, 0, false, true);
}
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, direct_whole, true, false);
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, direct_points, true, true);
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, residual_whole, false, false);
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, residual_points, false, true);

LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, direct_whole10, true, false, 10);
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, direct_points10, true, true, 10);
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, residual_whole10, false, false, 10);
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, residual_points10, false, true, 10);

static void BM_OrdinalWholePath(benchmark::State& state, bool array) {
  constexpr int32_t rows = 100;
  CollectionHelper helper("retrieval_ordinal_whole");
  helper.clear();
  SchemaBuilder schema;
  auto& tags = schema.field("tags_ss");
  tags.type = api::FieldDef::FieldClass::STRING;
  tags.multi = api::FieldDef::MultiMode::ARRAY;
  tags.column = true;
  schema.set(helper.collection());

  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < rows; ++doc) {
    auto id = std::to_string(doc);
    auto row = flatdoc("id", id);
    if (doc % 4 == 1) row.emplace_back("value_s", "value-" + id);
    if (doc % 4 != 0) row.emplace_back("tags_ss", vecs("z-" + id, "a-" + id, "z-" + id));
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto direct = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, direct->segments().size());
  auto& postings = direct->segments().front().postingsReader();
  ASSERT_EQ(rows, postings.maxDoc());
  const auto* scalar = postings.fieldInfo("value_s");
  const auto* multi = postings.fieldInfo("tags_ss");
  ASSERT_TRUE(scalar && scalar->ordColumn());
  ASSERT_TRUE(multi && multi->ordColumn());
  ASSERT_EQ(field_parts::OrdIndexing::RANK, scalar->ordColumn()->indexing);
  ASSERT_FALSE(scalar->endValueRanks());
  ASSERT_TRUE(multi->endValueRanks());
  DocsReader ranks(postings, *scalar);
  bool differentRank = false;
  for (int32_t doc = 0; doc < rows; ++doc) {
    int32_t rank = ranks.rankOf(doc);
    differentRank |= rank >= 0 && rank != doc;
  }
  ASSERT_TRUE(differentRank);

  BenchmarkReadIndex index(*writer);
  const char* name = array ? "tags_ss" : "value_s";
  auto& field = array ? *multi : *scalar;
  if (index.engine()) {
    auto& cached = index.reader()->segments().front().postingsReader();
    ASSERT_TRUE(cached.core().isCached(field.ordColumn()->values()));
  }
  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().allQuery().fields({name}).limit(rows).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  {
    auto expected = request(direct);
    auto actual = request(index.reader());
    ASSERT_OK(expected);
    ASSERT_OK(actual);
    ASSERT_EQ(rows, expected->docList()->row_count);
    ASSERT_EQ(rows, actual->docList()->row_count);
    const auto& want = expected->docList()->columns.at(name).kind;
    const auto& got = actual->docList()->columns.at(name).kind;
    ASSERT_EQ(want.index(), got.index());
    if (array) {
      auto wantRows = std::get<api::ArrArrStr>(want).v;
      auto gotRows = std::get<api::ArrArrStr>(got).v;
      ASSERT_EQ((size_t)rows, wantRows.size());
      ASSERT_EQ(wantRows.size(), gotRows.size());
      ASSERT_TRUE(std::ranges::any_of(wantRows, [](const auto& row) { return row.v.empty(); }));
      ASSERT_TRUE(std::ranges::any_of(wantRows, [](const auto& row) {
        return row.v.size() == 3 && row.v[0] > row.v[1] && row.v[0] == row.v[2];
      }));
      for (size_t row = 0; row < wantRows.size(); ++row) {
        ASSERT_TRUE(std::ranges::equal(wantRows[row].v, gotRows[row].v));
      }
    } else {
      const auto& wantValues = std::get<api::ColStr>(want);
      const auto& gotValues = std::get<api::ColStr>(got);
      ASSERT_EQ((size_t)rows, wantValues.v.size());
      ASSERT_EQ(wantValues.missing_val, gotValues.missing_val);
      ASSERT_GT(std::ranges::count(wantValues.v, wantValues.missing_val), 0);
      ASSERT_TRUE(std::ranges::equal(wantValues.v, gotValues.v));
    }
  }
  state.counters["rows"] = rows;
  state.counters["present_rows"] = field.docsWithField;
  measurePage(state, index, request);
}
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalWholePath, rank_scalar, false);
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalWholePath, physical_array, true);

static void BM_PredictedResident(benchmark::State& state, bool array, bool scattered, bool half,
                                 int32_t valuesPerRow, int32_t vocabulary) {
  int32_t docsCount = valuesPerRow >= 1024 ? 512 : 4096;
  int32_t hits = valuesPerRow >= 1024 ? 8 : 100;
  int32_t stride = valuesPerRow >= 1024 ? 59 : 31;
  CollectionHelper helper(std::format("retrieval_predicted_resident_{}_{}_{}_{}", valuesPerRow, half, hits, vocabulary));
  std::vector<std::string> words;
  for (int32_t i = 0; i < vocabulary; ++i) words.push_back(std::format("term-{:03}", i));
  if (vocabulary > 251) {
    SplitMix64 random(73);
    for (int32_t i = vocabulary; i > 1; --i) std::swap(words[i - 1], words[random.rint(i)]);
  }
  auto valuesFor = [&](int32_t doc) {
    std::vector<std::string> values;
    if (!half || !(doc & 1)) {
      for (int32_t i = 0; i < valuesPerRow; ++i) values.push_back(words[(doc * 37 + i * 53) % words.size()]);
    }
    return values;
  };
  if (!helper.indexMatchesShape(std::array{docsCount})) {
    helper.clear();
    SchemaBuilder schema;
    auto& tags = schema.field("tags_ss");
    tags.type = api::FieldDef::FieldClass::STRING;
    tags.multi = api::FieldDef::MultiMode::ARRAY;
    tags.column = true;
    schema.set(helper.collection());
    std::vector<Doc> docs;
    for (int32_t doc = 0; doc < docsCount; ++doc) {
      auto row = flatdoc("id", std::to_string(doc), "cluster_s", doc < hits ? "yes" : "no",
                         "scatter_s", doc % stride == 0 && doc / stride < hits ? "yes" : "no");
      auto values = valuesFor(doc);
      if (!values.empty()) row.emplace_back("tags_ss", std::move(values));
      docs.push_back(std::move(row));
    }
    auto saved = OrdColWriter::setFormatOverrideForTests(OrdFixtureFormat::PREDICTED);
    auto restore = scope_guard([&] { OrdColWriter::setFormatOverrideForTests(saved); });
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  std::vector<std::vector<std::string>> expected;
  for (int32_t hit = 0; hit < hits; ++hit) expected.push_back(valuesFor(scattered ? hit * stride : hit));
  auto writer = helper.getIndexWriter();
  BenchmarkReadIndex index(*writer);
  ASSERT_EQ(1u, index.reader()->segments().size());
  auto& reader = index.reader()->segments().front().postingsReader();
  const auto& field = *reader.fieldInfo("tags_ss");
  ASSERT_EQ(vocabulary, field.indexedTotals().numTerms);
  ASSERT_EQ(field_parts::OrdMode::PREDICTED, field.ordColumn()->mode);
  ASSERT_EQ(array, (bool)field.endValueRanks());
  ASSERT_EQ(array ? field_parts::OrdIndexing::RANK : field_parts::OrdIndexing::DOC_ID, field.ordColumn()->indexing);
  ASSERT_EQ(half ? docsCount / 2 : docsCount, field.docsWithField);
  ASSERT_TRUE(field.ordColumn()->valuesBytes);
  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery(scattered ? "scatter_s" : "cluster_s", "yes").fields({"tags_ss"}).limit(hits).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  {
    auto req = request(index.reader());
    ASSERT_OK(req);
    ASSERT_EQ((size_t)hits, req->docList()->row_count);
    auto result = std::get<api::ArrArrStr>(req->docList()->columns.at("tags_ss").kind).v;
    ASSERT_EQ(expected.size(), result.size());
    for (size_t row = 0; row < expected.size(); ++row) {
      ASSERT_TRUE(std::ranges::equal(expected[row], result[row].v));
    }
  }
  if (vocabulary > 251) {
    TestReadScope scope;
    MemPool pool;
    TermsEnum terms(pool, reader, field, TermsEnum::Exact());
    OrdColReader column(reader, field);
    OrdColReader::BulkOrds ordinals(column);
    // Replay the selected block sequence outside the measured request.
    constexpr size_t slotCount = std::tuple_size_v<decltype(TermsEnum::BoundedOrdinals::blocks)>;
    std::array<int32_t, slotCount> slots;
    slots.fill(-1);
    int32_t previous = -1;
    int32_t switches = 0, replacements = 0;
    for (int32_t hit = 0; hit < hits; ++hit) {
      auto [first, end] = column.getStartEndValueRank(scattered ? hit * stride : hit);
      for (auto rank = first; rank < end; ++rank) {
        int32_t block = terms.blockForOrd(ordinals.valueAt(rank) - 1).ordinal;
        if (block == previous) continue;
        previous = block;
        ++switches;
        auto& slot = slots[(uint32_t)block % slots.size()];
        replacements += slot >= 0 && slot != block;
        slot = block;
      }
    }
    ASSERT_GT(replacements, switches * 3 / 4);
    state.counters["dict_blocks"] = terms.blockForOrd(vocabulary - 1).ordinal + 1;
    state.counters["block_switches"] = switches;
    state.counters["slot_replacements"] = replacements;
  }
  state.counters["rows"] = hits;
  state.counters["values_per_row"] = valuesPerRow;
  measurePage(state, index, request);
}

TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, dense_clustered, false, false, false, 1, 251)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, dense_scattered, false, true, false, 1, 251)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, half_clustered, false, false, true, 1, 251)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, half_scattered, false, true, true, 1, 251)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, array_clustered, true, false, false, 8, 251)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, array_scattered, true, true, false, 8, 251)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, long_clustered, true, false, false, 1024, 251)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, long_scattered, true, true, false, 1024, 251)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, wide_array_clustered, true, false, false, 8, 4096)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, wide_array_scattered, true, true, false, 8, 4096)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, wide_long_clustered, true, false, false, 1024, 4096)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_PredictedResident, wide_long_scattered, true, true, false, 1024, 4096)->UseRealTime();

static bool indexLargeOrdinals(CollectionHelper& helper, bool predicted, int hits, bool clustered) {
  constexpr int docsCount = 270'000;
  using Settings = OrdColWriterSettings;
  auto previous = Settings::setFormatOverrideForTests(predicted ? Settings::FormatOverride::PREDICTED
                                                                 : Settings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { Settings::setFormatOverrideForTests(previous); });
  std::vector<Doc> docs;
  docs.reserve(docsCount);
  for (int i = 0; i < docsCount; ++i) {
    int key = predicted ? (int)((uint64_t)i * 7919 % docsCount) : i;
    auto value = std::to_string(key);
    bool hit = clustered ? i < hits : i % (docsCount / hits) == 0;
    docs.push_back(flatdoc("id", value, "value_s", value, "body_w", hit ? "needle" : "filler"));
  }
  return helper.indexAll(docs, UpdateMessage::COMMIT).success;
}

static void BM_OrdinalHotCover(benchmark::State& state, bool predicted, bool clustered, bool force = false) {
  int hits = (int)state.range(0);
  CollectionHelper helper("retrieval_hot_cover");
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->perInverterRamBytes = 512ULL << 20;
  ASSERT_TRUE(indexLargeOrdinals(helper, predicted, hits, clustered));
  BenchmarkReadIndex index(*writer, benchmarkReadMode(), 4096);
  ASSERT_EQ(1u, index.reader()->segments().size());
  auto& postings = index.reader()->segments().front().postingsReader();
  const auto& col = *postings.fieldInfo("id")->ordColumn();
  ASSERT_EQ(predicted ? field_parts::OrdMode::PREDICTED : field_parts::OrdMode::DIRECT, col.mode);
  ASSERT_GT(col.valuesBytes, 512u * 1024);
  state.counters["value_bytes"] = col.valuesBytes;
  auto request = [&](const auto& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->testForceOrdinalPoints = force;
    req->topDocs().matchQuery("body_w", "needle").fields({"id"}).limit(hits).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  auto direct = request(writer->snapshots.readers.getReader());
  auto hot = sampleOrdinalPage(state, col.valuesBytes, 4096, [&] { return request(index.reader()); });
  ASSERT_OK(direct);
  ASSERT_OK(hot);
  ASSERT_EQ(hits, hot->docList()->row_count);
  ASSERT_EQ(fingerprintDocList(*direct->docList()), fingerprintDocList(*hot->docList()));
  measurePage(state, index, request);
}
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, direct_clustered, false, true)->Arg(10)->Arg(100)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, direct_scattered, false, false)->Arg(10)->Arg(100)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, predicted_clustered, true, true)->Arg(10)->Arg(100)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, predicted_scattered, true, false)->Arg(10)->Arg(100)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, direct_clustered_points, false, true, true)->Arg(10)->Arg(100)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, direct_scattered_points, false, false, true)->Arg(10)->Arg(100)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, predicted_clustered_points, true, true, true)->Arg(10)->Arg(100)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, predicted_scattered_points, true, false, true)->Arg(10)->Arg(100)->UseRealTime();

// Keep the last physical chunk of a large ordinal column cold. All ten hits
// use early points, so the cover is the only read that would visit the hole.
static void ordinalLateHole(benchmark::State& state, int32_t docCount) {
  CollectionHelper helper("retrieval_ordinal_late_hole");
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->perInverterRamBytes = 512ULL << 20;
  {
    using Settings = OrdColWriterSettings;
    auto previous = Settings::setFormatOverrideForTests(Settings::FormatOverride::DIRECT);
    auto restore = scope_guard([&] { Settings::setFormatOverrideForTests(previous); });
    std::vector<Doc> docs;
    docs.reserve(docCount);
    for (int32_t i = 0; i < docCount; ++i) {
      docs.push_back(flatdoc("id", std::to_string(i), "value_s", std::to_string(i),
                             "body_w", i < 1000 && i % 100 == 0 ? "needle" : "filler"));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto direct = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, direct->segments().size());
  auto& postings = direct->segments().front().postingsReader();
  constexpr uint64_t chunk = 4096;
  const char* field = "id";
  auto values = postings.fieldInfo(field)->ordColumn()->values();
  auto catalog = postings.core().catalogRange();
  if (values.location.filenum() == Postings::PRIMARY_FILE &&
      (values.end().offset() + kReadViewSlack - 1) / chunk >= catalog.offset / chunk) {
    field = "value_s";
    values = postings.fieldInfo(field)->ordColumn()->values();
  }
  ASSERT_TRUE(values.location.filenum() != Postings::PRIMARY_FILE ||
              (values.end().offset() + kReadViewSlack - 1) / chunk < catalog.offset / chunk);
  ASSERT_GT(values.bytes, 512u * 1024);
  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery("body_w", "needle").fields({field}).limit(10).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  auto oracle = request(direct);
  ASSERT_OK(oracle);
  auto ids = [&](auto& req) { return std::get<api::ColStr>(req->docList()->columns.at(field).kind).v; };
  ASSERT_EQ(10u, ids(oracle).size());
  auto mode = benchmarkReadMode();
  if (mode == "ram" || mode == "mmap") {
    BenchmarkReadIndex index(*writer, mode, chunk);
    auto sample = sampleOrdinalPage(state, values.bytes, chunk, [&] { return request(index.reader()); });
    ASSERT_OK(sample);
    ASSERT_TRUE(std::ranges::equal(ids(oracle), ids(sample)));
    state.counters["cover_misses"] = 0;
    measurePage(state, index, request);
    return;
  }
  auto columnFile = Postings::getIndexFileName(postings.core().segmentName(), values.location.filenum());
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto memory = std::make_shared<StorageMemory>();
  cache::CacheOptions options;
  options.chunkBytes = chunk;
  options.capacityBytes = 128ULL << 20;
  options.reclaimReserveBytes = 0;
  const char* headroom = std::getenv("LUXIR_BENCH_HEADROOM");
  options.headroom = !mode.empty() && (!headroom || std::string_view(headroom) != "0");
  options.mergeAmplification = 1.0;
  auto cache = std::make_shared<CacheStorage>(options, memory);
  CacheDirectory directory(std::shared_ptr<Directory>(writer, &writer->dir), cache);
  auto cached = std::make_shared<IndexReader>(directory, snapshot);
  auto& core = cached->segments().front().segmentCore();
  auto* file = core.getFile(values.location.filenum());
  uint64_t hole = (std::min<uint64_t>(file->size(), values.end().offset() + kReadViewSlack) - 1) / chunk * chunk;
  {
    ReadScope warm(ReadRole::OPERATION, {});
    for (const auto& entry : snapshot.files) {
      auto input = directory.openFile(entry.name, {.size = entry.size});
      if (entry.name != columnFile) {
        warm.pin(ReadPart::wholeFile(*input, PartKind::CONTROL).whole());
      } else {
        warm.pin(ReadPart(*input, 0, hole - kReadViewSlack, PartKind::CONTROL).whole());
        auto right = std::min(entry.size, hole + chunk);
        warm.pin(ReadPart(*input, right, entry.size - right, PartKind::CONTROL).whole());
        ASSERT_FALSE(warm.tryPin(ReadPart(*input, hole, 1, PartKind::CONTROL).whole()));
      }
    }
  }
  auto before = cache->engine()->stats();
  int misses = 0;
  {
    Signal::listen("ordinalCoverMiss", [&](void* input, void*, void*) -> void* {
      if (input == file) ++misses;
      return nullptr;
    });
    auto clear = scope_guard([] { Signal::unlisten("ordinalCoverMiss"); });
    auto sample = sampleOrdinalPage(state, values.bytes, chunk, [&] { return request(cached); });
    ASSERT_OK(sample);
    ASSERT_TRUE(std::ranges::equal(ids(oracle), ids(sample)));
  }
  state.counters["cover_misses"] = misses;
  state.counters["cover_chunks"] = (hole - values.location.offset() / chunk * chunk) / chunk + 1;
  measurePage(state, [&] { return request(cached); });
  auto after = cache->engine()->stats();
  ASSERT_EQ(before.fetches, after.fetches);
  ASSERT_EQ(before.rescues, after.rescues);
}
static void BM_OrdinalLateHole(benchmark::State& state) { ordinalLateHole(state, 270'000); }
TUNING_BENCHMARK(BM_OrdinalLateHole)->UseRealTime();
static void BM_OrdinalLateHoleLarge(benchmark::State& state) { ordinalLateHole(state, 1'200'000); }
TUNING_BENCHMARK(BM_OrdinalLateHoleLarge)->UseRealTime();

static void BM_OrdinalAbsentPoints(benchmark::State& state) {
  CollectionHelper helper("retrieval_ordinal_absent");
  helper.clear();
  std::vector<Doc> docs;
  constexpr int32_t hits = 100;
  for (int32_t doc = 0; doc < 3200; ++doc) {
    auto row = flatdoc("id", std::to_string(doc), "body_w", doc < hits ? "needle" : "filler");
    if (doc >= hits || doc % 5 == 0) row.emplace_back("value_s", std::to_string(doc));
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  BenchmarkReadIndex index(*writer);
  ASSERT_EQ(1u, index.reader()->segments().size());
  auto& postings = index.reader()->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("value_s");
  ASSERT_EQ(field_parts::OrdIndexing::DOC_ID, field.ordColumn()->indexing);
  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->testForceOrdinalPoints = true;
    req->topDocs().matchQuery("body_w", "needle").fields({"value_s"}).limit(hits).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  {
    auto direct = request(writer->snapshots.readers.getReader());
    auto cached = sampleOrdinalPage(state, field.ordColumn()->valuesBytes, 64 * 1024,
                                    [&] { return request(index.reader()); });
    ASSERT_OK(direct);
    ASSERT_OK(cached);
    auto column = [](const auto& req) { return std::get<api::ColStr>(req->docList()->columns.at("value_s").kind); };
    auto expected = column(direct);
    ASSERT_EQ((size_t)hits, expected.v.size());
    ASSERT_EQ(80, std::ranges::count(expected.v, expected.missing_val));
    ASSERT_TRUE(std::ranges::equal(expected.v, column(cached).v));
  }
  measurePage(state, index, request);
}
TUNING_BENCHMARK(BM_OrdinalAbsentPoints)->UseRealTime();

static void BM_StoredPage(benchmark::State& state, int segments, bool scattered,
                          bool withId = false, bool withSecond = false,
                          unsigned threads = 0, bool reclaim = false, uint64_t pressureRate = 0) {
  CollectionHelper helper("retrieval_stored");
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(segments + 2);
  SchemaBuilder schema;
  for (const char* name : {"text", "other"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::TEXT;
    field.index = api::FieldDef::IndexMode::NONE;
    field.stored = true;
  }
  schema.set(helper.collection());

  SplitMix64 rng(42);
  constexpr int hits = 10;
  for (int segment = 0; segment < segments; ++segment) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 2560 / segments; ++doc) {
      bool hit = scattered ? doc % 256 == 128 : doc < hits / segments;
      std::string value;
      for (int i = 0; i < 8; ++i) std::format_to(std::back_inserter(value), "{:016x}", rng());
      auto row = flatdoc("id", std::format("{:02}-{:04}", segment, doc),
                         "body_w", hit ? "needle" : "filler", "text", value);
      if (withSecond) row.emplace_back("other", std::move(value));
      docs.push_back(std::move(row));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  BenchmarkReadIndex index(*writer);
  ASSERT_EQ((size_t)segments, index.reader()->segments().size());
  uint64_t directories = 0;
  {
    TestReadScope scope;
    for (const auto& segment : index.reader()->segments()) {
      const auto& part = *segment.postingsReader().fieldInfo(Postings::STORED_DEFAULT_RESOURCE)->stored();
      directories += part.firstDocs.bytes + part.chunkOffsets.bytes;
    }
  }
  state.counters["directory_bytes"] = directories;
  state.counters["hit_chunks"] = scattered ? hits : segments;
  std::vector<std::string> fields{"text"};
  if (withId) fields.push_back("id");
  if (withSecond) fields.push_back("other");
  auto request = [&](const std::shared_ptr<IndexReader>& reader, uint64_t pinLimit = 0) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    if (pinLimit) req->setReadPinLimit(pinLimit);
    req->topDocs().matchQuery("body_w", "needle").fields(std::span<const std::string>(fields))
        .limit(hits).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  auto direct = request(writer->snapshots.readers.getReader());
  auto sample = [&] {
    if (!threads || !index.engine()) return request(index.reader());
    uint64_t released = 0;
    Signal::listen("retrievalStoredFrameReleased", [&](void*, void*, void*) -> void* { ++released; return nullptr; });
    auto clear = scope_guard([] { Signal::unlisten("retrievalStoredFrameReleased"); });
    auto req = request(index.reader());
    state.counters["released_frames"] = released;
    return req;
  };
  auto check = sample();
  ASSERT_OK(direct);
  ASSERT_OK(check);
  ASSERT_EQ(hits, check->docList()->row_count);
  ASSERT_EQ(fingerprintDocList(*direct->docList()), fingerprintDocList(*check->docList()));
  ASSERT_TRUE(index.stayedWarm());
#ifdef __linux__
  if (threads) {
    if (index.engine()) { ASSERT_EQ(scattered ? hits : segments, state.counters["released_frames"].value); }
    if (pressureRate) {
      auto expected = fingerprintDocList(*direct->docList());
      runThreadedPressure(state, index,
          [&](const auto& reader, unsigned, uint64_t, uint64_t pinLimit) { return request(reader, pinLimit); },
          [&](const api::DocList& docs, unsigned, uint64_t) { return fingerprintDocList(docs) == expected; },
          threads, ReclaimPressure{pressureRate});
    } else {
      runThreaded(state, index, request, threads, reclaim);
    }
    return;
  }
#endif
  measurePage(state, index, request);
}

LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, clustered1, 1, false);
LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, scattered1, 1, true);
LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, clustered10, 10, false);
LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, scattered10, 10, true);
LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, id_text, 1, true, true);
LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, two_fields, 1, true, false, true);

#ifdef __linux__
static void threadedPredictedCover(benchmark::State& state) {
  constexpr uint64_t chunk = 64 * 1024;
  CollectionHelper helper("retrieval_predicted_cover");
  auto build = [&](size_t padding) {
    helper.clear();
    auto writer = helper.getIndexWriter();
    writer->perInverterRamBytes = 512ULL << 20;
    using Settings = OrdColWriterSettings;
    auto previous = Settings::setFormatOverrideForTests(Settings::FormatOverride::PREDICTED);
    auto restore = scope_guard([&] { Settings::setFormatOverrideForTests(previous); });
    if (padding) {
      Signal::listen("segmentFlushBody", [padding, directory = &writer->dir](void* active, void*, void*) -> void* {
        auto& out = ((Inverter*)active)->getPostingsWriter();
        if (&out.getDirectory() == directory) {
          // Shift all primary-file slices without changing the encoded ordinals.
          auto stream = out.getOutputStream();
          std::vector<char> zeros(padding);
          stream->write(zeros.data(), zeros.size());
          out.finishStream(std::move(stream));
        }
        return nullptr;
      });
    }
    auto unlisten = scope_guard([&] { if (padding) Signal::unlisten("segmentFlushBody"); });
    return buildShuffledIds(helper, IdCorpus::MID);
  };
  auto pages = build(0);
  size_t padding = 0;
  {
    auto direct = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, direct->segments().size());
    auto& postings = direct->segments().front().postingsReader();
    auto values = postings.fieldInfo("id")->ordColumn()->values();
    padding = (chunk - values.end().offset() % chunk) % chunk;
    ASSERT_EQ(0u, padding % MAX_ALIGN);
  }
  if (padding) pages = build(padding);

  auto writer = helper.getIndexWriter();
  BenchmarkReadIndex index(*writer, benchmarkReadMode(), chunk);
  ASSERT_EQ(1u, index.reader()->segments().size());
  auto& postings = index.reader()->segments().front().postingsReader();
  auto& field = *postings.fieldInfo("id");
  ASSERT_TRUE(OrdColReader::Points::addressableByDoc(field, postings.maxDoc()));
  const auto& column = *field.ordColumn();
  ASSERT_EQ(field_parts::OrdMode::PREDICTED, column.mode);
  ASSERT_GT(field.terms()->dictionaryBytes, cache::kResidentReadBytes);
  auto values = column.values();
  auto metadata = field.ordBlockMetadata(postings.maxDoc());
  ASSERT_GT(values.bytes, 0u);
  ASSERT_GT(metadata.bytes, 0u);
  ASSERT_EQ(values.end(), metadata.location);
  auto& core = postings.core();
  auto payload = core.part(values, PartKind::COLUMN).whole();
  auto records = core.part(metadata, PartKind::COLUMN_INDEX).whole();
  uint64_t payloadChunk = payload.extent().offset() / chunk;
  uint64_t metadataChunk = records.extent().offset() / chunk;
  ASSERT_EQ(payloadChunk, (payload.extent().end() - 1) / chunk);
  ASSERT_EQ(payloadChunk + 1, metadataChunk);
  ASSERT_EQ(metadataChunk, (records.extent().end() - 1) / chunk);
  uint32_t chunkLimit = std::min(128, 2 * idPageHits);
  if (index.engine()) {
    ASSERT_TRUE(ReadScopeAccess::ItemRead::fitsAdjacent(payload, records, chunkLimit));
  }

  auto request = [&](const auto& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery("body_w", "page0").fields({"id"}).limit(idPageHits)
        .documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  {
    using Part = std::tuple<InputFile*, PartKind, uint64_t, uint64_t>;
    auto describe = [](const ReadRange& range) -> Part {
      return {&range.file(), range.kind(), range.extent().offset(), range.extent().length()};
    };
    std::vector<Part> observed;
    OrdinalReadObserver observe = [&](const ReadRange& range) {
      if (range.kind() == PartKind::COLUMN || range.kind() == PartKind::COLUMN_INDEX) {
        observed.push_back(describe(range));
      }
    };
    auto clear = scope_guard([] { ordinalReadObserver.store(nullptr, std::memory_order_release); });
    ordinalReadObserver.store(&observe, std::memory_order_release);
    auto check = request(index.reader());
    ASSERT_OK(check);
    ASSERT_EQ(idPageHits, check->docList()->row_count);
    auto ids = std::get<api::ColStr>(check->docList()->columns.at("id").kind).v;
    ASSERT_TRUE(std::ranges::equal(pages.front() | std::views::transform(&IdPageHit::id), ids));
    if (index.engine()) {
      ASSERT_TRUE(std::ranges::equal(std::array{describe(payload), describe(records)}, observed));
    }
  }
  ASSERT_TRUE(index.stayedWarm());
  state.counters["value_bytes"] = values.bytes;
  state.counters["prediction_bytes"] = metadata.bytes;
  state.counters["cover_chunks"] = (records.extent().offset() + records.extent().protectedLength() - 1) / chunk
                                   - payloadChunk + 1;
  runThreaded(state, index, request, (unsigned)state.range(0), false, chunk);
}

static void dictionaryCoverWorkload(benchmark::State& state, int hits, bool reclaim, uint64_t rate = 0);

static void BM_ThreadedRetrieval(benchmark::State& state, const char* cell, bool reclaim) {
  unsigned threads = (unsigned)state.range(0);
  if (std::string_view(cell) == "ids") {
    BM_IdPage(state, 100, 96, false, false, false, false, threads, reclaim);
  } else if (std::string_view(cell) == "ids_predicted_same") {
    threadedPredictedCover(state);
  } else if (std::string_view(cell) == "dictionary10") {
    dictionaryCoverWorkload(state, 10, reclaim);
  } else if (std::string_view(cell) == "dictionary100") {
    dictionaryCoverWorkload(state, 100, reclaim);
  } else {
    BM_StoredPage(state, 1, std::string_view(cell) != "shared_frame", false,
                  std::string_view(cell) == "two_fields", threads, reclaim);
  }
}
#define THREADED_CELL(name, cell, reclaim) \
  TUNING_BENCHMARK_CAPTURE(BM_ThreadedRetrieval, name, cell, reclaim) \
      ->Arg(1)->Arg(8)->Arg(32)->Iterations(30'000)->UseManualTime()
THREADED_CELL(scattered1, "scattered1", false);
THREADED_CELL(two_fields, "two_fields", false);
THREADED_CELL(shared_frame, "shared_frame", false);
THREADED_CELL(ids, "ids", false);
THREADED_CELL(ids_predicted_same, "ids_predicted_same", false);
THREADED_CELL(scattered1_reclaim, "scattered1", true);
THREADED_CELL(two_fields_reclaim, "two_fields", true);
THREADED_CELL(ids_reclaim, "ids", true);
THREADED_CELL(dictionary10, "dictionary10", false);
THREADED_CELL(dictionary100, "dictionary100", false);
THREADED_CELL(dictionary10_reclaim, "dictionary10", true);
THREADED_CELL(dictionary100_reclaim, "dictionary100", true);
#undef THREADED_CELL

static bool recordingPressure(benchmark::State& state) {
  const char* headroom = std::getenv("LUXIR_BENCH_HEADROOM");
  auto mode = benchmarkReadMode();
  if ((mode == "cache-ram" || mode == "cache-fs") && headroom && std::string_view(headroom) == "0") return true;
  state.SkipWithError("reclaim pressure requires LUXIR_BENCH_READ=cache-ram or cache-fs and LUXIR_BENCH_HEADROOM=0");
  return false;
}

static void BM_DirectArrayPressure(benchmark::State& state) {
  if (!recordingPressure(state)) return;
  constexpr uint64_t capacity = 32ULL << 20;
  const char* collection = std::getenv("LUXIR_BENCH_ARRAY_PRESSURE_COLLECTION");
  CollectionHelper helper(collection ? collection : "cold_direct_array_2_wide");
  std::array<int32_t, 10> shape;
  shape.fill(directArrayDocsPerSegment);
  helper.getIndexWriter()->setMergeFactor(32);
  if (collection && !helper.indexMatchesShape(shape)) {
    state.SkipWithError("pressure comparison requires the prebuilt array index");
    return;
  }
  prepareColdDirectArrays(helper, 2, shape);
  auto writer = helper.getIndexWriter();
  BenchmarkReadIndex index(*writer, benchmarkReadMode(), 64 * 1024, capacity);
  auto direct = writer->snapshots.readers.getReader();
  SplitMix64 random(57);
  std::vector<std::string> ids;
  for (size_t i = 0; i < 8192; ++i) ids.push_back(std::to_string(random() % (shape.size() * directArrayDocsPerSegment)));
  auto slot = [&](unsigned worker, uint64_t iteration) { return (iteration * 2719 + worker * 839) % ids.size(); };
  auto request = [&](const auto& reader, size_t at, uint64_t pinLimit) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    if (pinLimit) req->setReadPinLimit(pinLimit);
    req->topDocs().matchQuery("id", ids[at]).fields({"dense0"})
        .documentFormat(api::DocFormat::COLUMNS).limit(1);
    req->execute(-2);
    return req;
  };
  std::vector<std::vector<std::string>> expected(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    auto req = request(direct, i, 0);
    ASSERT_OK(req);
    const auto& result = std::get<api::ArrArrStr>(req->docList()->columns.at("dense0").kind);
    ASSERT_EQ(1u, result.v.size());
    expected[i].assign(result.v[0].v.begin(), result.v[0].v.end());
  }
  struct alignas(64) Cursor { uint64_t iteration = 0; size_t at = 0; };
  std::vector<Cursor> cursors(state.range(0));
  auto valid = [&](const api::DocList& docs, unsigned worker, unsigned) {
    if (docs.row_count != 1) return false;
    const auto& result = std::get<api::ArrArrStr>(docs.columns.at("dense0").kind);
    return result.v.size() == 1 && std::ranges::equal(result.v[0].v, expected[cursors[worker].at]);
  };
  ReclaimPressure pressure{2ULL << 30, capacity};
  if (const char* rate = std::getenv("LUXIR_BENCH_ARRAY_ARRIVAL_RATE")) pressure.arrivals = std::stoull(rate);
  if (const char* scan = std::getenv("LUXIR_BENCH_ARRAY_SCANNER_MIB")) pressure.bytesPerSecond = std::stoull(scan) << 20;
  pressure.dedicatedCore = true;
  runThreadedPressure(state, index, [&](const auto& reader, unsigned worker, unsigned, uint64_t pinLimit) {
    auto& cursor = cursors[worker];
    cursor.at = slot(worker, cursor.iteration++);
    return request(reader, cursor.at, pinLimit);
  }, valid, (unsigned)state.range(0), pressure);
}

TUNING_BENCHMARK(BM_DirectArrayPressure)->Arg(1)->Arg(8)->Arg(32)->Iterations(6'000)->UseManualTime();

static void BM_StoredPressure(benchmark::State& state, const char* cell) {
  constexpr uint64_t mib = 1024 * 1024;
  auto threads = (unsigned)state.range(0);
  auto rate = (uint64_t)state.range(1) * mib;
  if (!recordingPressure(state)) return;
  auto name = std::string_view(cell);
  if (name != "two_fields_rotation") {
    BM_StoredPage(state, 1, true, false, name == "two_fields", threads, true, rate);
    return;
  }

  constexpr int pages = 512, pageDocs = 24, hits = 10;
  constexpr uint64_t capacity = 12 * mib, chunk = 64 * 1024;
  CollectionHelper helper("retrieval_stored_rotation");
  helper.clear();
  auto writer = helper.getIndexWriter();
  const std::string fields[] = {"text", "other"};
  SchemaBuilder schema;
  for (const auto& name : fields) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::TEXT;
    field.index = api::FieldDef::IndexMode::NONE;
    field.stored = true;
  }
  schema.set(helper.collection());

  std::vector<std::string> terms;
  std::vector<Doc> docs;
  SplitMix64 rng(42);
  auto value = [&] {
    std::string s;
    for (int i = 0; i < 128; ++i) std::format_to(std::back_inserter(s), "{:016x}", rng());
    return s;
  };
  for (int page = 0; page < pages; ++page) {
    terms.push_back(std::format("page{}", page));
    for (int doc = 0; doc < pageDocs; ++doc) {
      docs.push_back(flatdoc("id", std::format("{}-{}", page, doc),
                             "body_w", doc < hits ? terms.back() : "filler", "text", value(), "other", value()));
    }
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  docs.clear();
  auto direct = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, direct->segments().size());
  std::set<uint64_t> chunks;
  {
    TestReadScope scope;
    auto& oracle = direct->segments().front().postingsReader();
    auto& info = *oracle.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
    StoredFieldsReader stored(oracle, info);
    for (int frame = 0; frame < stored.numChunks(); ++frame) {
      int first = stored.chunkDocBoundary(frame);
      int last = stored.chunkDocBoundary(frame + 1) - 1;
      if (first % pageDocs >= hits && first / pageDocs == last / pageDocs) continue;
      auto start = info.stored()->location.offset() + stored.chunkByteBoundary(frame);
      auto end = info.stored()->location.offset() + stored.chunkByteBoundary(frame + 1);
      for (auto at = start / chunk; at <= (end - 1) / chunk; ++at) chunks.insert(at);
    }
  }
  ASSERT_GT(chunks.size() * chunk, capacity);

  auto read = [&](const std::shared_ptr<IndexReader>& reader, unsigned page, uint64_t pinLimit = 0) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    if (pinLimit) req->setReadPinLimit(pinLimit);
    req->topDocs().matchQuery("body_w", terms[page]).fields(std::span(fields))
        .limit(hits).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  std::vector<std::array<std::vector<std::string>, 2>> expected(pages);
  for (unsigned page = 0; page < pages; ++page) {
    auto req = read(direct, page);
    ASSERT_OK(req);
    ASSERT_EQ(hits, req->docList()->row_count);
    for (size_t i = 0; i < std::size(fields); ++i) {
      const auto& values = std::get<api::ColStr>(req->docList()->columns.at(fields[i]).kind).v;
      expected[page][i].assign(values.begin(), values.end());
    }
  }

  BenchmarkReadIndex index(*writer, benchmarkReadMode(), chunk, capacity);
  state.counters["cache_capacity_bytes"] = capacity;
  state.counters["body_working_set_bytes"] = chunks.size() * chunk;
  runThreadedPressure(state, index, [&](const auto& reader, unsigned, unsigned page, uint64_t pinLimit) {
    return read(reader, page, pinLimit);
  }, [&](const api::DocList& docs, unsigned, unsigned page) {
    if (docs.row_count != hits) return false;
    for (size_t i = 0; i < std::size(fields); ++i) {
      auto found = docs.columns.find(fields[i]);
      if (!found) return false;
      auto* values = std::get_if<api::ColStr>(&found->kind);
      if (!values || !std::ranges::equal(expected[page][i], values->v)) return false;
    }
    return true;
  }, threads, ReclaimPressure{rate, capacity, pages});
}

#define STORED_PRESSURE(name) \
  TUNING_BENCHMARK_CAPTURE(BM_StoredPressure, name, #name) \
      ->Args({1, 2048})->Args({8, 2048})->Args({8, 3072})->Args({8, 5120}) \
      ->Args({32, 2048})->Args({32, 3072})->Args({32, 5120})->Iterations(30'000)->UseManualTime()
STORED_PRESSURE(scattered1);
STORED_PRESSURE(two_fields);
#undef STORED_PRESSURE
TUNING_BENCHMARK_CAPTURE(BM_StoredPressure, two_fields_rotation, "two_fields_rotation")
    ->Args({1, 2048})->Args({8, 2048})->Args({32, 2048})->Iterations(6'000)->UseManualTime();

static void dictionaryCoverWorkload(benchmark::State& state, int hits, bool reclaim, uint64_t rate) {
  constexpr int docsCount = 2048;
  constexpr uint64_t chunk = 64 * 1024;
  const std::string fieldName = "dict0_s";
  unsigned workers = (unsigned)state.range(0);
  CollectionHelper helper("retrieval_dictionary_cover");
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->perInverterRamBytes = 512ULL << 20;
  SchemaBuilder schema;
  auto& definition = schema.field(fieldName);
  definition.type = api::FieldDef::FieldClass::STRING;
  definition.index = api::FieldDef::IndexMode::MATCH;
  definition.stored = false;
  definition.column = true;
  schema.set(helper.collection());

  std::vector<Doc> docs;
  docs.reserve(docsCount);
  SplitMix64 rng(42);
  for (int doc = 0; doc < docsCount; ++doc) {
    auto value = std::format("{:04}-", doc);
    for (int word = 0; word < 7; ++word) std::format_to(std::back_inserter(value), "{:016x}", rng());
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", doc < idPageHits ? "needle" : "filler",
                           fieldName, std::move(value)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  docs.clear();
  auto direct = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, direct->segments().size());
  uint64_t count;
  {
    TestReadScope scope;
    auto& postings = direct->segments().front().postingsReader();
    auto* field = postings.fieldInfo(fieldName);
    ASSERT_NE(nullptr, field);
    ASSERT_TRUE(field->terms());
    ASSERT_TRUE(field->ordColumn());
    auto blocks = postings.core().part(field->terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole();
    auto offsets = postings.core().part(field->termBlockOffsets(), PartKind::TERM_OFFSETS).whole();
    auto tail = offsets.extent();
    ASSERT_EQ(&blocks.file(), &offsets.file());
    ASSERT_EQ(blocks.extent().end(), tail.offset());
    ASSERT_GT(tail.length(), 0u);
    uint64_t first = blocks.extent().offset() / chunk;
    uint64_t last = (tail.offset() + tail.protectedLength() - 1) / chunk;
    count = last - first + 1;
    ASSERT_GT(count, 1u);
    ASSERT_LE(count * chunk, cache::kResidentReadBytes);
    ASSERT_LE(count, 2 * (uint64_t)std::min({64, hits, field->termBlockCount()}));
  }

  auto request = [&](const auto& reader, uint64_t pinLimit = 0) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    if (pinLimit) req->setReadPinLimit(pinLimit);
    req->topDocs().matchQuery("body_w", "needle").fields({fieldName}).limit(hits)
        .documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  std::vector<std::string> expected;
  {
    auto oracle = request(direct);
    ASSERT_OK(oracle);
    ASSERT_EQ(hits, oracle->docList()->row_count);
    const auto& values = std::get<api::ColStr>(oracle->docList()->columns.at(fieldName).kind).v;
    expected.assign(values.begin(), values.end());
  }
  auto valid = [&](const api::DocList& docs) {
    if (docs.row_count != hits) return false;
    auto* col = docs.columns.find(fieldName);
    auto* values = col ? std::get_if<api::ColStr>(&col->kind) : nullptr;
    return values && std::ranges::equal(expected, values->v);
  };

  BenchmarkReadIndex index(*writer, benchmarkReadMode(), chunk);
  unsigned covers = 0;
  {
    Signal::listen("retrievalDictionaryGuarded", [&](void* ranges, void*, void*) -> void* {
      auto checked = *(std::span<ReadRange>*)ranges;
      if (checked.size() == 2 && checked[0].kind() == PartKind::TERM_BLOCKS &&
          checked[1].kind() == PartKind::TERM_OFFSETS) ++covers;
      return nullptr;
    });
    auto clear = scope_guard([] { Signal::unlisten("retrievalDictionaryGuarded"); });
    auto check = request(index.reader());
    ASSERT_OK(check);
    ASSERT_TRUE(valid(*check->docList()));
    if (index.engine()) { ASSERT_EQ(1u, covers); }
  }
  ASSERT_TRUE(index.stayedWarm());
  state.counters["dictionary_cover_hits"] = covers;
  state.counters["dictionary_cover_chunks"] = count;
  state.counters["dictionary_working_set_bytes"] = count * chunk;
  if (luxir::unit_tests) {
    state.SkipWithMessage("dictionary fixture checked without timing");
    return;
  }
  if (!rate) {
    runThreaded(state, index, request, workers, reclaim);
    return;
  }
  runThreadedPressure(state, index,
                      [&](const auto& reader, unsigned, uint64_t, uint64_t pinLimit) { return request(reader, pinLimit); },
                      [&](const api::DocList& docs, unsigned, uint64_t) { return valid(docs); },
                      workers, ReclaimPressure{rate});
}

static void BM_DictionaryPressure(benchmark::State& state, int hits) {
  if (!recordingPressure(state)) return;
  dictionaryCoverWorkload(state, hits, false, (uint64_t)state.range(1) * 1024 * 1024);
}

#define DICTIONARY_PRESSURE(name, hits) \
  TUNING_BENCHMARK_CAPTURE(BM_DictionaryPressure, name, hits) \
      ->Args({1, 2048})->Args({8, 2048})->Args({8, 3072})->Args({8, 5120}) \
      ->Args({32, 2048})->Args({32, 3072})->Args({32, 5120})->Iterations(30'000)->UseManualTime()
DICTIONARY_PRESSURE(cover10, 10);
DICTIONARY_PRESSURE(cover100, 100);
#undef DICTIONARY_PRESSURE

const bool threadedIdsRegistered = [] {
  const std::pair<const char*, IdCorpus> corpora[] = {
      {"small", IdCorpus::SMALL}, {"large", IdCorpus::LARGE},
      {"mid", IdCorpus::MID}, {"sparse", IdCorpus::SPARSE}};
  for (auto [label, corpus] : corpora) {
    for (bool own : {false, true}) {
      for (std::string_view suffix : {"", "_reclaim", "_reclaim_paced"}) {
        bool paced = suffix == "_reclaim_paced";
        if (paced && corpus != IdCorpus::MID && corpus != IdCorpus::SPARSE) continue;
        bool reclaim = !suffix.empty();
        auto name = std::format("Tuning/BM_ThreadedRetrieval/ids_{}_{}{}", label, own ? "own" : "same", suffix);
        benchmark::RegisterBenchmark(name, [corpus, own, reclaim, paced](benchmark::State& state) {
          BM_ShuffledIds(state, corpus, idPageHits, (unsigned)state.range(0), own, reclaim, true, paced);
        })->Arg(1)->Arg(8)->Arg(32)->Iterations(30'000)->UseManualTime();
      }
    }
  }
  return true;
}();
#endif

// JSON render corpus: its own tiny collection (one full response batch) so
// the shared bench index is never touched.  One string column followed by
// alternating int/float/double columns makes per-cell column-type branches
// unpredictable - the case that punishes re-dispatching the column variant
// for every cell instead of once per column.
static const std::vector<std::string> FIELDS_MIXED7 = {"id", "a_i", "a_f", "a_d",
                                                       "b_i", "b_f", "b_d"};
// id-sized strings only: per-value fixed costs (key prefix, quoting, short
// escape scans) with almost no payload bytes.
static const std::vector<std::string> FIELDS_ID = {"id"};

// Render an already-built response repeatedly; the request handle stays in
// the caller's scope so the response arena outlives the loop.
// bytes_per_second reports render throughput.
static void renderLoop(benchmark::State& state, const luxir::api::SearchResponse& proto) {
  int64_t fp = -1;
  for (auto _ : state) {
    std::string line = renderSearchResponseBody(proto);
    int64_t ret = (int64_t)line.size();
    benchmark::DoNotOptimize(line.data());
    if (fp != -1) {
      ASSERT_EQ(fp, ret);
    }
    fp = ret;
  }
  state.counters["bytes"] = fp;
  state.SetBytesProcessed(state.iterations() * fp);
  state.counters["rate"] = benchmark::Counter(state.iterations(), benchmark::Counter::kIsRate);
}

static void BM_JsonRender(benchmark::State& state, const std::vector<std::string>& fields,
                          luxir::api::DocFormat format) {
  CollectionHelper helper("jsonbm");
  helper.clear();  // idempotent across variants and repeated --bench runs
  std::vector<Doc> corpus;
  SplitMix64 r(42);
  for (int i = 0; i < 100; i++) {
    corpus.push_back(flatdoc("id", "doc" + std::to_string(i),
                             "a_i", r.rint(1'000'000),
                             "a_f", (float)r.rint(1'000'000) / 100.0f,
                             "a_d", (double)r.rint(1'000'000'000) / 1000.0,
                             "b_i", r.rint(1'000'000),
                             "b_f", (float)r.rint(1'000'000) / 100.0f,
                             "b_d", (double)r.rint(1'000'000'000) / 1000.0));
  }
  helper.indexAll(corpus, UpdateMessage::COMMIT);

  auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
  req->collection("jsonbm");
  req->topDocs("q")
      .allQuery()
      .fields(std::span<const std::string>(fields))
      .documentFormat(format)
      .limit(100);
  req->execute(false);
  ASSERT_NE(req->docList("q"), nullptr);
  ASSERT_EQ(100, req->docList("q")->row_count);
  renderLoop(state, req->responses[0]->proto);
}

// Really big strings: megabyte-scale stored text bodies, the case where the
// per-byte string-escape loop is the whole cost.  Mostly clean prose with
// newlines (escaped) and the occasional quote, so the escape path is
// exercised at a realistic density rather than being dead code.
static std::string makeBody(SplitMix64& r, size_t targetBytes) {
  static constexpr const char* words[] = {
      "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dogs",
      "search", "engine", "column", "stored", "field", "chunk", "postings"};
  std::string s;
  s.reserve(targetBytes + 16);
  int wordsInLine = 0;
  while (s.size() < targetBytes) {
    s += words[r.rint(std::size(words))];
    if (r.rint(97) == 0) s += '"';
    if (++wordsInLine >= 12) {
      s += '\n';
      wordsInLine = 0;
    } else {
      s += ' ';
    }
  }
  return s;
}

static void BM_JsonRenderBody(benchmark::State& state, luxir::api::DocFormat format) {
  size_t bodyBytes = luxir::unit_tests ? 32 * 1024 : 1024 * 1024;
  CollectionHelper helper("jsonbm_body");
  helper.clear();
  std::vector<Doc> corpus;
  SplitMix64 r(7);
  for (int i = 0; i < 10; i++) {
    corpus.push_back(flatdoc("id", "doc" + std::to_string(i),
                             "body_t", makeBody(r, bodyBytes)));
  }
  helper.indexAll(corpus, UpdateMessage::COMMIT);

  auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
  req->collection("jsonbm_body");
  req->topDocs("q")
      .allQuery()
      .fields({"id", "body_t"})
      .documentFormat(format)
      .limit(10);
  req->execute(false);
  ASSERT_NE(req->docList("q"), nullptr);
  ASSERT_EQ(10, req->docList("q")->row_count);
  renderLoop(state, req->responses[0]->proto);
}

static constexpr auto ROWS = luxir::api::DocFormat::ROWS;
static constexpr auto COLS = luxir::api::DocFormat::COLUMNS;

LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, none, FIELDS_NONE, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, int_cols, FIELDS_INT, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, int_rows, FIELDS_INT, ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, str_cols, FIELDS_STR, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, str_rows, FIELDS_STR, ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, mixed4_cols, FIELDS_MIXED, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, mixed4_rows, FIELDS_MIXED, ROWS);

LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, rank_direct_clustered10_cols,
    "rank_low", OrdFixtureFormat::DIRECT, false, false, COLS, 10);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, rank_direct_shuffled100_mixed_rows,
    "rank_near", OrdFixtureFormat::DIRECT, true, true, ROWS, 100);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, rank_zero_clustered100_rows,
    "rank_low", OrdFixtureFormat::PREDICTED, false, false, ROWS, 100);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, rank_zero_shuffled100_mixed_cols,
    "rank_low", OrdFixtureFormat::PREDICTED, true, true, COLS, 100);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, rank_residual_clustered10_mixed_cols,
    "rank_near", OrdFixtureFormat::PREDICTED, false, true, COLS, 10);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, rank_residual_shuffled100_cols,
    "rank_near", OrdFixtureFormat::PREDICTED, true, false, COLS, 100);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, rank_auto_shuffled100_rows,
    "rank_low", OrdFixtureFormat::AUTO, true, false, ROWS, 100);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, rank_half_doc_id_shuffled100_cols,
    "rank_half", OrdFixtureFormat::DIRECT, true, false, COLS, 100);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, tags_set_clustered10_cols,
    "tags_set", OrdFixtureFormat::AUTO, false, false, COLS, 10);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, tags_array_shuffled100_mixed_rows,
    "tags_array", OrdFixtureFormat::AUTO, true, true, ROWS, 100);

LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, whole_rows, NestedSelection::WHOLE, ROWS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, whole_cols, NestedSelection::WHOLE, COLS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, field_rows, NestedSelection::FIELD, ROWS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, field_cols, NestedSelection::FIELD, COLS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, deep_rows, NestedSelection::DEEP, ROWS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, deep_cols, NestedSelection::DEEP, COLS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, owner_rows, NestedSelection::OWNER, ROWS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, owner_cols, NestedSelection::OWNER, COLS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, flat_rows, NestedSelection::FLAT, ROWS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, flat_cols, NestedSelection::FLAT, COLS)->Arg(8)->Arg(4096);

LUXIR_BENCHMARK_CAPTURE(BM_JsonRender, mixed7_cols, FIELDS_MIXED7, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_JsonRender, mixed7_rows, FIELDS_MIXED7, ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_JsonRender, ids_cols, FIELDS_ID, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_JsonRender, ids_rows, FIELDS_ID, ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_JsonRenderBody, body_cols, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_JsonRenderBody, body_rows, ROWS);
