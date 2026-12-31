// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <dirent.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <oneapi/tbb/task_arena.h>
#include "luxir/index/VectorIndexBuilder.h"
#include "luxir/util/BackgroundGate.h"
#include "luxir/util/Signal.h"
#include "luxir/util/luxir_util.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;
namespace api = luxir::api;

namespace {

// Restores the node's gate width and closes the search window on exit.
class GateGuard {
  int threads = BackgroundGate::configuredThreads();
public:
  explicit GateGuard(int next) { BackgroundGate::configure(next); SearchActivity::resetForTests(); }
  ~GateGuard() { BackgroundGate::configure(threads); SearchActivity::resetForTests(); }
};

// Runs backgroundFor over slow items and reports the most participants seen at once.
int64_t peakParticipants(int64_t items, int64_t width, std::function<void(int64_t)> onItem = {}) {
  std::atomic<int64_t> running{0}, peak{0};
  std::vector<std::atomic<int>> seen((size_t)items);
  oneapi::tbb::task_arena arena((int)width);
  arena.execute([&] {
    backgroundFor(items, width, [&](int64_t i) {
      int64_t now = running.fetch_add(1) + 1;
      int64_t p = peak.load();
      while (p < now && !peak.compare_exchange_weak(p, now)) {}
      seen[(size_t)i]++;
      if (onItem) onItem(i);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      running.fetch_sub(1);
    });
  });
  for (auto& s : seen) EXPECT_EQ(s.load(), 1);
  EXPECT_EQ(BackgroundGate::helpersInUse(), 0);
  return peak.load();
}

}

TEST(BackgroundGateTest, permitsNarrowOnlyWhileSearching) {
  GateGuard gate(3);
  EXPECT_EQ(BackgroundGate::helperLimit(), INT_MAX);
  {
    SearchActivity::Scope searching;
    EXPECT_EQ(BackgroundGate::helperLimit(), 2);
    EXPECT_TRUE(BackgroundGate::tryAcquire());
    EXPECT_TRUE(BackgroundGate::tryAcquire());
    EXPECT_FALSE(BackgroundGate::tryAcquire());
    BackgroundGate::release();
    EXPECT_TRUE(BackgroundGate::tryAcquire());
    BackgroundGate::release();
    BackgroundGate::release();
  }
  // The window outlasts the search, then closes.
  EXPECT_TRUE(SearchActivity::active());
  SearchActivity::resetForTests();
  EXPECT_FALSE(SearchActivity::active());
  EXPECT_EQ(BackgroundGate::helperLimit(), INT_MAX);
  BackgroundGate::configure(-1);
  SearchActivity::Scope searching;
  EXPECT_EQ(BackgroundGate::helperLimit(), INT_MAX);
}

TEST(BackgroundGateTest, loopUsesFullWidthWhenIdleAndCapWhileSearching) {
  GateGuard gate(2);
  EXPECT_GT(peakParticipants(64, 4), 2);
  SearchActivity::Scope searching;
  EXPECT_LE(peakParticipants(64, 4), 2);
}

TEST(BackgroundGateTest, loopWidensWhenSearchesStop) {
  GateGuard gate(1);
  std::optional<SearchActivity::Scope> searching(std::in_place);
  // Narrow to the caller alone for the first half, then idle.
  int64_t peak = peakParticipants(80, 4, [&](int64_t i) {
    if (i == 40 && searching) {
      searching.reset();
      SearchActivity::resetForTests();
    }
  });
  EXPECT_GT(peak, 1);
}

TEST(BackgroundGateTest, loopRethrowsAndReleasesPermits) {
  GateGuard gate(2);
  oneapi::tbb::task_arena arena(4);
  std::atomic<int64_t> ran{0};
  EXPECT_THROW(arena.execute([&] {
    backgroundFor(1000, 4, [&](int64_t i) {
      ran++;
      if (i == 5) throw std::runtime_error("boom");
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    });
  }), std::runtime_error);
  EXPECT_LT(ran.load(), 1000);
  EXPECT_EQ(BackgroundGate::helpersInUse(), 0);
}

namespace {

constexpr int32_t DIMS = 32;

// Pins every thread of the process to a few CPUs, so a build that spreads
// over every worker contends with the searching thread as on a small node.
// Without Linux CPU affinity it never pins.
class PinProcess {
#if defined(__linux__)
  cpu_set_t original;
  static void applyAll(const cpu_set_t& mask) {
    DIR* dir = opendir("/proc/self/task");
    if (!dir) return;
    while (auto* entry = readdir(dir)) {
      if (entry->d_name[0] == '.') continue;
      sched_setaffinity((pid_t)atoi(entry->d_name), sizeof(mask), &mask);
    }
    closedir(dir);
  }
public:
  bool pinned = false;
  explicit PinProcess(int cpus) {
    CPU_ZERO(&original);
    if (sched_getaffinity(0, sizeof(original), &original) != 0 || CPU_COUNT(&original) < cpus + 2) return;
    cpu_set_t narrow;
    CPU_ZERO(&narrow);
    int taken = 0;
    for (int c = 0; c < CPU_SETSIZE && taken < cpus; c++) {
      if (CPU_ISSET(c, &original)) { CPU_SET(c, &narrow); taken++; }
    }
    applyAll(narrow);
    pinned = true;
  }
  ~PinProcess() { if (pinned) applyAll(original); }
#else
public:
  bool pinned = false;
  explicit PinProcess(int) {}
#endif
};

void indexVectors(CollectionHelper& h, int64_t count) {
  SchemaBuilder b;
  auto& f = b.field("emb_v");
  f.type = api::FieldDef_::FieldClass::VECTOR;
  f.dims = DIMS;
  f.metric = api::VectorMetric::L2;
  b.set(h.collection());
  SplitMix64 rng(17);
  std::vector<Doc> docs;
  for (int64_t i = 0; i < count; i++) {
    std::vector<float> v(DIMS);
    for (auto& x : v) x = (float)rng.rint((int64_t)2001) / 1000.0f;
    docs.push_back(flatdoc("id", "d" + std::to_string(i), "emb_v", v));
  }
  h.indexAll(docs);
  h.commit();
}

struct DuringBuild {
  int64_t meanMicros = 0;   // search latency while the build ran
  int maxHelpers = 0;       // helpers seen at a search's end
};

// Exact kNN searches back to back on this thread while a vector build commit
// runs on another. The searching window is held open from before the build
// starts, as under a steady search load.
DuringBuild searchDuringBuild(CollectionHelper& h, std::string_view name) {
  SearchActivity::Scope searching;
  auto build = std::async(std::launch::async, [&] { h.commit({"*"}); });
  DuringBuild result;
  int64_t total = 0, count = 0;
  std::vector<float> q(DIMS, 1.0f);
  while (build.wait_for(std::chrono::seconds(0)) != std::future_status::ready || count < 5) {
    auto start = std::chrono::steady_clock::now();
    auto req = localReq(h.getSearchEngine());
    auto& cur = req->collection(name).topDocs("q").limit(10).fields({"id"});
    cur.rawQuery() = qb::knn(cur.mr(), "emb_v", q, 10, 1, true, 0);
    req->execute(false);
    EXPECT_OK(req);
    total += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    count++;
    result.maxHelpers = std::max(result.maxHelpers, BackgroundGate::helpersInUse());
  }
  build.get();
  result.meanMicros = total / count;
  return result;
}

}

class BackgroundGateBuildTest : public LuxirTest {};

// The latency the gate exists for: an IVF build spread over every worker
// starves a searching thread on a small node; narrowed to its own thread it
// leaves the search a CPU. A 2-CPU pin makes the contention deterministic
// (the wide build runs dozens of workers on two CPUs), so the margin holds
// under CI noise.
TEST_F(BackgroundGateBuildTest, narrowedBuildKeepsSearchLatency) {
  if (std::thread::hardware_concurrency() < 24) GTEST_SKIP() << "too few workers to starve a search on two CPUs";
  IvfTestGuard ivf;
  SearchOverridesGuard rows(VectorIndexBuilder::ivfBuildMinRowsPerTask);
  VectorIndexBuilder::ivfBuildMinRowsPerTask = 64;
  CollectionHelper wide("bg_wide"), narrow("bg_narrow");
  indexVectors(wide, 20000);
  indexVectors(narrow, 20000);
  int64_t builds = VectorIndexBuilder::ivfBuildCountForTests.load();
  DuringBuild wideRun, narrowRun;
  {
    PinProcess pin(2);
    if (!pin.pinned) GTEST_SKIP() << "needs Linux CPU affinity and at least 4 CPUs";
    {
      GateGuard gate(-1);
      wideRun = searchDuringBuild(wide, "bg_wide");
    }
    {
      GateGuard gate(1);
      narrowRun = searchDuringBuild(narrow, "bg_narrow");
    }
  }
  EXPECT_EQ(VectorIndexBuilder::ivfBuildCountForTests.load(), builds + 2);
  EXPECT_EQ(narrowRun.maxHelpers, 0);
  EXPECT_EQ(BackgroundGate::helpersInUse(), 0);
  EXPECT_GT(wideRun.meanMicros, 2 * narrowRun.meanMicros)
      << "wide " << wideRun.meanMicros << "us, narrow " << narrowRun.meanMicros << "us";
}

// Merges admit batches beyond the first only under permits: a merge run while
// searching completes with every document, as an idle one does.
TEST_F(BackgroundGateBuildTest, mergeCompletesWhileSearching) {
  GateGuard gate(1);
  CollectionHelper h("bg_merge");
  for (int s = 0; s < 4; s++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 200; i++) {
      docs.push_back(flatdoc("id", "m" + std::to_string(s * 200 + i), "title_t", "alpha beta " + std::to_string(i),
                             "n_i", (int64_t)i));
    }
    h.indexAll(docs);
    h.commit();
  }
  {
    SearchActivity::Scope searching;
    h.getIndexWriter()->mergeSegments();
  }
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  EXPECT_EQ(reader->segments().size(), 1u);
  EXPECT_EQ(reader->maxDoc(), 800);
  EXPECT_EQ(BackgroundGate::helpersInUse(), 0);
}

// A merge that splits a text field into term ranges keeps progressing while
// searching: the coordinator that queued the ranges holds no running thread,
// so the first range runs without a permit.
TEST_F(BackgroundGateBuildTest, partitionedMergeCompletesWhileSearching) {
  GateGuard gate(1);
  CollectionHelper h("bg_partitioned_merge");
  auto iw = h.getIndexWriter();
  iw->termPartitionMinBytes = 1;
  iw->termPartitionMinRangeBytes = 1;
  iw->termPartitionMaxRanges = 4;
  // Each term is in two docs, so its postings are not inlined in the
  // dictionary and the planner has bytes to cut ranges on.
  for (int s = 0; s < 4; s++) {
    std::vector<Doc> docs;
    for (int pair = 0; pair < 40; pair++) {
      std::string text = "common common";
      for (int i = 0; i < 8; i++) {
        std::string term = "t" + std::to_string(1000 + pair * 8 + i);
        text += " " + term + " " + term;
      }
      for (int copy = 0; copy < 2; copy++) {
        docs.push_back(flatdoc("id", "m" + std::to_string(s * 80 + pair * 2 + copy), "text_w", text));
      }
    }
    h.indexAll(docs);
    h.commit();
  }
  std::atomic<int> ranges = 0;
  Signal::listen("termRangeStreamsCheckedOut", [&](void*, void*, void*) -> void* { ranges++; return nullptr; });
  auto unlisten = scope_guard([] { Signal::unlisten("termRangeStreamsCheckedOut"); });

  std::promise<void> done;
  auto finished = done.get_future();
  auto searching = std::make_unique<SearchActivity::Scope>();
  std::thread merge([&] {
    try {
      iw->mergeSegments();
      done.set_value();
    } catch (...) {
      done.set_exception(std::current_exception());
    }
  });
  bool whileSearching = finished.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
  // Close the search window so a starved merge finishes and the test ends.
  searching.reset();
  SearchActivity::resetForTests();
  merge.join();
  finished.get();

  ASSERT_GT(ranges.load(), 1) << "the text field did not partition";
  EXPECT_TRUE(whileSearching) << "the merge made no progress while searching";
  EXPECT_EQ(BackgroundGate::helpersInUse(), 0);
  auto reader = iw->snapshots.readers.getReader();
  EXPECT_EQ(reader->segments().size(), 1u);
  EXPECT_EQ(reader->maxDoc(), 320);
}
