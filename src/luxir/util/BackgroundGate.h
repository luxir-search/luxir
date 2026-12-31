// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <exception>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/task_group.h>

namespace luxir {

// Searches executing in this process, and when the last one ended. A search
// counts while a thread runs its body (SearchEngine::submit and a resumed read-ahead);
// waits outside the body (a min_commit floor) do not count.
class SearchActivity {
  static inline std::atomic<int64_t> inFlight{0};
  static inline std::atomic<int64_t> lastEndNs{INT64_MIN / 2};

public:
  // Searches keep background work narrow this long after the last one ends,
  // so the gaps of a closed-loop client do not reopen the full width.
  static constexpr int64_t WINDOW_NS = 250'000'000;

  static int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  static bool active() {
    return inFlight.load(std::memory_order_relaxed) > 0
        || nowNs() - lastEndNs.load(std::memory_order_relaxed) < WINDOW_NS;
  }
  // Tests: forget the last search so the window is closed.
  static void resetForTests() { lastEndNs.store(INT64_MIN / 2, std::memory_order_relaxed); }

  class Scope {
  public:
    Scope() { inFlight.fetch_add(1, std::memory_order_relaxed); }
    ~Scope() {
      lastEndNs.store(nowNs(), std::memory_order_relaxed);
      inFlight.fetch_sub(1, std::memory_order_relaxed);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
  };
};

// Bounds the threads that background work (vector index builds, merges) adds
// beyond its own while searches are active. Each background job always keeps
// the thread it runs on; helpers it recruits take a permit per unit of work
// and leave when refused, handing their worker back to the pool, where TBB
// gives it to the search arena first. Nothing ever waits for a permit, so the
// gate cannot deadlock a commit or a merge that a search waits on.
class BackgroundGate {
  static inline std::atomic<int> searchHelpers{INT_MAX};  // helpers allowed while searches run
  static inline std::atomic<int> helpers{0};

public:
  // threads: background threads while searches are active, the job's own
  // included. Zero or less: never narrow.
  static void configure(int threads) {
    searchHelpers.store(threads > 0 ? threads - 1 : INT_MAX, std::memory_order_relaxed);
  }
  static int configuredThreads() {
    int limit = searchHelpers.load(std::memory_order_relaxed);
    return limit == INT_MAX ? 0 : limit + 1;
  }
  // Helpers allowed now: unlimited unless searches are active.
  static int helperLimit() {
    int limit = searchHelpers.load(std::memory_order_relaxed);
    return limit == INT_MAX || !SearchActivity::active() ? INT_MAX : limit;
  }
  static bool available() { return helpers.load(std::memory_order_relaxed) < helperLimit(); }
  static bool tryAcquire() {
    int limit = helperLimit();
    int current = helpers.load(std::memory_order_relaxed);
    while (current < limit) {
      if (helpers.compare_exchange_weak(current, current + 1, std::memory_order_relaxed)) return true;
    }
    return false;
  }
  static void release() { helpers.fetch_sub(1, std::memory_order_relaxed); }
  static int helpersInUse() { return helpers.load(std::memory_order_relaxed); }
};

// Runs fn(i) for every i in [0, n): the caller works through the items while
// up to width - 1 helper tasks in the current arena join it under
// BackgroundGate permits. The caller recruits helpers again between its items
// once permits free up, so a loop narrowed by a burst of searches widens when
// the searches stop. The caller is isolated: while it waits it must not pick
// up an unrelated merge or flush. An exception from fn stops the remaining
// items and is rethrown once every helper has left.
template <typename Fn>
void backgroundFor(int64_t n, int64_t width, Fn&& fn) {
  if (n <= 0) return;
  int64_t maxHelpers = std::min(width - 1, n - 1);
  if (maxHelpers <= 0) {
    for (int64_t i = 0; i < n; i++) fn(i);
    return;
  }
  oneapi::tbb::this_task_arena::isolate([&] {
    std::atomic<int64_t> next{0};
    std::atomic<int64_t> live{0};
    oneapi::tbb::task_group tg;
    auto helper = [&] {
      try {
        while (next.load(std::memory_order_relaxed) < n && BackgroundGate::tryAcquire()) {
          struct Release { ~Release() { BackgroundGate::release(); } } release;
          int64_t i = next.fetch_add(1, std::memory_order_relaxed);
          if (i >= n) break;
          fn(i);
        }
      } catch (...) {
        next.store(n, std::memory_order_relaxed);
        live.fetch_sub(1, std::memory_order_relaxed);
        throw;
      }
      live.fetch_sub(1, std::memory_order_relaxed);
    };
    auto recruit = [&] {
      // Only while items remain beyond those the live participants hold.
      while (live.load(std::memory_order_relaxed) < maxHelpers
             && next.load(std::memory_order_relaxed) + live.load(std::memory_order_relaxed) + 1 < n
             && BackgroundGate::available()) {
        live.fetch_add(1, std::memory_order_relaxed);
        tg.run(helper);
      }
    };
    try {
      recruit();
      for (;;) {
        int64_t i = next.fetch_add(1, std::memory_order_relaxed);
        if (i >= n) break;
        fn(i);
        recruit();
      }
    } catch (...) {
      next.store(n, std::memory_order_relaxed);
      try { tg.wait(); } catch (...) {}
      throw;
    }
    tg.wait();
  });
}

}
