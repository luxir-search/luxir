// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>

#include "luxir/util/Clock.h"
#include "luxir/util/Metrics.h"

namespace luxir {

// TimedMutex histogram upper bounds in nanoseconds: Metrics.h backgroundBounds.
inline constexpr std::array<uint64_t, backgroundBounds.size()> timedMutexBoundNanos = [] {
  std::array<uint64_t, backgroundBounds.size()> out{};
  for (size_t i = 0; i < out.size(); i++) out[i] = (uint64_t)(backgroundBounds[i] * 1e9);
  return out;
}();

// A mutex that records how long each hold lasts and how long contended lockers
// waited, so a stall can be traced to the lock. An uncontended lock adds two
// clock reads. The counters change only while the mutex is held, so a holder
// reads a consistent set (countsLocked).
class TimedMutex {
public:
  // Holds and waits at least this long count as long.
  static constexpr uint64_t LONG_NANOS = 100'000'000;

  struct Times {
    std::array<uint64_t, backgroundBounds.size() + 1> buckets{};  // per bucket, not cumulative; +Inf last
    uint64_t count = 0, nanos = 0, maxNanos = 0;
    uint64_t longCount = 0;  // at least LONG_NANOS

    void add(uint64_t ns) {
      size_t bucket = 0;
      while (bucket < timedMutexBoundNanos.size() && ns > timedMutexBoundNanos[bucket]) ++bucket;
      buckets[bucket]++;
      count++;
      nanos += ns;
      if (ns > maxNanos) maxNanos = ns;
      if (ns >= LONG_NANOS) longCount++;
    }
  };

  struct Counts {
    Times holds;
    Times waits;  // contended acquisitions only
    const char* maxHoldSite = "";  // the Site of the longest hold
  };

  // Names the work the calling thread does while it holds a TimedMutex, so the
  // longest hold can be attributed. The innermost Site on the thread wins;
  // holds outside any Site are "other".
  class Site {
    const char* previous;

  public:
    explicit Site(const char* name) : previous(std::exchange(current, name)) {}
    ~Site() { current = previous; }
    Site(const Site&) = delete;
    Site& operator=(const Site&) = delete;
  };

private:
  static inline thread_local const char* current = "other";
  std::mutex mutex;
  std::atomic<std::thread::id> owner{};
  std::chrono::steady_clock::time_point acquired;  // under mutex
  const char* site = "";                           // under mutex
  Counts counts;                                   // under mutex

  void held(std::chrono::steady_clock::time_point now) {
    acquired = now;
    site = current;
    owner.store(std::this_thread::get_id(), std::memory_order_relaxed);
  }

public:
  TimedMutex() = default;
  TimedMutex(const TimedMutex&) = delete;
  TimedMutex& operator=(const TimedMutex&) = delete;

  void lock() {
    if (mutex.try_lock()) {
      held(std::chrono::steady_clock::now());
      return;
    }
    auto start = std::chrono::steady_clock::now();
    mutex.lock();
    auto now = std::chrono::steady_clock::now();
    counts.waits.add(nanosSince(start, now));
    held(now);
  }

  bool try_lock() {
    if (!mutex.try_lock()) return false;
    held(std::chrono::steady_clock::now());
    return true;
  }

  void unlock() {
    uint64_t ns = nanosSince(acquired);
    if (ns > counts.holds.maxNanos) counts.maxHoldSite = site;
    counts.holds.add(ns);
    owner.store(std::thread::id(), std::memory_order_relaxed);
    mutex.unlock();
  }

  // Whether the calling thread holds the mutex; any thread may ask.
  bool heldByCurrentThread() const {
    return owner.load(std::memory_order_relaxed) == std::this_thread::get_id();
  }

  // Caller holds the mutex. Its own hold is not counted yet.
  const Counts& countsLocked() const { return counts; }
};

} // namespace luxir
