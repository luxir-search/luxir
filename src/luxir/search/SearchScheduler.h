// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <stop_token>
#include <string>

#include "oneapi/tbb/task_arena.h"

#include "luxir/util/DeadlineScheduler.h"

namespace luxir {

/// What searches of each shape (searchShape) recently cost.  Fixed in size: a
/// shape that finds no room takes the place of another one, which is then
/// unknown until it runs again.  Safe for all threads, without locks.
class SearchCosts {
  static constexpr size_t SETS = 4096, WAYS = 4;
  // Each a 32-bit tag of the shape and its cost in microseconds, plus one.
  std::array<std::array<std::atomic<uint64_t>, WAYS>, SETS> entries{};
public:
  static constexpr uint64_t UNKNOWN = UINT64_MAX;
  // The recent high in microseconds: it follows a dearer search at once, and
  // cheaper ones an eighth of the way each.
  uint64_t get(uint64_t shape) const;
  // One that did not complete can only raise the cost.
  void learn(uint64_t shape, uint64_t micros, bool complete);
};

/// How long the calling thread ran or was blocked, in nanoseconds: the time it
/// was not available for other work through its own doing.  Time it was ready
/// but waited for a CPU does not count, as that says how busy the host is.
/// Only differences on one thread mean something.
uint64_t threadHeldNanos();

/// Places searches so that slow ones do not delay fast ones.  A search is cheap
/// if others of its shape recently were.  Cheap ones run at once, on the
/// receiving thread or on a light thread, which are apart from the workers of
/// the task arena.  The rest, and those of an unknown shape, wait for a worker,
/// where collections take turns, but no longer than until its deadline or its
/// stop.
class SearchScheduler {
  struct State;
  const std::shared_ptr<State> state;  // Tasks hold it, as their last steps can outlast the scheduler.
  const uint64_t cheapMicros;
  SearchCosts costs;
  DeadlineScheduler::Slot timer;  // Due with the earliest deadline in the queue, or before it.
public:
  using Task = std::function<void()>;
  using Clock = DeadlineScheduler::Clock;

  struct Stats {
    uint64_t receiver = 0, light = 0, queued = 0;  // Searches placed so far.
    uint64_t lightWaiting = 0, queueWaiting = 0;
    uint64_t queueRunning = 0, lightThreads = 0;
  };

  // cheapMicros 0 turns it off.  At most `workers` searches of the queue run
  // at once, and as many light threads.
  SearchScheduler(oneapi::tbb::task_arena& arena, int workers, uint64_t cheapMicros);
  ~SearchScheduler() { stop(); }

  bool enabled() const { return cheapMicros != 0; }
  bool cheap(uint64_t shape) const { return costs.get(shape) <= cheapMicros; }
  void learn(uint64_t shape, uint64_t nanos, bool complete) { costs.learn(shape, nanos / 1000, complete); }
  void countReceiver();

  // Both throw without having taken the task, once stopped or out of memory.
  void runLight(Task task);
  // A search that is stopped or reaches its deadline before its turn leaves the
  // queue, and `ended` is called instead of the task: on the thread that stops
  // it, on the thread of the timer or, if already stopped, on this one.
  void enqueue(const std::string& collection, Task task, std::stop_token stop, Clock::time_point deadline,
               Task ended);

  // Runs what still waits, and returns when nothing runs any more.
  void stop();
  Stats stats() const;

  SearchScheduler(const SearchScheduler&) = delete;
  SearchScheduler& operator=(const SearchScheduler&) = delete;
};

}
