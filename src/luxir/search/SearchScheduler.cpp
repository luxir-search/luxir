// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "SearchScheduler.h"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <list>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <time.h>
#include <unistd.h>

#include "luxir/util/ErrorLog.h"
#include "luxir/util/TaskWork.h"
#include "luxir/util/thread.h"

namespace luxir {

static uint32_t tagOf(uint64_t shape) { return (uint32_t)(shape >> 32); }

uint64_t SearchCosts::get(uint64_t shape) const {
  for (const auto& entry : entries[shape % SETS]) {
    uint64_t value = entry.load(std::memory_order_relaxed);
    if (value && (uint32_t)(value >> 32) == tagOf(shape)) return (uint32_t)value - 1;
  }
  return UNKNOWN;
}

void SearchCosts::learn(uint64_t shape, uint64_t micros, bool complete) {
  micros = std::min<uint64_t>(micros, UINT32_MAX - 1);
  auto pack = [&](uint64_t cost) { return ((uint64_t)tagOf(shape) << 32) | (cost + 1); };
  auto& set = entries[shape % SETS];
  std::atomic<uint64_t>* vacant = nullptr;
  for (auto& entry : set) {
    uint64_t value = entry.load(std::memory_order_relaxed);
    if (!value) {
      if (!vacant) vacant = &entry;
    } else if ((uint32_t)(value >> 32) == tagOf(shape)) {
      uint64_t old = (uint32_t)value - 1;
      if (micros < old) {
        if (!complete) return;
        micros = old - (old - micros + 7) / 8;
      }
      // Of two that learn at once, one is lost.
      entry.store(pack(micros), std::memory_order_relaxed);
      return;
    }
  }
  if (!complete) return;
  // Any victim will do, but not always the same: two shapes that evict each
  // other would both stay unknown.
  if (!vacant) vacant = &set[(TaskClock{}() >> 10) % WAYS];
  vacant->store(pack(micros), std::memory_order_relaxed);
}

namespace {

uint64_t threadCpuNanos() {
  timespec t{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return (uint64_t)t.tv_sec * 1'000'000'000 + (uint64_t)t.tv_nsec;
}

// The thread's schedstat: "<ns on a CPU> <ns ready without one> <slices>".
class SchedStat {
  int fd = -1;
public:
  SchedStat() {
    fd = ::open("/proc/thread-self/schedstat", O_RDONLY | O_CLOEXEC);
    uint64_t ready;
    if (fd >= 0 && !read(ready)) {
      ::close(fd);
      fd = -1;
    }
  }
  ~SchedStat() { if (fd >= 0) ::close(fd); }
  // False where the kernel does not keep it; the file is then absent or all zero.
  bool read(uint64_t& readyNanos) const {
    if (fd < 0) return false;
    char text[96];
    ssize_t n = ::pread(fd, text, sizeof(text) - 1, 0);
    if (n <= 0) return false;
    text[n] = '\0';
    char* end;
    uint64_t ran = strtoull(text, &end, 10);
    readyNanos = strtoull(end, nullptr, 10);
    return ran != 0;
  }
};

}

uint64_t threadHeldNanos() {
  static thread_local SchedStat stat;
  uint64_t ready;
  // Without it, blocked time is left out rather than time spent waiting for a
  // CPU counted: that would make every search look expensive on a busy host.
  return stat.read(ready) ? TaskClock{}() - ready : threadCpuNanos();
}

struct SearchScheduler::State {
  struct Lane {
    std::string collection;
    std::deque<Task> tasks;
  };

  oneapi::tbb::task_arena& arena;
  const size_t workers;
  std::atomic<uint64_t> receiver{0};

  mutable std::mutex mutex;
  bool stopped = false;
  // Collections with waiting searches, the next one to have its turn first.
  std::list<Lane> turns;
  std::unordered_map<std::string, std::list<Lane>::iterator> lanes;
  size_t queueWaiting = 0;
  size_t queueRunning = 0;  // Holds a place for a task on its way to a worker, too.
  uint64_t queued = 0;
  std::condition_variable queueIdle;

  std::deque<Task> lightTasks;
  size_t lightIdle = 0;
  uint64_t light = 0;
  std::condition_variable lightReady;
  std::vector<std::thread> lightThreads;

  State(oneapi::tbb::task_arena& arena, size_t workers) : arena(arena), workers(workers) {}

  static void run(Task& task) noexcept {
    try {
      task();
    } catch (...) {
      logCurrentException({"search.schedule", {}, {}, {}});
    }
    task = nullptr;
  }

  // The caller holds the mutex.
  Task next() {
    auto lane = turns.begin();
    Task task = std::move(lane->tasks.front());
    lane->tasks.pop_front();
    queueWaiting--;
    if (lane->tasks.empty()) {
      lanes.erase(lane->collection);
      turns.erase(lane);
    } else {
      turns.splice(turns.end(), turns, lane);
    }
    return task;
  }

  // Runs the search whose turn it is, on a place taken in queueRunning, and
  // passes the place on.  As a new task of the arena, so that other work there
  // also has its turn.
  static void work(const std::shared_ptr<State>& state) noexcept {
    for (;;) {
      Task task;
      {
        std::lock_guard lock(state->mutex);
        if (state->turns.empty()) {
          if (--state->queueRunning == 0) state->queueIdle.notify_all();
          return;
        }
        task = state->next();
      }
      run(task);
      {
        std::lock_guard lock(state->mutex);
        if (state->turns.empty()) {
          if (--state->queueRunning == 0) state->queueIdle.notify_all();
          return;
        }
      }
      if (start(state)) return;
    }
  }

  static bool start(const std::shared_ptr<State>& state) noexcept {
    try {
      // Isolation also covers waits outside the request's fan-out scope.
      state->arena.enqueue([state] { oneapi::tbb::this_task_arena::isolate([&] { work(state); }); });
      return true;
    } catch (...) {
      return false;
    }
  }

  void workLight(size_t index) noexcept {
    char name[16];
    snprintf(name, sizeof(name), "luxir_lite_%zu", index);
    nameThisThread(name);
    std::unique_lock lock(mutex);
    for (;;) {
      if (lightTasks.empty()) {
        if (stopped) return;
        lightIdle++;
        lightReady.wait(lock, [&] { return stopped || !lightTasks.empty(); });
        lightIdle--;
        continue;
      }
      Task task = std::move(lightTasks.front());
      lightTasks.pop_front();
      lock.unlock();
      run(task);
      lock.lock();
    }
  }
};

SearchScheduler::SearchScheduler(oneapi::tbb::task_arena& arena, int workers, uint64_t cheapMicros)
    : state(std::make_shared<State>(arena, (size_t)std::max(1, workers))), cheapMicros(cheapMicros) {}

void SearchScheduler::countReceiver() { state->receiver.fetch_add(1, std::memory_order_relaxed); }

void SearchScheduler::runLight(Task task) {
  auto& s = *state;
  std::lock_guard lock(s.mutex);
  if (s.stopped) throw std::runtime_error("the search scheduler has stopped");
  if (s.lightIdle <= s.lightTasks.size() && s.lightThreads.size() < s.workers) {
    // Started when first needed: HTTP alone seldom uses them.
    try {
      s.lightThreads.reserve(s.workers);
      s.lightThreads.emplace_back([&s, index = s.lightThreads.size()] { s.workLight(index); });
    } catch (...) {
      if (s.lightThreads.empty()) throw;
    }
  }
  s.lightTasks.push_back(std::move(task));
  s.light++;
  s.lightReady.notify_one();
}

void SearchScheduler::enqueue(const std::string& collection, Task task) {
  auto& s = *state;
  {
    std::lock_guard lock(s.mutex);
    if (s.stopped) throw std::runtime_error("the search scheduler has stopped");
    if (auto found = s.lanes.find(collection); found != s.lanes.end()) {
      found->second->tasks.push_back(std::move(task));
    } else {
      std::list<State::Lane> lane;
      lane.push_back({collection, {}});
      lane.front().tasks.push_back(std::move(task));
      s.lanes.emplace(collection, lane.begin());
      s.turns.splice(s.turns.end(), lane);
    }
    s.queueWaiting++;
    s.queued++;
    if (s.queueRunning == s.workers) return;
    s.queueRunning++;
  }
  // Without memory for the task of the arena, the search runs here.
  if (!State::start(state)) State::work(state);
}

void SearchScheduler::stop() {
  auto& s = *state;
  std::vector<std::thread> threads;
  {
    std::unique_lock lock(s.mutex);
    s.stopped = true;
    s.queueIdle.wait(lock, [&] { return s.queueRunning == 0; });
    threads.swap(s.lightThreads);
  }
  s.lightReady.notify_all();
  for (auto& thread : threads) thread.join();
}

SearchScheduler::Stats SearchScheduler::stats() const {
  auto& s = *state;
  std::lock_guard lock(s.mutex);
  return {s.receiver.load(std::memory_order_relaxed), s.light, s.queued,
          s.lightTasks.size(), s.queueWaiting, s.queueRunning, s.lightThreads.size()};
}

}
