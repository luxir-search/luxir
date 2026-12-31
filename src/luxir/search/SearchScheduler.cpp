// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "SearchScheduler.h"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <list>
#include <map>
#include <mutex>
#include <optional>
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
  struct Waiter;
  struct Lane {
    std::string collection;
    std::list<Waiter> waiters;
  };
  using Deadlines = std::multimap<Clock::time_point, Waiter*>;
  struct Cancel {
    std::shared_ptr<State> state;
    Waiter* waiter;
    // The call may destroy this object, so it passes the state on by value.
    void operator()() const noexcept { cancel(state, *waiter); }
  };
  // Whoever takes one out of its lane, under the mutex, runs or ends it.
  struct Waiter {
    Task task, ended;
    // The mutex guards these up to `cancellation`.
    bool queued = false;
    bool stopped = false;
    std::list<Lane>::iterator lane;
    std::list<Waiter>::iterator self;
    std::optional<Deadlines::iterator> deadline;
    // Destroying it waits for a call on another thread, which takes the mutex:
    // never destroy a waiter while holding that.
    std::optional<std::stop_callback<Cancel>> cancellation;
  };

  oneapi::tbb::task_arena& arena;
  const size_t workers;
  std::atomic<uint64_t> receiver{0};

  mutable std::mutex mutex;
  bool stopped = false;
  // Collections with waiting searches, the next one to have its turn first.
  std::list<Lane> turns;
  std::unordered_map<std::string, std::list<Lane>::iterator> lanes;
  Deadlines deadlines;  // Of the waiting searches that have one.
  size_t ending = 0;    // Searches taken out of the queue whose `ended` has not returned.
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

  // Moves it from its lane to the end of `to`. The caller holds the mutex.
  void take(Waiter& waiter, std::list<Waiter>& to) noexcept {
    auto lane = waiter.lane;
    to.splice(to.end(), lane->waiters, waiter.self);
    waiter.queued = false;
    if (waiter.deadline) deadlines.erase(*waiter.deadline);
    queueWaiting--;
    if (lane->waiters.empty()) {
      lanes.erase(lane->collection);
      turns.erase(lane);
    }
  }

  // The caller holds the mutex.
  std::list<Waiter> next() noexcept {
    std::list<Waiter> taken;
    auto lane = turns.begin();
    // Its next turn comes after the others.
    turns.splice(turns.end(), turns, lane);
    take(lane->waiters.front(), taken);
    return taken;
  }

  // Ends searches that were taken out of the queue and counted in `ending`.
  void end(std::list<Waiter>& taken) noexcept {
    size_t count = taken.size();
    while (!taken.empty()) {
      run(taken.front().ended);
      taken.pop_front();
    }
    std::lock_guard lock(mutex);
    ending -= count;
    if (ending == 0) queueIdle.notify_all();
  }

  static void cancel(std::shared_ptr<State> state, Waiter& waiter) noexcept {
    std::list<Waiter> taken;
    {
      std::lock_guard lock(state->mutex);
      // Of no effect if a thread has just taken it to run or end it.
      waiter.stopped = true;
      if (!waiter.queued) return;
      state->take(waiter, taken);
      state->ending++;
    }
    state->end(taken);
  }

  void expire(DeadlineScheduler::Slot& timer) noexcept {
    std::list<Waiter> taken;
    {
      std::lock_guard lock(mutex);
      auto now = Clock::now();
      while (!deadlines.empty() && deadlines.begin()->first <= now) {
        take(*deadlines.begin()->second, taken);
        ending++;
      }
      if (!deadlines.empty()) DeadlineScheduler::global().arm(timer, deadlines.begin()->first);
    }
    if (!taken.empty()) end(taken);
  }

  // Runs the search whose turn it is, on a place taken in queueRunning, and
  // passes the place on.  As a new task of the arena, so that other work there
  // also has its turn.
  static void work(const std::shared_ptr<State>& state) noexcept {
    for (;;) {
      std::list<Waiter> taken;
      {
        std::lock_guard lock(state->mutex);
        if (state->turns.empty()) {
          if (--state->queueRunning == 0) state->queueIdle.notify_all();
          return;
        }
        taken = state->next();
      }
      // The search polls its stop token itself from here on.
      taken.front().cancellation.reset();
      run(taken.front().task);
      taken.clear();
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
    : state(std::make_shared<State>(arena, (size_t)std::max(1, workers))), cheapMicros(cheapMicros),
      timer([this] { state->expire(timer); }) {}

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

void SearchScheduler::enqueue(const std::string& collection, Task task, std::stop_token stop,
                              Clock::time_point deadline, Task ended) {
  auto& s = *state;
  // Built outside the queue, so that a failure leaves nothing in it.
  std::list<State::Waiter> added;
  auto& waiter = added.emplace_back();
  waiter.task = std::move(task);
  waiter.ended = std::move(ended);
  waiter.self = added.begin();
  State::Deadlines due;
  if (deadline != Clock::time_point::max()) waiter.deadline = due.emplace(deadline, &waiter);
  // Before it is in the queue: a worker could take it and be done with it at
  // once. A stop until then only leaves a mark.
  if (stop.stop_possible()) waiter.cancellation.emplace(std::move(stop), State::Cancel{state, &waiter});
  {
    std::unique_lock lock(s.mutex);
    if (s.stopped) throw std::runtime_error("the search scheduler has stopped");
    if (waiter.stopped) {
      lock.unlock();
      State::run(waiter.ended);
      return;
    }
    if (auto found = s.lanes.find(collection); found != s.lanes.end()) {
      waiter.lane = found->second;
    } else {
      std::list<State::Lane> lane;
      lane.push_back({collection, {}});
      s.lanes.emplace(collection, lane.begin());
      waiter.lane = lane.begin();
      s.turns.splice(s.turns.end(), lane);
    }
    waiter.lane->waiters.splice(waiter.lane->waiters.end(), added);
    waiter.queued = true;
    s.deadlines.merge(due);
    if (waiter.deadline && *waiter.deadline == s.deadlines.begin()) DeadlineScheduler::global().arm(timer, deadline);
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
    s.queueIdle.wait(lock, [&] { return s.queueRunning == 0 && s.ending == 0; });
    threads.swap(s.lightThreads);
  }
  DeadlineScheduler::global().detach(timer);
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
