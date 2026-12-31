// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "ControlExecutor.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "luxir/util/log.h"
#include "luxir/util/thread.h"

namespace luxir {

ControlExecutor::ControlExecutor(int n, int reserved, const char* prefix) : prefix(prefix) {
  n = std::max(1, n);
  this->reserved = std::clamp(reserved, 0, n - 1);
  width = n;
  live = n;
  threads.reserve((size_t)n);
  try {
    for (int i = 0; i < n; i++) threads.emplace_back([this, i] { runThread(i); });
  } catch (...) {
    stop();
    throw;
  }
}

void ControlExecutor::push(std::move_only_function<void()> run, bool urgent) {
  {
    std::lock_guard lock(mutex);
    if (live == 0) throw std::runtime_error("control executor is stopped");
    (urgent ? priority : tasks).push_back(std::move(run));
  }
  if (reserved) wake.notify_all();
  else wake.notify_one();
}

void ControlExecutor::runThread(int index) {
  char name[16];
  snprintf(name, sizeof(name), "%s%d", prefix, index);
  nameThisThread(name);
  bool priorityOnly = index < reserved;
  std::unique_lock lock(mutex);
  auto runnable = [&] { return !priority.empty() || ((!priorityOnly || stopping) && !tasks.empty()); };
  for (;;) {
    wake.wait(lock, [&] { return stopping || runnable(); });
    if (!runnable()) {
      live--;
      return;
    }
    auto& queue = priority.empty() ? tasks : priority;
    auto task = std::move(queue.front());
    queue.pop_front();
    busy.fetch_add(1, std::memory_order_relaxed);
    lock.unlock();
    try {
      task();
    } catch (const std::exception& e) {
      LOG_ERROR("control task failed: {}", e.what());
    } catch (...) {
      LOG_ERROR("control task failed: unknown exception");
    }
    // Destroy the task's captures before reporting it done.
    task = nullptr;
    completed.fetch_add(1, std::memory_order_relaxed);
    busy.fetch_sub(1, std::memory_order_relaxed);
    lock.lock();
  }
}

void ControlExecutor::stop() {
  {
    std::lock_guard lock(mutex);
    if (stopping) return;
    stopping = true;
  }
  wake.notify_all();
  // All workers drain both queues at shutdown. Enqueue succeeds while any
  // worker remains, including from a running task or a writer completion.
  for (auto& thread : threads) thread.join();
}

ControlExecutor::Stats ControlExecutor::stats() const {
  Stats out;
  out.threads = (uint64_t)width;
  {
    std::lock_guard lock(mutex);
    out.queued = tasks.size() + priority.size();
  }
  out.busy = busy.load(std::memory_order_relaxed);
  out.completed = completed.load(std::memory_order_relaxed);
  return out;
}

}  // namespace luxir
