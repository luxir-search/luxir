// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadIOPool.h"

#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace luxir {

struct ReadIOPool::State {
  std::mutex mutex;
  std::condition_variable ready;
  std::deque<std::function<void()>> queue;
  size_t capacity;
  bool stopping = false;
  explicit State(size_t capacity) : capacity(capacity) {}
};

ReadIOPool::ReadIOPool(uint32_t threads, size_t queuedOps) : state(std::make_shared<State>(queuedOps)) {
  if (!threads || !queuedOps) throw std::invalid_argument("read pool needs threads and queue capacity");
  workers.reserve(threads);
  try {
    for (uint32_t i = 0; i < threads; ++i) {
      workers.emplace_back([state = state]() noexcept {
        for (;;) {
          std::function<void()> task;
          {
            std::unique_lock lock(state->mutex);
            state->ready.wait(lock, [&] { return state->stopping || !state->queue.empty(); });
            if (state->queue.empty()) return;
            task = std::move(state->queue.front());
            state->queue.pop_front();
          }
          task();
        }
      });
    }
  } catch (...) { stop(); throw; }
}

void ReadIOPool::stop() noexcept {
  {
    std::lock_guard lock(state->mutex);
    state->stopping = true;
  }
  state->ready.notify_all();
  for (auto& worker : workers) {
    // A last owner may be released by a completion; the worker retains State until it drains.
    if (worker.get_id() == std::this_thread::get_id()) worker.detach();
    else worker.join();
  }
}

ReadIOPool::~ReadIOPool() { stop(); }

bool ReadIOPool::enqueue(std::function<void()> task) {
  if (!task) throw std::invalid_argument("empty read pool task");
  {
    std::lock_guard lock(state->mutex);
    if (state->stopping || state->queue.size() == state->capacity) return false;
    state->queue.push_back(std::move(task));
  }
  state->ready.notify_one();
  return true;
}

} // namespace luxir
