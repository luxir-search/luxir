// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadIOPool.h"

#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace luxir {

struct ReadIOPool::State {
  std::mutex mutex;
  std::condition_variable ready;
  Work* head = nullptr;
  Work* tail = nullptr;
  bool stopping = false;
};

ReadIOPool::ReadIOPool(uint32_t threads) : state(std::make_shared<State>()) {
  if (!threads) throw std::invalid_argument("read pool needs threads");
  workers.reserve(threads);
  try {
    for (uint32_t i = 0; i < threads; ++i) {
      workers.emplace_back([state = state]() noexcept {
        for (;;) {
          Work* work;
          {
            std::unique_lock lock(state->mutex);
            state->ready.wait(lock, [&] { return state->stopping || state->head; });
            work = state->head;
            if (!work) return;
            state->head = work->next;
            if (!state->head) state->tail = nullptr;
          }
          work->run();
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
  return tryEnqueue(task);
}

bool ReadIOPool::publish(Work* work) {
  std::lock_guard lock(state->mutex);
  if (state->stopping) return false;
  if (state->tail) state->tail->next = work;
  else state->head = work;
  state->tail = work;
  // A worker may destroy the pool as soon as we unlock.
  state->ready.notify_one();
  return true;
}

} // namespace luxir
