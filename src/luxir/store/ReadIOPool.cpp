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
  ReadServiceQueue queue;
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
            state->ready.wait(lock, [&] { return state->stopping || !state->queue.empty(); });
            ReadQueueLink* next = state->queue.popExpired(false);
            if (!next) next = state->queue.pop();
            if (!next) return;
            work = static_cast<Work*>(next);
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

bool ReadIOPool::enqueue(std::function<void()> task, const ReadOp* op) {
  if (!task) throw std::invalid_argument("empty read pool task");
  return tryEnqueue(task, op);
}

void ReadIOPool::promote(const ReadOp& op) noexcept {
  if (op.advisory || !op.dest) return;
  std::lock_guard lock(state->mutex);
  ReadQueueLink* queued = state->queue.find(ReadClass::ADVICE, [&](const ReadQueueLink& link) noexcept {
    return static_cast<const Work&>(link).dest == op.dest;
  });
  if (queued) state->queue.reclass(queued, readClass(op), queued->laneContext);
}

bool ReadIOPool::publish(Work* work, ReadClass cls, const ReadContext* context) {
  std::lock_guard lock(state->mutex);
  if (state->stopping) return false;
  work->cls = cls;
  work->laneContext = context;
  state->queue.push(work);
  // A worker may destroy the pool as soon as we unlock.
  state->ready.notify_one();
  return true;
}

} // namespace luxir
