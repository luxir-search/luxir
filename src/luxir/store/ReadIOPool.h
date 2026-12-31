// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include "ReadServiceQueue.h"

namespace luxir {

// Backend-owned blocking I/O executor. The worker count bounds active I/O; callers budget pending work.
// Workers take queued work in ReadServiceQueue order. Work with an expired context goes first: a task
// given a context must give its op up without I/O once that context has expired (ReadContext::check).
class ReadIOPool {
  struct Work : ReadQueueLink {  // Links under State::mutex.
    const char* dest = nullptr;  // Its op's destination, which names it to promote; null for none.
    virtual ~Work() = default;
    virtual void run() noexcept = 0;  // Takes ownership from the worker.
  };

  template <class F> struct Task final : Work {
    F call;
    explicit Task(F&& call) noexcept : call(std::move(call)) {}
    void run() noexcept override {
      F local(std::move(call));
      delete this;
      local();
    }
  };

  struct State;
  std::shared_ptr<State> state;
  std::vector<std::thread> workers;
  void stop() noexcept;
  bool publish(Work* work, ReadClass cls, const ReadContext* context);  // Takes ownership only on acceptance.
public:
  explicit ReadIOPool(uint32_t threads);
  ~ReadIOPool();  // Drains accepted work.
  ReadIOPool(const ReadIOPool&) = delete;
  ReadIOPool& operator=(const ReadIOPool&) = delete;
  uint32_t concurrency() const noexcept { return (uint32_t)workers.size(); }
  template <class F> static constexpr size_t queuedBytes() noexcept { return sizeof(Task<F>); }

  // Consumes task on acceptance. False means the pool is stopping.
  // A refusal or exception leaves task intact. Accepted tasks must not throw.
  // A task for an op takes its place in order of service from the op; others count as required data.
  template <class F> bool tryEnqueue(F& task, const ReadOp* op = nullptr) {
    static_assert(std::is_nothrow_move_constructible_v<F> && std::is_nothrow_move_assignable_v<F>);
    ReadClass cls = op ? readClass(*op) : ReadClass::DATA;  // Before the move: op may be in task.
    const ReadContext* context = op ? op->context : nullptr;
    const char* dest = op ? op->dest : nullptr;
    auto* work = new Task<F>(std::move(task));
    work->dest = dest;
    auto restore = [&]() noexcept {
      task = std::move(work->call);
      delete work;
    };
    try {
      if (publish(work, cls, context)) return true;
    } catch (...) {
      restore();
      throw;
    }
    restore();
    return false;
  }

  bool enqueue(std::function<void()> task, const ReadOp* op = nullptr);
  // ReadSource::promote: queued advice for op's destination takes op's class.
  void promote(const ReadOp& op) noexcept;
};

} // namespace luxir
