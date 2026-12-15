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

namespace luxir {

// Backend-owned blocking I/O executor. The worker count bounds active I/O; callers budget pending work.
class ReadIOPool {
  struct Work {
    Work* next = nullptr;  // Queue link, under State::mutex.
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
  bool publish(Work* work);  // Takes ownership only on acceptance.
public:
  explicit ReadIOPool(uint32_t threads);
  ~ReadIOPool();  // Drains accepted work.
  ReadIOPool(const ReadIOPool&) = delete;
  ReadIOPool& operator=(const ReadIOPool&) = delete;
  uint32_t concurrency() const noexcept { return (uint32_t)workers.size(); }
  template <class F> static constexpr size_t queuedBytes() noexcept { return sizeof(Task<F>); }

  // Consumes task on acceptance. False means the pool is stopping.
  // A refusal or exception leaves task intact. Accepted tasks must not throw.
  template <class F> bool tryEnqueue(F& task) {
    static_assert(std::is_nothrow_move_constructible_v<F> && std::is_nothrow_move_assignable_v<F>);
    auto* work = new Task<F>(std::move(task));
    auto restore = [&]() noexcept {
      task = std::move(work->call);
      delete work;
    };
    try {
      if (publish(work)) return true;
    } catch (...) {
      restore();
      throw;
    }
    restore();
    return false;
  }

  bool enqueue(std::function<void()> task);
};

} // namespace luxir
