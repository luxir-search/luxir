// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <exception>
#include <semaphore>
#include <utility>
#include "RequestControl.h"

namespace luxir::cache {

// One result for a fill, including its retries and split ops.
class FetchOutcome {
public:
  enum class WaitPoint { BEFORE_REGISTER, REGISTERED, BEFORE_ACQUIRE, ACQUIRED };
  struct WaitProbe {
    void* context;
    void (*visit)(void*, WaitPoint) noexcept;
  };
  inline static thread_local const WaitProbe* waitProbeForTests = nullptr;
  inline static thread_local uint64_t* sliceTimeoutsForTests = nullptr;

private:
  static constexpr uint32_t ready = uint32_t(1) << 31;
  // Bounds extra pin retention asleep after a stop or sibling failure. Completion wakes
  // immediately and a deadline clips the sleep.
  static constexpr auto stopSlice = std::chrono::milliseconds(32);
  std::atomic<uint32_t> state = 0;  // Ready bit or number registered to park.
  std::counting_semaphore<ready - 1> parked = std::counting_semaphore<ready - 1>(0);
  std::exception_ptr error;  // Written once by the producer before publishing ready.
  void depart() noexcept {
    uint32_t count = state.load(std::memory_order_relaxed);
    while (!(count & ready)) {
      assert(count);
      if (state.compare_exchange_weak(count, count - 1, std::memory_order_relaxed)) break;
    }
  }

  bool registerWaiter(uint32_t& seen, const WaitProbe* probe = nullptr) noexcept {
    while (!(seen & ready)) {
      if (seen == ready - 1) std::terminate();
      if (probe) [[unlikely]] probe->visit(probe->context, WaitPoint::BEFORE_REGISTER);
      if (state.compare_exchange_weak(seen, seen + 1, std::memory_order_acquire)) return true;
    }
    return false;
  }

  std::exception_ptr waitControlled(RequestControl& control) {
    control.check();
    uint32_t seen = state.load(std::memory_order_acquire);
    auto* probe = waitProbeForTests;
    if (registerWaiter(seen, probe)) {
      if (probe) [[unlikely]] probe->visit(probe->context, WaitPoint::REGISTERED);
      try {
        for (;;) {
          control.check();
          if (state.load(std::memory_order_acquire) & ready) break;
          if (probe) [[unlikely]] probe->visit(probe->context, WaitPoint::BEFORE_ACQUIRE);
          auto until = std::min(control.stopDeadline(), RequestControl::Clock::now() + stopSlice);
          bool acquired = parked.try_acquire_until(until);
          if (acquired) {
            if (probe) [[unlikely]] probe->visit(probe->context, WaitPoint::ACQUIRED);
          } else if (auto* timeouts = sliceTimeoutsForTests) [[unlikely]] {
            if (RequestControl::Clock::now() >= until) ++*timeouts;
          }
        }
      } catch (const RequestInterrupted&) {
        depart();
        throw;
      }
    }
    control.check();
    return error;
  }

public:
  void publish(std::exception_ptr failure = {}) noexcept {
    publish(std::move(failure), [] {});
  }

  template<class BeforePost>
  void publish(std::exception_ptr failure, BeforePost beforePost) noexcept {
    error = std::move(failure);
    uint32_t count = state.exchange(ready, std::memory_order_release);
    assert(count < ready);
    beforePost();
    if (count) parked.release(count);
  }

  std::exception_ptr wait() noexcept {
    uint32_t seen = state.load(std::memory_order_acquire);
    if (registerWaiter(seen)) {
      parked.acquire();
      assert(state.load(std::memory_order_acquire) == ready);
    }
    return error;
  }
  std::exception_ptr wait(RequestControl* control) {
    return control ? waitControlled(*control) : wait();
  }

  uint32_t parkedCountForTests() const noexcept {
    return state.load(std::memory_order_relaxed) & (ready - 1);
  }
};

} // namespace luxir::cache
