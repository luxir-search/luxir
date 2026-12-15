// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cassert>
#include <cstdint>
#include <exception>
#include <semaphore>
#include <utility>

namespace luxir::cache {

// One result for a fill, including its retries and split ops.
class FetchOutcome {
  static constexpr uint32_t ready = uint32_t(1) << 31;
  std::atomic<uint32_t> state = 0;  // Ready bit or number registered to park.
  std::counting_semaphore<ready - 1> parked = std::counting_semaphore<ready - 1>(0);
  std::exception_ptr error;  // Written once by the producer before publishing ready.
public:
  void publish(std::exception_ptr failure = {}) noexcept {
    error = std::move(failure);
    uint32_t count = state.exchange(ready, std::memory_order_release);
    assert(count < ready);
    if (count) parked.release(count);
  }

  std::exception_ptr wait() noexcept {
    uint32_t seen = state.load(std::memory_order_acquire);
    while (!(seen & ready)) {
      if (seen == ready - 1) std::terminate();
      if (state.compare_exchange_weak(seen, seen + 1, std::memory_order_acquire)) {
        parked.acquire();
        assert(state.load(std::memory_order_acquire) == ready);
        break;
      }
    }
    return error;
  }
};

} // namespace luxir::cache
