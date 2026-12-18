// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <stop_token>
#include <utility>

namespace luxir {

class RequestInterrupted;

class RequestControl {
public:
  enum class StopReason : uint8_t { NONE, EXTERNAL_STOP, DEADLINE, SIBLING_FAILURE, SCHEDULER_CANCELLED };
  using Clock = std::chrono::steady_clock;

private:
  static constexpr uint8_t checkPolicy = UINT8_MAX;
  std::stop_token external;
  std::atomic<uint8_t> stop = 0;  // Unbound, policy to check, or a latched cause.
  enum class FailureState : uint8_t { EMPTY, WRITING, READY };
  std::atomic<FailureState> failureState = FailureState::EMPTY;
  Clock::time_point deadline = Clock::time_point::max();  // Max means no deadline.
  std::exception_ptr failure;  // First escaping task failure, published before signaling its siblings.

  StopReason latch(StopReason reason) noexcept {
    auto seen = stop.load(std::memory_order_acquire);
    while (!seen || seen == checkPolicy) {
      if (stop.compare_exchange_weak(seen, (uint8_t)reason, std::memory_order_acq_rel)) return reason;
    }
    return (StopReason)seen;
  }

  StopReason observePolicy() noexcept {
    // Deadline first: a transport may also signal a stop when its call expires.
    if (deadline != Clock::time_point::max() && Clock::now() >= deadline) return latch(StopReason::DEADLINE);
    if (stopRequested()) return latch(StopReason::EXTERNAL_STOP);
    return StopReason::NONE;
  }

public:
  // Set before publishing work. The transport or embedder owns the stop source.
  void bindCancellation(std::stop_token token, Clock::time_point until = Clock::time_point::max()) noexcept {
    external = std::move(token);
    deadline = until;
    auto seen = stop.load(std::memory_order_relaxed);
    if (!seen || seen == checkPolicy) {
      stop.store(external.stop_possible() || deadline != Clock::time_point::max() ? checkPolicy : 0,
                 std::memory_order_relaxed);
    }
  }
  void setStopToken(std::stop_token token) noexcept { bindCancellation(std::move(token), deadline); }
  const std::stop_token& stopToken() const noexcept { return external; }
  Clock::time_point stopDeadline() const noexcept { return deadline; }

  // Decode loops only sample the token.
  bool stopRequested() const noexcept { return external.stop_requested(); }
  // False while nothing can stop the request: check() is then a single load.
  bool bound() const noexcept { return stop.load(std::memory_order_relaxed) != 0; }

  StopReason observe() noexcept {
    auto seen = stop.load(std::memory_order_acquire);
    return seen == checkPolicy ? observePolicy() : (StopReason)seen;
  }
  StopReason latchedReason() const noexcept {
    auto seen = stop.load(std::memory_order_acquire);
    return seen == checkPolicy ? StopReason::NONE : (StopReason)seen;
  }

  void check();
  [[noreturn]] void taskCancelled();
  void taskFailed(const RequestInterrupted& interrupted) noexcept;
  void taskFailed(std::exception_ptr error) noexcept;
  std::exception_ptr primaryFailure() const noexcept {
    return failureState.load(std::memory_order_acquire) == FailureState::READY ? failure : std::exception_ptr();
  }
};

class RequestInterrupted final : public std::exception {
public:
  const RequestControl::StopReason reason;
  explicit RequestInterrupted(RequestControl::StopReason reason) noexcept : reason(reason) {}
  const char* what() const noexcept override { return "search interrupted"; }
};

inline void RequestControl::check() {
  auto seen = stop.load(std::memory_order_acquire);
  if (!seen) return;
  auto reason = seen == checkPolicy ? observePolicy() : (StopReason)seen;
  if (reason != StopReason::NONE) [[unlikely]] throw RequestInterrupted(reason);
}

inline void RequestControl::taskCancelled() {
  check();
  auto reason = primaryFailure() ? StopReason::SIBLING_FAILURE : StopReason::SCHEDULER_CANCELLED;
  throw RequestInterrupted(latch(reason));
}

inline void RequestControl::taskFailed(const RequestInterrupted& interrupted) noexcept {
  latch(interrupted.reason);
}

inline void RequestControl::taskFailed(std::exception_ptr error) noexcept {
  if (latchedReason() != StopReason::NONE) return;
  auto empty = FailureState::EMPTY;
  if (failureState.compare_exchange_strong(empty, FailureState::WRITING, std::memory_order_acquire)) {
    failure = std::move(error);
    failureState.store(FailureState::READY, std::memory_order_release);
    failureState.notify_all();
  } else if (empty == FailureState::WRITING) {
    failureState.wait(FailureState::WRITING, std::memory_order_acquire);
  }
  latch(StopReason::SIBLING_FAILURE);
}

} // namespace luxir
