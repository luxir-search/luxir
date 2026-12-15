// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <stop_token>
#include <utility>

namespace luxir {

class RequestControl {
public:
  enum class StopReason : uint8_t { NONE, EXTERNAL_STOP, DEADLINE, SIBLING_FAILURE };

private:
  using Clock = std::chrono::steady_clock;
  std::stop_token external;
  [[maybe_unused]] std::atomic<StopReason> local = StopReason::NONE;
  [[maybe_unused]] Clock::time_point deadline = Clock::time_point::max();  // Max means no deadline.

public:
  // Set before publishing work. The transport or embedder owns the stop source.
  void setStopToken(std::stop_token token) noexcept { external = std::move(token); }
  const std::stop_token& stopToken() const noexcept { return external; }

  // Only the external token can signal stop so far.
  bool stopRequested() const noexcept { return external.stop_requested(); }
};

} // namespace luxir
