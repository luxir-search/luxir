// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>
#include <utility>

namespace luxir {

class ReadScope;
class RequestControl;

struct ReadFrame {
  ReadScope* scope = nullptr;
  RequestControl* caller = nullptr;

  constexpr ReadFrame() noexcept = default;
  constexpr ReadFrame(ReadScope* scope, RequestControl* caller) noexcept : scope(scope), caller(caller) {}

  static constexpr ReadFrame independent(ReadScope* scope = nullptr) noexcept {
    return ReadFrame(scope, nullptr);
  }
};

inline thread_local ReadFrame currentReadFrame;

inline ReadScope* currentReadScope() noexcept { return currentReadFrame.scope; }

// Throws once the caller's request is stopped or past its deadline. Shared
// builds and background work have no caller, and pass.
//
// A listener on "requestCheckpoint" sees every check of a request that can be
// stopped (argument: its RequestControl), so a test can stop one at its Nth.
void checkReadRequest();

// For CPU walks that do not enter the storage read facade: checkReadRequest(),
// and throws in a cancelled task group too.
void pollReadRequest();

// The strided polls below then check at every call.
inline std::atomic<bool> pollEveryCallForTests{false};
inline uint32_t readPollStride(uint32_t every) noexcept {
  return pollEveryCallForTests.load(std::memory_order_relaxed) ? 1 : every;
}

inline constexpr uint32_t READ_POLL_WINDOWS = 16;  // Match windows, blocks, chunks or leaves.
inline constexpr uint32_t READ_POLL_DOCS = 4096;   // Documents, rows or vectors.

// For window loops. The countdown is the thread's, so loops that are entered
// once per small range still reach a check.
inline thread_local uint32_t readWindowsLeft = READ_POLL_WINDOWS;
inline void pollReadWindow() {
  if (--readWindowsLeft != 0) [[likely]] return;
  readWindowsLeft = readPollStride(READ_POLL_WINDOWS);
  pollReadRequest();
}

// For loops over items: one check per `every` calls.
class ReadRequestPoll {
  uint32_t every;
  uint32_t left;

public:
  explicit ReadRequestPoll(uint32_t every = 256) noexcept
      : every(readPollStride(every)), left(this->every) {}
  void operator()() {
    if (--left != 0) [[likely]] return;
    left = every;
    pollReadRequest();
  }
};

class ReadFrameBinding {
  ReadFrame previous;  // Restore borrowed pointers by value, even after the request is destroyed.
public:
  explicit ReadFrameBinding(ReadFrame frame) noexcept : previous(std::exchange(currentReadFrame, frame)) {}
  ~ReadFrameBinding() { currentReadFrame = previous; }
  ReadFrameBinding(const ReadFrameBinding&) = delete;
  ReadFrameBinding& operator=(const ReadFrameBinding&) = delete;
};

template<class F>
decltype(auto) withReadFrame(ReadFrame frame, F&& action) {
  ReadFrameBinding binding(frame);
  return std::forward<F>(action)();
}

template<class F>
decltype(auto) withReadScope(ReadScope* scope, F&& action) {
  return withReadFrame({scope, currentReadFrame.caller}, std::forward<F>(action));
}

} // namespace luxir
