// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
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

// CPU walks that do not enter the storage read facade still check the caller.
void pollReadRequest();

class ReadRequestPoll {
  size_t visited = 0;

public:
  void operator()() {
    if ((++visited & 255) == 0) pollReadRequest();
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
