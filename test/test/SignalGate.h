// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "luxir/util/Signal.h"

namespace luxir::test {

// Observe a named worker boundary; optionally hold a particular arrival. A
// copied listener owns its state even if a failed assertion tears down the gate.
class SignalGate {
  struct State {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<std::array<uintptr_t, 3>> calls;
    std::vector<std::chrono::steady_clock::time_point> arrivals; // When each call reached the listener.
    size_t released = 0;
  };
  std::shared_ptr<State> state = std::make_shared<State>();
  std::string_view name;
public:
  struct Subject {
    size_t argument; // Zero-based signal argument.
    const void* expected; // Null observes every subject.
  };

  SignalGate(std::string_view name, size_t first = 0, size_t last = 0, const void* subject = nullptr,
             bool throwOnRelease = false)
      : SignalGate(name, Subject{0, subject}, first, last, throwOnRelease) {}

  SignalGate(std::string_view name, Subject subject, size_t first = 0, size_t last = 0,
             bool throwOnRelease = false) : name(name) {
    if (subject.argument >= 3) throw std::invalid_argument("invalid signal subject argument");
    Signal::listen(name, [s = state, name, first, last, subject, throwOnRelease](void* a, void* b, void* c) -> void* {
      if (subject.expected && std::array{a, b, c}[subject.argument] != subject.expected) return nullptr;
      std::unique_lock lock(s->mutex);
      s->calls.push_back({(uintptr_t)a, (uintptr_t)b, (uintptr_t)c});
      s->arrivals.push_back(std::chrono::steady_clock::now());
      size_t n = s->calls.size();
      s->cv.notify_all();
      if (first && first <= n && n <= std::max(first, last)) {
        EXPECT_TRUE(s->cv.wait_for(lock, std::chrono::seconds(10), [&] { return s->released >= n; }))
          << name << " worker gate expired on arrival " << n;
        if (throwOnRelease) throw std::runtime_error("injected failure at " + std::string(name));
      }
      return nullptr;
    });
  }
  ~SignalGate() { open(); Signal::unlisten(name); }
  void open(size_t through = SIZE_MAX) {
    std::lock_guard lock(state->mutex);
    state->released = through;
    state->cv.notify_all();
  }
  bool wait(size_t n = 1) {
    std::unique_lock lock(state->mutex);
    return state->cv.wait_for(lock, std::chrono::seconds(10), [&] { return state->calls.size() >= n; });
  }
  auto calls() const {
    std::lock_guard lock(state->mutex);
    return state->calls;
  }
  auto arrival(size_t n) const { // One-based, as for wait().
    std::lock_guard lock(state->mutex);
    return state->arrivals.at(n - 1);
  }
};

} // namespace luxir::test
