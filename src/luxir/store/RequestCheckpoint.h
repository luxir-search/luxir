// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "ReadScopeBinding.h"
#include "RequestControl.h"
#include "luxir/util/Signal.h"

namespace luxir {

// Loop checkpoints for the request bound on this thread (currentReadFrame.caller).
// Each throws RequestInterrupted once that request is stopped or past its
// deadline; the throw unwinds every lane through the request's own handler.
// Shared builds and background work bind no caller, so their loops never stop
// for one requester.
//
// A listener on the "requestCheckpoint" signal sees every checkpoint of a bound
// request (argument: its RequestControl), and while any listener is registered
// the strided polls check at every call. Tests stop a request at its Nth
// checkpoint this way.

inline constexpr uint32_t kRequestPollWindows = 16;  // Match windows, blocks and chunks.
inline constexpr uint32_t kRequestPollDocs = 4096;   // Documents, rows or vectors.

// One check, for coarse units: a segment, a share, a dictionary scan.
inline void checkRequest() {
  auto* control = currentReadFrame.caller;
  if (!control || !control->bound()) return;
  Signal::emit("requestCheckpoint", control);
  control->check();
}

// For window loops: a thread-local countdown checks every kRequestPollWindows
// calls, so loops entered once per small range still reach a check.
inline thread_local uint32_t requestPollLeft = kRequestPollWindows;
inline void pollRequest() {
  if (--requestPollLeft != 0) [[likely]] return;
  requestPollLeft = Signal::observed() ? 1 : kRequestPollWindows;
  checkRequest();
}

// For per-document loops: a local countdown, one check per `every` ticks.
class RequestPoll {
  uint32_t every;
  uint32_t left;
public:
  explicit RequestPoll(uint32_t every = kRequestPollDocs) noexcept
      : every(Signal::observed() ? 1 : every), left(this->every) {}
  void tick() {
    if (--left != 0) [[likely]] return;
    left = every;
    checkRequest();
  }
};

} // namespace luxir
