// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/CacheCore.h"

namespace luxir::cache {
class Engine;

// One enrolled root. Children borrow its lifetime; moves never leave and re-enter the gate.
class HeadroomTicket {
  friend class Engine;
  Engine* engine = nullptr; // Retained by the enclosing facade or live ledger; null means no enrollment.
  uint64_t generation; // Valid only while engine is non-null.
  uint32_t stripe; // The enrollment stripe, regardless of the thread that releases it.
  void resetActive() noexcept;
public:
  HeadroomTicket() = default;
  ~HeadroomTicket() { reset(); }
  HeadroomTicket(const HeadroomTicket&) = delete;
  HeadroomTicket& operator=(const HeadroomTicket&) = delete;
  HeadroomTicket(HeadroomTicket&& other) noexcept;
  HeadroomTicket& operator=(HeadroomTicket&& other) noexcept;
  bool active() const noexcept { return engine != nullptr; }
  void reset() noexcept { if (engine) resetActive(); }
  void absorb(HeadroomTicket& other) noexcept; // Keeps the older grace period, without allocating.
};

} // namespace luxir::cache
