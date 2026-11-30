// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>

namespace luxir {

// Resolved by the collection owner; zero durations disable shared-store admission.
struct SnapshotFreshnessPolicy {
  std::chrono::milliseconds poll{};
  std::chrono::milliseconds margin{};
  std::chrono::milliseconds retention{};
  bool enabled() const { return margin.count() != 0; }
};

} // namespace luxir
