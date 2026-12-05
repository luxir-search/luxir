// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <functional>
#include "luxir/store/ReadTypes.h"

namespace luxir {

using OrdinalReadObserver = std::function<void(const ReadRange&)>;

// Test callback. Keep it alive until all retrieval workers have joined.
inline std::atomic<const OrdinalReadObserver*> ordinalReadObserver = nullptr;

inline bool isOrdinalRead(PartKind kind) noexcept {
  return kind == PartKind::COLUMN || kind == PartKind::COLUMN_INDEX ||
         kind == PartKind::TERM_BLOCKS || kind == PartKind::TERM_OFFSETS;
}

inline void observeOrdinalRead(auto&& makeRange) {
  if (auto* observer = ordinalReadObserver.load(std::memory_order_acquire)) [[unlikely]] {
    auto range = makeRange();
    if (range.extent().length()) (*observer)(range);
  }
}

} // namespace luxir
