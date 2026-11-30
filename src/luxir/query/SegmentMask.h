// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "SegmentSet.h"

namespace luxir {

// Raw membership of one root in its validation context.
class SegmentMask {
  std::vector<uint64_t> included;
  size_t segments;
  size_t excludedCount = 0;

public:
  // Populated during planning only for explain or profiling.
  std::vector<std::string> reasons;

  explicit SegmentMask(size_t segments) : included((segments + 63) / 64, UINT64_MAX), segments(segments) {
    if (segments % 64) included.back() = (1ULL << (segments % 64)) - 1;
  }

  // Borrow only after membership is finalized; the compact view carries no diagnostics.
  SegmentSet consumers() const {
    if (!prunesAny()) return {};
    if (none()) return SegmentSet::empty();
    return SegmentSet(included.data(), segments);
  }

  bool test(size_t ord) const noexcept {
    assert(ord < segments);
    return (included[ord / 64] & (1ULL << (ord % 64))) != 0;
  }
  void exclude(size_t ord) noexcept {
    assert(test(ord));
    included[ord / 64] &= ~(1ULL << (ord % 64));
    ++excludedCount;
  }

  bool prunesAny() const noexcept { return excludedCount != 0; }
  bool none() const noexcept { return segments != 0 && excludedCount == segments; }
};

} // namespace luxir
