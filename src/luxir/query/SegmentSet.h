// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include "luxir/reader/SkipStats.h"
#include "luxir/util/MemPool.h"

namespace luxir {

// Immutable included ordinals in one reader view. Words belong to a finalized root or the request pool.
class SegmentSet {
  friend class SegmentMask;
  const uint64_t* words = nullptr;
  size_t segments = 0; // A null pointer denotes ALL (0) or EMPTY (SIZE_MAX).

  SegmentSet(const uint64_t* words, size_t segments) : words(words), segments(segments) {}

  template<bool Union>
  SegmentSet combine(auto&& pool, SegmentSet other) const {
    if (covers(other)) return Union ? *this : other;
    if (other.covers(*this)) return Union ? other : *this;
    assert(words && other.words && segments == other.segments);
    auto word = [&](size_t i) {
      if constexpr (Union) return words[i] | other.words[i];
      else return words[i] & other.words[i];
    };
    size_t count = (segments + 63) / 64;
    bool any = false, every = true;
    for (size_t i = 0; i < count; ++i) {
      auto full = i + 1 == count && segments % 64 ? (1ULL << (segments % 64)) - 1 : UINT64_MAX;
      any |= word(i) != 0;
      every &= word(i) == full;
    }
    if (every) return {};
    if (!any) return empty();
    if (SkipStats::enabled) SkipStats::segmentMaskWords += (int64_t)count;
    auto bits = pool.template make_span<uint64_t>(count);
    for (size_t i = 0; i < count; ++i) bits[i] = word(i);
    return SegmentSet(bits.data(), segments);
  }

public:
  SegmentSet() = default;
  static SegmentSet empty() { return SegmentSet(nullptr, SIZE_MAX); }
  bool all() const { return !words && segments == 0; }
  bool none() const { return !words && segments == SIZE_MAX; }
  bool operator==(const SegmentSet&) const = default;

  bool test(size_t ord) const {
    if (!words) return all();
    assert(ord < segments);
    return (words[ord / 64] & (1ULL << (ord % 64))) != 0;
  }

  // The pool is anything with make_span<T>(n).
  template<typename Includes>
  static SegmentSet select(auto&& pool, size_t segments, Includes includes) {
    size_t count = 0;
    for (size_t i = 0; i < segments; ++i) count += includes(i);
    if (count == segments) return {};
    if (!count) return empty();
    size_t words = (segments + 63) / 64;
    if (SkipStats::enabled) SkipStats::segmentMaskWords += (int64_t)words;
    auto bits = pool.template make_span<uint64_t>(words);
    std::ranges::fill(bits, 0);
    for (size_t i = 0; i < segments; ++i) if (includes(i)) bits[i / 64] |= 1ULL << (i % 64);
    return SegmentSet(bits.data(), segments);
  }

  bool covers(SegmentSet other) const {
    if (all() || other.none() || *this == other) return true;
    if (none() || other.all()) return false;
    assert(segments == other.segments);
    for (size_t i = 0; i < (segments + 63) / 64; ++i) if (other.words[i] & ~words[i]) return false;
    return true;
  }
  SegmentSet unite(auto&& pool, SegmentSet other) const { return combine<true>(pool, other); }
  SegmentSet intersect(auto&& pool, SegmentSet other) const { return combine<false>(pool, other); }
};

} // namespace luxir
