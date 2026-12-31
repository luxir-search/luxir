// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <span>

namespace luxir {

// A small batch of grouping keys where most share one: that key, and where the
// others are. An exact sum or count of the batch then takes one pass over all
// values and one step per other key, with no branch or state update per value.
// Where equal keys come in long runs, a walk by run is as cheap.
class MajorityKey {
public:
  static constexpr size_t MAX_KEYS = 256;

private:
  std::array<uint16_t, MAX_KEYS> positions;
  uint32_t count = 0;

public:
  int64_t key = 0;

  // False when no key was found to hold two thirds of the batch, or when runs
  // of equal keys average RUN or more. `changes`: neighbors that differ.
  static constexpr size_t RUN = 16;
  // What `changes` alone rules out. Each of the others changes the key at most twice.
  static bool possible(size_t n, size_t changes) { return n > 0 && RUN * changes >= n && 3 * changes <= 2 * n; }
  bool find(std::span<const int64_t> keys, size_t changes) {
    size_t n = keys.size();
    assert(n <= MAX_KEYS);
    if (!possible(n, changes)) return false;
    int64_t a = keys[n / 4], b = keys[n / 2], c = keys[n - 1 - n / 4];
    key = a == b || a == c ? a : b;
    uint32_t found = 0;
    for (size_t i = 0; i < n; i++) {
      positions[found] = (uint16_t)i;
      found += keys[i] != key;
    }
    count = found;
    return 3 * (size_t)count <= n;
  }

  std::span<const uint16_t> others() const { return {positions.data(), count}; }
};

} // namespace luxir
