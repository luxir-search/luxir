// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace luxir {

// A phrase with at least two terms. Positions are relative to the first term.
// An empty position list means consecutive terms.
struct PhraseRow {
  std::string_view first, last;
  std::span<const std::string_view> inner = {};
  std::span<const int32_t> positions = {};

  size_t size() const { return inner.size() + 2; }
  std::string_view term(size_t i) const {
    return i == 0 ? first : i == inner.size() + 1 ? last : inner[i - 1];
  }
  int32_t position(size_t i) const { return positions.empty() ? (int32_t)i : positions[i]; }
  int32_t width() const { return positions.empty() ? (int32_t)inner.size() + 1 : positions.back(); }
  bool shortConsecutive() const { return positions.empty() && inner.size() <= 1; }
};

} // namespace luxir
