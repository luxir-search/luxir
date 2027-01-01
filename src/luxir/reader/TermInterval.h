// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>
#include <string_view>
#include "luxir/util/MemPool.h"

namespace luxir {

// Closed byte bounds for dictionary reads. The enumerator owns inclusivity.
struct TermInterval {
  std::optional<std::string_view> lower, upper;

  bool whole() const { return !lower && !upper; }
  bool operator==(const TermInterval&) const = default;

  // An inverted range still seeks at its lower bound and visits a terminator.
  std::optional<std::string_view> seekUpper() const {
    return lower && upper && *upper < *lower ? lower : upper;
  }

  bool covers(TermInterval other) const {
    auto end = seekUpper();
    auto otherEnd = other.seekUpper();
    return (!lower || (other.lower && *other.lower >= *lower))
        && (!end || (otherEnd && *otherEnd <= *end));
  }

  bool permitsSeek(std::string_view key) const {
    auto end = seekUpper();
    return (!lower || key >= *lower) && (!end || key <= *end);
  }

  TermInterval copy(MemPool& pool) const {
    auto own = [&](std::optional<std::string_view> key) -> std::optional<std::string_view> {
      if (!key) return std::nullopt;
      if (key->empty()) return std::string_view();
      auto bytes = pool.copy_span(std::span(key->data(), key->size()));
      return std::string_view(bytes.data(), bytes.size());
    };
    return {own(lower), own(upper)};
  }

  static TermInterval prefix(std::string_view key, std::string& successor) {
    if (key.empty()) return {};
    auto length = key.size();
    while (length && (uint8_t)key[length - 1] == 0xff) --length;
    if (!length) return {key, std::nullopt};
    successor.assign(key.substr(0, length));
    successor.back() = (char)((uint8_t)successor.back() + 1);
    return {key, successor};
  }
};

} // namespace luxir
