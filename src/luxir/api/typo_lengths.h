// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace luxir::api {

// Shared grammar for JSON and expr: word lengths written as text, "4,8". Appends
// them to `lengths`; how many there may be and which is checked with the query.
template <typename Lengths>
bool splitTypoLengths(std::string_view text, Lengths& lengths) {
  const char* at = text.data();
  const char* end = at + text.size();
  auto skipSpaces = [&] { while (at != end && *at == ' ') ++at; };
  for (;;) {
    int32_t length = 0;
    skipSpaces();
    auto [next, ec] = std::from_chars(at, end, length);
    if (ec != std::errc()) return false;
    lengths.push_back(length);
    at = next;
    skipSpaces();
    if (at == end) return true;
    if (*at++ != ',') return false;
  }
}

} // namespace luxir::api
