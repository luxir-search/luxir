// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace luxir {

inline constexpr char VALUE_START = '\x02';
inline constexpr char VALUE_END = '\x03';

inline bool hasValueMarks(std::string_view text) {
  return text.find_first_of("\x02\x03") != std::string_view::npos;
}

inline std::string_view separateValueMarks(std::string_view text, std::string& buffer) {
  if (!hasValueMarks(text)) return text;
  buffer.assign(text);
  for (char& byte : buffer) {
    if (byte == VALUE_START || byte == VALUE_END) byte = ' ';
  }
  return buffer;
}

// Coordinates in the same frame as the query's real words. A missing
// coordinate never becomes a word, a posting, or a scoring contribution.
struct PhraseAnchors {
  int32_t start = -1;
  int32_t end = -1;

  bool hasStart() const { return start >= 0; }
  bool hasEnd() const { return end >= 0; }
  bool whole() const { return hasStart() && hasEnd(); }
  bool any() const { return hasStart() || hasEnd(); }
  bool operator==(const PhraseAnchors&) const = default;
};

// Per-thread counters for a marked-phrase read probe.
struct MarkedPhraseStats {
  int64_t zonesSkipped = 0;
  int64_t endsRead = 0;
  int64_t positionsRead = 0;
  int64_t normsRead = 0;
  static inline thread_local MarkedPhraseStats* probe = nullptr;
};

} // namespace luxir
