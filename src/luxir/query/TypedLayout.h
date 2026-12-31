// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <utility>

#include "luxir/query/Spellings.h"

namespace luxir {

// Scoring geometry of a gathered plain-word query. The same membership and
// spellings can have different geometry, for example after a removed stop word.
struct TypedLayout {
  enum class Origin : uint8_t {
    EXCLUDED, ORIGINAL, JOIN, MARK, SPLIT, FREE_CORRECTION, CORRECTION, COMPLETION, SYNONYM
  };

  struct Run {
    int32_t group;
    int32_t firstPlace;
    int32_t endPlace;
    int32_t end;  // Exclusive typed position, including trailing holes. The run starts at 0.

    bool operator==(const Run&) const = default;
  };

  struct Word {
    int32_t run = -1;
    int32_t first = 0;
    int32_t last = 0;
    Origin origin = Origin::EXCLUDED;

    bool operator==(const Word&) const = default;

    // A completion can still supply the original literal occurrence. Its
    // source and its indexed spelling are independent pieces of evidence.
    Origin spelling(const Spelling& s) const {
      if (origin == Origin::EXCLUDED) return origin;
      switch (s.kind) {
        case Spelling::Kind::TYPED: return origin;
        case Spelling::Kind::SPLIT: return Origin::SPLIT;
        case Spelling::Kind::MARK: return Origin::MARK;
        case Spelling::Kind::CORRECTION:
          return s.allowedIn(Reading::TYPED) ? Origin::FREE_CORRECTION : Origin::CORRECTION;
        case Spelling::Kind::COMPLETION: return Origin::COMPLETION;
        case Spelling::Kind::NEIGHBORS: return Origin::EXCLUDED;  // no text of its own
        case Spelling::Kind::SYNONYM: return Origin::SYNONYM;
      }
      std::unreachable();
    }
  };

  std::span<const Run> runs;
  std::span<const Word> words;  // by ordinal in TypedWords::words

  bool operator==(const TypedLayout& other) const {
    return std::ranges::equal(runs, other.runs) && std::ranges::equal(words, other.words);
  }
};

} // namespace luxir
