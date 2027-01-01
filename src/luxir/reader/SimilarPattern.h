// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <optional>
#include <span>
#include <stdint.h>
#include <string_view>
#include <vector>

#include "LevenshteinAutomaton.h"

namespace luxir {

// A word, or the beginning of one, and how far a term may be from it.
// Distance counts edits over code points (fuzzy_units). With transpositions an
// adjacent swap is one edit (optimal string alignment). A beginning is as far
// from a term as from the term's closest beginning, the empty one included.
// The leading `exactUnits` code points must match byte for byte, and edits
// apply to what follows them.
//
// The text is in indexed form (normalized or analyzed, and fitted) and must
// outlive the pattern.
class SimilarPattern {
public:
  static constexpr int MAX_EDITS = 2;

private:
  static constexpr size_t WORD_UNITS = 64;

  std::string_view text;
  std::string_view lead;  // The bytes that must match exactly.
  std::vector<uint32_t> all;  // Units of the text, the lead's first.
  size_t leadCount;
  int limit;
  bool beginning;
  bool swaps;
  bool caseless;
  // Where each unit occurs in the tail, one bit per position, and in caseless
  // patterns its other letter cases too. Set for tails of at most WORD_UNITS units.
  std::array<uint64_t, 128> asciiPositions{};
  std::vector<std::pair<uint32_t, uint64_t>> otherPositions;

  uint64_t positionsOf(uint32_t unit) const {
    if (unit < 128) return asciiPositions[unit];
    for (const auto& [other, positions] : otherPositions) {
      if (other == unit) return positions;
    }
    return 0;
  }

  // Hyyro's bit-parallel optimal string alignment (2003): one word holds the
  // vertical differences of a matrix column, so a unit costs a fixed number of
  // operations whatever the tail's length.
  int wordDistance(std::string_view token) const {
    int n = (int)units().size();
    uint64_t last = 1ull << (n - 1);
    uint64_t up = ~0ull;
    uint64_t down = 0;
    uint64_t zero = 0;
    uint64_t previous = 0;
    int distance = n;
    int best = n;
    int consumed = 0;
    for (size_t i = 0; i < token.size();) {
      // Past this many units the distance only grows.
      if (++consumed > n + limit) return beginning ? best : limit + 1;
      uint32_t unit = (uint8_t)token[i];
      if (unit < 0x80) [[likely]] {
        i++;
      } else {
        int len = fuzzy_units::sequenceAt(token, i);
        unit = len == 0 ? fuzzy_units::INVALID_UNIT | unit
            : fuzzy_units::decodeSequence((const uint8_t*)token.data() + i, len);
        i += (size_t)std::max(len, 1);
      }
      uint64_t match = positionsOf(unit);
      uint64_t swap = swaps ? ((~zero & match) << 1) & previous : 0;
      zero = (((match & up) + up) ^ up) | match | down | swap;
      uint64_t right = down | ~(zero | up);
      uint64_t left = zero & up;
      if (right & last) distance++;
      else if (left & last) distance--;
      right = (right << 1) | 1;
      up = (left << 1) | ~(zero | right);
      down = right & zero;
      previous = match;
      best = std::min(best, distance);
    }
    return beginning ? best : distance;
  }

  int automatonDistance(std::string_view token) const {
    auto a = automaton();
    auto state = a.start();
    for (char c : token) {
      state = a.step(state, (uint8_t)c);
      if (!a.canMatch(state)) return limit + 1;
    }
    return a.isMatch(state) ? a.matchDistance(state) : limit + 1;
  }

public:
  explicit SimilarPattern(std::string_view text, int maxEdits, bool prefix = false,
                          bool transpositions = true, int exactUnits = 0, bool caseless = false)
      : text(text), lead(text.substr(0, fuzzy_units::prefixBytes(text, exactUnits))),
        all(text.size()), leadCount((size_t)fuzzy_units::count(lead)), limit(maxEdits),
        beginning(prefix), swaps(transpositions), caseless(caseless) {
    assert(maxEdits >= 0 && maxEdits <= MAX_EDITS);
    all.resize((size_t)fuzzy_units::decode(text, all.data()));
    if (caseless) {
      for (size_t i = leadCount; i < all.size(); i++) all[i] = foldUnit(all[i]);
    }
    auto tail = units();
    if (tail.size() > WORD_UNITS) return;
    auto occurs = [&](uint32_t unit, uint64_t bit) {
      if (unit < 128) {
        asciiPositions[unit] |= bit;
        return;
      }
      auto known = std::ranges::find(otherPositions, unit, &std::pair<uint32_t, uint64_t>::first);
      if (known != otherPositions.end()) known->second |= bit;
      else otherPositions.emplace_back(unit, bit);
    };
    for (size_t i = 0; i < tail.size(); i++) {
      occurs(tail[i], 1ull << i);
      if (!caseless || tail[i] > 0x10ffff) continue;
      for (int32_t other : automaton::caseAlternates((int32_t)tail[i])) occurs((uint32_t)other, 1ull << i);
    }
  }

  std::string_view getText() const { return text; }
  std::string_view exactLead() const { return lead; }
  std::span<const uint32_t> leadUnits() const { return std::span(all).first(leadCount); }
  // The units after the lead, which edits apply to.
  std::span<const uint32_t> units() const { return std::span(all).subspan(leadCount); }
  int maxEdits() const { return limit; }
  bool isPrefix() const { return beginning; }
  bool transpositions() const { return swaps; }
  bool ignoresCase() const { return caseless; }
  uint32_t foldUnit(uint32_t unit) const {
    return caseless ? automaton::simpleCaseFold(unit) : unit;
  }

  // Reads the pattern's units, so it must not outlive the pattern.
  LevenshteinAutomaton automaton() const {
    return LevenshteinAutomaton(units(), limit, beginning, swaps, caseless);
  }

  // The token's distance, or none when it is above the pattern's edits.
  std::optional<int> edits(std::string_view token) const {
    if (!token.starts_with(lead)) return {};
    token.remove_prefix(lead.size());
    size_t n = units().size();
    int distance = n == 0 || n > WORD_UNITS ? automatonDistance(token) : wordDistance(token);
    return distance <= limit ? std::optional(distance) : std::nullopt;
  }

  // How close a term at this distance is, from 0 to 1. One edit matters more
  // in a shorter word. Lengths are in code points, like the distance.
  float similarity(int edits, std::string_view term) const {
    int length = (int)units().size();
    if (!beginning) length = std::min(length, fuzzy_units::count(term.substr(lead.size())));
    length += (int)leadCount;
    return length > 0 ? 1.0f - (float)edits / (float)length : 1.0f;
  }
};

} // namespace luxir
