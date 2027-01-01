// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "DigitEdits.h"

#include <array>

#include <uni_algo/prop.h>

#include "luxir/reader/SimilarPattern.h"

namespace luxir {
namespace {

bool decimalDigit(uint32_t unit) {
  if (unit < 128) return unit - '0' < 10;
  return unit <= 0x10ffff && una::codepoint::prop((char32_t)unit).General_Category_Nd();
}

uint32_t takeUnit(std::string_view& text) {
  int len = fuzzy_units::sequenceAt(text, 0);
  uint32_t unit = len <= 1 ? (uint8_t)text[0] | (len == 0 ? fuzzy_units::INVALID_UNIT : 0)
      : fuzzy_units::decodeSequence((const uint8_t*)text.data(), len);
  text.remove_prefix((size_t)std::max(len, 1));
  return unit;
}

constexpr int OUTSIDE = SimilarPattern::MAX_EDITS + 1;

// Columns span just the typed prefixes within the length difference allowed
// by the edit budget. A swap reaches back two columns.
struct Column {
  int first = 0;
  int last = -1;
  std::array<int, 2 * SimilarPattern::MAX_EDITS + 1> costs{};

  int at(int i) const { return first <= i && i <= last ? costs[(size_t)(i - first)] : OUTSIDE; }
  void set(int i, int cost) { costs[(size_t)(i - first)] = cost; }
};

template <bool Limited>
std::optional<int> digitDistance(std::span<const uint32_t> typed, std::string_view term, int limit,
                                 bool prefix, bool swaps, bool caseless, std::span<const uint8_t> positions = {}) {
  int length = (int)typed.size();
  auto allowed = [&](int cost, int i) {
    if constexpr (Limited) return cost <= positions[(size_t)i] ? cost : OUTSIDE;
    return cost;
  };
  Column before, previous{.last = std::min(length, limit)}, next;
  previous.set(0, 0);
  for (int i = 1; i <= previous.last; ++i) {
    int cost = decimalDigit(typed[(size_t)i - 1]) ? OUTSIDE : std::min(OUTSIDE, 1 + previous.at(i - 1));
    previous.set(i, allowed(cost, i));
  }
  int best = previous.at(length);
  uint32_t lastUnit = fuzzy_units::NO_UNIT;
  for (int count = 1; !term.empty(); ++count) {
    if (count > length + limit) {
      if (!prefix) return {};
      break;
    }
    uint32_t unit = takeUnit(term);
    if (caseless) unit = automaton::simpleCaseFold(unit);
    bool insert = !decimalDigit(unit);
    next.first = std::max(0, count - limit);
    next.last = std::min(length, count + limit);
    for (int i = next.first; i <= next.last; ++i) {
      int cost = insert ? std::min(OUTSIDE, 1 + previous.at(i)) : OUTSIDE;
      if (i > 0) {
        uint32_t current = typed[(size_t)i - 1];
        bool erase = !decimalDigit(current);
        if (erase && i > next.first) cost = std::min(cost, 1 + next.at(i - 1));
        if (current == unit) cost = std::min(cost, previous.at(i - 1));
        else if (erase && insert) cost = std::min(cost, 1 + previous.at(i - 1));
        if (swaps && i > 1 && current == lastUnit
            && typed[(size_t)i - 2] == unit && erase && insert) {
          cost = std::min(cost, allowed(1 + before.at(i - 2), i - 1));
        }
      }
      next.set(i, allowed(cost, i));
    }
    best = prefix ? std::min(best, next.at(length)) : next.at(length);
    if (prefix && best == 0) return 0;
    before = previous;
    previous = next;
    lastUnit = unit;
  }
  return best <= limit ? std::optional(best) : std::nullopt;
}

} // namespace

bool hasDecimalDigit(std::string_view text) {
  while (!text.empty()) if (decimalDigit(takeUnit(text))) return true;
  return false;
}

std::optional<int> digitPreservingEdits(const SimilarPattern& pattern, std::string_view term) {
  if (!term.starts_with(pattern.exactLead())) return {};
  return digitDistance<false>(pattern.units(), term.substr(pattern.exactLead().size()), pattern.maxEdits(),
                              pattern.isPrefix(), pattern.transpositions(), pattern.ignoresCase());
}

std::optional<int> digitPreservingEdits(std::span<const uint32_t> typed, std::string_view term,
                                        int edits, std::span<const uint8_t> positions) {
  return digitDistance<true>(typed, term, edits, false, true, true, positions);
}

} // namespace luxir
