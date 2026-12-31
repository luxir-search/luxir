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

} // namespace

bool hasDecimalDigit(std::string_view text) {
  while (!text.empty()) if (decimalDigit(takeUnit(text))) return true;
  return false;
}

std::optional<int> digitPreservingEdits(const SimilarPattern& pattern, std::string_view term) {
  if (!term.starts_with(pattern.exactLead())) return {};
  term.remove_prefix(pattern.exactLead().size());
  auto typed = pattern.units();
  int length = (int)typed.size();
  int limit = pattern.maxEdits();
  Column before, previous{.last = std::min(length, limit)}, next;
  previous.set(0, 0);
  for (int i = 1; i <= previous.last; ++i) {
    previous.set(i, decimalDigit(typed[(size_t)i - 1]) ? OUTSIDE : std::min(OUTSIDE, 1 + previous.at(i - 1)));
  }
  int best = previous.at(length);
  uint32_t lastUnit = fuzzy_units::NO_UNIT;
  for (int count = 1; !term.empty(); ++count) {
    if (count > length + limit) {
      if (!pattern.isPrefix()) return {};
      break;
    }
    uint32_t unit = pattern.foldUnit(takeUnit(term));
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
        if (pattern.transpositions() && i > 1 && current == lastUnit
            && typed[(size_t)i - 2] == unit && erase && insert) {
          cost = std::min(cost, 1 + before.at(i - 2));
        }
      }
      next.set(i, cost);
    }
    best = pattern.isPrefix() ? std::min(best, next.at(length)) : next.at(length);
    if (pattern.isPrefix() && best == 0) return 0;
    before = previous;
    previous = next;
    lastUnit = unit;
  }
  return best <= limit ? std::optional(best) : std::nullopt;
}

} // namespace luxir
