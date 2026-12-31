// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "PhraseAnchors.h"

#include <cstdint>
#include <span>
#include <string_view>

namespace luxir {
class Query;

// A query's term language. Test indexed bytes (fitted first when applicable).
// Calls are thread-safe and allocation-free. The predicate lives as long as
// its query. Expansion limits affect postings reads, not this language.
class TermPredicate {
public:
  virtual bool accepts(std::string_view term) const = 0;

protected:
  ~TermPredicate() = default;
};

class QueryVisitor {
public:
  enum class Occur : uint8_t { MUST, SHOULD, FILTER, MUST_NOT };
  // Indexed term, with the product of path boosts and term/field weights.
  // Meaningful only through scoring occurrences. Combined-field weights
  // affect frequency before saturation, not the final score linearly.
  // Views are borrowed from the query/context pool.
  virtual void term(std::string_view field, std::string_view text, float boost) = 0;
  // The alternatives at each query position, within slop. The slot array is
  // valid only during this call. Term views borrow query/context storage.
  // The default reports every alternative through term().
  virtual void phrase(std::string_view field, std::span<const std::span<const std::string_view>> slots,
                      std::span<const int32_t> positions, int32_t slop, float boost) {
    (void)positions;
    (void)slop;
    for (auto slot : slots) {
      for (auto text : slot) term(field, text, boost);
    }
  }
  virtual void markedPhrase(std::string_view field, std::span<const std::span<const std::string_view>> slots,
                            std::span<const int32_t> positions, int32_t slop, PhraseAnchors, float boost) {
    phrase(field, slots, positions, slop, boost);
  }
  // Indexed terms the query accepts by a pattern rather than by name.
  virtual void pattern(std::string_view /*field*/, const TermPredicate& /*accepts*/,
                       float /*boost*/, const Query& query) {
    leaf(query);
  }
  // Select the visitor for children under this occurrence, or null to skip.
  // The default visits everything except MUST_NOT.
  virtual QueryVisitor* sub(Occur occur, const Query& /*parent*/) {
    return occur == Occur::MUST_NOT ? nullptr : this;
  }
  // Terms cannot be enumerated request-wide; inspection is incomplete.
  virtual void leaf(const Query& /*query*/) {}
protected:
  ~QueryVisitor() = default;
};
} // namespace luxir
