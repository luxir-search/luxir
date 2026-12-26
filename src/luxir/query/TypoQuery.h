// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "Query.h"
#include "Spellings.h"

namespace luxir {

// Documents that have some typed words, or what may stand for them: other
// spellings, and neighbors written as one word (see Spellings).
//
// Each word is a place, to be covered once: by an edge of its own or by one that
// covers it and its neighbors. An edge scores as a dis_max of the fields, each
// with its best spelling. Edges that cover every place once are added, times the
// factor of the reading that allows all their spellings. Where words may be
// missing there is no reading of the whole, so each edge takes its own best one.
// A document has the score of its best edges and reading. None are listed for
// that: it is the best path over the places.
class TypoQuery final : public Query {
  TypedWords typed;
  float tie;
  int32_t minMatch;

public:
  // Look for windows to pass over whatever that costs.
  static inline bool lookAheadForTests = false;

  class Scorer : public Query::Scorer {
  public:
    // How the current document's words were read, if all of them have to match.
    virtual std::optional<Reading> reading() = 0;
  };

  // minMatch is how many places have to be covered, 0 for all of them.
  TypoQuery(const TypedWords& typed, float tie, int32_t minMatch);

  const TypedWords& getTyped() const { return typed; }
  float getTie() const { return tie; }
  int32_t requiredPlaces() const {
    int32_t n = (int32_t)typed.places.size();
    return minMatch <= 0 ? n : std::min(minMatch, n);
  }

  // Chosen once per request, for every weight.
  const Spellings& spellings(Context& context) const;

  bool equalsSameKind(const Query& other) const override;
  uint64_t hashImpl() const override;
  void validateLogicalImpl(PlanningContext& context, float multiplier = 1.0f) const override;
  FilterKeyScope appendFilterKey(FilterKeyBuilder& out, const FilterKeyContext& ctx) const override;
  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;
  Query::Weight* createWeight(Context& context, int32_t flags, float multiplier = 1.0f) override;
  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;
  bool recoverableAsPredicate() const noexcept override { return true; }
};

} // namespace luxir
