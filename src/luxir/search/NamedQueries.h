// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "luxir/query/Query.h"
#include "luxir/search/HitDecorator.h"

namespace luxir {

// get_matched_queries: the _matched_queries_ column of one ranked list, naming
// per returned document the named clauses (api::Query.name) it matches.
//
// Each clause gets its own Weight: inside the request's query tree, Boolean
// normalization merges and flattens clauses, so the executed tree no longer
// knows which scorer came from which named node. Only the emitted documents are
// tested, each clause on its own over the whole collection, outside its
// enclosing query and filters (a kNN clause therefore selects its own k
// nearest live documents).
class NamedQueries final : public HitDecorator {
public:
  using Clause = std::pair<std::string_view, Query*>;  // name, lowered query

  static constexpr std::string_view COLUMN = "_matched_queries_";

  // `clauses` must be nonempty with unique names. With `scores` the column is
  // a map of name to the clause's own score, otherwise a list of names; both
  // are ordered by name.
  NamedQueries(std::vector<Clause> clauses, bool scores);

  std::string_view columnName() const override { return COLUMN; }
  void bind(std::span<const QuerySource> sources) override;
  void decorate(std::span<const segdoc> docs, std::span<const uint32_t> rows,
                std::span<api::Val> out, std::pmr::memory_resource& mr) const override;

private:
  std::vector<Clause> clauses;
  bool scores;
  IndexReader* reader = nullptr;
  std::vector<Query::Weight*> weights;  // parallel to clauses
  // Weights that need a whole-index prepare() pass run it once, against the
  // live documents, on the first decorate() call.
  mutable std::vector<std::unique_ptr<Query::Weight::PreparedWeight>> prepared;
  mutable std::once_flag prepareOnce;
};

} // namespace luxir
