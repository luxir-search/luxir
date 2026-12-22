// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "luxir/query/Query.h"
#include "luxir/search/HitDecorator.h"

namespace luxir {

class KnnSelection;

// matched_queries: the _matched_queries_ column of one ranked list, naming per
// returned document the named clauses (api::Query.name) it matches.
//
// Each clause is tested on its own, for the emitted documents only: inside
// the list's query tree, Boolean normalization merges and flattens clauses, so
// the executed tree no longer knows which scorer came from which named node.
//
// A clause that selects within its domain (kNN) matches what it selected in
// the search itself. A kNN leaf (under boosts or a constant score) reads the
// selection its list's own prepare kept (KnnSelection): the top k over its
// effective input domain, or the actual ANN selection, not cut to what a
// fusion source passed on. Any other domain-consuming clause, or a kNN whose
// selection was not kept (a deduplicated twin, a cached result), is prepared
// again within its list's filters (and fusion filters) over the live
// documents. Other clauses give the same answer inside or outside the
// filters, since a hit already passed them, and are tested alone.
class NamedQueries final : public HitDecorator {
public:
  struct Clause {
    std::string_view name;
    // The query tested for the clause: the named clause itself, or for one
    // that consumes its domain, the clause within its list's filters.
    Query* query;
    // A kNN leaf's kept selection, the boosts between the name and the leaf
    // that scale its raw score and, under a constant score, that score.
    const KnnSelection* selection = nullptr;
    float boost = 1.0f;
    std::optional<float> constant;
  };

  static constexpr std::string_view COLUMN = "_matched_queries_";

  // `clauses` must be nonempty with unique names. With `scores` the column is
  // a map of name to the clause's own score, otherwise a list of names; both
  // are ordered by name.
  NamedQueries(std::vector<Clause> clauses, bool scores);

  std::string_view columnName() const override { return COLUMN; }
  void bind(std::span<const QuerySource> sources) override;
  void decorate(std::span<const segdoc> docs, std::span<const uint32_t> rows,
                StoredValues, std::span<api::Val> out, std::pmr::memory_resource& mr) const override;

private:
  std::vector<Clause> clauses;
  bool scores;
  IndexReader* reader = nullptr;
  std::vector<Query::Weight*> weights;  // parallel to clauses
  // Settled on the first decorate() call: whether each clause reads its kept
  // selection, and for the others that need a whole-index prepare() pass,
  // that pass against the live documents.
  mutable std::vector<bool> kept;
  mutable std::vector<std::unique_ptr<Query::Weight::PreparedWeight>> prepared;
  mutable std::once_flag prepareOnce;
};

} // namespace luxir
