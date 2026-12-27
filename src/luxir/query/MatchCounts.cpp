// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "MatchCounts.h"

#include <algorithm>
#include <vector>

#include "BooleanQuery.h"
#include "ReadDeclarer.h"
#include "ToParentQuery.h"
#include "TypoQuery.h"

namespace luxir {

void MatchCursor::setSegment(int32_t segment) {
  this->segment = segment;
  reader = nullptr;
}

void MatchCursor::read(std::span<const int32_t> docs, std::span<int64_t> costs) {
  if (docs.empty()) return;
  if (!reader || docs.front() < last) {
    pool.rewind(empty);
    reader = &counts.reader(pool, counts.view.segments()[(size_t)segment], finest);
  }
  reader->read(docs, costs);
  last = docs.back();
}

bool TypedPart::hasWords() const {
  return kind == Kind::WORDS || std::ranges::any_of(parts, &TypedPart::hasWords);
}

TypedPart TypedPart::of(MemPool& pool, Query& query) {
  if (query.getKind() == QueryKind::TYPO) return {.kind = Kind::WORDS, .query = &query};
  if (query.getKind() == QueryKind::TO_PARENT) {
    auto row = of(pool, *static_cast<const ToParentQuery&>(query).getChild());
    if (row.hasWords()) return {.kind = Kind::ROWS, .query = &query, .parts = pool.copy_span(std::span(&row, 1))};
  }
  if (query.getKind() != QueryKind::BOOLEAN) return {.query = &query};

  const auto& boolean = static_cast<const BooleanQuery&>(query);
  std::vector<TypedPart> all, some;
  for (auto clauses : {boolean.getMandatory(), boolean.getFilter()}) {
    for (Query* clause : clauses) all.push_back(of(pool, *clause));
  }
  bool ranks = boolean.getMinShouldMatch() == 0 && !all.empty();  // no optional clause has to match
  for (Query* clause : boolean.getOptional()) {
    if (!ranks) {
      some.push_back(of(pool, *clause));
    } else if (clause->getKind() == QueryKind::TYPO && static_cast<const TypoQuery&>(*clause).omitEntirely()) {
      all.push_back({.kind = Kind::WORDS, .optional = true, .query = clause});
    }
  }
  for (Query* clause : boolean.getProhibited()) all.push_back({.kind = Kind::WITHOUT, .query = clause});
  if (!some.empty()) {
    all.push_back({.kind = Kind::SOME, .atLeast = std::max(1, boolean.getMinShouldMatch()),
                   .parts = pool.copy_span(std::span(some))});
  }
  if (all.size() == 1) return all.front();
  return {.kind = Kind::ALL, .parts = pool.copy_span(std::span(all))};
}

namespace {

void declareLeaves(ReadDeclarer& reads, Query::PlanningContext& planning, const TypedPart& typed, bool matched, size_t& leaf) {
  using Kind = TypedPart::Kind;
  if (typed.kind == Kind::ROWS) {
    auto& source = static_cast<const ToParentQuery*>(typed.query)->getSource();
    return declareLeaves(reads, source, typed.parts.front(), false, leaf);
  }
  if (typed.kind != Kind::ALL && typed.kind != Kind::SOME) {
    return reads.independentRoot(*typed.query, planning, 0, {Query::ReadEdge::Role::MATCH_COUNTS, leaf++});
  }
  for (const auto& part : typed.parts) {
    bool all = matched && typed.kind == Kind::ALL;
    if (all && !part.hasWords()) continue;
    declareLeaves(reads, planning, part, all && !part.optional, leaf);
  }
}

} // namespace

void MatchCounts::declareReads(ReadDeclarer& reads, Query::PlanningContext& planning, const TypedPart& typed, bool matched) {
  size_t leaf = 0;
  declareLeaves(reads, planning, typed, matched, leaf);
}

} // namespace luxir
