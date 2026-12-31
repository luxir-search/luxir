// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/NamedQueries.h"

#include <algorithm>

#include "luxir/api/build.h"
#include "luxir/query/KnnQuery.h"
#include "luxir/search/Collector.h"
#include "luxir/search/IndexReader.h"
#include "luxir/util/MemPool.h"

namespace luxir {

NamedQueries::NamedQueries(std::vector<Clause> namedClauses, bool scores)
    : clauses(std::move(namedClauses)), scores(scores) {
  std::ranges::sort(clauses, {}, &Clause::name);
}

void NamedQueries::bind(std::span<const QuerySource> sources) {
  auto& planning = sources.front().context.planningContext();
  reader = &planning.topReader;
  // A separate context: the clause weights share no execution state with the
  // ranked list's own weights.
  auto* context = Query::Context::create(&sources.front().context.arena(), planning);
  int32_t flags = scores ? Query::NEED_SCORES : 0;
  weights.reserve(clauses.size());
  for (const auto& clause : clauses) {
    // Normalization may have dropped the clause from the ranked tree.
    clause.query->validateLogical(planning);
    weights.push_back(context->createRootWeight(*clause.query, flags));
  }
  kept.resize(weights.size());
  prepared.resize(weights.size());
}

void NamedQueries::decorate(std::span<const segdoc> docs, std::span<const uint32_t> rows,
                            StoredValues, std::span<api::Val> out, std::pmr::memory_resource& mr) const {
  if (rows.empty()) return;
  // The list's own prepare has finished by the first emitted batch.
  std::call_once(prepareOnce, [&] {
    std::vector<DocSet*> live;
    for (auto& segment : reader->segments()) {
      live.push_back(segment.liveDocs() ? &segment.liveDocs()->docset() : nullptr);
    }
    Query::Weight::PrepareContext context{
        *reader, std::span<DocSet* const>(live.data(), live.size()), nullptr, nullptr};
    for (size_t c = 0; c < weights.size(); c++) {
      kept[c] = clauses[c].selection && clauses[c].selection->wasKept();
      if (!kept[c] && weights[c]->needsPrepare()) prepared[c] = weights[c]->prepare(context);
    }
  });

  struct Hit {
    uint32_t row;
    uint32_t clause;
    float score;
  };
  int32_t segord = docs[rows[0]].segment();
  auto& segment = reader->segments()[(size_t)segord];
  std::vector<Hit> hits;
  for (size_t c = 0; c < weights.size(); c++) {
    const auto& clause = clauses[c];
    if (kept[c]) {
      for (uint32_t row : rows) {
        if (auto raw = clause.selection->find(segord, docs[row].docId())) {
          hits.push_back({row, (uint32_t)c, clause.constant ? *clause.constant : *raw * clause.boost});
        }
      }
      continue;
    }
    Query::SegmentSource& source = prepared[c]
        ? static_cast<Query::SegmentSource&>(*prepared[c]) : *weights[c];
    MemPool pool;
    auto* supplier = source.scorerSupplier(pool, segment);
    if (supplier == nullptr) continue;
    auto demand = Query::Demand::fromLeadCost((int64_t)rows.size());
    auto* scorer = supplier->resolve(pool, supplier->makePlanContext(demand))->build(pool);
    if (scorer == nullptr) continue;
    for (uint32_t row : rows) {
      int32_t doc = docs[row].docId();
      if (scorer->docId() < doc) scorer->advance(doc);
      if (scorer->docId() == doc) {
        hits.push_back({row, (uint32_t)c, scores ? scorer->score() : 0.0f});
      }
    }
  }
  std::ranges::stable_sort(hits, {}, &Hit::row);  // clause (name) order kept

  for (auto first = hits.begin(); first != hits.end();) {
    auto last = std::find_if(first, hits.end(), [&](const Hit& hit) { return hit.row != first->row; });
    size_t count = (size_t)(last - first);
    auto& value = out[first->row];
    if (scores) {
      auto& map = value.kind.emplace<api::Map>();
      for (; first != last; ++first) {
        api::build::mapSlot<api::Val>(map.fields, count,
            api::build::arenaStr(mr, clauses[first->clause].name), mr)->kind = first->score;
      }
    } else {
      api::ArrStr names;
      auto* values = api::build::allocArray(names.v, count, mr);
      for (size_t i = 0; first != last; ++first) values[i++] = api::build::arenaStr(mr, clauses[first->clause].name);
      value.kind = names;
    }
  }
}

} // namespace luxir
