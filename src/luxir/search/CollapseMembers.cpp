// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "CollapseMembers.h"
#include "luxir/search/EmitDocs.h"
#include "luxir/search/MatchKeys.h"
#include "luxir/reader/StrColReader.h"
#include "luxir/value/ValueExpr.h"
#include "luxir/util/NumericUtils.h"

namespace luxir {
CollapseMembers::CollapseMembers(const CollapsePlan& plan,
    std::span<const CollapseKey> keys, RequestMemTracker& tracker)
    : plan(plan), keys(keys), tracker(tracker), resource(tracker, "page groups", "collapse member state") {}

void renderSortRanks(std::span<const api::ArrVal> ranks, const SortPlan& sort,
                     uint64_t flags, std::pmr::memory_resource& mr) {
  auto natureOf = [](const SortClause& clause) {
    if (clause.getKind() == SortClause::EXPR) return clause.getValueProgram().root().nature;
    if (clause.getKind() == SortClause::COLUMN) return clause.getSortField().getFieldType().valueNature();
    return ValueNature::NUMBER;
  };
  if (std::ranges::all_of(sort.returned(), [&](const auto& clause) {
        return nativeValueOutput(natureOf(clause), flags);
      })) return;
  for (size_t i = 0; i < sort.returned().size(); i++) {
    const auto& clause = sort.returned()[i];
    auto nature = natureOf(clause);
    withNatureOutput(nature, flags, mr, [&] {
      return clause.getKind() == SortClause::EXPR
          ? clause.getValueProgram().describeDateSources(clause.getValueProgram().rootNode)
          : clause.getSortField().getFieldName();
    }, [&](auto output) {
      if constexpr (!std::is_same_v<decltype(output), NativeValueOutput>) {
        for (const auto& rank : ranks) {
          if (!rank.v.empty()) renderValue(const_cast<api::Val&>(rank.v[i]), output);
        }
      }
    });
  }
}

void sortValues(const SortPlan* sort, IndexReader& reader, std::span<const segdoc> docs,
                std::span<const uint32_t> rows, std::span<const float> scores,
                std::span<api::ArrVal> out, std::pmr::memory_resource& mr) {
  using namespace luxir::api;
  if (rows.empty()) return;
  size_t clauses = sort ? sort->returned().size() : 0;
  for (size_t k = 0; k < rows.size(); k++) {
    auto* values = build::allocArray(out[k].v, std::max<size_t>(1, clauses), mr);
    if (clauses == 0) values[0].kind = scores[rows[k]];
    for (size_t i = 0; i < clauses; i++) values[i].kind = google::protobuf::NullValue::NULL_VALUE;
  }
  if (clauses == 0) return;
  auto value = [&](size_t k, size_t clause) -> Val& { return const_cast<Val&>(out[k].v[clause]); };
  auto& segment = reader.segments()[(size_t)docs[rows[0]].segment()];
  // A ranked list holds a document once, so the run's documents ascend
  // strictly: each reader below is opened once and only moves forward.
  std::vector<int32_t> docids(rows.size());
  for (size_t k = 0; k < rows.size(); k++) {
    docids[k] = docs[rows[k]].docId();
    assert(k == 0 || docids[k - 1] < docids[k]);
  }
  MemPool pool;
  std::vector<float> runScores;
  std::vector<ValueResult> results;
  for (size_t i = 0; i < clauses; i++) {
    const auto& clause = sort->returned()[i];
    switch (clause.getKind()) {
      case SortClause::SCORE:
        for (size_t k = 0; k < rows.size(); k++) value(k, i).kind = scores[rows[k]];
        break;
      case SortClause::DOC:
        for (size_t k = 0; k < rows.size(); k++) value(k, i).kind = segment.base + docids[k];
        break;
      case SortClause::MATCH: {
        const auto& by = clause.getMatchOrder();
        std::vector<int64_t> numbers(rows.size());
        by.keys->read(by.finest, segment, docids, numbers);
        for (size_t k = 0; k < rows.size(); k++) value(k, i).kind = numbers[k];
        break;
      }
      case SortClause::EXPR: {
        const auto& program = clause.getValueProgram();
        if (runScores.empty()) {
          runScores.resize(rows.size());
          for (size_t k = 0; k < rows.size(); k++) runScores[k] = scores[rows[k]];
        }
        results.assign(rows.size(), ValueResult{});
        program.bind(pool, segment, program.resolveFields(pool, reader))->evalBatch(docids, runScores, results);
        bool floating = program.root().type == ValueType::DOUBLE;
        for (size_t k = 0; k < rows.size(); k++) {
          if (!results[k].valid) continue;
          if (floating) value(k, i).kind = results[k].doubleValue;
          else value(k, i).kind = results[k].intValue;
        }
        break;
      }
      case SortClause::COLUMN: {
        const auto& field = clause.getSortField();
        auto* found = reader.field(field.getFieldName()).at(segment);
        if (!found) break;
        const auto& info = *found;
        auto& fieldType = const_cast<FieldType&>(field.getFieldType());
        auto type = fieldType.type();
        // Multi-valued documents report the value they ranked by: the
        // clause's mode pick (min ascending, max descending by default).
        // A document without a value stays null even when the clause has a
        // missing literal, which only places it in the ordering.
        bool maximum = field.getPick() == FieldComparator::MultiPick::MAX;
        if (FieldType::isNumericColumn(type)) {
          if (!info.numberColumn()) break;
          IntColReader column(segment.postingsReader(), info);
          IntColReader::Iterator iter(column);
          for (size_t k = 0; k < rows.size(); k++) {
            if (iter.advance(docids[k]) != docids[k]) continue;
            int64_t raw = column.multiValued()
                ? column.selectedValue(iter.rank(), maximum, iter.values())
                : iter.value<false>();
            auto& v = value(k, i);
            if (type == FieldType::FLOAT) v.kind = sortableInt32ToFloat((int32_t)raw);
            else if (type == FieldType::DOUBLE) v.kind = sortableInt64ToDouble(raw);
            else v.kind = raw;
          }
        } else if (fieldType.indexed()) {
          if (!info.ordColumn()) break;
          OrdColReader column(segment.postingsReader(), info);
          TermsEnum terms(pool, segment.postingsReader(), info);
          for (size_t k = 0; k < rows.size(); k++) {
            int32_t ord = selectedSortOrd(column, docids[k], maximum);
            if (ord == 0) continue;
            terms.seekOrd((int64_t)ord - 1);
            value(k, i).kind = build::arenaStr(mr, (std::string_view)terms.term());
          }
        } else {
          if (!info.bytesColumn()) break;
          // A string column: BIN fields cannot sort (no SORT capability), so
          // no key here needs bytes-safe output (Val.bin) until they can.
          StrColReader column(segment.postingsReader(), info);
          StrColReader::DocIterator iter(column);
          std::optional<StrColReader::DocValues> multi;
          if (column.multiValued()) multi.emplace(column);
          for (size_t k = 0; k < rows.size(); k++) {
            if (iter.advance(docids[k]) != docids[k]) continue;
            std::string_view raw = multi ? column.selectedValue(iter.rank(), maximum, *multi) : iter.value();
            value(k, i).kind = build::arenaStr(mr, raw);
          }
        }
        break;
      }
    }
  }
}

void emitCollapseRank(luxir::api::ArrVal& out, const SortPlan& sort,
    IndexReader& reader, segdoc doc, float score, std::pmr::memory_resource& mr) {
  uint32_t row = 0;
  sortValues(&sort, reader, std::span(&doc, 1), std::span(&row, 1), std::span(&score, 1),
             std::span(&out, 1), mr);
}

ExtraColumn sortValuesColumn(const SortPlan* sort, IndexReader& reader, uint64_t flags) {
  return {"_sort_", {}, [sort, &reader, flags](SearchResponse&, std::span<const segdoc> docs,
      std::span<const uint32_t> rows, std::span<const float> scores, std::span<api::Val> values,
      RequestMemResource& mr) {
    std::vector<api::ArrVal> run(rows.size());
    sortValues(sort, reader, docs, rows, scores, run, mr);
    if (sort) renderSortRanks(run, *sort, flags, mr);
    for (size_t k = 0; k < rows.size(); k++) values[rows[k]].kind = run[k];
  }, true};
}
} // namespace luxir
