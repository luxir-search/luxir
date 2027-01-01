// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "SearchOp.h"
#include "luxir/search/Collector.h"
#include "luxir/search/EmitDocs.h"
#include "luxir/search/SortField.h"

namespace luxir {

// The ranked rows up to the end of the page; a list can be collected deeper.
template <typename Row>
std::span<Row> pageRows(std::span<Row> rows, int64_t pageEnd) {
  return rows.first(std::min(rows.size(), (size_t)pageEnd));
}

// A ranked list supplies its finalized membership and original scores. The
// source and eligibility handles live through synchronous page execution;
// response columns and ranked storage remain pinned through streaming.
struct CollapsedPageSettings {
  SearchOp& owner;
  const CollapsePlan& collapse;
  const api::Collapse& spec;
  const SortPlan& sort;
  const std::optional<SortPlan>& headSort;
  const boost::unordered_flat_map<std::string_view, SearchOp*>& groupOps;
  std::span<const std::string_view> fields;
  int32_t batchSize;
  int64_t offset;
  int64_t pageEnd;
  bool emitCount;
  bool getScores;
  api::DocFormat documentFormat;
  Query::SegmentSource* members;
  std::span<const DomainHandle> domains;
  api::GroupTable*& pageGroups;
  bool alwaysRank = false;
  void (*releaseMembers)(SearchOp::Calculator&) = nullptr;
  // Row operation columns, computed for each emitted group head.
  std::span<const ExtraColumn> rowColumns = {};
  std::optional<int64_t> foundComplete = {};
  std::span<const api::TypedValue> typedValues = {};
};

void emitCollapsedPage(const CollapsedPageSettings& settings,
                       SearchOp::Calculator& calc, ScoreCollector<true>& collector);

} // namespace luxir
