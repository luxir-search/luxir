// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <span>
#include <string_view>
#include <vector>

#include "luxir/query/MatchCounts.h"
#include "luxir/query/ParseContext.h"

namespace luxir {

class PluginValueCall;
struct ExtraColumn;
struct MatchOrder;
class ReadDeclarer;
class SearchRequest;
struct SortPlan;

// How the hits of a list match its typed text, for its sort and its fields. All keys of a
// list are about the same simple_query or instant_query.
class MatchKeys {
  SearchRequest& req;
  std::string_view list;
  std::span<const TypedBox> boxes;  // of the list's query
  const TypedBox* box;              // what the keys are about, unless that is not clear
  TypedPart typed = {};
  Query::PlanningContext* planning = nullptr;
  const MatchCounts* counts = nullptr;
  std::span<const api::TypedValue> values = {};
  api::TypedValue::Reading caretReading = api::TypedValue::Reading::AS_TYPED;
  bool used = false;

public:
  MatchKeys(SearchRequest& req, std::string_view list, std::span<TypedBox> boxes);

  // For explain.
  void note(std::string_view text) const;

  // Whoever reads a key says so while the request is parsed. `where` names the setting.
  void use(MatchKey key, std::string_view where);
  void useIn(std::span<const std::string_view> fields);
  // Whether documents of the list can lack words that were typed: relaxing leaves them out, or
  // the documents need not match the query, and lack all then.
  bool hasMissing() const { return box && (box->instant || !box->required); }
  std::span<const api::TypedValue> typedValues() const { return values; }
  api::TypedValue::Reading readingAtCaret() const { return caretReading; }
  void declareTypedValues(ReadDeclarer&) const;
  void bindTypedValues();
  // Whether keys come before a sort that names none. Not with collapse.sort: `byMetrics`.
  bool comeFirst(bool byMetrics) const;
  // The key as a clause of a sort, and as a value in one.
  MatchOrder orderBy(MatchKey key);
  const PluginValueCall& valueOf(MatchKey key);

  // Has the counts made with the other weights of the request, if a key is used.
  void plan(Query::PlanningContext& planning);
  void declareReads(ReadDeclarer& reads) const;
  void bind();

  // Once the request is materialized, if a key is used.
  const MatchCounts& getCounts() const {
    assert(counts);
    return *counts;
  }
  // The numbers of ascending documents of a segment.
  void read(MatchKey key, IndexReader::Segment& segment, std::span<const int32_t> docs, std::span<int64_t> numbers) const;

  // Leaves out the keys that are the same for every result, and has neighboring ones compared
  // at once.
  void simplify(SortPlan& sort) const;

  // The columns of the keys among the returned fields.
  void addColumns(std::span<const std::string_view> fields, std::vector<ExtraColumn>& columns) const;
};

} // namespace luxir
