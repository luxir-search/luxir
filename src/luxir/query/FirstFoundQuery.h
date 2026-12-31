// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Query.h"

namespace luxir {

class FirstFoundQuery;
class MultiTermQuery;

class FirstFoundMemo {
  friend class FirstFoundQuery;

  struct Key {
    const FirstFoundQuery* query;
    const IndexReader* view;
    const MultiTermBudget* privateBudget = nullptr;
    bool operator==(const Key&) const;
  };
  struct Hash {
    size_t operator()(const Key&) const;
  };
  struct Reading {
    api::TypedValue::Reading kind;
    std::span<const std::string_view> values = {};
    Query* rewritten = nullptr;
  };
  boost::unordered_flat_map<Key, Reading, Hash> readings;
};

// An ordered choice over dictionaries in the whole pinned index. Segment
// pruning and live docs apply to the chosen query, not to the choice.
class FirstFoundQuery final : public Query {
  Query* exact;
  Query* otherCase;
  Query* beginning;
  Query* nearest;
  bool limitedBeginning;
  PlanningContext& reportContext;
  FirstFoundMemo& memo;
  using Reading = FirstFoundMemo::Reading;
  using Kind = api::TypedValue::Reading;

  Reading choose(Context&) const;
  Reading resolve(PlanningContext&, google::protobuf::Arena&) const;
  Query* selected(const Reading&) const;

  bool equalsSameKind(const Query&) const override;
  uint64_t hashImpl() const override;
  void validateLogicalImpl(PlanningContext&, float) const override;
  void visitImpl(QueryVisitor&, Context&, float) const override;

public:
  FirstFoundQuery(Query* exact, Query* otherCase, Query* beginning, Query* nearest, bool limitedBeginning,
                  PlanningContext& reportContext, FirstFoundMemo& memo)
      : Query(QueryKind::FIRST_FOUND), exact(exact), otherCase(otherCase), beginning(beginning), nearest(nearest),
        limitedBeginning(limitedBeginning), reportContext(reportContext), memo(memo) {}

  bool recoverableAsPredicate() const noexcept override { return true; }
  FilterKeyScope appendFilterKey(FilterKeyBuilder&, const FilterKeyContext&) const override;
  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;
  Weight* createWeight(Context&, int32_t, float) override;

  void declareReportReads(ReadDeclarer&) const;
  void readReport(api::TypedValue&, google::protobuf::Arena&) const;
  std::optional<bool> prefixAdmission(const MultiTermQuery&) const;
  static bool hasAlternateCase(const Query&);
};

} // namespace luxir
