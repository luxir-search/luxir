// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Query.h"

namespace luxir {

class MultiTermQuery;
class RowRelation;

// An ordered choice over dictionaries in the whole pinned index. Segment
// pruning and live docs apply to the chosen query, not to the choice.
class FirstFoundQuery final : public Query {
public:
  using Kind = api::TypedValue::Reading;

  struct Arm {
    Query* query;
    Kind reading;
  };

  struct NearestField {
    std::string_view field;
    std::string_view term;
    int edits;
    bool protectDigits;
    bool protectFirst;
    PlanningContext* source = nullptr;
    RowRelation* relation = nullptr;

    struct Match {
      std::string_view term;
      size_t segment;
      int edits;
      int32_t docFreq;
    };

    void visit(Context&, std::function_ref<void(const Match&)>) const;

    bool operator==(const NearestField& rhs) const {
      return field == rhs.field && term == rhs.term && edits == rhs.edits
          && protectDigits == rhs.protectDigits && protectFirst == rhs.protectFirst
          && sourcePath() == rhs.sourcePath();
    }

    std::optional<std::string_view> sourcePath() const {
      if (source) return source->topReader.path();
      return std::nullopt;
    }
  };

private:
  std::span<const Arm> arms;
  std::span<const NearestField> nearest;
  PlanningContext* rows;  // The existing join source when the value belongs to a child space.
  int32_t maxExpansions;  // Decides the reading, so it is part of the key.
  bool limitedPostings;   // A limit over the whole request, whose readings are good for that request only.

  struct Reading;

  Query* arm(Kind) const;

  Reading choose(Context&, bool wholeOnly) const;
  const Reading& resolve(PlanningContext&, google::protobuf::Arena&, bool wholeOnly = false) const;
  Query* selected(const Reading&, PlanningContext&) const;

  bool equalsSameKind(const Query&) const override;
  uint64_t hashImpl() const override;
  void validateLogicalImpl(PlanningContext&, float) const override;
  void visitImpl(QueryVisitor&, Context&, float) const override;

public:
  FirstFoundQuery(std::span<const Arm> arms, std::span<const NearestField> nearest,
                  const MultiTermLimits& limits, PlanningContext* rows)
      : Query(QueryKind::FIRST_FOUND), arms(arms), nearest(nearest), rows(rows),
        maxExpansions(limits.maxExpansions), limitedPostings(limits.maxPostings > 0) {}

  bool recoverableAsPredicate() const noexcept override { return true; }
  FilterKeyScope appendFilterKey(FilterKeyBuilder&, const FilterKeyContext&) const override;
  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;
  Weight* createWeight(Context&, int32_t, float) override;

  void declareReportReads(ReadDeclarer&, PlanningContext&) const;
  Kind wholeReading(PlanningContext&, google::protobuf::Arena&) const;
  bool admitMoreFrequentBeginning(Query* foldedWhole, PlanningContext&, google::protobuf::Arena&) const;
  void readReport(api::TypedValue&, PlanningContext&, google::protobuf::Arena&) const;
  std::optional<bool> prefixAdmission(const MultiTermQuery&, PlanningContext&) const;
  static bool hasAlternateCase(const Query&);
};

} // namespace luxir
