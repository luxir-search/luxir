// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Query.h"
#include "SimpleQueryInput.h"

namespace luxir {

class MultiTermQuery;
class RowRelation;
struct GreedyNearestField;
struct LevenshteinLimits;

struct NearestScore {
  int edits = 3;
  int64_t expansions = 0;  // The largest number of closest terms in one field and segment.
  int64_t docFreq = 0;  // Total over the closest terms, including deleted rows.

  void add(const NearestScore&);
};

struct NearestTerms : NearestScore {
  std::vector<std::string> terms;
};

struct FirstFoundReading final : FilterCache::Fact, NearestScore {
  api::TypedValue::Reading kind;
  // Case variants use one list. Nearest keeps the terms for each field.
  std::vector<std::vector<std::string>> matches;
  FirstFoundReading(api::TypedValue::Reading kind, std::vector<std::vector<std::string>> matches = {})
      : kind(kind), matches(std::move(matches)) {}
  size_t ramBytesUsed() const override;
};

// An ordered choice over dictionaries in the whole pinned index. Segment
// pruning and live docs apply to the chosen query, not to the choice.
class FirstFoundQuery final : public Query {
public:
  using Kind = api::TypedValue::Reading;

  struct Arm {
    Query* query;
    Kind reading;
  };

  struct NearestField : SimpleQueryNearestField {
    PlanningContext* source = nullptr;
    RowRelation* relation = nullptr;

    struct Match {
      std::string_view term;
      size_t segment;
      int edits;
      int32_t docFreq;
    };

    void visit(Context&, std::function_ref<void(const Match&)>) const;
    void visit(Context&, std::span<const uint32_t>, LevenshteinLimits,
               std::function_ref<void(int, const Match&)>) const;
    bool operator==(const NearestField& rhs) const {
      return SimpleQueryNearestField::operator==(rhs) && sourcePath() == rhs.sourcePath();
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
  const FirstFoundReading* prepared;  // Admission was already checked when resolving the box.

  using Reading = FirstFoundReading;
  struct NearestValues;

  Query* arm(Kind) const;
  const Reading* preparedReading() const;
  // Returns whether the caller should also project the exact arm.
  bool declareReadingScans(ReadDeclarer&, PlanningContext&) const;

  Reading choose(Context&) const;
  const Reading& resolve(PlanningContext&, google::protobuf::Arena&) const;
  Query* selected(const Reading&, PlanningContext&) const;

  bool equalsSameKind(const Query&) const override;
  uint64_t hashImpl() const override;
  void validateLogicalImpl(PlanningContext&, float) const override;
  void visitImpl(QueryVisitor&, Context&, float) const override;

public:
  FirstFoundQuery(std::span<const Arm> arms, std::span<const NearestField> nearest,
                  const MultiTermLimits& limits, PlanningContext* rows, const FirstFoundReading* prepared = nullptr)
      : Query(QueryKind::FIRST_FOUND), arms(arms), nearest(nearest), rows(rows),
        maxExpansions(limits.maxExpansions), limitedPostings(limits.maxPostings > 0), prepared(prepared) {}

  bool recoverableAsPredicate() const noexcept override { return true; }
  FilterKeyScope appendFilterKey(FilterKeyBuilder&, const FilterKeyContext&) const override;
  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;
  Weight* createWeight(Context&, int32_t, float) override;

  void declareReportReads(ReadDeclarer&, PlanningContext&) const;
  static bool admitNearest(const NearestScore&, MultiTermBudget&);
  static void scanNearest(GreedyNearestField&, PlanningContext&, google::protobuf::Arena&);
  void readReport(api::TypedValue&, PlanningContext&, google::protobuf::Arena&) const;
  std::optional<bool> prefixAdmission(const MultiTermQuery&, PlanningContext&) const;
  static bool hasAlternateCase(const Query&);
};

} // namespace luxir
