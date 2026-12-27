// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/reader/TermHeads.h"
#include "luxir/search/SegmentTableCache.h"

namespace luxir {

struct TermHeadsPolicy {
  struct Settings {
    // Smaller dictionaries (or exact-lead ranges) are as cheap to walk.
    int32_t minTerms = 256;

    bool suits(int64_t terms) const { return terms >= minTerms && terms <= INT32_MAX; }
    bool eligible(const DecodedFieldRecord& field) const {
      return field.terms() && suits(field.indexedTotals().numTerms);
    }
  };

  struct Data {
    const std::vector<char> bytes;
    const TermHeads heads;

    explicit Data(std::vector<char> built) : bytes(std::move(built)), heads(*TermHeads::parse(bytes)) {}
  };

  using BuildInfo = TermHeads::Counter;
  static constexpr double twoEdits = 10;
  static constexpr MetricStage stage = MetricStage::FUZZY_TABLE_BUILD;
  static constexpr std::string_view limitOption = "search.fuzzy-tables-max-bytes";

  // The original fuzzy break-even in units of dictionary work. A full
  // two-edit lookup costs about ten single-edit lookups.
  static double work(const DecodedFieldRecord& field) { return std::sqrt((double)field.indexedTotals().numTerms); }
  static double buildCost(const DecodedFieldRecord& field) { return 0.75 * twoEdits * work(field); }
  static double avoided(double searches, double work) { return searches * work; }
  // Fuzzy demand applies to the field across all of its dictionaries.
  static double admissionWork(double, double fieldWork) { return fieldWork; }
  static bool paysFor(double lost, double saving) { return lost <= saving / 2; }
  static SegmentTableSize estimatedBytes(const DecodedFieldRecord& field, int32_t);
  static auto build(SegmentTableCache<TermHeadsPolicy>::BuildContext&, PostingsReader&,
                    const DecodedFieldRecord&, int64_t width)
      -> SegmentTableCache<TermHeadsPolicy>::BuildContext::Result;
};

extern template class SegmentTableCache<TermHeadsPolicy>;
extern template class SegmentTableFields<TermHeadsPolicy>;
extern template class SegmentTableSearch<TermHeadsPolicy>;

class TermHeadsCache : public SegmentTableCache<TermHeadsPolicy> {
public:
  using SegmentTableCache::SegmentTableCache;
};

using TermHeadsField = SegmentTableField<TermHeadsPolicy>;

class TermHeadsFields : public SegmentTableFields<TermHeadsPolicy> {
public:
  using SegmentTableFields::SegmentTableFields;
};

class TermHeadsSearch {
  SegmentTableSearch<TermHeadsPolicy> search;

public:
  // The table for this dictionary, if present. Its bytes stay pinned for the
  // life of the search, even if the cache evicts it.
  class Found {
    friend class TermHeadsSearch;
    std::optional<TermHeads> heads;

  public:
    const TermHeads* get() const { return heads ? &*heads : nullptr; }
  };

  // Moves te for a pattern with an exact lead. A miss walks the dictionary.
  Found find(const IndexReader&, const Segment&, const DecodedFieldRecord&, TermsEnum& te,
             const SimilarPattern&);
};

} // namespace luxir
