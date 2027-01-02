// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "PrefixFrequencyStats.h"
#include "PrefixQuery.h"

namespace luxir {

class FanoutScope;

// In how many documents something is taken to be, where that took reading. The query cache keeps it.
struct FrequencyEstimate final : FilterCache::Fact {
  const int64_t docFreq;

  explicit FrequencyEstimate(int64_t docFreq) : docFreq(docFreq) {}
  size_t ramBytesUsed() const override { return sizeof(*this); }
};

// Serial planning handles. A batch describes one word on one request reader,
// including every physical key needed for admission. Segment tasks only run
// the internal dictionary jobs, which are joined before collect returns.
class PrefixFrequency {
  MultiTermQuery& query;
  Query::Context& context;
  const FilterKey& key;
  bool wholeDictionary = false; // Open quotes use the same dictionary in their other passes.

  friend class MultiTermQuery;
  PrefixFrequency(MultiTermQuery& query, Query::Context& context, const FilterKey& key)
    : query(query), context(context), key(key) {}

  void assertPlanning() const;
  FilterCache::Use& admittedUse() const;

public:
  PrefixFrequency withWholeDictionary() const {
    auto handle = *this;
    handle.wholeDictionary = true;
    return handle;
  }

  // False means a multi-term limit rejected the word.
  static bool collect(std::span<const PrefixFrequency> fields, FanoutScope* tasks = nullptr);
  const PrefixFieldStats& statistics() const;
  int64_t estimate() const;
  int64_t rawDocuments() const;
  std::span<const PrefixUseStats::Segment> segments() const;
  std::pair<int64_t, int64_t> liveBounds(bool hasDeletes) const;
  bool atMost(int64_t threshold) const;
  MultiTermQuery* source() const { return &query; }

  // Only weights built through this handle replay the admitted scan without
  // charging the request budget again.
  Query::Weight* createWeight(int32_t flags, float multiplier = 1, const Query* owner = nullptr) const;
};

} // namespace luxir
