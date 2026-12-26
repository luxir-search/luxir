// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <vector>

#include "luxir/reader/TermFreqStats.h"

namespace luxir {

struct PrefixFieldStats {
  int64_t sum = 0;
  int64_t largest = 0;
  int64_t terms = 0;
  int64_t docsWithField = 0;
  int64_t lower = 0;
  int64_t upper = 0;

  int64_t estimate() const;
};

// A Use owns this data once every field and segment of the word was admitted.
struct PrefixUseStats {
  struct HeavyTerm {
    int64_t ordinal;
    int32_t df;
  };

  struct Segment {
    TermFreqStats terms;
    std::vector<HeavyTerm> heavy;
    int32_t docsWithField = 0;
    int32_t exact = -1;
    bool disjoint = false;

    int32_t lower() const { return disjoint ? (int32_t)terms.sum : terms.largest; }
    int32_t upper() const { return (int32_t)std::min<int64_t>(terms.sum, docsWithField); }
  };
  std::vector<Segment> segments;
  PrefixFieldStats field;
  int64_t estimate = -1;
  int8_t live = -1;  // Unknown, no live match, or a live witness.

  explicit PrefixUseStats(size_t segmentCount) : segments(segmentCount) {}
};

} // namespace luxir
