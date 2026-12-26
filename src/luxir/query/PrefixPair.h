// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "PrefixFrequencyStats.h"
#include "Query.h"

namespace luxir {

struct BegunSplit {
  std::span<const int32_t> upper;
  std::span<DocSet* const> exact;
};

// The exact positional prefix reader for a split or an open quote. The
// sample ranges are individual postings blocks of the split's left term.
class PrefixPair {
public:
  struct Range {
    int32_t from, to;
  };

  static std::unique_ptr<DocSet> read(IndexReader::Segment& segment, const DecodedFieldRecord& field,
      std::string_view left, std::string_view right, std::span<const Range> ranges);
  static Query::Weight* weight(Query::Context& context, const Query& owner, CachedFieldInfo& field,
      std::string_view left, std::string_view right, const BegunSplit& plan);
  static Query::Weight* phraseWeight(Query::Context& context, const Query& owner, CachedFieldInfo& field,
      std::span<const std::string_view> terms, std::span<const int32_t> positions, std::string_view prefix,
      std::span<const PrefixUseStats::Segment> frequencies, int64_t prefixDocFreq, int32_t flags, float multiplier);
};

}  // namespace luxir
