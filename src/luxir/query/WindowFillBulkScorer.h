// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <span>

#include "Query.h"

namespace luxir {

// Counted, matched and constantly scored windows from a scorer that fills window
// bits in blocks. A filter's array of documents leads the windows, and bits are
// intersected with any other one.
class WindowFillBulkScorer final : public BulkScorer {
  static constexpr int32_t WINDOW_SIZE = DocsEnumMeta::L1_DOCS;
  static constexpr int32_t WINDOW_WORDS = WINDOW_SIZE / 64;

  Query::Scorer* scorer;
  std::span<uint64_t> windowBits;
  std::span<int32_t> outDocs;
  std::span<float> outScores;
  int32_t maxDoc;
  int32_t windowStart = 0;
  int32_t windowEnd = 0;
  float constantScore;
  DomainWindow domain;

  void setWindowBounds(int32_t min, int32_t max) {
    windowStart = min;
    windowEnd = (int32_t)std::min<int64_t>(
        std::min(maxDoc, max), (int64_t)min + WINDOW_SIZE);
  }

  int32_t windowCardinality() const {
    int32_t count = 0;
    for (uint64_t bits : windowBits) count += (int32_t)std::popcount(bits);
    return count;
  }

  void fillWindow(DocSet* filter, int32_t min, int32_t max) {
    setWindowBounds(std::min(domain.next(filter, min), max), max);
    windowEnd = domain.end(filter, windowStart, windowEnd);
    std::fill(windowBits.begin(), windowBits.end(), 0);
    if (windowStart == windowEnd) return;
    scorer->fillWindowBits(windowBits, windowStart, windowEnd);
    domain.intersect(filter, windowBits, windowStart, windowEnd);
  }

public:
  [[gnu::cold]] void reposition(int32_t target) override {
    unused(target);
    assert(target >= 0 && target <= maxDoc);
    scorer->reset();
    domain = {};
    windowStart = windowEnd = 0;
  }

  WindowFillBulkScorer(MemPool& pool, Query::Scorer* scorer, int32_t maxDoc, float constantScore)
      : scorer(scorer),
        windowBits(pool.make_arr<uint64_t>(WINDOW_WORDS), WINDOW_WORDS),
        outDocs(pool.make_arr<int32_t>(WINDOW_SIZE), WINDOW_SIZE),
        outScores(pool.make_arr<float>(WINDOW_SIZE), WINDOW_SIZE),
        maxDoc(maxDoc), constantScore(constantScore) {}

  // Bounded windows of exact matches: the default matchNextWindow serves
  // them, as the bulk plan declares.
  bool supportsMatchWindows() const override { return true; }

  int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                          DocSet* filter, int32_t min, int32_t max) override {
    max = std::min(max, maxDoc);
    if (min >= max || (filter != nullptr && filter->card() == 0)) {
      return PostingsReader::END;
    }
    fillWindow(filter, min, max);
    int32_t wordCard = windowCardinality();
    if (domainOut != nullptr && wordCard != 0) {
      skipCount(SkipStats::bulkDomainWindowsFed);
      domainOut->addWindowWords(
          windowBits.data(), windowStart, windowEnd, wordCard);
    }
    count += wordCard;
    return windowEnd >= max ? PostingsReader::END : windowEnd;
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min,
                          int32_t max, float minCompetitiveScore) override {
    max = std::min(max, maxDoc);
    out.min = min;
    out.max = min;
    out.size = 0;
    out.docs = outDocs;
    out.scores = outScores;
    if (min >= max || (filter != nullptr && filter->card() == 0)) {
      return PostingsReader::END;
    }
    fillWindow(filter, min, max);
    out.min = windowStart;
    out.max = windowEnd;
    if (minCompetitiveScore <= constantScore) {
      int32_t nbits = windowEnd - windowStart;
      for (int32_t w = 0; w < WINDOW_WORDS; w++) {
        uint64_t bits = windowBits[(size_t)w];
        while (bits != 0) {
          int32_t bit = (int32_t)std::countr_zero(bits);
          int32_t index = (w << 6) + bit;
          if (index >= nbits) break;
          outDocs[(size_t)out.size] = windowStart + index;
          outScores[(size_t)out.size] = constantScore;
          out.size++;
          bits &= bits - 1;
        }
      }
    }
    return windowEnd >= max ? PostingsReader::END : windowEnd;
  }
};

} // namespace luxir
