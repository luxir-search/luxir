// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <limits>

#include "Query.h"

namespace luxir {

// Scored windows from a pull scorer's batch primitives, for a scorer whose
// fillScoreBlock and applyToCandidates do in batches what next() and score()
// do per doc. No score bound is consulted: this only removes the per-doc
// virtual calls between the collector and the scorer. An ARRAY filter leads,
// as it does in the pull collector, and its docs in the window are the
// candidates. Otherwise the scorer leads, and a BITSET filter is probed
// before a match is scored.
class ScoreBlockBulkScorer final : public BulkScorer {
  static constexpr int32_t kWindowSize = DocsEnumMeta::L1_DOCS;

  Query::Scorer* scorer;
  int32_t maxDoc;
  std::span<int32_t> outDocs;
  std::span<float> outScores;
  // Cursor over the ARRAY filter of earlier windows.
  std::span<const int32_t> arrDocs;
  size_t arrIdx = 0;

  // Candidates are copied out of the filter, since applyToCandidates
  // compacts in place. A full batch with more candidates below max ends the
  // window after its last candidate.
  int32_t fillFromArray(const ArrDocSet& filter, int32_t min, int32_t max, int32_t& end) {
    skipCount(SkipStats::scoreBlockArrayWindows);
    std::span<const int32_t> docs = filter.docs();
    if (docs.data() != arrDocs.data()) {
      arrDocs = docs;
      arrIdx = 0;
    }
    const int32_t* base = arrDocs.data();
    const int32_t* limit = base + arrDocs.size();
    const int32_t* first = screaming::gallopLowerBound(base + arrIdx, limit, min);
    const int32_t* last = first + std::min<ptrdiff_t>(limit - first, kWindowSize);
    const int32_t* after = screaming::gallopLowerBound(first, last, max);
    arrIdx = (size_t)(after - base);
    end = after == last && after != limit && *after < max ? after[-1] + 1 : max;
    int32_t count = (int32_t)(after - first);
    std::copy(first, after, outDocs.begin());
    std::fill_n(outScores.begin(), count, 0.0f);
    return scorer->applyToCandidates(outDocs.data(), outScores.data(), count, true);
  }

  // A window holds up to kWindowSize matches rather than a fixed doc range:
  // with no bound to consult, a rare term needs no near-empty windows. A
  // full window resumes at the scorer's first unvisited match.
  int32_t fillFromScorer(DocSet* filter, int32_t min, int32_t max, int32_t& end) {
    if (scorer->docId() < min) scorer->advance(min);
    int32_t size;
    if (filter == nullptr) {
      size = scorer->fillScoreBlock(outDocs.data(), outScores.data(), kWindowSize, max);
    } else {
      skipCount(SkipStats::scoreBlockProbeWindows);
      DocSetProbe accepted(filter);
      size = scorer->fillAcceptedScoreBlock(outDocs.data(), outScores.data(), kWindowSize, max, accepted);
    }
    end = size == kWindowSize ? std::min(scorer->docId(), max) : max;
    return size;
  }

public:
  ScoreBlockBulkScorer(MemPool& pool, Query::Scorer* scorer, int32_t maxDoc)
    : scorer(scorer), maxDoc(maxDoc), outDocs(pool.make_span<int32_t>(kWindowSize)),
      outScores(pool.make_span<float>(kWindowSize)) {}

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min, int32_t max,
                          float minCompetitiveScore) override {
    max = std::min(max, maxDoc);
    out = {.min = min, .max = min, .size = 0, .docs = outDocs, .scores = outScores};
    if (min >= max) return PostingsReader::END;
    bool arrayLed = filter != nullptr && filter->type == DocSet::ARRAY;
    int32_t end;
    int32_t size = arrayLed ? fillFromArray(*(ArrDocSet*)filter, min, max, end)
                            : fillFromScorer(filter, min, max, end);
    // Without a floor every match is kept, even one whose score is NaN.
    if (minCompetitiveScore > std::numeric_limits<float>::lowest()) {
      int32_t write = 0;
      for (int32_t i = 0; i < size; i++) {
        if (outScores[(size_t)i] >= minCompetitiveScore) {
          outDocs[(size_t)write] = outDocs[(size_t)i];
          outScores[(size_t)write] = outScores[(size_t)i];
          write++;
        }
      }
      size = write;
    }
    out.max = end;
    out.size = size;
    return end >= max ? PostingsReader::END : end;
  }
};

}  // namespace luxir
