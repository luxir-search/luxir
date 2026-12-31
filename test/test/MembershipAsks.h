// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <random>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/query/Query.h"

namespace luxir::test {

// Asks a scorer about membership the way unions, conjunctions and exclusions
// do: again about its last answer, from before that answer, for its next match,
// for the next docs and further on, up to a near bound or the end of the segment.
// In between it has to fill windows and to check masks of candidates, which may
// begin before its answer too, and it may have been an iterator before, exact or
// in two phases. An even seed asks with near bounds only: a scorer that reads
// ahead to a far one answers from there for a long time. matches are the scorer's
// docs in order, from another traversal.
inline void checkMembershipAsks(Query::Scorer& scorer, std::span<const int32_t> matches, int32_t maxDoc, uint32_t seed) {
  std::mt19937 random(seed);
  auto pick = [&](int32_t n) { return (int32_t)(random() % (uint32_t)n); };
  auto matchFrom = [&](int32_t doc) {
    auto it = std::ranges::lower_bound(matches, doc);
    return it == matches.end() ? PostingsReader::END : *it;
  };
  auto isMatch = [&](int32_t doc) { return std::ranges::binary_search(matches, doc); };
  // Large enough for a scorer's own windows, and small enough for many questions.
  int32_t span = std::min(DocsEnumMeta::L1_DOCS, maxDoc / 8 + 1);
  int32_t answered = 0;  // docs before it are decided
  bool filled = false;   // by a window and nothing since, so no doc before answered is asked about
  std::vector<uint64_t> words;

  bool twoPhase = pick(2);
  int32_t reads = pick(4);
  for (int32_t n = reads; n > 0 && answered != PostingsReader::END; n--) {
    int32_t target = answered + (n < reads) + pick(2) * pick(span);
    if (target >= maxDoc) break;
    if (twoPhase) {
      int32_t doc = scorer.approximationAdvance(target);
      ASSERT_GE(doc, target);
      ASSERT_LE(doc, matchFrom(target));
      answered = doc;
      if (doc == PostingsReader::END) break;
      ASSERT_EQ(isMatch(doc), scorer.matches()) << doc;
    } else {
      answered = matchFrom(target);
      ASSERT_EQ(answered, scorer.advance(target));
      if (answered != PostingsReader::END && pick(2)) {
        answered = matchFrom(answered + 1);
        ASSERT_EQ(answered, scorer.next());
      }
    }
  }
  if (reads > 0) scorer.prepareMembership();

  while (answered < maxDoc) {
    int32_t step = pick(8);
    int32_t min = step < 2 ? answered
        : step == 2 ? std::max(0, answered - pick(80))
        : step == 3 ? matchFrom(answered)
        : answered + (step == 7 ? pick(span) : 1);
    if (min >= maxDoc) break;
    if (filled) min = std::max(min, answered);
    int32_t from = std::max(min, answered);
    int32_t kind = pick(4);
    if (kind < 2) {
      bool fill = kind == 0;
      int32_t base = fill || filled || pick(2) ? min : min & ~63;
      int32_t end = std::min(maxDoc, min + 1 + pick(1 + pick(span)));  // can be before the last answer
      SCOPED_TRACE(::testing::Message() << (fill ? "window [" : "candidates [") << base << ", " << end << ") after " << answered);
      words.assign((size_t)(end - base + 63) / 64, 0);
      std::vector<uint64_t> asked = words;
      int32_t last = -1;
      int32_t gap = 1 + pick(40);
      for (int32_t doc = min + pick(gap); !fill && doc < end; doc += 1 + pick(gap)) {
        asked[(size_t)(doc - base) / 64] |= 1ULL << ((doc - base) % 64);
        last = doc;
      }
      if (fill) {
        scorer.fillWindowBits(words, base, end);
        ASSERT_LE(scorer.docId(), matchFrom(std::max(end, answered)));
      } else {
        words = asked;
        scorer.intersectCandidateBits(words, base);
      }
      for (int32_t doc = base; doc < end; doc++) {
        size_t w = (size_t)(doc - base) / 64;
        int32_t bit = (doc - base) % 64;
        bool expected = (fill || (asked[w] >> bit & 1)) && isMatch(doc);
        bool actual = words[w] >> bit & 1;
        // What was decided before may be left out, but must not be wrong.
        ASSERT_TRUE(actual == expected || (doc < answered && !actual)) << doc << " expected " << expected;
      }
      answered = std::max(answered, fill ? end : last);
      filled = fill || (filled && last < 0);
      continue;
    }
    int32_t max = seed % 2 && pick(3) == 0 ? maxDoc : std::min(maxDoc, min + 1 + (pick(2) ? pick(300) : 0));
    int32_t match = matchFrom(from);
    bool approximate = pick(4) == 0;
    SCOPED_TRACE(::testing::Message() << "[" << min << ", " << max << ") after " << answered << " approximate=" << approximate);
    int32_t doc = approximate ? scorer.advanceApproximationWindow(min, max) : scorer.advanceWindow(min, max);
    ASSERT_LE(doc, match);
    ASSERT_GE(doc, approximate ? std::min(from, max) : std::min(match, max));
    answered = std::max(answered, doc);
    filled = false;
  }
}

} // namespace luxir::test
