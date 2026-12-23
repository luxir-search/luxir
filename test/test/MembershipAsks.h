// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <random>
#include <span>

#include <gtest/gtest.h>

#include "luxir/query/Query.h"

namespace luxir::test {

// Asks a scorer about membership the way unions, conjunctions and exclusions
// do: again about its last answer, from before that answer, for the next docs
// and further on, up to a near bound or the end of the segment. An even seed
// asks with near bounds only: a scorer that reads ahead to a far one answers
// from there for a long time. matches are the scorer's docs in order, from
// another traversal.
inline void checkMembershipAsks(Query::Scorer& scorer, std::span<const int32_t> matches, int32_t maxDoc, uint32_t seed) {
  std::mt19937 random(seed);
  auto pick = [&](int32_t n) { return (int32_t)(random() % (uint32_t)n); };
  int32_t answered = 0;  // docs before it are decided
  while (answered < maxDoc) {
    int32_t step = pick(8);
    int32_t min = step < 2 ? answered : step < 4 ? std::max(0, answered - pick(80)) : answered + (step == 7 ? pick(3000) : 1);
    if (min >= maxDoc) break;
    int32_t max = seed % 2 && pick(3) == 0 ? maxDoc : std::min(maxDoc, min + 1 + (pick(2) ? pick(300) : 0));
    int32_t from = std::max(min, answered);
    auto it = std::ranges::lower_bound(matches, from);
    int32_t match = it == matches.end() ? PostingsReader::END : *it;
    bool approximate = pick(4) == 0;
    int32_t doc = approximate ? scorer.advanceApproximationWindow(min, max) : scorer.advanceWindow(min, max);
    ASSERT_LE(doc, match) << "[" << min << ", " << max << ") after " << answered << " approximate=" << approximate;
    ASSERT_GE(doc, approximate ? std::min(from, max) : std::min(match, max))
        << "[" << min << ", " << max << ") after " << answered << " approximate=" << approximate;
    answered = std::max(answered, doc);
  }
}

} // namespace luxir::test
