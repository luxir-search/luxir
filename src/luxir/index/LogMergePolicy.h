// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <string_view>

#include "luxir/index/MergePolicy.h"

namespace luxir {

// The default policy ("log", after Lucene's LogMergePolicy): a segment's level is the number of times
// merge_factor divides into its live rows (MergeSegment::liveRows, its largest
// row space prorated by live docs; factor 10: 0-9 rows is level 0, 10-99
// level 1, ...). A level is proposed once it has merge_factor segments or its
// combined live size reaches a cap of the collection's MergeLimits. Proposals
// run lowest level first. The writer admits compatible groups in segId order
// within the caps. An execution failure stalls the admitted set. Terminal
// and empty segments take no part.
//
// TODO: Hmmm, a high merge floor can lead to some O^N2 behavior: see
// https://issues.apache.org/jira/browse/LUCENE-10574. Perhaps an alternative
// would be to remove the floor and then kick off merges like normal, *but*
// when a merge happens at tier 3, sweep up all the smaller segments as well.
// I'm not sure this really makes sense though since it would only
// occasionally fix the "many small segments" problem, and it is the indexing
// pattern that is causing the issue. Perhaps this should be fixed by the user
// through an API that requests a more aggressive merge to sweep up small
// segments.
//
// Once the collection goes quiet (findIdleMerges), the segments left below
// merge_factor peers on their levels merge across levels: the non-terminal
// live segments, in segId order, are packed into bins that fit the caps, and
// each bin of two or more becomes a merge. A merge must grow its largest
// source IDLE_GROWTH times (by live rows): a bin leaves out, largest first,
// the segments holding over 1/IDLE_GROWTH of what remains. So a trickle of
// small flushes does not rewrite the segment earlier idle merges built once
// per quiet period. Once the collection has settled, growing SETTLED_GROWTH
// times is enough: fewer segments are worth one more rewrite when no flush is
// likely to follow. Each idle merge leaves at least one segment fewer, so
// repeated passes converge.
//
// Deletes lower a segment's level, so a mostly-deleted segment rejoins
// smaller segments' merges. Deletes in terminal segments are reclaimed by the
// writer (IndexWriter::_selectReclaimMergeLocked).
class LogMergePolicy : public MergePolicy {
public:
  static constexpr std::string_view NAME = "log";
  static constexpr int32_t DEFAULT_MERGE_FACTOR = 10;
  static constexpr int64_t IDLE_GROWTH = 4;
  static constexpr int64_t SETTLED_GROWTH = 2;

  const int32_t mergeFactor;
  const MergeLimits limits;

  explicit LogMergePolicy(int32_t mergeFactor = DEFAULT_MERGE_FACTOR, const MergeLimits& limits = {})
    : mergeFactor(std::max(2, mergeFactor)), limits(limits) {}

  // Integer arithmetic: a floating-point log ratio rounds exact powers of the
  // merge factor (e.g. 100 rows for factor 10) down a level.
  int32_t levelForRows(int64_t rows) const {
    int32_t level = 0;
    for (int64_t bound = mergeFactor; rows >= bound; bound *= mergeFactor) {
      level++;
    }
    return level;
  }

  int32_t level(const MergeSegment& segment) const override { return levelForRows(segment.liveRows()); }

  std::vector<MergeSpec> findMerges(std::span<const MergeSegment> segments) const override;
  std::vector<MergeSpec> findIdleMerges(std::span<const MergeSegment> segments, bool settled) const override;
};

}  // namespace luxir
