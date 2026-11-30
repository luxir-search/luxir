// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace luxir {

// What a merge policy may learn about a segment's values without reading its
// documents. Answers cover every document the segment holds, deleted ones
// included, so they bound its live documents conservatively. Answers may
// read segment metadata on first use (the writer keeps it for later calls).
class MergeSegmentSummary {
public:
  struct NumericBounds {
    int64_t min, max;
  };

  virtual ~MergeSegmentSummary() = default;

  // Inclusive bounds of the numeric column of the root-level physical field
  // `field`, in the column's order-preserving int64 encoding (the value
  // itself for INT and DATE fields). nullopt when the segment has no column
  // for it; fields of nested child rows are not answered.
  virtual std::optional<NumericBounds> numericBounds(std::string_view field) const = 0;
};

// One live segment as a merge policy sees it.
struct MergeSegment {
  uint64_t segId = 0;
  int32_t maxDoc = 0;        // documents written, deleted ones included
  int32_t liveDocs = 0;      // documents not deleted
  int32_t rows = 0;          // largest physical row space (nested child rows count), at least maxDoc
  uint64_t bytes = 0;        // size of the segment's data files
  uint64_t minVersion = 0;   // update versions of its documents, which follow ingest order
  uint64_t maxVersion = 0;
  uint64_t firstCommitTime = 0;  // 0 until the segment is first committed
  const MergeSegmentSummary* summary = nullptr;  // never null during a policy call
};

// Ids of the segments to merge into one.
using MergeSpec = std::vector<uint64_t>;

// Decides which segments of a collection merge. The writer asks after a
// flush, a merge, force-merge resume, or a change to the published policy
// selection or node merge factor. It asks again at merge start so newer
// inputs can take part. It runs the first runnable spec after trimming
// unknown, empty, merging and duplicate sources and skipping sets left with
// fewer than two sources. If admission or execution stalls a set, the
// writer skips it until a source leaves the live set or its deletes change.
// Scheduling, the RAM budget and merge admission stay with the writer.
//
// Calls are serialized per collection and made under the writer's index
// lock: keep them to in-memory work beyond the summary reads. A policy is
// built per collection from its schema's merge_policy (MergePolicyRegistry)
// and rebuilt when that selection or the node merge factor changes.
class MergePolicy {
public:
  virtual ~MergePolicy() = default;

  // Merges to run now, most urgent first; empty when none is due.
  // `segments` are the collection's live segments in segId order.
  virtual std::vector<MergeSpec> findMerges(std::span<const MergeSegment> segments) const = 0;

  // The tier of a segment, reported in segment stats (merge_level); 0 for a
  // policy without tiers.
  virtual int32_t level(const MergeSegment& segment) const {
    (void)segment;
    return 0;
  }
};

}  // namespace luxir
