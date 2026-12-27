// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "luxir/reader/FieldRecordCodec.h"

namespace luxir {

// Field metadata available to a merge policy from the segment catalog.
class MergeSegmentSummary {
public:
  virtual ~MergeSegmentSummary() = default;

  // Header of a root-level physical field, or nullopt if unavailable.
  // Fields of nested child rows are not answered. The header describes the
  // segment as written, including deleted documents, so bounds are conservative
  // for live documents. bounds is monostate if the field has no values to
  // bound or its type keeps no bounds.
  // PackedTerm views (name and dictionary endpoints) borrow catalog bytes
  // kept alive for this policy call only. Copy any bytes kept beyond the call.
  virtual std::optional<FieldRecordHeader> field(std::string_view name) const = 0;
};

// One live segment as a merge policy sees it.
struct MergeSegment {
  uint64_t segId = 0;
  int32_t maxDoc = 0;        // documents written, deleted ones included
  int32_t liveDocs = 0;      // documents not deleted
  int32_t rows = 0;          // largest physical row space (nested child rows count), at least maxDoc
  // Size of the data files a merge rewrites: the segment's files without its
  // live docs file. Overlays (summary, id filter, vector indexes) are not
  // counted.
  uint64_t bytes = 0;
  uint64_t minVersion = 0;   // update versions of its documents, which follow ingest order
  uint64_t maxVersion = 0;
  uint64_t firstCommitTime = 0;  // 0 until the segment is first committed
  // Too large to merge again under the collection's MergeLimits: its live
  // size passes half of a cap (MergeLimits::terminal). The writer admits it
  // into a merge only while the output stays within the caps, so a policy
  // that never selects it loses nothing; its deletes are reclaimed by the
  // writer's delete-reclaim merges.
  bool terminal = false;
  const MergeSegmentSummary* summary = nullptr;  // never null during a policy call

  // The live share of bytes and rows: deleted documents drop out of a merge.
  uint64_t liveBytes() const { return maxDoc > 0 ? (uint64_t)((double)bytes * liveDocs / maxDoc) : 0; }
  int64_t liveRows() const { return maxDoc > 0 ? (int64_t)rows * liveDocs / maxDoc : 0; }
};

// The size limits a collection's merges respect (MergePolicyDef's
// max_merged_segment_bytes, max_merged_segment_docs, deletes_pct_allowed),
// and when it counts as quiet for idle merges (idle_merge_after_ms).
// The writer enforces the caps when it admits a merge's sources, for every
// policy; a policy may read them to plan merges that fill a segment.
struct MergeLimits {
  static constexpr uint64_t GiB = 1024ULL * 1024 * 1024;
  // Defaults by collection kind; an explicit MergePolicyDef field wins.
  static constexpr uint64_t DEFAULT_MAX_BYTES = 5 * GiB;
  static constexpr int64_t DEFAULT_MAX_DOCS = 50'000'000;
  // A collection with a vector field: about 8M 768-dim float vectors
  // (~25 GiB of column), so the doc cap binds and per-segment IVF lists stay
  // within the default nlist clamp.
  static constexpr uint64_t VECTOR_MAX_BYTES = 32 * GiB;
  static constexpr int64_t VECTOR_MAX_DOCS = 8'000'000;
  // A REMOTE directory: a cold query's first touch fetches roughly the
  // segment, so segments stay small.
  static constexpr uint64_t REMOTE_MAX_BYTES = 1 * GiB;
  static constexpr int64_t REMOTE_MAX_DOCS = 10'000'000;
  static constexpr int32_t DEFAULT_DELETES_PCT_ALLOWED = 20;
  static constexpr int64_t DEFAULT_IDLE_MERGE_AFTER_MS = 60'000;
  static constexpr int64_t MAX_IDLE_MERGE_AFTER_MS = 30LL * 24 * 3600 * 1000;
  static constexpr int64_t SETTLED_IDLE_PERIODS = 10;

  uint64_t maxMergedSegmentBytes = DEFAULT_MAX_BYTES;  // 0 = unlimited
  int64_t maxMergedSegmentDocs = DEFAULT_MAX_DOCS;     // 0 = unlimited
  // A segment the policy no longer merges is rewritten once more than this
  // percent of its documents are deleted; 100 never rewrites.
  int32_t deletesPctAllowed = DEFAULT_DELETES_PCT_ALLOWED;
  // How long after the last flush the writer asks the policy for idle merges
  // (MergePolicy::findIdleMerges); 0 = never.
  int64_t idleMergeAfterMs = DEFAULT_IDLE_MERGE_AFTER_MS;

  bool operator==(const MergeLimits&) const = default;

  static MergeLimits unlimited() { return {0, 0, 100, 0}; }

  // Whether a merge output of `liveBytes` and `liveDocs` stays within both caps.
  bool fits(uint64_t liveBytes, int64_t liveDocs) const {
    return (maxMergedSegmentBytes == 0 || liveBytes <= maxMergedSegmentBytes)
        && (maxMergedSegmentDocs == 0 || liveDocs <= maxMergedSegmentDocs);
  }
  // Over half of either cap: any further merge of it would pass that cap
  // unless its partners are smaller than what it already holds.
  bool terminal(uint64_t liveBytes, int64_t liveDocs) const {
    return (maxMergedSegmentBytes > 0 && liveBytes > maxMergedSegmentBytes / 2)
        || (maxMergedSegmentDocs > 0 && liveDocs > maxMergedSegmentDocs / 2);
  }
  // Whether segments holding `liveBytes` and `liveDocs` together reach a cap,
  // so merging them in segId order builds a terminal segment.
  bool filled(uint64_t liveBytes, int64_t liveDocs) const {
    return (maxMergedSegmentBytes > 0 && liveBytes >= maxMergedSegmentBytes)
        || (maxMergedSegmentDocs > 0 && liveDocs >= maxMergedSegmentDocs);
  }
};

// Node-level defaults for the caps above, by collection kind (0 = unlimited).
// Set from --indexing.merge-max-* at launch; an explicit MergePolicyDef field
// still wins. The initial values are the MergeLimits constants.
struct MergeLimitDefaults {
  uint64_t maxBytes = MergeLimits::DEFAULT_MAX_BYTES;
  int64_t maxDocs = MergeLimits::DEFAULT_MAX_DOCS;
  uint64_t vectorMaxBytes = MergeLimits::VECTOR_MAX_BYTES;
  int64_t vectorMaxDocs = MergeLimits::VECTOR_MAX_DOCS;
  uint64_t remoteMaxBytes = MergeLimits::REMOTE_MAX_BYTES;
  int64_t remoteMaxDocs = MergeLimits::REMOTE_MAX_DOCS;

  bool operator==(const MergeLimitDefaults&) const = default;
};

// Ids of candidate segments in admission order.
using MergeSpec = std::vector<uint64_t>;

// Decides which segments of a collection merge. The writer asks after a
// flush, a merge, force-merge resume, or a change to the published policy
// selection or node merge factor. When findMerges has nothing to run and no
// segment has been flushed for MergeLimits::idleMergeAfterMs, it asks
// findIdleMerges, at most one admitted idle merge per quiet period. It evaluates the policy on the serial merge worker
// using the segments present at selection. It runs the first runnable spec after trimming
// unknown, empty, merging and duplicate sources and skipping sets left with
// fewer than two sources. Admission tries starting points in spec order when
// fields disagree or resource limits leave fewer than two sources. An attempt
// stops at the first compatible source that would exceed the collection's
// MergeLimits, so a spec is best given in segId order. An execution failure
// stalls the admitted set. Retry timers, budget changes, or sort changes can
// make it eligible again. Scheduling, the RAM budget and merge admission stay
// with the writer.
//
// Calls are serialized per collection and made under the writer's index
// lock: keep them to in-memory work beyond the summary reads. A policy is
// built per collection from its schema's merge_policy (MergePolicyRegistry)
// and rebuilt when that selection or the node merge factor changes.
class MergePolicy {
public:
  virtual ~MergePolicy() = default;

  // Merges to run now, most urgent first; empty when none is due.
  // `segments` are in segId order, including terminal segments. The writer
  // may ask again with members of a stalled set removed.
  virtual std::vector<MergeSpec> findMerges(std::span<const MergeSegment> segments) const = 0;

  // Merges to run once the collection has gone quiet and findMerges has none:
  // typically the small segments ordinary merges leave waiting for peers that
  // never come. Same input and contract as findMerges. Empty by default. A
  // policy that returns a set here should not return it again once merged,
  // or quiet collections keep rewriting the same data. `settled` is set once
  // no segment has been flushed for MergeLimits::SETTLED_IDLE_PERIODS quiet
  // periods, when more flushes are unlikely to follow soon.
  virtual std::vector<MergeSpec> findIdleMerges(std::span<const MergeSegment> segments, bool settled) const {
    (void)segments;
    (void)settled;
    return {};
  }

  // The tier of a segment, reported in segment stats (merge_level); 0 for a
  // policy without tiers.
  virtual int32_t level(const MergeSegment& segment) const {
    (void)segment;
    return 0;
  }
};

}  // namespace luxir
