// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "luxir/util/Metrics.h"

#include <atomic>
#include <chrono>
#include <deque>
#include <optional>
#include <string>
#include <mutex>
#include <span>
#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>
#include <oneapi/tbb/flow_graph.h>
#include <oneapi/tbb/task_arena.h>
#include "luxir/index/AuxInfo.h"
#include "CommitSnapshotRegistry.h"
#include "luxir/index/IndexRamBudget.h"
#include "luxir/util/ApiError.h"
#include "luxir/index/MergeCostModel.h"
#include "luxir/index/MergeSlots.h"
#include "luxir/store/Directory.h"
#include "luxir/store/Manifest.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/ReaderManager.h"
#include "luxir/server/LuxirError.h"
#include "luxir/util/DeadlineScheduler.h"
#include "Inverter.h"
#include "StoredDictionaryRegistry.h"
#include "UpdateMessage.h"
#include "VectorIndexBuilder.h"


namespace luxir {

// The writer is closed: the collection is being deleted or the node is
// shutting down (UNAVAILABLE).
class IndexWriterClosedError : public ApiError {
public:
  explicit IndexWriterClosedError(const std::string& message)
    : ApiError(ErrorKind::UNAVAILABLE, "writer_closed", message) {}
};

#define INDEX_TRACE LOG_TRACE
// redefine DEBUG to TRACE level which shouldn't currently be logged!
#define INDEX_DEBUG LOG_TRACE
// #define INDEX_DEBUG LOG_DEBUG

// this is currently outside of the IW class just so we can format it in loggin.
  class SegInfo {
  public:
    uint64_t segId;
    uint64_t creatorEpoch;
    uint64_t initialLiveGen = 0;
    uint64_t initialLiveEpoch;
    uint64_t liveEpoch;
    int32_t maxDoc;            // one-past-highest-doc (doesn't count deletes)
    int32_t liveDocs = 0;      // number of live documents in latest liveGen.
    int32_t mergeRows;         // largest physical row space, for merge sizing
    int32_t mergeLevel = -1;  // maintained by the MergePolicy.
    uint64_t liveGen = 0;  // the latest version of the deletes that this segment contains, or 0 if no deletes.
    int64_t mergedLiveGen = -1;  // source generation covered by the merge
    int64_t mergeDiffLiveGen = -1; // generation pinned while loading a swap diff, protected by indexMutex
    uint32_t preparationPins = 0; // protected by indexMutex
    uint64_t publishedLiveGen = 0; // the generation in the published snapshot
    std::vector<uint64_t> obsoleteLiveGens; // protected by indexMutex
    uint64_t mergedIntoSegId = 0;  // segId of the segment this segment was merged into.
    uint64_t firstCommitTime = 0;  // first time this segment was committed as part of the index.
    uint64_t lastCommitTime = 0;  // last time this segment was committed as part of the index

    bool merging = false;     // set to true when a merge is in progress with this segment as input.

    // The segment's open core once the writer needed one (deletes, a merge, an overlay
    // build); kept until the segment is retired. Shared both ways with readers: filled from the
    // published IndexReader when that holds the segment, and handed to readers that open a
    // snapshot this writer published (CommitSnapshot::openCores). Atomic: commit and merge
    // threads fill it without a lock (IndexWriter::getSegmentCore).
    std::atomic<std::shared_ptr<SegmentCore>> sharedSegmentCore = nullptr;

    // Null until known; once populated, the physical dictionary's bounds never change.
    std::atomic<std::shared_ptr<const IdRange>> idRange = nullptr;
    std::atomic<uint64_t> idDictionaryBlocks = UINT64_MAX;

    // Oldest input schema binding; merging does not backfill fields.
    SchemaBinding schema;

    // info about the min and max versions of documents in this segment, derived from the update message sequence number.
    // this can help us determine if we can skip applying deletes to this segment from another segment.
    uint64_t minVersion = 0;
    uint64_t maxVersion = 0;

    // "personal" deletes to be applied to this segment.  Only used to catch up when merging was happening concurrently
    // with applying deletions and hence they could not be applied to this segment yet.  See finishCommitBody()
    // where deletes are applied. Immutable inverter batches are shared with pending commits.
    MultiDeletesData personalDeletes;

    // Filenames written for this segment that have not yet been fsynced.
    // Populated by PostingsWriter::finish() and drained at commit time.
    std::vector<std::string> unsyncedFiles;
    // Base files and catalog are immutable once the segment is registered.
    std::vector<FileDescriptor> baseFiles;
    CatalogRange catalog;
    std::optional<FileDescriptor> liveFile;

    // Segment-local aux overlays recorded in SegmentInfo.overlays.  Vector
    // ANN entries are carried by segment liveness; coreGen does not
    // participate.
    std::vector<AuxInfo> auxOverlays;
    // High-water mark survives separately published drops.  Atomic: a background
    // build takes a generation while a commit writes the mark to its manifest.
    std::atomic<uint64_t> nextOverlayGen = 0;

    // Overlays this segment still owes its ann.auto_build fields, and the scan that
    // worked them out (see IndexWriter::overlayScanEpoch).  Protected by indexMutex.
    struct OverlayWant {
      int64_t vectors = 0;
      uint32_t failures = 0;
      std::chrono::steady_clock::time_point notBefore{};
    };
    boost::unordered_flat_map<std::string, OverlayWant> overlayWants;
    uint64_t overlayScanEpoch = 0;

    uint64_t liveEpochFor(uint64_t gen, uint64_t writerEpoch) const { return gen == initialLiveGen ? initialLiveEpoch : writerEpoch; }

    SegInfo(uint64_t segId, uint64_t creatorEpoch, int nDocs)
      : segId(segId), creatorEpoch(creatorEpoch), initialLiveEpoch(creatorEpoch), liveEpoch(creatorEpoch),
        maxDoc(nDocs), liveDocs(nDocs), mergeRows(nDocs) {}

    // Forced selection estimates child survival from the live root fraction.
    int64_t estimatedLiveMergeRows() const {
      if (mergeRows == maxDoc) return liveDocs;
      return (int64_t)mergeRows * liveDocs / maxDoc;
    }

    // Friendly name for logs that matches the segment filenames.
    std::string name() const {
      return "s" + Postings::segmentKey(segId, creatorEpoch);
    }
  };


inline std::string format_as(const SegInfo& seg) {
  return fmt::format("(seg={} max={} live={} lgen={} mlevel={} merging={} mlgen={} mto={} ctime={} minV={} maxV={} sgen={} pdel={})", seg.name(), seg.maxDoc, seg.liveDocs, seg.liveGen, seg.mergeLevel, seg.merging,
                     seg.mergedLiveGen, seg.mergedIntoSegId, seg.lastCommitTime, seg.minVersion, seg.maxVersion, seg.schema.generation(), seg.personalDeletes.size());
}



/// The IndexWriter is a level above Inverter & PostingsWriter that coordinates
/// indexing activity for a single index / directory.
class IndexWriter {
  // Set once when closing, never cleared.
  std::atomic<bool> closed = false;
  std::atomic<bool> failed = false;
  std::shared_ptr<const std::string> failureReason; // immutable once failed is published
  std::mutex closeMutex;
  std::mutex publicationMutex; // held only while constructing and publishing a manifest
  std::mutex indexMutex;
  std::vector<std::string> manifestNames;
  std::vector<std::string> pendingRetirement; // publicationMutex
  uint64_t completedUpdateVersion = 0; // indexMutex
  IncarnationState writerState;
  uint64_t writerEpoch = 0;
  uint64_t nextManifestGen = 0;
  std::string incarnation;

public:

  std::function<void()> onSuperseded; // Diagnostic only; failures cannot mask the fencing error.
  // The node's and the collection's counters; set by the collection that opens
  // this writer.
  std::shared_ptr<Metrics> metrics = Metrics::detached();
  std::shared_ptr<CollectionMetrics> collectionMetrics = CollectionMetrics::detached();
  struct MergeFailureInfo {
    std::vector<uint64_t> sourceSegIds;
    uint64_t outputSegId = 0;
    std::string phase;
    std::string exceptionType;
    std::string message;
    bool outputPublished = false;
  };

  using AuxStats = ReaderManager::AuxStats;
  struct SegmentStats : ReaderManager::SegmentStats {
    int32_t mergeLevel = 0;
    bool merging = false;
  };
  struct DeletePassStats {
    uint64_t deletePassCount = 0, deletePassNanos = 0, deletePassMaxNanos = 0;
    uint64_t deletePassRetiredBytes = 0; // removed from pending; merges may still own them
    // Selected facts; new facts are the selected pending owners, excluding carry-only replay.
    uint64_t deletePassFacts = 0, deletePassNewFacts = 0;
    // Clipped facts summed over segments, in total and for the largest pass.
    uint64_t deletePassProbes = 0, deletePassMaxProbes = 0;
  };
  struct Stats : ReaderManager::SnapshotStats<SegmentStats>, DeletePassStats {
    uint64_t commits = 0;
    uint64_t overlayBacklogSegments = 0, overlayBacklogVectors = 0;
    uint64_t activeMerges = 0;
    uint64_t flushing = 0, idle = 0, indexing = 0;
    uint64_t retainedDeleteBytes = 0;
    uint64_t completedUpdateVersion = 0;
    uint64_t minInverterDocVersion = UINT64_MAX;
    uint64_t frontierHeldDeleteBytes = 0;
    uint64_t pendingRetirableDeleteBytes = 0, pendingHeldDeleteBytes = 0, mergeCarryDeleteBytes = 0;
    // liveDocs files written by commits, passes, merges and flushes.
    uint64_t liveDocsBytesWritten = 0;
    uint64_t pinningInverterFlushes = 0, deleteOnlyKneeFlushes = 0;
    uint64_t deleteOnlyFlushCap = 0;
  };

  // TODO: if we don't need to expose MergePolicy, this could also be moved to the cpp file
  // if we add a method to IndexWriter to get/set the merge factor or other configurable things.
  class MergePolicy {
    std::vector<SegInfo*> segsCopy;
    std::vector<int32_t> levelCounts;
    int32_t segCount = 0;  // a sanity check that we are in-sync with segments in the IndexWriter.
  public:
    static constexpr int32_t DEFAULT_MERGE_FACTOR = 10;
    IndexWriter& iw;
    int32_t outstandingMerges = 0;
    int32_t mergeFactor = DEFAULT_MERGE_FACTOR;
    // TODO: Hmmm, a high merge floor can lead to some O^N2 behavior: see https://issues.apache.org/jira/browse/LUCENE-10574
    // Perhaps an alternative would be to remove the floor and then kick off merges like normal, *but*
    // when a merge happens at tier 3, sweep up all the smaller segments as well.  I'm not sure this
    // really makes sense though since it would only occasionally fix the "many small segments" problem, and
    // it is the indexing pattern that is causing the issue.  Perhaps this should be fixed by the user
    // through an API that requests a more aggressive merge to sweep up small segments.

    // Methods with _ prefix should be called with the indexMutex already locked.
    MergePolicy(IndexWriter& iw) : iw(iw) {}

    void setMergeFactor(int32_t mergeFactor) {
      this->mergeFactor = std::max(2,mergeFactor);
    }

    // re-calculate the merges from scratch (i.e. not incrementally)
    // does not kick off any merges.
    void refresh() {
      std::lock_guard<std::mutex> lock(iw.indexMutex);
      _refresh();
    }

    void _refresh() {
      segCount = 0;
      levelCounts.clear();
      for (auto& [segId, seg] : iw.segInfos) {
        _update(seg.get());
      }
    }

    void _sanityCheck() {
      if ((size_t)segCount != iw.segInfos.size()) {
        LOG_ERROR(
                "Internal Error, please report. MergePolicy segCount {} does not match live segment count of {}.",
                segCount, iw.segInfos.size());
        _refresh();  // Fix the bug.  This currently no longer triggers, but is left here for defensive reasons.
      }
    }

    // TODO: deletes are not considered.  The level comes from physical rows and a merge
    // needs mergeFactor segments at one level, so a mostly-deleted segment keeps
    // its level and its dead docs are reclaimed only once that level fills;
    // overwrite-heavy loads grow the index until then.
    //
    // Integer arithmetic: a floating-point log ratio rounds exact powers of the
    // merge factor (e.g. 100 docs for factor 10) down a level.
    int32_t _mergeLevelForRows(int32_t rows) const {
      int32_t level = 0;
      for (int64_t bound = mergeFactor; rows >= bound; bound *= mergeFactor) {
        level++;
      }
      return level;
    }

    // Reserve any merge-policy storage needed by _update(seg) before the
    // caller mutates segment ownership.  Call with indexMutex locked.
    void _prepareUpdate(SegInfo* seg) {
      int32_t mergeLevel = _mergeLevelForRows(seg->mergeRows);
      if (mergeLevel >= (int)levelCounts.size()) {
        levelCounts.resize(mergeLevel + 1);
      }
    }

    // Update the merge level of a segment and return the segment level to merge, or -1 if no merge needed.
    // If seg is nullptr, then we check all segment levels for a merge.
    // Call with indexMutex locked.
    int32_t _update(SegInfo* seg) {
      // assert that the index mutex is locked
      int32_t mergeLevel = -1;

      if (seg != nullptr) {
        segCount++;

        // For MERGE_FACTOR 10, rows 0-9 = level 0, 10-99 = level 1, etc.
        seg->mergeLevel = _mergeLevelForRows(seg->mergeRows);
        if (seg->mergeLevel >= (int) levelCounts.size()) {
          levelCounts.resize(seg->mergeLevel + 1);
        }
        if (++levelCounts[seg->mergeLevel] >= mergeFactor) {
          mergeLevel = seg->mergeLevel;
        }
        INDEX_DEBUG("merge level update: seg={} segLevel={} segLevelCount={} mergeLevel={}", *seg, !seg?-1:seg->mergeLevel, !seg?-1:levelCounts[seg->mergeLevel], mergeLevel);
      } else {
        // check all levels
        for (auto i = 0u; i < levelCounts.size(); i++) {
          if (levelCounts[i] >= mergeFactor) {
            mergeLevel = i;
            break;
          }
        }
        INDEX_DEBUG("merge level update: seg=ALL mergeLevel={}", mergeLevel);
      }


      return mergeLevel;
    }

    // True for a segment a merge holds, or will gather once the queue reaches its
    // level.  Without a queued merge a full level may be one that cannot be admitted.
    // Call with indexMutex locked.
    bool _mergeImminent(const SegInfo& seg) const {
      if (seg.merging) return true;
      return outstandingMerges > 0 && seg.mergeLevel >= 0 && seg.mergeLevel < (int)levelCounts.size()
          && levelCounts[seg.mergeLevel] >= mergeFactor;
    }

    // Call with indexMutex locked.
    void _remove(SegInfo* seg) {
      segCount--;
      if (seg->mergeLevel >= 0) {
        levelCounts[seg->mergeLevel]--;
      }
    }

    // Call with indexMutex locked, returns true if new merge message was sent.
    bool _maybeMergeSegments(SegInfo* seg) {
      int mergeLevel = -1;
      {
        // const std::lock_guard<std::mutex> lock(iw.indexMutex);
        mergeLevel = _update(seg);
        if (mergeLevel < 0 || outstandingMerges > 0 || iw._forceMergePendingLocked()) {
          return false;
        }
      }

      class MyMergeMessage : public MergeMessage {
      public:
        void handle(IndexWriter& iw) override { unused(iw); }
        void done(IndexWriter& iw) override {
          unused(iw);
          delete this;
        }
      };

      auto msg = std::make_unique<MyMergeMessage>();
      msg->mergeLevel = mergeLevel;
      if (!iw._submitMergeLocked(msg.get())) {
        return false;
      }
      msg.release();
      return true;
    }
  };  // end MergePolicy

  Directory& dir;
  std::unique_ptr<IndexRamBudget> privateIndexRamBudget;
  IndexRamBudget* indexRamBudget;
  StoredDictionaryRegistry storedDictionaries;

  // the last segId generated. Atomic since we don't grab any lock in the merge code to generate a new segment id.
  std::atomic_uint64_t lastSegId;

  CommitSnapshotRegistry& snapshots;
  CommitId openingCommit; // Captured before this writer becomes externally visible.
  std::atomic<std::shared_ptr<const CommitSnapshot>> lastSnapshot;

  std::unique_ptr<MergePolicy> mergePolicy;

  // Tracks current segments in the index.  Keyed by uint64_t segId.
  // There needs to be higher level protection for transactions like replacing N segments with a new merged segment.
  // protected by indexMutex
  using SegMap = boost::unordered_flat_map<uint64_t, std::unique_ptr<SegInfo>>;
  SegMap segInfos;
  // boost::unordered::unordered_flat_set<std::unique_ptr<SegInfo>, SegIdHash, SegIdEqual> segInfos;
  // boost::unordered::unordered_flat_set can't currently be used because it lacks an extract() method, which is
  // the only way of removing a move-only object from the set.

  // Segments marked for deletion (all docs deleted) - will be removed after next commit
  // protected by indexMutex
  std::vector<std::unique_ptr<SegInfo>> segmentsToDelete;

  // Retired segments whose files are deleted, waiting for segmentReleaseNode
  // to drop their readers.  protected by retiredMutex
  std::mutex retiredMutex;
  std::vector<std::unique_ptr<SegInfo>> retiredSegments;


  // protected by indexMutex
  // If we don't need to look up by segment id, we could just use a vector for idleInverters.
  boost::unordered_flat_map<Inverter*, std::unique_ptr<Inverter>> idleInverters;
  boost::unordered_flat_map<Inverter*, std::unique_ptr<Inverter>> busyInverters;
  boost::unordered_flat_map<Inverter*, std::unique_ptr<Inverter>> flushingInverters;

  // Commits whose finishCommitBody must wait for submitted merges to complete.
  // Every waiter has one leftToFlush hold per outstanding merge.  Protected by
  // indexMutex.
  std::vector<UpdateMessage*> waitingForMerges;

  // Client merge-down requests are serialized through their durable publish
  // commit.  The original UpdateMessage remains owned here until its response
  // is completed.  Protected by indexMutex.
  std::deque<UpdateMessage*> pendingForceMerges;
  UpdateMessage* activeForceMerge = nullptr;
  // max_segments commits from initiation through their commit body.  Until a
  // force merge is in the (serial) merge queue, policy merges hold off: one
  // queued ahead of it, e.g. started by the commit's own flushes, would rewrite
  // segments the force merge rewrites again.  Policy merges submitted after it
  // run after it.  Protected by indexMutex.
  int32_t forceMergeIntents = 0;

  bool _forceMergePendingLocked() const {
    return forceMergeIntents > 0 || !pendingForceMerges.empty();
  }

  // The last updateNumber generated (the first update number generated will be 1).
  // Only ever advanced from startUpdateBody, whose node has concurrency 1, so the
  // increment needs no lock.  Relaxed atomic solely so stats() can read it while
  // an update is in flight without a formal data race.
  std::atomic<uint64_t> updateNumber = 0;

  // Next session-local tag for updateSequencerNode.
  uint64_t updateOrdinal = 0;

  // Used for sequencing update messages containing commits.
  // Not used for index_gen since not every commit will end up changing the index.
  uint64_t commitNumber = 0;

  // Last durably published index generation. Protected by indexMutex.
  uint64_t indexGen = 0;
  
  // Segment composition generation. Incremented only when the set of segments changes (not for deletes).
  // This serves as an efficient cache key for structures that depend on segment composition but not deletes.
  // Protected by indexMutex.
  uint64_t coreGen = 0;
  
  // Track segment IDs from the last durable commit to detect composition changes.
  // Protected by indexMutex.
  std::vector<uint64_t> lastCommittedSegIds;

  // Schema generation read from IndexInfo on startup and advanced only after
  // a new commit is durable. Protected by indexMutex.
  uint64_t schemaGen_ = 0;
  uint64_t nextSchemaVersion = 0;

  // Aux indexes (vector ANN, future autocomplete, ...) currently published in
  // manifest. Both commit and schema publication update these under
  // publicationMutex. Used for carry-forward
  // (entries not rebuilt by this commit are preserved) and orphan-file cleanup
  // (files referenced by the previous list but not the new one are deleted).
  // Publication and stats reads are protected by indexMutex.
  std::vector<AuxInfo> currentAuxIndexes_;

  // One entry per segment overlay referenced by the last published IndexInfo,
  // keyed by owning segment (the manifest nests overlays under SegmentInfo;
  // this preserves that association in memory).  Consumers: orphan-file
  // cleanup after publishing a new IndexInfo and activation seeding at
  // startup.  The authoritative per-segment copy lives on SegInfo.
  struct PublishedOverlay {
    uint64_t segId;
    AuxInfo info;
  };
  // Publication and stats-related ownership transitions are protected by
  // indexMutex; commit/merge pipeline reads follow their existing ownership.
  std::vector<PublishedOverlay> currentSegmentOverlays_;

  std::optional<MergeFailureInfo> lastMergeFailure;

  // Concrete vector overlay names ("vec.<field>") that have been explicitly
  // activated by commits or materialized merge outputs, or seeded from manifest
  // overlays at startup.  Intent-only activation is process-local; startup
  // seeds only from overlays that actually exist in the manifest.  Protected by
  // indexMutex.
  boost::unordered_flat_set<std::string> activeVectorOverlayNames;
  // Vector selectors of the commit now in finishCommitBody, set under the same
  // indexMutex hold that captures its segments.  A merge output swapped in after
  // that capture misses the commit's build, so it must see this intent.
  std::vector<std::string> inFlightVectorSelectors;

  // Background builds for ann.auto_build fields.  They run on overlayBuildNode,
  // a serial node of the update graph, so in the indexing arena: within
  // index.threads, at its priority and nice, and above the search floor.  Each
  // build holds a node-wide merge slot (indexing.max-concurrent-merges) while
  // it runs.  A build takes no commit lock, so commits run throughout; close()
  // cancels it and its drain waits at most one cancel slice.  State is
  // protected by indexMutex unless noted.
  std::shared_ptr<const Schema> autoBuildSchema; // the schema autoBuildEnabled describes
  bool autoBuildEnabled = false;                 // some field or template opts in
  uint64_t overlayScanEpoch = 1;                 // advances when the schema changes
  // Built and staged, waiting for a commit to attach them.
  struct FinishedOverlay {
    uint64_t segId;
    AuxInfo info;
  };
  std::vector<FinishedOverlay> finishedOverlays;
  bool overlayBuildRunning = false;  // overlayBuildNode is scanning or building
  // A run of overlayBuildNode is queued and has not started; it then looks for
  // work again, so a request is never lost to a run that is finishing.
  std::atomic<bool> overlayBuildQueued = false;
  bool overlayBuildsPaused = false;  // testDeleteAllData is taking the segments away
  bool overlayPublishInFlight = false;
  // The pinned segment being built, and what for.
  SegInfo* overlayBuildTarget = nullptr;
  std::string overlayBuildTargetName;
  // Tells the running build to stop: writer closing, target gone, or an explicit
  // build taking over.  Set and reset (per build) under indexMutex, so a build
  // never starts after close() set it.  Polled by the build between row slices.
  std::atomic<bool> overlayBuildCancel = false;
  // The timer only queues a run of overlayBuildNode, so the process-wide
  // DeadlineScheduler thread never waits on a build.
  DeadlineScheduler::Slot overlayBuildSlot{[this] { requestOverlayBuildRun(); }};

  // Registered atomically with flushed segments and snapshotted with them.
  // A batch survives until a covering commit or a delete pass retires it.
  // Merge catch-up can hold additional references. Protected by indexMutex.
  MultiDeletesData pendingDeletes;
  // Set when a registered segment gains carried personalDeletes; the pass
  // scan that finds none clears it. indexMutex.
  bool carriedDeletes = false;
  uint64_t durableUpdateVersion = 0;
  // Newest batch retired from pending. A pass retires without publishing, so
  // the next manifest must cover it. indexMutex.
  uint64_t preparedDeleteVersion = 0;
  // Smallest minDocVersion over busy, idle and flushing inverters: lowered at
  // release, recomputed when the inverter holding it leaves. indexMutex.
  uint64_t minInverterDocVersion = UINT64_MAX;
  // Version of the newest commit to complete, published or not. Commits
  // complete in version order: startUpdateNode is serial and assigns versions
  // and ordinals together, and initiateCommit assigns commitNum in ordinal
  // order. So a packet claimed at or below it no longer belongs to an
  // outstanding commit and returns to passes. Protected by indexMutex.
  uint64_t completedCommitVersion = 0;
  bool deletePassQueued = false; // indexMutex, includes a running pass
  // A failed pass holds passes until deletePassRetrySlot fires. The delay
  // doubles per consecutive failure and resets on a successful pass or commit.
  static constexpr std::chrono::milliseconds DELETE_PASS_RETRY_MIN{100};
  static constexpr std::chrono::milliseconds DELETE_PASS_RETRY_MAX{5000};
  std::chrono::milliseconds deletePassBackoff{0}; // indexMutex
  bool deletePassHeld = false; // indexMutex
  DeadlineScheduler::Slot deletePassRetrySlot{[this] { deletePassRetryFired(); }};
  // Every pending batch at or below this has left pressure as retirable: one
  // registering at or below it is marked then, and markRetirableLocked marks
  // the rest as the frontier, which never falls, passes them. indexMutex.
  uint64_t retirableThrough = 0;
  uint64_t pinningInverterFlushes = 0, deleteOnlyKneeFlushes = 0; // indexMutex
  DeletePassStats deletePassStats; // counters only, protected by indexMutex
  std::atomic<uint64_t> liveDocsBytesWritten = 0;
  class DeletePassMessage;

  // One delete application: every registered segment, pinned against
  // retirement until unpin(); the packets it applies; and the version through
  // which it retires pending batches. Commits and delete passes capture,
  // apply and reconcile it the same way.
  struct DeleteApplication {
    IndexWriter& writer;
    std::vector<SegInfo*> segs;
    std::vector<SegInfo*> targets; // segments a selected packet may touch
    MultiDeletesData selected;     // pending and carried packets
    MultiDeletesData pending;      // the selected batches from pendingDeletes
    uint64_t retireThrough = 0;
    bool pinned = false;

    explicit DeleteApplication(IndexWriter& owner) : writer(owner) {}
    DeleteApplication(const DeleteApplication&) = delete;
    DeleteApplication& operator=(const DeleteApplication&) = delete;
    ~DeleteApplication() { unpin(); }
    void select(const std::shared_ptr<const SortedDeletes>& packet, bool fromPending);
    void unpin();
  };

  // In an update response, we could return an update number, or a commit number, or even a monotonic time.
  // This would allow a searching client to specify a time to search up to.
  // Time of the last commit (since 1970 epoch) in microseconds. Guaranteed to be strictly increasing.
  std::atomic_uint64_t lastCommitTime;

  // Commits performed by this writer instance (process lifetime, not persisted).
  std::atomic_uint64_t commitCount = 0;

  // Deferred-commit (commit_within_ms) state, guarded by autoCommitMutex.
  // pending/deadline registration and clearing happen on the serial graph entry
  // node (startUpdateBody), so they are exactly ordered against the commits that
  // satisfy them; the scheduler callback and auto-commit completion run on other
  // threads.  The slot may fire spuriously (stale arm after an explicit commit
  // cleared pending); the callback re-checks state and no-ops or re-arms.
  std::mutex autoCommitMutex;
  DeadlineScheduler::Clock::time_point autoCommitDeadline{};
  bool autoCommitPending = false;   // uncommitted data with a deadline exists
  bool autoCommitInFlight = false;  // auto-commit submitted, not yet done(); the
                                    // slot is not re-armed until it completes, so
                                    // auto-commits never stack behind a slow commit
  uint64_t autoCommitMaxVersion = 0;  // highest updateVersion registered pending;
                                      // publication clears pending only once a
                                      // commit watermark covers it, so a FAILED
                                      // commit leaves the deadline to retry
  DeadlineScheduler::Slot autoCommitSlot{[this] { autoCommitTimerFired(); }};

  // TBB flow graph nodes for processing updates.
  using UpdateMessageFunc = tbb::flow::function_node<UpdateMessage*, UpdateMessage*>;
  using UpdateMessageMultiFunc = tbb::flow::multifunction_node<UpdateMessage*, std::tuple<UpdateMessage*>>;
  // use a multfunction node when there is no downstream consumer (i.e. the output is dropped or can be dropped)
  // using a normal function node would cause buffering.

  // The graph outlives whatever task first uses it (a collection is built
  // inside a shared lazy build's short-lived group), so its cancellation
  // context must not bind to that task's context as a parent.
  tbb::task_group_context updateContext{tbb::task_group_context::isolated};
  // A flow graph runs its tasks in the arena it is constructed in, so the ctor
  // emplaces it inside the writer's arena.
  oneapi::tbb::task_arena* indexArena;
  std::optional<tbb::flow::graph> updateGraph;
  std::unique_ptr<UpdateMessageMultiFunc> startUpdateNode;
  std::unique_ptr<UpdateMessageFunc> processUpdateNode;
  std::unique_ptr<tbb::flow::sequencer_node<UpdateMessage*> > updateSequencerNode;
  std::unique_ptr<UpdateMessageMultiFunc> updateFinishNode;

  // Graph node priorities (higher runs first; update batches stay at
  // tbb::flow::no_priority).  See the node construction in the ctor.
  static constexpr tbb::flow::node_priority_t MERGE_PRIORITY = 1;
  static constexpr tbb::flow::node_priority_t FLUSH_PRIORITY = 2;

  using InverterMultiFunc = tbb::flow::multifunction_node<Inverter*, std::tuple<UpdateMessage*>>;
  std::unique_ptr<InverterMultiFunc> segmentFlushNode;

  using ContinueMultiFunc =
      tbb::flow::multifunction_node<tbb::flow::continue_msg, std::tuple<void*>>;
  std::unique_ptr<ContinueMultiFunc> pressureCheckNode;
  std::atomic<bool> pressureCheckQueued = false;
  IndexRamBudget::PressureRegistration pressureRegistration;

  // Drops retired segments' readers.  That unmaps their files, which for a
  // large merge's sources can take most of a second (on tmpfs the unmap frees
  // the unlinked files' pages), so it stays off the commit that retired them.
  std::unique_ptr<ContinueMultiFunc> segmentReleaseNode;

  // The node-wide merge limit (null = none) and this writer's place in its
  // queue.  A slot handed to the ticket wakes mergeResumeNode, which submits
  // the due policy merge or hands the slot back.
  std::shared_ptr<MergeSlots> mergeSlots;
  std::shared_ptr<MergeSlots::Ticket> mergeTicket;
  std::unique_ptr<ContinueMultiFunc> mergeResumeNode;
  // Background overlay builds share the merge slots through a ticket of their
  // own, which wakes overlayBuildNode.
  std::shared_ptr<MergeSlots::Ticket> overlayBuildTicket;
  std::unique_ptr<ContinueMultiFunc> overlayBuildNode;

  std::unique_ptr<tbb::flow::sequencer_node<UpdateMessage*> > commitSequencerNode;
  std::unique_ptr<UpdateMessageMultiFunc> commitFinishNode;

  using MergeMessageMultiFunc = tbb::flow::multifunction_node<MergeMessage*, std::tuple<void*>>;
  std::unique_ptr<MergeMessageMultiFunc> mergeSegmentsNode;


  // indexRamBudget is the (usually node-wide) pool that parallel merge tasks
  // reserve against; pass null for a private unlimited budget (tests, embedded).
  // The collection owns snapshots and closes it after draining this writer.
  // A nonnull schema is for creation only; reopening loads the manifest schema.
  // arena runs the writer's batches, flushes and merges (the node's index
  // arena, for a collection); null means the arena of the constructing thread.
  // `opened` owns a claim established after checking the caller's catalog and
  // the root loaded under it from this directory, including any listing. The
  // writer consumes it; without one, it claims and loads the root itself.
  explicit IndexWriter(CommitSnapshotRegistry& snapshots, std::shared_ptr<Schema> schema = {},
                       IndexRamBudget* indexRamBudget = nullptr,
                       int mergeFactor = MergePolicy::DEFAULT_MERGE_FACTOR, std::string initialIncarnation = {},
                       oneapi::tbb::task_arena* arena = nullptr, std::optional<WriterOpen> opened = {});
  ~IndexWriter();
  void close();

  // Per-inverter auto-flush caps, evaluated once at the end of each update batch
  // (ProtoUpdateMessage::handle): an inverter past either cap is flushed to a
  // segment on release and the next batch obtains a fresh one.  Total indexing
  // RAM is bounded by indexRamBudget, not by these; the RAM cap only keeps a
  // single inverter from outgrowing that budget or the pool's addressability,
  // and is set from LuxirConfig at collection creation (the default here applies
  // to a directly constructed writer).
  //
  // The doc cap has no config knob: it is the same soft MAX_SEGMENT_DOCS limit
  // merges are admitted against, which sits a full bit below INT32_MAX so doc-id
  // arithmetic needs no per-site overflow checks - and that slack also absorbs
  // the overshoot of the batch that trips the check.  RAM stops a real inverter
  // orders of magnitude sooner; tests lower it to flush at exact doc boundaries.
  size_t perInverterRamBytes = 64 * 1024 * 1024;
  size_t perInverterMaxDocs = PostingsReader::MAX_SEGMENT_DOCS;
  // The id filter that flushes and merges write (IdFilter.h). Set before the
  // first write; a merge moves its output to the current choice.
  IdFilter::Options idFilterOptions;
  // Delete ids per application task within one segment.
  size_t deleteApplyChunkEntries = 64 * 1024;
  // Small indexes still batch delete-only buffers: per-id cost was about 2x the
  // knee at 100K ids and 4.9x at 10K.
  uint64_t deleteOnlyFlushFloor = 64 * 1024;

  // Minimum memSize() for an idle inverter to be flushed under global RAM budget
  // pressure (releaseInverter). Shedding smaller inverters spams tiny segments
  // without meaningful RAM relief, e.g. when merge reservations hold the budget.
  size_t pressureFlushFloorBytes = 4 * 1024 * 1024;

  // Paces the segment data files background merges write (node-wide, shared
  // by Collections); null = unpaced.  Forced merges are never paced.  Set
  // before the writer's first merge, like the fields above.
  std::shared_ptr<ByteRateLimiter> mergeRateLimiter;

  // Joins the node-wide merge limit (indexing.max-concurrent-merges); without
  // it the writer's merges are limited only by its own one-at-a-time policy.
  // Call once, before the writer's first merge.
  void setMergeSlots(std::shared_ptr<MergeSlots> slots);

  // Background overlay builds.  Set before startOverlayBuilds().  The debounce
  // gives a fresh segment time to be gathered by a merge; a failed build retries
  // after retryMin, doubling up to retryMax.
  std::chrono::milliseconds overlayBuildDebounce{1000};
  std::chrono::milliseconds overlayBuildRetryMin{5000};
  std::chrono::milliseconds overlayBuildRetryMax{300000};

  // TEXT merge partitioning thresholds. Tests and constrained deployments may
  // lower these without changing the on-disk behavior of flushes or serial merges.
  // Debug builds default the byte floors to 1 so every text merge with enough
  // source term blocks partitions: the whole suite then exercises term routing,
  // tail blocks, and empty-range edge cases, not just the dedicated tests.
  // (Splits land on source block-leading terms, so tiny fields still merge
  // serially for lack of candidates.)  Tests that need serial merges pin the
  // thresholds high explicitly.
#ifdef NDEBUG
  int64_t termPartitionMinBytes = MergeCostModel::MIN_TERM_PARTITION_BYTES;
  int64_t termPartitionMinRangeBytes = MergeCostModel::MIN_TERM_RANGE_BYTES;
#else
  int64_t termPartitionMinBytes = 1;
  int64_t termPartitionMinRangeBytes = 1;
#endif
  // Zero derives the ceiling from this merge's size-scaled stream budget.
  // Tests and constrained deployments may set an explicit 2..64 ceiling.
  int32_t termPartitionMaxRanges = MergeCostModel::DERIVED_TERM_RANGES;

  // Submit an update to the IndexWriter.
  // This is the primary entry point for indexing documents.
  // A closed writer is not rejected here but in startUpdateNode, which is inside the
  // graph and hence ordered against close()'s drain; the message completes with an error.
  bool submitUpdate(UpdateMessage* msg) {
    // this is currently a simple submit to the startUpdateNode, but could be more complex in the future.
    // We could also eliminate the startUpdateNode completely and just submit to the processUpdateNode
    // after setting the sequence numbers.
    return startUpdateNode->try_put(msg);
  }

  std::shared_ptr<const std::string> getFailureReason() const {
    return failed.load(std::memory_order_acquire) ? failureReason : nullptr;
  }

  // An external check found a committed file damaged (Collection::fail): no
  // further update, flush, merge or commit may read those bytes or publish
  // over them. Admission, commit and publication all consult `failed`; a
  // publication in flight completes first, and the registry closes.
  void fail(std::string reason);

  // Advisory, for callers that would rather give up than submit (a streaming update
  // holding a cached writer).  Closing is terminal, so false may be stale but true
  // is final; the rejection that matters happens in the graph.
  bool isClosed() const {
    return closed.load(std::memory_order_relaxed) || failed.load(std::memory_order_acquire);
  }

  // Obtains an inverter for writing documents and sets its updateVersion.
  // Messages supply their admission pin. Without a pin, use the current schema.
  Inverter& obtainInverter(uint64_t updateVersion = 0, std::shared_ptr<Schema> pinned = {});

  // Starts work the manifest already owes: overlays missing on ann.auto_build
  // fields.  Later commits and merges schedule their own.
  void startOverlayBuilds();

  // Publish over the last physical snapshot without waiting for commit preparation.
  const CommitId& initialCommit() const { return openingCommit; }
  void setSchema(std::shared_ptr<Schema> schema);
  std::shared_ptr<const CommitSnapshot> updateSchema(std::function<std::shared_ptr<Schema>(const Schema*)> change);
  std::shared_ptr<Schema> getSchema() const { return lastSnapshot.load()->schema; }

  // Releases an inverter back to the pool.
  void releaseInverter(Inverter& inverter, bool flush=false);

  // Asynchronous commit that calls the callback when the commit is finished.  This should be preferred over blocking.
  void commit(std::function <void()>&& callback, UpdateMessage::CommitType commitType=UpdateMessage::COMMIT);

  // Synchronous commit.  This will effectively block but enter work-stealing mode if there is other work to do.
  // If one is not careful, this work-stealing can result in deadlocks.  Consider using the async version.
  std::optional<CommitId> commit(UpdateMessage::CommitType commitType=UpdateMessage::COMMIT);

private:
  void requestPressureCheck() noexcept;
  void pressureCheckBody();
  void pressureShedIdleLocked();
  bool startIdleFlushLocked(Inverter& inverter, bool pressure);

  class ForceMergeMessage final : public MergeMessage {
  public:
    void handle(IndexWriter& iw) override { unused(iw); }
    void done(IndexWriter& iw) override;
  };

  class MergeCommitMessage final : public UpdateMessage {
  public:
    MergeMessage* origMessage = nullptr;

    void handle(IndexWriter& iw) override { unused(iw); }
    void done(IndexWriter& iw) override;
  };

  class OverlayPublishMessage;

  // Deferred-commit (commit_within_ms) machinery; see the state block above.
  void deferCommitWithin(int64_t withinMs, uint64_t updateVersion);
  void deferredCommitPublished(uint64_t highestUpdateVersion);
  void autoCommitTimerFired();
  void autoCommitFinished();

  void startUpdateBody(UpdateMessage& msg) {
    // Rejection must come before the sequence numbers are assigned: they must stay
    // dense for the sequencer nodes. Merge continuations belong to already
    // admitted work, including automatic merges whose commits also flush.
    if (failed.load(std::memory_order_acquire) || (closed.load(std::memory_order_relaxed)
        && dynamic_cast<MergeCommitMessage*>(&msg) == nullptr)) {
      throw IndexWriterClosedError("index writer is closed");
    }
    msg.schema = lastSnapshot.load()->schema;
    // Sequences must start at 0 for the sequencer nodes.
    msg.updateVersion = updateNumber.fetch_add(1, std::memory_order_relaxed) + 1;
    msg.updateOrdinal = updateOrdinal++;
    msg.commitNum = 0;
    if (msg.commit != UpdateMessage::NO_COMMIT && !msg.publishOnly &&
        msg.commit_within_ms > 0 && msg.maxSegments == 0 && !msg.waitForMerges &&
        msg.buildAuxIndexes.empty()) {
      // Plain deferred commit: the deadline machinery owns it from here.  The
      // downgrade happens only after scheduling succeeds - if the scheduler
      // cannot arm (first-arm thread spawn or allocation failure), the message
      // keeps COMMIT and commits immediately, which trivially satisfies the
      // window and, crucially, still flows through the graph: throwing here
      // would strand the ordinal this message just consumed and hang the
      // sequencer.  (Parameterized commits ignore commit_within_ms:
      // max_segments is documented to wait for the merged layout, and
      // aux/merge params have no deferred meaning.  Pending deadlines are
      // cleared by commit publication watermarks, not here, so a failed
      // commit leaves them to retry.)
      try {
        deferCommitWithin(msg.commit_within_ms, msg.updateVersion);
        msg.commit = UpdateMessage::NO_COMMIT;
      } catch (const std::exception& e) {
        LOG_ERROR("commit_within scheduling failed; committing immediately: {}", e.what());
      }
    }
    INDEX_DEBUG("startUpdateBody: msg={} updateVersion={} updateOrdinal={} commitNum={}",
                (void*)&msg, msg.updateVersion, msg.updateOrdinal, msg.commitNum);
  }

  void processUpdateBody(UpdateMessage& msg) {
    INDEX_DEBUG("processUpdateBody: msg={}", (void*)&msg);
    try {
      msg.handle(*this);
    } catch (std::exception& e) {
      // setException logs the failure at the level its classification deserves.
      INDEX_DEBUG("processUpdateBody: msg={} failed: {}", (void*)&msg, e.what());
      msg.result.setException(e);
      // message should continue flowing to finishUpdateBody so the sequencers stay happy.
    } catch (...) {
      // Escaping the node would cancel the graph and strand this message.
      std::runtime_error error("Unknown non-standard exception while handling update");
      msg.result.setException(error);
    }
  }

  void finishUpdateBody(UpdateMessage& msg) {
    INDEX_DEBUG("finishUpdateBody: msg={}", (void*)&msg);
    {
      const std::lock_guard<std::mutex> lock(indexMutex);
      completedUpdateVersion = msg.updateVersion;
      markRetirableLocked();
      requestDeletePassLocked();
    }
    bool doneWithMessage = true;
    // A failed request has no effects, including its commit.  Commit numbers are
    // taken in initiateCommit, so skipping it leaves the commit sequencer dense.
    if (msg.commit != UpdateMessage::NO_COMMIT && msg.result.ok()) {
      doneWithMessage = false;
      try {
        initiateCommit(msg);
      } catch (std::exception& e) {
        LOG_ERROR("finishUpdateBody Exception Caught: msg={} exception={}", (void*)&msg, e.what());
        msg.result.setException(e);
        doneWithMessage = true;
      }
    }

    if (doneWithMessage) {
      try {
        msg.done(*this);
      } catch (const std::exception& e) {
        try {
          LOG_ERROR("finishUpdateBody completion threw: msg={} exception={}",
                    (void*)&msg, e.what());
        } catch (...) {
        }
      } catch (...) {
        try {
          LOG_ERROR("finishUpdateBody completion threw: msg={} unknown exception",
                    (void*)&msg);
        } catch (...) {
        }
      }
    }
  }

  void initiateCommit(UpdateMessage& msg);
  // Submit a message into commitSequencerNode.  If the message was a member of
  // waitingForMerges (msg.waitForMerges set), de-register it under indexMutex
  // before the try_put so subsequent merges don't bump a counter nobody reads.
  // Caller must hold indexMutex.
  void _releaseToCommitSequencer(UpdateMessage* msg);
  void _addMergeWaiterHoldsLocked();
  void _releaseMergeWaiterHoldsLocked();
  bool _submitMergeLocked(MergeMessage* msg);
  void _activateNextForceMergeLocked(std::vector<UpdateMessage*>& rejectedOrigins);
  void completeForceMergeOrigins(const std::vector<UpdateMessage*>& origins);
  void enqueueForceMerge(UpdateMessage& origin);
  void completeForceMerge(MergeMessage& msg);
  void _resumePolicyMergesLocked();
  bool submitMergeCommit(MergeMessage& msg, bool publishOnly);
  void segmentFlushBody(Inverter& inverter);
  bool finishCommitBody(UpdateMessage& msg);
  void deletePassBody();
  template <class Visit> bool forEachPassPacketLocked(uint64_t frontier, Visit&& visit);
  void pinSnapshotLocked(DeleteApplication& app);
  uint64_t applyDeletes(const DeleteApplication& app);
  void reconcileDeletes(const DeleteApplication& app);
  uint64_t retirePendingLocked(const DeleteApplication& app);
  uint64_t deleteFrontierLocked() const;
  bool passMayRetireLocked(const SortedDeletes& packet, uint64_t frontier) const;
  void requestDeletePassLocked() noexcept;
  void markRetirableLocked();
  void deletePassFinished(bool succeeded);
  void deletePassRetryFired();
  uint64_t minDocumentVersionLocked() const;
  uint64_t deleteOnlyFlushCapLocked() const;
  void flushPinningInverterLocked() noexcept;
  void collectObsoleteLiveDocsLocked(SegInfo& seg, std::vector<std::string>& names);
  // Caller holds publicationMutex. A supplied schema is copied before assigning history.
  void publish(api::IndexInfo& info, std::pmr::memory_resource& arena,
               std::shared_ptr<Schema> schema = {});
  uint64_t writeIndexInfoFile(std::span<SegInfo*> segs, CommitInfo& commitInfo,
                              std::span<AuxInfo> auxIndexes);
  std::vector<AuxInfo> buildAuxIndexes(const UpdateMessage& msg,
                                                   std::span<SegInfo*> segsToKeep,
                                                   std::vector<std::string>& outFilesToSync);
  void buildSegmentOverlays(const UpdateMessage& msg,
                            std::span<SegInfo*> segsToKeep,
                            std::vector<std::string>& outFilesToSync);
  // The published reader's copy of `seg`, or null; `reader` keeps it valid.
  const Segment* publishedSegment(const SegInfo& seg, std::shared_ptr<IndexReader>& reader);
  // Live docs generation `gen` of `seg`: the published reader's when it holds that
  // generation, else loaded from its file.
  std::shared_ptr<LiveDocs> loadLiveDocs(const SegInfo& seg, uint64_t gen, uint64_t epoch);
  // The segment's core: its slot's, else the published reader's, else a new one.
  // The slot is left as it was.
  std::shared_ptr<SegmentCore> acquireSegmentCore(const SegInfo& seg);
  // acquireSegmentCore, and the slot keeps it.
  std::shared_ptr<SegmentCore> getSegmentCore(SegInfo& seg);
  void seedActiveVectorOverlayNamesFromManifestLocked();
  void activateVectorOverlayNames(std::span<const std::string> names);
  // Builds outstanding active names and matches new in-flight selectors on the
  // private output. Failed names are attempted only once per merge.
  void prepareMergedVectorOverlays(SegInfo& output,
                                   boost::unordered_flat_set<std::string>& attempted,
                                   boost::unordered_flat_set<std::string>& matchedSelectors,
                                   const char*& phase);
  uint64_t nextSegmentOverlayGen(SegInfo& seg);
  std::vector<AuxInfo> buildConcreteVectorOverlays(
      SegInfo& seg,
      SegmentCore& core,
      std::span<const std::string> overlayNames,
      const Schema& schema,
      VectorIndexBuilder::BuildSite buildSite,
      std::vector<std::string>& outFiles,
      const std::atomic<bool>* cancel = nullptr);
  void deleteStagedOverlayFiles(std::span<const std::string> files,
                                std::string_view context) noexcept;
  void refreshAutoBuildSchemaLocked();
  bool overlayBuildsAllowedLocked() const { return autoBuildEnabled && !overlayBuildsPaused && !isClosed(); }
  bool overlayScanNeededLocked() const;
  // The most vectors a build could serve now, setting seg and name; retryAt is the
  // earliest a build held back by a failure could run.
  bool pickOverlayBuildLocked(SegInfo*& seg, std::string& name,
                              std::optional<std::chrono::steady_clock::time_point>& retryAt);
  void scheduleOverlayBuilds() noexcept;
  void requestOverlayBuildRun() noexcept;
  void overlayBuildNodeBody();
  void scanOverlayWants();
  void runOverlayBuild(SegInfo& seg, const std::string& name);
  void attachFinishedOverlays(std::span<SegInfo*> segs);
  void requestOverlayPublish();
  void overlayPublishFinished(bool errored);
  // Release writer ownership; snapshot pins can retain the retired files.
  void tryDeleteSegments();
  std::vector<std::unique_ptr<SegInfo>> takeDeletableSegmentsLocked();
  void retireSegments(std::vector<std::unique_ptr<SegInfo>>& segments);
  void releaseSegments(std::vector<std::unique_ptr<SegInfo>>& segments);
  void moveSegmentToDelete(uint64_t segId);
  struct SegmentDeletes;
  void prepareDeletes(SegmentDeletes& target);
  uint64_t applyDeletes(const SegmentDeletes& target);
  bool finishMergeTail(MergeMessage& msg, bool allowSyntheticCommit, bool chainNextMerge = true);
  bool mergeSegmentsBody(MergeMessage& msg);

public:
  /// THIS SECTION ONLY FOR TEST CODE!


  /// Only for test code... there is no concurrency control, etc.
  void mergeSegments();

  // Called from tests only to remove all data.
  // This is difficult to get right though... we should really add the ability to empty the index through
  // the API and then use that (prob through the merge code since it's the only place segments are removed)
  void testDeleteAllData();

  // Cheap test-only snapshot of committed and buffered index state.
  bool testIsEmpty();

  // Waits for queued graph work, including releasing retired segments.
  void testDrain() { updateGraph->wait_for_all(); }

  // Test hook for the rebuild-without-reindex path: remove an overlay entry
  // from one live segment, leaving the segment data untouched.
  bool testDropSegmentOverlay(std::string_view name, size_t segmentOrd);

  // Test hook for process-local vector activation state.
  bool testActiveVectorOverlayName(std::string_view name);
  // No background overlay build is running or waiting for its publication.
  bool testOverlayBuildsIdle();
  bool testOverlayBuildsRunning();
  void testReseedActiveVectorOverlayNamesFromManifest();
  bool testMergeRunning();
  std::optional<MergeFailureInfo> testLastMergeFailure();

  // Coherent writer-visible and committed state for operational introspection.
  Stats stats(bool includeSegments, bool includeFiles = true);
};


}
