// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <set>
#include "luxir/util/Metrics.h"

#include <algorithm>
#include <atomic>
#include <deque>
#include <functional>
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
#include "luxir/index/IndexSortEligibility.h"
#include "luxir/util/ApiError.h"
#include "luxir/index/MergeCostModel.h"
#include "luxir/index/MergePolicy.h"
#include "luxir/index/MergePolicyRegistry.h"
#include "luxir/index/LogMergePolicy.h"
#include "luxir/store/Directory.h"
#include "luxir/store/Manifest.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/ReaderManager.h"
#include "luxir/server/LuxirError.h"
#include "luxir/util/DeadlineScheduler.h"
#include "luxir/util/TimedMutex.h"
#include "IdGenerator.h"
#include "Inverter.h"
#include "SourceMerge.h"
#include "StoredDictionaryRegistry.h"
#include "UpdateMessage.h"
#include "VectorIndexBuilder.h"


namespace luxir {

class MergeOrder;
class MergeReservations;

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
    // A live docs generation as the writer recorded it: its live count and its
    // file's size, so opening the file makes no size request.
    struct LiveRecord {
      uint64_t gen;
      int32_t numLive;
      uint64_t size;
    };

    uint64_t segId;
    uint64_t creatorEpoch;
    uint64_t initialLiveGen = 0;
    uint64_t initialLiveEpoch;
    int32_t maxDoc;            // one-past-highest-doc (doesn't count deletes)
    int32_t liveDocs = 0;      // number of live documents in latest liveGen.
    int32_t mergeRows;         // largest physical row space, for merge sizing
    uint64_t liveGen = 0;  // the latest version of the deletes that this segment contains, or 0 if no deletes.
    uint64_t lastLiveAttempt = 0; // The high-water mark even if no bitmap was installed.
    uint64_t sourceGen = 0;  // generation of the segment's source map, or 0 if its documents keep no source.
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
    // threads fill it without a lock (IndexWriter::cacheSegmentCore).
    std::atomic<std::shared_ptr<SegmentCore>> sharedSegmentCore = nullptr;

    // Null until known; once populated, the physical dictionary's bounds never change.
    std::atomic<std::shared_ptr<const IdRange>> idRange = nullptr;
    std::atomic<uint64_t> idDictionaryBlocks = UINT64_MAX;

    // Oldest input schema binding; merging does not backfill fields.
    SchemaBinding schema;

    // The index sort the segment's docs are in (SegmentInfo.index_sort); null
    // when they are in no recorded order. Set before the segment is registered.
    IndexSortPtr sort;
    // This SegInfo owns one immutable physical segment. Only the serial merge worker
    // reads or replaces its cached classification while the segment is pinned.
    struct SortInspection {
      uint64_t liveGen;
      IndexSortPtr keys;
      IndexSortEligibility result;
    };
    std::optional<SortInspection> sortInspection;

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
    // The files in `baseFiles` that are not under this segment's name prefix:
    // files held by reference (today the source files, "v<seq>.<epoch>"), which a
    // merge output inherits from its inputs instead of copying. Their lifetime
    // follows the segments listing them, not a name: a committed one is retired
    // when no segment of the next snapshot lists it (the commit's set
    // difference), and one a never-committed segment held is retired when that
    // segment dies without passing it on (unreferencedSharedFilesLocked). Set
    // when the segment is flushed, loaded or merged; after that only a
    // source-only patch adds to it (patchedSourceFiles), under indexMutex.
    std::vector<FileDescriptor> sharedFiles;

    // What source-only patches (IndexWriter::writeSourcePatches) changed after
    // the segment was registered, which baseFiles, being immutable, does not
    // show: the map that replaces the one in baseFiles and the source files
    // holding the patched records. Written by the commit thread under
    // indexMutex, never for a segment a merge is reading; listed in the
    // manifest with baseFiles (segmentFiles()), where a reopen finds them.
    std::optional<FileDescriptor> patchedSourceMap;
    std::vector<FileDescriptor> patchedSourceFiles;
    bool sourceVersions = false;  // the source map records patched versions (SourceMap::versions)
    // Maps a later patch replaced and patch files no map names any more,
    // retired once no snapshot or segment lists them
    // (collectObsoleteSourceFilesLocked). indexMutex.
    std::vector<std::string> obsoleteSourceFiles;

    // Segment-local aux overlays recorded in SegmentInfo.overlays.  Vector
    // ANN entries are carried by segment liveness; coreGen does not
    // participate.
    std::vector<AuxInfo> auxOverlays;
    uint64_t nextOverlayGen = 0; // high-water mark survives separately published drops

    uint64_t allocateLiveGeneration() {
      auto last = std::max(liveGen, lastLiveAttempt);
      if (last == UINT64_MAX) throw FileIOException("live-doc generations exhausted");
      lastLiveAttempt = last + 1;
      return lastLiveAttempt;
    }

    uint64_t liveEpochFor(uint64_t gen, uint64_t writerEpoch) const { return gen == initialLiveGen ? initialLiveEpoch : writerEpoch; }

    // The latest generation's record. Read under indexMutex, or on the thread
    // that applies this segment's deletes.
    LiveRecord liveRecord() const {
      assert(liveGen == 0 || (liveFile && liveFile->size > 0));
      return {liveGen, liveDocs, liveGen > 0 ? liveFile->size : 0};
    }

    SegInfo(uint64_t segId, uint64_t creatorEpoch, int nDocs)
      : segId(segId), creatorEpoch(creatorEpoch), initialLiveEpoch(creatorEpoch),
        maxDoc(nDocs), liveDocs(nDocs), mergeRows(nDocs) {}

    // The data files a merge rewrites: the base files, not the live docs file
    // and not the shared files (sources), which a merge references rather
    // than copies.
    uint64_t mergeBytes() const {
      uint64_t bytes = 0;
      for (const auto& file : baseFiles) {
        if (!std::ranges::contains(sharedFiles, file.name, &FileDescriptor::name)) bytes += file.size;
      }
      return bytes;
    }
    // The live share of mergeBytes: what a merge copies.
    uint64_t liveMergeBytes() const {
      return maxDoc > 0 ? (uint64_t)((double)mergeBytes() * liveDocs / maxDoc) : 0;
    }

    // Forced selection estimates child survival from the live root fraction.
    int64_t estimatedLiveMergeRows() const {
      if (mergeRows == maxDoc) return liveDocs;
      return (int64_t)mergeRows * liveDocs / maxDoc;
    }

    // The segment's files as the manifest lists them, the live docs file
    // excepted: baseFiles with the patched source map and files.
    std::vector<FileDescriptor> segmentFiles() const;

    // Friendly name for logs that matches the segment filenames.
    std::string name() const {
      return "s" + Postings::segmentKey(segId, creatorEpoch);
    }
  };


inline std::string format_as(const SegInfo& seg) {
  return fmt::format("(seg={} max={} live={} lgen={} merging={} mlgen={} mto={} ctime={} minV={} maxV={} sgen={} pdel={})", seg.name(), seg.maxDoc, seg.liveDocs, seg.liveGen, seg.merging,
                     seg.mergedLiveGen, seg.mergedIntoSegId, seg.lastCommitTime, seg.minVersion, seg.maxVersion, seg.schema.generation(), seg.personalDeletes.size());
}



// What a handled update leaves for IndexWriter's in-order stage.
struct HandledUpdate {
  uint64_t ordinal = 0;
  uint64_t version = 0;
  // Null once the message has completed; it must not be touched again.
  UpdateMessage* message = nullptr;
};

/// The IndexWriter is a level above Inverter & PostingsWriter that coordinates
/// indexing activity for a single index / directory.
class MergeStage;
class MergeStagePool;

class IndexWriter {
  // Set once when closing, never cleared.
  std::atomic<bool> closed = false;
  std::atomic<bool> failed = false;
  std::atomic<bool> refusingUpdates = false;  // stopAdmission
  std::atomic<bool> supersededFailure = false;  // failed because another writer took over
  std::shared_ptr<const std::string> failureReason; // immutable once failed is published
  std::mutex closeMutex;
  std::mutex publicationMutex; // held only while constructing and publishing a manifest
  // Timed: stats report its hold and wait distributions (TimedMutex).
  TimedMutex indexMutex;
  std::vector<std::string> manifestNames;
  std::vector<std::string> pendingRetirement; // publicationMutex
  uint64_t completedUpdateVersion = 0; // indexMutex
  IncarnationState writerState;
  uint64_t writerEpoch = 0;
  uint64_t nextManifestGen = 0;
  std::string incarnation;

public:

  std::function<void()> onSuperseded; // Diagnostic only; failures cannot mask the fencing error.
  // Checked when an update request (UpdateMessage::fromRequest) is admitted,
  // before its sequence numbers are assigned: a throw refuses the whole
  // request with the exception's error, nothing of it applied. Set by the
  // collection that opens this writer, before any update (the update gate,
  // PluginNodeState::checkUpdate). It runs on the serial admission node, and
  // for a client schema change under the publication mutex: it must be cheap
  // and must not block.
  std::function<void()> admissionCheck;
  // The node's and the collection's counters; set by the collection that opens
  // this writer.
  std::shared_ptr<Metrics> metrics = Metrics::detached();
  std::shared_ptr<CollectionMetrics> collectionMetrics = CollectionMetrics::detached();
  // The collection's label in log lines; set by the collection that opens this writer.
  std::string logName = "-";
  struct MergeFailureInfo {
    std::vector<uint64_t> sourceSegIds;
    uint64_t outputSegId = 0;
    std::string phase;
    std::string exceptionType;
    std::string message;
    // The failure's own classification when it had one (an ApiError), so a
    // client-requested merge reports it rather than an internal error.
    bool outputPublished = false;
  };

  using AuxStats = ReaderManager::AuxStats;
  struct SegmentStats : ReaderManager::SegmentStats {
    int32_t mergeLevel = 0;
    bool merging = false;
    bool terminal = false;  // over half of a merge cap (MergeLimits::terminal)
  };
  struct DeletePassStats {
    uint64_t deletePassCount = 0, deletePassNanos = 0, deletePassMaxNanos = 0;
    uint64_t deletePassRetiredBytes = 0; // removed from pending; merges may still own them
    // Selected facts; new facts are the selected pending owners, excluding carry-only replay.
    uint64_t deletePassFacts = 0, deletePassNewFacts = 0;
    // Clipped facts summed over segments, in total and for the largest pass.
    uint64_t deletePassProbes = 0, deletePassMaxProbes = 0;
  };
  // Delete ids offered to segments by commits and delete passes. Each target
  // segment counts each id once, so offered = clipped + unindexed + filtered
  // + probed.
  struct DeleteLookupStats {
    uint64_t segments = 0;   // segments offered ids
    uint64_t offered = 0;
    uint64_t clipped = 0;    // outside the segment's id range
    uint64_t unindexed = 0;  // the segment has no id field
    uint64_t filtered = 0;   // proved absent by the id filter, or inert
    uint64_t probed = 0;     // looked up in the id dictionary
    uint64_t found = 0;      // of those, present in the dictionary
    DeleteLookupStats& operator+=(const DeleteLookupStats& o) {
      segments += o.segments;
      offered += o.offered;
      clipped += o.clipped;
      unindexed += o.unindexed;
      filtered += o.filtered;
      probed += o.probed;
      found += o.found;
      return *this;
    }
  };
  // Where published commits spent their time, summed over commits. queued
  // runs from admission to the start of the commit body; prepare is segment
  // composition and sync dependencies; overlays builds aux indexes and segment
  // overlays; publish writes the manifest; cleanup retires replaced segments.
  struct CommitPhaseStats {
    uint64_t commits = 0;
    uint64_t queuedNanos = 0, deletesNanos = 0, prepareNanos = 0, overlaysNanos = 0;
    uint64_t syncNanos = 0, publishNanos = 0, cleanupNanos = 0;
    uint64_t maxNanos = 0;  // the longest commit, admission to cleanup
    uint64_t syncedFiles = 0;
  };
  struct Stats : ReaderManager::SnapshotStats<SegmentStats>, DeletePassStats {
    uint64_t activeMerges = 0;
    uint64_t vectorOverlayBuilds = 0; // a commit asked to build vector overlays is running, through publication
    uint64_t flushing = 0, idle = 0, indexing = 0;
    uint64_t retainedDeleteBytes = 0;
    uint64_t completedUpdateVersion = 0;
    // updateVersion is the highest version accepted; every update at or below
    // durableUpdateVersion that succeeded is in a commit published through the
    // directory. A writer that opens claims a new writerEpoch and skips
    // updateVersion ahead (openingVersion).
    uint64_t writerEpoch = 0;
    uint64_t durableUpdateVersion = 0;
    uint64_t openingVersion = 0;  // the writer assigned only versions above it
    uint64_t minInverterDocVersion = UINT64_MAX;
    uint64_t frontierHeldDeleteBytes = 0;
    uint64_t pendingRetirableDeleteBytes = 0, pendingHeldDeleteBytes = 0, mergeCarryDeleteBytes = 0;
    // liveDocs files written by commits, passes, merges and flushes.
    uint64_t liveDocsBytesWritten = 0;
    uint64_t pinningInverterFlushes = 0, deleteOnlyKneeFlushes = 0;
    uint64_t deleteOnlyFlushCap = 0;
    uint64_t reclaimMerges = 0;
    uint64_t heldUpdateBatches = 0, heldUpdateBatchesTotal = 0, heldUpdateLongestWaitMicros = 0;
    TimedMutex::Counts indexLock;
    CommitPhaseStats commitPhases;
    DeleteLookupStats deleteLookups;
    // Segment cores the writer opened, rather than reused from its slots or
    // the published reader; and those opened while indexMutex was held.
    uint64_t segmentOpens = 0, lockedSegmentOpens = 0, lockedSegmentOpenNanos = 0;
  };


  Directory& dir;
  const std::chrono::milliseconds uploadAge; // Zero for backends without streaming uploads.
  const std::shared_ptr<MergeStagePool> mergeStagePool; // Shared by the node's direct writers.
  std::stop_source mergeStageStop; // Has no stop state when staging is disabled.
  std::unique_ptr<IndexRamBudget> privateIndexRamBudget;
  IndexRamBudget* indexRamBudget;
  StoredDictionaryRegistry storedDictionaries;

  // the last segId generated. Atomic since we don't grab any lock in the merge code to generate a new segment id.
  std::atomic_uint64_t lastSegId;
  std::atomic_uint64_t nextSourceSeq{0};  // sequence number of the next source file ("v<seq>.<epoch>")

  CommitSnapshotRegistry& snapshots;
  CommitId openingCommit; // Captured before this writer becomes externally visible.
  std::atomic<std::shared_ptr<const CommitSnapshot>> lastSnapshot;

  // Counted policy opportunities and physical force merges. The policy message
  // keeps its hold through successor selection. Protected by indexMutex.
  int32_t outstandingMerges = 0;
  // Only an off-lock singleton probe needs to notice intervening changes to
  // the ordinary policy's inputs. Ordinary selection and marking share a lock.
  uint64_t policyInputsGeneration = 0;
  bool sortWaitingForInverters = false; // a sort pass or idle merge waits for the inverters to drain
  // Under indexMutex. An idle swap can add debt while an earlier layout is publishing.
  // A singleton swap can replace precisely this committed source generation.
  struct IdleReplacement { uint64_t source, coveredGen, output, outputGen; };
  std::vector<IdleReplacement> idleReplacements;
  uint64_t ordinaryLayoutDue = 0; // Latest ordinary swap still owed a covering data commit.
  bool layoutPublishing = false;
  bool idleLayoutDue = false; // New swap or failed publication. A deferred generation waits for a data commit.
  // The node's --indexing.merge-factor, the default for the schema's merge
  // policy (MergePolicyContext::nodeMergeFactor). Protected by indexMutex.
  int32_t mergeFactor = LogMergePolicy::DEFAULT_MERGE_FACTOR;
  MergeLimitDefaults mergeLimitDefaults;  // protected by indexMutex
  bool automaticMerges = true;            // protected by indexMutex

  // Tracks current segments in the index.  Keyed by uint64_t segId.
  // There needs to be higher level protection for transactions like replacing N segments with a new merged segment.
  // protected by indexMutex
  using SegMap = boost::unordered_flat_map<uint64_t, std::unique_ptr<SegInfo>>;
  SegMap segInfos;
  // Policy selections that stalled, keyed by sorted (segId, liveGen) pairs.
  // Protected by indexMutex.
  using MergeSourceSet = std::vector<std::pair<uint64_t, uint64_t>>;
  struct ScratchBackoff {
    // Disk-full episodes can recover with time. A fixed posting workspace
    // can change only with its source set, typed order or configured budget.
    std::optional<uint64_t> policyGeneration;
    DeadlineScheduler::Clock::time_point retry;
    int64_t requiredLimit = 0;
    std::exception_ptr truncation; // First premature EOF on these physical inputs and typed keys.
  };
  struct StalledMerge {
    MergeSourceSet sources;
    bool proposal; // admission could not select a usable source set
    IndexSortPtr order; // an order violation expires on an effective sort change
    std::optional<ScratchBackoff> scratch{};
    // Only this admitted set reached the minimum source count for the proposal.
    MergeSourceSet votedProposal{};
    std::weak_ptr<const Schema> voteSchema{};
    MergeLimits voteLimits{};
    int64_t voteWorkingSetLimit = 0;
  };
  std::vector<StalledMerge> stalledMerges;
  // An automatic merge that ran out of object store retries holds every automatic merge on this
  // writer until storeRetryDue. Selection then starts again from the current inputs. indexMutex.
  DeadlineScheduler::Clock::time_point storeRetryDue = DeadlineScheduler::Clock::time_point::min();
  std::chrono::milliseconds storeRetryDelay = std::chrono::milliseconds(0); // The last hold. Zero after an automatic swap.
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
  using Inverters = boost::unordered_flat_map<Inverter*, std::unique_ptr<Inverter>>;
  Inverters idleInverters;
  Inverters busyInverters;
  Inverters flushingInverters;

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
  // How far each open since the manifest advances the update versions past it
  // (see the constructor and IncarnationState::Value::opens).
  static constexpr uint64_t VERSION_CLAIM_GAP = (uint64_t)1 << 32;
  uint64_t openingVersion = 0;  // updateNumber when the writer opened

  // Ids for documents indexed without one in an id_mode GENERATE collection.
  // Seeded from the writer epoch and the last commit's id_clock_ms.
  IdGenerator idGenerator;

  // Next session-local tag for updateSequencerNode.
  uint64_t updateOrdinal = 0;
  // Updates updateFinishNode has retired. A handled message with a later
  // ordinal would wait in the sequencer behind one still being handled.
  std::atomic<uint64_t> finishedUpdates = 0;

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

  // What a durable manifest candidate needs to become this writer's published
  // state once STATE names it (installPublication, then retirePublication).
  struct CandidatePublication {
    std::shared_ptr<const CommitSnapshot> snapshot;
    std::shared_ptr<const CommitSnapshot> previous;
    std::optional<StoredDictionaryRegistry::SchemaState> dictionarySlots;
    std::vector<uint64_t> segmentIds;
    std::vector<AuxInfo> auxIndexes;
    std::vector<PublishedOverlay> overlays;
    boost::unordered_flat_set<std::string> retainedFiles;
    std::string tip;
    bool versionsCovered = false;  // for IncarnationState::advance
    std::string reason;  // why its STATE swap is unresolved
  };
  // A candidate whose STATE swap gave up with the outcome unknown
  // (IncarnationState::outcomeUnknown): STATE may name it or its predecessor,
  // and a request still in flight may install it later. Until a resumed swap
  // settles it, no other manifest is published (publish() refuses) and no
  // file is retired (tryDeleteSegments waits), so both candidates stay
  // complete; the writer keeps indexing and serving its last published
  // snapshot. publicationMutex.
  std::optional<CandidatePublication> unresolvedPublication;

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

  // Registered atomically with flushed segments and snapshotted with them.
  // A batch survives until a covering commit or a delete pass retires it.
  // Merge catch-up can hold additional references. Protected by indexMutex.
  MultiDeletesData pendingDeletes;
  // Set when a registered segment gains carried personalDeletes; the pass
  // scan that finds none clears it. indexMutex.
  bool carriedDeletes = false;
  uint64_t durableUpdateVersion = 0;
  // Every update at or below this version that succeeded is in a published
  // commit (Stats::durableUpdateVersion). Unlike durableUpdateVersion, the
  // manifest's high-water mark, it never passes an update a commit left out.
  // indexMutex.
  uint64_t durableThroughVersion = 0;
  // Version of the newest admitted message that can carry data (any but a
  // publishOnly commit). Written by the serial entry node.
  std::atomic<uint64_t> lastDataVersion = 0;
  // Newest batch retired from pending. A pass retires without publishing, so
  // the next manifest must cover it. indexMutex.
  uint64_t preparedDeleteVersion = 0;
  // Smallest minDocVersion over busy, idle and flushing inverters: lowered at
  // release, recomputed when the inverter holding it leaves. indexMutex.
  uint64_t minInverterDocVersion = UINT64_MAX;
  // Update versions of messages whose patches are not yet indexed and
  // published. Each holds delete packets newer than it from retiring: its
  // commit indexes the patched documents under its own version, and a newer
  // overwrite or delete of that id must still reach them. indexMutex.
  std::multiset<uint64_t> pinnedPatchVersions;
  uint64_t patchPinFloorLocked() const {
    return pinnedPatchVersions.empty() ? UINT64_MAX : *pinnedPatchVersions.begin();
  }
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
  std::optional<DeadlineScheduler::Clock::time_point> deletePassRetryDue; // indexMutex
  DeadlineScheduler::Slot deletePassRetrySlot{[this] { postDeadlineWake(WriterWake::DELETE_RETRY, deletePassRetrySlot); }};
  // Every pending batch at or below this has left pressure as retirable: one
  // registering at or below it is marked then, and markRetirableLocked marks
  // the rest as the frontier, which never falls, passes them. indexMutex.
  uint64_t retirableThrough = 0;
  uint64_t pinningInverterFlushes = 0, deleteOnlyKneeFlushes = 0; // indexMutex
  DeletePassStats deletePassStats; // counters only, protected by indexMutex
  CommitPhaseStats commitPhaseStats; // protected by indexMutex
  DeleteLookupStats deleteLookupStats; // protected by indexMutex
  std::atomic<uint64_t> liveDocsBytesWritten = 0;
  std::atomic<uint64_t> segmentOpens = 0, lockedSegmentOpens = 0, lockedSegmentOpenNanos = 0;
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
    // An earlier application of the same commit: a packet it applied to one
    // of its segments is not applied to that segment again.
    const DeleteApplication* after = nullptr;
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

  // Deferred-commit (commit_within_ms) state, guarded by autoCommitMutex; see
  // deferCommitWithin.  Registration happens on the serial graph entry node
  // (startUpdateBody), so it is exactly ordered against the commits that
  // satisfy it; the scheduler callback and auto-commit completion run on other
  // threads.  The slot may fire spuriously (stale arm after an explicit commit
  // cleared pending); the callback re-checks state and no-ops or re-arms.
  std::mutex autoCommitMutex;
  // The pending group: registered since the timer last fired.
  DeadlineScheduler::Clock::time_point autoCommitDeadline{};  // earliest window
  bool autoCommitPending = false;
  uint64_t autoCommitMaxVersion = 0;  // highest updateVersion registered
  // The fired group: the highest updateVersion the in-flight auto-commit was
  // fired for, until a publication covers it (0: none).  Left at completion,
  // the commit failed and the group rejoins pending.
  uint64_t autoCommitFiredVersion = 0;
  // After a failed auto-commit, none fires before this, whatever the windows
  // pending; a data publication lifts it for windows registered later.
  DeadlineScheduler::Clock::time_point autoCommitRetryAt{};
  bool autoCommitInFlight = false;  // auto-commit submitted, not yet done(); the
                                    // slot is not re-armed until it completes, so
                                    // auto-commits never stack behind a slow commit
  DeadlineScheduler::Slot autoCommitSlot{[this] { autoCommitTimerFired(); }};
  // Sort passes wait for ingest to go quiet: the time of the last flush
  // (the writer's open counts as one, so a reopened collection gets the same
  // quiet time before its first pass), and the timer that asks for a pass
  // once sortPassIdleMs have gone by since. Protected by indexMutex.
  DeadlineScheduler::Clock::time_point lastFlush = DeadlineScheduler::Clock::now();
  // When the last idle merge was selected: the next waits out another
  // MergeLimits::idleMergeAfterMs, so a quiet period admits at most one
  // merge of up to one cap's worth of bytes. Protected by indexMutex.
  DeadlineScheduler::Clock::time_point lastIdleMerge{};
  DeadlineScheduler::Clock::time_point lastIngest{};
  DeadlineScheduler::Clock::time_point automaticFlushRetry{}; // Under indexMutex, shared by the automatic flush paths.
  DeadlineScheduler::Slot completionReclaimSlot{[this] { postDeadlineWake(WriterWake::PRESSURE, completionReclaimSlot); }};
  DeadlineScheduler::Slot sortPassSlot{[this] { postDeadlineWake(WriterWake::SORT, sortPassSlot); }};

  // TBB flow graph nodes for processing updates.
  using UpdateMessageFunc = tbb::flow::function_node<UpdateMessage*, HandledUpdate>;
  using UpdateFinishFunc = tbb::flow::multifunction_node<HandledUpdate, std::tuple<UpdateMessage*>>;
  using UpdateMessageMultiFunc = tbb::flow::multifunction_node<UpdateMessage*, std::tuple<UpdateMessage*>>;
  // use a multfunction node when there is no downstream consumer (i.e. the output is dropped or can be dropped)
  // using a normal function node would cause buffering.

  // The graph outlives whatever task first uses it (a collection is built
  // inside a shared lazy build's short-lived group), so its cancellation
  // context must not bind to that task's context as a parent.
  tbb::task_group_context updateContext{tbb::task_group_context::isolated};
  // A flow graph runs its tasks in the arena it is constructed in, so the ctor
  // emplaces it inside the writer's arena.
  std::optional<tbb::flow::graph> updateGraph;
  std::unique_ptr<UpdateMessageMultiFunc> startUpdateNode;
  std::unique_ptr<UpdateMessageFunc> processUpdateNode;
  std::unique_ptr<tbb::flow::sequencer_node<HandledUpdate>> updateSequencerNode;
  std::unique_ptr<UpdateFinishFunc> updateFinishNode;

  // Graph node priorities (higher runs first; update batches stay at
  // tbb::flow::no_priority).  See the node construction in the ctor.
  static constexpr tbb::flow::node_priority_t MERGE_PRIORITY = 1;
  static constexpr tbb::flow::node_priority_t FLUSH_PRIORITY = 2;

  using InverterMultiFunc = tbb::flow::multifunction_node<Inverter*, std::tuple<UpdateMessage*>>;
  std::unique_ptr<InverterMultiFunc> segmentFlushNode;

  using ContinueMultiFunc =
      tbb::flow::multifunction_node<tbb::flow::continue_msg, std::tuple<void*>>;
  enum class WriterWake { PRESSURE, SORT, DELETE_RETRY };
  using WakeNode = tbb::flow::multifunction_node<WriterWake, std::tuple<tbb::flow::continue_msg>>;
  std::unique_ptr<WakeNode> wakeNode;
  using OrphanSweepNode = tbb::flow::function_node<tbb::flow::continue_msg>;
  std::unique_ptr<OrphanSweepNode> orphanSweepNode;  // only when the open left the sweep to it
  std::atomic<bool> pressureCheckQueued = false;
  IndexRamBudget::PressureRegistration pressureRegistration;
  IndexRamBudget::MergeDemandRegistration parkedPlans;
  MergeSourceSet parkedSources;
  IndexSortPtr parkedOrder;

  // Update batches held back from the graph while the indexing budget is
  // over its cap with flushes draining (IndexRamBudget::admissionHeld), in
  // submission order.  Once one is held, every later message (commits too)
  // queues behind it, so a commit still covers the updates submitted before
  // it.  Messages wait here as data; no thread blocks on the budget.
  std::mutex admissionMutex;
  std::deque<UpdateMessage*> heldUpdates;  // admissionMutex
  std::atomic<size_t> heldUpdateCount = 0;
  uint64_t heldUpdateTotal = 0;  // admissionMutex
  uint64_t heldUpdateMaxWaitMicros = 0;  // admissionMutex; of released messages
  std::atomic<bool> admissionQueued = false;
  std::unique_ptr<ContinueMultiFunc> admissionNode;
  IndexRamBudget::PressureRegistration capacityRegistration;

  // Drops retired segments' readers.  That unmaps their files, which for a
  // large merge's sources can take most of a second (on tmpfs the unmap frees
  // the unlinked files' pages), so it stays off the commit that retired them.
  std::unique_ptr<ContinueMultiFunc> segmentReleaseNode;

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
                       int mergeFactor = LogMergePolicy::DEFAULT_MERGE_FACTOR, std::string initialIncarnation = {},
                       oneapi::tbb::task_arena* arena = nullptr, std::optional<WriterOpen> opened = {},
                       std::shared_ptr<MergeStagePool> stagePool = {});
  ~IndexWriter();
  void close();

  // Sets the node default merge factor (as --indexing.merge-factor does);
  // the next merge decision uses it unless the schema's merge_policy sets
  // its own. Tests use it to force or hold off merges.
  void setMergeFactor(int32_t factor);
  // Sets the node default merge size caps (--indexing.merge-max-*); a schema's
  // merge_policy fields win. For a writer still being opened: the next merge
  // decision uses them, but none is requested here.
  void setMergeLimitDefaults(const MergeLimitDefaults& defaults);
  // Off, only force merges run. For benchmarks, whose segments must not
  // change while they are measured.
  void setAutomaticMerges(bool enabled);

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
  // VectorIndexBuilder::rabitqBlocks of every overlay this writer builds.
  std::optional<bool> rabitqBlocks;
  // Delete ids per application task within one segment.
  size_t deleteApplyChunkEntries = 64 * 1024;
  // Small indexes still batch delete-only buffers: per-id cost was about 2x the
  // knee at 100K ids and 4.9x at 10K.
  uint64_t deleteOnlyFlushFloor = 64 * 1024;

  // Intra-request parallelism (ProtoUpdateMessage::handle): an update message
  // that is not all_or_none and has at least 2x parallelUpdateChunkDocs docs is
  // split into chunks of at least that many docs, each indexed into its own
  // inverter in parallel, so a client that sends one large request at a time is
  // not held to one core.  The chunk count is capped by parallelUpdateMaxChunks
  // and by the task arena width shared among the messages being handled at once
  // (updatesInHandle), so concurrent clients do not multiply busy inverters.
  // Every chunk is a separate inverter and so a separate segment at flush; past
  // ~8 chunks the single-request gain flattens (the request parse is serial)
  // while CPU spent on idle workers and merges keeps growing (measured on 1.3KB
  // text docs).  Servers set both from LuxirConfig (250 docs, 8 chunks); a
  // directly constructed writer keeps each message in one inverter, as 0
  // disables splitting.
  size_t parallelUpdateChunkDocs = 0;
  int32_t parallelUpdateMaxChunks = 8;
  std::atomic<int32_t> updatesInHandle = 0;

  // Minimum memSize() for an idle inverter to be flushed under global RAM budget
  // pressure (releaseInverter). Shedding smaller inverters spams tiny segments
  // without meaningful RAM relief, e.g. when merge reservations hold the budget.
  size_t pressureFlushFloorBytes = 4 * 1024 * 1024;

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
  // A natural merge admits sources only while its most expensive field's
  // estimated working set (SegmentMerger::estimateFieldCost) stays within
  // this; 0 uses the whole indexing RAM budget, and an uncapped budget leaves
  // it unlimited. A client force merge is warned about, not trimmed.
  int64_t maxMergeWorkingSetBytes = 0;
  // Free space on the data disk below which requests adding documents are
  // refused (0 = no floor).
  uint64_t minFreeDiskBytes = 0;
  // Replay merges whose term ord maps reach this many bytes write them to
  // node-local scratch files (ScratchFile) and map them, rather than holding
  // every source's map on the heap. Debug builds spill every replay merge.
#ifdef NDEBUG
  int64_t ordMapSpillMinBytes = MergeCostModel::ORD_MAP_SPILL_MIN_BYTES;
#else
  int64_t ordMapSpillMinBytes = 1;
#endif

  // Submit an update to the IndexWriter.
  // This is the primary entry point for indexing documents.
  // A closed writer is not rejected here but in startUpdateNode, which is inside the
  // graph and hence ordered against close()'s drain; the message completes with an error.
  // Transports bound what they submit with the node's UpdateAdmission
  // (server/UpdateAdmission.h).
  // A batch that adds documents while the indexing RAM budget is over its cap
  // with flushes draining is held (see heldUpdates) and enters the graph when
  // capacity is released: the caller sees backpressure as a slower reply
  // instead of the node buffering without bound.
  bool submitUpdate(UpdateMessage* msg);

  // Update batches currently held back by the indexing RAM budget.
  size_t heldUpdateBatches() const { return heldUpdateCount.load(std::memory_order_relaxed); }

  // From now on every update request (UpdateMessage::fromRequest) and client
  // schema change is refused (ReadOnlyError), ordered against this writer's
  // commits: a request is either sequenced before a commit submitted after
  // this call, and so is in it, or refused whole. Internal commits and merges
  // go on. For a caller that is about to commit and close the writer.
  void stopAdmission() noexcept { refusingUpdates.store(true, std::memory_order_release); }
  // Undoes stopAdmission (the final commit failed and the writer stays).
  void resumeAdmission() noexcept { refusingUpdates.store(false, std::memory_order_release); }
  bool admissionStopped() const noexcept { return refusingUpdates.load(std::memory_order_acquire); }
  // What admission checks for an update request: admissionCheck (the
  // update gate), then stopAdmission. An NDJSON stream, which holds its
  // writer, also calls it before submitting each batch.
  void checkAdmission() const {
    if (admissionCheck) admissionCheck();
    if (admissionStopped()) throw ReadOnlyError("collection no longer accepts updates on this node");
  }
  // The writer failed because another writer took over its incarnation: its
  // commit's publication found itself superseded, or the shared store's
  // refresh found the collection bound to another writer.
  bool wasSuperseded() const { return supersededFailure.load(std::memory_order_acquire); }

  std::shared_ptr<const std::string> getFailureReason() const {
    return failed.load(std::memory_order_acquire) ? failureReason : nullptr;
  }

  // Why the last commit's STATE swap is still unresolved (see
  // unresolvedPublication), or empty. Commits fail until it resolves.
  std::string unresolvedPublicationReason() {
    std::lock_guard lock(publicationMutex);
    return unresolvedPublication ? unresolvedPublication->reason : std::string();
  }

  // An external check found a committed file damaged (Collection::fail): no
  // further update, flush, merge or commit may read those bytes or publish
  // over them. Admission, commit and publication all consult `failed`; a
  // publication in flight completes first, and the registry closes.
  // `superseded`: another writer took over (wasSuperseded).
  void fail(std::string reason, bool superseded = false);

  // Advisory, for callers that would rather give up than submit (a streaming update
  // holding a cached writer).  Closing is terminal, so false may be stale but true
  // is final; the rejection that matters happens in the graph.
  bool isClosed() const {
    return closed.load(std::memory_order_relaxed) || failed.load(std::memory_order_acquire);
  }

  // Obtains an inverter for writing documents and sets its updateVersion.
  // Messages supply their admission pin. Without a pin, use the current schema.
  Inverter& obtainInverter(uint64_t updateVersion = 0, std::shared_ptr<Schema> pinned = {});

  // Publish over the last physical snapshot without waiting for commit preparation.
  const CommitId& initialCommit() const { return openingCommit; }
  void setSchema(std::shared_ptr<Schema> schema);
  // A schema change asked for by a client (`request`) is checked like an
  // update at admission (checkAdmission), under the publication mutex: the
  // update gate or stopAdmission refuses it whole, ordered against the
  // commits, so none is published once updates are refused.
  std::shared_ptr<const CommitSnapshot> updateSchema(std::function<std::shared_ptr<Schema>(const Schema*)> change,
                                                     bool request = false);
  std::shared_ptr<Schema> getSchema() const { return lastSnapshot.load()->schema; }

  // Releases an inverter back to the pool. The caller must not touch it again,
  // except with flushHere (flush must be true), where the caller flushes it
  // with segmentFlushBody instead of the flush node. Returns false when the
  // inverter is already destroyed: the writer failed, or its flush could not
  // be queued.
  bool releaseInverter(Inverter& inverter, bool flush=false, bool flushHere=false);

  // Asynchronous commit that calls the callback when the commit is finished.  This should be preferred over blocking.
  void commit(std::function <void()>&& callback, UpdateMessage::CommitType commitType=UpdateMessage::COMMIT);

  // Synchronous commit.  This will effectively block but enter work-stealing mode if there is other work to do.
  // If one is not careful, this work-stealing can result in deadlocks.  Consider using the async version.
  std::optional<CommitId> commit(UpdateMessage::CommitType commitType=UpdateMessage::COMMIT);

private:
  void requestPressureCheck() noexcept;
  void requestAdmission() noexcept;
  void admitHeldUpdates();
  bool admissionHeldFor(const UpdateMessage& msg) const;
  void pressureCheckBody();
  DeadlineScheduler::Clock::time_point reclaimUploadLocked(Inverter& inverter, DeadlineScheduler::Clock::time_point now);
  void pressureShedIdleLocked();
  enum class IdleFlush { EXPLICIT, AUTOMATIC, PRESSURE };
  bool startIdleFlushLocked(Inverter& inverter, IdleFlush mode);
  // submit false: the caller flushes the inverter itself.
  bool queueFlushLocked(Inverters& source, Inverter& inverter, bool submit = true);

  class ForceMergeMessage final : public MergeMessage {
  public:
    void handle(IndexWriter& iw) override { unused(iw); }
    void done(IndexWriter& iw) override;
  };

  void pinPatches(UpdateMessage& msg);
  void unpinPatches(UpdateMessage& msg);
  // Resolves msg's patches against the application's segments (after its
  // deletes): fills msg.patchOutcomes and msg.patchedDocs.
  void resolvePatches(UpdateMessage& msg, DeleteApplication& app);
  // Moves seg's obsolete source files that neither the published snapshot nor
  // any segment lists into `names`. Call with indexMutex held.
  void collectObsoleteSourceFilesLocked(SegInfo& seg, const boost::unordered_flat_set<std::string_view>& listed,
                                        std::vector<std::string>& names);
  // A patched document that changed only source-only fields: its new record
  // replaces the old one in the segment's source map, without reindexing.
  struct SourceOnlyPatch {
    SegInfo* seg = nullptr;
    int32_t doc = -1;
    std::string recordId;  // the base record's id
    UpdateMessage::PatchedDoc patched;
  };
  // Writes the records of `patches` to one new source file and gives each
  // segment holding one a new map generation, published by msg's commit.
  // A patch it cannot write that way (its segment is being merged, or a write
  // failed) joins msg.patchedDocs to be reindexed instead.
  void writeSourcePatches(UpdateMessage& msg, const Schema& schema, std::vector<SourceOnlyPatch>& patches);
  void speculatePatchesOf(UpdateMessage& msg);  // speculatePatches without its catch
  std::shared_ptr<IndexReader> patchReader();   // the reader it resolves against
  std::mutex sharedPatchReaderMutex;
  std::weak_ptr<IndexReader> sharedPatchReader;  // sharedPatchReaderMutex
  // Indexes msg.patchedDocs under msg's update version into an inverter of
  // their own and flushes it on the calling (commit) thread, registering its
  // segment and overwrite deletes. Throws when indexing or the flush fails.
  void flushPatchedDocs(UpdateMessage& msg);

  class MergeCommitMessage final : public UpdateMessage {
  public:
    MergeMessage* origMessage = nullptr;

    void handle(IndexWriter& iw) override { unused(iw); }
    void done(IndexWriter& iw) override;
  };

  // Deferred-commit (commit_within_ms) machinery; see the state block above.
  void deferCommitWithin(int64_t withinMs, uint64_t updateVersion);
  void deferredCommitPublished(uint64_t highestUpdateVersion);
  void autoCommitTimerFired();
  void autoCommitFinished();

  void checkFreeDisk() const;

  void startUpdateBody(UpdateMessage& msg) {
    // Rejection must come before the sequence numbers are assigned: they must stay
    // dense for the sequencer nodes. Merge continuations belong to already
    // admitted work, including automatic merges whose commits also flush.
    // The update gate first, once: its refusal outranks a closed writer's.
    if (msg.fromRequest && admissionCheck) admissionCheck();
    if (failed.load(std::memory_order_acquire) || (closed.load(std::memory_order_relaxed)
        && dynamic_cast<MergeCommitMessage*>(&msg) == nullptr)) {
      throw IndexWriterClosedError("index writer is closed");
    }
    // This node is serial, so a request admitted here is ordered against every
    // commit: one that arrives after stopAdmission() is refused here instead. A
    // closed writer keeps its own answer.
    if (msg.fromRequest && admissionStopped()) {
      throw ReadOnlyError("collection no longer accepts updates on this node");
    }
    // Before anything is indexed: a flush that runs out of disk can lose
    // updates already acknowledged. Deletes and commits still run.
    if (msg.fromRequest && msg.addsDocuments()) checkFreeDisk();
    msg.schema = lastSnapshot.load()->schema;
    // Sequences must start at 0 for the sequencer nodes.
    msg.updateVersion = updateNumber.fetch_add(1, std::memory_order_relaxed) + 1;
    msg.writerEpoch = writerEpoch;
    if (!msg.publishOnly) lastDataVersion.store(msg.updateVersion, std::memory_order_release);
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

  // Completes a message that has no commit to initiate.
  void completeUpdate(UpdateMessage& msg);

  HandledUpdate processUpdateBody(UpdateMessage& msg) {
    INDEX_DEBUG("processUpdateBody: msg={}", (void*)&msg);
    metrics->complete(metricActivity(MetricStage::UPDATE_WAIT), MetricOutcome::OK, nanosSince(msg.submitted));
    try {
      // Before the message completes, so the delete frontier cannot pass it.
      if (!msg.patches.empty()) pinPatches(msg);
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
    HandledUpdate handled{msg.updateOrdinal, msg.updateVersion, &msg};
    // Commits are initiated in update order, so a commit stays with the
    // sequencer. Any other message owes its caller nothing that depends on
    // earlier updates: rather than make it wait for a slow one, complete it
    // here. A commit sent after this reply has a later version and covers it.
    // One that is next in line completes after the writer records it.
    if ((msg.commit == UpdateMessage::NO_COMMIT || !msg.result.ok()) &&
        msg.updateOrdinal != finishedUpdates.load(std::memory_order_acquire)) {
      handled.message = nullptr;
      completeUpdate(msg);
    }
    return handled;
  }

  void finishUpdateBody(const HandledUpdate& handled) {
    INDEX_DEBUG("finishUpdateBody: msg={}", (void*)handled.message);
    {
      const std::lock_guard lock(indexMutex);
      completedUpdateVersion = handled.version;
      markRetirableLocked();
      requestDeletePassLocked();
    }
    finishedUpdates.store(handled.ordinal + 1, std::memory_order_release);
    if (!handled.message) return;
    auto& msg = *handled.message;
    // A failed request has no effects, including its commit.  Commit numbers are
    // taken in initiateCommit, so skipping it leaves the commit sequencer dense.
    if (msg.commit != UpdateMessage::NO_COMMIT && msg.result.ok()) {
      try {
        initiateCommit(msg);
        return;
      } catch (std::exception& e) {
        LOG_ERROR("finishUpdateBody Exception Caught: msg={} exception={}", (void*)&msg, e.what());
        msg.result.setException(e);
      }
    }
    completeUpdate(msg);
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

  // The policy in force and the collection's merge limits: built from the
  // published schema (its merge_policy and whether it has a vector field), the
  // directory's capabilities and mergeFactor, rebuilt when the policy spec,
  // vector presence or mergeFactor changes. `schema` is the last schema
  // checked, so an unchanged one costs no field scan. Protected by indexMutex.
  struct ActiveMergePolicy {
    std::shared_ptr<const Schema> schema;
    std::shared_ptr<const MergePolicySpec> spec;
    bool vectors = false;
    int32_t nodeMergeFactor = 0;
    MergeLimits limits;
    std::unique_ptr<MergePolicy> policy;
  } activeMergePolicy;
  // Delete-reclaim merges started (Stats::reclaimMerges), and sources of a
  // reclaim merge that failed, which no reclaim selects again. Protected by
  // indexMutex.
  uint64_t reclaimMerges = 0;
  boost::unordered_flat_set<uint64_t> reclaimFailedSegIds;
  // Answers MergeSegmentSummary from the root row space of the segment's core.
  class PolicySegmentSummary;
  // Caller must hold indexMutex. Never throws: a policy that cannot be built
  // from the schema (a plugin's maker failing at reopen) falls back to the
  // default policy.
  MergePolicy& _mergePolicyLocked();
  // The limits of the policy in force (see above). Caller must hold indexMutex.
  const MergeLimits& _mergeLimitsLocked() {
    _mergePolicyLocked();
    return activeMergePolicy.limits;
  }
  struct MergeSource {
    SegInfo* seg;
    std::shared_ptr<SegmentCore> core;
    SegInfo::LiveRecord initial;
    SegInfo::LiveRecord current{};
    uint64_t coveredGen = initial.gen;
  };
  struct PolicyMergeSelection {
    std::vector<MergeSource> segments;
    MergeSourceSet sources;
    bool sortPass = false;  // one segment, rewritten in the schema's index sort order
    bool reclaim = false;   // a delete-reclaim merge (_selectReclaimMergeLocked)
  };
  void admitStage(MergeStage& stage, std::span<const MergeSource> sources);
  // Retry failed physical reads after the current counted opportunity drains.
  struct SelectionFailures {
    struct Probe { uint64_t id; bool timedRetry; };
    std::vector<Probe> probes;
    bool retryAtCutoff = false;
    int64_t capacityDemand = 0, minimumFree = 0;
    MergeSourceSet capacitySources;
    IndexSortPtr capacityOrder;
    std::vector<MergeSourceSet> proposals; // reads that failed before admission
    std::vector<MergeSourceSet> noCompatiblePair; // ordinary proposals only
    std::vector<MergeSourceSet> reads;
    DeadlineScheduler::Clock::time_point scratchWake = DeadlineScheduler::Clock::time_point::max();

    bool blockedBy(const StalledMerge& stall) {
      if (!stall.scratch) return true;
      if (stall.scratch->retry <= DeadlineScheduler::Clock::now()) return false;
      scratchWake = std::min(scratchWake, stall.scratch->retry);
      return true;
    }
  };
  struct MergeCandidate;
  struct MergeCandidates;
  struct MergeAdmission;
  MergeCandidates _collectMergeCandidatesLocked(std::span<SegInfo* const> segs);
  void _resolveLiveContributions(std::unique_lock<TimedMutex>& lock, bool& retire, MergeCandidates& candidates);
  int64_t _mergeWorkingSetLimit() const;
  // pack: admit under the merge caps and the working-set gate (as a policy
  // merge does) instead of warning past them.
  std::vector<MergeSource> _admitForceMergeLocked(std::unique_lock<TimedMutex>& lock, bool& retire,
                                                  std::span<SegInfo* const> segs, bool pack = false);
  // One step of a packing force merge (respect_merge_caps): the first run of
  // segId-adjacent segments under half of both caps whose merge fits the
  // caps, at most enough to reach `target` live segments. Terminal segments
  // stay as they are. Empty once the live segments number `target` or fewer,
  // or no two such segments can merge. `attempted` receives the run being
  // admitted. Caller must hold indexMutex.
  std::vector<MergeSource> _selectPackingMergeLocked(std::unique_lock<TimedMutex>& lock, size_t target, bool& retire,
                                                     std::vector<uint64_t>& attempted);
  // A delete-reclaim merge, when no policy merge can run: the terminal segment
  // with the most deleted bytes past limits.deletesPctAllowed, plus
  // segId-adjacent such segments while the output fits the caps. Other
  // segments drop their deletes in policy merges. Empty on a REMOTE directory.
  // Caller must hold indexMutex.
  std::vector<SegInfo*> _selectReclaimMergeLocked();
  // Admits a proposal, trying later starting points when a field is disputed
  // or limits leave fewer than two sources. blockedInputs receives the first
  // stalled set that blocked it.
  PolicyMergeSelection _admitPolicyProposalLocked(std::unique_lock<TimedMutex>& lock, bool& retire,
      std::span<SegInfo* const> segs, SelectionFailures& skipped, MergeStage& stage, bool reclaim = false,
      const MergeSourceSet** blockedInputs = nullptr);
  bool _reapAffordableMergeStallsLocked();
  // Asks the policy in segId order, excluding sets it hits that are stalled.
  // `idle` asks MergePolicy::findIdleMerges instead of findMerges.
  // Caller must hold indexMutex.
  std::optional<PolicyMergeSelection> _selectOrdinaryMergeLocked(std::unique_lock<TimedMutex>& lock, bool& retire,
                                                                 SelectionFailures& skipped, MergeStage& stage,
                                                                 bool idle = false);
  // Release the lock for inspection and reacquire it before returning.
  // A missing result means the captured input changed.
  std::optional<bool> inspectSortCandidate(std::unique_lock<TimedMutex>& lock, SegInfo& seg,
                                           const IndexSortPtr& keys, bool& retire);
  // The policy's next merge; when it has none, a delete-reclaim merge
  // (_selectReclaimMergeLocked); when there is none either and the collection
  // is quiet (_idleMergeQuietLocked), an idle merge
  // (MergePolicy::findIdleMerges); when there is none either, a sort pass.
  // A sort pass: the largest live segment that is not in the schema's index
  // sort order, to be rewritten alone as a single-source merge. Chosen only
  // when the policy has no merge to run and no segment has been flushed for
  // sortPassIdleMs, so a segment an ordinary merge is about to absorb is not
  // written twice; until then the timer below asks again. A segment can get
  // another pass when its live rows make more of the requested order attainable.
  PolicyMergeSelection selectPolicyMerge(std::unique_lock<TimedMutex>& lock, bool& retire,
                                        SelectionFailures& skipped, MergeStage& stage);
  std::vector<SegInfo*> selectForceMerge(std::unique_lock<TimedMutex>& lock, size_t target, bool& retire);
  bool _sortPassQuietLocked();
  // Whether MergeLimits::idleMergeAfterMs have gone by since the last flush
  // and the last idle merge, with no inverter holding documents. When not yet,
  // arms sortPassSlot for the time it will be. Caller must hold indexMutex.
  bool _idleMergeQuietLocked();
  void _wakeQuietSortLocked();
  void postDeadlineWake(WriterWake reason, DeadlineScheduler::Slot& slot);
  // Submit or join an immediate counted opportunity before dropping a flush hold.
  void _requestMergeCheckLocked();
  void _armMergeRetryLocked();
  // The policy's level for `seg` (stats, the mergeStart signal). Caller must
  // hold indexMutex.
  int32_t _mergeLevelLocked(SegInfo& seg);
  void publishIdleReplacements(UpdateMessage& msg);
  // After msg's commit published: advances durableThroughVersion. indexMutex held.
  void publishedThroughLocked(const UpdateMessage& msg);
  void finishLayoutPublication(bool idleOnly, bool published);
  void segmentToWire(const SegInfo& seg, api::SegmentInfo& wire, std::pmr::memory_resource& arena);
  bool submitMergeCommit(MergeMessage& msg, bool publishOnly);
  void latchFailureLocked(const std::shared_ptr<const std::string>& reason) noexcept;
  // latchFailureLocked for a writer another took over (wasSuperseded).
  void latchSupersededLocked(const std::shared_ptr<const std::string>& reason) noexcept;
  void failLocked(const std::shared_ptr<const std::string>& reason) noexcept;
  // Returns the failure of an aborted flush, null otherwise. inCommit: a
  // commit is flushing documents of its own request, whose reply reports the
  // failure, so an aborted flush loses nothing that was acknowledged.
  std::exception_ptr segmentFlushBody(Inverter& inverter, std::exception_ptr submissionFailure = {},
                                      bool inCommit = false);
  // A new busy inverter at updateVersion. Caller holds indexMutex.
  Inverter& newInverterLocked(uint64_t updateVersion, std::shared_ptr<Schema> schema);
  void collectSyncDependencies(std::span<SegInfo* const> segs, std::vector<std::string>& files);
  bool finishCommitBody(UpdateMessage& msg);
  void deletePassBody();
  template <class Visit> bool forEachPassPacketLocked(uint64_t frontier, Visit&& visit);
  void pinSnapshotLocked(DeleteApplication& app);
  DeleteLookupStats applyDeletes(const DeleteApplication& app);
  void reconcileDeletes(const DeleteApplication& app);
  uint64_t retirePendingLocked(const DeleteApplication& app);
  uint64_t deleteFrontierLocked() const;
  bool passMayRetireLocked(const SortedDeletes& packet, uint64_t frontier) const;
  void armDeletePassRetryLocked() noexcept;
  void requestDeletePassLocked() noexcept;
  void markRetirableLocked();
  void deletePassFinished(bool succeeded);
  uint64_t minDocumentVersionLocked() const;
  uint64_t deleteOnlyFlushCapLocked() const;
  void flushPinningInverterLocked() noexcept;
  void collectObsoleteLiveDocsLocked(SegInfo& seg, std::vector<std::string>& names);
  // Caller holds publicationMutex. A supplied schema is copied before assigning history.
  void publish(api::IndexInfo& info, std::pmr::memory_resource& arena,
               std::shared_ptr<Schema> schema = {});
  // Caller holds publicationMutex; info is candidate.snapshot's manifest.
  void installPublication(CandidatePublication& candidate, const api::IndexInfo& info, bool ownsState = true);
  void retirePublication(const CandidatePublication& candidate, uint64_t indexGen) noexcept;
  // Caller holds publicationMutex. Fails this writer for good after a
  // publication left STATE in a state it cannot continue from.
  void failPublicationLocked(const std::exception_ptr& cause);
  // Caller holds publicationMutex. Settles unresolvedPublication, if any,
  // before a publication is assembled: installs it when STATE names it, and
  // throws (leaving it unresolved, or failing the writer when that is
  // final) otherwise.
  void resolvePublicationLocked();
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
  // Live docs generation `live.gen` of `seg`: the published reader's when it holds
  // that generation, else loaded from its file at its recorded size.
  std::shared_ptr<LiveDocs> loadLiveDocs(const SegInfo& seg, const SegInfo::LiveRecord& live,
                                         const std::function<void(size_t)>& reserve = {});
  // The segment's core: its slot's, else the published reader's, else a new one.
  // The slot is left as it was.
  std::shared_ptr<SegmentCore> acquireSegmentCore(const SegInfo& seg);
  // acquireSegmentCore, and the slot keeps it.
  std::shared_ptr<SegmentCore> cacheSegmentCore(SegInfo& seg);
  // Also fills the ID dictionary stats if needed.
  std::shared_ptr<SegmentCore> getSegmentCore(SegInfo& seg);
public:
  static bool takeDueDeleteRetry(std::optional<DeadlineScheduler::Clock::time_point>& deadline,
                                 DeadlineScheduler::Clock::time_point now) {
    if (!deadline || now < *deadline) return false;
    deadline.reset();
    return true;
  }

  // Arms the quiet-time wake for an opened collection: its first sort pass,
  // and the idle merge of segments it opened with.
  void activateQuietMerges();
  // How long after the last flush a sort pass may start; negative disables
  // sort passes. Non-const so tests can run or hold them.
  static inline std::atomic<int64_t> sortPassIdleMs{5000};
  static inline std::chrono::milliseconds scratchRecheckDelay{30000};
  // The first hold after an automatic merge ran out of store retries. Non-const so tests can shorten it.
  static inline std::chrono::milliseconds storeRetryBase{30000};
  // Each consecutive failure doubles the hold, up to ten times the base. Returns when it ends.
  static DeadlineScheduler::Clock::time_point holdStoreRetry(std::chrono::milliseconds& delay,
                                                             DeadlineScheduler::Clock::time_point now) {
    delay = delay.count() == 0 ? storeRetryBase : std::min(2 * delay, 10 * storeRetryBase);
    return now + delay;
  }
private:
  // The schema's index sort when the flushed segment's arrival order already
  // satisfies it, else null.
  IndexSortEligibility inspectIndexSort(SegInfo& seg, const SegInfo::LiveRecord& live, const IndexSortPtr& keys,
                                       SegmentCore& core, const LiveDocs* captured);
  IndexSortPtr flushedIndexSort(SegInfo& seg, const Schema& schema);
  void seedActiveVectorOverlayNamesFromManifestLocked();
  void activateVectorOverlayNames(std::span<const std::string> names);
  // Builds outstanding active names and matches new in-flight selectors on the
  // private output. Failed names are attempted only once per merge.
  void prepareMergedVectorOverlays(Directory& outputDir, SegInfo& output, MergeReservations& reservations,
                                   boost::unordered_flat_set<std::string>& attempted,
                                   boost::unordered_flat_set<std::string>& matchedSelectors,
                                   const char*& phase);
  // Builds the current schema's plugin overlays (SchemaDef.segment_overlays)
  // for a merge's private output. A build that throws is logged and leaves the
  // output without that overlay; nothing records it, so the next merge of the
  // output tries again. A read of the output that expires fails the merge as
  // a retryable inspection failure.
  void prepareMergedPluginOverlays(Directory& outputDir, SegInfo& output, const char*& phase);
  // Drops from `segs` the plugin overlays whose definition the schema no
  // longer has or has changed, so that readers stop serving them. Returns the
  // files of dropped overlays no manifest has named yet, which the caller
  // retires after publishing; the manifest diff retires the others.
  std::vector<std::string> dropStalePluginOverlays(std::span<SegInfo*> segs);
  uint64_t nextSegmentOverlayGen(SegInfo& seg);
  std::vector<AuxInfo> buildConcreteVectorOverlays(Directory& outputDir,
      SegInfo& seg,
      SegmentCore& core,
      std::span<const std::string> overlayNames,
      const Schema& schema,
      VectorIndexBuilder::BuildSite buildSite,
      std::vector<std::string>& outFiles, MergeReservations* reservations = nullptr);
  void abandonStagedOverlayFiles(std::span<const std::string> files,
                                std::string_view context) noexcept;
  // Release writer ownership; snapshot pins can retain the retired files.
  void tryDeleteSegments();
  std::vector<std::unique_ptr<SegInfo>> takeDeletableSegmentsLocked();
  void retireSegments(std::vector<std::unique_ptr<SegInfo>>& segments, std::vector<std::string>& names,
                      std::vector<std::string> sharedFiles);
  void releaseSegments(std::vector<std::unique_ptr<SegInfo>>& segments);
  void moveSegmentToDelete(uint64_t segId);
  struct SegmentDeletes;
  void prepareDeletes(SegmentDeletes& target);
  DeleteLookupStats applyDeletes(const SegmentDeletes& target);
  enum class MergeNext { SELECT, PUBLISH, DONE };
  MergeNext _drainMergeLocked(MergeMessage& msg);
  MergeNext mergeSegmentsBody(MergeMessage& msg, SelectionFailures& skipped);
  std::once_flag sourceDictionaryRecovered;
  std::optional<StoredDictionaryRegistry::Token> sourceSeedToken;  // set at open, then read-only
  void seedSourceDictionary(std::vector<FileDescriptor> files);
  void mergeSourceFiles(Directory& outputDir, const std::vector<SegInfo*>& segs, const MergeOrder& order, MergeReservations& ram,
                        const Schema& schema, SegInfo& out, std::string& relocatedFile);
  std::vector<std::string> unreferencedSharedFilesLocked(const std::vector<std::unique_ptr<SegInfo>>& dead);

public:
  // Recovers the source dictionary trained before the writer opened.
  void recoverSourceDictionary();
  // Resolves msg's patches against the published documents, on the thread
  // that handles msg, into msg.patchSpeculations: the resolving commit then
  // only checks that each id's base is still the same document. Never throws;
  // an id it cannot resolve is left to the commit.
  void speculatePatches(UpdateMessage& msg);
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
  void testReseedActiveVectorOverlayNamesFromManifest();
  bool testMergeRunning();
  std::optional<MergeFailureInfo> testLastMergeFailure();
  // The automatic merge hold and what a failed merge could leave behind, read in one critical section.
  struct MergeHoldState {
    std::chrono::milliseconds delay;
    DeadlineScheduler::Clock::time_point due;
    size_t stalls;  // Entries of stalledMerges.
    size_t merging; // Segments marked as merge sources.
  };
  MergeHoldState testMergeHold();

  // Coherent writer-visible and committed state for operational introspection.
  Stats stats(bool includeSegments, bool includeFiles = true);
};


}
