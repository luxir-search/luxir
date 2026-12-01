// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "luxir/reader/SegmentCore.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/reader/OwnershipShape.h"
#include <map>
#include <set>
#include "luxir/reader/FieldCursor.h"
#include "IndexWriter.h"
#include "OwnershipWriter.h"
#include "MergeCostModel.h"
#include "OrdCollector.h"
#include "IndexSortKeys.h"
#include "OrdColWriter.h"
#include "NormsWriter.h"
#include "BKDWriter.h"
#include "PointsWriter.h"
#include "StoredFieldsWriter.h"
#include "StoredDictionaryRegistry.h"
#include "VectorTranscoder.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/PointsReader.h"
#include "luxir/reader/SourceReader.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/reader/StrColReader.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/IndexReader.h"
#include "luxir/util/geo.h"
#include "luxir/util/heap.h"
#include "luxir/store/ScratchBytes.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <oneapi/tbb/task_group.h>

// This file is only included in IndexWriter.cpp

#define MERGER_DEBUG LOG_TRACE
// #define MERGER_DEBUG LOG_DEBUG

#include "luxir/util/Signal.h"
#include "luxir/reader/DocsReader.h"

namespace luxir {

class SegmentMerger {

  struct Segment {
    PostingsReader* postingsReader;
    FieldCursor* fieldCursor;
    int32_t numLive; // number of live documents in this segment
    int32_t base; // docId base for this segment in the merged segment, accounting for deletions
    int ord; // 0-based ordinal (index in original merge list)
    // 0 based (segment local) old to new id mapping, -1 means deleted. Under a
    // reorder it holds absolute merged ids (base is 0) and is not monotone.
    std::vector<int32_t> remap;

    bool hasDeletes() const {
      return numLive != postingsReader->maxDoc();
    }

    // returns a pair of (mappedDocId, isDeleted)
    std::pair<int32_t, bool> remapDocId(int32_t localId) const {
      bool isDeleted = false;
      int32_t mappedDoc;
      if (!remap.empty()) {
        mappedDoc = remap[localId];
        if (mappedDoc == -1) {
          isDeleted = true;
        }
      } else {
        mappedDoc = localId;
      }
      mappedDoc += base;
      return {mappedDoc, isDeleted};
    }


  };

  struct Space {
    SpaceOrdinal ordinal;
    std::vector<PostingsReader*> preaders;
    std::span<LiveDocs*> liveDocs; // parallel to preaders, nullptr if no deletes
    std::vector<FieldCursor> fieldCursors;  // todo - pool allocate (& use smart ptr on MergeSeg if destructors needed)
    std::vector<Segment> segs;
    int32_t maxDoc = 0;

    explicit Space(SpaceOrdinal ordinal, std::span<LiveDocs*> liveDocs = {})
        : ordinal(ordinal), liveDocs(liveDocs) {}
  };

  struct MergeFieldInfo {
    FieldRecordPtr record;
    Segment* seg;  // points to the segment that produced this.
  };

  struct MergePoint {
    int64_t value;
    int32_t docid;
  };

  static_assert(sizeof(MergePoint) == MergeCostModel::SYNTHESIZED_POINT_BYTES);
  static_assert((int64_t)ScratchBytes::WRITE_BUFFER_BYTES == MergeCostModel::REORDER_STORED_WRITE_BUFFER_BYTES);
  static_assert(PointsWriter::DEFAULT_MAX_POINTS_PER_LEAF
                == MergeCostModel::POINTS_PER_LEAF);

  class PointRun {
    Segment* segment;
    PointsReader* reader = nullptr;
    std::span<int64_t> leafValues;
    std::span<uint32_t> leafDocids;
    std::span<uint32_t> leafResiduals;
    std::vector<MergePoint> synthesized;
    uint32_t leafIndex = 0;
    uint16_t pointIndex = 0;
    uint16_t pointsInLeaf = 0;
    size_t synthesizedIndex = 0;
    MergePoint currentPoint{};

  public:
    PointRun(Segment& segment, PointsReader& reader, MemPool& pool)
        : segment(&segment), reader(&reader),
          leafValues(pool.make_span<int64_t>(reader.maxPointsPerLeaf())),
          leafDocids(pool.make_span<uint32_t>(reader.maxPointsPerLeaf())),
          leafResiduals(pool.make_span<uint32_t>(reader.maxPointsPerLeaf())) {}

    PointRun(Segment& segment, std::vector<MergePoint>&& synthesized)
        : segment(&segment), synthesized(std::move(synthesized)) {}

    int sourceOrd() const { return segment->ord; }
    const MergePoint& point() const { return currentPoint; }

    bool next() {
      if (reader == nullptr) {
        if (synthesizedIndex >= synthesized.size()) return false;
        currentPoint = synthesized[synthesizedIndex++];
        return true;
      }

      for (;;) {
        if (pointIndex >= pointsInLeaf) {
          if (leafIndex >= reader->leafCount()) return false;
          pointsInLeaf = reader->decodeLeafInto(
              leafIndex++, leafValues, leafDocids, leafResiduals);
          pointIndex = 0;
        }
        uint16_t index = pointIndex++;
        // Live-doc compaction is monotone, so filtering/remapping cannot
        // disturb this source run's (value, docid) order. A reorder is
        // not; mergePoints re-sorts its points.
        auto [mappedDoc, isDeleted] = segment->remapDocId(
            (int32_t)leafDocids[index]);
        if (isDeleted) continue;
        currentPoint = {leafValues[index], mappedDoc};
        return true;
      }
    }
  };

  struct PointRunCompare {
    bool operator()(const PointRun& lhs, const PointRun& rhs) const {
      const MergePoint& a = lhs.point();
      const MergePoint& b = rhs.point();
      if (a.value != b.value) return a.value > b.value;
      if (a.docid != b.docid) return a.docid > b.docid;
      return lhs.sourceOrd() > rhs.sourceOrd();
    }
  };

  // Runs the per-field merge batches as parallel TBB tasks under IndexRamBudget
  // admission.  Strategy: work waits, threads don't.
  //  - Batches are enumerated up front and sorted longest-work-first, so the
  //    longest field merge starts earliest and small column merges pack around it.
  //    RAM cost is a poor proxy for length: a text field's merge holds only its
  //    norms, while a short low-cardinality string column holds an ord per doc.
  //  - admitLoop() launches every pending batch whose streams fit and whose RAM
  //    reserves.  Failed RAM admissions publish merge demand, and budget capacity
  //    releases ping the driver to retry, so admission is event-driven and no
  //    thread ever blocks on the budget.
  //  - The driver's only wait is tg.wait() on its own running tasks.  If nothing
  //    is in flight and nothing fits, it force-admits the head batch (bounded
  //    budget overdraft): the merge always makes progress, an oversized field
  //    still runs (alone), and a zero-parallelism outcome equals today's serial
  //    merge rather than a stall.
  //  - The budget/stream reservation travels INSIDE the task object (moved into
  //    the capture), because a canceled task_group can destroy queued tasks
  //    without running them - destruction must still release.  Lock order is
  //    driver mutex -> budget mutex, never inverted (releases drop the budget
  //    guard before taking the driver mutex).
  // Failure containment is unchanged: a throwing batch cancels the group, wait()
  // rethrows the first exception, and the caller's merge-failure handling applies.
  class MergeAdmissionDriver {
  public:
    class HeldStreams {
      MergeAdmissionDriver* driver = nullptr;
      int32_t streams = 0;

    public:
      HeldStreams() = default;
      HeldStreams(MergeAdmissionDriver& driver, int32_t streams)
        : driver(&driver), streams(streams) {}
      HeldStreams(const HeldStreams&) = delete;
      HeldStreams& operator=(const HeldStreams&) = delete;
      HeldStreams(HeldStreams&& other) noexcept
        : driver(other.driver), streams(other.streams) {
        other.driver = nullptr;
        other.streams = 0;
      }
      HeldStreams& operator=(HeldStreams&& other) noexcept {
        if (this != &other) {
          release();
          driver = other.driver;
          streams = other.streams;
          other.driver = nullptr;
          other.streams = 0;
        }
        return *this;
      }
      ~HeldStreams() { release(); }

      void release() {
        MergeAdmissionDriver* target = driver;
        if (target == nullptr) return;
        int32_t released = streams;
        driver = nullptr;
        streams = 0;
        {
          const std::lock_guard<std::mutex> lock(target->mutex);
          assert(target->inFlightStreams >= released);
          target->inFlightStreams -= released;
        }
        target->admitLoop();
      }
    };

    class BatchAdmission {
      MergeAdmissionDriver* driver = nullptr;
      IndexRamBudget::Guard ramGuard;
      int32_t streams = 0;

      friend class MergeAdmissionDriver;

    public:
      BatchAdmission() = default;
      BatchAdmission(MergeAdmissionDriver& driver, IndexRamBudget::Guard&& ramGuard, int32_t streams)
        : driver(&driver), ramGuard(std::move(ramGuard)), streams(streams) {}
      BatchAdmission(const BatchAdmission&) = delete;
      BatchAdmission& operator=(const BatchAdmission&) = delete;

      BatchAdmission(BatchAdmission&& other) noexcept
        : driver(other.driver), ramGuard(std::move(other.ramGuard)), streams(other.streams) {
        other.driver = nullptr;
        other.streams = 0;
      }

      BatchAdmission& operator=(BatchAdmission&& other) noexcept {
        if (this != &other) {
          releaseResources(false);
          driver = other.driver;
          ramGuard = std::move(other.ramGuard);
          streams = other.streams;
          other.driver = nullptr;
          other.streams = 0;
        }
        return *this;
      }

      ~BatchAdmission() {
        releaseResources(false);
      }

      IndexRamBudget::Guard takeRamGuard() {
        return std::move(ramGuard);
      }

      bool repriceRam(int64_t bytes) {
        int64_t oldBytes = ramGuard.size();
        if (!ramGuard.tryResize(bytes)) return false;
        if (bytes < oldBytes) driver->admitLoop();
        return true;
      }

      void forceRepriceRam(int64_t bytes) {
        assert(bytes >= ramGuard.size());
        ramGuard.forceResize(bytes);
      }

      int64_t ramBytes() const { return ramGuard.size(); }

      HeldStreams takeStreams() {
        assert(driver != nullptr);
        HeldStreams held(*driver, streams);
        streams = 0;
        return held;
      }

      void completeAndAdmit() {
        releaseResources(true);
      }

    private:
      void releaseResources(bool runAdmit) {
        MergeAdmissionDriver* target = driver;
        if (target == nullptr) {
          return;
        }
        int32_t releasedStreams = streams;
        driver = nullptr;
        streams = 0;

        ramGuard.release();

        {
          const std::lock_guard<std::mutex> lock(target->mutex);
          assert(target->inFlight > 0);
          assert(target->inFlightStreams >= releasedStreams);
          target->inFlight--;
          target->inFlightStreams -= releasedStreams;
        }

        if (runAdmit) {
          target->admitLoop();
        }
      }
    };

    struct Batch {
      int64_t cost = 0;
      // Estimated merge work, for ordering only (postings and values processed).
      int64_t work = 0;
      int32_t streams = 0;
      std::string name;
      std::vector<MergeFieldInfo> fields;
      Space* space = nullptr;
      bool bootstrapStoredDictionary = false;
      std::function<void(MergeAdmissionDriver&, Batch&, BatchAdmission&)> body;
    };

  private:
    SegmentMerger& merger;
    IndexRamBudget& budget;
    const int32_t maxStreams;
    oneapi::tbb::task_group_context context;
    oneapi::tbb::task_group tg;
    std::mutex mutex;
    std::vector<Batch> pending;
    int32_t inFlight = 0;
    int32_t inFlightStreams = 0;
    std::exception_ptr callbackFailure;
    IndexRamBudget::MergeDemandRegistration demandRegistration;

  public:
    MergeAdmissionDriver(SegmentMerger& merger, IndexRamBudget& budget,
                         int32_t maxStreams, std::vector<Batch>&& batches)
      : merger(merger), budget(budget), maxStreams(maxStreams), context(), tg(context),
        pending(std::move(batches)),
        demandRegistration(budget.registerMergeDemand([this]() noexcept {
          admissionCallback();
        })) {
      assert(maxStreams >= MergeCostModel::STREAM_BUDGET_FLOOR);
    }

    void run() {
      for (;;) {
        bool admitted = admitLoop();
        bool force = false;
        {
          const std::lock_guard<std::mutex> lock(mutex);
          if (context.is_group_execution_cancelled()) {
            break;
          }
          if (pending.empty() && inFlight == 0) {
            break;
          }
          force = inFlight == 0 && !pending.empty() && !admitted;
        }

        if (force) {
          forceAdmitFirst();
        }

        tg.wait();
      }
      tg.wait();
      rethrowCallbackFailure();
    }

    // Atomically replaces a running parent batch's stream reservation with a
    // smaller coordinator lease while making its child batches visible.  If
    // the slots were released first, many text fields could accumulate idle
    // coordinators and leave no two-stream slot for any range to make progress.
    void replaceWithBatches(BatchAdmission& parent, int32_t retainedStreams,
                            HeldStreams& heldStreams, std::vector<Batch>&& batches) {
      bool accepted = false;
      {
        const std::lock_guard<std::mutex> lock(mutex);
        if (!context.is_group_execution_cancelled()) {
          assert(parent.driver == this);
          assert(retainedStreams >= 0 && retainedStreams <= parent.streams);
          pending.reserve(pending.size() + batches.size());
          for (auto& batch : batches) {
            pending.push_back(std::move(batch));
          }
          std::sort(pending.begin(), pending.end(), longestFirst);
          int32_t releasedStreams = parent.streams - retainedStreams;
          assert(inFlightStreams >= releasedStreams);
          inFlightStreams -= releasedStreams;
          parent.streams = 0;
          heldStreams = HeldStreams(*this, retainedStreams);
          accepted = true;
        }
      }
      if (accepted) {
        admitLoop();
      }
    }

    static bool longestFirst(const Batch& a, const Batch& b) {
      if (a.work != b.work) return a.work > b.work;
      return a.name < b.name;
    }

  private:
    bool admitLoop() {
      bool admittedAny = false;
      for (;;) {
        Batch batch;
        BatchAdmission admission;
        bool haveBatch = false;

        {
          const std::lock_guard<std::mutex> lock(mutex);
          if (context.is_group_execution_cancelled()) {
            demandRegistration.publish(0);
            return admittedAny;
          }

          int32_t hypotheticalStreams = inFlightStreams;
          int32_t hypotheticalBatches = 0;
          int64_t pendingDemand = 0;
          for (size_t i = 0; i < pending.size(); i++) {
            Batch& candidate = pending[i];
            if (hypotheticalStreams + candidate.streams > maxStreams) {
              continue;
            }
            hypotheticalStreams += candidate.streams;
            hypotheticalBatches++;

            auto guard = budget.tryAcquireGuard(candidate.cost);
            if (!guard) {
              // Pending is longest-work-first.  A RAM-starved candidate consumes
              // virtual stream slots just as if it had admitted, so a cheaper
              // later batch cannot steal the slots being reclaimed for the head
              // work.  This makes demand describe the same ordered schedule we
              // would launch if RAM were infinite.  The budget caps aggregate
              // demand at one pool before applying it to pressure.
              int64_t available = std::numeric_limits<int64_t>::max() - pendingDemand;
              pendingDemand = candidate.cost >= available
                  ? std::numeric_limits<int64_t>::max()
                  : pendingDemand + candidate.cost;
              continue;
            }

            batch = std::move(candidate);
            pending.erase(pending.begin() + (int64_t)i);
            inFlight++;
            inFlightStreams += batch.streams;
            admission = BatchAdmission(*this, std::move(*guard), batch.streams);
            haveBatch = true;
            admittedAny = true;
            break;
          }

          // Publish only a stable scan.  If a real batch admitted, the next
          // iteration rescans against its streams and reservation before exposing
          // demand, avoiding a transient request for work that just became live.
          if (!haveBatch) {
            Signal::emit("mergeAdmissionDemand", &pendingDemand, &hypotheticalStreams,
                         &hypotheticalBatches);
            demandRegistration.publish(pendingDemand);
          }
        }

        if (!haveBatch) {
          return admittedAny;
        }

        spawn(std::move(batch), std::move(admission));
      }
    }

    // TODO: overdrafts are currently uncoordinated across writers - every starved
    // merge force-admits independently, so concurrent collections can overdraw the
    // budget by one (possibly huge) batch EACH.  See the overdraft-token TODO in
    // IndexRamBudget.h.
    bool forceAdmitFirst() {
      Batch batch;
      BatchAdmission admission;
      {
        const std::lock_guard<std::mutex> lock(mutex);
        if (context.is_group_execution_cancelled() || pending.empty() || inFlight != 0) {
          return false;
        }

        // Only force-admit a batch whose streams fit: unlike RAM, stream slots
        // must never overdraw (they bound the segment's file count).  Returning
        // false with pending work is safe from livelock only because held
        // streams (a partition coordinator's) imply pending two-stream range
        // work.  replaceWithBatches publishes that work before reducing the
        // parent to its one-stream lease, so at least one range remains able to
        // run whenever only coordinator leases remain.
        size_t selected = pending.size();
        for (size_t i = 0; i < pending.size(); i++) {
          if (inFlightStreams + pending[i].streams <= maxStreams) {
            selected = i;
            break;
          }
        }
        if (selected == pending.size()) return false;

        batch = std::move(pending[selected]);
        pending.erase(pending.begin() + (int64_t) selected);
        IndexRamBudget::Guard guard = budget.forceAcquire(batch.cost);
        inFlight++;
        inFlightStreams += batch.streams;
        admission = BatchAdmission(*this, std::move(guard), batch.streams);
      }

      spawn(std::move(batch), std::move(admission));
      // The forced batch is now represented by reserved RAM rather than pending
      // demand.  Recompute immediately so pressure reclaim targets only the work
      // that can coexist with its stream reservation.
      admitLoop();
      return true;
    }

    void admissionCallback() noexcept {
      try {
        admitLoop();
      } catch (...) {
        {
          const std::lock_guard<std::mutex> lock(mutex);
          if (callbackFailure == nullptr) callbackFailure = std::current_exception();
        }
        context.cancel_group_execution();
      }
    }

    void rethrowCallbackFailure() {
      std::exception_ptr failure;
      {
        const std::lock_guard<std::mutex> lock(mutex);
        failure = callbackFailure;
      }
      if (failure != nullptr) std::rethrow_exception(failure);
    }

    struct BatchTask {
      MergeAdmissionDriver* driver;
      mutable Batch batch;
      mutable BatchAdmission admission;

      void operator()() const {
        ReadScopeBinding binding(&driver->merger.reads.scope);
        batch.body(*driver, batch, admission);
        Signal::emit("segmentMergeBody");
        admission.completeAndAdmit();
      }
    };

    void spawn(Batch&& batch, BatchAdmission&& admission) {
      if (context.is_group_execution_cancelled()) {
        return;
      }
      tg.run(BatchTask{this, std::move(batch), std::move(admission)});
    }
  };

  std::span<const std::shared_ptr<SegmentCore>> cores;
  OperationReadScope reads;  // Covers prepared readers retained by follow-on partition batches.
  IndexRamBudget::Guard rowMapsRam;
  Space root;
  std::vector<std::unique_ptr<Space>> children;
  PostingsWriter& postingsWriter;
  IndexRamBudget& ramBudget;
  std::mutex stagedRamMutex;
  IndexRamBudget::Guard stagedRam;
  // Current schema, for per-resource stored-fields formats.
  const Schema& schema;
  StoredDictionaryRegistry& storedDictionaries;
  const uint64_t estimatedOutputBytes;
  const int32_t streamBudget;
  int64_t termPartitionMinBytes;
  int64_t termPartitionMinRangeBytes;
  int32_t termPartitionMaxRanges;

  // Reorder: merged root doc n is source doc newToOld[n], packed as
  // (source ord << 32 | local doc). Empty when the merge concatenates its
  // sources (no producer asked for an order, the order it produced is the
  // concatenation order, or the merge cannot reorder; see planReorder).
  // Every per-doc writer then emits in merged-doc order by reading its
  // sources at random; see the reorder paths below.
  std::vector<uint64_t> newToOld;
  bool reorder = false;
  // The output's root docs are in the schema's index sort order, reordered
  // or not.
  bool sortedOutput = false;
  IndexRamBudget::Guard reorderGuard;  // a producer's scratch, then newToOld

  int64_t sourceDocs() const {
    int64_t docs = 0;
    for (const auto& seg : root.segs) docs += seg.postingsReader->maxDoc();
    return docs;
  }

  static uint32_t sourceOf(uint64_t packed) { return (uint32_t)(packed >> 32); }
  static int32_t localOf(uint64_t packed) { return (int32_t)(uint32_t)packed; }
public:
  // Reorder scratch limits: a term's positions buffered at once, and the
  // stored-field docs held in RAM before they spill to a temp file.
  // Non-const so tests can force windows and spills.
  static inline int64_t reorderPositionsWindowBytes = MergeCostModel::REORDER_POSITIONS_WINDOW_BYTES;
  static inline int64_t reorderStoredRamBytes = MergeCostModel::REORDER_STORED_RAM_BYTES;

  size_t rowMapBytes() const {
    size_t bytes = 0;
    auto count = [&](const Space& space) {
      for (const auto& seg : space.segs) bytes += seg.remap.capacity() * sizeof(int32_t);
    };
    count(root);
    for (const auto& child : children) count(*child);
    return bytes;
  }

  int32_t mapDocId(size_t sourceOrd, int32_t localDocId) const {
    auto [docId, deleted] = root.segs[sourceOrd].remapDocId(localDocId);
    return deleted ? -1 : docId;
  }

  // The mapping mapDocId applies to input `sourceOrd`: its remap table (empty
  // when every doc survives in order) and its base in the merged segment.
  std::pair<std::span<const int32_t>, int32_t> docMapping(size_t sourceOrd) const {
    return {root.segs[sourceOrd].remap, root.segs[sourceOrd].base};
  }
  // Whether this merge wrote its root documents in a planned order rather
  // than concatenating its sources.
  bool reordered() const { return reorder; }
  // Whether the output is in the schema's index sort order (also true when
  // the sources concatenated already were).
  bool sorted() const { return sortedOutput; }




  // Set when the merge drops the inputs' _source_ (the store is off): their
  // source readers by input ordinal, null for an input without one. Values of
  // source-backed stored fields are written out of them into stored fields.
  std::function<std::unique_ptr<SourceReader>(size_t)> openDroppedSource;

  SegmentMerger(std::span<const std::shared_ptr<SegmentCore>> cores, std::span<LiveDocs*> liveDocs,
                PostingsWriter& postingsWriter, IndexRamBudget& ramBudget,
                int64_t termPartitionMinBytes, int64_t termPartitionMinRangeBytes,
                int32_t termPartitionMaxRanges, const Schema& schema,
                StoredDictionaryRegistry& storedDictionaries)
  : cores(cores), root(SpaceOrdinal::ROOT, liveDocs), postingsWriter(postingsWriter), ramBudget(ramBudget),
    stagedRam(ramBudget, 0),
    schema(schema), storedDictionaries(storedDictionaries),
    estimatedOutputBytes(estimateOutputBytes(cores)),
    streamBudget(MergeCostModel::streamBudgetForBytes(estimatedOutputBytes)),
    termPartitionMinBytes(termPartitionMinBytes),
    termPartitionMinRangeBytes(termPartitionMinRangeBytes),
    termPartitionMaxRanges(termPartitionMaxRanges)
  {
    assert(cores.size() == liveDocs.size());
    root.preaders.reserve(cores.size());
    for (const auto& core : cores) root.preaders.push_back(&core->rootReader());
    assert(termPartitionMinBytes >= 0 && termPartitionMinRangeBytes > 0);
    assert(termPartitionMaxRanges == MergeCostModel::DERIVED_TERM_RANGES
           || (termPartitionMaxRanges >= 2
               && termPartitionMaxRanges <= MergeCostModel::MAX_TERM_PARTITIONS));
    postingsWriter.setStagedRamAccounting([this](int64_t delta) noexcept {
      const std::lock_guard lock(stagedRamMutex);
      stagedRam.adjustSize(delta);
    });
  }

  ~SegmentMerger() {
    assert(stagedRam.size() == 0);
    postingsWriter.setStagedRamAccounting({});
  }

  void merge() {
    ReadScopeBinding binding(&reads.scope);
    auto guard = MemPool::threadLocalPoolGuard();
    prepareSpace(root);
    // Set maxDoc to total number of live documents
    postingsWriter.setMaxDoc(root.maxDoc);
    planReorder();

    MERGER_DEBUG("SegmentMerger: total live docs to merge: {}, estimated bytes: {}, stream budget: {}",
                 root.maxDoc, estimatedOutputBytes, streamBudget);
    writeRootVersions();
    prepareChildren();
    assert(!reorder || children.empty());
    assert(rowMapsRam.size() == (int64_t)rowMapBytes());
    Signal::emit("mergeRowMaps", this);
    std::vector<MergeAdmissionDriver::Batch> batches;
    planFields(root, batches);
    for (auto& child : children) planFields(*child, batches);
    std::sort(batches.begin(), batches.end(), MergeAdmissionDriver::longestFirst);

    MergeAdmissionDriver driver(*this, ramBudget, streamBudget, std::move(batches));
    driver.run();

    // Caller is responsible for calling postingsWriter.finish()
    // so it can collect the filenames written.
  }

private:
  void reserveRowMap(std::vector<int32_t>& map, int32_t count) {
    assert(map.empty() && map.capacity() == 0);
    // One reservation grows before each allocation. Parent maps determine
    // child sizes, and both stay charged until the merger releases its maps.
    int64_t bytes = (int64_t)count * sizeof(int32_t);
    if (rowMapsRam) rowMapsRam.forceResize(rowMapsRam.size() + bytes);
    else rowMapsRam = ramBudget.forceAcquire(bytes);
    map.reserve(count);
    if (map.capacity() != (size_t)count) {
      rowMapsRam.forceResize(rowMapsRam.size() + (int64_t)(map.capacity() - count) * sizeof(int32_t));
    }
  }

  void prepareSpace(Space& space) {
    space.segs.reserve(space.preaders.size());
    space.fieldCursors.reserve(space.preaders.size());  // This is important since we take pointers to these! Pool allocate later...

    int64_t totalLive = 0;  // used to set each segment base, will be equal to total live docs after the loop
    for (size_t i = 0; i < space.preaders.size(); i++) {
      auto preader = space.preaders[i];
      auto segLiveDocs = space.liveDocs[i];
      
      MERGER_DEBUG("SegmentMerger: segment {}, maxDoc={}, liveDocs={}",
               i, preader->maxDoc(), segLiveDocs ? segLiveDocs->numLive() : preader->maxDoc());
      
      space.fieldCursors.emplace_back(*preader);
      FieldCursor& fieldCursor = space.fieldCursors.back();

      int32_t numLive = segLiveDocs ? segLiveDocs->numLive() : preader->maxDoc();
      space.segs.emplace_back(preader, &fieldCursor, numLive, totalLive, (int)i);
      totalLive += numLive;
    }
    space.maxDoc = (int32_t)totalLive;
    // Now build the docId maps based on liveDocs, then release the liveDocs.
    for (size_t i = 0; i < space.segs.size(); i++) {
      auto& seg = space.segs[i];
      auto* live = space.liveDocs[i];
      if (live && live->numLive() != seg.postingsReader->maxDoc()) {
        reserveRowMap(seg.remap, seg.postingsReader->maxDoc());
        buildDocIdMapping(seg.postingsReader->maxDoc(), live, seg.remap);
      }
      // TODO: pass the actual liveDocs shared_ptr into the merger so we can release them.
    }
  }

  void prepareChildren() {
    std::set<std::string> paths;
    for (const auto& core : cores) {
      for (size_t i = 1; i < core->spaces().size(); i++) paths.emplace(core->spaces()[i].path);
    }
    std::map<std::string, Space*, std::less<>> spaces;
    for (const auto& path : paths) {
      auto parentPath = spaceParentPath(path);
      auto found = spaces.find(parentPath);
      Space* parent = parentPath.empty() ? &root : found == spaces.end() ? nullptr : found->second;
      if (!parent) continue;
      auto space = std::make_unique<Space>(SpaceOrdinal::ROOT);
      space->preaders.reserve(cores.size());
      space->segs.reserve(cores.size());
      space->fieldCursors.reserve(cores.size());
      int64_t total = 0;
      for (size_t i = 0; i < cores.size(); i++) {
        auto* reader = cores[i]->spaceReader(path);
        const auto& owner = parent->segs[i];
        int32_t count = 0;
        if (reader && owner.numLive) {
          if (owner.numLive == owner.postingsReader->maxDoc()) count = reader->maxDoc();
          else {
            OwnershipShape::Cursor cursor(*cores[i]->ownership(path));
            for (int32_t p = 0; p < owner.postingsReader->maxDoc(); p++) {
              if (owner.remapDocId(p).second) continue;
              auto family = cursor.seek(p);
              count += family.end - family.first;
            }
          }
        }
        space->preaders.push_back(reader);
        FieldCursor* fields = nullptr;
        if (count) {
          space->fieldCursors.emplace_back(*reader);
          fields = &space->fieldCursors.back();
        }
        space->segs.emplace_back(count ? reader : nullptr, fields, count, (int32_t)total, (int)i);
        total += count;
      }
      if (!total) continue;
      if (!MergeCostModel::docsFit(0, total)) throw std::runtime_error("merged row space exceeds row limit: " + path);
      space->maxDoc = (int32_t)total;
      space->ordinal = postingsWriter.addSpace(path);
      const auto* type = dynamic_cast<const NestedFieldType*>(schema.getFieldTypePtr(path));
      bool reverseMap = !type || type->reverseMap;
      auto shapeRam = ramBudget.forceAcquire(OwnershipWriter::workspaceBytes(parent->maxDoc, space->maxDoc, reverseMap));
      OwnershipWriter shape(postingsWriter, reverseMap);
      int32_t end = 0, owners = 0;
      for (size_t i = 0; i < cores.size(); i++) {
        const auto& owner = parent->segs[i];
        auto& child = space->segs[i];
        auto* reader = space->preaders[i];
        if (child.numLive && child.numLive != reader->maxDoc()) {
          reserveRowMap(child.remap, reader->maxDoc());
          child.remap.assign(reader->maxDoc(), -1);
        }
        int32_t local = 0;
        std::optional<OwnershipShape::Cursor> cursor;
        if (reader) cursor.emplace(*cores[i]->ownership(path));
        if (!owner.numLive) continue;
        for (int32_t p = 0; p < owner.postingsReader->maxDoc(); p++) {
          if (owner.remapDocId(p).second) continue;
          auto family = cursor ? cursor->seek(p) : OwnershipShape::Family{p, 0, 0};
          if (!child.remap.empty()) {
            for (int32_t row = family.first; row < family.end; row++) child.remap[row] = local++;
          } else local += family.end - family.first;
          end += family.end - family.first;
          shape.addEnd(end);
          owners++;
        }
        assert(local == child.numLive);
      }
      unused(owners);
      assert(owners == parent->maxDoc && end == space->maxDoc);
      postingsWriter.finishSpace(space->ordinal, space->maxDoc, shape.finish());
      spaces.emplace(path, space.get());
      children.push_back(std::move(space));
    }
  }

  void planFields(Space& space, std::vector<MergeAdmissionDriver::Batch>& batches) {
    auto fnameComp = [](const Segment& a, const Segment& b){ return b.fieldCursor->name() < a.fieldCursor->name(); };
    std::vector<Segment*> segPtrs;
    segPtrs.reserve(space.segs.size());
    for (auto& seg : space.segs) {
      if (seg.fieldCursor && seg.fieldCursor->next()) segPtrs.push_back(&seg);
    }
    IndirectPQ<Segment, decltype(fnameComp)> fieldPQ(segPtrs);

    while (fieldPQ.size() > 0) {
      MergeAdmissionDriver::Batch batch;
      batch.space = &space;
      batch.fields.reserve(space.segs.size());
      auto currField = fieldPQ.top().fieldCursor->name();
      batch.name = std::string((std::string_view)currField);

      // a redundant compare the first time through here, but simpler code.
      while (fieldPQ.size() > 0 && currField == fieldPQ.top().fieldCursor->name()) {
        MergeFieldInfo& segField = batch.fields.emplace_back();
        segField.record = fieldPQ.top().fieldCursor->decode();
        segField.seg = &fieldPQ.top();

        // increment to next field name and fix up heap
        if (!fieldPQ.top().fieldCursor->next()) {
          fieldPQ.removeTop();
        } else {
          fieldPQ.updateTop();
        }
      }

      // Check before route selection, cost estimation, or dispatching field work.
      for (const auto& field : batch.fields) {
        requireCompatibleType(*batch.fields.front().record, *field.record);
      }

      // If merging would break any of the segment max constraints (i.e. number of unique terms in a field)
      // we could bail early.

      batch.cost = estimateCost(space, batch.fields);
      batch.work = estimateWork(batch.fields);
      if (batch.fields[0].record->stored()) {
        auto format = storedFormat(batch.name);
        batch.bootstrapStoredDictionary = format.codec == StoredChunkFormat::ZSTD && format.dictionaryBytes
            && !storedDictionaries.hasDictionary(batch.name, format);
        if (batch.bootstrapStoredDictionary) batch.cost += StoredChunkCompressor::dictionaryTrainingBytes(format);
        std::string_view resource = batch.name;
        Signal::emit("storedFieldsMergePlan", &resource, &batch.cost, &batch.bootstrapStoredDictionary);
      }
      batch.streams = estimateStreams(batch.fields);
      batch.body = [this](MergeAdmissionDriver& driver, MergeAdmissionDriver::Batch& current,
                          MergeAdmissionDriver::BatchAdmission& admission) {
        mergeField(*current.space, current, driver, admission);
      };
      batches.push_back(std::move(batch));
    }
  }

  static uint64_t estimateOutputBytes(std::span<const std::shared_ptr<SegmentCore>> cores) {
    uint64_t total = 0;
    for (const auto& core : cores) {
      uint64_t bytes = core->sizeInBytes();
      total = bytes > std::numeric_limits<uint64_t>::max() - total
          ? std::numeric_limits<uint64_t>::max() : total + bytes;
    }
    return total;
  }

  static bool hasOneDimensionalPoints(FieldType::Type type, int32_t flags) {
    return FieldType::isNumericColumn(type) && (flags & FieldType::INDEX_RANGE) != 0;
  }

  static bool hasGeoPoints(FieldType::Type type, int32_t flags) {
    return FieldType::usesGeoPoints(type) && (flags & FieldType::INDEX_RANGE) != 0;
  }

  static bool hasRangePoints(FieldType::Type type, int32_t flags) {
    return type == FieldType::INTERVAL && (flags & FieldType::INDEX_RANGE) != 0;
  }

  static bool hasLiveFieldValues(const MergeFieldInfo& field) {
    const auto& seg = *field.seg;
    // Indexed terms without a column also write row presence. Text records it
    // with the norms, including rows whose analysis produced no terms.
    if (seg.numLive == 0) return false;
    int32_t docsWithField = field.record->docsWithField;
    // If there are more populated rows than deletes, at least one survives.
    if (docsWithField > seg.postingsReader->maxDoc() - seg.numLive) return true;

    DocsReader docs(*seg.postingsReader, *field.record);
    assert(docs.bitset());
    auto rows = docs.bitmapIterator();
    for (int32_t row = rows.next(); row != screaming::BitSet::END; row = rows.next()) {
      if (!seg.remapDocId(row).second) return true;
    }
    return false;
  }

  static void batchTypeAndFlags(std::span<const MergeFieldInfo> fields, FieldType::Type& type, int32_t& allFlags) {
    type = FieldType::Type::NONE;
    allFlags = 0;
    bool allIndexed = true;
    for (const auto& field : fields) {
      if (type == FieldType::Type::NONE) {
        type = field.record->type;
      }
      allFlags |= field.record->flags;
      if (field.record->numValues != 0 && !(field.record->flags & FieldType::INDEX_DOCS)) allIndexed = false;
    }
    // Numeric postings are an optional complete acceleration of the column.
    // A mode change can leave inputs without postings; their values must not
    // disappear behind a partial dictionary. Keep the merged column instead.
    // TODO: take the merged index structures from the current schema instead
    // of the inputs' flags. Today postings drop on mixed inputs (none -> match
    // never takes effect for merged data) while points are synthesized from
    // the column (range -> none never takes effect). Building postings from
    // the column as synthesizePointRun does for points would let index mode
    // changes converge in both directions.
    if (FieldType::storage(type) == FieldType::Storage::INT64 && !allIndexed) {
      allFlags &= ~FieldType::INDEX_DOCS_FREQS_POSITIONS;
    }
  }

  int64_t estimateCost(const Space& space, std::span<const MergeFieldInfo> fields) const {
    assert(!fields.empty());
    if (fields[0].record->stored()) {
      StoredChunkFormat format = storedFormat(std::string_view(fields[0].record->name));
      int64_t maxChunkBytes = format.chunkTarget;
      for (const auto& field : fields) {
        maxChunkBytes = std::max(
            maxChunkBytes,
            field.record->stored()->maxChunkBytes);
      }
      // Stored-field merge processes one source segment at a time, also
      // under a reorder (which adds its scratch).  The value-scaled buffers
      // are: source decompressed chunk (the largest of any source's format),
      // writer per-doc staging, writer chunk body, writer assembled
      // uncompressed chunk, and compression output.  LIGHT_BYTES covers fixed
      // stream/mono scratch, the small compress-bound overhead above 1x and a
      // ZSTD source's decompression context; a ZSTD output adds its
      // compression context.
      return MergeCostModel::storedFieldsBytes(maxChunkBytes)
          + StoredChunkCompressor::contextBytes(format, maxChunkBytes)
          + (reorder ? MergeCostModel::reorderStoredBytes(root.maxDoc, reorderStoredRamBytes) : 0);
    }

    FieldType::Type type;
    int32_t allFlags;
    batchTypeAndFlags(fields, type, allFlags);
    auto storage = FieldType::storage(type);

    int64_t numValues = 0;
    int64_t docsWithField = 0;
    int64_t totalTermFreq = 0;
    int64_t synthesizedPointValues = 0;
    bool ordColumn = true;
    bool replay = false;
    int64_t maxSynthesizedRun = 0;
    for (const auto& field : fields) {
      ordColumn = ordColumn && mergesOrdColumn(*field.record);
      replay = replay || replaysOrdColumn(*field.record);
      docsWithField += field.record->docsWithField;
      auto values = field.record->numValues;
      numValues += values;
      totalTermFreq += field.record->indexedTotals().sumTotalTermFreq;
      if (!field.record->points()) {
        synthesizedPointValues += values;
        maxSynthesizedRun = std::max(maxSynthesizedRun, values);
      }
    }
    // A reorder pools every point to re-sort it, draining one source run at
    // a time (a synthesized run is held while it drains).
    if (reorder) synthesizedPointValues = numValues + maxSynthesizedRun;
    // Reorder scratch: buffered postings of the largest term (indexed fields),
    // a norm per merged doc (text) or a value rank per merged doc (columns).
    int64_t maxDoc = root.maxDoc;
    int64_t reorderBytes = 0;
    if (reorder) {
      if (allFlags & FieldType::INDEX_DOCS) {
        // The largest term's docs, bounded by the docs with the field. A
        // unique id has at most one doc per source (older copies are
        // deleted), so its terms buffer a handful of entries.
        int64_t termDocs = std::min(docsWithField, maxDoc);
        if (type == FieldType::Type::ID) termDocs = std::min(termDocs, (int64_t)fields.size());
        reorderBytes += MergeCostModel::reorderTermBytes(termDocs, totalTermFreq,
            FieldType::hasPositions(allFlags), reorderPositionsWindowBytes);
      }
      // A norm per merged doc (text) or a source value rank per merged doc
      // (columns). An indexed field without a column uses no ranks; its
      // merged docs-with-field bitset (mergeDocsWithField, maxDoc / 8 bytes)
      // fits in this charge.
      reorderBytes += maxDoc * (type == FieldType::Type::TEXT
          ? MergeCostModel::REORDER_NORM_BYTES : MergeCostModel::REORDER_RANK_BYTES);
    }
    // Indexes rebuilt beside the values: points, and a root id dictionary's
    // filter, which a staged charge covers again while it lives.
    int64_t rebuiltBytes = hasOneDimensionalPoints(type, allFlags)
        ? MergeCostModel::pointsBytes((int64_t)fields.size(), numValues,
                                      synthesizedPointValues)
        : hasGeoPoints(type, allFlags)
          ? MergeCostModel::geoPointsBytes(numValues)
          : hasRangePoints(type, allFlags)
            ? MergeCostModel::rangePointsBytes(numValues) : 0;
    if (type == FieldType::ID && space.ordinal == SpaceOrdinal::ROOT) {
      rebuiltBytes += (int64_t)IdFilter::buildBytes(postingsWriter.idFilterOptions, (uint64_t)space.maxDoc);
    }

    if (storage == FieldType::Storage::TERMS && (allFlags & FieldType::INDEX_DOCS) != 0
        && ordColumn) {
      // Multi-valued columns are replayed from the source columns and hold
      // only per-source term ord maps.
      if (replay) {
        int64_t mapBytes = 0;
        for (const auto& field : fields) {
          mapBytes += (field.record->indexedTotals().numTerms + 1) * sizeof(uint32_t);
        }
        // Mapped source runs stream directly; only maps and codec plans grow.
        int64_t blocks = (numValues + OrdColumnFormat::BLOCK_SIZE - 1) / OrdColumnFormat::BLOCK_SIZE;
        return mapBytes + (int64_t)fields.size() * sizeof(std::vector<uint32_t>)
            + blocks * (2 * sizeof(OrdColumnFormat::PredictedBlockPlan))
            + MergeCostModel::LIGHT_BYTES + rebuiltBytes + reorderBytes;
      }
      // Single-valued columns hold the term-order -> doc-order transposition
      // in RAM until the postings pass finishes: OrdCollector's
      // ords[mergedMaxDoc] (int32).
      return (int64_t)space.maxDoc * 4
          + MergeCostModel::LIGHT_BYTES + rebuiltBytes + reorderBytes;
    }
    if (storage == FieldType::Storage::TEXT && (allFlags & FieldType::INDEX_DOCS) != 0) {
      // Text postings stream. What accumulates is the norms build (roughly one
      // byte per doc-with-field plus its DocStream).
      return docsWithField * 2 + MergeCostModel::LIGHT_BYTES + rebuiltBytes + reorderBytes;
    }
    if (storage == FieldType::Storage::INT64) {
      rebuiltBytes += NumColumnWriter::indexBufferBytes(numValues, true,
          IntColWriter::writesLeafSums(type, allFlags));
      if (type == FieldType::INTERVAL || std::ranges::any_of(fields, [](const auto& field) {
            return (bool)field.record->endValueRanks();
          })) {
        rebuiltBytes += NumColumnWriter::indexBufferBytes(docsWithField, false, false);
      }
    }
    // Int/str/vector columns and stored fields stream through fixed block buffers.
    return MergeCostModel::LIGHT_BYTES + rebuiltBytes + reorderBytes;
  }

  // In postings and values processed. A merged term is a heap step over the
  // sources plus per-term encoding, worth many postings.
  static int64_t estimateWork(std::span<const MergeFieldInfo> fields) {
    constexpr int64_t TERM_WORK = 16;
    int64_t work = 0;
    for (const auto& field : fields) {
      const auto& info = *field.record;
      int64_t fieldWork = info.docsWithField;
      fieldWork = std::max(fieldWork, info.numValues);
      if (const auto* stored = info.stored()) fieldWork = std::max<int64_t>(fieldWork, stored->numChunks);
      const auto& totals = info.indexedTotals();
      work += totals.numTerms * TERM_WORK;
      fieldWork = std::max(fieldWork, totals.sumTotalTermFreq);
      work += fieldWork;
    }
    return work;
  }

  static int32_t estimateStreams(std::span<const MergeFieldInfo> fields) {
    assert(!fields.empty());
    if (fields[0].record->stored()) {
      return MergeCostModel::STORED_STREAMS;
    }

    FieldType::Type type;
    int32_t allFlags;
    batchTypeAndFlags(fields, type, allFlags);
    auto storage = FieldType::storage(type);

    if (storage == FieldType::Storage::TERMS && (allFlags & FieldType::INDEX_DOCS) != 0) {
      return MergeCostModel::ORD_COL_STREAMS;
    }
    if (storage == FieldType::Storage::TEXT && (allFlags & FieldType::INDEX_DOCS) != 0) {
      return MergeCostModel::TEXT_STREAMS;
    }
    if ((storage == FieldType::Storage::TERMS || storage == FieldType::Storage::VECTOR)
        && (allFlags & FieldType::INDEX_DOCS) == 0) {
      return MergeCostModel::STR_COL_STREAMS;
    }
    return MergeCostModel::INT_COL_STREAMS
        + (hasOneDimensionalPoints(type, allFlags)
           ? MergeCostModel::POINTS_STREAMS
           : hasGeoPoints(type, allFlags) || hasRangePoints(type, allFlags)
             ? MergeCostModel::GEO_POINTS_STREAMS : 0);
  }

  // Helper to build mapping from old doc IDs to new doc IDs for a segment, accounting for deletes
  // Returns a vector where vector[oldDocId] = newDocId, or -1 if deleted.
  // This is still 0 based, so add the base in both cases.
  static void buildDocIdMapping(int32_t maxDoc, const LiveDocs* liveDocs, std::vector<int32_t>& target) {
    if (liveDocs == nullptr) return;
    assert(liveDocs->size() == maxDoc); // make sure this is the right liveDocs for the segment.
    target.resize(maxDoc);
    int32_t newDocId = 0;
    const FixedBitSet& bitset = liveDocs->bitset();
    for (int32_t oldDocId = 0; oldDocId < maxDoc; oldDocId++) {
      if (bitset.get(oldDocId)) {
        target[oldDocId] = newDocId++;
      } else {
        target[oldDocId] = -1; // Document is deleted
      }
    }
    assert(newDocId == liveDocs->numLive()); // Make sure we got the right number of live documents
  }

  void writeRootVersions() {
    PostingsWriter::VersionRunsWriter versions(postingsWriter);
    if (reorder) {
      writeReorderedVersions(versions);
      versions.finish();
      return;
    }
    for (size_t i = 0; i < root.segs.size(); i++) {
      const auto& seg = root.segs[i];
      VersionRuns::Iterator runs(seg.postingsReader->core().versionRuns());
      VersionRun current, next;
      if (seg.remap.empty()) {
        while (runs.next(current)) versions.add((uint32_t)seg.base + current.firstDocId, current.version);
        continue;
      }
      if (!runs.next(current)) continue;
      for (;;) {
        bool haveNext = runs.next(next);
        int32_t end = haveNext ? (int32_t)next.firstDocId : seg.postingsReader->maxDoc();
        int32_t first = (int32_t)current.firstDocId;
        if (seg.remap[first] == -1) first = root.liveDocs[i]->bitset().nextSetBit(first + 1, end);
        if (first < end) versions.add((uint32_t)(seg.base + seg.remap[first]), current.version);
        if (!haveNext) break;
        current = next;
      }
    }
    versions.finish();
  }

  // Chooses the merged root doc order. A producer returns newToOld (every
  // live root doc once, packed as sourceOf/localOf) or nothing to keep the
  // concatenation order; it may charge its scratch to reorderGuard. The
  // shared step below checks the order and applies it. The index sort is the
  // only producer today.
  void planReorder() {
    if (root.maxDoc > 0 && reorderable()) applyOrder(indexSortOrder());
    Signal::emit("mergeReorder", &reorder);
  }

  // A reorder moves root docs only. A child space's rows follow their
  // owners as parent-major families, so reordering the root would also
  // have to move every child family as a block (and keep ownership ends
  // monotone); until it does, merges with child spaces concatenate.
  bool reorderable() const {
    bool childSpaces = std::ranges::any_of(cores, [](const auto& core) { return core->spaces().size() > 1; });
    if (!childSpaces) return true;
    if (schema.indexSort) {
      std::string_view reason = "child_spaces";
      Signal::emit("mergeReorderSkipped", &reason);
    }
    return false;
  }

  // An order equal to concatenation (sorted as packed values) keeps the
  // ordinary merge. Otherwise every root source maps to absolute merged ids
  // (base 0, non-monotone remaps charged like the delete maps) and
  // reorderGuard keeps newToOld for the rest of the merge.
  void applyOrder(std::vector<uint64_t>&& order) {
    if (order.empty() || std::is_sorted(order.begin(), order.end())) {
      reorderGuard.release();
      return;
    }
    assert(order.size() == (size_t)root.maxDoc);
    newToOld = std::move(order);
    int64_t bytes = (int64_t)(newToOld.capacity() * sizeof(uint64_t));
    if (reorderGuard) reorderGuard.forceResize(bytes);
    else reorderGuard = ramBudget.forceAcquire(bytes);
    for (auto& seg : root.segs) {
      int32_t maxDoc = seg.postingsReader->maxDoc();
      if (seg.remap.empty()) reserveRowMap(seg.remap, maxDoc);
      seg.base = 0;
      seg.remap.assign((size_t)maxDoc, -1);
    }
    for (size_t n = 0; n < newToOld.size(); n++) {
      auto& seg = root.segs[sourceOf(newToOld[n])];
      assert(seg.remap[(size_t)localOf(newToOld[n])] == -1);
      seg.remap[(size_t)localOf(newToOld[n])] = (int32_t)n;
    }
    reorder = true;
  }

  // One live source doc and its current index sort key: the value flipped to
  // unsigned order (complemented when descending), so every order compares
  // keys ascending.
  struct SortKeyEntry {
    uint64_t key;
    uint32_t source;
    int32_t local;
  };

  // One sort key of every source doc, addressed by (source, local).
  struct SortKeyColumn {
    std::vector<std::vector<uint64_t>> keys;
    std::vector<std::vector<bool>> has;
    // False when a source holds the field under another type than the key
    // reads: its docs sort as missing, so the output is not in key order by
    // the merged column.
    bool exact = true;
  };

  // For a string sort key: per source, the place of each of its terms among
  // the terms of all sources, indexed by column ordinal (term ordinal + 1;
  // 0 is a doc without a value). One walk of the sources' term dictionaries,
  // no postings. Empty for a source without the field as an indexed string
  // column.
  std::vector<std::vector<uint32_t>> sortKeyOrdRanks(const std::string& field) {
    struct Source {
      TermsEnum tenum;
      size_t idx;
    };
    std::vector<std::vector<uint32_t>> ranks(root.segs.size());
    MemPool pool;
    std::vector<Source> sources;
    sources.reserve(root.segs.size());
    std::vector<Source*> live;
    for (auto& seg : root.segs) {
      const auto* info = seg.postingsReader->fieldInfo(field);
      if (info == nullptr || info->type != FieldType::STRING || !info->ordColumn() || !info->terms()) continue;
      ranks[(size_t)seg.ord].assign((size_t)info->indexedTotals().numTerms + 1, 0);
      sources.push_back(Source{TermsEnum(pool, *seg.postingsReader, *info), (size_t)seg.ord});
      if (sources.back().tenum.nextTerm()) live.push_back(&sources.back());
    }
    auto termCmp = [](const Source& a, const Source& b) {
      int cmp = b.tenum.term() <=> a.tenum.term();
      return cmp < 0 || (cmp == 0 && b.idx < a.idx);
    };
    IndirectPQ<Source, decltype(termCmp)> termPQ(live);
    char termBuf[PackedTerm::MAX_BYTES];
    uint32_t rank = 0;
    while (termPQ.size() > 0) {
      PackedTerm term(termBuf);
      termPQ.top().tenum.term().copyTo(term);
      rank++;
      do {
        Source& source = termPQ.top();
        ranks[source.idx][(size_t)source.tenum.ord() + 1] = rank;
        if (source.tenum.nextTerm()) termPQ.updateTop();
        else termPQ.removeTop();
      } while (termPQ.size() > 0 && termPQ.top().tenum.term() == term);
    }
    return ranks;
  }

  // Reads one key of the index sort for every source doc.
  SortKeyColumn loadSortKey(const IndexSortKey& sortKey) {
    SortKeyColumn out;
    bool strings = sortKey.order != IndexSortKey::Order::HILBERT
        && std::ranges::any_of(root.segs, [&](const auto& seg) {
             const auto* info = seg.postingsReader->fieldInfo(sortKey.field);
             return info != nullptr && info->type == FieldType::STRING;
           });
    std::vector<std::vector<uint32_t>> ordRanks;
    if (strings) ordRanks = sortKeyOrdRanks(sortKey.field);
    for (auto& seg : root.segs) {
      int32_t maxDoc = seg.postingsReader->maxDoc();
      auto& keys = out.keys.emplace_back((size_t)maxDoc);
      auto& has = out.has.emplace_back((size_t)maxDoc);
      IndexSortKeyCursor cursor(*seg.postingsReader, sortKey, strings ? &ordRanks[(size_t)seg.ord] : nullptr);
      out.exact = out.exact && cursor.exact();
      for (int32_t local = 0; local < maxDoc; local++) {
        if (auto key = cursor.key(local)) {
          keys[(size_t)local] = *key;
          has[(size_t)local] = true;
        }
      }
    }
    return out;
  }

  // Sorts entries by (key, source, local). (source, local) is unique, so the
  // comparison is a total order. Sources are usually sorted runs already:
  // when the entries form one ascending run nothing moves, and a few runs
  // are merged pairwise instead of sorted from scratch.
  static void sortKeyRun(std::span<SortKeyEntry> keyed) {
    auto less = [](const SortKeyEntry& a, const SortKeyEntry& b) {
      if (a.key != b.key) return a.key < b.key;
      return a.source != b.source ? a.source < b.source : a.local < b.local;
    };
    std::vector<size_t> bounds{0};
    constexpr size_t MAX_MERGE_RUNS = 64;
    for (size_t i = 1; i < keyed.size() && bounds.size() <= MAX_MERGE_RUNS; i++) {
      if (less(keyed[i], keyed[i - 1])) bounds.push_back(i);
    }
    if (bounds.size() > MAX_MERGE_RUNS) {
      std::sort(keyed.begin(), keyed.end(), less);
    } else if (bounds.size() > 1) {
      bounds.push_back(keyed.size());
      while (bounds.size() > 2) {
        std::vector<size_t> next{0};
        for (size_t r = 0; r + 1 < bounds.size(); r += 2) {
          if (r + 2 < bounds.size()) {
            std::inplace_merge(keyed.begin() + (ptrdiff_t)bounds[r], keyed.begin() + (ptrdiff_t)bounds[r + 1],
                               keyed.begin() + (ptrdiff_t)bounds[r + 2], less);
            next.push_back(bounds[r + 2]);
          } else {
            next.push_back(bounds[r + 1]);
          }
        }
        bounds = std::move(next);
      }
    }
  }

  // The index sort producer. Live docs sort by the schema's keys in turn:
  // the first key orders all of them, and each later key orders only the
  // runs the keys before it left tied, so one key column is held at a time.
  // Within a run, docs without the key go last (or first), and remaining
  // ties keep concatenation (source, then local) order.
  std::vector<uint64_t> indexSortOrder() {
    if (!schema.indexSort) return {};
    const auto& sortKeys = schema.indexSort->keys;
    int64_t totalLive = root.maxDoc;
    // Peak: the entries, their sort scratch and one key column; newToOld,
    // which stays, is smaller. Forced like the row maps: nothing of this
    // merge is in flight yet, which is when the admission driver forces its
    // head batch too, and the plan is back down to newToOld before the first
    // field batch asks for admission.
    reorderGuard = ramBudget.forceAcquire(MergeCostModel::indexSortPlanBytes(totalLive, sourceDocs()));

    std::vector<SortKeyEntry> entries;
    entries.reserve((size_t)totalLive);
    for (auto& seg : root.segs) {
      const LiveDocs* liveDocs = root.liveDocs[(size_t)seg.ord];
      const FixedBitSet* live = liveDocs ? &liveDocs->bitset() : nullptr;
      int32_t maxDoc = seg.postingsReader->maxDoc();
      for (int32_t local = 0; local < maxDoc; local++) {
        if (live != nullptr && !live->get(local)) continue;
        entries.push_back({0, (uint32_t)seg.ord, local});
      }
    }
    assert(entries.size() == (size_t)totalLive);

    // runEnd[i]: entry i is the last of a run the keys so far leave tied.
    std::vector<bool> runEnd(entries.size());
    if (!entries.empty()) runEnd.back() = true;
    sortedOutput = true;
    for (size_t k = 0; k < sortKeys.size(); k++) {
      SortKeyColumn column = loadSortKey(sortKeys[k]);
      sortedOutput = sortedOutput && column.exact;
      bool tied = false;
      for (size_t begin = 0; begin < entries.size();) {
        size_t end = begin;
        while (!runEnd[end]) end++;
        end++;
        if (end - begin > 1) {
          auto run = std::span<SortKeyEntry>(entries).subspan(begin, end - begin);
          auto valued = [&](const SortKeyEntry& e) { return (bool)column.has[e.source][(size_t)e.local]; };
          // Docs without the key form their own run, last or first.
          auto split = sortKeys[k].missingFirst
              ? std::stable_partition(run.begin(), run.end(), [&](const SortKeyEntry& e) { return !valued(e); })
              : std::stable_partition(run.begin(), run.end(), valued);
          size_t mid = (size_t)(split - run.begin());
          auto keyed = sortKeys[k].missingFirst ? run.subspan(mid) : run.first(mid);
          for (auto& e : keyed) e.key = column.keys[e.source][(size_t)e.local];
          sortKeyRun(keyed);
          if (mid > 0 && mid < run.size()) runEnd[begin + mid - 1] = true;
          size_t keyedBegin = begin + (size_t)(keyed.data() - run.data());
          for (size_t i = 1; i < keyed.size(); i++) {
            if (keyed[i].key != keyed[i - 1].key) runEnd[keyedBegin + i - 1] = true;
            else tied = true;
          }
          tied = tied || run.size() - keyed.size() > 1;
        }
        begin = end;
      }
      if (!tied) break;
    }
    std::vector<uint64_t> order;
    order.reserve((size_t)totalLive);
    for (const auto& entry : entries) {
      order.push_back((uint64_t)entry.source << 32 | (uint32_t)entry.local);
    }
    return order;
  }

  // Under a reorder the request-version runs follow the merged order (they
  // need not be monotone in version, only in doc id). Interleaving sources
  // breaks up their runs: in the worst case every merged doc starts a run,
  // and versions that stepped by one per doc in arrival order no longer form
  // the affine prefix VersionRuns answers birth() from arithmetically, so a
  // reordered segment's runs take more bytes and birth() decodes blocks
  // instead. That cost is the information itself: which request each doc
  // came from, about log2(requests) bits per doc once the order no longer
  // follows arrival. A window of docs that is mostly run starts is written
  // as one run per doc: blocks of consecutive starts store no start column,
  // which the few runs merged by an equal neighbor would otherwise cost
  // every block.
  static constexpr size_t DENSE_VERSION_WINDOW = 256;
  void writeReorderedVersions(PostingsWriter::VersionRunsWriter& versions) {
    std::vector<std::unique_ptr<VersionRuns::Cursor>> cursors;
    cursors.reserve(root.segs.size());
    for (auto& seg : root.segs) {
      cursors.push_back(std::make_unique<VersionRuns::Cursor>(seg.postingsReader->core().versionRuns()));
    }
    std::array<uint64_t, DENSE_VERSION_WINDOW> window;
    uint64_t last = 0;
    for (size_t first = 0; first < newToOld.size(); first += DENSE_VERSION_WINDOW) {
      size_t count = std::min(DENSE_VERSION_WINDOW, newToOld.size() - first);
      size_t starts = 0;
      for (size_t i = 0; i < count; i++) {
        size_t n = first + i;
        window[i] = cursors[sourceOf(newToOld[n])]->birth(localOf(newToOld[n]));
        starts += n == 0 || window[i] != (i ? window[i - 1] : last);
      }
      bool dense = starts * 2 > count;
      for (size_t i = 0; i < count; i++) {
        size_t n = first + i;
        if (n == 0 || dense || window[i] != last) versions.add((uint32_t)n, window[i], dense);
        last = window[i];
      }
    }
  }

  void addDocsFreq(TextWriter& textWriter, DocsFreqEnum& docsEnum, const Segment& seg) {
    for (;;) {
      int32_t docid = docsEnum.nextDoc();
      if (docid == INT_MAX) break;

      int mappedDoc = seg.remap.empty() ? docid : seg.remap[docid];
      if (mappedDoc == -1) {
        continue;
      }
      // termFreq() is 1 for DOCS-only fields, the real freq for DOCS_AND_FREQS.
      textWriter.addDoc(seg.base + mappedDoc, docsEnum.termFreq());
    }
  }

  void addDocsPos(TextWriter& textWriter, DocsPosEnum& docsEnum, const Segment& seg) {
    PosEnum positions(docsEnum);
    std::array<int32_t, Postings::DOCS_BLOCK_SIZE> mappedDocs;
    int32_t docid = docsEnum.nextDoc();
    while (docid != INT_MAX) {
      auto block = docsEnum.currentDocFreqBlock();
      int32_t blockCount = (int32_t) block.docs.size();
      assert(blockCount > 0);
      assert(block.tfreqs.size() == block.docs.size());

      bool allLive = true;
      if (seg.remap.empty()) {
        for (int32_t i = 0; i < blockCount; i++) {
          mappedDocs[(size_t) i] = seg.base + block.docs[(size_t) i];
        }
      } else {
        for (int32_t i = 0; i < blockCount; i++) {
          int32_t sourceDoc = block.docs[(size_t) i];
          int32_t mappedDoc = seg.remap[sourceDoc];
          if (mappedDoc == -1) {
            allLive = false;
            break;
          }
          mappedDocs[(size_t) i] = seg.base + mappedDoc;
        }
      }

      if (allLive) {
        positions.beginPositionDeltaBatch(blockCount);
        textWriter.addDocsWithPositions(
            std::span<const int32_t>(mappedDocs.data(), (size_t) blockCount),
            block.tfreqs,
            [&](int64_t maxCount) {
              return positions.nextPositionDeltaBatchSpan(maxCount);
            });
        docid = docsEnum.nextDoc();
        continue;
      }

      // A block containing any delete retains the doc-scoped path so skipped
      // tfs continue through the existing deferred position repair.
      for (int32_t i = 0; i < blockCount; i++) {
        assert(docid == block.docs[(size_t) i]);
        int32_t mappedDoc = seg.remap[docid];
        if (mappedDoc != -1) {
          int32_t newDocid = seg.base + mappedDoc;
          int32_t tf = docsEnum.termFreq();
          textWriter.startDoc(newDocid);
          positions.startPositions();
          for (;;) {
            auto deltas = positions.nextPositionDeltaSpan();
            if (deltas.empty()) break;
            textWriter.appendPositionDeltas(deltas);
          }
          textWriter.endDoc(newDocid, tf);
        }
        docid = docsEnum.nextDoc();
      }
    }
  }

  // Add docs and ordinals from the provided postings enum (for string columns,
  // record ord in docToOrd for each doc, to be written later).
  void addDocsOrds(TextWriter& textWriter, DocsOnlyEnum& docsEnum, const Segment& seg,
                   OrdCollector& docToOrd, int64_t ord) {
    assert(ord > 0 && ord <= INT32_MAX);
    for(;;) {
      int32_t docid = docsEnum.nextDoc();
      if (docid == INT_MAX) break;

      // predictable branch for deleted vs not
      int mappedDoc = seg.remap.empty() ? docid : seg.remap[docid];
      if (mappedDoc == -1) {
        continue; // Document is deleted
      }
      int32_t newDocid = seg.base + mappedDoc;

      docToOrd.add(newDocid, (uint32_t)ord);
      textWriter.addDoc(newDocid, 1);  // DOCS-only string column: no positions to copy
    }
  }

  void buildMergedNorms(std::span<MergeFieldInfo*> compactFields, Stream& normBytes,
                        DocStream& normDocs, int32_t& docsWithNorms, MemPool& pool) {
    docsWithNorms = 0;
    if (reorder) {
      // Scatter each source's norms by merged id (-1: none), then write them
      // in merged order.
      std::vector<int16_t> norms((size_t)root.maxDoc, -1);
      for (auto* field : compactFields) {
        auto& seg = *field->seg;
        NormsReader reader(*seg.postingsReader, *field->record);
        NormsReader::Iterator iter(reader);
        for (int32_t localId = iter.next(); localId != NormsReader::ENDDOC; localId = iter.next()) {
          int32_t mapped = seg.remap[(size_t)localId];
          if (mapped >= 0) norms[(size_t)mapped] = (int16_t)iter.value();
        }
      }
      for (int32_t doc = 0; doc < (int32_t)norms.size(); doc++) {
        if (norms[(size_t)doc] < 0) continue;
        normBytes.writeByte(pool, (uint8_t)norms[(size_t)doc]);
        normDocs.addDoc(pool, doc);
        docsWithNorms++;
      }
      return;
    }
    for (auto* field : compactFields) {
      auto& seg = *field->seg;
      NormsReader reader(*seg.postingsReader, *field->record);
      NormsReader::Iterator iter(reader);
      for (int32_t localId = iter.next(); localId != NormsReader::ENDDOC; localId = iter.next()) {
        auto [mappedDoc, isDeleted] = seg.remapDocId(localId);
        if (isDeleted) {
          continue;
        }
        normBytes.writeByte(pool, iter.value());
        normDocs.addDoc(pool, mappedDoc);
        docsWithNorms++;
      }
    }
  }

  struct TermRangePlan {
    std::optional<std::string> lower;
    std::optional<std::string> upper;
    uint64_t bytes = 0;  // source postings bytes of the range's terms
  };

  // The coordinator holds the merged norms until stitch. Range term blocks are
  // charged by the ranges as they grow, then handed to the coordinator.
  int64_t partitionCoordinatorCost(std::span<MergeFieldInfo*> fields) const {
    int64_t docsWithField = 0;
    for (const auto* field : fields) docsWithField += field->record->docsWithField;
    int64_t reorderNorms = reorder
        ? (int64_t)root.maxDoc * MergeCostModel::REORDER_NORM_BYTES : 0;
    return docsWithField * 2 + reorderNorms;
  }

  static int64_t sourceTermBlocks(std::span<MergeFieldInfo*> fields) {
    int64_t blocks = 0;
    for (const auto* field : fields) {
      blocks += field->record->termBlockCount();
    }
    return blocks;
  }

  // Planning samples every stride-th block, starting at each run's first block.
  static int32_t termPlanStride(std::span<MergeFieldInfo*> fields) {
    int64_t blocks = sourceTermBlocks(fields);
    return (int32_t) std::max<int64_t>(
        1, (blocks + MergeCostModel::MAX_TERM_PLAN_SAMPLES - 1)
               / MergeCostModel::MAX_TERM_PLAN_SAMPLES);
  }

  // Planning copies the first term from each sampled block.
  static int64_t termPlanCost(std::span<MergeFieldInfo*> fields) {
    int64_t stride = termPlanStride(fields);
    int64_t samples = 0;
    int64_t keyBytes = 0;
    for (const auto* field : fields) {
      const auto* terms = field->record->terms();
      if (!terms) continue;
      auto blocks = field->record->termBlockCount();
      auto sampled = TermsEnum::sampleCount(terms->runs, blocks, (int32_t)stride);
      samples += sampled;
      keyBytes += (int64_t)((__int128)terms->dictionaryBytes * sampled
          / ((int64_t)blocks * Postings::TERMS_BLOCK_SIZE));
    }
    return MergeCostModel::termPlanBytes(samples) + keyBytes;
  }

  // Range count follows source posting bytes, not the indexing RAM cap, with a
  // ceiling derived from this merge's size-scaled stream budget (an explicit
  // setting can only lower it).  Range docs and positions stream directly to
  // checked-out segment files; only term blocks remain buffered so stitch()
  // can preserve the reader invariant that every range's termsBase shares the
  // block-index stream's file.
  std::optional<std::vector<TermRangePlan>> planTermRanges(
      std::span<MergeFieldInfo*> compactFields, MemPool& pool) {
    struct WeightedTerm {
      size_t block;
      uint64_t bytes;
    };

    int64_t sourceTerms = 0;
    for (auto* field : compactFields) {
      sourceTerms += field->record->indexedTotals().numTerms;
    }
    int64_t minimumPartitionBlocks =
        (sourceTerms + Postings::TERMS_BLOCK_SIZE - 1) / Postings::TERMS_BLOCK_SIZE + 1;
    if (minimumPartitionBlocks > (int64_t) Postings::MAX_TERM_BLOCKS) return std::nullopt;

    int32_t stride = termPlanStride(compactFields);
    std::vector<TermsEnum::BlockEstimate> sourceBlocks;
    sourceBlocks.reserve((size_t) (minimumPartitionBlocks / stride) + compactFields.size());
    for (auto* field : compactFields) {
      if (!field->record->terms()) continue;
      TermsEnum terms(pool, *field->seg->postingsReader, *field->record);
      for (auto& block : terms.estimateTermBlocks(stride)) sourceBlocks.push_back(std::move(block));
    }
    if (sourceBlocks.empty()) return std::nullopt;

    std::vector<WeightedTerm> weighted;
    weighted.reserve(sourceBlocks.size());
    for (size_t i = 0; i < sourceBlocks.size(); i++) {
      weighted.push_back({i, sourceBlocks[i].bytes});
    }
    auto termFor = [&](const WeightedTerm& entry) -> const std::string& {
      return sourceBlocks[entry.block].firstTerm;
    };

    std::sort(weighted.begin(), weighted.end(), [&](const WeightedTerm& a, const WeightedTerm& b) {
      return termFor(a) < termFor(b);
    });
    size_t out = 0;
    for (size_t i = 0; i < weighted.size(); i++) {
      WeightedTerm& entry = weighted[i];
      if (out != 0 && termFor(weighted[out - 1]) == termFor(entry)) {
        uint64_t& bytes = weighted[out - 1].bytes;
        bytes = UINT64_MAX - bytes < entry.bytes ? UINT64_MAX : bytes + entry.bytes;
      } else {
        if (out != i) weighted[out] = entry;
        out++;
      }
    }
    weighted.resize(out);

    uint64_t totalBytes = 0;
    for (const auto& entry : weighted) {
      totalBytes = UINT64_MAX - totalBytes < entry.bytes
          ? UINT64_MAX : totalBytes + entry.bytes;
    }
    if (totalBytes < (uint64_t) termPartitionMinBytes || totalBytes == 0) {
      return std::nullopt;
    }

    int32_t maxRanges = MergeCostModel::maxTermRangesForStreams(streamBudget);
    if (termPartitionMaxRanges != MergeCostModel::DERIVED_TERM_RANGES) {
      maxRanges = std::min(maxRanges, termPartitionMaxRanges);
    }
    uint64_t quotient = totalBytes / (uint64_t) termPartitionMinRangeBytes;
    int32_t desiredRanges = (int32_t) std::min<uint64_t>(
        (uint64_t) maxRanges, std::max<uint64_t>(2, quotient));

    auto buildPlan = [&](int32_t rangeTarget) {
      std::vector<std::string> splits;
      splits.reserve((size_t) rangeTarget - 1);
      uint64_t accumulated = 0;
      int32_t nextCut = 1;
      for (const auto& entry : weighted) {
        const std::string& term = termFor(entry);
        while (nextCut < rangeTarget
               && accumulated >= (totalBytes / (uint64_t) rangeTarget) * (uint64_t) nextCut) {
          if (splits.empty() || splits.back() != term) {
            splits.push_back(term);
          }
          nextCut++;
        }
        accumulated = UINT64_MAX - accumulated < entry.bytes
            ? UINT64_MAX : accumulated + entry.bytes;
      }
      if (splits.empty()) return std::vector<TermRangePlan>{};

      std::vector<TermRangePlan> plan(splits.size() + 1);
      for (size_t i = 0; i < plan.size(); i++) {
        if (i != 0) plan[i].lower = splits[i - 1];
        if (i < splits.size()) plan[i].upper = splits[i];
      }
      int64_t range = 0;
      for (const auto& entry : weighted) {
        const std::string& term = termFor(entry);
        range = screaming::gallopLowerBound(range, splits.size(), true,
            [&](int64_t i) { return term < splits[(size_t)i]; });
        uint64_t& bytes = plan[(size_t)range].bytes;
        bytes = UINT64_MAX - bytes < entry.bytes ? UINT64_MAX : bytes + entry.bytes;
      }
      return plan;
    };

    std::vector<TermRangePlan> plan = buildPlan(desiredRanges);
    if (plan.size() < 2) return std::nullopt;

    int64_t worstBlocks = (sourceTerms + Postings::TERMS_BLOCK_SIZE - 1)
        / Postings::TERMS_BLOCK_SIZE + (int64_t) plan.size() - 1;
    if (worstBlocks > (int64_t) Postings::MAX_TERM_BLOCKS) return std::nullopt;
    return plan;
  }

  // One term's postings across all sources under a reorder: source runs are
  // monotone in local ids but not in merged ids, so the docs (with their tfs
  // and positions) are gathered, sorted by merged id and then written.
  //
  // Docs and tfs are bounded by the merged doc count. Positions are not (a
  // frequent term in long documents), so a term whose positions exceed the
  // window goes in merged-doc windows: one pass collects every doc and tf,
  // then each window [lo, hi) of merged docs whose positions fit walks the
  // sources' postings again and copies only its docs' positions, straight
  // into slots laid out from the known tfs.
  struct ReorderedPostings {
    struct Source {
      TermsEnum::PostingsState state;
      const Segment* seg;
    };
    std::vector<Source> sources;
    std::vector<int32_t> docs;
    std::vector<int32_t> tfs;
    std::vector<int64_t> posStarts;  // by entry, into deltas
    std::vector<int32_t> deltas;
    std::vector<uint64_t> keys;      // merged doc << 32 | entry
    std::vector<uint64_t> scratch;   // radix sort buffer
    int64_t windowPositions;
    int32_t maxDoc;
    // Test seam totals: windowed terms, windows, and the most positions held.
    int64_t windowedTerms = 0;
    int64_t windows = 0;
    int64_t peakPositions = 0;

    ReorderedPostings(int64_t windowPositions, int32_t maxDoc)
        : windowPositions(std::max<int64_t>(1, windowPositions)), maxDoc(maxDoc) {}

    void add(int32_t doc, int32_t tf) {
      keys.push_back((uint64_t)(uint32_t)doc << 32 | (uint32_t)docs.size());
      docs.push_back(doc);
      tfs.push_back(tf);
    }

    void reserve(int64_t docFreq) {
      docs.reserve((size_t)docFreq);
      tfs.reserve((size_t)docFreq);
      keys.reserve((size_t)docFreq);
    }

    // Keys sort by merged doc, unique within a term. Large terms take an LSD
    // radix sort over the doc bits, small ones a plain sort.
    void sortKeys() {
      if (keys.size() < 256) {
        std::sort(keys.begin(), keys.end());
        return;
      }
      int docBits = std::bit_width((uint32_t)maxDoc);
      scratch.resize(keys.size());
      for (int shift = 32; shift < 32 + docBits; shift += 8) {
        std::array<size_t, 257> counts{};
        for (uint64_t key : keys) counts[((key >> shift) & 0xFF) + 1]++;
        for (size_t i = 0; i < 256; i++) counts[i + 1] += counts[i];
        for (uint64_t key : keys) scratch[counts[(key >> shift) & 0xFF]++] = key;
        keys.swap(scratch);
      }
    }

    static uint32_t entryOf(uint64_t key) { return (uint32_t)key; }

    template<DocsEnumTier Tier>
    void gatherDocs(BasicDocsEnum<Tier>& docsEnum, const Segment& seg) {
      for (int32_t doc = docsEnum.nextDoc(); doc != INT_MAX; doc = docsEnum.nextDoc()) {
        int32_t mapped = seg.remap[(size_t)doc];
        if (mapped != -1) add(mapped, docsEnum.termFreq());
      }
    }

    // Copies one source's positions of the docs in [lo, hi) into their
    // slots; entry numbers follow the gather order.
    void copyPositions(const Source& source, uint32_t& entry, int32_t lo, int32_t hi) {
      DocsPosEnum docsEnum(source.state);
      PosEnum positions(docsEnum);
      for (int32_t doc = docsEnum.nextDoc(); doc != INT_MAX; doc = docsEnum.nextDoc()) {
        int32_t mapped = source.seg->remap[(size_t)doc];
        if (mapped == -1) continue;
        uint32_t index = entry++;
        if (mapped < lo || mapped >= hi) continue;
        int32_t* out = deltas.data() + posStarts[index];
        positions.startPositions();
        for (;;) {
          auto span = positions.nextPositionDeltaSpan();
          if (span.empty()) break;
          out = std::copy(span.begin(), span.end(), out);
        }
        assert(out == deltas.data() + posStarts[index] + tfs[index]);
      }
    }

    // A term without positions: the key carries the merged doc, so only a
    // term frequency per entry is kept beside it (none for a docs-only
    // field). Buffers are reserved from the sources' document frequencies;
    // onDoc sees every surviving doc in source order.
    template<DocsEnumTier Tier, class OnDoc>
    void writeDocs(TextWriter& textWriter, OnDoc&& onDoc) {
      constexpr bool freqs = Tier != DocsEnumTier::DOCS;
      int64_t df = 0;
      for (const auto& source : sources) df += source.state.docFreq;
      keys.reserve((size_t)df);
      if constexpr (freqs) tfs.reserve((size_t)df);
      for (const auto& source : sources) {
        BasicDocsEnum<Tier> docsEnum(source.state);
        for (int32_t doc = docsEnum.nextDoc(); doc != INT_MAX; doc = docsEnum.nextDoc()) {
          int32_t mapped = source.seg->remap[(size_t)doc];
          if (mapped == -1) continue;
          onDoc(mapped);
          keys.push_back((uint64_t)(uint32_t)mapped << 32 | (uint32_t)keys.size());
          if constexpr (freqs) tfs.push_back(docsEnum.termFreq());
        }
      }
      sortKeys();
      for (uint64_t key : keys) {
        textWriter.addDoc((int32_t)(key >> 32), freqs ? tfs[entryOf(key)] : 1);
      }
    }

    void writePositions(TextWriter& textWriter) {
      int64_t df = 0;
      int64_t ttf = 0;
      for (const auto& source : sources) {
        df += source.state.docFreq;
        ttf += source.state.totalTermFreq;
      }
      reserve(df);
      posStarts.reserve((size_t)df);
      if (ttf <= windowPositions) {
        // One pass: positions travel with their doc.
        deltas.reserve((size_t)ttf);
        for (const auto& source : sources) gatherWithPositions(source);
        peakPositions = std::max(peakPositions, (int64_t)deltas.size());
        sortKeys();
        for (uint64_t key : keys) writePositionsDoc(textWriter, entryOf(key));
        return;
      }
      // Windowed: every window re-walks the term's postings in every source
      // (decoding docs and skipping other windows' positions), so this path
      // costs windows x docFreq doc decodes plus one read of each position.
      // Only terms whose positions exceed the window take it.
      windowedTerms++;
      for (const auto& source : sources) {
        DocsPosEnum docsEnum(source.state);
        gatherDocs(docsEnum, *source.seg);
      }
      sortKeys();
      posStarts.resize(docs.size());
      for (size_t at = 0; at < keys.size();) {
        // The window: the next docs in merged order whose positions fit
        // (always at least one doc). Only its entries get slots.
        size_t end = at;
        int64_t positions = 0;
        while (end < keys.size()) {
          int32_t tf = tfs[entryOf(keys[end])];
          if (end > at && positions + tf > windowPositions) break;
          posStarts[entryOf(keys[end])] = positions;
          positions += tf;
          end++;
        }
        int32_t lo = docs[entryOf(keys[at])];
        int32_t hi = docs[entryOf(keys[end - 1])] + 1;
        deltas.resize((size_t)positions);
        uint32_t entry = 0;
        for (const auto& source : sources) copyPositions(source, entry, lo, hi);
        assert(entry == docs.size());
        windows++;
        peakPositions = std::max(peakPositions, positions);
        for (size_t k = at; k < end; k++) writePositionsDoc(textWriter, entryOf(keys[k]));
        at = end;
      }
    }

    void gatherWithPositions(const Source& source) {
      DocsPosEnum docsEnum(source.state);
      PosEnum positions(docsEnum);
      for (int32_t doc = docsEnum.nextDoc(); doc != INT_MAX; doc = docsEnum.nextDoc()) {
        int32_t mapped = source.seg->remap[(size_t)doc];
        if (mapped == -1) continue;
        add(mapped, docsEnum.termFreq());
        posStarts.push_back((int64_t)deltas.size());
        positions.startPositions();
        for (;;) {
          auto span = positions.nextPositionDeltaSpan();
          if (span.empty()) break;
          deltas.insert(deltas.end(), span.begin(), span.end());
        }
      }
    }

    void writePositionsDoc(TextWriter& textWriter, uint32_t i) {
      textWriter.startDoc(docs[i]);
      textWriter.appendPositionDeltas(std::span<const int32_t>(
          deltas.data() + posStarts[i], (size_t)tfs[i]));
      textWriter.endDoc(docs[i], tfs[i]);
    }

    // After each term. Ordinary terms keep their capacity; a large term's
    // buffers go back.
    void reset() {
      constexpr size_t RETAIN_ENTRIES = 1 << 16;
      bool release = keys.capacity() > RETAIN_ENTRIES || deltas.capacity() > 4 * RETAIN_ENTRIES;
      auto drop = [release](auto& v) {
        if (release) std::decay_t<decltype(v)>().swap(v);  // frees; v = {} keeps capacity
        else v.clear();
      };
      drop(docs);
      drop(tfs);
      drop(keys);
      drop(scratch);
      drop(posStarts);
      drop(deltas);
      sources.clear();
    }
  };

  struct NoTermHook {
    void operator()() const {}
  };

  // onTerm runs after each merged term is written.
  template<DocsEnumTier Tier, bool Array = false, typename OnTerm = NoTermHook>
  void mergeTermsTier(TextWriter& textWriter, std::span<MergeFieldInfo*> compactFields,
                      OrdCollector* ordCollector, const std::optional<std::string>& lower,
                      const std::optional<std::string>& upper, MemPool& pool,
                      std::vector<std::vector<uint32_t>>* ordMaps = nullptr,
                      OnTerm onTerm = {}) {
    struct TermsEnumIdx {
      TermsEnum tenum;
      size_t idx;
      // tenum.termPrefixKey(), refreshed whenever tenum moves: most queue
      // comparisons are decided by it without touching the terms.
      unsigned __int128 key = 0;
    };
    std::vector<TermsEnumIdx> tenums;
    tenums.reserve(compactFields.size());
    std::vector<TermsEnumIdx*> tenumPtrs;
    tenumPtrs.reserve(compactFields.size());

    for (size_t idx = 0; idx < compactFields.size(); idx++) {
      auto* field = compactFields[idx];
      tenums.emplace_back(TermsEnumIdx{
          TermsEnum(pool, *field->seg->postingsReader, *field->record), idx});
      bool positioned = lower.has_value()
          ? tenums.back().tenum.seekCeil(*lower) : tenums.back().tenum.nextTerm();
      if (positioned && (!upper.has_value() || tenums.back().tenum.term() < *upper)) {
        tenums.back().key = tenums.back().tenum.termPrefixKey();
        tenumPtrs.push_back(&tenums.back());
      }
    }

    auto termCmp = [](const TermsEnumIdx& a, const TermsEnumIdx& b) {
      if (a.key != b.key) return b.key < a.key;
      int cmp = b.tenum.term() <=> a.tenum.term();
      return cmp < 0 || (cmp == 0 && b.idx < a.idx);
    };
    IndirectPQ<TermsEnumIdx, decltype(termCmp)> termPQ(tenumPtrs);

    ReorderedPostings reordered(reorderPositionsWindowBytes / 4, root.maxDoc);
    char termBuf[PackedTerm::MAX_BYTES];
    while (termPQ.size() > 0) {
      TermsEnumIdx& first = termPQ.top();
      PackedTerm term(termBuf);
      first.tenum.term().copyTo(term);
      auto termKey = first.key;
      int64_t termOrd = textWriter.startTerm(term);

      do {
        TermsEnumIdx& entry = termPQ.top();
        if (reorder) {
          // Ords for one doc still arrive in increasing term order, so the
          // collectors take them as they come; only the postings wait.
          // They are read once every source of the term is known, so the
          // buffers are reserved from the summed document frequency.
          const Segment& seg = *compactFields[entry.idx]->seg;
          if constexpr (Tier == DocsEnumTier::DOCS && Array) {
            (*ordMaps)[entry.idx][(size_t)entry.tenum.ord() + 1] = (uint32_t)termOrd;
          }
          reordered.sources.push_back({entry.tenum.postingsState(), &seg});
        } else {
          BasicDocsEnum<Tier> docsEnum(entry.tenum);
          if constexpr (Tier == DocsEnumTier::DOCS) {
            if constexpr (Array) {
              (*ordMaps)[entry.idx][(size_t)entry.tenum.ord() + 1] = (uint32_t)termOrd;
              const auto& seg = *compactFields[entry.idx]->seg;
              for (int32_t doc = docsEnum.nextDoc(); doc != INT_MAX; doc = docsEnum.nextDoc()) {
                auto [mapped, deleted] = seg.remapDocId(doc);
                if (!deleted) textWriter.addDoc(mapped, 1);
              }
            } else {
              assert(ordCollector != nullptr);
              addDocsOrds(textWriter, docsEnum, *compactFields[entry.idx]->seg,
                          *ordCollector, termOrd);
            }
          } else if constexpr (Tier == DocsEnumTier::FREQS) {
            addDocsFreq(textWriter, docsEnum, *compactFields[entry.idx]->seg);
          } else {
            addDocsPos(textWriter, docsEnum, *compactFields[entry.idx]->seg);
          }
        }

        bool next = entry.tenum.nextTerm();
        if (next && (!upper.has_value() || entry.tenum.term() < *upper)) {
          entry.key = entry.tenum.termPrefixKey();
          termPQ.updateTop();
        } else {
          termPQ.removeTop();
        }
      } while (termPQ.size() > 0 && termPQ.top().key == termKey &&
               termPQ.top().tenum.term() == term);

      if (reorder) {
        if constexpr (Tier == DocsEnumTier::POSITIONS) {
          reordered.writePositions(textWriter);
        } else if constexpr (Tier == DocsEnumTier::DOCS && !Array) {
          reordered.template writeDocs<Tier>(textWriter, [&](int32_t mapped) {
            ordCollector->add(mapped, (uint32_t)termOrd);
          });
        } else {
          reordered.template writeDocs<Tier>(textWriter, [](int32_t) {});
        }
        reordered.reset();
      }
      textWriter.endTerm(term);
      onTerm();
    }
    if (reorder && reordered.windowedTerms > 0) {
      // Test seam: windowed terms, windows, and the most positions held.
      std::array<int64_t, 3> stats = {reordered.windowedTerms, reordered.windows, reordered.peakPositions};
      Signal::emit("mergeReorderPositionWindows", &stats);
    }
  }

  template<typename OnTerm = NoTermHook>
  void mergeTerms(TextWriter& textWriter, std::span<MergeFieldInfo*> compactFields,
                  bool isOrdCol, bool hasPositions, OrdCollector* ordCollector,
                  const std::optional<std::string>& lower,
                  const std::optional<std::string>& upper, MemPool& pool,
                  OnTerm onTerm = {}) {
    if (isOrdCol) {
      mergeTermsTier<DocsEnumTier::DOCS, false, OnTerm>(
          textWriter, compactFields, ordCollector, lower, upper, pool, nullptr, onTerm);
    } else if (hasPositions) {
      mergeTermsTier<DocsEnumTier::POSITIONS, false, OnTerm>(
          textWriter, compactFields, ordCollector, lower, upper, pool, nullptr, onTerm);
    } else {
      // This non-ord path also covers ID fields, not only positionless text.
      mergeTermsTier<DocsEnumTier::FREQS, false, OnTerm>(
          textWriter, compactFields, ordCollector, lower, upper, pool, nullptr, onTerm);
    }
  }

  // A replayable, doc-ordered source for the writer's count/plan/encode passes.
  // Only one source column/cursor is live at a time. Sequence payloads stay on
  // disk rather than being copied into another merge-time collector.
  class MergedSourceOrds {
    std::span<MergeFieldInfo*> fields;
    const std::vector<std::vector<uint32_t>>& maps;
    int32_t maxDoc;
    int32_t docCount = 0;
    bool multi = false;
    mutable size_t fieldIndex = 0;
    mutable std::optional<OrdColReader> column;
    mutable std::optional<OrdColReader::Iterator> iter;
    mutable int32_t nextDoc = -1;
    mutable int32_t requested = -1;

    void advance() const {
      while (fieldIndex < fields.size()) {
        auto& field = *fields[fieldIndex];
        if (!column) {
          column.emplace(*field.seg->postingsReader, *field.record);
          iter.emplace(*column);
        }
        for (int32_t doc = iter->next(); doc != OrdColReader::ENDDOC; doc = iter->next()) {
          auto [mapped, deleted] = field.seg->remapDocId(doc);
          if (!deleted) { nextDoc = mapped; return; }
        }
        iter.reset();
        column.reset();
        fieldIndex++;
      }
      nextDoc = OrdColReader::ENDDOC;
    }

    bool seek(int32_t doc) const {
      if (requested < 0 || doc < requested) {
        iter.reset();
        column.reset();
        fieldIndex = 0;
        nextDoc = -1;
      }
      requested = doc;
      while (nextDoc < doc) advance();
      return nextDoc == doc;
    }

  public:
    MergedSourceOrds(std::span<MergeFieldInfo*> fields,
                    const std::vector<std::vector<uint32_t>>& maps, int32_t maxDoc)
        : fields(fields), maps(maps), maxDoc(maxDoc) {
      for (auto* field : fields) {
        const auto& info = *field->record;
        OrdColReader source(*field->seg->postingsReader, info);
        OrdColReader::Iterator docs(source);
        for (int32_t doc = docs.next(); doc != OrdColReader::ENDDOC; doc = docs.next()) {
          if (field->seg->remapDocId(doc).second) continue;
          docCount++;
          if (source.multiValued() && !multi) {
            auto [start, end] = source.getStartEndValueRank(docs.rank());
            multi = end - start > 1;
          }
        }
      }
    }
    int32_t size() const { return maxDoc; }
    int32_t docsWithField() const { return docCount; }
    bool multiValued() const { return multi; }
    bool hasValues(int32_t doc) const { return seek(doc); }
    void pushValues(int32_t doc, auto&& acceptor) const {
      if (!seek(doc)) return;
      const auto& map = maps[fieldIndex];
      if (!column->multiValued()) {
        acceptor(map[iter->value()]);
      } else {
        auto [start, end] = column->getStartEndValueRank(iter->rank());
        for (int64_t rank = start; rank < end; rank++) {
          acceptor(map[iter->values().valueAt(rank)]);
        }
      }
    }
  };

  // MergedSourceOrds under a reorder: random access by merged doc through
  // each source column's value rank, recorded in one walk per source.
  class ReorderedSourceOrds {
    struct Source {
      OrdColReader column;
      const std::vector<uint32_t>& map;
      Source(PostingsReader& reader, const DecodedFieldRecord& info, const std::vector<uint32_t>& map)
          : column(reader, info), map(map) {}
    };
    std::vector<std::unique_ptr<Source>> sources;  // by source ord; null without the field
    const std::vector<uint64_t>& newToOld;
    std::vector<int32_t> ranks;  // by merged doc: its source value rank, -1 without values
    int32_t docCount = 0;
    bool multi = false;

  public:
    ReorderedSourceOrds(std::span<MergeFieldInfo*> fields,
                       const std::vector<std::vector<uint32_t>>& maps,
                       const std::vector<uint64_t>& newToOld, size_t sourceCount, int32_t maxDoc)
        : sources(sourceCount), newToOld(newToOld), ranks((size_t)maxDoc, -1) {
      for (size_t idx = 0; idx < fields.size(); idx++) {
        auto* field = fields[idx];
        auto& source = sources[(size_t)field->seg->ord];
        source = std::make_unique<Source>(*field->seg->postingsReader, *field->record, maps[idx]);
        OrdColReader::Iterator docs(source->column);
        for (int32_t doc = docs.next(); doc != OrdColReader::ENDDOC; doc = docs.next()) {
          int32_t mapped = field->seg->remap[(size_t)doc];
          if (mapped < 0) continue;
          ranks[(size_t)mapped] = docs.rank();
          docCount++;
          if (source->column.multiValued() && !multi) {
            auto [start, end] = source->column.getStartEndValueRank(docs.rank());
            multi = end - start > 1;
          }
        }
      }
    }
    int32_t size() const { return (int32_t)ranks.size(); }
    int32_t docsWithField() const { return docCount; }
    bool multiValued() const { return multi; }
    bool hasValues(int32_t doc) const { return ranks[(size_t)doc] >= 0; }
    void pushValues(int32_t doc, auto&& acceptor) const {
      int32_t rank = ranks[(size_t)doc];
      if (rank < 0) return;
      const Source& source = *sources[sourceOf(newToOld[(size_t)doc])];
      OrdColReader::PointOrds ords(source.column);
      if (!source.column.multiValued()) {
        int64_t index = source.column.docIdIndexed() ? localOf(newToOld[(size_t)doc]) : rank;
        acceptor(source.map[(size_t)ords.valueAt(index)]);
      } else {
        auto [start, end] = source.column.getStartEndValueRank(rank);
        for (int64_t r = start; r < end; r++) acceptor(source.map[(size_t)ords.valueAt(r)]);
      }
    }
  };


  // Writes the merged docs-with-field set of an indexed field without a
  // column from each source's set, in merged doc order.
  WrittenPresence mergeDocsWithField(std::span<MergeFieldInfo*> compactFields,
                                    SpaceOrdinal space, MemPool& pool) {
    auto forEachDoc = [&](auto&& accept) {
      for (auto* field : compactFields) {
        const Segment& seg = *field->seg;
        DocsReader docs(*seg.postingsReader, *field->record);
        auto emit = [&](int32_t doc) {
          auto [mapped, deleted] = seg.remapDocId(doc);
          if (!deleted) accept(mapped);
        };
        if (docs.allRows()) {
          for (int32_t doc = 0; doc < docs.docsWithField(); doc++) emit(doc);
          continue;
        }
        auto it = docs.bitmapIterator();
        for (int32_t doc = it.next(); doc != screaming::BitSet::END; doc = it.next()) emit(doc);
      }
    };
    if (reorder) {
      // Mapped ids are not increasing: mark them, then walk in merged order.
      // estimateCost's per-doc rank charge covers the bitset.
      auto words = FixedBitSet::allocate(root.maxDoc);
      FixedBitSet merged(words.get(), root.maxDoc);
      int32_t numDocs = 0;
      forEachDoc([&](int32_t doc) { merged.set(doc); numDocs++; });
      return PresenceWriter::write(pool, postingsWriter, space, numDocs, [&](auto&& accept) {
        for (int32_t doc = merged.nextSetBit(0, root.maxDoc); doc < root.maxDoc;
             doc = merged.nextSetBit(doc + 1, root.maxDoc)) accept(doc);
      });
    }
    int32_t docsWithField = 0;
    forEachDoc([&](int32_t) { docsWithField++; });
    return PresenceWriter::write(pool, postingsWriter, space, docsWithField, forEachDoc);
  }

  // An indexed TERMS field keeps an ord column only when every source has one
  // and declares it (COLUMN_STORED): column: false drops it, and a schema
  // change never needs a column rebuilt for sources written without one.
  static bool mergesOrdColumn(const DecodedFieldRecord& info) {
    return info.ordColumn() && (info.flags & FieldType::COLUMN_STORED) != 0;
  }

  // A source with a multi-valued ord column (ARRAY, or SET holding a
  // multi-valued doc) sends the merge to mergeOrdColumnByReplay.
  static bool replaysOrdColumn(const DecodedFieldRecord& info) {
    return info.ordColumn()
        && ((info.flags & FieldType::MULTI_ARRAY) != 0 || info.numValues > info.docsWithField);
  }

  // Rebuilds a multi-valued ord column doc-major from the source ord columns
  // through per-source term ord maps, holding one map entry per source term
  // rather than every doc's ords. ARRAY sequences cannot be reconstructed from
  // DOCS-only postings at all; SET columns could be uninverted from them, but
  // the sources already hold the doc-major order, so replaying them is faster
  // and its workspace does not grow with the values.
  void LUXIR_NOINLINE mergeOrdColumnByReplay(
      std::span<MergeFieldInfo*> fields, PostingsWriter::IndexFieldInfo& output,
      MemPool& pool) {
    std::vector<std::vector<uint32_t>> ordMaps;
    for (auto* field : fields) {
      ordMaps.emplace_back((size_t)field->record->indexedTotals().numTerms + 1);
    }
    // Scoped so its term index is freed before the column write.
    auto written = [&] {
      TextWriter textWriter(postingsWriter);
      textWriter.startField(output.space, output);
      mergeTermsTier<DocsEnumTier::DOCS, true>(textWriter, fields, nullptr,
          std::nullopt, std::nullopt, pool, &ordMaps);
      return textWriter.endField();
    }();

    if (reorder) {
      ReorderedSourceOrds ords(fields, ordMaps, newToOld, root.segs.size(), root.maxDoc);
      BasicOrdColWriter<ReorderedSourceOrds> writer(pool, postingsWriter, output.space, output.header.flags, ords);
      auto column = writer.finish(written.totals.numTerms);
      output.setPostings(written);
      output.setColumn(column);
      return;
    }
    MergedSourceOrds ords(fields, ordMaps, postingsWriter.getMaxDoc(output.space));
    BasicOrdColWriter<MergedSourceOrds> writer(pool, postingsWriter, output.space, output.header.flags, ords);
    auto column = writer.finish(written.totals.numTerms);
    output.setPostings(written);
    output.setColumn(column);
  }

  class PartitionCoordinator {
    struct RangeOutput {
      TermRangePlan plan;
      RAMFile termsFile;
      // Holds the dictionary bytes until appended and the routing vectors until packed.
      IndexRamBudget::Guard termsGuard;
      TextWriter::RangeResult result;
      field_parts::Slice docs;
      field_parts::Slice positions;

      RangeOutput(TermRangePlan&& plan, int32_t ord)
        : plan(std::move(plan)),
          termsFile("merge-range-terms-" + std::to_string(ord)) {}
    };

    SegmentMerger& merger;
    Space& space;
    MergeAdmissionDriver& driver;
    IndexRamBudget::Guard ramGuard;
    MergeAdmissionDriver::HeldStreams heldStreams;
    std::vector<MergeFieldInfo> fields;
    std::vector<MergeFieldInfo*> compactFields;
    std::vector<TermRangePlan> plans;
    MemPool pool;
    Stream normBytes;
    DocStream normDocs;
    NormsWriter::PreparedNorms preparedNorms;
    OutputStreamPtr termsStream;
    std::vector<std::unique_ptr<RangeOutput>> outputs;
    std::atomic<int32_t> completed = 0;
    int32_t flags;

  public:
    PartitionCoordinator(SegmentMerger& merger, Space& space, MergeAdmissionDriver& driver,
                         std::vector<MergeFieldInfo>&& fields,
                         std::vector<TermRangePlan>&& plans, int32_t flags)
      : merger(merger), space(space), driver(driver), fields(std::move(fields)), plans(std::move(plans)),
        normDocs(pool), flags(flags) {
      std::vector<MergeFieldInfo*> bySegment(space.segs.size());
      for (auto& field : this->fields) bySegment[(size_t) field.seg->ord] = &field;
      compactFields.reserve(this->fields.size());
      for (auto* field : bySegment) {
        if (field != nullptr) compactFields.push_back(field);
      }
    }

    void start(const std::shared_ptr<PartitionCoordinator>& self,
               MergeAdmissionDriver::BatchAdmission& admission, int64_t fieldWork) {
      int32_t docsWithNorms = 0;
      merger.buildMergedNorms(compactFields, normBytes, normDocs,
                              docsWithNorms, pool);

      preparedNorms = NormsWriter::prepare(pool, merger.postingsWriter, space.ordinal,
                                           normBytes, normDocs,
                                           docsWithNorms);
      // Terms are stitched into one shared stream because TermsEnum reuses a
      // single termsIS across range rows.  docsBase and posBase encode their
      // own file numbers, so range postings need no equivalent coordinator file.
      termsStream = merger.postingsWriter.getOutputStream();

      ramGuard = admission.takeRamGuard();

      outputs.reserve(plans.size());
      for (size_t i = 0; i < plans.size(); i++) {
        outputs.push_back(std::make_unique<RangeOutput>(std::move(plans[i]), (int32_t) i));
      }

      std::vector<MergeAdmissionDriver::Batch> batches;
      batches.reserve(outputs.size());
      uint64_t planBytes = 0;
      for (const auto& output : outputs) planBytes += output->plan.bytes;
      int64_t rangeCost =
          MergeCostModel::termRangeWorkingBytes((int64_t) compactFields.size());
      if (merger.reorder) {
        int64_t docsWithField = 0;
        int64_t totalTermFreq = 0;
        for (const auto* field : compactFields) {
          docsWithField += field->record->docsWithField;
          totalTermFreq += field->record->indexedTotals().sumTotalTermFreq;
        }
        rangeCost += MergeCostModel::reorderTermBytes(
            std::min(docsWithField, (int64_t)merger.root.maxDoc), totalTermFreq,
            FieldType::hasPositions(flags), reorderPositionsWindowBytes);
      }
      for (size_t i = 0; i < outputs.size(); i++) {
        MergeAdmissionDriver::Batch batch;
        batch.cost = rangeCost;
        // Cuts land on block-leading terms, so a range holding a heavy term
        // runs long: queue ranges by their share of the source bytes.
        batch.work = planBytes == 0 ? fieldWork / (int64_t) outputs.size()
            : (int64_t) ((__int128) fieldWork * outputs[i]->plan.bytes / planBytes);
        batch.streams = MergeCostModel::TERM_RANGE_STREAMS;
        batch.name = std::string(std::string_view(compactFields[0]->record->name))
            + "#" + std::to_string(i);
        batch.body = [self, i](MergeAdmissionDriver&, MergeAdmissionDriver::Batch& current,
                               MergeAdmissionDriver::BatchAdmission& rangeAdmission) {
          self->mergeRange(i, current.cost, rangeAdmission);
        };
        batches.push_back(std::move(batch));
      }
      driver.replaceWithBatches(admission, MergeCostModel::TERM_COORDINATOR_STREAMS,
                                heldStreams, std::move(batches));
    }

  private:
    void mergeRange(size_t rangeOrd, int64_t workingBytes,
                    MergeAdmissionDriver::BatchAdmission& admission) {
      RangeOutput& output = *outputs[rangeOrd];
      auto poolGuard = MemPool::threadLocalPoolGuard();
      MemPool& rangePool = poolGuard.pool();

      OutputStream termsOut(&output.termsFile);
      auto rangeStreams = merger.postingsWriter.getOutputStreams<2>();
      OutputStream& docsOut = *rangeStreams[0];
      OutputStream& posOut = *rangeStreams[1];
      TextWriter writer(merger.postingsWriter, termsOut, docsOut, posOut);
      writer.startField(space.ordinal, compactFields[0]->record->name, flags);
      if (FieldType::hasPositions(flags)) {
        writer.setNorms(preparedNorms.textView());
      }
      // Term blocks stay in RAM until stitch, so charge them as they grow
      // rather than reserving an upper bound for the whole field up front.
      int64_t chargedTerms = 0;
      auto chargeTerms = [&] {
        int64_t bytes = (int64_t) termsOut.size();
        if (bytes - chargedTerms < MergeCostModel::TERM_RANGE_RESYNC_BYTES) return;
        chargedTerms = bytes;
        admission.forceRepriceRam(workingBytes + chargedTerms);
      };
      merger.mergeTerms(writer, compactFields, false, FieldType::hasPositions(flags), nullptr,
                        output.plan.lower, output.plan.upper, rangePool, chargeTerms);
      output.result = writer.finishRange();
      // Release the working set, keeping the term blocks and their block index
      // charged until stitch.
      output.termsGuard = admission.takeRamGuard();
      output.termsGuard.forceResize((int64_t)termsOut.size() + output.result.indexBytes());
      termsOut.flush(true);
      Signal::emit("termRangeStreamsCheckedOut", &rangeOrd);
      output.docs = merger.postingsWriter.finishNonemptyStream(std::move(rangeStreams[0]));
      output.positions = merger.postingsWriter.finishNonemptyStream(std::move(rangeStreams[1]));

      bool last = completed.fetch_add(1, std::memory_order_acq_rel) + 1
          == (int32_t) outputs.size();
      if (last) stitch();
    }

    void stitch() {
      OutputStream& termsOut = *termsStream;
      std::vector<field_parts::TermRun> runs;
      std::string firstTerm;
      TextWriter::DictionaryTrie trieBuilder(merger.postingsWriter);
      std::string previousLastTerm;
      int64_t termOrd = 0;
      int32_t blockOrd = 0;
      int64_t sumDocFreq = 0;
      int64_t sumTotalTermFreq = 0;
      uint8_t segFlags = 0;

      for (auto& outputPtr : outputs) {
        RangeOutput& output = *outputPtr;
        auto& result = output.result;
        if (result.nTerms == 0) {
          result = {};
          output.termsGuard.release();
          continue;
        }

        if (!Postings::fitsTermBlocks(blockOrd, result.nBlocks)) {
          throw std::length_error(Postings::TERM_BLOCK_LIMIT_ERROR);
        }
        if (blockOrd != 0) {
          trieBuilder.add(TextWriter::separatorKey(previousLastTerm, result.firstTerm),
                          (uint32_t) blockOrd);
        } else {
          firstTerm = std::move(result.firstTerm);
        }
        assert((uint32_t)result.nBlocks == Postings::termBlockCount(result.nTerms));
        assert(result.separatorKeys.size() == (size_t) result.nBlocks - 1);
        for (size_t i = 0; i < result.separatorKeys.size(); i++) {
          trieBuilder.add(result.separatorKeys[i], (uint32_t) blockOrd + (uint32_t) i + 1);
        }

        assert(result.dictionaryBytes == output.termsFile.size());
        termsOut.appendFile(output.termsFile);
        output.termsGuard.adjustSize(-(int64_t) result.dictionaryBytes);
        result.appendRuns(runs, (int32_t)termOrd, blockOrd, output.docs, output.positions);
        termOrd += result.nTerms;
        blockOrd += result.nBlocks;
        sumDocFreq += result.sumDocFreq;
        sumTotalTermFreq += result.sumTotalTermFreq;
        segFlags |= result.segFlags;
        previousLastTerm = std::move(result.lastTerm);
      }

      WrittenTerms written{{termOrd, sumDocFreq, sumTotalTermFreq}, {}, segFlags};
      if (termOrd == 0) {
        merger.postingsWriter.finishNonemptyStream(std::move(termsStream));
      } else {
        assert(blockOrd == (int32_t) trieBuilder.blockCount());
        written.terms = TextWriter::finishDictionary(merger.postingsWriter, std::move(termsStream), 0, trieBuilder,
            [&](LinearPack::Writer& offsets) {
              uint64_t start = 0;
              for (const auto& output : outputs) {
                auto& result = output->result;
                for (auto offset : result.termBlockOffsets) offsets.append(start + offset);
                start += result.dictionaryBytes;
                result = {};
                output->termsGuard.release();
              }
            });
        TextWriter::finishTermRuns(merger.postingsWriter, written, runs, FieldType::TEXT, flags,
                                   firstTerm, previousLastTerm);

        Signal::emit("termRoutingWritten", &written.terms, &termOrd);
      }

      auto norms = NormsWriter::writeValues(pool, merger.postingsWriter, preparedNorms, normDocs);
      auto& field = merger.postingsWriter.addField(space.ordinal, compactFields[0]->record->name);
      field.header.type = FieldType::TEXT;
      field.header.flags = flags;
      field.setPostings(std::move(written));
      field.setPresence(preparedNorms.presence);
      if (norms) field.setNorms(*norms);
      heldStreams.release();
      ramGuard.release();
    }
  };

  void mergeField(Space& space, MergeAdmissionDriver::Batch& batch,
                  MergeAdmissionDriver& admissionDriver,
                  MergeAdmissionDriver::BatchAdmission& admission) {
    auto& mergeFieldInfos = batch.fields;

    // Stored-fields resources are segment-wide rather than normal per-field
    // columns. Route each one (default or named column family) to a
    // dedicated merger.
    const auto& firstInfo = *mergeFieldInfos[0].record;
    if (firstInfo.stored()) {
      mergeStoredFields(space, mergeFieldInfos, batch.bootstrapStoredDictionary, admission);
      return;
    }

    // Drop the field before any route can register it or write its indexes.
    if (std::ranges::none_of(mergeFieldInfos, hasLiveFieldValues)) return;

    int32_t nDocs = space.maxDoc;
    auto poolGuard = MemPool::threadLocalPoolGuard();
    auto& pool = poolGuard.pool();

    // sort mergeFieldInfos so we can add docids low to high.
    // This is a simple O(n+m) sort where n=number of segments and m is number of segments with this specific field.
    // Simply slot the field into it's place and then compact.
    std::vector<MergeFieldInfo*> sortedFields(space.segs.size());
    for (auto& field : mergeFieldInfos) {
      sortedFields[field.seg->ord] = &field;
    }

    // compactFields are sorted with nulls removed.
    std::vector<MergeFieldInfo*> compactFields;
    compactFields.reserve(mergeFieldInfos.size());
    for (auto* field : sortedFields) {
      if (field) {
        compactFields.push_back(field);
      }
    }

    // TODO: gather other stats to help us build the field (like if it's a dense field!)
    int32_t allFlags;
    FieldType::Type type;
    batchTypeAndFlags(mergeFieldInfos, type, allFlags);
    auto storage = FieldType::storage(type);
    bool isText = storage == FieldType::Storage::TEXT;
    bool isIndexedTerms = storage == FieldType::Storage::TERMS && (allFlags & FieldType::INDEX_DOCS);
    bool isOrdCol = isIndexedTerms
        && std::ranges::all_of(compactFields, [](auto* f) { return mergesOrdColumn(*f->record); });
    if (isIndexedTerms && !isOrdCol) allFlags &= ~FieldType::COLUMN_STORED;
    bool hasImpactNorms = isText && FieldType::hasPositions(allFlags);
    if (isText && (allFlags & FieldType::INDEX_DOCS) != 0) {
      int64_t serialCost = estimateCost(space, mergeFieldInfos);
      int64_t coordinatorCost = partitionCoordinatorCost(compactFields);
      // Partitioning is an on-disk plan decision, so it must not depend on
      // transient pool occupancy after this batch has started.  Planning holds
      // one estimate per source term block; afterwards the coordinator keeps
      // only the merged norms.  Forced growth notifies budget pressure
      // immediately, allowing inverter shedding where reclaimable RAM exists
      // without blocking or retrying in this batch.
      admission.forceRepriceRam(
          std::max(serialCost, coordinatorCost + termPlanCost(compactFields)));
      auto rangePlan = planTermRanges(compactFields, pool);
      if (rangePlan.has_value()) {
        if (!admission.repriceRam(coordinatorCost)) std::unreachable();
        auto coordinator = std::make_shared<PartitionCoordinator>(
            *this, space, admissionDriver, std::move(mergeFieldInfos),
            std::move(*rangePlan), allFlags);
        coordinator->start(coordinator, admission, batch.work);
        return;
      }
      if (!admission.repriceRam(serialCost)) std::unreachable();
    }
    Stream normBytes;
    DocStream normDocs(pool);
    int32_t docsWithNorms = 0;
    if (isText) {
      buildMergedNorms(compactFields, normBytes, normDocs, docsWithNorms, pool);
    }

    PostingsWriter::IndexFieldInfo& outputFieldInfo = postingsWriter.addField(space.ordinal, compactFields[0]->record->name);
    outputFieldInfo.header.type = type;
    outputFieldInfo.header.flags = allFlags;
    outputFieldInfo.header.typeParameters = firstInfo.typeParameters;
    NormsWriter::PreparedNorms preparedNorms;
    if (isText) {
      preparedNorms = NormsWriter::prepare(pool, postingsWriter, space.ordinal, normBytes,
                                           normDocs, docsWithNorms);
    }

    if (isOrdCol && std::ranges::any_of(compactFields, [](auto* f) {
          return replaysOrdColumn(*f->record); })) {
      mergeOrdColumnByReplay(compactFields, outputFieldInfo, pool);
      return;
    }
    std::optional<OrdCollector> ordCollector;
    // use a separate pool for the ordCollector since the ords will be built at the same time as the postings are read/written,
    // and we want to roll back much of that allocation, but preserve the ords.
    std::optional<MemPool> ordPool;
    if (isOrdCol) {
      ordPool.emplace();
      ordCollector.emplace(ordPool.value(), nDocs);
    }

    if (allFlags & FieldType::INDEX_DOCS) {
      TextWriter textWriter(postingsWriter);
      textWriter.startField(space.ordinal, outputFieldInfo);
      if (hasImpactNorms) {
        textWriter.setNorms(preparedNorms.textView());
      }

      mergeTerms(textWriter, compactFields, isOrdCol, FieldType::hasPositions(allFlags),
                 isOrdCol ? &ordCollector.value() : nullptr,
                 std::nullopt, std::nullopt, pool);
      outputFieldInfo.setPostings(textWriter.endField());
    }

    if (isOrdCol) {
      OrdColWriter ordsWriter(pool, postingsWriter, space.ordinal, allFlags, ordCollector.value());
      auto column = ordsWriter.finish(outputFieldInfo.header.indexedTotals.numTerms);
      outputFieldInfo.setColumn(column);
    } else if (isIndexedTerms) {
      outputFieldInfo.setPresence(mergeDocsWithField(compactFields, space.ordinal, pool));
    } else if (isText) {
      outputFieldInfo.setPresence(preparedNorms.presence);
      if (auto norms = NormsWriter::writeValues(pool, postingsWriter, preparedNorms, normDocs)) {
        outputFieldInfo.setNorms(*norms);
      }
    } else if ((storage == FieldType::Storage::TERMS || storage == FieldType::Storage::VECTOR)
               && !(allFlags & FieldType::INDEX_DOCS)) {
      // Non-indexed string/binary column (column-only storage).  Vector columns use
      // the same fixed-size binary blob format (VectorHandler extends StrColHandler),
      // with values in the encoding VectorTranscoder chooses.
      std::optional<VectorTranscoder> vectors;
      if (storage == FieldType::Storage::VECTOR) {
        std::vector<VectorEncoding> encodings;
        encodings.reserve(compactFields.size());
        for (auto* f : compactFields) {
          if (f->record->bytesColumn()) encodings.push_back(VectorReader::encodingOf(*f->record));
        }
        if (!encodings.empty()) {
          auto name = (std::string_view)compactFields[0]->record->name;
          vectors.emplace(name, schema.getFieldTypePtr(name), encodings);
        }
      }
      if (auto column = mergeStrCol(space, sortedFields, allFlags, vectors ? &*vectors : nullptr)) {
        outputFieldInfo.setColumn(*column);
      }
    } else {
      // int column that is not an ord column (assume all other field types have this (currently true)
      std::vector<BKDWriter::Point> geoPoints;
      std::vector<BasicBKDWriter<BKDInt64Traits>::Point> rangePoints;
      bool rebuildGeo = hasGeoPoints(type, allFlags);
      bool rebuildRange = hasRangePoints(type, allFlags);
      if (rebuildGeo || rebuildRange) {
        // Upper bound (deleted docs drop out): no growth doubling. A range
        // point is a (min, max) value pair.
        int64_t values = 0;
        for (auto* field : compactFields) values += field->record->numValues;
        if (rebuildGeo) geoPoints.reserve((size_t)values);
        else rangePoints.reserve((size_t)(values / 2));
      }
      auto column = mergeIntCol(space, sortedFields, outputFieldInfo.header,
                                rebuildGeo ? &geoPoints : nullptr,
                                rebuildRange ? &rangePoints : nullptr);
      outputFieldInfo.setColumn(column);
      if (rebuildRange) {
        if (!rangePoints.empty()) {
          auto output = postingsWriter.getOutputStream();
          BasicBKDWriter<BKDInt64Traits> writer(*output);
          assert(rangePoints.size() * 2 == (uint64_t)column.numValues);
          auto written = writer.write(rangePoints, postingsWriter, std::move(output));
          outputFieldInfo.setPoints(written.points);
          outputFieldInfo.setBounds(written.bounds);
        }
      } else if (rebuildGeo) {
        if (!geoPoints.empty()) {
          auto output = postingsWriter.getOutputStream();
          BKDWriter writer(*output);
          assert(geoPoints.size() == (uint64_t)column.numValues);
          auto written = writer.write(geoPoints, postingsWriter, std::move(output));
          outputFieldInfo.setPoints(written.points);
          outputFieldInfo.setBounds(written.bounds);
        }
      } else if (hasOneDimensionalPoints(type, allFlags)) {
        if (auto points = mergePoints(sortedFields, column.numValues)) outputFieldInfo.setPoints(*points);
      }
    }
  }


  // Output format for a stored-fields resource: the schema's current setting,
  // else the defaults.
  StoredChunkFormat storedFormat(std::string_view resourceName) const {
    auto* type = dynamic_cast<const StoredFieldType*>(schema.getFieldTypePtr(resourceName));
    return type ? type->format_ : StoredChunkFormat{};
  }

  std::vector<char> sampleStoredFields(const Space& space, std::span<const DecodedFieldRecord* const> fields,
                                       size_t budget) {
    uint64_t chunks = 0;
    for (auto* field : fields) if (field) chunks += (uint64_t)field->stored()->numChunks;
    std::vector<char> samples;
    if (!chunks) return samples;
    samples.reserve(budget);
    std::unique_ptr<StoredFieldsReader> reader;
    int source = -1;
    // Bit-reversed order visits 0, half, quarter, three quarters, ... across
    // the concatenated chunk ordinals. Skip excess ordinals for non-powers of
    // two. This spreads the sample without a per-chunk permutation/directory.
    uint64_t limit = std::bit_ceil(chunks);
    uint64_t position = 0;
    for (uint64_t visited = 0; visited < limit && samples.size() < budget; visited++) {
      if (position < chunks) {
        uint64_t chunk = position;
        for (auto& seg : space.segs) {
          auto* field = fields[seg.ord];
          if (!field) continue;
          uint64_t numChunks = (uint64_t)field->stored()->numChunks;
          if (chunk >= numChunks) {
            chunk -= numChunks;
            continue;
          }
          if (source != seg.ord) {
            reader = std::make_unique<StoredFieldsReader>(*seg.postingsReader, *field);
            source = seg.ord;
          }
          reader->readChunkDocs((int32_t)chunk, [&](int32_t doc, std::string_view encoded) {
            if (seg.remapDocId(doc).second || encoded.empty() || encoded[0] == 0) return true;
            size_t bytes = std::min(encoded.size(), budget - samples.size());
            samples.insert(samples.end(), encoded.data(), encoded.data() + bytes);
            return samples.size() < budget;
          });
          break;
        }
      }
      uint64_t bit = limit >> 1;
      while (position & bit) { position ^= bit; bit >>= 1; }
      position ^= bit;
    }
    return samples;
  }

  std::shared_ptr<const StoredCompressionDictionary> storedDictionary(
      const Space& space, std::string_view resource, const StoredChunkFormat& format,
      std::span<const DecodedFieldRecord* const> fields, bool bootstrap) {
    auto dictionary = storedDictionaries.lookup(resource, format);
    if (!bootstrap || dictionary) return dictionary;
    auto token = storedDictionaries.token(resource, format);
    if (!token) return {};
    size_t budget = StoredChunkCompressor::dictionarySampleBudget(format);
    auto samples = sampleStoredFields(space, fields, budget);
    // Group encoded bytes into bounded training blocks. Document boundaries
    // need no side array, even when millions of tiny docs fill the budget.
    std::vector<size_t> sizes;
    if (samples.size() == budget) {
      size_t block = std::max(StoredChunkCompressor::DICTIONARY_SAMPLE_BYTES,
          (samples.size() + StoredChunkCompressor::MAX_DICTIONARY_SAMPLES - 1)
              / StoredChunkCompressor::MAX_DICTIONARY_SAMPLES);
      sizes.reserve((samples.size() + block - 1) / block);
      for (size_t offset = 0; offset < samples.size(); offset += block) {
        sizes.push_back(std::min(block, samples.size() - offset));
      }
    }
    std::string_view sample(samples.data(), samples.size());
    std::span<const size_t> sampleSizes(sizes);
    Signal::emit("storedFieldsDictionarySample", &resource, &sample, &sampleSizes);
    if (!sizes.empty() && !storedDictionaries.hasDictionary(resource, format)) {
      auto current = storedDictionaries.token(resource, format);
      if (current && current->epoch == token->epoch) {
        size_t capacity = std::max((size_t)1024,
            std::min((size_t)format.dictionaryBytes, samples.size() / 100));
        auto trained = StoredChunkCompressor::trainDictionary(sample, sizes, capacity);
        std::string_view bytes(trained);
        Signal::emit("storedFieldsDictionaryTrained", &resource, &bytes);
        if (!trained.empty()) {
          storedDictionaries.publish(resource, *token,
              std::make_shared<const StoredDictionary>(std::move(trained)));
        }
      }
    }
    return storedDictionaries.lookup(resource, format);
  }

  // mergeStoredFields under a reorder. A source whose live docs land on one
  // increasing run of merged ids is emitted in place when the walk reaches
  // the run: copied as compressed chunks when it qualifies like a
  // concatenating merge's source, else re-added reading its chunks in order.
  // Every other source is decoded once, chunk by chunk in local order, into
  // scratch (its encoded docs, RAM up to a limit and then an unlinked temp
  // file), and its docs re-add from there as the walk meets them. One reader
  // is open at a time.
  void mergeStoredFieldsReordered(MergeAdmissionDriver::BatchAdmission& admission,
                                  std::string_view resourceName,
                                  std::span<const DecodedFieldRecord* const> fieldInfos,
                                  StoredFieldsWriter& writer) {
    enum class Plan : uint8_t { NONE, COPY, IN_ORDER, SCRATCH };
    struct Source {
      Plan plan = Plan::NONE;
      int32_t first = -1;  // merged id of the first live doc
      std::span<const PackedTerm> fieldNames;
    };
    std::vector<Source> sources(root.segs.size());
    for (auto& seg : root.segs) {
      if (fieldInfos[seg.ord] == nullptr || seg.numLive == 0) continue;
      Source& source = sources[(size_t)seg.ord];
      int32_t expected = -1;
      bool run = true;
      for (int32_t mapped : seg.remap) {
        if (mapped < 0) continue;
        if (expected < 0) source.first = mapped;
        else if (mapped != expected) run = false;
        expected = mapped + 1;
      }
      source.plan = run ? Plan::IN_ORDER : Plan::SCRATCH;
    }

    // Copy candidates, the largest chunk region's field table adopted first
    // as in the concatenating merge.
    auto copyable = [&](Segment& seg, const field_parts::Stored& part) {
      if (seg.hasDeletes() || StoredFieldsWriter::tooDirty(part.numChunks, part.numDirtyChunks)) return false;
      auto slice = part.dictionary();
      auto dictionary = slice ? std::string_view(reads.scope.pin(seg.postingsReader->core().part(slice, PartKind::STORED).whole())) : std::string_view();
      return writer.canCopyChunks(part.format(), dictionary);
    };
    int bestSource = -1;
    int64_t bestBytes = 0;
    for (auto& seg : root.segs) {
      if (sources[(size_t)seg.ord].plan != Plan::IN_ORDER) continue;
      const auto& part = *fieldInfos[seg.ord]->stored();
      if (part.chunksBytes > bestBytes && copyable(seg, part)) {
        bestSource = seg.ord;
        bestBytes = part.chunksBytes;
      }
    }
    if (bestSource >= 0) {
      auto& best = root.segs[(size_t)bestSource];
      writer.adoptFieldTable(best.postingsReader->openStoredMetadata(*fieldInfos[bestSource])->fieldNames());
    }

    // Scratch: one sequential pass per out-of-order source.
    int32_t maxDoc = root.maxDoc;
    ScratchBytes scratch(postingsWriter.getDirectory().scratchPath(), (size_t)reorderStoredRamBytes);
    // The batch cost covers the scratch up to its spill limit. Without a
    // scratch path (a RAM directory) it never spills, so charge its growth
    // beyond that.
    const int64_t admitted = admission.ramBytes();
    const int64_t covered = std::max(reorderStoredRamBytes, MergeCostModel::REORDER_STORED_WRITE_BUFFER_BYTES);
    auto chargeScratch = [&] {
      int64_t over = (int64_t)scratch.ramBytes() - covered;
      if (over > 0 && admitted + over > admission.ramBytes()) admission.forceRepriceRam(admitted + over);
    };
    std::vector<int64_t> scratchOffsets;
    for (auto& seg : root.segs) {
      Source& source = sources[(size_t)seg.ord];
      if (source.plan != Plan::SCRATCH) continue;
      if (scratchOffsets.empty()) scratchOffsets.assign((size_t)maxDoc, -1);
      StoredFieldsReader reader(*seg.postingsReader, *fieldInfos[seg.ord]);
      source.fieldNames = reader.fieldNames();  // lives as long as the PostingsReader
      for (int32_t chunk = 0; chunk < reader.numChunks(); chunk++) {
        reader.readChunkDocs(chunk, [&](int32_t doc, std::string_view encoded) {
          int32_t mapped = seg.remap[(size_t)doc];
          if (mapped < 0) return true;
          uint32_t length = (uint32_t)encoded.size();
          scratchOffsets[(size_t)mapped] = (int64_t)scratch.append(
              std::string_view((const char*)&length, sizeof(length)));
          scratch.append(encoded);
          chargeScratch();
          return true;
        });
      }
    }
    scratch.finish();
    std::string_view resource = resourceName;
    bool spilled = scratch.spilled();
    Signal::emit("storedFieldsReorderScratch", &resource, &spilled);

    auto add = [&](int32_t mappedDoc) {
      return [&writer, mappedDoc](std::string_view name, std::span<const std::string_view> values) {
        if (values.size() == 1) {
          writer.addValue(mappedDoc, name, values[0]);
        } else {
          writer.addValues(mappedDoc, name, values);
        }
      };
    };
    std::vector<int64_t> srcChunkFirstDocs, srcChunkOffsets;
    std::vector<std::string_view> valueScratch;
    std::unique_ptr<StoredFieldsReader> inOrder;  // the in-order source being emitted
    for (int32_t n = 0; n < maxDoc; n++) {
      Segment& seg = root.segs[sourceOf(newToOld[(size_t)n])];
      int32_t local = localOf(newToOld[(size_t)n]);
      Source& source = sources[(size_t)seg.ord];
      switch (source.plan) {
        case Plan::NONE:  // no stored fields; the writer pads
        case Plan::COPY:
          break;
        case Plan::SCRATCH: {
          int64_t offset = scratchOffsets[(size_t)n];
          uint32_t length;
          std::memcpy(&length, scratch.view((uint64_t)offset, sizeof(length)).data(), sizeof(length));
          StoredFieldsReader::decodeDoc(scratch.view((uint64_t)offset + sizeof(length), length),
                                        source.fieldNames, valueScratch, add(n));
          break;
        }
        case Plan::IN_ORDER: {
          if (n == source.first) {
            const auto& fieldInfo = *fieldInfos[seg.ord];
            bool copy = copyable(seg, *fieldInfo.stored())
                && writer.adoptFieldTable(seg.postingsReader->openStoredMetadata(fieldInfo)->fieldNames());
            using Access = StoredFieldsReader::Access;
            inOrder = std::make_unique<StoredFieldsReader>(*seg.postingsReader, fieldInfo,
                                                           copy ? Access::COPY_CHUNKS : Access::DECOMPRESS);
            Signal::emit("storedFieldsMergeSource", &resourceName, &seg.ord, &copy);
            if (copy) {
              // No deletes: the source's docs are merged ids [first, first + maxDoc).
              writer.alignForRawAppend(n);
              inOrder->readChunkDirectory(srcChunkFirstDocs, srcChunkOffsets);
              writer.appendRawChunkRegion(n, inOrder->chunkRegionPtr(), inOrder->chunkRegionBytes(),
                                          srcChunkFirstDocs, srcChunkOffsets, inOrder->maxDoc(),
                                          inOrder->maxChunkBytes(), inOrder->numDirtyChunks());
              source.plan = Plan::COPY;
              inOrder.reset();
              break;
            }
          }
          inOrder->readDoc(local, add(n));
          if (n == source.first + seg.numLive - 1) inOrder.reset();
          break;
        }
      }
    }
    if (auto stored = writer.finish(maxDoc)) {
      postingsWriter.addStoredField(root.ordinal, resourceName, maxDoc, *stored);
    }
  }

  // Merge one stored-fields resource (default or named column family).
  // Writes a fresh StoredFieldsWriter for the same resource name in the
  // resource's current format. Sources in that layout within the dirt threshold
  // can be copied as compressed chunks; the rest have their live docs re-added
  // in merged-docID order. Adopt the largest eligible chunk region's field table
  // first so earlier re-added fields cannot prevent its copy. Re-added docs pack
  // together, but a copy boundary can seal another partial chunk. Each partial
  // chunk a merge leaves costs about 100 chunks of later recompression when its
  // segment crosses 1%; this is an amortization rule, not an output invariant.
  // Multi-valued fields keep their grouping through single addValues calls.
  void mergeStoredFields(Space& space, std::vector<MergeFieldInfo>& mergeFieldInfos, bool bootstrap,
                         MergeAdmissionDriver::BatchAdmission& admission) {
    // Resource name comes from the (identical across segments) field name.
    auto resourceName = std::string_view(mergeFieldInfos[0].record->name);

    // Build a per-segment field-info vector indexed by seg ord.  Null for
    // segments whose source had no stored-fields resource.  Readers are opened
    // one source segment at a time below so decompressed chunk scratch does not
    // accumulate across sources.
    std::vector<const DecodedFieldRecord*> fieldInfos(space.segs.size());
    for (auto& mfi : mergeFieldInfos) {
      fieldInfos[mfi.seg->ord] = mfi.seg->postingsReader->fieldInfo(resourceName);
    }

    auto format = storedFormat(resourceName);
    StoredFieldsWriter writer(postingsWriter, format,
                              storedDictionary(space, resourceName, format, fieldInfos, bootstrap));
    std::vector<int64_t> srcChunkFirstDocs, srcChunkOffsets;

    // Dropping the inputs' sources: source-backed values move into stored fields.
    const bool dropSource = space.ordinal == SpaceOrdinal::ROOT && (bool)openDroppedSource;
    auto sourceBackedNames = [](const StoredFieldsMetadata& metadata) {
      std::vector<std::string_view> names;
      auto all = metadata.fieldNames();
      for (size_t i = 0; i < all.size(); i++) {
        if (metadata.sourceBacked(i)) names.push_back(std::string_view(all[i]));
      }
      return names;
    };
    if (reorder) {
      bool materialize = false;
      for (const auto& seg : space.segs) {
        auto* info = fieldInfos[seg.ord];
        if (!info || !info->stored()->sourceBacked) continue;
        if (dropSource) materialize = true;
        else for (auto name : sourceBackedNames(*seg.postingsReader->openStoredMetadata(*info))) writer.markSourceBacked(name);
      }
      if (materialize) {
        std::vector<std::unique_ptr<StoredFieldsReader>> readers(space.segs.size());
        std::vector<SourceStoredValues> values(space.segs.size());
        for (int32_t dest = 0; dest < space.maxDoc; ++dest) {
          auto row = newToOld[dest];
          auto& seg = space.segs[sourceOf(row)];
          auto* info = fieldInfos[seg.ord];
          if (!info) continue;
          auto& reader = readers[seg.ord];
          auto& backed = values[seg.ord];
          if (!reader) {
            reader = std::make_unique<StoredFieldsReader>(*seg.postingsReader, *info);
            backed.names = sourceBackedNames(*seg.postingsReader->openStoredMetadata(*info));
          }
          auto local = localOf(row);
          backed.add(writer, dest, local, reader->encodedDoc(local), reader->fieldNames(),
                     [&] { return openDroppedSource(seg.ord); });
        }
        if (auto stored = writer.finish(space.maxDoc))
          postingsWriter.addStoredField(space.ordinal, resourceName, space.maxDoc, *stored);
        return;
      }
      mergeStoredFieldsReordered(admission, resourceName, fieldInfos, writer);
      return;
    }

    auto copyable = [&](Segment& seg, const field_parts::Stored& part) {
      if (seg.hasDeletes() || StoredFieldsWriter::tooDirty(part.numChunks, part.numDirtyChunks)) return false;
      if (dropSource && part.sourceBacked) return false;
      auto slice = part.dictionary();
      auto dictionary = slice ? std::string_view(reads.scope.pin(seg.postingsReader->core().part(slice, PartKind::STORED).whole())) : std::string_view();
      return writer.canCopyChunks(part.format(), dictionary);
    };
    const StoredFieldsMetadata* bestSource = nullptr;
    int64_t bestBytes = 0;
    for (auto& seg : space.segs) {
      const auto* fieldInfo = fieldInfos[seg.ord];
      if (!fieldInfo) continue;
      const auto& part = *fieldInfo->stored();
      if (part.chunksBytes > bestBytes && copyable(seg, part)) {
        bestSource = seg.postingsReader->openStoredMetadata(*fieldInfo);
        bestBytes = part.chunksBytes;
      }
    }
    if (bestSource) {
      writer.adoptFieldTable(bestSource->fieldNames());  // writer's table is still empty
    }

    for (auto& seg : space.segs) {
      const auto* fieldInfo = fieldInfos[seg.ord];
      if (!fieldInfo) continue;  // segment had no stored-fields; writer pads automatically
      const auto& metadata = *seg.postingsReader->openStoredMetadata(*fieldInfo);
      // Values the docs' sources hold stay there unless the merge drops the sources.
      const auto& part = *fieldInfo->stored();
      std::vector<std::string_view> backed;
      if (part.sourceBacked) {
        backed = sourceBackedNames(metadata);
        if (!dropSource) {
          for (auto name : backed) writer.markSourceBacked(name);
        }
      }

      // Verbatim chunk copy: with no deletions every local doc maps to
      // base + localId, and compressed chunk bodies are position-independent,
      // so the whole source region is copied without decompression - the
      // dominant cost of a large merge is otherwise this resource's serial
      // recompression.  The source must have the output's codec and chunk
      // limits, the same dictionary and few enough dirty (partially filled)
      // chunks, and bodies reference its field-id table, so it must adopt into
      // ours; deletions, another layout or dictionary, too many dirty chunks or
      // a table mismatch fall back to the doc-by-doc re-add below, which packs
      // these docs with adjacent re-added sources.
      bool copy = copyable(seg, part)
          && writer.adoptFieldTable(metadata.fieldNames());
      using Access = StoredFieldsReader::Access;
      StoredFieldsReader reader(*seg.postingsReader, *fieldInfo, copy ? Access::COPY_CHUNKS : Access::DECOMPRESS);
      // Test seam: resource name, source ordinal, and copy versus re-add.
      Signal::emit("storedFieldsMergeSource", &resourceName, &seg.ord, &copy);
      if (copy) {
        writer.alignForRawAppend(seg.base);
        reader.readChunkDirectory(srcChunkFirstDocs, srcChunkOffsets);
        writer.appendRawChunkRegion(seg.base, reader.chunkRegionPtr(),
                                    reader.chunkRegionBytes(),
                                    srcChunkFirstDocs, srcChunkOffsets,
                                    reader.maxDoc(), reader.maxChunkBytes(),
                                    reader.numDirtyChunks());
        continue;
      }

      if (dropSource && part.sourceBacked) {
        materializeStoredFields(seg, reader, writer, backed);
        continue;
      }
      int32_t maxDocIn = seg.postingsReader->maxDoc();
      for (int32_t localId = 0; localId < maxDocIn; localId++) {
        auto [mappedDoc, isDeleted] = seg.remapDocId(localId);
        if (isDeleted) continue;
        reader.readDoc(localId, [&](std::string_view name, std::span<const std::string_view> values) {
          if (values.size() == 1) {
            writer.addValue(mappedDoc, name, values[0]);
          } else {
            writer.addValues(mappedDoc, name, values);
          }
        });
      }
    }

    if (auto stored = writer.finish(space.maxDoc)) {
      postingsWriter.addStoredField(space.ordinal, resourceName, space.maxDoc, *stored);
    }
  }

  // Source-backed values remain in the original record unless this merge
  // disables that store. Materialize the missing values on the emitted row.
  struct SourceStoredValues {
    std::vector<std::string_view> names;
    std::vector<bool> found;
    bool opened = false;
    std::unique_ptr<SourceReader> reader;
    SourceReader::Cursor cursor;
    SourceReader::Fields fields;
    source::Record record;
    std::vector<std::string_view> scratch;

    void add(StoredFieldsWriter& writer, int32_t dest, int32_t local, std::string_view body,
             std::span<const PackedTerm> table, auto open) {
      found.assign(names.size(), false);
      StoredFieldsReader::decodeDoc(body, table, scratch, [&](auto name, auto values) {
        for (size_t i = 0; i < names.size(); ++i) if (names[i] == name) found[i] = true;
        writer.addValues(dest, name, values);
      });
      if (std::ranges::all_of(found, [](bool present) { return present; })) return;
      if (!opened) { reader = open(); opened = true; }
      if (!reader) return;
      auto status = reader->fetch(local, cursor, record);
      if (status == SourceReader::Status::UNREADABLE)
        throw std::runtime_error(std::format("stored fields of doc {} may live in unreadable source {}", local, reader->name()));
      if (status != SourceReader::Status::OK || !fields.parse(record)) return;
      for (size_t i = 0; i < names.size(); ++i) {
        if (!found[i]) fields.values(names[i], [&](auto values) { writer.addValues(dest, names[i], values); });
      }
    }
  };

  void materializeStoredFields(const Segment& seg, StoredFieldsReader& reader, StoredFieldsWriter& writer,
                               std::span<const std::string_view> backed) {
    SourceStoredValues values;
    values.names.assign(backed.begin(), backed.end());
    for (int32_t local = 0; local < seg.postingsReader->maxDoc(); ++local) {
      auto [dest, deleted] = seg.remapDocId(local);
      if (!deleted) values.add(writer, dest, local, reader.encodedDoc(local), reader.fieldNames(),
                               [&] { return openDroppedSource(seg.ord); });
    }
  }

  // Merges non-indexed string/binary columns written by StrColHandler.
  // Rebuilds the value bytes, end offsets for variable-size values and end value
  // ranks for multi-valued docs.  A vector column's values pass through
  // vectors, which also chooses the column's encoding.
  std::optional<WrittenColumn<field_parts::BytesColumn>> mergeStrCol(const Space& space, std::span<MergeFieldInfo*> sortedFields,
                                                                     int32_t flags, VectorTranscoder* vectors) {
    assert(sortedFields.size() == space.segs.size());

    auto poolGuard = MemPool::threadLocalPoolGuard();
    auto& pool = poolGuard.pool();

    assert(!(flags & FieldType::INDEX_DOCS));
    bool multiValued = (flags & FieldType::MULTI_VALUED) != 0;

    // Output stream for the concatenated value bytes.
    OutputStreamPtr valuesOut = postingsWriter.getOutputStream();

    PresenceWriter docsWriter(pool, postingsWriter, space.ordinal);

    // endOffsetWriter is created lazily the first time we see a value whose size differs
    // from the first value's size.  Until then we track the uniform size and can skip
    // writing the mono column.
    u_ptr<MonoWriter> endOffsetWriter = nullptr;
    OutputStreamPtr endOffsetOut;

    // endValueRankWriter is created up-front when the field is multi-valued.
    u_ptr<MonoWriter> endValueRankWriter = nullptr;
    OutputStreamPtr endValueRankOut;
    if (multiValued) {
      endValueRankOut = postingsWriter.getOutputStream();
      endValueRankWriter = pool.make_unique_align<MonoWriter>(8, pool, *endValueRankOut);
    }

    // owners map (per-value rank -> merged docId): regenerated when any source segment
    // carried one (multi-valued vector columns).  Like the source map it is monotonic
    // non-decreasing, since merged doc ids are assigned in increasing order.
    bool hasOwners = false;
    for (auto* f : sortedFields) {
      if (f && f->record->owners()) {
        hasOwners = true;
        break;
      }
    }
    u_ptr<MonoWriter> ownerWriter = nullptr;
    OutputStreamPtr ownerOut;
    if (multiValued && hasOwners) {
      ownerOut = postingsWriter.getOutputStream();
      ownerWriter = pool.make_unique_align<MonoWriter>(8, pool, *ownerOut);
    }

    int64_t totalValues = 0;
    int32_t minSize = std::numeric_limits<int32_t>::max();
    int32_t maxSize = std::numeric_limits<int32_t>::min();
    int64_t cumulativeBytes = 0;

    // Emits one value into the merged output: appends its bytes, updates size tracking,
    // and writes the corresponding endOffset entry (lazily starting the mono column if
    // a size mismatch appears).
    auto emitValue = [&](std::string_view value) {
      int32_t valueSize = (int32_t)value.size();
      valuesOut->write(value.data(), valueSize);
      cumulativeBytes += valueSize;
      int32_t prevMin = minSize;
      minSize = std::min(minSize, valueSize);
      maxSize = std::max(maxSize, valueSize);

      if (endOffsetWriter) {
        endOffsetWriter->addInt64(cumulativeBytes);
      } else if (totalValues > 0 && valueSize != prevMin) {
        // First size mismatch: start writing the mono column and backfill prior values.
        endOffsetOut = postingsWriter.getOutputStream();
        endOffsetWriter = pool.make_unique_align<MonoWriter>(8, pool, *endOffsetOut);
        for (int64_t i = 1; i <= totalValues; i++) {
          endOffsetWriter->addInt64((int64_t)prevMin * i);
        }
        endOffsetWriter->addInt64(cumulativeBytes);
      }
      totalValues++;
    };

    // Under a reorder, record each merged doc's source value rank in one walk
    // per source, then emit in merged order by random access.
    if (reorder) {
      int32_t maxDoc = root.maxDoc;
      std::vector<std::unique_ptr<StrColReader>> readers(root.segs.size());
      // One transcoder per source: values arrive in merged order, so inputs interleave.
      std::vector<std::optional<VectorTranscoder>> inputs(root.segs.size());
      std::vector<int32_t> ranks((size_t)maxDoc, -1);
      for (auto* field : sortedFields) {
        if (!field || !field->record->bytesColumn()) continue;
        auto& reader = readers[(size_t)field->seg->ord];
        reader = std::make_unique<StrColReader>(*field->seg->postingsReader, *field->record);
        if (vectors) {
          vectors->startInput(*field->seg->postingsReader, *field->record);
          inputs[(size_t)field->seg->ord].emplace(*vectors);
        }
        StrColReader::Iterator iter(*reader);
        for (int32_t localId = iter.advance(0); localId != StrColReader::Iterator::ENDDOC;
             localId = iter.next()) {
          int32_t mapped = field->seg->remap[(size_t)localId];
          if (mapped < 0) continue;
          ranks[(size_t)mapped] = iter.rank();
        }
      }
      for (int32_t doc = 0; doc < maxDoc; doc++) {
        int32_t rank = ranks[(size_t)doc];
        if (rank < 0) continue;
        size_t source = sourceOf(newToOld[(size_t)doc]);
        const StrColReader& reader = *readers[source];
        auto convert = [&](std::string_view value) { return inputs[source] ? (*inputs[source])(value) : value; };
        if (multiValued) {
          auto [startValueRank, endValueRank] = reader.multiValued()
              ? reader.getStartEndValueRank(rank) : std::pair<int64_t, int64_t>(rank, rank + 1);
          for (int64_t r = startValueRank; r < endValueRank; r++) {
            emitValue(convert(reader.valueAt(r)));
            if (ownerWriter) ownerWriter->addInt64(doc);
          }
          endValueRankWriter->addInt64(totalValues);
        } else {
          emitValue(convert(reader.singleValueAt(rank)));
        }
        docsWriter.startDoc(doc);
      }
      if (vectors) {
        for (auto& input : inputs) {
          if (input) vectors->addClamped(input->clampedCount());
        }
      }
    }

    // Without a reorder (emitted above) doc remapping is monotonic, so we
    // can simply iterate through each segment sequentially.
    for (size_t segnum = 0; segnum < sortedFields.size() && !reorder; segnum++) {
      auto* field = sortedFields[segnum];
      auto& seg = space.segs[segnum];

      const auto* bytes = field ? field->record->bytesColumn() : nullptr;
      if (!bytes) continue;

      assert(field->seg == &seg);

      StrColReader reader(*field->seg->postingsReader, *field->record);
      StrColReader::Iterator iter(reader);
      bool sourceMultiValued = reader.multiValued();

      if (vectors) vectors->startInput(*field->seg->postingsReader, *field->record);
      auto convert = [&](std::string_view value) { return vectors ? (*vectors)(value) : value; };

      for (int32_t localId = iter.advance(0); localId != StrColReader::Iterator::ENDDOC; localId = iter.next()) {
        auto [mappedDoc, isDeleted] = seg.remapDocId(localId);
        if (isDeleted) {
          continue;
        }

        if (multiValued) {
          int64_t rank = iter.rank();
          auto [startValueRank, endValueRank] = sourceMultiValued ? iter.valueRange() : std::pair(rank, rank + 1);
          for (int64_t r = startValueRank; r < endValueRank; r++) {
            emitValue(convert(reader.valueAt(r)));
            if (ownerWriter) ownerWriter->addInt64(mappedDoc);
          }
          endValueRankWriter->addInt64(totalValues);
        } else {
          emitValue(convert(iter.value()));
        }

        docsWriter.startDoc(mappedDoc);
      }
    }

    if (vectors) vectors->finish();
    if (docsWriter.numAdded() == 0) return {};

    valuesOut->flush(true);
    field_parts::Slice endOffsets;
    if (endOffsetWriter) {
      endOffsets = endOffsetWriter->finish(postingsWriter, std::move(endOffsetOut));
    }

    field_parts::Slice endValueRanks;
    if (endValueRankWriter) {
      endValueRanks = endValueRankWriter->finish(postingsWriter, std::move(endValueRankOut));
    }

    field_parts::Slice owners;
    if (ownerWriter) {
      owners = ownerWriter->finish(postingsWriter, std::move(ownerOut));
    }

    auto presence = docsWriter.finish();
    field_parts::BytesColumn bytes{postingsWriter.finishStream(std::move(valuesOut)), endOffsets,
                                   vectors ? (uint8_t)vectors->outputEncoding() : (uint8_t)0};
    return WrittenColumn{bytes, totalValues, presence, endValueRanks, owners, {}};
  }

  std::vector<MergePoint> synthesizePointRun(MergeFieldInfo& field) {
    Segment& segment = *field.seg;
    const auto& info = *field.record;
    IntColReader reader(*segment.postingsReader, info);
    IntColReader::Iterator docs(reader);
    std::vector<MergePoint> run;
    run.reserve((size_t)reader.numValues());
    for (int32_t localDoc = docs.next(); localDoc != IntColReader::ENDDOC;
         localDoc = docs.next()) {
      auto [mappedDoc, isDeleted] = segment.remapDocId(localDoc);
      if (!reader.multiValued()) {
        if (!isDeleted) run.push_back({docs.value(), mappedDoc});
        continue;
      }
      auto [start, end] = reader.getStartEndValueRank(docs.rank());
      if (isDeleted) continue;
      for (int64_t rank = start; rank < end; rank++) {
        run.push_back({docs.values().valueAt(rank), mappedDoc});
      }
    }
    sortPointsByValueDocid(std::span<MergePoint>(run));
    return run;
  }

  std::optional<field_parts::Points> mergePoints(std::span<MergeFieldInfo*> sortedFields,
                                                 [[maybe_unused]] int64_t numValues) {
    auto poolGuard = MemPool::threadLocalPoolGuard();
    MemPool& pool = poolGuard.pool();
    auto makeRun = [&](MergeFieldInfo* field) {
      if (field->record->points()) {
        auto* reader = pool.make<PointsReader>(
            *field->seg->postingsReader, *field->record);
        return PointRun(*field->seg, *reader, pool);
      }
      return PointRun(*field->seg, synthesizePointRun(*field));
    };

    if (reorder) {
      // Mapped doc ids no longer keep each run in (value, docid) order: pool
      // every point and sort once. Runs drain one at a time, so only one
      // synthesized run is held beside the pool.
      std::vector<MergePoint> points;
      points.reserve((size_t)numValues);
      for (MergeFieldInfo* field : sortedFields) {
        if (!field || !field->record->numberColumn()) continue;
        PointRun run = makeRun(field);
        while (run.next()) points.push_back(run.point());
      }
      if (points.empty()) return {};
      sortPointsByValueDocid(std::span<MergePoint>(points));
      auto output = postingsWriter.getOutputStream();
      PointsWriter writer(*output, PointsWriter::Options{});
      for (const MergePoint& point : points) writer.addPoint(point.value, point.docid);
      assert(writer.numPoints() == (uint64_t)numValues);
      return writer.finish(postingsWriter, std::move(output));
    }

    std::vector<PointRun> runs;
    runs.reserve(sortedFields.size());
    for (MergeFieldInfo* field : sortedFields) {
      if (field && field->record->numberColumn()) runs.push_back(makeRun(field));
    }

    std::vector<PointRun*> active;
    active.reserve(runs.size());
    for (PointRun& run : runs) {
      if (run.next()) active.push_back(&run);
    }
    if (active.empty()) return {};

    IndirectPQ<PointRun, PointRunCompare> queue(active);
    auto output = postingsWriter.getOutputStream();
    PointsWriter writer(*output, PointsWriter::Options{});
    while (queue.size() != 0) {
      PointRun& run = queue.top();
      writer.addPoint(run.point().value, run.point().docid);
      if (run.next()) queue.updateTop();
      else queue.removeTop();
    }
    assert(writer.numPoints() == (uint64_t)numValues);
    return writer.finish(postingsWriter, std::move(output));
  }

  WrittenColumn<field_parts::NumberColumn> mergeIntCol(const Space& space, std::span<MergeFieldInfo*> sortedFields,
                            const FieldRecordHeader& header, std::vector<BKDWriter::Point>* geoPoints,
                            std::vector<BasicBKDWriter<BKDInt64Traits>::Point>* rangePoints) {
    if (geoPoints) {
      return writeMergedIntCol(space, sortedFields, header, [&](int64_t value, int32_t doc, int64_t) {
        geoPoints->push_back({geo::unpackLatitude(value), geo::unpackLongitude(value), doc});
      });
    }
    if (rangePoints) {
      int64_t low = 0;
      return writeMergedIntCol(space, sortedFields, header, [&](int64_t value, int32_t doc, int64_t valueRank) {
        if ((valueRank & 1) == 0) low = value;
        else rangePoints->push_back({low, value, doc});
      });
    }
    if (header.type == FieldType::GEO_POINT) {
      field_parts::GeoBounds bounds;
      auto written = writeMergedIntCol(space, sortedFields, header, [&](int64_t value, int32_t, int64_t) {
        bounds.include(geo::unpackLatitude(value), geo::unpackLongitude(value));
      });
      if (written.numValues != 0) written.bounds = bounds;
      return written;
    }
    if (header.type == FieldType::INTERVAL) {
      field_parts::IntervalBounds bounds;
      auto written = writeMergedIntCol(space, sortedFields, header, [&](int64_t value, int32_t, int64_t valueRank) {
        auto& axis = (valueRank & 1) == 0 ? bounds.low : bounds.high;
        axis.include(value, value);
      });
      if (written.numValues != 0) written.bounds = bounds;
      return written;
    }
    return writeMergedIntCol(space, sortedFields, header, [](int64_t, int32_t, int64_t) {});
  }

  // Merges int64 columns. The output is dense (no docs-with-field bitset, so
  // value rank == doc id for single-valued readers) whenever every surviving
  // doc has a value: all sources dense and present, or a sparse source whose
  // docs without a value were all deleted.
  template <class EmitValue>
  WrittenColumn<field_parts::NumberColumn> writeMergedIntCol(const Space& space, std::span<MergeFieldInfo*> sortedFields,
                                  const FieldRecordHeader& header, EmitValue emitValue) {
    assert(sortedFields.size() == space.segs.size());  // expect non-compacted fields to make the code a little simpler.

    auto poolGuard = MemPool::threadLocalPoolGuard();
    auto& pool = poolGuard.pool();

    bool hasEndValueRanks = header.type == FieldType::INTERVAL
        || std::ranges::any_of(sortedFields, [](const auto* field) {
          return field && field->record->endValueRanks();
        });
    auto valuesOut = postingsWriter.getOutputStream();
    IntColWriter valuesWriter(*valuesOut, header, hasEndValueRanks);
    PresenceWriter docsWriter(pool, postingsWriter, space.ordinal);
    OutputStreamPtr ranksOut;
    std::optional<MonoWriter> endRanks;
    if (hasEndValueRanks) {
      ranksOut = postingsWriter.getOutputStream();
      endRanks.emplace(pool, *ranksOut);
    }

    int64_t endOut = 0;
    // Appends one doc's values [startIn, endIn).
    auto emitDoc = [&](auto& values, int64_t startIn, int64_t endIn, int32_t mapped) {
      docsWriter.startDoc(mapped);
      endOut += endIn - startIn;
      if (endRanks) endRanks->addInt64(endOut);

      for (int64_t rank = startIn; rank < endIn; rank++) {
        int64_t value = values.valueAt(rank);
        valuesWriter.addInt64(value);
        emitValue(value, mapped, rank - startIn);
      }
    };

    // Under a reorder, record each merged doc's source doc rank in one walk
    // per source, then emit in merged order by random access. Writing values
    // in key order is what makes the column zones (and the rebuilt geo and
    // range BKDs' leaf doc ids) tight.
    if (reorder) {
      int32_t maxDoc = space.maxDoc;
      std::vector<std::unique_ptr<IntColReader>> readers(space.segs.size());
      std::vector<std::unique_ptr<IntColReader::SparseValues>> values(space.segs.size());
      std::vector<int32_t> ranks((size_t)maxDoc, -1);
      for (auto* field : sortedFields) {
        if (!field || !field->record->numberColumn()) continue;
        size_t source = (size_t)field->seg->ord;
        readers[source] = std::make_unique<IntColReader>(*field->seg->postingsReader, *field->record);
        values[source] = std::make_unique<IntColReader::SparseValues>(*readers[source]);
        IntColReader::Iterator docs(*readers[source]);
        for (int32_t localId = docs.next(); localId != IntColReader::ENDDOC; localId = docs.next()) {
          int32_t mapped = field->seg->remap[(size_t)localId];
          if (mapped < 0) continue;
          ranks[(size_t)mapped] = docs.rank();
        }
      }
      for (int32_t doc = 0; doc < maxDoc; doc++) {
        int32_t rank = ranks[(size_t)doc];
        if (rank < 0) continue;
        size_t source = sourceOf(newToOld[(size_t)doc]);
        auto* sourceEnds = readers[source]->getEndValueRankReader();
        assert(header.type != FieldType::INTERVAL || sourceEnds);
        int64_t startIn = sourceEnds ? (rank == 0 ? 0 : sourceEnds->valueAt(rank - 1)) : rank;
        int64_t endIn = sourceEnds ? sourceEnds->valueAt(rank) : (int64_t)rank + 1;
        emitDoc(*values[source], startIn, endIn, doc);
      }
    }

    for (size_t segnum = 0; segnum < sortedFields.size() && !reorder; segnum++) {
      auto* field = sortedFields[segnum];
      const auto& seg = space.segs[segnum];
      if (!field || !seg.numLive || !field->record->numberColumn()) continue;
      assert(field->seg == &seg);

      IntColReader reader(*seg.postingsReader, *field->record);
      IntColReader::Iterator docs(reader);
      const auto* sourceEnds = reader.getEndValueRankReader();
      assert(header.type != FieldType::INTERVAL || sourceEnds);
      int64_t endIn = 0;
      for (int32_t doc = docs.next(); doc != IntColReader::ENDDOC; doc = docs.next()) {
        int64_t startIn = endIn;
        endIn = sourceEnds ? sourceEnds->valueAt(docs.rank()) : (int64_t)docs.rank() + 1;
        auto [mapped, deleted] = seg.remapDocId(doc);
        if (deleted) continue;
        emitDoc(docs.values(), startIn, endIn, mapped);
      }
    }

    assert(docsWriter.numAdded() > 0);
    auto written = valuesWriter.finish(postingsWriter, std::move(valuesOut));
    assert(endOut == written.numValues);
    field_parts::Slice endValueRanks;
    if (endRanks) {
      endValueRanks = endRanks->finish(postingsWriter, std::move(ranksOut));
    } else {
      assert(endOut == docsWriter.numAdded());
    }
    auto presence = docsWriter.finish();
    return {written.column, written.numValues, presence, endValueRanks, {},
            FieldType::isNumericColumn(header.type) && !written.bounds.empty() ? field_parts::Bounds(written.bounds) : field_parts::Bounds{}};
  }

};


}
