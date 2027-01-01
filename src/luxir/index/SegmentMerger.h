// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "CommonGramsMerge.h"
#include "DestinationRuns.h"
#include "luxir/reader/SegmentCore.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/cache/CacheOptions.h"
#include "luxir/util/Metrics.h"
#include "luxir/reader/OwnershipShape.h"
#include <map>
#include <set>
#include "luxir/reader/FieldCursor.h"
#include "IndexWriter.h"
#include "OwnershipWriter.h"
#include "MergeCompatibility.h"
#include "MergeCostModel.h"
#include "MergeOrder.h"
#include "MergePostings.h"
#include "OrdCollector.h"
#include "IndexSortKeys.h"
#include "OrdColWriter.h"
#include "NormsWriter.h"
#include "BKDWriter.h"
#include "NumericTermsWriter.h"
#include "PointsWriter.h"
#include "StoredFieldsWriter.h"
#include "StoredDictionaryRegistry.h"
#include "VectorTranscoder.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/PointsReader.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/reader/StrColReader.h"
#include "luxir/index/StringDictionaryWriter.h"
#include "luxir/reader/SourceReader.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/schema/GeneratedFieldName.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/IndexReader.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/geo.h"
#include "luxir/util/heap.h"
#include "luxir/store/ScratchBytes.h"
#include "luxir/util/BackgroundGate.h"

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
#include "luxir/util/ScratchFile.h"
#include "luxir/reader/DocsReader.h"
#include "luxir/reader/ColumnRange.h"
#include "luxir/reader/ColumnShape.h"

namespace luxir {

class SegmentMerger {

  struct Segment {
    PostingsReader* postingsReader;
    FieldCursor* fieldCursor;
    int32_t numLive; // number of live documents in this segment
    int32_t childBase;
    int ord; // 0-based ordinal (index in original merge list)
    // Child row spaces compact in family order. Root placement lives through
    // both late-delete diffs in the merger's MergeOrder.
    const MergeOrder::Source* rootMap = nullptr;
    std::vector<int32_t> remap;

    bool arbitrary() const { return rootMap && rootMap->kind == MergeOrder::Class::ARBITRARY; }
    bool hasDeletes() const { return numLive != postingsReader->maxDoc(); }
    int32_t extentBase() const { return rootMap ? rootMap->base : childBase; }
    template<class Emit>
    void visitExtent(Emit emit) const {
      assert(!rootMap || rootMap->kind == MergeOrder::Class::CONTIGUOUS);
      int32_t base = extentBase();
      if (!hasDeletes()) {
        emit.template operator()<false>([base](int32_t local) { return base + local; });
      } else if (rootMap) {
        const auto* words = rootMap->live->words;
        const auto* ranks = rootMap->blockRanks.data();
        emit.template operator()<true>([words, ranks, base](int32_t local) {
          size_t index = (uint32_t)local >> 6;
          uint64_t word = words[index];
          uint64_t mask = uint64_t(1) << (local & 63);
          return (word & mask) ? base + ranks[index] + std::popcount(word & (mask - 1)) : -1;
        });
      } else {
        const auto* ranks = remap.data();
        emit.template operator()<true>([ranks, base](int32_t local) {
          auto rank = ranks[local];
          return rank < 0 ? -1 : base + rank;
        });
      }
    }
    bool isLive(int32_t local) const {
      return rootMap ? rootMap->isLive(local) : remap.empty() || remap[(size_t)local] >= 0;
    }
    int32_t mapLocal(int32_t local) const {
      if (rootMap) return rootMap->mapLocal(local);
      auto rank = remap.empty() ? local : remap[(size_t)local];
      return rank < 0 ? -1 : childBase + rank;
    }
  };

  struct Space {
    SpaceOrdinal ordinal;
    std::vector<FieldCursor> fieldCursors;  // todo - pool allocate (& use smart ptr on MergeSeg if destructors needed)
    std::vector<Segment> segs;
    int32_t maxDoc = 0;

    explicit Space(SpaceOrdinal ordinal) : ordinal(ordinal) {}
  };

  struct FieldMergePlan {
    // Null when undefined or when the requested numeric index was left out.
    const FieldType* currentType = nullptr;
    FieldType::Type type = FieldType::Type::NONE;
    int32_t flags = 0;
    bool keepEnds = false;
    uint64_t analysisFingerprint = 0;
    int32_t commonGrams = 0;
  };

  struct MergeFieldInfo {
    FieldRecordPtr record;
    int64_t emittedValues = 0;
    Segment* seg;  // placement and liveness
    PostingsReader* reader;  // dictionary and postings, in the same local row space
    FieldRecordPtr grams = {};  // The record of its common word pairs, if any.
  };

  struct MergePoint {
    int64_t value;
    int32_t docid;
  };

  static_assert(sizeof(MergePoint) == MergeCostModel::SYNTHESIZED_POINT_BYTES);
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
    std::vector<int32_t> equalDocs;
    size_t equalIndex = 0;
    size_t survivingValues = 0;

    bool ready() {
      if (pointIndex < pointsInLeaf) return true;
      if (leafIndex == reader->leafCount()) return false;
      pointsInLeaf = reader->decodeLeafInto(leafIndex++, leafValues, leafDocids, leafResiduals);
      pointIndex = 0;
      return pointsInLeaf != 0;
    }

    // Bound the equal-value group using the decoded leaf and the leaf directory.
    // Reserve once, without retaining both the old and the new allocation.
    void reserveGroup(uint64_t firstOrdinal) {
      auto value = currentPoint.value;
      uint64_t end;
      if (leafValues[pointsInLeaf - 1] > value) {
        auto i = screaming::gallopLowerBound(pointIndex, pointsInLeaf, true,
            [&](int64_t pos) { return leafValues[pos] > value; });
        end = reader->leafOrdinalStart(leafIndex - 1) + i;
      } else {
        auto nextLeaf = screaming::gallopLowerBound(leafIndex, reader->leafCount(), true,
            [&](int64_t leaf) { return reader->leafMin((uint32_t)leaf) > value; });
        end = reader->leafOrdinalEnd((uint32_t)nextLeaf - 1);
      }
      size_t limit = std::min((size_t)(end - firstOrdinal), survivingValues);
      if (limit > equalDocs.capacity()) {
        std::vector<int32_t>().swap(equalDocs);
        equalDocs.reserve(limit);
      }
    }

    void orderEqualDocs(uint64_t firstOrdinal) {
      equalDocs.clear();
      equalIndex = 0;
      while (ready() && leafValues[pointIndex] == currentPoint.value) {
        int32_t dest = segment->mapLocal((int32_t)leafDocids[pointIndex++]);
        if (dest < 0) continue;
        if (equalDocs.empty()) {
          reserveGroup(firstOrdinal);
          equalDocs.push_back(currentPoint.docid);
        }
        equalDocs.push_back(dest);
      }
      if (!equalDocs.empty()) {
        std::ranges::sort(equalDocs);
        currentPoint.docid = equalDocs[equalIndex++];
      }
    }

  public:
    PointRun(Segment& segment, PointsReader& reader, MemPool& pool, int64_t liveValues)
        : segment(&segment), reader(&reader),
          leafValues(pool.make_span<int64_t>(reader.maxPointsPerLeaf())),
          leafDocids(pool.make_span<uint32_t>(reader.maxPointsPerLeaf())),
          leafResiduals(pool.make_span<uint32_t>(reader.maxPointsPerLeaf())), survivingValues((size_t)liveValues) {}

    PointRun(Segment& segment, std::vector<MergePoint>&& synthesized)
        : segment(&segment), synthesized(std::move(synthesized)) {}

    int sourceOrd() const { return segment->ord; }
    const MergePoint& point() const { return currentPoint; }
    void report(std::string_view field) const {
      std::array<int64_t, 3> work{leafIndex, (int64_t)equalDocs.capacity(), (int64_t)synthesized.size()};
      Signal::emit("mergePointRun", &field, &segment->ord, &work);
    }

    bool next() {
      if (reader == nullptr) {
        if (synthesizedIndex >= synthesized.size()) return false;
        currentPoint = synthesized[synthesizedIndex++];
        return true;
      }

      if (equalIndex < equalDocs.size()) {
        currentPoint.docid = equalDocs[equalIndex++];
        return true;
      }
      while (ready()) {
        uint16_t index = pointIndex++;
        int32_t mappedDoc = segment->mapLocal((int32_t)leafDocids[index]);
        if (mappedDoc < 0) continue;
        currentPoint = {leafValues[index], mappedDoc};
        if (segment->arbitrary()) orderEqualDocs(reader->leafOrdinalStart(leafIndex - 1) + index);
        return true;
      }
      return false;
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
  // Each level owns enough bytes and streams to finish its largest batch.
  // A field or range borrows that lane, or pays its whole cost to run beside it.
  class MergeAdmissionDriver {
  public:
    struct SerialLane {
      int64_t bytes = 0;
      int32_t streams = 0;
      bool busy = false;
    };

    class BatchAdmission {
      MergeAdmissionDriver* driver = nullptr;
      IndexRamBudget::Guard ramGuard;
      SerialLane* borrowed = nullptr;
      int64_t logicalBytes = 0;
      int64_t pins = 0;  // cache bytes its reads may hold, until it parks or ends
      int32_t streams = 0;
      bool helper = false;  // holds a BackgroundGate permit
      bool parked = false;  // held by a partition coordinator, no thread runs it

      friend class MergeAdmissionDriver;

    public:
      BatchAdmission() = default;
      BatchAdmission(MergeAdmissionDriver& driver, IndexRamBudget::Guard&& guard, SerialLane* borrowed,
                     int64_t cost, int64_t pins, int32_t streams, bool helper = false)
        : driver(&driver), ramGuard(std::move(guard)), borrowed(borrowed), logicalBytes(cost), pins(pins),
          streams(streams), helper(helper) {}
      BatchAdmission(const BatchAdmission&) = delete;
      BatchAdmission& operator=(const BatchAdmission&) = delete;

      BatchAdmission(BatchAdmission&& other) noexcept
        : driver(other.driver), ramGuard(std::move(other.ramGuard)), borrowed(other.borrowed),
          logicalBytes(other.logicalBytes), pins(other.pins), streams(other.streams), helper(other.helper),
          parked(other.parked) {
        other.driver = nullptr;
        other.pins = 0;
        other.streams = 0;
        other.helper = false;
        other.parked = false;
      }

      BatchAdmission& operator=(BatchAdmission&& other) noexcept {
        if (this != &other) {
          releaseResources(false);
          driver = other.driver;
          ramGuard = std::move(other.ramGuard);
          borrowed = other.borrowed;
          logicalBytes = other.logicalBytes;
          pins = other.pins;
          streams = other.streams;
          helper = other.helper;
          parked = other.parked;
          other.driver = nullptr;
          other.pins = 0;
          other.streams = 0;
          other.helper = false;
          other.parked = false;
        }
        return *this;
      }

      ~BatchAdmission() {
        releaseResources(false);
      }

      bool repriceRam(int64_t bytes) {
        int64_t extra = std::max<int64_t>(0, bytes - (borrowed ? borrowed->bytes : 0));
        if (!ramGuard.tryResize(extra)) return false;
        logicalBytes = bytes;
        return true;
      }

      // Optional work can take a larger cache share if it fits alongside the
      // other running fields. Keep the charge until this batch releases it.
      bool tryIncreasePins(int64_t bytes) {
        if (bytes <= pins) return true;
        const std::lock_guard<std::mutex> lock(driver->mutex);
        auto extra = bytes - pins;
        if (extra > driver->merger.pinLimit - driver->inFlightPins) return false;
        driver->inFlightPins += extra;
        pins = bytes;
        return true;
      }

      int64_t ramBytes() const { return logicalBytes; }

      void completeAndAdmit() {
        releaseResources(true);
      }

      // The task that admitted this batch has handed its work to batches that
      // run later and keeps only the resources. Running batches alone decide
      // whether the next one is a helper, and a parked admission holds no
      // BackgroundGate permit, so a merge whose only admissions are parked
      // still admits one batch without a permit.
      void park() {
        if (driver == nullptr || parked) return;
        if (std::exchange(helper, false)) BackgroundGate::release();
        const std::lock_guard<std::mutex> lock(driver->mutex);
        parked = true;
        driver->parked++;
        driver->inFlightPins -= std::exchange(pins, 0);
      }

    private:
      void releaseResources(bool runAdmit) {
        MergeAdmissionDriver* target = driver;
        if (target == nullptr) {
          return;
        }
        int32_t releasedStreams = streams;
        bool wasParked = std::exchange(parked, false);
        driver = nullptr;
        streams = 0;
        if (std::exchange(helper, false)) BackgroundGate::release();

        ramGuard.release();

        {
          const std::lock_guard<std::mutex> lock(target->mutex);
          assert(target->inFlight > 0);
          assert(target->inFlightStreams >= releasedStreams);
          if (borrowed) borrowed->busy = false;
          target->inFlight--;
          target->inFlightStreams -= releasedStreams;
          target->inFlightPins -= std::exchange(pins, 0);
          if (wasParked) target->parked--;
        }

        if (runAdmit) {
          target->admitLoop();
        }
      }
    };

    struct Batch {
      SerialLane* lane = nullptr;
      int64_t cost = 0;
      int64_t postingBytes = 0;
      // Estimated merge work, for ordering only (postings and values processed).
      int64_t work = 0;
      int64_t pins = 0;  // cache bytes its reads may hold at once
      int32_t streams = 0;
      std::string name;
      std::vector<MergeFieldInfo> fields;
      Space* space = nullptr;
      FieldMergePlan plan;
      bool bootstrapStoredDictionary = false;
      std::function<void(MergeAdmissionDriver&, Batch&, BatchAdmission&)> body;
    };

  private:
    SegmentMerger& merger;
    IndexRamBudget& budget;
    int32_t maxStreams;
    oneapi::tbb::task_group_context context;
    oneapi::tbb::task_group tg;
    std::mutex mutex;
    SerialLane fields;
    IndexRamBudget::Guard fieldReservation;
    std::vector<Batch> pending;
    int32_t inFlight = 0;
    int32_t inFlightStreams = 0;
    int64_t inFlightPins = 0;
    int32_t parked = 0;  // admissions in inFlight that no running task holds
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

    ~MergeAdmissionDriver() {
      demandRegistration.reset();
      if (!pending.empty()) {
        // Dropping an unstarted range also releases its coordinator's lease.
        // Keep the admission state alive until every such lease is gone.
        context.cancel_group_execution();
        pending.clear();
      }
      merger.reservations.returnWork(fieldReservation);
    }

    void run() {
      if (pending.empty()) return;
      for (auto& batch : pending) {
        fields.bytes = std::max(fields.bytes, batch.cost);
        fields.streams = std::max(fields.streams, batch.streams);
        batch.lane = &fields;
      }
      auto headerMinimum = merger.minimumCompletion(fields.bytes, fields.streams);
      Signal::emit("mergeHeaderLane", &budget, &headerMinimum);
      const auto cap = budget.totalBytes();
      if (cap && headerMinimum > cap) {
        fields.bytes = 0;
        auto fits = [&](const Batch& batch) { return merger.minimumCompletion(batch.cost, fields.streams) <= cap; };
        auto refine = [&](Batch& batch) {
          if (fits(batch)) return;
          auto type = batch.plan.type;
          int32_t flags = batch.plan.flags;
          if (mergesPointRuns(batch.fields, type, flags) ||
              (pricesTermDictionary(type, flags) && merger.postingsWriter.getDirectory().privateTemps.empty()))
            batch.cost = merger.estimateCost(*batch.space, batch.fields, batch.plan, true) + batch.postingBytes;
          if (batch.postingBytes && !fits(batch)) {
            std::vector<MergeFieldInfo*> inputs;
            for (auto& field : batch.fields) inputs.push_back(&field);
            batch.cost -= batch.postingBytes;
            batch.postingBytes = merger.priceTerms(inputs, flags, {}, {});
            batch.cost += batch.postingBytes;
          }
        };
        for (auto& batch : pending) {
          refine(batch);
          if (!fits(batch) && merger.leaveOutIndex(batch, cap)) refine(batch);
          fields.bytes = std::max(fields.bytes, batch.cost);
        }
      }
      auto serialMinimum = merger.minimumCompletion(fields.bytes, fields.streams);
      Signal::emit("mergeSerialLane", &budget, &fields.bytes, &serialMinimum);
      auto guard = merger.reserveFieldLane(fields.bytes, fields.streams, maxStreams);
      if (!guard) {
        auto minimum = merger.minimumCompletion(fields.bytes, fields.streams);
        auto limit = budget.totalBytes();
        if (limit && minimum > limit) throw MergeBudgetLimit(minimum, limit);
        // Publish feasible demand before unwinding so an idle inverter can yield its bytes.
        int64_t demand = 0;
        int32_t streams = 0, count = 0;
        for (const auto& batch : pending) {
          if (streams + batch.streams > maxStreams) continue;
          demand += batch.cost;
          streams += batch.streams;
          ++count;
        }
        Signal::emit("mergeAdmissionDemand", &demand, &streams, &count);
        demandRegistration.publish(demand);
        Signal::emit("postingWorkspaceDenied", &merger.postingsWriter.getDirectory());
        throw MergeBudgetBusy(minimum, demand);
      }
      {
        const std::lock_guard lock(mutex);
        fieldReservation = std::move(*guard);
        inFlightStreams = fields.streams;
      }
      for (;;) {
        admitLoop();
        auto status = tg.wait();
        rethrowCallbackFailure();
        if (status == oneapi::tbb::canceled) throw std::runtime_error("merge work cancelled");
        const std::lock_guard lock(mutex);
        if (pending.empty() && inFlight == 0) break;
      }
    }

    void addRanges(SerialLane& lane, std::vector<Batch>&& ranges) {
      {
        const std::lock_guard lock(mutex);
        if (context.is_group_execution_cancelled()) return;
        pending.reserve(pending.size() + ranges.size());
        for (auto& batch : ranges) {
          batch.lane = &lane;
          pending.push_back(std::move(batch));
        }
        std::sort(pending.begin(), pending.end(), longestFirst);
      }
      admitLoop();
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
            // Batches read their inputs through the cache and pin what they
            // hold. Too many at once would leave it nothing to evict, so this
            // one waits for running ones to end; one alone always runs. It
            // takes no virtual stream slots: a lighter batch may fit beside.
            if (inFlight > parked && candidate.pins > merger.pinLimit - inFlightPins) continue;
            bool borrow = !candidate.lane->busy;
            int32_t streams = borrow ? 0 : candidate.streams;
            if (hypotheticalStreams + streams > maxStreams) continue;
            hypotheticalStreams += streams;
            hypotheticalBatches++;

            // A batch beyond the first running one is a helper: while
            // searches run it needs a BackgroundGate permit. Refused, admission
            // stops until a running batch completes and admits again; with
            // none running the next batch needs no permit, so the merge
            // progresses. Parked admissions are in flight but not running.
            bool helper = inFlight - parked > 0;
            if (helper && !BackgroundGate::tryAcquire()) break;
            auto guard = borrow ? std::optional<IndexRamBudget::Guard>(std::in_place, budget, 0)
                                : budget.tryAcquireGuard(candidate.cost);
            if (!guard) {
              if (helper) BackgroundGate::release();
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
            inFlightStreams += streams;
            inFlightPins += batch.pins;
            if (borrow) batch.lane->busy = true;
            admission = BatchAdmission(*this, std::move(*guard), borrow ? batch.lane : nullptr, batch.cost,
                                    batch.pins, streams, helper);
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

    void admissionCallback() noexcept {
      {
        const std::lock_guard lock(mutex);
        if (!fieldReservation) return;
      }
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
        ReadFrameBinding binding(ReadFrame::independent(&driver->merger.reads.scope));
        Signal::emit("mergeFieldLane", &batch.name, admission.borrowed);
        {
          // What a batch reads is released with the batch: a merger-lifetime
          // pin of every field's inputs outgrows the cache.
          OperationReadScope batchReads;
          ReadFrameBinding batchBinding(ReadFrame::independent(&batchReads.scope));
          batch.body(*driver, batch, admission);
        }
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

  std::span<const MergeInput> inputs;
  OperationReadScope reads;  // Planning, row maps and admission; each batch body reads under its own scope.
  MergeReservations& reservations;
  Space root;
  std::vector<std::unique_ptr<Space>> children;
  PostingsWriter& postingsWriter;
  IndexRamBudget& ramBudget;
  std::mutex stagedRamMutex;
  int64_t stagedUsed = 0;
  int64_t stagedLimit = 0;
  int64_t lateBitmapBytes = 0;
  // Current schema: per-resource stored-fields formats, and text merges drop
  // postings levels and norms it no longer asks for.
  const Schema& schema;
  StoredDictionaryRegistry& storedDictionaries;
  const uint64_t estimatedOutputBytes;
  const int32_t streamBudget;
  const size_t fileBufferBytes;
  int64_t termPartitionMinBytes;
  int64_t termPartitionMinRangeBytes;
  int32_t termPartitionMaxRanges;
  // Replay merges whose per-source term ord maps (replayOrdMapBytes) reach
  // this write them to scratch files instead of the heap.
  int64_t ordMapSpillMinBytes;

  MergeOrder order;
  bool reorder = false;
  // What this merge's running batches may pin of the inputs' cache: half of
  // it. Merges do not count each other's. No limit over uncached files.
  int64_t pinLimit = std::numeric_limits<int64_t>::max();
  uint64_t readWindow = READ_WINDOW_BYTES;
public:
  // Resident descriptor batch and position payload per arbitrary term.
  size_t postingRunBytes = 1 << 20;
  // Bytes of one source stream a term merge keeps pinned over a cached file.
  // A single term larger than this is pinned whole.
  // Smaller over a cache that could not hold a few batches of them.
  static constexpr uint64_t READ_WINDOW_BYTES = 1 << 20;
  static constexpr uint64_t MIN_READ_WINDOW_BYTES = 64 << 10;
  static inline int64_t storedRunBodyBytes = MergeCostModel::STORED_RUN_BODY_BYTES;

  const MergeOrder& placement() const { return order; }

  size_t rowMapBytes() const { return reservations.maps(); }

  int32_t mapDocId(size_t sourceOrd, int32_t localDocId) const {
    return order.mapLocal(sourceOrd, localDocId);
  }

  // Whether this merge wrote its root documents in a planned order rather
  // than concatenating its sources.
  bool reordered() const { return reorder; }

  // Set when the merge drops the inputs' _source_ (the store is off): their
  // source readers by input ordinal, null for an input without one. Values of
  // source-backed stored fields are written out of them into stored fields.
  std::function<std::unique_ptr<SourceReader>(size_t)> openDroppedSource;

  // A field that would hold more than this builds no missing index; 0 leaves
  // only the RAM budget to decide. Merge selection prices by the same limit.
  int64_t indexBuildLimit = 0;

  SegmentMerger(std::span<const MergeInput> inputs,
                PostingsWriter& postingsWriter, MergeReservations& reserves,
                int64_t termPartitionMinBytes, int64_t termPartitionMinRangeBytes,
                int32_t termPartitionMaxRanges, const Schema& schema,
                StoredDictionaryRegistry& storedDictionaries,
                int64_t ordMapSpillMinBytes = MergeCostModel::ORD_MAP_SPILL_MIN_BYTES)
  : inputs(inputs), reservations(reserves), root(SpaceOrdinal::ROOT), postingsWriter(postingsWriter), ramBudget(reserves.budget),
    schema(schema), storedDictionaries(storedDictionaries),
    estimatedOutputBytes(estimateOutputBytes(inputs)),
    streamBudget(MergeCostModel::streamBudgetForBytes(estimatedOutputBytes)),
    fileBufferBytes(postingsWriter.getDirectory().privateTemps.empty() ? 0 :
        std::clamp<uint64_t>(estimatedOutputBytes, 1024, File::NORMAL_WRITE_BUFFER)),
    termPartitionMinBytes(termPartitionMinBytes),
    termPartitionMinRangeBytes(termPartitionMinRangeBytes),
    termPartitionMaxRanges(termPartitionMaxRanges), ordMapSpillMinBytes(ordMapSpillMinBytes), order(inputs, schema.indexSort, reservations)
  {
    boundPins();
    assert(termPartitionMinBytes >= 0 && termPartitionMinRangeBytes > 0);
    assert(termPartitionMaxRanges == MergeCostModel::DERIVED_TERM_RANGES
           || (termPartitionMaxRanges >= 2
               && termPartitionMaxRanges <= MergeCostModel::MAX_TERM_PARTITIONS));
    postingsWriter.setOutputAccounting([this](int64_t delta, bool staging) {
      if (!staging) return true; // The field owns its encoder and finalization workspace.
      const std::lock_guard lock(stagedRamMutex);
      if (delta > stagedLimit - stagedUsed) {
        Signal::emit("mergeStagingRefused");
        return false;
      }
      stagedUsed += delta;
      assert(stagedUsed >= 0);
      return true;
    }, fileBufferBytes ? fileBufferBytes : SIZE_MAX);
  }

  ~SegmentMerger() {
    assert(stagedUsed == 0);
    postingsWriter.setOutputAccounting({});
  }

  // All file buffers and staged streams have closed. Retain the output
  // delete bits and at most one private diff generation through swap.
  void finishedOutput() { reservations.resize(reservations.output, lateBitmapBytes); }

  int64_t outputReservation() const { return reservations.output.size(); }

  std::optional<IndexSortEligibility> merge() {
    const auto& plan = order.evidence();
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    auto guard = MemPool::threadLocalPoolGuard();
    prepareRoot();
    // Set maxDoc to total number of live documents
    postingsWriter.setMaxDoc(root.maxDoc);
    planReorder(plan);

    MERGER_DEBUG("SegmentMerger: total live docs to merge: {}, estimated bytes: {}, stream budget: {}",
                 root.maxDoc, estimatedOutputBytes, streamBudget);
    // Price required row-space metadata before buying inline staging.
    reservations.require(reservations.output, outputFloor(2));
    writeRootVersions();
    prepareChildren();
    assert(!reorder || children.empty());
    Signal::emit("mergeRowMaps", this);
    std::vector<MergeAdmissionDriver::Batch> batches;
    Signal::emit("mergePostingPlan", &postingsWriter.getDirectory(), &postingRunBytes);
    lateBitmapBytes = (int64_t)screaming::FixedBitSet::sizeInWords(root.maxDoc) * sizeof(uint64_t);
    size_t largestDiff = 0;
    for (const auto& src : inputs)
      largestDiff = std::max(largestDiff, (size_t)screaming::FixedBitSet::sizeInWords(src.core->rootReader().maxDoc()));
    lateBitmapBytes += sizeof(LiveDocs) + largestDiff * sizeof(uint64_t);
    planFields(root, batches);
    for (auto& child : children) planFields(*child, batches);
    if (batches.empty()) reservations.require(reservations.output, outputFloor(2));
    std::sort(batches.begin(), batches.end(), MergeAdmissionDriver::longestFirst);

    MergeAdmissionDriver driver(*this, ramBudget, streamBudget, std::move(batches));
    driver.run();
    order.releaseReplay();

    // Caller is responsible for calling postingsWriter.finish()
    // so it can collect the filenames written.
    return plan;
  }

private:
  int64_t outputFloor(int32_t streams) const {
    // Physical spill files retain their buffers through finish. Include the
    // primary file and the streams already opened for row-space metadata.
    return lateBitmapBytes + (std::max(2, streams) + 1) * (int64_t)fileBufferBytes;
  }

  void reserveMetadata(IndexRamBudget::Guard& lease, int64_t bytes) {
    assert(!stagedUsed);
    stagedLimit = 0;
    reservations.resize(reservations.output, outputFloor(2));
    if (&lease == &reservations.children) {
      auto minimum = reservations.minimum(lease, bytes);
      Signal::emit("mergeChildMinimum", &ramBudget, &minimum);
    }
    reservations.require(lease, bytes);
    auto extra = std::clamp<int64_t>(reservations.available(), 0, 64 << 10);
    if (reservations.resize(reservations.output, outputFloor(2) + extra)) stagedLimit = extra;
  }

  int64_t minimumCompletion(int64_t lane, int32_t streams) const {
    return reservations.minimum(reservations.output, lane + outputFloor(streams));
  }

  std::optional<IndexRamBudget::Guard> reserveFieldLane(int64_t lane, int32_t streams, int32_t& maxStreams) {
    // All pre-field checkouts are closed. Claim the minimum in one operation,
    // then buy further file slots and inline staging only with spare capacity.
    assert(!stagedUsed);
    const int64_t minimum = outputFloor(streams) + lane;
    if (!reservations.resize(reservations.output, minimum)) return {};
    auto cap = ramBudget.totalBytes();
    int64_t spare = cap ? std::max<int64_t>(0, cap - ramBudget.reservedBytes()) : INT64_MAX;
    auto files = postingsWriter.getDirectory().preferredMergeOutputFiles();
    maxStreams = (int32_t)std::clamp<uint64_t>(files ? files - 1 : 0, streams, maxStreams);
    Signal::emit("mergeOutputStreams", &maxStreams);
    if (fileBufferBytes) {
      int32_t extra = (int32_t)std::min<int64_t>(maxStreams - streams, spare / (int64_t)fileBufferBytes);
      maxStreams = streams + extra;
      spare -= extra * (int64_t)fileBufferBytes;
    }
    // Each open stream can stage up to its ordinary file threshold. Share
    // the available capacity when a tight cap cannot cover them all.
    int64_t desired = std::clamp<uint64_t>(estimatedOutputBytes, 64 << 10,
        (uint64_t)maxStreams * PostingsWriter::RAM_SPILL_BYTES);
    stagedLimit = std::min(desired, spare);
    if (!reservations.resize(reservations.output, outputFloor(maxStreams) + lane + stagedLimit)) {
      maxStreams = streams;
      stagedLimit = 0;
    }
    return reservations.output.splitWork(lane);
  }

  void prepareRoot() {
    auto& space = root;
    space.segs.reserve(inputs.size());
    space.fieldCursors.reserve(inputs.size());  // This is important since we take pointers to these! Pool allocate later...

    int64_t totalLive = 0;  // used to set each segment base, will be equal to total live docs after the loop
    for (size_t i = 0; i < inputs.size(); i++) {
      auto* preader = &inputs[i].core->rootReader();
      auto segLiveDocs = inputs[i].live.get();
      
      MERGER_DEBUG("SegmentMerger: segment {}, maxDoc={}, liveDocs={}",
               i, preader->maxDoc(), segLiveDocs ? segLiveDocs->numLive() : preader->maxDoc());
      
      space.fieldCursors.emplace_back(*preader);
      FieldCursor& fieldCursor = space.fieldCursors.back();

      int32_t numLive = segLiveDocs ? segLiveDocs->numLive() : preader->maxDoc();
      space.segs.emplace_back(preader, &fieldCursor, numLive, 0, (int)i, &order.source(i));
      totalLive += numLive;
    }
    space.maxDoc = (int32_t)totalLive;

  }

  void prepareChildren() {
    std::set<std::string> paths;
    for (const auto& input : inputs) {
      for (size_t i = 1; i < input.core->spaces().size(); i++) paths.emplace(input.core->spaces()[i].path);
    }
    std::map<std::string, Space*, std::less<>> spaces;
    for (const auto& path : paths) {
      auto parentPath = spaceParentPath(path);
      auto found = spaces.find(parentPath);
      Space* parent = parentPath.empty() ? &root : found == spaces.end() ? nullptr : found->second;
      if (!parent) continue;
      auto space = std::make_unique<Space>(SpaceOrdinal::ROOT);
      space->segs.reserve(inputs.size());
      space->fieldCursors.reserve(inputs.size());
      int64_t total = 0;
      for (size_t i = 0; i < inputs.size(); i++) {
        auto* reader = inputs[i].core->spaceReader(path);
        const auto& owner = parent->segs[i];
        int32_t count = 0;
        if (reader && owner.numLive) {
          if (owner.numLive == owner.postingsReader->maxDoc()) count = reader->maxDoc();
          else {
            OwnershipShape::Cursor cursor(*inputs[i].core->ownership(path));
            for (int32_t p = 0; p < owner.postingsReader->maxDoc(); p++) {
              if (!owner.isLive(p)) continue;
              auto family = cursor.seek(p);
              count += family.end - family.first;
            }
          }
        }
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
      int64_t shapeBytes = OwnershipWriter::workspaceBytes(parent->maxDoc, space->maxDoc, reverseMap);
      int64_t mapBytes = 0;
      for (const auto& child : space->segs) {
        if (child.numLive && child.numLive != child.postingsReader->maxDoc())
          mapBytes += (int64_t)child.postingsReader->maxDoc() * sizeof(int32_t);
      }
      auto wanted = reservations.children.size() + shapeBytes + mapBytes;
      reserveMetadata(reservations.children, wanted);
      auto shapeRam = reservations.children.splitWork(shapeBytes);
      auto release = scope_guard([&] { reservations.returnWork(shapeRam); });
      OwnershipWriter shape(postingsWriter, reverseMap);
      int32_t end = 0, owners = 0;
      for (size_t i = 0; i < inputs.size(); i++) {
        const auto& owner = parent->segs[i];
        auto& child = space->segs[i];
        auto* reader = inputs[i].core->spaceReader(path);
        if (child.numLive && child.numLive != reader->maxDoc()) {
          child.remap.assign(reader->maxDoc(), -1);
        }
        int32_t local = 0;
        std::optional<OwnershipShape::Cursor> cursor;
        if (reader) cursor.emplace(*inputs[i].core->ownership(path));
        if (!owner.numLive) continue;
        for (int32_t p = 0; p < owner.postingsReader->maxDoc(); p++) {
          if (!owner.isLive(p)) continue;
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
    auto next = [](Segment& seg) {
      while (seg.fieldCursor->next())
        if (!isGeneratedField((std::string_view)seg.fieldCursor->name())) return true;
      return false;
    };
    auto fnameComp = [](const Segment& a, const Segment& b){ return b.fieldCursor->name() < a.fieldCursor->name(); };
    std::vector<Segment*> segPtrs;
    segPtrs.reserve(space.segs.size());
    for (auto& seg : space.segs) {
      if (seg.fieldCursor && next(seg)) segPtrs.push_back(&seg);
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
        segField.reader = segField.seg->postingsReader;

        // increment to next field name and fix up heap
        if (!next(fieldPQ.top())) {
          fieldPQ.removeTop();
        } else {
          fieldPQ.updateTop();
        }
      }

      // A marked source can opt the output into the column even if its
      // populated rows were deleted. Its postings and norms still drop out.
      bool sourceHasEnds = std::ranges::any_of(batch.fields, [](const auto& f) { return f.record->valueEnds(); });

      // Stored resources describe chunks across fields. Ordinary records
      // contribute type, flags and codec parts only if a populated row survives.
      inspectMergeRead(MergeReadOrigin::INPUT, [&] {
        std::erase_if(batch.fields, [](const auto& f) { return !f.record->stored() && !hasLiveFieldValues(f); });
      });
      if (batch.fields.empty()) continue;

      // Check before route selection, cost estimation, or dispatching field work.
      for (const auto& field : batch.fields) {
        requireCompatibleType(*batch.fields.front().record, *field.record);
        // A merged string field keeps either its terms or its bytes column, so
        // mixed sources would lose the values of the column-only ones.
        if (FieldType::storage(field.record->type) == FieldType::Storage::TERMS &&
            MergeFieldSignature::hasBytesColumn(*field.record) !=
                MergeFieldSignature::hasBytesColumn(*batch.fields.front().record))
          throw mixedStringStorage(batch.name);
      }

      // If merging would break any of the segment max constraints (i.e. number of unique terms in a field)
      // we could bail early.

      batch.plan = planFieldMerge(batch.fields, schema.getFieldTypePtr(batch.name), sourceHasEnds);
      priceBatch(batch);
      if (indexBuildLimit > 0 && batch.cost > indexBuildLimit) leaveOutIndex(batch, indexBuildLimit);
      batch.work = estimateWork(batch.fields, batch.plan);
      if (batch.fields[0].record->stored()) {
        auto format = storedFormat(batch.name);
        batch.bootstrapStoredDictionary = format.codec == StoredChunkFormat::ZSTD && format.dictionaryBytes
            && !storedDictionaries.hasDictionary(batch.name, format);
        if (batch.bootstrapStoredDictionary) batch.cost += StoredChunkCompressor::dictionaryTrainingBytes(format);
        std::string_view resource = batch.name;
        Signal::emit("storedFieldsMergePlan", &resource, &batch.cost, &batch.bootstrapStoredDictionary);
      }
      batch.pins = estimatePins(batch.fields, batch.plan);
      if (batch.plan.commonGrams) {
        auto name = commonGramName(batch.name);
        for (auto& input : batch.fields) {
          int32_t ordinal = input.reader->findOrdinal(name);
          if (ordinal >= 0) input.grams = input.reader->decodeField(ordinal);
        }
      }
      batch.body = [this](MergeAdmissionDriver& driver, MergeAdmissionDriver::Batch& current,
                          MergeAdmissionDriver::BatchAdmission& admission) {
        mergeField(*current.space, current, driver, admission);
      };
      batches.push_back(std::move(batch));
    }
  }

  void priceBatch(MergeAdmissionDriver::Batch& batch) const {
    batch.cost = estimateCost(*batch.space, batch.fields, batch.plan);
    batch.postingBytes = 0;
    if (reorder && !batch.fields.front().record->stored()) {
      batch.postingBytes = pricePostingStreams(batch.fields, batch.plan);
      batch.cost += batch.postingBytes;
    }
    batch.streams = estimateStreams(batch.fields, batch.plan);
  }

  // Building the index the schema asks for can cost more than the merge may
  // hold. The index is optional, so merge what the sources have instead; a
  // later merge can still build it. Returns whether that is cheaper.
  bool leaveOutIndex(MergeAdmissionDriver::Batch& batch, int64_t limit) const {
    if (!batch.plan.currentType || FieldType::storage(batch.plan.type) != FieldType::Storage::INT64)
      return false;
    auto wanted = batch.plan;
    batch.plan = planFieldMerge(batch.fields, nullptr);
    int64_t cost = batch.cost, postingBytes = batch.postingBytes;
    int32_t streams = batch.streams;
    priceBatch(batch);
    if (batch.cost < cost) {
      LOG_INFO("Merge does not build the index=\"{}\" structures of field '{}': that needs {} bytes, over {}",
               wanted.currentType->flags_ & FieldType::INDEX_DOCS ? "match" : "range", batch.name, cost, limit);
      return true;
    }
    batch.plan = wanted;
    batch.cost = cost;
    batch.postingBytes = postingBytes;
    batch.streams = streams;
    return false;
  }

  static uint64_t estimateOutputBytes(std::span<const MergeInput> inputs) {
    uint64_t total = 0;
    for (const auto& input : inputs) {
      uint64_t bytes = input.core->sizeInBytes();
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
    return hasLiveFieldValue(*seg.postingsReader, *field.record, seg.numLive,
                                    [&](int32_t row) { return seg.isLive(row); });
  }

  // Whether every source that holds values also holds their postings.
  template <class Fields>
  static bool allIndexed(const Fields& fields) {
    return std::ranges::all_of(fields, [](const auto& field) {
      return field.record->numValues == 0 || (field.record->flags & FieldType::INDEX_DOCS);
    });
  }

  // Numeric postings are built from the columns when a source lacks its own:
  // values must not disappear behind a partial dictionary.
  template <class Fields>
  static bool rebuildsNumericTerms(const Fields& fields, FieldType::Type type, int32_t allFlags) {
    return FieldType::storage(type) == FieldType::Storage::INT64 && (allFlags & FieldType::INDEX_DOCS)
        && !allIndexed(fields);
  }

  // Points, and numeric postings built from the columns, merge one run of
  // (value, docid) pairs per source.
  template <class Fields>
  static bool mergesPointRuns(const Fields& fields, FieldType::Type type, int32_t allFlags) {
    return hasOneDimensionalPoints(type, allFlags) || rebuildsNumericTerms(fields, type, allFlags);
  }

  static int32_t gramDivisor(const FieldType* type) {
    return type && type->type_ == FieldType::TEXT ? static_cast<const TextFieldType*>(type)->commonGrams : 0;
  }

  // Over MergeFieldInfo or FieldCostSource: both name the record `record`.
  template <class Fields>
  static FieldMergePlan planFieldMerge(const Fields& fields, const FieldType* current, bool sourceHasEnds = false) {
    auto type = fields.front().record->type;
    auto fingerprint = fields.front().record->analysisFingerprint();
    int32_t flags = 0;
    int32_t commonFlags = ~0, indexedFlags = 0;
    auto storage = FieldType::storage(type);
    for (const auto& field : fields) {
      if (fingerprint && fingerprint != field.record->analysisFingerprint()) fingerprint = 0;
      flags |= field.record->flags;
      if (storage == FieldType::Storage::TEXT && (field.record->flags & FieldType::INDEX_DOCS)) {
        commonFlags &= field.record->flags;
        indexedFlags |= field.record->flags;
      }
    }
    bool keepEnds = false;
    if (storage == FieldType::Storage::TEXT) {
      // Unindexed text contributes presence. Indexed sources limit the
      // postings levels and norms the output can use.
      constexpr int32_t upperLevels = FieldType::INDEX_DOCS_FREQS_POSITIONS & ~FieldType::INDEX_DOCS;
      int32_t levels = (indexedFlags & FieldType::INDEX_DOCS)
          ? FieldType::INDEX_DOCS | (commonFlags & upperLevels) : 0;
      bool norms = (indexedFlags & FieldType::OMIT_NORMS) == 0;
      if (current && current->type_ == type && (current->flags_ & FieldType::INDEX_DOCS)) {
        levels &= current->flags_ | ~upperLevels;
        norms = norms && current->hasNorms();
      }
      flags = (flags & ~(FieldType::INDEX_DOCS_FREQS_POSITIONS | FieldType::OMIT_NORMS)) | levels;
      if (FieldType::hasFreqs(flags) && !norms) flags |= FieldType::OMIT_NORMS;
      keepEnds = sourceHasEnds && FieldType::hasPositions(flags) && targetEnablesValueEnds(current);
    } else if (storage == FieldType::Storage::INT64) {
      // Numeric acceleration structures follow the current schema when the
      // batch can afford it. Otherwise keep the complete source indexes.
      constexpr int32_t indexFlags = FieldType::INDEX_DOCS_FREQS_POSITIONS | FieldType::INDEX_RANGE;
      if (current && current->type_ == type) flags = (flags & ~indexFlags) | (current->flags_ & indexFlags);
      else if (!allIndexed(fields)) flags &= ~FieldType::INDEX_DOCS_FREQS_POSITIONS;
    }
    int32_t commonGrams = type == FieldType::TEXT && FieldType::hasPositions(flags) ? gramDivisor(current) : 0;
    return {current, type, flags, keepEnds, fingerprint, commonGrams};
  }

  static int64_t pointValueBound(const MergeFieldInfo& field) {
    auto& seg = *field.seg;
    auto& info = *field.record;
    if (!seg.hasDeletes()) return info.numValues;
    if (info.numValues == info.docsWithField) return std::min(seg.numLive, info.docsWithField);
    return info.numValues;
  }

  static int64_t survivingPointBound(const MergeFieldInfo& field) {
    auto& seg = *field.seg;
    auto& info = *field.record;
    if (!seg.hasDeletes() || info.numValues == info.docsWithField) return pointValueBound(field);
    OperationReadScope reads;
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    ColumnShape shape(*seg.postingsReader, info);
    ColumnShape::Cursor cursor(shape);
    const int32_t maxDoc = seg.postingsReader->maxDoc();
    bool survivors = seg.numLive <= maxDoc - seg.numLive;
    int64_t values = 0;
    if (seg.rootMap) {
      const auto& bits = *seg.rootMap->live;
      auto next = [&](int32_t from) {
        if (from == maxDoc) return maxDoc;
        return survivors ? bits.nextSetBit(from, maxDoc) : bits.nextClearBit(from);
      };
      for (int32_t doc = next(0); doc < maxDoc; doc = next(doc + 1))
        if (cursor.seek(doc)) values += cursor.count();
    } else {
      // Child compaction has a dense local remap instead of root live words.
      for (int32_t doc = 0; doc < maxDoc; ++doc)
        if (seg.isLive(doc) == survivors && cursor.seek(doc)) values += cursor.count();
    }
    Signal::emit("countPointSpans", seg.postingsReader, (void*)&info);
    return survivors ? values : info.numValues - values;
  }

  int64_t postingHeaderBound(std::span<MergeFieldInfo*> fields, int flags,
                             std::optional<std::string_view> lower = {}, std::optional<std::string_view> upper = {}) const {
    using Bounds = field_parts::DictionaryBounds;
    std::vector<const MergeFieldInfo*> sorted;
    for (auto* field : fields) {
      auto bounds = field->record->dictionaryBounds();
      if (!bounds || !boundsExcludeTermRange(*bounds, lower, true, upper, false)) sorted.push_back(field);
    }
    if (std::ranges::none_of(sorted, [](auto* f) {
          return f->seg->rootMap && f->seg->rootMap->kind != MergeOrder::Class::CONTIGUOUS;
        })) return 0;
    auto lo = [](auto* field) {
      auto bounds = field->record->dictionaryBounds();
      return bounds ? std::string_view(bounds->lower) : std::string_view{};
    };
    std::ranges::sort(sorted, {}, lo);
    int64_t maximum = 0;
    for (size_t i = 0; i < sorted.size();) {
      size_t begin = i;
      int64_t docs = 0, deltas = 0;
      bool mixed = false;
      std::optional<std::string_view> last;
      do {
        auto& field = *sorted[i++];
        const auto& seg = *field.seg;
        mixed |= seg.rootMap && seg.rootMap->kind != MergeOrder::Class::CONTIGUOUS;
        auto bounds = field.record->dictionaryBounds();
        if (!bounds || bounds->upperMode == Bounds::Upper::UNBOUNDED) last.reset();
        else if (i == begin + 1 || last)
          last = std::max(last.value_or(std::string_view{}), std::string_view(bounds->upper));
        if (!seg.arbitrary()) continue;
        const auto& totals = field.record->indexedTotals();
        int64_t df = std::min<int64_t>(field.record->docsWithField, totals.sumDocFreq - totals.numTerms + 1);
        if (df > 1) {
          docs += std::min<int64_t>(df, seg.numLive);
          if (FieldType::hasPositions(flags)) {
            deltas += externalPositionBound(df, df + totals.sumTotalTermFreq - totals.sumDocFreq);
          }
        }
      } while (i < sorted.size() && (!last || lo(sorted[i]) <= *last));
      if (mixed) maximum = std::max(maximum, postingWorkspaceBytes(flags, i > begin + 1 ? i - begin : 0,
          docs, deltas, postingRunBytes, postingsWriter.getDirectory().privateTemps.empty()));
    }
    return maximum;
  }

  int64_t pricePostingStreams(std::span<MergeFieldInfo> fields, const FieldMergePlan& plan) const {
    if (!(plan.flags & FieldType::INDEX_DOCS) || rebuildsNumericTerms(fields, plan.type, plan.flags)) return 0;
    std::vector<MergeFieldInfo*> inputs;
    for (auto& field : fields) inputs.push_back(&field);
    return postingHeaderBound(inputs, plan.flags);
  }

  struct StoredBody {
    int32_t dest;
    uint32_t length;
    uint64_t offset;
    size_t payloadBytes() const { return length; }
  };
  using StoredRuns = DestinationRuns<StoredBody, offsetof(StoredBody, offset)>;

  StoredRuns::Plan storedRunPlan(std::span<const MergeFieldInfo> fields) const {
    size_t docs = 0, bytes = 0;
    for (auto& field : fields) {
      if (!field.seg->arbitrary()) continue;
      auto& part = *field.record->stored();
      docs += field.seg->numLive;
      auto chunks = std::min(field.seg->numLive, part.numChunks);
      bytes += (size_t)chunks * part.maxChunkBytes;
    }
    bool resident = postingsWriter.getDirectory().privateTemps.empty();
    return StoredRuns::Plan::make(docs, bytes, 32768,
                                  storedRunBodyBytes, resident);
  }

  static bool pricesTermDictionary(FieldType::Type type, int flags) {
    auto storage = FieldType::storage(type);
    return (flags & FieldType::INDEX_DOCS) && (storage == FieldType::Storage::TEXT || storage == FieldType::Storage::TERMS);
  }

  // Every block separator is a prefix of an input term. Refine the resident
  // trie bound only when the header price would otherwise park the merge.
  static size_t longestDictionaryTerm(std::span<const MergeFieldInfo> fields) {
    size_t longest = 0;
    for (const auto& field : fields) {
      auto count = field.record->indexedTotals().numTerms;
      if (!count) continue;
      OperationReadScope reads;
      ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
      MemPool pool;
      TermsEnum terms(pool, *field.reader, *field.record, TermsEnum::Exact{});
      TermsEnum::OrdinalCursor block;
      for (int64_t i = 0; i < count; ++i) {
        terms.seekOrd(i, block);
        longest = std::max(longest, std::string_view(terms.term()).size());
        if (longest == PackedTerm::MAX_LEN) return longest;
      }
    }
    return longest;
  }

  int64_t estimateCost(const Space& space, std::span<const MergeFieldInfo> fields, const FieldMergePlan& plan,
                       bool refine = false) const {
    assert(!fields.empty());
    if (fields[0].record->stored()) {
      StoredChunkFormat format = storedFormat(std::string_view(fields[0].record->name));
      int64_t largest = format.chunkTarget, orderedReaders = 0, largestTransient = 0;
      bool stage = false;
      uint64_t namesBound = StoredFieldIds::LIMIT;  // the output can use any shared id
      for (const auto& field : fields) {
        auto& part = *field.record->stored();
        largest = std::max(largest, part.maxChunkBytes);
        namesBound += std::min<uint64_t>(UINT32_MAX - namesBound, part.namesBytes);
        auto bytes = std::max<int64_t>(format.chunkTarget, part.maxChunkBytes)
            + StoredChunkDecompressor::contextBytes(part.codec);
        if (field.seg->rootMap && field.seg->rootMap->kind == MergeOrder::Class::MONOTONE)
          orderedReaders += bytes;
        else largestTransient = std::max(largestTransient, bytes);
        stage |= field.seg->arbitrary();
      }
      // The output can cross the target by one source document. The input
      // readers coexist during interleave; arbitrary staging visits one at a time.
      // Every encoded field used at least two bytes for its ID and count.
      // The merged table can widen the ID by at most four varint bytes.
      auto idBytes = std::max<int64_t>(1, (std::bit_width(namesBound) + 6) / 7);
      auto output = format.chunkTarget + largest + largest / 2 * (idBytes - 1) + (int64_t)sizeof(int32_t);
      return (int64_t)storedRunPlan(fields).workspace() + MergeCostModel::storedFieldsBytes(output) + StoredFieldsWriter::directoryWorkspaceBytes(space.maxDoc)
          + StoredChunkCompressor::contextBytes(format, output) + orderedReaders + largestTransient
          + (stage ? largest : 0);
    }

    bool points = mergesPointRuns(fields, plan.type, plan.flags);
    std::vector<FieldCostSource> sources;
    sources.reserve(fields.size());
    for (const auto& field : fields) {
      sources.push_back({field.record.get(),
                         points ? (refine ? survivingPointBound(field) : pointValueBound(field)) : field.record->numValues,
                         field.seg->postingsReader->maxDoc(), field.seg->arbitrary(), {}});
    }
    FieldCostContext context;
    context.mergedMaxDoc = space.maxDoc;
    context.rootSpace = space.ordinal == SpaceOrdinal::ROOT;
    context.rootMaxDoc = root.maxDoc;
    context.reorder = reorder;
    context.filesystemTemps = !postingsWriter.getDirectory().privateTemps.empty();
    if (refine && !context.filesystemTemps && pricesTermDictionary(plan.type, plan.flags))
      context.longestTerm = longestDictionaryTerm(fields);
    context.ordMapSpillMinBytes = ordMapSpillMinBytes;
    context.idFilter = postingsWriter.idFilterOptions;
    return estimateFieldCost(sources, context, plan);
  }

public:
  // One source of a field's merge, as its cost estimate sees it.
  struct FieldCostSource {
    const DecodedFieldRecord* record;
    int64_t pointValues;  // point values the merge may emit; numValues bounds them
    int32_t maxDoc;       // the source's rows in this space
    bool arbitrary = false;  // its rows land out of source order (an index sort)
    FieldRecordHeader header{};  // Admission can price TEXT from the header alone.
  };

  // Merge-wide inputs to a field's cost.
  struct FieldCostContext {
    const FieldType* currentType = nullptr;  // the field in the current schema, if defined
    int64_t mergedMaxDoc = 0;  // the merged row space
    bool rootSpace = false;
    int64_t rootMaxDoc = 0;  // merged root rows: a reordered text field's norms
    bool reorder = false;    // the merge writes rows in a planned order
    bool filesystemTemps = false;
    size_t longestTerm = PackedTerm::MAX_LEN;  // bounds the term dictionary trie
    int64_t ordMapSpillMinBytes = MergeCostModel::ORD_MAP_SPILL_MIN_BYTES;
    IdFilter::Options idFilter;
    bool keepValueEnds = false;
  };

  static bool targetEnablesValueEnds(const FieldType* target) {
    return target && target->type_ == FieldType::TEXT && FieldType::hasPositions(target->flags_) && !target->isPluginOutput()
        && static_cast<const TextFieldType&>(*target).endpos;
  }

private:
  static int64_t numberInputBytes(const DecodedFieldRecord& record, int32_t maxDoc, bool arbitrary) {
    uint64_t bytes = record.docsBitmap().bytes;
    const auto* ends = record.valueEnds();
    if (const auto* column = ends ? &ends->number : record.numberColumn()) {
      // A payload window may extend past its aligned page.
      bytes += column->indexBytes + record.endValueRanks().bytes
          + std::min(column->blocksBytes + LinearPack::TAIL_PAD, 2 * ColumnRange::PAGE_BYTES);
    }
    if (arbitrary && record.docsWithField < maxDoc)
      bytes += sizeof(int32_t) * (1 + ceilDiv((uint32_t)maxDoc, screaming::BitSet::BUCKET_SIZE));
    return (int64_t)bytes + sizeof(IntColReader) + sizeof(IntColReader::BlockValues)
        + sizeof(OperationReadScope) + sizeof(ColumnRange) + sizeof(DocsReader)
        + sizeof(screaming::BitSet::Iterator);
  }

  static int64_t numberOutputBytes(FieldRecordHeader header, int64_t values, int64_t docs, bool ranks) {
    return (int64_t)IntColWriter::workspaceBytes(header, values, ranks)
        + (ranks ? (int64_t)MonoWriter::workspaceBytes(docs) : 0);
  }

  static int64_t dictionaryRoutingBytes(uint64_t terms, bool filesystemTemps, size_t longestTerm) {
    return (int64_t)TextWriter::routingWorkspace(terms, filesystemTemps, longestTerm);
  }

  static int64_t textAdmissionBytes(std::span<const FieldCostSource> fields, const FieldCostContext& context) {
    FieldRecordHeader merged;
    merged.type = FieldType::TEXT;
    uint64_t terms = 0;
    int64_t docs = 0, values = 0, pins = 0;
    bool ranks = false;
    for (const auto& field : fields) {
      const auto& header = field.header;
      merged.flags |= header.flags;
      terms += header.indexedTotals.numTerms;
      docs += header.docsWithField;
      if (!context.keepValueEnds) continue;
      using F = NumColumnFormat;
      bool hasEnds = header.columnKind() == field_parts::ColumnKind::VALUE_ENDS;
      values += hasEnds ? header.numValues : header.docsWithField;
      bool hasRanks = header.parts.has(FieldPart::VALUE_RANKS);
      ranks |= hasRanks;
      using Bits = screaming::BitSet;
      int64_t buckets = std::min((uint32_t)header.docsWithField, ceilDiv((uint32_t)field.maxDoc, Bits::BUCKET_SIZE));
      int64_t bytes = header.parts.has(FieldPart::DOCS)
          ? sizeof(uint16_t) + buckets * (Bits::DENSE_CONTAINER_SIZE + sizeof(Bits::BucketDescriptor)) : 0;
      if (context.reorder && header.docsWithField < field.maxDoc)
        bytes += sizeof(int32_t) * (1 + buckets);
      if (hasEnds) {
        // Ends have zones and visit orders, with no sketch or sums.
        bytes += F::LeafMeta::minimumIndexBytes(header.numValues) + 2 * ColumnRange::PAGE_BYTES;
        if (hasRanks) bytes += MonoWriter::workspaceBytes(header.docsWithField);
      }
      bytes += sizeof(IntColReader) + sizeof(IntColReader::BlockValues) + sizeof(OperationReadScope)
          + sizeof(ColumnRange) + sizeof(DocsReader) + sizeof(screaming::BitSet::Iterator);
      pins = context.reorder ? pins + bytes : std::max(pins, bytes);
    }
    if (!(merged.flags & FieldType::INDEX_DOCS)) return MergeCostModel::LIGHT_BYTES;
    int64_t ends = context.keepValueEnds ? pins + numberOutputBytes(merged, values, docs, ranks) : 0;
    auto routing = dictionaryRoutingBytes(terms, context.filesystemTemps, context.longestTerm);
    int64_t reorderBytes = context.reorder ? context.rootMaxDoc * MergeCostModel::REORDER_NORM_BYTES : 0;
    return 2 * docs + reorderBytes + std::max(routing + MergeCostModel::LIGHT_BYTES, ends);
  }

  template <class Fields, class Record, class MaxDoc, class Arbitrary>
  static int64_t numberMergeBytes(const Fields& fields, FieldRecordHeader header, bool reorder,
                                  Record record, MaxDoc maxDoc, Arbitrary arbitrary) {
    int64_t values = 0, docs = 0, pins = 0;
    bool ranks = header.type == FieldType::INTERVAL;
    for (const auto& field : fields) {
      const auto& info = record(field);
      if (!info.numberColumn() && header.type != FieldType::TEXT) continue;
      values += info.valueEnds() || info.numberColumn() ? info.numValues : info.docsWithField;
      docs += info.docsWithField;
      ranks |= bool(info.endValueRanks());
      auto bytes = numberInputBytes(info, maxDoc(field), arbitrary(field));
      pins = reorder ? pins + bytes : std::max(pins, bytes);
    }
    return pins + numberOutputBytes(header, values, docs, ranks);
  }

public:
  // RAM a non-stored field's merge holds at its peak, from its sources'
  // field infos. estimateCost prices a merger's batches with it; merge
  // selection prices candidates with it before a merger exists.
  static int64_t estimateFieldCost(std::span<const FieldCostSource> fields, const FieldCostContext& context) {
    assert(!fields.empty());
    if (!fields.front().record) return textAdmissionBytes(fields, context);
    return estimateFieldCost(fields, context, planFieldMerge(fields, context.currentType, context.keepValueEnds));
  }

private:
  static int64_t estimateFieldCost(std::span<const FieldCostSource> fields, const FieldCostContext& context,
                                   const FieldMergePlan& plan) {
    auto type = plan.type;
    int32_t allFlags = plan.flags;
    auto storage = FieldType::storage(type);
    const bool pointRuns = mergesPointRuns(fields, type, allFlags);

    int64_t numValues = 0;
    int64_t docsWithField = 0;
    int64_t synthesizedPointValues = 0;
    bool ordColumn = true;
    bool replay = false;
    int64_t arbitraryPointValues = 0;
    for (const auto& field : fields) {
      assert(compatiblePersistedType(*fields.front().record, *field.record));
      assert(storage != FieldType::Storage::TERMS ||
             (field.record->bytesColumn() != nullptr) == (fields.front().record->bytesColumn() != nullptr));
      ordColumn = ordColumn && mergesOrdColumn(*field.record);
      replay = replay || replaysOrdColumn(*field.record);
      docsWithField += field.record->docsWithField;
      auto values = pointRuns ? field.pointValues : field.record->numValues;
      numValues += values;
      if (!field.record->points()) {
        synthesizedPointValues += values;
      } else if (field.arbitrary) {
        arbitraryPointValues += values;
      }
    }
    // The field or lexical range adds its posting workspace to this codec cost.
    int64_t reorderBytes = 0;
    // Numeric reorder is charged with its input cursors.
    if (context.reorder && storage != FieldType::Storage::INT64) {
      if (storage == FieldType::Storage::TEXT) reorderBytes = context.rootMaxDoc * MergeCostModel::REORDER_NORM_BYTES;
      else if (fields.front().record->bytesColumn() || (ordColumn && replay)) {
        for (const auto& field : fields) {
          auto maxDoc = field.maxDoc;
          if (field.arbitrary && field.record->docsWithField < maxDoc)
            reorderBytes += sizeof(int32_t) * (1 + ceilDiv((uint32_t)maxDoc, screaming::BitSet::BUCKET_SIZE));
        }
      } else reorderBytes = context.mergedMaxDoc * MergeCostModel::REORDER_RANK_BYTES;
    }
    FieldRecordHeader numberHeader;
    numberHeader.type = type;
    numberHeader.flags = allFlags;
    auto numberBytes = [&] {
      return numberMergeBytes(fields, numberHeader, context.reorder,
          [](const auto& f) -> const auto& { return *f.record; },
          [](const auto& f) { return f.maxDoc; }, [](const auto& f) { return f.arbitrary; });
    };
    if (fields.front().record->bytesColumn()) {
      // Different fixed strides can also require an output end-offset column.
      reorderBytes += MonoWriter::workspaceBytes(numValues);
      // For TERMS, both admission and field planning supply a single string
      // layout. A bytes batch may build a dictionary (mergeStrDictionary).
      if (storage == FieldType::Storage::TERMS) {
        uint64_t plainBytes = 0, entries = 0, inputEntries = 0;
        for (const auto& field : fields) {
          const auto* column = field.record->bytesColumn();
          assert(column);
          plainBytes += column->plainBytes();
          entries += column->dictionary() ? column->entries : (uint64_t)field.record->numValues;
          inputEntries += column->entries;
        }
        // Each input dictionary also maps its entries to insertion ids.
        reorderBytes += (int64_t)(StringDictionary::buildBytesBound(plainBytes, entries) + inputEntries * sizeof(uint32_t));
      }
      if (allFlags & FieldType::MULTI_VALUED) {
        reorderBytes += MonoWriter::workspaceBytes(docsWithField);
        if (std::ranges::any_of(fields, [](const auto& f) { return (bool)f.record->owners(); }))
          reorderBytes += MonoWriter::workspaceBytes(numValues);
      }
      if (storage == FieldType::Storage::VECTOR)
        for (const auto& field : fields) {
          const auto* column = field.record->bytesColumn();
          // A record without a column has no vector values to transcode.
          if (!column) continue;
          auto stride = field_parts::bytesStride(*column, field.record->numValues);
          // A floating input uses at least one byte per dimension. Two f32
          // buffers cover every conversion. BIT never converts to a float.
          if (VectorReader::encodingOf(*field.record) != VectorEncoding::BIT)
            reorderBytes += 2LL * sizeof(float) * stride;
        }
    }
    // Indexes rebuilt beside the values: points, and a root id dictionary's
    // filter, which a staged charge covers again while it lives.
    if (pointRuns) {
      // Rebuilt postings can have a distinct term for every value.
      int64_t termBytes = hasOneDimensionalPoints(type, allFlags) ? 0
          : dictionaryRoutingBytes(numValues, context.filesystemTemps, sizeof(int64_t));
      int64_t runBytes = MergeCostModel::LIGHT_BYTES + termBytes
          + MergeCostModel::pointsBytes((int64_t)fields.size(), numValues, synthesizedPointValues)
          + arbitraryPointValues * (int64_t)sizeof(int32_t);
      return reorderBytes + std::max(runBytes, numberBytes());
    }
    int64_t rebuiltBytes = hasGeoPoints(type, allFlags) ? MergeCostModel::geoPointsBytes(numValues)
        : hasRangePoints(type, allFlags) ? MergeCostModel::rangePointsBytes(numValues) : 0;
    if (type == FieldType::ID && context.rootSpace) {
      rebuiltBytes += (int64_t)IdFilter::buildBytes(context.idFilter, (uint64_t)context.mergedMaxDoc);
    }

    int64_t routing = 0;
    if (pricesTermDictionary(type, allFlags)) {
      uint64_t terms = 0;
      for (const auto& field : fields) terms += field.record->indexedTotals().numTerms;
      routing = dictionaryRoutingBytes(terms, context.filesystemTemps, context.longestTerm);
    }
    if (storage == FieldType::Storage::TERMS && (allFlags & FieldType::INDEX_DOCS) && ordColumn) {
      auto slots = std::max<int64_t>(context.mergedMaxDoc, numValues);
      auto ordPlans = 3 * ((slots + OrdColumnFormat::BLOCK_SIZE - 1) / OrdColumnFormat::BLOCK_SIZE)
          * (int64_t)sizeof(OrdColumnFormat::PredictedBlockPlan);
      // Multi-valued columns are replayed from the source columns and hold
      // only per-source term ord maps.
      if (replay) {
        int64_t mapBytes = 0;
        for (const auto& field : fields) mapBytes += (field.record->indexedTotals().numTerms + 1) * sizeof(uint32_t);
        // Spilled maps are mapped page cache; the heap keeps a write buffer each.
        if (context.filesystemTemps && mapBytes >= context.ordMapSpillMinBytes) {
          mapBytes = (int64_t)fields.size() * (int64_t)ScratchFile::DEFAULT_BUFFER_BYTES;
        }
        // Mapped source runs stream directly; only maps and codec plans grow.

        return mapBytes + (int64_t)fields.size() * sizeof(std::vector<uint32_t>)
            + std::max(routing, ordPlans + (int64_t)MonoWriter::workspaceBytes(docsWithField))
            + MergeCostModel::LIGHT_BYTES + rebuiltBytes + reorderBytes;
      }
      // Single-valued columns hold the term-order -> doc-order transposition
      // in RAM until the postings pass finishes: OrdCollector's
      // ords[mergedMaxDoc] (int32).
      return context.mergedMaxDoc * (int64_t)sizeof(uint32_t) + std::max(routing, ordPlans)
          + MergeCostModel::LIGHT_BYTES + rebuiltBytes;
    }
    if (storage == FieldType::Storage::TEXT && (allFlags & FieldType::INDEX_DOCS) != 0) {
      // Text postings stream. What accumulates is the norms build (roughly one
      // byte per doc-with-field plus its DocStream).
      int64_t endsBytes = plan.keepEnds ? numberBytes() : 0;
      return docsWithField * 2 + std::max(routing + MergeCostModel::LIGHT_BYTES, endsBytes)
          + rebuiltBytes + reorderBytes;
    }
    int64_t codecBytes = storage == FieldType::Storage::INT64
        ? std::max<int64_t>(MergeCostModel::LIGHT_BYTES, numberBytes()) : MergeCostModel::LIGHT_BYTES;
    return routing + codecBytes + rebuiltBytes + reorderBytes;
  }

public:
  // The same for a merge that leaves out an index it cannot build within
  // `limit` bytes (0 is unlimited), as leaveOutIndex does.
  static int64_t estimateFieldCostWithin(std::span<const FieldCostSource> fields, FieldCostContext context,
                                         int64_t limit) {
    int64_t cost = estimateFieldCost(fields, context);
    if (limit <= 0 || cost <= limit || !context.currentType || !fields.front().record
        || FieldType::storage(fields.front().record->type) != FieldType::Storage::INT64) return cost;
    context.currentType = nullptr;
    return std::min(cost, estimateFieldCost(fields, context));
  }

private:
  // A term merge holds a window of the dictionary, docs and positions of each
  // source. The cache pins whole chunks, so a window costs up to two more.
  static constexpr int64_t TERM_WINDOWS = 3;
  static constexpr int64_t PINNED_CHUNK_SLACK = 128 << 10;
  static constexpr int64_t PIN_LANES = 4;  // Term batches the window size leaves room for.

  void boundPins() {
    uint64_t capacity = UINT64_MAX;
    for (const auto& input : inputs) {
      input.core->forEachBaseFile([&](uint32_t number, uint64_t) {
        // Zero is a cache without a limit of its own.
        if (auto bytes = ReadAdvice::dataCapacity(*input.core->getFile(number))) capacity = std::min(capacity, bytes);
      });
    }
    if (capacity > (uint64_t)std::numeric_limits<int64_t>::max()) return;
    pinLimit = (int64_t)(capacity / 2);
    auto share = pinLimit / (PIN_LANES * TERM_WINDOWS * std::max<int64_t>(1, (int64_t)inputs.size()));
    readWindow = std::bit_floor((uint64_t)std::clamp<int64_t>(share - PINNED_CHUNK_SLACK, MIN_READ_WINDOW_BYTES,
                                                              READ_WINDOW_BYTES));
  }

  bool boundsPins() const { return pinLimit != std::numeric_limits<int64_t>::max(); }

  // One source's part of a term walk: the block offsets and a window of each
  // stream it has. A single term larger than the window is pinned whole and
  // is not foreseen here.
  int64_t termPins(const DecodedFieldRecord& info) const {
    if (!boundsPins() || !info.terms()) return 0;
    uint64_t docs = 0, positions = 0;
    for (const auto& run : info.terms()->runs) {
      docs = std::max(docs, run.docs.bytes);
      positions = std::max(positions, run.positions.bytes);
    }
    int64_t pins = (int64_t)info.termBlockOffsets().bytes;
    for (auto bytes : {info.terms()->dictionaryBytes, docs, positions})
      if (bytes) pins += (int64_t)std::min(bytes, readWindow) + PINNED_CHUNK_SLACK;
    return pins;
  }

  int64_t termPins(std::span<MergeFieldInfo* const> fields) const {
    int64_t pins = 0;
    for (const auto* field : fields) pins += termPins(*field->record);
    return pins;
  }

  // The parts of one source's column that its reader holds whole, and a page
  // of the values.
  static int64_t columnPins(const DecodedFieldRecord& info, int32_t maxDoc) {
    uint64_t pins = PINNED_CHUNK_SLACK + ColumnRange::PAGE_BYTES;
    pins += info.docsBitmap().bytes + info.endValueRanks().bytes + info.owners().bytes;
    if (const auto* number = info.numberColumn()) pins += number->index().bytes;
    if (const auto* ords = info.ordColumn()) pins += ords->valuesBytes + info.ordBlockMetadata(maxDoc).bytes;
    if (const auto* bytes = info.bytesColumn()) {
      pins += bytes->endOffsets.bytes;
      if (bytes->dictionary())
        pins += bytes->values.bytes + field_parts::ordBlockMetadata(*bytes, info.numValues).bytes;
    }
    return (int64_t)pins;
  }

  int64_t valueEndPins(std::span<const MergeFieldInfo> fields) const {
    if (!boundsPins()) return 0;
    auto pinned = [](uint64_t bytes) -> int64_t { return bytes ? (int64_t)bytes + PINNED_CHUNK_SLACK : 0; };
    int64_t peak = 0;
    for (const auto& field : fields) {
      const auto& info = *field.record;
      int64_t source = pinned(info.docsBitmap().bytes);
      if (const auto* ends = info.valueEnds()) {
        source += pinned(info.endValueRanks().bytes) + pinned(ends->number.indexBytes);
        // A block may straddle the end of the column reader's current page.
        source += pinned(std::min(ends->number.blocksBytes + LinearPack::TAIL_PAD,
                                  2 * ColumnRange::PAGE_BYTES));
      }
      peak = reorder ? peak + source : std::max(peak, source);
    }
    return peak;
  }

  int64_t estimatePins(std::span<const MergeFieldInfo> fields, const FieldMergePlan& plan) const {
    if (!boundsPins()) return 0;
    int64_t pins = 0, columns = 0, widest = 0;
    bool text = FieldType::storage(plan.type) == FieldType::Storage::TEXT;
    bool replaysOrds = std::ranges::any_of(fields, [](const auto& f) { return replaysOrdColumn(*f.record); });
    for (const auto& field : fields) {
      const auto& info = *field.record;
      int32_t maxDoc = field.seg->postingsReader->maxDoc();
      pins += termPins(info);
      if (info.norms()) pins += (int64_t)info.normsValues(maxDoc).bytes;
      if (const auto* stored = info.stored())
        pins += 2 * PINNED_CHUNK_SLACK + (int64_t)(stored->firstDocs.bytes + stored->chunkOffsets.bytes);
      if (info.points() && hasOneDimensionalPoints(info.type, info.flags))
        pins += PINNED_CHUNK_SLACK + (int64_t)(std::min(info.points()->leavesBytes, readWindow) + info.pointsDirectory().bytes);
      // Which documents have the field, for norms and presence.
      if (text || !info.hasColumn()) pins += (int64_t)info.docsBitmap().bytes;
      // Without a replay the postings give the ordinals.
      if (text || !info.hasColumn() || (info.ordColumn() && !replaysOrds)) continue;
      auto column = columnPins(info, maxDoc);
      columns += column;
      widest = std::max(widest, column);
    }
    // Sources are read one after another, unless their rows interleave or
    // their ordinals are replayed together.
    return pins + (reorder || replaysOrds ? columns : widest) + (plan.keepEnds ? valueEndPins(fields) : 0);
  }

  // In postings and values processed. A merged term is a heap step over the
  // sources plus per-term encoding, worth many postings.
  static int64_t estimateWork(std::span<const MergeFieldInfo> fields,
                              const FieldMergePlan& plan) {
    constexpr int64_t TERM_WORK = 16;
    int64_t work = 0;
    bool readsValues = FieldType::storage(plan.type) != FieldType::Storage::TEXT || plan.keepEnds;
    for (const auto& field : fields) {
      const auto& info = *field.record;
      int64_t fieldWork = info.docsWithField;
      if (readsValues) fieldWork = std::max(fieldWork, info.numValues);
      if (const auto* stored = info.stored()) fieldWork = std::max<int64_t>(fieldWork, stored->numChunks);
      const auto& totals = info.indexedTotals();
      work += totals.numTerms * TERM_WORK;
      // Only position streams have work proportional to the number of occurrences.
      fieldWork = std::max(fieldWork, FieldType::hasPositions(info.flags)
          ? totals.sumTotalTermFreq : totals.sumDocFreq);
      work += fieldWork;
    }
    return work;
  }

  static int32_t estimateStreams(std::span<const MergeFieldInfo> fields, const FieldMergePlan& plan) {
    assert(!fields.empty());
    if (fields[0].record->stored()) {
      return MergeCostModel::STORED_STREAMS;
    }

    auto type = plan.type;
    int32_t allFlags = plan.flags;
    auto storage = FieldType::storage(type);

    if (storage == FieldType::Storage::TERMS && (allFlags & FieldType::INDEX_DOCS) != 0) {
      return MergeCostModel::ORD_COL_STREAMS;
    }
    if (storage == FieldType::Storage::TEXT && (allFlags & FieldType::INDEX_DOCS) != 0) {
      // At most two checkouts for ends (values and ranks) after the three
      // term checkouts close. Norms and the shared presence are written alone.
      constexpr int32_t valueEndStreams = 2;
      return std::max(MergeCostModel::TEXT_STREAMS, plan.keepEnds ? valueEndStreams : 0);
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

  void writeRootVersions() {
    size_t runs = root.maxDoc;
    if (!reorder) {
      size_t sourceRuns = 0;
      for (const auto& seg : root.segs)
        if (seg.numLive) sourceRuns += seg.postingsReader->core().versionRuns().size();
      runs = std::min(runs, sourceRuns);
    }
    auto blocks = (uint32_t)ceilDiv(runs, (size_t)VersionRuns::BLOCK_SIZE);
    reserveMetadata(reservations.workspace, blocks * sizeof(VersionBlockDirectory));
    auto release = scope_guard([&] { reservations.resize(reservations.workspace, 0); });
    PostingsWriter::VersionRunsWriter versions(postingsWriter, blocks);
    if (reorder) {
      writeReorderedVersions(versions);
      versions.finish();
      return;
    }
    for (size_t i = 0; i < root.segs.size(); i++) {
      const auto& seg = root.segs[i];
      VersionRuns::Iterator runs(seg.postingsReader->core().versionRuns());
      VersionRun current, next;
      if (!seg.hasDeletes()) {
        while (runs.next(current)) versions.add((uint32_t)seg.extentBase() + current.firstDocId, current.version);
        continue;
      }
      if (!runs.next(current)) continue;
      for (;;) {
        bool haveNext = runs.next(next);
        int32_t end = haveNext ? (int32_t)next.firstDocId : seg.postingsReader->maxDoc();
        int32_t first = (int32_t)current.firstDocId;
        if (!seg.isLive(first)) first = inputs[i].live->bitset().nextSetBit(first + 1, end);
        if (first < end) versions.add((uint32_t)seg.mapLocal(first), current.version);
        if (!haveNext) break;
        current = next;
      }
    }
    versions.finish();
  }

  void planReorder(const std::optional<IndexSortEligibility>& plan) {
    if (plan && plan->prefix) {
      assert(!plan->survivingChildren);
      if (!Signal::emit("indexSortOrder")) order.sort(inputs, std::span(schema.indexSort->keys).first(plan->prefix), postingsWriter.getDirectory().privateTemps);
      reorder = order.reordered();
    } else if (plan && plan->survivingChildren) {
      std::string_view reason = "child_spaces";
      Signal::emit("mergeReorderSkipped", &reason);
    }
    Signal::emit("mergeExtentsPlaced", &order, &postingsWriter.getDirectory());
    order.prepareLookup();
    Signal::emit("mergeOrderBuilt", &order, &postingsWriter.getDirectory());
    Signal::emit("mergeReorder", &reorder);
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
    auto newToOld = order.rows();
    for (size_t first = 0; first < newToOld.size(); first += DENSE_VERSION_WINDOW) {
      size_t count = std::min(DENSE_VERSION_WINDOW, newToOld.size() - first);
      size_t starts = 0;
      for (size_t i = 0; i < count; i++) {
        size_t n = first + i;
        auto row = newToOld.next();
        window[i] = cursors[MergeOrder::sourceOf(row)]->birth(MergeOrder::localOf(row));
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

  template<DocsEnumTier Tier>
  void addExtentDocs(TextWriter& writer, const TermsEnum::PostingsState& state, const Segment& seg,
                     OrdCollector* ords, uint32_t ord) {
    auto emit = [&](int32_t local, int32_t tf) {
      int32_t dest = seg.mapLocal(local);
      if (dest >= 0) writeMergedPosting<Tier>(writer, dest, tf, ords, ord, [](auto) {});
    };
    // A pulsed posting carries its single document and frequency in the
    // term metadata. It has no document stream to open.
    if (state.pulsedDoc >= 0) {
      emit(state.pulsedDoc, Tier == DocsEnumTier::DOCS ? 1 : (int32_t)state.totalTermFreq);
      return;
    }
    BasicDocsEnum<Tier> docs(state);
    for (int32_t doc = docs.nextDoc(); doc != INT_MAX; doc = docs.nextDoc()) {
      int32_t tf = 1;
      if constexpr (Tier != DocsEnumTier::DOCS) tf = docs.termFreq();
      emit(doc, tf);
    }
  }

  template<bool HasDeletes, class Map>
  void addMappedDocsPos(TextWriter& textWriter, DocsPosEnum& docsEnum, Map mapDoc) {
    PosEnum positions(docsEnum);
    std::array<int32_t, Postings::DOCS_BLOCK_SIZE> mappedDocs;
    int32_t docid = docsEnum.nextDoc();
    while (docid != INT_MAX) {
      auto block = docsEnum.currentDocFreqBlock();
      int32_t blockCount = (int32_t) block.docs.size();
      assert(blockCount > 0);
      assert(block.tfreqs.size() == block.docs.size());

      int32_t firstHole = blockCount;
      for (int32_t i = 0; i < blockCount; ++i) {
        int32_t mapped = mapDoc(block.docs[(size_t)i]);
        mappedDocs[(size_t)i] = mapped;
        if constexpr (HasDeletes) {
          if (mapped < 0) {
            firstHole = i;
            break;
          }
        }
      }

      if (firstHole == blockCount) {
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
        int32_t mappedDoc = i <= firstHole ? mappedDocs[(size_t)i] : mapDoc(docid);
        if (mappedDoc != -1) {
          int32_t tf = docsEnum.termFreq();
          writeMergedPosting<DocsEnumTier::POSITIONS>(textWriter, mappedDoc, tf, nullptr, 0,
              [&](auto accept) { visitPositionDeltas(positions, accept); });
        }
        docid = docsEnum.nextDoc();
      }
    }
  }

  void addDocsPos(TextWriter& writer, DocsPosEnum& docs, const Segment& seg, int64_t& holeCheckedStreams) {
    seg.visitExtent([&]<bool HasDeletes>(auto map) {
      if constexpr (HasDeletes) ++holeCheckedStreams;
      addMappedDocsPos<HasDeletes>(writer, docs, map);
    });
  }

  // Collects the merged presence set and, when the output keeps norms (every
  // source then has them), the norm bytes.
  void buildMergedNorms(std::span<MergeFieldInfo*> compactFields, Stream& normBytes,
                        DocStream& normDocs, int32_t& docsWithNorms, MemPool& pool, bool hasNorms) {
    // The partition coordinator releases its pins when it parks.
    OperationReadScope reads;
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    docsWithNorms = 0;
    if (reorder) {
      // Scatter presence and optional norm bytes by merged id (-1: absent), then write them
      // in merged order.
      std::vector<int16_t> norms((size_t)root.maxDoc, -1);
      for (auto* field : compactFields) {
        auto& seg = *field->seg;
        NormsReader reader(*seg.postingsReader, *field->record);
        NormsReader::Iterator iter(reader);
        bool copyNorm = hasNorms && field->record->norms();
        for (int32_t localId = iter.next(); localId != NormsReader::ENDDOC; localId = iter.next()) {
          int32_t mapped = seg.mapLocal(localId);
          if (mapped >= 0) norms[(size_t)mapped] = copyNorm ? (int16_t)iter.value() : 0;
        }
      }
      for (int32_t doc = 0; doc < (int32_t)norms.size(); doc++) {
        if (norms[(size_t)doc] < 0) continue;
        if (hasNorms) normBytes.writeByte(pool, (uint8_t)norms[(size_t)doc]);
        normDocs.addDoc(pool, doc);
        docsWithNorms++;
      }
      return;
    }
    for (auto* field : compactFields) {
      auto& seg = *field->seg;
      NormsReader reader(*seg.postingsReader, *field->record);
      bool copyNorm = hasNorms && field->record->norms();
      if (reader.docsReader().allRows()) {
        if (!seg.numLive) continue;
        // Root live masks and child remaps compact a dense contribution to
        // one destination range, so presence needs no per-row remapping.
        normDocs.addRange(pool, seg.extentBase(), seg.numLive);
        docsWithNorms += seg.numLive;
        if (!hasNorms) continue;
        if (!copyNorm) {
          for (int32_t i = 0; i < seg.numLive; ++i) normBytes.writeByte(pool, 0);
          continue;
        }
        auto appendNorm = [&](int32_t local) {
          normBytes.writeByte(pool, reader.isByDoc() ? reader.byDocValue(local) : reader.valueAtRank(local));
        };
        int32_t maxDoc = seg.postingsReader->maxDoc();
        if (seg.rootMap && seg.hasDeletes()) {
          const auto& live = *seg.rootMap->live;
          for (int32_t local = live.nextSetBit(0, maxDoc); local < maxDoc;
               local = live.nextSetBit(local + 1, maxDoc)) appendNorm(local);
        } else {
          for (int32_t local = 0; local < maxDoc; ++local) {
            if (seg.remap.empty() || seg.remap[(size_t)local] >= 0) appendNorm(local);
          }
        }
        continue;
      }
      NormsReader::Iterator iter(reader);
      seg.visitExtent([&]<bool HasDeletes>(auto map) {
        for (int32_t localId = iter.next(); localId != NormsReader::ENDDOC; localId = iter.next()) {
          int32_t dest = map(localId);
          if constexpr (HasDeletes) {
            if (dest < 0) continue;
          }
          if (hasNorms) normBytes.writeByte(pool, copyNorm ? iter.value() : 0);
          normDocs.addDoc(pool, dest);
          ++docsWithNorms;
        }
      });
    }
  }

  struct TermRangePlan {
    std::optional<std::string> lower;
    std::optional<std::string> upper;
    uint64_t bytes = 0;  // source postings bytes of the range's terms
  };

  // The coordinator retains the merged norms through stitch.
  int64_t partitionCoordinatorCost(std::span<MergeFieldInfo*> fields) const {
    int64_t docsWithField = 0;
    for (const auto* field : fields) docsWithField += field->record->docsWithField;
    int64_t reorderNorms = reorder
        ? (int64_t)root.maxDoc * MergeCostModel::REORDER_NORM_BYTES : 0;
    return docsWithField * 2 + reorderNorms;
  }

  // Each term can expand to its fitted bytes plus postings metadata when the
  // output block boundaries differ. Include RAMFile growth, separator strings,
  // routing vectors and the trie being built while all range results are live.
  int64_t retainedTermBytes(std::span<MergeFieldInfo*> fields, size_t ranges) const {
    int64_t terms = 0;
    for (const auto* field : fields) terms += field->record->indexedTotals().numTerms;
    int64_t blocks = terms / Postings::TERMS_BLOCK_SIZE + (int64_t)ranges;
    bool filesystem = !postingsWriter.getDirectory().privateTemps.empty();
    return 2 * terms * (PackedTerm::MAX_BYTES + 64)
        + blocks * (PackedTerm::MAX_BYTES * 32 + 512)
        + (int64_t)ranges * (RAMFile::START_BUFFER_SIZE + 2048)
        + TextWriter::DictionaryRouting::guideWorkspace(blocks, filesystem, PackedTerm::MAX_LEN);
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
    uint64_t postingBytes = 0;
    for (auto* field : compactFields) {
      sourceTerms += field->record->indexedTotals().numTerms;
      if (auto* terms = field->record->terms())
        for (const auto& run : terms->runs) postingBytes += run.docs.bytes + run.positions.bytes;
    }
    if (postingBytes < (uint64_t)termPartitionMinBytes) return std::nullopt;
    int64_t minimumPartitionBlocks =
        (sourceTerms + Postings::TERMS_BLOCK_SIZE - 1) / Postings::TERMS_BLOCK_SIZE + 1;
    if (minimumPartitionBlocks > (int64_t) Postings::MAX_TERM_BLOCKS) return std::nullopt;

    int32_t stride = termPlanStride(compactFields);
    std::vector<TermsEnum::BlockEstimate> sourceBlocks;
    sourceBlocks.reserve((size_t) (minimumPartitionBlocks / stride) + compactFields.size());
    for (auto* field : compactFields) {
      if (!field->record->terms()) continue;
      OperationReadScope sample;
      ReadFrameBinding binding(ReadFrame::independent(&sample.scope));
      TermsEnum terms(pool, *field->reader, *field->record, TermsEnum::Exact{});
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

  // Visit the contributors to each term in physical extent order. The visitor
  // consumes the current group before any of its dictionary states are reused.
  template<bool byOrdinal = false>
  void visitMergedTerms(std::span<MergeFieldInfo*> compactFields, const std::optional<std::string>& lower,
                               const std::optional<std::string>& upper, MemPool& pool, auto visitTerm) const {
    struct TermsEnumIdx {
      TermsEnum tenum;
      size_t idx;
      int32_t extentBase;
      // Walks by ordinal, pinning a dictionary window rather than the whole
      // dictionary, which a cache may be too small to hold.
      bool ordinal;
      // tenum.termPrefixKey(), refreshed whenever tenum moves: most queue
      // comparisons are decided by it without touching the terms.
      unsigned __int128 key = 0;
    };
    std::vector<TermsEnumIdx> tenums;
    tenums.reserve(compactFields.size());
    std::vector<TermsEnumIdx*> tenumPtrs;
    tenumPtrs.reserve(compactFields.size());

    std::vector<TermsEnum::OrdinalCursor> blocks(compactFields.size());
    auto advance = [&](TermsEnumIdx& e) {
      if (!e.ordinal) return e.tenum.nextTerm();
      int64_t next = e.tenum.ord() + 1;
      if (next >= compactFields[e.idx]->record->indexedTotals().numTerms) return false;
      e.tenum.seekOrd(next, blocks[e.idx]);
      return true;
    };
    for (size_t idx = 0; idx < compactFields.size(); idx++) {
      auto* field = compactFields[idx];
      if (!field->record->terms()) continue;
      auto bounds = field->record->dictionaryBounds();
      if (bounds && boundsExcludeTermRange(*bounds, lower, true, upper, false)) continue;
      bool cached = field->reader->core().isCached(field->record->terms()->dictionaryBlocks());
      bool ordinal = byOrdinal || cached;
      if (cached) blocks[idx].window = readWindow;
      auto open = [&] {
        if (ordinal) return TermsEnum(pool, *field->reader, *field->record, TermsEnum::Exact{});
        return TermsEnum(pool, *field->reader, *field->record);
      };
      auto& e = tenums.emplace_back(TermsEnumIdx{open(), idx, field->seg->extentBase(), ordinal});
      bool positioned;
      if (ordinal) {
        auto count = field->record->indexedTotals().numTerms;
        auto ord = lower ? screaming::gallopLowerBound(0, count, std::string_view(*lower), [&](int64_t probe) {
          e.tenum.seekOrd(probe, blocks[idx]);
          return std::string_view(e.tenum.term());
        }) : 0;
        positioned = ord < count;
        if (positioned) e.tenum.seekOrd(ord, blocks[idx]);
      } else positioned = lower ? e.tenum.seekCeil(*lower) : advance(e);
      if (positioned && (!upper.has_value() || tenums.back().tenum.term() < *upper)) {
        tenums.back().key = tenums.back().tenum.termPrefixKey();
        tenumPtrs.push_back(&tenums.back());
      }
    }

    auto termCmp = [](const TermsEnumIdx& a, const TermsEnumIdx& b) {
      if (a.key != b.key) return b.key < a.key;
      int cmp = b.tenum.term() <=> a.tenum.term();
      return cmp < 0 || (cmp == 0 && b.extentBase < a.extentBase);
    };
    IndirectPQ<TermsEnumIdx, decltype(termCmp)> termPQ(tenumPtrs);

    char termBuf[PackedTerm::MAX_BYTES];
    while (termPQ.size() > 0) {
      TermsEnumIdx& first = termPQ.top();
      PackedTerm term(termBuf);
      first.tenum.term().copyTo(term);
      auto termKey = first.key;
      visitTerm(term, [&](auto accept) {
        do {
          auto& entry = termPQ.top();
          accept(entry.idx, entry.tenum);
          bool next = advance(entry);
          if (next && (!upper.has_value() || entry.tenum.term() < *upper)) {
            entry.key = entry.tenum.termPrefixKey();
            termPQ.updateTop();
          } else {
            termPQ.removeTop();
          }
        } while (termPQ.size() > 0 && termPQ.top().key == termKey &&
                 termPQ.top().tenum.term() == term);
      });
    }
  }

  template<typename Filter = std::nullptr_t>
  int64_t priceTerms(std::span<MergeFieldInfo*> fields, int flags, const std::optional<std::string>& lower,
                     const std::optional<std::string>& upper, Filter filter = nullptr) const {
    int64_t cost = 0;
    OperationReadScope reads;
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    MemPool pool;
    bool resident = postingsWriter.getDirectory().privateTemps.empty();
    Signal::emit("mergePostingPriceWalk", &postingsWriter.getDirectory());
    visitMergedTerms<true>(fields, lower, upper, pool, [&](PackedTerm term, auto contributors) {
      if constexpr (!std::is_same_v<Filter, std::nullptr_t>) {
        if (!filter(term)) {
          contributors([](size_t, TermsEnum&) {});
          return;
        }
      }
      size_t sources = 0, heads = 0;
      bool mixed = false;
      int64_t docs = 0, deltas = 0;
      contributors([&](size_t i, TermsEnum& terms) {
        auto& seg = *fields[i]->seg;
        mixed |= seg.rootMap && seg.rootMap->kind != MergeOrder::Class::CONTIGUOUS;
        ++sources;
        int32_t df = terms.docFreq();
        if (seg.arbitrary() && df > 1) {
          docs += std::min(df, seg.numLive);
          if (FieldType::hasPositions(flags)) deltas += externalPositionBound(df, terms.totalTermFreq());
        } else ++heads;
      });
      if (!mixed) return;
      auto bytes = postingWorkspaceBytes(flags, sources > 1 ? heads : 0, docs, deltas, postingRunBytes, resident);
      cost = std::max(cost, bytes);
    });
    return cost;
  }

  // Bytes of the per-source term ord maps a replay merge builds.
  // Storage without private temps (RAM only) keeps its maps on the heap.
  bool spillsOrdMaps(int64_t mapBytes) const {
    return mapBytes >= ordMapSpillMinBytes && !postingsWriter.getDirectory().privateTemps.empty();
  }

  static int64_t replayOrdMapBytes(std::span<MergeFieldInfo*> fields) {
    int64_t bytes = 0;
    for (auto* field : fields) bytes += (field->record->indexedTotals().numTerms + 1) * (int64_t)sizeof(uint32_t);
    return bytes;
  }

  // Per-source maps from a source term ord (slot ord + 1; slot 0 is unused)
  // to the merged term ord, for a replay merge. The term walk visits each
  // source's terms in increasing ord, so a map is written append-only and,
  // when spilled, streams to a scratch file that is mapped for the column
  // write: the heap then holds only a write buffer per source.
  class ReplayOrdMaps {
    std::vector<std::vector<uint32_t>> heap;
    std::vector<std::unique_ptr<ScratchFile>> files;
    std::vector<int64_t> slots;  // per source: map length (nTerms + 1)
    std::vector<int64_t> next;   // per source: next slot to write (spilled)
    std::vector<std::span<const uint32_t>> maps;

    void appendZeros(size_t idx, int64_t upTo) {
      static constexpr uint32_t ZEROS[256] = {};
      while (next[idx] < upTo) {
        int64_t n = std::min<int64_t>(upTo - next[idx], 256);
        files[idx]->append(ZEROS, (size_t)n * sizeof(uint32_t));
        next[idx] += n;
      }
    }

  public:
    ReplayOrdMaps(std::span<MergeFieldInfo*> fields, bool spill, const std::filesystem::path& temps) {
      for (auto* field : fields) slots.push_back(field->record->indexedTotals().numTerms + 1);
      if (!spill) {
        for (int64_t n : slots) heap.emplace_back((size_t)n);
        return;
      }
      for (size_t i = 0; i < slots.size(); i++) {
        files.push_back(std::make_unique<ScratchFile>(temps));
        next.push_back(0);
      }
    }

    bool spilled() const { return !files.empty(); }

    void set(size_t idx, int64_t sourceOrd, uint32_t termOrd) {
      int64_t slot = sourceOrd + 1;
      assert(slot > 0 && slot < slots[idx]);
      if (!spilled()) {
        heap[idx][(size_t)slot] = termOrd;
        return;
      }
      assert(slot >= next[idx]);
      appendZeros(idx, slot);
      files[idx]->append(&termOrd, sizeof(termOrd));
      next[idx] = slot + 1;
    }

    // Completes every map; call once the term walk is done.
    void finish() {
      maps.clear();
      for (size_t i = 0; i < slots.size(); i++) {
        if (!spilled()) {
          maps.emplace_back(heap[i]);
          continue;
        }
        appendZeros(i, slots[i]);
        auto bytes = files[i]->map();
        maps.emplace_back((const uint32_t*)bytes.data(), bytes.size() / sizeof(uint32_t));
      }
    }

    std::span<const uint32_t> operator[](size_t idx) const { return maps[idx]; }
  };

  // A forward window over one source's run stream, holding its own pin so that
  // moving it releases what the merge has already consumed.
  class RunWindow {
    std::optional<OperationReadScope> pin;
    field_parts::Slice covered;
    ReadView bytes;
  public:
    ReadView view(SegmentCore& core, field_parts::Slice part, field_parts::Slice run, PartKind kind,
                  uint64_t window) {
      uint64_t start = part.location.offset();
      if (!pin || part.location.filenum() != covered.location.filenum() || start < covered.location.offset()
          || start + part.bytes > covered.location.offset() + covered.bytes) {
        auto rest = run.location.offset() + run.bytes - start;
        covered = {part.location, std::min(rest, std::max(window, part.bytes))};
        bytes = {};
        pin.reset();
        bytes = withReadScope(&pin.emplace().scope, [&] { return core.slice(covered, kind); });
      }
      return bytes.subspan(start - covered.location.offset(), part.bytes);
    }
  };

  struct PostingWindows {
    RunWindow docs, positions;
  };

  // The current term's postings state. Over a cached file only windows of the
  // run are pinned; the state then lasts until this source's next call.
  template<DocsEnumTier Tier>
  TermsEnum::PostingsState termPostings(TermsEnum& terms, MergeFieldInfo& field, PostingWindows& windows) const {
    auto& core = field.reader->core();
    if (!core.isCached(field.record->terms()->dictionaryBlocks())) return terms.postingsState();
    TermsEnum::PostingsFacts facts;
    terms.postingsFacts(facts);
    const auto& run = terms.dictionaryRun();
    facts.bindDocs(facts.docs.bytes ? windows.docs.view(core, facts.docs, run.docs, PartKind::DOCS, readWindow) : ReadView());
    if constexpr (Tier == DocsEnumTier::POSITIONS) {
      if (facts.positions.bytes)
        facts.bindPositions(windows.positions.view(core, facts.positions, run.positions, PartKind::POSITIONS, readWindow));
    }
    // The frontier borrows the dictionary block; the writer computes its own.
    facts.state.termImpactFrontier = {};
    return facts.state;
  }

  template<DocsEnumTier Tier, bool Array = false, bool CollectGrams = false, typename Filter = std::nullptr_t>
  void mergeTermsTier(TextWriter& textWriter, std::span<MergeFieldInfo*> compactFields, int64_t postingBytes,
                      OrdCollector* ordCollector, const std::optional<std::string>& lower,
                      const std::optional<std::string>& upper, MemPool& pool,
                      ReplayOrdMaps* ordMaps = nullptr,
                      MergeGramCandidates* candidates = nullptr, Filter filter = {}) {
    bool competes = std::ranges::any_of(compactFields, [](const auto* field) {
      return field->seg->rootMap && field->seg->rootMap->kind != MergeOrder::Class::CONTIGUOUS;
    });
    std::vector<PostingSource> sources;
    if (competes) sources.reserve(compactFields.size());
    int64_t holeCheckedStreams = 0;
    auto extent = [&](const TermsEnum::PostingsState& state, const Segment& seg, uint32_t ord) {
      if constexpr (Tier == DocsEnumTier::POSITIONS) {
        DocsPosEnum docs(state);
        addDocsPos(textWriter, docs, seg, holeCheckedStreams);
      } else {
        addExtentDocs<Tier>(textWriter, state, seg, ordCollector, ord);
      }
    };
    std::vector<PostingWindows> windows(compactFields.size());
    visitMergedTerms(compactFields, lower, upper, pool, [&](PackedTerm term, auto contributors) {
      if constexpr (!std::is_same_v<Filter, std::nullptr_t>) {
        if (!filter(term)) {
          contributors([](size_t, TermsEnum&) {});
          return;
        }
      }
      int64_t termOrd = textWriter.startTerm(term);
      bool termCompetes = false;
      const bool collectCoverage = CollectGrams && !candidates->exhausted()
          && field_parts::CommonGrams::eligible((std::string_view)term);
      contributors([&](size_t i, TermsEnum& terms) {
        const auto& input = *compactFields[i];
        const auto& seg = *input.seg;
        if constexpr (Array) ordMaps->set(i, terms.ord(), (uint32_t)termOrd);
        auto state = termPostings<Tier>(terms, *compactFields[i], windows[i]);
        if constexpr (CollectGrams) {
          if (collectCoverage) {
            bool covered = field_parts::CommonGrams::covers(input.grams ? input.grams->commonGrams() : nullptr,
                                                         state.totalTermFreq, (std::string_view)term);
            candidates->observe(i, GramSourceTerm(state.termOrdinal, covered));
          }
        }
        if (competes) {
          termCompetes |= seg.rootMap->kind != MergeOrder::Class::CONTIGUOUS;
          sources.push_back({state, seg.rootMap, seg.ord});
        } else {
          extent(state, seg, (uint32_t)termOrd);
        }
      });
      if (competes) {
        MergePostingStats stats;
        if (termCompetes) {
          stats = mergePostingStreams<Tier>(textWriter, sources, ordCollector, (uint32_t)termOrd,
              postingsWriter.getDirectory().privateTemps, postingBytes, postingRunBytes);
        } else {
          for (auto& source : sources)
            extent(source.state, root.segs[source.sourceOrd], (uint32_t)termOrd);
          stats.extents = true;
        }
        stats.directory = &postingsWriter.getDirectory();
        auto name = (std::string_view)compactFields.front()->record->name;
        auto value = (std::string_view)term;
        Signal::emit("mergePostingStreams", &name, &value, &stats);
        sources.clear();
      }
      if constexpr (CollectGrams) {
        auto [frequency, total] = textWriter.endTerm<true>(term);
        if (collectCoverage) candidates->add(term, frequency, total);
      } else textWriter.endTerm(term);
    });
    if constexpr (Tier == DocsEnumTier::POSITIONS) {
      auto blocks = textWriter.positionBlocksCopied();
      Signal::emit("mergePositionBlocksCopied", &blocks, &holeCheckedStreams);
    }
  }

  void mergeTerms(TextWriter& textWriter, std::span<MergeFieldInfo*> compactFields,
                  int flags, int64_t postingBytes, OrdCollector* ordCollector,
                  const std::optional<std::string>& lower,
                  const std::optional<std::string>& upper, MemPool& pool) {
    if (!FieldType::hasFreqs(flags)) {
      mergeTermsTier<DocsEnumTier::DOCS>(
          textWriter, compactFields, postingBytes, ordCollector, lower, upper, pool);
    } else if (FieldType::hasPositions(flags)) {
      mergeTermsTier<DocsEnumTier::POSITIONS>(
          textWriter, compactFields, postingBytes, ordCollector, lower, upper, pool);
    } else {
      mergeTermsTier<DocsEnumTier::FREQS>(
          textWriter, compactFields, postingBytes, ordCollector, lower, upper, pool);
    }
  }

  // One cursor over populated output rows. Plain extents walk the source
  // bitmap. In an interleave each monotone source keeps its forward cursor;
  // arbitrary locals reuse the sparse column's own on-disk rank index.
  class ColumnRows {
    struct Column {
      const Segment& seg;
      const DocsReader& docs;
      screaming::BitSet::Iterator iter;
      std::vector<int32_t> prefix;
      std::optional<screaming::BitSet::Selector> random;
      Column(const Segment& seg, const DocsReader& docs) : seg(seg), docs(docs), iter(docs.bitmapIterator()) {
        if (auto bits = docs.bitset(); bits && seg.arbitrary()) {
          prefix.resize((size_t)bits->nBuckets + 1);
          random.emplace(*bits, prefix);
        }
      }
      int32_t rankOf(int32_t local) {
        if (docs.allRows()) return local;
        if (random) return random->rankOf(local);
        if (iter.val() < local) iter.advance(local);
        return iter.val() == local ? iter.rank() : -1;
      }
    };
    std::vector<std::unique_ptr<Column>> columns;
    std::optional<MergeOrder::Rows> rows;
    int32_t local = -1, source = 0, dest = -1, rank = -1;

  public:
    struct DenseBatch {
      int32_t first;
      int32_t count;
      int32_t frameSize = 0;
      std::array<uint64_t, 2> live = {};
    };

    ColumnRows(size_t sources, const MergeOrder* order) : columns(sources) {
      if (order) rows.emplace(*order);
    }
    void add(const Segment& seg, const DocsReader& docs) {
      columns[seg.ord] = std::make_unique<Column>(seg, docs);
    }
    void rewind() {
      if (rows) rows->rewind();
      for (auto& c : columns) if (c) c->iter.reset();
      local = dest = rank = -1;
      source = 0;
    }
    bool next() { return next([](int32_t) {}, [](int32_t) {}); }
    void release(int32_t i) { columns[i].reset(); }

    bool next(auto open, auto close) {
      if (rows) {
        for (;;) {
          if (dest >= 0 && columns[source]) {
            const auto& seg = columns[source]->seg;
            if (seg.rootMap->kind == MergeOrder::Class::CONTIGUOUS &&
                seg.extentBase() + seg.numLive == dest + 1) close(source);
          }
          if (++dest >= (int32_t)rows->size()) break;
          auto row = rows->next();
          source = (int32_t)MergeOrder::sourceOf(row);
          local = MergeOrder::localOf(row);
          if (!columns[source]) open(source);
          if (columns[source] && (rank = columns[source]->rankOf(local)) >= 0) return true;
        }
      } else {
        for (; source < (int32_t)columns.size(); ++source, local = -1) {
          if (!columns[source]) open(source);
          if (!columns[source]) continue;
          auto& c = *columns[source];
          while (true) {
            if (c.docs.allRows()) {
              if (++local == c.docs.docsWithField()) break;
              rank = local;
            } else {
              local = c.iter.next();
              if (local == screaming::BitSet::END) break;
              rank = c.iter.rank();
            }
            dest = c.seg.mapLocal(local);
            if (dest >= 0) return true;
          }
          close(source);
        }
      }
      dest = INT_MAX;
      return false;
    }
    // Take a contiguous extent if all its rows survive, otherwise consume
    // the live rows through the end of the current decode frame.
    LUXIR_INLINE DenseBatch takeDense(int32_t limit) {
      if (rows) return {local, 0};
      auto& c = *columns[source];
      if (!c.docs.allRows()) return {local, 0};

      int32_t count = std::min(limit, c.docs.docsWithField() - local);
      int32_t last = local + count - 1;
      if (!c.seg.hasDeletes() || c.seg.mapLocal(last) == (int64_t)dest + count - 1) {
        int32_t first = local;
        local = rank = last;
        dest += count - 1;
        return {first, count};
      }

      constexpr int32_t frame = NumColumnFormat::BULK_SIZE;
      static_assert(frame == 128);
      int32_t first = local & ~(frame - 1);
      int32_t size = std::min(frame, last - first + 1);
      DenseBatch batch{first, 0, size};
      for (int32_t i = 0; i < size; i += 64) {
        int32_t lo = std::max(local - first - i, 0);
        int32_t hi = std::min(size - i, 64);
        if (lo >= hi) continue;
        uint64_t word = 0;
        if (c.seg.rootMap) {
          word = c.seg.rootMap->live->words[(first + i) / 64];
          word &= (~uint64_t(0) << lo) & (~uint64_t(0) >> (64 - hi));
        } else {
          const int32_t* ranks = c.seg.remap.data() + first + i;
          for (int32_t bit = lo; bit < hi; ++bit) {
            word |= (uint64_t)(ranks[bit] >= 0) << bit;
          }
        }
        batch.live[i / 64] = word;
        batch.count += std::popcount(word);
      }
      assert(batch.count > 0);
      if (batch.count == first + size - local) {
        batch.first = local;
        batch.frameSize = 0;
      }
      local = rank = first + size - 1;
      dest += batch.count - 1;
      return batch;
    }
    int32_t doc() const { return dest; }
    int32_t sourceOrd() const { return source; }
    int32_t oldLocal() const { return local; }
    int32_t populatedRank() const { return rank; }
  };

  // The ordinal writer can rewind this input for sizing, planning and encoding.
  class MergedSourceOrds {
    struct Source {
      OrdColReader column;
      OrdColReader::PointOrds values;  // Kept across documents: a RUNS column's cursor stays in its run.
      std::span<const uint32_t> translation;
      Source(MergeFieldInfo& field, std::span<const uint32_t> translation)
          : column(*field.seg->postingsReader, *field.record), values(column), translation(translation) {}
      Source(const Source&) = delete;
    };
    std::vector<std::unique_ptr<Source>> sources;
    ColumnRows rows;
    int32_t maxDoc, docCount = 0, previous = -1;
    bool multi = false;

  public:
    MergedSourceOrds(const Space& space, std::span<MergeFieldInfo*> fields,
                     const ReplayOrdMaps& maps, const MergeOrder* order)
        : sources(space.segs.size()), rows(sources.size(), order), maxDoc(space.maxDoc) {
      for (size_t i = 0; i < fields.size(); ++i) {
        auto& f = *fields[i];
        auto& source = sources[f.seg->ord];
        source = std::make_unique<Source>(f, maps[i]);
        rows.add(*f.seg, source->column.docsReader());
      }
      while (rows.next()) {
        ++docCount;
        auto& column = sources[rows.sourceOrd()]->column;
        if (!multi && column.multiValued()) {
          auto [start, end] = column.getStartEndValueRank(rows.populatedRank());
          multi = end - start > 1;
        }
      }
      rows.rewind();
    }
    int32_t size() const { return maxDoc; }
    int32_t docsWithField() const { return docCount; }
    bool multiValued() const { return multi; }
    bool hasValues(int32_t doc) {
      if (doc < previous) rows.rewind();
      previous = doc;
      while (rows.doc() < doc) rows.next();
      return rows.doc() == doc;
    }
    void pushValues(int32_t doc, auto accept) {
      if (!hasValues(doc)) return;
      auto& source = *sources[rows.sourceOrd()];
      auto& column = source.column;
      int64_t rank = rows.populatedRank();
      auto& values = source.values;
      if (column.multiValued()) {
        auto [begin, end] = column.getStartEndValueRank(rank);
        for (auto r = begin; r < end; ++r) accept(source.translation[values.valueAt(r)]);
      } else accept(source.translation[values.valueAt(column.docIdIndexed() ? rows.oldLocal() : rank)]);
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
          int32_t mapped = seg.mapLocal(doc);
          if (mapped >= 0) accept(mapped);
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
      const Space& space, std::span<MergeFieldInfo*> fields, PostingsWriter::IndexFieldInfo& output,
      MemPool& pool, int64_t postingBytes) {
    ReplayOrdMaps ordMaps(fields, spillsOrdMaps(replayOrdMapBytes(fields)),
                          postingsWriter.getDirectory().privateTemps);
    auto written = [&] {
      TextWriter textWriter(postingsWriter);
      textWriter.startField(output.space, output);
      textWriter.boundMergeTrie();
      mergeTermsTier<DocsEnumTier::DOCS, true>(textWriter, fields, postingBytes, nullptr,
          std::nullopt, std::nullopt, pool, &ordMaps);
      return textWriter.endField();
    }();

    ordMaps.finish();
    bool spilled = ordMaps.spilled();
    Signal::emit("mergeOrdColumnByReplay", &output, &spilled);
    MergedSourceOrds ords(space, fields, ordMaps, reorder ? &order : nullptr);
    BasicOrdColWriter<MergedSourceOrds> writer(pool, postingsWriter, output.space, output.header.flags, ords);
    auto column = writer.finish(written.totals.numTerms);
    output.setPostings(written);
    output.setColumn(column);
  }

  void mergeCommonGrams(const Space& space, std::span<MergeFieldInfo*> inputs, IndexFieldInfo& output,
                        TextNormsView norms, int32_t divisor, std::span<const MergeGramCandidates* const> candidates,
                        MergeAdmissionDriver::BatchAdmission& admission, int64_t finishedPostingBytes) {
    const auto fieldBytes = admission.ramBytes() - finishedPostingBytes;
    admission.repriceRam(fieldBytes);
    auto releasePairRam = scope_guard([&] { admission.repriceRam(fieldBytes); });
    bool writingPairs = false;
    try {
      auto& directory = postingsWriter.getDirectory();
      if (std::ranges::any_of(candidates, &MergeGramCandidates::exhausted)) {
        omitCommonGrams(postingsWriter, output, MetricCounter::COMMON_GRAMS_INDEX_RAM,
                       "indexing RAM budget for common gram candidates");
        return;
      }
      const auto& totals = output.header.indexedTotals;
      auto wordLimit = std::min(totals.numTerms, commonGramBufferedDivisor(divisor));
      // Transient word table, membership table, one repair's word views and
      // projected source records. Candidate coverage is already charged.
      auto metadata = ramBudget.tryAcquireGuard(wordLimit * 160
          + (int64_t)inputs.size() * MergeCostModel::TERM_RANGE_SOURCE_BYTES + MergeCostModel::LIGHT_BYTES);
      if (!metadata) {
        omitCommonGrams(postingsWriter, output, MetricCounter::COMMON_GRAMS_INDEX_RAM,
                       "indexing RAM budget for common gram selection");
        return;
      }

      MergeGramSelection selection(candidates, totals.sumTotalTermFreq, divisor);
      auto admitPins = [&](int64_t bytes) { return admission.tryIncreasePins(bytes); };
      bool deriveAll = Signal::emit("deriveAllCommonGrams", &directory) != nullptr;
      std::vector<std::unique_ptr<CommonGramRepair>> repairs;
      std::vector<MergeFieldInfo> pairFields;
      for (size_t i = 0; i < inputs.size() && !selection.words.empty(); ++i) {
        auto& input = *inputs[i];
        auto& seg = *input.seg;
        CommonGramLiveRows live{seg.rootMap ? seg.rootMap->live : nullptr, seg.remap};
        auto repair = repairCommonGrams(ramBudget, postingsWriter, output, *input.reader, *input.record,
                                       live, i, seg.ord, deriveAll, selection, admitPins);
        if (repair) {
          pairFields.push_back({repair->takeRecord(), 0, &seg, &repair->reader()});
          repairs.push_back(std::move(repair));
        }
        if (!deriveAll && input.grams && input.grams->commonGrams() && input.grams->terms())
          pairFields.push_back({std::move(input.grams), 0, &seg, input.reader});
      }
      if (selection.minTtf > INT64_MAX) {
        omitCommonGrams(postingsWriter, output, MetricCounter::COMMON_GRAMS_REPRESENTATION,
                       "common gram frequency limit overflow");
        return;
      }
      if (pairFields.empty() || selection.words.empty()) {
        writeCommonGramRecord(postingsWriter, output, {(int64_t)selection.minTtf, (uint32_t)selection.words.size()}, {});
        return;
      }

      std::unordered_set<std::string_view> members;
      members.reserve(selection.words.size());
      size_t longest = 0;
      for (const auto& word : selection.words) {
        members.insert(word.word);
        longest = std::max(longest, word.word.size());
      }
      auto keepPair = [&](PackedTerm term) { return commonGramPairCovered(term, members); };
      std::vector<MergeFieldInfo*> fields;
      fields.reserve(pairFields.size());
      uint64_t termBound = 0;
      int64_t pins = 0;
      for (auto& input : pairFields) {
        fields.push_back(&input);
        termBound += input.record->indexedTotals().numTerms;
        if (boundsPins() && input.reader->core().isCached(input.record->terms()->dictionaryBlocks()))
          pins += termPins(*input.record);
      }
      termBound = std::min(termBound, (uint64_t)members.size() * members.size());
      auto flags = FieldType::INDEX_DOCS_FREQS_POSITIONS | (output.header.flags & FieldType::OMIT_NORMS);
      const bool disk = !directory.privateTemps.empty();
      if (!admitPins(pins)) {
        omitCommonGrams(postingsWriter, output, MetricCounter::COMMON_GRAMS_CACHE_PINS,
                       "cache pin budget for common gram postings");
        return;
      }
      OperationReadScope reads;
      ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
      MemPool pool;
      Signal::emit("commonGramPairPricing", &directory);
      if (!Postings::fitsTermBlocks(0, Postings::termBlockCount(termBound))) {
        termBound = 0;
        visitMergedTerms(fields, {}, {}, pool, [&](PackedTerm term, auto contributors) {
          if (keepPair(term)) ++termBound;
          contributors([](size_t, TermsEnum&) {});
        });
        if (!Postings::fitsTermBlocks(0, Postings::termBlockCount(termBound))) {
          omitCommonGrams(postingsWriter, output, MetricCounter::COMMON_GRAMS_REPRESENTATION,
                         "codec term block limit for common gram postings");
          return;
        }
      }
      auto encoder = commonGramOutputWorkspace(termBound, 1 + 2 * longest, space.maxDoc, disk);
      auto placement = postingHeaderBound(fields, flags);
      if (!admission.repriceRam(fieldBytes + encoder + placement)) {
        if (placement) placement = priceTerms(fields, flags, {}, {}, keepPair);
        if (!admission.repriceRam(fieldBytes + encoder + placement))
          throw ResourceExhaustedError("indexing RAM budget for common gram postings");
      }
      // Once streams are open, propagate failures as in the parent term walk.
      // Abandoning a spilled checkout would require retrying on fresh output.
      writingPairs = true;
      TextWriter text(postingsWriter);
      text.startField(space.ordinal, output.header.name, flags, FieldType::TEXT);
      text.boundMergeTrie();
      // Impacts use the parent's lengths. The pair record has no norms of its own.
      if (FieldType::hasNorms(FieldType::TEXT, flags)) text.setNorms(norms);
      mergeTermsTier<DocsEnumTier::POSITIONS>(text, fields, placement, nullptr, {}, {}, pool, nullptr, nullptr, keepPair);
      writeCommonGramRecord(postingsWriter, output, {(int64_t)selection.minTtf, (uint32_t)members.size()}, text.endField());
    } catch (const ResourceExhaustedError& error) {
      if (writingPairs) throw;
      omitCommonGrams(postingsWriter, output, commonGramOmissionCause(error), error.what());
    } catch (const cache::CacheFullError& error) {
      if (writingPairs) throw;
      omitCommonGrams(postingsWriter, output, MetricCounter::COMMON_GRAMS_CACHE_PINS, error.what());
    } catch (const std::bad_alloc& error) {
      if (writingPairs) throw;
      omitCommonGrams(postingsWriter, output, MetricCounter::COMMON_GRAMS_ALLOCATION, error.what());
    }
  }

  class PartitionCoordinator {
    struct RangeOutput {
      TermRangePlan plan;
      RAMFile termsFile;
      TextWriter::RangeResult result;
      field_parts::Slice docs;
      field_parts::Slice positions;
      std::unique_ptr<MergeGramCandidates> gramCandidates;

      RangeOutput(TermRangePlan&& plan, int32_t ord)
        : plan(std::move(plan)),
          termsFile("merge-range-terms-" + std::to_string(ord)) {}
    };

    SegmentMerger& merger;
    Space& space;
    MergeAdmissionDriver& driver;
    MergeAdmissionDriver::BatchAdmission parent;
    MergeAdmissionDriver::SerialLane lane;
    std::vector<MergeFieldInfo> fields;
    const DecodedFieldRecord& sourceField;
    std::vector<MergeFieldInfo*> sortedFields;
    std::vector<MergeFieldInfo*> compactFields;
    std::vector<TermRangePlan> plans;
    MemPool pool;
    Stream normBytes;
    DocStream normDocs;
    NormsWriter::PreparedNorms preparedNorms;
    OutputStreamPtr termsStream;
    std::vector<std::unique_ptr<RangeOutput>> outputs;
    std::atomic<int32_t> completed = 0;
    FieldMergePlan plan;
    int64_t postingBytes;
    int64_t gramMinimum;

  public:
    PartitionCoordinator(SegmentMerger& merger, Space& space, MergeAdmissionDriver& driver,
                         std::vector<MergeFieldInfo>&& fields,
                         std::vector<TermRangePlan>&& plans, FieldMergePlan fieldPlan, int64_t postingBytes, int64_t rangeBytes)
      : merger(merger), space(space), driver(driver), lane{rangeBytes, MergeCostModel::TERM_RANGE_STREAMS},
        fields(std::move(fields)),
        sourceField(*this->fields.front().record), sortedFields(space.segs.size()),
        plans(std::move(plans)), normDocs(pool), plan(fieldPlan), postingBytes(postingBytes),
        gramMinimum(plan.commonGrams ? commonGramMinimumTtf() : 0) {
      for (auto& field : this->fields) sortedFields[(size_t)field.seg->ord] = &field;
      compactFields.reserve(this->fields.size());
      for (auto* field : sortedFields) {
        if (field != nullptr) compactFields.push_back(field);
      }
    }

    void start(const std::shared_ptr<PartitionCoordinator>& self,
               MergeAdmissionDriver::BatchAdmission& admission, int64_t fieldWork) {
      int32_t docsWithNorms = 0;
      bool hasNorms = FieldType::hasNorms(sourceField.type, plan.flags);
      merger.buildMergedNorms(compactFields, normBytes, normDocs,
                              docsWithNorms, pool, hasNorms);

      preparedNorms = NormsWriter::prepare(pool, merger.postingsWriter, space.ordinal,
                                           normBytes, normDocs, docsWithNorms, hasNorms);
      // Terms are stitched into one shared stream because TermsEnum reuses a
      // single termsIS across range rows.  docsBase and posBase encode their
      // own file numbers, so range postings need no equivalent coordinator file.
      termsStream = merger.postingsWriter.getOutputStream();

      parent = std::move(admission);

      std::vector<int64_t> postingCosts(plans.size());
      if (postingBytes) {
        int64_t limit = merger.ramBudget.totalBytes();
        auto available = limit - merger.ramBudget.reservedBytes() - MergeCostModel::termRangeWorkingBytes(compactFields.size());
        bool refine = limit && available >= 0 && merger.postingHeaderBound(compactFields, plan.flags) == postingBytes;
        for (size_t i = 0; i < plans.size(); ++i) {
          const auto& range = plans[i];
          auto bound = std::min(postingBytes, merger.postingHeaderBound(compactFields, plan.flags, range.lower, range.upper));
          postingCosts[i] = refine && bound > available ? merger.priceTerms(compactFields, plan.flags, range.lower, range.upper) : bound;
        }
      }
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
      // Whichever range finishes last also stitches the column, after
      // releasing its postings pins.
      int64_t rangePins = merger.termPins(compactFields);
      if (plan.keepEnds) rangePins = std::max(rangePins, merger.valueEndPins(fields));
      for (size_t i = 0; i < outputs.size(); i++) {
        MergeAdmissionDriver::Batch batch;
        batch.postingBytes = postingCosts[i];
        batch.cost = rangeCost + batch.postingBytes;
        assert(batch.cost <= lane.bytes);
        // Cuts land on block-leading terms, so a range holding a heavy term
        // runs long: queue ranges by their share of the source bytes.
        batch.work = planBytes == 0 ? fieldWork / (int64_t) outputs.size()
            : (int64_t) ((__int128) fieldWork * outputs[i]->plan.bytes / planBytes);
        batch.streams = MergeCostModel::TERM_RANGE_STREAMS;
        batch.pins = rangePins;
        batch.name = std::string(std::string_view(sourceField.name)) + "#" + std::to_string(i);
        batch.body = [self, i](MergeAdmissionDriver&, MergeAdmissionDriver::Batch& current,
                               MergeAdmissionDriver::BatchAdmission& rangeAdmission) {
          self->mergeRange(i, current.postingBytes, rangeAdmission);
        };
        batches.push_back(std::move(batch));
      }
      // This task ends once the ranges are queued: the first range takes its
      // thread rather than a helper permit.
      parent.park();
      driver.addRanges(lane, std::move(batches));
    }

  private:
    void mergeRange(size_t rangeOrd, int64_t rangePostingBytes,
                    MergeAdmissionDriver::BatchAdmission& rangeAdmission) {
      writeRange(rangeOrd, rangePostingBytes);
      // stitch() clears outputs, so read its size before counting this range.
      auto ranges = (int32_t) outputs.size();
      bool last = completed.fetch_add(1, std::memory_order_acq_rel) + 1 == ranges;
      if (last) stitch(rangeAdmission, rangePostingBytes);
    }

    void writeRange(int32_t rangeOrd, int64_t rangePostingBytes) {
      OperationReadScope reads;
      ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
      RangeOutput& output = *outputs[rangeOrd];
      auto poolGuard = MemPool::threadLocalPoolGuard();
      MemPool& rangePool = poolGuard.pool();

      OutputStream termsOut(&output.termsFile);
      auto rangeStreams = merger.postingsWriter.getOutputStreams<2>();
      OutputStream& docsOut = *rangeStreams[0];
      OutputStream& posOut = *rangeStreams[1];
      TextWriter writer(merger.postingsWriter, termsOut, docsOut, posOut);
      writer.startField(space.ordinal, sourceField.name, plan.flags, sourceField.type);
      if (plan.keepEnds) writer.collectFrequentTerms(preparedNorms.presence.docsWithField);
      if (FieldType::hasNorms(sourceField.type, plan.flags)) {
        writer.setNorms(preparedNorms.textView());
      }
      if (plan.commonGrams) {
        output.gramCandidates = std::make_unique<MergeGramCandidates>(
            merger.ramBudget, plan.commonGrams, gramMinimum, compactFields.size());
        merger.mergeTermsTier<DocsEnumTier::POSITIONS, false, true>(writer, compactFields, rangePostingBytes,
            nullptr, output.plan.lower, output.plan.upper, rangePool, nullptr, output.gramCandidates.get());
      } else {
        merger.mergeTerms(writer, compactFields, plan.flags, rangePostingBytes, nullptr,
                          output.plan.lower, output.plan.upper, rangePool);
      }
      output.result = writer.finishRange();
      termsOut.flush(true);
      Signal::emit("termRangeStreamsCheckedOut", &rangeOrd);
      output.docs = merger.postingsWriter.finishNonemptyStream(std::move(rangeStreams[0]));
      output.positions = merger.postingsWriter.finishNonemptyStream(std::move(rangeStreams[1]));

    }

    WrittenTerms stitchTerms() {
      OutputStream& termsOut = *termsStream;
      std::vector<field_parts::TermRun> runs;
      std::string firstTerm;
      TextWriter::DictionaryRouting routing(merger.postingsWriter);
      std::string previousLastTerm;
      int64_t termOrd = 0;
      int32_t blockOrd = 0;
      int64_t sumDocFreq = 0;
      int64_t sumTotalTermFreq = 0;
      uint8_t segFlags = 0;
      std::optional<TextWriter::FrequentTermsOutput> frequentTerms;
      if (plan.keepEnds && preparedNorms.presence.docsWithField) {
        frequentTerms.emplace(merger.postingsWriter, preparedNorms.presence.docsWithField);
      }

      for (auto& outputPtr : outputs) {
        RangeOutput& output = *outputPtr;
        auto& result = output.result;
        if (result.nTerms == 0) {
          result = {};
          continue;
        }

        if (frequentTerms) TextWriter::checkFrequentOrdinalCount(termOrd + result.nTerms);
        if (!Postings::fitsTermBlocks(blockOrd, result.nBlocks)) {
          throw std::length_error(Postings::TERM_BLOCK_LIMIT_ERROR);
        }
        auto start = termsOut.size();
        if (blockOrd != 0) {
          routing.add(TextWriter::separatorKey(previousLastTerm, result.firstTerm), (uint32_t)blockOrd, start);
        } else {
          routing.add({}, 0, start);
          firstTerm = std::move(result.firstTerm);
        }
        assert((uint32_t)result.nBlocks == Postings::termBlockCount(result.nTerms));
        assert(result.separatorKeys.size() == (size_t) result.nBlocks - 1);
        for (size_t i = 0; i < result.separatorKeys.size(); i++) {
          routing.add(result.separatorKeys[i], (uint32_t)blockOrd + (uint32_t)i + 1,
                      start + result.termBlockOffsets[i + 1]);
        }

        assert(result.dictionaryBytes == output.termsFile.size());
        termsOut.appendFile(output.termsFile);
        result.appendRuns(runs, (int32_t)termOrd, blockOrd, output.docs, output.positions);
        if (frequentTerms) frequentTerms->append(result.frequentTerms, termOrd);
        termOrd += result.nTerms;
        blockOrd += result.nBlocks;
        sumDocFreq += result.sumDocFreq;
        sumTotalTermFreq += result.sumTotalTermFreq;
        segFlags |= result.segFlags;
        previousLastTerm = std::move(result.lastTerm);
      }

      WrittenTerms written{{termOrd, sumDocFreq, sumTotalTermFreq}, {}, segFlags};
      if (frequentTerms) written.frequentTerms = frequentTerms->finish();
      if (termOrd == 0) {
        merger.postingsWriter.finishNonemptyStream(std::move(termsStream));
      } else {
        assert(blockOrd == (int32_t) routing.blockCount());
        written.terms = TextWriter::finishDictionary(merger.postingsWriter, std::move(termsStream), 0, routing,
            [&](LinearPack::Writer& offsets) {
              uint64_t start = 0;
              for (const auto& output : outputs) {
                auto& result = output->result;
                for (auto offset : result.termBlockOffsets) offsets.append(start + offset);
                start += result.dictionaryBytes;
                result = {};
              }
            });
        TextWriter::finishTermRuns(merger.postingsWriter, written, runs, sourceField.type, plan.flags,
                                   firstTerm, previousLastTerm);

        Signal::emit("termRoutingWritten", &written.terms, &termOrd);
      }

      return written;
    }

    void stitch(MergeAdmissionDriver::BatchAdmission& rangeAdmission, int64_t rangePostingBytes) {
      auto written = stitchTerms();
      std::vector<std::unique_ptr<MergeGramCandidates>> candidates;
      if (plan.commonGrams) {
        candidates.reserve(outputs.size());
        for (auto& range : outputs) candidates.push_back(std::move(range->gramCandidates));
      }
      outputs.clear();
      auto norms = NormsWriter::writeValues(pool, merger.postingsWriter, preparedNorms, normDocs);
      auto& field = merger.postingsWriter.addField(space.ordinal, sourceField.name);
      field.header.type = sourceField.type;
      field.header.flags = plan.flags;
      field.header.typeParameters = sourceField.typeParameters;
      field.header.analysisFingerprint = plan.analysisFingerprint;
      field.setPostings(std::move(written));
      if (plan.commonGrams) {
        std::vector<const MergeGramCandidates*> ranges;
        for (const auto& candidate : candidates) ranges.push_back(candidate.get());
        field.setPresence(preparedNorms.presence);
        merger.mergeCommonGrams(space, compactFields, field, preparedNorms.textView(),
                               plan.commonGrams, ranges, rangeAdmission, rangePostingBytes);
      }
      merger.installTextPresence(space, sortedFields, field, preparedNorms.presence, plan.keepEnds);
      if (norms) field.setNorms(*norms);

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
      mergeStoredFields(space, mergeFieldInfos, batch.bootstrapStoredDictionary);
      return;
    }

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

    auto type = batch.plan.type;
    int32_t allFlags = batch.plan.flags;
    auto storage = FieldType::storage(type);
    bool textStorage = storage == FieldType::Storage::TEXT;
    bool rebuildTerms = rebuildsNumericTerms(mergeFieldInfos, type, allFlags);
    bool isIndexedTerms = storage == FieldType::Storage::TERMS && (allFlags & FieldType::INDEX_DOCS);
    bool isOrdCol = isIndexedTerms
        && std::ranges::all_of(compactFields, [](auto* f) { return mergesOrdColumn(*f->record); });
    if (isIndexedTerms && !isOrdCol) allFlags &= ~FieldType::COLUMN_STORED;
    bool hasImpactNorms = FieldType::hasNorms(type, allFlags);
    if (textStorage && (allFlags & FieldType::INDEX_DOCS) != 0) {
      int64_t serialCost = batch.cost;
      int64_t coordinatorCost = partitionCoordinatorCost(compactFields);
      FieldRecordHeader numberHeader;
      numberHeader.type = type;
      numberHeader.flags = allFlags;
      int64_t endsBytes = batch.plan.keepEnds ? numberMergeBytes(compactFields, numberHeader, reorder,
          [](const auto* f) -> const auto& { return *f->record; },
          [](const auto* f) { return f->seg->postingsReader->maxDoc(); },
          [](const auto* f) { return f->seg->arbitrary(); }) : 0;
      if (admission.repriceRam(std::max(serialCost, coordinatorCost + termPlanCost(compactFields)))) {
        auto ranges = planTermRanges(compactFields, pool);
        if (ranges) {
          int64_t rangeBytes = MergeCostModel::termRangeWorkingBytes(compactFields.size()) + batch.postingBytes;
          int64_t completion = coordinatorCost + rangeBytes
              + std::max(endsBytes, retainedTermBytes(compactFields, ranges->size()));
          Signal::emit("termPartitionReservation", &serialCost, &completion, &rangeBytes);
          if (admission.repriceRam(std::max(serialCost, completion))) {
            auto coordinator = std::make_shared<PartitionCoordinator>(
                *this, space, admissionDriver, std::move(mergeFieldInfos),
                std::move(*ranges), batch.plan, batch.postingBytes, rangeBytes);
            coordinator->start(coordinator, admission, batch.work);
            return;
          }
        }
        if (!admission.repriceRam(serialCost)) std::unreachable();
      }
    }
    Stream normBytes;
    DocStream normDocs(pool);
    int32_t docsWithNorms = 0;
    if (textStorage) {
      buildMergedNorms(compactFields, normBytes, normDocs, docsWithNorms, pool, hasImpactNorms);
    }

    PostingsWriter::IndexFieldInfo& outputFieldInfo = postingsWriter.addField(space.ordinal, firstInfo.name);
    outputFieldInfo.header.type = type;
    outputFieldInfo.header.flags = allFlags;
    outputFieldInfo.header.typeParameters = firstInfo.typeParameters;
    outputFieldInfo.header.analysisFingerprint = batch.plan.analysisFingerprint;
    NormsWriter::PreparedNorms preparedNorms;
    if (textStorage) {
      preparedNorms = NormsWriter::prepare(pool, postingsWriter, space.ordinal, normBytes,
                                           normDocs, docsWithNorms, hasImpactNorms);
    }

    if (isOrdCol && std::ranges::any_of(compactFields, [](auto* f) {
          return replaysOrdColumn(*f->record); })) {
      mergeOrdColumnByReplay(space, compactFields, outputFieldInfo, pool, batch.postingBytes);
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

    if ((allFlags & FieldType::INDEX_DOCS) && !rebuildTerms) {
      auto writeParent = [&](auto candidates) {
        TextWriter textWriter(postingsWriter);
        textWriter.startField(space.ordinal, outputFieldInfo);
        if (textStorage && batch.plan.keepEnds)
          textWriter.collectFrequentTerms(preparedNorms.presence.docsWithField);
        textWriter.boundMergeTrie();
        if (hasImpactNorms) textWriter.setNorms(preparedNorms.textView());

        if constexpr (std::is_same_v<decltype(candidates), std::nullptr_t>) {
          mergeTerms(textWriter, compactFields, allFlags, batch.postingBytes,
                     isOrdCol ? &ordCollector.value() : nullptr,
                     std::nullopt, std::nullopt, pool);
        } else {
          mergeTermsTier<DocsEnumTier::POSITIONS, false, true>(textWriter, compactFields, batch.postingBytes,
              nullptr, {}, {}, pool, nullptr, candidates);
        }
        outputFieldInfo.setPostings(textWriter.endField());
      };
      if (batch.plan.commonGrams) {
        MergeGramCandidates candidates(ramBudget, batch.plan.commonGrams, commonGramMinimumTtf(), compactFields.size());
        {
          OperationReadScope parentReads;
          ReadFrameBinding binding(ReadFrame::independent(&parentReads.scope));
          writeParent(&candidates);
        }
        const MergeGramCandidates* range = &candidates;
        outputFieldInfo.setPresence(preparedNorms.presence);
        mergeCommonGrams(space, compactFields, outputFieldInfo, preparedNorms.textView(),
                         batch.plan.commonGrams, std::span(&range, 1), admission, batch.postingBytes);
      } else {
        writeParent(nullptr);
      }
    }

    if (isOrdCol) {
      OrdColWriter ordsWriter(pool, postingsWriter, space.ordinal, allFlags, ordCollector.value());
      auto column = ordsWriter.finish(outputFieldInfo.header.indexedTotals.numTerms);
      outputFieldInfo.setColumn(column);
    } else if (isIndexedTerms) {
      outputFieldInfo.setPresence(mergeDocsWithField(compactFields, space.ordinal, pool));
    } else if (textStorage) {
      installTextPresence(space, sortedFields, outputFieldInfo, preparedNorms.presence, batch.plan.keepEnds);
      if (auto norms = NormsWriter::writeValues(pool, postingsWriter, preparedNorms, normDocs)) {
        outputFieldInfo.setNorms(*norms);
      }
    } else if ((storage == FieldType::Storage::TERMS || storage == FieldType::Storage::VECTOR)
               && !(allFlags & FieldType::INDEX_DOCS)) {
      // Non-indexed string/binary column (column-only storage).  Vector columns use
      // the same fixed-size binary blob format (VectorHandler extends StrColHandler),
      // with values in the form VectorTranscoder chooses.
      std::optional<VectorTranscoder> vectors;
      if (storage == FieldType::Storage::VECTOR) {
        std::vector<const DecodedFieldRecord*> inputs;
        inputs.reserve(compactFields.size());
        for (auto* f : compactFields) {
          if (f->record->bytesColumn()) inputs.push_back(&*f->record);
        }
        if (!inputs.empty()) {
          auto name = (std::string_view)compactFields[0]->record->name;
          vectors.emplace(name, schema.getFieldTypePtr(name), inputs);
        }
      }
      if (auto column = mergeStrCol(space, sortedFields, allFlags, vectors ? &*vectors : nullptr,
                                    storage == FieldType::Storage::TERMS)) {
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
      } else if (rebuildTerms) {
        NumericTermsWriter terms(postingsWriter, space.ordinal, outputFieldInfo, true);
        mergePointRuns(sortedFields, [&](int64_t value, int32_t docid) { terms.add(value, docid); });
        outputFieldInfo.setPostings(terms.finish());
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
    std::optional<OperationReadScope> sourceReads;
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
            reader.reset();
            ReadFrameBinding binding(ReadFrame::independent(&sourceReads.emplace().scope));
            reader = std::make_unique<StoredFieldsReader>(*seg.postingsReader, *field, StoredFieldsReader::Access::STREAM_CHUNKS);
            source = seg.ord;
          }
          reader->readChunkDocs((int32_t)chunk, [&](int32_t doc, std::string_view encoded) {
            if (!seg.isLive(doc) || encoded.empty() || encoded[0] == 0) return true;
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

  // Reuse compressed contiguous sources when their format, field table and
  // deletes permit. Interleaved sources retain one forward reader each.
  // An inverted source stages its initial survivors in physical order.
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

  void mergeStoredFields(Space& space, std::vector<MergeFieldInfo>& fields, bool bootstrap) {
    auto name = std::string_view(fields.front().record->name);
    std::vector<const DecodedFieldRecord*> infos(space.segs.size());
    for (auto& field : fields) infos[field.seg->ord] = field.record.get();
    auto format = storedFormat(name);
    auto fieldIds = storedDictionaries.fieldIds(postingsWriter.spacePath(space.ordinal), name);
    StoredFieldsWriter writer(postingsWriter, format, storedDictionary(space, name, format, infos, bootstrap), fieldIds);
    using Access = StoredFieldsReader::Access;
    struct Source {
      std::optional<OperationReadScope> indexReads;
      std::unique_ptr<StoredFieldsReader> reader;
      std::span<const PackedTerm> names;
      int32_t remaining = 0;
      std::unique_ptr<SourceStoredValues> backed;
    };
    std::vector<Source> sources(space.segs.size());
    auto continuous = [](const Segment& seg) {
      return !seg.rootMap || seg.rootMap->kind == MergeOrder::Class::CONTIGUOUS;
    };
    auto metadata = [&](const Segment& seg) {
      return seg.postingsReader->openStoredMetadata(*infos[seg.ord]);
    };
    for (auto& seg : space.segs) {
      sources[seg.ord].remaining = seg.numLive;
      if (!infos[seg.ord] || !infos[seg.ord]->stored()->sourceBacked) continue;
      const auto& meta = *metadata(seg);
      for (size_t i = 0; i < meta.fieldNames().size(); ++i) if (meta.sourceBacked(i)) {
        auto field = std::string_view(meta.fieldNames()[i]);
        if (space.ordinal == SpaceOrdinal::ROOT && openDroppedSource) {
          auto& backed = sources[seg.ord].backed;
          if (!backed) backed = std::make_unique<SourceStoredValues>();
          backed->names.push_back(field);
        } else writer.markSourceBacked(field);
      }
    }
    auto emit = [&](const Segment& seg, int32_t dest, int32_t local, std::string_view body, auto names) {
      auto& backed = sources[seg.ord].backed;
      if (!backed) writer.addEncodedDoc(dest, body, names);
      else backed->add(writer, dest, local, body, names, [&] { return openDroppedSource(seg.ord); });
    };
    auto copyable = [&](const Segment& seg) {
      auto& part = *infos[seg.ord]->stored();
      return !sources[seg.ord].backed && !StoredFieldsWriter::tooDirty(part.numChunks, part.numDirtyChunks)
          && writer.canCopyChunks(part.format(), metadata(seg)->dictionary());
    };
    const Segment* best = nullptr;
    for (auto& seg : space.segs) {
      auto* info = infos[seg.ord];
      if (info && continuous(seg) && !seg.hasDeletes() && (!best || info->stored()->chunksBytes > infos[best->ord]->stored()->chunksBytes)
          && copyable(seg)) best = &seg;
    }
    if (best) {
      writer.adoptFieldTable(metadata(*best)->fieldNames());
      fieldIds->follow(metadata(*best)->fieldNames(), infos[best->ord]->stored()->chunksBytes);
    }

    auto& temps = postingsWriter.getDirectory().privateTemps;
    StoredRuns runs(temps, storedRunPlan(fields), "stored fields");
    uint64_t headerBytes = 0, bodyBytes = 0;
    size_t bodyBound = 0;
    for (auto& field : fields) {
      auto& seg = *field.seg;
      if (!seg.arbitrary()) continue;
      auto& source = sources[seg.ord];
      OperationReadScope reads;
      ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
      StoredFieldsReader reader(*seg.postingsReader, *field.record, Access::STREAM_CHUNKS);
      source.names = reader.fieldNames();
      bodyBound = std::max(bodyBound, (size_t)reader.maxChunkBytes());
      int32_t local = -1;
      for (int i = 0; i < seg.numLive; ++i) {
        local = seg.rootMap->nextLocal(local);
        auto body = reader.encodedDoc(local);
        runs.add({seg.mapLocal(local), (uint32_t)body.size(), 0}, [&](auto append) { append(body); });
        headerBytes += offsetof(StoredBody, offset);
        bodyBytes += body.size();
      }
    }
    runs.finish([&](const auto& file) { Signal::emit("storedRangesSealed", (void*)&temps, (void*)&file); });
    bool spilled = runs.runCount() != 0;
    if (reorder) Signal::emit("storedFieldsReorderScratch", &name, &spilled);
    Signal::emit("storedFieldsStaged", &name, &headerBytes, &bodyBytes);

    auto extent = [&](Segment& seg) {
      auto* info = infos[seg.ord];
      if (!info || !seg.numLive) return;
      OperationReadScope reads;
      ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
      bool layout = copyable(seg);
      auto names = metadata(seg)->fieldNames();
      // Deleted rows can be the only owners of a field name. Learn IDs
      // from surviving bodies until their complete table matches.
      bool sameIds = seg.hasDeletes() ? writer.containsFieldTable(names) : writer.adoptFieldTable(names);
      bool fullCopy = layout && !seg.hasDeletes() && sameIds;
      StoredFieldsReader reader(*seg.postingsReader, *info, fullCopy ? Access::COPY_CHUNKS : Access::STREAM_CHUNKS);
      Signal::emit("storedFieldsMergeSource", &name, &seg.ord, &fullCopy);
      int32_t dest = seg.extentBase();
      int32_t copiedChunks = 0;
      if (fullCopy) {
        copiedChunks = reader.numChunks();
        writer.appendRawChunkRegion(dest, reader, 0, copiedChunks);
      } else {
        int32_t run = 0;
        auto copyThrough = [&](int32_t end) {
          if (run == end) return;
          writer.appendRawChunkRegion(dest, reader, run, end);
          dest += reader.chunkDocBoundary(end) - reader.chunkDocBoundary(run);
          copiedChunks += end - run;
        };
        for (int32_t chunk = 0; chunk < reader.numChunks(); ++chunk) {
          int32_t first = reader.chunkDocBoundary(chunk), end = reader.chunkDocBoundary(chunk + 1);
          int32_t count = end - first;
          if (count <= 0) throw SegmentCorruptError("invalid stored document range");
          if (layout && sameIds) {
            int32_t mapped = seg.mapLocal(first);
            if (mapped >= 0 && seg.mapLocal(end - 1) == (int64_t)mapped + count - 1) continue;
          }
          copyThrough(chunk);
          for (int32_t doc = first; doc < end; ++doc) if (seg.isLive(doc)) {
            auto body = reader.encodedDoc(doc);
            if (sameIds && !sources[seg.ord].backed) writer.addEncodedDoc(dest++, body);
            else {
              size_t previousSize = writer.fieldCount();
              emit(seg, dest++, doc, body, names);
              if (writer.fieldCount() != previousSize) sameIds = writer.containsFieldTable(names);
            }
          }
          run = chunk + 1;
        }
        copyThrough(reader.numChunks());
      }
      sources[seg.ord].backed.reset();
      int32_t chunks = reader.numChunks();
      Signal::emit("storedExtentChunksCopied", &copiedChunks, &chunks);
    };
    if (!reorder) {
      for (auto& seg : space.segs) extent(seg);
    } else {
      assert(space.ordinal == SpaceOrdinal::ROOT);
      std::vector<char> body;
      body.reserve(bodyBound);
      auto rows = order.rows();
      for (int32_t dest = 0; dest < space.maxDoc; ++dest) {
        auto row = rows.next();
        auto& seg = space.segs[MergeOrder::sourceOf(row)];
        auto* info = infos[seg.ord];
        if (!info) continue;
        int32_t local = MergeOrder::localOf(row);
        auto& source = sources[seg.ord];
        if (continuous(seg)) {
          if (dest == seg.extentBase()) extent(seg);
          continue;
        }
        if (seg.arbitrary()) {
          auto entry = runs.head();
          if (entry.dest != dest || entry.length > info->stored()->maxChunkBytes)
            throw FileIOException("invalid stored document scratch record");
          body.clear();
          runs.pop([&](std::span<const char> chunk) { body.insert(body.end(), chunk.begin(), chunk.end()); });
          emit(seg, dest, local, {body.data(), body.size()}, source.names);
        } else {
          if (!source.reader) {
            ReadFrameBinding binding(ReadFrame::independent(&source.indexReads.emplace().scope));
            source.reader = std::make_unique<StoredFieldsReader>(*seg.postingsReader, *info, Access::STREAM_CHUNKS);
          }
          emit(seg, dest, local, source.reader->encodedDoc(local), source.reader->fieldNames());
        }
        if (--source.remaining == 0) {
          source.backed.reset();
          source.reader.reset();
          source.indexReads.reset();
        }
      }
    }
    if (auto stored = writer.finish(space.maxDoc))
      postingsWriter.addStoredField(space.ordinal, name, space.maxDoc, *stored);
  }

  // Whether a sample of the input values (DictionarySample) rejects a merged
  // dictionary, before one is built. Inputs are sampled one at a time in
  // input order, deleted values included: they seldom change the verdict, and
  // skipping them would cost a liveness check per sampled value. Inputs are
  // read in whole ColumnRange pages, so a tile spans several of them: with
  // short tiles every page holds a sampled one and the sample fetches the
  // whole column, a second full read when the column does not stay cached.
  static constexpr uint64_t SAMPLE_TILE_PAGES = 4;
  template <typename Open>
  static bool sampleRejectsDictionary(std::span<MergeFieldInfo*> sortedFields, uint64_t inputValues,
                                      uint64_t inputBytes, Open&& open) {
    DictionarySample sample(inputValues, inputBytes, SAMPLE_TILE_PAGES * ColumnRange::PAGE_BYTES);
    if (!sample.active()) return false;
    uint64_t base = 0;
    bool sampling = true;
    for (auto* f : sortedFields) {
      if (!sampling) break;
      if (!f || !f->record->bytesColumn()) continue;
      auto count = (uint64_t)f->record->numValues;
      auto input = open(*f);
      sample.forEachRun(base, base + count, [&](uint64_t begin, uint64_t end) {
        for (auto r = begin; sampling && r < end; r++) {
          sampling = sample.add(input->column.stringAt(input->column.entryOf((int64_t)(r - base))));
        }
      });
      base += count;
    }
    return sample.rejects();
  }

  // Merges string columns into a sorted dictionary when that pays
  // (StringDictionary::pays). A first pass over the merged rows collects the
  // live values' distinct entries and their plain size, reading each input
  // dictionary entry once; a second writes the entries, ordinals and rank
  // indexes. Inputs that stayed plain are tried too: values repeated across
  // small flushes may pay only once merged. Returns nothing, having written
  // nothing, when the dictionary would not pay, outgrows its limit or a sample
  // of the inputs rejects it first (DictionarySample): the caller then writes
  // a plain column.
  std::optional<WrittenColumn<field_parts::BytesColumn>> mergeStrDictionary(
      const Space& space, std::span<MergeFieldInfo*> sortedFields, bool multiValued) {
    uint64_t inputBytes = 0, inputValues = 0;
    for (auto* f : sortedFields) {
      if (!f || !f->record->bytesColumn()) continue;
      inputBytes += f->record->bytesColumn()->plainBytes();
      inputValues += (uint64_t)f->record->numValues;
    }

    auto poolGuard = MemPool::threadLocalPoolGuard();
    auto& pool = poolGuard.pool();
    StringDictionary dictionary(StringDictionary::budget(inputBytes));
    struct Input {
      OperationReadScope pins;
      ColumnRange window;
      StrColReader column;
      explicit Input(MergeFieldInfo& f)
          : column(withReadScope(&pins.scope, [&] { return StrColReader(*f.seg->postingsReader, *f.record, &window); })) {}
      std::pair<int64_t, int64_t> valueRanks(int64_t rank) const {
        return column.multiValued() ? column.getStartEndValueRank(rank) : std::pair{rank, rank + 1};
      }
    };
    if (sampleRejectsDictionary(sortedFields, inputValues, inputBytes, [](MergeFieldInfo& f) { return std::make_unique<Input>(f); })) {
      return {};
    }
    std::vector<std::unique_ptr<Input>> inputs(space.segs.size());
    // An input dictionary entry's insertion id, filled when the entry is first seen.
    constexpr uint32_t UNSEEN = UINT32_MAX;
    std::vector<std::vector<uint32_t>> entryIds(space.segs.size());
    ColumnRows rows(inputs.size(), reorder ? &order : nullptr);
    auto open = [&](int32_t i) {
      auto* field = sortedFields[i];
      if (!field || !field->record->bytesColumn()) return;
      auto& input = inputs[i] = std::make_unique<Input>(*field);
      if (input->column.dictionaryEncoded() && entryIds[i].empty())
        entryIds[i].assign((size_t)input->column.storedStrings(), UNSEEN);
      withReadScope(&input->pins.scope, [&] { rows.add(*field->seg, input->column.docsReader()); });
    };
    auto close = [&](int32_t i) {
      rows.release(i);
      inputs[i].reset();
    };

    uint64_t plainBytes = 0;
    int64_t totalValues = 0;
    while (rows.next(open, close)) {
      auto source = rows.sourceOrd();
      auto& input = *inputs[source];
      auto [start, end] = input.valueRanks(rows.populatedRank());
      for (auto r = start; r < end; ++r) {
        auto entry = input.column.entryOf(r);
        auto [lo, hi] = input.column.stringOffsets(entry);
        plainBytes += (uint64_t)(hi - lo);
        totalValues++;
        if (input.column.dictionaryEncoded()) {
          auto& id = entryIds[source][(size_t)entry];
          if (id == UNSEEN) {
            auto added = dictionary.add(input.column.stringAt(entry));
            if (!added) return {};
            id = *added;
          }
        } else if (!dictionary.add(input.column.stringAt(entry))) {
          return {};
        }
      }
    }
    if (!totalValues || !StringDictionary::pays(dictionary.bytes(), dictionary.size(), (uint64_t)totalValues, plainBytes)) {
      return {};
    }
    dictionary.finish();

    PresenceWriter docsWriter(pool, postingsWriter, space.ordinal);
    u_ptr<MonoWriter> endValueRankWriter;
    OutputStreamPtr endValueRankOut;
    if (multiValued) {
      endValueRankOut = postingsWriter.getOutputStream();
      endValueRankWriter = pool.make_unique_align<MonoWriter>(8, pool, *endValueRankOut);
    }
    rows.rewind();
    int64_t written = 0;
    auto bytes = writeStringDictionary(postingsWriter, pool, dictionary, plainBytes, [&](auto&& add) {
      while (rows.next(open, close)) {
        auto source = rows.sourceOrd();
        auto& input = *inputs[source];
        auto [start, end] = input.valueRanks(rows.populatedRank());
        for (auto r = start; r < end; ++r) {
          auto entry = input.column.entryOf(r);
          auto id = input.column.dictionaryEncoded() ? entryIds[source][(size_t)entry]
                                                     : *dictionary.find(input.column.stringAt(entry));
          add(dictionary.ord(id));
        }
        written += end - start;
        if (endValueRankWriter) endValueRankWriter->addInt64(written);
        docsWriter.startDoc(rows.doc());
      }
    });
    assert(written == totalValues);
    field_parts::Slice endValueRanks;
    if (endValueRankWriter) endValueRanks = endValueRankWriter->finish(postingsWriter, std::move(endValueRankOut));
    return WrittenColumn{bytes, totalValues, docsWriter.finish(), endValueRanks, field_parts::Slice{}, {}};
  }

  // Merges non-indexed string/binary columns written by StrColHandler.
  // Rebuilds the value bytes, end offsets for variable-size values and end value
  // ranks for multi-valued docs.  A vector column's values pass through
  // vectors, which also chooses the column's encoding. Strings may be written
  // as a dictionary instead (mergeStrDictionary).
  std::optional<WrittenColumn<field_parts::BytesColumn>> mergeStrCol(const Space& space, std::span<MergeFieldInfo*> sortedFields,
                                                                     int32_t flags, VectorTranscoder* vectors,
                                                                     bool strings) {
    assert(sortedFields.size() == space.segs.size());
    assert(!(flags & FieldType::INDEX_DOCS));
    // Strings are written multi-valued when an input is (StrColHandler::writeColumn);
    // vector columns follow the declared flag.
    bool multiValued = strings
        ? std::ranges::any_of(sortedFields, [](const auto* f) { return f && f->record->endValueRanks(); })
        : (flags & FieldType::MULTI_VALUED) != 0;
    if (strings && !vectors) {
      if (auto dictionary = mergeStrDictionary(space, sortedFields, multiValued)) return dictionary;
    }

    auto poolGuard = MemPool::threadLocalPoolGuard();
    auto& pool = poolGuard.pool();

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

    struct Input {
      OperationReadScope pins;
      ColumnRange window;
      StrColReader column;
      std::optional<VectorTranscoder> convert;
      Input(MergeFieldInfo& f, const VectorTranscoder* vectors)
          : column(withReadScope(&pins.scope, [&] { return StrColReader(*f.seg->postingsReader, *f.record, &window); })) {
        if (vectors) convert.emplace(*vectors).startInput(*f.record);
      }
    };
    std::vector<std::unique_ptr<Input>> inputs(space.segs.size());
    ColumnRows rows(inputs.size(), reorder ? &order : nullptr);
    auto open = [&](int32_t i) {
      auto* field = sortedFields[i];
      if (!field || !field->record->bytesColumn()) return;
      Signal::emit("mergeColumnSource", field->seg->postingsReader, (void*)field->record.get());
      auto& input = inputs[i] = std::make_unique<Input>(*field, vectors);
      withReadScope(&input->pins.scope, [&] { rows.add(*field->seg, input->column.docsReader()); });
    };
    auto close = [&](int32_t i) {
      rows.release(i);
      if (inputs[i] && inputs[i]->convert) vectors->addClamped(inputs[i]->convert->clampedCount());
      inputs[i].reset();
    };
    while (rows.next(open, close)) {
      auto& input = *inputs[rows.sourceOrd()];
      int64_t rank = rows.populatedRank();
      auto [start, end] = input.column.multiValued() ? input.column.getStartEndValueRank(rank)
                                                     : std::pair{rank, rank + 1};
      for (auto r = start; r < end; ++r) {
        auto value = input.column.stringAt(input.column.entryOf(r));
        emitValue(input.convert ? (*input.convert)(value) : value);
        if (ownerWriter) ownerWriter->addInt64(rows.doc());
      }
      if (endValueRankWriter) endValueRankWriter->addInt64(totalValues);
      docsWriter.startDoc(rows.doc());
    }
    for (const auto& input : inputs)
      if (input && input->convert) vectors->addClamped(input->convert->clampedCount());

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
    field_parts::BytesColumn bytes;
    bytes.values = postingsWriter.finishStream(std::move(valuesOut));
    bytes.endOffsets = endOffsets;
    bytes.vectorEncoding = vectors ? (uint8_t)vectors->outputEncoding() : (uint8_t)0;
    bytes.vectorWrittenUnit = vectors && vectors->outputUnit();
    return WrittenColumn{bytes, totalValues, presence, endValueRanks, owners, {}};
  }

  std::vector<MergePoint> synthesizePointRun(MergeFieldInfo& field) {
    Segment& segment = *field.seg;
    const auto& info = *field.record;
    OperationReadScope pins;
    ReadFrameBinding binding(ReadFrame::independent(&pins.scope));
    ColumnRange bytes;
    IntColReader reader(*segment.postingsReader, info, &bytes);
    IntColReader::BlockValues values(reader, false);
    const auto& docs = reader.docsReader();
    auto it = docs.bitmapIterator();
    std::vector<MergePoint> run;
    run.reserve((size_t)field.emittedValues);
    for (int32_t rank = 0; rank < docs.docsWithField(); ++rank) {
      auto mapped = segment.mapLocal(docs.allRows() ? rank : it.next());
      if (mapped < 0) continue;
      auto [lo, hi] = reader.multiValued() ? reader.getStartEndValueRank(rank)
                                           : std::pair<int64_t, int64_t>{rank, rank + 1LL};
      for (auto r = lo; r < hi; ++r) run.push_back({values.valueAt(r), mapped});
    }
    sortPointsByValueDocid(std::span<MergePoint>(run));
    return run;
  }

  // Emits every live value of the field in value then docid order, from each
  // source's points or, where it has none, its sorted column.
  template <class Emit>
  void mergePointRuns(std::span<MergeFieldInfo*> sortedFields, Emit emit) {
    auto poolGuard = MemPool::threadLocalPoolGuard();
    MemPool& pool = poolGuard.pool();
    // Each run decodes its leaves in order.
    std::vector<std::unique_ptr<ColumnRange>> windows;
    auto makeRun = [&](MergeFieldInfo* field) {
      if (field->record->points()) {
        auto* reader = pool.make<PointsReader>(
            *field->seg->postingsReader, *field->record, windows.emplace_back(std::make_unique<ColumnRange>(readWindow)).get());
        return PointRun(*field->seg, *reader, pool, field->emittedValues);
      }
      return PointRun(*field->seg, synthesizePointRun(*field));
    };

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
    if (active.empty()) return;

    IndirectPQ<PointRun, PointRunCompare> queue(active);
    while (queue.size() != 0) {
      PointRun& run = queue.top();
      emit(run.point().value, run.point().docid);
      if (run.next()) queue.updateTop();
      else queue.removeTop();
    }
    for (const PointRun& run : runs) run.report((std::string_view)sortedFields[run.sourceOrd()]->record->name);
  }

  std::optional<field_parts::Points> mergePoints(std::span<MergeFieldInfo*> sortedFields, int64_t numValues) {
    if (numValues == 0) return {};
    auto output = postingsWriter.getOutputStream();
    PointsWriter writer(*output, PointsWriter::Options{});
    mergePointRuns(sortedFields, [&](int64_t value, int32_t docid) { writer.addPoint(value, docid); });
    assert(writer.numPoints() == (uint64_t)numValues);
    return writer.finish(postingsWriter, std::move(output));
  }

  struct NoNumberMergeHook {
    void operator()(int64_t, int32_t, int64_t) const {}
  };

  WrittenColumn<field_parts::NumberColumn> mergeIntCol(const Space& space, std::span<MergeFieldInfo*> sortedFields,
                            const FieldRecordHeader& field, std::vector<BKDWriter::Point>* geoPoints,
                            std::vector<BasicBKDWriter<BKDInt64Traits>::Point>* rangePoints) {
    auto type = field.type;
    if (geoPoints) {
      return writeMergedIntCol(space, sortedFields, field, [&](int64_t value, int32_t doc, int64_t) {
        geoPoints->push_back({geo::unpackLatitude(value), geo::unpackLongitude(value), doc});
      });
    }
    if (rangePoints) {
      int64_t low = 0;
      return writeMergedIntCol(space, sortedFields, field, [&](int64_t value, int32_t doc, int64_t valueRank) {
        if ((valueRank & 1) == 0) low = value;
        else rangePoints->push_back({low, value, doc});
      });
    }
    if (type == FieldType::GEO_POINT) {
      field_parts::GeoBounds bounds;
      auto written = writeMergedIntCol(space, sortedFields, field, [&](int64_t value, int32_t, int64_t) {
        bounds.include(geo::unpackLatitude(value), geo::unpackLongitude(value));
      });
      if (written.numValues != 0) written.bounds = bounds;
      return written;
    }
    if (type == FieldType::INTERVAL) {
      field_parts::IntervalBounds bounds;
      auto written = writeMergedIntCol(space, sortedFields, field, [&](int64_t value, int32_t, int64_t valueRank) {
        auto& axis = (valueRank & 1) == 0 ? bounds.low : bounds.high;
        axis.include(value, value);
      });
      if (written.numValues != 0) written.bounds = bounds;
      return written;
    }
    return writeMergedIntCol(space, sortedFields, field, NoNumberMergeHook{});
  }

  void installTextPresence(const Space& space, std::span<MergeFieldInfo*> fields, IndexFieldInfo& field,
                           WrittenPresence presence, bool keepEnds) {
    if (!keepEnds) {
      field.setPresence(presence);
      return;
    }
    auto result = writeMergedIntCol(space, fields, field.header, NoNumberMergeHook{}, PreparedNumberPresence{presence});
    field.setValueEnds({result.column, result.numValues, std::get<field_parts::ScalarBounds>(result.bounds)},
                       presence, result.endValueRanks);
  }

  struct PreparedNumberPresence {
    WrittenPresence presence;

    LUXIR_INLINE void startDoc(int32_t) {}
    LUXIR_INLINE void startRange(int32_t, int32_t) {}

    WrittenPresence finish(int32_t rows) const {
      if (presence.docsWithField != rows)
        throw std::logic_error("merged value ends row count differs from presence");
      return presence;
    }
  };

  struct OpenNumberInput {
    OperationReadScope pins;
    ColumnRange bytes;
    IntColReader column;
    IntColReader::BlockValues values;

    explicit OpenNumberInput(MergeFieldInfo& f)
        : column(withReadScope(&pins.scope, [&] { return IntColReader(*f.seg->postingsReader, *f.record, &bytes); })),
          values(column, f.seg->arbitrary()) {}

    const DocsReader& docs() const { return column.docsReader(); }
  };

  struct OpenEndsInput {
    OperationReadScope pins;
    ColumnRange bytes;
    std::optional<IntColReader> number;
    std::optional<IntColReader::BlockValues> decoded;
    std::optional<DocsReader> presence;

    explicit OpenEndsInput(MergeFieldInfo& f) {
      withReadScope(&pins.scope, [&] {
        auto& postings = *f.seg->postingsReader;
        if (auto* ends = f.record->valueEnds()) {
          number.emplace(postings, *f.record, *ends, &bytes);
          decoded.emplace(*number, f.seg->arbitrary());
        } else {
          presence.emplace(postings, *f.record);
        }
      });
    }

    const DocsReader& docs() const { return number ? number->docsReader() : *presence; }
  };

  template <class EmitValue, class Prepared = std::monostate>
  WrittenColumn<field_parts::NumberColumn> writeMergedIntCol(const Space& space, std::span<MergeFieldInfo*> sortedFields,
                                  const FieldRecordHeader& field, EmitValue emitValue, Prepared supplied = {}) {
    constexpr bool textEnds = std::same_as<Prepared, PreparedNumberPresence>;
    using Input = std::conditional_t<textEnds, OpenEndsInput, OpenNumberInput>;
    auto type = field.type;
    bool scalarBounds = textEnds || FieldType::isNumericColumn(type);
    assert(sortedFields.size() == space.segs.size());  // expect non-compacted fields to make the code a little simpler.

    auto poolGuard = MemPool::threadLocalPoolGuard();
    auto& pool = poolGuard.pool();

    bool rankedInputs = type == FieldType::INTERVAL
        || std::ranges::any_of(sortedFields, [](const auto* field) {
          return field && field->record->endValueRanks();
        });
    auto valuesOut = postingsWriter.getOutputStream();
    IntColWriter valuesWriter(*valuesOut, field, rankedInputs);
    auto presence = [&] {
      if constexpr (textEnds) return supplied;
      else return PresenceWriter(pool, postingsWriter, space.ordinal);
    }();
    EndValueRanksWriter ranks(pool, postingsWriter);
    int64_t endOut = 0;
    auto appendRow = [&](int64_t length) {
      endOut += length;
      if (rankedInputs) ranks.appendRow(length);
    };
    auto appendSingletons = [&](int32_t count) {
      endOut += count;
      if (rankedInputs) ranks.appendSingletons(count);
    };
    // Appends one doc's values [startIn, endIn).
    auto emitDoc = [&](MergeFieldInfo& field, auto& values, int64_t startIn, int64_t endIn, int32_t mapped) {
      field.emittedValues += endIn - startIn;
      presence.startDoc(mapped);
      appendRow(endIn - startIn);

      for (int64_t rank = startIn; rank < endIn; rank++) {
        int64_t value = values.valueAt(rank);
        valuesWriter.addInt64(value);
        emitValue(value, mapped, rank - startIn);
      }
    };

    std::vector<std::unique_ptr<Input>> inputs(sortedFields.size());
    ColumnRows rows(inputs.size(), reorder ? &order : nullptr);
    auto open = [&](int32_t i) {
      auto* field = sortedFields[i];
      if (!field) return;
      if constexpr (!textEnds) {
        if (!field->record->numberColumn()) return;
      }
      Signal::emit("mergeColumnSource", field->seg->postingsReader, (void*)field->record.get());
      auto& input = inputs[i] = std::make_unique<Input>(*field);
      withReadScope(&input->pins.scope, [&] { rows.add(*field->seg, input->docs()); });
    };
    auto close = [&](int32_t i) { rows.release(i); inputs[i].reset(); };
    bool canCopy = !reorder && !rankedInputs && scalarBounds;
    auto copyableEncoding = [&](const IntColReader& column, int64_t block) {
      if constexpr (!textEnds) return true;
      // An aligned block can be copied from an older segment if it is already plain.
      auto info = column.blockInfo(block);
      return info.raw() || (info.forPacked() && info.scaledSlope == 0);
    };
    int64_t copiedBlocks = 0;
    while (rows.next(open, close)) {
      auto source = rows.sourceOrd();
      auto& input = *inputs[source];
      int32_t dest = rows.doc();
      if constexpr (textEnds) {
        if (!input.number) {
          int32_t count = std::max(1, rows.takeDense(INT_MAX).count);
          valuesWriter.appendConstant(field_parts::ValueEnds::UNKNOWN, count);
          sortedFields[source]->emittedValues += count;
          appendSingletons(count);
          continue;
        }
      }
      auto& column = [&]() -> IntColReader& {
        if constexpr (textEnds) return *input.number;
        else return input.column;
      }();
      auto& values = [&]() -> IntColReader::BlockValues& {
        if constexpr (textEnds) return *input.decoded;
        else return input.values;
      }();
      if constexpr (std::is_same_v<EmitValue, NoNumberMergeHook>) {
        if (!rankedInputs || (textEnds && !column.multiValued())) {
          constexpr int32_t block = IntColWriter::BLOCK_SIZE;
          int32_t first = rows.populatedRank();
          bool aligned = canCopy && first % block == endOut % block;
          // Stop at the next block boundary if both streams can reach it together.
          auto batch = rows.takeDense(aligned ? block - first % block : INT_MAX);
          if (batch.count != 0) {
            if (batch.count == block && aligned &&
                (!IntColWriter::writesLeafSums(type, rankedInputs) ||
                 column.leafMeta().leafSum(first / NumColumnFormat::LEAF_ZONE_SIZE)) &&
                copyableEncoding(column, first / block)) {
              valuesWriter.copyBlock(column, first / block);
              ++copiedBlocks;
            } else if (batch.frameSize != 0) {
              valuesWriter.appendMasked(values, batch.first, batch.frameSize, batch.live, batch.count);
            } else {
              valuesWriter.append(values, batch.first, batch.count);
            }
            sortedFields[source]->emittedValues += batch.count;
            presence.startRange(dest, batch.count);
            appendSingletons(batch.count);
            continue;
          }
        }
      }
      auto ends = column.getEndValueRankReader();
      assert(type != FieldType::INTERVAL || ends);
      int64_t rank = rows.populatedRank();
      auto [start, end] = ends ? ends->valuesAt(rank) : std::pair{rank, rank + 1};
      if (ends) {
        const auto& f = *sortedFields[source];
        if (start < 0 || end <= start || end > column.numValues()) {
          segmentReadContext(f.seg->postingsReader->core(), *f.record,
                             f.record->endValueRanks().location.filenum()).invalid("invalid number column rank interval");
        }
        if constexpr (textEnds) {
          const auto& descriptor = *f.record->valueEnds();
          if (end > start + 1 && descriptor.bounds.min < 0) {
            for (int64_t at = start; at < end; ++at) {
              if (values.valueAt(at) < 0) {
                segmentReadContext(f.seg->postingsReader->core(), *f.record,
                    descriptor.number.location.filenum()).invalid("unknown text end must be a singleton row");
              }
            }
          }
        }
      }
      emitDoc(*sortedFields[source], values, start, end, dest);
    }

    Signal::emit("mergeNumericBlocksCopied", &copiedBlocks, &endOut);
    auto written = valuesWriter.finish(postingsWriter, std::move(valuesOut));
    assert(endOut == written.numValues);
    assert(!rankedInputs || ranks.numValues() == written.numValues);
    // Preserve the existing number-column layout when deletes remove every array.
    auto endValueRanks = ranks.finish(rankedInputs && !textEnds);
    auto writtenPresence = [&] {
      if constexpr (textEnds) return presence.finish(rankedInputs ? ranks.numRows() : (int32_t)endOut);
      else return presence.finish();
    }();
    return {written.column, written.numValues, writtenPresence, endValueRanks, {},
            scalarBounds && !written.bounds.empty() ? field_parts::Bounds(written.bounds) : field_parts::Bounds{}};
  }

};


}
