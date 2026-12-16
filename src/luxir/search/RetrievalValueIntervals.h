// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "Collector.h"
#include "RetrievalFrontier.h"
#include "SearchRequest.h"
#include "luxir/reader/MonotonicPoints.h"
#include "luxir/store/StorageReadError.h"

namespace luxir {

struct RetrievalBatch::ValueIntervals {
  using Points = MonotonicPoints<uint32_t>;
  static constexpr uint32_t blockSize = NumColumnFormat::BLOCK_SIZE;
  static constexpr size_t maxWindows = 128;

  IntervalInput& selection;
  SegmentCore& core;
  SegmentReadContext context;
  std::optional<Points> ends;
  std::pmr::vector<ValueInterval>& intervals;
  std::pmr::vector<uint32_t> endpointRanks; // Deduplicated start, end and terminal positions.
  std::pmr::vector<int64_t> endpoints;

  struct EndProgress {
    std::pmr::vector<uint32_t> ranks;
    std::pmr::vector<int64_t> raw;
    size_t next; // Only the preceding raw endpoints have been decoded.
  };

  struct NoPoll { void operator()(size_t) const {} };

  template<class Poll = NoPoll>
  ValueIntervals(IntervalInput& input, std::pmr::memory_resource& memory, SegmentReadContext context, Poll poll = {})
      : selection(input), core(input.reader.core()), context(context),
        intervals(input.intervals), endpointRanks(&memory), endpoints(&memory) {
    const auto& field = selection.field;
    if (endpointsReady()) return;
    assert(intervals.empty());
    if (field.docsWithField <= 0 || field.numValues < field.docsWithField) context.invalid("invalid array dimensions");
    if (field.endValueRanks()) {
      auto slice = field.endValueRanks();
      ends.emplace(slice, field.docsWithField, segmentReadContext(core, field, slice.location.filenum()));
    } else if (field.docsWithField != field.numValues) {
      context.invalid("missing end-value ranks for an array column");
    }
    auto collect = [&](size_t size, const auto& rankAt) {
      intervals.reserve(size);
      for (size_t at = 0; at < size; ++at) {
        poll(at);
        uint32_t rank = rankAt(at);
        if (rank >= (uint32_t)field.docsWithField || (!intervals.empty() && rank < intervals.back().docRank)) {
          context.invalid("array document rank outside column or out of order");
        }
        if (!intervals.empty() && rank == intervals.back().docRank) intervals.back().pastOccurrence = at + 1;
        else intervals.push_back({at, at + 1, rank});
      }
    };
    if (field.docsBitmap()) {
      collect(selection.ranked.size(), [&](size_t i) { return selection.ranked[i].index; });
    } else {
      if (field.docsWithField != selection.reader.maxDoc()) context.invalid("missing array docs bitmap");
      collect(selection.rows.size(), [&](size_t i) { return (uint32_t)selection.docs[selection.rows[i]].docId(); });
    }
    if (ends) {
      endpointRanks.reserve(2 * intervals.size() + 1);
      ends->endpointRanks(intervals.size(), [&](size_t i) { poll(i); return intervals[i].docRank; },
                         [&](uint32_t rank) { endpointRanks.push_back(rank); });
      endpoints.resize(endpointRanks.size());
    }
  }

  ValueIntervals(IntervalInput& input, SegmentReadContext context, EndProgress& progress);

  EndProgress suspendEnds(size_t next) {
    return {std::move(endpointRanks), std::move(endpoints), next};
  }

  template<class Poll = NoPoll>
  void validateIntervals(size_t& totalBytes, size_t elementBytes, auto&& allocations, Poll poll = {}) {
    bool ready = endpointsReady();
    if (!ready && ends) {
      Points::Check check(*ends, selection.field.numValues, Points::Increment::ONE);
      for (size_t i = 0; i < endpoints.size(); ++i) {
        poll(i);
        check.observe(endpointRanks[i], endpoints[i]);
      }
      check.finish();
    }
    size_t current = 0;
    auto endpoint = [&](uint32_t rank) -> uint64_t {
      if (endpointRanks[current] != rank) ++current;
      assert(endpointRanks[current] == rank);
      return endpoints[current];
    };
    for (size_t i = 0; i < intervals.size(); ++i) {
      poll(i);
      auto& interval = intervals[i];
      if (!ready) {
        auto rank = interval.docRank;
        interval.begin = !ends ? rank : rank ? endpoint(rank - 1) : 0;
        interval.end = !ends ? (uint64_t)rank + 1 : endpoint(rank);
      }
      uint64_t n = interval.end - interval.begin;
      auto copies = allocations(interval);
      if (!copies) continue;
      if (n > (SIZE_MAX - totalBytes) / elementBytes / copies) throw std::bad_array_new_length();
      totalBytes += (size_t)n * elementBytes * copies;
    }
    selection.intervalsReady = true;
  }

  bool endpointsReady() const { return selection.intervalsReady; }

  uint32_t row(size_t i) const { return selection.field.docsBitmap() ? selection.ranked[i].row : selection.rows[i]; }

  NumBlockInfo descriptor(ReadView view, uint64_t offset) const {
    if (offset > view.size() || sizeof(NumBlockInfo) > view.size() - offset ||
        (uintptr_t)(view.data() + offset) % alignof(NumBlockInfo)) {
      context.invalid("invalid numeric descriptor view");
    }
    return loadUnaligned<NumBlockInfo>(view.data() + offset);
  }

  ReadRange endTable() const { return core.part(ends->descriptors(), PartKind::COLUMN_INDEX).whole(); }

  struct Cursor {
    uint64_t interval = 0;
    uint64_t next = 0; // First unfilled position, possibly inside this interval.

    uint64_t begin(std::span<const ValueInterval> intervals) const {
      return std::max(next, intervals[interval].begin);
    }
    uint64_t take(std::span<const ValueInterval> intervals, uint64_t limit, uint32_t& remaining) {
      uint64_t start = begin(intervals);
      next = std::min({intervals[interval].end, limit, start + remaining});
      remaining -= (uint32_t)(next - start);
      if (next == intervals[interval].end) ++interval;
      return next;
    }

    template<class Touches>
    uint64_t takeTouching(std::span<const ValueInterval> intervals, uint64_t limit, uint32_t& remaining,
                          Touches&& touches) {
      auto end = take(intervals, limit, remaining);
      while (remaining && end < limit && interval < intervals.size()) {
        auto start = begin(intervals);
        if (start >= limit || !touches(end, start)) break;
        end = take(intervals, limit, remaining);
      }
      return end;
    }

    std::pair<uint64_t, Cursor> split(std::span<const ValueInterval> intervals, uint64_t end) const;
  };

  struct EndpointWindow {
    ValueIntervals& plan;
    NumBlockInfo descriptor;
    uint64_t index; // Endpoint descriptor block, in the sidecar.
    uint64_t first, end; // Indexes into plan.endpointRanks.
    LinearPack::Window extent; // Exact checked payload bytes and bit phase.

    NumericPointBlock block() const { return plan.ends->block((uint32_t)index, descriptor); }
    void narrow() {
      extent = block().window(plan.endpointRanks[first] % blockSize, plan.endpointRanks[end - 1] % blockSize + 1);
    }
    std::optional<std::array<EndpointWindow, 2>> split() const {
      if (end == first + 1) return {};
      auto left = *this;
      auto right = left;
      left.end = right.first = first + (end - first) / 2;
      left.narrow();
      right.narrow();
      return std::array{left, right};
    }
    ReadRange range() const {
      return plan.core.part(plan.ends->payload(), PartKind::COLUMN_INDEX)
          .subrange(descriptor.payloadOffset() + extent.offset, extent.bytes);
    }
    template<class Poll = NoPoll>
    void decode(ReadView bytes, Poll poll = {}) const {
      NumericPointBlock::decode(descriptor, bytes, extent, [&](auto read) {
        for (size_t i = first; i < end; ++i) {
          poll(i);
          plan.endpoints[i] = read(plan.endpointRanks[i] % blockSize);
        }
      });
    }
  };

  template<class Poll = NoPoll>
  void planEndpoints(std::span<const uint32_t> ranks, uint64_t offset, auto&& descriptor,
                     std::pmr::vector<EndpointWindow>& windows, Poll poll = {}) {
    ends->walk(ranks, descriptor,
        [&](uint32_t index, const NumBlockInfo& info, LinearPack::Window extent, size_t first, size_t end) {
      windows.push_back({*this, info, index, first + offset, end + offset, extent});
      return true;
    }, poll);
  }

  enum class EndMode { Whole, Selected };

  struct EndSelection {
    ValueIntervals& plan;
    EndMode mode;
    size_t first; // First undecoded index in the plan's rank list.
  };

  struct EndBlock {
    uint32_t index;
    size_t first, past; // Rank-list indices for one descriptor.
  };

  EndBlock selectedEndBlock(size_t first) const;

  struct EndRead {
    ValueIntervals& plan;
    ReadRange range;
    EndMode mode;
    uint32_t firstBlock;
    size_t first, past; // Rank-list indices covered by this descriptor range.

    template<class Poll = NoPoll>
    void consume(ReadView view, std::pmr::vector<EndpointWindow>& windows, Poll poll = {}) const {
      auto ranks = std::span(plan.endpointRanks).subspan(first, past - first);
      if (mode == EndMode::Whole) {
        auto table = plan.ends->table(view);
        plan.planEndpoints(ranks, first, [&](uint32_t index) -> const auto& { return table[index]; }, windows, poll);
      } else {
        plan.planEndpoints(ranks, first, [&](uint32_t index) {
          return plan.descriptor(view, (uint64_t)(index - firstBlock) * sizeof(NumBlockInfo));
        }, windows, poll);
      }
    }
  };

  EndRead wholeEndRead(size_t first);
  static void planEndTables(RetrievalBatch& batch, std::span<const EndSelection> selections,
                            std::pmr::vector<EndRead>& reads);
  static void readWholeEndTables(RetrievalBatch& batch, bool limited, std::span<ValueIntervals*> plans,
                                 std::pmr::vector<EndpointWindow>& windows);
  static void readEndpoints(RetrievalBatch& batch, bool limited, std::span<const EndpointWindow> windows);
  static void readDescriptors(RetrievalBatch& batch, bool limited, const ValueIntervals& plan, ReadPart table,
                              std::span<const uint64_t> indexes, std::span<NumBlockInfo> result);
  static void prepareEndpointPayloads(std::span<const EndpointWindow> windows, ReadScopeAccess& pins, Frontier& reads,
                                      bool probe, std::pmr::vector<ReadRange>& ranges,
                                      std::pmr::vector<Frontier::Probe>& probes);
  static void observe(RetrievalBatch& batch, ReadRange range);

  static void decodeEndpoints(RetrievalBatch& batch, std::span<const EndpointWindow> windows, auto&& view) {
    size_t readIndex = 0;
    for (const auto& window : windows) {
      batch.checkCancelled();
      window.decode(window.extent.bytes ? view(readIndex++) : ReadView());
    }
  }

  static std::exception_ptr readRanges(RetrievalBatch& batch, bool limited, std::span<const ReadRange> ranges,
                                       auto&& consume) {
    auto temporary = batch.req.makeReadScope();
    auto& scope = limited ? batch.req.readScope : temporary;
    ReadScopeAccess pins(scope);
    std::pmr::vector<Frontier::Probe> probes(&batch.scratch);
    return batch.readAttempt(scope, limited, [&](Frontier& reads) {
      probes.reserve(ranges.size());
      for (const auto& range : ranges) probes.emplace_back(pins, reads, range, !limited);
    }, [&](const Frontier& reads) {
      consume([&](size_t i) {
        observe(batch, ranges[i]);
        return probes[i].view(reads);
      });
    });
  }

  struct LocalRead {
    struct Ordinary {
      ReadScope scope; // Retains successful fallback pins until this stage finishes.
      ReadScopeAccess pins;
      explicit Ordinary(SearchRequest& req);
    };

    RetrievalBatch& batch;
    ReadScopeAccess requestPins;
    std::optional<Ordinary> ordinary; // Fallback owner for the current numeric stage.
    std::optional<ReadScopeAccess::ItemRead> loan;
    InputFile* loanFile = nullptr; // Keeps adjacent binds on the same item record.

    explicit LocalRead(RetrievalBatch& batch);
    void switchFile(InputFile& file);
    void select(InputFile& file);
    bool usesWhole(const ReadPart& part);
    std::optional<ReadView> probeWhole(const ReadPart& part);
    bool readWholeEnds(ValueIntervals& plan);
    bool readEnds(ValueIntervals& plan, EndMode mode, size_t& next);
    const char* pin(ReadRange range, std::optional<Ordinary>& fallback);
    std::optional<ReadView> bindTable(const ReadPart& part, std::optional<Ordinary>& fallback);
    std::optional<ReadView> bindScratch(const ReadPart& part, uint64_t start, uint64_t bytes,
                                       std::optional<Ordinary>& fallback);
  private:
    template<bool Resume>
    bool readEndsImpl(ValueIntervals& plan, EndMode mode, size_t& next);
  };
};

} // namespace luxir
