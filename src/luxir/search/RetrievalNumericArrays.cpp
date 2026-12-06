// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalFrontier.h"

#include "Collector.h"
#include "SearchRequest.h"
#include "luxir/reader/MonotonicPoints.h"
#include "luxir/reader/MonoReader.h"
#include "luxir/util/Signal.h"

namespace luxir {

bool RetrievalBatch::cachedNumericArrays(PostingsReader& reader, const DecodedFieldRecord& field) {
  const auto* number = field.numberColumn();
  if (!number || !FieldType::isNumericColumn(field.type)) return false;
  auto& core = reader.core();
  return core.isCached(number->index()) || (field.docsBitmap() && core.isCached(field.docsBitmap())) ||
      (field.endValueRanks() && core.isCached(field.endValueRanks()));
}

struct RetrievalBatch::NumericArrays {
  static constexpr size_t maxWindows = 128;
  static constexpr uint32_t maxValues = 16 * 1024;
  static constexpr uint32_t blockSize = NumColumnFormat::BLOCK_SIZE;

  struct Interval {
    size_t first, last; // All destinations for this document in sorted input order.
    uint32_t docRank;
    uint64_t begin = 0, end = 0; // Global value ranks, set after endpoint validation.
  };

  struct Plan {
    ArrayNumericInput& input;
    SegmentCore& core;
    SegmentReadContext context; // Number-column corruption context.
    ReadPart values;
    ReadPart table;
    std::optional<MonotonicPoints> ends;
    std::pmr::vector<Interval> intervals;
    std::pmr::vector<uint32_t> endpointRanks;
    std::pmr::vector<int64_t> endpoints;
    std::pmr::vector<void*> destinations; // Unpublished inner arrays in input order.
    ReadView valueTable; // Live only while its stage is held.
    std::optional<ReadView> wholeValues; // Headroom bulk decode, when fully resident.

    static ReadPart valueDescriptors(SegmentCore& core, const DecodedFieldRecord& field, SegmentReadContext context) {
      auto slice = field.numberColumn()->index();
      uint64_t bytes = NumColumnFormat::descriptorBytes(field.numValues);
      if (bytes > slice.bytes || slice.location.offset() % alignof(NumBlockInfo)) {
        context.invalid("invalid numeric descriptor table");
      }
      return core.part(slice.subSlice(0, bytes), PartKind::COLUMN_INDEX);
    }

    Plan(ArrayNumericInput& input, std::pmr::memory_resource& memory)
        : input(input), core(input.reader.core()),
          context(segmentReadContext(core, input.field, input.field.numberColumn()->location.filenum())),
          values(core.part(input.field.numberColumn()->blocks(), PartKind::COLUMN)),
          table(valueDescriptors(core, input.field, context)),
          intervals(&memory), endpointRanks(&memory), endpoints(&memory), destinations(&memory) {
      const auto& field = input.field;
      if (field.docsWithField <= 0 || field.numValues < field.docsWithField) context.invalid("invalid array dimensions");
      if (field.endValueRanks()) {
        auto slice = field.endValueRanks();
        ends.emplace(slice, field.docsWithField, segmentReadContext(core, field, slice.location.filenum()));
      } else if (field.docsWithField != field.numValues) {
        context.invalid("missing end-value ranks for an array column");
      }
      auto collect = [&](size_t size, const auto& rankAt) {
        for (size_t at = 0; at < size; ++at) {
          uint32_t rank = rankAt(at);
          if (rank >= (uint32_t)field.docsWithField || (!intervals.empty() && rank < intervals.back().docRank)) {
            context.invalid("array document rank outside column or out of order");
          }
          if (!intervals.empty() && rank == intervals.back().docRank) intervals.back().last = at + 1;
          else intervals.push_back({at, at + 1, rank});
        }
        destinations.resize(size);
      };
      if (field.docsBitmap()) {
        collect(input.ranked.size(), [&](size_t i) { return input.ranked[i].rank; });
      } else {
        if (field.docsWithField != input.reader.maxDoc()) context.invalid("missing array docs bitmap");
        collect(input.rows.size(), [&](size_t i) { return (uint32_t)input.docs[input.rows[i]].docId(); });
      }
      if (ends) {
        ends->endpointRanks(intervals.size(), [&](size_t i) { return intervals[i].docRank; },
                           [&](uint32_t rank) { endpointRanks.push_back(rank); });
        endpoints.resize(endpointRanks.size());
      }
    }

    void validateIntervals(size_t& totalBytes) {
      if (ends) {
        MonotonicPoints::Check check(*ends, input.field.numValues);
        for (size_t i = 0; i < endpoints.size(); ++i) check.observe(endpointRanks[i], endpoints[i]);
        check.finish();
      }
      size_t current = 0;
      auto endpoint = [&](uint32_t rank) -> uint64_t {
        if (endpointRanks[current] != rank) ++current;
        assert(endpointRanks[current] == rank);
        return endpoints[current];
      };
      for (auto& interval : intervals) {
        auto rank = interval.docRank;
        interval.begin = !ends ? rank : rank ? endpoint(rank - 1) : 0;
        interval.end = !ends ? (uint64_t)rank + 1 : endpoint(rank);
        uint64_t n = interval.end - interval.begin;
        auto elementBytes = input.output.elementBytes;
        auto copies = interval.last - interval.first;
        if (n > (SIZE_MAX - totalBytes) / elementBytes / copies) throw std::bad_array_new_length();
        totalBytes += (size_t)n * elementBytes * copies;
      }
    }

    uint32_t row(size_t i) const { return input.field.docsBitmap() ? input.ranked[i].row : input.rows[i]; }

    NumBlockInfo descriptor(ReadView view, uint64_t offset) const {
      if (offset > view.size() || sizeof(NumBlockInfo) > view.size() - offset ||
          (uintptr_t)(view.data() + offset) % alignof(NumBlockInfo)) {
        context.invalid("invalid numeric descriptor view");
      }
      return loadUnaligned<NumBlockInfo>(view.data() + offset);
    }

    NumericPointBlock block(uint64_t base, const NumBlockInfo& info) const {
      auto total = (uint64_t)input.field.numValues;
      if (base >= total) context.invalid("numeric rank outside column");
      auto size = (uint32_t)std::min<uint64_t>(blockSize, total - base);
      return NumericPointBlock(info, size, values.whole().extent().length(), context);
    }

    void allocate() {
      for (const auto& interval : intervals) {
        for (size_t i = interval.first; i < interval.last; ++i) {
          destinations[i] = input.output.allocate(input.output.state.get(), (size_t)(interval.end - interval.begin));
        }
      }
    }

    void publish() const {
      for (const auto& interval : intervals) {
        for (size_t i = interval.first; i < interval.last; ++i) {
          input.output.publish(input.output.state.get(), row(i), destinations[i], (size_t)(interval.end - interval.begin));
        }
      }
    }
  };

  struct EndpointWindow {
    Plan& plan;
    NumBlockInfo descriptor;
    uint32_t index; // Endpoint block index, not a numeric value block.
    size_t first, end; // Indexes into plan.endpointRanks.
    LinearPack::Window extent; // Exact checked payload bytes and bit phase.

    NumericPointBlock block() const { return plan.ends->block(index, descriptor); }
    void narrow() {
      extent = block().window(plan.endpointRanks[first] % blockSize, plan.endpointRanks[end - 1] % blockSize + 1);
    }
    ReadRange range() const {
      return plan.core.part(plan.ends->payload(), PartKind::COLUMN_INDEX)
          .subrange(descriptor.payloadOffset() + extent.offset, extent.bytes);
    }
    void decode(ReadView bytes) const {
      NumericPointBlock::decode(descriptor, bytes, extent, [&](auto read) {
        for (size_t i = first; i < end; ++i) plan.endpoints[i] = read(plan.endpointRanks[i] % blockSize);
      });
    }
  };

  struct Window {
    Plan* plan;
    NumBlockInfo descriptor;
    uint64_t base, begin, end; // Block base and exact enclosing window in global ranks.
    size_t first; // First interval intersecting the window.
    LinearPack::Window extent; // Exact checked payload bytes and bit phase.

    NumericPointBlock block() const { return plan->block(base, descriptor); }
    void narrow() { extent = block().window((uint32_t)(begin - base), (uint32_t)(end - base)); }
    ReadRange range() const {
      return plan->values.subrange(descriptor.payloadOffset() + extent.offset, extent.bytes);
    }

    void copy(auto&& read) const {
      const auto& output = plan->input.output;
      for (size_t j = first; j < plan->intervals.size() && plan->intervals[j].begin < end; ++j) {
        const auto& interval = plan->intervals[j];
        for (uint64_t rank = std::max(begin, interval.begin); rank < std::min(end, interval.end); ++rank) {
          auto value = read(rank);
          for (size_t i = interval.first; i < interval.last; ++i) {
            output.write(output.state.get(), plan->destinations[i], (size_t)(rank - interval.begin), value);
          }
        }
      }
    }

    std::array<Window, 2> split() const {
      uint64_t mid = begin + (end - begin) / 2;
      auto left = *this;
      auto right = *this;
      for (size_t i = first; i < plan->intervals.size(); ++i) {
        const auto& interval = plan->intervals[i];
        if (interval.begin < mid) left.end = std::min(mid, interval.end);
        if (interval.end > mid) {
          right.begin = std::max(mid, interval.begin);
          right.first = i;
          break;
        }
      }
      assert(left.end > left.begin && right.end > right.begin);
      left.narrow();
      right.narrow();
      return {left, right};
    }
  };

  struct Cursor {
    size_t run = 0, interval = 0;
    uint64_t next = 0; // Zero at the start of a run, otherwise next selected rank.
  };

  RetrievalBatch& batch;
  bool limited;
  std::pmr::vector<Plan> plans;
  std::pmr::vector<EndpointWindow> endpoints;
  Cursor cursor;

  NumericArrays(RetrievalBatch& batch, std::span<ArrayNumericInput> runs)
      : batch(batch), limited(batch.req.hasReadPinLimit()), plans(&batch.scratch), endpoints(&batch.scratch) {
    plans.reserve(runs.size());
    for (auto& run : runs) {
      if (!run.field.docsBitmap() || !run.ranked.empty()) plans.emplace_back(run, batch.scratch);
    }
  }

  void observe(ReadRange range) const {
    Signal::emit("retrievalNumericView", &batch.req, &range);
  }

  // The consumer runs only after all slots settle. The scope and round die
  // before the caller splits a refused attempt.
  std::exception_ptr read(std::span<const ReadRange> ranges, auto&& consume) {
    batch.checkCancelled();
    auto temporary = batch.req.makeReadScope();
    auto& scope = limited ? batch.req.readScope : temporary;
    ReadScopeAccess pins(scope);
    Frontier frontier(scope, batch.scratch);
    std::pmr::vector<Frontier::Probe> reads(&batch.scratch);
    reads.reserve(ranges.size());
    for (const auto& range : ranges) reads.emplace_back(pins, frontier, range, !limited);
    if (auto refusal = batch.settle(frontier, nullptr, limited)) return refusal;
    consume([&](size_t i) {
      observe(ranges[i]);
      return reads[i].view(frontier);
    });
    return {};
  }

  void planEndpoints(Plan& plan, std::span<const uint32_t> ranks, size_t offset, auto&& descriptor) {
    plan.ends->walk(ranks, descriptor,
        [&](uint32_t index, const NumBlockInfo& info, LinearPack::Window extent, size_t first, size_t end) {
      endpoints.push_back({plan, info, index, first + offset, end + offset, extent});
    });
  }

  ReadRange endTable(const Plan& plan) {
    return plan.core.part(plan.ends->descriptors(), PartKind::COLUMN_INDEX).whole();
  }

  // Copy checked descriptors before releasing a finite round. Only settled
  // limit refusals can split the group, and a singleton preserves its error.
  void readDescriptors(Plan& plan, ReadPart table, std::span<const uint64_t> indexes,
                       std::span<NumBlockInfo> result) {
    std::pmr::vector<ReadRange> ranges(&batch.scratch);
    ranges.reserve(indexes.size());
    for (auto index : indexes) ranges.push_back(table.subrange(index * sizeof(NumBlockInfo), sizeof(NumBlockInfo)));
    auto error = read(ranges, [&](auto view) {
      for (size_t i = 0; i < indexes.size(); ++i) result[i] = plan.descriptor(view(i), 0);
    });
    if (!error) return;
    batch.checkCancelled();
    if (indexes.size() == 1) std::rethrow_exception(error);
    auto mid = indexes.size() / 2;
    readDescriptors(plan, table, indexes.first(mid), result.first(mid));
    readDescriptors(plan, table, indexes.subspan(mid), result.subspan(mid));
  }

  void endTables(std::span<Plan*> runs) {
    if (runs.empty()) return;
    std::pmr::vector<ReadRange> ranges(&batch.scratch);
    for (auto* plan : runs) ranges.push_back(endTable(*plan));
    auto error = read(ranges, [&](auto view) {
      for (size_t i = 0; i < runs.size(); ++i) {
        auto& plan = *runs[i];
        auto table = plan.ends->table(view(i));
        planEndpoints(plan, plan.endpointRanks, 0, [&](uint32_t index) -> const auto& { return table[index]; });
      }
    });
    if (!error) return;
    batch.checkCancelled();
    if (runs.size() > 1) {
      auto middle = runs.size() / 2;
      endTables(runs.first(middle));
      endTables(runs.subspan(middle));
      return;
    }
    auto& plan = *runs.front();
    auto table = endTable(plan);
    auto part = ReadPart(table.file(), table.extent().offset(), table.extent().length(), table.kind());
    auto ranks = std::span(plan.endpointRanks);
    for (size_t first = 0; first < ranks.size();) {
      std::array<uint64_t, maxWindows> indexes;
      std::array<NumBlockInfo, maxWindows> copied;
      size_t size = 0;
      size_t end = first;
      while (end < ranks.size() && size < indexes.size()) {
        uint32_t index = ranks[end] / blockSize;
        indexes[size++] = index;
        end = (size_t)screaming::gallopLowerBound((int64_t)end + 1, (int64_t)ranks.size(), (index + 1) * blockSize,
            [&](int64_t i) { return ranks[i]; });
      }
      readDescriptors(plan, part, std::span(indexes).first(size), std::span(copied).first(size));
      size_t at = 0;
      planEndpoints(plan, ranks.subspan(first, end - first), first, [&](uint32_t index) -> const NumBlockInfo& {
        assert(indexes[at] == index);
        return copied[at++];
      });
      first = end;
    }
  }

  void readEndpoints(std::span<const EndpointWindow> windows) {
    std::pmr::vector<ReadRange> ranges(&batch.scratch);
    for (const auto& window : windows) {
      auto range = window.range();
      if (range.extent().length()) ranges.push_back(range);
    }
    auto error = read(ranges, [&](auto view) { decodeEndpoints(windows, view); });
    if (!error) return;
    batch.checkCancelled();
    if (windows.size() > 1) {
      auto middle = windows.size() / 2;
      readEndpoints(windows.first(middle));
      readEndpoints(windows.subspan(middle));
    } else {
      auto left = windows.front();
      auto right = left;
      if (left.end - left.first == 1) std::rethrow_exception(error);
      left.end = right.first = left.first + (left.end - left.first) / 2;
      left.narrow();
      right.narrow();
      readEndpoints(std::span(&left, 1));
      readEndpoints(std::span(&right, 1));
    }
  }

  void decodeEndpoints(std::span<const EndpointWindow> windows, auto&& view) {
    size_t readIndex = 0;
    for (const auto& window : windows) {
      batch.checkCancelled();
      window.decode(window.extent.bytes ? view(readIndex++) : ReadView());
    }
  }

  void validateAndAllocate() {
    size_t totalBytes = 0;
    for (auto& plan : plans) plan.validateIntervals(totalBytes);
    batch.checkCancelled();
    for (auto& plan : plans) plan.allocate();
  }

  void probeWhole(Plan& plan, ReadScopeAccess& pins) {
    auto probe = [&](ReadPart part) -> std::optional<ReadView> {
      auto range = part.whole();
      if (!part.directlyMapped() && !pins.owner(range.file()).headroom()) return {};
      auto view = pins.tryPin(range);
      if (view) observe(range);
      return view;
    };
    auto values = probe(plan.values);
    if (!values) return;
    auto table = probe(plan.table);
    if (!table) return;
    if (plan.ends) {
      auto slice = plan.input.field.endValueRanks();
      auto sidecar = probe(plan.core.part(slice, PartKind::COLUMN_INDEX));
      if (!sidecar) return;
      auto context = segmentReadContext(plan.core, plan.input.field, slice.location.filenum());
      MonoReader ends(*sidecar, plan.input.field.docsWithField, context);
      for (size_t i = 0; i < plan.endpointRanks.size(); ++i) {
        plan.endpoints[i] = ends.checkedValueAt(plan.endpointRanks[i], context);
      }
    }
    plan.valueTable = *table;
    plan.wholeValues = *values;
  }

  // Enumerate a bounded candidate set from a copy of the interval cursor.
  // Planning the checked, merged windows can consume a prefix of this set.
  size_t candidateBlocks(const Plan& plan, Cursor at, uint32_t remaining, std::span<uint64_t> indexes) {
    size_t size = 0;
    while (remaining && at.interval < plan.intervals.size() && size < indexes.size()) {
      const auto& interval = plan.intervals[at.interval];
      uint64_t start = std::max(at.next, interval.begin);
      uint64_t index = start / blockSize;
      if (!size || indexes[size - 1] != index) indexes[size++] = index;
      uint64_t end = std::min(interval.end, (index + 1) * blockSize);
      remaining -= (uint32_t)std::min<uint64_t>(remaining, end - start);
      at.next = end;
      if (end == interval.end) ++at.interval;
    }
    return size;
  }

  // Advance interval pieces and resume at their next value after a block or tile cut.
  void tile(std::pmr::vector<Window>& windows) {
    uint32_t remaining = maxValues;
    std::array<uint64_t, maxWindows> indexes;
    std::array<NumBlockInfo, maxWindows> copied;
    size_t nextDescriptor = 0;
    size_t descriptorCount = 0;
    while (remaining && windows.size() < maxWindows && cursor.run < plans.size()) {
      batch.checkCancelled();
      auto& plan = plans[cursor.run];
      const auto& intervals = plan.intervals;
      auto& at = cursor.interval;
      if (at == intervals.size()) {
        cursor = {cursor.run + 1, 0, 0};
        descriptorCount = 0;
        continue;
      }
      uint64_t first = std::max(cursor.next, intervals[at].begin);
      uint64_t index = first / blockSize;
      uint64_t base = index * blockSize;
      NumBlockInfo info;
      if (!plan.valueTable.empty()) {
        info = plan.descriptor(plan.valueTable, index * sizeof(info));
      } else {
        if (!descriptorCount) {
          descriptorCount = candidateBlocks(plan, cursor, remaining, std::span(indexes).first(maxWindows - windows.size()));
          nextDescriptor = 0;
          readDescriptors(plan, plan.table, std::span(indexes).first(descriptorCount),
                          std::span(copied).first(descriptorCount));
        }
        while (indexes[nextDescriptor] < index) ++nextDescriptor;
        assert(nextDescriptor < descriptorCount && indexes[nextDescriptor] == index);
        info = copied[nextDescriptor];
      }
      auto block = plan.block(base, info);
      size_t firstInterval = at;
      auto consume = [&](uint64_t start) {
        uint64_t end = std::min({intervals[at].end, base + blockSize, start + remaining});
        remaining -= (uint32_t)(end - start);
        if (end == intervals[at].end) ++at;
        return (uint32_t)(end - base);
      };
      uint32_t end = consume(first);
      while (remaining && end < blockSize && at < intervals.size() && intervals[at].begin < base + blockSize) {
        uint32_t from = (uint32_t)(intervals[at].begin - base);
        if (!block.touches(end, from)) break;
        end = consume(intervals[at].begin);
      }
      windows.push_back({&plan, info, base, first, base + end, firstInterval,
                         block.window((uint32_t)(first - base), end)});
      cursor.next = base + end;
    }
  }

  void readValues(std::span<const Window> windows) {
    if (windows.empty()) return;
    std::pmr::vector<ReadRange> ranges(&batch.scratch);
    for (const auto& window : windows) {
      if (window.plan->wholeValues) continue;
      auto range = window.range();
      if (range.extent().length()) ranges.push_back(range);
    }
    auto error = read(ranges, [&](auto view) {
      size_t readIndex = 0;
      Plan* current = nullptr;
      std::optional<NumColumn> column;
      std::optional<NumColumn::Bulk> bulk;
      for (const auto& window : windows) {
        batch.checkCancelled();
        auto& plan = *window.plan;
        if (plan.wholeValues) {
          if (&plan != current) {
            column.emplace(plan.wholeValues->data(), plan.valueTable.data(), plan.input.field.numValues);
            bulk.emplace(*column);
            current = &plan;
          }
          window.copy([&](uint64_t rank) { return bulk->valueAt((int64_t)rank); });
        } else {
          auto extent = window.extent;
          auto bytes = extent.bytes ? view(readIndex++) : ReadView();
          NumericPointBlock::decode(window.descriptor, bytes, extent, [&](auto value) {
            window.copy([&](uint64_t rank) { return value((uint32_t)(rank - window.base)); });
          });
        }
      }
    });
    if (!error) return;
    batch.checkCancelled();
    if (windows.size() > 1) {
      auto middle = windows.size() / 2;
      readValues(windows.first(middle));
      readValues(windows.subspan(middle));
    } else {
      if (windows.front().end == windows.front().begin + 1) std::rethrow_exception(error);
      readValues(windows.front().split());
    }
  }

  void resolve() {
    if (plans.empty()) return;
    if (!limited) {
      ReadScopeAccess pins(batch.req.readScope);
      for (auto& plan : plans) {
        batch.checkCancelled();
        probeWhole(plan, pins);
      }
    }
    std::pmr::vector<Plan*> withEndpoints(&batch.scratch);
    for (auto& plan : plans) {
      if (plan.ends && !plan.wholeValues) withEndpoints.push_back(&plan);
    }
    endTables(withEndpoints);
    batch.checkCancelled();

    std::pmr::vector<Window> windows(&batch.scratch);
    windows.reserve(maxWindows);
    auto finishTiles = [&] {
      do {
        readValues(windows);
        windows.clear();
        tile(windows);
      } while (!windows.empty());
    };

    auto combined = [&]() -> std::exception_ptr {
      auto tables = batch.req.makeReadScope();
      auto& tableScope = limited ? batch.req.readScope : tables;
      ReadScopeAccess tablePins(tableScope);
      Frontier tableReads(tableScope, batch.scratch);
      std::pmr::vector<Frontier::Probe> tableProbes(&batch.scratch);
      for (auto& plan : plans) {
        if (!plan.wholeValues) tableProbes.emplace_back(tablePins, tableReads, plan.table.whole(), !limited);
      }

      {
        auto endpointScope = batch.req.makeReadScope();
        auto& scope = limited ? batch.req.readScope : endpointScope;
        ReadScopeAccess pins(scope);
        Frontier reads(scope, batch.scratch);
        std::pmr::vector<ReadRange> ranges(&batch.scratch);
        std::pmr::vector<Frontier::Probe> probes(&batch.scratch);
        for (const auto& window : endpoints) {
          auto range = window.range();
          if (!range.extent().length()) continue;
          ranges.push_back(range);
          probes.emplace_back(pins, reads, range, !limited);
        }
        if (auto refusal = batch.settle(reads, &tableReads, limited)) return refusal;
        decodeEndpoints(endpoints, [&](size_t i) {
          observe(ranges[i]);
          return probes[i].view(reads);
        });
      }

      size_t tableIndex = 0;
      for (auto& plan : plans) {
        if (plan.wholeValues) continue;
        observe(plan.table.whole());
        plan.valueTable = tableProbes[tableIndex++].view(tableReads);
      }
      validateAndAllocate();
      tile(windows);
      if (!limited) finishTiles();
      return {};
    };

    auto error = combined();
    for (auto& plan : plans) plan.valueTable = {};
    if (error) {
      batch.checkCancelled();
      readEndpoints(endpoints);
      validateAndAllocate();
      tile(windows);
    }
    if (limited) finishTiles();
    batch.checkCancelled();
    for (auto& plan : plans) plan.publish();
  }
};

void RetrievalBatch::resolveArrayNumeric(std::span<ArrayNumericInput> runs) try {
  if (!runs.empty()) NumericArrays(*this, runs).resolve();
} catch (...) { rethrowStorageReadError(); }

} // namespace luxir
