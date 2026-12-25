// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalFrontier.h"
#include "RetrievalNumericArrayPlan.h"

#include "Collector.h"
#include "SearchRequest.h"
#include "luxir/util/Signal.h"

namespace luxir {

bool RetrievalBatch::cachedNumericArrays(PostingsReader& reader, const DecodedFieldRecord& field) {
  const auto* number = field.numberColumn();
  if (!number || !FieldType::isInt64Column(field.type)) return false;
  auto& core = reader.core();
  return core.isCached(number->index()) || (field.docsBitmap() && core.isCached(field.docsBitmap())) ||
      (field.endValueRanks() && core.isCached(field.endValueRanks()));
}

RetrievalBatch::NumericArrayPlan::Window RetrievalBatch::NumericArrayPlan::nextWindow(
    Cursor& cursor, uint32_t& remaining, const NumBlockInfo& info) {
  uint64_t firstInterval = cursor.interval;
  uint64_t first = cursor.begin(intervals);
  uint64_t base = NumericPointBlock::blockBase(first);
  auto locator = block(base, info);
  auto end = (uint32_t)(cursor.takeTouching(intervals, base + blockSize, remaining, [&](uint64_t end, uint64_t start) {
    return locator.touches((uint32_t)(end - base), (uint32_t)(start - base));
  }) - base);
  return {this, info, base, first, cursor.next, firstInterval, locator.window((uint32_t)(first - base), end)};
}

RetrievalBatch::NumericArrayLocal::NumericArrayLocal(RetrievalBatch& batch, ArrayNumericInput& input)
    : LocalRead(batch), input(input), control(batch.req.control) {}

std::optional<bool> RetrievalBatch::NumericArrayLocal::prepareWhole(const ReadPart* bitmap) {
  auto& core = input.reader.core();
  const auto& number = *input.field.numberColumn();
  auto index = core.part(number.index(), PartKind::COLUMN_INDEX);
  auto endpointSlice = input.field.endValueRanks();
  auto eligible = [&](const ReadPart& part) {
    return bitmap ? requestPins.canProbeWhole(part) : usesWhole(part);
  };
  if (!eligible(index) || (endpointSlice && !eligible(core.part(endpointSlice, PartKind::COLUMN_INDEX)))) return {};
  auto descriptors = probeWhole(index);
  if (!descriptors) return false;
  auto values = probeWhole(core.part(number.blocks(), PartKind::COLUMN));
  if (!values) return false;
  ReadView ends;
  if (endpointSlice) {
    auto sidecar = probeWhole(core.part(endpointSlice, PartKind::COLUMN_INDEX));
    if (!sidecar) return false;
    ends = *sidecar;
  }
  // A numeric hole goes straight to exact demand, which will resolve presence.
  ReadView presence;
  if (bitmap) {
    auto view = probeWhole(*bitmap);
    if (!view) return false;
    presence = *view;
  }
  whole = Whole{ends, *descriptors, *values, presence};
  return true;
}

bool RetrievalBatch::NumericArrayLocal::prepare() {
  if (batch.req.hasReadPinLimit()) return false;
  auto& core = input.reader.core();
  if (input.field.docsBitmap()) {
    auto bitmap = core.part(input.field.docsBitmap(), PartKind::DOCS_BITMAP);
    PresenceInput presence{input.reader, input.field, input.rows, input.docs, input.ranked};
    size_t pending = input.rows.size();
    if (usesWhole(bitmap)) {
      if (auto result = prepareWhole(&bitmap)) return *result;
      if (!batch.readSparsePresenceWhole(requestPins, bitmap, presence)) return false;
    } else {
      select(bitmap.whole().file());
      pending = batch.readSparsePresenceLocal(bitmap, *loan, presence);
      loan->reset();
    }
    batch.checkCancelled();
    input.rows = input.rows.subspan(pending);
    if (!input.rows.empty()) return false;
    if (input.ranked.empty()) return true;
  } else if (auto result = prepareWhole()) {
    return *result;
  }

  plan.emplace(input, batch.scratch);
  if (plan->ends && !readWholeEnds(*plan)) {
    input.intervals.clear();
    return false;
  }
  size_t bytes = 0;
  plan->validateLengths(bytes);
  batch.checkCancelled();
  auto table = plan->table.whole();
  select(table.file());
  auto view = bindTable(plan->table, ordinary);
  if (!view) return false;
  plan->valueTable = *view;
  return true;
}

struct RetrievalBatch::NumericArrays {
  static constexpr size_t maxWindows = ValueIntervals::maxWindows;
  static constexpr uint32_t maxValues = 16 * 1024;
  static constexpr uint32_t blockSize = NumColumnFormat::BLOCK_SIZE;

  using Plan = NumericArrayPlan;
  using Window = Plan::Window;
  using Cursor = Plan::Cursor;

  using EndpointWindow = ValueIntervals::EndpointWindow;

  RetrievalBatch& batch;
  bool limited;
  std::pmr::vector<Plan> plans;
  std::pmr::vector<EndpointWindow> endpoints;
  size_t run = 0; // Current plan in the batch.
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

  void validateAndAllocate() {
    size_t totalBytes = 0;
    for (auto& plan : plans) plan.validateLengths(totalBytes);
    batch.checkCancelled();
    for (auto& plan : plans) plan.allocate(ErasedWriter{plan.numericInput().output});
  }

  // Enumerate a bounded candidate set from a copy of the interval cursor.
  // Planning the checked, merged windows can consume a prefix of this set.
  size_t candidateBlocks(const Plan& plan, Cursor at, uint32_t remaining, std::span<uint64_t> indexes) {
    size_t size = 0;
    while (remaining && at.interval < plan.intervals.size() && size < indexes.size()) {
      uint64_t start = at.begin(plan.intervals);
      uint64_t index = start / blockSize;
      if (!size || indexes[size - 1] != index) indexes[size++] = index;
      at.take(plan.intervals, (index + 1) * blockSize, remaining);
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
    while (remaining && windows.size() < maxWindows && run < plans.size()) {
      batch.checkCancelled();
      auto& plan = plans[run];
      const auto& intervals = plan.intervals;
      auto& at = cursor.interval;
      if (at == intervals.size()) {
        ++run;
        cursor = run == plans.size() ? Cursor() : Cursor{plans[run].selection.filledInterval, plans[run].selection.filledThrough};
        descriptorCount = 0;
        continue;
      }
      uint64_t first = cursor.begin(intervals);
      uint64_t index = first / blockSize;
      NumBlockInfo info;
      if (!plan.valueTable.empty()) {
        info = plan.descriptor(plan.valueTable, index * sizeof(info));
      } else {
        if (!descriptorCount) {
          descriptorCount = candidateBlocks(plan, cursor, remaining, std::span(indexes).first(maxWindows - windows.size()));
          nextDescriptor = 0;
          ValueIntervals::readDescriptors(batch, limited, plan, plan.table, std::span(indexes).first(descriptorCount),
                          std::span(copied).first(descriptorCount));
        }
        while (indexes[nextDescriptor] < index) ++nextDescriptor;
        assert(nextDescriptor < descriptorCount && indexes[nextDescriptor] == index);
        info = copied[nextDescriptor];
      }
      windows.push_back(plan.nextWindow(cursor, remaining, info));
    }
  }

  void readValues(std::span<const Window> windows) {
    if (windows.empty()) return;
    std::pmr::vector<ReadRange> ranges(&batch.scratch);
    for (const auto& window : windows) {
      auto range = window.range();
      if (range.extent().length()) ranges.push_back(range);
    }
    auto error = ValueIntervals::readRanges(batch, limited, ranges, [&](auto view) {
      size_t readIndex = 0;
      for (const auto& window : windows) {
        batch.checkCancelled();
        auto bytes = window.extent.bytes ? view(readIndex++) : ReadView();
        window.copy(bytes, ErasedWriter{window.plan->numericInput().output}, [&] { batch.checkCancelled(); });
      }
    });
    if (!error) return;
    batch.checkCancelled();
    if (windows.size() > 1) {
      auto middle = windows.size() / 2;
      readValues(windows.first(middle));
      readValues(windows.subspan(middle));
    } else {
      const auto& refused = windows.front();
      if (refused.end == refused.begin + 1) std::rethrow_exception(error);
      auto halves = refused.split();
      // A half that keeps the refused window's bytes would be refused as it was.
      for (const auto& half : halves) {
        if (!refused.block().narrows(half.extent, refused.extent)) std::rethrow_exception(error);
      }
      readValues(halves);
    }
  }

  struct ErasedWriter {
    const ArrayOutput& output;

    void* allocate(size_t n) const { return output.allocate(output.state.get(), n); }
    void write(void* data, size_t offset, std::span<const int64_t> values) const {
      output.write(output.state.get(), data, offset, values);
    }
    void publish(uint32_t row, const void* data, size_t n) const { output.publish(output.state.get(), row, data, n); }
  };

  void resolve() {
    if (plans.empty()) return;
    cursor = {plans.front().selection.filledInterval, plans.front().selection.filledThrough};
    std::pmr::vector<ValueIntervals*> withEndpoints(&batch.scratch);
    for (auto& plan : plans) {
      if (plan.ends && !plan.endpointsReady()) withEndpoints.push_back(&plan);
    }
    ValueIntervals::readWholeEndTables(batch, limited, withEndpoints, endpoints);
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
        tableProbes.emplace_back(tablePins, tableReads, plan.table.whole(), !limited);
      }

      {
        auto endpointScope = batch.req.makeReadScope();
        auto& scope = limited ? batch.req.readScope : endpointScope;
        ReadScopeAccess pins(scope);
        Frontier reads(scope, batch.scratch);
        std::pmr::vector<ReadRange> ranges(&batch.scratch);
        std::pmr::vector<Frontier::Probe> probes(&batch.scratch);
        ValueIntervals::prepareEndpointPayloads(endpoints, pins, reads, !limited, ranges, probes);
        if (auto refusal = batch.settle(reads, &tableReads, limited)) return refusal;
        ValueIntervals::decodeEndpoints(batch, endpoints, [&](size_t i) {
          observe(ranges[i]);
          return probes[i].view(reads);
        });
      }

      size_t tableIndex = 0;
      for (auto& plan : plans) {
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
      ValueIntervals::readEndpoints(batch, limited, endpoints);
      validateAndAllocate();
      tile(windows);
    }
    if (limited) finishTiles();
    batch.checkCancelled();
    for (auto& plan : plans) plan.publish(ErasedWriter{plan.numericInput().output});
  }
};

void RetrievalBatch::resolveArrayNumeric(std::span<ArrayNumericInput> runs) try {
  if (!runs.empty()) NumericArrays(*this, runs).resolve();
} catch (...) { rethrowStorageReadError(); }

} // namespace luxir
