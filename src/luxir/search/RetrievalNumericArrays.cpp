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
  if (!number || !FieldType::isNumericColumn(field.type)) return false;
  auto& core = reader.core();
  return core.isCached(number->index()) || (field.docsBitmap() && core.isCached(field.docsBitmap())) ||
      (field.endValueRanks() && core.isCached(field.endValueRanks()));
}

RetrievalBatch::NumericArrayPlan::Window RetrievalBatch::NumericArrayPlan::nextWindow(
    Cursor& cursor, uint32_t& remaining, const NumBlockInfo& info) {
  auto& at = cursor.interval;
  size_t firstInterval = at;
  uint64_t first = std::max(cursor.next, intervals[at].begin);
  uint64_t base = NumericPointBlock::blockBase(first);
  auto locator = block(base, info);
  auto consume = [&](uint64_t start) {
    uint64_t end = std::min({intervals[at].end, base + blockSize, start + remaining});
    remaining -= (uint32_t)(end - start);
    if (end == intervals[at].end) ++at;
    return (uint32_t)(end - base);
  };
  uint32_t end = consume(first);
  while (remaining && end < blockSize && at < intervals.size() && intervals[at].begin < base + blockSize) {
    auto start = intervals[at].begin;
    if (!locator.touches(end, (uint32_t)(start - base))) break;
    end = consume(start);
  }
  cursor.next = base + end;
  return {this, info, base, first, cursor.next, firstInterval, locator.window((uint32_t)(first - base), end)};
}

RetrievalBatch::NumericArrayLocal::Ordinary::Ordinary(SearchRequest& req)
    : scope(req.makeReadScope()), pins(scope) {}

RetrievalBatch::NumericArrayLocal::NumericArrayLocal(RetrievalBatch& batch, ArrayNumericInput& input)
    : batch(batch), input(input), cancellation(batch.req.waitCancellation), requestPins(batch.req.readScope) {}

void RetrievalBatch::NumericArrayLocal::switchFile(InputFile& file) {
  if (loanFile == &file) return;
  loan.reset();
  loanFile = &file;
}

void RetrievalBatch::NumericArrayLocal::select(InputFile& file) {
  switchFile(file);
  if (!loan) loan.emplace(requestPins, file, 2);
}

bool RetrievalBatch::NumericArrayLocal::usesWhole(const ReadPart& part) {
  return part.directlyMapped() || requestPins.owner(part.whole().file()).headroom();
}

std::optional<ReadView> RetrievalBatch::NumericArrayLocal::probeWhole(const ReadPart& part) {
  auto range = part.whole();
  auto view = requestPins.tryPin(range);
  if (view) Signal::emit("retrievalNumericView", &batch.req, &range);
  return view;
}

const char* RetrievalBatch::NumericArrayLocal::pin(ReadRange range, std::optional<Ordinary>& fallback) {
  if (!fallback) fallback.emplace(batch.req);
  auto view = fallback->pins.tryPin(range);
  return view ? view->data() : nullptr;
}

std::optional<ReadView> RetrievalBatch::NumericArrayLocal::bindTable(const ReadPart& part,
                                                                    std::optional<Ordinary>& fallback) {
  auto range = part.whole();
  auto bytes = range.extent().length();
  assert(loan && bytes);
  auto* data = *loan && ReadScopeAccess::ItemRead::fitsSlot(range)
      ? loan->tryBindCurrent(part, 0, bytes) : pin(range, fallback);
  if (!data) return {};
  Signal::emit("retrievalNumericView", &batch.req, &range);
  return ReadView(data, bytes);
}

std::optional<ReadView> RetrievalBatch::NumericArrayLocal::bindScratch(const ReadPart& part, uint64_t start,
    uint64_t bytes, std::optional<Ordinary>& fallback) {
  if (!bytes) return ReadView();
  assert(loan);
  auto* data = loan->tryBindScratch(part, start, bytes, [&] { return pin(part.subrange(start, bytes), fallback); });
  if (!data) return {};
  if (Signal::observed()) {
    auto range = part.subrange(start, bytes);
    Signal::emit("retrievalNumericView", &batch.req, &range);
  }
  return ReadView(data, bytes);
}

bool RetrievalBatch::NumericArrayLocal::readEnds() {
  const auto& ends = *plan->ends;
  auto sidecar = plan->core.part(input.field.endValueRanks(), PartKind::COLUMN_INDEX);
  auto slice = ends.descriptors();
  auto table = plan->core.part(slice, PartKind::COLUMN_INDEX);
  auto payload = plan->core.part(ends.payload(), PartKind::COLUMN_INDEX);
  auto decode = [&](ReadView directory, auto&& read) {
    auto descriptors = ends.table(directory);
    return ends.walk(plan->endpointRanks, [&](uint32_t i) -> const NumBlockInfo& { return descriptors[i]; },
        [&](uint32_t, const NumBlockInfo& info, LinearPack::Window window, size_t first, size_t end) {
      batch.checkCancelled();
      auto bytes = read(info.payloadOffset() + window.offset, window.bytes);
      if (!bytes) return false;
      NumericPointBlock::decode(info, *bytes, window, [&](auto select) {
        for (size_t i = first; i < end; ++i) plan->endpoints[i] = select(plan->endpointRanks[i] % plan->blockSize);
      });
      return true;
    });
  };

  switchFile(sidecar.whole().file());
  if (usesWhole(sidecar)) {
    auto bytes = probeWhole(sidecar);
    if (!bytes) return false;
    auto offset = ends.payload().bytes;
    return decode(bytes->subspan(offset), [&](uint64_t start, size_t length) {
      return std::optional(bytes->subspan(start, length));
    });
  }

  std::optional<Ordinary> fallback;
  select(table.whole().file());
  auto directory = bindTable(table, fallback);
  if (!directory) return false;
  bool hit = decode(*directory, [&](uint64_t start, size_t length) { return bindScratch(payload, start, length, fallback); });
  if (loan) loan->reset();
  return hit;
}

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
    SparseNumericInput presence{input.reader, input.field, input.rows, input.docs, input.ranked};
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
  if (plan->ends && !readEnds()) {
    input.intervals.clear();
    return false;
  }
  size_t bytes = 0;
  plan->validateIntervals(bytes);
  batch.checkCancelled();
  auto table = plan->table.whole();
  select(table.file());
  auto view = bindTable(plan->table, ordinary);
  if (!view) return false;
  plan->valueTable = *view;
  return true;
}

struct RetrievalBatch::NumericArrays {
  static constexpr size_t maxWindows = 128;
  static constexpr uint32_t maxValues = 16 * 1024;
  static constexpr uint32_t blockSize = NumColumnFormat::BLOCK_SIZE;

  using Plan = NumericArrayPlan;
  using Window = Plan::Window;
  using Cursor = Plan::Cursor;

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
      return true;
    });
  }

  ReadRange endTable(const Plan& plan) {
    return plan.endTable();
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
    for (auto& plan : plans) plan.allocate(ErasedWriter{plan.input.output});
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
    while (remaining && windows.size() < maxWindows && run < plans.size()) {
      batch.checkCancelled();
      auto& plan = plans[run];
      const auto& intervals = plan.intervals;
      auto& at = cursor.interval;
      if (at == intervals.size()) {
        ++run;
        cursor = run == plans.size() ? Cursor() : Cursor{plans[run].input.filledInterval, plans[run].input.filledThrough};
        descriptorCount = 0;
        continue;
      }
      uint64_t first = std::max(cursor.next, intervals[at].begin);
      uint64_t index = first / blockSize;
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
    auto error = read(ranges, [&](auto view) {
      size_t readIndex = 0;
      for (const auto& window : windows) {
        batch.checkCancelled();
        auto bytes = window.extent.bytes ? view(readIndex++) : ReadView();
        window.copy(bytes, ErasedWriter{window.plan->input.output}, [&] { batch.checkCancelled(); });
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
    cursor = {plans.front().input.filledInterval, plans.front().input.filledThrough};
    std::pmr::vector<Plan*> withEndpoints(&batch.scratch);
    for (auto& plan : plans) {
      if (plan.ends && !plan.endpointsReady()) withEndpoints.push_back(&plan);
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
        tableProbes.emplace_back(tablePins, tableReads, plan.table.whole(), !limited);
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
    for (auto& plan : plans) plan.publish(ErasedWriter{plan.input.output});
  }
};

void RetrievalBatch::resolveArrayNumeric(std::span<ArrayNumericInput> runs) try {
  if (!runs.empty()) NumericArrays(*this, runs).resolve();
} catch (...) { rethrowStorageReadError(); }

} // namespace luxir
