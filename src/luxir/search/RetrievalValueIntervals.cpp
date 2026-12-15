// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalFrontier.h"
#include "RetrievalValueIntervals.h"

#include "SearchRequest.h"
#include "luxir/util/Signal.h"

namespace luxir {

RetrievalBatch::ValueIntervals::ValueIntervals(IntervalInput& input, SegmentReadContext context, EndProgress& progress)
    : selection(input), core(input.reader.core()), context(context), intervals(input.intervals),
      endpointRanks(std::move(progress.ranks)), endpoints(std::move(progress.raw)) {
  auto sidecar = input.field.endValueRanks();
  if (!sidecar || intervals.empty() || input.intervalsReady || endpointRanks.empty() ||
      endpointRanks.size() != endpoints.size() || progress.next > endpointRanks.size()) {
    context.invalid("invalid suspended end-value ranks");
  }
  ends.emplace(sidecar, input.field.docsWithField, segmentReadContext(core, input.field, sidecar.location.filenum()));
}

RetrievalBatch::ValueIntervals::LocalRead::Ordinary::Ordinary(SearchRequest& req)
    : scope(req.makeReadScope()), pins(scope) {}

RetrievalBatch::ValueIntervals::LocalRead::LocalRead(RetrievalBatch& batch)
    : batch(batch), requestPins(batch.req.readScope) {}

void RetrievalBatch::ValueIntervals::LocalRead::switchFile(InputFile& file) {
  if (loanFile == &file) return;
  loan.reset();
  loanFile = &file;
}

void RetrievalBatch::ValueIntervals::LocalRead::select(InputFile& file) {
  switchFile(file);
  if (!loan) loan.emplace(requestPins, file, 2);
}

bool RetrievalBatch::ValueIntervals::LocalRead::usesWhole(const ReadPart& part) {
  return part.directlyMapped() || requestPins.owner(part.whole().file()).headroom();
}

std::optional<ReadView> RetrievalBatch::ValueIntervals::LocalRead::probeWhole(const ReadPart& part) {
  auto range = part.whole();
  auto view = requestPins.tryPin(range);
  if (view) Signal::emit("retrievalNumericView", &batch.req, &range);
  return view;
}

const char* RetrievalBatch::ValueIntervals::LocalRead::pin(ReadRange range, std::optional<Ordinary>& fallback) {
  if (!fallback) fallback.emplace(batch.req);
  auto view = fallback->pins.tryPin(range);
  return view ? view->data() : nullptr;
}

std::optional<ReadView> RetrievalBatch::ValueIntervals::LocalRead::bindTable(const ReadPart& part,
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

std::optional<ReadView> RetrievalBatch::ValueIntervals::LocalRead::bindScratch(const ReadPart& part, uint64_t start,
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

bool RetrievalBatch::ValueIntervals::LocalRead::readWholeEnds(ValueIntervals& plan) {
  size_t next = 0;
  return readEndsImpl<false>(plan, EndMode::Whole, next);
}

bool RetrievalBatch::ValueIntervals::LocalRead::readEnds(ValueIntervals& plan, EndMode mode, size_t& next) {
  return readEndsImpl<true>(plan, mode, next);
}

template<bool Resume>
bool RetrievalBatch::ValueIntervals::LocalRead::readEndsImpl(ValueIntervals& plan, EndMode mode, size_t& next) {
  const auto& ends = *plan.ends;
  auto sidecar = plan.core.part(plan.selection.field.endValueRanks(), PartKind::COLUMN_INDEX);
  auto slice = ends.descriptors();
  auto table = plan.core.part(slice, PartKind::COLUMN_INDEX);
  auto payload = plan.core.part(ends.payload(), PartKind::COLUMN_INDEX);
  auto ranks = std::span(plan.endpointRanks);
  auto decode = [&](size_t start, size_t past, auto&& descriptor, auto&& read) {
    return ends.walk(ranks.subspan(start, past - start), descriptor,
        [&](uint32_t, const NumBlockInfo& info, LinearPack::Window window, size_t first, size_t end) {
      batch.checkCancelled();
      auto bytes = read(info.payloadOffset() + window.offset, window.bytes);
      if (!bytes) return false;
      NumericPointBlock::decode(info, *bytes, window, [&](auto select) {
        for (size_t i = start + first; i < start + end; ++i) plan.endpoints[i] = select(ranks[i] % plan.blockSize);
      });
      if constexpr (Resume) next = start + end;
      return true;
    });
  };
  auto decodeTable = [&](ReadView directory, auto&& read) {
    auto descriptors = ends.table(directory);
    return decode(next, ranks.size(), [&](uint32_t i) -> const NumBlockInfo& { return descriptors[i]; }, read);
  };
  if constexpr (!Resume) {
    switchFile(sidecar.whole().file());
    if (mode == EndMode::Whole && usesWhole(sidecar)) {
      auto bytes = probeWhole(sidecar);
      if (!bytes) return false;
      return decodeTable(bytes->subspan(ends.payload().bytes), [&](uint64_t start, size_t length) {
        return std::optional(bytes->subspan(start, length));
      });
    }
  }

  std::optional<Ordinary> fallback;
  select(table.whole().file());
  if (mode == EndMode::Selected) {
    for (size_t first = next; first < ranks.size();) {
      auto block = plan.selectedEndBlock(first);
      fallback.reset();
      auto view = bindScratch(table, ends.descriptorOffset(block.index), sizeof(NumBlockInfo), fallback);
      if (!view) return false;
      auto info = plan.descriptor(*view, 0);
      if (!decode(first, block.past, [&](uint32_t) -> const NumBlockInfo& { return info; },
                  [&](uint64_t start, size_t length) {
        fallback.reset();
        return bindScratch(payload, start, length, fallback);
      })) return false;
      first = block.past;
    }
    if (loan) loan->reset();
    return true;
  }
  auto directory = bindTable(table, fallback);
  if (!directory) return false;
  std::optional<Ordinary> scratch;
  bool hit = decodeTable(*directory, [&](uint64_t start, size_t length) {
    if constexpr (Resume) {
      scratch.reset();
      return bindScratch(payload, start, length, scratch);
    } else {
      return bindScratch(payload, start, length, fallback);
    }
  });
  if (loan) loan->reset();
  return hit;
}

std::pair<uint64_t, RetrievalBatch::ValueIntervals::Cursor> RetrievalBatch::ValueIntervals::Cursor::split(
    std::span<const ValueInterval> intervals, uint64_t end) const {
  auto start = begin(intervals);
  assert(end > start && end - start > 1);
  auto mid = start + (end - start) / 2;
  auto right = (uint64_t)screaming::gallopLowerBound((int64_t)interval, (int64_t)intervals.size(), mid + 1,
      [&](int64_t at) { return intervals[at].end; });
  assert(right < intervals.size());
  uint64_t leftEnd = intervals[right].begin < mid ? mid : intervals[right - 1].end;
  uint64_t rightStart = std::max(mid, intervals[right].begin);
  assert(leftEnd > start && rightStart < end);
  return {leftEnd, Cursor{right, rightStart}};
}

void RetrievalBatch::ValueIntervals::observe(RetrievalBatch& batch, ReadRange range) {
  Signal::emit("retrievalNumericView", &batch.req, &range);
}

RetrievalBatch::ValueIntervals::EndBlock RetrievalBatch::ValueIntervals::selectedEndBlock(size_t first) const {
  uint32_t index = endpointRanks[first] / blockSize;
  auto past = (size_t)screaming::gallopLowerBound((int64_t)first + 1, (int64_t)endpointRanks.size(),
      (uint64_t)(index + 1) * blockSize, [&](int64_t i) { return endpointRanks[i]; });
  return {index, first, past};
}

RetrievalBatch::ValueIntervals::EndRead RetrievalBatch::ValueIntervals::wholeEndRead(size_t first) {
  return {*this, endTable(), EndMode::Whole, 0, first, endpointRanks.size()};
}

void RetrievalBatch::ValueIntervals::EndRead::consume(ReadView view, std::pmr::vector<EndpointWindow>& windows) const {
  auto ranks = std::span(plan.endpointRanks).subspan(first, past - first);
  if (mode == EndMode::Whole) {
    auto table = plan.ends->table(view);
    plan.planEndpoints(ranks, first, [&](uint32_t index) -> const auto& { return table[index]; }, windows);
  } else {
    plan.planEndpoints(ranks, first, [&](uint32_t index) {
      return plan.descriptor(view, (uint64_t)(index - firstBlock) * sizeof(NumBlockInfo));
    }, windows);
  }
}

void RetrievalBatch::ValueIntervals::planEndTables(std::span<const EndSelection> selections,
                                                   std::pmr::vector<EndRead>& reads) {
  for (const auto& selection : selections) {
    auto& plan = selection.plan;
    auto count = plan.endpointRanks.size();
    if (selection.first == count) continue;
    if (selection.mode == EndMode::Whole) {
      reads.push_back(plan.wholeEndRead(selection.first));
      continue;
    }
    auto table = plan.core.part(plan.ends->descriptors(), PartKind::COLUMN_INDEX);
    for (auto first = selection.first; first < count;) {
      auto block = plan.selectedEndBlock(first);
      auto last = block;
      while (last.past < count) {
        auto next = plan.selectedEndBlock(last.past);
        if (next.index != last.index + 1) break;
        last = next;
      }
      auto start = plan.ends->descriptorOffset(block.index);
      auto bytes = (uint64_t)(last.index - block.index + 1) * sizeof(NumBlockInfo);
      reads.push_back({plan, table.subrange(start, bytes), EndMode::Selected, block.index, first, last.past});
      first = last.past;
    }
  }
}

// Copy checked descriptors before releasing the attempt that owns the views.
void RetrievalBatch::ValueIntervals::readDescriptors(RetrievalBatch& batch, bool limited,
    const ValueIntervals& plan, ReadPart table, std::span<const uint64_t> indexes, std::span<NumBlockInfo> result) {
  std::pmr::vector<ReadRange> ranges(&batch.scratch);
  ranges.reserve(indexes.size());
  for (auto index : indexes) ranges.push_back(table.subrange(index * sizeof(NumBlockInfo), sizeof(NumBlockInfo)));
  auto error = readRanges(batch, limited, ranges, [&](auto view) {
    for (size_t i = 0; i < indexes.size(); ++i) result[i] = plan.descriptor(view(i), 0);
  });
  if (!error) return;
  batch.checkCancelled();
  if (indexes.size() == 1) std::rethrow_exception(error);
  auto mid = indexes.size() / 2;
  readDescriptors(batch, limited, plan, table, indexes.first(mid), result.first(mid));
  readDescriptors(batch, limited, plan, table, indexes.subspan(mid), result.subspan(mid));
}

void RetrievalBatch::ValueIntervals::readWholeEndTables(RetrievalBatch& batch, bool limited,
    std::span<ValueIntervals*> runs, std::pmr::vector<EndpointWindow>& windows) {
  if (runs.empty()) return;
  std::pmr::vector<ReadRange> ranges(&batch.scratch);
  for (auto* plan : runs) ranges.push_back(plan->endTable());
  auto error = readRanges(batch, limited, ranges, [&](auto view) {
    for (size_t i = 0; i < runs.size(); ++i) {
      runs[i]->wholeEndRead(0).consume(view(i), windows);
    }
  });
  if (!error) return;
  batch.checkCancelled();
  if (runs.size() > 1) {
    auto middle = runs.size() / 2;
    readWholeEndTables(batch, limited, runs.first(middle), windows);
    readWholeEndTables(batch, limited, runs.subspan(middle), windows);
    return;
  }
  auto& plan = *runs.front();
  auto part = plan.core.part(plan.ends->descriptors(), PartKind::COLUMN_INDEX);
  auto ranks = std::span(plan.endpointRanks);
  for (size_t first = 0; first < ranks.size();) {
    std::array<uint64_t, maxWindows> indexes;
    std::array<NumBlockInfo, maxWindows> copied;
    size_t size = 0;
    size_t end = first;
    while (end < ranks.size() && size < indexes.size()) {
      auto block = plan.selectedEndBlock(end);
      indexes[size++] = block.index;
      end = block.past;
    }
    readDescriptors(batch, limited, plan, part, std::span(indexes).first(size), std::span(copied).first(size));
    size_t at = 0;
    plan.planEndpoints(ranks.subspan(first, end - first), first, [&](uint32_t index) -> const NumBlockInfo& {
      assert(indexes[at] == index);
      return copied[at++];
    }, windows);
    first = end;
  }
}

void RetrievalBatch::ValueIntervals::prepareEndpointPayloads(std::span<const EndpointWindow> windows,
    ReadScopeAccess& pins, Frontier& reads, bool probe, std::pmr::vector<ReadRange>& ranges,
    std::pmr::vector<Frontier::Probe>& probes) {
  for (const auto& window : windows) {
    auto range = window.range();
    if (!range.extent().length()) continue;
    ranges.push_back(range);
    probes.emplace_back(pins, reads, range, probe);
  }
}

void RetrievalBatch::ValueIntervals::readEndpoints(RetrievalBatch& batch, bool limited,
    std::span<const EndpointWindow> windows) {
  std::pmr::vector<ReadRange> ranges(&batch.scratch);
  for (const auto& window : windows) {
    auto range = window.range();
    if (range.extent().length()) ranges.push_back(range);
  }
  auto error = readRanges(batch, limited, ranges, [&](auto view) { decodeEndpoints(batch, windows, view); });
  if (!error) return;
  batch.checkCancelled();
  if (windows.size() > 1) {
    auto middle = windows.size() / 2;
    readEndpoints(batch, limited, windows.first(middle));
    readEndpoints(batch, limited, windows.subspan(middle));
  } else {
    auto left = windows.front();
    auto right = left;
    if (left.end - left.first == 1) std::rethrow_exception(error);
    left.end = right.first = left.first + (left.end - left.first) / 2;
    left.narrow();
    right.narrow();
    readEndpoints(batch, limited, std::span(&left, 1));
    readEndpoints(batch, limited, std::span(&right, 1));
  }
}

} // namespace luxir
