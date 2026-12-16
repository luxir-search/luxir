// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalDirectArrays.h"

#include "luxir/api/build.h"
#include "luxir/reader/OrdinalReadObserver.h"

namespace luxir {


RetrievalBatch::DirectArrayRun::DirectArrayRun(PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const uint32_t> rows, std::span<const segdoc> docs, OrdinalOutput output, std::pmr::memory_resource& memory)
    : input{reader, field, rows, docs, RankedRows(&memory), std::pmr::vector<ValueInterval>(&memory)},
      output(output), points(field, reader.core(), reader.maxDoc()), ownedRows(&memory), destinations(&memory) {}

void RetrievalBatch::DirectArrayRun::openPlan(RetrievalBatch& batch) {
  auto sidecar = input.field.endValueRanks();
  auto context = segmentReadContext(input.reader.core(), input.field, sidecar.location.filenum());
  if (progress) plan.emplace(input, context, *progress);
  else plan.emplace(input, batch.scratch, context, [&](size_t i) {
    if (!(i & 127)) {
      Signal::emit("retrievalArrayIntervalPoll", &i);
      batch.checkCancelled();
    }
  });
}

RetrievalBatch::ValueIntervals::EndMode RetrievalBatch::DirectArrayRun::endMode(bool limited) {
  auto range = plan->endTable();
  return !limited && ReadScopeAccess::ItemRead::fitsSlot(range) ? ValueIntervals::EndMode::Whole
                                                              : ValueIntervals::EndMode::Selected;
}

void RetrievalBatch::DirectArrayRun::validate(RetrievalBatch& batch, size_t& totalBytes) {
  plan->validateIntervals(totalBytes, sizeof(std::string_view), [](const auto&) { return 1u; }, [&](size_t i) {
    if (!(i & 127)) batch.checkCancelled();
  });
  progress.reset();
}

void RetrievalBatch::DirectArrayRun::allocate(RetrievalBatch& batch) {
  if (!destinations.empty()) return;
  destinations.reserve(input.intervals.size());
  for (const auto& interval : input.intervals) {
    if (!(destinations.size() & 127)) batch.checkCancelled();
    std::span<const std::string_view> unpublished;
    destinations.push_back(api::build::allocArray(unpublished, (size_t)(interval.end - interval.begin), *output.memory));
  }
}

void RetrievalBatch::DirectArrayRun::publish(RetrievalBatch& batch) {
  batch.checkCancelled();
  for (size_t group = 0; group < input.intervals.size(); ++group) {
    const auto& interval = input.intervals[group];
    auto view = std::span(destinations[group], (size_t)(interval.end - interval.begin));
    for (auto i = interval.firstOccurrence; i < interval.pastOccurrence; ++i) {
      if (!(i & 127)) {
        Signal::emit("retrievalArrayPublicationPoll", &i);
        batch.checkCancelled();
      }
      auto row = input.field.docsBitmap() ? input.ranked[i].row : input.rows[i];
      output.multiple[row].v = view;
    }
  }
  batch.checkCancelled();
}

RetrievalBatch::Destination RetrievalBatch::DirectArrayRun::destination(size_t group, uint64_t rank) {
  return {destinations[group] + (rank - input.intervals[group].begin), output.memory, output.writer, output.source};
}

void RetrievalBatch::DirectArrayRun::advance() {
  if (++decoded.next == input.intervals[decoded.interval].end) ++decoded.interval;
}

ReadRange RetrievalBatch::DirectArrayRun::Window::range() const {
  return run.input.reader.core().part(packed.slice, PartKind::COLUMN).whole();
}

std::array<RetrievalBatch::DirectArrayRun::Window, 2> RetrievalBatch::DirectArrayRun::Window::split() const {
  auto [leftEnd, right] = start.split(run.input.intervals, past);
  return {Window{run, start, leftEnd, run.points.directWindow(start.begin(run.input.intervals), leftEnd)},
          Window{run, right, past, run.points.directWindow(right.next, past)}};
}

RetrievalBatch::DirectArrayRun::Window RetrievalBatch::DirectArrayRun::nextWindow(
    RetrievalBatch& batch, Cursor& cursor, uint32_t& remaining) {
  auto start = cursor;
  auto first = cursor.begin(input.intervals);
  auto end = cursor.take(input.intervals, UINT64_MAX, remaining);
  auto value = points.directWindow(first, end);
  uint32_t walked = 0;
  while (remaining && cursor.interval < input.intervals.size()) {
    if (!(++walked & 127)) batch.checkCancelled();
    auto next = cursor.begin(input.intervals);
    if (points.directWindow(next, next + 1).window.offset > value.window.offset + value.window.bytes) break;
    end = cursor.take(input.intervals, UINT64_MAX, remaining);
    value = points.directWindow(first, end);
  }
  return {*this, start, end, value};
}

bool RetrievalBatch::DirectArrayRun::readLocal(RetrievalBatch& batch) {
  if (batch.req.hasReadPinLimit()) return false;
  if (membershipPending()) {
    auto ranked = batch.ordinalPresence(input.reader, input.field, input.rows, input.docs);
    input.ranked = std::move(ranked.ranked);
    input.rows = input.rows.subspan(ranked.consumed);
    if (membershipPending()) return false;
    if (!present()) return true;
  }

  openPlan(batch);
  {
    ValueIntervals::LocalRead ends(batch);
    size_t next = 0;
    if (!ends.readEnds(*plan, endMode(false), next)) {
      progress.emplace(plan->suspendEnds(next));
      return false;
    }
    size_t total = 0;
    validate(batch, total);
  }
  allocate(batch);

  auto pool = MemPool::threadLocalPoolGuard();
  Dictionary terms(batch, pool.pool(), input.reader, input.field, input.field.docsBitmap() ? input.ranked.size() : input.rows.size());
  ReadScopeAccess pins(batch.req.readScope);
  auto part = input.reader.core().part(input.field.ordColumn()->values(), PartKind::COLUMN);
  auto range = part.whole();
  auto rows = input.field.docsBitmap() ? input.ranked.size() : input.rows.size();
  auto geometry = ReadScopeAccess::protectedRange(range);
  ReadScopeAccess::ItemRead item;
  item.open(pins, range.file(), 1);
  ReadScopeAccess::ScopedPin fallback;
  const char* cover = nullptr;
  if (geometry && geometry->chunks <= 2 * std::min<size_t>(rows, 64) && ReadScopeAccess::ItemRead::fitsSlot(range)) {
    cover = item.tryBindScratch(part, 0, range.extent().length());
    if (cover) observeOrdinalRead([&] { return range; });
  }
  while (!finished()) {
    batch.checkCancelled();
    Cursor preview = decoded;
    uint32_t remaining = tileValues;
    auto window = nextWindow(batch, preview, remaining);
    auto start = window.packed.window.offset;
    auto bytes = window.packed.window.bytes;
    ReadView view;
    if (bytes) {
      if (cover) view = ReadView(cover + start, bytes);
      else {
        auto* data = item.tryBindScoped(pins, fallback, part, start, bytes);
        if (!data) return false;
        observeOrdinalRead([&] { return window.range(); });
        view = ReadView(data, bytes);
      }
    }
    decoded.next = decoded.begin(input.intervals);
    if (!window.decode(batch, view, [&](int32_t ordinal, Destination destination) {
      // The next selected interval may begin after a gap in the packed window.
      decoded.next = decoded.begin(input.intervals);
      advance();
      if (!terms.seekOrd(ordinal - 1)) {
        firstKey.emplace(batch.missingTerm(terms, ordinal - 1, destination)).array = true;
        return false;
      }
      *destination.slot = destination.convert(terms.term());
      return true;
    })) return false;
    assert(preview.interval == decoded.interval && preview.next == decoded.next);
    fallback.reset();
  }
  terms.releaseCover();
  fallback.reset();
  item.reset();
  publish(batch);
  return true;
}

void RetrievalBatch::DirectArrayRun::ownRows() {
  ownedRows.assign(input.rows.begin(), input.rows.end());
  input.rows = ownedRows;
  plan.reset();
}

void RetrievalBatch::loadDirectArrays(PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const uint32_t> rows, std::span<const segdoc> docs, OrdinalOutput output, bool deferredOnly) try {
  checkCancelled();
  if (rows.empty()) return;
  DirectArrayRun run(reader, field, rows, docs, output, scratch);
  if (deferredOnly || !run.readLocal(*this)) {
    run.ownRows();
    enqueueDirectArrays(std::move(run));
  }
} catch (...) { rethrowStorageReadError(); }

void RetrievalBatch::enqueueDirectArrays(DirectArrayRun&& run) {
  std::lock_guard lock(mutex);
  if (!directArrays) directArrays.reset(new DirectArrayState(scratch));
  directArrays->runs.push_back(std::move(run));
  deferred.store(true, std::memory_order_release);
}

void RetrievalBatch::DeleteDirectArrays::operator()(DirectArrayState* state) const noexcept { delete state; }

void RetrievalBatch::resolveArrayEnds(DirectArrayRuns& arrays) {
  using Stage = ValueIntervals;
  bool limited = req.hasReadPinLimit();
  std::pmr::vector<Stage::EndSelection> selections(&scratch);
  for (auto& run : arrays) {
    if (run.input.intervalsReady) continue;
    checkCancelled();
    run.openPlan(*this);
    size_t first = run.progress ? run.progress->next : 0;
    selections.push_back({*run.plan, run.endMode(limited), first});
  }
  if (selections.empty()) return;
  std::pmr::vector<Stage::EndpointWindow> windows(&scratch);
  {
    std::pmr::vector<Stage::EndRead> reads(&scratch);
    Stage::planEndTables(*this, selections, reads);
    readArrayStage(std::span<const Stage::EndRead>(reads), [](const Stage::EndRead& read) { return read.range; },
        [&](const Stage::EndRead& read, ReadView view) {
          read.consume(view, windows, [&](size_t i) { if (!(i & 127)) checkCancelled(); });
        },
        [](const Stage::EndRead& read) -> std::optional<std::array<Stage::EndRead, 2>> {
      if (read.mode != Stage::EndMode::Selected) return {};
      auto first = read.plan.selectedEndBlock(read.first);
      if (first.past == read.past) return {};
      auto lastBlock = read.plan.endpointRanks[read.past - 1] / Stage::blockSize;
      uint32_t split = first.index + (lastBlock - first.index + 1) / 2;
      auto& ranks = read.plan.endpointRanks;
      auto past = (size_t)screaming::gallopLowerBound((int64_t)first.past, (int64_t)read.past,
          (uint64_t)split * Stage::blockSize, [&](int64_t i) { return ranks[i]; });
      auto extent = read.range.extent();
      auto part = ReadPart(read.range.file(), extent.offset(), extent.length(), read.range.kind());
      auto cut = (uint64_t)(split - first.index) * sizeof(NumBlockInfo);
      return std::array{Stage::EndRead{read.plan, part.subrange(0, cut), read.mode, first.index, read.first, past},
                        Stage::EndRead{read.plan, part.subrange(cut, extent.length() - cut), read.mode, split, past, read.past}};
    });
  }
  checkCancelled();
  readArrayStage(std::span<const Stage::EndpointWindow>(windows), [](const Stage::EndpointWindow& window) { return window.range(); },
      [&](const Stage::EndpointWindow& window, ReadView view) {
        window.decode(view, [&](size_t i) { if (!(i & 127)) checkCancelled(); });
      },
      [](const Stage::EndpointWindow& window) -> std::optional<std::array<Stage::EndpointWindow, 2>> {
    if (window.end == window.first + 1) return {};
    auto left = window;
    auto right = window;
    left.end = right.first = left.first + (left.end - left.first) / 2;
    left.narrow();
    right.narrow();
    return std::array{left, right};
  });
  // Local validation sums each run before allocation. Sum only the new cohort here.
  size_t totalBytes = 0;
  for (auto& run : arrays) {
    if (!run.plan) continue;
    checkCancelled();
    run.validate(*this, totalBytes);
    run.plan.reset();
  }
  checkCancelled();
  for (auto& run : arrays) run.allocate(*this);
}

} // namespace luxir
