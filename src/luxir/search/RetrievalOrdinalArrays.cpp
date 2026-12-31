// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalArrayTile.h"

#include <ranges>

#include "RetrievalBatchParts.h"

#include "luxir/api/build.h"
#include "luxir/reader/OrdinalReadObserver.h"

namespace luxir {


RetrievalBatch::OrdinalArrayRun::OrdinalArrayRun(PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const uint32_t> rows, std::span<const segdoc> docs, OrdinalOutput output, std::pmr::memory_resource& memory)
    : input{reader, field, rows, docs, RankedRows(&memory), std::pmr::vector<ValueInterval>(&memory)},
      output(output), points(field, reader.core(), reader.maxDoc()), ownedRows(&memory), destinations(&memory) {}

void RetrievalBatch::OrdinalArrayRun::openPlan(RetrievalBatch& batch) {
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

RetrievalBatch::ValueIntervals::EndMode RetrievalBatch::OrdinalArrayRun::endMode(bool limited) {
  auto range = plan->endTable();
  return !limited && ReadScopeAccess::ItemRead::fitsSlot(range) ? ValueIntervals::EndMode::Whole
                                                              : ValueIntervals::EndMode::Selected;
}

void RetrievalBatch::OrdinalArrayRun::validate(RetrievalBatch& batch, size_t& totalBytes) {
  plan->validateIntervals(totalBytes, sizeof(std::string_view), [](const auto&) { return 1u; }, [&](size_t i) {
    if (!(i & 127)) batch.checkCancelled();
  });
  if (output.multiple.empty()) {
    for (auto& interval : input.intervals) interval.end = interval.begin + 1;
  }
  progress.reset();
}

void RetrievalBatch::OrdinalArrayRun::allocate(RetrievalBatch& batch) {
  if (!destinations.empty()) return;
  destinations.reserve(input.intervals.size());
  for (const auto& interval : input.intervals) {
    if (!(destinations.size() & 127)) batch.checkCancelled();
    std::span<const std::string_view> unpublished;
    destinations.push_back(api::build::allocArray(unpublished, (size_t)(interval.end - interval.begin), *output.memory));
  }
}

void RetrievalBatch::OrdinalArrayRun::publish(RetrievalBatch& batch) {
  batch.checkCancelled();
  auto publish = [&]<bool Scalar>() {
    for (size_t group = 0; group < input.intervals.size(); ++group) {
      const auto& interval = input.intervals[group];
      auto view = std::span(destinations[group], (size_t)(interval.end - interval.begin));
      for (auto i = interval.firstOccurrence; i < interval.pastOccurrence; ++i) {
        if (!(i & 127)) {
          Signal::emit("retrievalArrayPublicationPoll", &i);
          batch.checkCancelled();
        }
        auto row = input.field.docsBitmap() ? input.ranked[i].row : input.rows[i];
        if constexpr (Scalar) {
          output.single[row] = view.front();
          if (output.present) output.present[row] = 1;
        } else {
          output.multiple[row].v = view;
        }
      }
    }
  };
  if (output.multiple.empty()) publish.template operator()<true>();
  else publish.template operator()<false>();
  batch.checkCancelled();
}

RetrievalBatch::Destination RetrievalBatch::OrdinalArrayRun::destination(size_t group, uint64_t rank) {
  return {destinations[group] + (rank - input.intervals[group].begin), output.memory, output.writer, output.source};
}

void RetrievalBatch::OrdinalArrayRun::advance() {
  if (++decoded.next == input.intervals[decoded.interval].end) ++decoded.interval;
}

ReadRange RetrievalBatch::OrdinalArrayRun::Window::range() const {
  auto kind = needsRecord() ? PartKind::COLUMN_INDEX : PartKind::COLUMN;
  return run.input.reader.core().part(packed.slice, kind).whole();
}

void RetrievalBatch::OrdinalArrayRun::Window::copyPrediction(ReadView record) {
  assert(needsRecord());
  if (!run.previous || run.previous->block() != firstBlock()) {
    run.previous = run.points.decodeRecord(firstBlock(), record, run.previous ? &*run.previous : nullptr);
  }
  prediction = run.previous;
}

std::array<RetrievalBatch::OrdinalArrayRun::Window, 2> RetrievalBatch::OrdinalArrayRun::Window::split() const {
  assert(!needsRecord());
  auto [leftEnd, right] = start.split(run.input.intervals, past);
  auto pack = [&](uint64_t first, uint64_t end) {
    return prediction ? run.points.residualWindow(first, end, *prediction) : run.points.directWindow(first, end);
  };
  return {Window{run, start, leftEnd, pack(start.begin(run.input.intervals), leftEnd), prediction},
          Window{run, right, past, pack(right.next, past), prediction}};
}

RetrievalBatch::OrdinalArrayRun::Window RetrievalBatch::OrdinalArrayRun::selectRecord(
    RetrievalBatch& batch, Cursor& cursor, uint32_t& remaining) {
  auto start = cursor;
  auto block = blockAt(start);
  auto limit = std::min(points.valueCount(), (block + 1) * OrdColReader::BLOCK_SIZE);
  uint32_t walked = 0;
  auto end = cursor.takeTouching(input.intervals, limit, remaining, [&](uint64_t, uint64_t) {
    if (!(++walked & 127)) batch.checkCancelled();
    return true;
  });
  return {*this, start, end, {{}, points.recordSlice(block)}, {}};
}

RetrievalBatch::OrdinalArrayRun::Window RetrievalBatch::OrdinalArrayRun::nextWindow(
    RetrievalBatch& batch, Cursor& cursor, uint32_t& remaining,
    const OrdColReader::Points::CheckedBlock* prediction, uint64_t limit) {
  auto start = cursor;
  auto first = cursor.begin(input.intervals);
  if (prediction) limit = std::min({limit, points.valueCount(), (prediction->block() + 1) * OrdColReader::BLOCK_SIZE});
  auto pack = [&](uint64_t begin, uint64_t end) {
    return prediction ? points.residualWindow(begin, end, *prediction) : points.directWindow(begin, end);
  };
  uint32_t walked = 0;
  auto end = cursor.takeTouching(input.intervals, limit, remaining, [&](uint64_t end, uint64_t next) {
    if (!(++walked & 127)) batch.checkCancelled();
    auto cover = pack(first, end).window;
    return pack(next, next + 1).window.offset <= cover.offset + cover.bytes;
  });
  return {*this, start, end, pack(first, end), prediction ? std::optional(*prediction) : std::nullopt};
}

bool RetrievalBatch::OrdinalArrayRun::readLocal(RetrievalBatch& batch) {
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
  if (!points.hasBlockRecords() && geometry && geometry->chunks <= 2 * std::min<size_t>(rows, 64) &&
      ReadScopeAccess::ItemRead::fitsSlot(range)) {
    cover = item.tryBindScratch(part, 0, range.extent().length());
    if (cover) observeOrdinalRead([&] { return range; });
  }
  while (!finished()) {
    batch.checkCancelled();
    Cursor preview = decoded;
    uint32_t remaining = tileValues;
    if (needsRecord(decoded)) {
      auto metadata = points.metadataSlice();
      auto index = input.reader.core().part(metadata, PartKind::COLUMN_INDEX);
      auto block = blockAt(decoded);
      auto slice = points.recordSlice(block);
      auto at = slice.location.offset() - metadata.location.offset();
      auto* data = item.tryBindScoped(pins, fallback, index, at, slice.bytes);
      if (!data) return false;
      observeOrdinalRead([&] { return index.subrange(at, slice.bytes); });
      previous = points.decodeRecord(block, ReadView(data, (size_t)slice.bytes), previous ? &*previous : nullptr);
      item.resetScratch();
      fallback.reset();
    }
    auto window = nextWindow(batch, preview, remaining, previous ? &*previous : nullptr);
    auto start = window.packed.slice.location.offset() - input.field.ordColumn()->values().location.offset();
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
        firstKey.emplace(batch.missingTerm(terms, ordinal - 1, destination));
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

void RetrievalBatch::OrdinalArrayRun::ownRows() {
  ownedRows.assign(input.rows.begin(), input.rows.end());
  input.rows = ownedRows;
  plan.reset();
}

void RetrievalBatch::loadOrdinalArrays(PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const uint32_t> rows, std::span<const segdoc> docs, OrdinalOutput output, bool deferredOnly) try {
  checkCancelled();
  if (rows.empty()) return;
  OrdinalArrayRun run(reader, field, rows, docs, output, scratch);
  if (deferredOnly || !run.readLocal(*this)) {
    run.ownRows();
    enqueueOrdinalArrays(std::move(run));
  }
} catch (...) { rethrowStorageReadError(); }

void RetrievalBatch::enqueueOrdinalArrays(OrdinalArrayRun&& run) {
  std::lock_guard lock(mutex);
  if (!ordinalArrays) ordinalArrays.reset(new OrdinalArrayState(scratch));
  ordinalArrays->runs.push_back(std::move(run));
  deferred.store(true, std::memory_order_release);
}

void RetrievalBatch::DeleteOrdinalArrays::operator()(OrdinalArrayState* state) const noexcept { delete state; }

void RetrievalBatch::resolveArrayEnds(OrdinalArrayRuns& arrays) {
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
      [](const Stage::EndpointWindow& window) { return window.split(); });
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

RetrievalBatch::OrdinalArrayTile::OrdinalArrayTile(RetrievalBatch& batch)
    : batch(batch), reads(&batch.scratch), planned(&batch.scratch), residuals(&batch.scratch),
      keys(&batch.scratch), located(&batch.scratch), activeGroups(&batch.scratch) {}

void RetrievalBatch::OrdinalArrayTile::checkGrouping(size_t count) {
  bool poll = count >= 128 - (grouped & 127);
  grouped += (uint32_t)count;
  if (poll) {
    Signal::emit("retrievalDictionaryGrouping", &batch.req);
    batch.checkCancelled();
  }
}

void RetrievalBatch::OrdinalArrayTile::sort(std::span<TermKey> selected) {
  bool poll = batch.cancellable();
  std::ranges::sort(selected, {}, [&](const TermKey& item) {
    if (poll) checkGrouping();
    return key(item);
  });
}

bool RetrievalBatch::OrdinalArrayTile::retire(OrdinalArrayRuns& ready, bool blocksPending) {
  if (active() || !activeGroups.empty() || nextKey < keys.size() || (frozen && blocksPending)) return false;
  keys.clear();
  located.clear();
  frozen = false;
  nextKey = 0;
  bool advanced = false;
  while (!ready.empty() && ready.front().finished()) {
    ready.front().publish(batch);
    ready.pop_front();
    advanced = true;
  }
  return advanced;
}

void RetrievalBatch::OrdinalArrayTile::plan(OrdinalArrayRuns& ready, ArrayReadBudget& budget) {
  if (frozen || active()) return;
  uint32_t remaining = OrdinalArrayRun::tileValues;
  size_t windows = 0;
  for (auto& run : ready) {
    batch.checkCancelled();
    assert(run.input.intervalsReady);
    auto cursor = run.decoded;
    if (run.firstKey) {
      if (run.firstKey->extent.bytes) located.try_emplace(blockKey(*run.firstKey), run.firstKey->extent);
      keys.push_back(*run.firstKey);
      run.firstKey.reset();
      --remaining;
    }
    planned.emplace_back(&run, cursor);
    auto limit = remaining;
    while (remaining && cursor.interval < run.input.intervals.size()) {
      auto next = cursor;
      auto unused = limit;
      bool record = run.needsRecord(cursor);
      auto window = record ? run.selectRecord(batch, next, unused)
                           : run.nextWindow(batch, next, unused, run.previous ? &*run.previous : nullptr);
      auto used = limit - unused;
      bool payload = !record && window.packed.slice.bytes;
      if (payload && windows == OrdinalArrayRun::tileWindows) return;
      if (!budget.take(window.range(), record || used == 1)) {
        if (!reads.empty()) return;
        limit = used / 2;
        continue;
      }
      reads.push_back({window, {}, {}});
      windows += payload;
      remaining -= used;
      limit = remaining;
      cursor = next;
      planned.back().second = cursor;
    }
    if (!remaining) break;
  }
  if (reads.empty() && active()) finishWave();
}

void RetrievalBatch::OrdinalArrayTile::planResiduals(ArrayReadBudget& budget) {
  size_t windows = 0;
  while (nextResidual < residuals.size()) {
    batch.checkCancelled();
    auto& selection = residuals[nextResidual];
    auto& run = selection.run;
    uint32_t limit = OrdinalArrayRun::tileValues;
    for (;;) {
      auto next = selection.start;
      auto unused = limit;
      auto window = run.nextWindow(batch, next, unused, &*selection.prediction, selection.past);
      bool payload = window.packed.slice.bytes != 0;
      if (payload && windows == OrdinalArrayRun::tileWindows) return;
      if (!budget.take(window.range(), limit - unused == 1)) {
        if (!reads.empty()) return;
        limit = (limit - unused) / 2;
        continue;
      }
      reads.push_back({window, {}, {}});
      windows += payload;
      selection.start = next;
      if (next.next == selection.past) ++nextResidual;
      break;
    }
  }
  residuals.clear();
  nextResidual = 0;
}

void RetrievalBatch::OrdinalArrayTile::prepare(ArrayReadBudget& budget, ReadScopeAccess& request,
                                               ReadScopeAccess& local, Frontier& frontier) {
  using namespace retrieval;
  for (size_t first = 0; first < reads.size();) {
    batch.checkCancelled();
    const auto& window = reads[first].window;
    auto range = window.range();
    auto begin = range.extent().offset();
    auto past = range.extent().end();
    size_t end = first + 1;
    if (window.needsRecord()) {
      for (; end < reads.size() && reads[end].window.needsRecord(); ++end) {
        auto next = reads[end].window.range();
        if (&next.file() != &range.file() || next.extent().offset() < begin || next.extent().offset() > past) break;
        past = std::max(past, next.extent().end());
      }
      range = ReadPart(range.file(), begin, past - begin, PartKind::COLUMN_INDEX).whole();
    }
    auto hit = request.tryHeld(range);
    if (hit) observeOrdinalRead([&] { return range; });
    else hit = tryOrdinalPart(local, range);
    Frontier::Probe view(hit, frontier, range);
    for (; first < end; ++first) {
      auto& item = reads[first];
      item.view.emplace(view);
      item.offset = item.window.packed.slice.location.offset() - begin;
    }
  }
  for (size_t i = 0; i < reads.size(); ++i) {
    auto& item = reads[i];
    auto& run = item.window.run;
    if (i + 1 < reads.size() && &reads[i + 1].window.run == &run) continue;
    if (item.window.needsRecord() && run.input.field.ordColumn()->valuesBytes) continue;
    if (nextResidual < residuals.size() && &residuals[nextResidual].run == &run) continue;
    auto& core = run.input.reader.core();
    auto values = run.input.field.terms()->dictionaryBlocks();
    auto offsets = run.input.field.termBlockOffsets();
    bool whole = demandWholeDictionary(values, offsets);
    if (!whole && !wholeOffsets(*core.getFile(offsets.location.filenum()), offsets)) continue;
    auto blockPart = core.part(values, PartKind::TERM_BLOCKS);
    auto offsetPart = core.part(offsets, PartKind::TERM_OFFSETS);
    // Recording releases its ordinal owners before taking a dictionary cover.
    auto ordinalPart = core.part(item.window.packed.slice,
                                item.window.needsRecord() ? PartKind::COLUMN_INDEX : PartKind::COLUMN);
    if (!request.canProbeWhole(ordinalPart) ||
        (whole && !request.canProbeWhole(blockPart)) ||
        (offsets.bytes && !request.canProbeWhole(offsetPart))) continue;
    auto blocks = blockPart.whole();
    auto starts = offsetPart.whole();
    auto covering = whole && offsets.bytes
        ? ReadPart(blocks.file(), blocks.extent().offset(), values.bytes + offsets.bytes, blocks.kind()).whole()
        : whole ? blocks : starts;
    if (offsets.bytes && !offsetPart.directlyMapped() && !ReadScopeAccess::ItemRead::fitsSlot(starts)) continue;
    auto covered = [&](const ReadRange& ask) {
      auto view = request.tryHeld(ask);
      if (view && ask.extent().length()) observeOrdinalRead([&] { return ask; });
      return view;
    };
    auto blockView = whole ? covered(blocks) : std::optional<ReadView>();
    auto offsetView = covered(starts);
    bool requiredChunk = ReadScopeAccess::fitsOneChunk(covering);
    if ((requiredChunk || (offsetView && (!whole || blockView))) && budget.take(covering)) {
      item.preload.emplace(frontier, blocks, starts, whole, blockView, offsetView);
    }
  }
}

void RetrievalBatch::OrdinalArrayTile::decode(const Window& window, ReadView bytes, TermsEnum& terms) {
  window.decode(batch, bytes, [&](int32_t value, Destination destination) {
    int32_t ordinal = value - 1;
    auto block = terms.blockForOrd(ordinal);
    keys.push_back({&window.run.input.reader, &window.run.input.field, block.ordinal, ordinal, destination});
    return true;
  });
}

void RetrievalBatch::OrdinalArrayTile::consume(Window window, ReadView bytes, TermsEnum& terms) {
  if (window.needsRecord()) {
    window.copyPrediction(bytes);
    if (window.prediction->record().bits) {
      residuals.push_back(window);
      return;
    }
    window.packed = window.run.points.residualWindow(window.start.begin(window.run.input.intervals),
                                                     window.past, *window.prediction);
    bytes = {};
  }
  decode(window, bytes, terms);
}

void RetrievalBatch::OrdinalArrayTile::consume(Window window, ReadView bytes) {
  auto pool = MemPool::threadLocalPoolGuard();
  TermsEnum terms(pool.pool(), window.run.input.reader, window.run.input.field, TermsEnum::Exact());
  consume(window, bytes, terms);
}

void RetrievalBatch::OrdinalArrayTile::consume(const Frontier& frontier) {
  using namespace retrieval;
  for (auto group : std::span(reads) | std::views::chunk_by([](const Read& a, const Read& b) {
         return &a.window.run == &b.window.run;
       })) {
    auto& run = group.front().window.run;
    auto pool = MemPool::threadLocalPoolGuard();
    TermsEnum terms(pool.pool(), run.input.reader, run.input.field, TermsEnum::Exact());
    auto& preload = group.back().preload;
    auto first = keys.size();
    for (auto& item : group) {
      auto view = item.view->view(frontier);
      auto bytes = item.window.packed.slice.bytes;
      if (item.offset > view.size() || bytes > view.size() - item.offset) throw SegmentCorruptError("short ordinal view");
      consume(item.window, view.subspan(item.offset, bytes), terms);
    }
    if (!preload) continue;
    auto offsets = checkedView(preload->offsetView(frontier), run.input.field.termBlockOffsets().bytes);
    auto selected = std::span(keys).subspan(first);
    if (preload->hasBlocks()) {
      // Covered keys drain in place and never enter the frozen tile.
      auto data = checkedView(preload->blockView(frontier), run.input.field.terms()->dictionaryBytes);
      sort(selected);
      for (auto groupKeys : selected | std::views::chunk_by([](const TermKey& a, const TermKey& b) {
             return blockKey(a) == blockKey(b);
           })) {
        auto block = terms.blockForOrd(groupKeys.front().ordinal);
        auto extent = terms.blockExtent(block.ordinal, offsets.data());
        terms.bindBlock(block, data.subspan(extent.start, extent.bytes));
        batch.writePoints(terms, {}, groupKeys);
        terms.discardBlock();
      }
      keys.resize(first);
    } else {
      for (const auto& item : selected) {
        checkGrouping();
        auto id = blockKey(item);
        if (!located.contains(id)) located.emplace(id, terms.blockExtent(item.block, offsets.data()));
      }
    }
  }
  finishWave();
}

void RetrievalBatch::OrdinalArrayTile::finishWave() {
  reads.clear();
  if (pendingResiduals()) return;
  sort(keys);
  for (const auto& [run, cursor] : planned) run->decoded = cursor;
  planned.clear();
  frozen = true;
}

std::span<RetrievalBatch::OrdinalArrayTile::Group> RetrievalBatch::OrdinalArrayTile::groups(bool blocksPending) {
  if (!frozen || blocksPending || !activeGroups.empty()) return activeGroups;
  constexpr size_t blocksPerBatch = 128;
  auto pending = std::span<const TermKey>(keys).subspan(nextKey);
  for (auto group : pending | std::views::chunk_by([&](const TermKey& a, const TermKey& b) {
         checkGrouping();
         return blockKey(a) == blockKey(b);
       })) {
    auto found = located.find(blockKey(group.front()));
    activeGroups.push_back({group, found == located.end() ? BlockExtent() : found->second});
    if (found != located.end()) located.erase(found);
    nextKey += group.size();
    if (activeGroups.size() == blocksPerBatch) break;
  }
  return activeGroups;
}

void RetrievalBatch::OrdinalArrayTile::compactGroups() {
  std::erase_if(activeGroups, [](const Group& group) { return !group.retry; });
  for (auto& group : activeGroups) group.retry = false;
}

} // namespace luxir
