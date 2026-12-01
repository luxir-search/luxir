// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalBatch.h"

#include <map>
#include <ranges>
#include <tuple>

#include "luxir/search/SearchRequest.h"
#include "luxir/store/ReadRound.h"
#include "luxir/util/Signal.h"

namespace luxir {
namespace {

// A small table costs one bounded read and routes every requested block in that dictionary.
constexpr uint64_t WHOLE_OFFSETS_BYTES = 8192;

class Frontier {
  using Key = std::tuple<uintptr_t, PartKind, uint64_t, uint64_t>;
  ReadScope& scope;
  std::optional<ReadRound> round;
  std::pmr::map<Key, size_t> slots;

public:
  Frontier(ReadScope& scope, std::pmr::memory_resource& scratch) : scope(scope), slots(&scratch) {}

  size_t require(ReadRange range) {
    if (!round) round.emplace(scope);
    auto extent = range.extent();
    auto [entry, inserted] = slots.try_emplace(Key((uintptr_t)&range.file(), range.kind(),
                                                   extent.offset(), extent.length()), 0);
    if (inserted) entry->second = round->require(range);
    return entry->second;
  }

  void settle() {
    if (!round) return;
    Signal::emit("retrievalReadWave");
    round->submit();
    round->wait();
    for (const auto& [key, slot] : slots) {
      if (!round->ok(slot)) std::rethrow_exception(round->error(slot));
    }
  }

  ReadView view(size_t slot) const { return round->view(slot); }
};

} // namespace

RetrievalBatch::RetrievalBatch(SearchRequest& req)
    : req(req), scratch(req.memoryTracker, "term ordinals", "retrieval"), spills(&scratch) {
  Signal::emit("retrievalBatch", &req);
}

RetrievalBatch::Dictionary::Dictionary(RetrievalBatch& batch, MemPool& pool, PostingsReader& reader,
                                      const DecodedFieldRecord& field)
    : reader(reader), field(field), terms(pool, reader, field, TermsEnum::Exact()),
      pins(batch.req.readScope), offsetTable(field.termBlockOffsets()), misses(&batch.scratch) {}

void RetrievalBatch::checkCancelled() const {
  if (req.waitCancellation.stop_requested()) {
    throw RequestError("request cancelled");
  }
}

ReadView RetrievalBatch::readOrdinalMetadata(Dictionary& dict, field_parts::Slice metadata) {
  auto& core = dict.reader.core();
  auto column = core.part(metadata, PartKind::COLUMN_INDEX).whole();
  if (auto ready = dict.pins.tryPin(column)) return *ready;
  checkCancelled();
  auto readColumn = [&] {
    auto view = req.readScope.pin(column);
    checkCancelled();
    return view;
  };
  if (!dict.offsetTable.bytes || dict.offsetTable.bytes > WHOLE_OFFSETS_BYTES
      || dict.field.docsWithField != dict.reader.maxDoc()) return readColumn();

  auto offsets = core.part(dict.offsetTable, PartKind::TERM_OFFSETS).whole();
  dict.triedTable = true;
  if ((dict.offsets = dict.pins.tryPin(offsets))) return readColumn();

  ReadRound round(req.readScope);
  size_t columnSlot = round.require(column);
  size_t offsetSlot = round.require(offsets);
  Signal::emit("retrievalReadWave");
  round.submit();
  round.wait();
  if (!round.ok(columnSlot)) std::rethrow_exception(round.error(columnSlot));
  if (!round.ok(offsetSlot)) std::rethrow_exception(round.error(offsetSlot));
  checkCancelled();
  dict.offsets = round.view(offsetSlot);
  auto result = round.view(columnSlot);
  round.adopt();
  return result;
}

bool RetrievalBatch::Dictionary::seekBlock(int32_t ordinal) {
  int32_t blockOrd = terms.blockForOrd(ordinal, &routing);
  if (blockOrd < 0) throw SegmentCorruptError("column ordinal exceeds its dictionary");
  // The caller already tried the bound interval. A repeat here previously missed.
  if (blockOrd == lastBlock) return false;
  lastBlock = blockOrd;

  auto& core = reader.core();
  bool whole = offsetTable.bytes <= WHOLE_OFFSETS_BYTES;
  if (!whole || !triedTable) {
    auto slice = whole ? offsetTable : terms.offsetPart(blockOrd);
    offsets = slice.bytes ? pins.tryPin(core.part(slice, PartKind::TERM_OFFSETS).whole()) : ReadView();
    triedTable = true;
  }
  if (!offsets) return false;
  auto part = terms.blockPart(blockOrd, *offsets, whole);
  auto view = pins.tryPin(core.part(part.slice, PartKind::TERM_BLOCKS).whole());
  if (!view) return false;
  terms.bindBlock(part, *view);
  terms.advanceOrdInBlock(ordinal);
  return true;
}

void RetrievalBatch::defer(Dictionary& dict, int32_t ord, Destination dest) {
  dict.misses.push_back({&dict.reader, &dict.field, dict.lastBlock, ord, dest});
}

void RetrievalBatch::finish(Dictionary& dict) {
  if (dict.misses.empty()) return;
  std::lock_guard lock(mutex);
  spills.push_back(std::move(dict.misses));
  deferred.store(true, std::memory_order_release);
}

void RetrievalBatch::decode(TermsEnum& terms, const TermsEnum::BlockPart& part, ReadView view,
                            std::span<const Miss> points) {
  terms.bindBlock(part, view);
  int32_t lastOrd = -1;
  Destination last{};
  std::string_view value;
  for (const auto& point : points) {
    auto dest = point.destination;
    if (point.ordinal != lastOrd) terms.advanceOrdInBlock(point.ordinal);
    if (point.ordinal != lastOrd || dest.memory != last.memory || dest.write != last.write) {
      value = dest.write((std::string_view)terms.term(), *dest.memory);
    }
    *dest.slot = value;
    lastOrd = point.ordinal;
    last = dest;
  }
}

void RetrievalBatch::resolveSpills() {
  checkCancelled();
  auto& memory = scratch;
  std::pmr::vector<Miss> misses(&memory);
  {
    std::lock_guard lock(mutex);
    deferred.store(false, std::memory_order_relaxed);
    if (spills.size() == 1) {
      misses = std::move(spills.front());
    } else {
      size_t size = 0;
      for (const auto& run : spills) size += run.size();
      misses.reserve(size);
      for (const auto& run : spills) misses.insert(misses.end(), run.begin(), run.end());
    }
    spills.clear();
  }
  auto dictionaryKey = [](const Miss& point) {
    return std::pair((uintptr_t)point.reader, (uintptr_t)point.field);
  };
  std::ranges::sort(misses, {}, [&](const Miss& point) {
    return std::tuple(dictionaryKey(point), point.block, point.ordinal);
  });

  struct Work {
    std::span<const Miss> points;
    std::optional<TermsEnum::BlockPart> block; // An empty block means the slot holds offsets.
    size_t slot;
  };
  auto byDictionary = [&](auto entries, auto&& pointAt, auto&& visit) {
    for (auto group : entries | std::views::chunk_by([&](const auto& a, const auto& b) {
           return dictionaryKey(pointAt(a)) == dictionaryKey(pointAt(b));
         })) {
      const auto& point = pointAt(group.front());
      auto pool = MemPool::threadLocalPoolGuard();
      TermsEnum terms(pool.pool(), *point.reader, *point.field, TermsEnum::Exact());
      visit(terms, point.reader->core(), point.field->termBlockOffsets(), group);
    }
  };
  auto missAt = [](const Miss& point) -> const Miss& { return point; };
  auto workAt = [](const Work& work) -> const Miss& { return work.points.front(); };
  ReadScopeAccess pins(req.readScope);
  Frontier blocks(req.readScope, memory);
  std::pmr::vector<Work> work(&memory);
  {
    Frontier first(req.readScope, memory);
    byDictionary(std::span(misses), missAt, [&](TermsEnum& terms, SegmentCore& core, auto table, auto points) {
      bool whole = table.bytes <= WHOLE_OFFSETS_BYTES;
      std::optional<ReadView> wholeView;
      if (whole) wholeView = table.bytes ? pins.tryPin(core.part(table, PartKind::TERM_OFFSETS).whole()) : ReadView();
      for (auto group : points | std::views::chunk_by([](const Miss& a, const Miss& b) { return a.block == b.block; })) {
        auto hits = std::span<const Miss>(group);
        int32_t ordinal = hits.front().block;
        auto range = core.part(whole ? table : terms.offsetPart(ordinal), PartKind::TERM_OFFSETS).whole();
        auto offsets = whole ? wholeView : pins.tryPin(range);
        if (!offsets) {
          work.push_back({hits, std::nullopt, first.require(range)});
          continue;
        }
        auto part = terms.blockPart(ordinal, *offsets, whole);
        auto blockRange = core.part(part.slice, PartKind::TERM_BLOCKS).whole();
        if (auto view = pins.tryPin(blockRange)) decode(terms, part, *view, hits);
        else work.push_back({hits, part, first.require(blockRange)});
      }
    });
    checkCancelled();
    first.settle();
    checkCancelled();

    size_t remaining = 0;
    byDictionary(std::span(work), workAt, [&](TermsEnum& terms, SegmentCore& core, auto table, auto entries) {
      for (const auto& item : entries) {
        auto view = first.view(item.slot);
        if (item.block) {
          decode(terms, *item.block, view, item.points);
          continue;
        }
        auto part = terms.blockPart(item.points.front().block, view, table.bytes <= WHOLE_OFFSETS_BYTES);
        auto range = core.part(part.slice, PartKind::TERM_BLOCKS).whole();
        if (auto resident = pins.tryPin(range)) decode(terms, part, *resident, item.points);
        else work[remaining++] = {item.points, part, blocks.require(range)};
      }
    });
    work.resize(remaining);
  }
  if (!work.empty()) {
    checkCancelled();
    blocks.settle();
    checkCancelled();
    byDictionary(std::span(work), workAt, [&](TermsEnum& terms, SegmentCore&, auto, auto entries) {
      for (const auto& item : entries) decode(terms, *item.block, blocks.view(item.slot), item.points);
    });
  }
}

} // namespace luxir
