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
// Bound the combined block and offset bytes for an unlimited request's whole read.
constexpr uint64_t WHOLE_DICTIONARY_BYTES = 64 * 1024;

bool readWholeDictionary(field_parts::Slice blocks, field_parts::Slice offsets) {
  return blocks.bytes + offsets.bytes <= WHOLE_DICTIONARY_BYTES;
}

ReadView checkedView(ReadView view, uint64_t bytes) {
  if (view.size() != bytes || (bytes && !view.data())) [[unlikely]] {
    throw std::out_of_range("term view does not match its extent");
  }
  return view;
}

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
  void adopt() { round->adopt(); }
};

// Keep a resident part pinned and put just the missing parts in the same wave.
class WholeRead {
  struct Part {
    ReadView resident;
    std::optional<size_t> slot;

    ReadView view(const Frontier& wave) const { return slot ? wave.view(*slot) : resident; }
  };
  Part blocks;
  Part offsets;

  static Part require(Frontier& wave, ReadScopeAccess& pins, ReadRange range) {
    if (auto view = pins.tryPin(range)) return {*view, std::nullopt};
    return {{}, wave.require(range)};
  }

public:
  WholeRead(Frontier& wave, ReadScopeAccess& pins, ReadRange blocks, ReadRange offsets)
      : blocks(require(wave, pins, blocks)), offsets(require(wave, pins, offsets)) {}

  ReadView blockView(const Frontier& wave) const { return blocks.view(wave); }
  ReadView offsetView(const Frontier& wave) const { return offsets.view(wave); }
};

} // namespace

RetrievalBatch::RetrievalBatch(SearchRequest& req)
    : req(req), scratch(req.memoryTracker, "term ordinals", "retrieval"), spills(&scratch) {
  Signal::emit("retrievalBatch", &req);
}

RetrievalBatch::Dictionary::Dictionary(RetrievalBatch& batch, MemPool& pool, PostingsReader& reader,
                                      const DecodedFieldRecord& field)
    : reader(reader), field(field), terms(pool, reader, field, TermsEnum::Exact()),
      pins(batch.req.readScope), blockData(field.terms()->dictionaryBlocks()), offsetTable(field.termBlockOffsets()),
      blockPart(reader.core().part(blockData, PartKind::TERM_BLOCKS)),
      offsetPart(reader.core().part(offsetTable, PartKind::TERM_OFFSETS)),
      wholeDictionary(!batch.req.hasReadPinLimit() && readWholeDictionary(blockData, offsetTable)),
      wholeOffsets(offsetTable.bytes <= WHOLE_OFFSETS_BYTES),
      misses(&batch.scratch) {}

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
  if (dict.field.docsWithField != dict.reader.maxDoc()) return readColumn();
  if (dict.wholeDictionary) {
    if (dict.tryWholeDictionary()) return readColumn();
    Frontier eager(req.readScope, scratch);
    size_t columnSlot = eager.require(column);
    WholeRead whole(eager, dict.pins, dict.blockPart.whole(), dict.offsetPart.whole());
    eager.settle();
    checkCancelled();
    dict.bindWholeDictionary(whole.blockView(eager), whole.offsetView(eager));
    auto result = eager.view(columnSlot);
    eager.adopt();
    return result;
  }
  if (!dict.offsetTable.bytes || !dict.wholeOffsets) return readColumn();

  auto offsets = dict.offsetPart.whole();
  dict.triedWhole = true;
  if (auto ready = dict.pins.tryPin(offsets)) {
    dict.offsetData = checkedView(*ready, dict.offsetTable.bytes).data();
    return readColumn();
  }

  ReadRound round(req.readScope);
  size_t columnSlot = round.require(column);
  size_t offsetSlot = round.require(offsets);
  Signal::emit("retrievalReadWave");
  round.submit();
  round.wait();
  if (!round.ok(columnSlot)) std::rethrow_exception(round.error(columnSlot));
  if (!round.ok(offsetSlot)) std::rethrow_exception(round.error(offsetSlot));
  checkCancelled();
  dict.offsetData = checkedView(round.view(offsetSlot), dict.offsetTable.bytes).data();
  auto result = round.view(columnSlot);
  round.adopt();
  return result;
}

bool RetrievalBatch::Dictionary::tryWholeDictionary() {
  triedWhole = true;
  if (blockData.end() == offsetTable.location) {
    std::array parts = {SegmentCore::TypedSlice{blockData, PartKind::TERM_BLOCKS},
                        SegmentCore::TypedSlice{offsetTable, PartKind::TERM_OFFSETS}};
    std::array<ReadView, 2> views;
    if (!reader.core().tryAdjacentSlices(pins, parts, views)) return false;
    bindWholeDictionary(views[0], views[1]);
  } else {
    auto blocks = pins.tryPin(blockPart.whole());
    auto offsets = pins.tryPin(offsetPart.whole());
    if (!blocks || !offsets) return false;
    bindWholeDictionary(*blocks, *offsets);
  }
  return true;
}

void RetrievalBatch::Dictionary::bindWholeDictionary(ReadView blocks, ReadView offsets) {
  wholeBlocks = checkedView(blocks, blockData.bytes);
  offsetData = checkedView(offsets, offsetTable.bytes).data();
}

bool RetrievalBatch::Dictionary::seekBlock(int32_t ordinal) {
  auto block = terms.blockForOrd(ordinal);
  // The caller already tried the bound interval. A repeat here previously missed.
  if (block.ordinal == lastBlock) return false;
  lastBlock = block.ordinal;

  uint64_t firstBit = terms.offsetBit(block.ordinal);
  const char* offsets = offsetData;
  if (!offsets) {
    if (wholeDictionary) {
      if (!triedWhole) tryWholeDictionary();
      if (wholeBlocks.empty()) return false;
      offsets = offsetData;
    } else if (wholeOffsets) {
      if (!triedWhole) {
        triedWhole = true;
        if (auto view = pins.tryPin(offsetPart.whole())) {
          offsetData = offsets = checkedView(*view, offsetTable.bytes).data();
        }
      }
      if (!offsets && offsetTable.bytes) return false;
    } else {
      auto [start, bytes] = terms.offsetWindow(block.ordinal, firstBit);
      auto view = pins.tryPin(offsetPart.subrange(start, bytes));
      if (!view) return false;
      offsets = checkedView(*view, bytes).data();
      firstBit &= 7;
    }
  }

  auto [start, bytes] = terms.blockExtent(block.ordinal, offsets, firstBit);
  ReadView view;
  if (!wholeBlocks.empty()) {
    view = wholeBlocks.subspan(start, bytes);
  } else {
    auto pinned = pins.tryPin(blockPart.subrange(start, bytes));
    if (!pinned) return false;
    view = checkedView(*pinned, bytes);
  }
  terms.bindBlock(block, view);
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

void RetrievalBatch::writePoints(TermsEnum& terms, std::span<const Miss> points) {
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
    TermsEnum::OrdinalBlock block;
    size_t slot;
    uint64_t bytes; // Expected length of the pending view.
    std::optional<uint64_t> firstBit; // Engaged when the slot holds offsets.
  };
  struct WholeWork {
    std::span<const Miss> points;
    WholeRead read;
  };
  auto byBlock = [](auto points) {
    return points | std::views::chunk_by([](const Miss& a, const Miss& b) { return a.block == b.block; });
  };
  auto decode = [](TermsEnum& terms, TermsEnum::OrdinalBlock block, ReadView view, std::span<const Miss> points) {
    terms.bindBlock(block, view);
    writePoints(terms, points);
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
  bool allowWhole = !req.hasReadPinLimit();
  {
    Frontier first(req.readScope, memory);
    std::pmr::vector<WholeWork> wholeWork(&memory);
    byDictionary(std::span(misses), missAt, [&](TermsEnum& terms, SegmentCore& core, auto table, auto points) {
      auto data = points.front().field->terms()->dictionaryBlocks();
      auto blockPart = core.part(data, PartKind::TERM_BLOCKS);
      auto offsetPart = core.part(table, PartKind::TERM_OFFSETS);
      if (allowWhole && readWholeDictionary(data, table)) {
        wholeWork.push_back({points, WholeRead(first, pins, blockPart.whole(), offsetPart.whole())});
        return;
      }
      bool wholeTable = table.bytes <= WHOLE_OFFSETS_BYTES;
      std::optional<ReadView> wholeView;
      if (wholeTable) {
        wholeView = pins.tryPin(offsetPart.whole());
        if (wholeView) checkedView(*wholeView, table.bytes);
      }
      for (auto group : byBlock(points)) {
        auto hits = std::span<const Miss>(group);
        auto block = terms.blockForOrd(hits.front().ordinal);
        uint64_t firstBit = terms.offsetBit(block.ordinal);
        auto range = offsetPart.whole();
        auto offsets = wholeView;
        if (!wholeTable) {
          auto [start, bytes] = terms.offsetWindow(block.ordinal, firstBit);
          range = offsetPart.subrange(start, bytes);
          firstBit &= 7;
          offsets = pins.tryPin(range);
          if (offsets) checkedView(*offsets, bytes);
        }
        if (!offsets) {
          work.push_back({hits, block, first.require(range), range.extent().length(), firstBit});
          continue;
        }
        auto [start, bytes] = terms.blockExtent(block.ordinal, offsets->data(), firstBit);
        auto blockRange = blockPart.subrange(start, bytes);
        if (auto view = pins.tryPin(blockRange)) decode(terms, block, checkedView(*view, bytes), hits);
        else work.push_back({hits, block, first.require(blockRange), bytes, std::nullopt});
      }
    });
    checkCancelled();
    first.settle();
    checkCancelled();

    for (const auto& item : wholeWork) {
      const auto& point = item.points.front();
      auto pool = MemPool::threadLocalPoolGuard();
      TermsEnum terms(pool.pool(), *point.reader, *point.field, TermsEnum::Exact());
      auto data = checkedView(item.read.blockView(first), point.field->terms()->dictionaryBytes);
      auto offsets = checkedView(item.read.offsetView(first), point.field->termBlockOffsets().bytes);
      for (auto group : byBlock(item.points)) {
        auto block = terms.blockForOrd(group.front().ordinal);
        auto [start, bytes] = terms.blockExtent(block.ordinal, offsets.data(), terms.offsetBit(block.ordinal));
        decode(terms, block, data.subspan(start, bytes), group);
      }
    }

    size_t remaining = 0;
    byDictionary(std::span(work), workAt, [&](TermsEnum& terms, SegmentCore& core, auto table, auto entries) {
      auto data = entries.front().points.front().field->terms()->dictionaryBlocks();
      auto blockPart = core.part(data, PartKind::TERM_BLOCKS);
      bool wholeTable = table.bytes <= WHOLE_OFFSETS_BYTES;
      const char* tableData = nullptr;
      for (const auto& item : entries) {
        if (!item.firstBit) {
          decode(terms, item.block, checkedView(first.view(item.slot), item.bytes), item.points);
          continue;
        }
        const char* offsets = tableData;
        if (!offsets) {
          offsets = checkedView(first.view(item.slot), item.bytes).data();
          if (wholeTable) tableData = offsets;
        }
        auto [start, bytes] = terms.blockExtent(item.block.ordinal, offsets, *item.firstBit);
        auto range = blockPart.subrange(start, bytes);
        if (auto resident = pins.tryPin(range)) {
          decode(terms, item.block, checkedView(*resident, bytes), item.points);
        } else {
          work[remaining++] = {item.points, item.block, blocks.require(range), bytes, std::nullopt};
        }
      }
    });
    work.resize(remaining);
  }
  if (!work.empty()) {
    checkCancelled();
    blocks.settle();
    checkCancelled();
    byDictionary(std::span(work), workAt, [&](TermsEnum& terms, SegmentCore&, auto, auto entries) {
      for (const auto& item : entries) {
        decode(terms, item.block, checkedView(blocks.view(item.slot), item.bytes), item.points);
      }
    });
  }
}

} // namespace luxir
