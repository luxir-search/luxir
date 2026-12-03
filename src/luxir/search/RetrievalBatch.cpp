// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalBatch.h"

#include "EmitDocs.h"
#include "RetrievalBatchParts.h"
#include "luxir/util/Signal.h"
#include "luxir/reader/OrdinalReadObserver.h"

// The dictionary cursor only. Rounds and stored runs are in RetrievalRounds.cpp.

namespace luxir {

using namespace retrieval;

namespace {

[[gnu::cold]] void bindObservedBlock(TermsEnum& terms, TermsEnum::OrdinalBlock block, ReadView view,
                                     const ReadPart& part, uint64_t start, const OrdinalReadObserver& observer) {
  terms.bindBlock(block, view);
  observer(part.subrange(start, view.size()));
}

} // namespace

RetrievalBatch::Dictionary::Dictionary(RetrievalBatch& batch, MemPool& pool, PostingsReader& reader,
                                      const DecodedFieldRecord& field, size_t rows)
    : reader(reader), field(field), terms(pool, reader, field, TermsEnum::Exact()),
      pins(batch.req.readScope), entitled(pins.allowsResidentRead()),
      blockData(field.terms()->dictionaryBlocks()), offsetTable(field.termBlockOffsets()),
      blockPart(reader.core().part(blockData, PartKind::TERM_BLOCKS)),
      offsetPart(reader.core().part(offsetTable, PartKind::TERM_OFFSETS)),
      coldWholeDictionary(!batch.req.hasReadPinLimit() && demandWholeDictionary(blockData, offsetTable)),
      wholeOffsets(offsetTable.bytes <= WHOLE_OFFSETS_BYTES),
      coverChunks(2 * (uint32_t)std::clamp(std::min(rows, (size_t)field.termBlockCount()), (size_t)1, (size_t)64)),
      misses(&batch.scratch) {}

RetrievalBatch::Dictionary::~Dictionary() = default;

void RetrievalBatch::Dictionary::bindDictionaryViews(ReadView blocks, ReadView offsets) {
  auto* blockBytes = checkedView(blocks, blockData.bytes).data();
  auto* offsetBytes = checkedView(offsets, offsetTable.bytes).data();
  wholeBlocks = blockBytes;
  offsetData = offsetBytes;
  triedCover = true;
}

void RetrievalBatch::Dictionary::tryCover() {
  triedCover = true;
  auto& core = reader.core();
  if (!core.isCached(blockData) && !core.isCached(offsetTable)) {
    auto blocks = core.slice(blockData, PartKind::TERM_BLOCKS);
    auto offsets = core.slice(offsetTable, PartKind::TERM_OFFSETS);
    bindDictionaryViews(blocks, offsets);
    return;
  }
  if (!entitled) return;
  std::array ranges = {blockPart.whole(), offsetPart.whole()};
  if (!ResidentRead::fitsAdjacent(ranges[0], ranges[1], coverChunks)) return;
  cover.emplace(pins, ranges[0].file());
  auto views = cover->tryBindAdjacent(ranges[0], ranges[1]);
  if (!views) {
    cover.reset();
    return;
  }
  const auto& [blocks, offsets] = *views;
  bindDictionaryViews(ReadView(blocks.data(), blocks.size()), ReadView(offsets.data(), offsets.size()));
  if (Signal::observed()) [[unlikely]] {
    std::span<ReadRange> guarded(ranges);
    Signal::emit("retrievalDictionaryGuarded", &guarded);
  }
}

void RetrievalBatch::Dictionary::releaseCover() noexcept {
  if (!cover) return;
  terms.discardBlock();
  wholeBlocks = nullptr;
  offsetData = nullptr;
  lastAttemptedBlock = -1;
  attemptedExtent = {};
  cover.reset();
}

void RetrievalBatch::Dictionary::discardOnError() noexcept {
  if (cover) {
    releaseCover();
  } else {
    terms.discardBlock();
    lastAttemptedBlock = -1;
    attemptedExtent = {};
  }
}

[[gnu::noinline]] const char* RetrievalBatch::Dictionary::pinData(
    const ReadPart& part, uint64_t start, uint64_t bytes) {
  auto view = pins.tryPin(part.subrange(start, bytes));
  return view ? checkedView(*view, bytes).data() : nullptr;
}

[[gnu::always_inline]] inline const char* RetrievalBatch::Dictionary::exactData(
    const ReadPart& part, uint64_t start, uint64_t bytes) {
  if (headroom) return headroom.tryData(part, start, bytes);
  return pinData(part, start, bytes);
}

[[gnu::noinline]] void RetrievalBatch::Dictionary::selectExact() {
  if (wholeOffsets && offsetTable.bytes && !triedOffsets) {
    auto range = offsetPart.whole();
    if (auto view = pins.tryPin(range)) {
      auto* data = checkedView(*view, offsetTable.bytes).data();
      observeOrdinalRead([&] { return range; });
      offsetData = data;
    }
    triedOffsets = true;
  }
  auto& file = blockPart.whole().file();
  if (entitled && &file == &offsetPart.whole().file()) headroom = pins.headroomFile(file);
  choseExact = true;
}

[[gnu::noinline]] const char* RetrievalBatch::Dictionary::routeBlock(int32_t block, uint64_t firstBit) {
  if (wholeOffsets && !entitled) return nullptr;
  auto [start, bytes] = terms.offsetWindow(block, firstBit);
  auto* data = exactData(offsetPart, start, bytes);
  if (data) observeOrdinalRead([&] { return offsetPart.subrange(start, bytes); });
  return data;
}

void RetrievalBatch::Dictionary::seekCoveredBlock(int32_t ordinal, const char* blocks) {
  auto block = terms.blockForOrd(ordinal);
  auto [start, bytes] = terms.blockExtent(block.ordinal, offsetData, terms.offsetBit(block.ordinal));
  terms.bindBlock(block, ReadView(blocks + start, (size_t)bytes));
  terms.advanceOrdInBlock(ordinal);
}

bool RetrievalBatch::Dictionary::seekBlock(int32_t ordinal) {
  if (!choseExact) [[unlikely]] {
    if (!triedCover) tryCover();
    if (wholeBlocks) {
      seekCoveredBlock(ordinal, wholeBlocks);
      return true;
    }
    selectExact();
  }
  auto block = terms.blockForOrd(ordinal);
  if (block.ordinal == lastAttemptedBlock) return false;
  lastAttemptedBlock = block.ordinal;
  uint64_t firstBit = terms.offsetBit(block.ordinal);
  const char* offsets = offsetData;
  if (!offsets && offsetTable.bytes) [[unlikely]] {
    offsets = routeBlock(block.ordinal, firstBit);
    if (!offsets) {
      attemptedExtent = {};
      return false;
    }
    firstBit &= 7;
  }
  auto [start, bytes] = terms.blockExtent(block.ordinal, offsets, firstBit);
  auto* data = exactData(blockPart, start, bytes);
  if (!data) {
    attemptedExtent = {start, bytes};
    return false;
  }
  ReadView view(data, (size_t)bytes);
  if (auto* observer = ordinalReadObserver.load(std::memory_order_acquire)) [[unlikely]] {
    bindObservedBlock(terms, block, view, blockPart, start, *observer);
  } else {
    terms.bindBlock(block, view);
  }
  terms.advanceOrdInBlock(ordinal);
  return true;
}

void RetrievalBatch::defer(Dictionary& dict, int32_t ord, Destination dest) {
  dict.misses.push_back({&dict.reader, &dict.field, dict.lastAttemptedBlock, ord, dest, dict.attemptedExtent});
}

void RetrievalBatch::finish(Dictionary& dict) {
  dict.releaseCover();
  if (dict.misses.empty()) return;
  std::lock_guard lock(mutex);
  spills.push_back(std::move(dict.misses));
  deferred.store(true, std::memory_order_release);
}

} // namespace luxir
