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

std::string_view RetrievalBatch::Destination::convert(std::string_view term) const {
  return write ? write(term, *memory) : IpValueOutput(ValueOutputContext{std::string(source), *memory})(term);
}

RetrievalBatch::Dictionary::Dictionary(RetrievalBatch& batch, MemPool& pool, PostingsReader& reader,
                                      const DecodedFieldRecord& field, size_t rows)
    : reader(reader), field(field), terms(pool, reader, field, TermsEnum::Exact()),
      pins(batch.req.readScope), entitled(pins.allowsResidentRead()),
      blockData(field.terms()->dictionaryBlocks()), offsetTable(field.termBlockOffsets()),
      blockPart(reader.core().part(blockData, PartKind::TERM_BLOCKS)),
      offsetPart(reader.core().part(offsetTable, PartKind::TERM_OFFSETS)),
      coldWholeDictionary(!batch.req.hasReadPinLimit() && demandWholeDictionary(blockData, offsetTable)),
      wholeOffsets(retrieval::wholeOffsets(offsetPart.whole().file(), offsetTable)),
      coverChunks(2 * (uint32_t)std::clamp(std::min(rows, (size_t)field.termBlockCount()), (size_t)1, (size_t)64)),
      misses(&batch.scratch) {}

RetrievalBatch::Dictionary::~Dictionary() {
  if (offsetPin || blockPins) terms.discardBlock();
}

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
  cover.emplace();
  auto views = cover->openAndBindAdjacent(pins, ranges[0], ranges[1], coverChunks);
  if (!views) {
    cover.reset();
    return;
  }
  bindDictionaryViews((*views)[0], (*views)[1]);
  if (Signal::observed()) [[unlikely]] {
    std::span<ReadRange> guarded(ranges);
    Signal::emit("retrievalDictionaryGuarded", &guarded);
  }
}

void RetrievalBatch::Dictionary::releaseCover() noexcept {
  if (!cover && !itemRead && !offsetPin && !blockPins) return;
  terms.discardBlock();
  lastAttemptedBlock = -1;
  attemptedExtent = {};
  itemRead.reset();
  blockPins.reset();
  if (offsetPin || cover) offsetData = nullptr;
  offsetPin.reset();
  if (cover) {
    wholeBlocks = nullptr;
    cover.reset();
  }
}

[[gnu::noinline]] void RetrievalBatch::Dictionary::selectExact() {
  auto offsets = offsetPart.whole();
  if (wholeOffsets && offsetTable.bytes && !triedOffsets) {
    if (auto view = offsetPin.emplace().tryPin(pins, offsets)) {
      offsetData = checkedView(*view, offsetTable.bytes).data();
      observeOrdinalRead([&] { return offsets; });
    }
    triedOffsets = true;
  }
  auto& file = blockPart.whole().file();
  if (entitled && !blockPart.directlyMapped() && &file == &offsets.file()) itemRead.open(pins, file);
  choseExact = true;
}

[[gnu::noinline]] RetrievalBatch::BlockExtent RetrievalBatch::Dictionary::routeBlock(int32_t block, uint64_t firstBit) {
  if (wholeOffsets && !entitled) return {};
  auto [start, bytes] = terms.offsetWindow(block, firstBit);
  auto range = offsetPart.subrange(start, bytes);
  ReadScopeAccess::ScopedPin temporary;
  auto* data = itemRead.tryBindScoped(pins, temporary, offsetPart, start, bytes);
  if (!data) return {};
  observeOrdinalRead([&] { return range; });
  return terms.blockExtent(block, data, firstBit & 7);
}

[[gnu::noinline]] const char* RetrievalBatch::Dictionary::pinBlock(uint64_t start, uint64_t bytes) {
  auto& state = blockPins ? *blockPins : blockPins.emplace();
  auto& next = state.slots[state.current ^ 1];
  auto* data = itemRead.bindScoped(pins, next, blockPart, start, bytes);
  if (!data) return nullptr;
  // The next operation binds the new block. Preserve the old view on a miss.
  itemRead.reset();
  state.slots[state.current].reset();
  state.current ^= 1;
  return data;
}

bool RetrievalBatch::Dictionary::seekBlock(int32_t ordinal) {
  if (!choseExact) [[unlikely]] {
    if (!triedCover) tryCover();
    if (wholeBlocks) {
      terms.bindCoveredBlock(ordinal, wholeBlocks, offsetData);
      return true;
    }
    selectExact();
  }
  auto block = terms.blockForOrd(ordinal);
  if (block.ordinal == lastAttemptedBlock) return false;
  lastAttemptedBlock = block.ordinal;
  uint64_t firstBit = terms.offsetBit(block.ordinal);
  BlockExtent extent;
  if (!offsetData && offsetTable.bytes) [[unlikely]] {
    extent = routeBlock(block.ordinal, firstBit);
    if (!extent.bytes) {
      attemptedExtent = {};
      return false;
    }
  } else {
    extent = terms.blockExtent(block.ordinal, offsetData, firstBit);
  }
  auto [start, bytes] = extent;
  auto* data = itemRead.tryBindCurrent(blockPart, start, bytes);
  if (!data) {
    data = pinBlock(start, bytes);
  } else if (blockPins) [[unlikely]] {
    blockPins.reset();
  }
  if (!data) {
    attemptedExtent = extent;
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

RetrievalBatch::Miss RetrievalBatch::missingTerm(Dictionary& dict, int32_t ordinal, Destination destination) {
  return {&dict.reader, &dict.field, dict.lastAttemptedBlock, ordinal, destination, dict.attemptedExtent};
}

void RetrievalBatch::defer(Dictionary& dict, int32_t ord, Destination dest) {
  dict.misses.push_back(missingTerm(dict, ord, dest));
}

void RetrievalBatch::finish(Dictionary& dict) {
  dict.releaseCover();
  if (dict.misses.empty()) return;
  std::lock_guard lock(mutex);
  spills.push_back(std::move(dict.misses));
  deferred.store(true, std::memory_order_release);
}

} // namespace luxir
