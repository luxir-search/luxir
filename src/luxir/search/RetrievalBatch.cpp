// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalBatch.h"

#include "EmitDocs.h"
#include "RetrievalBatchParts.h"

// The dictionary cursor only. Rounds and stored runs are in RetrievalRounds.cpp.

namespace luxir {

using namespace retrieval;

RetrievalBatch::Dictionary::Dictionary(RetrievalBatch& batch, MemPool& pool, PostingsReader& reader,
                                      const DecodedFieldRecord& field)
    : reader(reader), field(field), terms(pool, reader, field, TermsEnum::Exact()),
      pins(batch.req.readScope), blockData(field.terms()->dictionaryBlocks()), offsetTable(field.termBlockOffsets()),
      blockPart(reader.core().part(blockData, PartKind::TERM_BLOCKS)),
      offsetPart(reader.core().part(offsetTable, PartKind::TERM_OFFSETS)),
      wholeDictionary(!batch.req.hasReadPinLimit() && readWholeDictionary(blockData, offsetTable)),
      wholeOffsets(offsetTable.bytes <= WHOLE_OFFSETS_BYTES),
      misses(&batch.scratch) {}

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

} // namespace luxir
