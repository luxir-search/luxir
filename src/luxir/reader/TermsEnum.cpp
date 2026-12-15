// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermsEnum.h"

#include <stdexcept>
#include "luxir/util/luxir_util.h"

namespace luxir {
namespace {

void checkView(ReadView view, uint64_t bytes) {
  if (view.size() != bytes || (bytes && !view.data())) {
    throw std::out_of_range("term view does not match its extent");
  }
}

field_parts::Slice runExtent(field_parts::Slice run, int64_t base, uint64_t start, uint64_t end) {
  if (base < 0 || end < start || (uint64_t) base > run.bytes
      || end > run.bytes - (uint64_t) base
      || end > (uint64_t) INT64_MAX - (uint64_t) base) {
    throw TermsEnum::InvalidPostingsExtent("term postings extent exceeds its run");
  }
  return run.subSlice((uint64_t) base + start, end - start);
}

} // namespace

void TermsEnum::bindCoveredBlock(int32_t ordinal, const char* blocks, const char* offsets) {
  auto block = blockForOrd(ordinal);
  auto [start, bytes] = blockExtent(block.ordinal, offsets, offsetBit(block.ordinal));
  bindBlock(block, ReadView(blocks + start, (size_t)bytes));
  advanceOrdInBlock(ordinal);
}

void TermsEnum::seekOrd(int64_t targetOrd, OrdinalCursor& block) {
  if (targetOrd < 0 || targetOrd >= totals.numTerms) throw SegmentCorruptError("column ordinal exceeds dictionary");
  if (targetOrd < startingOrd || targetOrd > startingOrd + maxOrdInBlock) {
    if (!blockOffsets && blockOffsetBits)
      blockOffsets = segmentCore.slice(termData->blockOffsets(numTermBlocks), PartKind::TERM_OFFSETS).data();
    auto target = blockForOrd((int32_t)targetOrd);
    auto part = blockPart(target.ordinal);
    discardBlock();
    block.bytes = block.pin.emplace().scope.pin(segmentCore.part(part.slice, PartKind::TERM_BLOCKS).whole());
    bindBlock(target, block.bytes);
  } else if (targetOrd < ord()) {
    InputStream input(block.bytes.data(), block.bytes.data() + block.bytes.size());
    decodeTermBlock(input, block.bytes.data() + block.bytes.size());
  }
  seekOrd(targetOrd);
}

void TermsEnum::bindRouting(ReadView offsets, ReadView trie) {
  checkView(offsets, termData ? termData->blockOffsets(numTermBlocks).bytes : 0);
  checkView(trie, termData ? termData->trieBytes : 0);
  blockOffsets = offsets.data();
  trieBase = trie.data();
}

const field_parts::TermRun* TermsEnum::checkedRunForOrd(int32_t targetOrd) const {
  if (targetOrd < 0 || targetOrd >= totals.numTerms) {
    throw SegmentCorruptError("column ordinal exceeds its dictionary");
  }
  return runForOrd(targetOrd, run);
}

void TermsEnum::invalidBlockOffsets() {
  throw SegmentCorruptError("invalid term block offsets");
}

void TermsEnum::checkBlockOrdinal(int32_t blockOrdinal) const {
  if (!termData || blockOrdinal < 0 || blockOrdinal >= numTermBlocks) {
    throw std::out_of_range("term block ordinal exceeds its dictionary");
  }
}

TermsEnum::BlockPart TermsEnum::checkedBlockPart(int32_t blockOrdinal, uint64_t start, uint64_t end) const {
  checkBlockExtent(blockOrdinal, start, end);
  return {blockOrdinal, termData->dictionaryBlocks().subSlice(start, end - start)};
}

TermsEnum::BlockPart TermsEnum::blockPart(int32_t blockOrdinal) const {
  checkBlockOrdinal(blockOrdinal);
  if (blockOffsetBits && !blockOffsets) throw std::logic_error("term offsets are not bound");
  uint64_t start = (uint64_t) blockOffset(blockOrdinal);
  uint64_t end = blockOrdinal + 1 < numTermBlocks
      ? (uint64_t) blockOffset(blockOrdinal + 1) : termData->dictionaryBytes;
  return checkedBlockPart(blockOrdinal, start, end);
}

int32_t TermsEnum::routeBlock(std::string_view target) const {
  if (termData->trieBytes && !trieBase) throw std::logic_error("term trie is not bound");
  TrieReader trie(trieBase, termData->trieRootOffset, numTermBlocks);
  return trie.floorBlock(target);
}

void TermsEnum::bindBlock(const BlockPart& part, ReadView view) {
  if (!termData || part.ordinal < 0 || part.ordinal >= numTermBlocks) {
    throw std::out_of_range("term block ordinal exceeds its dictionary");
  }
  checkView(view, part.slice.bytes);
  termBlockIndex = part.ordinal;
  InputStream input(view.data(), view.data() + view.size());
  decodeTermBlock(input, view.data() + view.size());
}

void TermsEnum::postingsFacts(PostingsFacts& result) {
  assert(ordInBlock >= 0);
  decodePostings();
  auto docs = runExtent(run->docs, locOfDocsForTermBlock,
      ordInBlock == 0 ? 0 : docsEnds[(size_t) ordInBlock - 1], docsEnds[(size_t) ordInBlock]);
  field_parts::Slice positions;
  if (FieldType::hasPositions(flags)) {
    positions = runExtent(run->positions, locOfPositionsForTermBlock,
        posOffsets[(size_t) ordInBlock], posOffsets[(size_t) ordInBlock + 1]);
  }
  // Publish all three only after the capture succeeds.
  result.state = capturePostings<false>();
  result.docs = docs;
  result.positions = positions;
}

void TermsEnum::PostingsFacts::bindDocs(ReadView view) {
  checkView(view, docs.bytes);
  state.docIS = view.empty() ? InputStream() : InputStream(view.data(), view.data() + view.size());
  state.docsStart = 0;
  state.docsEnd = (int64_t)docs.bytes;
}

void TermsEnum::PostingsFacts::bindPositions(ReadView view) {
  checkView(view, positions.bytes);
  state.posIS = view.empty() ? InputStream() : InputStream(view.data(), view.data() + view.size());
  state.posStart = 0;
}

void TermsEnum::discardBlock() noexcept {
  startingTerm = PackedTerm(nullptr);
  termBlockIndex = -1;
  ordInBlock = -1;
  maxOrdInBlock = -1;
  sharedLen = 0;
  currTerm.setSize(0);
  termHashes = prefixLens = suffixLens = suffixBlob = suffixCursor = metadataRuns = nullptr;
  docsSizeRun = packedBlocksRun = groupFrontierRun = dfRun = ttfCodeRun = posOffRun = termImpactRun = pulsedRun = nullptr;
  impactCursor = nullptr;
  statsDecoded = postingsDecoded = metadataRunsParsed = false;
  blockLimit = nullptr;
}

} // namespace luxir
