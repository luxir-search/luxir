// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermsEnum.h"

#include <limits>
#include <stdexcept>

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
    throw std::out_of_range("term postings extent exceeds its run");
  }
  return run.subSlice((uint64_t) base + start, end - start);
}

} // namespace

void TermsEnum::bindRouting(ReadView offsets, ReadView trie) {
  checkView(offsets, termData ? termData->blockOffsets(numTermBlocks).bytes : 0);
  checkView(trie, termData ? termData->trieBytes : 0);
  blockOffsets = offsets.data();
  trieBase = trie.data();
}

TermsEnum::BlockPart TermsEnum::blockPart(int32_t blockOrdinal) const {
  if (!termData || blockOrdinal < 0 || blockOrdinal >= numTermBlocks) {
    throw std::out_of_range("term block ordinal exceeds its dictionary");
  }
  if (blockOffsetBits && !blockOffsets) throw std::logic_error("term offsets are not bound");
  uint64_t start = (uint64_t) blockOffset(blockOrdinal);
  uint64_t end = blockOrdinal + 1 < numTermBlocks
      ? (uint64_t) blockOffset(blockOrdinal + 1) : termData->dictionaryBytes;
  if (start >= end) throw std::out_of_range("term block offsets are not increasing");
  return {blockOrdinal, termData->dictionaryBlocks().subSlice(start, end - start)};
}

std::optional<TermsEnum::BlockPart> TermsEnum::seekPart(std::string_view target) const {
  if (!termData) return std::nullopt;
  if (termData->trieBytes && !trieBase) throw std::logic_error("term trie is not bound");
  TrieReader trie(trieBase, termData->trieRootOffset, numTermBlocks);
  return blockPart(trie.floorBlock(target));
}

bool TermsEnum::bindBlock(int32_t blockOrdinal, ReadView view, std::string_view target) {
  auto part = blockPart(blockOrdinal);
  checkView(view, part.slice.bytes);
  termBlockIndex = blockOrdinal;
  InputStream input(view.data(), view.data() + view.size());
  decodeTermBlock(input, view.data() + view.size());
  bool found = seekInBlock(target);
  sharedLen = 0;
  return found;
}

TermsEnum::PostingsFacts TermsEnum::postingsFacts() {
  assert(ordInBlock >= 0);
  decodePostings();
  auto docs = runExtent(run->docs, locOfDocsForTermBlock,
      ordInBlock == 0 ? 0 : docsEnds[(size_t) ordInBlock - 1], docsEnds[(size_t) ordInBlock]);
  field_parts::Slice positions;
  if (FieldType::hasPositions(flags)) {
    positions = runExtent(run->positions, locOfPositionsForTermBlock,
        posOffsets[(size_t) ordInBlock], posOffsets[(size_t) ordInBlock + 1]);
  }
  return {capturePostings<false>(), docs, positions};
}

TermsEnum::PostingsState TermsEnum::PostingsFacts::bindPostings(
    bool needDocs, bool needPositions, ReadView docsView, ReadView positionsView) const {
  checkView(docsView, needDocs ? docs.bytes : 0);
  checkView(positionsView, needPositions ? positions.bytes : 0);
  if (docs.bytes > (uint64_t) std::numeric_limits<int64_t>::max()
      || positions.bytes > (uint64_t) std::numeric_limits<int64_t>::max()) {
    throw std::out_of_range("term postings extent exceeds stream offset limit");
  }
  auto bound = state;
  bound.docIS = docsView.empty() ? InputStream() : InputStream(docsView.data(), docsView.data() + docsView.size());
  bound.posIS = positionsView.empty() ? InputStream() : InputStream(positionsView.data(), positionsView.data() + positionsView.size());
  bound.docsStart = 0;
  bound.docsEnd = (int64_t) docs.bytes;
  bound.posStart = 0;
  return bound;
}

void TermsEnum::discardBlock() noexcept {
  startingTerm = PackedTerm(nullptr);
  termBlockIndex = -1;
  ordInBlock = -1;
  maxOrdInBlock = -1;
  sharedLen = 0;
  currTerm.setSize(0);
  termHashes = prefixLens = suffixLens = suffixBlob = suffixCursor = metadataRuns = nullptr;
  docsSizeRun = packedBlocksRun = dfRun = ttfCodeRun = posOffRun = termImpactRun = pulsedRun = nullptr;
  impactCursor = nullptr;
  statsDecoded = postingsDecoded = metadataRunsParsed = false;
#ifndef NDEBUG
  blockLimit = nullptr;
#endif
}

} // namespace luxir
