// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermsEnum.h"

#include <stdexcept>
#if defined(__AVX512BW__) && defined(__AVX512VL__)
#include <immintrin.h>
#endif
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

void TermsEnum::bindUnprovedOrdinalBlock(ReadView blocks, const char* offsets, BoundedOrdinals::Block& proof) {
  uint64_t start = 0;
  uint64_t end = blocks.size();
  if (blockOffsetBits) {
    auto firstBit = offsetBit(termBlockIndex);
    start = LinearPack::select64AtBit(offsets, firstBit, blockOffsetMask);
    if (termBlockIndex + 1 < numTermBlocks) {
      end = LinearPack::select64AtBit(offsets, firstBit + blockOffsetBits, blockOffsetMask);
    }
  }
  if (start >= end || end > blocks.size()) [[unlikely]] invalidBlockOffsets();
  InputStream input(blocks.data() + start, blocks.data() + end);
  decodeTermBlock<true>(input, blocks.data() + end);
  if (proof.through < 0) {
    proof.through = 0;
    return;
  }
  // Keep the parsed header once this block survives a switch and is used again.
  proof.header = {startingTerm, termHashes, prefixLens, suffixLens, suffixBlob, metadataRuns, blockLimit,
                  startingOrd, locOfDocsForTermBlock, locOfPositionsForTermBlock, maxOrdInBlock,
                  pulsedMask, suffixBytesTotal, blockPrefixLen};
}

template<bool Check>
void TermsEnum::advanceLocalOrd(int32_t local) {
  assert(ordInBlock <= local && local <= maxOrdInBlock);
  const int32_t first = ordInBlock;
  if (local == first) return;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
  uint32_t count = (uint32_t)(local - first);
  if (count >= 8) {
    auto lanes = (__mmask32)((1u << count) - 1);
    auto* prefixes = prefixLens + first;
    auto* suffixes = suffixLens + first;
    auto prefix = _mm256_maskz_loadu_epi8(lanes, prefixes);
    auto suffix = _mm256_maskz_loadu_epi8(lanes, suffixes);
    auto zero = _mm256_setzero_si256();
    auto sumBytes = [zero](__m256i values) {
      auto sums = _mm256_sad_epu8(values, zero);
      auto halves = _mm_add_epi64(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
      return (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(halves, _mm_srli_si128(halves, 8)));
    };
    uint32_t bytes = sumBytes(suffix);
    if constexpr (Check) {
      uint32_t firstLength = currTerm.size() - blockPrefixLen;
      auto lengths = _mm256_add_epi8(prefix, suffix);
      // Shift the factored lengths up a lane, including across the 128-bit boundary.
      auto previous = _mm256_alignr_epi8(lengths, _mm256_permute2x128_si256(lengths, lengths, 0x08), 15);
      previous = _mm256_mask_set1_epi8(previous, 1, (char)firstLength);
      auto maxLength = _mm256_set1_epi8((char)(PackedTerm::MAX_LEN - blockPrefixLen));
      auto available = _mm256_subs_epu8(maxLength, prefix);
      uint32_t bad = _mm256_mask_cmpgt_epu8_mask(lanes, prefix, previous)
                   | _mm256_mask_cmpgt_epu8_mask(lanes, suffix, available)
                   | _mm256_mask_cmpgt_epu8_mask(lanes, prefix, maxLength);
      if (firstLength > PackedTerm::MAX_LEN || bad ||
          bytes > (uint64_t)(metadataRuns - suffixCursor)) [[unlikely]] {
        throw SegmentCorruptError("term length exceeds its view");
      }
    }

    // Find each previous writer of the prefix, then copy only its surviving bytes.
    auto* blob = suffixCursor;
    auto* term = (char*)currTerm.data() + blockPrefixLen;
    uint32_t needed = (uint8_t)prefixes[count - 1];
    uint32_t lastBytes = (uint8_t)suffixes[count - 1];
    suffixCursor += bytes;
    copyIntoTerm(term + needed, suffixCursor - lastBytes, lastBytes);
    currTerm.setSize(blockPrefixLen + needed + lastBytes);

    auto earlier = (__mmask32)(lanes >> 1);
    while (uint32_t writes = _mm256_mask_cmplt_epu8_mask(earlier, prefix, _mm256_set1_epi8((char)needed))) {
      uint32_t index = std::bit_width(writes) - 1;
      earlier = (__mmask32)((1u << index) - 1);
      auto* src = blob + sumBytes(_mm256_maskz_mov_epi8(earlier, suffix));
      uint32_t kept = (uint8_t)prefixes[index];
      uint32_t length = needed - kept;
      if (length <= COPY_SLACK) {
        auto mask = (__mmask16)((1u << length) - 1);
        _mm_mask_storeu_epi8(term + kept, mask, _mm_maskz_loadu_epi8(mask, src));
      } else {
        memcpy(term + kept, src, length);
      }
      needed = kept;
    }
    ordInBlock = local;
    sharedLen = 0;
    return;
  }
#endif
  uint32_t total = 0;
  uint32_t previous = currTerm.size();
  uint32_t bad = 0;
  for (int32_t i = first; i < local; ++i) {
    uint32_t bytes = (uint8_t)suffixLens[i];
    total += bytes;
    if constexpr (Check) {
      uint32_t retained = blockPrefixLen + (uint8_t)prefixLens[i];
      uint32_t length = retained + bytes;
      bad |= (previous - retained) | (PackedTerm::MAX_LEN - length);
      previous = length;
    }
  }
  if constexpr (Check) {
    if ((bad >> 31) || total > (uint64_t)(metadataRuns - suffixCursor)) [[unlikely]] {
      throw SegmentCorruptError("term length exceeds its view");
    }
  }

  // Restore from right to left. A suffix contributes only when it begins
  // before the part already restored. Each earlier copy stops at that part.
  auto* term = (char*)currTerm.data() + blockPrefixLen;
  auto* end = suffixCursor + total;
  uint32_t needed = (uint8_t)prefixLens[local - 1];
  uint32_t bytes = (uint8_t)suffixLens[local - 1];
  auto* source = end - bytes;
  copyIntoTerm(term + needed, source, bytes);
  currTerm.setSize(blockPrefixLen + needed + bytes);

  for (int32_t i = local - 2; i >= first && needed; --i) {
    source -= (uint8_t)suffixLens[i];
    uint32_t retained = (uint8_t)prefixLens[i];
    if (retained < needed) {
      memcpy(term + retained, source, needed - retained);
      needed = retained;
    }
  }
  suffixCursor = end;
  ordInBlock = local;
  sharedLen = 0;
}

template void TermsEnum::advanceLocalOrd<true>(int32_t local);
template void TermsEnum::advanceLocalOrd<false>(int32_t local);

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
  }
  seekOrdInBoundBlock(targetOrd);
}

void TermsEnum::bindRouting(ReadView offsets, ReadView trie) {
  bindBlockOffsets(offsets);
  bindTrie(trie);
}

void TermsEnum::bindBlockOffsets(ReadView offsets) {
  checkView(offsets, termData ? termData->blockOffsets(numTermBlocks).bytes : 0);
  blockOffsets = offsets.data();
}

void TermsEnum::bindTrie(ReadView trie) {
  checkView(trie, termData ? termData->trieBytes : 0);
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
