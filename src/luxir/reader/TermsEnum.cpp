// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermsEnum.h"

#include <stdexcept>
#if defined(__AVX512BW__) && defined(__AVX512VL__)
#include <immintrin.h>
#endif
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/StorageReadError.h"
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
  if (windowed) {
    seekOrd(targetOrd);
    return;
  }
  if (targetOrd < startingOrd || targetOrd > startingOrd + maxOrdInBlock) {
    if (!blockOffsets && blockOffsetBits)
      blockOffsets = segmentCore.slice(termData->blockOffsets(numTermBlocks), PartKind::TERM_OFFSETS).data();
    auto target = blockForOrd((int32_t)targetOrd);
    auto part = blockPart(target.ordinal);
    discardBlock();
    if (block.window) {
      auto dictionary = termData->dictionaryBlocks();
      uint64_t start = part.slice.location.offset() - dictionary.location.offset();
      if (!block.pin || start < block.windowStart
          || start + part.slice.bytes > block.windowStart + block.windowed.size()) {
        auto bytes = std::min(dictionary.bytes - start, std::max(block.window, part.slice.bytes));
        block.windowed = {};
        block.windowed = block.pin.emplace().scope.pin(
            segmentCore.part(dictionary.subSlice(start, bytes), PartKind::TERM_BLOCKS).whole());
        block.windowStart = start;
      }
      block.bytes = block.windowed.subspan(start - block.windowStart, part.slice.bytes);
    } else {
      block.bytes = block.pin.emplace().scope.pin(segmentCore.part(part.slice, PartKind::TERM_BLOCKS).whole());
    }
    bindBlock(target, block.bytes);
  }
  seekOrdInBoundBlock(targetOrd);
}

void TermsEnum::checkWindow(const DictionaryView& supplied) const {
  if (supplied.firstBlock < 0 || supplied.firstBlock >= supplied.endBlock
      || supplied.endBlock > numTermBlocks || supplied.interval.whole()
      || supplied.blockOrigin > termData->dictionaryBytes
      || supplied.blocks.empty()
      || supplied.blocks.size() > termData->dictionaryBytes - supplied.blockOrigin) {
    throw std::out_of_range("invalid dictionary window");
  }
  const auto& layout = supplied.offsetWindow;
  auto expected = LinearPack::window(numTermBlocks, supplied.firstBlock,
      std::min<int64_t>(numTermBlocks, (int64_t)supplied.endBlock + 1), blockOffsetBits);
  if (layout.first != expected.first || layout.end != expected.end || layout.bits != expected.bits
      || layout.offset != expected.offset || layout.firstBit != expected.firstBit || layout.bytes != expected.bytes) {
    throw std::out_of_range("invalid dictionary window offsets");
  }
  auto offsets = layout.bind(supplied.offsets);
  auto start = offsets.select64(supplied.firstBlock);
  auto end = supplied.endBlock == numTermBlocks ? termData->dictionaryBytes : offsets.select64(supplied.endBlock);
  if (start != supplied.blockOrigin || end != supplied.blockOrigin + supplied.blocks.size()) {
    invalidBlockOffsets();
  }
}

void TermsEnum::bindDictionary(const DictionaryView& supplied) {
  if (!termData) throw std::logic_error("dictionary view requires a term field");
  if (termBlockIndex >= 0) discardBlock();
  auto body = supplied.blocks;
  if (!supplied.pieces.empty()) {
    int32_t end = 0;
    std::optional<std::string_view> upper;
    for (const auto& piece : supplied.pieces) {
      checkWindow(piece);
      if (!piece.interval.lower || piece.firstBlock < end
          || (end && (!upper || *upper >= *piece.interval.lower))) {
        throw std::out_of_range("unordered dictionary cover");
      }
      end = piece.endBlock;
      upper = piece.interval.upper;
    }
    window = &supplied;
    windowed = true;
    body = supplied.pieces.front().blocks;
  } else if (supplied.endBlock) {
    checkWindow(supplied);
    window = &supplied;
    windowed = true;
  } else {
    checkView(supplied.blocks, termData->dictionaryBytes);
    windowed = false;
    bindRouting(supplied.offsets, supplied.trie);
  }
  termsIS = InputStream(body.data(), body.data() + body.size());
}

const TermsEnum::DictionaryView& TermsEnum::pieceForBlock(int32_t block) const {
  if (window->pieces.empty()) return *window;
  auto pieces = window->pieces;
  auto i = screaming::gallopLowerBound(0, (int64_t)pieces.size(), (int64_t)block + 1,
      [&](int64_t at) { return (int64_t)pieces[at].firstBlock; });
  if (!i) throw std::out_of_range("term block before supplied dictionary cover");
  return pieces[i - 1];
}

ReadView TermsEnum::windowBlock(int32_t block) const {
  return windowBlock(pieceForBlock(block), block);
}

ReadView TermsEnum::windowBlock(const DictionaryView& piece, int32_t block) const {
  if (block < piece.firstBlock || block >= piece.endBlock) {
    throw std::out_of_range("term block outside supplied dictionary window");
  }
  auto& layout = piece.offsetWindow;
  auto firstBit = layout.firstBit + (block - layout.first) * blockOffsetBits;
  auto extent = blockExtent(block, piece.offsets.data(), firstBit);
  if (extent.start < piece.blockOrigin
      || extent.start + extent.bytes - piece.blockOrigin > piece.blocks.size()) {
    invalidBlockOffsets();
  }
  return piece.blocks.subspan(extent.start - piece.blockOrigin, extent.bytes);
}

PackedTerm TermsEnum::windowFirstTerm(int32_t block) const {
  auto view = windowBlock(block);
  InputStream input(view.data(), view.data() + view.size());
  return input.checkedPackedTerm();
}

void TermsEnum::readWindowBlock() {
  const auto& piece = pieceForBlock(termBlockIndex);
  auto view = windowBlock(piece, termBlockIndex);
  if (!window->pieces.empty()) termsIS = InputStream(piece.blocks.data(), piece.blocks.data() + piece.blocks.size());
  InputStream input(view.data(), view.data() + view.size());
  decodeTermBlock<true>(input, view.data() + view.size());
}

void TermsEnum::seekWindowBlock(std::string_view target) {
  const auto* piece = window;
  if (!window->pieces.empty()) {
    auto pieces = window->pieces;
    auto next = std::ranges::upper_bound(pieces, target, {},
        [](const auto& item) { return *item.interval.lower; });
    if (next == pieces.begin()) throw std::out_of_range("term seek before supplied dictionary cover");
    piece = &*std::prev(next);
  }
  if (!piece->interval.permitsSeek(target)) {
    throw std::out_of_range("term seek outside supplied dictionary interval");
  }
  auto first = piece->firstBlock;
  auto keyAt = [&](int64_t block) {
    auto view = windowBlock(*piece, (int32_t)block);
    InputStream input(view.data(), view.data() + view.size());
    return (std::string_view)input.checkedPackedTerm();
  };
  if (termBlockIndex > first && termBlockIndex < piece->endBlock && keyAt(termBlockIndex) <= target) {
    first = termBlockIndex;
  }
  auto block = (int32_t)screaming::gallopLowerBound(first, piece->endBlock, target, keyAt);
  if (block != first && (block == piece->endBlock || keyAt(block) != target)) --block;
  termBlockIndex = block;
  readWindowBlock();
}

void TermsEnum::bindRouting(ReadView offsets, ReadView trie) {
  bindBlockOffsets(offsets);
  bindTrie(trie);
}

void TermsEnum::bindBlockOffsets(ReadView offsets) {
  if (windowed) throw std::logic_error("term offsets are already supplied by the dictionary window");
  checkView(offsets, termData ? termData->blockOffsets(numTermBlocks).bytes : 0);
  blockOffsets = offsets.data();
}

TermsEnum::Scan::Scan(const TermsEnum& terms, uint64_t blockWindow)
    : offsets(terms.segmentCore.part(terms.termData->blockOffsets(terms.numTermBlocks), PartKind::TERM_OFFSETS)),
      blocks(terms.segmentCore.part(terms.termData->dictionaryBlocks(), PartKind::TERM_BLOCKS)),
      width(blockWindow),
      direct(ReadAdvice::isDirect(offsets.part.whole().file()) && ReadAdvice::isDirect(blocks.part.whole().file())) {}

void TermsEnum::Scan::Window::reset() {
  view = {};
  owner.reset();
}

void TermsEnum::Scan::Window::pin(uint64_t offset, uint64_t count) {
  reset();
  view = owner.emplace().scope.pin(part.subrange(offset, count));
  start = offset;
}

bool TermsEnum::Scan::Window::covers(uint64_t offset, uint64_t count) const {
  return offset >= start && offset - start <= view.size() && count <= view.size() - (offset - start);
}

void TermsEnum::Scan::Window::advise(ReadRound& round, uint64_t offset, uint64_t count) {
  if (!count || offset >= size) return;
  auto end = offset + std::min(count, size - offset);
  auto first = std::max(offset, advised);
  if (first >= end) return;
  round.advise(part.subrange(first, end - first));
  advised = end;
}

uint64_t TermsEnum::Scan::offsetWidth() const {
  return width ? std::clamp<uint64_t>(width / 16, 64, 64 << 10) : 0;
}

void TermsEnum::Scan::adviseFirst(ReadRound& round) {
  if (direct) return;
  offsets.advise(round, 0, offsetWidth());
  blocks.advise(round, 0, width);
}

TermsEnum::BlockExtent TermsEnum::Scan::refill(TermsEnum& terms, int32_t ordinal, uint64_t offset, uint64_t count) {
  blocks.reset();
  for (;;) {
    try {
      if (!offsets.covers(offset, count)) {
        offsets.pin(offset, std::min(offsets.size - offset, std::max(count, offsetWidth())));
      }

      auto bit = terms.offsetBit(ordinal) - offsets.start * 8;
      auto extent = terms.blockExtent(ordinal, offsets.view.data(), bit);
      pastBlock = ordinal + 1;
      auto end = extent.start + extent.bytes;
      if (width && terms.blockOffsetBits && pastBlock < terms.numTermBlocks) {
        auto readable = (int64_t)((offsets.start + offsets.view.size()) * 8 / terms.blockOffsetBits);
        // The last sentinel is the dictionary length, so it needs no packed entry.
        int64_t last = readable >= terms.numTermBlocks ? terms.numTermBlocks : readable - 1;
        auto startAt = [&](int64_t block) {
          if (block == terms.numTermBlocks) return blocks.size;
          return LinearPack::select64AtBit(offsets.view.data(), terms.offsetBit(block) - offsets.start * 8,
                                           terms.blockOffsetMask);
        };
        auto limit = extent.start + std::min(width, blocks.size - extent.start);
        if (end <= limit && last > pastBlock) {
          pastBlock = (int32_t)(screaming::gallopLowerBound((int64_t)pastBlock + 1, last + 1, limit + 1, startAt) - 1);
          end = startAt(pastBlock);
          if (end < extent.start + extent.bytes || end > limit) terms.invalidBlockOffsets();
        }
      }
      if (!width) offsets.reset();
      blocks.pin(extent.start, end - extent.start);
      return extent;
    } catch (const CacheMemoryLimitError&) {
      if (!width) throw;
      // Other scans can claim the space after this build planned its windows.
      width = 0;
      offsets.reset();
    }
  }
}

void TermsEnum::Scan::adviseNext(const TermsEnum& terms) {
  auto end = blocks.start + blocks.view.size();
  auto [offset, bytes] = terms.offsetWindow(pastBlock, terms.offsetBit(pastBlock));
  if (blocks.advised >= end + std::min(width, blocks.size - end) &&
      offsets.advised >= offset + std::min(offsetWidth(), offsets.size - offset)) return;
  try {
    OperationReadScope reads;
    ReadRound round(reads.scope);
    if (!offsets.covers(offset, bytes) || offsets.start + offsets.view.size() < offsets.size) {
      offsets.advise(round, offset, offsetWidth());
    }
    blocks.advise(round, end, width);
    round.submit();
  } catch (const std::bad_alloc&) { /* Advice is optional. */ }
}

void TermsEnum::Scan::load(TermsEnum& terms, int32_t ordinal) {
  if (terms.windowed) [[unlikely]] {
    terms.termBlockIndex = ordinal;
    terms.readWindowBlock();
    return;
  }
  if (direct) {
    if (!pastBlock) {
      offsets.pin(0, offsets.size);
      blocks.pin(0, blocks.size);
      terms.blockOffsets = offsets.view.data();
      terms.termsIS = InputStream(blocks.view.data(), blocks.view.data() + blocks.view.size());
      pastBlock = terms.numTermBlocks;
    }
    terms.termBlockIndex = ordinal;
    terms.readTermBlock();
    return;
  }
  auto bit = terms.offsetBit(ordinal);
  auto extent = [&] {
    // Without a window refill releases the offsets, so a reload reads them again.
    if (width && ordinal < pastBlock) return terms.blockExtent(ordinal, offsets.view.data(), bit - offsets.start * 8);
    auto [offset, count] = terms.offsetWindow(ordinal, bit);
    return refill(terms, ordinal, offset, count);
  }();
  if (!blocks.covers(extent.start, extent.bytes)) terms.invalidBlockOffsets();
  auto relative = extent.start - blocks.start;
  if (width && pastBlock < terms.numTermBlocks && relative + extent.bytes >= blocks.view.size() / 2) {
    adviseNext(terms);
  }
  auto part = terms.termData->dictionaryBlocks().subSlice(extent.start, extent.bytes);
  terms.bindBlock({ordinal, part}, ReadView(blocks.view.data() + relative, (size_t)extent.bytes));
}

void TermsEnum::bindTrie(ReadView trie) {
  if (windowed) throw std::logic_error("a dictionary window has no trie");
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
  if (windowed) {
    const auto& piece = pieceForBlock(blockOrdinal);
    auto view = windowBlock(piece, blockOrdinal);
    auto start = piece.blockOrigin + (uint64_t)(view.data() - piece.blocks.data());
    return {blockOrdinal, termData->dictionaryBlocks().subSlice(start, view.size())};
  }
  if (blockOffsetBits && !blockOffsets) throw std::logic_error("term offsets are not bound");
  uint64_t start = (uint64_t) blockOffset(blockOrdinal);
  uint64_t end = blockOrdinal + 1 < numTermBlocks
      ? (uint64_t) blockOffset(blockOrdinal + 1) : termData->dictionaryBytes;
  return checkedBlockPart(blockOrdinal, start, end);
}

int32_t TermsEnum::routeBlock(std::string_view target) const {
  if (windowed) throw std::logic_error("a dictionary window has no trie");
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

size_t TermsEnum::bindGuideBlock(int32_t blockOrdinal, ReadView remaining) {
  if (remaining.empty() || blockOrdinal < 0 || blockOrdinal >= numTermBlocks) {
    throw SegmentCorruptError("term directory block outside dictionary");
  }
  termBlockIndex = blockOrdinal;
  InputStream input(remaining.data(), remaining.data() + remaining.size());
  decodeTermBlock<true>(input, remaining.data() + remaining.size());
  if (blockPrefixLen > startingTerm.size() || (pulsedMask & ~validPulsedMask())) {
    throw SegmentCorruptError("invalid term dictionary block header");
  }
  parseMetadataRunsSlow<true>();
  blockLimit = pulsedRun + pulsedRunLen;
  return (size_t)(blockLimit - remaining.data());
}

field_parts::Slice TermsEnum::currentDocsSlice() {
  assert(ordInBlock >= 0);
  decodePostings();
  return runExtent(run->docs, locOfDocsForTermBlock,
      ordInBlock == 0 ? 0 : docsEnds[(size_t) ordInBlock - 1], docsEnds[(size_t) ordInBlock]);
}

std::optional<ReadRange> TermsEnum::cachedDocsRange() {
  if (!run->docs.bytes || !segmentCore.isCached(run->docs)) return {};
  auto part = currentDocsSlice();
  if (!part.bytes) return {};
  return segmentCore.part(part, PartKind::DOCS).whole();
}

TermsEnum::PostingsState TermsEnum::singleDocsState(std::optional<ReadScope>& loan) {
  loan.reset();
  if (!run->docs.bytes || !segmentCore.isCached(run->docs)) return docsState();
  PostingsFacts facts;
  facts.docs = currentDocsSlice();
  facts.state = capturePostings<false, false>();
  if (facts.docs.bytes) {
    auto* scope = currentReadScope();
    if (!scope) throw std::logic_error("cached docs lookup requires a bound ReadScope");
    loan.emplace(ReadScope::Stage{}, *scope);
    facts.bindDocs(loan->pin(segmentCore.part(facts.docs, PartKind::DOCS).whole()));
  }
  return facts.state;
}

void TermsEnum::postingsFacts(PostingsFacts& result) {
  auto docs = currentDocsSlice();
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

TermsEnum::DocsPoint TermsEnum::docsPoint(bool after) {
  decodePostings();
  int32_t index = ordInBlock - !after;
  auto end = index < 0 ? 0 : docsEnds[(size_t)index];
  auto part = runExtent(run->docs, locOfDocsForTermBlock, end, end);
  return {run, part.location.offset() - run->docs.location.offset()};
}

TermsEnum::DocsPoint TermsEnum::docsBlockPoint(int32_t block, bool after) {
  termBlockIndex = block;
  readTermBlock();
  if (after) ordInBlock = maxOrdInBlock;
  return docsPoint(after);
}

void TermsEnum::acquireWholeDocs() {
  runDocs = streamThrough(run->docs, PartKind::DOCS);
  docsOrigin = 0;
  docsHeldBytes = run->docs.bytes;
}

void TermsEnum::acquireDocs(int64_t start, int64_t end) {
  if (start < 0 || end <= start || (uint64_t)end > run->docs.bytes) {
    throw SegmentCorruptError("term docs extent exceeds its run");
  }
  if (docsDemand != nullptr) {
    const auto spans = docsDemand->spans;
    size_t i = (size_t)screaming::gallopLowerBound(0, (int64_t)spans.size(),
        std::pair(run, (uint64_t)end), [&](int64_t at) {
          return std::pair(spans[(size_t)at].run, spans[(size_t)at].end);
        });
    if (i < spans.size() && spans[i].run == run && spans[i].first <= (uint64_t)start) {
      auto views = docsDemand->views;
      if (views[i].empty()) {
        auto* scope = currentReadScope();
        if (!scope) throw std::logic_error("cached docs scan requires a bound ReadScope");
        size_t first = 0, past = spans.size();
        if (docsDemand->runOnly) {
          auto runAt = [&](int64_t at) { return spans[(size_t)at].run; };
          first = (size_t)screaming::gallopLowerBound(0, (int64_t)i, run, runAt);
          past = (size_t)screaming::gallopLowerBound((int64_t)i + 1, (int64_t)past, run + 1, runAt);
        }
        auto rangeAt = [&](size_t slot) {
          return segmentCore.part(spans[slot].slice(), PartKind::DOCS).whole();
        };
        // Advice can finish before demand. Pin the resident spans directly;
        // if residency changes underneath us, the round still settles them.
        size_t next = first;
        for (; next < past; ++next) {
          auto range = rangeAt(next);
          if (!ReadAdvice::resident(range)) break;
          auto view = scope->tryPin(range);
          if (!view) break;
          views[next] = *view;
        }
        if (next < past) {
          ReadRound round(*scope);
          for (size_t slot = next; slot < past; ++slot) round.require(rangeAt(slot));
          round.submit();
          round.wait();
          for (size_t slot = next; slot < past; ++slot) {
            if (!round.ok(slot - next)) std::rethrow_exception(round.error(slot - next));
          }
          for (size_t slot = next; slot < past; ++slot) views[slot] = round.view(slot - next);
          round.adopt();
        }
      }
      const auto view = views[i];
      runDocs = InputStream(view.data(), view.data() + view.size());
      docsOrigin = (int64_t)spans[i].first;
      docsHeldBytes = view.size();
      return;
    }
    assert(false && "docs scan escaped its planned spans");
  }
  acquireWholeDocs();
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
