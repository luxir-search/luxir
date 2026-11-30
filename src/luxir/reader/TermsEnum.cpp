// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermsEnum.h"

#include <limits>
#include <atomic>
#include <stdexcept>
#include "luxir/store/ReadRound.h"
#include "luxir/util/luxir_util.h"

namespace luxir {
namespace {

std::atomic<uint64_t> smallDictionaryBytes = TermsEnum::SMALL_DICTIONARY_BYTES;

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

uint64_t TermsEnum::setSmallDictionaryBytesForTests(uint64_t bytes) {
  return smallDictionaryBytes.exchange(bytes);
}

std::optional<TermsEnum::PostingsFacts> TermsEnum::lookupExact(
    std::string_view target, ReadScope& scope, MemPool& pool) {
  if (!termData) return std::nullopt;
  skipCount(SkipStats::termDictionarySeeks);
  std::array<SegmentCore::TypedSlice, 2> routing;
  size_t index = 0;
  routingParts([&](auto part, auto kind) { routing[index++] = {part, kind}; });
  std::array<ReadView, 2> navigation;
  std::optional<ReadRound> round;
  std::optional<size_t> dictionarySlot;
  auto dictionary = termData->dictionaryBlocks();
  if (!segmentCore.tryAdjacentSlices(scope, routing, navigation)) {
    round.emplace(scope);
    std::array<size_t, 2> slots;
    for (size_t i = 0; i < routing.size(); ++i) {
      slots[i] = round->require(segmentCore.part(routing[i].slice, routing[i].kind).whole());
    }
    if (dictionary.bytes <= smallDictionaryBytes.load(std::memory_order_relaxed)) {
      dictionarySlot = round->require(segmentCore.part(dictionary, PartKind::TERM_BLOCKS).whole());
    }
    round->submit();
    round->wait();
    for (auto slot : slots) if (!round->ok(slot)) std::rethrow_exception(round->error(slot));
    if (!dictionarySlot) round->adopt();
    // A dictionary slot must never be adopted along with routing.
    if (!segmentCore.tryAdjacentSlices(scope, routing, navigation)) {
      throw std::logic_error("settled term routing is not resident");
    }
  }
  bindRouting(navigation[0], navigation[1]);
  auto part = *seekPart(target);
  ReadView block;
  bool transient = false;
  if (dictionarySlot && round->ok(*dictionarySlot)) {
    block = round->view(*dictionarySlot).subspan(
        part.slice.location.offset() - dictionary.location.offset(), part.slice.bytes);
    transient = true;
  } else if (auto hit = dictionarySlot ? std::nullopt
      : scope.tryPin(segmentCore.part(part.slice, PartKind::TERM_BLOCKS).whole())) {
    block = *hit;
  } else {
    // A failed whole-dictionary slot retries only this block; any partial fills still stay transient.
    round.reset();
    round.emplace(scope);
    auto slot = round->require(segmentCore.part(part.slice, PartKind::TERM_BLOCKS).whole());
    round->submit();
    round->wait();
    if (!round->ok(slot)) std::rethrow_exception(round->error(slot));
    block = round->view(slot);
    transient = true;
  }
  auto discard = scope_guard([&] { if (transient) discardBlock(); });
  if (!bindBlock(part.ordinal, block, target)) return std::nullopt;
  auto facts = postingsFacts();
  if (transient && facts.state.termImpactFrontier.len) {
    auto& frontier = facts.state.termImpactFrontier;
    constexpr uint32_t MAX_FRONTIER_BYTES = 2 + 256 * (1 + 5);
    auto start = (uintptr_t)block.data();
    auto offset = (uintptr_t)frontier.ptr - start;
    if (frontier.len > MAX_FRONTIER_BYTES || offset > block.size() || frontier.len > block.size() - offset) {
      throw std::out_of_range("term impact frontier exceeds its block or format bound");
    }
    auto* bytes = pool.alloc(frontier.len);
    std::memcpy(bytes, frontier.ptr, frontier.len);
    frontier.ptr = bytes;
  }
  return facts;
}

TermsEnum::PostingsState TermsEnum::PostingsFacts::pinPostings(
    SegmentCore& core, ReadScope& scope, bool needDocs, bool needPositions) const {
  std::array<ReadView, 2> views;
  std::array<std::optional<size_t>, 2> slots;
  std::optional<ReadRound> round;
  auto pin = [&](field_parts::Slice part, PartKind kind, size_t index) {
    auto range = core.part(part, kind).whole();
    if (auto hit = scope.tryPin(range)) views[index] = *hit;
    else {
      if (!round) round.emplace(scope);
      slots[index] = round->require(range);
    }
  };
  if (needDocs && docs.bytes) pin(docs, PartKind::DOCS, 0);
  if (needPositions && positions.bytes) pin(positions, PartKind::POSITIONS, 1);
  if (round) {
    round->submit();
    round->wait();
    round->adopt();
    for (size_t i = 0; i < slots.size(); ++i) {
      if (!slots[i]) continue;
      if (!round->ok(*slots[i])) std::rethrow_exception(round->error(*slots[i]));
      views[i] = round->view(*slots[i]);
    }
  }
  return bindPostings(needDocs, needPositions, views[0], views[1]);
}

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
