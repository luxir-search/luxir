// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/reader/SegmentCore.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/codec/PackedTail.h"
#include "luxir/codec/StreamVByte.h"
#include "PostingsReader.h"
#include "Postings.h"
#include "PostingsGroupTable.h"
#include "ReaderErrors.h"
#include "SkipStats.h"
#include "TermInterval.h"
#include "TermFreqStats.h"
#include "TrieReader.h"
#include "luxir/util/screaming.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace luxir {
class ReadRound;

// Seeks and enumerates the terms of one field, loading postings metadata on demand.
class TermsEnum {
public:
  struct DictionaryView {
    ReadView blocks = {}, offsets = {}, trie = {};
    TermInterval interval = {};
    LinearPack::Window offsetWindow = {};
    uint64_t blockOrigin = 0;
    int32_t firstBlock = 0;
    int32_t endBlock = 0; // Zero denotes a whole dictionary.
    std::span<const DictionaryView> pieces = {}; // Disjoint sparse cover, in block and key order.
  };

  struct DocsPoint {
    const field_parts::TermRun* run;
    uint64_t offset;
  };

  struct DocsSpan {
    const field_parts::TermRun* run;
    uint64_t first, end;

    field_parts::Slice slice() const { return run->docs.subSlice(first, end - first); }
  };

  // Lives with a scan cursor. The views borrow pins from the scope backing
  // the expansion memo, including when the cursor itself has been destroyed.
  struct DocsDemand {
    std::span<const DocsSpan> spans;
    std::span<ReadView> views;
    bool runOnly = false;  // the first list of a run pins the spans of that run, not all
  };

private:
  friend class DocsEnum;
  friend class ScanTermsEnum;
  friend class TermReadResolver;

  InputStream termsIS;  // Dictionary blocks for this field.
  SegmentCore& segmentCore;

  const field_parts::Terms* termData;  // Null for a field without a dictionary.
  const field_parts::IndexedTotals& totals;  // Field-wide indexed counts.
  FieldType::flag_type flags;

  // currTerm's buffer holds a full PackedTerm plus COPY_SLACK, and the index
  // files are padded past every term block, so a short copy into currTerm may
  // move a fixed COPY_SLACK bytes: gcc inlines that as one vector move, with no
  // libc call.
  static constexpr size_t COPY_SLACK = 16;
  static_assert(COPY_SLACK <= kReadViewSlack);
  static constexpr size_t TERM_BUFFER_BYTES =
      PackedTerm::getMemSize(PackedTerm::MAX_BYTES) + COPY_SLACK;
  LUXIR_INLINE void copyIntoTerm(char* dst, const char* src, size_t len) {
    assert(dst >= (char*) currTerm.ptr()
           && dst + std::max(len, COPY_SLACK) <= (char*) currTerm.ptr() + TERM_BUFFER_BYTES);
    if (len <= COPY_SLACK) memcpy(dst, src, COPY_SLACK);
    else memcpy(dst, src, len);
  }

  PackedTerm currTerm;  // Buffer for the reconstructed current term.
  int32_t ordInBlock = -1; // the term number local to the current block
  // Bytes currTerm shares with the term immediately before it, in full-term
  // coordinates.  Only an in-block advance can report a nonzero value; see
  // sharedPrefixLen().
  int32_t sharedLen = 0;

  // Information for the current term block.

  PackedTerm startingTerm = PackedTerm(nullptr);  // First term in the loaded block.
  int32_t termBlockIndex = -1; // what term block are we currently in
  int64_t startingOrd = 0;  // Ordinal of the block's first term.
  int32_t maxOrdInBlock = -1;  // Local ordinal of the last term.
  int64_t locOfDocsForTermBlock = 0;  // Offset within the run's docs stream.
  int64_t locOfPositionsForTermBlock = 0;  // Offset within the run's positions stream.
  const char* termHashes = nullptr;  // One hash byte per term in the block.
  uint8_t blockPrefixLen = 0;
  uint32_t pulsedMask = 0;  // One bit per term with inline postings.

  const char* prefixLens = nullptr;
  const char* suffixLens = nullptr;
  const char* suffixBlob = nullptr;
  // Start of the next suffix. Advances consume consecutive suffix lengths
  // and carry this cursor instead of keeping a table of starts.
  const char* suffixCursor = nullptr;
  const char* metadataRuns = nullptr;  // Start of the metadata run lengths.
  const char* blockLimit = nullptr;  // End of the supplied block: bounds the metadata runs.
  uint32_t suffixBytesTotal = 0;

  const char* docsSizeRun = nullptr;
  const char* packedBlocksRun = nullptr;
  const char* groupFrontierRun = nullptr;  // Per-term byte lengths of group frontiers.
  const char* dfRun = nullptr;
  const char* ttfCodeRun = nullptr;
  const char* posOffRun = nullptr;
  const char* termImpactRun = nullptr;
  const char* pulsedRun = nullptr;
  uint32_t docsSizeRunLen = 0;
  uint32_t packedBlocksRunLen = 0;
  uint32_t groupFrontierRunLen = 0;
  uint32_t dfRunLen = 0;
  uint32_t ttfCodeRunLen = 0;
  uint32_t posOffRunLen = 0;
  uint32_t termImpactRunLen = 0;
  uint32_t pulsedRunLen = 0;
  bool pulsedHasBase = false;  // A vint base precedes the pulsed SVB values.
  uint32_t pulsedBase = 0;
  // Start of term impactCursorOrd's frontier in termImpactRun, so in-order
  // access skips one frontier per term instead of all earlier ones.
  const char* impactCursor = nullptr;
  int32_t impactCursorOrd = 0;

  std::array<uint64_t, Postings::TERMS_BLOCK_SIZE> docsEnds{};  // Prefix sums of the docs sizes.
  std::array<uint32_t, Postings::TERMS_BLOCK_SIZE> packedBlockCounts{};
  std::array<uint32_t, Postings::TERMS_BLOCK_SIZE> docFreqs{};
  std::array<uint64_t, Postings::TERMS_BLOCK_SIZE> ttfCodes{};
  std::array<uint64_t, Postings::TERMS_BLOCK_SIZE + 1> posOffsets{};  // Block-relative starts and end.
  std::array<uint32_t, Postings::TERMS_BLOCK_SIZE * 2> pulsedValues{};
  bool statsDecoded = false;
  bool postingsDecoded = false;
  bool metadataRunsParsed = false;

  // Dictionary routing data.
  const char* blockOffsets = nullptr;  // Packed block starts within termsIS.
  uint64_t blockOffsetMask = 0;
  uint8_t blockOffsetBits = 0;
  bool windowed = false;
  union {
    const char* trieBase = nullptr;
    const DictionaryView* window;
  };
  int32_t numTermBlocks = 0;
  const field_parts::TermRun* runs = nullptr;
  const field_parts::TermRun* run = nullptr;  // The selected dictionary run.
  int32_t runCount = 0;
  int64_t runLastTermOrd = -1;  // Last term ordinal in the current run.
  int32_t runEndBlockOrd = 0;  // one past the current run's last block ord
  DocsDemand* docsDemand = nullptr;
  int64_t docsOrigin = 0;
  uint64_t docsHeldBytes = 0;
  bool runPositionsHeld = false;  // The selected run's positions stream has been acquired.
  InputStream runDocs;
  InputStream runPositions;

public:
  struct BlockEstimate {
    std::string firstTerm;
    uint64_t bytes;
  };

  struct EncodedImpactFrontier {
    const char* ptr = nullptr;
    uint32_t len = 0;
  };

  // Immutable state captured from a positioned TermsEnum.  It is sufficient
  // to construct independent DocsEnums without retaining this mutable enum or
  // seeking the term dictionary again.
  struct PostingsState {
    InputStream docIS;
    InputStream posIS;
    EncodedImpactFrontier termImpactFrontier;
    // Offsets are relative to docIS and posIS, respectively.
    int64_t docsStart = 0;
    int64_t docsEnd = 0;
    int64_t posStart = 0;
    int64_t totalTermFreq = 0;
    int32_t docFreq = 0;
    int32_t packedBlockCount = 0;
    int64_t termOrdinal = -1;
    int32_t pulsedDoc = -1;
    int32_t pulsedPos = -1;
    bool hasFreqs = false;
    bool hasPositions = false;
  };

  struct Exact {};  // Catalog-only entry; supplied views carry their own lifetime.

  struct BlockPart {
    int32_t ordinal;
    field_parts::Slice slice;
  };

  struct PostingsFacts {
    PostingsState state;  // Scalars and borrowed frontier only; streams are unbound.
    field_parts::Slice docs;
    field_parts::Slice positions;

    void postingsParts(bool needDocs, bool needPositions, auto&& emit) const {
      if (needDocs && docs.bytes) emit(docs, PartKind::DOCS);
      if (needPositions && positions.bytes) emit(positions, PartKind::POSITIONS);
    }

    // Supplied term views become zero-based streams; no storage is accessed.
    void bindDocs(ReadView view = {});
    void bindPositions(ReadView view = {});
  };

  struct InvalidPostingsExtent : SegmentCorruptError {
    using SegmentCorruptError::SegmentCorruptError;
  };

private:
  [[gnu::always_inline]] TermsEnum(char* termBuffer, PostingsReader& reader, const DecodedFieldRecord& fieldInfo)
      : segmentCore(reader.core()), termData(fieldInfo.terms()), totals(fieldInfo.indexedTotals()),
        flags(fieldInfo.flags), currTerm(termBuffer, 0) {
    if (!termData) return;
    numTermBlocks = fieldInfo.termBlockCount();
    blockOffsetBits = field_parts::Terms::blockOffsetWidth(termData->dictionaryBytes, numTermBlocks);
    blockOffsetMask = LinearPack::mask64(blockOffsetBits);
    runCount = (int32_t)termData->runs.size();
    runs = termData->runs.data();
    selectRun(runs);
  }

public:
  // The decoded record, file owners and owners of supplied views must outlive their borrowers.
  [[gnu::always_inline]] TermsEnum(MemPool& pool, PostingsReader& reader, const DecodedFieldRecord& fieldInfo, Exact)
      : TermsEnum(pool.alloc(TERM_BUFFER_BYTES), reader, fieldInfo) {}


  TermsEnum(MemPool& pool, PostingsReader& reader, const DecodedFieldRecord& fieldInfo)
      : TermsEnum(pool, reader, fieldInfo, Exact{}) {
    readDictionary();
  }

  TermsEnum(MemPool& pool, PostingsReader& reader, const DecodedFieldRecord& fieldInfo,
            const DictionaryView* supplied)
      : TermsEnum(pool, reader, fieldInfo, Exact{}) {
    if (supplied) bindDictionary(*supplied);
    else readDictionary();
  }

private:
  void bindDictionary(const DictionaryView& supplied);
  void checkWindow(const DictionaryView& supplied) const;

  void readDictionary() {
    if (!termData) return;
    auto offsets = termData->blockOffsets(numTermBlocks);
    termsIS = streamThrough(termData->dictionaryBlocks(), PartKind::TERM_BLOCKS);
    auto navigation = segmentCore.adjacentSlices(std::array{
        SegmentCore::TypedSlice{offsets, PartKind::TERM_OFFSETS},
        SegmentCore::TypedSlice{{offsets.end(), termData->trieBytes}, PartKind::TERM_TRIE}});
    blockOffsets = navigation[0].data();
    trieBase = navigation[1].data();
  }

public:
  void routingParts(auto&& emit) const {
    if (!termData) return;
    auto offsets = termData->blockOffsets(numTermBlocks);
    emit(offsets, PartKind::TERM_OFFSETS);
    emit(field_parts::termTrie(offsets, termData->trieBytes), PartKind::TERM_TRIE);
  }

  void bindRouting(ReadView offsets, ReadView trie);
  void bindBlockOffsets(ReadView offsets);
  void bindTrie(ReadView trie);
  void discardRouting() noexcept {
    if (!windowed) blockOffsets = trieBase = nullptr;
  }
  int32_t routeBlock(std::string_view target) const;
  BlockPart blockPart(int32_t blockOrdinal) const;
  void bindBlock(const BlockPart& part, ReadView view);

  struct OrdinalBlock {
    const field_parts::TermRun* run;
    int32_t ordinal;
  };

  OrdinalBlock blockForOrd(int32_t targetOrd) const {
    auto* selected = run;
    if (targetOrd < selected->firstTermOrd || targetOrd > runLastTermOrd) [[unlikely]] {
      selected = checkedRunForOrd(targetOrd);
    }
    return {selected, selected->blockForTerm(targetOrd)};
  }

  uint64_t offsetBit(int64_t blockOrdinal) const { return blockOrdinal * blockOffsetBits; }

  std::pair<uint64_t, uint64_t> offsetWindow(int32_t blockOrdinal, uint64_t firstBit) const {
    uint64_t endBit = offsetBit(std::min<int64_t>((int64_t)blockOrdinal + 2, numTermBlocks));
    return {firstBit / 8, (endBit + 7) / 8 - firstBit / 8};
  }

  struct BlockExtent {
    uint64_t start = 0;
    uint64_t bytes = 0; // Zero denotes an unresolved extent.
  };

  BlockExtent blockExtent(int32_t blockOrdinal, const char* offsets) const {
    return blockExtent(blockOrdinal, offsets, offsetBit(blockOrdinal));
  }

  // Offsets were checked when pinned. Return a validated extent relative to the blocks part.
  BlockExtent blockExtent(int32_t blockOrdinal, const char* offsets, uint64_t firstBit) const {
    uint64_t dictionaryBytes = termData->dictionaryBytes;
    uint64_t start = 0;
    uint64_t end = dictionaryBytes;
    if (blockOffsetBits) {
      start = LinearPack::select64AtBit(offsets, firstBit, blockOffsetMask);
      if (blockOrdinal + 1 < numTermBlocks) {
        end = LinearPack::select64AtBit(offsets, firstBit + blockOffsetBits, blockOffsetMask);
      }
    }
    checkBlockExtent(blockOrdinal, start, end);
    return {start, end - start};
  }

  // The caller has checked that the view covers the routed block's extent.
  void bindBlock(OrdinalBlock block, ReadView view) {
    if (run != block.run) [[unlikely]] selectRun(block.run);
    termBlockIndex = block.ordinal;
    InputStream input(view.data(), view.data() + view.size());
    decodeTermBlock(input, view.data() + view.size());
  }

  void postingsFacts(PostingsFacts& result);
  void discardBlock() noexcept;

  // The keys must all route to this block. Emit hits with the cursor positioned.
  void probeSortedBlock(size_t size, auto&& keyAt, auto&& emit) {
    if (size == 1) {
      emit(0, seekInBlock(keyAt(0)));
      return;
    }
    for (size_t i = 0; i < size;) {
      auto cursor = (std::string_view)term();
      auto cmp = cursor <=> keyAt(i);
      if (cmp < 0) {
        if (ordInBlock == maxOrdInBlock) {
          for (; i < size; ++i) emit(i, false);
          return;
        }
        readNextTermInBlock();
      } else if (cmp > 0) {
        size_t next = (size_t)screaming::gallopLowerBound((int64_t)i + 1, (int64_t)size, cursor, keyAt);
        for (; i < next; ++i) emit(i, false);
      } else {
        emit(i++, true);
      }
    }
  }

  // Whole parts a postings walk may need, including streams acquired on demand.
  static void wholeReadParts(const DecodedFieldRecord& field, auto&& emit) {
    auto* terms = field.terms();
    if (!terms) return;
    emit(field.termBlockOffsets(), PartKind::TERM_OFFSETS);
    emit(field.termTrie(), PartKind::TERM_TRIE);
    emit(terms->dictionaryBlocks(), PartKind::TERM_BLOCKS);
    for (const auto& run : terms->runs) {
      if (run.docs) emit(run.docs, PartKind::DOCS);
      if (run.positions) emit(run.positions, PartKind::POSITIONS);
    }
  }

  int64_t numTerms() const {
    return totals.numTerms;
  }

  /// sumDocFreq is a field-level stat:
  /// The docFreq of a term is the number of documents it appears in. sumDocFreq is the sum across all terms in this field.
  /// If sumDocFreq() equals the record's docsWithField, every doc contains only one term (possibly repeated). May be
  /// useful for detecting single-valued fields even if they were not marked as such.
  int64_t sumDocFreq() const {
    return totals.sumDocFreq;
  }

  /// sumTotalTermFreq is a field-level stat:
  /// termFreq is the number of times the term appears in a single document.
  /// totalTermFreq is the number of times the term appears across all documents in this segment.
  /// Sum of totalTermFreq for all terms: token counts for text, posting codes for sparse vectors.
  int64_t sumTotalTermFreq() const {
    return totals.sumTotalTermFreq;
  }

  int32_t numBlocks() const {
    return numTermBlocks;
  }

  // Walk local term ordinals and docFreqs without reconstructing term bytes.
  // Stats are bulk-decoded once per term block; the suffix blob is never read.
  // ordInBlock is moved directly so the callback can open postings for the
  // term it is handed (see StrFacetOp), but term() stays on the
  // block's first term and the suffix cursor stays at the start of its blob.
  // The enum is therefore left in a state where only ord-indexed accessors are
  // meaningful: callers must not read term() afterwards, and must re-enter
  // through a seek (every one of which reloads a block) before advancing.
  // Covers the terms in [firstOrd, endOrd) and reads only their blocks.
  template <class F>
  void forEachDocFreq(int64_t firstOrd, int64_t endOrd, F&& callback) {
    if (firstOrd >= endOrd || !seekBlockOf(firstOrd)) return;
    for (;;) {
      decodeStats();
      int32_t first = (int32_t)std::max<int64_t>(firstOrd - startingOrd, 0);
      int32_t last = (int32_t)std::min<int64_t>(endOrd - 1 - startingOrd, maxOrdInBlock);
      for (int32_t i = first; i <= last; i++) {
        ordInBlock = i;
        callback(ord(), (int32_t)docFreqs[(size_t)ordInBlock]);
      }
      if (startingOrd + maxOrdInBlock + 1 >= endOrd || ++termBlockIndex >= numTermBlocks) return;
      readTermBlock();
    }
  }

  // Whether there is a term block `ahead` blocks after this one and its first
  // term passes. The enum does not move.
  template <class F>
  bool laterBlockStarts(int32_t ahead, F&& passes) const {
    return ahead < numTermBlocks - termBlockIndex
        && passes((std::string_view) firstTermForNextBlock(termBlockIndex + ahead));
  }

  template <class F>
  bool laterIntervalBlockStarts(int32_t ahead, F&& passes) const {
    // The window includes the first rejected term. An interval cannot
    // accept any later block that follows that window.
    return (!windowed || ahead < window->endBlock - termBlockIndex)
        && laterBlockStarts(ahead, std::forward<F>(passes));
  }

  int32_t termsLeftInBlock() const { return maxOrdInBlock - ordInBlock + 1; }

  // Read only the docFreqs of the next count terms, including the current one.
  // Like addShortLists, advances to the last ordinal without reconstructing
  // its text. A run of more than one term must finish the block.
  TermFreqStats readDocFreqs(int32_t count) {
    assert(count > 0 && count <= termsLeftInBlock());
    decodeStats();
    int32_t end = ordInBlock + count;
    TermFreqStats result{.terms = count};
    for (; ordInBlock < end; ++ordInBlock) {
      int32_t freq = (int32_t) docFreqs[(size_t)ordInBlock];
      result.sum += freq;
      result.largest = std::max(result.largest, freq);
    }
    --ordInBlock;
    return result;
  }

  // Visits the heavy terms of the run just consumed by readDocFreqs.
  template <class F>
  void forEachHeavyInRun(int32_t count, int32_t cutoff, F&& callback) const {
    int32_t first = ordInBlock + 1 - count;
    int64_t firstOrd = ord() + 1 - count;
    for (int32_t i = first; i <= ordInBlock; ++i) {
      int32_t freq = (int32_t)docFreqs[(size_t)i];
      if (freq > cutoff) callback(firstOrd + (i - first), freq);
    }
  }

  // Sets the docs of the next `count` terms of this block, the current one
  // first, in a bitset over the segment. A list with full docs blocks is not
  // read: its state goes to longList. Leaves the enum on the last of the terms,
  // whose text exists only for a count of 1: past that, only leaving the block
  // through nextTerm() or a seek is meaningful. Returns the docFreq sum.
  template <class F>
  int64_t addShortLists(int32_t count, std::span<uint64_t> bits, int32_t maxDoc, F&& longList) {
    assert(count > 0 && count <= termsLeftInBlock());
    assert(bits.size() * 64 >= (size_t) maxDoc);
    decodeStats();
    decodePostings();
    int32_t end = ordInBlock + count;
    uint32_t pulsedStride = FieldType::hasPositions(flags) ? 2 : 1;
    const uint32_t* pulsed = pulsedValues.data() + pulsedStride
        * (uint32_t) std::popcount(pulsedMask & ((1u << (uint32_t) ordInBlock) - 1));
    std::array<int32_t, PackedTail::MAX_VALUES> docs;
    int64_t sumDocFreq = 0;
    for (int32_t i = ordInBlock; i < end; i++) {
      uint32_t docFreq = docFreqs[(size_t) i];
      sumDocFreq += docFreq;
      if (pulsedMask & (1u << (uint32_t) i)) {
        uint32_t doc = pulsedBase + *pulsed;
        pulsed += pulsedStride;
        if (doc >= (uint32_t) maxDoc) [[unlikely]] throw SegmentCorruptError("document of a term outside segment");
        bits[doc >> 6] |= 1ULL << (doc & 63);
        continue;
      }
      if (docFreq >= (uint32_t) Postings::DOCS_BLOCK_SIZE) {
        ordInBlock = i;
        longList(docsState());
        continue;
      }
      int64_t start = locOfDocsForTermBlock + (int64_t)(i == 0 ? 0 : docsEnds[(size_t)i - 1]);
      int64_t end = locOfDocsForTermBlock + (int64_t)docsEnds[(size_t)i];
      if ((uint64_t)end - (uint64_t)docsOrigin - 1 >= docsHeldBytes) [[unlikely]] acquireDocs(start, end);
      assert(start >= docsOrigin);
      auto* tail = (const uint8_t*)runDocs.ptr(start - docsOrigin);
      PackedTail::decodeDocs(tail, PackedTail::readHeader(tail), docFreq, UINT32_MAX, docs.data());
      uint32_t last = 0;
      for (uint32_t j = 0; j < docFreq; j++) last = std::max(last, (uint32_t) docs[j]);
      if (last >= (uint32_t) maxDoc) [[unlikely]] throw SegmentCorruptError("document of a term outside segment");
      for (uint32_t j = 0; j < docFreq; j++) {
        bits[(uint32_t) docs[j] >> 6] |= 1ULL << (docs[j] & 63);
      }
    }
    ordInBlock = end - 1;
    return sumDocFreq;
  }

  int64_t dictionaryBytes() const {
    return termData ? (int64_t)termData->dictionaryBytes : 0;
  }

  // The next run starts at this run's block end, or the field ends there.
  static int32_t runEndBlock(std::span<const field_parts::TermRun> runs, int32_t run, int32_t blocks) noexcept {
    return run + 1 < (int32_t)runs.size() ? runs[run + 1].firstBlockOrd : blocks;
  }

  // Each run contributes samples at its own stride, starting at its first block.
  static int32_t sampleCount(std::span<const field_parts::TermRun> runs, int32_t blocks, int32_t stride) noexcept {
    int32_t count = 0;
    for (int32_t run = 0; run < (int32_t)runs.size(); ++run) {
      count += 1 + (runEndBlock(runs, run, blocks) - runs[run].firstBlockOrd - 1) / stride;
    }
    return count;
  }

  // One estimate per stride of term blocks. The next sample's offsets, or
  // the exact ends of this run's streams, delimit the sampled postings.
  std::vector<BlockEstimate> estimateTermBlocks(int32_t stride = 1) {
    if (windowed) [[unlikely]] throw std::logic_error("term block estimates require the whole dictionary");
    assert(stride >= 1);
    std::vector<BlockEstimate> blocks;
    if (!termData) return blocks;
    blocks.reserve((size_t)sampleCount(termData->runs, numTermBlocks, stride));
    for (int32_t runOrd = 0; runOrd < runCount; runOrd++) {
      const auto& sourceRun = runs[runOrd];
      int32_t firstBlock = sourceRun.firstBlockOrd;
      int32_t endBlock = runEndBlock(termData->runs, runOrd, numTermBlocks);
      int32_t count = endBlock - firstBlock;
      assert(count > 0);
      int32_t samples = (count - 1) / stride + 1;

      std::vector<uint64_t> docsOffsets((size_t) samples);
      std::vector<uint64_t> posOffsets((size_t) samples);
      if (!blockOffsets && blockOffsetBits)
        blockOffsets = segmentCore.slice(termData->blockOffsets(numTermBlocks), PartKind::TERM_OFFSETS).data();
      size_t outputBase = blocks.size();
      for (int32_t i = 0; i < samples; i++) {
        int32_t blockOrd = firstBlock + i * stride;
        OperationReadScope sample;
        auto part = blockPart(blockOrd);
        auto bytes = sample.scope.pin(segmentCore.part(part.slice, PartKind::TERM_BLOCKS).whole());
        InputStream input(bytes.data(), bytes.data() + bytes.size());
        PackedTerm first = input.readPackedTerm();
        blocks.push_back({std::string(first.data(), first.size()), 0});
        docsOffsets[(size_t) i] = input.readVlong();
        posOffsets[(size_t) i] =
            FieldType::hasPositions(flags) ? input.readVlong() : 0;
      }

      for (int32_t i = 0; i < samples; i++) {
        uint64_t docsEnd = i + 1 < samples ? docsOffsets[(size_t)i + 1]
            : sourceRun.docs.bytes;
        uint64_t posEnd = i + 1 < samples ? posOffsets[(size_t)i + 1]
            : sourceRun.positions.bytes;
        assert(docsEnd >= docsOffsets[(size_t)i] && posEnd >= posOffsets[(size_t)i]);
        blocks[outputBase + (size_t)i].bytes = docsEnd - docsOffsets[(size_t)i]
            + posEnd - posOffsets[(size_t)i];
      }
    }
    assert(stride > 1 || (int32_t) blocks.size() == numTermBlocks);
    return blocks;
  }

  /// returns the 0-based ordinal of the current term.
  int64_t ord() const {
    return startingOrd + ordInBlock;
  }

  /// NOTE: the returned term is invalidated/changed if this TermsEnum is moved off this
  /// term (i.e. the moment next() or seek() is called). Make a copy if you wish to keep it!
  /// If called before nextTerm() or seek() is done, returns a 0 length term.
  PackedTerm term() const {
    return currTerm;
  }

  /// The first 16 bytes of term() as a big-endian integer, zero padded: where
  /// two keys differ they order the terms, and equal keys need a full compare.
  /// A short term's load runs into the buffer's COPY_SLACK.
  unsigned __int128 termPrefixKey() const {
    const char* data = currTerm.data();
    uint64_t hi, lo;
    memcpy(&hi, data, 8);
    memcpy(&lo, data + 8, 8);
    auto key = ((unsigned __int128) std::byteswap(hi) << 64) | std::byteswap(lo);
    uint32_t len = currTerm.size();
    if (len < 16) key &= ~(~(unsigned __int128) 0 >> (8 * len));
    return key;
  }

  /// Byte length of term().  Same value as term().size(), but read from a
  /// member rather than from the length byte the term reconstruction just
  /// wrote, so per-term consumers do not pay a store-to-load round trip
  /// through the term buffer.

  /// Number of leading bytes term() shares with the term immediately preceding
  /// it in the dictionary, in full-term coordinates.  The block encoding stores
  /// this, so scanners that compare consecutive terms never have to re-derive
  /// it.  Valid after any successful positioning call.
  ///
  /// It is exact after an advance inside a term block and 0 everywhere else
  /// (block entry, every seek): 0 claims no sharing, so it is always safe.
  /// Callers must only read it as sharing with the term they last looked at
  /// when they advanced one term to get here - after a seek the preceding
  /// dictionary term is not the term they last saw, and its shared length
  /// would be an over-estimate.
  int32_t sharedPrefixLen() const {
    return sharedLen;
  }

  int32_t docFreq() {
    assert(ordInBlock >= 0);
    decodeStats();
    return (int32_t) docFreqs[(size_t) ordInBlock];
  }

  int64_t totalTermFreq() {
    assert(ordInBlock >= 0);
    decodeStats();
    uint64_t ttf = docFreqs[(size_t) ordInBlock];
    if (FieldType::hasFreqs(flags)) {
      ttf += ttfCodes[(size_t) ordInBlock];
    }
    assert(ttf <= INT64_MAX);
    return (int64_t) ttf;
  }

  int32_t packedBlockCount() {
    assert(ordInBlock >= 0);
    decodePostings();
    assert(packedBlockCounts[(size_t) ordInBlock] <= (uint32_t) INT32_MAX);
    return (int32_t) packedBlockCounts[(size_t) ordInBlock];
  }

  // The whole-term (norm, maxTf) Pareto frontier stored in the term block
  // metadata (see TextWriter::flushTerms): the source for a scorer's
  // global max score - never derived by walking postings.  Returns the
  // number of frontier points appended to norms/tfs.
  int32_t readTermImpactFrontier(std::vector<int32_t>& norms, std::vector<int32_t>& tfs) {
    norms.resize(0);
    tfs.resize(0);
    EncodedImpactFrontier encoded = currentTermImpactFrontierSpan();
    if (encoded.ptr == nullptr) {
      return 0;
    }
    const char* p = encoded.ptr;
    const char* end = encoded.ptr + encoded.len;
    uint32_t count = InputStream::readVint(p, end);
    int32_t tf = 0;
    for (uint32_t j = 0; j < count; j++) {
      assert(p < end);
      int32_t norm = (int32_t) (uint8_t) *p;
      p++;
      tf += (int32_t) InputStream::readVint(p, end);
      norms.push_back(norm);
      tfs.push_back(tf);
    }
    assert(p <= end);
    return (int32_t) count;
  }

  bool hasTermImpacts() const {
    return FieldType::hasFreqs(flags);
  }

  EncodedImpactFrontier currentTermImpactFrontierSpan() {
    assert(ordInBlock >= 0);
    if (!hasTermImpacts()) {
      return {};
    }
    parseMetadataRuns();
    if (impactCursorOrd > ordInBlock) {
      impactCursor = termImpactRun;
      impactCursorOrd = 0;
    }
    const char* p = impactCursor;
    const char* end = termImpactRun + termImpactRunLen;
    for (int32_t t = impactCursorOrd; t < ordInBlock; t++) {
      skipEncodedImpactFrontier(p, end);
    }
    const char* start = p;
    impactCursor = start;
    impactCursorOrd = ordInBlock;
    skipEncodedImpactFrontier(p, end);
    assert(p <= end);
    return {start, (uint32_t) (p - start)};
  }

  // External positions [start, end) within the run, empty when none are stored.
  std::pair<int64_t, int64_t> positionsExtent() {
    assert(ordInBlock >= 0);
    if (!FieldType::hasPositions(flags)) return {};
    decodePostings();
    uint64_t start = posOffsets[(size_t) ordInBlock];
    uint64_t end = posOffsets[(size_t) ordInBlock + 1];
    assert(start <= end && (uint64_t) locOfPositionsForTermBlock + end <= run->positions.bytes);
    return {locOfPositionsForTermBlock + (int64_t) start, locOfPositionsForTermBlock + (int64_t) end};
  }

  // Exact docs suffix extent for callers that need to request it as a range.
  // A cursor with the docs stream already available gets the length from its table.
  int64_t groupMetadataBytes() {
    int64_t bytes = PostingsGroupTable::metadataBytes(
        docFreq(), FieldType::hasFreqs(flags), FieldType::hasPositions(flags), 0);
    if (bytes != 0 && groupFrontierRunLen != 0) {
      const uint32_t* first = docFreqs.data();
      const uint32_t* current = first + ordInBlock;
      auto grouped = [](uint32_t df) { return df >= Postings::DOCS_BLOCK_SIZE; };
      uint32_t before = (uint32_t) std::count_if(first, current, grouped);
      uint32_t count = before + (uint32_t) std::count_if(current, first + blockTermCount(), grouped);
      std::array<uint32_t, Postings::TERMS_BLOCK_SIZE> sizes;
      decodeSVBRun(groupFrontierRun, groupFrontierRunLen, sizes.data(), count);
      bytes += sizes[before];
    }
    return bytes;
  }

  PostingsState postingsState() {
    assert(termsIS.ptr() != nullptr);
    return capturePostings<true>();
  }

  // The run holding the current term: the extent a windowed reader stays within.
  const field_parts::TermRun& dictionaryRun() const { return *run; }
  std::span<const field_parts::TermRun> dictionaryRuns() const { return {runs, (size_t)runCount}; }
  // Where the docs list of the current term begins in its run, or ends.
  DocsPoint docsPoint(bool after);
  DocsPoint docsBlockPoint(int32_t block, bool after);
  void bindDocsDemand(DocsDemand& demand) { docsDemand = &demand; }
  // The current term's docs list as a range to ask for. Nothing if it is pulsed or not cached.
  std::optional<ReadRange> cachedDocsRange();

  // For docs-only consumers: the run's positions stream is neither read nor
  // bound, so the state supports only a DOCS-tier enum.
  PostingsState docsState() {
    assert(termsIS.ptr() != nullptr);
    return capturePostings<true, false>();
  }

  // One independent lookup. On a cached file the caller holds the loan
  // until it finishes using the returned state.
  PostingsState singleDocsState(std::optional<ReadScope>& loan);

protected:
  template<bool BindWhole, bool BindPositions = true>
  [[gnu::always_inline]] PostingsState capturePostings() {
    assert(ordInBlock >= 0);
    decodePostings();
    decodeStats();

    size_t index = (size_t) ordInBlock;
    PostingsState state;
    state.hasFreqs = FieldType::hasFreqs(flags);
    state.hasPositions = FieldType::hasPositions(flags);
    state.termOrdinal = ord();
    state.docFreq = (int32_t) docFreqs[index];
    assert(packedBlockCounts[index] <= (uint32_t) INT32_MAX);
    state.packedBlockCount = (int32_t) packedBlockCounts[index];
    uint64_t ttf = docFreqs[index] + (state.hasFreqs ? ttfCodes[index] : 0);
    assert(ttf <= INT64_MAX);
    state.totalTermFreq = (int64_t) ttf;
    state.termImpactFrontier = currentTermImpactFrontierSpan();

    uint64_t startOffset = ordInBlock == 0 ? 0 : docsEnds[(size_t) ordInBlock - 1];
    uint64_t endOffset = docsEnds[(size_t) ordInBlock];
    assert(endOffset >= startOffset);
    assert(startOffset <= INT64_MAX && endOffset <= INT64_MAX);
    if constexpr (BindWhole) {
      state.docsStart = locOfDocsForTermBlock + (int64_t) startOffset;
      state.docsEnd = locOfDocsForTermBlock + (int64_t) endOffset;
    } else {
      state.docsEnd = (int64_t)(endOffset - startOffset);
    }

    // A pulsed term (Postings::pulses) has no docs stream; its doc is
    // pulsedDoc, and its position is pulsedPos when it has only one.  Any
    // other positions are read from posIS like a docs-stream term's.
    bool pulsed = state.docsStart == state.docsEnd;
    bool inlinePosition = pulsed && state.totalTermFreq == 1;
    if (pulsed) {
      assert((pulsedMask & (1u << (uint32_t) ordInBlock)) != 0);
      assert(Postings::pulses(state.docFreq));
      uint32_t pulsedOrd = std::popcount(
          pulsedMask & ((1u << (uint32_t) ordInBlock) - 1));
      uint32_t valueIndex = pulsedOrd * (state.hasPositions ? 2u : 1u);
      state.pulsedDoc = (int32_t) (pulsedBase + pulsedValues[valueIndex]);
      if (state.hasPositions && inlinePosition) {
        state.pulsedPos = (int32_t) pulsedValues[valueIndex + 1];
      }
    } else if constexpr (BindWhole) {
      if constexpr (BindPositions) {
        if (docsHeldBytes != run->docs.bytes) [[unlikely]] acquireWholeDocs();
      } else {
        if ((uint64_t)state.docsEnd - (uint64_t)docsOrigin - 1 >= docsHeldBytes) [[unlikely]] {
          acquireDocs(state.docsStart, state.docsEnd);
        }
        assert(state.docsStart >= docsOrigin);
        state.docsStart -= docsOrigin;
        state.docsEnd -= docsOrigin;
      }
      state.docIS = runDocs;
      state.docIS.seek(state.docsStart);
    }
    if (state.hasPositions && !inlinePosition) {
      if constexpr (BindWhole && BindPositions) {
        if (!runPositionsHeld) [[unlikely]] acquireRunStream(runPositions, run->positions, PartKind::POSITIONS, runPositionsHeld);
        state.posStart = locOfPositionsForTermBlock + (int64_t) posOffsets[(size_t) ordInBlock];
        state.posIS = runPositions;
        state.posIS.seek(state.posStart);
      }
    }
    return state;
  }

  static void skipEncodedImpactFrontier(const char*& p, const char* end) {
    uint32_t count = InputStream::readVint(p, end);
    for (uint32_t j = 0; j < count; j++) {
      assert(p < end);
      p++;
      InputStream::readVint(p, end);
    }
  }

  // Byte length of a metadata run. Its alternate encoding flag goes to
  // `alternate`; runs without one never set it.
  template<bool Checked>
  uint32_t readMetadataRunLen(const char*& p, const char* end, bool* alternate = nullptr) {
    uint32_t code;
    if constexpr (Checked) {
      InputStream input(p, end);
      code = input.checkedVint();
      p = input.ptr();
      if (!alternate && (code & 1u)) throw SegmentCorruptError("invalid term metadata run flag");
    } else {
      code = InputStream::readVint(p, end);
    }
    if (alternate) {
      *alternate = (code & 1u) != 0;
    } else {
      assert((code & 1u) == 0);
    }
    return code >> 1u;
  }

  uint32_t blockTermCount() const {
    return (uint32_t) maxOrdInBlock + 1;
  }

  uint32_t validPulsedMask() const {
    uint32_t count = blockTermCount();
    return count == 32 ? UINT32_MAX : ((1u << count) - 1);
  }

  void parseMetadataRuns() {
    if (!metadataRunsParsed) parseMetadataRunsSlow();
  }

  // These lengths are at most three bytes on valid dictionary blocks.
  template<bool Checked = false>
#if defined(__GNUC__) && !defined(__clang__)
  [[gnu::optimize("no-tree-loop-vectorize")]]
#endif
  [[gnu::noinline]] void parseMetadataRunsSlow() {
    // Metadata run lengths are parsed only when a stats or postings accessor
    // asks for them.  This keeps block entry and pure term scans on the
    // hashes/lengths/suffix path.  See TextWriter::flushTerms for the
    // byte-length code and run order.  A zero byte length marks an all-default
    // run for docsSize/packedBlocks/groupFrontier/df/ttfCode/posOff; pulsedRun still uses
    // zero length only for the existing empty-payload case.
    const char* end = blockLimit;
    const char* p = metadataRuns;
    docsSizeRunLen = readMetadataRunLen<Checked>(p, end);
    packedBlocksRunLen = readMetadataRunLen<Checked>(p, end);
    groupFrontierRunLen = FieldType::hasFreqs(flags) ? readMetadataRunLen<Checked>(p, end) : 0;
    dfRunLen = readMetadataRunLen<Checked>(p, end);
    ttfCodeRunLen = FieldType::hasFreqs(flags) ? readMetadataRunLen<Checked>(p, end) : 0;
    posOffRunLen = FieldType::hasPositions(flags) ? readMetadataRunLen<Checked>(p, end) : 0;
    termImpactRunLen = hasTermImpacts() ? readMetadataRunLen<Checked>(p, end) : 0;
    pulsedRunLen = readMetadataRunLen<Checked>(p, end, &pulsedHasBase);

    uint64_t packedBlocksOffset = docsSizeRunLen;
    uint64_t groupFrontierOffset = packedBlocksOffset + packedBlocksRunLen;
    uint64_t dfOffset = groupFrontierOffset + groupFrontierRunLen;
    uint64_t ttfCodeOffset = dfOffset + dfRunLen;
    uint64_t posOffOffset = ttfCodeOffset + ttfCodeRunLen;
    uint64_t termImpactOffset = posOffOffset + posOffRunLen;
    uint64_t pulsedOffset = termImpactOffset + termImpactRunLen;
    uint64_t bytes = pulsedOffset + pulsedRunLen;
    if (p > end || bytes > (uint64_t) (end - p)) [[unlikely]] {
      static const SegmentReadContext context;
      context.invalid("term metadata runs outside dictionary block");
    }

    docsSizeRun = p;
    packedBlocksRun = p + packedBlocksOffset;
    groupFrontierRun = p + groupFrontierOffset;
    dfRun = p + dfOffset;
    ttfCodeRun = FieldType::hasFreqs(flags) ? p + ttfCodeOffset : nullptr;
    posOffRun = FieldType::hasPositions(flags) ? p + posOffOffset : nullptr;
    termImpactRun = hasTermImpacts() ? p + termImpactOffset : nullptr;
    impactCursor = termImpactRun;
    impactCursorOrd = 0;
    pulsedRun = p + pulsedOffset;
    metadataRunsParsed = true;
  }

  void decodeSVBRun(const char* run, uint32_t runLen, uint32_t* out, uint32_t count) {
    if (count == 0) {
      assert(runLen == 0);
      return;
    }
    uint32_t keyBytes = svbKeyBytes(count);
    assert(runLen >= keyBytes);
    [[maybe_unused]] uint8_t* dataEnd = svb_decode_avx_simple(out, (uint8_t*) run, (uint8_t*) run + keyBytes, count);
    assert(dataEnd == (uint8_t*) run + runLen);
  }

  void decodeStats() {
    if (!statsDecoded) decodeStatsSlow();
  }

  [[gnu::noinline]] void decodeStatsSlow() {
    // Tier 1 metadata: term statistics only.  This decodes df and, for fields
    // with freqs, ttfCode.  It deliberately does not touch docsSize,
    // packedBlocks, posOff, or pulsed values, so stats-only callers do not pay
    // to open postings.
    parseMetadataRuns();
    uint32_t n = blockTermCount();
    if (dfRunLen == 0) {
      std::fill_n(docFreqs.begin(), n, 1);
    } else {
      decodeSVBRun(dfRun, dfRunLen, docFreqs.data(), n);
    }
    if (FieldType::hasFreqs(flags)) {
      if (ttfCodeRunLen == 0) {
        std::fill_n(ttfCodes.begin(), n, 0);
      } else {
        const char* p = ttfCodeRun;
        const char* end = ttfCodeRun + ttfCodeRunLen;
        for (uint32_t i = 0; i < n; i++) {
          ttfCodes[i] = InputStream::readVlong(p, end);
        }
        assert(p == end);
      }
    }
    statsDecoded = true;
  }

  void decodePostings() {
    if (!postingsDecoded) decodePostingsSlow();
  }

  [[gnu::noinline]] void decodePostingsSlow() {
    // Tier 2 metadata: docs slices, packed block counts, positions extents,
    // and the inline doc/pos payloads of pulsed terms.
    parseMetadataRuns();
    uint32_t n = blockTermCount();
    if (docsSizeRunLen == 0) {
      assert((pulsedMask & validPulsedMask()) == validPulsedMask());
      std::fill_n(docsEnds.begin(), n, 0);
    } else {
      const char* p = docsSizeRun;
      const char* end = docsSizeRun + docsSizeRunLen;
      uint64_t docsEnd = 0;
      for (uint32_t i = 0; i < n; i++) {
        docsEnd += InputStream::readVlong(p, end);
        docsEnds[i] = docsEnd;
      }
      assert(p == end);
    }

    if (packedBlocksRunLen == 0) {
      std::fill_n(packedBlockCounts.begin(), n, 0);
    } else {
      decodeSVBRun(packedBlocksRun, packedBlocksRunLen, packedBlockCounts.data(), n);
    }

    if (FieldType::hasPositions(flags)) {
      if (posOffRunLen == 0) {
        std::fill_n(posOffsets.begin(), n + 1, 0);
      } else {
        const char* p = posOffRun;
        const char* end = posOffRun + posOffRunLen;
        uint64_t posOffset = 0;
        for (uint32_t i = 0; i <= n; i++) {
          posOffset += InputStream::readVlong(p, end);
          posOffsets[i] = posOffset;
        }
        assert(p == end);
      }
    }

    uint32_t pulsedTerms = std::popcount(pulsedMask & validPulsedMask());
    uint32_t pulsedCount = pulsedTerms * (FieldType::hasPositions(flags) ? 2u : 1u);
    const char* data = pulsedRun;
    const char* end = data + pulsedRunLen;
    pulsedBase = pulsedHasBase ? InputStream::readVint(data, end) : 0;
    decodeSVBRun(data, (uint32_t) (end - data), pulsedValues.data(), pulsedCount);
    postingsDecoded = true;
  }

  bool isPulsed() {
    decodePostings();
    return (pulsedMask & (1u << (uint32_t) ordInBlock)) != 0;
  }

  uint64_t docsStartOffset() {
    assert(ordInBlock >= 0);
    decodePostings();
    return ordInBlock == 0 ? 0 : docsEnds[(size_t) ordInBlock - 1];
  }

  uint64_t docsEndOffset() {
    assert(ordInBlock >= 0);
    decodePostings();
    return docsEnds[(size_t) ordInBlock];
  }

  int64_t docsStart() {
    return locOfDocsForTermBlock + (int64_t) docsStartOffset();
  }

  int64_t docsEnd() {
    return locOfDocsForTermBlock + (int64_t) docsEndOffset();
  }

  int64_t docsSize() {
    uint64_t start = docsStartOffset();
    uint64_t end = docsEndOffset();
    assert(end >= start);
    assert((end - start) <= INT64_MAX);
    return (int64_t) (end - start);
  }

  uint64_t posOffset() {
    assert(ordInBlock >= 0);
    decodePostings();
    assert(FieldType::hasPositions(flags));
    return posOffsets[(size_t) ordInBlock];
  }

  uint32_t pulsedValueIndex() {
    assert(isPulsed());
    uint32_t pulsedOrd = std::popcount(pulsedMask & ((1u << (uint32_t) ordInBlock) - 1));
    return pulsedOrd * (FieldType::hasPositions(flags) ? 2u : 1u);
  }

  int32_t pulsedDoc() {
    decodePostings();
    return (int32_t) (pulsedBase + pulsedValues[pulsedValueIndex()]);
  }

  int32_t pulsedPos() {
    decodePostings();
    assert(FieldType::hasPositions(flags));
    return (int32_t) pulsedValues[pulsedValueIndex() + 1];
  }

  InputStream streamThrough(field_parts::Slice slice, PartKind kind) const {
    auto bytes = segmentCore.slice(slice, kind);
    return {bytes.data(), bytes.data() + bytes.size()};
  }

  void acquireDocs(int64_t start, int64_t end);
  void acquireWholeDocs();
  field_parts::Slice currentDocsSlice();

  // Keep first-use acquisition out of the inlined postings-state path.
  [[gnu::noinline]] void acquireRunStream(InputStream& stream, field_parts::Slice part, PartKind kind, bool& held) {
    stream = part ? streamThrough(part, kind) : InputStream();
    held = true;
  }

  // Kept out of line so switching runs adds nothing to the block decode path.
  [[gnu::noinline]] void reselectRunForBlock(int32_t blockOrd) {
    auto key = blockOrd + 1;
    auto start = [](const auto& candidate) { return candidate.firstBlockOrd; };
    selectRun(findRun(key, start));
  }

  template <class Key, class Start>
  const field_parts::TermRun* findRun(Key key, Start start) const {
    return findRun(key, start, run);
  }

  template <class Key, class Start>
  const field_parts::TermRun* findRun(Key key, Start start, const field_parts::TermRun* from) const {
    if (key <= start(*from)) {
      // Random backward seek.
      return std::lower_bound(runs, from, key,
          [&](const auto& candidate, Key ordinal) { return start(candidate) < ordinal; }) - 1;
    }
    return runs + screaming::gallopLowerBound(
        from - runs + 1, runCount, key, [&](int64_t i) { return start(runs[i]); }) - 1;
  }

  const field_parts::TermRun* runForOrd(int64_t targetOrd, const field_parts::TermRun* from) const {
    return findRun(targetOrd + 1, [](const auto& candidate) { return candidate.firstTermOrd; }, from);
  }

  void checkBlockOrdinal(int32_t blockOrdinal) const;
  size_t bindGuideBlock(int32_t blockOrdinal, ReadView remaining);
  BlockPart checkedBlockPart(int32_t blockOrdinal, uint64_t start, uint64_t end) const;
  const field_parts::TermRun* checkedRunForOrd(int32_t targetOrd) const;
  [[noreturn]] static void invalidBlockOffsets();

  void checkBlockExtent(int32_t blockOrdinal, uint64_t start, uint64_t end) const {
    if (start >= end || end > termData->dictionaryBytes || end - start > Postings::MAX_TERM_BLOCK_BYTES
        || (blockOrdinal == 0 && start != 0)) [[unlikely]] {
      invalidBlockOffsets();
    }
  }

  void selectRun(const field_parts::TermRun* selected) {
    run = selected;
    bool hasNext = run + 1 != runs + runCount;
    runLastTermOrd = hasNext ? (run + 1)->firstTermOrd - 1 : totals.numTerms - 1;
    runEndBlockOrd = hasNext ? (run + 1)->firstBlockOrd : numTermBlocks;
    docsHeldBytes = 0;
    runPositionsHeld = false;
  }

  // Offset of a term block within termsIS. Blocks are contiguous across runs.
  int64_t blockOffset(int32_t block) const {
    assert(block >= 0 && block < numTermBlocks);
    return (int64_t) LinearPack::select64(blockOffsets, (uint32_t) block, blockOffsetBits, blockOffsetMask);
  }


  PackedTerm firstTermForNextBlock(int32_t nextBlock) const {
    if (windowed) [[unlikely]] return windowFirstTerm(nextBlock);
    return termsIS.readPackedTerm(blockOffset(nextBlock));
  }

  ReadView windowBlock(int32_t block) const;
  const DictionaryView& pieceForBlock(int32_t block) const;
  ReadView windowBlock(const DictionaryView& piece, int32_t block) const;
  PackedTerm windowFirstTerm(int32_t block) const;
  void readWindowBlock();
  void seekWindowBlock(std::string_view target);

  // Seeks to termBlockIndex and reads the eager block-entry state from the
  // format written by TextWriter::flushTerms: header values, hash pointer,
  // prefix/suffix length run pointers, suffix blob pointer, and metadata start.
  // It does not parse metadata run byte lengths or decode any stats/postings
  // metadata.  Those happen on demand in decodeStats and decodePostings.
  void readTermBlock() {
    if (windowed) [[unlikely]] {
      readWindowBlock();
      return;
    }
    assert(termsIS.ptr() != nullptr);
    termsIS.seek(blockOffset(termBlockIndex));
    decodeTermBlock(termsIS, termsIS.ptr(
        termBlockIndex + 1 < numTermBlocks ? blockOffset(termBlockIndex + 1) : termsIS.size()));
  }

  // Both entries decode the supplied stream; its end bounds the metadata runs.
  template<bool Bounded = false>
  [[gnu::always_inline]] void decodeTermBlock(InputStream& input, const char* end) {
    blockLimit = end;
    if (termBlockIndex < run->firstBlockOrd
        || termBlockIndex >= runEndBlockOrd) [[unlikely]] {
      reselectRunForBlock(termBlockIndex);
    }
    startingOrd = run->firstTermForBlock(termBlockIndex);
    ordInBlock = 0;
    maxOrdInBlock = (int32_t) std::min<int64_t>(Postings::TERMS_BLOCK_SIZE - 1,
                                                runLastTermOrd - startingOrd);

    // see TextWriter::flushTerms
    auto vlong = [&] {
      if constexpr (Bounded) return input.checkedVlong();
      else return input.readVlong();
    };
    startingTerm = (Bounded) ? input.checkedPackedTerm() : input.readPackedTerm();
    locOfDocsForTermBlock = (int64_t)vlong();
    locOfPositionsForTermBlock = 0;
    if (FieldType::hasPositions(flags)) {
      locOfPositionsForTermBlock = (int64_t)vlong();
    }
    if constexpr (Bounded) input.require(2);
    blockPrefixLen = (uint8_t) input.readByte();
    uint8_t pulsedMaskCode = (uint8_t) input.readByte();
    if constexpr (Bounded) {
      if (pulsedMaskCode > Postings::PULSED_MASK_EXPLICIT) {
        throw SegmentCorruptError("invalid term block pulse mask code");
      }
    }
    if (pulsedMaskCode == Postings::PULSED_MASK_EXPLICIT) {
      if constexpr (Bounded) input.require(sizeof(pulsedMask));
      memcpy(&pulsedMask, input.ptr(), sizeof(pulsedMask));
      input.skip(sizeof(pulsedMask));
    } else {
      if constexpr (!Bounded) {
        assert(pulsedMaskCode == Postings::PULSED_MASK_NONE || pulsedMaskCode == Postings::PULSED_MASK_ALL);
      }
      pulsedMask = pulsedMaskCode == Postings::PULSED_MASK_ALL ? validPulsedMask() : 0;
    }
    suffixBytesTotal = (Bounded) ? input.checkedVint() : input.readVint();
    if constexpr (Bounded) input.require(3 * maxOrdInBlock + 1 + (int64_t)suffixBytesTotal);

    copyIntoTerm((char*) currTerm.ptr(), (const char*) startingTerm.ptr(), startingTerm.memorySize());
    // The block's first term is not delta-coded against anything, so nothing is
    // known to be shared with whatever term preceded it.
    sharedLen = 0;

    // remember, then skip over the term hashes... one byte per hash.
    termHashes = input.ptr();
    input.skip(maxOrdInBlock+1);  // ords are 0 based, so add 1 for the number of them. maxOrdInBlock is also inclusive (not one past the end)

    prefixLens = input.ptr();
    input.skip(maxOrdInBlock);
    suffixLens = input.ptr();
    input.skip(maxOrdInBlock);
    suffixBlob = input.ptr();
    suffixCursor = suffixBlob;
    input.skip(suffixBytesTotal);
    metadataRuns = input.ptr();
    assert(metadataRuns <= end);

#ifndef NDEBUG
    // The cursor walks the blob by suffixLens alone, so the writer's declared
    // blob size has to be exactly what those lengths add up to.
    if constexpr (!Bounded) {
      uint32_t suffixBytes = 0;
      for (int32_t i = 0; i < maxOrdInBlock; i++) suffixBytes += (uint8_t)suffixLens[i];
      assert(suffixBytes == suffixBytesTotal);
    }
#endif

    statsDecoded = false;
    postingsDecoded = false;
    metadataRunsParsed = false;
  }

private:
  // The scan loop steps repeatedly on rejection.
  LUXIR_INLINE bool nextTermInScan(auto&& loadBlock) {
    if (ordInBlock == maxOrdInBlock) [[unlikely]] {
      if (termBlockIndex + 1 >= numTermBlocks) {
        return false;
      }
      loadBlock(termBlockIndex + 1);
      return true;
    }

    readNextTermInBlock();
    return true;
  }

  LUXIR_INLINE bool nextTermInScan() {
    return nextTermInScan([this](int32_t block) { termBlockIndex = block; readTermBlock(); });
  }

public:
  /// Advances to the next term, or returns false and leaves the ordinal alone.
  bool nextTerm() { return nextTermInScan(); }
  // Each cursor owns the current windows and advises the next before crossing into it.
  class Scan {
    friend class TermsEnum;
    struct Window {
      ReadPart part;
      uint64_t size;
      uint64_t start = 0;
      uint64_t advised = 0; // End of the latest advisory extent.
      ReadView view = {};
      std::optional<OperationReadScope> owner; // Protects a cached view until the next pin.

      explicit Window(ReadPart part) : part(part), size(part.whole().extent().length()) {}
      void reset();
      void pin(uint64_t offset, uint64_t count);
      bool covers(uint64_t offset, uint64_t count) const;
      void advise(ReadRound& round, uint64_t offset, uint64_t count);
    };
    Window offsets;
    Window blocks;
    uint64_t width; // Zero keeps just one block pinned.
    bool direct;
    int32_t pastBlock = 0; // First block outside the current body window.

    uint64_t offsetWidth() const;
    void load(TermsEnum& terms, int32_t ordinal);
    BlockExtent refill(TermsEnum& terms, int32_t ordinal, uint64_t offset, uint64_t count);
    void adviseNext(const TermsEnum& terms);
  public:
    Scan(const TermsEnum& terms, uint64_t blockWindow);
    // The window for each of `scans` side by side: a fraction of the cache,
    // leaving room for prefetched windows, concurrent builds, point reads and
    // physical chunk rounding.
    static uint64_t windowFor(uint64_t cacheBytes, uint64_t scans) {
      return std::min<uint64_t>(4 << 20, std::bit_floor(cacheBytes / 8 / scans));
    }
    void adviseFirst(ReadRound& round);
  };

  LUXIR_INLINE bool nextTerm(Scan& scan) {
    return nextTermInScan([&](int32_t ordinal) { scan.load(*this, ordinal); });
  }

  template<class F>
  void forEachDocFreq(Scan& scan, F&& callback) {
    for (int32_t block = 0; block < numTermBlocks; ++block) {
      scan.load(*this, block);
      decodeStats();
      for (int32_t i = 0; i <= maxOrdInBlock; ++i) {
        callback(startingOrd + i, (int32_t)docFreqs[(size_t)i]);
      }
    }
  }

protected:
  // reads the next term in the block with no checking if one runs off the end of the block.
  LUXIR_INLINE void readNextTermInBlock() {
    assert(ordInBlock < maxOrdInBlock);
    ordInBlock++;
    uint32_t prefixLen = (uint8_t) prefixLens[ordInBlock - 1];
    uint32_t suffixLen = (uint8_t) suffixLens[ordInBlock - 1];
    const char* suffix = suffixCursor;
    assert(suffix >= suffixBlob && suffix + suffixLen <= suffixBlob + suffixBytesTotal);
    suffixCursor = suffix + suffixLen;

    const char* data = currTerm.data();
    uint32_t len = currTerm.size();
    assert(len == currTerm.size());
    // Suffixes are short: usually one fixed 16-byte move (copyIntoTerm).

    assert(blockPrefixLen <= len);
    [[maybe_unused]] uint32_t factoredLen = len - blockPrefixLen;
    assert(prefixLen <= factoredLen);
    assert(blockPrefixLen + prefixLen + suffixLen <= PackedTerm::MAX_LEN);
    // The shared prefix ends at a differing byte or the end of the preceding term.
    assert(prefixLen == factoredLen || data[blockPrefixLen + prefixLen] != *suffix);

    copyIntoTerm(const_cast<char*>(data + blockPrefixLen + prefixLen), suffix, suffixLen);
    currTerm.setSize(blockPrefixLen + prefixLen + suffixLen);
    // These bytes come from the preceding term and form the shared prefix.
    sharedLen = (int32_t) (blockPrefixLen + prefixLen);
  }

  // Find the block whose separator key is the greatest one that is <= target,
  // then seek to and load that block, leaving the enum at ord 0 of it.
  // Targets in a gap between two blocks route to the later block; such targets
  // cannot be existing terms, and seekCeil must be able to land on that block.
  // Shared by seek(), seekCeilForward(), and seekCeil().
  void seekBlock(std::string_view target, int32_t firstBlock) {
    if (windowed) [[unlikely]] {
      seekWindowBlock(target);
      return;
    }
    TrieReader trie(trieBase, (uint64_t)termData->trieRootOffset, numTermBlocks);
    termBlockIndex = trie.floorBlock(target);
    assert(termBlockIndex >= firstBlock);
    readTermBlock();
  }

public:
  // A seek can land arbitrarily far from where the enum was, so every seek ends
  // by dropping the shared prefix back to 0 (see sharedPrefixLen).  The
  // nTerms == 0 early returns need no such reset: sharedLen can only become
  // nonzero by advancing within a block, which an empty field never does.
  bool seek(std::string_view target) {
    skipCount(SkipStats::termDictionarySeeks);
    if (!termData) return false;
    seekBlock(target, 0);
    bool found = seekInBlock(target);
    sharedLen = 0;
    return found;
  }

  /// Forward-only ceil for sorted iteration. Target must be >= the current
  /// term. Positions on the smallest term >= target and returns true, or
  /// returns false at dictionary exhaustion. Unlike seekCeil, this never
  /// restarts before the current block.
  bool seekCeilForward(std::string_view target) {
    if (!termData) return false;
    if (windowed) [[unlikely]] return seekCeil(target);
    if (termBlockIndex < 0) {
      termBlockIndex = 0;
      readTermBlock();
    } else {
      assert(!(target < term()));
    }

    int32_t nextBlock = termBlockIndex + 1;
    bool beyondCurrentBlock = (nextBlock < numTermBlocks) &&
        !(target < firstTermForNextBlock(nextBlock));

    if (beyondCurrentBlock) {
      // Load the block that may contain target, positioning at ord 0.  We
      // then fall into the same linear scan as the in-block case.  We do not
      // use seekInBlock here: its hash skip stops at the first hash-colliding term
      // past the target on a miss, leaving the enum beyond the true insertion
      // point, which would break the next seekForward (the post-miss position
      // must be the smallest term >= target for forward iteration to work).
      seekBlock(target, nextBlock);
    }

    while (term() < target) {
      if (!nextTerm()) {
        sharedLen = 0;
        return false;
      }
    }
    sharedLen = 0;
    return true;
  }

  /// Forward-only exact seek. On a miss with a ceil, remains positioned on
  /// that ceil; on exhaustion, remains on the last term.
  bool seekForward(std::string_view target) {
    // Historical callers treat an out-of-order target as a plain miss. Keep
    // that exact-seek behavior while seekCeilForward retains its stronger
    // monotonic precondition and positioned result contract.
    if (termBlockIndex >= 0 && target < term()) return false;
    return seekCeilForward(target) && term() == target;
  }

  /// Positions on the smallest term that is >= target.
  /// May move backward, so it can be called from any current position.
  /// Returns true with term() and ord() valid if such a term exists, or false
  /// if target sorts after every term.  To detect an exact match, compare
  /// term() to target after a true return.
  bool seekCeil(std::string_view target) {
    if (!termData) return false;
    // Start from the block whose first term is the greatest one <= target.
    seekBlock(target, 0);
    // nextTerm() can cross block boundaries, so this also handles a target
    // between the last term of one block and the first term of the next.
    bool found;
    for (;;) {
      auto cmp = term() <=> target;
      if (cmp >= 0) { found = true; break; }        // first term >= target
      if (!nextTerm()) { found = false; break; }    // target is past the last term
    }
    sharedLen = 0;
    return found;
  }

protected:
  bool seekInBlock(std::string_view target) {
    // TODO: rather than hashing every call, have an option to pass it in?
    char hash = (char)XXH3_64bits(target.data(), target.size());
    int lastOrd = ordInBlock - 1; // check the current term we are on.
    for(;;) {
      const char* first = termHashes + (lastOrd + 1);
      auto* match = (const char*)memchr(first, (uint8_t)hash, (size_t)(maxOrdInBlock - lastOrd));
      if (!match) return false;
      int32_t matchOrd = (int32_t)(match - termHashes);
      if (ordInBlock < matchOrd) stepOrJump(matchOrd);

      // Since the hash code matched, do actual comparison.  A test for equality would be faster if it's a match, but
      // we also want to handle the case where we went too far.
      auto cmp = term() <=> target;
      if (cmp == 0) return true;
      if (cmp > 0) return false;
      // if the term we just saw was smaller, continue where we left off
      lastOrd = ordInBlock;
    }
  }

  // Positions on the first term of the block containing the ordinal, if it exists.
  bool seekBlockOf(int64_t targetOrd) {
    if (targetOrd < 0 || targetOrd >= totals.numTerms) return false;
    auto target = blockForOrd((int32_t)targetOrd);
    if (run != target.run) selectRun(target.run);
    termBlockIndex = target.ordinal;
    readTermBlock();
    return true;
  }

public:
  struct DocFreqBlock {
    int64_t firstOrd;  // 0-based ord of docFreqs[0]
    std::span<const uint32_t> docFreqs;
  };

  // The docFreqs of the whole term block holding 0-based targetOrd. Stats are
  // bulk-decoded once per block and no term bytes are rebuilt, so a walk over
  // consecutive blocks in either direction costs one decode per block. The
  // enum stays on a term of that block (its first, after a block load), so
  // seekOrd and nextTerm work as usual afterwards. The span is valid until
  // the enum moves to another block.
  DocFreqBlock docFreqBlock(int64_t targetOrd) {
    if (targetOrd < startingOrd || targetOrd > startingOrd + maxOrdInBlock) {
      if (!seekBlockOf(targetOrd)) return {-1, {}};
    }
    decodeStats();
    return {startingOrd, std::span<const uint32_t>(
        docFreqs.data(), (size_t) maxOrdInBlock + 1)};
  }

  // An Exact cursor seeking by ordinal borrows offsets from the enclosing
  // read scope. Only its current dictionary block needs a replaceable pin.
  // A forward walk sets `window` to pin that many dictionary bytes at a time
  // instead of one block, so a cold file is not read block by block.
  struct OrdinalCursor {
    std::optional<OperationReadScope> pin;
    ReadView bytes;
    uint64_t window = 0;
    uint64_t windowStart = 0;  // dictionary offset of `windowed`
    ReadView windowed;
  };
  void seekOrd(int64_t targetOrd, OrdinalCursor& block);

  // Positions at an existing zero-based term ordinal.
  void seekOrd(int64_t targetOrd) {
    if (seekOrdInBoundBlock(targetOrd)) return;
    if (seekBlockOf(targetOrd)) advanceOrdInBlock(targetOrd);
  }

  // Positions at a zero-based ordinal at or after the cursor in the bound block.
  void advanceOrdInBlock(int64_t targetOrd) {
    int64_t local = targetOrd - startingOrd;
    assert(local >= ordInBlock && local <= maxOrdInBlock);
    stepOrJump((int32_t)local);
  }

private:
  template<bool Check = false>
  void advanceLocalOrd(int32_t local);

  // Up to this many steps cost less than setting up a jump.
  static constexpr int32_t MAX_STEPS = 4;

  [[gnu::always_inline]] void stepOrJump(int32_t local) {
    if (local - ordInBlock > MAX_STEPS) advanceLocalOrd(local);
    else while (ordInBlock < local) readNextTermInBlock();
    sharedLen = 0;
  }

public:

  // The caller owns the complete dictionary views for this cursor.
  void seekOrdCovered(int32_t ordinal, const char* blocks, const char* offsets) {
    if (seekOrdInBoundBlock(ordinal)) return;
    bindCoveredBlock(ordinal, blocks, offsets);
  }

  void bindCoveredBlock(int32_t ordinal, const char* blocks, const char* offsets);

  // Pair one fresh TermsEnum with one BoundedOrdinals and fixed whole views, with no intervening ordinary seeks.
  struct BoundedOrdinals {
    struct Header {
      PackedTerm firstTerm;
      const char* hashes;
      const char* prefixLengths;
      const char* suffixLengths;
      const char* suffixes;
      const char* metadata;
      const char* end;
      int64_t firstOrdinal;
      int64_t docsBase;
      int64_t positionsBase;
      int32_t lastLocalOrdinal;
      uint32_t pulsed;
      uint32_t suffixBytes;
      uint8_t blockPrefix;
    };

    struct Block {
      int32_t ordinal = -1;
      int32_t through = -1; // Last term proved to fit, including the header at zero.
      Header header; // Read only after the header has been proved.
    };

    std::array<Block, 8> blocks;
    Block* current = nullptr;
#ifndef NDEBUG
    const TermsEnum* reader = nullptr;
    ReadView blocksView;
    const char* offsetsView = nullptr;
    int32_t lastLocalOrdinal = -1;
#endif

    Block& select(int32_t ordinal) {
      current = &blocks[(uint32_t)ordinal % blocks.size()];
      if (current->ordinal != ordinal) {
        current->ordinal = ordinal;
        current->through = -1;
        current->header.end = nullptr;
      }
      return *current;
    }
  };

  // The immutable whole views include readable slack for short term copies.
  [[gnu::always_inline]] void seekOrdBounded(
      int32_t ordinal, ReadView blocks, const char* offsets, BoundedOrdinals& bounds) {
#ifndef NDEBUG
    if (!bounds.reader) {
      assert(termBlockIndex == -1);
      bounds.reader = this;
      bounds.blocksView = blocks;
      bounds.offsetsView = offsets;
    }
    assert(bounds.reader == this && bounds.blocksView.data() == blocks.data() &&
           bounds.blocksView.size() == blocks.size() && bounds.offsetsView == offsets);
    assert(bounds.lastLocalOrdinal == ordInBlock);
    assert(!bounds.current || bounds.current->ordinal == termBlockIndex);
#endif
    int64_t local = ordinal - startingOrd;
    if ((uint64_t)local >= (uint64_t)(maxOrdInBlock + 1)) {
      bindBoundedBlock(ordinal, blocks, offsets, bounds);
      local = ordinal - startingOrd;
    }
#ifndef NDEBUG
    bounds.lastLocalOrdinal = (int32_t)local;
#endif
    if (local == ordInBlock) return;
    if (local < ordInBlock) rewindBoundBlock();
    auto& through = bounds.current->through;
    if (local <= through) {
      advanceLocalOrd<false>((int32_t)local);
    } else {
      if (ordInBlock < through) advanceLocalOrd<false>(through);
      advanceLocalOrd<true>((int32_t)local);
      through = (int32_t)local;
    }
  }

private:
  void bindUnprovedOrdinalBlock(ReadView blocks, const char* offsets, BoundedOrdinals::Block& proof);

  [[gnu::always_inline]] void bindBoundedBlock(
      int32_t ordinal, ReadView blocks, const char* offsets, BoundedOrdinals& bounds) {
    auto block = blockForOrd(ordinal);
    auto& proof = bounds.select(block.ordinal);
    if (run != block.run) [[unlikely]] selectRun(block.run);
    termBlockIndex = block.ordinal;
    if (!proof.header.end) {
      bindUnprovedOrdinalBlock(blocks, offsets, proof);
      return;
    }
    const auto& header = proof.header;
    startingTerm = header.firstTerm;
    termHashes = header.hashes;
    prefixLens = header.prefixLengths;
    suffixLens = header.suffixLengths;
    suffixBlob = header.suffixes;
    metadataRuns = header.metadata;
    blockLimit = header.end;
    startingOrd = header.firstOrdinal;
    locOfDocsForTermBlock = header.docsBase;
    locOfPositionsForTermBlock = header.positionsBase;
    maxOrdInBlock = header.lastLocalOrdinal;
    pulsedMask = header.pulsed;
    suffixBytesTotal = header.suffixBytes;
    blockPrefixLen = header.blockPrefix;
    rewindBoundBlock();
    statsDecoded = false;
    postingsDecoded = false;
    metadataRunsParsed = false;
  }

  void rewindBoundBlock() {
    copyIntoTerm((char*)currTerm.ptr(), (const char*)startingTerm.ptr(), startingTerm.memorySize());
    ordInBlock = 0;
    suffixCursor = suffixBlob;
    sharedLen = 0;
  }

public:
  // Reposition using only the bound block, including a rewind to its saved first term.
  [[gnu::always_inline]] bool seekOrdInBoundBlock(int64_t targetOrd) {
    uint64_t local = (uint64_t)targetOrd - (uint64_t)startingOrd;
    if (local >= (uint64_t)(maxOrdInBlock + 1)) return false;
    if ((int32_t)local < ordInBlock) rewindBoundBlock();
    stepOrJump((int32_t)local);
    return true;
  }


  // TODO: a push interface that can more quickly/directly handle pulsed postings while allowing inlining?
  // That could also handle differences between block and doc
};

}
