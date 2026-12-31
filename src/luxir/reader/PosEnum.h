// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "DocsEnum.h"

namespace luxir {

// Position ordinals are indexes into the term-global positions list for
// non-pulsed positions. DocsEnumImpl owns doc/freq alignment; PosEnum owns the
// mutable position stream and decoder state.
class PosEnum {
  DocsPosEnum& docsEnum;
  InputStream posIS;
  int32_t* posBuf;
  int64_t posOrd = 0;
  int32_t posBufIdx = 0;
  int32_t posBufEnd = 0;
  int32_t posBufLimit = 0;
  int32_t pos = -1;
  bool positionBatchActive = false;
  int32_t pb[Postings::POSITIONS_BLOCK_SIZE];

  // Returns the ordinal of the final position in the last full encoded block.
  // A term with fewer than one block of positions returns -1.
  static int64_t lastBlockEncodedPosOrd(uint64_t ttf) {
    return (ttf & ~(Postings::POSITIONS_BLOCK_SIZE - 1)) - 1;
  }

  void applyPendingSeek() {
    if (!docsEnum.pendingPosSeekValid) {
      return;
    }

    int64_t candidateOrd = docsEnum.pendingPosBlockOrd;
    int64_t candidateOffset = docsEnum.pendingPosStreamOffset;
    docsEnum.pendingPosSeekValid = false;
    int64_t streamOrd = posOrd + (posBufEnd - posBufIdx);
    if (candidateOrd <= streamOrd) {
      return;
    }

    posIS.seek(candidateOffset);
    posOrd = candidateOrd;
    // A seek invalidates every boundary derived from the old buffer.
    posBufIdx = posBufEnd = posBufLimit = 0;
    skipCount(SkipStats::posSeeks);
  }

  static void decodeBlock(InputStream& input, int32_t* out) {
    uint32_t count = Postings::POSITIONS_BLOCK_SIZE;
    input.skip(IndexCodec::posCodec.decodeBlock(input.ptr(), input.left(), (uint32_t*)out, count));
    assert(count == Postings::POSITIONS_BLOCK_SIZE);
    skipCount(SkipStats::posBlocksDecoded);
  }

  bool ensurePositionDeltaAvailable() {
    if (posBufIdx < posBufLimit) {
      return true;
    }

    int64_t leftToRead = docsEnum.cumulativeTermFreq - posOrd;
    if (leftToRead <= 0) {
      assert(posOrd == docsEnum.cumulativeTermFreq);
      return false;
    }

    if (posBufEnd > posBufLimit) {
      posBufLimit = (int32_t) std::min(
          (int64_t) posBufEnd, (int64_t) posBufIdx + leftToRead);
      return true;
    }

    assert(posBufLimit == posBufEnd);
    if (posOrd <= lastBlockEncodedPosOrd(docsEnum.ttf)) {
      decodeBlock(posIS, posBuf);
      posBufIdx = 0;
      posBufEnd = Postings::POSITIONS_BLOCK_SIZE;
      posBufLimit = (int32_t) std::min((int64_t) posBufEnd, leftToRead);
    } else {
      assert(leftToRead < Postings::POSITIONS_BLOCK_SIZE);
      posBufIdx = 0;
      posBufEnd = (int32_t) leftToRead;
      posBufLimit = posBufEnd;
      for (int32_t i = posBufIdx; i < posBufEnd; i++) {
        posBuf[i] = (int32_t) posIS.readVint();
      }
    }
    return true;
  }

  void finishPositionBatch() {
    positionBatchActive = false;
    docsEnum.positionBatchActive = false;
  }

public:
  static constexpr int32_t END = PostingsReader::END;

  // One document owns the entire position stream. There is no docs stream
  // to align, and a single position is inline in the dictionary.
  template <class Emit>
  static bool visitPulsed(const TermsEnum::PostingsState& state, Emit&& emit) {
    assert(state.hasPositions && state.docsStart == state.docsEnd && state.totalTermFreq > 0);
    if (state.totalTermFreq == 1) return emit(state.pulsedPos - 1);
    auto input = state.posIS;
    assert(input.offset() == state.posStart);
    int32_t pos = -1;
    auto left = state.totalTermFreq;
    for (; left >= Postings::POSITIONS_BLOCK_SIZE; left -= Postings::POSITIONS_BLOCK_SIZE) {
      int32_t block[Postings::POSITIONS_BLOCK_SIZE];
      decodeBlock(input, block);
      for (auto delta : block) if (!emit(pos += delta)) return false;
    }
    while (left-- > 0) if (!emit(pos += (int32_t)input.readVint())) return false;
    return true;
  }

  explicit PosEnum(DocsPosEnum& docsEnum)
      : docsEnum(docsEnum), posIS(docsEnum.positionInput), posBuf(pb) {
    assert(docsEnum.hasPositions);
    assert(!docsEnum.positionTrackingEnabled);
    assert(docsEnum.docid == -1);
    assert(docsEnum.docOrd == 0);
    assert(docsEnum.docBufIdx == 0);
    assert(!docsEnum.blockMode);
    assert(!docsEnum.docsOnlyConsumed);
    assert(!docsEnum.docBlockResident);
    assert(!docsEnum.scoredProbeActive);
    assert(!docsEnum.positionBatchActive);
    docsEnum.enablePositionTracking();

    if (docsEnum.docsSize == 0 && docsEnum.ttf == 1) {
      // A pulsed single-occurrence term inlines its position in the term
      // dictionary; any other pulsed term reads the positions stream.
      posBuf[0] = docsEnum.pulsedPosition;
      posBufEnd = posBufLimit = 1;
    } else {
      assert(posIS.offset() == docsEnum.posStartLoc);
    }
  }

  PosEnum(const PosEnum&) = delete;

  template<auto Poll = nullptr>
  void startPositions() {
    assert(!docsEnum.docBlockResident);
    assert(!docsEnum.docsOnlyConsumed);
    assert(!docsEnum.scoredProbeActive);
    assert(!docsEnum.positionBatchActive);
    assert(!positionBatchActive);
    assert(docsEnum.positionTrackingEnabled);
    docsEnum.materializePendingPositionRepair();
    applyPendingSeek();
    pos = -1;
    size_t skipped = 0;
    while (posOrd < docsEnum.posOrdStart) {
      if constexpr (Poll != nullptr) if ((skipped++ & 63) == 0) Poll();
      auto numToSkip = docsEnum.posOrdStart - posOrd;
      auto leftInBlock = posBufEnd - posBufIdx;

      if (numToSkip <= leftInBlock) {
        posBufIdx += (int32_t) numToSkip;
        posOrd += numToSkip;
        posBufLimit = posBufIdx + std::min(docsEnum.tfreq, posBufEnd - posBufIdx);
        return;
      }

      posOrd += leftInBlock;
      numToSkip -= leftInBlock;
      posBufIdx = posBufEnd;

      if (numToSkip >= Postings::POSITIONS_BLOCK_SIZE) {
        auto bytesSkipped = IndexCodec::posCodec.skipBlock(posIS.ptr(), posIS.left());
        posIS.skip(bytesSkipped);
        posOrd += Postings::POSITIONS_BLOCK_SIZE;
        skipCount(SkipStats::posBlocksSkipped);
        posBufIdx = posBufEnd = posBufLimit = 0;
        continue;
      }

      if (docsEnum.posOrdStart > lastBlockEncodedPosOrd(docsEnum.ttf)) {
        for (int64_t i = 0; i < numToSkip; i++) {
          auto delta = posIS.readVint();
          unused(delta);
        }
        posOrd += numToSkip;
        assert(posOrd == docsEnum.posOrdStart);
        posBufIdx = posBufEnd = posBufLimit = 0;
        return;
      }

      decodeBlock(posIS, posBuf);
      posBufIdx = 0;
      posBufEnd = Postings::POSITIONS_BLOCK_SIZE;
      posBufLimit = std::min(posBufEnd, docsEnum.tfreq);
    }
  }

  int32_t nextPosition() {
    assert(!docsEnum.docBlockResident);
    assert(!docsEnum.scoredProbeActive);
    assert(!docsEnum.positionBatchActive);
    assert(!positionBatchActive);
    if (!ensurePositionDeltaAvailable()) {
      pos = END;
      return pos;
    }
    auto delta = posBuf[posBufIdx++];
    posOrd++;
    pos += delta;
    return pos;
  }

  std::span<const int32_t> nextPositionDeltaSpan() {
    assert(!docsEnum.docBlockResident);
    assert(!docsEnum.scoredProbeActive);
    assert(!docsEnum.positionBatchActive);
    assert(!positionBatchActive);
    if (!ensurePositionDeltaAvailable()) {
      return {};
    }
    int32_t start = posBufIdx;
    posBufIdx = posBufLimit;
    posOrd += posBufLimit - start;
    return {posBuf + start, (size_t) (posBufLimit - start)};
  }

  int32_t advancePosition(int32_t target) {
    assert(!docsEnum.docBlockResident);
    assert(!docsEnum.scoredProbeActive);
    while (pos < target) {
      nextPosition();
    }
    return pos;
  }

  void beginPositionDeltaBatch(int32_t docCount) {
    assert(!positionBatchActive);
    startPositions();
    int64_t batchEndOrd = docsEnum.beginPositionDeltaBatchDocs(docCount);
    posBufLimit = (int32_t) std::min(
        (int64_t) posBufEnd, (int64_t) posBufIdx + batchEndOrd - posOrd);
    assert(batchEndOrd > posOrd);
    positionBatchActive = true;
  }

  std::span<const int32_t> nextPositionDeltaBatchSpan(int64_t maxCount) {
    assert(positionBatchActive);
    assert(docsEnum.positionBatchActive);
    assert(maxCount > 0);
    if (!ensurePositionDeltaAvailable()) {
      finishPositionBatch();
      return {};
    }
    int32_t start = posBufIdx;
    int64_t available = posBufLimit - posBufIdx;
    int32_t count = (int32_t) std::min(available, maxCount);
    posBufIdx += count;
    posOrd += count;
    assert(posOrd <= docsEnum.cumulativeTermFreq);
    if (posOrd == docsEnum.cumulativeTermFreq) {
      finishPositionBatch();
    }
    return {posBuf + start, (size_t) count};
  }
};

}
