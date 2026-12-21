// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <span>
#include <type_traits>

#include "luxir/query/Query.h"

namespace luxir {

struct PointsMaterialize {
  struct Materialized {
    std::span<int32_t> docs;
    uint64_t* words = nullptr;
  };

  static uint64_t arrayLimit(int32_t maxDoc) {
    // Point traversal emits docids in value order. Switch before the memory
    // break-even (maxDoc/32) to avoid sorting moderately sparse result sets.
    return ((uint64_t)(uint32_t)maxDoc + 127) >> 7;
  }

  static bool useBitset(uint64_t expected, int32_t maxDoc) {
    return expected > arrayLimit(maxDoc);
  }

  // Prices in point emissions (see Query::Demand) shared by the points
  // producers and the column verifiers they compete with. Bitset words and
  // the sorted array were measured by forcing each arm under a 35-candidate
  // pull lead (5M docs, one segment, 2026-10-28). One verification costs
  // about a cache miss at the sparse candidate densities where verifying can
  // win: fitted on that board's forced-arm oracle for numeric ranges, and
  // flat from 5 to 40 for geo boxes on the two-filter boards (2026-10-28).
  static constexpr double WORD_POINTS = 0.15;   // zero one bitset word
  static constexpr double ARRAY_POINTS = 10;    // one point through the sorted array
  static constexpr double VERIFY_POINTS = 20;   // verify one candidate in the column
  static constexpr double SCAN_POINTS = 6;      // test one value of a scanned column

  // Verifying `candidates` at `checkPoints` each instead of producing, plus
  // the consumer's own work that producing would spare it
  // (Query::Demand::sparedWork).
  static double verifyPrice(double candidates, const Query::Demand& demand,
                            double checkPoints = VERIFY_POINTS) {
    return checkPoints * candidates + demand.sparedWork;
  }

  // Materializing `emitted` points: into a bitset (a complement fills it
  // before clearing), or below the bitset threshold into an array sorted
  // afterwards.
  static double price(uint64_t emitted, int32_t maxDoc, bool complement = false) {
    if (!complement && !useBitset(emitted, maxDoc)) return ARRAY_POINTS * (double)emitted;
    return (double)emitted
        + (complement ? 2 : 1) * WORD_POINTS * (double)FixedBitSet::sizeInWords(maxDoc);
  }

  static void setRun(FixedBitSet& bits, int32_t begin, int32_t end) {
    if (begin >= end) return;
    int32_t firstWord = begin >> 6;
    int32_t lastWord = (end - 1) >> 6;
    uint64_t firstMask = ~0ULL << (begin & 63);
    uint64_t lastMask = (end & 63) == 0
        ? ~0ULL : (1ULL << (end & 63)) - 1ULL;
    if (firstWord == lastWord) {
      bits.words[firstWord] |= firstMask & lastMask;
      return;
    }
    bits.words[firstWord] |= firstMask;
    for (int32_t word = firstWord + 1; word < lastWord; word++) {
      bits.words[word] = ~0ULL;
    }
    bits.words[lastWord] |= lastMask;
  }

  static void clearRun(FixedBitSet& bits, int32_t begin, int32_t end) {
    if (begin >= end) return;
    int32_t firstWord = begin >> 6;
    int32_t lastWord = (end - 1) >> 6;
    uint64_t firstMask = ~0ULL << (begin & 63);
    uint64_t lastMask = (end & 63) == 0
        ? ~0ULL : (1ULL << (end & 63)) - 1ULL;
    if (firstWord == lastWord) {
      bits.words[firstWord] &= ~(firstMask & lastMask);
      return;
    }
    bits.words[firstWord] &= ~firstMask;
    for (int32_t word = firstWord + 1; word < lastWord; word++) {
      bits.words[word] = 0;
    }
    bits.words[lastWord] &= ~lastMask;
  }

  // Materialized doc sets are exact and source-agnostic, so both scorer
  // representations can serve a WindowFilter regardless of which query
  // produced the points traversal.
  class PointsArrayScorer final : public Query::ConstantScorer {
    std::span<const int32_t> docs;
    int64_t index = -1;
    int32_t docid = -1;

  public:
    PointsArrayScorer(std::span<const int32_t> docs, float constantScore)
      : Query::ConstantScorer(constantScore), docs(docs) {}

    [[gnu::cold]] void reset() override { index = docid = -1; }

    int32_t next() override {
      assert(docid != PostingsReader::END);
      index++;
      return docid = index < (int64_t)docs.size()
          ? docs[(size_t)index] : PostingsReader::END;
    }

    int32_t advance(int32_t target) override {
      assert(docid < target);
      int64_t nextIndex = std::min<int64_t>(index + 1, docs.size());
      if (nextIndex == (int64_t)docs.size()) {
        index = nextIndex;
        return docid = PostingsReader::END;
      }
      const int32_t* base = docs.data();
      const int32_t* end = base + docs.size();
      const int32_t* found = screaming::gallopLowerBound(
          base + nextIndex, end, target);
      index = found - base;
      return docid = found == end ? PostingsReader::END : *found;
    }

    int32_t docId() override { return docid; }

    void fillScoredWindowBits(std::span<uint64_t> words,
                              int32_t min, int32_t max) override {
      fillWindowBits(words, min, max);
    }

    void fillWindowBits(std::span<uint64_t> words, int32_t min,
                        int32_t max) override {
      if (min >= max) return;
      if (docid < min) advance(min);
      // The retained array is already exact. Walk it directly instead of
      // invoking the generic bounded seek for each member of the window.
      while (docid < max) {
        int32_t bit = docid - min;
        words[(size_t)bit >> 6] |= 1ULL << (bit & 63);
        ++index;
        docid = index < (int64_t)docs.size()
            ? docs[(size_t)index] : PostingsReader::END;
      }
    }
  protected:
    void exhaust() override { index = (int64_t)docs.size(); }
  };

  class PointsBitScorer final : public Query::ConstantScorer {
    FixedBitSet bits;
    int32_t limit;
    int32_t docid = -1;

    int32_t seek(int32_t target) {
      if (target >= limit) return docid = PostingsReader::END;
      int32_t found = bits.nextSetBit(target);
      return docid = found == FixedBitSet::MAX_INDEX
          ? PostingsReader::END : found;
    }

  public:
    PointsBitScorer(FixedBitSet bits, float constantScore)
      : Query::ConstantScorer(constantScore), bits(bits), limit(bits.size()) {}

    [[gnu::cold]] void reset() override {
      docid = -1;
      limit = bits.size();
    }

    int32_t next() override {
      assert(docid != PostingsReader::END);
      return seek(docid + 1);
    }
    int32_t advance(int32_t target) override {
      assert(docid < target);
      return seek(target);
    }
    int32_t docId() override { return docid; }
    // Exact members need no verification; the next one past max is a
    // lookahead resume point (see QueryPrep::DocSetScorer::advanceWindow).
    int32_t advanceWindow(int32_t min, int32_t max) override {
      if (min >= max) return max;
      return docid >= min ? docid : seek(min);
    }
    void fillScoredWindowBits(std::span<uint64_t> words,
                              int32_t start, int32_t end) override {
      fillWindowBits(words, start, end);
    }

    void fillWindowBits(std::span<uint64_t> windowBits, int32_t windowStart,
                        int32_t windowEnd) override {
      assert(windowStart >= 0 && windowEnd >= windowStart
          && windowEnd <= limit);
      bits.orRange(windowBits, windowStart, windowEnd);
    }
  };

  class PointsArrayBulkScorer final : public BulkScorer {
    std::span<const int32_t> docs;
    std::span<int32_t> outDocs;
    std::span<float> outScores;
    float constantScore;
    int64_t windowIndex = 0;

    bool accepted(DocSet* filter, int32_t doc) const {
      return filter == nullptr || filter->get(doc);
    }

  public:
    PointsArrayBulkScorer(MemPool& pool, std::span<const int32_t> docs,
                          float constantScore)
        : docs(docs), outDocs(pool.make_span<int32_t>(docs.size())),
          outScores(pool.make_span<float>(docs.size())),
          constantScore(constantScore) {}

    [[gnu::cold]] void reposition(int32_t target) override {
      unused(target);
      assert(target >= 0);
      windowIndex = 0;
    }

    // Bounded windows of exact matches: the default matchNextWindow serves
    // them, as the numeric predicate's bulk plan declares.
    bool supportsMatchWindows() const override { return true; }

    int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                            DocSet* filter, int32_t min, int32_t max) override {
      if (docs.empty() || min >= max
          || (filter != nullptr && filter->card() == 0)) {
        return PostingsReader::END;
      }
      const int32_t* base = docs.data();
      const int32_t* docsEnd = base + docs.size();
      const int32_t* begin = screaming::gallopLowerBound(
          base + windowIndex, docsEnd, min);
      const int32_t* end = screaming::gallopLowerBound(begin, docsEnd, max);
      windowIndex = end - base;
      for (const int32_t* it = begin; it != end; ++it) {
        if (!accepted(filter, *it)) continue;
        if (domainOut != nullptr) domainOut->add(*it);
        count++;
      }
      if (domainOut != nullptr) skipCount(SkipStats::bulkDomainWindowsFed);
      return PostingsReader::END;
    }

    int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min,
                            int32_t max, float minCompetitiveScore) override {
      out.min = min;
      out.max = max;
      out.size = 0;
      out.docs = outDocs;
      out.scores = outScores;
      if (docs.empty() || min >= max || minCompetitiveScore > constantScore
          || (filter != nullptr && filter->card() == 0)) {
        return PostingsReader::END;
      }
      const int32_t* base = docs.data();
      const int32_t* docsEnd = base + docs.size();
      const int32_t* begin = screaming::gallopLowerBound(
          base + windowIndex, docsEnd, min);
      const int32_t* end = screaming::gallopLowerBound(begin, docsEnd, max);
      windowIndex = end - base;
      for (const int32_t* it = begin; it != end; ++it) {
        if (!accepted(filter, *it)) continue;
        outDocs[(size_t)out.size] = *it;
        outScores[(size_t)out.size] = constantScore;
        out.size++;
      }
      return PostingsReader::END;
    }
  };

  // Bitset membership completed front to back as its consumer reads it, for
  // one expected to stop early. Lives in the pool, so no virtual destructor.
  class PrefixFill {
  protected:
    FixedBitSet bits;
    int32_t filled = 0;  // words of [0, filled) are final; a word boundary or the size

    // Complete the words of [filled, end) or more, and advance filled.
    virtual void extend(int32_t end) = 0;

  public:
    static constexpr int32_t STEP = 4096;

    explicit PrefixFill(FixedBitSet bits) : bits(bits) {}

    FixedBitSet bitSet() const { return bits; }

    void require(int32_t end) {
      if (end <= filled) return;
      extend((int32_t)std::min<int64_t>(
          bits.size(), ((int64_t)end + STEP - 1) / STEP * STEP));
      assert(end <= filled);
    }
  };

  class PointsPrefixScorer final : public Query::ConstantScorer {
    PrefixFill& fill;
    FixedBitSet bits;
    int32_t limit;
    int32_t docid = -1;

    // The first match at or after target, looking no further than the step
    // holding end - 1, or END.
    int32_t find(int32_t target, int32_t end) {
      while (target < end) {
        int32_t stepEnd = (int32_t)std::min<int64_t>(
            limit, ((int64_t)target / PrefixFill::STEP + 1) * PrefixFill::STEP);
        fill.require(stepEnd);
        int32_t lastWord = (stepEnd - 1) >> 6;
        int32_t w = target >> 6;
        uint64_t word = bits.words[w] & (~0ULL << (target & 63));
        while (word == 0 && w < lastWord) word = bits.words[++w];
        if (word != 0) return (w << 6) + (int32_t)std::countr_zero(word);
        target = stepEnd;
      }
      return PostingsReader::END;
    }

  public:
    PointsPrefixScorer(PrefixFill& fill, float constantScore)
      : Query::ConstantScorer(constantScore), fill(fill), bits(fill.bitSet()),
        limit(bits.size()) {}

    int32_t next() override {
      assert(docid != PostingsReader::END);
      return docid = find(docid + 1, limit);
    }
    int32_t advance(int32_t target) override {
      assert(docid < target);
      return docid = find(target, limit);
    }
    int32_t docId() override { return docid; }

    // Looks for no match past the window: that would read the column ahead of
    // the consumer.
    int32_t advanceWindow(int32_t min, int32_t max) override {
      if (min >= max) return max;
      if (docid >= min) return docid;
      int32_t doc = find(min, std::min(max, limit));
      if (doc == PostingsReader::END && max < limit) return max;
      return docid = doc;
    }

    void fillScoredWindowBits(std::span<uint64_t> words,
                              int32_t start, int32_t end) override {
      fillWindowBits(words, start, end);
    }

    void fillWindowBits(std::span<uint64_t> windowBits, int32_t windowStart,
                        int32_t windowEnd) override {
      assert(windowStart >= 0 && windowEnd >= windowStart
          && windowEnd <= limit);
      fill.require(windowEnd);
      bits.orRange(windowBits, windowStart, windowEnd);
    }
  };

  class PointsBitBulkScorer final : public BulkScorer {
    static constexpr int32_t WINDOW_SIZE = 4096;
    static constexpr int32_t WINDOW_WORDS = WINDOW_SIZE / 64;

    PrefixFill* fill;  // completes bits as windows reach them, or null
    FixedBitSet bits;
    std::span<uint64_t> windowBits;
    std::span<int32_t> outDocs;
    std::span<float> outScores;
    int32_t windowStart = 0;
    int32_t windowEnd = 0;
    float constantScore;

    static uint64_t validMask(int32_t remaining) {
      if (remaining >= 64) return ~0ULL;
      if (remaining <= 0) return 0;
      return (1ULL << remaining) - 1ULL;
    }

    void loadSource(int32_t min, int32_t max) {
      windowStart = min;
      windowEnd = (int32_t)std::min<int64_t>(
          std::min(bits.size(), max), (int64_t)min + WINDOW_SIZE);
      if (fill != nullptr) fill->require(windowEnd);
      int32_t sourceWords = (int32_t)FixedBitSet::sizeInWords(bits.size());
      for (int32_t w = 0; w < WINDOW_WORDS; w++) {
        int32_t firstDoc = windowStart + (w << 6);
        int32_t remaining = windowEnd - firstDoc;
        if (remaining <= 0) {
          windowBits[(size_t)w] = 0;
          continue;
        }
        int32_t sourceWord = firstDoc >> 6;
        int32_t shift = firstDoc & 63;
        uint64_t source = sourceWord < sourceWords
            ? bits.words[sourceWord] >> shift : 0;
        if (shift != 0 && sourceWord + 1 < sourceWords) {
          source |= bits.words[sourceWord + 1] << (64 - shift);
        }
        windowBits[(size_t)w] = source & validMask(remaining);
      }
    }

    void applyFilter(DocSet* filter) {
      if (filter == nullptr) return;
      if (filter->type == DocSet::BITSET) {
        const auto& filterBits = ((BitDocSet*)filter)->bits();
        int32_t sourceWords = (int32_t)FixedBitSet::sizeInWords(filterBits.size());
        for (int32_t w = 0; w < WINDOW_WORDS; w++) {
          int32_t firstDoc = windowStart + (w << 6);
          int32_t remaining = windowEnd - firstDoc;
          if (remaining <= 0) continue;
          int32_t sourceWord = firstDoc >> 6;
          int32_t shift = firstDoc & 63;
          uint64_t source = sourceWord < sourceWords
              ? filterBits.words[sourceWord] >> shift : 0;
          if (shift != 0 && sourceWord + 1 < sourceWords) {
            source |= filterBits.words[sourceWord + 1] << (64 - shift);
          }
          windowBits[(size_t)w] &= source & validMask(remaining);
        }
        return;
      }
      int32_t nbits = windowEnd - windowStart;
      for (int32_t w = 0; w < WINDOW_WORDS; w++) {
        uint64_t word = windowBits[(size_t)w];
        while (word != 0) {
          int32_t bit = (int32_t)std::countr_zero(word);
          int32_t index = (w << 6) + bit;
          if (index >= nbits) break;
          if (!filter->get(windowStart + index)) {
            windowBits[(size_t)w] &= ~(1ULL << bit);
          }
          word &= word - 1;
        }
      }
    }

    int32_t cardinality() const {
      int32_t count = 0;
      for (uint64_t word : windowBits) count += (int32_t)std::popcount(word);
      return count;
    }

    void fillWindow(DocSet* filter, int32_t min, int32_t max) {
      loadSource(min, max);
      applyFilter(filter);
    }

  public:
    [[gnu::cold]] void reposition(int32_t target) override {
      unused(target);
      assert(target >= 0 && target <= bits.size());
      windowStart = windowEnd = 0;
    }

    PointsBitBulkScorer(MemPool& pool, FixedBitSet bits, float constantScore,
                        PrefixFill* fill = nullptr)
        : fill(fill), bits(bits),
          windowBits(pool.make_span<uint64_t>(WINDOW_WORDS)),
          outDocs(pool.make_span<int32_t>(WINDOW_SIZE)),
          outScores(pool.make_span<float>(WINDOW_SIZE)),
          constantScore(constantScore) {}

    bool supportsMatchWindows() const override { return true; }

    int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                            DocSet* filter, int32_t min, int32_t max) override {
      max = std::min(max, bits.size());
      if (min >= max || (filter != nullptr && filter->card() == 0)) {
        return PostingsReader::END;
      }
      fillWindow(filter, min, max);
      int32_t wordCard = cardinality();
      if (domainOut != nullptr && wordCard != 0) {
        skipCount(SkipStats::bulkDomainWindowsFed);
        domainOut->addWindowWords(
            windowBits.data(), windowStart, windowEnd, wordCard);
      }
      count += wordCard;
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }

    int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min,
                            int32_t max, float minCompetitiveScore) override {
      max = std::min(max, bits.size());
      out.min = min;
      out.max = min;
      out.size = 0;
      out.docs = outDocs;
      out.scores = outScores;
      if (min >= max || (filter != nullptr && filter->card() == 0)) {
        return PostingsReader::END;
      }
      fillWindow(filter, min, max);
      out.min = windowStart;
      out.max = windowEnd;
      if (minCompetitiveScore <= constantScore) {
        int32_t nbits = windowEnd - windowStart;
        for (int32_t w = 0; w < WINDOW_WORDS; w++) {
          uint64_t word = windowBits[(size_t)w];
          while (word != 0) {
            int32_t bit = (int32_t)std::countr_zero(word);
            int32_t index = (w << 6) + bit;
            if (index >= nbits) break;
            outDocs[(size_t)out.size] = windowStart + index;
            outScores[(size_t)out.size] = constantScore;
            out.size++;
            word &= word - 1;
          }
        }
      }
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }
  };

  static Query::Scorer* scorerFor(MemPool& pool,
                                  const Materialized& result,
                                  int32_t maxDoc, float constantScore) {
    if (result.words != nullptr) {
      return pool.make<PointsBitScorer>(FixedBitSet(result.words, maxDoc),
                                        constantScore);
    }
    return pool.make<PointsArrayScorer>(result.docs, constantScore);
  }

  static BulkScorer* bulkFor(MemPool& pool, const Materialized& result,
                             int32_t maxDoc, float constantScore) {
    if (result.words != nullptr) {
      return pool.make<PointsBitBulkScorer>(
          pool, FixedBitSet(result.words, maxDoc), constantScore);
    }
    return pool.make<PointsArrayBulkScorer>(pool, result.docs, constantScore);
  }
};

static_assert(std::is_trivially_destructible_v<PointsMaterialize::PointsArrayScorer>);
static_assert(std::is_trivially_destructible_v<PointsMaterialize::PointsBitScorer>);
static_assert(std::is_trivially_destructible_v<PointsMaterialize::PointsPrefixScorer>);
static_assert(std::is_trivially_destructible_v<PointsMaterialize::PointsArrayBulkScorer>);
static_assert(std::is_trivially_destructible_v<PointsMaterialize::PointsBitBulkScorer>);

} // namespace luxir
