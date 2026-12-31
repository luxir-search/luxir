// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <numeric>
#include <utility>

#include "Query.h"

namespace luxir {

// Bulk scorer over a set-shaped source: a materialized DocSet, or - when docs
// is null - the implicit all-docs set over [0, maxDoc). Cache hits must retain
// a bulk implementation as well as pull/window membership; otherwise the same
// query would lose the dense COUNT route. The null-source form backs match-all
// queries: all-docs intersected with the per-call filter IS the filter, so the
// filter is consumed as the source and the emitted docs need no second check.
class DocSetBulkScorer final : public BulkScorer {
  static constexpr int32_t kWindowSize = DocsEnumMeta::L1_DOCS;
  static constexpr int32_t kWindowWords = (kWindowSize + 63) >> 6;

  DocSet* docs;
  int32_t maxDoc;
  float score;
  ArrayDocSetCursor cursor;  // in an array source
  std::span<int32_t> outDocs;
  std::span<float> outScores;
  std::span<uint64_t> windowBits;

  int32_t endFor(int32_t min, int32_t max) const {
    int32_t bound = std::min(max, maxDoc);
    // Length-first arithmetic: min + kWindowSize would overflow signed int32
    // when min approaches INT_MAX (END-adjacent doc ids).
    return bound - min > kWindowSize ? min + kWindowSize : bound;
  }

  // The set that gives the docs of a window and the one that restricts them,
  // each null if there is none.  An array gives them, the shorter of two.
  std::pair<DocSet*, DocSet*> roles(DocSet* filter) const {
    if (docs == nullptr) return {filter, nullptr};
    bool filterLeads = asArray(filter) != nullptr
        && (docs->type == DocSet::BITSET || filter->card() < docs->card());
    return filterLeads ? std::pair{filter, docs} : std::pair{docs, filter};
  }

  int32_t fillSourceBits(DocSet* source, int32_t min, int32_t end,
                         bool computeCard) {
    assert(source->type == DocSet::BITSET);
    skipCount(SkipStats::countBulkFillCalls);
    const FixedBitSet& sourceBits = ((BitDocSet*) source)->bits();
    int32_t bitCount = end - min;
    int32_t words = (bitCount + 63) >> 6;
    const uint64_t* from = sourceBits.words + (min >> 6);
    int32_t shift = min & 63;
    if (shift == 0) {
      std::memcpy(windowBits.data(), from, (size_t) words * sizeof(uint64_t));
    } else {
      int32_t available = (int32_t) FixedBitSet::sizeInWords(sourceBits.size()) - (min >> 6);
      for (int32_t i = 0; i < words; i++) {
        windowBits[(size_t) i] = from[i] >> shift;
        if (i + 1 < available) windowBits[(size_t) i] |= from[i + 1] << (64 - shift);
      }
    }
    if ((bitCount & 63) != 0) windowBits[(size_t) words - 1] &= (1ULL << (bitCount & 63)) - 1ULL;
    int32_t wordCard = 0;
    for (int32_t i = 0; computeCard && i < words; i++) {
      wordCard += (int32_t) std::popcount(windowBits[(size_t) i]);
    }
    return wordCard;
  }

  int32_t intersectFilter(DocSet* filter, int32_t min, int32_t end,
                          bool computeCard) {
    assert(filter != nullptr && filter->type == DocSet::BITSET);
    int32_t bitCount = end - min;
    int32_t words = (bitCount + 63) >> 6;
    int32_t wordCard = 0;
    intersectBitSetWindow(windowBits, min, end, ((BitDocSet*) filter)->bits());
    for (int32_t i = 0; i < words; i++) {
      if (computeCard) {
        wordCard += (int32_t) std::popcount(windowBits[(size_t) i]);
      }
    }
    return wordCard;
  }

  // Shared window production. emit=false advances source cursors without
  // materializing docs (a score window whose constant score is noncompetitive).
  template <bool kScores>
  int32_t emitNextWindow(ScoreWindow& out, DocSet* filter,
                         int32_t min, int32_t max, bool emit) {
    auto [source, extra] = roles(filter);
    if (const auto* array = asArray(source)) min = std::min(cursor.advance(*array, min), max);
    int32_t end = endFor(min, max);
    out = {.min = min, .max = end};
    if (min >= end) return PostingsReader::END;

    if (source == nullptr) {
      if (emit) {
        out.size = end - min;
        std::iota(outDocs.begin(), outDocs.begin() + out.size, min);
      }
    } else if (source->type == DocSet::ARRAY) {
      std::span<const int32_t> matches = cursor.range(*(ArrDocSet*) source, min, end);
      if (emit) {
        if (extra == nullptr) {
          std::copy(matches.begin(), matches.end(), outDocs.begin());
          out.size = (int32_t) matches.size();
        } else {
          DocSetProbe(extra).intersect(matches, [&](int32_t doc, int32_t) LUXIR_INLINE {
            outDocs[(size_t) out.size++] = doc;
          });
        }
      }
    } else if (emit) {
      fillSourceBits(source, min, end, false);
      if (extra != nullptr) {
        intersectFilter(extra, min, end, false);
      }
      int32_t words = (end - min + 63) >> 6;
      for (int32_t wordIdx = 0; wordIdx < words; wordIdx++) {
        uint64_t bits = windowBits[(size_t) wordIdx];
        while (bits != 0) {
          int32_t bit = (int32_t) std::countr_zero(bits);
          int32_t doc = min + (wordIdx << 6) + bit;
          if (doc >= end) break;
          outDocs[(size_t) out.size] = doc;
          out.size++;
          bits &= bits - 1;
        }
      }
    }
    if (kScores) {
      std::fill_n(outScores.begin(), out.size, score);
    }
    out.docs = outDocs.first((size_t) out.size);
    out.scores = outScores.first((size_t) out.size);
    return end >= max || end >= maxDoc ? PostingsReader::END : end;
  }

public:
  DocSetBulkScorer(MemPool& pool, DocSet* docs, int32_t maxDoc,
                   float score = 0.0f)
      : docs(docs), maxDoc(maxDoc), score(score),
        outDocs(pool.make_span<int32_t>((size_t) kWindowSize)),
        outScores(pool.make_span<float>((size_t) kWindowSize)),
        windowBits(docs == nullptr || docs->type == DocSet::BITSET
                       ? pool.make_span<uint64_t>((size_t) kWindowWords)
                       : std::span<uint64_t>()) {
  }

  [[gnu::cold]] void reposition(int32_t target) override {
    unused(target);
    assert(target >= 0 && target <= maxDoc);
    cursor = {};
  }

  bool willCountDense() const override { return true; }

  bool supportsMatchWindows() const override { return true; }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max,
                          float minCompetitiveScore) override {
    return emitNextWindow<true>(out, filter, min, max,
                                minCompetitiveScore <= score);
  }

  int32_t matchNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max) override {
    return emitNextWindow<false>(out, filter, min, max, true);
  }

  int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                          DocSet* filter, int32_t min, int32_t max) override {
    max = std::min(max, maxDoc);
    if (min >= max) return PostingsReader::END;
    auto [source, extra] = roles(filter);

    if (source == nullptr) {
      if (domainOut == nullptr) {
        count += max - min;
        return PostingsReader::END;
      }
      int32_t end = endFor(min, max);
      int32_t n = end - min;
      std::iota(outDocs.begin(), outDocs.begin() + n, min);
      skipCount(SkipStats::bulkDomainWindowsFed);
      domainOut->addSorted(outDocs.first((size_t) n));
      count += n;
      return end >= max ? PostingsReader::END : end;
    }
    if (min == 0 && max == maxDoc && extra == nullptr && domainOut == nullptr) {
      count += source->card();
      return PostingsReader::END;
    }

    if (const auto* array = asArray(source)) {
      min = cursor.advance(*array, min);
      if (min >= max) return PostingsReader::END;
    }
    int32_t end = endFor(min, max);
    if (source->type == DocSet::ARRAY) {
      std::span<const int32_t> matches = cursor.range(*(ArrDocSet*) source, min, end);
      if (extra == nullptr) {
        count += (int32_t) matches.size();
        if (domainOut != nullptr && !matches.empty()) {
          skipCount(SkipStats::bulkDomainWindowsFed);
          domainOut->addSorted(matches);
        }
      } else {
        int32_t survivors = 0;
        DocSetProbe(extra).intersect(matches, [&](int32_t doc, int32_t) LUXIR_INLINE {
          outDocs[(size_t) survivors++] = doc;
        });
        count += survivors;
        if (domainOut != nullptr && survivors != 0) {
          skipCount(SkipStats::bulkDomainWindowsFed);
          domainOut->addSorted(outDocs.first((size_t) survivors));
        }
      }
      return end >= max ? PostingsReader::END : end;
    }

    int32_t wordCard = fillSourceBits(source, min, end, extra == nullptr);
    if (extra != nullptr) {
      wordCard = intersectFilter(extra, min, end, true);
    }
    if (wordCard != 0) {
      if (domainOut != nullptr) {
        skipCount(SkipStats::bulkDomainWindowsFed);
        domainOut->addWindowWords(windowBits.data(), min, end, wordCard);
      }
      count += wordCard;
    }
    return end >= max ? PostingsReader::END : end;
  }
};

} // namespace luxir
