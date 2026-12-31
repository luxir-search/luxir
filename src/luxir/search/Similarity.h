// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cmath>
#include <array>
#include <cassert>
#include <bit>
#include <algorithm>
#include <cstring>
#include <span>
#include "luxir/reader/Postings.h"
#include "luxir/util/Binary16.h"
#include "luxir/util/luxir_util.h"

namespace luxir {

/// A function of a stored feature weight x. All are nondecreasing in x, so
/// with a nonnegative boost the largest code in a span gives that span's
/// bound. LINEAR is boost * x. The others follow Lucene's FeatureField:
/// SATURATION x / (x + pivot), LOG ln(scaling + x), SIGMOID
/// x^exponent / (x^exponent + pivot^exponent), each times boost.
struct FeatureFunction {
  enum class Kind : uint8_t { LINEAR, SATURATION, LOG, SIGMOID };
  Kind kind = Kind::LINEAR;
  float pivot = 0.0f;    // SATURATION (0 derives it from term stats), SIGMOID
  float scaling = 0.0f;  // LOG, at least 1 so scores stay nonnegative
  float exponent = 0.0f; // SIGMOID

  bool operator==(const FeatureFunction&) const = default;
};

//
// Adapted directly from Lucene. See Lucene javadoc for more in-depth info.
//
class SmallFloat {
  static const std::array<float,256> byteToLength;
public:
  /// Field length is stored as a byte, this converts it back to a float
  /// This uses an array lookup as opposed to calculating the value.
  /// For length 40 and below, this is exact.
  static constexpr float decodeLengthByte(uint8_t code) {
    return byteToLength[code];
  }


  /// Float-like encoding for positive longs that preserves ordering and 4 significant bits.
  static constexpr int32_t longToInt4(int64_t i) {
    assert(i >= 0);
    int numBits = 64 - std::countl_zero((uint64_t)i);
    if (numBits < 4) {
      // subnormal value
      return (int32_t)i;
    } else {
      // normal value
      int shift = numBits - 4;
      // only keep the 5 most significant bits
      auto encoded =  (int32_t)(((uint64_t)i) >> shift);
      // clear the most significant bit, which is implicit
      encoded &= 0x07;
      // encode the shift, adding 1 because 0 is reserved for subnormal values
      encoded |= (shift + 1) << 3;
      return encoded;
    }
  }

 static constexpr int64_t int4ToLong(int32_t i) {
   uint8_t bits = i & 0x07;
   int shift = (i >> 3) - 1;
   int64_t decoded;
    if (shift == -1) {
      // subnormal value
      decoded = bits;
    } else {
      // normal value
      decoded = (bits | int64_t(0x08)) << shift;
    }
    return decoded;
  }

  // static constexpr int MAX_INT4 = longToInt4((int64_t)std::numeric_limits<int32_t>::max());
  static constexpr int32_t MAX_INT4 = 231; // help out the compiler
  static constexpr int32_t NUM_FREE_VALUES = 255 - MAX_INT4;  // should be 24


  static constexpr uint8_t intToByte4(int32_t i) {
    assert(i >= 0);
    if (i < NUM_FREE_VALUES) {
      return (uint8_t)i;
    } else {
      return (uint8_t)(NUM_FREE_VALUES + longToInt4(i - NUM_FREE_VALUES));
    }
  }

  static constexpr int32_t byte4ToInt(uint8_t b) {
    if (b < NUM_FREE_VALUES) {
      return b;
    } else {
      uint64_t decoded = NUM_FREE_VALUES + int4ToLong(b - NUM_FREE_VALUES);
      return (int32_t)decoded;
    }
  }

};



// Per-field BM25 parameters: k1 bounds term frequency saturation, b scales
// length normalization (0 none, 1 full).
struct Bm25Params {
  float k1 = 1.2f;
  float b = 0.75f;
};

//
// The same tradeoffs, quantization, and order-of-operations were used as Lucene here to make scores compatible.
// See the Lucene javadoc for BM25Similarity for more info.
//
class Similarity {
public:
  static float bm25InvNorm(float k1, float b, float fieldLength, float avgdl) {
    return 1.0f / (k1 * ((1 - b) + b * fieldLength / avgdl));
  }

  static float bm25Denominator(float termFreq, float invNorm) {
    return 1.0f + termFreq * invNorm;
  }

  static float bm25ScoreFromDenominator(float weight, float denominator, float boost) {
    return boost * (weight - weight / denominator);
  }

  const float k1;
  const float b;

  Similarity(float k1=Bm25Params{}.k1, float b=Bm25Params{}.b)
  : k1(k1), b(b) {
  }

  explicit Similarity(const Bm25Params& params)
  : k1(params.k1), b(params.b) {
  }

  /// Stats for the field, used in scoring. Represents the stats for a field across the entire collection.
  /// That includes all segments in the current IndexReader, as well as any other
  /// shards or remote indexes (if global scoring is desired)
  class FieldStats {
  public:
    int64_t maxDoc = 0;
    int64_t docsWithField = 0;
    int64_t sumTotalTermFreq = 0;
    int64_t sumDocFreq = 0;

    /// add another FieldStats to this one
    void add(const FieldStats& other) {
      maxDoc += other.maxDoc;
      docsWithField += other.docsWithField;
      sumTotalTermFreq += other.sumTotalTermFreq;
      sumDocFreq += other.sumDocFreq;
    }
  };

  /// Stats for a term in a specific field, used in scoring.  Represents the stats for a term in a field
  /// across the entire collection. That includes all segments in the current IndexReader, as well as any other
  /// shards or remote indexes (if global scoring is desired)
  class TermStats {
  public:
    int64_t docFreq = 0;
    int64_t totalTermFreq = 0;

    /// add another TermStats to this one
    void add(const TermStats& other) {
      docFreq += other.docFreq;
      totalTermFreq += other.totalTermFreq;
    }
  };


  class BM25Scorer;

  class FeatureScorer;

  /// Scores one term's postings: BM25 over term frequencies, or a feature
  /// function of a binary16 weight held in the freq slot. Dispatch is a branch
  /// on the kind, not a virtual call, so the BM25 paths still inline.
  class TermScorer {
  protected:
    enum class Kind : uint8_t { BM25, FEATURE };

  private:
    const Kind kind;

  protected:
    explicit TermScorer(Kind kind) : kind(kind) {}
    TermScorer(const TermScorer&) = default;

    static uint32_t readU16LE(const char* p) {
      uint8_t b[2];
      memcpy(b, p, sizeof(b));
      return (uint32_t) b[0] | ((uint32_t) b[1] << 8);
    }

    static uint32_t readU32LE(const char* p) {
      uint8_t b[4];
      memcpy(b, p, sizeof(b));
      return (uint32_t) b[0] | ((uint32_t) b[1] << 8)
             | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
    }

  public:
    bool isFeature() const { return kind == Kind::FEATURE; }
    // Block scoring differs in its inputs (only BM25 reads norms), so callers
    // pick the concrete loop.
    const BM25Scorer& bm25() const;
    const FeatureScorer& feature() const;
    float score(int32_t tf, int64_t norm, float boost) const;
    float scoreFrontier(std::span<const uint8_t> norms, std::span<const char> tfBytes,
                        uint32_t tfWidth, float boost) const;
  };

  /// Term-specific BM25 scorer for this Similarity.
  /// Because this scorer partially precomputes scores, it needs to be different for each term.
  ///
  /// NOTE: This is a big object because of the norm cache (~1KB RAM)
  class BM25Scorer : public TermScorer {
    // a cache of byte-encoded-field-length to inverse norm
    std::array<float,256> invNorm{};
    const float weight;
    const float boost;
    const float k1;
    const float b;
    const float idf;
    const float avgdl;

  public:
    // Without norms, score as fieldLength == avgdl: the same scale as a text
    // field at average length. The constant LUT keeps scalar, block and impact
    // scoring on the same path.
    BM25Scorer(float boost, float k1, float b, float idf, float avgdl,
               bool hasNorms = true);

    // No frequency and length score more.
    float highestScore() const { return weight; }

    float score(float termFreq, int64_t encodedNorm) const {
      luxir::unused(boost,k1,b,idf,avgdl); // already folded in
      // Adapted from lucene, see BM25Similarity.java for more details.
      auto normInverse = invNorm[ (uint8_t)encodedNorm ];
      return bm25ScoreFromDenominator(weight, bm25Denominator(termFreq, normInverse), 1.0f);
    }

    // PERF-CRITICAL, RELIES ON AUTO-VECTORIZATION. Block BM25 for the dense
    // disjunction hot path (bulk_dense, via fillScoresFromSpans). It is split on
    // purpose: a scalar invNorm[] LUT-gather loop, then a math-ONLY loop that gcc
    // auto-vectorizes to AVX (vdivps / vfmadd132ps / vmulps / vsubps over ymm,
    // 8-wide). Two rules if you touch this:
    //   1. Do NOT merge the two loops - the gather (invNorm[norms[i]]) inside the
    //      math loop blocks vectorization.
    //   2. Do NOT algebraically rewrite loop 2 (no precomputing boost*weight, no
    //      reassociation). Scores must stay BIT-IDENTICAL to score() above, and the
    //      vector FMA only matches the scalar path because the expression is verbatim.
    // After any change, objdump TermQuery::Scorer::fillScoresFromSpans (this inlines
    // there) and confirm vdivps/ymm survive, then re-run the byte-identical score
    // guards + the bulk_dense gcc-release A/B. Auto-vec confirmed on g++ (Ubuntu)
    // 16.0.1 20260322 (trunk r16-8246); a future compiler may need a re-check.
    // Tf is int32_t for term frequencies, or float for the weighted
    // frequencies of a combined-field query (with boost 1, as in score()).
    template<class Tf>
    void scoreBlock(const Tf* tf, const uint8_t* norms, float boost, float* out,
                    int32_t count) const {
      assert(count >= 0 && count <= Postings::DOCS_BLOCK_SIZE);
      float factor[Postings::DOCS_BLOCK_SIZE];
      for (int32_t i = 0; i < count; i++) {
        factor[i] = invNorm[norms[i]];
      }
      for (int32_t i = 0; i < count; i++) {
        out[i] = bm25ScoreFromDenominator(
            weight, bm25Denominator((float) tf[i], factor[i]), boost);
      }
    }

    // The same for each length code in order, with a frequency of its own.
    void scoreCodes(const std::array<int32_t, 256>& tf, std::array<float, 256>& out) const {
      for (size_t norm = 0; norm < out.size(); norm++) {
        out[norm] = bm25ScoreFromDenominator(weight, bm25Denominator((float) tf[norm], invNorm[norm]), 1.0f);
      }
    }

    // Keep the vector and reduction loop alignment stable when unrelated cold
    // functions move. Otherwise gcc can add a retired padding instruction on
    // every frontier evaluation, despite generating identical scoring code.
    [[gnu::aligned(64)]] float scoreFrontier(std::span<const uint8_t> norms, std::span<const char> tfBytes,
                        uint32_t tfWidth, float boost) const {
      assert(tfWidth == 2 || tfWidth == 4);
      int32_t count = (int32_t) norms.size();
      assert(count >= 0 && count <= 256);
      assert(tfBytes.size() == (size_t) count * tfWidth);
      float factor[256];
      float termFreq[256];
      for (int32_t i = 0; i < count; i++) {
        factor[i] = invNorm[norms[(size_t) i]];
        if (tfWidth == 2) {
          termFreq[i] = (float) readU16LE(tfBytes.data() + (size_t) i * 2);
        } else {
          termFreq[i] = (float) readU32LE(tfBytes.data() + (size_t) i * 4);
        }
      }
      // Same two-loop split as scoreBlock above: a max fold inside the math
      // loop is an FP reduction gcc will not vectorize, so score into an
      // array (vdivps 8-wide) and fold separately.
      float scores[256];
      for (int32_t i = 0; i < count; i++) {
        scores[i] = bm25ScoreFromDenominator(
            weight, bm25Denominator(termFreq[i], factor[i]), boost);
      }
      float maxScore = 0.0f;
      for (int32_t i = 0; i < count; i++) {
        assert(std::isfinite(scores[i]));
        maxScore = std::max(maxScore, scores[i]);
      }
      return maxScore;
    }

    float internalWeight() const { return weight; }
  };

  using FeatureFunction = luxir::FeatureFunction;

  /// Scores a feature function of the binary16 weight in the freq slot.
  /// Nonlinear functions evaluate in double with IEEE operations that each
  /// keep order, then round to float once, so scores stay nondecreasing in the
  /// code and the bound stays exact. score() and scoreBlock() share scoreAs(),
  /// so scores and bounds are bit-identical.
  class FeatureScorer : public TermScorer {
    using Fn = FeatureFunction::Kind;
    FeatureFunction fn;
    double pivotPow = 0.0; // SIGMOID: pivot^exponent

  public:
    explicit FeatureScorer(const FeatureFunction& fn = {})
      : TermScorer(Kind::FEATURE), fn(fn),
        pivotPow(fn.kind == Fn::SIGMOID ? sigmoidPivotPow(fn.pivot, fn.exponent) : 0.0) {
      assert(fn.kind != Fn::SATURATION || (std::isfinite(fn.pivot) && fn.pivot > 0.0f));
      assert(fn.kind != Fn::LOG || (std::isfinite(fn.scaling) && fn.scaling >= 1.0f));
      assert(fn.kind != Fn::SIGMOID || (std::isfinite(pivotPow) && pivotPow > 0.0));
    }

    static double sigmoidPivotPow(float pivot, float exponent) {
      return std::pow((double) pivot, (double) exponent);
    }

    const FeatureFunction& function() const { return fn; }

    template<Fn K>
    float scoreAs(int32_t tf, float boost) const {
      float x = decodeBinary16((uint16_t) tf);
      if constexpr (K == Fn::LINEAR) {
        return boost * x;
      } else if constexpr (K == Fn::SATURATION) {
        double pivot = fn.pivot;
        return (float) ((double) boost * (1.0 - pivot / ((double) x + pivot)));
      } else if constexpr (K == Fn::LOG) {
        return (float) ((double) boost * std::log((double) fn.scaling + (double) x));
      } else {
        double xa = std::pow((double) x, (double) fn.exponent);
        return (float) ((double) boost * (1.0 - pivotPow / (xa + pivotPow)));
      }
    }

    float score(int32_t tf, float boost) const {
      switch (fn.kind) {
        case Fn::LINEAR: return scoreAs<Fn::LINEAR>(tf, boost);
        case Fn::SATURATION: return scoreAs<Fn::SATURATION>(tf, boost);
        case Fn::LOG: return scoreAs<Fn::LOG>(tf, boost);
        case Fn::SIGMOID: return scoreAs<Fn::SIGMOID>(tf, boost);
      }
      return 0.0f;
    }

    void scoreBlock(const int32_t* tf, float boost, float* out, int32_t count) const {
      auto fill = [&]<Fn K>() {
        for (int32_t i = 0; i < count; i++) out[i] = scoreAs<K>(tf[i], boost);
      };
      switch (fn.kind) {
        case Fn::LINEAR: fill.template operator()<Fn::LINEAR>(); break;
        case Fn::SATURATION: fill.template operator()<Fn::SATURATION>(); break;
        case Fn::LOG: fill.template operator()<Fn::LOG>(); break;
        case Fn::SIGMOID: fill.template operator()<Fn::SIGMOID>(); break;
      }
    }

    float scoreFrontier(std::span<const char> tfBytes, uint32_t tfWidth, float boost) const {
      assert(tfWidth == 2 || tfWidth == 4);
      assert(tfBytes.size() >= tfWidth);
      // The frontier ends at the largest tf, which is also the largest weight.
      const char* last = tfBytes.data() + tfBytes.size() - tfWidth;
      uint32_t maxTf = tfWidth == 2 ? readU16LE(last) : readU32LE(last);
      return score((int32_t) maxTf, boost);
    }
  };


  // Pass in field stats and term stats to get a scorer for this Similarity
  BM25Scorer getScorer(float boost, const FieldStats& fieldStats, const TermStats& termStats,
                       bool hasNorms = true) {
    auto idf_ = idf(fieldStats, termStats);
    auto avgdl = avgFieldLength(fieldStats);
    return BM25Scorer(boost, k1, b, idf_, avgdl, hasNorms);
  }

  BM25Scorer getScorer(float boost, const FieldStats& fieldStats, float idf_) {
    auto avgdl = avgFieldLength(fieldStats);
    return BM25Scorer(boost, k1, b, idf_, avgdl);
  }

  BM25Scorer getScorer(float boost, const FieldStats& fieldStats, std::span<TermStats*> termStatsList) {
    double idf_ = 0.0;
    for (auto termStats : termStatsList) {
      idf_ += idf(fieldStats, *termStats);
    }
    auto avgdl = avgFieldLength(fieldStats);
    return BM25Scorer(boost, k1, b, idf_, avgdl);
  }

  // BM25 for text segments without norms: every document scores as if it had
  // the average field length, so any encoded norm maps to the same factor.
  BM25Scorer getNormFreeScorer(float boost, float idf_) {
    return BM25Scorer(boost, k1, b, idf_, 1.0f, false);
  }

  float idf(int64_t docFreq, int64_t docCount) {
    return (float) std::log1p( (docCount - docFreq + 0.5L) / (docFreq + 0.5L) );
  }

  float idf(const FieldStats& fieldStats, const TermStats& termStats) {
    return idf(termStats.docFreq, fieldStats.docsWithField);
  }

  float avgFieldLength(const FieldStats& fieldStats) {
    return (float) ((double)fieldStats.sumTotalTermFreq / (double)fieldStats.docsWithField);
  }

};

inline const Similarity::BM25Scorer& Similarity::TermScorer::bm25() const {
  assert(!isFeature());
  return static_cast<const BM25Scorer&>(*this);
}

inline const Similarity::FeatureScorer& Similarity::TermScorer::feature() const {
  assert(isFeature());
  return static_cast<const FeatureScorer&>(*this);
}

LUXIR_INLINE inline float Similarity::TermScorer::score(int32_t tf, int64_t norm, float boost) const {
  if (isFeature()) return feature().score(tf, boost);
  return boost * bm25().score((float) tf, norm);
}

inline float Similarity::TermScorer::scoreFrontier(std::span<const uint8_t> norms,
                                                   std::span<const char> tfBytes,
                                                   uint32_t tfWidth, float boost) const {
  if (isFeature()) return feature().scoreFrontier(tfBytes, tfWidth, boost);
  return bm25().scoreFrontier(norms, tfBytes, tfWidth, boost);
}


}
