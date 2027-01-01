// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The clause arithmetic rounds each product before a sum. Isolate its
// batch loops from contraction even when the compiler vectorizes them.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
struct TypedScoreBatch {
  LUXIR_NOINLINE static void mix(float* part, const float* best, const float* sum, size_t size, float tie) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float keep = 1.0f - tie;
    for (size_t i = 0; i < size; ++i) {
      part[i] = best[i] > NO_MATCH ? keep * best[i] + tie * sum[i] : NO_MATCH;
    }
  }

  template<class Floor, class Mask>
  LUXIR_NOINLINE static size_t cut(float* text, const float* shares, size_t size, Floor floor, float coarse,
                                  float weight, float fieldFactor, float readingFactor, const Mask& joined) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    size_t saved = 0;
    for (size_t i = 0; i < size; ++i) {
      float bonus = closeness::total(weight, fieldFactor, closeness::round(shares[i] * text[i]));
      float upper = closeness::completeScore(text[i], readingFactor, bonus);
      // Relative roundoff bounds need normal intermediate prices.
      float minimum;
      if constexpr (std::is_same_v<Floor, float>) minimum = floor;
      else minimum = floor[i];
      if (!joined.test(i) && text[i] >= std::numeric_limits<float>::min() * 65536.0f && upper < minimum) {
        if constexpr (!std::is_same_v<Floor, float>) saved += upper >= coarse;
        text[i] = NO_MATCH;
      }
    }
    return saved;
  }
};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

// Windows of documents side by side, 1 << shift of them in each.
struct Windows {
  int32_t base = 0;
  int32_t end = 0;
  int shift = 0;

  size_t count() const { return ((size_t)(end - base) + (1u << shift) - 1) >> shift; }
  size_t of(int32_t doc) const { return (size_t)(doc - base) >> shift; }
};

// Where a term may have documents, and the most that one of them can score there. A
// long list tells it by its blocks, or by groups of them. Of a short one, which is
// a single block, the documents are read.
class TermOutline {
public:
  // Windows are looked at from afar, all of them, and some then from close up.
  enum Distance { FAR, CLOSE };

private:
  std::span<int32_t> docs;  // of a short list
  float highest = 0.0f;     // of any document
  ImpactsIndex impacts;
  float boostWhole;
  // For each distance, the first document or block that is not behind the last
  // windows, and the first group.
  std::array<int32_t, 2> at = {};
  std::array<int32_t, 2> group = {};

  template <class LastDoc, class Highest>
  static void raise(const Windows& windows, int32_t& at, int32_t count, float* to, LastDoc&& lastDoc,
                    Highest&& highest) {
    for (int32_t from = windows.base; at < count; at++) {
      int32_t last = std::min(lastDoc(at), windows.end - 1);
      float here = highest(at);
      for (size_t w = windows.of(from); w <= windows.of(last); w++) to[w] = std::max(to[w], here);
      from = last + 1;
      if (from == windows.end) break;
    }
  }

public:
  TermOutline(MemPool& pool, const TermsEnum::PostingsState& state, const Similarity::BM25Scorer& bm25,
              float weight, bool once = false, uint8_t minNorm = 0, float boostWhole = 0.0f)
      : boostWhole(boostWhole) {
    if (state.docsEnd == state.docsStart) {
      docs = pool.make_span<int32_t>(1);
      docs[0] = state.pulsedDoc;
      highest = wholeText(roundedClauseScore(weight * (once ? bm25.score(1.0f, minNorm)
          : minNorm ? bm25.score((float)std::max<int64_t>(1, state.totalTermFreq), minNorm) : bm25.highestScore())), boostWhole);
      return;
    }
    auto& list = *pool.make<DocsOnlyEnum>(state);
    impacts.build(pool, list, bm25, weight, true, once, minNorm);
    highest = wholeText(impacts.globalMaxImpact(), boostWhole);
    if (state.docFreq >= Postings::DOCS_BLOCK_SIZE) return;
    docs = pool.make_span<int32_t>((size_t)state.docFreq);
    for (int32_t& doc : docs) doc = list.nextDoc();
  }

  float most() const { return highest; }

  // Raises the score of each window that may have a document. Windows ascend. A list
  // with more than mostBlocks is looked at by groups.
  void raise(const Windows& windows, Distance distance, int64_t mostBlocks, float* to) {
    int32_t& from = at[distance];
    if (!docs.empty()) {
      const int32_t* end = docs.data() + docs.size();
      const int32_t* doc = screaming::gallopLowerBound((const int32_t*)docs.data() + from, end, windows.base);
      for (; doc < end && *doc < windows.end; doc++) {
        float& score = to[windows.of(*doc)];
        score = std::max(score, highest);
      }
      from = (int32_t)(doc - docs.data());
    } else if (impacts.blockCount() > mostBlocks) {
      int32_t& first = group[distance];
      first = impacts.groupContainingFrom(first, windows.base);
      raise(windows, first, impacts.numGroups(), to, [&](int32_t g) { return impacts.groupLastDoc(g); },
            [&](int32_t g) { return wholeText(impacts.maxGroupImpactInRange(g, g), boostWhole); });
    } else {
      from = impacts.blockContainingFrom(from, windows.base);
      raise(windows, from, impacts.blockCount(), to, [&](int32_t b) { return impacts.lastDoc(b); },
            [&](int32_t b) { return wholeText(impacts.impact(b), boostWhole); });
    }
  }
};

inline constexpr int32_t PRICE_BATCH = 128;

struct NormMask {
  std::span<const uint64_t> bits;
  int32_t start, end;

  uint64_t word(int32_t doc) const {
    if (doc >= end || doc + 64 <= start) return 0;
    int32_t offset = doc - start;
    uint64_t found;
    if (offset < 0) found = bits.front() << -offset;
    else {
      size_t index = (size_t)offset >> 6;
      int shift = offset & 63;
      found = bits[index] >> shift;
      if (shift && index + 1 < bits.size()) found |= bits[index + 1] << (64 - shift);
    }
    if (end - doc < 64) found &= ~0ULL >> (64 - (end - doc));
    return found;
  }
};

struct GatheredMatches {
  std::span<uint64_t> bits;
  int32_t start, end;
  const Matches& matches;

  NormMask mask(std::span<const uint64_t> source) const { return {source.first(bits.size()), start, end}; }
  NormMask mask() const { return mask(bits); }

  void clear(int32_t from, int32_t to) {
    for (int32_t at = from - start; at < to - start;) {
      int32_t n = std::min(64 - (at & 63), to - start - at);
      bits[(size_t)at >> 6] &= ~(~0ULL >> (64 - n) << (at & 63));
      at += n;
    }
  }

  int32_t keep(int32_t part, uint64_t kept) {
    uint64_t removed = mask().word(part) & ~kept;
    if (!removed) return 0;
    int32_t at = part - start;
    if (at < 0) {
      bits.front() &= ~(removed >> -at);
    } else {
      size_t word = (size_t)at >> 6;
      int32_t shift = at & 63;
      bits[word] &= ~(removed << shift);
      if (shift && word + 1 < bits.size()) bits[word + 1] &= ~(removed >> (64 - shift));
    }
    return std::popcount(removed);
  }
};

int64_t countMatchBits(std::span<const uint64_t> bits) {
  int64_t count = 0;
  for (uint64_t word : bits) count += std::popcount(word);
  return count;
}

// Reads the minimum under the intersection without moving a postings cursor.
// 256 means there is no member. Zero can also be the bound when scalar probes
// would cost too much, independent of which norm layout the field uses.
int32_t leastNorm(const NormsReader* norms, const NormMask& candidates, const NormMask& prefix,
                  int32_t from, int32_t to) {
  auto bitsAt = [&](int32_t doc) {
    uint64_t bits = candidates.word(doc) & prefix.word(doc);
    if (doc < from) bits &= ~0ULL << (from - doc);
    if (to - doc < 64) bits &= ~0ULL >> (64 - (to - doc));
    return bits;
  };
  int32_t base = from & ~63;
  if (!norms || norms->isConstant()) {
    for (int32_t doc = base; doc < to; doc += 64) {
      if (bitsAt(doc)) return norms ? norms->constantValue() : 0;
    }
    return 256;
  }
  const auto* flat = norms->flatBase();
#if defined(__AVX512BW__)
  if (flat) {
    __m512i least = _mm512_set1_epi8(-1);
    uint64_t any = 0;
    for (int32_t doc = base; doc < to; doc += 64) {
      uint64_t bits = bitsAt(doc);
      any |= bits;
      least = _mm512_min_epu8(least, _mm512_mask_loadu_epi8(_mm512_set1_epi8(-1), bits, flat + doc));
    }
    if (!any) return 256;
    __m256i half = _mm256_min_epu8(_mm512_castsi512_si256(least), _mm512_extracti64x4_epi64(least, 1));
    __m128i part = _mm_min_epu8(_mm256_castsi256_si128(half), _mm256_extracti128_si256(half, 1));
    part = _mm_min_epu8(part, _mm_srli_si128(part, 8));
    part = _mm_min_epu8(part, _mm_srli_si128(part, 4));
    part = _mm_min_epu8(part, _mm_srli_si128(part, 2));
    part = _mm_min_epu8(part, _mm_srli_si128(part, 1));
    return _mm_cvtsi128_si32(part) & 255;
  }
#elif defined(__GNUC__) || defined(__clang__)
  if (flat) {
    using Bytes = uint8_t __attribute__((vector_size(16)));
    using Halves = uint64_t __attribute__((vector_size(16)));
    constexpr Bytes positions{1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    constexpr uint64_t repeat = 0x0101010101010101ULL;
    Bytes least = (Bytes)Halves{~0ULL, ~0ULL};
    int32_t tail = 256;
    bool any = false;
    for (int32_t doc = base; doc < to; doc += 64) {
      uint64_t bits = bitsAt(doc);
      any |= bits != 0;
      for (int32_t off = 0; bits; bits >>= 16, off += 16) {
        uint16_t selected = (uint16_t)bits;
        if (!selected) continue;
        if (doc + off + 16 > to) {
          for (; selected; selected &= selected - 1) tail = std::min(tail, (int32_t)flat[doc + off + std::countr_zero(selected)]);
          break;
        }
        auto spread = (Bytes)Halves{(uint8_t)selected * repeat, (selected >> 8) * repeat};
        auto masked = loadUnaligned<Bytes>(flat + doc + off) | (Bytes)((spread & positions) == Bytes{});
        auto keep = (Bytes)(least < masked);
        least = (least & keep) | (masked & ~keep);
      }
    }
    if (!any) return 256;
    for (int32_t i = 0; i < 16; i++) tail = std::min(tail, (int32_t)least[i]);
    return tail;
  }
#endif
  if (norms->isPacked()) {
    int32_t least = 256;
    for (int32_t doc = base; doc < to && least != 0; doc += 64) {
      least = std::min(least, norms->minimum(doc, bitsAt(doc)));
    }
    return least;
  }
  int32_t least = 256;
  int32_t probes = 0;
  NormsReader::Iterator iter(*norms);
  for (int32_t doc = base; doc < to; doc += 64) {
    uint64_t bits = bitsAt(doc);
    probes += std::popcount(bits);
    // Give scalar and rank-addressed reads a bounded share of the cost of
    // looking at this part, even for masks full of candidates.
    if (!flat && probes > 2 * ((to - base + 63) / 64)) return 0;
    for (; bits; bits &= bits - 1) {
      int32_t at = doc + std::countr_zero(bits);
      if (flat) least = std::min(least, (int32_t)flat[at]);
      else {
        if (iter.docId() < at) iter.advance(at);
        if (iter.docId() == at) least = std::min(least, (int32_t)iter.value());
      }
    }
    if (least == 0) break;
  }
  return least;
}

// Tells the windows that have one of some documents. They ascend for each distance.
class KnownDocs {
  std::array<size_t, 2> at = {};  // in an array, the first document that is not behind the last windows

public:
  std::bitset<PRICE_BATCH> in(const DocSet& docs, const Windows& windows, TermOutline::Distance distance) {
    std::bitset<PRICE_BATCH> found;
    auto endOf = [&](size_t w) { return (int32_t)std::min<int64_t>(windows.end, windows.base + ((int64_t)(w + 1) << windows.shift)); };
    if (docs.type == DocSet::BITSET) {
      const auto& bits = ((const BitDocSet&)docs).bits();
      const int32_t limit = std::min(windows.end, bits.size());
      for (int32_t from = windows.base; from < limit;) {
        int32_t doc = bits.nextSetBit(from, limit);
        if (doc >= limit) break;
        found.set(windows.of(doc));
        from = endOf(windows.of(doc));
      }
      return found;
    }
    auto all = ((const ArrDocSet&)docs).docs();
    const int32_t* end = all.data() + all.size();
    const int32_t* next = screaming::gallopLowerBound(all.data() + at[distance], end, windows.base);
    at[distance] = (size_t)(next - all.data());
    while (next != end && *next < windows.end) {
      found.set(windows.of(*next));
      next = screaming::gallopLowerBound(next + 1, end, endOf(windows.of(*next)));
    }
    return found;
  }
};

// An alternative's bound from its term or from both halves of its phrase.
class Outline {
  std::array<TermOutline*, 2> lists = {};
  struct Lengths {
    const NormsReader* norms;
    const Similarity::BM25Scorer* bm25;
    float base;
  };
  Lengths* lengths = nullptr;
  KnownDocs counted;  // of a split

public:
  using Distance = TermOutline::Distance;
  static constexpr Distance FAR = TermOutline::FAR, CLOSE = TermOutline::CLOSE;

  // Of any document, if the terms were looked at.
  float highest(const TypoWeight::Alternative& a) const {
    if (a.completion || !lists[0]) return std::numeric_limits<float>::infinity();
    return lists[1] ? std::min(lists[0]->most(), lists[1]->most()) : lists[0]->most();
  }

  // Raises the score of each window where a term may have a document.
  void raise(const TypoWeight::Alternative& a, MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment,
             const Windows& windows, Distance distance, int64_t mostBlocks, float* to,
             CompletionStates expansions, const NormMask* candidates, uint8_t minNorm) {
    if (a.free) {
      for (float& most : std::span(to, windows.count())) most = std::max(most, 0.0f);
      return;
    }
    if (a.completion) {
      raiseCompletion(a, pool, weight, segment, windows, distance, mostBlocks, to, expansions[a.completion->slot],
                      candidates, minNorm);
      return;
    }
    bool split = a.phrase != nullptr;
    std::bitset<PRICE_BATCH> known;
    auto* docs = a.docs(segment.ord);
    if (docs != nullptr && (known = counted.in(*docs, windows, distance)).none()) return;
    if (lists[0] == nullptr) {
      const auto& bm25 = *a.bm25.at(pool, segment, weight.getField(a.field)).second;
      openTerms(a, pool, segment.ord, bm25, split, minNorm);
    }
    if (!split) return lists[0]->raise(windows, distance, mostBlocks, to);
    // A phrase is no more frequent than either of its two bound terms.
    std::array<float, PRICE_BATCH> halves[2];
    size_t size = windows.count();
    for (size_t i = 0; i < 2; i++) {
      std::fill_n(halves[i].begin(), size, NO_MATCH);
      lists[i]->raise(windows, distance, mostBlocks, halves[i].data());
    }
    for (size_t w = 0; w < size; w++) {
      if (docs == nullptr || known[w]) to[w] = std::max(to[w], std::min(halves[0][w], halves[1][w]));
    }
  }

  // Keep the text impact and tf-1 price separate for proximity offers.
  void raiseTextAndUnit(const TypoWeight::Alternative& a, MemPool& pool, const TypoWeight& weight,
                        IndexReader::Segment& segment, const Windows& windows, Distance distance,
                        int64_t mostBlocks, const CompletionState* expansion, const NormMask* candidates,
                        const NormMask* exact, uint8_t minNorm, float* unit, float* text) {
    if (expansion) {
      raiseCompletion<true>(a, pool, weight, segment, windows, distance, mostBlocks, unit,
                            *expansion, candidates, minNorm, text, exact);
      return;
    }
    size_t size = windows.count();
    std::fill_n(text, size, NO_MATCH);
    const auto& length = openLengths(a, pool, weight, segment, minNorm);
    if (!lists[0]) openTerms(a, pool, segment.ord, *length.bm25, false, minNorm);
    lists[0]->raise(windows, distance, mostBlocks, text);
    for (size_t w = 0; w < size; ++w) {
      float upper = length.base;
      if (candidates) {
        int32_t from = windows.base + ((int32_t)w << windows.shift);
        int32_t end = (int32_t)std::min<int64_t>(windows.end, (int64_t)from + (1 << windows.shift));
        upper = unitBound(a.weight, length, *candidates, *candidates, from, end, minNorm);
      }
      unit[w] = upper;
    }
  }

private:
  void openTerms(const TypoWeight::Alternative& a, MemPool& pool, int32_t ord,
                 const Similarity::BM25Scorer& bm25, bool split, uint8_t minNorm) {
    for (size_t i = 0; i <= (size_t)split; i++) {
      auto* info = split ? a.halves[i] : a.info;
      lists[i] = pool.make<TermOutline>(pool, *info->docsState((size_t)ord), bm25, a.weight, false, minNorm, a.wholeFactor());
    }
  }

  const Lengths& openLengths(const TypoWeight::Alternative& a, MemPool& pool, const TypoWeight& weight,
                             IndexReader::Segment& segment, uint8_t minNorm) {
    if (!lengths) {
      auto [norms, bm25] = a.bm25.at(pool, segment, weight.getField(a.field));
      int32_t shortest = norms && norms->isConstant() ? norms->constantValue() : 0;
      lengths = pool.make<Lengths>(Lengths{norms, bm25, completionPrice(a.weight, *bm25, std::max(shortest, (int32_t)minNorm))});
    }
    return *lengths;
  }

  static float unitBound(float weight, const Lengths& lengths, const NormMask& candidates,
                         const NormMask& prefix, int32_t from, int32_t end, uint8_t minNorm) {
    int32_t norm = leastNorm(lengths.norms, candidates, prefix, from, end);
    return norm == 256 ? NO_MATCH : completionPrice(weight, *lengths.bm25, std::max(norm, (int32_t)minNorm));
  }

  template<bool Separate = false>
  LUXIR_NOINLINE void raiseCompletion(const TypoWeight::Alternative& a, MemPool& pool, const TypoWeight& weight,
      IndexReader::Segment& segment, const Windows& windows, Distance distance, int64_t mostBlocks,
      float* to, const CompletionState& expansion, const NormMask* candidates,
      uint8_t minNorm, float* literal = nullptr, const NormMask* exact = nullptr) {
    if (!lengths) {
      const auto& length = openLengths(a, pool, weight, segment, minNorm);
      auto* anchor = a.completion->pairUpper.empty() ? a.info : a.halves[0];
      if (anchor && anchor->docFreq(segment.ord) > 0) {
        lists[0] = pool.make<TermOutline>(pool, *anchor->docsState((size_t)segment.ord), *length.bm25, a.weight, true, minNorm);
      }
    }
    std::array<float, PRICE_BATCH> scratch;
    float* whole = Separate ? literal : scratch.data();
    size_t size = windows.count();
    std::fill_n(whole, size, NO_MATCH);
    if (lists[0]) lists[0]->raise(windows, distance, mostBlocks, whole);
    bool begunPair = !a.completion->pairUpper.empty();
    const auto* docs = begunPair ? asArray(expansion.exactSet()) : nullptr;
    auto known = docs ? counted.in(*docs, windows, distance) : std::bitset<PRICE_BATCH>();
    int32_t maxDoc = segment.maxDoc();
    NormMask set{};
    const auto* bitSet = expansion.bitSet();
    const auto* snapshot = expansion.window();
    if (bitSet) set = {{bitSet->bits().words, (size_t)(maxDoc + 63LL) / 64}, 0, maxDoc};
    for (size_t w = 0; w < size; w++) {
      if (docs && !known[w]) continue;
      float base = lengths->base;
      if (candidates || (distance == FAR && bitSet)) {
        int32_t from = windows.base + ((int32_t)w << windows.shift);
        int32_t end = (int32_t)std::min<int64_t>(windows.end, (int64_t)from + (1 << windows.shift));
        auto& mask = candidates ? *candidates : set;
        NormMask prefix = bitSet ? set : mask;
        if (!bitSet && snapshot && snapshot->covers(std::max(from, mask.start), end - 1)) {
          prefix = {snapshot->bits, snapshot->base, snapshot->end};
        }
        base = unitBound(a.weight, *lengths, mask, prefix, from, end, minNorm);
        if constexpr (Separate) {
          if (exact && whole[w] != NO_MATCH) {
            whole[w] = std::min(whole[w], unitBound(a.weight, *lengths, mask, *exact, from, end, minNorm));
          }
        }
      }
      if constexpr (Separate) {
        to[w] = base;
      } else if (begunPair) {
        to[w] = std::max(to[w], std::min(base, whole[w]));
      } else {
        float boosted = a.textPrice(std::min(base, whole[w]), true);
        to[w] = std::max({to[w], base, boosted});
      }
    }
  }
};

// The scores of documents, some at a time, from cursors of its own, as the scores
// of a window's documents are wanted only when all of them are known.
//
// The reading with the largest factor comes first. What only further ones allow is
// looked up for the documents alone that can still get a better score by it. To
// know that, an imagined document that has every spelling at its highest score
// goes the same way as the others, in the same order. No operation on the way gives
// less for more, rounding included, so nothing gets a better score by a reading
// than it does. There is one such document for the segment, and one for each window
// that is looked at.
//
// What an edge needs of its alternatives is the scores of given documents, and
// the highest one they can give, anywhere or in a window.
#include "TypoJoint.inc"

class ProximityPrices;
class TextCeilings;

class Prices {
  friend class ProximityPrices;
  friend class TextCeilings;

public:
  static constexpr int32_t BATCH = PRICE_BATCH;
  using Floats = std::array<float, BATCH>;
  // The most that a document can have: with all places by each lane, then with some by
  // how many it lacks, and of those without the first places, that fewest documents have, by how
  // many. If enough places are any so many, there is one limit for all.
  using Limits = std::array<float, std::size(READINGS) + 2 * TypoQuery::MAX_OMISSIONS>;

private:
  struct PairScorer {
    PhraseQuery::AnyScorer& phrase;
    const Similarity::BM25Scorer& bm25;
    float weight;
    std::optional<NormsReader::Iterator> norms = {};

    // These may only have both words, in any place.
    int32_t docId() const { return phrase.approximationDocId(); }
    int32_t advance(int32_t target) { return phrase.approximationAdvance(target); }

    bool matches() const { return phrase.matches(); }
    float score() {
      int64_t norm = 0;
      if (norms) {
        norms->advance(docId());
        norm = norms->value();
      }
      return roundedClauseScore(weight * bm25.score((float)phrase.numMatches(), norm));
    }
  };

  // The terms of one edge in one field that the same readings allow.
  struct Row {
    int32_t field;
    uint8_t lanes;
    uint8_t minNorm;
    size_t begin;
    size_t end;
    int64_t blocks;      // of the lists of its terms
    int64_t pairs;       // documents that may have one of its splits
    Floats* scores;      // the best one of them for each document
    bool found = false;  // for any document
  };

  struct Edge {
    int32_t first;
    int32_t places;
    size_t begin;  // of its rows, field by field
    size_t end;
    size_t free;   // the rows from here on have what is free
    size_t rank;   // of its places, by how few documents have them: the first one
    std::array<float, std::size(READINGS)> highest = {};  // by this lane or a later one
  };

  // A reading that may be the best one for some document of the segment.
  struct Lane {
    Reading reading;
    float factor;
  };

  // Documents of a batch that a lane is wanted for.
  struct Wanted {
    int32_t count = 0;
    std::array<int32_t, BATCH> docs;
    std::array<int32_t, BATCH> at;

    void add(int32_t doc, int32_t index) {
      docs[(size_t)count] = doc;
      at[(size_t)count++] = index;
    }

    void set(const int32_t* from, int32_t n) {
      count = n;
      std::copy_n(from, n, docs.begin());
      std::iota(at.begin(), at.begin() + n, 0);
    }

    // Keeps those that have less than a lane may give them.
    void narrow(const float* scores, float highest) {
      int32_t kept = 0;
      for (int32_t i = 0; i < count; i++) {
        docs[(size_t)kept] = docs[(size_t)i];
        at[(size_t)kept] = at[(size_t)i];
        kept += (int32_t)(scores[at[(size_t)i]] < highest);
      }
      count = kept;
    }
  };

  struct CandidatePrice {
    const TypoWeight::Alternative* alternative;
    float most = std::numeric_limits<float>::infinity();  // that a document has, as far as known
    TermQuery::Scorer* scorer = nullptr;
    PairScorer* pairs = nullptr;

    struct CompletionPrice {
      std::array<float, 256> table;
      std::optional<NormsReader::Iterator> norms;
      DocsOnlyEnum* whole = nullptr;

      CompletionPrice(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment,
                      const TypoWeight::Alternative& a) {
        auto [lengths, bm25] = a.bm25.at(pool, segment, weight.getField(a.field));
        if (lengths) norms.emplace(*lengths);
        for (size_t i = 0; i < table.size(); i++) table[i] = completionPrice(a.weight, *bm25, (int32_t)i);
        if (a.wholeCount(segment.ord) > 0) whole = pool.make<DocsOnlyEnum>(*a.info->docsState((size_t)segment.ord));
      }

      template<class Offer>
      void score(int32_t doc, int32_t at, const Offer& offer) {
        if (norms) norms->advance(doc);
        float value = table[norms ? norms->value() : 0];
        bool wholeWord = false;
        if (whole) {
          int32_t exact = whole->docId();
          if (exact < doc) exact = whole->advance(doc);
          wholeWord = exact == doc;
        }
        offer(at, value, wholeWord);
      }

      template<class Offer>
      int32_t price(const Prices& prices, const TypoWeight::Alternative& a, const Wanted& wanted, const Offer& sink) {
        auto& expansion = prices.expansions[a.completion->slot];
        auto offer = [&](int32_t doc, int32_t i) LUXIR_INLINE {
          score(doc, wanted.at[(size_t)i], sink);
        };
        int32_t last = wanted.docs[(size_t)wanted.count - 1];
        if (auto* set = expansion.exactSet()) {
          DocSetProbe(set).intersect(std::span(wanted.docs).first((size_t)wanted.count), offer);
          return last;
        }
        // applyToCandidates can ask for docs beyond the last membership window.
        if (const auto* window = expansion.window(); window && window->covers(wanted.docs.front(), last)) {
          for (int32_t i = 0; i < wanted.count; i++) {
            int32_t doc = wanted.docs[(size_t)i];
            if (window->has(doc)) offer(doc, i);
          }
          return last;
        }
        if (a.completion->split) {
          expansion.find(prices.pool, prices.weight, prices.segment, prices.demand,
                         std::span(wanted.docs).first((size_t)wanted.count), offer);
          return last;
        }
        auto* cursor = expansion.priceCursor(prices.pool, prices.weight, prices.segment, *a.completion,
                                             prices.demand, prices.mode);
        if (!cursor) return END;
        int32_t next = cursor->docId();
        int32_t end = last + 1;
        for (int32_t i = 0; i < wanted.count; i++) {
          i = TermQuery::Scorer::leapfrogCandidate(wanted.docs.data(), wanted.count, i, next);
          if (i == wanted.count) break;
          int32_t doc = wanted.docs[(size_t)i];
          if (next < doc) next = cursor->advanceWindow(doc, end);
          if (next == doc) offer(doc, i);
        }
        return next;
      }
    };

    CompletionPrice* completion = nullptr;

    int32_t firstUnread(IndexReader::Segment& segment) const {
      const auto& a = *alternative;
      return a.phrase || a.completion ? 0 : DocsOnlyEnum::firstDocLowerBound(*a.info->docsState((size_t)segment.ord));
    }

    void addCost(Row& row, IndexReader::Segment& segment) const {
      const auto& a = *alternative;
      if (a.free) return;  // few documents are left for it
      if (a.phrase != nullptr) {
        row.pairs += a.docFreq(segment);
        for (auto* half : a.halves) row.blocks += half->docsState((size_t)segment.ord)->docFreq / Postings::DOCS_BLOCK_SIZE + 1;
      } else if (a.completion) {
        int64_t anchor = a.wholeCount(segment.ord);
        if (!a.completion->pairUpper.empty()) {
          anchor = a.halves[0]->docFreq(segment.ord);
          row.pairs += a.docFreq(segment);
        }
        if (anchor > 0) row.blocks += anchor / Postings::DOCS_BLOCK_SIZE + 1;
      } else {
        row.blocks += a.docFreq(segment) / Postings::DOCS_BLOCK_SIZE + 1;
      }
    }

    float highest(IndexReader::Segment& segment, const TypoWeight& weight, uint8_t minNorm) const {
      const auto& a = *alternative;
      if (a.free) return 0.0f;
      if (a.completion || minNorm != 0) {
        const auto* field = weight.getField(a.field).segInfos.at(segment.ord);
        auto* bm25 = CachedFieldInfo::normFree(*field) ? a.bm25.normFree : a.bm25.scorer;
        if (a.completion) {
          float score = completionPrice(a.weight, *bm25, minNorm);
          return a.textPrice(score, a.wholeCount(segment.ord) > 0);
        }
        auto upper = [&](const CachedTermInfo& term) {
          const auto& state = *term.docsState((size_t)segment.ord);
          if (state.docsStart == state.docsEnd) {
            return bm25->score((float)std::max<int64_t>(1, state.totalTermFreq), minNorm);
          }
          DocsOnlyEnum list(state);
          float score = bm25->highestScore();
          if (list.hasTermImpacts()) {
            score = 0.0f;
            list.visitTermImpactFrontier([&](int32_t tf, int32_t norm) {
              score = std::max(score, bm25->score((float)tf, std::max(norm, (int32_t)minNorm)));
            });
          }
          return score;
        };
        float score = a.phrase ? std::min(upper(*a.halves[0]), upper(*a.halves[1])) : upper(*a.info);
        return a.textPrice(roundedClauseScore(a.weight * score));
      }
      return a.textPrice(roundedClauseScore(a.weight * a.bm25.highestScore()));
    }

    template<class Offer>
    [[gnu::noinline]] int32_t priceCompletion(const Prices& prices, const Wanted& wanted, const Offer& offer) {
      if (!completion) {
        completion = prices.pool.make<CompletionPrice>(prices.pool, prices.weight, prices.segment, *alternative);
      }
      return completion->price(prices, *alternative, wanted, offer);
    }

    template<class Offer>
    [[gnu::noinline]] int32_t pricePhrase(const Prices& prices, const Wanted& wanted, const Offer& offer) {
      auto* docs = alternative->docs(prices.segment.ord);
      if (docs == nullptr) {
        auto* scorer = openPairs(prices.pool, prices.weight, prices.segment);
        return scorer ? lookUp(*scorer, wanted, offer) : END;
      }
      Wanted known;
      DocSetProbe(docs).intersect(std::span(wanted.docs).first((size_t)wanted.count), [&](int32_t doc, int32_t i) LUXIR_INLINE {
        known.add(doc, wanted.at[(size_t)i]);
      });
      if (known.count > 0) {
        if (auto* scorer = openPairs(prices.pool, prices.weight, prices.segment)) lookUp(*scorer, known, offer);
      }
      return wanted.docs[(size_t)wanted.count - 1];
    }

    template<class Offer>
    int32_t price(const Prices& prices, const Wanted& wanted, const Offer& offer) {
      if (alternative->completion) return priceCompletion(prices, wanted, offer);
      if (alternative->phrase) return pricePhrase(prices, wanted, offer);
      return lookUp(open(prices.pool, prices.weight, prices.segment), wanted, offer);
    }

  private:
    TermQuery::Scorer& open(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment) {
      if (scorer != nullptr) return *scorer;
      const auto& a = *alternative;
      auto [norms, bm25] = a.bm25.at(pool, segment, weight.getField(a.field));
      auto* docs = a.info->useDocsEnum<DocsEnumTier::FREQS>(pool, segment);
      return *(scorer = pool.make<TermQuery::Scorer>(*docs, norms, bm25, a.weight));
    }

    PairScorer* openPairs(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment) {
      if (pairs != nullptr) return pairs;
      const auto& a = *alternative;
      auto* phrase = a.phrase->createWordScorer(pool, segment);
      if (!phrase) return nullptr;
      auto [norms, bm25] = a.bm25.at(pool, segment, weight.getField(a.field));
      pairs = pool.make<PairScorer>(*phrase, *bm25, a.weight);
      if (norms != nullptr) pairs->norms.emplace(*norms);
      return pairs;
    }
  };

  MemPool& pool;
  const TypoWeight& weight;
  const std::array<float, TypoQuery::MAX_OMISSIONS + 1> omissionFactors;
  IndexReader::Segment& segment;
  Query::Demand demand;
  Query::SupplierExecutionMode mode;
  std::span<CandidatePrice> terms;  // row by row
  std::span<Outline> outlines;
  std::span<int32_t> next;   // by term: no unread document is before it
  std::span<Row> rows;
  std::span<Edge> edges;
  std::span<Lane> lanes;
  Paths paths;
  PathStates states;
  struct Joint {
    struct Alternative {
      JointTerm* first = nullptr;
      JointTerm* second = nullptr;
      const Similarity::BM25Scorer* bm25 = nullptr;
      std::span<const float> one;
    };
    struct Region {
      int32_t from = -1, past = -1;
      Limits highest;
      std::array<float, JointTerm::CODES> byNorm;
    };
    Joint(const NormsReader& norms, std::span<const uint8_t> codes) : norms(norms), codes(codes) {}

    const NormsReader& norms;
    std::span<const uint8_t> codes;
    std::span<JointTerm*> sources;
    std::span<Alternative> alternatives;
    std::span<Floats> units;
    std::span<Floats> literalUnits;
    std::span<const uint8_t> literal;
    Region region[2] = {};
    std::span<std::array<float, JointTerm::CODES>> ahead;
    Windows aheadWindows;
    float aheadFloor = 0.0f;
  };
  Joint* joint = nullptr;
  bool jointEnabled = false;
  std::span<const uint8_t> jointLiteral;

  Limits highest;             // in the segment
  bool allPlaces = false;     // documents that lack some are not asked for
  std::array<int64_t, 1 << std::size(READINGS)> termsByLanes = {};  // one bit for each lane
  std::array<int64_t, 1 << std::size(READINGS)> blocksByLanes = {};
  std::array<int64_t, 1 << std::size(READINGS)> pairsByLanes = {};
  std::span<Floats> cells;  // of the paths
  std::span<Floats> parts;  // by edge, the best of all lanes, for documents that lack places
  // By lane, what is left of a score where words are missing between their neighbors. Empty if none may
  // be. It is one number for the document, whatever path is the best: one that has the word only written
  // together with a neighbor, and the neighbors side by side elsewhere, lacks it by itself all the same.
  // The limits do without. That scores are lower does not change the order of the documents that
  // have all places and those that lack some: a list has them in two steps (see ListStep::Gate).
  std::span<Floats> remains;
  // For the scores of one edge.
  Floats price;  // of one field
  Floats best;   // of the fields
  Floats sum;
  Floats part;
  Floats read;   // the best paths by one lane
  Wanted complete;  // documents that have all places, or may have
  Wanted lacking;   // those that lack some, or may
  Wanted wanted;    // of both, for one edge
  float tie;
  CompletionStates expansions;

  static int32_t probe(TermQuery::Scorer& scorer, int32_t doc) LUXIR_INLINE {
    return scorer.docsEnum.advanceScoredProbe(doc);
  }
  static int32_t probe(PairScorer& scorer, int32_t doc) { return scorer.advance(doc); }
  static bool has(TermQuery::Scorer&) { return true; }
  static bool has(PairScorer& scorer) { return scorer.matches(); }
  static float scoreHere(TermQuery::Scorer& scorer) { return scorer.scoreDoc(scorer.docId(), scorer.docsEnum.termFreq()); }
  static float scoreHere(PairScorer& scorer) { return scorer.score(); }

  // Raises the scores of the wanted documents that a term has, and returns the
  // document where it then stands.
  template <class Scorer, class Offer>
  static int32_t lookUp(Scorer& scorer, const Wanted& wanted, const Offer& offer) {
    const int32_t* docs = wanted.docs.data();
    int32_t n = wanted.count;
    int32_t doc = scorer.docId();
    int32_t i = 0;
    while ((i = TermQuery::Scorer::leapfrogCandidate(docs, n, i, doc)) < n) {
      if (doc < docs[i]) doc = probe(scorer, docs[i]);
      if (doc == docs[i] && has(scorer)) {
        offer(wanted.at[(size_t)i], scoreHere(scorer), true);
      }
      if (++i == n) break;
    }
    return doc;
  }

  // The best score of each wanted document that has one of the terms.
  struct TextOnly {
    void begin(const Edge&, size_t) const {}
    void hit(size_t, size_t, int32_t, float, float, bool) const {}
    void seen(size_t, size_t, float) const {}
  };

  template<class Capture>
  void lookUp(Row& row, const Wanted& wanted, size_t size, Capture& capture) {
    row.found = false;
    float* scores = row.scores->data();
    for (size_t t = row.begin; t < row.end; t++) {
      if (next[t] > wanted.docs[(size_t)wanted.count - 1]) continue;
      if (!row.found) std::fill_n(scores, size, NO_MATCH);
      row.found = true;
      const auto& a = *terms[t].alternative;
      auto offer = [&](int32_t at, float price, bool exact) LUXIR_INLINE {
        price = a.textPrice(price, exact);
        capture.hit((size_t)(&row - rows.data()), t, at, price, scores[at], exact);
        scores[at] = std::max(scores[at], price);
      };
      next[t] = terms[t].price(*this, wanted, offer);
    }
  }

  // Adds a row of what is free to the best scores of an edge, if there are any. Only the documents
  // are looked up that have nothing there yet.
  template<class Capture>
  LUXIR_NOINLINE bool scoreFree(size_t r, size_t lane, const Wanted* wanted, size_t size, bool any, Capture& capture) {
    Row& row = rows[r];
    if (!any) {
      std::fill_n(best.begin(), size, NO_MATCH);
      std::fill_n(sum.begin(), size, 0.0f);
    }
    if (wanted != nullptr && std::countr_zero(row.lanes) == (int)lane) {
      Wanted left = *wanted;
      left.narrow(best.data(), std::numeric_limits<float>::lowest());
      row.found = false;
      if (left.count > 0) lookUp(row, left, size, capture);
    }
    if (!row.found) return false;
    for (size_t i = 0; i < size; i++) {
      float value = (*row.scores)[i];
      capture.seen(r, i, value);
      if (wanted != nullptr && !remains.empty() && best[i] == NO_MATCH && value != NO_MATCH) {
        remains[lane][i] = times(TypedWords::Factors::ONLY_NEIGHBORS, remains[lane][i]);
      }
      best[i] = std::max(best[i], value);
    }
    return true;
  }

  // Scores an edge by one reading into part. False if no document has it. Without
  // wanted documents the rows are taken as they are.
  template<class Capture = TextOnly>
  bool scoreEdge(const Edge& edge, size_t lane, const Wanted* wanted, size_t size, Capture&& capture = {}) {
    capture.begin(edge, size);
    bool any = false;
    for (size_t r = edge.begin; r < edge.free;) {
      int32_t field = rows[r].field;
      bool here = false;
      for (; r < edge.free && rows[r].field == field; r++) {
        Row& row = rows[r];
        if (!(row.lanes >> lane & 1)) continue;
        if (wanted != nullptr && std::countr_zero(row.lanes) == (int)lane) lookUp(row, *wanted, size, capture);
        if (!row.found) continue;
        if constexpr (std::is_same_v<Capture, TextOnly>) {
          if (!here) std::copy_n(row.scores->begin(), size, price.begin());
          else for (size_t i = 0; i < size; i++) price[i] = std::max(price[i], (*row.scores)[i]);
        } else {
          for (size_t i = 0; i < size; i++) {
            float value = (*row.scores)[i];
            capture.seen(r, i, value);
            price[i] = here ? std::max(price[i], value) : value;
          }
        }
        here = true;
      }
      if (!here) continue;
      if (!any) {
        std::fill_n(best.begin(), size, NO_MATCH);
        std::fill_n(sum.begin(), size, 0.0f);
      }
      any = true;
      for (size_t i = 0; i < size; i++) {
        best[i] = std::max(best[i], price[i]);
        sum[i] += price[i] > NO_MATCH ? price[i] : 0.0f;
      }
    }
    for (size_t r = edge.free; r < edge.end; r++) {
      if (rows[r].lanes >> lane & 1) any |= scoreFree(r, lane, wanted, size, any, capture);
    }
    if (!any) return false;
    if (tie == 0.0f) std::copy_n(best.begin(), size, part.begin());
    else TypedScoreBatch::mix(part.data(), best.data(), sum.data(), size, tie);
    return true;
  }

  static float times(float factor, float score) {
    return score > NO_MATCH ? roundedClauseScore(factor * score) : NO_MATCH;
  }

  // Before the edges are scored for other documents.
  void resetRemains(size_t size) {
    for (Floats& lane : remains) std::fill_n(lane.begin(), size, 1.0f);
  }
  float remaining(size_t lane, size_t at, float score) const {
    return remains.empty() ? score : times(remains[lane][at], score);
  }
  // The score of a document that lacks some places and has the text for the others. The last lane
  // has whatever a document can have.
  float scoreLacking(size_t lacks, size_t at, float text) const {
    return remaining(lanes.size() - 1, at, times(omissionFactors[lacks], text));
  }

  // Raises what an edge gives to documents that lack places by its part by a lane.
  void raisePart(size_t edge, size_t lane, size_t size) {
    Floats& to = parts[edge];
    for (size_t i = 0; i < size; i++) to[i] = std::max(to[i], times(lanes[lane].factor, part[i]));
  }

  // Without joins there is one path, which takes each place that a document has: no
  // part lowers a score.
  template <class OpenPart>
  void addPlaces(float* scores, size_t size, size_t required, OpenPart&& openPart) {
    std::array<int32_t, BATCH> covered;
    std::fill_n(covered.begin(), size, 0);
    std::fill_n(scores, size, 0.0f);
    for (const Edge& edge : edges) {
      const Floats* open = openPart(edge);
      if (open == nullptr) continue;
      for (size_t i = 0; i < size; i++) {
        bool has = (*open)[i] > NO_MATCH;
        scores[i] += has ? (*open)[i] : 0.0f;
        covered[i] += has;
      }
    }
    for (size_t i = 0; i < size; i++) scores[i] = covered[i] < (int32_t)required ? NO_MATCH : scores[i];
  }

  // The best paths of each state, where openPart gives the parts of an edge or null.
  template <class OpenPart>
  std::span<const Floats> follow(const PathStates& states, size_t size, OpenPart&& openPart) {
    struct Ops {
      size_t size;
      OpenPart& openPart;
      const Floats* part = nullptr;

      void begin(Floats& cell, bool any) { std::fill_n(cell.begin(), size, any ? 0.0f : NO_MATCH); }
      void join(Floats& to, const Floats& from) {
        for (size_t i = 0; i < size; i++) to[i] = std::max(to[i], from[i]);
      }
      bool open(const Edge& edge) { return (part = openPart(edge)) != nullptr; }
      void take(Floats& to, const Floats& from) {
        for (size_t i = 0; i < size; i++) to[i] = std::max(to[i], from[i] + (*part)[i]);
      }
    };
    return followPaths(paths, states, cells, std::span<const Edge>(edges), Ops{size, openPart});
  }

  // The best paths over all places.
  template <class OpenPart>
  void scoreComplete(float* scores, size_t size, OpenPart&& openPart) {
    if (!paths.joins()) return addPlaces(scores, size, paths.places(), openPart);
    std::copy_n(follow(PathStates(paths.places(), 0, true), size, openPart)[0].begin(), size, scores);
  }

  const Floats* bestPart(const Edge& edge) const { return &parts[(size_t)(&edge - edges.data())]; }

  // The best paths over enough places, of the best parts.
  void scoreEnough(float* scores, size_t size) {
    auto openPart = [this](const Edge& edge) { return bestPart(edge); };
    if (!paths.joins() && !paths.needs()) return addPlaces(scores, size, paths.required, openPart);
    std::span<const Floats> last = follow(states, size, openPart);
    std::fill_n(scores, size, NO_MATCH);
    for (size_t s = states.enough(); s < states.count; s++) {
      for (size_t i = 0; i < size; i++) scores[i] = std::max(scores[i], last[s][i]);
    }
  }

  // The limits of documents that have what the rows say, by the wanted lanes.
  void limitRows(uint32_t wantedLanes, std::span<Floats> limits, size_t size) {
    for (size_t l = 0; l < limits.size(); l++) std::fill_n(limits[l].begin(), size, NO_MATCH);
    for (size_t l = 0; l < wholes(); l++) {
      if (!(wantedLanes >> l & 1)) continue;
      float* to = limits[l].data();
      scoreComplete(to, size, [&](const Edge& edge) { return scoreEdge(edge, l, nullptr, size) ? &part : nullptr; });
      for (size_t i = 0; i < size; i++) to[i] = times(lanes[l].factor, to[i]);
    }
    if (wantedLanes >> wholes() == 0) return;
    for (size_t e = 0; e < edges.size(); e++) {
      std::fill_n(parts[e].begin(), size, NO_MATCH);
      for (size_t l = 0; l < lanes.size(); l++) {
        if (scoreEdge(edges[e], l, nullptr, size)) raisePart(e, l, size);
      }
    }
    if (!paths.all()) return scoreEnough(limits[0].data(), size);
    limitLacking(limits, size);
  }

  // The limits of documents that lack places, from the best parts. Without the first places they
  // are those of the segment, as long as the others allow as much: that decides early enough
  // which places lead, and is no work for each window.
  void limitLacking(std::span<Floats> limits, size_t size, std::span<const Floats> bonus = {}) {
    std::span<const Floats> last = follow(states, size, [this](const Edge& edge) { return bestPart(edge); });
    Floats most;
    std::fill_n(most.begin(), size, NO_MATCH);
    for (size_t k = paths.omissions; k > 0; k--) {
      Floats& limit = limits[wholes() + k - 1];
      Floats& withoutFirst = limits[wholes() + paths.omissions + k - 1];
      for (size_t i = 0; i < size; i++) {
        float text = last[k][i];
        if (k < bonus.size() && text != NO_MATCH) text = roundedClauseScore(text + bonus[k][i]);
        limit[i] = times(omissionFactors[k], text);
        most[i] = std::max(most[i], limit[i]);
        withoutFirst[i] = std::min(most[i], highest[wholes() + paths.omissions + k - 1]);
      }
    }
  }

  // The limits of the segment, after those of one row that has everything at its highest.
  void setHighest(std::span<const Floats> limits) {
    highest.fill(NO_MATCH);
    for (size_t l = 0; l < limits.size(); l++) highest[l] = limits[l][0];
    if (!paths.all()) return;
    for (size_t first = 1; first <= paths.omissions; first++) {
      std::span<const Floats> last = follow(states, 1, [&](const Edge& edge) {
        return edge.rank < first ? nullptr : bestPart(edge);
      });
      float& most = highest[wholes() + paths.omissions + first - 1] = NO_MATCH;
      for (size_t k = first; k <= paths.omissions; k++) most = std::max(most, times(omissionFactors[k], last[k][0]));
    }
  }

  // The scores of the document that has everything at its highest.
  void imagine() {
    for (Row& row : rows) {
      row.found = true;
      (*row.scores)[0] = NO_MATCH;
      for (size_t t = row.begin; t < row.end; t++) {
        terms[t].most = std::min(terms[t].most, outlines[t].highest(*terms[t].alternative));
        (*row.scores)[0] = std::max((*row.scores)[0], terms[t].most);
      }
    }
    std::array<Floats, std::tuple_size_v<Limits>> limits;
    limitRows((1u << this->limits()) - 1, std::span(limits).first(this->limits()), 1);
    setHighest(std::span(limits).first(this->limits()));
    if (parts.empty()) return;
    for (Edge& edge : edges) {
      for (size_t l = lanes.size(); l-- > 0;) {
        edge.highest[l] = scoreEdge(edge, l, nullptr, 1) ? times(lanes[l].factor, part[0]) : NO_MATCH;
        if (l + 1 < lanes.size()) edge.highest[l] = std::max(edge.highest[l], edge.highest[l + 1]);
      }
    }
  }

  // The documents that an edge has to be looked up for by a lane: those with all
  // places that may still have more by it, and of the others those whose part may.
  // A part of zero is what neighbors give, and the last lane has to know of them
  // even if it cannot give more (see remains).
  const Wanted& wantedFor(size_t edge, size_t lane) {
    if (lacking.count == 0) return complete;
    wanted.count = 0;
    float most = edges[edge].highest[lane];
    for (int32_t c = 0, l = 0; c < complete.count || l < lacking.count;) {
      int32_t nextComplete = c < complete.count ? complete.at[(size_t)c] : BATCH;
      int32_t nextLacking = l < lacking.count ? lacking.at[(size_t)l] : BATCH;
      int32_t at = std::min(nextComplete, nextLacking);
      if (nextComplete == at) wanted.add(complete.docs[(size_t)c], at);
      else if (float has = parts[edge][(size_t)at]; lane == 0 || has < most || has == 0.0f) {
        wanted.add(lacking.docs[(size_t)l], at);
      }
      c += nextComplete == at;
      l += nextLacking == at;
    }
    return wanted;
  }

  // How many of the limits are lanes, for documents that have all places.
  size_t wholes() const { return paths.all() ? lanes.size() : 0; }

  // The lanes of whose rows something is wanted: any, if documents may lack places.
  uint32_t rowsOf(uint32_t wantedLanes) const {
    return wantedLanes >> wholes() != 0 ? (1u << lanes.size()) - 1 : wantedLanes;
  }

  void enableJoint(std::span<const uint8_t> literal = {}) {
    if (weight.getQuery().getTyped().fields.size() != 1 || terms.empty()) return;
    const auto* record = weight.getField(0).segInfos.at(segment.ord);
    jointEnabled = record && record->norms() && record->type == FieldType::TEXT;
    jointLiteral = literal;
  }

  void prepareJoint() {
    const auto& field = weight.getField(0);
    const auto* record = field.segInfos.at(segment.ord);
    const auto& norms = *pool.make<NormsReader>(segment.postingsReader(), *record);
    auto known = norms.possibleCodes();
    auto codes = pool.make_span<uint8_t>(known.empty() ? JointTerm::CODES : known.size());
    if (known.empty()) std::iota(codes.begin(), codes.end(), (uint8_t)0);
    else {
      std::ranges::copy(known, codes.begin());
      std::ranges::sort(codes);
      codes = codes.first((size_t)(std::ranges::unique(codes).begin() - codes.begin()));
    }
    joint = pool.make<Joint>(norms, codes);
    joint->alternatives = pool.make_span<Joint::Alternative>(terms.size());
    if (!jointLiteral.empty()) {
      joint->units = pool.make_span<Floats>(rows.size());
      joint->literalUnits = pool.make_span<Floats>(rows.size());
      joint->literal = jointLiteral;
    }
    std::vector<std::pair<const CachedTermInfo*, JointTerm*>> readers;
    auto get = [&](const CachedTermInfo* info) -> JointTerm* {
      if (!info || info->docFreq(segment.ord) == 0) return nullptr;
      auto found = std::ranges::find_if(readers, [&](const auto& entry) { return entry.first == info; });
      if (found != readers.end()) return found->second;
      auto* source = pool.make<JointTerm>(*info->docsState((size_t)segment.ord), norms, segment.maxDoc());
      readers.emplace_back(info, source);
      return source;
    };
    for (size_t t = 0; t < terms.size(); ++t) {
      const auto& a = *terms[t].alternative;
      auto& bound = joint->alternatives[t];
      bound.bm25 = a.bm25.scorer;
      if (a.completion || !jointLiteral.empty()) {
        auto one = pool.make_span<float>(JointTerm::CODES);
        for (uint8_t n : codes) one[n] = completionPrice(a.weight, *bound.bm25, n);
        bound.one = one;
      }
      if (a.phrase) {
        bound.first = get(a.halves[0]);
        bound.second = get(a.halves[1]);
      } else {
        const bool pair = a.completion && !a.completion->pairUpper.empty();
        bound.first = get(pair ? a.halves[0] : a.info);
      }
    }
    joint->sources = pool.make_span<JointTerm*>(readers.size());
    std::ranges::transform(readers, joint->sources.begin(), [](const auto& entry) { return entry.second; });
  }

  template<class Fold>
  const Joint::Region& jointRegion(bool whole, int32_t doc, std::span<const uint8_t> needed,
                                  float other, const Fold& fold) {
    auto& j = *joint;
    auto& region = j.region[whole];
    if (region.from <= doc && doc < region.past) return region;
    region.from = 0;
    region.past = segment.maxDoc();
    for (auto* source : j.sources) {
      const auto& band = source->at(whole, doc);
      region.from = std::max(region.from, band.from);
      region.past = std::min(region.past, band.past);
    }
    region.highest.fill(other);
    if (whole) region.byNorm.fill(NO_MATCH);
    else {
      region.byNorm = j.region[1].byNorm;
      for (uint8_t n : needed) region.byNorm[n] = NO_MATCH;
    }
    assert(region.from <= doc && doc < region.past);
    // A code stands for a range of lengths. Use its first length for the
    // score, and its last length when budgeting tokens for distinct groups.
    static constexpr auto longest = [] {
      std::array<int32_t, JointTerm::CODES> result{};
      for (size_t n = 0; n + 1 < result.size(); ++n) result[n] = SmallFloat::byte4ToInt((uint8_t)(n + 1)) - 1;
      result.back() = INT32_MAX;
      return result;
    }();
    std::array<Floats, std::tuple_size_v<Limits>> limits;
    auto lanes = std::span(limits).first(this->limits());
    for (size_t offset = 0; offset < needed.size(); offset += BATCH) {
      auto codes = needed.subspan(offset, std::min((size_t)BATCH, needed.size() - offset));
      for (size_t r = 0; r < rows.size(); ++r) {
        Row& row = rows[r];
        row.found = true;
        std::fill_n(row.scores->begin(), codes.size(), NO_MATCH);
        Floats* units = j.units.empty() ? nullptr : &j.units[r];
        Floats* literal = units ? &j.literalUnits[r] : nullptr;
        if (units) {
          std::fill_n(units->begin(), codes.size(), 0.0f);
          std::fill_n(literal->begin(), codes.size(), NO_MATCH);
        }
        for (size_t t = row.begin; t < row.end; ++t) {
          const auto& a = *terms[t].alternative;
          const auto& bound = j.alternatives[t];
          const auto* first = bound.first ? &bound.first->at(whole, doc).tf : nullptr;
          const auto* second = bound.second ? &bound.second->at(whole, doc).tf : nullptr;
          if (a.free) {
            for (float& most : std::span(*row.scores).first(codes.size())) most = std::max(most, 0.0f);
            continue;
          }
          const bool completion = a.completion != nullptr;
          const bool pair = completion && !a.completion->pairUpper.empty();
          std::array<int32_t, BATCH> frequencies;
          Floats upper;
          if (!completion) {
            if (!first) continue;
            int32_t others = std::max(0, SmallFloat::byte4ToInt(row.minNorm) - 1);
            for (size_t i = 0; i < codes.size(); ++i) {
              uint8_t n = codes[i];
              int32_t tf = second ? std::min((*first)[n], (*second)[n]) : (*first)[n];
              frequencies[i] = std::min(tf, std::max(0, longest[n] - others));
            }
            // The scalar term and the impact frontier use this same BM25
            // denominator, including contraction on CPUs with FMA.
            bound.bm25->scoreBlock(frequencies.data(), codes.data(), 1.0f, upper.data(), (int32_t)codes.size());
          }
          for (size_t i = 0; i < codes.size(); ++i) {
            uint8_t n = codes[i];
            if (n == 0 || n < row.minNorm) continue;
            bool exact = completion && !pair && first && (*first)[n] != 0;
            float price;
            if (completion) {
              if (pair && (!first || (*first)[n] == 0)) continue;
              price = a.textPrice(bound.one[n], exact);
            } else {
              if (frequencies[i] == 0) continue;
              price = a.textPrice(roundedClauseScore(a.weight * upper[i]));
            }
            (*row.scores)[i] = std::max((*row.scores)[i], price);
            if (units) {
              float u = bound.one[n];
              (*units)[i] = std::max((*units)[i], u);
              if (j.literal[t] && (!completion || exact || pair)) (*literal)[i] = std::max((*literal)[i], u);
            }
          }
        }
      }
      fold(lanes, codes);
      for (size_t l = 0; l < lanes.size(); ++l) {
        for (size_t i = 0; i < codes.size(); ++i) {
          float upper = lanes[l][i];
          region.byNorm[codes[i]] = std::max(region.byNorm[codes[i]], upper);
          region.highest[l] = std::max(region.highest[l], upper);
        }
      }
    }
    return region;
  }

  template<class Fold>
  void jointLook(const Windows& windows, Outline::Distance distance, std::span<Floats> limits,
                 float floor, const Fold& fold) {
    if (!jointEnabled || distance != Outline::FAR) return;
    if (!joint) prepareJoint();
    auto& j = *joint;
    const auto& bound = jointRegion(true, 0, j.codes, NO_MATCH, fold);
    // Pay for a local curve only at codes that can still win anywhere in
    // the segment. The others keep their valid segment-wide upper price.
    std::array<uint8_t, JointTerm::CODES> codes;
    size_t used = 0;
    float other = NO_MATCH;
    for (uint8_t n : j.codes) {
      if (bound.byNorm[n] >= floor) codes[used++] = n;
      else other = std::max(other, bound.byNorm[n]);
    }
    if (j.ahead.empty()) j.ahead = pool.make_span<std::array<float, JointTerm::CODES>>(BATCH);
    j.aheadWindows = windows;
    j.aheadFloor = floor;
    for (size_t w = 0; w < windows.count(); ++w) {
      if (used == 0) {
        j.ahead[w].fill(NO_MATCH);
        for (size_t l = 0; l < limits.size(); ++l) limits[l][w] = std::min(limits[l][w], bound.highest[l]);
        continue;
      }
      int32_t from = windows.base + ((int32_t)w << windows.shift);
      int32_t past = (int32_t)std::min<int64_t>(windows.end, (int64_t)from + (1 << windows.shift));
      if (std::ranges::none_of(limits, [&](const Floats& lane) { return lane[w] >= floor; })) {
        j.ahead[w].fill(NO_MATCH);
        continue;
      }
      auto perLane = Limits{};
      perLane.fill(NO_MATCH);
      auto& upper = j.ahead[w];
      upper.fill(NO_MATCH);
      for (int32_t doc = from; doc < past;) {
        const auto& region = jointRegion(false, doc, std::span(codes).first(used), other, fold);
        for (size_t l = 0; l < limits.size(); ++l) perLane[l] = std::max(perLane[l], region.highest[l]);
        for (size_t n = 0; n < JointTerm::CODES; ++n) upper[n] = std::max(upper[n], region.byNorm[n]);
        doc = region.past;
      }
      for (size_t l = 0; l < limits.size(); ++l) limits[l][w] = std::min(limits[l][w], perLane[l]);
    }
  }

public:
  Prices(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, Query::Demand demand,
         Query::SupplierExecutionMode mode, CompletionStates expansions, bool withProximity = false)
      : pool(pool), weight(weight), omissionFactors(weight.getFactors().omissions), segment(segment),
        demand(demand), mode(mode), paths(weight.getQuery()),
        states(paths), tie(weight.getQuery().getTie()), expansions(expansions) {
    highest.fill(std::numeric_limits<float>::infinity());
    using Alternative = TypoWeight::Alternative;
    auto allows = [](const Alternative& a, Reading reading) { return a.from <= reading; };
    std::vector<std::vector<const Alternative*>> present;  // by edge
    for (const auto& edge : weight.getEdges()) {
      auto& here = present.emplace_back();
      for (const auto& a : edge.alternatives) {
        if (a.docFreq(segment) > 0) here.push_back(&a);
      }
      std::ranges::stable_sort(here, {}, [](const Alternative* a) { return std::pair(a->free, a->priceOrder()); });
    }
    // A reading that allows no more than one with a larger factor is never the
    // best one, or not the first one.
    lanes = pool.make_span<Lane>(std::size(READINGS));
    size_t kept = 0;
    for (Reading reading : READINGS) {
      if (withProximity && std::ranges::none_of(present, [&](const auto& here) {
            return std::ranges::any_of(here, [&](const Alternative* a) { return allows(*a, reading); });
          })) continue;
      auto allowsMore = [&](const Lane& lane) {
        return std::ranges::any_of(present, [&](const auto& here) {
          return std::ranges::any_of(here, [&](const Alternative* a) {
            return withProximity ? allows(*a, reading) != allows(*a, lane.reading)
                                 : allows(*a, reading) && !allows(*a, lane.reading);
          });
        });
      };
      if (!std::ranges::all_of(lanes.first(kept), allowsMore)) continue;
      lanes[kept++] = {reading, weight.getFactors().readings[(size_t)reading] * weight.getMultiplier()};
    }
    lanes = lanes.first(kept);

    const auto ranks = paths.omissions > 0 ? weight.ranksOfEdges(weight.placesByCost(segment)) : std::vector<size_t>(present.size());
    std::vector<CandidatePrice> allTerms;
    std::vector<Row> allRows;
    edges = pool.make_span<Edge>(present.size());
    for (size_t e = 0; e < edges.size(); e++) {
      const auto& from = weight.getEdges()[e];
      size_t begin = allRows.size();
      Reading fromReading = Reading::TYPED;
      bool free = false;
      size_t priced = 0;  // of its rows
      for (const Alternative* a : present[e]) {
        if (allRows.size() == begin || allRows.back().field != a->field || fromReading != a->from || free != a->free) {
          free = a->free;
          priced += !free;
          fromReading = a->from;
          uint8_t in = 0;
          for (size_t l = 0; l < kept; l++) in |= (uint8_t)((int)allows(*a, lanes[l].reading) << l);
          allRows.push_back({.field = a->field, .lanes = in, .minNorm = from.minNorm,
                             .begin = allTerms.size(), .end = allTerms.size(),
                             .blocks = 0, .pairs = 0, .scores = pool.make<Floats>()});
        }
        allTerms.emplace_back(a).addCost(allRows.back(), segment);
        allTerms.back().most = allTerms.back().highest(segment, weight, from.minNorm);
        allRows.back().end++;
      }
      edges[e] = {.first = from.first, .places = from.places, .begin = begin, .end = allRows.size(),
                  .free = begin + priced, .rank = ranks[e]};
      paths.reachBack(from.places);
    }
    terms = pool.copy_span(std::span(allTerms));
    rows = pool.copy_span(std::span(allRows));
    next = pool.make_span<int32_t>(terms.size());
    std::ranges::transform(terms, next.begin(), [&](const CandidatePrice& term) { return term.firstUnread(segment); });
    outlines = pool.make_span<Outline>(terms.size());
    for (uint32_t wantedLanes = 1; wantedLanes < termsByLanes.size(); wantedLanes++) {
      for (const Row& row : rows) {
        if (!(row.lanes & wantedLanes) || terms[row.begin].alternative->free) continue;
        termsByLanes[wantedLanes] += (int64_t)(row.end - row.begin);
        blocksByLanes[wantedLanes] += row.blocks;
        pairsByLanes[wantedLanes] += row.pairs;
      }
    }
    if (paths.joins() || paths.omissions > 0 || paths.needs()) cells = pool.make_span<Floats>(paths.rows * states.count);
    if (paths.omissible() > 0) parts = pool.make_span<Floats>(edges.size());
    if (paths.all() && std::ranges::any_of(edges, [](const Edge& edge) { return edge.free < edge.end; })) {
      remains = pool.make_span<Floats>(lanes.size());
    }
    imagine();
    if (!withProximity && paths.places() > 1) enableJoint();
  }

  void drain() { demand.drains = true; }

  // How many limits there are.
  size_t limits() const { return wholes() + (paths.all() ? 2 * paths.omissions : 1); }
  // Of any document of the segment.
  const Limits& getHighest() const { return highest; }

  // Whether a document by these lanes may lack a place.
  bool mayLack(uint32_t wantedLanes) const { return paths.omissions > 0 && wantedLanes >> wholes() != 0; }
  // What the terms have in the segment is known once they were looked at. The limits are lower
  // then, and fewer places may lead.
  void settle() { imagine(); }

  void onlyComplete() { allPlaces = paths.all(); }

  // The limits by which a document can have its floor or more, as bits.
  uint32_t lanesFrom(const Limits& limits, float floor) const {
    uint32_t from = 0;
    for (size_t l = 0; l < (allPlaces ? wholes() : this->limits()); l++) from |= (uint32_t)(limits[l] > NO_MATCH && limits[l] >= floor) << l;
    return from;
  }

  // What such documents have.
  Matches::Wanted wantedBy(uint32_t wantedLanes) const {
    if (!paths.all()) return {ALL_READINGS, paths.omissible(), paths.omissible() + 1};
    if (uint32_t lacking = wantedLanes >> wholes(); lacking != 0) {
      const auto most = (size_t)std::bit_width(lacking & ((1u << paths.omissions) - 1));
      return {ALL_READINGS, most, std::min(most, (size_t)std::countr_one(lacking >> paths.omissions)) + 1};
    }
    Matches::Wanted wanted(0, 0, 1);
    for (; wantedLanes != 0; wantedLanes &= wantedLanes - 1) {
      wanted.readings |= bitOf(lanes[(size_t)std::countr_zero(wantedLanes)].reading);
    }
    return wanted;
  }
  // By which readings they may have all places.
  uint8_t readingsOf(uint32_t wantedLanes) const {
    return wantedBy(wantedLanes & ((1u << wholes()) - 1)).readings;
  }

  int64_t countTerms(uint32_t wantedLanes) const { return termsByLanes[rowsOf(wantedLanes)]; }
  // Of all of their lists that have no more than so many.
  int64_t countBlocks(uint32_t wantedLanes, int64_t mostBlocks) const {
    return std::min(blocksByLanes[rowsOf(wantedLanes)], termsByLanes[rowsOf(wantedLanes)] * mostBlocks);
  }
  // How many documents at most have a pair of words, whose text has to be read.
  int64_t countPairs(uint32_t wantedLanes) const { return pairsByLanes[rowsOf(wantedLanes)]; }

  size_t farMasks() const { return (size_t)std::ranges::count_if(expansions, &CompletionState::bitSet); }
  size_t closeMasks() const { return expansions.size(); }
  bool groupTerms() const { return false; }

  // The most that a document of each window can have by the wanted lanes. Windows
  // ascend, those from close up among themselves.
  void raiseRows(const Windows& windows, Outline::Distance distance, uint32_t wantedLanes,
                 int64_t mostBlocks, const NormMask* candidates) {
    size_t size = windows.count();
    assert(size <= BATCH);
    for (Row& row : rows) {
      row.found = (row.lanes & rowsOf(wantedLanes)) != 0;
      if (!row.found) continue;
      std::fill_n(row.scores->begin(), size, NO_MATCH);
      for (size_t t = row.begin; t < row.end; t++) {
        const auto& alternative = *terms[t].alternative;
        outlines[t].raise(alternative, pool, weight, segment, windows, distance, mostBlocks,
                          row.scores->data(), expansions, candidates, row.minNorm);
      }
    }
  }

  void look(const Windows& windows, Outline::Distance distance, uint32_t wantedLanes, int64_t mostBlocks,
            std::span<Floats> limits, GatheredMatches* gathered = nullptr, float floor = 0.0f) {
    auto candidates = gathered ? gathered->mask() : NormMask{};
    raiseRows(windows, distance, wantedLanes, mostBlocks, gathered ? &candidates : nullptr);
    limitRows(wantedLanes, limits, windows.count());
    jointLook(windows, distance, limits, floor, [&](auto byLane, auto codes) {
      limitRows((1u << this->limits()) - 1, byLane, codes.size());
    });
  }

  bool hasJoint() const { return jointEnabled; }

  void keepJoint(std::span<uint64_t> bits, int32_t from, int32_t past, float floor) {
    if (!joint) return;
    auto& j = *joint;
    auto windows = j.aheadWindows;
    auto keep = j.ahead;
    if (keep.empty() || from < windows.base || past > windows.end || j.aheadFloor > floor) return;
    auto flat = j.norms.flatBase();
    auto iter = NormsReader::Iterator(j.norms);
    int32_t count = past - from;
#if defined(__AVX512VBMI__)
    size_t tableFor = SIZE_MAX;
    std::array<uint8_t, JointTerm::CODES> allowedCodes;
#endif
    for (size_t word = 0; word < (size_t)(count + 63) / 64; ++word) {
#if defined(__AVX512VBMI__)
      int32_t first = from + (int32_t)(word * 64);
      int32_t last = (int32_t)std::min<int64_t>(past - 1, (int64_t)first + 63);
      uint64_t mask = bits[word] & (~0ull >> (63 - (last - first)));
      if (flat && mask && windows.of(first) == windows.of(last)) {
        size_t which = windows.of(first);
        if (which != tableFor) {
          tableFor = which;
          std::ranges::transform(keep[which], allowedCodes.begin(), [&](float upper) { return (uint8_t)(upper >= floor); });
        }
        const auto* table = allowedCodes.data();
        auto codes = _mm512_maskz_loadu_epi8(mask, flat + first);
        auto lo = _mm512_permutex2var_epi8(_mm512_loadu_si512(table), codes, _mm512_loadu_si512(table + 64));
        auto hi = _mm512_permutex2var_epi8(_mm512_loadu_si512(table + 128), codes, _mm512_loadu_si512(table + 192));
        auto allowed = _mm512_mask_blend_epi8(_mm512_movepi8_mask(codes), lo, hi);
        bits[word] = mask & _mm512_cmpneq_epi8_mask(allowed, _mm512_setzero_si512());
        continue;
      }
#endif
      uint64_t kept = 0;
      for (uint64_t hits = bits[word]; hits; hits &= hits - 1) {
        int32_t bit = std::countr_zero(hits);
        int32_t doc = from + (int32_t)(word * 64) + bit;
        if (doc >= past) break;
        int32_t n;
        if (flat) n = flat[doc];
        else if (j.norms.isByDoc()) n = j.norms.byDocValue(doc);
        else {
          if (iter.advance(doc) != doc) {
            kept |= 1ull << bit;
            continue;
          }
          n = iter.value();
        }
        kept |= (uint64_t)(keep[windows.of(doc)][(size_t)n] >= floor) << bit;
      }
      bits[word] = kept;
    }
  }

  // Scores n documents, none of which has more than limits, or says that one does
  // not match. They ascend, and are behind those of the calls before. A reading that
  // cannot be the best one, or not give the floor, is not looked at to the end, and
  // has no more than it then seems to have. omitted says how many places each document
  // lacks if that is known, which makes it cheaper, or else is told.
  void score(const int32_t* docs, int32_t n, float* scores, const Limits& limits, float floor = NO_MATCH,
             uint8_t* omitted = nullptr, bool known = false, Reading* readings = nullptr) {
    assert(0 < n && n <= BATCH);
    if (SkipStats::enabled) SkipStats::typoDocsScored += n;
    size_t size = (size_t)n;
    bool asks = paths.omissions > 0 && !known;
    complete.count = lacking.count = 0;
    if (paths.omissions == 0) {
      (paths.all() ? complete : lacking).set(docs, n);
    } else {
      for (int32_t i = 0; i < n; i++) {
        bool all = paths.all() && (!known || omitted[i] == 0);
        if (all) complete.add(docs[i], i);
        if (!all || asks) lacking.add(docs[i], i);
      }
    }
    if (lacking.count > 0) {
      for (Floats& part : parts) std::fill_n(part.begin(), size, NO_MATCH);
    }
    std::fill_n(scores, size, NO_MATCH);
    resetRemains(size);
    if (asks && omitted != nullptr) std::fill_n(omitted, size, 0);
    for (size_t l = 0; l < lanes.size(); l++) {
      if (complete.count > 0) {
        float most = *std::max_element(limits.begin() + (ptrdiff_t)l, limits.begin() + (ptrdiff_t)wholes());
        if (l > 0) complete.narrow(scores, most);
        if (most < floor && !asks) complete.count = 0;
      }
      if (complete.count == 0 && lacking.count == 0) break;
      if (SkipStats::enabled) SkipStats::typoDocsByReading[(int)lanes[l].reading] += complete.count;
      auto openPart = [&](const Edge& edge) -> const Floats* {
        size_t e = (size_t)(&edge - edges.data());
        const Wanted& docs = wantedFor(e, l);
        if (docs.count == 0 || !scoreEdge(edge, l, &docs, size)) return nullptr;
        if (lacking.count > 0) raisePart(e, l, size);
        return &part;
      };
      if (complete.count == 0) {
        for (const Edge& edge : edges) openPart(edge);
        continue;
      }
      scoreComplete(read.data(), size, openPart);
      for (size_t i = 0; i < size; i++) {
        float score = remaining(l, i, times(lanes[l].factor, read[i]));
        if (readings != nullptr && score > scores[i]) readings[i] = lanes[l].reading;
        scores[i] = std::max(scores[i], score);
      }
      if (asks) lacking.narrow(scores, std::numeric_limits<float>::lowest());
    }
    if (lacking.count == 0) return;
    if (!paths.all()) return scoreEnough(scores, size);
    std::span<const Floats> last = follow(states, size, [this](const Edge& edge) { return bestPart(edge); });
    for (int32_t i = 0; i < lacking.count; i++) {
      size_t at = (size_t)lacking.at[(size_t)i];
      size_t lacks = known ? omitted[at] : 1;
      while (asks && lacks < paths.omissions && last[lacks][at] == NO_MATCH) lacks++;
      scores[at] = scoreLacking(lacks, at, last[lacks][at]);
      if (omitted != nullptr) omitted[at] = (uint8_t)lacks;
    }
  }
};
