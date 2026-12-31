// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <boost/container/small_vector.hpp>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

#if defined(__SSE2__)
#include <immintrin.h>
#endif

#include "luxir/query/ExistsQuery.h"
#include "luxir/query/Query.h"
#include "luxir/query/PointsMaterialize.h"
#include "luxir/query/NumericIndexPrice.h"
#include "luxir/query/WindowFillBulkScorer.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/PointsReader.h"
#include "luxir/reader/SharedPartRound.h"
#include "luxir/store/RequestControl.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/Once.h"
#include "CatalogPredicates.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/util/NumericUtils.h"

namespace luxir {

// Numeric predicate over the doc-order numeric column: either one inclusive
// range or an exact sorted value set. Every numeric field type stores an
// order-preserving encoded int64 (INT raw, FLOAT/DOUBLE Lucene sortable bits,
// DATE epoch units), so pruning and comparisons happen in encoded space. A
// document matches when any value satisfies the range or set.
class NumericPredicateQuery final : public Query {
public:
  enum class ScorerArm : uint8_t {
    SPARSE_VERIFY,
    POSTINGS,
    POINTS,
    ZONE_MAP,
    SCAN,
    COMPLEMENT,
  };

  // C++ execution override. Set before creating weights; absent uses pricing.
  std::optional<ScorerArm> forcedArm;

private:
  std::string_view field;
  PointsReader::ValueRange envelope;
  // hi - lo, so matchesValue's range test is one subtract and one compare.
  // An empty range (hi < lo) wraps; every scorer entry point rejects it first.
  uint64_t envelopeWidth;
  std::span<const int64_t> exactValues;
  std::span<const PointsReader::ValueRange> exactIntervals;
  // Bit v - envelope.lo tells whether v is in the set (makeMemberBits); empty
  // for a set too wide for it, which searches its intervals.
  std::span<const uint64_t> memberBits;
  // Normally SEGMENT_STABLE; REQUEST_STABLE when a bound came from the request
  // clock (unrounded NOW). Such keys never repeat across requests, so skip the
  // shared cache and admission history while still deduplicating in the request.
  // equals()/hash() ignore this: BooleanQuery dedups by equals(), and cache
  // lifetime must not change membership.
  FilterKeyScope filterKeyScope = FilterKeyScope::SEGMENT_STABLE;

public:
  bool recoverableAsPredicate() const noexcept override { return true; }

  static inline bool disableShapesForTests = false;
#ifndef NDEBUG
  // Observe actual verification, not column decoding or metadata navigation.
  // Tests install this only after the product has been built.
  static inline thread_local void (*verificationObserver)(const NumericPredicateQuery&, int32_t) = nullptr;
#endif

  NumericPredicateQuery(std::string_view field, int64_t lo, int64_t hi,
                        FilterKeyScope filterKeyScope = FilterKeyScope::SEGMENT_STABLE)
    : Query(QueryKind::NUMERIC_PREDICATE), field(field), envelope{lo, hi},
      envelopeWidth((uint64_t)hi - (uint64_t)lo), filterKeyScope(filterKeyScope) {}

  NumericPredicateQuery(std::string_view field,
                        std::span<const int64_t> exactValues,
                        std::span<const PointsReader::ValueRange> intervals,
                        std::span<const uint64_t> memberBits = {})
    : Query(QueryKind::NUMERIC_PREDICATE), field(field),
      envelope{exactValues.front(), exactValues.back()},
      envelopeWidth((uint64_t)envelope.hi - (uint64_t)envelope.lo),
      exactValues(exactValues), exactIntervals(intervals), memberBits(memberBits) {
    assert(exactValues.size() > 1);
    assert(!intervals.empty());
    assert(std::is_sorted(exactValues.begin(), exactValues.end()));
    assert(std::adjacent_find(exactValues.begin(), exactValues.end())
           == exactValues.end());
  }

  // The memberBits of a set of ascending values, none when they span more than
  // MAX_MEMBER_BITS: 8 KB, which stays in the first-level cache and costs
  // little to clear beside a filter.
  static constexpr uint64_t MAX_MEMBER_BITS = 1 << 16;
  static std::span<const uint64_t> makeMemberBits(MemPool& pool, std::span<const int64_t> values) {
    uint64_t width = (uint64_t)values.back() - (uint64_t)values.front();
    if (width >= MAX_MEMBER_BITS) return {};
    auto bits = pool.make_span_zeroed<uint64_t>((size_t)(width / 64 + 1));
    for (int64_t value : values) {
      uint64_t at = (uint64_t)value - (uint64_t)values.front();
      bits[(size_t)(at / 64)] |= 1ULL << (at % 64);
    }
    return bits;
  }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const NumericPredicateQuery&>(other);
    if (field != rhs.field
        || envelope.lo != rhs.envelope.lo || envelope.hi != rhs.envelope.hi
        || exactValues.size() != rhs.exactValues.size()
        || exactIntervals.size() != rhs.exactIntervals.size()
        || !std::equal(exactValues.begin(), exactValues.end(),
                       rhs.exactValues.begin())) {
      return false;
    }
    return std::equal(
        exactIntervals.begin(), exactIntervals.end(),
        rhs.exactIntervals.begin(),
        [](const PointsReader::ValueRange& a,
           const PointsReader::ValueRange& b) {
          return a.lo == b.lo && a.hi == b.hi;
        });
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), field);
    value = mixHash(value, envelope.lo);
    value = mixHash(value, envelope.hi);
    value = mixSampledSequence(
        value, exactValues,
        [](uint64_t seed, int64_t exact) {
          return mixHash(seed, exact);
        });
    return mixSampledSequence(
        value, exactIntervals,
        [](uint64_t seed, const PointsReader::ValueRange& interval) {
          seed = mixHash(seed, interval.lo);
          return mixHash(seed, interval.hi);
        });
  }

  std::string_view getField() const { return field; }

  // What a supplier for a segment reads, settled from the column's bounds
  // before anything is opened: nothing when the range misses them, the
  // documents with a value when it covers them, else the column, with the
  // points when the supplier reaches them without first pricing numeric
  // postings. The read declaration names the same parts.
  enum class RangeParts : uint8_t { NONE, DOCS, COLUMN, COLUMN_POINTS };
  RangeParts rangeParts(const DecodedFieldRecord& info) const {
    const auto* bounds = info.scalarBounds();
    if (info.docsWithField == 0 || !bounds || getHi() < getLo() || !intersects(bounds->min, bounds->max)) {
      return RangeParts::NONE;
    }
    if (covers(bounds->min, bounds->max)) return RangeParts::DOCS;
    return info.points() && !info.terms() ? RangeParts::COLUMN_POINTS : RangeParts::COLUMN;
  }

  void declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                    float multiplier) const override;
  int64_t getLo() const { return envelope.lo; }
  int64_t getHi() const { return envelope.hi; }
  bool isExactSet() const { return !exactValues.empty(); }
  std::span<const int64_t> getExactValues() const { return exactValues; }
  std::span<const PointsReader::ValueRange> intervals() const {
    return exactIntervals.empty()
        ? std::span<const PointsReader::ValueRange>(&envelope, 1)
        : exactIntervals;
  }

  // The range test is inlined into every per-value loop; the exact-set
  // search stays out of line. One unsigned compare: a short-circuit lower
  // bound mispredicts on about half the values of an interior range.
  LUXIR_INLINE bool matchesValue(int64_t value) const {
    if (exactValues.empty()) {
      return (uint64_t)value - (uint64_t)envelope.lo <= envelopeWidth;
    }
    return matchesExact(value);
  }

  LUXIR_INLINE bool inEnvelope(int64_t value) const {
    return (uint64_t)value - (uint64_t)envelope.lo <= envelopeWidth;
  }

  LUXIR_NOINLINE bool matchesExact(int64_t value) const {
    if (!memberBits.empty()) {
      uint64_t at = (uint64_t)value - (uint64_t)envelope.lo;
      bool inside = at <= envelopeWidth;
      return inside & (memberBits[inside ? (size_t)(at / 64) : 0] >> (at % 64));
    }
    // Most values miss a set that spans little of the column, which this branch
    // predicts.
    if ((uint64_t)value - (uint64_t)envelope.lo > envelopeWidth) return false;
    // The first interval to end at or after value, or the last one. Neither
    // the search nor its test branches on the value, which a scan mispredicts.
    const PointsReader::ValueRange* found = exactIntervals.data();
    for (size_t size = exactIntervals.size(); size > 1;) {
      size_t half = size / 2;
      found += half * (size_t)(found[half - 1].hi < value);
      size -= half;
    }
    return (uint64_t)value - (uint64_t)found->lo <= (uint64_t)found->hi - (uint64_t)found->lo;
  }

  bool intersects(int64_t min, int64_t max) const {
    if (exactValues.empty()) {
      return !(max < envelope.lo || envelope.hi < min);
    }
    auto found = std::lower_bound(
        exactIntervals.begin(), exactIntervals.end(), min,
        [](const PointsReader::ValueRange& interval, int64_t target) {
          return interval.hi < target;
        });
    return found != exactIntervals.end() && found->lo <= max;
  }

  bool covers(int64_t min, int64_t max) const {
    if (exactValues.empty()) return envelope.lo <= min && max <= envelope.hi;
    auto found = std::lower_bound(
        exactIntervals.begin(), exactIntervals.end(), min,
        [](const PointsReader::ValueRange& interval, int64_t target) {
          return interval.hi < target;
        });
    return found != exactIntervals.end()
        && found->lo <= min && max <= found->hi;
  }

  // A matching doc has a value inside a range or equal to a set member, so
  // either way inside [lo, hi] (the set's first and last values).
  std::optional<ValueEnvelope> requiredValueEnvelope(
      std::string_view target) const override {
    if (target != field) return std::nullopt;
    return ValueEnvelope{envelope.lo, envelope.hi};
  }

  MatchState mayMatch(const CatalogSummaryView& view) const override {
    if (envelope.lo > envelope.hi) {
      if (!view.record(field)) return MatchState::UNKNOWN;
      view.prove("empty numeric range");
      return MatchState::EMPTY;
    }
    return proof::numericMatch(view, field, [this](int64_t min, int64_t max) { return intersects(min, max); });
  }

  float valueMatchCost() const {
    if (!isExactSet()) return 1.0f;
    return (float)(std::bit_width(exactIntervals.size()) + 1);
  }
  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    unused(ctx);
    out.appendByte(exactValues.empty() ? 0 : 1);
    out.appendString(field);
    if (exactValues.empty()) {
      out.appendInt64(envelope.lo);
      out.appendInt64(envelope.hi);
    } else {
      out.appendSize(exactValues.size());
      for (int64_t value : exactValues) out.appendInt64(value);
    }
    return forcedArm ? FilterKeyScope::UNCACHEABLE : filterKeyScope;
  }

  Query::Weight* createWeight(Context& context, int32_t flags,
                              float multiplier = 1.0f) override;

  // PredicateScorer is the sparse two-phase verifier and, when instantiated
  // with IntColReader::Iterator, the benchmark's full column-scan baseline.
  template <class ColIter>
  class PredicateScorer final : public Query::ConstantScorer {
    static constexpr bool kBulk = std::is_same_v<ColIter, IntColReader::Iterator>;
    IntColReader& reader;
    ColIter iter;
    const NumericPredicateQuery& query;
    bool allMatch;
    bool multi;
    bool valueRange;  // every document has one value, and one range takes it
    int32_t docid = -1;

    LUXIR_INLINE void observe(int32_t doc) {
#ifndef NDEBUG
      if (verificationObserver != nullptr) verificationObserver(query, doc);
#else
      unused(doc);
#endif
    }

    bool rankMatches(int32_t doc, int32_t rank) {
      observe(doc);
      if (!multi) {
        if (allMatch) return true;
        return query.matchesValue(iter.values().valueAt(rank));
      }
      auto [start, end] = reader.getStartEndValueRank(rank);
      if (allMatch) return start < end;
      for (int64_t r = start; r < end; r++) {
        if (query.matchesValue(iter.values().valueAt(r))) return true;
      }
      return false;
    }

    bool valueMatches() {
      return docid != PostingsReader::END && rankMatches(docid, iter.rank());
    }

    // Bit i: whether values[i] is in the query's range, for the n <= 64 of them.
    LUXIR_INLINE uint64_t rangeMask(const int64_t* values, int32_t n) const {
      const uint64_t lo = (uint64_t)query.envelope.lo, width = query.envelopeWidth;
      uint64_t bits = 0;
      if (n == 64) [[likely]] {
        for (int32_t i = 0; i < 64; i++) bits |= (uint64_t)((uint64_t)values[i] - lo <= width) << i;
        return bits;
      }
#pragma GCC novector
      for (int32_t i = 0; i < n; i++) bits |= (uint64_t)((uint64_t)values[i] - lo <= width) << i;
      return bits;
    }

    // The first document of [doc, end) with a value in the range, or end. Loads
    // nothing but values per document: with the cursor's bounds and the query in
    // memory, the time of a scan hung on where its loop was in the program.
    LUXIR_NOINLINE int32_t scanValues(int32_t doc, int32_t end) {
      const uint64_t lo = (uint64_t)query.envelope.lo, width = query.envelopeWidth;
      while (doc < end) {
        auto decoded = iter.values().valuesFrom(doc);
        const int64_t* values = decoded.data();
        const int32_t n = (int32_t)std::min<int64_t>((int64_t)decoded.size(), end - doc);
        int32_t i = 0;
        while (i < n && (uint64_t)values[i] - lo > width) i++;
#ifndef NDEBUG
        for (int32_t k = 0; k < std::min(i + 1, n); k++) observe(doc + k);
#endif
        doc += i;
        if (i < n) break;
      }
      return doc;
    }

    // The same, with the next few values tested here: where many are in the
    // range, a call for each would cost more than it saves.
    LUXIR_INLINE int32_t scanRange(int32_t doc, int32_t end) {
      constexpr int32_t kNear = 4;
      if (end - doc >= kNear) {
        auto values = iter.values().valuesFrom(doc);
        if (values.size() >= (size_t)kNear) {
#pragma GCC unroll 4
          for (int32_t i = 0; i < kNear; i++, doc++) {
            observe(doc);
            if ((uint64_t)values[(size_t)i] - (uint64_t)query.envelope.lo <= query.envelopeWidth) return doc;
          }
        }
      }
      return scanValues(doc, end);
    }

    // Calls scan(test) with this column's per-document test. Scans step with
    // iter.nextWhere, which keeps the cursor in registers, and store docid
    // once per call; a single-valued predicate gets its own small loop so the
    // value test inlines into it.
    template <typename Scan>
    LUXIR_INLINE int32_t withTest(Scan&& scan) {
      if (!multi && !allMatch) {
        return scan([this](int32_t doc, int32_t rank) LUXIR_INLINE {
          observe(doc);
          return query.matchesValue(iter.values().valueAt(rank));
        });
      }
      return scan([this](int32_t doc, int32_t rank) { return rankMatches(doc, rank); });
    }

    // withTest() for a loop kept out of line: a range and a single-valued set
    // get one each. In a shared loop, the set's call decides how the range's
    // test compiles.
    template <typename Scan>
    LUXIR_INLINE int32_t withOwnTest(Scan&& scan) {
      if (!allMatch && !query.isExactSet()) {
        if (multi) {
          return scan([this](int32_t doc, int32_t rank) LUXIR_INLINE {
            observe(doc);
            auto [start, end] = reader.getStartEndValueRank(rank);
            for (int64_t r = start; r < end; r++) {
              if (query.inEnvelope(iter.values().valueAt(r))) return true;
            }
            return false;
          });
        }
        return scan([this](int32_t doc, int32_t rank) LUXIR_INLINE {
          observe(doc);
          return query.inEnvelope(iter.values().valueAt(rank));
        });
      }
      if (!multi && !allMatch) {
        return scan([this](int32_t doc, int32_t rank) LUXIR_INLINE {
          observe(doc);
          return query.matchesExact(iter.values().valueAt(rank));
        });
      }
      return scan([this](int32_t doc, int32_t rank) { return rankMatches(doc, rank); });
    }

  public:
    PredicateScorer(IntColReader& reader, const NumericPredicateQuery& query,
                bool allMatch,
                float constantScore)
      : Query::ConstantScorer(constantScore), reader(reader), iter(reader),
        query(query), allMatch(allMatch), multi(reader.multiValued()),
        valueRange(kBulk && !allMatch && !multi && iter.allRows() && query.exactValues.empty()) {}

    [[gnu::cold]] void reset() override {
      iter.reset();
      docid = -1;
    }

    int32_t approximationNext() override {
      docid = iter.next();
      return docid;
    }
    int32_t approximationAdvance(int32_t target) override {
      docid = iter.advance(target);
      return docid;
    }
    int32_t approximationDocId() override { return docid; }
    bool matches() override { return valueMatches(); }
    float matchCost() override {
      if (allMatch) return 0.0f;
      if (!multi) return query.valueMatchCost();
      int64_t docs = reader.docsWithField();
      float valuesPerDoc = docs > 0
          ? (float)reader.numValues() / (float)docs : 1.0f;
      return valuesPerDoc * query.valueMatchCost();
    }

    int32_t next() override {
      if constexpr (kBulk) if (valueRange) {
        if (docid == PostingsReader::END) return docid;
        return docid = iter.advance(scanRange(docid + 1, iter.rankEnd()));
      }
      docid = withTest([this](auto test) { return iter.nextWhere(test); });
      return docid;
    }
    int32_t advance(int32_t target) override {
      assert(docid < target);
      docid = iter.advance(target);
      if (docid == PostingsReader::END) return docid;
      if constexpr (kBulk) if (valueRange) {
        return docid = iter.advance(scanRange(docid, iter.rankEnd()));
      }
      docid = withTest([this](auto test) {
        return test(docid, iter.rank()) ? docid : iter.nextWhere(test);
      });
      return docid;
    }
    int32_t docId() override { return docid; }

    int32_t advanceApproximationWindow(int32_t min, int32_t max) override {
      if (min >= max) return max;
      if (docid < min) docid = iter.advance(min);
      return docid;
    }

    int32_t advanceWindow(int32_t min, int32_t max) override {
      if (min >= max) return max;
      if (docid < min) docid = iter.advance(min);
      if (docid >= max) return docid;
      if constexpr (kBulk) if (valueRange) {
        return docid = iter.advance(scanRange(docid, std::min(max, iter.rankEnd())));
      }
      docid = withTest([this, max](auto test) {
        if (test(docid, iter.rank())) return docid;
        return iter.nextWhere([&test, max](int32_t doc, int32_t rank) LUXIR_INLINE {
          return doc >= max || test(doc, rank);
        });
      });
      return docid;
    }

    void intersectCandidateBits(std::span<uint64_t> words, int32_t min) override {
      // Keep each value loop's registers independent of the filter dispatch.
      // A word's matches gather in a register and are stored once: clearing
      // a bit per miss made every value test's outcome a branch, which a
      // filter matching some of a sparse lead's candidates mispredicts.
      docid = withOwnTest([this, words, min](auto test) LUXIR_NOINLINE {
        uint64_t* const data = words.data();
        const size_t count = words.size();
        int32_t current = docid;
        int32_t wordMin = min;
        if (iter.allRows() && current <= min) {
          // A candidate's rank is its docid, so nothing steps the cursor
          // per candidate: it moves once, to the last one.
          const int64_t end = iter.rankEnd();
          int32_t last = -1;
          for (size_t w = 0; w < count; w++, wordMin += 64) {
            uint64_t candidates = data[w];
            if (candidates == 0) continue;
            last = wordMin + 63 - (int32_t)std::countl_zero(candidates);
            if (last >= end) {
              candidates = wordMin < end ? candidates & ((1ULL << (end - wordMin)) - 1) : 0;
            }
            uint64_t matched = 0;
            for (; candidates != 0; candidates &= candidates - 1) {
              int32_t bit = (int32_t)std::countr_zero(candidates);
              matched |= (uint64_t)test(wordMin + bit, wordMin + bit) << bit;
            }
            data[w] = matched;
          }
          return last < 0 ? current : iter.advance(last);
        }
        for (size_t w = 0; w < count; w++, wordMin += 64) {
          uint64_t candidates = data[w];
          if (candidates == 0) continue;
          uint64_t matched = 0;
          do {
            int32_t bit = (int32_t)std::countr_zero(candidates);
            int32_t doc = wordMin + bit;
            if (current < doc) current = iter.advance(doc);
            if (current == doc) matched |= (uint64_t)test(doc, iter.rank()) << bit;
            candidates &= candidates - 1;
          } while (candidates != 0);
          data[w] = matched;
        }
        return current;
      });
    }

    void fillWindowBits(std::span<uint64_t> words, int32_t min,
                        int32_t max) override {
      skipCount(SkipStats::countBulkFillCalls);
      if (min >= max) return;
      if (docid < min) docid = iter.advance(min);
      if (docid >= max) return;
      if constexpr (kBulk) if (valueRange) {
        const int32_t end = std::min(max, iter.rankEnd());
        for (int32_t doc = docid, n; doc < end; doc += n) {
          auto values = iter.values().valuesFrom(doc);
          int32_t index = doc - min, bit = index & 63;
          n = (int32_t)std::min<int64_t>((int64_t)values.size(), std::min(end - doc, 64 - bit));
          words[(size_t)(index >> 6)] |= rangeMask(values.data(), n) << bit;
#ifndef NDEBUG
          for (int32_t i = 0; i < n; i++) observe(doc + i);
#endif
        }
        docid = iter.advance(max);
        return;
      }
      docid = withTest([this, words, min, max](auto test) {
        auto mark = [&test, words, min, max](int32_t doc, int32_t rank) LUXIR_INLINE {
          if (doc >= max) return true;
          if (test(doc, rank)) {
            int32_t index = doc - min;
            words[(size_t)(index >> 6)] |= 1ULL << (index & 63);
          }
          return false;
        };
        mark(docid, iter.rank());
        return iter.nextWhere(mark);
      });
    }
  };

  enum class BlockRelation : uint8_t {
    OUTSIDE,
    INSIDE,
    CROSSES
  };

  // A block's relation to the predicate. A CROSSES block is refined below
  // block granularity: per leaf zone (any encoding), and for a linear-fit
  // block by the rank intervals the codec bounds. runAt walks the refinement
  // as runs of in-block ranks sharing one relation, so consumers emit INSIDE
  // runs, skip OUTSIDE runs and check values (CrossingValues) only in CROSSES
  // runs.
  struct BlockPlan {
    static constexpr uint32_t LEAF_SIZE = NumColumnFormat::LEAF_ZONE_SIZE;
    static_assert(NumColumnFormat::LEAVES_PER_BLOCK <= 8);
    static_assert(IntColReader::BLOCK_SIZE <= UINT16_MAX);

    BlockRelation relation = BlockRelation::OUTSIDE;
    // Bit i describes the block's leaf i: inside, crossing, or neither
    // (outside).
    uint8_t leafInside = 0;
    uint8_t leafCrossing = 0;
    // Classification already establishes the domain of the residual bounds.
    // Do not re-read codec metadata and query kind for every crossing value.
    // The residuals are the block's packed slots (NumBlockInfo::
    // slotComparable): FOR residuals, DICT codes, or the ALP scaled
    // integers of a block without exceptions. CrossingValues finds how the
    // others decide their CROSSES values when it first reads one.
    // The flags share a byte, which keeps a plan at 20 bytes.
    bool residualComparable : 1 = false;
    // A RUNS block whose matching runs are not adjacent: CROSSES values are
    // compared a run at a time (CrossingValues::runMask), never decoded.
    bool runs : 1 = false;
    // A residual-comparable block of one-bit residuals: a packed word, or its
    // complement, is the mask of its 64 values (forEachOneBitWord).
    bool oneBit : 1 = false;
    // In-block ranks outside [checkBegin, checkEnd) cannot match; ranks in
    // [insideBegin, insideEnd) all match.
    uint16_t checkBegin = 0;
    uint16_t checkEnd = 0;
    uint16_t insideBegin = 0;
    uint16_t insideEnd = 0;
    // Read only for CROSSES runs of residual-comparable blocks: matching
    // residuals are [residualLower, residualLower + residualWidth].
    uint32_t residualLower = 0;
    uint32_t residualWidth = 0;

    struct Run {
      BlockRelation relation;
      uint32_t end;
    };

    // Whether whole blocks resolve without testing values one at a time.
    bool wholesale() const { return oneBit || runs; }

    // The relation shared by in-block ranks [rank, end). end is capped at
    // BLOCK_SIZE, not at the block's value count; callers clamp it.
    Run runAt(uint32_t rank) const {
      if (relation != BlockRelation::CROSSES) {
        return {relation, IntColReader::BLOCK_SIZE};
      }
      if (rank < checkBegin) return {BlockRelation::OUTSIDE, checkBegin};
      if (rank >= checkEnd) {
        return {BlockRelation::OUTSIDE, IntColReader::BLOCK_SIZE};
      }
      if (rank >= insideBegin && rank < insideEnd) {
        return {BlockRelation::INSIDE, insideEnd};
      }
      uint32_t leaf = rank / LEAF_SIZE;
      uint32_t end = std::min<uint32_t>(checkEnd, (leaf + 1) * LEAF_SIZE);
      if (rank < insideBegin) end = std::min<uint32_t>(end, insideBegin);
      uint32_t bit = 1u << leaf;
      BlockRelation leafRelation = (leafInside & bit) != 0
          ? BlockRelation::INSIDE
          : (leafCrossing & bit) != 0 ? BlockRelation::CROSSES
                                      : BlockRelation::OUTSIDE;
      return {leafRelation, end};
    }

    // Calls fn(relation, begin, end) for each run of the block's `count`
    // values.
    template <typename Fn>
    void forEachRun(uint32_t count, Fn&& fn) const {
      for (uint32_t rank = 0; rank < count;) {
        Run run = runAt(rank);
        uint32_t end = std::min(run.end, count);
        fn(run.relation, rank, end);
        rank = end;
      }
    }
  };

  // Query-local execution metadata. Neither construction nor planning touches
  // the blocks. Producers and the compact rejection index share the same
  // refinement on first executing use.
  class BlockPlans {
    MemPool& pool;
    IntColReader& reader;
    const NumericPredicateQuery& query;
    std::span<BlockPlan> plans;
    std::span<uint64_t> initialized;
    bool complete = false;

    void allocate() {
      if (!plans.empty()) return;
      size_t count = (size_t)reader.numBlocks();
      auto* storage = (BlockPlan*)pool.alloc(count * sizeof(BlockPlan), alignof(BlockPlan));
      plans = {storage, count};
    }

    void classify(size_t block) {
      // Construct in place: narrow stores followed by a whole-plan assignment
      // cause store/reload stalls on broad execution.
      new (plans.data() + block) BlockPlan(query.classifyBlock(reader, (int64_t)block));
      skipCount(SkipStats::numericPredicateClassifiedBlocks);
    }

  public:
    BlockPlans(MemPool& pool, IntColReader& reader,
               const NumericPredicateQuery& query)
        : pool(pool), reader(reader), query(query) {}

    const BlockPlan& operator[](size_t block) {
      if (!complete) {
        allocate();
        if (initialized.empty()) {
          initialized = pool.make_span<uint64_t>((plans.size() + 63) / 64);
          std::fill(initialized.begin(), initialized.end(), 0);
        }
        uint64_t bit = 1ULL << (block & 63);
        if ((initialized[block >> 6] & bit) == 0) {
          classify(block);
          initialized[block >> 6] |= bit;
        }
      }
      return plans[block];
    }

    std::span<const BlockPlan> all() {
      if (!complete) {
        allocate();
        for (size_t block = 0; block < plans.size(); block++) {
          if (initialized.empty() || (initialized[block >> 6] & (1ULL << (block & 63))) == 0) {
            classify(block);
          }
        }
        complete = true;
      }
      return plans;
    }

    // Prepare just the value blocks a window can read. The returned span is
    // indexed by absolute block number; only this range is initialized. Keep
    // the readiness checks out of the run/value loops used by both producers.
    std::span<const BlockPlan> forValues(int64_t begin, int64_t end) {
      assert(begin < end);
      size_t first = (size_t)(begin / IntColReader::BLOCK_SIZE);
      size_t last = (size_t)((end - 1) / IntColReader::BLOCK_SIZE);
      for (size_t block = first; block <= last; block++) (*this)[block];
      return plans;
    }
  };

  class ColumnProof final : public Query::MembershipProof {
    MemPool& pool;
    IntColReader& reader;
    const NumericPredicateQuery& query;
    BlockPlans& plans;
    bool fullIndex;
    bool indexed = false;
    std::span<Range> outside;
    size_t cursor = 0;
    screaming::BitSet::Selector* selector = nullptr;
    screaming::BitSet::Iterator* docs = nullptr;

    void ensureSelector() {
      if (const auto* bits = reader.docsReader().bitset(); selector == nullptr && bits) {
        selector = pool.make<screaming::BitSet::Selector>(
            *bits, pool.make_span<int32_t>((size_t)bits->nBuckets + 1));
      }
    }

    int32_t docForRank(int32_t rank) {
      if (rank >= reader.docsWithField()) return PostingsReader::END;
      return selector == nullptr ? rank : selector->select(rank);
    }

    Range localRange(int32_t target) {
      ensureSelector();
      int32_t rank = target;
      if (selector != nullptr) {
        if (docs == nullptr) {
          docs = pool.make<screaming::BitSet::Iterator>(*reader.docsReader().bitset());
        } else if (target < docs->val()) {
          docs->reset();
        }
        target = target > docs->val() ? docs->advance(target) : docs->val();
        if (target == screaming::BitSet::END) return {PostingsReader::END, PostingsReader::END};
        rank = docs->rank();
      }
      while (rank < reader.docsWithField()) {
        int64_t block = rank / IntColReader::BLOCK_SIZE;
        NumBlockZone zone = reader.blockZone(block);
        int64_t endRank = (block + 1) * IntColReader::BLOCK_SIZE;
        bool possible = query.intersects(zone.min, zone.max);
        if (possible && !query.covers(zone.min, zone.max)) {
          // Sparse use needs only a local rejection bound. Crossing leaves
          // remain possible; the candidate verifier handles their values.
          int64_t leaf = rank / NumColumnFormat::LEAF_ZONE_SIZE;
          zone = reader.leafMeta().leafZone(leaf);
          possible = query.intersects(zone.min, zone.max);
          endRank = (leaf + 1) * NumColumnFormat::LEAF_ZONE_SIZE;
        }
        int32_t end = (int32_t)std::min<int64_t>(reader.numValues(), endRank);
        if (possible) return {target, docForRank(end)};
        rank = end;
        target = docForRank(rank);
      }
      return {PostingsReader::END, PostingsReader::END};
    }

    void buildIndex() {
      ensureSelector();
      boost::container::small_vector<Range, 8> ranges;
      auto refined = plans.all();
      for (int64_t block = 0; block < reader.numBlocks(); block++) {
        const auto& plan = refined[(size_t)block];
        uint32_t count = (uint32_t)reader.valuesInBlock(block);
        plan.forEachRun(count, [&](BlockRelation relation, uint32_t begin, uint32_t end) {
          if (relation != BlockRelation::OUTSIDE) return;
          int32_t base = (int32_t)(block * IntColReader::BLOCK_SIZE);
          Range range{base + (int32_t)begin, base + (int32_t)end};
          if (!ranges.empty() && ranges.back().end == range.begin) ranges.back().end = range.end;
          else ranges.push_back(range);
        });
      }
      if (selector != nullptr) {
        int32_t first = selector->select(0);
        for (auto& range : ranges) {
          if (range.begin != 0) range.begin = docForRank(range.begin);
          range.end = docForRank(range.end);
        }
        if (first > 0 && (ranges.empty() || ranges.front().begin > 0)) {
          ranges.insert(ranges.begin(), Range{0, first});
        }
      } else if (!ranges.empty() && ranges.back().end == reader.numValues()) {
        ranges.back().end = PostingsReader::END;
      }
      int32_t afterLast = selector == nullptr ? (int32_t)reader.numValues()
          : selector->select(reader.docsWithField() - 1) + 1;
      if ((ranges.empty() || ranges.back().end != PostingsReader::END)
          && afterLast < PostingsReader::END) {
        ranges.push_back({afterLast, PostingsReader::END});
      }
      outside = pool.make_span<Range>(ranges.size());
      std::copy(ranges.begin(), ranges.end(), outside.begin());
      indexed = true;
      skipCount(SkipStats::numericPredicateProofIndexes);
    }

    Range nextRange(int32_t target) override {
      if (!fullIndex) return localRange(target);
      if (!indexed) buildIndex();
      if (cursor > 0 && target < outside[cursor - 1].end) cursor = 0;
      cursor = (size_t)screaming::gallopLowerBound(
          (int64_t)cursor, (int64_t)outside.size(), target + 1,
          [&](int64_t i) { return outside[(size_t)i].end; });
      if (cursor < outside.size() && target >= outside[cursor].begin) {
        target = outside[cursor++].end;
      }
      return {target, cursor < outside.size() ? outside[cursor].begin : PostingsReader::END};
    }

  public:
    ColumnProof(MemPool& pool, IntColReader& reader,
                const NumericPredicateQuery& query, BlockPlans& plans, bool fullIndex)
        : pool(pool), reader(reader), query(query), plans(plans), fullIndex(fullIndex) {
      assert(!reader.multiValued());
    }

    void reset() override {
      MembershipProof::reset();
      cursor = 0;
      if (docs != nullptr) docs->reset();
    }
  };

  // What a RUNS block's runs settle (classifyBlock): its leaves exactly, and
  // the in-block ranks [first, last) of its matching runs when those are
  // adjacent. Returned by value: classifyBlock's plan must not have its
  // address taken, or it is built on the stack with narrow stores and
  // copied out whole, a store-forwarding stall on every block classified.
  struct RunsClass {
    uint8_t leafInside = 0;
    uint8_t leafCrossing = 0;
    bool adjacent = true;
    uint16_t first = 0;
    uint16_t last = 0;
  };

  LUXIR_NOINLINE RunsClass classifyRuns(const IntColReader& reader, int64_t blockNum,
                                        uint32_t count) const {
    constexpr uint32_t LEAF = BlockPlan::LEAF_SIZE;
    int64_t blockStart = blockNum * (int64_t)IntColReader::BLOCK_SIZE;
    uint8_t leafMatch = 0;
    uint8_t leafMiss = 0;
    uint32_t first = count;
    uint32_t last = 0;
    bool adjacent = true;
    reader.valueColumn().forEachRun(blockStart, blockStart + count,
        [&](int64_t from, int64_t to, int64_t value) {
          uint32_t begin = (uint32_t)(from - blockStart);
          uint32_t end = (uint32_t)(to - blockStart);
          uint8_t leaves = (uint8_t)((2u << ((end - 1) / LEAF)) - (1u << (begin / LEAF)));
          if (!matchesValue(value)) {
            leafMiss |= leaves;
            return;
          }
          leafMatch |= leaves;
          if (first == count) first = begin;
          else if (last != begin) adjacent = false;
          last = end;
        });
    if (first == count) first = last = 0;
    return {(uint8_t)(leafMatch & ~leafMiss), (uint8_t)(leafMatch & leafMiss), adjacent,
            (uint16_t)first, (uint16_t)last};
  }

  BlockPlan classifyBlock(const IntColReader& reader, int64_t blockNum) const {
    BlockPlan plan;
    NumBlockZone zone = reader.blockZone(blockNum);
    if (!intersects(zone.min, zone.max)) {
      return plan;
    }
    if (covers(zone.min, zone.max)) {
      plan.relation = BlockRelation::INSIDE;
      return plan;
    }

    plan.relation = BlockRelation::CROSSES;
    uint32_t count = (uint32_t)reader.valuesInBlock(blockNum);
    plan.checkEnd = (uint16_t)count;
    // A single-valued column's one-bit block is filled whole, so its leaves
    // are not worth settling.
    if (!isExactSet() && !reader.multiValued()) {
      const NumBlockInfo& info = reader.blockInfo(blockNum);
      if (info.residualComparable() && info.bits() == 1) {
        auto bounds = NumColumnFormat::residualBounds(info, envelope.lo, envelope.hi);
        if (bounds.lower > bounds.upper) return BlockPlan();
        plan.leafCrossing = (uint8_t)((1u << ((count + BlockPlan::LEAF_SIZE - 1)
                                              / BlockPlan::LEAF_SIZE)) - 1);
        plan.residualLower = bounds.lower;
        plan.residualWidth = bounds.upper - bounds.lower;
        plan.residualComparable = plan.oneBit = true;
        return plan;
      }
    }
    int64_t firstLeaf = blockNum * NumColumnFormat::LEAVES_PER_BLOCK;
    uint32_t leaves = (count + BlockPlan::LEAF_SIZE - 1) / BlockPlan::LEAF_SIZE;
    if (firstLeaf + leaves <= reader.numLeafZones()) {
      const auto& leafMeta = reader.leafMeta();
      for (uint32_t leaf = 0; leaf < leaves; leaf++) {
        NumBlockZone leafZone = leafMeta.leafZone(firstLeaf + leaf);
        if (!intersects(leafZone.min, leafZone.max)) continue;
        if (covers(leafZone.min, leafZone.max)) {
          plan.leafInside |= (uint8_t)(1u << leaf);
        } else {
          plan.leafCrossing |= (uint8_t)(1u << leaf);
        }
      }
    } else {
      plan.leafCrossing = (uint8_t)((1u << leaves) - 1);
    }

    // A FOR block takes the tests below as they are; what the other kinds
    // add to them is read out of line (classifyRuns, codecSlotBounds).
    if (plan.leafCrossing != 0) {
      if (reader.blockInfo(blockNum).kind() == NumBlockKind::RUNS) [[unlikely]] {
        // A RUNS block settles from its runs, one compare per run: the
        // leaves exactly, and when the matching runs are adjacent (a sorted
        // or clustered block) the whole block as one inside interval.
        RunsClass runs = classifyRuns(reader, blockNum, count);
        plan.leafInside = runs.leafInside;
        plan.leafCrossing = runs.leafCrossing;
        if (runs.adjacent) {
          plan.checkBegin = plan.insideBegin = runs.first;
          plan.checkEnd = plan.insideEnd = runs.last;
        } else {
          plan.runs = true;
        }
      } else if (auto bounds = reader.rankBounds(blockNum, envelope.lo, envelope.hi)) {
        plan.checkBegin = (uint16_t)bounds->checkBegin;
        plan.checkEnd = (uint16_t)bounds->checkEnd;
        // An exact set's envelope proves exclusion, not inclusion.
        if (!isExactSet()) {
          plan.insideBegin = (uint16_t)bounds->insideBegin;
          plan.insideEnd = (uint16_t)bounds->insideEnd;
        }
      }
    }

    // Leaves can settle a block its hull zone could not: an exact set whose
    // intervals each cover different leaves, or a range in a gap between
    // unsorted leaves.
    bool anyInside = false;
    bool anyOutside = false;
    bool anyCrossing = false;
    plan.forEachRun(count, [&](BlockRelation relation, uint32_t, uint32_t) {
      anyInside |= relation == BlockRelation::INSIDE;
      anyOutside |= relation == BlockRelation::OUTSIDE;
      anyCrossing |= relation == BlockRelation::CROSSES;
    });
    if (!anyCrossing && !anyInside) return BlockPlan();
    if (!anyCrossing && !anyOutside) {
      BlockPlan inside;
      inside.relation = BlockRelation::INSIDE;
      return inside;
    }

    if (!anyCrossing || isExactSet()) return plan;
    // Every slotComparable kind decodes nondecreasingly in its slot, so the
    // range maps to one slot interval. It says nothing about a patched kind's
    // exceptions, so those blocks are left to CrossingValues.
    const NumBlockInfo& info = reader.blockInfo(blockNum);
    NumColumnFormat::ResidualBounds bounds;
    if (info.residualComparable()) {
      bounds = NumColumnFormat::residualBounds(info, envelope.lo, envelope.hi);
      plan.oneBit = info.bits() == 1;
    } else if (info.kind() != NumBlockKind::FOR && info.slotComparable()
               && info.exceptions() == 0) [[unlikely]] {
      bounds = codecSlotBounds(reader, blockNum);
    } else {
      return plan;
    }
    // No slot falls in the range, so nothing in the block matches.
    if (bounds.lower > bounds.upper) {
      assert(!anyInside);
      return BlockPlan();
    }
    plan.residualLower = bounds.lower;
    plan.residualWidth = bounds.upper - bounds.lower;
    plan.residualComparable = true;
    return plan;
  }

  // The slot interval of the range in a DICT, ALP or patched block,
  // exceptions aside, which searches the block's payload.
  LUXIR_NOINLINE NumColumnFormat::ResidualBounds codecSlotBounds(
      const IntColReader& reader, int64_t blockNum) const {
    return *reader.slotBounds(blockNum, envelope.lo, envelope.hi);
  }

  // f(rank, bits, n) for the 64-value groups of ranks [rank, end) of one
  // oneBit block: bit i reports whether the value at rank + i matches.
  template <class F>
  static LUXIR_INLINE void forEachOneBitWord(const IntColReader& reader, const BlockPlan& plan,
                                             int64_t rank, int64_t end, F&& f) {
    assert(plan.oneBit && rank < end);
    int64_t block = rank / IntColReader::BLOCK_SIZE;
    int64_t start = block * (int64_t)IntColReader::BLOCK_SIZE;
    const char* payload = reader.valueColumn().blockPayload(block);
    uint64_t zeros = plan.residualLower == 0 ? ~0ULL : 0;
    uint64_t ones = plan.residualLower + plan.residualWidth >= 1 ? ~0ULL : 0;
    while (rank < end) {
      uint32_t inBlock = (uint32_t)(rank - start);
      uint32_t shift = inBlock & 63;
      uint32_t n = (uint32_t)std::min<int64_t>(end - rank, 64 - shift);
      // The last word can read past the packed values, within LinearPack's
      // TAIL_PAD; those bits are masked off.
      uint64_t word = loadUnaligned<uint64_t>(payload + (size_t)(inBlock >> 6) * 8);
      word = ((word & ones) | (~word & zeros)) >> shift;
      if (n < 64) word &= (1ULL << n) - 1;
      f(rank, word, n);
      rank += n;
    }
  }

  // The matches among ranks [rank, end) of one wholesale block.
  LUXIR_NOINLINE int64_t countWholesale(const IntColReader& reader, const BlockPlan& plan,
                                        int64_t rank, int64_t end) const {
    int64_t count = 0;
    if (plan.oneBit) {
      forEachOneBitWord(reader, plan, rank, end, [&](int64_t, uint64_t bits, uint32_t) LUXIR_INLINE {
        count += std::popcount(bits);
      });
    } else {
      reader.valueColumn().forEachRun(rank, end, [&](int64_t from, int64_t to, int64_t value) {
        if (matchesValue(value)) count += to - from;
      });
    }
    return count;
  }

  // The values of CROSSES runs, decoded one 128-value codec frame at a time
  // and kept until a request leaves the frame. A 64-value group never spans
  // frames, so consumers ask by group: mask() answers every requested value
  // at once, any() stops at the first match.
  class CrossingValues {
    // The decoders fill at most one frame, and frames start at multiples of
    // its size, so no 64-value group spans two.
    static constexpr uint32_t FRAME = NumColumnFormat::BULK_SIZE;
    static_assert(FRAME % 64 == 0);

    IntColReader& reader;
    int64_t residualStart = -1;
    int64_t rawStart = -1;
    int64_t bitsStart = -1;
    uint32_t residualCount = 0;
    uint32_t rawCount = 0;
    uint32_t bitsCount = 0;
    // Bit i: whether the value at bitsStart + i matches.
    uint64_t frameBits[FRAME / 64];
    uint32_t residuals[FRAME];
    int64_t raw[FRAME];
    // How block `current` decides: a frame of its slots at a time (`framed`),
    // or by its decoded values. After the buffers, which these would put
    // across vector boundaries.
    int64_t current = -1;
    bool framed = false;
    bool slotsMatch = false;  // else only exceptions can
    uint32_t slotLower = 0;
    uint32_t slotWidth = 0;
    // Bit s: whether slot s decodes to a member of a set.
    uint64_t slotSet[(1 << 8) / 64];

    // Once per frame, out of line: the group loops carry no codec dispatch.
    LUXIR_NOINLINE void decodeResiduals(int64_t rank) {
      residualStart = reader.decodeResidualSubBlock(rank, residuals,
                                                    residualCount);
    }

    LUXIR_NOINLINE void decodeRaw(int64_t rank) {
      rawStart = reader.decodeValueSubBlock(rank, raw, rawCount);
    }

    // Bit i: whether slotSet has slots[i], for 64 slots below 256.
    static LUXIR_INLINE uint64_t slotSetMask64(const uint32_t* slots, const uint64_t* slotSet) {
      uint64_t bits = 0;
#if defined(__AVX2__)
      // Each lane takes the set's word its slot's upper bits name, and shifts
      // the bit its lower five name into the sign.
      const __m256i set = _mm256_loadu_si256((const __m256i*)slotSet);
      const __m256i last = _mm256_set1_epi32(31);
      for (int g = 0; g < 8; g++) {
        __m256i slot = _mm256_loadu_si256((const __m256i*)(slots + 8 * g));
        __m256i word = _mm256_permutevar8x32_epi32(set, _mm256_srli_epi32(slot, 5));
        __m256i shift = _mm256_andnot_si256(slot, last);
        bits |= (uint64_t)(uint32_t)_mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_sllv_epi32(word, shift))) << (8 * g);
      }
#else
#pragma GCC novector
      for (uint32_t i = 0; i < 64; i++) bits |= (slotSet[slots[i] / 64] >> (slots[i] % 64) & 1) << i;
#endif
      return bits;
    }

    // Finds how a block of a single-valued column decides: with exceptions, by
    // the slots the range matches; under a set, where slots have few bits, by
    // testing every value one can stand for.
    void enterBlock(int64_t block, const NumericPredicateQuery& query) {
      assert(!reader.multiValued());
      current = block;
      const NumBlockInfo& info = reader.blockInfo(block);
      framed = info.slotComparable() && (!query.isExactSet() || info.bits() <= SLOT_SET_BITS);
      if (!framed) return;
      if (query.isExactSet()) {
        std::ranges::fill(slotSet, 0);
        reader.valueColumn().forEachSlotValue(block, [&](uint32_t slot, int64_t value) {
          slotSet[slot / 64] |= (uint64_t)query.matchesExact(value) << (slot % 64);
        });
        slotsMatch = std::ranges::any_of(slotSet, [](uint64_t bits) { return bits != 0; });
        return;
      }
      auto bounds = query.codecSlotBounds(reader, block);
      slotsMatch = bounds.lower <= bounds.upper;
      slotLower = bounds.lower;
      slotWidth = bounds.upper - bounds.lower;
    }

    // Tests the slots of rank's frame, then replaces the bits of its exceptions,
    // whose slots read 0, with what their values say.
    void decideFrame(int64_t rank, const NumericPredicateQuery& query) {
      bitsStart = rank / FRAME * FRAME;
      bitsCount = (uint32_t)std::min<int64_t>(FRAME, reader.numValues() - bitsStart);
      if (!slotsMatch) {
        std::ranges::fill(frameBits, 0);
      } else {
        // Zeros past the column's end, whose bits no request reads.
        uint32_t slots[FRAME];
        if (bitsCount < FRAME) std::ranges::fill(slots, 0);
        reader.decodeResidualSubBlock(rank, slots, bitsCount);
        for (uint32_t w = 0; w < FRAME / 64; w++) {
          frameBits[w] = query.isExactSet() ? slotSetMask64(slots + w * 64, slotSet)
              : residualMask64(slots + w * 64, slotLower, slotWidth);
        }
      }
      reader.forEachException(bitsStart, bitsCount, [&](int64_t at, int64_t value) {
        uint32_t i = (uint32_t)(at - bitsStart);
        uint64_t& word = frameBits[i / 64];
        word = (word & ~(1ULL << (i % 64))) | (uint64_t)query.matchesValue(value) << (i % 64);
      });
    }

    // Bits [rank, rank + n) of the decided frame.
    LUXIR_INLINE uint64_t bitsAt(int64_t rank, uint32_t n) const {
      assert(rank + n <= bitsStart + (int64_t)bitsCount);
      uint32_t i = (uint32_t)(rank - bitsStart);
      return frameBits[i / 64] >> (i % 64) & (~0ULL >> (64 - n));
    }

    // mask() where the slots do not decide alone, past a decided frame.
    LUXIR_NOINLINE uint64_t otherMask(int64_t rank, uint32_t n, const NumericPredicateQuery& query) {
      int64_t block = rank / IntColReader::BLOCK_SIZE;
      if (block != current) enterBlock(block, query);
      if (framed) {
        decideFrame(rank, query);
        return bitsAt(rank, n);
      }
      const int64_t* values = rawAt(rank);
      assert(rank + n <= rawStart + (int64_t)rawCount);
      uint64_t bits = 0;
      if (query.isExactSet()) {
#pragma GCC novector
        for (uint32_t i = 0; i < n; i++) bits |= (uint64_t)query.matchesExact(values[i]) << i;
      } else {
#pragma GCC novector
        for (uint32_t i = 0; i < n; i++) bits |= (uint64_t)query.inEnvelope(values[i]) << i;
      }
      return bits;
    }

    // Whether test takes any of n values, stopping at the first group of 4 that
    // has one. A branch per value mispredicts where documents hold a few.
    template <typename Value, typename Test>
    static LUXIR_INLINE bool anyOfFew(const Value* values, int64_t n, Test&& test) {
      while (true) {
        int64_t few = std::min<int64_t>(n, 4);
        bool found = false;
#pragma GCC novector
        for (int64_t i = 0; i < few; i++) found |= test(values[i]);
        if (few == n) return found;
        if (found) return true;
        values += few;
        n -= few;
      }
    }

    // any() for decoded values under a set, whose calls stay out of its loop.
    static LUXIR_NOINLINE bool anyMember(const int64_t* values, int64_t n,
                                         const NumericPredicateQuery& query) {
      for (int64_t i = 0; i < n; i++) {
        if (query.matchesExact(values[i])) return true;
      }
      return false;
    }

    // mask() for a RUNS block: each matching run sets its bits at once.
    LUXIR_NOINLINE uint64_t runMask(int64_t rank, uint32_t n,
                                    const NumericPredicateQuery& query) const {
      uint64_t bits = 0;
      reader.valueColumn().forEachRun(rank, rank + n,
          [&](int64_t from, int64_t to, int64_t value) {
            if (!query.matchesValue(value)) return;
            uint32_t width = (uint32_t)(to - from);
            uint64_t ones = width == 64 ? ~0ULL : (1ULL << width) - 1;
            bits |= ones << (from - rank);
          });
      return bits;
    }

    // any() for a RUNS block.
    LUXIR_NOINLINE bool anyRun(int64_t rank, int64_t end,
                               const NumericPredicateQuery& query) const {
      bool found = false;
      reader.valueColumn().forEachRun(rank, end, [&](int64_t, int64_t, int64_t value) {
        found = found || query.matchesValue(value);
      });
      return found;
    }

    LUXIR_INLINE const uint32_t* residualsAt(int64_t rank) {
      if ((uint64_t)(rank - residualStart) >= residualCount) decodeResiduals(rank);
      return residuals + (rank - residualStart);
    }

    LUXIR_INLINE const int64_t* rawAt(int64_t rank) {
      if ((uint64_t)(rank - rawStart) >= rawCount) decodeRaw(rank);
      return raw + (rank - rawStart);
    }

    // Bit i: values[i] - lower <= width in unsigned 32-bit arithmetic, for
    // 64 decoded residuals.
    static LUXIR_INLINE uint64_t residualMask64(const uint32_t* values,
                                                uint32_t lower, uint32_t width) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
      const __m512i base = _mm512_set1_epi32((int)lower);
      const __m512i span = _mm512_set1_epi32((int)width);
      auto group = [&](int g) LUXIR_INLINE {
        __m512i v = _mm512_loadu_si512((const void*)(values + 16 * g));
        return _mm512_cmple_epu32_mask(_mm512_sub_epi32(v, base), span);
      };
      __mmask32 low = _mm512_kunpackw(group(1), group(0));
      __mmask32 high = _mm512_kunpackw(group(3), group(2));
      return (uint64_t)_mm512_kunpackd(high, low);
#elif defined(__AVX2__)
      // Biasing both sides by 2^31 turns the unsigned test into a signed one:
      // v - (lower ^ 2^31) equals (v - lower) ^ 2^31.
      const __m256i base = _mm256_set1_epi32((int)(lower ^ 0x80000000u));
      const __m256i span = _mm256_set1_epi32((int)(width ^ 0x80000000u));
      uint64_t outside = 0;
      for (int g = 0; g < 8; g++) {
        __m256i v = _mm256_sub_epi32(
            _mm256_loadu_si256((const __m256i*)(values + 8 * g)), base);
        outside |= (uint64_t)(uint32_t)_mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_cmpgt_epi32(v, span))) << (8 * g);
      }
      return ~outside;
#elif defined(__SSE2__)
      // The AVX2 bias, four lanes at a time.
      const __m128i base = _mm_set1_epi32((int)(lower ^ 0x80000000u));
      const __m128i span = _mm_set1_epi32((int)(width ^ 0x80000000u));
      uint64_t outside = 0;
      for (int g = 0; g < 16; g++) {
        __m128i v = _mm_sub_epi32(
            _mm_loadu_si128((const __m128i*)(values + 4 * g)), base);
        outside |= (uint64_t)(uint32_t)_mm_movemask_ps(
            _mm_castsi128_ps(_mm_cmpgt_epi32(v, span))) << (4 * g);
      }
      return ~outside;
#else
      uint64_t bits = 0;
      for (uint32_t i = 0; i < 64; i++) {
        bits |= (uint64_t)((uint32_t)(values[i] - lower) <= width) << i;
      }
      return bits;
#endif
    }

  public:
    static constexpr uint32_t SLOT_SET_BITS = 8;

    explicit CrossingValues(IntColReader& reader) : reader(reader) {}

    // The length of the chunk at rank: to end, but within rank's 64-value
    // group.
    static uint32_t groupChunk(int64_t rank, int64_t end) {
      return (uint32_t)std::min<int64_t>(end - rank, 64 - (rank & 63));
    }

    // Bit i reports whether the value at rank + i matches, for the
    // 1 <= n <= 64 values of one CROSSES run in one 64-value group. A whole
    // group compares its 64 lanes at once; a shorter chunk compares only its
    // own values, so no lane the decoder did not write is read. Short chunks
    // occur only at run and window edges and raw values take matchesValue one
    // at a time, so both loops stay scalar: vectorized, they outweighed the
    // 64-lane kernel in the fill loops' code.
    LUXIR_INLINE uint64_t mask(int64_t rank, uint32_t n, const BlockPlan& plan,
                               const NumericPredicateQuery& query) {
      assert(n >= 1 && (uint32_t)(rank & 63) + n <= 64);
      uint64_t bits = 0;
      if (plan.residualComparable) {
        const uint32_t* values = residualsAt(rank);
        assert(rank + n <= residualStart + (int64_t)residualCount);
        if (n == 64) [[likely]] {
          return residualMask64(values, plan.residualLower, plan.residualWidth);
        }
#pragma GCC novector
        for (uint32_t i = 0; i < n; i++) {
          bits |= (uint64_t)((uint32_t)(values[i] - plan.residualLower)
                             <= plan.residualWidth) << i;
        }
        return bits;
      }
      // Only blocks whose slots do not decide alone reach here, so these
      // tests stay off the slot compare path.
      if ((uint64_t)(rank - bitsStart) < bitsCount) return bitsAt(rank, n);
      if (plan.runs) [[unlikely]] return runMask(rank, n, query);
      return otherMask(rank, n, query);
    }

    // Whether any value at ranks [rank, end) of one CROSSES run matches, for
    // multivalued columns, which decode blocks with exceptions. Scalar like
    // mask()'s short chunks: documents hold few values, and vectorized, the
    // scans' peeling and cleanup doubled the multivalued fills.
    bool any(int64_t rank, int64_t end, const BlockPlan& plan,
             const NumericPredicateQuery& query) {
      assert(rank < end);
      while (true) {
        int64_t frameEnd;
        bool found;
        if (plan.residualComparable) {
          const uint32_t* values = residualsAt(rank);
          frameEnd = std::min<int64_t>(end, residualStart + (int64_t)residualCount);
          found = anyOfFew(values, frameEnd - rank, [&](uint32_t value) LUXIR_INLINE {
            return (uint32_t)(value - plan.residualLower) <= plan.residualWidth;
          });
        } else {
          if (plan.runs) [[unlikely]] return anyRun(rank, end, query);
          const int64_t* values = rawAt(rank);
          frameEnd = std::min<int64_t>(end, rawStart + (int64_t)rawCount);
          found = query.isExactSet() ? anyMember(values, frameEnd - rank, query)
              : anyOfFew(values, frameEnd - rank, [&](int64_t value) LUXIR_INLINE {
                  return query.inEnvelope(value);
                });
        }
        if (frameEnd == end) return found;
        if (found) return true;
        rank = frameEnd;
      }
    }
  };

  // Whether any value at ranks [start, end) matches.
  static bool anyValueMatches(std::span<const BlockPlan> plans,
                              CrossingValues& crossing,
                              const NumericPredicateQuery& query,
                              int64_t start, int64_t end) {
    int64_t rank = start;
    while (rank < end) {
      int64_t blockStart = rank / IntColReader::BLOCK_SIZE
          * (int64_t)IntColReader::BLOCK_SIZE;
      const BlockPlan& plan =
          plans[(size_t)(blockStart / IntColReader::BLOCK_SIZE)];
      BlockPlan::Run run = plan.runAt((uint32_t)(rank - blockStart));
      int64_t runEnd = std::min<int64_t>(end, blockStart + run.end);
      if (run.relation == BlockRelation::INSIDE) return true;
      bool found = run.relation == BlockRelation::CROSSES && crossing.any(rank, runEnd, plan, query);
      if (runEnd == end) return found;
      if (found) return true;
      rank = runEnd;
    }
    return false;
  }

  class ZoneMapScorer final : public Query::ConstantScorer {
  public:
    // Pull iteration refines one window of documents at a time.
    static constexpr int32_t ITER_WINDOW_SIZE = 4096;

  private:
    static constexpr int32_t ITER_WINDOW_WORDS = ITER_WINDOW_SIZE / 64;

    IntColReader& reader;
    BlockPlans& blockPlans;
    std::span<const BlockPlan> plans;
    // Sparse docsWithField only. docs sits on the first document with a
    // value at or after docsTarget. Single-valued fills place masks of ranks
    // through cursor; multivalued ones step walk from rank to rank.
    screaming::BitSet::Iterator* docs = nullptr;
    screaming::BitSet::Iterator* walk = nullptr;
    screaming::BitSet::RankCursor* cursor = nullptr;
    int32_t docsTarget = -1;
    CrossingValues crossing;
    std::span<uint64_t> iterBits;
    const NumericPredicateQuery& query;
    int32_t maxDoc;
    int32_t docid = -1;
    int32_t iterWindowStart = 0;
    int32_t iterWindowEnd = 0;
    const int32_t initialMaxDoc;
    bool eager;

    static void setBit(std::span<uint64_t> words, int32_t windowStart,
                       int32_t doc) {
      int32_t index = doc - windowStart;
      words[(size_t)(index >> 6)] |= 1ULL << (index & 63);
    }

    // ORs bits [0, n) into words from window offset index on. Only a chunk
    // that crosses into the next word stores there, which also keeps both
    // shifts below 64.
    static void orBits(std::span<uint64_t> words, int32_t index,
                       uint64_t bits, uint32_t n) {
      uint32_t shift = (uint32_t)index & 63;
      size_t word = (size_t)(index >> 6);
      words[word] |= bits << shift;
      if (shift + n > 64) words[word + 1] |= bits >> (64 - shift);
    }

    static void setRun(std::span<uint64_t> words, int32_t windowStart,
                       int32_t start, int32_t end) {
      if (start >= end) return;
      int32_t first = start - windowStart;
      int32_t last = end - windowStart;
      int32_t firstWord = first >> 6;
      int32_t lastWord = (last - 1) >> 6;
      uint64_t firstMask = ~0ULL << (first & 63);
      uint64_t lastMask = ((last & 63) == 0)
          ? ~0ULL : ((1ULL << (last & 63)) - 1ULL);
      if (firstWord == lastWord) {
        words[(size_t)firstWord] |= firstMask & lastMask;
        return;
      }
      words[(size_t)firstWord] |= firstMask;
      for (int32_t w = firstWord + 1; w < lastWord; w++) {
        words[(size_t)w] = ~0ULL;
      }
      words[(size_t)lastWord] |= lastMask;
    }

    // The first document with a value at or after target, and its rank; past
    // the last one, {END, docsWithField}. Sparse: from the docs cursor, which
    // a target below docsTarget rewinds.
    template <bool SPARSE>
    LUXIR_INLINE std::pair<int32_t, int32_t> firstDocRank(int32_t target) {
      if constexpr (SPARSE) {
        if (target < docsTarget) docs->reset();
        docsTarget = target;
        int32_t doc = target > docs->val() ? docs->advance(target) : docs->val();
        if (doc != screaming::BitSet::END) return {doc, docs->rank()};
      } else if (target < reader.docsWithField()) {
        return {target, target};
      }
      return {PostingsReader::END, reader.docsWithField()};
    }

    // Position walk on doc, a document with a value.
    void walkTo(int32_t doc) {
      if (doc < walk->val()) walk->reset();
      if (doc > walk->val()) walk->advance(doc);
    }

    // Out of line: GCC otherwise inlines next()'s bucket scans into the
    // sparse crossing loop, quadrupling fillSingle<true>.
    LUXIR_NOINLINE int32_t stepWalk() { return walk->next(); }

    // The document of rank, the rank after the one a fill just visited.
    template <bool SPARSE>
    LUXIR_INLINE int32_t nextDoc(int32_t rank) {
      if constexpr (SPARSE) {
        return stepWalk();
      } else {
        return rank;
      }
    }

    // Dense CROSSES ranks [rank, end), where doc == rank: one mask per
    // 64-value group, ORed in at the group's window offset.
    LUXIR_INLINE void fillCrossing(std::span<uint64_t> words, int32_t min,
                                   int32_t rank, int32_t end, const BlockPlan& plan) {
      while (rank < end) {
        uint32_t n = CrossingValues::groupChunk(rank, end);
#ifndef NDEBUG
        if (verificationObserver != nullptr) {
          for (int32_t doc = rank; doc < rank + (int32_t)n; doc++) {
            verificationObserver(query, doc);
          }
        }
#endif
        orBits(words, rank - min, crossing.mask(rank, n, plan, query), n);
        rank += (int32_t)n;
      }
    }

    // Dense ranks [rank, end) of one wholesale block: its packed words or its
    // matching runs, past any refinement into leaves.
    LUXIR_NOINLINE void fillWholesale(std::span<uint64_t> words, int32_t min,
                                      int32_t rank, int32_t end, const BlockPlan& plan) {
#ifndef NDEBUG
      if (verificationObserver != nullptr) {
        for (int32_t doc = rank; doc < end; doc++) verificationObserver(query, doc);
      }
#endif
      if (plan.oneBit) {
        forEachOneBitWord(reader, plan, rank, end,
            [&](int64_t at, uint64_t bits, uint32_t n) LUXIR_INLINE {
              orBits(words, (int32_t)at - min, bits, n);
            });
      } else {
        reader.valueColumn().forEachRun(rank, end, [&](int64_t from, int64_t to, int64_t value) {
          if (query.matchesValue(value)) setRun(words, min, (int32_t)from, (int32_t)to);
        });
      }
    }

    // Dense ranks are documents: bound each run by the window once, then set
    // INSIDE runs whole and OR CROSSES runs in a mask per 64-value group. Pin
    // the start alignment: zone fills dominate column-only range filters, and
    // a 16-byte shift from unrelated edits cost frange2 r01_old10 TOP_10
    // 11-18% more cycles at identical instruction counts (hugin, 2026-10-29).
    [[gnu::aligned(64)]] LUXIR_NOINLINE void fillDense(std::span<uint64_t> words, int32_t min,
                                                       int32_t max, int32_t rank) {
      int32_t stop = (int32_t)std::min<int64_t>(max, reader.numValues());
      while (rank < stop) {
        int64_t blockNum = rank / IntColReader::BLOCK_SIZE;
        int64_t blockStart = blockNum * (int64_t)IntColReader::BLOCK_SIZE;
        const BlockPlan& plan = plans[(size_t)blockNum];
        if (plan.wholesale()) {
          int32_t end = (int32_t)std::min<int64_t>(blockStart + IntColReader::BLOCK_SIZE, stop);
          fillWholesale(words, min, rank, end, plan);
          rank = end;
          continue;
        }
        BlockPlan::Run run = plan.runAt((uint32_t)(rank - blockStart));
        int32_t end = (int32_t)std::min<int64_t>(blockStart + run.end, stop);
        if (run.relation == BlockRelation::INSIDE) setRun(words, min, rank, end);
        else if (run.relation == BlockRelation::CROSSES) fillCrossing(words, min, rank, end, plan);
        rank = end;
      }
    }

    // Sparse ranks map to documents through docsWithField: each group of up to
    // 64 ranks yields a mask, which cursor moves to the documents' bits.
    // doc, below max, is the document of rank; blocks from stop on may have no
    // plan.
    LUXIR_NOINLINE void fillSparse(std::span<uint64_t> words, int32_t min, int32_t max,
                                   int32_t doc, int32_t rank, int32_t stop) {
      cursor->seek(doc);
      bool aligned = (min & 63) == 0;
      auto set = [&](int32_t start, uint64_t found) LUXIR_INLINE {
        // A pull consumer's window starts at a candidate, so off alignment
        // too, no branch depends on found. Bits below min or past the last
        // word are clear.
        int32_t index = start - min;
        if (index < 0) {
          words[0] |= found >> -index;
          return;
        }
        size_t word = (size_t)(index >> 6);
        uint32_t shift = (uint32_t)index & 63;
        words[word] |= found << shift;
        if (!aligned && word + 1 < words.size()) words[word + 1] |= found >> (64 - shift);
      };
      // Whether the window has room past these ranks.
      auto place = [&](uint64_t bits, uint32_t n) LUXIR_INLINE {
        return cursor->place(bits, n, max, set);
      };
      auto placeRun = [&](bool matches, int64_t n) {
        if (!matches) return cursor->skip(n, max);
        bool room = true;
        for (; n > 0 && room; n -= 64) {
          room = place(~0ULL, (uint32_t)std::min<int64_t>(n, 64));
        }
        return room;
      };
      while (rank < stop) {
        int64_t blockNum = rank / IntColReader::BLOCK_SIZE;
        int64_t blockStart = blockNum * (int64_t)IntColReader::BLOCK_SIZE;
        const BlockPlan& plan = plans[(size_t)blockNum];
        BlockPlan::Run run = plan.runAt((uint32_t)(rank - blockStart));
        int64_t end = std::min<int64_t>(stop, blockStart + run.end);
        bool room = true;
        if (run.relation == BlockRelation::OUTSIDE) {
          room = placeRun(false, end - rank);
        } else if (run.relation == BlockRelation::INSIDE) {
          room = placeRun(true, end - rank);
        } else {
#ifndef NDEBUG
          if (verificationObserver != nullptr) {
            for (int64_t r = rank; r < end; r++) {
              int32_t tested = reader.docsReader().bitset()->select((int32_t)r);
              if (tested >= max) break;
              verificationObserver(query, tested);
            }
          }
#endif
          if (plan.oneBit) {
            forEachOneBitWord(reader, plan, rank, end,
                [&](int64_t, uint64_t bits, uint32_t n) LUXIR_INLINE {
                  room = room && place(bits, n);
                });
          } else if (plan.runs) {
            reader.valueColumn().forEachRun(rank, end, [&](int64_t from, int64_t to, int64_t value) {
              room = room && placeRun(query.matchesValue(value), to - from);
            });
          } else {
            for (int64_t r = rank; r < end && room;) {
              uint32_t n = CrossingValues::groupChunk(r, end);
              room = place(crossing.mask(r, n, plan, query), n);
              r += n;
            }
          }
        }
        if (!room) return;
        rank = (int32_t)end;
      }
    }

    template <bool SPARSE>
    LUXIR_NOINLINE void fillMulti(std::span<uint64_t> words, int32_t min,
                                  int32_t max, int32_t doc, int32_t docRank) {
      while (doc < max && docRank < reader.docsWithField()) {
        auto [start, end] = reader.getStartEndValueRank(docRank);
#ifndef NDEBUG
        if (verificationObserver != nullptr) verificationObserver(query, doc);
#endif
        if (start < end
            && anyValueMatches(plans, crossing, query, start, end)) {
          setBit(words, min, doc);
        }
        docRank++;
        if (docRank >= reader.docsWithField()) break;
        doc = nextDoc<SPARSE>(docRank);
      }
    }

    // Once per eager scorer. Out of line so both fill instantiations share one
    // call to all(): a call in each made GCC outline all() at every site,
    // which moved Supplier::exactCount's count loop across a line boundary
    // (range_col COUNT +6% at equal instructions, hugin, 2026-11-01).
    LUXIR_NOINLINE void classifyAllPlans() { plans = blockPlans.all(); }

    template <bool SPARSE>
    LUXIR_INLINE void fillWindow(std::span<uint64_t> words, int32_t min, int32_t max) {
      auto [doc, rank] = firstDocRank<SPARSE>(min);
      if (doc >= max) return;
      int32_t stop = reader.docsWithField();
      if (eager) {
        if (plans.empty()) classifyAllPlans();
      } else {
        stop = firstDocRank<SPARSE>(max).second;
        int64_t begin = rank;
        int64_t end = stop;
        if (reader.multiValued()) {
          begin = reader.getStartValueRank(rank);
          end = reader.getStartValueRank(stop);
        }
        if (begin == end) return;
        plans = blockPlans.forValues(begin, end);
      }
      if (reader.multiValued()) {
        if constexpr (SPARSE) walkTo(doc);
        fillMulti<SPARSE>(words, min, max, doc, rank);
      } else if constexpr (SPARSE) {
        fillSparse(words, min, max, doc, rank, stop);
      } else {
        fillDense(words, min, max, rank);
      }
    }

    // Out of line, so fillWindowBits' dense entry carries no sparse code: an
    // entry shared at run time cost short dense fills 20% more cycles at
    // equal instructions, in branch mispredictions (frange_ts_old50 COUNT,
    // hugin, 2026-10-31).
    LUXIR_NOINLINE void fillSparseWindow(std::span<uint64_t> words, int32_t min,
                                         int32_t max) {
      fillWindow<true>(words, min, max);
    }

    int32_t findInIterationWindow(int32_t target) const {
      if (target < iterWindowStart || target >= iterWindowEnd) {
        return PostingsReader::END;
      }
      int32_t index = target - iterWindowStart;
      int32_t word = index >> 6;
      uint64_t bits = iterBits[(size_t)word] & (~0ULL << (index & 63));
      if (bits == 0) {
        int32_t words = (iterWindowEnd - iterWindowStart + 63) >> 6;
        word = screaming::nextNonzeroWord(iterBits.data(), word + 1, words);
        if (word == words) return PostingsReader::END;
        bits = iterBits[(size_t)word];
      }
      int32_t found = iterWindowStart + (word << 6) + (int32_t)std::countr_zero(bits);
      return found < iterWindowEnd ? found : PostingsReader::END;
    }

    int32_t seek(int32_t target) {
      int32_t found = findInIterationWindow(target);
      if (found != PostingsReader::END) return docid = found;
      while (target < maxDoc) {
        iterWindowStart = target;
        iterWindowEnd = (int32_t)std::min<int64_t>(maxDoc,
            (int64_t)target + ITER_WINDOW_SIZE);
        std::fill(iterBits.begin(), iterBits.end(), 0);
        fillWindowBits(iterBits, iterWindowStart, iterWindowEnd);
        found = findInIterationWindow(target);
        if (found != PostingsReader::END) return docid = found;
        target = iterWindowEnd;
      }
      return docid = PostingsReader::END;
    }

  public:
    [[gnu::cold]] void reset() override {
      docid = -1;
      maxDoc = initialMaxDoc;
      iterWindowStart = iterWindowEnd = 0;
      if (docs != nullptr) {
        docs->reset();
        if (walk != nullptr) walk->reset();
      }
      docsTarget = -1;
    }

    ZoneMapScorer(MemPool& pool, IntColReader& reader,
                  BlockPlans& blockPlans,
                  const NumericPredicateQuery& query,
                  int32_t maxDoc, float constantScore, bool eager)
      : Query::ConstantScorer(constantScore), reader(reader), blockPlans(blockPlans),
          crossing(reader),
          iterBits(pool.make_arr<uint64_t>(ITER_WINDOW_WORDS), ITER_WINDOW_WORDS),
          query(query), maxDoc(maxDoc), initialMaxDoc(maxDoc), eager(eager) {
      if (const auto* bits = reader.docsReader().bitset()) {
        docs = pool.make<screaming::BitSet::Iterator>(*bits);
        if (reader.multiValued()) walk = pool.make<screaming::BitSet::Iterator>(*bits);
        else cursor = pool.make<screaming::BitSet::RankCursor>(*bits);
      }
      std::fill(iterBits.begin(), iterBits.end(), 0);
    }

    void fillScoredWindowBits(std::span<uint64_t> words,
                              int32_t start, int32_t end) override {
      fillWindowBits(words, start, end);
    }

    void fillWindowBits(std::span<uint64_t> words, int32_t min,
                        int32_t max) override {
      skipCount(SkipStats::countBulkFillCalls);
      assert(min >= 0 && min <= max && max <= maxDoc);
      if (min == max) return;
      if (docs == nullptr) fillWindow<false>(words, min, max);
      else fillSparseWindow(words, min, max);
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

    int32_t advanceWindow(int32_t min, int32_t max) override {
      if (min >= max) return max;
      // The cached window still holds the decided docs before the last answer.
      min = std::max(min, docid);
      if (min >= max) return min;
      if (min >= maxDoc) return docid = PostingsReader::END;
      int32_t limit = std::min(max, maxDoc);
      int32_t found = findInIterationWindow(min);
      if (found < limit) return docid = found;
      // The cached window is complete from its start; continue after it
      // only when it covers min. Fill no further than the caller's bound,
      // clearing just the words that bound uses: point probes stay O(1).
      int32_t target = min >= iterWindowStart && min < iterWindowEnd
          ? iterWindowEnd : min;
      while (target < limit) {
        iterWindowStart = target;
        iterWindowEnd = (int32_t)std::min<int64_t>(limit,
            (int64_t)target + ITER_WINDOW_SIZE);
        std::fill_n(iterBits.begin(),
                    (iterWindowEnd - iterWindowStart + 63) >> 6, 0);
        fillWindowBits(iterBits, iterWindowStart, iterWindowEnd);
        found = findInIterationWindow(target);
        if (found < limit) return docid = found;
        target = iterWindowEnd;
      }
      return docid = limit == maxDoc ? PostingsReader::END : max;
    }

  protected:
    // The current iteration window is behind docid, so emptying the doc
    // range is enough; no per-call test on the seek path.
    void exhaust() override {
      maxDoc = 0;
      iterWindowStart = 0;
      iterWindowEnd = 0;
    }
  };

  // The ordinary DOCS cursor supplies both lazy iteration and block/word
  // window fills. Numeric predicates contribute a constant score, never BM25.
  class PostingsScorer final : public Query::ConstantScorer {
    DocsOnlyEnum docs;
    bool exhausted = false;

    void exhaust() override { exhausted = true; }

  public:
    PostingsScorer(const TermsEnum::PostingsState& state, float score)
      : Query::ConstantScorer(score), docs(state) {}
    void reset() override { docs.reset(); exhausted = false; }
    int32_t next() override { return exhausted ? PostingsReader::END : docs.next(); }
    int32_t advance(int32_t target) override {
      return exhausted ? PostingsReader::END : docs.advance(target);
    }
    int32_t docId() override { return exhausted ? PostingsReader::END : docs.docId(); }
    void fillWindowBits(std::span<uint64_t> words, int32_t min, int32_t max) override {
      if (!exhausted && min < max) docs.intoBitSet(words, min, max);
    }
    void fillScoredWindowBits(std::span<uint64_t> words, int32_t min, int32_t max) override {
      fillWindowBits(words, min, max);
    }
  };

  using PointsArrayScorer = PointsMaterialize::PointsArrayScorer;
  using PointsBitScorer = PointsMaterialize::PointsBitScorer;
  using PointsArrayBulkScorer = PointsMaterialize::PointsArrayBulkScorer;
  using PointsBitBulkScorer = PointsMaterialize::PointsBitBulkScorer;
  class Weight final : public Query::Weight {
    NumericPredicateQuery& query;
    IndexReader::FieldSegments segInfos;
    float constantScore;
    // Cached images only: the view and the segments its suppliers may build on.
    // The first supplier binds all of their parts in one shared round.
    IndexReader* cachedView = nullptr;
    Context::ConsumerSegments cachedConsumers;
    OnceFlag cachedPartsBound;

    // Crossing values cost about 2x a dense scan. Require at least
    // half the values to be structurally prunable before using zone maps.
    // Measured with gcc-release on 2026-07-10 on a hybrid-core laptop, the
    // least representative hardware described by the tuning caveat.
    static constexpr int64_t ZONE_MAP_MIN_PRUNABLE_FRACTION_DENOMINATOR = 2;

    struct ColumnCosts {
      bool useZones;
      bool hasOutside;
      int32_t possibleDocs;
      int32_t insideDocs;
      // Zone production over the whole column: `checks` counts the values
      // tested in unprunable blocks and `docVisits` the documents whose
      // value ranges a multivalued column combines; `inside` is already in
      // points, the emission of the inside runs (whole mask words for dense
      // single-valued columns, values otherwise).
      double checks;
      double inside;
      double docVisits;
      // A flag column's blocks are filled whole (BlockPlan::wholesale).
      bool flags;
    };
    // Column prices in point emissions (see Query::Demand). Block classification was
    // measured by forcing each arm under a 35-candidate pull lead (5M docs,
    // one segment, 2026-10-28). The rest are fitted on that board's
    // forced-arm oracle: a scan tests a value in about 5 ns; zone checks and
    // inside words are priced per unit of the column summary, which a dense
    // lead's refills can reach about twice.
    static constexpr double CLASSIFY_POINTS = 25;       // classify one column block
    static constexpr double CHECK_POINTS = 4;           // test one value of an unprunable block
    static constexpr double INSIDE_WORD_POINTS = 3;     // emit one dense inside mask word
    static constexpr double INSIDE_VALUE_POINTS = 1;    // emit one inside value's document
    static constexpr double DOC_VISIT_POINTS = CHECK_POINTS;  // combine one document's values
    static constexpr double FLAG_WORD_POINTS = CHECK_POINTS;  // fill 64 values of a flag column
    static constexpr double FLAG_PULL_POINTS = 8;       // advance a flag column to one candidate
    // A window conjunction first advances each clause into the window, which
    // fills it once more. Charged where the consumer may take candidates
    // instead: verifying and filling break even at a lead of about 0.9%
    // (1M docs, one segment, 2026-12-25).
    static constexpr double FLAG_PROBE_POINTS = 448;
    // Test one value in a scan's windows, against checking a sibling filter's
    // documents: those of a Boolean of filters break even where the sibling
    // has 1-3% of the documents, and above 32 bits a value near 9% (1M docs,
    // one segment, 2026-12-25). This switches at about 9%.
    static constexpr double SCAN_FILL_POINTS = 1.75;
    static constexpr double POINT_INSTRUCTIONS = 10;    // MembershipWork's unit

    // Beyond the second fill itself, whose price a sparse column's documents
    // set: break even at a lead of about 1.6% with one value in ten missing.
    static constexpr double SPARSE_FLAG_PROBE_POINTS = 192;
    // Move a sparse flag's bits to one word of documents, or to one document
    // where few have a value.
    static constexpr double FLAG_PLACE_WORD_POINTS = 9;
    static constexpr double FLAG_PLACE_VALUE_POINTS = 3;

    // Whether a single-valued column holds just two adjacent values, as
    // booleans do. Its blocks are then constant, one-bit or runs, none of
    // which is tested a value at a time.
    static bool flagColumn(const IntColReader& reader) {
      const auto& leaves = reader.leafMeta();
      return !reader.multiValued() && leaves.numLeafZones() > 0
          && (uint64_t)leaves.leafZone(leaves.leafByMaxDescending(0)).max
              - (uint64_t)leaves.leafZone(leaves.leafByMinAscending(0)).min == 1;
    }

    // `indexed`: an index that beats a flag column's fills can produce the
    // range, so the column competes at the price of testing its values.
    ColumnCosts priceColumn(
        const IntColReader& reader, NumColumnFormat::LeafMeta::RangeSummary summary,
        bool indexed) const {
      bool flags = !indexed && !query.isExactSet() && flagColumn(reader);
      int64_t prunable = summary.outside + summary.insideLower;
      int64_t denominator = ZONE_MAP_MIN_PRUNABLE_FRACTION_DENOMINATOR;
      bool single = !reader.multiValued();
      // Only dense single-valued INSIDE runs can emit whole mask words.
      // Sparse columns map each rank to a doc; multivalued producers also
      // visit documents whose values are entirely outside the predicate.
      double insideWords = single && reader.docsReader().allRows()
          ? (double)((summary.insideLower + 63) / 64) : -1;
      double emission = insideWords >= 0 ? INSIDE_WORD_POINTS * insideWords
          : INSIDE_VALUE_POINTS * (double)summary.insideLower;
      if (flags && insideWords >= 0) {
        emission += FLAG_WORD_POINTS * (double)(reader.numValues() - prunable) / 64;
      } else if (flags) {
        // The bits spread over every word of the documents, whatever matches.
        const auto* docs = reader.docsReader().bitset();
        double words = docs == nullptr ? 0
            : docs->nBuckets * (double)screaming::BitSet::Bits::fixedNumWords;
        emission = std::min(FLAG_PLACE_WORD_POINTS * words,
                            FLAG_PLACE_VALUE_POINTS * (double)reader.docsWithField());
      }
      return {
        flags || prunable >= reader.numValues() / denominator
            + (reader.numValues() % denominator != 0),
        summary.outside != 0,
        reader.docsWithField() - (single ? (int32_t)summary.outside : 0),
        single ? (int32_t)summary.insideLower : 0,
        flags ? 0.0 : (double)(reader.numValues() - prunable),
        emission,
        single ? 0.0 : (double)reader.docsWithField(),
        flags,
      };
    }

    static double zonePrice(const IntColReader& reader, const ColumnCosts& costs,
                            double reach = 1, double classified = 1) {
      return CLASSIFY_POINTS * (double)reader.numBlocks() * classified
          + reach * (CHECK_POINTS * costs.checks + costs.inside
              + DOC_VISIT_POINTS * costs.docVisits);
    }

    static size_t fillPointRanges(
        PointsReader& points, const NumericPredicateQuery& query,
        std::span<PointsReader::OrdinalRange> output) {
      MemPool scratchPool;
      auto residuals = scratchPool.make_span<uint32_t>(
          points.maxPointsPerLeaf());
      auto values = scratchPool.make_span<int64_t>(
          points.maxPointsPerLeaf());
      return points.ordinalRanges(
          query.intervals(), output, residuals, values);
    }

    static uint64_t pointCount(
        std::span<const PointsReader::OrdinalRange> ranges) {
      uint64_t count = 0;
      for (const auto& range : ranges) count += range.end - range.begin;
      return count;
    }

    static constexpr double SCAN_POINTS = PointsMaterialize::SCAN_POINTS;
    struct PostingMatches {
      std::span<const TermsEnum::PostingsState> states;
      NumericIndexPrice::PostingsWork work;
    };

    std::optional<PostingMatches> resolvePostings(
        MemPool& pool, IndexReader::Segment& segment, const DecodedFieldRecord& info,
        double budget) {
      boost::container::small_vector<TermsEnum::PostingsState, 8> states;
      NumericIndexPrice::PostingsWork work;
      {
        auto scratch = MemPool::threadLocalPoolGuard();
        TermsEnum terms(scratch.pool(), segment.postingsReader(), info);
        bool positioned = false;
        bool exhausted = false;
        for (auto interval : query.intervals()) {
          auto lo = encodeNumericTerm(interval.lo);
          auto hi = encodeNumericTerm(interval.hi);
          std::string_view lower(lo.data(), lo.size()), upper(hi.data(), hi.size());
          // A gap can leave the dictionary beyond the next interval's lower
          // bound. Reuse that ceiling; forward seeks require target >= term.
          if (!positioned || (std::string_view)terms.term() < lower) {
            if (!terms.seekCeilForward(lower)) break;
            positioned = true;
          }
          while ((std::string_view)terms.term() <= upper) {
            skipCount(SkipStats::numericPredicatePostingsTerms);
            work.add(terms.docFreq(), terms.packedBlockCount(), segment.maxDoc());
            // Price the term's encoding counters before retaining its state;
            // an incomplete dictionary is not a candidate producer.
            if (NumericIndexPrice::postings(work, segment.maxDoc()) > budget) {
              return std::nullopt;
            }
            states.push_back(terms.postingsState());
            if (!terms.nextTerm()) { exhausted = true; break; }
          }
          if (exhausted) break;
        }
      }
      // The destination may be the thread-local pool too. Allocate only
      // after its scratch guard has rewound.
      auto retained = pool.make_span<TermsEnum::PostingsState>(states.size());
      std::copy(states.begin(), states.end(), retained.begin());
      return PostingMatches{retained, work};
    }

    const DecodedFieldRecord* segmentInfo(IndexReader::Segment& segment) const {
      auto* info = segInfos.at(segment.ord);
      return info && info->numberColumn() ? info : nullptr;
    }

  public:
    Weight(Context& context, NumericPredicateQuery& query, int32_t flags,
           float constantScore)
        : Query::Weight(context, query, flags), query(query),
          constantScore(constantScore) {
      traits |= IS_CONSTANT_SCORING;
      segInfos = context.topReader.field(query.getField());
      if (context.topReader.hasCachedBaseImages() && !query.forcedArm) {
        cachedView = &context.topReader;
        cachedConsumers = context.consumers();
      }
    }

    RangeParts rangeParts(const DecodedFieldRecord& info) const { return query.rangeParts(info); }

    // The parts of rangeParts, which a supplier for this segment pins whole.
    void addSupplierParts(SharedPartRound& round, IndexReader::Segment& segment,
                          const DecodedFieldRecord& info) const {
      auto parts = rangeParts(info);
      if (parts == RangeParts::NONE) return;
      auto& postings = segment.postingsReader();
      auto& core = postings.core();
      if (info.docsWithField != postings.maxDoc()) round.add(core, info.docsBitmap(), PartKind::DOCS_BITMAP);
      if (parts == RangeParts::DOCS) return;
      const auto& column = *info.numberColumn();
      round.add(core, column.blocks(), PartKind::COLUMN);
      round.add(core, column.index(), PartKind::COLUMN_INDEX);
      if (auto ranks = info.endValueRanks()) round.add(core, ranks, PartKind::COLUMN_INDEX);
      if (parts != RangeParts::COLUMN_POINTS) return;
      round.add(core, info.points()->leaves(), PartKind::POINTS);
      round.add(core, info.pointsDirectory(), PartKind::POINTS_INDEX);
    }

    // Without this, each segment's supplier waits on three to four dependent
    // reads of its own. Waits until the root's proof settles which segments
    // execution visits, so a pruned segment reads nothing.
    void bindCachedParts() {
      if (!cachedConsumers.settled()) return;
      callOnce(cachedPartsBound, [this] {
        if (auto* caller = currentReadFrame.caller) caller->check();
        auto* scope = currentReadScope();
        if (!scope) return;
        try {
          SharedPartRound round(*scope);
          for (auto& segment : cachedView->segments()) {
            if (!cachedConsumers.includes((size_t)segment.ord)) continue;
            if (const auto* info = segmentInfo(segment)) addSupplierParts(round, segment, *info);
          }
          if (round.finish()) skipCount(SkipStats::numericPartRounds);
        } catch (const RequestInterrupted&) {
          throw;
        } catch (...) {
          // Best effort: each supplier still reads its own parts on demand.
        }
      });
    }

    // A single-valued column-only count may decode this many crossing values
    // at supplier level: points decode up to two 512-value boundary leaves per
    // interval there, and two blocks leave room for a few jittered leaves
    // around each bound.
    static constexpr int64_t SUPPLIER_CROSSING_VALUES =
        2 * (int64_t)IntColReader::BLOCK_SIZE;

    // Bounds answer covering and disjoint ranges without opening points.
    // Partial single-valued indexed counts resolve at supplier construction.
    // A single-valued column without points or postings bounds its crossing
    // values from the leaf zones: with none the count is exact, else the
    // supplier decodes the crossing leaves, at supplier level while they are
    // few. Other counts walk the column only at execution.
    CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
      if (query.forcedArm) return countBound(segment, domain, segment.maxDoc());
      if (query.getHi() < query.getLo()) return {0, CountHow::METADATA};
      const auto* info = segmentInfo(segment);
      if (!info) return {0, CountHow::METADATA};
      if (info->numValues == 0) return {0, CountHow::METADATA};
      const auto* bounds = info->scalarBounds();
      if (!bounds) {
        assert(false && "numeric column has no bounds");
        return {countBound(segment, domain, info->docsWithField).maxMatches, CountHow::ITERATE};
      }
      if (!query.intersects(bounds->min, bounds->max)) {
        return {0, CountHow::METADATA};
      }
      CountHow how = query.covers(bounds->min, bounds->max)
          ? CountHow::METADATA
          : (info->points() || (info->flags & FieldType::INDEX_DOCS)) && !info->endValueRanks()
              ? CountHow::SUPPLIER : CountHow::ITERATE;
      int64_t docs = info->docsWithField;
      if (how == CountHow::ITERATE && !info->endValueRanks()) {
        // Single-valued, so a value is a document. The leaf zones are in the
        // column index; the value blocks are read only if the count resolves.
        IntColReader::Index index(segment.postingsReader(), *info);
        auto summary = index.leafMeta().summarizeRange(query.getLo(), query.getHi());
        // An exact set's envelope proves rejection, never inclusion in gaps.
        if (query.isExactSet()) summary.insideLower = 0;
        docs = info->numValues - summary.outside;
        int64_t crossing = docs - summary.insideLower;
        how = crossing == 0 ? CountHow::METADATA
            : crossing <= SUPPLIER_CROSSING_VALUES ? CountHow::SUPPLIER : CountHow::INDEX_WALK;
      }
      auto shortcut = countBound(segment, domain, docs, how);
      if (shortcut.how == CountHow::SUPPLIER || shortcut.how == CountHow::INDEX_WALK) {
        shortcut.resolver = this;
      }
      return shortcut;
    }

    class Supplier final : public Query::ScorerSupplier {
      using Materialized = PointsMaterialize::Materialized;

      NumericPredicateQuery::Weight& weight;
      MemPool& planPool;
      IndexReader::Segment& segment;
      IntColReader& reader;
      PointsReader* points;
      std::optional<PostingMatches> postings;
      BlockPlans blockPlans;
      std::span<const PointsReader::OrdinalRange> pointRanges;
      uint64_t pointValueCount;
      double pointLowerBound = 0;
      int64_t estimatedCost;
      Query::MatchState matchState;
      bool allMatch;
      mutable std::optional<ColumnCosts> columnCosts;
      mutable std::optional<PointsReader::EmissionWork> pointWork;

      const ColumnCosts& column() const {
        // Points already supply exact cost/nonemptiness. Scalar COUNT needs
        // neither a column summary nor executing block plans.
        if (!columnCosts) {
          auto summary = reader.leafMeta().summarizeRange(
              weight.query.getLo(), weight.query.getHi());
          if (weight.query.isExactSet() && !allMatch) {
            summary.insideLower = summary.insideUpper = 0;
          }
          columnCosts = weight.priceColumn(reader, summary, indexBeatsFill());
        }
        return *columnCosts;
      }

      struct Production {
        ScorerArm arm;
        double points;
      };

      ScorerArm forcedScorerArm() const {
        // Complement shares the points plan; useComplement selects its build.
        auto arm = *weight.query.forcedArm;
        return arm == ScorerArm::COMPLEMENT ? ScorerArm::POINTS : arm;
      }

      double pointsPrice(double budget) const {
        bool complement = useComplement(pointValueCount);
        uint64_t emitted = complement ? points->pointCount() - pointValueCount : pointValueCount;
        if (!complement && !PointsMaterialize::useBitset(emitted, segment.maxDoc())) {
          return PointsMaterialize::price(emitted, segment.maxDoc());
        }
        uint64_t baseDocs = complement && !reader.docsReader().allRows() ? reader.docsWithField() : 0;
        if (!pointWork) {
          // A rejected lower bound never populates the exact work cache.
          if (pointLowerBound >= budget) return pointLowerBound;
          pointWork.emplace();
          uint64_t cursor = 0;
          for (const auto& range : pointRanges) {
            *pointWork += complement ? points->emissionWork(cursor, range.begin)
                : points->emissionWork(range.begin, range.end);
            cursor = range.end;
          }
          if (complement) *pointWork += points->emissionWork(cursor, points->pointCount());
        }
        return NumericIndexPrice::points(*pointWork, emitted, segment.maxDoc(), complement, baseDocs);
      }

      double postingsPrice() const {
        assert(postings);
        double price = NumericIndexPrice::postings(postings->work, segment.maxDoc());
        return postings->states.size() <= 1 ? price
            : price + NumericIndexPrice::postingsUnion(postings->work.docs, segment.maxDoc());
      }

      // Return an exact price only when it beats the competing arm.
      std::optional<Production> indexedProducer(double budget) const {
        std::optional<Production> best;
        if (postings) {
          double price = postingsPrice();
          if (price < budget) {
            best = Production{ScorerArm::POSTINGS, price};
            budget = price;
          }
        }
        if (points) {
          double price = pointsPrice(budget);
          if (price < budget) best = Production{ScorerArm::POINTS, price};
        }
        return best;
      }

      // Fractions of the column a consumer makes a producer refine (zones),
      // classify (zone blocks) and test (scan).
      struct Reach {
        double zones;
        double scan;
        double classified;
        double pulled = 0;  // candidates a pull consumer advances to
        double probed = 0;  // windows a conjunction advances into, then fills
      };

      // A single-valued column's OUTSIDE leaves are docid runs no match can
      // occupy; the hull is the rest of the docid space. Its share of the
      // documents with a value estimates its share of every docid, because a
      // sibling's documents fall in those runs whether or not they have a
      // value. EITHER's proof factor (possibleDocs over maxDoc) is a different
      // fraction: the candidates inside the hull that also have a value.
      double hull() const {
        const auto& costs = column();
        return !reader.multiValued() && costs.hasOutside
            ? (double)costs.possibleDocs / std::max(1, reader.docsWithField()) : 1.0;
      }

      // A window consumer fills `span` documents.
      Reach windowReach(int64_t span) const {
        double fraction = std::clamp(
            (double)span / std::max(1, segment.maxDoc()), 0.0, 1.0);
        return {fraction, fraction, fraction};
      }

      // A window conjunction fills `span` documents, after advancing each
      // clause into each window.
      Reach conjunctionReach(int64_t span) const {
        Reach reach = windowReach(span);
        reach.probed = reach.zones * segment.maxDoc() / ZoneMapScorer::ITER_WINDOW_SIZE;
        return reach;
      }

      // A pull consumer's candidates each land in one zone iteration window,
      // and a scan advanced to a candidate tests values up to the next match.
      // A candidate ahead of the next zone match walks the windows up to it,
      // classifying the blocks of the OUTSIDE runs between.
      Reach pullReach(int64_t candidates) const {
        double count = (double)std::max<int64_t>(candidates, 0);
        double maxDoc = (double)std::max(1, segment.maxDoc());
        double zones = std::min(1.0, count * ZoneMapScorer::ITER_WINDOW_SIZE / maxDoc);
        return {zones, std::min(1.0, count / std::max(1.0, estimatedMatches())),
                std::max(zones, 1 - hull()), count};
      }

      // Points match a flag column's fills on their own and beat them under a
      // lead. Postings often lose to a dense fill, so they compete with its
      // real price, but beat a sparse one about twofold.
      bool indexBeatsFill() const {
        return points || (postings && !reader.docsReader().allRows());
      }

      // Advance a flag column into one window of a conjunction.
      double flagProbePrice() const {
        if (reader.docsReader().allRows()) {
          // Next to nothing where a leaf holds one value.
          return FLAG_PROBE_POINTS * (column().possibleDocs - column().insideDocs) / segment.maxDoc();
        }
        double windows = std::max(1.0, (double)segment.maxDoc() / ZoneMapScorer::ITER_WINDOW_SIZE);
        return SPARSE_FLAG_PROBE_POINTS + column().inside / windows;
      }

      // The cheapest producer under `reach`. Points materialize every match;
      // zones classify the column's blocks (all of them when built for the
      // whole segment) and refine what is reached; a scan tests the values
      // it passes.
      Production cheapestProducer(Reach reach, int64_t producerSpan,
                                  double budget = std::numeric_limits<double>::infinity()) const {
        if (weight.query.forcedArm) return {forcedScorerArm(), 0};
        const auto& costs = column();
        Production best{ScorerArm::SPARSE_VERIFY, budget};
        if (costs.useZones) {
          double classified = producerSpan >= segment.maxDoc() ? 1.0 : reach.classified;
          double price = zonePrice(reader, costs, reach.zones, classified)
              + (costs.flags ? FLAG_PULL_POINTS * reach.pulled
                  + flagProbePrice() * reach.probed : 0);
          if (price < best.points) best = {ScorerArm::ZONE_MAP, price};
        } else if (!points) {
          // Preserve scan as the fallback when points and prunable zones
          // are unavailable, including the postings-only case.
          double price = SCAN_POINTS * reach.scan * (double)reader.numValues();
          if (price < best.points) best = {ScorerArm::SCAN, price};
        }
        auto indexed = indexedProducer(best.points);
        return indexed ? *indexed : best;
      }

      double estimatedMatches() const {
        if (postings) return (double)estimatedCost;
        double matches = (double)estimatedCost;
        const auto& sketch = reader.leafMeta().valueSketch();
        if (points == nullptr && !sketch.empty()) {
          matches = 0;
          for (auto range : weight.query.intervals()) {
            double end = range.hi == INT64_MAX ? (double)reader.numValues()
                : sketch.countBelow(range.hi + 1);
            matches += end - sketch.countBelow(range.lo);
          }
          matches = std::min(matches, (double)reader.docsWithField());
        }
        return matches;
      }

      struct Selection {
        ScorerArm arm;
        Query::MembershipConsumption consumption;
      };

      Materialized materializePostings(MemPool& pool) {
        assert(postings);
        if (PointsMaterialize::useBitset(postings->work.docs, segment.maxDoc())) {
          auto words = pool.make_span_zeroed<uint64_t>(FixedBitSet::sizeInWords(segment.maxDoc()));
          for (const auto& state : postings->states) {
            DocsOnlyEnum docs(state);
            docs.intoBitSet(words, 0, segment.maxDoc());
          }
          return {{}, words.data()};
        }
        auto matches = pool.make_span<int32_t>((size_t)postings->work.docs);
        size_t size = 0;
        for (const auto& state : postings->states) {
          DocsOnlyEnum docs(state);
          for (int32_t doc = docs.next(); doc != PostingsReader::END; doc = docs.next()) {
            matches[size++] = doc;
          }
        }
        assert(size == postings->work.docs);
        boost::sort::spreadsort::integer_sort(matches.begin(), matches.end());
        auto end = std::unique(matches.begin(), matches.end());
        return {matches.first((size_t)(end - matches.begin())), nullptr};
      }

      Query::Scorer* postingsScorer(MemPool& pool) {
        assert(postings);
        if (postings->states.size() == 1) {
          return pool.make<PostingsScorer>(postings->states.front(), weight.constantScore);
        }
        return scorerFor(pool, materializePostings(pool));
      }

      Materialized materializePoints(MemPool& pool) {
        assert(points != nullptr);
        uint64_t expected = pointValueCount;
        auto docScratch = pool.make_span<uint32_t>(points->maxPointsPerLeaf());
        if (PointsMaterialize::useBitset(expected, segment.maxDoc())) {
          auto words = pool.make_span<uint64_t>(
              FixedBitSet::sizeInWords(segment.maxDoc()));
          std::fill(words.begin(), words.end(), 0);
          FixedBitSet bits(words.data(), segment.maxDoc());
          for (const auto& range : pointRanges) {
            points->emitOrdinalRange(range.begin, range.end, docScratch,
                [&bits](int32_t doc) { bits.set(doc); },
                [&bits](int32_t runBegin, int32_t runEnd) {
                  PointsMaterialize::setRun(bits, runBegin, runEnd);
                },
                [&bits](int32_t wordIndex, uint64_t word) {
                  bits.words[wordIndex] |= word;
                });
          }
          return {{}, words.data()};
        }

        auto docs = pool.make_span<int32_t>((size_t)expected);
        size_t size = 0;
        for (const auto& range : pointRanges) {
          points->emitOrdinalRange(range.begin, range.end, docScratch,
              [&docs, &size](int32_t doc) { docs[size++] = doc; },
              [&docs, &size](int32_t runBegin, int32_t runEnd) {
                for (int32_t doc = runBegin; doc < runEnd; doc++) {
                  docs[size++] = doc;
                }
              },
              [&docs, &size](int32_t wordIndex, uint64_t word) {
                while (word != 0) {
                  int32_t bit = (int32_t)std::countr_zero(word);
                  docs[size++] = wordIndex * 64 + bit;
                  word &= word - 1;
                }
              });
        }
        assert(size == expected);
        boost::sort::spreadsort::integer_sort(docs.begin(), docs.end());
        if (reader.multiValued()) {
          size = (size_t)(std::unique(docs.begin(), docs.end()) - docs.begin());
        }
        return {docs.first(size), nullptr};
      }

      Materialized materializeComplement(MemPool& pool) {
        assert(points != nullptr && !reader.multiValued());
        auto words = pool.make_span<uint64_t>(
            FixedBitSet::sizeInWords(segment.maxDoc()));
        std::fill(words.begin(), words.end(), 0);
        FixedBitSet bits(words.data(), segment.maxDoc());
        if (reader.docsReader().allRows()) {
          PointsMaterialize::setRun(bits, 0, segment.maxDoc());
        } else if (const auto* bitmap = reader.docsReader().bitset()) {
          screaming::BitSet::Iterator iter(*bitmap);
          for (int32_t doc = iter.next(); doc != screaming::BitSet::END;
               doc = iter.next()) {
            bits.set(doc);
          }
        }

        auto docScratch = pool.make_span<uint32_t>(points->maxPointsPerLeaf());
        auto clearDoc = [&bits](int32_t doc) { bits.clear(doc); };
        auto clearDocRun = [&bits](int32_t runBegin, int32_t runEnd) {
          PointsMaterialize::clearRun(bits, runBegin, runEnd);
        };
        auto clearWord = [&bits](int32_t wordIndex, uint64_t word) {
          bits.words[wordIndex] &= ~word;
        };
        uint64_t cursor = 0;
        for (const auto& range : pointRanges) {
          points->emitOrdinalRange(
              cursor, range.begin, docScratch,
              clearDoc, clearDocRun, clearWord);
          cursor = range.end;
        }
        points->emitOrdinalRange(
            cursor, points->pointCount(), docScratch,
            clearDoc, clearDocRun, clearWord);
        return {{}, words.data()};
      }

      Query::Scorer* scorerFor(MemPool& pool, const Materialized& result) {
        return PointsMaterialize::scorerFor(
            pool, result, segment.maxDoc(), weight.constantScore);
      }

      BulkScorer* bulkFor(MemPool& pool, const Materialized& result) {
        return PointsMaterialize::bulkFor(
            pool, result, segment.maxDoc(), weight.constantScore);
      }

      BulkScorer* zoneBulkScorer(MemPool& pool, bool eager) {
        assert(column().useZones || weight.query.forcedArm == ScorerArm::ZONE_MAP);
        skipCount(SkipStats::numericPredicateZoneArms);
        auto* scorer = pool.make<ZoneMapScorer>(
            pool, reader, blockPlans, weight.query,
            segment.maxDoc(), weight.constantScore, eager);
        return pool.make<WindowFillBulkScorer>(
            pool, scorer, segment.maxDoc(), weight.constantScore);
      }

      // Complement is a wash against direct materialization when the range's
      // docids are clustered (both emit word-masked runs) and only clearly
      // wins on scattered docids above ~75% selectivity; below that the
      // outside-tail decode dominates. Sparse fields pay an unpriced
      // base-bitset build, so the threshold rounds up. Measured with
      // gcc-release on 2026-07-10 on a hybrid-core laptop per the tuning
      // caveat.
      bool useComplement(uint64_t exactCount) const {
        if (weight.query.forcedArm) {
          return *weight.query.forcedArm == ScorerArm::COMPLEMENT;
        }
        return points != nullptr && !reader.multiValued()
            && exactCount > (uint64_t)reader.docsWithField() * 3 / 4;
      }

      // Candidates a single-valued verifier can face: no more than the docs
      // that can match.
      double verifiableCandidates(int64_t candidates) const {
        return reader.multiValued() ? (double)candidates
            : (double)std::min<int64_t>(candidates, column().possibleDocs);
      }

      // EITHER verifies the survivors of the entries ahead, whose proof skips
      // the docs that cannot match: only survivors inside the hull with a value
      // face a check. An unknown yield verifies every candidate. The
      // consumer's spared work is what producing instead would save it.
      double eitherVerifyPoints(const Query::Demand& demand) const {
        const auto& costs = column();
        double verified = verifiableCandidates(demand.candidates);
        if (demand.expectedCandidates >= 0) {
          verified = std::min(demand.expectedCandidates, (double)demand.candidates);
          if (!reader.multiValued() && costs.hasOutside) {
            verified *= costs.possibleDocs / (double)std::max(1, segment.maxDoc());
          }
        }
        return PointsMaterialize::verifyPrice(verified, demand);
      }

      // Verify each candidate or produce the range: one comparison in point
      // emissions at every consumption site.
      Selection selectScorer(const Query::PlanContext& context) const {
        using Consumption = Query::MembershipConsumption;
        if (weight.query.forcedArm) {
          auto consumption = context.membershipConsumption;
          if (consumption == Consumption::EITHER) {
            consumption = forcedScorerArm() == ScorerArm::SPARSE_VERIFY
                ? Consumption::CANDIDATES : Consumption::WINDOWS;
          }
          return {forcedScorerArm(), consumption};
        }
        const auto& demand = context.demand;
        if (context.membershipConsumption == Consumption::CANDIDATES) {
          // Zones' per-candidate protocol is not priced; indexed producers
          // compete with the sparse column verifier.
          int64_t candidates = demand.expectedCandidates >= 0
              ? std::min(demand.candidates, (int64_t)std::ceil(demand.expectedCandidates))
              : demand.candidates;
          double verify = PointsMaterialize::verifyPrice(verifiableCandidates(candidates), demand);
          auto producer = indexedProducer(verify);
          return {producer && producer->points < verify ? producer->arm : ScorerArm::SPARSE_VERIFY,
                  Consumption::CANDIDATES};
        }
        if (context.membershipConsumption == Consumption::WINDOWS) {
          // An explicit exposure fills windows, and so does a conjunction
          // whose windows cover the segment, as its lead's do. Any other
          // window consumer pulls the candidates of its lead, or those the
          // consumer expects to reach this clause.
          bool windows = fillsExposedWindows(context);
          bool wholeSegment = isMembershipWindowUse(demand.horizon) && demand.span == segment.maxDoc();
          // A pull verifier sees only the candidates its approximation, the
          // documents with a value, lands on.
          double candidates = windows ? (double)demand.candidates
              : demand.expectedCandidates >= 0
                  ? std::min(demand.expectedCandidates, (double)reader.docsWithField())
                  : (double)demand.span;
          double verify = PointsMaterialize::verifyPrice(candidates, demand);
          Production producer = cheapestProducer(
              windows ? windowReach(context.expectedSpan)
                  : wholeSegment ? conjunctionReach(demand.span) : pullReach(demand.span),
              context.expectedSpan, verify);
          return {verify <= producer.points ? ScorerArm::SPARSE_VERIFY : producer.arm,
                  Consumption::WINDOWS};
        }
        double verify = eitherVerifyPoints(demand);
        Production producer = cheapestProducer(conjunctionReach(demand.span), demand.span, verify);
        if (verify <= producer.points) {
          return {ScorerArm::SPARSE_VERIFY, Consumption::CANDIDATES};
        }
        return {producer.arm, Consumption::WINDOWS};
      }

      static Query::ScorerShape shapeFor(
          Selection selection, Query::MatchState matchState, bool pricedCheck) {
        ScorerArm arm = selection.arm;
        bool twoPhase = arm == ScorerArm::SPARSE_VERIFY;
        return {
          .matchState = matchState,
          .directKind = Query::DirectScorerKind::OTHER,
          .reportedTwoPhase = twoPhase
              ? Query::ReportedTwoPhase::YES
              : Query::ReportedTwoPhase::NO,
          .windowFillClause = Query::ClauseShape::DIRECT,
          .termDisjunctionClause = Query::ClauseShape::NONE,
          .termConjunctionClause = Query::ClauseShape::NONE,
          .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
          .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
          .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
          .membershipConsumption = selection.consumption,
          // The sparse verifier's check of one value against one interval, the
          // case VERIFY_POINTS was fitted on; other predicates do not quote.
          .verificationPoints = twoPhase && pricedCheck
              ? std::optional<double>(PointsMaterialize::VERIFY_POINTS) : std::nullopt,
        };
      }

      Query::Scorer* buildScorer(
          MemPool& targetPool, ScorerArm arm, bool complement, int64_t expectedSpan) {
        switch (arm) {
          case ScorerArm::SPARSE_VERIFY:
            skipCount(SkipStats::numericPredicateSparseVerifyArms);
            return targetPool.make<
                PredicateScorer<IntColReader::SparseIterator>>(
                    reader, weight.query,
                    allMatch, weight.constantScore);
          case ScorerArm::POSTINGS:
            skipCount(SkipStats::numericPredicatePostingsArms);
            return postingsScorer(targetPool);
          case ScorerArm::POINTS:
          case ScorerArm::COMPLEMENT:
            if (complement) {
              skipCount(SkipStats::numericPredicateComplementArms);
              return scorerFor(targetPool,
                  materializeComplement(targetPool));
            }
            skipCount(SkipStats::numericPredicatePointsArms);
            return scorerFor(targetPool,
                materializePoints(targetPool));
          case ScorerArm::ZONE_MAP:
            skipCount(SkipStats::numericPredicateZoneArms);
            return targetPool.make<ZoneMapScorer>(
                targetPool, reader, blockPlans, weight.query,
                segment.maxDoc(), weight.constantScore, expectedSpan >= segment.maxDoc());
          case ScorerArm::SCAN:
            skipCount(SkipStats::numericPredicateScanArms);
            return targetPool.make<PredicateScorer<IntColReader::Iterator>>(
                reader, weight.query, allMatch,
                weight.constantScore);
        }
        std::unreachable();
      }

      class Plan final : public Query::ScorerPlan {
        Supplier& supplier;
        ScorerArm arm;
        bool complement;

      protected:
        Query::Scorer* buildScorer(MemPool& targetPool) override {
          // A lead's demand describes candidate economics, not a stopping
          // consumer. Only explicit exposure justifies incremental setup.
          return supplier.buildScorer(targetPool, arm, complement, context().expectedSpan);
        }

      public:
        Query::MembershipProof* buildMembershipProof(MemPool& targetPool) override {
          // Indexed producers already provide exact membership; do not
          // attach a second, column-wide classification/index to those arms.
          if (arm == ScorerArm::POINTS || arm == ScorerArm::POSTINGS || supplier.reader.multiValued()
              || !supplier.column().hasOutside) return nullptr;
          // A full span alone can describe a handful of scattered candidates.
          // Reserve whole-column refinement for expected broad block coverage.
          bool fullIndex = context().expectedSpan >= supplier.segment.maxDoc()
              && context().demand.span >= supplier.segment.maxDoc()
              && context().demand.candidates >= supplier.reader.numLeafZones();
          return targetPool.make<ColumnProof>(
              targetPool, supplier.reader, supplier.weight.query,
              supplier.blockPlans, fullIndex);
        }

        [[gnu::cold]] bool supportsReset() const noexcept override {
          return unscoredResetUse() && !supplier.weight.needsScores();
        }

        Plan(Supplier& supplier, const Query::PlanContext& planContext,
             const Query::ScorerShape& shape, int64_t cost, ScorerArm arm,
             bool complement)
          : Query::ScorerPlan(planContext, shape, cost),
            supplier(supplier), arm(arm), complement(complement) {}
      };

      struct BulkState final : Query::ScorerSupplier::BulkBuildState {
        enum class Arm : uint8_t {
          POSTINGS,
          POINTS,
          ZONE_MAP,
          SCAN,
        };

        Arm arm;
        bool complement = false;
        bool eager = true;
        BulkUse use;

        BulkState(const Supplier* owner, Arm arm, BulkUse use)
          : arm(arm), use(use) {
          this->owner = owner;
        }
      };

      int64_t exactCount() {
        if (postings && !reader.multiValued()) return (int64_t)postings->work.docs;
        if (points != nullptr && !reader.multiValued()) {
          return (int64_t)pointValueCount;
        }
        auto plans = blockPlans.all();
        CrossingValues crossing(reader);
        if (!reader.multiValued()) {
          int64_t count = 0;
          for (int64_t blockNum = 0;
               blockNum < reader.numBlocks(); blockNum++) {
            const BlockPlan& plan = plans[(size_t)blockNum];
            int64_t start =
                blockNum * (int64_t)IntColReader::BLOCK_SIZE;
            if (plan.wholesale()) {
              count += weight.query.countWholesale(
                  reader, plan, start, start + reader.valuesInBlock(blockNum));
              continue;
            }
            plan.forEachRun(
                (uint32_t)reader.valuesInBlock(blockNum),
                [&](BlockRelation relation, uint32_t begin, uint32_t end) {
                  if (relation == BlockRelation::INSIDE) {
                    count += end - begin;
                  } else if (relation == BlockRelation::CROSSES) {
                    // One stored value per document, sparse or dense.
                    for (int64_t rank = start + begin; rank < start + end;) {
                      uint32_t n = CrossingValues::groupChunk(rank, start + end);
                      count += std::popcount(
                          crossing.mask(rank, n, plan, weight.query));
                      rank += n;
                    }
                  }
                });
          }
          return count;
        }

        int64_t count = 0;
        for (int32_t docRank = 0;
             docRank < reader.docsWithField(); docRank++) {
          auto [start, end] = reader.getStartEndValueRank(docRank);
          count += anyValueMatches(plans, crossing, weight.query, start, end);
        }
        return count;
      }

    public:
      Supplier(NumericPredicateQuery::Weight& weight, MemPool& planPool,
               IndexReader::Segment& segment, IntColReader& reader,
               std::optional<NumColumnFormat::LeafMeta::RangeSummary> summary,
               int64_t estimatedCost, Query::MatchState matchState,
               bool allMatch, PointsReader* points,
               std::span<const PointsReader::OrdinalRange> pointRanges,
               uint64_t pointValueCount,
               std::optional<PostingMatches> postings)
          : weight(weight), planPool(planPool), segment(segment), reader(reader),
            points(points), postings(postings), blockPlans(planPool, reader, weight.query),
            pointRanges(pointRanges), pointValueCount(pointValueCount),
            estimatedCost(estimatedCost), matchState(matchState), allMatch(allMatch) {
        if (summary) columnCosts = weight.priceColumn(reader, *summary, indexBeatsFill());
        if (points) {
          bool complement = useComplement(pointValueCount);
          uint64_t emitted = complement ? points->pointCount() - pointValueCount : pointValueCount;
          uint64_t baseDocs = complement && !reader.docsReader().allRows() ? reader.docsWithField() : 0;
          // Once per supplier, O(intervals); every budget probe is O(1).
          pointLowerBound = NumericIndexPrice::pointsLowerBound(pointRanges, points->pointCount(),
              points->maxPointsPerLeaf(), emitted, segment.maxDoc(), complement, baseDocs);
        }
      }

      int64_t cost() override { return estimatedCost; }

      // Whether a sparse verifier's check is the calibrated one: a single
      // value against one interval.
      bool pricedCheck() const {
        return !reader.multiValued() && !weight.query.isExactSet()
            && weight.query.intervals().size() == 1;
      }

      MembershipWork membershipWork(int32_t maxDoc) override {
        unused(maxDoc);
        // A sparse verifier can touch every value in its requested span.
        // Price that work independently of the values that pass. The sketch
        // refines yield without changing cost()'s half-crossing heuristic.
        // Retained postings know their production work and yield (an upper
        // bound for multiple values per doc). Other suppliers retain the
        // column prior until resolution chooses a producer or verifier.
        double production = postings ? std::min(postingsPrice(), 64.0 * reader.numValues())
            : column().flags ? POINT_INSTRUCTIONS * zonePrice(reader, column())
            : 64.0 * reader.numValues();
        // A dense single-valued column's leaf summary places the matches'
        // docids; sparse columns' value-less documents need not spread evenly.
        return {estimatedMatches(), production, 0, 64, 192, 0,
                !postings || !reader.multiValued(), hull(),
                !reader.multiValued() && reader.docsWithField() == segment.maxDoc()};
      }

      std::optional<MembershipQuote> quoteMembership(
          const Query::PlanContext& context) const override {
        using Consumption = Query::MembershipConsumption;
        if (!isMembershipWindowUse(context.demand.horizon)
            || context.numericPredicateDisableShapesForTests
            || points != nullptr || postings || reader.multiValued()
            || !reader.docsReader().allRows() || reader.docsWithField() != segment.maxDoc()
            || weight.query.isExactSet() || weight.query.intervals().size() != 1
            || reader.leafMeta().valueSketch().empty()) return std::nullopt;
        const auto& costs = column();
        int32_t possibleDocs = costs.possibleDocs;
        int32_t insideDocs = costs.insideDocs;
        if (context.membershipConsumption == Consumption::WINDOWS) {
          if (costs.useZones || selectScorer(context).arm != ScorerArm::SCAN) return std::nullopt;
          double matches = std::clamp(estimatedMatches(), (double)insideDocs, (double)possibleDocs);
          return MembershipQuote{matches, 24.0 * reader.numValues() + 9.0 * matches};
        }
        if (context.membershipConsumption != Consumption::CANDIDATES) return std::nullopt;
        double candidates = (double)std::clamp<int64_t>(context.demand.candidates, 0, possibleDocs);
        if (candidates == 0) return MembershipQuote{0, 0};
        double matches = std::clamp(estimatedMatches(), (double)insideDocs, (double)possibleDocs);
        double words = std::ceil((double)std::clamp<int64_t>(context.demand.span, 0, segment.maxDoc()) / 64);
        // Measured branchless single-value kernels. Bound occupied words by
        // the candidate count rather than assuming uniformly spaced probes.
        double occupied = std::min(candidates, words);
        return MembershipQuote{candidates * matches / possibleDocs,
            56.0 * candidates + 8.0 * (words - occupied) + 21.0 * occupied};
      }

      Query::ScorerShape describeScorer(
          const Query::PlanContext& buildContext) const override {
        if (buildContext.numericPredicateDisableShapesForTests) return {};
        return shapeFor(selectScorer(buildContext), matchState, pricedCheck());
      }

      Query::UnresolvedSupplierCause unresolvedScorerCause(
          const Query::PlanContext& buildContext) const override {
        return buildContext.numericPredicateDisableShapesForTests
            ? Query::UnresolvedSupplierCause::NUMERIC_GEO
            : Query::UnresolvedSupplierCause::NONE;
      }

      Query::Scorer* createPointsScorerForTests(MemPool& targetPool) {
        if (points == nullptr) return nullptr;
        return scorerFor(targetPool, materializePoints(targetPool));
      }

      Query::Scorer* createComplementScorerForTests(MemPool& targetPool) {
        if (points == nullptr || reader.multiValued()) return nullptr;
        return scorerFor(targetPool, materializeComplement(targetPool));
      }

      Query::ScorerPlan* resolve(
          MemPool& planPool,
          const Query::PlanContext& planContext) override {
        Selection selection = selectScorer(planContext);
        ScorerArm arm = selection.arm;
        bool complement = arm == ScorerArm::POINTS
            && useComplement(pointValueCount);
        // A verifier iterates every document with a value.
        int64_t iterated = arm == ScorerArm::SPARSE_VERIFY
            ? std::max(cost(), (int64_t)reader.docsWithField()) : cost();
        return planPool.make<Plan>(
            *this, planContext, shapeFor(selection, matchState, pricedCheck()), iterated, arm,
            complement);
      }

      Query::PlanContext makePlanContext(
          const Query::Demand& demand) const override {
        Query::PlanContext context;
        context.demand = demand;
        context.numericPredicateDisableShapesForTests =
            NumericPredicateQuery::disableShapesForTests;
        return context;
      }

      // Whether a scan serves this consumer in windows of 64 compares, not match
      // by match: only a dense column of one value per document has that kernel.
      // A consumer that may stop early or skip keeps the pull, and so does one
      // with a sibling so rare that checking its documents is cheaper.
      bool scansInBulk(BulkUse use, const BulkScorerContext& bulkContext) const {
        int64_t maxDoc = segment.maxDoc();
        return use == BulkUse::COUNT_WINDOWS
            && !reader.multiValued() && reader.docsReader().allRows() && !weight.query.isExactSet()
            && std::min(bulkContext.expectedConsumption.span, bulkContext.prefixSpan) >= maxDoc
            && (weight.query.forcedArm
                || PointsMaterialize::verifyPrice((double)std::min(bulkContext.siblingCost, maxDoc), {})
                    > SCAN_FILL_POINTS * (double)reader.numValues());
      }

      BulkPlan planBulk(
          BulkUse use, const BulkScorerContext& bulkContext) override {
        if (bulkContext.requireConstantCount) {
          if (weight.query.forcedArm) return {};
          auto shortcut = weight.countShortcut(segment, nullptr);
          if (shortcut.how == CountHow::METADATA) {
            return {BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
                    BulkAnswer::NO, nullptr, shortcut.maxMatches};
          }
          if (segment.mayHaveDeletes()) {
            return {
              BulkAnswer::NO, BulkAnswer::NO, BulkAnswer::NO,
              BulkAnswer::NO,
            };
          }
          return {
            BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
            BulkAnswer::NO, nullptr, exactCount(),
          };
        }
        if (bulkContext.requireFilterConsumption) {
          return {
            BulkAnswer::NO, BulkAnswer::NO, BulkAnswer::NO,
            BulkAnswer::NO,
          };
        }
        int64_t span = bulkContext.expectedConsumption.span;
        Production producer = cheapestProducer(windowReach(span), span);
        if (producer.arm == ScorerArm::POINTS || producer.arm == ScorerArm::POSTINGS
            || producer.arm == ScorerArm::ZONE_MAP
            || (producer.arm == ScorerArm::SCAN && scansInBulk(use, bulkContext))) {
          auto* state = planPool.make<BulkState>(this,
              producer.arm == ScorerArm::POINTS ? BulkState::Arm::POINTS
                  : producer.arm == ScorerArm::POSTINGS ? BulkState::Arm::POSTINGS
                  : producer.arm == ScorerArm::SCAN ? BulkState::Arm::SCAN
                  : BulkState::Arm::ZONE_MAP,
              use);
          state->eager = bulkContext.expectedConsumption.span >= segment.maxDoc();
          state->complement = producer.arm == ScorerArm::POINTS && useComplement(pointValueCount);
          return {
            BulkAnswer::YES, BulkAnswer::YES, BulkAnswer::NO,
            BulkAnswer::NO, state, -1, WindowFilterConsumption::NO,
          };
        }
        return {
          BulkAnswer::NO, BulkAnswer::NO, BulkAnswer::NO,
          BulkAnswer::NO,
        };
      }

      [[gnu::cold]] bool bulkStateSupportsReposition(const BulkBuildState& state) const noexcept override {
        assert(state.owner == this);
        const auto& plan = static_cast<const BulkState&>(state);
        return !weight.needsScores() && isMembershipWindowUse(plan.use);
      }

      BulkScorer* buildBulk(
          MemPool& targetPool, const BulkPlan& plan) override {
        assert(plan.available == BulkAnswer::YES);
        assert(!plan.hasConstantCount());
        assert(plan.buildState != nullptr);
        assert(plan.buildState->owner == this);
        const auto& state =
            *static_cast<const BulkState*>(plan.buildState);
        if (state.arm == BulkState::Arm::ZONE_MAP) {
          return zoneBulkScorer(targetPool, state.eager);
        }
        if (state.arm == BulkState::Arm::SCAN) {
          return targetPool.make<WindowFillBulkScorer>(targetPool,
              buildScorer(targetPool, ScorerArm::SCAN, false, segment.maxDoc()),
              segment.maxDoc(), weight.constantScore);
        }
        if (state.arm == BulkState::Arm::POSTINGS) {
          skipCount(SkipStats::numericPredicatePostingsArms);
          if (postings->states.size() == 1) {
            return targetPool.make<WindowFillBulkScorer>(targetPool,
                postingsScorer(targetPool), segment.maxDoc(), weight.constantScore);
          }
          return bulkFor(targetPool, materializePostings(targetPool));
        }
        assert(points != nullptr);
        if (state.complement) {
          skipCount(SkipStats::numericPredicateComplementArms);
          return bulkFor(targetPool, materializeComplement(targetPool));
        }
        skipCount(SkipStats::numericPredicatePointsArms);
        return bulkFor(targetPool, materializePoints(targetPool));
      }

    };

    std::optional<NumColumnFormat::LeafMeta::RangeSummary> validateForcedArm(
        const DecodedFieldRecord* info, IntColReader* reader, const field_parts::ScalarBounds* bounds) const {
      bool available = info && reader;
      std::optional<NumColumnFormat::LeafMeta::RangeSummary> summary;
      if (available) {
        switch (*query.forcedArm) {
          case ScorerArm::POINTS:
            available = info->points() != nullptr;
            break;
          case ScorerArm::COMPLEMENT:
            available = info->points() != nullptr && !reader->multiValued();
            break;
          case ScorerArm::POSTINGS:
            available = (info->flags & FieldType::INDEX_DOCS) != 0;
            break;
          case ScorerArm::ZONE_MAP:
            summary = reader->leafMeta().summarizeRange(query.getLo(), query.getHi());
            if (query.isExactSet() && bounds && !query.covers(bounds->min, bounds->max)) {
              summary->insideLower = summary->insideUpper = 0;
            }
            available = summary->outside != 0 || summary->insideLower != 0
                || (!query.isExactSet() && flagColumn(*reader));
            break;
          case ScorerArm::SPARSE_VERIFY:
          case ScorerArm::SCAN:
            break;
        }
      }
      if (!available) {
        throw std::invalid_argument("NumericPredicateQuery: forced arm unavailable on segment");
      }
      return summary;
    }

    Query::ScorerSupplier* scorerSupplierImpl(
        MemPool& targetPool, IndexReader::Segment& segment,
        Query::SupplierExecutionMode executionMode) override {
      unused(executionMode);
      const auto* segInfo = segmentInfo(segment);
      if (!query.forcedArm) {
        // A covered segment matches its documents with a value, so it reads
        // only them; a missed one reads nothing.
        auto parts = segInfo ? rangeParts(*segInfo) : RangeParts::NONE;
        if (parts == RangeParts::NONE) return nullptr;
        if (cachedView) bindCachedParts();
        if (parts == RangeParts::DOCS) {
          return targetPool.make<ExistsQuery::Weight::Supplier>(segment, *segInfo, constantScore, needsScores(), true);
        }
      }
      return columnSupplier(targetPool, segment, segInfo);
    }

    // A supplier over the column, whatever the range's relation to its bounds.
    Supplier* columnSupplier(MemPool& targetPool, IndexReader::Segment& segment,
                             const DecodedFieldRecord* segInfo) {
      auto* reader = segInfo ? targetPool.make<IntColReader>(segment.postingsReader(), *segInfo)
          : nullptr;
      const auto* bounds = segInfo ? segInfo->scalarBounds() : nullptr;
      auto summary = query.forcedArm ? validateForcedArm(segInfo, reader, bounds)
          : std::optional<NumColumnFormat::LeafMeta::RangeSummary>{};
      if (query.getHi() < query.getLo() || !bounds) return nullptr;
      int64_t colMin = bounds->min;
      int64_t colMax = bounds->max;
      if (colMax < query.getLo() || query.getHi() < colMin) return nullptr;

      bool allMatch = query.covers(colMin, colMax);
      int64_t cost = 0;
      PointsReader* points = nullptr;
      std::span<const PointsReader::OrdinalRange> pointRanges;
      uint64_t pointValueCount = 0;
      Query::MatchState matchState = Query::MatchState::UNKNOWN;
      std::optional<PostingMatches> postings;
      if (segInfo->terms() && (!allMatch || query.forcedArm == ScorerArm::POSTINGS)) {
        if (!summary) {
          summary = reader->leafMeta().summarizeRange(query.getLo(), query.getHi());
          if (query.isExactSet() && !allMatch) {
            summary->insideLower = summary->insideUpper = 0;
          }
        }
        double budget = SCAN_POINTS * (double)reader->numValues();
        // Not at the fill's price: a flag's postings are kept for their exact
        // count and yield even where the fill is the cheaper producer.
        auto costs = priceColumn(*reader, *summary, true);
        if (costs.useZones) budget = std::min(budget, zonePrice(*reader, costs));
        if (query.forcedArm == ScorerArm::POSTINGS) budget = std::numeric_limits<double>::infinity();
        int64_t termsLower = 0;
        if (!reader->multiValued()) {
          termsLower = NumericIndexPrice::postingsTermLowerBound(
              summary->insideLower, segInfo->indexedTotals().sumDocFreq, segInfo->indexedTotals().numTerms);
          if (!query.isExactSet()) {
            termsLower = std::max(termsLower, NumericIndexPrice::postingsDomainLowerBound(
                segInfo->indexedTotals().numTerms, colMin, colMax, query.getLo(), query.getHi()));
          }
        }
        if (NumericIndexPrice::TERM_POINTS * (double)termsLower <= budget) {
          postings = resolvePostings(targetPool, segment, *segInfo, budget);
        }
      }
      if (postings) {
        cost = (int64_t)std::min<uint64_t>(postings->work.docs, reader->docsWithField());
        matchState = postings->work.docs == 0 ? Query::MatchState::EMPTY : Query::MatchState::NONEMPTY;
      } else if (segInfo->points()) {
        points = targetPool.make<PointsReader>(segment.postingsReader(), *segInfo);
        if (points->pointCount() != (uint64_t)reader->numValues()) {
          throw std::runtime_error("NumericPredicateQuery: points/column value count mismatch");
        }
        auto storedRanges = targetPool.make_span<PointsReader::OrdinalRange>(
            query.intervals().size());
        size_t rangeCount = fillPointRanges(*points, query, storedRanges);
        pointRanges = storedRanges.first(rangeCount);
        pointValueCount = pointCount(pointRanges);
        uint64_t docCost = pointValueCount;
        if (reader->multiValued()) {
          // Repeated docids make this a safe upper bound, not an exact count
          // of unique matching documents.
          docCost = std::min<uint64_t>(docCost, reader->docsWithField());
        }
        cost = (int64_t)docCost;
        matchState = pointValueCount == 0
            ? Query::MatchState::EMPTY : Query::MatchState::NONEMPTY;
      } else {
        if (!summary) summary = reader->leafMeta().summarizeRange(query.getLo(), query.getHi());
        // An exact set's envelope proves rejection, never inclusion in gaps.
        if (query.isExactSet() && !allMatch) {
          summary->insideLower = summary->insideUpper = 0;
        }
        int64_t possible = reader->numValues() - summary->outside;
        int64_t estimate = query.isExactSet() ? possible
            : summary->insideLower + (possible - summary->insideLower + 1) / 2;
        // The leaves of a flag column say little about its yield, and half
        // is far off for a rare flag. The sketch counts its two values.
        if (possible != 0 && !query.isExactSet() && flagColumn(*reader)) {
          const auto& sketch = reader->leafMeta().valueSketch();
          if (!sketch.empty()) {
            double below = sketch.countBelow(colMax);
            estimate = std::clamp<int64_t>(std::llround(
                query.getLo() <= colMin ? below : (double)reader->numValues() - below),
                std::max<int64_t>(1, summary->insideLower), possible);
          }
        }
        cost = std::min<int64_t>(estimate, reader->docsWithField());
        matchState = possible == 0 ? Query::MatchState::EMPTY
            : summary->insideLower > 0 ? Query::MatchState::NONEMPTY
                                     : Query::MatchState::UNKNOWN;
      }
      return targetPool.make<Supplier>(*this, targetPool, segment, *reader,
                                       summary, cost, matchState,
                                       allMatch, points, pointRanges,
                                       pointValueCount, postings);
    }

    Query::Scorer* createScorerImpl(MemPool& targetPool,
                                IndexReader::Segment& segment) override {
      auto* supplier = scorerSupplier(targetPool, segment);
      if (supplier == nullptr) return nullptr;
      Query::Demand demand = Query::Demand::fromLeadCost(
          std::numeric_limits<int64_t>::max());
      return supplier->resolve(
          targetPool, supplier->makePlanContext(demand))->build(targetPool);
    }

    Query::Scorer* createPointsScorerForTests(MemPool& targetPool,
                                              IndexReader::Segment& segment) {
      auto* supplier = columnSupplier(targetPool, segment, segmentInfo(segment));
      return supplier == nullptr ? nullptr
          : supplier->createPointsScorerForTests(targetPool);
    }

    Query::Scorer* createComplementScorerForTests(
        MemPool& targetPool, IndexReader::Segment& segment) {
      auto* supplier = columnSupplier(targetPool, segment, segmentInfo(segment));
      return supplier == nullptr ? nullptr
          : supplier->createComplementScorerForTests(targetPool);
    }

    // Test/benchmark baseline: the exact pre-change full block-decode scan.
    Query::Scorer* createFullScanScorerForTests(MemPool& targetPool,
                                                IndexReader::Segment& segment) {
      const auto* segInfo = segmentInfo(segment);
      const auto* bounds = segInfo ? segInfo->scalarBounds() : nullptr;
      if (!bounds) return nullptr;
      auto* reader = targetPool.make<IntColReader>(segment.postingsReader(), *segInfo);
      int64_t colMin = bounds->min;
      int64_t colMax = bounds->max;
      if (query.getHi() < query.getLo() || colMax < query.getLo()
          || query.getHi() < colMin) {
        return nullptr;
      }
      bool allMatch = query.covers(colMin, colMax);
      return targetPool.make<PredicateScorer<IntColReader::Iterator>>(
          *reader, query, allMatch, constantScore);
    }

    Query::Scorer* createZoneMapScorerForTests(MemPool& targetPool,
                                               IndexReader::Segment& segment,
                                               bool eager = true) {
      const auto* segInfo = segmentInfo(segment);
      const auto* bounds = segInfo ? segInfo->scalarBounds() : nullptr;
      if (!bounds) return nullptr;
      auto* reader = targetPool.make<IntColReader>(segment.postingsReader(), *segInfo);
      if (query.getHi() < query.getLo() || bounds->max < query.getLo()
          || query.getHi() < bounds->min) {
        return nullptr;
      }
      auto* plans = targetPool.make<BlockPlans>(targetPool, *reader, query);
      return targetPool.make<ZoneMapScorer>(
          targetPool, *reader, *plans, query,
          segment.maxDoc(), constantScore, eager);
    }

  };
};

} // namespace luxir
