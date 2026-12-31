// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

#include <boost/container/small_vector.hpp>
#include <boost/sort/spreadsort/integer_sort.hpp>

#include "luxir/query/PointsMaterialize.h"
#include "luxir/query/Query.h"
#include "luxir/reader/BKDReader.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/SharedPartRound.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/RequestControl.h"
#include "luxir/util/Once.h"

namespace luxir {

// A source whose column leaves bound their points (RangePointSource).
template <class PointSource>
concept ZonedPointSource = requires { PointSource::ZONE_POINTS; };

// With Zones, a walk of a column with one point per document settles each
// leaf by its zone first: it passes over leaves that cannot match and
// accepts leaves that match whole without reading them.
template <class PointSource, class Relation, class ColIter, bool Zones = false>
class BKDQueryScorer final : public Query::ConstantScorer {
  IntColReader& reader;
  ColIter iter;
  Relation relation;
  bool multi;
  int32_t docid = -1;
  // Zones only. The settled leaf ends before document rank leafEnd; selector
  // finds a rank's document, and is null when every document has a value.
  int32_t leafEnd = 0;
  bool leafInside = false;
  const screaming::BitSet::Selector* selector = nullptr;

  // Leaves a verified candidate may pass over: a lead with few candidates
  // must not pay for a walk over the zones between them.
  static constexpr int64_t VERIFY_LEAVES = 16;

  // The first document at or after the iterator's whose leaf can match, or
  // the first past maxLeaves that cannot, whose own leaf is left unsettled.
  LUXIR_INLINE int32_t settle(int32_t doc, int64_t maxLeaves = std::numeric_limits<int32_t>::max()) {
    if constexpr (Zones) {
      if (doc != PostingsReader::END && iter.rank() >= leafEnd) [[unlikely]] return settleLeaf(doc, maxLeaves);
    }
    return doc;
  }

  LUXIR_NOINLINE int32_t settleLeaf(int32_t doc, int64_t maxLeaves) {
    if constexpr (Zones) {
      const auto& leaves = reader.leafMeta();
      int64_t entered = iter.rank() / PointSource::ZONE_POINTS;
      for (int64_t leaf = entered; leaf < leaves.numLeafZones(); leaf++) {
        if (leaf - entered == maxLeaves) {
          leafInside = false;
          leafEnd = 0;
          return advanceToRank(leaf * PointSource::ZONE_POINTS);
        }
        auto zone = PointSource::zoneRelation(leaves, leaf, relation);
        if (zone == BKDRelation::OUTSIDE) {
          skipCount(SkipStats::rangeFieldLeavesSkipped);
          continue;
        }
        leafInside = zone == BKDRelation::INSIDE;
        if (leafInside) skipCount(SkipStats::rangeFieldLeavesAccepted);
        leafEnd = (int32_t)((leaf + 1) * PointSource::ZONE_POINTS);
        if (leaf == entered) return doc;
        return advanceToRank(leaf * PointSource::ZONE_POINTS);
      }
    }
    return PostingsReader::END;
  }

  int32_t advanceToRank(int64_t rank) {
    return iter.advance(selector == nullptr ? (int32_t)rank : selector->select((int32_t)rank));
  }

  bool pointMatches(std::pair<typename PointSource::PointTraits::Scalar,
                              typename PointSource::PointTraits::Scalar> point) const {
    return relation.matches(point.first, point.second);
  }

  bool valueMatches() {
    if (docid == PostingsReader::END) return false;
    if constexpr (Zones) {
      if (leafInside) return true;
    }
    if (!multi) return pointMatches(PointSource::docPoint(iter));
    auto [start, end] = PointSource::pointRanks(reader, iter.rank());
    for (int64_t rank = start; rank < end; rank++) {
      if (pointMatches(PointSource::pointAt(iter.values(), rank))) return true;
    }
    return false;
  }

public:
  BKDQueryScorer(IntColReader& reader, const Relation& relation,
                 float constantScore)
      : Query::ConstantScorer(constantScore), reader(reader), iter(reader),
        relation(relation), multi(!PointSource::onePointPerDoc(reader)) {}

  BKDQueryScorer(MemPool& pool, IntColReader& reader, const Relation& relation,
                 float constantScore) requires Zones
      : BKDQueryScorer(reader, relation, constantScore) {
    assert(!multi);
    if (const auto* docs = reader.docsReader().bitset()) {
      selector = pool.make<screaming::BitSet::Selector>(
          *docs, pool.make_span<int32_t>((size_t)docs->nBuckets + 1));
    }
  }

  int32_t approximationNext() override {
    docid = settle(iter.next());
    return docid;
  }
  int32_t approximationAdvance(int32_t target) override {
    docid = settle(iter.advance(target), VERIFY_LEAVES);
    return docid;
  }
  int32_t approximationDocId() override { return docid; }
  bool matches() override { return valueMatches(); }
  // A box test is two value compares; other relations scale it by their
  // average test. Multiple points increase the scorer's verification work.
  float matchCost() override {
    float point = (float)(PointSource::BOX_MATCH_COST
        * (1.0 + relation.pointCost().average / PointSource::BOX_TEST_POINTS));
    if (PointSource::onePointPerDoc(reader)) return point;
    int64_t docs = reader.docsWithField();
    return docs > 0 ? point * (float)PointSource::pointCount(reader) / (float)docs : point;
  }

  int32_t next() override {
    for (;;) {
      docid = settle(iter.next());
      if (docid == PostingsReader::END || valueMatches()) return docid;
    }
  }
  int32_t advance(int32_t target) override {
    assert(docid < target);
    docid = settle(iter.advance(target));
    while (docid != PostingsReader::END && !valueMatches()) {
      docid = settle(iter.next());
    }
    return docid;
  }
  int32_t docId() override { return docid; }
};

// Declares what a query over a field's two-dimensional points reads before it
// prices its arms: the points directories, or the column of a segment without
// points. Which leaves or values follow depends on those.
void declarePointReads(ReadDeclarer& reads, Query::PlanningContext& planning, std::string_view field);

// Leaves this close together are read and held as one run: a run costs a pin,
// and the source may read through a wider gap anyway.
inline uint64_t leafGapBytes(SegmentCore& core, field_parts::Slice leaves) {
  return std::max<uint64_t>(16 << 10, core.getFile(leaves.location.filenum())->readThroughBytes());
}

// Names the leaves of the runs, which are part of `leaves`.
template <class Reader>
field_parts::Slice leafRunSlice(const Reader& bkd, field_parts::Slice leaves, const typename Reader::LeafRun& run) {
  uint64_t start = bkd.leafFP(run.first);
  return leaves.subSlice(start, bkd.leafFP(run.end) - start);
}

// Calls use(reader) with a reader that holds the leaves an intersection with
// a relation that keeps these cells reads, or a count with crossingOnly, for
// the time of the call.
template <class Reader, class ReadAhead, class Use>
decltype(auto) withLeaves(const Reader& bkd, SegmentCore& core, field_parts::Slice leaves,
                          std::span<const typename Reader::LeafCells> cells, bool crossingOnly,
                          ReadAhead readAhead, Use use) {
  if (!bkd.readsOnDemand()) return use(bkd);
  auto* scope = currentReadScope();
  auto bind = [&](typename Reader::LeafRun& run) {
    if (run.data || !scope) return run.data != nullptr;
    try {
      auto slice = leafRunSlice(bkd, leaves, run);
      if (auto view = scope->tryPin(core.part(slice, PartKind::POINTS).whole())) run.data = view->data();
    } catch (...) {
      // Left to the demand read below, which reports the error.
    }
    return run.data != nullptr;
  };
  // Resident leaves need no choice.
  typename Reader::LeafRun whole{0, bkd.leafCount()};
  if (bind(whole)) return use(bkd.withLeaves({&whole, 1}));

  auto runs = bkd.leafRuns(cells, crossingOnly, leafGapBytes(core, leaves));
  bool held = true;
  for (auto& run : runs) held &= bind(run);
  if (!held) {
    if (scope) {
      readAhead(*scope);
      SharedPartRound round(*scope);
      for (const auto& run : runs) round.add(core, leafRunSlice(bkd, leaves, run), PartKind::POINTS);
      if (round.finish()) skipCount(SkipStats::pointPartRounds);
    }
    for (auto& run : runs) {
      if (!run.data) run.data = core.slice(leafRunSlice(bkd, leaves, run), PartKind::POINTS).data();
    }
  }
  return use(bkd.withLeaves(runs));
}

// Membership for a consumer expected to stop early: tests the column front to
// back, and once the documents read would have paid for it (scanLimit),
// completes the rest from the BKD. A misjudged stop so costs at most about
// twice the BKD alone.
template <class PointSource, class Relation>
class BKDPrefixFill final : public PointsMaterialize::PrefixFill {
  using Reader = typename PointSource::Reader;

  const Reader& bkd;
  SegmentCore& core;
  field_parts::Slice leaves;
  std::span<const typename Reader::LeafCells> cells;
  typename Reader::Scratch scratch;
  Relation relation;
  BKDQueryScorer<PointSource, Relation, IntColReader::Iterator> scan;
  int32_t scanLimit;

  void extend(int32_t end) override {
    if (end > scanLimit) {
      std::fill(bits.words + (filled >> 6),
                bits.words + FixedBitSet::sizeInWords(bits.size()), 0);
      skipCount(PointSource::bkdArms);
      withLeaves(bkd, core, leaves, cells, false, [](ReadScope&) {},
                 [&](const Reader& reader) { emitInto(reader, cells, relation, scratch, bits); });
      filled = bits.size();
      return;
    }
    std::fill(bits.words + (filled >> 6),
              bits.words + FixedBitSet::sizeInWords(end), 0);
    if (filled == 0) scan.approximationNext();
    for (int32_t doc = scan.approximationDocId(); doc < end; doc = scan.approximationNext()) {
      if (scan.matches()) bits.set(doc);
    }
    if (SkipStats::enabled) SkipStats::bkdPrefixScanDocs += end - filled;
    filled = end;
  }

public:
  BKDPrefixFill(FixedBitSet bits, IntColReader& column, const Reader& bkd,
                SegmentCore& core, field_parts::Slice leaves,
                std::span<const typename Reader::LeafCells> cells,
                typename Reader::Scratch scratch, const Relation& relation,
                int32_t scanLimit)
      : PrefixFill(bits), bkd(bkd), core(core), leaves(leaves), cells(cells),
        scratch(scratch), relation(relation), scan(column, relation, 0.0f), scanLimit(scanLimit) {}

  static void emitInto(const Reader& bkd, std::span<const typename Reader::LeafCells> cells,
                       const Relation& relation,
                       typename Reader::Scratch& scratch, FixedBitSet& bits) {
    bkd.intersect(cells, relation, scratch,
        [&bits](int32_t doc) { bits.set(doc); },
        [&bits](int32_t begin, int32_t end) {
          PointsMaterialize::setRun(bits, begin, end);
        },
        [&bits](int32_t wordIndex, uint64_t word) {
          bits.words[wordIndex] |= word;
        });
  }
};

template <class QueryType, class Relation>
class BKDQueryWeight final : public Query::Weight {
  using PointSource = typename QueryType::PointSource;
  using PointTraits = typename PointSource::PointTraits;
  using Reader = typename PointSource::Reader;
  using Unsigned = typename PointTraits::Unsigned;

  QueryType& query;
  IndexReader::FieldSegments segInfos;
  float constantScore;
  // Cached base images only (null elsewhere): the segments execution visits
  // read their directories in one shared round, then the leaves or column
  // values their arms need in another.
  IndexReader* cachedView = nullptr;
  Query::Context::ConsumerSegments cachedConsumers;
  OnceFlag directoriesBound;
  OnceFlag armPartsBound;
  // A page that may stop early reads the first segment it visits alone, and
  // shares rounds from the second on. The ordinal of that segment, once set.
  bool mayStop;
  std::atomic<int32_t> firstVisited{-1};

  // What an execution is about to read in one segment, from which the reads
  // of the others are predicted.
  struct ArmUse {
    int32_t ord;  // The segment asking.
    int32_t maxDoc;
    const Query::PlanContext* context = nullptr;  // Of a scorer, null for bulk production.
    int64_t prefixSpan = std::numeric_limits<int64_t>::max();
    bool count = false;  // An exact count, which reads only crossing leaves.
  };

  bool segmentInfo(IndexReader::Segment& segment, const DecodedFieldRecord*& info) const {
    info = segInfos.at((size_t)segment.ord);
    return info && info->numberColumn();
  }

public:
  BKDQueryWeight(Query::Context& context, QueryType& query, int32_t flags,
                 float constantScore)
      : Query::Weight(context, query, flags), query(query),
        constantScore(constantScore), mayStop((flags & Query::ALLOW_PRUNING) != 0) {
    traits |= IS_CONSTANT_SCORING;
    segInfos = context.topReader.field(query.getField());
    if (context.topReader.hasCachedBaseImages()) {
      cachedView = &context.topReader;
      cachedConsumers = context.consumers();
    }
  }

  // A BKD count can decode crossing leaves, so probes only report that level;
  // the walk belongs to execution after the supplier has been selected.
  Query::CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
    const DecodedFieldRecord* info = nullptr;
    if (query.isEmpty() || !segmentInfo(segment, info) || PointSource::pointCount(*info) == 0) {
      return {0, Query::CountHow::METADATA};
    }
    auto how = info->points() && PointSource::onePointPerDoc(*info)
        ? Query::CountHow::INDEX_WALK : Query::CountHow::ITERATE;
    auto shortcut = Query::countBound(segment, domain, info->docsWithField, how);
    if (shortcut.how == Query::CountHow::INDEX_WALK) shortcut.resolver = this;
    return shortcut;
  }

  class Supplier final : public Query::ScorerSupplier {
    enum class ScorerArm : uint8_t {
      SPARSE_VERIFY,
      BKD,
      SCAN,
      PREFIX_SCAN,
    };

    using PrefixFill = BKDPrefixFill<PointSource, Relation>;

    // The bulk product is the prefix scan's.
    struct PrefixScanState final : Query::ScorerSupplier::BulkBuildState {
      ArmUse use;
    };

    BKDQueryWeight& weight;
    MemPool& planPool;
    IndexReader::Segment& segment;
    const DecodedFieldRecord& info;
    // Null with a BKD: only the arms that test values open the column.
    IntColReader* column;
    const Reader* bkd;
    std::span<const typename Reader::LeafCells> cells;  // What the relation keeps.
    Relation relation;
    int64_t estimatedCost;
    uint64_t materializeUpperBound;
    // Points of the crossing leaves, which the traversal tests one by one.
    uint64_t crossingPoints;

    typename Reader::Scratch scratch(MemPool& pool) const {
      size_t size = bkd->maxPointsPerLeaf();
      return {pool.make_span<uint32_t>(size),
              pool.make_span<Unsigned>(size),
              pool.make_span<Unsigned>(size)};
    }

    bool onePointPerDoc() const { return PointSource::onePointPerDoc(info); }

    void addColumn(SharedPartRound& round) const { weight.addColumn(round, segment, info); }

    IntColReader& openColumn(MemPool& pool, const ArmUse& use) const {
      if (column != nullptr) return *column;
      if (weight.cachedView) {
        if (auto* scope = currentReadScope()) {
          SharedPartRound held(*scope);
          addColumn(held);
          if (held.misses()) {
            weight.readAhead(*scope, use);
            SharedPartRound round(*scope);
            addColumn(round);
            if (round.finish()) skipCount(SkipStats::pointPartRounds);
          }
        }
      }
      return *PointSource::openColumn(pool, segment.postingsReader(), info, QueryType::QUERY_NAME);
    }

    // Calls use(reader) while the leaves it reads are held.
    template <class Use>
    decltype(auto) withLeaves(const ArmUse& armUse, Use use) const {
      return luxir::withLeaves(*bkd, segment.segmentCore(), info.points()->leaves(), cells, armUse.count,
                               [&](ReadScope& scope) { weight.readAhead(scope, armUse); }, use);
    }

    PointsMaterialize::Materialized materialize(MemPool& pool, const ArmUse& use) const {
      assert(bkd != nullptr);
      return withLeaves(use, [&](const Reader& held) { return materialize(pool, held); });
    }

    PointsMaterialize::Materialized materialize(MemPool& pool, const Reader& held) const {
      typename Reader::Scratch leafScratch = scratch(pool);
      if (PointsMaterialize::useBitset((uint64_t)estimatedCost,
                                       segment.maxDoc())) {
        auto words = pool.make_span<uint64_t>(
            FixedBitSet::sizeInWords(segment.maxDoc()));
        std::fill(words.begin(), words.end(), 0);
        FixedBitSet bits(words.data(), segment.maxDoc());
        PrefixFill::emitInto(held, cells, relation, leafScratch, bits);
        return {{}, words.data()};
      }

      // The estimate half-charges crossing leaves and cannot safely size the
      // array. upperBound charges every crossing point and is emission-safe.
      auto docs = pool.make_span<int32_t>((size_t)materializeUpperBound);
      size_t size = 0;
      auto addDoc = [&docs, &size](int32_t doc) { docs[size++] = doc; };
      held.intersect(cells, relation, leafScratch, addDoc,
          [&addDoc](int32_t begin, int32_t end) {
            for (int32_t doc = begin; doc < end; doc++) addDoc(doc);
          },
          [&addDoc](int32_t wordIndex, uint64_t word) {
            while (word != 0) {
              addDoc(wordIndex * 64 + (int32_t)std::countr_zero(word));
              word &= word - 1;
            }
          });
      assert(size <= materializeUpperBound);
      auto used = docs.first(size);
      // BKD output is sorted only within leaves.
      boost::sort::spreadsort::integer_sort(used.begin(), used.end());
      if (!onePointPerDoc()) {
        size = (size_t)(std::unique(used.begin(), used.end()) - used.begin());
      }
      return {docs.first(size), nullptr};
    }

    // Producing the box's BKD membership: its matches into a bitset or a
    // sorted array, plus the point tests of crossing leaves. It charges the
    // estimate capped at the documents with a value; a multivalued box's BKD
    // emits each matching point.
    double bkdPrice() const {
      return PointsMaterialize::price((uint64_t)estimatedCost, segment.maxDoc())
          + (PointSource::CROSSING_POINTS + relation.pointCost().exact) * (double)crossingPoints;
    }

    // The documents a front-to-back column scan tests for the BKD's price.
    int32_t prefixScanLimit() const {
      double docPrice = (PointsMaterialize::SCAN_POINTS + relation.pointCost().average)
          * (double)PointSource::pointCount(info) / std::max(1, segment.maxDoc());
      double docs = bkdPrice() / docPrice;
      return docs >= segment.maxDoc() ? segment.maxDoc()
          : (int32_t)docs / PrefixFill::STEP * PrefixFill::STEP;
    }

    // Scan ahead of a consumer that stops well inside what the BKD would cost.
    // Only in place of the bitset, whose windows the scan reproduces; a sparse
    // result's array is cheap.
    bool scansPrefix(int64_t prefixSpan) const {
      return bkd != nullptr && prefixSpan < segment.maxDoc()
          && PointsMaterialize::useBitset((uint64_t)estimatedCost, segment.maxDoc())
          && prefixSpan <= prefixScanLimit() / 2;
    }

    PrefixFill* prefixFill(MemPool& pool, const ArmUse& use) const {
      skipCount(PointSource::scanArms);
      auto& values = openColumn(pool, use);
      auto words = pool.make_span<uint64_t>(FixedBitSet::sizeInWords(segment.maxDoc()));
      return pool.make<PrefixFill>(
          FixedBitSet(words.data(), segment.maxDoc()), values, *bkd, segment.segmentCore(),
          info.points()->leaves(), cells, scratch(pool), relation, prefixScanLimit());
    }

    // Verifying a candidate costs a column check plus the relation's average
    // test extra. The arm comparison uses this flat price for multivalued fields.
    double verifyPoints() const {
      return PointSource::VERIFY_POINTS + relation.pointCost().average;
    }

    // Verify or produce the BKD. A consumer that fills windows over an
    // explicit exposure (its candidates there), or that supplies the
    // candidates it expects to reach the box (a pull conjunction's demands),
    // gets the point emission comparison a numeric range makes: verifying
    // those candidates plus the work producing would spare it, against
    // producing. Under an exposure a verifying box, which cannot fill
    // windows, also turns the consumer away from its window plan. The verify
    // price comes from the source, independently of matchCost(). Elsewhere
    // it verifies for a lead sparser than its matches.
    ScorerArm selectScorerArm(const Query::PlanContext& context) const {
      const Query::Demand& demand = context.demand;
      bool exposure = fillsExposedWindows(context);
      if (bkd != nullptr && (exposure || demand.expectedCandidates >= 0)) {
        double candidates = exposure ? (double)demand.candidates
            : std::min(demand.expectedCandidates, (double)info.docsWithField);
        return PointsMaterialize::verifyPrice(candidates, demand, verifyPoints())
                <= bkdPrice()
            ? ScorerArm::SPARSE_VERIFY : ScorerArm::BKD;
      }
      if (demand.candidates < estimatedCost) return ScorerArm::SPARSE_VERIFY;
      if (scansPrefix(context.prefixSpan)) return ScorerArm::PREFIX_SCAN;
      return bkd != nullptr ? ScorerArm::BKD : ScorerArm::SCAN;
    }

    static Query::ScorerShape shapeFor(ScorerArm arm,
                                       std::optional<double> checkPrice) {
      bool bkdArm = arm == ScorerArm::BKD || arm == ScorerArm::PREFIX_SCAN;
      return {
        .matchState = Query::MatchState::NONEMPTY,
        .directKind = Query::DirectScorerKind::OTHER,
        .reportedTwoPhase = bkdArm
            ? Query::ReportedTwoPhase::NO
            : Query::ReportedTwoPhase::YES,
        .windowFillClause = bkdArm
            ? Query::ClauseShape::DIRECT
            : Query::ClauseShape::NONE,
        .termDisjunctionClause = Query::ClauseShape::NONE,
        .termConjunctionClause = Query::ClauseShape::NONE,
        .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
        .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
        .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
        // Candidate consumption requires a bounded verifier before opting in.
        .membershipConsumption = Query::MembershipConsumption::WINDOWS,
        // The sparse verifier's check of one point; scans do not quote.
        .verificationPoints = arm == ScorerArm::SPARSE_VERIFY
            ? checkPrice : std::nullopt,
      };
    }

    // Whether the estimate counts the leaves a scan enters.
    bool zoned() const {
      if constexpr (ZonedPointSource<PointSource>) {
        return bkd == nullptr && onePointPerDoc();
      }
      return false;
    }

    // A walk by zones checks for the end of a leaf at each document, which
    // costs a few percent when no leaf is settled, as in random order. The
    // estimate shows the leaves passed over; when it shows few, a full scan
    // also looks for leaves that match whole. That reads every zone, too much
    // for a verifier of few candidates.
    bool useZones(ScorerArm arm) const {
      if constexpr (ZonedPointSource<PointSource>) {
        if (!zoned()) return false;
        if (estimatedCost <= info.docsWithField / 8 * 7) return true;
        if (arm != ScorerArm::SCAN) return false;
        const auto& leaves = column->leafMeta();
        int64_t count = leaves.numLeafZones();
        int64_t needed = std::max<int64_t>(count / 16, 1);
        for (int64_t leaf = 0; leaf < count && needed > 0; leaf++) {
          needed -= PointSource::zoneRelation(leaves, leaf, relation) != BKDRelation::CROSSES;
        }
        return needed == 0;
      }
      return false;
    }

    template <class ColIter>
    Query::Scorer* columnScorer(MemPool& targetPool, ScorerArm arm, const ArmUse& use) const {
      auto& reader = openColumn(targetPool, use);
      if constexpr (ZonedPointSource<PointSource>) {
        if (useZones(arm)) {
          return targetPool.make<BKDQueryScorer<PointSource, Relation, ColIter, true>>(
              targetPool, reader, relation, weight.constantScore);
        }
      }
      return targetPool.make<BKDQueryScorer<PointSource, Relation, ColIter>>(
          reader, relation, weight.constantScore);
    }

    Query::Scorer* buildScorer(
        MemPool& targetPool, ScorerArm arm, const Query::PlanContext& context) const {
      ArmUse use{.ord = segment.ord, .maxDoc = segment.maxDoc(), .context = &context, .prefixSpan = context.prefixSpan};
      switch (arm) {
        case ScorerArm::SPARSE_VERIFY:
          skipCount(PointSource::sparseVerifyArms);
          return columnScorer<IntColReader::SparseIterator>(targetPool, arm, use);
        case ScorerArm::BKD:
          skipCount(PointSource::bkdArms);
          return PointsMaterialize::scorerFor(
              targetPool, materialize(targetPool, use), segment.maxDoc(),
              weight.constantScore);
        case ScorerArm::SCAN:
          skipCount(PointSource::scanArms);
          return columnScorer<IntColReader::Iterator>(targetPool, arm, use);
        case ScorerArm::PREFIX_SCAN:
          return targetPool.make<PointsMaterialize::PointsPrefixScorer>(
              *prefixFill(targetPool, use), weight.constantScore);
      }
      std::unreachable();
    }

    class Plan final : public Query::ScorerPlan {
      Supplier& supplier;
      ScorerArm arm;

    protected:
      Query::Scorer* buildScorer(MemPool& targetPool) override {
        return supplier.buildScorer(targetPool, arm, this->context());
      }

    public:
      Plan(Supplier& supplier, const Query::PlanContext& planContext,
           const Query::ScorerShape& shape, int64_t cost, ScorerArm arm)
        : Query::ScorerPlan(planContext, shape, cost),
          supplier(supplier), arm(arm) {}
    };

  public:
    Supplier(BKDQueryWeight& weight, MemPool& planPool,
             IndexReader::Segment& segment,
             const DecodedFieldRecord& info, IntColReader* column, const Reader* bkd,
             std::span<const typename Reader::LeafCells> cells, typename Reader::EstimateResult estimate)
        : weight(weight), planPool(planPool), segment(segment),
          info(info), column(column), bkd(bkd), cells(cells),
          relation(weight.query.makeRelation()),
          estimatedCost((int64_t)std::min<uint64_t>(
              estimate.estimatedCount, (uint64_t)info.docsWithField)),
          materializeUpperBound(estimate.upperBound),
          crossingPoints(estimate.crossingPoints) {}

    int64_t cost() override { return estimatedCost; }

    // Adds what this segment reads if it is executed as another segment is
    // about to be, with that segment's demand in proportion.
    void addPredicted(SharedPartRound& round, const ArmUse& use) const {
      ScorerArm arm = ScorerArm::BKD;
      if (use.context != nullptr) {
        auto context = *use.context;
        double share = (double)segment.maxDoc() / std::max(1, use.maxDoc);
        auto scale = [share](int64_t& docs) {
          if (docs != std::numeric_limits<int64_t>::max()) docs = (int64_t)((double)docs * share);
        };
        scale(context.demand.candidates);
        scale(context.demand.span);
        scale(context.expectedSpan);
        if (context.demand.expectedCandidates >= 0) context.demand.expectedCandidates *= share;
        context.demand.sparedWork *= share;
        arm = selectScorerArm(context);
      } else if (scansPrefix(use.prefixSpan)) {
        arm = ScorerArm::PREFIX_SCAN;
      }
      if (arm != ScorerArm::BKD) return addColumn(round);
      auto& core = segment.segmentCore();
      auto leaves = info.points()->leaves();
      bool count = use.count && onePointPerDoc() && !segment.hasDeletes();
      for (const auto& run : bkd->leafRuns(cells, count, leafGapBytes(core, leaves))) {
        round.add(core, leafRunSlice(*bkd, leaves, run), PartKind::POINTS);
      }
    }

    // The sparse verifier quotes its check when the relation's price is
    // measured and the source guarantees one point per populated document.
    std::optional<double> checkPrice() const {
      if (!onePointPerDoc() || !relation.pointCost().quoted) return std::nullopt;
      return verifyPoints();
    }

    Query::ScorerShape describeScorer(
        const Query::PlanContext& buildContext) const override {
      return shapeFor(selectScorerArm(buildContext), checkPrice());
    }

    Query::UnresolvedSupplierCause unresolvedScorerCause(
        const Query::PlanContext& buildContext) const override {
      unused(buildContext);
      return Query::UnresolvedSupplierCause::NONE;
    }

    Query::ScorerPlan* resolve(
        MemPool& planPool,
        const Query::PlanContext& planContext) override {
      ScorerArm arm = selectScorerArm(planContext);
      // Verifying and scanning arms iterate every document with a value,
      // except a scan by zones, whose estimate is the leaves it enters.
      int64_t iterated = arm == ScorerArm::BKD || arm == ScorerArm::PREFIX_SCAN
              || (arm == ScorerArm::SCAN && zoned()) ? cost()
          : std::max(cost(), (int64_t)info.docsWithField);
      return planPool.make<Plan>(
          *this, planContext, shapeFor(arm, checkPrice()), iterated, arm);
    }

    BulkPlan planBulk(
        BulkUse use, const BulkScorerContext& bulkContext) override {
      unused(use);
      if (bulkContext.requireConstantCount) {
        auto shortcut = weight.countShortcut(segment, nullptr);
        if (shortcut.how == Query::CountHow::METADATA) {
          return {BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
                  BulkAnswer::NO, nullptr, shortcut.maxMatches};
        }
        if (shortcut.how != Query::CountHow::INDEX_WALK) {
          return {
            BulkAnswer::NO, BulkAnswer::NO, BulkAnswer::NO,
            BulkAnswer::NO,
          };
        }
        assert(bkd != nullptr && onePointPerDoc() && !segment.hasDeletes());
        size_t size = bkd->maxPointsPerLeaf();
        typename Reader::Scratch countScratch{
          {}, planPool.make_span<Unsigned>(size),
          planPool.make_span<Unsigned>(size),
        };
        ArmUse countUse{.ord = segment.ord, .maxDoc = segment.maxDoc(), .count = true};
        int64_t exact = withLeaves(countUse, [&](const Reader& held) {
          return (int64_t)held.countIntersect(cells, relation, countScratch).exactCount;
        });
        return {
          BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
          BulkAnswer::NO, nullptr, exact,
        };
      }
      bool available = bkd != nullptr
          && !bulkContext.requireFilterConsumption;
      PrefixScanState* prefixScan = nullptr;
      if (available && scansPrefix(bulkContext.prefixSpan)) {
        prefixScan = planPool.make<PrefixScanState>();
        prefixScan->owner = this;
        prefixScan->use = {.ord = segment.ord, .maxDoc = segment.maxDoc(), .prefixSpan = bulkContext.prefixSpan};
      }
      return {
        available ? BulkAnswer::YES : BulkAnswer::NO,
        available ? BulkAnswer::YES : BulkAnswer::NO,
        BulkAnswer::NO,
        BulkAnswer::NO,
        prefixScan,
      };
    }

    BulkScorer* buildBulk(
        MemPool& targetPool, const BulkPlan& plan) override {
      assert(plan.available == BulkAnswer::YES);
      assert(!plan.hasConstantCount());
      assert(bkd != nullptr);
      if (bkd == nullptr) return nullptr;
      if (plan.buildState != nullptr) {
        assert(plan.buildState->owner == this);
        auto* fill = prefixFill(targetPool, static_cast<const PrefixScanState*>(plan.buildState)->use);
        return targetPool.make<PointsMaterialize::PointsBitBulkScorer>(
            targetPool, fill->bitSet(), weight.constantScore, fill);
      }
      skipCount(PointSource::bkdArms);
      return PointsMaterialize::bulkFor(
          targetPool, materialize(targetPool, ArmUse{.ord = segment.ord, .maxDoc = segment.maxDoc()}), segment.maxDoc(),
          weight.constantScore);
    }
  };

private:
  void addColumn(SharedPartRound& round, IndexReader::Segment& segment, const DecodedFieldRecord& info) const {
    auto& postings = segment.postingsReader();
    auto& core = postings.core();
    const auto& column = *info.numberColumn();
    if (info.docsWithField != postings.maxDoc()) round.add(core, info.docsBitmap(), PartKind::DOCS_BITMAP);
    round.add(core, column.blocks(), PartKind::COLUMN);
    round.add(core, column.index(), PartKind::COLUMN_INDEX);
    if (auto ranks = info.endValueRanks()) round.add(core, ranks, PartKind::COLUMN_INDEX);
  }

  // Runs one round for add(round, segment, info) over the segments execution
  // visits, once per flag. Waits until the root's proof settles which those
  // are, so a pruned segment reads nothing. Best effort: each segment still
  // reads its own parts on demand.
  template <class Add>
  void sharedRound(OnceFlag& bound, ReadScope& scope, Add add) {
    if (!cachedConsumers.settled()) return;
    callOnce(bound, [&] {
      if (auto* caller = currentReadFrame.caller) caller->check();
      try {
        SharedPartRound round(scope);
        for (auto& segment : cachedView->segments()) {
          const DecodedFieldRecord* info = nullptr;
          if (!cachedConsumers.includes((size_t)segment.ord) || !segmentInfo(segment, info)) continue;
          add(round, segment, *info);
        }
        if (round.finish()) skipCount(SkipStats::pointPartRounds);
      } catch (const RequestInterrupted&) {
        throw;
      } catch (...) {
      }
    });
  }

  bool readsAlone(int32_t ord) {
    if (!mayStop) return false;
    int32_t first = -1;
    return firstVisited.compare_exchange_strong(first, ord) || first == ord;
  }

  // The parts suppliers price from: the points directory, or the whole column
  // where the field has no points.
  void bindDirectories() {
    auto* scope = currentReadScope();
    if (!scope) return;
    sharedRound(directoriesBound, *scope, [&](SharedPartRound& round, IndexReader::Segment& segment,
                                              const DecodedFieldRecord& info) {
      if (!info.points()) return addColumn(round, segment, info);
      round.add(segment.segmentCore(), info.pointsDirectory(), PartKind::POINTS_INDEX);
    });
  }

  // On the first miss of a leaf or column value, reads what every segment is
  // expected to need. A consumer that expects to stop within this segment
  // reads no other.
  void readAhead(ReadScope& scope, const ArmUse& use) {
    if (use.prefixSpan < use.maxDoc || readsAlone(use.ord)) return;
    sharedRound(armPartsBound, scope, [&](SharedPartRound& round, IndexReader::Segment& segment,
                                          const DecodedFieldRecord& info) {
      if (!info.points()) return;
      auto scratch = MemPool::threadLocalPoolGuard();
      if (auto* supplier = pointsSupplier(scratch.pool(), segment, info)) supplier->addPredicted(round, use);
    });
  }

  // Null when no leaf can match.
  Supplier* pointsSupplier(MemPool& targetPool, IndexReader::Segment& segment, const DecodedFieldRecord& info) {
    auto* bkd = targetPool.make<Reader>(segment.postingsReader(), info, BKDLeaves::ON_DEMAND);
    boost::container::small_vector<typename Reader::LeafCells, 64> cells;
    auto estimate = bkd->estimateIntersect(query.makeRelation(), [&](const auto& cell) { cells.push_back(cell); });
    if (estimate.upperBound == 0) return nullptr;
    auto kept = targetPool.copy_span(std::span(cells.data(), cells.size()));
    return targetPool.make<Supplier>(*this, targetPool, segment, info, nullptr, bkd, kept, estimate);
  }

public:

  Query::ScorerSupplier* scorerSupplierImpl(
      MemPool& targetPool, IndexReader::Segment& segment,
      Query::SupplierExecutionMode executionMode) override {
    unused(executionMode);
    if (query.isEmpty()) return nullptr;
    const DecodedFieldRecord* info = nullptr;
    if (!segmentInfo(segment, info)) return nullptr;
    PointSource::checkField(*info, QueryType::QUERY_NAME);
    if (PointSource::pointCount(*info) == 0) return nullptr;
    if (cachedView && !readsAlone(segment.ord)) bindDirectories();
    if (info->points()) return pointsSupplier(targetPool, segment, *info);
    auto* column = PointSource::openColumn(
        targetPool, segment.postingsReader(), *info, QueryType::QUERY_NAME);
    typename Reader::EstimateResult estimate{
        (uint64_t)info->docsWithField, PointSource::pointCount(*info)};
    if constexpr (ZonedPointSource<PointSource>) {
      if (PointSource::onePointPerDoc(*info)) {
        uint64_t points = PointSource::zonePoints(column->leafMeta(), query.makeRelation());
        if (points == 0) return nullptr;
        estimate = {points, points};
      }
    }
    return targetPool.make<Supplier>(
        *this, targetPool, segment, *info, column, nullptr,
        std::span<const typename Reader::LeafCells>(), estimate);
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

  // Test and benchmark baseline that bypasses the BKD.
  Query::Scorer* createScanScorerForTests(
      MemPool& targetPool, IndexReader::Segment& segment) {
    if (query.isEmpty()) return nullptr;
    const DecodedFieldRecord* info = nullptr;
    if (!segmentInfo(segment, info)) return nullptr;
    auto* reader = PointSource::openColumn(
        targetPool, segment.postingsReader(), *info, QueryType::QUERY_NAME);
    if (PointSource::pointCount(*reader) == 0) return nullptr;
    Relation relation = query.makeRelation();
    return targetPool.make<BKDQueryScorer<PointSource, Relation, IntColReader::Iterator>>(
        *reader, relation, constantScore);
  }

};

} // namespace luxir
