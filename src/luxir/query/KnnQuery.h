// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <faiss/Index.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVF.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/MetricType.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/RaBitQUtils.h>
#include <faiss/utils/distances.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <boost/unordered/unordered_flat_set.hpp>

#include "Query.h"
#include "KnnIntervalCollector.h"
#include "KnnPlanner.h"
#include "RaBitQScorer.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/reader/AuxReader.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/reader/ReaderErrors.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ShortReadScope.h"
#include "luxir/reader/ColumnShape.h"
#include "luxir/reader/OwnershipMapper.h"
#include "luxir/search/OwnershipRelation.h"
#include "luxir/reader/RowReadAhead.h"
#include "luxir/reader/VectorAuxReader.h"
#include "luxir/reader/VectorReader.h"
#include "luxir/query/VectorEngine.h"
#include "luxir/query/VectorScorer.h"
#include "luxir/search/DocSet.h"
#include "luxir/search/Collapse.h"
#include "luxir/util/AtomicMerger.h"
#include "luxir/util/heap.h"
#include "luxir/util/log.h"
#include "luxir/util/screaming.h"
#include "luxir/util/thread.h"

namespace luxir {

/// The documents one named kNN clause selected while its result list ran,
/// kept for _matched_queries_ (NamedQueries) in place of a second search. Only
/// a prepare whose context asks (PrepareContext::keepSelections, the list's
/// own query) records; facet domain variants and other passes do not. A list
/// prepared once per parent bucket records each bucket's selection, so the
/// kept set is their union. Scores are raw similarities, before any boost.
class KnnSelection {
public:
  struct Hit {
    int32_t doc;
    float score;
  };

private:
  mutable std::mutex mutex;
  std::vector<std::vector<Hit>> perSegment;  // each sorted by doc
  bool kept = false;

public:
  // `hits` carry segOrd, docId and score; any order.
  template <typename DocHits>
  void record(const DocHits& hits, size_t segments) {
    std::lock_guard lock(mutex);
    kept = true;
    if (perSegment.size() < segments) perSegment.resize(segments);
    for (const auto& hit : hits) perSegment[(size_t)hit.segOrd].push_back({hit.docId, hit.score});
    for (auto& docs : perSegment) {
      std::ranges::sort(docs, {}, &Hit::doc);
      auto dups = std::ranges::unique(docs, {}, &Hit::doc);
      docs.erase(dups.begin(), dups.end());
    }
  }

  bool wasKept() const {
    std::lock_guard lock(mutex);
    return kept;
  }

  // The raw score of `doc` when the clause selected it.
  std::optional<float> find(int32_t segment, int32_t doc) const {
    std::lock_guard lock(mutex);
    if ((size_t)segment >= perSegment.size()) return std::nullopt;
    const auto& docs = perSegment[(size_t)segment];
    auto it = std::ranges::lower_bound(docs, doc, {}, &Hit::doc);
    if (it == docs.end() || it->doc != doc) return std::nullopt;
    return it->score;
  }
};

/// kNN query against a vector field.
///
/// Execution model: kNN is globally bounded, so search materializes once during
/// the query preparation phase (Weight::prepare), then scores replay from
/// per-segment hit arrays.  prepare() runs four stages:
///
///   1. Resolve per segment: field info, valueRank->docId resolver (SegV2D),
///      vector counts, and the "vec.<field>" overlay aux reader if present.
///   2. Build one engine slot per segment behind the VectorEngine seam:
///      SegmentFlatColumnVectorEngine (exact brute-force over the mmapped
///      column - the default and the below-IVF-threshold fallback) or
///      SegmentIvfScanner (IVF+RaBitQ or IVF+PQ aux, approximate).  All slots are
///      wrapped in one CompositeVectorEngine, which owns global IVF list
///      allocation across segments (see its class comment).
///   3. WIDEN: satisfy the bounded channel's document budget and reach k
///      distinct units. DEPTH uses a fresh bounded cut; BREADTH carries
///      interval records and witnesses into newly selected lists. Shared
///      floors span chunks and segments, with a barrier between rounds.
///   4. REFINE: read distinct-unit seeds and mandatory bounded candidates,
///      then the remaining competitive interval values. Both read sets are
///      ordered by segment/value rank and reuse exact scores. Collapse to
///      exact unit representatives and materialize per-segment hit arrays.
///
/// Request knobs (see KnnQuery message in luxir_types.proto for the wire
/// contract): k = selected units to return (docs by default, groups with a
/// resolved collapse key); ivf.nprobe = merge-stable IVF effort (lists
/// to probe as if the field were ONE IVF index with nlist=sqrt(live vectors) -
/// explicit pins the effort, 0 adapts and auto-deepens); ivf.min_scan_fraction
/// = optional floor on the internal scan fraction; refine_candidates = pinned
/// approximate pool size (host-side, engine-agnostic); exact = bypass ANN
/// entirely (column scan contract).
///
/// The active query domain is pushed into the engine as the COMPLETE
/// eligibility predicate: per the PrepareContext contract it is already
/// live-filtered (liveDocs intersected with any enclosing filter clauses),
/// and a null domain admits every row of the segment.  The column engine
/// checks it directly while scanning docs. IVF scans use a cached rank-space
/// liveness bitmap for liveDocs, and either resolve ranks or probe a folded
/// rank bitmap for a filtered domain. A null domain needs no eligibility test.
///
/// Multi-valued vector fields are supported via the segment's persisted
/// valueRank->docId column (VectorReader::docForVectorRank).  The exact column
/// engine collapses a doc's vectors while scanning and returns one best vector
/// per doc.  Approximate aux engines return vector candidates instead; the
/// host pools them and the terminal refine collapses. Bounded selection is
/// best-effort at maxKnnCandidates; intervals use the request-memory ceiling.
class KnnQuery final : public luxir::Query {
  std::string_view field;
  const VectorFieldType& fieldType;
  std::span<const float> queryVec;
  int32_t k;
  int32_t nprobe;
  int32_t refineCandidates;
  float minScanFraction;
  bool exact;
  const CollapsePlan* groups;
  std::string_view resultPath, sourcePath;
  OwnershipRelation* relation;

  bool sameGroups(const KnnQuery& other) const {
    if ((groups == nullptr) != (other.groups == nullptr)) return false;
    if (groups == nullptr) return true;
    if (groups->missing != other.groups->missing || groups->fields.size() != other.groups->fields.size()) return false;
    for (size_t i = 0; i < groups->fields.size(); i++) {
      if (groups->fields[i].name != other.groups->fields[i].name
          || groups->fields[i].type != other.groups->fields[i].type) return false;
    }
    return true;
  }

  // Minimum similarity in the metric's own space (see similarityScoreFloor).
  std::optional<float> similarity;

  void validateKnnLogical() const {
    if (!fieldType.knnSearchable()) {
      throw std::runtime_error(std::format(
          "KnnQuery on vector field '{}' without a metric", field));
    }
    // The parser enforces the field's input contract and cuts the query to
    // its stored prefix.
    assert(fieldType.storedDims() == 0 || (int32_t)queryVec.size() == fieldType.storedDims());
    assert(std::ranges::all_of(queryVec, [](float x) { return std::isfinite(x); }));
  }

public:
  /// One IVF list in a segment's centroid ranking.
  struct CoarseEntry {
    float dist;
    faiss::idx_t listId;
  };

  /// A segment's query-to-centroid ranking, ordered lazily: entries[0,
  /// ranked) are final, the rest are unordered.  The order is the total
  /// order FAISS's flat-quantizer search with k = nlist produces (heap
  /// reorder on (distance, id)): ascending (dist, listId) for L2,
  /// descending (dist, listId) for inner product.  It is total, so the
  /// prefix is the same however far ranking has advanced, and the lazy
  /// selection is bit-identical to a full sort.
  struct CoarseRanking {
    std::vector<CoarseEntry> entries;
    size_t ranked = 0;
    bool similarity = false;

    bool before(const CoarseEntry& a, const CoarseEntry& b) const noexcept {
      if (a.dist != b.dist) return similarity ? a.dist > b.dist : a.dist < b.dist;
      return similarity ? a.listId > b.listId : a.listId < b.listId;
    }

    /// Make entries[0, need) final.  Each extension at least doubles the
    /// ranked prefix (nth_element on the rest, then sort the new chunk), so
    /// a query that consumes r of n lists pays O(n log(r) + r log r)
    /// instead of a full O(n log n) sort.
    void rankThrough(size_t need) {
      if (need <= ranked) return;
      size_t n = entries.size();
      size_t end = std::min(n, std::max(need, ranked + std::max(ranked, (size_t)32)));
      auto cmp = [this](const CoarseEntry& a, const CoarseEntry& b) { return before(a, b); };
      auto first = entries.begin() + (std::ptrdiff_t)ranked;
      auto last = entries.begin() + (std::ptrdiff_t)end;
      if (end < n) std::nth_element(first, last, entries.end(), cmp);
      std::sort(first, last, cmp);
      ranked = end;
    }

    /// Whether `cursor` is a list of the ranking; ranks through it if so.
    bool valid(size_t cursor) {
      if (cursor >= entries.size()) return false;
      rankThrough(cursor + 1);
      return true;
    }
  };

  /// FAISS's flat search takes a separate (BLAS) distance path for very
  /// large databases (faiss::knn_L2sqr's database-parallel mode, at 10000+
  /// vectors); at or above this many lists rankCentroids defers to the
  /// quantizer's own full search so the distances stay bit-identical.
  static constexpr int64_t LAZY_COARSE_MAX_LISTS = 10000;

  /// Rank every IVF list of `ivf` for `query` (already in index space).
  /// For a flat L2 / inner-product quantizer (what the builder makes),
  /// computes each centroid distance with the same kernels FAISS's
  /// sequential flat search uses and leaves the order to rankThrough();
  /// lists FAISS's heap would never admit (non-finite or NaN distances)
  /// are dropped.  Any other quantizer uses one fully ranked search.
  static CoarseRanking rankCentroids(const faiss::IndexIVF& ivf, const float* query) {
    CoarseRanking out;
    out.similarity = faiss::is_similarity_metric(ivf.metric_type);
    auto* flat = dynamic_cast<const faiss::IndexFlat*>(ivf.quantizer);
    size_t nlist = ivf.nlist;
    size_t d = (size_t)ivf.d;
    bool lazy = flat != nullptr && (size_t)flat->ntotal == nlist
      && (int64_t)nlist < LAZY_COARSE_MAX_LISTS
      && flat->metric_type == ivf.metric_type
      && (flat->metric_type == faiss::METRIC_L2 || flat->metric_type == faiss::METRIC_INNER_PRODUCT);
    if (lazy) {
      const float* xb = flat->get_xb();
      out.entries.reserve(nlist);
      for (size_t j = 0; j < nlist; j++) {
        const float* c = xb + j * d;
        if (out.similarity) {
          float ip = faiss::fvec_inner_product(query, c, d);
          if (ip > std::numeric_limits<float>::lowest()) out.entries.push_back({ip, (faiss::idx_t)j});
        } else {
          float l2 = faiss::fvec_L2sqr(query, c, d);
          if (l2 < std::numeric_limits<float>::max()) out.entries.push_back({l2, (faiss::idx_t)j});
        }
      }
      return out;
    }
    std::vector<faiss::idx_t> ids(nlist, (faiss::idx_t)-1);
    std::vector<float> dists(nlist, 0.0f);
    ivf.quantizer->search(1, query, (faiss::idx_t)nlist, dists.data(), ids.data());
    out.entries.reserve(nlist);
    for (size_t j = 0; j < nlist; j++) {
      if (ids[j] >= 0) out.entries.push_back({dists[j], ids[j]});
    }
    out.ranked = out.entries.size();
    return out;
  }

  /// One result hit within a segment.  docId is the local docRank within the
  /// segment; score is converted to "higher is better" regardless of vector
  /// metric (see scoreFromDist).
  struct Hit {
    int32_t docId;
    float score;
  };

  struct CompletionEvent {
    int32_t segment;
    int64_t round;
    const char* reason;
    double exact, marginal, cumulative;
    int64_t entries, ivfRounds;
  };
  struct Stats {
    std::atomic<int64_t> lists{0}, vectors{0}, bytes{0}, rounds{0};
    // Selector-passing codes, including those rejected by the 1-bit gate;
    // codesVisited counts physical list entries, including depth rescans.
    std::atomic<int64_t> scanned{0}, extraBitEvaluations{0}, gateRejections{0}, codesVisited{0};
    std::atomic<int64_t> retainedPeak{0}, retainedTerminal{0}, seedReads{0}, remainingReads{0};
    // One diagnostic per final query-wide interval floor, across all rounds
    // and segments. Shortfall counts missing distinct exact supporting units.
    std::atomic<int64_t> unsupportedFloors{0}, unsupportedFloorShortfall{0};
    // Flat search work; excludes metadata counting and terminal rereads.
    std::atomic<int64_t> domainDocsVisited{0}, domainProbes{0}, vectorsScored{0};
    std::atomic<int64_t> unitRowsVisited{0};
    std::atomic<int64_t> slotsBuilt{0}, faissIndexCalls{0};
    std::atomic<int64_t> firstRoundLists{0}, firstRoundLiveVectors{0}, targetDocs{0}, targetUnits{0};
    std::atomic<int64_t> newListSelectorPasses{0}, depthEntries{0}, pqScores{0}, oneBitScores{0}, terminalReads{0};
    std::atomic<double> initialBudget{0}, coveredFraction{0}, targetExamined{0};
    std::atomic<int64_t> plannedExact{0}, plannedIvf{0}, switches{0};
    std::atomic<int64_t> foldedEligible{0}, foldedRemaining{0};
    std::atomic<double> predictedCost{0}, modeledActualCost{0}, predictedTerminalReads{0};
    std::array<std::atomic<double>, KnnPlanner::NUM_UNITS> costWork{}, predictedExactWork{};
    std::vector<VectorSearchWork> segmentWork; // Last prepare, under workMutex.
    std::vector<CompletionEvent> completions;
    VectorSearchWork work;  // Updated under workMutex after query barriers.
    std::mutex workMutex;

    void addWork(const VectorSearchWork& work) {
      { std::lock_guard lock(workMutex); this->work += work; }
      lists += work.listSetups;
      vectors += work.pqScores + work.oneBitScores - work.gateRejections
          + work.exactVectors + work.seedReads + work.remainingReads;
      bytes += work.scoreBytes;
      scanned += work.selectorPasses;
      codesVisited += work.physicalEntries;
      newListSelectorPasses += work.newListSelectorPasses;
      depthEntries += work.depthEntries;
      pqScores += work.pqScores;
      oneBitScores += work.oneBitScores;
      extraBitEvaluations += work.extraBitScores;
      gateRejections += work.gateRejections;
      vectorsScored += work.exactVectors;
      domainDocsVisited += work.domainDocs;
      domainProbes += work.domainProbes;
      seedReads += work.seedReads;
      remainingReads += work.remainingReads;
      terminalReads += work.seedReads + work.remainingReads;
    }
  };
  static inline Stats* statsForTests = nullptr;
  using Routing = KnnPlanner::Routing;
  enum class Completion { AUTO, OFF, FORCE };
  // Query policy defaults, mutable together for tests and calibration.
  struct Tuning {
    Routing routing = Routing::AUTO;
    Completion completion = Completion::AUTO;
    KnnPlanner::Selector selector = KnnPlanner::Selector::AUTO;
    KnnPlanner::Costs plannerCosts;
    // Dense single-valued crossover; -1 forces sequential, infinity walks.
    double flatDomainDensityThreshold = 0.6;
    // Default effort scans about N^-1/4 of an index (sqrt(N) lists, sqrt of
    // them probed); applying that rule to the eligible population sN scales
    // the fraction by s^-1/4, which keeps filtered recall near unfiltered.
    double filteredCoverageAlpha = 0.25;
    // Both zero select next-list-only growth.
    double breadthHeadroom = 1.25, breadthGrowth = 2.0;
    // By default, score in place when at least 31/32 of a filtered PQ block
    // passes. Compact sparser blocks first. Scoring in place
    // saves the copy and scores the non-members, which breaks even near 96%
    // passing (Tuning/BM_VectorKnnPqInPlace on munin, 16- and 32-byte codes:
    // 4-6% slower than compaction at 87.5-90%, equal at 96%, 2-4% faster from
    // 98%). 33 always compacts.
    int pqInPlace32nds = 31;
    // A flat scan that reads most of a cached (non-mapped) vector column reads
    // it in windows of scanWindowBytes, rounded down to whole vectors (at least
    // one), and advises the windows of the next scanAheadBytes before it needs
    // them, so their fills run together while it scores. Mapped and RAM files
    // scan their image. Set from knn.scan-window-bytes and
    // knn.scan-ahead-bytes; they do not change results.
    int64_t scanWindowBytes = 8 << 20;
    int64_t scanAheadBytes = 64 << 20;
    // The exact rescoring of approximate candidates on cached columns reads
    // each stage's rows of every segment in one round. A stage whose reads
    // cover more than rescoreRoundBytes of cache chunks (or than the request's
    // pin limit; at least one read) takes consecutive rounds of at most that
    // much, each released before the next, which bounds what it pins.
    // Set from knn.rescore-round-bytes; it does not change results.
    int64_t rescoreRoundBytes = 64 << 20;
    // Default effort only: an IVF segment with fewer than
    // segmentMinListMaxVectors live vectors probes at least
    // ceil(segmentMinListScale * dimFactor * sqrt(nlist)) of its best lists,
    // outside the shared budget. A small segment has few, coarse lists, so
    // the shared fraction alone loses recall on it. 0 is off.
    double segmentMinListScale = 0.5;
    int64_t segmentMinListMaxVectors = 8192;
    // Under AUTO routing a field with fewer live vectors than this is scanned
    // exactly: the whole scan is cheap and exact recall is kept.
    int64_t exactBelowVectors = 8192;
    // An IVF round on cached overlays reads the lists it scans, of every
    // segment, in one round. A round whose lists cover more than
    // listRoundBytes (counted in LIST_ROUND_CHUNK chunks, at least one scan
    // unit) reads them in consecutive rounds of at most that much, each
    // released once its lists are scanned. Set from knn.list-round-bytes; it
    // does not change results.
    int64_t listRoundBytes = 64 << 20;
  };
  static Tuning tuning;
  static constexpr double FLAT_RANGE_POINT_DENSITY = 1.0 / 128.0;

  struct SegmentEligibility {
    int64_t eligibleDocs = 0;
    int64_t eligibleVectors = 0;
    bool unfiltered = true;
    bool vectorsEstimated = false;
  };

  static SegmentEligibility countEligible(VectorReader& vr, DocSet* domain, LiveDocs* live, int32_t maxDoc) {
    if (domain == nullptr) return {vr.docsWithField(), vr.numVectors()};
    bool unfiltered = live != nullptr && domain == &live->docset();
    const auto& docs = vr.strColReader().docsReader();
    if (docs.noRows()) return {0, 0, unfiltered};
    const auto* bitmap = docs.bitset();
    bool walk = vr.multiValued()
        ? !unfiltered && (domain->type == DocSet::ARRAY
            || std::min<int64_t>(domain->card(), maxDoc - domain->card()) <= 1024)
        : bitmap && domain->type == DocSet::ARRAY;
    if (walk) {
      VectorSearchWork work;
      return walkDomainRanges(vr, *domain, maxDoc, work, [](int64_t, int64_t, bool) {});
    }

    int64_t count = bitmap
        ? bitmap->intersectionCardinality(((const BitDocSet*)domain)->bits()) : domain->card();
    if (!vr.multiValued()) return {count, count, unfiltered};
    if (unfiltered) return {count, vr.numVectors()};
    return {count, count * vr.numVectors() / vr.docsWithField(), false, true};
  }

  // A row in the presence bitmap has at least one vector. The domain is live-filtered.
  static bool hasEligibleVector(VectorReader& vr, DocSet* domain) {
    if (!domain) return vr.numVectors() > 0;
    const auto& docs = vr.strColReader().docsReader();
    const auto* bitmap = docs.bitset();
    // Without a bitmap either every row has a vector or none does.
    if (!bitmap) return docs.allRows() && domain->card() > 0;
    if (domain->type == DocSet::BITSET) {
      return bitmap->intersectionCardinality(((const BitDocSet*)domain)->bits()) > 0;
    }
    auto present = docs.bitmapIterator();
    for (int32_t doc : ((const ArrDocSet*)domain)->docs()) {
      if (present.val() < doc) present.advance(doc);
      if (present.val() == doc) return true;
      if (present.val() == PostingsReader::END) break;
    }
    return false;
  }

  // Test/benchmark seam only. Zero selects the measured default; positive
  // values are clamped to R/k so k groups remain reachable in R documents.
  static inline int32_t membersPerGroupForTests = 0;

  static int64_t membersPerGroup(int64_t documents, int64_t k) {
    // Reserve at least 2*k groups when possible. Eight members matched the
    // larger measured cap's recall, and bounds per-key record work even for
    // large refinement budgets at small k. The override permits cap sweeps.
    int64_t maxMembers = std::max((int64_t)1, documents / k);
    return std::min(maxMembers, membersPerGroupForTests > 0
        ? (int64_t)membersPerGroupForTests : std::min((int64_t)8, std::max((int64_t)1, maxMembers / 2)));
  }

  // Maximum engine candidates retained while trying to fill k distinct units.
  // Approximate group cuts retain documents under a per-key cap.
  // Exact column flat returns doc-collapsed candidates; aux engines may return
  // vector candidates.  Mutable so tests can shrink it for cap coverage.
  static inline int64_t maxKnnCandidates = 1000000;

  // Parallel-scan task sizing.  An IVF segment's selected lists are chunked
  // into contiguous (segment, list-range) scan tasks of at least this many
  // live vectors, so one task amortizes its FAISS scanner setup and never
  // degenerates into a per-tiny-list task (a PQ list scan is only a few
  // microseconds at default sizing).  Per-list live sizes are already priced
  // by the allocator, so chunking is exact, not estimated.  Chunk boundaries
  // are identical in serial and parallel mode. Shared confidence pruning
  // can change work and rare approximate misses with scheduling. Mutable for tests.
  static inline int64_t scanTaskGrainVectors = 8192;
  // An exact (flat) scan splits into ranges of at least
  // this many vector values (vectors times dims, about a millisecond of
  // scoring), and at least scanTaskGrainVectors vectors. Mutable for tests.
  static inline int64_t flatScanTaskGrainValues = (int64_t)1 << 23;
  // Scores 1-bit RaBitQ through FAISS's distance computer instead of
  // RaBitQScorer; tests compare the two.
  static inline bool forceFaissRaBitQ = false;
  // Scores 1-bit RaBitQ lists with the row kernel only, ignoring the block
  // layout; tests and benchmarks compare the two.
  static inline bool rowRaBitQKernel = false;

  static constexpr float RABITQ_GATE_EPSILON = 1.9f;
  static constexpr float RABITQ_SELECTION_EPSILON = 1.9f;

  // Terminal-rescore task sizing: a segment's candidate bucket runs as its
  // own task only at or above this many pooled candidates; smaller buckets
  // fold inline on the calling thread.  Mutable for tests.
  static inline int64_t rescoreTaskGrainCandidates = 256;
  // Terminal-rescore CPU prefetch: how many candidates ahead of its read a
  // row is prefetched, and how many of its leading bytes.
  static constexpr size_t RESCORE_PREFETCH_DISTANCE = 4;
  static constexpr int32_t RESCORE_PREFETCH_BYTES = 512;
  // Cached columns: the seed stage advises the max(k, this many) rows the
  // next stage most likely reads.  Mutable for tests.
  static inline int64_t rescoreAdviceRows = 64;
  // Rounds the terminal rescore submitted on cached columns.
  static inline std::atomic<int64_t> rescoreRoundsForTests{0};
  // Cached overlays: listRoundBytes is counted in chunks of this size (the
  // cache's default chunk). Rounds of list reads submitted, and the most
  // chunks of lists one engine held at once.
  static constexpr uint64_t LIST_ROUND_CHUNK = 64 << 10;
  static inline std::atomic<int64_t> listRoundsForTests{0};
  static inline std::atomic<uint64_t> listRoundPeakChunksForTests{0};

  // Cover the vectors whose estimate error can swap them with the k-th
  // neighbor; that band holds sublinearly more vectors as k grows. Constants
  // measured on 1024-d IP, PQ M=128 x 8 bits: within 0.001 recall of the
  // scanned-list ceiling for k=1..1000 at default effort and nprobe=256.
  // An explicit refine_candidates replaces this default (clamped up to k).
  // Fitted on one corpus. Larger estimate error relative to neighbor gaps
  // (960-d L2 descriptors, 768/1536-d text with real queries) leaves recall
  // that larger counts recover. RaBitQ interval selection does not use this.
  static int64_t boundedDefaultCandidates(int64_t k, int64_t cap) {
    assert(k > 0 && cap >= 0);
    if (k >= cap) return cap;
    double headroom = 24.0 + std::ceil(15.0 * std::pow((double)k, 0.8));
    // Check before conversion/addition, including when cap is INT64_MAX.
    if (headroom >= (double)(cap - k)) return cap;
    return k + (int64_t)headroom;
  }

  // Dimension-aware default IVF effort.  The nprobe=0 scan fraction
  // (1/sqrt(referenceBreadth), see defaultBudget) is scaled by
  //   clamp(sqrt(dims / defaultAnnBreadthReferenceDims), 1, ANN_BREADTH_MAX_DIM_FACTOR).
  // Coarse partitions localize neighbors worse as dimension grows (distances
  // to centroids concentrate, so a query's true neighbors spill over many
  // more lists), and when the codes rank well inside the probed lists (1-bit
  // RaBitQ at >= 768 dims) recall is bounded by the lists probed, not by the
  // candidate pool: on GIST-960 / Cohere-768 the unscaled default stops at
  // 0.82-0.87 recall@10 whatever refine_candidates is, and ~2.5x the lists
  // reaches ~0.95.  At <= 128 dims (SIFT, Deep) the unscaled default already
  // reaches ~0.96 and is left unchanged.  Depends only on dims, so it stays
  // merge-stable.  0 disables the scaling.  Mutable for tests / benches.
  static inline int32_t defaultAnnBreadthReferenceDims = 128;
  static constexpr double ANN_BREADTH_MAX_DIM_FACTOR = 4.0;
  static double defaultAnnBreadthDimFactor(int32_t dims) {
    if (defaultAnnBreadthReferenceDims <= 0 || dims <= defaultAnnBreadthReferenceDims) return 1.0;
    return std::min(ANN_BREADTH_MAX_DIM_FACTOR,
                    std::sqrt((double)dims / (double)defaultAnnBreadthReferenceDims));
  }

  // Test seam: wrap the production engine to observe rounds or reshape
  // real search results before the host's pooling and terminal scoring.
  static inline std::function<std::unique_ptr<VectorEngine>(VectorEngine& engine)>
      engineWrapperForTests;

  static double projectedScanFraction(double covered, double need, double have) {
    return have > 0 ? covered * (need / have) * tuning.breadthHeadroom : covered * tuning.breadthGrowth;
  }

  // Test observability: counts widen rounds that published scan units to
  // other threads.  Lets tests assert that parallel mode propagates to nested
  // query positions (e.g. kNN inside a boolean clause), which is otherwise
  // invisible because results are identical either way.
  static inline std::atomic<int64_t> parallelScanRoundsForTests{0};
  // Range units a split flat scan creates, so tests can tell a scan that
  // split from one that ran whole (both return the same hits).
  static inline std::atomic<int64_t> flatRangeUnitsForTests{0};
  // Tops of split flat ranges folded into their segment's top, and hits a
  // range skipped below the floor of that top.
  static inline std::atomic<int64_t> flatRangeFoldsForTests{0};
  static inline std::atomic<int64_t> flatRangeFloorSkipsForTests{0};
  // Flat scans of a deferred column that read vector by vector, not in windows.
  static inline std::atomic<int64_t> perVectorScansForTests{0};
  // Chunks such scans pinned whole, and scans that the pin limit stopped from it.
  static inline std::atomic<int64_t> scanBlocksForTests{0}, scanBlocksRefusedForTests{0};
  // Same for terminal rescore stages that published a candidate bucket.
  static inline std::atomic<int64_t> parallelRescoreStagesForTests{0};

  // Test observability: rank-space liveness bitmap builds (cache misses).
  // Lets tests assert the per-liveGen cache reuses across queries and
  // rebuilds when new deletes commit.
  static inline std::atomic<int64_t> rankLiveBitmapBuildsForTests{0};
  static inline std::atomic<int64_t> domainWalksForTests{0};
  static inline std::atomic<int64_t> seenFoldsForTests{0};
  // Post-fold hits that were already pooled.  The eligible contract makes
  // this impossible for conforming engines; nonzero means selector wiring
  // broke and deepen rounds silently regressed to re-returning the pool.
  static inline std::atomic<int64_t> staleHitsForTests{0};
  static inline std::atomic<int64_t> prepareCallsForTests{0};

  /// Resolves a segment-local value rank to its owning docId.  Exactly one mode is
  /// active per segment:
  ///   - mono   : multi-valued reverse map (valueRank -> docId), read off the column.
  ///   - sel    : sparse single-valued (some docs lack the field) -> docId is the
  ///              valueRank-th set bit of the has-field bitset (select()).  No
  ///              per-vector array; the Selector caches only a small per-bucket
  ///              prefix and reuses the column's existing bitset.
  ///   - neither: dense single-valued, valueRank == docId (identity).
  /// The MonoReader / Selector must outlive every resolve() call (both live for the
  /// duration of the engine search + result walk inside Weight::prepare).
  class SegV2D {
  public:
    MonoReader* mono = nullptr;
    const screaming::BitSet::Selector* sel = nullptr;
    LUXIR_INLINE int32_t resolveUnit(int64_t valueRank) const { return resolve(valueRank); }
    LUXIR_INLINE int32_t resolve(int64_t valueRank) const {
      if (mono) return (int32_t)mono->valueAt(valueRank);
      if (sel) return sel->select((int32_t)valueRank);
      return (int32_t)valueRank;
    }
  };

  struct NoGroupState {};

  struct OwnedBinding : SegV2D {
    const OwnershipMapper* owners = nullptr;
    DocSet* unitDomain = nullptr;
    int32_t units = 0;
    int64_t eligibleRows = 0;

    int32_t resolveUnit(int64_t rank) const { return owners->owner(resolve(rank)); }
  };
  template <bool Owned> using Binding = std::conditional_t<Owned, OwnedBinding, SegV2D>;

  template <bool Owned> class UnitCursor {
    const Binding<Owned>& binding;
    [[no_unique_address]] std::conditional_t<Owned, std::optional<OwnershipMapper::Cursor>, NoGroupState> owners;
  public:
    UnitCursor(const Binding<Owned>& binding, MemPool& pool) : binding(binding) {
      if constexpr (Owned) if (binding.owners) owners.emplace(*binding.owners, pool);
    }
    int32_t resolve(int64_t rank) {
      int32_t doc = binding.resolve(rank);
      if constexpr (Owned) return owners->owner(doc).owner;
      else return doc;
    }
  };

  static SegmentEligibility countOwned(VectorReader& vr, OwnedBinding& binding,
      PostingsReader& postings, const DecodedFieldRecord& info, MemPool& pool,
      VectorAuxReader* aux, std::string_view ancestor,
      int64_t& physicalUnits, int64_t& eligibleUnits) {
    ColumnShape shape(postings, info);
    auto population = [&] {
      ColumnShape::Cursor values(shape);
      OwnershipMapper::Cursor families(*binding.owners, pool);
      int64_t count = 0;
      for (int32_t unit = 0; unit < binding.units; unit++) {
        auto family = families.seek(unit);
        auto [first, end] = values.range(family.first, family.end);
        count += first != end;
      }
      if (statsForTests) statsForTests->unitRowsVisited += binding.units;
      return count;
    };
    bool complement = binding.unitDomain && binding.unitDomain->type != DocSet::ARRAY
        && binding.unitDomain->card() > binding.units - binding.unitDomain->card();
    // Sparse exact scans need only the selected families. Their unused physical
    // unit count stays unknown rather than walking every unselected owner.
    physicalUnits = aux ? aux->unitsWithValue(ancestor, population)
        : !binding.unitDomain || complement ? population() : -1;
    eligibleUnits = physicalUnits;
    SegmentEligibility result{vr.docsWithField(), vr.numVectors()};
    if (!binding.unitDomain) return result;
    if (binding.unitDomain->card() == 0) { eligibleUnits = 0; return {0, 0, false}; }
    if (!complement) { result = {0, 0, false}; eligibleUnits = 0; }
    binding.eligibleRows = complement ? postings.maxDoc() : 0;
    ColumnShape::Cursor values(shape);
    OwnershipMapper::Cursor families(*binding.owners, pool);
    auto& docs = vr.strColReader().docsReader();
    auto present = docs.bitmapIterator();
    bool bitmap = docs.bitset() != nullptr;
    int32_t found = -1;
    auto boundary = [&](int32_t row) -> int32_t {
      if (!bitmap) return std::min(row, docs.docsWithField());
      if (found < row) found = present.advance(row);
      return found == PostingsReader::END ? docs.docsWithField() : present.rank();
    };
    int64_t visited = 0;
    auto visit = [&](int32_t unit) {
      if (unit >= binding.units) return;
      visited++;
      auto family = families.seek(unit);
      int sign = complement ? -1 : 1;
      binding.eligibleRows += sign * (int64_t)(family.end - family.first);
      auto [first, end] = values.range(family.first, family.end);
      int32_t rows = -boundary(family.first);
      rows += boundary(family.end);
      eligibleUnits += sign * (int64_t)(first != end);
      result.eligibleDocs += sign * (int64_t)rows;
      result.eligibleVectors += sign * (end - first);
    };
    if (complement) {
      const auto& bits = ((const BitDocSet*)binding.unitDomain)->bits();
      FixedBitSet::visitZeroes(bits.words, (int32_t)FixedBitSet::sizeInWords(binding.units), visit);
    } else binding.unitDomain->forEach(visit);
    if (statsForTests) statsForTests->unitRowsVisited += visited;
    result.unfiltered = false;
    return result;
  }

  struct DocHit {
    int32_t segOrd;
    int32_t docId;
    float score;
  };

  /// Dedup key for a (segOrd, valueRank) hit: segOrd in the top 20 bits,
  /// valueRank in the low 44 (1M segments, 17.6T vectors per segment).
  /// Debug-assert ONLY - no other code enforces these bounds, they are
  /// physics-scale (2^44 ranks implies a tens-of-TB segment file).  A wrap
  /// would silently alias keys and drop distinct hits from the pool.
  static constexpr int PACK_RANK_BITS = 44;
  static uint64_t packSegRank(int32_t segOrd, int64_t valueRank) {
    assert(segOrd >= 0 && segOrd < (1 << (64 - PACK_RANK_BITS)));
    assert(valueRank >= 0 && valueRank < ((int64_t)1 << PACK_RANK_BITS));
    return ((uint64_t)(uint32_t)segOrd << PACK_RANK_BITS) | (uint64_t)valueRank;
  }

  /// Strict total order on engine hits: score desc, then (segOrd, valueRank)
  /// asc.  Being total makes every bounded top-N cut deterministic regardless
  /// of arrival order for a given candidate set. Confidence pruning can
  /// change that set with scheduling. Totality requires non-NaN
  /// scores: query and stored vectors share VectorFieldType::inputError's
  /// bounds, which keep distances finite, and finiteScore maps any NaN that
  /// still arises to the worst finite score.
  static bool betterHit(const VectorEngineHit& a, const VectorEngineHit& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    if (a.segOrd != b.segOrd) return a.segOrd < b.segOrd;
    return a.valueRank < b.valueRank;
  }

  /// Strict total order on collapsed doc hits (same shape as betterHit).
  static bool betterDoc(const DocHit& a, const DocHit& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    if (a.segOrd != b.segOrd) return a.segOrd < b.segOrd;
    return a.docId < b.docId;
  }

  /// Offer an item to a bounded keep-the-best heap in a plain vector
  /// (std heap discipline with comp = better, so heap.front() is the WORST
  /// retained item).  Vector storage instead of std::priority_queue so
  /// merges and the final drain read the elements in place rather than
  /// destructively popping, and a full-heap accept is one replace-top sift
  /// (update_heap_top) instead of pop+push.
  template <typename T, typename Better>
  static LUXIR_INLINE void offerBounded(std::vector<T>& heap, const T& item, int64_t limit,
                           Better&& better) {
    if ((int64_t)heap.size() < limit) {
      heap.push_back(item);
      std::push_heap(heap.begin(), heap.end(), better);
      return;
    }
    if (!heap.empty() && better(item, heap.front())) {
      heap.front() = item;
      update_heap_top(heap.begin(), heap.end(), better);
    }
  }

  // Policy selection is at plan time. Docs keep the original vector-backed
  // heap; groups use collapse's stable slots and indexed heap. A partition's
  // capped top-N contains each globally selected document lying in it;
  // GroupAdmission states the union-then-recut argument for arbitrary caps.
  template <bool Groups, typename T, auto Better, bool Owned = false>
  class BoundedHits {
    struct Entry : T { size_t slot = 0; int32_t documentId = -1; };
    // A functor type, not the function pointer: the heap algorithms then bind
    // the order statically and inline it wherever they are instantiated.
    struct Compare {
      bool operator()(const T& a, const T& b) const noexcept { return Better(a, b); }
    };
    struct GroupState {
      GroupAdmission<false> admission;
      int32_t segment = -1;
      ExpandingPQ<Entry, Compare, true> heap;
      GroupState(const CollapsePlan& plan, int64_t limit, size_t perKey) : admission(plan, perKey), heap((size_t)limit) {}
    };
    int64_t limit;
    std::vector<T> docs;
    [[no_unique_address]] std::conditional_t<Groups, std::unique_ptr<GroupState>, NoGroupState> state;
    std::span<const Binding<Owned>> v2d;
  public:
    bool truncated = false;
    BoundedHits(int64_t limit, const CollapsePlan* plan, std::span<const Binding<Owned>> v2d = {}, size_t perKey = 1)
        : limit(limit), v2d(v2d) {
      if constexpr (Groups) state = std::make_unique<GroupState>(*plan, limit, perKey);
      else unused(plan);
    }
    size_t size() const {
      if constexpr (Groups) return state->heap.size();
      else return docs.size();
    }
    bool competitive(const T& hit) requires Groups {
      if ((int64_t)state->heap.size() < limit) return limit > 0;
      truncated = true;
      return Better(hit, state->heap.top());
    }
    const T* floor() const {
      if (limit <= 0 || (int64_t)size() != limit) return nullptr;
      if constexpr (Groups) return &state->heap.top();
      else return &docs.front();
    }
    int32_t document(const T& hit) const requires Groups {
      if constexpr (std::is_same_v<T, DocHit>) return hit.docId;
      else return v2d[(size_t)hit.segOrd].resolveUnit(hit.valueRank);
    }
    LUXIR_INLINE bool offer(const T& hit) {
      if constexpr (!Groups) {
        offerBounded(docs, hit, limit, Compare{});
        return true;
      } else {
        if (!competitive(hit)) return false;
        int32_t doc = document(hit);
        if (state->segment != hit.segOrd) {
          state->admission.reader.setSegment(hit.segOrd);
          state->segment = hit.segOrd;
        }
        const auto* key = state->admission.reader.read(hit.segOrd, doc);
        return key != nullptr && offerKey(hit, *key, doc);
      }
    }
    bool offerKey(const T& hit, const CollapseKey& key, int32_t doc = -1) requires Groups {
      auto& admission = state->admission;
      auto& heap = state->heap;
      if (!competitive(hit)) return false;
      Entry candidate;
      static_cast<T&>(candidate) = hit;
      candidate.documentId = doc >= 0 ? doc : document(hit);
      return admission.admit(key, heap, candidate,
          [&](const Entry& head) { return Better(hit, head); }, [](size_t, bool) {},
          [&](const Entry& head) { return hit.segOrd == head.segOrd && candidate.documentId == head.documentId; });
    }
    void merge(BoundedHits& other) {
      truncated |= other.truncated;
      if constexpr (Groups) {
        for (const auto& hit : other.state->heap.span()) {
          if (competitive(hit)) offerKey(hit, other.state->admission.keyAt(hit.slot), hit.documentId);
        }
      } else for (const auto& hit : other.docs) offer(hit);
    }
    // Each retained hit with its key and document, in heap order.
    template <typename Visit> void forEachKeyed(Visit&& visit) const requires Groups {
      for (const auto& hit : state->heap.span())
        visit(static_cast<const T&>(hit), state->admission.keyAt(hit.slot), hit.documentId);
    }
    std::vector<T> take() {
      if constexpr (!Groups) return std::move(docs);
      else {
        std::vector<T> result;
        result.reserve(size());
        for (const auto& hit : state->heap.span()) result.push_back(hit);
        return result;
      }
    }
  };

  template <bool Groups> class UnitKeyReader {
    std::conditional_t<Groups, std::optional<CollapseKeyReader>, NoGroupState> reader;
    uint64_t docKey;
    int32_t segment = -1;
  public:
    explicit UnitKeyReader(const CollapsePlan* plan) {
      if constexpr (Groups) reader.emplace(*plan);
    }
    auto read(int32_t segOrd, int32_t doc) {
      if constexpr (Groups) {
        if (segment != segOrd) { reader->setSegment(segOrd); segment = segOrd; }
        return reader->read(segOrd, doc);
      } else {
        docKey = packSegDoc(segOrd, doc);
        return &docKey;
      }
    }
  };

  template <bool Groups, bool Owned>
  class BoundedScanCut {
  public:
    static constexpr size_t BATCH_SIZE = 64;
    struct GroupKeys {
      std::array<CollapseKey, BATCH_SIZE> keys;
      std::array<int32_t, BATCH_SIZE> docs;
    };
    struct Batch {
      std::array<VectorEngineHit, BATCH_SIZE> hits;
      [[no_unique_address]] std::conditional_t<Groups, GroupKeys, NoGroupState> groups;
      size_t size = 0;
    };

  private:
    int64_t limit;
    BoundedHits<Groups, VectorEngineHit, betterHit, Owned> approximate;
    std::vector<VectorEngineHit> exact;
    std::mutex mutex;
    std::atomic<float> publishedFloor{-std::numeric_limits<float>::infinity()};
    int64_t approximateVisited = 0;
    bool anyApproximate = false;
    bool partsExhausted = true;

    void publish() {
      if (const auto* floor = approximate.floor()) {
        // The cut never changes within an epoch; serialized heap updates
        // only raise its floor. Readers need no access to the heap itself.
        publishedFloor.store(floor->score, std::memory_order_relaxed);
      }
    }

  public:
    BoundedScanCut(int64_t limit, const CollapsePlan* plan,
                   std::span<const Binding<Owned>> v2d, size_t perKey)
        : limit(limit), approximate(limit, plan, v2d, perKey) {
      assert(limit > 0);
    }

    float floorScore() const { return publishedFloor.load(std::memory_order_relaxed); }
    size_t batchSize() const { return (size_t)std::min(limit, (int64_t)BATCH_SIZE); }

    void offer(Batch& batch) {
      std::lock_guard lock(mutex);
      for (size_t i = 0; i < batch.size; i++) {
        if constexpr (Groups) {
          approximate.offerKey(batch.hits[i], batch.groups.keys[i], batch.groups.docs[i]);
        } else approximate.offer(batch.hits[i]);
      }
      publish();
      batch.size = 0;
    }

    void finishScan(int64_t scanned) {
      std::lock_guard lock(mutex);
      approximateVisited += scanned;
      anyApproximate = true;
    }

    void foldPart(const VectorSearchResult& part) {
      std::lock_guard lock(mutex);
      if (part.scoresAreExact) {
        exact.insert(exact.end(), part.hits.begin(), part.hits.end());
      } else {
        anyApproximate = true;
        approximateVisited += (int64_t)part.hits.size();
        for (const auto& hit : part.hits) approximate.offer(hit);
        publish();
      }
      if constexpr (Groups) {
        if (!part.scoresAreExact) partsExhausted &= (part.boundedSelection == VectorSelection::COMPLETE);
      } else partsExhausted &= (part.boundedSelection == VectorSelection::COMPLETE);
    }

    // Called after the task barrier. Exact hits bypass the approximate cut.
    VectorSearchResult take() {
      VectorSearchResult result;
      result.scoresAreExact = !anyApproximate;
      result.boundedSelection = partsExhausted && (Groups
          ? !approximate.truncated && approximate.size() < (size_t)limit
          : approximateVisited <= limit) ? VectorSelection::COMPLETE : VectorSelection::MORE_DEPTH;
      if (!result.scoresAreExact) {
        for (const auto& hit : exact) result.exactSegOrds.push_back(hit.segOrd);
        std::sort(result.exactSegOrds.begin(), result.exactSegOrds.end());
        result.exactSegOrds.erase(std::unique(result.exactSegOrds.begin(), result.exactSegOrds.end()),
                                  result.exactSegOrds.end());
      }
      result.hits = approximate.take();
      result.hits.insert(result.hits.end(), exact.begin(), exact.end());
      std::sort(result.hits.begin(), result.hits.end(), betterHit);
      return result;
    }
  };

  // Set when the clause is named and its list reports it; see KnnSelection.
  // Not part of the query's identity.
  KnnSelection* selection = nullptr;

  KnnQuery(std::string_view field, const VectorFieldType& fieldType,
           std::span<const float> queryVec, int32_t k,
           int32_t nprobe = 0, int32_t refineCandidates = 0,
           float minScanFraction = 0.0f, bool exact = false,
           const CollapsePlan* groups = nullptr,
           std::optional<float> similarity = std::nullopt,
           std::string_view resultPath = {}, std::string_view sourcePath = {},
           OwnershipRelation* relation = nullptr)
    : Query(QueryKind::KNN), field(field), fieldType(fieldType),
      queryVec(queryVec), k(k),
      nprobe(nprobe), refineCandidates(refineCandidates),
      minScanFraction(minScanFraction), exact(exact), groups(groups),
      resultPath(resultPath), sourcePath(sourcePath), relation(relation), similarity(similarity) {}

  bool recoverableAsPredicate() const noexcept override { return false; }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const KnnQuery&>(other);
    return resultPath == rhs.resultPath && sourcePath == rhs.sourcePath
        && sameGroups(rhs) && field == rhs.field && k == rhs.k
        && nprobe == rhs.nprobe
        && refineCandidates == rhs.refineCandidates
        && std::bit_cast<uint32_t>(minScanFraction)
            == std::bit_cast<uint32_t>(rhs.minScanFraction)
        && exact == rhs.exact
        && similarity.has_value() == rhs.similarity.has_value()
        && (!similarity.has_value()
            || std::bit_cast<uint32_t>(*similarity)
                == std::bit_cast<uint32_t>(*rhs.similarity))
        && queryVec.size() == rhs.queryVec.size()
        && fieldType.storedDims() == rhs.fieldType.storedDims()
        && fieldType.metric() == rhs.fieldType.metric()
        && fieldType.ann().rabitqQueryBits == rhs.fieldType.ann().rabitqQueryBits
        && (queryVec.empty()
            || memcmp(queryVec.data(), rhs.queryVec.data(),
                      queryVec.size_bytes()) == 0);
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), field);
    value = mixHash(value, resultPath);
    value = mixHash(value, sourcePath);
    value = mixHash(value, k);
    value = mixHash(value, nprobe);
    value = mixHash(value, refineCandidates);
    value = mixHash(value, std::bit_cast<uint32_t>(minScanFraction));
    value = mixHash(value, exact);
    value = mixHash(value, groups != nullptr);
    if (groups != nullptr) {
      value = mixHash(value, (int32_t)groups->missing);
      for (const auto& component : groups->fields) {
        value = mixHash(value, std::string_view(component.name));
        value = mixHash(value, (int32_t)component.type);
      }
    }
    if (similarity.has_value()) {
      value = mixHash(value, std::bit_cast<uint32_t>(*similarity));
    }
    value = mixSampledSequence(
        value, std::as_bytes(queryVec),
        [](uint64_t seed, std::byte byte) {
          return mixHash(seed, byte);
        });
    value = mixHash(value, fieldType.storedDims());
    value = mixHash(value, (int32_t) fieldType.metric());
    return mixHash(value, fieldType.ann().rabitqQueryBits);
  }

  std::string_view getField() const noexcept { return field; }
  std::string_view getSourcePath() const noexcept { return sourcePath; }
  std::string_view getResultPath() const noexcept { return resultPath; }
  const VectorFieldType& getFieldType() const noexcept { return fieldType; }
  std::span<const float> getQueryVec() const noexcept { return queryVec; }
  int32_t getK() const noexcept { return k; }
  int32_t getNProbe() const noexcept { return nprobe; }
  int32_t getRefineCandidates() const noexcept { return refineCandidates; }
  float getMinScanFraction() const noexcept { return minScanFraction; }
  bool getExact() const noexcept { return exact; }
  const std::optional<float>& getSimilarity() const noexcept {
    return similarity;
  }

  /// The similarity threshold as a floor in score space, or -inf when unset.
  /// L2 similarity is a maximum (non-squared) distance d, scored as
  /// 1 / (1 + d^2); IP and COSINE scores are the similarity itself. The float
  /// expression mirrors scoreFromDist's nonnegative branch, so a hit at
  /// exactly distance d keeps its place.
  float similarityScoreFloor() const noexcept {
    if (!similarity.has_value()) {
      return -std::numeric_limits<float>::infinity();
    }
    float value = *similarity;
    if (fieldType.metric() == VectorFieldType::METRIC_L2) {
      return 1.0f / (1.0f + value * value);
    }
    return value;
  }

  void validateLogicalImpl(
      PlanningContext& context, float multiplier = 1.0f) const override {
    checkedBoostProduct(multiplier, 1.0f);
    validateKnnLogical();
    context.requirePreparation();
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    unused(ctx);
    out.appendString(field);
    out.appendString(resultPath);
    out.appendString(sourcePath);
    out.appendSize(queryVec.size());
    for (float value : queryVec) out.appendFloat(value);
    out.appendInt32(k);
    out.appendInt32(nprobe);
    out.appendInt32(refineCandidates);
    out.appendFloat(minScanFraction);
    out.appendBool(exact);
    out.appendBool(groups != nullptr);
    if (groups != nullptr) {
      out.appendInt32((int32_t)groups->missing);
      out.appendSize(groups->fields.size());
      for (const auto& component : groups->fields) {
        out.appendString(component.name);
        out.appendInt32((int32_t)component.type);
      }
    }
    // Membership is score dependent, but only through the raw similarity
    // (boost applies after the cut), so the threshold is a semantic key part.
    out.appendBool(similarity.has_value());
    if (similarity.has_value()) out.appendFloat(*similarity);
    // The mutable execution policies are resolved into the semantic key
    // directly. This is intentionally the MVP alternative to maintaining a
    // policy-generation counter: every value that can change candidate
    // selection is visible here and key equality remains self-contained.
    out.appendInt64(std::max((int64_t)1, maxKnnCandidates));
    out.appendInt32((int32_t)tuning.routing);
    for (double cost : tuning.plannerCosts.units) out.appendDouble(cost);
    out.appendDouble(tuning.plannerCosts.requestCost);
    out.appendDouble(tuning.plannerCosts.extraBitSurvival128);
    out.appendDouble(tuning.plannerCosts.intervalRead128);
    out.appendDouble(tuning.flatDomainDensityThreshold);
    out.appendDouble(tuning.filteredCoverageAlpha);
    out.appendDouble(tuning.breadthHeadroom);
    out.appendDouble(tuning.breadthGrowth);
    out.appendInt32(defaultAnnBreadthReferenceDims);
    // Test wrappers may alter candidate selection without a keyable semantic
    // contract.
    return engineWrapperForTests || groups != nullptr ? FilterKeyScope::UNCACHEABLE
                                 : FilterKeyScope::READER_STABLE;
  }

  Query::Weight* createWeight(Query::Context& context, int32_t flags,
                              float multiplier = 1.0f) override;

  static void refuseRawMembership(Query::SupplierExecutionMode mode) {
    if (mode == Query::SupplierExecutionMode::RAW_MEMBERSHIP) {
      throw std::logic_error("raw membership cannot consume a selection among live documents");
    }
  }

  class Weight final : public Query::Weight {
    KnnQuery& query;
    float boost;

  public:
    Weight(Query::Context& context, KnnQuery& query, int32_t flags, float multiplier)
      : Query::Weight(context, query, flags), query(query),
        boost(constantWhenScored(flags, multiplier)) {
      traits |= NEEDS_PREPARE | CONSUMES_DOMAIN;  // index-level ANN pass
    }

    class KnnPreparedWeight final : public Query::Weight::PreparedWeight {
      std::vector<std::vector<Hit>> perSegHits;

      class Supplier final : public Query::ScorerSupplier {
        std::span<const Hit> hits;

        class Plan final : public Query::ScorerPlan {
          std::span<const Hit> hits;

        protected:
          Query::Scorer* buildScorer(MemPool& targetPool) override {
            return targetPool.make<KnnQuery::Scorer>(hits);
          }

        public:
          Plan(Supplier& supplier,
               const Query::PlanContext& planContext,
               const Query::ScorerShape& shape, int64_t cost,
               std::span<const Hit> hits)
            : Query::ScorerPlan(
                  planContext, shape, cost),
              hits(hits) {}
        };

      public:
        explicit Supplier(std::span<const Hit> hits) : hits(hits) {
          assert(!hits.empty());
        }

        int64_t cost() override { return (int64_t)hits.size(); }

        Query::ScorerShape describeScorer(
            const Query::PlanContext& buildContext) const override {
          unused(buildContext);
          return {
            .matchState = Query::MatchState::NONEMPTY,
            .directKind = Query::DirectScorerKind::OTHER,
            .reportedTwoPhase = Query::ReportedTwoPhase::NO,
            .windowFillClause = Query::ClauseShape::NONE,
            .termDisjunctionClause = Query::ClauseShape::NONE,
            .termConjunctionClause = Query::ClauseShape::NONE,
            .independentTerm =
                Query::IndependentTermAccess::UNSUPPORTED,
            .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
            .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
          };
        }

        Query::ScorerPlan* resolve(
            MemPool& planPool,
            const Query::PlanContext& planContext) override {
          return planPool.make<Plan>(
              *this, planContext, describeScorer(planContext), cost(), hits);
        }
      };

    public:
      explicit KnnPreparedWeight(std::vector<std::vector<Hit>>&& perSegHits)
        : perSegHits(std::move(perSegHits)) {}

      Query::Scorer* createScorerImpl(MemPool& target, IndexReader::Segment& segment) override {
        if ((size_t)segment.ord >= perSegHits.size()) return nullptr;
        auto& hits = perSegHits[(size_t)segment.ord];
        if (hits.empty()) return nullptr;
        return target.make<KnnQuery::Scorer>(
          std::span<const Hit>(hits.data(), hits.size()));
      }

      Query::ScorerSupplier* scorerSupplierImpl(
          MemPool& target, IndexReader::Segment& segment,
          Query::SupplierExecutionMode executionMode) override {
        refuseRawMembership(executionMode);
        if ((size_t)segment.ord >= perSegHits.size()) return nullptr;
        auto& hits = perSegHits[(size_t)segment.ord];
        if (hits.empty()) return nullptr;
        return target.make<Supplier>(
            std::span<const Hit>(hits.data(), hits.size()));
      }

      size_t retainedBytes() const noexcept override {
        size_t bytes = sizeof(*this) + perSegHits.capacity() * sizeof(perSegHits[0]);
        for (const auto& hits : perSegHits) bytes += hits.capacity() * sizeof(Hit);
        return bytes;
      }

      bool outputIsSubsetOfDomain() const noexcept override { return true; }
    };

  private:
    struct PreparedQuery {
      const float* query;
      uint8_t queryBits;
    };

    template <bool Groups, bool Owned> class SegmentIvfScanner;

    template <bool Groups, bool Owned> struct EngineSlot {
      int32_t segOrd;
      std::unique_ptr<VectorEngine> engine;
      int64_t vectorCount = 0;
      int64_t liveVectorCount = 0;
      std::unique_ptr<SegmentIvfScanner<Groups, Owned>> ivfEngine;
      bool flatPending = true, completing = false;
    };

  public:
    std::unique_ptr<Query::Weight::PreparedWeight> prepareImpl(Query::Weight::PrepareContext& ctx) override {
      auto prepared = query.resultPath != query.sourcePath
          ? (query.groups ? prepareUnit<true, true>(ctx) : prepareUnit<false, true>(ctx))
          : (query.groups ? prepareUnit<true, false>(ctx) : prepareUnit<false, false>(ctx));
      // An empty selection is a selection too; prepareUnit records any hits.
      if (keepsSelection(ctx)) query.selection->record(std::span<const DocHit>(), ctx.reader.segments().size());
      return prepared;
    }

    bool keepsSelection(const Query::Weight::PrepareContext& ctx) const {
      return ctx.keepSelections && query.selection != nullptr;
    }

    template <bool Groups, bool Owned>
    std::unique_ptr<Query::Weight::PreparedWeight> prepareUnit(Query::Weight::PrepareContext& ctx) {
      prepareCallsForTests.fetch_add(1, std::memory_order_relaxed);
      IndexReader& reader = [&]() -> IndexReader& {
        if constexpr (Owned) {
          if (!query.relation) throw RequestError("descendant kNN requires a searched reader");
          return query.relation->many;
        } else return ctx.reader;
      }();
      auto segInfos = reader.field(query.getField());
      size_t numSegs = reader.segments().size();
      auto emptyResult = [&]() {
        if constexpr (Groups) if (ctx.warnings) ctx.warnings->warnOnce(
            "knn_group_underfill", std::format("field '{}': returned 0 of k={} groups; candidates_exhausted=true", query.field, query.k));
        return std::make_unique<KnnPreparedWeight>(std::vector<std::vector<Hit>>(numSegs));
      };
      std::vector<std::vector<Hit>> perSegHits(numSegs);

      // prepare() runs in the parallel phase, possibly deep in a work-stealing
      // stack; use the thread-local pool (inline buffer in TLS, not on this
      // frame) instead of a stack-resident MemPool.  Per-thread, so still off
      // the shared request pool.  Sparse selectors / field-info live in this
      // pool and are consumed within prepare(), before the guard rewinds.
      auto poolGuard = MemPool::threadLocalPoolGuard();
      MemPool& scratch = poolGuard.pool();

      // Within a segment, FAISS ids are segment-local value ranks (0 ..
      // numVectors).  Each segment gets a SegV2D resolver mapping valueRank to
      // docId: identity for dense single-valued, a bitset select() lookup for
      // sparse single-valued, and the column's reverse map for multi-valued.
      std::vector<Binding<Owned>> v2dPerSeg(numSegs);
      std::vector<DomainHandle> sourceDomains;
      std::vector<DocSet*> domains;
      if constexpr (Owned) {
        sourceDomains.resize(numSegs);
        domains.resize(numSegs);
        for (size_t i = 0; i < numSegs; i++) {
          auto& binding = v2dPerSeg[i];
          auto& owner = ctx.reader.segments()[i];
          binding.unitDomain = ctx.domainPerSeg.empty() ? owner.liveDocSet() : ctx.domainPerSeg[i];
          binding.units = owner.maxDoc();
          binding.owners = query.relation->mapper(i);
        }
      }
      std::span<DocSet* const> sourceDomain = Owned ? std::span<DocSet* const>(domains) : ctx.domainPerSeg;
      std::vector<KnnPlanner::Segment> planSegments(numSegs);
      std::vector<const char*> reasons(numSegs, nullptr);
      std::vector<VectorAuxReader*> vauxPerSeg(numSegs, nullptr);
      std::string auxName("vec.");
      auxName.append(query.getField());
      if (!query.getExact()) {
        for (size_t i = 0; i < numSegs; i++) {
          auto aux = reader.segments()[i].getAuxReader(auxName);
          if (!aux) continue;
          auto* vaux = dynamic_cast<VectorAuxReader*>(aux.get());
          if (!vaux) {
            throw std::runtime_error(std::format(
              "KnnQuery: segment overlay '{}' is not a vector index (kind={})",
              auxName, aux->getKind()));
          }
          vauxPerSeg[i] = vaux;
        }
      }

      // Holds the multi-valued segments' valueRank->docId MonoReaders alive through
      // the engine search + result walk below.  MonoReader is
      // just pointers into the segment mmap (valid for the whole query), so copying it
      // out of the scratch VectorReader is safe and cheap.
      std::vector<MonoReader> monoHolders(numSegs);
      std::vector<std::shared_ptr<const RankLiveBitmap>> rankLivePerSeg(numSegs);

      int64_t boundedDocsWithValue = 0, boundedVectors = 0, boundedLiveVectors = 0;
      bool anyMultiValued = false, anyEligible = false;
      int32_t dims = (int32_t)query.getQueryVec().size();
      if (dims <= 0) {
        throw std::runtime_error(std::format(
          "KnnQuery: query vector for field '{}' must have positive dims", query.getField()));
      }
      int32_t metric = (int32_t)query.getFieldType().metric();
      for (size_t i = 0; i < numSegs; i++) {
        int64_t segCount = 0;
        if (const auto* info = segInfos.at(i); info && info->bytesColumn()) {
          // Fixed-stride vector column. numVectors == #docs-with-field for
          // single-valued, or the total vector count for multi-valued.
          VectorReader vr(reader.segments()[i].postingsReader(), *info, VectorReader::Values::DEFERRED);
          segCount = vr.numVectors();
          if (segCount > 0) {
            if (!VectorScorer::isScorable(vr.encoding(), metric)) {
              auto& seg = reader.segments()[i];
              bool hasEligible;
              if constexpr (Owned) {
                auto binding = v2dPerSeg[i];
                int64_t physicalUnits, eligibleUnits;
                hasEligible = countOwned(vr, binding, seg.postingsReader(), *info, scratch,
                    nullptr, query.resultPath, physicalUnits, eligibleUnits).eligibleVectors > 0;
              } else {
                DocSet* domain = ctx.domainPerSeg.empty() ? nullptr : ctx.domainPerSeg[i];
                hasEligible = hasEligibleVector(vr, domain ? domain : seg.liveDocSet());
              }
              if (!hasEligible) continue;
              VectorScorer::checkScorable(vr.encoding(), metric, query.getField());
            }
            if (vr.dims() != dims) {
              throw RequestError(std::format(
                "KnnQuery: query vector dims {} do not match segment dims {} for field '{}'",
                dims, vr.dims(), query.getField()));
            }
            auto& seg = reader.segments()[i];
            auto& input = planSegments[i];
            SegmentEligibility eligible;
            if constexpr (Owned) {
              auto& binding = v2dPerSeg[i];
              auto& owner = ctx.reader.segments()[i];
              eligible = countOwned(vr, binding, seg.postingsReader(), *info, scratch,
                  vauxPerSeg[i], query.resultPath, input.unitsWithValue, input.eligibleUnits);
              input.ownerVisits = binding.unitDomain ? binding.unitDomain->card() : binding.units;
              input.domainSize = binding.unitDomain ? binding.eligibleRows : seg.maxDoc();
              // Families of live owners contain only live children. Covering the
              // upper bound proves full coverage even for an unresolved child view.
              auto [minLive, maxLive] = seg.liveCountBounds();
              input.unfiltered = input.domainSize == maxLive || Query::isCanonicalCountDomain(owner, binding.unitDomain);
              input.deletes = input.domainSize < seg.maxDoc() && minLive < seg.maxDoc();
              input.domain = !input.unfiltered || input.deletes;
              input.arrayDomain = !input.unfiltered && input.domainSize <= DocSetBuilder::arrayLimitFor(seg.maxDoc());
              input.liveVectors = input.unfiltered ? eligible.eligibleVectors : liveVectorUpperBound(seg, vr);
            } else {
              DocSet* domain = sourceDomain.empty() ? nullptr : sourceDomain[i];
              eligible = countEligible(vr, domain, seg.liveDocs(), seg.maxDoc());
              input.unfiltered = eligible.unfiltered;
              input.liveVectors = input.unfiltered && !vr.multiValued()
                  ? eligible.eligibleVectors : liveVectorUpperBound(seg, vr);
              input.domainSize = domain ? domain->card() : seg.maxDoc();
              input.domain = domain != nullptr;
              input.arrayDomain = domain && domain->type == DocSet::ARRAY;
              input.deletes = seg.hasDeletes();
            }
            input.vectors = segCount;
            input.docsWithField = vr.docsWithField(); input.eligibleDocs = eligible.eligibleDocs;
            input.eligibleVectors = eligible.eligibleVectors; input.vectorsEstimated = eligible.vectorsEstimated;
            input.maxDoc = seg.maxDoc();
            input.dims = dims; input.encoding = vr.encoding(); input.unitLength = vr.unitLength(); input.l2 = metric == (int32_t)api::VectorMetric::L2;
            input.cosine = metric == (int32_t)api::VectorMetric::COSINE;
            input.sparse = vr.strColReader().docsReader().bitset() != nullptr; input.multi = vr.multiValued();
            if (auto* vaux = vauxPerSeg[i]) {
              // The column already matched the query's dims, so these name a
              // segment whose vector index disagrees with its own column or field.
              if (vaux->getDims() != dims) throw SegmentCorruptError(std::format(
                  "KnnQuery: query vector dims {} do not match segment index dims {} for field '{}'",
                  dims, vaux->getDims(), query.getField()));
              if (vaux->getMetric() != metric) throw SegmentCorruptError(std::format(
                  "KnnQuery: segment index metric {} does not match field metric {} for field '{}'",
                  vaux->getMetric(), metric, query.getField()));
              input.codec = vaux->isRaBitQ() ? KnnPlanner::Codec::RABITQ : KnnPlanner::Codec::PQ;
              input.nlist = vaux->getNList(); input.pqM = vaux->getPqM(); input.pqBits = vaux->getPqBits();
              input.rabitqBits = vaux->getRaBitQBits();
              input.rabitqQueryBits = query.getFieldType().ann().rabitqQueryBits;
              input.forceFaissRaBitQ = forceFaissRaBitQ;
              input.rabitqBlocks = !rowRaBitQKernel && vaux->hasBlockLists();
              input.pqPerListTable = input.codec == KnnPlanner::Codec::PQ && input.l2
                  && !VectorAuxReader::usePrecomputedTable(faiss::METRIC_L2, true,
                      input.nlist, input.pqM, 1 << input.pqBits, segCount, dims);
              input.bounded = !vaux->isRaBitQ() || query.getRefineCandidates() > 0;
            }
            if (planSegments[i].eligibleDocs == 0) continue;
            anyEligible = true;
            if (vr.multiValued()) {
              // valueRank -> docId comes straight off the column's reverse map.
              MonoReader* mr = vr.strColReader().ownerIndex();
              if (mr == nullptr) {
                throw std::runtime_error(std::format(
                  "KnnQuery: multi-valued vector field '{}' is missing its valueRank->docId "
                  "map (segment predates the map); reindex required", query.getField()));
              }
              monoHolders[i] = *mr;
              v2dPerSeg[i].mono = &monoHolders[i];
            } else {
              // Single-valued: dense => identity (valueRank == docId).  Sparse (some
              // docs lack the field) => resolve via select() on the has-field bitset:
              // docId is the valueRank-th set bit.  No per-vector array; the Selector
              // caches only a small per-bucket prefix (nBuckets+1 ints) and reuses the
              // column's bitset.
              if (const auto* bitmap = vr.strColReader().docsReader().bitset()) {
                v2dPerSeg[i].sel = makeValueDocSelector(scratch, *bitmap);
              }
            }
          }
        }
      }
      if (!anyEligible) return emptyResult();
      int64_t ntotal = 0, liveNTotal = 0;
      for (const auto& input : planSegments) {
        ntotal += input.vectors;
        liveNTotal += input.liveVectors;
      }
      if (liveNTotal == 0) return emptyResult();

      int64_t planCap = std::min(ntotal, std::max((int64_t)1, maxKnnCandidates));
      KnnPlanner::Request planRequest{
        .k = query.getK(),
        .boundedTarget = query.getRefineCandidates() > 0
            ? std::max((int64_t)query.getK(), std::min(planCap, (int64_t)query.getRefineCandidates()))
            : std::max((int64_t)query.getK(), boundedDefaultCandidates(query.getK(), planCap)),
        .nprobe = query.getNProbe(), .referenceBreadth = defaultIvfNList(liveNTotal),
        .minScanFraction = query.getMinScanFraction(), .dimFactor = defaultAnnBreadthDimFactor(dims),
        .alpha = tuning.filteredCoverageAlpha, .flatDensity = tuning.flatDomainDensityThreshold, .selector = tuning.selector};
      bool smallField = tuning.routing == Routing::AUTO && liveNTotal < tuning.exactBelowVectors;
      auto plan = KnnPlanner::choose(planSegments, planRequest, tuning.plannerCosts,
                                    query.getExact() || smallField ? Routing::FORCE_EXACT : tuning.routing);
      ExecutionProfileRun* profile = context.planningContext().profiles
          ? context.planningContext().profiles->addQueryProfile(std::format("knn({})", query.getField())) : nullptr;

      // Optionally normalize the query for COSINE - stored vectors were
      // normalized on write, or normalized by the builder for raw-column mode,
      // so we need a unit query for cosine = IP semantics to hold.  Done into a
      // local copy; the caller's span is unmodified.
      std::vector<float> queryBuf;
      const float* queryPtr = query.getQueryVec().data();
      if (metric == (int32_t)luxir::api::VectorMetric::COSINE) {
        queryBuf.assign(query.getQueryVec().begin(), query.getQueryVec().end());
        faiss::fvec_renorm_L2((size_t)dims, 1, queryBuf.data());
        queryPtr = queryBuf.data();
      }

      std::span<const Binding<Owned>> v2dSpan(v2dPerSeg.data(), v2dPerSeg.size());

      int64_t kDocs = query.getK();
      int64_t allEligibleDocs = 0, boundedEligibleDocs = 0;
      bool boundedEngine = false;
      // The similarity threshold seeds interval retention (see the collector).
      // The bounded cut keeps its own floor: PQ and refined RaBitQ estimates
      // are not bounds, so a threshold on them could drop a passing row.
      KnnIntervalCollector<Groups> intervals(kDocs, context.planningContext().memoryTracker, query.getField(),
                                             query.similarityScoreFloor());
      std::vector<EngineSlot<Groups, Owned>> slots;
      slots.reserve(numSegs);
      bool intervalEngine = false;
      // RaBitQ overlays index the rotated space: the query is rotated once
      // per distinct rotation (overlays of one dims share one interned
      // transform) and outlives every engine built below.  Each inner buffer
      // keeps its address when the outer vector grows.
      std::vector<std::pair<const VectorRotation*, std::vector<float>>> rotatedQueries;
      auto rotatedQuery = [&](const VectorRotation* rotation) -> const float* {
        for (const auto& [rot, buf] : rotatedQueries) {
          if (rot == rotation) return buf.data();
        }
        auto& entry = rotatedQueries.emplace_back(rotation, std::vector<float>((size_t)dims));
        rotation->apply(queryPtr, entry.second.data());
        return entry.second.data();
      };
      // RaBitQ query quantization is a search-time knob: the current
      // schema's value applies to every overlay.
      int32_t rabitqQueryBits = query.getFieldType().ann().rabitqQueryBits;
      // Every overlay the plan scans loads together: on cached images, one
      // read round over all of them (header, list sizes and footer each).
      {
        std::vector<const VectorAuxReader*> overlays;
        for (size_t i = 0; i < numSegs; i++) {
          const auto& input = planSegments[i];
          if (plan.ivf[i] && input.vectors > 0 && input.liveVectors != 0 && input.eligibleDocs != 0) {
            overlays.push_back(vauxPerSeg[i]);
          }
        }
        VectorAuxReader::load(overlays);
      }
      for (size_t i = 0; i < numSegs; i++) {
        auto& input = planSegments[i];
        int64_t segCount = input.vectors;
        if (segCount <= 0 || input.liveVectors == 0 || input.eligibleDocs == 0) continue;
        IndexReader::Segment& seg = reader.segments()[i];
        if constexpr (Owned) if (plan.ivf[i]) {
          auto* live = seg.liveDocSet();
          if (input.unfiltered) {
            domains[i] = live;
          } else {
            auto& owner = ctx.reader.segments()[i];
            sourceDomains[i] = query.relation->expand(i,
                DomainHandle::borrowed(v2dPerSeg[i].unitDomain).scoped(owner));
            domains[i] = sourceDomains[i].get();
          }
          input.unfiltered = domains[i] == live;
          input.deletes = live != nullptr;
          input.domain = domains[i] != nullptr;
          input.arrayDomain = domains[i] && domains[i]->type == DocSet::ARRAY;
          assert(input.domainSize == (domains[i] ? domains[i]->card() : seg.maxDoc()));
        }
        DocSet* domain = sourceDomain.empty() ? nullptr : sourceDomain[i];
        // The engines use the complete live-filtered domain from prepare.
        if constexpr (!Owned) assert(domain != nullptr || !seg.hasDeletes());
        VectorAuxReader* vaux = vauxPerSeg[i];
        faiss::IndexIVF* ivf = nullptr;
        if (plan.ivf[i]) {
          if (statsForTests) statsForTests->faissIndexCalls++;
          faiss::Index* idx = vaux->getFaissIndex();
          if (idx != nullptr && idx->ntotal > 0) {
            if (idx->ntotal != segCount) throw std::runtime_error(std::format(
                "KnnQuery: segment FAISS ntotal={} != segment vector count={} for field '{}'",
                idx->ntotal, segCount, query.getField()));
            ivf = dynamic_cast<faiss::IndexIVF*>(idx);
            if (ivf == nullptr) throw std::runtime_error("KnnQuery: vector aux is not an IVF index");
            if (seg.hasDeletes()) {
              auto live = seg.liveDocsShared();
              const auto& bitmap = live->rankLiveBitmap(query.getField(), [&]() {
                ReadFrameBinding binding(ReadFrame::independent(currentReadScope()));
                const auto& info = *segInfos.at(i);
                VectorReader vr(seg.postingsReader(), info, VectorReader::Values::DEFERRED);
                return buildRankLiveBitmap(seg, vr, segCount);
              });
              rankLivePerSeg[i] = std::shared_ptr<const RankLiveBitmap>(std::move(live), &bitmap);
              input.liveVectors = rankLivePerSeg[i]->liveVectors;
            }
          } else {
            plan.ivf[i] = false;
            reasons[i] = "missing or empty ANN index";
          }
        }
        if (ivf != nullptr) {
          // Expansion replaced the estimated child-scan facts with the actual ones.
          if constexpr (Owned) plan.prices[i] = KnnPlanner::price(input, planRequest, tuning.plannerCosts);
          if (input.liveVectors == 0) { reasons[i] = "no live vectors"; continue; }
          if (input.bounded) {
            boundedDocsWithValue += planSegments[i].physicalUnits();
            boundedVectors += segCount; boundedLiveVectors += input.liveVectors;
            anyMultiValued |= Owned || monoHolders[i].has_value();
            boundedEngine = true;
          }
          bool interval = vaux->isRaBitQ() && query.getRefineCandidates() == 0;
          intervalEngine |= interval;
          const float* indexQuery = vaux->getRotation() != nullptr
            ? rotatedQuery(vaux->getRotation())
            : queryPtr;
          slots.push_back({
            .segOrd = (int32_t)i,
            .engine = nullptr,
            .vectorCount = segCount,
            .liveVectorCount = input.liveVectors,
            .ivfEngine = std::make_unique<SegmentIvfScanner<Groups, Owned>>(
                *ivf, (int32_t)i, v2dPerSeg[i], input.unfiltered ? nullptr : domain, rankLivePerSeg[i],
                metric, query.groups, PreparedQuery{indexQuery, (uint8_t)rabitqQueryBits},
                *vaux, rowRaBitQKernel ? 0 : vaux->getLists().blockBytes(), interval ? &intervals : nullptr),
          });
        } else {
          slots.push_back({
            .segOrd = (int32_t)i,
            .engine = std::make_unique<SegmentFlatColumnVectorEngine<Groups, Owned>>(
              (int32_t)i, seg, segInfos.at(i), v2dPerSeg[i], domain,
              dims, metric, query.groups, v2dSpan),
            .vectorCount = segCount,
            .liveVectorCount = input.liveVectors,
            .ivfEngine = nullptr,
          });
        }
        int64_t docs = planSegments[i].selectedUnits();
        allEligibleDocs += docs;
        if (ivf != nullptr && input.bounded) boundedEligibleDocs += docs;
        if (reasons[i] == nullptr) {
          reasons[i] = query.getExact() ? "exact request" : vaux == nullptr ? "no overlay"
              : smallField ? "small field"
              : tuning.routing == Routing::FORCE_EXACT ? "forced exact" : tuning.routing == Routing::FORCE_IVF ? "forced IVF"
              : plan.ivf[i] ? "lowest modeled configuration" : "cheaper exact configuration";
        }
      }
      if (slots.empty()) {
        return emptyResult();
      }
      if (statsForTests) statsForTests->slotsBuilt += (int64_t)slots.size();

      // The bounded policy retains its existing work cap. Interval retention
      // has only the request's opt-in byte ceiling, regardless of input size.
      int64_t cap, selectedLimit, baseReq, kReq, targetDocReq, unitTarget;
      auto refreshTargets = [&]() {
        cap = !boundedEngine ? ntotal
            : std::min(ntotal, std::max((int64_t)1, maxKnnCandidates));
        selectedLimit = intervalEngine || !boundedEngine ? kDocs : std::min(kDocs, cap);

        int64_t avgMult = (!Groups && boundedEngine && anyMultiValued && boundedDocsWithValue > 0)
          ? ceilDivClamped(boundedVectors, boundedDocsWithValue, cap)
          : 1;
        baseReq = kDocs;
        if (boundedEngine) {
          if (query.getRefineCandidates() > 0) {
            baseReq = std::min(cap, std::max(kDocs, (int64_t)query.getRefineCandidates()));
          } else {
            baseReq = boundedDefaultCandidates(kDocs, cap);
          }
          baseReq = std::max(baseReq, kDocs);
        }
        kReq = Groups ? std::min(baseReq, cap) : mulClamped(baseReq, avgMult, cap);
        targetDocReq = boundedEngine
          ? std::min({boundedLiveVectors, boundedEligibleDocs, std::max(kDocs, baseReq)})
          : 0;
        unitTarget = Groups ? kDocs : std::min(kDocs, allEligibleDocs);
      };
      refreshTargets();
      if (kReq <= 0) return emptyResult();
      if (statsForTests) {
        statsForTests->targetDocs += targetDocReq;
        statsForTests->targetUnits += unitTarget;
      }

      std::vector<VectorEngineHit> candidateHits, exactCandidates;
      std::conditional_t<Groups, std::unique_ptr<BoundedHits<true, VectorEngineHit, betterHit, Owned>>, NoGroupState> groupPool;
      int64_t perKey = 1;
      if constexpr (Groups) {
        perKey = boundedEngine ? membersPerGroup(baseReq, kDocs) : 1;
        groupPool = std::make_unique<BoundedHits<true, VectorEngineHit, betterHit, Owned>>(std::min(baseReq, cap), query.groups, v2dSpan, (size_t)perKey);
      }
      boost::unordered_flat_set<uint64_t> seenVectors;
      std::vector<DocHit> docHits;
      boost::unordered_flat_set<uint64_t> seenDocs;
      // Per-segment exactness of the pooled candidates: a segment is marked
      // once any round contributes a possibly-approximate hit from it; the
      // terminal rescore re-reads the column only for marked segments.
      std::vector<char> segApproxInPool(numSegs, 0);
      size_t maxDocHits = (size_t)std::min<int64_t>(targetDocReq, cap);
      size_t maxVectorHits = (size_t)cap;
      candidateHits.reserve((size_t)std::min(kReq, cap));
      seenVectors.reserve((size_t)std::min(kReq, cap));
      docHits.reserve(maxDocHits);
      if constexpr (!Groups) seenDocs.reserve(maxDocHits);

      int64_t ivfLiveTotal = 0, ivfEligibleVectors = 0;
      std::vector<char> activeIvf(numSegs);
      for (const auto& slot : slots) if (slot.ivfEngine) {
        activeIvf[(size_t)slot.segOrd] = true;
        ivfLiveTotal += slot.liveVectorCount;
      }
      std::vector<VectorSearchWork> workBySeg(numSegs);
      // Rank domains can be borrowed in round one. Only pooled exclusion
      // needs a writable copy. The first deepen folds every filtered IVF
      // domain, including interval-only slots, then retires the seen hash.
      // Flat slots retain their doc-granular pooled-exclusion semantics.
      RequestMemResource rankMemory(context.planningContext().memoryTracker, query.getField(), "knn rank eligibility");
      std::vector<RankEligibility> rankEligibility;
      rankEligibility.reserve(numSegs);
      for (size_t i = 0; i < numSegs; i++) rankEligibility.emplace_back(&rankMemory);
      std::vector<std::span<const uint8_t>> eligibleSpans(numSegs);
      // Completion compares against exact work at the folded count once a
      // multi-valued estimate is replaced by the exact eligible-vector count.
      std::vector<double> exactCosts(numSegs);
      for (size_t i = 0; i < numSegs; i++) exactCosts[i] = plan.prices[i].exactCost;
      auto foldDomainAt = [&](size_t i) {
        auto& ranks = rankEligibility[i];
        if (!ranks.bits.empty()) return;
        auto& seg = reader.segments()[i];
        DocSet* domain = sourceDomain[i];
        const auto& info = *segInfos.at(i);
        VectorReader vr(seg.postingsReader(), info, VectorReader::Values::DEFERRED);
        if (KnnPlanner::borrowDomain(planSegments[i])) {
          static_assert(std::endian::native == std::endian::little);
          ranks.bits = {(const uint8_t*)((BitDocSet*)domain)->bits().words,
                        ((size_t)planSegments[i].vectors + 7) / 8};
          ranks.original = domain->card();
        } else {
          ranks.original = foldDomain(vr, *domain, seg.maxDoc(), ranks.owned, workBySeg[i]);
          ranks.bits = ranks.owned;
          if (planSegments[i].vectorsEstimated) {
            auto exact = planSegments[i];
            exact.eligibleVectors = ranks.original;
            exact.vectorsEstimated = false;
            exactCosts[i] = KnnPlanner::price(exact, planRequest, tuning.plannerCosts).exactCost;
          }
        }
        ranks.remaining = ranks.original;
        eligibleSpans[i] = ranks.bits;
      };
      auto activeEligibleVectors = [&](size_t i) {
        if (rankEligibility[i].original >= 0) return rankEligibility[i].original;
        const auto& input = planSegments[i];
        return input.unfiltered ? planSegments[i].liveVectors : std::min(input.eligibleVectors, planSegments[i].liveVectors);
      };
      for (size_t i = 0; i < numSegs; i++)
        if (activeIvf[i] && planSegments[i].vectorsEstimated && tuning.selector != KnnPlanner::Selector::RESOLVE)
          foldDomainAt(i);
      ivfEligibleVectors = 0;
      for (size_t i = 0; i < numSegs; i++) if (activeIvf[i]) ivfEligibleVectors += activeEligibleVectors(i);
      liveNTotal = 0;
      for (const auto& input : planSegments) liveNTotal += input.liveVectors;
      // Over every segment, so completing a slot exactly later leaves it as is.
      int64_t eligibleTotal = 0;
      for (size_t i = 0; i < numSegs; i++) eligibleTotal += activeEligibleVectors(i);
      auto executionEffort = planRequest;
      executionEffort.referenceBreadth = defaultIvfNList(liveNTotal);
      double initialFraction = KnnPlanner::initialScanFraction(executionEffort,
          KnnPlanner::selectivity(eligibleTotal, liveNTotal));
      const double initialNprobe = initialFraction * executionEffort.referenceBreadth;
      for (size_t i = 0; i < numSegs; i++) {
        if (activeIvf[i] && !planSegments[i].unfiltered
            && KnnPlanner::foldFirst(planSegments[i], initialFraction, tuning.selector, tuning.plannerCosts)) foldDomainAt(i);
      }
      double maxFraction = query.getNProbe() > 0 ? initialFraction : 1;
      double targetExamined = query.getNProbe() > 0 ? 0 : initialFraction * ivfEligibleVectors;
      double scanFraction = initialFraction, coveredFraction = 0;
      int64_t eligibleExamined = 0;
      VectorSearchRound round = VectorSearchRound::BREADTH;
      auto baseEngine = std::make_unique<CompositeVectorEngine<Groups, Owned>>(std::move(slots), ivfLiveTotal, kDocs,
            metric, ctx.fanout, query.groups, v2dSpan, intervals, workBySeg,
            query.getNProbe() > 0 ? 0 : tuning.segmentMinListScale * executionEffort.dimFactor);
      VectorEngine* engine = baseEngine.get();
      std::unique_ptr<VectorEngine> wrapperEngine;
      if (engineWrapperForTests) {
        wrapperEngine = engineWrapperForTests(*baseEngine);
        engine = wrapperEngine.get();
      }
      if (statsForTests) {
        statsForTests->initialBudget += initialFraction;
        statsForTests->targetExamined += targetExamined;
      }
      bool firstRound = true;
      bool candidatePoolSorted = true, resumeBoundedDepth = false;
      int64_t roundNumber = 0;
      std::vector<CompletionEvent> completions;

      auto seedRanks = [&](size_t i) {
        if (activeIvf[i] && !planSegments[i].unfiltered) foldDomainAt(i);
        auto& ranks = rankEligibility[i];
        if (ranks.original < 0) {
          auto& live = rankLivePerSeg[i];
          ranks.original = live ? live->liveVectors : planSegments[i].vectors;
          if (live) ranks.bits = {live->bits, live->numBytes};
        }
        ranks.remaining = ranks.original;
        eligibleSpans[i] = ranks.bits;
      };
      bool seenFolded = false;
      auto foldSeen = [&]() {
        if (seenFolded) return;
        seenFolded = true;
        seenFoldsForTests.fetch_add(1, std::memory_order_relaxed);
        for (size_t i = 0; i < numSegs; i++) if (activeIvf[i] || !plan.ivf[i]) seedRanks(i);
        for (uint64_t key : seenVectors) {
          size_t i = (size_t)(key >> PACK_RANK_BITS);
          int64_t rank = (int64_t)(key & (((uint64_t)1 << PACK_RANK_BITS) - 1));
          [[maybe_unused]] bool fresh = rankEligibility[i].clear(rank, planSegments[i].vectors, workBySeg[i]);
          assert(fresh);
          eligibleSpans[i] = rankEligibility[i].bits;
        }
        seenVectors = boost::unordered_flat_set<uint64_t>{};
      };
      auto markSeen = [&](int32_t segOrd, int64_t valueRank) -> bool {
        size_t i = (size_t)segOrd;
        if (!seenFolded) {
          bool fresh = seenVectors.insert(packSegRank(segOrd, valueRank)).second;
          if (fresh && rankEligibility[i].original >= 0) rankEligibility[i].remaining--;
          return fresh;
        }
        bool fresh = rankEligibility[i].clear(valueRank, planSegments[i].vectors, workBySeg[i]);
        eligibleSpans[i] = rankEligibility[i].bits;
        if (!fresh) staleHitsForTests.fetch_add(1, std::memory_order_relaxed);
        return fresh;
      };

      // At a joined boundary, predict only the tasks the next round would
      // run. List sizes are exact; unseen-list yield assumes the remaining
      // domain is independent within the unscanned population. Depth uses
      // the fresh rank count. Observed extra-bit survival replaces its seed.
      // Null next is the terminal boundary: no further scan, only the exact
      // reads of the interval records that survived it.
      auto tryComplete = [&](const VectorSearchRequest* next) {
        if (tuning.completion == Completion::OFF || query.getNProbe() > 0) return false;
        bool force = tuning.completion == Completion::FORCE;
        if (force && next == nullptr) return false; // Already forced at this boundary.
        auto projected = force || next == nullptr ? std::vector<VectorSearchWork>(numSegs) : baseEngine->preview(*next);
        std::vector<int64_t> survivors(numSegs);
        if (intervalEngine && !force) intervals.likelyReads(survivors);
        std::vector<size_t> selected;
        for (size_t i = 0; i < numSegs; i++) if (activeIvf[i]) {
          auto& w = projected[i];
          if (!force && next != nullptr && w.ivfRounds == 0) continue; // No work on this slot.
          if (next == nullptr && planSegments[i].bounded) continue;
          const auto& input = planSegments[i];
          const auto& spent = workBySeg[i];
          int64_t eligible = activeEligibleVectors(i);
          int64_t population = input.vectors;
          if (next == nullptr) {
            // Nothing is scanned at the terminal boundary.
          } else if (next->round == VectorSearchRound::DEPTH) {
            if (rankEligibility[i].remaining >= 0) eligible = rankEligibility[i].remaining;
          } else {
            population -= spent.physicalEntries - spent.depthEntries;
            eligible -= spent.newListSelectorPasses;
          }
          double rate = std::clamp((double)std::max((int64_t)0, eligible) / std::max((int64_t)1, population), 0.0, 1.0);
          w.selectorPasses = (int64_t)std::ceil(w.physicalEntries * rate);
          if (!input.unfiltered || input.deletes || input.bounded || !eligibleSpans[i].empty()) w.selectorBitmap = w.physicalEntries;
          else w.selectorNone = w.physicalEntries;
          if (input.codec == KnnPlanner::Codec::PQ) w.pqScores = w.selectorPasses;
          else {
            w.oneBitScores = w.selectorPasses;
            if (KnnPlanner::usesBlocks(input)) {
              auto share = KnnPlanner::blockShare(input.dims, rate);
              w.blockRows = (int64_t)std::ceil(w.physicalEntries * share.rows);
              w.blockScores = std::min(w.oneBitScores, (int64_t)std::ceil(w.physicalEntries * share.scores));
            }
            double survival = spent.oneBitScores ? (double)spent.extraBitScores / spent.oneBitScores : tuning.plannerCosts.extraBitSurvival(input.dims);
            if (input.rabitqBits > 1) w.extraBitScores = (int64_t)std::ceil(w.oneBitScores * survival);
          }
          double marginal = tuning.plannerCosts.price(KnnPlanner::actualWork(input, w));
          // The first deepen folds a still-resolving domain before scanning.
          if (next != nullptr && !input.unfiltered && rankEligibility[i].original < 0)
            marginal += tuning.plannerCosts.price(KnnPlanner::foldWork(input));
          if (next != nullptr && segApproxInPool[i] && rankEligibility[i].owned.empty()
              && (input.unfiltered || KnnPlanner::borrowDomain(input)))
            marginal += ((input.vectors + 63) / 64) * tuning.plannerCosts.units[KnnPlanner::FOLD_WORD];
          // Interval survivors grow with the entries scanned, and each costs
          // a full-precision read at the end.
          double reads = input.bounded ? 0 : (double)survivors[i]
              * ((double)(spent.physicalEntries + w.physicalEntries) / std::max((int64_t)1, spent.physicalEntries));
          marginal += KnnPlanner::terminalCost(reads, reads * input.dims, tuning.plannerCosts);
          double cumulative = next == nullptr ? 0 : tuning.plannerCosts.price(KnnPlanner::actualWork(input, spent));
          double exact = exactCosts[i];
          if (!force && cumulative + marginal <= exact) continue;
          completions.push_back({(int32_t)i, roundNumber, force ? "forced" : next == nullptr ? "terminal" : marginal > exact ? "marginal" : "cumulative",
              exact, marginal, cumulative, spent.physicalEntries, spent.ivfRounds});
          selected.push_back(i);
        }
        if (selected.empty()) return false;
        intervals.dropSegments(selected);
        for (size_t i : selected) {
          auto& seg = reader.segments()[i];
          DocSet* domain = sourceDomain.empty() ? nullptr : sourceDomain[i];
          baseEngine->complete((int32_t)i, std::make_unique<SegmentFlatColumnVectorEngine<Groups, Owned>>(
              (int32_t)i, seg, segInfos.at(i), v2dPerSeg[i], domain,
              dims, metric, query.groups, v2dSpan));
          activeIvf[i] = false;
          eligibleSpans[i] = {};
          if (planSegments[i].bounded) segApproxInPool[i] = false;
        }

        ivfLiveTotal = ivfEligibleVectors = eligibleExamined = 0;
        boundedDocsWithValue = boundedVectors = boundedLiveVectors = boundedEligibleDocs = 0;
        boundedEngine = anyMultiValued = false;
        for (size_t i = 0; i < numSegs; i++) if (activeIvf[i]) {
          const auto& input = planSegments[i];
          ivfLiveTotal += planSegments[i].liveVectors;
          ivfEligibleVectors += activeEligibleVectors(i);
          eligibleExamined += workBySeg[i].newListSelectorPasses;
          if (input.bounded) {
            boundedEngine = true; anyMultiValued |= Owned || input.multi;
            boundedDocsWithValue += input.physicalUnits(); boundedVectors += input.vectors;
            boundedLiveVectors += planSegments[i].liveVectors; boundedEligibleDocs += input.selectedUnits();
          }
        }
        if (ivfLiveTotal == 0) initialFraction = 0;
        targetExamined = initialFraction * ivfEligibleVectors;
        coveredFraction = baseEngine->coveredFraction();
        refreshTargets();
        selectedLimit = kDocs; // Completion witnesses bypass approximate caps.
        maxVectorHits = (size_t)cap;

        if constexpr (Groups) {
          // Group admission can evict another slot's members. Reopen the
          // active bounded ranks so covered lists can restore those members.
          candidateHits.clear(); docHits.clear(); seenDocs.clear(); seenVectors.clear();
          candidatePoolSorted = true;
          perKey = boundedEngine ? membersPerGroup(baseReq, kDocs) : 1;
          groupPool = std::make_unique<BoundedHits<true, VectorEngineHit, betterHit, Owned>>(
              std::min(baseReq, cap), query.groups, v2dSpan, (size_t)perKey);
          for (size_t i = 0; i < numSegs; i++) if (activeIvf[i] && planSegments[i].bounded) {
            rankEligibility[i].reset(); eligibleSpans[i] = {}; segApproxInPool[i] = false;
            if (seenFolded) seedRanks(i);
          }
          resumeBoundedDepth = boundedEngine && baseEngine->hasCoveredBounded();
        } else {
          // Documents never evict across slots. Preserve active nominees and
          // their exclusions; collapseCandidates rebuilds docHits next round.
          auto completed = [&](size_t i) { return plan.ivf[i] && !activeIvf[i]; };
          std::erase_if(candidateHits, [&](const auto& hit) { return completed((size_t)hit.segOrd); });
          boost::unordered::erase_if(seenVectors, [&](uint64_t key) { return completed((size_t)(key >> PACK_RANK_BITS)); });
          resumeBoundedDepth = boundedEngine && baseEngine->hasCoveredBounded();
        }
        intervals.resetBoundedUnits();
        round = VectorSearchRound::COMPLETION;
        scanFraction = coveredFraction;
        return true;
      };

      bool candidatesExhausted = true;

      // Coverage, bounded fill, units and eligible-examined work are separate
      // obligations. Interval state persists across breadth rounds and never
      // asks for depth. Exact reads remain terminal, after scanning finishes.
      for (;;) {
        VectorSearchRequest request{
          .query = queryPtr,
          .dims = dims,
          .candidates = kReq,
          .scanFraction = scanFraction,
          .round = round,
          .eligible = std::span<const std::span<const uint8_t>>(eligibleSpans),
          .perKey = perKey,
        };
        VectorSearchResult result = engine->search(request);
        roundNumber++;
        coveredFraction = result.coveredFraction;
        eligibleExamined += result.work.newListSelectorPasses;
        if (statsForTests) {
          statsForTests->rounds++;
          if (firstRound) {
            statsForTests->firstRoundLists += result.work.listSetups;
            statsForTests->firstRoundLiveVectors += result.work.newListLiveVectors;
          }
        }
        firstRound = false;

        candidatesExhausted = (result.boundedSelection == VectorSelection::COMPLETE) && result.breadthExhausted;
        size_t appendStart = candidateHits.size();
        bool freshDocuments = false;
        std::vector<char> roundExactSeg;
        if (!result.scoresAreExact && !result.exactSegOrds.empty()) {
          roundExactSeg.assign(numSegs, 0);
          for (int32_t s : result.exactSegOrds) {
            if (s >= 0 && (size_t)s < numSegs) roundExactSeg[(size_t)s] = 1;
          }
        }
        for (const auto& hit : result.hits) {
          bool exactHit = result.scoresAreExact || (!roundExactSeg.empty() && roundExactSeg[(size_t)hit.segOrd]);
          if (exactHit) {
            exactCandidates.push_back(hit);
            continue;
          }
          if constexpr (!Groups) if (candidateHits.size() >= maxVectorHits) continue;
          if (markSeen(hit.segOrd, hit.valueRank)) {
            if constexpr (Groups) {
              freshDocuments = true;
              groupPool->offer(hit);
            } else candidateHits.push_back(hit);
            segApproxInPool[(size_t)hit.segOrd] = 1;
          }
        }
        if constexpr (Groups) candidateHits = groupPool->take();
        bool appended = Groups ? freshDocuments : candidateHits.size() != appendStart;
        if (appended) {
          candidatePoolSorted = false;
        }

        if (!candidatePoolSorted) {
          if constexpr (!Groups) sortCandidatesByScore(candidateHits);
          candidatePoolSorted = true;
        }
        collapseCandidates<Owned>(candidateHits, v2dSpan, targetDocReq, docHits, seenDocs);

        // Exact witnesses bypass the approximate budget, including its fill
        // test: otherwise overlapping keys could fill R documents across the
        // two channels without reaching k groups under the approximate cap.
        int64_t pooled = (int64_t)docHits.size();
        size_t poolSize = candidateHits.size();
        if constexpr (Groups) if (boundedEngine) {
          pooled = (int64_t)groupPool->size();
          poolSize = groupPool->size();
        }
        bool boundedDone = !boundedEngine || pooled >= targetDocReq || poolSize >= maxVectorHits;
        intervals.resetBoundedUnits();
        UnitKeyReader<Groups> keyReader(query.groups);
        for (const auto& hit : candidateHits) {
          int32_t doc = v2dSpan[(size_t)hit.segOrd].resolveUnit(hit.valueRank);
          const auto* key = keyReader.read(hit.segOrd, doc);
          if (key) intervals.observeBounded(*key);
        }
        intervals.compact();
        // Under a similarity threshold, a round that examined eligible vectors
        // and admitted none that can reach it ends the search for more units:
        // anything further out would be dropped by the threshold. Bounded
        // estimates are not bounds, so a bounded slot keeps the unit rule.
        int64_t admitted = intervals.takeAdmitted();
        bool unitsFilled = intervals.unitCount() >= (size_t)unitTarget
            || (intervals.hasMinimum() && intervalEngine && !boundedEngine && admitted == 0
                && result.work.newListSelectorPasses > 0);
        // Independent filters fluctuate around f*E. Two sqrt(target) is
        // conservative binomial slack; keep tiny/full-coverage targets exact.
        double slack = targetExamined >= 64 && initialFraction < 1
            ? std::min(2 * std::sqrt(targetExamined), targetExamined * 0.25) : 0;
        bool examinedDone = (double)eligibleExamined >= targetExamined - slack;
        // FORCE exercises completion even when round one already filled or
        // exhausted the ANN arm. Production completion only prices more work.
        if (tuning.completion == Completion::FORCE && tryComplete(&request)) continue;
        bool coverageDone = coveredFraction + 1e-15 >= initialFraction || result.breadthExhausted;
        if (boundedDone && unitsFilled && examinedDone && coverageDone) {
          if (tryComplete(nullptr)) continue;
          break;
        }
        // A full candidate pool cannot take another hit, so wider scans would
        // be wasted work whatever the remaining obligations.
        if (!intervalEngine && poolSize >= maxVectorHits) break;

        // DEPTH: document mode projects the pool size needed for targetDocReq
        // docs from observed docs-per-candidate yield, then requests only
        // the INCREMENT over the banked pool: post-fold every engine returns
        // fresh hits on top of it (eligible exclusion), so re-requesting the
        // cumulative depth would overshoot the projection by the pool size,
        // compounding across rounds.  Floored at the doc deficit so a
        // degenerate projection still progresses.  `appended` is the
        // termination backstop: a round that added nothing fresh and still
        // claims an unexhausted pool (a conforming engine cannot - fresh
        // hits or bounded completion) must not loop at the same shape.
        if (!boundedDone && (resumeBoundedDepth || (result.boundedSelection == VectorSelection::MORE_DEPTH && appended))
            && (int64_t)poolSize < cap) {
          bool restarting = std::exchange(resumeBoundedDepth, false) && Groups;
          // A restarted epoch already has a fresh budget from refreshTargets.
          if (!restarting) {
            if constexpr (Groups) {
              // A deficit-sized fresh cut can spend every slot on keys already
              // at their cap in the pool. A full R cut avoids that starvation:
              // if it fills, union-then-recut can fill R pooled documents too.
              kReq = std::min(baseReq, cap);
            } else {
              int64_t pool = (int64_t)candidateHits.size();
              int64_t want = projectedKReq(pool, targetDocReq, (int64_t)docHits.size(), cap);
              kReq = std::min(cap - pool,
                              std::max(targetDocReq - (int64_t)docHits.size(),
                                       want - pool));
            }
          }
          auto next = request;
          next.round = VectorSearchRound::DEPTH; next.candidates = kReq;
          if (tryComplete(&next)) continue;
          foldSeen();
          round = VectorSearchRound::DEPTH;
          continue;
        }

        if (!result.breadthExhausted && coveredFraction + 1e-15 < maxFraction) {
          double target = std::max(result.nextFraction, initialFraction);
          if (!boundedDone) target = std::max(target,
              projectedScanFraction(coveredFraction, (double)targetDocReq, (double)pooled));
          if (!unitsFilled) target = std::max(target,
              projectedScanFraction(coveredFraction, (double)unitTarget, (double)intervals.unitCount()));
          if (!examinedDone) target = std::max(target,
              projectedScanFraction(coveredFraction, targetExamined, (double)eligibleExamined));
          // The next whole list may overshoot the pin; allocation stops as
          // soon as the capped fraction is reached, just as in round one.
          scanFraction = std::min(target, maxFraction);
          auto next = request;
          next.round = VectorSearchRound::BREADTH; next.scanFraction = scanFraction; next.candidates = kReq;
          if (tryComplete(&next)) continue;
          round = VectorSearchRound::BREADTH;
          foldSeen();
          continue;
        }

        if (tryComplete(nullptr)) continue;
        break;
      }

      // Both terminal stages read in segment/value-rank order. Bounded
      // candidates are mandatory seed reads; interval records bypass their cut.
      candidateHits.insert(candidateHits.end(), exactCandidates.begin(), exactCandidates.end());
      // Reprice the planner's static read prior with what the scan observed.
      // Bounded reads stay priced by their shared budget.
      double observedIntervalReads = -1;
      if (intervalEngine && (statsForTests || profile)) {
        std::vector<int64_t> survivors(numSegs);
        intervals.likelyReads(survivors);
        observedIntervalReads = (double)std::accumulate(survivors.begin(), survivors.end(), (int64_t)0);
      }
      if (statsForTests && intervalEngine) {
        statsForTests->retainedPeak += (int64_t)intervals.peakRetained();
        statsForTests->retainedTerminal += (int64_t)intervals.retained().size();
      }
      rescoreAndCollapseCandidates<Groups, Owned>(candidateHits, intervals, reader, segInfos, v2dSpan,
          segApproxInPool, queryPtr, dims, metric,
          selectedLimit, docHits, ctx.fanout, workBySeg, query.groups);
      // If terminal T exceeds the witness floor, k distinct exact seeds
      // already support it. Per-unit skips also have a better exact member.
      // Thus valid intervals must leave k exact units at or above the floor.
      int64_t floorShortfall = intervalEngine ? intervals.unsupportedFloorShortfall(docHits) : 0;
      if (statsForTests) {
        statsForTests->unsupportedFloors += floorShortfall > 0;
        statsForTests->unsupportedFloorShortfall += floorShortfall;
        statsForTests->coveredFraction += coveredFraction;
        for (const auto& work : workBySeg) statsForTests->addWork(work);
        statsForTests->switches += (int64_t)completions.size();
        { std::lock_guard lock(statsForTests->workMutex);
          statsForTests->segmentWork = workBySeg; statsForTests->completions = completions; }
        for (size_t i = 0; i < numSegs; i++) if (plan.ivf[i] && rankEligibility[i].original >= 0) {
          statsForTests->foldedEligible += rankEligibility[i].original;
          statsForTests->foldedRemaining += rankEligibility[i].remaining;
        }
      }

      if (statsForTests || profile) {
        auto modeled = KnnPlanner::exactTotals(planSegments, plan.prices, planRequest);
        for (size_t i = 0; i < numSegs; i++) if (plan.ivf[i])
          KnnPlanner::addIvf(modeled, planSegments[i], plan.prices[i], 1);
        auto effort = KnnPlanner::effort(modeled, planRequest);
        double selectors = 0;
        for (size_t i = 0; i < numSegs; i++) if (plan.ivf[i])
          selectors += KnnPlanner::selectorCost(plan.prices[i], effort.initial, effort.coverage > effort.initial);
        plan.cost = KnnPlanner::totalCost(modeled, planRequest, tuning.plannerCosts, selectors);
        auto listsProbed = profile ? baseEngine->listsProbedBySegment() : std::vector<size_t>{};
        double priorReads = KnnPlanner::terminalReads(modeled, effort.coverage, planRequest.k);
        double predictedReads = priorReads;
        double predictedDims = KnnPlanner::terminalDims(modeled, effort.coverage, planRequest.k);
        if (observedIntervalReads >= 0) {
          double priorInterval = KnnPlanner::intervalTerminalReads(modeled, effort.coverage, planRequest.k);
          predictedReads += observedIntervalReads - priorInterval;
          if (modeled.intervalReads > 0)
            predictedDims += (observedIntervalReads - priorInterval) * modeled.intervalDims / modeled.intervalReads;
        }
        if (statsForTests) {
          statsForTests->predictedTerminalReads += predictedReads;
          statsForTests->predictedCost += plan.cost;
          statsForTests->modeledActualCost += tuning.plannerCosts.requestCost;
        }
        bool ivfRequestPending = true;
        bool floorDiagnosticPending = intervalEngine;
        for (size_t i = 0; i < numSegs; i++) {
          const auto& input = planSegments[i];
          const auto& work = workBySeg[i];
          if (input.eligibleDocs == 0 || input.liveVectors == 0) continue;
          auto features = KnnPlanner::actualWork(input, work);
          // Attribute the shared request charge to the first executed IVF
          // piece for reporting, including queries that later complete exactly.
          bool firstIvfPiece = work.ivfRounds > 0 && std::exchange(ivfRequestPending, false);
          if (firstIvfPiece) features[KnnPlanner::IVF_REQUEST] = 1;
          if (statsForTests) {
            (plan.ivf[i] ? statsForTests->plannedIvf : statsForTests->plannedExact)++;
            statsForTests->modeledActualCost += tuning.plannerCosts.price(features);
            for (size_t f = 0; f < features.size(); f++) {
              statsForTests->costWork[f] += features[f];
              if (!plan.ivf[i]) statsForTests->predictedExactWork[f] += plan.prices[i].exact[f];
            }
          }
          if (profile) {
            auto& piece = profile->pieces[i];
            piece.wire.kind = "knn"; piece.wire.segment = (int32_t)i;
            piece.wire.max_doc = ctx.reader.segments()[i].maxDoc();
            piece.wire.strategy = plan.ivf[i] ? "ivf" : "exact";
            piece.wire.cardinality = input.selectedUnits(); piece.wire.domain_size = input.domainSize;
            if constexpr (Owned) {
              piece.wire.domain_size = input.ownerVisits;
              piece.details.push_back(std::format("source_rows={}; source_domain_size={}", input.eligibleDocs, input.domainSize));
            }
            // Shared query state is reported once, on the first active piece.
            if (std::exchange(floorDiagnosticPending, false)) {
              piece.details.push_back(std::format("query_unsupported_floors={}; query_unsupported_floor_shortfall={}",
                  floorShortfall > 0 ? 1 : 0, floorShortfall));
            }
            piece.details.push_back(std::format("reason={}; eligible_vectors={}{}; exact_cost={}; ivf_scan_cost_at_predicted_coverage={}; ivf_linear={}; ivf_fixed={}",
                reasons[i], input.eligibleVectors, input.vectorsEstimated ? " (estimated)" : "",
                plan.prices[i].exactCost, effort.coverage * plan.prices[i].a + plan.prices[i].b
                    + KnnPlanner::selectorCost(plan.prices[i], effort.initial, effort.coverage > effort.initial),
                plan.prices[i].a, plan.prices[i].b));
            piece.details.push_back(std::format("predicted_coverage={}; predicted_total={}; predicted_ivf_rounds={}; predicted_terminal_dims={}; predicted_terminal_reads={}; prior_terminal_reads={}; rounds={}; coverage={}; entries={}; selector_passes={}; terminal_reads={}",
                KnnPlanner::coverage(modeled, planRequest), plan.cost, KnnPlanner::rounds(modeled, planRequest),
                predictedDims, predictedReads, priorReads, work.rounds,
                plan.ivf[i] ? (double)work.newListLiveVectors / std::max((int64_t)1, planSegments[i].liveVectors) : 1,
                work.physicalEntries, work.selectorPasses, work.seedReads + work.remainingReads));
            if (firstIvfPiece)
              piece.details.push_back(std::format("reference_nlist={}; initial_nprobe={:.6g}",
                  executionEffort.referenceBreadth, initialNprobe));
            if (work.ivfRounds > 0)
              piece.details.push_back(std::format("segment_nlist={}; lists_probed={}", input.nlist, listsProbed[i]));
            for (size_t f = 0; f < features.size(); f++)
              piece.details.push_back(std::format("{}={}", KnnPlanner::unitNames[f], features[f]));
            for (const auto& event : completions) if ((size_t)event.segment == i)
              piece.details.push_back(std::format("completion_round={}; reason={}; exact_cost={}; marginal_cost={}; cumulative_cost={}",
                  event.round, event.reason, event.exact, event.marginal, event.cumulative));
            piece.complete = true;
          }
        }
      }

      // Interval retention drops values below the similarity threshold before
      // the exact rescore, so a list it cut may be short by the threshold's
      // doing. A threshold that dropped nothing leaves the check as it was.
      bool thresholdPruned = intervalEngine && intervals.minimumDropped();
      if constexpr (Groups) {
        candidatesExhausted &= !groupPool->truncated && selectedLimit >= kDocs;
        if ((int64_t)docHits.size() < kDocs && ctx.warnings && !thresholdPruned) {
          ctx.warnings->warnOnce("knn_group_underfill", std::format(
              "field '{}': returned {} of k={} groups; candidates_exhausted={}",
              query.field, docHits.size(), kDocs, candidatesExhausted));
        }
      } else if ((int64_t)docHits.size() < std::min(kDocs, allEligibleDocs) && ctx.warnings && !thresholdPruned) {
        // Check before the similarity threshold, which may drop hits by design.
        ctx.warnings->warnOnce("knn_underfill", std::format(
            "field '{}': returned {} of k={} docs; eligible_docs={}; nprobe_pinned={}",
            query.field, docHits.size(), kDocs, allEligibleDocs, query.getNProbe() > 0));
      }

      // The similarity threshold drops hits from the k nearest rather than
      // reaching past them, so fewer than k docs may remain (Elasticsearch
      // knn.similarity semantics). Scores are exact here: the refine pass
      // (or an all-exact pool) produced them.
      if (query.getSimilarity().has_value()) {
        float floor = query.similarityScoreFloor();
        std::erase_if(docHits, [floor](const DocHit& hit) {
          return !(hit.score >= floor);
        });
      }

      if (keepsSelection(ctx)) query.selection->record(docHits, ctx.reader.segments().size());

      // Boost is applied only after the raw-similarity top-k cut, so it can
      // change scores (including zeroing them) but never the retained docs.
      if (boost != 1.0f) {
        for (auto& hit : docHits) hit.score *= boost;
      }

      if ((int64_t)docHits.size() < kDocs && cap < ntotal) {
        LOG_DEBUG("KnnQuery: {} of k={} docs for field '{}' at candidate cap {}",
                  docHits.size(), kDocs, query.getField(), cap);
      }

      // Materialize the per-segment hit arrays, sorted by docId.
      std::sort(docHits.begin(), docHits.end(), [](const DocHit& a, const DocHit& b) {
        return (a.segOrd == b.segOrd) ? (a.docId < b.docId) : (a.segOrd < b.segOrd);
      });
      for (size_t r = 0; r < docHits.size();) {
        int32_t ord = docHits[r].segOrd;
        size_t j = r + 1;
        while (j < docHits.size() && docHits[j].segOrd == ord) j++;
        auto& out = perSegHits[(size_t)ord];
        out.reserve(j - r);
        for (size_t i = r; i < j; i++) {
          out.push_back({docHits[i].docId, docHits[i].score});
        }
        r = j;
      }

      return std::make_unique<KnnPreparedWeight>(std::move(perSegHits));
    }

    Query::Scorer* createScorerImpl(MemPool& target, IndexReader::Segment& segment) override {
      unused(target, segment);
      return nullptr;
    }

    Query::ScorerSupplier* scorerSupplierImpl(
        MemPool& target, IndexReader::Segment& segment,
        Query::SupplierExecutionMode executionMode) override {
      unused(target, segment);
      refuseRawMembership(executionMode);
      return nullptr;
    }

  private:
    // The composite allocates lists across segments; each scanner owns only
    // immutable segment/query inputs. Distance computers and key readers are
    // task-local, while the bounded cut spans every chunk and segment.
    template <bool Groups, bool Owned> class SegmentIvfScanner {
      const CollapsePlan* groupPlan;
      // The overlay, which validates a list's amplitudes on its first scan.
      const VectorAuxReader& overlay;
      size_t blockBytes;  // 0: score rows only
      KnnIntervalCollector<Groups>* intervals;

      // Before folding a filtered domain, resolve each list rank to its doc.
      class LocalDomainSelector {
        const SegV2D& v2d;
        DocSet* domain;
        mutable int64_t resolves = 0;

      public:
        LocalDomainSelector(const SegV2D& v2d, DocSet* domain) noexcept
          : v2d(v2d), domain(domain) {}

        LUXIR_INLINE bool contains(uint32_t rank) const {
          resolves++;
          return domain->get(v2d.resolve(rank));
        }
        void addWork(VectorSearchWork& work) const {
          (v2d.mono ? work.resolveMono : v2d.sel ? work.resolveSelect : work.resolveIdentity) += resolves;
          if (domain->type == DocSet::ARRAY)
            work.arraySteps += resolves * (int64_t)KnnPlanner::arraySteps(domain->card());
          else work.bitProbes += resolves;
        }
      };

      faiss::IndexIVF& ivf;
      faiss::IndexIVFRaBitQ* rabitq;
      // The overlay's file-backed lists (VectorAuxReader::getLists). A direct
      // image's lists are read in place; a cached image's from the bytes the
      // engine's round pinned. Ids are read as uint32, never through the
      // widening get_ids().
      const OverlayInvertedLists& lists;
      int32_t segOrd;
      const Binding<Owned>& v2d;
      // LiveDocs caches this view per field and delete generation. The list
      // allocator and unfiltered scans use the same rank-space liveness bits.
      std::shared_ptr<const RankLiveBitmap> rankLive;
      // Only restricted scans resolve ranks through this child-row predicate.
      DocSet* restrictedDomain;
      int32_t metric;
      // Owned by prepareUnit(): canonical for PQ, rotated for RaBitQ.
      const PreparedQuery preparedQuery;

      // A supplied rank domain is complete: no resolution follows a bitmap
      // probe. Before folding, only the filtered round-one path resolves.
      // Own selector storage for the duration of each scan task.
      class RoundSelector {
        const uint8_t* bitmap = nullptr;
        std::optional<LocalDomainSelector> domainSel;

      public:
        RoundSelector(const SegmentIvfScanner& eng,
                      const VectorSearchRequest& request) {
          std::span<const uint8_t> elig =
            (size_t)eng.segOrd < request.eligible.size()
              ? request.eligible[(size_t)eng.segOrd]
              : std::span<const uint8_t>{};
          if (!elig.empty()) {
            bitmap = elig.data();
          } else if (eng.restrictedDomain) {
            assert(request.round == VectorSearchRound::BREADTH);
            domainSel.emplace(eng.v2d, eng.restrictedDomain);
          } else if (eng.rankLive) {
            bitmap = eng.rankLive->bits;
          }
        }

        RoundSelector(const RoundSelector&) = delete;
        RoundSelector& operator=(const RoundSelector&) = delete;

        // Dispatch once per scan so the per-code loop can inline the probe.
        template <class Scan>
        VectorSearchWork withProbe(int64_t numVectors, Scan&& scan) const {
          if (bitmap) return scan([bits = bitmap, numVectors](uint32_t id) LUXIR_INLINE {
            assert(id < numVectors);
            unused(numVectors);
            return (bits[(size_t)id >> 3] >> (id & 7)) & 1;
          });
          if (domainSel) return scan([sel = &*domainSel](uint32_t id) LUXIR_INLINE {
            return sel->contains(id);
          });
          return scan(nullptr);
        }

        void addWork(VectorSearchWork& work) const {
          if (domainSel) domainSel->addWork(work);
          else if (bitmap) work.selectorBitmap += work.physicalEntries;
          else work.selectorNone += work.physicalEntries;
        }
      };

      class BoundedResultHandler final : public faiss::ResultHandler {
        BoundedScanCut<Groups, Owned>& cut;
        typename BoundedScanCut<Groups, Owned>::Batch batch;
        int32_t metric, segment;
        float lastFloor = NAN;
        const Binding<Owned>& v2d;
        struct GroupState {
          CollapseKeyReader reader;
          BoundedHits<true, VectorEngineHit, betterHit, Owned> local;
          GroupState(const CollapsePlan& plan, int32_t segment, int64_t limit, size_t perKey)
              : reader(plan), local(limit, &plan, {}, perKey) { reader.setSegment(segment); }
        };
        [[no_unique_address]] std::conditional_t<Groups,
            std::unique_ptr<GroupState>, NoGroupState> groups;

      public:
        BoundedResultHandler(BoundedScanCut<Groups, Owned>& cut, int32_t metric, int32_t segment,
                             const Binding<Owned>& v2d, const CollapsePlan* plan,
                             int64_t localLimit, size_t perKey)
            : cut(cut), metric(metric), segment(segment), v2d(v2d) {
          if constexpr (Groups) {
            groups = std::make_unique<GroupState>(*plan, segment, localLimit, perKey);
          }
          updateThreshold();
        }
        void updateThreshold() {
          float score = cut.floorScore();
          if constexpr (Groups) {
            if (const auto* local = groups->local.floor()) score = std::max(score, local->score);
          }
          if (score != lastFloor) {
            threshold = distanceThreshold(score, metric);
            lastFloor = score;
          }
        }
        void flush() {
          if (batch.size != 0) cut.offer(batch);
          updateThreshold();
        }
        bool add_result(float distance, faiss::idx_t rank) override {
          if (rank < 0) return false; // A dense PQ block's non-member.
          float score = scoreFromDist(distance, metric);
          if (score < cut.floorScore()) return false;
          if constexpr (Groups) {
            int32_t doc = v2d.resolveUnit(rank);
            const auto* key = groups->reader.read(segment, doc);
            if (key == nullptr) return false;
            // A capped local top-R contains every possible global winner.
            // Reject hot-group members before copying keys or locking the cut.
            if (!groups->local.offerKey({score, segment, rank}, *key, doc)) return false;
            batch.groups.keys[batch.size] = *key;
            batch.groups.docs[batch.size] = doc;
          }
          batch.hits[batch.size++] = {score, segment, rank};
          if (batch.size == cut.batchSize()) flush();
          else updateThreshold();
          return true;
        }
      };

      class IntervalResultHandler {
        KnnIntervalCollector<Groups>& collector;
        typename KnnIntervalCollector<Groups>::Batch batch;
        int32_t metric, segment;
        float lastFloor = NAN;
        const Binding<Owned>& v2d;
        UnitKeyReader<Groups> reader;
      public:
        float threshold;
        IntervalResultHandler(KnnIntervalCollector<Groups>& collector, int32_t metric, int32_t segment,
                              const Binding<Owned>& v2d, const CollapsePlan* plan)
            : collector(collector), batch(collector.memoryResource()), metric(metric), segment(segment),
              v2d(v2d), reader(plan) {
          batch.reserve(64);
          updateThreshold();
        }
        float floorScore() const { return collector.floorScore(); }
        void updateThreshold() {
          float score = floorScore();
          if (score != lastFloor) {
            threshold = distanceThreshold(score, metric);
            lastFloor = score;
          }
        }
        void flush() {
          if (!batch.empty()) collector.offer(batch);
          updateThreshold();
        }
        void offer(float score, float lower, float upper, int64_t rank) {
          if (upper < floorScore()) return;
          int32_t doc = v2d.resolveUnit(rank);
          const auto* key = reader.read(segment, doc);
          if (key == nullptr) return;
          batch.emplace_back(VectorEngineHit{score, segment, rank}, lower, upper, *key,
                             collector.memoryResource());
          if (batch.size() == 64) flush();
        }
      };

    public:
      SegmentIvfScanner(faiss::IndexIVF& ivf, int32_t segOrd,
                        const Binding<Owned>& v2d, DocSet* restrictedDomain,
                        std::shared_ptr<const RankLiveBitmap> rankLive, int32_t metric,
                        const CollapsePlan* groupPlan, PreparedQuery preparedQuery,
                        const VectorAuxReader& overlay, size_t blockBytes, KnnIntervalCollector<Groups>* intervals)
          : groupPlan(groupPlan), overlay(overlay), blockBytes(blockBytes), intervals(intervals), ivf(ivf),
            rabitq(dynamic_cast<faiss::IndexIVFRaBitQ*>(&ivf)),
            lists(overlay.getLists()), segOrd(segOrd), v2d(v2d), rankLive(std::move(rankLive)), restrictedDomain(restrictedDomain),
            metric(metric), preparedQuery(preparedQuery) {
        assert(preparedQuery.query != nullptr);
        assert(ivf.invlists == &lists);
      }

      bool usesIntervals() const { return intervals != nullptr; }
      int32_t getNList() const noexcept { return (int32_t)ivf.nlist; }
      int64_t physicalListSize(faiss::idx_t id) const { return (int64_t)lists.list_size((size_t)id); }
      const OverlayInvertedLists& overlayLists() const noexcept { return lists; }
      /// The lists are on a cached image: the engine reads a round's lists.
      bool cachedLists() const noexcept { return !lists.direct(); }
      /// Live list sizes read the lists' ids (under deletes).
      bool readsLiveSizes() const noexcept { return rankLive != nullptr; }

      CoarseRanking coarseRun(int32_t dims) const {
        assert(dims == ivf.d);
        unused(dims);
        // The rotation is orthonormal, so these distances compare directly
        // with other segments' (rotated or not) in the global list ranking.
        return rankCentroids(ivf, preparedQuery.query);
      }

      /// Live vector count of one IVF list - the unit the global allocator
      /// charges against the scan-fraction budget (cost = liveListSize / N).
      /// Uses the ACTUAL invlist length so list imbalance prices correctly
      /// (full selection always sums to ~N).  Under deletes this reads the
      /// cached rank-space liveness bitmap per id (no rank -> doc resolve);
      /// liveness only (not the query domain), matching the live-N
      /// denominator. On a cached image `bytes` is the list's pinned bytes;
      /// without them the list is read on its own (a blocking read, which the
      /// engine's projection avoids).
      int64_t liveListSize(faiss::idx_t listId, VectorSearchWork& work, const char* bytes) const {
        if (listId < 0 || (size_t)listId >= ivf.nlist) return 0;
        size_t size = lists.list_size((size_t)listId);
        if (size == 0) return 0;
        if (!rankLive) return (int64_t)size;

        work.allocatorEntries += (int64_t)size;
        auto count = [bits = rankLive->bits](const OverlayInvertedLists::List& list) {
          int64_t liveSize = 0;
          for (size_t i = 0; i < list.count; i++) {
            uint32_t r = list.ids[i];
            liveSize += (bits[r >> 3] >> (r & 7)) & 1;
          }
          return liveSize;
        };
        if (lists.direct()) return count(lists.list((size_t)listId, lists.directBytes((size_t)listId)));
        if (bytes) return count(lists.list((size_t)listId, bytes));
        return lists.withList((size_t)listId, count);
      }

      /// Scans lists listIds. On a cached image, listBytes holds each list's
      /// pinned bytes by list id; a direct image's are read in place.
      VectorSearchWork searchSelectedLists(const VectorSearchRequest& request,
                               std::span<const faiss::idx_t> listIds,
                               std::span<const float> centroidDists,
                               std::span<const char* const> listBytes,
                               int64_t rangeLiveVectors, BoundedScanCut<Groups, Owned>& cut) const {
        if (intervals) return scanLists<true>(request, listIds, centroidDists, listBytes, rangeLiveVectors, cut);
        return scanLists<false>(request, listIds, centroidDists, listBytes, rangeLiveVectors, cut);
      }

    private:
      template <bool Interval>
      VectorSearchWork scanLists(const VectorSearchRequest& request,
                               std::span<const faiss::idx_t> listIds,
                               std::span<const float> centroidDists,
                               std::span<const char* const> listBytes,
                               int64_t rangeLiveVectors, BoundedScanCut<Groups, Owned>& cut) const {
        assert(request.query != nullptr && request.dims == ivf.d);
        RoundSelector selector(*this, request);
        auto scan = [&](auto probe) {
          return scanListsWithProbe<Interval>(request, listIds, centroidDists, listBytes, rangeLiveVectors, cut, selector, probe);
        };
        return selector.withProbe(ivf.ntotal, scan);
      }

      static constexpr size_t LIST_PROBE_INTERVAL = 8;

      template <bool Interval, class Probe>
      LUXIR_NOINLINE VectorSearchWork scanListsWithProbe(const VectorSearchRequest& request,
                               std::span<const faiss::idx_t> listIds,
                               std::span<const float> centroidDists,
                               std::span<const char* const> listBytes,
                               int64_t rangeLiveVectors, BoundedScanCut<Groups, Owned>& cut,
                               const RoundSelector& selector, Probe probe) const {
        auto handler = [&]() {
          if constexpr (Interval) return IntervalResultHandler(*intervals, metric, segOrd, v2d, groupPlan);
          else return BoundedResultHandler(cut, metric, segOrd, v2d, groupPlan,
              std::min(request.candidates, rangeLiveVectors), request.perKey);
        }();
        std::unique_ptr<faiss::InvertedListScanner> pqScanner;
        std::vector<float> centroid;
        std::optional<RaBitQScorer> oneBitScorer;
        bool blocked = false;
        constexpr bool unfiltered = std::is_same_v<Probe, std::nullptr_t>;
        int kernels = RaBitQScorer::ROW_KERNEL;
        int64_t blockRows = 0, blockScores = 0;
        bool multiBit = rabitq != nullptr && rabitq->rabitq.nb_bits > 1;
        if (rabitq != nullptr) {
          centroid.resize((size_t)ivf.d);
          // The scorer scores the sign bits of every code width. FAISS's
          // distance computer remains for the full score of extended codes
          // and for the unquantized query (query bits 0).
          if (KnnPlanner::usesScorer(preparedQuery.queryBits, forceFaissRaBitQ)) {
            blocked = blockBytes != 0 && RaBitQScorer::blockKernel(preparedQuery.queryBits);
            oneBitScorer.emplace(ivf.d, preparedQuery.queryBits,
                                 rabitq->rabitq.metric_type == faiss::METRIC_INNER_PRODUCT, preparedQuery.query,
                                 RaBitQScorer::Level::BEST, blocked);
            // Unfiltered lists need no row kernel tables. A filtered list
            // builds the tables of the kernels its selected rows reach.
            if (blocked) kernels = unfiltered ? RaBitQScorer::BLOCK_KERNEL : RaBitQScorer::LAZY;
          }
        } else {
          // The scan loop selects rows and marks non-members in dense blocks.
          pqScanner.reset(ivf.get_InvertedListScanner(false, nullptr));
          pqScanner->set_query(preparedQuery.query);
        }
        std::vector<uint8_t> pqCodes;
        if constexpr (!std::is_same_v<Probe, std::nullptr_t>)
          if (pqScanner) pqCodes.resize(RaBitQScorer::BLOCK_ROWS * ivf.code_size);
        int64_t scanned = 0, extra = 0, rejected = 0, visited = 0, passes = 0;
        bool keepMax = metric != (int32_t)api::VectorMetric::L2;
        // Cold lists of a mapped overlay fault page by page, each a blocking
        // device read, so a round reads its lists ahead. A round is shorter
        // than the gate's fault checks, so a sampled page of the codes turns
        // advice on. Each list is contiguous: one range per list.
        InputFile* adviseFile = lists.adviseFile();
        RowReadAhead::Gate gate;
        RowReadAhead ahead(gate, adviseFile, 0, 1, adviseFile ? (int64_t)adviseFile->size() : 0);
        auto queueList = [&](int64_t k) {
          auto l = listIds[(size_t)k];
          if (l < 0) return;
          ahead.queueRows((int64_t)lists.offsetOf((size_t)l), (int64_t)lists.offsetOf((size_t)l + 1));
        };
        const float* listAmplitudes = nullptr;
        double selectionScale = 0;
        const uint32_t* rowIds = nullptr;
        // The candidate test after any scoring: the handler's threshold moves
        // as results arrive, so rows are admitted strictly in order.
        auto admit = [&](float distance, size_t row) LUXIR_INLINE {
          if constexpr (Interval) {
            double error = listAmplitudes[row] * selectionScale;
            double optimistic = keepMax ? (double)distance + error : (double)distance - error;
            if (keepMax ? optimistic <= handler.threshold : optimistic >= handler.threshold) return;
            auto [lower, upper] = scoreInterval(distance, error, metric);
            handler.offer(scoreFromDist(distance, metric), lower, upper, rowIds[row]);
          } else if (keepMax ? distance > handler.threshold : distance < handler.threshold) {
            handler.add_result(distance, rowIds[row]);
          }
        };
        for (size_t list = 0; list < listIds.size(); list++) {
          auto id = listIds[list];
          if (id < 0) continue;
          // An empty list scores nothing; a cached image did not read it.
          if (lists.list_size((size_t)id) == 0) continue;
          if (adviseFile) {
            if (list % LIST_PROBE_INTERVAL == 0 && !ahead.active()) {
              ahead.probe({(int64_t)lists.middleCodeOffset((size_t)id)});
            }
            ahead.sparseAt((int64_t)list, (int64_t)listIds.size(), queueList);
          }
          const char* bytes = lists.direct() ? lists.directBytes((size_t)id) : listBytes[(size_t)id];
          assert(bytes != nullptr);
          auto listView = lists.list((size_t)id, bytes);
          const uint32_t* ids = listView.ids;
          const uint8_t* codes = listView.codes;
          size_t count = listView.count;
          visited += (int64_t)count;
          rowIds = ids;
          std::unique_ptr<faiss::FlatCodesDistanceComputer> distanceComputer;
          faiss::RaBitQDistanceComputer* dc = nullptr;
          float gError = 0;
          auto faissComputer = [&]() {
            distanceComputer.reset(rabitq->rabitq.get_distance_computer(
                preparedQuery.queryBits, centroid.data()));
            distanceComputer->set_query(preparedQuery.query);
            dc = dynamic_cast<faiss::RaBitQDistanceComputer*>(distanceComputer.get());
            assert(dc != nullptr);
          };
          if (rabitq != nullptr) {
            ivf.quantizer->reconstruct(id, centroid.data());
            if (oneBitScorer) {
              // An extended list builds FAISS's computer at its first gate
              // survivor; a list whose rows are all rejected never does.
              oneBitScorer->setList(centroid.data(), kernels);
              gError = oneBitScorer->queryToCentroid();
            } else {
              faissComputer();
              gError = dc->g_error;
            }
          } else pqScanner->set_list(id, centroidDists[list]);
          if constexpr (Interval) listAmplitudes = overlay.amplitudes((size_t)id, listView);
          const uint8_t* listBlocks = blocked ? listView.blocks : nullptr;
          double gateScale = (double)gError * (RABITQ_GATE_EPSILON / 1.9f);
          selectionScale = (double)gError * RABITQ_SELECTION_EPSILON;
          // A row's 1-bit estimate, from either kernel. An extended code is
          // scored in full only if that estimate could still beat the threshold.
          auto gateAdmit = [&](float distance, size_t row) LUXIR_INLINE {
            if (multiBit) {
              const uint8_t* code = codes + row * ivf.code_size;
              // f_error is beside the sign factors, already touched by the
              // 1-bit kernel. It includes FAISS's 1.9 and the L2 factor.
              float fError;
              std::memcpy(&fError, code + (ivf.d + 7) / 8 + RABITQ_F_ERROR_OFFSET, sizeof(fError));
              double error = fError * gateScale;
              double optimistic = keepMax ? (double)distance + error : (double)distance - error;
              bool reject = keepMax ? optimistic <= handler.threshold : optimistic >= handler.threshold;
              if (reject) { rejected++; return; }
              if (dc == nullptr) faissComputer();
              distance = dc->distance_to_code_full(code);
              extra++;
            }
            admit(distance, row);
          };

          // Keep the PQ kernel, refreshing the shared floor between blocks
          // even when no result reaches the handler. RaBitQ uses the same
          // handler after its separate 1-bit and extra-bit stages.
          for (size_t begin = 0; begin < count; begin += RaBitQScorer::BLOCK_ROWS) {
            size_t end = std::min(count, begin + RaBitQScorer::BLOCK_ROWS);
            handler.updateThreshold();
            if (oneBitScorer) {
              alignas(64) float distances[RaBitQScorer::BLOCK_ROWS];
              const uint8_t* block = codes + begin * ivf.code_size;
              // begin is a multiple of the block rows.
              const uint8_t* blocks = blocked
                  ? listBlocks + begin / RaBitQBlockLayout::ROWS * blockBytes : nullptr;
              if constexpr (unfiltered) {
                size_t rows = end - begin;
                if (blocked) {
                  oneBitScorer->scoreBlocks(blocks, rows, distances);
                  blockRows += (int64_t)(RaBitQBlockLayout::blocks(rows) * RaBitQBlockLayout::ROWS);
                  blockScores += (int64_t)rows;
                } else oneBitScorer->score(block, ivf.code_size, rows, distances);
                scanned += (int64_t)rows;
                for (size_t k = 0; k < rows; k++) gateAdmit(distances[k], begin + k);
              } else {
                uint16_t selected[RaBitQScorer::BLOCK_ROWS];
                size_t rows = 0;
                if (blocked) {
                  // Note where each block's selected rows start, so the scorer
                  // finds dense blocks without another pass over the rows.
                  constexpr size_t ROWS = RaBitQBlockLayout::ROWS;
                  uint16_t starts[RaBitQScorer::BLOCK_ROWS / ROWS + 1];
                  size_t n = end - begin, blockCount = RaBitQBlockLayout::blocks(n);
                  for (size_t b = 0; b < blockCount; b++) {
                    starts[b] = (uint16_t)rows;
                    size_t first = b * ROWS;
                    if (first + ROWS <= n) {
#pragma GCC unroll 32
                      for (size_t j = 0; j < ROWS; j++) {
                        selected[rows] = (uint16_t)(first + j);
                        rows += probe(ids[begin + first + j]) ? 1 : 0;
                      }
                    } else {
                      for (size_t k = first; k < n; k++) {
                        selected[rows] = (uint16_t)k;
                        rows += probe(ids[begin + k]) ? 1 : 0;
                      }
                    }
                  }
                  starts[blockCount] = (uint16_t)rows;
                  auto blockWork = oneBitScorer->score(block, ivf.code_size, blocks, selected, starts, blockCount, distances);
                  blockRows += (int64_t)(blockWork.blocks * RaBitQBlockLayout::ROWS);
                  blockScores += (int64_t)blockWork.rows;
                } else {
                  for (size_t k = 0; k < end - begin; k++) {
                    selected[rows] = (uint16_t)k;
                    rows += probe(ids[begin + k]) ? 1 : 0;
                  }
                  oneBitScorer->score(block, ivf.code_size, selected, rows, distances);
                }
                scanned += (int64_t)rows;
                for (size_t k = 0; k < rows; k++) gateAdmit(distances[k], begin + selected[k]);
              }
            } else if (rabitq == nullptr) {
              if constexpr (!Interval) {
                // FAISS's PQ scan_codes takes idx_t ids: widen one block.
                faiss::idx_t wideIds[RaBitQScorer::BLOCK_ROWS];
                if constexpr (std::is_same_v<Probe, std::nullptr_t>) {
                  std::copy(ids + begin, ids + end, wideIds);
                  pqScanner->scan_codes(end - begin, codes + begin * ivf.code_size,
                                        wideIds, handler);
                } else {
                  // Select rows with a branch-free probe. A block is compacted
                  // and scored contiguously below the in-place threshold.
                  // At or above it the handler drops rows marked with id -1.
                  uint16_t selected[RaBitQScorer::BLOCK_ROWS];
                  size_t rows = 0, size = end - begin;
                  for (size_t k = begin; k < end; k++) {
                    selected[rows] = (uint16_t)(k - begin);
                    wideIds[rows] = ids[k];
                    rows += probe(ids[k]) ? 1 : 0;
                  }
                  passes += (int64_t)rows;
                  const uint8_t* block = codes + begin * ivf.code_size;
                  if (rows * 32 >= size * (size_t)tuning.pqInPlace32nds) {
                    for (size_t r = rows; r-- > 0;) wideIds[selected[r]] = wideIds[r];
                    for (size_t k = 0, r = 0; k < size; k++) {
                      if (r < rows && selected[r] == k) r++;
                      else wideIds[k] = -1;
                    }
                    pqScanner->scan_codes(size, block, wideIds, handler);
                  } else if (rows) {
                    for (size_t r = 0; r < rows; r++)
                      std::memcpy(pqCodes.data() + r * ivf.code_size, block + selected[r] * ivf.code_size, ivf.code_size);
                    pqScanner->scan_codes(rows, pqCodes.data(), wideIds, handler);
                  }
                }
              }
            } else for (size_t i = begin; i < end; i++) {
              if constexpr (!std::is_same_v<Probe, std::nullptr_t>) {
                if (!probe(ids[i])) continue;
              }
              scanned++;
              gateAdmit(dc->distance_to_code_1bit(codes + i * ivf.code_size), i);
            }
          }
          handler.flush();
        }
        // PQ scores what FAISS counted, including dense-block non-members;
        // selector passes count only members.
        int64_t pqScores = 0;
        if constexpr (!Interval) {
          if (rabitq == nullptr) {
            pqScores = (int64_t)handler.stats.scan_cnt;
            scanned = std::is_same_v<Probe, std::nullptr_t> ? pqScores : passes;
          }
          cut.finishScan(scanned);
        }
        VectorSearchWork work;
        work.listSetups = (int64_t)listIds.size();
        work.physicalEntries = visited;
        selector.addWork(work);
        work.selectorPasses = scanned;
        if (request.round == VectorSearchRound::BREADTH) {
          work.newListSelectorPasses = scanned;
          work.newListLiveVectors = rangeLiveVectors;
        } else work.depthEntries = visited;
        work.pqScores = pqScores;
        work.oneBitScores = rabitq != nullptr ? scanned : 0;
        work.blockRows = blockRows;
        work.blockScores = blockScores;
        work.extraBitScores = extra;
        work.gateRejections = rejected;
        int64_t scoredCodes = work.pqScores + (multiBit ? extra : work.oneBitScores);
        work.scoreBytes = (scoredCodes - blockScores) * (int64_t)ivf.code_size
            + (blocked ? blockRows / (int64_t)RaBitQBlockLayout::ROWS * (int64_t)blockBytes : 0);
        return work;
      }
    };

    /// Positions [begin, end) of one flat scan; end < 0 is the whole scan.
    /// A sequential scan's positions are vector ranks: a range scans the
    /// runs (documents) that start in it, reading a multi-valued run through
    /// its end. A domain walk's positions are member ordinals of the domain.
    struct RankRange {
      int64_t begin = 0, end = -1;
      bool whole() const { return end < 0; }
    };
    /// What SegmentFlatColumnVectorEngine::rangeScan() reports.
    struct RangeScan { int64_t vectors = 0, align = 1; };

    template <bool Groups, bool Owned> class SegmentFlatColumnVectorEngine final : public VectorEngine {
      const CollapsePlan* groupPlan;
      std::span<const Binding<Owned>> groupV2d;

      int32_t segOrd;
      IndexReader::Segment& seg;
      const DecodedFieldRecord* segInfo;
      const Binding<Owned>& v2d;
      DocSet* domain;
      int32_t dims;
      int32_t metric;

      // The vectors as a scan reads them. A direct column (RAM, a mapping) is
      // one window over its image (RowReadAhead advises its pages ahead). A
      // deferred column (a cached image) is read one of two ways. A scan that
      // expects to read at least half of the vectors reads windows of
      // tuning.scanWindowBytes, whole vectors, aligned to multiples of the
      // window: loading a window pins it in its own operation scope, which the
      // next window replaces, and advises the windows of the next
      // tuning.scanAheadBytes, so their fills run together and overlap
      // scoring. These are one-pass reads: under pressure the cache takes the
      // windows the scan is done with before other data. Ranks may move
      // anywhere; an ascending scan loads each window once. A sparser walk reads
      // the vectors it wants, and RowReadAhead advises those of each batch
      // ahead, so it fills only what it reads rather than windows it mostly
      // skips. The cache fills whole chunks, so it pins every vector of the
      // chunks it needs at once.
      class ScanWindows {
        VectorReader& vr;
        int64_t stride;
        int64_t numVals;
        int64_t rows;
        int64_t aheadWindows;
        bool perVector;
        int64_t aheadRank;
        // A block: the vectors pinned with one (VectorReader::rowsPinnedWith).
        static constexpr int32_t SCOPE_BLOCKS = 8;
        bool pinBlocks;  // perVector, until the request's pin limit refuses a block
        int32_t scopeBlocks = 0;  // pinned in pins
        std::unique_ptr<ShortReadScope> olderPins;  // the SCOPE_BLOCKS blocks before
        int64_t begin = 0, end = 0, advised = -1;
        const char* base = nullptr;
        std::unique_ptr<ShortReadScope> pins;  // the loaded window
        std::optional<ReadRange> loaded;       // its range

        ReadRange windowRange(int64_t window) const {
          int64_t from = window * rows;
          return vr.rowRange(from, std::min(numVals, from + rows)).asOnePass();
        }

        static void finished(const std::optional<ReadRange>& range) noexcept {
          if (range) range->file().finishedReading(range->extent());
        }

        LUXIR_NOINLINE bool loadBlock(int64_t rank) {
          auto [from, to] = vr.rowsPinnedWith(rank);
          try {
            if (!pins || scopeBlocks == SCOPE_BLOCKS) {
              olderPins = std::move(pins);
              pins = std::make_unique<ShortReadScope>();
              scopeBlocks = 0;
            }
            base = pins->scope().pin(vr.rowRange(from, to)).data();
          } catch (const ResourceExhaustedError& e) {
            if (e.code != "request_pin_limit_exceeded") throw;
            begin = end = 0;
            scanBlocksRefusedForTests.fetch_add(1, std::memory_order_relaxed);
            return pinBlocks = false;
          }
          scopeBlocks++;
          scanBlocksForTests.fetch_add(1, std::memory_order_relaxed);
          begin = from;
          end = to;
          return true;
        }

        LUXIR_NOINLINE void load(int64_t rank) {
          // Reported on the way out, when the next window is pinned: the two may share a cache chunk.
          auto report = scope_guard([previous = std::exchange(loaded, std::nullopt)] { finished(previous); });
          while (true) {
            // Read ahead only within the range; a run crossing its end loads
            // the next windows on demand.
            int64_t window = rank / rows, last = std::max(window, aheadRank / rows);
            // A backward move starts the advice again: what it advised may be gone.
            if (window * rows < begin) advised = window;
            base = nullptr;
            begin = end = 0;
            pins.reset();
            try {
              pins = std::make_unique<ShortReadScope>();
              ReadRound round(pins->scope());
              size_t slot = round.require(windowRange(window));
              for (int64_t w = std::max(advised, window) + 1; w <= std::min(last, window + aheadWindows); w++) {
                round.advise(windowRange(w));
                advised = w;
              }
              round.submit();
              round.wait();
              if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
              base = round.view(slot).data();
              round.adopt();
              begin = window * rows;
              end = std::min(numVals, begin + rows);
              loaded = windowRange(window);
              return;
            } catch (const ResourceExhaustedError& e) {
              // The request's pin limit refuses this window: take smaller ones.
              if (e.code != "request_pin_limit_exceeded" || rows == 1) throw;
              rows /= 2;
              advised = -1;
            }
          }
        }

      public:
        // expectedVectors: how many vectors the scan reads, at most the
        // ranks in [rankBegin, rankEnd). Windows stay aligned to rank 0 and
        // read ahead no further than rankEnd (a chunk of a split scan); only
        // a multi-valued run that crosses rankEnd reads past it.
        ScanWindows(VectorReader& vr, int64_t expectedVectors, int64_t rankBegin = 0, int64_t rankEnd = -1)
          : vr(vr), stride(std::max<int64_t>(1, vr.valueBytes())), numVals(vr.numVectors()),
            rows(std::max<int64_t>(1, tuning.scanWindowBytes / stride)),
            aheadWindows(std::max<int64_t>(1, tuning.scanAheadBytes / (rows * stride))),
            perVector(vr.deferred() && expectedVectors * 2 < (rankEnd < 0 ? numVals : std::min(rankEnd, numVals)) - rankBegin) {
          if (perVector) perVectorScansForTests.fetch_add(1, std::memory_order_relaxed);
          pinBlocks = perVector;
          aheadRank = (rankEnd < 0 ? numVals : std::min(rankEnd, numVals)) - 1;
          if (!vr.deferred()) {
            rows = numVals;
            end = numVals;
            if (numVals > 0) base = vr.rowAtRank(0).data();
          }
        }

        ~ScanWindows() {
          pins.reset();
          finished(loaded);
        }
        ScanWindows(const ScanWindows&) = delete;
        ScanWindows& operator=(const ScanWindows&) = delete;

        // How the scan's RowReadAhead works with these reads: unchanged on a
        // direct column and for vector-by-vector reads (it advises each
        // batch's vectors on a cached image), and off for windows (load()
        // advises them).
        void readAhead(RowReadAhead& ahead) {
          if (vr.deferred() && !perVector) ahead.disable();
        }

        LUXIR_INLINE bool holds(int64_t rank) const { return (uint64_t)(rank - begin) < (uint64_t)(end - begin); }

        // How many keep() calls a kept row outlives: each pins one block at most.
        static constexpr size_t KEPT_ROWS = 8;
        static_assert(KEPT_ROWS <= (size_t)SCOPE_BLOCKS);

        // rank's bytes, valid through the next KEPT_ROWS calls of keep(), or
        // null when reading them would let go of rows kept before: use those,
        // then read this one with at().
        LUXIR_INLINE const char* keep(int64_t rank) {
          if (!holds(rank)) [[unlikely]] {
            if (!pinBlocks || !loadBlock(rank)) return nullptr;
          }
          return base + (size_t)(rank - begin) * (size_t)stride;
        }

        // The view is valid until the next call (a deferred reader's rule),
        // which also ends the rows kept before.
        LUXIR_INLINE std::string_view at(int64_t rank) {
          if (!holds(rank)) [[unlikely]] {
            if (!perVector) load(rank);
            else if (!pinBlocks || !loadBlock(rank)) {
              pins.reset();
              olderPins.reset();
              return vr.rowAtRank(rank);
            }
          }
          return std::string_view(base + (size_t)(rank - begin) * (size_t)stride, (size_t)stride);
        }
      };

      // Keep each shape/arm in its own function so read-ahead and domain
      // dispatch cannot consume the sequential loop's inlining budget.
      static LUXIR_INLINE bool pooledInRun(std::span<const uint8_t> elig, int64_t begin, int64_t end) {
        if (elig.empty()) return false;
        for (int64_t r = begin; r < end; r++)
          if (((elig[(size_t)(r >> 3)] >> (r & 7)) & 1) == 0) return true;
        return false;
      }
      template <bool Multi, class Emit>
      LUXIR_INLINE void scoreRun(ScanWindows& vectors, const VectorScorer& scorer, Emit& emit,
                                int64_t& scored, int32_t doc, int64_t begin, int64_t end) {
        emit(doc, [&]() LUXIR_INLINE {
          scored += end - begin;
          if constexpr (Multi) {
            auto [rank, score] = bestInRun(begin, end, [&](int64_t r) LUXIR_INLINE {
              return scorer.score(vectors.at(r), 0.0f);
            });
            return VectorEngineHit{score, segOrd, rank};
          } else return VectorEngineHit{scorer.score(vectors.at(begin), 0.0f), segOrd, begin};
        });
      }
      template <bool Multi, bool Sparse, class Emit>
      LUXIR_NOINLINE VectorSearchWork scanDomain(VectorReader& vr, const VectorSearchRequest& request, const VectorScorer& scorer,
                                                std::span<const uint8_t> elig, RankRange members, Emit emit) {
        auto& col = vr.strColReader();
        RowReadAhead::Gate gate;
        int64_t card = domain->card(), vectorsScored = 0, sparseMaps = 0, multiMaps = 0;
        // A range walks members [firstMember, firstMember + count) of the domain.
        int64_t firstMember = members.whole() ? 0 : std::min(members.begin, card);
        int64_t count = (members.whole() ? card : std::min(members.end, card)) - firstMember;
        if (count <= 0) return {};
        // Domain docs with this field hold about this many vectors. A range
        // of the walk reads windows or vector by vector as the whole walk
        // would: sized by the range alone, almost every range of a walk that
        // reads windows whole would read vector by vector.
        ScanWindows vectors(vr, (int64_t)((double)std::min<int64_t>(card, vr.docsWithField())
            * ((double)vr.numVectors() / std::max(1, vr.docsWithField()))));
        const auto* bits = domain->type == DocSet::BITSET ? &((const BitDocSet*)domain)->bits() : nullptr;
        std::span<const int32_t> docs = domain->type == DocSet::ARRAY
            ? ((const ArrDocSet*)domain)->docs().subspan((size_t)firstMember, (size_t)count) : std::span<const int32_t>{};
        // A bitset range starts at the word holding member firstMember,
        // skipping that word's earlier members.
        int32_t firstWord = 0;
        uint64_t firstMask = ~(uint64_t)0;
        if (bits && firstMember > 0) {
          int64_t before = 0;
          for (;; firstWord++) {
            int n = std::popcount(bits->words[firstWord]);
            if (firstMember < before + n) break;
            before += n;
          }
          uint64_t word = bits->words[firstWord];
          for (int64_t skip = firstMember - before; skip > 0; skip--) word &= word - 1;
          firstMask = ~(uint64_t)0 << std::countr_zero(word);
        }
        auto visitMembers = [&](auto&& visit) LUXIR_INLINE {
          if (members.whole()) domain->forEach(visit);
          else if (bits) {
            int64_t left = count;
            int32_t w = firstWord;
            uint64_t word = bits->words[w] & firstMask;
            for (;;) {
              for (; word != 0 && left > 0; word &= word - 1, left--) visit((w << 6) + std::countr_zero(word));
              if (left == 0) break;
              word = bits->words[++w];
            }
          } else for (int32_t doc : docs) visit(doc);
        };
        auto fieldDocs = col.docsReader().bitmapIterator();
        auto aheadFieldDocs = col.docsReader().bitmapIterator();
        int32_t fieldDoc = -1, aheadFieldDoc = -1, aheadBase = 0;
        uint64_t aheadWord = 0;
        auto docRank = [&](int32_t doc, auto& cursor, int32_t& current) LUXIR_INLINE -> int64_t {
          if constexpr (Sparse) {
            if (current < doc) current = cursor.advance(doc);
            return current == doc ? cursor.rank() : -1;
          } else return doc;
        };
        std::optional<MonoReader::BulkValues> ranges;
        if constexpr (Multi) {
          if ((double)card / vr.docsWithField() >= FLAT_RANGE_POINT_DENSITY)
            ranges.emplace(*col.getEndValueRankReader());
        }
        auto valueRange = [&](int64_t rank) LUXIR_INLINE {
          if constexpr (Multi) {
            if (!ranges) return col.getStartEndValueRank((int32_t)rank);
            int64_t begin = rank == 0 ? 0 : ranges->valueAt(rank - 1);
            return std::pair<int64_t, int64_t>{begin, ranges->valueAt(rank)};
          } else return std::pair<int64_t, int64_t>{rank, rank + 1};
        };
        struct QueuedRange { int64_t pos, begin, end; };
        // Only cold read-ahead allocates this queue. Scoring consumes
        // its ranges so the end-rank stream is decoded once, in order.
        std::optional<std::deque<QueuedRange>> queuedRanges;
        RowReadAhead ahead(gate, col);
        vectors.readAhead(ahead);
        // Probe at most two domain members once, then let the gate
        // observe faults. Probing must not move the read-ahead cursor.
        auto probeFieldDocs = col.docsReader().bitmapIterator();
        int32_t probeFieldDoc = -1, probeWord = firstWord;
        int64_t probeBase = 0;
        auto probeRank = [&](int fraction) -> int64_t {
          int64_t target = count * fraction / 4;
          int32_t doc;
          if (bits) {
            // probeBase counts the range's members before probeWord.
            uint64_t word = bits->words[probeWord] & (probeWord == firstWord ? firstMask : ~(uint64_t)0);
            for (;;) {
              int n = std::popcount(word);
              if (target < probeBase + n) break;
              probeBase += n;
              word = bits->words[++probeWord];
            }
            for (int64_t skip = target - probeBase; skip > 0; skip--) word &= word - 1;
            doc = (probeWord << 6) + std::countr_zero(word);
          } else doc = docs[(size_t)target];
          int64_t rank = docRank(doc, probeFieldDocs, probeFieldDoc);
          if (rank < 0) return -1;
          auto [begin, end] = Multi ? col.getStartEndValueRank((int32_t)rank)
              : std::pair<int64_t, int64_t>{rank, rank + 1};
          return pooledInRun(elig, begin, end) ? -1 : begin;
        };
        int64_t first = probeRank(1), second = probeRank(3);
        ahead.probe({first, second});
        // Members jump between ranks, out of the hardware prefetcher's reach,
        // so single vectors wait here while the CPU loads them.
        struct Waiting { int32_t doc; int64_t rank; const char* row; };
        std::array<Waiting, ScanWindows::KEPT_ROWS> waiting;
        size_t queued = 0, taken = 0;
        auto scoreWaiting = [&]() LUXIR_INLINE {
          const auto& next = waiting[taken++ % waiting.size()];
          emit(next.doc, [&]() LUXIR_INLINE {
            vectorsScored++;
            return VectorEngineHit{scorer.score({next.row, (size_t)vr.valueBytes()}, 0.0f), segOrd, next.rank};
          });
        };
        auto scoreSoon = [&](int32_t doc, int64_t rank) LUXIR_INLINE {
          if (queued - taken == waiting.size()) scoreWaiting();
          const char* row = vectors.keep(rank);
          if (row == nullptr) [[unlikely]] {
            while (taken < queued) scoreWaiting();
            scoreRun<false>(vectors, scorer, emit, vectorsScored, doc, rank, rank + 1);
            return;
          }
          for (int32_t i = 0; i < std::min(vr.valueBytes(), RESCORE_PREFETCH_BYTES); i += 64) __builtin_prefetch(row + i);
          waiting[queued++ % waiting.size()] = {doc, rank, row};
        };
        int64_t pos = 0;
        visitMembers([&](int32_t doc) LUXIR_INLINE {
          if constexpr (Sparse) sparseMaps++;
          ahead.sparseAt(pos, count, [&](int64_t p) {
            int32_t aheadDoc;
            if (bits) {
              if (p == pos) {
                aheadBase = doc & ~63;
                aheadWord = bits->words[aheadBase >> 6] & (~(uint64_t)0 << (doc & 63));
              }
              while (aheadWord == 0) {
                aheadBase += 64;
                aheadWord = bits->words[aheadBase >> 6];
              }
              aheadDoc = aheadBase + std::countr_zero(aheadWord);
              aheadWord &= aheadWord - 1;
            } else aheadDoc = docs[(size_t)p];
            int64_t rank = docRank(aheadDoc, aheadFieldDocs, aheadFieldDoc);
            if (rank < 0) return;
            auto [begin, end] = valueRange(rank);
            if constexpr (Multi) {
              if (!queuedRanges) queuedRanges.emplace();
              queuedRanges->push_back({p, begin, end});
            }
            if (!pooledInRun(elig, begin, end)) ahead.queueRows(begin, end);
          });
          int64_t currentPos = pos++;
          if constexpr (Multi) {
            if (queuedRanges && !queuedRanges->empty() && queuedRanges->front().pos == currentPos) {
              multiMaps++;
              auto run = queuedRanges->front();
              queuedRanges->pop_front();
              if (!pooledInRun(elig, run.begin, run.end)) scoreRun<true>(vectors, scorer, emit, vectorsScored, doc, run.begin, run.end);
              return;
            }
          }
          int64_t rank = docRank(doc, fieldDocs, fieldDoc);
          if (rank < 0) return;
          if constexpr (Multi) multiMaps++;
          auto [begin, end] = valueRange(rank);
          if (pooledInRun(elig, begin, end)) return;
          if constexpr (Multi) scoreRun<true>(vectors, scorer, emit, vectorsScored, doc, begin, end);
          else scoreSoon(doc, begin);
        });
        while (taken < queued) scoreWaiting();
        VectorSearchWork work;
        work.domainDocs = count; work.exactVectors = vectorsScored;
        work.sparseMaps = sparseMaps; work.multiMaps = multiMaps;
        return work;
      }
      template <bool Filtered, bool Multi, bool Sparse, class Emit>
      LUXIR_NOINLINE VectorSearchWork scanSequential(VectorReader& vr, const VectorSearchRequest& request, const VectorScorer& scorer,
                                                    std::span<const uint8_t> elig, RankRange ranks, Emit emit) {
        auto& col = vr.strColReader();
        int64_t numVectors = vr.numVectors(), vectorsScored = 0, domainProbes = 0, sparseMaps = 0, multiMaps = 0;
        int64_t rankBegin = ranks.whole() ? 0 : ranks.begin;
        int64_t rankEnd = ranks.whole() ? numVectors : std::min(ranks.end, numVectors);
        ScanWindows vectors(vr, rankEnd - rankBegin, rankBegin, rankEnd);
        RowReadAhead::Gate gate;
        // The dense arm walks ranks sequentially. Independent forward
        // probes keep array domains linear for both scoring and read-ahead.
        DocSetProbe probe(domain), aheadProbe(domain);
        RowReadAhead ahead(gate, col);
        vectors.readAhead(ahead);
        std::optional<MonoReader::BulkValues> aheadOwners;
        if (Filtered && Multi) aheadOwners.emplace(*v2d.mono);
        int32_t aheadDoc = -1;
        bool aheadEligible = false;
        auto eligibleRank = [&](int64_t r) {
          int32_t doc = aheadOwners ? (int32_t)aheadOwners->valueAt(r) : v2d.resolve(r);
          if (doc != aheadDoc) {
            aheadDoc = doc;
            aheadEligible = aheadProbe.get(doc);
          }
          return aheadEligible;
        };
        auto readAhead = [&](int64_t rank) LUXIR_INLINE {
          if constexpr (!Filtered) ahead.scanAt(rank);
          else ahead.scanAt(rank, eligibleRank);
        };
        auto eligibleDoc = [&](int32_t doc) LUXIR_INLINE {
          if constexpr (Filtered) { domainProbes++; return probe.get(doc); }
          else return true;
        };
        if constexpr (Multi) {
          MonoReader::BulkValues owners(*v2d.mono);
          int64_t rank = rankBegin;
          if (rank == 0) owners.next();
          else if (rank < numVectors) {
            // A run that starts before the range belongs to the range before.
            owners.advance(rank - 1);
            int32_t previous = (int32_t)owners.value();
            owners.next();
            while (rank < numVectors && (int32_t)owners.value() == previous) { rank++; owners.next(); }
          }
          rankBegin = rank;
          while (rank < rankEnd) {
            int32_t doc = (int32_t)owners.value();
            int64_t end = rank;
            do {
              end++;
              multiMaps++;
              owners.next();
            } while (end < numVectors && (int32_t)owners.value() == doc);
            readAhead(rank);
            if (eligibleDoc(doc) && !pooledInRun(elig, rank, end)) scoreRun<true>(vectors, scorer, emit, vectorsScored, doc, rank, end);
            rank = end;
          }
          rankEnd = std::max(rankBegin, rank);
        } else {
          // Single-valued ranks are one-vector runs. Exclude pooled ranks
          // before paying for the sparse rank-to-doc select.
          for (int64_t rank = rankBegin; rank < rankEnd; rank++) {
            readAhead(rank);
            if (pooledInRun(elig, rank, rank + 1)) continue;
            if constexpr (Sparse) sparseMaps++;
            int32_t doc = Sparse ? v2d.resolve(rank) : (int32_t)rank;
            if (eligibleDoc(doc)) scoreRun<false>(vectors, scorer, emit, vectorsScored, doc, rank, rank + 1);
          }
        }
        VectorSearchWork work;
        work.rankVisits = rankEnd - rankBegin; work.exactVectors = vectorsScored; work.domainProbes = domainProbes;
        work.sparseMaps = sparseMaps; work.multiMaps = multiMaps;
        return work;
      }
      template <bool Multi, bool Sparse, class Emit>
      VectorSearchWork scan(VectorReader& vr, const VectorSearchRequest& request,
                            const VectorScorer& scorer, std::span<const uint8_t> elig, bool walk,
                            RankRange ranks, Emit emit) {
        if constexpr (Owned) {
          ColumnShape shape(seg.postingsReader(), *segInfo);
          ColumnShape::Cursor values(shape);
          auto guard = MemPool::threadLocalPoolGuard();
          OwnershipMapper::Cursor families(*v2d.owners, guard.pool());
          RowReadAhead::Gate gate;
          RowReadAhead ahead(gate, vr.strColReader());
          // A selective walk of families reads few of the vectors: estimate from the unit domain.
          int64_t expected = v2d.unitDomain && v2d.units > 0
              ? (int64_t)((double)v2d.unitDomain->card() * ((double)vr.numVectors() / v2d.units)) : vr.numVectors();
          ScanWindows vectors(vr, expected);
          vectors.readAhead(ahead);
          int64_t scored = 0, visits = 0;
          auto visit = [&](int32_t unit) {
            visits++;
            auto family = families.seek(unit);
            auto [begin, end] = values.range(family.first, family.end);
            if (begin == end || pooledInRun(elig, begin, end)) return;
            ahead.scanAt(begin);
            scoreRun<true>(vectors, scorer, emit, scored, unit, begin, end);
          };
          if (v2d.unitDomain) v2d.unitDomain->forEach(visit);
          else for (int32_t unit = 0; unit < v2d.units; unit++) visit(unit);
          VectorSearchWork work;
          work.exactVectors = scored;
          work.domainDocs = visits;
          return work;
        }
        else if (walk) return scanDomain<Multi, Sparse>(vr, request, scorer, elig, ranks, emit);
        else {
          if (domain) return scanSequential<true, Multi, Sparse>(vr, request, scorer, elig, ranks, emit);
          return scanSequential<false, Multi, Sparse>(vr, request, scorer, elig, ranks, emit);
        }
      }

    public:
      SegmentFlatColumnVectorEngine(int32_t segOrd,
                                    IndexReader::Segment& seg,
                                    const DecodedFieldRecord* segInfo,
                                    const Binding<Owned>& v2d,
                                    DocSet* domain,
                                    int32_t dims,
                                    int32_t metric,
                                    const CollapsePlan* groupPlan,
                                    std::span<const Binding<Owned>> groupV2d) noexcept
        : groupPlan(groupPlan), groupV2d(groupV2d), segOrd(segOrd),
          seg(seg),
          segInfo(segInfo),
          v2d(v2d),
          domain(domain),
          dims(dims),
          metric(metric) {}

      VectorSearchResult search(const VectorSearchRequest& request) override { return search(request, RankRange{}); }

      /// Positions a scan of this engine can split into ranges searched
      /// independently (vectors 0 when it cannot: owned families run whole):
      /// vector ranks for a sequential scan, domain members for a domain
      /// walk. Also the multiple a range boundary should fall on: a deferred
      /// column's scan window for a sequential scan, so a window is read by
      /// two ranges only when a multi-valued run crosses their boundary.
      RangeScan rangeScan() {
        if constexpr (Owned) return {};
        else {
          if (!segInfo || !segInfo->bytesColumn()) return {};
          VectorReader vr(seg.postingsReader(), *segInfo, VectorReader::Values::DEFERRED);
          bool sparse = vr.strColReader().docsReader().bitset() != nullptr;
          bool walk = KnnPlanner::walkDomain(domain != nullptr, sparse, vr.multiValued(),
              domain ? domain->card() : 0, vr.docsWithField(), tuning.flatDomainDensityThreshold);
          if (walk) return {domain->card(), 1};
          int64_t align = vr.deferred() ? std::max<int64_t>(1, tuning.scanWindowBytes / std::max<int64_t>(1, vr.valueBytes())) : 1;
          return {vr.numVectors(), align};
        }
      }

      using Heap = BoundedHits<Groups, VectorEngineHit, betterHit, Owned>;

      Heap makeHeap(int64_t limit) const { return Heap(limit, groupPlan, groupV2d); }

      /// A partial range must come from rangeScan(): disjoint ranges
      /// together return what one whole search returns.
      VectorSearchResult search(const VectorSearchRequest& request, RankRange ranks) {
        if (request.candidates <= 0) {
          VectorSearchResult result;
          result.scoresAreExact = true;
          result.breadthExhausted = true;
          result.boundedSelection = VectorSelection::COMPLETE;
          return result;
        }
        Heap heap = makeHeap(request.candidates);
        auto result = searchInto(request, ranks, heap);
        result.hits = heap.take();
        std::sort(result.hits.begin(), result.hits.end(), betterHit);
        return result;
      }

      /// Scans into heap, which may already hold the hits of other ranges
      /// (a bounded top of request.candidates), so ranges run one after
      /// another select exactly as one whole scan. floor, when given, drops
      /// hits not better than it: the floor of a top this heap later folds
      /// into, which no such hit can enter. The result carries no hits.
      template <bool Floored = false>
      VectorSearchResult searchInto(const VectorSearchRequest& request, RankRange ranks, Heap& heap,
                                    const VectorEngineHit* floor = nullptr) {
        assert(Floored == (floor != nullptr));
        assert(request.query != nullptr);
        assert(request.dims == dims);

        VectorSearchResult result;
        result.scoresAreExact = true;
        result.breadthExhausted = true;
        result.boundedSelection = VectorSelection::COMPLETE;
        if (request.candidates <= 0 || !segInfo || !segInfo->bytesColumn()) return result;
        VectorReader vr(seg.postingsReader(), *segInfo, VectorReader::Values::DEFERRED);
        int64_t numVectors = vr.numVectors();
        if (numVectors == 0) return result;
        if (vr.dims() != dims) {
          throw RequestError(std::format(
            "KnnQuery: query vector dims {} do not match segment dims {}",
            dims, vr.dims()));
        }
        VectorScorer scorer(request.query, dims, metric, vr.encoding(), vr.unitLength());

        // Flat exclusions are doc-granular: an emitted rank is that doc's maximum.
        std::span<const uint8_t> elig = (size_t)segOrd < request.eligible.size()
            ? request.eligible[(size_t)segOrd] : std::span<const uint8_t>{};
        bool sparse = vr.strColReader().docsReader().bitset() != nullptr;
        bool walk = KnnPlanner::walkDomain(domain != nullptr, sparse, vr.multiValued(),
            domain ? domain->card() : 0, vr.docsWithField(), tuning.flatDomainDensityThreshold);
        assert(ranks.whole() || !Owned);
        int64_t skipped = 0;  // below the floor
        auto dispatch = [&](auto emit) {
          if (vr.multiValued()) {
            if (sparse) return scan<true, true>(vr, request, scorer, elig, walk, ranks, emit);
            return scan<true, false>(vr, request, scorer, elig, walk, ranks, emit);
          }
          if (sparse) return scan<false, true>(vr, request, scorer, elig, walk, ranks, emit);
          return scan<false, false>(vr, request, scorer, elig, walk, ranks, emit);
        };
        if constexpr (Groups) {
          CollapseKeyReader keys(*groupPlan);
          keys.withKeyWalk(segOrd, [&] {
            if constexpr (Owned) return v2d.unitDomain;
            else return domain;
          }(), [&](auto keyAt) {
            result.work = dispatch([&](int32_t doc, auto makeHit) LUXIR_INLINE {
              auto hit = makeHit();
              if (!heap.competitive(hit)) return;
              if constexpr (Floored) {
                if (!betterHit(hit, *floor)) { skipped++; return; }
              }
              const auto* key = keyAt(doc);
              if (key != nullptr) heap.offerKey(hit, *key, doc);
            });
          });
        } else result.work = dispatch([&](int32_t doc, auto makeHit) LUXIR_INLINE {
          unused(doc);
          if constexpr (Floored) {
            auto hit = makeHit();
            if (betterHit(hit, *floor)) heap.offer(hit);
            else skipped++;
          } else heap.offer(makeHit());
        });
        result.work.scoreBytes = result.work.exactVectors * (int64_t)vr.valueBytes();
        if (skipped > 0) flatRangeFloorSkipsForTests.fetch_add(skipped, std::memory_order_relaxed);
        return result;
      }
    };

    /// One VectorEngine over all per-segment slots. Allocates host-owned
    /// effort across segments; individual segments never self-allocate:
    ///
    ///   - Budget: the host supplies a cumulative scan fraction of the IVF
    ///     population. Conversion from reference-index effort and selectivity
    ///     happens once in the host; the allocator never changes the target.
    ///   - Allocation: every IVF segment contributes its centroid ranking
    ///     (ordered lazily, as far as the merge reaches); a lazy k-way merge
    ///     pops the globally best list and
    ///     charges its live size / ivfLiveN until P is spent.  Small segments
    ///     thus get small (or zero) shares instead of equal work.
    ///   - Deepening: the merge heap and per-slot cursors persist across
    ///     search() calls; a breadth round just keeps popping where the last
    ///     round stopped.  Flat (column / non-IVF) slots ignore breadth.
    ///   - Scheduling: each round's work is a flat worklist of (segment,
    ///     list-range) scan units - IVF tails chunked by live-vector cost to
    ///     scanTaskGrainVectors, non-IVF slots whole or split into
    ///     ranges of flatScanTaskGrainValues - run on TBB
    ///     tasks when the request is parallel, sharing one bounded cut.
    ///     The unit is deliberately NOT the segment: affinity-driven allocation concentrates budget in one
    ///     segment, so per-segment tasks would serialize exactly the hot
    ///     case. Chunk boundaries do not depend on execution mode, but the
    ///     order of confidence pruning can affect rare approximate misses.
    ///
    /// SINGLE-SHOT lifecycle: coarseReady, cursors and watermarks mutate
    /// across search() rounds of
    /// ONE query.  prepare() builds a fresh instance per query; reusing one
    /// across queries would silently serve the old query's coarse ranking.
    template <bool Groups, bool Owned> class CompositeVectorEngine final : public VectorEngine {
      KnnIntervalCollector<Groups>& intervals;
      const CollapsePlan* groupPlan;
      std::span<const Binding<Owned>> groupV2d;

      std::vector<EngineSlot<Groups, Owned>> slots;
      std::span<VectorSearchWork> workBySeg;
      int64_t ivfLiveTotal;
      int64_t kDocs;
      int32_t metric;
      FanoutScope* fanout;
      double minListScale = 0; // Lists per sqrt(nlist) each slot probes first; 0 is off.

      struct CoarseRun {
        CoarseRanking ranking;
        std::vector<int64_t> liveSizes; // Lazy, shared by preview and dispatch.
        faiss::idx_t listId(size_t cursor) const { return ranking.entries[cursor].listId; }
        float dist(size_t cursor) const { return ranking.entries[cursor].dist; }
      };

      struct CoarseHead {
        float score = 0.0f;
        int32_t slotOrd = -1;
        faiss::idx_t listId = -1;
      };

      struct CoarseHeadLess {
        bool operator()(const CoarseHead& a, const CoarseHead& b) const noexcept {
          if (a.score != b.score) return a.score < b.score;
          if (a.slotOrd != b.slotOrd) return a.slotOrd > b.slotOrd;
          return a.listId > b.listId;
        }
      };

      // Coarse-selection state, persisted across deepen rounds (this IS the
      // resumable breadth state).  Per slot: runs holds the lazily ordered
      // (listId, centroidDist) ranking from coarseRun(), ranked only as far
      // as a cursor has reached; cursors[i] is the k-way-merge position into
      // it.  heads/heapIndexes/heapSize back the
      // IndexedPQ of each slot's current head, keyed by centroid score -
      // updateTop() (replace-top) advances a slot in one sift, the same heap
      // discipline the doc collectors use.  selected* accumulate the
      // allocation in global pop order; selectedCentroidDists and
      // selectedListLiveSizes stay 1:1 with selectedListIds because
      // scanners consume the first pair positionally and the scan-task
      // chunker prices ranges off the third.
      struct Allocation {
        std::vector<size_t> cursors;
        std::vector<CoarseHead> heads;
        std::vector<int32_t> heapIndexes;
        int32_t heapSize = 0;
        double cost = 0;
      };
      std::vector<CoarseRun> runs;
      Allocation allocation;
      std::vector<std::vector<faiss::idx_t>> selectedListIds;
      std::vector<std::vector<float>> selectedCentroidDists;
      std::vector<std::vector<int64_t>> selectedListLiveSizes;
      // Per-slot watermarks: how many selected lists have already been
      // scanned into the host pool, so a pure-breadth deepen round scans only
      // the freshly allocated tail instead of re-scanning every list.
      // DEPTH explicitly requests rescans of bounded slots, independent of
      // the fresh candidate budget (which can repeat or shrink).
      std::vector<size_t> scannedListCount;
      bool coarseReady = false;
      bool coarseScanned = false;
      // Overlays on cached images. A round reads the lists it scans (and,
      // under deletes, the lists whose live size the allocation needs) in one
      // ReadRound, coalescing adjacent lists, on an operation scope of its own.
      // heldBytes[slot][list] is a pinned list's first byte, else null; the
      // pins are released when the round's scan joins (release()). Slots on
      // direct images read in place and take no part.
      std::vector<std::vector<const char*>> heldBytes;
      std::vector<std::pair<size_t, faiss::idx_t>> heldLists;
      std::vector<std::unique_ptr<OperationReadScope>> heldScopes;
      uint64_t heldChunks = 0;  // LIST_ROUND_CHUNK chunks pinned, slack included
      bool anyCached = false;
      bool cachedLiveSizes = false;  // a cached slot's live sizes read its ids

      CoarseHead makeHead(int32_t slotOrd, const Allocation& state) const {
        const auto& run = runs[(size_t)slotOrd];
        size_t cursor = state.cursors[(size_t)slotOrd];
        assert(cursor < run.ranking.ranked);
        faiss::idx_t listId = run.listId(cursor);
        float dist = run.dist(cursor);
        return {
          .score = scoreFromDist(dist, metric),
          .slotOrd = slotOrd,
          .listId = listId,
        };
      }

      void ensureCoarseReady(const VectorSearchRequest& request) {
        if (coarseReady) return;
        coarseReady = true;
        runs.resize(slots.size());
        allocation.cursors.assign(slots.size(), 0);
        allocation.heads.resize(slots.size());
        selectedListIds.resize(slots.size());
        selectedCentroidDists.resize(slots.size());
        selectedListLiveSizes.resize(slots.size());
        scannedListCount.assign(slots.size(), 0);
        allocation.heapIndexes.reserve(slots.size());
        // Minimum lists whose live size reads a cached list.
        std::vector<MinimumList> unread;
        for (size_t i = 0; i < slots.size(); i++) {
          auto* ivf = slots[i].ivfEngine.get();
          if (ivf == nullptr || slots[i].liveVectorCount <= 0 || ivf->getNList() <= 0) continue;
          runs[i].ranking = ivf->coarseRun(request.dims);
          runs[i].liveSizes.assign(runs[i].ranking.entries.size(), -1);
          workBySeg[(size_t)slots[i].segOrd].coarseDims += (int64_t)ivf->getNList() * request.dims;
          if (minListScale > 0 && slots[i].liveVectorCount < tuning.segmentMinListMaxVectors) {
            auto minLists = (size_t)std::ceil(minListScale * std::sqrt((double)ivf->getNList()));
            auto& pos = allocation.cursors[i];
            while (selectedListIds[i].size() < minLists && runs[i].ranking.valid(pos)) {
              faiss::idx_t list = runs[i].listId(pos);
              bool read = ivf->cachedLists() && ivf->readsLiveSizes() && ivf->physicalListSize(list) > 0;
              if (read) unread.push_back({i, pos, selectedListIds[i].size()});
              selectedListIds[i].push_back(list);
              selectedCentroidDists[i].push_back(runs[i].dist(pos));
              selectedListLiveSizes[i].push_back(read ? -1 : liveSize(i, pos));
              // Outside the shared budget: charging it would starve the
              // large slots of the fraction they get today.
              pos++;
            }
          }
          if (!runs[i].ranking.valid(allocation.cursors[i])) continue;
          allocation.heads[i] = makeHead((int32_t)i, allocation);
          allocation.heapIndexes.push_back((int32_t)i);
        }
        allocation.heapSize = (int32_t)allocation.heapIndexes.size();
        readMinimumLists(unread);
      }

      // A minimum list of a slot: its cursor in the slot's run and its
      // position among the slot's selected lists.
      struct MinimumList { size_t slot, cursor, selected; };

      // Counts the live ids of the minimum lists `unread` of cached slots,
      // read in rounds within the round's cap instead of one blocking read
      // per list. They stay held for the scan while they fit.
      void readMinimumLists(std::span<const MinimumList> unread) {
        if (unread.empty()) return;
        uint64_t cap = listRoundChunks();
        std::vector<std::pair<size_t, faiss::idx_t>> batch;
        for (size_t next = 0; next < unread.size();) {
          batch.clear();
          size_t first = next;
          uint64_t chunks = heldChunks;
          for (; next < unread.size(); next++) {
            const auto& minimum = unread[next];
            faiss::idx_t list = runs[minimum.slot].listId(minimum.cursor);
            uint64_t added = chunksOf(slots[minimum.slot].ivfEngine->overlayLists().range((size_t)list, (size_t)list + 1));
            if (next > first && chunks + added > cap) break;
            batch.emplace_back(minimum.slot, list);
            chunks += added;
          }
          readLists(batch);
          for (size_t i = first; i < next; i++) {
            const auto& minimum = unread[i];
            selectedListLiveSizes[minimum.slot][minimum.selected] = liveSize(minimum.slot, minimum.cursor);
          }
          if (heldChunks > cap) release();
        }
      }

      int64_t liveSize(size_t slot, size_t cursor) {
        auto& size = runs[slot].liveSizes[cursor];
        if (size < 0) {
          faiss::idx_t list = runs[slot].listId(cursor);
          const char* bytes = heldBytes[slot].empty() || list < 0 ? nullptr : heldBytes[slot][(size_t)list];
          size = slots[slot].ivfEngine->liveListSize(list, workBySeg[(size_t)slots[slot].segOrd], bytes);
        }
        return size;
      }

      // Preview and dispatch traverse the same global list order. Only the
      // small merge state is copied for preview, never the centroid runs.
      // Live-size lookups under deletes are cached so preview does not make
      // dispatch visit those physical ids again. Their work is charged now.
      template <typename Append>
      void allocate(Allocation& state, const VectorSearchRequest& request, Append&& append) {
        allocate(state, request, [&](size_t slot, size_t cursor) { return liveSize(slot, cursor); },
                 std::forward<Append>(append));
      }

      template <typename Size, typename Append>
      void allocate(Allocation& state, const VectorSearchRequest& request, Size&& sizeOf, Append&& append) {
        if (request.round != VectorSearchRound::BREADTH || state.heapSize <= 0) return;
        bool advance = coarseScanned;
        if (!advance && state.cost + 1.0e-15 >= request.scanFraction) return;
        IndexedPQ<CoarseHead, CoarseHeadLess, int32_t> pq(state.heads, state.heapIndexes, state.heapSize);
        while (pq.size() > 0 && (advance || state.cost + 1.0e-15 < request.scanFraction)) {
          advance = false;
          int32_t slot = pq.indexOfTop();
          size_t cursor = state.cursors[(size_t)slot];
          int64_t live = sizeOf((size_t)slot, cursor);
          append((size_t)slot, cursor, live);
          if (ivfLiveTotal > 0) state.cost += (double)live / ivfLiveTotal;
          auto& pos = state.cursors[(size_t)slot];
          if (runs[(size_t)slot].ranking.valid(++pos)) {
            pq.top() = makeHead(slot, state);
            pq.updateTop();
          } else pq.removeTopIndex();
        }
        state.heapSize = (int32_t)pq.size();
      }

      static uint64_t chunksOf(const ReadRange& range) {
        const auto& extent = range.extent();
        uint64_t from = extent.offset() / LIST_ROUND_CHUNK;
        uint64_t to = (extent.offset() + extent.protectedLength() - 1) / LIST_ROUND_CHUNK + 1;
        return to - from;
      }
      uint64_t listRoundChunks() const {
        return std::max<uint64_t>(1, (uint64_t)std::max<int64_t>(tuning.listRoundBytes, 0) / LIST_ROUND_CHUNK);
      }
      // The lists of `sorted` (ascending ids of one slot) that are neither
      // held nor empty, as runs of lists contiguous in the file: f(first,
      // last). Lists between two of a run are empty.
      template <class F>
      void forUnheldRuns(size_t slot, std::span<const faiss::idx_t> sorted, F&& f) const {
        const auto& lists = slots[slot].ivfEngine->overlayLists();
        const auto& held = heldBytes[slot];
        auto wanted = [&](size_t list) { return held[list] == nullptr && lists.list_size(list) != 0; };
        for (size_t i = 0; i < sorted.size();) {
          size_t first = (size_t)sorted[i++];
          if (!wanted(first)) continue;
          size_t last = first + 1;
          for (; i < sorted.size(); i++) {
            size_t next = (size_t)sorted[i];
            if (!wanted(next)) continue;
            if (lists.bytesOf(last, next) != 0) break;
            last = next + 1;
          }
          f(first, last);
        }
      }

      // Reads the lists `wanted` (slot, list id) of cached slots that are not
      // held yet in one ReadRound, and holds them until release(). Adjacent
      // lists of a slot are one range. Rethrows the first failed read; the
      // lists it read are then released with it.
      void readLists(std::vector<std::pair<size_t, faiss::idx_t>>& wanted) {
        std::sort(wanted.begin(), wanted.end());
        wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());
        struct Run { size_t slot, first, last; };
        std::vector<Run> runs;
        std::vector<faiss::idx_t> ids;
        for (size_t b = 0; b < wanted.size();) {
          size_t slot = wanted[b].first, e = b;
          ids.clear();
          while (e < wanted.size() && wanted[e].first == slot) {
            if (wanted[e].second >= 0) ids.push_back(wanted[e].second);
            e++;
          }
          if (slots[slot].ivfEngine && slots[slot].ivfEngine->cachedLists()) {
            forUnheldRuns(slot, ids, [&](size_t first, size_t last) { runs.push_back({slot, first, last}); });
          }
          b = e;
        }
        if (runs.empty()) return;
        auto scope = std::make_unique<OperationReadScope>();
        std::vector<const char*> views(runs.size());
        {
          ReadRound round(scope->scope);
          std::vector<size_t> slotsOf;
          slotsOf.reserve(runs.size());
          for (const auto& run : runs) {
            slotsOf.push_back(round.require(slots[run.slot].ivfEngine->overlayLists().range(run.first, run.last)));
          }
          round.submit();
          round.wait();
          for (size_t i = 0; i < runs.size(); i++) {
            if (!round.ok(slotsOf[i])) std::rethrow_exception(round.error(slotsOf[i]));
            views[i] = round.view(slotsOf[i]).data();
          }
          round.adopt();
          listRoundsForTests.fetch_add(1, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < runs.size(); i++) {
          const auto& run = runs[i];
          const auto& lists = slots[run.slot].ivfEngine->overlayLists();
          heldChunks += chunksOf(lists.range(run.first, run.last));
          for (size_t list = run.first; list < run.last; list++) {
            heldBytes[run.slot][list] = views[i] + lists.bytesOf(run.first, list);
            heldLists.emplace_back(run.slot, (faiss::idx_t)list);
          }
        }
        heldScopes.push_back(std::move(scope));
        uint64_t peak = listRoundPeakChunksForTests.load(std::memory_order_relaxed);
        while (heldChunks > peak && !listRoundPeakChunksForTests.compare_exchange_weak(peak, heldChunks, std::memory_order_relaxed)) {}
      }

      // Releases every held list.
      void release() noexcept {
        for (auto [slot, list] : heldLists) heldBytes[slot][(size_t)list] = nullptr;
        heldLists.clear();
        heldScopes.clear();
        heldChunks = 0;
      }

      // Under deletes the allocator prices a cached slot's list by its live
      // ids, which would read lists one at a time. Instead, project the
      // allocation with physical sizes standing in for unknown live sizes.
      // They are never smaller, so the projection is a prefix of the real
      // allocation (the order is by centroid score alone). Read every cached
      // list of the projection and the next head in one round, count the live
      // ids of those of unknown size, and repeat until the projection needs no
      // unknown size; each pass learns at least one size, so this ends. A pass
      // after the first reads only the lists the projection grew by. The
      // allocation (and nextFraction()) then read nothing, and the round's
      // scan finds its lists held unless holding them would pass the round's
      // cap, in which case they are released and read again with the scan.
      void resolveLiveSizes(const Allocation& state, const VectorSearchRequest& request) {
        if (!cachedLiveSizes || request.round != VectorSearchRound::BREADTH) return;
        std::vector<std::pair<size_t, size_t>> unknown;
        std::vector<std::pair<size_t, faiss::idx_t>> others, batch;
        uint64_t cap = listRoundChunks();
        auto chunksOfList = [&](size_t slot, faiss::idx_t list) {
          return chunksOf(slots[slot].ivfEngine->overlayLists().range((size_t)list, (size_t)list + 1));
        };
        for (;;) {
          unknown.clear();
          others.clear();
          auto sizeOf = [&](size_t slot, size_t cursor) {
            const auto& ivf = *slots[slot].ivfEngine;
            faiss::idx_t list = runs[slot].listId(cursor);
            bool held = ivf.cachedLists() && heldBytes[slot][(size_t)list] != nullptr;
            int64_t live = runs[slot].liveSizes[cursor];
            if (live < 0 && ivf.cachedLists() && ivf.readsLiveSizes() && !held) {
              unknown.emplace_back(slot, cursor);
              return ivf.physicalListSize(list);
            }
            if (ivf.cachedLists() && !held) others.emplace_back(slot, list);
            return live >= 0 ? live : liveSize(slot, cursor);
          };
          Allocation projected = state;
          allocate(projected, request, sizeOf, [](size_t, size_t, int64_t) {});
          if (projected.heapSize > 0) {
            IndexedPQ<CoarseHead, CoarseHeadLess, int32_t> pq(projected.heads, projected.heapIndexes, projected.heapSize);
            size_t slot = (size_t)pq.indexOfTop();
            sizeOf(slot, projected.cursors[slot]);
          }
          if (unknown.empty()) return;
          // The lists of unknown size in batches within the round's cap (at
          // least one list each); the last batch also takes the projection's
          // other lists while they fit, so the scan finds them held.
          for (size_t next = 0; next < unknown.size();) {
            batch.clear();
            size_t first = next;
            uint64_t chunks = heldChunks;
            for (; next < unknown.size(); next++) {
              auto [slot, cursor] = unknown[next];
              uint64_t added = chunksOfList(slot, runs[slot].listId(cursor));
              if (next > first && chunks + added > cap) break;
              batch.emplace_back(slot, runs[slot].listId(cursor));
              chunks += added;
            }
            if (next == unknown.size()) {
              for (auto [slot, list] : others) {
                uint64_t added = chunksOfList(slot, list);
                if (chunks + added > cap) continue;
                batch.emplace_back(slot, list);
                chunks += added;
              }
            }
            readLists(batch);
            for (size_t i = first; i < next; i++) liveSize(unknown[i].first, unknown[i].second);
            if (heldChunks > cap) release();
          }
        }
      }

      void allocateToBudget(const VectorSearchRequest& request) {
        ensureCoarseReady(request);
        resolveLiveSizes(allocation, request);
        allocate(allocation, request, [&](size_t slot, size_t cursor, int64_t live) {
          selectedListIds[slot].push_back(runs[slot].listId(cursor));
          selectedCentroidDists[slot].push_back(runs[slot].dist(cursor));
          selectedListLiveSizes[slot].push_back(live);
        });
      }

      /// The ranges of one split flat slot select into the slot's top
      /// candidates here (top groups for a group-collapsed scan), so the
      /// round keeps what a whole scan returns rather than that many hits
      /// per range. A range takes the top and scans into it; ranges that
      /// start while another holds it scan into tops of their own, which
      /// the holder folds in before handing the top back.
      struct RangeMerge {
        using Heap = typename SegmentFlatColumnVectorEngine<Groups, Owned>::Heap;
        std::mutex mutex;
        std::unique_ptr<Heap> top;  // null while a range holds it
        std::vector<std::unique_ptr<Heap>> waiting;  // to fold into the top
        std::optional<VectorEngineHit> floor;  // the top's, when last handed back
        size_t pending = 0;  // ranges not yet finished
        explicit RangeMerge(Heap&& heap) : top(std::make_unique<Heap>(std::move(heap))) {}
      };

      /// One scan task: a contiguous range of one IVF slot's selected lists
      /// (chunked to at least scanTaskGrainVectors live vectors), or a
      /// non-IVF slot (listBegin == listEnd == 0): whole, or a range of at
      /// least flatScanTaskGrainValues vector values when its scan splits.
      struct ScanUnit {
        int32_t slotOrd;
        size_t listBegin;
        size_t listEnd;
        int64_t live;
        RankRange ranks = {};
        RangeMerge* merge = nullptr;  // set for a range
      };

      VectorSearchWork scanUnit(const ScanUnit& unit, const VectorSearchRequest& request,
                                BoundedScanCut<Groups, Owned>& cut) const {
        const auto& slot = slots[(size_t)unit.slotOrd];
        if (slot.ivfEngine == nullptr) {
          VectorSearchRequest subReq = request;
          subReq.candidates = std::min(kDocs, slot.vectorCount);
          if (slot.completing) subReq.eligible = {}; // Full-domain max-sim, even for previously pooled docs.
          // Flat slots only ever hold the column engine.
          using FlatEngine = SegmentFlatColumnVectorEngine<Groups, Owned>;
          auto& engine = static_cast<FlatEngine&>(*slot.engine);
          UnitKeyReader<Groups> keyReader(groupPlan);
          auto offerResolved = [&](const VectorEngineHit& hit) {
            const auto* key = keyReader.read(hit.segOrd, groupV2d[(size_t)hit.segOrd].resolveUnit(hit.valueRank));
            if (key) intervals.offerExact(hit, *key);
          };
          if (unit.merge == nullptr) {
            auto part = engine.search(subReq, unit.ranks);
            if (part.scoresAreExact) for (const auto& hit : part.hits) offerResolved(hit);
            cut.foldPart(part);
            return part.work;
          }
          // A range scans into its slot's top when no other range holds it,
          // so ranges run one after another (serially, or as the adaptive
          // fan-out's caller runs them) select exactly as one whole scan:
          // no top restarts per range and no second fold. A range that
          // finds the top held scans into a top of its own, skipping hits
          // below the floor the top last had, and folds it in when it can
          // take the top, or leaves it for the holder. Folding is order
          // independent: a group keeps its best hit in the total order, and
          // the top keeps the best groups, as one whole scan does. The lock
          // only passes tops around; scans and folds run outside it. The
          // last range to finish offers the slot's final top to the
          // interval collector, as a whole scan offers its hits, and hands
          // it to the cut.
          using Heap = typename RangeMerge::Heap;
          auto& merge = *unit.merge;
          std::unique_ptr<Heap> held;
          std::optional<VectorEngineHit> floor;
          {
            std::lock_guard lock(merge.mutex);
            held = std::move(merge.top);
            floor = merge.floor;
          }
          std::vector<std::unique_ptr<Heap>> folds;
          VectorSearchResult part;
          if (held) part = engine.searchInto(subReq, unit.ranks, *held);
          else {
            folds.push_back(std::make_unique<Heap>(engine.makeHeap(subReq.candidates)));
            part = floor ? engine.template searchInto<true>(subReq, unit.ranks, *folds.back(), &*floor)
                : engine.searchInto(subReq, unit.ranks, *folds.back());
            std::lock_guard lock(merge.mutex);
            if (!merge.top) {
              // The holder folds this top in before handing its own back.
              for (auto& heap : folds) merge.waiting.push_back(std::move(heap));
              assert(merge.pending > 1);
              merge.pending--;
              return part.work;
            }
            held = std::move(merge.top);
          }
          bool last = false;
          for (;;) {
            for (auto& heap : folds) held->merge(*heap);
            if (!folds.empty()) flatRangeFoldsForTests.fetch_add((int64_t)folds.size(), std::memory_order_relaxed);
            folds.clear();
            std::lock_guard lock(merge.mutex);
            if (!merge.waiting.empty()) {
              folds.swap(merge.waiting);
              continue;
            }
            if (const auto* current = held->floor()) merge.floor = *current;
            assert(merge.pending > 0);
            last = --merge.pending == 0;
            if (!last) merge.top = std::move(held);
            break;
          }
          if (!last) return part.work;
          if (part.scoresAreExact) {
            if constexpr (Groups) {
              held->forEachKeyed([&](const VectorEngineHit& hit, const CollapseKey& key, int32_t) {
                intervals.offerExact(hit, key);
              });
            }
          }
          part.hits = held->take();
          if constexpr (!Groups) {
            if (part.scoresAreExact) for (const auto& hit : part.hits) offerResolved(hit);
          }
          std::sort(part.hits.begin(), part.hits.end(), betterHit);
          cut.foldPart(part);
          return part.work;
        }
        assert(selectedListIds[(size_t)unit.slotOrd].size()
               == selectedCentroidDists[(size_t)unit.slotOrd].size());
        return slot.ivfEngine->searchSelectedLists(
          request,
          std::span<const faiss::idx_t>(
            selectedListIds[(size_t)unit.slotOrd].data() + unit.listBegin,
            unit.listEnd - unit.listBegin),
          std::span<const float>(
            selectedCentroidDists[(size_t)unit.slotOrd].data() + unit.listBegin,
            unit.listEnd - unit.listBegin),
          heldBytes[(size_t)unit.slotOrd], unit.live, cut);
      }

      // The unit's lists that a cached slot reads, and the chunks they span
      // (adjacent lists counted once).
      uint64_t unitLists(const ScanUnit& unit, std::vector<std::pair<size_t, faiss::idx_t>>& wanted,
                         std::vector<faiss::idx_t>& sorted) const {
        size_t slot = (size_t)unit.slotOrd;
        const auto* ivf = slots[slot].ivfEngine.get();
        if (ivf == nullptr || !ivf->cachedLists() || unit.listBegin == unit.listEnd) return 0;
        const auto& selected = selectedListIds[slot];
        sorted.assign(selected.begin() + (ptrdiff_t)unit.listBegin, selected.begin() + (ptrdiff_t)unit.listEnd);
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        std::erase_if(sorted, [](faiss::idx_t list) { return list < 0; });
        uint64_t chunks = 0;
        forUnheldRuns(slot, sorted, [&](size_t first, size_t last) {
          chunks += chunksOf(ivf->overlayLists().range(first, last));
          for (size_t list = first; list < last; list++) wanted.emplace_back(slot, (faiss::idx_t)list);
        });
        return chunks;
      }

    public:
      CompositeVectorEngine(std::vector<EngineSlot<Groups, Owned>>&& slots,
                            int64_t ivfLiveTotal, int64_t kDocs, int32_t metric,
                            FanoutScope* fanout, const CollapsePlan* groupPlan,
                            std::span<const Binding<Owned>> groupV2d, KnnIntervalCollector<Groups>& intervals,
                            std::span<VectorSearchWork> workBySeg, double minListScale = 0)
        : intervals(intervals), groupPlan(groupPlan), groupV2d(groupV2d), slots(std::move(slots)),
          workBySeg(workBySeg), ivfLiveTotal(ivfLiveTotal), kDocs(kDocs), metric(metric), fanout(fanout),
          minListScale(minListScale) {
        heldBytes.resize(this->slots.size());
        for (size_t i = 0; i < this->slots.size(); i++) {
          const auto* ivf = this->slots[i].ivfEngine.get();
          if (ivf == nullptr || !ivf->cachedLists()) continue;
          heldBytes[i].assign((size_t)ivf->getNList(), nullptr);
          anyCached = true;
          cachedLiveSizes |= ivf->readsLiveSizes();
        }
      }

      double coveredFraction() const { return std::min(1.0, allocation.cost); }
      std::vector<size_t> listsProbedBySegment() const {
        std::vector<size_t> counts(workBySeg.size());
        // Watermarks survive completion and count each scanned list once,
        // independent of bounded DEPTH rescans.
        for (size_t i = 0; i < scannedListCount.size(); i++) counts[(size_t)slots[i].segOrd] = scannedListCount[i];
        return counts;
      }
      bool breadthExhausted() const { return allocation.heapSize <= 0; }
      bool hasCoveredBounded() const {
        for (size_t i = 0; i < slots.size(); i++)
          if (slots[i].ivfEngine && !slots[i].ivfEngine->usesIntervals() && !selectedListIds[i].empty()) return true;
        return false;
      }
      double nextFraction() {
        if (allocation.heapSize <= 0) return allocation.cost;
        IndexedPQ<CoarseHead, CoarseHeadLess, int32_t> pq(allocation.heads, allocation.heapIndexes, allocation.heapSize);
        size_t slot = (size_t)pq.indexOfTop();
        return std::min(1.0, allocation.cost + (double)liveSize(slot, allocation.cursors[slot]) / ivfLiveTotal);
      }

      std::vector<VectorSearchWork> preview(const VectorSearchRequest& request) {
        assert(coarseReady);
        std::vector<VectorSearchWork> work(workBySeg.size());
        auto add = [&](size_t slot, faiss::idx_t list) {
          auto& w = work[(size_t)slots[slot].segOrd];
          w.physicalEntries += slots[slot].ivfEngine->physicalListSize(list);
          w.listSetups++; w.ivfRounds = 1;
        };
        if (request.round == VectorSearchRound::DEPTH) {
          for (size_t i = 0; i < slots.size(); i++) if (slots[i].ivfEngine && !slots[i].ivfEngine->usesIntervals())
            for (auto list : selectedListIds[i]) add(i, list);
        } else {
          // The lists this reads stay held for the round that follows.
          resolveLiveSizes(allocation, request);
          Allocation projected = allocation;
          allocate(projected, request, [&](size_t slot, size_t cursor, int64_t) { add(slot, runs[slot].listId(cursor)); });
        }
        return work;
      }

      void complete(int32_t segOrd, std::unique_ptr<VectorEngine> exact) {
        for (auto& slot : slots) if (slot.segOrd == segOrd) {
          assert(slot.ivfEngine);
          ivfLiveTotal -= slot.liveVectorCount;
          slot.ivfEngine.reset(); slot.engine = std::move(exact);
          slot.flatPending = slot.completing = true;
          break;
        }
        allocation.cost = 0;
        allocation.heapIndexes.clear();
        for (size_t i = 0; i < slots.size(); i++) if (slots[i].ivfEngine) {
          for (int64_t live : selectedListLiveSizes[i]) allocation.cost += (double)live / ivfLiveTotal;
          if (runs[i].ranking.valid(allocation.cursors[i])) {
            allocation.heads[i] = makeHead((int32_t)i, allocation);
            allocation.heapIndexes.push_back((int32_t)i);
          }
        }
        allocation.heapSize = (int32_t)allocation.heapIndexes.size();
      }

      VectorSearchResult search(const VectorSearchRequest& request) override {
        VectorSearchResult merged;
        merged.scoresAreExact = true;
        merged.boundedSelection = VectorSelection::COMPLETE;
        merged.breadthExhausted = true;
        if (request.candidates <= 0) return merged;
        // Lists this round holds (read for live sizes, by preview() before it,
        // or for its scan) are released when it returns or throws.
        auto releaseHeld = scope_guard([&] { release(); });

        // Every allocated list is scanned before the host checks fill.
        allocateToBudget(request);
        bool depthGrew = request.round == VectorSearchRound::DEPTH;

        // Build the round's flat worklist: IVF tails chunked by live-vector
        // cost (the allocator already priced every selected list), non-IVF
        // slots whole or in ranges.  An under-grain remainder folds into the
        // previous chunk rather than becoming a trivial task.  Boundaries do
        // not depend on the execution mode.
        std::vector<ScanUnit> units;
        std::vector<std::unique_ptr<RangeMerge>> merges;
        for (size_t i = 0; i < slots.size(); i++) {
          auto& slot = slots[i];
          if (slot.ivfEngine != nullptr) {
            if (request.round == VectorSearchRound::COMPLETION) continue;
            size_t total = selectedListIds[i].size();
            size_t start = depthGrew && !slot.ivfEngine->usesIntervals() ? 0 : scannedListCount[i];
            scannedListCount[i] = total;
            if (start >= total) continue;
            int64_t grain = std::max<int64_t>(1, scanTaskGrainVectors);
            size_t firstUnit = units.size();
            size_t chunkBegin = start;
            int64_t chunkLive = 0;
            for (size_t l = start; l < total; l++) {
              chunkLive += selectedListLiveSizes[i][l];
              if (chunkLive >= grain) {
                units.push_back({(int32_t)i, chunkBegin, l + 1, chunkLive});
                chunkBegin = l + 1;
                chunkLive = 0;
              }
            }
            if (chunkBegin < total) {
              if (units.size() > firstUnit) {
                units.back().listEnd = total;
                units.back().live += chunkLive;
              } else {
                units.push_back({(int32_t)i, chunkBegin, total, chunkLive});
              }
            }
          } else if (slot.flatPending) {
            slot.flatPending = false;
            // A large flat scan splits into ranges (ranks, or members of a
            // walked domain), so one big segment (the usual shape after
            // merges) spreads over cores instead of bounding the round.
            // Ranges are cut by position, not by mode.
            int64_t chunk = std::max<int64_t>({1, scanTaskGrainVectors,
                flatScanTaskGrainValues / std::max<int64_t>(1, request.dims)});
            // Small slots skip opening their column to ask.
            RangeScan split;
            if (slot.vectorCount >= 2 * chunk)
              split = static_cast<SegmentFlatColumnVectorEngine<Groups, Owned>&>(*slot.engine).rangeScan();
            auto [ranks, align] = split;
            chunk = std::max(chunk, align);
            if (ranks < 2 * chunk) {
              units.push_back({(int32_t)i, 0, 0, slot.liveVectorCount});
              continue;
            }
            // Three ranges at least: the adaptive fan-out runs the first
            // child to earn credit and needs two more to split. Interior
            // boundaries fall on the alignment.
            int64_t count = std::max<int64_t>(3, ranks / chunk);
            int64_t begin = 0;
            auto& engine = static_cast<SegmentFlatColumnVectorEngine<Groups, Owned>&>(*slot.engine);
            RangeMerge* merge = merges.emplace_back(
                std::make_unique<RangeMerge>(engine.makeHeap(std::min(kDocs, slot.vectorCount)))).get();
            for (int64_t c = 1; c <= count; c++) {
              int64_t end = c == count ? ranks : ranks * c / count / align * align;
              if (end <= begin) continue;
              int64_t live = (int64_t)((__int128)slot.liveVectorCount * (end - begin) / ranks);
              units.push_back({(int32_t)i, 0, 0, std::max<int64_t>(1, live), RankRange{begin, end}, merge});
              merge->pending++;
              flatRangeUnitsForTests.fetch_add(1, std::memory_order_relaxed);
              begin = end;
            }
          }
        }

        if (!units.empty()) {
          // A new cut is a fresh epoch, including DEPTH rounds that exclude
          // the banked hits. Carrying their previous floor would starve it.
          BoundedScanCut<Groups, Owned> cut(request.candidates, groupPlan, groupV2d, request.perKey);
          std::vector<VectorSearchWork> work(units.size());
          // Cached slots: the lists of units [u, e) are read in one round,
          // at most listRoundBytes of them beyond those already held (at least
          // one unit), and released once the units are scanned, before the
          // next units' lists are read. Without cached slots this is one pass
          // that reads nothing.
          std::vector<std::pair<size_t, faiss::idx_t>> wanted;
          std::vector<faiss::idx_t> sorted;
          uint64_t cap = listRoundChunks();
          size_t published = 0;
          for (size_t u = 0; u < units.size();) {
            size_t e = units.size();
            if (anyCached) {
              wanted.clear();
              uint64_t chunks = heldChunks;
              for (e = u; e < units.size(); e++) {
                size_t mark = wanted.size();
                uint64_t added = unitLists(units[e], wanted, sorted);
                if (e > u && chunks + added > cap) {
                  wanted.resize(mark);
                  break;
                }
                chunks += added;
              }
              readLists(wanted);
            }
            FanoutScope runner = fanout ? fanout->child() : FanoutScope(nullptr, FanoutPolicy::EVERY);
            // Units are unranked and share only the cut's floor, which any
            // order reaches with identical final hits: exhaustive, sized by the
            // live vectors each unit scans (one field, so dims cancel out).
            published += task_group_fanout(fanout ? &runner : nullptr, e - u, FanoutKind::EXHAUSTIVE,
                [&](size_t i) { return FanoutSize{(uint64_t)std::max<int64_t>(1, units[u + i].live), 0}; },
                [&](size_t i) { return [&, i = u + i]() { work[i] = scanUnit(units[i], request, cut); }; });
            runner.join();
            if (e < units.size()) release();
            u = e;
          }
          if (published) parallelScanRoundsForTests.fetch_add(1, std::memory_order_relaxed);
          merged = cut.take();
          for (size_t i = 0; i < units.size(); i++) {
            if (i == 0 || units[i].slotOrd != units[i - 1].slotOrd) {
              work[i].rounds++;
              if (slots[(size_t)units[i].slotOrd].ivfEngine) work[i].ivfRounds++;
            }
            workBySeg[(size_t)slots[(size_t)units[i].slotOrd].segOrd] += work[i];
            merged.work += work[i];
          }
        }

        coarseScanned = true;
        intervals.compact();
        merged.coveredFraction = coveredFraction();
        merged.breadthExhausted = breadthExhausted();
        merged.nextFraction = nextFraction();
        return merged;
      }
    };
  };

  class Scorer final : public Query::Scorer {
    std::span<const Hit> hits;
    int32_t cur = -1;
    float maxScore = 0.0f;

  public:
    explicit Scorer(std::span<const Hit> hits) noexcept : hits(hits) {
      for (const Hit& hit : hits) maxScore = std::max(maxScore, hit.score);
    }

    int32_t next() override {
      cur++;
      return cur < (int32_t)hits.size() ? hits[cur].docId : PostingsReader::END;
    }

    int32_t advance(int32_t docid) override {
      assert(docId() < docid);  // strict Scorer contract; callers guard
      int32_t doc;
      while ((doc = next()) < docid) {}
      return doc;
    }

    int32_t docId() override {
      if (cur < 0) return -1;
      return cur < (int32_t)hits.size() ? hits[cur].docId : PostingsReader::END;
    }

    float score() override {
      assert(cur >= 0 && cur < (int32_t)hits.size());
      return hits[cur].score;
    }

    float getMaxScore(int32_t upTo) override {
      unused(upTo);
      return maxScore;
    }

    float getMaxScoreForSetup(int32_t upTo) override {
      unused(upTo);
      return maxScore;
    }
  };

private:
  /// Fill `bits` with the all-set pattern for n ranks: ceil(n/8) 0xFF bytes
  /// with the tail bits past n cleared.  Every rank bitmap in this file
  /// keeps that tail invariant, so popcount(bits) == set ranks (see
  /// RankLiveBitmap); build them through here so the mask lives once.
  template <class Allocator>
  static void fillAllRanksSet(std::vector<uint8_t, Allocator>& bits, int64_t n) {
    bits.assign(((size_t)n + 7) / 8, (uint8_t)0xFF);
    if (n & 7) {
      bits.back() = (uint8_t)(0xFFu >> (8 - (n & 7)));
    }
  }

  // Query-owned rank domain. Original cardinality survives pooled clears;
  // remaining also subtracts pending seen-hash entries before their first
  // fold. Both counts are exact once the domain is mapped, even for multi.
  struct RankEligibility {
    std::pmr::vector<uint8_t> owned;
    std::span<const uint8_t> bits;
    int64_t original = -1, remaining = -1;

    explicit RankEligibility(std::pmr::memory_resource* resource) : owned(resource) {}

    void reset() { owned.clear(); bits = {}; original = remaining = -1; }

    bool clear(int64_t rank, int64_t numVectors, VectorSearchWork& work) {
      if (owned.empty()) {
        if (bits.empty()) fillAllRanksSet(owned, numVectors);
        else owned.assign(bits.begin(), bits.end());
        bits = owned;
        work.foldWords += (numVectors + 63) / 64;
      }
      uint8_t mask = (uint8_t)(1u << (rank & 7));
      auto& byte = owned[(size_t)(rank >> 3)];
      bool fresh = (byte & mask) != 0;
      byte &= (uint8_t)~mask;
      remaining -= fresh;
      return fresh;
    }
  };

  static bool domainComplement(DocSet& domain, int32_t maxDoc) {
    return domain.type != DocSet::ARRAY && domain.card() > maxDoc - domain.card();
  }

  // Cheap counts and folds share this walk. Large multi-valued domains are
  // estimated for planning, then folded before setting the IVF stopping target.
  // End-value ranks are prefix sums; subtract the complement when smaller.
  template <class Emit>
  // Forced inline: an out-of-line fold costs a filtered search 3% (hugin, 2026-11-17).
  static LUXIR_INLINE SegmentEligibility walkDomainRanges(VectorReader& vr, DocSet& domain, int32_t maxDoc,
                                              VectorSearchWork& work, Emit emit) {
    domainWalksForTests.fetch_add(1, std::memory_order_relaxed);
    auto& col = vr.strColReader();
    if (col.docsReader().noRows()) return {0, 0, false};
    bool sparse = col.docsReader().bitset() != nullptr;
    bool complement = domainComplement(domain, maxDoc);
    int64_t visited = complement ? maxDoc - domain.card() : domain.card();
    SegmentEligibility counts{complement ? vr.docsWithField() : 0, complement ? vr.numVectors() : 0, false};
    StrColReader::DocIterator docs(col);
    std::optional<MonoReader::BulkValues> ranges;
    if (vr.multiValued() && (double)visited / std::max((int64_t)1, (int64_t)vr.docsWithField()) >= FLAT_RANGE_POINT_DENSITY)
      ranges.emplace(*col.getEndValueRankReader());
    auto map = [&](int32_t doc) {
      if (doc >= maxDoc) return;
      work.foldDocs++;
      if (sparse) work.sparseMaps++;
      if (docs.docId() < doc) docs.advance(doc);
      if (docs.docId() != doc) return;
      int64_t begin = docs.rank(), end = begin + 1;
      if (vr.multiValued()) {
        work.multiMaps++;
        if (ranges) {
          int64_t rank = begin;
          begin = rank == 0 ? 0 : ranges->valueAt(rank - 1);
          end = ranges->valueAt(rank);
        } else std::tie(begin, end) = docs.valueRange();
      }
      counts.eligibleDocs += complement ? -1 : 1;
      counts.eligibleVectors += complement ? begin - end : end - begin;
      emit(begin, end, complement);
    };
    if (complement) {
      auto& domainBits = ((const BitDocSet&)domain).bits();
      screaming::FixedBitSet::visitZeroes(domainBits.words, (int32_t)screaming::FixedBitSet::sizeInWords(maxDoc), map);
    } else domain.forEach(map);
    return counts;
  }

  template <class Allocator>
  static LUXIR_INLINE int64_t foldDomain(VectorReader& vr, DocSet& domain, int32_t maxDoc,
                            std::vector<uint8_t, Allocator>& bits, VectorSearchWork& work) {
    if (domainComplement(domain, maxDoc)) fillAllRanksSet(bits, vr.numVectors());
    else bits.assign(((size_t)vr.numVectors() + 7) / 8, 0);
    work.foldWords += (vr.numVectors() + 63) / 64;
    return walkDomainRanges(vr, domain, maxDoc, work, [&](int64_t begin, int64_t end, bool complement) {
      // A document can hold many vectors; fill its interior bytes in bulk.
      while (begin < end && (begin & 7)) {
        uint8_t mask = (uint8_t)(1u << (begin & 7));
        if (complement) bits[(size_t)(begin >> 3)] &= (uint8_t)~mask;
        else bits[(size_t)(begin >> 3)] |= mask;
        begin++;
      }
      if (end - begin >= 8) {
        std::fill(bits.begin() + (begin >> 3), bits.begin() + (end >> 3), complement ? 0 : 0xff);
        begin = end & ~(int64_t)7;
      }
      while (begin < end) {
        uint8_t mask = (uint8_t)(1u << (begin & 7));
        if (complement) bits[(size_t)(begin >> 3)] &= (uint8_t)~mask;
        else bits[(size_t)(begin >> 3)] |= mask;
        begin++;
      }
    }).eligibleVectors;
  }

  /// Build the RankLiveBitmap (rank-space liveness + exact live vector
  /// count) for one segment's vector field.  Run once per liveDocs
  /// generation (cached on LiveDocs by field), and sized by the segment's
  /// smaller of live/deleted docs rather than its vectors, using the same
  /// forward doc-to-rank fold as query domains. The engines' reverse
  /// (valueRank -> docId) map is never consulted. Dense single-valued
  /// needs no walk at all: valueRank == docId, so the liveDocs words
  /// themselves are the bitmap (borrowed; query handles pin LiveDocs) and the
  /// segment's cached live count is the cardinality.
  static RankLiveBitmap buildRankLiveBitmap(IndexReader::Segment& seg,
                                            VectorReader& vr,
                                            int64_t numVectors) {
    rankLiveBitmapBuildsForTests.fetch_add(1, std::memory_order_relaxed);
    LiveDocs& live = *seg.liveDocs();
    const screaming::FixedBitSet& liveBits = live.bitset();
    size_t numBytes = ((size_t)numVectors + 7) / 8;
    StrColReader& col = vr.strColReader();
    const bool multi = vr.multiValued();
    auto& dr = col.docsReader();
    if (!multi && dr.allRows()) {
      static_assert(std::endian::native == std::endian::little,
                    "liveDocs words double as the LSB-first byte bitmap");
      assert((int64_t)live.size() == numVectors);
      return {(const uint8_t*)liveBits.words, numBytes, (int64_t)live.numLive(),
              nullptr};
    }

    auto owned = std::make_unique<std::vector<uint8_t>>();
    VectorSearchWork work;
    int64_t liveVectors = foldDomain(vr, live.docset(), live.size(), *owned, work);
    const uint8_t* data = owned->data();
    return {data, numBytes, liveVectors, std::move(owned)};
  }

  /// O(1) planning and candidate-cap upper bound without a per-query rank walk.
  /// IVF slots replace it with the cached RankLiveBitmap count under deletes
  /// before setting execution effort. Exact slots can keep the upper bound:
  /// their scan still checks the live domain. Exact without deletes and for
  /// dense single-valued columns; sparse and multi-valued counts may be high.
  static int64_t liveVectorUpperBound(IndexReader::Segment& segment,
                                      VectorReader& vr) {
    if (!vr.multiValued()) {
      // Each live doc holds at most one vector.
      return std::min<int64_t>(vr.numVectors(), segment.liveCountBounds().second);
    }
    return vr.numVectors();
  }

  /// Max-sim collapse of one doc's run of doc-ordered vector positions: scores
  /// each position in [begin, end) via scoreAt and returns (bestPos, bestScore).
  /// Ties keep the lowest position, so the dense engine scan (positions are
  /// valueRanks) and the sparse host rescore (positions are candidate indexes)
  /// rank a doc's equal-scoring vectors identically.
  template <typename ScoreAt>
  static LUXIR_INLINE std::pair<int64_t, float> bestInRun(int64_t begin, int64_t end, ScoreAt&& scoreAt) {
    assert(begin < end);
    int64_t bestPos = begin;
    float bestScore = scoreAt(begin);
    for (int64_t pos = begin + 1; pos < end; pos++) {
      float score = scoreAt(pos);
      if (score > bestScore) {
        bestScore = score;
        bestPos = pos;
      }
    }
    return {bestPos, bestScore};
  }

  // Terminal selection has two disjoint read sets, both sorted by segment and
  // value rank. Exact slots reuse their scores; bounded group nominations read
  // the whole document. Interval records never acquire that bounded expansion.
  template <bool Groups, bool Owned>
  static void rescoreAndCollapseCandidates(std::vector<VectorEngineHit>& candidates,
                                           KnnIntervalCollector<Groups>& collector,
                                           IndexReader& reader,
                                           IndexReader::FieldSegments segInfos,
                                           std::span<const Binding<Owned>> v2dPerSeg,
                                           std::span<const char> segApprox,
                                           const float* queryPtr, int32_t dims, int32_t metric,
                                           int64_t kDocs, std::vector<DocHit>& docHits,
                                           FanoutScope* fanout, std::span<VectorSearchWork> workBySeg,
                                           const CollapsePlan* groupPlan = nullptr) {
    auto rankOrder = [](const VectorEngineHit& a, const VectorEngineHit& b) {
      return a.segOrd != b.segOrd ? a.segOrd < b.segOrd : a.valueRank < b.valueRank;
    };
    std::sort(candidates.begin(), candidates.end(), rankOrder);
    UnitKeyReader<Groups> keyReader(groupPlan);
    for (size_t begin = 0; begin < candidates.size();) {
      int32_t segOrd = candidates[begin].segOrd;
      size_t end = begin + 1;
      while (end < candidates.size() && candidates[end].segOrd == segOrd) end++;
      bool exact = !segApprox[(size_t)segOrd];
      std::optional<VectorReader> column;
      std::optional<VectorReader::Iterator> docs;
      if constexpr (Groups) if (!exact) {
        const auto& info = *segInfos.at((size_t)segOrd);
        column.emplace(reader.segments()[(size_t)segOrd].postingsReader(), info, VectorReader::Values::DEFERRED);
        if (column->multiValued()) docs.emplace(column->strColReader());
      }
      auto guard = MemPool::threadLocalPoolGuard();
      UnitCursor<Owned> units(v2dPerSeg[(size_t)segOrd], guard.pool());
      int32_t lastDoc = -1;
      for (size_t i = begin; i < end; i++) {
        auto hit = candidates[i];
        int32_t doc = v2dPerSeg[(size_t)segOrd].resolve(hit.valueRank);
        const auto* key = keyReader.read(segOrd, units.resolve(hit.valueRank));
        if (key == nullptr) continue;
        if (docs) {
          if (lastDoc == doc) continue;
          lastDoc = doc;
          if (docs->docId() < doc) docs->advance(doc);
          auto [first, last] = docs->valueRange();
          for (int64_t rank = first; rank < last; rank++) {
            collector.mandatory({hit.score, segOrd, rank}, *key, false);
          }
        } else collector.mandatory(hit, *key, exact);
      }
      begin = end;
    }

    auto& records = collector.retained();
    std::sort(records.begin(), records.end(), [&](const auto& a, const auto& b) {
      if (rankOrder(a.hit, b.hit)) return true;
      if (rankOrder(b.hit, a.hit)) return false;
      return a.exact > b.exact;
    });
    records.erase(std::unique(records.begin(), records.end(), [](const auto& a, const auto& b) {
      return a.hit.segOrd == b.hit.segOrd && a.hit.valueRank == b.hit.valueRank;
    }), records.end());
    for (auto& record : records) record.unit->seed = KnnIntervalCollector<Groups>::NO_SLOT;
    for (size_t i = 0; i < records.size(); i++) {
      auto& record = records[i];
      size_t& best = record.unit->seed;
      if (best == KnnIntervalCollector<Groups>::NO_SLOT || betterHit(record.hit, records[best].hit)) best = i;
      record.selected = record.mandatory || record.exact;
    }
    auto* resource = collector.memoryResource();
    std::pmr::vector<size_t> seeds(resource);
    auto betterSeed = [&](size_t a, size_t b) { return betterHit(records[a].hit, records[b].hit); };
    for (size_t i = 0; i < records.size(); i++) {
      if (records[i].unit->seed != i) continue;
      if ((int64_t)seeds.size() < kDocs) { seeds.push_back(i); std::push_heap(seeds.begin(), seeds.end(), betterSeed); }
      else if (betterSeed(i, seeds.front())) {
        std::pop_heap(seeds.begin(), seeds.end(), betterSeed);
        seeds.back() = i;
        std::push_heap(seeds.begin(), seeds.end(), betterSeed);
      }
    }
    for (size_t i : seeds) records[i].selected = true;
    float pessimisticFloor = collector.floorScore();

    // Cached segments read their candidates in shared rounds: a stage requires
    // every bucket's reads in one ReadRound, so it waits on one round over any
    // number of segments (or one per tuning.rescoreRoundBytes). The pins are
    // the request's and are released once their rows are scored. Direct images
    // (RAM, mappings) read in place. Looked up lazily, by segment.
    struct CachedRows {
      std::optional<ReadPart> part;  // nullopt: a direct image
      uint64_t stride = 0;
      bool known = false;
      // Set when the rows either stage can select cover at least half of the
      // column's chunks: per scan window that holds some of them, the ranks
      // [first, second) from the first to the last. Both stages then read
      // whole windows, as a flat scan does, so neighbouring rows share a source
      // read. Empty: read row by row.
      std::vector<std::pair<int64_t, int64_t>> windows;
    };
    std::pmr::vector<CachedRows> cachedRows(v2dPerSeg.size(), resource);
    auto rowsOf = [&](int32_t segOrd) -> const CachedRows& {
      auto& rows = cachedRows[(size_t)segOrd];
      if (!rows.known) {
        const auto& info = *segInfos.at((size_t)segOrd);
        rows.part = VectorReader::deferredValues(reader.segments()[(size_t)segOrd].postingsReader(), info);
        rows.stride = (uint64_t)info.bytesStride();
        rows.known = true;
        if (rows.part) {
          auto inSegment = std::ranges::equal_range(records, segOrd, {}, [](const auto& r) { return r.hit.segOrd; });
          auto possible = [&](const auto& r) { return r.selected || r.upper >= pessimisticFloor; };
          uint64_t covered = 0, past = 0;  // bytes of the cache chunks the rows touch
          for (const auto& record : inSegment) {
            if (!possible(record)) continue;
            auto chunks = ReadScopeAccess::protectedRange(
                rows.part->subrange((uint64_t)record.hit.valueRank * rows.stride, rows.stride));
            if (!chunks || chunks->past <= past) continue;
            covered += chunks->past - std::max(past, chunks->first);
            past = chunks->past;
          }
          if (covered >= rows.part->whole().extent().length() / 2) {
            int64_t windowRows = std::max<int64_t>(1,
                std::min(tuning.scanWindowBytes, tuning.rescoreRoundBytes) / (int64_t)rows.stride);
            for (const auto& record : inSegment) {
              if (!possible(record)) continue;
              int64_t rank = record.hit.valueRank;
              if (rows.windows.empty() || rows.windows.back().first / windowRows != rank / windowRows) {
                rows.windows.emplace_back(rank, rank + 1);
              } else {
                rows.windows.back().second = rank + 1;
              }
            }
          }
        }
      }
      return rows;
    };
    auto rowRange = [](const CachedRows& rows, int64_t rank) {
      return rows.part->subrange((uint64_t)rank * rows.stride, rows.stride);
    };

    auto readStage = [&](bool seed, float floor) {
      std::pmr::vector<size_t> selected(resource);
      for (size_t i = 0; i < records.size(); i++) {
        auto& record = records[i];
        if (record.exact) continue;
        if (seed ? record.selected : record.upper >= std::max(floor, record.unit->exact.load(std::memory_order_relaxed))) {
          selected.push_back(i);
        }
      }
      // Other values of a unit, including values in another segment, may
      // already have established a better exact member. Members only improve,
      // so a record skipped once stays skipped.
      auto wanted = [&](const auto& record) {
        return seed || record.upper >= record.unit->exact.load(std::memory_order_relaxed);
      };
      // Scores selected[b, e), all of one segment, through `column`.
      auto scoreRun = [&](VectorReader& column, size_t b, size_t e, RowReadAhead* ahead) {
        if (column.dims() != dims) {
          throw RequestError(std::format(
            "KnnQuery: query vector dims {} do not match segment dims {}", dims, column.dims()));
        }
        VectorScorer scorer(queryPtr, dims, metric, column.encoding(), column.unitLength());
        auto rankAt = [&](int64_t i) { return records[selected[b + (size_t)i]].hit.valueRank; };
        int64_t count = (int64_t)(e - b), reads = 0;
        if (ahead) ahead->probe({rankAt(count / 4), rankAt(count / 2 + count / 4)});
        // Candidates jump between ranks, out of the hardware prefetcher's
        // reach, so each read would wait on DRAM even with its row resident.
        // The loop asks for the row RESCORE_PREFETCH_DISTANCE candidates ahead:
        // whole for small rows, its first RESCORE_PREFETCH_BYTES for large ones,
        // whose later lines the hardware prefetcher follows.
        for (size_t i = b; i < e; i++) {
          if (i + RESCORE_PREFETCH_DISTANCE < e) {
            column.prefetchRow(records[selected[i + RESCORE_PREFETCH_DISTANCE]].hit.valueRank,
                               RESCORE_PREFETCH_BYTES);
          }
          auto& record = records[selected[i]];
          if (!wanted(record)) continue;
          if (ahead) ahead->sparseAt((int64_t)(i - b), count, [&](int64_t pos) { auto rank = rankAt(pos); ahead->queueRows(rank, rank + 1); });
          float score = scorer.score(column.rowAtRank(record.hit.valueRank), record.hit.score);
          record.hit.score = score;
          record.exact = true;
          float best = record.unit->exact.load(std::memory_order_relaxed);
          while (score > best && !record.unit->exact.compare_exchange_weak(best, score, std::memory_order_relaxed)) {}
          reads++;
        }
        return reads;
      };
      // A run scores selected[b, e) of one segment; on a cached column it reads
      // through views [first, last) of its round.
      struct Run { size_t b, e, first, last; };
      std::pmr::vector<Run> runs(resource);
      std::pmr::vector<int64_t> readsByRun(resource);
      // Runs body(i) for every run (large ones as tasks), then accounts their reads.
      auto fan = [&](auto&& body) {
        readsByRun.assign(runs.size(), 0);
        std::pmr::vector<size_t> tasks(resource), local(resource);
        // EVERY publishes each run above the candidate grain; adaptive sizes
        // every run by its candidates and publishes only what its measured
        // time earns. Runs only share per-unit exact maxima, so any order
        // scores the same candidates exactly.
        for (size_t i = 0; i < runs.size(); i++) {
          if (fanout && (!fanout->publishesEvery() || (int64_t)(runs[i].e - runs[i].b) >= rescoreTaskGrainCandidates
                           || i + 1 == runs.size())) tasks.push_back(i);
          else local.push_back(i);
        }
        FanoutScope runner = fanout ? fanout->child() : FanoutScope(nullptr, FanoutPolicy::EVERY);
        size_t published = task_group_fanout(fanout ? &runner : nullptr, tasks.size(), FanoutKind::EXHAUSTIVE,
            [&](size_t i) { return FanoutSize{std::max<uint64_t>(1, runs[tasks[i]].e - runs[tasks[i]].b), 0}; },
            [&](size_t i) { return [&, run = tasks[i]]() { readsByRun[run] = body(run); }; });
        for (size_t i : local) readsByRun[i] = body(i);
        runner.join();
        if (published) parallelRescoreStagesForTests.fetch_add(1, std::memory_order_relaxed);
        for (size_t i = 0; i < runs.size(); i++) {
          int32_t segOrd = records[selected[runs[i].b]].hit.segOrd;
          auto& work = workBySeg[(size_t)segOrd];
          (seed ? work.seedReads : work.remainingReads) += readsByRun[i];
          work.scoreBytes += readsByRun[i] * (int64_t)segInfos.at((size_t)segOrd)->bytesStride();
        }
      };

      // A request that may fan out splits a segment's reads into grain-sized
      // runs, cut by position whatever the mode, so the adaptive fan-out can
      // share them; the rank order within each run keeps its read-ahead
      // sequential.
      auto splits = [&](size_t candidates) {
        return fanout ? std::max<size_t>(1, candidates / (size_t)std::max<int64_t>(1, rescoreTaskGrainCandidates)) : 1;
      };

      // One bucket per segment. A direct image's bucket reads in place.
      std::pmr::vector<std::pair<size_t, size_t>> cachedBuckets(resource);
      for (size_t b = 0; b < selected.size();) {
        int32_t segOrd = records[selected[b]].hit.segOrd;
        size_t e = b + 1;
        while (e < selected.size() && records[selected[e]].hit.segOrd == segOrd) e++;
        if (rowsOf(segOrd).part) cachedBuckets.emplace_back(b, e);
        else {
          size_t n = splits(e - b), step = (e - b) / n;
          for (size_t p = 0; p < n; p++) runs.push_back({b + p * step, p + 1 == n ? e : b + (p + 1) * step, 0, 0});
        }
        b = e;
      }
      if (!runs.empty()) {
        fan([&](size_t run) {
          auto [b, e, first, last] = runs[run];
          int32_t segOrd = records[selected[b]].hit.segOrd;
          VectorReader column(reader.segments()[(size_t)segOrd].postingsReader(), *segInfos.at((size_t)segOrd),
                              VectorReader::Values::DEFERRED);
          RowReadAhead::Gate gate;
          RowReadAhead ahead(gate, column.strColReader());
          return scoreRun(column, b, e, &ahead);
        });
        runs.clear();
      }

      // The seed stage also advises the rows the next stage most likely reads:
      // the highest upper bounds the seeds leave unread that reach the seeds'
      // floor. Their fills join the seeds' round; when they cover what the next
      // stage selects, its round finds them resident and waits on nothing.
      // Only a seed stage that reads cached rows advises, so direct images
      // skip this pass.
      std::pmr::vector<ReadRange> advice(resource);
      if (seed && !cachedBuckets.empty()) {
        std::pmr::vector<size_t> likely(resource);
        for (size_t i = 0; i < records.size(); i++) {
          const auto& record = records[i];
          if (record.exact || record.selected || record.upper < pessimisticFloor) continue;
          const auto& rows = rowsOf(record.hit.segOrd);
          if (rows.part && rows.windows.empty()) likely.push_back(i);
        }
        size_t n = std::min(likely.size(), (size_t)std::max<int64_t>(kDocs, rescoreAdviceRows));
        std::partial_sort(likely.begin(), likely.begin() + (ptrdiff_t)n, likely.end(),
                          [&](size_t a, size_t b) { return records[a].upper > records[b].upper; });
        likely.resize(n);
        std::sort(likely.begin(), likely.end());  // records are in segment and rank order
        for (size_t i : likely) advice.push_back(rowRange(rowsOf(records[i].hit.segOrd), records[i].hit.valueRank));
        // A segment read by windows is asked for whole in this round, so that
        // its rows do not arrive scattered and split the windows' reads.
        for (size_t i = 0; i < records.size(); i++) {
          int32_t segOrd = records[i].hit.segOrd;
          if (i > 0 && records[i - 1].hit.segOrd == segOrd) continue;
          const auto& rows = rowsOf(segOrd);
          for (auto [from, to] : rows.windows) {
            advice.push_back(rows.part->subrange((uint64_t)from * rows.stride, (uint64_t)(to - from) * rows.stride));
          }
        }
      }

      // Cached buckets. A piece is one read, serving the records selected[b, e):
      // a candidate's row, or its segment's scan window (see CachedRows).
      struct Piece { size_t b, e; ReadRange range; int32_t segOrd; };
      std::pmr::vector<Piece> pieces(resource);
      auto addRows = [&](std::pmr::vector<Piece>& out, size_t b, size_t e) {
        int32_t segOrd = records[selected[b]].hit.segOrd;
        const auto& rows = rowsOf(segOrd);
        for (size_t i = b; i < e; i++) {
          const auto& record = records[selected[i]];
          if (wanted(record)) out.push_back({i, i + 1, rowRange(rows, record.hit.valueRank), segOrd});
        }
      };
      for (auto [b, e] : cachedBuckets) {
        int32_t segOrd = records[selected[b]].hit.segOrd;
        const auto& rows = rowsOf(segOrd);
        if (rows.windows.empty()) {
          addRows(pieces, b, e);
          continue;
        }
        size_t window = 0, taken = SIZE_MAX;  // the window of the last piece
        for (size_t i = b; i < e; i++) {
          const auto& record = records[selected[i]];
          if (!wanted(record)) continue;
          int64_t rank = record.hit.valueRank;
          while (window + 1 < rows.windows.size() && rows.windows[window].second <= rank) window++;
          auto [from, to] = rows.windows[window];
          if (rank < from || rank >= to) {
            pieces.push_back({i, i + 1, rowRange(rows, rank), segOrd});
            taken = SIZE_MAX;
          } else if (taken == window) {
            pieces.back().e = i + 1;
          } else {
            pieces.push_back({i, i + 1,
                rows.part->subrange((uint64_t)from * rows.stride, (uint64_t)(to - from) * rows.stride), segOrd});
            taken = window;
          }
        }
      }

      // Reads pieces [at, end) in one round and scores them. Returns the
      // refusal, with nothing scored, when the request's pin limit refuses it.
      std::pmr::vector<std::pair<uint64_t, ReadView>> views(resource);
      auto readTile = [&](size_t at, size_t end) -> std::exception_ptr {
        ShortReadScope pins;
        views.clear();
        if (at < end || !advice.empty()) {
          try {
            ReadRound round(pins.scope());
            std::pmr::vector<size_t> slots(resource);
            slots.reserve(end - at);
            for (size_t i = at; i < end; i++) slots.push_back(round.require(pieces[i].range));
            for (const auto& range : advice) round.advise(range);
            advice.clear();
            round.submit();
            round.wait();
            for (size_t i = at; i < end; i++) {
              if (!round.ok(slots[i - at])) std::rethrow_exception(round.error(slots[i - at]));
              views.emplace_back(pieces[i].range.extent().offset(), round.view(slots[i - at]));
            }
            round.adopt();
          } catch (const ResourceExhaustedError& e) {
            if (e.code != "request_pin_limit_exceeded") throw;
            return std::current_exception();
          }
          rescoreRoundsForTests.fetch_add(1, std::memory_order_relaxed);
        }
        runs.clear();
        for (size_t i = at; i < end;) {
          size_t j = i + 1;
          while (j < end && pieces[j].segOrd == pieces[i].segOrd) j++;
          // Cuts fall between reads: a run takes the reads it covers.
          size_t n = splits(pieces[j - 1].e - pieces[i].b), step = (pieces[j - 1].e - pieces[i].b) / n;
          for (size_t first = i; first < j;) {
            size_t last = first + 1;
            while (last < j && (n == 1 || pieces[last - 1].e - pieces[first].b < step)) last++;
            runs.push_back({pieces[first].b, pieces[last - 1].e, first - at, last - at});
            first = last;
          }
          i = j;
        }
        fan([&](size_t run) {
          auto [b, e, first, last] = runs[run];
          int32_t segOrd = records[selected[b]].hit.segOrd;
          VectorReader column(reader.segments()[(size_t)segOrd].postingsReader(), *segInfos.at((size_t)segOrd),
                              VectorReader::Values::DEFERRED);
          column.bind(std::vector<std::pair<uint64_t, ReadView>>(views.begin() + (ptrdiff_t)first,
                                                                 views.begin() + (ptrdiff_t)last));
          return scoreRun(column, b, e, nullptr);
        });
        return {};
      };

      uint64_t cap = (uint64_t)std::max<int64_t>(tuning.rescoreRoundBytes, 0);
      if (auto* request = currentReadScope()) cap = std::min(cap, ReadScopeAccess(*request).pinCeiling());
      size_t tileLimit = SIZE_MAX;  // pieces per tile, once one was refused
      for (size_t at = 0; at < pieces.size() || !advice.empty();) {
        ReadScopeAccess::PinAdmission admission(cap, resource);
        size_t end = at;
        while (end < pieces.size() && end - at < tileLimit) {
          if (!admission.add(pieces[end].range)) {
            if (end == at) end++;  // one read is taken whatever its size
            break;
          }
          end++;
        }
        auto refusal = readTile(at, end);
        if (!refusal) {
          at = end;
        } else if (end - at > 1) {
          tileLimit = (end - at) / 2;
        } else if (end > at && pieces[at].range.extent().length() > rowsOf(pieces[at].segOrd).stride) {
          // A window that does not fit: read its rows one by one.
          std::pmr::vector<Piece> rowPieces(resource);
          addRows(rowPieces, pieces[at].b, pieces[at].e);
          auto next = pieces.erase(pieces.begin() + (ptrdiff_t)at);
          pieces.insert(next, rowPieces.begin(), rowPieces.end());
        } else {
          std::rethrow_exception(refusal);
        }
      }
    };
    readStage(true, KnnIntervalCollector<Groups>::NO_FLOOR);
    std::pmr::vector<float> exactWitnesses(resource);
    for (size_t i = 0; i < records.size(); i++) {
      if (records[i].unit->seed != i) continue;
      float score = records[i].unit->exact.load(std::memory_order_relaxed);
      if (score == KnnIntervalCollector<Groups>::NO_FLOOR) continue;
      if ((int64_t)exactWitnesses.size() < kDocs) {
        exactWitnesses.push_back(score);
        std::push_heap(exactWitnesses.begin(), exactWitnesses.end(), std::greater<float>{});
      } else if (score > exactWitnesses.front()) {
        std::pop_heap(exactWitnesses.begin(), exactWitnesses.end(), std::greater<float>{});
        exactWitnesses.back() = score;
        std::push_heap(exactWitnesses.begin(), exactWitnesses.end(), std::greater<float>{});
      }
    }
    float exactFloor = (int64_t)exactWitnesses.size() == kDocs ? exactWitnesses.front() : KnnIntervalCollector<Groups>::NO_FLOOR;
    readStage(false, std::max(pessimisticFloor, exactFloor));

    std::pmr::vector<int32_t> unitRows(collector.memoryResource());
    if constexpr (Owned) {
      unitRows.resize(records.size());
      auto guard = MemPool::threadLocalPoolGuard();
      std::vector<UnitCursor<Owned>> cursors;
      cursors.reserve(v2dPerSeg.size());
      for (const auto& binding : v2dPerSeg) cursors.emplace_back(binding, guard.pool());
      for (size_t i = 0; i < records.size(); i++)
        unitRows[i] = cursors[(size_t)records[i].hit.segOrd].resolve(records[i].hit.valueRank);
    }
    auto docHit = [&](size_t i) {
      const auto& hit = records[i].hit;
      int32_t row;
      if constexpr (Owned) row = unitRows[i];
      else row = v2dPerSeg[(size_t)hit.segOrd].resolve(hit.valueRank);
      return DocHit{hit.segOrd, row, hit.score};
    };
    for (auto& record : records) record.unit->seed = KnnIntervalCollector<Groups>::NO_SLOT;
    for (size_t i = 0; i < records.size(); i++) if (records[i].exact) {
      size_t& best = records[i].unit->seed;
      if (best == KnnIntervalCollector<Groups>::NO_SLOT || betterDoc(docHit(i), docHit(best))) best = i;
    }
    docHits.clear();
    for (size_t i = 0; i < records.size(); i++) {
      if (records[i].unit->seed == i) offerBounded(docHits, docHit(i), kDocs, betterDoc);
    }
    std::sort(docHits.begin(), docHits.end(), betterDoc);
  }

  static float finiteScore(float score) {
    return VectorScorer::finiteScore(score);
  }

 private:
  static void sortCandidatesByScore(std::vector<VectorEngineHit>& candidates) {
    std::stable_sort(candidates.begin(), candidates.end(),
        [](const VectorEngineHit& a, const VectorEngineHit& b) {
          return a.score > b.score;
        });
  }

  template <bool Owned>
  static void collapseCandidates(const std::vector<VectorEngineHit>& candidates,
                                 std::span<const Binding<Owned>> v2dPerSeg,
                                 int64_t kDocs,
                                 std::vector<DocHit>& docHits,
                                 boost::unordered_flat_set<uint64_t>& seenDocs) {
    docHits.clear();
    seenDocs.clear();
    for (const auto& hit : candidates) {
      int32_t docId = v2dPerSeg[(size_t)hit.segOrd].resolveUnit(hit.valueRank);
      uint64_t key = packSegDoc(hit.segOrd, docId);
      if (seenDocs.insert(key).second) {
        docHits.push_back({hit.segOrd, docId, hit.score});
        if ((int64_t)docHits.size() == kDocs) break;
      }
    }
  }

  static std::pair<float, float> scoreInterval(float distance, double error, int32_t metric) {
    float lo = std::nextafter((float)((double)distance - error), -INFINITY);
    float hi = std::nextafter((float)((double)distance + error), INFINITY);
    bool l2 = metric == (int32_t)api::VectorMetric::L2;
    if (l2) {
      lo = std::max(0.0f, lo);
      hi = std::max(0.0f, hi);
      std::swap(lo, hi);
    }
    float upper = std::nextafter(scoreFromDist(hi, metric), INFINITY);
    return {std::nextafter(scoreFromDist(lo, metric), -INFINITY), l2 ? std::min(1.0f, upper) : upper};
  }

  // Invert a score floor outward, admitting equal scores and outward-rounded
  // interval endpoints. Only floor changes pay for these rounding operations.
  static float distanceThreshold(float floor, int32_t metric) {
    float score = std::nextafter(std::nextafter(floor, -INFINITY), -INFINITY);
    if (metric != (int32_t)api::VectorMetric::L2) return std::nextafter(score, -INFINITY);
    if (!(score > 0)) return std::numeric_limits<float>::infinity();
    // Inverting the rounded denominator needs its own outward step.
    float denominator = std::nextafter((float)(1.0 / (double)score), INFINITY);
    float distance = score >= 1.0f ? 1.0f - score : (float)((double)denominator - 1.0);
    return std::nextafter(std::nextafter(distance, INFINITY), INFINITY);
  }

  // Convert FAISS's per-metric distance to an internal "higher is better" score.
  //   L2:    squared distance d >= 0 maps to 1/(1+d); d < 0 maps to 1-d.
  //   IP:    FAISS returns dot product - already higher-is-better.
  //   COSINE: stored as IP over normalized vectors (write path or builder),
  //           query is normalized at search time - same as IP.
  // NaN distances map to the worst score (see finiteScore).
  static float scoreFromDist(float dist, int32_t metric) {
    switch (metric) {
      case (int32_t)luxir::api::VectorMetric::L2:
        // Preserve ordering among negative RaBitQ estimates. Scores above
        // 1 are internal only: terminal rescore restores exact L2 scores.
        return finiteScore(dist >= 0.0f ? 1.0f / (1.0f + dist) : 1.0f - dist);
      case (int32_t)luxir::api::VectorMetric::IP:
      case (int32_t)luxir::api::VectorMetric::COSINE:
      default:
        return finiteScore(dist);
    }
  }

  static uint64_t packSegDoc(int32_t segOrd, int32_t docId) {
    return ((uint64_t)(uint32_t)segOrd << 32) | (uint32_t)docId;
  }

  static int64_t ceilDivClamped(int64_t num, int64_t den, int64_t cap) {
    if (den <= 0) return cap;
    if (num <= 0) return 0;
    int64_t q = num / den;
    if (num % den != 0) q++;
    return std::min(q, cap);
  }

  static int64_t mulClamped(int64_t a, int64_t b, int64_t cap) {
    if (a <= 0 || b <= 0) return 0;
    if (a > cap / b) return cap;
    return std::min(a * b, cap);
  }

  static int64_t projectedKReq(int64_t kReq, int64_t kDocs, int64_t docsSeen, int64_t cap) {
    int64_t denom = std::max((int64_t)1, docsSeen);
    // Heuristic projection: kReq * (target docs / observed docs) plus slack.
    double want = std::ceil((double)kReq * (double)kDocs / (double)denom * 1.3);
    if (want >= (double)cap) return cap;
    return (int64_t)want;
  }

};

} // namespace luxir
