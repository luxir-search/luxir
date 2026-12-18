// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <string_view>
#include <vector>
#include "RaBitQScorer.h"
#include "VectorEngine.h"
#include "luxir/codec/VectorCodec.h"

namespace luxir {

// Pure metadata planner. Costs are exact-score-dimension equivalents, not
// predicted microseconds. Features have the same units as actualWork below.
struct KnnPlanner {
  enum class Routing { AUTO, FORCE_IVF, FORCE_EXACT };
  enum class Codec { FLAT, PQ, RABITQ };
  enum class Selector { AUTO, RESOLVE, FOLD }; // Round one only; deepen always folds.
  enum Unit { EXACT_DIM, TERMINAL_DIM, TERMINAL_READ, DOMAIN_DOC, RANK_VISIT, FLAT_PROBE, SPARSE_MAP, MULTI_MAP,
              ENTRY_NONE, ENTRY_BITMAP, ENTRY_PQ, ENTRY_MISPREDICT, RESOLVE_IDENTITY, RESOLVE_SELECT, RESOLVE_MONO,
              BIT_PROBE, ARRAY_STEP, PQ_SUBCODE, PQ_BIT, ONE_BIT_DIM, EXTRA_BIT_DIM,
              PQ_LIST_SETUP, PQ_TABLE_DIM, RABITQ_LIST_DIM, COARSE_DIM, ROUND, IVF_REQUEST, FOLD_DOC, FOLD_WORD,
              SCORER_DIM, SCORER_LIST_DIM, ONE_BIT_CODE, EXTRA_BIT_CODE, SCORER_CODE,
              SCORER_BLOCK_ROW, SCORER_BLOCK_DIM, NUM_UNITS };
  static constexpr std::array<std::string_view, NUM_UNITS> unitNames{
    "exact_dims", "terminal_dims", "terminal_reads", "domain_docs", "rank_visits", "flat_probes", "sparse_maps", "multi_maps",
    "entry_none", "entry_bitmap", "entry_pq", "entry_mispredict", "resolve_identity", "resolve_select", "resolve_mono",
    "bit_probes", "array_steps", "pq_subcodes", "pq_bits", "one_bit_dims", "extra_bit_dims",
    "pq_list_setups", "pq_table_dims", "rabitq_list_dims", "coarse_dims", "ivf_slot_rounds", "ivf_request", "fold_docs", "fold_words",
    "scorer_dims", "scorer_list_dims", "one_bit_codes", "extra_bit_codes", "scorer_codes",
    "scorer_block_rows", "scorer_block_dims"};
  using Work = std::array<double, NUM_UNITS>;
  struct Costs {
    // Forced-arm fit on munin at 3.3 GHz with FAISS 1.16.0 and AVX-512: SIFT 1M
    // (128-d L2) and miracl 1M (768-d cosine), 4 and 16 segments, 8 selectivities
    // x 4 correlations, forced IVF for PQ, RaBitQ-2, and RaBitQ-1 under both
    // kernels. Predicted/actual on 2432 IVF rows: p10/median/p90/max =
    // 0.92/1.00/1.07/1.28, and no codec or corpus group is outside 0.85-1.32.
    // The exact arm is the earlier fit: 256 exact rows, p10/median/p90 =
    // 0.78/0.95/1.18. Fitted ns divided by NS_PER_DIM; keep unidentified seeds
    // for rank visits, flat probes, sparse/multi maps, resolve/bit/array probes,
    // fold words and entry-none. PQ_LIST_SETUP counts precomputed L2 lists x subquantizers.
    // PQ_TABLE_DIM is seeded at EXACT_DIM cost, not fitted.
    // Open: IVF_REQUEST's shared 144 us remains unexplained by profiles.
    // ONE_BIT_* and RABITQ_LIST_DIM price FAISS's distance computer, which
    // extended codes keep. SCORER_* price RaBitQScorer on 1-bit codes. A scored
    // code costs a constant plus its dimensions: popcounts are cheap beside
    // reaching the code, so per-dimension units alone overprice wide vectors.
    // ENTRY_PQ and PQ's selectivity correction retain the coupled fit for
    // FAISS's former per-code selector. Refit both against the block scan.
    // SCORER_BLOCK_* price the block kernel per row of each block it scores,
    // selected or not; SCORER_CODE and SCORER_DIM then price only the rows the
    // row kernel scores. Seeded, not fitted: the row kernel's per-code
    // overhead outside the kernel (about 4 ns), and the block kernel's
    // per-dimension cost streaming 128-1536-d codes from DRAM (0.77-9.8 ns
    // per row on AVX2, 2-4.7x below the row kernel).
    static constexpr double NS_PER_DIM = 0.135;
    Work units{1, 0.338 / NS_PER_DIM, 195 / NS_PER_DIM, 21.6 / NS_PER_DIM, 1, 4, 16, 24,
               1, 0.889 / NS_PER_DIM, 3.02 / NS_PER_DIM, 23.1 / NS_PER_DIM, 0, 16, 24,
               9.0 / NS_PER_DIM, 1.65 / NS_PER_DIM, 0.392 / NS_PER_DIM, 0,
               0.0125 / NS_PER_DIM, 0.170 / NS_PER_DIM, 25.5 / NS_PER_DIM, 1, 0.473 / NS_PER_DIM,
               0.0377 / NS_PER_DIM, 1690 / NS_PER_DIM, 144300 / NS_PER_DIM,
               5.49 / NS_PER_DIM, 0.5 / NS_PER_DIM,
               0.00868 / NS_PER_DIM, 0.340 / NS_PER_DIM,
               7.50 / NS_PER_DIM, 17.7 / NS_PER_DIM, 7.50 / NS_PER_DIM,
               4.0 / NS_PER_DIM, 0.0062 / NS_PER_DIM};
    double requestCost = 18400 / NS_PER_DIM; // Common to both arms, once per query.
    // EXACT_DIM and TERMINAL_DIM per stored encoding, relative to f32, indexed
    // [cosine on a non-f32 column][VectorEncoding] (f32, f16, bf16, sq8, bit).
    // Cosine over a non-f32 column pays a second pass over the row for the
    // stored norm. The float columns use BM_VectorEncodingExact's exact-scan
    // time per query relative to f32 (warm cache, one thread, x86 with AVX-512).
    // Row 0 averages L2 and IP, and row 1 uses cosine. The 50k 768-dimensional
    // vectors fit in memory. f32 cosine over a raw column (normalize_on_write
    // false) also pays a norm pass but stays at 1, as before encodings were priced.
    // bit (hamming, never cosine) was measured the same way: 768-bit rows at
    // 445 us per query against f32 L2 and IP at 4.18 ms.
    static constexpr double BIT_DIM_COST = 0.106;
    static constexpr std::array<std::array<double, 5>, 2> ENCODING_DIM_COST{{
        {1, 0.457, 0.459, 0.528, BIT_DIM_COST},
        {1, 0.722, 0.712, 0.668, BIT_DIM_COST}}};
    static_assert(!vcodec::valid((int32_t)ENCODING_DIM_COST.front().size()),
                  "KnnPlanner needs a cost for every vector encoding");
    // Fraction of one-bit RaBitQ candidates that pass the gate to the
    // extra-bit pass, for an independent filter at the selectivities where
    // IVF is chosen: 0.04-0.06 at 128-d (SIFT) and ~0.011 at 768-d (miracl),
    // i.e. about 0.046 * (128 / dims)^0.8. The runtime completion guard
    // uses the observed survival once a segment has scanned.
    double extraBitSurvival128 = 0.046;
    double extraBitSurvival(int32_t dims) const {
      return std::min(1.0, extraBitSurvival128 * std::pow(128.0 / std::max(1, dims), 0.8));
    }
    // Interval terminal reads per new-list selector pass, for an independent
    // filter as everywhere else in planning: 0.03-0.04 at 128-d (SIFT) and
    // 0.003-0.004 at 768-d (miracl) at 1-30% selectivity, i.e. about
    // 0.035 * (128 / dims)^1.3. Anti-correlated filters read far more (up to
    // 0.8); completion bounds that IVF-side error at runtime.
    double intervalRead128 = 0.035;
    double intervalReadFraction(int32_t dims) const {
      return std::min(1.0, intervalRead128 * std::pow(128.0 / std::max(1, dims), 1.3));
    }
    double price(const Work& work) const {
      return std::inner_product(work.begin(), work.end(), units.begin(), 0.0);
    }
  };
  struct Segment {
    int64_t vectors = 0, liveVectors = 0, docsWithField = 0;
    int64_t eligibleDocs = 0, eligibleVectors = 0, domainSize = 0, maxDoc = 0;
    int64_t unitsWithValue = -1, eligibleUnits = -1;
    int64_t ownerVisits = -1; // Owned exact scans iterate owners, including empty families.
    int32_t dims = 0, nlist = 0, pqM = 0, pqBits = 0, rabitqBits = 0, rabitqQueryBits = 4;
    Codec codec = Codec::FLAT;
    VectorEncoding encoding = VectorEncoding::F32;  // of the column exact and terminal scores read
    bool l2 = false, cosine = false, domain = false, arrayDomain = false, unfiltered = true, deletes = false;
    bool sparse = false, multi = false, bounded = false;
    bool vectorsEstimated = false, pqPerListTable = false, forceFaissRaBitQ = false;
    bool rabitqBlocks = false;  // The overlay has its 1-bit lists in RaBitQBlockLayout.

    int64_t physicalUnits() const { return unitsWithValue < 0 ? docsWithField : unitsWithValue; }
    int64_t selectedUnits() const { return eligibleUnits < 0 ? eligibleDocs : eligibleUnits; }
  };
  struct Request {
    // liveVectors counts every live vector of the field; it alone sets the
    // reference index, so effort is merge-stable.
    int64_t k = 0, boundedTarget = 0, liveVectors = 1;
    int32_t nprobe = 0, referenceCap = DEFAULT_REFERENCE_CAP;
    double minScanFraction = 0, dimFactor = 1, alpha = 0.25, flatDensity = 0.6;
    double examinedExponent = DEFAULT_EXAMINED_EXPONENT, examinedKGrowth = DEFAULT_EXAMINED_K_GROWTH;
    Selector selector = Selector::AUTO;
  };
  struct Price {
    Work exact{}, linear{}, fixed{};
    double exactCost = 0, a = 0, b = 0;
    // Selector correction to the bitmap-priced linear arm. The threshold
    // partitions folded first rounds from resolve-first, fold-on-deepen.
    double resolveExtra = 0, foldCost = 0, foldThreshold = -1, deepenCopy = 0;
    double intervalReadFraction = 0;
  };
  struct Totals {
    double exact = 0, a = 0, b = 0;
    double boundedDims = 0, intervalDims = 0, boundedDimLimit = 0;
    double boundedReads = 0, intervalReads = 0, boundedReadLimit = 0;
    int64_t live = 0, eligibleVectors = 0, eligibleDocs = 0, exactDocs = 0;
    int64_t boundedDocs = 0, boundedLive = 0, ivf = 0, intervalVectors = 0;
  };
  struct Result {
    std::vector<char> ivf;
    std::vector<Price> prices;
    double cost = 0, allIvfCost = 0, allExactCost = 0, coverage = 0, allIvfCoverage = 0;
  };

  // Exact and terminal scoring dimensions of one vector, in f32 equivalents.
  static double scoreDims(const Segment& s) {
    bool normPass = s.cosine && s.encoding != VectorEncoding::F32;
    return s.dims * Costs::ENCODING_DIM_COST[normPass][(size_t)s.encoding];
  }
  static bool walkDomain(bool domain, bool sparse, bool multi, int64_t card,
                         int64_t docsWithField, double threshold) {
    return domain && threshold >= 0 && (sparse || multi
        || (double)card / std::max((int64_t)1, docsWithField) <= threshold);
  }
  // Default effort keeps the fraction rule of a reference index while that
  // index would have at most referenceCap lists (the builder's nlist cap).
  // Above it the fraction rule would scan a constant share of the collection,
  // so default effort becomes an examined-code target instead: the rule's
  // count at the cap, growing as (N / cap^2)^examinedExponent and with k.
  static constexpr int32_t DEFAULT_REFERENCE_CAP = 4096;
  // 0.75 continues the rule below the cap (dimFactor * N^0.75 codes): on Deep
  // 100M, recall followed the examined count, and slower growth lost recall.
  // The k growth is fitted there: recall@100 reaches recall@10's level at
  // about 1.36x the codes.
  static constexpr double DEFAULT_EXAMINED_EXPONENT = 0.75;
  static constexpr double DEFAULT_EXAMINED_K_GROWTH = 0.11;
  static constexpr int64_t EXAMINED_REFERENCE_K = 10;
  static double referenceBreadth(const Request& request) {
    // sqrt(N) lists with no cap: explicit nprobe of it is about nprobe * sqrt(N)
    // examined codes at any N. Equal to defaultIvfNList below the cap.
    return std::max(1.0, std::floor(std::sqrt((double)std::max((int64_t)1, request.liveVectors))));
  }
  static bool examinedEffort(const Request& request) {
    return request.nprobe == 0 && referenceBreadth(request) > (double)std::max(1, request.referenceCap);
  }
  static double defaultExamined(const Request& request) {
    double cap = (double)std::max(1, request.referenceCap);
    double atCap = request.dimFactor * cap * std::sqrt(cap);
    double live = (double)std::max((int64_t)1, request.liveVectors);
    double scale = std::pow(std::max(1.0, live / (cap * cap)), request.examinedExponent);
    double kDoublings = std::max(0.0, std::log2((double)request.k / EXAMINED_REFERENCE_K));
    return atCap * scale * (1 + request.examinedKGrowth * kDoublings);
  }
  static double initialScanFraction(const Request& request, double selectivity) {
    // Effort is a scan fraction of a hypothetical single IVF index over all
    // live vectors: nprobe of its sqrt(N) lists, or by default sqrt of its
    // lists (times the dimension factor), with the list count capped at
    // referenceCap. Depending only on the total live count makes it
    // MERGE-STABLE: a raw per-segment list count would scan ~sqrt(2)x more
    // before a merge than after. A per-segment sum of defaults was rejected
    // for the same reason (sum_s sqrt(N_s) / sqrt(N) = sqrt(numSegments) >= 1).
    // Above the cap the fraction rule is only a ceiling on the examined target.
    double reference = referenceBreadth(request);
    double fraction = request.nprobe > 0 ? (double)request.nprobe / reference
        : request.dimFactor / std::sqrt(std::min(reference, (double)std::max(1, request.referenceCap)));
    if (examinedEffort(request))
      fraction = std::min(fraction, defaultExamined(request) / (double)std::max((int64_t)1, request.liveVectors));
    if (request.nprobe == 0 && selectivity < 1)
      fraction *= std::pow(std::max(selectivity, std::numeric_limits<double>::min()), -request.alpha);
    return std::clamp(std::max(fraction, request.minScanFraction), 0.0, 1.0);
  }
  // Coverage a query must reach before it may stop. Under examined effort the
  // initial fraction is only where the scan starts; the examined target and
  // the other obligations decide when it stops.
  static double coverageFloor(const Request& request, double selectivity) {
    return examinedEffort(request) ? std::clamp(request.minScanFraction, 0.0, 1.0)
                                   : initialScanFraction(request, selectivity);
  }
  static double arraySteps(int64_t card) { return (double)std::bit_width((uint64_t)std::max((int64_t)1, card)); }
  static bool usesScorer(int32_t codeBits, int32_t queryBits, bool forceFaiss) {
    return codeBits <= 1 && queryBits > 0 && !forceFaiss;
  }
  static bool usesScorer(const Segment& s) {
    return s.codec == Codec::RABITQ && usesScorer(s.rabitqBits, s.rabitqQueryBits, s.forceFaissRaBitQ);
  }
  static bool usesBlocks(const Segment& s) {
    return usesScorer(s) && s.rabitqBlocks && RaBitQScorer::blockKernel(s.rabitqQueryBits);
  }
  // Expected block kernel work per scanned row when each row is selected
  // independently with probability `rate`: the rows of blocks with at least
  // RaBitQScorer::blockMinRows selected rows, and the selected rows among them.
  struct BlockShare { double rows = 0, scores = 0; };
  static BlockShare blockShare(int32_t dims, double rate) {
    constexpr int ROWS = (int)RaBitQBlockLayout::ROWS;
    if (rate >= 1) return {1, 1};
    if (!(rate > 0)) return {};
    static const std::array<double, ROWS + 1> logChoose = [] {
      std::array<double, ROWS + 1> c{};
      for (int k = 0; k <= ROWS; k++) c[k] = std::lgamma(ROWS + 1.0) - std::lgamma(k + 1.0) - std::lgamma(ROWS - k + 1.0);
      return c;
    }();
    double logRate = std::log(rate), logRest = std::log1p(-rate);
    BlockShare share;
    for (int k = (int)RaBitQScorer::blockMinRows(dims); k <= ROWS; k++) {
      double p = std::exp(logChoose[k] + k * logRate + (ROWS - k) * logRest);
      share.rows += p;
      share.scores += p * k / ROWS;
    }
    return share;
  }
  static bool canIvf(const Segment& s) {
    return s.codec != Codec::FLAT && s.liveVectors > 0 && s.eligibleDocs > 0;
  }
  static double predictedChecks(const Segment& s, double fraction) { return fraction * s.vectors; }
  // The usesScorer RaBitQ path tests the selector without a branch. Its
  // fallback distance computer still branches. PQ uses p(1-p) as a legacy
  // selectivity correction from the coupled ENTRY_PQ fit. Restoring only
  // this term on the far 10% filter cut 5 rounds to 4: 3766 -> 3378 us
  // without deletes, 4148 -> 3582 us with 1%. Independent 10% stayed ~252 us
  // (BM_VectorKnnFiltered, PQ 500k x 128, munin, 2026-11-28).
  static double mispredicts(const Segment& s, double examined, double passes) {
    if (usesScorer(s) || examined <= 0) return 0;
    double p = std::clamp(passes / examined, 0.0, 1.0);
    return examined * p * (1 - p);
  }
  static bool borrowDomain(const Segment& s) {
    return !s.unfiltered && !s.sparse && !s.multi && !s.arrayDomain;
  }
  static bool foldComplement(const Segment& s) {
    return !s.arrayDomain && s.domainSize > s.maxDoc - s.domainSize;
  }
  static Work foldWork(const Segment& s) {
    Work w{};
    if (borrowDomain(s)) return w;
    double docs = (double)(foldComplement(s) ? s.maxDoc - s.domainSize : s.domainSize);
    w[FOLD_DOC] = docs; w[FOLD_WORD] = (double)((s.vectors + 63) / 64);
    if (s.sparse) w[SPARSE_MAP] = docs;
    if (s.multi) w[MULTI_MAP] = (double)(foldComplement(s) ? s.docsWithField - s.eligibleDocs : s.eligibleDocs);
    return w;
  }
  static double resolveCost(const Segment& s, const Costs& costs) {
    return costs.units[s.multi ? RESOLVE_MONO : s.sparse ? RESOLVE_SELECT : RESOLVE_IDENTITY]
        + (s.arrayDomain ? arraySteps(s.domainSize) * costs.units[ARRAY_STEP] : costs.units[BIT_PROBE]);
  }
  static double foldThreshold(const Segment& s, Selector selector, const Costs& costs) {
    if (selector == Selector::FOLD || (selector == Selector::AUTO && (borrowDomain(s) || s.vectorsEstimated))) return -1;
    double extra = predictedChecks(s, 1) * (resolveCost(s, costs) - costs.units[ENTRY_BITMAP]);
    return selector == Selector::RESOLVE || extra <= 0 ? INFINITY : costs.price(foldWork(s)) / extra;
  }
  static bool foldFirst(const Segment& s, double fraction, Selector selector, const Costs& costs) {
    return fraction > foldThreshold(s, selector, costs);
  }
  static double selectorCost(const Price& p, double initial, bool deepen) {
    double cost = initial > p.foldThreshold ? p.foldCost : initial * p.resolveExtra + (deepen ? p.foldCost : 0);
    return cost + (deepen ? p.deepenCopy : 0);
  }
  static Price price(const Segment& s, const Request& request, const Costs& costs) {
    Price p;
    if (s.eligibleDocs <= 0 || s.liveVectors <= 0) return p;
    p.exact[EXACT_DIM] = (double)s.eligibleVectors * scoreDims(s);
    if (s.ownerVisits >= 0) {
      p.exact[DOMAIN_DOC] = (double)s.ownerVisits;
    } else {
      bool walk = walkDomain(s.domain, s.sparse, s.multi, s.domainSize, s.docsWithField, request.flatDensity);
      p.exact[DOMAIN_DOC] = walk ? (double)s.domainSize : 0;
      p.exact[RANK_VISIT] = walk ? 0 : (double)s.vectors;
      p.exact[FLAT_PROBE] = !walk && s.domain ? (double)s.docsWithField : 0;
      p.exact[SPARSE_MAP] = s.sparse && (walk || !s.multi) ? (double)(walk ? s.domainSize : s.vectors) : 0;
      p.exact[MULTI_MAP] = s.multi ? (double)(walk ? s.eligibleDocs : s.vectors) : 0;
    }
    p.exactCost = costs.price(p.exact);
    if (!canIvf(s)) return p;
    if (s.unfiltered) p.linear[s.deletes ? ENTRY_BITMAP : ENTRY_NONE] = (double)s.vectors;
    else {
      p.linear[ENTRY_BITMAP] = (double)s.vectors;
      p.resolveExtra = predictedChecks(s, 1) * (resolveCost(s, costs) - costs.units[ENTRY_BITMAP]);
      p.foldCost = costs.price(foldWork(s));
      p.foldThreshold = foldThreshold(s, request.selector, costs);
    }
    // Ranks without an owned fold (borrowed domains, unfiltered live ranks)
    // are copied or filled when bounded pooling first clears one.
    if (s.bounded && (s.unfiltered || borrowDomain(s))) p.deepenCopy = ((s.vectors + 63) / 64) * costs.units[FOLD_WORD];
    // Both resolve and folded selectors pay these terms. They cancel in
    // the round-one selector crossover; allocator liveness probes do not.
    if (s.codec == Codec::PQ && (!s.unfiltered || s.deletes)) p.linear[ENTRY_PQ] = (double)s.vectors;
    p.linear[ENTRY_MISPREDICT] = mispredicts(s, (double)s.vectors, (double)s.eligibleVectors);
    if (s.deletes) {
      // Allocation probes physical ids for liveness too. Allow one extra
      // head list for nextFraction's lookahead at the round boundary.
      p.linear[ENTRY_BITMAP] += (double)s.vectors;
      p.fixed[ENTRY_BITMAP] = (double)s.vectors / std::max(1, s.nlist);
    }
    if (s.codec == Codec::PQ) {
      p.linear[PQ_SUBCODE] = (double)s.eligibleVectors * s.pqM;
      p.linear[PQ_BIT] = p.linear[PQ_SUBCODE] * s.pqBits;
    } else {
      double rowScores = (double)s.eligibleVectors;
      if (usesBlocks(s)) {
        auto share = blockShare(s.dims, (double)s.eligibleVectors / std::max((int64_t)1, s.vectors));
        rowScores = std::max(0.0, rowScores - share.scores * (double)s.vectors);
        p.linear[SCORER_BLOCK_ROW] = share.rows * (double)s.vectors;
        p.linear[SCORER_BLOCK_DIM] = p.linear[SCORER_BLOCK_ROW] * s.dims;
      }
      p.linear[usesScorer(s) ? SCORER_CODE : ONE_BIT_CODE] = rowScores;
      p.linear[usesScorer(s) ? SCORER_DIM : ONE_BIT_DIM] = rowScores * s.dims;
      if (s.rabitqBits > 1) {
        p.linear[EXTRA_BIT_CODE] = (double)s.eligibleVectors * costs.extraBitSurvival(s.dims);
        p.linear[EXTRA_BIT_DIM] = p.linear[EXTRA_BIT_CODE] * (s.rabitqBits - 1) * s.dims;
      }
    }
    if (s.codec == Codec::PQ) {
      p.linear[PQ_LIST_SETUP] = s.l2 && !s.pqPerListTable ? (double)s.nlist * s.pqM : 0;
      p.linear[PQ_TABLE_DIM] = s.pqPerListTable ? (double)s.nlist * (1 << s.pqBits) * s.dims : 0;
    } else p.linear[usesScorer(s) ? SCORER_LIST_DIM : RABITQ_LIST_DIM] = (double)s.nlist * s.dims;
    p.fixed[COARSE_DIM] = (double)s.nlist * s.dims;
    p.a = costs.price(p.linear);
    p.b = costs.price(p.fixed);
    p.intervalReadFraction = costs.intervalReadFraction(s.dims);
    return p;
  }
  static void addIvf(Totals& t, const Segment& s, const Price& p, int sign) {
    t.exact -= sign * p.exactCost; t.a += sign * p.a; t.b += sign * p.b;
    t.live += sign * s.liveVectors;
    t.eligibleVectors += sign * s.eligibleVectors;
    t.eligibleDocs += sign * s.selectedUnits();
    t.exactDocs -= sign * s.selectedUnits();
    t.ivf += sign;
    if (s.bounded) {
      t.boundedDocs += sign * s.selectedUnits(); t.boundedLive += sign * s.liveVectors;
      t.boundedDims += sign * (double)s.eligibleVectors * scoreDims(s);
      t.boundedReads += sign * (double)s.eligibleVectors;
    } else {
      // Apply the shared k floor after summing interval slots.
      t.intervalVectors += sign * s.eligibleVectors;
      t.intervalDims += sign * (double)s.eligibleVectors * scoreDims(s) * p.intervalReadFraction;
      t.intervalReads += sign * (double)s.eligibleVectors * p.intervalReadFraction;
    }
  }
  struct Effort {
    double initial = 0, coverage = 0, rounds = 0;
  };
  static Effort effort(const Totals& t, const Request& request) {
    if (!t.ivf) return {};
    double p0 = initialScanFraction(request, (double)t.eligibleVectors / std::max((int64_t)1, t.live));
    double p = p0;
    if (request.nprobe == 0) {
      double fill = t.boundedDocs > 0
          ? (double)std::min({request.boundedTarget, t.boundedDocs, t.boundedLive}) / t.boundedDocs : 0;
      double units = (double)std::max((int64_t)0, request.k - t.exactDocs) / std::max((int64_t)1, t.eligibleDocs);
      p = std::min(1.0, std::max({p, fill, units}));
    }
    double rounds = p <= p0 ? 1 : 1 + std::ceil(std::log2(p / std::max(p0, std::numeric_limits<double>::min())));
    return {p0, p, rounds};
  }
  static double coverage(const Totals& t, const Request& request) { return effort(t, request).coverage; }
  static double rounds(const Totals& t, const Request& request) { return effort(t, request).rounds; }
  static double intervalTerminalReads(const Totals& t, double coverage, int64_t k) {
    return std::max(coverage * t.intervalReads, std::min((double)k, coverage * t.intervalVectors));
  }
  static double terminalDims(const Totals& t, double coverage, int64_t k) {
    double dims = t.intervalReads > 0 ? intervalTerminalReads(t, coverage, k) * t.intervalDims / t.intervalReads : 0;
    return std::min(t.boundedDims, t.boundedDimLimit) + dims;
  }
  static double terminalReads(const Totals& t, double coverage, int64_t k) {
    return std::min(t.boundedReads, t.boundedReadLimit) + intervalTerminalReads(t, coverage, k);
  }
  static double terminalCost(double reads, double dims, const Costs& costs) {
    return reads * costs.units[TERMINAL_READ] + dims * costs.units[TERMINAL_DIM];
  }
  static double totalCost(const Totals& t, const Request& request, const Costs& costs, double selector) {
    auto e = effort(t, request);
    return costs.requestCost + t.exact + e.coverage * t.a + t.b + selector
        + t.ivf * e.rounds * costs.units[ROUND] + (t.ivf ? costs.units[IVF_REQUEST] : 0)
        + terminalCost(terminalReads(t, e.coverage, request.k), terminalDims(t, e.coverage, request.k), costs);
  }
  static Totals exactTotals(std::span<const Segment> segments, std::span<const Price> prices,
                            const Request& request) {
    Totals t;
    double vectorDims = 0, vectors = 0;
    int64_t docs = 0;
    for (size_t i = 0; i < segments.size(); i++) {
      const auto& s = segments[i];
      t.exact += prices[i].exactCost; t.exactDocs += s.selectedUnits();
      if (canIvf(s) && s.bounded) {
        vectorDims += (double)s.vectors * scoreDims(s); vectors += (double)s.vectors; docs += s.physicalUnits();
      }
    }
    // One shared bounded pool. Freeze physical average reads/dimensions per
    // document before mode choice; do not multiply the pool by slot count.
    // Eligible counts cap the allowances when fewer vectors can be read.
    // Selection can favor higher-multiplicity docs, so this is an estimate.
    t.boundedDimLimit = request.boundedTarget * vectorDims / std::max((int64_t)1, docs);
    t.boundedReadLimit = request.boundedTarget * vectors / std::max((int64_t)1, docs);
    return t;
  }
  // Routing changes P0, hence which selectors fold in round one. A Fenwick
  // tree keeps exact sums on each side of the crossover in O(log S) per
  // substitution, without walking all selected segments for every trial.
  class SelectorSums {
    struct Sum { double fold = 0, resolve = 0; };
    std::vector<double> thresholds;
    std::vector<size_t> ranks;
    std::vector<Sum> tree;
    Sum all;
    double deepenCopy = 0;
  public:
    SelectorSums(std::span<const Price> prices) : ranks(prices.size()) {
      std::vector<size_t> order(prices.size());
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return prices[a].foldThreshold < prices[b].foldThreshold; });
      for (size_t i : order) { ranks[i] = thresholds.size() + 1; thresholds.push_back(prices[i].foldThreshold); }
      tree.resize(prices.size() + 1);
    }
    void clear() { std::fill(tree.begin(), tree.end(), Sum{}); all = {}; deepenCopy = 0; }
    void add(size_t i, const Price& p, int sign) {
      double f = sign * p.foldCost, r = sign * p.resolveExtra;
      all.fold += f; all.resolve += r; deepenCopy += sign * p.deepenCopy;
      for (size_t j = ranks[i]; j < tree.size(); j += j & -j) { tree[j].fold += f; tree[j].resolve += r; }
    }
    double cost(const Effort& e) const {
      // Configurations can move coverage either way; this is not a forward cursor.
      size_t i = (size_t)(std::lower_bound(thresholds.begin(), thresholds.end(), e.initial) - thresholds.begin());
      Sum folded;
      for (; i; i -= i & -i) { folded.fold += tree[i].fold; folded.resolve += tree[i].resolve; }
      return (e.coverage > e.initial ? all.fold + deepenCopy : folded.fold) + e.initial * (all.resolve - folded.resolve);
    }
  };
  static Result choose(std::span<const Segment> segments, const Request& request,
                       const Costs& costs, Routing routing = Routing::AUTO) {
    Result result;
    result.prices.reserve(segments.size());
    for (const auto& s : segments) result.prices.push_back(price(s, request, costs));
    SelectorSums selectors(result.prices);
    auto cost = [&](const Totals& t) { return totalCost(t, request, costs, t.ivf ? selectors.cost(effort(t, request)) : 0); };
    Totals exact = exactTotals(segments, result.prices, request), all = exact;
    std::vector<size_t> order;
    result.ivf.resize(segments.size());
    for (size_t i = 0; i < segments.size(); i++) if (canIvf(segments[i])) {
      result.ivf[i] = true; order.push_back(i); addIvf(all, segments[i], result.prices[i], 1);
      selectors.add(i, result.prices[i], 1);
    }
    result.allExactCost = totalCost(exact, request, costs, 0);
    result.cost = result.allIvfCost = cost(all);
    result.coverage = result.allIvfCoverage = coverage(all, request);
    if (routing == Routing::FORCE_IVF || order.empty()) return result;
    Totals best = all;
    auto keep = [&](const Totals& t, const std::vector<char>& modes) {
      double trialCost = cost(t);
      if (trialCost < result.cost) { best = t; result.cost = trialCost; result.ivf = modes; }
    };
    std::vector<char> modes(segments.size());
    if (routing == Routing::FORCE_EXACT) {
      result.ivf = modes; result.cost = result.allExactCost; result.coverage = 0;
      return result;
    }
    selectors.clear();
    keep(exact, modes);
    if (request.nprobe > 0) {
      // Pinned effort is additive except for the shared bounded allowances,
      // the interval read floor and the IVF request charge. Each
      // min(sum, limit) has two additive arms; minimize their combinations,
      // then compare against all-exact. The request charge is constant over
      // nonempty IVF configurations. Seeds ignore the floor and candidates
      // are compared with it, so the choice is within k terminal reads of
      // optimal.
      double p = result.allIvfCoverage;
      for (bool capReads : {false, true}) for (bool capDims : {false, true}) {
        Totals t = exact;
        selectors.clear();
        std::fill(modes.begin(), modes.end(), false);
        for (size_t i : order) {
          const auto& s = segments[i]; const auto& price = result.prices[i];
          double reads = (double)s.eligibleVectors * (s.bounded ? capReads ? 0 : 1 : p * price.intervalReadFraction);
          double dims = (double)s.eligibleVectors * scoreDims(s) * (s.bounded ? capDims ? 0 : 1 : p * price.intervalReadFraction);
          double ivf = p * price.a + price.b + selectorCost(price, p, false) + costs.units[ROUND]
              + terminalCost(reads, dims, costs);
          if (ivf <= price.exactCost) { modes[i] = true; addIvf(t, s, price, 1); selectors.add(i, price, 1); }
        }
        keep(t, modes);
      }
    } else {
      double p = result.allIvfCoverage, roundCost = rounds(all, request) * costs.units[ROUND];
      std::vector<double> savings(segments.size());
      for (size_t i : order) {
        const auto& s = segments[i]; const auto& price = result.prices[i];
        double dims = (double)s.eligibleVectors * scoreDims(s) * (s.bounded
            ? std::min(1.0, all.boundedDimLimit / std::max(1.0, all.boundedDims)) : p * price.intervalReadFraction);
        double reads = (double)s.eligibleVectors * (s.bounded
            ? std::min(1.0, all.boundedReadLimit / std::max(1.0, all.boundedReads)) : p * price.intervalReadFraction);
        savings[i] = price.exactCost - p * price.a - price.b
            - selectorCost(price, effort(all, request).initial, p > effort(all, request).initial) - roundCost - terminalCost(reads, dims, costs);
      }
      std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        double x = savings[a], y = savings[b]; return x != y ? x < y : a < b;
      });
      auto tryExact = [&](Totals& t, double& currentCost, size_t i) {
        Totals trial = t;
        addIvf(trial, segments[i], result.prices[i], -1);
        selectors.add(i, result.prices[i], -1);
        double trialCost = cost(trial);
        if (trialCost < currentCost) { t = trial; currentCost = trialCost; modes[i] = false; }
        else selectors.add(i, result.prices[i], 1);
      };
      // Forward sweeps from all-IVF and the two channel-removal seeds.
      for (int seed = 0; seed < 3; seed++) {
        if (seed && (all.boundedDims == 0 || all.intervalDims == 0)) continue;
        Totals t = exact;
        selectors.clear();
        std::fill(modes.begin(), modes.end(), false);
        for (size_t i : order) {
          bool selected = seed == 0 || (seed == 1 ? !segments[i].bounded : segments[i].bounded);
          if (selected) { modes[i] = true; addIvf(t, segments[i], result.prices[i], 1); selectors.add(i, result.prices[i], 1); }
        }
        double currentCost = cost(t);
        for (size_t i : order) if (modes[i]) tryExact(t, currentCost, i);
        keep(t, modes);
      }
    }
    result.coverage = coverage(best, request);
    return result;
  }

  // Per-segment work only. The host adds IVF_REQUEST once for the query;
  // segment completion must not charge that sunk, shared cost again.
  static Work actualWork(const Segment& s, const VectorSearchWork& w) {
    Work f{};
    f[EXACT_DIM] = (double)w.exactVectors * scoreDims(s);
    f[TERMINAL_READ] = (double)(w.seedReads + w.remainingReads);
    f[TERMINAL_DIM] = f[TERMINAL_READ] * scoreDims(s);
    f[DOMAIN_DOC] = (double)w.domainDocs; f[RANK_VISIT] = (double)w.rankVisits;
    f[FLAT_PROBE] = (double)w.domainProbes;
    f[SPARSE_MAP] = (double)w.sparseMaps; f[MULTI_MAP] = (double)w.multiMaps;
    f[ENTRY_NONE] = (double)w.selectorNone; f[ENTRY_BITMAP] = (double)(w.selectorBitmap + w.allocatorEntries);
    if (s.codec == Codec::PQ)
      f[ENTRY_PQ] = (double)(w.selectorBitmap + w.resolveIdentity + w.resolveSelect + w.resolveMono);
    f[ENTRY_MISPREDICT] = mispredicts(s, (double)w.physicalEntries, (double)w.selectorPasses);
    f[RESOLVE_IDENTITY] = (double)w.resolveIdentity; f[RESOLVE_SELECT] = (double)w.resolveSelect;
    f[RESOLVE_MONO] = (double)w.resolveMono;
    f[BIT_PROBE] = (double)w.bitProbes; f[ARRAY_STEP] = (double)w.arraySteps;
    f[PQ_SUBCODE] = (double)w.pqScores * s.pqM; f[PQ_BIT] = f[PQ_SUBCODE] * s.pqBits;
    f[usesScorer(s) ? SCORER_CODE : ONE_BIT_CODE] = (double)(w.oneBitScores - w.blockScores);
    f[usesScorer(s) ? SCORER_DIM : ONE_BIT_DIM] = (double)(w.oneBitScores - w.blockScores) * s.dims;
    f[SCORER_BLOCK_ROW] = (double)w.blockRows;
    f[SCORER_BLOCK_DIM] = (double)w.blockRows * s.dims;
    f[EXTRA_BIT_CODE] = (double)w.extraBitScores;
    f[EXTRA_BIT_DIM] = (double)w.extraBitScores * std::max(0, s.rabitqBits - 1) * s.dims;
    f[PQ_LIST_SETUP] = s.codec == Codec::PQ && s.l2 && !s.pqPerListTable ? (double)w.listSetups * s.pqM : 0;
    f[PQ_TABLE_DIM] = s.codec == Codec::PQ && s.pqPerListTable ? (double)w.listSetups * (1 << s.pqBits) * s.dims : 0;
    if (s.codec == Codec::RABITQ) f[usesScorer(s) ? SCORER_LIST_DIM : RABITQ_LIST_DIM] = (double)w.listSetups * s.dims;
    f[FOLD_DOC] = (double)w.foldDocs; f[FOLD_WORD] = (double)w.foldWords;
    f[COARSE_DIM] = (double)w.coarseDims; f[ROUND] = (double)w.ivfRounds;
    return f;
  }
};
}
