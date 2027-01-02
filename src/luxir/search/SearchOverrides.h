// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>

// Execution overrides for the search ops: env-driven bench knobs and A/B
// baselines that let a test or a bench grid pin a strategy the selector would
// otherwise choose on its own.
//
// These live in their own leaf header on purpose. The op classes (TopDocsReq,
// StrFacetOp, ...) are heavy - each one transitively pulls the query, value and
// column trees - and are meant to be included only where a request is actually
// built. Tests that just want to flip a knob include this instead, and stay off
// that chain. Keep this header leaf: no op, query or reader includes.

namespace luxir {

enum class DomainSourceRoute { AUTO, PER_DOMAIN, MEMBERSHIP };
inline DomainSourceRoute domainSourceRouteForTests = DomainSourceRoute::AUTO;
// Buys include shared builds, and borrows include request-local hits.
struct DomainSourceStats {
  std::atomic<size_t> rents{0}, buys{0}, borrows{0};
};
// Independent operations and segments can update these observations in parallel.
inline DomainSourceStats* domainSourceStatsForTests = nullptr;

// Toggle and observations for replaying highlighting over the same inputs.
inline bool disableHighlightPostings = false;
enum class HighlightPath { POSTINGS, INELIGIBLE, UNBOUND, NO_POSITIONS, NO_ENTRY, GAP, MISMATCH, COUNT };
struct HighlightPathStats {
  std::array<std::atomic<size_t>, (size_t)HighlightPath::COUNT> rows = {};
  std::atomic<size_t> buckets = 0;
  size_t count(HighlightPath path) const { return rows[(size_t)path].load(std::memory_order_relaxed); }
};
inline HighlightPathStats* highlightPathStats = nullptr;

// Page-member traversal overrides affect work, never membership.
enum class CollapseMemberStrategy { AUTO, KEYS, DOMAIN_WALK };
inline CollapseMemberStrategy collapseMemberStrategy = CollapseMemberStrategy::AUTO;
struct CollapseMemberStats {
  std::atomic<int64_t> keySegments{0}, domainSegments{0}, candidates{0}, members{0};
};
inline CollapseMemberStats* collapseMemberStats = nullptr;

// A/B baseline for measuring folded Boolean filters against the former passive
// TopDocs domain path. Default false means folding is enabled.
inline bool disableTopDocsFilterFold = false;

// A/B baseline for unscored field-sort match-window collection.
inline bool disableFieldSortBulk = false;

// A/B baseline for run-encoded ord columns: walk them value by value, as any
// other ord column, instead of a run at a time (forEachOrdRun). Responses are
// the same either way.
inline bool disableOrdRunWalksForTests = false;
// Counts the segment walks forEachOrdRun takes, when set.
inline std::atomic<int64_t>* ordRunWalksForTests = nullptr;

// Test override for one segment's range-facet bucket-domain builder budget.
// Zero selects the production constant; tests set a tiny nonzero value to
// force bucket chunking.
inline std::size_t forcedRangeFacetBucketDomainByteBudget = 0;

// Observe unexpected structural-prefix lifetime recomputation in tests.
inline size_t* structuralPrefixRecomputations = nullptr;

// Force identity producer chunks independently of the binding block width.
inline std::size_t forcedFacetBucketDomainByteBudget = 0;

// Test override for the range-facet result-child state chunk. Zero selects the
// production ceiling.
inline std::size_t forcedRangeFacetBindingStateChunkBytes = 0;

// Test override for the facet bucket-child cache budget. Zero selects the
// production constant. The optional counter observes opened binding blocks.
inline std::size_t forcedFacetBucketCacheBytes = 0;
inline std::size_t* facetBucketBlockCounter = nullptr;

// Bench override for the facet bucket-child block width: the number of
// buckets whose bindings are open together across a segment pass, bypassing
// both the cache and the binding byte budgets. Zero keeps the executor's own
// sizing.
inline std::size_t forcedFacetBucketBlockBuckets = [] {
  const char* e = std::getenv("LUXIR_FACET_BUCKET_BLOCK");
  return e != nullptr ? (std::size_t)std::strtoull(e, nullptr, 10) : 0;
}();

// Result-stage facet bucket children fan out over the request's task group
// when it has one (AUTO). SERIAL (LUXIR_FACET_BUCKET_FANOUT=serial) keeps the
// serial segment loop, as with max_parallel=1. BUCKETS (tests) keeps a joint
// producer's blocks on bucket ranges, the route of blocks with heavy state.
enum class FacetBucketFanout { AUTO, SERIAL, BUCKETS };
inline FacetBucketFanout forcedFacetBucketFanout = [] {
  const char* e = std::getenv("LUXIR_FACET_BUCKET_FANOUT");
  return e != nullptr && std::string_view(e) == "serial"
      ? FacetBucketFanout::SERIAL : FacetBucketFanout::AUTO;
}();

// Test observation of result-stage bucket blocks: fanned out by bucket
// ranges or by segments, or kept serial because the memory budget had no
// room for a second task, the domain bytes fan-outs charged, and the column
// passes joint producers made (serial blocks included).
struct FacetBucketFanoutStats {
  std::atomic<size_t> buckets{0};
  std::atomic<size_t> segments{0};
  std::atomic<size_t> overBudget{0};
  std::atomic<size_t> reservedBytes{0};
  std::atomic<size_t> columnPasses{0};
};
inline FacetBucketFanoutStats* facetBucketFanoutStatsForTests = nullptr;

// Test override for the estimated child work (document visits) a parallel
// bucket task must have. Zero uses FacetBucketBlockExecutor::TASK_WORK.
inline std::size_t forcedFacetBucketTaskWork = 0;

// Test override for the in-flight domain bytes a parallel bucket block's
// tasks share. Zero uses FACET_BUCKET_DOMAIN_BYTES, or for a joint producer
// fed by bucket ranges FACET_BUCKET_PARALLEL_DOMAIN_BYTES.
inline std::size_t forcedFacetBucketParallelBytes = 0;

// Test override for the per-request query-memory breaker ceiling. Zero uses
// LuxirConfig.
inline std::size_t forcedRequestMemoryMaxBytes = 0;

// Test override for the request's date-math NOW snapshot (epoch millis).
// Unset uses the wall clock.
inline std::optional<int64_t> forcedDateMathNowEpochMillis;
enum class DistinctFacetMode;
extern DistinctFacetMode forcedDistinctFacetMode;
// Test-only assertion: each group's matching docs form one run in exactly
// one segment. Index sorting alone does not establish cross-segment ownership.
inline bool distinctFacetRunContractForTests = false;
struct DistinctFacetStats {
  std::atomic<size_t> interned{0}, paged{0}, hash{0}, run{0}, refused{0};
};
inline DistinctFacetStats* distinctFacetStatsForTests = nullptr;
inline std::atomic<size_t>* facetAggregateStateReservationCounterForTests =
    nullptr;

struct InlineAggregateStats {
  std::atomic<size_t> finalizedBytes{0};
  std::atomic<size_t> peakFinalizedBytes{0};
  std::atomic<size_t> stateBytesPerBucket{0};
};

inline InlineAggregateStats* inlineAggregateStatsForTests = nullptr;
struct InlineFacetEntryStats {
  std::atomic<size_t> denseTables{0};
  std::atomic<size_t> sparseTables{0};
  std::atomic<size_t> denseMerges{0};
  std::atomic<size_t> mixedMerges{0};
  std::atomic<size_t> denseFallbacks{0};
  std::atomic<size_t> entryStride{0};
  // Ord batches accumulated through the keyed batch path.
  std::atomic<size_t> keyedBatches{0};
};
inline InlineFacetEntryStats* inlineFacetEntryStatsForTests = nullptr;
inline bool disableDenseFacetStateForTests = false;
inline bool disableAggregateSharingForTests = false;
struct AggregateExecutionStats {
  std::atomic<size_t> followers{0}, producerStates{0}, finishedStateBytes{0}, retainedStateBytes{0};
  // Fully covered leaves answered from metadata, counted per producer.
  std::atomic<size_t> summaryLeaves{0};
};
inline AggregateExecutionStats* aggregateExecutionStatsForTests = nullptr;
// Force the ordinary value walk for column metrics that can use metadata.
inline bool disableColumnSummaryAggregatesForTests = false;
// A/B toggle: inline facet metrics take the per-document calculator calls
// instead of keyed ord batches.
inline bool disableKeyedInlineBatchesForTests = false;
// A/B toggle: ordinal aggregate inputs use the per-document value evaluator.
inline bool disableOrdinalAggregateBatchesForTests = false;
// A/B toggle: ordinal batches go straight to HLL instead of exact ordinal storage.
inline bool disableCardinalityOrdSetsForTests = false;
// Documents per part of a segment that several threads may take. Over 8M
// documents, 64K to 256K were about equally fast; smaller parts cost cheap
// counts more in bookkeeping, and larger ones balance worse.
inline int32_t segmentPartDocs = 1 << 17;
// Minimum credit to ask and work per share when dividing ranking.
inline uint64_t rankingMinGrainNs = 150'000;
// Force forEachIntColBatch to gather its batches with the doc walk.
inline bool disableColumnBatchWalkForTests = false;

enum class InlineFacetEntryMode {
  AUTO, FORCE_DENSE, FORCE_SPARSE
};

// Test/bench control (LUXIR_INLINE_FACET_ENTRY). AUTO uses the crossover;
// dense/sparse pin the inline facet entry representation.
inline InlineFacetEntryMode initInlineFacetEntryMode() {
  const char* e = std::getenv("LUXIR_INLINE_FACET_ENTRY");
  if (e == nullptr) return InlineFacetEntryMode::AUTO;
  std::string_view v(e);
  if (v == "dense") return InlineFacetEntryMode::FORCE_DENSE;
  if (v == "sparse") return InlineFacetEntryMode::FORCE_SPARSE;
  return InlineFacetEntryMode::AUTO;
}
inline InlineFacetEntryMode forcedInlineFacetEntryMode =
    initInlineFacetEntryMode();

// Test/bench baseline: visit every matching document under collapse, retaining
// the same limit and admission policy. Totals and result order are unchanged.
inline bool disableCollapsePruningForTests = false;

// A/B baseline for field-sort competitive block pruning. Default false means
// zone-based pruning runs wherever the primary sort clause offers block key
// bounds and the request needs no exact count or domain.
inline bool disableFieldSortPruning =
    std::getenv("LUXIR_DISABLE_FIELD_SORT_PRUNING") != nullptr;

// A/B baseline for the exact-domain field-sort driver. Default false means
// materialized-domain field sorts take the driver (bound order, a doc-order
// leaf sweep, or an unclassified scan, chosen by cost) instead of the
// query-driven ladder.
inline bool disableFieldSortBestFirst =
    std::getenv("LUXIR_DISABLE_FIELD_SORT_BEST_FIRST") != nullptr;
// Test-only: bypass the driver's phase economics (cost gate and progress
// checkpoints) and the whole-membership build floor, so small corpora (too
// few leaves to ever pass them) still drive the bound-order phase.
inline bool forceFieldSortBestFirst = false;
// Test-only: hand the bound-order phase off (to the sweep or the scan, as at
// a progress checkpoint) after this many leaf gathers (0 = production
// progress checkpoints only), so the hand-off is reachable on small corpora.
inline int64_t forceFieldSortWorkCapForTests = 0;

// A/B baseline for sorting a range on the sort field straight off its column.
// Default false means a field sort whose whole constraint is such a range
// gathers the best leaves inside it, where that is cheaper than producing the
// range's matches first.
inline bool disableFieldSortRangeDomain =
    std::getenv("LUXIR_DISABLE_FIELD_SORT_RANGE_DOMAIN") != nullptr;
// Test-only: bypass the price of that route, never its capability.
inline bool forceFieldSortRangeDomain = false;

// A/B baseline for the seeded two-pass query-driven field-sort driver.
// Default false means eligible query-driven field sorts fill the heap from
// the best-bounded leaves first, then sweep the complement.
inline bool disableFieldSortSeeding =
    std::getenv("LUXIR_DISABLE_FIELD_SORT_SEEDING") != nullptr;
// Test-only: bypass the economic gates (materiality and matches-per-block)
// so small corpora still drive the seeded arm. Correctness and capability
// gates are never bypassed.
inline bool forceFieldSortSeeding = false;
// Test/bench-only: scales the seed-set size relative to the expected floor
// R_hat (per-mille so the override stays integral). 0 selects the production
// policy (1000 = exactly R_hat).
inline int32_t fieldSortSeedBudgetPerMilleForTests = []() {
  const char* v = std::getenv("LUXIR_FIELD_SORT_SEED_BUDGET_PERMILLE");
  return v != nullptr ? std::atoi(v) : 0;
}();

// A/B baseline for exact-count score ranking. The default composes an
// unscored exact-count pass with a competitively pruned top-k pass when the
// query and per-segment density policy admit it.
inline bool disableTopKCountComposition =
    std::getenv("LUXIR_DISABLE_TOPK_COUNT_COMPOSITION") != nullptr;

// A/B baseline for bounded hit counts. The default counts a bounded total
// with an unscored pass that stops once the total passes the limit, and ranks
// with competitive pruning from the first page.
inline bool disableBoundedCountSplit =
    std::getenv("LUXIR_DISABLE_BOUNDED_COUNT_SPLIT") != nullptr;

// Test/bench control (LUXIR_FACET_COUNTER). AUTO uses the selector; the rest
// force a specific representation so the grid can compare reps head to head and
// measure the crossover thresholds. The FORCE_* modes reuse the selector's own
// count strategies (they only override which rep is chosen); the SPAN_* modes
// take the dedicated sparse fork.
enum class FacetCounterMode {
  AUTO, SPAN_GLOBAL, SPAN_LOCAL,
  FORCE_VECTOR, FORCE_SKINNY, FORCE_HASH,
  // Force the skinny rep AND its global-vs-local staging strategy, for measuring
  // the staging crossover on a multi-segment index (moot at one segment).
  SKINNY_GLOBAL, SKINNY_LOCAL
};

// How a field facet counts a segment (LUXIR_FACET_STRATEGY): string facets,
// and numeric facets whose segment has a term dictionary (index: match).
enum class FieldFacetStrategy {
  AUTO, TOP_TERMS, COLUMN_DOMAIN, COLUMN_COMPLEMENT, TERM_DRIVEN
};

// How a field facet feeds its result children (LUXIR_FACET_FEED).
// STRING_COLUMN_REPLAY binds them to the facet's column wherever they bind
// (FacetChildExecutor): the string facets' ord column, and the numeric
// facets' value column as well.
enum class FacetFeedStrategy {
  AUTO, BUCKET_DOMAINS, STRING_COLUMN_REPLAY
};

// Whether a field facet page in key order walks the term dictionaries from its
// start key (FacetKeyWalk) instead of counting the domain
// (LUXIR_FACET_KEY_WALK=always|never). AUTO walks within the cost of the
// ordinary count and falls back past it; ALWAYS walks without that bound.
enum class FacetKeyWalkMode {
  AUTO, ALWAYS, NEVER
};

// How the bucket-domain feed builds the one domain per returned bucket that it
// hands its result children (LUXIR_FACET_BUCKET_DOMAIN).  POSTINGS seeks each
// bucket's term and intersects its postings with the incoming domain, so it
// reads every posting of every returned term; ORD_COLUMN makes one pass over the
// facet field's ord column and appends each domain document to its bucket's
// builder, so it reads the domain once no matter how many buckets there are.
// Coverage decides: postings reads what the RETURNED buckets hold index-wide,
// the ord column reads the domain.
//
// Distinct from FacetFeedStrategy::STRING_COLUMN_REPLAY, which also walks a
// column but produces no domains at all - it accumulates the child's answer
// directly.  This one still ends at bucket domains; only their construction
// changes, so every result child benefits without knowing about it.
//
// ORD_COLUMN skips the residency budget AUTO applies
// (StrFacetBucketDomainPlan::MAX_BYTES): the ord column holds one DocSet per
// bucket per segment where postings holds one in total, so forcing it on a
// request that returns enormously many buckets, over many segments, or over a
// large domain builds the whole table regardless of what it costs.
enum class FacetBucketDomainSource {
  AUTO, POSTINGS, ORD_COLUMN
};

// Which metric sub-ops a string/ID facet accumulates during the count pass
// (LUXIR_FACET_SUBOP_INLINE).  Inlining pays the whole domain per metric and
// covers every bucket; the post-selection bucket-domain feed pays only the
// documents the RETURNED buckets hold, plus a fixed cost per bucket.  So
// inlining wins when the returned buckets cover most of a sufficiently large
// domain and loses when the ord-column/batch feed can replay a small domain
// cheaply.
//
// AUTO is the shipping rule: a sort key must be inlined (its value decides
// which buckets are returned at all), and limit==-1 inlines everything because
// every bucket is returned. At finite limits, full bucket coverage is only a
// candidate; the string facet resolves it from the matching domain size. ALL
// and SORT_KEY_ONLY remain authoritative A/B controls.
enum class FacetSubOpInlineMode {
  AUTO, ALL, SORT_KEY_ONLY
};

enum class StrFacetReplaySelector {
  AUTO, DENSE, SPARSE
};

enum class StrFacetReplayBankStrategy {
  AUTO, VECTOR, SKINNY, PACKED_HASH, WIDE_HASH
};

inline FieldFacetStrategy parseFieldFacetStrategyEnv() {
  const char* e = std::getenv("LUXIR_FACET_STRATEGY");
  if (e != nullptr) {
    std::string_view s(e);
    if (s == "top_terms") {
      return FieldFacetStrategy::TOP_TERMS;
    }
    if (s == "column") {
      return FieldFacetStrategy::COLUMN_DOMAIN;
    }
    if (s == "complement") {
      return FieldFacetStrategy::COLUMN_COMPLEMENT;
    }
    if (s == "term") {
      return FieldFacetStrategy::TERM_DRIVEN;
    }
  }
  return FieldFacetStrategy::AUTO;
}

inline FacetKeyWalkMode parseFacetKeyWalkEnv() {
  const char* e = std::getenv("LUXIR_FACET_KEY_WALK");
  if (e != nullptr && std::string_view(e) == "always") return FacetKeyWalkMode::ALWAYS;
  if (e != nullptr && std::string_view(e) == "never") return FacetKeyWalkMode::NEVER;
  return FacetKeyWalkMode::AUTO;
}

inline FacetFeedStrategy parseFacetFeedStrategyEnv() {
  // Facet feed overrides are planner A/B controls. Keep accepted values tied
  // to executable feeds rather than advertising planned implementations.
  const char* e = std::getenv("LUXIR_FACET_FEED");
  if (e != nullptr && std::string_view(e) == "bucket_domains") {
    return FacetFeedStrategy::BUCKET_DOMAINS;
  }
  if (e != nullptr && std::string_view(e) == "string_column") {
    return FacetFeedStrategy::STRING_COLUMN_REPLAY;
  }
  return FacetFeedStrategy::AUTO;
}

inline FacetSubOpInlineMode parseFacetSubOpInlineEnv() {
  const char* e = std::getenv("LUXIR_FACET_SUBOP_INLINE");
  if (e != nullptr) {
    std::string_view s(e);
    if (s == "all") {
      return FacetSubOpInlineMode::ALL;
    }
    if (s == "sort_key") {
      return FacetSubOpInlineMode::SORT_KEY_ONLY;
    }
  }
  return FacetSubOpInlineMode::AUTO;
}

inline FacetBucketDomainSource parseFacetBucketDomainSourceEnv() {
  const char* e = std::getenv("LUXIR_FACET_BUCKET_DOMAIN");
  if (e != nullptr) {
    std::string_view s(e);
    if (s == "postings") {
      return FacetBucketDomainSource::POSTINGS;
    }
    if (s == "ord_column") {
      return FacetBucketDomainSource::ORD_COLUMN;
    }
  }
  return FacetBucketDomainSource::AUTO;
}

inline StrFacetReplaySelector parseStrFacetReplaySelectorEnv() {
  const char* e = std::getenv("LUXIR_FACET_REPLAY_SELECTOR");
  if (e != nullptr && std::string_view(e) == "dense") {
    return StrFacetReplaySelector::DENSE;
  }
  if (e != nullptr && std::string_view(e) == "sparse") {
    return StrFacetReplaySelector::SPARSE;
  }
  return StrFacetReplaySelector::AUTO;
}

inline StrFacetReplayBankStrategy parseStrFacetReplayBankEnv() {
  const char* e = std::getenv("LUXIR_FACET_REPLAY_BANK");
  if (e != nullptr) {
    std::string_view s(e);
    if (s == "vector") return StrFacetReplayBankStrategy::VECTOR;
    if (s == "skinny") return StrFacetReplayBankStrategy::SKINNY;
    if (s == "packed_hash") return StrFacetReplayBankStrategy::PACKED_HASH;
    if (s == "wide_hash") return StrFacetReplayBankStrategy::WIDE_HASH;
  }
  return StrFacetReplayBankStrategy::AUTO;
}

// The SPAN_* modes drive the dedicated sparse fork; everything else runs the
// ordinary selector path (with FORCE_* pinning its rep choice).
inline bool isSparseForcedMode(FacetCounterMode m) {
  return m == FacetCounterMode::SPAN_GLOBAL || m == FacetCounterMode::SPAN_LOCAL;
}

// FORCE_SKINNY (auto staging) and SKINNY_GLOBAL/SKINNY_LOCAL (forced staging)
// all pin the skinny rep in the ordinary selector path.
inline bool forcesSkinnyRep(FacetCounterMode m) {
  return m == FacetCounterMode::FORCE_SKINNY
      || m == FacetCounterMode::SKINNY_GLOBAL
      || m == FacetCounterMode::SKINNY_LOCAL;
}

inline FacetCounterMode parseFacetCounterModeEnv() {
  const char* e = std::getenv("LUXIR_FACET_COUNTER");
  if (e != nullptr) {
    std::string_view s(e);
    if (s == "span_global") {
      return FacetCounterMode::SPAN_GLOBAL;
    }
    if (s == "span_local") {
      return FacetCounterMode::SPAN_LOCAL;
    }
    if (s == "vector") {
      return FacetCounterMode::FORCE_VECTOR;
    }
    if (s == "skinny") {
      return FacetCounterMode::FORCE_SKINNY;
    }
    if (s == "hash") {
      return FacetCounterMode::FORCE_HASH;
    }
    if (s == "skinny_global") {
      return FacetCounterMode::SKINNY_GLOBAL;
    }
    if (s == "skinny_local") {
      return FacetCounterMode::SKINNY_LOCAL;
    }
  }
  return FacetCounterMode::AUTO;
}

inline FacetCounterMode forcedFacetCounterMode = parseFacetCounterModeEnv();
inline FieldFacetStrategy forcedFieldFacetStrategy = parseFieldFacetStrategyEnv();
inline FacetFeedStrategy forcedFacetFeedStrategy = parseFacetFeedStrategyEnv();
inline FacetKeyWalkMode forcedFacetKeyWalk = parseFacetKeyWalkEnv();
inline FacetBucketDomainSource forcedFacetBucketDomainSource =
    parseFacetBucketDomainSourceEnv();
inline FacetSubOpInlineMode forcedFacetSubOpInline = parseFacetSubOpInlineEnv();
inline StrFacetReplaySelector forcedStrFacetReplaySelector =
    parseStrFacetReplaySelectorEnv();
inline StrFacetReplayBankStrategy forcedStrFacetReplayBank =
    parseStrFacetReplayBankEnv();

} // namespace luxir
