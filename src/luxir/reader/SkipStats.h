// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

namespace luxir {

// Skip-effectiveness counters for the internal validation harness (the go/no-go
// for the skip-vs-skip top-k benchmark, and the level2 decision). Deliberately
// non-atomic and single-thread: drive the harness on one thread (force-merged
// single segment is also what the measurement wants) so per-query block
// accounting is deterministic. Concurrent decoders would race these, producing
// approximate totals -- do not read them under intra-query parallelism.
//
// Zero cost in production: every bump is behind the `enabled` gate (default
// false), a branch predicted-not-taken, and the counted events are per-block /
// per-skip, not per-doc.
struct SkipStats {
  static constexpr size_t MAX_SWEEP_LEVELS = 16;

  static inline bool enabled = false;

  enum class Collector { COUNT_WINDOWS, SCORE_WINDOWS, PULL };
  struct CollectorSelection {
    int32_t segment;
    int32_t maxDoc;
    Collector collector;
  };
  struct ConjunctionSelection {
    int32_t segment;
    int64_t leadCost;
    size_t clauses;
    int route; // A negative route denotes the pull conjunction.
  };
  static inline int32_t collectingSegment = -1;
  static inline bool trackAdvanceDfs = false;
  static inline std::array<int32_t, 16> advanceDfs{};
  static inline size_t advanceDfCount = 0;

  static void countAdvance(int32_t df) {
    ++advanceCalls;
    if (!trackAdvanceDfs || advanceDfCount == advanceDfs.size()) return;
    for (size_t i = 0; i < advanceDfCount; ++i) {
      if (advanceDfs[i] == df) return;
    }
    advanceDfs[advanceDfCount++] = df;
  }

  // Catalog probes and words allocated for segment membership in weight planning.
  static inline int64_t catalogVisits = 0;
  static inline int64_t segmentMaskWords = 0;
  static inline int64_t proofMemoEntries = 0;
  static inline int64_t proofFrames = 0;

  // Boolean scorer shapes described while planning. A description covers the
  // Booleans nested below it, so repeats multiply with depth.
  static inline int64_t booleanDescriptions = 0;

  // Calls to TermsEnum::seek(), including unsuccessful seeks.
  static inline int64_t termDictionarySeeks = 0;

  // Returned rows a row operation ran for, and scorers it planned for them
  // (one per operation and segment run of a batch, not one per row).
  static inline int64_t rowOperationRows = 0;
  static inline int64_t rowOperationLeafPlans = 0;

  // Docs-block body decodes (full 128-doc blocks + the StreamVByte tail). This is
  // the real decode work; blocks_decoded(pruned) / blocks_decoded(exhaustive) is
  // the "% of blocks decoded vs total" headline.
  static inline int64_t docBlocksDecoded = 0;
  // Documents pulled by collapsed bounded constant-score collection (added
  // per pull), and retained-group remap probes (per segment switch).
  static inline int64_t collapseDocsVisited = 0;
  // Point reads of persisted child-to-owner columns, excluding family reuse.
  static inline int64_t ownershipReverseReads = 0;
  // Child suppliers requested by ownership reductions.
  static inline int64_t joinChildSuppliers = 0;
  // Candidate-family boundary work, accumulated once per owner window.
  static inline int64_t joinBoundaryPointFamilies = 0;
  static inline int64_t joinBoundaryRuns = 0;
  static inline int64_t joinCandidatesVisited = 0;
  static inline int64_t collapseRemapProbes = 0;
  // Full 128-value tfreq block decodes. StreamVByte tails are excluded because
  // their docs/freq streams have no independently skippable block boundary.
  static inline int64_t tfreqBlocksDecoded = 0;
  // Per-block L0 headers walked in skipToBlock (within an L1 group). Bounded by
  // ~L1_PERIOD per advance; the within-group skip cost.
  static inline int64_t l0HeaderSteps = 0;
  // Direct jumps to sampled L0 headers within an L1 group.
  static inline int64_t l0CheckpointJumps = 0;
  // Group bodies entered at their checkpoint prefix by skipToBlock.
  static inline int64_t l1GroupSteps = 0;
  static inline int64_t groupTableConsults = 0;
  // DocsEnum::advance() and advance-or-begin probe invocations (leapfrog /
  // impact-skip driver calls).
  static inline int64_t advanceCalls = 0;
  // Position-stream accounting: O(1) seeks off the L0 posByteOff anchors
  // (skipToBlock), whole position blocks hopped without unpacking
  // (startPositions), and position block body decodes.
  static inline int64_t posSeeks = 0;
  // Block-max conjunction: bound evaluations vs ranges actually skipped.
  static inline int64_t conjRangeEvals = 0;
  static inline int64_t conjRangeSkips = 0;
  // WAND advance-work savings: clauses retained in the non-essential tail by
  // score, and candidate pivots rejected before being returned to the parent.
  static inline int64_t wandAdvancePrunes = 0;
  static inline int64_t wandCandidatePrunes = 0;
  // Competitive conjunction evaluations whose certified horizon was extended
  // by the adaptive geometric back-off.
  static inline int64_t conjEvalBackoffs = 0;
  // Docs that a conjunction with verifiers or a min_match decided in bounded
  // membership.
  static inline int64_t boundedVerifies = 0;
  static inline int64_t posBlocksSkipped = 0;
  static inline int64_t posBlocksDecoded = 0;
  // Phrase per-candidate outcomes: docs rejected by the pre-position score
  // bound vs docs that paid a position verification.
  static inline int64_t phraseBoundRejects = 0;
  static inline int64_t phraseVerifies = 0;
  // Phrase competitive-block gate: cold certificate recomputations and the
  // per-term impact blocks those lookups proved non-competitive.
  static inline int64_t phraseCompetitiveColdLookups = 0;
  static inline int64_t phraseImpactBlocksSkipped = 0;
  // Shallow-advance outcomes: targets answered from the cached shallow block
  // vs calls that had to move the block cursor (search + possible group parse).
  static inline int64_t shallowCacheHits = 0;
  static inline int64_t shallowCursorMoves = 0;
  static inline int64_t impactGroupBoundCalls = 0;
  static inline int64_t impactGroupBoundNoL0 = 0;
  static inline int64_t impactGroupShallowAnswers = 0;
  static inline int64_t impactRefinesTriggered = 0;
  static inline int64_t impactGroupHeaderParses = 0;
  static inline int64_t impactL0GroupParses = 0;
  static inline int64_t impactL0GroupParseScratchSpills = 0;
  static inline int64_t impactCompetitiveColdLookups = 0;
  static inline int64_t impactCertificateInvalidations = 0;
  static inline int64_t impactCertificateSurvivedRises = 0;
  static inline int64_t maxScoreOuterWindows = 0;
  static inline int64_t maxScoreInnerWindows = 0;
  static inline int64_t maxScoreOuterWindowRefines = 0;
  static inline int64_t maxScoreSetupFallbackBlockBounds = 0;
  static inline int64_t maxScoreSweepWindows = 0;
  static inline int64_t maxScoreRequiredSweeps = 0;
  static inline int64_t maxScoreBufferCompactions = 0;
  static inline int64_t maxScoreDirectFills = 0;
  static inline int64_t maxScoreDeadOuterJumps = 0;
  static inline int64_t maxScoreAnchorJumps = 0;
  static inline int64_t maxScoreTop2Conversions = 0;
  static inline int64_t maxScorePartitionLatchReuses = 0;
  static inline int64_t maxScorePartitionLatchBreaks = 0;
  static inline int64_t maxScoreThresholdRefreshes = 0;
  static inline int64_t maxScoreHalfWindowClips = 0;
  static inline int64_t maxScoreExactConstantPartitions = 0;
  static inline int64_t maxScoreRequiredIntersectionWindows = 0;
  static inline int64_t maxScoreRequiredIntersectionBitsetWindows = 0;
  static inline int64_t maxScoreRequiredIntersectionLeapfrogAdvances = 0;
  static inline int64_t maxScoreRequiredIntersectionDocs = 0;
  static inline int64_t mandOptWindowSkips = 0;
  static inline int64_t mandOptConjunctionWindows = 0;
  static inline int64_t mandOptWindowEvals = 0;
  static inline int64_t mandOptOptionalVerifies = 0;
  static inline int64_t mandOptBulkWindows = 0;
  static inline int64_t mandOptBulkWindowSkips = 0;
  static inline int64_t mandOptBulkSweeps = 0;
  static inline int64_t mandOptBulkCompactions = 0;
  static inline int64_t mandOptBulkOptDrivenWindows = 0;
  static inline int64_t mandOptBulkScalarFillFallbacks = 0;
  static inline int64_t rescoreWindowDocs = 0;
  static inline int64_t rescoreRawDocs = 0;
  static inline int64_t rescoreZoneProbes = 0;
  // Min-score child windows filtered, and candidate scores checked. Bulk
  // checks are added once per window; pull checks count verifier calls.
  static inline int64_t minScoreBulkWindows = 0;
  static inline int64_t minScoreChecks = 0;
  // Score-block bulk windows whose candidates came from an ARRAY filter, and
  // windows the scorer led, probing a BITSET filter before scoring.
  static inline int64_t scoreBlockArrayWindows = 0;
  static inline int64_t scoreBlockProbeWindows = 0;
  // Filtered term windows by lead.
  static inline int64_t termArrayLeadWindows = 0;
  static inline int64_t termPostingsLeadWindows = 0;
  static inline int64_t countBulkFillCalls = 0;
  static inline int64_t countBulkFillBlocks = 0;
  static inline int64_t countBulkFillDocs = 0;
  static inline int64_t countBulkFillContiguousBlocks = 0;
  // Whole word-encoded (bitset/contiguous) doc blocks OR'd into count windows
  // straight from the stream, without decoding to the doc buffer.
  static inline int64_t countBulkFillWordBlocks = 0;
  static inline int64_t conjDenseCountWindows = 0;
  static inline int64_t negatedCountWindows = 0;
  static inline int64_t negatedCountExclFills = 0;
  static inline int64_t bulkExclusionEngagements = 0;
  static inline int64_t bulkExclusionWindows = 0;
  static inline int64_t bulkExclusionFills = 0;
  static inline int64_t bulkExclusionDisabledFallbacks = 0;
  static inline int64_t bulkExclusionShapeFallbacks = 0;
  static inline int64_t bulkExclusionPositiveSegmentFallbacks = 0;
  static inline int64_t bulkExclusionUnsupportedFallbacks = 0;
  static inline int64_t phraseExclusionWindowAdmits = 0;
  static inline int64_t phraseExclusionWindowRejects = 0;
  static inline int64_t prohibitedCachePullHits = 0;
  static inline int64_t prohibitedCachePullBuilds = 0;
  static inline int64_t prohibitedCachePullBypasses = 0;
  static inline int64_t prohibitedCachePullRoutingBypasses = 0;
  static inline int64_t prohibitedCacheDenseCountHits = 0;
  static inline int64_t prohibitedCacheDenseCountBuilds = 0;
  static inline int64_t prohibitedCacheDenseCountBypasses = 0;
  static inline int64_t prohibitedCacheDenseCountRoutingBypasses = 0;
  static inline int64_t prohibitedCacheMaxScoreHits = 0;
  static inline int64_t prohibitedCacheMaxScoreBuilds = 0;
  static inline int64_t prohibitedCacheMaxScoreBypasses = 0;
  static inline int64_t prohibitedCacheMaxScoreRoutingBypasses = 0;
  static inline int64_t prohibitedCacheCandidateHits = 0;
  static inline int64_t prohibitedCacheCandidateBuilds = 0;
  static inline int64_t prohibitedCacheCandidateBypasses = 0;
  static inline int64_t prohibitedCacheCandidateRoutingBypasses = 0;
  static inline int64_t conjDenseMatchWindows = 0;
  static inline int64_t conjDenseScoredWindows = 0;
  static inline int64_t conjDenseScoredAdmits = 0;
  static inline int64_t conjDenseScoredLatchBacks = 0;
  static inline int64_t conjDenseScoredDensityRejects = 0;
  static inline int64_t conjDenseScoredCostRejects = 0;
  static inline int64_t conjDenseScoredFilterRejects = 0;
  static inline int64_t conjExactScoredBoundsBypasses = 0;
  static inline int64_t conjExactDirectApproxEngagements = 0;
  // Verifiers a pull conjunction confirms inside its leading exact group
  // (BooleanWeight sourceGroupVerifier), one per verifier per build.
  static inline int64_t conjSourceGroupedVerifiers = 0;
  static inline int64_t conjDirectDenseEngagements = 0;
  static inline int64_t conjDisjGroupCountWindows = 0;
  static inline int64_t conjDisjGroupScoreWindows = 0;
  // Pure disjunction count windows containing exact all-term conjunction members.
  static inline int64_t disjConjGroupCountWindows = 0;
  static inline int64_t disjCountIdentityEngagements = 0;
  static inline int64_t disjCountIdentityDeleteFallbacks = 0;
  static inline int64_t disjCountIdentityFilterFallbacks = 0;
  static inline int64_t disjCountIdentityDomainOutputFallbacks = 0;
  static inline int64_t disjCountIdentityNonTermFallbacks = 0;
  static inline int64_t disjCountIdentityMinMatchFallbacks = 0;
  static inline int64_t disjCountIdentityRequiredFallbacks = 0;
  static inline int64_t disjCountIdentityProhibitedFallbacks = 0;
  static inline int64_t disjCountIdentityProfitabilityFallbacks = 0;
  static inline int64_t filteredDisjBatchEngagements = 0;
  static inline int64_t filteredDisjBatchPostingsFeedEngagements = 0;
  static inline int64_t filteredDisjBatchCountWindows = 0;
  static inline int64_t filteredDisjBatchScoreWindows = 0;
  static inline int64_t filteredDisjBatchMatchWindows = 0;
  static inline int64_t filteredDisjBatchDensityFallbacks = 0;
  static inline int64_t filteredDisjBatchUnsupportedFilterFeedFallbacks = 0;
  static inline int64_t filteredDisjBatchNonTermFallbacks = 0;
  static inline int64_t filteredConjBatchEngagements = 0;
  static inline int64_t filteredConjBatchMultiTermEngagements = 0;
  static inline int64_t filteredConjBatchPostingsFeedEngagements = 0;
  static inline int64_t filteredConjBatchCountWindows = 0;
  static inline int64_t filteredConjBatchScoreWindows = 0;
  static inline int64_t filteredCountCandidateAdmits = 0;
  static inline int64_t filteredCountCandidateDenseLatchBacks = 0;
  static inline int64_t exactTermCountEngagements = 0;
  static inline int64_t exactTermCountBatches = 0;
  static inline int64_t candidateTermFeedEngagements = 0;
  static inline int64_t conjTermLeadFirstFillLeapfrogs = 0;
  static inline int64_t exactFilteredMandOptCompositions = 0;
  static inline int64_t exactCountTopKCompositions = 0;
  static inline int64_t exactCountTopKProfitabilityRejects = 0;
  static inline int64_t exactCountTopKSparseFilterSinglePassRejects = 0;
  static inline int64_t exactCountTopKBulkFallbacks = 0;
  // Bounded counts counted apart from ranking: segments whose count pass
  // ran, and passes stopped by the limit before their segment's end.
  static inline int64_t boundedCountSegments = 0;
  static inline int64_t boundedCountStops = 0;
  static inline int64_t bulkBuiltThenRejected = 0;
  static inline int64_t bulkBuiltThenRejectedWrapperRoute = 0;
  static inline int64_t bulkBuiltThenRejectedMandOptTwoPhase = 0;
  static inline int64_t bulkBuiltThenRejectedMaxScoreProhibited = 0;
  static inline int64_t bulkBuiltThenRejectedFilterAttach = 0;
  static inline int64_t bulkBuiltThenRejectedFilteredDisj = 0;
  static inline int64_t bulkBuiltThenRejectedExactMandOpt = 0;
  static inline int64_t bulkBuiltThenRejectedFilteredScored = 0;
  static inline int64_t bulkBuiltThenRejectedFilterOnly = 0;
  static inline int64_t bulkBuiltThenRejectedSortMatchWindow = 0;
  static inline int64_t bulkBuiltThenRejectedExactComposition = 0;
  static inline int64_t conjPlanUnknownIsland = 0;
  static inline int64_t conjPlanUnknownIslandMultiTerm = 0;
  static inline int64_t conjPlanUnknownIslandPhrase = 0;
  static inline int64_t conjPlanUnknownIslandNumericGeo = 0;
  static inline int64_t conjPlanUnknownIslandOther = 0;
  static inline int64_t multitermExpansions = 0;
  static inline int64_t multitermUnionBuilds = 0;
  static inline int64_t multitermOrdinalVerifies = 0;
  static inline int64_t prefixProofDocs = 0;
  static inline int64_t sparseFilteredTopKReroutes = 0;
  static inline int64_t sparseFilteredTopKUnionReroutes = 0;
  static inline int64_t sparseFilteredTopKDensityRejects = 0;
  static inline int64_t sparseFilteredTopKShapeRejects = 0;
  static inline int64_t selectionRefinersElided = 0;
  static inline int64_t selectionValueFiltersPlanned = 0;
  static inline int64_t selectionLogicalFiltersPlanned = 0;
  static inline int64_t selectionUnionCompositions = 0;
  static inline int64_t ownedFilterMaterializations = 0;
  static inline int64_t ownedFilterServes = 0;
  static inline int64_t conjCountFallbacks = 0;
  static inline int64_t conjMatchFallbacks = 0;
  static inline int64_t bulkDomainWindowsFed = 0;
  static inline int64_t constantPullDomainCollections = 0;
  static inline int64_t constantWindowCaptures = 0;
  static inline int64_t constantLimitOnlyCollections = 0;
  // Segments a constant-scoring ranking skipped: its hits and count are settled.
  static inline int64_t constantSettledSegments = 0;
  static inline int64_t fieldSortBlocksSkipped = 0;
  static inline int64_t fieldSortCandidateActivations = 0;
  static inline int64_t fieldSortCandidateTerminations = 0;
  // String-sort candidate gate: activation attempts (tryActivateCandidates
  // calls), and the term docFreqs they read (each at most once per segment).
  static inline int64_t fieldSortCandidateProbes = 0;
  static inline int64_t fieldSortCandidateDocFreqs = 0;
  static inline int64_t fieldSortBulkCollections = 0;
  // Field-sort pruning attribution: ranges issued before the heap filled
  // (the warmup transient, in key blocks) and competitive ranges issued after
  // (the visited-block count the bound rules could not skip).
  static inline int64_t fieldSortWarmupRanges = 0;
  static inline int64_t fieldSortCompetitiveRanges = 0;
  // External two-phase field-sort pull driver: segment activations,
  // approximation conjunction landings in competitive ranges, candidates
  // rejected by the outer domain, exact verification calls, and candidates
  // rejected by the live heap bottom before exact verification.
  static inline int64_t fieldSortExternalApproxActivations = 0;
  static inline int64_t fieldSortExternalApproxCandidates = 0;
  static inline int64_t fieldSortExternalApproxDomainRejects = 0;
  static inline int64_t fieldSortExternalApproxVerifications = 0;
  static inline int64_t fieldSortExternalApproxBoundRejects = 0;
  // Docs pushed through the bulk key-gather path, and the gathered-doc index
  // of the last heap change - "how late did the top-k stop moving".
  static inline int64_t fieldSortDocsGathered = 0;
  static inline int64_t fieldSortGatherAtLastAdmission = 0;
  // Blocks whose best key strictly undercuts the bottom: the visit floor no
  // traversal order can avoid (bounds cover all docs, so a block holding a
  // better-bounded key must be inspected to refute it). SEGMENT-LOCAL:
  // recorded at each segment's completion against the then-current bottom,
  // so multi-segment sums overstate the final-bottom floor - single-segment
  // runs give the honest reading.
  static inline int64_t fieldSortIrreducibleBlocks = 0;
  // Equality-aware operational floor: blocks a fresh traversal would still
  // collect under the full tie/segdoc rules. Segment-local, as above.
  static inline int64_t fieldSortRequiredBlocks = 0;
  // Leaf-level twins of the three floor/skip counters above (512-value
  // units; never compare against the 4096-unit coarse counters directly).
  static inline int64_t fieldSortLeavesSkipped = 0;
  static inline int64_t fieldSortIrreducibleLeaves = 0;
  static inline int64_t fieldSortRequiredLeaves = 0;
  // Best-first exact-domain driver. Bound-order phase: activations (planned,
  // or a walk's hand-off), leaves gathered, proof terminations (the next
  // leaf in bound order strictly noncompetitive; every leaf not yet
  // gathered, by this or an earlier phase, counts as skipped), and its
  // hand-offs to the walk (checkpoint or test cap). Walks of the domain in
  // doc order: unclassified scans, and sweeps (with the leaves they
  // gathered); and walks a checkpoint handed to another phase.
  static inline int64_t fieldSortBestFirstActivations = 0;
  static inline int64_t fieldSortBestFirstLeaves = 0;
  static inline int64_t fieldSortBestFirstTerminations = 0;
  static inline int64_t fieldSortBestFirstFallbacks = 0;
  static inline int64_t fieldSortDomainScans = 0;
  static inline int64_t fieldSortDocOrderSweeps = 0;
  static inline int64_t fieldSortSweepLeaves = 0;
  static inline int64_t fieldSortWalkHandOffs = 0;
  // Segments whose domain was a value range of the sort column, read off the
  // column with no set or scorer built.
  static inline int64_t fieldSortRangeDomains = 0;
  // Seeded two-pass query-driven driver: route activations, seed leaves the
  // scorer actually enumerated, seeds the maturing bottom classified away
  // before any postings work, seed-schedule aborts (underfilled heap or a
  // matchless run), and pass-2 jumps over already-enumerated seed leaves.
  static inline int64_t fieldSortSeededActivations = 0;
  static inline int64_t fieldSortSeedLeaves = 0;
  static inline int64_t fieldSortSeedClassifiedOut = 0;
  static inline int64_t fieldSortSeedFillAborts = 0;
  static inline int64_t fieldSortSeedRounds = 0;
  static inline int64_t fieldSortSeedPass2Skips = 0;
  // Sparse numeric columns and plugin sort keys: segments seeded by windows,
  // and the windows run before their sweep; the seeded segments that ran
  // through a pull scorer (no match-window product); the rounds after the
  // first one asked for more windows because the heap was not full; the
  // competitiveDocs answers that ended a segment; the ranges a plugin sort's
  // sweep took without asking, because the heap was not full.
  static inline int64_t fieldSortSeedWindowActivations = 0;
  static inline int64_t fieldSortSeedWindows = 0;
  static inline int64_t fieldSortSeedWindowPullActivations = 0;
  static inline int64_t fieldSortSeedWindowRounds = 0;
  static inline int64_t fieldSortPrunerTerminations = 0;
  static inline int64_t fieldSortPrunerShortHeapRanges = 0;
  static inline int64_t filterDocSetIdentityCollections = 0;
  static inline int64_t exactDomainDocSetCollections = 0;
  static inline int64_t exactDomainStreamFallbacks = 0;
  static inline int64_t wholeCountHits = 0;
  static inline int64_t wholeCountBuilds = 0;
  static inline int64_t wholeCountBypasses = 0;
  static inline int64_t wholeCountConstant = 0;
  static inline int64_t wholeCountFallbackSuppliers = 0;
  static inline int64_t cacheFirstMembershipWeightSkips = 0;
  static inline int64_t cacheFirstExactDomainWeightSkips = 0;
  static inline int64_t cacheFirstTopKCountWeightSkips = 0;
  static inline int64_t cacheFirstConstantTopKWeightSkips = 0;
  static inline int64_t cacheFirstTopKRankingWeights = 0;
  static inline int64_t cacheFirstFieldSortWeightSkips = 0;
  static inline int64_t queryContextsCreated = 0;
  static inline int64_t termSourceSelectionSweeps = 0;
  static inline int64_t termReadProjections = 0;
  static inline int64_t termReadBatches = 0;
  static inline int64_t termScanIntervalComparisons = 0;
  static inline int64_t termScanBindings = 0;
  static inline int64_t termCoverFloors = 0;
  static inline int64_t termCoverPieces = 0;
  static inline int64_t termReadRounds = 0;
  static inline int64_t termWindowSegments = 0; // Conjunction segments read by postings group windows.
  static inline int64_t termWindowGroups = 0; // Follower groups those segments read.
  static inline int64_t cacheFirstQueryContextsOmitted = 0;
  static inline int64_t wholeTopKCountHits = 0;
  static inline int64_t wholeTopKCountBuilds = 0;
  static inline int64_t wholeTopKCountBypasses = 0;
  static inline int64_t wholeTopKCountConstant = 0;
  static inline int64_t wholeTopKCountFallbackSuppliers = 0;
  static inline int64_t wholeTopKCountLocalCounts = 0;
  static inline int64_t forcedExactCountTopKCompositions = 0;
  static inline int64_t provedDensityCompositions = 0;
  static inline int64_t canonicalCountFactsRecorded = 0;
  static inline int64_t canonicalCountFactsRead = 0;
  static inline int64_t provedDensityCompositionCertificateRejects = 0;
  static inline int64_t exactCountTopKCountSuppliers = 0;
  static inline int64_t forcedExactCountTopKCertificateRejects = 0;
  static inline int64_t forcedExactCountTopKCapabilityRejects = 0;
  static inline int64_t scalarCountConstants = 0;
  static inline int64_t scalarCountWindows = 0;
  static inline int64_t scalarCountPulls = 0;
  static inline int64_t wholeMembershipCardinalityCounts = 0;
  static inline int64_t wholeFieldSortHits = 0;
  static inline int64_t wholeFieldSortBuilds = 0;
  static inline int64_t wholeFieldSortBypasses = 0;
  static inline int64_t wholeFieldSortConstant = 0;
  static inline int64_t wholeFieldSortFallbackSuppliers = 0;
  static inline int64_t wholeFieldSortBestFirstActivations = 0;
  static inline int64_t wholeFieldSortLadderFallbacks = 0;
  static inline int64_t numericPredicateSparseVerifyArms = 0;
  static inline int64_t numericPredicateComplementArms = 0;
  static inline int64_t numericPredicatePointsArms = 0;
  static inline int64_t numericPredicatePostingsArms = 0;
  // Matching dictionary candidates examined, including the budget's rejecting term.
  static inline int64_t numericPredicatePostingsTerms = 0;
  static inline int64_t numericPredicateZoneArms = 0;
  static inline int64_t numericPredicateScanArms = 0;
  static inline int64_t numericPredicateClassifiedBlocks = 0;
  static inline int64_t numericPredicateProofIndexes = 0;
  static inline int64_t numericPartRounds = 0;
  static inline int64_t existsPartRounds = 0;
  static inline int64_t pointPartRounds = 0;  // Rounds of geo and range field queries.
  static inline int64_t rangeFacetPointsArms = 0;
  static inline int64_t rangeExtremePointsArms = 0;
  // Range facet zones (blocks or leaves) counted whole, without a decode.
  static inline int64_t rangeFacetZoneRuns = 0;
  // Range facet zones added whole to sub-op bucket domains.
  static inline int64_t rangeFacetZoneDomainRuns = 0;
  // Documents a stopping consumer's scan read ahead of materializing a BKD.
  static inline int64_t bkdPrefixScanDocs = 0;
  static inline int64_t geoBKDArms = 0;
  static inline int64_t geoScanArms = 0;
  static inline int64_t geoSparseVerifyArms = 0;
  static inline int64_t rangeFieldBKDArms = 0;
  static inline int64_t rangeFieldScanArms = 0;
  static inline int64_t rangeFieldSparseVerifyArms = 0;
  // Column leaves a range field scan passed over, or accepted whole, by zone.
  static inline int64_t rangeFieldLeavesSkipped = 0;
  static inline int64_t rangeFieldLeavesAccepted = 0;
  // Codec skipBlock calls on landing-block traversal only: header-level
  // leaps (skipToBlock over whole blocks) bypass freq planes by byte length
  // without charging this counter, so it undercounts under jumped windows.
  static inline int64_t docsOnlyFreqBlocksSkipped = 0;
  static inline int64_t docsOnlyWordProbeAdvances = 0;
  static inline int64_t scoredWordProbeAdvances = 0;
  // Scored resident-probe accounting. Advances count full blocks entered in
  // packed, contiguous, or word form. A survivor block is counted once, on its
  // first termFreq() request after scoring survival; its freq block may then be
  // decoded once lazily.
  static inline int64_t scoredProbeAdvances = 0;
  static inline int64_t scoredProbeSurvivorBlocks = 0;
  static inline int64_t scoredProbeFreqDecodes = 0;
  static inline int64_t scoredProbeWordExpansions = 0;
  // Full tfreq blocks decoded while producing the lead candidate batches in a
  // score-first conjunction. This lets the ownership-boundary invariant
  // distinguish unavoidable lead work from non-lead probe work.
  static inline int64_t conjScoredLeadFreqDecodes = 0;
  // MaxScore non-essential sweep economics. Counter writes are aggregate-only:
  // candidate-sized batches are added at call boundaries, never from the
  // per-candidate loops. The generic applyToCandidates totals let the
  // measurement harness reconcile the per-level MaxScore accounting.
  static inline int64_t applyToCandidatesCalls = 0;
  static inline int64_t applyToCandidatesCandidates = 0;
  static inline int64_t applyToCandidatesAdvances = 0;
  static inline int64_t applyToCandidatesMatches = 0;
  static inline int64_t applyToCandidatesWordProbeBegins = 0;
  static inline int64_t applyToCandidatesPlainAdvanceFallbacks = 0;
  static inline int64_t maxScoreSweepCalls = 0;
  static inline int64_t maxScoreSweepEntryCandidates = 0;
  static inline int64_t maxScoreProbeCandidates = 0;
  static inline int64_t maxScoreRequiredProbeCandidates = 0;
  static inline int64_t maxScoreOptionalProbeCandidates = 0;
  static inline int64_t maxScoreRequiredMatches = 0;
  static inline int64_t maxScoreOptionalMatches = 0;
  static inline int64_t maxScoreCompactionInput = 0;
  static inline int64_t maxScoreCompactionKept = 0;
  static inline int64_t maxScoreFinalCompactionInput = 0;
  static inline int64_t maxScoreFinalCompactionKept = 0;
  static inline std::array<int64_t, MAX_SWEEP_LEVELS> maxScoreProbeCandidatesByLevel{};
  static inline std::array<int64_t, MAX_SWEEP_LEVELS> maxScoreAdvancesByLevel{};
  static inline std::array<int64_t, MAX_SWEEP_LEVELS> maxScoreMatchesByLevel{};
  static inline std::array<int64_t, MAX_SWEEP_LEVELS> maxScoreCompactionInputByLevel{};
  static inline std::array<int64_t, MAX_SWEEP_LEVELS> maxScoreCompactionKeptByLevel{};
  // Dictionary terms examined for the corrections of typed words (Spellings).
  static inline int64_t typoTermsExamined = 0;
  static inline int64_t typoPairSampleDocs = 0;  // documents in blocks read to sample neighboring words
  static inline int64_t quoteListsRead = 0;      // of the words that end an open quote, again for each span
  static inline int64_t pinSpliceProbes = 0;     // ranked rows checked for replacement
  static inline int64_t quoteCheckLiteralLists{};
  static inline int64_t quoteCheckRowDocs{};
  static inline int64_t quoteCheckTextDocs{};
  static inline int64_t quoteCheckPostingDocs{};
  static inline size_t pairPositionsHeld = 0;  // the most owed positions held in one batch
  // Documents scored by each reading of typed words that all have to match.
  static inline std::array<int64_t, 3> typoDocsByReading{};
  static inline int64_t typoDocsPassedOver{};
  static inline int64_t typoCeilingCuts{};      // of those, by the lengths and codes of a factor
  static inline int64_t typoFactorCuts{};       // of those, by the factor alone
  static inline int64_t typoCeilingRuns{};      // windows they were cut from that were read in several runs
  static inline int64_t typoDocsScored{};       // by any reading, for a list or its front
  static inline int64_t proximityPositionDocs{};
  static inline int64_t proximityTextCuts{};
  static inline int64_t proximityFactCuts{};
  static inline int64_t proximitySingletonProofs{};
  static inline int64_t proximityEssentialCuts{};
  static inline int64_t proximityUnionWalks{};
  static inline int64_t proximityUnionPostings{};
  static inline int64_t proximityTexts{};       // documents read from their stored text
  static inline int64_t proximityTextListsRead{};
  static inline int64_t proximityAnalysisMismatch{};  // segment fields rejected before reading text
  static inline int64_t proximityOtherTexts{};  // stored texts with other words than the postings
  static inline int64_t typoFrontDocsScored{};  // for the front of a list alone

  static void reset() {
    typoTermsExamined = typoPairSampleDocs = quoteListsRead = 0;
    pinSpliceProbes = 0;
    quoteCheckLiteralLists = quoteCheckRowDocs = quoteCheckTextDocs = quoteCheckPostingDocs = 0;
    pairPositionsHeld = 0;
    typoDocsByReading = {};
    typoDocsPassedOver = typoCeilingCuts = typoFactorCuts = typoCeilingRuns = 0;
    typoDocsScored = typoFrontDocsScored = 0;
    proximityPositionDocs = proximityTextCuts = proximityFactCuts = proximitySingletonProofs = 0;
    proximityEssentialCuts = proximityUnionWalks = proximityUnionPostings = proximityTexts = 0;
    proximityTextListsRead = 0;
    proximityAnalysisMismatch = proximityOtherTexts = 0;
    rowOperationRows = rowOperationLeafPlans = 0;
    docBlocksDecoded = 0;
    catalogVisits = 0;
    segmentMaskWords = 0;
    proofMemoEntries = proofFrames = 0;
    booleanDescriptions = 0;
    termDictionarySeeks = 0;
    collapseDocsVisited = 0;
    ownershipReverseReads = 0;
    joinChildSuppliers = 0;
    joinBoundaryPointFamilies = 0;
    joinBoundaryRuns = 0;
    joinCandidatesVisited = 0;
    collapseRemapProbes = 0;
    tfreqBlocksDecoded = 0;
    l0HeaderSteps = 0;
    l0CheckpointJumps = 0;
    l1GroupSteps = 0;
    groupTableConsults = 0;
    advanceCalls = 0;
    posSeeks = 0;
    conjRangeEvals = 0;
    conjRangeSkips = 0;
    wandAdvancePrunes = 0;
    wandCandidatePrunes = 0;
    conjEvalBackoffs = 0;
    boundedVerifies = 0;
    posBlocksSkipped = 0;
    posBlocksDecoded = 0;
    phraseBoundRejects = 0;
    phraseVerifies = 0;
    phraseCompetitiveColdLookups = 0;
    phraseImpactBlocksSkipped = 0;
    shallowCacheHits = 0;
    shallowCursorMoves = 0;
    impactGroupBoundCalls = 0;
    impactGroupBoundNoL0 = 0;
    impactGroupShallowAnswers = 0;
    impactRefinesTriggered = 0;
    impactGroupHeaderParses = 0;
    impactL0GroupParses = 0;
    impactL0GroupParseScratchSpills = 0;
    impactCompetitiveColdLookups = 0;
    impactCertificateInvalidations = 0;
    impactCertificateSurvivedRises = 0;
    maxScoreOuterWindows = 0;
    maxScoreInnerWindows = 0;
    maxScoreOuterWindowRefines = 0;
    maxScoreSetupFallbackBlockBounds = 0;
    maxScoreSweepWindows = 0;
    maxScoreRequiredSweeps = 0;
    maxScoreBufferCompactions = 0;
    maxScoreDirectFills = 0;
    maxScoreDeadOuterJumps = 0;
    maxScoreAnchorJumps = 0;
    maxScoreTop2Conversions = 0;
    maxScorePartitionLatchReuses = 0;
    maxScorePartitionLatchBreaks = 0;
    maxScoreThresholdRefreshes = 0;
    maxScoreHalfWindowClips = 0;
    maxScoreExactConstantPartitions = 0;
    maxScoreRequiredIntersectionWindows = 0;
    maxScoreRequiredIntersectionBitsetWindows = 0;
    maxScoreRequiredIntersectionLeapfrogAdvances = 0;
    maxScoreRequiredIntersectionDocs = 0;
    mandOptWindowSkips = 0;
    mandOptConjunctionWindows = 0;
    mandOptWindowEvals = 0;
    mandOptOptionalVerifies = 0;
    mandOptBulkWindows = 0;
    mandOptBulkWindowSkips = 0;
    mandOptBulkSweeps = 0;
    mandOptBulkCompactions = 0;
    mandOptBulkOptDrivenWindows = 0;
    mandOptBulkScalarFillFallbacks = 0;
    rescoreWindowDocs = 0;
    rescoreRawDocs = 0;
    rescoreZoneProbes = 0;
    minScoreBulkWindows = 0;
    minScoreChecks = 0;
    scoreBlockArrayWindows = 0;
    scoreBlockProbeWindows = 0;
    termArrayLeadWindows = 0;
    termPostingsLeadWindows = 0;
    countBulkFillCalls = 0;
    countBulkFillBlocks = 0;
    countBulkFillDocs = 0;
    countBulkFillContiguousBlocks = 0;
    countBulkFillWordBlocks = 0;
    conjDenseCountWindows = 0;
    negatedCountWindows = 0;
    negatedCountExclFills = 0;
    bulkExclusionEngagements = 0;
    bulkExclusionWindows = 0;
    bulkExclusionFills = 0;
    bulkExclusionDisabledFallbacks = 0;
    bulkExclusionShapeFallbacks = 0;
    bulkExclusionPositiveSegmentFallbacks = 0;
    bulkExclusionUnsupportedFallbacks = 0;
    phraseExclusionWindowAdmits = 0;
    phraseExclusionWindowRejects = 0;
    prohibitedCachePullHits = 0;
    prohibitedCachePullBuilds = 0;
    prohibitedCachePullBypasses = 0;
    prohibitedCachePullRoutingBypasses = 0;
    prohibitedCacheDenseCountHits = 0;
    prohibitedCacheDenseCountBuilds = 0;
    prohibitedCacheDenseCountBypasses = 0;
    prohibitedCacheDenseCountRoutingBypasses = 0;
    prohibitedCacheMaxScoreHits = 0;
    prohibitedCacheMaxScoreBuilds = 0;
    prohibitedCacheMaxScoreBypasses = 0;
    prohibitedCacheMaxScoreRoutingBypasses = 0;
    prohibitedCacheCandidateHits = 0;
    prohibitedCacheCandidateBuilds = 0;
    prohibitedCacheCandidateBypasses = 0;
    prohibitedCacheCandidateRoutingBypasses = 0;
    conjDenseMatchWindows = 0;
    conjDenseScoredWindows = 0;
    conjDenseScoredAdmits = 0;
    conjDenseScoredLatchBacks = 0;
    conjDenseScoredDensityRejects = 0;
    conjDenseScoredCostRejects = 0;
    conjDenseScoredFilterRejects = 0;
    conjExactScoredBoundsBypasses = 0;
    conjExactDirectApproxEngagements = 0;
    conjSourceGroupedVerifiers = 0;
    conjDirectDenseEngagements = 0;
    conjDisjGroupCountWindows = 0;
    conjDisjGroupScoreWindows = 0;
    disjConjGroupCountWindows = 0;
    disjCountIdentityEngagements = 0;
    disjCountIdentityDeleteFallbacks = 0;
    disjCountIdentityFilterFallbacks = 0;
    disjCountIdentityDomainOutputFallbacks = 0;
    disjCountIdentityNonTermFallbacks = 0;
    disjCountIdentityMinMatchFallbacks = 0;
    disjCountIdentityRequiredFallbacks = 0;
    disjCountIdentityProhibitedFallbacks = 0;
    disjCountIdentityProfitabilityFallbacks = 0;
    filteredDisjBatchEngagements = 0;
    filteredDisjBatchPostingsFeedEngagements = 0;
    filteredDisjBatchCountWindows = 0;
    filteredDisjBatchScoreWindows = 0;
    filteredDisjBatchMatchWindows = 0;
    filteredDisjBatchDensityFallbacks = 0;
    filteredDisjBatchUnsupportedFilterFeedFallbacks = 0;
    filteredDisjBatchNonTermFallbacks = 0;
    filteredConjBatchEngagements = 0;
    filteredConjBatchMultiTermEngagements = 0;
    filteredConjBatchPostingsFeedEngagements = 0;
    filteredConjBatchCountWindows = 0;
    filteredConjBatchScoreWindows = 0;
    filteredCountCandidateAdmits = 0;
    filteredCountCandidateDenseLatchBacks = 0;
    exactTermCountEngagements = 0;
    exactTermCountBatches = 0;
    candidateTermFeedEngagements = 0;
    conjTermLeadFirstFillLeapfrogs = 0;
    exactFilteredMandOptCompositions = 0;
    exactCountTopKCompositions = 0;
    exactCountTopKProfitabilityRejects = 0;
    exactCountTopKSparseFilterSinglePassRejects = 0;
    exactCountTopKBulkFallbacks = 0;
    boundedCountSegments = 0;
    boundedCountStops = 0;
    bulkBuiltThenRejected = 0;
    bulkBuiltThenRejectedWrapperRoute = 0;
    bulkBuiltThenRejectedMandOptTwoPhase = 0;
    bulkBuiltThenRejectedMaxScoreProhibited = 0;
    bulkBuiltThenRejectedFilterAttach = 0;
    bulkBuiltThenRejectedFilteredDisj = 0;
    bulkBuiltThenRejectedExactMandOpt = 0;
    bulkBuiltThenRejectedFilteredScored = 0;
    bulkBuiltThenRejectedFilterOnly = 0;
    bulkBuiltThenRejectedSortMatchWindow = 0;
    bulkBuiltThenRejectedExactComposition = 0;
    conjPlanUnknownIsland = 0;
    conjPlanUnknownIslandMultiTerm = 0;
    conjPlanUnknownIslandPhrase = 0;
    conjPlanUnknownIslandNumericGeo = 0;
    conjPlanUnknownIslandOther = 0;
    multitermExpansions = 0;
    multitermUnionBuilds = 0;
    multitermOrdinalVerifies = 0;
    prefixProofDocs = 0;
    sparseFilteredTopKReroutes = 0;
    sparseFilteredTopKUnionReroutes = 0;
    sparseFilteredTopKDensityRejects = 0;
    sparseFilteredTopKShapeRejects = 0;
    selectionRefinersElided = 0;
    selectionValueFiltersPlanned = 0;
    selectionLogicalFiltersPlanned = 0;
    selectionUnionCompositions = 0;
    ownedFilterMaterializations = 0;
    ownedFilterServes = 0;
    conjCountFallbacks = 0;
    conjMatchFallbacks = 0;
    bulkDomainWindowsFed = 0;
    constantPullDomainCollections = 0;
    constantWindowCaptures = 0;
    constantLimitOnlyCollections = 0;
    constantSettledSegments = 0;
    fieldSortBlocksSkipped = 0;
    fieldSortCandidateActivations = 0;
    fieldSortCandidateTerminations = 0;
    fieldSortCandidateProbes = 0;
    fieldSortCandidateDocFreqs = 0;
    fieldSortBulkCollections = 0;
    fieldSortWarmupRanges = 0;
    fieldSortCompetitiveRanges = 0;
    fieldSortExternalApproxActivations = 0;
    fieldSortExternalApproxCandidates = 0;
    fieldSortExternalApproxDomainRejects = 0;
    fieldSortExternalApproxVerifications = 0;
    fieldSortExternalApproxBoundRejects = 0;
    fieldSortDocsGathered = 0;
    fieldSortGatherAtLastAdmission = 0;
    fieldSortIrreducibleBlocks = 0;
    fieldSortRequiredBlocks = 0;
    fieldSortLeavesSkipped = 0;
    fieldSortIrreducibleLeaves = 0;
    fieldSortRequiredLeaves = 0;
    fieldSortBestFirstActivations = 0;
    fieldSortBestFirstLeaves = 0;
    fieldSortBestFirstTerminations = 0;
    fieldSortBestFirstFallbacks = 0;
    fieldSortDocOrderSweeps = 0;
    fieldSortSweepLeaves = 0;
    fieldSortDomainScans = 0;
    fieldSortWalkHandOffs = 0;
    fieldSortRangeDomains = 0;
    fieldSortSeededActivations = 0;
    fieldSortSeedLeaves = 0;
    fieldSortSeedClassifiedOut = 0;
    fieldSortSeedFillAborts = 0;
    fieldSortSeedRounds = 0;
    fieldSortSeedPass2Skips = 0;
    fieldSortSeedWindowActivations = 0;
    fieldSortSeedWindows = 0;
    fieldSortSeedWindowPullActivations = 0;
    fieldSortSeedWindowRounds = 0;
    fieldSortPrunerTerminations = 0;
    fieldSortPrunerShortHeapRanges = 0;
    filterDocSetIdentityCollections = 0;
    exactDomainDocSetCollections = 0;
    exactDomainStreamFallbacks = 0;
    wholeCountHits = 0;
    wholeCountBuilds = 0;
    wholeCountBypasses = 0;
    wholeCountConstant = 0;
    wholeCountFallbackSuppliers = 0;
    cacheFirstMembershipWeightSkips = 0;
    cacheFirstExactDomainWeightSkips = 0;
    cacheFirstTopKCountWeightSkips = 0;
    cacheFirstConstantTopKWeightSkips = 0;
    cacheFirstTopKRankingWeights = 0;
    cacheFirstFieldSortWeightSkips = 0;
    queryContextsCreated = 0;
    termSourceSelectionSweeps = 0;
    termReadProjections = 0;
    termReadBatches = 0;
    termScanIntervalComparisons = 0;
    termScanBindings = 0;
    termCoverFloors = 0;
    termCoverPieces = 0;
    termReadRounds = 0;
    termWindowSegments = 0;
    termWindowGroups = 0;
    cacheFirstQueryContextsOmitted = 0;
    wholeTopKCountHits = 0;
    wholeTopKCountBuilds = 0;
    wholeTopKCountBypasses = 0;
    wholeTopKCountConstant = 0;
    wholeTopKCountFallbackSuppliers = 0;
    wholeTopKCountLocalCounts = 0;
    forcedExactCountTopKCompositions = 0;
    provedDensityCompositions = 0;
    canonicalCountFactsRecorded = 0;
    canonicalCountFactsRead = 0;
    provedDensityCompositionCertificateRejects = 0;
    exactCountTopKCountSuppliers = 0;
    forcedExactCountTopKCertificateRejects = 0;
    forcedExactCountTopKCapabilityRejects = 0;
    scalarCountConstants = 0;
    scalarCountWindows = 0;
    scalarCountPulls = 0;
    wholeMembershipCardinalityCounts = 0;
    wholeFieldSortHits = 0;
    wholeFieldSortBuilds = 0;
    wholeFieldSortBypasses = 0;
    wholeFieldSortConstant = 0;
    wholeFieldSortFallbackSuppliers = 0;
    wholeFieldSortBestFirstActivations = 0;
    wholeFieldSortLadderFallbacks = 0;
    numericPredicateSparseVerifyArms = 0;
    numericPredicateComplementArms = 0;
    numericPredicatePointsArms = 0;
    numericPredicatePostingsArms = 0;
    numericPredicatePostingsTerms = 0;
    numericPredicateZoneArms = 0;
    numericPredicateScanArms = 0;
    numericPredicateClassifiedBlocks = 0;
    numericPredicateProofIndexes = 0;
    numericPartRounds = 0;
    existsPartRounds = 0;
    pointPartRounds = 0;
    rangeFacetPointsArms = 0;
    rangeExtremePointsArms = 0;
    rangeFacetZoneRuns = 0;
    rangeFacetZoneDomainRuns = 0;
    bkdPrefixScanDocs = 0;
    geoBKDArms = 0;
    geoScanArms = 0;
    geoSparseVerifyArms = 0;
    rangeFieldBKDArms = 0;
    rangeFieldScanArms = 0;
    rangeFieldSparseVerifyArms = 0;
    rangeFieldLeavesSkipped = 0;
    rangeFieldLeavesAccepted = 0;
    docsOnlyFreqBlocksSkipped = 0;
    docsOnlyWordProbeAdvances = 0;
    scoredWordProbeAdvances = 0;
    scoredProbeAdvances = 0;
    scoredProbeSurvivorBlocks = 0;
    scoredProbeFreqDecodes = 0;
    scoredProbeWordExpansions = 0;
    conjScoredLeadFreqDecodes = 0;
    applyToCandidatesCalls = 0;
    applyToCandidatesCandidates = 0;
    applyToCandidatesAdvances = 0;
    applyToCandidatesMatches = 0;
    applyToCandidatesWordProbeBegins = 0;
    applyToCandidatesPlainAdvanceFallbacks = 0;
    maxScoreSweepCalls = 0;
    maxScoreSweepEntryCandidates = 0;
    maxScoreProbeCandidates = 0;
    maxScoreRequiredProbeCandidates = 0;
    maxScoreOptionalProbeCandidates = 0;
    maxScoreRequiredMatches = 0;
    maxScoreOptionalMatches = 0;
    maxScoreCompactionInput = 0;
    maxScoreCompactionKept = 0;
    maxScoreFinalCompactionInput = 0;
    maxScoreFinalCompactionKept = 0;
    maxScoreProbeCandidatesByLevel.fill(0);
    maxScoreAdvancesByLevel.fill(0);
    maxScoreMatchesByLevel.fill(0);
    maxScoreCompactionInputByLevel.fill(0);
    maxScoreCompactionKeptByLevel.fill(0);
  }
};

inline void skipCount(int64_t& counter) {
  if (SkipStats::enabled) {
    counter++;
  }
}

// RAII enable+reset for a measurement scope; restores the previous enabled
// state (single-threaded harness use only, like the counters themselves).
class SkipStatsScope {
  bool saved;

public:
  SkipStatsScope() : saved(SkipStats::enabled) {
    SkipStats::enabled = true;
    SkipStats::reset();
  }
  ~SkipStatsScope() { SkipStats::enabled = saved; }
};

} // namespace luxir
