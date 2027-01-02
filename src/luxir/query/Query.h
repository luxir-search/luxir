// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cstring>
#include <exception>
#include <functional>
#include <cstdint>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>
#include <luxir/util/heap.h>
#include "luxir/api/luxir_types.hpp"
#include "luxir/util/MemPool.h"
#include "ExecutionWarnings.h"
#include "MultiTermBudget.h"
#include "SegmentMask.h"
#include "ExecutionProfile.h"
#include "Warnings.h"
#include "luxir/util/proto.h"
#include "luxir/util/StrRef.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/search/DocSet.h"
#include "luxir/search/FilterCache.h"
#include "luxir/search/FilterKey.h"
#include "luxir/search/Similarity.h"
#include "QueryVisitor.h"
#include "TermFactsCache.h"

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>
#include <boost/unordered/unordered_node_map.hpp>
#include <google/protobuf/arena.h>

namespace luxir {

class CatalogSummaryView;
class QueryPruning;
class ReadDeclarer;
class TermHeadsSearch;
class WordRowsSearch;
class ColumnCodesSearch;

class FanoutScope;
class DocSet;
class DocSetBuilder;
class WindowFilter;
struct CombinedNormTables;

enum class QueryKind : uint8_t {
  TERM = 1,
  PHRASE,
  BOOLEAN,
  BOOST,
  CONSTANT_SCORE,
  FORCE_PREPARE,
  FUZZY,
  NUMERIC_PREDICATE,
  KNN,
  AUTOMATON,
  PREFIX,
  TERM_RANGE,
  TERM_IN_SET,
  EXISTS,
  GEO_BOX,
  GEO_DISTANCE,
  GEO_POLYGON,
  ALL,
  NONE,
  RESCORE,
  RANGE_FIELD,
  MIN_SCORE,
  COMBINED_FIELDS,
  DIS_MAX,
  // Every query a plugin query type builds (QueryRegistry). Shape questions
  // get the conservative answers, as for TEST.
  PLUGIN,
  TO_PARENT,
  PHRASE_PREFIX,
  TYPO,
  FIRST_FOUND,
  TEST,
};

static_assert((uint8_t)QueryKind::TEST
              < (uint8_t)FilterKeyTag::BOOLEAN_MANDATORY);

enum class PreparedDomainDependence : uint8_t {
  // Prepared output is the canonical result of the query and may be
  // published under the query's segment/core-stable filter key.
  QUERY_CANONICAL = 0,
  // Prepared output is exact only for the canonical live domain of one
  // reader version. It belongs in the reader-stable cache lane.
  CANONICAL_READER_DOMAIN = 1,
  // Prepared output depends on the arbitrary PrepareContext domain and is
  // request-local unless a separate key names that domain.
  PREPARE_DOMAIN = 2
};

struct ScoreBounds {
  float lo = -std::numeric_limits<float>::infinity();
  float hi = std::numeric_limits<float>::infinity();

  static ScoreBounds unknown() { return {}; }
  static ScoreBounds exact(float value) { return {value, value}; }
  static ScoreBounds nonNegative(float hi) { return {0.0f, hi}; }
};

// What a bulk scorer that takes one tells of the matches in its windows, those included
// that it passes over as they cannot be among the first hits.
struct MatchTally {
  int64_t enough = -1;               // count all matches, until there are more than so many
  DocSetBuilder* domain = nullptr;   // gets all of them, where they are counted
  int64_t matches = 0;
  int64_t complete = 0;              // of the first enough ones, those with all words of the query, where some may lack any

  bool counts() const { return matches <= enough; }
};

struct ScoreWindow {
  int32_t min = 0;
  int32_t max = 0;
  int32_t size = 0;
  std::span<int32_t> docs = {};
  std::span<float> scores = {};
  // Set by a bulk scorer that supports exact candidate scoring when every
  // score in the window is the sum its scoreCandidatesExact would produce, so
  // rescoring cannot change it. The caller clears it before each call.
  bool canonicalScores = false;
};

// Supplies an inclusive floor in the producer's score units for each document
// in an increasing batch of verified matches. False leaves the window floor in use.
struct ScoreFloorProvider {
  virtual bool floors(std::span<const int32_t> docs, std::span<float> out) = 0;

  // A bound of the factor that the parent multiplies scores with, without
  // reading what the factor reads: the product of what each of these has for
  // the code of a document.
  struct Coded {
    const uint8_t* byDoc;
    std::array<float, 256> highest;
  };
  virtual bool hasCeilings() const { return false; }
  // Worked out by the first call.
  virtual std::span<const Coded> ceilings() { return {}; }
  // What a score times its factor needs, inclusive. Not positive: nothing.
  virtual float floor() const { return 0.0f; }
};

// NOTE: no virtual destructor, so subclasses should not be owned or deleted through this type.
class BulkScorer {
public:
  // Supply the requested result depth and whether competitive pruning is
  // available before scored collection starts. Most scorers do not need it;
  // admission policies that choose between exhaustive and competitive
  // execution should use this explicit seam rather than infer either signal
  // from the evolving competitive threshold.
  virtual void setTopKDepth(int32_t topK, bool allowPruning) {
    unused(topK, allowPruning);
  }

  // The consumer decides near ties by exact scores, or lets no clause be left
  // out. Then windows may add their clauses in the order that is fastest, if
  // that moves no sum by more than the consumer's margin. A wrapper that
  // decides by the sums it gets does not pass this on.
  virtual void allowAnySumOrder() {}

  virtual bool willCountDense() const {
    return false;
  }

  virtual bool supportsMatchWindows() const {
    return false;
  }

  // True when scoreCandidatesExact can rescore an increasing batch of known
  // matches in the exhaustive path's canonical accumulation order.
  virtual bool supportsExactCandidateScoring() const {
    return false;
  }

  // True when every window's scores are the canonical ones, whichever clauses
  // its threshold leaves out: no order of adding them rounds.
  virtual bool scoresInAnyOrder() const {
    return false;
  }

  // Append this scorer's remaining exact docs directly to a builder when it
  // has a docs-only block stream. Returns false without consuming anything
  // when the scorer does not support that protocol.
  virtual bool appendDocs(DocSetBuilder& builder) {
    unused(builder);
    return false;
  }

  virtual void scoreCandidatesExact(std::span<int32_t> docs,
                                    std::span<float> scores) {
    unused(docs, scores);
    assert(false);
  }

  // Attach a lazy, window-local filter to scored execution. The filter is
  // prepared by the bulk scorer only after it has selected the final
  // production-window bounds. Unsupported bulk scorers reject the attach.
  // A late attachment expands the executing graph: before repositioning,
  // the caller must AND the filter's child-plan capabilities with the bulk
  // plan's answer. An earlier YES alone does not cover the new filter.
  virtual bool attachWindowFilter(WindowFilter* filter) {
    unused(filter);
    return false;
  }

  // Advise a scored window producer where the caller wants to reconsider its work.
  // A window may go past doc or be empty. Every call still makes progress.
  virtual void pauseAt(int32_t doc) { unused(doc); }

  // Count the matches of the windows that scoreNextWindow goes through in a tally: see
  // Weight::tallies(). The windows then end where they are counted to.
  virtual bool attachTally(MatchTally* tally) {
    unused(tally);
    return false;
  }

  // A producer may test these floors during pricing, after recording membership.
  // It still emits canonical scores in its own units.
  virtual void attachScoreFloors(ScoreFloorProvider* provider) { unused(provider); }

  // Produce the next window of verified competitive candidates in [min, max),
  // intersected with filter (null = all), filtered by minCompetitiveScore.
  // Returns the docid to resume from (first window not produced), or PostingsReader::END.
  // The spans in out are valid until the next call.
  virtual int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min, int32_t max,
                                  float minCompetitiveScore) = 0;

  // Emit the matching docs of the next window in [min, max), intersected
  // with filter, without scores (out.scores contents are unspecified).
  // Exhaustive like countNextWindow: there is no competitive threshold.
  // Returns the resume docid under the same contract as scoreNextWindow,
  // with one addition all window entry points share: END from a request
  // whose max is below maxDoc only means the bound was reached - it is NOT
  // an exhaustion latch, and the caller may keep issuing later bounded
  // requests (which must return empty windows once the underlying stream is
  // truly exhausted). Only an unbounded request's END means exhaustion.
  // A lookahead resume beyond max has the same bounded continuation rule:
  // the next range may begin at max. Within a range, honor the returned
  // resume; across ranges, the forward frontier is min(resume, previous max).
  // From call to call neither min nor max goes back. A producer that opts in
  // may accept a smaller max on a scored call when min is at or beyond the
  // consumed frontier. It retains lookahead beyond max for later calls.
  // Reposition-capable membership producers bound exact verification to
  // [min, max), including their children and attached window filters. An
  // approximation may navigate beyond max without verifying that document.
  virtual int32_t matchNextWindow(ScoreWindow& out, DocSet* filter,
                                  int32_t min, int32_t max) {
    return scoreNextWindow(out, filter, min, max,
                           std::numeric_limits<float>::lowest());
  }

  // Count (rather than emit) the matches of the next window in [min, max),
  // intersected with filter. Adds to count and returns the resume docid like
  // scoreNextWindow. Exhaustive by definition - no competitive threshold.
  // The default delegates to scoreNextWindow; subclasses override when they
  // can count cheaper than they can emit (no scores, no doc materialization).
  virtual int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                                  DocSet* filter, int32_t min, int32_t max) {
    ScoreWindow window;
    int32_t next = scoreNextWindow(window, filter, min, max,
                                   std::numeric_limits<float>::lowest());
    if (domainOut != nullptr) {
      skipCount(SkipStats::bulkDomainWindowsFed);
      for (int32_t i = 0; i < window.size; i++) {
        domainOut->add(window.docs[(size_t) i]);
      }
    }
    count += window.size;
    return next;
  }

  // Cold, one-way handoff from an exhaustive scored prefix to membership
  // windows. Preserves position; it cannot recover competitively pruned docs.
  // Fresh membership products and repositioned products need no handoff.
  [[gnu::cold]] virtual void prepareMembership() {}

  // Cold boundary between forward-only traversals. Invalidates prior output
  // and resume points; subsequent windows start at min >= target. Only call
  // when the resolved plan (including attached filters) supports reposition.
  // Thresholds and adaptive state start fresh; immutable caches survive.
  [[gnu::cold]] virtual void reposition(int32_t target) {
    unused(target);
    assert(false);
    std::unreachable();
  }
};

// Overview
// ========
// Query construction and segment execution are separated by an explicit plan:
//
//   Query
//     -> createWeight(): per-query, cross-segment state for one IndexReader;
//        Boolean normalization and flattening happen here.
//     -> optional Weight::prepare(): domain-aware whole-index work returning an
//        immutable PreparedWeight. Weight and PreparedWeight are SegmentSources.
//     -> SegmentSource::scorerSupplier(): temporary per-segment planning state.
//     -> ScorerSupplier::resolve(PlanContext{Demand{candidates, span, horizon},
//                                            controls}): select one scorer arm.
//     -> ScorerPlan: segment-pool-owned affine token recording the arm's shape,
//        cost, demand, and construction state. A parent may retain child plans;
//        one of build(), buildIndependent(), or buildDocsOnly() consumes it and
//        produces the recorded cursor scorer or docs-only enum.
//
// Window and count consumers use planBulk(horizon, BulkScorerContext) ->
// BulkPlan. A definite BulkPlan records its capabilities and supplier-owned
// build state; buildBulk() produces the planned window producer, while
// constantCount carries an exact scalar result without constructing an
// executor. Composite plans retain the child ScorerPlans their build consumes.
//
// Scorer contains execution protocols only: exact cursor iteration, the private
// or externally driven two-phase pair, fillWindowBits(), and scoring. Capability
// selection and product construction belong to plans, not built scorers.
//
// Planning doctrine:
//   - A route describes capability.
//   - ExecutionUse declares the consumption horizon.
//   - Exposure is priced in the consumer's unit: candidates for candidate
//     probes, span for window fills.
//   - UNKNOWN is always legal; a falsely definite answer never is.
//   - Decisions are recorded in plans, not predicted beside construction.
//
// createWeight() runs single-threaded before search tasks are dispatched. It may
// populate Query::Context caches and allocate from Context::pool. prepare(),
// scorerSupplier(), resolve(), and plan construction may run on worker threads;
// they may read that immutable state but MUST NOT mutate Context or allocate
// from Context::pool. Their scratch and products belong to local, thread-local,
// prepared-result, or per-segment storage as appropriate.
//
// Domain: the per-segment DocSet a query is restricted to (liveDocs from RootOp,
// intersected with any filter clauses).  PrepareContext carries the per-segment
// domains so a prepared weight can pre-filter its whole-index work; search ops
// and materializers also intersect scorer output with the active domain.
//
// Scorer iteration: next()/advance(target) walk docs in increasing docId order,
// returning PostingsReader::END when exhausted. advance(target) is strict: target
// must be greater than docId(), and the scorer advances to the first doc >=
// target. A compound scorer must guard sub-scorers that may already be on target:
// `if (sub.docId() < target) sub.advance(target)` (see ConjunctionScorer,
// MandOptScorer).
//
// Once a scorer returns END, calling next() or advance() on it again is undefined
// behavior (Lucene's DocIdSetIterator contract): callers latch on END and stop.
// Because END == INT_MAX the strict-advance guard above doubles as that latch for
// advance() (END is never < target, so an exhausted sub is simply never re-advanced);
// next() asserts it has not been re-polled where the exhausted state is cheap to test.
//

/// A map from KeyType to a vector of pointers to ValType.
/// The map internals, the vector, and the instances of ValType are all pool allocated.
/// The pointers to ValType are unique_ptr with a custom deleter that only calls the destructor.
template <typename KeyType, typename ValType>
class PoolMapVec {
public:
  using key_type = KeyType;
  using value_type = ValType;
  using valptr = u_ptr<value_type>;
  using vec_type = std::vector<valptr, MemPool::allocator<valptr>>;
  using mapped_type = vec_type;
  using pair_type = std::pair<const key_type, vec_type>;
  using map_type = boost::unordered_node_map<key_type, vec_type, PackedTermHash, PackedTermEqual, MemPool::allocator<pair_type>>;
  // Using a node-based map in a pool will lead to less memory wasted if the map is resized.


  MemPool& pool;
  map_type map;

  PoolMapVec(MemPool& pool, size_t initialMapSize) : pool(pool), map(initialMapSize, pool.getAllocator()) {}

  vec_type& insertOrGet(const key_type& key) {
    return map.try_emplace(key, pool.getAllocator()).first->second;
  }
};

// NOTE: no virtual destructor, so subclasses of Query should be made trivially destructible
// Scored TOP_k filter routing crossover, shared by the boolean window-mask
// gate and the filter cache's scored-route gate: below maxDoc/this the pull
// side (filter leads) wins. Mask viability tracks FILTER DENSITY - the rate
// accepted docs surface is the rate the collector floor rises - so a very
// sparse filter starves theta and degenerates the mask toward an unpruned
// scan, while a denser filter lets the mask keep MaxScore's pruning.
// MEASURED CROSSOVER (5M corpus, full 1,010-query set, pull vs forced mask,
// luxir/lucene at TOP_10/TOP_100, zero count mismatches between routes):
//   1.99%  pull 1.80/1.85   mask 0.85/0.91   -> mask
//   0.99%  pull 1.70/1.61   mask 0.89/0.97   -> mask
//   0.50%  pull 1.44/1.24   mask 0.94/1.03   -> mask
//   0.20%  pull 0.94/0.90   mask 1.03/1.22   -> pull
//   0.02%  pull 0.44/0.50   mask 1.36/1.82   -> pull
// 256 puts the threshold at 0.39% (maxDoc/256), so every measured point lands
// on its winning side. The previous value 32 (3.1%) left the whole 0.4-3%
// band on pull, where it lost up to 1.85x overall and 2.98x on unions.
inline constexpr int64_t kMaskFilterDensityInverse = 256;

inline bool filterDensityBelow(int64_t cost, int32_t maxDoc,
                                int64_t densityInverse) noexcept {
  assert(cost >= 0);
  assert(maxDoc >= 0);
  assert(densityInverse > 0);
  return maxDoc > 0 && cost <= ((int64_t) maxDoc - 1) / densityInverse;
}

class Query {
protected:
  const QueryKind kind;

  explicit Query(QueryKind kind) : kind(kind) {}
  Query() = delete;
  // Queries live in pools (MemPool::make needs them trivially destructible),
  // so the destructor is non-virtual; protecting it rejects delete via Query*.
  ~Query() = default;

private:
  enum class Preparation : uint8_t { UNKNOWN, UNNEEDED, REQUIRED };
  // Conservative result for this fixed subtree, independent of the planning
  // context and weight flags. Every successful validateLogical overwrites it.
  mutable Preparation preparation = Preparation::UNKNOWN;
  // Planning this subtree adds no warning to the request. Logical validation
  // passes it on to every query below.
  mutable bool quiet = false;
  // Structural hash, computed once by hash(). Only planning reaches it, and
  // planning runs single-threaded per request; a default copy carries it.
  mutable uint64_t cachedHash = 0;
#ifndef NDEBUG
  // Set on nodes the planner creates after logical validation (merged
  // clauses, boost wrappers, the match-all seed) so the validation
  // assertion skips them.
  bool plannerGenerated = false;
#endif

public:
  QueryKind getKind() const { return kind; }

  // Unvalidated queries conservatively keep their real weight.
  bool mayRequirePreparation() const noexcept {
    return preparation != Preparation::UNNEEDED;
  }

  // Predicates recover structural membership segmentwise. Selection queries
  // choose a window and need fresh preparation over the reset's complete
  // input. Preparation/caching provenance is a separate property.
  virtual bool recoverableAsPredicate() const noexcept { return false; }

  // A ranked tally can take the filtered domain directly. Folding those filters
  // into a surrounding Boolean would hide that tally from the list.
  virtual bool prefersExternalFiltersForTally() const noexcept { return false; }

  // The same query over the documents that all of `filter` and none of
  // `prohibited` match, for a query that wants them below itself. Null leaves
  // them beside it.
  virtual Query* takeFilters(MemPool& pool, std::span<Query*> filter, std::span<Query*> prohibited) const {
    unused(pool, filter, prohibited);
    return nullptr;
  }

  // Positional prices are substantially dearer than membership.
  virtual bool hasPositionalPrices() const noexcept { return false; }

  // For what a user typed, who has not asked for warnings.
  void planQuietly() { quiet = true; }

  void markPlannerGenerated() {
#ifndef NDEBUG
    plannerGenerated = true;
#endif
  }

  class PlanningContext;
  class Context;
  class Weight;
  class Scorer;
  class ScorerPlan;
  class ScorerSupplier;
  class SegmentSource;

  struct ReadEdge {
    enum class Role {
      CHILD, FORWARD, EQUIVALENT, MANDATORY, RAW_MANDATORY, OPTIONAL, PROHIBITED, FILTER,
      MAIN, ROUTED_MEMBERSHIP, EXHAUSTIVE, COMPOSED_COUNT, COMPOSED_RANKING,
      EXACT_DOMAIN, DOMAIN_FILTER, WHOLE_MEMBERSHIP, WHOLE_RANKING, BOUNDED_COUNT, WORDS,
      MATCH_COUNTS, QUOTE_COUNT, QUOTE_LEAD
    };
    Role role;
    size_t slot;
    constexpr ReadEdge(Role role = Role::CHILD, size_t slot = 0) : role(role), slot(slot) {}
    auto operator<=>(const ReadEdge&) const = default;

    // A same-space parent already checks the intrinsic proof on these edges.
    constexpr bool inheritsProof() const noexcept {
      return role == Role::FORWARD || role == Role::EQUIVALENT || role == Role::MANDATORY ||
          role == Role::RAW_MANDATORY || role == Role::FILTER;
    }
  };

  /// Input flags for createWeight(). NEED_SCORES is propagated down the query
  /// tree and cleared for clauses whose score the parent never reads.
  static constexpr int32_t NEED_SCORES = 1;
  /// The request may skip non-competitive matches because it does not require
  /// an exact hit count. Propagated independently of NEED_SCORES.
  static constexpr int32_t ALLOW_PRUNING = 1 << 1;
  /// Internal planning flag for clauses under Boolean MUST_NOT. It lets
  /// expensive exact-fill scorers expose the window contract only to
  /// exclusion consumers, without changing positive-side execution.
  static constexpr int32_t EXCLUSION_WINDOW_FILL = 1 << 2;
  // An optional open-quote lead can use the term facts the request already has.
  static constexpr int32_t TERM_STATS_ONLY = 1 << 3;

  static int32_t membershipWeightFlags(int32_t flags) {
    return flags & ~(NEED_SCORES | ALLOW_PRUNING);
  }

  static int32_t rankingWeightFlags(int32_t flags) {
    return flags | NEED_SCORES | ALLOW_PRUNING;
  }

  static int32_t exhaustiveWeightFlags(int32_t flags) {
    return flags & ~ALLOW_PRUNING;
  }


  // Query-tree score semantics, derived before Weight creation. This is
  // intentionally separate from Weight::IS_CONSTANT_SCORING: the latter is
  // an execution trait and may depend on NEED_SCORES, while this profile
  // records whether a uniform score was implicit or explicitly requested.
  struct ScoreProfile {
    enum class Kind : uint8_t {
      VARIABLE,
      AUTO_UNIFORM,
      EXPLICIT_UNIFORM
    };

    Kind kind = Kind::VARIABLE;
    float value = 0.0f;

    static ScoreProfile variable() { return {}; }
    static ScoreProfile automatic(float value) {
      return {Kind::AUTO_UNIFORM, value};
    }
    static ScoreProfile explicitUniform(float value) {
      return {Kind::EXPLICIT_UNIFORM, value};
    }
  };

  enum class MatchState : uint8_t {
    EMPTY,
    NONEMPTY,
    UNKNOWN,
  };

  enum class UnresolvedSupplierCause : uint8_t {
    NONE,
    MULTITERM,
    PHRASE,
    NUMERIC_GEO,
    OTHER,
  };

  enum class DirectScorerKind : uint8_t {
    TERM,
    DOC_SET,
    OTHER,
    UNKNOWN,
  };

  enum class ReportedTwoPhase : uint8_t {
    YES,
    NO,
    UNKNOWN,
  };

  // Economic shape of membership production. Unlike reportedTwoPhase, this
  // survives a compound scorer that internalizes child verification behind
  // next()/advance() and therefore reports a single-phase outer protocol.
  enum class VerificationWork : uint8_t {
    PRESENT,
    PARTIAL,
    ABSENT,
    UNKNOWN,
  };

  // An inclusive range of encoded numeric column values (the column's
  // order-preserving int64 encoding: INT raw, FLOAT/DOUBLE sortable bits,
  // DATE epoch units). lo > hi is empty.
  struct ValueEnvelope {
    int64_t lo;
    int64_t hi;

    bool empty() const noexcept { return lo > hi; }

    ValueEnvelope intersect(ValueEnvelope other) const noexcept {
      return {std::max(lo, other.lo), std::min(hi, other.hi)};
    }
  };

  enum class ClauseShape : uint8_t {
    DIRECT,
    FLAT_DISJUNCTION,
    FLAT_CONJUNCTION,
    NONE,
    UNKNOWN,
  };

  enum class IndependentTermAccess : uint8_t {
    SUPPORTED,
    UNSUPPORTED,
    UNKNOWN,
  };

  enum class DocsOnlyAccess : uint8_t {
    SUPPORTED,
    UNSUPPORTED,
    UNKNOWN,
  };

  enum class DirectDocSetAccess : uint8_t {
    SUPPORTED,
    UNSUPPORTED,
    UNKNOWN,
  };

  // The consumer protocol whose exposure the supplier must price. PULL uses
  // cursor iteration; the window and candidate values declare their exact
  // bulk consumption horizon.
  enum class ExecutionUse : uint8_t {
    PULL,
    COUNT_WINDOWS,
    MATCH_WINDOWS,
    EXACT_CANDIDATE_SCORING,
    SCORED_WINDOWS,
  };

  // Supplier construction is ordinarily allowed to compose cached membership
  // with the reader/domain visible to the request. RAW_MEMBERSHIP requires
  // query membership independent of both: compound sources propagate the mode
  // and cache-backed children expose only pinned raw values.
  enum class SupplierExecutionMode : uint8_t {
    ORDINARY,
    RAW_MEMBERSHIP,
  };

  // Producers and consumers price membership work in one unit, the point
  // emission: decoding one point into a bitset, about 0.8 ns on hugin. A
  // producer quotes its arms in it (NumericPredicateQuery's and GeoQuery's
  // prices; PointsMaterialize prices materialization and verification) and a
  // consumer the work that producing would spare it (Demand::sparedWork).
  struct Demand {
    int64_t candidates = std::numeric_limits<int64_t>::max();
    int64_t span = std::numeric_limits<int64_t>::max();
    ExecutionUse horizon = ExecutionUse::PULL;
    // The candidates expected to reach this clause, or -1 when not supplied:
    // the conjunction yield of a window entry's entries ahead, a pull
    // clause's other approximations, or a filtered body's matches.
    // candidates stays the lead's opportunity count.
    double expectedCandidates = -1;
    // The share of this clause's matches whose score is asked for: what the
    // clauses beside it leave, and the exclusions.
    double scoredShare = 1;
    // The consumer's own work, in point emissions, that producing this entry
    // would spare in proportion to the candidates it rejects: siblings it
    // would align or advance and lead emissions it would skip. A verifier
    // cannot spare it, because it is confirmed after that work.
    double sparedWork = 0;
    // The consumer sees every window of the span whatever it finds there: no
    // limit and no threshold stops it early.
    bool drains = false;
    // Expected postings windows visited when another clause supplies the
    // opportunities. Negative leaves the choice to the consumer's horizon.
    float expectedWindows = -1;

    bool operator==(const Demand&) const = default;

    // Child opportunities precede sibling rejection. Scale a child's own
    // full-domain estimate by the original consumer exposure, not final K.
    // The consumer's expected candidates and spared work are full-domain too
    // and arrive within the exposure, so they scale with it.
    Demand exposedTo(int64_t expectedSpan, int32_t maxDoc) const {
      if (expectedSpan >= maxDoc) return *this;
      double fraction = (double)std::max<int64_t>(0, expectedSpan)
          / std::max(1, maxDoc);
      Demand exposed = *this;
      // The product can come out just above the span and round up past it.
      exposed.candidates = std::min((int64_t)std::ceil(std::min(candidates, (int64_t)maxDoc) * fraction),
                                    std::max<int64_t>(0, expectedSpan));
      exposed.span = std::min(span, expectedSpan);
      if (expectedCandidates >= 0) exposed.expectedCandidates = expectedCandidates * fraction;
      if (expectedWindows >= 0) exposed.expectedWindows = (float)(expectedWindows * fraction);
      exposed.sparedWork = sparedWork * fraction;
      return exposed;
    }

    static Demand fromCandidatesAndSpan(
        int64_t candidates, int64_t span,
        ExecutionUse horizon = ExecutionUse::PULL) noexcept {
      return {candidates, span, horizon};
    }

    // Convenience form for callers whose candidate and span estimates are the
    // same scalar.
    static Demand fromLeadCost(
        int64_t leadCost,
        ExecutionUse horizon = ExecutionUse::PULL) noexcept {
      return {leadCost, leadCost, horizon};
    }
  };

  // EITHER allows the supplier to select one of the two consumption protocols.
  enum class MembershipConsumption : uint8_t {
    WINDOWS,
    CANDIDATES,
    EITHER,
  };

  // Exact construction inputs, including snapshots of test controls.
  struct PlanContext {
    enum class MultiTermScorerMode : uint8_t {
      AUTO,
      FORCE_EAGER,
      FORCE_WINDOWED,
      FORCE_HEAP,
      FORCE_ORDINAL,
    };

    Demand demand;
    // Retained across nested resolution; local demand has already been priced.
    int64_t expectedSpan = std::numeric_limits<int64_t>::max();
    // See BulkScorerContext::prefixSpan.
    int64_t prefixSpan = std::numeric_limits<int64_t>::max();
    // Whether others decide with the matches how far the consumer gets: a filter
    // or another clause that picks from them, or segments that are searched at
    // the same time and count for the same limit. It can then stop long before
    // the end of the prefix.
    bool prefixUncertain = false;
    MembershipConsumption membershipConsumption = MembershipConsumption::WINDOWS;
    MultiTermScorerMode multiTermScorerMode =
        MultiTermScorerMode::AUTO;
    size_t multiTermMaxLazyStateBytes = 32u << 20;
    bool multiTermDisableDenseFillForTests = false;
    bool phraseDisableSortForTests = false;
    bool phraseDisableRepeatDedupForTests = false;
    bool phraseDisableShapesForTests = false;
    bool numericPredicateDisableShapesForTests = false;
    bool disableBooleanTwoPhaseForTests = false;
    bool disableDisjunctionTwoPhaseForTests = false;
    bool disableClauseFloorForwardingForTests = false;
    bool disableMandNotTwoPhaseForTests = false;
    bool disableFilteredUnionWandForTests = false;
    // A parent that consumes membership before testing a score bound.
    bool scoresAfterMembership = false;
    // The consumer passes over documents that lack a word (see ListStep::words), so the
    // query that knows about it may leave them out.
    bool passesLacking = false;

    bool operator==(const PlanContext&) const = default;

    static PlanContext fromLeadCost(
        int64_t leadCost,
        ExecutionUse horizon = ExecutionUse::PULL) noexcept {
      PlanContext context;
      context.demand = Demand::fromLeadCost(leadCost, horizon);
      return context;
    }
  };

  // Description of every non-null scorer produced for one build context.
  // UNKNOWN is conservative and always legal; definite answers must describe
  // the declared scorer protocols rather than an equivalent representation.
  struct ScorerShape {
    MatchState matchState = MatchState::UNKNOWN;
    DirectScorerKind directKind = DirectScorerKind::UNKNOWN;
    ReportedTwoPhase reportedTwoPhase = ReportedTwoPhase::UNKNOWN;
    ClauseShape windowFillClause = ClauseShape::UNKNOWN;
    ClauseShape termDisjunctionClause = ClauseShape::UNKNOWN;
    ClauseShape termConjunctionClause = ClauseShape::UNKNOWN;
    IndependentTermAccess independentTerm = IndependentTermAccess::UNKNOWN;
    DocsOnlyAccess docsOnly = DocsOnlyAccess::UNKNOWN;
    DirectDocSetAccess directDocSet = DirectDocSetAccess::UNKNOWN;
    MembershipConsumption membershipConsumption = MembershipConsumption::WINDOWS;
    // Point emissions (see Demand) of one two-phase check, when the arm knows
    // it. A parent choosing where verification runs prices the checks a
    // schedule adds with it.
    std::optional<double> verificationPoints = {};
    // Receiving a floor on this scorer's own score saves work, and a floor
    // that skips nothing has negligible cost. False is always conservative.
    bool competitiveFloorPays = false;
    // Both candidate-pricing calls can score verified matches behind docId().
    bool scoresVisitedCandidates = false;
    // A score costs much more than to find its match.
    bool dearScores = false;

    bool hasUnknown() const noexcept {
      return matchState == MatchState::UNKNOWN
          || directKind == DirectScorerKind::UNKNOWN
          || reportedTwoPhase == ReportedTwoPhase::UNKNOWN
          || windowFillClause == ClauseShape::UNKNOWN
          || termDisjunctionClause == ClauseShape::UNKNOWN
          || termConjunctionClause == ClauseShape::UNKNOWN
          || independentTerm == IndependentTermAccess::UNKNOWN
          || docsOnly == DocsOnlyAccess::UNKNOWN
          || directDocSet == DirectDocSetAccess::UNKNOWN;
    }
  };

  // The values this query requires of the numeric column `field` (a
  // physical field name): every doc it matches has a value of `field`
  // inside the returned envelope (some value, for a multi-valued field).
  // An empty envelope means the query matches nothing. nullopt claims
  // nothing, which is always legal. A pure function of the logical tree:
  // answers must hold for every execution of the query.
  virtual std::optional<ValueEnvelope> requiredValueEnvelope(
      std::string_view field) const {
    unused(field);
    return std::nullopt;
  }

  // Whether this query can match any document in the segment. EMPTY proves
  // absence over live and deleted rows alike. UNKNOWN is always legal;
  // NONEMPTY gives no proof of absence. Proofs read the physical fields'
  // catalog records, and never a segment's data; a term membership overlay
  // behind the view may read its own bytes. An EMPTY node supplies its reason
  // with view.prove() or forwards its child's proof. Queries without a rule
  // return UNKNOWN.
  //
  // Only absence is proven today. The opposite proof, that every row of the
  // segment matches (ALL_ROWS: exists on a field every row has, a range that
  // covers the field's bounds), can be answered by this same walk from the
  // same headers when something needs it, such as count shortcuts or
  // dropping a filter that excludes nothing. Like EMPTY it would describe
  // rows as written, deleted ones included. A wrapper may forward EMPTY from
  // its child but not ALL_ROWS when it can reject rows itself (min_score).
  virtual MatchState mayMatch(const CatalogSummaryView&) const {
    return MatchState::UNKNOWN;
  }

  // Validate the complete logical tree once during serial request planning,
  // before cache lookup or Weight construction. Every concrete query must
  // make an explicit validation decision. A composite MUST override
  // validateLogicalImpl to visit every raw child, including score-only and
  // otherwise unused clauses, and pass the multiplier that applies to that
  // child's score semantics. A query that introduces a prepare pass calls
  // context.requirePreparation() from its validator.
  void validateLogical(
      PlanningContext& context, float multiplier = 1.0f) const;

  // Serial planning only, like createWeight. May cache dictionary expansion,
  // charged once to the request multi-term budget and shared with execution.
  // Visitor views borrow query/context storage. Plugin queries may override
  // visitImpl; the default reports an opaque leaf.
  void visit(QueryVisitor& visitor, Context& context, float boost = 1.0f) const {
    visitImpl(visitor, context, boost);
  }

protected:
  virtual void visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
    unused(context, boost);
    visitor.leaf(*this);
  }

  virtual void validateLogicalImpl(
      PlanningContext& context, float multiplier) const {
    unused(context);
    checkedBoostProduct(multiplier, 1.0f);
  }

  template <typename T>
  static uint64_t mixHash(uint64_t seed, T value) {
    static_assert(std::is_trivially_copyable_v<T>);
    return Hash::hash(&value, sizeof(value), seed);
  }

  static uint64_t mixHash(uint64_t seed, std::string_view value) {
    return Hash::hash(value.data(), value.size(), seed);
  }

  // Hashes only enough sequence content to bucket equality candidates. The
  // exact equals() check must not be preceded by an unbounded payload walk.
  template <typename T, typename MixElement>
  static uint64_t mixSampledSequence(
      uint64_t seed, std::span<T> sequence, MixElement mixElement) {
    seed = mixHash(seed, sequence.size());
    constexpr size_t SAMPLE_SIZE = 4;
    size_t headEnd = std::min(sequence.size(), SAMPLE_SIZE);
    for (size_t i = 0; i < headEnd; i++) {
      seed = mixElement(seed, sequence[i]);
    }
    size_t tailStart = sequence.size() <= SAMPLE_SIZE * 2
        ? headEnd : sequence.size() - SAMPLE_SIZE;
    for (size_t i = tailStart; i < sequence.size(); i++) {
      seed = mixElement(seed, sequence[i]);
    }
    return seed;
  }

  virtual bool equalsSameKind(const Query& other) const {
    unused(other);
    return false;
  }

  virtual uint64_t hashImpl() const {
    return Hash::hash(&kind, sizeof(kind));
  }

public:

  // Structural membership key: the filter projection of this query, with
  // score-only state omitted. Consumers that need query identity must use
  // equals() and hash(). Queries whose membership depends on scores must
  // return UNCACHEABLE. Every concrete query must make an explicit
  // cacheability decision.
  virtual FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                         const FilterKeyContext& ctx) const = 0;

  bool equals(const Query& other) const {
    return kind == other.kind && equalsSameKind(other);
  }

  uint64_t hash() const {
    if (cachedHash != 0) return cachedHash;
    uint64_t value = hashImpl();
    cachedHash = value == 0 ? 1 : value;
    return cachedHash;
  }

  /// Returns a non-owning pointer to the created weight.  The Query::Context
  /// is responsible for the lifecycle of the created Weight.
  /// A Context is not generally thread-safe, so don't create weights from multiple threads with the same Context.
  virtual Query::Weight* createWeight(Query::Context& context, int32_t flags,
                                      float multiplier = 1.0f) = 0;

  // Cover exact-term lookups and their products for this child weight mode.
  // The default leaves the subtree on demand. Declaration may normalize the
  // logical tree but never opens dictionaries or registers filter uses.
  virtual void declareReads(ReadDeclarer& reads, PlanningContext& planning,
                            int32_t flags, float multiplier = 1.0f) const;

  // Dispatch child weights through the verification scope in test builds.
  Weight* buildWeight(Context& context, int32_t flags, float multiplier = 1.0f) {
#ifndef NDEBUG
    if (verifyReadDeclarationsForTests) return buildCheckedWeight(context, flags, multiplier);
#endif
    return createWeight(context, flags, multiplier);
  }

  static inline bool verifyReadDeclarationsForTests = false;

private:
  Weight* buildCheckedWeight(Context& context, int32_t flags, float multiplier);

public:

  static float checkedBoostProduct(float inherited, float local) {
    float product = inherited * local;
    if (!std::isfinite(product)) {
      throw std::runtime_error("query boost product must be finite");
    }
    return product;
  }

  // The first float whose scaled score reaches the inclusive floor.
  // The multiplier is finite and positive.
  static float unscaleScoreFloor(float floor, double multiplier);

  /// The constant a uniform-scoring weight contributes: its boost product
  /// when scores are requested, 0 otherwise (built unscored means score 0
  /// and zero bounds). The serial logical pass has already validated the
  /// product, so Weight construction is deliberately non-validating.
  static float constantWhenScored(int32_t flags, float multiplier,
                                  float local = 1.0f) {
    return (flags & NEED_SCORES) != 0 ? multiplier * local : 0.0f;
  }

  enum class CountHow : uint8_t { METADATA, SUPPLIER, INDEX_WALK, ITERATE };
  static constexpr CountHow COUNT_PROBE_LIMIT = CountHow::SUPPLIER;
  static constexpr CountHow COUNT_EXECUTION_LIMIT = CountHow::INDEX_WALK;
  struct CountShortcut {
    int64_t maxMatches;
    CountHow how;
    Weight* resolver = nullptr;
    int64_t minMatches = 0; // Live-match floor under the requested domain.

    int64_t minimum() const { return how == CountHow::METADATA ? maxMatches : minMatches; }
  };

  static bool isCanonicalCountDomain(IndexReader::Segment& segment, DocSet* domain) {
    if (domain == nullptr) return true;
    auto [minimum, maximum] = segment.liveCountBounds();
    // An unresolved child live view cannot be the supplied domain.
    return minimum == maximum && domain == segment.liveDocSet();
  }

  // Restrict header totals by cheap eligibility bounds; restrictions need iteration.
  static CountShortcut countBound(IndexReader::Segment& segment, DocSet* domain,
                                  int64_t docs, CountHow how = CountHow::ITERATE) {
    auto [minLive, maxLive] = segment.liveCountBounds();
    int64_t bound = std::min<int64_t>(docs, maxLive);
    if (domain && domain->cachedCard() >= 0) {
      bound = std::min<int64_t>(bound, domain->cachedCard());
    }
    if (bound == 0) return {0, CountHow::METADATA};
    bool canonical = isCanonicalCountDomain(segment, domain);
    int64_t minMatches = how == CountHow::METADATA && canonical
        ? std::max<int64_t>(0, docs - (segment.maxDoc() - minLive)) : 0;
    if (!canonical || minLive != segment.maxDoc()) how = CountHow::ITERATE;
    return {bound, how, nullptr, minMatches};
  }

  /// Per-segment planning state. Suppliers are allocated from the segment-local
  /// targetPool and only need to live until their resolved plans are built.
  // NOTE: no virtual destructor, so subclasses should not be owned or deleted through this type.
  class ScorerSupplier {
  public:
    using BulkUse = ExecutionUse;

    static bool isMembershipWindowUse(BulkUse use) noexcept {
      return use == BulkUse::MATCH_WINDOWS || use == BulkUse::COUNT_WINDOWS;
    }

    // Whether a WINDOWS consumer fills windows over an explicit exposure; any
    // other one pulls the candidates of its lead.
    static bool fillsExposedWindows(const PlanContext& context) noexcept {
      return isMembershipWindowUse(context.demand.horizon)
          && context.expectedSpan != std::numeric_limits<int64_t>::max();
    }

    enum class BulkAnswer : uint8_t {
      YES,
      NO,
    };

    enum class ScoreBlockFillKind : uint8_t {
      DEFAULT_SCALAR,
      BLOCK_ITERATION,
    };

    // Constraints imposed by the caller around a prospective bulk scorer.
    // A supplier can use these to reject bulk execution when its algorithm is
    // slower than pull under the enclosing domain.
    struct BulkScorerContext {
      int64_t filterCost = -1;
      std::span<ScorerSupplier* const> filterSuppliers;
      // Strong constraint: a supplier must return consumesFilters=true or
      // decline with {}; it must not construct a non-consuming fallback.
      bool requireFilterConsumption = false;
      // Ask this same planner only for an exact scalar count arm. This never
      // authorizes a bulk build whose output would then be discarded.
      bool requireConstantCount = false;
      // Economics only: total expected consumption, including disjoint windows
      // and revisits. Never limits the scorer's membership or exhaustion.
      Demand expectedConsumption{};
      // Economics only: the consumer reads forward from the segment start and
      // expects to stop for good after about this many documents. Unlike
      // expectedConsumption, whose windows may lie anywhere, this lets a
      // supplier produce membership front to back. It can be far off, so the
      // supplier must bound what a full read costs. Its windows and matches
      // stay those it produces without the hint.
      int64_t prefixSpan = std::numeric_limits<int64_t>::max();
      // Economics only: the fewest documents a sibling matches, where the
      // consumer reads this supplier's whole membership to intersect it with
      // its siblings'. Declining leaves the consumer to a plan that can check
      // that sibling's documents instead.
      int64_t siblingCost = std::numeric_limits<int64_t>::max();
      // Ask only whether native pruned scores need no survivor rescoring.
      bool requireExactRankingScores = false;
      // With it: ask whether one clause makes the whole score. Then no pass
      // adds anything, which says nothing about what a parent would add.
      bool requireLoneScore = false;
      // A score-transforming consumer needs canonical scores before it can
      // use a window. Planners may use this to skip resolving other routes.
      bool requireCanonicalWindowScores = false;
      // For COUNT_WINDOWS: a pass of its own ranks this many hits beside the
      // count. Without a plan one pass does both.
      int64_t hitsRankedApart = 0;

      bool hasFilter() const noexcept { return filterCost >= 0; }
    };

    // Supplier-owned, pool-allocated state carried from a definite plan into
    // construction. Only the supplier that created the state may interpret it.
    struct BulkBuildState {
      const ScorerSupplier* owner = nullptr;
    };

    enum class WindowFilterConsumption : uint8_t { NO, FILL, FILL_OR_PROBE };

    enum class WindowScores : uint8_t { UNKNOWN, EXACT_NONNEGATIVE };

    struct BulkPlan {
      BulkAnswer available = BulkAnswer::NO;
      BulkAnswer supportsMatchWindows = BulkAnswer::NO;
      BulkAnswer supportsExactCandidateScoring = BulkAnswer::NO;
      BulkAnswer consumesFilters = BulkAnswer::NO;
      const BulkBuildState* buildState = nullptr;
      int64_t constantCount = -1;
      WindowFilterConsumption windowFilterConsumption = WindowFilterConsumption::NO;
      // Stateful arms derive capability from their resolved graph through
      // the owner hook. Stateless leaves record their complete answer here.
      // Neither route is consulted during ordinary forward iteration.
      BulkAnswer statelessReposition = BulkAnswer::NO;
      // For EXACT_CANDIDATE_SCORING, with no bulk: one scorer produces every
      // score, so a pruned ranking pass needs no rescoring of its survivors.
      BulkAnswer rankingScoresExact = BulkAnswer::NO;
      // EXACT_NONNEGATIVE promises exhaustive pull bits and no negative
      // scores, including when competitive pruning is enabled.
      WindowScores windowScores = WindowScores::UNKNOWN;

      [[gnu::cold]] BulkAnswer supportsReposition() const noexcept {
        if (buildState == nullptr) return statelessReposition;
        return buildState->owner->bulkStateSupportsReposition(*buildState)
            ? BulkAnswer::YES : BulkAnswer::NO;
      }

      bool hasConstantCount() const noexcept {
        return constantCount >= 0;
      }
    };

    struct FilteredBulkResult {
      BulkScorer* bulk = nullptr;
      // All-or-none ownership: true requires a non-null bulk that enforces
      // every supplier in BulkScorerContext::filterSuppliers. False leaves
      // every enclosing supplier owned by the caller.
      bool consumesFilters = false;
    };

    struct ExactCountTopKCosts {
      int64_t filter = -1;
      int64_t unionSide = -1;

      bool available() const noexcept {
        return filter >= 0 && unionSide >= 0;
      }
    };

    /// Estimated number of matching docs in this segment. This should be cheap
    /// to compute; an upper bound is safe. Compound suppliers use it to choose
    /// lead iterators before creating scorers.
    virtual int64_t cost() = 0;

    // The estimate once the work is done that any scorer of this supplier needs
    // first, such as reading its terms from the dictionary. For a caller that
    // is about to build one.
    virtual int64_t settledCost() { return cost(); }

    // Cold membership economics, separate from reset availability and from
    // cost(), whose cardinality heuristic serves lead selection. Instructions are used
    // here so the linear L1 prefix walk is priced in the same units as fills.
    struct MembershipWork {
      double matches = 0;
      double produce = 0;       // one complete traversal, excluding collection
      double seekSteps = 0;     // L1 prefix steps through the complete segment
      double reset = 0;
      double window = 0;        // dispatch/initialization for a bounded fill
      // Savings need a conservative credit, separate from the debit prior. Unknown
      // routes earn no production credit; a parent cannot sum child credits
      // because candidate-driven execution may never produce their full dfs.
      double savedProduce = 0;
      // Whether matches estimates the supplier's yield. Otherwise it is only
      // an opportunity bound (a phrase's cheapest term, a capped threshold).
      bool knownMatches = false;
      // Fraction of the docid space the matches can occupy: everything but
      // the docid runs that hold no match. A conjunction leapfrogging a
      // produced supplier skips its siblings' documents in those runs.
      double hull = 1;
      // Whether hull estimates where the matches lie, which yield knowledge
      // does not imply (an exact doc set knows its count, not its spread):
      // for a dense single-valued numeric column, the share of documents in
      // leaves that can match. Pricing that relies on the matches' support
      // requires it.
      bool knownHull = false;

      void addWork(const MembershipWork& child) {
        produce += child.produce;
        seekSteps += child.seekSteps;
        reset += child.reset;
        window += child.window;
      }

      double seek(double fraction) const {
        // Dense-term late seeks cost about 68 instructions per L1 prefix
        // step above first-leaf production; round upward for admission.
        return reset + 74 * seekSteps * std::clamp(fraction, 0.0, 1.0);
      }
    };

    // Appends the costs of the approximations a conjunction iterates for this
    // supplier resolved under `context`: one, its cost(), unless its scorer
    // exposes approximation enums that the conjunction flattens in its place.
    virtual void approximationCosts(
        MemPool& planPool, const PlanContext& context,
        boost::container::small_vector_base<int64_t>& out) {
      unused(planPool, context);
      out.push_back(cost());
    }

    virtual MembershipWork membershipWork(int32_t maxDoc) {
      double matches = (double)std::min<int64_t>(cost(), maxDoc);
      // Unknown producers get a conservative scalar-verification price.
      // Materialized membership has no verifier or postings-prefix restart.
      if (exactDocSet() != nullptr) return {matches, 4 * matches, 0, 32, 64, 0, true};
      return {matches, 128.0 * maxDoc, 0, 1024, 256};
    }

    struct MembershipQuote {
      double matches;
      double work;
    };

    // Pure contextual instruction estimate, with no construction, allocation,
    // or cursor movement. WINDOWS quotes segment yield and full production;
    // CANDIDATES quotes survivors and verification after rejection proofs.
    virtual std::optional<MembershipQuote> quoteMembership(
        const PlanContext& context) const {
      unused(context);
      return std::nullopt;
    }

    /// Pure description of the scorer returned by resolve() for this exact build
    /// context. Implementations must not construct scorers, increment counters,
    /// or allocate from the target pool while answering.
    virtual ScorerShape describeScorer(
        const PlanContext& buildContext) const {
      unused(buildContext);
      return {};
    }

    virtual VerificationWork verificationWork(
        const PlanContext& buildContext) const {
      switch (describeScorer(buildContext).reportedTwoPhase) {
        case ReportedTwoPhase::YES:
          return VerificationWork::PRESENT;
        case ReportedTwoPhase::NO:
          return VerificationWork::ABSENT;
        case ReportedTwoPhase::UNKNOWN:
          return VerificationWork::UNKNOWN;
      }
      std::unreachable();
    }

    /// Resolve one exact construction arm into a pool-owned affine token.
    virtual ScorerPlan* resolve(
        MemPool& planPool, const PlanContext& planContext) = 0;

    /// Snapshot supplier-family controls for a top-level pull resolve. Parents
    /// that compute child Demand construct and pass the full PlanContext
    /// directly; standalone consumers use this factory before resolve().
    virtual PlanContext makePlanContext(const Demand& demand) const {
      PlanContext context;
      context.demand = demand;
      return context;
    }

    /// Attribute a shape uncertainty to the supplier family that must resolve
    /// it. Compound and transparent wrapper suppliers should delegate to the
    /// unresolved child.
    virtual UnresolvedSupplierCause unresolvedScorerCause(
        const PlanContext& buildContext) const {
      unused(buildContext);
      return UnresolvedSupplierCause::OTHER;
    }

    /// Resolve any dictionary-expansion-dependent shape answers for this
    /// segment. The default has nothing to resolve. Implementations may recurse
    /// into wrapped or compound suppliers, but must leave describeScorer()
    /// itself pure.
    virtual bool fillExpansionMemo(
        const PlanContext& buildContext) {
      unused(buildContext);
      return false;
    }

    /// Separately estimated filter and union costs for exact-count top-k
    /// composition. The default means this supplier does not expose that
    /// decomposition.
    virtual ExactCountTopKCosts exactCountTopKCosts() {
      return {};
    }

    /// Return a non-owning pointer to the exact matching DocSet when one is
    /// already materialized. The supplier does not transfer ownership; the
    /// default preserves the ordinary scorer/bulk-scorer collection contract.
    virtual DocSet* exactDocSet() {
      return nullptr;
    }

    /// How the resolved scorer implements fillScoreBlock(). This is an execution-cost
    /// capability, not a correctness requirement. DEFAULT_SCALAR means the
    /// scorer may use Scorer's next()+score() loop; BLOCK_ITERATION means it
    /// amortizes postings iteration over blocks even if score calculation
    /// within the block still needs per-doc values.
    virtual ScoreBlockFillKind scoreBlockFillKind() const noexcept {
      return ScoreBlockFillKind::DEFAULT_SCALAR;
    }

    /// Describe bulk construction for one consumer intent without building.
    /// The answer is definite and must match the product built for this
    /// context.
    virtual BulkPlan planBulk(
        BulkUse use, const BulkScorerContext& bulkContext) {
      unused(use, bulkContext);
      return {
        BulkAnswer::NO,
        BulkAnswer::NO,
        BulkAnswer::NO,
        BulkAnswer::NO,
      };
    }

    /// Record route decisions from a definite pre-build decline. Planning is
    /// pure; consumers call this only when they commit to skipping the build.
    virtual void recordBulkPlanCommitment(
        BulkUse use, const BulkScorerContext& bulkContext,
        const BulkPlan& plan) {
      unused(use, bulkContext, plan);
    }

    virtual BulkScorer* bulkScorer(MemPool& targetPool) {
      BulkScorerContext bulkContext;
      BulkPlan plan = planBulk(BulkUse::MATCH_WINDOWS, bulkContext);
      if (plan.available == BulkAnswer::NO) {
        recordBulkPlanCommitment(
            BulkUse::MATCH_WINDOWS, bulkContext, plan);
      }
      return plan.available == BulkAnswer::YES && !plan.hasConstantCount()
          ? buildBulk(targetPool, plan) : nullptr;
    }

    /// Consume supplier-owned state from a definite plan. The default has no
    /// bulk product.
    virtual BulkScorer* buildBulk(
        MemPool& targetPool, const BulkPlan& plan) {
      unused(targetPool, plan);
      return nullptr;
    }

    // Build a bulk scorer that will run beneath an enclosing filter. Unknown
    // suppliers decline by default; implementations that understand their
    // bulk route must explicitly accept or use the context.
    virtual FilteredBulkResult filteredBulkScorer(
        MemPool& targetPool, const BulkScorerContext& bulkContext) {
      BulkPlan plan = planBulk(BulkUse::MATCH_WINDOWS, bulkContext);
      if (plan.available != BulkAnswer::YES || plan.hasConstantCount()) {
        if (plan.available == BulkAnswer::NO) {
          recordBulkPlanCommitment(
              BulkUse::MATCH_WINDOWS, bulkContext, plan);
        }
        return {};
      }
      BulkScorer* bulk = buildBulk(targetPool, plan);
      return {
        bulk,
        bulk != nullptr && plan.consumesFilters == BulkAnswer::YES,
      };
    }

  protected:
    // Interpret this resolved plan's state, without planning again. The
    // owning supplier graph must outlive both construction and inspection.
    [[gnu::cold]] virtual bool bulkStateSupportsReposition(const BulkBuildState& state) const noexcept {
      unused(state);
      return false;
    }
  };

  // NOTE: no virtual destructor, so subclasses should not be owned or deleted through this type.
  class SegmentSource {
    friend class Context;
    friend class Weight;
    const SegmentUse* membership = nullptr;
#ifndef NDEBUG
    const SegmentMask* intrinsicMembership = nullptr; // Proof for this source's own query and raw key.
#endif

  public:
#ifndef NDEBUG
    bool rawMembershipComplete(const IndexReader::Segment& segment) const noexcept {
      return !provenEmpty(segment) || (intrinsicMembership && !intrinsicMembership->test((size_t)segment.ord));
    }
#endif
    bool provenEmpty(const IndexReader::Segment& segment) const noexcept {
      return membership && !membership->test((size_t)segment.ord);
    }
    // For a segment this source excludes. Detailed reasons are optional.
    std::string_view proofReason(const IndexReader::Segment& segment) const {
      assert(provenEmpty(segment));
      auto* proof = membership ? membership->exclusion((size_t)segment.ord) : nullptr;
      if (proof && !proof->reasons.empty()) {
        const auto& reason = proof->reasons[(size_t)segment.ord];
        if (!reason.empty()) return reason;
      }
      return "proven empty";
    }

    /// Drop refillable transient state only; preserve semantics and prepared
    /// results. Idempotent. No plan or scorer from this source for the segment
    /// may still be in use, including plans abandoned during route selection.
    virtual void releaseSegmentState(IndexReader::Segment&) noexcept {}

    /// Return temporary per-segment planning state allocated from targetPool.
    /// A null supplier means this source cannot match the segment.
    /// The source and segment must outlive the supplier and its plans.
    Query::ScorerSupplier* scorerSupplier(
        MemPool& targetPool, IndexReader::Segment& segment,
        SupplierExecutionMode executionMode =
            SupplierExecutionMode::ORDINARY) {
      if (provenEmpty(segment)) return nullptr;
      return scorerSupplierImpl(targetPool, segment, executionMode);
    }

    virtual Query::ScorerSupplier* scorerSupplierImpl(
        MemPool& targetPool, IndexReader::Segment& segment,
        SupplierExecutionMode executionMode) = 0;

    /// Direct segment scoring can run concurrently on workers. Allocate
    /// scorer state from targetPool and leave request planning state alone.
    Query::Scorer* createScorer(MemPool& targetPool, IndexReader::Segment& segment) {
      return provenEmpty(segment) ? nullptr : createScorerImpl(targetPool, segment);
    }
    virtual Query::Scorer* createScorerImpl(MemPool& targetPool, IndexReader::Segment& segment) = 0;

    /// Advisory flag for callers that can optimize domain filtering. Return
    /// true only when every emitted doc is already within this SegmentSource's
    /// PrepareContext construction domain; false is always safe.
    virtual bool outputIsSubsetOfDomain() const noexcept { return false; }
  };

  // Serial query planning exists before execution Context construction. It
  // owns logical/key memos, validation tracking, and request cache Uses, but
  // deliberately does not initialize per-segment field readers.
  class PlanningContext {
    friend class Query;

    // A validation visit detects preparation by comparing this counter across its subtree.
    uint64_t preparationVisits = 0;
    RequestMemTracker standaloneMemoryTracker{0};
    struct CachedFilterIdentity {
      FilterKeyScope scope;
      std::optional<FilterKey> key;
    };

    // Memos are keyed by query address. Every Query planned through this
    // context must outlive the context; reusing a query's storage for a
    // different query while the context is alive is undefined.
    boost::unordered_node_map<const Query*, CachedFilterIdentity>
        filterIdentities;
    boost::unordered_flat_map<const Query*, void*> logicalPlans;
#ifndef NDEBUG
    boost::unordered_flat_set<const Query*> logicallyValidatedQueries;
#endif

    const CachedFilterIdentity& filterIdentity(const Query& query) {
      auto found = filterIdentities.find(&query);
      if (found != filterIdentities.end()) return found->second;

      FilterKeyBuilder builder;
      FilterKeyScope scope = query.appendFilterKey(builder, filterKeyContext);
      auto key = std::move(builder).finish(scope, filterKeyContext);
      auto [inserted, created] = filterIdentities.emplace(
          &query, CachedFilterIdentity{scope, std::move(key)});
      assert(created);
      return inserted->second;
    }

  public:
    enum class Stage : uint8_t { INACTIVE, LOGICAL, LEXICAL_READS, MATERIALIZING, MATERIALIZED };

    struct Limits {
      // Request-wide multi-term work allowance, shared by every planning
      // context of one request. Null gives the context its own unlimited one.
      MultiTermBudget* multiTermBudget = nullptr;

      constexpr Limits(MultiTermBudget* multiTermBudget = nullptr)
        : multiTermBudget(multiTermBudget) {}
    };

  private:
    std::unique_ptr<MultiTermBudget> ownedMultiTermBudget;
    std::unique_ptr<MultiTermBudget> multiTermReplay;
    bool ownsFilterUses = false;
    int uncaught = std::uncaught_exceptions();

  public:
    RequestMemTracker& memoryTracker;
    MemPool& pool;
    IndexReader& topReader;
    std::shared_ptr<FilterCache::UseRegistry> filterUses;
    FilterKeyContext filterKeyContext;
    Limits limits;
    std::vector<api::Warning>* warnings = nullptr;
    bool commonGrams = true;
    bool quiet = false;  // see QuietScope
    std::shared_ptr<QueryPruning> pruning;
    std::shared_ptr<TermHeadsSearch> ownTermHeads;  // for planning without a request
    std::shared_ptr<TermHeadsSearch>* requestTermHeads = nullptr;
    std::shared_ptr<WordRowsSearch> ownWordRows;
    std::shared_ptr<WordRowsSearch>* requestWordRows = nullptr;
    std::shared_ptr<ColumnCodesSearch> ownColumnCodes;
    std::shared_ptr<ColumnCodesSearch>* requestColumnCodes = nullptr;
    std::string_view opName;
    std::vector<std::string>* proofNotes = nullptr;
    ExecutionProfileSink* profiles = nullptr;
    // The pinned view's cache slot, engaged by a declaration or a Context.
    std::optional<TermFactsCache>* sharedTermFacts = nullptr;
    TermReadResolver::Checkpoint termReadCheckpoint;
    TermReadBatch* termReadBatch = nullptr;

    TermFactsCache& useSharedTermFacts() {
      assert(sharedTermFacts && inTermPlanningPhase());
      if (!*sharedTermFacts) sharedTermFacts->emplace(pool, topReader, true, &memoryTracker,
                                                     termReadCheckpoint, termReadBatch);
      return **sharedTermFacts;
    }

#ifndef NDEBUG
    // The debug phase check covers contexts built from request planning state.
    // A maker violates the lifecycle by constructing a private standalone
    // Context during parsing, which this check cannot detect.
    const Stage* requestStage = nullptr;

    bool inLogicalPhase() const noexcept {
      return requestStage != nullptr && *requestStage == Stage::LOGICAL;
    }

    bool inTermPlanningPhase() const noexcept {
      return requestStage == nullptr || *requestStage == Stage::MATERIALIZING
          || *requestStage == Stage::LEXICAL_READS
          || *requestStage == Stage::INACTIVE;
    }
#endif

    PlanningContext(
        MemPool& pool, IndexReader& topReader, Limits limits = {},
        std::vector<api::Warning>* warnings = nullptr,
        FilterKeyContext filterKeyContext = {},
        std::shared_ptr<FilterCache::UseRegistry> filterUses = nullptr,
        RequestMemTracker* memoryTracker = nullptr, ExecutionProfileSink* profiles = nullptr)
      : memoryTracker(memoryTracker ? *memoryTracker : standaloneMemoryTracker),
        pool(pool), topReader(topReader), filterUses(std::move(filterUses)),
        filterKeyContext(filterKeyContext), limits(limits),
        warnings(warnings), profiles(profiles) {
      this->filterKeyContext.coreGen = topReader.coreGen();
      this->filterKeyContext.path = topReader.path();
      if (this->limits.multiTermBudget == nullptr) {
        ownedMultiTermBudget = std::make_unique<MultiTermBudget>();
        this->limits.multiTermBudget = ownedMultiTermBudget.get();
      }
      auto* filterCache = topReader.filterCache();
      if (this->filterUses == nullptr) {
        ownsFilterUses = true;
        this->filterUses = std::make_shared<FilterCache::UseRegistry>(
            filterCache, topReader);
      }
    }

    // The searches for similar terms of the request.
    TermHeadsSearch& termHeads();
    WordRowsSearch& wordRows();
    ColumnCodesSearch& columnCodes();

    ~PlanningContext() {
      if (ownsFilterUses) filterUses->settle(std::uncaught_exceptions() == uncaught);
    }

    MultiTermBudget& admittedMultiTermReplay() {
      assert(inTermPlanningPhase());
      if (!multiTermReplay) multiTermReplay = std::make_unique<MultiTermBudget>();
      return *multiTermReplay;
    }

    // Report on every validation visit of a query that introduces a prepare
    // pass, even if the validator memoizes other work. The subtree result is
    // computed from the visits made during that validateLogical call.
    void requirePreparation() noexcept { ++preparationVisits; }

    // Serial request-build memo. A query may create several Weights for
    // ranking, count, domain, and routing products; logical normalization is
    // query-shaped and belongs here once, not in every Weight constructor.
    // Each Query address owns at most one concrete Plan type.
    template <typename Plan>
    const Plan* findLogicalPlan(const Query& query) const {
      auto found = logicalPlans.find(&query);
      return found == logicalPlans.end() ? nullptr : static_cast<const Plan*>(found->second);
    }

    template <typename Plan, typename Create>
    Plan& getOrCreateLogicalPlan(const Query& query, Create&& create) {
      auto found = logicalPlans.find(&query);
      if (found != logicalPlans.end()) return *(Plan*) found->second;

      Plan* plan = [&] {
        QuietScope scope(*this, query.quiet);
        return std::forward<Create>(create)();
      }();
      auto [inserted, created] = logicalPlans.emplace(&query, plan);
      assert(created);
      return *(Plan*) inserted->second;
    }

#ifndef NDEBUG
    void recordLogicalValidation(const Query& query) {
      logicallyValidatedQueries.insert(&query);
    }

    bool logicalValidationActive() const {
      return !logicallyValidatedQueries.empty();
    }

    void assertLogicalValidation(const Query& query) const {
      if (logicallyValidatedQueries.empty() || query.plannerGenerated) return;
      assert(logicallyValidatedQueries.contains(&query)
          && "Weight owner was not visited by logical validation");
    }
#endif

    FilterCache::Use* getFilterUse(
        const Query& query,
        FilterCache::AdmissionLane lane =
            FilterCache::AdmissionLane::CLAUSE) {
      if (filterUses == nullptr) return nullptr;
      const auto& identity = filterIdentity(query);
      return identity.key
          ? filterUses->get(*identity.key, identity.scope, lane) : nullptr;
    }

    const FilterCache::Fact* pinnedFilterFact(const Query& query) {
      if (!filterUses) return nullptr;
      const auto& identity = filterIdentity(query);
      auto* use = identity.key ? filterUses->find(*identity.key) : nullptr;
      return use ? use->pinnedFact() : nullptr;
    }

    FilterKeyScope filterScope(const Query& query) { return filterIdentity(query).scope; }

    const std::optional<FilterKey>& filterKey(const Query& query) {
      return filterIdentity(query).key;
    }

    // Shape-specific consumers can require a cache lifetime without letting a
    // rejected scope create admission traffic. The key is structural work only;
    // the registry is touched after the scope predicate accepts it.
    FilterCache::Use* getFilterUse(
        const Query& query, FilterKeyScope requiredScope,
        FilterCache::AdmissionLane lane) {
      if (filterUses == nullptr) return nullptr;
      const auto& identity = filterIdentity(query);
      if (identity.scope != requiredScope) return nullptr;
      return identity.key
          ? filterUses->get(*identity.key, identity.scope, lane) : nullptr;
    }

    // Facts that belong to no query have a tag of their own.
    FilterCache::Use* getFactUse(FilterKeyBuilder key, FilterCache::AdmissionLane lane,
                                 FilterKeyScope scope = FilterKeyScope::READER_STABLE) {
      if (filterUses == nullptr) return nullptr;
      return filterUses->get(std::move(key).finishStructural(scope, filterKeyContext), scope, lane);
    }

    std::optional<FilterCache::ExistingCandidate> lookupExistingFilterUse(
        const Query& query, bool allowReaderStable = false, bool countsOnly = false) {
      if (filterUses == nullptr) return std::nullopt;
      const auto& identity = filterIdentity(query);
      if (!usesSharedFilterCache(identity.scope)
          || (identity.scope == FilterKeyScope::READER_STABLE
              && !allowReaderStable)) {
        return std::nullopt;
      }
      if (!identity.key) return std::nullopt;
      return filterUses->lookupExisting(*identity.key, identity.scope, countsOnly);
    }

    FilterCache::Use* acceptExistingFilterUse(
        FilterCache::ExistingCandidate&& candidate,
        FilterCache::AdmissionLane lane,
        FilterCache::Work work = FilterCache::Work::assumed()) {
      return filterUses == nullptr ? nullptr
          : filterUses->acceptExisting(std::move(candidate), lane, work);
    }

    // Accept a complete set of separable resident sources as one planning
    // decision. Duplicate structural keys share the same request Use. A
    // concurrent cache detach can still invalidate an acceptance after the
    // inert lookups; in that case callers retain the ordinary Weight path.
    // Earlier accepts are not rolled back: their still-resident values remain
    // request-pinned and their hit/recency effects are a deliberately accepted
    // small overstatement for this rare race.
    std::span<FilterCache::Use*> acceptExistingFilterUses(
        std::span<Query* const> queries, bool allowReaderStable,
        FilterCache::AdmissionLane lane) {
      if (queries.empty() || filterUses == nullptr) return {};

      struct UniqueCandidate {
        const CachedFilterIdentity* identity;
        std::optional<FilterCache::ExistingCandidate> candidate;
        FilterCache::Use* use = nullptr;
      };
      std::vector<UniqueCandidate> unique;
      unique.reserve(queries.size());
      auto uniqueByQuery = pool.make_span<size_t>(queries.size());
      for (size_t i = 0; i < queries.size(); i++) {
        const auto& identity = filterIdentity(*queries[i]);
        if (!usesSharedFilterCache(identity.scope)
            || (identity.scope == FilterKeyScope::READER_STABLE
                && !allowReaderStable)
            || !identity.key) {
          return {};
        }
        size_t found = unique.size();
        for (size_t j = 0; j < unique.size(); j++) {
          if (unique[j].identity->scope == identity.scope
              && *unique[j].identity->key == *identity.key) {
            found = j;
            break;
          }
        }
        if (found == unique.size()) {
          auto* use = filterUses->findAccepted(*identity.key, identity.scope);
          std::optional<FilterCache::ExistingCandidate> candidate;
          if (use == nullptr) {
            candidate = filterUses->lookupExisting(*identity.key, identity.scope);
            if (!candidate.has_value()) return {};
          }
          unique.push_back({&identity, std::move(candidate), use});
        }
        uniqueByQuery[i] = found;
      }

      for (auto& value : unique) {
        value.use = value.use != nullptr ? filterUses->acceptAgain(*value.use, lane)
            : filterUses->acceptExisting(std::move(*value.candidate), lane);
        if (value.use == nullptr) return {};
      }
      auto result = pool.make_span<FilterCache::Use*>(queries.size());
      for (size_t i = 0; i < queries.size(); i++) {
        result[i] = unique[uniqueByQuery[i]].use;
      }
      return result;
    }

    // No warning reaches the request in here, if a query says so.
    class QuietScope {
      PlanningContext& context;
      bool outer;
      std::vector<api::Warning>* warnings;

    public:
      QuietScope(PlanningContext& context, bool quiet)
          : context(context), outer(context.quiet), warnings(context.warnings) {
        if (!quiet) return;
        context.quiet = true;
        context.warnings = nullptr;
      }
      QuietScope(const QuietScope&) = delete;
      ~QuietScope() {
        context.quiet = outer;
        context.warnings = warnings;
      }
    };

    // code must have static storage duration. Repeats are dropped.
    void warnOnce(std::string_view code, std::string_view message) {
      if (warnings != nullptr) addWarning(*warnings, pool, code, message);
    }

  };

  /// Gives execution construction access to per-segment field state while
  /// borrowing the serial planning state that already validated and keyed the
  /// query tree. A Context is not generally thread-safe.
  class Context {
    struct PrivatePlanning {
      PlanningContext planning;
      TermFactsCache termFacts;

      PrivatePlanning(MemPool& pool, IndexReader& reader, PlanningContext::Limits limits,
                      std::vector<api::Warning>* warnings, FilterKeyContext filterKeyContext,
                      std::shared_ptr<FilterCache::UseRegistry> filterUses)
          : planning(pool, reader, limits, warnings, filterKeyContext, std::move(filterUses)),
            termFacts(pool, reader) {}
    };

    struct StackState : PrivatePlanning {
      using PrivatePlanning::PrivatePlanning;
      google::protobuf::Arena arena;
    };

    PlanningContext& planning;
    google::protobuf::Arena& allocationArena;
    // Bound once to the request view or to private standalone storage.
    TermFactsCache& termFacts;
    SegmentSet consumerSegments; // Membership at weight entry.
    const SegmentMask* cachedMembership = nullptr; // Original catalog boundary for a cached root.
    const SegmentUse* cachedRootUse = nullptr; // Shared source for a settled restricted root.
    TermReadUse* useReads = nullptr; // Serial cached weight construction only.
    const Query* deferredOwner = nullptr; // Construction scope may forward its use to its children.

    static TermFactsCache& bindTermFacts(google::protobuf::Arena& arena, PlanningContext& planning) {
      if (planning.sharedTermFacts) return planning.useSharedTermFacts();
      return *luxir::arenaCreate<TermFactsCache>(arena, planning.pool, planning.topReader);
    }

    void assertTermPlanning() const {
#ifndef NDEBUG
      termFacts.assertOwner();
      assert(planning.inTermPlanningPhase());
#endif
    }

    explicit Context(StackState& state) : Context(state.arena, state.planning, state.termFacts) {}

  public:
    using Limits = PlanningContext::Limits;

    MemPool& pool;
    IndexReader& topReader;
    std::shared_ptr<FilterCache::UseRegistry>& filterUses;
    FilterKeyContext& filterKeyContext;
    Limits& limits;
    // Pool-owned norm tables shared by the request's CombinedFieldQuery
    // weights, one per field weight vector; defined in CombinedFieldQuery.h.
    CombinedNormTables* combinedNormTables = nullptr;

    Context(google::protobuf::Arena& arena, PlanningContext& planning, TermFactsCache& termFacts)
      : planning(planning), allocationArena(arena), termFacts(termFacts),
        pool(planning.pool), topReader(planning.topReader),
        filterUses(planning.filterUses),
        filterKeyContext(planning.filterKeyContext), limits(planning.limits) {
      assert(!planning.inLogicalPhase());
    }

    // Convenience ctor for stack-allocated Contexts (tests, non-arena code). The
    // pool owns the arena and planning state: what is made in the pool after them
    // is destroyed first, and may still give its memory back to the tracker.
    Context(MemPool& pool, IndexReader& topReader, Limits limits = {},
            std::vector<api::Warning>* warnings = nullptr,
            FilterKeyContext filterKeyContext = {},
            std::shared_ptr<FilterCache::UseRegistry> filterUses = nullptr)
      : Context(*pool.make_scoped<StackState>(
            pool, topReader, limits, warnings, filterKeyContext, std::move(filterUses))) {}

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    static Context* create(google::protobuf::Arena* arena,
                           PlanningContext& planning) {
      auto& termFacts = bindTermFacts(*arena, planning);
      return luxir::arenaCreate<Context>(*arena, *arena, planning, termFacts);
    }

    // Standalone embedders can keep private planning and the cache in an arena.
    static Context* create(
        google::protobuf::Arena* arena, MemPool& pool,
        IndexReader& topReader, Limits limits = {},
        std::vector<api::Warning>* warnings = nullptr,
        FilterKeyContext filterKeyContext = {},
        std::shared_ptr<FilterCache::UseRegistry> filterUses = nullptr) {
      auto* state = luxir::arenaCreate<PrivatePlanning>(
          *arena, pool, topReader, limits, warnings, filterKeyContext, std::move(filterUses));
      return luxir::arenaCreate<Context>(*arena, *arena, state->planning, state->termFacts);
    }

    Weight* createRootWeight(Query& query, int32_t flags, float multiplier = 1.0f);
    Weight* createRootWeight(Query& query, int32_t flags, [[maybe_unused]] ReadEdge edge) {
#ifndef NDEBUG
      if (verifyReadDeclarationsForTests) return buildCheckedRootWeight(query, flags, edge);
#endif
      return createRootWeight(query, flags);
    }

    Weight* buildPreparationFilter(Query& query, int32_t flags, ReadEdge edge);
    Weight* buildIndependentChild(Context& target, Query& query, int32_t flags, ReadEdge edge = ReadEdge());
    void noteRelatedChildProof(const Query& child, const PlanningContext& source);

    // Only opted-in constructors and their explicitly forwarded children may defer.
    bool waitsForTermReads(const Query& owner) const noexcept {
      return deferredOwner == &owner && useReads && useReads->defer;
    }
    // Exclusion routing consumes bound child streams, so a waiting root runs it after binding.
    void routeAfterTermReads(ExclusionRouting& routing) noexcept {
      auto& binding = *useReads->bindingOwner;
      *binding.routeTail = &routing;
      binding.routeTail = &routing.next;
    }
    Weight* buildChildWeight(const Query& owner, Query& child, int32_t flags, float multiplier = 1.0f,
                             ReadEdge edge = ReadEdge()) {
#ifndef NDEBUG
      if (verifyReadDeclarationsForTests) return buildCheckedChildWeight(owner, child, flags, multiplier, edge);
#endif
      if (deferredOwner != &owner) return child.buildWeight(*this, flags, multiplier);
      return buildCachedChild(child, flags, multiplier, edge.inheritsProof());
    }

    Weight* buildForwardedChildWeight(const Query& owner, Query& child, int32_t flags, float multiplier = 1.0f) {
#ifndef NDEBUG
      if (verifyReadDeclarationsForTests)
        return buildCheckedChildWeight(owner, child, flags, multiplier, {ReadEdge::Role::FORWARD});
#endif
      if (deferredOwner != &owner) return child.buildWeight(*this, flags, multiplier);
      return buildCachedForward(child, flags, multiplier);
    }

  private:
    Weight* buildCheckedRootWeight(Query& query, int32_t flags, ReadEdge edge);
    Weight* buildCheckedChildWeight(const Query& owner, Query& child, int32_t flags, float multiplier, ReadEdge edge);
  public:
    PlanningContext& planningContext() const noexcept { return planning; }
    SegmentSet entrySegments() const noexcept { return consumerSegments; }
    bool hasCatalogRestriction() const noexcept {
      return cachedMembership ? cachedMembership->catalogRestricted() : !consumerSegments.all();
    }
    // A filter may narrow which segments will score. How frequent words are,
    // and which spellings that chooses, still describes the whole reader.
    Context& wholeReader() { return hasCatalogRestriction() ? *create(&arena(), planningContext()) : *this; }
    bool consumesSegment(const IndexReader::Segment& segment) const noexcept {
      return useReads && !useReads->independent ? useReads->use.test((size_t)segment.ord)
                                                 : consumerSegments.test((size_t)segment.ord);
    }

    // The segments a weight built here may be asked about after construction:
    // its entry membership, narrowed by the proof its cached root settles.
    struct ConsumerSegments {
      SegmentSet entry;
      const SegmentUse* use = nullptr;

      bool settled() const noexcept { return !use || use->settled(); }
      bool includes(size_t ord) const noexcept { return entry.test(ord) && (!use || use->test(ord)); }
    };
    ConsumerSegments consumers() const {
      return {consumerSegments, useReads && !useReads->independent ? useReads->retain(pool) : nullptr};
    }

    MultiTermBudget& multiTermBudget() const noexcept {
      return *limits.multiTermBudget;
    }

    TermHeadsSearch& termHeads() { return planning.termHeads(); }
    ColumnCodesSearch& columnCodes() { return planning.columnCodes(); }

    google::protobuf::Arena& arena() const noexcept {
      return allocationArena;
    }

    template <typename Plan, typename Create>
    Plan& getOrCreateLogicalPlan(const Query& query, Create&& create) {
      return planning.getOrCreateLogicalPlan<Plan>(
          query, std::forward<Create>(create));
    }

#ifndef NDEBUG
    bool logicalValidationActive() const {
      return planning.logicalValidationActive();
    }

    void assertLogicalValidation(const Query& query) const {
      planning.assertLogicalValidation(query);
    }
#endif

    FilterCache::Use* getFilterUse(
        const Query& query,
        FilterCache::AdmissionLane lane =
            FilterCache::AdmissionLane::CLAUSE) {
      return planning.getFilterUse(query, lane);
    }

    FilterCache::Use* getFilterUse(
        const Query& query, FilterKeyScope requiredScope,
        FilterCache::AdmissionLane lane) {
      return planning.getFilterUse(query, requiredScope, lane);
    }

    void warn(std::string_view code, std::string_view message) {
      planning.warnOnce(code, message);
    }

    // return number of segments
    size_t numSegments() const noexcept {
      return topReader.segments().size();
    }

    CachedFieldInfo* getCachedFieldInfo(std::string_view field) {
      assertTermPlanning();
#ifndef NDEBUG
      if (verifyReadDeclarationsForTests) checkRead(field, std::nullopt);
#endif
      return termFacts.getCachedFieldInfo(field);
    }

    // The node and its bound streams live through execution in the request's read view.
    const CachedTermInfo* boundTerm(std::string_view field, std::string_view term) const {
      return termFacts.findTerm(field, term);
    }

    // Whether the catalogs or membership overlays prove `term` absent from
    // every segment. False without a membership overlay. Reads no segment data.
    bool termAbsentEverywhere(CachedFieldInfo& field, std::string_view term) {
      assertTermPlanning();
      return termFacts.termAbsentEverywhere(field, term);
    }

    // These binds may retain allocations for sibling weights. A caller must
    // not rewind the request pool across a staged term, stats or norms bind.
    CachedTermInfo* getCachedTerminfo(CachedFieldInfo& field, std::string_view term, uint8_t products) {
      assertTermPlanning();
#ifndef NDEBUG
      if (verifyReadDeclarationsForTests) checkRead(field.segInfos.name(), term, products);
#endif
      return termFacts.getCachedTerminfo(field, term, products, consumerSegments, useReads);
    }

    CachedTermInfo* getDeferredTermInfo(const Query& owner, CachedFieldInfo& field,
                                        std::string_view term, uint8_t products) {
      assertTermPlanning();
#ifndef NDEBUG
      auto* verified = verifyReadDeclarationsForTests ? checkRead(field.segInfos.name(), term, products) : nullptr;
#endif
      return termFacts.getCachedTerminfo(field, term, products, consumerSegments, useReads, deferredOwner == &owner
#ifndef NDEBUG
                                         , verified
#endif
                                         );
    }

    CachedFieldInfo* commonGramFacts(const CachedFieldInfo& parent, bool residentOnly = false) {
      assertTermPlanning();
      return termFacts.commonGramFacts(parent, residentOnly);
    }

    SegmentSet commonGramSegments(const CachedFieldInfo& field, std::span<const int32_t> upper = {}) {
      return SegmentSet::select(retainedReadMemory(), numSegments(), [&](size_t i) {
        if (!(i % 256)) planning.termReadCheckpoint();
        if (!consumerSegments.test(i) || (!upper.empty() && upper[i] == 0)) return false;
        const auto* record = field.segInfos.at(i);
        return record && record->commonGrams();
      });
    }

    TermFactsCache::RetainedWords retainedReadMemory() { return {termFacts}; }
    bool hasTermStats(std::string_view field, std::string_view term) const {
      auto* facts = termFacts.findTerm(field, term);
      return facts && !facts->unresolved;
    }

    CommonGramLookup prepareCommonGram(CachedFieldInfo& field,
        std::string_view first, const CachedTermInfo& firstFacts,
        std::string_view second, const CachedTermInfo& secondFacts, SegmentSet segments, bool residentOnly = false) {
      assertTermPlanning();
      auto pair = termFacts.lookupCommonGramPair(field, first, firstFacts, second, secondFacts, segments, residentOnly);
#ifndef NDEBUG
      if (verifyReadDeclarationsForTests && pair.field && pair.field->staged())
        checkRead(field.segInfos.name(), pair.key, TERM_STATS);
#endif
      return pair;
    }

    void bindReadBatch(std::span<const StreamUse> products) {
      assertTermPlanning();
      termFacts.bindReadBatch(products);
    }

    void bindSelectedStreams(const Query& owner, std::span<StreamUse> products);

    bool lookupTermStats(CachedFieldInfo& field, std::string_view term, Similarity::TermStats& result) {
      assertTermPlanning();
#ifndef NDEBUG
      if (verifyReadDeclarationsForTests) checkRead(field.segInfos.name(), term, TERM_STATS);
#endif
      return termFacts.lookupTermStats(field, term, result);
    }

    // The matches of an unscored term conjunction whose segment was read by group windows.
    DocSet* windowedDocs(const Query& owner, size_t segment) const {
      return termFacts.hasWindows() ? termFacts.windowedDocs(owner, segment) : nullptr;
    }

    bool lookupTermStats(std::string_view field, std::string_view term, Similarity::TermStats& result) {
      assertTermPlanning();
      auto* cached = getCachedFieldInfo(field);
      if (cached != nullptr) return lookupTermStats(*cached, term, result);
      result = {};
      return false;
    }

    void bindFieldNorms(CachedFieldInfo& field) {
      assertTermPlanning();
#ifndef NDEBUG
      if (verifyReadDeclarationsForTests) checkRead(field.segInfos.name(), std::nullopt, FIELD_NORMS);
#endif
      termFacts.bindFieldNorms(field, consumerSegments);
    }

    bool hasLivePosting(const IndexReader::Segment& segment, const DecodedFieldRecord& field,
                        TermsEnum& terms, int32_t deletes) {
      return termFacts.hasLivePosting(segment, field, terms, deletes);
    }

    // A query that scans the field's dictionary holds it first, in one
    // round across segments with the request's other declared reads.
    void bindDictionaries(CachedFieldInfo& field) {
      assertTermPlanning();
#ifndef NDEBUG
      if (verifyReadDeclarationsForTests) checkRead(field.segInfos.name(), std::nullopt, TERM_DICTIONARY);
#endif
      termFacts.bindDictionaries(field, consumerSegments);
    }

    DictionaryBindings bindDictionaryScan(CachedFieldInfo& field, DictionaryScan scan) {
      assertTermPlanning();
#ifndef NDEBUG
      if (verifyReadDeclarationsForTests) {
        checkRead(field.segInfos.name(), std::nullopt, scan.whole() ? TERM_DICTIONARY : 0,
                  scan.interval, scan.segments, scan.automaton);
      }
#endif
      if (scan.whole()) {
        termFacts.bindDictionaries(field, scan.segments);
        return {};
      }
      return termFacts.bindDictionaryScan(field, scan);
    }

    void bindDeferredFieldNorms(const Query& owner, CachedFieldInfo& field) {
      assertTermPlanning();
#ifndef NDEBUG
      auto* verified = verifyReadDeclarationsForTests ? checkRead(field.segInfos.name(), std::nullopt, FIELD_NORMS) : nullptr;
#endif
      if (field.staged()) bindStagedFieldNorms(owner, field
#ifndef NDEBUG
                                               , verified
#endif
                                               );
    }

  private:
    Weight* buildDeferredWeight(Query& query, int32_t flags, float multiplier);
    Weight* buildCachedChild(Query& query, int32_t flags, float multiplier, bool inheritsProof);
    Weight* buildCachedForward(Query& query, int32_t flags, float multiplier);
    Weight* buildCachedUse(Query& query, int32_t flags, float multiplier, SegmentMask* mask,
                           const SegmentUse* inherited = nullptr, TermReadUse* bindingOwner = nullptr,
                           size_t requiredTermFacts = 0);
    void bindStagedFieldNorms(const Query& owner, CachedFieldInfo& field
#ifndef NDEBUG
                             , const VerifiedRead* verified
#endif
                             );
    const VerifiedRead* checkRead(std::string_view field, std::optional<std::string_view> term, uint8_t products = 0,
                                  TermInterval interval = {}, std::optional<SegmentSet> segments = {},
                                  const AutomatonQuery* automaton = nullptr);
  };

  // A weight is created by a query for execution over a specific index
  // It does not have a virtual destructor, so subclasses should be made trivially destructible.
  class Weight : public Query::SegmentSource {
  protected:
    Query::Context& context;
    // Input flags passed to createWeight(), such as NEED_SCORES. These are
    // construction directives; public callers should use traits for properties
    // computed by the weight.
    int32_t inputFlags;
    // Execution traits computed at construction. Default 0 is conservative:
    // no prepare pass and no constant-scoring fast path.
    int32_t traits = 0;
#ifndef NDEBUG
    const Query& owner;
    void assertLogicalDomainConsumption() const;
#endif
  public:
    enum class SparseFilteredTopKFamily {
      CONJUNCTION,
      UNION,
    };

    Weight(Query::Context& context, const Query& query, int32_t inputFlags)
      : context(context), inputFlags(inputFlags)
#ifndef NDEBUG
      , owner(query)
#endif
    {
#ifndef NDEBUG
      assert(!context.planningContext().inLogicalPhase());
      context.assertLogicalValidation(query);
#else
      unused(query);
#endif
    }

    /// Per-segment domains available during prepare(). An empty domain span
    /// means unrestricted aside from whatever the caller applies later.
    /// Canonical predicate preparation may use RAW_MEMBERSHIP: its domains
    /// contain only predicates from the query tree, and the destination owns
    /// liveness. Domain-consuming queries require ordinary live eligibility.
    ///
    /// The following live-domain contract applies to ORDINARY preparation.
    /// Domain contract: a segment's domain, when present, is LIVE-FILTERED -
    /// it is liveDocs intersected with any enclosing filter clauses, and is
    /// the complete eligibility predicate (consumers must not re-check
    /// liveDocs). When the domain covers every live row, its canonical form
    /// is null without deletes and the segment's live docset with deletes.
    ///
    /// fanout permits internal worker tasks, joined before prepare() returns.
    /// A null scope requires synchronous execution on the calling thread.
    struct PrepareContext {
      IndexReader& reader;
      std::span<DocSet* const> domainPerSeg;
      FanoutScope* fanout;
      ExecutionWarnings* warnings;
      SupplierExecutionMode executionMode;
      // A result list's own query and filters: named kNN clauses keep what
      // they select (KnnSelection). Children inherit it.
      bool keepSelections = false;

      PrepareContext(IndexReader& reader, std::span<DocSet* const> domainPerSeg,
                     FanoutScope* fanout, ExecutionWarnings* warnings,
                     SupplierExecutionMode executionMode = SupplierExecutionMode::ORDINARY) noexcept
        : reader(reader), domainPerSeg(domainPerSeg), fanout(fanout), warnings(warnings),
          executionMode(executionMode) {}
    };

    /// Immutable result of prepare() for segment-scorer creation after
    /// whole-index work has completed.
    class PreparedWeight : public Query::SegmentSource {
    public:
      /// Advisory flag for callers that can optimize domain filtering. Return
      /// true only when every emitted doc is already within this
      /// PreparedWeight's PrepareContext construction domain; false is always
      /// safe.
      bool outputIsSubsetOfDomain() const noexcept override { return false; }

      /// Cache provenance for materialized output. The conservative default
      /// prevents a prepared result from being published under a query-only
      /// key unless the implementation affirmatively declares it canonical.
      virtual PreparedDomainDependence domainDependence() const noexcept {
        return PreparedDomainDependence::PREPARE_DOMAIN;
      }
      // Owned retained state only; borrowed input and cache primitives have
      // their own lifetimes/accounting. Callers retaining a selection window
      // can charge its actual size instead of reserving maxDoc-sized sets.
      virtual size_t retainedBytes() const noexcept { return sizeof(PreparedWeight); }
      virtual ~PreparedWeight() = default;
    };

    /// Execution traits computed once at construction. These are a distinct
    /// bit-space from createWeight() input flags: input flags say what the
    /// parent requested, traits say what is true of the built weight.
    static constexpr int32_t NEEDS_PREPARE = 1 << 0;        // needs a whole-index prepare() pass
    // Selects matches inside the prepare domain, directly or through any
    // descendant prepared in it (kNN top-k). Unlike ordinary predicates,
    // exclusions applied after it can change that selection.
    static constexpr int32_t CONSUMES_DOMAIN = 1 << 5;
    static constexpr int32_t OBSERVED_FILTER_CACHE = 1 << 6;
    static constexpr int32_t IS_CONSTANT_SCORING = 1 << 1;  // every matching doc scores the same
    static constexpr int32_t PREFER_PULL_FOR_SPARSE_ARRAY_DOMAIN = 1 << 2;
    static constexpr int32_t MATCHES_ALL_DOCS = 1 << 3;     // matches every doc in the segment
    // The query shape can supply an exact unscored count plus either a
    // competitively pruned scoring pass or a bounded constant-score first-K
    // pass. Profitability and exact-count product availability remain
    // per-segment planner decisions.
    static constexpr int32_t CAN_COMPOSE_EXACT_COUNT_TOPK = 1 << 4;

    /// Raw execution trait bitmask.
    int32_t getFlags() const noexcept { return traits; }

    /// True if this Weight needs prepare() before segment scorer creation.
    bool needsPrepare() const noexcept { return (traits & NEEDS_PREPARE) != 0; }

    bool consumesDomain() const noexcept {
      bool consumes = (traits & CONSUMES_DOMAIN) != 0;
#ifndef NDEBUG
      if (consumes) assertLogicalDomainConsumption();
#endif
      return consumes;
    }

    /// True if every matching doc receives the same score. Leaf terms/phrases
    /// set this when built without NEED_SCORES; wrappers and compounds set it
    /// from their scoring semantics. Advisory: false is always safe.
    bool observesFilterCache() const noexcept { return (traits & OBSERVED_FILTER_CACHE) != 0; }
    bool isConstantScoring() const noexcept { return (traits & IS_CONSTANT_SCORING) != 0; }

    /// The exact per-match contribution, when known without execution.
    virtual std::optional<float> constantContribution() const {
      return needsScores() ? std::nullopt : std::optional<float>(0.0f);
    }

    bool prefersPullForSparseArrayDomain() const noexcept {
      return (traits & PREFER_PULL_FOR_SPARSE_ARRAY_DOMAIN) != 0;
    }

    // Metadata can rule out native exact ranking; a supplier must still certify it.
    virtual bool mayRankScoresExactly(IndexReader::Segment& segment) { return true; }

    bool canComposeExactCountTopK() const noexcept {
      return (traits & CAN_COMPOSE_EXACT_COUNT_TOPK) != 0;
    }

    /// True when every doc in the segment matches, so the domain is already
    /// the match set: callers can take the hit count from the domain's
    /// cardinality and hand the domain straight to sub-ops without iterating.
    /// This is a match-set property only - it says nothing about scores, so a
    /// caller that also wants to shortcut RANKING must check isConstantScoring
    /// (a rescore over a match-all matches everything but reorders it).
    /// Advisory: false is always safe.
    bool matchesAllDocs() const noexcept { return (traits & MATCHES_ALL_DOCS) != 0; }

    /// True when releaseSegmentState() can drop per-segment state that a later
    /// execution on that segment rebuilds (multiterm expansions). A caller
    /// running this weight for many domains of a segment shares that state by
    /// running them in one segment pass. Composites forward to the weights
    /// they release.
    virtual bool hasReleasableSegmentState() const noexcept { return false; }

    // Check whether the weight's execution supports sharing a segment.
    virtual bool canShareSegment(IndexReader::Segment&) const noexcept { return false; }
    // Freeze the existing state at the fork. The fork thaws it even on refusal.
    virtual bool shareSegment(IndexReader::Segment& segment) noexcept { return canShareSegment(segment); }
    // Safe after a refusal and after the last scorer has stopped.
    virtual void unshareSegment(IndexReader::Segment&) noexcept {}

    /// True when the request permits scorer-level competitive pruning.
    bool allowsPruning() const noexcept { return (inputFlags & ALLOW_PRUNING) != 0; }
    bool needsScores() const noexcept { return (inputFlags & NEED_SCORES) != 0; }
    /// Whether scored windows count the matches that they pass over, so that a count
    /// or a domain costs no exhaustive ranking: see BulkScorer::attachTally().
    virtual bool tallies() const noexcept { return false; }
    /// Whether a floor saves little but the prices of matches, since most of them are read
    /// whatever it is. Large segments may then be ranked at the same time. Not so where a
    /// floor also skips ranges, as by the zones of a factor's column.
    virtual bool floorSavesLittle() const noexcept { return tallies(); }

    /// Metadata-only: no supplier, index walks, locks or cardinality counts.
    /// Levels name the work a count still needs; within a request a level only
    /// gets cheaper. METADATA is exact from header totals or facts the request
    /// already computed; SUPPLIER resolves at supplier construction;
    /// INDEX_WALK walks index structure (crossing leaves, term dictionaries),
    /// so probes stop before it; ITERATE is a bound.
    /// Resolvable non-metadata shortcuts name the leaf that resolves them.
    /// Execution may resolve more than this metadata proves.
    CountShortcut countShortcut(IndexReader::Segment& segment, DocSet* domain) {
      if (provenEmpty(segment)) return {0, CountHow::METADATA};
      return countShortcutImpl(segment, domain);
    }

    virtual CountShortcut countShortcutImpl(IndexReader::Segment& segment,
                                         DocSet* domain) {
      return countBound(segment, domain, segment.maxDoc());
    }

    /// Policy family for choosing the sparse-filtered top-k density knee.
    /// Existing and ineligible weights retain the conjunction-family default.
    virtual SparseFilteredTopKFamily sparseFilteredTopKFamily() const noexcept {
      return SparseFilteredTopKFamily::CONJUNCTION;
    }

    /// A-priori cost of the folded filter clause for a scored query that may
    /// profitably abandon top-k pruning, or -1 when this weight's shape is not
    /// eligible. Supplier construction can materialize filters, so this probe
    /// must honor membership just like scorerSupplier and countShortcut.
    int64_t sparseFilteredTopKCost(MemPool& target, IndexReader::Segment& segment) {
      return provenEmpty(segment) ? 0 : sparseFilteredTopKCostImpl(target, segment);
    }

    virtual int64_t sparseFilteredTopKCostImpl(
        MemPool& target, IndexReader::Segment& segment) {
      unused(target, segment);
      return -1;
    }

    /// Optional execution-time preparation for weights that need the domain for
    /// all segments before they can create a scorer for any individual segment,
    /// such as shard-level kNN over a filtered domain.
    ///
    /// Threading contract: prepare() may run on TBB worker tasks, concurrently
    /// with prepare() for other weights from the same request. Implementations
    /// must not mutate Query::Context state or allocate from context.pool here:
    /// Context and its MemPool are request-scoped but not synchronized. Use
    /// stack, std containers, a local MemPool, or thread-local MemPool guards
    /// for prepare-only temporaries. Any state needed after prepare() returns
    /// must be owned by the returned PreparedWeight or another synchronized
    /// request object.
    ///
    /// The returned PreparedWeight may later be asked to create per-segment
    /// scorers from segment tasks, so createScorer() should treat its stored
    /// prepared state as read-only.
    std::unique_ptr<PreparedWeight> prepare(PrepareContext& ctx) {
      auto prepared = prepareImpl(ctx);
      if (prepared) {
        prepared->membership = membership;
#ifndef NDEBUG
        prepared->intrinsicMembership = intrinsicMembership;
#endif
      }
      return prepared;
    }

    virtual std::unique_ptr<PreparedWeight> prepareImpl(PrepareContext& ctx) {
      unused(ctx);
      return nullptr;
    }

    // NOTE: no virtual destructor, so subclasses should be made trivially destructible
  };

  static inline bool disableCandidateLeapfrogForTests = false;

  // NOTE: no virtual destructor, so subclasses of Scorer should be made trivially destructible
  class Scorer {
  public:
    virtual int32_t next() = 0;
    virtual int32_t advance(int32_t target) {
      // Strict advance: callers must pass a target beyond the current doc.
      assert(docId() < target);
      int32_t doc;
      while ((doc = next()) < target) {}
      return doc;
    }
    /// doc we are positioned on
    virtual int32_t docId() = 0;
    /// Iteration contract: a consumer picks exactly one protocol for a scorer
    /// lifetime. Exact iteration uses next()/advance(). A plan that selects
    /// private two-phase iteration instead drives
    /// approximation*()+matches(), while external two-phase iteration drives
    /// every enum returned by approximationEnums() and calls matchesAt(). The
    /// protocols must not be mixed. A non-empty approximationEnums() exposes
    /// distinct iterators
    /// whose conjunction is an externally drivable superset of the scorer's
    /// exact matches. It need not be the same approximation used by
    /// approximation*(): wrappers may expose a child's iterators and retain
    /// dynamic restrictions for matchesAt(). A consumer may drive the enums
    /// and call matchesAt() only after all are on that doc. A successful
    /// matchesAt(doc) leaves docId()==doc and score state ready. Verification
    /// must be idempotent for the current doc, or the consumer must call it at
    /// most once per approximation doc. score() is only valid after a
    /// successful match.
    virtual int32_t approximationNext() {
      return next();
    }
    virtual int32_t approximationAdvance(int32_t target) {
      return advance(target);
    }
    virtual int32_t approximationDocId() {
      return docId();
    }
    virtual std::span<DocsPosEnum*> approximationEnums() {
      return {};
    }
    virtual bool matches() {
      return true;
    }
    virtual bool matchesAt(int32_t doc) {
      unused(doc);
      assert(false);
      std::unreachable();
    }
    /// Flat SHOULD clauses that this scorer merges as a disjunction. Consumers
    /// may decompose the scorer only when they understand every returned child;
    /// an empty span keeps the scorer opaque.
    virtual std::span<Scorer*> flatDisjunctionScorers() {
      return {};
    }
    /// Flat MUST clauses whose conjunction exactly matches this scorer without
    /// verification. Consumers may decompose the scorer only when they
    /// understand every returned child; an empty span keeps it opaque.
    virtual std::span<Scorer*> flatConjunctionScorers() {
      return {};
    }
    /// Record that an exclusion builder committed to this scorer's window
    /// fill protocol. Most scorers have no per-decision instrumentation.
    virtual void recordWindowFilterCommit(bool supported) const {
      unused(supported);
    }
    /// Optional docs-only probe specialization. WindowFilter falls back to
    /// exact advance() when an opted-in scorer does not expose one.
    virtual DocsFreqEnum* windowFilterProbeDocsEnum() {
      return nullptr;
    }
    virtual float matchCost() {
      return 0.0f;
    }
    /// term frequency for current doc
    virtual float score() = 0;
    /// The exact score contributed by every match, when it is uniform for this
    /// scorer. Consumers must not infer this capability from numeric bounds.
    virtual std::optional<float> constantContribution() const {
      return std::nullopt;
    }
    /// The first candidate at or after index that a scorer on doc current can
    /// still match.
    static int32_t leapfrogCandidate(
        const int32_t* docs, int32_t size, int32_t index, int32_t current) {
      if (disableCandidateLeapfrogForTests || current <= docs[index]) {
        return index;
      }
      if (current == PostingsReader::END) {
        return size;
      }
      const int32_t* found = screaming::gallopLowerBound(
          docs + index, docs + size, current);
      return (int32_t) (found - docs);
    }
    /// Sweep this single-phase scorer over a sorted candidate buffer.
    ///
    /// For every candidate doc that this scorer matches, add score() into the
    /// parallel scores[] slot. When required is false the candidate buffer is
    /// left in place and size is returned. When required is true, non-matching
    /// docs are removed from docs[]/scores[] in-place and the compacted size is
    /// returned.
    ///
    /// Protocol rule: the default implementation drives exact advance()+score()
    /// for this scorer lifetime. Do not call it on a scorer that is already
    /// being consumed through approximation*()+matches() unless this method is
    /// first made explicitly two-phase-aware.
    virtual int32_t applyToCandidates(int32_t* docs, float* scores,
                                      int32_t size, bool required) {
      assert(size >= 0);
      int32_t write = 0;
      int32_t current = docId();
      for (int32_t i = 0; i < size; i++) {
        i = leapfrogCandidate(docs, size, i, current);
        if (i == size) break;
        int32_t target = docs[i];
        if (current < target) current = advance(target);
        if (current != target) continue;
        scores[i] += score();
        if (required && write != i) {
          docs[write] = target;
          scores[write] = scores[i];
        }
        write++;
      }
      return required ? write : size;
    }
    /// Fill up to count unvisited matches below upTo, including a current
    /// posting that has not already been consumed by a fill. The next fill
    /// continues at the first unvisited posting. docId() may hold the last
    /// consumed posting or an unvisited lookahead, so callers own their resume
    /// bound (e.g. last emitted doc + 1 for a full window). next() still moves
    /// strictly past docId(); use another fill to continue either cursor form.
    virtual int32_t fillScoreBlock(int32_t* docs, float* scores, int32_t count, int32_t upTo) {
      assert(count >= 0);
      int32_t filled = 0;
      int32_t doc = docId();
      if (doc < 0) {
        doc = next();
      }
      while (filled < count && doc < upTo) {
        docs[filled] = doc;
        scores[filled] = score();
        filled++;
        doc = next();
      }
      return filled;
    }
    /// fillScoreBlock emitting only the docs the probe accepts, up to count of
    /// them, with the same consumption and resume contract. This default
    /// scores every match, then compacts; override it where a match can be
    /// tested before it is scored.
    virtual int32_t fillAcceptedScoreBlock(int32_t* docs, float* scores, int32_t count,
                                           int32_t upTo, DocSetProbe& accepted) {
      int32_t filled = 0;
      int32_t n;
      while (filled < count
             && (n = fillScoreBlock(docs + filled, scores + filled, count - filled, upTo)) > 0) {
        int32_t write = filled;
        for (int32_t i = filled; i < filled + n; i++) {
          if (accepted.get(docs[i])) {
            docs[write] = docs[i];
            scores[write] = scores[i];
            write++;
          }
        }
        filled = write;
      }
      return filled;
    }
    /// OR this scorer's matches in [windowStart, windowEnd) into windowBits,
    /// bit i for doc windowStart + i; no bit at or past windowEnd - windowStart
    /// is set. Windows arrive forward only but need not be contiguous: a
    /// consumer may skip windows, and the next fill resumes at its own start.
    /// A first window may begin before docId(); docs before it are decided,
    /// and their bits may be missing.
    /// Afterwards docId() is not past the next match at or behind windowEnd,
    /// and never further back than before.
    virtual void fillWindowBits(std::span<uint64_t> windowBits, int32_t windowStart,
                                int32_t windowEnd) {
      skipCount(SkipStats::countBulkFillCalls);
      int32_t target = windowStart;
      while (target < windowEnd) {
        int32_t doc = advanceWindow(target, windowEnd);
        if (doc >= windowEnd) break;
        int32_t index = doc - windowStart;
        windowBits[(size_t) (index >> 6)] |= 1ULL << (index & 63);
        target = doc + 1;
      }
    }
    /// A floor on this scorer's own output score. It may be ignored; honoring
    /// it must preserve competitive documents. Profitability belongs to plans.
    /// A match whose score is below it can have any lower one instead, but not a
    /// higher one: a lower limit, such as min_score, still has to leave it out.
    /// It has to be finite, because parents go on to compute with it.
    virtual void setMinCompetitiveScore(float minScore) {
      unused(minScore);
    }
    /// Floors of single documents, in units of this scorer's own output score,
    /// before anything is read. As with the floor above, it may leave out the
    /// matches below them, or ignore them.
    virtual void attachScoreFloors(ScoreFloorProvider* provider) {
      unused(provider);
    }
    virtual float getMaxScore(int32_t upTo) {
      unused(upTo);
      return std::numeric_limits<float>::infinity();
    }
    virtual float refineMaxScore(int32_t upTo) {
      return getMaxScore(upTo);
    }
    virtual ScoreBounds getScoreBounds(int32_t upTo) {
      unused(upTo);
      return ScoreBounds::unknown();
    }
    virtual ScoreBounds refineScoreBounds(int32_t upTo) {
      return getScoreBounds(upTo);
    }
    virtual int32_t advanceShallow(int32_t target) {
      unused(target);
      return PostingsReader::END;
    }
    virtual float getMaxScoreForSetup(int32_t upTo) {
      skipCount(SkipStats::maxScoreSetupFallbackBlockBounds);
      return getMaxScore(upTo);
    }
    virtual int32_t advanceShallowForSetup(int32_t target) {
      skipCount(SkipStats::maxScoreSetupFallbackBlockBounds);
      return advanceShallow(target);
    }
    virtual std::string_view pruningBlockerForDebug() const {
      return {};
    }

    // Keep only matching candidates in a window-relative mask. Membership
    // verification is bounded to the set bits; gaps must not be scanned.
    // Set bits must name valid, monotonically visited docids (padding zero).
    // Candidates before docId() are decided. The last candidate may be asked
    // about again, and docs behind it are still open, also inside the mask.
    // Like advanceWindow, this can leave an unconfirmed approximation cursor;
    // continue through bounded membership, not docId()/score() or next().
    virtual void intersectCandidateBits(std::span<uint64_t> words, int32_t min) {
      for (size_t w = 0; w < words.size(); w++) {
        uint64_t candidates = words[w];
        while (candidates != 0) {
          int32_t bit = (int32_t)std::countr_zero(candidates);
          int32_t doc = min + (int32_t)(w * 64) + bit;
          if (advanceWindow(doc, doc + 1) != doc) words[w] &= ~(1ULL << bit);
          candidates &= candidates - 1;
        }
      }
    }

    // Frequency-preserving bit production for a consumer that keeps scoring.
    // Membership fills may discard frequency state; this default retains it.
    virtual void fillScoredWindowBits(std::span<uint64_t> words,
                                      int32_t start, int32_t end) {
      if (start >= end) return;
      if (docId() < start) advance(start);
      int32_t docs[Postings::DOCS_BLOCK_SIZE];
      float scores[Postings::DOCS_BLOCK_SIZE];
      int32_t n;
      while ((n = fillScoreBlock(docs, scores, Postings::DOCS_BLOCK_SIZE, end)) > 0) {
        for (int32_t i = 0; i < n; i++) {
          int32_t bit = docs[i] - start;
          words[(size_t) bit >> 6] |= 1ULL << (bit & 63);
        }
      }
    }

    // Normalize a pending scored probe once before a terminal membership
    // drain. Only exhaustive scored prefixes may enter this protocol; scoring
    // can resume only after reset. Owners forward to their owned children,
    // never to separately exposed approximation aliases.
    [[gnu::cold]] virtual void prepareMembership() {}

    // Restore unpositioned state for a new protocol epoch, without matching
    // or allocating. The resolved plan owns the capability; resetting an
    // owner also resets its exposed approximation/probe aliases.
    [[gnu::cold]] virtual void reset() {
      assert(false);
      std::unreachable();
    }

    // Membership-window protocol: return a confirmed match in [min, max),
    // or a resume point >= max. Verification must not inspect docs outside
    // that span. Navigation may leave an unverified approximation at/after
    // max, so consumers must call this again even when docId() >= min.
    // Consumers also ask from before the last answer: a union goes on behind
    // its own doc, whatever its members returned. Docs before the last answer
    // are decided. The answer is then that doc again or a later one, never an
    // earlier one: an exclusion around the scorer has moved past those.
    // They also ask again about a doc: for a candidate, then to confirm it,
    // and once more after a partner caught up. So a scorer verifies a doc at
    // most once, and asking again about the last doc it decided costs nothing;
    // otherwise the repeats multiply with every level of nesting. The default
    // below calls matches() again, so one that does more than read the doc's
    // values has to remember its answer.
    // This protocol composes with fillWindowBits. After prepareMembership it
    // can drain an exhaustive scored prefix; scoring resumes only after reset. A
    // composite retains ownership of externally driven aliases while draining.
    // The default walks the private approximation and verifies only inside the
    // span, which for a single-phase scorer is exact advance(). Composites
    // with their own verification order override it; ordinary next()/advance()
    // remain unchanged.
    virtual int32_t advanceWindow(int32_t min, int32_t max) {
      if (min >= max) return max;
      int32_t doc = approximationDocId();
      if (doc < min) doc = approximationAdvance(min);
      while (doc < max && !matches()) doc = approximationNext();
      return doc;
    }

    // Bounded private approximation for membership conjunctions. An exact
    // bounded result is a valid default; cheap approximations override this
    // so other clauses can reject a candidate before verification. Confirm
    // via advanceWindow(doc, doc + 1), not competitive matches() state.
    virtual int32_t advanceApproximationWindow(int32_t min, int32_t max) {
      return advanceWindow(min, max);
    }

    // Apply a required clause with an inclusive floor for its own score
    // at each candidate. Scorers without early pricing bounds may ignore
    // the floors. The caller still checks its combined score.
    virtual int32_t applyToCandidatesWithFloors(int32_t* docs, float* scores,
                                               std::span<const float> floors) {
      return applyToCandidates(docs, scores, (int32_t)floors.size(), true);
    }

    // NOTE: no virtual destructor, so subclasses should be made trivially destructible
  };

  // Metadata-only rejection, independent of exact/scoring cursor state. A
  // possible run is a superset of matches; [target, begin) is proven empty.
  class MembershipProof {
  protected:
    struct Range { int32_t begin, end; };

  private:
    Range possible{0, 0};
    int32_t knownFrom = 0;

    [[gnu::noinline]] int32_t seekPossible(int32_t target) {
      if (target == PostingsReader::END) return target;
      if (target >= knownFrom && target < possible.begin) return possible.begin;
      possible = nextRange(target);
      knownFrom = target;
      assert(possible.begin >= target && possible.end >= possible.begin);
      assert(possible.end > target);
      return possible.begin;
    }

  protected:
    // Targets can move backward when a prepared window is intersected.
    virtual Range nextRange(int32_t target) = 0;

  public:
    virtual void reset() { possible = {0, 0}; knownFrom = 0; }

    [[gnu::always_inline]] int32_t nextPossible(int32_t target) {
      assert(target >= 0);
      if (target >= possible.begin && target < possible.end) return target;
      return seekPossible(target);
    }

    // After nextPossible(base) == base, [base, possibleEnd()) needs no mask.
    int32_t possibleEnd() const { return possible.end; }

    [[gnu::noinline]] void intersect(std::span<uint64_t> words, int32_t base) {
      int32_t end = (int32_t)std::min<int64_t>(PostingsReader::END,
          (int64_t)base + (int64_t)words.size() * 64);
      if (base >= possible.begin && end <= possible.end) return;
      for (int32_t doc = base; doc < end;) {
        int32_t next = nextPossible(doc);
        int32_t stop = std::min(next, end);
        if (doc < stop) {
          int32_t first = doc - base;
          int32_t last = stop - base - 1;
          int32_t firstWord = first >> 6;
          int32_t lastWord = last >> 6;
          uint64_t firstMask = ~0ULL << (first & 63);
          uint64_t lastMask = ~0ULL >> (63 - (last & 63));
          if (firstWord == lastWord) {
            words[(size_t)firstWord] &= ~(firstMask & lastMask);
          } else {
            words[(size_t)firstWord] &= ~firstMask;
            std::fill(words.begin() + firstWord + 1, words.begin() + lastWord, 0);
            words[(size_t)lastWord] &= ~lastMask;
          }
        }
        if (next >= end) break;
        doc = std::min(possible.end, end);
      }
    }
  };

  /// A segment-pool-owned, single-consumption scorer construction token.
  /// Resolving records the exact shape, demand, and supplier cost before any
  /// scorer is built. A parent may retain the token, but must consume it at
  /// most once and before the segment pool is rewound.
  // NOTE: no virtual destructor; plans are pool-owned and never deleted
  // through this type.
  // A parent can offer floors for this scorer at construction. The factory
  // may inspect the unwrapped scorer's bounds and decline the offer.
  using ScoreFloorFactory = std::function_ref<ScoreFloorProvider*(Scorer&)>;
  class ScorerPlan {
    PlanContext planContext;
    ScorerShape recordedShape;
    int64_t resolvedCost;
    bool consumed = false;

    void consume() {
      assert(!consumed);
      consumed = true;
    }

  protected:
    ScorerPlan(const PlanContext& planContext,
               const ScorerShape& recordedShape, int64_t resolvedCost)
      : planContext(planContext), recordedShape(recordedShape),
        resolvedCost(resolvedCost) {
      assert(recordedShape.membershipConsumption != MembershipConsumption::EITHER);
      assert(planContext.membershipConsumption == MembershipConsumption::EITHER
          || planContext.membershipConsumption == recordedShape.membershipConsumption);
    }

    virtual Scorer* buildScorer(MemPool& targetPool) = 0;
    virtual Scorer* buildScorer(MemPool& targetPool, ScoreFloorFactory*) {
      return buildScorer(targetPool);
    }
    virtual Scorer* buildIndependentScorer(MemPool& targetPool) {
      unused(targetPool);
      return nullptr;
    }
    virtual DocsOnlyEnum* buildDocsOnlyEnum(MemPool& targetPool) {
      unused(targetPool);
      return nullptr;
    }

    const PlanContext& context() const noexcept { return planContext; }

    bool unscoredResetUse() const noexcept {
      return planContext.demand.horizon != ExecutionUse::SCORED_WINDOWS
          && planContext.demand.horizon != ExecutionUse::EXACT_CANDIDATE_SCORING;
    }

  public:
    ScorerPlan(const ScorerPlan&) = delete;
    ScorerPlan& operator=(const ScorerPlan&) = delete;
    ScorerPlan(ScorerPlan&&) = delete;
    ScorerPlan& operator=(ScorerPlan&&) = delete;

    const ScorerShape& shape() const noexcept { return recordedShape; }
    const Demand& demand() const noexcept { return planContext.demand; }
    // What the built scorer iterates as a conjunction lead: its matches, or
    // for a two-phase scorer its approximation, which the supplier's match
    // estimate can understate. Conjunctions order their clauses by it.
    int64_t cost() const noexcept { return resolvedCost; }
    // Inspect the resolved graph only when reuse is requested. Computing
    // this recursively during construction taxes ordinary forward searches.
    // Like build(), this borrows the originating supplier graph; keep that
    // graph alive while consulting the plan, including after consumption.
    [[gnu::cold]] virtual bool supportsReset() const noexcept { return false; }

    // Exact membership retained by the resolved plan, possibly only after
    // build(). A consumer may borrow it for independent candidate probes.
    virtual DocSet* exactDocSet() const { return nullptr; }

    // An optional independent resource. Only consumers that schedule from
    // proofs build it; constructing a scorer does not change its protocols.
    virtual MembershipProof* buildMembershipProof(MemPool& targetPool) {
      unused(targetPool);
      return nullptr;
    }

    Scorer* build(MemPool& targetPool) {
      consume();
      return buildScorer(targetPool);
    }

    Scorer* build(MemPool& targetPool, ScoreFloorFactory factory) {
      consume();
      return buildScorer(targetPool, &factory);
    }

    Scorer* buildIndependent(MemPool& targetPool) {
      consume();
      return buildIndependentScorer(targetPool);
    }

    DocsOnlyEnum* buildDocsOnly(MemPool& targetPool) {
      consume();
      return buildDocsOnlyEnum(targetPool);
    }
  };

  /// Base for scorers whose every match scores the same constant: a flat,
  /// exact bound with no shallow structure. Once the collector's floor rises
  /// above the constant no remaining doc can compete (ties stay competitive,
  /// same convention as impact skipping), so setMinCompetitiveScore calls
  /// exhaust(). The hint is advisory: subclasses that can end future
  /// iteration for free override exhaust() to clamp an existing bound (the
  /// current position stays valid; only future iteration ends). The default
  /// ignores it - a per-call exhausted test on the hot iteration paths costs
  /// far more than the latch ever saves (measured on the zone-map and
  /// full-scan range arms).
  class ConstantScorer : public Scorer {
  protected:
    float constantScore;

    explicit ConstantScorer(float constantScore) : constantScore(constantScore) {}

    virtual void exhaust() {}

  public:
    float score() override { return constantScore; }
    std::optional<float> constantContribution() const override {
      return constantScore;
    }
    void setMinCompetitiveScore(float minScore) override {
      if (minScore > constantScore) exhaust();
    }
    float getMaxScore(int32_t upTo) override {
      unused(upTo);
      return constantScore;
    }
    ScoreBounds getScoreBounds(int32_t upTo) override {
      unused(upTo);
      return ScoreBounds::exact(constantScore);
    }
    float getMaxScoreForSetup(int32_t upTo) override {
      unused(upTo);
      return constantScore;
    }
    int32_t advanceShallowForSetup(int32_t target) override {
      unused(target);
      return PostingsReader::END;
    }
  };
};

// The floor a clause must reach for a doc to make `theta` when the rest of
// the doc's score is at most `othersMax`, out of `clauses` summed scores; -inf
// when no floor is proven. A float sum of n terms can exceed the exact sum by
// about n float ulps of the total, so theta is lowered by that much, as the
// compound scorers' scoreBoundFactor does, and by a margin on top. A positive
// floor implies othersMax < theta, so a doc missing the clause cannot compete
// and dropping the clause's low-scoring matches only drops docs below theta.
inline float clauseFloor(float theta, double othersMax, size_t clauses) {
  if (!(theta > 0.0f) || !std::isfinite(othersMax) || !std::isfinite(theta)) {
    return -std::numeric_limits<float>::infinity();
  }
  othersMax = std::max(0.0, othersMax);
  double factor = 1.0 + (double)(clauses + 1) * 0x1p-24;
  double floor = (double)theta / factor - othersMax
      - ((double)std::abs(theta) + std::abs(othersMax)) * 1e-6;
  return floor > 0.0 ? (float)floor : -std::numeric_limits<float>::infinity();
}

// A setup-time choice of a clause and the fixed bound on all other scores.
struct ClauseFloorTarget {
  Query::Scorer* scorer;
  double othersMax;
};

inline std::span<ClauseFloorTarget> makeClauseFloorTargets(
    MemPool& pool, std::span<Query::Scorer* const> clauses,
    std::span<const float> clauseMax, std::span<const uint8_t> floorPays,
    double extraMax = 0.0) {
  if (floorPays.empty()) return {};
  assert(clauses.size() == clauseMax.size());
  assert(clauses.size() == floorPays.size());
  size_t count = std::count_if(floorPays.begin(), floorPays.end(),
                               [](uint8_t pays) { return pays != 0; });
  if (count == 0) return {};
  auto targets = pool.make_span<ClauseFloorTarget>(count);
  size_t at = 0;
  for (size_t i = 0; i < clauses.size(); i++) {
    if (!floorPays[i]) continue;
    // Clamp the extra contribution before summing to avoid cancellation.
    double others = extraMax < 0.0 ? 0.0 : extraMax;
    for (size_t j = 0; j < clauseMax.size(); j++) {
      if (j != i) others += (double)clauseMax[j];
    }
    if (std::isfinite(others)) targets[at++] = {clauses[i], others};
  }
  return targets.first(at);
}

inline void forwardClauseFloors(std::span<const ClauseFloorTarget> targets,
                                float theta, size_t clauses) {
  for (const auto& target : targets) {
    float floor = clauseFloor(theta, target.othersMax, clauses);
    if (floor > 0.0f) target.scorer->setMinCompetitiveScore(floor);
  }
}

const Query* peelBoost(const Query* query, float& boost);
Query* peelBoost(Query* query, float& boost);
bool sameScoringClause(const Query* a, const Query* b);
uint64_t scoringClauseHash(const Query* query);
Query::ScoreProfile scoreProfile(const Query& query);
size_t scoresAdded(const Query& query);
bool scoresUniformly(Query& query);
enum class DomainConsumer { ANY, POSITIVE_KNN };
bool logicalConsumesDomain(const Query& query, DomainConsumer match = DomainConsumer::ANY);
bool canOmitWeightForCacheFirstMembership(const Query& query);
bool exactDomainIdentity(const Query& query);
bool directCountAvailable(const Query& query, IndexReader& reader);
Query::VerificationWork membershipVerificationWork(const Query& query);

inline void Query::validateLogical(
    PlanningContext& context, float multiplier) const {
  quiet |= context.quiet;
  PlanningContext::QuietScope scope(context, quiet);
  uint64_t before = context.preparationVisits;
  validateLogicalImpl(context, multiplier);
#ifndef NDEBUG
  context.recordLogicalValidation(*this);
#endif
  preparation = context.preparationVisits == before
      ? Preparation::UNNEEDED : Preparation::REQUIRED;
}

// Reusable word intersection of scorer memberships over one L1-sized window.
class WindowBitIntersection {
  static constexpr int32_t kWindowSize = DocsEnumMeta::L1_DOCS;
  static constexpr int32_t kWindowWords = kWindowSize / 64;
  static_assert((kWindowSize % 64) == 0);

  std::span<uint64_t> currentBits;
  std::span<uint64_t> scratchBits;

public:
  WindowBitIntersection() = default;

  explicit WindowBitIntersection(MemPool& pool) {
    initialize(pool);
  }

  void initialize(MemPool& pool) {
    assert(currentBits.empty() && scratchBits.empty());
    currentBits = pool.make_span<uint64_t>((size_t) kWindowWords);
    scratchBits = pool.make_span<uint64_t>((size_t) kWindowWords);
  }

  int32_t prepare(std::span<Query::Scorer*> scorers, int32_t start, int32_t end) {
    return intersect<false>(scorers, start, end);
  }

  // Scored intersections may return to ordinary score production in the
  // next window: keep frequencies and child iteration ownership intact,
  // where membership fills may discard them. Rare, so out of line; the
  // membership kernel above keeps its own inlining at its call sites.
  [[gnu::noinline]] int32_t prepareScored(std::span<Query::Scorer*> scorers,
                                          int32_t start, int32_t end) {
    return intersect<true>(scorers, start, end);
  }

private:
  template <bool scored>
  LUXIR_INLINE int32_t intersect(std::span<Query::Scorer*> scorers,
                                 int32_t start, int32_t end) {
    assert(!scorers.empty());
    assert(currentBits.size() == kWindowWords);
    assert(start >= 0);
    assert(end >= start);
    assert(end - start <= kWindowSize);
    // Local, as the stores of the loops could change the members.
    std::span<uint64_t> current = currentBits;
    std::span<uint64_t> scratch = scratchBits;

    auto fill = [&](Query::Scorer* scorer, std::span<uint64_t> words) {
      if constexpr (!scored) {
        scorer->fillWindowBits(words, start, end);
      } else {
        scorer->fillScoredWindowBits(words, start, end);
      }
    };
    std::fill(current.begin(), current.end(), 0);
    fill(scorers[0], current);
    for (size_t i = 1; i < scorers.size(); i++) {
      // A membership intersection stops at its first empty result; the
      // skipped filters resume at a later window, and only the window's
      // words hold bits (fillWindowBits). OR them without branching, so
      // where the first set word lands steers no branch.
      if constexpr (!scored) {
        uint64_t live = 0;
        size_t words = (size_t) (end - start + 63) >> 6;
        for (size_t word = 0; word < words; word++) live |= current[word];
        if (live == 0) return 0;
      }
      std::fill(scratch.begin(), scratch.end(), 0);
      fill(scorers[i], scratch);
      for (size_t word = 0; word < current.size(); word++) {
        current[word] &= scratch[word];
      }
    }

    int32_t card = 0;
    for (uint64_t bits : current) {
      card += (int32_t) std::popcount(bits);
    }
    return card;
  }

public:
  std::span<const uint64_t> bits() const {
    return currentBits;
  }

  void intersect(std::span<uint64_t> bits) const {
    assert(bits.size() == currentBits.size());
    for (size_t word = 0; word < bits.size(); word++) {
      bits[word] &= currentBits[word];
    }
  }
};

// Intersection of direct filters, either by filling an L1-sized window or
// probing ordered candidates. Fill-mode accepts() requires a prepared window.
class WindowFilter {
  static constexpr int32_t kWindowSize = DocsEnumMeta::L1_DOCS;

  std::span<Query::Scorer*> scorers;
  std::span<DocsFreqEnum*> probeEnums;
  WindowBitIntersection bitIntersection;
  DocSet* exact = nullptr;
  DomainWindow exactWindow;
  std::span<uint64_t> exactScratch;
  DomainWindow::Mask accepted;  // of the prepared window, or a whole probed set
  int32_t windowStart = 0;
  int32_t windowEnd = 0;
  bool probeMode;
  // Segment-wide COST ESTIMATE of the filter (from its supplier), which is a
  // different thing from this class's deliberate lack of windowed cardinality:
  // consumers use it to price whole-segment routing, never to answer accepts().
  int64_t filterCost = 0;

public:
  [[gnu::cold]] void prepareMembership() {
    for (Query::Scorer* scorer : scorers) scorer->prepareMembership();
  }

  [[gnu::cold]] void reset() {
    for (Query::Scorer* scorer : scorers) scorer->reset();
    windowStart = windowEnd = 0;
    exactWindow = {};
    if (!probeMode) accepted = {};
  }

  // A finished set. Only a bitmap can be probed.
  WindowFilter(MemPool& pool, DocSet& exact, bool probeMode = false)
      : exact(&exact),
        exactScratch(asArray(&exact) == nullptr ? std::span<uint64_t>{}
                     : pool.make_span<uint64_t>(kWindowSize / 64)),
        probeMode(probeMode), filterCost(exact.card()) {
    assert(!probeMode || exact.type == DocSet::BITSET);
    if (probeMode) {
      const auto& bits = ((const BitDocSet&) exact).bits();
      accepted = {{bits.words, FixedBitSet::sizeInWords(bits.size())}, 0};
    }
  }

  DocSet* exactDocSet() const { return exact; }

  WindowFilter(MemPool& pool, std::span<Query::Scorer*> scorers,
               bool probeMode = false, int64_t filterCost = 0)
      : scorers(scorers),
        probeEnums(pool.make_span<DocsFreqEnum*>(scorers.size())),
        probeMode(probeMode), filterCost(filterCost) {
    assert(!scorers.empty());
    if (!probeMode) bitIntersection.initialize(pool);
    for (size_t i = 0; i < scorers.size(); i++) {
      probeEnums[i] = scorers[i]->windowFilterProbeDocsEnum();
    }
  }

  bool probes() const {
    return probeMode;
  }

  bool requiresBoundedWindow() const {
    return !probeMode && (exact == nullptr || exact->type == DocSet::ARRAY);
  }

  int64_t cost() const {
    return filterCost;
  }

  // False if the window has no accepted doc.
  bool prepare(int32_t start, int32_t end) {
    assert(start >= 0);
    assert(end >= start);
    assert(!requiresBoundedWindow() || end - start <= kWindowSize);
    windowStart = start;
    windowEnd = end;

    if (probeMode) return end > start;
    if (exact != nullptr) {
      auto mask = exactWindow.prepareMask(exact, exactScratch, start, end);
      if (!mask) {
        windowEnd = start;  // nothing to ask about
        return false;
      }
      accepted = *mask;
      return true;
    }
    int32_t card = bitIntersection.prepare(scorers, start, end);
    accepted = {bitIntersection.bits(), start};
    return card != 0;
  }

  // The first member of a finished set in [min, max), or max. Its cursor stands
  // there already after a window without members. Other filters answer min.
  int32_t nextMember(int32_t min, int32_t max) {
    return exact == nullptr ? min : exactWindow.nextMember(*exact, min, max);
  }

  // A borrowed bitmap has words even in probe mode. Other filters expose
  // words only after a successful fill.
  DomainWindow::Mask mask() const {
    assert(exact != nullptr || !probeMode);
    return accepted;
  }

  bool accepts(int32_t doc) const {
    assert(!probeMode);
    assert(doc >= windowStart && doc < windowEnd);
    return accepted.get(doc);
  }

  // Candidates must arrive in ascending order. Each filter scorer advances
  // monotonically, so a later fill resumes from the resulting cursor without
  // materializing any skipped probe window. Term scorers expose their
  // postings enum for the docs-only fast path; other scorers verify only
  // the candidate, through the same bounded protocol as window fill.
  bool acceptsProbe(int32_t doc) {
    if (exact != nullptr) return accepted.get(doc);
    assert(probeEnums.size() == scorers.size());
    for (size_t i = 0; i < scorers.size(); i++) {
      DocsFreqEnum* docsEnum = probeEnums[i];
      int32_t filterDoc;
      if (docsEnum == nullptr) {
        filterDoc = scorers[i]->advanceWindow(doc, doc + 1);
      } else {
        filterDoc = docsEnum->docId();
        if (filterDoc < doc) filterDoc = docsEnum->advanceDocOnly(doc);
      }
      if (filterDoc != doc) {
        return false;
      }
    }
    return true;
  }

  // Probe windows need no preparation. Set bits must be valid docids and
  // successive calls must consume candidates in ascending order.
  void intersect(std::span<uint64_t> bits, int32_t base) {
    if (!probeMode) {
      assert(base == windowStart);
      if (exact == nullptr) bitIntersection.intersect(bits);
      else accepted.intersect(bits, base, windowEnd);
      return;
    }
    if (exact != nullptr) {
      int32_t maxDoc = ((const BitDocSet*) exact)->bits().size();
      accepted.intersect(bits, base, base + std::min((int32_t) bits.size() * 64, maxDoc - base));
      return;
    }
    for (size_t i = 0; i < scorers.size(); i++) {
      if (std::none_of(bits.begin(), bits.end(), [](uint64_t word) { return word != 0; })) return;
      DocsFreqEnum* docs = probeEnums[i];
      if (docs == nullptr) {
        scorers[i]->intersectCandidateBits(bits, base);
        continue;
      }
      int32_t current = docs->docId();
      for (size_t w = 0; w < bits.size(); w++) {
        uint64_t candidates = bits[w];
        while (candidates != 0) {
          int32_t bit = (int32_t)std::countr_zero(candidates);
          int32_t doc = base + (int32_t)(w * 64) + bit;
          if (current < doc) current = docs->advanceDocOnly(doc);
          if (current != doc) bits[w] &= ~(1ULL << bit);
          candidates &= candidates - 1;
        }
      }
    }
  }
};

} // end namespace
