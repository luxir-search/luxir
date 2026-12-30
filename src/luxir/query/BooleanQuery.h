// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <typeindex>

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

#include "CatalogSummaryView.h"
#include "Query.h"
#include "AllQuery.h"
#include "BoostQuery.h"
#include "ConstantScoreQuery.h"
#include "TermQuery.h"
#include "QueryPrep.h"

namespace luxir {

class BooleanQuery final : public luxir::Query {
  using DirectTermScorer = TermQuery::Scorer;
  using PreparedDocSetScorer = QueryPrep::DocSetScorer;
  using PreparedDocSetSupplier = QueryPrep::DocSetSupplier;

  std::span<Query*> mandatory;
  std::span<Query*> optional;
  std::span<Query*> prohibited;
  std::span<Query*> filter;
  // Minimum number of `optional` clauses a doc must match.  Unset (0): with
  // any mandatory or filter clause present the optional side only ranks
  // coincident matches; with only optional clauses at least one must match.
  // >= 1 makes the optional group a real constraint alongside
  // mandatory/filter clauses (> 1 selects the min-should-match scorer).
  int minShouldMatch;

public:
  // Test hook: keep score-only optional clauses in unscored plans.
  static inline bool disableUnscoredOptionalDropForTests = false;

  struct ScorePolicy {
    enum Kind { SUM, DISMAX };
    Kind kind = SUM;
    float tie = 1.0f;
  };

  enum NormalizeRule : uint32_t {
    R1_REQUIRED_INLINE = 1u << 0,
    R2_DISJUNCTION_FLATTEN = 1u << 1,
    R3_REQUIRED_DISJUNCTION_HOIST = 1u << 2,
    R4_SINGLE_CLAUSE_UNWRAP = 1u << 3,
    R5_MATCH_ALL_ELIMINATE = 1u << 4,
    R6_FILTERS_BELOW = 1u << 5,
  };

  // Snapshot of the normalized query-pointer plan before scoring duplicate
  // merging and weight creation. It deliberately exposes no child Query pointers.
  struct NormalizeTestView {
    size_t mandatoryCount = 0;
    size_t optionalCount = 0;
    size_t prohibitedCount = 0;
    size_t filterCount = 0;
    int minShouldMatch = 0;
    uint32_t ruleMask = 0;
    std::type_index singleChildType = typeid(void);
    boost::container::small_vector<std::type_index, 16> mandatoryTypes;
    boost::container::small_vector<std::type_index, 16> optionalTypes;
    boost::container::small_vector<std::type_index, 16> prohibitedTypes;
    boost::container::small_vector<std::type_index, 16> filterTypes;
  };

  struct CompiledPlanTestView {
    const void* identity = nullptr;
    std::span<Query* const> mandatory;
    std::span<Query* const> optional;
    std::span<Query* const> prohibited;
    std::span<Query* const> filter;
  };

private:
  using ClauseList = boost::container::small_vector<Query*, 16>;

  struct NormalizedBoolean {
    ClauseList mandatory;
    ClauseList optional;
    ClauseList prohibited;
    ClauseList filter;
    int minShouldMatch;
    Query* singleChild = nullptr;
    uint32_t ruleMask = 0;

    explicit NormalizedBoolean(const BooleanQuery& query)
      : mandatory(query.mandatory.begin(), query.mandatory.end()),
        optional(query.optional.begin(), query.optional.end()),
        prohibited(query.prohibited.begin(), query.prohibited.end()),
        filter(query.filter.begin(), query.filter.end()),
        minShouldMatch(query.minShouldMatch) {}
  };

  static int32_t filterWeightFlags(int32_t flags) {
    return flags & ~(NEED_SCORES | ALLOW_PRUNING);
  }

  static int32_t exclusionWeightFlags(int32_t flags) {
    return filterWeightFlags(flags) | EXCLUSION_WINDOW_FILL;
  }

  struct MandatoryWeightMode {
    int32_t flags;
    bool contributes;
  };

  static MandatoryWeightMode mandatoryWeightMode(const Query& query, int32_t flags) {
    bool contributes = (flags & NEED_SCORES) != 0
        && luxir::scoreProfile(query).kind != ScoreProfile::Kind::AUTO_UNIFORM;
    return {contributes ? flags : flags & ~NEED_SCORES, contributes};
  }

  static bool mandatoryCacheEnabled(const IndexReader& reader) {
    auto* cache = reader.filterCache();
    return !disableMandatoryCacheForTests && cache && cache->enabled();
  }

  struct CompiledBoolean {
    std::span<Query*> mandatory;
    std::span<Query*> optional;
    std::span<Query*> prohibited;
    std::span<Query*> filter;
    int minShouldMatch = 0;
    Query* singleChild = nullptr;
    uint32_t ruleMask = 0;

    // A weight may also compile a generated Boolean outside the validated tree.
    bool validated = false;

    bool dropsOptional(bool needsScores) const {
      return !disableUnscoredOptionalDropForTests && !needsScores
          && (!mandatory.empty() || !filter.empty())
          && minShouldMatch < 1;
    }

    std::span<Query*> optionalForWeight(int32_t flags) const {
      return dropsOptional((flags & NEED_SCORES) != 0) ? std::span<Query*>{} : optional;
    }

    // The one clause that alone determines unscored membership, or null.
    // Optional clauses that drop under !needsScores cannot change the match
    // set, so a lone required clause is the entire membership shape; a
    // mandatory clause and a filter clause are interchangeable here.
    Query* unscoredSingleChild() const {
      if (singleChild != nullptr) return singleChild;
      if (!prohibited.empty()) return nullptr;
      if (!optional.empty() && !dropsOptional(false)) return nullptr;
      if (mandatory.size() + filter.size() != 1) return nullptr;
      return mandatory.empty() ? filter.front() : mandatory.front();
    }
  };

  struct TransparentBoolean {
    BooleanQuery* query = nullptr;
    float boost = 1.0f;
  };

  static void deduplicateMembership(ClauseList& clauses) {
    if (clauses.size() < 2) return;
    boost::unordered_flat_set<Query*> pointers;
    boost::unordered_flat_set<FilterKey, FilterKeyHash> keys;
    auto end = std::remove_if(clauses.begin(), clauses.end(), [&](Query* clause) {
      if (!pointers.insert(clause).second) return true;
      FilterKeyBuilder builder;
      auto scope = clause->appendFilterKey(builder, {});
      if (scope == FilterKeyScope::UNCACHEABLE) return false;
      return !keys.insert(std::move(builder).finishStructural(scope, {})).second;
    });
    clauses.erase(end, clauses.end());
  }

  static TransparentBoolean transparentBoolean(Query* query,
                                                bool allowConstantScore) {
    float boost = 1.0f;
    while (true) {
      switch (query->getKind()) {
        case QueryKind::BOOST: {
          auto* wrapped = static_cast<BoostQuery*>(query);
          boost = checkedBoostProduct(boost, wrapped->getBoost());
          query = wrapped->getChild();
          continue;
        }
        case QueryKind::CONSTANT_SCORE:
          if (allowConstantScore) {
            query = static_cast<ConstantScoreQuery*>(query)->getChild();
            continue;
          }
          break;
        default:
          break;
      }
      break;
    }
    return {query->getKind() == QueryKind::BOOLEAN
                ? static_cast<BooleanQuery*>(query) : nullptr,
            boost};
  }

  static Query* scoringClause(MemPool& pool, Query* query, float boost) {
    if (boost == 1.0f) return query;
    auto* wrapper = pool.make<BoostQuery>(query, boost);
    wrapper->markPlannerGenerated();
    return wrapper;
  }

  static bool isPureNegative(const BooleanQuery& query) {
    return query.mandatory.empty() && query.optional.empty()
        && !query.prohibited.empty() && query.filter.empty()
        && query.minShouldMatch <= 1;
  }

  static bool isComplementForm(const BooleanQuery& query) {
    bool optionalCarrier = query.mandatory.empty()
        && query.optional.size() == 1
        && query.optional[0]->getKind() == QueryKind::ALL;
    bool requiredCarrier = query.optional.empty()
        && query.mandatory.size() == 1
        && query.mandatory[0]->getKind() == QueryKind::ALL;
    return (optionalCarrier || requiredCarrier) && !query.prohibited.empty()
        && query.filter.empty() && query.minShouldMatch <= 1;
  }

  static bool anyLogicalConsumer(std::span<Query* const> clauses, DomainConsumer match = DomainConsumer::ANY) {
    return std::ranges::any_of(clauses, [match](const Query* clause) {
      return luxir::logicalConsumesDomain(*clause, match);
    });
  }

  static bool changesConsumerPrepareStage(const BooleanQuery& inner,
                                          const NormalizedBoolean& plan, size_t slot,
                                          bool parentIsFilter) {
    // Filter children read the incoming domain. Inlining moves their required
    // clauses to that stage, but leaves their filters and exclusions there.
    if (parentIsFilter) return anyLogicalConsumer(inner.mandatory);
    if (anyLogicalConsumer(inner.filter) || anyLogicalConsumer(inner.prohibited)) return true;
    // Hoisting a predicate would narrow the input of a required or optional sibling.
    if (inner.filter.empty() && inner.prohibited.empty()) return false;
    std::span<Query* const> required = plan.mandatory;
    return anyLogicalConsumer(required.first(slot))
        || anyLogicalConsumer(required.subspan(slot + 1)) || anyLogicalConsumer(plan.optional);
  }

  static void normalizeRequiredList(NormalizedBoolean& plan, ClauseList& parents,
                                    bool parentIsFilter, MemPool& pool) {
    size_t i = 0;
    while (i < parents.size()) {
      TransparentBoolean child = transparentBoolean(
        parents[i], /*allowConstantScore=*/parentIsFilter);
      BooleanQuery* inner = child.query;
      if (!inner || changesConsumerPrepareStage(*inner, plan, i, parentIsFilter)) {
        i++;
        continue;
      }
      if (isPureNegative(*inner) || isComplementForm(*inner)) {
        // Required complements contribute no score: drop their match-all
        // carrier (if present), strip wrappers, and merge the exclusions.
        // If an exclusion is itself a pure-negative Boolean it stays opaque;
        // only the current required complement is inlined.
        plan.prohibited.insert(plan.prohibited.end(), inner->prohibited.begin(),
                               inner->prohibited.end());
        parents.erase(parents.begin() + (ptrdiff_t) i);
        plan.ruleMask |= R1_REQUIRED_INLINE;
        // Re-examine the clause shifted into this slot.
        continue;
      }
      bool hasRequired = !inner->mandatory.empty() || !inner->filter.empty();
      // A sole required child may lift its rank-only optionals into an outer
      // Boolean that has no optional constraint of its own. This is the same
      // required body and the same optional score decoration, while exposing
      // outer filters to cost-ordered required planning. Semantically any
      // required child under a zero minShouldMatch outer could lift (every
      // optional is rank-only once a required clause exists, and the score
      // is the same sum re-associated), but lifting from one of several
      // required children turns a conjunction that probes the child's
      // optionals per candidate into a flat mandatory/optional plan, which
      // consumes a dense optional wholesale. Until the mandatory/optional
      // planner probes such optionals per candidate, multi-child lifting
      // is a measured regression, so it stays opaque here.
      bool liftRankOnlyOptionals =
          !parentIsFilter && inner->minShouldMatch == 0 && parents.size() == 1
          && !plan.filter.empty() && plan.optional.empty()
          && plan.minShouldMatch == 0;
      bool optionalsAllowed = parentIsFilter
          || inner->optional.empty() || liftRankOnlyOptionals;
      if (inner->minShouldMatch != 0 || !hasRequired
          || !optionalsAllowed) {
        i++;
        continue;
      }

      ClauseList replacement;
      if (parentIsFilter) {
        replacement.insert(replacement.end(), inner->mandatory.begin(), inner->mandatory.end());
        replacement.insert(replacement.end(), inner->filter.begin(), inner->filter.end());
      } else {
        for (Query* query : inner->mandatory) {
          replacement.push_back(scoringClause(pool, query, child.boost));
        }
        if (liftRankOnlyOptionals) {
          for (Query* query : inner->optional) {
            plan.optional.push_back(
                scoringClause(pool, query, child.boost));
          }
        }
        plan.filter.insert(plan.filter.end(), inner->filter.begin(), inner->filter.end());
      }
      plan.prohibited.insert(plan.prohibited.end(), inner->prohibited.begin(),
                             inner->prohibited.end());

      parents.erase(parents.begin() + (ptrdiff_t) i);
      parents.insert(parents.begin() + (ptrdiff_t) i,
                     replacement.begin(), replacement.end());
      plan.ruleMask |= R1_REQUIRED_INLINE;
      // Re-examine the replacement (or the clause shifted into this slot).
    }
  }

  // A bare match-all in a required list is the conjunction's identity.
  // scoreProfile() treats AUTO_UNIFORM mandatory clauses as membership-only,
  // so removal never changes scores. The last required clause always stays:
  // a sole match-all IS the domain (browse-all, complement carrier), and
  // optionals never gate matching once any required clause exists, so
  // removing their match-all domain would change the match set. Wrapped
  // forms stay so explicit constant scores survive.
  static void eliminateMatchAll(NormalizedBoolean& plan) {
    auto sweep = [&plan](ClauseList& list) {
      size_t i = 0;
      while (i < list.size()) {
        if (plan.mandatory.size() + plan.filter.size() <= 1) return;
        if (list[i]->getKind() == QueryKind::ALL) {
          list.erase(list.begin() + (ptrdiff_t) i);
          plan.ruleMask |= R5_MATCH_ALL_ELIMINATE;
          continue;
        }
        i++;
      }
    };
    sweep(plan.filter);
    sweep(plan.mandatory);
  }

  static void flattenDisjunctions(NormalizedBoolean& plan, MemPool& pool) {
    if (plan.minShouldMatch > 1) return;
    size_t i = 0;
    while (i < plan.optional.size()) {
      TransparentBoolean child = transparentBoolean(
        plan.optional[i], /*allowConstantScore=*/false);
      BooleanQuery* inner = child.query;
      bool pureDisjunction = inner != nullptr && !inner->optional.empty()
        && inner->mandatory.empty() && inner->prohibited.empty() && inner->filter.empty()
        && inner->minShouldMatch <= 1;
      if (!pureDisjunction) {
        i++;
        continue;
      }

      ClauseList replacement;
      for (Query* query : inner->optional) {
        replacement.push_back(scoringClause(pool, query, child.boost));
      }
      plan.optional.erase(plan.optional.begin() + (ptrdiff_t) i);
      plan.optional.insert(plan.optional.begin() + (ptrdiff_t) i,
                           replacement.begin(), replacement.end());
      plan.ruleMask |= R2_DISJUNCTION_FLATTEN;
      // Re-examine the first inserted clause for nested disjunctions.
    }
  }

  NormalizedBoolean normalize(MemPool& pool) const {
    NormalizedBoolean plan(*this);

    normalizeRequiredList(plan, plan.mandatory, /*parentIsFilter=*/false, pool);
    normalizeRequiredList(plan, plan.filter, /*parentIsFilter=*/true, pool);
    eliminateMatchAll(plan);
    flattenDisjunctions(plan, pool);

    // A sole required disjunction can become the positive side beside filters
    // or exclusions. Multiple required clauses retain their boundaries so the
    // conjunction planner can consume each clause's decomposable structure.
    if (plan.optional.empty() && plan.mandatory.size() == 1) {
      for (size_t i = 0; i < plan.mandatory.size(); i++) {
        TransparentBoolean child = transparentBoolean(
          plan.mandatory[i], /*allowConstantScore=*/false);
        BooleanQuery* inner = child.query;
        bool pureDisjunction = inner != nullptr && !inner->optional.empty()
          && inner->mandatory.empty() && inner->prohibited.empty() && inner->filter.empty();
        if (!pureDisjunction) continue;

        plan.mandatory.erase(plan.mandatory.begin() + (ptrdiff_t) i);
        for (Query* query : inner->optional) {
          plan.optional.push_back(scoringClause(pool, query, child.boost));
        }
        plan.minShouldMatch = std::max(1, inner->minShouldMatch);
        plan.ruleMask |= R3_REQUIRED_DISJUNCTION_HOIST;
        flattenDisjunctions(plan, pool);
        break;
      }
    }

    // Pure negation is an engine-level complement. Seed a required match-all;
    // its AUTO_UNIFORM profile makes it required-but-non-scoring. This covers
    // raw API trees; expr/simple_query already emit the equivalent carrier.
    // Also retain a required carrier if inlining removed the last one;
    // otherwise rank-only optionals would become matching requirements.
    // Keep minShouldMatch unchanged so deliberately impossible direct-
    // construction values remain impossible.
    bool lostRequiredCarrier = plan.minShouldMatch == 0
        && (!mandatory.empty() || !filter.empty());
    if (plan.mandatory.empty() && plan.filter.empty() && !plan.prohibited.empty()
        && (plan.optional.empty() || lostRequiredCarrier)) {
      auto* seed = pool.make<AllQuery>();
      seed->markPlannerGenerated();
      plan.mandatory.push_back(seed);
    }

    if (plan.minShouldMatch == 0 && plan.mandatory.size() == 1 && plan.optional.empty()
        && !(plan.filter.empty() && plan.prohibited.empty())) {
      if (Query* filtered = plan.mandatory[0]->takeFilters(pool, plan.filter, plan.prohibited)) {
        plan.mandatory[0] = filtered;
        plan.filter.clear();
        plan.prohibited.clear();
        plan.ruleMask |= R6_FILTERS_BELOW;
      }
    }

    if (plan.prohibited.empty() && plan.filter.empty()) {
      if (plan.minShouldMatch == 0 && plan.mandatory.size() == 1
          && plan.optional.empty()
          && luxir::scoreProfile(*plan.mandatory[0]).kind
              != ScoreProfile::Kind::AUTO_UNIFORM) {
        plan.singleChild = plan.mandatory[0];
      } else if (plan.minShouldMatch <= 1 && plan.mandatory.empty()
                 && plan.optional.size() == 1) {
        plan.singleChild = plan.optional[0];
      }
      if (plan.singleChild != nullptr) {
        plan.ruleMask |= R4_SINGLE_CLAUSE_UNWRAP;
      }
    }
    deduplicateMembership(plan.filter);
    deduplicateMembership(plan.prohibited);
    return plan;
  }

  struct PeeledClause {
    Query* core;
    float boost;
  };

  static PeeledClause peelScoringClause(Query* query) {
    float boost = 1.0f;
    Query* core = luxir::peelBoost(query, boost);
    return {core, boost};
  }

  struct IdentityHash {
    using is_avalanching = void;

    size_t operator()(uint64_t value) const { return (size_t) value; }
  };

  struct DuplicateSlot {
    size_t representative;
    float boost = 0.0f;
    int32_t count = 1;
  };

  struct DuplicateGroups {
    boost::container::small_vector<int32_t, 16> byClause;
    boost::container::small_vector<DuplicateSlot, 16> slots;
    int32_t duplicateSlots = 0;

    bool kept(size_t i) const {
      int32_t group = byClause[i];
      return group < 0 || slots[(size_t) group].representative == i;
    }
  };

  static DuplicateGroups findDuplicateScoringGroups(
      MemPool& pool, std::span<Query* const> clauses) {
    DuplicateGroups result;
    result.byClause.resize(clauses.size(), -1);
    if (clauses.size() < 2) return result;

    using Entry = std::pair<const uint64_t, int32_t>;
    using SlotByHash = boost::unordered_flat_map<
        uint64_t, int32_t, IdentityHash, std::equal_to<uint64_t>,
        MemPool::allocator<Entry>>;
    SlotByHash slotByHash(
        0, IdentityHash{}, std::equal_to<uint64_t>{},
        MemPool::allocator<Entry>(pool));
    slotByHash.reserve(clauses.size());
    result.slots.reserve(clauses.size());
    for (size_t i = 0; i < clauses.size(); i++) {
      PeeledClause peeled = peelScoringClause(clauses[i]);
      uint64_t hash = peeled.core->hash();
      auto found = slotByHash.find(hash);
      if (found == slotByHash.end()) {
        int32_t slot = (int32_t) result.slots.size();
        slotByHash.emplace(hash, slot);
        result.slots.push_back({i, peeled.boost, 1});
        continue;
      }
      int32_t slot = found->second;
      DuplicateSlot& duplicate = result.slots[(size_t) slot];
      Query* representative =
          peelScoringClause(clauses[duplicate.representative]).core;
      if (!representative->equals(*peeled.core)) continue;
      if (duplicate.count == 1) {
        result.byClause[duplicate.representative] = slot;
        result.duplicateSlots++;
      }
      result.byClause[i] = slot;
      duplicate.count++;
      // Equal clauses are one, also where only an infinite float has their sum.
      duplicate.boost = std::min(duplicate.boost + peeled.boost, std::numeric_limits<float>::max());
    }
    return result;
  }

  // Request-plan duplicate-clause normalization. Lucene dedups at rewrite,
  // not query creation; a Luxir query tree is built per request and has no
  // rewrite phase, so the serial logical plan is the equivalent seam. It
  // keeps query objects untouched, persists merged clones in the request pool,
  // and is shared by every Weight created for this Query.
  // Luxir intentionally sums boosts: Lucene's computeQueryTermWeight only
  // saturates duplicate qtf when BM25 k3 is configured, the default is linear
  // (equal to boost summing), and Luxir has no qtf hook.
  //
  // TODO: full duplicate removal ACROSS the mandatory/optional/prohibited
  // lists (an optional clause duplicating a mandatory one folds its boost
  // into the mandatory clause; a prohibited duplicate of a required clause
  // matches nothing).
  static std::span<Query*> mergeDuplicateScoringClauses(
      luxir::MemPool& pool, std::span<Query*> clauses) {
    DuplicateGroups duplicates = findDuplicateScoringGroups(pool, clauses);
    if (duplicates.duplicateSlots == 0) return clauses;

    boost::container::small_vector<Query*, 16> out;
    for (size_t i = 0; i < clauses.size(); i++) {
      if (!duplicates.kept(i)) continue;
      int32_t group = duplicates.byClause[i];
      if (group < 0) {
        out.push_back(clauses[i]);
        continue;
      }
      const DuplicateSlot& duplicate = duplicates.slots[(size_t) group];
      Query* core = peelScoringClause(clauses[i]).core;
      if (core->getKind() == QueryKind::TERM) {
        auto* term = static_cast<TermQuery*>(core);
        core = pool.make<TermQuery>(
            term->getField(), term->getTerm(), duplicate.boost,
            term->shouldUseFrontierBound(), term->getFeature());
        core->markPlannerGenerated();
      } else {
        core = scoringClause(pool, core, duplicate.boost);
      }
      out.push_back(core);
    }
    auto* kept = pool.make_arr<Query*>(out.size());
    std::copy(out.begin(), out.end(), kept);
    return {kept, out.size()};
  }

  // Luxir-defined min_match semantics under duplicate removal, split by the
  // intent the value expresses (Lucene instead refuses to dedup when
  // min_match > 1 and lets duplicates satisfy multiple match slots):
  // - Above half the raw clauses, preserve the miss budget.
  // - At or below half, preserve the absolute distinct-term count.
  static int32_t dedupedMinShouldMatch(
      int32_t minShouldMatch, size_t rawOptional, size_t distinctOptional) {
    int32_t removed = (int32_t) (rawOptional - distinctOptional);
    if (minShouldMatch <= 1 || removed <= 0) return minShouldMatch;
    if ((int64_t) minShouldMatch * 2 > (int64_t) rawOptional) {
      return std::max(1, minShouldMatch - removed);
    }
    return std::min(minShouldMatch, (int32_t) distinctOptional);
  }

  static std::span<Query*> persistClauses(
      MemPool& pool, std::span<Query*> clauses) {
    if (clauses.empty()) return {};
    auto* persisted = pool.make_arr<Query*>(clauses.size());
    std::copy(clauses.begin(), clauses.end(), persisted);
    return {persisted, clauses.size()};
  }

  CompiledBoolean& logicalPlan(PlanningContext& context) const {
    return context.getOrCreateLogicalPlan<CompiledBoolean>(*this, [&]() {
      NormalizedBoolean normalized = normalize(context.pool);
      if (context.warnings && !normalized.mandatory.empty()
          && (anyLogicalConsumer(normalized.mandatory, DomainConsumer::POSITIVE_KNN)
              || anyLogicalConsumer(normalized.optional, DomainConsumer::POSITIVE_KNN))
          && std::ranges::any_of(normalized.mandatory, [](Query* clause) {
            auto profile = luxir::scoreProfile(*clause);
            return (profile.kind == ScoreProfile::Kind::AUTO_UNIFORM
                    || (profile.kind == ScoreProfile::Kind::EXPLICIT_UNIFORM && profile.value == 0))
                && !luxir::logicalConsumesDomain(*clause)
                && !luxir::exactDomainIdentity(*clause);
          })) {
        context.warnOnce("knn_required_post_filter",
            "A membership-only required predicate is applied after nearest neighbor selection. "
            "In the boolean where it sits beside the clause containing the kNN, move the whole predicate to filter "
            "for pre-selection, or move its excluded operand to prohibited there for a pure negation.");
      }
      auto* compiled = context.pool.make<CompiledBoolean>();
      compiled->singleChild = normalized.singleChild;
      compiled->ruleMask = normalized.ruleMask;
      compiled->minShouldMatch = normalized.minShouldMatch;
      if (compiled->singleChild != nullptr) return compiled;

      auto mandatoryClauses = mergeDuplicateScoringClauses(
          context.pool, normalized.mandatory);
      auto optionalClauses = mergeDuplicateScoringClauses(
          context.pool, normalized.optional);

      compiled->minShouldMatch = dedupedMinShouldMatch(
          compiled->minShouldMatch, normalized.optional.size(), optionalClauses.size());

      // NormalizedBoolean owns small_vector storage. Persist every final span
      // in the request pool so all Weights for this Query share one plan.
      compiled->mandatory = persistClauses(context.pool, mandatoryClauses);
      compiled->optional = persistClauses(context.pool, optionalClauses);
      compiled->prohibited = persistClauses(context.pool, normalized.prohibited);
      compiled->filter = persistClauses(context.pool, normalized.filter);
      return compiled;
    });
  }

  template <class Single, class Composite>
  decltype(auto) dispatchWeight(PlanningContext& planning, Single&& single, Composite&& composite) const {
    auto& plan = logicalPlan(planning);
    if (plan.singleChild != nullptr) return single(*plan.singleChild);
    return composite(plan);
  }

public:
#ifndef NDEBUG
  static const Query::Weight& mandatoryWeightForTests(const Query::Weight& weight, size_t slot);
#endif

  size_t requiredExactTermCount(const PlanningContext& context) const {
    const auto* plan = context.findLogicalPlan<CompiledBoolean>(*this);
    if (!plan || !plan->validated || plan->singleChild || !plan->optional.empty() || !plan->prohibited.empty())
      return 0;
    auto exact = [](const Query* clause) {
      return clause->getKind() == QueryKind::TERM;
    };
    return std::ranges::all_of(plan->mandatory, exact) && std::ranges::all_of(plan->filter, exact)
        ? plan->mandatory.size() + plan->filter.size() : 0;
  }

  // Exact terms whose matches can be intersected from their postings group
  // windows: two or more required terms and nothing else when unscored, or
  // one scored mandatory term with term filters. Returns the term count, or 0.
  size_t windowedTermCount(const PlanningContext& context, bool scored) const {
    const auto* plan = context.findLogicalPlan<CompiledBoolean>(*this);
    size_t terms = requiredExactTermCount(context);
    if (!plan || terms < 2) return 0;
    return !scored || (plan->mandatory.size() == 1 && !plan->filter.empty()) ? terms : 0;
  }

  // The scored mandatory term of a windowed term conjunction.
  const Query* windowedScoredLead(const PlanningContext& context) const {
    const auto* plan = context.findLogicalPlan<CompiledBoolean>(*this);
    return windowedTermCount(context, true) ? plan->mandatory.front() : nullptr;
  }

  static inline bool disableBulkDomainDriveForTests = false;
  static inline bool disableWindowDispatchForTests = false;
  static inline bool disablePartitionLatchForTests = false;
  static inline bool disableMandOptBulkForTests = false;
  static inline bool disableMandatoryCacheForTests = false;
  // Test hook: route scored top-k queries with direct window filters through
  // the pull ConjunctionScorer instead of the window-filter bulk scorer.
  static inline bool disableFilteredScoredBulkForTests = false;
  // Test hook: admit a filtered MandOpt bulk whose mandatory scorer only has
  // the scalar fillScoreBlock fallback below its measured density crossover.
  static inline bool disableFilteredMandOptFillGateForTests = false;
  // Test hook: retain the body-led exact MandOpt pass instead of composing
  // the cost-ordered required/filter candidate feed with optional scoring.
  static inline bool disableExactFilteredMandOptCompositionForTests =
      std::getenv("LUXIR_DISABLE_EXACT_FILTERED_MANDOPT_COMPOSITION") !=
      nullptr;
  // Test hook: fill filter masks instead of probing candidate docs.
  static inline bool disableFilterMaskProbeForTests = false;
  // Test hook: enumerate all terms instead of using the count identity for
  // skewed term disjunctions.
  static inline bool disableDisjunctionCountIdentityForTests = false;
  // Test hook: use the pull DisjunctionScorer for sparse filtered term unions
  // instead of head/tail WAND candidate formation.
  static inline bool disableFilteredUnionWandForTests = false;
  // Test hook: keep every required verifier beside a constraining optional
  // group instead of confirming the one the plan selects inside the leading
  // exact group (sourceGroupVerifier).
  static inline bool disableSourceGroupingForTests = false;
  // Test hook: group the one verifier a source group's scope admits whatever
  // its price, to compare the grouped schedule with the flat one.
  static inline bool forceSourceGroupingForTests = false;
  // Test hook: use pull MandNot for prohibited scored disjunctions.
  static inline bool disableBulkExclusionForTests = false;
  // Test hook: bypass prohibited membership whose benefit comes from removing
  // verification rather than crossing the density router.
  static inline bool disableProhibitedVerificationCacheForTests = false;
  // Test hook: route unscored filter suppliers by density instead of admitting
  // exact filters as exhaustive conjunction clauses.
  static inline bool disableFilterClauseCountForTests = false;
  // Plans unscored required-only conjunctions as scored bodies, as before
  // they took exhaustive membership windows.
  static inline bool disableRequiredCountMembershipForTests = false;
  // Test hook: route exact scored filter suppliers by density instead of
  // admitting exact filters as exhaustive conjunction clauses.
  static inline bool disableExactFilterCachePolicyForTests = false;
  // Test hook: use conjunction/pull execution for exact filtered term
  // disjunctions instead of batching candidates from the filter feed.
  static inline bool disableFilteredDisjunctionBatchForTests = false;
  // Test hook: iterate an array-backed filter through its virtual DocSet
  // scorer instead of consuming its sorted span directly.
  static inline bool disableFilteredDisjunctionArrayFeedForTests = false;
  // Test hook: iterate a term through its virtual scorer instead of copying
  // decoded postings blocks into the filtered-disjunction candidate batch.
  static inline bool disableFilteredDisjunctionPostingsBlockGatherForTests =
      false;
  // Test hook: use body-led mask or pull execution for scored filtered term
  // conjunctions instead of candidate batching.
  static inline bool disableFilteredConjunctionBatchForTests = false;
  // Test hook: prevent a term filter from owning the candidate postings
  // feed. A scored term may still own the feed.
  static inline bool disableFilteredConjunctionPostingsFeedForTests = false;
  // Test/bench hook: retain an enclosing filter as a post-body WindowFilter
  // instead of admitting its supplier into exact COUNT conjunction planning.
  static inline bool disableIntegratedFilteredCountForTests =
      std::getenv("LUXIR_DISABLE_INTEGRATED_FILTERED_COUNT") != nullptr;
  // Test/bench hook: force dense/candidate/pull exact conjunction execution
  // instead of the direct-term docs-only bulk scorer.
  static inline bool disableExactTermCountForTests =
      std::getenv("LUXIR_DISABLE_EXACT_TERM_COUNT") != nullptr;
  // Test hook: use body-led execution for multi-term exact filtered
  // conjunctions.
  static inline bool disableFilteredConjMultiTermForTests = false;
  // Test hook: keep the filter-owned route when a scored term could own
  // the candidate feed.
  static inline bool disableCandidateTermFeedForTests =
      std::getenv("LUXIR_DISABLE_CANDIDATE_TERM_FEED") != nullptr;
  // Test/bench hook: decline the filter-led candidate route when more than
  // one filter is present instead of probing the extra filters.
  static inline bool disableCandidateTailFiltersForTests =
      std::getenv("LUXIR_DISABLE_CANDIDATE_TAIL_FILTERS") != nullptr;
  // Candidate batching requires the cheapest body clause to be sufficiently
  // more expensive than the filter feed. A cached DocSet competes with a
  // cheap window mask and therefore requires the stricter ratio.
  static inline int64_t multiTermBatchMinRatioDocSet = 4;
  static inline int64_t multiTermBatchMinRatioPostings = 2;
  // A term-owned candidate feed is limited to terms matching at most
  // maxDoc/32, which bounds candidate materialization to sparse scoring terms.
  static constexpr int64_t kTermFeedMaxLeadFraction = 32;
  static inline int64_t kTermFeedMaxLeadFractionForTests =
      kTermFeedMaxLeadFraction;
  // Window-fill consumption converts per-candidate verification into
  // per-span decoding. Demand.span = min(maxDoc,
  // Demand.candidates * WINDOW_SIZE) bounds the worst-case fill span: every
  // surviving other-side doc may populate one full window, saturated at the
  // segment size. Materialization is therefore admitted whenever that span
  // could exceed the fence, leaving sparse verification only for provably
  // tiny other sides below fence/4096. Known accepted cost: conjunctions whose
  // true intermediate is far below the cheapest single clause (for example,
  // +sarah +fisher has an intermediate of 195 but minOther of 10458) re-pay
  // the bounded one-time materialization, about 3.4ms at r50, because this
  // bound cannot observe the intermediate. A selectivity-product exposure
  // estimate is the enumerated future refinement. Measured with gcc-release
  // on a 16-core Zen 3 desktop, 2026-08-11, with the quick-board A/B as the
  // confirming oracle.
  static constexpr int64_t WINDOW_FILL_SPAN_SCALE =
      DocsEnumMeta::L1_DOCS;
  static inline int64_t windowFillSpanScaleForTests =
      WINDOW_FILL_SPAN_SCALE;

  // Flat exhaustive conjunctions only. Entry ordinals precede cost sorting.
  struct ConjunctionControlForTests {
    std::span<const size_t> order;
    std::span<const MembershipConsumption> consumption;
    bool proofs = true;
    // Original ordinal, consumption stage, and position within that stage.
    std::function<void(size_t, MembershipConsumption, size_t, ScorerSupplier&,
                       const PlanContext&, const ScorerShape&)> observe;
  };
  static inline const ConjunctionControlForTests* conjunctionControlForTests = nullptr;
  // A cached DocSet has a cheap mask route, so a term may own the candidate
  // feed only when it is materially sparser than the filter. A postings filter
  // would otherwise need a per-query mask fill and does not use this gate.
  static inline int64_t kTermFeedMinDocSetFilterRatio = 3;
  // Test hook: retain unmatched candidates between term clauses in the
  // count-only filtered-disjunction batch instead of compacting them.
  static inline bool disableFilteredDisjunctionCountCompactionForTests = false;
  // Scored exact filtered disjunction batching is limited to filters matching
  // at most maxDoc/44. Unscored count uses this batch only when its existing
  // dense route declines.
  static constexpr int32_t kFilteredDisjunctionBatchDensityInverse = 44;
  static inline int32_t filteredDisjunctionBatchDensityInverseForTests =
      kFilteredDisjunctionBatchDensityInverse;
  // Test hook: use eager single-phase clauses instead of deferring exact
  // matches until all approximations agree.
  static inline bool disableTwoPhaseForTests = false;
  // Pull-conjunction refinement band: refine bounds to block granularity when
  // theta reaches this fraction of the group-granular range bound.
  static constexpr double kRefineBeta = 0.75;
  static constexpr size_t kCostAwareOrderMinClauses = 4;
  static float optionalUpperBound(float upper) {
    if (std::isnan(upper)) {
      return std::numeric_limits<float>::infinity();
    }
    return std::max(0.0f, upper);
  }
  static ScoreBounds optionalScoreBounds(ScoreBounds bounds) {
    bounds.lo = std::min(0.0f, bounds.lo);
    bounds.hi = optionalUpperBound(bounds.hi);
    return bounds;
  }

  struct SumScoreBound {
    double sum = 0.0;
    double magnitude = 0.0;
    size_t count = 0;

    void add(float bound) {
      sum += (double) bound;
      magnitude += std::abs((double) bound);
      ++count;
    }

    float bound(bool upper) const {
      constexpr float inf = std::numeric_limits<float>::infinity();
      if (count <= 1) return (float) sum;
      if (std::isnan(sum)) return upper ? inf : -inf;
      // Two float inputs have only one rounded addition, independent of order.
      if (count == 2 || !std::isfinite(sum)) return (float) sum;

      // Sequential float addition has error at most gamma(count - 1) times
      // the sum of magnitudes, in any order. Allow for rounding in the double
      // accumulations and the error calculation as well.
      double steps = (double) (count - 1) * (0x1p-24 + 0x1p-51);
      if (steps >= 1.0) return upper ? inf : -inf;
      double error = magnitude * (steps / (1.0 - steps));
      if (magnitude + error > (double) std::numeric_limits<float>::max()) {
        return upper ? inf : -inf;  // An intermediate float sum may overflow.
      }
      double outward = upper ? sum + error : sum - error;
      float rounded = (float) outward;
      if (upper ? (double) rounded < outward : (double) rounded > outward) {
        rounded = std::nextafter(rounded, upper ? inf : -inf);
      }
      return rounded;
    }
  };

  struct SumScoreBounds {
    SumScoreBound lo;
    SumScoreBound hi;

    void add(ScoreBounds bounds) {
      lo.add(bounds.lo);
      hi.add(bounds.hi);
    }
    ScoreBounds bounds() const {
      return {lo.bound(false), hi.bound(true)};
    }
  };

  // best and sum are over clamped upper bounds, not signed scores.
  static float disMaxUpperBound(double best, double sum, float tie, double factor) {
    if (tie == 0.0f) return (float) best;
    // score() adds in float before applying tie. Even when the weighted
    // result would fit, an overflowing sum makes that score infinite.
    if (sum * factor > (double) std::numeric_limits<float>::max()) {
      return std::numeric_limits<float>::infinity();
    }
    double upper = ((1.0 - (double) tie) * best + (double) tie * sum) * factor;
    if (upper == 0.0) return 0.0f;
    // Outward rounding also covers subnormal products in score().
    return std::nextafter((float) upper, std::numeric_limits<float>::infinity());
  }
  struct DisMaxBounds {
    double sum = 0.0;
    float best = 0.0f;
    SumScoreBound lo;

    void add(float upper) {
      upper = optionalUpperBound(upper);
      sum += (double) upper;
      best = std::max(best, upper);
    }
    void add(ScoreBounds bounds) {
      bounds = optionalScoreBounds(bounds);
      lo.add(bounds.lo);
      add(bounds.hi);
    }
    float upper(float tie, double factor) const {
      return disMaxUpperBound(best, sum, tie, factor);
    }
    ScoreBounds bounds(float tie, double factor) const {
      // The tie calculation rounds the negative side too.
      float magnitude = -lo.bound(false);
      return {-disMaxUpperBound(magnitude, magnitude, tie, factor), upper(tie, factor)};
    }
  };

  template<bool Optional>
  static float sumMaxScores(std::span<Query::Scorer*> scorers, int32_t upTo, bool refined) {
    SumScoreBound sum;
    for (auto* scorer : scorers) {
      float bound = refined ? scorer->refineMaxScore(upTo) : scorer->getMaxScore(upTo);
      if constexpr (Optional) bound = optionalUpperBound(bound);
      if (bound == std::numeric_limits<float>::infinity()) return bound;
      sum.add(bound);
    }
    return sum.bound(true);
  }

  template<bool Optional>
  static ScoreBounds sumScoreBounds(std::span<Query::Scorer*> scorers, int32_t upTo, bool refined) {
    SumScoreBounds sum;
    for (auto* scorer : scorers) {
      ScoreBounds bounds = refined ? scorer->refineScoreBounds(upTo) : scorer->getScoreBounds(upTo);
      sum.add(Optional ? optionalScoreBounds(bounds) : bounds);
    }
    return sum.bounds();
  }
  // Scored top-k pull-versus-bulk routing depends on filter density. Below
  // maxDoc/kMaskFilterDensityInverse, the filter is selective enough to lead a
  // pull conjunction. Denser filters admit filtered bulk execution, which
  // chooses mask fill or per-candidate probing separately.
  static constexpr int64_t kMaskFilterDensityInverse = luxir::kMaskFilterDensityInverse;
  // Relative cost of one monotonic filter advance vs streaming one filter
  // posting. Probe when leadCost * this weight is below filterCost.
  static constexpr int64_t kMaskProbeAdvanceWeight = 6;
  // Probing pays one scalar advance per candidate instead of filling the
  // filter's bits for the window. Require the filter to match at least
  // maxDoc/8; sparser filters are cheap enough to stream into a mask.
  static constexpr int64_t kMaskProbeMinFilterDensityInverse = 8;
  // MandOpt bulk drains its mandatory scorer through fillScoreBlock. A direct
  // term has a block-native implementation and keeps the general /256 filter
  // crossover. A compound mandatory scorer using the scalar default needs a
  // substantially denser filter before streaming the body wins:
  //   filter density    pull / bulk, +(climate policy)^3 report
  //   1.02%             0.49-0.57
  //   2.16%             0.79-0.85
  //   3.95%             0.94-1.03
  //   4.98%             0.84-0.92
  //   7.96%             1.16-1.32
  // Results hold across TOP_10/100/1000/TOP_100_COUNT and cached/uncached
  // filters. /16 places every non-marginal point on its winning side.
  static constexpr int64_t kMandOptScalarFillDensityInverse = 16;
  // Least matches (maxDoc/this) for a lone clause or the best of several to be
  // counted for a facet apart from ranking. Two passes over one, 3M docs:
  //
  //   matches    lone word    one word, best of two fields
  //   0.11%      1.25         1.12
  //   0.35%      1.07         1.17
  //   0.95%      0.95         1.10
  //   1.7%       0.92         0.61
  //   4.4%       0.69         0.52
  //
  // The best of two words in one field crosses over at 0.15%. Under a filter
  // (matches: lists x filter / maxDoc) two passes take 0.7 to 2.2 below 0.6%,
  // 0.5 to 1.3 from there to 1.5%, and 0.2 to 1.05 above.
  static constexpr int32_t kCountApartMinDensityInverse = 64;
  // Least matches in an average window for a clause that turns out to be the
  // only live one to be read by windows. Instructions of that over reading the
  // matches one at a time, a word in 3M docs:
  //
  //   matches per window   count   top 10 and count   top 10
  //   0.07                 4.3     1.26               1.12
  //   0.7                  2.7     1.63               1.09
  //   1                    2.3     1.53               1.05
  //   2.3                  1.5     1.22               0.87
  //   6                    0.84    0.80               0.67
  static constexpr int64_t kLoneMinWindowMatches = 4;
  static constexpr int64_t kLoneMinPrunedWindowMatches = 2;

  static bool filterDensityBelow(int64_t cost, int32_t maxDoc,
                                 int64_t densityInverse) noexcept {
    assert(cost >= 0);
    assert(maxDoc >= 0);
    assert(densityInverse > 0);
    return maxDoc > 0
        && cost <= ((int64_t) maxDoc - 1) / densityInverse;
  }

  BooleanQuery(std::span<Query*> mandatory, std::span<Query*> optional, std::span<Query*> prohibited,
               std::span<Query*> filter, int minShouldMatch = 0)
          : Query(QueryKind::BOOLEAN), mandatory(mandatory), optional(optional),
            prohibited(prohibited), filter(filter),
            minShouldMatch(minShouldMatch) {
  }

  std::span<Query* const> getMandatory() const { return mandatory; }
  std::span<Query* const> getOptional() const { return optional; }
  std::span<Query* const> getProhibited() const { return prohibited; }
  std::span<Query* const> getFilter() const { return filter; }
  int getMinShouldMatch() const { return minShouldMatch; }

  bool recoverableAsPredicate() const noexcept override {
    for (auto clauses : {mandatory, optional, prohibited, filter}) {
      for (auto* clause : clauses) if (!clause->recoverableAsPredicate()) return false;
    }
    return true;
  }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const BooleanQuery&>(other);
    if (minShouldMatch != rhs.minShouldMatch
        || mandatory.size() != rhs.mandatory.size()
        || optional.size() != rhs.optional.size()
        || prohibited.size() != rhs.prohibited.size()
        || filter.size() != rhs.filter.size()) {
      return false;
    }
    auto sameList = [](std::span<Query*> a, std::span<Query*> b) {
      for (size_t i = 0; i < a.size(); i++) {
        if (!sameScoringClause(a[i], b[i])) return false;
      }
      return true;
    };
    return sameList(mandatory, rhs.mandatory)
        && sameList(optional, rhs.optional)
        && sameList(prohibited, rhs.prohibited)
        && sameList(filter, rhs.filter);
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), minShouldMatch);
    auto mixList = [&](std::span<Query*> clauses) {
      value = mixSampledSequence(
          value, clauses,
          [](uint64_t seed, Query* clause) {
            return mixHash(seed, scoringClauseHash(clause));
          });
    };
    mixList(mandatory);
    mixList(optional);
    mixList(prohibited);
    mixList(filter);
    return value;
  }

  VerificationWork shapeMembershipVerificationWork() const {
    bool unknown = false;
    bool partial = false;
    auto summarize = [&](std::span<Query*> clauses) {
      for (Query* clause : clauses) {
        VerificationWork work = luxir::membershipVerificationWork(*clause);
        if (work == VerificationWork::PRESENT) return true;
        partial |= work == VerificationWork::PARTIAL;
        unknown |= work == VerificationWork::UNKNOWN;
      }
      return false;
    };
    if (summarize(mandatory) || summarize(filter)) {
      return VerificationWork::PRESENT;
    }
    bool hasRequired = !mandatory.empty() || !filter.empty();
    if (minShouldMatch >= 1 || !hasRequired) {
      bool optionalPresent = summarize(optional);
      int requiredOptionals = std::max(1, minShouldMatch);
      if (optionalPresent) {
        if (requiredOptionals >= (int)optional.size()) {
          return VerificationWork::PRESENT;
        }
        partial = true;
      }
    }
    if (summarize(prohibited)) return VerificationWork::PRESENT;
    if (partial) return VerificationWork::PARTIAL;
    return unknown ? VerificationWork::UNKNOWN
                   : VerificationWork::ABSENT;
  }

  // One impossible required clause empties the conjunction; an optional
  // group needs enough possible members (UNKNOWN counts as possible);
  // prohibited clauses never prove anything. A query with no positive
  // clause is the planner's match-all and stays unknown. Duplicate optional
  // clauses count once, against the min_match logicalPlan executes.
  MatchState mayMatch(const CatalogSummaryView& view) const override {
    const auto* plan = view.planning.findLogicalPlan<CompiledBoolean>(*this);
    if (!plan || !plan->validated) return MatchState::UNKNOWN;
    if (plan->singleChild) return plan->singleChild->mayMatch(view);
    for (Query* clause : plan->mandatory) {
      if (clause->mayMatch(view) == MatchState::EMPTY) return MatchState::EMPTY;
    }
    for (Query* clause : plan->filter) {
      if (view.childProvenEmpty(*clause) || clause->mayMatch(view) == MatchState::EMPTY) return MatchState::EMPTY;
    }
    if (plan->optional.empty()) return MatchState::UNKNOWN;
    int needed = plan->minShouldMatch;
    if (plan->mandatory.empty() && plan->filter.empty()) {
      needed = std::max(1, needed);
    }
    if (needed <= 0) return MatchState::UNKNOWN;
    for (Query* clause : plan->optional) {
      if (clause->mayMatch(view) != MatchState::EMPTY && --needed == 0) return MatchState::UNKNOWN;
    }
    view.prove("too few possible optional clauses");
    return MatchState::EMPTY;
  }

  // Every match satisfies every MUST and FILTER clause, so their envelopes
  // intersect. Optional clauses (even under minShouldMatch) and prohibited
  // clauses require nothing of a single field here. Normalization only
  // rearranges the same constraints, so the raw tree answers for it.
  std::optional<ValueEnvelope> requiredValueEnvelope(
      std::string_view field) const override {
    std::optional<ValueEnvelope> result;
    for (auto clauses : {mandatory, filter}) {
      for (Query* clause : clauses) {
        auto envelope = clause->requiredValueEnvelope(field);
        if (!envelope.has_value()) continue;
        result = result.has_value() ? result->intersect(*envelope)
                                    : *envelope;
      }
    }
    return result;
  }

  bool shapeCanOmitWeightForCacheFirstMembership() const {
    auto allSupported = [](std::span<Query*> clauses) {
      return std::all_of(
          clauses.begin(), clauses.end(), [](Query* clause) {
            return luxir::canOmitWeightForCacheFirstMembership(*clause);
          });
    };
    bool dropOptional = (!mandatory.empty() || !filter.empty())
        && minShouldMatch < 1;
    return allSupported(mandatory) && allSupported(prohibited)
        && allSupported(filter)
        && (dropOptional || allSupported(optional));
  }

  bool shapeHasRequiredConjunction() const {
    return mandatory.size() + filter.size() > 1;
  }

  bool shapeDirectCountAvailable(IndexReader& reader) const {
    if (prohibited.empty() && filter.empty()) {
      if (mandatory.size() == 1 && optional.empty()) {
        return luxir::directCountAvailable(*mandatory[0], reader);
      }
      if (mandatory.empty() && optional.size() == 1) {
        return luxir::directCountAvailable(*optional[0], reader);
      }
      if (mandatory.empty() && optional.empty()) return true;
    }
    return false;
  }

  void validateLogicalImpl(
      PlanningContext& context, float multiplier = 1.0f) const override {
    checkedBoostProduct(multiplier, 1.0f);
    // Build the logical plan here so its errors surface as validation
    // errors; nodes it generates are marked and skip the validation check.
    auto& plan = logicalPlan(context);

    auto validate = [&](std::span<Query*> clauses, float childMultiplier) {
      for (Query* clause : clauses) {
        clause->validateLogical(context, childMultiplier);
      }
    };
    validate(mandatory, multiplier);
    validate(optional, multiplier);
    validate(prohibited, 1.0f);
    validate(filter, 1.0f);
    // The tree that takes the filters below has a plan of its own, which rules
    // out segments and says what needs preparation only once it is validated.
    if (plan.ruleMask & R6_FILTERS_BELOW) plan.singleChild->validateLogical(context, multiplier);
    plan.validated = true;
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    out.appendInt32(minShouldMatch);
    FilterKeyScope scope = FilterKeyScope::SEGMENT_STABLE;
    auto appendRole = [&](FilterKeyTag role, std::span<Query* const> clauses) {
      out.appendTag(role);
      out.appendSize(clauses.size());
      for (Query* clause : clauses) {
        scope = strongestFilterKeyScope(scope, clause->appendFilterKey(out, ctx));
      }
    };
    appendRole(FilterKeyTag::BOOLEAN_MANDATORY, mandatory);
    bool dropOptional = (!mandatory.empty() || !filter.empty()) && minShouldMatch < 1;
    appendRole(FilterKeyTag::BOOLEAN_OPTIONAL, dropOptional ? std::span<Query* const>{} : optional);
    if (minShouldMatch > 1 && optional.size() > 1) {
      // Membership keys are coarser than scoring equality. Record which clauses vote.
      MemPool pool;
      auto duplicates = findDuplicateScoringGroups(pool, optional);
      for (size_t i = 0; i < optional.size();) {
        uint8_t kept = 0;
        for (unsigned bit = 0; bit < 8 && i < optional.size(); bit++, i++) {
          if (duplicates.kept(i)) kept |= (uint8_t) (1U << bit);
        }
        out.appendByte(kept);
      }
    }
    appendRole(FilterKeyTag::BOOLEAN_PROHIBITED, prohibited);
    appendRole(FilterKeyTag::BOOLEAN_FILTER, filter);
    return scope;
  }

  bool shapeConsumesDomain(DomainConsumer match) const {
    return anyLogicalConsumer(mandatory, match) || anyLogicalConsumer(optional, match)
        || anyLogicalConsumer(filter, match) || (match == DomainConsumer::ANY && anyLogicalConsumer(prohibited));
  }

  size_t shapeScoresAdded() const {
    size_t scores = 0;
    for (Query* clause : mandatory) {
      if (luxir::scoreProfile(*clause).kind != ScoreProfile::Kind::AUTO_UNIFORM) scores += luxir::scoresAdded(*clause);
    }
    for (Query* clause : optional) scores += luxir::scoresAdded(*clause);
    return scores;
  }

  // Visits the clauses a match must satisfy; false when it stops early or
  // when the query is not exactly their conjunction.
  template <typename Visit>
  bool shapeEveryRequiredClause(Visit&& visit) const {
    if (!prohibited.empty() || minShouldMatch > (int)optional.size()) return false;
    if (mandatory.empty() && filter.empty()) {
      return optional.size() == 1 && visit(*optional.front());
    }
    if (!optional.empty()) return false;
    auto required = [&](Query* clause) { return visit(*clause); };
    return std::ranges::all_of(mandatory, required) && std::ranges::all_of(filter, required);
  }

  bool hasPositionalPrices() const noexcept override {
    auto positional = [](const Query* child) { return child->hasPositionalPrices(); };
    return std::ranges::any_of(mandatory, positional) || std::ranges::any_of(optional, positional);
  }

  bool shapeExactDomainIdentity() const {
    return mandatory.empty() && filter.empty() && prohibited.empty() && optional.size() == 1
        && minShouldMatch <= 1 && luxir::exactDomainIdentity(*optional.front());
  }

  ScoreProfile shapeScoreProfile() const {
    float sum = 0.0f;
    bool explicitScore = false;

    // AUTO_UNIFORM mandatory clauses are membership-only. Variable and
    // explicit mandatory clauses contribute normally.
    for (Query* clause : mandatory) {
      ScoreProfile profile = luxir::scoreProfile(*clause);
      if (profile.kind == ScoreProfile::Kind::VARIABLE) {
        return ScoreProfile::variable();
      }
      if (profile.kind == ScoreProfile::Kind::EXPLICIT_UNIFORM) {
        sum += profile.value;
        explicitScore = true;
      }
    }

    if (optional.empty()) {
      return explicitScore ? ScoreProfile::explicitUniform(sum)
                           : ScoreProfile::automatic(sum);
    }

    int requiredOptionals = minShouldMatch;
    if (mandatory.empty() && filter.empty()) {
      requiredOptionals = std::max(1, requiredOptionals);
    }
    bool everyOptionalRequired = requiredOptionals >= (int)optional.size();
    if (!everyOptionalRequired) {
      // A non-zero optional contribution is data-dependent unless every
      // optional must match. Zero-uniform optionals do not affect the sum.
      for (Query* clause : optional) {
        ScoreProfile profile = luxir::scoreProfile(*clause);
        if (profile.kind == ScoreProfile::Kind::VARIABLE
            || profile.value != 0.0f) {
          return ScoreProfile::variable();
        }
        explicitScore |= profile.kind == ScoreProfile::Kind::EXPLICIT_UNIFORM;
      }
      return explicitScore ? ScoreProfile::explicitUniform(sum)
                           : ScoreProfile::automatic(sum);
    }

    for (Query* clause : optional) {
      ScoreProfile profile = luxir::scoreProfile(*clause);
      if (profile.kind == ScoreProfile::Kind::VARIABLE) {
        return ScoreProfile::variable();
      }
      sum += profile.value;
      explicitScore |= profile.kind == ScoreProfile::Kind::EXPLICIT_UNIFORM;
    }
    return explicitScore ? ScoreProfile::explicitUniform(sum)
                         : ScoreProfile::automatic(sum);
  }

  NormalizeTestView normalizationForTest(MemPool& pool) const {
    NormalizedBoolean plan = normalize(pool);
    NormalizeTestView view;
    view.mandatoryCount = plan.mandatory.size();
    view.optionalCount = plan.optional.size();
    view.prohibitedCount = plan.prohibited.size();
    view.filterCount = plan.filter.size();
    view.minShouldMatch = plan.minShouldMatch;
    view.ruleMask = plan.ruleMask;
    if (plan.singleChild != nullptr) {
      view.singleChildType = typeid(*plan.singleChild);
    }
    for (Query* query : plan.mandatory) view.mandatoryTypes.emplace_back(typeid(*query));
    for (Query* query : plan.optional) view.optionalTypes.emplace_back(typeid(*query));
    for (Query* query : plan.prohibited) view.prohibitedTypes.emplace_back(typeid(*query));
    for (Query* query : plan.filter) view.filterTypes.emplace_back(typeid(*query));
    return view;
  }

  CompiledPlanTestView compiledPlanForTest(Context& context) const {
    CompiledBoolean& plan = logicalPlan(context.planningContext());
    return {
      .identity = &plan,
      .mandatory = {plan.mandatory.data(), plan.mandatory.size()},
      .optional = {plan.optional.data(), plan.optional.size()},
      .prohibited = {plan.prohibited.data(), plan.prohibited.size()},
      .filter = {plan.filter.data(), plan.filter.size()},
    };
  }

  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;

  Query::Weight* createWeight(Context& context, int32_t flags,
                              float multiplier = 1.0f) override;

  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;

  static void finishExclusionRouting(ExclusionRouting& routing);

  // A scored disjunction with its own logical owner. Preserve the original
  // clauses, including duplicates, rather than normalizing a BooleanQuery.
  static Query::Weight* makeDisjunctionWeight(
      Context& context, const Query& owner, std::span<Query*> clauses,
      ScorePolicy policy, int32_t flags, float multiplier);

  // The route selected at construction/admission time. Runtime sampling
  // may later latch a candidate route back to dense execution.
  enum class ConjunctionRoute : uint8_t {
    GENERIC,
    CANDIDATE_DOC_SET_FILTER,
    CANDIDATE_POSTINGS_FILTER,
    CANDIDATE_SCORING_TERM,
    COUNT_EXACT_DOCS_ONLY,
    COUNT_POSTINGS_SAMPLE,
    COUNT_DENSE,
    COUNT_DOC_SET_SPARSE,
  };

  struct ConjunctionClauseLayout {
    Query::ClauseShape windowFillKind = Query::ClauseShape::NONE;
    std::span<Query::Scorer*> denseMembers;
    TermQuery::Scorer* directTerm = nullptr;
    QueryPrep::DocSetScorer* directDocSet = nullptr;
    std::span<Query::Scorer*> termMembers;
  };

  // Execution: BooleanQuery::Weight and the scorers it builds are defined in
  // BooleanWeight.h, which only BooleanQuery.cpp and white-box tests include.
  class Weight;
  class MandOptScorer;
  class FilterOnlyBulkScorer;
  class MandOptBulkScorer;
  class OptionalScoreBulkScorer;
  class MandNotScorer;
  class ConjunctionScorer;
  class CandidateConjunctionScorer;
  struct PostingsCandidateBatch;
  class ExactDocsOnlyTermConjunctionBulkScorer;
  class ConjunctionBulkScorer;
  struct SumScorePolicy {};
  struct DisjunctionTestFlags;
  template<bool DISMAX> class DisjunctionScorerT;
  template<bool DISMAX> class MaxScoreDisjunctionScorerT;
  using DisjunctionScorer = DisjunctionScorerT<false>;
  using MaxScoreDisjunctionScorer = MaxScoreDisjunctionScorerT<false>;
  class FilteredDisjunctionBulkScorer;
  class MaxScoreBulkScorer;
  class MinShouldMatchWandScorer;
  class MinShouldMatchScorer;

  // Candidate-batch helpers for the bulk scorers.
  static PostingsCandidateBatch copyPostingsCandidates(
      DocsFreqEnum& docsEnum, std::span<int32_t> outDocs,
      int32_t nextDoc, int32_t min, int32_t upTo);
  static PostingsCandidateBatch copyPostingsCandidates(
      DocsOnlyEnum& docsEnum, std::span<int32_t> outDocs,
      int32_t nextDoc, int32_t min, int32_t upTo);
};

} // namespace luxir

// Boolean shape helpers above call the free dispatch functions.
// Include guards make this safe when QueryShape.h includes BooleanQuery.h.
#include "QueryShape.h"
