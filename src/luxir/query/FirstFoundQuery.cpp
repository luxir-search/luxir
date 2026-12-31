// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "FirstFoundQuery.h"

#include <map>
#include <set>

#include "AutomatonQuery.h"
#include "BooleanQuery.h"
#include "BoostQuery.h"
#include "FuzzyQuery.h"
#include "ReadDeclarer.h"
#include "TermInSetQuery.h"
#include "TermQuery.h"
#include "ToParentQuery.h"
#include "luxir/api/build.h"
#include "luxir/store/ReadScopeBinding.h"

namespace luxir {
namespace {

// The arms are disjunctions of field leaves, possibly weighted or joined
// from their row spaces. A visit can stop as soon as one leaf answers.
bool terms(Query& query, Query::PlanningContext& view,
           std::function_ref<bool(Query&, Query::PlanningContext&)> leaf) {
  switch (query.getKind()) {
    case QueryKind::BOOLEAN:
      return std::ranges::any_of(static_cast<const BooleanQuery&>(query).getOptional(), [&](Query* child) {
        return terms(*child, view, leaf);
      });
    case QueryKind::BOOST:
      return terms(*static_cast<const BoostQuery&>(query).getChild(), view, leaf);
    case QueryKind::TO_PARENT: {
      auto& join = static_cast<const ToParentQuery&>(query);
      return terms(*join.getChild(), join.getSource(), leaf);
    }
    case QueryKind::NONE: return false;
    default: return leaf(query, view);
  }
}

bool hasLimits(const MultiTermBudget& budget) {
  const auto& limits = budget.getLimits();
  return limits.maxTermsExamined > 0 || limits.maxExpansions > 0 || limits.maxPostings > 0;
}

bool equalArm(const Query* a, const Query* b) {
  return a == b || (a && b && a->equals(*b));
}

using ClosestTerms = std::pmr::map<const Query*, std::pmr::set<std::pmr::string, std::less<>>>;

// Keep the row scope of each field while replacing the fuzzy leaves with
// membership in exactly the terms that won across all fields and segments.
Query* rewriteNearest(MemPool& pool, Query& query, const ClosestTerms& closest,
                      std::pmr::vector<std::string_view>& names) {
  switch (query.getKind()) {
    case QueryKind::BOOLEAN: {
      auto children = static_cast<const BooleanQuery&>(query).getOptional();
      auto rewritten = pool.make_span<Query*>(children.size());
      size_t size = 0;
      for (auto* child : children) {
        if (auto* matched = rewriteNearest(pool, *child, closest, names)) rewritten[size++] = matched;
      }
      if (size < 2) return size ? rewritten.front() : nullptr;
      return pool.make<BooleanQuery>(std::span<Query*>{}, rewritten.first(size),
                                     std::span<Query*>{}, std::span<Query*>{});
    }
    case QueryKind::TO_PARENT: {
      auto& join = static_cast<const ToParentQuery&>(query);
      auto* child = rewriteNearest(pool, *join.getChild(), closest, names);
      return child ? pool.make<ToParentQuery>(child, join.getSource(), join.getRelation(), join.getReduction())
                   : nullptr;
    }
    case QueryKind::FUZZY: {
      auto found = closest.find(&query);
      if (found == closest.end()) return nullptr;
      auto values = pool.make_span<std::string_view>(found->second.size());
      std::ranges::transform(found->second, values.begin(), [&](const auto& name) {
        return api::build::arenaStr(pool, name);
      });
      names.insert(names.end(), values.begin(), values.end());
      return pool.make<TermInSetQuery>(static_cast<const FuzzyQuery&>(query).getField(), values);
    }
    default: std::unreachable();
  }
}

} // namespace

bool FirstFoundMemo::Key::operator==(const Key& rhs) const {
  return view == rhs.view && privateBudget == rhs.privateBudget && equalArm(query, rhs.query);
}

size_t FirstFoundMemo::Hash::operator()(const Key& key) const {
  return key.query->hash() ^ std::hash<const IndexReader*>()(key.view)
      ^ std::hash<const MultiTermBudget*>()(key.privateBudget);
}

bool FirstFoundQuery::equalsSameKind(const Query& rhs) const {
  const auto& q = static_cast<const FirstFoundQuery&>(rhs);
  return limitedBeginning == q.limitedBeginning && equalArm(exact, q.exact)
      && equalArm(otherCase, q.otherCase) && equalArm(beginning, q.beginning) && equalArm(nearest, q.nearest);
}

uint64_t FirstFoundQuery::hashImpl() const {
  uint64_t hash = mixHash(Query::hashImpl(), limitedBeginning);
  for (const auto* arm : {exact, otherCase, beginning, nearest}) hash = mixHash(hash, arm ? arm->hash() : 0);
  return hash;
}

FilterKeyScope FirstFoundQuery::appendFilterKey(FilterKeyBuilder& out, const FilterKeyContext& ctx) const {
  auto scope = FilterKeyScope::CORE_STABLE;
  const auto& limits = reportContext.limits.multiTermBudget->getLimits();
  if (ctx.limitedScans || limits.maxTermsExamined > 0 || limits.maxPostings > 0) {
    scope = FilterKeyScope::REQUEST_STABLE;
  }
  out.appendKind(kind);
  out.appendInt32(limits.maxExpansions);
  out.appendBool(limitedBeginning);
  for (const auto* arm : {exact, otherCase, beginning, nearest}) {
    out.appendBool(arm != nullptr);
    if (arm) scope = strongestFilterKeyScope(scope, arm->appendFilterKey(out, ctx));
  }
  return scope;
}

void FirstFoundQuery::validateLogicalImpl(PlanningContext& planning, float multiplier) const {
  for (const auto* arm : {exact, otherCase, beginning, nearest}) {
    if (arm) arm->validateLogical(planning, multiplier);
  }
}

void FirstFoundQuery::declareReads(ReadDeclarer& reads, PlanningContext& view, int32_t flags, float multiplier) const {
  reads.child(*exact, view, flags, multiplier, {ReadEdge::Role::FORWARD});
  reads.undeclared(*this);  // the other arms need their dictionaries only on demand
}

void FirstFoundQuery::declareReportReads(ReadDeclarer& reads) const {
  terms(*exact, reportContext, [&](const Query& leaf, PlanningContext& source) {
    assert(leaf.getKind() == QueryKind::TERM);
    const auto& term = static_cast<const TermQuery&>(leaf);
    reads.term(source, term.getField(), term.getTerm(), TERM_STATS);
    return false;
  });
}

bool FirstFoundQuery::hasAlternateCase(const Query& query) {
  switch (query.getKind()) {
    case QueryKind::BOOLEAN:
      return std::ranges::any_of(static_cast<const BooleanQuery&>(query).getOptional(), [](const Query* child) {
        return hasAlternateCase(*child);
      });
    case QueryKind::BOOST: return hasAlternateCase(*static_cast<const BoostQuery&>(query).getChild());
    case QueryKind::TO_PARENT: return hasAlternateCase(*static_cast<const ToParentQuery&>(query).getChild());
    case QueryKind::AUTOMATON: return static_cast<const AutomatonQuery&>(query).hasAlternateCase();
    default: return false;
  }
}

FirstFoundQuery::Reading FirstFoundQuery::choose(Context& context) const {
  auto lookup = [&](PlanningContext& source) -> Context& {
    return &source == &context.planningContext() ? context : *Context::create(&context.arena(), source);
  };
  if (terms(*exact, context.planningContext(), [&](const Query& leaf, PlanningContext& source) {
        assert(leaf.getKind() == QueryKind::TERM);
        const auto& term = static_cast<const TermQuery&>(leaf);
        auto& scoped = lookup(source);
        auto* field = scoped.getCachedFieldInfo(term.getField());
        return field && scoped.getCachedTerminfo(*field, term.getTerm(), TERM_STATS);
      })) {
    return {Kind::NONE};
  }
  try {
    if (otherCase) {
      RequestMemResource memory(context.planningContext().memoryTracker, {}, "typed case variants");
      std::pmr::set<std::pmr::string, std::less<>> names(&memory);
      terms(*otherCase, context.planningContext(), [&](Query& leaf, PlanningContext& source) {
        auto& scan = static_cast<MultiTermQuery&>(leaf);
        scan.findsAnyTerm(lookup(source), [&](std::string_view term) {
          if (!names.contains(term)) names.emplace(term);
        });
        return false;
      });
      if (!names.empty()) {
        auto values = context.pool.make_span<std::string_view>(names.size());
        std::ranges::transform(names, values.begin(), [&](auto& name) { return api::build::arenaStr(context.pool, name); });
        return {Kind::OTHER_CASE, values};
      }
    }
    if (limitedBeginning) return {Kind::LIMITED};
    if (beginning) {
      bool found = false;
      bool limited = hasLimits(context.multiTermBudget());
      terms(*beginning, context.planningContext(), [&](Query& leaf, PlanningContext& source) {
        auto& scan = static_cast<MultiTermQuery&>(leaf);
        found |= scan.findsAnyTerm(lookup(source));
        return found && !limited;
      });
      if (found) return {Kind::BEGINNING};
    }
    if (nearest) {
      RequestMemResource memory(context.planningContext().memoryTracker, {}, "typed nearest values");
      ClosestTerms closest(&memory);
      struct Expansion {
        const FuzzyQuery* leaf;
        size_t segment;
        MultiTermBudget* budget;
        int64_t terms = 0;
        int64_t postings = 0;
      };
      std::pmr::vector<Expansion> expansions(&memory);
      int distance = SimilarPattern::MAX_EDITS + 1;
      terms(*nearest, context.planningContext(), [&](Query& leaf, PlanningContext& source) {
        assert(leaf.getKind() == QueryKind::FUZZY);
        auto& fuzzy = static_cast<const FuzzyQuery&>(leaf);
        auto& scoped = lookup(source);
        auto& budget = scoped.multiTermBudget();
        const auto& limits = budget.getLimits();
        bool limited = limits.maxExpansions > 0 || limits.maxPostings > 0;
        fuzzy.visitNearest(scoped, [&](const FuzzyQuery::NearestMatch& match) {
          if (match.edits < distance) {
            closest.clear();
            expansions.clear();
            distance = match.edits;
          }
          if (match.edits != distance) return;
          auto& names = closest[&leaf];
          if (!names.contains(match.term)) names.emplace(match.term);
          if (limited) {
            if (expansions.empty() || expansions.back().leaf != &fuzzy || expansions.back().segment != match.segment) {
              expansions.emplace_back(&fuzzy, match.segment, &budget);
            }
            auto& expansion = expansions.back();
            expansion.terms++;
            expansion.postings += match.docFreq;
          }
        });
        return false;
      });
      // Scan limits apply during the walk. Only the closest terms expand to postings.
      for (const auto& expansion : expansions) {
        auto& budget = *expansion.budget;
        if (expansion.terms > budget.maxExpansions()) {
          budget.throwTooManyExpansions(std::format("nearest values on field '{}'", expansion.leaf->getField()));
        }
        if (expansion.postings > 0 && !budget.chargePostings(expansion.postings)) {
          budget.throwPostings(std::format("nearest values on field '{}'", expansion.leaf->getField()));
        }
      }
      if (!closest.empty()) {
        std::pmr::vector<std::string_view> names(&memory);
        auto* query = rewriteNearest(context.pool, *nearest, closest, names);
        std::ranges::sort(names);
        auto unique = std::ranges::unique(names).begin() - names.begin();
        auto values = context.pool.make_span<std::string_view>((size_t)unique);
        std::copy_n(names.begin(), unique, values.begin());
        return {Kind::NEAREST, values, query};
      }
    }
  } catch (const ResourceExhaustedError& error) {
    if (!MultiTermBudget::isLimit(error)) throw;
    return {Kind::LIMITED};
  }
  return {Kind::NOTHING};
}

FirstFoundQuery::Reading FirstFoundQuery::resolve(PlanningContext& view, google::protobuf::Arena& arena) const {
  FirstFoundMemo::Key key{this, &view.topReader};
  // Planning is serial, and the report asks after it, so nobody else is here.
  auto found = memo.readings.find(key);
  if (found != memo.readings.end()) return found->second;
  // An independent allowance can reuse a list's reading. Its own choices
  // must not reach other operations or a list that will retry later.
  auto* budget = view.limits.multiTermBudget;
  if (budget && !budget->isShare()) {
    key.privateBudget = budget;
    found = memo.readings.find(key);
    if (found != memo.readings.end()) return found->second;
  }
  auto reading = choose(*Context::create(&arena, view));
  memo.readings.emplace(key, reading);
  return reading;
}

std::optional<bool> FirstFoundQuery::prefixAdmission(const MultiTermQuery& prefix) const {
  if (!beginning || !beginning->equals(prefix)) return std::nullopt;
  auto found = memo.readings.find({this, &reportContext.topReader});
  if (found == memo.readings.end()) return std::nullopt;
  if (found->second.kind == Kind::BEGINNING) return true;
  if (found->second.kind == Kind::LIMITED) return false;
  return std::nullopt;
}

Query* FirstFoundQuery::selected(const Reading& reading) const {
  if (reading.kind == Kind::NEAREST) return reading.rewritten;
  if (reading.kind == Kind::OTHER_CASE) return otherCase;
  if (reading.kind == Kind::BEGINNING) return beginning;
  return exact;
}

Query::Weight* FirstFoundQuery::createWeight(Context& context, int32_t flags, float multiplier) {
  auto reading = resolve(context.planningContext(), context.arena());
  auto& query = *selected(reading);
  if (reading.kind != Kind::BEGINNING && reading.kind != Kind::OTHER_CASE && reading.kind != Kind::NEAREST) {
    return context.buildForwardedChildWeight(*this, query, flags, multiplier);
  }
  // Admission has already enforced the limits. The selected query can
  // replay its scan for scoring, counting or a nested view.
  boost::container::small_vector<std::pair<PlanningContext*, MultiTermBudget*>, 4> budgets;
  auto restore = scope_guard([&] {
    for (auto [source, budget] : budgets) source->limits.multiTermBudget = budget;
  });
  auto replay = [&](PlanningContext& source) {
    auto* budget = source.limits.multiTermBudget;
    if (hasLimits(*budget)) {
      budgets.emplace_back(&source, budget);
      source.limits.multiTermBudget = &source.admittedMultiTermReplay();
    }
  };
  replay(context.planningContext());
  terms(query, context.planningContext(), [&](const Query&, PlanningContext& source) {
    replay(source);
    return false;
  });
#ifndef NDEBUG
  if (reading.kind == Kind::NEAREST && context.logicalValidationActive()) {
    query.validateLogical(context.planningContext(), multiplier);
  }
#endif
  return context.buildForwardedChildWeight(*this, query, flags, multiplier);
}

void FirstFoundQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  selected(resolve(context.planningContext(), context.arena()))->visit(visitor, context, boost);
}

void FirstFoundQuery::readReport(api::TypedValue& value, google::protobuf::Arena& arena) const {
  auto& source = reportContext;
  auto reading = resolve(source, arena);
  value.reading = reading.kind;
  value.values = reading.values;
  if (source.proofNotes && (reading.kind == Kind::BEGINNING || reading.kind == Kind::OTHER_CASE)) {
    terms(*selected(reading), source, [&](const Query& leaf, PlanningContext& view) {
      source.proofNotes->push_back(std::format("op {}: {}", view.opName,
                                             static_cast<const MultiTermQuery&>(leaf).describe()));
      return false;
    });
  }
  if (source.proofNotes && reading.kind == Kind::NEAREST) {
    std::string note = std::format("op {}: nearest values", source.opName);
    for (auto term : reading.values) std::format_to(std::back_inserter(note), " '{}'", term);
    source.proofNotes->push_back(std::move(note));
  }
}

} // namespace luxir
