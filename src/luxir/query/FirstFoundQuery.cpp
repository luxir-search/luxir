// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "FirstFoundQuery.h"

#include <set>

#include "AutomatonQuery.h"
#include "BooleanQuery.h"
#include "BoostQuery.h"
#include "ReadDeclarer.h"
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

bool expansionLimit(const ResourceExhaustedError& error) {
  return error.code == "too_many_terms_examined" || error.code == "too_many_expansions"
      || error.code == "too_many_expansion_postings";
}

bool equalArm(const Query* a, const Query* b) {
  return a == b || (a && b && a->equals(*b));
}

} // namespace

bool FirstFoundMemo::Key::operator==(const Key& rhs) const {
  return view == rhs.view && equalArm(query, rhs.query);
}

size_t FirstFoundMemo::Hash::operator()(const Key& key) const {
  return key.query->hash() ^ std::hash<const IndexReader*>()(key.view);
}

bool FirstFoundQuery::equalsSameKind(const Query& rhs) const {
  const auto& q = static_cast<const FirstFoundQuery&>(rhs);
  return limitedBeginning == q.limitedBeginning && equalArm(exact, q.exact)
      && equalArm(otherCase, q.otherCase) && equalArm(beginning, q.beginning);
}

uint64_t FirstFoundQuery::hashImpl() const {
  uint64_t hash = mixHash(Query::hashImpl(), limitedBeginning);
  for (const auto* arm : {exact, otherCase, beginning}) hash = mixHash(hash, arm ? arm->hash() : 0);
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
  for (const auto* arm : {exact, otherCase, beginning}) {
    out.appendBool(arm != nullptr);
    if (arm) scope = strongestFilterKeyScope(scope, arm->appendFilterKey(out, ctx));
  }
  return scope;
}

void FirstFoundQuery::validateLogicalImpl(PlanningContext& planning, float multiplier) const {
  for (const auto* arm : {exact, otherCase, beginning}) {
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
  } catch (const ResourceExhaustedError& error) {
    if (!expansionLimit(error)) throw;
    return {Kind::LIMITED};
  }
  return {Kind::NOTHING};
}

FirstFoundQuery::Reading FirstFoundQuery::resolve(PlanningContext& view, google::protobuf::Arena& arena) const {
  FirstFoundMemo::Key key{this, &view.topReader};
  // Planning is serial, and the report asks after it, so nobody else is here.
  auto found = memo.readings.find(key);
  if (found != memo.readings.end()) return found->second;
  auto reading = choose(*Context::create(&arena, view));
  memo.readings.emplace(key, reading);
  return reading;
}

Query* FirstFoundQuery::selected(Kind reading) const {
  if (reading == Kind::OTHER_CASE) return otherCase;
  if (reading == Kind::BEGINNING) return beginning;
  return exact;
}

Query::Weight* FirstFoundQuery::createWeight(Context& context, int32_t flags, float multiplier) {
  auto reading = resolve(context.planningContext(), context.arena()).kind;
  auto& query = *selected(reading);
  if (reading != Kind::BEGINNING && reading != Kind::OTHER_CASE) {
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
  return context.buildForwardedChildWeight(*this, query, flags, multiplier);
}

void FirstFoundQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  selected(resolve(context.planningContext(), context.arena()).kind)->visit(visitor, context, boost);
}

void FirstFoundQuery::readReport(api::TypedValue& value, google::protobuf::Arena& arena) const {
  auto& source = reportContext;
  auto reading = resolve(source, arena);
  value.reading = reading.kind;
  value.values = reading.values;
  if (source.proofNotes && (reading.kind == Kind::BEGINNING || reading.kind == Kind::OTHER_CASE)) {
    terms(*selected(reading.kind), source, [&](const Query& leaf, PlanningContext& view) {
      source.proofNotes->push_back(std::format("op {}: {}", view.opName,
                                             static_cast<const MultiTermQuery&>(leaf).describe()));
      return false;
    });
  }
}

} // namespace luxir
