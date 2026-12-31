// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "FirstFoundQuery.h"

#include <set>

#include "AutomatonQuery.h"
#include "BooleanQuery.h"
#include "BoostQuery.h"
#include "PrefixFrequency.h"
#include "ReadDeclarer.h"
#include "TermInSetQuery.h"
#include "TermQuery.h"
#include "ToParentQuery.h"
#include "luxir/api/build.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/Signal.h"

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

using TermLists = std::vector<std::vector<std::string>>;
using TermVisitor = std::function_ref<void(std::string_view)>;

// A value arm probes indexed terms, without making a weight or reading postings.
bool findsValue(Query& leaf, Query::Context& context, std::optional<TermVisitor> visit = {}) {
  if (auto* term = dynamic_cast<const TermQuery*>(&leaf)) {
    auto* field = context.getCachedFieldInfo(term->getField());
    if (!field || !context.getCachedTerminfo(*field, term->getTerm(), TERM_STATS)) return false;
    if (visit) (*visit)(term->getTerm());
    return true;
  }
  if (auto* expansion = dynamic_cast<MultiTermQuery*>(&leaf)) return expansion->findsAnyTerm(context, visit);
  throw std::logic_error("a typed value arm requires a dictionary query");
}

} // namespace

struct FirstFoundQuery::Reading final : FilterCache::Fact {
  Kind kind;
  // Case variants use one list. Nearest keeps the terms for each field.
  TermLists matches;
  bool searched;  // The nearest values were looked for, which a later request should not have to do again.

  Reading(Kind kind, TermLists matches = {}, bool searched = false)
      : kind(kind), matches(std::move(matches)), searched(searched) {}

  size_t ramBytesUsed() const override {
    size_t bytes = sizeof(*this) + matches.capacity() * sizeof(TermLists::value_type);
    for (const auto& terms : matches) {
      bytes += terms.capacity() * sizeof(std::string);
      for (const auto& term : terms) bytes += term.capacity() + 1;
    }
    return bytes;
  }
};

Query* FirstFoundQuery::arm(Kind reading) const {
  auto found = std::ranges::find(arms, reading, &Arm::reading);
  return found != arms.end() ? found->query : nullptr;
}

bool FirstFoundQuery::equalsSameKind(const Query& rhs) const {
  const auto& q = static_cast<const FirstFoundQuery&>(rhs);
  return std::ranges::equal(arms, q.arms, [](const Arm& a, const Arm& b) {
    return a.reading == b.reading && (a.query == b.query || (a.query && b.query && a.query->equals(*b.query)));
  }) && std::ranges::equal(nearest, q.nearest);
}

uint64_t FirstFoundQuery::hashImpl() const {
  uint64_t hash = Query::hashImpl();
  for (const auto& a : arms) {
    hash = mixHash(hash, a.reading);
    if (a.query) hash = mixHash(hash, a.query->hash());
  }
  for (const auto& f : nearest) {
    hash = mixHash(mixHash(hash, f.field), f.term);
    hash = mixHash(hash, f.edits);
    hash = mixHash(mixHash(hash, f.protectDigits), f.protectFirst);
    if (auto path = f.sourcePath()) hash = mixHash(hash, *path);
  }
  return hash;
}

FilterKeyScope FirstFoundQuery::appendFilterKey(FilterKeyBuilder& out, const FilterKeyContext& ctx) const {
  auto scope = ctx.limitedScans || limitedPostings ? FilterKeyScope::REQUEST_STABLE : FilterKeyScope::CORE_STABLE;
  out.appendKind(kind);
  out.appendInt32(maxExpansions);
  out.appendSize(arms.size());
  for (const auto& a : arms) {
    out.appendByte((uint8_t)a.reading);
    if (a.query) scope = strongestFilterKeyScope(scope, a.query->appendFilterKey(out, ctx));
  }
  out.appendSize(nearest.size());
  for (const auto& f : nearest) {
    out.appendString(f.field);
    out.appendTerm(f.term);
    out.appendInt32(f.edits);
    out.appendBool(f.protectDigits);
    out.appendBool(f.protectFirst);
    auto path = f.sourcePath();
    out.appendBool(path.has_value());
    if (path) out.appendString(*path);
  }
  return scope;
}

void FirstFoundQuery::validateLogicalImpl(PlanningContext& planning, float multiplier) const {
  for (const auto& a : arms) if (a.query) a.query->validateLogical(planning, multiplier);
}

void FirstFoundQuery::declareReads(ReadDeclarer& reads, PlanningContext& view, int32_t flags, float multiplier) const {
  reads.child(*arm(Kind::AS_TYPED), view, flags, multiplier, {ReadEdge::Role::FORWARD});
  reads.undeclared(*this);  // the other arms need their dictionaries only on demand
}

void FirstFoundQuery::declareReportReads(ReadDeclarer& reads, PlanningContext& planning) const {
  terms(*arm(Kind::AS_TYPED), rows ? *rows : planning, [&](const Query& leaf, PlanningContext& source) {
    if (auto* term = dynamic_cast<const TermQuery*>(&leaf)) {
      reads.term(source, term->getField(), term->getTerm(), TERM_STATS);
    } else {
      reads.undeclared(leaf);
    }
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
    default:
      auto* pattern = dynamic_cast<const AutomatonQuery*>(&query);
      return pattern && pattern->hasAlternateCase();
  }
}

FirstFoundQuery::Reading FirstFoundQuery::choose(Context& context, bool wholeOnly) const {
  Signal::emit("firstFoundDictionaryLookup");
  auto lookup = [&](PlanningContext& source) -> Context& {
    return &source == &context.planningContext() ? context : *Context::create(&context.arena(), source);
  };
  try {
    for (const auto& a : arms) {
      if (wholeOnly && a.reading != Kind::AS_TYPED && a.reading != Kind::OTHER_CASE) continue;
      if (!a.query) return {a.reading};
      if (a.reading == Kind::OTHER_CASE) {
        RequestMemResource memory(context.planningContext().memoryTracker, {}, "typed case variants");
        std::pmr::set<std::pmr::string, std::less<>> names(&memory);
        terms(*a.query, context.planningContext(), [&](Query& leaf, PlanningContext& source) {
          findsValue(leaf, lookup(source), [&](std::string_view term) {
            if (!names.contains(term)) names.emplace(term);
          });
          return false;
        });
        if (!names.empty()) {
          TermLists matches;
          auto& values = matches.emplace_back();
          values.reserve(names.size());
          for (const auto& name : names) values.emplace_back(name);
          return {a.reading, std::move(matches)};
        }
      } else {
        bool found = false;
        bool exhaustive = a.reading == Kind::BEGINNING && context.multiTermBudget().getLimits().limited();
        terms(*a.query, context.planningContext(), [&](Query& leaf, PlanningContext& source) {
          found |= findsValue(leaf, lookup(source));
          return found && !exhaustive;
        });
        if (found) return {a.reading};
      }
    }
    if (!wholeOnly && !nearest.empty()) {
      RequestMemResource memory(context.planningContext().memoryTracker, {}, "typed nearest values");
      using FieldTerms = std::pmr::set<std::pmr::string, std::less<>>;
      std::vector<FieldTerms> closest;
      struct Expansion {
        const NearestField* field;
        size_t segment;
        MultiTermBudget* budget;
        int64_t terms = 0;
        int64_t postings = 0;
      };
      std::pmr::vector<Expansion> expansions(&memory);
      int distance = SimilarPattern::MAX_EDITS + 1;
      for (const auto& field : nearest) {
        auto& names = closest.emplace_back(&memory);
        auto& scoped = field.source ? lookup(*field.source) : context;
        auto& budget = scoped.multiTermBudget();
        const auto& limits = budget.getLimits();
        bool limited = limits.maxExpansions > 0 || limits.maxPostings > 0;
        field.visit(scoped, [&](const NearestField::Match& match) {
          if (match.edits < distance) {
            for (auto& field : closest) field.clear();
            expansions.clear();
            distance = match.edits;
          }
          if (match.edits != distance) return;
          if (!names.contains(match.term)) names.emplace(match.term);
          if (limited) {
            if (expansions.empty() || expansions.back().field != &field || expansions.back().segment != match.segment) {
              expansions.emplace_back(&field, match.segment, &budget);
            }
            auto& expansion = expansions.back();
            expansion.terms++;
            expansion.postings += match.docFreq;
          }
        });
      }
      // Scan limits apply during the walk. Only the closest terms expand to postings.
      for (const auto& expansion : expansions) {
        auto& budget = *expansion.budget;
        if (expansion.terms > budget.maxExpansions()) {
          budget.throwTooManyExpansions(std::format("nearest values on field '{}'", expansion.field->field));
        }
        if (expansion.postings > 0 && !budget.chargePostings(expansion.postings)) {
          budget.throwPostings(std::format("nearest values on field '{}'", expansion.field->field));
        }
      }
      if (distance <= SimilarPattern::MAX_EDITS) {
        TermLists matches;
        matches.reserve(closest.size());
        for (const auto& field : closest) {
          auto& values = matches.emplace_back();
          values.reserve(field.size());
          for (const auto& name : field) values.emplace_back(name);
        }
        return {Kind::NEAREST, std::move(matches), true};
      }
    }
  } catch (const ResourceExhaustedError& error) {
    if (!MultiTermBudget::isLimit(error)) throw;
    return {Kind::LIMITED};
  }
  return {Kind::NOT_FOUND, {}, !nearest.empty()};
}

const FirstFoundQuery::Reading& FirstFoundQuery::resolve(PlanningContext& view, google::protobuf::Arena& arena,
                                                         bool wholeOnly) const {
  auto* use = view.getFilterUse(*this);
  if (auto* known = use ? use->loadFact() : nullptr) return static_cast<const Reading&>(*known);
  auto reading = choose(*Context::create(&arena, view), wholeOnly);
  // A menu has an allowance of its own, not a share of the request's. What that
  // refuses says nothing about the list.
  bool ownRefusal = reading.kind == Kind::LIMITED && !view.limits.multiTermBudget->isShare();
  if (!use || ownRefusal || (wholeOnly && reading.kind != Kind::AS_TYPED && reading.kind != Kind::OTHER_CASE)) {
    return *arenaCreate<Reading>(arena, std::move(reading));
  }
  auto kept = std::make_shared<Reading>(std::move(reading));
  // The other readings take a lookup or two, less than an entry is worth.
  if (kept->searched) use->storeFact(kept);
  else use->pinFact(kept);
  return *kept;
}

FirstFoundQuery::Kind FirstFoundQuery::wholeReading(PlanningContext& view, google::protobuf::Arena& arena) const {
  return resolve(rows ? *rows : view, arena, true).kind;
}

bool FirstFoundQuery::admitMoreFrequentBeginning(Query* foldedWhole, PlanningContext& view,
                                                 google::protobuf::Arena& arena) const {
  assert(arms.front().reading == Kind::BEGINNING);
  auto sum = [&](Query* query, PlanningContext& start) -> std::optional<int64_t> {
    if (!query) return 0;
    std::set<std::pair<IndexReader*, std::string_view>> fields;
    int64_t total = 0;
    bool refused = terms(*query, start, [&](Query& leaf, PlanningContext& planning) {
      auto& context = *Context::create(&arena, planning);
      int64_t freq = 0;
      if (auto* expansion = dynamic_cast<MultiTermQuery*>(&leaf)) {
        if (!fields.emplace(&planning.topReader, expansion->getField()).second) return false;
        auto handle = expansion->declareFrequency(context);
        if (!PrefixFrequency::collect(std::span(&handle, 1))) return true;
        freq = handle.statistics().sum;
      } else {
        const auto& term = static_cast<const TermQuery&>(leaf);
        if (!fields.emplace(&planning.topReader, term.getField()).second) return false;
        if (auto* field = context.getCachedFieldInfo(term.getField())) {
          if (auto* info = context.getCachedTerminfo(*field, term.getTerm(), TERM_STATS)) freq = info->termStats.docFreq;
        }
      }
      if (__builtin_add_overflow(total, freq, &total)) throw std::overflow_error("value docFreq exceeds int64");
      return false;
    });
    return refused ? std::nullopt : std::optional(total);
  };
  auto& source = rows ? *rows : view;
  auto* use = source.getFilterUse(*this);
  const auto* known = use ? static_cast<const Reading*>(use->loadFact()) : nullptr;
  if (known && known->kind != Kind::BEGINNING) return false;
  auto beginning = sum(arm(Kind::BEGINNING), source);
  if (!beginning || *beginning == 0) return false;
  auto whole = sum(foldedWhole, view);
  if (!whole || *beginning <= *whole) return false;
  if (use && !known) use->pinFact(std::make_shared<Reading>(Kind::BEGINNING));
  return true;
}

std::optional<bool> FirstFoundQuery::prefixAdmission(const MultiTermQuery& prefix, PlanningContext& view) const {
  auto* beginning = arm(Kind::BEGINNING);
  if (!beginning || !beginning->equals(prefix)) return std::nullopt;
  auto* use = (rows ? *rows : view).getFilterUse(*this);
  auto* found = use ? static_cast<const Reading*>(use->loadFact()) : nullptr;
  if (!found) return std::nullopt;
  if (found->kind == Kind::BEGINNING) return true;
  if (found->kind == Kind::LIMITED) return false;
  return std::nullopt;
}

Query* FirstFoundQuery::selected(const Reading& reading, PlanningContext& view) const {
  if (reading.kind == Kind::NEAREST) {
    return &view.getOrCreateLogicalPlan<Query>(*this, [&]() -> Query* {
      auto leaves = view.pool.make_span<Query*>(nearest.size());
      size_t count = 0;
      for (size_t i = 0; i < nearest.size(); ++i) {
        const auto& terms = reading.matches[i];
        if (terms.empty()) continue;
        const auto& field = nearest[i];
        auto values = view.pool.make_span<std::string_view>(terms.size());
        std::ranges::transform(terms, values.begin(), [&](const auto& term) { return api::build::arenaStr(view.pool, term); });
        Query* leaf = view.pool.make<TermInSetQuery>(field.field, values);
        if (field.source) leaf = view.pool.make<ToParentQuery>(leaf, *field.source, *field.relation,
                                                             RowReduction{RowReduction::MAXIMUM});
        leaves[count++] = leaf;
      }
      assert(count != 0);
      if (count == 1) return leaves.front();
      return view.pool.make<BooleanQuery>(std::span<Query*>{}, leaves.first(count),
                                           std::span<Query*>{}, std::span<Query*>{});
    });
  }
  if (auto* query = arm(reading.kind)) return query;
  return arm(Kind::AS_TYPED);
}

Query::Weight* FirstFoundQuery::createWeight(Context& context, int32_t flags, float multiplier) {
  const auto& reading = resolve(context.planningContext(), context.arena());
  auto& query = *selected(reading, context.planningContext());
  if (reading.kind != Kind::BEGINNING && reading.kind != Kind::OTHER_CASE && reading.kind != Kind::NEAREST) {
    return context.buildForwardedChildWeight(*this, query, flags, multiplier);
  }
  // Admission has already enforced the limits. The selected query can
  // replay its scan for scoring, counting or a nested view, and in a later
  // round of the list, without paying again.
  boost::container::small_vector<std::pair<PlanningContext*, MultiTermBudget*>, 4> budgets;
  auto restore = scope_guard([&] {
    for (auto [source, budget] : budgets) source->limits.multiTermBudget = budget;
  });
  auto replay = [&](PlanningContext& source) {
    auto* budget = source.limits.multiTermBudget;
    if (budget->getLimits().limited()) {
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
  auto& view = context.planningContext();
  selected(resolve(view, context.arena()), view)->visit(visitor, context, boost);
}

void FirstFoundQuery::readReport(api::TypedValue& value, PlanningContext& list, google::protobuf::Arena& arena) const {
  auto& source = rows ? *rows : list;
  const auto& reading = resolve(source, arena);
  value.reading = reading.kind;
  if (!reading.matches.empty()) {
    size_t count = 0;
    for (const auto& terms : reading.matches) count += terms.size();
    auto values = source.pool.make_span<std::string_view>(count);
    auto end = values.begin();
    for (const auto& terms : reading.matches) end = std::ranges::copy(terms, end).out;
    std::ranges::sort(values);
    values = values.first(std::ranges::unique(values).begin() - values.begin());
    for (auto& term : values) term = api::build::arenaStr(source.pool, term);
    value.values = values;
  }
  if (list.proofNotes && (reading.kind == Kind::BEGINNING || reading.kind == Kind::OTHER_CASE)) {
    terms(*selected(reading, source), source, [&](const Query& leaf, PlanningContext&) {
      if (auto* expansion = dynamic_cast<const MultiTermQuery*>(&leaf)) {
        list.proofNotes->push_back(std::format("op {}: {}", list.opName, expansion->describe()));
      }
      return false;
    });
  }
  if (list.proofNotes && reading.kind == Kind::NEAREST) {
    std::string note = std::format("op {}: nearest values", list.opName);
    for (auto term : value.values) std::format_to(std::back_inserter(note), " '{}'", term);
    list.proofNotes->push_back(std::move(note));
  }
}

} // namespace luxir
