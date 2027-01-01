// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "FirstFoundQuery.h"

#include <climits>
#include <ranges>
#include <set>

#include "AutomatonQuery.h"
#include "BooleanQuery.h"
#include "BoostQuery.h"
#include "ReadDeclarer.h"
#include "SimpleQueryLowering.h"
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

void NearestScore::add(const NearestScore& rhs) {
  if (rhs.edits < edits) *this = rhs;
  else if (rhs.edits == edits) {
    expansions = std::max(expansions, rhs.expansions);
    if (__builtin_add_overflow(docFreq, rhs.docFreq, &docFreq)) throw std::overflow_error("value docFreq exceeds int64");
  }
}

size_t FirstFoundReading::ramBytesUsed() const {
  size_t bytes = sizeof(*this) + matches.capacity() * sizeof(matches.front());
  for (const auto& terms : matches) {
    bytes += terms.capacity() * sizeof(std::string);
    for (const auto& term : terms) bytes += term.capacity() + 1;
  }
  return bytes;
}

struct FirstFoundQuery::NearestValues : NearestScore {
  std::pmr::set<std::pmr::string, std::less<>> names;
  size_t segment = 0;
  int64_t count = 0;  // The number of closest terms in the current segment.

  explicit NearestValues(std::pmr::memory_resource& memory) : names(&memory) {}

  void add(const NearestField::Match& match) {
    if (match.edits > edits) return;
    if (match.edits < edits) {
      names.clear();
      count = 0;
      static_cast<NearestScore&>(*this) = NearestScore{.edits = match.edits};
    }
    if (!names.contains(match.term)) names.emplace(match.term);
    if (segment != match.segment) {
      segment = match.segment;
      count = 0;
    }
    NearestScore::add({match.edits, ++count, match.docFreq});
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
    hash = mixHash(mixHash(hash, f.name), f.term);
    hash = mixHash(hash, f.edits);
    hash = mixHash(mixHash(hash, f.protectDigits), f.protectFirst);
    hash = mixHash(mixHash(hash, f.lead), f.twoFrom);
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
    out.appendString(f.name);
    out.appendTerm(f.term);
    out.appendInt32(f.edits);
    out.appendBool(f.protectDigits);
    out.appendBool(f.protectFirst);
    out.appendTerm(f.lead);
    out.appendInt32(f.twoFrom);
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
  if (declareReadingScans(reads, view)) {
    reads.child(*arm(Kind::AS_TYPED), view, flags, multiplier, {ReadEdge::Role::FORWARD});
  }
  reads.undeclared(*this);
}

void FirstFoundQuery::declareReportReads(ReadDeclarer& reads, PlanningContext& planning) const {
  auto& view = rows ? *rows : planning;
  if (!declareReadingScans(reads, view)) return;
  terms(*arm(Kind::AS_TYPED), view, [&](const Query& leaf, PlanningContext& source) {
    if (auto* term = dynamic_cast<const TermQuery*>(&leaf)) {
      reads.term(source, term->getField(), term->getTerm(), TERM_STATS);
    } else {
      reads.onDemand(leaf);
    }
    return false;
  });
}

const FirstFoundQuery::Reading* FirstFoundQuery::preparedReading() const {
  return prepared && (prepared->kind == arms.front().reading || prepared->kind == Kind::BEGINNING)
      ? prepared : nullptr;
}

bool FirstFoundQuery::declareReadingScans(ReadDeclarer& reads, PlanningContext& view) const {
  if (!arm(Kind::BEGINNING)) return true;
  auto scans = [&](Query* query) {
    if (!query) return;
    terms(*query, view, [&](Query& leaf, PlanningContext& source) {
      auto* scan = dynamic_cast<const MultiTermQuery*>(&leaf);
      if (scan && scan->scansDictionary() && source.topReader.hasCachedBaseImages()) {
        std::string successor;
        reads.wantedDictionary(source, scan->getField(), scan->dictionaryInterval(successor), scan->dictionaryCover());
      }
      return false;
    });
  };
  auto* known = static_cast<const Reading*>(view.pinnedFilterFact(*this));
  if (!known) known = preparedReading();
  if (known) {
    scans(arm(known->kind));
    // selected() falls back to the exact arm for a value that was not found.
    return known->kind == Kind::AS_TYPED || known->kind == Kind::NOT_FOUND || known->kind == Kind::LIMITED;
  }
  // A prepared fallback still competes with the arms before it.
  for (const auto& a : arms) {
    if (a.reading == Kind::OTHER_CASE || a.reading == Kind::BEGINNING) scans(a.query);
    if (prepared && prepared->kind == a.reading) break;
  }
  return true;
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

FirstFoundQuery::Reading FirstFoundQuery::choose(Context& context) const {
  Signal::emit("firstFoundDictionaryLookup");
  auto lookup = [&](PlanningContext& source) -> Context& {
    return &source == &context.planningContext() ? context : *Context::create(&context.arena(), source);
  };
  try {
    for (const auto& a : arms) {
      if (prepared && prepared->kind == a.reading) return *prepared;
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
    if (prepared && (prepared->kind == Kind::NEAREST || prepared->kind == Kind::NOT_FOUND)) return *prepared;
    if (!nearest.empty()) {
      RequestMemResource memory(context.planningContext().memoryTracker, {}, "typed nearest values");
      Reading reading(Kind::NOT_FOUND);
      for (size_t i = 0; i < nearest.size(); ++i) {
        const auto& field = nearest[i];
        auto& scoped = field.source ? lookup(*field.source) : context;
        NearestValues closest(memory);
        field.visit(scoped, [&](const auto& match) { closest.add(match); });
        if (closest.names.empty() || closest.edits > reading.edits) continue;
        if (closest.edits < reading.edits) {
          reading.matches.clear();
          reading.matches.resize(nearest.size());
        }
        reading.kind = Kind::NEAREST;
        reading.add(closest);
        reading.matches[i].assign(closest.names.begin(), closest.names.end());
      }
      return reading;
    }
  } catch (const ResourceExhaustedError& error) {
    if (!MultiTermBudget::isLimit(error)) throw;
    return {Kind::LIMITED};
  }
  return {Kind::NOT_FOUND};
}

bool FirstFoundQuery::admitNearest(const NearestScore& reading, MultiTermBudget& budget) {
  if (reading.expansions > budget.maxExpansions() || reading.docFreq > budget.remainingPostings()) return false;
  return budget.getLimits().maxPostings == 0 || budget.chargePostings(reading.docFreq);
}

const FirstFoundQuery::Reading& FirstFoundQuery::resolve(PlanningContext& view, google::protobuf::Arena& arena) const {
  auto* use = view.getFilterUse(*this);
  if (auto* known = use ? use->loadFact() : nullptr) return static_cast<const Reading&>(*known);
  auto* ready = preparedReading();
  auto reading = ready ? *ready : choose(*Context::create(&arena, view));
  auto& budget = *view.limits.multiTermBudget;
  if (reading.kind == Kind::NEAREST && (!prepared || prepared->kind != Kind::NEAREST) && !admitNearest(reading, budget)) {
    reading = Reading(Kind::LIMITED);
  }
  // What a menu's allowance refuses says nothing about the list.
  if (!use || (reading.kind == Kind::LIMITED && !budget.isShare())) {
    return *arenaCreate<Reading>(arena, std::move(reading));
  }
  auto kept = std::make_shared<Reading>(std::move(reading));
  if (!prepared && !nearest.empty() && (kept->kind == Kind::NEAREST || kept->kind == Kind::NOT_FOUND)) use->storeFact(kept);
  else use->pinFact(kept);
  return *kept;
}

namespace {

struct NearestScan {
  struct End {
    int position;
    int limit;
    NearestTerms nearest;
  };
  std::string lead;  // The literal range can vary under first-letter protection.
  std::vector<uint32_t> prefix;
  std::vector<End> ends;
  int reach = 0;
  int twoFrom;  // INT_MAX if two edits were never allowed.

  bool covers(std::span<const uint32_t> units, std::span<const uint8_t> marks, int two) const {
    if (reach == (int)prefix.size() && units.size() > prefix.size()) return false;
    size_t shared = std::min(units.size(), prefix.size());
    if (!std::ranges::equal(units.first(shared), std::span(prefix).first(shared))) return false;
    int past = (int)shared + 1;
    if (std::min(twoFrom, past) != std::min(two, past)) return false;
    auto found = ends.begin();
    for (size_t i = 0; i < marks.size() && (int)i <= reach; ++i) if (marks[i]) {
      while (found != ends.end() && found->position < (int)i) ++found;
      if (found == ends.end() || found->position != (int)i || found->limit < marks[i]) return false;
    }
    return true;
  }
};

struct NearestScans final : FilterCache::Fact {
  std::vector<std::shared_ptr<const NearestScan>> scans;

  size_t ramBytesUsed() const override {
    size_t bytes = sizeof(*this) + scans.capacity() * sizeof(scans.front());
    for (const auto& scan : scans) {
      bytes += sizeof(*scan) + scan->lead.capacity() + 1 + scan->prefix.capacity() * sizeof(uint32_t)
          + scan->ends.capacity() * sizeof(NearestScan::End);
      for (const auto& end : scan->ends) {
        bytes += end.nearest.terms.capacity() * sizeof(std::string);
        for (const auto& term : end.nearest.terms) bytes += term.capacity() + 1;
      }
    }
    return bytes;
  }
};

} // namespace

void FirstFoundQuery::scanNearest(GreedyNearestField& field, PlanningContext& view, google::protobuf::Arena& arena) {
  const auto& budget = view.limits.multiTermBudget->getLimits();
  bool cache = budget.maxTermsExamined == 0 && budget.maxPostings == 0;
  FilterCache::Use* use = nullptr;
  if (cache) {
    const auto& first = field.ends.front().pattern;
    FilterKeyBuilder key;
    key.appendTag(FilterKeyTag::NEAREST_SCANS);
    key.appendString(field.target->physicalName);
    key.appendBool(!first.lead.empty());
    key.appendString(field.first);
    key.appendInt32(field.lengths.first);
    key.appendInt32(field.lengths.second);
    key.appendBool(first.protectDigits);
    key.appendBool(first.protectFirst);
    use = view.getFactUse(std::move(key), FilterCache::AdmissionLane::EXPANSION, FilterKeyScope::CORE_STABLE);
  }
  const auto* history = use ? static_cast<const NearestScans*>(use->loadFact()) : nullptr;
  RequestMemResource memory(view.memoryTracker, {}, "typed nearest values");
  auto remaining = std::span(field.ends);
  while (!remaining.empty()) {
    auto last = std::ranges::max_element(remaining, {}, [&](const auto& end) {
      return std::pair(end.pattern.tail().size(), end.pattern.edits);
    });
    NearestField pattern{last->pattern};
    pattern.name = field.target->physicalName;
    auto tail = pattern.tail();
    auto rest = std::ranges::partition(remaining, [&](const GreedyNearestEnd& end) {
      const auto& shorter = end.pattern;
      return shorter.fixedLead() == pattern.fixedLead() && tail.starts_with(shorter.tail())
          && (shorter.edits == 1 || (shorter.edits == pattern.edits && shorter.twoFrom == pattern.twoFrom));
    });
    auto group = remaining.first((size_t)(rest.begin() - remaining.begin()));
    remaining = rest;
    std::vector<uint32_t> units(tail.size());
    units.resize((size_t)fuzzy_units::decode(tail, units.data()));
    for (auto& unit : units) unit = automaton::simpleCaseFold(unit);
    std::vector<uint8_t> marks(units.size() + 1);
    for (const auto& end : group) {
      auto& limit = marks[(size_t)fuzzy_units::count(end.pattern.tail())];
      limit = std::max(limit, (uint8_t)end.pattern.edits);
    }
    int offset = pattern.lead.empty() && pattern.protectFirst;
    int twoFrom = pattern.edits == 1 ? INT_MAX : std::max(0, pattern.twoFrom - offset);
    auto lead = pattern.fixedLead();
    std::shared_ptr<const NearestScan> scan;
    if (history) {
      for (const auto& old : history->scans | std::views::reverse) {
        if (old->lead == lead && old->covers(units, marks, twoFrom)) { scan = old; break; }
      }
    }
    if (!scan) {
      auto fresh = std::make_shared<NearestScan>();
      fresh->lead = lead;
      fresh->twoFrom = twoFrom;
      std::vector<uint8_t> positions(marks.size(), 2);
      std::fill_n(positions.begin(), std::min(positions.size(), (size_t)twoFrom), 1);
      std::pmr::vector<NearestValues> values(&memory);
      values.reserve(marks.size());
      for (size_t i = 0; i < marks.size(); ++i) values.emplace_back(memory);
      auto& context = *Context::create(&arena, view);
      if (!cache && group.size() == 1 && pattern.lead.empty() && pattern.twoFrom == 0) {
        fresh->reach = (int)units.size();
        pattern.visit(context, [&](const auto& match) { values.back().add(match); });
      } else {
        pattern.visit(context, units, {positions, marks, &fresh->reach}, [&](int end, const auto& match) {
          values[(size_t)end].add(match);
        });
      }
      fresh->prefix.assign(units.begin(), units.begin() + std::min(units.size(), (size_t)fresh->reach + 1));
      for (int i = 0; i <= fresh->reach; ++i) if (marks[(size_t)i]) {
        auto& closest = values[(size_t)i];
        fresh->ends.push_back({i, marks[(size_t)i], {closest, {closest.names.begin(), closest.names.end()}}});
      }
      scan = std::move(fresh);
      if (use) {
        auto updated = history ? std::make_shared<NearestScans>(*history) : std::make_shared<NearestScans>();
        if (updated->scans.size() == 8) updated->scans.erase(updated->scans.begin());
        updated->scans.push_back(scan);
        history = updated.get();
        use->storeFact(std::move(updated));
      }
    }
    for (auto& end : group) {
      int position = fuzzy_units::count(end.pattern.tail());
      auto hit = std::ranges::find(scan->ends, position, &NearestScan::End::position);
      if (hit != scan->ends.end() && hit->nearest.edits <= end.pattern.edits) end.hit = &hit->nearest;
    }
    arenaCreate<std::shared_ptr<const NearestScan>>(arena, std::move(scan));
  }
}

std::optional<bool> FirstFoundQuery::prefixAdmission(const MultiTermQuery& prefix, PlanningContext& view) const {
  auto* beginning = arm(Kind::BEGINNING);
  if (!beginning || !beginning->equals(prefix)) return std::nullopt;
  if (prepared && prepared->kind == Kind::BEGINNING) return true;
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
        Query* leaf = view.pool.make<TermInSetQuery>(field.name, values);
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
