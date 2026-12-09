// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/ReadDeclarer.h"

#include <format>
#include <mutex>
#include <ostream>
#include "luxir/query/QueryPruning.h"
#include "luxir/util/luxir_util.h"

namespace luxir {

namespace {

bool undeclaredKind(QueryKind kind) {
  switch (kind) {
    // Fuzzy and automaton rewrites look up the terms their scans find.
    case QueryKind::FUZZY:
    case QueryKind::AUTOMATON:
    case QueryKind::NUMERIC_PREDICATE:
    case QueryKind::KNN:
    case QueryKind::TERM_IN_SET:
    case QueryKind::EXISTS:
    case QueryKind::GEO_BOX:
    case QueryKind::GEO_DISTANCE:
    case QueryKind::GEO_POLYGON:
    case QueryKind::RANGE_FIELD:
    case QueryKind::PLUGIN:
    case QueryKind::TEST:
      return true;
    default:
      return false;
  }
}

std::mutex totalsMutex;
std::array<ReadVerification::Counts, (size_t)QueryKind::TEST + 1> totals;
uint64_t opaqueOwners = 0;
uint64_t unscopedLookups = 0;
uint64_t totalFailures = 0;

} // namespace

void ReadDeclarer::root(const Query& query, Query::PlanningContext& planning,
                        int32_t flags, float multiplier) {
  if (!planning.pruning) planning.pruning = std::make_shared<QueryPruning>();
  auto& membership = planning.pruning->membership(query, planning);
  auto previousPlanning = std::exchange(rootPlanning, &planning);
  auto previousQuery = std::exchange(rootQuery, &query);
  auto previousMembership = std::exchange(rootMembership, &membership);
  auto restore = scope_guard([&] {
    rootPlanning = previousPlanning;
    rootQuery = previousQuery;
    rootMembership = previousMembership;
  });
  if (!membership.mask.none() || query.mayRequirePreparation()) {
    child(query, planning, flags, multiplier);
  }
}

void ReadDeclarer::child(const Query& query, Query::PlanningContext& planning,
                         int32_t flags, float multiplier) {
  if (suppresses(query)) return;
  auto previousPlanning = rootPlanning;
  auto previousMembership = rootMembership;
  if (rootPlanning != &planning) {
    rootPlanning = &planning;
    rootMembership = nullptr;
  }
  auto restore = scope_guard([&] { rootPlanning = previousPlanning; rootMembership = previousMembership; });
  query.declareReads(*this, planning, flags, multiplier);
}

void ReadDeclarer::independentChild(const Query& query, Query::PlanningContext& planning, int32_t flags) {
  auto* previous = std::exchange(rootMembership, nullptr);
  auto restore = scope_guard([&] { rootMembership = previous; });
  child(query, planning, flags);
}

void ReadDeclarer::term(Query::PlanningContext& planning, std::string_view field,
                        std::string_view term, uint8_t products) {
  auto segments = rootPlanning == &planning && rootMembership ? rootMembership->mask.consumers() : SegmentSet();
  record(planning, field, term, products, segments);
}

void ReadDeclarer::field(Query::PlanningContext& planning, std::string_view field, uint8_t products) {
  auto segments = rootPlanning == &planning && rootMembership ? rootMembership->mask.consumers() : SegmentSet();
  record(planning, field, std::nullopt, products, segments);
}

void ReadDeclarer::record(Query::PlanningContext& planning, std::string_view field,
                          std::optional<std::string_view> term, uint8_t products, SegmentSet segments) {
  if (!planning.sharedTermFacts) return;
  auto& cache = planning.useSharedTermFacts();
#ifndef NDEBUG
  cache.assertOwner();
#endif
  if (!guardProducts || rootPlanning != &planning || !rootMembership || rootMembership->mask.proofFinal() || segments.none()
      || rootQuery->getKind() == QueryKind::TERM || QueryPruning::disableForTests || !(products & (TERM_DOCS | TERM_POSITIONS | FIELD_NORMS))) {
    if (term) cache.declareTerm(field, *term, products, segments);
    else cache.declareField(field, products, segments);
    return;
  }
  auto& fieldInfo = cache.declareField(field);
  auto* termInfo = term ? &cache.declareTerm(field, *term, TERM_STATS) : nullptr;
  auto entry = consumers.try_emplace(rootMembership, *rootQuery, planning, *rootMembership,
                                     consumers.get_allocator().resource()).first;
  addStreamUse(entry->second.products, {&fieldInfo, termInfo, {}, &rootMembership->mask, products});
}

void Query::declareReads(ReadDeclarer& reads, PlanningContext&, int32_t, float) const {
  reads.undeclared(*this);
}

thread_local ReadVerification* ReadVerification::current = nullptr;
thread_local std::optional<QueryKind> ReadVerification::suppressed;

ReadVerification::ReadVerification(bool aggregate)
    : previous(std::exchange(current, this)), aggregate(aggregate) {}

ReadVerification::~ReadVerification() {
  current = previous;
  if (!aggregate) return;
  for (auto& [key, demands] : declarations) {
    auto kind = std::get<1>(key.first)->getKind();
    for (const auto& [lookup, demand] : demands) {
      counts[(size_t)kind].unusedTerms += std::get<2>(lookup).has_value() && !demand.lookedUp;
    }
  }
  const std::lock_guard lock(totalsMutex);
  for (size_t i = 0; i < counts.size(); ++i) {
    totals[i].rootsChecked += counts[i].rootsChecked;
    totals[i].rootsExempt += counts[i].rootsExempt;
    totals[i].lookupsChecked += counts[i].lookupsChecked;
    totals[i].lookupsExempt += counts[i].lookupsExempt;
    totals[i].unusedTerms += counts[i].unusedTerms;
  }
  opaqueOwners += opaqueOwnerCount;
  unscopedLookups += lookupsUnscoped;
  totalFailures += failures;
}

bool ReadVerification::report(std::ostream& out) {
  const std::lock_guard lock(totalsMutex);
  out << "Read declaration coverage (query kind enum, checked roots, exempt roots, "
         "checked lookups, exempt lookups, unused terms)\n";
  for (size_t i = 0; i < totals.size(); ++i) {
    const auto& c = totals[i];
    if (c.rootsChecked || c.rootsExempt || c.lookupsChecked || c.lookupsExempt || c.unusedTerms) {
      out << i << ' ' << c.rootsChecked << ' ' << c.rootsExempt << ' '
          << c.lookupsChecked << ' ' << c.lookupsExempt << ' ' << c.unusedTerms << '\n';
    }
  }
  out << "Unscoped lookups: " << unscopedLookups << '\n';
  out << "Undeclared op owners: " << opaqueOwners << ", mismatches: " << totalFailures << '\n';
  return totalFailures == 0;
}

void ReadVerification::root(const Query& query, Query::PlanningContext& planning,
                            int32_t flags, float multiplier) {
  auto [it, inserted] = declarations.try_emplace(RootKey{mode(query, planning, flags, multiplier), activeOwner});
  if (!inserted) return;
  auto previousRecording = std::exchange(recording, &it->second);
  auto restore = scope_guard([&] { recording = previousRecording; });
  ReadDeclarer::root(query, planning, flags, multiplier);
}

const ReadVerification::Demands& ReadVerification::demands(
    const Query& query, const Query::PlanningContext& planning, int32_t flags, float multiplier) const {
  auto root = mode(query, planning, flags, multiplier);
  if (!activeOwner) {
    auto it = declarations.upper_bound({root, nextOwner});
    if (it != declarations.begin() && (--it)->first.first == root) return it->second;
  }
  return declarations.at({root, activeOwner});
}

void ReadVerification::record(Query::PlanningContext& planning, std::string_view field,
                              std::optional<std::string_view> term, uint8_t products, SegmentSet segments) {
  if (!recording) return;
  if (term) recording->try_emplace({&planning, field, std::nullopt});
  (*recording)[{&planning, field, term}].add(planning.pool, products, segments);
}

void ReadVerification::undeclared(const Query& query) {
  ReadDeclarer::undeclared(query);
  if (!undeclaredKind(query.getKind())) {
    fail(std::format("unexpected undeclared query kind {}", (int)query.getKind()));
  }
}

ReadVerification::RootScope::RootScope(const Query& query, const Query::PlanningContext& planning,
                                        int32_t flags, float multiplier, bool empty)
    : verification(active()) {
  if (verification == nullptr) return;
  auto kind = query.getKind();
  if (verification->opaqueOwner || (!empty && undeclaredKind(kind))) {
    verification->counts[(size_t)kind].rootsExempt++;
  } else {
    verification->counts[(size_t)kind].rootsChecked++;
  }
  if (verification->opaqueOwner) {
    previousReading = std::exchange(verification->reading, nullptr);
    previousExempt = std::exchange(verification->exempt, std::nullopt);
    return;
  }
  auto found = verification->declarations.find({mode(query, planning, flags, multiplier), verification->activeOwner});
  if (found == verification->declarations.end()) {
    verification->fail(std::format("undeclared root mode {} flags {} in op {}", (int)kind, flags, planning.opName));
  }
  previousReading = std::exchange(verification->reading, &found->second);
  previousExempt = std::exchange(verification->exempt, std::nullopt);
}

ReadVerification::RootScope::~RootScope() {
  if (verification != nullptr) {
    verification->reading = previousReading;
    verification->exempt = previousExempt;
  }
}

Query::Weight* ReadVerification::buildChild(Query& query, Query::Context& context,
                                       int32_t flags, float multiplier) {
  if (reading == nullptr && !opaqueOwner) {
    fail(std::format("weight without a root scope in op {}, query kind {}",
                     context.planningContext().opName, (int)query.getKind()));
  }
  auto oldExempt = exempt;
  auto oldBuilding = std::exchange(building, query.getKind());
  if (!exempt && undeclaredKind(building)) exempt = building;
  auto restore = scope_guard([&] {
    exempt = oldExempt;
    building = oldBuilding;
  });
  return query.createWeight(context, flags, multiplier);
}

void ReadVerification::check(const Query::PlanningContext& planning, std::string_view field,
                             std::optional<std::string_view> term, uint8_t products, SegmentSet segments) {
  if (opaqueOwner || (reading != nullptr && exempt)) {
    counts[(size_t)exempt.value_or(building)].lookupsExempt++;
    return;
  }
  if (reading == nullptr) {
    lookupsUnscoped++;
    return;
  }
  auto found = reading->find({&planning, field, term});
  if (found == reading->end()) {
    fail(std::format("undeclared lookup in op {}, query kind {}, field {}, term {}",
                     planning.opName, (int)building, field, term.value_or("<field>")));
  }
  if (!found->second.covers(products, segments)) {
    fail(std::format("undeclared products or segments in op {}, query kind {}, field {}, term {}",
                     planning.opName, (int)building, field, term.value_or("<field>")));
  }
  found->second.lookedUp = true;
  counts[(size_t)building].lookupsChecked++;
}

void ReadVerification::fail(std::string message) {
  failures++;
  throw std::logic_error(std::move(message));
}

Query::Weight* Query::buildCheckedWeight(Context& context, int32_t flags, float multiplier) {
  if (auto* verification = ReadVerification::active()) {
    return verification->buildChild(*this, context, flags, multiplier);
  }
  return createWeight(context, flags, multiplier);
}

void Query::Context::checkRead(std::string_view field, std::optional<std::string_view> term, uint8_t products) {
  if (auto* verification = ReadVerification::active()) verification->check(planning, field, term, products, consumerSegments);
}

} // namespace luxir
