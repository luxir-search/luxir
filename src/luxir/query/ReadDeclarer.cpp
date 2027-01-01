// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/ReadDeclarer.h"
#include "luxir/schema/GeneratedFieldName.h"

#include <format>
#include <mutex>
#include <ostream>
#include "luxir/query/QueryPruning.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/util/luxir_util.h"

namespace luxir {

namespace {

bool undeclaredKind(QueryKind kind) {
  switch (kind) {
    // Fuzzy rewrites and typed words look up the terms their scans find.
    case QueryKind::FUZZY:
    case QueryKind::TYPO:
    case QueryKind::FIRST_FOUND:
    case QueryKind::KNN:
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

std::string formatPath(std::span<const Query::ReadEdge> path) {
  std::string result = "root";
  for (auto edge : path) {
    using Role = Query::ReadEdge::Role;
    switch (edge.role) {
      case Role::FORWARD: result += "/forward"; break;
      case Role::OPTIONAL: result += "/optional"; break;
      case Role::MANDATORY: result += "/mandatory"; break;
      case Role::RAW_MANDATORY: result += "/raw-mandatory"; break;
      case Role::FILTER: result += "/filter"; break;
      case Role::PROHIBITED: result += "/prohibited"; break;
      default: result += std::format("/edge-{}", (int)edge.role); break;
    }
    result += std::format("[{}]", edge.slot);
  }
  return result;
}

} // namespace

void ReadDeclarer::root(const Query& query, Query::PlanningContext& planning,
                        int32_t flags, float multiplier) {
  if (!planning.pruning) planning.pruning = std::make_shared<QueryPruning>();
  auto& membership = planning.pruning->membership(query, planning, QueryPruning::rootProof(query, planning));
  auto previousScope = std::exchange(consumerScope, {&planning, &membership});
  auto previousPath = std::exchange(declarationPath, {});
  if ((guardProducts || (trackEdges && planning.topReader.hasCachedBaseImages() && !QueryPruning::disableForTests))
      && query.getKind() != QueryKind::TERM) {
    consumerScope.occurrence = &consumers.emplace_back(query, planning, membership, nullptr,
                                        consumers.get_allocator().resource());
    consumerScope.occurrence->scored = flags & Query::NEED_SCORES;
  }
  auto restore = scope_guard([&] {
    consumerScope = previousScope;
    declarationPath = std::move(previousPath);
  });
  if ((!membership.mask.none() || query.mayRequirePreparation()) && !suppresses(query)) {
    query.declareReads(*this, planning, flags, multiplier);
  }
}

void ReadDeclarer::child(const Query& query, Query::PlanningContext& planning,
                         int32_t flags, float multiplier, Query::ReadEdge edge) {
  if (trackEdges) declarationPath.push_back(edge);
  auto restorePath = scope_guard([&] { if (trackEdges) declarationPath.pop_back(); });
  if (suppresses(query)) return;
  auto previousScope = consumerScope;
  auto& occurrence = consumerScope.occurrence;
  if (consumerScope.planning != &planning) {
    consumerScope = {&planning};
  } else if (occurrence && !edge.inheritsProof() && query.getKind() != QueryKind::TERM) {
    auto& intrinsic = planning.pruning->membership(query, planning);
    occurrence = &consumers.emplace_back(query, planning, intrinsic, occurrence,
                                        consumers.get_allocator().resource());
    occurrence->scored = flags & Query::NEED_SCORES;
  }
  auto restore = scope_guard([&] { consumerScope = previousScope; });
  query.declareReads(*this, planning, flags, multiplier);
}

void ReadDeclarer::independentRoot(const Query& query, Query::PlanningContext& planning, int32_t flags,
                                   Query::ReadEdge edge) {
  if (trackEdges) declarationPath.push_back(edge);
  auto restorePath = scope_guard([&] { if (trackEdges) declarationPath.pop_back(); });
  root(query, planning, flags);
}

void ReadDeclarer::independentChild(const Query& query, Query::PlanningContext& planning, int32_t flags,
                                    Query::ReadEdge edge) {
  auto previous = std::exchange(consumerScope, {consumerScope.planning});
  auto restore = scope_guard([&] { consumerScope = previous; });
  child(query, planning, flags, 1.0f, edge);
}

void ReadDeclarer::conditionalChild(const Query& query, Query::PlanningContext& planning, int32_t flags,
                                     float multiplier, Query::ReadEdge edge) {
  if (trackEdges) child(query, planning, flags, multiplier, edge);
}

void ReadDeclarer::term(Query::PlanningContext& planning, std::string_view field,
                        std::string_view term, uint8_t products) {
  auto segments = consumerScope.planning == &planning && consumerScope.membership
      ? consumerScope.membership->mask.consumers() : SegmentSet();
  record(planning, field, term, products, segments);
}

void ReadDeclarer::positional(Query::PlanningContext& planning, std::string_view field,
                               std::span<const std::string_view> words, std::span<const int32_t> positions,
                               uint8_t products, uint8_t pairProducts) {
  if (!trackEdges) {
    for (auto word : words) term(planning, field, word, TERM_STATS);
    return;
  }
  auto segments = consumerScope.planning == &planning && consumerScope.membership
      ? consumerScope.membership->mask.consumers() : SegmentSet();
  for (auto word : words) record(planning, field, word, products & ~FIELD_NORMS, segments);
  if (products & FIELD_NORMS)
    record(planning, field, std::nullopt, FIELD_NORMS, segments);
  if (!pairProducts) return;
  using Grams = field_parts::CommonGrams;
  auto name = commonGramName(field);
  for (size_t i = 1; i < words.size(); ++i) {
    if ((int64_t)positions[i] - positions[i - 1] != 1 || !Grams::eligible(words[i - 1])
        || !Grams::eligible(words[i])) continue;
    char bytes[PackedTerm::MAX_BYTES];
    auto key = (std::string_view)Grams::key(bytes, words[i - 1], words[i]);
    record(planning, name, key, pairProducts, segments);
  }
}

void ReadDeclarer::field(Query::PlanningContext& planning, std::string_view field, uint8_t products,
                         SegmentSet within) {
  auto segments = consumerScope.planning == &planning && consumerScope.membership
      ? consumerScope.membership->mask.consumers() : SegmentSet();
  if (within.none()) return;
  if (!within.all()) segments = segments.intersect(planning.pool, within);
  record(planning, field, std::nullopt, products, segments);
}

void ReadDeclarer::dictionary(Query::PlanningContext& planning, std::string_view field, TermInterval interval,
                              bool readerWide, const AutomatonQuery* automaton) {
  auto segments = !readerWide && consumerScope.planning == &planning && consumerScope.membership
      ? consumerScope.membership->mask.consumers() : SegmentSet();
  record(planning, field, std::nullopt, !automaton && interval.whole() ? TERM_DICTIONARY : 0, segments, interval, automaton);
}

void ReadDeclarer::wantedDictionary(Query::PlanningContext& planning, std::string_view field,
                                    TermInterval interval, const AutomatonQuery* automaton) {
  // A projected batch defers storage failures to the on-demand bind. Even
  // successful optional reads could crowd out that bind under a ceiling.
  auto* scope = currentReadScope();
  if (!scope || ReadScopeAccess(*scope).pinCeiling() != UINT64_MAX || planning.memoryTracker.ceiling()) return;
  if (automaton || !interval.whole()) dictionary(planning, field, interval, true, automaton);
}

void ReadDeclarer::record(Query::PlanningContext& planning, std::string_view field,
                          std::optional<std::string_view> term, uint8_t products, SegmentSet segments,
                          TermInterval interval, const AutomatonQuery* automaton) {
  if (!planning.sharedTermFacts) return;
  auto& cache = planning.useSharedTermFacts();
#ifndef NDEBUG
  cache.assertOwner();
#endif
  if (automaton || !interval.whole()) {
    auto& info = cache.declareField(field);
    if (!segments.none()) scans.push_back({&info, {cache.retainDictionaryInterval(interval), segments, automaton}});
    return;
  }
  auto* occurrence = consumerScope.occurrence;
  if (!occurrence || segments.none() || QueryPruning::disableForTests ||
      !(products & (TERM_DOCS | TERM_POSITIONS | FIELD_NORMS | FIELD_PARTS))) {
    if (term) cache.declareTerm(field, *term, products, segments);
    else cache.declareField(field, products, segments);
    return;
  }
  auto& fieldInfo = cache.declareField(field);
  auto* termInfo = term ? &cache.declareTerm(field, *term, TERM_STATS) : nullptr;
  // Field parts keep the segments they were declared for; the guard narrows them further.
  addStreamUse(occurrence->products, {&fieldInfo, termInfo, {}, &occurrence->use, products,
                                      (products & FIELD_PARTS) ? segments : SegmentSet()});
}

void Query::declareReads(ReadDeclarer& reads, PlanningContext&, int32_t, float) const {
  reads.undeclared(*this);
}

thread_local ReadVerification* ReadVerification::current = nullptr;
thread_local std::optional<QueryKind> ReadVerification::suppressed;
thread_local std::optional<size_t> ReadVerification::suppressedIndex;

ReadVerification::ReadVerification(bool aggregate)
    : ReadDeclarer(nullptr, true), previous(std::exchange(current, this)), aggregate(aggregate) {}

bool ReadVerification::suppresses(const Query& query) const {
  if (suppressed != query.getKind()) return false;
  if (!suppressedIndex) return true;
  if (*suppressedIndex != 0) {
    --*suppressedIndex;
    return false;
  }
  suppressForTests(std::nullopt);
  return true;
}

ReadVerification::~ReadVerification() {
  current = previous;
  if (!aggregate) return;
  for (auto& [key, declaration] : declarations) {
    auto kind = std::get<1>(std::get<0>(key))->getKind();
    for (const auto& [path, occurrence] : declaration.occurrences) {
      for (const auto& [lookup, demand] : occurrence.demands) {
        counts[(size_t)kind].unusedTerms += lookup.term.has_value() && !demand.lookedUp;
      }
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
  auto [it, inserted] = declarations.try_emplace(RootKey{mode(query, planning, flags, multiplier), activeOwner,
                                                         declarationPath, recording});
  if (!inserted) return;
  auto previousRecording = std::exchange(recording, &it->second);
  auto restore = scope_guard([&] { recording = previousRecording; });
  ReadDeclarer::root(query, planning, flags, multiplier);
}

const ReadVerification::Demands& ReadVerification::demands(
    const Query& query, const Query::PlanningContext& planning, int32_t flags, float multiplier) const {
  auto root = mode(query, planning, flags, multiplier);
  if (!activeOwner) {
    auto it = declarations.lower_bound({root, nextOwner + 1, {}, nullptr});
    if (it != declarations.begin() && std::get<0>((--it)->first) == root) return it->second.summary;
  }
  auto it = declarations.lower_bound({root, activeOwner, {}, nullptr});
  if (it == declarations.end() || std::get<0>(it->first) != root || std::get<1>(it->first) != activeOwner) {
    throw std::out_of_range("missing read declaration");
  }
  return it->second.summary;
}

void ReadVerification::record(Query::PlanningContext& planning, std::string_view field,
                              std::optional<std::string_view> term, uint8_t products, SegmentSet segments,
                              TermInterval interval, const AutomatonQuery* automaton) {
  if (!recording) return;
  if (isGeneratedField(field) && term) {
    if (suppressPairs) return;
    field = *pairKeys.emplace(field).first;
    term = *pairKeys.emplace(*term).first;
  }
  if (!interval.whole()) interval = interval.copy(planning.pool);
  auto recordInto = [&](Demands& demands) {
    if (term) demands.try_emplace({&planning, field, std::nullopt});
    auto& demand = demands[{&planning, field, term}];
    demand.add(planning.pool, products, segments);
    if (automaton || !interval.whole()) demand.scans.push_back({interval, segments, automaton});
  };
  recordInto(recording->summary);
  auto& occurrence = recording->occurrences.try_emplace(declarationPath, consumerScope).first->second;
  auto& entries = occurrence.demands;
  recordInto(entries);
  auto& binding = entries.at({&planning, field, term}).binding;
  binding.proof = consumerScope.occurrence ? &consumerScope.occurrence->use : nullptr;
  binding.segments = planning.topReader.segments().size();
  binding.path = formatPath(declarationPath);
  binding.widenPositions = widenPositions && !declarationPath.empty() &&
      declarationPath.front() == Query::ReadEdge(Query::ReadEdge::Role::OPTIONAL, 0);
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
    previousPath = std::exchange(verification->readingPath, {});
    return;
  }
  auto found = verification->declarations.find({mode(query, planning, flags, multiplier), verification->activeOwner,
                                                verification->readingPath, verification->reading});
  if (found == verification->declarations.end()) {
    verification->fail(std::format("undeclared root mode {} flags {} in op {}", (int)kind, flags, planning.opName));
  }
  previousReading = std::exchange(verification->reading, &found->second);
  previousExempt = std::exchange(verification->exempt, std::nullopt);
  previousPath = std::exchange(verification->readingPath, {});
}

ReadVerification::RootScope::~RootScope() {
  if (verification != nullptr) {
    verification->reading = previousReading;
    verification->exempt = previousExempt;
    verification->readingPath = std::move(previousPath);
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

void ReadVerification::declareGeneratedChild(const Query& query, Query::PlanningContext& planning, int32_t flags,
                                              float multiplier, Query::ReadEdge edge) {
  if (!reading || exempt) return;
  auto enclosing = reading->occurrences.find(readingPath);
  auto previousScope = std::exchange(consumerScope,
      enclosing == reading->occurrences.end() ? ConsumerScope{} : enclosing->second.scope);
  auto* previous = std::exchange(recording, reading);
  auto path = std::exchange(declarationPath, readingPath);
  auto restore = scope_guard([&] {
    consumerScope = previousScope;
    recording = previous;
    declarationPath = std::move(path);
  });
  child(query, planning, flags, multiplier, edge);
}

const VerifiedRead* ReadVerification::check(const Query::PlanningContext& planning, std::string_view field,
                                          std::optional<std::string_view> term, uint8_t products, SegmentSet segments,
                                          TermInterval interval, const AutomatonQuery* automaton) {
  if (opaqueOwner || (reading != nullptr && exempt)) {
    counts[(size_t)exempt.value_or(building)].lookupsExempt++;
    return nullptr;
  }
  if (reading == nullptr) {
    lookupsUnscoped++;
    return nullptr;
  }
  auto key = Lookup{&planning, field, term};
  auto occurrence = reading->occurrences.find(readingPath);
  auto found = occurrence == reading->occurrences.end() ? Demands::iterator() : occurrence->second.demands.find(key);
  if (occurrence == reading->occurrences.end() || found == occurrence->second.demands.end()) {
    fail(std::format("undeclared lookup in op {}, query kind {}, field {}, term {}, path {}",
                     planning.opName, (int)building, field, term.value_or("<field>"), formatPath(readingPath)));
  }
  if (!found->second.covers(products, segments)) {
    fail(std::format("undeclared products or segments in op {}, query kind {}, field {}, term {}",
                     planning.opName, (int)building, field, term.value_or("<field>")));
  }
  if ((automaton || !interval.whole()) && !found->second.covers(TERM_DICTIONARY, segments)) {
    auto covered = found->second.dictionary;
    for (const auto& scan : found->second.scans) {
      if (scan.interval == interval && scan.automaton == automaton) covered = covered.unite(planning.pool, scan.segments);
    }
    if (!covered.covers(segments)) {
      fail(std::format("undeclared dictionary bounds or segments in op {}, query kind {}, field {}, path {}",
                       planning.opName, (int)building, field, formatPath(readingPath)));
    }
  }
  found->second.lookedUp = true;
  reading->summary.at(key).lookedUp = true;
  counts[(size_t)building].lookupsChecked++;
  return &found->second.binding;
}

#ifndef NDEBUG
void VerifiedRead::checkProducts(uint8_t products, SegmentSet actual) const {
  if (!proof || !(products & (TERM_DOCS | TERM_POSITIONS | FIELD_NORMS))) return;
  // Negative fixtures change the submitted positions set at this boundary.
  auto positions = widenPositions ? SegmentSet() : actual;
  for (size_t ord = 0; ord < segments; ++ord) {
    if (proof->test(ord)) continue;
    auto fail = [&](std::string_view product) {
      ReadVerification::active()->fail(std::format(
          "undeclared product use in segment {}, path {}, product {}", ord, path, product));
    };
    if ((products & TERM_DOCS) && actual.test(ord)) fail("docs");
    if ((products & TERM_POSITIONS) && positions.test(ord)) fail("positions");
    if ((products & FIELD_NORMS) && actual.test(ord)) fail("norms");
  }
}

#endif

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

const VerifiedRead* Query::Context::checkRead(std::string_view field, std::optional<std::string_view> term,
                                              uint8_t products, TermInterval interval,
                                              std::optional<SegmentSet> segments, const AutomatonQuery* automaton) {
  if (auto* verification = ReadVerification::active())
    return verification->check(planning, field, term, products, segments.value_or(consumerSegments), interval, automaton);
  return nullptr;
}

Query::Weight* Query::Context::buildCheckedChildWeight(const Query& owner, Query& child, int32_t flags,
                                                       float multiplier, ReadEdge edge) {
  ReadVerification::EdgeScope verify(edge);
  if (deferredOwner != &owner) return child.buildWeight(*this, flags, multiplier);
  if (edge.role == ReadEdge::Role::FORWARD) return buildCachedForward(child, flags, multiplier);
  return buildCachedChild(child, flags, multiplier, edge.inheritsProof());
}

Query::Weight* Query::Context::buildCheckedRootWeight(Query& query, int32_t flags, ReadEdge edge) {
  ReadVerification::EdgeScope verify(edge);
  return createRootWeight(query, flags);
}

} // namespace luxir
