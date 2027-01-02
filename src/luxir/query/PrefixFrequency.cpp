// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "PrefixFrequency.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/thread.h"

namespace luxir {
namespace {

void add(int64_t& total, int64_t value) {
  if (__builtin_add_overflow(total, value, &total)) {
    throw std::overflow_error("prefix dictionary statistic exceeds int64");
  }
}

enum class Scan { FREQUENCY, ALL, FIRST };

TermFreqStats scan(IndexReader::Segment& segment, const DecodedFieldRecord& field,
                   const TermsEnum::DictionaryView* view, MultiTermQuery& query, MultiTermBudget& budget, Scan purpose,
                   std::vector<PrefixUseStats::HeavyTerm>* heavy = nullptr,
                   std::optional<std::function_ref<void(std::string_view)>> visit = {}) {
  MemPool pool;
  TermsEnum dictionary(pool, segment.postingsReader(), field, view);
  auto& terms = *query.createFilteredEnum(pool, dictionary);
  const auto& limits = budget.getLimits();
  terms.setAllowance(budget.scanAllowance());
  bool frequency = purpose == Scan::FREQUENCY;
  bool limitPostings = limits.maxPostings > 0;
  TermFreqStats total;
  int64_t pending = 0;
  auto charge = [&] {
    if (!budget.chargePostings(std::exchange(pending, 0))) budget.throwPostings(query.describe());
  };
  if (frequency) skipCount(SkipStats::multitermExpansions);
  int32_t cutoff = field.docsWithField / 50;
  ReadRequestPoll poll;
  while (terms.next()) {
    if (purpose == Scan::FIRST) return {.terms = 1};
    if (!frequency) poll();
    auto run = frequency ? dictionary.readDocFreqs(terms.acceptedRun()) : TermFreqStats{.terms = 1};
    if (run.terms > budget.maxExpansions() - total.terms) budget.throwTooManyExpansions(query.describe());
    if (limitPostings && !frequency) run.sum = dictionary.docFreq();
    total.terms += run.terms;
    total.sum += run.sum;  // Both the number of lists and each df fit in int32.
    total.largest = std::max(total.largest, run.largest);
    if (heavy && run.largest > cutoff) {
      dictionary.forEachHeavyInRun(run.terms, cutoff, [&](int64_t ordinal, int32_t df) { heavy->push_back({ordinal, df}); });
    }
    pending += run.sum;
    if (limitPostings && pending >= MultiTermBudget::POSTINGS_SLICE) charge();
    if (visit) (*visit)(terms.termView());
    if (frequency && (total.terms & 1023) < run.terms) pollReadRequest();
  }
  if (terms.stoppedAtVisitLimit()) budget.throwTermsExamined(query.describe());
  if (frequency || (purpose == Scan::ALL && limitPostings)) charge();
  return total;
}

// A term above the reader's floor must exceed at least one leaf's floor.
int64_t largestPrefixTerm(Query::Context& context, MultiTermQuery& query, CachedFieldInfo& field,
                          PrefixUseStats& stats, int64_t largest) {
  auto dictionaries = query.bindDictionaryScan(context, field);
  struct Candidate {
    int64_t count = 0;
    int64_t knownUpper = 0;
    std::vector<size_t> known;
  };
  std::map<std::string, Candidate, std::less<>> candidates;
  auto segments = context.topReader.segments();
  MemPool cursors;
  std::vector<TermsEnum*> terms(segments.size());
  auto cursor = [&](size_t ord) -> TermsEnum& {
    if (!terms[ord]) {
      terms[ord] = cursors.make<TermsEnum>(cursors, segments[ord].postingsReader(),
          *field.segInfos.at((int32_t)ord), dictionaries.at(ord));
    }
    return *terms[ord];
  };

  std::vector<int32_t> missingMax(segments.size());
  int64_t totalMissingMax = 0;
  for (size_t ord = 0; ord < segments.size(); ++ord) {
    auto& leaf = stats.segments[ord];
    int32_t floor = leaf.docsWithField / 50;
    missingMax[ord] = std::min(leaf.terms.largest, floor);
    totalMissingMax += missingMax[ord];
    if (leaf.terms.largest <= floor) continue;
    pollReadRequest();
    if (leaf.heavy.empty()) {
      // The segment aggregate survived from another reader generation or request.
      MultiTermBudget replay;
      scan(segments[ord], *field.segInfos.at((int32_t)ord), dictionaries.at(ord),
           query, replay, Scan::FREQUENCY, &leaf.heavy);
    }
    auto& dictionary = cursor(ord);
    for (const auto& term : leaf.heavy) {
      dictionary.seekOrd(term.ordinal);
      auto name = (std::string_view)dictionary.term();
      auto found = candidates.lower_bound(name);
      if (found == candidates.end() || found->first != name) {
        found = candidates.emplace_hint(found, name, Candidate{});
      }
      auto& candidate = found->second;
      candidate.count += term.df;
      candidate.knownUpper += missingMax[ord];
      candidate.known.push_back(ord);
    }
  }
  for (const auto& [term, candidate] : candidates) {
    pollReadRequest();
    auto count = candidate.count;
    auto remaining = totalMissingMax - candidate.knownUpper;
    size_t known = 0;
    for (size_t ord = 0; ord < segments.size() && count + remaining > largest; ++ord) {
      if (known < candidate.known.size() && candidate.known[known] == ord) {
        ++known;
      } else if (missingMax[ord] > 0) {
        remaining -= missingMax[ord];
        auto& dictionary = cursor(ord);
        if (dictionary.seek(term)) count += dictionary.docFreq();
      }
    }
    largest = std::max(largest, count);
  }
  return largest;
}

double estimateUnion(int64_t sum, int64_t largest, int64_t docsWithField) {
  double exponent = -(double)(sum - largest) / (double)docsWithField;
  // Keep the multiplication rounded in binary64 before subtracting.
  volatile double adjustment = (double)(docsWithField - largest) * std::expm1(exponent);
  return std::round((double)largest - adjustment);
}

} // namespace

int64_t PrefixFieldStats::estimate() const {
  if (lower == upper) return lower;
  double rounded = estimateUnion(sum, largest, docsWithField);
  if (rounded <= (double)lower) return lower;
  if (rounded >= (double)upper) return upper;
  return (int64_t)rounded;
}

static bool findTerm(MultiTermQuery& query, Query::Context& context, Scan purpose,
                     std::optional<std::function_ref<void(std::string_view)>> visit = {}) {
  assert(!context.hasCatalogRestriction());
  auto* field = context.getCachedFieldInfo(query.getField());
  if (!field) return false;
  auto dictionaries = query.bindDictionaryScan(context, *field);
  auto& budget = context.multiTermBudget();
  bool found = false;
  for (auto& segment : context.topReader.segments()) {
    pollReadRequest();
    const auto* record = field->segInfos.at(segment);
    if (!record || !record->terms()) continue;
    found |= scan(segment, *record, dictionaries.at(segment.ord), query, budget, purpose, nullptr, visit).terms != 0;
    if (found && purpose == Scan::FIRST) break;
  }
  return found;
}

bool MultiTermQuery::findsAnyTerm(Context& context, std::optional<std::function_ref<void(std::string_view)>> visit) {
  auto purpose = !visit && !context.multiTermBudget().getLimits().limited() ? Scan::FIRST : Scan::ALL;
  return findTerm(*this, context, purpose, visit);
}

std::optional<bool> MultiTermQuery::termWitness(Context& context) {
  try {
    return findTerm(*this, context, Scan::FIRST);
  } catch (const ResourceExhaustedError& error) {
    if (!MultiTermBudget::isLimit(error)) throw;
    return std::nullopt;
  }
}

PrefixFrequency MultiTermQuery::declareFrequency(Context& context) {
  if (getMaxExpansions() != 0) throw std::logic_error("frequency requires an uncapped prefix");
  auto& planning = context.planningContext();
  assert(planning.inTermPlanningPhase());
  const auto& key = planning.filterKey(*this);
  assert(key);
  return {*this, context, *key};
}

void PrefixFrequency::assertPlanning() const {
#ifndef NDEBUG
  assert(context.planningContext().inTermPlanningPhase());
  assert(context.filterUses->owningThread == std::this_thread::get_id());
#endif
}

bool PrefixFrequency::collect(std::span<const PrefixFrequency> fields, FanoutScope* tasks) {
  if (fields.empty()) return true;
  auto& context = fields.front().context;
  auto& budget = context.multiTermBudget();
  bool limited = budget.getLimits().limited();
  auto segments = context.topReader.segments();

  struct Pending {
    const PrefixFrequency& handle;
    FilterCache::Use* use;
    std::unique_ptr<PrefixUseStats> stats;
  };
  struct Job {
    MultiTermQuery& query;
    const DecodedFieldRecord& info;
    PrefixUseStats::Segment& out;
    size_t ord;
    const TermsEnum::DictionaryView* dictionary = nullptr;
    bool done = false;
    bool rejected = false;
  };
  std::vector<Pending> pending;
  std::vector<Job> jobs;
  for (auto& field : fields) {
    field.assertPlanning();
    assert(!field.context.hasCatalogRestriction());
    pollReadRequest();
    assert(&field.context.topReader == &context.topReader && &field.context.multiTermBudget() == &budget);
    auto& uses = *field.context.filterUses;
    assert(&uses == context.filterUses.get());
    auto* use = uses.find(field.key);
    if ((use && use->prefixStats) || std::ranges::any_of(pending, [&](const Pending& item) {
          return item.handle.key == field.key;
        })) continue;

    if (!limited) use = uses.get(field.key, FilterKeyScope::SEGMENT_STABLE, FilterCache::AdmissionLane::EXPANSION);
    auto& staged = *pending.emplace_back(field, use, std::make_unique<PrefixUseStats>(segments.size())).stats;
    auto* info = field.context.getCachedFieldInfo(field.query.getField());
    if (info == nullptr) continue;
    size_t first = jobs.size();
    for (size_t ord = 0; ord < segments.size(); ++ord) {
      auto* leaf = info->segInfos.at((int32_t)ord);
      if (leaf == nullptr) continue;
      auto& out = staged.segments[ord];
      out.docsWithField = leaf->docsWithField;
      out.disjoint = leaf->hasDisjointTermPostings();
      auto cached = limited ? std::nullopt : use->loadPrefixTerms(ord);
      if (cached) out.terms = *cached;
      else if (leaf->terms() != nullptr) jobs.push_back({field.query, *leaf, out, ord});
    }
    if (jobs.size() != first) {
      if (field.wholeDictionary) field.context.bindDictionaries(*info);
      else {
        auto dictionaries = field.query.bindDictionaryScan(field.context, *info);
        for (auto& job : std::span(jobs).subspan(first)) job.dictionary = dictionaries.at(job.ord);
      }
    }
  }

  auto run = [&](size_t i) {
    auto& job = jobs[i];
    pollReadRequest();
    try {
      auto* heavy = job.query.getKind() == QueryKind::PREFIX && segments.size() > 1 && !job.out.disjoint
          ? &job.out.heavy : nullptr;
      job.out.terms = scan(segments[job.ord], job.info, job.dictionary, job.query, budget, Scan::FREQUENCY, heavy);
    } catch (const ResourceExhaustedError& error) {
      if (!MultiTermBudget::isLimit(error)) throw;
      job.rejected = true;
    }
    job.done = true;
  };
  if (tasks && jobs.size() > 1) {
    auto scope = tasks->child();
    task_group_fanout(&scope, jobs.size(), FanoutKind::EXHAUSTIVE,
        [&](size_t i) { return FanoutSize{(uint64_t)jobs[i].info.termBlockCount()}; },
        [&](size_t i) { return [&, i] { run(i); }; });
    scope.join();
  } else {
    for (size_t i = 0; i < jobs.size(); ++i) run(i);
  }
  pollReadRequest();
  if (std::ranges::any_of(jobs, [](const Job& job) { return !job.done; })) {
    RequestControl fallback;
    (currentReadFrame.caller ? *currentReadFrame.caller : fallback).taskCancelled();
  }
  if (std::ranges::any_of(jobs, [](const Job& job) { return job.rejected; })) return false;

  for (auto& item : pending) {
    auto& total = item.stats->field;
    for (const auto& leaf : item.stats->segments) {
      add(total.sum, leaf.terms.sum);
      add(total.largest, leaf.terms.largest);
      add(total.terms, leaf.terms.terms);
      add(total.docsWithField, leaf.docsWithField);
      add(total.lower, leaf.lower());
      add(total.upper, leaf.upper());
    }
  }
  for (auto& item : pending) {
    auto* use = item.use;
    if (limited) {
      use = context.filterUses->get(
          item.handle.key, FilterKeyScope::SEGMENT_STABLE, FilterCache::AdmissionLane::EXPANSION);
    }
    use->prefixStats = std::move(item.stats);
    for (size_t ord = 0; ord < segments.size(); ++ord) {
      use->storePrefixTerms(ord, use->prefixStats->segments[ord].terms);
    }
  }
  return true;
}

FilterCache::Use& PrefixFrequency::admittedUse() const {
  auto* use = context.filterUses->find(key);
  if (!use || !use->prefixStats) throw std::logic_error("prefix frequency requires admission");
  return *use;
}

const PrefixFieldStats& PrefixFrequency::statistics() const {
  return admittedUse().prefixStats->field;
}

int64_t PrefixFrequency::estimate() const {
  assertPlanning();
  auto& use = admittedUse();
  auto& owned = *use.prefixStats;
  const auto& stats = owned.field;
  if (owned.estimate >= 0) return owned.estimate;
  if (stats.sum == 0 || query.getKind() != QueryKind::PREFIX) return stats.estimate();
  if (std::ranges::all_of(owned.segments, [](const auto& leaf) {
        return leaf.docsWithField == 0 || leaf.disjoint;
      })) return stats.sum;
  int64_t largest = (stats.docsWithField - 1) / 50 + 1;
  auto price = [&](int64_t df) {
    return (int64_t)estimateUnion(stats.sum, std::min(stats.sum, df), stats.docsWithField);
  };
  // The sum of leaf maxima bounds the largest reader frequency.
  if (stats.largest <= largest) return owned.estimate = price(largest);
  if (owned.segments.size() == 1) return owned.estimate = price(stats.largest);
  if (auto frequent = context.topReader.findFrequentWords(query.getField())) {
    const auto prefix = static_cast<const PrefixQuery&>(query).getPrefix();
    auto term = std::ranges::lower_bound(frequent->words, prefix, {}, &IndexReader::FrequentWords::Word::term);
    for (; term != frequent->words.end() && term->term.starts_with(prefix); ++term) {
      largest = std::max(largest, term->df);
    }
  } else {
    if (auto* known = static_cast<const FrequencyEstimate*>(use.loadFact())) return owned.estimate = known->docFreq;
    auto& field = *context.getCachedFieldInfo(query.getField());
    largest = largestPrefixTerm(context, query, field, owned, largest);
    owned.estimate = price(largest);
    if (use.takesFact()) use.storeFact(std::make_shared<FrequencyEstimate>(owned.estimate));
    return owned.estimate;
  }
  return owned.estimate = price(largest);
}

std::span<const PrefixUseStats::Segment> PrefixFrequency::segments() const {
  return admittedUse().prefixStats->segments;
}

int64_t PrefixFrequency::rawDocuments() const {
  assertPlanning();
  auto& use = admittedUse();
  auto& stats = *use.prefixStats;
  if (stats.field.lower == stats.field.upper) return stats.field.lower;
  MultiTermQuery::Weight* weight = nullptr;
  int64_t documents = 0;
  for (auto& segment : context.topReader.segments()) {
    auto ord = (size_t)segment.ord;
    const auto& leaf = stats.segments[ord];
    if (leaf.lower() == leaf.upper()) {
      documents += leaf.lower();
    } else if (auto known = use.cardinality(ord)) {
      documents += *known;
    } else {
      if (!weight) weight = static_cast<MultiTermQuery::Weight*>(createWeight(0));
      MemPool scratch;
      auto release = scope_guard([&] { weight->releaseSegmentState(segment); });
      auto* supplier = weight->scorerSupplier(scratch, segment, Query::SupplierExecutionMode::RAW_MEMBERSHIP);
      if (!supplier) continue;
      auto plan = supplier->makePlanContext(Query::Demand::fromLeadCost(segment.maxDoc()));
      if (supplier->resolve(scratch, plan)->build(scratch)) documents += weight->countGathered(segment, plan, use);
    }
  }
  return documents;
}

Query::Weight* PrefixFrequency::createWeight(int32_t flags, float multiplier, const Query* owner) const {
  assertPlanning();
  admittedUse();
  // MultiTermQuery's ordinary Weight captures its budget at construction.
  auto& replay = context.planningContext().admittedMultiTermReplay();
  auto* previous = std::exchange(context.limits.multiTermBudget, &replay);
  auto restore = scope_guard([&] { context.limits.multiTermBudget = previous; });
  if (owner && context.waitsForTermReads(*owner) && !query.scansDictionary()) {
    return context.buildForwardedChildWeight(*owner, query, flags, multiplier);
  }
  return query.createWeight(context, flags, multiplier);
}

static auto liveBounds(const PrefixUseStats::Segment& leaf, const IndexReader::Segment& segment) {
  if (leaf.exact >= 0) return std::pair(leaf.exact, leaf.exact);
  return std::pair(std::max(leaf.witnessed, leaf.lower() - segment.numDeletes()),
                   std::min(leaf.upper(), segment.numLive()));
}

std::pair<int64_t, int64_t> PrefixFrequency::liveBounds(bool hasDeletes) const {
  auto& facts = *admittedUse().prefixStats;
  if (!hasDeletes) return {facts.field.lower, facts.field.upper};
  int64_t lower = 0, upper = 0;
  for (const auto& segment : context.topReader.segments()) {
    const auto& leaf = facts.segments[(size_t)segment.ord];
    lower += std::max(0, leaf.lower() - segment.numDeletes());
    upper += std::min(leaf.upper(), segment.numLive());
  }
  return {lower, upper};
}

static int32_t witnessPrefix(Query::Context& context, MultiTermQuery& query, const DecodedFieldRecord& record,
                             const TermsEnum::DictionaryView* view, IndexReader::Segment& segment,
                             int32_t needed, int32_t largest) {
  MemPool scratch;
  TermsEnum terms(scratch, segment.postingsReader(), record, view);
  auto& accepted = *query.createFilteredEnum(scratch, terms);
  ReadRequestPoll check;
  while (accepted.next()) {
    check();
    if (needed == 1) {
      if (context.hasLivePosting(segment, record, terms, segment.numDeletes())) return 1;
      continue;
    }
    // One long list can establish a small lower bound without opening the union.
    auto run = terms.readDocFreqs(accepted.acceptedRun());
    if (run.largest != largest) continue;
    int64_t ord = -1;
    terms.forEachHeavyInRun(run.terms, largest - 1, [&](int64_t at, int32_t) { ord = at; });
    terms.seekOrd(ord);
    std::optional<ReadScope> loan;
    DocsOnlyEnum docs(terms.singleDocsState(loan));
    const auto& live = *segment.liveDocSet();
    int32_t seen = 0;
    for (int32_t doc; seen < needed && (doc = docs.nextDoc()) != PostingsReader::END;) {
      check();
      seen += live.get(doc);
    }
    return seen;
  }
  return 0;
}

bool PrefixFrequency::atMost(int64_t threshold) const {
  pollReadRequest();
  assertPlanning();
  assert(!context.hasCatalogRestriction());
  auto* admitted = context.filterUses->find(key);
  assert(admitted && admitted->prefixStats);
  auto& use = *admitted;
  auto& facts = *use.prefixStats;
  auto segments = context.topReader.segments();
  using Bounds = std::pair<int32_t, int32_t>;
  std::vector<std::pair<size_t, Bounds>> unknown;
  int64_t lower = 0, upper = 0;
  for (auto& segment : segments) {
    size_t ord = (size_t)segment.ord;
    auto& leaf = facts.segments[ord];
    auto [lo, hi] = luxir::liveBounds(leaf, segment);
    if (lo != hi) {
      if (segment.numDeletes()) {
        if (auto* docs = use.effectiveDocSet(ord, context.topReader)) leaf.exact = (int32_t)docs->card();
      } else if (auto known = use.cardinality(ord)) {
        leaf.exact = *known;
      } else if (auto docs = use.look(ord)) {
        leaf.exact = docs->card();
      }
      if (leaf.exact >= 0) lo = hi = leaf.exact;
      else unknown.push_back({ord, {lo, hi}});
    }
    lower += lo;
    upper += hi;
  }

  if (threshold < lower || upper <= threshold) return upper <= threshold;
  CachedFieldInfo* witnessField = nullptr;
  DictionaryBindings witnessDictionaries;
  auto witness = [&](IndexReader::Segment& segment, int32_t needed, int32_t largest) {
    if (!witnessField) {
      witnessField = context.getCachedFieldInfo(query.getField());
      witnessDictionaries = query.bindDictionaryScan(context, *witnessField);
    }
    return witnessPrefix(context, query, *witnessField->segInfos.at(segment),
                         witnessDictionaries.at(segment.ord), segment, needed, largest);
  };
  if (threshold == 0) {
    for (const auto& [ord, bounds] : unknown) {
      auto& leaf = facts.segments[ord];
      if (witness(segments[ord], 1, leaf.terms.largest)) {
        leaf.witnessed = 1;
        if (SkipStats::enabled) SkipStats::prefixProofDocs += 1;
        return false;
      }
      leaf.exact = 0;
    }
    return true;
  }
  std::ranges::sort(unknown, std::greater{}, [](const auto& segment) {
    return segment.second.second - segment.second.first;
  });
  using Weight = MultiTermQuery::Weight;
  using Mode = Weight::ScorerMode;
  Weight* weights[2]{};
  for (auto [ord, bounds] : unknown) {
    auto [lo, hi] = bounds;
    auto& segment = segments[ord];
    auto& leaf = facts.segments[ord];
    bool full = threshold - lower + 1 >= hi - lo;
    int32_t stop = full ? hi : lo + (int32_t)(threshold - lower + 1);
    if (!full && segment.numDeletes() && leaf.terms.largest >= stop) {
      int32_t seen = witness(segment, stop, leaf.terms.largest);
      if (SkipStats::enabled) SkipStats::prefixProofDocs += seen;
      leaf.witnessed = std::max(leaf.witnessed, seen);
      if (seen == stop) return false;
    }
    auto*& weight = weights[full];
    if (!weight) {
#ifndef NDEBUG
      if (context.logicalValidationActive()) query.validateLogical(context.planningContext());
#endif
      weight = static_cast<Weight*>(createWeight(full ? 0 : Query::NEED_SCORES | Query::ALLOW_PRUNING));
    }
    MemPool scratch;
    auto release = scope_guard([&] { weight->releaseSegmentState(segment); });
    auto* supplier = weight->scorerSupplier(scratch, segment, Query::SupplierExecutionMode::RAW_MEMBERSHIP);
    int32_t count = 0;
    if (supplier) {
      auto plan = supplier->makePlanContext(Query::Demand::fromLeadCost(stop));
      if (!full && stop <= DocsEnumMeta::L1_DOCS) {
        plan.multiTermScorerMode = (size_t)leaf.terms.terms > Weight::MAX_LAZY_TERMS
            ? Mode::FORCE_HEAP : Mode::FORCE_WINDOWED;
      }
      auto* scorer = supplier->resolve(scratch, plan)->build(scratch);
      auto* live = segment.liveDocSet();
      if (scorer && full && !live) {
        count = weight->countGathered(segment, plan, use);
      } else if (scorer) {
        for (int32_t doc; count < stop && (doc = scorer->next()) != PostingsReader::END;) {
          if (!live || live->get(doc)) ++count;
          if ((doc & 4095) == 0) pollReadRequest();
        }
      }
      if (SkipStats::enabled) SkipStats::prefixProofDocs += count;
    }
    if (count == stop && !full) {
      leaf.witnessed = count;
      return false;
    }
    leaf.exact = count;
    if (!segment.numDeletes()) use.recordCardinality(ord, count);
    lower += count - lo;
    upper -= hi - count;
    if (lower > threshold || upper <= threshold) return upper <= threshold;
  }
  return true;
}

} // namespace luxir
