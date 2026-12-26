// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "PrefixFrequency.h"

#include <algorithm>
#include <cmath>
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

bool isExpansionLimit(const ResourceExhaustedError& error) {
  return error.code == "too_many_terms_examined" || error.code == "too_many_expansions"
      || error.code == "too_many_expansion_postings";
}

TermFreqStats scan(IndexReader::Segment& segment, const DecodedFieldRecord& field,
                  MultiTermQuery& query, MultiTermBudget& budget) {
  MemPool pool;
  TermsEnum terms(pool, segment.postingsReader(), field);
  auto& prefix = *query.createFilteredEnum(pool, terms);
  prefix.setAllowance(budget.scanAllowance());
  TermFreqStats total;
  int64_t pending = 0;
  auto charge = [&] {
    if (!budget.chargePostings(std::exchange(pending, 0))) budget.throwPostings(query.describe());
  };
  skipCount(SkipStats::multitermExpansions);
  while (prefix.next()) {
    auto run = terms.readDocFreqs(prefix.acceptedRun());
    if (run.terms > budget.maxExpansions() - total.terms) budget.throwTooManyExpansions(query.describe());
    total.terms += run.terms;
    total.sum += run.sum; // Both the number of lists and each df fit in int32.
    total.largest = std::max(total.largest, run.largest);
    pending += run.sum;
    if (budget.getLimits().maxPostings > 0 && pending >= MultiTermBudget::POSTINGS_SLICE) charge();
    if ((total.terms & 1023) < run.terms) pollReadRequest();
  }
  if (prefix.stoppedAtVisitLimit()) budget.throwTermsExamined(query.describe());
  charge();
  return total;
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
  const auto& limits = budget.getLimits();
  bool limited = limits.maxExpansions > 0 || limits.maxTermsExamined > 0 || limits.maxPostings > 0;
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
    if (jobs.size() != first) field.context.bindDictionaries(*info);
  }

  auto run = [&](size_t i) {
    auto& job = jobs[i];
    pollReadRequest();
    try {
      job.out.terms = scan(segments[job.ord], job.info, job.query, budget);
    } catch (const ResourceExhaustedError& error) {
      if (!isExpansionLimit(error)) throw;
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
  const auto& stats = statistics();
  if (stats.sum == 0 || query.getKind() != QueryKind::PREFIX) return stats.estimate();
  auto frequent = context.topReader.findFrequentWords(query.getField());
  if (!frequent) return stats.estimate();
  const auto prefix = static_cast<const PrefixQuery&>(query).getPrefix();
  auto term = std::ranges::lower_bound(frequent->words, prefix, {}, &IndexReader::FrequentWords::Word::term);
  int64_t largest = (stats.docsWithField - 1) / 50 + 1;
  for (; term != frequent->words.end() && term->term.starts_with(prefix); ++term) {
    largest = std::max(largest, term->df);
  }
  return (int64_t)estimateUnion(stats.sum, std::min(stats.sum, largest), stats.docsWithField);
}

std::span<const PrefixUseStats::Segment> PrefixFrequency::segments() const {
  return admittedUse().prefixStats->segments;
}

Query::Weight* PrefixFrequency::createWeight(int32_t flags, float multiplier) const {
  assertPlanning();
  admittedUse();
  // MultiTermQuery's ordinary Weight captures its budget at construction.
  auto& replay = context.planningContext().admittedMultiTermReplay();
  auto* previous = std::exchange(context.limits.multiTermBudget, &replay);
  auto restore = scope_guard([&] { context.limits.multiTermBudget = previous; });
  return query.createWeight(context, flags, multiplier);
}

bool PrefixFrequency::hasLiveMatch(std::span<const PrefixFrequency> fields) {
  for (const auto& field : fields) {
    auto& stats = *field.admittedUse().prefixStats;
    if (stats.live == 1) return true;
    if (stats.live == 0) continue;
    auto segments = field.context.topReader.segments();
    for (const auto& segment : segments) {
      const auto& leaf = stats.segments[(size_t)segment.ord];
      if (leaf.upper() > 0 && leaf.lower() > segment.numDeletes()) {
        stats.live = 1;
        return true;
      }
    }
    Query::Weight* weight = nullptr;
    for (auto& segment : segments) {
      if (stats.segments[(size_t)segment.ord].upper() == 0 || segment.numLive() == 0) continue;
      if (!weight) weight = field.createWeight(0);
      MemPool scratch;
      auto release = scope_guard([&] { weight->releaseSegmentState(segment); });
      auto* scorer = weight->createScorer(scratch, segment);
      if (!scorer) continue;
      const auto* live = segment.liveDocSet();
      int32_t examined = 0;
      for (int32_t doc; (doc = scorer->next()) != PostingsReader::END;) {
        if (!live || live->get(doc)) {
          stats.live = 1;
          return true;
        }
        if ((++examined & 4095) == 0) pollReadRequest();
      }
    }
    stats.live = 0;
  }
  return false;
}

bool PrefixFrequency::atMost(std::span<const PrefixFrequency> fields, int64_t threshold) {
  pollReadRequest();
  if (threshold < 0) return false;
  for (const auto& field : fields) {
    field.assertPlanning();
    assert(!field.context.hasCatalogRestriction());
    if (field.statistics().lower > threshold) return false;
  }

  std::vector<size_t> unknown;
  for (const auto& field : fields) {
    auto& use = field.admittedUse();
    auto& facts = *use.prefixStats;
    int64_t lower = facts.field.lower, upper = facts.field.upper;
    if (upper <= threshold) continue;
    unknown.clear();
    auto gap = [&](size_t ord) { return facts.segments[ord].upper() - facts.segments[ord].lower(); };
    auto account = [&](const PrefixUseStats::Segment& leaf) {
      assert(leaf.lower() <= leaf.exact && leaf.exact <= leaf.upper());
      lower += leaf.exact - leaf.lower();
      upper -= leaf.upper() - leaf.exact;
    };
    for (size_t ord = 0; ord < facts.segments.size() && upper > threshold; ++ord) {
      auto& leaf = facts.segments[ord];
      if (gap(ord) == 0) continue;
      if (leaf.exact < 0) {
        auto known = use.cardinality(ord);
        if (!known) {
          if (auto set = use.look(ord)) known = set->card();
        }
        if (known) leaf.exact = *known;
        else unknown.push_back(ord);
      }
      if (leaf.exact >= 0) account(leaf);
      if (lower > threshold) return false;
    }
    if (upper <= threshold) continue;

    std::ranges::sort(unknown, std::greater{}, gap);
    using Weight = MultiTermQuery::Weight;
    using Mode = Weight::ScorerMode;
    Weight* weights[2]{};
    auto segments = field.context.topReader.segments();
    for (size_t ord : unknown) {
      pollReadRequest();
      const int64_t needed = threshold - lower + 1;
      auto& leaf = facts.segments[ord];
      bool full = needed >= gap(ord);
      // The field lower bound already includes this segment's lower bound.
      int32_t stop = full ? leaf.upper() : leaf.lower() + (int32_t)needed;
      auto*& weight = weights[full];
      if (!weight) {
        weight = static_cast<Weight*>(field.createWeight(
            full ? 0 : Query::NEED_SCORES | Query::ALLOW_PRUNING));
      }
      MemPool scratch;
      auto& segment = segments[ord];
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
        if (scorer && full) {
          count = weight->countGathered(segment, plan, use);
        } else if (scorer) {
          while (count < stop && scorer->next() != PostingsReader::END) {
            if ((++count & 4095) == 0) pollReadRequest();
          }
          if (SkipStats::enabled) SkipStats::prefixProofDocs += count;
          if (count == stop) return false;
        }
      }
      leaf.exact = count;
      use.recordCardinality(ord, count);
      account(leaf);
      if (lower > threshold) return false;
      if (upper <= threshold) break;
    }
  }
  return true;
}

} // namespace luxir
