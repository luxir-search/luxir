// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TopDocsReq.h"

#include <boost/container/small_vector.hpp>

#include "luxir/query/PhraseQuery.h"
#include "luxir/query/PrefixPair.h"
#include "luxir/query/SimpleQueryLowering.h"

namespace luxir {

void TopDocsReq::buildQuoteLeads(Query::Context& context, int32_t flags) {
  quoteLeadWeights = planning.pool.make_span<QuoteLead>(preparation.quoteLeads.size());
  quoteLeadUsed = planning.pool.make_span_zeroed<bool>(view->segments().size());
  flags = Query::membershipWeightFlags(flags);
  if (view->hasCachedBaseImages()) flags |= Query::TERM_STATS_ONLY;
  for (size_t i = 0; i < preparation.quoteLeads.size(); ++i) {
    auto& lead = static_cast<PhraseQuery&>(*preparation.quoteLeads[i]);
    bool ready = !(flags & Query::TERM_STATS_ONLY) || std::ranges::all_of(lead.getTerms(), [&](auto word) {
      return context.hasTermStats(lead.getField(), word);
    });
    quoteLeadWeights[i] = {
        ready ? context.createRootWeight(lead, flags, {Query::ReadEdge::Role::QUOTE_LEAD, i}) : nullptr,
        planning.getFilterUse(lead),
    };
  }
}

DomainHandle TopDocsReq::withQuoteLeads(IndexReader::Segment& segment, DomainHandle domain) {
  const size_t ord = (size_t)segment.ord;
  int64_t words = weight->countShortcut(segment, nullptr).maxMatches;
  if (words == 0 || (domain.get() && domain.get()->cachedCard() == 0)) return domain;

  // Every viable field must take part in the union. Bypass the whole filter
  // if an uncached arm is expensive or would need more reads. Charging its
  // full TTF also bounds the work of long documents.
  constexpr int64_t MAX_COLD_POSITIONS = 2048;
  auto positionBudget = std::min(MAX_COLD_POSITIONS, words / 8);
  struct Lead {
    const QuoteLead* source;
    std::optional<FilterCache::SegmentCandidate> cached;
  };
  boost::container::small_vector<Lead, 4> leads;
  for (const auto& source : quoteLeadWeights) {
    if (source.weight && source.weight->countShortcut(segment, nullptr).maxMatches == 0) continue;
    // These roots are ordinary PhraseQueries. A root pruned to MatchNoDocs
    // has just been skipped.
    auto cached = source.use ? source.use->look(ord) : std::nullopt;
    if (!cached && (!source.weight ||
        !static_cast<PhraseQuery::Weight&>(*source.weight).cheapMembership(segment, positionBudget))) {
      return domain;
    }
    leads.push_back({&source, std::move(cached)});
  }
  if (!req.memoryTracker.hasRoom((leads.size() + 2) * domainVariants.estimatedSetBytes(segment.maxDoc()))) {
    return domain;
  }

  FilterCache::UseRegistry::SegmentScope timing(*planning.filterUses, ord);
  boost::container::small_vector<DomainHandle, 4> parts;
  boost::container::small_vector<DocSet*, 4> sets;
  for (auto& lead : leads) {
    auto& [source, cached] = lead;
    DomainHandle part;
    if (cached) {
      source->use->accept(std::move(*cached));
      part = source->use->effectiveDomain(ord, *view, nullptr);
    } else {
      part = QueryPrep::materializeEffectiveFilter(*source->weight, source->use, *view, segment, nullptr);
    }
    if (!part.get()) return domain;  // This arm covers the whole live segment.
    sets.push_back(part.get());
    parts.push_back(std::move(part).pinnedWith(planning.filterUses));
  }
  auto finished = sets.empty() ? DomainHandle::empty().scoped(segment)
      : sets.size() == 1 ? std::move(parts.front())
                         : DomainHandle(DocSet::union_(sets)).scoped(segment);
  quoteLeadUsed[ord] = true;
  std::array inputs{std::move(domain), std::move(finished)};
  auto result = DomainHandle::intersect(inputs);
  if (result.ownsStorage()) {
    return DomainVariantPlan::account(std::move(result), req.memoryTracker, "open quote finished words");
  }
  return result;
}

bool TopDocsReq::finishOpenQuote(CalcBase& calc) {
  constexpr auto firstDepth = ListStep::OpenQuote::DEPTH;
  constexpr auto maxDepth = ListStep::OpenQuote::MAX_DEPTH;
  assert(step && step->step == 0 && topCount == step->quoteDepth && topCount >= firstDepth);
  bool firstTry = topCount == firstDepth;
  auto* merged = calc.collectorMerger.getData();
  assert(!merged || merged->scoreCollector);
  auto* collector = merged ? merged->scoreCollector.get() : nullptr;
  auto rows = collector ? collector->pq.release() : std::vector<TopDocsCollector::ScoreDoc>{};
  auto asked = (int64_t)rows.size();
  std::ranges::sort(rows, [](const auto& a, const auto& b) { return a.doc < b.doc; });

  enum class Match : uint8_t { UNCHECKED, REJECTED, CONFIRMED };
  boost::container::small_vector<Match, firstDepth> matches(rows.size(), Match::UNCHECKED);
  boost::container::small_vector<int32_t, firstDepth> docs;
  docs.reserve(rows.size());
  int64_t confirmed = 0;
  int64_t reused = 0;
  auto previous = step->quoteChecks.begin();
  auto past = step->quoteChecks.end();
  for (size_t i = 0; i < rows.size() && previous != past; ++i) {
    while (previous != past && previous->doc < rows[i].doc) ++previous;
    if (previous == past || previous->doc != rows[i].doc) continue;
    matches[i] = previous->confirmed ? Match::CONFIRMED : Match::REJECTED;
    confirmed += previous->confirmed;
    ++reused;
    ++previous;
  }

  for (size_t first = 0; first < rows.size();) {
    int32_t ord = rows[first].doc.segment();
    size_t end = first + 1;
    while (end < rows.size() && rows[end].doc.segment() == ord) ++end;
    auto& segment = view->segments()[(size_t)ord];
    for (const auto& target : openQuote->typed.fields) {
      docs.clear();
      for (size_t i = first; i < end; ++i) {
        if (matches[i] == Match::UNCHECKED) docs.push_back(rows[i].doc.docId());
      }
      if (docs.empty()) break;
      const auto* field = view->field(target.name).at(segment);
      if (!field) continue;
      const auto& phrase = openQuote->phrase[(size_t)target.group];
      size_t at = first;
      PrefixPair::checkQuote(*view, segment, *field, phrase.terms.first(phrase.terms.size() - 1),
          phrase.positions, phrase.terms.back(), docs, *req.wordRows, req.memoryTracker,
          [&](int32_t doc) {
            while (rows[at].doc.docId() < doc) ++at;
            matches[at] = Match::CONFIRMED;
            ++confirmed;
          });
    }
    first = end;
  }

  int64_t countLimit = topDocsProto.count_limit.value_or(0);
  bool exactCount = countLimit == -1;
  int64_t bound = std::max<int64_t>(countLimit, 0);
  bool exhausted = asked < topCount;
  bool hasChildren = !topDocsProto.ops.empty();
  auto needed = std::max({rowsToKeep, step->enough, bound});
  // Exhaustion proves that all matches were among the candidates.
  bool taken = exhausted ? (!hasChildren || confirmed >= (exactCount ? step->enough : asked))
                         : confirmed >= needed;
  if (taken && !exhausted && quoteCountWeight
      && (quoteCountWeight->needsPrepare() || quoteCountWeight->consumesDomain())) taken = false;
  // When a deeper try finds a page that the first one could not settle, keep
  // the exact facet domain that the full phrase would have produced.
  bool countPhrase = taken && ((exactCount && (!exhausted || hasChildren))
      || (!firstTry && hasChildren && !exhausted));
  // Going deeper costs little beside the phrase over all of its candidates, and a try that is
  // just too shallow is lost, so the depth is several times what the confirmed ones ask for.
  int64_t nextDepth = 0;
  if (!taken && !exhausted && firstTry && confirmed < needed) {
    nextDepth = confirmed > 0 ? std::clamp(4 * asked * needed / confirmed, 4 * firstDepth, maxDepth) : maxDepth;
  }
  if (quoteRun && !quoteRun->pieces.empty()) {
    auto& piece = quoteRun->pieces.front();
    piece.wire.kind = "open_quote";
    std::string decision;
    if (countPhrase) decision = "page taken, counting phrase";
    else if (taken) decision = "taken";
    else if (nextDepth) decision = std::format("retry at depth {}", nextDepth);
    else decision = "retry with phrase";
    auto filtered = std::ranges::count(quoteLeadUsed, true);
    piece.details.push_back(std::format("tried with {} candidates, confirmed {}, {}; depth {}, checked {}, reused {}, filtered {} segments",
        asked, confirmed, decision, topCount, asked - reused, reused, filtered));
    piece.complete = true;
  }
  if (countPhrase) {
    auto kept = req.requestPool.make_span<ListStep::QuoteRow>((size_t)confirmed);
    size_t next = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      if (matches[i] == Match::CONFIRMED) kept[next++] = {rows[i].doc, rows[i].score};
    }
    step->confirmedQuoteRows = kept;
  }
  step->quoteChecks = {};
  step->quoteDepth = nextDepth;
  if (!taken || countPhrase) {
    if (nextDepth) {
      auto checks = req.requestPool.make_span<ListStep::QuoteCheck>(rows.size());
      for (size_t i = 0; i < rows.size(); ++i) {
        checks[i] = {rows[i].doc, matches[i] == Match::CONFIRMED};
      }
      step->quoteChecks = checks;
    }
    req.runAgain(*step);
    return true;
  }
  if (collector) {
    collector->reset();
    for (size_t i = 0; i < rows.size(); ++i) {
      if (matches[i] == Match::CONFIRMED) collector->collect(rows[i].doc.segment(), rows[i].doc.docId(), rows[i].score);
    }
    collector->countIncomplete = !exhausted && (bound > 0 || quoteCountWeight);
    if (!exhausted && quoteCountWeight) {
      size_t next = 0;
      for (auto& segment : view->segments()) {
        int64_t seen = 0;
        while (next < rows.size() && rows[next].doc.segment() == segment.ord) {
          if (matches[next++] == Match::CONFIRMED) ++seen;
        }
        req.control.check();
        auto release = scope_guard([&]() noexcept { quoteCountWeight->releaseSegmentState(segment); });
        FilterCache::UseRegistry::SegmentScope cacheTiming(*planning.filterUses, (size_t)segment.ord);
        auto pool = MemPool::threadLocalPoolGuard();
        calc.estimateSegmentCount(pool.pool(), segment, *quoteCountWeight, segment.liveDocSet(), *collector, seen);
      }
    }
  }
  return false;
}

}  // namespace luxir
