// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// createWeight (createFilteredEnum for MultiTermQuery subclasses) for the
// queries without a .cpp of their own. Each is its class's key function; see
// docs/dev/codebase-map.md.

#include <format>
#include <set>
#include <type_traits>

#include "luxir/query/AllQuery.h"
#include "luxir/query/AutomatonQuery.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/BoostQuery.h"
#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/ToParentQuery.h"
#include "luxir/query/ExistsQuery.h"
#include "luxir/query/DisMaxQuery.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/DigitEdits.h"
#include "luxir/query/FirstFoundQuery.h"
#include "luxir/query/FuzzyQuery.h"
#include "luxir/query/SimilarTerms.h"
#include "luxir/reader/LimitedFuzzySeekEnum.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/util/Signal.h"
#include "luxir/query/GeoBoxQuery.h"
#include "luxir/query/GeoDistanceQuery.h"
#include "luxir/query/GeoPolygonQuery.h"
#include "luxir/query/MatchNoDocsQuery.h"
#include "luxir/query/MinScoreQuery.h"
#include "luxir/query/MultiTermQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/PhrasePrefixQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/PrefixFrequency.h"
#include "luxir/query/PrefixPair.h"
#include "luxir/query/QueryStats.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/query/RangeFieldQuery.h"
#include "luxir/query/RescoreQuery.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/query/TermRangeQuery.h"
#include "luxir/search/TermHeadsCache.h"
#include "luxir/search/WordRows.h"
#include "luxir/search/ColumnCodes.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/RequestControl.h"

namespace luxir {

#ifndef NDEBUG
void Query::Weight::assertLogicalDomainConsumption() const {
  assert(luxir::logicalConsumesDomain(owner)
      && "Weight consumes a domain absent from its logical query");
}
#endif

TermHeadsSearch& Query::PlanningContext::termHeads() {
  auto& similarTerms = requestTermHeads ? *requestTermHeads : ownTermHeads;
  if (!similarTerms) similarTerms = std::make_shared<TermHeadsSearch>();
  return *similarTerms;
}

WordRowsSearch& Query::PlanningContext::wordRows() {
  auto& rows = requestWordRows ? *requestWordRows : ownWordRows;
  if (!rows) rows = std::make_shared<WordRowsSearch>();
  return *rows;
}

ColumnCodesSearch& Query::PlanningContext::columnCodes() {
  auto& codes = requestColumnCodes ? *requestColumnCodes : ownColumnCodes;
  if (!codes) codes = std::make_shared<ColumnCodesSearch>();
  return *codes;
}

AllQuery::Weight* AllQuery::createWeight(Context& context, int32_t flags,
                                         float multiplier) {
  AllQuery::Weight* weight = context.pool.make<AllQuery::Weight>(
      context, *this, flags, constantWhenScored(flags, multiplier));
  return weight;
}

FilteredTermsEnum* AutomatonQuery::createFilteredEnum(MemPool& pool, TermsEnum& te) {
  switch (classification) {
    case automaton::ByteDfaKind::SINGLE:
      return pool.make<ExactTermTermsEnum>(te, exactOrPrefix);
    case automaton::ByteDfaKind::PREFIX:
    case automaton::ByteDfaKind::ALL:
      return pool.make<PrefixTermsEnum>(te, exactOrPrefix);
    case automaton::ByteDfaKind::NORMAL:
      return pool.make<DfaIntersectEnum>(pool, te, dfa, scanPlan);
    case automaton::ByteDfaKind::NONE:
      assert(false);
  }
  return nullptr;
}

TermInterval AutomatonQuery::dictionaryInterval(std::string& successor) const {
  if (classification == automaton::ByteDfaKind::PREFIX) return TermInterval::prefix(exactOrPrefix, successor);
  if (classification == automaton::ByteDfaKind::SINGLE) return {exactOrPrefix, exactOrPrefix};
  if (classification == automaton::ByteDfaKind::NORMAL) return TermInterval::prefix(scanPlan.prefix, successor);
  return {};
}

DictionaryBindings MultiTermQuery::bindDictionaryScan(Context& context, CachedFieldInfo& info, bool readerWide) const {
  if (!info.staged()
#ifndef NDEBUG
      && !verifyReadDeclarationsForTests
#endif
      ) return {};
  std::string successor;
  auto interval = dictionaryInterval(successor);
  return context.bindDictionaryScan(info, {interval, readerWide ? SegmentSet() : context.entrySegments(),
                                           dictionaryCover()});
}

namespace {

// Planning is allowed to skip all of its work. The real enum still charges
// the request, including the term that makes an interval scan stop.
class DocsPlanningAllowance final : public ScanAllowance {
  int64_t remaining;
public:
  explicit DocsPlanningAllowance(int64_t visits) : remaining(visits) {}
  bool exhausted() const { return remaining <= 0; }
  int64_t charge(int64_t visited) override {
    pollReadRequest();
    remaining -= visited;
    return std::clamp<int64_t>(remaining, 0, 256);
  }
};

class ScanDocsSpans {
  using Span = TermsEnum::DocsSpan;
public:
  std::pmr::vector<Span> spans;

private:
  static constexpr size_t MAX_SPANS = 64;
  PostingsReader& reader;
  uint64_t gap = 0;
  size_t coveredRuns = 0;

  bool joins(const Span& left, const Span& right) const {
    if (left.run != right.run) return false;
    if (right.first <= left.end) return true;
    auto base = left.run->docs.location.offset();
    auto chunk = chunkBytes(*left.run);
    return right.first - left.end < std::max(gap, chunk)
        || (base + left.end + kReadViewSlack - 1) / chunk >= (base + right.first) / chunk;
  }

  void compact() {
    // A run boundary cannot be crossed. Increase the gap only until at
    // least two spans within a run will join.
    uint64_t smallest = UINT64_MAX;
    for (size_t i = 1; i < spans.size(); ++i) {
      if (spans[i - 1].run == spans[i].run) {
        smallest = std::min(smallest, spans[i].first - spans[i - 1].end);
      }
    }
    if (smallest == UINT64_MAX) return;
    gap = std::max(gap * 2, smallest + 1);
    size_t out = 0;
    for (const auto& span : spans) {
      if (out && joins(spans[out - 1], span)) spans[out - 1].end = span.end;
      else spans[out++] = span;
    }
    spans.resize(out);
  }

public:
  ScanDocsSpans(PostingsReader& reader, RequestMemResource& memory)
      : spans(&memory), reader(reader) {}

  ReadRange range(const Span& span) const {
    return reader.core().part(span.slice(), PartKind::DOCS).whole();
  }

  uint64_t chunkBytes(const field_parts::TermRun& run) const {
    const auto& file = *reader.core().getFile(run.docs.location.filenum());
    auto chunk = ReadAdvice::chunkBytes(file);
    return chunk ? chunk : 64 << 10;
  }

  void add(Span span) {
    if (span.first == span.end) return;
    if (spans.empty() || spans.back().run != span.run) ++coveredRuns;
    if (!spans.empty() && joins(spans.back(), span)) spans.back().end = span.end;
    else spans.push_back(span);
    if (spans.size() > std::max(MAX_SPANS, coveredRuns)) compact();
  }

  void add(TermsEnum::DocsPoint first, TermsEnum::DocsPoint end) {
    for (auto* run = first.run; run <= end.run; ++run) {
      add({run, run == first.run ? first.offset : 0, run == end.run ? end.offset : run->docs.bytes});
    }
  }
};

} // namespace

void MultiTermQuery::Weight::adviseDocs(Context& context) {
  auto* scope = currentReadScope();
  if (!scope) return;
  constexpr int64_t MAX_PLANNING_BLOCKS = 256;
  const auto& limits = budget.getLimits();
  DocsPlanningAllowance allowance(std::min<int64_t>(MAX_PLANNING_BLOCKS * Postings::TERMS_BLOCK_SIZE + 1,
                                                    budget.remainingTerms()));
  try {
    RequestMemResource memory(memoryTracker, query.getField(), "multi-term docs spans");
    MemPool scratch(&memory);
    std::pmr::vector<ReadRange> advice(&memory);
    for (auto& segment : reader.segments()) {
      pollReadRequest();
      size_t ord = (size_t)segment.ord;
      auto& memo = expansionMemos[ord];
      if (memo.docsPlanned || !context.entrySegments().test(ord) || !context.consumesSegment(segment)) continue;
      auto* info = cachedFieldInfo->segInfos.at(ord);
      if (!info || !info->terms()) continue;
      if (use && (use->cardinality(ord) == 0 || use->cardinality(ord) == segment.maxDoc() || use->look(ord))) continue;

      const auto* view = dictionaries.at(ord);
      if (!view) view = cachedFieldInfo->dictionaryView(ord, {});
      if (!view) continue;
      memo.docsPlanned = true;
      auto guard = scratch.rewindScopeGuard();
      auto& postings = segment.postingsReader();
      TermsEnum cursor(scratch, postings, *info, view);
      auto runs = cursor.dictionaryRuns();
      ScanDocsSpans plan(postings, memory);
      if (std::ranges::any_of(runs, [&](const auto& run) {
        return run.docs.bytes && !postings.core().isCached(run.docs);
      })) continue;

      // A single tiny run already costs only a few chunks. Demand it the
      // usual way so that an interval with only pulsed matches reads nothing.
      // With multiple runs, determine which ones the scan actually reaches.
      if (runs.size() == 1 && (!runs.front().docs.bytes
          || runs.front().docs.bytes <= 3 * plan.chunkBytes(runs.front()))) continue;
      auto* scan = query.createFilteredEnum(scratch, cursor);
      // A scan that may stop at a limit is charged for what it reads, so its spans
      // are pinned as it gets to them. Hulls can hold lists that it does not need.
      bool runOnly = limits.limited();
      FilteredTermsEnum::DocsBounds bounds;
      if (scan->docsBounds(bounds)) {
        if (bounds) plan.add(bounds->first, bounds->second);
      } else {
        ScanDocsSpans hull(postings, memory);
        TermsEnum edge(scratch, postings, *info, view);
        auto addHull = [&](const TermsEnum::DictionaryView& piece) {
          pollReadRequest();
          auto first = edge.docsBlockPoint(piece.firstBlock, false);
          hull.add(first, edge.docsBlockPoint(piece.endBlock - 1, true));
        };
        int64_t blocks = view->endBlock ? view->endBlock - view->firstBlock : cursor.numBlocks();
        if (!view->pieces.empty()) {
          blocks = 0;
          for (const auto& piece : view->pieces) {
            addHull(piece);
            blocks += piece.endBlock - piece.firstBlock;
          }
        } else if (view->endBlock) {
          addHull(*view);
        } else if (blocks > MAX_PLANNING_BLOCKS) {
          auto beginning = scan->fixedBeginning();
          if (beginning.empty()) continue;  // the scan reads the run
          PrefixTermsEnum(edge, beginning).docsBounds(bounds);
          if (bounds) hull.add(bounds->first, bounds->second);
          blocks = 0;  // not known, but the allowance ends the walk
        } else {
          hull.add({&runs.front(), 0}, {&runs.back(), runs.back().docs.bytes});
        }
        // Lists in memory need no walk to find the ones that the scan accepts.
        bool walks = blocks <= MAX_PLANNING_BLOCKS && !allowance.exhausted()
            && !std::ranges::all_of(hull.spans, [&](const auto& span) { return ReadAdvice::resident(hull.range(span)); });
        if (walks) {
          scan->setAllowance(&allowance);
          while (scan->next()) plan.add(cursor.docsPoint(false), cursor.docsPoint(true));
          walks = !scan->stoppedAtVisitLimit();
        }
        if (!walks) {
          plan.spans.swap(hull.spans);
          runOnly = true;
        }
      }
      if (plan.spans.empty()) continue;
      for (const auto& span : plan.spans) {
        auto range = plan.range(span);
        if (!ReadAdvice::resident(range)) advice.push_back(range);
      }
      auto retained = context.retainedReadMemory().make_span<TermsEnum::DocsSpan>(plan.spans.size());
      std::ranges::copy(plan.spans, retained.begin());
      memo.docsSpans = retained;
      memo.docsRunOnly = runOnly;
    }
    if (advice.empty()) return;
    std::ranges::sort(advice, {}, [](const ReadRange& range) { return range.extent().length(); });
    ReadRound round(*scope);
    for (auto range : advice) {
      try {
        round.advise(range);
      } catch (const RequestInterrupted&) {
        throw;
      } catch (...) { /* A hint may be refused before submission. */ }
    }
    round.submit();
  } catch (const RequestInterrupted&) {
    throw;
  } catch (...) { /* Optional planning can leave the original demand path in place. */ }
}

Query::Weight* AutomatonQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  if (!hasScoredRewrite()) {
    return MultiTermQuery::createWeight(context, flags, multiplier);
  }
  // A scored weight rewrites to the union of indexed case variants. Unscored
  // weights of the same query match that union as a constant-score filter once
  // it exists, so the variant scan is charged to the request's budget once;
  // before it, they take the multi-term filter form. The parser builds a
  // query's scored weight before its count weight, so in a ranked request the
  // rewrite exists by then.
  Query*& rewritten = MultiTermQuery::Weight::sharedRewrite(context, *this);
  auto buildRewrite = [&](Query& generated) {
    ReadVerification::RewriteScope reads(QueryKind::AUTOMATON);
    return context.buildChildWeight(*this, generated, flags, multiplier);
  };
  if ((flags & NEED_SCORES) == 0) {
    if (rewritten == nullptr) return MultiTermQuery::createWeight(context, flags, multiplier);
    auto* filter = context.pool.make<ConstantScoreQuery>(rewritten);
    filter->markPlannerGenerated();
    return buildRewrite(*filter);
  }
  if (rewritten == nullptr) rewritten = rewriteCaseVariants(context);
#ifndef NDEBUG
  if (context.logicalValidationActive()) {
    rewritten->validateLogical(context.planningContext(), multiplier);
  }
#endif
  return buildRewrite(*rewritten);
}

Query* AutomatonQuery::rewriteCaseVariants(Context& context) {
  // Discover the union across segments before computing shared synonym stats.
  // Unlike fuzzy, case matching promises every alternate, so an operator limit
  // rejects rather than truncates, as this query's filter form does.
  MultiTermBudget& budget = context.multiTermBudget();
  RequestMemResource variantMemory(
      context.planningContext().memoryTracker, field, "multi-term selection");
  std::pmr::set<std::pmr::string> variants(&variantMemory);
  if (auto* fieldInfo = context.getCachedFieldInfo(field)) {
    auto dictionaries = bindDictionaryScan(context, *fieldInfo, true);
    for (auto& segment : context.topReader.segments()) {
      const auto* segInfo = fieldInfo->segInfos.at(segment);
      if (segInfo == nullptr) continue;
      MemPool scratch;
      TermsEnum te(scratch, segment.postingsReader(), *segInfo, dictionaries.at(segment.ord));
      auto* filtered = createFilteredEnum(scratch, te);
      filtered->setAllowance(budget.scanAllowance());
      int32_t segmentVariants = 0;
      int64_t segmentPostings = 0;
      while (filtered->next()) {
        if (++segmentVariants > budget.maxExpansions()) {
          budget.throwTooManyExpansions(describe());
        }
        segmentPostings += filtered->terms().docFreq();
        variants.emplace(filtered->termView());
      }
      if (filtered->stoppedAtVisitLimit()) budget.throwTermsExamined(describe());
      if (!budget.chargePostings(segmentPostings)) budget.throwPostings(describe());
    }
  }

  Query* rewritten;
  if (variants.empty()) {
    rewritten = context.pool.make<MatchNoDocsQuery>();
  } else {
    // MATCH patterns are escaped literals. Recover the analyzed/normalized
    // token, without normalizing again, to prefer its own case slightly.
    std::string exactTerm;
    exactTerm.reserve(pattern.size());
    for (size_t p = 0; p < pattern.size(); p++) {
      if (pattern[p] == '\\') p++;
      assert(p < pattern.size());
      exactTerm.push_back(pattern[p]);
    }
    auto terms = context.pool.make_span<CombinedFieldQuery::Term>(variants.size());
    size_t i = 0;
    for (const auto& variant : variants) {
      char* copy = context.pool.alloc(variant.size());
      memcpy(copy, variant.data(), variant.size());
      terms[i++] = {0, std::string_view(copy, variant.size()),
                    std::string_view(variant) == exactTerm ? 1.0f : CASE_ALTERNATE_WEIGHT};
    }
    auto fields = context.pool.make_span<std::string_view>(1);
    auto weights = context.pool.make_span<float>(1);
    fields[0] = field;
    weights[0] = 1.0f;
    rewritten = context.pool.make<CombinedFieldQuery>(fields, weights, terms);
  }
  return rewritten;
}

Query::Weight* BoostQuery::createWeight(Context& context, int32_t flags,
                                        float multiplier) {
  return context.buildForwardedChildWeight(*this, *child, flags, multiplier * boost);
}

Query::Weight* ConstantScoreQuery::createWeight(Context& context, int32_t flags,
                                                float multiplier) {
  return context.pool.make<ConstantScoreQuery::Weight>(context, *this, flags,
                                                       multiplier);
}

std::optional<float> ToParentQuery::uniformScore(Query& query, float multiplier) {
  switch (query.getKind()) {
    case QueryKind::BOOST: {
      auto& boost = (BoostQuery&)query;
      return uniformScore(*boost.getChild(), checkedBoostProduct(multiplier, boost.getBoost()));
    }
    case QueryKind::FORCE_PREPARE:
      return uniformScore(*((ForcePrepareQuery&)query).getChild(), multiplier);
    case QueryKind::TO_PARENT: {
      auto& join = (ToParentQuery&)query;
      if (join.reduction.kind == RowReduction::NONE) return 0.0f;
      if (join.reduction.kind == RowReduction::SUM) return std::nullopt;
      auto child = uniformScore(*join.child);
      return child ? std::optional<float>(*child * multiplier) : std::nullopt;
    }
    case QueryKind::AUTOMATON:
      // Literal case-insensitive matches rewrite to scored alternatives.
      if (((AutomatonQuery&)query).hasScoredRewrite()) return std::nullopt;
      break;
    case QueryKind::BOOLEAN:
    case QueryKind::RESCORE:
      // Compiled addition order and expression conversion determine the
      // rounded result. Quote it from the built scorer, not the tree.
      return std::nullopt;
    default:
      break;
  }
  auto profile = luxir::scoreProfile(query);
  return profile.kind == ScoreProfile::Kind::VARIABLE ? std::nullopt
      : std::optional<float>(multiplier * profile.value);

}

Query::Weight* ToParentQuery::createWeight(Context& context, int32_t flags, float multiplier) {
  return context.pool.make<ToParentQuery::Weight>(context, *this, flags, multiplier);
}

ExistsQuery::Weight* ExistsQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  return context.pool.make<ExistsQuery::Weight>(
      context, *this, flags, Query::constantWhenScored(flags, multiplier));
}

Query::Weight* ForcePrepareQuery::createWeight(Context& context, int32_t flags,
                                               float multiplier) {
  return context.pool.make<ForcePrepareQuery::Weight>(context, *this, flags,
                                                      multiplier);
}

namespace {

template <typename Visit>
void scanMatches(Query::Context& context, MemPool& scratch, CachedFieldInfo& cachedFieldInfo,
                 const DictionaryBindings& dictionaries, std::span<const SimilarPattern> patterns,
                 std::string_view field, std::string_view term, Visit&& visit) {
  MultiTermBudget& budget = context.multiTermBudget();
  size_t nSegs = context.numSegments();
  for (size_t s = 0; s < nSegs; s++) {
    pollReadRequest();
    auto* fieldInfo = cachedFieldInfo.segInfos.at(s);
    if (fieldInfo == nullptr) continue;
    auto& segment = context.topReader.segments()[s];
    int64_t expanded = 0;
    for (const auto& pattern : patterns) {
      TermsEnum te(scratch, segment.postingsReader(), *fieldInfo, dictionaries.at(s));
      auto table = pattern.ignoresCase() ? TermHeadsSearch::Found{}
          : context.termHeads().find(context.topReader, segment, *fieldInfo, te, pattern);
      if (!visitSimilar(scratch, te, table.get(), pattern, budget.scanAllowance(), [&](const SimilarRange& range) {
            visit(te, pattern, range, s, expanded);
          })) {
        budget.throwTermsExamined(std::format("fuzzy query '{}' on field '{}'", term, field));
      }
    }
  }
}

} // namespace

SimilarPattern FuzzyQuery::makePattern() const {
  return SimilarPattern(term, maxEdits, false, transpositions, prefixLength);
}

TermInterval FuzzyQuery::dictionaryInterval(const SimilarPattern& pattern, std::string& successor) {
  auto lead = pattern.exactLead();
  // Heads round to a coded top. A non-ASCII lead can share that code with
  // other leads, so a table-backed walk can seek outside its byte interval.
  if (TermHeads::helps(pattern)
      && std::ranges::any_of(lead, [](char byte) { return (uint8_t)byte >= 0x80; })) return {};
  return TermInterval::prefix(lead, successor);
}

std::vector<FuzzyQuery::ExpansionCandidate> FuzzyQuery::collectCandidates(Context& context, MemPool& scratch,
                                                   CachedFieldInfo& cachedFieldInfo) const {
  auto pattern = makePattern();
  DictionaryBindings dictionaries;
  std::string successor;
  bool window = cachedFieldInfo.staged()
#ifndef NDEBUG
      || verifyReadDeclarationsForTests
#endif
      ;
  auto interval = window ? dictionaryInterval(pattern, successor) : TermInterval{};
  if (!interval.whole()) dictionaries = context.bindDictionaryScan(cachedFieldInfo, {interval, {}});
  else context.bindDictionaries(cachedFieldInfo);
  SimilarTerms similar(scratch);
  // CONSTANT_SCORE has no cap of its own, so it answers to the operator's
  // expansion limits as the other unselective expansions do.
  bool allTerms = rewrite == FuzzyRewrite::CONSTANT_SCORE;
  auto& budget = context.multiTermBudget();
  scanMatches(context, scratch, cachedFieldInfo, dictionaries, std::span(&pattern, 1), field, term,
              [&](TermsEnum& te, const SimilarPattern&, const SimilarRange& range, size_t, int64_t& expanded) {
    expanded += range.hi - range.lo;
    if (allTerms && expanded > budget.maxExpansions()) budget.throwTooManyExpansions(describe());
    int64_t docFreqs = similar.add(te, range);
    if (allTerms && !budget.chargePostings(docFreqs)) budget.throwPostings(describe());
  });

  std::vector<ExpansionCandidate> candidates;
  candidates.reserve(similar.all().size());
  for (const SimilarTerm& found : similar.all()) {
    candidates.push_back({found.term, pattern.similarity(found.edits, found.term), found.stats[0]});
  }
  return candidates;
}

void FirstFoundQuery::NearestField::visit(Query::Context& context, std::function_ref<void(const Match&)> visit) const {
  auto* fieldInfo = context.getCachedFieldInfo(name);
  if (!fieldInfo) return;
  context.bindDictionaries(*fieldInfo);
  Signal::emit("nearestValueDictionaryScan");

  // With a protected first letter, seek each equivalent literal lead and
  // allow edits in its caseless tail. The dictionary ranges are disjoint.
  std::vector<std::string> spellings;
  if (protectFirst) {
    size_t bytes = fuzzy_units::prefixBytes(term, 1);
    auto lead = (const uint8_t*)term.data();
    auto unit = bytes == 1 ? lead[0] : fuzzy_units::decodeSequence(lead, (int)bytes);
    for (int32_t cp : automaton::caseAlternates((int32_t)unit)) {
      uint8_t utf8[4];
      int len = fuzzy_units::encode((uint32_t)cp, utf8);
      spellings.emplace_back((const char*)utf8, (size_t)len).append(term.substr(bytes));
    }
  }
  std::vector<SimilarPattern> patterns;
  for (const auto& spelling : spellings) patterns.emplace_back(spelling, edits, false, true, 1, true);
  if (patterns.empty()) patterns.emplace_back(term, edits, false, true, protectFirst ? 1 : 0, true);

  MemPool scratch;
  ReadRequestPoll poll;
  scanMatches(context, scratch, *fieldInfo, {}, patterns, name, term,
              [&](TermsEnum& te, const SimilarPattern& pattern, const SimilarRange& range, size_t segment, int64_t&) {
    assert(range.hi == range.lo + 1);
    poll();
    auto found = (std::string_view)te.term();
    auto distance = protectDigits ? digitPreservingEdits(pattern, found) : std::optional(range.edits);
    if (distance) visit({found, segment, *distance, te.docFreq()});
  });
}

std::string_view SimpleQueryNearestField::fixedLead() const {
  if (!lead.empty()) return lead;
  return protectFirst ? term.substr(0, fuzzy_units::prefixBytes(term, 1)) : std::string_view{};
}

void FirstFoundQuery::NearestField::visit(Query::Context& context, std::span<const uint32_t> units,
                                          LevenshteinLimits limits,
                                          std::function_ref<void(int, const Match&)> visit) const {
  auto lead = fixedLead();
  int leadUnits = fuzzy_units::count(lead);
  assert(lead.size() + tail().size() <= PackedTerm::MAX_LEN);
  MemPool scratch;
  LimitedFuzzyAutomaton automaton(lead, scratch, units, limits.positions.back(), limits);
  automaton.start();
  auto* fieldInfo = context.getCachedFieldInfo(name);
  if (!fieldInfo) return;
  context.bindDictionaries(*fieldInfo);
  Signal::emit("nearestValueDictionaryScan");
  auto& budget = context.multiTermBudget();
  for (size_t segment = 0; segment < context.numSegments(); ++segment) {
    pollReadRequest();
    auto* info = fieldInfo->segInfos.at(segment);
    if (!info || !info->terms()) continue;
    auto guard = scratch.rewindScopeGuard();
    TermsEnum dictionary(guard.pool(), context.topReader.segments()[segment].postingsReader(), *info);
    LimitedFuzzySeekEnum walk(guard.pool(), dictionary, automaton);
    walk.setAllowance(budget.scanAllowance());
    ReadRequestPoll poll;
    while (walk.next()) {
      poll();
      auto found = walk.termView();
      walk.visitMatches([&](int end, int edits) {
        auto distance = protectDigits ? digitPreservingEdits(units.first((size_t)end),
            found.substr(fuzzy_units::prefixBytes(found, leadUnits)), limits.ends[(size_t)end], limits.positions)
            : std::optional(edits);
        if (distance) visit(end, {found, segment, *distance, dictionary.docFreq()});
      });
    }
    if (walk.stoppedAtVisitLimit()) budget.throwTermsExamined(std::format("nearest values on field '{}'", name));
  }
}

Query* FuzzyQuery::rewriteToDisjunction(Context& context) const {
  CachedFieldInfo* cachedFieldInfo = context.getCachedFieldInfo(getField());
  if (cachedFieldInfo == nullptr) return context.pool.make<MatchNoDocsQuery>();

  MemPool scratch;
  auto candidates = collectCandidates(context, scratch, *cachedFieldInfo);
  truncateCandidates(candidates);
  if (candidates.empty()) return context.pool.make<MatchNoDocsQuery>();

  if (rewrite == FuzzyRewrite::CONSTANT_SCORE) {
    std::sort(candidates.begin(), candidates.end(),
              [](const ExpansionCandidate& a, const ExpansionCandidate& b) {
                return a.term < b.term;
              });
    auto terms = context.pool.make_span<std::string_view>(candidates.size());
    for (size_t i = 0; i < candidates.size(); i++) {
      terms[i] = copyTerm(context.pool, candidates[i].term);
    }
    return context.pool.make<ConstantScoreQuery>(
        context.pool.make<TermInSetQuery>(getField(), terms), getBoost());
  }

  Similarity::TermStats blendedStats = {};
  for (const ExpansionCandidate& candidate : candidates) {
    blendedStats.docFreq = std::max(
        blendedStats.docFreq, candidate.termStats.docFreq);
    blendedStats.totalTermFreq = std::max(
        blendedStats.totalTermFreq, candidate.termStats.totalTermFreq);
  }

  auto* clauses = context.pool.make_arr<Query*>(candidates.size());
  for (size_t i = 0; i < candidates.size(); i++) {
    const ExpansionCandidate& candidate = candidates[i];
    std::string_view termCopy = copyTerm(context.pool, candidate.term);
    float clauseBoost = getBoost() * candidate.damp;
    switch (rewrite) {
      case FuzzyRewrite::TOP_TERMS_BLENDED_FREQS:
        clauses[i] = context.pool.make<TermQuery>(
            getField(), termCopy, blendedStats, clauseBoost);
        break;
      case FuzzyRewrite::TOP_TERMS:
        clauses[i] = context.pool.make<TermQuery>(
            getField(), termCopy, candidate.termStats, clauseBoost);
        break;
      case FuzzyRewrite::TOP_TERMS_BOOST:
      case FuzzyRewrite::CONSTANT_SCORE:
        clauses[i] = context.pool.make<ConstantScoreQuery>(
            context.pool.make<TermQuery>(getField(), termCopy), clauseBoost);
        break;
    }
  }

  return context.pool.make<BooleanQuery>(
      std::span<Query*>{}, std::span<Query*>(clauses, candidates.size()),
      std::span<Query*>{}, std::span<Query*>{});
}

Query& CombinedFieldQuery::membershipQuery(PlanningContext& planning) const {
  // Unscored: the same match set as a disjunction of the per-field terms,
  // which keeps the term planner's docs-only and window-fill routes.
  Query* query;
  if (terms.size() == 1) {
    query = planning.pool.make<TermQuery>(fields[terms[0].field], terms[0].text);
  } else {
    auto clauses = planning.pool.make_span<Query*>(terms.size());
    for (size_t i = 0; i < terms.size(); i++) {
      clauses[i] = planning.pool.make<TermQuery>(fields[terms[i].field], terms[i].text);
    }
    query = planning.pool.make<BooleanQuery>(
        std::span<Query*>{}, clauses, std::span<Query*>{}, std::span<Query*>{});
  }
#ifndef NDEBUG
  if (planning.logicalValidationActive()) query->validateLogical(planning);
#endif
  return *query;
}

Query::Weight* CombinedFieldQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  if (flags & NEED_SCORES) {
    return context.pool.make<CombinedFieldQuery::Weight>(context, *this, flags, multiplier);
  }
  return context.buildChildWeight(*this, membershipQuery(context.planningContext()), flags, multiplier,
                                  {ReadEdge::Role::EQUIVALENT});
}

Query& FuzzyQuery::logicalRewrite(Context& context) const {
  // The kept terms do not depend on flags, so every weight the request builds
  // for this query (ranking, count, domain) reuses one dictionary scan.
  struct Rewrite {
    Query* query;
  };
  Query* rewritten = context.getOrCreateLogicalPlan<Rewrite>(*this, [&]() {
    return context.pool.make<Rewrite>(rewriteToDisjunction(context));
  }).query;
  return *rewritten;
}

Query::Weight* FuzzyQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  Query* rewritten = &logicalRewrite(context);
#ifndef NDEBUG
  if (context.logicalValidationActive()) {
    rewritten->validateLogical(context.planningContext(), multiplier);
  }
#endif
  return context.buildChildWeight(*this, *rewritten, flags, multiplier);
}

Query::Weight* GeoBoxQuery::createWeight(Context& context, int32_t flags,
                                         float multiplier) {
  float score = constantWhenScored(flags, multiplier);
  return context.pool.make<Weight>(context, *this, flags, score);
}

Query::Weight* GeoDistanceQuery::createWeight(Context& context, int32_t flags,
                                              float multiplier) {
  float score = constantWhenScored(flags, multiplier);
  return context.pool.make<Weight>(context, *this, flags, score);
}

Query::Weight* RangeFieldQuery::createWeight(Context& context, int32_t flags,
                                             float multiplier) {
  float score = constantWhenScored(flags, multiplier);
  return context.pool.make<Weight>(context, *this, flags, score);
}

Query::Weight* GeoPolygonQuery::createWeight(Context& context, int32_t flags,
                                             float multiplier) {
  float score = constantWhenScored(flags, multiplier);
  return context.pool.make<Weight>(context, *this, flags, score);
}

Query::Weight* MatchNoDocsQuery::createWeight(Context& context, int32_t flags,
                                              float multiplier) {
  unused(multiplier);
  return context.pool.make<MatchNoDocsQuery::Weight>(context, *this, flags);
}

Query::Weight* MinScoreQuery::createWeight(Context& context, int32_t flags,
                                           float multiplier) {
  return context.pool.make<MinScoreQuery::Weight>(context, *this, flags,
                                                  multiplier);
}

Query::Weight* MultiTermQuery::createWeight(Context& context, int32_t flags,
                                            float multiplier) {
  return context.pool.make<MultiTermQuery::Weight>(context, *this, flags, multiplier);
}

Query::Weight* NumericPredicateQuery::createWeight(Context& context, int32_t flags,
                                                   float multiplier) {
  float score = constantWhenScored(flags, multiplier);
  if constexpr (std::is_trivially_destructible_v<Weight>) {
    return context.pool.make<Weight>(context, *this, flags, score);
  } else {
    // Some standard libraries destroy the mutex in OnceFlag.
    return arenaCreate<Weight>(context.arena(), context, *this, flags, score);
  }
}

PhraseQuery::Weight* PhraseQuery::createWeight(Context& context, int32_t flags, float multiplier) {
  bool selectStreams = !(flags & TERM_STATS_ONLY) && maySelectCachedPhraseStreams(context.planningContext())
      && context.topReader.field(field).hasCommonGrams();
  auto reads = selectStreams || (flags & TERM_STATS_ONLY) ? Weight::Reads::STATS : Weight::Reads::ALL;
  auto* weight = context.pool.make<Weight>(context, *this, flags, multiplier, reads);
  weight->bindCommonGrams(selectStreams);
  return weight;
}

PhraseQuery::Weight* PhraseQuery::createPositionalWeight(Context& context, int32_t flags, float multiplier) {
  return context.pool.make<PhraseQuery::Weight>(context, *this, flags, multiplier);
}

PhraseQuery::Weight* PhraseQuery::preparePositionalWeight(Context& context, TermReadUse::Uses& streams) {
  assert(!anchors.any() && !storedSource);
  auto* weight = context.pool.make<Weight>(context, *this, 0, 1.0f, Weight::Reads::SLOT_STATS);
  auto* field = weight->cachedFieldInfo;
  if (!field || !field->staged()) return weight;
  auto possible = SegmentSet::select(context.retainedReadMemory(), context.numSegments(), [&](size_t ord) {
    auto& segment = context.topReader.segments()[ord];
    return weight->countShortcutImpl(segment, nullptr).maxMatches != 0;
  });
  if (possible.none()) return weight;
  auto add = [&](std::string_view key, CachedTermInfo* info) {
    addStreamUse(streams, {field, info, key, nullptr, TERM_DOCS | TERM_POSITIONS, possible});
  };
  for (auto slot : weight->slotTermInfos) for (const auto& term : slot) add(term.term, term.info);
  for (size_t i = 0; i < weight->words.facts.size(); ++i) add(terms[i], weight->words.facts[i]);
  return weight;
}

void PhraseQuery::Weight::bindCommonGrams(bool selectStreams) {
  if (!cachedFieldInfo || !context.planningContext().commonGrams || !query.canUseCommonGrams()) return;
  bool residentOnly = inputFlags & TERM_STATS_ONLY;
  if (cachedFieldInfo->staged() && !selectStreams && !residentOnly) return;
  auto* grams = context.commonGramFacts(*cachedFieldInfo, residentOnly);
  if (!grams || (grams->staged() && !selectStreams && !residentOnly)) return;
  if (query.terms.size() > 2) {
    if (words.facts.empty()) {
      // A phrase built from term sets can still have a single term in each slot.
      auto facts = context.retainedReadMemory().make_span<CachedTermInfo*>(query.terms.size());
      for (size_t i = 0; i < facts.size(); ++i) facts[i] = wordFacts(i);
      cover.plan(context, *cachedFieldInfo, {facts, words.keys, words.positions}, grams);
    } else {
      cover.plan(context, *cachedFieldInfo, words, grams, residentOnly, selectStreams ? &query : nullptr, needsScores());
    }
    return;
  }
  auto pair = context.prepareCommonGram(*grams, query.terms[0], *wordFacts(0),
                                        query.terms[1], *wordFacts(1), context.consumers().entry, residentOnly);
  if (pair.term && pair.field->staged()) {
    if (!residentOnly) {
      const StreamUse stats{pair.field, pair.term, pair.key, nullptr, TERM_STATS};
      context.bindReadBatch(std::span(&stats, 1));
    }
    if (!pair.term->termStats.docFreq) pair.term = nullptr;
  }
  commonGramSegments = pair.covered;
  if (context.planningContext().profiles) cover.profilePair(context, *cachedFieldInfo, query.terms, pair);
  if (selectStreams) cover.bindPairStreams(context, query, *cachedFieldInfo, words, needsScores(), pair);
  if (pair.term) {
    commonGramWeight = context.pool.make<TermQuery::Weight>(
        context, query, inputFlags, *cachedFieldInfo, *pair.term, FieldBm25{simScorer, normFreeScorer});
  }
}

std::vector<PhrasePrefixQuery::Expansion> PhrasePrefixQuery::expand(
    Context& context, MemPool& pool) const {
  std::vector<Expansion> expansions;
  CachedFieldInfo* fieldInfo = context.getCachedFieldInfo(field);
  if (fieldInfo == nullptr) return expansions;
  DictionaryBindings dictionaries;
  bool window = !limitFallback && (fieldInfo->staged()
#ifndef NDEBUG
      || verifyReadDeclarationsForTests
#endif
      );
  if (window) {
    std::string successor;
    dictionaries = context.bindDictionaryScan(*fieldInfo, {TermInterval::prefix(prefix, successor), {}});
  } else {
    context.bindDictionaries(*fieldInfo);
  }
  MultiTermBudget& budget = context.multiTermBudget();
  auto describe = [&] {
    return std::format("match_phrase_prefix '{}' on field '{}'", prefix, field);
  };

  // Each segment's dictionary is sorted, so only its first maxExpansions
  // matches can be among the merged first maxExpansions.
  MemPool scratch;
  std::vector<Expansion> found;
  bool admitted = limitFallback != nullptr;
  int64_t cap = admitted ? INT64_MAX : maxExpansions;
  for (size_t s = 0; s < context.numSegments(); s++) {
    auto* segFieldInfo = fieldInfo->segInfos.at(s);
    if (segFieldInfo == nullptr) continue;
    auto& postingsReader = context.topReader.segments()[s].postingsReader();
    TermsEnum te(scratch, postingsReader, *segFieldInfo, dictionaries.at(s));
    PrefixTermsEnum prefixEnum(te, prefix);
    // The operator limits bound the scan as it runs, not after a request's
    // max_expansions terms: visits are reported a slice at a time, and a
    // segment past the expansion cap rejects the query at once, since the
    // merged expansion below would exceed it too.
    int64_t unreported = 0;
    auto report = [&] {
      if (budget.scanAllowance() != nullptr && budget.charge(unreported) == 0) {
        budget.throwTermsExamined(describe());
      }
      unreported = 0;
    };
    for (int64_t n = 0; n < cap && prefixEnum.next(); n++) {
      if (!admitted && n == budget.maxExpansions()) budget.throwTooManyExpansions(describe());
      std::string_view term = prefixEnum.termView();
      char* bytes = scratch.alloc(term.size());
      std::copy(term.begin(), term.end(), bytes);
      found.push_back({{bytes, term.size()},
                       {(int64_t) te.docFreq(), (int64_t) te.totalTermFreq()}});
      if (!admitted && ++unreported == MultiTermBudget::SCAN_SLICE) report();
    }
    if (!admitted) report();
  }

  std::sort(found.begin(), found.end(),
            [](const Expansion& a, const Expansion& b) { return a.term < b.term; });
  for (const Expansion& expansion : found) {
    if (!expansions.empty() && expansions.back().term == expansion.term) {
      expansions.back().termStats.add(expansion.termStats);
      continue;
    }
    if ((int64_t) expansions.size() == cap) break;
    char* bytes = pool.alloc(expansion.term.size());
    std::copy(expansion.term.begin(), expansion.term.end(), bytes);
    expansions.push_back({{bytes, expansion.term.size()}, expansion.termStats});
  }
  if (!admitted) {
    if ((int32_t) expansions.size() > budget.maxExpansions()) budget.throwTooManyExpansions(describe());
    for (const Expansion& expansion : expansions) {
      if (!budget.chargePostings(expansion.termStats.docFreq)) budget.throwPostings(describe());
    }
  }
  return expansions;
}

PhrasePrefixQuery::Rewrite PhrasePrefixQuery::rewrite(Context& context) const {
  std::vector<Expansion> expansions = expand(context, context.pool);
  if (expansions.empty()) return {context.pool.make<MatchNoDocsQuery>(), {}};

  auto last = context.pool.make_span<std::string_view>(expansions.size());
  for (size_t i = 0; i < expansions.size(); i++) last[i] = expansions[i].term;

  if (terms.empty() && !anchors.any()) {
    // A lone prefix: the expansions share one slot's stats, as they would
    // as the last slot of a phrase.
    Similarity::TermStats slotStats = {};
    for (const Expansion& expansion : expansions) slotStats.add(expansion.termStats);
    CachedFieldInfo* fieldInfo = context.getCachedFieldInfo(field);
    slotStats.docFreq = std::min(slotStats.docFreq, fieldInfo->fieldStats.docsWithField);
    auto clauses = context.pool.make_span<Query*>(expansions.size());
    for (size_t i = 0; i < expansions.size(); i++) {
      clauses[i] = context.pool.make<TermQuery>(field, expansions[i].term, slotStats);
    }
    return {context.pool.make<BooleanQuery>(
        std::span<Query*>{}, clauses, std::span<Query*>{}, std::span<Query*>{}), last};
  }

  auto slots = context.pool.make_span<std::span<const std::string_view>>(terms.size() + 1);
  for (size_t i = 0; i < terms.size(); i++) slots[i] = terms.subspan(i, 1);
  slots[terms.size()] = last;
  return {context.pool.make<PhraseQuery>(context.pool, field, slots, positions, slop, anchors, endColumn), last};
}

Query* PhrasePrefixQuery::mergeOpenWords(MemPool& pool, std::span<Query*> leaves,
                                         std::span<const float> weights, float tie) {
  auto oneWord = [](const Query* query) {
    if (query->getKind() != QueryKind::PHRASE_PREFIX) return false;
    const auto& leaf = static_cast<const PhrasePrefixQuery&>(*query);
    return leaf.limitFallback && leaf.terms.empty();
  };
  if (!std::ranges::all_of(leaves, oneWord)) return nullptr;
  auto fields = pool.make_span<TypedWords::Field>(leaves.size());
  auto words = pool.make_span<TypedWords::Word>(leaves.size());
  auto exact = pool.make_span<Query*>(leaves.size());
  size_t groups = 0;
  for (size_t i = 0; i < leaves.size(); i++) {
    const auto& leaf = static_cast<const PhrasePrefixQuery&>(*leaves[i]);
    auto seen = words.first(groups);
    auto word = std::ranges::find(seen, leaf.prefix, &TypedWords::Word::form);
    int32_t group = (int32_t)(word - words.begin());
    if (word == seen.end()) {
      words[groups++] = {.form = leaf.prefix, .group = group, .unfinished = true};
    }
    fields[i] = {.name = leaf.field, .weight = weights[i], .group = group,
                 .prefixLengthWeight = leaf.prefixLengthWeight.value_or(TypedWords::Field::DEFAULT_PREFIX_LENGTH_WEIGHT)};
    exact[i] = weights[i] == 1.0f ? leaf.limitFallback : pool.make<BoostQuery>(leaf.limitFallback, weights[i]);
  }
  TypedWords typed{pool.make_span<TypedWords::Place>(1), fields, words.first(groups)};
  typed.rules.loosest = Reading::TYPED;
  typed.rules.replaceMissing = false;
  auto* word = pool.make<TypoQuery>(typed, tie, 0);
  auto* fallback = DisMaxQuery::make(pool, exact, tie);
  return pool.make<PhrasePrefixQuery>(*word, *fallback);
}

const PhrasePrefixQuery::Rewrite& PhrasePrefixQuery::logicalRewrite(Context& context) const {
  // Beyond a multi-term limit the word is searched as finished.
  auto finished = [&] {
    uncorrectedWords.fetch_add(1, std::memory_order_relaxed);
    return limitFallback;
  };
  return context.getOrCreateLogicalPlan<Rewrite>(*this, [&]() {
    if (!limitFallback) return context.pool.make<Rewrite>(rewrite(context));
    auto& reader = context.wholeReader();
    if (openWord) {
      const auto& word = static_cast<TypoQuery&>(*openWord);
      std::vector<PrefixFrequency> frequencies;
      for (const auto& target : word.getTyped().fields) {
        auto* query = context.pool.make<PrefixQuery>(target.name, word.getTyped().words[(size_t)target.group].form);
#ifndef NDEBUG
        if (context.logicalValidationActive()) query->validateLogical(context.planningContext());
#endif
        frequencies.push_back(query->declareFrequency(reader).withWholeDictionary());
      }
      return context.pool.make<Rewrite>(
          Rewrite{PrefixFrequency::collect(frequencies) ? openWord : finished(), {}});
    }
    auto* query = context.pool.make<PrefixQuery>(field, prefix);
#ifndef NDEBUG
    if (context.logicalValidationActive()) query->validateLogical(context.planningContext());
#endif
    std::array frequencies{query->declareFrequency(reader).withWholeDictionary()};
    if (!PrefixFrequency::collect(frequencies)) {
      return context.pool.make<Rewrite>(Rewrite{finished(), {}});
    }
    if (terms.empty()) {
      auto fields = context.pool.make_span<TypedWords::Field>(1);
      auto words = context.pool.make_span<TypedWords::Word>(1);
      fields.front() = {.name = field,
                        .prefixLengthWeight = prefixLengthWeight.value_or(TypedWords::Field::DEFAULT_PREFIX_LENGTH_WEIGHT)};
      words.front() = {.form = prefix, .unfinished = true};
      TypedWords typed{context.pool.make_span<TypedWords::Place>(1), fields, words};
      typed.rules.loosest = Reading::TYPED;
      typed.rules.replaceMissing = false;
      return context.pool.make<Rewrite>(Rewrite{context.pool.make<TypoQuery>(typed, 0.0f, 0), {}});
    }
    const auto& frequency = frequencies.front();
    return context.pool.make<Rewrite>(Rewrite{nullptr, {}, frequency.segments(), frequency.statistics().sum});
  });
}

Query::Weight* PhrasePrefixQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  const auto& plan = logicalRewrite(context);
  if (auto* rewritten = plan.query) {
    ReadEdge edge{ReadEdge::Role::CHILD, rewritten == limitFallback ? 1u : 0u};
#ifndef NDEBUG
    if (context.logicalValidationActive()) rewritten->validateLogical(context.planningContext(), multiplier);
    if (auto* verification = ReadVerification::active(); verification && rewritten != limitFallback && rewritten != openWord)
      verification->declareGeneratedChild(*rewritten, context.planningContext(), flags, multiplier, edge);
#endif
    return context.buildChildWeight(*this, *rewritten, flags, multiplier, edge);
  }
  auto* info = context.getCachedFieldInfo(field);
  if (!info) {
    auto* none = context.pool.make<MatchNoDocsQuery>();
#ifndef NDEBUG
    if (context.logicalValidationActive()) none->validateLogical(context.planningContext(), multiplier);
#endif
    return context.buildChildWeight(*this, *none, flags, multiplier);
  }
  return PrefixPair::phraseWeight(context, *this, *info, terms, positions, prefix,
                                  plan.frequencies, plan.prefixDocFreq, flags, multiplier);
}

FilteredTermsEnum* PrefixQuery::createFilteredEnum(MemPool& pool, TermsEnum& te) {
  return pool.make<PrefixTermsEnum>(te, prefix);
}

TermInterval PrefixQuery::dictionaryInterval(std::string& successor) const {
  return TermInterval::prefix(prefix, successor);
}

Query::Weight* RescoreQuery::createWeight(
    Context& context, int32_t flags, float multiplier) {
  return context.pool.make<RescoreQuery::Weight>(
      context, *this, flags, multiplier);
}

float Query::unscaleScoreFloor(float floor, double multiplier) {
  constexpr float infinity = std::numeric_limits<float>::infinity();
  // Only a positive multiplier keeps the order of scores. Others get no floor.
  if (!(multiplier > 0.0)) return -infinity;
  assert(std::isfinite(multiplier));
  if (multiplier == 1.0 || floor == -infinity || std::isnan(floor)) return floor;

  // Halfway between FLT_MAX and 2^128, where rounding starts to overflow.
  constexpr double overflow = 0x1.ffffffp127;
  float lower = std::nextafter(floor, -infinity);
  double boundary = floor == infinity ? overflow
      : lower == -infinity ? -overflow
      : ((double)floor + lower) * 0.5;
  float candidate = (float)(boundary / multiplier);
  auto reaches = [=](float value) { return (float)((double)value * multiplier) >= floor; };
  // Verify ties and overflow against the very same forward computation.
  while (!reaches(candidate)) candidate = std::nextafter(candidate, infinity);
  float previous = std::nextafter(candidate, -infinity);
  while (previous != candidate && reaches(previous)) {
    candidate = previous;
    previous = std::nextafter(candidate, -infinity);
  }
  return candidate;
}

float RescoreQuery::Scorer::score() {
  if (!cacheValid || cachedDoc != doc) {
    float childScore = needsChildScore ? child->score() : 0.0f;
    if (!fusedOutput(childScore, cachedOutput)) {
      auto result = expression->evalPoint(doc, childScore);
      cachedOutput = convertResult(result, multiplier, doc);
    }
    cachedDoc = doc;
    cacheValid = true;
  }
  return cachedOutput;
}

void RescoreQuery::throwConversionError(ConversionError error, int32_t doc) {
  switch (error) {
    case ConversionError::MISSING:
      throw RequestError(fmt::format(
          "rescore expression is missing for matched segment doc {}; use def() "
          "in the expression or exists() in the child query", doc));
    case ConversionError::EXPRESSION_RANGE:
      throw RequestError(fmt::format(
          "rescore expression result is outside the finite float score range at segment doc {}", doc));
    case ConversionError::OUTPUT_RANGE:
      throw RequestError(fmt::format(
          "rescore output is outside the finite float score range at segment doc {}", doc));
  }
  std::unreachable();
}


FilteredTermsEnum* TermInSetQuery::createFilteredEnum(MemPool& pool,
                                                      TermsEnum& te) {
  return pool.make<ExplicitTermsEnum>(te, terms);
}

Query::Weight* TermQuery::createWeight(Context& context, int32_t flags,
                                       float multiplier) {
  return context.pool.make<TermQuery::Weight>(context, *this, flags, multiplier);
}

BulkScorer* TermQuery::Weight::Supplier::buildBulk(
    MemPool& targetPool, const BulkPlan& plan) {
  using DirectTermScorer = TermQuery::Scorer;
  assert(plan.available == BulkAnswer::YES);
  assert(!plan.hasConstantCount());
  auto* scorer = dynamic_cast<DirectTermScorer*>(
      weight.createScorer(targetPool, segment));
  if (scorer == nullptr) {
    return nullptr;
  }
  return targetPool.make<TermQuery::TermBulkScorer>(targetPool, scorer, segment.maxDoc());
}

FilteredTermsEnum* TermRangeQuery::createFilteredEnum(MemPool& pool, TermsEnum& te) {
  return pool.make<RangeTermsEnum>(te, lower, includeLower, upper, includeUpper);
}

void TermQuery::visitImpl(QueryVisitor& visitor, Context&, float multiplier) const {
  visitor.term(field, term, checkedBoostProduct(multiplier, boost));
}

bool PhraseQuery::computeOverlapClasses(std::span<const std::span<const std::string_view>> slots,
                                        std::span<int32_t> classes) {
  assert(slots.size() == classes.size());
  for (size_t i = 0; i < slots.size(); i++) classes[i] = (int32_t)i;
  auto root = [&](int32_t i) {
    while (classes[(size_t)i] != i) i = classes[(size_t)i];
    return i;
  };
  bool any = false;
  for (size_t a = 0; a < slots.size(); a++) {
    for (size_t b = a + 1; b < slots.size(); b++) {
      bool shared = std::ranges::any_of(slots[a], [&](std::string_view term) {
        return std::ranges::find(slots[b], term) != slots[b].end();
      });
      if (!shared) continue;
      int32_t ra = root((int32_t)a);
      int32_t rb = root((int32_t)b);
      classes[(size_t)std::max(ra, rb)] = std::min(ra, rb);
      any = true;
    }
  }
  if (!any) {
    std::ranges::fill(classes, -1);
    return false;
  }
  std::vector<int32_t> members(slots.size(), 0);
  for (size_t i = 0; i < slots.size(); i++) {
    classes[i] = root((int32_t)i);
    members[(size_t)classes[i]]++;
  }
  for (auto& cls : classes) {
    if (members[(size_t)cls] < 2) cls = -1;
  }
  return true;
}

void PhraseQuery::visitImpl(QueryVisitor& visitor, Context&, float boost) const {
  if (anchors.any()) {
    if (slotTerms.empty()) visitor.markedPhrase(field, singleTermSlots(terms), positions, slop, anchors, boost);
    else visitor.markedPhrase(field, slotTerms, positions, slop, anchors, boost);
    return;
  }
  if (!slotTerms.empty()) {
    visitor.phrase(field, slotTerms, positions, slop, boost);
    return;
  }
  visitor.phrase(field, singleTermSlots(terms), positions, slop, boost);
}

void PhrasePrefixQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  const auto& rewritten = logicalRewrite(context);
  if (!anchors.any() && terms.empty() && !rewritten.prefixTerms.empty()) {
    visitor.phrase(field, std::span(&rewritten.prefixTerms, 1), positions, slop, boost);
    return;
  }
  if (rewritten.query) {
    rewritten.query->visit(visitor, context, boost);
  } else {
    auto expansions = expand(context, context.pool);
    if (expansions.empty()) return;
    std::vector<std::string_view> last;
    last.reserve(expansions.size());
    for (const auto& expansion : expansions) last.push_back(expansion.term);
    std::vector<std::span<const std::string_view>> slots;
    slots.reserve(terms.size() + 1);
    for (size_t i = 0; i < terms.size(); i++) slots.push_back(terms.subspan(i, 1));
    slots.push_back(last);
    visitor.phrase(field, slots, positions, 0, boost);
  }
}

void BooleanQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  auto visitClauses = [&](std::span<Query*> clauses, QueryVisitor::Occur occur, float multiplier) {
    if (clauses.empty()) return;
    if (auto* childVisitor = visitor.sub(occur, *this)) {
      for (const auto* clause : clauses) clause->visit(*childVisitor, context, multiplier);
    }
  };
  visitClauses(mandatory, QueryVisitor::Occur::MUST, boost);
  visitClauses(optional, QueryVisitor::Occur::SHOULD, boost);
  visitClauses(filter, QueryVisitor::Occur::FILTER, 1.0f);
  visitClauses(prohibited, QueryVisitor::Occur::MUST_NOT, 1.0f);
}

void BoostQuery::visitImpl(QueryVisitor& visitor, Context& context, float multiplier) const {
  child->visit(visitor, context, checkedBoostProduct(multiplier, boost));
}

void ConstantScoreQuery::visitImpl(QueryVisitor& visitor, Context& context, float) const {
  if (auto* childVisitor = visitor.sub(QueryVisitor::Occur::FILTER, *this)) {
    child->visit(*childVisitor, context, 1.0f);
  }
}

void DisMaxQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  if (auto* childVisitor = visitor.sub(QueryVisitor::Occur::SHOULD, *this)) {
    for (const auto* disjunct : disjuncts) disjunct->visit(*childVisitor, context, boost);
  }
}

void ForcePrepareQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  child->visit(visitor, context, boost);
}

void RescoreQuery::visitImpl(QueryVisitor& visitor, Context& context, float) const {
  // The value expression can transform scores arbitrarily. Report the matching
  // child's terms with its own scoring multiplier, as used by execution.
  child->visit(visitor, context, 1.0f);
}

void MinScoreQuery::visitImpl(QueryVisitor& visitor, Context& context, float) const {
  child->visit(visitor, context, 1.0f);
}

void CombinedFieldQuery::visitImpl(QueryVisitor& visitor, Context&, float boost) const {
  for (const auto& term : terms) {
    visitor.term(fields[term.field], term.text,
        checkedBoostProduct(boost, weights[term.field] * term.weight));
  }
}

void FuzzyQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  logicalRewrite(context).visit(visitor, context, boost);
}

void PrefixQuery::visitImpl(QueryVisitor& visitor, Context&, float boost) const {
  visitor.pattern(field, *this, boost, *this);
}

void AutomatonQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  // Show the representation execution uses. Inspection must not cause an
  // unscored multi-term filter to switch to the scored case-variant rewrite.
  if (hasScoredRewrite()) {
    if (const auto* rewritten = MultiTermQuery::Weight::sharedRewrite(context, *this)) {
      rewritten->visit(visitor, context, boost);
      return;
    }
  }
  visitor.pattern(field, *this, boost, *this);
}

void TermInSetQuery::visitImpl(QueryVisitor& visitor, Context&, float boost) const {
  for (auto term : terms) visitor.term(field, term, boost);
}

// ALL and NONE have a complete, empty term picture.
void AllQuery::visitImpl(QueryVisitor&, Context&, float) const {}
void MatchNoDocsQuery::visitImpl(QueryVisitor&, Context&, float) const {}

} // namespace luxir
