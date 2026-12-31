// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstring>
#include <format>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "FittedTerms.h"
#include "DigitEdits.h"
#include "MatchNoDocsQuery.h"
#include "Query.h"
#include "SimilarTerms.h"
#include "TermQuery.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/search/TermHeadsCache.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/MemPool.h"
#include "CatalogPredicates.h"

namespace luxir {

// How the expanded terms become the query that runs (Elasticsearch `rewrite`).
enum class FuzzyRewrite : uint8_t {
  // Disjunction of the closest terms sharing one blended TermStats (default).
  TOP_TERMS_BLENDED_FREQS,
  // Disjunction of the closest terms, each scored with its own stats.
  TOP_TERMS,
  // Disjunction of the closest terms, each a constant of boost * similarity.
  TOP_TERMS_BOOST,
  // Every term within the distance as one constant-score union: no closest-N
  // selection.
  CONSTANT_SCORE,
};

// Fuzzy term query over Levenshtein distance in code points, an adjacent
// transposition counting as one edit unless disabled (Damerau / optimal string
// alignment, as in Lucene and Elasticsearch). The top-terms rewrites run a
// capped disjunction over the closest expanded terms (Lucene-style
// maxExpansions, default 50); CONSTANT_SCORE keeps every term, within the
// operator's multi-term limits. The match set is one property of the query -
// identical across scored, count-only, and filter use. Whether the rewritten
// clauses score is decided by the request's NEED_SCORES flag alone.
class FuzzyQuery final : public Query {
public:
  struct Nearest {
    bool protectDigits = false;
    bool protectFirst = false;

    bool operator==(const Nearest&) const = default;
  };

  struct NearestMatch {
    std::string_view term;
    size_t segment;
    int edits;
    int32_t docFreq;
  };

private:
  std::string_view field;
  float boost;
  std::string_view term;
  int maxEdits;
  int prefixLength;   // code points, clamped to the term's
  int maxExpansions;  // 0/unset means DEFAULT_MAX_EXPANSIONS
  bool transpositions;
  FuzzyRewrite rewrite;
  int rewriteSize;    // top-terms modes: a further cap; 0/unset means none
  // The field's long-term policy when edits can reach a fitted (hashed or
  // truncated) long value, whose discarded bytes distance cannot see;
  // nullopt means no warning applies.
  std::optional<TermPolicy> fittedPolicy;
  std::optional<Nearest> nearest;

  struct ExpansionCandidate {
    std::string_view term;
    float damp = 1.0f;
    Similarity::TermStats termStats = {};
  };

  // Copy term bytes into `dst` so they outlive the expansion's scratch pool.
  static std::string_view copyTerm(MemPool& dst, std::string_view t) {
    if (t.empty()) return {};
    char* d = dst.alloc(t.size());
    memcpy(d, t.data(), t.size());
    return {d, t.size()};
  }

  static bool betterExpansion(const ExpansionCandidate& a, const ExpansionCandidate& b) {
    if (a.damp != b.damp) return a.damp > b.damp;
    return a.term < b.term;
  }

  // Explicit maxExpansions pins the cap; unset adopts the Lucene-compatible
  // default rather than complete matching, so an expansion set that outgrows
  // the corpus never silently changes query cost.
  int expansionLimit() const {
    if (rewrite == FuzzyRewrite::CONSTANT_SCORE) return std::numeric_limits<int>::max();
    int limit = maxExpansions > 0 ? maxExpansions : DEFAULT_MAX_EXPANSIONS;
    return rewriteSize > 0 ? std::min(limit, rewriteSize) : limit;
  }

public:
  bool recoverableAsPredicate() const noexcept override { return true; }

  // Default expansion cap when max_expansions is unset (Lucene parity).
  static constexpr int DEFAULT_MAX_EXPANSIONS = 50;

  FuzzyQuery(std::string_view field, std::string_view term, int maxEdits,
             int prefixLength = 0, int maxExpansions = 0, float boost = 1.0f,
             std::optional<TermPolicy> fittedPolicy = std::nullopt,
             bool transpositions = true,
             FuzzyRewrite rewrite = FuzzyRewrite::TOP_TERMS_BLENDED_FREQS,
             int rewriteSize = 0, std::optional<Nearest> nearest = {})
    : Query(QueryKind::FUZZY), field(field), boost(boost), term(term),
      maxEdits(maxEdits),
      prefixLength(std::min(prefixLength, fuzzy_units::count(term))),
      maxExpansions(maxExpansions), transpositions(transpositions), rewrite(rewrite),
      rewriteSize(rewriteSize), fittedPolicy(fittedPolicy), nearest(nearest) {}

  FuzzyQuery(std::string_view field, std::string_view term, int maxEdits, Nearest nearest)
    : FuzzyQuery(field, term, maxEdits, 0, 0, 1.0f, std::nullopt, true,
                 FuzzyRewrite::CONSTANT_SCORE, 0, nearest) {}

  void visitNearest(Context& context, std::function_ref<void(const NearestMatch&)> visit) const;

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const FuzzyQuery&>(other);
    return field == rhs.field && term == rhs.term
        && maxEdits == rhs.maxEdits && prefixLength == rhs.prefixLength
        && maxExpansions == rhs.maxExpansions
        && transpositions == rhs.transpositions && rewrite == rhs.rewrite
        && rewriteSize == rhs.rewriteSize && nearest == rhs.nearest
        && std::bit_cast<uint32_t>(boost)
            == std::bit_cast<uint32_t>(rhs.boost);
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), field);
    value = mixHash(value, term);
    value = mixHash(value, maxEdits);
    value = mixHash(value, prefixLength);
    value = mixHash(value, maxExpansions);
    value = mixHash(value, (int)transpositions);
    value = mixHash(value, (int)rewrite);
    value = mixHash(value, rewriteSize);
    if (nearest) {
      value = mixHash(value, nearest->protectDigits);
      value = mixHash(value, nearest->protectFirst);
    }
    return mixHash(value, std::bit_cast<uint32_t>(boost));
  }

  std::string_view getField() const { return field; }
  float getBoost() const { return boost; }
  std::string_view getTerm() const { return term; }
  int getMaxEdits() const { return maxEdits; }
  int getPrefixLength() const { return prefixLength; }
  int getMaxExpansions() const { return maxExpansions; }
  bool getTranspositions() const { return transpositions; }
  FuzzyRewrite getRewrite() const { return rewrite; }
  int getRewriteSize() const { return rewriteSize; }

  void validateLogicalImpl(
      PlanningContext& context, float multiplier = 1.0f) const override {
    checkedBoostProduct(multiplier, boost);
    if (!fittedPolicy) return;
    warnIfFittedTermsReachable(context, field, *fittedPolicy, [] { return true; });
  }

  // Expansions are unknown without the dictionary, but all start with the
  // exact prefix.
  MatchState mayMatch(const CatalogSummaryView& view) const override {
    return proof::prefixMatch(view, field, term.substr(0, fuzzy_units::prefixBytes(term, prefixLength)));
  }

  // Scoring-only choices (the top-terms flavors) stay out of the key; what
  // decides membership goes in.
  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext&) const override {
    out.appendKind(kind);
    out.appendString(field);
    out.appendTerm(term);
    out.appendInt32(maxEdits);
    out.appendInt32(prefixLength);
    out.appendInt32(transpositions ? 1 : 0);
    out.appendInt32(expansionLimit());
    out.appendBool(nearest.has_value());
    if (nearest) {
      out.appendBool(nearest->protectDigits);
      out.appendBool(nearest->protectFirst);
    }
    return FilterKeyScope::CORE_STABLE;
  }

private:
  std::string describe() const {
    return std::format("fuzzy query '{}' on field '{}'", term, field);
  }

  template <typename Visit>
  void scanMatches(Context& context, MemPool& scratch, CachedFieldInfo& cachedFieldInfo,
                   std::span<const SimilarPattern> patterns, Visit&& visit) const {
    MultiTermBudget& budget = context.multiTermBudget();
    size_t nSegs = context.numSegments();
    for (size_t s = 0; s < nSegs; s++) {
      pollReadRequest();
      auto* fieldInfo = cachedFieldInfo.segInfos.at(s);
      if (fieldInfo == nullptr) continue;
      auto& segment = context.topReader.segments()[s];
      int64_t expanded = 0;
      for (const auto& pattern : patterns) {
        TermsEnum te(scratch, segment.postingsReader(), *fieldInfo);
        auto table = pattern.ignoresCase() ? TermHeadsSearch::Found{}
            : context.termHeads().find(context.topReader, segment, *fieldInfo, te, pattern);
        if (!visitSimilar(scratch, te, table.get(), pattern, budget.scanAllowance(), [&](const SimilarRange& range) {
              visit(te, pattern, range, s, expanded);
            })) budget.throwTermsExamined(describe());
      }
    }
  }

  std::vector<ExpansionCandidate> collectCandidates(Context& context, MemPool& scratch,
                                                     CachedFieldInfo& cachedFieldInfo) const {
    assert(!nearest);
    SimilarPattern pattern(term, maxEdits, false, transpositions, prefixLength);
    SimilarTerms similar(scratch);
    // CONSTANT_SCORE has no cap of its own, so it answers to the operator's
    // expansion limits as the other unselective expansions do.
    bool allTerms = rewrite == FuzzyRewrite::CONSTANT_SCORE;
    auto& budget = context.multiTermBudget();
    scanMatches(context, scratch, cachedFieldInfo, std::span(&pattern, 1),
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

  void truncateCandidates(std::vector<ExpansionCandidate>& candidates) const {
    int matched = (int)candidates.size();
    int limit = expansionLimit();

    if (matched > limit) {
      std::partial_sort(candidates.begin(), candidates.begin() + limit, candidates.end(),
                        betterExpansion);
      candidates.resize((size_t)limit);
    } else {
      std::sort(candidates.begin(), candidates.end(), betterExpansion);
    }
  }

  // TOP_TERMS_BLENDED_FREQS shares one blended TermStats across every kept
  // clause: docFreq/ttf = max across the kept expanded terms (each already
  // summed across segments during collection). Per-term IDF would invert
  // relevance for on-by-default typo handling because misspellings are rare;
  // blending makes edit-distance damp the intended separator. TOP_TERMS opts
  // into exactly that per-term IDF. (Stats and damped boosts only matter when
  // the request needs scores; the clause set is the same either way.)
  Query& logicalRewrite(Context& context) const;
  Query* rewriteToDisjunction(Context& context) const;

public:
  // The expansion set is selected here, independent of `flags`: NEED_SCORES
  // decides only whether the kept clauses score, never which docs match.
  Query::Weight* createWeight(Context& context, int32_t flags,
                              float multiplier = 1.0f) override;

  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;
  void declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                    float multiplier) const override;
};

} // namespace luxir
