// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <format>
#include <optional>
#include <string>
#include <string_view>

#include "FittedTerms.h"
#include "MultiTermQuery.h"
#include "luxir/reader/DfaIntersectEnum.h"
#include "luxir/util/automaton/ByteDfa.h"

namespace luxir {

class ExactTermTermsEnum final : public ScanTermsEnum {
  std::string_view term;

protected:
  bool seekStart() override { return te.seekCeil(term); }
  Status accept() override { return termView() == term ? Status::ACCEPT : Status::END; }

public:
  ExactTermTermsEnum(TermsEnum& te, std::string_view term) : ScanTermsEnum(te), term(term) {}
};

class AutomatonQuery final : public MultiTermQuery, public TermPredicate {
public:
  enum class Kind { WILDCARD, REGEX, MATCH, PREFIX };

private:
  // Kind distinguishes normalized literals from patterns that fold during
  // compilation. Both kind and case alternation affect the accepted language.
  Kind automatonKind;
  bool caseInsensitive;
  std::string_view pattern;
  automaton::ByteDfaView dfa;
  automaton::ByteDfaKind classification;
  std::string_view exactOrPrefix;
  DfaScanPlan scanPlan;
  // The field's long-term policy for a general pattern on a field that can
  // hold fitted (hashed or truncated) long values, whose discarded bytes the
  // pattern cannot see; nullopt means no warning applies.
  std::optional<TermPolicy> fittedPolicy;

public:
  AutomatonQuery(std::string_view field, Kind kind, bool caseInsensitive, std::string_view pattern,
                 automaton::ByteDfaView dfa, automaton::ByteDfaKind classification,
                 std::string_view exactOrPrefix, DfaScanPlan scanPlan,
                 std::optional<TermPolicy> fittedPolicy = std::nullopt, int32_t maxExpansions = 0)
      : MultiTermQuery(QueryKind::AUTOMATON, field, maxExpansions), automatonKind(kind),
        caseInsensitive(caseInsensitive), pattern(pattern), dfa(dfa),
        classification(classification), exactOrPrefix(exactOrPrefix),
        scanPlan(scanPlan), fittedPolicy(fittedPolicy) {}

  bool hasScoredRewrite() const { return automatonKind == Kind::MATCH && caseInsensitive; }
  bool hasAlternateCase() const { return hasScoredRewrite() && classification == automaton::ByteDfaKind::NORMAL; }
  bool accepts(std::string_view term) const override { return dfa.matches(term); }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const AutomatonQuery&>(other);
    return automatonKind == rhs.automatonKind && caseInsensitive == rhs.caseInsensitive
        && field == rhs.field && pattern == rhs.pattern
        && maxExpansions == rhs.maxExpansions;
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), automatonKind);
    value = mixHash(value, caseInsensitive);
    value = mixHash(value, field);
    value = mixHash(value, pattern);
    return maxExpansions > 0 ? mixHash(value, maxExpansions) : value;
  }

  std::string describe() const override {
    std::string_view label;
    switch (automatonKind) {
      case Kind::WILDCARD: label = "wildcard"; break;
      case Kind::REGEX: label = "regex"; break;
      case Kind::MATCH: label = "match"; break;
      case Kind::PREFIX: label = "prefix"; break;
    }
    return std::format("{} query '{}' on field '{}'", label, pattern, field);
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    out.appendByte((uint8_t)automatonKind);
    out.appendByte((uint8_t)caseInsensitive);
    out.appendString(field);
    // A general pattern is not fitted to the term length a one-byte prefix holds.
    out.appendString(pattern);
    out.appendInt32(maxExpansions);
    unused(ctx);
    return FilterKeyScope::SEGMENT_STABLE;
  }

  // The literal every match starts with, or the only term that matches.
  MatchState mayMatch(const CatalogSummaryView& view) const override {
    if (classification == automaton::ByteDfaKind::SINGLE) return proof::termMatch(view, field, exactOrPrefix);
    return proof::prefixMatch(view, field,
                              classification == automaton::ByteDfaKind::NORMAL ? scanPlan.prefix : exactOrPrefix);
  }

  static constexpr float CASE_ALTERNATE_WEIGHT = 0.9f;

  Query::Weight* createWeight(Context& context, int32_t flags,
                              float multiplier = 1.0f) override;

  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;

  FilteredTermsEnum* createFilteredEnum(MemPool& pool, TermsEnum& te) override;
  TermInterval dictionaryInterval(std::string& successor) const override;
  const AutomatonQuery* dictionaryCover() const override {
    if (classification == automaton::ByteDfaKind::NORMAL && scanPlan.prefix.empty()
        && scanPlan.commonSuffix.empty() && !dfa.allStatesLiveOnAllBytes()) return this;
    return nullptr;
  }
  automaton::ByteDfaView dictionaryDfa() const { return dfa; }
  void declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags, float multiplier) const override;
  bool scansDictionary() const override { return true; }

  const DfaScanPlan& getScanPlan() const { return scanPlan; }

protected:
  // A scored case_insensitive match: the union of indexed case variants.
  Query* rewriteCaseVariants(Context& context);

  void validateLogicalImpl(PlanningContext& context, float multiplier) const override {
    checkedBoostProduct(multiplier, 1.0f);
    if (!fittedPolicy) return;
    warnIfFittedTermsReachable(context, field, *fittedPolicy, [&] {
      return dfa.maxAcceptedLength() >= (int32_t)PackedTerm::MIN_FITTED_LEN;
    });
  }
};

} // namespace luxir
