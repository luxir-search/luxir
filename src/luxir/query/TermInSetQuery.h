// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <format>
#include <span>
#include <string>
#include <string_view>

#include "MultiTermQuery.h"

namespace luxir {

// Constant-score membership in an explicit sorted unique indexed-term set.
// The provided bytes are already field-native and are never analyzed or
// normalized here.
class TermInSetQuery final : public MultiTermQuery {
  std::span<const std::string_view> terms;

public:
  TermInSetQuery(std::string_view field,
                 std::span<const std::string_view> terms)
    : MultiTermQuery(QueryKind::TERM_IN_SET, field), terms(terms) {}

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const TermInSetQuery&>(other);
    return field == rhs.field && terms.size() == rhs.terms.size()
        && std::equal(terms.begin(), terms.end(), rhs.terms.begin());
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), field);
    return mixSampledSequence(
        value, terms,
        [](uint64_t seed, std::string_view term) {
          return mixHash(seed, term);
        });
  }

  std::span<const std::string_view> getTerms() const { return terms; }

  MatchState mayMatch(const CatalogSummaryView& view) const override {
    if (terms.empty()) return MatchState::UNKNOWN;
    for (std::string_view term : terms) {
      if (proof::termMatch(view, field, term) != MatchState::EMPTY) return MatchState::UNKNOWN;
    }
    return MatchState::EMPTY;
  }

  bool capsExpansions() const override { return false; }

  // Past this many terms a set walks its dictionary on demand. Binding saves
  // the walk's dependent reads but costs a lookup per term in each segment:
  // over 64 cold segments at 1 ms per read it stops winning between 4K and 8K
  // terms (BM_TermSetLookup).
  static constexpr size_t MAX_DECLARED_TERMS = 4096;
  // Benchmarks compare the two paths by moving the cap.
  static inline size_t maxDeclaredTermsForTests = MAX_DECLARED_TERMS;

  std::span<const std::string_view> declaredTerms() const override {
    return terms.size() <= maxDeclaredTermsForTests ? terms : std::span<const std::string_view>();
  }

  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;

  std::string describe() const override {
    return std::format("terms query of {} terms on field '{}'",
                       terms.size(), field);
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    unused(ctx);
    out.appendString(field);
    out.appendSize(terms.size());
    for (std::string_view term : terms) out.appendTerm(term);
    return FilterKeyScope::SEGMENT_STABLE;
  }

  FilteredTermsEnum* createFilteredEnum(MemPool& pool,
                                        TermsEnum& te) override;

  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;
};

} // namespace luxir
