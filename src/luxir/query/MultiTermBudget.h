// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <string_view>

#include "luxir/util/ApiError.h"
#include "luxir/reader/ScanAllowance.h"

namespace luxir {

// Server-side guards on term-dictionary expansion (prefix, wildcard, regex,
// string range, fuzzy). A multi-term query's cost grows with the field's
// dictionary, not with the request, so one short pattern on a
// high-cardinality field can hold a core for as long as the scan runs. These
// limits are operator opt-ins, all off by default. A request cannot raise or
// disable an operator limit; zero means unlimited.
struct MultiTermLimits {
  // Terms one segment of one query may expand to before the request is
  // rejected. For a prefix with max_expansions, this counts the selected
  // terms. Counts per segment, so a merge can change whether a query passes.
  int32_t maxExpansions = 0;
  // Dictionary terms all multi-term and fuzzy scans of one request may visit,
  // matching or not. Opt in to bound even a zero-hit `*x*` scan.
  int64_t maxTermsExamined = 0;
  // Estimate: summed docFreq of selected terms, not decoded postings.
  // Fuzzy scored rewrites do not count toward this limit.
  int64_t maxPostings = 0;

  bool limited() const noexcept { return maxExpansions > 0 || maxTermsExamined > 0 || maxPostings > 0; }
};

// Dictionary work allowance shared by every multi-term query in one request,
// across planning contexts, weights, and segments. A list that tries again gets
// back what its last round has charged, and a menu has an allowance of its own,
// from zero for planning and again for its values. Charges are
// atomic and report work after use. The outcome depends only on the total,
// not scheduling; work can pass a limit by at most one slice per concurrent scan.
class MultiTermBudget : public ScanAllowance {
  MultiTermLimits limits;
  // The budget that has the limits when this one is a share of it.
  MultiTermBudget* whole;
  std::string_view op;
  std::atomic<int64_t> examined{0};
  std::atomic<int64_t> postings{0};

public:
  explicit MultiTermBudget(MultiTermLimits limits = {}, MultiTermBudget* whole = nullptr,
                           std::string_view op = {})
      : limits(limits), whole(whole), op(op) {}

  bool isShare() const noexcept { return whole != nullptr; }

  const MultiTermLimits& getLimits() const noexcept { return limits; }

  // The per-segment cap on expanded terms, after any top-term selection.
  int32_t maxExpansions() const noexcept {
    return limits.maxExpansions > 0 ? limits.maxExpansions
                                    : std::numeric_limits<int32_t>::max();
  }

  int64_t termsExamined() const noexcept {
    return examined.load(std::memory_order_relaxed);
  }

  int64_t postingsCharged() const noexcept {
    return postings.load(std::memory_order_relaxed);
  }

  // A share tracks its own charges for refunding. Admission uses the balance
  // of the budget that enforces the request's limits.
  int64_t remainingTerms() const noexcept {
    if (whole) return whole->remainingTerms();
    return limits.maxTermsExamined > 0 ? std::max<int64_t>(0, limits.maxTermsExamined - termsExamined())
                                      : std::numeric_limits<int64_t>::max();
  }

  int64_t remainingPostings() const noexcept {
    if (whole) return whole->remainingPostings();
    return limits.maxPostings > 0 ? std::max<int64_t>(0, limits.maxPostings - postingsCharged())
                                  : std::numeric_limits<int64_t>::max();
  }

  // Work can pass the limit by at most one slice per concurrent scan.
  // A future deadline/cancel poll gets a ~50 us interval.
  static constexpr int64_t SCAN_SLICE = 4096;

  ScanAllowance* scanAllowance() { return limits.maxTermsExamined > 0 ? this : nullptr; }

  int64_t charge(int64_t visited) override {
    int64_t total = examined.fetch_add(visited, std::memory_order_relaxed) + visited;
    if (whole) return whole->charge(visited);
    if (total > limits.maxTermsExamined) return 0;
    // Avoid overflow when the configured limit is INT64_MAX.
    return std::min(SCAN_SLICE - 1, limits.maxTermsExamined - total) + 1;
  }

  static constexpr int64_t POSTINGS_SLICE = 1 << 20;

  [[nodiscard]] bool chargePostings(int64_t count) {
    int64_t total = postings.fetch_add(count, std::memory_order_relaxed) + count;
    if (whole) return whole->chargePostings(count);
    return limits.maxPostings <= 0 || total <= limits.maxPostings;
  }

  // A refused speculative scan leaves the allowance available to the original reading.
  void refundExamined(int64_t count) noexcept {
    examined.fetch_sub(count, std::memory_order_relaxed);
    if (whole) whole->refundExamined(count);
  }

  // Start the next use at zero and give any shared charges back.
  void refund() noexcept {
    int64_t terms = examined.exchange(0, std::memory_order_relaxed);
    int64_t docs = postings.exchange(0, std::memory_order_relaxed);
    if (whole) {
      whole->examined.fetch_sub(terms, std::memory_order_relaxed);
      whole->postings.fetch_sub(docs, std::memory_order_relaxed);
    }
  }

  static bool isLimit(const ResourceExhaustedError& error) {
    return error.code == "too_many_terms_examined" || error.code == "too_many_expansions"
        || error.code == "too_many_expansion_postings";
  }

  std::string describe(std::string_view what) const {
    return op.empty() ? std::string(what) : std::format("op '{}': {}", op, what);
  }

  [[noreturn]] void throwTermsExamined(std::string_view what) const {
    throw ResourceExhaustedError(
        std::format("{} visits too many dictionary terms: the request may "
                    "examine at most {} terms across all prefix, wildcard, "
                    "regex, range, and fuzzy expansions; use a longer literal "
                    "prefix or a narrower pattern",
                    describe(what), limits.maxTermsExamined),
        "too_many_terms_examined");
  }

  [[noreturn]] void throwPostings(std::string_view what) const {
    throw ResourceExhaustedError(
        std::format("{} exceeds the postings estimate limit of {}: summed docFreq "
                    "of selected terms across all multi-term expansions",
                    describe(what), limits.maxPostings),
        "too_many_expansion_postings");
  }

  [[noreturn]] void throwTooManyExpansions(std::string_view what) const {
    throw ResourceExhaustedError(
        std::format("{} matches more than {} terms in one segment; narrow the "
                    "pattern, or give a prefix query max_expansions of at most {} "
                    "to keep only its most frequent terms",
                    describe(what), maxExpansions(), maxExpansions()),
        "too_many_expansions");
  }
};

} // namespace luxir
