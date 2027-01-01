// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>
#include <string>
#include <string_view>
#include <utility>

#include "FuzzySeekEnum.h"
#include "ScanAllowance.h"
#include "SimilarPattern.h"
#include "TermHeads.h"
#include "TermsEnum.h"
#include "luxir/util/MemPool.h"

namespace luxir {

// Consecutive terms of one dictionary, [lo, hi), at one distance from a pattern.
struct SimilarRange {
  int64_t lo;
  int64_t hi;
  int edits;

  bool operator==(const SimilarRange&) const = default;
};

namespace similar {

inline bool allowed(ScanAllowance* allowance, int64_t terms) {
  return allowance == nullptr || allowance->charge(terms) != 0;
}

// Seeks to the first term after all that begin with `prefix`.
inline bool seekPast(TermsEnum& te, std::string_view prefix) {
  std::string after(prefix);
  while (!after.empty() && (uint8_t)after.back() == 0xff) after.pop_back();
  if (after.empty()) return false;
  after.back()++;
  return te.seekCeil(after);
}

// The terms that begin with `prefix`, [first, second). Moves `te`.
inline std::pair<int64_t, int64_t> termsWith(TermsEnum& te, std::string_view prefix) {
  if (!te.seekCeil(prefix)) return {};
  int64_t lo = te.ord();
  return {lo, seekPast(te, prefix) ? te.ord() : te.numTerms()};
}

// The terms that begin with the text, which are one range.
template <class Visit>
bool visitExactBeginning(TermsEnum& te, const SimilarPattern& pattern, ScanAllowance* allowance, Visit&& visit) {
  std::string_view text = pattern.getText();
  auto [lo, hi] = termsWith(te, text);
  if (lo == hi) return true;
  if (!allowed(allowance, hi - lo)) return false;
  auto units = pattern.units();
  if (units.empty() || !(units.back() & fuzzy_units::INVALID_UNIT)) {
    visit(SimilarRange{lo, hi, 0});
    return true;
  }
  // The text may end inside a code point. A term that completes it begins
  // with the same bytes but not with the same units.
  for (int64_t ord = lo; ord < hi; ord++) {
    te.seekOrd(ord);
    if (pattern.edits((std::string_view)te.term())) visit(SimilarRange{ord, ord + 1, 0});
  }
  return true;
}

// Terms of one head to read one after another. In a longer run the walk's
// seeks pay for themselves.
inline constexpr int64_t READ_RUN = 32;

// Charges what a table's search does in the unit of a walk, the terms it lands
// on. In the time of one of its seeks, a search with a table takes some steps: it
// reads a consecutive term in each, or compares a register of heads, or four of
// them with one edit. A term that matches is charged in full, as there is more to
// do with it.
class Steps {
  static constexpr int64_t OF_A_SEEK = 4;
  ScanAllowance* allowance;
  int64_t taken = OF_A_SEEK;  // Not charged yet. A search takes a seek at least.

public:
  explicit Steps(ScanAllowance* allowance) : allowance(allowance) {}
  bool take(int64_t steps, int64_t matches = 0) {
    taken += steps;
    int64_t terms = matches + taken / OF_A_SEEK;
    taken %= OF_A_SEEK;
    return terms == 0 || allowed(allowance, terms);
  }
};

// The matches among the terms [lo, hi), which are all the terms of one head.
template <class Visit>
bool visitRun(TermsEnum& te, const SimilarPattern& pattern, ScanAllowance* allowance, Steps& steps,
              int64_t lo, int64_t hi, Visit&& visit) {
  te.seekOrd(lo);
  while (hi - lo > READ_RUN) {
    // Heads are equal by code, so a run can hold several beginnings.
    auto term = (std::string_view)te.term();
    if (fuzzy_units::count(term) < heads::UNITS) break;
    std::string beginning(term.substr(0, fuzzy_units::prefixBytes(term, heads::UNITS)));
    MemPool pool;
    FuzzySeekEnum walk(pool, te, pattern, beginning);
    walk.setAllowance(allowance);
    while (walk.next()) {
      // Bytes that end inside a code point also begin terms of other heads.
      if (te.ord() >= lo && te.ord() < hi) visit(SimilarRange{te.ord(), te.ord() + 1, walk.currentEdits()});
    }
    if (walk.stoppedAtVisitLimit()) return false;
    if (!seekPast(te, beginning)) return true;
    lo = te.ord();
  }
  if (lo >= hi) return true;
  int64_t read = hi - lo;
  int64_t matches = 0;
  for (;;) {
    if (auto edits = pattern.edits((std::string_view)te.term())) {
      visit(SimilarRange{lo, lo + 1, *edits});
      matches++;
    }
    if (++lo == hi) break;
    te.nextTerm();
  }
  return steps.take(read - matches, matches);
}

template <class Visit>
bool visitHeads(TermsEnum& te, const TermHeads& table, const SimilarPattern& pattern,
                ScanAllowance* allowance, Visit&& visit) {
  heads::Ranges found;
  uint64_t compared = table.find(pattern, found);
  Steps steps(allowance);
  if (!steps.take((int64_t)(compared / heads::CHUNK / (pattern.maxEdits() > 1 ? 1 : 4)))) return false;
  TermHeads::Ordinals ordinals(table);
  for (const heads::Range& range : found.all()) {
    int64_t lo = ordinals.firstTerm(range.lo);
    if (range.edits != heads::Range::UNKNOWN) {
      int64_t hi = ordinals.firstTerm(range.hi);
      if (!allowed(allowance, hi - lo)) return false;
      visit(SimilarRange{lo, hi, range.edits});
      continue;
    }
    for (uint32_t head = range.lo; head < range.hi;) {
      int64_t hi = ordinals.firstTerm(++head);
      if (!visitRun(te, pattern, allowance, steps, lo, hi, visit)) return false;
      lo = hi;
    }
  }
  return true;
}

} // namespace similar

// Calls visit(SimilarRange) for the terms of one dictionary within a pattern's
// distance, in ordinal order and without overlap. visit may move `te` to any
// term of its range (seekOrd costs nothing when `te` is already there).
//
// `table` is the dictionary's TermHeads, or null when it has none now or few
// terms begin with the pattern's exact lead (see TermHeadsSearch): then,
// and when a table does not help with the pattern, this walks the dictionary.
// The terms are the same.
//
// The allowance is charged for each term that matches or that a walk lands on,
// matching or not, and with a table for the work that takes as long (Steps). As
// a rule that is far less. Where a walk lands on few terms it can be a few times
// as much, plus one for some hundred heads. A word without edits is walked to
// under an allowance, so that it is charged as with edits. Returns false when the
// allowance ended the scan, so terms may be missing.
template <class Visit>
bool visitSimilar(MemPool& pool, TermsEnum& te, const TermHeads* table, const SimilarPattern& pattern,
                  ScanAllowance* allowance, Visit&& visit) {
  if (te.numTerms() == 0) return true;
  bool exact = pattern.maxEdits() == 0 && !pattern.ignoresCase();
  if (exact && pattern.isPrefix()) return similar::visitExactBeginning(te, pattern, allowance, visit);
  if (exact && allowance == nullptr) {
    if (te.seek(pattern.getText())) visit(SimilarRange{te.ord(), te.ord() + 1, 0});
    return true;
  }
  if (table != nullptr && !pattern.ignoresCase() && TermHeads::helps(pattern)) {
    return similar::visitHeads(te, *table, pattern, allowance, visit);
  }
  FuzzySeekEnum walk(pool, te, pattern);
  walk.setAllowance(allowance);
  while (walk.next()) visit(SimilarRange{te.ord(), te.ord() + 1, walk.currentEdits()});
  return !walk.stoppedAtVisitLimit();
}

} // namespace luxir
