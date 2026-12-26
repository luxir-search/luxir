// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "AutomatonSeekEnum.h"
#include "LevenshteinAutomaton.h"
#include "SimilarPattern.h"

namespace luxir {

// Walks the dictionary for a SimilarPattern, which must outlive the walk:
// steps the pattern's automaton over each term's bytes and seeks past the
// terms it proves out of reach.
class FuzzySeekEnum final : public AutomatonSeekEnum<LevenshteinAutomaton> {
  using Base = AutomatonSeekEnum<LevenshteinAutomaton>;
  bool matchable;
  int edits = 0;

  static LevenshteinAutomaton::State after(const LevenshteinAutomaton& automaton, std::string_view bytes) {
    auto state = automaton.start();
    for (char c : bytes) state = automaton.step(state, (uint8_t)c);
    return state;
  }

protected:
  bool seekStart() override {
    resetStack();
    return matchable && te.seekCeil(prefix);
  }

  // An accepted term was stepped to its end, so its final state is the top of
  // the stack.
  void scoreCurrent() override {
    edits = automaton.matchDistance(stack[termView().size() - prefix.size()]);
  }

public:
  FuzzySeekEnum(MemPool& pool, TermsEnum& te, const SimilarPattern& pattern)
      : Base(pool, te, pattern.exactLead(), pattern.automaton()),
        // A term has at most as many units after the lead as bytes.
        matchable(prefix.size() <= PackedTerm::MAX_LEN
            && (int)pattern.units().size()
                <= ((int)PackedTerm::MAX_LEN - (int)prefix.size()) + pattern.maxEdits()) {}

  // Walks only the terms that begin with `run`, which must outlive the walk and
  // has at least as many units as the pattern's exact lead.
  FuzzySeekEnum(MemPool& pool, TermsEnum& te, const SimilarPattern& pattern, std::string_view run)
      : Base(pool, te, run, pattern.automaton(),
             after(pattern.automaton(), run.substr(std::min(run.size(), pattern.exactLead().size())))),
        matchable(run.starts_with(pattern.exactLead()) && automaton.canMatch(initialState)) {
    assert(run.size() <= PackedTerm::MAX_LEN);
  }

  // Distance of the current term.
  int currentEdits() const { return edits; }
};

} // namespace luxir
