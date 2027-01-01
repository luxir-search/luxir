// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "AutomatonSeekEnum.h"
#include "LevenshteinAutomaton.h"
#include "luxir/util/automaton/ByteDfa.h"
#include "luxir/util/automaton/WildcardCompiler.h"

namespace luxir {

class LimitedFuzzyAutomaton {
  static constexpr int TAIL = -2;
  automaton::ByteDfaView lead;
  LimitedLevenshteinAutomaton tail;
  bool hasLead;

public:
  struct State {
    int leadState;
    LimitedLevenshteinAutomaton::State tailState;
  };

  LimitedFuzzyAutomaton(std::string_view locked, MemPool& pool, std::span<const uint32_t> units,
                        int maxEdits, LevenshteinLimits limits)
      : tail(units, maxEdits, limits), hasLead(!locked.empty()) {
    if (!hasLead) return;
    std::string escaped;
    for (char c : locked) {
      if (c == '*' || c == '?' || c == '\\') escaped += '\\';
      escaped += c;
    }
    automaton::Budget budget;
    lead = automaton::compileWildcard(escaped, budget, nullptr, true).freeze(pool);
  }

  State start() const { return {hasLead ? lead.start() : TAIL, tail.start()}; }

  State step(const State& state, uint8_t byte) const {
    if (state.leadState == TAIL) return {TAIL, tail.step(state.tailState, byte)};
    int next = lead.step(state.leadState, byte);
    // All spellings of a folded literal end after the same number of units.
    return {lead.isMatch(next) ? TAIL : next, state.tailState};
  }

  bool canMatch(const State& state) const {
    return state.leadState == TAIL ? tail.canMatch(state.tailState) : lead.canMatch(state.leadState);
  }

  bool isMatch(const State& state) const { return state.leadState == TAIL && tail.isMatch(state.tailState); }

  int nextLiveByte(const State& state, int byte) const {
    return state.leadState == TAIL ? tail.nextLiveByte(state.tailState, byte) : lead.nextLiveByte(state.leadState, byte);
  }

  template <typename Visit>
  void visitMatches(const State& state, Visit&& visit) const {
    if (state.leadState == TAIL) tail.visitMatches(state.tailState, std::forward<Visit>(visit));
  }
};

// Uses successors of the folded lead until it reaches the editable tail.
class LimitedFuzzySeekEnum final : public AutomatonSeekEnum<LimitedFuzzyAutomaton> {
public:
  LimitedFuzzySeekEnum(MemPool& pool, TermsEnum& terms, const LimitedFuzzyAutomaton& automaton)
      : AutomatonSeekEnum(pool, terms, {}, automaton) {}

  template <typename Visit>
  void visitMatches(Visit&& visit) const {
    automaton.visitMatches(stack[termView().size()], std::forward<Visit>(visit));
  }
};

} // namespace luxir
