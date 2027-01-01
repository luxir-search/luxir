// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "luxir/util/automaton/ByteDfa.h"

namespace luxir::automaton {

// What a dictionary scan needs to test terms for a literal before it runs the
// DFA. Everything is derived from the byte DFA, so folding, case alternates,
// alternation, repeats and UTF-8 are already accounted for.
struct RequiredLiteral {
  // Every string accepted from the start state contains these bytes. Empty
  // when there is no such literal, when no dense state comes before its end so
  // that a scan could not reject by it, when it is one byte that does not
  // decide, or when the work limit ran out.
  std::string bytes;
  // The strings accepted from the start state are exactly those that contain
  // `bytes`, so the DFA need not run.
  bool decides = false;
  // One byte per DFA state, nonzero when no valid UTF-8 string leads from it
  // out of the live DFA: a scan below such a state has no dead subtree to jump
  // over, except among malformed terms. Empty when `bytes` is.
  std::string dense;
};

// Finds the longest such literal, reading the DFA from `start`. Literals found
// inside `suffix`, which the caller already tests for, are passed over.
RequiredLiteral requiredLiteral(ByteDfaView dfa, ByteDfaView::State start,
                                std::string_view suffix);

} // namespace luxir::automaton
