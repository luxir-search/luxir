// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/reader/PosEnum.h"

namespace luxir::test {

// Compare the first positions of both terms in the second term's first doc.
inline bool matchesAdjacentFirstPositions(const TermsEnum::PostingsState& first,
                                          const TermsEnum::PostingsState& second) {
  DocsPosEnum a(first), b(second);
  // Attaching the position cursors enables tracking for the first doc seek.
  PosEnum ap(a), bp(b);
  int32_t doc = b.nextDoc();
  if (a.advance(doc) != doc) return false;
  ap.startPositions();
  bp.startPositions();
  int32_t secondPosition = bp.nextPosition();
  return secondPosition != PosEnum::END && ap.nextPosition() == secondPosition - 1;
}

} // namespace luxir::test
