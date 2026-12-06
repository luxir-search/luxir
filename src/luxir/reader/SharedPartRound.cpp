// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/reader/SharedPartRound.h"

namespace luxir {

void SharedPartRound::add(SegmentCore& core, field_parts::Slice slice, PartKind kind) noexcept {
  if (stopped || !slice.bytes || !core.isCached(slice)) return;
  try {
    auto range = core.part(slice, kind).whole();
    if (scope.tryPin(range)) return;
    if (!round) round.emplace(scope);
    round->require(range);
    ++required;
  } catch (...) {
    stopped = true;
  }
}

size_t SharedPartRound::finish() noexcept {
  if (!required) return 0;
  round->submit();
  round->wait();
  round->adopt();
  return required;
}

} // namespace luxir
