// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <cstdint>

namespace luxir {

// Inclusive endpoints, in field posting coordinates. An indexed word has
// first == last. The ordinal is local to the physical field and segment.
struct WordOccurrence {
  int32_t first;
  int32_t last;
  uint32_t ordinal;

  auto operator<=>(const WordOccurrence&) const = default;
};

} // namespace luxir
