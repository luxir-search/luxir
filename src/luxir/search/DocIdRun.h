// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace luxir {

// A run [begin, end) of one segment's docs. The answer of the competitive-doc
// hooks (FieldComparator::competitiveBlocks, SortKeyPruner::competitiveDocs)
// and a seed window (SortKeyPruner::seedWindows).
struct DocIdRun {
  int32_t begin;
  int32_t end;
};

}  // namespace luxir
