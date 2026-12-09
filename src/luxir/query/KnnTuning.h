// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace luxir {

/// Sets how flat kNN scans read a vector column on cached storage: windows of
/// `windowBytes`, with the windows of the next `aheadBytes` advised ahead.
/// Process-wide; never changes results.
void setKnnScanWindows(int64_t windowBytes, int64_t aheadBytes);

/// Sets the most a round of the exact rescore of approximate candidates reads
/// on cached storage (see KnnQuery::Tuning::rescoreRoundBytes). Process-wide;
/// never changes results.
void setKnnRescoreRoundBytes(int64_t bytes);

/// Sets the most a round of IVF list reads reads on cached storage (see
/// KnnQuery::Tuning::listRoundBytes). Process-wide; never changes results.
void setKnnListRoundBytes(int64_t bytes);

} // namespace luxir
