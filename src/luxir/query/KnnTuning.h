// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace luxir {

/// Sets how flat kNN scans read a vector column on cached storage: windows of
/// `windowBytes`, with the windows of the next `aheadBytes` advised ahead.
/// Process-wide; never changes results.
void setKnnScanWindows(int64_t windowBytes, int64_t aheadBytes);

} // namespace luxir
