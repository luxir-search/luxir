// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace luxir {

struct TermFreqStats {
  int64_t sum = 0;
  int32_t largest = 0;
  int32_t terms = 0;
};

} // namespace luxir
