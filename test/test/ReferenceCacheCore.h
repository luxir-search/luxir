// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/CacheCore.h"

namespace luxir::test {

// Independent, deliberately slow oracle: one mutex, chunk counters, no resident eviction.
std::shared_ptr<cache::CacheCore> makeReferenceCacheCore(uint64_t budget, uint64_t chunkBytes,
                                                       std::shared_ptr<AllocationAccount> account);

} // namespace luxir::test
