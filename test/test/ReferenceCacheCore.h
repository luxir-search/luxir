// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/CacheCore.h"
#include <vector>

namespace luxir::test {

// Independent, deliberately slow oracle: one mutex, chunk counters, no resident eviction.
std::shared_ptr<cache::CacheCore> makeReferenceCacheCore(uint64_t budget, uint64_t chunkBytes,
                                                       std::shared_ptr<AllocationAccount> account);

struct ReferenceChunk {
  ReadIdentity identity;
  uint64_t offset;
  uint64_t length;
  size_t pins;
};

// Quiescent inspection and explicit churn for borrower-lifetime tests, not an eviction policy.
std::vector<ReferenceChunk> referenceResidentChunks(cache::CacheCore& core);
size_t discardReferenceUnpinned(cache::CacheCore& core);

} // namespace luxir::test
