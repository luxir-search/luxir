// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/cache/RangeCache.h"
#include "test/CacheCoreConformance.h"

namespace luxir::test {

namespace {

std::shared_ptr<cache::CacheCore> makeRangeCache(uint64_t budget, uint64_t chunkBytes,
                                                 std::shared_ptr<AllocationAccount>) {
  cache::CacheOptions options;
  options.capacityBytes = budget;
  options.chunkBytes = chunkBytes;
  options.reclaimReserveBytes = 0;  // No background thread: reclaim runs only as an ask's one attempt.
  // Two cases count one source op per asked chunk, so adjacent chunks must not merge into one read.
  options.maxReadBytes = chunkBytes;
  return std::make_shared<cache::RangeCache>(options);
}

}  // namespace

INSTANTIATE_TEST_SUITE_P(RangeCache, CacheCoreConformance,
    ::testing::Values(CacheCoreFactory{"RangeCache", makeRangeCache, true}),
    [](const ::testing::TestParamInfo<CacheCoreFactory>& info) { return info.param.name; });

}  // namespace luxir::test
