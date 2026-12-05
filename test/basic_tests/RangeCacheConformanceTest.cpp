// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/cache/RangeCache.h"
#include "luxir/store/cache/PinPath.h"
#include "test/CacheCoreConformance.h"

namespace luxir::test {

namespace {

template<bool Headroom>
std::shared_ptr<cache::CacheCore> makeRangeCache(uint64_t budget, uint64_t chunkBytes,
                                                 std::shared_ptr<AllocationAccount> allocations) {
  cache::CacheOptions options;
  options.headroom = Headroom; // Both protection modes run the same contract cases.
  options.capacityBytes = budget;
  options.chunkBytes = chunkBytes;
  options.reclaimReserveBytes = 0;  // Eviction runs only as an ask's one attempt; headroom still has a close coordinator.
  return std::make_shared<cache::RangeCache>(options, std::move(allocations));
}

}  // namespace

INSTANTIATE_TEST_SUITE_P(RangeCache, CacheCoreConformance,
    ::testing::Values(
        CacheCoreFactory{"RangeCache", makeRangeCache<false>, true},
        CacheCoreFactory{"Headroom", makeRangeCache<true>, true, {},
            [](cache::Ledger& ledger) { return cache::pinLedger(ledger) != nullptr; },
            [](cache::CacheCore& core) { static_cast<cache::RangeCache&>(core).reclaim(0); }}),
    [](const ::testing::TestParamInfo<CacheCoreFactory>& info) { return info.param.name; });

}  // namespace luxir::test
