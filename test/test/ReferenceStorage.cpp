// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReferenceStorage.h"
#include "ReferenceCacheCore.h"

namespace luxir::test {
namespace {
class ReferenceAllocations final : public AllocationAccount {
public:
  // The reference core enforces its hard cap, including all its charged bookkeeping.
  bool tryReserve(uint64_t) noexcept override { return true; }
  void release(uint64_t) noexcept override {}
};
}

ReferenceStorage::ReferenceStorage(uint64_t budget) : allocations(std::make_shared<ReferenceAllocations>()),
    core(makeReferenceCacheCore(budget, 64ULL << 10, allocations)) {}
std::shared_ptr<InputFile> ReferenceStorage::open(std::shared_ptr<ReadSource> source) {
  return std::make_shared<InputFile>(core, std::move(source), allocations);
}

} // namespace luxir::test
