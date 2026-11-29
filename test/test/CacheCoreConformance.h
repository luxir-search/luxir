// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <string>
#include "luxir/store/CacheCore.h"
#include "test/LuxirTest.h"

namespace luxir::test {

struct CacheCoreFactory {
  std::string name;
  // Fresh engine, requested hard cap and physical chunk size, with the supplied allocation account.
  std::function<std::shared_ptr<cache::CacheCore>(uint64_t, uint64_t, std::shared_ptr<AllocationAccount>)> create;
  bool evicts = false;
};

// Instantiate this same suite in another translation unit with a production factory.
class CacheCoreConformance : public LuxirTest, public ::testing::WithParamInterface<CacheCoreFactory> {};

} // namespace luxir::test
