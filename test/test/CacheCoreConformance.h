// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <gtest/gtest-spi.h>
#include "luxir/store/CacheCore.h"
#include "test/LuxirTest.h"

namespace luxir::test {

struct CacheKnownFailure {
  std::string_view test;
  std::string_view reason;
};

struct CacheCoreFactory {
  std::string name;
  // Fresh engine, requested hard cap and physical chunk size, with the supplied allocation account.
  std::function<std::shared_ptr<cache::CacheCore>(uint64_t, uint64_t, std::shared_ptr<AllocationAccount>)> create;
  bool evicts = false;
  std::span<const CacheKnownFailure> knownFailures = {};
  std::function<bool(cache::Ledger&)> records = {}; // An enrolled headroom request has zero charged entitlement.
  std::function<void(cache::CacheCore&)> startRecording = {}; // Explicit pressure, used by the eviction case.

};

// Instantiate this same suite in another translation unit with a production factory.
class CacheCoreConformance : public LuxirTest, public ::testing::WithParamInterface<CacheCoreFactory> {
  const CacheKnownFailure* known = nullptr;
  ::testing::TestPartResultArray results;
  std::unique_ptr<::testing::ScopedFakeTestPartResultReporter> reporter;
protected:
  // Only assertions marked [cache contract] can be expected failures; unexpected passes fail the test.
  void SetUp() override;
  void TearDown() override;
};

} // namespace luxir::test
