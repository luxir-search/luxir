// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/InputFile.h"

namespace luxir::test {

// Reference images for test directory layers; one canonical engine is shared across their opens.
class ReferenceStorage {
  std::shared_ptr<AllocationAccount> allocations;
  std::shared_ptr<cache::CacheCore> core;
public:
  ReferenceStorage();
  std::shared_ptr<InputFile> open(std::shared_ptr<ReadSource> source);
};

} // namespace luxir::test
