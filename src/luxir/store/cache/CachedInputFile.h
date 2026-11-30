// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/InputFile.h"
#include "RangeCache.h"

namespace luxir {

class CachedInputFile final : public InputFile {
public:
  CachedInputFile(std::shared_ptr<cache::RangeCache> core, std::shared_ptr<ReadSource> source,
                  std::shared_ptr<AllocationAccount> account)
      : InputFile(std::move(core), std::move(source), std::move(account)) {}
};

} // namespace luxir
