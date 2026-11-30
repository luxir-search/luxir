// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "CachedInputFile.h"
#include "luxir/store/DelegatingDirectory.h"

namespace luxir {

// Shared by directory views; shared engine bookkeeping belongs to the node.
class CacheStorage {
  std::shared_ptr<StorageMemory> nodeMemory;
  std::shared_ptr<cache::RangeCache> core;
public:
  CacheStorage(cache::CacheOptions options, std::shared_ptr<StorageMemory> nodeMemory);
  const std::shared_ptr<StorageMemory>& memory() const { return nodeMemory; }
  const std::shared_ptr<cache::RangeCache>& engine() const { return core; }
};

class CacheDirectory final : public DelegatingDirectory {
  std::shared_ptr<CacheStorage> storage;
  std::shared_ptr<AllocationAccount> account; // File data and file bookkeeping belong to this view's incarnation.
public:
  CacheDirectory(std::shared_ptr<Directory> delegate, std::shared_ptr<CacheStorage> storage,
                 std::shared_ptr<StorageMemory> memory = {});
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override;
  std::shared_ptr<ChecksumReader> openChecksum(std::string_view name, bool direct = false) override;
  Capabilities capabilities() const override { return (delegate->capabilities() & ~MEMORY_MAPPED) | CACHED; }
};

} // namespace luxir
