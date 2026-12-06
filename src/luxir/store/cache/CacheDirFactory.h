// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "CacheDirectory.h"

namespace luxir {

// How the cache reads its sources: the defaults of CacheOptions, and the fs backends' read pool.
struct CacheSourceTuning {
  uint64_t maxReadBytes = cache::CacheOptions().maxReadBytes;  // Largest source op, merged runs included.
  double mergeAmplification = cache::CacheOptions().mergeAmplification;
  uint64_t mergeGapBytes = cache::CacheOptions().mergeGapBytes;  // Zero: each source's own gap.
  std::chrono::milliseconds transientBudget = cache::CacheOptions().transientBudget;
  uint32_t ioThreads = 4;  // Positional read threads of an fs or shared_fs backend.
};

class CacheDirFactory final : public DelegatingDirFactory {
  std::shared_ptr<CacheStorage> storage; // One cache and node account shared by all directory views.
  uint64_t pinLimit;
  uint64_t capacity;
  bool headroom;
  uint64_t reserve;
  CacheSourceTuning tuning;
public:
  CacheDirFactory(std::unique_ptr<DirectoryFactory> inner, uint64_t bytes, uint64_t requestPinBytes = 0,
      bool headroom = true, uint64_t reserve = 0, CacheSourceTuning tuning = {});
  bool exclusive() const override { return delegate->exclusive(); }
  std::shared_ptr<StorageMemory> memory() override { return storage->memory(); }
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override;
  std::string describe() const override;
  cache::CacheStats stats() const { return storage->engine()->stats(); }
  uint64_t requestPinBytes() const { return pinLimit; }
  const std::shared_ptr<CacheStorage>& cacheStorage() const { return storage; }
};

} // namespace luxir
