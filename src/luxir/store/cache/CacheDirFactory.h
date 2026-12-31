// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include "CacheDirectory.h"

namespace luxir {

class CacheDirFactory final : public DelegatingDirFactory {
  std::shared_ptr<CacheStorage> storage; // One cache and node account shared by all directory views.
  uint64_t pinLimit;
  uint64_t capacity;
  uint64_t chunk;
  bool headroom;
  uint64_t reserve;
  uint64_t mergeGap;  // Zero: each source's own gap.

  void overflowInto(const Directory& dir);
public:
  // False makes new directory views leave the cache without a place to overflow to, as if the disk
  // were full.
  static inline std::atomic<bool> overflowForTests = true;

  CacheDirFactory(std::unique_ptr<DirectoryFactory> inner, uint64_t bytes, uint64_t requestPinBytes = 0,
      bool headroom = true, uint64_t reserve = 0, uint64_t mergeGapBytes = 0, uint64_t chunkBytes = 64 << 10);
  bool exclusive() const override { return delegate->exclusive(); }
  std::shared_ptr<StorageMemory> memory() override { return storage->memory(); }
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override;
  std::string describe() const override;
  cache::CacheStats stats() const { return storage->engine()->stats(); }
  uint64_t capacityBytes() const { return capacity; }
  uint64_t chunkBytes() const { return chunk; }
  uint64_t requestPinBytes() const { return pinLimit; }
  const std::shared_ptr<CacheStorage>& cacheStorage() const { return storage; }
};

} // namespace luxir
