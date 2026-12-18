// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheDirFactory.h"
#include "RangeCache.h"
#include "luxir/util/log.h"

#include <cstdio>

namespace luxir {

CacheDirFactory::CacheDirFactory(std::unique_ptr<DirectoryFactory> inner, uint64_t bytes, uint64_t requestPinBytes,
    bool headroom, uint64_t reserve, CacheSourceTuning tuning, uint64_t chunkBytes)
    : DelegatingDirFactory(std::move(inner)), pinLimit(requestPinBytes), capacity(bytes), headroom(headroom), reserve(reserve),
      tuning(tuning) {
  if (!delegate) throw std::invalid_argument("cache needs a storage backend");
  if (delegate->find<CacheDirFactory>()) throw std::invalid_argument("cache storage layer cannot be repeated");
  if (!bytes || bytes > INT64_MAX) throw std::invalid_argument("store layer 'cache': 'bytes' must be between 1 and INT64_MAX");
  if (!tuning.ioThreads) throw std::invalid_argument("store layer 'cache': 'io-threads' must be positive");
  auto account = delegate->memory();
  if (!account) account = std::make_shared<StorageMemory>(bytes);
  cache::CacheOptions options;
  options.capacityBytes = bytes;
  options.headroom = headroom;
  options.headroomReserveBytes = reserve;
  options.reclaimReserveBytes = std::min(options.reclaimReserveBytes, bytes / 16);
  options.maxReadBytes = tuning.maxReadBytes;
  options.mergeAmplification = tuning.mergeAmplification;
  options.mergeGapBytes = tuning.mergeGapBytes;
  options.chunkBytes = chunkBytes;
  chunk = chunkBytes;
  storage = std::make_shared<CacheStorage>(options, std::move(account));
  std::string limits = cache::reservationLimits();
  if (!limits.empty()) {
    LOG_WARN("store layer 'cache': {}. Opening an index file larger than that allows fails with ENOMEM; run the "
             "cache with vm.overcommit_memory 0 or 1 and no address space limit", limits);
  }
  if (auto* fs = delegate->find<FSDirFactory>()) fs->setReadThreads(tuning.ioThreads);
}

std::shared_ptr<Directory> CacheDirFactory::directory(StorageRoot root, std::string_view path, ViewOptions options) {
  auto account = options.account ? options.account : storage->memory();
  options.account = account;
  auto dir = delegate->directory(root, path, std::move(options));
  return std::make_shared<CacheDirectory>(std::move(dir), storage, std::move(account));
}

std::string CacheDirFactory::describe() const {
  char amplification[32];
  std::snprintf(amplification, sizeof(amplification), "%g", tuning.mergeAmplification);
  return "cache[bytes=" + std::to_string(capacity) + ",request-pin-bytes=" + std::to_string(pinLimit)
      + ",headroom=" + (headroom ? "true" : "false") + ",headroom-reserve-bytes=" + std::to_string(reserve)
      + ",chunk-bytes=" + std::to_string(chunk)
      + ",max-read-bytes=" + std::to_string(tuning.maxReadBytes) + ",merge-amplification=" + amplification
      + ",merge-gap-bytes=" + std::to_string(tuning.mergeGapBytes) + ",io-threads=" + std::to_string(tuning.ioThreads)
      + "](" + delegate->describe() + ")";
}

} // namespace luxir
