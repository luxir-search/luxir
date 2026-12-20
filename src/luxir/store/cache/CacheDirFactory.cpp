// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheDirFactory.h"
#include "RangeCache.h"
#include "luxir/util/log.h"

namespace luxir {

CacheDirFactory::CacheDirFactory(std::unique_ptr<DirectoryFactory> inner, uint64_t bytes, uint64_t requestPinBytes,
    bool headroom, uint64_t reserve, uint64_t mergeGapBytes, uint64_t chunkBytes)
    : DelegatingDirFactory(std::move(inner)), pinLimit(requestPinBytes), capacity(bytes), headroom(headroom), reserve(reserve),
      mergeGap(mergeGapBytes) {
  if (!delegate) throw std::invalid_argument("cache needs a storage backend");
  if (delegate->find<CacheDirFactory>()) throw std::invalid_argument("cache storage layer cannot be repeated");
  if (!bytes || bytes > INT64_MAX) throw std::invalid_argument("store layer 'cache': 'bytes' must be between 1 and INT64_MAX");
  auto account = delegate->memory();
  if (!account) account = std::make_shared<StorageMemory>(bytes);
  cache::CacheOptions options;
  options.capacityBytes = bytes;
  options.headroom = headroom;
  options.headroomReserveBytes = reserve;
  options.reclaimReserveBytes = std::min(options.reclaimReserveBytes, bytes / 16);
  options.mergeGapBytes = mergeGapBytes;
  options.chunkBytes = chunkBytes;
  chunk = chunkBytes;
  storage = std::make_shared<CacheStorage>(options, std::move(account));
  std::string limits = cache::reservationLimits();
  if (!limits.empty()) {
    LOG_WARN("store layer 'cache': {}. Opening an index file larger than that allows fails with ENOMEM; run the "
             "cache with vm.overcommit_memory 0 or 1 and no address space limit", limits);
  }
}

std::shared_ptr<Directory> CacheDirFactory::directory(StorageRoot root, std::string_view path, ViewOptions options) {
  auto account = options.account ? options.account : storage->memory();
  options.account = account;
  auto dir = delegate->directory(root, path, std::move(options));
  return std::make_shared<CacheDirectory>(std::move(dir), storage, std::move(account));
}

std::string CacheDirFactory::describe() const {
  return "cache[bytes=" + std::to_string(capacity) + ",request-pin-bytes=" + std::to_string(pinLimit)
      + ",headroom=" + (headroom ? "true" : "false") + ",headroom-reserve-bytes=" + std::to_string(reserve)
      + ",chunk-bytes=" + std::to_string(chunk)
      + ",merge-gap-bytes=" + std::to_string(mergeGap) + "](" + delegate->describe() + ")";
}

} // namespace luxir
