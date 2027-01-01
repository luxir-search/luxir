// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheDirFactory.h"
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <system_error>
#ifdef __linux__
#include <linux/magic.h>
#include <sys/vfs.h>
#endif
#include "RangeCache.h"
#include "luxir/util/log.h"

#include <cstdio>

namespace luxir {
namespace {
bool onMemoryFilesystem(std::filesystem::path path) {
#ifdef __linux__
  // The directory may not exist yet: its nearest existing parent has the filesystem.
  struct statfs info;
  while (::statfs(path.c_str(), &info) != 0) {
    if (!path.has_relative_path()) return false;
    path = path.parent_path();
  }
  return info.f_type == TMPFS_MAGIC || info.f_type == RAMFS_MAGIC;
#else
  return false;
#endif
}
} // namespace

CacheDirFactory::CacheDirFactory(std::unique_ptr<DirectoryFactory> inner, uint64_t bytes, uint64_t requestPinBytes,
    bool headroom, uint64_t reserve, CacheSourceTuning tuning, uint64_t chunkBytes,
    std::optional<uint64_t> overflowBytes, uint64_t freeDiskBytes)
    : DelegatingDirFactory(std::move(inner)), pinLimit(requestPinBytes), capacity(bytes), headroom(headroom), reserve(reserve),
      tuning(tuning), overflowBytes(overflowBytes), freeDiskBytes(freeDiskBytes) {
  if (!delegate) throw std::invalid_argument("cache needs a storage backend");
  if (delegate->find<CacheDirFactory>()) throw std::invalid_argument("cache storage layer cannot be repeated");
  if (!bytes || bytes > INT64_MAX) throw std::invalid_argument("store layer 'cache': 'bytes' must be between 1 and INT64_MAX");
  if (!tuning.ioThreads) throw std::invalid_argument("store layer 'cache': 'io-threads' must be positive");
  auto account = delegate->memory();
  if (!account) account = std::make_shared<StorageMemory>(bytes + cache::overdraftBytes(bytes));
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

// The node's private directory, or the system's temporary one where the backend has none, as a reader of
// an object store. The RAM backend promises to use no disk.
void CacheDirFactory::overflowInto(const Directory& dir) {
  if (!maxOverflowBytes()) return;
  std::filesystem::path path = dir.privateTemps;
  bool fallback = path.empty();
  if (fallback) {
    std::error_code error;
    if (delegate->find<RAMDirFactory>()) return;
    path = std::filesystem::temp_directory_path(error);
    if (error) return;
  }
  if (!overflowBytes && onMemoryFilesystem(path)) {
    static std::atomic<bool> warned = false;
    if (!warned.exchange(true)) {
      LOG_WARN("store layer 'cache': {} is on tmpfs, where what searches read past a full cache would take memory. "
               "Such reads wait for room, and can fail. Put {} on a disk, or set cache.overflow-bytes to the memory "
               "they may take", path.string(), fallback ? "TMPDIR" : "the node's private directory");
    }
    return;
  }
  storage->engine()->setOverflowDirectory(path, fallback, {maxOverflowBytes(), freeDiskBytes});
}

uint64_t CacheDirFactory::maxOverflowBytes() const {
  constexpr uint64_t least = 4ULL << 30;
  return overflowBytes.value_or(std::max(least, 2 * capacity));
}

std::shared_ptr<Directory> CacheDirFactory::directory(StorageRoot root, std::string_view path, ViewOptions options) {
  auto account = options.account ? options.account : storage->memory();
  options.account = account;
  auto dir = delegate->directory(root, path, std::move(options));
  overflowInto(*dir);
  return std::make_shared<CacheDirectory>(std::move(dir), storage, std::move(account));
}

std::string CacheDirFactory::describe() const {
  char amplification[32];
  std::snprintf(amplification, sizeof(amplification), "%g", tuning.mergeAmplification);
  return "cache[bytes=" + std::to_string(capacity) + ",request-pin-bytes=" + std::to_string(pinLimit)
      + ",headroom=" + (headroom ? "true" : "false") + ",headroom-reserve-bytes=" + std::to_string(reserve)
      + ",chunk-bytes=" + std::to_string(chunk)
      + ",overflow-bytes=" + std::to_string(maxOverflowBytes())
      + ",max-read-bytes=" + std::to_string(tuning.maxReadBytes) + ",merge-amplification=" + amplification
      + ",merge-gap-bytes=" + std::to_string(tuning.mergeGapBytes) + ",io-threads=" + std::to_string(tuning.ioThreads)
      + "](" + delegate->describe() + ")";
}

} // namespace luxir
