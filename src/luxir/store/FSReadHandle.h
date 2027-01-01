// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include "ReadSource.h"

namespace luxir {
class ReadIOPool;
struct PreadOptions;

// One backend's lazy I/O pool, shared by all of its directory views and retained sources.
class FSReadContext {
  std::mutex mutex;
  std::shared_ptr<ReadIOPool> ioPool;
  uint32_t threads = 4;
public:
  std::shared_ptr<ReadIOPool> pool();
  // Before the first source is opened: the pool's size, which is also each source's concurrency.
  void setThreads(uint32_t count);
};

// The same descriptor and immutable identity serve positional reads, checksums and mapping.
class FSReadHandle {
  int fd = -1;
  uint64_t bytes = 0;
  ReadIdentity fileIdentity;
  mutable std::mutex directMutex;
  bool direct = false;
  bool requestedDirect = false;  // Enables fallback even if another reader already cleared O_DIRECT.
  FSReadHandle() = default;
public:
  ~FSReadHandle();
  FSReadHandle(const FSReadHandle&) = delete;
  FSReadHandle& operator=(const FSReadHandle&) = delete;
  static std::shared_ptr<FSReadHandle> open(const std::filesystem::path& path, ReadIdentity identity, bool direct = false);
  int descriptor() const noexcept { return fd; }
  uint64_t size() const noexcept { return bytes; }
  const ReadIdentity& identity() const noexcept { return fileIdentity; }
  bool isDirect() const;
  void useBuffered();
  void read(ReadOp op, const PreadOptions& options);
};

} // namespace luxir
