// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include "CacheOptions.h"

namespace luxir::cache {

// No scratch space for an overflow read. Its asker then does what it would without a directory: it
// waits for room in the cache.
struct OverflowUnavailable : std::runtime_error {
  // The reads that hold space now fill the limit; the disk has too little; the directory does not work.
  enum Reason { LIMIT, DISK, BROKEN } reason;
  OverflowUnavailable(const std::string& message, Reason reason) : std::runtime_error(message), reason(reason) {}
};

// Where required reads go that the cache cannot admit: unlinked files in a node-local directory, mapped
// shared. A source read fills the mapping in place, and the view stays valid as long as its Block does.
// The pages are file pages: the kernel writes them back and drops them under memory pressure, so a read
// larger than the cache, or than memory, costs disk space and time but no anonymous memory, and nothing
// here counts toward the cache's cap. OverflowLimits bounds the disk space.
//
// The space is allocated before the mapping is handed out, so a full disk is an error of allocate() and
// never a fault. Like any mapped index file, a disk that fails a later page read raises SIGBUS.
class OverflowFiles {
  struct File;
  struct Shared;
  std::mutex mutex;
  std::filesystem::path directory;  // Empty: there is nowhere to overflow to.
  bool fallback = false;            // `directory` gives way to one that is not a fallback.
  std::atomic<bool> ready = false;
  std::atomic<int64_t> brokenUntil = 0;  // Steady time in ns. The directory failed: asks leave it alone until then.
  std::string broken;                    // Its error.
  std::weak_ptr<File> small;             // The file that takes small blocks, while one of them is alive.
  std::shared_ptr<Shared> shared;        // What files need after this object: limits, counts, ended files.

  std::shared_ptr<File> create(uint64_t bytes, const std::filesystem::path& where);
public:
  struct Block {
    std::shared_ptr<void> file;  // Keeps the mapping, and with it the disk space.
    char* data = nullptr;        // Page aligned and writable. May hold what an earlier block left.
  };
  OverflowFiles();
  ~OverflowFiles();
  OverflowFiles(const OverflowFiles&) = delete;
  OverflowFiles& operator=(const OverflowFiles&) = delete;
  // The first nonempty directory wins, but over a fallback the first that is none. It is created when
  // first used. True when the path is now the one used and was not before.
  bool setDirectory(const std::filesystem::path& path, bool fallback, OverflowLimits limits);
  bool enabled() const noexcept;
  std::string brokenReason();  // Why the directory is left alone now, for the error of an ask that had to wait.
  uint64_t liveBytes() const noexcept;  // Disk space taken now, ended files that wait for reuse included.
  uint64_t maxBytes() const noexcept;
  // A block with `own` shares its file with no other, so that a long-lived one keeps no more than its own
  // bytes. Throws OverflowUnavailable.
  Block allocate(uint64_t bytes, bool own = false);
};

} // namespace luxir::cache
