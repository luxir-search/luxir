// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>

namespace luxir::cache {

// Where required reads go that the cache cannot admit: unlinked files in a node-local directory, mapped
// shared. A source read fills the mapping in place, and the view stays valid as long as its Block does.
// The pages are file pages: the kernel writes them back and drops them under memory pressure, so a read
// larger than the cache, or than memory, costs disk space and time but no anonymous memory, and nothing
// here counts toward the cache's cap.
//
// The space is allocated before the mapping is handed out, so a full disk is an error of allocate() and
// never a fault. Like any mapped index file, a disk that fails a later page read raises SIGBUS.
class OverflowFiles {
  struct File;
  std::mutex mutex;
  std::filesystem::path directory;  // Empty: there is nowhere to overflow to.
  bool fallback = false;            // `directory` gives way to one that is not a fallback.
  std::atomic<bool> ready = false;
  std::weak_ptr<File> shared;       // The file that takes small blocks, while one of them is alive.
  std::shared_ptr<std::atomic<uint64_t>> live = std::make_shared<std::atomic<uint64_t>>(0);

  std::shared_ptr<File> create(uint64_t bytes, const std::filesystem::path& where);
public:
  struct Block {
    std::shared_ptr<void> file;  // Keeps the mapping, and with it the disk space.
    char* data = nullptr;        // Page aligned, writable, zeroed.
  };
  // The first nonempty directory wins, but over a fallback the first that is none. It is created when
  // first used. True when the path is now the one used and was not before.
  bool setDirectory(const std::filesystem::path& path, bool fallback);
  bool enabled() const noexcept { return ready.load(std::memory_order_acquire); }
  uint64_t liveBytes() const noexcept { return live->load(std::memory_order_relaxed); }  // Disk space held now.
  // Throws std::system_error: no_space_on_device when the disk is full.
  Block allocate(uint64_t bytes);
};

} // namespace luxir::cache
