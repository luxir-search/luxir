// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <cstdint>
#include <thread>
#include <unistd.h>
#include <gtest/gtest.h>

namespace luxir::test {

// The smallest chunk a cache accepts is one page: 4 KiB on x86, 16 KiB on Apple
// silicon, 64 KiB on some ARM Linux kernels. Tests that want many chunks from
// small data use it and size their data in chunks.
inline uint64_t minCacheChunk() {
  static const uint64_t page = (uint64_t)::sysconf(_SC_PAGESIZE);
  return page;
}

// Whether expected reads derived for index data laid out across 4 KiB chunks
// hold here. A larger chunk can bring a part in with an earlier read, so tests
// that still answer correctly check their read and round counts only when true.
inline bool fourKiBCacheChunks() { return minCacheChunk() == 4096; }

// For tests whose expected reads depend on 4 KiB chunks throughout; hosts with
// 4 KiB pages still run them.
#define SKIP_UNLESS_4K_CACHE_CHUNKS() \
  if (!::luxir::test::fourKiBCacheChunks()) GTEST_SKIP() << "expected reads are derived for 4 KiB cache chunks"

inline bool waitForCache(auto&& predicate) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

} // namespace luxir::test
