// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstdint>

namespace luxir {

// Track resident live-doc objects as they are created and freed. Mapped root
// generations reside in the page cache and have no heap bitmap charge.
struct LiveDocsMemory {
  // Number of objects and their accounted heap bytes.
  struct Counter {
    std::atomic<uint64_t> count = 0;
    std::atomic<uint64_t> bytes = 0;

    void add(uint64_t n) {
      count.fetch_add(1, std::memory_order_relaxed);
      bytes.fetch_add(n, std::memory_order_relaxed);
    }
    void remove(uint64_t n) {
      count.fetch_sub(1, std::memory_order_relaxed);
      bytes.fetch_sub(n, std::memory_order_relaxed);
    }
  };

  // One per materialized child live-doc view or cached vector rank-liveness
  // view. Dense single-valued rank views count even when they borrow the
  // live-doc words. Bytes include view metadata and any owned bitmap.
  Counter views;
  // Root generations expanded from SPARSE files, reader and writer copies.
  Counter sparseRoots;
};
inline LiveDocsMemory liveDocsMemory;

} // namespace luxir
