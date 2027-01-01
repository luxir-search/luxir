// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "test/BucketTestUtils.h"

namespace luxir::test::bucket_test {

inline constexpr uint64_t MiB = 1 << 20;

struct ColdMergeBucket {
  S3Options options = testS3Options();
  S3ObjectStore origin;
  std::string prefix = "cold-merge-" + newUuid() + '/';
  S3FaultProxy proxy; // In front of an origin it can forward to. Idle otherwise, and nodes reach the origin directly.

  ColdMergeBucket() : origin(options), proxy(proxyOrigin() ? options.endpoint : "") {}
  std::string endpoint() const { return proxyOrigin() ? proxy.endpoint() : options.endpoint; }
  ~ColdMergeBucket() { clean(origin, prefix); }

  bool overflow = true;  // Whether reads go past a full cache.

  LuxirConfig config(const Temp& scratch, uint64_t cacheBytes, uint64_t stageBytes = 0) {
    auto config = directWriterConfig(scratch.path, prefix, endpoint());
    config.store.options["cache"]["bytes"] = std::to_string(cacheBytes);
    if (!overflow) config.store.options["cache"]["overflow-bytes"] = "0";
    config.store.options["s3"]["merge-stage-bytes"] = std::to_string(stageBytes);
    config.index.merge_factor = 1000; // Suppress automatic merges during ingest and cold open.
    config.index.max_inverter_ram_mb = 256;
    return config;
  }
};

// Merging the SMALL corpus over a cache of this size fails with "cache full", even one batch at a time.
inline constexpr uint64_t kTooSmallCache = 448 << 10;

inline bool numbered(const InputInventory::File& file) {
  return file.kind.starts_with("primary/") || file.kind.starts_with("spill/");
}

inline uint64_t numberedBytes(const InputInventory& inputs) {
  uint64_t bytes = 0;
  for (const auto& [name, file] : inputs.files) if (numbered(file)) bytes += file.bytes;
  return bytes;
}

} // namespace luxir::test::bucket_test
