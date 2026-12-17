// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <condition_variable>
#include <mutex>

#include "ObjectStore.h"

namespace luxir {

// Bounds the bytes that concurrent uploads hold. A buffer larger than the limit is
// admitted alone.
class UploadBudget {
  std::mutex mutex;
  std::condition_variable_any released;
  uint64_t limit;
  uint64_t used = 0;
  struct Release {
    UploadBudget* budget = nullptr;
    uint64_t bytes = 0;
    void operator()(std::byte* storage) const noexcept;
  };
public:
  using Buffer = std::unique_ptr<std::byte[], Release>;
  explicit UploadBudget(uint64_t limit) : limit(limit) {}
  Buffer allocate(uint64_t bytes, std::stop_token stop);
};

// Uploads an immutable source under a fresh key, or verifies the bytes already there.
// Cancellation drains outstanding source reads and aborts a known upload session.
struct UploadCheck {
  UploadBudget* budget = nullptr; // Shared by concurrent uploads, or a private 64 MiB.
  std::optional<uint64_t> xxh3 = {}; // The file's immutable manifest digest.
  std::function<void(uint64_t)> confirmed = {}; // Concurrent callbacks after acknowledged bytes.
};
uint64_t objectUploadPartBytes(uint64_t size);

void uploadObject(ObjectStore& store, std::string_view key, ReadSource& source,
                  std::stop_token stop = {}, const UploadCheck& check = {});

} // namespace luxir
