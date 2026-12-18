// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>

#include "ObjectStore.h"

namespace luxir {

struct ObjectConditionsUnsupported : std::runtime_error { using std::runtime_error::runtime_error; };
void proveObjectConditions(ObjectStore& store, std::string_view scratchKey, std::stop_token stop = {});

constexpr uint64_t objectSinglePutBytes = 8ULL << 20;

// Bounds the bytes that concurrent uploads hold. A buffer larger than the limit is
// admitted alone.
class UploadBudget {
  std::mutex mutex;
  std::condition_variable_any released;
  uint64_t limit;
  uint64_t reserve; // Bytes held back from multipart files.
  uint64_t used = 0;
  uint64_t bulkUsed = 0;
  struct Release {
    UploadBudget* budget = nullptr;
    uint64_t bytes = 0;
    bool priority = false;
    void operator()(std::byte* storage) const noexcept;
  };
public:
  using Buffer = std::unique_ptr<std::byte[], Release>;
  explicit UploadBudget(uint64_t limit, uint64_t reserve = 0) : limit(limit), reserve(reserve) {}
  Buffer allocate(uint64_t bytes, std::stop_token stop, bool priority = false);
};

// Uploads an immutable source under a fresh key, or verifies the bytes already there.
// Cancellation drains outstanding source reads and aborts a known upload session.
struct UploadCheck {
  UploadBudget* budget = nullptr; // Shared by concurrent uploads, or a private 64 MiB.
  std::optional<uint64_t> xxh3 = {}; // The file's immutable manifest digest.
  std::function<void(uint64_t)> confirmed = {}; // Concurrent callbacks after acknowledged bytes.
  bool priority = false; // This single PUT uses the reserved small-file capacity.
};
uint64_t objectUploadPartBytes(uint64_t size);

// Fills the entire span at the given offset, or throws. Calls run in source order.
using ObjectFill = std::function<void(uint64_t, std::span<std::byte>, std::stop_token)>;
// Creates a new immutable name. An already-taken name is a conflict.
void createObject(ObjectStore& store, std::string_view key, uint64_t size, const ObjectFill& fill,
                  uint64_t xxh3, std::stop_token stop = {}, UploadBudget* budget = nullptr);
// The syncer may reuse a name whose existing bytes match the source.
void uploadOrReuseObject(ObjectStore& store, std::string_view key, ReadSource& source,
                         std::stop_token stop = {}, const UploadCheck& check = {});

} // namespace luxir
