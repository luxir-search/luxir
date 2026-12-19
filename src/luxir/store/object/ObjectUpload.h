// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <functional>

#include "ObjectStore.h"

namespace luxir {

struct ObjectConditionsUnsupported : std::runtime_error { using std::runtime_error::runtime_error; };
void proveObjectConditions(ObjectStore& store, std::string_view scratchKey, std::stop_token stop = {});

constexpr uint64_t objectSinglePutBytes = 8ULL << 20;

enum class UploadLane { BULK, FOREGROUND };

class ObjectUpload;

// The store and its workers must outlive every session, including a finished handle.
class UploadWorkers {
  struct State;
  std::unique_ptr<State> state;
  friend class ObjectUpload;
public:
  struct Limits {
    uint64_t bulkBytes = 32ULL << 20;
    uint64_t foregroundBytes = 8ULL << 20;
    uint32_t bulkWorkers = 4;
  };
  struct Stats {
    uint64_t tailBytes;
    uint64_t peakTailBytes;
    uint64_t flightBytes;
    uint64_t peakFlightBytes;
    uint64_t allocatedBytes; // Buffer capacity, excluding credit reserved before allocation.
    size_t waitingForFlight;
  };
  explicit UploadWorkers(ObjectStore& store);
  UploadWorkers(ObjectStore& store, Limits limits);
  ~UploadWorkers();
  Stats stats() const;
};

struct UploadCheck {
  std::optional<uint64_t> xxh3 = {}; // The file's immutable manifest digest.
  std::function<void(uint64_t)> confirmed = {}; // Part callbacks run on upload workers and must not wait on other uploads.
  UploadLane lane = UploadLane::BULK;
  std::function<void()> failed = {}; // Signals the first latched error without waiting for the owner.
};

uint64_t objectUploadPartBytes(uint64_t size);
uint64_t objectStreamingPartBytes(uint32_t number);

// A single producer owns the span until its next call. Only cancel may race, on a live, unmoved handle.
class ObjectUpload {
  struct State;
  std::unique_ptr<State> state;

  ObjectUpload(UploadWorkers&, std::string_view, std::optional<uint64_t>, UploadCheck, std::stop_token);
  friend ObjectUpload createObject(UploadWorkers&, std::string_view, UploadLane, std::stop_token, std::function<void()>);
  friend void uploadOrReuseObject(UploadWorkers&, std::string_view, ReadSource&, std::stop_token, const UploadCheck&);
public:
  ~ObjectUpload();
  ObjectUpload(ObjectUpload&&) noexcept;
  ObjectUpload(const ObjectUpload&) = delete;
  ObjectUpload& operator=(const ObjectUpload&) = delete;

  std::span<std::byte> writable(size_t hint = 1);
  void accept(size_t count);
  uint64_t seal(); // Finalizes the XXH3 without publishing the object.
  void finish(); // A single attempt. Can wait for queued transfers and cleanup.
  uint64_t size() const noexcept;
  size_t tailCapacity() const noexcept;
  std::optional<std::chrono::steady_clock::time_point> firstBegin() const noexcept;
  std::exception_ptr firstFailure() const noexcept;
  void checkFailure() const; // Checks the latched error and cancellation before more producer work.
  void cancel() noexcept; // Thread-safe signal. Finish or destruction drains and aborts.
};

// An already-taken name is a conflict.
ObjectUpload createObject(UploadWorkers& workers, std::string_view key, UploadLane lane,
                          std::stop_token stop = {}, std::function<void()> failed = {});
inline ObjectUpload createObject(ObjectStore& store, std::string_view key, UploadLane lane,
                                 std::stop_token stop = {}, std::function<void()> failed = {}) {
  return createObject(store.uploadWorkers(), key, lane, stop, std::move(failed));
}

void uploadOrReuseObject(UploadWorkers& workers, std::string_view key, ReadSource& source,
                         std::stop_token stop = {}, const UploadCheck& check = {});
inline void uploadOrReuseObject(ObjectStore& store, std::string_view key, ReadSource& source,
                                std::stop_token stop = {}, const UploadCheck& check = {}) {
  uploadOrReuseObject(store.uploadWorkers(), key, source, stop, check);
}

} // namespace luxir
