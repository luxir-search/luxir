// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/ReadSource.h"
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace luxir {

class ObjectStoreError : public std::runtime_error {
public:
  enum class Kind {
    MISSING,          // Confirmed absent. An authorization failure does not prove absence.
    VERSION_CHANGED,  // The version requested by a guarded range is no longer available.
    RETRY_EXHAUSTED,  // A retryable failure (e.g. timeout or short body) after the store's retry budget.
    CONFIGURATION,    // Invalid setup, credentials or permissions. Fix the configuration.
    DAMAGED,          // Invalid response, size limit exceeded or wrong total size. Never retried.
    CANCELLED         // The store is stopping.
  };
private:
  Kind reason;
public:
  ObjectStoreError(Kind reason, std::string message) : std::runtime_error(std::move(message)), reason(reason) {}
  Kind kind() const noexcept { return reason; }
};

// Thread-safe read transport. Retryable failures are handled here, within one request budget.
class ObjectStore {
public:
  struct Probe {
    uint64_t size;
    std::string version;  // Opaque, nonempty validator from this observation.
  };
  struct Whole {
    std::string bytes;
    std::string version;  // From the same response as bytes.
  };
  struct Entry {
    std::string key;
    uint64_t size;
  };
  struct Page {
    std::vector<Entry> objects;         // Full keys with no delimiter after the requested prefix.
    std::vector<std::string> prefixes;  // Full common prefixes, including the delimiter.
    std::optional<std::string> next;    // Opaque continuation token.
  };
  struct Range {
    std::string_view key;
    std::string_view version;  // Require this version when nonempty.
    uint64_t totalSize;        // Every response must agree, even before retrying a short body.
    ReadOp op;
  };
  class Completion {
    // Consumes itself and frees its storage before notifying the caller.
    virtual void complete(std::exception_ptr error) noexcept = 0;
  public:
    virtual ~Completion() = default;
    static void finish(std::unique_ptr<Completion> done, std::exception_ptr error) noexcept {
      done.release()->complete(std::move(error));
    }
  };

  virtual ~ObjectStore() = default;
  // Whole and probe return nullopt only for confirmed absence. Enforce maxBytes before allocating the body.
  virtual std::optional<Whole> getWhole(std::string_view key, uint64_t maxBytes) = 0;
  virtual std::optional<Probe> probe(std::string_view key) = 0;
  virtual Page list(std::string_view prefix, char delimiter, std::optional<std::string_view> token) = 0;

  // Range shape includes the store's retained work per request, including retry/completion queues.
  // The caller's completion and any persistent instrumentation are accounted for separately.
  virtual ReadSource::Shape rangeShape() const = 0;
  // Caller keeps the key, validator and buffer alive until completion. Enqueue without waiting
  // for a slot. Finish once, including after shutdown, with no EAGAIN or further buffer access.
  // Release request locks, slots and queuedBytes storage first. Only an exact range can succeed.
  virtual void getRange(Range range, std::unique_ptr<Completion> done) noexcept = 0;
};

} // namespace luxir
