// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/ReadSource.h"
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string_view>
#include <vector>

namespace luxir {

class UploadWorkers;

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

// Thread-safe object transport. Retries stay within the budget of one call.
class ObjectStore {
  std::mutex uploadMutex;
  std::unique_ptr<UploadWorkers> uploads;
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
  struct Condition {
    // No version means create only. A replacement requires a nonempty validator.
    std::optional<std::string_view> version;
    // Control files and small files have admission separate from bulk data.
    enum Admission { CONTROL, BULK, SMALL_UPLOAD, CLEANUP, ADMISSION_COUNT };
    Admission admission = BULK;
    std::optional<uint64_t> crc64nvme = {}; // Expected checksum of the PUT body, when already computed.
    static Condition createOnly() { return {}; }
    static Condition match(std::string_view version) {
      if (version.empty()) throw std::invalid_argument("object replacement needs a version");
      return {version};
    }
  };
  enum class Outcome { APPLIED, REFUSED, UNKNOWN };
  struct Failure {
    ObjectStoreError::Kind kind;
    uint16_t status = 0; // HTTP status, or zero for a transport failure.
    std::string code = {}; // Bounded diagnostic token, never raw response text.
    std::string ids = {}; // The server's request ids for that reply as bounded tokens, ready to append.
    std::string describe() const;
  };
  struct Mutation {
    Outcome outcome;
    std::string version;  // Validator from the applying response, if APPLIED.
    std::optional<Failure> firstAmbiguous = {};
    std::optional<Failure> lastFailure = {};
    std::string diagnostic() const;
  };
  struct Upload {
    std::string key;
    std::string id;  // Opaque upload identifier, usable only with this key.
    Condition::Admission admission = Condition::BULK;
  };
  struct Part {
    uint32_t number;
    std::string tag;  // Opaque part validator from the upload response.
    uint64_t checksum;  // CRC64NVME of the part's bytes.
  };
  struct Checksum {
    uint64_t size;
    uint64_t crc64nvme;
  };
  // Why checksum() has no value. ABSENT: the key holds no object. UNAVAILABLE: the store reported no
  // full-object CRC64NVME, for an object that is there or for any key.
  enum class ChecksumMiss { ABSENT, UNAVAILABLE };

  static constexpr uint64_t maxObjectBytes = 5ULL << 40;
  static constexpr uint64_t minPartBytes = 5ULL << 20;
  static constexpr uint64_t maxPartBytes = 5ULL << 30;
  static constexpr uint32_t maxParts = 10'000;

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

  ObjectStore();
  virtual ~ObjectStore();
  UploadWorkers& uploadWorkers(); // Shared by sessions over every view of this transport.
  const UploadWorkers* uploadWorkersIfStarted();
  // Whole and probe return nullopt only for confirmed absence. Enforce maxBytes before allocating the body.
  virtual std::optional<Whole> getWhole(std::string_view key, uint64_t maxBytes, std::stop_token stop = {}) = 0;
  virtual std::optional<Probe> probe(std::string_view key, std::stop_token stop = {}) = 0;
  virtual Page list(std::string_view prefix, char delimiter, std::optional<std::string_view> token, std::stop_token stop = {}, Condition::Admission lane = Condition::CONTROL) = 0;

  virtual void shutdown() noexcept {}
  virtual bool supportsWrites() const noexcept { return false; }
  // An unanswered attempt that may have applied makes a later refusal UNKNOWN.
  // Other failures throw only when this call cannot apply. Bytes are borrowed until return.
  virtual Mutation put(std::string_view, std::span<const std::byte>, Condition, std::stop_token = {}) { writesUnavailable(); }
  virtual Upload beginUpload(std::string_view, std::stop_token = {}, Condition::Admission = Condition::BULK) {
    writesUnavailable();
  }
  // Replays borrow the same span. Reusing a part number replaces that part.
  virtual Part putPart(const Upload&, uint32_t, std::span<const std::byte>, std::stop_token = {}) { writesUnavailable(); }
  // Ordered parts, create only. A failed abort cannot revoke an applied completion.
  virtual Mutation completeUpload(const Upload&, std::span<const Part>, Checksum, std::stop_token = {}) { writesUnavailable(); }
  virtual void abortUpload(const Upload&, std::stop_token = {}) { writesUnavailable(); }
  // From one observation of stored bytes.
  virtual std::expected<Checksum, ChecksumMiss> checksum(std::string_view, std::stop_token = {}) {
    return std::unexpected(ChecksumMiss::UNAVAILABLE);
  }
  // Idempotent, including a missing key.
  virtual void remove(std::string_view, std::stop_token = {}) { writesUnavailable(); }

  // Range shape includes the store's retained work per request, including retry/completion queues.
  // The caller's completion and any persistent instrumentation are accounted for separately.
  virtual ReadSource::Shape rangeShape() const = 0;
  // Caller keeps the key, validator and buffer alive until completion. Enqueue without waiting
  // for a slot. Finish once, including after shutdown, with no EAGAIN or further buffer access.
  // Release request locks, slots and queuedBytes storage first. Only an exact range can succeed.
  virtual void getRange(Range range, std::unique_ptr<Completion> done) noexcept = 0;
  // ReadSource::promote for a range read: op names it by dest. A hint; the default ignores it.
  virtual void promoteRange(const ReadOp& op) noexcept { (void)op; }
private:
  [[noreturn]] static void writesUnavailable() {
    throw ObjectStoreError(ObjectStoreError::Kind::CONFIGURATION, "object transport does not support writes");
  }
};

} // namespace luxir
