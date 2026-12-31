// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/ReadIOPool.h"
#include "luxir/store/object/ObjectStore.h"
#include <chrono>

namespace luxir {
class DirectoryFactory;
}

namespace luxir::test {

class RamObjectStore final : public ObjectStore {
public:
  enum Operation { WHOLE, PROBE, LIST, RANGE, PUT, BEGIN_UPLOAD, PUT_PART, COMPLETE_UPLOAD, ABORT_UPLOAD, CHECKSUM, REMOVE, NUM_OPERATIONS };
  struct Request {
    Operation operation;
    std::string key;
    uint64_t offset = 0;
    uint64_t length = 0;
    bool operator==(const Request&) const = default;
  };
private:
  struct State;
  struct RangeTask;
  std::shared_ptr<State> state;
  std::shared_ptr<std::atomic<bool>> closing = std::make_shared<std::atomic<bool>>(false);
  explicit RamObjectStore(std::shared_ptr<State> state);
  ReadIOPool workers;  // Delayed RAM work, with no separate I/O slots.

public:
  explicit RamObjectStore(std::chrono::milliseconds delay = {}, size_t pageSize = 1000, bool reportChecksum = true);
  // A dedicated client over the same durable fixture objects.
  std::shared_ptr<RamObjectStore> client() const;
  struct PutAttempt {
    std::string_view key;
    std::span<const std::byte> bytes;
    Condition condition;
  };
  struct ListAttempt {
    std::string_view prefix;
    std::optional<std::string_view> token;
    bool cleanup;
  };
  void import(DirectoryFactory& source, std::string_view prefix = {});
  void erase(std::string_view key);
  std::vector<Request> takeRequests();
  void shutdown() noexcept override;

  std::optional<Whole> getWhole(std::string_view key, uint64_t maxBytes, std::stop_token stop = {}) override;
  std::optional<Probe> probe(std::string_view key, std::stop_token stop = {}) override;
  Page list(std::string_view prefix, char delimiter, std::optional<std::string_view> token, std::stop_token stop = {}, Condition::Admission lane = Condition::CONTROL) override;
  bool supportsWrites() const noexcept override { return true; }
  Mutation put(std::string_view key, std::span<const std::byte> bytes, Condition condition, std::stop_token stop = {}) override;
  Upload beginUpload(std::string_view key, std::stop_token stop = {},
                     Condition::Admission lane = Condition::BULK) override;
  Part putPart(const Upload& upload, uint32_t number, std::span<const std::byte> bytes, std::stop_token stop = {}) override;
  Mutation completeUpload(const Upload& upload, std::span<const Part> parts, Checksum checksum,
                          std::stop_token stop = {}) override;
  void abortUpload(const Upload& upload, std::stop_token stop = {}) override;
  std::expected<Checksum, ChecksumMiss> checksum(std::string_view key, std::stop_token stop = {}) override;
  void remove(std::string_view key, std::stop_token stop = {}) override;
  ReadSource::Shape rangeShape() const override;
  void getRange(Range range, std::unique_ptr<Completion> done) noexcept override;
};

} // namespace luxir::test
