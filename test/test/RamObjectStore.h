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
  enum Operation { WHOLE, PROBE, LIST, RANGE, NUM_OPERATIONS };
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
  ReadIOPool workers;  // Delayed RAM work, with no separate I/O slots.

public:
  explicit RamObjectStore(std::chrono::milliseconds delay = {}, size_t pageSize = 1000);
  void import(DirectoryFactory& source, std::string_view prefix = {});
  void erase(std::string_view key);
  std::vector<Request> takeRequests();
  void shutdown();

  std::optional<Whole> getWhole(std::string_view key, uint64_t maxBytes) override;
  std::optional<Probe> probe(std::string_view key) override;
  Page list(std::string_view prefix, char delimiter, std::optional<std::string_view> token) override;
  ReadSource::Shape rangeShape() const override;
  void getRange(Range range, std::unique_ptr<Completion> done) noexcept override;
};

} // namespace luxir::test
