// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "luxir/server/CollectionEvents.h"
#include "luxir/store/object/S3ObjectStore.h"

namespace luxir {

struct BucketSyncConfig;

class BucketSyncer {
public:
  struct Status {
    uint64_t local = 0;
    uint64_t remote = 0;
    uint64_t pending = 0;
    std::optional<double> secondsBehind;
    std::string_view state = "syncing";
    std::string error;
  };

private:
  using Clock = std::chrono::steady_clock;
  S3Options options;
  std::string prefix;
  std::chrono::milliseconds interval;
  std::shared_ptr<ObjectStore> client; // Optional fixture transport.
  std::mutex mutex;
  std::condition_variable_any wake;
  std::weak_ptr<Collection> binding;
  uint64_t bindingRevision = 0; // Advances only when a binding is registered.
  uint64_t revision = 0; // Advances when the feed changes, even during a transfer.
  Status progress;
  std::optional<Clock::time_point> lastInSync;
  std::jthread thread;

  struct Target;
  struct Replica;
  void run(std::stop_token stop);
  void report(std::string_view state, std::string error = {});
  void advance(uint64_t generation, uint64_t bytes);
  void completeBytes(uint64_t bytes);
public:
  BucketSyncer(const BucketSyncConfig& config, std::shared_ptr<ObjectStore> client = {});
  ~BucketSyncer();
  void start();
  void stop() noexcept;
  void registered(const std::shared_ptr<Collection>& collection) noexcept;
  void updated() noexcept;
  Status status();
};

} // namespace luxir
