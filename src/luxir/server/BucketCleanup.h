// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace luxir {

struct CommitSnapshot;
class ObjectStore;

// The owner validates and confirms candidates. This worker only scans and deletes.
class BucketCleanup {
public:
  using Clock = std::chrono::steady_clock;
  using Now = std::function<Clock::time_point()>;
  struct Item {
    std::string name;
    uint64_t size = 0;
  };
  using Batch = std::vector<Item>;
  struct Status {
    uint64_t removed = 0; // Keys successfully removed, including STATE.
    uint64_t bytes = 0;
    std::string error;
  };

private:
  enum Phase { IDLE, SCAN, READY, CHECKING, DELETE };
  struct Job {
    std::shared_ptr<const CommitSnapshot> tip; // Null for a tenant's batch of trees.
    Batch batch;
    Batch children; // Remaining direct keys of the tree at the back of batch.
    Phase phase = IDLE;
    bool again = false;
    Clock::time_point due;
    std::chrono::milliseconds backoff = std::chrono::milliseconds(100);
  };

  std::chrono::milliseconds retention;
  Now now;
  std::mutex mutex;
  std::condition_variable_any wake;
  std::map<std::string, std::shared_ptr<Job>, std::less<>> jobs;
  Status progress;
  uint64_t changes = 0;
  std::jthread thread;

  void run(ObjectStore& store, const std::string& prefix,
           const std::function<void(std::string_view)>& ready, std::stop_token stop);
public:
  BucketCleanup(std::chrono::milliseconds retention, Now now);
  void start(ObjectStore& store, std::string prefix, std::function<void(std::string_view)> ready);
  void stop();
  // Paths end in '/'. With a tip, a batch has files that the tip lacks, otherwise trees.
  // Repeated requests coalesce while a batch is in progress.
  void scan(std::string_view path, std::shared_ptr<const CommitSnapshot> tip = {});
  void forget(std::string_view path);
  std::optional<Batch> take(std::string_view path);
  // Only hand back nonempty batches after a confirmed swap. `revisit` scans again later.
  void finish(std::string_view path, Batch batch, bool revisit);
  void error(std::string_view path, std::string message);
  Status status();
};

} // namespace luxir
