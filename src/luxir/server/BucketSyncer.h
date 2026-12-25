// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

#include "BucketCleanup.h"
#include "luxir/store/CollectionId.h"
#include "luxir/store/object/S3ObjectStore.h"

namespace luxir {

namespace api { struct BucketResult; }
struct BucketSyncConfig;
struct CommitId;
class CommitSnapshotRegistry;
class Collections;

class BucketSyncer {
public:
  static constexpr std::string_view holdFile = "BUCKET_SYNC_HOLD";
  static constexpr std::string_view predecessorsFile = "BUCKET_SYNC_PREDECESSORS";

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
  struct Target;
  struct Tenant;
  struct Replica;

  Collections& collections;
  S3Options options;
  std::string prefix;
  std::chrono::milliseconds interval;
  std::shared_ptr<ObjectStore> client; // Optional fixture transport.
  std::mutex mutex;
  std::weak_ptr<const S3ObjectStore> activeS3; // Live sync target, guarded by mutex.
  std::condition_variable_any wake;
  std::map<std::string, std::unique_ptr<Tenant>, std::less<>> tenants;
  uint64_t changes = 0; // Wakeup counter shared by all due-job workers.
  unsigned copying = 0;
  unsigned copyingBulk = 0; // Leave a replica coordinator for small snapshots.
  Status targetStatus;
  bool closing = false;
  std::function<void(std::optional<std::string_view>)> publicationChanged; // Called outside the scheduler mutex.
  BucketCleanup cleanup;
  std::jthread thread;

  void run(std::stop_token stop);
  void work(Target& target, std::stop_token stop);
  void cleanupReady(std::string_view path);
  void notifyPublication(std::optional<std::string_view> tenant = {});
  Status collectionStatus(const CollectionId& id, std::string_view incarnation, uint64_t generation);
public:
  BucketSyncer(Collections& collections, const BucketSyncConfig& config, BucketCleanup::Now now,
               std::shared_ptr<ObjectStore> client = {});
  ~BucketSyncer();
  void start();
  void onPublication(std::function<void(std::optional<std::string_view>)> changed) {
    publicationChanged = std::move(changed);
  }
  api::BucketResult publication(std::string_view tenant, const CommitId& commit);
  void want(std::string_view tenant, const CommitId& commit);
  void unwant(std::string_view tenant, const CommitId& commit);
  void stop() noexcept;
  void changed(std::string_view tenant) noexcept; // Names or collections of a tenant changed.
  void updated(const CollectionId& id, const CommitSnapshotRegistry* registry) noexcept;
  BucketCleanup::Status cleanupStatus() { return cleanup.status(); }
  Status status();
  Status status(const CollectionId& id);
  std::optional<S3ObjectStore::Stats> s3Stats();
};

} // namespace luxir
