// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <stop_token>
#include "ReplicationSource.h"
#include "luxir/util/DeadlineScheduler.h"

namespace luxir {
class BucketSyncer;
// Node-local publication floors and replica visibility barriers. Callbacks run
// after unlocking and must only dispatch work, never block the publication feed.
class CommitWaits : public CollectionEvents {
public:
  using Clock = ReplicationSource::Clock;
  using Now = ReplicationSource::Now;
  struct ReplicaWait {
    CollectionId name;
    CommitId commit;
    Clock::time_point deadline;
    ReplicationSource::Barrier barrier;
  };
  struct Options {
    std::optional<api::ReplicaRequirement> replicas;
    std::optional<uint64_t> replicasTimeout;
    bool bucket = false;
    std::optional<uint64_t> bucketTimeout;

    explicit operator bool() const { return replicas || bucket; }
    template<class Params> static Options from(const Params& params) {
      return {params.wait_for_replicas, params.wait_for_replicas_timeout_ms,
              params.wait_for_bucket, params.wait_for_bucket_timeout_ms};
    }
  };
  struct Publication {
    std::optional<ReplicationSource::Barrier> replicas;
    Clock::time_point replicasDeadline;
    std::optional<Clock::time_point> bucketDeadline;
    CollectionId name;
    CommitId commit;
  };
  struct PublicationResult {
    std::optional<api::ReplicaResult> replicas;
    std::optional<api::BucketResult> bucket;

    template<class Response> void apply(Response& response) const {
      response.replicas = replicas;
      response.bucket = bucket;
    }
  };
  struct CommitResult {
    std::shared_ptr<Collection> collection;
    std::optional<ErrorInfo> error;
  };
private:
  struct Local {
    std::function<void(CommitResult)> complete;
    CommitResult result;
  };
  struct Replicas {
    ReplicationSource::Barrier barrier;
    std::function<void(api::ReplicaResult)> complete;
    api::ReplicaResult result;
  };
  struct Bucket {
    std::function<void(api::BucketResult)> complete;
    api::BucketResult result;
  };
  struct Wait {
    uint64_t id = 0;
    CollectionId name;
    CommitId commit;
    Clock::time_point deadline;
    std::variant<Local, Replicas, Bucket> kind;
    std::optional<std::stop_callback<std::function<void()>>> cancellation;
  };
  using Pending = std::vector<std::shared_ptr<Wait>>;
  std::mutex mutex;
  std::map<CollectionId, CollectionPublication> collections;
  std::map<CollectionId, Pending> waits;
  std::map<std::pair<Clock::time_point, uint64_t>, CollectionId> deadlines;
  ReplicationSource& source;
  BucketSyncer* bucket = nullptr;
  std::function<void()> floorParked; // A request waits for a commit that this node has not observed.
  bool following;
  Now now;
  bool closed = false;
  uint64_t nextWait = 0;
  size_t allWaits = 0;
  DeadlineScheduler::Slot timer{[this] { poll(); }};
  bool evaluate(Wait& wait, bool cancelled = false, bool removed = false);
  void retireLocked(const Wait& wait);
  void checkLocked(const CollectionId& name, Pending& ready, bool removed = false, bool bucketOnly = false);
  void checkBucketLocked(std::string_view tenant, Pending& ready);
  void awaitBucket(CollectionId name, CommitId commit, Clock::time_point deadline, std::stop_token stop,
                   std::function<void(api::BucketResult)> complete);
  void admit(std::shared_ptr<Wait> wait, std::stop_token stop);
  void cancel(const CollectionId& name, uint64_t id);
  void armLocked();
  static void finish(Pending& ready);
public:
  CommitWaits(ReplicationSource& source, bool following, Now now = Clock::now)
      : source(source), following(following), now(std::move(now)) {}
  ~CommitWaits();
  void setBucket(BucketSyncer& syncer) { bucket = &syncer; }
  void onFloorParked(std::function<void()> callback) { floorParked = std::move(callback); }
  void validate(const Options& options) const;
  Publication preparePublication(CollectionId name, CommitId commit, const Options& options,
                                 ReplicationSource::Members members = ReplicationSource::Members::SERVING);
  void awaitPublication(Publication spec, std::stop_token stop, std::function<void(PublicationResult)> complete);
  void bucketChanged(std::optional<std::string_view> tenant);
  Clock::time_point deadlineAfter(uint64_t timeoutMs) const;
  void awaitCommit(CollectionId name, CommitId floor, Clock::time_point deadline,
                   std::stop_token stop, std::function<void(CommitResult)> complete);
  ReplicaWait prepareReplicas(CollectionId name, CommitId commit, const api::ReplicaRequirement& requirement,
                             Clock::time_point deadline,
                             ReplicationSource::Members members = ReplicationSource::Members::SERVING);
  void awaitReplicas(ReplicaWait spec, std::stop_token stop, std::function<void(api::ReplicaResult)> complete);
  void awaitReplicas(CollectionId name, CommitId commit, const api::ReplicaRequirement& requirement,
                     Clock::time_point deadline, std::stop_token stop, std::function<void(api::ReplicaResult)> complete);
  void registered(const CollectionId& name, const std::shared_ptr<Collection>& collection, uint64_t revision = 0) noexcept override;
  void remapped(std::string_view tenant, uint64_t revision, std::span<const Binding> changes) noexcept override;
  void updated(const CollectionId& name, const Collection& collection,
               const CommitSnapshotRegistry* = nullptr) noexcept override;
  void removed(const CollectionId& name, uint64_t revision = 0) noexcept override;
  // Called for acks and expiry, and after advancing an injected clock in tests.
  // `name` null: acknowledgments of any collection changed (e.g. expiry).
  void acknowledged(const CollectionId* name);
  void poll();
  void close();
  // Runs whenever a request parks waiting for a commit of a collection that
  // this node has not observed yet (a search's min_commit): a publisher that
  // pulls commits from elsewhere (a replica refresher) can fetch at once
  // instead of on its next interval. Waits for replicas or a bucket do not
  // call it. It runs outside the lock on the thread that parks the wait (a
  // transport thread or the task arena), possibly on several at once: it
  // must only dispatch, never block or wait on I/O. An exception from it is
  // logged. Replacing or clearing the hook (also done by close()) returns
  // after in-flight calls of the old one finish, so the owner may then
  // destroy what it captured; do not call it from a hook.
  using FloorParkedHook = std::function<void(const CollectionId&)>;
  void setFloorParkedHook(FloorParkedHook hook);
private:
  std::mutex hookMutex;
  std::condition_variable hookIdle;
  size_t hookCalls = 0;
  FloorParkedHook floorParkedHook;
};
}
