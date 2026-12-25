// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CommitWaits.h"
#include "BucketSyncer.h"
#include "luxir/util/Signal.h"

namespace luxir {
namespace {
using Clock = CommitWaits::Clock;

Clock::time_point deadline(Clock::time_point time, uint64_t timeoutMs) {
  auto maximum = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::time_point::max() - time).count();
  return time + std::chrono::milliseconds((int64_t)std::min(timeoutMs, (uint64_t)maximum));
}

} // namespace

CommitWaits::Clock::time_point CommitWaits::deadlineAfter(uint64_t timeoutMs) const {
  return deadline(now(), timeoutMs);
}

bool CommitWaits::evaluate(Wait& wait, bool cancelled, bool removed) {
  auto it = collections.find(wait.name);
  const auto* current = it == collections.end() ? nullptr : &it->second;
  bool mismatch = current && current->commit && current->commit->incarnation != wait.commit.incarnation;
  bool expired = now() >= wait.deadline;
  if (auto* local = std::get_if<Local>(&wait.kind)) {
    auto fail = [&](ErrorKind kind, const char* code, const char* message) {
      local->result.error = ErrorInfo{kind, code, message};
      return true;
    };
    if (cancelled || closed || (removed && !following))
      return fail(ErrorKind::UNAVAILABLE, "stale_replica", "search floor wait cancelled or collection deleted");
    if (mismatch && (!following || expired))
      return fail(ErrorKind::FAILED_PRECONDITION, "commit_incarnation_mismatch", "min_commit belongs to a different collection incarnation");
    // A follower's removal or replacement is transient; wait it out.
    if (current && !current->error.empty() && !following)
      return fail(ErrorKind::UNAVAILABLE, "stale_replica", current->error.c_str());
    if (current && current->commit && !mismatch && current->commit->index_gen >= wait.commit.index_gen) {
      local->result.collection = current->collection.lock();
      if (!local->result.collection) return fail(ErrorKind::UNAVAILABLE, "stale_replica", "collection no longer available");
      return true;
    }
    if (expired) return fail(ErrorKind::UNAVAILABLE, "stale_replica", "min_commit was not available before min_commit_timeout_ms");
    return false;
  }
  if (auto* waiting = std::get_if<Bucket>(&wait.kind)) {
    auto& result = waiting->result;
    result = bucket->publication(wait.name.tenant, wait.commit);
    using Outcome = api::BucketResult::Outcome;
    if (closed || cancelled) {
      result.outcome = Outcome::CANCELLED;
      result.reason = closed || result.reason == "shutting down" ? "shutting down" : "";
      return true;
    }
    bool present = current && current->commit && !mismatch;
    if (!present) {
      auto member = collections.lower_bound({wait.name.tenant, {}});
      for (; member != collections.end() && member->first.tenant == wait.name.tenant; ++member) {
        if (member->second.commit && member->second.commit->incarnation == wait.commit.incarnation) {
          present = true;
          break;
        }
      }
    }
    if (!present) {
      result.outcome = Outcome::CANCELLED;
      result.reason = "removed";
    } else if (!result.outcome && expired) result.outcome = Outcome::TIMED_OUT;
    return result.outcome.has_value();
  }
  auto& replicas = std::get<Replicas>(wait.kind);
  replicas.result = source.progress(replicas.barrier, wait.name, wait.commit);
  using Outcome = api::ReplicaResult::Outcome;
  if (cancelled || closed || !current || !current->commit || mismatch) replicas.result.outcome = Outcome::CANCELLED;
  else if (replicas.result.serving >= replicas.result.wanted) replicas.result.outcome = Outcome::SATISFIED;
  else if (expired) replicas.result.outcome = Outcome::TIMED_OUT;
  else return false;
  return true;
}

void CommitWaits::finish(Pending& ready) {
  for (auto& wait : ready) try {
    if (auto* local = std::get_if<Local>(&wait->kind)) local->complete(std::move(local->result));
    else if (auto* replicas = std::get_if<Replicas>(&wait->kind)) {
      Signal::emit("replicaWaitCompleted", &replicas->result);
      replicas->complete(replicas->result);
    } else {
      auto& bucket = std::get<Bucket>(wait->kind);
      Signal::emit("bucketWaitCompleted", &bucket.result);
      bucket.complete(bucket.result);
    }
  } catch (const std::exception& e) { LOG_WARN("Commit wait completion failed: {}", e.what()); }
    catch (...) { LOG_WARN("Commit wait completion failed"); }
}

void CommitWaits::armLocked() {
  if (deadlines.empty()) return;
  // Convert the injected clock's remaining duration to the scheduler clock.
  // A test clock may be anywhere on its timeline; never arm a real past deadline
  // repeatedly while that clock is stopped.
  auto next = deadlines.begin()->first.first;
  if (allWaits) if (auto expiry = source.nextExpiry()) next = std::min(next, *expiry);
  auto delay = next - now();
  auto time = Clock::now();
  auto due = delay <= Clock::duration::zero() ? time : time + std::min(delay, Clock::time_point::max() - time);
  DeadlineScheduler::global().arm(timer, due);
}

void CommitWaits::retireLocked(const Wait& wait) {
  deadlines.erase({wait.deadline, wait.id});
  if (std::holds_alternative<Bucket>(wait.kind)) bucket->unwant(wait.name.tenant, wait.commit);
  if (auto replicas = std::get_if<Replicas>(&wait.kind); replicas && replicas->barrier.all) allWaits--;
}

void CommitWaits::checkLocked(const CollectionId& name, Pending& ready, bool removed, bool bucketOnly) {
  auto it = waits.find(name);
  if (it == waits.end()) return;
  std::erase_if(it->second, [&](const auto& wait) {
    if (bucketOnly && !std::holds_alternative<Bucket>(wait->kind)) return false;
    if (!evaluate(*wait, false, removed)) return false;
    retireLocked(*wait);
    ready.push_back(wait);
    return true;
  });
  if (it->second.empty()) waits.erase(it);
}

void CommitWaits::admit(std::shared_ptr<Wait> wait, std::stop_token stop) {
  Pending ready;
  {
    std::lock_guard lock(mutex);
    if (evaluate(*wait, stop.stop_requested())) ready.push_back(wait);
    else {
      if (std::holds_alternative<Bucket>(wait->kind)) bucket->want(wait->name.tenant, wait->commit);
      wait->id = ++nextWait;
      waits[wait->name].push_back(wait);
      if (auto replicas = std::get_if<Replicas>(&wait->kind); replicas && replicas->barrier.all) allWaits++;
      deadlines.emplace(std::pair{wait->deadline, wait->id}, wait->name);
      armLocked();
    }
  }
  if (!ready.empty()) { finish(ready); return; }
  wait->cancellation.emplace(stop, [this, name = wait->name, id = wait->id] { cancel(name, id); });
  if (floorParked && std::holds_alternative<Local>(wait->kind)) floorParked();
  Signal::emit(std::holds_alternative<Bucket>(wait->kind) ? "bucketWaitParked" : "replicationWaitParked");
  if (!std::holds_alternative<Local>(wait->kind)) return;
  FloorParkedHook hook;
  {
    std::lock_guard lock(hookMutex);
    hook = floorParkedHook;
    if (hook) hookCalls++;
  }
  if (!hook) return;
  // The wait is parked and live: a failing hook must not turn into an error
  // for the caller, who would then abandon a wait the scheduler still owns.
  try { hook(wait->name); }
  catch (const std::exception& e) { LOG_WARN("Floor parked hook failed for '{}': {}", wait->name.label(), e.what()); }
  catch (...) { LOG_WARN("Floor parked hook failed for '{}'", wait->name.label()); }
  hook = nullptr;
  { std::lock_guard lock(hookMutex); hookCalls--; }
  hookIdle.notify_all();
}

void CommitWaits::setFloorParkedHook(FloorParkedHook hook) {
  std::unique_lock lock(hookMutex);
  floorParkedHook = std::move(hook);
  // Returns once no call of the previous hook is running, so the caller may
  // then destroy what it captured. Must not be called from inside a hook.
  hookIdle.wait(lock, [&] { return hookCalls == 0; });
}

void CommitWaits::awaitCommit(CollectionId name, CommitId floor, Clock::time_point deadline,
                              std::stop_token stop, std::function<void(CommitResult)> complete) {
  auto wait = std::make_shared<Wait>();
  wait->name = std::move(name); wait->commit = std::move(floor); wait->deadline = deadline;
  wait->kind = Local{std::move(complete), {}};
  admit(std::move(wait), stop);
}

CommitWaits::ReplicaWait CommitWaits::prepareReplicas(CollectionId name, CommitId commit,
    const api::ReplicaRequirement& requirement, Clock::time_point deadline, ReplicationSource::Members members) {
  auto captured = source.capture(requirement, name, commit, members);
  return {std::move(name), std::move(commit), deadline, std::move(captured)};
}

void CommitWaits::awaitReplicas(CollectionId name, CommitId commit, const api::ReplicaRequirement& requirement,
    Clock::time_point deadline, std::stop_token stop, std::function<void(api::ReplicaResult)> complete) {
  awaitReplicas(prepareReplicas(std::move(name), std::move(commit), requirement, deadline), stop, std::move(complete));
}

void CommitWaits::awaitReplicas(ReplicaWait spec, std::stop_token stop, std::function<void(api::ReplicaResult)> complete) {
  auto wait = std::make_shared<Wait>();
  wait->kind = Replicas{std::move(spec.barrier), std::move(complete), {}};
  wait->name = std::move(spec.name); wait->commit = std::move(spec.commit); wait->deadline = spec.deadline;
  admit(std::move(wait), stop);
}

void CommitWaits::validate(const Options& options) const {
  if (options.bucket && !bucket) throw RequestError("wait_for_bucket requires bucket sync", "bucket_sync_disabled");
  if (options.replicas) ReplicationSource::validate(*options.replicas);
}

CommitWaits::Publication CommitWaits::preparePublication(CollectionId name, CommitId commit,
    const Options& options, ReplicationSource::Members members) {
  auto completed = now();
  Publication wait;
  if (options.replicas) {
    wait.replicasDeadline = deadline(completed, options.replicasTimeout.value_or(30000));
    wait.replicas = source.capture(*options.replicas, name, commit, members);
  }
  if (options.bucket) wait.bucketDeadline = deadline(completed, options.bucketTimeout.value_or(30000));
  wait.name = std::move(name);
  wait.commit = std::move(commit);
  return wait;
}

void CommitWaits::awaitBucket(CollectionId name, CommitId commit, Clock::time_point deadline, std::stop_token stop,
                              std::function<void(api::BucketResult)> complete) {
  auto wait = std::make_shared<Wait>();
  wait->kind = Bucket{std::move(complete), {}};
  wait->name = std::move(name);
  wait->commit = std::move(commit);
  wait->deadline = deadline;
  admit(std::move(wait), stop);
}

void CommitWaits::awaitPublication(Publication spec, std::stop_token stop, std::function<void(PublicationResult)> complete) {
  struct Join {
    std::mutex mutex;
    PublicationResult result;
    size_t remaining = 0;
    std::function<void(PublicationResult)> complete;
  };
  auto count = (size_t)spec.replicas.has_value() + spec.bucketDeadline.has_value();
  if (!count) { complete({}); return; }
  auto join = std::make_shared<Join>();
  join->remaining = count;
  join->complete = std::move(complete);
  auto ended = [join](auto member, auto outcome) {
    {
      std::lock_guard lock(join->mutex);
      join->result.*member = outcome;
      if (--join->remaining) return;
    }
    join->complete(std::move(join->result));
  };
  if (spec.replicas) {
    awaitReplicas({spec.name, spec.commit, spec.replicasDeadline, std::move(*spec.replicas)}, stop,
                  [ended](api::ReplicaResult result) { ended(&PublicationResult::replicas, result); });
  }
  if (spec.bucketDeadline) {
    awaitBucket(std::move(spec.name), std::move(spec.commit), *spec.bucketDeadline, stop,
                [ended](api::BucketResult result) { ended(&PublicationResult::bucket, result); });
  }
}

void CommitWaits::checkBucketLocked(std::string_view tenant, Pending& ready) {
  for (auto it = waits.lower_bound({std::string(tenant), {}}); it != waits.end() && it->first.tenant == tenant;) {
    auto name = (it++)->first;
    checkLocked(name, ready, false, true);
  }
}

void CommitWaits::bucketChanged(std::optional<std::string_view> tenant) {
  Pending ready;
  {
    std::lock_guard lock(mutex);
    if (tenant) checkBucketLocked(*tenant, ready);
    else for (auto it = waits.begin(); it != waits.end();) {
      auto name = (it++)->first;
      checkLocked(name, ready, false, true);
    }
  }
  finish(ready);
}

void CommitWaits::registered(const CollectionId& name, const std::shared_ptr<Collection>& collection, uint64_t revision) noexcept {
  unused(revision);
  try {
    Pending ready;
    {
      std::lock_guard lock(mutex);
      auto& state = collections[name];
      if (state.collection.lock() != collection) state = {collection, {}, 0, {}};
      state.refresh();
      checkLocked(name, ready);
      if (bucket) checkBucketLocked(name.tenant, ready);
    }
    finish(ready);
  } catch (...) { LOG_ERROR("Commit wait registration notification failed"); }
}

void CommitWaits::remapped(std::string_view tenant, uint64_t revision, std::span<const Binding> changes) noexcept {
  unused(revision);
  try {
    Pending ready;
    {
      std::lock_guard lock(mutex);
      for (const auto& change : changes) {
        if (change.collection) {
          auto& state = collections[change.id];
          state = {change.collection, {}, 0, {}};
          state.refresh();
        } else collections.erase(change.id);
      }
      for (const auto& change : changes) checkLocked(change.id, ready, !change.collection);
      if (bucket) checkBucketLocked(tenant, ready);
    }
    finish(ready);
  } catch (...) { LOG_ERROR("Commit wait mapping notification failed"); }
}

void CommitWaits::updated(const CollectionId& name, const Collection& collection,
                          const CommitSnapshotRegistry*) noexcept {
  try {
    Pending ready;
    {
      std::lock_guard lock(mutex);
      auto it = collections.find(name);
      if (it == collections.end() || it->second.collection.lock().get() != &collection) return;
      it->second.refresh();
      checkLocked(name, ready);
    }
    finish(ready);
  } catch (...) { LOG_ERROR("Commit wait publication notification failed"); }
}

void CommitWaits::removed(const CollectionId& name, uint64_t revision) noexcept {
  unused(revision);
  try {
    Pending ready;
    {
      std::lock_guard lock(mutex);
      collections.erase(name);
      checkLocked(name, ready, true);
      if (bucket) checkBucketLocked(name.tenant, ready);
    }
    finish(ready);
  } catch (...) { LOG_ERROR("Commit wait deletion notification failed"); }
}

void CommitWaits::cancel(const CollectionId& name, uint64_t id) {
  Pending ready;
  {
    std::lock_guard lock(mutex);
    auto it = waits.find(name);
    if (it == waits.end()) return;
    std::erase_if(it->second, [&](const auto& wait) {
      if (wait->id != id) return false;
      evaluate(*wait, true);
      retireLocked(*wait);
      ready.push_back(wait);
      return true;
    });
    if (it->second.empty()) waits.erase(it);
  }
  finish(ready);
}

void CommitWaits::acknowledged(const CollectionId* name) {
  if (!name) { poll(); return; }
  Pending ready;
  {
    std::lock_guard lock(mutex);
    checkLocked(*name, ready);
  }
  finish(ready);
}

void CommitWaits::poll() {
  Pending ready;
  {
    std::lock_guard lock(mutex);
    for (auto it = waits.begin(); it != waits.end();) {
      auto name = (it++)->first;
      checkLocked(name, ready);
    }
    armLocked();
  }
  finish(ready);
}

void CommitWaits::close() {
  Pending ready;
  {
    std::lock_guard lock(mutex);
    closed = true;
    for (auto& [name, pending] : waits) for (auto& wait : pending) {
      evaluate(*wait, true);
      retireLocked(*wait);
      ready.push_back(wait);
    }
    waits.clear(); deadlines.clear(); allWaits = 0;
  }
  DeadlineScheduler::global().detach(timer);
  finish(ready);
  setFloorParkedHook(nullptr);
}
CommitWaits::~CommitWaits() { close(); }
}
