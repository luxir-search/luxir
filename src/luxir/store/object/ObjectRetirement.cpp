// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ObjectRetirement.h"

#include "luxir/util/log.h"
#include <condition_variable>
#include <list>
#include <map>
#include <mutex>
#include <set>

namespace luxir {

struct ObjectRetirement::State {
  using Clock = std::chrono::steady_clock;
  using Queue = std::list<std::string_view>; // Names refer to the corresponding map keys.
  struct Retirement {
    std::stop_token owner; // The registry cancels retirement on detach or fencing.
    Queue::iterator position;
    Clock::time_point retryAfter = Clock::time_point::min();
    bool started = false; // Once a DELETE is sent, new opens cannot lease this key.
  };
  struct Key {
    size_t leases = 0;
    std::optional<Retirement> retirement;
  };

  std::mutex mutex;
  std::condition_variable_any wake;
  std::map<std::string, Key, std::less<>> keys;
  std::set<std::string, std::less<>> removingTrees;
  std::atomic<uint64_t> dropped = 0;
  Queue held; // Retired keys with leases.
  Queue ready;
  Queue retries; // Ordered by deadline.
};

struct ObjectRetirement::Lease {
  std::shared_ptr<State> state;
  std::string_view key; // The map keeps this key until the lease count reaches zero.

  explicit Lease(std::shared_ptr<State> state) : state(std::move(state)) {}
  ~Lease() {
    if (key.empty()) return;
    std::lock_guard lock(state->mutex);
    auto entry = state->keys.find(key);
    if (--entry->second.leases) return;
    auto& retirement = entry->second.retirement;
    if (!retirement) {
      state->keys.erase(entry);
      return;
    }
    state->ready.splice(state->ready.end(), state->held, retirement->position);
    state->wake.notify_one();
  }
};

ObjectRetirement::ObjectRetirement(std::shared_ptr<ObjectStore> store)
    : state(std::make_shared<State>()), worker([this, store = std::move(store)](std::stop_token stop) {
        run(*store, stop);
      }) {}

std::shared_ptr<void> ObjectRetirement::hold(std::string_view key) {
  auto lease = std::make_shared<Lease>(state);
  std::lock_guard lock(state->mutex);
  if (!state->removingTrees.empty()) {
    auto slash = key.rfind('/');
    if (slash != key.npos && state->removingTrees.contains(key.substr(0, slash + 1))) return {};
  }
  auto entry = state->keys.find(key);
  if (entry == state->keys.end()) entry = state->keys.try_emplace(std::string(key)).first;
  auto& value = entry->second;
  if (value.retirement && value.retirement->started) return {};
  ++value.leases;
  lease->key = entry->first;
  if (value.retirement && value.leases == 1) {
    state->held.splice(state->held.begin(), state->ready, value.retirement->position);
  }
  return lease;
}

void ObjectRetirement::retire(std::string key, std::stop_token owner) {
  std::lock_guard lock(state->mutex);
  if (owner.stop_requested()) return;
  auto entry = state->keys.find(key);
  if (entry != state->keys.end() && entry->second.retirement) {
    entry->second.retirement->owner = owner;
    return;
  }
  // Dropped hints are rediscovered by the next writer claim's older-epoch sweep.
  if (state->held.size() + state->ready.size() + state->retries.size() >= 65'536) {
    state->dropped.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  bool inserted = entry == state->keys.end();
  if (inserted) entry = state->keys.try_emplace(std::move(key)).first;
  auto& value = entry->second;
  auto& queue = value.leases ? state->held : state->ready;
  try {
    auto position = queue.insert(queue.end(), entry->first);
    value.retirement.emplace(State::Retirement{owner, position});
  } catch (...) {
    if (inserted) state->keys.erase(entry);
    throw;
  }
  if (!value.leases) state->wake.notify_one();
}

bool ObjectRetirement::beginTreeRemoval(const std::string& prefix) {
  std::lock_guard lock(state->mutex);
  state->removingTrees.insert(prefix);
  for (auto it = state->keys.lower_bound(prefix); it != state->keys.end() && it->first.starts_with(prefix); ++it) {
    if (it->second.leases) return false;
  }
  return true;
}

void ObjectRetirement::endTreeRemoval(const std::string& prefix) {
  std::lock_guard lock(state->mutex);
  state->removingTrees.erase(prefix);
}

uint64_t ObjectRetirement::droppedHints() const {
  return state->dropped.load(std::memory_order_relaxed);
}

void ObjectRetirement::run(ObjectStore& store, std::stop_token stop) {
  using namespace std::chrono_literals;
  std::unique_lock lock(state->mutex);
  auto& ready = state->ready;
  auto& retries = state->retries;
  auto hasNewWork = [&] { return !ready.empty(); };
  bool preferRetry = true;
  while (!stop.stop_requested()) {
    auto retryAt = retries.empty() ? State::Clock::time_point::max()
                                   : state->keys.find(retries.front())->second.retirement->retryAfter;
    bool takeRetry = retryAt <= State::Clock::now() && (preferRetry || ready.empty());
    auto& queue = takeRetry ? retries : ready;
    if (queue.empty()) {
      if (retries.empty()) state->wake.wait(lock, stop, hasNewWork);
      else state->wake.wait_until(lock, stop, retryAt, hasNewWork);
      continue;
    }
    auto entry = state->keys.find(queue.front());
    auto& retirement = *entry->second.retirement;
    if (retirement.owner.stop_requested()) {
      queue.pop_front();
      state->keys.erase(entry);
      continue;
    }

    preferRetry = !takeRetry;
    retirement.started = true;
    auto owner = retirement.owner;
    lock.unlock();
    std::stop_source cancel;
    std::stop_callback shutdown(stop, [&] { cancel.request_stop(); });
    std::stop_callback fenced(owner, [&] { cancel.request_stop(); });
    bool retry = false;
    try { store.remove(entry->first, cancel.get_token()); }
    catch (const std::exception& e) {
      retry = !cancel.stop_requested();
      if (retry) LOG_WARN("Object retirement for '{}': {}", entry->first, e.what());
    }

    lock.lock();
    // A cancelled attempt may have been superseded by a fresh retirement hint.
    if (owner.stop_requested() && !retirement.owner.stop_requested()) {
      ready.splice(ready.end(), queue, retirement.position);
    } else if (retry) {
      retirement.retryAfter = State::Clock::now() + 1s;
      retries.splice(retries.end(), queue, retirement.position);
    } else {
      queue.erase(retirement.position);
      state->keys.erase(entry);
    }
  }
}

} // namespace luxir
