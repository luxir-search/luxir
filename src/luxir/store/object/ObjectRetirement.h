// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectStore.h"

#include <thread>

namespace luxir {

// Only the writer's retirement lists submit keys. A local range source can
// outlive the retention window, so its lease keeps the retired key readable.
class ObjectRetirement {
  struct State;
  struct Lease;

  std::shared_ptr<State> state; // Leases may outlive the worker.
  std::jthread worker; // Joins before state is released.

  void run(ObjectStore& store, std::stop_token stop);
public:
  struct Stats {
    uint64_t dropped = 0; // Hints dropped at the queue limit.
    uint64_t pending = 0; // All queued, held and in-flight retirements.
    uint64_t retrying = 0; // Entries on the retry lists, a subset of pending.
  };

  explicit ObjectRetirement(std::shared_ptr<ObjectStore> store,
                            std::chrono::milliseconds shortDelay = std::chrono::seconds(1),
                            std::chrono::milliseconds longDelay = std::chrono::minutes(5));
  std::shared_ptr<void> hold(std::string_view key);
  void retire(std::string key, std::stop_token owner);
  bool beginTreeRemoval(const std::string& prefix);
  void endTreeRemoval(const std::string& prefix);
  Stats stats() const;
};

} // namespace luxir
