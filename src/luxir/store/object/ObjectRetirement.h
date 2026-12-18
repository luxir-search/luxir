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

  std::shared_ptr<State> state;
  std::jthread worker;

  void run(ObjectStore& store, std::stop_token stop);
public:
  explicit ObjectRetirement(std::shared_ptr<ObjectStore> store);
  std::shared_ptr<void> hold(std::string_view key);
  void retire(std::string key, std::stop_token owner);
  bool beginTreeRemoval(const std::string& prefix);
  void endTreeRemoval(const std::string& prefix);
  uint64_t droppedHints() const;
};

} // namespace luxir
