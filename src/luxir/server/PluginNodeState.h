// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace luxir {

class LuxirNode;
class PluginRegistry;
struct CollectionId;

// Per-node plugin work. Construction starts it; destruction stops it.
class PluginNodeState {
public:
  virtual ~PluginNodeState() noexcept = default;
  // A writer precondition an update request carries
  // (UpdateRequest.writer_precondition): an opaque value whose format a
  // plugin defines, such as the writer generation (epoch) the caller expects
  // this node to hold for `id`. Return false when the value is not this
  // plugin's; true when it is and it holds. Throw (an ApiError, usually
  // FAILED_PRECONDITION with a code of the plugin's) when it does not hold:
  // the request is refused before anything of it is admitted. Called on
  // transport threads, concurrently.
  virtual bool checkWriterPrecondition(const CollectionId& id, std::string_view precondition) {
    (void)id;
    (void)precondition;
    return false;
  }
};

// Owned by LuxirNode. Every exit destroys states explicitly in reverse order.
class PluginNodeStates {
  std::vector<std::pair<std::string, std::unique_ptr<PluginNodeState>>> states;

public:
  ~PluginNodeStates() { clear(); }
  // Called once, after the node has opened its collections.
  void create(LuxirNode& node, const PluginRegistry& plugins);
  void clear() noexcept;
  PluginNodeState* find(std::string_view name) const;
  // Whether a state checked `precondition` for `id` and it holds (the first
  // that claims it decides); a state's refusal propagates.
  bool checkWriterPrecondition(const CollectionId& id, std::string_view precondition) const;
};

}  // namespace luxir
