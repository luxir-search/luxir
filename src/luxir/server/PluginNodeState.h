// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace luxir {

class LuxirNode;
class PluginRegistry;
struct CollectionId;

// Per-node plugin work. Construction starts it; destruction stops it.
//
// The engine asks every state its hooks below in registration order, only
// between the end of its construction and the start of its destruction. The
// hooks run on any thread, concurrently with each other and themselves: the
// transport threads, the task arena (a writer's serial admission), and the
// control executor (a schema change, under the writer's publication mutex).
// They must be cheap (an atomic load, a short lock) and must never block on
// I/O or call back into the node's writers. The node's list of states is held
// shared across a hook call, so a hook must not call LuxirNode::pluginState.
class PluginNodeState {
public:
  virtual ~PluginNodeState() noexcept = default;
  // The update gate, for a plugin that coordinates which node writes a
  // collection: throw (an ApiError, usually FAILED_PRECONDITION with
  // kNotWriter and fields that tell the caller where to go) to refuse an
  // update request or schema change to collection `id`; return to let it
  // through. The transports ask it before admission, before the collection
  // is resolved, and each writer asks it again when it admits the request,
  // before any of it is sequenced: a gate that closes in between still
  // refuses the request whole. Not asked for split, create, rename, delete,
  // or the commits, merges and maintenance the engine runs itself.
  virtual void checkUpdate(const CollectionId& id) { (void)id; }
  // A writer precondition an update request carries
  // (UpdateRequest.writer_precondition): an opaque value whose format a
  // plugin defines, such as the writer generation (epoch) the caller expects
  // this node to hold for `id`. Return false when the value is not this
  // plugin's; true when it is and it holds. Throw (an ApiError, usually
  // FAILED_PRECONDITION with a code of the plugin's) when it does not hold:
  // the request is refused before anything of it is admitted.
  virtual bool checkWriterPrecondition(const CollectionId& id, std::string_view precondition) {
    (void)id;
    (void)precondition;
    return false;
  }
};

// Owned by LuxirNode. Every exit destroys states explicitly in reverse order.
// A state is listed (and so asked its hooks) only once constructed, and is
// unlisted, after its in-flight hook calls return, before it is destroyed.
class PluginNodeStates {
  std::vector<std::pair<std::string, std::unique_ptr<PluginNodeState>>> states;
  mutable std::shared_mutex mutex;  // the list; held shared across hook calls
  std::atomic<size_t> listed = 0;   // states.size(), read without the lock

public:
  ~PluginNodeStates() { clear(); }
  // Called once, after the node has opened its collections.
  void create(LuxirNode& node, const PluginRegistry& plugins);
  void clear() noexcept;
  PluginNodeState* find(std::string_view name) const;
  // Whether a state checked `precondition` for `id` and it holds (the first
  // that claims it decides); a state's refusal propagates.
  bool checkWriterPrecondition(const CollectionId& id, std::string_view precondition) const;
  // Asks every state's checkUpdate; the first refusal propagates.
  void checkUpdate(const CollectionId& id) const;
  bool empty() const;
};

}  // namespace luxir
