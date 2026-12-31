// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include "luxir/server/LuxirNode.h"
#include "luxir/util/ApiError.h"

namespace example {

class NodeState final : public luxir::PluginNodeState {
public:
  const luxir::LuxirNode::Mode mode;
  std::atomic<int> queries{0};
  std::atomic<int> ops{0};
  std::atomic<int> routes{0};
  std::shared_ptr<std::atomic<bool>> stopped = std::make_shared<std::atomic<bool>>(false);
  // The writer generation this node holds for every collection: a writer
  // precondition "example:<generation>" holds only at this one.
  std::atomic<uint64_t> writerGeneration{1};
  // When positive, the generation moves on right after that many more checks
  // hold: a writer replaced while a request is being admitted.
  std::atomic<int> checksUntilMove{0};

  explicit NodeState(luxir::LuxirNode& node) : mode(node.getMode()) {}
  ~NodeState() noexcept override { stopped->store(true); }

  // The update gate: a collection this node handed off (by name) refuses
  // updates with not_writer, naming the node that writes it now.
  void handOff(const std::string& name, const std::string& successor) {
    std::lock_guard lock(handOffMutex);
    handedOff[name] = successor;
  }
  void takeBackAll() {
    std::lock_guard lock(handOffMutex);
    handedOff.clear();
  }
  void checkUpdate(const luxir::CollectionId& id) override {
    std::lock_guard lock(handOffMutex);
    if (auto it = handedOff.find(id.name); it != handedOff.end()) {
      throw luxir::ApiError(luxir::ErrorKind::FAILED_PRECONDITION, luxir::kNotWriter,
                            "collection '" + id.label() + "' is written by another node", {{"successor", it->second}});
    }
  }

  bool checkWriterPrecondition(const luxir::CollectionId& id, std::string_view precondition) override {
    constexpr std::string_view prefix = "example:";
    if (!precondition.starts_with(prefix)) return false;
    auto held = std::to_string(writerGeneration.load());
    if (precondition.substr(prefix.size()) != held) {
      throw luxir::ApiError(luxir::ErrorKind::FAILED_PRECONDITION, luxir::kEpochStale,
                            "collection '" + id.label() + "' is written at generation " + held, {{"epoch", held}});
    }
    if (checksUntilMove.load() > 0 && checksUntilMove.fetch_sub(1) == 1) writerGeneration++;
    return true;
  }

private:
  std::mutex handOffMutex;
  std::map<std::string, std::string> handedOff;
};

}  // namespace example
