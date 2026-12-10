// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <memory>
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

  bool checkWriterPrecondition(const luxir::CollectionId& id, std::string_view precondition) override {
    constexpr std::string_view prefix = "example:";
    if (!precondition.starts_with(prefix)) return false;
    auto held = std::to_string(writerGeneration.load());
    if (precondition.substr(prefix.size()) != held) {
      throw luxir::ApiError(luxir::ErrorKind::FAILED_PRECONDITION, "epoch_stale",
                            "collection '" + id.label() + "' is written at generation " + held, {{"epoch", held}});
    }
    if (checksUntilMove.load() > 0 && checksUntilMove.fetch_sub(1) == 1) writerGeneration++;
    return true;
  }
};

}  // namespace example
