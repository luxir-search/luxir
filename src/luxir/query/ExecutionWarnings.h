// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace luxir {
// Execution may warn from parallel workers. Sinks deduplicate by code and message.
class ExecutionWarnings {
public:
  virtual void warnOnce(std::string_view code, std::string_view message) = 0;
  virtual ~ExecutionWarnings() = default;
};

struct ExecutionWarning {
  std::string code;
  std::string message;
};

// Records one preparation subtree, including warnings replayed by its children.
class WarningCapture final : public ExecutionWarnings {
  ExecutionWarnings* parent;
  std::mutex mutex;
  std::vector<ExecutionWarning> warnings;
public:
  explicit WarningCapture(ExecutionWarnings* parent) : parent(parent) {}

  void warnOnce(std::string_view code, std::string_view message) override {
    {
      std::lock_guard lock(mutex);
      for (const auto& warning : warnings) {
        if (warning.code == code && warning.message == message) return;
      }
      warnings.push_back({std::string(code), std::string(message)});
    }
    if (parent) parent->warnOnce(code, message);
  }

  // All prepare workers have joined before the caller takes the warnings.
  std::vector<ExecutionWarning> take() && { return std::move(warnings); }
};
}
