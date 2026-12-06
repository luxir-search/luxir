// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace luxir {

// Backend-owned blocking I/O executor. The queue is not bounded here: a refusal would surface as a
// read failure, and callers already bound what they queue (the cache issues at most a file's source
// concurrency per file).
class ReadIOPool {
  struct State;
  std::shared_ptr<State> state;
  std::vector<std::thread> workers;
  void stop() noexcept;
public:
  explicit ReadIOPool(uint32_t threads);
  ~ReadIOPool();  // Drains accepted work.
  ReadIOPool(const ReadIOPool&) = delete;
  ReadIOPool& operator=(const ReadIOPool&) = delete;
  uint32_t concurrency() const noexcept { return (uint32_t)workers.size(); }
  // False only once the pool is stopping; allocation may throw. Accepted tasks must not throw.
  bool enqueue(std::function<void()> task);
};

} // namespace luxir
