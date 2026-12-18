// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace luxir {

// The node's control plane: administration (collection lifecycle, schema
// changes), replication transfers and timers, and detailed
// stats run here, FIFO, on a few dedicated OS threads (server.control_threads).
//
// Not a TBB arena on purpose. Control work blocks: fsync, catalog writes, a
// writer's close() draining its update graph, a replication file read. In an
// arena, a blocked task holds one of the global pool's workers, so the search
// arena (whose workers come from the same pool) would lose it, and a control
// arena large enough not to queue behind such a block would take more. These
// threads are outside the pool: they never take a worker from searches or
// indexing while blocked. A control thread waiting on a writer's graph
// enters the index arena through a reserved seat.
class ControlExecutor {
public:
  struct Stats {
    uint64_t threads = 0;
    uint64_t busy = 0;       // tasks running now
    uint64_t queued = 0;     // tasks waiting for a thread
    uint64_t completed = 0;  // tasks finished, including those that threw
  };

private:
  mutable std::mutex mutex;
  std::condition_variable wake;
  std::deque<std::move_only_function<void()>> tasks, priority;
  bool stopping = false;
  int width = 0;
  int reserved = 0; // Workers that only run priority tasks.
  int live = 0;  // threads not yet exited
  const char* prefix;
  std::atomic<uint64_t> busy{0};
  std::atomic<uint64_t> completed{0};
  std::vector<std::thread> threads;

  void push(std::move_only_function<void()> run, bool urgent);
  void runThread(int index);

public:
  // At least one ordinary worker. Threads are named <prefix><index> (the prefix
  // at most 10 characters, to fit the 15 a thread name allows).
  explicit ControlExecutor(int n, int reserved = 0, const char* prefix = "luxir_ctl_");
  ~ControlExecutor() { stop(); }
  ControlExecutor(const ControlExecutor&) = delete;
  ControlExecutor& operator=(const ControlExecutor&) = delete;

  // Queues f; it runs on a control thread. A throwing task is logged. Tasks
  // queued before or during stop() still run; enqueue once stop() has
  // drained the queue throws std::runtime_error.
  template <class F>
  void enqueue(F&& f) { push(std::move_only_function<void()>(std::forward<F>(f)), false); }

  template <class F>
  void enqueuePriority(F&& f) { push(std::move_only_function<void()>(std::forward<F>(f)), true); }

  // Runs every queued task, including ones they queue, then joins.
  void stop();
  Stats stats() const;
};

}  // namespace luxir
