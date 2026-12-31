// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "SearchRequest.h"
#include "SearchScheduler.h"
#include "luxir/server/LuxirNode.h"

namespace luxir {

class LuxirNode;
class RootOp;
struct SearchConfig;

/// Each LuxirNode owns a SearchEngine, the main entry point for search requests.
//
class SearchEngine {
  LuxirNode& node;
  uint64_t readPinLimit = 0; // Resolved once from the storage stack, independent of request heap memory.
  // Query memory of every running request, against the node-wide ceiling.
  NodeRequestMemory requestMemory;
  SearchScheduler scheduler;

  // Prepares and executes one round of the request, up to the end of its last
  // task. Each round counts as a search execution.
  void runBody(SearchRequest& req);
  // Runs rounds until the request ends or waits for a stream.  True if they
  // had no error.
  bool runRounds(SearchRequest& req);
  // Continues the request after its last stream, on an arena worker.
  void enqueueRounds(SearchRequest& req);
  // Records how long the search waited to start.
  void countWait(SearchRequest& req);
  // Answers a request that was stopped or reached its deadline before it ran.
  void endUnstarted(SearchRequest& req) noexcept;
  friend class SearchRequest;
  // Runs submit() on another thread, isolating its waits: where the scheduler
  // places a search with a shape, else on an arena worker.
  void enqueueSubmit(SearchRequest& req, int32_t maxParallel);
  RootOp* prepare(SearchRequest& req);

  /// get needed resources such as the index reader and schema
  void getResources(SearchRequest& req);

public:
  explicit SearchEngine(LuxirNode& node);
  uint64_t requestPinBytes() const { return readPinLimit; }
  NodeRequestMemory& nodeRequestMemory() { return requestMemory; }

  const SearchConfig& searchConfig() const;
  LuxirNode& getNode() const { return node; }
  Metrics& metrics() const;

  // Prepare through the ordinary parser/planner, without running calculators.
  // As a search in `tenant` would resolve it.
  std::vector<std::string> explain(const ReqProto& proto, std::string tenant);

  // Whether dispatch() may execute the query on the calling thread.  An
  // in-process caller relies on it (MAY_EXECUTE): dispatch() returns with the
  // query done.  An HTTP io shard may execute cheap ones, which saves a
  // scheduler hop, but a slow one would hold up its other connections.  A gRPC
  // completion-queue thread may not (OFFLOAD): gRPC offers a connection's new
  // calls to its preferred queue first, so a query run there would serialize
  // the concurrent calls multiplexed on that connection.
  enum class Receiver { MAY_EXECUTE, MAY_EXECUTE_CHEAP, OFFLOAD };

  // Transport entry point: route the request by max_parallel, then submit().
  // With MAY_EXECUTE, 0 starts inline and adaptively uses idle cores, -1
  // publishes every sibling, -2 stays serial inline, and 1 enqueues serial
  // work on the arena. MAY_EXECUTE_CHEAP differs in that 0 only starts inline
  // if the search is cheap. OFFLOAD takes every value off the thread. For
  // these two the scheduler places what does not run inline.
  void dispatch(SearchRequest& req, int32_t maxParallel, Receiver receiver);

  // Synchronous execution on the calling thread (dispatch() routes here).
  // 0 = adaptive, -1 = every sibling, 1 / -2 = serial.
  void submit(SearchRequest& req, int32_t maxParallel = 0);
  // bool converts to int silently and would flip meaning (false -> 0);
  // force old call sites to say what they mean.
  void submit(SearchRequest& req, bool) = delete;

  // Finishes the searches that still wait for a thread, and refuses more.
  void stopScheduling() { scheduler.stop(); }
  SearchScheduler::Stats schedulerStats() const { return scheduler.stats(); }

  SearchEngine(const SearchEngine&) = delete;
  SearchEngine& operator=(const SearchEngine&) = delete;
};

} // namespace luxir
