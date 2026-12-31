// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <latch>
#include <optional>
#include <oneapi/tbb/info.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/generic/async_generic_service.h>
#include "LuxirNode.h"
#include "ListenerRole.h"
#include "UnixSocket.h"

namespace luxir {

class GRPCServer {
  std::stop_source stopping;
  std::atomic<bool> startupFailed{false};
  std::mutex shutdownMutex;
  // How long shutdown() lets open calls finish before gRPC cancels them; 0 waits for all.
  std::chrono::milliseconds drainTimeout;
public:
  std::stop_token stopToken() const { return stopping.get_token(); }
  // gRPC performance guidelines suggest having numcpu threads and 2 threads per completion queue.
  // Default to half the available logical CPUs, respecting CPU affinity.
  // https://grpc.io/docs/guides/performance/
  // port: The TCP port to listen on. Use 0 for dynamic port allocation (useful for
  // testing), or <0 for no TCP listener (needs listenUnix()).
  // streamBufferBytes <= 0 means "use server.stream_buffer_bytes from the node
  // config" (per-connection response buffering cap; see ServerConfig).
  GRPCServer(LuxirNode& node, int nthreads = std::max(1, oneapi::tbb::info::default_concurrency() / 2),
             int port = 0, int64_t streamBufferBytes = -1);

  /// Per-call cap on buffered response bytes (flow-control high-water mark).
  int64_t streamBufferBytes() const { return streamBufferBytes_; }

  /// Before run(): the bind address, which services this listener serves,
  /// and its TLS settings (disabled: plaintext).  Defaults: 127.0.0.1, ALL,
  /// plaintext.
  void listen(std::string host, ListenerRole listenerRole, TlsConfig tlsConfig = {}) {
    bindHost = std::move(host);
    role = listenerRole;
    tls = std::move(tlsConfig);
  }
  ListenerRole getRole() const { return role; }

  /// Before run(): also listen on a Unix domain socket, with the same services
  /// and TLS settings.  path is as returned by unixSocketPath().
  void listenUnix(std::string path, mode_t mode) {
    unixPath = std::move(path);
    unixMode = mode;
  }

  /// This starts the server and blocks the current thread until shutdown.
  // False on startup failure; safe to invoke from an owning server thread.
  bool run();

  /// wait for the server to come up, returns false on failure
  bool waitForStart();

  /// This stops the server and should cause run() to return
  void shutdown();

  /// Before shutdown(): overrides server.drain_timeout_ms.
  void setDrainTimeout(std::chrono::milliseconds timeout) { drainTimeout = timeout; }


  /// Get the associated LuxirNode.
  LuxirNode& getLuxirNode() {
    return luxirNode;
  }

  /// Get the TCP port the server is listening on (0 without a TCP listener)
  int getPort() const {
    return serverPort;
  }


  struct ThreadInfo {
    int threadno;  // the thread number, starting at 0
    std::unique_ptr<grpc::ServerCompletionQueue> cq;  // TODO: allow multiple threads to share a completion queue

    int64_t requests;

    friend std::ostream &operator<<(std::ostream &out, const ThreadInfo &obj) {
      return out << "thread " << obj.threadno << " requests=" << obj.requests;
    }
  };
private:
  // All RPCs are served raw (grpc::ByteBuffer in/out) through a single generic
  // service; method dispatch is by RPC path (see GenericCallData in the .cpp).
  // This replaces the per-service typed AsyncService stubs so the server no longer
  // depends on generated service classes for transport; handlers own hpp-proto
  // read_binpb/write_binpb.
  grpc::AsyncGenericService genericService;

  LuxirNode& luxirNode;
  std::latch startLatch; // triggered when the gRPC server has started (but not the serving threads yet)
  std::latch startLatchThreads;  // count_down when grpc server thread has finished registering listeners
  std::unique_ptr<grpc::Server> server;
  std::vector<std::thread> threads;
  std::vector<ThreadInfo> threadInfos;
  int nthreads;
  int serverPort = 0;
  int requestedPort = 0;
  std::string bindHost = "127.0.0.1";
  ListenerRole role = ListenerRole::ALL;
  TlsConfig tls;
  std::string unixPath;  // Unix domain socket to listen on; empty = none
  mode_t unixMode = 0;
  std::optional<UnixSocketFile> unixSocket;  // set once bound
  int64_t streamBufferBytes_;
  std::atomic<int64_t> calls = 0;  // Live CallData objects, waiting acceptors included.


  // this is run for each thread
  void runThread(ThreadInfo& threadInfo);

  friend class CallData;
  friend class GenericCallData;
};

}
