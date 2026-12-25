// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>
#include <optional>
#include <memory>
#include <boost/asio/io_context.hpp>
#include <boost/asio/steady_timer.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/ssl/context.hpp>
#include "luxir/LuxirConfig.h"
#include "LuxirNode.h"
#include "ListenerRole.h"
#include "luxir/util/ReservedHandler.h"

namespace luxir {

class HttpSessionRegistry;  // tracks live sessions for graceful shutdown (defined in the .cpp)
class HttpIoShard;

// server.http connection limits with the auto values resolved.
struct HttpLimits {
  std::chrono::milliseconds headerTimeout{0};  // 0 = never
  std::chrono::milliseconds bodyTimeout{0};
  std::chrono::milliseconds idleTimeout{0};
  int64_t maxConnections = -1;                  // -1 = unlimited
  int64_t maxBufferedBodyBytes = 0;

  static HttpLimits resolve(const LuxirConfig& config);
};

// A hand-written async HTTP/JSON front end (Boost.Beast) beside the gRPC server.
// Endpoints: /collections/{c}/_search, /_update, /_schema, /_stats, plus
// node-wide GET /_stats and GET /health.
// Search responses stream as NDJSON (application/x-ndjson, chunked); each engine
// SearchResponse becomes one line.
class HttpServer {
public:
  // port == 0 picks an OS-assigned port (tests). The listener binds `host`
  // (127.0.0.1 unless listen() says otherwise). threads is the number of connection I/O shards;
  // threads <= 0 means auto (affinity-aware concurrency, minimum 1).
  // The dedicated accept thread is additional.
  // streamBufferBytes <= 0 means "use server.stream_buffer_bytes from the node
  // config" (per-connection response buffering cap; see ServerConfig).
  // shardIdlePeriod controls how long an unused non-floor shard stays alive;
  // shard 0 remains running after its first connection assignment.
  HttpServer(LuxirNode& node, int threads, int port, int64_t streamBufferBytes = -1,
             std::chrono::milliseconds shardIdlePeriod = std::chrono::seconds(60));
  ~HttpServer();

  // Bind and begin accepting. Shard threads spawn lazily as connections are
  // assigned. Shard 0 stays warm after first use; other shards exit after an
  // idle linger and respawn on demand. Non-blocking; getPort() is valid after
  // this returns. Throws on bind failure.
  void start();

  // Before start(): the bind address, which routes this listener serves, and
  // its TLS context (null: plaintext).  Defaults: 127.0.0.1, ALL, plaintext.
  void listen(std::string bindHost, ListenerRole listenerRole,
              std::shared_ptr<boost::asio::ssl::context> tlsContext = {}) {
    host = std::move(bindHost);
    role = listenerRole;
    tls = std::move(tlsContext);
  }
  // Before start(): serve TLS from config's files and read them again every
  // interval, so a renewed certificate is picked up without a restart.
  // Connections already open keep the context they started with. Files that do
  // not load keep the previous context. Throws if they do not load now.
  void listenTls(const TlsConfig& config, std::chrono::milliseconds interval = std::chrono::minutes(10));
  ListenerRole getRole() const { return role; }

  // Stop accepting, drain in-flight work, and join workers.  Idempotent.
  // Drains rather than stopping shard contexts (see the comment in the impl).
  void shutdown();

  int getPort() const { return port_; }
  int getRunningShardThreads() const {
    return runningShardThreads.load(std::memory_order_relaxed);
  }
  LuxirNode& getLuxirNode() { return node; }

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

private:
  LuxirNode& node;
  int nthreads;
  LuxirNode::ArenaEntrants arenaEntrants;
  int requestedPort;
  std::string host = "127.0.0.1";
  ListenerRole role = ListenerRole::ALL;
  std::shared_ptr<boost::asio::ssl::context> tls;
  // Set by listenTls(). After start() these and tls belong to the accept thread.
  std::optional<TlsConfig> tlsConfig;
  std::chrono::milliseconds tlsInterval{};
  std::string tlsFiles;  // the contents tls was loaded from
  std::optional<boost::asio::steady_timer> tlsTimer;
  void armTlsReload();
  int64_t streamBufferBytes_;
  std::chrono::milliseconds shardIdlePeriod;
  int port_ = 0;
  bool started = false;
  std::atomic<bool> shutdownRequested{false};
  std::atomic<int> runningShardThreads{0};

  // Accepting is isolated from request execution so an inline search cannot
  // delay new connections. The outstanding async_accept keeps this context
  // alive until shutdown closes the acceptor.
  boost::asio::io_context acceptIoc{1};
  std::optional<boost::asio::ip::tcp::acceptor> acceptor;
  std::optional<boost::asio::steady_timer> replicationTimer;
  std::thread acceptThread;
  ReservedHandlerAllocator<> expiryAllocator;
  // Sessions and off-io work pins co-own their shard so executor teardown is
  // safe on any thread after HttpServer has joined the shard runner.
  std::vector<std::shared_ptr<HttpIoShard>> shards;
  std::shared_ptr<HttpSessionRegistry> registry;
  HttpLimits limits;
  // Accept-thread only: the backoff after a failed accept (EMFILE and the
  // like leave the connection queued, so retrying at once would spin), and
  // the rate limit on logging refused connections.
  std::optional<boost::asio::steady_timer> acceptRetryTimer;
  std::chrono::milliseconds acceptBackoff{0};
  std::chrono::steady_clock::time_point nextAcceptLog{};
  uint64_t unloggedAcceptEvents = 0;

  void doAccept();
  void retryAccept(const boost::system::error_code& ec);
  void logAcceptEvent(const std::string& message);
  void armReplicationExpiry();
  void armShardIdle(std::size_t idx);
  void spawnShard(std::size_t idx);
  void shardExited(std::size_t idx);
};

} // namespace luxir
