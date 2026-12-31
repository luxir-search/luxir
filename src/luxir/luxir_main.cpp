// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <semaphore>
#include <sstream>
#include <thread>
#include "luxir/luxir_main.h"
#include "luxir/plugin/Plugin.h"
#include "luxir/BuildInfo.h"
#include "luxir/KernelInfo.h"
#include "luxir/server/Promotion.h"
#include "luxir/util/CrashHandler.h"
#include "luxir/util/InflightRegistry.h"
#include "luxir/util/ProcessAllocator.h"
#include "luxir/util/SystemdNotify.h"
#include "luxir/util/luxir_util.h"
#include "luxir/util/thread.h"
#include "luxir/server/GRPCServer.h"
#include "luxir/server/HttpServer.h"
#include "luxir/server/NodeSummary.h"
#include "luxir/server/ReplicationFollower.h"
#include "luxir/server/Tls.h"
#include "luxir/util/Fips.h"
#include "luxir/LuxirConfig.h"
#include <CLI/CLI.hpp>

namespace fs = std::filesystem;

using namespace luxir;

namespace {

sigset_t shutdownSignals() {
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGTERM);
  sigaddset(&set, SIGINT);
  return set;
}

// Turns SIGTERM/SIGINT into a graceful stop.  The signals must already be
// blocked in every thread (see luxir_main), so only sigwait here sees them.
// The first signal releases `stop`; a second one while draining force-exits.
class SignalWatcher {
  std::counting_semaphore<8>& stop;
  std::atomic<bool> done{false};
  std::thread thread;

  void run() {
    nameThisThread("luxir_signals");
    sigset_t set = shutdownSignals();
    bool stopping = false;
    for (;;) {
      int sig = 0;
      if (sigwait(&set, &sig) != 0) continue;
      if (done.load(std::memory_order_acquire)) return;
      if (stopping) {
        LOG_WARN("Received {} while shutting down; exiting immediately", strsignal(sig));
        std::_Exit(128 + sig);
      }
      LOG_INFO("Received {}; shutting down", strsignal(sig));
      stopping = true;
      // A process killed or forced out before the drain ends reports why.
      InflightRegistry::recordFatalSignal(sig);
      stop.release();
    }
  }

public:
  explicit SignalWatcher(std::counting_semaphore<8>& stop) : stop(stop), thread([this] { run(); }) {}

  ~SignalWatcher() {
    done.store(true, std::memory_order_release);
    pthread_kill(thread.native_handle(), SIGTERM);  // wake sigwait
    thread.join();
  }
};

// Keeps systemd's watchdog (WatchdogSec) fed while Luxir is healthy.  Until
// probe() names the HTTP port it pings unconditionally (startup); after that a
// ping needs GET /health to answer, which proves the accept thread, an I/O
// shard and routing are alive, not just this thread.  Without a success for
// the whole timeout systemd aborts Luxir (a core shows where it hung) and
// restarts it.  Attempts run every quarter of the timeout, each bounded by a
// quarter, so a slow but live server still gets a ping in.
class ServiceWatchdog {
  std::chrono::microseconds timeout;
  std::mutex mu;
  std::condition_variable cv;
  std::string host;
  int port = 0;
  bool tls = false;
  bool done = false;
  std::thread thread;

  void run() {
    nameThisThread("luxir_watchdog");
    auto period = (std::max)(std::chrono::duration_cast<std::chrono::milliseconds>(timeout / 4),
                             std::chrono::milliseconds(1));
    bool failing = false;
    std::unique_lock lock(mu);
    while (!cv.wait_for(lock, period, [this] { return done; })) {
      int p = port;
      std::string h = host;
      bool secure = tls;
      lock.unlock();
      if (p == 0 || systemd::probeHealth(h, p, secure, period)) {
        systemd::notify("WATCHDOG=1");
        if (failing) LOG_INFO("Watchdog: GET /health answers again");
        failing = false;
      } else if (!failing) {
        LOG_WARN("Watchdog: GET /health on port {} failed; systemd aborts Luxir after {} ms "
                 "without an answer", p, (long long)(timeout.count() / 1000));
        failing = true;
      }
      lock.lock();
    }
  }

public:
  explicit ServiceWatchdog(std::chrono::microseconds timeout)
      : timeout(timeout), thread([this] { run(); }) {
    LOG_INFO("systemd watchdog: {} ms", (long long)(timeout.count() / 1000));
  }

  void probe(std::string bindHost, int httpPort, bool overTls) {
    std::lock_guard lock(mu);
    host = std::move(bindHost);
    port = httpPort;
    tls = overTls;
  }

  ~ServiceWatchdog() {
    {
      std::lock_guard lock(mu);
      done = true;
    }
    cv.notify_all();
    thread.join();
  }
};

} // namespace

int luxir_main(int argc, char** argv, void (*addPlugins)(PluginRegistry&)) {
  logs::setFormat("text");  // until config.apply() sets the configured one

  CLI::App app{"Luxir search engine"};
  const auto& build = buildInfo();
  app.set_version_flag("--version", fmt::format("Luxir {} ({}) commit {}",
      build.version, build.cpuTarget, build.sourceCommit));
  LuxirConfig config;
  config.addOptions(app);
  auto* pull = app.add_subcommand("pull", "Copy current source snapshots to a follower data directory");
  pull->add_option("source", config.replication.source, "HTTP source URL")->required();
  pull->add_option("dir", config.store.data_dir, "Destination data directory")->required();
  auto* promote = app.add_subcommand("promote", "Make a stopped follower data directory an independent writer");
  promote->add_option("dir", config.store.data_dir, "Follower data directory")->required();
  bool noCrashHandler = false;
  app.add_flag("--no-crash-handler", noCrashHandler,
      "Do not report fatal signals and std::terminate on stderr (for debuggers); the process still dumps core");

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return app.exit(e);
  }
  if (!noCrashHandler) installCrashHandler();
  if (*pull) {
    if (config.replication.source.empty() || config.store.data_dir.empty()) {
      std::cerr << "pull requires nonempty source and directory arguments\n";
      return 1;
    }
    if (config.read_only) {
      std::cerr << "pull cannot be combined with --read-only\n";
      return 1;
    }
    config.store.backend = "fs";
    if (!app.get_option("--log-level")->count()) config.log_level = "warn";
  } else if (*promote) {
    if (config.store.data_dir.empty() || config.read_only || !config.replication.source.empty()) {
      std::cerr << "promote takes a nonempty directory, without --read-only or --replicate-from\n";
      return 1;
    }
    if (!app.get_option("--log-level")->count()) config.log_level = "warn";
  } else {
    // Block the shutdown signals before any thread exists so every thread
    // inherits the mask and only SignalWatcher's sigwait receives them.
    sigset_t set = shutdownSignals();
    pthread_sigmask(SIG_BLOCK, &set, nullptr);
    std::cout << luxir_banner() << std::endl;
  }

  try {
    config.normalize();
    if (!*pull && !*promote) config.server.checkPorts();
    config.apply();
  } catch (const std::exception &e) {
    LOG_ERROR("Invalid configuration: {}", e.what());
    return 1;
  }

  // Before anything uses OpenSSL, so every TLS context and digest that follows
  // is bound to the FIPS provider.
  if (config.fips.enabled) {
    try {
      LOG_INFO("FIPS mode: {}", enableFips(config.fips));
    } catch (const std::exception &e) {
      LOG_ERROR("FIPS mode failed: {}", e.what());
      return 1;
    }
  }
  // gRPC takes its TLS 1.2 cipher list from the environment, read once when
  // the library initializes; keep it to the same list the HTTP listeners use.
  if (config.server.tls.enabled()) setenv("GRPC_SSL_CIPHER_SUITES", config.server.tls.ciphers.c_str(), 0);

  try {
    initPlugins(addPlugins);
  } catch (const std::exception &e) {
    LOG_ERROR("Plugin initialization failed: {}", e.what());
    return 1;
  }

  if (*pull) {
    try {
      LuxirNode node{config, LuxirNode::Mode::PULL};
      return node.getFollower()->pull(std::cout) ? 0 : 1;
    } catch (const std::exception& e) {
      std::cerr << "Pull failed: " << e.what() << '\n';
      return 1;
    }
  }

  if (*promote) {
    try {
      return luxir::promote(config.store.data_dir, std::cout, config.store.verify_on_open == "full") ? 0 : 1;
    } catch (const std::exception& e) {
      std::cerr << "Promote failed: " << e.what() << '\n';
      return 1;
    }
  }

  if (config.read_only) {
    LOG_INFO("Read-only mode: serving {} without the write lock; updates are rejected",
             config.store.data_dir);
  }

  LOG_INFO("RAM budget: max-ram-mb={} indexing.max-ram-mb={} indexing.max-inverter-ram-mb={} "
           "(system RAM {} MiB; 0 = unlimited)",
           config.max_ram_mb, config.index.max_ram_mb, config.index.max_inverter_ram_mb,
           systemRamBytes() / (1024 * 1024));

  LOG_INFO("Logging: compile-time={}, runtime={}, format={}, slow-search-ms={}, slow-index-ms={}, "
           "slow-storage-ms={}, rate-limit-ms={}, summary-interval-s={}",
           spdlog::level::to_string_view((spdlog::level::level_enum)SPDLOG_ACTIVE_LEVEL),
           spdlog::level::to_string_view(spdlog::get_level()), config.log.format, config.log.slow_search_ms,
           config.log.slow_index_ms, config.log.slow_storage_ms, config.log.rate_limit_ms,
           config.log.summary_interval_s);

  bool started = false;
  try {
    // Released by the first SIGTERM/SIGINT, or when gRPC run() returns early.
    // Counting: every gRPC server thread releases it when its run() returns.
    std::counting_semaphore<8> stop{0};
    // Under systemd's WatchdogSec the watchdog runs from the first moment
    // (startup is bounded by TimeoutStartSec instead of a health check).
    std::optional<ServiceWatchdog> watchdog;
    if (auto timeout = systemd::watchdogTimeout(); timeout.count() > 0) watchdog.emplace(timeout);
    LuxirNode node{config};
    // Destroyed (and joined) before the node it reads.
    std::optional<NodeSummary> summary;
    if (config.log.summary_interval_s > 0) summary.emplace(node, std::chrono::seconds(config.log.summary_interval_s));

    const auto& srv = config.server;
    bool split = !srv.admin.combined;
    int httpThreads = srv.http.resolveThreads();
    int grpcThreads = srv.grpc.resolveThreads();
    if (split && srv.host != srv.admin.host) {
      LOG_INFO("Admin listeners bind {}, data listeners bind {}", srv.admin.host, srv.host);
    }
    if (srv.host != "127.0.0.1" && srv.host != "::1" && !srv.tls.enabled()) {
      LOG_WARN("Data listeners bind {} without TLS (--tls.cert); traffic is plaintext", srv.host);
    }
    if (!split && srv.host != "127.0.0.1" && srv.host != "::1") {
      LOG_WARN("--server.admin.combined serves collection deletes and index files on {}, which has no authentication",
               srv.host);
    }

    struct Listener {
      ListenerRole role;
      const std::string& host;
      std::optional<int> httpPort;
      std::optional<int> grpcPort;
      int httpThreads = 1;
      int grpcThreads = 1;
      std::optional<HttpServer> http = {};
      std::optional<GRPCServer> grpc = {};
      std::thread grpcThread = {};
    } listeners[] = {
        {split ? ListenerRole::DATA : ListenerRole::ALL, srv.host, srv.http.port, srv.grpc.port,
         httpThreads, grpcThreads},
        {ListenerRole::ADMIN, srv.admin.host,
         split ? std::optional{srv.admin.http_port} : std::nullopt,
         split ? std::optional{srv.admin.grpc_port} : std::nullopt},
        {ListenerRole::SEARCH, srv.search.host, srv.search.http_port, srv.search.grpc_port,
         httpThreads, grpcThreads},
    };

    // HTTP has its own accept and I/O threads. Start it before blocking on gRPC.
    for (auto& listener : listeners) {
      if (srv.http.enabled && listener.httpPort) {
        listener.http.emplace(node, listener.httpThreads, *listener.httpPort);
        listener.http->listen(listener.host, listener.role);
        if (srv.tls.enabled()) listener.http->listenTls(srv.tls);
        listener.http->start();
      }
      if (listener.grpcPort) {
        listener.grpc.emplace(node, listener.grpcThreads, *listener.grpcPort);
        listener.grpc->listen(listener.host, listener.role, srv.tls);
      }
    }
    if (!srv.grpc.unix_socket.empty()) {
      listeners[0].grpc->listenUnix(srv.grpc.unix_socket, unixSocketMode(srv.grpc.unix_socket_mode));
    }

    // Declared after the servers so it is joined before they are destroyed.
    SignalWatcher signals{stop};
    auto stopGrpc = [&] {
      // Each waits for its open calls, at most the drain timeout: all at once,
      // or the timeouts add up while the later ones still take calls.
      std::vector<std::jthread> stopping;
      for (auto& listener : listeners) {
        if (listener.grpcThread.joinable()) stopping.emplace_back([&listener] { listener.grpc->shutdown(); });
      }
      stopping.clear();
      for (auto& listener : listeners) if (listener.grpcThread.joinable()) listener.grpcThread.join();
    };
    try {
      for (auto& listener : listeners) {
        if (listener.grpc) {
          listener.grpcThread = std::thread([server = &*listener.grpc, &stop] {
            server->run();
            stop.release();
          });
        }
      }
      started = std::ranges::all_of(listeners, [](Listener& listener) {
        return !listener.grpc || listener.grpc->waitForStart();
      });
      if (started) {
        systemd::notify("READY=1");
        const auto& data = listeners[0];
        if (watchdog && data.http) watchdog->probe(data.host, data.http->getPort(), srv.tls.enabled());
        stop.acquire();
        systemd::notify("STOPPING=1");
      }
    } catch (...) {
      stopGrpc();
      throw;
    }

    // Load balancers take the node out of rotation (GET /ready) while it
    // drains. systemd does not enforce the watchdog while the unit stops.
    node.beginDrain();
    watchdog.reset();

    // Drain: stop accepting, let in-flight requests finish, then join threads.
    stopGrpc();
    for (auto& listener : listeners) if (listener.http) listener.http->shutdown();
  } catch (const std::exception &e) {
    LOG_ERROR("Startup failed: {}", e.what());
    return 1;
  }
  if (!started) return 1;
  LOG_INFO("Shutdown complete");
  return 0;
}

std::string luxir_banner() {
  std::stringstream ss;
  const auto& build = buildInfo();
  ss << "Luxir " << build.version << " (" << build.cpuTarget << ") commit " << build.sourceCommit;
#ifdef NDEBUG
  ss << " Release (NDEBUG)";
#else
  ss << " Debugging!";
#endif
#ifdef __OPTIMIZE__
  ss << " __OPTIMIZE__=" << __OPTIMIZE__;
#endif
  ss << " __cplusplus=" << __cplusplus;
#ifdef __clang__
  ss << " __clang__=" << __clang__;
#endif
#ifdef __GNUC__
  ss << " __GNUC__=" << __GNUC__;
#endif
#ifdef _MSC_VER
  ss << " _MSC_VER=" << _MSC_VER;
#endif
#ifdef __VERSION__
  ss << " __VERSION__=" << __VERSION__;
#endif
#ifdef _GLIBCXX_RELEASE
  ss << " _GLIBCXX_RELEASE=" << _GLIBCXX_RELEASE;
#endif
#ifdef __GLIBCXX__
  ss << " __GLIBCXX__=" << __GLIBCXX__;
#endif
#ifdef __linux__
  ss << " __linux__=" << __linux__;
#endif

  ss << std::endl;
  ss << "\tallocator=" << allocatorName();
  ss << " hw_threads=" << std::thread::hardware_concurrency();
  ss << " faiss_simd=" << kernelInfo().faissSimd;
  ss << " blas_core=" << kernelInfo().blasCore;
  ss << " cwd=" << fs::current_path();
  ss << " tmp=" << fs::temp_directory_path();


  return ss.str();
}
