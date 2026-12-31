// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "LuxirConfig.h"
#include <CLI/CLI.hpp>
#include "luxir/util/ProcessAllocator.h"
#include "luxir/util/TaskWork.h"
#include "luxir/util/LoadSignal.h"
#include "luxir/server/Collections.h"
#include "luxir/query/KnnTuning.h"
#include "luxir/server/UnixSocket.h"
#include <arpa/inet.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include <algorithm>
#include <format>
#include <fstream>
#include <limits>
#include "luxir/util/log.h"

namespace luxir {

#ifndef __APPLE__
namespace {

// Single integer from a one-line file; 0 if it is missing or not a number
// (cgroup v2 spells "no limit" as the word "max").
int64_t readInt64File(const char* path) {
  std::ifstream in(path);
  int64_t value = 0;
  if (in >> value && value > 0) return value;
  return 0;
}

}  // namespace
#endif

int64_t systemRamBytes() {
#ifdef __APPLE__
  uint64_t bytes = 0;
  size_t size = sizeof(bytes);
  if (sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) != 0
      || bytes > (uint64_t)std::numeric_limits<int64_t>::max()) return 0;
  return (int64_t)bytes;
#else
  long pages = sysconf(_SC_PHYS_PAGES);
  long pageSize = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || pageSize <= 0) return 0;
  int64_t bytes = (int64_t)pages * (int64_t)pageSize;

  // Under a container the cgroup limit is what the kernel actually enforces, so
  // sizing off the host's physical RAM would overcommit by a wide margin.  Both
  // "no limit" spellings (v2 "max", v1's huge sentinel) fail the < bytes test.
  for (const char* path : {"/sys/fs/cgroup/memory.max",                      // v2
                           "/sys/fs/cgroup/memory/memory.limit_in_bytes"}) {  // v1
    int64_t limit = readInt64File(path);
    if (limit > 0 && limit < bytes) bytes = limit;
  }
  return bytes;
#endif
}

/*
Rough hierarchy:
[store]          # storage backend
[index]          # indexing behavior (ram buffer, etc.)
[merge]          # merge policy/scheduling
[cache.query]    # named cache instances
[cache.results]
[query]          # query parsing defaults
[request]        # request handling (threads, timeouts)
[search]         # search defaults (hits, etc.)
*/

void NodeConfig::validate() const {
  if (id.empty()) throw std::invalid_argument("node.id must not be empty");
  if (id.size() > 255) throw std::invalid_argument("node.id exceeds 255 bytes");
  if (id == "." || id == "..") throw std::invalid_argument("node.id must not be '.' or '..'");
  for (unsigned char c : id) {
    if (c < 0x20 || c > 0x7e || c == '/' || c == '\\') {
      throw std::invalid_argument("node.id must be printable ASCII without '/' or '\\\\'");
    }
  }
}

std::vector<std::string> ReplicationConfig::tenantFilter() const {
  std::vector<std::string> result;
  if (tenants.empty()) return result;
  std::string_view remaining = tenants;
  for (;;) {
    auto comma = remaining.find(',');
    auto tenant = remaining.substr(0, comma);
    Collections::validateName(tenant, "tenant");
    result.emplace_back(tenant);
    if (comma == std::string_view::npos) break;
    remaining.remove_prefix(comma + 1);
  }
  std::ranges::sort(result);
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

std::vector<std::string> ReplicationConfig::peerList() const {
  std::vector<std::string> result;
  std::string_view remaining = peers;
  while (!remaining.empty()) {
    auto comma = remaining.find(',');
    auto peer = remaining.substr(0, comma);
    if (peer.empty()) throw std::invalid_argument("replication.peers has an empty entry");
    result.emplace_back(peer);
    if (comma == std::string_view::npos) break;
    remaining.remove_prefix(comma + 1);
  }
  return result;
}

void ReplicationConfig::validate() const {
  tenantFilter();
  if (!max_acknowledgments) throw std::invalid_argument("replication.max-acknowledgments must be positive");
  if (pin_idle_timeout_ms < 2 || follower_timeout_ms < 3) {
    throw std::invalid_argument("replication timeouts must be positive (at least 2/3 ms respectively)");
  }
  if (retry_ms < 1) throw std::invalid_argument("replication.retry-ms must be positive");
}

void TlsConfig::validate(const std::string& prefix, bool server) const {
  if (cert.empty() != key.empty()) {
    throw std::invalid_argument(prefix + ".cert and " + prefix + ".key must be set together");
  }
  if (server && cert.empty() && !ca.empty()) {
    throw std::invalid_argument(prefix + ".client-ca needs " + prefix + ".cert and " + prefix + ".key");
  }
  if (min_version != "1.2" && min_version != "1.3") {
    throw std::invalid_argument(prefix + ".min-version must be 1.2 or 1.3");
  }
}

void ServerConfig::validate() const {
  if (memory_limit_mb < 0) throw std::invalid_argument("server.memory-limit-mb must not be negative");
  if (memory_pressure_sample_ms < 0) throw std::invalid_argument("server.memory-pressure-sample-ms must not be negative");
  if (memory_pressure_soft_percent < 1 || memory_pressure_soft_percent > memory_pressure_hard_percent ||
      memory_pressure_hard_percent > 100) {
    throw std::invalid_argument("memory pressure thresholds need 1 <= soft <= hard <= 100 percent");
  }
  if (memory_pressure_hysteresis_percent < 0 || memory_pressure_hysteresis_percent >= memory_pressure_soft_percent) {
    throw std::invalid_argument("server.memory-pressure-hysteresis-percent must be in [0, soft)");
  }
}

void LuxirConfig::addOptions(CLI::App& app) {
  app.add_option("--node.id", node.id, "Node identity (default host:port, otherwise a random UUID)");
  app.add_option("--replicate-from,--replication.source", replication.source, "Follow this http:// or https:// source (its admin listener)");
  app.add_option("--replication.tenants", replication.tenants, "Comma-separated tenant subscription (empty follows all)");
  app.add_option("--replication.peers", replication.peers, "Comma-separated http:// or https:// nodes serving file copies, tried before the source");
  app.add_option("--replication.max-acknowledgments", replication.max_acknowledgments,
      "Node-wide follower/collection acknowledgment row budget")->default_val(replication.max_acknowledgments);
  app.add_option("--replication.downloads", replication.downloads, "Concurrent collection downloads per follower")->check(CLI::Range(1, 64));
  app.add_option("--bucket-sync.interval-ms", bucket_sync.interval_ms, "Minimum interval between bucket snapshots")
      ->check(CLI::NonNegativeNumber)->default_val(bucket_sync.interval_ms);
  app.add_option("--bucket-sync.retention-ms", bucket_sync.retention_ms, "Keep retired bucket data for this many milliseconds")
      ->check(CLI::PositiveNumber)->default_val(bucket_sync.retention_ms);
  app.add_option_function<std::vector<std::string>>("--bucket-sync.option",
      [&options = bucket_sync.options](const std::vector<std::string>& pairs) {
        for (const auto& pair : pairs) {
          auto eq = pair.find('=');
          if (!eq || eq == std::string::npos) {
            throw CLI::ValidationError("--bucket-sync.option", "expected KEY=VALUE");
          }
          auto key = pair.substr(0, eq);
          if (key != "endpoint" && key != "region" && key != "bucket" && key != "prefix" && key != "path-style" &&
              key != "ca-file" && key != "credentials" && key != "active-transfers" && key != "upload-transfers" &&
              key != "max-attempts" && key != "timeout-ms" && key != "upload-timeout-ms" && key != "stall-timeout-s" &&
              key != "connect-timeout-ms") {
            throw CLI::ValidationError("--bucket-sync.option", "unknown S3 target option");
          }
          options[key] = pair.substr(eq + 1);
        }
      }, "S3 target KEY=VALUE (repeatable, credentials=env|container|imds|web-identity selects where AWS credentials come from)")
      ->expected(1)->multi_option_policy(CLI::MultiOptionPolicy::TakeAll);
  app.add_flag("--read-only", read_only,
               "Serve an existing data directory without the write lock; rejects all updates");
  app.add_option("--log-level,--log.level", log_level, "Log level (trace, debug, info, warn, error, critical)")
      ->check(CLI::IsMember({"trace", "debug", "info", "warn", "error", "critical"}))
      ->default_val(log_level);
  app.add_option("--log.format", log.format, "Log line format: text or json (one object per line); timestamps are UTC")
      ->default_val(log.format);
  app.add_option("--log.slow-search-ms", log.slow_search_ms,
                 "Log searches slower than this, with their timing, I/O and request (<0 disables)")
      ->default_val(log.slow_search_ms);
  app.add_option("--log.slow-search-source-chars", log.slow_search_source_chars,
                 "Request JSON characters kept in a slow-search line (0 omits the request)")
      ->default_val(log.slow_search_source_chars);
  app.add_option("--log.slow-index-ms", log.slow_index_ms,
                 "Log flushes, commits, delete passes, merges, vector builds and reader refreshes slower than this (<0 disables)")
      ->default_val(log.slow_index_ms);
  app.add_option("--log.slow-storage-ms", log.slow_storage_ms,
                 "Threshold for storage plugins to log slow remote requests (<0 disables)")
      ->default_val(log.slow_storage_ms);
  app.add_option("--log.rate-limit-ms", log.rate_limit_ms,
                 "Minimum gap between two lines of one repeating warning; the next line counts those held back")
      ->default_val(log.rate_limit_ms);
  app.add_option("--log.summary-interval-s", log.summary_interval_s,
                 "Seconds between node activity summary lines (0 disables)")
      ->default_val(log.summary_interval_s);
  app.add_option("--query-cache-bytes", queryCacheBytes,
                 "Query cache payload budget of each collection (0 disables it)")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::NonNegativeNumber)
      ->default_str("a 32nd of --max-ram-mb, from 64MiB to 256MiB");
  // No default_val: the -1 sentinel in the bound field is what tells
  // resolveRamBudgets() the user did not set one.
  app.add_option("--max-ram-mb", max_ram_mb,
                 "Node-wide RAM budget (MiB) that subsystem budgets are derived from "
                 "(0 = unlimited)")
      ->check(CLI::NonNegativeNumber)
      ->default_str("25% of system RAM");

  // No default_val: leaving the bound field at its sentinel (<0) lets normalize()
  // derive the gRPC port as http.port + 1 unless the user sets one explicitly.
  app.add_option("--server.grpc.port", server.grpc.port, "gRPC listen port (default: HTTP port + 1)");
  app.add_option("--server.grpc.unix-socket", server.grpc.unix_socket,
                 "Serve the gRPC data listener on this Unix domain socket (path or unix:///path); "
                 "its TCP port is not opened unless --server.grpc.port is also given");
  app.add_option("--server.grpc.unix-socket-mode", server.grpc.unix_socket_mode,
                 "Octal permissions of the Unix domain socket")
      ->default_val(server.grpc.unix_socket_mode);
  app.add_option("--server.grpc.threads", server.grpc.threads, "Number of server threads (0 = auto)")
      ->default_val(server.grpc.threads);
  app.add_option("--server.grpc.max-receive-message-size", server.grpc.max_receive_message_size,
                 "Max received gRPC message; larger -> RESOURCE_EXHAUSTED (e.g. 64MB)")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::NonNegativeNumber)
      ->default_str("--indexing.max-request-body");
  app.add_option("--server.grpc.max-concurrent-streams", server.grpc.max_concurrent_streams,
                 "Max concurrent gRPC calls per client connection (0 = unlimited)")
      ->default_val(server.grpc.max_concurrent_streams)
      ->check(CLI::Range((int64_t)0, (int64_t)(std::numeric_limits<int>::max)()));
  // No default_val: the -1 sentinel is resolved by resolveRamBudgets().
  app.add_option("--server.grpc.resource-quota-mb", server.grpc.resource_quota_mb,
                 "Memory gRPC may use for transport buffers (MiB, 0 = unlimited)")
      ->check(CLI::NonNegativeNumber)
      ->default_str("25% of --max-ram-mb, at least 64");

  app.add_flag("--server.grpc.reflection", server.grpc.reflection,
               "Serve the gRPC reflection service on the data and admin listeners");

  app.add_option("--server.host", server.host,
                 "Address the data listeners bind (0.0.0.0 for all interfaces)")
      ->default_val(server.host);
  app.add_option("--server.admin.host", server.admin.host,
                 "Address the admin listeners bind (collection lifecycle, replication, snapshots, stats)")
      ->default_val(server.admin.host);
  app.add_option("--server.admin.http.port", server.admin.http_port,
                 "Admin HTTP/JSON listen port (default: HTTP port + 2)");
  app.add_option("--server.admin.grpc.port", server.admin.grpc_port,
                 "Admin gRPC listen port (default: gRPC port + 2)");
  app.add_flag("--server.admin.combined", server.admin.combined,
               "Serve the admin surface on the data listeners instead of separate ones (development only)");
  app.add_option("--server.search.host", server.search.host, "Address the search-only listeners bind")
      ->default_val(server.search.host);
  app.add_option("--server.search.http.port", server.search.http_port, "Search-only HTTP listen port (disabled if omitted)")
      ->check(CLI::Range(0, 65535));
  app.add_option("--server.search.grpc.port", server.search.grpc_port, "Search-only gRPC listen port (disabled if omitted)")
      ->check(CLI::Range(0, 65535));

  app.add_option("--tls.cert", server.tls.cert, "PEM certificate chain; enables TLS on every listener");
  app.add_option("--tls.key", server.tls.key, "PEM private key for --tls.cert");
  app.add_option("--tls.client-ca", server.tls.ca,
                 "PEM CA bundle; when set, clients must present a certificate it signed (mutual TLS)");
  app.add_option("--tls.min-version", server.tls.min_version, "Lowest TLS version accepted (1.2 or 1.3)")
      ->default_val(server.tls.min_version);
  app.add_option("--tls.ciphers", server.tls.ciphers, "TLS 1.2 cipher list (OpenSSL syntax)")
      ->default_val(server.tls.ciphers);
  app.add_option("--tls.ciphersuites", server.tls.ciphersuites, "TLS 1.3 cipher suites")
      ->default_val(server.tls.ciphersuites);
  app.add_option("--replication.tls.ca", replication.tls.ca,
                 "PEM CA bundle that verifies https:// sources and peers (default: system trust store)");
  app.add_option("--replication.tls.cert", replication.tls.cert, "PEM client certificate for https:// sources and peers");
  app.add_option("--replication.tls.key", replication.tls.key, "PEM private key for --replication.tls.cert");

  app.add_flag("--fips", fips.enabled,
               "Load the OpenSSL FIPS provider and allow only FIPS-approved algorithms; fails startup if it cannot");
  app.add_option("--fips.module-dir", fips.module_dir, "Directory holding the FIPS provider (fips.so)");
  app.add_option("--fips.config", fips.config,
                 "fipsmodule.cnf written by `openssl fipsinstall` for this host (default: <module-dir>/fipsmodule.cnf)");

  app.add_flag("--server.http.enabled,!--no-http,!--grpc-only", server.http.enabled,
               "Enable the HTTP/JSON server (--grpc-only and --no-http disable it)")
      ->default_val(server.http.enabled);
  // -p is the HTTP port: the HTTP/JSON API is the surface developers hit first.
  app.add_option("--server.http.port,-p", server.http.port, "HTTP/JSON listen port")
      ->default_val(server.http.port);
  app.add_option("--server.http.threads", server.http.threads,
                 "HTTP connection I/O shards (one thread each, plus one accept thread; 0 = auto)")
      ->default_val(server.http.threads);
  app.add_option("--server.http.header-timeout-ms", server.http.header_timeout_ms,
                 "Close a connection whose request headers (or first bytes) take longer (0 = never)")
      ->default_val(server.http.header_timeout_ms)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--server.http.body-timeout-ms", server.http.body_timeout_ms,
                 "Close a connection whose request body makes no progress for this long (0 = never)")
      ->default_val(server.http.body_timeout_ms)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--server.http.idle-timeout-ms", server.http.idle_timeout_ms,
                 "Close a keep-alive connection idle between requests this long (0 = never)")
      ->default_val(server.http.idle_timeout_ms)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--server.http.max-connections", server.http.max_connections,
                 "Open HTTP connections; more are closed on accept (0 = half the fd limit, -1 = unlimited)")
      ->default_val(server.http.max_connections)
      ->check(CLI::Range((int64_t)-1, std::numeric_limits<int64_t>::max()));
  app.add_option("--server.http.max-buffered-body-bytes", server.http.max_buffered_body_bytes,
                 "Node-wide buffered request body bytes; more get 503 (0 = 8 x --indexing.max-request-body)")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::NonNegativeNumber)
      ->default_str("0");
  app.add_option("--server.workers", server.workers,
                 "Task-arena worker threads for indexing, merges and parallel search "
                 "(0 = auto: all CPUs on nodes of up to 4, else all but one)")
      ->default_val(server.workers)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--server.memory-limit-mb", server.memory_limit_mb,
                 "Memory limit (MiB) for memory pressure admission (0 = cgroup limit, else system RAM)")
      ->default_val(server.memory_limit_mb)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--server.memory-pressure-soft-percent", server.memory_pressure_soft_percent,
                 "Memory use (% of the limit) at which new update requests are refused")
      ->default_val(server.memory_pressure_soft_percent)
      ->check(CLI::Range(1, 100));
  app.add_option("--server.memory-pressure-hard-percent", server.memory_pressure_hard_percent,
                 "Memory use (% of the limit) at which new searches and update batches are refused")
      ->default_val(server.memory_pressure_hard_percent)
      ->check(CLI::Range(1, 100));
  app.add_option("--server.memory-pressure-hysteresis-percent", server.memory_pressure_hysteresis_percent,
                 "Points below a threshold that memory use must drop to leave its level")
      ->default_val(server.memory_pressure_hysteresis_percent)
      ->check(CLI::Range(0, 99));
  app.add_option("--server.memory-pressure-sample-ms", server.memory_pressure_sample_ms,
                 "Memory pressure sampling interval in milliseconds (0 = off)")
      ->default_val(server.memory_pressure_sample_ms)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--server.control-threads", server.control_threads,
                 "Control-plane threads for administration, schema changes, replication transfers "
                 "and detailed stats, outside the search and indexing workers")
      ->default_val(server.control_threads)
      ->check(CLI::PositiveNumber);
  app.add_option("--server.plugin-control-threads", server.plugin_control_threads,
                 "Threads for plugin HTTP routes that wait on storage or locks (control routes), "
                 "separate from --server.control-threads")
      ->default_val(server.plugin_control_threads)
      ->check(CLI::PositiveNumber);
  app.add_option("--server.stream_buffer_bytes", server.stream_buffer_bytes,
                 "Per-connection buffered response bytes before streaming producers pause")
      ->default_val(server.stream_buffer_bytes);
  app.add_option("--server.drain-timeout-ms", server.drain_timeout_ms,
                 "On shutdown, cancel gRPC calls still open after this long (0 = wait for every call)")
      ->default_val(server.drain_timeout_ms)
      ->check(CLI::NonNegativeNumber);

  app.add_option("--replication.pin-idle-timeout-ms", replication.pin_idle_timeout_ms,
                 "Snapshot pin idle timeout in milliseconds")->default_val(replication.pin_idle_timeout_ms);
  app.add_option("--replication.pin-retained-bytes", replication.pin_retained_bytes,
                 "Per-collection bytes retained only by snapshot pins")->transform(CLI::AsSizeValue(false))
      ->default_val(replication.pin_retained_bytes);
  app.add_option("--replication.follower-timeout-ms", replication.follower_timeout_ms,
                 "Follower liveness in milliseconds (watch timeout at most one third)")->default_val(replication.follower_timeout_ms);
  app.add_option("--replication.retry-ms", replication.retry_ms,
                 "Follower reconnect and first sync retry delay in milliseconds (retries double, to 60 s)")
      ->default_val(replication.retry_ms);

  // Names are validated against the registries when storage opens: options are added before plugins register.
  app.add_option("--store.backend", store.backend, "Storage backend name (built in: ram, fs, shared_fs; plugins may add more)")
      ->default_val(store.backend);
  app.add_option("--store.layer", store.layers,
                 "Storage layer wrapped around the backend (repeatable, innermost first; built in: cache)")
      ->expected(1)
      ->multi_option_policy(CLI::MultiOptionPolicy::TakeAll);
  app.add_option_function<std::vector<std::string>>("--store.option",
      [&options = store.options](const std::vector<std::string>& pairs) {
        for (const auto& pair : pairs) {
          auto eq = pair.find('=');
          auto dot = pair.find('.');
          if (eq == std::string::npos || dot == std::string::npos || dot == 0 || dot + 1 >= eq) {
            throw CLI::ValidationError("--store.option", "expected COMPONENT.KEY=VALUE, got '" + pair + "'");
          }
          auto component = pair.substr(0, dot);
          if (component.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos) {
            throw CLI::ValidationError("--store.option", "component '" + component + "' must use [a-z0-9_]+");
          }
          options[component][pair.substr(dot + 1, eq - dot - 1)] = pair.substr(eq + 1);
        }
      },
      "Backend or layer setting COMPONENT.KEY=VALUE (repeatable)")
      ->expected(1)
      ->multi_option_policy(CLI::MultiOptionPolicy::TakeAll);
  app.add_option("--store.ram-limit-mb", store.ram_limit_mb, "RAM storage allocation limit in MiB (0 = unlimited)")->check(CLI::Range((uint64_t)0, UINT64_MAX / (1024 * 1024)));
  app.add_option("--store.data-dir", store.data_dir, "Base path for filesystem storage")
      ->default_val(store.data_dir);
  app.add_option("--store.checked-dir.sync", store.checked_dir.sync, "Check fsync correctness: off, warn, throw")
      ->default_val(store.checked_dir.sync)
      ->check(CLI::IsMember({"off", "warn", "throw"}));
  app.add_option("--store.verify-on-open", store.verify_on_open,
                 "Startup check of committed files: none, or full (size and xxh3 of every file)")
      ->default_val(store.verify_on_open)
      ->check(CLI::IsMember({"none", "full"}));
  app.add_option("--store.open-threads", store.open_threads,
                 "Collections opened at a time at startup (1 = one after another; "
                 "--store.verify-on-open=full opens one at a time)")
      ->default_val(store.open_threads)
      ->check(CLI::Range(1u, 256u));
  app.add_option("--store.retention-ms", store.retention_ms,
                 "Keep superseded commits for this many milliseconds (0 disables retention)")
      ->check(CLI::Range((int64_t)0, INT64_MAX / 1000))
      ->default_str("0 on exclusive stores, 300000 on shared stores");
  app.add_option("--store.refresh-poll-ms", store.refresh_poll_ms,
                 "Shared-store authoritative observation interval in milliseconds")
      ->check(CLI::Range((int64_t)1, INT64_MAX / 1000))
      ->default_str("min(1000, retention/4) on shared stores");
  app.add_option("--store.refresh-margin-ms", store.refresh_margin_ms,
                 "Reject shared-store admission past this observation age in milliseconds")
      ->check(CLI::Range((int64_t)1, INT64_MAX / 1000))
      ->default_str("retention/2 on shared stores");
  app.add_option("--store.scrub-interval-s", store.scrub_interval_s,
                 "Seconds between background checksum scrubs of published snapshots (0 = off)")
      ->default_val(store.scrub_interval_s);
  app.add_option("--store.scrub-max-bytes-per-sec", store.scrub_max_bytes_per_sec,
                 "Background scrub read rate limit (0 = unthrottled)")
      ->transform(CLI::AsSizeValue(false))
      ->default_str("64MB");

  app.add_flag("--indexing.huge-pages,!--no-indexing.huge-pages", index.huge_pages,
               "Advise transparent huge pages for the indexing arena (jemalloc builds; "
               "no effect when host THP is disabled)")
      ->default_val(index.huge_pages);
  app.add_option("--indexing.max-inverter-ram-mb", index.max_inverter_ram_mb,
                 "Per-inverter RAM cap (MiB) before an auto-flush to a segment")
      ->check(CLI::PositiveNumber)
      ->default_str("--indexing.max-ram-mb, capped at " +
                    std::to_string(IndexConfig::MAX_INVERTER_RAM_CAP_MB));
  app.add_option("--indexing.max-merge-working-set-mb", index.max_merge_working_set_mb,
                 "Estimated per-field merge working set (MiB) a background merge may reach "
                 "(0 = the indexing RAM budget)")
      ->default_val(index.max_merge_working_set_mb)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--indexing.merge-factor", index.merge_factor,
                 "Same-level segments required to trigger a merge (the log merge policy's merge_factor when a collection sets none)")
      ->default_val(index.merge_factor)
      ->check(CLI::PositiveNumber)
      ->check(CLI::Range(2, (std::numeric_limits<int>::max)()));
  app.add_option("--indexing.merge-max-bytes", index.merge_max_bytes,
                 "Largest merged segment, bytes, on local disk (0 = unlimited; a collection's merge_policy overrides)")
      ->transform(CLI::AsSizeValue(false))
      ->default_str("5GiB");
  app.add_option("--indexing.merge-max-docs", index.merge_max_docs,
                 "Largest merged segment, docs, on local disk (0 = unlimited; a collection's merge_policy overrides)")
      ->default_val(index.merge_max_docs)
      ->check(CLI::Range((int64_t)0, (int64_t)INT32_MAX));
  app.add_option("--indexing.merge-max-bytes-vector", index.merge_max_bytes_vector,
                 "Largest merged segment, bytes, with a vector field (0 = unlimited; a collection's merge_policy overrides)")
      ->transform(CLI::AsSizeValue(false))
      ->default_str("32GiB");
  app.add_option("--indexing.merge-max-docs-vector", index.merge_max_docs_vector,
                 "Largest merged segment, docs, with a vector field (0 = unlimited; a collection's merge_policy overrides)")
      ->default_val(index.merge_max_docs_vector)
      ->check(CLI::Range((int64_t)0, (int64_t)INT32_MAX));
  app.add_option("--indexing.merge-max-bytes-remote", index.merge_max_bytes_remote,
                 "Largest merged segment, bytes, on a remote (S3) directory (0 = unlimited; a collection's merge_policy overrides)")
      ->transform(CLI::AsSizeValue(false))
      ->default_str("1GiB");
  app.add_option("--indexing.merge-max-docs-remote", index.merge_max_docs_remote,
                 "Largest merged segment, docs, on a remote (S3) directory (0 = unlimited; a collection's merge_policy overrides)")
      ->default_val(index.merge_max_docs_remote)
      ->check(CLI::Range((int64_t)0, (int64_t)INT32_MAX));
  app.add_option("--indexing.background-threads", index.background_threads,
                 "Threads a vector index build or a merge may use while searches are running, "
                 "its own included; every worker when no search ran in the last 250 ms "
                 "(0 = half of --server.workers, at least 1; -1 = never narrowed)")
      ->default_val(index.background_threads)
      ->check(CLI::Range(-1, (std::numeric_limits<int>::max)()));
  app.add_flag("--indexing.source-default,!--no-indexing.source-default", index.source_default,
               "Keep every document as submitted (the _source_ stored resource) in new collections "
               "whose schema does not declare _source_; existing collections are unaffected")
      ->default_val(index.source_default);
  app.add_option("--indexing.rabitq-blocks", index.rabitq_blocks,
                 "Whether vector indexes with 1-bit RaBitQ codes also store them in 32-row blocks, which "
                 "about doubles their size and which only CPUs whose widest level is AVX2 scan: auto (when "
                 "this machine is one), always or never. Set it when other machines serve the index")
      ->default_val(index.rabitq_blocks)
      ->check(CLI::IsMember({"auto", "always", "never"}));
  app.add_option("--indexing.max-ram-mb", index.max_ram_mb,
                 "Shared indexing RAM cap for merge admission and inverter flushing (MiB, 0 = unlimited)")
      ->check(CLI::NonNegativeNumber)
      ->default_str("50% of --max-ram-mb");
  app.add_option("--indexing.pressure-flush-floor-mb", index.pressure_flush_floor_mb,
                 "Min idle-inverter size (MiB) to flush when over the shared indexing RAM cap")
      ->default_val(index.pressure_flush_floor_mb)
      ->check(CLI::PositiveNumber);
  app.add_option("--indexing.min-free-disk-mb", index.min_free_disk_mb,
                 "Refuse requests that add documents, with a retryable disk_full error, while the data "
                 "disk has less free space than this (MiB, 0 = no floor)")
      ->default_val(index.min_free_disk_mb)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--indexing.parallel-update-chunk-docs", index.parallel_update_chunk_docs,
                 "Split an update request of at least twice this many docs into chunks indexed in "
                 "parallel (0 = never split)")
      ->default_val(index.parallel_update_chunk_docs)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--indexing.parallel-update-max-chunks", index.parallel_update_max_chunks,
                 "Max chunks one update request is split into")
      ->default_val(index.parallel_update_max_chunks)
      ->check(CLI::PositiveNumber);

  app.add_option("--indexing.id-filter", index.id_filter,
                 "Membership filter over each segment's ids, used to skip segments when "
                 "applying deletes and updates: none, bloom, fuse8 or fuse16. A fuse filter "
                 "over more ids than min(2^24, --indexing.max-ram-mb / 4 / 34 B) is built as "
                 "bloom at max(32, --indexing.id-filter-bits-per-key) bits per id")
      ->default_val(index.id_filter)
      ->check(CLI::IsMember({"bloom", "fuse8", "fuse16", "none"}));
  app.add_option("--indexing.id-filter-bits-per-key", index.id_filter_bits_per_key,
                 "Bits per id of a bloom id filter (bloom only; the fallback above the "
                 "fuse key cap uses at least 32)")
      ->default_val(index.id_filter_bits_per_key)
      ->check(CLI::Range(1, 64));
  app.add_option("--indexing.id-filter-min-kb", index.id_filter_min_kb,
                 "Smallest bloom id filter per segment (bloom only, also the fallback above "
                 "the fuse key cap; KiB, 0 = sized by bits per id only)")
      ->default_val(index.id_filter_min_kb)
      ->check(CLI::Range(0, 1024));

  app.add_option("--indexing.max-request-body", ingest.max_request_body,
                 "Max buffered (non-streaming) request body; oversized -> 413 (e.g. 32MB)")
      ->transform(CLI::AsSizeValue(false))
      ->default_str("32MB");
  app.add_option("--indexing.max-record", ingest.max_record,
                 "Max size of one NDJSON record / document (default: max-request-body)")
      ->transform(CLI::AsSizeValue(false));
  app.add_option("--indexing.stream-batch-size", ingest.stream_batch_size,
                 "Streaming NDJSON: byte size for internal (non-atomic) mini-batches")
      ->transform(CLI::AsSizeValue(false))
      ->default_str("1MB");
  app.add_option("--indexing.stream-batch-docs", ingest.stream_batch_docs,
                 "Streaming NDJSON: doc count for internal (non-atomic) mini-batches")
      ->default_val(ingest.stream_batch_docs)
      ->check(CLI::PositiveNumber);
  app.add_option("--indexing.max-inflight-batches", ingest.max_inflight_batches,
                 "Streaming NDJSON batches per connection, and gRPC UpdateStream updates per call, in flight at once (0 = server.workers + 2)")
      ->default_val(ingest.max_inflight_batches)
      ->check(CLI::NonNegativeNumber);
  // No default_val: the -1 sentinels are resolved by resolveRamBudgets().
  app.add_option("--indexing.max-inflight-updates", ingest.max_inflight_updates,
                 "Node-wide updates admitted and not yet complete; past it updates are "
                 "refused or streams pause (0 = unlimited)")
      ->check(CLI::NonNegativeNumber)
      ->default_str("32 per server.workers, at least 256");
  app.add_option("--indexing.max-inflight-update-bytes", ingest.max_inflight_update_bytes,
                 "Node-wide raw request bytes of admitted updates (e.g. 512MB, 0 = unlimited)")
      ->transform(CLI::AsSizeValue(false))
      ->default_str("25% of --indexing.max-ram-mb, at least 2x --indexing.max-request-body");
  app.add_flag("--indexing.auto-create-collection,!--no-indexing.auto-create-collection",
               ingest.auto_create_collection, "Create missing collections on first use")
      ->default_val(ingest.auto_create_collection);

  app.add_option("--search.max-op-depth", search.max_op_depth,
                 "Max nesting depth of search operations in one request")
      ->default_val(search.max_op_depth)
      ->check(CLI::PositiveNumber);
  app.add_option("--search.cheap-max-us", search.cheap_max_us,
                 "Searches that recently took a thread for at most this many microseconds run at once; "
                 "others wait for a worker, and collections take turns (0 = off)")
      ->default_val(search.cheap_max_us)
      ->check(CLI::Range((int64_t)0, (int64_t)60'000'000));
  app.add_option("--search.fanout-grain-us", search.fanout_grain_us,
                 "Adaptive fan-out grain and credit in microseconds (-1 = never publish)")
      ->default_val(search.fanout_grain_us)
      ->check(CLI::Range((int64_t)-1, (int64_t)60'000'000))
      ->check(!CLI::Range((int64_t)0, (int64_t)0));
  app.add_option("--search.fanout-sibling-grain-us", search.fanout_sibling_grain_us,
                 "Fan-out grain with only idle SMT siblings in microseconds (-1 = never publish)")
      ->default_val(search.fanout_sibling_grain_us)
      ->check(CLI::Range((int64_t)-1, (int64_t)60'000'000))
      ->check(!CLI::Range((int64_t)0, (int64_t)0));
  app.add_option("--search.max-ops", search.max_ops,
                 "Max search operations in one request, across all nesting (0 = unlimited)")
      ->default_val(search.max_ops)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--search.max-result-window", search.max_result_window,
                 "Max offset + limit of one ranked list; format=docs exports and gets by id are exempt "
                 "(0 = unlimited)")
      ->default_val(search.max_result_window)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--search.max-facet-buckets", search.max_facet_buckets,
                 "Max buckets one field facet may return (0 = unlimited)")
      ->default_val(search.max_facet_buckets)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--search.request-memory-max-bytes",
                 search.request_memory_max_bytes,
                 "Per-request query-memory breaker ceiling (0 = unlimited)")
      ->default_val(search.request_memory_max_bytes)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--search.read-ahead-max-bytes", search.read_ahead_max_bytes,
                 "Per-request cap on bytes declared for read-ahead across rounds (0 = unlimited)")
      ->transform(CLI::AsSizeValue(false))
      ->default_str("256MiB");
  // No default_val: the -1 sentinel asks resolveRamBudgets() for the share.
  app.add_option("--search.node-request-memory-max-bytes",
                 search.node_request_memory_max_bytes,
                 "Node-wide ceiling on query memory tracked across running requests (0 = unlimited)")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::NonNegativeNumber)
      ->default_str("half of --max-ram-mb");
  app.add_option("--search.fuzzy-tables-max-bytes",
                 search.fuzzy_tables_max_bytes,
                 "Node-wide memory for the tables that make fuzzy queries fast (0 = none are built)")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::NonNegativeNumber)
      ->default_str("a sixteenth of --max-ram-mb");
  app.add_option("--search.word-rows-max-bytes",
                 search.word_rows_max_bytes,
                 "Node-wide memory for positional word rows and their builds (0 = none are built)")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::NonNegativeNumber)
      ->default_str("an eighth of --max-ram-mb, at least 256MiB or half of it");
  app.add_option("--search.column-codes-max-bytes",
                 search.column_codes_max_bytes,
                 "Node-wide memory for the codes that rank typed text by a column without reading it (0 = none are built)")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::NonNegativeNumber)
      ->default_str("a sixteenth of --max-ram-mb");
  app.add_option("--search.multiterm-max-expansions",
                 search.multiterm_max_expansions,
                 "Operator opt-in term cap per segment for prefix/wildcard/regex/range; "
                 "a merge can change acceptance (0 = off, default)")
      ->default_val(search.multiterm_max_expansions)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--search.multiterm-max-terms-examined",
                 search.multiterm_max_terms_examined,
                 "Dictionary terms all multi-term and fuzzy scans of one request "
                 "may visit; operator opt-in (0 = off, default)")
      ->default_val(search.multiterm_max_terms_examined)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--search.multiterm-max-postings",
                 search.multiterm_max_postings,
                 "Operator opt-in postings estimate: summed selected docFreq, excluding "
                 "fuzzy scored rewrites (0 = off, default)")
      ->default_val(search.multiterm_max_postings)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--search.multiterm-min-prefix-length",
                 search.multiterm_min_prefix_length,
                 "Pattern-only minimum literal prefix in bytes for unbounded prefix/wildcard/regex; "
                 "type-ahead keystrokes shorter than N are rejected (0 = off, default)")
      ->default_val(search.multiterm_min_prefix_length)
      ->check(CLI::NonNegativeNumber);
  app.add_option("--knn.scan-window-bytes", knn.scan_window_bytes,
                 "Flat kNN scans read a vector column on cached storage in windows of this size, "
                 "whole vectors")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::PositiveNumber)
      ->default_str("8MB");
  app.add_option("--knn.scan-ahead-bytes", knn.scan_ahead_bytes,
                 "Flat kNN scans advise this many bytes of a vector column on cached storage "
                 "ahead of the window they score")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::PositiveNumber)
      ->default_str("64MB");
  app.add_option("--knn.rescore-round-bytes", knn.rescore_round_bytes,
                 "The exact rescore of approximate kNN candidates on cached storage reads their "
                 "vectors in rounds of at most this many bytes")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::PositiveNumber)
      ->default_str("64MB");
  app.add_option("--knn.list-round-bytes", knn.list_round_bytes,
                 "An IVF kNN round on cached storage reads the inverted lists it scans in rounds "
                 "of at most this many bytes")
      ->transform(CLI::AsSizeValue(false))
      ->check(CLI::PositiveNumber)
      ->default_str("64MB");
}

void LuxirConfig::resolveRamBudgets() {
  if (max_ram_mb < 0) {
    int64_t systemMb = systemRamBytes() / (1024 * 1024);
    // A quarter leaves room for the OS page cache (mapped segments are read
    // through it), the allocator's own overhead, and everything not yet on a
    // budget.  Unknown system RAM falls back to unlimited rather than to a
    // guess that could be far too small on a big machine.
    max_ram_mb = systemMb / 4;
  }

  if (index.max_ram_mb < 0) {
    // Half the node budget: indexing is one of two big consumers, the other
    // being the search-side caches and reader structures.  A read-only node
    // never indexes, so it carves out nothing (0 is also "unlimited" for the
    // budget object, which is moot when nothing ever reserves against it).
    index.max_ram_mb = (read_only || !replication.source.empty()) ? 0 : max_ram_mb / 2;
  }

  if (search.node_request_memory_max_bytes < 0) {
    // The half of the node budget indexing does not take.
    search.node_request_memory_max_bytes = max_ram_mb > 0 ? max_ram_mb * 1024 * 1024 / 2 : 0;
  }

  if (search.fuzzy_tables_max_bytes < 0) {
    // They take one to ten bytes for each distinct term, so this is seldom
    // reached, and then the tables that are used least have to go.
    search.fuzzy_tables_max_bytes = max_ram_mb > 0 ? max_ram_mb * 1024 * 1024 / 16 : INT64_MAX;
  }

  if (search.word_rows_max_bytes < 0) {
    // The positions of a million long texts need more than a hundred MiB, and
    // without them typing in such a field takes twice as long.  Tables are only
    // built where they are used, so a small node may give them up to half.
    constexpr int64_t least = 256LL << 20;
    int64_t bytes = max_ram_mb * 1024 * 1024;
    search.word_rows_max_bytes = max_ram_mb > 0 ? (std::max)(bytes / 8, (std::min)(least, bytes / 2)) : least;
  }

  if (queryCacheBytes < 0) {
    // Each collection has a cache of its own, so the share is small. A cache keeps no set larger
    // than a fifth of it, and with less than 64 MiB that leaves out those of large segments.
    constexpr int64_t least = 64LL << 20, most = 256LL << 20;
    queryCacheBytes = max_ram_mb > 0 ? std::clamp(max_ram_mb * 1024 * 1024 / 32, least, most) : most;
  }

  if (search.column_codes_max_bytes < 0) {
    // A byte for each document and column that ranks typed text, seldom more
    // than a few columns.
    search.column_codes_max_bytes = max_ram_mb > 0 ? max_ram_mb * 1024 * 1024 / 16 : INT64_MAX;
  }

  if (index.max_inverter_ram_mb < 0) {
    // One inverter may hold the whole indexing budget - with a single stream
    // there is nothing else to hold it - but never more, and never more than
    // the pool can address.
    index.max_inverter_ram_mb =
        index.max_ram_mb > 0 ? (std::min)(index.max_ram_mb, IndexConfig::MAX_INVERTER_RAM_CAP_MB)
                             : IndexConfig::MAX_INVERTER_RAM_CAP_MB;
  }

  constexpr int64_t MiB = 1024 * 1024;
  if (ingest.max_inflight_updates < 0) {
    // Enough to keep every worker fed by many small pipelined updates; the
    // byte limit is what bounds memory.
    ingest.max_inflight_updates = (std::max)((int64_t)256, (int64_t)32 * server.resolveWorkers());
  }
  if (ingest.max_inflight_update_bytes < 0) {
    // Queued request bytes compete with the inverters they feed for the same
    // indexing RAM, so they take a minority share.  Two whole buffered
    // requests always fit, so one maximal request never waits on the limit
    // for long.
    int64_t share = index.max_ram_mb > 0 ? index.max_ram_mb * MiB / 4 : max_ram_mb * MiB / 8;
    ingest.max_inflight_update_bytes = share > 0 ? (std::max)(share, 2 * ingest.max_request_body) : 0;
  }
  if (server.grpc.resource_quota_mb < 0) {
    server.grpc.resource_quota_mb = max_ram_mb > 0 ? (std::max)((int64_t)64, max_ram_mb / 4) : 0;
  }
}

void LogConfig::validate() const {
  if (format != "text" && format != "json") throw std::invalid_argument("log.format must be text or json");
  if (slow_search_source_chars < 0) throw std::invalid_argument("log.slow-search-source-chars must not be negative");
  if (rate_limit_ms < 0) throw std::invalid_argument("log.rate-limit-ms must not be negative");
  if (summary_interval_s < 0) throw std::invalid_argument("log.summary-interval-s must not be negative");
}

// Two listeners may have one port only at different IP addresses, where the
// system decides. A name can stand for several addresses, and gRPC starts when
// only some of them are free: clients of the others reach the other listener.
void ServerConfig::checkPorts() const {
  struct Listener { const char* option; const std::string& host; int port; };
  std::vector<Listener> listeners;
  if (grpc.port >= 0) listeners.push_back({"server.grpc.port", host, grpc.port});
  if (http.enabled) listeners.push_back({"server.http.port", host, http.port});
  if (!admin.combined) {
    listeners.push_back({"server.admin.grpc.port", admin.host, admin.grpc_port});
    if (http.enabled) listeners.push_back({"server.admin.http.port", admin.host, admin.http_port});
  }
  if (search.grpc_port) {
    listeners.push_back({"server.search.grpc.port", search.host, *search.grpc_port});
  }
  if (http.enabled && search.http_port) {
    listeners.push_back({"server.search.http.port", search.host, *search.http_port});
  }
  auto isAddress = [](const std::string& name) {
    in6_addr buffer;
    return inet_pton(AF_INET, name.c_str(), &buffer) == 1 || inet_pton(AF_INET6, name.c_str(), &buffer) == 1;
  };
  for (size_t i = 0; i < listeners.size(); ++i) {
    for (size_t j = 0; j < i; ++j) {
      const auto& a = listeners[j];
      const auto& b = listeners[i];
      if (a.port == 0 || a.port != b.port) continue;
      if (a.host != b.host && isAddress(a.host) && isAddress(b.host)) continue;
      throw std::invalid_argument(std::format("{} and {} are both {}: each listener needs its own port", a.option,
                                              b.option, a.port));
    }
  }
}

void LuxirConfig::normalize() {
  if (!node.id.empty()) node.validate();
  log.validate();
  replication.validate();
  server.validate();
  resolveRamBudgets();

  // Only an explicitly set share can exceed the node budget; a derived one is
  // half of it.  Warned here rather than in resolveRamBudgets(), which runs
  // again per node and must stay quiet on repeat.
  if (max_ram_mb > 0 && index.max_ram_mb > max_ram_mb) {
    LOG_WARN("indexing.max-ram-mb={} exceeds the node budget max-ram-mb={}",
                 index.max_ram_mb, max_ram_mb);
  }
  if (index.max_ram_mb > 0 && index.max_ram_mb < index.max_inverter_ram_mb) {
    LOG_WARN("indexing.max-ram-mb={} is below indexing.max-inverter-ram-mb={}: one inverter "
                 "can fill the whole shared budget", index.max_ram_mb, index.max_inverter_ram_mb);
  }

  // Default the gRPC port to one past the HTTP port unless it was set explicitly.
  // With a Unix socket an unset port stays <0: no TCP listener.
  int grpcPort = server.grpc.port >= 0 ? server.grpc.port : server.http.port + 1;
  if (server.grpc.unix_socket.empty()) {
    server.grpc.port = grpcPort;
  } else {
    server.grpc.unix_socket = unixSocketPath(server.grpc.unix_socket);
    unixSocketMode(server.grpc.unix_socket_mode);
  }
  // Each admin port sits two above its data port (9402, 9403 by default); an
  // OS-assigned data port (0) makes its admin port OS-assigned too.
  if (server.admin.http_port < 0) server.admin.http_port = server.http.port ? server.http.port + 2 : 0;
  if (server.admin.grpc_port < 0) server.admin.grpc_port = grpcPort ? grpcPort + 2 : 0;
  server.tls.validate("tls", true);
  replication.tls.validate("replication.tls", false);

  if (store.backend == "ram" && store.data_dir != "luxir_data") {
    LOG_WARN("store.data-dir is ignored when store.backend=ram");
  }

  // Only an explicit value can be over the pool's addressability; the derived
  // one is already clamped (MemPool itself throws at the hard ceiling if a
  // pathological batch overshoots even the headroom the clamp leaves).
  if (index.max_inverter_ram_mb > IndexConfig::MAX_INVERTER_RAM_CAP_MB) {
    LOG_WARN("indexing.max-inverter-ram-mb={} exceeds the inverter pool's addressability; clamping to {}",
                 index.max_inverter_ram_mb, IndexConfig::MAX_INVERTER_RAM_CAP_MB);
    index.max_inverter_ram_mb = IndexConfig::MAX_INVERTER_RAM_CAP_MB;
  }
}

void LuxirConfig::apply() const {
  auto level = spdlog::level::from_str(log_level);
  if (level == spdlog::level::off) throw std::invalid_argument("Invalid log level: " + log_level);
  configureIndexingArena(index.huge_pages);
  fanoutGrainNs.store(search.fanout_grain_us < 0 ? FANOUT_GRAIN_NEVER
      : (uint64_t)search.fanout_grain_us * 1000, std::memory_order_relaxed);
  fanoutSiblingGrainNs.store(search.fanout_sibling_grain_us < 0 ? FANOUT_GRAIN_NEVER
      : (uint64_t)search.fanout_sibling_grain_us * 1000, std::memory_order_relaxed);
  LoadRegistry::enabled.store(search.fanout_grain_us >= 1, std::memory_order_relaxed);
  spdlog::set_level(level);
  logs::setFormat(log.format);
  auto& settings = logs::settings();
  settings.slowSearchMs = log.slow_search_ms;
  settings.slowSearchSourceChars = log.slow_search_source_chars;
  settings.slowIndexMs = log.slow_index_ms;
  settings.slowStorageMs = log.slow_storage_ms;
  settings.rateLimitMs = log.rate_limit_ms;
  setKnnScanWindows(knn.scan_window_bytes, knn.scan_ahead_bytes);
  setKnnRescoreRoundBytes(knn.rescore_round_bytes);
  setKnnListRoundBytes(knn.list_round_bytes);
}

} // namespace luxir
