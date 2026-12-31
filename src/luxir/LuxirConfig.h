// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include <oneapi/tbb/info.h>

#include "luxir/index/MergePolicy.h"

namespace CLI { class App; }

namespace luxir {

struct NodeConfig {
  std::string id; // empty: derive at LuxirNode construction
  bool random = false; // id was derived without a stable hostname:port
  void validate() const;
};

// TLS for a listener or a client.  An empty cert means plaintext.
struct TlsConfig {
  std::string cert;       // PEM certificate chain (leaf first)
  std::string key;        // PEM private key
  // PEM CA bundle.  On a server: present means clients must offer a
  // certificate that chains to it (mutual TLS).  On a client: the CAs that
  // may sign the server's certificate (empty: the system trust store).
  std::string ca;
  std::string min_version = "1.2";  // 1.2 or 1.3
  // TLS 1.2 cipher list (OpenSSL syntax).  The default allows only forward
  // secret AEAD suites, all of which are FIPS approved.
  std::string ciphers =
      "ECDHE-ECDSA-AES256-GCM-SHA384:ECDHE-RSA-AES256-GCM-SHA384:"
      "ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES128-GCM-SHA256";
  // TLS 1.3 suites.  ChaCha20 is left out because it is not FIPS approved.
  std::string ciphersuites = "TLS_AES_256_GCM_SHA384:TLS_AES_128_GCM_SHA256";

  bool enabled() const { return !cert.empty(); }
  // Throws std::invalid_argument naming the bad option; `prefix` is the
  // option group ("tls" or "replication.tls").
  void validate(const std::string& prefix, bool server) const;
};

// FIPS mode: load the OpenSSL FIPS provider and allow only approved algorithms.
struct FipsConfig {
  bool enabled = false;
  // Directory holding fips.so; empty: <prefix>/lib/ossl-modules beside <prefix>/bin/luxir.
  std::string module_dir;
  // The fipsmodule.cnf that `openssl fipsinstall` wrote for this fips.so on
  // this host; empty: <module_dir>/fipsmodule.cnf.
  std::string config;
};

struct ServerConfig {
  // Address the data listeners (search, update, get) bind.  Loopback by
  // default: serving other hosts is an explicit choice.
  std::string host = "127.0.0.1";

  // The admin listeners serve collection lifecycle, schema changes, cache
  // control, stats and metrics, and the replication and snapshot routes that
  // followers use.  None of these are served on the data listeners, so the
  // admin ports can be firewalled apart from the data ports.  Luxir has no
  // authentication: whoever can reach the admin ports can delete collections
  // and download index files.
  struct Admin {
    std::string host = "127.0.0.1";
    // <0: two above the matching data port (http.port + 2, grpc.port + 2).
    int http_port = -1;
    int grpc_port = -1;
    // Serve the admin surface on the data listeners too, as one listener per
    // protocol.  For single-host development only.
    bool combined = false;
  } admin;

  struct Search {
    std::string host = "127.0.0.1";
    // Each transport is disabled until its port is set. 0 requests an OS-assigned port.
    std::optional<int> http_port;
    std::optional<int> grpc_port;
  } search;

  TlsConfig tls;

  // Cap on buffered (rendered/serialized) response bytes, per HTTP connection
  // and per gRPC call (an HTTP/2 connection can multiplex several calls, each
  // with its own cap).  Streaming producers pause above this high-water mark
  // and resume once the buffer drains below half of it.  Values < 1 are
  // clamped to 1 by the servers.
  int64_t stream_buffer_bytes = 1 << 20;

  // Shutdown: how long gRPC calls get to finish once a stop signal arrives.
  // gRPC then cancels the calls still open, among them streams a client keeps
  // open between requests, which would otherwise hold the drain until killed.
  // Requests already running still finish (they observe the stop). 0 = wait
  // for every call.
  int64_t drain_timeout_ms = 20'000;

  // Worker threads of the node's task arena: indexing, merges, and parallel or
  // dispatched search.  Transport threads (HTTP shards, gRPC) enter the arena
  // through reserved slots and are not counted.  0 = auto: the affinity width
  // less one, leaving a core for the transport threads, except on nodes of at
  // most kSmallNodeCores, where holding a core back idles too much of the
  // machine (half of a 2-vCPU node) and the transport threads share instead.
  int workers = 0;
  static constexpr int kSmallNodeCores = 4;

  // Memory pressure admission (see MemoryPressure). The limit is the tightest
  // cgroup v2 memory.max over this process, capped by memory_limit_mb when
  // set; without a cgroup limit it is memory_limit_mb, else system RAM.
  // Thresholds are percentages of it: at soft new update requests are
  // refused, at hard new searches and further update stream batches too.
  // Each level is left only once usage drops hysteresis points below it.
  // sample_ms 0 disables the monitor.
  int64_t memory_limit_mb = 0;
  int memory_pressure_soft_percent = 85;
  int memory_pressure_hard_percent = 92;
  int memory_pressure_hysteresis_percent = 5;
  int64_t memory_pressure_sample_ms = 250;
  void validate() const;
  /// Throws when two listeners would share a port. Only for a process that listens.
  void checkPorts() const;
  // Threads of the node's control executor (ControlExecutor): administration,
  // schema changes, collection lifecycle, replication transfers and timers,
  // and detailed stats. Dedicated OS threads outside the worker pool.
  // At least 1.
  int control_threads = 2;

  // Threads of the executor that runs plugin HTTP routes registered with
  // HttpRouteExecutor::CONTROL. Separate from control_threads, so engine
  // control work never queues behind a plugin route blocked on storage.
  // At least 1.
  int plugin_control_threads = 4;

  int resolveWorkers() const {
    if (workers > 0) return workers;
    int cores = std::max(1, oneapi::tbb::info::default_concurrency());
    return cores <= kSmallNodeCores ? cores : cores - 1;
  }

  struct Grpc {
    // <0 means "derive from the HTTP port" (http.port + 1), resolved in normalize().
    // An explicit --server.grpc.port overrides.  With unix_socket set it is not
    // derived, and <0 means no TCP listener.
    int port = -1;
    // Unix domain socket to listen on (a path or unix: address; empty = none).
    std::string unix_socket;
    std::string unix_socket_mode = "0660";  // octal
    int threads = 0;  // 0 = auto
    // Max size of one received gRPC message (a unary request or one message of
    // a stream).  Larger messages fail with RESOURCE_EXHAUSTED before they are
    // decoded.  0 = inherit ingest.max_request_body, so the gRPC and HTTP
    // buffered-request ceilings move together.  Values above INT_MAX (gRPC's
    // own ceiling) are clamped by the server.
    int64_t max_receive_message_size = 0;
    // Serve the gRPC reflection service.  Off by default: it lists the API to
    // anyone who can connect.
    bool reflection = false;
    // HTTP/2 SETTINGS_MAX_CONCURRENT_STREAMS: calls one client connection
    // may have open at once.  0 = gRPC's own default (unlimited).
    int64_t max_concurrent_streams = 1024;
    // Memory gRPC itself may use for transport buffers, across connections
    // (grpc::ResourceQuota); under pressure it shrinks windows and refuses
    // new calls.  -1 = auto: a quarter of the node budget (max_ram_mb), at
    // least 64 MiB, or unlimited when that budget is.  0 = unlimited.
    int64_t resource_quota_mb = -1;

    /// Resolve threads: 0 means auto (affinity-aware concurrency / 2, minimum 1).
    int resolveThreads() const {
      if (threads > 0) return threads;
      return std::max(1, oneapi::tbb::info::default_concurrency() / 2);
    }
  } grpc;

  struct Http {
    bool enabled = true;
    int port = 9400;
    int threads = 0;  // 0 = auto

    // Client wait limits in milliseconds; 0 disables one. Each counts only
    // time the server spends waiting on the client: a request the server is
    // working on, a commit wait, or a stream it has paused for backpressure is
    // never timed. A timeout closes the connection.
    // Header: a new connection's first bytes, and a request's headers from
    // their first byte.
    int64_t header_timeout_ms = 10'000;
    // Body: the longest gap between reads of a request body that make
    // progress, buffered or streaming NDJSON. A long stream that keeps
    // sending is never cut.
    int64_t body_timeout_ms = 30'000;
    // Idle: a keep-alive connection waiting for its next request.
    int64_t idle_timeout_ms = 60'000;
    // Open connections; past it a new connection is closed as accepted.
    // 0 = auto: half the soft RLIMIT_NOFILE. -1 = unlimited.
    int64_t max_connections = 0;
    // Node-wide bytes of buffered (non-streaming) request bodies being read or
    // served. A request that would exceed it is refused with 503 before its
    // body is read; a request arriving while no other holds bytes is always
    // admitted (indexing.max-request-body bounds it). 0 = auto: 8 x
    // indexing.max-request-body.
    int64_t max_buffered_body_bytes = 0;

    /// Resolve shards: 0 means auto (affinity-aware concurrency, minimum 1).
    int resolveThreads() const {
      if (threads > 0) return threads;
      return std::max(1, oneapi::tbb::info::default_concurrency());
    }
  } http;
};

struct CheckedDirConfig {
  std::string sync = "off";              // off, warn, throw
};

struct StoreConfig {
  std::string backend = "ram";           // built in: ram, fs, shared_fs; plugins may add more
  std::string data_dir = "luxir_data";
  // Layers wrapped around the backend, innermost first, inside checked_dir and read_only.
  std::vector<std::string> layers;
  // COMPONENT.KEY=VALUE settings, grouped by backend or layer name.
  std::map<std::string, std::map<std::string, std::string>> options;
  uint64_t ram_limit_mb = 0; // RAM storage only; zero is unlimited.
  CheckedDirConfig checked_dir;
  // Superseded commits, in milliseconds. -1: 0 on exclusive stores, 5 minutes on shared stores.
  int64_t retention_ms = -1;
  int64_t refresh_poll_ms = -1; // Shared stores: -1 resolves to min(1000, retention/4).
  int64_t refresh_margin_ms = -1; // Shared stores: -1 resolves to retention/2.
  // Before a collection serves at startup: none trusts the manifest footer and
  // file sizes; full also reads every file the committed snapshot lists and
  // checks its size and xxh3, failing only that collection on a mismatch.
  std::string verify_on_open = "none";   // none, full
  // Collections opened at a time at startup (each on its own thread); 1 opens
  // them one after another. verify_on_open=full always opens one at a time.
  uint32_t open_threads = 8;
  // Background re-verification of every published snapshot's files; a
  // mismatch makes the collection unavailable. Zero disables it.
  uint64_t scrub_interval_s = 0;
  uint64_t scrub_max_bytes_per_sec = 64ULL * 1024 * 1024; // zero is unthrottled
};

struct IndexConfig {
  bool huge_pages = true;
  // An inverter's MemPool can address at most 4 GiB.  The per-inverter cap is
  // clamped below that, leaving ~282 MiB of headroom for the overshoot of the
  // batch that trips the check (it is evaluated once per batch, not per doc).
  static constexpr int64_t MAX_INVERTER_RAM_CAP_MB = 4000000000LL / (1024 * 1024);

  // Per-inverter auto-flush cap, checked once at the end of each update batch:
  // an inverter past it is flushed to a segment and the next batch gets a fresh
  // one.  See IndexWriter::perInverterRamBytes.
  //
  // It is a backstop, not a budget of its own: bounding total indexing RAM is
  // the shared max_ram_mb's job (inverters reserve against it and idle ones are
  // shed under pressure), so -1 = auto just keeps one inverter from outgrowing
  // that shared cap - or from outgrowing pool addressability, which is what it
  // resolves to when the shared cap is unlimited.
  int64_t max_inverter_ram_mb = -1;              // RAM cap (MiB), -1 = auto
  int64_t max_merge_working_set_mb = 0;          // 0 = the indexing RAM budget
  // Shared indexing RAM cap (MiB) for merge admission and inverter flushing.
  // -1 = auto: half of the node-wide max_ram_mb, or 0 on a read-only node (it
  // never indexes, so it carves out no indexing share).  0 = unlimited.
  // Resolved by LuxirConfig::resolveRamBudgets().
  int64_t max_ram_mb = -1;
  int64_t pressure_flush_floor_mb = 4;           // min idle-inverter size to shed when over the shared cap
  // Requests adding documents are refused while the data disk has less free
  // than this (MiB, 0 = no floor).
  int64_t min_free_disk_mb = 512;
  // Intra-request parallelism: a large update message is split into chunks of at
  // least this many docs indexed in parallel, at most parallel_update_max_chunks.
  // See IndexWriter::parallelUpdateChunkDocs.  0 disables splitting.
  int64_t parallel_update_chunk_docs = 250;
  int parallel_update_max_chunks = 8;
  int merge_factor = 10;
  // Node default merge size caps (0 = unlimited), by collection kind; a
  // collection's merge_policy fields override them.  Read at launch.
  uint64_t merge_max_bytes = MergeLimits::DEFAULT_MAX_BYTES;
  int64_t merge_max_docs = MergeLimits::DEFAULT_MAX_DOCS;
  uint64_t merge_max_bytes_vector = MergeLimits::VECTOR_MAX_BYTES;
  int64_t merge_max_docs_vector = MergeLimits::VECTOR_MAX_DOCS;
  uint64_t merge_max_bytes_remote = MergeLimits::REMOTE_MAX_BYTES;
  int64_t merge_max_docs_remote = MergeLimits::REMOTE_MAX_DOCS;
  MergeLimitDefaults mergeLimitDefaults() const {
    return {merge_max_bytes, merge_max_docs, merge_max_bytes_vector, merge_max_docs_vector,
            merge_max_bytes_remote, merge_max_docs_remote};
  }
  // Threads a vector index build or a merge may use while searches are
  // running (its own thread included); with no search in the last 250 ms it
  // uses every worker. 0 = auto: half of server.workers, at least 1. -1 =
  // never narrowed. See BackgroundGate.
  int background_threads = 0;
  int resolveBackgroundThreads(int workers) const {
    if (background_threads < 0) return 0;
    if (background_threads > 0) return background_threads;
    return std::max(1, workers / 2);
  }
  // The membership filter flushes and merges write over each segment's ids
  // (reader/IdFilter.h): none, bloom, fuse8 or fuse16. Each segment records its
  // own choice, so changing it needs no reindex and merges move segments to it.
  // A fuse builder sized for more ids than IdFilter::maxFuseKeysFor(max_ram_mb)
  // builds bloom at 32 or more bits per id instead.
  std::string id_filter = "fuse16";
  // Bloom only (an explicit bloom, and the fallback above the fuse key cap).
  uint32_t id_filter_bits_per_key = 16;
  uint32_t id_filter_min_kb = 16;  // bloom only: smallest filter per segment
  // Whether a new collection keeps each document as submitted (the "_source_"
  // stored resource) when its schema does not declare it. Applied once, when the
  // collection is created: the entry is then part of its schema, so changing this
  // never alters an existing collection. A create request opts out with
  // "_source_": {"enabled": false}.
  bool source_default = false;
  // Whether 1-bit RaBitQ lists also hold their codes in 32-row blocks: "auto"
  // where this machine's scans read them, or "always" / "never" for indexes
  // that another kind of CPU serves.
  std::string rabitq_blocks = "auto";
};

struct IngestConfig {
  // All byte sizes are stored in bytes; the CLI accepts size suffixes (e.g. 32MB).

  // Max size of a single buffered (non-streaming) request body - e.g. a /update
  // carrying an all_or_none request, or a /query.  Oversized -> 413, rejected at the
  // JSON layer.  It is also the default gRPC max receive message size (see
  // ServerConfig::Grpc::max_receive_message_size).  A whole such request lands in one
  // inverter, so this is also what bounds a single non-streaming update's RAM.
  // Keep it GENEROUS: a low limit is a trap - it passes in testing and fails fatally
  // in production on a larger doc or atomic batch.  A future goal is to GUARANTEE a
  // minimum acceptable size (a fixed doc count, or a whole nested document + its
  // children, must always fit).
  int64_t max_request_body = 32 * 1024 * 1024;

  // Hard cap on ONE NDJSON record (one document) on the STREAMING path, where the
  // buffered-body cap does NOT apply (the body is read unbounded).  It exists to stop
  // a single record with no newline from accumulating unbounded in the framer; the
  // buffered-body cap cannot serve that role because streaming lifts it.  Defaults to
  // max_request_body (a single doc need be no larger than a whole buffered request);
  // set explicitly only to cap individual streamed docs differently.
  int64_t max_record = 0;   // 0 = inherit max_request_body

  // Streaming NDJSON: the stream is cut into internal update batches (each a separate
  // NON-ATOMIC UpdateRequest) at whichever of these it reaches first.  NOT a limit on
  // how many docs may be streamed (that is unbounded) - just the granularity at which
  // docs are handed to the engine.  Bigger batches amortize the update-graph overhead
  // at the cost of transient staging memory.
  int64_t stream_batch_size = 1 * 1024 * 1024;
  int64_t stream_batch_docs = 10000;

  // Maximum number of streaming NDJSON batches one connection has decoding or
  // being indexed at once, and of updates one gRPC UpdateStream call has in
  // flight (admitted, not yet answered).  0 derives the window from the node's workers
  // (server.workers) plus two; 1 indexes one batch at a time.  An indexed batch
  // frees its slot without waiting for earlier batches to complete.  Staging
  // memory grows roughly with this window, and live inverter memory grows with
  // min(window, workers).
  int64_t max_inflight_batches = 0;
  // The resolved window: also the most updates one gRPC UpdateStream call
  // has admitted and not yet answered.
  int64_t inflightBatches(int workers) const {
    return max_inflight_batches == 0 ? (int64_t)workers + 2 : max_inflight_batches;
  }

  // Node-wide admission of update requests (UpdateAdmission): updates that
  // are admitted and not yet complete, across every transport and
  // collection, and the raw request bytes they hold.  Past either limit a
  // unary gRPC Update fails with RESOURCE_EXHAUSTED, a buffered HTTP update
  // gets 429 with Retry-After, and gRPC UpdateStream calls and NDJSON streams
  // stop reading until updates complete.  An update larger than the whole
  // byte limit is admitted alone.
  // Count: -1 = auto, 32 per task arena worker (server.workers), at least
  // 256.  0 = unlimited.
  int64_t max_inflight_updates = -1;
  // Bytes: -1 = auto, a quarter of indexing.max-ram-mb (or an eighth of
  // max-ram-mb when that is unlimited), at least two max_request_body; 0 =
  // unlimited (also the auto value when every RAM budget is unlimited).
  int64_t max_inflight_update_bytes = -1;

  // Effective per-record cap: max_record if set, else the buffered-body cap.
  int64_t maxRecordBytes() const { return max_record != 0 ? max_record : max_request_body; }

  // Missing collections are created on first use by default.
  bool auto_create_collection = true;
};

struct SearchConfig {
  // A search over HTTP or gRPC runs at once if others like it recently took a
  // thread for at most this long; the rest wait for a worker, and collections
  // take turns (SearchScheduler). 0 turns this off: HTTP searches then all run
  // on their connection's thread, and gRPC ones on workers in order of arrival.
  int64_t cheap_max_us = 2000;
  // Process-wide fan-out policy, installed by LuxirConfig::apply().
  int64_t fanout_grain_us = 50;
  int64_t fanout_sibling_grain_us = 1000;
  // Max nesting depth of search operations in one request (ops within ops).
  // A request-shape limit like the query parsers' nesting budget, but much
  // lower: every level is a full search operation, not just a query node.
  int max_op_depth = 10;
  // Max search operations in one request, counted across every nesting level
  // (named ops, fusion sources, and row ops). Zero is unlimited.
  int64_t max_ops = 1000;
  // Max offset + limit of one ranked list (top_docs, a fusion, a fusion
  // source's candidate pool). An explicit page past it is rejected; limit -1
  // means all matches up to it. Two requests are exempt: the
  // response_format=docs export, which streams every match, and a get by id,
  // which its ids bound. Zero is unlimited.
  int64_t max_result_window = 10000;
  // Max buckets one field facet may return. An explicit larger limit is
  // rejected; limit -1 (all) fails if all is more. Zero is unlimited.
  int64_t max_facet_buckets = 65536;
  // Per-request query-memory breaker ceiling; zero (the default) tracks but
  // never rejects. Facet aggregate state is the first charge site; sorts and
  // domains will join it over time. Sizing guidance when enabling: a
  // 278,741-bucket min/max metric needs a 10-byte state;
  // 278,741 * 10 * (32 live collectors + one merge copy), plus 33 * 64 KiB
  // reservation tails, is 158,536,389 bytes - so 160 MiB covers it.
  // Early-merge degradation is future work.
  size_t request_memory_max_bytes = 0;
  // Bytes one request may declare for read-ahead across all rounds (0 = unlimited).
  size_t read_ahead_max_bytes = 256ull << 20;
  // Node-wide ceiling on the memory tracked by all running requests together;
  // a charge that would pass it fails its request with the retryable
  // node_request_memory_exceeded. -1 = auto: half of max_ram_mb (the share
  // indexing leaves), or unlimited when max_ram_mb is; 0 = unlimited.
  int64_t node_request_memory_max_bytes = -1;
  // Memory for the tables that find similar terms (TermHeadsCache), builds
  // included. -1 = auto: a sixteenth of max_ram_mb, or unlimited when that is;
  // 0 builds none.
  int64_t fuzzy_tables_max_bytes = -1;
  // Includes builds and readers pinning retired tables. Auto uses an eighth
  // of the node budget, but at least 256 MiB, or half of the budget if that is
  // less. 256 MiB with no node limit. Zero builds none.
  int64_t word_rows_max_bytes = -1;
  // One byte per document and numeric column that factors on typed text read
  // (ColumnCodes), builds included. -1 = auto: a sixteenth of max_ram_mb, or
  // unlimited when that is; 0 builds none.
  int64_t column_codes_max_bytes = -1;
  // Term-dictionary expansion guards for prefix, wildcard, regex, string
  // range, and fuzzy queries (see MultiTermLimits). Zero is unlimited; a
  // request can never raise or disable them.
  int32_t multiterm_max_expansions = 0;
  int64_t multiterm_max_terms_examined = 0;
  int64_t multiterm_max_postings = 0;
  // Pattern-only minimum literal prefix for unbounded prefix/wildcard/regex.
  int32_t multiterm_min_prefix_length = 0;
};

struct KnnConfig {
  // A flat (exact) kNN scan that reads most of a vector column on cached
  // storage reads it in windows of scan_window_bytes, rounded down to whole
  // vectors, and advises the windows of the next scan_ahead_bytes while it
  // scores. Mapped and RAM files are scanned in place. Applied to
  // KnnQuery::tuning.scanWindowBytes and scanAheadBytes; they never change results.
  int64_t scan_window_bytes = 8 * 1024 * 1024;
  int64_t scan_ahead_bytes = 64 * 1024 * 1024;
  // The exact rescoring of approximate (IVF) candidates on cached storage
  // reads a stage's candidate vectors of every segment in one round, in
  // rounds of at most this many bytes of cache chunks (at least one read),
  // each released before the next. Applied to
  // KnnQuery::tuning.rescoreRoundBytes; it never changes results.
  int64_t rescore_round_bytes = 64 * 1024 * 1024;
  // An IVF round on cached storage reads the inverted lists it scans, of
  // every segment, in one round, in rounds of at most this many bytes (whole
  // 64 KiB chunks, at least one scan unit), each released once scanned.
  // Applied to KnnQuery::tuning.listRoundBytes; it never changes results.
  int64_t list_round_bytes = 64 * 1024 * 1024;
};

struct ReplicationConfig {
  int64_t pin_idle_timeout_ms = 60'000;
  uint64_t pin_retained_bytes = 1024ULL * 1024 * 1024;
  int64_t follower_timeout_ms = 90'000;
  // A follower's delay before reconnecting to a lost source, and before its first
  // retry of a failed collection sync (doubling per consecutive failure, to 60 s).
  int64_t retry_ms = 1000;
  std::string source;
  std::string tenants; // comma-separated; empty subscribes to every tenant
  // Comma-separated http:// or https:// nodes that serve verified file copies,
  // tried in order before the source; they never decide which commit is current.
  std::string peers;
  // Client TLS for https:// sources and peers: tls.ca verifies the server,
  // tls.cert and tls.key are the client certificate for mutual TLS.
  TlsConfig tls;
  uint64_t max_acknowledgments = 262144; // node-wide follower/collection rows
  int downloads = 2; // node-wide concurrent collection downloads
  std::vector<std::string> tenantFilter() const;
  std::vector<std::string> peerList() const;
  void validate() const;
};

struct BucketSyncConfig {
  std::map<std::string, std::string> options; // S3 target options, separate from local storage.
  int64_t interval_ms = 10'000;
  int64_t retention_ms = 300'000;
  bool enabled() const { return !options.empty(); }
};

struct LogConfig {
  std::string format = "text";  // text | json
  // Thresholds for the slow-operation lines; <0 disables one, 0 logs every
  // occurrence. Copied into logs::settings() by LuxirConfig::apply().
  int64_t slow_search_ms = 1000;
  int64_t slow_search_source_chars = 1024;  // request JSON in a slow-search line; 0 omits it
  int64_t slow_index_ms = 5000;
  int64_t slow_storage_ms = 1000;
  int64_t rate_limit_ms = 10000;  // gap between two lines of one rate-limited call site
  int64_t summary_interval_s = 60;  // node activity summary line; 0 disables it
  void validate() const;
};

struct LuxirConfig {
  NodeConfig node;
  ReplicationConfig replication;
  BucketSyncConfig bucket_sync;
  // Serve an existing data directory without owning it: the write lock is not taken,
  // nothing is written, and every mutating request is rejected.  Lets a second process
  // query a directory another instance is writing.  The view is the commit that was
  // current when this node started; there is no reopen yet, so later commits by the
  // writer are not picked up until restart.
  bool read_only = false;

  // Node-wide RAM budget (MiB): what this process may use for the memory it
  // manages explicitly - indexing structures today, caches as they are folded
  // in.  -1 = auto (25% of system RAM, or of the cgroup limit under a
  // container); 0 = unlimited.  Subsystem budgets left at their own auto
  // sentinel take a share of this.  Resolved by resolveRamBudgets().
  int64_t max_ram_mb = -1;

  std::string log_level = "info";
  LogConfig log;
  // Of each collection. -1 = auto: a 32nd of max_ram_mb, but 64 MiB at least and
  // 256 MiB at most, which is also the value without a limit; 0 caches nothing.
  int64_t queryCacheBytes = -1;
  FipsConfig fips;
  ServerConfig server;
  StoreConfig store;
  IndexConfig index;
  IngestConfig ingest;
  SearchConfig search;
  KnnConfig knn;

  /// Register common CLI options on an app, bound to this config's fields.
  void addOptions(CLI::App& app);

  /// Resolve the auto (-1) RAM sentinels: max_ram_mb to a share of system RAM,
  /// index.max_ram_mb to a share of that, and the budgets sized from them
  /// (update admission, the gRPC resource quota).  Idempotent, and called both by
  /// normalize() and by LuxirNode, so a config built in code (tests, embedding)
  /// gets the same budgets as one parsed from the command line.
  void resolveRamBudgets();

  /// Normalize and validate config after parsing.
  void normalize();

  /// Apply non-node settings (spdlog level and format, logs::settings(), process-wide
  /// kNN tuning). Call after parse.
  void apply() const;
};

/// RAM this process should consider available, in bytes: total system RAM,
/// capped by the cgroup memory limit when running under one.  0 when it cannot
/// be determined.
int64_t systemRamBytes();

} // namespace luxir
