// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "Prometheus.h"
#include "luxir/util/Metrics.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>
#include <stdexcept>

namespace luxir {
namespace {
std::string number(double value) {
  if (std::isinf(value)) return value > 0 ? "+Inf" : "-Inf";
  if (std::isnan(value)) return "NaN";
  char buffer[64];
  auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (result.ec != std::errc{}) throw std::runtime_error("metric conversion failed");
  return {buffer, result.ptr};
}
std::string line(std::string_view name, double value, std::string_view labels) {
  return std::string(name) + (labels.empty() ? "" : "{" + std::string(labels) + "}") + " " + number(value) + "\n";
}
std::string join(std::string_view labels, std::string_view more) {
  if (labels.empty()) return std::string(more);
  return std::string(labels) + "," + std::string(more);
}

class Renderer {
  PrometheusText& out;
public:
  explicit Renderer(PrometheusText& out) : out(out) {}
  void gauge(std::string_view name, std::string_view help, double value, std::string_view labels = {}) {
    out.sample(name, help, "gauge", value, labels);
  }
  void counter(std::string_view name, std::string_view help, double value, std::string_view labels = {}) {
    out.sample(name, help, "counter", value, labels);
  }
  // `name` prefixes the completion counter and the in-flight gauge; `duration`
  // names the histogram.
  void activity(std::string_view name, std::string_view duration, const api::ActivityStats& a,
                std::span<const double> bounds, std::string_view labels = {}) {
    gauge(std::string(name) + "_in_flight", "Operations currently in flight.", (double)a.in_flight, labels);
    constexpr std::string_view help = "Completed operations by outcome.";
    counter(std::string(name) + "_total", help, (double)a.ok, join(labels, "outcome=\"ok\""));
    counter(std::string(name) + "_total", help, (double)a.error, join(labels, "outcome=\"error\""));
    counter(std::string(name) + "_total", help, (double)a.cancelled, join(labels, "outcome=\"cancelled\""));
    out.histogram(duration, "Operation duration in seconds, including failed operations.",
                  bounds, a.duration, labels);
  }
  void histogram(std::string_view name, std::string_view help, std::span<const double> bounds,
                 const api::HistogramStats& h, std::string_view labels = {}) {
    out.histogram(name, help, bounds, h, labels);
  }
};

void service(Renderer& r, const api::ServiceStats& s) {
  r.gauge("luxir_build_info", "Luxir build version, CPU target, source commit, and the vector kernels selected at startup.", 1,
          PrometheusText::label("version", s.version) + "," + PrometheusText::label("cpu_target", s.cpu_target) + "," +
          PrometheusText::label("source_commit", s.source_commit) + "," +
          PrometheusText::label("faiss_simd", s.faiss_simd) + "," + PrometheusText::label("blas_core", s.blas_core));
  r.gauge("luxir_node_read_only", "Node is configured read only.", s.read_only);
  for (auto [transportName, transport] : {std::pair{"http", &s.http}, {"grpc", &s.grpc}}) {
    auto t = PrometheusText::label("transport", transportName);
    for (const auto& [operation, activity] : transport->operations)
      r.activity("luxir_requests", "luxir_request_duration_seconds", activity, s.request_duration_bounds,
                 t + "," + PrometheusText::label("operation", operation));
    for (const auto& [kind, count] : transport->errors)
      r.counter("luxir_request_errors_total", "Failed HTTP requests or gRPC calls, by the kind of their first error.",
                (double)count, t + "," + PrometheusText::label("kind", kind));
    r.counter("luxir_request_body_bytes_total", "Received application payload bytes, excluding transport framing.", (double)transport->received_bytes, t);
    r.counter("luxir_response_body_bytes_total", "Application payload bytes submitted for sending, including failed deliveries.", (double)transport->sent_bytes, t);
    r.counter("luxir_stream_pauses_total", "Response producers paused by flow control.", (double)transport->stream_pauses, t);
  }
  const auto& admission = s.update_admission;
  r.gauge("luxir_update_admission_in_flight", "Updates admitted node-wide and not yet complete.", (double)admission.in_flight);
  r.gauge("luxir_update_admission_in_flight_bytes", "Raw request bytes of admitted, incomplete updates.", (double)admission.in_flight_bytes);
  r.gauge("luxir_update_admission_max_in_flight", "Node-wide limit on admitted updates; zero means unlimited.", (double)admission.max_in_flight);
  r.gauge("luxir_update_admission_max_bytes", "Node-wide limit on admitted update bytes; zero means unlimited.", (double)admission.max_bytes);
  r.counter("luxir_update_admission_rejected_total", "Unary gRPC and buffered HTTP updates refused by node-wide admission.", (double)admission.rejected);
  r.counter("luxir_update_admission_paused_total", "Times an update stream stopped reading for want of node-wide admission room.", (double)admission.paused);
  r.gauge("luxir_http_connections", "Live HTTP sessions, including idle keep-alive connections.", (double)s.http.connections);
  r.gauge("luxir_http_io_threads", "Running HTTP connection shard threads (excludes the accept thread).", (double)s.http.io_threads);
  r.counter("luxir_http_rejected_connections_total", "HTTP connections closed on accept past server.http.max-connections.",
            (double)s.http.rejected_connections);
  r.counter("luxir_http_accept_errors_total", "Failed HTTP accepts (such as EMFILE), each retried after a backoff.",
            (double)s.http.accept_errors);
  for (auto [kind, count] : {std::pair{"header", s.http.header_timeouts}, {"body", s.http.body_timeouts},
                             {"idle", s.http.idle_timeouts}})
    r.counter("luxir_http_timeouts_total", "HTTP connections closed waiting on the client, by what they waited for.",
              (double)count, PrometheusText::label("kind", kind));
  r.gauge("luxir_http_buffered_body_bytes", "Bytes reserved by buffered HTTP request bodies being read or served.",
          (double)s.http.buffered_body_bytes);
  r.counter("luxir_http_buffered_body_rejections_total", "HTTP requests refused with 503 at server.http.max-buffered-body-bytes.",
            (double)s.http.buffered_body_rejections);
  r.activity("luxir_searches", "luxir_search_duration_seconds", s.search, s.request_duration_bounds);
  r.histogram("luxir_search_execution_duration_seconds", "Search body execution, excluding scheduler waits and later streaming drains.",
              s.request_duration_bounds, s.search_execution);
  r.histogram("luxir_search_queue_wait_seconds", "Searches waiting to execute, from submission or the end of a min_commit wait.",
              s.request_duration_bounds, s.search_queue_wait);
  r.counter("luxir_search_resource_exhausted_total", "Searches rejected by resource limits, including the request memory breaker.", (double)s.search_resource_exhausted);
  r.counter("luxir_search_warnings_total", "Searches that reported at least one warning.", (double)s.search_warnings);
  r.counter("luxir_search_read_rounds_total", "Cache rounds searches waited for.", (double)s.search_read_rounds);
  r.counter("luxir_search_read_ranges_total", "Ranges searches read through cache rounds.", (double)s.search_read_ranges);
  r.counter("luxir_search_read_bytes_total", "Bytes of the ranges searches read through cache rounds.", (double)s.search_read_bytes);
  r.counter("luxir_search_source_requests_total", "Preads and object GETs sent for reads searches started.", (double)s.search_source_requests);
  r.counter("luxir_search_source_bytes_total", "Bytes those requests returned.", (double)s.search_source_bytes);
  const auto& f = s.search_fanout;
  r.counter("luxir_search_fanout_parallel_searches_total",
            "Adaptive (max_parallel 0) searches that published at least one fan-out share.", (double)f.parallel_searches);
  constexpr std::string_view fanoutDecisions = "Adaptive fan-out evaluations, by whether they published or what refused them.";
  for (auto [outcome, count] : {std::pair{"published", f.published}, {"no_split", f.no_split}, {"capped", f.capped},
                                {"siblings_only", f.siblings_only}, {"saturated", f.saturated}, {"vetoed", f.vetoed}})
    r.counter("luxir_search_fanout_decisions_total", fanoutDecisions, (double)count, PrometheusText::label("outcome", outcome));
  r.counter("luxir_search_fanout_shares_total", "Fan-out shares submitted by adaptive evaluations.", (double)f.shares);
  r.counter("luxir_search_fanout_streams_total", "Published claiming streams.", (double)f.streams);
  constexpr std::string_view opened = "Published streams that opened a scorer, by operation.";
  r.counter("luxir_search_fanout_streams_opened_total", opened, (double)f.ranking_streams_opened,
            PrometheusText::label("operation", "ranking"));
  r.counter("luxir_search_fanout_streams_opened_total", opened, (double)f.count_streams_opened,
            PrometheusText::label("operation", "count"));
  r.counter("luxir_search_fanout_ranking_vetoes_total", "Large score-window walks that required one stream.",
            (double)f.ranking_vetoes);
  const auto& scheduling = s.search_scheduling;
  constexpr std::string_view placed = "Searches over HTTP and gRPC, by where they ran.";
  for (auto [place, count] : {std::pair{"receiver", scheduling.receiver}, {"light", scheduling.light}, {"queue", scheduling.queued}})
    r.counter("luxir_search_placed_total", placed, (double)count, PrometheusText::label("place", place));
  constexpr std::string_view waiting = "Searches waiting for a light thread or, in the queue, for a worker.";
  r.gauge("luxir_search_waiting", waiting, (double)scheduling.light_waiting, PrometheusText::label("place", "light"));
  r.gauge("luxir_search_waiting", waiting, (double)scheduling.queue_waiting, PrometheusText::label("place", "queue"));
  r.gauge("luxir_search_queue_running", "Searches from the queue that run on workers.", (double)scheduling.queue_running);
  r.gauge("luxir_search_light_threads", "Light threads started for cheap searches.", (double)scheduling.light_threads);
  constexpr std::string_view placeWait = "Waits for a light thread or, in the queue, for a worker.";
  r.histogram("luxir_search_place_wait_seconds", placeWait, s.request_duration_bounds, scheduling.light_wait,
              PrometheusText::label("place", "light"));
  r.histogram("luxir_search_place_wait_seconds", placeWait, s.request_duration_bounds, scheduling.queue_wait,
              PrometheusText::label("place", "queue"));
  r.histogram("luxir_search_receiver_held_seconds",
              "How long searches kept the HTTP thread that received them, while its other connections wait.",
              s.request_duration_bounds, scheduling.receiver_held);
  r.activity("luxir_index_batches", "luxir_index_batch_duration_seconds", s.index_batches, s.request_duration_bounds);
  r.histogram("luxir_index_update_wait_seconds", "Update messages waiting in a writer, from submission to the start of processing.",
              s.request_duration_bounds, s.update_wait);
  constexpr std::string_view docs = "Documents accepted into indexing or rejected/rolled back; acceptance is not durable acknowledgment.";
  r.counter("luxir_ingest_documents_total", docs, (double)s.documents_accepted, "outcome=\"accepted\"");
  r.counter("luxir_ingest_documents_total", docs, (double)s.documents_rejected, "outcome=\"rejected\"");
  for (const auto& [kind, count] : s.document_errors)
    r.counter("luxir_ingest_document_errors_total", "Documents rejected with an error of their own, by error kind.",
              (double)count, PrometheusText::label("kind", kind));
  r.counter("luxir_ingest_delete_ids_total", "Accepted delete IDs, not the number of matching documents removed.", (double)s.delete_ids_accepted);
  for (const auto& [reason, count] : s.common_grams_omitted)
    r.counter("luxir_common_grams_omitted_total", "Segment fields whose common word pairs were omitted at build time.",
              (double)count, PrometheusText::label("reason", reason));
  for (auto [kind, activity] : {std::pair{"flush", &s.flush}, {"commit", &s.commit}, {"merge_publish", &s.merge_publish},
                                {"delete_pass", &s.delete_pass}, {"merge", &s.merge}, {"vector_build", &s.vector_build},
                                {"fuzzy_table_build", &s.fuzzy_table_build},
                                {"word_rows_build", &s.word_rows_build}, {"column_codes_build", &s.column_codes_build},
                                {"reader_refresh", &s.reader_refresh},
                                {"reader_wait", &s.reader_wait}})
    r.activity("luxir_background", "luxir_background_duration_seconds", *activity, s.background_duration_bounds,
               PrometheusText::label("kind", kind));
  r.gauge("luxir_control_threads", "Control executor threads (administration, replication transfers, detailed stats).", (double)s.control_threads);
  r.gauge("luxir_control_busy", "Control executor tasks running now.", (double)s.control_busy);
  r.gauge("luxir_control_queued", "Control executor tasks waiting for a thread.", (double)s.control_queued);
  r.counter("luxir_control_tasks_total", "Control executor tasks completed.", (double)s.control_completed);
}

void memory(Renderer& r, const api::MemoryStats& m) {
  r.gauge("luxir_search_request_memory_limit_bytes", "Per-request tracked search memory ceiling; zero disables rejection.", (double)m.search_request_limit_bytes);
  r.gauge("luxir_search_node_request_memory_bytes", "Query memory tracked across all running searches.", (double)m.search_node_request_bytes);
  r.gauge("luxir_search_node_request_memory_limit_bytes", "Node-wide ceiling on tracked search memory; zero means unlimited.", (double)m.search_node_request_limit_bytes);
  const auto& p = m.pressure;
  for (auto state : {"normal", "soft", "hard"})
    r.gauge("luxir_memory_pressure_state", "Memory pressure admission state; 1 for the current one.", p.state == state,
            PrometheusText::label("state", state));
  r.gauge("luxir_memory_pressure_used_bytes", "Memory pressure measure: unreclaimable cgroup usage, or process anonymous RSS.", (double)p.used_bytes);
  r.gauge("luxir_memory_pressure_limit_bytes", "Limit the memory pressure thresholds are fractions of.", (double)p.limit_bytes);
  for (auto [level, ratio] : {std::pair{"soft", p.soft_ratio}, {"hard", p.hard_ratio}})
    r.gauge("luxir_memory_pressure_threshold_ratio", "Memory pressure thresholds as fractions of the limit.", ratio,
            PrometheusText::label("level", level));
  r.counter("luxir_memory_pressure_transitions_total", "Memory pressure state changes.", (double)p.transitions);
  constexpr std::string_view rejections = "Requests refused at admission, by the work refused and its cause.";
  for (auto [work, cause, count] : {std::tuple{"update", "memory_pressure_soft", p.rejected_updates_soft},
                                    {"update", "memory_pressure_hard", p.rejected_updates_hard},
                                    {"update_batch", "memory_pressure_hard", p.rejected_update_batches},
                                    {"search", "memory_pressure_hard", p.rejected_searches},
                                    {"search", "node_request_memory", m.search_node_request_rejected}})
    r.counter("luxir_admission_rejections_total", rejections, (double)count,
              PrometheusText::label("work", work) + "," + PrometheusText::label("cause", cause));
  r.gauge("luxir_node_memory_budget_bytes", "Configured budget for managed memory; not an RSS ceiling. Zero means unlimited.", (double)m.node_budget_bytes);
  if (m.range_cache) {
    const auto& c = *m.range_cache;
    r.gauge("luxir_range_cache_info", "Range cache protection mode and reason for its one-way switch.", 1,
        PrometheusText::label("mode", c.mode) + "," + PrometheusText::label("switch_reason", c.switch_reason));
    r.gauge("luxir_range_cache_draining", "Eviction is waiting for unrecorded requests.", c.draining);
    r.gauge("luxir_range_cache_headroom_requests", "Unrecorded request roots still in flight.", (double)c.headroom_requests);
    r.gauge("luxir_range_cache_headroom_reserve_bytes", "Effective gap that triggers the initial switch.", (double)c.headroom_reserve_bytes);
    r.gauge("luxir_range_cache_drain_seconds", "Elapsed drain duration, final after the drain completes.", (double)c.drain_ns / 1e9);
    r.counter("luxir_range_cache_drain_admission_failures_total", "Required asks refused while the headroom drain prevented reclaim.",
        (double)c.drain_admission_failures);
    r.gauge("luxir_range_cache_overflow_live_bytes", "Disk space held by reads served past the cache.", (double)c.overflow_live_bytes);
    r.gauge("luxir_range_cache_closed_grace_bytes", "Closed-file bytes awaiting headroom readers.", (double)c.closed_grace_bytes);
    for (auto [name, help, value] : {
             std::tuple{"luxir_range_cache_capacity_bytes", "Configured cap on everything the range cache charges.", c.capacity_bytes},
             {"luxir_range_cache_chunk_bytes", "Unit the range cache loads and evicts.", c.chunk_bytes},
             {"luxir_range_cache_charged_bytes", "Bytes charged now: data, file state and engine bookkeeping.", c.charged_bytes},
             {"luxir_range_cache_peak_charged_bytes", "Highest charged bytes since start.", c.peak_charged_bytes},
             {"luxir_range_cache_engine_bytes", "Charged bytes of the engine's own bookkeeping.", c.engine_bytes},
             {"luxir_range_cache_resident_bytes", "Readable chunk bytes.", c.resident_bytes},
             {"luxir_range_cache_loading_bytes", "Bytes of fetches in flight.", c.loading_bytes},
             {"luxir_range_cache_stale_chunks", "Chunks whose memory could not be discarded: charged, not readable.", c.stale_chunks},
             {"luxir_range_cache_files", "File states alive, including closed ones still waiting to be freed.", c.files}})
      r.gauge(name, help, (double)value);
    for (auto [name, help, value] : {
             std::tuple{"luxir_range_cache_fetches_total", "Source reads the range cache completed.", c.fetches},
             {"luxir_range_cache_fetch_bytes_total", "Chunk bytes source reads loaded, merged gap chunks included.", c.fetch_bytes},
             {"luxir_range_cache_fetch_failures_total", "Source reads that failed.", c.fetch_failures},
             {"luxir_range_cache_fetch_retries_total", "Reissued source reads after a transient failure.", c.fetch_retries},
             {"luxir_range_cache_joins_total", "Required asks that waited on a fetch another ask had started.", c.joins},
             {"luxir_range_cache_gap_bytes_total", "Bytes read only because a merged fetch crossed them.", c.gap_bytes},
             {"luxir_range_cache_advisory_dropped_total", "Read advice not acted on: no room, or its request expired.", c.advisory_dropped},
             {"luxir_range_cache_admission_attempts_total", "Reclaim attempts made for a required ask at the cap.", c.admission_attempts},
             {"luxir_range_cache_admission_waits_total", "Admission attempts made after waiting for room.", c.admission_waits},
             {"luxir_range_cache_admission_failures_total", "Required asks the cache refused for want of room, drain refusals included.", c.admission_failures},
             {"luxir_range_cache_overflow_reads_total", "Required reads served past the cache.", c.overflow_reads},
             {"luxir_range_cache_overflow_bytes_total", "Source bytes read past the cache.", c.overflow_bytes},
             {"luxir_range_cache_passes_total", "Eviction passes.", c.passes},
             {"luxir_range_cache_discarded_chunks_total", "Chunks evicted.", c.discarded_chunks}})
      r.counter(name, help, (double)value);
  }
  const auto& ram = m.indexing_budget;
  r.gauge("luxir_index_ram_reserved_bytes", "Indexing RAM reservations, which may temporarily exceed the soft cap.", (double)ram.reserved_bytes);
  r.gauge("luxir_index_ram_budget_bytes", "Shared indexing RAM cap; zero means unlimited.", (double)ram.limit_bytes);
  r.gauge("luxir_index_ram_draining_bytes", "Reserved indexing RAM currently draining through flushes.", (double)ram.draining_bytes);
  r.gauge("luxir_index_ram_pending_merge_bytes", "Pending merge demand, capped at the indexing RAM budget when limited.", (double)ram.pending_merge_bytes);
  r.gauge("luxir_index_ram_admission_held", "1 while document updates are held for the indexing RAM budget.", ram.admission_held ? 1 : 0);
  r.gauge("luxir_index_ram_retained_delete_bytes", "Resident delete packets across all owners; part of the reservations and not freed by flushing.", (double)ram.retained_delete_bytes);
  r.gauge("luxir_storage_ram_bytes", "RAM storage bytes owned by the node; not disk usage.", (double)m.storage_ram.used_bytes);
  r.gauge("luxir_storage_ram_limit_bytes", "RAM storage cap; zero means unlimited or not applicable.", (double)m.storage_ram.limit_bytes);
  r.gauge("luxir_schema_cache_bytes", "Estimated parsed schema payload held by snapshots and readers.", (double)m.schema_cache_bytes);
  r.gauge("luxir_live_docs_heap_bytes", "Heap bitmaps of live docs generations loaded from sparse files.", (double)m.live_docs_heap_bytes);
  const auto& f = m.field_metadata;
  for (auto [part, count, bytes] : {std::tuple{"directory", f.directories, f.directory_bytes}, {"page", f.pages, f.page_bytes},
                                    {"entry", f.entries, f.entry_bytes}, {"name", f.names, f.name_bytes},
                                    {"opened_page", f.opened_pages, f.opened_page_bytes},
                                    {"opened_entry", f.opened_entries, f.opened_entry_bytes},
                                    {"live_view", f.live_views, f.live_view_bytes}}) {
    auto labels = PrometheusText::label("part", part);
    r.gauge("luxir_field_metadata_objects", "Cached field metadata objects. The live_view part counts child live-doc views and vector rank-liveness views, including those that borrow bitmap words.", (double)count, labels);
    r.gauge("luxir_field_metadata_bytes", "Cached field metadata payload bytes, excluding allocator overhead.", (double)bytes, labels);
  }
  const auto& t = m.fuzzy_tables;
  r.gauge("luxir_fuzzy_tables", "Tables in memory for finding similar terms, one for each segment and field that has one.", (double)t.tables);
  r.gauge("luxir_fuzzy_tables_bytes", "Memory of those tables and of the builds under way.", (double)t.bytes);
  if (t.max_bytes) r.gauge("luxir_fuzzy_tables_max_bytes", "Limit on that memory; zero means that no tables are built. Absent when unlimited.", (double)*t.max_bytes);
  r.counter("luxir_fuzzy_tables_refusals_total", "Builds of such tables that found no room.", (double)t.refused);
  r.counter("luxir_fuzzy_tables_evictions_total", "Tables that gave way to others.", (double)t.evicted);
  constexpr std::string_view lookups = "Searches of a segment's terms for similar ones, by whether a table was there; fields with few terms, which need none, are not counted.";
  for (auto [table, count] : {std::pair{"yes", t.lookups_with_table}, {"no", t.lookups_without_table}})
    r.counter("luxir_fuzzy_tables_lookups_total", lookups, (double)count, PrometheusText::label("table", table));
  for (auto [name, what, demand, stats] : {
           std::tuple{"luxir_word_rows", "positional word-row", "Scored proximity demands", &m.word_rows},
           {"luxir_column_codes", "column-code", "Segments of typed searches ranked by a column", &m.column_codes}}) {
    auto named = [&](std::string_view suffix) { return std::string(name).append(suffix); };
    auto told = [&](std::string_view text) { return fmt::format(fmt::runtime(text), what); };
    r.gauge(name, told("Number of {} tables in memory."), (double)stats->tables);
    r.gauge(named("_bytes"), told("Charged bytes for {} tables and their builds."), (double)stats->bytes);
    r.gauge(named("_max_bytes"), told("Limit on charged bytes for {} tables."), (double)stats->max_bytes);
    r.gauge(named("_ready_bytes"), told("Bytes of completed {} tables."), (double)stats->ready_bytes);
    r.gauge(named("_peak_bytes"), told("Peak charged bytes for {} tables."), (double)stats->peak_bytes);
    r.counter(named("_refusals_total"), told("Builds of {} tables refused for lack of room."), (double)stats->refused);
    r.counter(named("_evictions_total"), told("Evicted {} tables."), (double)stats->evicted);
    for (auto [table, count] : {std::pair{"yes", stats->lookups_with_table}, {"no", stats->lookups_without_table}}) {
      r.counter(named("_lookups_total"), std::string(demand).append(" by table availability."),
                (double)count, PrometheusText::label("table", table));
    }
  }
  r.gauge("luxir_allocator_stats_available", "Whether jemalloc statistics are available.", m.jemalloc.has_value());
  if (!m.jemalloc) return;
  const auto& j = *m.jemalloc;
  for (auto [kind, value] : {std::pair{"allocated", j.allocated_bytes}, {"active", j.active_bytes},
      {"metadata", j.metadata_bytes}, {"resident", j.resident_bytes}, {"mapped", j.mapped_bytes},
      {"retained", j.retained_bytes}, {"dirty", j.dirty_bytes}})
    r.gauge("luxir_allocator_bytes", "Jemalloc accounting; resident is an allocator estimate, not process RSS.", (double)value, PrometheusText::label("kind", kind));
  for (auto [name, arena] : {std::pair{"indexing", &j.indexing}, {"big_buffer", &j.big_buffer}}) {
    r.gauge("luxir_allocator_arena_allocated_bytes", "Live arena allocations.", (double)arena->allocated_bytes, PrometheusText::label("arena", name));
    r.gauge("luxir_allocator_arena_resident_bytes", "Allocator estimate of resident arena memory.", (double)arena->resident_bytes, PrometheusText::label("arena", name));
  }
}

void uncleanExit(Renderer& r, const api::UncleanExitStats& e) {
  r.gauge("luxir_unclean_exit_info", "The previous process on this data directory did not shut down cleanly; cause is its likeliest reason.", 1,
          PrometheusText::label("cause", e.cause) + "," + PrometheusText::label("version", e.version));
  r.gauge("luxir_unclean_exit_timestamp_seconds", "Last sign of life of the previous process (its last memory sample, else its start), since Unix epoch.",
          (double)(e.last_sample ? e.last_sample : e.started) / 1e3);
  r.gauge("luxir_unclean_exit_resident_bytes", "Resident memory of the previous process at its last memory sample.", (double)e.resident_bytes);
  if (e.cgroup_bytes >= 0)
    r.gauge("luxir_unclean_exit_cgroup_memory_bytes", "Cgroup memory.current of the previous process at its last memory sample.", (double)e.cgroup_bytes);
  if (e.cgroup_max_bytes > 0)
    r.gauge("luxir_unclean_exit_cgroup_memory_max_bytes", "Cgroup memory.max of the previous process at its last memory sample.", (double)e.cgroup_max_bytes);
  std::map<std::pair<std::string_view, std::string_view>, int> running;
  for (const auto& request : e.requests) running[{request.tenant, request.collection}]++;
  r.gauge("luxir_unclean_exit_requests", "Requests the previous process was running when it died, including untracked ones.",
          (double)(e.requests.size() + e.untracked));
  for (const auto& [id, count] : running)
    r.gauge("luxir_unclean_exit_collection_requests", "Requests the previous process was running when it died, by collection.",
            (double)count, PrometheusText::label("tenant", id.first) + "," + PrometheusText::label("collection", id.second));
}

void scrub(Renderer& r, const api::ScrubStats& s) {
  r.counter("luxir_scrub_passes_total", "Completed checksum scrub passes over every collection.", (double)s.passes);
  r.counter("luxir_scrub_files_total", "Files checked by the checksum scrub.", (double)s.files);
  r.counter("luxir_scrub_read_bytes_total", "Bytes read by the checksum scrub.", (double)s.bytes);
  r.counter("luxir_scrub_mismatches_total", "Checksum mismatches, EIO, or unexpectedly missing files.", (double)s.mismatches);
  r.counter("luxir_scrub_errors_total", "Other file check errors; retried on the next pass.", (double)s.errors);
  if (s.last_pass_end)
    r.gauge("luxir_scrub_last_pass_end_timestamp_seconds", "When the last completed scrub pass ended, since Unix epoch.", s.last_pass_end / 1e3);
}

void cache(Renderer& r, const api::QueryCacheStats& c, const std::string& labels) {
  r.gauge("luxir_filter_cache_resident_bytes", "Resident filter-cache payload bytes.", (double)c.resident_bytes, labels);
  r.gauge("luxir_filter_cache_metadata_bytes", "Filter-cache metadata bytes.", (double)c.metadata_bytes, labels);
  r.gauge("luxir_filter_cache_budget_bytes", "Filter-cache payload budget; zero disables caching.", (double)c.max_bytes, labels);
  constexpr std::string_view uses = "Membership uses, once per request, key and value unit; looks excluded. Reset by cache-control reset_counters.";
  r.counter("luxir_filter_cache_uses_total", uses, (double)c.hits, labels + ",route=\"resident\"");
  r.counter("luxir_filter_cache_uses_total", uses, (double)c.misses, labels + ",route=\"ordinary\"");
  for (auto [name, value] : {std::pair{"builds", c.builds}, {"evictions", c.evictions}, {"purges", c.purges},
      {"admissions", c.admissions}, {"publish_rejects", c.publish_rejects}, {"oversized_key_bypasses", c.oversized_key_bypasses},
      {"build_attempts", c.build_attempts}, {"byproduct_inserts", c.byproduct_inserts},
      {"unrepaid_evictions", c.unrepaid_evictions}, {"population_deferred", c.population_deferred},
      {"capacity_deferred", c.capacity_deferred},
      {"assumed_charges", c.assumed_charges}, {"observed_charges", c.observed_charges},
      {"assumed_credits", c.assumed_credits}, {"observed_credits", c.observed_credits},
      {"reader_stable_hits", c.reader_stable_hits}, {"reader_stable_refreshes", c.reader_stable_refreshes},
      {"reader_stable_retires", c.reader_stable_retires}})
    r.counter(std::string("luxir_filter_cache_") + name + "_total", "Filter-cache events; reset by cache-control reset_counters.", (double)value, labels);
  r.counter("luxir_filter_cache_build_seconds_total", "Claimed build time, including rejected publications; excludes byproducts. Reset by cache-control reset_counters.", (double)c.build_us / 1e6, labels);
  r.counter("luxir_filter_cache_estimated_saved_seconds_total", "Credits times their reference production time; assumed credits are one. Reset by cache-control reset_counters.", (double)c.estimated_saved_us / 1e6, labels);
  r.counter("luxir_filter_cache_unpaid_build_seconds_total", "Uncredited claimed build time at capacity eviction. Reset by cache-control reset_counters.", (double)c.unpaid_build_us / 1e6, labels);
  r.gauge("luxir_filter_cache_outstanding_debt_seconds", "Outstanding investment weighted by reference production time.", (double)c.outstanding_debt_us / 1e6, labels);
}

void collectionActivity(Renderer& r, const api::CollectionActivityStats& a, const std::string& labels) {
  for (auto [name, seconds, help, o] : {
           std::tuple{"luxir_collection_searches", "luxir_collection_search_seconds_total",
                      "Searches that reached the collection, by outcome.", &a.searches},
           {"luxir_collection_index_batches", "luxir_collection_index_batch_seconds_total",
            "Index batches the collection's writer processed, by outcome.", &a.index_batches},
           {"luxir_collection_commits", "luxir_collection_commit_seconds_total",
            "Whole commits of the collection, by outcome; kept across writer reopens.", &a.commits}}) {
    auto total = std::string(name) + "_total";
    r.counter(total, help, (double)o->ok, labels + ",outcome=\"ok\"");
    r.counter(total, help, (double)o->error, labels + ",outcome=\"error\"");
    r.counter(total, help, (double)o->cancelled, labels + ",outcome=\"cancelled\"");
    r.counter(seconds, "Summed duration of the completions; divide its rate by the completion rate for the mean.",
              o->seconds, labels);
  }
  constexpr std::string_view docs = "Documents accepted into the collection's indexing or rejected/rolled back.";
  r.counter("luxir_collection_documents_total", docs, (double)a.documents_accepted, labels + ",outcome=\"accepted\"");
  r.counter("luxir_collection_documents_total", docs, (double)a.documents_rejected, labels + ",outcome=\"rejected\"");
  r.counter("luxir_collection_delete_ids_total", "Accepted delete IDs.", (double)a.delete_ids_accepted, labels);
}

void indexLock(Renderer& r, const api::IndexLockStats& l, const std::string& labels) {
  r.histogram("luxir_index_lock_hold_seconds", "How long the writer's index lock was held.", backgroundBounds, l.hold, labels);
  r.gauge("luxir_index_lock_max_hold_seconds", "The longest index lock hold since the writer opened.", l.max_hold_us / 1e6, labels);
  r.counter("luxir_index_lock_long_holds_total", "Index lock holds of 100 ms or more.", (double)l.long_holds, labels);
  r.histogram("luxir_index_lock_wait_seconds", "How long contended acquisitions of the writer's index lock waited.",
              backgroundBounds, l.wait, labels);
  r.gauge("luxir_index_lock_max_wait_seconds", "The longest index lock wait since the writer opened.", l.max_wait_us / 1e6, labels);
  r.counter("luxir_index_lock_long_waits_total", "Index lock waits of 100 ms or more.", (double)l.long_waits, labels);
  r.counter("luxir_writer_segment_opens_total", "Segment readers the writer opened rather than reused.", (double)l.segment_opens, labels);
  r.counter("luxir_writer_locked_segment_opens_total", "Segment readers the writer opened while holding its index lock.",
            (double)l.locked_segment_opens, labels);
  r.counter("luxir_writer_locked_segment_open_seconds_total", "Time spent opening segment readers under the index lock.",
            l.locked_segment_open_us / 1e6, labels);
}

void commitPhases(Renderer& r, const api::CommitPhaseStats& c, const std::string& labels) {
  r.counter("luxir_commit_phase_commits_total", "Published commits and merge publications timed by phase.", (double)c.commits, labels);
  constexpr std::string_view help = "Time published commits spent in each phase.";
  for (auto [phase, us] : {std::pair{"queued", c.queued_us}, {"deletes", c.deletes_us}, {"prepare", c.prepare_us},
                           {"overlays", c.overlays_us}, {"sync", c.sync_us}, {"publish", c.publish_us},
                           {"cleanup", c.cleanup_us}})
    r.counter("luxir_commit_phase_seconds_total", help, us / 1e6, labels + "," + PrometheusText::label("phase", phase));
  r.gauge("luxir_commit_max_seconds", "The longest published commit since the writer opened, admission to cleanup.", c.max_us / 1e6, labels);
  r.counter("luxir_commit_synced_files_total", "Files published commits made durable.", (double)c.synced_files, labels);
}

void deleteLookups(Renderer& r, const api::DeleteLookupStats& d, const std::string& labels) {
  r.counter("luxir_delete_lookup_segments_total", "Segments commits and delete passes offered delete ids.", (double)d.segments, labels);
  constexpr std::string_view help = "Delete ids offered to segments, by outcome; offered = clipped + unindexed + filtered + probed.";
  for (auto [outcome, count] : {std::pair{"offered", d.offered}, {"clipped", d.clipped}, {"unindexed", d.unindexed},
                                {"filtered", d.filtered}, {"probed", d.probed}, {"found", d.found}})
    r.counter("luxir_delete_lookup_ids_total", help, (double)count, labels + "," + PrometheusText::label("outcome", outcome));
}

void bucketSync(Renderer& r, const api::BucketSyncStatus& sync, std::string_view name, std::string_view collection = {}) {
  auto gauge = [&](std::string_view measure, double value, std::string_view labels = {}) {
    r.gauge(name, "Bucket snapshot synchronization status.", value,
            join(join(PrometheusText::label("measure", measure), collection), labels));
  };
  gauge("local_generation", (double)sync.local_generation);
  gauge("bucket_generation", (double)sync.bucket_generation);
  gauge("bytes_pending", (double)sync.bytes_pending);
  if (sync.seconds_since_in_sync) gauge("seconds_since_in_sync", *sync.seconds_since_in_sync);
  gauge("state", 1, PrometheusText::label("state", sync.state));
}

void s3Client(Renderer& r, const api::S3ClientStats& s) {
  auto labels = PrometheusText::label("role", s.role);
  for (auto [name, help, value] : {
           std::tuple{"luxir_s3_requests_total", "Logical S3 submissions, including submit refusals and excluding provider HTTP.", s.requests},
           {"luxir_s3_attempts_total", "S3 transfer starts, including failed connects.", s.attempts},
           {"luxir_s3_retries_total", "Extra S3 transfer starts, including throttling and authentication retries.", s.retries},
           {"luxir_s3_backoffs_total", "Retry delays scheduled, including delays later cancelled.", s.backoffs},
           {"luxir_s3_ambiguous_begins_total", "Multipart initiations that may have applied.", s.ambiguous_begins},
           {"luxir_s3_throttles_total", "Recognized S3 throttle replies.", s.throttles},
           {"luxir_s3_credential_fetches_total", "Completed credential provider rounds, including the successful open.", s.credential_fetches},
           {"luxir_s3_credential_failures_total", "Credential provider rounds with a fetch error or refused reply.", s.credential_failures},
           {"luxir_s3_credential_unchanged_total", "Credential provider rounds that repeated the credentials in use.", s.credential_unchanged},
           {"luxir_s3_credential_rejections_total", "Rejected credential generations still current at renewal.", s.credential_rejections},
           {"luxir_s3_auth_replays_total", "S3 requests requeued for new credentials.", s.auth_replays},
           {"luxir_s3_request_errors_total", "S3 requests completed with an exception, including cancellation.", s.request_errors},
           {"luxir_s3_unknown_writes_total", "Conditional writes returned as unknown before caller verification.", s.unknown_writes}})
    r.counter(name, help, (double)value, labels);
  r.gauge("luxir_s3_credential_waiters", "S3 requests currently waiting for credentials.", (double)s.credential_waiters, labels);
  if (s.credential_seconds) {
    r.gauge("luxir_s3_credential_seconds", "Whole seconds remaining until the signing cutoff.", (double)*s.credential_seconds, labels);
  }
}

void collections(Renderer& r, const api::StatsResponse& stats) {
  uint64_t available = 0, unavailable = 0;
  for (const auto& c : stats.collections) {
    auto labels = PrometheusText::label("tenant", c.tenant) + "," + PrometheusText::label("collection", c.name);
    if (c.bucket_sync) bucketSync(r, *c.bucket_sync, "luxir_collection_bucket_sync", labels);
    bool ok = !c.error && !c.shards.empty();
    ++(ok ? available : unavailable);
    r.gauge("luxir_collection_available", "Collection is available for requests.", ok, labels);
    r.gauge("luxir_collection_storage_ram_bytes", "RAM storage bytes owned by the collection.", (double)c.storage_ram_bytes, labels);
    if (!ok) continue;
    const auto& index = c.shards[0].index;
    if (index.freshness) {
      const auto& f = *index.freshness;
      r.gauge("luxir_storage_observation_known", "An authoritative snapshot observation succeeded.", f.observed, labels);
      r.gauge("luxir_storage_observation_age_seconds", "Age of the last authoritative snapshot observation.", f.observation_age_ms / 1000.0, labels);
      r.gauge("luxir_storage_refresh_lag_seconds", "Observation age beyond the configured poll interval.", f.refresh_lag_ms / 1000.0, labels);
      r.gauge("luxir_storage_freshness_admissible", "Shared-store freshness permits new requests.", f.admissible, labels);
      r.gauge("luxir_storage_refresh_poll_seconds", "Effective shared-store poll interval.", f.poll_interval_ms / 1000.0, labels);
      r.gauge("luxir_storage_refresh_margin_seconds", "Effective shared-store admission margin.", f.admission_margin_ms / 1000.0, labels);
      r.gauge("luxir_storage_retention_seconds", "Configured shared-store retention.", f.retention_ms / 1000.0, labels);
      r.counter("luxir_storage_observations_total", "Successful authoritative snapshot observations.", (double)f.observations, labels);
      r.counter("luxir_storage_refresh_failures_total", "Failed authoritative snapshot observations.", (double)f.refresh_failures, labels);
      r.counter("luxir_storage_stale_admissions_total", "Requests rejected by shared-store freshness admission.", (double)f.rejected_admissions, labels);
    }
    const auto& t = index.totals;
    constexpr std::string_view documents = "Documents in flushed index segments; excludes documents still in inverters.";
    r.gauge("luxir_index_documents", documents, (double)t.live_docs, labels + ",state=\"live\"");
    r.gauge("luxir_index_documents", documents, (double)t.deleted_docs, labels + ",state=\"deleted\"");
    r.gauge("luxir_index_segments", "Current flushed index segments.", (double)t.segments, labels);
    // A merge can leave the writer with fewer segments than the last commit.
    r.gauge("luxir_index_uncommitted_segments", "Flushed segments not in the last published snapshot.",
            t.segments > t.committed_segments ? (double)(t.segments - t.committed_segments) : 0, labels);
    r.gauge("luxir_index_committed_bytes", "Bytes in the current snapshot file descriptors; excludes in-flight and retained files.", (double)t.committed_bytes, labels);
    if (t.bytes) r.gauge("luxir_index_directory_bytes", "Bytes in the index directory listing, including metadata and finished files not yet published.", (double)*t.bytes, labels);
    r.gauge("luxir_index_last_commit_timestamp_seconds", "Last published commit time since Unix epoch; age alone does not imply stale data.", index.commit_time / 1e6, labels);
    r.gauge("luxir_snapshot_pins", "Current snapshot pins.", (double)index.snapshot_pins, labels);
    r.gauge("luxir_snapshot_retained_bytes", "Retired bytes held only by snapshot pins.", (double)index.pin_retained_bytes, labels);
    r.counter("luxir_snapshot_pin_drops_total", "Snapshot pins dropped before release.", (double)index.pin_idle_drops, labels + ",reason=\"idle\"");
    r.counter("luxir_snapshot_pin_drops_total", "Snapshot pins dropped before release.", (double)index.pin_budget_drops, labels + ",reason=\"budget\"");
    r.gauge("luxir_merge_tasks", "Outstanding merge tasks, including queued work.", (double)index.active_merges, labels);
    r.gauge("luxir_vector_overlay_builds", "Running commits asked to build vector overlays, through publication.", (double)index.vector_overlay_builds_running, labels);
    r.gauge("luxir_inverters", "Indexing inverters by state.", (double)index.inverters_busy, labels + ",state=\"busy\"");
    r.gauge("luxir_inverters", "Indexing inverters by state.", (double)index.inverters_idle, labels + ",state=\"idle\"");
    r.gauge("luxir_inverters", "Indexing inverters by state.", (double)index.inverters_flushing, labels + ",state=\"flushing\"");
    r.counter("luxir_merge_reclaims_total", "Merges started to reclaim deletes of segments the merge policy no longer merges.", (double)index.reclaim_merges, labels);
    r.gauge("luxir_index_pending_update_versions", "Writer only: update versions accepted but not yet in a durable commit.", (double)index.pending_update_version, labels);
    r.gauge("luxir_index_held_update_batches", "Writer only: updates and commits held back while the indexing RAM budget is over its cap.", (double)index.held_update_batches, labels);
    r.counter("luxir_index_held_update_batches_total", "Writer only: updates and commits held back since the writer opened.", (double)index.held_update_batches_total, labels);
    r.gauge("luxir_index_held_update_longest_wait_seconds", "Writer only: longest wait of a held update or commit since the writer opened.", index.held_update_longest_wait_us / 1e6, labels);
    r.gauge("luxir_index_retained_delete_bytes", "Delete packets retained by the writer, counted once per packet.", (double)index.retained_delete_bytes, labels);
    if (index.index_lock) indexLock(r, *index.index_lock, labels);
    if (index.commit_phases) commitPhases(r, *index.commit_phases, labels);
    if (index.delete_lookups) deleteLookups(r, *index.delete_lookups, labels);
    if (c.activity) collectionActivity(r, *c.activity, labels);
    cache(r, index.query_cache, labels);
  }
  r.gauge("luxir_collections", "Collections by availability.", (double)available, "state=\"available\"");
  r.gauge("luxir_collections", "Collections by availability.", (double)unavailable, "state=\"unavailable\"");
}

// One series per collector that ran, so a failing source is alertable.
void collectors(Renderer& r, std::span<const std::string_view> available,
                std::span<const std::string_view> unavailable) {
  constexpr std::string_view help = "Whether the collector could read its sources; unavailable data is omitted.";
  for (auto collector : available) r.gauge("luxir_stats_collector_success", help, 1, PrometheusText::label("collector", collector));
  for (auto collector : unavailable) r.gauge("luxir_stats_collector_success", help, 0, PrometheusText::label("collector", collector));
}

void systemStats(Renderer& r, const api::SystemStats& s) {
  if (s.process) {
    const auto& p = *s.process;
    constexpr std::string_view mem = "Process memory from procfs in bytes.";
    for (auto [name, value] : {std::pair{"process_resident_memory_bytes", p.resident_bytes},
        {"process_virtual_memory_bytes", p.virtual_bytes}, {"process_swap_memory_bytes", p.swap_bytes},
        {"process_resident_anonymous_bytes", p.resident_anonymous_bytes}, {"process_resident_file_bytes", p.resident_file_bytes},
        {"process_resident_shared_bytes", p.resident_shared_bytes}, {"process_resident_memory_peak_bytes", p.resident_peak_bytes}})
      r.gauge(name, mem, (double)value);
    r.gauge("process_threads", "Current process threads.", (double)p.threads);
    r.counter("process_cpu_seconds_total", "CPU time used by all process threads.", p.cpu_seconds);
    r.counter("process_context_switches_total", "Process context switches.", (double)p.voluntary_context_switches, "kind=\"voluntary\"");
    r.counter("process_context_switches_total", "Process context switches.", (double)p.involuntary_context_switches, "kind=\"involuntary\"");
    r.counter("process_page_faults_total", "Process page faults.", (double)p.minor_page_faults, "kind=\"minor\"");
    r.counter("process_page_faults_total", "Process page faults.", (double)p.major_page_faults, "kind=\"major\"");
    r.gauge("process_max_fds", "Soft file descriptor limit; -1 means unlimited.", (double)p.max_fds);
    r.gauge("process_open_fds", "Open file descriptors.", (double)p.open_fds);
    r.gauge("process_start_time_seconds", "Process start time since Unix epoch.", p.start_time_seconds);
  }
  if (s.process_io) {
    const auto& p = *s.process_io;
    constexpr std::string_view io = "Process I/O accounting from procfs.";
    for (auto [name, value] : {std::pair{"process_disk_read_bytes_total", p.disk_read_bytes},
        {"process_disk_written_bytes_total", p.disk_written_bytes}, {"process_io_read_bytes_total", p.io_read_bytes},
        {"process_io_written_bytes_total", p.io_written_bytes}, {"process_io_read_calls_total", p.io_read_calls},
        {"process_io_write_calls_total", p.io_write_calls}})
      r.counter(name, io, (double)value);
  }
  if (s.filesystem) {
    const auto& f = *s.filesystem;
    auto labels = PrometheusText::label("path", f.path);
    r.gauge("luxir_data_filesystem_size_bytes", "Data filesystem capacity.", (double)f.size_bytes, labels);
    r.gauge("luxir_data_filesystem_free_bytes", "Data filesystem free bytes including reserved blocks.", (double)f.free_bytes, labels);
    r.gauge("luxir_data_filesystem_avail_bytes", "Data filesystem bytes available to this process.", (double)f.avail_bytes, labels);
    r.gauge("luxir_data_filesystem_files", "Data filesystem inode capacity.", (double)f.files, labels);
    r.gauge("luxir_data_filesystem_files_free", "Data filesystem free inodes.", (double)f.files_free, labels);
    r.gauge("luxir_data_filesystem_readonly", "Data filesystem is mounted read only.", f.readonly, labels);
  }
  if (s.cgroup) {
    if (const auto& m = s.cgroup->memory) {
      r.gauge("luxir_cgroup_memory_current_bytes", "Cgroup memory including page cache and descendants.", (double)m->current_bytes);
      r.gauge("luxir_cgroup_memory_max_bytes", "Local cgroup memory limit; -1 means unlimited. Ancestors may impose stricter limits.", (double)m->max_bytes);
      r.gauge("luxir_cgroup_memory_high_bytes", "Local cgroup memory throttle threshold; -1 means unlimited.", (double)m->high_bytes);
      for (auto [event, value] : {std::pair{"low", m->low_events}, {"high", m->high_events}, {"max", m->max_events},
          {"oom", m->oom_events}, {"oom_kill", m->oom_kill_events}})
        r.counter("luxir_cgroup_memory_events_total", "Cgroup memory events.", (double)value, PrometheusText::label("event", event));
    }
    if (const auto& c = s.cgroup->cpu) {
      r.counter("luxir_cgroup_cpu_seconds_total", "Cgroup CPU time.", c->usage_seconds);
      r.counter("luxir_cgroup_cpu_throttled_seconds_total", "Cgroup CPU throttling time.", c->throttled_seconds);
      r.counter("luxir_cgroup_cpu_periods_total", "Cgroup CPU scheduling periods.", (double)c->periods);
      r.counter("luxir_cgroup_cpu_throttled_periods_total", "Throttled CPU periods.", (double)c->throttled_periods);
      r.gauge("luxir_cgroup_cpu_quota_cores", "Local CPU quota in cores; -1 means unlimited. Ancestors may impose stricter limits.", c->quota_cores);
    }
    if (const auto& t = s.cgroup->tasks) {
      r.gauge("luxir_cgroup_tasks", "Cgroup task count (including threads).", (double)t->current);
      r.gauge("luxir_cgroup_tasks_max", "Local cgroup task limit; -1 means unlimited.", (double)t->max);
    }
  }
  collectors(r, s.available, s.unavailable);
}

// Host-wide statistics under luxir_host_, named after their JSON fields; inside
// a container most describe the host, not the container.
void hostStats(Renderer& r, const api::HostStats& s) {
  if (s.cpu) {
    const auto& c = *s.cpu;
    for (const auto& cpu : c.cpus) {
      auto labels = PrometheusText::label("cpu", cpu.cpu);
      for (auto [mode, value] : {std::pair{"user", cpu.user}, {"nice", cpu.nice}, {"system", cpu.system},
          {"idle", cpu.idle}, {"iowait", cpu.iowait}, {"irq", cpu.irq}, {"softirq", cpu.softirq}, {"steal", cpu.steal}})
        r.counter("luxir_host_cpu_seconds_total", "Host CPU time by logical CPU and mode; user includes guest time.", value,
                  labels + "," + PrometheusText::label("mode", mode));
    }
    r.counter("luxir_host_context_switches_total", "Host context switches.", (double)c.context_switches);
    r.counter("luxir_host_forks_total", "Host tasks created.", (double)c.forks);
    r.gauge("luxir_host_procs_running", "Runnable tasks.", (double)c.procs_running);
    r.gauge("luxir_host_procs_blocked", "Tasks blocked on I/O.", (double)c.procs_blocked);
    r.gauge("luxir_host_boot_time_seconds", "Host boot time since Unix epoch.", c.boot_time_seconds);
    r.gauge("luxir_host_load1", "Host load average.", c.load1);
    r.gauge("luxir_host_load5", "Host load average.", c.load5);
    r.gauge("luxir_host_load15", "Host load average.", c.load15);
    r.gauge("luxir_host_filefd_allocated", "Host allocated file handles.", (double)c.filefd_allocated);
    r.gauge("luxir_host_filefd_maximum", "Host file handle limit.", (double)c.filefd_maximum);
  }
  if (s.memory) {
    const auto& m = *s.memory;
    for (auto [name, value] : {std::pair{"total_bytes", m.total_bytes}, {"free_bytes", m.free_bytes},
        {"available_bytes", m.available_bytes}, {"buffers_bytes", m.buffers_bytes}, {"cached_bytes", m.cached_bytes},
        {"swap_cached_bytes", m.swap_cached_bytes}, {"swap_total_bytes", m.swap_total_bytes},
        {"swap_free_bytes", m.swap_free_bytes}, {"dirty_bytes", m.dirty_bytes}, {"writeback_bytes", m.writeback_bytes},
        {"mapped_bytes", m.mapped_bytes}, {"shmem_bytes", m.shmem_bytes}, {"slab_bytes", m.slab_bytes},
        {"slab_reclaimable_bytes", m.slab_reclaimable_bytes}, {"slab_unreclaimable_bytes", m.slab_unreclaimable_bytes},
        {"page_tables_bytes", m.page_tables_bytes}, {"kernel_stack_bytes", m.kernel_stack_bytes},
        {"anon_pages_bytes", m.anon_pages_bytes}})
      r.gauge(std::string("luxir_host_memory_") + name, "Host memory from /proc/meminfo in bytes.", (double)value);
    for (auto [name, value] : {std::pair{"page_faults", m.page_faults}, {"major_page_faults", m.major_page_faults},
        {"swap_in_pages", m.swap_in_pages}, {"swap_out_pages", m.swap_out_pages}, {"oom_kills", m.oom_kills}})
      r.counter(std::string("luxir_host_memory_") + name + "_total", "Kernel VM events from /proc/vmstat.", (double)value);
  }
  for (const auto& n : s.network) {
    auto labels = PrometheusText::label("device", n.device);
    for (auto [name, value] : {std::pair{"receive_bytes", n.receive_bytes}, {"receive_packets", n.receive_packets},
        {"receive_errs", n.receive_errs}, {"receive_drop", n.receive_drop}, {"receive_fifo", n.receive_fifo},
        {"receive_frame", n.receive_frame}, {"receive_compressed", n.receive_compressed},
        {"receive_multicast", n.receive_multicast}, {"transmit_bytes", n.transmit_bytes},
        {"transmit_packets", n.transmit_packets}, {"transmit_errs", n.transmit_errs}, {"transmit_drop", n.transmit_drop},
        {"transmit_fifo", n.transmit_fifo}, {"transmit_colls", n.transmit_colls},
        {"transmit_carrier", n.transmit_carrier}, {"transmit_compressed", n.transmit_compressed}})
      r.counter(std::string("luxir_host_network_") + name + "_total", "Network namespace interface counter.", (double)value, labels);
  }
  if (s.tcp) {
    r.gauge("luxir_host_tcp_curr_estab", "Established TCP connections in the network namespace.", (double)s.tcp->curr_estab);
    for (auto [name, value] : {std::pair{"retrans_segs", s.tcp->retrans_segs}, {"in_errs", s.tcp->in_errs},
        {"out_rsts", s.tcp->out_rsts}, {"attempt_fails", s.tcp->attempt_fails}})
      r.counter(std::string("luxir_host_tcp_") + name + "_total", "TCP namespace event counter.", (double)value);
  }
  for (const auto& d : s.disks) {
    auto labels = PrometheusText::label("device", d.device);
    r.counter("luxir_host_disk_reads_completed_total", "Completed disk reads.", (double)d.reads_completed, labels);
    r.counter("luxir_host_disk_reads_merged_total", "Merged disk reads.", (double)d.reads_merged, labels);
    r.counter("luxir_host_disk_read_bytes_total", "Disk bytes read.", (double)d.read_bytes, labels);
    r.counter("luxir_host_disk_read_time_seconds_total", "Cumulative disk read time.", d.read_time_seconds, labels);
    r.counter("luxir_host_disk_writes_completed_total", "Completed disk writes.", (double)d.writes_completed, labels);
    r.counter("luxir_host_disk_writes_merged_total", "Merged disk writes.", (double)d.writes_merged, labels);
    r.counter("luxir_host_disk_written_bytes_total", "Disk bytes written.", (double)d.written_bytes, labels);
    r.counter("luxir_host_disk_write_time_seconds_total", "Cumulative disk write time.", d.write_time_seconds, labels);
    r.gauge("luxir_host_disk_io_now", "Disk requests in progress.", (double)d.io_now, labels);
    r.counter("luxir_host_disk_io_time_seconds_total", "Time disk had I/O in progress.", d.io_time_seconds, labels);
    r.counter("luxir_host_disk_io_time_weighted_seconds_total", "Weighted time spent doing I/O.", d.io_time_weighted_seconds, labels);
  }
  for (const auto& p : s.pressure) {
    constexpr std::string_view help = "Time stalled on a resource (PSI some/full).";
    auto labels = PrometheusText::label("resource", p.resource);
    r.counter("luxir_host_pressure_stall_seconds_total", help, p.some_seconds, labels + ",kind=\"some\"");
    if (p.full_seconds) r.counter("luxir_host_pressure_stall_seconds_total", help, *p.full_seconds, labels + ",kind=\"full\"");
  }
  collectors(r, s.available, s.unavailable);
}
} // namespace

PrometheusText::Family& PrometheusText::family(std::string_view name, std::string_view help, std::string_view type) {
  auto [it, inserted] = families.try_emplace(std::string(name), Family{std::string(help), std::string(type), {}});
  if (!inserted && it->second.type != type) throw std::logic_error("conflicting metric types");
  return it->second;
}
std::string PrometheusText::label(std::string_view key, std::string_view value) {
  std::string result(key);
  result += "=\"";
  for (char c : value) {
    if (c == '\\' || c == '"') result += '\\';
    if (c == '\n') result += "\\n";
    else result += c;
  }
  result += '"';
  return result;
}
void PrometheusText::sample(std::string_view name, std::string_view help, std::string_view type,
                            double value, std::string_view labels) {
  family(name, help, type).samples += line(name, value, labels);
}
void PrometheusText::histogram(std::string_view name, std::string_view help, std::span<const double> bounds,
                               const api::HistogramStats& histogram, std::string_view labels) {
  auto& f = family(name, help, "histogram");
  // counts is cumulative with +Inf last, and empty when nothing was observed.
  for (size_t i = 0; i <= bounds.size(); ++i) {
    uint64_t count = i < histogram.counts.size() ? histogram.counts[i] : 0;
    auto le = label("le", i == bounds.size() ? "+Inf" : number(bounds[i]));
    f.samples += line(std::string(name) + "_bucket", (double)count, join(labels, le));
  }
  f.samples += line(std::string(name) + "_sum", histogram.sum, labels);
  f.samples += line(std::string(name) + "_count", (double)histogram.count, labels);
}
std::string PrometheusText::str() const {
  std::string result;
  for (const auto& [name, family] : families) {
    result += "# HELP " + name + " " + family.help + "\n# TYPE " + name + " " + family.type + "\n" + family.samples;
  }
  return result;
}

std::string renderPrometheus(const api::StatsResponse& stats) {
  PrometheusText out;
  Renderer r(out);
  if (stats.service) service(r, *stats.service);
  if (stats.memory) memory(r, *stats.memory);
  if (stats.totals) collections(r, stats);
  if (stats.system) systemStats(r, *stats.system);
  if (stats.host) hostStats(r, *stats.host);
  if (stats.scrub) scrub(r, *stats.scrub);
  if (stats.bucket_sync) bucketSync(r, *stats.bucket_sync, "luxir_bucket_sync");
  if (stats.s3) s3Client(r, *stats.s3);
  if (stats.object_retirement_dropped) {
    r.counter("luxir_object_retirement_dropped_total", "Direct bucket file retirement hints dropped.",
              (double)*stats.object_retirement_dropped);
  }
  if (stats.object_retirement_pending) {
    r.gauge("luxir_object_retirement_pending", "Queued, held and in-flight direct bucket file retirements.",
            (double)*stats.object_retirement_pending);
  }
  if (stats.object_retirement_retrying) {
    r.gauge("luxir_object_retirement_retrying", "Direct bucket file retirements on retry lists.",
            (double)*stats.object_retirement_retrying);
  }
  if (stats.object_upload_tail_bytes) {
    r.gauge("luxir_object_upload_tail_bytes", "Retained direct writer upload buffer capacity.",
            (double)*stats.object_upload_tail_bytes);
  }
  if (stats.object_upload_peak_tail_bytes) {
    r.gauge("luxir_object_upload_peak_tail_bytes", "Peak retained direct writer upload buffer capacity.",
            (double)*stats.object_upload_peak_tail_bytes);
  }
  if (stats.object_upload_flight_bytes) {
    r.gauge("luxir_object_upload_flight_bytes", "Direct writer upload capacity charged through retries.",
            (double)*stats.object_upload_flight_bytes);
  }
  if (stats.object_upload_peak_flight_bytes) {
    r.gauge("luxir_object_upload_peak_flight_bytes", "Peak direct writer upload capacity charged through retries.",
            (double)*stats.object_upload_peak_flight_bytes);
  }
  if (stats.object_merge_stage) {
    const auto& s = *stats.object_merge_stage;
    r.gauge("luxir_object_merge_stage_limit_bytes", "Merge staging allowance.", (double)s.limit_bytes);
    r.gauge("luxir_object_merge_stage_reserved_bytes", "Merge staging bytes reserved.", (double)s.reserved_bytes);
    r.gauge("luxir_object_merge_stage_peak_reserved_bytes", "Peak merge staging bytes reserved.", (double)s.peak_reserved_bytes);
    r.counter("luxir_object_merge_stage_staged_total", "Merge input sets staged.", (double)s.staged);
    r.counter("luxir_object_merge_stage_fallback_limit_total", "Merge staging fallbacks over the allowance.", (double)s.fallback_limit);
    r.counter("luxir_object_merge_stage_fallback_busy_total", "Forced merges falling back while staging is busy.", (double)s.fallback_busy);
    r.counter("luxir_object_merge_stage_fallback_space_total", "Merge staging fallbacks for disk space.", (double)s.fallback_space);
    r.counter("luxir_object_merge_stage_fallback_ram_total", "Merge staging fallbacks for copy RAM.", (double)s.fallback_ram);
    r.counter("luxir_object_merge_stage_failures_total", "Failures before staged inputs reach the merge.", (double)s.failures);
    r.counter("luxir_object_merge_stage_ranges_total", "Merge staging range requests.", (double)s.ranges);
    r.counter("luxir_object_merge_stage_read_bytes_total", "Bytes read for merge staging.", (double)s.read_bytes);
    r.counter("luxir_object_merge_stage_files_total", "Files installed for merge staging.", (double)s.files);
    r.counter("luxir_object_merge_stage_mismatches_total", "Merge staging verification mismatches.", (double)s.mismatches);
    r.counter("luxir_object_merge_stage_busy_deferrals_total", "Automatic merges deferred while staging is busy.", (double)s.busy_deferrals);
    r.counter("luxir_object_merge_stage_cleanup_errors_total", "Failed merge staging directory removals.", (double)s.cleanup_errors);
  }
  if (const auto& cleanup = stats.bucket_cleanup) {
    r.counter("luxir_bucket_cleanup_keys_removed_total", "Bucket keys removed by cleanup.", (double)cleanup->keys_removed);
    r.counter("luxir_bucket_cleanup_bytes_removed_total", "Bucket bytes removed by cleanup.", (double)cleanup->bytes_removed);
  }
  if (stats.unclean_exit) uncleanExit(r, *stats.unclean_exit);
  r.counter("luxir_multiterm_expansion_refills_total", "Process-wide multi-term expansion refills.", (double)stats.multiterm_expansion_refills);
  r.counter("luxir_uncorrected_words_total", "Process-wide times that the corrections or completions of a typed word were given up at a multi-term limit.", (double)stats.uncorrected_words);
  r.gauge("luxir_stats_duration_seconds", "Time gathering this response, excluding serialization and transmission.", stats.duration_seconds);
  return out.str();
}
} // namespace luxir
