// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/ReadAdvice.h"
#include "luxir/server/ReplicationSource.h"
#include "luxir/server/CommitWaits.h"
#include "luxir/server/DocRequests.h"
#include <boost/asio/bind_cancellation_slot.hpp>
#include "luxir/server/ReplicationFollower.h"
#include "HttpServer.h"
#include "UpdateSubmission.h"
#include "luxir/BuildInfo.h"
#include "luxir/KernelInfo.h"
#include "Prometheus.h"

#include <cassert>
#include <array>
#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <memory_resource>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <atomic>
#include <thread>
#include <utility>
#include <vector>
#include <sys/resource.h>

#include <oneapi/tbb/info.h>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/none.hpp>
#include <boost/asio/post.hpp>
#include <boost/asio/dispatch.hpp>
#include <boost/asio/bind_allocator.hpp>
#include <boost/asio/executor_work_guard.hpp>
#include <boost/asio/steady_timer.hpp>

// prettify_json is a pure text transform (no api-type serialization), so this TU needs
// glaze but not the Luxir JSON dialect. prettify.hpp is not self-contained: read_iterators
// comes from core/read.hpp.
#include <glaze/core/read.hpp>
#include <glaze/json/prettify.hpp>

#include "luxir/server/HttpRouteRegistry.h"
#include "luxir/util/log.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/SearchEngine.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/store/OperationReadScope.h"
#include "JsonRequest.h"
#include "luxir/api/settings_merge.h"
#include "luxir/api/build.h"
#include "luxir/api/RequestFlags.h"
#include "luxir/api/sort_clause.h"
#include "JsonResponse.h"
#include "NdjsonFramer.h"
#include "ProtoUpdateMessage.h"
#include "luxir/source/SourceJson.h"
#include "NdjsonControl.h"
#include "Stats.h"
#include "luxir/util/thread.h"
#include "luxir/util/Signal.h"
#include "luxir/store/Manifest.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/ErrorLog.h"
#include "luxir/util/ReservedHandler.h"
#include "luxir/server/Tls.h"
#include "luxir/util/Fips.h"

namespace luxir {

namespace beast = boost::beast;
namespace http = beast::http;
namespace net = boost::asio;
using tcp = net::ip::tcp;

// Every connection handler has its own recovery boundary (HttpSession::guarded);
// this is the last resort for an io_context's other work, so one escaped
// exception cannot end the thread that serves a shard or accepts connections.
static void runHttpContext(net::io_context& context, std::string_view operation) noexcept {
  for (;;) {
    try {
      context.run();
      return;
    } catch (...) {
      logCurrentException({operation, {}, {}, {}});
    }
  }
}

class HttpSession;

class HttpIoShard {
public:
  // Reserved for the runner's exit notification to the accept thread.
  ReservedHandlerAllocator<> exitAllocator;
  net::io_context ioc{1};
  net::steady_timer idleTimer{ioc};
  // Shard 0 is the warm floor after its first assignment. The accept thread
  // creates this guard before spawning that thread; shutdown alone resets it.
  std::optional<net::executor_work_guard<net::io_context::executor_type>> floorGuard;
  std::thread thread;
  std::atomic<std::uint64_t> activityEpoch{0};
  // Live connections assigned here. Incremented by the accept thread at
  // assignment, decremented by session teardown (any thread); drives
  // least-connections assignment in doAccept.
  std::atomic<int64_t> liveConnections{0};
};

using HttpSearchReqProto = luxir::api::SearchRequest;
using HttpUpdateReqProto = luxir::api::UpdateRequest;

// Pins one shard on behalf of off-io-thread work (engine, arena and control tasks).
// The guard keeps run() from returning until the work completes; the shared_ptr
// keeps the context alive so its non-owning executor can be destroyed on any
// thread after shutdown has joined the runner. `shard` is declared first so it
// outlives guard teardown. Off-io holders must use HttpSession::makeShardPin().
struct ShardPin {
  std::shared_ptr<HttpIoShard> shard;
  net::executor_work_guard<net::io_context::executor_type> guard;
  explicit ShardPin(std::shared_ptr<HttpIoShard> shard)
    : shard(std::move(shard)), guard(this->shard->ioc.get_executor()) {}
};

// The error code of an update refused by the node's UpdateAdmission.
static constexpr const char* kTooManyUpdates = "too_many_updates";

// The HTTP status for a classified failure: the error's kind decides, except
// for conditions with an HTTP idiom of their own.
static http::status httpStatusFor(const ErrorInfo& info) {
  if (info.code == "commit_incarnation_mismatch" || info.code == kSchemaGenerationConflict || info.code == kSettingsDiffer) {
    return http::status::conflict;
  }
  // A storage plugin's refusal of an update for the collection's writer
  // (an update gate, or a writer precondition): another node, or another
  // generation of this node's writer, writes the collection now.
  if (info.code == kNotWriter || info.code == kEpochStale) return http::status::conflict;
  if (info.code == "method_not_allowed") return http::status::method_not_allowed;
  if (info.code == "request_too_large") return http::status::payload_too_large;
  if (info.code == "request_timeout") return http::status::request_timeout;
  if (info.code == "snapshot_expired") return http::status::gone;
  switch (info.kind) {
    case ErrorKind::INVALID_REQUEST: return http::status::bad_request;
    case ErrorKind::NOT_FOUND: return http::status::not_found;
    case ErrorKind::ALREADY_EXISTS: return http::status::conflict;
    case ErrorKind::FAILED_PRECONDITION: return http::status::forbidden;
    case ErrorKind::RESOURCE_EXHAUSTED: return http::status::too_many_requests;
    case ErrorKind::UNAVAILABLE: return http::status::service_unavailable;
    case ErrorKind::INTERNAL:
    case ErrorKind::UNKNOWN: break;
  }
  return http::status::internal_server_error;
}

struct HttpSearchRequestState {
  std::pmr::monotonic_buffer_resource resource;
  HttpSearchReqProto proto;  // JSON readers copy search strings into resource
};

// Response shape for /_search.  Selected by the request-level proto field
// SearchRequest.response_format, or the ?format= URL param as an alias (for
// URL-capable clients; the param cannot express an explicit envelope, so
// either source selecting DOCS wins).  The engine produces identical DocList
// batches either way - only the NDJSON line framing differs - and gRPC
// (framed messages) rejects DOCS outright.
enum class HttpSearchFormat {
  ENVELOPE,  // default: one NDJSON envelope line per batch ({"docs":[...],...})
  DOCS,      // bare document lines, optional _header_ meta records
};

struct HttpUpdateState {
  ~HttpUpdateState() { Signal::emit("httpUpdateBodyDestroyed"); }
  std::pmr::monotonic_buffer_resource resource;
  std::string body;  // raw JSON until it is decoded on the index arena
  HttpUpdateReqProto proto;  // JSON readers copy update strings into resource
  // Where each doc of proto.docs starts and ends in `body`, which is then kept
  // until the update completes. Set only for a collection that stores its source.
  std::vector<std::string_view> rawDocs;
  // Taken on the shard before decoding; handed to the update message.
  UpdateAdmission::Ticket admission;
};

struct HttpStreamWriterTarget {
  std::shared_ptr<Collection> collection;
  std::shared_ptr<IndexWriter> indexWriter;
  // The writer preconditions the stream's groups set for this collection: the
  // ?commit=true commit at EOF is checked against each of them again.
  std::vector<std::string> preconditions;

  void notePrecondition(std::string_view precondition) {
    if (precondition.empty() || std::ranges::find(preconditions, precondition) != preconditions.end()) return;
    preconditions.emplace_back(precondition);
  }
};

struct HttpStreamControlRequest {
  ~HttpStreamControlRequest() { Signal::emit("httpControlBodyDestroyed"); }
  std::pmr::monotonic_buffer_resource resource;
  HttpUpdateReqProto proto;  // JSON readers copy update strings into resource
  std::size_t sourceBytes = 0;
  // An inline _update_ with docs for a collection that stores its source keeps
  // the record and where each doc lies in it, so the docs are kept as submitted.
  std::string rawRecord;
  std::vector<std::string_view> rawDocs;
};

enum class HttpStreamControlKind {
  Open,
  Close,
  Noop,  // recognized meta record with no ingest effect (e.g. _header_)
};

struct HttpStreamControl {
  HttpStreamControlKind kind = HttpStreamControlKind::Close;
  std::shared_ptr<HttpStreamControlRequest> request;
};

struct HttpStreamAccumError {
  std::string id;
  ErrorInfo error;
  std::int32_t index = 0;
};

struct HttpStreamBatchState {
  ~HttpStreamBatchState() { Signal::emit("httpBatchBodyDestroyed"); }
  // The request envelope (collection, request id, commit, field map); it lives
  // until the batch completes.
  std::pmr::monotonic_buffer_resource resource;
  HttpUpdateReqProto proto;  // non-owning; backed by `resource`, docs by `staging`
  // Raw document records (views into the stream's NDJSON chunks, which
  // `chunks` keeps alive until decodeDocs() has turned them into proto.docs on
  // the index arena; the I/O thread only frames them) and the decoded docs.
  // Dropped once the batch is indexed, so a batch waiting for the ones before
  // it to complete holds only its envelope.
  struct Staging {
    std::pmr::monotonic_buffer_resource resource;
    luxir::api::build::SpanBuilder<std::string_view> records{resource};
    std::vector<std::shared_ptr<NdjsonChunk>> chunks;
  };
  std::unique_ptr<Staging> staging = std::make_unique<Staging>();
  std::shared_ptr<HttpStreamControlRequest> requestOwner;
  std::string collectionName;
  std::size_t sourceBytes = 0;
  std::size_t docCount = 0;
  std::size_t deleteCount = 0;
  std::size_t firstDocIndex = 0;
  // The engine receives a raw UpdateMessage pointer.  The in-flight map owns
  // this batch, and the batch owns the message until the shard folds its
  // completion.
  std::shared_ptr<ProtoUpdateMessage> message;

  explicit HttpStreamBatchState(std::size_t reserveDocs) {
    staging->records.reserve(reserveDocs);
  }

  std::size_t recordCount() const { return staging->records.size(); }

  void addRecord(std::string_view record, const std::shared_ptr<NdjsonChunk>& chunk) {
    staging->records.push_back(record);
    auto& chunks = staging->chunks;
    if (chunks.empty() || chunks.back() != chunk) chunks.push_back(chunk);
  }

  // Decodes the raw records into proto.docs.  Called from the update message's
  // handle() on an indexing worker, so a single connection's JSON decoding
  // scales with the index arena instead of its I/O thread.  The I/O thread no
  // longer touches the batch once it is submitted.  Decoded strings are copied
  // into the staging arena, so the raw bytes go as soon as decoding succeeds.
  // A malformed record fails the whole batch before any of it is indexed.
  //
  // With keepRaw (the collection stores its source) the raw records and the chunks
  // they point into stay until releaseStaging(), and are returned so the update
  // can keep each document as submitted.
  std::span<const std::string_view> decodeDocs(bool keepRaw) {
    auto raw = staging->records.finish();
    if (raw.empty()) return {};
    luxir::api::build::SpanBuilder<luxir::api::Map> docs(staging->resource);
    docs.reserve(raw.size());
    std::string err;
    for (std::size_t i = 0; i < raw.size(); i++) {
      luxir::api::Map& map = docs.emplace_back();
      if (!luxir::api::read_json(map, raw[i], staging->resource, &err)) {
        throw RequestError("malformed NDJSON record (stream document " + std::to_string(firstDocIndex + i) +
                               "): " + (err.empty() ? std::string("invalid JSON") : err),
                           "invalid_json");
      }
    }
    proto.docs = docs.finish();
    if (keepRaw) return raw;
    staging->chunks.clear();
    return {};
  }

  // Called once the docs are indexed; nothing reads them (or the raw records) after that.
  void releaseStaging() {
    proto.docs = {};
    staging.reset();
  }
};

struct HttpStreamBatchResult {
  std::vector<std::string> ids;
  std::vector<HttpStreamAccumError> errors;
  // The batch's request-level failure (status ERROR), or the completion's own
  // failure when `failed`.
  std::optional<ErrorInfo> error;
  luxir::api::UpdateResponse_::Status status = luxir::api::UpdateResponse_::Status::OK;
  std::uint64_t updateVersion = 0;
  std::uint64_t writerEpoch = 0;
  std::optional<CommitId> commit;
  CommitWaits::PublicationResult publication;
  std::size_t docCount = 0;
  std::size_t deleteCount = 0;
  std::size_t firstDocIndex = 0;
  bool failed = false;
};

struct CollectionCommit {
  std::string commit;
  CommitWaits::PublicationResult publication;
  std::optional<ErrorInfo> error;
};

struct HttpStreamInterval {
  std::map<std::string, CollectionCommit> commits;
  std::vector<std::string> ids;
  std::vector<HttpStreamAccumError> errors;
  std::uint64_t lastUpdateVersion = 0;
  std::uint64_t lastWriterEpoch = 0;
  std::optional<CommitId> commit;
  CommitWaits::PublicationResult publication;
  std::size_t firstDocIndex = 0;
  std::size_t docCount = 0;
  std::size_t docsIndexed = 0;
  std::size_t totalErrors = 0;
  bool submitted = false;
  bool anySuccess = false;
};

struct HttpStreamGroup {
  std::shared_ptr<HttpStreamControlRequest> request;
  std::string collectionName;
  std::string requestId;
  std::optional<std::string> closeRequestId;
  bool open = false;
  bool submitted = false;  // a batch of the group was handed to submission

  bool allOrNone() const { return request && request->proto.all_or_none; }
  bool returnIds() const { return request && request->proto.return_ids; }
  bool dropUnmapped() const { return request && request->proto.drop_unmapped; }
  // View into the opening _update_'s arena; batches keep it alive via requestOwner.
  luxir::api::map_view<std::string_view, std::string_view> fieldMap() const {
    return request ? request->proto.field_map
                   : luxir::api::map_view<std::string_view, std::string_view>{};
  }
};

// /update URL parameters shared by the buffered JSON and streaming NDJSON paths.
struct UpdateUrlParams {
  // Field-map pair; a body/group that sets either knob owns the pair for its docs.
  std::vector<std::pair<std::string, std::string>> fieldMap;
  bool dropUnmapped = false;
  // ?commit=true: the request is published before it completes.  A JSON body
  // commits immediately (its other commit options survive); an NDJSON stream
  // commits every writer it touched at EOF.
  bool commit = false;
  std::string waitForReplicas;
  std::optional<uint64_t> waitForReplicasTimeoutMs;
  std::optional<bool> waitForBucket;
  std::optional<uint64_t> waitForBucketTimeoutMs;
  // ?source_includes / ?source_excludes: the source paths kept for docs whose
  // body or request sets neither.
  std::vector<std::string> sourceIncludes;
  std::vector<std::string> sourceExcludes;
};

struct HttpStreamUpdateState {
  // Most body bytes one read hands the framer.  Debug builds read less so
  // records routinely span reads.
#ifdef NDEBUG
  static constexpr std::size_t kStreamReadBytes = 1024 * 1024;
#else
  static constexpr std::size_t kStreamReadBytes = 64 * 1024;
#endif
  static constexpr std::size_t kMaxRetainedErrors = 100;
  static constexpr std::size_t kMaxRetainedIds = 100;

  // Auto-cut a batch when it reaches either bound (from IngestConfig).
  std::size_t batchTargetBytes;
  std::size_t batchMaxDocs;
  std::size_t maxRequestBody;

  NdjsonFramer framer;
  std::size_t readSpace = 0;  // body bytes the read in flight may write into the framer
  std::string defaultCollectionName;
  HttpStreamGroup group;
  std::map<std::string, HttpStreamWriterTarget> writerCache;
  std::string tenant; // the stream's, fixed when it starts
  std::unique_ptr<HttpStreamBatchState> batch;
  bool batchReady = false;
  // Submitted batches by ordinal until they complete; `indexing` marks the
  // ones still holding an admission slot.
  struct InFlightBatch {
    std::shared_ptr<HttpStreamBatchState> batch;
    bool indexing = true;
  };
  std::map<std::uint64_t, InFlightBatch> inFlightBatches;
  std::map<std::uint64_t, HttpStreamBatchResult> completedBatchResults;
  std::optional<HttpStreamControl> pendingControl;
  std::optional<ErrorInfo> inputFailurePending;
  std::shared_ptr<ShardPin> shardPin;
  HttpStreamInterval interval;
  std::size_t docsSeen = 0;
  std::size_t docsIndexedSoFar = 0;
  // Batches are admitted while fewer than maxIndexing are decoding or being
  // indexed, which bounds staging memory and inverter concurrency.  Results
  // are folded in stream order, so if a batch held its slot until then, one
  // slow batch would hold every slot behind it and idle the workers.  An
  // indexed batch frees its slot and keeps only its envelope and result, and
  // the stream runs at most kCompletionLag windows ahead of its oldest
  // unfolded batch.
  static constexpr std::size_t kCompletionLag = 16;
  std::size_t inFlight = 0;   // submitted, not yet completed
  std::size_t indexing = 0;   // submitted, not yet indexed
  std::size_t maxIndexing;
  std::size_t maxInFlight;
  // A batch failed while indexing; its completion ends the stream.
  bool admissionHalted = false;
  // A ready batch waits for room in the node's UpdateAdmission; a resume
  // parked there drains the stream again.  Reading stops meanwhile.
  bool nodeAdmissionWaiting = false;
  std::uint64_t nextSubmitOrdinal = 0;
  std::uint64_t nextFoldOrdinal = 0;
  // url.commit is cleared once the EOF commit is submitted.
  UpdateUrlParams url;
  bool emitAfterBatch = false;
  bool resetGroupAfterBatch = false;
  bool emittedLine = false;
  bool bodyDone = false;
  bool tailFinished = false;
  bool readInFlight = false;
  bool barrierPending = false;
  bool eofPending = false;
  bool urlCommitInFlight = false;
  size_t urlCommitsPending = 0;
  bool failed = false;
  // Whether any batch applied documents or deletes, and the first failure's
  // kind: a stream that applied nothing failed.
  bool anyApplied = false;
  std::optional<ErrorKind> firstFailureKind;

  HttpStreamUpdateState(std::size_t batchTargetBytes, std::size_t batchMaxDocs,
                        std::size_t maxRecordBytes, std::size_t maxRequestBody,
                        std::size_t maxIndexing)
    : batchTargetBytes(batchTargetBytes),
      batchMaxDocs(batchMaxDocs),
      maxRequestBody(maxRequestBody),
      framer(maxRecordBytes, batchTargetBytes),
      batch(std::make_unique<HttpStreamBatchState>(batchMaxDocs)),
      maxIndexing(maxIndexing),
      maxInFlight(maxIndexing > SIZE_MAX / kCompletionLag ? SIZE_MAX
                                                           : maxIndexing * kCompletionLag) {
    assert(maxIndexing > 0);
  }

  bool canAdmit() const {
    return indexing < maxIndexing && nextSubmitOrdinal - nextFoldOrdinal < maxInFlight &&
           !barrierPending && !admissionHalted;
  }
};

// The docs format is pure document lines: every op must produce a DocList,
// with nothing that would need an envelope to carry.  Multi-op requests are
// fine - their runs are attributed by op-named _header_ markers.  Returns
// an error message, or nullptr when the request qualifies.
static const char* validateDocsFormat(api::SearchOps ops, bool sourceOnly) {
  if (ops.size() == 0) {
    return "format=docs requires at least one op";
  }
  std::vector<std::string_view> seen;
  for (const auto& [name, opView] : ops) {
    // The raw ops view preserves duplicate names (last wins at execution);
    // docs framing attributes runs BY name, so duplicates would make the
    // marker/multi-op decisions diverge from what actually executes.
    if (std::find(seen.begin(), seen.end(), name) != seen.end()) {
      return "format=docs does not support duplicate op names";
    }
    seen.push_back(name);
    const luxir::api::SearchOp& op = *opView;
    if (const auto* td = std::get_if<luxir::api::TopDocs>(&op.kind)) {
      if (!td->ops.empty()) return "format=docs does not support nested ops";
      if (sourceOnly && std::ranges::none_of(td->fields, Postings::isSourceField)) {
        return "source=true requires fields [\"_source_\"]";
      }
      auto docFormat = td->document_format.value_or(api::DocFormat::DEFAULT);
      if (docFormat == luxir::api::DocFormat::COLUMNS) {
        return "format=docs emits row documents; document_format COLUMNS conflicts";
      }
      if (docFormat == luxir::api::DocFormat::ADAPTIVE) {
        return "format=docs emits row documents; document_format ADAPTIVE conflicts";
      }
    } else if (const auto* f = std::get_if<luxir::api::Fusion>(&op.kind)) {
      if (sourceOnly) return "source=true is not supported for fusion ops";
      if (!f->ops.empty()) return "format=docs does not support nested ops";
      for (const auto& [srcName, src] : f->sources) {
        if (!src.ops.empty()) return "format=docs does not support nested ops";
      }
      auto docFormat = f->document_format.value_or(api::DocFormat::DEFAULT);
      if (docFormat == luxir::api::DocFormat::COLUMNS) {
        return "format=docs emits row documents; document_format COLUMNS conflicts";
      }
      if (docFormat == luxir::api::DocFormat::ADAPTIVE) {
        return "format=docs emits row documents; document_format ADAPTIVE conflicts";
      }
    } else {
      return "format=docs requires top_docs or fusion ops";
    }
  }
  return nullptr;
}


// One SearchRequest per HTTP query.  Engine workers call reply() from a task
// arena thread; it renders one NDJSON line and hands it to the session shard.
// Holds a shared_ptr to the session so the connection outlives in-flight work,
// and a ShardPin so shutdown drains this request and its shard survives the
// request's teardown here on the task-arena thread.
class HttpSearchRequest : public SearchRequest {
public:
  // Reserved at admission for the failure handoff to the shard.
  ReservedHandlerAllocator<> failureAllocator;
  std::atomic<bool> failurePosted{false};
  std::unique_ptr<HttpSearchRequestState> requestState;
  std::shared_ptr<HttpSession> session;
  std::shared_ptr<ShardPin> shardPin;
  HttpSearchFormat format = HttpSearchFormat::ENVELOPE;
  // DOCS-format framing state.  Document bodies render unlocked (pure per
  // batch); for multi-op requests - one emitter per op, concurrent replies -
  // replyDocs serializes just the framing decisions and queue posts under a
  // short req.mutex section so runs hit the wire whole.  Single-op requests
  // touch this from one producer at a time (sequenced by the completion
  // protocol) and take no lock.  reply() is never called with req.mutex held
  // (getTarget takes and releases it during batch assembly; maybeSendFinal
  // sends outside its critical section), so the lock cannot recurse.
  DocLinesState docsState;
  JsonResponseOptions jsonOptions;
  // True once output has been handed to the session (enqueued, not necessarily
  // flushed) - the boundary past which an error must abort the chunked stream
  // rather than answer with a plain HTTP error response.  Lists that stream at
  // once set it from their own threads.
  std::atomic<bool> outputCommitted{false};

  HttpSearchRequest(SearchEngine& engine, std::unique_ptr<HttpSearchRequestState> requestState,
                    std::shared_ptr<HttpSession> s, google::protobuf::Arena& arena,
                    std::chrono::steady_clock::time_point startTime)
    : SearchRequest(engine, requestState->proto, arena, startTime),
      requestState(std::move(requestState)),
      session(std::move(s)),
      jsonOptions{.int64Str = (proto.flags & proto.flags_set & RequestFlags::INT64_STR) != 0} {
    docFormatDefault = luxir::api::DocFormat::ROWS;
  }

  void onSettingsResolved() override {
    if (format != HttpSearchFormat::DOCS) return;
    if (const char* error = validateDocsFormat(ops(), docsState.sourceOnly)) throw RequestError(error);
    docsState.multiOp = ops().size() > 1;
  }

  // All defined after HttpSession.
  ReplyStatus reply(SearchResponse& response) override;
  ReplyStatus replyDocs(SearchResponse& response);
  // Only inside a catch block.  A response could not be rendered or queued:
  // the shard fails the request (answering if nothing started, else closing).
  // That is the end for the client; later replies are dropped.
  void postFailure() noexcept;
  // Even the error response could not be built.
  void failDelivery() noexcept override;
  void resumeWhenDrained(std::function<void()> resume) override;
  // done() is inherited: releaseArena(&arena) frees this request (and its
  // ShardPin). reply() calls it eagerly once the final line is enqueued - the line
  // owns its bytes, so cleanup does not wait for the write to complete.
};

// Per-connection state. All socket access and mutable session state live on the
// connection's single-threaded shard; cross-thread producers enter through the
// executor-facing helpers below.
class HttpSession : public std::enable_shared_from_this<HttpSession> {
public:
  // Every handler tied to a connection has its own recovery boundary: an
  // exception fails the request instead of escaping into the shard's
  // io_context.
  template<class F>
  auto guarded(F fn) {
    return [self = shared_from_this(), fn = std::move(fn)](auto&&... args) mutable noexcept {
      try { fn(std::forward<decltype(args)>(args)...); }
      catch (...) { self->failRequest(); }
    };
  }

  template<class F>
  auto handler(F fn) {
    return guarded([self = shared_from_this(), fn](auto&&... args) {
      (self.get()->*fn)(std::forward<decltype(args)>(args)...);
    });
  }

  // Posts onto the shard with storage reserved earlier, for a completion that
  // must arrive even when the heap is exhausted.
  template<class F>
  void postCompletion(const ReservedHandlerAllocator<>& allocator, F fn) {
    net::post(stream_.get_executor(), net::bind_allocator(allocator, guarded(std::move(fn))));
  }

  template<class F>
  void post(F fn) {
    net::post(stream_.get_executor(), guarded(std::move(fn)));
  }

  // Runs `fn` off the shard on `executor` (an arena or the control executor).
  // Off the shard nobody receives an exception: a failure travels back on a
  // reserved handler, with a shard pin, and fails the request there.
  template<class Executor, class F>
  void enqueue(Executor& executor, F fn) {
    // task_arena::enqueue runs a const functor; `mutable` keeps one that
    // changes its own captures callable.
    struct Task {
      std::shared_ptr<HttpSession> self;
      ReservedHandlerAllocator<> allocator;
      std::shared_ptr<ShardPin> pin;
      mutable F fn;
      void operator()() const noexcept {
        try { fn(); }
        catch (...) {
          auto failure = std::current_exception();
          try {
            self->postCompletion(allocator, [self = self, pin = pin, failure] { std::rethrow_exception(failure); });
          } catch (...) { logCurrentException({"http.enqueue", {}, {}, {}}); }
        }
      }
    };
    executor.enqueue(Task{shared_from_this(), ReservedHandlerAllocator<>(), makeShardPin(), std::move(fn)});
  }

  // Shard only, inside a catch block.  Before any output, answers with the
  // classified failure and refuses connection reuse; once output started,
  // closing is the only honest error signal.
  void failRequest() noexcept {
    try {
      auto info = currentExceptionInfo(ErrorKind::INTERNAL);
      if (!errorLogged_) { logError(info, errorContext()); errorLogged_ = true; }
      bool started = outputStarted_ || headerSent_ || writeOutstanding_;
      abandonOutput();
      keepAlive_ = false;
      terminalStreamingFailure_ = true;
      if (!started) { respondError(info); return; }
    } catch (...) { logCurrentException({"http.failure", {}, {}, {}}); }
    try { doTerminalStreamingClose(); } catch (...) {}
  }

  std::stop_source waitCancellation;
  net::cancellation_signal waitDisconnect_;
  uint64_t waitDisconnectEpoch_ = 0;

  HttpSession(std::shared_ptr<HttpIoShard> shard, tcp::socket&& sock, LuxirNode& node,
              std::shared_ptr<HttpSessionRegistry> registry, int64_t streamBufferBytes, const HttpLimits& limits,
              ListenerRole role = ListenerRole::ALL, std::shared_ptr<net::ssl::context> tls = {})
    : shard_(std::move(shard)), tls_(std::move(tls)), stream_(std::move(sock), tls_.get()), role_(role),
      node_(node), metrics(node.metrics), registry_(std::move(registry)),
      limits_(limits), clientTimer_(stream_.get_executor()),
      highWater_(streamBufferBytes), lowWater_(streamBufferBytes / 2) {
      metrics->httpConnections.fetch_add(1, std::memory_order_relaxed);
    }

  ~HttpSession() {
    releaseBufferedBody();
    metrics->httpConnections.fetch_sub(1, std::memory_order_relaxed);
    if (deregister_) deregister_();
    // Publish activity before publishing the transition to zero. The idle
    // timer's acquire load of liveConnections then observes this epoch bump.
    shard_->activityEpoch.fetch_add(1, std::memory_order_release);
    shard_->liveConnections.fetch_sub(1, std::memory_order_release);
  }

  // Records the request's first error; any thread may report it.
  void metricError(ErrorKind kind = ErrorKind::UNKNOWN) {
    int none = -1;
    metricErrorKind.compare_exchange_strong(none, (int)kind, std::memory_order_relaxed);
  }
  void metricPause() {
    metrics->add(MetricTransportCounter::STREAM_PAUSES, MetricTransport::HTTP);
    LOG_LIMITED(LOG_INFO, "HTTP response stream paused: a client reads slower than its results are produced "
                "(buffer full at server.stream-buffer-bytes)");
  }

  void run();  // defined after HttpSessionRegistry (touches the registry)

  // Posts a socket close onto this session's shard, unblocking any outstanding
  // read/write so the connection drains during shutdown.
  void closeFromServer() {
    post([self = shared_from_this()] {
      beast::error_code ec;
      self->replicationStopped_ = true;
      self->aborted_.store(true, std::memory_order_relaxed);
      self->waitCancellation.request_stop();
      self->cancelReplicationWatch();
      self->stopClientWait();
      self->stream_.socket().shutdown(tcp::socket::shutdown_both, ec);
      self->stream_.socket().close(ec);
    });
  }

  // JSON renderers return bare compact JSON; this is the one place that
  // owns whitespace and framing. Pretty records are separated by a blank
  // line, so every pretty record but the last carries the separator.
  std::string finishJson(std::string compact, bool last = true) const {
    if (pretty_) {
      std::string out;
      glz::prettify_json<PrettyOpts{}>(compact, out);
      compact = std::move(out);
    }
    compact += '\n';
    if (pretty_ && !last) compact += '\n';
    return compact;
  }

  int64_t enqueueJson(std::string compact, bool last) {
    return enqueueLine(finishJson(std::move(compact), last), last);
  }

  // Callable from any thread. Queues a framed record (an owned string)
  // on the shard. No completion callback: reply() already freed the arena the
  // line was rendered from, so the write depends on nothing but the string.
  // Returns the connection's buffered bytes including this line - the producer's
  // flow-control signal (compare against highWater()).  Accounted here, before
  // the dispatch, so the count never lags the producer.
  int64_t enqueueLine(std::string line, bool last) {
    int64_t bytes = (int64_t)line.size();
    metrics->add(MetricTransportCounter::SENT_BYTES, MetricTransport::HTTP, bytes);
    int64_t queued = queuedBytes_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    uint64_t ticket = lineTickets_.fetch_add(1, std::memory_order_relaxed);
    try {
      // The handler swallows every failure of its own (marking the connection
      // failed), so an exception reaching the catch below can only mean the
      // handler never ran - which keeps the rollback there exact.  Without
      // this, dispatch running the handler INLINE (caller already on the
      // shard) could propagate a post-queue failure into that catch and
      // double-subtract bytes a completion path subtracts again.
      net::dispatch(stream_.get_executor(),
          [self = shared_from_this(), ticket, line = std::move(line), last]() mutable {
            int64_t bytes = (int64_t)line.size();  // before the move below
            if (!self->errored_ && self->ticketLost_.load(std::memory_order_relaxed)) {
              self->failWrites(net::error::make_error_code(net::error::no_memory));
            }
            if (self->errored_) {  // connection already failed; drop the line
              self->queuedBytes_.fetch_sub(bytes, std::memory_order_relaxed);
              return;
            }
            try {
              if (ticket != self->nextLineTicket_) {  // a predecessor is still posted
                self->earlyLines_.emplace(ticket, Pending{std::move(line), last});
                return;
              }
              self->pendingQ_.push_back(Pending{std::move(line), last});
            } catch (...) {
              // Allocation failed; the line was never queued.
              self->queuedBytes_.fetch_sub(bytes, std::memory_order_relaxed);
              self->failWrites(net::error::make_error_code(net::error::no_memory));
              return;
            }
            self->nextLineTicket_++;
            if (!self->releaseEarlyLines()) return;
            try {
              self->driveWrites();
            } catch (...) {
              self->failWrites(net::error::make_error_code(net::error::no_memory));
            }
          });
    } catch (...) {
      // The handler was never queued: roll the accounting back or the phantom
      // bytes would wedge flow control at the high-water mark forever.
      queuedBytes_.fetch_sub(bytes, std::memory_order_relaxed);
      ticketLost_.store(true, std::memory_order_relaxed);
      throw;
    }
    return queued;
  }

  // Callable from any thread.  Parks a paused producer's resume callback; it
  // is fired once buffered bytes drop below the low-water mark, or
  // immediately if the connection has failed (the resumed producer's next
  // reply() then observes CANCEL). Registration runs on the shard, serialized
  // with write completions, so a wakeup cannot be lost.
  void whenDrained(std::function<void()> resume) {
    net::dispatch(stream_.get_executor(),
        [self = shared_from_this(), resume = std::move(resume)]() mutable {
          try { self->drainWaiters_.push_back(std::move(resume)); }
          catch (...) {
            // The producer must still resume: its next reply() sees CANCEL.
            self->failRequest();
            if (resume) resume();
            return;
          }
          self->maybeFireDrainWaiters();
        });
  }

  // True once the connection has failed; producers should stop rendering.
  bool aborted() const { return aborted_.load(std::memory_order_relaxed); }

  int64_t highWater() const { return highWater_; }

  // Callable from any thread.  Aborts a mid-stream chunked response WITHOUT
  // the terminating 0-chunk: the client sees truncation (premature EOF)
  // instead of a complete-looking result.  This is the docs format's
  // mid-stream error signal - it has no envelope to carry an error in-band.
  void abortStream() {
    post([self = shared_from_this()] {
      if (!self->errored_) {
        self->failWrites(net::error::make_error_code(net::error::operation_aborted));
      }
    });
  }

  // Callable from any thread.  One-shot error response for a request that has
  // not streamed anything yet.  Dropped if the connection has failed or a
  // streaming response already started (the abortStream contract covers that
  // case).
  void respondErrorFromEngine(http::status status, std::string body, int retryAfter = 0) {
    post(
        [self = shared_from_this(), status, body = std::move(body), retryAfter]() mutable {
          if (self->errored_ || self->headerSent_) return;
          self->respondJson(status, std::move(body), retryAfter);
        });
  }

  // Every off-io-thread holder of this session must pin its shard through this
  // helper, never via a raw executor_work_guard.
  std::shared_ptr<ShardPin> makeShardPin() {
    return std::make_shared<ShardPin>(shard_);
  }

  LuxirNode& node() { return node_; }

private:
  struct UrlParam {
    std::string key;
    std::string value;
  };

  // After listener admission, a known path answers a wrong method with 405
  // and an Allow header. A read-only node then refuses mutations with 403.
  enum class Route {
    NONE, BUILD_INFO, HEALTH, READY, TENANT_LIST, COLLECTION_LIST, COLLECTION_CREATE, COLLECTION_DELETE, COLLECTION_RENAME, COLLECTION_SWAP, COLLECTION_SPLIT, SEARCH, UPDATE, STATS, METRICS, SCHEMA,
    DOC, MGET, DELETE_IDS,
    REPLICATION_STATUS, REPLICATION_WATCH, REPLICATION_SNAPSHOT, REPLICATION_FILE, REPLICATION_INSTALLED,
    PLUGIN
  };

  struct RouteMatch {
    Route route = Route::NONE;
    std::string_view allow;  // the methods the path accepts, as an Allow header value
    std::string_view hint;   // appended to a 405 message when the verb choice needs teaching
    std::string coll;
    std::string file;
    // /tenants/{tenant}/...: an administration or replication route naming its
    // tenant. Other routes act in the request's own tenant.
    std::string tenant;
    bool tenantRoute = false;
    // /collections//{endpoint}: a collection route whose {c} segment is empty.  That
    // is a malformed URL, not a request for the default collection (which is the
    // omitted body field), so dispatch rejects it before any handler resolves it.
    bool emptyCollection = false;
    bool prettyDefault = false;
    // Route::PLUGIN: the registered routes for the path and its captures.
    std::optional<HttpRouteRegistry::Match> plugin;
  };

  struct PrettyOpts : glz::opts {
    uint8_t indentation_width = 2;
  };

  struct ReplicationTransfer {
    std::shared_ptr<Collection> collection;
    std::shared_ptr<InputFile> file;
    OperationReadScope reads; // Retained by every asynchronous write through completion or cancellation.
    CommitSnapshot::Bytes manifest;
    std::string rendered;
    std::stop_token cancellation;
    std::optional<std::stop_callback<std::function<void()>>> onDrop;
    std::chrono::steady_clock::time_point nextTouch{};
    bool head = false;
    bool json = false;
    // The transfer holds the pin of `id` and renews it as bytes flow; a file
    // served by identity holds only its open file. Both keep write deadlines.
    bool pinned = false;
    CommitId id;
    std::string_view data;
    size_t offset = 0;
    size_t end = 0;
    http::response<http::empty_body> response;
    std::optional<http::response_serializer<http::empty_body>> serializer;
  };

  struct Pending { std::string line; bool last; };

  // The last session ref can drop on an arena or control thread after shutdown has
  // joined. Declared first so the shard is destroyed after stream_.
  std::shared_ptr<HttpIoShard> shard_;
  // The listener's TLS context, if any; outlives the stream that uses it.
  std::shared_ptr<net::ssl::context> tls_;
  HttpStream stream_;
  ListenerRole role_;
  LuxirNode& node_;
  // Session destruction can lag server shutdown on an arena or control thread.
  std::shared_ptr<Metrics> metrics;
  std::shared_ptr<HttpSessionRegistry> registry_;
  std::function<void()> deregister_;  // removes this session from the registry
  HttpLimits limits_;
  // The client wait deadline (see waitOnClient). One timer per connection,
  // armed lazily: a read in progress only moves clientDeadline_, and the
  // timer re-arms itself when it fires early.
  net::steady_timer clientTimer_;
  enum class ClientWait { HEADER, BODY, IDLE };
  ClientWait clientWait_ = ClientWait::HEADER;
  bool clientWaiting_ = false;
  bool servedRequest_ = false;  // an earlier request has been read: waits for the next are idle
  bool readingHeader_ = false;  // async_read_header outstanding: the request has begun
  bool headerTimedOut_ = false; // that read was cancelled by the header timeout; answer 408
  std::chrono::steady_clock::time_point clientDeadline_{};
  // The pending timer wait's expiry (max when none) and generation, so a
  // completion that raced a re-arm or cancel is ignored.
  std::chrono::steady_clock::time_point clientTimerExpiry_ = std::chrono::steady_clock::time_point::max();
  uint64_t clientTimerGen_ = 0;
  // Bytes this request holds of server.http.max-buffered-body-bytes; given
  // back when the next request starts or the connection ends.
  int64_t bufferedBodyReserved_ = 0;
  bool retryAfter_ = false;  // the next simple response carries Retry-After
  beast::flat_buffer buffer_;
  std::optional<http::request_parser<http::buffer_body>> parser_;
  std::array<char, 64 * 1024> bodyBuf_{};
  std::string bufferedBody_;
  std::shared_ptr<HttpStreamUpdateState> streamUpdate_;
  std::optional<net::steady_timer> replicationTimer_;
  std::vector<std::string> replicationTenants_;
  uint64_t replicationWatch_ = 0;
  uint64_t replicationWatchEpoch_ = 0;
  uint64_t replicationTransferEpoch_ = 0;
  bool replicationStopped_ = false;

  // Carried from the request for the (later, async) streaming response.
  unsigned httpVersion_ = 11;
  bool keepAlive_ = false;
  std::string requestId_;  // URL param, then the parsed body
  bool errorLogged_ = false;    // this request's failure has been logged
  bool outputStarted_ = false;  // a response write has begun
  std::string operation_ = "http";  // the request target, for failure logs
  // The current request's tenant: named by a /tenants route, otherwise the
  // caller's (the default tenant until credentials carry one). Asynchronous
  // work captures it by value.
  std::string tenant_;
  std::vector<UrlParam> urlParams_;
  RouteMatch route_;

  ErrorContext errorContext() const {
    return {operation_, tenant_, route_.coll, requestId_};
  }
  MetricScope requestMetric;
  std::atomic<int> metricErrorKind{-1};  // the first ErrorKind, or -1
  // An administration request's in-flight slot (searches and updates hold
  // their own), from its headers until it finishes.
  InflightRegistry::Entry adminInflight_;

  void startAdminInflight() {
    adminInflight_.release();
    const char* operation = nullptr;
    switch (route_.route) {
      case Route::COLLECTION_CREATE: operation = "create_collection"; break;
      case Route::COLLECTION_DELETE: operation = "delete_collection"; break;
      case Route::COLLECTION_RENAME: operation = "rename_collection"; break;
      case Route::COLLECTION_SPLIT: operation = "split_collection"; break;
      case Route::COLLECTION_SWAP: operation = "swap_collections"; break;
      case Route::SCHEMA: operation = "schema"; break;
      case Route::STATS: case Route::METRICS: operation = "stats"; break;
      case Route::PLUGIN: operation = "plugin"; break;
      default: return;
    }
    adminInflight_ = node_.inflight().track({.tenant = tenant_, .collection = route_.coll, .requestId = requestId_,
                                             .operation = operation, .kind = InflightKind::ADMIN,
                                             .transport = InflightTransport::HTTP});
  }

  void startRequestMetric() {
    metricErrorKind.store(-1, std::memory_order_relaxed);
    MetricOperation operation = MetricOperation::OTHER;
    switch (route_.route) {
      case Route::SEARCH: case Route::MGET: operation = MetricOperation::SEARCH; break;
      case Route::UPDATE: case Route::DELETE_IDS: operation = MetricOperation::UPDATE; break;
      case Route::DOC:
        operation = parser_ && parser_->get().method() == http::verb::delete_ ? MetricOperation::UPDATE
                                                                               : MetricOperation::SEARCH;
        break;
      case Route::SCHEMA: operation = MetricOperation::SCHEMA; break;
      case Route::STATS: case Route::METRICS: operation = MetricOperation::STATS; break;
      case Route::HEALTH: case Route::READY: operation = MetricOperation::HEALTH; break;
      case Route::TENANT_LIST: case Route::COLLECTION_LIST:
      case Route::COLLECTION_CREATE: case Route::COLLECTION_DELETE: case Route::COLLECTION_RENAME: case Route::COLLECTION_SWAP:
      case Route::COLLECTION_SPLIT:
        operation = MetricOperation::COLLECTIONS; break;
      case Route::REPLICATION_STATUS: case Route::REPLICATION_WATCH:
      case Route::REPLICATION_SNAPSHOT: case Route::REPLICATION_FILE:
      case Route::REPLICATION_INSTALLED: return;
      default: break;
    }
    requestMetric.begin(*metrics, metricActivity(MetricTransport::HTTP, operation));
  }
  // A request with a recorded error failed; a failed request counts its error
  // kind. Untracked (replication) requests count nothing.
  void finishRequestMetric(MetricOutcome outcome = MetricOutcome::OK) {
    adminInflight_.release();
    if (!requestMetric.active()) return;
    int kind = metricErrorKind.load(std::memory_order_relaxed);
    if (outcome == MetricOutcome::OK && kind >= 0) outcome = MetricOutcome::ERROR;
    if (outcome == MetricOutcome::ERROR)
      metrics->requestError(MetricTransport::HTTP, kind >= 0 ? (ErrorKind)kind : ErrorKind::UNKNOWN);
    requestMetric.finish(outcome);
  }

  UpdateUrlParams updateUrl_;
  bool pretty_ = false;  // fixed before submitting work for this request
  // When the buffered request's body finished arriving: the start of its took_us.
  std::chrono::steady_clock::time_point requestStart_;

  // Response flow control.  queuedBytes_ counts rendered bytes accepted from
  // producers but not yet written to the socket (earlyLines_ + pendingQ_ +
  // inflightLine_); it, the line-ordering atomics below and aborted_ are the
  // only cross-thread pieces - everything else is shard-only.
  std::atomic<int64_t> queuedBytes_{0};
  // Lines reach pendingQ_ in enqueueLine order.  enqueueLine's dispatch runs
  // inline on the shard thread but posts from any other, so a request that
  // produces on both (max_parallel=-1 runs on the shard while arena workers
  // reply too) could queue a shard line ahead of an earlier posted one.  Each
  // line takes a ticket; one that arrives before a predecessor waits in
  // earlyLines_.
  std::atomic<uint64_t> lineTickets_{0};
  // Set when a line's handler could not be queued: its ticket never arrives,
  // so the connection closes at its next shard handler instead of wedging.
  std::atomic<bool> ticketLost_{false};
  uint64_t nextLineTicket_ = 0;
  std::map<uint64_t, Pending> earlyLines_;
  std::atomic<bool> aborted_{false};  // producer-visible mirror of errored_
  int64_t highWater_;
  int64_t lowWater_;
  std::vector<std::function<void()>> drainWaiters_;  // parked producer resumes

  // Streaming write state - shard only.
  std::deque<Pending> pendingQ_;
  std::string inflightLine_;  // owns the chunk buffer during its async_write
  std::optional<http::response<http::empty_body>> res_;
  std::optional<http::response_serializer<http::empty_body>> sr_;
  bool writeOutstanding_ = false;
  bool headerSent_ = false;
  bool lastSeen_ = false;
  bool chunkLastSent_ = false;
  bool errored_ = false;
  bool terminalStreamingFailure_ = false;

  // Engine completion runs on the update graph.  Extract every non-owning
  // response field there, then hand an owning result to the session shard.
  // The in-flight batch entry owns this message; the callback keeps it alive
  // while that entry is erased, including the case where the shard runs
  // before done() has returned on the engine thread.
  class StreamingUpdateMessage final
    : public ProtoUpdateMessage,
      public std::enable_shared_from_this<StreamingUpdateMessage> {
    std::shared_ptr<HttpSession> session_;
    std::shared_ptr<HttpStreamUpdateState> state_;
    std::weak_ptr<HttpStreamBatchState> batch_;
    std::uint64_t ordinal_;
    HttpStreamBatchResult result_;
    // Reserved before submission: the completion reaches the shard even when
    // the engine runs out of memory.
    ReservedHandlerAllocator<> completionAllocator;

  public:
    StreamingUpdateMessage(const HttpUpdateReqProto* req,
                           std::shared_ptr<HttpSession> session,
                           std::shared_ptr<HttpStreamUpdateState> state,
                           std::uint64_t ordinal,
                           const std::shared_ptr<HttpStreamBatchState>& batch)
      : ProtoUpdateMessage(req),
        session_(std::move(session)),
        state_(std::move(state)),
        batch_(batch),
        ordinal_(ordinal) {
      preBatched = batch->recordCount() != 0;
      result_.docCount = batch->docCount;
      result_.deleteCount = batch->deleteCount;
      result_.firstDocIndex = batch->firstDocIndex;
    }

    // Runs on the update graph's unlimited-concurrency process node, so
    // batches of one connection decode in parallel.  Submission order (and so
    // updateVersion order) was fixed on the shard before any decoding.
    void handle(IndexWriter& iw) override {
      // The in-flight map owns the batch (and req) until done() has run.
      auto batch = batch_.lock();
      assert(batch != nullptr);
      Signal::emit("httpBatchIndexing", (void*)(uintptr_t)ordinal_);
      try {
        bool keepRaw = schema && schema->source.enabled;
        rawDocs = batch->decodeDocs(keepRaw);
        // An inline _update_ has no records of its own; its docs' bytes, if kept,
        // are on the control request.
        if (rawDocs.empty() && keepRaw && batch->requestOwner) rawDocs = batch->requestOwner->rawDocs;
        ProtoUpdateMessage::handle(iw);
      } catch (...) {
        indexed(false);
        throw;
      }
      bool ok = result.ok();
      rawDocs = {};
      if (ok) batch->releaseStaging();
      indexed(ok);
    }

    // Hands the batch's admission slot back as soon as it is indexed; done()
    // follows.  If the handoff fails, completion frees the slot.
    void indexed(bool ok) noexcept {
      // The batch's raw records are gone (or never will be read): its node
      // admission goes with its slot.
      admission.release();
      try {
        session_->post([session = session_, state = state_, ordinal = ordinal_, ok] {
              session->onStreamBatchIndexed(state, ordinal, ok);
            });
      } catch (...) { LOG_ERROR("Streaming update indexed handoff failed"); }
    }

    void done(IndexWriter& iw) noexcept override {
      unused(iw);
      admission.release();  // a message rejected in the graph never indexed
      std::shared_ptr<Completion> completed;
      std::exception_ptr failure;
      try {
        Signal::emit("httpUpdateCompletion");
        completed = takeCompletion(session_->node_);
      } catch (...) { failure = std::current_exception(); }
      try {
        session_->postCompletion(completionAllocator, [self = shared_from_this(), completed, failure]() mutable {
          auto session = self->session_;
          auto state = self->state_;
          auto ordinal = self->ordinal_;
          auto allocator = self->completionAllocator;
          try {
            if (failure) {
              // The batch fails like one the engine rejected.
              HttpStreamBatchResult failed;
              failed.failed = true;
              try { std::rethrow_exception(failure); }
              catch (...) { failed.error = currentExceptionInfo(ErrorKind::INTERNAL); }
              session->onStreamBatchDone(state, ordinal, std::move(failed));
              return;
            }
            auto entry = state->inFlightBatches.find(ordinal);
            assert(entry != state->inFlightBatches.end());
            // Keep the entry until visibility completion folds the result, but
            // free the batch and message before registering the wait.
            auto result = std::move(self->result_);
            if (state->resetGroupAfterBatch && entry->second.batch->requestOwner == state->group.request)
              state->group.request.reset();
            entry->second.batch.reset();
            if (completed->wait) session->watchWaitDisconnect();
            completed->await(session->node_, [session, state, ordinal, allocator, waiting = completed->wait.has_value(),
                                              result = std::move(result)](auto response) mutable {
              // The reservation came back when the first handoff ran.
              session->postCompletion(allocator, [session, state, ordinal, waiting, response,
                                                  result = std::move(result)]() mutable {
                try {
                  const auto& resp = response->response;
                  result.status = resp.status;
                  result.updateVersion = resp.update_version;
                  result.writerEpoch = resp.writer_epoch;
                  result.publication = {resp.replicas, resp.bucket};
                  result.commit = response->commit;
                  if (resp.error) result.error = api::build::errorInfo(*resp.error);
                  for (auto id : resp.ids) result.ids.emplace_back(id);
                  for (const auto& e : resp.errors) result.errors.push_back({std::string(e.id),
                      e.error ? api::build::errorInfo(*e.error) : ErrorInfo::of(ErrorKind::INTERNAL, "document error without detail"), e.index});
                } catch (...) { result.failed = true; result.error = currentExceptionInfo(ErrorKind::INTERNAL); }
                try {
                  if (waiting) session->stopWaitDisconnect();
                  session->onStreamBatchDone(state, ordinal, std::move(result));
                } catch (...) { session->failStreamBatch(state, ordinal); }
              });
            }, session->waitCancellation.get_token());
          } catch (...) { session->failStreamBatch(state, ordinal); }
        });
      } catch (...) { LOG_ERROR("Streaming update completion handoff failed"); }
    }
  };

  void doRead() {
    errorLogged_ = false;
    outputStarted_ = false;
    operation_ = "http";
    requestId_.clear();
    pretty_ = false;
    docsSource_ = false;
    updateUrl_ = {};
    parser_.emplace();
    // The buffered request-body cap is applied after header routing. Streaming
    // NDJSON must be able to carry an unbounded Content-Length; atomic groups are
    // capped explicitly by their group accumulator instead.
    parser_->body_limit(boost::none);
    buffer_.clear();
    bufferedBody_.clear();
    releaseBufferedBody();
    streamUpdate_.reset();
    terminalStreamingFailure_ = false;
    // Wait for the request's first byte under the idle timeout (a new
    // connection's under the header timeout), then time its headers from
    // there. Bytes already queued skip the wait.
    beast::error_code availableError;
    if (stream_.socket().available(availableError) > 0) {
      readHeader();
      return;
    }
    waitOnClient(servedRequest_ ? ClientWait::IDLE : ClientWait::HEADER);
    if (stream_.isTls()) {
      // The TLS engine may already hold the request, which the socket then
      // never signals: wait by reading through it.
      stream_.async_read_some(buffer_.prepare(4096),
          guarded([self = shared_from_this()](beast::error_code ec, size_t bytes) {
            self->clientProgress();
            if (ec) { LOG_TRACE("http wait: {}", ec.message()); self->doClose(); return; }
            self->buffer_.commit(bytes);
            self->readHeader();
          }));
      return;
    }
    stream_.socket().async_wait(tcp::socket::wait_read, guarded([self = shared_from_this()](beast::error_code ec) {
      self->clientProgress();
      if (ec) { LOG_TRACE("http wait: {}", ec.message()); self->doClose(); return; }
      self->readHeader();
    }));
  }

  void readHeader() {
    readingHeader_ = true;
    waitOnClient(ClientWait::HEADER);
    http::async_read_header(stream_, buffer_, *parser_,
        handler(&HttpSession::onRead));
  }

  // --- client wait limits (server.http.*-timeout-ms) -------------------------
  // Only a read the server issued and is waiting on is timed. Nothing is
  // timed while a request is executing, a commit wait is parked, or a stream
  // has paused its reads for backpressure: no read is outstanding then.

  // Arms (or moves) the deadline for the read about to be issued.
  void waitOnClient(ClientWait kind) {
    auto timeout = kind == ClientWait::HEADER ? limits_.headerTimeout
                 : kind == ClientWait::BODY ? limits_.bodyTimeout : limits_.idleTimeout;
    if (timeout.count() <= 0) { clientWaiting_ = false; return; }
    clientWait_ = kind;
    clientWaiting_ = true;
    clientDeadline_ = std::chrono::steady_clock::now() + timeout;
    if (clientDeadline_ < clientTimerExpiry_) armClientTimer(clientDeadline_);
  }

  // The read completed (with data, an error, or the peer's close).
  void clientProgress() { clientWaiting_ = false; }

  void stopClientWait() {
    clientWaiting_ = false;
    if (clientTimerExpiry_ == std::chrono::steady_clock::time_point::max()) return;
    clientTimerExpiry_ = std::chrono::steady_clock::time_point::max();
    ++clientTimerGen_;
    clientTimer_.cancel();
  }

  void armClientTimer(std::chrono::steady_clock::time_point at) {
    clientTimerExpiry_ = at;
    auto gen = ++clientTimerGen_;
    clientTimer_.expires_at(at);
    clientTimer_.async_wait([weak = weak_from_this(), gen](beast::error_code ec) {
      auto self = weak.lock();
      if (!self || ec || gen != self->clientTimerGen_) return;
      self->clientTimerExpiry_ = std::chrono::steady_clock::time_point::max();
      if (!self->clientWaiting_) return;
      if (std::chrono::steady_clock::now() < self->clientDeadline_) {
        self->armClientTimer(self->clientDeadline_);
        return;
      }
      self->clientTimedOut();
    });
  }

  // Closes the connection; the outstanding read fails and unwinds as a
  // client disconnect would.
  void clientTimedOut() {
    clientWaiting_ = false;
    static constexpr std::string_view names[] = {"header", "body", "idle"};
    static constexpr MetricHttpEvent events[] = {
        MetricHttpEvent::HEADER_TIMEOUT, MetricHttpEvent::BODY_TIMEOUT, MetricHttpEvent::IDLE_TIMEOUT};
    metrics->add(events[(int)clientWait_]);
    beast::error_code ec;
    auto peer = stream_.socket().remote_endpoint(ec);
    LOG_DEBUG("http: closing connection from {}: {} timeout", ec ? std::string("?") : peer.address().to_string(),
              names[(int)clientWait_]);
    if (clientWait_ == ClientWait::HEADER && readingHeader_) {
      // A request has begun and nothing is being written (headers are read
      // only once the previous response is out), so it can still be answered:
      // cancel the read and let onRead send 408, then close.
      headerTimedOut_ = true;
      stream_.socket().cancel(ec);
      return;
    }
    stream_.socket().shutdown(tcp::socket::shutdown_both, ec);
    stream_.socket().close(ec);
  }

  // --- buffered body budget (server.http.max-buffered-body-bytes) ------------

  // Reserves `bytes` more of the node-wide budget for this request's body.
  // A request is always admitted while no other request holds bytes.
  bool reserveBufferedBody(int64_t bytes) {
    if (bytes <= 0) return true;
    auto& used = metrics->httpBufferedBodyBytes;
    int64_t current = used.load(std::memory_order_relaxed);
    do {
      if (current - bufferedBodyReserved_ > 0 && current + bytes > limits_.maxBufferedBodyBytes) return false;
    } while (!used.compare_exchange_weak(current, current + bytes, std::memory_order_relaxed));
    bufferedBodyReserved_ += bytes;
    return true;
  }

  void releaseBufferedBody() {
    if (bufferedBodyReserved_ == 0) return;
    metrics->httpBufferedBodyBytes.fetch_sub(bufferedBodyReserved_, std::memory_order_relaxed);
    bufferedBodyReserved_ = 0;
  }

  // A 503 for a body that would exceed the buffered body budget. The body is
  // not read, so the connection closes after the answer.
  void respondBufferedBodyBudget() {
    metrics->add(MetricHttpEvent::BODY_REJECTED);
    releaseBufferedBody();
    retryAfter_ = true;
    respondBeforeBodyError({ErrorKind::UNAVAILABLE, "buffered_body_limit",
                            "too many request body bytes are buffered on this node "
                            "(server.http.max-buffered-body-bytes); retry later"});
  }

  void onRead(beast::error_code ec, std::size_t) {
    clientProgress();
    readingHeader_ = false;
    servedRequest_ = true;
    if (ec && headerTimedOut_) {
      headerTimedOut_ = false;
      keepAlive_ = false;
      httpVersion_ = 11;
      respondError({ErrorKind::INVALID_REQUEST, "request_timeout",
                    "request headers not received within server.http.header-timeout-ms"});
      return;
    }
    if (ec == http::error::end_of_stream) { doClose(); return; }
    if (ec) { LOG_TRACE("http read: {}", ec.message()); doClose(); return; }

    httpVersion_ = parser_->get().version();
    keepAlive_ = parser_->get().keep_alive();

    std::string_view target(parser_->get().target());
    std::string_view query;
    if (auto q = target.find('?'); q != std::string_view::npos) {
      query = target.substr(q + 1);
      target = target.substr(0, q);
    }

    // A URL request_id is known before the body arrives, so it identifies even
    // a request whose body never parses or is refused unread as too large.  A
    // parsed body's request_id replaces it.
    urlParams_ = parseParams(query);
    const auto& params = urlParams_;
    if (const std::string* id = findParam(params, "request_id")) requestId_ = *id;

    route_ = matchRoute(target);
    operation_ = target;
    auto method = parser_->get().method();
    bool allowed = listenerServes(route_, method);
    if (!allowed) route_ = RouteMatch{};
    startRequestMetric();
    if (!allowed) {
      // Refuse before admitting a body or sending 100 Continue.
      if (!parser_->is_done()) keepAlive_ = false;
      respondError({ErrorKind::NOT_FOUND, "wrong_listener", std::string(target) + wrongListenerSuffix(role_)},
                   requestId_, method == http::verb::head);
      return;
    }
    // The request's scope is settled with its route, before the buffered and
    // streaming paths split; nothing carries over from an earlier request.
    tenant_ = route_.tenantRoute ? route_.tenant : std::string(CollectionId::kDefaultTenant);
    startAdminInflight();
    pretty_ = route_.prettyDefault;
    if (const std::string* pretty = findParam(params, "pretty"); pretty && pretty->empty()) {
      pretty_ = true;  // A bare ?pretty also means true.
    } else if (std::string err; !parseBoolParam(params, "pretty", pretty_, err)) {
      respondBeforeBodyError(ErrorInfo::of(ErrorKind::INVALID_REQUEST, err));
      return;
    }

    // /update URL options are validated at header admission for both encodings,
    // so an invalid value is refused before its body is read.
    bool postUpdate = parser_->get().method() == http::verb::post && route_.route == Route::UPDATE;
    bool deleteIds = route_.route == Route::DELETE_IDS
        || (route_.route == Route::DOC && parser_->get().method() == http::verb::delete_);
    if (postUpdate || deleteIds) {
      std::string paramErr;
      if (!parseUpdateUrlParams(params, updateUrl_, paramErr)) {
        respondBeforeBodyError(ErrorInfo::of(ErrorKind::INVALID_REQUEST, paramErr));
        return;
      }
      if (deleteIds && (!updateUrl_.fieldMap.empty() || findParam(params, "drop_unmapped"))) {
        respondBeforeBodyError(ErrorInfo::of(ErrorKind::INVALID_REQUEST,
                                             "field_map and drop_unmapped do not apply to deletes"));
        return;
      }
      CommitWaits::Options waits;
      waits.bucket = updateUrl_.waitForBucket.value_or(false);
      try { node_.getCommitWaits().validate(waits); }
      catch (const std::exception& e) {
        respondBeforeBodyError(classifyException(e, ErrorKind::INVALID_REQUEST));
        return;
      }
      // The update gate before any admission and before the body is read: the
      // URL names the collection of a buffered update. An NDJSON stream's
      // groups may name others, so it is asked per batch instead.
      if (node_.gatesUpdates() && !isNdjsonContentType(std::string_view(parser_->get()[http::field::content_type]))) {
        try {
          node_.checkUpdate(LuxirNode::target(tenant_, route_.coll));
        } catch (const std::exception& e) {
          respondBeforeBodyError(classifyException(e, ErrorKind::INTERNAL));
          return;
        }
      }
      if (auto rejected = node_.getMemoryPressure().admit(MemoryPressure::Work::UPDATE)) {
        respondBeforeBodyError(*rejected);  // refused before its body is read
        return;
      }
    }

    if (postUpdate &&
        isNdjsonContentType(std::string_view(parser_->get()[http::field::content_type]))) {
      // Refuse before lifting the body limit: otherwise a read-only node reads an
      // unbounded NDJSON stream only to reject it.
      if (node_.readOnly()) {
        respondBeforeBodyError(readOnlyError(target));
        return;
      }
      parser_->body_limit(boost::none);
      // A copy: the failure log still names the collection.
      continueThenReadBody([this, coll = route_.coll, url = std::move(updateUrl_)]() mutable {
        startStreamingUpdate(std::move(coll), std::move(url));
      });
      return;
    }

    std::uint64_t bodyLimit = (std::uint64_t)node_.getConfig().ingest.max_request_body;
    if (parser_->content_length() && *parser_->content_length() > bodyLimit) {
      // The body will not be read, so classify from the headers alone: an
      // unknown path, a wrong method, or a read-only refusal outranks the size
      // of a body nobody would have consumed.  Each answer closes the
      // connection, as respondPayloadTooLarge() does.
      const RouteMatch& match = route_;
      keepAlive_ = false;
      if (match.route == Route::NONE) {
        respondError(noRouteError(target));
      } else if (match.emptyCollection) {
        respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST, "collection name is empty"));
      } else if (!methodAllowed(match.allow, parser_->get().method())) {
        respondMethodNotAllowed(match, parser_->get().method(), target);
      } else if (node_.readOnly() && isMutatingRequest(parser_->get().method(), target)) {
        respondError(readOnlyError(target));
      } else {
        respondPayloadTooLarge();
      }
      return;
    }
    // A body of known length reserves it whole before any is read; a chunked
    // one reserves as it arrives.
    if (!parser_->is_done() && parser_->content_length() &&
        !reserveBufferedBody((int64_t)*parser_->content_length())) {
      respondBufferedBodyBudget();
      return;
    }
    parser_->body_limit(bodyLimit);
    continueThenReadBody([this] { doBufferedBodyRead(); });
  }

  // A client that sent "Expect: 100-continue" holds its body until the server
  // answers (curl waits a second), so a request about to have its body read is
  // told to go ahead first.  One refused from its headers alone gets only its
  // final status.  No other write is in flight: a request's headers are read
  // only once the previous response is out.
  template <class ReadBody>
  void continueThenReadBody(ReadBody readBody) {
    const auto& req = parser_->get();
    if (parser_->is_done() || req.version() < 11 ||
        !beast::iequals(req[http::field::expect], "100-continue")) {
      readBody();
      return;
    }
    auto res = std::make_shared<http::response<http::empty_body>>(http::status::continue_, req.version());
    http::async_write(stream_, *res,
        guarded([self = shared_from_this(), res, readBody = std::move(readBody)](beast::error_code ec, std::size_t) mutable {
          if (ec) { self->doClose(); return; }
          readBody();
        }));
  }

  void doBufferedBodyRead() {
    if (parser_->is_done()) {
      dispatchBufferedRequest();
      return;
    }
    parser_->get().body().data = bodyBuf_.data();
    parser_->get().body().size = bodyBuf_.size();
    // One read at a time, so each that makes progress restarts the body timeout.
    waitOnClient(ClientWait::BODY);
    http::async_read_some(stream_, buffer_, *parser_,
        handler(&HttpSession::onBufferedBodyRead));
  }

  void onBufferedBodyRead(beast::error_code ec, std::size_t) {
    clientProgress();
    bool needBuffer = ec == http::error::need_buffer;
    // A body that grows past the limit (e.g. chunked, no Content-Length) surfaces here.
    if (ec == http::error::body_limit) { respondPayloadTooLarge(); return; }
    if (ec && !needBuffer) { LOG_TRACE("http read: {}", ec.message()); doClose(); return; }

    std::size_t produced = bodyBuf_.size() - parser_->get().body().size;
    metrics->add(MetricTransportCounter::RECEIVED_BYTES, MetricTransport::HTTP, produced);
    if (!parser_->content_length() && !reserveBufferedBody((int64_t)produced)) {
      respondBufferedBodyBudget();
      return;
    }
    bufferedBody_.append(bodyBuf_.data(), produced);

    if (parser_->is_done()) {
      dispatchBufferedRequest();
      return;
    }
    doBufferedBodyRead();
  }

  void dispatchBufferedRequest() {
    Signal::emit("httpRequestDispatch");
    requestStart_ = std::chrono::steady_clock::now();
    http::request<http::string_body> req;
    req.base() = parser_->get().base();
    req.body() = std::move(bufferedBody_);
    parser_.reset();
    route(std::move(req));
  }

  // The write surface, named once.  A read-only node refuses these at dispatch;
  // storage refuses them again (see ReadOnlyDirectory), but only this gate can
  // produce a decent error, and only it stops the work before it starts.
  static bool isMutatingRequest(http::verb method, std::string_view target) {
    if (target.starts_with("/tenants/")) {
      auto slash = target.find('/', 9);
      target = slash == std::string_view::npos ? std::string_view{} : target.substr(slash);
    }
    if (target == "/collections/_create" || target == "/collections/_delete" || target == "/collections/_rename" || target == "/collections/_swap" ||
        target == "/collections/_split") return true;
    std::string coll, id;
    if (method == http::verb::delete_) return parseDocPath(target, coll, id);
    if (method != http::verb::post) return false;
    return parseUpdatePath(target, coll) || parseSchemaPath(target, coll) || parseDeleteIdsPath(target, coll);
  }

  static ErrorInfo readOnlyError(std::string_view target) {
    return {ErrorKind::FAILED_PRECONDITION, "read_only",
            "node is read-only (--read-only): " + std::string(target) + " is not allowed"};
  }

  static bool parseCollectionPath(std::string_view target, std::string_view suffix, std::string& coll) {
    // /collections/{c}/{endpoint}  (route() strips any ?query-string before matching)
    constexpr std::string_view pre = "/collections/";
    if (!target.starts_with(pre) || !target.ends_with(suffix)) return false;
    auto name = target.substr(pre.size(), target.size() - pre.size() - suffix.size());
    coll.assign(name);
    return true;
  }

  // /collections/{c}/_snapshot/files/{name}
  static bool parseSnapshotFilePath(std::string_view target, std::string& coll, std::string& file) {
    constexpr std::string_view pre = "/collections/", infix = "/_snapshot/files/";
    if (!target.starts_with(pre)) return false;
    auto rest = target.substr(pre.size());
    auto at = rest.find(infix);
    if (at == std::string_view::npos || at + infix.size() == rest.size()) return false;
    coll.assign(rest.substr(0, at));
    file.assign(rest.substr(at + infix.size()));
    return true;
  }

  static bool parseSearchPath(std::string_view target, std::string& coll) {
    return parseCollectionPath(target, "/_search", coll);
  }

  static bool parseUpdatePath(std::string_view target, std::string& coll) {
    return parseCollectionPath(target, "/_update", coll);
  }

  static bool parseSchemaPath(std::string_view target, std::string& coll) {
    return parseCollectionPath(target, "/_schema", coll);
  }

  static bool parseStatsPath(std::string_view target, std::string& coll) {
    return parseCollectionPath(target, "/_stats", coll);
  }

  static bool parseMgetPath(std::string_view target, std::string& coll) {
    return parseCollectionPath(target, "/_mget", coll);
  }

  static bool parseDeleteIdsPath(std::string_view target, std::string& coll) {
    // "/collections/_delete" deletes a collection; it is matched before this.
    return target != "/collections/_delete" && parseCollectionPath(target, "/_delete", coll);
  }

  // /collections/{c}/_doc/{id}: the id is the percent-encoded remainder.
  static bool parseDocPath(std::string_view target, std::string& coll, std::string& id) {
    constexpr std::string_view pre = "/collections/", infix = "/_doc/";
    if (!target.starts_with(pre)) return false;
    auto rest = target.substr(pre.size());
    auto slash = rest.find('/');
    if (slash == std::string_view::npos || !rest.substr(slash).starts_with(infix)) return false;
    auto encoded = rest.substr(slash + infix.size());
    if (encoded.empty()) return false;
    coll.assign(rest.substr(0, slash));
    id = pathDecode(encoded);
    return true;
  }

  static std::string_view trimHeaderValue(std::string_view v) {
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.remove_suffix(1);
    return v;
  }

  static char asciiLower(char c) {
    if (c >= 'A' && c <= 'Z') return (char)(c - 'A' + 'a');
    return c;
  }

  static bool asciiEqualsIgnoreCase(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); i++) {
      if (asciiLower(a[i]) != asciiLower(b[i])) return false;
    }
    return true;
  }

  static bool isNdjsonContentType(std::string_view contentType) {
    if (auto semi = contentType.find(';'); semi != std::string_view::npos) {
      contentType = contentType.substr(0, semi);
    }
    contentType = trimHeaderValue(contentType);
    return asciiEqualsIgnoreCase(contentType, "application/x-ndjson");
  }

  struct SearchUrlOverlay {
    std::string json;
    bool hasTopDocs = false;
    bool empty = true;
  };

  static void appendJsonStringLiteral(std::string& out, std::string_view value) {
    static constexpr char hex[] = "0123456789abcdef";
    out += '"';
    for (char c : value) {
      switch (c) {
        case '"': out += R"(\")"; break;
        case '\\': out += R"(\\)"; break;
        case '\b': out += R"(\b)"; break;
        case '\f': out += R"(\f)"; break;
        case '\n': out += R"(\n)"; break;
        case '\r': out += R"(\r)"; break;
        case '\t': out += R"(\t)"; break;
        default: {
          auto u = (unsigned char)c;
          if (u < 0x20) {
            out += R"(\u00)";
            out += hex[u >> 4];
            out += hex[u & 0x0f];
          } else {
            out += c;
          }
        }
      }
    }
    out += '"';
  }

  struct OverlayJsonBuilder {
    std::string json{"{"};
    bool first = true;

    void key(std::string_view name) {
      if (!first) json += ',';
      first = false;
      appendJsonStringLiteral(json, name);
      json += ':';
    }

    void string(std::string_view name, std::string_view value) {
      key(name);
      appendJsonStringLiteral(json, value);
    }

    void raw(std::string_view name, std::string_view value) {
      key(name);
      json += value;
    }

    std::string finish() {
      json += '}';
      return std::move(json);
    }
  };

  // A path segment: %XX hex escapes only ('+' is literal in a path).
  static std::string pathDecode(std::string_view s) {
    std::string out;
    size_t from = 0;
    for (size_t plus; (plus = s.find('+', from)) != std::string_view::npos; from = plus + 1) {
      out += urlDecode(s.substr(from, plus - from));
      out += '+';
    }
    out += urlDecode(s.substr(from));
    return out;
  }

  // Standard form-decoding: %XX hex escapes and '+' as space. Malformed escapes
  // pass through literally (lenient - the URL is an open channel).
  static std::string urlDecode(std::string_view s) {
    auto hex = [](char c) -> int {
      if (c >= '0' && c <= '9') return c - '0';
      if (c >= 'a' && c <= 'f') return c - 'a' + 10;
      if (c >= 'A' && c <= 'F') return c - 'A' + 10;
      return -1;
    };
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
      char c = s[i];
      if (c == '+') {
        out += ' ';
      } else if (c == '%' && i + 2 < s.size() && hex(s[i + 1]) >= 0 && hex(s[i + 2]) >= 0) {
        out += (char)(hex(s[i + 1]) * 16 + hex(s[i + 2]));
        i += 2;
      } else {
        out += c;
      }
    }
    return out;
  }

  // Parse the &-separated query string into decoded key/value pairs. Unknown
  // parameters are KEPT, not rejected: the URL is an open ecosystem channel
  // (correlation ids, tracing, middleware), and the parsed params are the seam
  // for the future typed field overlay and $var substitution bindings. Keys we
  // do recognize enforce their values strictly (a bad value on a known key is
  // an author error, not middleware noise).
  static std::vector<UrlParam> parseParams(std::string_view params) {
    std::vector<UrlParam> out;
    while (!params.empty()) {
      auto amp = params.find('&');
      std::string_view kv = params.substr(0, amp);
      params = (amp == std::string_view::npos) ? std::string_view() : params.substr(amp + 1);
      if (kv.empty()) continue;
      auto eq = kv.find('=');
      std::string_view k = kv.substr(0, eq);
      std::string_view v = (eq == std::string_view::npos) ? std::string_view() : kv.substr(eq + 1);
      out.push_back({urlDecode(k), urlDecode(v)});
    }
    return out;
  }

  // Last occurrence wins, matching map semantics elsewhere.
  static const std::string* findParam(const std::vector<UrlParam>& params, std::string_view key) {
    for (auto it = params.rbegin(); it != params.rend(); ++it) {
      if (it->key == key) return &it->value;
    }
    return nullptr;
  }

  // A boolean URL parameter: absent leaves `out` unchanged.
  static bool parseBoolParam(const std::vector<UrlParam>& params, std::string_view name,
                             bool& out, std::string& err) {
    const std::string* text = findParam(params, name);
    if (text == nullptr) return true;
    if (*text != "true" && *text != "false") {
      err = "invalid URL parameter '" + std::string(name) +
            "': expected true or false, got '" + *text + "'";
      return false;
    }
    out = *text == "true";
    return true;
  }

  template <typename T>
  static bool appendIntegerParam(const std::vector<UrlParam>& params, std::string_view name,
                                 std::string_view expected, bool topDocs,
                                 OverlayJsonBuilder& json, SearchUrlOverlay& overlay,
                                 std::string& err) {
    const std::string* text = findParam(params, name);
    if (text == nullptr) return true;
    T value{};
    auto [end, ec] = std::from_chars(text->data(), text->data() + text->size(), value);
    if (ec != std::errc{} || end != text->data() + text->size()) {
      err = "invalid URL parameter '" + std::string(name) + "': expected " +
            std::string(expected) + ", got '" + *text + "'";
      return false;
    }
    json.raw(name, std::to_string(value));
    overlay.hasTopDocs |= topDocs;
    return true;
  }

  static bool appendBoolParam(const std::vector<UrlParam>& params, std::string_view name,
                              bool topDocs, OverlayJsonBuilder& json,
                              SearchUrlOverlay& overlay, std::string& err) {
    if (findParam(params, name) == nullptr) return true;
    bool value = false;
    if (!parseBoolParam(params, name, value, err)) return false;
    json.raw(name, value ? "true" : "false");
    overlay.hasTopDocs |= topDocs;
    return true;
  }

  static void appendStringParam(const std::vector<UrlParam>& params, std::string_view name,
                                bool topDocs, OverlayJsonBuilder& json,
                                SearchUrlOverlay& overlay) {
    if (const std::string* text = findParam(params, name)) {
      json.string(name, *text);
      overlay.hasTopDocs |= topDocs;
    }
  }

  // vars.NAME=text, and q=text for vars.q. The last one of a name counts.
  static void appendVarsParams(const std::vector<UrlParam>& params, OverlayJsonBuilder& json) {
    OverlayJsonBuilder vars;
    for (const auto& [key, text] : params) {
      if (key == "q") vars.string(key, text);
      else if (key.starts_with("vars.")) vars.string(std::string_view(key).substr(5), text);
    }
    if (!vars.first) json.raw("vars", vars.finish());
  }

  static bool asciiWhitespace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
  }

  static bool appendFieldsParam(const std::vector<UrlParam>& params,
                                OverlayJsonBuilder& json, SearchUrlOverlay& overlay,
                                std::string& err) {
    const std::string* text = findParam(params, "fields");
    if (text == nullptr) return true;
    overlay.hasTopDocs = true;
    json.key("fields");
    json.json += '[';
    if (!text->empty()) {
      std::size_t start = 0;
      bool first = true;
      for (;;) {
        std::size_t comma = text->find(',', start);
        std::string_view field(*text);
        field = field.substr(start, comma == std::string::npos ? comma : comma - start);
        if (field.empty()) {
          err = "invalid URL parameter 'fields': empty list item in '" + *text + "'";
          return false;
        }
        if (!first) json.json += ',';
        first = false;
        appendJsonStringLiteral(json.json, field);
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
    }
    json.json += ']';
    return true;
  }

  static bool appendSortParams(const std::vector<UrlParam>& params,
                               OverlayJsonBuilder& json, SearchUrlOverlay& overlay,
                               std::string& err) {
    std::vector<std::string_view> values;
    bool haveEmpty = false;
    bool haveNonEmpty = false;
    for (const auto& param : params) {
      if (param.key != "sort") continue;
      values.push_back(param.value);
      haveEmpty |= param.value.empty();
      haveNonEmpty |= !param.value.empty();
    }
    if (values.empty()) return true;
    if (haveEmpty && haveNonEmpty) {
      err = "invalid URL parameter 'sort': empty value cannot be combined with other sort values";
      return false;
    }

    overlay.hasTopDocs = true;
    // Each repeated sort parameter is one clause of the body's `sort` list, in
    // the string form the body accepts ("expr", "expr asc", "expr desc"); the
    // grammar lives in the dialect, and this only validates for the URL error.
    json.key("sort");
    json.json += '[';
    if (haveNonEmpty) {
      bool first = true;
      for (std::string_view value : values) {
        std::string_view expr;
        std::optional<std::string_view> dir;
        if (!luxir::api::splitSortClause(value, expr, dir)) {
          err = "invalid URL parameter 'sort': expected a non-empty expression optionally "
                "followed by ' asc' or ' desc', got '" + std::string(value) + "'";
          return false;
        }
        if (!first) json.json += ',';
        first = false;
        appendJsonStringLiteral(json.json, value);
      }
    }
    json.json += ']';
    return true;
  }

  static bool parseSearchUrlOverlay(const std::vector<UrlParam>& params,
                                    SearchUrlOverlay& overlay, std::string& err) {
    OverlayJsonBuilder json;
    appendStringParam(params, "request_id", false, json, overlay);
    if (!appendIntegerParam<std::uint64_t>(params, "freshness_ms",
                                          "unsigned 64-bit decimal integer", false,
                                          json, overlay, err)) return false;
    appendStringParam(params, "time_zone", false, json, overlay);
    appendVarsParams(params, json);
    appendStringParam(params, "min_commit", false, json, overlay);
    if (!appendIntegerParam<std::uint64_t>(params, "min_commit_timeout_ms", "unsigned 64-bit decimal integer",
                                          false, json, overlay, err)) return false;
    if (!appendBoolParam(params, "profile", false, json, overlay, err)) return false;
    if (!appendIntegerParam<std::int32_t>(params, "max_parallel",
                                         "signed 32-bit decimal integer", false,
                                         json, overlay, err)) return false;

    appendStringParam(params, "settings", true, json, overlay);
    appendStringParam(params, "query", true, json, overlay);
    appendStringParam(params, "collapse", true, json, overlay);
    if (!appendIntegerParam<std::int64_t>(params, "limit",
                                         "signed 64-bit decimal integer", true,
                                         json, overlay, err) ||
        !appendIntegerParam<std::int64_t>(params, "offset",
                                         "signed 64-bit decimal integer", true,
                                         json, overlay, err) ||
        !appendFieldsParam(params, json, overlay, err) ||
        !appendSortParams(params, json, overlay, err) ||
        !appendIntegerParam<std::int32_t>(params, "batch_size",
                                         "signed 32-bit decimal integer", true,
                                         json, overlay, err)) {
      return false;
    }
    if (const std::string* text = findParam(params, "document_format")) {
      if (*text != "default" && *text != "rows" && *text != "columns" && *text != "adaptive") {
        err = "invalid URL parameter 'document_format': expected default, rows, columns, or adaptive, got '" +
              *text + "'";
        return false;
      }
      json.string("document_format", *text);
      overlay.hasTopDocs = true;
    }
    if (!appendIntegerParam<std::int64_t>(params, "count_limit",
                                         "signed 64-bit decimal integer", true,
                                         json, overlay, err) ||
        !appendBoolParam(params, "get_scores", true, json, overlay, err)) {
      return false;
    }

    overlay.empty = json.first;
    overlay.json = json.finish();
    return true;
  }

  // Routes that may name a tenant: administration and replication. Search,
  // update and replica waits always act in the caller's own tenant.
  static bool tenantRoute(Route route) {
    return route == Route::COLLECTION_LIST || route == Route::COLLECTION_CREATE || route == Route::COLLECTION_DELETE || route == Route::COLLECTION_RENAME || route == Route::COLLECTION_SWAP ||
           route == Route::COLLECTION_SPLIT ||
           route == Route::STATS || route == Route::SCHEMA || route == Route::REPLICATION_SNAPSHOT ||
           route == Route::REPLICATION_FILE;
  }

  static RouteMatch matchRoute(std::string_view target) {
    if (target == "/tenants") {
      RouteMatch m;
      m.route = Route::TENANT_LIST; m.allow = "GET"; m.prettyDefault = true;
      return m;
    }
    if (target.starts_with("/tenants/")) {
      auto rest = target.substr(9);
      auto slash = rest.find('/');
      if (slash == std::string_view::npos) return {};
      auto m = matchUnscopedRoute(rest.substr(slash));
      if (!tenantRoute(m.route)) return {};
      m.tenant = rest.substr(0, slash);
      m.tenantRoute = true;
      return m;
    }
    return matchUnscopedRoute(target);
  }

  static RouteMatch matchUnscopedRoute(std::string_view target) {
    RouteMatch m;
    if (target == "/") {
      m.route = Route::BUILD_INFO; m.allow = "GET"; m.prettyDefault = true;
    } else if (target == "/health") {
      m.route = Route::HEALTH; m.allow = "GET";
    } else if (target == "/ready") {
      m.route = Route::READY; m.allow = "GET";
    } else if (target == "/metrics") {
      m.route = Route::METRICS; m.allow = "GET";
    } else if (target == "/collections/_list") {
      // The canonical _list spelling also accepts POST (matching the other
      // _-verb endpoints; any body is ignored - the request has no parameters).
      m.route = Route::COLLECTION_LIST; m.allow = "GET, POST"; m.prettyDefault = true;
    } else if (target == "/collections") {
      m.route = Route::COLLECTION_LIST; m.allow = "GET"; m.prettyDefault = true;  // synonym for _list
    } else if (target == "/collections/_create") {
      m.route = Route::COLLECTION_CREATE; m.allow = "POST, PUT";
    } else if (target == "/collections/_rename") {
      m.route = Route::COLLECTION_RENAME; m.allow = "POST";
    } else if (target == "/collections/_swap") {
      m.route = Route::COLLECTION_SWAP; m.allow = "POST";
    } else if (target == "/collections/_split") {
      m.route = Route::COLLECTION_SPLIT; m.allow = "POST";
    } else if (target == "/collections/_delete") {
      m.route = Route::COLLECTION_DELETE; m.allow = "POST";
    } else if (parseDocPath(target, m.coll, m.file)) {
      // Before the suffix routes: an id may end in "/_search" or "/_update".
      m.route = Route::DOC; m.allow = "GET, DELETE";
    } else if (parseCollectionPath(target, "/_snapshot", m.coll)) {
      m.route = Route::REPLICATION_SNAPSHOT; m.allow = "GET, HEAD";
    } else if (parseSnapshotFilePath(target, m.coll, m.file)) {
      m.route = Route::REPLICATION_FILE; m.allow = "GET, HEAD";
    } else if (parseSearchPath(target, m.coll)) {
      m.route = Route::SEARCH; m.allow = "GET, POST";
    } else if (parseUpdatePath(target, m.coll)) {
      m.route = Route::UPDATE; m.allow = "POST";
    } else if (target == "/_stats" || parseStatsPath(target, m.coll)) {
      m.route = Route::STATS; m.allow = "GET"; m.prettyDefault = true;
    } else if (parseMgetPath(target, m.coll)) {
      m.route = Route::MGET; m.allow = "POST";
    } else if (parseDeleteIdsPath(target, m.coll)) {
      m.route = Route::DELETE_IDS; m.allow = "POST";
    } else if (parseSchemaPath(target, m.coll)) {
      m.route = Route::SCHEMA; m.allow = "GET, POST"; m.prettyDefault = true;
      m.hint = "schema writes are POST (mode=set adds or replaces the named definitions, "
               "mode=replace_all replaces the whole schema)";
    } else if (target.starts_with("/_replication/")) {
      auto path = target.substr(14);
      if (path == "status") { m.route = Route::REPLICATION_STATUS; m.allow = "GET"; }
      else if (path == "watch") { m.route = Route::REPLICATION_WATCH; m.allow = "GET"; }
      else if (path == "installed") { m.route = Route::REPLICATION_INSTALLED; m.allow = "POST"; }
      return m;
    }
    if (m.route == Route::NONE) {
      // Built-in routes win; a plugin route answers only paths they do not.
      if (auto plugin = HttpRouteRegistry::global().match(target)) {
        m.route = Route::PLUGIN;
        m.allow = plugin->allow;
        for (const auto& [key, value] : plugin->params) {
          if (key == "collection") m.coll = value;
        }
        m.emptyCollection = target.starts_with("/collections/") && m.coll.empty();
        m.plugin = std::move(plugin);
        return m;
      }
    }
    bool collectionRoute = m.route == Route::SEARCH || m.route == Route::UPDATE ||
                           m.route == Route::DOC || m.route == Route::MGET || m.route == Route::DELETE_IDS ||
                           m.route == Route::STATS || m.route == Route::SCHEMA ||
                           m.route == Route::REPLICATION_SNAPSHOT || m.route == Route::REPLICATION_FILE;
    m.emptyCollection = collectionRoute && m.coll.empty() && target.starts_with("/collections/");
    return m;
  }

  static ListenerSurface routeSurface(const RouteMatch& m, http::verb method) {
    switch (m.route) {
      case Route::HEALTH: case Route::READY:
        return ListenerSurface::HEALTH;
      case Route::SEARCH:
        return ListenerSurface::SEARCH;
      case Route::NONE: case Route::BUILD_INFO:
      case Route::TENANT_LIST: case Route::COLLECTION_LIST:
        return ListenerSurface::DATA_ADMIN;
      case Route::UPDATE: case Route::DOC: case Route::MGET: case Route::DELETE_IDS:
        return ListenerSurface::DATA;
      case Route::SCHEMA:
        return method == http::verb::get || method == http::verb::head
            ? ListenerSurface::DATA_ADMIN : ListenerSurface::ADMIN;
      case Route::PLUGIN:
        for (const auto* candidate : m.plugin->routes) {
          if (candidate->method == http::to_string(method) && candidate->admin) return ListenerSurface::ADMIN;
        }
        return ListenerSurface::DATA;
      default:
        return ListenerSurface::ADMIN;
    }
  }

  bool listenerServes(const RouteMatch& m, http::verb method) const {
    if (role_ == ListenerRole::ALL) return true;
    return serves(role_, routeSurface(m, method)) &&
        (role_ != ListenerRole::SEARCH || methodAllowed(m.allow, method));
  }

  static ErrorInfo noRouteError(std::string_view target) {
    return ErrorInfo::of(ErrorKind::NOT_FOUND, "no such route: " + std::string(target));
  }

  static bool methodAllowed(std::string_view allow, http::verb method) {
    std::string_view name = http::to_string(method);
    while (!allow.empty()) {
      auto comma = allow.find(',');
      if (allow.substr(0, comma) == name) return true;
      if (comma == std::string_view::npos) break;
      allow.remove_prefix(comma + 1);
      while (!allow.empty() && allow.front() == ' ') allow.remove_prefix(1);
    }
    return false;
  }

  void route(http::request<http::string_body> req) {
    httpVersion_ = req.version();
    keepAlive_ = req.keep_alive();

    std::string_view target(req.target());
    target = target.substr(0, target.find('?'));
    const auto& params = urlParams_;

    const RouteMatch& match = route_;
    if (match.route == Route::NONE) {
      respondError(noRouteError(target));
      return;
    }
    if (match.emptyCollection) {
      respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST, "collection name is empty"));
      return;
    }
    if (!methodAllowed(match.allow, req.method())) {
      respondMethodNotAllowed(match, req.method(), target);
      return;
    }
    if (node_.readOnly() && isMutatingRequest(req.method(), target)) {
      respondError(readOnlyError(target));
      return;
    }
    const HttpRoute* pluginRoute = nullptr;
    if (match.route == Route::PLUGIN) {
      for (const auto* candidate : match.plugin->routes) {
        if (candidate->method == http::to_string(req.method())) pluginRoute = candidate;
      }
      assert(pluginRoute != nullptr);  // methodAllowed checked the same list
      if (node_.readOnly() && pluginRoute->mutating) {
        respondError(readOnlyError(target));
        return;
      }
    }

    if (match.tenantRoute) {
      try { Collections::validateName(match.tenant, "tenant"); }
      catch (const std::exception& e) { respondError(classifyException(e, ErrorKind::INVALID_REQUEST)); return; }
    }

    const std::string& coll = match.coll;
    switch (match.route) {
      case Route::BUILD_INFO: {
        const auto& build = buildInfo();
        OverlayJsonBuilder json;
        json.string("version", build.version);
        json.string("source_commit", build.sourceCommit);
        json.string("cpu_target", build.cpuTarget);
        json.string("faiss_simd", kernelInfo().faissSimd);
        json.string("blas_core", kernelInfo().blasCore);
        json.raw("fips", fipsEnabled() ? "true" : "false");
        respondJson(http::status::ok, json.finish());
        break;
      }
      case Route::TENANT_LIST: handleTenantList(); break;
      case Route::REPLICATION_STATUS: {
        std::pmr::monotonic_buffer_resource arena;
        api::ReplicationStatus status;
        if (auto follower = node_.getFollower()) follower->stats(status, arena);
        auto followers = node_.getReplication().status();
        auto* rows = api::build::allocArray(status.followers, followers.size(), arena);
        for (size_t i = 0; i < followers.size(); i++) {
          const auto& src = followers[i];
          rows[i] = {api::build::arenaStr(arena, src.follower), api::build::arenaStr(arena, src.collection.tenant),
              api::build::arenaStr(arena, src.collection.name),
              api::build::arenaStr(arena, src.commit.index_gen ? src.commit.token() : ""), src.lastSeen, src.lag};
        }
        std::string body;
        api::write_json(status, body);
        respondJson(http::status::ok, std::move(body));
        return;
      }
      case Route::REPLICATION_WATCH: handleReplicationWatch(); break;
      case Route::REPLICATION_SNAPSHOT: handleReplicationFile(coll, {}, {}, req.method() == http::verb::head); break;
      case Route::REPLICATION_FILE:
        handleReplicationFile(coll, match.file, req.count(http::field::range) == 1 ? std::string(req[http::field::range]) : std::string(),
                              req.method() == http::verb::head); break;
      case Route::REPLICATION_INSTALLED: handleReplicationInstalled(std::move(req.body())); break;
      case Route::HEALTH:
        respondJson(http::status::ok, R"({"status":"ok"})");
        break;
      case Route::READY: {
        // A writer opens its collections before it listens.
        std::string pending;
        if (node_.isDraining()) pending = "shutting down";
        if (auto follower = node_.getFollower(); !pending.empty() || (follower && !follower->ready(pending))) {
          OverlayJsonBuilder json;
          json.string("status", "not ready");
          // A follower's reason can name a collection that is catching up.
          if (role_ != ListenerRole::SEARCH) json.string("reason", pending);
          respondJson(http::status::service_unavailable, json.finish());
        } else {
          respondJson(http::status::ok, R"({"status":"ready"})");
        }
        break;
      }
      case Route::COLLECTION_LIST:
        handleCollectionList();
        break;
      case Route::COLLECTION_CREATE:
        handleCollectionCreate(std::move(req.body()));
        break;
      case Route::COLLECTION_RENAME: handleCollectionNames<false>(std::move(req.body())); break;
      case Route::COLLECTION_SWAP: handleCollectionNames<true>(std::move(req.body())); break;
      case Route::COLLECTION_SPLIT: handleCollectionSplit(std::move(req.body())); break;
      case Route::COLLECTION_DELETE:
        handleCollectionDelete(req.body());
        break;
      case Route::SEARCH: {
        if (req.method() == http::verb::get && !req.body().empty()) {
          respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST,
                                     "GET _search does not accept a request body; use POST"));
          return;
        }
        SearchUrlOverlay overlay;
        std::string overlayErr;
        if (!parseSearchUrlOverlay(params, overlay, overlayErr)) {
          respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST, overlayErr));
          return;
        }
        auto format = HttpSearchFormat::ENVELOPE;
        docsSource_ = false;
        if (const std::string* s = findParam(params, "source")) {
          if (*s != "true" && *s != "false") {
            respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST, "source must be true or false"));
            return;
          }
          docsSource_ = *s == "true";
        }
        if (const std::string* f = findParam(params, "format")) {
          if (*f == "docs") {
            format = HttpSearchFormat::DOCS;
          } else {
            respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST,
                                       "unknown format '" + *f + "' (valid: docs)"));
            return;
          }
        }
        if (const std::string* explain = findParam(params, "explain")) {
          if (*explain != "request" && *explain != "resolved") {
            respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST,
                                       "unknown explain mode '" + *explain + "' (valid: request, resolved)"));
            return;
          }
          if (format != HttpSearchFormat::ENVELOPE) {
            respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST,
                                       "format=docs cannot be combined with explain"));
            return;
          }
          handleExplain(req.body(), coll, overlay, *explain);
        } else {
          if (docsSource_ && format != HttpSearchFormat::DOCS) {
            respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST, "source=true requires format=docs"));
            return;
          }
          handleSearch(req.body(), coll, format, overlay);
        }
        break;
      }
      case Route::UPDATE:
        handleUpdate(std::move(req.body()), coll, updateUrl_);
        break;
      case Route::DOC:
        if (req.method() == http::verb::delete_) handleDeleteIds({}, coll, &match.file);
        else handleGet({}, coll, &match.file, params);
        break;
      case Route::MGET: handleGet(req.body(), coll, nullptr, params); break;
      case Route::DELETE_IDS: handleDeleteIds(req.body(), coll, nullptr); break;
      case Route::STATS:
      case Route::METRICS: {
        // /metrics is the Prometheus scrape of the node: the same stats, with
        // the collections and system sections on unless the URL turns them off.
        bool scrape = match.route == Route::METRICS;
        api::StatsRequest stats;
        stats.collections = stats.system = scrape;
        std::string err;
        const std::string* format = findParam(params, "format");
        if (format && *format != "json" && *format != "prometheus") {
          err = "invalid URL parameter 'format': expected json or prometheus, got '" + *format + "'";
        }
        if (!err.empty() ||
            !parseBoolParam(params, "segments", stats.segments, err) ||
            !parseBoolParam(params, "collections", stats.collections, err) ||
            !parseBoolParam(params, "files", stats.files, err) ||
            !parseBoolParam(params, "system", stats.system, err) ||
            !parseBoolParam(params, "host", stats.host, err) ||
            !parseBoolParam(params, "field_bytes", stats.field_bytes, err) ||
            !parseBoolParam(params, "columns", stats.columns, err)) {
          respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST, err));
          return;
        }
        // /_stats covers every tenant; a tenant route or a collection is scoped.
        stats.collection = coll;
        if (match.tenantRoute || !coll.empty()) stats.tenant = tenant_;
        handleStats(stats, format ? *format == "prometheus" : scrape);
        break;
      }
      case Route::SCHEMA: {
        // Writes are POST; the operation is the visible, typeable ?mode= param,
        // never an invisible HTTP verb.  mode=set (the default, and curl's
        // zero-flag path) sets each named definition exactly; the destructive
        // mode=replace_all must be typed.  PUT/PATCH are reserved.
        if (req.method() == http::verb::get) {
          const auto* view = findParam(params, "view");
          if (view && *view != "authored" && *view != "resolved") {
            respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST,
                "unknown schema view '" + *view + "' (valid: authored, resolved)"));
            return;
          }
          handleSchemaGet(coll, view && *view == "resolved");
          break;
        }
        auto mode = luxir::api::SchemaRequest_::Mode::SET;
        if (const std::string* m = findParam(params, "mode")) {
          if (*m == "replace_all") {
            mode = luxir::api::SchemaRequest_::Mode::REPLACE_ALL;
          } else if (*m != "set") {
            respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST,
                                       "unknown mode '" + *m + "' (valid: set, replace_all)"));
            return;
          }
        }
        std::optional<uint64_t> expectedGeneration;
        if (const std::string* generation = findParam(params, "expected_generation")) {
          uint64_t value = 0;
          const char* last = generation->data() + generation->size();
          auto [end, error] = std::from_chars(generation->data(), last, value);
          if (error != std::errc{} || end != last) {
            respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST, "expected_generation must be an unsigned integer"));
            return;
          }
          expectedGeneration = value;
        }
        handleSchemaSet(std::move(req.body()), coll, mode, expectedGeneration);
        break;
      }
      case Route::PLUGIN:
        handlePluginRoute(*pluginRoute, req, target);
        break;
      case Route::NONE:
        break;
    }
  }

  // A plugin route runs its handler where the route asks (HttpRouteExecutor),
  // then answers on the connection's executor: the handler's body, or the
  // search it asked for (which runs where any search does).
  void handlePluginRoute(const HttpRoute& route, http::request<http::string_body>& req, std::string_view target) {
    struct Call {
      std::string method;
      std::string path;
      std::string body;
      std::vector<std::pair<std::string, std::string>> pathParams;
      std::vector<std::pair<std::string, std::string>> queryParams;
      HttpPluginResponse response;
      std::optional<ErrorInfo> failure;
    };
    auto call = std::make_shared<Call>();
    call->method = std::string(http::to_string(req.method()));
    call->path = std::string(target);
    call->body = std::move(req.body());
    call->pathParams = route_.plugin->params;
    for (const auto& param : urlParams_) call->queryParams.emplace_back(param.key, param.value);
    auto run = [&node = node_, &route, call, tenant = tenant_] {
      try {
        HttpPluginRequest request{node, call->method, call->path, tenant, call->body,
                                  call->pathParams, call->queryParams};
        route.handler(request, call->response);
      } catch (const std::exception& e) {
        call->failure = classifyException(e, ErrorKind::INTERNAL);
      } catch (...) {
        call->failure = ErrorInfo::of(ErrorKind::INTERNAL, "plugin route handler failed: unknown exception");
      }
    };
    auto answer = [self = shared_from_this(), call] {
      if (call->failure) {
        self->respondError(*call->failure);
      } else if (call->response.searchBody) {
        // A search with default URL options: the request's own URL
        // parameters belong to the plugin, not to the search.
        self->handleSearch(*call->response.searchBody, call->response.searchCollection,
                           HttpSearchFormat::ENVELOPE, SearchUrlOverlay{});
      } else {
        self->respondSimple((http::status)call->response.status, call->response.contentType,
                            std::move(call->response.body));
      }
    };
    if (route.executor == HttpRouteExecutor::IO) {
      run();
      answer();
      return;
    }
    auto offIo = [self = shared_from_this(), shardPin = makeShardPin(), run, answer] {
      run();
      self->post([shardPin, answer] { answer(); });
    };
    if (route.executor == HttpRouteExecutor::CONTROL) {
      enqueue(node_.getPluginControlExecutor(), std::move(offIo));
    } else {
      enqueue(node_.getTaskArena(), std::move(offIo));
    }
  }

  static void setCollectionTarget(std::string_view& collection,
                                  std::string_view coll,
                                  std::pmr::memory_resource& resource) {
    collection = luxir::api::build::arenaStr(resource, coll);
  }

  // Fill state.proto with the EFFECTIVE request: the parsed body (either dialect
  // form) with the path-derived collection applied (overwrites a body-supplied one).
  // Throws with a client-facing message on malformed input.
  static void parseEffectiveRequest(const std::string& body, const std::string& coll,
                                    const SearchUrlOverlay& overlay,
                                    HttpSearchRequestState& state) {
    // SearchRequest's readers copy strings (including overlay strings) into
    // resource. That arena follows the request through async search/reply.
    parseQueryRequest(body.empty() ? "{}" : std::string_view(body), state.proto, state.resource);
    if (overlay.hasTopDocs && !state.proto.ops.empty()) {
      const auto* q = state.proto.ops.find("q");
      if (q == nullptr || std::get_if<luxir::api::TopDocs>(&(**q).kind) == nullptr) {
        throw RequestError(
            "URL TopDocs parameters target ops.q, but the request body has no top_docs op named 'q'");
      }
    }
    if (!overlay.empty) {
      overlayQueryRequest(overlay.json, state.proto, state.resource);
    }
    setCollectionTarget(state.proto.collection, coll, state.resource);
  }

  // ?explain=request only parses and serializes the canonical request body.
  // ?explain=resolved adds an envelope with binding notes from preparation;
  // its request member preserves field spellings and can be posted back.
  void handleExplain(const std::string& body, const std::string& coll,
                     const SearchUrlOverlay& overlay, std::string_view mode) {
    HttpSearchRequestState state;
    std::string out;
    try {
      parseEffectiveRequest(body, coll, overlay, state);
      requestId_ = std::string(state.proto.request_id);
      // Mirrors the URL-param check in route(): the docs format can also be
      // selected in the body, and it composes with explain no better.
      if (state.proto.response_format == luxir::api::ResponseFormat::DOCS) {
        respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST,
                                   "format=docs cannot be combined with explain"));
        return;
      }
      if (mode == "resolved") {
        auto explained = node_.getSearchEngine().explain(state.proto, tenant_);
        api::Val value;
        std::vector<std::string_view> views(explained.notes.begin(), explained.notes.end());
        value.kind.emplace<api::ArrStr>().v = views;
        std::string targets;
        if (!api::write_json(value, targets)) {
          throw ApiError(ErrorKind::INTERNAL, "internal", "failed to serialize resolved fields");
        }
        out = "{\"request\":" + explained.request + ",\"resolved_fields\":" + targets + "}";
      } else if (!luxir::api::write_json(state.proto, out)) {
        throw ApiError(ErrorKind::INTERNAL, "internal", "failed to serialize request");
      }
    } catch (const std::exception& e) {
      respondException(e, ErrorKind::INVALID_REQUEST);
      return;
    }
    respondJson(http::status::ok, std::move(out));
  }

  bool docsSource_ = false;  // ?source=true of the request being routed

  void handleSearch(const std::string& body, const std::string& coll, HttpSearchFormat format,
                    const SearchUrlOverlay& overlay) {
    std::unique_ptr<google::protobuf::Arena, decltype(&releaseArena)> ownedArena(createArena(), releaseArena);
    auto* arena = ownedArena.get();
    auto requestState = std::make_unique<HttpSearchRequestState>();
    try {
      parseEffectiveRequest(body, coll, overlay, *requestState);
    } catch (const std::exception& e) {
      respondException(e, ErrorKind::INVALID_REQUEST);
      return;
    }
    requestId_ = std::string(requestState->proto.request_id);
    // The URL param is an alias for the request-level proto field (for clients
    // that cannot set query params).  The param cannot express an explicit
    // envelope, so either source selecting DOCS wins - no conflict exists.
    if (requestState->proto.response_format == luxir::api::ResponseFormat::DOCS) {
      format = HttpSearchFormat::DOCS;
    }
    // Docs is a pipeline format, so pretty does not apply to it.
    if (format == HttpSearchFormat::DOCS) pretty_ = false;

    auto& engine = node_.getSearchEngine();
    auto* sreq = luxir::arenaCreate<HttpSearchRequest>(
        *arena, engine, std::move(requestState), shared_from_this(), *arena, requestStart_);
    sreq->control.setStopToken(waitCancellation.get_token());
    sreq->format = format;
    sreq->requireSource = docsSource_;
    sreq->docsState.sourceOnly = docsSource_;
    sreq->docsState.requestId = sreq->proto.request_id;
    // Pin the io_context: shutdown drains until this query finishes, and the
    // context survives the request's teardown on the task-arena thread.
    sreq->shardPin = makeShardPin();
    sreq->tenant = tenant_;
    sreq->transport = InflightTransport::HTTP;

    // Route by max_parallel: the default (0) starts a cheap query here on the
    // shard thread and publishes segment shares to the task arena only once
    // it has run inline for a grain; one that is not known to be cheap waits
    // for a worker (SearchScheduler).  -1 also starts here and publishes every
    // sibling; -2 stays serial here.  1 moves the synchronous engine.submit()
    // off this thread so this io thread is not occupied for the query's
    // duration; reply() then posts results back here.
    // Nothing reads the socket while the search runs: a client that resets the
    // connection must still stop its search (and any min_commit wait). The
    // response's end stops the watch (respondSimple, finishResponse).
    watchWaitDisconnect();
    ownedArena.release();  // dispatch owns completion and cleanup, including a scheduling failure
    engine.dispatch(*sreq, sreq->proto.max_parallel, SearchEngine::Receiver::MAY_EXECUTE_CHEAP);
  }

  // GET _doc/{id} (pathId set; ?fields=a,b, ?min_commit) or POST _mget (a GetRequest body):
  // answered by a search, in the search response shape (?format=docs as for
  // _search).
  void handleGet(std::string_view body, const std::string& coll, const std::string* pathId,
                 const std::vector<UrlParam>& params) {
    auto format = HttpSearchFormat::ENVELOPE;
    if (const std::string* f = findParam(params, "format")) {
      if (*f != "docs") {
        respondError(ErrorInfo::of(ErrorKind::INVALID_REQUEST, "unknown format '" + *f + "' (valid: docs)"));
        return;
      }
      format = HttpSearchFormat::DOCS;
    }
    std::string search;
    try {
      std::pmr::monotonic_buffer_resource mr;
      api::GetRequest get;
      std::vector<std::string_view> fields;
      std::string_view id = pathId ? std::string_view(*pathId) : std::string_view();
      if (pathId) {
        get.ids = {&id, 1};
        get.request_id = requestId_;
        if (const std::string* token = findParam(params, "min_commit")) get.min_commit = *token;
        if (const std::string* timeout = findParam(params, "min_commit_timeout_ms")) {
          uint64_t ms = 0;
          auto [end, error] = std::from_chars(timeout->data(), timeout->data() + timeout->size(), ms);
          if (error != std::errc() || end != timeout->data() + timeout->size()) {
            throw RequestError("invalid min_commit_timeout_ms");
          }
          get.min_commit_timeout_ms = ms;
        }
        if (const std::string* list = findParam(params, "fields")) {
          for (auto part : std::views::split(std::string_view(*list), ',')) {
            if (!part.empty()) fields.emplace_back(part.begin(), part.end());
          }
          get.fields = fields;
        }
      } else {
        std::string err;
        if (!api::read_json(get, body.empty() ? std::string_view("{}") : body, mr, &err)) throw RequestError(err);
      }
      api::SearchRequest proto;
      getAsSearch(get, proto, mr);
      if (!api::write_json(proto, search)) throw ApiError(ErrorKind::INTERNAL, "internal", "failed to serialize request");
    } catch (const std::exception& e) {
      respondException(e, ErrorKind::INVALID_REQUEST);
      return;
    }
    handleSearch(search, coll, format, SearchUrlOverlay{});
  }

  // DELETE _doc/{id} (pathId set) or POST _delete (a DeleteRequest body): an
  // update with only delete_ids, with the /update URL options (?commit=true).
  void handleDeleteIds(std::string_view body, const std::string& coll, const std::string* pathId) {
    std::string update;
    try {
      std::pmr::monotonic_buffer_resource mr;
      api::DeleteRequest del;
      std::string_view id = pathId ? std::string_view(*pathId) : std::string_view();
      if (pathId) {
        del.ids = {&id, 1};
        del.request_id = requestId_;
      } else {
        std::string err;
        if (!api::read_json(del, body.empty() ? std::string_view("{}") : body, mr, &err)) throw RequestError(err);
      }
      api::UpdateRequest proto;
      deleteAsUpdate(del, proto);
      if (!api::write_json(proto, update)) throw ApiError(ErrorKind::INTERNAL, "internal", "failed to serialize request");
    } catch (const std::exception& e) {
      respondException(e, ErrorKind::INVALID_REQUEST);
      return;
    }
    handleUpdate(std::move(update), coll, updateUrl_);
  }

  // Decodes and normalizes a buffered /update body.  Runs on the index arena,
  // as an NDJSON batch's decode does: a large JSON body (vectors especially)
  // must not occupy the connection's I/O shard, which serves every other
  // connection assigned to it, nor a search worker.
  static void prepareBufferedUpdate(HttpUpdateState& state, std::string_view coll, const UpdateUrlParams& url) {
    std::string err;
    if (!luxir::api::read_json(state.proto, state.body, state.resource, &err)) {
      throw RequestError(err.empty() ? "malformed update request" : err, "invalid_json");
    }
    setCollectionTarget(state.proto.collection, coll, state.resource);
    // Same unit rule as streaming groups: a body that sets either field-map knob
    // owns the pair; otherwise the URL-param default applies.
    if (state.proto.field_map.empty() && !state.proto.drop_unmapped &&
        (!url.fieldMap.empty() || url.dropUnmapped)) {
      copyFieldMap(state.proto, url.fieldMap, state.resource);
      state.proto.drop_unmapped = url.dropUnmapped;
    }
    applyUrlSourceFilter(state.proto, url, state.resource);
    // ?commit=true is a publication guarantee, as at NDJSON EOF: the request
    // commits before responding.  The body's other commit options survive.
    if (url.commit) {
      if (!state.proto.commit) state.proto.commit.emplace();
      state.proto.commit->commit_within_ms = 0;
      if (!url.waitForReplicas.empty()) state.proto.commit->wait_for_replicas = replicaRequirement(url.waitForReplicas);
    }
    // These also modify a commit that only the body asks for.
    if (auto& commit = state.proto.commit) {
      if (url.waitForReplicasTimeoutMs) commit->wait_for_replicas_timeout_ms = url.waitForReplicasTimeoutMs;
      if (url.waitForBucket) commit->wait_for_bucket = *url.waitForBucket;
      if (url.waitForBucketTimeoutMs) commit->wait_for_bucket_timeout_ms = url.waitForBucketTimeoutMs;
    }
  }

  class BufferedUpdate final : public ProtoUpdateMessage {
    std::shared_ptr<HttpSession> session;
    std::shared_ptr<HttpUpdateState> state;
    std::shared_ptr<ShardPin> pin;
    const std::chrono::steady_clock::time_point startTime;
    // Reserved before submission: the completion reaches the shard even when
    // the engine runs out of memory.
    ReservedHandlerAllocator<> completionAllocator;
  public:
    BufferedUpdate(std::shared_ptr<HttpSession> session, std::shared_ptr<HttpUpdateState> state, std::shared_ptr<ShardPin> pin,
                   std::chrono::steady_clock::time_point startTime)
        : ProtoUpdateMessage(&state->proto), session(std::move(session)), state(std::move(state)), pin(std::move(pin)),
          startTime(startTime) {
    }

    void prepare(IndexWriter& iw) override { captureRawDocs(iw.getSchema()->source.enabled); }

    void captureRawDocs(bool keepSource) {
      // Decoded values live in the arena. Keep the body only when we have
      // one original JSON span for every decoded document.
      if (keepSource && !state->proto.docs.empty() &&
          source::findUpdateDocSpans(state->body, state->rawDocs) && state->rawDocs.size() == state->proto.docs.size()) {
        rawDocs = state->rawDocs;
      } else {
        state->rawDocs.clear();
        std::string{}.swap(state->body);
      }
    }

    void done(IndexWriter&) noexcept override {
      auto target = session;
      auto guard = pin;
      auto start = startTime;
      auto allocator = completionAllocator;
      std::shared_ptr<Completion> completed;
      std::exception_ptr failure;
      try {
        Signal::emit("httpUpdateCompletion");
        completed = takeCompletion(session->node_);
      } catch (...) { failure = std::current_exception(); }
      delete this;
      // A replica wait watches the socket for a client disconnect, which is
      // shard work, so the wait starts there (as for a streaming batch).
      try {
        target->postCompletion(allocator, [target, guard, allocator, completed, failure, start] {
          if (failure) std::rethrow_exception(failure);
          if (completed->wait) target->watchWaitDisconnect();
          // The reservation came back when this handler started.
          completed->await(target->node_, [target, guard, allocator, start](auto result) {
            target->postCompletion(allocator, [target, guard, result, start] {
              std::string out;
              if (result->response.status == api::UpdateResponse_::Status::ERROR)
                target->metricError(ProtoUpdateMessage::failureKind(result->response));
              result->response.took_us = microsSince(start);
              if (!api::write_json(result->response, out)) throw std::runtime_error("failed to serialize update response");
              target->respondJson(http::status::ok, std::move(out));
            });
          }, target->waitCancellation.get_token());
        });
      } catch (...) { LOG_ERROR("Buffered update completion handoff failed"); }
    }
  };

  // Index arena: hands a decoded buffered update to its collection's writer.
  static void submitBufferedUpdate(const std::shared_ptr<HttpSession>& self, std::shared_ptr<HttpUpdateState> state,
                                   const std::string& tenant, const std::shared_ptr<ShardPin>& shardPin,
                                   std::chrono::steady_clock::time_point startTime) {
    ErrorKind fallback = ErrorKind::INVALID_REQUEST;  // the message validates its commit params
    try {
      if (const auto& commit = state->proto.commit) self->node_.getCommitWaits().validate(CommitWaits::Options::from(*commit));
      auto ticket = std::move(state->admission);
      auto message = std::make_unique<BufferedUpdate>(self, std::move(state), shardPin, startTime);
      message->admission = std::move(ticket);
      fallback = ErrorKind::INTERNAL;
      submitUpdateMessage(self->node_, tenant, std::move(message), InflightTransport::HTTP);
    } catch (...) {
      auto failure = currentExceptionInfo(fallback);
      self->post([self, shardPin, failure] { self->respondError(failure); });
    }
  }

  // task_arena::enqueue runs a const functor; the slot lets it hand its
  // reference on, so the body is not pinned by a finished task.
  struct UpdateStateSlot {
    mutable std::shared_ptr<HttpUpdateState> state;
  };

  void handleUpdate(std::string body, const std::string& coll,
                    const UpdateUrlParams& url) {
    // Node-wide admission before anything is decoded: past it the client
    // gets 429 with Retry-After, and the body is dropped here.
    auto ticket = node_.getUpdateAdmission().tryAdmit((int64_t)body.size());
    if (!ticket) {
      respondError({ErrorKind::RESOURCE_EXHAUSTED, kTooManyUpdates,
                    "the node has too many updates in flight; retry later"});
      return;
    }
    auto state = std::make_shared<HttpUpdateState>();
    state->admission = std::move(*ticket);
    state->body = std::move(body);
    auto shardPin = makeShardPin();
    try {
      enqueue(node_.getIndexArena(), [self = shared_from_this(), slot = UpdateStateSlot{std::move(state)}, coll, url,
                                    tenant = tenant_, shardPin, startTime = requestStart_] {
        auto state = std::move(slot.state);
        std::optional<ErrorInfo> failure;
        try {
          prepareBufferedUpdate(*state, coll, url);
        } catch (const std::exception& e) {
          failure = classifyException(e, ErrorKind::INVALID_REQUEST);
        } catch (...) {
          failure = currentExceptionInfo(ErrorKind::INTERNAL);
        }
        if (failure) {
          self->post([self, shardPin, failure = std::move(*failure)] { self->respondError(failure); });
          return;
        }
        // The decoded request_id names the request in an error response.  This
        // post precedes the submission, so it reaches the shard before any
        // completion does.
        self->post([self, shardPin, id = std::string(state->proto.request_id)]() mutable {
          self->requestId_ = std::move(id);
        });
        submitBufferedUpdate(self, std::move(state), tenant, shardPin, startTime);
      });
    } catch (const std::exception& e) {
      respondException(e, ErrorKind::INTERNAL);
    }
  }

  // Names only - /_stats carries the detail.  Pretty-printed like the other
  // for-humans admin reads.  A pure in-memory snapshot, so it runs inline on
  // the io thread.
  void handleCollectionList() {
    std::string out;
    std::optional<ErrorInfo> failure;
    try {
      auto entries = node_.collectionEntries(tenant_);
      std::vector<std::string_view> names;
      for (const auto& entry : entries) names.push_back(entry.id.name);
      luxir::api::ListCollectionsResponse response;
      response.collections = names;
      if (!luxir::api::write_json(response, out)) {
        throw std::runtime_error("failed to serialize list collections response");
      }
    } catch (const std::exception& e) {
      failure = classifyException(e, ErrorKind::INTERNAL);
    }
    if (failure) respondError(*failure);
    else respondJson(http::status::ok, std::move(out));
  }

  // Tenants that own a registered collection, not leftover directories.
  void handleTenantList() {
    std::string out;
    auto tenants = node_.tenants();
    std::vector<std::string_view> names(tenants.begin(), tenants.end());
    luxir::api::ListTenantsResponse response;
    response.tenants = names;
    if (!luxir::api::write_json(response, out)) {
      respondError(ErrorInfo::of(ErrorKind::INTERNAL, "failed to serialize list tenants response"));
      return;
    }
    respondJson(http::status::ok, std::move(out));
  }

  // An administration body may repeat the route's tenant, never name another.
  CollectionId adminTarget(std::string_view bodyTenant, std::string_view name) const {
    if (!bodyTenant.empty() && bodyTenant != tenant_) {
      throw RequestError("tenant '" + std::string(bodyTenant) + "' belongs in a /tenants/" + std::string(bodyTenant) + " route");
    }
    return {tenant_, std::string(name)};
  }

  void handleCollectionCreate(std::string body) {
    struct State {
      std::string body;
      std::pmr::monotonic_buffer_resource resource;
      luxir::api::CreateCollectionRequest request;  // embedded schema can borrow body
    };
    auto state = std::make_shared<State>();
    state->body = std::move(body);
    try {
      std::string err;
      if (!luxir::api::read_json(state->request, state->body, state->resource, &err)) {
        throw RequestError(err.empty() ? "malformed create collection request" : err, "invalid_json");
      }
    } catch (const std::exception& e) {
      respondException(e, ErrorKind::INVALID_REQUEST);
      return;
    }
    CollectionId id;
    std::optional<PublicationWait> wait;
    try {
      id = adminTarget(state->request.tenant, state->request.name);
      wait = publicationWait(CommitWaits::Options::from(state->request));
    } catch (const std::exception& e) { respondException(e, ErrorKind::INVALID_REQUEST); return; }

    auto shardPin = makeShardPin();
    enqueue(node_.getControlExecutor(), [self = shared_from_this(), state, id, shardPin, wait] {
      try {
        auto created = self->node_.createCollection(id,
            state->request.schema ? &*state->request.schema : nullptr);
        auto commit = created->getShard()->requireIndexWriter()->initialCommit();
        self->respondPublished(shardPin, id, commit, wait, ReplicationSource::Members::SUBSCRIBED,
            [state, token = commit.token()](const CommitWaits::PublicationResult& result) {
              luxir::api::CreateCollectionResponse response{token, state->request.name, result.replicas, result.bucket};
              std::string out;
              if (!luxir::api::write_json(response, out)) throw std::runtime_error("failed to serialize create collection response");
              return out;
            });
      } catch (const std::exception& e) {
        self->finishPublication(shardPin, wait.has_value(), classifyException(e, ErrorKind::INTERNAL));
      }
    });
  }

  // URL parameters override the body. Arm disconnect detection on the I/O thread.
  struct PublicationWait {
    CommitWaits::Options options;
    std::stop_token stop;
  };
  std::optional<PublicationWait> publicationWait(CommitWaits::Options options) {
    if (auto text = findParam(urlParams_, "wait_for_replicas")) options.replicas = replicaRequirement(*text);
    if (auto text = findParam(urlParams_, "wait_for_replicas_timeout_ms")) options.replicasTimeout = replicationNumber(*text);
    std::string error;
    if (!parseBoolParam(urlParams_, "wait_for_bucket", options.bucket, error)) throw RequestError(error);
    if (auto text = findParam(urlParams_, "wait_for_bucket_timeout_ms")) options.bucketTimeout = replicationNumber(*text);
    node_.getCommitWaits().validate(options);
    if (!options) return std::nullopt;
    watchWaitDisconnect();
    return PublicationWait{std::move(options), waitCancellation.get_token()};
  }

  void respondPublished(std::shared_ptr<ShardPin> pin, CollectionId id, const CommitId& commit,
                        const std::optional<PublicationWait>& wait, ReplicationSource::Members members,
                        std::function<std::string(const CommitWaits::PublicationResult&)> render) {
    // The answer renders on the shard, posted with storage reserved now, so
    // a satisfied wait reaches the client even when the heap is exhausted.
    ReservedHandlerAllocator<> allocator;
    auto renderer = std::make_shared<decltype(render)>(std::move(render));
    auto respond = [self = shared_from_this(), pin, renderer, allocator, waiting = wait.has_value()]
                   (CommitWaits::PublicationResult publication) {
      self->postCompletion(allocator, [self, pin, renderer, waiting, publication] {
        if (waiting) self->stopWaitDisconnect();
        self->respondJson(http::status::ok, (*renderer)(publication));
      });
    };
    if (!wait) { respond({}); return; }
    auto& waits = node_.getCommitWaits();
    waits.awaitPublication(waits.preparePublication(std::move(id), commit, wait->options, members),
        wait->stop, std::move(respond));
  }

  void finishPublication(std::shared_ptr<ShardPin> pin, bool waiting, std::variant<std::string, ErrorInfo> result) {
    post([self = shared_from_this(), pin, waiting, result = std::move(result)]() mutable {
      if (waiting) self->stopWaitDisconnect();
      if (auto* body = std::get_if<std::string>(&result)) self->respondJson(http::status::ok, std::move(*body));
      else self->respondError(std::get<ErrorInfo>(result));
    });
  }

  void handleCollectionDelete(const std::string& body) {
    struct State {
      std::pmr::monotonic_buffer_resource resource;
      luxir::api::DeleteCollectionRequest request;
    };
    auto state = std::make_shared<State>();
    try {
      std::string err;
      if (!luxir::api::read_json(state->request, body, state->resource, &err)) {
        throw RequestError(err.empty() ? "malformed delete collection request" : err, "invalid_json");
      }
    } catch (const std::exception& e) {
      respondException(e, ErrorKind::INVALID_REQUEST);
      return;
    }
    CollectionId id;
    try { id = adminTarget(state->request.tenant, state->request.name); }
    catch (const std::exception& e) { respondException(e, ErrorKind::INVALID_REQUEST); return; }

    auto shardPin = makeShardPin();
    enqueue(node_.getControlExecutor(), [self = shared_from_this(), state, id, shardPin] {
      std::string out;
      std::optional<ErrorInfo> failure;
      try {
        self->node_.deleteCollection(id);
        luxir::api::DeleteCollectionResponse response;
        response.name = state->request.name;
        if (!luxir::api::write_json(response, out)) {
          throw std::runtime_error("failed to serialize delete collection response");
        }
      } catch (const std::exception& e) {
        failure = classifyException(e, ErrorKind::INTERNAL);
      }

      self->post([self, shardPin, failure = std::move(failure), body = std::move(out)]() mutable {
            if (failure) self->respondError(*failure);
            else self->respondJson(http::status::ok, std::move(body));
          });
    });
  }

  template <bool Swap>
  void handleCollectionNames(std::string body) {
    using Request = std::conditional_t<Swap, api::SwapCollectionsRequest, api::RenameCollectionRequest>;
    using Response = std::conditional_t<Swap, api::SwapCollectionsResponse, api::RenameCollectionResponse>;
    struct State {
      std::string body;
      std::pmr::monotonic_buffer_resource resource;
      Request request;
    };
    auto state = std::make_shared<State>();
    state->body = std::move(body);
    CollectionId first, second;
    try {
      std::string error;
      if (!api::read_json(state->request, state->body, state->resource, &error)) throw RequestError(error, "invalid_json");
      auto& req = state->request;
      if constexpr (Swap) { first = adminTarget(req.tenant, req.a); second = adminTarget(req.tenant, req.b); }
      else { first = adminTarget(req.tenant, req.from); second = adminTarget(req.tenant, req.to); }
    } catch (const std::exception& e) { respondException(e, ErrorKind::INVALID_REQUEST); return; }
    auto pin = makeShardPin();
    enqueue(node_.getControlExecutor(), [self = shared_from_this(), state, first, second, pin] {
      std::string out;
      std::optional<ErrorInfo> failure;
      try {
        if constexpr (Swap) self->node_.swapCollections(first, second, state->request.allow_different_settings);
        else self->node_.renameCollection(first, second);
        Response response{first.name, second.name};
        if (!api::write_json(response, out)) throw std::runtime_error("failed to serialize collection mapping response");
      } catch (const std::exception& e) { failure = classifyException(e, ErrorKind::INTERNAL); }
      self->post([self, pin, failure = std::move(failure), body = std::move(out)]() mutable {
        if (failure) self->respondError(*failure);
        else self->respondJson(http::status::ok, std::move(body));
      });
    });
  }

  void handleCollectionSplit(std::string body) {
    struct State {
      std::string body;
      std::string tenant;
      std::pmr::monotonic_buffer_resource resource;
      api::SplitCollectionRequest request;
    };
    auto state = std::make_shared<State>();
    state->body = std::move(body);
    try {
      std::string error;
      if (!api::read_json(state->request, state->body, state->resource, &error)) throw RequestError(error, "invalid_json");
      state->tenant = adminTarget(state->request.tenant, state->request.from).tenant;
      state->request.tenant = state->tenant;
    } catch (const std::exception& e) { respondException(e, ErrorKind::INVALID_REQUEST); return; }
    auto pin = makeShardPin();
    enqueue(node_.getControlExecutor(), [self = shared_from_this(), state, pin] {
      std::string out;
      std::optional<ErrorInfo> failure;
      try {
        std::pmr::monotonic_buffer_resource arena;
        auto response = self->node_.splitCollection(state->request, arena);
        if (!api::write_json(response, out)) throw std::runtime_error("failed to serialize split response");
      } catch (const std::exception& e) { failure = classifyException(e, ErrorKind::INTERNAL); }
      self->post([self, pin, failure = std::move(failure), body = std::move(out)]() mutable {
        if (failure) self->respondError(*failure);
        else self->respondJson(http::status::ok, std::move(body));
      });
    });
  }

  // ---- /_schema -------------------------------------------------------------
  // The schema JSON is a for-humans surface (it gets pasted into forums and
  // docs), so responses default to pretty.  GET output is a valid write body:
  // both directions speak the authored source form (Schema::toProto), and
  // POSTing a GET body back is a no-op under either mode.

  static std::string renderSchemaBody(Schema& schema) {
    std::pmr::monotonic_buffer_resource arena;
    luxir::api::SchemaDef def;
    schema.toProto(&def, arena);
    std::string compact;
    if (!luxir::api::write_json(def, compact)) {
      throw std::runtime_error("failed to serialize schema");
    }
    return compact;
  }

  void handleSchemaGet(const std::string& coll, bool resolved) {
    if (resolved) {
      auto shardPin = makeShardPin();
      enqueue(node_.getControlExecutor(), [self = shared_from_this(), coll, tenant = tenant_, shardPin] {
        std::string out;
        std::optional<ErrorInfo> failure;
        try {
          auto collection = self->node_.getCollection(LuxirNode::target(tenant, coll));
          out = collection->getReaderManager().resolvedSchema();
        } catch (const std::exception& e) {
          failure = classifyException(e, ErrorKind::INTERNAL);
        }
        self->post([self, shardPin, failure = std::move(failure), out = std::move(out)]() mutable {
                    if (failure) self->respondError(*failure);
                    else self->respondJson(http::status::ok, std::move(out));
                  });
      });
      return;
    }
    // Read-only: never creates the collection, and the schema is an atomic
    // load + pure render, so this runs inline on the io thread.
    std::string out;
    std::optional<ErrorInfo> failure;
    try {
      auto collection = node_.getCollection(LuxirNode::target(tenant_, coll));
      auto schema = collection->getSchema();
      out = renderSchemaBody(*schema);
    } catch (const std::exception& e) {
      failure = classifyException(e, ErrorKind::INTERNAL);
    }
    if (failure) respondError(*failure);
    else respondJson(http::status::ok, std::move(out));
  }

  static api::ReplicaRequirement replicaRequirement(std::string_view text) {
    api::ReplicaRequirement result;
    if (text == "all") result.kind = api::AllReplicas{};
    else {
      auto count = replicationNumber(text);
      if (count > UINT32_MAX) throw RequestError("wait_for_replicas count exceeds uint32");
      result.kind = (uint32_t)count;
    }
    return result;
  }

  static uint64_t replicationNumber(std::string_view text) {
    uint64_t result = 0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result);
    if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
      throw std::invalid_argument("expected an unsigned decimal integer");
    }
    return result;
  }

  void cancelReplicationWatch() {
    node_.getReplication().cancel(replicationWatch_);
    replicationWatch_ = 0;
    if (replicationTimer_) replicationTimer_->cancel();
  }

  void finishReplicationWatch(uint64_t epoch) {
    if (!replicationTimer_ || epoch != replicationWatchEpoch_) return;
    cancelReplicationWatch();
    replicationTimer_.reset();
    if (replicationStopped_) return;
    try {
      std::pmr::monotonic_buffer_resource arena;
      auto catalog = node_.getReplication().catalog(arena, replicationTenants_);
      std::string body;
      if (!api::write_json(catalog, body)) throw std::runtime_error("failed to serialize catalog");
      respondJson(http::status::ok, std::move(body));
    }
    catch (const std::exception& e) { respondException(e, ErrorKind::INTERNAL); }
  }

  void handleReplicationWatch() {
    try {
      // Complete watches well inside liveness, even with differently configured peers.
      auto maximum = node_.getConfig().replication.follower_timeout_ms / 3;
      uint64_t timeout = (uint64_t)maximum;
      std::string cursor, follower;
      replicationTenants_.clear();
      for (const auto& param : urlParams_) if (param.key == "tenant") {
        Collections::validateName(param.value, "tenant");
        replicationTenants_.push_back(param.value);
      }
      if (auto value = findParam(urlParams_, "since")) cursor = *value;
      if (auto value = findParam(urlParams_, "follower")) follower = *value;
      if (auto value = findParam(urlParams_, "timeout_ms")) timeout = replicationNumber(*value);
      timeout = std::min(timeout, (uint64_t)maximum);
      auto epoch = ++replicationWatchEpoch_;
      replicationTimer_.emplace(stream_.get_executor());
      replicationTimer_->expires_after(std::chrono::milliseconds(timeout));
      // A notification swapped out of the catalog can race cancel. Its work
      // guard keeps the executor alive, and queued completions own only a weak
      // session so they cannot strand a session on a stopped context.
      auto pin = makeShardPin();
      replicationWatch_ = node_.getReplication().watch(cursor, follower,
          [weak = weak_from_this(), executor = stream_.get_executor(), pin, epoch] {
            net::post(executor, [weak, pin, epoch] {
              if (auto session = weak.lock()) session->finishReplicationWatch(epoch);
            });
          }, replicationTenants_);
      replicationTimer_->async_wait(guarded([self = shared_from_this(), epoch](beast::error_code ec) {
        if (!ec) self->finishReplicationWatch(epoch);
      }));
      if (replicationWatch_) Signal::emit("replicationWatchParked", this);
    } catch (const std::exception& e) {
      cancelReplicationWatch();
      replicationTimer_.reset();
      respondException(e, ErrorKind::INVALID_REQUEST);
    }
  }

  // Observe socket failure while parked without consuming pipelined bytes.
  // FIN alone is a valid write-half-close, not proof the peer abandoned its
  // response. The cancellation slot belongs only to this readiness wait.
  void watchWaitDisconnect() {
    auto epoch = ++waitDisconnectEpoch_;
    waitDisconnect_.emit(net::cancellation_type::terminal);
    stream_.socket().async_wait(tcp::socket::wait_read,
        net::bind_cancellation_slot(waitDisconnect_.slot(), [weak = weak_from_this(), epoch](beast::error_code ec) {
          auto self = weak.lock();
          if (!self || epoch != self->waitDisconnectEpoch_ || ec == net::error::operation_aborted) return;
          beast::error_code availableError;
          auto bytes = self->stream_.socket().available(availableError);
          if (ec || availableError) { self->waitCancellation.request_stop(); return; }
          if (bytes == 0) {
            char byte;
            beast::error_code readError;
            self->stream_.socket().receive(net::buffer(&byte, 1), tcp::socket::message_peek, readError);
            if (readError && readError != net::error::eof) self->waitCancellation.request_stop();
          }
        }));
  }

  void stopWaitDisconnect() {
    ++waitDisconnectEpoch_;
    waitDisconnect_.emit(net::cancellation_type::terminal);
  }

  void handleReplicationInstalled(std::string body) {
    try {
      std::pmr::monotonic_buffer_resource arena;
      api::ReplicationInstalled request;
      if (!api::read_json(request, body, arena)) throw RequestError("expected follower, collection and commit");
      node_.getReplication().installed(request);
      respondJson(http::status::ok, R"({"installed":true})");
    } catch (const std::exception& e) { respondException(e, ErrorKind::INVALID_REQUEST); }
  }

  void abortReplicationTransfer(uint64_t epoch) {
    if (epoch != replicationTransferEpoch_) return;
    replicationStopped_ = true;
    Signal::emit("replicationTransferAborted");
    beast::error_code ec;
    stream_.socket().close(ec);
  }

  void startReplicationWrite(const ReplicationTransfer& transfer) {
    if (!transfer.file) return;
    // Bound the lifetime of a stalled client's InputFile, even when another
    // client keeps their shared pin alive. Ordinary writes are untimed.
    std::chrono::milliseconds timeout{60'000};
    Signal::emit("httpWriteIdleTimeout", &timeout);
    stream_.expires_after(timeout);
  }

  void finishReplicationWrite(const ReplicationTransfer& transfer, beast::error_code ec) {
    if (!transfer.file) return;
    // expires_after also sets the next read deadline. Clear both before the
    // connection can serve another request or wait for application work.
    stream_.expires_never();
    if (ec == beast::error::timeout) Signal::emit("httpWriteTimedOut");
  }

  void writeReplicationBody(const std::shared_ptr<ReplicationTransfer>& transfer) {
    if (replicationStopped_) return;
    if (transfer->cancellation.stop_requested()) { abortReplicationTransfer(replicationTransferEpoch_); return; }
    if (transfer->head || transfer->offset == transfer->end) {
      transfer->onDrop.reset();
      ++replicationTransferEpoch_;
      finishResponse();
      return;
    }
    size_t length = std::min((size_t)256 * 1024, transfer->end - transfer->offset);
    if (transfer->file && ReadAdvice::isDirect(*transfer->file)) {
      auto part = ReadPart::wholeFile(*transfer->file, PartKind::CONTROL);
      auto ahead = std::min((uint64_t)4 * length, part.whole().extent().length() - transfer->offset);
      ReadAdvice::direct(part.subrange(transfer->offset, ahead));
    }
    startReplicationWrite(*transfer);
    stream_.async_write_some(net::buffer(transfer->data.data() + transfer->offset, length),
        guarded([self = shared_from_this(), transfer](beast::error_code ec, size_t bytes) {
          self->finishReplicationWrite(*transfer, ec);
          if (ec) { self->abortReplicationTransfer(self->replicationTransferEpoch_); self->doClose(); return; }
          transfer->offset += bytes;
          auto time = std::chrono::steady_clock::now();
          if (transfer->pinned && transfer->file && bytes && time >= transfer->nextTouch) {
            if (!transfer->collection->getShard()->getSnapshots().touch(transfer->id, bytes != 0)) {
              self->abortReplicationTransfer(self->replicationTransferEpoch_);
              return;
            }
            auto interval = std::min((int64_t)1000, self->node_.getConfig().replication.pin_idle_timeout_ms / 2);
            transfer->nextTouch = time + std::chrono::milliseconds(interval);
          }
          self->writeReplicationBody(transfer);
        }));
  }

  // Malformed/unsupported ranges are ignored. Syntactically valid ranges that
  // select no bytes get 416. Saturating decimal parsing handles huge endpoints.
  static http::status replicationRange(std::string_view range, ReplicationTransfer& transfer) {
    if (!range.starts_with("bytes=")) return http::status::ok;
    range.remove_prefix(6);
    auto dash = range.find('-');
    if (dash == std::string_view::npos) return http::status::ok;
    auto first = range.substr(0, dash), last = range.substr(dash + 1);
    auto number = [](std::string_view value, uint64_t& result) {
      result = 0;
      if (value.empty()) return false;
      for (char c : value) {
        if (c < '0' || c > '9') return false;
        auto digit = (uint64_t)(c - '0');
        result = result > (UINT64_MAX - digit) / 10 ? UINT64_MAX : result * 10 + digit;
      }
      return true;
    };
    uint64_t start = 0, end = UINT64_MAX;
    if (first.empty()) {
      if (!number(last, end)) return http::status::ok;
      if (!end || !transfer.end) return http::status::range_not_satisfiable;
      transfer.offset = transfer.end - std::min((uint64_t)transfer.end, end);
    } else {
      if (!number(first, start) || (!last.empty() && !number(last, end)) || end < start) return http::status::ok;
      if (start >= transfer.end) return http::status::range_not_satisfiable;
      transfer.offset = (size_t)start;
      if (end < transfer.end) transfer.end = (size_t)end + 1;
    }
    return http::status::partial_content;
  }

  void handleReplicationFile(const std::string& coll, const std::string& name, std::string range, bool head) {
    CommitId id;
    std::optional<FileDescriptor> identity;
    bool json = false;
    try {
      if (!head) if (auto follower = findParam(urlParams_, "follower")) node_.getReplication().seen(*follower);
      if (!name.empty()) {
        // A commit names the pinned snapshot; otherwise size and xxh3 name the
        // file itself, served from whatever current or pinned snapshot holds it.
        auto token = findParam(urlParams_, "commit");
        auto size = findParam(urlParams_, "size");
        auto digest = findParam(urlParams_, "xxh3");
        if (!token && size && digest) identity = FileDescriptor{name, replicationNumber(*size), CommitSnapshot::parseDigest(*digest)};
        else id = CommitId::parse(token ? *token : "");
      } else if (auto format = findParam(urlParams_, "format")) {
        if (*format != "json") throw std::invalid_argument("snapshot format must be json");
        json = true;
      }
    } catch (const std::exception& e) { respondError(classifyException(e, ErrorKind::INVALID_REQUEST), requestId_, head); return; }
    auto shardPin = makeShardPin();
    enqueue(node_.getControlExecutor(), [self = shared_from_this(), coll, tenant = tenant_, name, id, identity, range, head, json, shardPin] {
      auto transfer = std::make_shared<ReplicationTransfer>();
      transfer->head = head;
      transfer->json = json;
      std::optional<ErrorInfo> failure;
      http::status status = http::status::ok;
      try {
        transfer->collection = self->node_.getCollection(LuxirNode::target(tenant, coll));
        auto& snapshots = transfer->collection->getShard()->getSnapshots();
        if (name.empty()) {
          auto snapshot = head ? snapshots.snapshot() : snapshots.acquire(&transfer->cancellation);
          transfer->manifest = snapshot->bytes;
          transfer->id = snapshot->id;
          if (json) {
            std::pmr::monotonic_buffer_resource arena;
            auto info = Manifest::decode(snapshot->bytes, arena);
            if (!api::write_json(info, transfer->rendered)) throw std::runtime_error("cannot render snapshot JSON");
            transfer->data = transfer->rendered;
          } else transfer->data = {(const char*)snapshot->bytes->data(), snapshot->bytes->size()};
        } else {
          if (identity) {
            transfer->file = snapshots.openFile(*identity);
          } else {
            transfer->id = id;
            transfer->pinned = true;
            transfer->file = snapshots.openFile(id, name, &transfer->cancellation);
          }
          Signal::emit("replicationFileOpening", &transfer->file);
          transfer->data = std::string_view(transfer->reads.scope.pin(
              ReadPart::wholeFile(*transfer->file, PartKind::CONTROL).whole()));
          Signal::emit(identity ? "replicationFileOpenedByIdentity" : "replicationFileOpened", &transfer->file);
        }
        transfer->end = transfer->data.size();
        if (!head && !range.empty() && !name.empty()) status = replicationRange(range, *transfer);
      } catch (...) { failure = currentExceptionInfo(ErrorKind::INTERNAL); }
      self->post([self, transfer, failure, status, shardPin] {
        if (self->replicationStopped_) return;
        if (failure) { self->respondError(*failure, self->requestId_, transfer->head); return; }
        if (transfer->cancellation.stop_requested()) { self->respondError(classifyException(SnapshotExpiredError(), ErrorKind::NOT_FOUND), self->requestId_, transfer->head); return; }
        auto epoch = ++self->replicationTransferEpoch_;
        transfer->onDrop.emplace(transfer->cancellation,
            [weak = self->weak_from_this(), executor = self->stream_.get_executor(), shardPin, epoch]() noexcept {
              try {
                net::post(executor, [weak, shardPin, epoch] {
                  if (auto session = weak.lock()) session->abortReplicationTransfer(epoch);
                });
              } catch (...) {
                LOG_WARN("Replication transfer cancellation post failed");
              }
            });
        auto& response = transfer->response;
        response.version(self->httpVersion_);
        response.result(status);
        response.keep_alive(self->keepAlive_);
        response.set(http::field::content_type, transfer->json ? "application/json" : "application/octet-stream");
        if (!transfer->id.incarnation.empty()) response.set("X-Luxir-Commit", transfer->id.token());
        response.set(http::field::accept_ranges, "bytes");
        if (status == http::status::range_not_satisfiable) {
          response.set(http::field::content_range, "bytes */" + std::to_string(transfer->data.size()));
          transfer->offset = transfer->end = 0;
        } else if (status == http::status::partial_content) {
          response.set(http::field::content_range, "bytes " + std::to_string(transfer->offset) + "-" +
              std::to_string(transfer->end - 1) + "/" + std::to_string(transfer->data.size()));
        }
        response.content_length(transfer->end - transfer->offset);
        transfer->serializer.emplace(response);
        self->startReplicationWrite(*transfer);
        self->outputStarted_ = true;
        http::async_write_header(self->stream_, *transfer->serializer,
            self->guarded([self, transfer](beast::error_code ec, size_t) {
              self->finishReplicationWrite(*transfer, ec);
              if (ec) self->doClose();
              else self->writeReplicationBody(transfer);
            }));
      });
    });
  }

  // The bare node /_stats runs on the shard. Collection walks and system
  // sampling, including the default /metrics, run on the control executor.
  void handleStats(api::StatsRequest request, bool prometheus) {
    auto render = [](LuxirNode& node, const api::StatsRequest& request,
                     bool prometheus) -> std::variant<std::string, ErrorInfo> {
      try {
        std::pmr::monotonic_buffer_resource resource;
        luxir::api::StatsResponse response;
        gatherStats(node, request, response, resource);

        std::string out;
        if (prometheus) {
          out = renderPrometheus(response);
          out += loadSignalDebugText();
        } else if (!luxir::api::write_json(response, out)) {
          throw std::runtime_error("failed to serialize stats response");
        }
        return out;
      } catch (const std::exception& e) {
        return classifyException(e, ErrorKind::INTERNAL);
      }
    };
    auto respond = [](HttpSession& self, std::variant<std::string, ErrorInfo>& result, bool prometheus) {
      if (auto* failure = std::get_if<ErrorInfo>(&result)) self.respondError(*failure);
      else if (prometheus) self.respondSimple(http::status::ok, prometheusContentType, std::move(std::get<std::string>(result)));
      else self.respondJson(http::status::ok, std::move(std::get<std::string>(result)));
    };
    if (canGatherStatsInline(request)) {
      auto result = render(node_, request, prometheus);
      respond(*this, result, prometheus);
      return;
    }
    auto shardPin = makeShardPin();
    enqueue(node_.getControlExecutor(),
        [self = shared_from_this(), collection = std::string(request.collection), tenant = std::string(request.tenant),
         request, prometheus, shardPin, render, respond]() mutable {
          request.collection = collection;
          request.tenant = tenant;
          auto result = render(self->node_, request, prometheus);
          self->post([self, shardPin, result = std::move(result), prometheus, respond]() mutable {
            respond(*self, result, prometheus);
          });
        });
  }

  void handleSchemaSet(std::string body, const std::string& coll,
                       luxir::api::SchemaRequest_::Mode mode, std::optional<uint64_t> expectedGeneration) {
    struct SchemaSetState {
      std::string body;
      std::pmr::monotonic_buffer_resource resource;
      luxir::api::SchemaDef def;  // non-owning; backed by body and resource
    };
    auto state = std::make_shared<SchemaSetState>();
    // JSON string views can borrow input bytes. Move them into the queued
    // state before parsing; the Beast request dies when dispatch returns.
    state->body = std::move(body);
    std::optional<PublicationWait> wait;
    try {
      std::string err;
      if (!luxir::api::read_json(state->def, state->body, state->resource, &err)) {
        throw RequestError(err.empty() ? "malformed schema" : err, "invalid_json");
      }
      wait = publicationWait({});
    } catch (const std::exception& e) {
      respondException(e, ErrorKind::INVALID_REQUEST);
      return;
    }

    // updateSchema persists (fsync) under the publication mutex, and may
    // create the collection: control-executor work.
    auto shardPin = makeShardPin();
    enqueue(node_.getControlExecutor(), [self = shared_from_this(), state, shardPin, mode, wait, expectedGeneration,
                                         target = LuxirNode::target(tenant_, coll)] {
      try {
        auto [id, snapshot, created] = self->node_.updateSchema(target, state->def, mode, expectedGeneration);
        auto members = created ? ReplicationSource::Members::SUBSCRIBED : ReplicationSource::Members::SERVING;
        self->respondPublished(shardPin, std::move(id), snapshot->id, wait, members,
            [snapshot](const CommitWaits::PublicationResult& result) {
              std::pmr::monotonic_buffer_resource arena;
              api::SchemaResponse response;
              snapshot->schema->toProto(&response.schema.emplace(), arena);
              response.generation = snapshot->schema->gen_;
              response.commit = api::build::arenaStr(arena, snapshot->id.token());
              result.apply(response);
              response.warnings = snapshot->schema->responseWarnings(arena);
              std::string out;
              if (!api::write_json(response, out)) throw std::runtime_error("failed to serialize schema response");
              return out;
            });
      } catch (const std::exception& e) {
        self->finishPublication(shardPin, wait.has_value(), classifyException(e, ErrorKind::INTERNAL));
      }
    });
  }

  void respondMethodNotAllowed(const RouteMatch& match, http::verb method, std::string_view target) {
    std::string message = std::string(http::to_string(method)) + " is not allowed for " +
                          std::string(target) + "; allowed: " + std::string(match.allow);
    if (!match.hint.empty()) message += "; " + std::string(match.hint);
    ErrorInfo info{ErrorKind::INVALID_REQUEST, "method_not_allowed", std::move(message)};
    std::string_view allow = match.allow;
    metricError(ErrorKind::INVALID_REQUEST);
    auto resp = std::make_shared<http::response<http::string_body>>(
        http::status::method_not_allowed, httpVersion_);
    resp->set(http::field::server, "luxir");
    resp->set(http::field::content_type, "application/json");
    resp->set(http::field::allow, allow);
    resp->keep_alive(keepAlive_);
    resp->body() = finishJson(renderErrorBody(info, requestId_));
    metrics->add(MetricTransportCounter::SENT_BYTES, MetricTransport::HTTP, resp->body().size());
    resp->prepare_payload();
    http::async_write(stream_, *resp,
        [self = shared_from_this(), resp](beast::error_code ec, std::size_t) {
          if (ec) { self->doClose(); return; }
          self->finishRequestMetric();
          if (resp->keep_alive()) self->doRead();
          else self->doClose();
        });
  }

  static std::int32_t cappedErrorIndex(std::size_t index) {
    constexpr std::size_t max = (std::size_t)std::numeric_limits<std::int32_t>::max();
    return index > max ? std::numeric_limits<std::int32_t>::max() : (std::int32_t)index;
  }

  static void copyCommitParams(std::optional<luxir::api::CommitParams>& out,
                               const luxir::api::CommitParams& src,
                               std::pmr::memory_resource& resource) {
    auto& params = out.emplace(src);
    std::string_view* names =
        luxir::api::build::allocArray(params.build_aux_indexes, src.build_aux_indexes.size(), resource);
    for (std::size_t i = 0; i < src.build_aux_indexes.size(); i++) {
      names[i] = luxir::api::build::arenaStr(resource, src.build_aux_indexes[i]);
    }
  }

  // Parses repeatable ?field_map=from:to,from2:to2 URL params into entries for
  // UpdateRequest.field_map. The LAST ':' splits an entry, so input keys may contain
  // ':'; an empty target ("notes:") drops the key. Input keys containing ',' need the
  // body/control-object form.
  static bool parseFieldMapParams(const std::vector<UrlParam>& params,
                                  std::vector<std::pair<std::string, std::string>>& out,
                                  std::string& err) {
    for (const auto& p : params) {
      if (p.key != "field_map") continue;
      std::string_view rest = p.value;
      while (!rest.empty()) {
        auto comma = rest.find(',');
        std::string_view entry = rest.substr(0, comma);
        rest = (comma == std::string_view::npos) ? std::string_view() : rest.substr(comma + 1);
        auto colon = entry.rfind(':');
        if (colon == std::string_view::npos || colon == 0) {
          err = "field_map entry '" + std::string(entry) +
                "' is not from:to (an empty to drops the key)";
          return false;
        }
        std::string_view to = entry.substr(colon + 1);
        if (!to.empty() && !Schema::validFieldName(to)) {
          err = "field_map target is not a valid field name: " + std::string(to);
          return false;
        }
        out.emplace_back(entry.substr(0, colon), to);
      }
    }
    return true;
  }

  // Parses repeatable, comma-separated ?source_includes / ?source_excludes params.
  static bool parseSourceFilterParams(const std::vector<UrlParam>& params, UpdateUrlParams& out,
                                      std::string& err) {
    for (const auto& p : params) {
      auto* target = p.key == "source_includes" ? &out.sourceIncludes
                   : p.key == "source_excludes" ? &out.sourceExcludes : nullptr;
      if (!target) continue;
      std::string_view rest = p.value;
      for (;;) {
        auto comma = rest.find(',');
        std::string_view pattern = rest.substr(0, comma);
        if (pattern.empty()) {
          err = p.key + " must not hold an empty pattern";
          return false;
        }
        target->emplace_back(pattern);
        if (comma == std::string_view::npos) break;
        rest = rest.substr(comma + 1);
      }
    }
    if (!out.sourceIncludes.empty() && !out.sourceExcludes.empty()) {
      err = "source_includes and source_excludes are mutually exclusive";
      return false;
    }
    return true;
  }

  // The URL's source paths apply to a request that sets neither list itself.
  static void applyUrlSourceFilter(luxir::api::UpdateRequest& proto, const UpdateUrlParams& url,
                                   std::pmr::memory_resource& resource) {
    if (!proto.source_includes.empty() || !proto.source_excludes.empty()) return;
    auto copy = [&](std::span<const std::string_view>& target, const std::vector<std::string>& patterns) {
      auto* a = luxir::api::build::allocArray(target, patterns.size(), resource);
      for (std::size_t i = 0; i < patterns.size(); i++) a[i] = luxir::api::build::arenaStr(resource, patterns[i]);
    };
    copy(proto.source_includes, url.sourceIncludes);
    copy(proto.source_excludes, url.sourceExcludes);
  }

  static bool parseCommitParam(const std::vector<UrlParam>& params, bool& out,
                               std::string& err) {
    if (const std::string* value = findParam(params, "commit")) {
      if (*value != "true") {
        err = "unknown commit mode '" + *value + "' (valid: true)";
        return false;
      }
      out = true;
    }
    return true;
  }

  static bool parseUpdateUrlParams(const std::vector<UrlParam>& params, UpdateUrlParams& out,
                                   std::string& err) {
    if (auto* value = findParam(params, "wait_for_replicas")) {
      try { replicaRequirement(*value); }
      catch (const std::exception& e) { err = e.what(); return false; }
      out.waitForReplicas = *value;
    }
    if (auto* value = findParam(params, "wait_for_replicas_timeout_ms")) {
      uint64_t timeout = 0;
      auto [end, error] = std::from_chars(value->data(), value->data() + value->size(), timeout);
      if (error != std::errc() || end != value->data() + value->size()) { err = "invalid wait_for_replicas_timeout_ms"; return false; }
      out.waitForReplicasTimeoutMs = timeout;
    }
    bool bucket = false;
    if (!parseBoolParam(params, "wait_for_bucket", bucket, err)) return false;
    if (findParam(params, "wait_for_bucket")) out.waitForBucket = bucket;
    if (auto* value = findParam(params, "wait_for_bucket_timeout_ms")) {
      uint64_t timeout = 0;
      auto [end, error] = std::from_chars(value->data(), value->data() + value->size(), timeout);
      if (error != std::errc() || end != value->data() + value->size()) { err = "invalid wait_for_bucket_timeout_ms"; return false; }
      out.waitForBucketTimeoutMs = timeout;
    }
    if (!out.waitForReplicas.empty() && !bucket && !findParam(params, "commit")) {
      err = "wait_for_replicas requires commit=true";
      return false;
    }
    out.commit = bucket;
    return parseCommitParam(params, out.commit, err) &&
           parseFieldMapParams(params, out.fieldMap, err) &&
           parseSourceFilterParams(params, out, err) &&
           parseBoolParam(params, "drop_unmapped", out.dropUnmapped, err);
  }

  static void copyFieldMap(luxir::api::UpdateRequest& proto,
                           const std::vector<std::pair<std::string, std::string>>& entries,
                           std::pmr::memory_resource& resource) {
    using Pair = std::pair<std::string_view, std::string_view>;
    Pair* a = (Pair*)resource.allocate(sizeof(Pair) * entries.size(), alignof(Pair));
    for (std::size_t i = 0; i < entries.size(); i++) {
      a[i] = {luxir::api::build::arenaStr(resource, entries[i].first),
              luxir::api::build::arenaStr(resource, entries[i].second)};
    }
    proto.field_map = luxir::api::map_view<std::string_view, std::string_view>(
        std::span<const Pair>(a, entries.size()));
  }

  static bool validateEndControlPayload(const luxir::api::Map& payload, std::string& err) {
    for (const auto& [name, val] : payload.fields) {
      unused(val);
      if (name == "request_id" || name == "commit") continue;
      if (name == "collection" || name == "all_or_none" ||
          name == "return_ids" || name == "docs" || name == "delete_ids" ||
          name == "field_map" || name == "drop_unmapped" || name == "source_includes" ||
          name == "source_excludes" || name == "writer_precondition") {
        err = "_end_ control cannot carry submit-time field '" + std::string(name) + "'";
        return false;
      }
      err = "unsupported _end_ control field '" + std::string(name) + "'";
      return false;
    }
    return true;
  }

  static bool validateUpdateControlPayload(const luxir::api::Map& payload, std::string& err) {
    for (const auto& [name, val] : payload.fields) {
      unused(val);
      if (name == "collection" || name == "all_or_none" ||
          name == "return_ids" || name == "request_id" || name == "commit" ||
          name == "docs" || name == "delete_ids" || name == "field_map" ||
          name == "drop_unmapped" || name == "source_includes" || name == "source_excludes" ||
          name == "writer_precondition") {
        continue;
      }
      err = "unsupported _update_ control field '" + std::string(name) + "'";
      return false;
    }
    return true;
  }

  static bool decodeStreamControlPayload(std::string_view keyword, const luxir::api::Map& payload,
                                         std::size_t recordBytes,
                                         HttpStreamControl& control, std::string& err) {
    std::string json;
    luxir::api::Val wrapper;
    wrapper.kind = payload;
    if (!luxir::api::write_json(wrapper, json)) {
      err = "failed to serialize " + std::string(keyword) + " control payload";
      return false;
    }

    auto request = std::make_shared<HttpStreamControlRequest>();
    request->sourceBytes = recordBytes;
    if (!luxir::api::read_json(request->proto, json, request->resource, &err)) {
      if (err.empty()) err = "malformed " + std::string(keyword) + " control payload";
      return false;
    }
    control.request = std::move(request);
    return true;
  }

  // A control record is `{}` or a JSON object whose sole field is "_update_" or
  // "_end_".  Sole-underscore-field records with OBJECT payloads are reserved
  // as the meta/control namespace: "_header_" (emitted by format=docs query
  // responses) is a recognized no-op, and any other object-valued _name_ is an
  // error rather than silently indexed as a document (a control-record typo
  // must not become data). Scalar-valued sole-underscore fields stay documents:
  // {"_version_":42} reaches document validation, which rejects engine fields.
  // The control payload is decoded as a full UpdateRequest through the canonical JSON
  // codec so the streaming path accepts the same fields as buffered /update.
  static bool extractStreamControl(const luxir::api::Map& map, HttpStreamControl& control,
                                   bool& isControl, std::size_t recordBytes, std::string& err) {
    auto type = classifyStreamControl(map);
    isControl = type != NdjsonControl::DOCUMENT;
    if (!isControl) return true;
    if (type == NdjsonControl::EMPTY) {
      control.kind = HttpStreamControlKind::Close;
      control.request = std::make_shared<HttpStreamControlRequest>();
      control.request->sourceBytes = recordBytes;
      return true;
    }
    const auto& entry = *map.fields.begin();
    if (type == NdjsonControl::HEADER) {
      control.kind = HttpStreamControlKind::Noop;
      if (std::get_if<luxir::api::Map>(&(*entry.second).kind) == nullptr) {
        err = "_header_ control value must be an object";
        return false;
      }
      return true;
    }
    if (type == NdjsonControl::UNKNOWN) {
      err = "unknown control record '" + std::string(entry.first) + "'";
      return false;
    }

    control.kind = type == NdjsonControl::UPDATE ? HttpStreamControlKind::Open : HttpStreamControlKind::Close;
    const luxir::api::Val& wrapper = *entry.second;
    const auto* payload = std::get_if<luxir::api::Map>(&wrapper.kind);
    if (payload == nullptr) {
      err = std::string(entry.first) + " control value must be an object";
      return false;
    }

    if (control.kind == HttpStreamControlKind::Close &&
        !validateEndControlPayload(*payload, err)) {
      return false;
    }
    if (control.kind == HttpStreamControlKind::Open &&
        !validateUpdateControlPayload(*payload, err)) {
      return false;
    }
    return decodeStreamControlPayload(entry.first, *payload, recordBytes, control, err);
  }

  void startStreamingUpdate(std::string coll, UpdateUrlParams url) {
    const auto& ingest = node_.getConfig().ingest;
    std::size_t maxInFlight = (std::size_t)ingest.inflightBatches(node_.getWorkers());
    auto state = std::make_shared<HttpStreamUpdateState>(
        (std::size_t)ingest.stream_batch_size,
        (std::size_t)ingest.stream_batch_docs,
        (std::size_t)ingest.maxRecordBytes(),
        (std::size_t)ingest.max_request_body,
        maxInFlight);
    state->defaultCollectionName = std::move(coll);
    state->tenant = tenant_;
    state->group.collectionName = state->defaultCollectionName;
    state->url = std::move(url);
    state->shardPin = makeShardPin();

    // http::async_read_some uses its dynamic buffer capacity to select a socket
    // read size (capped at 64 KiB).  Header parsing otherwise leaves flat_buffer
    // at Beast's 512-byte bootstrap allocation, so a firehose stream reaches us
    // in ~512-byte turns even when the client writes multi-MiB chunks.  Reserve
    // the composed read's cap without changing its important return-on-available-
    // bytes behavior for checkpoint/control records.
    buffer_.reserve(64 * 1024);
    streamUpdate_ = std::move(state);
    doStreamBodyRead();
  }

  void doStreamBodyRead() {
    auto state = streamUpdate_;
    if (!state || state->failed || state->readInFlight || !state->canAdmit() ||
        state->batchReady || state->urlCommitInFlight) {
      return;
    }
    if (parser_->is_done()) {
      state->bodyDone = true;
      drainStreamRecords();
      return;
    }
    // The parser writes the body straight into the framer's chunk, where the
    // records stay until their batch has decoded them.
    auto space = state->framer.writable(HttpStreamUpdateState::kStreamReadBytes);
    state->readSpace = space.size();
    parser_->get().body().data = space.data();
    parser_->get().body().size = space.size();
    // async_read_SOME, not async_read: it delivers whatever bytes are available now
    // (one read), so a partial arrival is processed immediately. This is load-bearing
    // for checkpoints - a client that sends a small batch + a `{}` marker and then
    // blocks waiting for its ack must have those bytes framed+indexed+responded now.
    // async_read would instead wait until the read space fills or the body ends, so the `{}`
    // ack would never arrive before EOF and the client would deadlock. Do not "optimize"
    // this to async_read.
    state->readInFlight = true;
    // Timed only while this read is outstanding: a stream paused for
    // backpressure, a barrier or a commit issues no read and waits untimed.
    waitOnClient(ClientWait::BODY);
    http::async_read_some(stream_, buffer_, *parser_,
        handler(&HttpSession::onStreamBodyRead));
  }

  void onStreamBodyRead(beast::error_code ec, std::size_t) {
    clientProgress();
    auto state = streamUpdate_;
    if (!state) return;
    state->readInFlight = false;
    if (state->failed) {
      parser_.reset();
      return;
    }
    if (state->inputFailurePending) return;

    bool needBuffer = ec == http::error::need_buffer;
    if (ec && !needBuffer) {
      failStreamingUpdate(ErrorInfo::of(ErrorKind::INVALID_REQUEST,
                                        "failed to read NDJSON request body: " + ec.message()));
      return;
    }

    std::size_t produced = state->readSpace - parser_->get().body().size;
    metrics->add(MetricTransportCounter::RECEIVED_BYTES, MetricTransport::HTTP, produced);
    state->framer.commit(produced);

    if (parser_->is_done()) state->bodyDone = true;
    drainStreamRecords();
  }

  static bool streamIntervalHasActivity(const HttpStreamUpdateState& state) {
    return state.interval.submitted || state.interval.docCount > 0;
  }

  static void resetStreamInterval(HttpStreamUpdateState& state) {
    state.interval = HttpStreamInterval();
    state.interval.firstDocIndex = state.docsSeen;
  }

  static std::string streamTargetKey(std::string_view target,
                                     const std::string& defaultCollectionName) {
    return target.empty() ? defaultCollectionName : std::string(target);
  }

  static std::string_view currentStreamResponseRequestId(const HttpStreamUpdateState& state) {
    if (state.group.closeRequestId) return *state.group.closeRequestId;
    return state.group.requestId;
  }

  static void resetCurrentStreamGroup(HttpStreamUpdateState& state) {
    state.group = {};
    state.group.collectionName = state.defaultCollectionName;
  }

  // The response line for the current interval.  `terminal` is the failure
  // ending the stream, if any: the line then reports status ERROR and the
  // error alongside whatever the interval had folded so far.  total_errors
  // counts every failed document even past the retention cap on `errors`.
  static bool renderStreamIntervalResponseBody(const HttpStreamUpdateState& state,
                                               std::string_view requestId,
                                               const ErrorInfo* terminal,
                                               std::string& out) {
    const auto& interval = state.interval;
    std::pmr::monotonic_buffer_resource responseResource;
    luxir::api::UpdateResponse resp;
    resp.request_id = luxir::api::build::arenaStr(responseResource, requestId);
    resp.update_version = interval.lastUpdateVersion;
    resp.writer_epoch = interval.lastWriterEpoch;
    interval.publication.apply(resp);
    if (interval.commit) resp.commit = api::build::arenaStr(responseResource, interval.commit->token());

    luxir::api::build::SpanBuilder<std::string_view> ids(responseResource);
    ids.reserve(interval.ids.size());
    for (const auto& id : interval.ids) ids.push_back(luxir::api::build::arenaStr(responseResource, id));
    resp.ids = ids.finish();

    luxir::api::build::SpanBuilder<luxir::api::UpdateResponse_::DocError> errors(responseResource);
    errors.reserve(interval.errors.size());
    for (const auto& src : interval.errors) {
      auto& dst = errors.emplace_back();
      dst.id = luxir::api::build::arenaStr(responseResource, src.id);
      dst.index = src.index;
      dst.error = luxir::api::build::arenaError(responseResource, src.error);
    }
    resp.errors = errors.finish();
    resp.total_errors = (int64_t)interval.totalErrors;

    // Commit failures have the same in-band ERROR status as unary updates.
    // Keep every collection outcome, including durable tokens on failed waits.
    if (!terminal) for (const auto& [name, result] : interval.commits) {
      if (result.error) { terminal = &*result.error; break; }
    }
    if (terminal != nullptr) {
      resp.status = luxir::api::UpdateResponse_::Status::ERROR;
      resp.error = luxir::api::build::arenaError(responseResource, *terminal);
    } else if (interval.totalErrors == 0) {
      resp.status = luxir::api::UpdateResponse_::Status::OK;
    } else if (interval.anySuccess) {
      resp.status = luxir::api::UpdateResponse_::Status::PARTIAL;
    } else {
      resp.status = luxir::api::UpdateResponse_::Status::ERROR;
    }

    api::build::SpanBuilder<std::pair<std::string_view, api::CollectionCommit>> commits(responseResource);
    commits.reserve(interval.commits.size());
    for (const auto& [name, result] : interval.commits) {
      auto& dst = commits.emplace_back(name, api::CollectionCommit{}).second;
      dst.commit = result.commit;
      result.publication.apply(dst);
      if (result.error) dst.error = api::build::arenaError(responseResource, *result.error);
    }
    resp.commits = commits.finish();
    out.clear();
    return luxir::api::write_json(resp, out);
  }

  // The terminal line when no stream state survives to render an interval.
  static bool renderStreamFailureBody(std::string_view requestId, const ErrorInfo& failure,
                                      std::string& out) {
    std::pmr::monotonic_buffer_resource responseResource;
    luxir::api::UpdateResponse resp;
    resp.request_id = luxir::api::build::arenaStr(responseResource, requestId);
    resp.status = luxir::api::UpdateResponse_::Status::ERROR;
    resp.error = luxir::api::build::arenaError(responseResource, failure);

    out.clear();
    return luxir::api::write_json(resp, out);
  }

  bool emitCurrentStreamInterval(bool last, bool force) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    if (!force && !streamIntervalHasActivity(*state)) return true;

    std::string out;
    if (!renderStreamIntervalResponseBody(*state, currentStreamResponseRequestId(*state), nullptr, out)) {
      failStreamingUpdate(ErrorInfo::of(ErrorKind::INTERNAL, "failed to serialize update response"));
      return false;
    }
    state->emittedLine = true;
    state->group.closeRequestId.reset();
    resetStreamInterval(*state);
    enqueueJson(std::move(out), last);
    return true;
  }

  // Ends the stream with `failure`: the terminal response line when the
  // chunked response has begun, a plain HTTP error otherwise.
  void failStreamingUpdate(ErrorInfo failure) {
    metricError(failure.kind);
    auto state = streamUpdate_;
    if (state && state->failed) return;
    std::size_t docsIndexed = state ? state->docsIndexedSoFar : 0;
    if (state) {
      state->failed = true;
      state->completedBatchResults.clear();
      if (state->inFlight == 0) state->shardPin.reset();
    }
    // A pipelined batch can fail while the next body read is outstanding.
    // Beast's composed read still owns the parser in that case; its completion
    // observes failed and releases it above.
    if (!state || !state->readInFlight) parser_.reset();
    keepAlive_ = false;
    terminalStreamingFailure_ = true;
    failure.message += " (docs_indexed_so_far=" + std::to_string(docsIndexed) + ")";
    std::string_view requestId = state ? currentStreamResponseRequestId(*state) : std::string_view();
    if (headerSent_) {
      std::string out;
      bool rendered = state ? renderStreamIntervalResponseBody(*state, requestId, &failure, out)
                            : renderStreamFailureBody(requestId, failure, out);
      if (!rendered) {
        doTerminalStreamingClose();
        return;
      }
      enqueueJson(std::move(out), true);
      return;
    }
    respondError(failure, requestId);
  }

  // A failure ordered after every batch already admitted: fatal input, or a
  // batch's request-level failure while later batches are in flight.  The
  // admitted prefix drains and folds first, so the terminal line's counts and
  // evidence cover everything the stream actually did.
  void failStreamingInput(ErrorInfo failure) {
    auto state = streamUpdate_;
    if (!state || state->failed || state->inputFailurePending) return;
    // The last callback can be folding an early batch with later results still buffered.
    if (state->nextFoldOrdinal == state->nextSubmitOrdinal && !state->barrierPending) {
      failStreamingUpdate(std::move(failure));
      return;
    }
    state->inputFailurePending = std::move(failure);
    state->barrierPending = true;
  }

  static bool streamRequestHasInlineOps(const HttpUpdateReqProto& request) {
    return !request.docs.empty() || !request.delete_ids.empty();
  }

  void startImplicitStreamGroup() {
    auto state = streamUpdate_;
    assert(state != nullptr);
    if (state->group.open) return;
    resetCurrentStreamGroup(*state);
    state->group.open = true;
  }

  // A first use resolves (and may create) the collection, so the update gate
  // and the batch's writer precondition are checked before it.
  HttpStreamWriterTarget* streamWriterTarget(const std::string& collectionName,
                                             std::string_view writerPrecondition, ErrorInfo& err) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    auto [it, inserted] = state->writerCache.try_emplace(collectionName);
    if (!inserted) return &it->second;

    try {
      auto requested = LuxirNode::target(state->tenant, collectionName);
      node_.checkUpdate(requested);
      node_.checkWriterPrecondition(requested, writerPrecondition);
      it->second.collection = node_.getOrCreateCollection(requested);
      it->second.indexWriter = it->second.collection->getShard()->requireIndexWriter();
    } catch (...) {
      err = currentExceptionInfo(ErrorKind::INTERNAL);
      state->writerCache.erase(it);
      return nullptr;
    }
    return &it->second;
  }

  void prepareStreamBatchCollection(HttpStreamBatchState& batch) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    batch.collectionName = state->group.collectionName;
    if (state->group.request && !state->group.request->proto.collection.empty()) {
      setCollectionTarget(batch.proto.collection, state->group.request->proto.collection, batch.resource);
    } else {
      setCollectionTarget(batch.proto.collection, state->group.collectionName, batch.resource);
    }
  }

  bool submitPreparedStreamBatch(bool barrierSubmission = false) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    assert(state->batch != nullptr);
    assert(state->batchReady);
    if (!barrierSubmission && !state->canAdmit()) return false;
    assert(state->indexing < state->maxIndexing);
    // Node-wide admission: an ordinary batch waits for room, pausing the
    // stream's reads; a barrier batch (group close, inline _update_,
    // commit) goes ahead, so a stream overshoots by at most one batch.
    auto& nodeAdmission = node_.getUpdateAdmission();
    if (!barrierSubmission && !nodeAdmissionAvailable(state)) return false;
    UpdateAdmission::Ticket ticket = nodeAdmission.admit((int64_t)state->batch->sourceBytes);

    ErrorInfo err;
    HttpStreamWriterTarget* target = streamWriterTarget(state->batch->collectionName,
                                                        state->batch->proto.writer_precondition, err);
    if (target == nullptr) {
      failStreamingUpdate(std::move(err));
      return false;
    }
    // The stream holds a cached writer, so a collection deleted mid-stream is only
    // visible here.  A batch that races the close is instead rejected inside the
    // graph and folded as a batch error; the batch after it ends the stream here.
    // The update gate and a stopped admission are checked per batch for the same
    // reason: the batches admitted before them stand, the stream ends here.
    try {
      target->indexWriter->checkAdmission();
    } catch (...) {
      failStreamingUpdate(currentExceptionInfo(ErrorKind::INTERNAL));
      return false;
    }
    if (target->indexWriter->isClosed()) {
      failStreamingUpdate({ErrorKind::UNAVAILABLE, "writer_closed",
                           "NDJSON batch rejected: index writer for collection '" +
                               state->batch->collectionName + "' is closed"});
      return false;
    }
    try {
      node_.checkWriterPrecondition(target->collection->getId(), state->batch->proto.writer_precondition);
    } catch (...) {
      failStreamingUpdate(currentExceptionInfo(ErrorKind::INTERNAL));
      return false;
    }
    target->notePrecondition(state->batch->proto.writer_precondition);
    if (auto rejected = node_.getMemoryPressure().admit(MemoryPressure::Work::UPDATE_BATCH)) {
      failStreamingUpdate(std::move(*rejected));
      return false;
    }

    std::shared_ptr<HttpStreamBatchState> batch(std::move(state->batch));
    state->batch = std::make_unique<HttpStreamBatchState>(state->batchMaxDocs);
    state->batchReady = false;
    std::uint64_t ordinal = state->nextSubmitOrdinal++;
    auto iw = target->indexWriter;
    auto message = std::make_shared<StreamingUpdateMessage>(
        &batch->proto, shared_from_this(), state, ordinal, batch);
    message->target = target->collection->getId();
    message->track(node_, InflightTransport::HTTP);
    message->admission = std::move(ticket);
    batch->message = message;
    auto [entry, inserted] =
        state->inFlightBatches.emplace(ordinal, HttpStreamUpdateState::InFlightBatch{batch});
    unused(entry);
    assert(inserted);
    unused(inserted);
    state->inFlight++;
    state->indexing++;

    // This handler runs on the session shard. execute enters the node arena
    // only for the immediate try_put and returns without waiting for indexing.
    // Consecutive calls therefore reach startUpdateNode in stream order; enqueue
    // would not preserve the updateVersion ordering required by overwrite.
    bool success = false;
    std::optional<ErrorInfo> submitError;
    try {
      node_.getTaskArena().execute([&] { success = iw->submitUpdate(message.get()); });
    } catch (...) {
      submitError = currentExceptionInfo(ErrorKind::INTERNAL);
    }
    if (!success) {
      message->inflight.release();
      HttpStreamBatchResult result;
      result.docCount = batch->docCount;
      result.deleteCount = batch->deleteCount;
      result.firstDocIndex = batch->firstDocIndex;
      result.failed = true;
      if (submitError) {
        submitError->message = "update graph submission failed: " + submitError->message;
        result.error = std::move(submitError);
      } else {
        result.error = ErrorInfo::of(ErrorKind::INTERNAL, "update graph rejected the NDJSON batch");
      }
      // Dead today: startUpdateNode is a queueing function_node, so try_put
      // always accepts.  This becomes reentrant under a rejecting policy.
      onStreamBatchDone(state, ordinal, std::move(result));
      return false;
    }
    return true;
  }

  // Whether the node's UpdateAdmission has room for the stream's next batch;
  // otherwise parks a resume that drains the stream once it does.
  bool nodeAdmissionAvailable(const std::shared_ptr<HttpStreamUpdateState>& state) {
    if (state->nodeAdmissionWaiting) return false;
    auto resume = [self = shared_from_this(), state] {
      self->post([self, state] {
        state->nodeAdmissionWaiting = false;
        if (self->streamUpdate_ == state && !state->failed) self->drainStreamRecords();
      });
    };
    if (node_.getUpdateAdmission().whenAvailable(std::move(resume))) return true;
    state->nodeAdmissionWaiting = true;
    return false;
  }

  void accountStreamSubmission(HttpStreamBatchState& batch, std::size_t docCount,
                               std::size_t deleteCount) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    batch.docCount = docCount;
    batch.deleteCount = deleteCount;
    batch.firstDocIndex = state->docsSeen;
    state->docsSeen += batch.docCount;
    state->interval.docCount += batch.docCount;
    state->interval.submitted = true;
    state->group.submitted = true;
  }

  // The (field_map, drop_unmapped) pair travels as a unit: a group that sets either
  // knob owns both; otherwise the stream's URL-param default applies. URL entries are
  // copied into the batch arena so the batch proto never references stream state.
  static void applyStreamBatchFieldMap(HttpStreamUpdateState& state, HttpStreamBatchState& batch) {
    if (!state.group.fieldMap().empty() || state.group.dropUnmapped()) {
      batch.proto.field_map = state.group.fieldMap();
      batch.proto.drop_unmapped = state.group.dropUnmapped();
    } else if (!state.url.fieldMap.empty() || state.url.dropUnmapped) {
      copyFieldMap(batch.proto, state.url.fieldMap, batch.resource);
      batch.proto.drop_unmapped = state.url.dropUnmapped;
    }
  }

  bool submitStreamBatch(const luxir::api::CommitParams* commitParams,
                         bool barrierSubmission = false) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    assert(state->batch != nullptr);
    assert(!state->batchReady);

    accountStreamSubmission(*state->batch, state->batch->recordCount(), 0);
    state->batch->proto.all_or_none = state->group.allOrNone();
    applyStreamBatchFieldMap(*state, *state->batch);
    if (state->group.request) {  // views into the group's arena, kept alive by requestOwner
      state->batch->proto.source_includes = state->group.request->proto.source_includes;
      state->batch->proto.source_excludes = state->group.request->proto.source_excludes;
      state->batch->proto.writer_precondition = state->group.request->proto.writer_precondition;
    }
    applyUrlSourceFilter(state->batch->proto, state->url, state->batch->resource);
    state->batch->proto.request_id =
        luxir::api::build::arenaStr(state->batch->resource, state->group.requestId);
    // Once the folded prefix reaches the retention cap, later slices can skip
    // building ids.  With pipelining, already-submitted earlier slices may not
    // have folded yet, so a bounded window can still request a few excess id
    // vectors; ordinal folding below keeps the response cap deterministic.
    state->batch->proto.return_ids =
        state->group.returnIds() && state->interval.ids.size() < HttpStreamUpdateState::kMaxRetainedIds;
    state->batch->requestOwner = state->group.request;
    prepareStreamBatchCollection(*state->batch);
    if (commitParams != nullptr) {
      copyCommitParams(state->batch->proto.commit, *commitParams, state->batch->resource);
    }

    state->batchReady = true;
    return submitPreparedStreamBatch(barrierSubmission);
  }

  // An inline _update_ carrying docs keeps their bytes when the collection they
  // go to stores its source, as the buffered path does for a docs array.
  void captureInlineDocs(std::string_view record, HttpStreamControl& control) {
    if (control.kind != HttpStreamControlKind::Open || !control.request || control.request->proto.docs.empty()) return;
    auto state = streamUpdate_;
    std::string_view collection = control.request->proto.collection;
    if (collection.empty()) collection = state->defaultCollectionName;
    if (!node_.keepsSource(LuxirNode::target(state->tenant, collection))) return;
    auto& request = *control.request;
    request.rawRecord.assign(record);
    if (!source::findUpdateDocSpans(request.rawRecord, request.rawDocs, "_update_") ||
        request.rawDocs.size() != request.proto.docs.size()) {
      request.rawDocs.clear();
      std::string{}.swap(request.rawRecord);
    }
  }

  bool submitInlineStreamRequest(const std::shared_ptr<HttpStreamControlRequest>& request) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    assert(state->batch != nullptr);
    if (request->sourceBytes > state->maxRequestBody) {
      failStreamingUpdate({ErrorKind::RESOURCE_EXHAUSTED, "request_too_large",
                           "_update_ inline request exceeds indexing.max-request-body"});
      return false;
    }
    if (state->batch->recordCount() != 0) {
      failStreamingUpdate(ErrorInfo::of(ErrorKind::INTERNAL, "internal error: inline _update_ encountered a non-empty stream batch"));
      return false;
    }

    state->batch->requestOwner = request;
    state->batch->sourceBytes = request->sourceBytes;  // what node admission charges
    state->batch->proto = request->proto;
    state->batch->collectionName = state->group.collectionName;
    accountStreamSubmission(*state->batch, request->proto.docs.size(), request->proto.delete_ids.size());
    state->batch->proto.all_or_none = state->group.allOrNone();
    applyStreamBatchFieldMap(*state, *state->batch);
    applyUrlSourceFilter(state->batch->proto, state->url, state->batch->resource);
    state->batch->proto.return_ids =
        state->group.returnIds() && state->interval.ids.size() < HttpStreamUpdateState::kMaxRetainedIds;
    if (state->batch->proto.collection.empty()) {
      setCollectionTarget(state->batch->proto.collection, state->group.collectionName, state->batch->resource);
    }
    state->emitAfterBatch = true;
    state->resetGroupAfterBatch = true;
    state->batchReady = true;
    bool submitted = submitPreparedStreamBatch(true);
    if (!submitted && !state->failed) {
      failStreamingUpdate(ErrorInfo::of(ErrorKind::INTERNAL, "internal error: failed to submit inline _update_ barrier"));
    }
    return false;
  }

  // The precondition of a group that closes having submitted nothing: no
  // batch carried it, so it is checked here, and under ?commit=true the
  // group's collection takes the EOF commit, conditioned the same way.
  bool checkEmptyStreamGroup() {
    auto state = streamUpdate_;
    assert(state != nullptr);
    if (state->group.submitted || !state->group.request) return true;
    std::string_view precondition = state->group.request->proto.writer_precondition;
    if (precondition.empty()) return true;
    ErrorInfo err;
    try {
      auto requested = LuxirNode::target(state->tenant, state->group.collectionName);
      node_.checkUpdate(requested);
      HttpStreamWriterTarget* target = nullptr;
      if (state->url.commit) {
        target = streamWriterTarget(state->group.collectionName, precondition, err);
        if (target == nullptr) {
          failStreamingUpdate(std::move(err));
          return false;
        }
      }
      node_.checkWriterPrecondition(requested, precondition);
      if (target != nullptr) target->notePrecondition(precondition);
    } catch (...) {
      failStreamingUpdate(currentExceptionInfo(ErrorKind::INTERNAL));
      return false;
    }
    return true;
  }

  bool closeCurrentStreamGroup(const std::shared_ptr<HttpStreamControlRequest>& closeRequest,
                               bool forceEmit) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    assert(state->batch != nullptr);

    if (closeRequest && !closeRequest->proto.request_id.empty()) {
      state->group.closeRequestId = std::string(closeRequest->proto.request_id);
    }

    const luxir::api::CommitParams* commitParams = nullptr;
    if (closeRequest && closeRequest->proto.commit) {
      commitParams = &*closeRequest->proto.commit;
    } else if (state->group.request && state->group.request->proto.commit) {
      commitParams = &*state->group.request->proto.commit;
    }

    if (state->batch->recordCount() > 0 || commitParams != nullptr) {
      state->emitAfterBatch = true;
      state->resetGroupAfterBatch = true;
      bool submitted = submitStreamBatch(commitParams, true);
      if (!submitted && !state->failed) {
        failStreamingUpdate(ErrorInfo::of(ErrorKind::INTERNAL, "internal error: failed to submit NDJSON close barrier"));
      }
      return false;
    }

    if (!checkEmptyStreamGroup()) return false;
    if ((forceEmit || streamIntervalHasActivity(*state)) &&
        !emitCurrentStreamInterval(false, true)) {
      return false;
    }
    resetCurrentStreamGroup(*state);
    return true;
  }

  bool openStreamGroup(HttpStreamControl control) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    assert(control.request != nullptr);
    state->group = {};
    state->group.request = std::move(control.request);
    const auto& request = state->group.request->proto;
    state->group.collectionName = streamTargetKey(request.collection, state->defaultCollectionName);
    state->group.requestId = std::string(request.request_id);
    state->group.open = true;

    if (streamRequestHasInlineOps(request)) {
      return submitInlineStreamRequest(state->group.request);
    }
    return true;
  }

  bool applyStreamControl(HttpStreamControl control) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    assert(state->barrierPending);
    assert(state->inFlight == 0);
    assert(control.kind != HttpStreamControlKind::Noop);

    if (control.kind == HttpStreamControlKind::Open) {
      if (state->group.open || streamIntervalHasActivity(*state) || state->batch->recordCount() > 0) {
        if (!closeCurrentStreamGroup(nullptr, state->group.open)) {
          state->pendingControl = std::move(control);
          return false;
        }
      }
      return openStreamGroup(std::move(control));
    }

    return closeCurrentStreamGroup(control.request, true);
  }

  void continueStreamBarrier() {
    auto state = streamUpdate_;
    if (!state || state->failed || !state->barrierPending || state->inFlight != 0) return;
    assert(state->completedBatchResults.empty());

    if (state->inputFailurePending) {
      ErrorInfo failure = std::move(*state->inputFailurePending);
      state->inputFailurePending.reset();
      failStreamingUpdate(std::move(failure));
      return;
    }

    if (state->emitAfterBatch) {
      state->emitAfterBatch = false;
      if (!emitCurrentStreamInterval(false, true)) return;
    }
    if (state->resetGroupAfterBatch) {
      state->resetGroupAfterBatch = false;
      resetCurrentStreamGroup(*state);
    }

    if (state->pendingControl) {
      HttpStreamControl control = std::move(*state->pendingControl);
      state->pendingControl.reset();
      if (!applyStreamControl(std::move(control))) return;
    }

    if (state->eofPending) {
      bool forceEmit = state->group.open || !state->emittedLine;
      if (!closeCurrentStreamGroup(nullptr, forceEmit)) return;
      state->eofPending = false;
      state->barrierPending = false;
      finishStreamingUpdate();
      return;
    }

    state->barrierPending = false;
    post([self = shared_from_this(), state] {
      if (self->streamUpdate_ == state && !state->failed) self->drainStreamRecords();
    });
  }

  bool beginStreamControlBarrier(HttpStreamControl control) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    assert(!state->barrierPending);
    assert(!state->pendingControl);
    assert(control.kind != HttpStreamControlKind::Noop);
    state->barrierPending = true;
    state->pendingControl = std::move(control);
    continueStreamBarrier();
    return false;
  }

  bool processStreamRecord(std::string_view record) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    assert(state->batch != nullptr);
    assert(!state->batchReady);

    // Only a record that may be a control record is decoded here, in stream
    // order; documents stay where the framer read them, the batch holds their
    // chunk, and they are decoded on the index arena
    // (HttpStreamBatchState::decodeDocs), where a malformed one fails its batch
    // with the same invalid_json error.
    if (mayBeStreamControl(record)) {
      // The decoded map is only inspected here (a control payload is
      // re-decoded into its own request arena), so it needs no batch memory.
      std::pmr::monotonic_buffer_resource scratch;
      luxir::api::Map map;
      std::string err;
      if (!luxir::api::read_json(map, record, scratch, &err)) {
        failStreamingInput({ErrorKind::INVALID_REQUEST, "invalid_json",
                            err.empty() ? "malformed NDJSON record" : err});
        return false;
      }

      HttpStreamControl control;
      bool isControl = false;
      if (!extractStreamControl(map, control, isControl, record.size(), err)) {
        failStreamingInput(ErrorInfo::of(ErrorKind::INVALID_REQUEST, err));
        return false;
      }

      // Noop meta record (e.g. _header_).  Its bytes count toward rotation
      // like a document's, so a stream of meta records cannot pin one batch
      // forever.  With no docs buffered an empty batch carries no state
      // (proto/collection are populated at submission), so past the target it
      // is simply replaced - the same rotation submitStreamBatch performs,
      // minus the submit.  With docs pending the bytes stay in that batch, but
      // the no-op itself never forces submission.
      if (isControl && control.kind == HttpStreamControlKind::Noop) {
        state->batch->sourceBytes += record.size();
        if (state->group.allOrNone() && state->batch->sourceBytes > state->maxRequestBody) {
          failStreamingInput({ErrorKind::RESOURCE_EXHAUSTED, "request_too_large",
                              "all_or_none NDJSON group exceeds indexing.max-request-body"});
          return false;
        }
        if (state->batch->recordCount() == 0 &&
            state->batch->sourceBytes >= state->batchTargetBytes) {
          state->batch = std::make_unique<HttpStreamBatchState>(state->batchMaxDocs);
        }
        return true;
      }
      if (isControl) {
        if (control.request && control.request->proto.commit) {
          try { node_.getCommitWaits().validate(CommitWaits::Options::from(*control.request->proto.commit)); }
          catch (const std::exception& e) {
            failStreamingInput(classifyException(e, ErrorKind::INVALID_REQUEST));
            return false;
          }
        }
        captureInlineDocs(record, control);
        return beginStreamControlBarrier(std::move(control));
      }
    }
    startImplicitStreamGroup();
    state->batch->addRecord(record, state->framer.chunk());
    state->batch->sourceBytes += record.size();
    if (state->group.allOrNone()) {
      if (state->batch->sourceBytes > state->maxRequestBody) {
        failStreamingInput({ErrorKind::RESOURCE_EXHAUSTED, "request_too_large",
                              "all_or_none NDJSON group exceeds indexing.max-request-body"});
        return false;
      }
      return true;
    }
    if (state->batch->sourceBytes >= state->batchTargetBytes ||
        state->batch->recordCount() >= state->batchMaxDocs) {
      if (!submitStreamBatch(nullptr)) return false;
      return state->canAdmit();
    }
    return true;
  }

  // A batch is indexed: its slot admits the next one while its result
  // waits for the batches before it.  A failed batch keeps its slot and halts
  // admission; its completion ends the stream.
  void onStreamBatchIndexed(const std::shared_ptr<HttpStreamUpdateState>& state,
                            std::uint64_t ordinal, bool ok) {
    auto entry = state->inFlightBatches.find(ordinal);
    if (entry == state->inFlightBatches.end() || !entry->second.indexing) return;
    if (!ok) {
      state->admissionHalted = true;
      return;
    }
    entry->second.indexing = false;
    assert(state->indexing > 0);
    state->indexing--;
    if (state->failed || streamUpdate_ != state) return;
    if (state->batchReady && state->canAdmit()) {
      if (!submitPreparedStreamBatch()) return;
    }
    drainStreamRecords();
  }

  // Shard only, inside a catch block: a batch's completion failed outside the
  // engine.  Its slot is released and the request fails.
  void failStreamBatch(const std::shared_ptr<HttpStreamUpdateState>& state, std::uint64_t ordinal) noexcept {
    // onStreamBatchDone may have removed it before a later step failed.
    if (auto entry = state->inFlightBatches.find(ordinal); entry != state->inFlightBatches.end()) {
      state->inFlight--;
      if (entry->second.indexing) state->indexing--;
      state->inFlightBatches.erase(entry);
    }
    failRequest();
    if (state->inFlight == 0) state->shardPin.reset();
  }

  void onStreamBatchDone(const std::shared_ptr<HttpStreamUpdateState>& state,
                         std::uint64_t ordinal,
                         HttpStreamBatchResult result) {
    auto entry = state->inFlightBatches.find(ordinal);
    if (entry == state->inFlightBatches.end()) return;
    assert(state->inFlight > 0);
    state->inFlight--;
    if (entry->second.indexing) state->indexing--;
    state->inFlightBatches.erase(entry);

    if (state->failed || streamUpdate_ != state) {
      if (state->inFlight == 0) state->shardPin.reset();
      return;
    }

    auto [completed, inserted] =
        state->completedBatchResults.emplace(ordinal, std::move(result));
    unused(completed);
    assert(inserted);
    unused(inserted);
    for (;;) {
      auto next = state->completedBatchResults.find(state->nextFoldOrdinal);
      if (next == state->completedBatchResults.end()) break;
      HttpStreamBatchResult nextResult = std::move(next->second);
      state->completedBatchResults.erase(next);
      state->nextFoldOrdinal++;
      if (nextResult.failed) {
        ErrorInfo failure =
            nextResult.error.value_or(ErrorInfo::of(ErrorKind::INTERNAL, "unknown failure"));
        failure.message = "NDJSON update batch failed: " + failure.message;
        failStreamingUpdate(std::move(failure));
        return;
      }
      foldStreamBatchResult(nextResult);
      if (nextResult.error) {
        // A request-level failure (status ERROR with an error set: the commit
        // pipeline, a closed writer, a bad field_map) ends the stream.  What
        // follows would fail the same way, and the response line must report
        // it as the request's failure, never as a document's.  The batch's
        // own evidence (document errors, update version) was folded above;
        // batches already in flight drain before the terminal line.
        failStreamingInput(*nextResult.error);
        if (state->failed) return;
        // Otherwise the failure waits behind the barrier: keep folding what
        // has already completed so the terminal line covers it.
      }
    }

    if (state->barrierPending) {
      continueStreamBarrier();
      return;
    }
    if (state->batchReady && state->canAdmit()) {
      if (!submitPreparedStreamBatch()) return;
    }
    drainStreamRecords();
  }

  void foldStreamBatchResult(const HttpStreamBatchResult& result) {
    auto state = streamUpdate_;
    assert(state != nullptr);
    if (!state->firstFailureKind) {
      if (result.error) state->firstFailureKind = result.error->kind;
      else if (!result.errors.empty()) state->firstFailureKind = result.errors.front().error.kind;
    }
    auto& interval = state->interval;
    interval.lastUpdateVersion = result.updateVersion;
    interval.lastWriterEpoch = result.writerEpoch;
    if (result.commit) { interval.commit = result.commit; interval.publication = result.publication; }

    std::size_t indexedDocs = 0;
    if (result.status != luxir::api::UpdateResponse_::Status::ERROR) {
      std::size_t failedDocs = result.errors.size();
      if (failedDocs > result.docCount) failedDocs = result.docCount;
      indexedDocs = result.docCount - failedDocs;
    }
    interval.docsIndexed += indexedDocs;
    state->docsIndexedSoFar += indexedDocs;
    if (result.status != luxir::api::UpdateResponse_::Status::ERROR &&
        (indexedDocs > 0 || result.deleteCount > 0)) {
      interval.anySuccess = true;
      state->anyApplied = true;
    }

    // Ids on a request-level failure are not proof of anything durable.
    if (result.status != luxir::api::UpdateResponse_::Status::ERROR) {
      for (const auto& id : result.ids) {
        if (interval.ids.size() < HttpStreamUpdateState::kMaxRetainedIds) interval.ids.push_back(id);
      }
    }

    for (const auto& err : result.errors) {
      interval.totalErrors++;
      if (interval.errors.size() >= HttpStreamUpdateState::kMaxRetainedErrors) continue;
      std::size_t globalIndex = result.firstDocIndex;
      if (err.index >= 0) globalIndex += (std::size_t)err.index;
      std::size_t intervalIndex =
          globalIndex >= interval.firstDocIndex ? globalIndex - interval.firstDocIndex : 0;
      interval.errors.push_back({err.id, err.error, cappedErrorIndex(intervalIndex)});
    }
  }

  void drainStreamRecords() {
    auto state = streamUpdate_;
    if (!state || state->failed || state->barrierPending || state->urlCommitInFlight) return;

    if (state->batchReady) {
      if (!state->canAdmit() || !submitPreparedStreamBatch()) return;
    }
    if (!state->canAdmit()) return;

    std::string_view record;
    while (state->canAdmit() && state->framer.next(record)) {
      if (!processStreamRecord(record)) return;
      if (state->failed || state->barrierPending || state->batchReady) return;
    }
    if (state->framer.error()) {
      failStreamingInput({ErrorKind::RESOURCE_EXHAUSTED, "request_too_large", state->framer.message()});
      return;
    }
    if (!state->canAdmit()) return;

    if (state->bodyDone) {
      if (!state->tailFinished) {
        state->tailFinished = true;
        if (state->framer.finish(record)) {
          if (!processStreamRecord(record)) return;
          if (state->failed || state->barrierPending || state->batchReady ||
              !state->canAdmit()) {
            return;
          }
        } else if (state->framer.error()) {
          failStreamingInput({ErrorKind::RESOURCE_EXHAUSTED, "request_too_large", state->framer.message()});
          return;
        }
      }

      state->eofPending = true;
      state->barrierPending = true;
      continueStreamBarrier();
      return;
    }

    doStreamBodyRead();
  }

  void finishStreamingUpdate() {
    auto state = streamUpdate_;
    if (!state || state->failed) return;
    parser_.reset();

    if (state->url.commit) {
      ErrorInfo err;
      if (state->writerCache.empty() && streamWriterTarget(state->defaultCollectionName, {}, err) == nullptr) {
        failStreamingUpdate(std::move(err));
        return;
      }
      submitUrlCommits();
      return;
    }

    // Like a buffered update, a stream that applied none of its input failed.
    if (!state->anyApplied && state->firstFailureKind) metricError(*state->firstFailureKind);
    if (streamIntervalHasActivity(*state) || !state->emittedLine) {
      emitCurrentStreamInterval(true, true);
      return;
    }
    // Pretty may retain a trailing blank line when the last ack preceded EOF.
    enqueueLine("", true);
  }

  using UrlWriters = std::vector<std::pair<std::string, HttpStreamWriterTarget>>;

  void onUrlCommitDone(const std::shared_ptr<HttpStreamUpdateState>& state, const std::string& name,
                       const std::optional<CommitId>& id, CommitWaits::PublicationResult publication,
                       std::optional<ErrorInfo> error) {
    if (streamUpdate_ != state || state->failed) return;
    if (error) metricError(error->kind);  // the commit covers the whole request
    state->interval.commits[name] = {id ? id->token() : "", publication, std::move(error)};
    if (--state->urlCommitsPending == 0) {
      stopWaitDisconnect();
      state->urlCommitInFlight = false;
      state->interval.submitted = true;
      finishStreamingUpdate();
    }
  }

  void submitUrlCommit(const std::shared_ptr<HttpStreamUpdateState>& state,
                       const std::shared_ptr<UrlWriters>& writers, size_t index) {
    // Submitted from the shard as a stream batch is: the EOF barrier has
    // drained the batches before it, and execute enters the arena only for the
    // immediate try_put.
    try {
      auto request = std::make_shared<HttpUpdateState>();
      request->proto.collection = api::build::arenaStr(request->resource, (*writers)[index].first);
      auto& params = request->proto.commit.emplace();
      params.wait_for_replicas = state->url.waitForReplicas.empty() ? std::nullopt : std::optional(replicaRequirement(state->url.waitForReplicas));
      params.wait_for_replicas_timeout_ms = state->url.waitForReplicasTimeoutMs;
      params.wait_for_bucket = state->url.waitForBucket.value_or(false);
      params.wait_for_bucket_timeout_ms = state->url.waitForBucketTimeoutMs;
      class Commit final : public ProtoUpdateMessage {
        std::shared_ptr<HttpUpdateState> request;
        std::shared_ptr<HttpSession> session;
        std::shared_ptr<HttpStreamUpdateState> state;
        std::shared_ptr<UrlWriters> writers;
        size_t index;
        // Reserved before submission, as for a batch.
        ReservedHandlerAllocator<> completionAllocator;
      public:
        Commit(std::shared_ptr<HttpUpdateState> request, std::shared_ptr<HttpSession> session,
               std::shared_ptr<HttpStreamUpdateState> state, std::shared_ptr<UrlWriters> writers, size_t index)
            : ProtoUpdateMessage(&request->proto), request(std::move(request)), session(std::move(session)),
              state(std::move(state)), writers(std::move(writers)), index(index) {}
        void done(IndexWriter&) noexcept override {
          auto target = session;
          auto streamState = state;
          auto targets = writers;
          auto position = index;
          auto allocator = completionAllocator;
          std::shared_ptr<Completion> completed;
          std::exception_ptr failure;
          try {
            Signal::emit("httpUrlCommitCompletion");
            completed = takeCompletion(session->node_);
          } catch (...) { failure = std::current_exception(); }
          delete this;
          try {
            target->postCompletion(allocator, [target, streamState, targets, position, allocator, completed, failure] {
              if (failure) std::rethrow_exception(failure);
              completed->await(target->node_, [target, streamState, targets, position, allocator](auto result) {
                target->postCompletion(allocator, [target, streamState, targets, position, result] {
                  auto error = result->response.error ? std::optional(api::build::errorInfo(*result->response.error)) : std::nullopt;
                  target->onUrlCommitDone(streamState, (*targets)[position].first, result->commit,
                                          {result->response.replicas, result->response.bucket}, std::move(error));
                });
              }, target->waitCancellation.get_token());
            });
          } catch (...) { LOG_ERROR("URL commit completion handoff failed"); }
        }
      };
      for (const auto& precondition : (*writers)[index].second.preconditions) {
        node_.checkWriterPrecondition((*writers)[index].second.collection->getId(), precondition);
      }
      auto message = std::make_unique<Commit>(std::move(request), shared_from_this(), state, writers, index);
      message->target = (*writers)[index].second.collection->getId();
      auto* msg = message.release();
      msg->track(node_, InflightTransport::HTTP);
      try {
        bool admitted = false;
        node_.getTaskArena().execute([&] { admitted = (*writers)[index].second.indexWriter->submitUpdate(msg); });
        if (!admitted) throw std::runtime_error("update was not admitted");
      } catch (...) { delete msg; throw; }
    } catch (...) {
      auto error = currentExceptionInfo(ErrorKind::INTERNAL);
      post([self = shared_from_this(), state, writers, index, error] {
        self->onUrlCommitDone(state, (*writers)[index].first, {}, {}, error);
      });
    }
  }

  void submitUrlCommits() {
    if (!streamUpdate_->url.waitForReplicas.empty() || streamUpdate_->url.waitForBucket.value_or(false)) watchWaitDisconnect();
    auto state = streamUpdate_;
    assert(state != nullptr && !state->urlCommitInFlight);
    auto writers = std::make_shared<UrlWriters>();
    for (const auto& [name, target] : state->writerCache) writers->emplace_back(name, target);
    state->url.commit = false;
    state->interval.commit.reset();
    state->interval.publication = {};
    state->urlCommitInFlight = true;
    state->urlCommitsPending = writers->size();
    for (size_t i = 0; i < writers->size(); i++) submitUrlCommit(state, writers, i);
  }

  // --- streaming (chunked NDJSON) write pump --------------------------------

  void startStreamingHeader() {
    res_.emplace();
    res_->result(http::status::ok);
    res_->version(httpVersion_);
    res_->set(http::field::server, "luxir");
    res_->set(http::field::content_type, pretty_ ? "application/json" : "application/x-ndjson");
    res_->chunked(true);
    res_->keep_alive(keepAlive_);
    sr_.emplace(*res_);
  }

  void driveWrites() {
    if (writeOutstanding_ || errored_) return;
    if (!headerSent_) {
      if (pendingQ_.empty()) return;  // wait for the first line
      headerSent_ = true;
      startStreamingHeader();
      writeOutstanding_ = true;
      http::async_write_header(stream_, *sr_,
          handler(&HttpSession::onHeaderWritten));
      return;
    }
    if (!pendingQ_.empty()) {
      Pending p = std::move(pendingQ_.front());
      pendingQ_.pop_front();
      inflightLine_ = std::move(p.line);
      if (p.last) lastSeen_ = true;
      // An empty final line means "close the stream, no more data" (streaming ingest
      // ends this way when the last thing before EOF was already a response line, e.g.
      // a trailing commit/`{}` - see finishStreamingUpdate). Skip make_chunk here: a
      // chunk of an empty buffer encodes as `0\r\n\r\n`, which is itself the chunked
      // terminator, so writing it and then make_chunk_last would double-terminate.
      if (p.last && inflightLine_.empty()) {
        chunkLastSent_ = true;
        writeOutstanding_ = true;
        net::async_write(stream_, http::make_chunk_last(),
            handler(&HttpSession::onChunkLastWritten));
        return;
      }
      writeOutstanding_ = true;
      net::async_write(stream_, http::make_chunk(net::buffer(inflightLine_)),
          handler(&HttpSession::onChunkWritten));
      return;
    }
    if (lastSeen_ && !chunkLastSent_) {
      chunkLastSent_ = true;
      writeOutstanding_ = true;
      net::async_write(stream_, http::make_chunk_last(),
          handler(&HttpSession::onChunkLastWritten));
    }
  }

  void onHeaderWritten(beast::error_code ec, std::size_t) {
    writeOutstanding_ = false;
    if (ec) { failWrites(ec); return; }
    driveWrites();
  }

  void onChunkWritten(beast::error_code ec, std::size_t) {
    writeOutstanding_ = false;
    queuedBytes_.fetch_sub((int64_t)inflightLine_.size(), std::memory_order_relaxed);
    inflightLine_.clear();
    if (ec) { failWrites(ec); return; }
    driveWrites();
    maybeFireDrainWaiters();
  }

  void onChunkLastWritten(beast::error_code ec, std::size_t) {
    writeOutstanding_ = false;
    if (ec) { failWrites(ec); return; }
    finishResponse();
  }

  // Shard only.  Moves early lines whose predecessors have all been queued to
  // pendingQ_.  Returns false if the connection failed doing so.
  bool releaseEarlyLines() {
    while (!earlyLines_.empty() && earlyLines_.begin()->first == nextLineTicket_) {
      try {
        pendingQ_.push_back(std::move(earlyLines_.begin()->second));
      } catch (...) {
        failWrites(net::error::make_error_code(net::error::no_memory));  // drops earlyLines_ too
        return false;
      }
      earlyLines_.erase(earlyLines_.begin());
      nextLineTicket_++;
    }
    return true;
  }

  void failWrites(beast::error_code ec) {
    LOG_TRACE("http write: {}", ec.message());
    abandonOutput();
    if (terminalStreamingFailure_) doTerminalStreamingClose();
    else doClose();
  }

  // Shard only.  Marks the response stream failed without closing the
  // connection: drops queued lines (later ones drop on arrival) and wakes
  // paused producers.
  void abandonOutput() {
    errored_ = true;
    aborted_.store(true, std::memory_order_relaxed);
    if (streamUpdate_ && !streamUpdate_->failed) {
      streamUpdate_->failed = true;
      streamUpdate_->completedBatchResults.clear();
      if (streamUpdate_->inFlight == 0) streamUpdate_->shardPin.reset();
    }
    // Pending entries are just owned strings (their arenas were freed in reply()),
    // so dropping them frees everything.
    int64_t dropped = 0;
    for (const auto& p : pendingQ_) dropped += (int64_t)p.line.size();
    pendingQ_.clear();
    for (const auto& [ticket, p] : earlyLines_) dropped += (int64_t)p.line.size();
    earlyLines_.clear();
    queuedBytes_.fetch_sub(dropped, std::memory_order_relaxed);
    // Wake paused producers so their requests can finish (and be freed); their
    // next reply() observes CANCEL via aborted_.
    maybeFireDrainWaiters();
  }

  // Shard only. Fires parked producer resumes once the queue has drained
  // below low-water (or unconditionally after an error).  Resumes are POSTED
  // to this connection's shard, not invoked: an already-drained park must not
  // recurse into produce(), and running production here keeps a default-lane
  // request on the thread that owns it (max_parallel=-1 re-enters the arena
  // here and 1 re-enqueues - see HttpSearchRequest::resumeWhenDrained).
  // Must not throw: it runs inside io handlers (ioc->run() has no catch), and
  // a lost waiter strands its request forever - so a post allocation failure
  // falls back to running the resume inline.
  void maybeFireDrainWaiters() {
    if (drainWaiters_.empty()) return;
    if (!errored_ && queuedBytes_.load(std::memory_order_relaxed) > lowWater_) return;
    auto waiters = std::move(drainWaiters_);
    drainWaiters_.clear();
    for (auto& w : waiters) {
      try {
        net::post(stream_.get_executor(), w);  // copies; w stays valid if this throws
      } catch (...) {
        if (w) w();
      }
    }
  }

  void finishResponse() {
    stopWaitDisconnect();
    finishRequestMetric();
    if (keepAlive_) {
      // Reset streaming state and serve the next request on this connection.
      res_.reset();
      sr_.reset();
      headerSent_ = lastSeen_ = chunkLastSent_ = false;
      doRead();
    } else {
      if (terminalStreamingFailure_) doTerminalStreamingClose();
      else doClose();
    }
  }

  // --- one-shot (non-streaming) responses: health, 404, 400 -----------------

  void respondJson(http::status status, std::string compact, int retryAfter = 0) {
    respondSimple(status, "application/json", finishJson(std::move(compact)), false, retryAfter);
  }

  // retryAfter > 0 adds a Retry-After header (seconds) to a refusal the client
  // should retry: see retryAfterSeconds().
  void respondSimple(http::status status, std::string_view contentType, std::string body, bool head = false,
                     int retryAfter = 0) {
    stopWaitDisconnect();
    if ((unsigned)status >= 400) metricError();
    metrics->add(MetricTransportCounter::SENT_BYTES, MetricTransport::HTTP, body.size());
    auto resp = std::make_shared<http::response<http::string_body>>(status, httpVersion_);
    resp->set(http::field::server, "luxir");
    resp->set(http::field::content_type, contentType);
    // A refusal the client should retry: a code with a retry hint
    // (retryAfterSeconds), or a flagged response (retryAfter_), which waits 1s.
    if (retryAfter_ && retryAfter <= 0) retryAfter = 1;
    retryAfter_ = false;
    if (retryAfter > 0) resp->set(http::field::retry_after, std::to_string(retryAfter));
    resp->keep_alive(keepAlive_);
    resp->body() = std::move(body);
    resp->prepare_payload();
    outputStarted_ = true;
    auto done = guarded([self = shared_from_this(), resp](beast::error_code ec, std::size_t) {
      if (ec) {
        if (self->terminalStreamingFailure_) self->doTerminalStreamingClose();
        else self->doClose();
        return;
      }
      self->finishRequestMetric();
      if (resp->keep_alive()) self->doRead();
      else if (self->terminalStreamingFailure_) self->doTerminalStreamingClose();
      else self->doClose();
    });
    if (head) {
      auto serializer = std::make_shared<http::response_serializer<http::string_body>>(*resp);
      http::async_write_header(stream_, *serializer,
          [serializer, done](beast::error_code ec, size_t bytes) mutable { done(ec, bytes); });
    } else http::async_write(stream_, *resp, std::move(done));
  }

  // Every failure answered with an HTTP error status: the status follows the
  // error's kind (httpStatusFor); the body is the same {request_id, error}
  // object an in-band error line carries.
  void respondError(const ErrorInfo& info) { respondError(info, requestId_); }
  void respondError(const ErrorInfo& info, std::string_view requestId, bool head = false) {
    metricError(info.kind);
    // Rejections are logged where they are made; an internal failure gets one
    // line with the request's context.
    if ((info.kind == ErrorKind::INTERNAL || info.kind == ErrorKind::UNKNOWN) && !errorLogged_) {
      auto context = errorContext();
      context.requestId = requestId;
      logError(info, context);
      errorLogged_ = true;
    }
    // Update admission is transient load: say when to come back.
    if (info.code == kTooManyUpdates) retryAfter_ = true;
    respondSimple(httpStatusFor(info), "application/json", finishJson(renderErrorBody(info, requestId)), head,
                  retryAfterSeconds(info.code));
  }
  // An unread body cannot be reused as the next request. Answer, then close.
  void respondBeforeBodyError(const ErrorInfo& info) {
    keepAlive_ = false;
    respondError(info);
  }

  void respondException(const std::exception& e, ErrorKind fallback) {
    respondError(classifyException(e, fallback));
  }

  // A 413 for a request body past indexing.max-request-body.  The body was not fully
  // consumed, so the connection cannot be reused - respond, then close.
  void respondPayloadTooLarge() {
    keepAlive_ = false;
    if (parser_.has_value()) {
      unsigned v = parser_->get().version();
      if (v != 0) httpVersion_ = v;
    }
    respondError({ErrorKind::RESOURCE_EXHAUSTED, "request_too_large",
                  "request body exceeds indexing.max-request-body"});
  }

  void doClose() {
    finishRequestMetric(MetricOutcome::CANCELLED);
    stopClientWait();
    waitCancellation.request_stop();
    replicationStopped_ = true;
    cancelReplicationWatch();
    beast::error_code ec;
    stream_.socket().shutdown(tcp::socket::shutdown_send, ec);
  }

  void doTerminalStreamingClose() {
    finishRequestMetric(MetricOutcome::ERROR);
    stopClientWait();
    waitCancellation.request_stop();
    beast::error_code ec;
    stream_.socket().shutdown(tcp::socket::shutdown_both, ec);
    stream_.socket().close(ec);
  }
};

// Tracks live sessions so shutdown can close idle keep-alive connections.  Weak
// references: the registry never extends a session's lifetime.
class HttpSessionRegistry {
public:
  std::mutex mtx;
  bool shuttingDown = false;
  std::list<std::weak_ptr<HttpSession>> sessions;
};

void HttpSession::run() {
  {
    std::lock_guard<std::mutex> lk(registry_->mtx);
    if (registry_->shuttingDown) {
      // Accepted during shutdown: close immediately, do not start reading.
      beast::error_code ec;
      stream_.socket().shutdown(tcp::socket::shutdown_both, ec);
      stream_.socket().close(ec);
      return;
    }
    registry_->sessions.push_front(weak_from_this());
    auto it = registry_->sessions.begin();
    deregister_ = [reg = registry_, it] {
      std::lock_guard<std::mutex> lk(reg->mtx);
      reg->sessions.erase(it);
    };
  }
  if (!stream_.isTls()) {
    net::post(stream_.get_executor(),
        handler(&HttpSession::doRead));
    return;
  }
  // A client that connects and never finishes the handshake must not hold the
  // connection open; the request reads that follow set no deadline of their own.
  stream_.expires_after(std::chrono::seconds(30));
  post([self = shared_from_this()] {
    self->stream_.async_server_handshake([self](beast::error_code ec) {
      self->stream_.expires_never();
      if (ec) {
        LOG_DEBUG("http TLS handshake failed: {}", ec.message());
        beast::error_code ignored;
        self->stream_.socket().close(ignored);
        return;
      }
      self->doRead();
    });
  });
}

SearchRequest::ReplyStatus HttpSearchRequest::reply(SearchResponse& response) {
  if (response.proto.error && !failurePosted) session->metricError((ErrorKind)response.proto.error->kind);
  if (format == HttpSearchFormat::DOCS) return replyDocs(response);
  // The line is rendered into an owned string, so once it is enqueued the proto
  // (and its arena) are dead weight - free them eagerly here instead of deferring
  // to a post-write callback.  Cleanup is unconditional after the try, so a
  // throwing render/post still releases the arena and lets shutdown drain.
  bool last = response.last;
  auto status = ReplyStatus::OK;
  try {
    response.proto.more = !last;
    if (failurePosted || session->aborted()) {
      status = ReplyStatus::CANCEL;  // nobody reads it; skip the render
    } else if (response.proto.error && !outputCommitted) {
      auto info = api::build::errorInfo(*response.proto.error);
      session->respondErrorFromEngine(httpStatusFor(info),
          renderSearchResponseBody(response.proto, requestState->proto.json_shorthand, jsonOptions),
          retryAfterSeconds(info.code));
    } else {
      Signal::emit("httpSearchRender");
      int64_t queued = session->enqueueJson(
          renderSearchResponseBody(response.proto, requestState->proto.json_shorthand, jsonOptions), last);
      outputCommitted = true;
      if (queued > session->highWater()) { session->metricPause(); status = ReplyStatus::PAUSE; }
    }
  } catch (...) {
    status = ReplyStatus::CANCEL;
    postFailure();
  }
  if (last) {
    done();  // releases the request arena (this), its work guard, and session ref
  } else if (&response.arena != &arena) {
    releaseArena(&response.arena);  // this batch's own arena
  }
  return status;
}

// format=docs: every line is a document; an optional _header_ meta record
// (found and/or warnings) leads the first reply.  Errors have no in-band form
// here: before any output is committed to the session the request gets a
// plain HTTP error response; after that the chunked stream is aborted without
// its terminator so the client sees truncation rather than a
// complete-looking result.
SearchRequest::ReplyStatus HttpSearchRequest::replyDocs(SearchResponse& response) {
  bool last = response.last;
  auto status = ReplyStatus::OK;
  try {
    if (failurePosted || session->aborted()) {
      status = ReplyStatus::CANCEL;
    } else if (response.proto.error.has_value()) {
      if (outputCommitted) {
        session->abortStream();
      } else {
        ErrorInfo info = luxir::api::build::errorInfo(*response.proto.error);
        session->respondErrorFromEngine(httpStatusFor(info),
            renderSearchResponseBody(response.proto, requestState->proto.json_shorthand, jsonOptions),
            retryAfterSeconds(info.code));
      }
    } else {
      Signal::emit("httpSearchRender");
      // Document bodies are a pure function of the batch: render them OUTSIDE
      // any lock (this is the expensive part).  Only run framing depends on
      // cross-emitter interleaving.
      auto runs = renderDocRuns(response.proto, docsState.sourceOnly, jsonOptions);

      // Multi-op requests have one emitter per op replying concurrently: the
      // framing decisions and the queue posts must agree on order, so both
      // happen under a SHORT critical section (marker render + posts; the
      // shard does the actual writes). Single-op requests have a single
      // producer whose replies are already sequenced by the completion
      // protocol - no lock, and the normal path is unchanged.
      std::optional<std::lock_guard<std::mutex>> lock;
      if (docsState.multiOp) lock.emplace(mutex);

      std::vector<std::string> outLines;
      for (auto& run : runs) {
        std::string marker;
        if (!frameDocRun(run, docsState, warnings(run.op), marker, jsonOptions)) continue;
        if (!marker.empty()) outLines.push_back(std::move(marker));
        if (!run.body.empty()) outLines.push_back(std::move(run.body));
      }
      if (outLines.empty()) {
        if (last) session->enqueueLine("", true);  // close the stream
      } else {
        int64_t queued = 0;
        for (size_t i = 0; i < outLines.size(); i++) {
          queued = session->enqueueLine(std::move(outLines[i]), last && i + 1 == outLines.size());
        }
        // Only after enqueueLine accepts the bytes: a throwing dispatch rolls
        // the queue back, and the error path must then still be free to answer
        // with a plain HTTP error rather than abort a stream that never began.
        outputCommitted = true;
        if (queued > session->highWater()) { session->metricPause(); status = ReplyStatus::PAUSE; }
      }
    }
  } catch (...) {
    status = ReplyStatus::CANCEL;
    postFailure();
  }
  if (last) {
    done();  // releases the request arena (this), its work guard, and session ref
  } else if (&response.arena != &arena) {
    releaseArena(&response.arena);  // this batch's own arena
  }
  return status;
}

void HttpSearchRequest::postFailure() noexcept {
  if (failurePosted.exchange(true)) return;
  try {
    session->postCompletion(failureAllocator, [target = session, pin = shardPin, failure = std::current_exception()] {
      std::rethrow_exception(failure);
    });
  } catch (...) {
    try { session->abortStream(); } catch (...) {}
  }
}

void HttpSearchRequest::failDelivery() noexcept {
  postFailure();
  done();
}

void HttpSearchRequest::resumeWhenDrained(std::function<void()> resume) {
  if (maxParallel == 1 || (shape && placement != MetricStage::SEARCH_RECEIVER_HELD)) {
    // The request's query work is off the io plane, by max_parallel=1 or
    // because it is not known to be cheap, so resumed production belongs on the arena too.  The wrapper runs on
    // the shard (see maybeFireDrainWaiters) and must not throw: fall back to
    // producing inline rather than stranding the stream.
    resume = [&node = session->node(), resume = std::move(resume)] {
      try {
        node.getTaskArena().enqueue(resume);
      } catch (...) {
        if (resume) resume();
      }
    };
  }
  session->whenDrained(std::move(resume));
}

HttpLimits HttpLimits::resolve(const LuxirConfig& config) {
  const auto& http = config.server.http;
  HttpLimits out;
  out.headerTimeout = std::chrono::milliseconds(http.header_timeout_ms);
  out.bodyTimeout = std::chrono::milliseconds(http.body_timeout_ms);
  out.idleTimeout = std::chrono::milliseconds(http.idle_timeout_ms);
  out.maxConnections = http.max_connections;
  if (out.maxConnections == 0) {
    // Half the descriptors: the rest serve index files, gRPC and replication.
    rlimit limit{};
    int64_t fds = getrlimit(RLIMIT_NOFILE, &limit) || limit.rlim_cur == RLIM_INFINITY
        ? (int64_t)1 << 20 : (int64_t)limit.rlim_cur;
    out.maxConnections = std::max<int64_t>(1, fds / 2);
  }
  out.maxBufferedBodyBytes = http.max_buffered_body_bytes > 0
      ? http.max_buffered_body_bytes
      : std::max<int64_t>(1, 8 * config.ingest.max_request_body);
  return out;
}

HttpServer::HttpServer(LuxirNode& node, int threads, int port, int64_t streamBufferBytes,
                       std::chrono::milliseconds shardIdlePeriod)
  : node(node), nthreads(threads > 0 ? threads : std::max(1, oneapi::tbb::info::default_concurrency())),
    arenaEntrants(node, nthreads, "HttpServer"), requestedPort(port),
    // Clamp to >= 1: a non-positive high-water mark (misconfiguration) would
    // pause every reply while the drain check (queuedBytes <= low) never fires.
    streamBufferBytes_(std::max<int64_t>(1,
        streamBufferBytes > 0 ? streamBufferBytes
                              : node.getConfig().server.stream_buffer_bytes)),
    shardIdlePeriod(shardIdlePeriod), limits(HttpLimits::resolve(node.getConfig())) {}


HttpServer::~HttpServer() { shutdown(); }

void HttpServer::start() {
  if (started) return;
  shutdownRequested.store(false, std::memory_order_release);

  tcp::endpoint ep(net::ip::make_address(host), (unsigned short)requestedPort);

  registry = std::make_shared<HttpSessionRegistry>();
  shards.reserve(nthreads);
  for (int i = 0; i < nthreads; i++) {
    shards.push_back(std::make_shared<HttpIoShard>());
  }

  acceptor.emplace(acceptIoc);
  acceptor->open(ep.protocol());
  acceptor->set_option(net::socket_base::reuse_address(true));
  acceptor->bind(ep);
  acceptor->listen(net::socket_base::max_listen_connections);
  port_ = acceptor->local_endpoint().port();

  acceptRetryTimer.emplace(acceptIoc);
  acceptBackoff = std::chrono::milliseconds(0);
  doAccept();
  // Snapshot pins are taken through the replication routes, so only a listener
  // that serves them expires them.
  if (serves(role, ListenerSurface::ADMIN)) {
    replicationTimer.emplace(acceptIoc);
    armReplicationExpiry();
  }

  if (tlsConfig) {
    tlsTimer.emplace(acceptIoc);
    armTlsReload();
  }

  // Shard threads spawn on first connection assignment. Shard 0 stays warm
  // after that first use; other shards exit after their independent idle
  // linger and can be spawned again by a later assignment.
  acceptThread = std::thread([this] {
    nameThisThread("luxir_accept");
    runHttpContext(acceptIoc, "http.accept");
  });
  started = true;
  LOG_INFO("HTTP server listening on {}:{} ({}{}, max {} connections)", host, port_, listenerRoleName(role),
           tls ? ", TLS" : "", limits.maxConnections);
}

namespace {

std::string readTlsFiles(const TlsConfig& config) {
  std::string all;
  for (const auto& path : {config.cert, config.key, config.ca}) {
    std::ifstream in(path, std::ios::binary);
    all.append(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    all.push_back('\0');
  }
  return all;
}

} // namespace

void HttpServer::listenTls(const TlsConfig& config, std::chrono::milliseconds interval) {
  // Read before loading: a change in between is then seen by the first reload.
  tlsFiles = readTlsFiles(config);
  tls = makeServerTlsContext(config);
  tlsConfig = config;
  tlsInterval = interval;
}

void HttpServer::armTlsReload() {
  if (shutdownRequested.load(std::memory_order_acquire)) return;
  tlsTimer->expires_after(tlsInterval);
  tlsTimer->async_wait([this](beast::error_code ec) {
    if (ec || shutdownRequested.load(std::memory_order_acquire)) return;
    try {
      auto files = readTlsFiles(*tlsConfig);
      if (files != tlsFiles) {
        tls = makeServerTlsContext(*tlsConfig);
        tlsFiles = std::move(files);
        LOG_INFO("HTTP server on port {} reloaded its TLS files", port_);
      }
    } catch (const std::exception& e) {
      LOG_LIMITED(LOG_WARN, "HTTP server on port {} keeps its previous TLS certificate: {}", port_, e.what());
    }
    armTlsReload();
  });
}

void HttpServer::armReplicationExpiry() {
  if (shutdownRequested.load(std::memory_order_acquire)) return;
  replicationTimer->expires_after(std::chrono::milliseconds(std::min(node.getConfig().replication.pin_idle_timeout_ms,
      node.getConfig().replication.follower_timeout_ms) / 2));
  replicationTimer->async_wait([this](beast::error_code ec) {
    if (ec || shutdownRequested.load(std::memory_order_acquire)) return;
    // The guard joins this control task before the accept context can exit.
    auto guard = net::make_work_guard(acceptIoc);
    auto expire = [this, guard = std::move(guard)] {
      try {
        for (const auto& entry : node.collectionEntries()) {
          if (entry.error.empty()) entry.collection->getShard()->getSnapshots().expire();
        }
        node.getReplication().expire();
        node.collections().expireRetirements();
        Signal::emit("replicationExpiryTick");
      } catch (...) { logCurrentException({"replication.expire", {}, {}, {}}); }
      // Reserved: the expiry timer must re-arm under memory pressure too.
      net::post(acceptIoc, net::bind_allocator(expiryAllocator, [this, guard] { armReplicationExpiry(); }));
    };
    try {
      node.getControlExecutor().enqueue(expire);  // copies; expire stays valid if this throws
    } catch (...) {
      expire();
    }
  });
}

void HttpServer::armShardIdle(std::size_t idx) {
  assert(idx != 0);
  HttpIoShard* shard = shards[idx].get();
  std::uint64_t observedEpoch = shard->activityEpoch.load(std::memory_order_acquire);
  shard->idleTimer.expires_after(shardIdlePeriod);
  // The server owns every shard until shutdown has joined and drained all
  // contexts. Keep maintenance handlers non-owning so a stopped context cannot
  // retain its own shard.
  shard->idleTimer.async_wait([this, shard, idx, observedEpoch](beast::error_code ec) {
    if (shutdownRequested.load(std::memory_order_acquire)) return;
    if (ec) return;

    int64_t live = shard->liveConnections.load(std::memory_order_acquire);
    std::uint64_t currentEpoch = shard->activityEpoch.load(std::memory_order_acquire);
    if (live == 0 && currentEpoch == observedEpoch) return;
    armShardIdle(idx);
  });
}

void HttpServer::spawnShard(std::size_t idx) {
  auto shard = shards[idx];
  assert(!shard->thread.joinable());
  if (idx == 0) {
    if (!shard->floorGuard) shard->floorGuard.emplace(shard->ioc.get_executor());
  } else if (!shutdownRequested.load(std::memory_order_acquire)) {
    armShardIdle(idx);
  }
  // A close-window accept can spawn after this shard's cancel handler ran.
  // During shutdown its session and queued handlers are the only work needed;
  // arming a new linger timer here would delay join by the full idle period.

  shard->thread = std::thread([this, shard, idx] {
    runningShardThreads.fetch_add(1, std::memory_order_relaxed);
    node.metrics->httpThreads.fetch_add(1, std::memory_order_relaxed);
    char name[16];
    snprintf(name, sizeof(name), "luxir_http_%zu", idx);
    nameThisThread(name);
    runHttpContext(shard->ioc, "http.worker");
    runningShardThreads.fetch_sub(1, std::memory_order_relaxed);
    node.metrics->httpThreads.fetch_sub(1, std::memory_order_relaxed);
    // Reserved: a runner that cannot report its exit is never joined.
    net::post(acceptIoc, net::bind_allocator(shard->exitAllocator, [this, idx] { shardExited(idx); }));
  });
}

void HttpServer::shardExited(std::size_t idx) {
  auto shard = shards[idx];
  assert(shard->thread.joinable());
  // The runner has finished ioc.run() before posting this notification, but it
  // may still be returning from net::post, so join can briefly wait.
  shard->thread.join();
  shard->ioc.restart();
  if (shard->liveConnections.load(std::memory_order_acquire) > 0) spawnShard(idx);
}

void HttpServer::doAccept() {
  // Least-connections assignment, preferring an already-running shard on
  // ties. Sequential short-lived connections therefore reuse one warm
  // thread instead of round-robin spawning every shard, while concurrent
  // connections still fan out one per shard. Also balances better than
  // round-robin for long-lived connections of unequal lifetime. Counts are
  // exact enough: assignment happens only here, and a stale decrement just
  // delays reuse by one accept.
  std::size_t idx = 0;
  auto score = [this](std::size_t i) {
    return std::pair<int64_t, int>(
        shards[i]->liveConnections.load(std::memory_order_relaxed),
        shards[i]->thread.joinable() ? 0 : 1);
  };
  for (std::size_t i = 1; i < shards.size(); i++) {
    if (score(i) < score(idx)) idx = i;
  }
  auto shard = shards[idx];
  acceptor->async_accept(shard->ioc.get_executor(),
      [this, shard, idx](beast::error_code ec, tcp::socket sock) {
        if (ec == net::error::operation_aborted) return;  // shutting down
        if (ec) { retryAccept(ec); return; }
        acceptBackoff = std::chrono::milliseconds(0);
        int64_t open = 0;
        for (const auto& s : shards) open += s->liveConnections.load(std::memory_order_relaxed);
        if (limits.maxConnections >= 0 && open >= limits.maxConnections) {
          // Refuse without a session: closing at once frees the descriptor
          // before any request state exists.
          node.metrics->add(MetricHttpEvent::CONNECTION_REJECTED);
          beast::error_code closeError;
          sock.close(closeError);
          logAcceptEvent("HTTP connection limit (server.http.max-connections=" +
                         std::to_string(limits.maxConnections) + ") reached; closing new connections");
        } else {
          try {
            // Small request/response exchanges on a keep-alive connection stall
            // ~40ms per round trip under Nagle + delayed ACK; disable Nagle like
            // every HTTP server does.  Best-effort: an ec here is not fatal.
            beast::error_code nde;
            sock.set_option(tcp::no_delay(true), nde);
            shard->activityEpoch.fetch_add(1, std::memory_order_release);
            shard->liveConnections.fetch_add(1, std::memory_order_release);
            std::shared_ptr<HttpSession> session;
            try {
              session = std::make_shared<HttpSession>(shard, std::move(sock), node, registry,
                                                      streamBufferBytes_, limits, role, tls);
            } catch (...) {
              // No session owns the count its destructor would release.
              shard->liveConnections.fetch_sub(1, std::memory_order_release);
              throw;
            }
            // Only the accept thread spawns and reaps. joinable() therefore means
            // spawned and not yet reaped; the runner may already have returned.
            // shardExited() respawns if this assignment lands in that window.
            if (!shard->thread.joinable()) spawnShard(idx);
            session->run();
          } catch (...) { logCurrentException({"http.accept", {}, {}, {}}); }
        }
        if (acceptor && acceptor->is_open()) doAccept();
      });
}

// A failed accept (EMFILE, ENFILE, ENOBUFS, ...) leaves the connection
// queued and the acceptor readable, so accepting again at once would spin a
// core until descriptors free up. Back off exponentially, 10 ms to 1 s.
void HttpServer::retryAccept(const boost::system::error_code& ec) {
  node.metrics->add(MetricHttpEvent::ACCEPT_ERROR);
  acceptBackoff = std::clamp(acceptBackoff * 2, std::chrono::milliseconds(10), std::chrono::milliseconds(1000));
  logAcceptEvent("HTTP accept failed: " + ec.message() + "; retrying in " +
                 std::to_string(acceptBackoff.count()) + " ms");
  if (!acceptor || !acceptor->is_open()) return;
  acceptRetryTimer->expires_after(acceptBackoff);
  acceptRetryTimer->async_wait([this](beast::error_code waitError) {
    if (waitError || shutdownRequested.load(std::memory_order_acquire)) return;
    if (acceptor && acceptor->is_open()) doAccept();
  });
}

// At most one warning per 10 s; the next one counts what was suppressed.
void HttpServer::logAcceptEvent(const std::string& message) {
  auto now = std::chrono::steady_clock::now();
  if (now < nextAcceptLog) { ++unloggedAcceptEvents; return; }
  nextAcceptLog = now + std::chrono::seconds(10);
  if (unloggedAcceptEvents) LOG_WARN("{} ({} similar events not logged)", message, unloggedAcceptEvents);
  else LOG_WARN("{}", message);
  unloggedAcceptEvents = 0;
}

void HttpServer::shutdown() {
  if (!started) return;
  // Must be driven from a non-io thread: we join the io threads below, so a
  // self-call would deadlock.  Current callers (main / test thread, destructor)
  // satisfy this; assert to catch a future io-thread caller.
#ifndef NDEBUG
  assert(acceptThread.get_id() != std::this_thread::get_id()
         && "HttpServer::shutdown() must not be called from the accept thread");
  for (auto& shard : shards) {
    assert(shard->thread.get_id() != std::this_thread::get_id()
           && "HttpServer::shutdown() must not be called from an io thread");
  }
#endif

  // 1) Tell every idle timer to retire, regardless of whether its completion
  //    races cancellation. The cancel handlers are non-owning; virgin or
  //    already-parked contexts execute them in the final inline drain.
  shutdownRequested.store(true, std::memory_order_release);
  for (auto& shard : shards) {
    HttpIoShard* shardPtr = shard.get();
    net::post(shard->ioc, [shardPtr] {
      try {
        shardPtr->idleTimer.cancel();
      } catch (...) {
        // The shutdown flag still prevents a later completion from rearming.
        // steady_timer offers no error_code cancel overload in this Boost.
      }
    });
  }

  // 2) Close the registry gate before asking the accept loop to stop. A
  //    connection accepted in the close window then self-closes in run().
  //    Snapshot live sessions while holding the same gate, keeping them alive
  //    until their close has been posted.
  std::vector<std::shared_ptr<HttpSession>> live;
  {
    std::lock_guard<std::mutex> lk(registry->mtx);
    registry->shuttingDown = true;
    for (auto& w : registry->sessions) if (auto s = w.lock()) live.push_back(std::move(s));
  }

  // 3) Stop accepting. The accept context has one runner, so this is serialized
  //    with the accept loop without a strand.
  if (acceptor) {
    net::post(acceptor->get_executor(), [this] {
      beast::error_code ec;
      if (replicationTimer) replicationTimer->cancel();
      if (tlsTimer) tlsTimer->cancel();
      if (acceptRetryTimer) acceptRetryTimer->cancel();
      if (acceptor) acceptor->close(ec);
    });
  }

  // 4) Close each live connection, then drop our refs. Closing unblocks idle
  //    reads; in-flight queries keep the io_context alive via their work guards
  //    until they finish (and release their response arenas).
  for (auto& s : live) s->closeFromServer();
  live.clear();
  Signal::emit("httpSessionsClosing", this);

  // The accept loop must be quiescent before shutdown releases shard 0's floor
  // guard or joins workers: a successful accept racing the close can still
  // assign a connection and spawn a shard.
  if (acceptThread.joinable()) acceptThread.join();
#ifndef NDEBUG
  assert(!acceptThread.joinable());
#endif

  // 5) Release shard 0's permanent floor guard, then join every runner. Other
  //    shards are held only by real io work, their idle timer, and ShardPins.
  //    Never call stop(): uninvoked handlers hold sessions which co-own their
  //    shard, creating a retention cycle instead of a clean teardown.
  if (!shards.empty()) shards[0]->floorGuard.reset();
  for (auto& shard : shards) {
    if (shard->thread.joinable()) shard->thread.join();
#ifndef NDEBUG
    assert(!shard->thread.joinable());
#endif
  }

  // 6) A runner can return just before a connection or maintenance handler is
  //    posted, leaving work queued on a stopped context. With every dedicated
  //    runner joined, drain every shard inline without filtering by its prior
  //    thread state.
  for (auto& shard : shards) {
    if (shard->ioc.stopped()) shard->ioc.restart();
    shard->ioc.run();
  }
#ifndef NDEBUG
  assert(runningShardThreads.load(std::memory_order_relaxed) == 0);
#endif

  // The acceptor and registry may only be released after every executor that
  // references them has drained. Sessions can briefly outlive this point on an
  // arena thread; they co-own the registry and shard they need for destruction.
  replicationTimer.reset();
  tlsTimer.reset();
  acceptRetryTimer.reset();
  acceptor.reset();
  registry.reset();
  shards.clear();
  started = false;
}

} // namespace luxir
