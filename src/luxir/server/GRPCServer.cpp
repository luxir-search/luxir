// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0


#include <string>
#include <algorithm>
#include <cstddef>
#include <deque>
#include <limits>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>
#include <grpcpp/alarm.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/generic/async_generic_service.h>
#include <grpcpp/health_check_service_interface.h>
#include <grpcpp/impl/server_builder_option.h>
#include <grpcpp/resource_quota.h>
#include <grpcpp/ext/proto_server_reflection_plugin.h>
#include <grpcpp/security/server_credentials.h>
#include <grpcpp/security/tls_certificate_provider.h>
#include <grpcpp/security/tls_credentials_options.h>
#include <grpcpp/support/byte_buffer.h>
#include <hpp_proto/grpc/serialization.hpp>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/task_group.h>

#include "GRPCServer.h"
#include "LuxirNode.h"
#include "UpdateSubmission.h"
#include "luxir/api/padded_input.h"
#include "luxir/util/luxir_util.h"
#include "luxir/util/TaggedPtr.h"
#include "luxir/util/thread.h"
#include "luxir/util/proto.h"
#include "luxir/util/Signal.h"
#include "luxir/server/CommitWaits.h"
#include "luxir/server/DocRequests.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/ErrorLog.h"
#include "luxir/server/Tls.h"
#include "RpcStatus.h"
#include "RequestId.h"
#include "ProtoUpdateMessage.h"
#include "Stats.h"
#include "luxir/schema/Schema.h"
#include "luxir_descriptors.h"


namespace luxir {
// TODO - use a different logger for RPC stuff some point
// redefine DEBUG to TRACE level which shouldn't currently be logged!
#define GRPC_DEBUG LOG_TRACE
// #define GRPC_DEBUG LOG_DEBUG

GRPCServer::GRPCServer(LuxirNode& node, int nthreads, int port, int64_t streamBufferBytes)
  : drainTimeout(std::max<int64_t>(0, node.getConfig().server.drain_timeout_ms)),
    luxirNode(node), startLatch(1), startLatchThreads(nthreads), nthreads(nthreads), requestedPort(port),
    // Clamp to >= 1: a non-positive high-water mark (misconfiguration) would
    // pause every reply while the drain check (queuedBytes <= low) never fires.
    streamBufferBytes_(std::max<int64_t>(1,
        streamBufferBytes > 0 ? streamBufferBytes
                              : node.getConfig().server.stream_buffer_bytes)) {
}

// NOTE: as of gRPC 1.39 there is a new C++ async callback API: https://github.com/grpc/grpc/pull/25728 in addition to an EventEngine
// interface that may help with integration with external event loops.

namespace {

// gRPC registers its reflection plugin process-wide. Remove it from builders
// whose listener does not offer reflection, before the typed services start.
class DisableReflection : public grpc::ServerBuilderOption {
public:
  void UpdateArguments(grpc::ChannelArguments*) override {}
  void UpdatePlugins(std::vector<std::unique_ptr<grpc::ServerBuilderPlugin>>* plugins) override {
    std::erase_if(*plugins, [](const auto& plugin) {
      return dynamic_cast<grpc::reflection::ProtoServerReflectionPlugin*>(plugin.get()) != nullptr;
    });
  }
};

// Plaintext, or TLS from the listener's TlsConfig.  The certificate files are
// watched, so a renewed certificate is picked up without a restart.  They are
// loaded once here first: a bad file fails startup instead of every handshake.
std::shared_ptr<grpc::ServerCredentials> serverCredentials(const luxir::TlsConfig& tls) {
  if (!tls.enabled()) return grpc::InsecureServerCredentials();
  luxir::makeServerTlsContext(tls);  // validation only; throws naming the bad option
  constexpr unsigned kRefreshSeconds = 600;
  using grpc::experimental::FileWatcherCertificateProvider;
  auto identity = std::make_shared<FileWatcherCertificateProvider>(tls.key, tls.cert, kRefreshSeconds);
  auto options = grpc::experimental::TlsServerCredentialsOptions::Create(identity);
  if (!options.ok()) throw std::runtime_error("TLS: " + std::string(options.status().message()));
  if (!tls.ca.empty()) {
    options->set_root_certificate_provider(
        std::make_shared<FileWatcherCertificateProvider>(tls.ca, kRefreshSeconds));
    options->set_cert_request_type(GRPC_SSL_REQUEST_AND_REQUIRE_CLIENT_CERTIFICATE_AND_VERIFY);
  }
  options->set_min_tls_version(tls.min_version == "1.3" ? grpc_tls_version::TLS1_3
                                                        : grpc_tls_version::TLS1_2);
  return grpc::experimental::TlsServerCredentials(*options);
}

}  // namespace

bool luxir::GRPCServer::run() {
  // Until the worker latches are released, a failure must release them so
  // waitForStart() and the started workers do not wait forever.
  bool released = false;
  try {
    nameThisThread("luxir_grpc_main");

    // requestedPort 0 picks a free port (tests); the actual port is stored in
    // serverPort.  Below 0 there is no TCP listener.
    bool listenTcp = requestedPort >= 0;
    // A host like ::1 is shared with the HTTP listener, but gRPC takes host:port.
    bool bareIpv6 = bindHost.find(':') != std::string::npos && !bindHost.starts_with('[');
    std::string server_address = (bareIpv6 ? "[" + bindHost + "]" : bindHost) + ":" + std::to_string(requestedPort);

    std::shared_ptr<grpc::ServerCredentials> credentials;
    try {
      credentials = serverCredentials(tls);
      if (!unixPath.empty()) prepareUnixSocket(unixPath);
    } catch (const std::exception& e) {
      LOG_ERROR("GRPCServer: {}", e.what());
      startupFailed.store(true);
      released = true;
      startLatch.count_down();
      startLatchThreads.count_down(nthreads);
      return false;
    }

    // Process-wide settings that every builder reads. The listeners start
    // together, so they are set once, before the first builder.
    static std::once_flag once;
    std::call_once(once, [] {
      registerLuxirDescriptors();
      grpc::EnableDefaultHealthCheckService(true);
      grpc::reflection::InitProtoReflectionServerBuilderPlugin();
    });
    grpc::ServerBuilder builder;
    if (!luxirNode.getConfig().server.grpc.reflection || !serves(role, ListenerSurface::DATA_ADMIN)) {
      builder.SetOption(std::make_unique<DisableReflection>());
    }
    // There is no authentication: TLS (when configured) protects the transport,
    // and the admin service lives on its own listener so it can be firewalled.
    // A conflicting bind must fail instead of sharing traffic across roles.
    builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
    if (listenTcp) builder.AddListeningPort(server_address, credentials, &serverPort);
    if (!unixPath.empty()) builder.AddListeningPort(unixSocketAddress(unixPath), credentials);

    // gRPC's own default (4 MiB) is far below the HTTP buffered-body limit and
    // rejects ordinary update batches.  The send size stays at gRPC's default
    // (unlimited): search replies are streamed in bounded batches.
    const auto& config = luxirNode.getConfig();
    int64_t maxReceive = config.server.grpc.max_receive_message_size > 0
                             ? config.server.grpc.max_receive_message_size
                             : config.ingest.max_request_body;
    maxReceive = std::clamp<int64_t>(maxReceive, 1, std::numeric_limits<int>::max());
    builder.SetMaxReceiveMessageSize((int)maxReceive);

    // Transport-level bounds, below update admission: calls per connection,
    // and the memory gRPC's own buffers may take across connections.
    const auto& grpcConfig = config.server.grpc;
    if (grpcConfig.max_concurrent_streams > 0) {
      builder.AddChannelArgument(GRPC_ARG_MAX_CONCURRENT_STREAMS,
          (int)std::min<int64_t>(grpcConfig.max_concurrent_streams, std::numeric_limits<int>::max()));
    }
    if (grpcConfig.resource_quota_mb > 0) {
      grpc::ResourceQuota quota("luxir_grpc");
      quota.Resize((size_t)grpcConfig.resource_quota_mb * 1024 * 1024);
      builder.SetResourceQuota(quota);
    }

    // One generic service handles every method as raw bytes; dispatch is by RPC
    // path inside GenericCallData.  registerLuxirDescriptors() makes describe and
    // FileContainingSymbol work through the generated descriptor pool.  TODO:
    // add a descriptor-backed reflection service for ListServices, since the
    // stock plugin lists registered typed services and generic service leaves it
    // empty.
    builder.RegisterAsyncGenericService(&genericService);

    threadInfos.reserve(nthreads);

    // Give each thread a completion queue, but don't let them use it
    // before the server starts (implemented with startLatch)
    for (int i=0; i<nthreads; i++) {
      threadInfos.emplace_back();
      threadInfos.back().threadno = i;
      threadInfos.back().cq = builder.AddCompletionQueue(); // each thread gets it's own completion queue
    }

    {
      // A shutdown() that came first found no server to stop and would not stop
      // one built now: a sibling listener failed while this one was starting.
      std::lock_guard startLock(shutdownMutex);
      if (stopping.stop_requested()) {
        released = true;
        startLatch.count_down();
        startLatchThreads.count_down(nthreads);
        return false;
      }
      this->server = builder.BuildAndStart();
    }
    if (!server) {
      LOG_ERROR("GRPCServer failed to listen on {}{}{}", listenTcp ? server_address : "",
                listenTcp && !unixPath.empty() ? " and " : "",
                unixPath.empty() ? "" : unixSocketAddress(unixPath));
      startupFailed.store(true);
      released = true;
      startLatch.count_down();
      startLatchThreads.count_down(nthreads);
      return false;
    }
    if (!unixPath.empty()) {
      unixSocket = UnixSocketFile::claim(unixPath, unixMode);
      LOG_INFO("GRPCServer listening on {} (mode {:04o}, {}{}, max receive message size {} bytes)",
               unixSocketAddress(unixPath), (unsigned)unixMode, listenerRoleName(role),
               tls.enabled() ? ", TLS" : "", maxReceive);
    }
    if (listenTcp) {
      LOG_INFO("GRPCServer listening on {}:{} ({}{}, max receive message size {} bytes)",
               bindHost, serverPort, listenerRoleName(role), tls.enabled() ? ", TLS" : "", maxReceive);
    }

    threads.reserve(nthreads);
    for (int i=0; i<nthreads; i++) {
      Signal::emit("grpcWorkerStart", &i);
      threads.emplace_back([this,i]{ this->runThread(threadInfos[i]); });
    }

    // inform everyone that the server is up and running
    startLatch.count_down();
    released = true;
    startLatchThreads.wait();
    // A worker that failed to arm its acceptors leaves its queue unserved.
    if (startupFailed.load()) { shutdown(); return false; }
    // At this point the completion queues have all been created, but runThread() may not have continued (hence we have
    // not requested to the completion queue to handle certain messages.) If a client request comes in, it will still
    // wait to be handled (and then will be handled correctly.)  This was tested manually by adding a long sleep
    // in runThread() before requesting calls.

    // Wait for the server to shutdown. Note that some other thread must be
    // responsible for shutting down the server for this call to ever return.
    server->Wait();
    GRPC_DEBUG("server->Wait() returned!");
    return true;
  } catch (...) {
    logCurrentException({"grpc.start", {}, {}, {}});
    startupFailed.store(true);
    if (!released) {
      // Workers not yet created will never count down for themselves.
      startLatchThreads.count_down(nthreads - (std::ptrdiff_t)threads.size());
      startLatch.count_down();
    }
    shutdown();
    return false;
  }
}


class CallData {
public:
  // The tagged pointer is to enable adding extra correlation information outside of the internal state machine
  // of each CallData.  Useful for handling things like AsyncNotifyWhenDone so you can tell what operation
  // happened on this CallData.
  using TaggedPtrType = TaggedPtr<CallData>;

  void* make_tag(uint32_t tag=0) {
    return TaggedPtrType(this, tag).packedBitsAsVoid();
  }

  CallData(GRPCServer& server, GRPCServer::ThreadInfo& threadInfo) : server(server), threadInfo(threadInfo) {
    server.calls.fetch_add(1, std::memory_order_relaxed);
  }

  virtual ~CallData() {
    if (server.calls.fetch_sub(1, std::memory_order_acq_rel) == 1) server.calls.notify_all();
  }

  // The GRPC "tag" is a tagged pointer to this.  The pointer is unwrapped and proceed is called,
  // also passing the tag on "this".
  virtual void proceed(bool ok, uint32_t tag) = 0;

  GRPCServer& server;
  GRPCServer::ThreadInfo& threadInfo;
};


class GenericCallData;

// A routed method: how it parses the request bytes, runs the engine, and produces
// response bytes.  handle() is invoked once per inbound message (once for unary,
// repeatedly for client streams); it must arrange for call.respondRaw(...) to be
// called for each response and account for the responsesExpected++ the read loop
// did before calling it (respondRaw's finishCount, or decrementOutstanding()).
struct MethodEntry {
  void (*handle)(GenericCallData& call, grpc::ByteBuffer& readBuf);
  // Whether the method can write.  A read-only node refuses these at dispatch,
  // before any request bytes are read.  Storage refuses them too (see
  // ReadOnlyDirectory), but that backstop is for paths holding a Directory
  // directly - it is not a decent error for a caller.
  bool mutating = false;
  MetricOperation operation = MetricOperation::OTHER;
  // Many request messages on one call; a message's in-band failure does not
  // fail the call (searches and index batches count each message).
  bool clientStream = false;
  ListenerSurface surface = ListenerSurface::DATA;
  // Requests are updates admitted through the node's UpdateAdmission: a
  // streaming call reads its next message only while its own window and
  // the node have room.
  bool admitsUpdates = false;
};

static const MethodEntry* lookupMethod(const std::string& method);

using SearchReqProto = luxir::api::SearchRequest;
using UpdateReqProto = luxir::api::UpdateRequest;
using UpdateRespProto = luxir::api::UpdateResponse;
using SchemaReqProto = luxir::api::SchemaRequest;
using SchemaRespProto = luxir::api::SchemaResponse;
using CreateCollectionReqProto = luxir::api::CreateCollectionRequest;
using CreateCollectionRespProto = luxir::api::CreateCollectionResponse;
using DeleteCollectionReqProto = luxir::api::DeleteCollectionRequest;
using DeleteCollectionRespProto = luxir::api::DeleteCollectionResponse;
using StatsReqProto = luxir::api::StatsRequest;
using StatsRespProto = luxir::api::StatsResponse;
using CacheControlReqProto = luxir::api::CacheControlRequest;
using CacheControlRespProto = luxir::api::CacheControlResponse;

template <typename Message>
struct HppRequestState {
  std::vector<std::byte> wire;
  std::pmr::monotonic_buffer_resource resource;
  Message proto;
  ~HppRequestState() {
    if constexpr (std::is_same_v<Message, api::UpdateRequest>) Signal::emit("grpcUpdateBodyDestroyed");
  }
};

static grpc::Status dumpByteBuffer(grpc::ByteBuffer& buf, std::vector<std::byte>& wire) {
  std::vector<grpc::Slice> slices;
  auto status = buf.Dump(&slices);
  if (!status.ok()) {
    return status;
  }
  wire.clear();
  size_t size = 0;
  for (const auto& slice : slices) {
    size += slice.size();
  }
  wire.reserve(size + luxir::api::PADDED_PROTO_INPUT_BYTES);
  for (const auto& slice : slices) {
    const auto* data = (const std::byte*)slice.begin();
    wire.insert(wire.end(), data, data + slice.size());
  }
  wire.resize(size + luxir::api::PADDED_PROTO_INPUT_BYTES);
  return grpc::Status::OK;
}

static grpc::StatusCode grpcStatusCode(ErrorKind kind) {
  switch (kind) {
    case ErrorKind::INVALID_REQUEST: return grpc::StatusCode::INVALID_ARGUMENT;
    case ErrorKind::NOT_FOUND: return grpc::StatusCode::NOT_FOUND;
    case ErrorKind::ALREADY_EXISTS: return grpc::StatusCode::ALREADY_EXISTS;
    case ErrorKind::FAILED_PRECONDITION: return grpc::StatusCode::FAILED_PRECONDITION;
    case ErrorKind::RESOURCE_EXHAUSTED: return grpc::StatusCode::RESOURCE_EXHAUSTED;
    case ErrorKind::UNAVAILABLE: return grpc::StatusCode::UNAVAILABLE;
    case ErrorKind::INTERNAL:
    case ErrorKind::UNKNOWN: break;
  }
  return grpc::StatusCode::INTERNAL;
}

// The transport status for a classified failure: the kind's gRPC code, the
// message, and the luxir.Error packed into google.rpc.Status details so
// a generated client can read the stable code and kind.
static grpc::Status grpcStatus(const ErrorInfo& info) {
  grpc::StatusCode code = grpcStatusCode(info.kind);
  luxir::api::Error wire;
  wire.kind = (luxir::api::Error::Kind)info.kind;
  wire.code = info.code;
  wire.message = info.message;
  std::vector<std::pair<std::string_view, std::string_view>> fields(info.fields.begin(), info.fields.end());
  wire.fields = luxir::api::map_view<std::string_view, std::string_view>(
      std::span<const std::pair<std::string_view, std::string_view>>(fields));
  return grpc::Status(code, info.message, encodeRpcStatusDetails((int32_t)code, info.message, wire));
}

// `requestId` is the call's (from metadata), for the failure lines: a message
// that does not parse has no request_id of its own.
template <typename Message>
static bool parseRequest(grpc::ByteBuffer& buf, HppRequestState<Message>& state, std::string_view method,
                         std::string_view requestId) {
  auto grpcStatus = dumpByteBuffer(buf, state.wire);
  buf.Clear(); // state.wire now owns the request; do not retain duplicate transport slices.
  if (!grpcStatus.ok()) {
    LOG_ERROR("{}: failed to read request ByteBuffer: request_id={}: {}", method, requestId,
              grpcStatus.error_message());
    return false;
  }

  const size_t payloadSize = state.wire.size() - luxir::api::PADDED_PROTO_INPUT_BYTES;
  std::span<const std::byte> payload(state.wire.data(), payloadSize);
  if (!luxir::api::decode(state.proto, payload, state.resource)) {
    LOG_WARN("{}: failed to parse request: request_id={}", method, requestId);
    return false;
  }
  return true;
}

// Serialize a concrete message into an OWNED ByteBuffer (decoupled from any arena).
// The encoded bytes are handed to gRPC without a copy: the Slice takes ownership of
// the heap-allocated vector and frees it when the transport drops its last ref.
template <typename Message>
static grpc::ByteBuffer serializeToByteBuffer(const Message& msg) {
  auto v = std::make_unique<std::vector<std::byte>>();
  if (!luxir::api::encode(msg, *v)) {
    throw ApiError(ErrorKind::INTERNAL, "internal", "failed to serialize the response");
  }
  if (v->empty()) {
    grpc::Slice slice;
    return grpc::ByteBuffer(&slice, 1);
  }
  grpc::Slice slice(v->data(), v->size(),
                    [](void* p) { delete (std::vector<std::byte>*)p; }, v.get());
  v.release();
  return grpc::ByteBuffer(&slice, 1);
}


// Generic raw call: one state machine for every method, routed by RPC path.
//
// Generalizes the Track-1 RawSearcherSearchStreamingCall onto grpc::AsyncGenericService.
// Every RPC - unary or streaming - is handled as a raw ByteBuffer stream: outgoing
// bytes are OWNED here (writeBuffer + pending), fully
// decoupled from any request/response arena, so handlers do eager cleanup with no
// post-write callback. A unary RPC is just a stream with one read + one write.
class GenericCallData : public CallData {
public:
  // The status of last resort when even building an error status fails.
  grpc::Status emergencyStatus{grpc::StatusCode::INTERNAL, "request failed"};
  MetricScope requestMetric;
  std::atomic<int> metricErrorKind{-1};  // the first ErrorKind, or -1
  std::stop_source waitCancellation{std::nostopstate};
  std::optional<std::stop_callback<std::function<void()>>> serverCancellation;
  grpc::AsyncGenericService& genericService;
  grpc::GenericServerContext genericCtx;
  grpc::GenericServerAsyncReaderWriter readerWriter;  // ServerAsyncReaderWriter<ByteBuffer,ByteBuffer>
  grpc::ByteBuffer readBuf;  // incoming raw request bytes
  // The client's x-request-id metadata, sanitized; set on CONNECT, before any
  // message is read. A message's own request_id takes precedence over it.
  std::string requestId;

  const MethodEntry* methodEntry = nullptr;  // resolved on CONNECT from the RPC path

  const int64_t highWater;  // response flow control: pause producers above this
  const int64_t lowWater;   // ... and resume them below this

  std::mutex mutex;
  // protected by mutex:
  std::deque<grpc::ByteBuffer> pending;  // buffered outgoing responses (owned bytes)
  grpc::ByteBuffer writeBuffer;          // bytes of the in-flight write; kept alive until WRITE completes
  int64_t queuedBytes = 0;               // bytes in pending + writeBuffer
  std::vector<std::function<void()>> drainWaiters;  // parked producer resumes
  bool errored = false;
  bool readsDone = false;
  bool readOutstanding = false;
  bool writeOutstanding = false;
  bool finishSent = false;
  // Serializes async request execution per call: while a dispatched request is
  // active the next READ is not re-armed, so pipelined requests on one stream
  // execute (and respond) in order.  rearmPending marks a READ whose re-arm
  // was deferred to the active request's completion.
  bool requestActive = false;
  bool rearmPending = false;
  // Update streams: updates submitted and not yet answered (bounded by
  // updateWindow), and whether a resume is parked on the node's admission.
  int64_t updatesInFlight = 0;
  bool admissionWaiting = false;
  int32_t responsesExpected = 0;
  grpc::Status finishStatus = grpc::Status::OK;
  // Engaged when a non-cq thread needs maybeSendFinish() to run: the KICK tag
  // hands evaluation to this call's cq thread, the only thread allowed to
  // initiate Finish (a Finish initiated elsewhere could race the FINISH
  // completion deleting this object).  While engaged, Finish is held off so
  // the in-flight alarm tag can never dangle.  The alarm is reserved with the
  // call, so a kick under memory pressure needs no allocation of its own.
  grpc::Alarm finishAlarm;
  bool finishKick = false;

  bool doneReceived = false;
  bool finishReceived = false;
  // An UpdateStream's first message was admitted: later ones are batches of
  // running work (MemoryPressure::Work::UPDATE_BATCH).
  bool updateAdmitted = false;
  enum CallTags { READ = 1, WRITE = 2, FINISH = 3, CONNECT = 4, KICK = 5, DONE = 6 };

  // A resume parked on the node's UpdateAdmission outlives nothing: the
  // call clears `call` under the slot's mutex as it is deleted, and a resume
  // holds that mutex while it touches the call.
  struct AdmissionSlot {
    std::mutex mutex;
    GenericCallData* call;
    explicit AdmissionSlot(GenericCallData* call) : call(call) {}
  };
  std::shared_ptr<AdmissionSlot> admissionSlot;
  const int64_t updateWindow;

  GenericCallData(GRPCServer& server, grpc::AsyncGenericService& genericService, GRPCServer::ThreadInfo& threadInfo)
      : CallData(server, threadInfo), genericService(genericService), readerWriter(&genericCtx),
        highWater(server.streamBufferBytes()), lowWater(server.streamBufferBytes() / 2),
        updateWindow(std::max<int64_t>(1, server.getLuxirNode().getConfig().ingest.inflightBatches(
            server.getLuxirNode().getWorkers()))) {
    genericCtx.AsyncNotifyWhenDone(make_tag(DONE));
    genericService.RequestCall(&genericCtx, &readerWriter, threadInfo.cq.get(), threadInfo.cq.get(), make_tag(CONNECT));
  }

  ~GenericCallData() override {
    if (!admissionSlot) return;
    const std::lock_guard<std::mutex> lock(admissionSlot->mutex);
    admissionSlot->call = nullptr;
  }

  // Records the call's first error; any thread may report it.
  void metricError(ErrorKind kind) {
    int none = -1;
    metricErrorKind.compare_exchange_strong(none, (int)kind, std::memory_order_relaxed);
  }

  // A cancelled call or a stopping server ends the call's work.
  void enableWaitCancellation() {
    if (serverCancellation) return;
    waitCancellation = std::stop_source{};
    serverCancellation.emplace(server.stopToken(), [this] { waitCancellation.request_stop(); });
    if (doneReceived && genericCtx.IsCancelled()) waitCancellation.request_stop();
  }

  void createNew() {
    new GenericCallData(server, genericService, threadInfo);
  }

  // mutex held
  void doWrite(grpc::ByteBuffer&& buf) {
    assert(!writeOutstanding);
    writeOutstanding = true;
    writeBuffer = std::move(buf);  // retain bytes for the duration of the async write
    readerWriter.Write(writeBuffer, make_tag(WRITE));
  }

  // mutex held; must only run on this call's cq thread (see finishKick).
  void maybeSendFinish() {
    if (!finishSent && !finishKick && readsDone && pending.empty() && !writeOutstanding &&
        responsesExpected <= 0) {
      finishSent = true;
      readerWriter.Finish(finishStatus, make_tag(FINISH));
    }
  }

  // mutex held; callable from any thread.  Schedules maybeSendFinish() on this
  // call's cq thread via an immediately-expiring alarm.
  void kickFinish() noexcept {
    if (finishSent || finishKick) return;
    try {
      finishKick = true;
      finishAlarm.Set(threadInfo.cq.get(), gpr_now(GPR_CLOCK_MONOTONIC), make_tag(KICK));
    } catch (...) {
      finishKick = false;
      LOG_ERROR("gRPC finish notification failed");
    }
  }

  /// Enqueue an owned response (one outstanding write at a time).
  /// Returns the call's buffered (not-yet-written) response bytes - the
  /// producer's flow-control signal (compare against highWater) - or -1 if the
  /// call has errored and the response was dropped.
  /// NOTE: with finishCount>0 this may eventually delete "this" on another thread,
  /// so make it the last use of "this" in the caller.
  int64_t respondRaw(grpc::ByteBuffer&& buf, int32_t finishCount = 1) {
    std::unique_lock lock(mutex);
    responsesExpected -= finishCount;
    if (finishCount > 0) requestCompleted();
    if (errored) {
      // Client is gone: drop the bytes.  The finish accounting above must still
      // take effect, but Finish may only be initiated from the cq thread - kick
      // it over there.
      kickFinish();
      return -1;
    }
    const int64_t length = (int64_t)buf.Length();
    server.getLuxirNode().metrics->add(MetricTransportCounter::SENT_BYTES, MetricTransport::GRPC, length);
    if (writeOutstanding) {
      try {
        pending.emplace_back(std::move(buf));
      } catch (...) {
        finishStatus = grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, {});
        metricError(ErrorKind::RESOURCE_EXHAUSTED);
        errored = true;
        readsDone = true;
        auto waiters = std::move(drainWaiters);
        auto& arena = server.getLuxirNode().getTaskArena();
        // The outstanding WRITE evaluates Finish on the CQ thread. After
        // unlock it can delete this call, so use only locals to wake waiters.
        lock.unlock();
        for (auto& w : waiters) enqueueResume(arena, std::move(w));
        return -1;
      }
    } else {
      doWrite(std::move(buf));
    }
    queuedBytes += length;
    return queuedBytes;
  }

  // mutex held.  The active async request sent its final response: allow the
  // next pipelined request to be read, re-arming the READ if proceed() already
  // deferred one to us.  On an update stream every final response answers
  // one of its updates in flight.
  void requestCompleted() {
    requestActive = false;
    if (updatesInFlight > 0) updatesInFlight--;
    maybeRearm();
  }

  // mutex held.  Re-arms a deferred READ once nothing holds it back.
  void maybeRearm() {
    if (rearmPending && !readsDone && !finishSent && !requestActive && mayReadNext()) {
      rearmPending = false;
      readRequest();
    }
  }

  // mutex held.  Whether the next message may be read now.  An update stream
  // reads only while it has fewer than updateWindow updates in flight (an
  // answer re-arms it) and the node's admission has room; otherwise it parks
  // a resume there and reads nothing - the client's sends back up through
  // HTTP/2 flow control, and no thread waits.
  bool mayReadNext() {
    if (!methodEntry || !methodEntry->admitsUpdates || !methodEntry->clientStream) return true;
    if (updatesInFlight >= updateWindow || admissionWaiting) return false;
    if (!admissionSlot) {
      try {
        admissionSlot = std::make_shared<AdmissionSlot>(this);
      } catch (...) {
        return true;  // read on rather than strand the stream
      }
    }
    auto resume = [slot = admissionSlot] {
      const std::lock_guard<std::mutex> slotLock(slot->mutex);
      if (slot->call == nullptr) return;
      const std::lock_guard<std::mutex> lock(slot->call->mutex);
      slot->call->admissionWaiting = false;
      slot->call->maybeRearm();
    };
    if (server.getLuxirNode().getUpdateAdmission().whenAvailable(std::move(resume))) return true;
    admissionWaiting = true;
    return false;
  }

  // Callable from any thread.  Parks a paused producer's resume callback; it is
  // handed to the task arena once buffered bytes drop below the low-water mark,
  // or immediately if the call has already drained or errored (the resumed
  // producer's next respondRaw then observes the error).
  void whenDrained(std::function<void()> resume) {
    bool paused = false;
    {
      const std::lock_guard<std::mutex> lock(mutex);
      if (!errored && queuedBytes > lowWater) {
        server.getLuxirNode().metrics->add(MetricTransportCounter::STREAM_PAUSES, MetricTransport::GRPC);
        drainWaiters.push_back(std::move(resume));
        paused = true;
      }
    }
    if (paused) {
      // Outside the lock: the cq thread drains under it, and a log write can block.
      LOG_LIMITED(LOG_INFO, "gRPC response stream paused: a client reads slower than its results are produced "
                  "(buffer full at server.stream-buffer-bytes)");
      return;
    }
    enqueueResume(std::move(resume));
  }

  // Callable from any thread: finish evaluation goes through kickFinish so
  // Finish is only ever initiated on this call's cq thread.
  void decrementOutstanding(int32_t finishCount = 1) {
    const std::lock_guard<std::mutex> lock(mutex);
    responsesExpected -= finishCount;
    kickFinish();
  }

  // Callable from any thread (see decrementOutstanding).
  // Ends the call with `status` once every response already accepted has
  // been written: no further requests are read, but nothing accepted is
  // dropped, so a client of a multiplexed UpdateStream still sees the
  // acknowledgements that preceded the failure, then the terminal status.
  void finishWithError(const ErrorInfo& info, int32_t finishCount = 1) {
    metricError(info.kind);
    finishWithError(grpcStatus(info), finishCount);
  }
  void finishWithError(grpc::Status status, int32_t finishCount = 1) {
    std::vector<std::function<void()>> waiters;
    {
      const std::lock_guard<std::mutex> lock(mutex);
      responsesExpected -= finishCount;
      readsDone = true;
      finishStatus = std::move(status);
      kickFinish();
      waiters = std::move(drainWaiters);
    }
    for (auto& w : waiters) enqueueResume(std::move(w));
  }

  void writeFinished(bool ok) {
    std::vector<std::function<void()>> waiters;
    {
      const std::lock_guard<std::mutex> lock(mutex);
      if (!ok) { errored = true; readsDone = true; }
      assert(writeOutstanding);
      writeOutstanding = false;
      queuedBytes -= (int64_t)writeBuffer.Length();
      writeBuffer.Clear();  // release the bytes we just wrote
      if (errored) {
        dropPending();  // don't chain doomed writes into a dead stream
      }
      if (!pending.empty()) {
        grpc::ByteBuffer next = std::move(pending.front());
        pending.pop_front();
        doWrite(std::move(next));
      } else {
        maybeSendFinish();
      }
      if (errored || queuedBytes <= lowWater) waiters = std::move(drainWaiters);
    }
    // Outside the lock: wake paused producers (below low-water, or so an
    // errored call's requests can finish and be freed).
    for (auto& w : waiters) enqueueResume(std::move(w));
  }

  // mutex held
  void dropPending() {
    for (const auto& p : pending) queuedBytes -= (int64_t)p.Length();
    pending.clear();
  }

  // Only inside a catch block, from any thread: logs the in-flight exception
  // and ends the call with its classified status.  If even the status cannot
  // be built, the call ends with emergencyStatus; if ending it fails, it is
  // cancelled.
  void failCurrentException(int32_t finishCount = 1, ErrorContext context = {}) noexcept {
    context.operation = genericCtx.method();
    if (context.requestId.empty()) context.requestId = requestId;
    logCurrentException(context);
    grpc::Status status;
    try {
      auto info = currentExceptionInfo(ErrorKind::INTERNAL);
      metricError(info.kind);
      status = grpcStatus(info);
    } catch (...) {
      metricError(ErrorKind::INTERNAL);
      const std::lock_guard<std::mutex> lock(mutex);
      status = std::move(emergencyStatus);
    }
    try { finishWithError(std::move(status), finishCount); }
    catch (...) { genericCtx.TryCancel(); }
  }

  // Runs `fn` on `executor` (the task arena or the control executor).  The
  // callback keeps ownership of the completion until the enqueue succeeds;
  // if it fails, `fn` runs inline, which gRPC replies support from any
  // thread.  A throw from `fn` ends the call instead of escaping.
  template<class Executor, class F>
  void enqueueCompletion(Executor& executor, F fn) noexcept {
    // task_arena::enqueue runs a const functor; `mutable` keeps one that
    // changes its own captures callable.
    struct Task {
      GenericCallData* call;
      mutable F fn;
      void operator()() const noexcept {
        try { fn(); } catch (...) { call->failCurrentException(); }
      }
    };
    std::optional<Task> completion;
    try {
      completion.emplace(Task{this, std::move(fn)});
      Signal::emit("grpcCompletionEnqueue");
      executor.enqueue(*completion);  // copies; completion stays valid if this throws
    } catch (...) {
      if (completion) (*completion)();
      else failCurrentException();
    }
  }

  // Must not throw: callers run inside cq event handlers (runThread has no
  // catch), and a lost resume strands its request forever - so an enqueue
  // allocation failure falls back to running the resume inline.
  void enqueueResume(std::function<void()> resume) {
    enqueueResume(server.getLuxirNode().getTaskArena(), std::move(resume));
  }

  static void enqueueResume(oneapi::tbb::task_arena& arena, std::function<void()> resume) {
    try {
      // Isolated like the search itself (SearchEngine::enqueueSubmit): a
      // parallel emitter's batch waits help only with its own tasks.
      arena.enqueue([resume] {  // copies; resume stays valid if this throws
        oneapi::tbb::this_task_arena::isolate(resume);
      });
    } catch (...) {
      if (resume) resume();
    }
  }

  // mutex held, or initial CONNECT before dispatching any work.
  void readRequest() {
    assert(!readOutstanding);
    readOutstanding = true;
    readBuf.Clear();
    readerWriter.Read(&readBuf, make_tag(READ));
  }

  // CQ thread only. An early error can finish while a stream read is pending;
  // its tag still owns the call even after DONE and FINISH have arrived.
  void deleteIfFinished() {
    if (!doneReceived || !finishReceived) return;
    { const std::lock_guard<std::mutex> lock(mutex); if (readOutstanding) return; }
    if (requestMetric.active()) {
      int kind = metricErrorKind.load(std::memory_order_relaxed);
      // A failed write means the client went away, as on HTTP.
      auto outcome = genericCtx.IsCancelled() || (errored && finishStatus.ok()) ? MetricOutcome::CANCELLED
          : kind >= 0 || !finishStatus.ok() ? MetricOutcome::ERROR : MetricOutcome::OK;
      if (outcome == MetricOutcome::ERROR) {
        server.getLuxirNode().metrics->requestError(MetricTransport::GRPC,
            kind >= 0 ? (ErrorKind)kind : ErrorKind::UNKNOWN);
      }
      requestMetric.finish(outcome);
    }
    delete this;
  }

  virtual void proceed(bool ok, uint32_t tag) noexcept override {
    // A handler that throws while dispatching still owes its response.
    bool dispatching = false;
    try {
      switch (tag) {
        case CONNECT:
          if (!ok) { delete this; break; }
          // re-arm a fresh acceptor before doing any work
          createNew();
          methodEntry = lookupMethod(genericCtx.method());
          if (auto it = genericCtx.client_metadata().find(grpc::string_ref(
                  kRequestIdMetadataKey.data(), kRequestIdMetadataKey.size()));
              it != genericCtx.client_metadata().end()) {
            requestId = sanitizeRequestId(std::string_view(it->second.data(), it->second.size()));
          }
          requestMetric.begin(*server.getLuxirNode().metrics, metricActivity(MetricTransport::GRPC,
              methodEntry ? methodEntry->operation : MetricOperation::OTHER));
          if (methodEntry == nullptr) {
            metricError(ErrorKind::NOT_FOUND);
            LOG_WARN("gRPC: no handler for method '{}' request_id={}", genericCtx.method(), requestId);
            readsDone = true;
            finishSent = true;
            readerWriter.Finish(grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "unknown method"), make_tag(FINISH));
            break;
          }
          if (!serves(server.getRole(), methodEntry->surface)) {
            metricError(ErrorKind::NOT_FOUND);
            readsDone = true;
            finishSent = true;
            readerWriter.Finish(grpc::Status(grpc::StatusCode::UNIMPLEMENTED,
                                             genericCtx.method() + wrongListenerSuffix(server.getRole())),
                                make_tag(FINISH));
            break;
          }
          if (methodEntry->mutating && server.getLuxirNode().readOnly()) {
            metricError(ErrorKind::FAILED_PRECONDITION);
            readsDone = true;
            finishSent = true;
            readerWriter.Finish(
                grpcStatus({ErrorKind::FAILED_PRECONDITION, "read_only",
                            "node is read-only (--read-only): " + genericCtx.method() +
                                " is not allowed"}),
                make_tag(FINISH));
            break;
          }
          {
            // A new update stream waits for room like the next message would.
            const std::lock_guard<std::mutex> lock(mutex);
            if (!mayReadNext()) { rearmPending = true; break; }
            readRequest();
          }
          break;
        case READ: {
          bool discard;
          {
            const std::lock_guard<std::mutex> lock(mutex);
            readOutstanding = false;
            if (!ok) readsDone = true;
            discard = readsDone || finishSent;
            if (discard) maybeSendFinish();
            // A response may arrive from another thread before handle returns.
            else responsesExpected++;
          }
          if (discard) { deleteIfFinished(); break; }
          server.getLuxirNode().metrics->add(MetricTransportCounter::RECEIVED_BYTES, MetricTransport::GRPC, readBuf.Length());
          dispatching = true;
          Signal::emit("grpcRequestDispatch");
          methodEntry->handle(*this, readBuf);
          dispatching = false;  // The handler now owns completion, possibly asynchronously.
          {
            const std::lock_guard<std::mutex> lock(mutex);
            if (readsDone || finishSent) break;
            if (requestActive || !mayReadNext()) {
              // Async request still running (or paused on flow control): defer
              // the next READ to its completion so pipelined requests on this
              // stream execute, and respond, in order.  An update stream past
              // its window or the node's admission defers it the same way.
              rearmPending = true;
              break;
            }
            readRequest();
          }
          break;
        }
        case WRITE:
          writeFinished(ok);
          break;
        case KICK: {
          // A non-cq thread requested a finish evaluation (ok is irrelevant -
          // even a cancelled alarm must clear finishKick so Finish can proceed).
          const std::lock_guard<std::mutex> lock(mutex);
          finishKick = false;
          maybeSendFinish();
          break;
        }
        case DONE:
          doneReceived = true;
          if (genericCtx.IsCancelled()) waitCancellation.request_stop();
          deleteIfFinished();
          break;
        case FINISH:
          finishReceived = true;
          deleteIfFinished();
          break;
        default:
          LOG_ERROR("Unknown tag {} on generic call {}", tag, (void*)this);
          break;
      }
    } catch (...) { failCurrentException(dispatching ? 1 : 0); }
  }
};


// Data-plane calls act in the caller's tenant: the default tenant until calls
// carry credentials. Administration requests may name a tenant.
static constexpr std::string_view kCallerTenant = {};

static void finishWithError(GenericCallData& call, const ErrorInfo& info) {
  call.finishWithError(info);
}

// What a request names, for its failure's log line: whichever of tenant,
// collection (or name) and request_id its message has.
template<class Request>
static ErrorContext requestContext(const Request& request) {
  ErrorContext context;
  if constexpr (requires { request.tenant; }) context.tenant = request.tenant;
  if constexpr (requires { request.collection; }) context.collection = request.collection;
  else if constexpr (requires { request.name; }) context.collection = request.name;
  if constexpr (requires { request.request_id; }) context.requestId = request.request_id;
  return context;
}

// A message without its own request_id takes the call's (x-request-id
// metadata), so the engine's log lines, its in-flight entry and the echo in
// its responses carry it. A message's own request_id wins.
template <class Message>
static void adoptCallRequestId(const GenericCallData& call, HppRequestState<Message>& state) {
  if (state.proto.request_id.empty() && !call.requestId.empty())
    state.proto.request_id = api::build::arenaStr(state.resource, call.requestId);
}

// Unary handlers run after request parsing, so an unclassified exception is
// the engine's; the request-class failures they meet (collection resolution,
// schema validation, read-only storage) are typed.
static void finishWithException(GenericCallData& call, const std::exception& e,
                                ErrorContext context = {}) {
  auto info = classifyException(e, ErrorKind::INTERNAL);
  context.operation = call.genericCtx.method();
  if (context.requestId.empty()) context.requestId = call.requestId;
  logError(info, context);
  finishWithError(call, info);
}


// ---- per-method handlers -------------------------------------------------

// A call deadline on the steady clock. gRPC reports a call without one as the far future.
static std::chrono::steady_clock::time_point steadyDeadline(std::chrono::system_clock::time_point deadline) {
  using Steady = std::chrono::steady_clock;
  auto remaining = deadline - std::chrono::system_clock::now();
  if (remaining > std::chrono::years(1)) return Steady::time_point::max();
  return Steady::now() + std::chrono::duration_cast<Steady::duration>(remaining);
}

// Runs one parsed search on `call`. `keepAlive` owns anything else the
// request's views borrow (a get-by-id request's ids and fields).
using OwnedArena = std::unique_ptr<google::protobuf::Arena, decltype(&releaseArena)>;

static void dispatchSearch(GenericCallData& call, OwnedArena ownedArena,
                           std::unique_ptr<HppRequestState<SearchReqProto>> requestState,
                           std::shared_ptr<void> keepAlive, std::chrono::steady_clock::time_point startTime) {
  // SearchRequest subclass whose reply() serializes to ByteBuffer and drops eagerly.
  class GRPCSearchRequest : public SearchRequest {
  public:
    GenericCallData* parent = nullptr;
    // Owns the padded request bytes and parse resource that `proto` (and the
    // op tree) borrow views of: submit() runs async on the task arena and a
    // flow-controlled emitter can outlive it, so the views must live until
    // done() releases this request.
    std::unique_ptr<HppRequestState<SearchReqProto>> requestState;
    std::shared_ptr<void> keepAlive;

    GRPCSearchRequest(SearchEngine& engine, const SearchReqProto& proto, google::protobuf::Arena& arena,
                      std::chrono::steady_clock::time_point startTime)
      : SearchRequest(engine, proto, arena, startTime) {}

    ReplyStatus reply(SearchResponse& response) override {
      // Serialize eagerly into an OWNED ByteBuffer, then drop arenas (no post-write callback).
      response.proto.more = !response.last;
      grpc::ByteBuffer buf;
      try {
        buf = serializeToByteBuffer(response.proto);
      } catch (...) {
        // Build the status before changing response accounting. If detailed
        // reporting also fails, retain a nonallocating code-only fallback.
        grpc::Status status(grpc::StatusCode::RESOURCE_EXHAUSTED, {});
        try {
          auto info = currentExceptionInfo(ErrorKind::INTERNAL);
          status = grpcStatus(info);
          parent->metricError(info.kind);
        } catch (...) {
          parent->metricError(ErrorKind::RESOURCE_EXHAUSTED);
          LOG_ERROR("gRPC response serialization and error reporting failed");
        }
        try {
          parent->finishWithError(std::move(status), response.last ? 1 : 0);
        } catch (...) {
          // Accounting may already have changed; do not decrement it again.
          LOG_ERROR("gRPC response error completion failed");
        }
        response.req.replyCallback(response);
        return ReplyStatus::CANCEL;
      }
      // Only the request's final response decrements the call's outstanding
      // count: an intermediate batch must not, or a transiently drained queue
      // after the client's WritesDone would Finish the call mid-stream.
      // Snapshot highWater first: once the final response is handed to
      // respondRaw, the call can Finish and delete parent at any moment.
      const int64_t highWater = parent->highWater;
      int64_t buffered = -1;
      try {
        buffered = parent->respondRaw(std::move(buf), response.last ? 1 : 0);
      } catch (...) {
        // Accounting may already have changed; release the response once.
        LOG_ERROR("gRPC response delivery failed");
      }
      auto status = ReplyStatus::OK;
      if (buffered < 0) status = ReplyStatus::CANCEL;
      else if (buffered > highWater) status = ReplyStatus::PAUSE;
      // replyCallback() may delete "this" on the last response, so it must be the
      // last use of "this"/"response".
      response.req.replyCallback(response);
      return status;
    }

    void resumeWhenDrained(std::function<void()> resume) override {
      parent->whenDrained(std::move(resume));
    }

    // Even the error response could not be built: end the call, then free
    // this request.
    void failDelivery() noexcept override {
      parent->failCurrentException(1, requestContext(proto));
      done();
    }
  };

  auto& engine = call.server.getLuxirNode().getSearchEngine();
  auto* arena = ownedArena.get();
  auto& req = *luxir::arenaCreate<GRPCSearchRequest>(*arena, engine, requestState->proto, *arena, startTime);
  req.requestState = std::move(requestState);
  req.getById = keepAlive != nullptr;  // only a get borrows from another message
  req.keepAlive = std::move(keepAlive);
  req.parent = &call;
  req.transport = InflightTransport::GRPC;
  call.enableWaitCancellation();
  req.control.bindCancellation(call.waitCancellation.get_token(), steadyDeadline(call.genericCtx.deadline()));
  // Every search leaves this completion-queue thread for a worker of the task
  // arena or, if it is cheap, a light thread (see
  // SearchEngine::Receiver): gRPC offers a connection's new calls to its
  // preferred cq first, so a query run here would serialize the concurrent
  // calls on that connection. With max_parallel, 0 is adaptive, 1 and -2
  // are serial, and -1 publishes every sibling. The
  // reply and the final response come from that thread: respondRaw() is
  // thread-safe and Finish is kicked back to this call's cq thread.  The call
  // outlives the request because its outstanding-response count stays
  // positive until the final reply, and requestActive keeps pipelined
  // requests on this stream ordered.
  { const std::lock_guard<std::mutex> lock(call.mutex); call.requestActive = true; }
  ownedArena.release();  // dispatch owns completion and cleanup, including a scheduling failure
  engine.dispatch(req, req.proto.max_parallel, SearchEngine::Receiver::OFFLOAD);
}

//   rpc Search(stream SearchRequest) returns (stream SearchResponse)
static void handleSearch(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  // The message is fully read; took_us covers parsing onward.
  auto startTime = std::chrono::steady_clock::now();
  OwnedArena arena(createArena(), releaseArena);
  auto requestState = std::make_unique<HppRequestState<SearchReqProto>>();
  if (!parseRequest(readBuf, *requestState, "Search", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "Search: malformed request"));
    return;
  }
  adoptCallRequestId(call, *requestState);
  if (requestState->proto.response_format == luxir::api::ResponseFormat::DOCS) {
    // Doc-line framing is an HTTP/NDJSON concept; gRPC responses are already
    // framed DocList messages.
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST,
                                        "response_format=docs applies to the HTTP NDJSON layer only"));
    return;
  }
  dispatchSearch(call, std::move(arena), std::move(requestState), nullptr, startTime);
}

//   rpc Get(stream GetRequest) returns (stream SearchResponse)
static void handleGet(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  auto startTime = std::chrono::steady_clock::now();
  auto getState = std::make_shared<HppRequestState<luxir::api::GetRequest>>();
  if (!parseRequest(readBuf, *getState, "Get", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "Get: malformed request"));
    return;
  }
  adoptCallRequestId(call, *getState);  // getAsSearch copies it to the search
  auto requestState = std::make_unique<HppRequestState<SearchReqProto>>();
  try {
    getAsSearch(getState->proto, requestState->proto, requestState->resource);
  } catch (const std::exception& e) {
    finishWithException(call, e, requestContext(getState->proto));
    return;
  }
  dispatchSearch(call, OwnedArena(createArena(), releaseArena), std::move(requestState), std::move(getState), startTime);
}


// Submits one parsed update on `call`. `keepAlive` owns anything else the
// request's views borrow (a delete-by-id request's ids).
static void submitUpdate(GenericCallData& call, std::unique_ptr<HppRequestState<UpdateReqProto>> request,
                         std::shared_ptr<void> keepAlive, int64_t wireBytes,
                         std::chrono::steady_clock::time_point startTime) {
  using Work = MemoryPressure::Work;
  // The update gate before any admission: a refused update is answered with
  // the gate's error, never too_many_updates, and never waits for room.
  try {
    auto& node = call.server.getLuxirNode();
    if (node.gatesUpdates()) node.checkUpdate(LuxirNode::target(kCallerTenant, request->proto.collection));
  } catch (const std::exception& e) {
    finishWithException(call, e, requestContext(request->proto));
    return;
  }
  if (auto rejected = call.server.getLuxirNode().getMemoryPressure().admit(
          std::exchange(call.updateAdmitted, true) ? Work::UPDATE_BATCH : Work::UPDATE)) {
    finishWithError(call, *rejected);
    return;
  }

  // The update is async; its done() serializes the response into owned bytes, hands
  // them to the call, then deletes this message, freeing the borrowed request bytes
  // and response state.
  class Update : public ProtoUpdateMessage {
  public:
    std::unique_ptr<HppRequestState<UpdateReqProto>> request;
    std::shared_ptr<void> keepAlive;
    GenericCallData* parent;
    const std::stop_token waitToken;
    const std::chrono::steady_clock::time_point startTime;
    Update(std::unique_ptr<HppRequestState<UpdateReqProto>> requestState, GenericCallData* parent,
           std::chrono::steady_clock::time_point startTime)
      : ProtoUpdateMessage(&requestState->proto), request(std::move(requestState)), parent(parent),
        // Admission runs on the completion queue thread, as does enabling
        // cancellation. Worker completions never read the mutable stop source.
        waitToken(parent->waitCancellation.get_token()), startTime(startTime) {}
    virtual void done(IndexWriter& iw) noexcept override {
      unused(iw);
      auto* call = parent;
      auto stop = waitToken;
      auto start = startTime;
      std::shared_ptr<Completion> completed;
      try {
        Signal::emit("grpcUpdateCompletion");
        completed = takeCompletion(call->server.getLuxirNode());
      } catch (...) {
        call->failCurrentException(1, requestContext(request->proto));
        delete this;
        return;
      }
      delete this;
      try {
        completed->await(call->server.getLuxirNode(), [call, start](auto result) {
          call->enqueueCompletion(call->server.getLuxirNode().getTaskArena(), [call, result, start] {
            // A unary update fails only when nothing was applied.
            if (!call->methodEntry->clientStream && result->response.status == api::UpdateResponse_::Status::ERROR)
              call->metricError(ProtoUpdateMessage::failureKind(result->response));
            result->response.took_us = microsSince(start);
            call->respondRaw(serializeToByteBuffer(result->response), 1);
          });
        }, stop);
      } catch (...) { call->failCurrentException(); }
    }
  };

  // Node-wide admission, charged with the bytes the client sent.  A stream's
  // message was read only because admission had room (mayReadNext), so it
  // goes ahead even if others filled it since; a unary call is refused.
  auto& admission = call.server.getLuxirNode().getUpdateAdmission();
  const auto size = wireBytes - (int64_t)luxir::api::PADDED_PROTO_INPUT_BYTES;
  const bool stream = call.methodEntry->clientStream;
  UpdateAdmission::Ticket ticket;
  if (stream) {
    ticket = admission.admit(size);
  } else if (auto admitted = admission.tryAdmit(size)) {
    ticket = std::move(*admitted);
  } else {
    finishWithError(call, {ErrorKind::RESOURCE_EXHAUSTED, "too_many_updates",
                           "Update: the node has too many updates in flight; retry later"});
    return;
  }

  bool counted = false;
  // The failure line's request_id: a failed submission destroys the message
  // (and the bytes its request_id views) before the catch below runs.
  std::string requestId(request->proto.request_id);
  try {
    auto& node = call.server.getLuxirNode();
    if (const auto& commit = request->proto.commit) {
      auto options = CommitWaits::Options::from(*commit);
      node.getCommitWaits().validate(options);
      if (options) call.enableWaitCancellation();
    }
    auto updateMessage = std::make_unique<Update>(std::move(request), &call, startTime);
    updateMessage->keepAlive = std::move(keepAlive);
    updateMessage->admission = std::move(ticket);
    if (stream) {
      // Counted before submission: the answer can arrive first.
      const std::lock_guard<std::mutex> lock(call.mutex);
      call.updatesInFlight++;
      counted = true;
    }
    // A failed submission destroys the message, releasing its admission.
    submitUpdateMessage(node, kCallerTenant, std::move(updateMessage), InflightTransport::GRPC);
  } catch (const std::exception& e) {
    if (counted) {
      const std::lock_guard<std::mutex> lock(call.mutex);
      call.updatesInFlight--;
    }
    ErrorContext context = request ? requestContext(request->proto) : ErrorContext{};
    context.requestId = requestId;
    finishWithException(call, e, context);
  }
}

// An administration call's in-flight slot, held while its handler runs.
static InflightRegistry::Entry trackAdmin(GenericCallData& call, std::string_view tenant, std::string_view collection,
                                          const char* operation) {
  return call.server.getLuxirNode().inflight().track({
      .tenant = tenant.empty() ? CollectionId::kDefaultTenant : tenant, .collection = collection,
      .requestId = call.requestId, .operation = operation, .kind = InflightKind::ADMIN,
      .transport = InflightTransport::GRPC});
}

// Unary Update and streaming UpdateStream share asynchronous completion.
static void handleUpdate(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  auto startTime = std::chrono::steady_clock::now();
  auto request = std::make_unique<HppRequestState<UpdateReqProto>>();
  if (!parseRequest(readBuf, *request, "Update", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "Update: malformed request"));
    return;
  }
  adoptCallRequestId(call, *request);
  const auto wireBytes = (int64_t)request->wire.size();
  submitUpdate(call, std::move(request), nullptr, wireBytes, startTime);
}

//   rpc Delete(DeleteRequest) returns (UpdateResponse)
static void handleDelete(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  auto startTime = std::chrono::steady_clock::now();
  auto deleteState = std::make_shared<HppRequestState<luxir::api::DeleteRequest>>();
  if (!parseRequest(readBuf, *deleteState, "Delete", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "Delete: malformed request"));
    return;
  }
  adoptCallRequestId(call, *deleteState);  // deleteAsUpdate copies it to the update
  auto request = std::make_unique<HppRequestState<UpdateReqProto>>();
  try {
    deleteAsUpdate(deleteState->proto, request->proto);
  } catch (const std::exception& e) {
    finishWithException(call, e, requestContext(deleteState->proto));
    return;
  }
  // A delete's update is built here, so the bytes received are its own.
  const auto wireBytes = (int64_t)deleteState->wire.size();
  submitUpdate(call, std::move(request), std::move(deleteState), wireBytes, startTime);
}

// Responds with state->response once the publication `commit` satisfies the
// requested publication waits, or at once without them. `state` owns the response
// and the bytes it borrows.
template<class State>
static void respondPublished(GenericCallData& call, std::shared_ptr<State> state,
                             CommitWaits::Publication wait, std::stop_token stop) {
  if (!wait.replicas && !wait.bucketDeadline) { call.respondRaw(serializeToByteBuffer(state->response), 1); return; }
  call.server.getLuxirNode().getCommitWaits().awaitPublication(std::move(wait), stop,
      [&call, state](CommitWaits::PublicationResult result) {
        call.enqueueCompletion(call.server.getLuxirNode().getControlExecutor(), [&call, state, result] {
          try {
            result.apply(state->response);
            call.respondRaw(serializeToByteBuffer(state->response), 1);
          } catch (const std::exception& e) { finishWithException(call, e); }
        });
      });
}

//   rpc CreateCollection(CreateCollectionRequest) returns (CreateCollectionResponse)  [unary]
static void handleCreateCollection(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  auto request = std::make_shared<HppRequestState<CreateCollectionReqProto>>();
  if (!parseRequest(readBuf, *request, "CreateCollection", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "CreateCollection: malformed request"));
    return;
  }

  try {
    auto options = CommitWaits::Options::from(request->proto);
    call.server.getLuxirNode().getCommitWaits().validate(options);
    if (options) call.enableWaitCancellation();
    { const std::lock_guard<std::mutex> lock(call.mutex); call.requestActive = true; }
    call.enqueueCompletion(call.server.getLuxirNode().getControlExecutor(), [request, &call, options, stop = call.waitCancellation.get_token()] {
      try {
        auto running = trackAdmin(call, request->proto.tenant, request->proto.name, "create_collection");
        auto id = LuxirNode::adminTarget(request->proto.tenant, request->proto.name);
        auto created = call.server.getLuxirNode().createCollection(id,
            request->proto.schema ? &*request->proto.schema : nullptr);
        struct State { std::shared_ptr<HppRequestState<CreateCollectionReqProto>> request; std::string token;
                       CreateCollectionRespProto response; };
        auto commit = created->getShard()->requireIndexWriter()->initialCommit();
        auto wait = call.server.getLuxirNode().getCommitWaits().preparePublication(
            std::move(id), commit, options, ReplicationSource::Members::SUBSCRIBED);
        auto state = std::make_shared<State>(State{request, commit.token(), {}});
        state->response.name = request->proto.name;
        state->response.commit = state->token;
        respondPublished(call, state, std::move(wait), stop);
      } catch (const std::exception& e) {
        finishWithException(call, e, requestContext(request->proto));
      }
    });
  } catch (const std::exception& e) {
    finishWithException(call, e, requestContext(request->proto));
  }
}

//   rpc DeleteCollection(DeleteCollectionRequest) returns (DeleteCollectionResponse)  [unary]
static void handleDeleteCollection(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  auto request = std::make_shared<HppRequestState<DeleteCollectionReqProto>>();
  if (!parseRequest(readBuf, *request, "DeleteCollection", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "DeleteCollection: malformed request"));
    return;
  }

  { const std::lock_guard<std::mutex> lock(call.mutex); call.requestActive = true; }
  try {
    call.enqueueCompletion(call.server.getLuxirNode().getControlExecutor(), [request, &call] {
      try {
        auto running = trackAdmin(call, request->proto.tenant, request->proto.name, "delete_collection");
        call.server.getLuxirNode().deleteCollection(LuxirNode::adminTarget(request->proto.tenant, request->proto.name));
        DeleteCollectionRespProto response;
        response.name = request->proto.name;
        call.respondRaw(serializeToByteBuffer(response), 1);
      } catch (const std::exception& e) {
        finishWithException(call, e, requestContext(request->proto));
      }
    });
  } catch (const std::exception& e) {
    finishWithException(call, e, requestContext(request->proto));
  }
}

template <bool Swap>
static void handleCollectionNames(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  using Request = std::conditional_t<Swap, api::SwapCollectionsRequest, api::RenameCollectionRequest>;
  using Response = std::conditional_t<Swap, api::SwapCollectionsResponse, api::RenameCollectionResponse>;
  auto request = std::make_shared<HppRequestState<Request>>();
  constexpr auto method = Swap ? "SwapCollections" : "RenameCollection";
  if (!parseRequest(readBuf, *request, method, call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, std::string(method) + ": malformed request"));
    return;
  }
  { const std::lock_guard<std::mutex> lock(call.mutex); call.requestActive = true; }
  try {
    call.enqueueCompletion(call.server.getLuxirNode().getControlExecutor(), [request, &call] {
      try {
        auto& node = call.server.getLuxirNode();
        auto& req = request->proto;
        Response response;
        if constexpr (Swap) {
          auto running = trackAdmin(call, req.tenant, req.a, "swap_collections");
          node.swapCollections(LuxirNode::adminTarget(req.tenant, req.a), LuxirNode::adminTarget(req.tenant, req.b));
          response = {req.a, req.b};
        } else {
          auto running = trackAdmin(call, req.tenant, req.from, "rename_collection");
          node.renameCollection(LuxirNode::adminTarget(req.tenant, req.from), LuxirNode::adminTarget(req.tenant, req.to));
          response = {req.from, req.to};
        }
        call.respondRaw(serializeToByteBuffer(response), 1);
      } catch (const std::exception& e) { finishWithException(call, e, requestContext(request->proto)); }
    });
  } catch (const std::exception& e) { finishWithException(call, e, requestContext(request->proto)); }
}

//   rpc SplitCollection(SplitCollectionRequest) returns (SplitCollectionResponse)  [unary]
static void handleSplitCollection(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  auto request = std::make_shared<HppRequestState<api::SplitCollectionRequest>>();
  if (!parseRequest(readBuf, *request, "SplitCollection", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "SplitCollection: malformed request"));
    return;
  }
  { const std::lock_guard<std::mutex> lock(call.mutex); call.requestActive = true; }
  try {
    call.enqueueCompletion(call.server.getLuxirNode().getControlExecutor(), [request, &call] {
      try {
        auto running = trackAdmin(call, request->proto.tenant, request->proto.from, "split_collection");
        std::pmr::monotonic_buffer_resource arena;
        auto response = call.server.getLuxirNode().splitCollection(request->proto, arena);
        call.respondRaw(serializeToByteBuffer(response), 1);
      } catch (const std::exception& e) { finishWithException(call, e, requestContext(request->proto)); }
    });
  } catch (const std::exception& e) { finishWithException(call, e, requestContext(request->proto)); }
}

//   rpc SetSchema(SchemaRequest) returns (SchemaResponse)  [unary]
// updateSchema persists (fsync) under the writer's publication mutex, and may
// create the collection: control-executor work, off the completion queue.
static void handleSetSchema(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  auto request = std::make_shared<HppRequestState<SchemaReqProto>>();
  if (!parseRequest(readBuf, *request, "SetSchema", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "SetSchema: malformed request"));
    return;
  }
  if (!request->proto.schema.has_value()) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "SetSchema: schema is required"));
    return;
  }
  try {
    auto options = CommitWaits::Options::from(request->proto);
    call.server.getLuxirNode().getCommitWaits().validate(options);
    if (options) call.enableWaitCancellation();
    { const std::lock_guard<std::mutex> lock(call.mutex); call.requestActive = true; }
    call.enqueueCompletion(call.server.getLuxirNode().getControlExecutor(), [request, &call, options, stop = call.waitCancellation.get_token()] {
      try {
        auto running = trackAdmin(call, request->proto.tenant, request->proto.collection, "set_schema");
        struct State {
          std::pmr::monotonic_buffer_resource arena;  // backs the non-owning response SchemaDef
          SchemaRespProto response;
        };
        auto state = std::make_shared<State>();
        auto& proto = request->proto;
        auto target = LuxirNode::target(proto.tenant, proto.collection);
        auto [id, snapshot, created] = call.server.getLuxirNode().updateSchema(target, *proto.schema, proto.mode,
                                                                             proto.expected_generation);
        auto members = created ? ReplicationSource::Members::SUBSCRIBED : ReplicationSource::Members::SERVING;
        auto wait = call.server.getLuxirNode().getCommitWaits().preparePublication(std::move(id), snapshot->id, options, members);
        snapshot->schema->toProto(&state->response.schema.emplace(), state->arena);
        state->response.generation = snapshot->schema->gen_;
        state->response.commit = api::build::arenaStr(state->arena, snapshot->id.token());
        state->response.warnings = snapshot->schema->responseWarnings(state->arena);
        respondPublished(call, state, std::move(wait), stop);
      } catch (const std::exception& e) {
        finishWithException(call, e, requestContext(request->proto));
      }
    });
  } catch (const std::exception& e) {
    finishWithException(call, e, requestContext(request->proto));
  }
}

//   rpc GetSchema(SchemaRequest) returns (SchemaResponse)  [unary]
static void handleGetSchema(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  HppRequestState<SchemaReqProto> request;
  if (!parseRequest(readBuf, request, "GetSchema", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "GetSchema: malformed request"));
    return;
  }
  try {
    SchemaRespProto response;
    std::pmr::monotonic_buffer_resource respArena;  // backs the non-owning response SchemaDef

    auto collection = call.server.getLuxirNode().getCollection(
        LuxirNode::target(request.proto.tenant, request.proto.collection));
    auto schema = collection->getSchema();
    schema->toProto(&response.schema.emplace(), respArena);
    response.generation = schema->gen_;

    grpc::ByteBuffer buf = serializeToByteBuffer(response);
    call.respondRaw(std::move(buf), 1);
  } catch (const std::exception& e) {
    finishWithException(call, e, requestContext(request.proto));
  }
}

//   rpc Stats(StatsRequest) returns (StatsResponse)  [unary]
static void handleStats(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  auto request = std::make_shared<HppRequestState<StatsReqProto>>();
  if (!parseRequest(readBuf, *request, "Stats", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "Stats: malformed request"));
    return;
  }
  auto run = [request, &call] {
    try {
      auto running = trackAdmin(call, request->proto.tenant, request->proto.collection, "stats");
      StatsRespProto response;
      std::pmr::monotonic_buffer_resource respArena;
      gatherStats(call.server.getLuxirNode(), request->proto, response, respArena);
      call.respondRaw(serializeToByteBuffer(response), 1);
    } catch (const std::exception& e) {
      finishWithException(call, e, requestContext(request->proto));
    }
  };
  // Collection walks and system sampling run off the completion queue.
  // responsesExpected keeps the call alive and requestActive preserves order.
  if (canGatherStatsInline(request->proto)) {
    run();
    return;
  }
  { const std::lock_guard<std::mutex> lock(call.mutex); call.requestActive = true; }
  try {
    call.enqueueCompletion(call.server.getLuxirNode().getControlExecutor(), std::move(run));
  } catch (const std::exception& e) {
    finishWithException(call, e, requestContext(request->proto));
  }
}

//   rpc CacheControl(CacheControlRequest) returns (CacheControlResponse)  [unary]
static void handleCacheControl(GenericCallData& call, grpc::ByteBuffer& readBuf) {
  auto request = std::make_shared<HppRequestState<CacheControlReqProto>>();
  if (!parseRequest(readBuf, *request, "CacheControl", call.requestId)) {
    finishWithError(call, ErrorInfo::of(ErrorKind::INVALID_REQUEST, "CacheControl: malformed request"));
    return;
  }

  // A dump is unbounded like per-segment stats, and a flush walks the entry
  // map; keep both off the completion-queue thread, on the control executor.
  { const std::lock_guard<std::mutex> lock(call.mutex); call.requestActive = true; }
  try {
    call.enqueueCompletion(call.server.getLuxirNode().getControlExecutor(), [request, &call] {
      try {
        auto running = trackAdmin(call, request->proto.tenant, request->proto.collection, "cache_control");
        CacheControlRespProto response;
        std::pmr::monotonic_buffer_resource respArena;
        gatherCacheControl(call.server.getLuxirNode(), request->proto, response,
                           respArena);
        call.respondRaw(serializeToByteBuffer(response), 1);
      } catch (const std::exception& e) {
        finishWithException(call, e, requestContext(request->proto));
      }
    });
  } catch (const std::exception& e) {
    finishWithException(call, e, requestContext(request->proto));
  }
}

// ---- method routing ------------------------------------------------------

static const MethodEntry* lookupMethod(const std::string& method) {
  static const std::unordered_map<std::string, MethodEntry> table = {
    {"/luxir.Searcher/Search",          {handleSearch, false, MetricOperation::SEARCH, true, ListenerSurface::SEARCH}},
    {"/luxir.Indexer/Update",           {handleUpdate, true, MetricOperation::UPDATE, false, ListenerSurface::DATA, true}},
    {"/luxir.Searcher/Get",             {handleGet, false, MetricOperation::SEARCH, true}},
    {"/luxir.Indexer/UpdateStream",     {handleUpdate, true, MetricOperation::UPDATE, true, ListenerSurface::DATA, true}},
    {"/luxir.Indexer/Delete",           {handleDelete, true, MetricOperation::UPDATE}},
    {"/luxir.Admin/SetSchema",          {handleSetSchema, true, MetricOperation::SCHEMA, false, ListenerSurface::ADMIN}},
    {"/luxir.Admin/GetSchema",          {handleGetSchema, false, MetricOperation::SCHEMA, false, ListenerSurface::DATA_ADMIN}},
    {"/luxir.Admin/CreateCollection",   {handleCreateCollection, true, MetricOperation::COLLECTIONS, false, ListenerSurface::ADMIN}},
    {"/luxir.Admin/RenameCollection", {handleCollectionNames<false>, true, MetricOperation::COLLECTIONS, false, ListenerSurface::ADMIN}},
    {"/luxir.Admin/SwapCollections", {handleCollectionNames<true>, true, MetricOperation::COLLECTIONS, false, ListenerSurface::ADMIN}},
    {"/luxir.Admin/SplitCollection", {handleSplitCollection, true, MetricOperation::COLLECTIONS, false, ListenerSurface::ADMIN}},
    {"/luxir.Admin/DeleteCollection",   {handleDeleteCollection, true, MetricOperation::COLLECTIONS, false, ListenerSurface::ADMIN}},
    {"/luxir.Admin/Stats",              {handleStats, false, MetricOperation::STATS, false, ListenerSurface::ADMIN}},
    {"/luxir.Admin/CacheControl",       {handleCacheControl, false, MetricOperation::OTHER, false, ListenerSurface::ADMIN}},
  };
  auto it = table.find(method);
  return it == table.end() ? nullptr : &it->second;
}


void GRPCServer::runThread(ThreadInfo& threadInfo) {
  // Give threads a name for debugging.
  std::string tname = "luxir_grpc_" + std::to_string(threadInfo.threadno);
  nameThisThread(tname.c_str());

  // wait for the server to start before trying to use it.
  startLatch.wait();

  // Used to test that a client request will still be handled correctly if it comes in before we've registered the calls
  // std::this_thread::sleep_for (std::chrono::seconds(10));

  // Pre-arm several generic acceptors per CQ (each re-arms on accept, so the
  // accept backlog stays at this depth).  Matches the previous depth of 8
  // per-method acceptors.
  constexpr int kGenericAcceptors = 8;
  try {
    if (!startupFailed.load()) for (int i = 0; i < kGenericAcceptors; i++) {
      new GenericCallData(*this, genericService, threadInfo);
    }
  } catch (...) {
    // run() sees the failure once every worker has counted down, and shuts
    // the server down; this worker still drains its queue until then.
    logCurrentException({"grpc.worker.start", {}, {}, {}});
    startupFailed.store(true);
  }

  /*
   * This startLatchThreads was added because shutting down the server very quickly would generate this failed assertion:
   * E0723 22:24:54.308864118 3078 server_cc.cc:216]  assertion failed: grpc_server_request_registered_call( server_->server(), registered_method, &call_, &context_->deadline_, context_->client_metadata_.arr(), payload, call_cq_->cq(), notification_cq->cq(), this) == GRPC_CALL_OK
   * It only happened in release mode (not debug mode) presumably because of timing.  Now GRPCServer::waitForStart()
   * waits for the calls to be registered into the completion queue before signalling that we are ready.
   * Best guess is that it was these registrations that were failing after the completion queue was shut down.
   */
  startLatchThreads.count_down(); // signal that we registered calls

  while (true) {
    void* tag;  // uniquely identifies a request.
    bool ok;
    bool gotEvent = threadInfo.cq->Next(&tag, &ok);

    if (!gotEvent) {
      // shutting down... completion queue should be empty at this point.
      GRPC_DEBUG("completionQueue->Next() returned false.");
      break;
    }

    CallData::TaggedPtrType taggedPtr = CallData::TaggedPtrType::fromTaggedPtrBits(tag);
    CallData* callData = taggedPtr.ptr();
    GRPC_DEBUG("PRECALL: this={} tag={} ok={}", (void*)callData, taggedPtr.tag(), ok);
    callData->proceed(ok, taggedPtr.tag());
    assert(MemPool::sanityCheck());
  }

  GRPC_DEBUG("GRPCServer thread shutting down.");
}


bool GRPCServer::waitForStart() {
  startLatchThreads.wait();
  return server != nullptr && !startupFailed.load();
}

/*** NOTE: after upgrading from grpc1.41 (and dependencies) to grpc1.44 via vcpkg,
 * valgrind reports a definite memory leak (along with a possible memory leak in abseil):
    Leak_DefinitelyLost
    ares_library_init.c
    10 bytes in 1 blocks are definitely lost in loss record 12 of 76
    0x4848899 malloc
    0x11C77D1 default_malloc ares_library_init.c:48
    0x11CD532 ares_strdup ares_strdup.c:33
    0x11D3C1D ares__readaddrinfo ares__readaddrinfo.c:62
    0x11D0FB2 file_lookup ares_getaddrinfo.c:477
    0x11D10B2 next_lookup ares_getaddrinfo.c:513
    0x11D1663 ares_getaddrinfo ares_getaddrinfo.c:698
    0x11C2BCA ares_gethostbyname ares_gethostbyname.c:113
    0xF94E55 grpc_dns_lookup_ares_continue_after_check_localhost_and_ip_literals_locked grpc_ares_wrapper.cc:875
    0xF959FA grpc_dns_lookup_ares_impl grpc_ares_wrapper.cc:1069
    0xF8C8DF grpc_core::AresClientChannelDNSResolver::StartResolvingLocked dns_resolver_ares.cc:454
    0xF8C710 grpc_core::AresClientChannelDNSResolver::MaybeStartResolvingLocked dns_resolver_ares.cc:443

    Another grpc example (written by someone else) also showed a leak after upgrading.
 */
void luxir::GRPCServer::shutdown() {
  // run() shuts down after a partial startup failure, and its owner may too.
  std::lock_guard shutdownLock(shutdownMutex);
  stopping.request_stop();
  LOG_INFO("Shutting down luxir grpc server.");
  if (!server) {
    return;
  }
  // run() built the server and may still be starting its workers: shutting the
  // queues down under a worker that has not armed its acceptors yet fails gRPC's
  // RequestCall assertion. Every start path releases both latches.
  startLatch.wait();
  startLatchThreads.wait();

  // server should be shut down before completion queues. Without a deadline
  // gRPC waits for every open call, and a stream its client keeps open between
  // requests would hold the drain until the process is killed; at the deadline
  // gRPC cancels the calls still open.
  if (drainTimeout.count() > 0) server->Shutdown(std::chrono::system_clock::now() + drainTimeout);
  else server->Shutdown();

  GRPC_DEBUG("server->Shutdown() returned.");
  if (unixSocket) unixSocket->remove();

  // A call whose client has gone does not hold up the server's Shutdown, but its request can still be running
  // and then replies on the completion queue. Each queue stays open until every call is done with it.
  for (int64_t left; (left = calls.load(std::memory_order_acquire)) != 0;) calls.wait(left);

  // calling Shutdown on the completion queue will cause cq->Next() to return false
  // rather than block.
  for (auto& threadInfo : threadInfos) {
    GRPC_DEBUG("Calling completion queue Shutdown for cq={}", (void*)threadInfo.cq.get());
    threadInfo.cq->Shutdown();
  }

  GRPC_DEBUG("joining threads");

  for (auto& thread : threads) {
    if (thread.joinable()) thread.join();
  }

  GRPC_DEBUG("shutdown complete");
}

} //  namespace luxir
