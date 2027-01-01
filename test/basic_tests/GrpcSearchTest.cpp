// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0


#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <iostream>
#include <latch>
#include <memory>
#include <mutex>
#include <thread>
#include <variant>
#include <pthread.h>
#include <gtest/gtest.h>
#include "luxir/util/Signal.h"
#include "test/CollectionHelper.h"
#include "test/GrpcClient.h"
#include "test/GrpcLuxirTest.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/TestUtils.h"
#include "test/TaskSpawnCounter.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/server/GRPCServer.h"

using namespace luxir;
using namespace luxir::test;  // HppClientReaderWriter, Reply, rpc::

// TODO - use a different logger for RPC stuff some point
// redefine DEBUG to TRACE level which shouldn't currently be logged!
#define GRPC_DEBUG LOG_TRACE

class GrpcSearchTest : public GrpcLuxirTest {
public:
  std::shared_ptr<grpc::Channel> channel;

  GrpcSearchTest() {
    channel = getChannel();
  }
};



TEST_F(GrpcSearchTest, basic) {
  grpc::ClientContext context;  // need a new one for each RPC

  // Build a concrete SearchRequest with the OpCursor builder (used only as a builder here;
  // we serialize its `view`, we do not execute locally).
  auto lreq = localReq(luxirNode->getSearchEngine());
  lreq->collection("main").topDocs("q").allQuery();

  GRPC_DEBUG("CLIENT REQ: key=q");

  HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> stream(
    channel.get(), rpc::Search, &context);
  bool wrote = stream.Write(lreq->proto);  // lreq->proto is the built (non-owning) SearchRequest view
  ASSERT_TRUE(wrote);
  bool ok = stream.WritesDone();  // can replace with WriteLast? is it more efficient?
  ASSERT_TRUE(ok);

  Reply<luxir::api::SearchResponse> response;
  while (stream.Read(&response)) {
    GRPC_DEBUG("CLIENT RESULT: ops={}", response.msg.ops.size());
    auto& rsp = *response.msg.ops.at("q");  // make sure the key was unadulterated
    ASSERT_TRUE(std::holds_alternative<luxir::api::DocList>(rsp.kind));
  }

  grpc::Status status = stream.Finish();
  GRPC_DEBUG("STREAMING SEARCH CLIENT FINISHED");
  ASSERT_TRUE(status.ok());
}

TEST_F(GrpcSearchTest, statsUnary) {
  luxir::api::StatsRequest request;
  request.segments = true;
  grpc::ClientContext context;
  Reply<luxir::api::StatsResponse> response;
  auto status = hppUnaryCall(channel.get(), rpc::Stats, &context, request, &response);
  ASSERT_TRUE(status.ok()) << status.error_message();
  ASSERT_TRUE(response.msg.totals.has_value());
  EXPECT_GT(response.msg.totals->collections, 0);
  EXPECT_FALSE(response.msg.collections.empty());
}

TEST_F(GrpcSearchTest, collectionCreateDeleteUnary) {
  luxir::api::CreateCollectionRequest create;
  create.name = "grpc_admin_lifecycle";
  grpc::ClientContext createContext;
  Reply<luxir::api::CreateCollectionResponse> createResponse;
  auto createStatus = hppUnaryCall(
      channel.get(), rpc::CreateCollection, &createContext, create, &createResponse);
  ASSERT_TRUE(createStatus.ok()) << createStatus.error_message();
  EXPECT_EQ("grpc_admin_lifecycle", createResponse.msg.name);
  EXPECT_NO_THROW(luxirNode->getCollection("grpc_admin_lifecycle"));

  luxir::api::DeleteCollectionRequest remove;
  remove.name = "grpc_admin_lifecycle";
  grpc::ClientContext deleteContext;
  Reply<luxir::api::DeleteCollectionResponse> deleteResponse;
  auto deleteStatus = hppUnaryCall(
      channel.get(), rpc::DeleteCollection, &deleteContext, remove, &deleteResponse);
  ASSERT_TRUE(deleteStatus.ok()) << deleteStatus.error_message();
  EXPECT_EQ("grpc_admin_lifecycle", deleteResponse.msg.name);
  EXPECT_THROW(luxirNode->getCollection("grpc_admin_lifecycle"), CollectionNotFoundError);
}

// A small batch_size forces emitDocsResponse to stream multiple responses over
// one RPC, exercising the server's pending-write queue: response arenas are
// freed at reply() time, so the queued ByteBuffers must own their bytes.
TEST_F(GrpcSearchTest, multiBatchStreaming) {
  CollectionHelper ch;
  for (int i = 0; i < 9; i++) {
    auto commit = i == 8 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT;
    ch.index(flatdoc("id", std::string("d") + std::to_string(i)), commit);
  }

  auto lreq = localReq(luxirNode->getSearchEngine());
  lreq->collection("main").topDocs("q").allQuery()
      .fields({"id"}).batchSize(2).limit(-1);

  grpc::ClientContext context;
  HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> stream(
    channel.get(), rpc::Search, &context);
  ASSERT_TRUE(stream.Write(lreq->proto));
  ASSERT_TRUE(stream.WritesDone());

  int64_t totalDocs = 0;
  int responses = 0;
  bool sawLast = false;
  Reply<luxir::api::SearchResponse> response;
  while (stream.Read(&response)) {
    responses++;
    EXPECT_FALSE(sawLast);  // nothing after the first response without more
    sawLast = !response.msg.more;
    // took_us rides on the final response only.
    EXPECT_EQ(sawLast, response.msg.took_us > 0);
    auto& rsp = *response.msg.ops.at("q");
    auto& docList = std::get<luxir::api::DocList>(rsp.kind);
    EXPECT_EQ(response.msg.more, docList.more);
    EXPECT_EQ(totalDocs, docList.offset);
    totalDocs += docList.row_count;
  }
  ASSERT_TRUE(stream.Finish().ok());

  EXPECT_EQ(9, totalDocs);
  EXPECT_EQ(5, responses);  // 4 batches of 2 + final batch of 1
  EXPECT_TRUE(sawLast);
}

// Flow control: a client that stops reading must not cause unbounded
// server-side buffering.  A private server with a tiny stream buffer forces
// the emitter to pause (observable via streamPauseCount) while the client
// withholds reads; draining the stream resumes it and every doc arrives.
TEST_F(GrpcSearchTest, adaptiveZeroMatchesSerialAfterBackpressure) {
  FanoutGrainGuard grain(1);
  LuxirTest::clearCollection("grpc_bp");
  CollectionHelper ch("grpc_bp");
  ch.getIndexWriter()->setMergeFactor(100);
  std::string pad(400, 'x');
  for (int seg = 0; seg < 5; seg++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 200; i++) {
      docs.push_back(flatdoc("id", "bp" + std::to_string(seg * 200 + i), "pad_s", pad,
          "body_w", i % 3 ? "alpha beta" : "alpha alpha beta"));
    }
    ASSERT_TRUE(ch.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_EQ(5u, ch.getIndexWriter()->snapshots.readers.getReader()->segments().size());

  GRPCServer server(*luxirNode, 2, 0, /*streamBufferBytes=*/4096);
  std::thread serverThread([&] { server.run(); });
  auto stop = scope_guard([&] { server.shutdown(); serverThread.join(); });
  ASSERT_TRUE(server.waitForStart());
  auto channel = grpc::CreateChannel("localhost:" + std::to_string(server.getPort()),
                                     grpc::InsecureChannelCredentials());
  std::vector<std::string> serial;
  for (int parallel : {-2, 0}) {
    auto lreq = localReq(luxirNode->getSearchEngine());
    lreq->collection("grpc_bp").topDocs("q").matchQuery("body_w", "alpha beta")
        .getScores().fields({"id", "pad_s"}).batchSize(50).limit(-1);
    lreq->rawRequest().max_parallel = parallel;
    grpc::ClientContext context;
    HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> stream(
      channel.get(), rpc::Search, &context);
    int64_t pausesBefore = streamPauseCount.load();
    ASSERT_TRUE(stream.Write(lreq->proto));
    ASSERT_TRUE(stream.WritesDone());
    bool paused = false;
    for (int i = 0; i < 400 && !paused; i++) {
      paused = streamPauseCount.load() > pausesBefore;
      if (!paused) std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    EXPECT_TRUE(paused);

    int64_t totalDocs = 0;
    std::vector<std::string> rows;
    Reply<luxir::api::SearchResponse> response;
    while (stream.Read(&response)) {
      auto& docList = std::get<luxir::api::DocList>(response.msg.ops.at("q")->kind);
      EXPECT_EQ(totalDocs, docList.offset);
      totalDocs += docList.row_count;
      auto proto = response.msg;
      proto.took_us = 0;
      rows.push_back(renderSearchResponseBody(proto));
    }
    ASSERT_TRUE(stream.Finish().ok());
    EXPECT_EQ(1000, totalDocs);
    if (parallel == -2) serial = std::move(rows);
    else EXPECT_EQ(serial, rows);
  }
}

// Doc-line framing is an HTTP/NDJSON concept; gRPC rejects it explicitly
// rather than silently returning envelope-framed batches.
TEST_F(GrpcSearchTest, responseFormatDocsIsRejected) {
  auto lreq = localReq(luxirNode->getSearchEngine());
  lreq->collection("main").responseFormat(luxir::api::ResponseFormat::DOCS)
      .topDocs("q").allQuery().fields({"id"});

  grpc::ClientContext context;
  HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> stream(
      channel.get(), rpc::Search, &context);
  ASSERT_TRUE(stream.Write(lreq->proto));
  stream.WritesDone();
  Reply<luxir::api::SearchResponse> response;
  while (stream.Read(&response)) {}
  auto status = stream.Finish();
  EXPECT_EQ(grpc::StatusCode::INVALID_ARGUMENT, status.error_code());
}

TEST_F(GrpcSearchTest, routedFilterValidation) {
  CollectionHelper helper;
  helper.index(flatdoc("brand_s", "acme"), UpdateMessage::COMMIT);

  auto finish = [&](const luxir::api::SearchRequest& request) {
    grpc::ClientContext context;
    HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> stream(
        channel.get(), rpc::Search, &context);
    EXPECT_TRUE(stream.Write(request));
    EXPECT_TRUE(stream.WritesDone());
    std::string error;
    Reply<luxir::api::SearchResponse> response;
    while (stream.Read(&response)) {
      if (response.msg.error) error = std::string(response.msg.error->message);
    }
    return std::pair{stream.Finish(), error};
  };

  auto routed = localReq(luxirNode->getSearchEngine());
  routed->collection("main");
  auto& top = routed->topDocs("q").allQuery();
  top.facet("brands", "brand_s");
  top.filter(qb::match(top.mr(), "brand_s", "acme"), {"brands"});
  auto [routedStatus, routedError] = finish(routed->proto);
  EXPECT_TRUE(routedStatus.ok());
  EXPECT_TRUE(routedError.empty()) << routedError;

  auto missing = localReq(luxirNode->getSearchEngine());
  missing->collection("main");
  auto& missingTop = missing->topDocs("q").allQuery();
  auto& missingProto = std::get<luxir::api::TopDocs>(missingTop.rawOp().kind);
  luxir::api::build::allocArray(missingProto.filter, 1, missingTop.mr());
  auto [missingStatus, missingError] = finish(missing->proto);
  EXPECT_TRUE(missingStatus.ok());
  EXPECT_NE(std::string::npos,
            missingError.find(
                "top_docs.filter[0].query requires a query kind"));
}

// A client that cancels the RPC while the emitter is paused must not strand
// the request: the failed writes wake the parked emitter, whose next reply()
// observes CANCEL and completes the call.  A stranded call would hang
// server.shutdown() here (grpc::Server::Shutdown waits for in-flight RPCs).
TEST_F(GrpcSearchTest, disconnectWhilePausedCancelsEmitter) {
  LuxirTest::clearCollection("grpc_bp2");
  CollectionHelper ch("grpc_bp2");
  std::string pad(400, 'x');
  std::vector<Doc> docs;
  for (int i = 0; i < 1000; i++) {
    docs.push_back(flatdoc("id", "bp" + std::to_string(i), "pad_s", pad));
  }
  ASSERT_TRUE(ch.indexAll(docs, UpdateMessage::COMMIT).success);

  GRPCServer server(*luxirNode, 2, 0, /*streamBufferBytes=*/4096);
  std::thread serverThread([&] { server.run(); });
  ASSERT_TRUE(server.waitForStart());
  auto channel = grpc::CreateChannel("localhost:" + std::to_string(server.getPort()),
                                     grpc::InsecureChannelCredentials());

  int64_t pausesBefore = streamPauseCount.load();

  auto lreq = localReq(luxirNode->getSearchEngine());
  lreq->collection("grpc_bp2").topDocs("q").allQuery()
      .fields({"id", "pad_s"}).batchSize(100).limit(-1);

  {
    grpc::ClientContext context;
    HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> stream(
        channel.get(), rpc::Search, &context);
    ASSERT_TRUE(stream.Write(lreq->proto));
    ASSERT_TRUE(stream.WritesDone());

    bool paused = false;
    for (int i = 0; i < 400 && !paused; i++) {
      paused = streamPauseCount.load() > pausesBefore;
      if (!paused) std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    ASSERT_TRUE(paused);

    context.TryCancel();
    Reply<luxir::api::SearchResponse> response;
    while (stream.Read(&response)) {}
    stream.Finish();  // status is CANCELLED; only completion matters here
  }

  server.shutdown();  // hangs if the paused request was stranded
  serverThread.join();
}

namespace {

// Holds every search that reaches searchRootChildStart until `expected` of
// them are executing at once, recording the names of the threads they ran on
// and how many gave up waiting for the others.
struct SearchOverlap {
  std::mutex mutex;
  std::condition_variable cv;
  int expected;
  int entered = 0;
  int timedOut = 0;
  std::vector<std::string> threadNames;

  explicit SearchOverlap(int expected) : expected(expected) {
    Signal::listen("searchRootChildStart", [this](void*, void*, void*) -> void* {
      char name[16] = {};
      pthread_getname_np(pthread_self(), name, sizeof(name));
      std::unique_lock lock(mutex);
      threadNames.emplace_back(name);
      entered++;
      cv.notify_all();
      if (!cv.wait_for(lock, std::chrono::seconds(10), [this] { return entered >= this->expected; })) {
        timedOut++;
      }
      return nullptr;
    });
  }
  ~SearchOverlap() { Signal::unlisten("searchRootChildStart"); }
};

grpc::Status searchToCompletion(grpc::Channel& channel, const luxir::api::SearchRequest& request,
                                grpc::ClientContext& context) {
  HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> stream(
      &channel, rpc::Search, &context);
  if (stream.Write(request)) stream.WritesDone();
  Reply<luxir::api::SearchResponse> response;
  while (stream.Read(&response)) {}
  return stream.Finish();
}

} // namespace

// One connection lands its calls on one completion queue.  Searches must not
// execute on it, or concurrent calls on a connection run one at a time: here
// every search on the single channel to a one-thread server must be executing
// at once, each on a task-arena worker.
TEST_F(GrpcSearchTest, concurrentSearchesOnOneChannelRunInParallel) {
  const int n = std::min(4, luxirNode->getWorkers());
  if (n < 2) GTEST_SKIP() << "needs at least two task-arena workers";
  CollectionHelper ch("grpc_overlap");
  ch.index(flatdoc("id", "1"), UpdateMessage::COMMIT);

  GRPCServer server(*luxirNode, 1, 0);
  std::thread serverThread([&] { server.run(); });
  ASSERT_TRUE(server.waitForStart());
  auto channel = grpc::CreateChannel("localhost:" + std::to_string(server.getPort()),
                                     grpc::InsecureChannelCredentials());

  std::vector<grpc::Status> statuses(n);
  {
    SearchOverlap overlap(n);
    std::vector<std::thread> clients;
    for (int i = 0; i < n; i++) {
      clients.emplace_back([&, i] {
        auto lreq = localReq(luxirNode->getSearchEngine());
        lreq->collection("grpc_overlap").topDocs("q").allQuery();
        lreq->rawRequest().max_parallel = i % 2;  // the default and the serial-on-arena lane
        grpc::ClientContext context;
        statuses[i] = searchToCompletion(*channel, lreq->proto, context);
      });
    }
    for (auto& client : clients) client.join();
    EXPECT_EQ(n, overlap.entered);
    EXPECT_EQ(0, overlap.timedOut);
    for (const auto& name : overlap.threadNames) EXPECT_EQ(0u, name.rfind("luxir_tbb_", 0)) << name;
  }
  for (const auto& status : statuses) EXPECT_TRUE(status.ok()) << status.error_message();

  server.shutdown();
  serverThread.join();
}

// A deadline that expires while the search runs on a worker completes the
// call once, as DEADLINE_EXCEEDED; the worker's late reply is dropped and the
// call is still released (a stranded call hangs server.shutdown()).
TEST_F(GrpcSearchTest, deadlineWhileSearchRunsOnWorker) {
  CollectionHelper ch("grpc_deadline");
  ch.index(flatdoc("id", "1"), UpdateMessage::COMMIT);

  GRPCServer server(*luxirNode, 1, 0);
  std::thread serverThread([&] { server.run(); });
  ASSERT_TRUE(server.waitForStart());
  auto channel = grpc::CreateChannel("localhost:" + std::to_string(server.getPort()),
                                     grpc::InsecureChannelCredentials());

  // One-shot: only the abandoned search is held, and the hook stays installed
  // until the server is down (removal does not synchronize with a callback).
  std::atomic<bool> held{false};
  std::promise<void> started;
  auto startedFuture = started.get_future();
  std::latch release(1);
  Signal::listen("searchRootChildStart", [&](void*, void*, void*) -> void* {
    if (!held.exchange(true)) {
      started.set_value();
      release.wait();
    }
    return nullptr;
  });
  auto lreq = localReq(luxirNode->getSearchEngine());
  lreq->collection("grpc_deadline").topDocs("q").allQuery();
  std::thread searcher([&] {
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(300));
    auto status = searchToCompletion(*channel, lreq->proto, context);
    EXPECT_EQ(grpc::StatusCode::DEADLINE_EXCEEDED, status.error_code());
    release.count_down();
  });
  searcher.join();
  EXPECT_EQ(std::future_status::ready, startedFuture.wait_for(std::chrono::seconds(10)));

  // The channel still serves searches after the abandoned call.
  grpc::ClientContext context;
  EXPECT_TRUE(searchToCompletion(*channel, lreq->proto, context).ok());

  server.shutdown();
  serverThread.join();
  Signal::unlisten("searchRootChildStart");
}

// A cancelled or expired call and a stopping server each stop a search running on a worker.
TEST_F(GrpcSearchTest, endedCallStopsItsSearch) {
  using Reason = RequestControl::StopReason;
  enum class End { CANCEL, DEADLINE, SHUTDOWN };
  CollectionHelper ch("grpc_stop");
  ch.index(flatdoc("id", "1"), UpdateMessage::COMMIT);
  auto lreq = localReq(luxirNode->getSearchEngine());
  lreq->collection("grpc_stop").topDocs("q").allQuery();

  for (End end : {End::CANCEL, End::DEADLINE, End::SHUTDOWN}) {
    SCOPED_TRACE((int)end);
    GRPCServer server(*luxirNode, 1, 0);
    std::thread serverThread([&] { server.run(); });
    ASSERT_TRUE(server.waitForStart());
    auto channel = grpc::CreateChannel("localhost:" + std::to_string(server.getPort()),
                                       grpc::InsecureChannelCredentials());
    std::promise<void> started;
    std::promise<Reason> stopped;
    Signal::listen("searchPrepare", [&](void* request, void*, void*) -> void* {
      auto& control = static_cast<SearchRequest*>(request)->control;
      started.set_value();
      for (int i = 0; i < 2000 && control.observe() == Reason::NONE; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      stopped.set_value(control.observe());
      return nullptr;
    });

    grpc::ClientContext context;
    if (end == End::DEADLINE) context.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(300));
    std::thread client([&] { searchToCompletion(*channel, lreq->proto, context); });
    bool running = started.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    EXPECT_TRUE(running);
    auto seen = stopped.get_future();
    if (end == End::CANCEL) context.TryCancel();
    // Only the last case may be stopped by the shutdown.
    if (running && end != End::SHUTDOWN) seen.wait();
    server.shutdown();
    if (running) {
      auto reason = seen.get();
      // The client's own deadline may reach the server as a cancel before the server's expires.
      if (end == End::DEADLINE) EXPECT_NE(Reason::NONE, reason);
      else EXPECT_EQ(Reason::EXTERNAL_STOP, reason);
    }
    serverThread.join();
    client.join();
    Signal::unlisten("searchPrepare");
  }
}

// A search can outlive its client's call. The server still has that call's reply to send while it stops.
TEST_F(GrpcSearchTest, shutdownWaitsForTheSearchOfAnEndedCall) {
  CollectionHelper ch("grpc_stop_ended");
  ch.index(flatdoc("id", "1"), UpdateMessage::COMMIT);
  auto lreq = localReq(luxirNode->getSearchEngine());
  lreq->collection("grpc_stop_ended").topDocs("q").allQuery();

  GRPCServer server(*luxirNode, 1, 0);
  std::thread serverThread([&] { server.run(); });
  ASSERT_TRUE(server.waitForStart());
  std::promise<void> started, release;
  Signal::listen("searchPrepare", [&](void*, void*, void*) -> void* {
    started.set_value();
    release.get_future().wait();
    return nullptr;
  });
  grpc::ClientContext context;
  std::thread client([&] {
    auto channel = grpc::CreateChannel("localhost:" + std::to_string(server.getPort()),
                                       grpc::InsecureChannelCredentials());
    searchToCompletion(*channel, lreq->proto, context);
  });
  started.get_future().wait();
  context.TryCancel();
  client.join();
  auto stopped = std::async(std::launch::async, [&] { server.shutdown(); });
  EXPECT_EQ(std::future_status::timeout, stopped.wait_for(std::chrono::milliseconds(300)));
  release.set_value();
  stopped.get();
  serverThread.join();
  Signal::unlisten("searchPrepare");
}

// A listener stopped before it started (its sibling failed to start) must not start serving afterwards.
TEST_F(GrpcSearchTest, runAfterShutdownDoesNotServe) {
  GRPCServer server(*luxirNode, 1, 0);
  server.shutdown();
  auto ran = std::async(std::launch::async, [&] { return server.run(); });
  bool returned = ran.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  if (!returned) server.shutdown();  // unblocks a run() that went on to serve
  EXPECT_TRUE(returned);
  EXPECT_FALSE(ran.get());
  EXPECT_FALSE(server.waitForStart());
}

// A stream its client keeps open between searches holds the drain only until the drain timeout.
TEST_F(GrpcSearchTest, shutdownCancelsAnOpenStreamAtTheDrainTimeout) {
  CollectionHelper ch("grpc_drain");
  ch.index(flatdoc("id", "1"), UpdateMessage::COMMIT);
  auto lreq = localReq(luxirNode->getSearchEngine());
  lreq->collection("grpc_drain").topDocs("q").allQuery();

  GRPCServer server(*luxirNode, 1, 0);
  server.setDrainTimeout(std::chrono::milliseconds(200));
  std::thread serverThread([&] { server.run(); });
  ASSERT_TRUE(server.waitForStart());
  auto channel = grpc::CreateChannel("localhost:" + std::to_string(server.getPort()),
                                     grpc::InsecureChannelCredentials());
  grpc::ClientContext context;
  HppClientReaderWriter<api::SearchRequest, api::SearchResponse> stream(channel.get(), rpc::Search, &context);
  EXPECT_TRUE(stream.Write(lreq->proto));
  Reply<api::SearchResponse> response;
  bool answered = false;
  while (!answered && stream.Read(&response)) answered = !response.msg.more;
  EXPECT_TRUE(answered);

  // The stream stays open for a next search.
  auto stopped = std::async(std::launch::async, [&] { server.shutdown(); });
  bool drained = stopped.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  EXPECT_TRUE(drained);
  if (!drained) context.TryCancel();
  stopped.get();
  serverThread.join();
  EXPECT_FALSE(stream.Read(&response));
  EXPECT_FALSE(stream.Finish().ok());
}

TEST_F(GrpcSearchTest, collectionRenameSwapUnary) {
  auto a = luxirNode->createCollection("grpc_rename_a"), b = luxirNode->createCollection("grpc_rename_b");
  api::RenameCollectionRequest rename{"grpc_rename_a", "grpc_renamed", {}};
  Reply<api::RenameCollectionResponse> renamed;
  grpc::ClientContext renameContext;
  auto result = hppUnaryCall(channel.get(), rpc::RenameCollection, &renameContext, rename, &renamed);
  ASSERT_TRUE(result.ok()) << result.error_message();
  EXPECT_EQ("grpc_renamed", renamed.msg.to);
  api::SwapCollectionsRequest swap{"grpc_renamed", "grpc_rename_b", {}};
  Reply<api::SwapCollectionsResponse> swapped;
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"synonyms":{"products":[["sofa","couch"]]}})", arena));
  luxirNode->updateSchema(CollectionId::of("grpc_renamed"), def, api::SchemaRequest_::Mode::SET);
  grpc::ClientContext refused;
  auto mismatch = hppUnaryCall(channel.get(), rpc::SwapCollections, &refused, swap, &swapped);
  EXPECT_EQ(grpc::StatusCode::FAILED_PRECONDITION, mismatch.error_code());
  EXPECT_TRUE(mismatch.error_message().contains("products"));
  swap.allow_different_settings = true;
  grpc::ClientContext swapContext;
  result = hppUnaryCall(channel.get(), rpc::SwapCollections, &swapContext, swap, &swapped);
  ASSERT_TRUE(result.ok()) << result.error_message();
  EXPECT_EQ(a, luxirNode->getCollection("grpc_rename_b")); EXPECT_EQ(b, luxirNode->getCollection("grpc_renamed"));
  rename = {"grpc_rename_b", "grpc_renamed", {}};
  grpc::ClientContext duplicate;
  EXPECT_EQ(grpc::StatusCode::ALREADY_EXISTS, hppUnaryCall(channel.get(), rpc::RenameCollection, &duplicate, rename, &renamed).error_code());
  swap.b = "grpc_missing";
  grpc::ClientContext missing;
  EXPECT_EQ(grpc::StatusCode::NOT_FOUND, hppUnaryCall(channel.get(), rpc::SwapCollections, &missing, swap, &swapped).error_code());
  luxirNode->deleteCollection("grpc_rename_b"); luxirNode->deleteCollection("grpc_renamed");
}


TEST_F(GrpcSearchTest, unexpectedDispatchExceptionFinishesRequestAndKeepsServing) {
  std::atomic<bool> fail{true};
  Signal::listen("grpcRequestDispatch", [&](void*, void*, void*) -> void* {
    if (fail.exchange(false)) throw 7;
    return nullptr;
  });
  for (bool failed : {true, false}) {
    api::StatsRequest request;
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
    Reply<api::StatsResponse> response;
    auto status = hppUnaryCall(channel.get(), rpc::Stats, &context, request, &response);
    EXPECT_EQ(failed ? grpc::StatusCode::INTERNAL : grpc::StatusCode::OK, status.error_code());
  }
}

TEST_F(GrpcSearchTest, updateCompletionFailureFinishesAndEnqueueFailureFallsBack) {
  for (auto signal : {"grpcUpdateCompletion", "grpcCompletionEnqueue"}) {
    std::atomic<bool> fail{true};
    Signal::listen(signal, [&](void*, void*, void*) -> void* {
      if (fail.exchange(false)) throw std::bad_alloc();
      return nullptr;
    });
    api::UpdateRequest request;
    request.collection = "main";
    request.commit.emplace();
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
    Reply<api::UpdateResponse> response;
    auto status = hppUnaryCall(channel.get(), rpc::Update, &context, request, &response);
    EXPECT_EQ(std::string_view(signal) == "grpcUpdateCompletion"
        ? grpc::StatusCode::RESOURCE_EXHAUSTED : grpc::StatusCode::OK, status.error_code());
    EXPECT_FALSE(fail.load());
    Signal::unlisten(signal);
  }
}

TEST_F(GrpcSearchTest, searchSchedulingFailureFinishesAndReleasesArena) {
  Signal::listen("searchEnqueue", [](void*, void*, void*) -> void* { throw std::bad_alloc(); });
  api::SearchRequest request;
  request.max_parallel = 1;
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
  HppClientReaderWriter<api::SearchRequest, api::SearchResponse> stream(channel.get(), rpc::Search, &context);
  ASSERT_TRUE(stream.Write(request));
  stream.WritesDone();
  // As with other engine failures, the call ends OK and its reply carries
  // the classified error.
  std::optional<api::Error::Kind> kind;
  Reply<api::SearchResponse> response;
  while (stream.Read(&response)) {
    if (response.msg.error) kind = response.msg.error->kind;
  }
  EXPECT_TRUE(stream.Finish().ok());
  EXPECT_EQ(api::Error::Kind::RESOURCE_EXHAUSTED, kind);
}
