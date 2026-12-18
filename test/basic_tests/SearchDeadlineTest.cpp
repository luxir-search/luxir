// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <future>
#include <latch>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/server/HttpServer.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/util/Signal.h"
#include "test/CanonicalJson.h"
#include "test/CollectionHelper.h"
#include "test/HttpReq.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

// A running search stops at its loop checkpoints once its caller cancels it or
// its deadline passes, with an error and no partial result. Stopping at any
// checkpoint leaves nothing behind that changes a later search.
class SearchDeadlineTest : public LuxirTest {
protected:
  // Three segments of 1500 docs, so serial and parallel lanes differ.
  static void indexCorpus(CollectionHelper& h) {
    SchemaBuilder b;
    auto& f = b.templ("_v");
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.metric = api::VectorMetric::L2;
    b.set(h.collection());
    const char* words[] = {"alpha", "beta", "gamma", "delta"};
    int id = 0;
    for (int segment = 0; segment < 3; segment++) {
      std::vector<Doc> docs;
      for (int i = 0; i < 1500; i++, id++) {
        std::string body = std::string(words[id % 4]) + " " + words[(id / 4) % 4];
        if (id % 7 == 0) body += " alpha";
        docs.push_back(flatdoc("id", "d" + std::to_string(id), "body_w", body,
                               "cat_s", "c" + std::to_string(id % 11),
                               "word_s", "w" + std::to_string(id % 97),
                               "pop_i", (int64_t)((id * 37) % 1000),
                               "embedding_v", std::vector<float>{(float)(id % 13), (float)(id % 5), 1, 0}));
      }
      ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }

  // One request per loop family the checkpoints cover.
  static std::vector<std::string> queries() {
    return {
      // scored top-k windows
      R"j({"query":"body_w:alpha OR body_w:beta","limit":5,"fields":["id"],"get_scores":true})j",
      // sparse conjunction, exact count
      R"j({"query":"body_w:alpha AND body_w:beta","limit":3,"fields":["id"],"count_limit":-1})j",
      // constant score with a filter: first K, then count windows
      R"j({"query":"*:*","filter":["cat_s:c3"],"limit":4,"fields":["id"],"count_limit":-1})j",
      // count only
      R"j({"query":"body_w:gamma","limit":0,"count_limit":-1})j",
      // field sort
      R"j({"query":"body_w:delta","limit":5,"fields":["id"],"sort":[{"expr":"pop_i"}]})j",
      // facets
      R"j({"query":"body_w:alpha","limit":0,"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1}},
          "r":{"range_facet":{"field":"pop_i","start":0,"end":1000,"gap":100}}}})j",
      // numeric range
      R"j({"query":"pop_i:[100 TO 700]","limit":3,"fields":["id"],"count_limit":-1})j",
      // multi-term expansion
      R"j({"query":"word_s:w1*","limit":3,"fields":["id"],"count_limit":-1})j",
      // flat kNN
      R"j({"query":{"knn":{"field":"embedding_v","query":[3,2,1,0],"k":5,"exact":true}},"fields":["id"]})j",
      // rescore and fusion
      R"j({"query":"rescore(body_w:alpha, pop_i)","limit":5,"fields":["id"]})j",
      R"j({"ops":{"q":{"fusion":{"sources":{"a":{"query":"body_w:beta","limit":20},
          "b":{"query":"pop_i:[0 TO 300]","limit":20}},"rrf":{},"limit":5,"fields":["id"]}}}})j",
    };
  }

  // The search's whole output, or its error code. stopAt > 0 cancels the
  // request at its stopAt-th checkpoint; *checkpoints counts them.
  static std::string run(SearchEngine& engine, const std::string& json, int32_t maxParallel,
                         int64_t stopAt = 0, int64_t* checkpoints = nullptr) {
    auto req = localReq(engine);
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    std::stop_source stop;
    std::atomic<int64_t> seen = 0;
    if (stopAt > 0 || checkpoints) {
      req->control.bindCancellation(stop.get_token());
      auto* control = &req->control;
      Signal::listen("requestCheckpoint", [&, control](void* a, void*, void*) -> void* {
        if (a == control && ++seen == stopAt) stop.request_stop();
        return nullptr;
      });
    }
    req->execute(maxParallel);
    Signal::unlisten("requestCheckpoint");
    if (checkpoints) *checkpoints = seen.load();
    return output(*req);
  }

  static std::string output(const LocalReq& req) {
    if (!req.ok()) return req.errorCode();
    std::string out;
    for (auto* response : req.responses) {
      std::string json;
      EXPECT_TRUE(api::write_json(response->proto, json));
      out += canonicalJsonText(json);
    }
    return out;
  }
};

// Stop at the Nth checkpoint for a sweep of N on every lane: each run fails
// with request_cancelled or, past the last checkpoint, matches the baseline,
// and an unbounded rerun after each stop still matches it.
TEST_F(SearchDeadlineTest, stopAtEveryCheckpointThenRerunMatchesBaseline) {
  CollectionHelper h("main");
  indexCorpus(h);
  auto& engine = h.getSearchEngine();
  for (const auto& json : queries()) {
    for (int32_t lane : {1, -2, 0, -1}) {
      std::string baseline = run(engine, json, lane);
      ASSERT_TRUE(baseline.starts_with("{")) << json << " -> " << baseline;
      int64_t total = 0;
      EXPECT_EQ(baseline, run(engine, json, lane, 0, &total)) << json;
      ASSERT_GT(total, 1) << "no checkpoint reached: " << json << " lane " << lane;
      std::vector<int64_t> stops;
      for (int64_t n = 1; n <= std::min<int64_t>(total, 24); n++) stops.push_back(n);
      for (int64_t step = 1; step <= 16; step++) stops.push_back(std::max<int64_t>(1, total * step / 16));
      stops.push_back(total + 1);
      for (int64_t n : stops) {
        std::string stopped = run(engine, json, lane, n);
        // Warm caches and parallel lanes can reach fewer checkpoints than
        // the counting run; a run that never reached its stop is complete.
        if (n == 1 || stopped != baseline) {
          EXPECT_EQ("request_cancelled", stopped) << json << " lane " << lane << " stop " << n;
        }
        ASSERT_EQ(baseline, run(engine, json, lane)) << json << " lane " << lane << " after stop " << n;
      }
    }
  }
}

// A shared build runs with no caller: a requester stopped while it builds
// fails only itself, and a request waiting on the same build gets its value.
TEST_F(SearchDeadlineTest, stoppedBuilderDoesNotFailWaiter) {
  CollectionHelper h("main");
  indexCorpus(h);
  auto& engine = h.getSearchEngine();
  const std::string json = R"j({"query":"*:*","limit":0,"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1}}}})j";
  std::latch waiting(1), release(1);
  std::atomic<bool> building = false;
  Signal::listen("ordMapBuild", [&](void*, void*, void*) -> void* {
    if (!building.exchange(true)) release.wait();
    return nullptr;
  });
  std::atomic<bool> counted = false;
  Signal::listen("sharedLazyBuildWait", [&](void*, void*, void*) -> void* {
    if (!counted.exchange(true)) waiting.count_down();
    return nullptr;
  });

  auto builder = localReq(engine);
  parseQueryRequest(json, builder->rawRequest(), builder->mr);
  builder->collection("main");
  std::stop_source stop;
  builder->control.bindCancellation(stop.get_token());
  auto first = std::async(std::launch::async, [&] { builder->execute(1); });
  while (!building.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  auto waiter = localReq(engine);
  parseQueryRequest(json, waiter->rawRequest(), waiter->mr);
  waiter->collection("main");
  auto second = std::async(std::launch::async, [&] { waiter->execute(1); });
  waiting.wait();
  stop.request_stop();
  release.count_down();
  first.get();
  second.get();
  Signal::unlisten("ordMapBuild");
  Signal::unlisten("sharedLazyBuildWait");
  EXPECT_EQ("request_cancelled", builder->errorCode());
  ASSERT_OK(waiter);
  EXPECT_EQ(run(engine, json, 1), output(*waiter));
}

// Sleeps at the first checkpoint of every bound request, so a 1 ms limit has
// passed by the next one.
struct SlowFirstCheckpoint {
  std::atomic<bool> slept = false;
  SlowFirstCheckpoint() {
    Signal::listen("requestCheckpoint", [this](void*, void*, void*) -> void* {
      if (!slept.exchange(true)) std::this_thread::sleep_for(std::chrono::milliseconds(20));
      return nullptr;
    });
  }
  ~SlowFirstCheckpoint() { Signal::unlisten("requestCheckpoint"); }
};

TEST_F(SearchDeadlineTest, timeoutFailsWithDeadlineExceeded) {
  CollectionHelper h("main");
  indexCorpus(h);
  auto& engine = h.getSearchEngine();
  for (int32_t lane : {1, -2, 0, -1}) {
    SlowFirstCheckpoint slow;
    auto req = localReq(engine);
    parseQueryRequest(R"j({"query":"body_w:alpha","limit":3,"count_limit":-1,"timeout_ms":1})j",
                      req->rawRequest(), req->mr);
    req->collection("main").execute(lane);
    EXPECT_EQ("deadline_exceeded", req->errorCode()) << lane;
    EXPECT_EQ(ErrorKind::UNAVAILABLE, req->errorKind());
    EXPECT_TRUE(req->responses.front()->proto.ops.empty());
  }
  // A generous limit changes nothing.
  std::string unbounded = run(engine, R"j({"query":"body_w:alpha","limit":3,"count_limit":-1})j", 1);
  EXPECT_EQ(unbounded, run(engine, R"j({"query":"body_w:alpha","limit":3,"count_limit":-1,"timeout_ms":60000})j", 1));
}

TEST_F(SearchDeadlineTest, nodeDefaultAppliesUnlessTheRequestOverrides) {
  LuxirConfig config;
  config.search.default_timeout_ms = 1;
  LuxirNode node(config);
  CollectionHelper h(node);
  ASSERT_TRUE(h.indexAll({flatdoc("id", "a", "body_w", "alpha")}, UpdateMessage::COMMIT).success);
  auto& engine = h.getSearchEngine();
  auto search = [&](std::string_view extra) {
    SlowFirstCheckpoint slow;
    auto req = localReq(engine);
    parseQueryRequest(std::string(R"j({"query":"body_w:alpha","count_limit":-1)j") + std::string(extra) + "}",
                      req->rawRequest(), req->mr);
    req->collection("main").execute(1);
    return req->ok() ? std::string("ok") : req->errorCode();
  };
  EXPECT_EQ("deadline_exceeded", search(""));
  EXPECT_EQ("ok", search(R"j(,"timeout_ms":0)j"));
  EXPECT_EQ("ok", search(R"j(,"timeout_ms":60000)j"));
}

// Over HTTP a timeout is an error response, and a client that goes away
// while its search runs stops it: an abort, or a clean close of its side.
TEST_F(SearchDeadlineTest, httpTimeoutAndDisconnect) {
  CollectionHelper h("main");
  indexCorpus(h);
  HttpServer server(*LuxirTest::luxirNode, 2, 0);
  server.start();
  auto stopServer = scope_guard([&] { server.shutdown(); });
  {
    SlowFirstCheckpoint slow;
    auto res = httpRequest(server.getPort(), http::verb::get,
                           "/collections/main/_search?query=body_w:alpha&count_limit=-1&timeout_ms=1");
    EXPECT_EQ(503, res.result_int()) << res.body();
    EXPECT_NE(std::string::npos, res.body().find("deadline_exceeded")) << res.body();
  }
  for (bool abort : {true, false}) {
    std::atomic<bool> stopped = false, done = false;
    std::latch entered(1);
    std::atomic<bool> first = true;
    Signal::listen("requestCheckpoint", [&](void* a, void*, void*) -> void* {
      if (!first.exchange(false)) return nullptr;
      entered.count_down();
      auto* control = (RequestControl*)a;
      for (int i = 0; i < 5000 && !control->stopRequested(); i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      stopped = control->stopRequested();
      done = true;
      return nullptr;
    });
    net::io_context ioc;
    beast::tcp_stream stream(ioc);
    tcp::resolver resolver(ioc);
    stream.connect(resolver.resolve("127.0.0.1", std::to_string(server.getPort())));
    http::request<http::string_body> req(http::verb::get, "/collections/main/_search?query=body_w:alpha&timeout_ms=600000", 11);
    req.set(http::field::host, "127.0.0.1");
    http::write(stream, req);
    entered.wait();
    beast::error_code ec;
    if (abort) {
      stream.socket().set_option(net::socket_base::linger(true, 0), ec);
      stream.socket().close(ec);
    } else {
      stream.socket().shutdown(tcp::socket::shutdown_send, ec);
    }
    // The listener returns once the search saw its stop, or after 5 s.
    while (!done.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_TRUE(stopped.load()) << (abort ? "abort" : "clean close");
    if (!abort) {
      // The server ends the response or the connection; nothing is left hanging.
      beast::flat_buffer buffer;
      http::response<http::string_body> res;
      stream.expires_after(std::chrono::seconds(10));
      http::read(stream, buffer, res, ec);
      EXPECT_NE(beast::error::timeout, ec);
    }
    Signal::unlisten("requestCheckpoint");
  }
}
