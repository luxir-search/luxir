// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The cost of loop checkpoints. Each case runs unbound (no stop token and no
// deadline, as most benchmarks do) and bound (a live stop token and a far
// deadline, as every gRPC search and every search with a timeout is). The
// cheap-window cases (sparse conjunctions, constant score, counts) are where
// a per-window check costs the most relative to the work.

#include <atomic>
#include <mutex>
#include <stop_token>
#include <thread>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/server/HttpServer.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/HttpReq.h"
#include "test/SchemaBuilder.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr const char* COLLECTION = "deadline_bm";

int64_t corpusDocs() { return luxir::unit_tests ? LuxirTest::scaleTestWork(2000) : 2'000'000; }

void buildCorpus() {
  static std::once_flag once;
  std::call_once(once, [] {
    CollectionHelper h(COLLECTION);
    std::vector<int32_t> docsPerSeg;
    int64_t total = corpusDocs();
    CollectionHelper::calcSegSizes(total, 10, "4", docsPerSeg);
    if (h.indexMatchesShape(docsPerSeg)) return;
    SchemaBuilder b;
    auto& f = b.templ("_v");
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.metric = api::VectorMetric::L2;
    b.set(h.collection());
    SplitMix64 rng(42);
    int64_t id = 0;
    for (int32_t segDocs : docsPerSeg) {
      std::vector<Doc> docs;
      docs.reserve((size_t)segDocs);
      for (int32_t i = 0; i < segDocs; i++, id++) {
        uint64_t r = rng();
        std::string body;
        if (r % 2 == 0) body += "common ";
        if (r % 10 == 1) body += "ten ";
        if ((r >> 8) % 10 == 3) body += "other ";
        if ((r >> 16) % 1000 == 7) body += "rare ";
        body += "w" + std::to_string((r >> 24) % 5000);
        float v = (float)((r >> 32) % 1000) / 100.0f;
        docs.push_back(flatdoc("id", std::to_string(id), "body_w", body,
                               "cat_s", "c" + std::to_string((r >> 40) % 100),
                               "word_s", "w" + std::to_string((r >> 20) % 20000),
                               "pop_i", (int64_t)((r >> 12) % 100000),
                               "embedding_v", std::vector<float>{v, v * 0.5f, 1.0f - v, (float)(id % 7)}));
      }
      ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  });
}

const char* queryJson(int kind) {
  switch (kind) {
    case 0: return R"j({"query":"body_w:ten AND body_w:other","limit":10,"count_limit":-1})j";
    case 1: return R"j({"query":"*:*","filter":["cat_s:c7"],"limit":10,"count_limit":-1})j";
    case 2: return R"j({"query":"body_w:common","limit":0,"count_limit":-1})j";
    case 3: return R"j({"query":"body_w:common OR body_w:rare","limit":10})j";
    case 4: return R"j({"query":"body_w:ten","limit":10,"sort":[{"expr":"pop_i"}]})j";
    case 5: return R"j({"query":"*:*","limit":0,"ops":{"f":{"field_facet":{"field":"cat_s","limit":10}},
                 "r":{"range_facet":{"field":"pop_i","start":0,"end":100000,"gap":10000}}}})j";
    case 6: return R"j({"query":"pop_i:[1000 TO 30000]","limit":0,"count_limit":-1})j";
    case 7: return R"j({"query":"word_s:w1*","limit":0,"count_limit":-1})j";
    default: return R"j({"query":{"knn":{"field":"embedding_v","query":[3,1.5,-2,3],"k":10,"exact":true}},"limit":10})j";
  }
}

// kind selects queryJson; bound binds a live stop token and a deadline an
// hour away before execution.
void BM_SearchCheckpoints(benchmark::State& state, int kind, bool bound) {
  buildCorpus();
  auto& engine = LuxirTest::luxirNode->getSearchEngine();
  std::stop_source stop;
  for (auto _ : state) {
    auto req = localReq(engine);
    parseQueryRequest(queryJson(kind), req->rawRequest(), req->mr);
    req->collection(COLLECTION);
    if (bound) {
      req->control.bindCancellation(stop.get_token(),
                                    RequestControl::Clock::now() + std::chrono::hours(1));
    }
    req->execute(-2);  // serial, on this thread: the loops alone
    if (!req->ok()) {
      state.SkipWithError(req->errorCode());
      return;
    }
    benchmark::DoNotOptimize(req->responses.size());
  }
}

#define CHECKPOINT_BM(name, kind) \
  LUXIR_BENCHMARK_CAPTURE(BM_SearchCheckpoints, name##_unbound, kind, false); \
  LUXIR_BENCHMARK_CAPTURE(BM_SearchCheckpoints, name##_bound, kind, true)

CHECKPOINT_BM(sparse_conjunction, 0);
CHECKPOINT_BM(constant_filter_topk, 1);
CHECKPOINT_BM(count_only, 2);
CHECKPOINT_BM(scored_topk, 3);
CHECKPOINT_BM(field_sort, 4);
CHECKPOINT_BM(facets, 5);
CHECKPOINT_BM(numeric_range_count, 6);
CHECKPOINT_BM(prefix_count, 7);
CHECKPOINT_BM(flat_knn, 8);

// HTTP request latency and throughput for a cheap search: `clients`
// keep-alive connections each send `perClient` searches per iteration.
void BM_HttpSearch(benchmark::State& state, int clients, int maxParallel) {
  buildCorpus();
  HttpServer server(*LuxirTest::luxirNode, 4, 0);
  server.start();
  std::string target = std::string("/collections/") + COLLECTION + "/_search";
  std::string body = std::string(R"j({"query":"body_w:rare AND body_w:ten","limit":5,"max_parallel":)j")
      + std::to_string(maxParallel) + "}";
  constexpr int perClient = 50;
  struct Connection {
    net::io_context ioc;
    beast::tcp_stream stream{ioc};
    beast::flat_buffer buffer;
  };
  std::vector<std::unique_ptr<Connection>> connections;
  for (int c = 0; c < clients; c++) {
    auto conn = std::make_unique<Connection>();
    tcp::resolver resolver(conn->ioc);
    conn->stream.connect(resolver.resolve("127.0.0.1", std::to_string(server.getPort())));
    connections.push_back(std::move(conn));
  }
  std::atomic<bool> failed = false;
  auto send = [&](Connection& conn) {
    for (int i = 0; i < perClient; i++) {
      http::request<http::string_body> req(http::verb::post, target, 11);
      req.set(http::field::host, "127.0.0.1");
      req.set(http::field::content_type, "application/json");
      req.keep_alive(true);
      req.body() = body;
      req.prepare_payload();
      http::write(conn.stream, req);
      http::response<http::string_body> res;
      http::read(conn.stream, conn.buffer, res);
      if (res.result_int() != 200) failed = true;
    }
  };
  for (auto _ : state) {
    std::vector<std::thread> threads;
    for (auto& conn : connections) threads.emplace_back([&, c = conn.get()] { send(*c); });
    for (auto& t : threads) t.join();
  }
  if (failed) state.SkipWithError("search failed");
  for (auto& conn : connections) {
    beast::error_code ec;
    conn->stream.socket().shutdown(tcp::socket::shutdown_both, ec);
  }
  connections.clear();
  server.shutdown();
  state.SetItemsProcessed(state.iterations() * clients * perClient);
}

LUXIR_BENCHMARK_CAPTURE(BM_HttpSearch, c1_p0, 1, 0);
LUXIR_BENCHMARK_CAPTURE(BM_HttpSearch, c8_p0, 8, 0);
LUXIR_BENCHMARK_CAPTURE(BM_HttpSearch, c32_p0, 32, 0);
LUXIR_BENCHMARK_CAPTURE(BM_HttpSearch, c1_p1, 1, 1);
LUXIR_BENCHMARK_CAPTURE(BM_HttpSearch, c8_p1, 8, 1);

} // namespace
