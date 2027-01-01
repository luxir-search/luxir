// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/StorageTestUtils.h"
#include "luxir/store/Manifest.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/LocalReq.h"
#include "test/TaskSpawnCounter.h"
#include "test/HttpReq.h"
#include "test/SchemaBuilder.h"
#include "test/SignalGate.h"
#include "luxir/api/build.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/Postings.h"
#include "luxir/schema/Schema.h"
#include "luxir/server/HttpServer.h"
#include "luxir/server/ReplicationSource.h"
#include "luxir/util/ProcessAllocator.h"
#include "luxir/BuildInfo.h"
#include "luxir/KernelInfo.h"
#include "luxir/util/Signal.h"

namespace luxir::test {

// End-to-end coverage of the Phase 0 HTTP/JSON API (POST /collections/{c}/query
// + GET /health), exercising the async Beast plumbing against the same in-process
// node the rest of the suite uses.  No mocks; RAMDir.
class HttpApiTest : public LuxirTest {
protected:
  std::optional<HttpServer> server;
  CollectionHelper helper{"main"};

  void SetUp() override {
    server.emplace(*LuxirTest::luxirNode, 2 /*threads*/, 0 /*OS-assigned port*/);
    server->start();
  }

  void TearDown() override {
    if (server) server->shutdown();
  }

  int port() { return server->getPort(); }

  std::string withCommit(std::string body) {
    auto token = luxirNode->getCollection("main")->getShard()->getSnapshots().snapshot()->id.token();
    return "{\"commit\":\"" + token + "\"," + body.substr(1);
  }

  // Only the response envelope's timing varies; nested user data is unchanged.
  static void expectResponse(std::string_view expected, std::string_view actual) {
    glz::generic_sorted_u64 a, b;
    ASSERT_FALSE(glz::read_json(a, expected)) << expected;
    ASSERT_FALSE(glz::read_json(b, actual)) << actual;
    ASSERT_TRUE(a.is_object());
    ASSERT_TRUE(b.is_object());
    a.get_object().erase("took_us");
    b.get_object().erase("took_us");
    EXPECT_EQ(glz::write_json(a).value(), glz::write_json(b).value());
  }

  static std::string explicitQuery(const std::string& body) {
    glz::generic_sorted_u64 query;
    auto error = glz::read_json(query, body);
    EXPECT_FALSE(error) << body;
    if (error) return {};
    glz::generic_sorted_u64 response = glz::generic_sorted_u64::object_t{};
    for (const char* key : {"request_id", "commit", "took_us", "error", "warnings", "profile", "more"}) {
      if (!query.contains(key)) continue;
      response[key] = std::move(query[key]);
      query.get_object().erase(key);
    }
    response["ops"]["q"] = std::move(query);
    return glz::write_json(response).value();
  }

  static bool waitForShardThreads(HttpServer& server, int expected,
                                  std::chrono::milliseconds timeout) {
    auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
      if (server.getRunningShardThreads() == expected) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < deadline);
    return server.getRunningShardThreads() == expected;
  }

  static std::set<std::string> idsOf(const std::vector<Doc>& docs) {
    std::set<std::string> s;
    for (auto& d : docs) {
      if (auto* v = find(d, "id")) {
        if (auto* str = std::get_if<std::string>(v)) s.insert(*str);
      }
    }
    return s;
  }

  static std::vector<std::string> splitLines(const std::string& body) {
    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start < body.size()) {
      std::size_t nl = body.find('\n', start);
      if (nl == std::string::npos) {
        lines.push_back(body.substr(start));
        break;
      }
      if (nl > start) lines.push_back(body.substr(start, nl - start));
      start = nl + 1;
    }
    return lines;
  }

  static void expectJsonObject(const std::string& body, bool pretty) {
    ASSERT_FALSE(body.empty());
    EXPECT_TRUE(body.ends_with("\n"));
    EXPECT_FALSE(body.ends_with("\n\n"));
    EXPECT_EQ(pretty, body.find('\n') < body.size() - 1);
    EXPECT_EQ('{', body.front());
    glz::generic_i64 root;
    ASSERT_FALSE(glz::read<glz::opts_validate{}>(root, body)) << body;
    EXPECT_TRUE(root.is_object());
  }

  static std::vector<std::string> prettyRecords(const std::string& body) {
    std::vector<std::string> records;
    std::size_t start = 0;
    while (start < body.size()) {
      auto separator = body.find("\n\n", start);
      if (separator == std::string::npos) {
        records.push_back(body.substr(start));
        break;
      }
      records.push_back(body.substr(start, separator + 1 - start));
      start = separator + 2;
    }
    return records;
  }

  static std::vector<std::string> idsInUpdateLine(const std::string& line) {
    std::vector<std::string> out;
    glz::generic_i64 root;
    if (glz::read_json(root, line)) return out;
    if (!root.is_object() || !root.contains("ids")) return out;
    auto* ids = root["ids"].get_if<glz::generic_i64::array_t>();
    if (ids == nullptr) return out;
    for (const auto& id : *ids) {
      if (auto* s = id.get_if<std::string>()) out.push_back(*s);
    }
    return out;
  }

  static void expectResponsesMatchApartFromIncarnation(std::string_view first, std::string_view second) {
    std::pmr::monotonic_buffer_resource arena;
    api::UpdateResponse a, b;
    ASSERT_TRUE(api::read_json(a, first, arena));
    ASSERT_TRUE(api::read_json(b, second, arena));
    ASSERT_FALSE(a.commit.empty());
    ASSERT_FALSE(b.commit.empty());
    EXPECT_EQ(CommitId::parse(a.commit).index_gen, CommitId::parse(b.commit).index_gen);
    a.commit = b.commit = {};
    a.writer_epoch = b.writer_epoch = 0;
    a.took_us = b.took_us = 0;
    std::string normalizedA, normalizedB;
    ASSERT_TRUE(api::write_json(a, normalizedA));
    ASSERT_TRUE(api::write_json(b, normalizedB));
    EXPECT_EQ(normalizedA, normalizedB);
  }

  static std::optional<int64_t> updateVersionInLine(const std::string& line) {
    glz::generic_i64 root;
    if (glz::read_json(root, line) || !root.is_object() ||
        !root.contains("update_version")) {
      return std::nullopt;
    }
    auto* version = root["update_version"].get_if<int64_t>();
    if (version == nullptr) return std::nullopt;
    return *version;
  }

  static void writeRawHttpChunk(beast::tcp_stream& stream, std::string_view body) {
    std::ostringstream os;
    os << std::hex << body.size();
    std::string frame = os.str();
    frame += "\r\n";
    frame += body;
    frame += "\r\n";
    net::write(stream, net::buffer(frame));
  }

  static bool readNextBodyLine(beast::tcp_stream& stream, beast::flat_buffer& buffer,
                               http::response_parser<http::buffer_body>& parser,
                               std::string& pending, std::string& line, std::string& err) {
    for (;;) {
      std::size_t nl = pending.find('\n');
      if (nl != std::string::npos) {
        line = pending.substr(0, nl);
        pending.erase(0, nl + 1);
        return true;
      }
      if (parser.is_done()) {
        err = "response ended before the next NDJSON line";
        return false;
      }

      std::array<char, 4096> body{};
      parser.get().body().data = body.data();
      parser.get().body().size = body.size();
      beast::error_code ec;
      http::read_some(stream, buffer, parser, ec);
      std::size_t produced = body.size() - parser.get().body().size;
      pending.append(body.data(), produced);
      if (ec == http::error::need_buffer) continue;
      if (ec) {
        err = ec.message();
        return false;
      }
    }
  }

  static bool drainBody(beast::tcp_stream& stream, beast::flat_buffer& buffer,
                        http::response_parser<http::buffer_body>& parser,
                        std::string& pending, std::string& err) {
    while (!parser.is_done()) {
      std::array<char, 4096> body{};
      parser.get().body().data = body.data();
      parser.get().body().size = body.size();
      beast::error_code ec;
      http::read_some(stream, buffer, parser, ec);
      std::size_t produced = body.size() - parser.get().body().size;
      pending.append(body.data(), produced);
      if (ec == http::error::need_buffer) continue;
      if (ec) {
        err = ec.message();
        return false;
      }
    }
    return true;
  }
};

TEST_F(HttpApiTest, health) {
  auto res = httpRequest(port(), http::verb::get, "/health");
  EXPECT_EQ(200, res.result_int());
  EXPECT_NE(res.body().find(R"("status")"), std::string::npos);
}

// A stopping node leaves rotation while it drains; liveness is unchanged.
TEST_F(HttpApiTest, readyFailsWhileTheNodeDrains) {
  LuxirNode node{LuxirConfig{}};
  HttpServer localServer(node, 1, 0);
  localServer.start();
  EXPECT_EQ(200, httpRequest(localServer.getPort(), http::verb::get, "/ready").result_int());
  node.beginDrain();
  auto ready = httpRequest(localServer.getPort(), http::verb::get, "/ready");
  EXPECT_EQ(503, ready.result_int());
  EXPECT_NE(std::string::npos, ready.body().find("shutting down")) << ready.body();
  EXPECT_EQ(200, httpRequest(localServer.getPort(), http::verb::get, "/health").result_int());
  localServer.shutdown();
}

TEST_F(HttpApiTest, prettySearch) {
  helper.index(flatdoc("id", "pretty"), UpdateMessage::COMMIT);
  for (const char* query : {"?pretty", "?pretty=true", "?pretty=false&pretty"}) {
    auto res = httpRequest(port(), http::verb::post,
        std::string("/collections/main/_search") + query,
        R"({"query":{"all":true},"fields":["id"]})");
    ASSERT_EQ(200, res.result_int()) << res.body();
    EXPECT_EQ("application/json", res[http::field::content_type]);
    EXPECT_TRUE(res.chunked());
    expectJsonObject(res.body(), true);
    EXPECT_TRUE(res.body().starts_with("{\n  \"commit\": ")) << res.body();
  }
}

TEST_F(HttpApiTest, prettySearchMultipleBatches) {
  helper.indexAll(std::array{flatdoc("id", "p1"), flatdoc("id", "p2"), flatdoc("id", "p3")},
                  UpdateMessage::COMMIT);
  for (int parallel : {0, -1}) {
    auto res = httpRequest(port(), http::verb::post, "/collections/main/_search?pretty",
        R"({"max_parallel":)" + std::to_string(parallel) + R"(,"ops":{
          "a":{"top_docs":{"query":{"all":true},"limit":-1,"batch_size":1,"fields":["id"]}},
          "b":{"top_docs":{"query":{"all":true},"limit":-1,"batch_size":1,"fields":["id"]}}
        }})");
    ASSERT_EQ(200, res.result_int()) << res.body();
    EXPECT_EQ("application/json", res[http::field::content_type]);
    EXPECT_TRUE(res.body().ends_with("\n"));
    EXPECT_FALSE(res.body().ends_with("\n\n"));
    auto records = prettyRecords(res.body());
    ASSERT_GT(records.size(), 1u);
    std::map<std::string, std::size_t> docsByOp;
    for (const auto& record : records) {
      expectJsonObject(record, true);
      glz::generic_i64 root;
      ASSERT_FALSE(glz::read_json(root, record));
      EXPECT_FALSE(root.contains("docs"));
      if (root.contains("ops")) {
        for (const auto& [name, op] : root["ops"].get_object()) {
          if (op.contains("docs")) docsByOp[name] += op["docs"].get_array().size();
        }
      }
    }
    EXPECT_EQ((std::map<std::string, std::size_t>{{"a", 3}, {"b", 3}}), docsByOp);
  }
}

TEST_F(HttpApiTest, buildInfo) {
  for (const auto* target : {"/", "/?pretty=false"}) {
    auto res = httpRequest(port(), http::verb::get, target);
    ASSERT_EQ(200, res.result_int()) << res.body();
    EXPECT_EQ("application/json", res[http::field::content_type]);
    expectJsonObject(res.body(), std::string_view(target) == "/");
    glz::generic_i64 root;
    ASSERT_FALSE(glz::read_json(root, res.body()));
    EXPECT_EQ(buildInfo().version, root["version"].get_string());
    EXPECT_EQ(buildInfo().sourceCommit, root["source_commit"].get_string());
    EXPECT_EQ(buildInfo().cpuTarget, root["cpu_target"].get_string());
    EXPECT_EQ(kernelInfo().faissSimd, root["faiss_simd"].get_string());
    EXPECT_EQ(kernelInfo().blasCore, root["blas_core"].get_string());
  }
  // OpenBLAS reports "Unknown" when read before its load-time core selection.
  EXPECT_FALSE(kernelInfo().faissSimd.empty());
  EXPECT_NE("Unknown", kernelInfo().blasCore);
  auto res = httpRequest(port(), http::verb::post, "/");
  EXPECT_EQ(405, res.result_int());
  EXPECT_EQ("GET", res[http::field::allow]);

  // _stats (shared with gRPC) and Prometheus report the same commit and kernels.
  auto stats = httpRequest(port(), http::verb::get, "/_stats");
  glz::generic_i64 statsJson;
  ASSERT_FALSE(glz::read_json(statsJson, stats.body())) << stats.body();
  EXPECT_EQ(buildInfo().sourceCommit, statsJson["service"]["source_commit"].get_string());
  EXPECT_EQ(kernelInfo().faissSimd, statsJson["service"]["faiss_simd"].get_string());
  EXPECT_EQ(kernelInfo().blasCore, statsJson["service"]["blas_core"].get_string());
  auto metrics = httpRequest(port(), http::verb::get, "/metrics");
  EXPECT_NE(std::string::npos, metrics.body().find("source_commit=\"" + std::string(buildInfo().sourceCommit) + "\""));
  EXPECT_NE(std::string::npos, metrics.body().find("faiss_simd=\"" + kernelInfo().faissSimd + "\""));
  EXPECT_NE(std::string::npos, metrics.body().find("blas_core=\"" + kernelInfo().blasCore + "\""));
}

TEST_F(HttpApiTest, prettyIgnoredForDocsFormat) {
  helper.index(flatdoc("id", "p1"), UpdateMessage::COMMIT);
  for (bool bodyFormat : {false, true}) {
    std::string target = "/collections/main/_search?fields=id";
    if (!bodyFormat) target += "&format=docs";
    std::string body = bodyFormat ? R"({"query":{"all":true},"response_format":"docs"})"
                                  : R"({"query":{"all":true}})";
    auto compact = httpRequest(port(), http::verb::post, target, body);
    ASSERT_EQ(200, compact.result_int()) << compact.body();
    for (const char* pretty : {"&pretty", "&pretty=false"}) {
      auto res = httpRequest(port(), http::verb::post, target + pretty, body);
      ASSERT_EQ(200, res.result_int()) << res.body();
      EXPECT_EQ("application/x-ndjson", res[http::field::content_type]);
      EXPECT_EQ(compact.body(), res.body());
      EXPECT_EQ("{\"id\":\"p1\"}\n", res.body());
    }
    auto explain = httpRequest(port(), http::verb::post, target + "&pretty&explain=request", body);
    EXPECT_EQ(400, explain.result_int());
    EXPECT_NE(std::string::npos, explain.body().find("format=docs cannot be combined with explain"));
  }
}

TEST_F(HttpApiTest, prettyValidatesUrlValue) {
  for (const char* contentType : {"application/json", "application/x-ndjson"}) {
    for (const char* value : {"yes", "1", "0", "TRUE", "%20true"}) {
      auto res = httpRequest(port(), http::verb::post,
          std::string("/collections/main/_update?pretty=") + value, "{}", contentType);
      EXPECT_EQ(400, res.result_int()) << res.body();
      std::string decoded = std::string_view(value) == "%20true" ? " true" : value;
      EXPECT_NE(std::string::npos, res.body().find(
          "invalid URL parameter 'pretty': expected true or false, got '" + decoded + "'"));
      expectJsonObject(res.body(), false);
    }
  }
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"all":true},"pretty":true})");
  EXPECT_EQ(400, res.result_int()) << res.body();
}

TEST_F(HttpApiTest, prettyExplainAndErrors) {
  for (bool pretty : {false, true}) {
    std::string target = "/collections/main/_search?explain=request";
    if (pretty) target += "&pretty";
    auto explain = httpRequest(port(), http::verb::post, target, R"({"query":{"all":true}})");
    ASSERT_EQ(200, explain.result_int()) << explain.body();
    expectJsonObject(explain.body(), pretty);
    auto error = httpRequest(port(), http::verb::post, target, "{bad json");
    ASSERT_EQ(400, error.result_int()) << error.body();
    expectJsonObject(error.body(), pretty);
    auto wrongMethod = httpRequest(port(), http::verb::put, target);
    ASSERT_EQ(405, wrongMethod.result_int());
    EXPECT_EQ("GET, POST", wrongMethod[http::field::allow]);
    expectJsonObject(wrongMethod.body(), pretty);
  }
}

TEST_F(HttpApiTest, prettySearchError) {
  helper.index(flatdoc("id", "p1"), UpdateMessage::COMMIT);
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search?pretty",
      R"({"query":{"all":true},"fields":["nosuchfield"]})");
  ASSERT_EQ(400, res.result_int()) << res.body();
  EXPECT_EQ("application/json", res[http::field::content_type]);
  expectJsonObject(res.body(), true);
  EXPECT_NE(std::string::npos, res.body().find("\"error\":"));
}

TEST_F(HttpApiTest, matchAnalyzer) {
  ASSERT_TRUE(helper.index(flatdoc("id", "a1", "title_un", "Pony"), UpdateMessage::COMMIT).success);
  auto search = [&](std::string_view analyzer) {
    return httpRequest(port(), http::verb::post, "/collections/main/_search",
        std::string(R"({"query":{"match":{"title_un":"PONIES","analyzer":")") +
            std::string(analyzer) + R"("}}})");
  };
  auto res = search("english");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_NE(std::string::npos, res.body().find("\"a1\"")) << res.body();
  res = search("standard");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_EQ(std::string::npos, res.body().find("\"a1\"")) << res.body();
  res = search("title_un");
  ASSERT_EQ(400, res.result_int()) << res.body();
  EXPECT_NE(std::string::npos, res.body().find("unknown_analyzer")) << res.body();
  EXPECT_NE(std::string::npos, res.body().find("unknown analyzer 'title_un'")) << res.body();
  EXPECT_NE(std::string::npos, res.body().find("valid analyzers: ")) << res.body();
}

TEST_F(HttpApiTest, prettyNdjsonIngest) {
  // Each explicit group end emits an ack; EOF then closes without another record.
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_update?pretty",
      "{\"id\":\"p1\"}\n{\"_end_\":{}}\n{\"id\":\"p2\"}\n{\"_end_\":{}}\n",
      "application/x-ndjson");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_EQ("application/json", res[http::field::content_type]);
  EXPECT_TRUE(res.chunked());
  auto records = prettyRecords(res.body());
  ASSERT_EQ(2u, records.size()) << res.body();
  for (const auto& record : records) expectJsonObject(record, true);
}

TEST_F(HttpApiTest, invalidNdjsonCommitClosesKeepAlive) {
  net::io_context ioc;
  beast::tcp_stream stream(ioc);
  stream.connect(tcp::endpoint(net::ip::make_address("127.0.0.1"), (unsigned short)port()));
  http::request<http::string_body> req{http::verb::post,
                                      "/collections/main/_update?commit=no", 11};
  req.set(http::field::content_type, "application/x-ndjson");
  req.keep_alive(true);
  req.body() = "{\"id\":\"unread\"}\n";
  req.prepare_payload();
  http::write(stream, req);

  beast::flat_buffer buffer;
  http::response<http::string_body> res;
  http::read(stream, buffer, res);
  ASSERT_EQ(400, res.result_int()) << res.body();
  EXPECT_NE(std::string::npos, res.body().find("unknown commit mode 'no'"));
  EXPECT_FALSE(res.keep_alive());
  http::response<http::string_body> next;
  beast::error_code ec;
  http::read(stream, buffer, next, ec);
  EXPECT_EQ(http::error::end_of_stream, ec);
}

TEST_F(HttpApiTest, prettyNdjsonFailureAfterAck) {
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_update?pretty",
      "{\"id\":\"p1\"}\n{\"_end_\":{}}\n{bad json\n", "application/x-ndjson");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_EQ("application/json", res[http::field::content_type]);
  auto records = prettyRecords(res.body());
  ASSERT_EQ(2u, records.size()) << res.body();
  for (const auto& record : records) expectJsonObject(record, true);
  EXPECT_NE(std::string::npos, records.back().find("\"error\":"));
}

TEST_F(HttpApiTest, prettyResetsOnKeepAlive) {
  helper.index(flatdoc("id", "p1"), UpdateMessage::COMMIT);
  net::io_context ioc;
  beast::tcp_stream stream(ioc);
  stream.connect(tcp::endpoint(net::ip::make_address("127.0.0.1"), (unsigned short)port()));
  beast::flat_buffer buffer;
  for (const char* target : {"/collections/main/_search?fields=id&pretty",
                             "/collections/main/_search?fields=id&pretty",
                             "/health", "/collections/main/_search?fields=id"}) {
    http::request<http::string_body> req{http::verb::get, target, 11};
    req.keep_alive(true);
    http::write(stream, req);
    http::response<http::string_body> res;
    http::read(stream, buffer, res);
    ASSERT_EQ(200, res.result_int()) << res.body();
    bool pretty = std::string_view(target).ends_with("&pretty");
    expectJsonObject(res.body(), pretty);
    EXPECT_EQ(pretty || std::string_view(target) == "/health"
                  ? "application/json" : "application/x-ndjson", res[http::field::content_type]);
  }
}

// Four connections accepted in sequence must land on four different shards,
// and a persistent connection must never migrate between shard threads.
TEST_F(HttpApiTest, connectionsStayPinnedToIoShards) {
  helper.index(flatdoc("id", std::string("shard-affinity"),
                       "affinity_s", std::string("shard-affinity")),
               UpdateMessage::COMMIT);

  HttpServer shardServer(*LuxirTest::luxirNode, 4, 0);
  shardServer.start();

  struct Connection {
    beast::tcp_stream stream;
    beast::flat_buffer buffer;
    explicit Connection(net::io_context& ioc) : stream(ioc) {}
  };

  net::io_context clientIoc;
  tcp::resolver resolver(clientIoc);
  auto endpoint = resolver.resolve("127.0.0.1", std::to_string(shardServer.getPort()));
  std::vector<std::unique_ptr<Connection>> connections;
  for (int i = 0; i < 4; i++) {
    auto connection = std::make_unique<Connection>(clientIoc);
    connection->stream.connect(endpoint);
    connections.push_back(std::move(connection));
  }

  auto requestThreadId = [](Connection& connection) -> std::optional<int64_t> {
    http::request<http::string_body> request(
        http::verb::post, "/collections/main/_search", 11);
    request.set(http::field::host, "127.0.0.1");
    request.set(http::field::content_type, "application/json");
    request.keep_alive(true);
    request.body() =
        R"({"profile":true,"max_parallel":-2,"ops":{"affinity":{"field_facet":{"field":"affinity_s","limit":-1}}}})";
    request.prepare_payload();
    http::write(connection.stream, request);

    http::response<http::string_body> response;
    http::read(connection.stream, connection.buffer, response);
    if (response.result() != http::status::ok) {
      ADD_FAILURE() << response;
      return std::nullopt;
    }

    glz::generic_i64 root;
    if (glz::read_json(root, response.body()) || !root.is_object() ||
        !root.contains("profile")) {
      ADD_FAILURE() << response.body();
      return std::nullopt;
    }
    auto* ops = root["profile"]["ops"].get_if<glz::generic_i64::array_t>();
    if (ops == nullptr || ops->empty()) {
      ADD_FAILURE() << response.body();
      return std::nullopt;
    }
    auto* pieces = (*ops)[0]["pieces"].get_if<glz::generic_i64::array_t>();
    if (pieces == nullptr || pieces->empty()) {
      ADD_FAILURE() << response.body();
      return std::nullopt;
    }
    auto* threadId = (*pieces)[0]["thread_id"].get_if<int64_t>();
    if (threadId == nullptr) ADD_FAILURE() << response.body();
    return threadId == nullptr ? std::nullopt : std::optional<int64_t>(*threadId);
  };

  std::set<int64_t> shardThreads;
  std::vector<int64_t> firstThreads;
  for (auto& connection : connections) {
    auto threadId = requestThreadId(*connection);
    ASSERT_TRUE(threadId.has_value());
    firstThreads.push_back(*threadId);
    shardThreads.insert(*threadId);
  }
  EXPECT_EQ(4u, shardThreads.size());

  for (std::size_t i = 0; i < connections.size(); i++) {
    auto threadId = requestThreadId(*connections[i]);
    ASSERT_TRUE(threadId.has_value());
    EXPECT_EQ(firstThreads[i], *threadId);
  }

  for (auto& connection : connections) {
    beast::error_code ec;
    connection->stream.socket().shutdown(tcp::socket::shutdown_both, ec);
  }
  connections.clear();
  shardServer.shutdown();
}

TEST_F(HttpApiTest, idleIoShardsExitAndRespawn) {
  HttpServer idleServer(*LuxirTest::luxirNode, 4, 0, -1,
                        std::chrono::milliseconds(30));
  idleServer.start();

  struct Connection {
    beast::tcp_stream stream;
    beast::flat_buffer buffer;
    explicit Connection(net::io_context& ioc) : stream(ioc) {}
  };

  net::io_context clientIoc;
  tcp::resolver resolver(clientIoc);
  auto endpoint = resolver.resolve("127.0.0.1", std::to_string(idleServer.getPort()));
  std::vector<std::unique_ptr<Connection>> connections;
  for (int i = 0; i < 4; i++) {
    auto connection = std::make_unique<Connection>(clientIoc);
    connection->stream.connect(endpoint);
    connections.push_back(std::move(connection));
  }
  ASSERT_TRUE(waitForShardThreads(idleServer, 4, std::chrono::seconds(3)));

  for (auto& connection : connections) {
    http::request<http::empty_body> request(http::verb::get, "/health", 11);
    request.set(http::field::host, "127.0.0.1");
    request.keep_alive(true);
    http::write(connection->stream, request);
    http::response<http::string_body> response;
    http::read(connection->stream, connection->buffer, response);
    ASSERT_EQ(200, response.result_int()) << response.body();
  }

  for (auto& connection : connections) {
    beast::error_code ec;
    connection->stream.socket().shutdown(tcp::socket::shutdown_both, ec);
    connection->stream.socket().close(ec);
  }
  connections.clear();
  ASSERT_TRUE(waitForShardThreads(idleServer, 1, std::chrono::seconds(3)))
      << "running shard threads=" << idleServer.getRunningShardThreads();

  // Occupy the warm floor so the next connection must revive a parked shard.
  auto floorConnection = std::make_unique<Connection>(clientIoc);
  floorConnection->stream.connect(endpoint);
  http::request<http::empty_body> floorRequest(http::verb::get, "/health", 11);
  floorRequest.set(http::field::host, "127.0.0.1");
  floorRequest.keep_alive(true);
  http::write(floorConnection->stream, floorRequest);
  http::response<http::string_body> floorResponse;
  http::read(floorConnection->stream, floorConnection->buffer, floorResponse);
  ASSERT_EQ(200, floorResponse.result_int()) << floorResponse.body();

  auto revived = httpRequest(idleServer.getPort(), http::verb::get, "/health");
  EXPECT_EQ(200, revived.result_int()) << revived.body();

  beast::error_code ec;
  floorConnection->stream.socket().shutdown(tcp::socket::shutdown_both, ec);
  floorConnection->stream.socket().close(ec);
  idleServer.shutdown();
}

TEST_F(HttpApiTest, idleIoShardChurn) {
  HttpServer idleServer(*LuxirTest::luxirNode, 4, 0, -1,
                        std::chrono::milliseconds(1));
  idleServer.start();

  // Keep shard 0 occupied so sequential connections repeatedly exercise the
  // exit/reap/respawn window on the non-floor shards.
  net::io_context holderIoc;
  tcp::resolver holderResolver(holderIoc);
  beast::tcp_stream holder(holderIoc);
  holder.connect(holderResolver.resolve(
      "127.0.0.1", std::to_string(idleServer.getPort())));
  http::request<http::empty_body> holderRequest(http::verb::get, "/health", 11);
  holderRequest.set(http::field::host, "127.0.0.1");
  holderRequest.keep_alive(true);
  http::write(holder, holderRequest);
  beast::flat_buffer holderBuffer;
  http::response<http::string_body> holderResponse;
  http::read(holder, holderBuffer, holderResponse);
  ASSERT_EQ(200, holderResponse.result_int()) << holderResponse.body();

  for (int i = 0; i < 300; i++) {
    auto response = httpRequest(idleServer.getPort(), http::verb::get, "/health");
    ASSERT_EQ(200, response.result_int()) << "request=" << i << ' ' << response.body();
  }

  std::atomic<int> failures{0};
  std::vector<std::thread> clients;
  for (int i = 0; i < 24; i++) {
    clients.emplace_back([&idleServer, &failures] {
      try {
        auto response = httpRequest(idleServer.getPort(), http::verb::get, "/health");
        if (response.result_int() != 200) failures.fetch_add(1, std::memory_order_relaxed);
      } catch (...) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& client : clients) client.join();
  EXPECT_EQ(0, failures.load(std::memory_order_relaxed));

  beast::error_code ec;
  holder.socket().shutdown(tcp::socket::shutdown_both, ec);
  holder.socket().close(ec);
  idleServer.shutdown();
}

TEST_F(HttpApiTest, statsNodeWideAndPerCollection) {
  auto nodeStats = httpRequest(port(), http::verb::get, "/_stats");
  ASSERT_EQ(200, nodeStats.result_int()) << nodeStats.body();
  glz::generic_i64 nodeJson;
  ASSERT_FALSE(glz::read_json(nodeJson, nodeStats.body())) << nodeStats.body();
  // The default node response is the cheap counters only: no collection walk.
  EXPECT_FALSE(nodeJson.contains("totals"));
  EXPECT_FALSE(nodeJson.contains("collections"));
  EXPECT_TRUE(nodeJson.contains("memory"));
  EXPECT_TRUE(nodeJson.contains("service"));
  EXPECT_FALSE(nodeJson.contains("system"));
  auto walked = httpRequest(port(), http::verb::get, "/_stats?collections=true");
  ASSERT_EQ(200, walked.result_int()) << walked.body();
  glz::generic_i64 walkedJson;
  ASSERT_FALSE(glz::read_json(walkedJson, walked.body())) << walked.body();
  EXPECT_TRUE(walkedJson.contains("totals"));
  EXPECT_TRUE(walkedJson.contains("collections"));

  CollectionHelper metadataHelper("metadata");
  ASSERT_TRUE(metadataHelper.index(flatdoc("id", "one", "n_i", 7), UpdateMessage::COMMIT).success);
  auto metadataReader = metadataHelper.getIndexWriter()->snapshots.readers.getReader();
  auto metadataField = metadataReader->field("n_i");
  const auto* record = metadataField.at(0);
  ASSERT_NE(nullptr, record);
  ASSERT_NE(nullptr, metadataReader->segments()[0].postingsReader().openNumericLeafMeta(*record));

  // The jemalloc block is present only on jemalloc.
  auto memoryStats = httpRequest(port(), http::verb::get, "/_stats");
  ASSERT_EQ(200, memoryStats.result_int()) << memoryStats.body();
  glz::generic_i64 memoryJson;
  ASSERT_FALSE(glz::read_json(memoryJson, memoryStats.body())) << memoryStats.body();
  ASSERT_TRUE(memoryJson.contains("memory"));
  EXPECT_TRUE(memoryJson["memory"].contains("indexing_budget"));
  EXPECT_EQ(processAllocatorStats().has_value(),
            memoryJson["memory"].contains("jemalloc"));
  if (memoryJson["memory"].contains("jemalloc")) {
    EXPECT_TRUE(memoryJson["memory"]["jemalloc"].contains("allocated_bytes"));
    EXPECT_TRUE(memoryJson["memory"]["jemalloc"].contains("version"));
  }
  const auto& metadata = memoryJson["memory"]["field_metadata"];
  EXPECT_GT(metadata["entries"].get<int64_t>(), 0);
  EXPECT_GT(metadata["pages"].get<int64_t>(), 0);
  EXPECT_GT(metadata["opened_entries"].get<int64_t>(), 0);
  EXPECT_GT(metadata["opened_pages"].get<int64_t>(), 0);
  EXPECT_GE(metadata["names"].get<int64_t>(), 1);
  int64_t liveViewBytes = metadata.contains("live_view_bytes") ? metadata["live_view_bytes"].get<int64_t>() : 0;
  EXPECT_EQ(metadata["bytes"].get<int64_t>(),
            metadata["directory_bytes"].get<int64_t>() + metadata["page_bytes"].get<int64_t>()
                + metadata["entry_bytes"].get<int64_t>() + metadata["name_bytes"].get<int64_t>()
                + metadata["opened_page_bytes"].get<int64_t>() + metadata["opened_entry_bytes"].get<int64_t>()
                + liveViewBytes);
  for (int i = 0; i < 100; i++) {
    EXPECT_FALSE(metadataReader->field(std::format("absent_{}_i", i)).exists());
  }
  auto afterMissing = httpRequest(port(), http::verb::get, "/_stats");
  ASSERT_EQ(200, afterMissing.result_int()) << afterMissing.body();
  glz::generic_i64 afterMissingJson;
  ASSERT_FALSE(glz::read_json(afterMissingJson, afterMissing.body()));
  EXPECT_EQ(metadata["names"].get<int64_t>(),
            afterMissingJson["memory"]["field_metadata"]["names"].get<int64_t>());
  EXPECT_EQ(metadata["name_bytes"].get<int64_t>(),
            afterMissingJson["memory"]["field_metadata"]["name_bytes"].get<int64_t>());
  // Flags are strict booleans; system stats are node-wide.
  for (const char* target : {"/_stats?collections=yes", "/_stats?format=xml",
                             "/collections/main/_stats?system=true"}) {
    auto rejected = httpRequest(port(), http::verb::get, target);
    EXPECT_EQ(400, rejected.result_int()) << target << ": " << rejected.body();
  }

  auto collectionStats =
      httpRequest(port(), http::verb::get, "/collections/main/_stats");
  ASSERT_EQ(200, collectionStats.result_int()) << collectionStats.body();
  glz::generic_i64 collectionJson;
  ASSERT_FALSE(glz::read_json(collectionJson, collectionStats.body()))
      << collectionStats.body();
  auto* collections =
      collectionJson["collections"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, collections);
  ASSERT_EQ(1, collections->size());
  auto* name = (*collections)[0]["name"].get_if<std::string>();
  ASSERT_NE(nullptr, name);
  EXPECT_EQ("main", *name);
  EXPECT_FALSE(collectionJson.contains("memory"));
  EXPECT_FALSE(collectionJson.contains("service"));

  auto* shards = (*collections)[0]["shards"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, shards);
  ASSERT_EQ(1, shards->size());
  EXPECT_FALSE((*shards)[0]["index"].contains("segments"));
}

TEST_F(HttpApiTest, loadClassificationsAreOptInAndFanoutMetricsAreAlwaysPresent) {
  bool saved = LoadRegistry::enabled.exchange(false);
  auto restore = scope_guard([&] { LoadRegistry::enabled.store(saved); });
  auto disabled = httpRequest(port(), http::verb::get, "/metrics");
  ASSERT_EQ(200, disabled.result_int());
  EXPECT_EQ(std::string::npos, disabled.body().find("luxir_debug_load_"));
  for (const char* name : {"luxir_search_fanout_parallel_searches_total ",
                          "luxir_search_fanout_decisions_total{outcome=\"capped\"} ",
                          "luxir_search_fanout_shares_total ",
                          "luxir_debug_fanout_share_start_delay_ns_sum ",
                          "luxir_debug_fanout_share_start_delay_count ",
                          "luxir_debug_fanout_share_start_delay_ns_max ",
                          "luxir_debug_fanout_share_run_ns_sum ",
                          "luxir_debug_fanout_share_estimated_ns_sum ",
                          "luxir_debug_fanout_share_publisher_runs_total ",
                          "luxir_debug_fanout_share_credit_ns_sum ",
                          "luxir_debug_fanout_share_decisions_total{shares=\"2\"} ",
                          "luxir_debug_fanout_share_decisions_total{shares=\"3\"} ",
                          "luxir_debug_fanout_share_decisions_total{shares=\"4\"} ",
                          "luxir_debug_fanout_share_decisions_total{shares=\"5+\"} ",
                          "luxir_debug_fanout_share_kept_estimated_ns_sum ",
                          "luxir_debug_fanout_share_largest_published_estimated_ns_sum ",
                          "luxir_debug_fanout_share_wait_ns_sum ",
                          "luxir_debug_fanout_share_wait_count "}) {
    EXPECT_NE(std::string::npos, disabled.body().find(name)) << name;
  }

  LoadRegistry::enabled.store(true);
  for (const char* target : {"/metrics", "/_stats?format=prometheus"}) {
    auto metrics = httpRequest(port(), http::verb::get, target);
    ASSERT_EQ(200, metrics.result_int()) << target;
    for (const char* name : {"luxir_debug_load_samples_total{", "luxir_debug_load_hot_threads_sum{",
                            "luxir_debug_load_cpus{", "luxir_debug_load_slots_exhausted_total ",
                            "luxir_debug_fanout_share_decisions_total{", "luxir_search_fanout_decisions_total{"}) {
      EXPECT_NE(std::string::npos, metrics.body().find(name)) << name;
    }
  }
  auto json = httpRequest(port(), http::verb::get, "/_stats");
  ASSERT_EQ(200, json.result_int());
  EXPECT_EQ(std::string::npos, json.body().find("luxir_debug_"));
}

TEST_F(HttpApiTest, statsSegmentsAfterCommit) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"stats-1","title_w":"segment stats"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  auto response =
      httpRequest(port(), http::verb::get, "/collections/main/_stats?segments=true");
  ASSERT_EQ(200, response.result_int()) << response.body();
  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, response.body())) << response.body();

  auto* segmentCount = root["totals"]["segments"].get_if<int64_t>();
  auto* committedCount = root["totals"]["committed_segments"].get_if<int64_t>();
  ASSERT_NE(nullptr, segmentCount);
  ASSERT_NE(nullptr, committedCount);
  EXPECT_GT(*segmentCount, 0);
  EXPECT_EQ(*segmentCount, *committedCount);
  auto* totalBytes = root["totals"]["bytes"].get_if<int64_t>();
  ASSERT_NE(nullptr, totalBytes);
  EXPECT_GT(*totalBytes, 0);

  auto* collections = root["collections"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, collections);
  auto* shards = (*collections)[0]["shards"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, shards);
  auto* segments =
      (*shards)[0]["index"]["segments"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, segments);
  EXPECT_EQ((size_t)*segmentCount, segments->size());
  auto* committed = (*segments)[0]["committed"].get_if<bool>();
  ASSERT_NE(nullptr, committed);
  EXPECT_TRUE(*committed);
  auto* segmentBytes = (*segments)[0]["bytes"].get_if<int64_t>();
  ASSERT_NE(nullptr, segmentBytes);
  EXPECT_GT(*segmentBytes, 0);

  // Filesystem-visible ids use their on-disk spelling: "seg" is the segment's
  // data-file prefix, and live_gen is absent when there are no deletes.
  auto* seg = (*segments)[0]["seg"].get_if<std::string>();
  ASSERT_NE(nullptr, seg);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto info = readDurableIndexInfo(helper.getIndexWriter()->dir);
  const auto& segment = info->segments[0];
  EXPECT_EQ("s" + Postings::segmentKey(segment.seg_id, segment.creator_epoch), *seg);
  EXPECT_FALSE((*segments)[0].contains("live_gen"));
}

// ?columns=true adds per-segment zone statistics for INT and DATE columns,
// which tell time-ordered from shuffled timestamps, and count the block
// kinds: status codes in runs of 600 take RUNS, random ones DICT.
TEST_F(HttpApiTest, statsColumnZones) {
  constexpr int64_t CODES[] = {200, 301, 404, 503};
  auto columns = [&](const char* name, bool shuffle) {
    CollectionHelper zones(name);
    std::vector<int64_t> times;
    for (int64_t i = 0; i < 4 * (int64_t)IntColReader::BLOCK_SIZE; i++) {
      times.push_back(1700000000000 + i * 1000);
    }
    std::mt19937_64 rng(7);
    if (shuffle) std::shuffle(times.begin(), times.end(), rng);
    std::vector<Doc> docs;
    for (size_t i = 0; i < times.size(); i++) {
      docs.push_back(flatdoc("id", std::to_string(i), "ts_dt", times[i],
                             "run_i", CODES[i / 600 % 4], "code_i", CODES[rng() % 4]));
    }
    EXPECT_TRUE(zones.indexAll(docs, UpdateMessage::COMMIT).success);
    auto response = httpRequest(port(), http::verb::get,
                                std::format("/collections/{}/_stats?columns=true", name));
    EXPECT_EQ(200, response.result_int()) << response.body();
    glz::generic_i64 root;
    EXPECT_FALSE(glz::read_json(root, response.body())) << response.body();
    auto& segments = root["collections"][0]["shards"][0]["index"]["segments"];
    EXPECT_EQ(1u, segments.get<glz::generic_i64::array_t>().size()) << response.body();
    std::map<std::string, glz::generic_i64> byField;
    for (auto& column : segments[0]["columns"].get<glz::generic_i64::array_t>()) {
      byField[column["field"].get<std::string>()] = column;
    }
    for (const char* field : {"ts_dt", "run_i", "code_i"}) {
      EXPECT_TRUE(byField.contains(field)) << field << ": " << response.body();
      auto& column = byField[field];
      EXPECT_EQ((int64_t)times.size(), column["values"].get<int64_t>()) << field;
      EXPECT_EQ(4, column["blocks"].get<int64_t>()) << field;
    }
    EXPECT_EQ(1700000000000, byField["ts_dt"]["min"].get<int64_t>());
    return byField;
  };
  auto sorted = columns("zones_sorted", false);
  EXPECT_NEAR(1.0, sorted["ts_dt"]["zone_overlap"].get<double>(), 0.01);
  EXPECT_EQ(4, sorted["ts_dt"]["linear_blocks"].get<int64_t>());
  EXPECT_EQ(4, sorted["run_i"]["runs_blocks"].get<int64_t>());
  EXPECT_LT(sorted["run_i"]["bits_per_value"].get<double>(), 1);
  EXPECT_EQ(4, sorted["code_i"]["dict_blocks"].get<int64_t>());
  EXPECT_LT(sorted["code_i"]["bits_per_value"].get<double>(), 3);
  EXPECT_GT(columns("zones_shuffled", true)["ts_dt"]["zone_overlap"].get<double>(), 3.9);
}

TEST_F(HttpApiTest, statsFieldBytes) {
  helper.getIndexWriter()->setAutomaticMerges(false);
  auto old = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"fb-2","title_w":"beta"}],"commit":{}})");
  ASSERT_EQ(200, old.result_int()) << old.body();
  SchemaBuilder schema;
  auto& field = schema.field("title_w");
  field.parent = "_w";
  field.common_grams = 1500;
  schema.set(helper.collection());
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"fb-1","title_w":"alpha beta gamma","year_i":2001},)"
      R"({"id":"fb-3","title_w":"gamma delta"},{"id":"fb-4","year_i":2003}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  auto indexOf = [](glz::generic_i64& root) -> glz::generic_i64* {
    auto* collections = root["collections"].get_if<glz::generic_i64::array_t>();
    if (collections == nullptr || collections->size() != 1) return nullptr;
    auto* shards = (*collections)[0]["shards"].get_if<glz::generic_i64::array_t>();
    return shards != nullptr && shards->size() == 1 ? &(*shards)[0]["index"] : nullptr;
  };
  auto num = [](glz::generic_i64& obj, const char* key) -> int64_t {
    if (!obj.contains(key)) return 0;
    auto* value = obj[key].get_if<int64_t>();
    return value ? *value : 0;
  };

  auto response = httpRequest(port(), http::verb::get,
                              "/collections/main/_stats?field_bytes=true&segments=true");
  ASSERT_EQ(200, response.result_int()) << response.body();
  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, response.body())) << response.body();
  auto* index = indexOf(root);
  ASSERT_NE(nullptr, index) << response.body();

  auto* fields = (*index)["field_bytes"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, fields) << response.body();
  int64_t attributed = 0;
  glz::generic_i64* title = nullptr;
  glz::generic_i64* pairs = nullptr;
  glz::generic_i64* year = nullptr;
  for (auto& field : *fields) {
    attributed += num(field, "bytes");
    auto* name = field["field"].get_if<std::string>();
    auto* type = field["type"].get_if<std::string>();
    ASSERT_TRUE(name != nullptr && type != nullptr) << response.body();
    if (*name == "title_w" && *type == "text") title = &field;
    if (*name == "title_w__cgram_") pairs = &field;
    if (year == nullptr && name->starts_with("year_i") && num(field, "column_bytes") > 0) year = &field;
  }
  ASSERT_NE(nullptr, title) << response.body();
  ASSERT_NE(nullptr, pairs) << response.body();
  ASSERT_NE(nullptr, year) << response.body();
  EXPECT_EQ(3, num(*title, "docs"));
  EXPECT_EQ(5, num(*title, "terms"));
  EXPECT_EQ(6, num(*title, "positions"));
  EXPECT_EQ(2, num(*title, "segments"));
  EXPECT_EQ(1, num(*pairs, "common_gram_segments"));
  EXPECT_EQ(3, num(*pairs, "common_gram_pairs"));
  EXPECT_EQ(4, num(*pairs, "common_gram_words"));
  for (const char* kind : {"terms_bytes", "postings_bytes", "positions_bytes", "norms_bytes"}) {
    EXPECT_GT(num(*title, kind), 0) << kind;
  }
  auto titleBytes = num(*title, "terms_bytes") + num(*title, "term_index_bytes") + num(*title, "postings_bytes")
      + num(*title, "positions_bytes") + num(*title, "norms_bytes") + num(*title, "docs_with_field_bytes");
  EXPECT_EQ(titleBytes, num(*title, "bytes"));
  EXPECT_GT(num(*title, "docs_with_field_bytes"), 0);
  EXPECT_EQ(0, num(*pairs, "docs_with_field_bytes"));
  EXPECT_EQ(0, num(*pairs, "norms_bytes"));
  EXPECT_EQ(num(*pairs, "bytes"), num(*pairs, "terms_bytes") + num(*pairs, "term_index_bytes")
      + num(*pairs, "postings_bytes") + num(*pairs, "positions_bytes"));
  EXPECT_EQ(2, num(*year, "docs"));
  EXPECT_GT(num(*year, "docs_with_field_bytes"), 0);

  // Field and unattributed bytes partition the segment files (no deletes or
  // overlays here).
  int64_t segmentBytes = 0;
  auto* segments = (*index)["segments"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, segments);
  for (auto& segment : *segments) segmentBytes += num(segment, "bytes");
  EXPECT_GT(num(*index, "unattributed_bytes"), 0);
  EXPECT_EQ(segmentBytes, attributed + num(*index, "unattributed_bytes"));

  // Segment records are gathered for overlays but only returned on request.
  auto plain = httpRequest(port(), http::verb::get, "/collections/main/_stats?field_bytes=true");
  ASSERT_EQ(200, plain.result_int()) << plain.body();
  glz::generic_i64 plainRoot;
  ASSERT_FALSE(glz::read_json(plainRoot, plain.body())) << plain.body();
  auto* plainIndex = indexOf(plainRoot);
  ASSERT_NE(nullptr, plainIndex);
  EXPECT_TRUE(plainIndex->contains("field_bytes"));
  EXPECT_FALSE(plainIndex->contains("segments"));
}

TEST_F(HttpApiTest, statsRoutingErrors) {
  auto missing =
      httpRequest(port(), http::verb::get, "/collections/http_missing_stats/_stats");
  EXPECT_EQ(404, missing.result_int()) << missing.body();

  auto wrongMethod = httpRequest(port(), http::verb::post, "/_stats");
  EXPECT_EQ(405, wrongMethod.result_int()) << wrongMethod.body();
  EXPECT_EQ("GET", wrongMethod[http::field::allow]);
}

TEST_F(HttpApiTest, unknownRouteIs404) {
  auto res = httpRequest(port(), http::verb::get, "/nope");
  EXPECT_EQ(404, res.result_int());
  EXPECT_NE(res.body().find(R"("error")"), std::string::npos);
}

TEST_F(HttpApiTest, malformedJsonIs400) {
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search", "{not json");
  EXPECT_EQ(400, res.result_int());
  EXPECT_NE(res.body().find(R"("error")"), std::string::npos);
}

// Elasticsearch-style top-level min_score in the shorthand body, as an
// integer or a float, beside ops.
TEST_F(HttpApiTest, searchMinScore) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"ms1","title_w":"cutoff","rank_i":1},)"
      R"({"id":"ms2","title_w":"cutoff","rank_i":2},)"
      R"({"id":"ms3","title_w":"cutoff","rank_i":3}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto search = [&](const std::string& query, const std::string& minScore) {
    auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
        R"({"query":)" + query + R"(,"min_score":)" + minScore
        + R"j(,"count_limit":-1,"fields":["id"],"ops":{"s":"sum(rank_i)"}})j");
    EXPECT_EQ(200, res.result_int()) << res.body();
    return res.body();
  };
  const std::string rescored =
      R"({"rescore":{"query":{"match":{"title_w":"cutoff"}},"expr":"rank_i"}})";
  auto two = search(rescored, "2");
  EXPECT_NE(two.find(R"("found":2)"), std::string::npos) << two;
  EXPECT_NE(two.find(R"("s":5)"), std::string::npos) << two;
  auto one = search(rescored, "2.5");
  EXPECT_NE(one.find(R"("found":1)"), std::string::npos) << one;
  const std::string match = R"({"match":{"title_w":"cutoff"}})";
  EXPECT_NE(search(match, "0").find(R"("found":3)"), std::string::npos);
  EXPECT_NE(search(match, "1000.0").find(R"("found":0)"), std::string::npos);
}

// Elasticsearch-style "_name" on query clauses: each hit lists the named
// clauses it matches, or maps them to their scores.
TEST_F(HttpApiTest, searchNamedQueries) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"nq1","title_w":"named red"},)"
      R"({"id":"nq2","title_w":"named blue"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto search = [&](const std::string& extra) {
    auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
        R"({"max_parallel":1,"query":{"boolean":{"required":[{"match":{"title_w":"named"},"_name":"base"}],)"
        R"("optional":[{"match":{"title_w":"red"},"_name":"r\u0065d","boost":2}]}},)"
        R"("sort":"id asc","fields":["id"],"matched_queries":)" + extra + "}");
    EXPECT_EQ(200, res.result_int()) << res.body();
    return res.body();
  };
  auto names = search("{}");
  EXPECT_NE(names.find(R"("id":"nq1","_matched_queries_":["base","red"])"), std::string::npos)
      << names;
  EXPECT_NE(names.find(R"("id":"nq2","_matched_queries_":["base"])"), std::string::npos) << names;
  auto scores = search(R"({"scores":true})");
  EXPECT_NE(scores.find(R"("_matched_queries_":{"base":)"), std::string::npos) << scores;
  EXPECT_NE(scores.find(R"(,"red":)"), std::string::npos) << scores;
}

// No "fields" in the request: every retrievable field of each hit comes back
// (engine fields such as _version_ only when named).
TEST_F(HttpApiTest, searchWithoutFieldsReturnsEveryRetrievableField) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"dp1","title_w":"default projection","rank_i":7}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "projection").execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  auto docs = hreq.getDocs();
  ASSERT_EQ(1u, docs.size()) << hreq.rawResponse();
  EXPECT_CONTAINS_DOC(docs, flatdoc("id", std::string("dp1"),
                                    "title_w", std::string("default projection"),
                                    "rank_i", (int64_t)7));
  EXPECT_EQ(std::string::npos, hreq.rawResponse().find("_version_")) << hreq.rawResponse();
}

TEST_F(HttpApiTest, updateIndexesAndQueryRoundTrip) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"u1","title_w":"hello world","title_s":"Hello"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();
  EXPECT_NE(update.body().find(R"("update_version")"), std::string::npos) << update.body();
  EXPECT_NE(update.body().find(R"("writer_epoch")"), std::string::npos) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "hello").fields({"id"}).execute();

  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"u1"}), idsOf(hreq.getDocs())) << hreq.rawResponse();
}

TEST_F(HttpApiTest, facetResponseUsesBucketRows) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"f1","http_facet_s":"x"},{"id":"f2","http_facet_s":"x"},{"id":"f3","http_facet_s":"y"},{"id":"f4"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  auto response = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"ops":{"cats":{"field_facet":{"field":"http_facet_s","limit":-1,"missing":true}}}})");
  ASSERT_EQ(200, response.result_int()) << response.body();
  expectResponse(withCommit(
      R"({"ops":{"cats":{"buckets":[{"val":"x","count":2},{"val":"y","count":1}],"missing":1}}})" "\n"),
      response.body());
}

TEST_F(HttpApiTest, facetBucketsCarryTopDocs) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"pb1","http_pb_s":"x","price_i":1},{"id":"pb2","http_pb_s":"x","price_i":2},)"
      R"({"id":"pb3","http_pb_s":"y","price_i":3}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  auto response = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"ops":{"cats":{"field_facet":{"field":"http_pb_s","limit":-1,)"
      R"("ops":{"hits":{"top_docs":{"limit":1,"count_limit":-1,"fields":["id"],)"
      R"("sort":[{"field":"price_i","dir":"desc"}]}}}}}}})");
  ASSERT_EQ(200, response.result_int()) << response.body();
  expectResponse(withCommit(
      R"({"ops":{"cats":{"buckets":[)"
      R"({"val":"x","count":2,"hits":{"found":2,"docs":[{"id":"pb2"}]}},)"
      R"({"val":"y","count":1,"hits":{"found":1,"docs":[{"id":"pb3"}]}}]}}})" "\n"),
      response.body());
}

TEST_F(HttpApiTest, shorthandCarriesRequestLevelKeys) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"sh1","http_sh_s":"x","title_w":"dune saga"},{"id":"sh2","http_sh_s":"y","title_w":"dune"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  // request-level keys (max_parallel, time_zone) mix with shorthand TopDocs keys
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":"title_w:dune","limit":0,"count_limit":-1,"max_parallel":-1,"time_zone":"UTC"})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_NE(res.body().find(R"("found":2)"), std::string::npos) << res.body();

  // "ops" beside shorthand keys = the op's sub-ops (facets over the query domain)
  auto facet = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":"title_w:dune","limit":0,"max_parallel":1,"ops":{"cats":{"field_facet":{"field":"http_sh_s","limit":-1}}}})");
  ASSERT_EQ(200, facet.result_int()) << facet.body();
  EXPECT_NE(facet.body().find(R"("buckets":[{"val":"x","count":1},{"val":"y","count":1}])"),
            std::string::npos) << facet.body();
}

TEST_F(HttpApiTest, maxParallelModesAllAnswer) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"mp1","http_mp_s":"x"},{"id":"mp2","http_mp_s":"x"},{"id":"mp3","http_mp_s":"y"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  // All four modes return the same answer.
  for (std::string mp : {"-2", "-1", "0", "1"}) {
    auto response = httpRequest(port(), http::verb::post, "/collections/main/_search",
        R"({"max_parallel":)" + mp +
        R"(,"ops":{"cats":{"field_facet":{"field":"http_mp_s","limit":-1}}}})");
    ASSERT_EQ(200, response.result_int()) << response.body();
    SCOPED_TRACE(mp);
    expectResponse(withCommit(
        R"({"ops":{"cats":{"buckets":[{"val":"x","count":2},{"val":"y","count":1}]}}})" "\n"),
        response.body());
  }
}

TEST_F(HttpApiTest, multiCollectionRoutingIsIsolated) {
  LuxirTest::clearCollection("http_route_a");
  LuxirTest::clearCollection("http_route_b");

  auto updateA = httpRequest(port(), http::verb::post, "/collections/http_route_a/_update",
      R"({"docs":[{"id":"route-a","title_w":"routeshared token"}],"commit":{}})");
  ASSERT_EQ(200, updateA.result_int()) << updateA.body();
  auto updateB = httpRequest(port(), http::verb::post, "/collections/http_route_b/_update",
      R"({"docs":[{"id":"route-b","title_w":"routeshared token"}],"commit":{}})");
  ASSERT_EQ(200, updateB.result_int()) << updateB.body();

  HttpReq reqA(port());
  reqA.collection("http_route_a").matchQuery("title_w", "routeshared").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, reqA.status()) << reqA.rawResponse();
  EXPECT_EQ(std::set<std::string>({"route-a"}), idsOf(reqA.getDocs())) << reqA.rawResponse();

  HttpReq reqB(port());
  reqB.collection("http_route_b").matchQuery("title_w", "routeshared").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, reqB.status()) << reqB.rawResponse();
  EXPECT_EQ(std::set<std::string>({"route-b"}), idsOf(reqB.getDocs())) << reqB.rawResponse();

  LuxirTest::clearCollection("http_route_a");
  LuxirTest::clearCollection("http_route_b");
}

TEST_F(HttpApiTest, autoCreateCollectionDefaultOn) {
  auto update = httpRequest(port(), http::verb::post, "/collections/http_auto_create_on/_update",
      R"({"docs":[{"id":"auto-on","title_w":"autocreateon token"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();
  std::shared_ptr<Collection> created;
  EXPECT_NO_THROW(created = LuxirTest::luxirNode->getCollection("http_auto_create_on"));
  ASSERT_NE(nullptr, created);

  HttpReq hreq(port());
  hreq.collection("http_auto_create_on").matchQuery("title_w", "autocreateon")
      .fields({"id"}).withStats().execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"auto-on"}), idsOf(hreq.getDocs())) << hreq.rawResponse();

  LuxirTest::clearCollection("http_auto_create_on");
}

TEST_F(HttpApiTest, autoCreateCollectionCanBeDisabled) {
  LuxirConfig config;
  config.ingest.auto_create_collection = false;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  auto update = httpRequest(localServer.getPort(), http::verb::post,
      "/collections/http_auto_create_off/_update",
      R"({"docs":[{"id":"auto-off","title_w":"autocreateoff token"}],"commit":{}})");
  localServer.shutdown();

  EXPECT_EQ(404, update.result_int()) << update.body();
  EXPECT_NE(update.body().find("collection 'http_auto_create_off' does not exist"),
            std::string::npos) << update.body();
  EXPECT_THROW(node.getCollection("http_auto_create_off"), CollectionResolutionError);
}

TEST_F(HttpApiTest, searchMissingCollectionErrorsWithoutCreating) {
  std::string autoOnName = "http_missing_search_auto_on";
  HttpReq autoOnReq(port());
  autoOnReq.collection(autoOnName).matchQuery("title_w", "missingtoken")
      .fields({"id"}).execute();
  EXPECT_EQ(404, autoOnReq.status()) << autoOnReq.rawResponse();
  EXPECT_NE(autoOnReq.rawResponse().find("collection '" + autoOnName + "' does not exist"),
            std::string::npos) << autoOnReq.rawResponse();
  EXPECT_THROW(LuxirTest::luxirNode->getCollection(autoOnName), CollectionResolutionError);

  LuxirConfig config;
  config.ingest.auto_create_collection = false;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  std::string autoOffName = "http_missing_search_auto_off";
  HttpReq autoOffReq(localServer.getPort());
  autoOffReq.collection(autoOffName).matchQuery("title_w", "missingtoken")
      .fields({"id"}).execute();
  localServer.shutdown();

  EXPECT_EQ(404, autoOffReq.status()) << autoOffReq.rawResponse();
  EXPECT_NE(autoOffReq.rawResponse().find("collection '" + autoOffName + "' does not exist"),
            std::string::npos) << autoOffReq.rawResponse();
  EXPECT_THROW(node.getCollection(autoOffName), CollectionResolutionError);
}

TEST_F(HttpApiTest, leadingUnderscoreCollectionNameIsRejected) {
  auto update = httpRequest(port(), http::verb::post, "/collections/_reserved/_update",
      R"({"docs":[{"id":"bad-reserved","title_w":"reserved token"}],"commit":{}})");
  EXPECT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(update.body().find("collection '_reserved' is reserved"), std::string::npos)
      << update.body();
  EXPECT_THROW(LuxirTest::luxirNode->getCollection("_reserved"), CollectionResolutionError);
}

TEST_F(HttpApiTest, unsafeCollectionNamesAreRejectedBeforeCreate) {
  auto stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  std::filesystem::path base = std::filesystem::temp_directory_path() / ("luxir_unsafe_names_" + stamp);
  std::filesystem::path absolute = std::filesystem::temp_directory_path() / ("luxir_abs_collection_" + stamp);
  std::filesystem::remove_all(base);
  std::filesystem::remove_all(absolute);

  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = base.string();
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  auto expectRejected = [&](std::string target, std::string_view message) {
    auto update = httpRequest(localServer.getPort(), http::verb::post, target,
        R"({"docs":[{"id":"bad-name","title_w":"badname token"}],"commit":{}})");
    EXPECT_EQ(400, update.result_int()) << target << " " << update.body();
    EXPECT_NE(update.body().find(message), std::string::npos) << target << " " << update.body();
  };

  expectRejected("/collections/_reserved/_update", "reserved");
  expectRejected("/collections/MyCollection/_update", "must start with a lowercase letter");
  expectRejected("/collections/my-collection/_update", "may only contain lowercase letters");
  expectRejected("/collections/9lives/_update", "must start with a lowercase letter");
  expectRejected("/collections/unsafe/slash/_update", "may only contain lowercase letters");
  expectRejected("/collections/../_update", "must start with a lowercase letter");
  expectRejected("/collections/" + absolute.string() + "/_update", "must start with a lowercase letter");
  expectRejected("/collections//_update", "empty");

  localServer.shutdown();

  EXPECT_TRUE(test::catalogIncarnations(base, "unsafe").empty());
  EXPECT_FALSE(std::filesystem::exists(absolute));
  std::filesystem::remove_all(base);
}

TEST_F(HttpApiTest, corruptCollectionTombstonedAtStartup) {
  auto stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  std::filesystem::path base = std::filesystem::temp_directory_path() / ("luxir_corrupt_col_" + stamp);
  std::filesystem::remove_all(base);

  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = base.string();

  {
    LuxirNode node(config);
    HttpServer localServer(node, 2, 0);
    localServer.start();
    auto good = httpRequest(localServer.getPort(), http::verb::post, "/collections/good/_update",
        R"({"docs":[{"id":"g1","title_w":"good token"}],"commit":{}})");
    ASSERT_EQ(200, good.result_int()) << good.body();
    auto bad = httpRequest(localServer.getPort(), http::verb::post, "/collections/bad/_update",
        R"({"docs":[{"id":"b1","title_w":"bad token"}],"commit":{}})");
    ASSERT_EQ(200, bad.result_int()) << bad.body();
    localServer.shutdown();
  }

  auto incarnation = test::selectedIncarnation(base, "bad");
  for (const auto& file : std::filesystem::directory_iterator(base / "t" / "t0" / "i" / incarnation)) {
    if (!Manifest::generationOf(file.path().filename().string())) continue;
    std::ofstream out(file.path(), std::ios::binary | std::ios::trunc);
    out << "\xff\xff\xff\xff\xff\xff\xff\xff";
  }

  // Node startup must survive the corrupt collection and serve the good one.
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  auto query = httpRequest(localServer.getPort(), http::verb::post, "/collections/good/_search",
      R"({"query":{"match":{"title_w":"good"}},"fields":["id"]})");
  EXPECT_EQ(200, query.result_int()) << query.body();
  EXPECT_NE(query.body().find(R"("g1")"), std::string::npos) << query.body();

  auto badQuery = httpRequest(localServer.getPort(), http::verb::post, "/collections/bad/_search",
      R"({"query":{"match":{"title_w":"bad"}},"fields":["id"]})");
  EXPECT_NE(badQuery.body().find("failed to load"), std::string::npos) << badQuery.body();

  // Updates resolve to the tombstone too: no silent re-create over the corrupt data.
  auto badUpdate = httpRequest(localServer.getPort(), http::verb::post, "/collections/bad/_update",
      R"({"docs":[{"id":"b2","title_w":"more"}],"commit":{}})");
  EXPECT_NE(badUpdate.body().find("failed to load"), std::string::npos) << badUpdate.body();
  EXPECT_THROW(node.getCollection("bad"), CollectionResolutionError);

  localServer.shutdown();
  std::filesystem::remove_all(base);
}

TEST_F(HttpApiTest, simpleQueryOverJson) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"s1","title_w":"blade runner"},{"id":"s2","title_w":"running man"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  // the simple_query arm parses mechanically from the dialect (no sugar needed)
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"simple_query":{"q":"blade | man","fields":["title_w"]}},"fields":["id"]})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_NE(res.body().find(R"("s1")"), std::string::npos) << res.body();
  EXPECT_NE(res.body().find(R"("s2")"), std::string::npos) << res.body();

  // declared degradations are visible on the wire (clamp-and-declare)
  auto warned = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"simple_query":{"q":"blade~9","fields":["title_w"]}},"fields":["id"]})");
  ASSERT_EQ(200, warned.result_int()) << warned.body();
  EXPECT_NE(warned.body().find(R"("warnings")"), std::string::npos) << warned.body();
  EXPECT_NE(warned.body().find(R"("fuzzy_clamped")"), std::string::npos) << warned.body();

  // never-fails: garbage user input is still a 200 with results, not an error
  auto garbage = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"simple_query":{"q":"re: \"unbalanced ((man","fields":["title_w"]}},"fields":["id"]})");
  ASSERT_EQ(200, garbage.result_int()) << garbage.body();
  EXPECT_NE(garbage.body().find(R"("s2")"), std::string::npos) << garbage.body();
}

TEST_F(HttpApiTest, geoDistanceQueryOverJson) {
  SchemaBuilder b;
  auto& field = b.field("geo");
  field.type = api::FieldDef::FieldClass::GEO_POINT;
  field.index = api::FieldDef::IndexMode::RANGE;
  b.set(helper.collection());

  auto update = httpRequest(port(), http::verb::post,
      "/collections/main/_update",
      R"({"docs":[{"id":"ny","geo":[-74.0060,40.7128]},{"id":"la","geo":[-118.2437,34.0522]}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  auto result = httpRequest(port(), http::verb::post,
      "/collections/main/_search",
      R"({"query":{"geo_distance":{"field":"geo","lat":40.7128,"lon":-74.0060,"radius_meters":1000}},"fields":["id"]})");
  ASSERT_EQ(200, result.result_int()) << result.body();
  EXPECT_NE(result.body().find(R"("ny")"), std::string::npos) << result.body();
  EXPECT_EQ(result.body().find(R"("la")"), std::string::npos) << result.body();
}

TEST_F(HttpApiTest, numericCoerceOverJson) {
  auto schema = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"fields": {"strict": {"type":"int", "coerce":false}}})");
  ASSERT_EQ(200, schema.result_int()) << schema.body();
  auto authored = httpRequest(port(), http::verb::get, "/collections/main/_schema");
  EXPECT_NE(authored.body().find(R"("coerce": false)"), std::string::npos) << authored.body();
  auto resolved = httpRequest(port(), http::verb::get, "/collections/main/_schema?view=resolved");
  EXPECT_NE(resolved.body().find(R"("coerce": false)"), std::string::npos) << resolved.body();
  auto relaxed = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"fields": {"strict": {"type":"int", "coerce":true}}})");
  ASSERT_EQ(200, relaxed.result_int()) << relaxed.body();
  resolved = httpRequest(port(), http::verb::get, "/collections/main/_schema?view=resolved");
  EXPECT_EQ(resolved.body().find(R"("coerce": false)"), std::string::npos) << resolved.body();
  EXPECT_NE(resolved.body().find(R"("coerce": true)"), std::string::npos) << resolved.body();
}

TEST_F(HttpApiTest, geoPointFormatsAndOptionsOverJson) {
  auto schema = httpRequest(port(), http::verb::post, "/collections/main/_schema", R"({
    "fields": {
      "geo": {"type":"geo_point", "index":"range", "multi":true,
              "ignore_malformed":true, "ignore_z_value":true}
    }
  })");
  ASSERT_EQ(200, schema.result_int()) << schema.body();
  auto authored = httpRequest(port(), http::verb::get, "/collections/main/_schema");
  ASSERT_EQ(200, authored.result_int()) << authored.body();
  EXPECT_NE(authored.body().find(R"("ignore_malformed": true)"), std::string::npos) << authored.body();
  EXPECT_NE(authored.body().find(R"("ignore_z_value": true)"), std::string::npos) << authored.body();
  auto resolved = httpRequest(port(), http::verb::get, "/collections/main/_schema?view=resolved");
  ASSERT_EQ(200, resolved.result_int()) << resolved.body();
  EXPECT_NE(resolved.body().find(R"("ignore_malformed": true)"), std::string::npos) << resolved.body();

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"obj","geo":{"lat":40.7128,"lon":-74.0060}},)"
      R"j({"id":"str","geo":["40.7128,-74.0060","POINT (-0.1278 51.5074 12)"]},)j"
      R"({"id":"hash","geo":"dr5regw3p"},)"
      R"({"id":"bad","geo":"not a point","home_p":"51.5074,-0.1278"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();
  EXPECT_EQ(update.body().find(R"("errors")"), std::string::npos) << update.body();

  auto near = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"geo_distance":{"field":"geo","lat":40.7128,"lon":-74.0060,"radius_meters":1000}},)"
      R"("fields":["id"],"count_limit":-1})");
  ASSERT_EQ(200, near.result_int()) << near.body();
  for (const char* id : {R"("obj")", R"("str")", R"("hash")"}) {
    EXPECT_NE(near.body().find(id), std::string::npos) << id << near.body();
  }
  EXPECT_EQ(near.body().find(R"("bad")"), std::string::npos) << near.body();

  auto london = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"geo_distance":{"field":"home_p","lat":51.5074,"lon":-0.1278,"radius_meters":10}},)"
      R"("fields":["id"]})");
  ASSERT_EQ(200, london.result_int()) << london.body();
  EXPECT_NE(london.body().find(R"("bad")"), std::string::npos) << london.body();
}

TEST_F(HttpApiTest, vectorDocumentsRoundTripOverJson) {
  auto schema = httpRequest(port(), http::verb::post, "/collections/main/_schema", R"({
    "fields": {
      "embedding": {"type":"vector", "dims":3, "metric":"l2"},
      "neighbors_vs": {"type":"vector", "dims":2, "metric":"l2", "multi":true}
    }
  })");
  ASSERT_EQ(200, schema.result_int()) << schema.body();

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"vec-http","embedding":[1.25,2.5,3.75],)"
      R"("neighbors_vs":[[0.25,0.75],[0.5,0.5]]}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  auto search = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"knn":{"field":"embedding","query":[1.25,2.5,3.75],)"
      R"("k":1,"exact":true}},"fields":["id","embedding","neighbors_vs"]})");
  ASSERT_EQ(200, search.result_int()) << search.body();
  EXPECT_NE(search.body().find(R"("embedding":[1.25,2.5,3.75])"),
            std::string::npos) << search.body();
  EXPECT_NE(search.body().find(R"("neighbors_vs":[[0.25,0.75],[0.5,0.5]])"),
            std::string::npos) << search.body();

  auto partial = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"vec-good","embedding":[1,2,3]},)"
      R"({"id":"vec-bad","embedding":[1,2]}]})");
  ASSERT_EQ(200, partial.result_int()) << partial.body();
  EXPECT_NE(partial.body().find(R"("status":"partial")"), std::string::npos)
      << partial.body();
  EXPECT_NE(partial.body().find(R"("errors":[)"), std::string::npos) << partial.body();
  EXPECT_NE(partial.body().find("embedding"), std::string::npos) << partial.body();
}

// An sq8 field scores against its quantized column and returns the stored
// values decoded; the schema echoes the setting.  These vectors quantize
// exactly: a range of 255 is a scale of 1, and a constant vector is its offset.
TEST_F(HttpApiTest, encodedVectorFieldOverJson) {
  auto schema = httpRequest(port(), http::verb::post, "/collections/main/_schema", R"({
    "fields": {"embedding": {"type":"vector", "metric":"l2", "encoding":"sq8"}}
  })");
  ASSERT_EQ(200, schema.result_int()) << schema.body();
  auto get = httpRequest(port(), http::verb::get, "/collections/main/_schema", "");
  EXPECT_NE(get.body().find(R"("encoding": "sq8")"), std::string::npos) << get.body();

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"a","embedding":[1,256,52]},{"id":"b","embedding":[300,300,300]}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  auto search = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"knn":{"field":"embedding","query":[0,255,50],"k":1,"exact":true}},)"
      R"("fields":["id","embedding"]})");
  ASSERT_EQ(200, search.result_int()) << search.body();
  EXPECT_NE(search.body().find(R"("id":"a")"), std::string::npos) << search.body();
  EXPECT_NE(search.body().find(R"("embedding":[1,256,52])"), std::string::npos)
      << search.body();

  auto bad = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"fields":{"title_s2":{"type":"string","encoding":"f16"}}})");
  EXPECT_EQ(400, bad.result_int()) << bad.body();
}

TEST_F(HttpApiTest, updateDeleteIds) {
  auto index = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"u1","title_w":"delete token"},{"id":"u2","title_w":"delete token"}],"commit":{}})");
  ASSERT_EQ(200, index.result_int()) << index.body();

  auto del = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"delete_ids":["u1"],"commit":{}})");
  ASSERT_EQ(200, del.result_int()) << del.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "token").fields({"id"}).execute();

  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"u2"}), idsOf(hreq.getDocs())) << hreq.rawResponse();
}

TEST_F(HttpApiTest, malformedUpdateJsonIs400) {
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_update", "{not json");
  EXPECT_EQ(400, res.result_int());
  EXPECT_NE(res.body().find(R"("error")"), std::string::npos) << res.body();
}

TEST_F(HttpApiTest, responsesReportTook) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"t1"},{"id":"t2"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();
  EXPECT_NE(update.body().find(R"("took_us":)"), std::string::npos) << update.body();

  // An operation named took_us survives both transport and comparison helpers.
  auto named = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"ops":{"took_us":{"top_docs":{"query":"id:t1","fields":["id"]}}}})");
  ASSERT_EQ(200, named.result_int()) << named.body();
  expectResponse(withCommit(R"({"ops":{"took_us":{"docs":[{"id":"t1"}]}}})"), named.body());

  auto stream = httpRequest(port(), http::verb::post, "/collections/main/_update?commit=true",
      "{\"id\":\"t3\"}\n{\"_end_\":{}}\n{\"id\":\"t4\"}\n{\"_end_\":{}}\n", "application/x-ndjson");
  ASSERT_EQ(200, stream.result_int()) << stream.body();
  auto acks = splitLines(stream.body());
  ASSERT_EQ(3u, acks.size()) << stream.body();
  for (const auto& ack : acks) {
    glz::generic_i64 root;
    ASSERT_FALSE(glz::read_json(root, ack)) << ack;
    EXPECT_FALSE(root.contains("took_us")) << ack;
  }

  // Only the final line of a batched search carries took_us.
  auto search = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"all":true},"limit":-1,"batch_size":1,"fields":["id"]})");
  ASSERT_EQ(200, search.result_int()) << search.body();
  auto lines = splitLines(search.body());
  ASSERT_GT(lines.size(), 1u) << search.body();
  for (size_t i = 0; i < lines.size(); i++) {
    EXPECT_EQ(i + 1 == lines.size(), lines[i].find(R"("took_us":)") != std::string::npos) << lines[i];
  }
}

TEST_F(HttpApiTest, searchErrorsReportTook) {
  helper.index(flatdoc("id", "floor"), UpdateMessage::COMMIT);
  auto future = helper.getIndexWriter()->snapshots.snapshot()->id;
  future.index_gen++;
  for (const char* format : {"", "&format=docs"}) for (bool pretty : {false, true}) {
    auto target = "/collections/main/_search?min_commit=" + future.token() +
        "&min_commit_timeout_ms=10" + format + (pretty ? "&pretty" : "");
    auto response = httpRequest(port(), http::verb::post, target,
        R"({"request_id":"timed-error","query":"*:*"})");
    ASSERT_EQ(503, response.result_int()) << response.body();
    EXPECT_EQ("application/json", response[http::field::content_type]);
    expectJsonObject(response.body(), pretty && std::string_view(format).empty());
    glz::generic_i64 root;
    ASSERT_FALSE(glz::read_json(root, response.body())) << response.body();
    EXPECT_EQ("timed-error", root["request_id"].get_string());
    EXPECT_EQ("stale_replica", root["error"]["code"].get_string());
    ASSERT_TRUE(root.contains("took_us")) << response.body();
    EXPECT_GE(root["took_us"].get<int64_t>(), 10000);
  }
}

TEST_F(HttpApiTest, updateResponseUsesSnakeCase) {
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"request_id":"req-1","docs":[{"id":"shape1","title_w":"shape"}],"commit":{}})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_NE(res.body().find(R"("update_version")"), std::string::npos) << res.body();
  EXPECT_NE(res.body().find(R"("request_id":"req-1")"), std::string::npos) << res.body();
}

TEST_F(HttpApiTest, bufferedMaxSegmentsCommitDurablyPublishesMergedLayout) {
  helper.getIndexWriter()->setMergeFactor(100);
  for (int i = 0; i < 3; i++) {
    helper.index(flatdoc("id", "http-buffered-merge-" + std::to_string(i)), UpdateMessage::COMMIT);
  }
  ASSERT_EQ(3u, helper.durableSegmentCount());

  auto response = httpRequest(port(), http::verb::post, "/collections/main/_update",
                              R"({"commit":{"max_segments":1}})");
  ASSERT_EQ(200, response.result_int()) << response.body();
  EXPECT_EQ(1u, helper.durableSegmentCount());
}

TEST_F(HttpApiTest, ndjsonEndMaxSegmentsCommitDurablyPublishesMergedLayout) {
  helper.getIndexWriter()->setMergeFactor(100);
  for (int i = 0; i < 3; i++) {
    helper.index(flatdoc("id", "http-ndjson-merge-" + std::to_string(i)), UpdateMessage::COMMIT);
  }
  ASSERT_EQ(3u, helper.durableSegmentCount());

  auto response = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"_end_":{"commit":{"max_segments":1}}})" "\n", "application/x-ndjson");
  ASSERT_EQ(200, response.result_int()) << response.body();
  EXPECT_EQ(1u, helper.durableSegmentCount());
}

TEST_F(HttpApiTest, ndjsonStreamIndexesAndQueries) {
  std::string body =
      R"({"id":"n1","title_w":"streamtoken alpha","title_s":"Alpha"})" "\n"
      R"({"id":"n2","title_w":"streamtoken beta","title_s":"Beta"})" "\n"
      R"({"id":"n3","title_w":"streamtoken gamma","title_s":"Gamma"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  EXPECT_NE(update.body().find(R"("update_version")"), std::string::npos) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "streamtoken").fields({"id"})
      .limit(10).withStats().execute();

  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ((int64_t)3, hreq.found());
  EXPECT_EQ(std::set<std::string>({"n1", "n2", "n3"}), idsOf(hreq.getDocs()))
      << hreq.rawResponse();
}

TEST_F(HttpApiTest, bufferedUpdateAppliesFieldMap) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"fm1","headline":"fieldmaptoken alpha"}],)"
      R"("field_map":{"headline":"title_w"},"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "fieldmaptoken").fields({"id"}).limit(10).execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"fm1"}), idsOf(hreq.getDocs())) << hreq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonUpdateControlAppliesFieldMap) {
  // The group's field_map picks two keys out of a foreign doc shape and drops the rest.
  std::string body =
      R"({"_update_":{"field_map":{"doc_id":"id","headline":"title_w"},"drop_unmapped":true}})" "\n"
      R"({"doc_id":"fs1","headline":"streamfmtoken alpha","noise":"boom"})" "\n"
      R"({"doc_id":"fs2","headline":"streamfmtoken beta","noise":"boom"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "streamfmtoken").fields({"id"}).limit(10).execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"fs1", "fs2"}), idsOf(hreq.getDocs())) << hreq.rawResponse();
}

// The marquee shape: an existing NDJSON dump indexes as-is, mapping on the URL.
TEST_F(HttpApiTest, ndjsonUrlFieldMapIndexesForeignFile) {
  std::string body =
      R"({"bookId":"uf1","headline":"urlfmtoken alpha","junk":"boom"})" "\n"
      R"({"bookId":"uf2","headline":"urlfmtoken beta","junk":"boom"})" "\n";

  auto update = httpRequest(port(), http::verb::post,
      "/collections/main/_update?field_map=bookId:id,headline:title_w&drop_unmapped=true&commit=true",
      std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "urlfmtoken").fields({"id"}).limit(10).execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"uf1", "uf2"}), idsOf(hreq.getDocs())) << hreq.rawResponse();
}

// A group that sets its own field_map owns the pair for its docs; a later implicit
// group falls back to the URL default.
TEST_F(HttpApiTest, urlFieldMapYieldsToGroupMap) {
  std::string body =
      R"({"_update_":{"field_map":{"alt_id":"id","alt_head":"title_w"},"drop_unmapped":true}})" "\n"
      R"({"alt_id":"gm1","alt_head":"groupfmtoken alpha","bookId":"ignored"})" "\n"
      R"({"_end_":{}})" "\n"
      R"({"bookId":"gm2","headline":"groupfmtoken beta","junk":"boom"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post,
      "/collections/main/_update?field_map=bookId:id,headline:title_w&drop_unmapped=true",
      std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "groupfmtoken").fields({"id"}).limit(10).execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"gm1", "gm2"}), idsOf(hreq.getDocs())) << hreq.rawResponse();
}

TEST_F(HttpApiTest, bufferedUpdateUrlFieldMap) {
  auto update = httpRequest(port(), http::verb::post,
      "/collections/main/_update?field_map=headline:title_w",
      R"({"docs":[{"id":"bu1","headline":"buffurltoken alpha"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "buffurltoken").fields({"id"}).limit(10).execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"bu1"}), idsOf(hreq.getDocs())) << hreq.rawResponse();
}

TEST_F(HttpApiTest, urlFieldMapRejectsMalformedEntry) {
  auto update = httpRequest(port(), http::verb::post,
      "/collections/main/_update?field_map=noseparator",
      R"({"id":"x1","title_w":"whatever"})" "\n", "application/x-ndjson");
  EXPECT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(update.body().find("field_map entry 'noseparator'"), std::string::npos)
      << update.body();
}

TEST_F(HttpApiTest, derivedInputKeysAndMapTargets) {
  SchemaBuilder b;
  auto& author = b.field("author");
  author.type = api::FieldDef::FieldClass::TEXT;
  b.variant(author, "s").type = api::FieldDef::FieldClass::STRING;
  b.set(helper.collection());

  auto bad = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"author__s":"bad"}]})");
  EXPECT_NE(std::string::npos, bad.body().find("derived selectors are not input fields"));
  auto buffered = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"buffered","external__author":"Mapped"}],"field_map":{"external__author":"author"},"commit":{}})");
  ASSERT_EQ(200, buffered.result_int()) << buffered.body();
  auto streamed = httpRequest(port(), http::verb::post,
      "/collections/main/_update?field_map=external__author:author&commit=true",
      R"({"id":"streamed","external__author":"Mapped"})" "\n"
      R"({"id":"bad","author__s":"bad"})" "\n", "application/x-ndjson");
  EXPECT_NE(std::string::npos, streamed.body().find("derived selectors are not input fields"));
  for (auto contentType : {"application/json", "application/x-ndjson"}) {
    auto target = httpRequest(port(), http::verb::post,
        "/collections/main/_update?field_map=external:author__s", "{}", contentType);
    EXPECT_EQ(400, target.result_int()) << target.body();
    EXPECT_NE(std::string::npos, target.body().find("field_map target"));
  }
  HttpReq req(port());
  req.collection("main").matchQuery("author__s", "Mapped").fields({"id"}).execute();
  EXPECT_EQ(std::set<std::string>({"buffered", "streamed"}), idsOf(req.getDocs()));
}

TEST_F(HttpApiTest, ndjsonEndRejectsFieldMap) {
  std::string body =
      R"({"_end_":{"field_map":{"a":"b"}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  EXPECT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(update.body().find("_end_ control cannot carry submit-time field 'field_map'"),
            std::string::npos) << update.body();
}

// "found" is opt-in: nonzero count_limit requests a count. A default query
// carries no count, and absence must be omitted rather than rendered as found:0.
TEST_F(HttpApiTest, foundIsOptInWithCountLimit) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("f1"), "title_w", std::string("foundtoken alpha")),
    flatdoc("id", std::string("f2"), "title_w", std::string("foundtoken beta")),
  }, UpdateMessage::COMMIT);

  // Default request (no count_limit): "found" omitted, docs still returned.
  HttpReq noCount(port());
  noCount.collection("main").matchQuery("title_w", "foundtoken").fields({"id"}).limit(10).execute();
  ASSERT_EQ(200, noCount.status()) << noCount.rawResponse();
  EXPECT_EQ(noCount.rawResponse().find(R"("found")"), std::string::npos) << noCount.rawResponse();
  EXPECT_EQ((std::size_t)2, noCount.getDocs().size()) << noCount.rawResponse();

  // With count_limit: "found" present and accurate.
  HttpReq withCount(port());
  withCount.collection("main").matchQuery("title_w", "foundtoken").fields({"id"}).limit(10).withStats().execute();
  ASSERT_EQ(200, withCount.status()) << withCount.rawResponse();
  EXPECT_NE(withCount.rawResponse().find(R"("found")"), std::string::npos) << withCount.rawResponse();
  EXPECT_EQ((int64_t)2, withCount.found()) << withCount.rawResponse();
}

TEST_F(HttpApiTest, countLimit) {
  std::vector<Doc> docs;
  for (int i = 0; i < 30; i++) {
    docs.push_back(flatdoc("id", "t" + std::to_string(i), "title_w",
                           i % 2 ? "counttoken other" : "counttoken keep"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto search = [&](std::string_view limit) {
    auto res = httpRequest(port(), http::verb::get,
        "/collections/main/_search?query=*%3A*&fields=id&count_limit=" + std::string(limit));
    EXPECT_EQ(200, res.result_int()) << res.body();
    return res.body();
  };
  for (auto limit : {"-1", "-2", "5", "100"}) {
    auto exact = search(limit);
    EXPECT_NE(std::string::npos, exact.find(R"("found":30,"docs")")) << exact;
    EXPECT_EQ(std::string::npos, exact.find("found_gte")) << exact;
  }
  auto none = search("0");
  EXPECT_EQ(std::string::npos, none.find(R"("found")")) << none;
  auto bounded = httpRequest(port(), http::verb::post,
      "/collections/main/_search?count_limit=5",
      R"({"query":"*:*","fields":["id"],"filter":["title_w:counttoken AND title_w:keep"]})");
  ASSERT_EQ(200, bounded.result_int()) << bounded.body();
  EXPECT_NE(std::string::npos, bounded.body().find(R"("found":5,"found_gte":true)")) << bounded.body();
  auto invalid = httpRequest(port(), http::verb::get, "/collections/main/_search?count_limit=-3");
  EXPECT_EQ(400, invalid.result_int()) << invalid.body();
}

TEST_F(HttpApiTest, ndjsonStreamFlushesMultipleBatches) {
  static constexpr int kDocCount = 180;
  std::string payload(20 * 1024, 'x');
  std::string body;
  body.reserve((payload.size() + 80) * (std::size_t)kDocCount);
  for (int i = 0; i < kDocCount; i++) {
    body += R"({"id":"nb)";
    body += std::to_string(i);
    body += R"(","title_w":"ndbatch","blob_sc":")";
    body += payload;
    body += R"("})";
    body += '\n';
  }
  body += R"({"_end_":{"commit":{}}})";
  body += '\n';

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "ndbatch").fields({"id"})
      .limit(kDocCount).withStats().execute();

  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ((int64_t)kDocCount, hreq.found());
  EXPECT_EQ((std::size_t)kDocCount, hreq.ids().size()) << hreq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonRecordBatchesSkipIntraRequestSplitting) {
  LuxirConfig config;
  config.server.workers = 4;
  config.ingest.stream_batch_docs = 4;
  config.index.parallel_update_chunk_docs = 1;
  config.index.parallel_update_max_chunks = 2;
  LuxirNode node(config);
  auto writer = node.getCollection("main")->getShard()->getIndexWriter();
  writer->setMergeFactor(100);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  // Each commit flushes one segment per inverter used by this request.
  auto check = [&](std::string body, size_t segments, int liveDocs) {
    auto update = httpRequest(localServer.getPort(), http::verb::post, "/collections/main/_update",
                              std::move(body), "application/x-ndjson");
    ASSERT_EQ(200, update.result_int()) << update.body();
    auto reader = writer->snapshots.readers.getReader();
    EXPECT_EQ(segments, reader->segments().size());
    EXPECT_EQ(liveDocs, reader->liveDocs());
  };

  check(R"({"id":"a"})" "\n" R"({"id":"b"})" "\n"
        R"({"id":"c"})" "\n" R"({"id":"d"})" "\n"
        R"({"_end_":{"commit":{}}})" "\n", 1, 4);
  check(R"({"id":"e"})" "\n" R"({"id":"f"})" "\n"
        R"({"_end_":{"commit":{}}})" "\n", 2, 6);
  check(R"({"_update_":{"docs":[{"id":"g"},{"id":"h"}],"commit":{}}})" "\n", 4, 8);
}

// A single group spanning multiple internal batches retains exactly kMaxRetainedIds
// (100) ids: once the interval fills, later slices set return_ids=false, but the cap
// and every doc's indexing must be unaffected.
TEST_F(HttpApiTest, streamGroupCapsRetainedIdsAcrossBatches) {
  static constexpr int kDocCount = 150;
  std::string payload(20 * 1024, 'y');  // ~20 KiB each -> several 1 MiB batches
  std::string body;
  body.reserve((payload.size() + 80) * (std::size_t)kDocCount);
  body += R"({"_update_":{"return_ids":true}})";
  body += '\n';
  for (int i = 0; i < kDocCount; i++) {
    body += R"({"id":"cap)";
    body += std::to_string(i);
    body += R"(","title_w":"captoken","blob_sc":")";
    body += payload;
    body += R"("})";
    body += '\n';
  }
  body += R"({"_end_":{"commit":{}}})";
  body += '\n';

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();

  // One explicit group -> one response line; ids capped at 100 even though 150 indexed.
  std::size_t retained = 0;
  for (const auto& line : splitLines(update.body())) retained += idsInUpdateLine(line).size();
  EXPECT_EQ((std::size_t)100, retained) << update.body().substr(0, 200);

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "captoken").fields({"id"})
      .limit(kDocCount).withStats().execute();
  ASSERT_EQ(200, hreq.status());
  EXPECT_EQ((int64_t)kDocCount, hreq.found()) << hreq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonPipelinedMatchesSerialIncludingOverwrites) {
  struct RunResult {
    int64_t plainCount = 0;
    std::map<std::string, std::string> overwriteDocs;
    std::string plainResponse;
    std::string overwriteResponse;
  };

  auto run = [&](int64_t maxInFlight, RunResult& result) {
    LuxirConfig config;
    config.ingest.stream_batch_docs = 3;
    config.ingest.max_inflight_batches = maxInFlight;
    LuxirNode node(config);
    HttpServer localServer(node, 2, 0);
    localServer.start();

    std::string plainBody;
    for (int i = 0; i < 128; i++) {
      plainBody += R"({"id":"plain-)" + std::to_string(i) +
          R"(","title_w":"plainpipeline"})" "\n";
    }
    plainBody += R"({"_end_":{"commit":{}}})" "\n";
    auto plainUpdate = httpRequest(localServer.getPort(), http::verb::post,
        "/collections/plain/_update", std::move(plainBody), "application/x-ndjson");
    ASSERT_EQ(200, plainUpdate.result_int()) << plainUpdate.body();
    result.plainResponse = plainUpdate.body();

    HttpReq plainQuery(localServer.getPort());
    plainQuery.collection("plain").matchQuery("title_w", "plainpipeline")
        .fields({"id"}).limit(128).withStats().execute();
    ASSERT_EQ(200, plainQuery.status()) << plainQuery.rawResponse();
    result.plainCount = plainQuery.found();

    static constexpr int kIds = 12;
    static constexpr int kRounds = 20;
    std::string overwriteBody = R"({"_update_":{}})" "\n";
    for (int round = 0; round < kRounds; round++) {
      for (int id = 0; id < kIds; id++) {
        overwriteBody += R"({"id":"overwrite-)" + std::to_string(id) +
            R"(","title_w":"overwriteparity","title_s":"round-)" +
            std::to_string(round) + R"("})" "\n";
      }
    }
    overwriteBody += R"({"_end_":{"commit":{}}})" "\n";
    auto overwriteUpdate = httpRequest(localServer.getPort(), http::verb::post,
        "/collections/overwrite/_update", std::move(overwriteBody), "application/x-ndjson");
    ASSERT_EQ(200, overwriteUpdate.result_int()) << overwriteUpdate.body();
    result.overwriteResponse = overwriteUpdate.body();

    HttpReq overwriteQuery(localServer.getPort());
    overwriteQuery.collection("overwrite").matchQuery("title_w", "overwriteparity")
        .fields({"id", "title_s"}).limit(kIds).withStats().execute();
    ASSERT_EQ(200, overwriteQuery.status()) << overwriteQuery.rawResponse();
    ASSERT_EQ((int64_t)kIds, overwriteQuery.found()) << overwriteQuery.rawResponse();
    for (const auto& doc : overwriteQuery.getDocs()) {
      const auto* id = find(doc, "id");
      const auto* value = find(doc, "title_s");
      ASSERT_NE(nullptr, id);
      ASSERT_NE(nullptr, value);
      result.overwriteDocs.emplace(std::get<std::string>(*id), std::get<std::string>(*value));
    }

    localServer.shutdown();
  };

  RunResult serial;
  RunResult pipelined;
  run(1, serial);
  run(8, pipelined);

  EXPECT_EQ((int64_t)128, serial.plainCount);
  EXPECT_EQ(serial.plainCount, pipelined.plainCount);
  expectResponsesMatchApartFromIncarnation(serial.plainResponse, pipelined.plainResponse);
  expectResponsesMatchApartFromIncarnation(serial.overwriteResponse, pipelined.overwriteResponse);
  EXPECT_EQ(serial.overwriteDocs, pipelined.overwriteDocs);
  ASSERT_EQ((std::size_t)12, pipelined.overwriteDocs.size());
  for (int id = 0; id < 12; id++) {
    EXPECT_EQ("round-19", pipelined.overwriteDocs.at("overwrite-" + std::to_string(id)));
  }
}

TEST_F(HttpApiTest, ndjsonPipelinedInputFailureDrainsSubmittedPrefix) {
  LuxirConfig config;
  config.ingest.stream_batch_docs = 1;
  config.ingest.max_inflight_batches = 8;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  static constexpr int kDocCount = 8;
  std::string body;
  for (int i = 0; i < kDocCount; i++) {
    body += R"({"id":"deferred-fail-)" + std::to_string(i) +
        R"(","title_w":"deferredfailure"})" "\n";
  }
  body += "{not json\n";

  auto update = httpRequest(localServer.getPort(), http::verb::post,
      "/collections/deferred_failure/_update", std::move(body), "application/x-ndjson");
  ASSERT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(std::string::npos,
            update.body().find("docs_indexed_so_far=" + std::to_string(kDocCount)))
      << update.body();

  // The response is itself the drain fence.  Commit the already-finished
  // updates, then verify every valid record preceding the malformed one.
  auto commit = httpRequest(localServer.getPort(), http::verb::post,
      "/collections/deferred_failure/_update", R"({"commit":{}})");
  ASSERT_EQ(200, commit.result_int()) << commit.body();

  HttpReq query(localServer.getPort());
  query.collection("deferred_failure").matchQuery("title_w", "deferredfailure")
      .fields({"id"}).limit(kDocCount).withStats().execute();
  ASSERT_EQ(200, query.status()) << query.rawResponse();
  EXPECT_EQ((int64_t)kDocCount, query.found()) << query.rawResponse();

  localServer.shutdown();
}

TEST_F(HttpApiTest, ndjsonMalformedBatchReportsLaterBatchesThatFinishedFirst) {
  LuxirConfig config;
  config.server.workers = 4;
  config.ingest.stream_batch_docs = 1;
  config.ingest.max_inflight_batches = 2;
  LuxirNode node(config);
  CollectionHelper docs(node);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  // Keep the body open. EOF would install a barrier that already drains all results.
  net::io_context ioc;
  beast::tcp_stream stream(ioc);
  stream.connect(tcp::endpoint(net::ip::make_address("127.0.0.1"), (unsigned short)localServer.getPort()));
  std::string header =
      "POST /collections/main/_update HTTP/1.1\r\n"
      "Host: 127.0.0.1\r\n"
      "Content-Type: application/x-ndjson\r\n"
      "Transfer-Encoding: chunked\r\n\r\n";
  net::write(stream, net::buffer(header));

  SignalGate first("httpBatchIndexing", 1);
  writeRawHttpChunk(stream, R"({"id":"bad","title_w":})" "\n");
  ASSERT_TRUE(first.wait());
  // The shard releases the second batch's body when it receives its completion.
  SignalGate second("httpBatchBodyDestroyed");
  writeRawHttpChunk(stream, R"({"id":"good"})" "\n");
  ASSERT_TRUE(second.wait());
  first.open();

  beast::flat_buffer buffer;
  http::response<http::string_body> response;
  beast::error_code readError;
  stream.expires_after(std::chrono::seconds(10));
  http::async_read(stream, buffer, response, [&](beast::error_code ec, std::size_t) { readError = ec; });
  ioc.run();
  ASSERT_FALSE(readError) << readError.message();
  ASSERT_EQ(400, response.result_int()) << response.body();
  EXPECT_NE(std::string::npos, response.body().find("docs_indexed_so_far=1")) << response.body();
  docs.commit();
  EXPECT_EQ(1, docs.getIndexWriter()->snapshots.readers.getReader()->liveDocs());
}

// Results are folded in stream order, but a batch frees its admission slot once
// it is indexed: a stalled batch must not hold back the batches behind it.
TEST_F(HttpApiTest, ndjsonStalledBatchDoesNotHoldBackLaterBatches) {
  LuxirConfig config;
  config.server.workers = 4;
  config.ingest.stream_batch_docs = 1;
  config.ingest.max_inflight_batches = 2;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  static constexpr int kDocCount = 12;
  // If slots were held until completion, only the rest of the window (one
  // batch) could index behind the stalled one.
  static constexpr int kOvertakers = 5;
  std::promise<void> release;
  std::shared_future<void> released = release.get_future().share();
  std::promise<void> overtaken;
  std::atomic<int> behind{0};
  Signal::listen("httpBatchIndexing", [&](void* ordinal, void*, void*) -> void* {
    if ((uintptr_t)ordinal == 0) {
      released.wait_for(std::chrono::seconds(10));
    } else if (++behind == kOvertakers) {
      overtaken.set_value();
    }
    return nullptr;
  });

  std::string body;
  for (int i = 0; i < kDocCount; i++) {
    body += R"({"id":"stall-)" + std::to_string(i) + R"(","title_w":"stalledbatch"})" "\n";
  }
  body += R"({"_end_":{"commit":{}}})" "\n";
  auto update = std::async(std::launch::async, [&] {
    return httpRequest(localServer.getPort(), http::verb::post, "/collections/stall/_update",
                       std::move(body), "application/x-ndjson");
  });
  auto overtakenState = overtaken.get_future().wait_for(std::chrono::seconds(5));
  int behindWhileStalled = behind.load();
  release.set_value();
  auto response = update.get();
  Signal::unlisten("httpBatchIndexing");
  EXPECT_EQ(std::future_status::ready, overtakenState)
      << behindWhileStalled << " batches indexed behind the stalled one";
  ASSERT_EQ(200, response.result_int()) << response.body();

  HttpReq query(localServer.getPort());
  query.collection("stall").matchQuery("title_w", "stalledbatch").fields({"id"})
      .limit(kDocCount).withStats().execute();
  ASSERT_EQ(200, query.status()) << query.rawResponse();
  EXPECT_EQ((int64_t)kDocCount, query.found()) << query.rawResponse();
  localServer.shutdown();
}

// Document records are decoded on the task arena, so a malformed one that
// looks like a document fails its batch there.  With one batch in flight the
// stream stops at that batch: the batch before it is indexed, nothing after.
TEST_F(HttpApiTest, ndjsonDeferredMalformedRecordFailsItsBatch) {
  LuxirConfig config;
  config.ingest.stream_batch_docs = 2;
  config.ingest.max_inflight_batches = 1;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  std::string body;
  for (int i = 0; i < 3; i++) body += R"({"id":"dm)" + std::to_string(i) + R"(","title_w":"deferredmalformed"})" "\n";
  body += R"({"id":"dm-bad","title_w":})" "\n";
  for (int i = 4; i < 8; i++) body += R"({"id":"dm)" + std::to_string(i) + R"(","title_w":"deferredmalformed"})" "\n";

  auto update = httpRequest(localServer.getPort(), http::verb::post,
      "/collections/dm/_update", std::move(body), "application/x-ndjson");
  ASSERT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(std::string::npos, update.body().find(R"("code":"invalid_json")")) << update.body();
  EXPECT_NE(std::string::npos, update.body().find("stream document 3")) << update.body();
  EXPECT_NE(std::string::npos, update.body().find("docs_indexed_so_far=2")) << update.body();

  ASSERT_EQ(200, httpRequest(localServer.getPort(), http::verb::post, "/collections/dm/_update",
                             R"({"commit":{}})").result_int());
  HttpReq query(localServer.getPort());
  query.collection("dm").matchQuery("title_w", "deferredmalformed").fields({"id"}).limit(10).execute();
  ASSERT_EQ(200, query.status()) << query.rawResponse();
  EXPECT_EQ(std::set<std::string>({"dm0", "dm1"}), idsOf(query.getDocs())) << query.rawResponse();
  localServer.shutdown();
}

// A malformed document inside an all_or_none group fails the whole group,
// still as invalid_json, and indexes none of it.
TEST_F(HttpApiTest, ndjsonMalformedRecordInAllOrNoneGroup) {
  std::string body =
      R"({"_update_":{"request_id":"aon","all_or_none":true}})" "\n"
      R"({"id":"aonm1","title_w":"aonmalformed"})" "\n"
      R"({"id":"aonm2","title_w":"aonmalformed",})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  EXPECT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(std::string::npos, update.body().find(R"("code":"invalid_json")")) << update.body();
  EXPECT_NE(std::string::npos, update.body().find("docs_indexed_so_far=0")) << update.body();

  ASSERT_EQ(200, httpRequest(port(), http::verb::post, "/collections/main/_update",
                             R"({"commit":{}})").result_int());
  HttpReq query(port());
  query.collection("main").matchQuery("title_w", "aonmalformed").fields({"id"}).limit(10).withStats().execute();
  ASSERT_EQ(200, query.status()) << query.rawResponse();
  EXPECT_EQ((int64_t)0, query.found()) << query.rawResponse();
}

// The batch that fails to decode does not run the commit an _end_ attached to
// it: an earlier, uncommitted update stays unpublished.
TEST_F(HttpApiTest, ndjsonMalformedRecordSkipsItsCommit) {
  ASSERT_EQ(200, httpRequest(port(), http::verb::post, "/collections/mfc/_update",
      std::string(R"({"id":"mfc0","title_w":"malformedcommit"})") + "\n", "application/x-ndjson").result_int());
  std::string body =
      R"({"id":"mfc1","title_w":"malformedcommit"})" "\n"
      R"({"id":"mfc2","title_w":})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";
  auto update = httpRequest(port(), http::verb::post, "/collections/mfc/_update",
                            std::move(body), "application/x-ndjson");
  EXPECT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(std::string::npos, update.body().find(R"("code":"invalid_json")")) << update.body();

  HttpReq query(port());
  query.collection("mfc").matchQuery("title_w", "malformedcommit").fields({"id"}).limit(10).withStats().execute();
  ASSERT_EQ(200, query.status()) << query.rawResponse();
  EXPECT_EQ((int64_t)0, query.found()) << query.rawResponse();
}

// Control records keep their stream position while documents around them are
// decoded later and in parallel: each group's ids come back in stream order,
// and documents that open with whitespace or with a scalar-valued "_name_"
// key stay documents.
TEST_F(HttpApiTest, ndjsonControlRecordsInterleavedWithDeferredDocs) {
  LuxirConfig config;
  config.ingest.stream_batch_docs = 1;
  config.ingest.max_inflight_batches = 8;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  std::string body;
  std::vector<std::string> expected[2];
  for (int g = 0; g < 2; g++) {
    body += R"({"_update_":{"request_id":"ig)" + std::to_string(g) +
            R"(","return_ids":true,"field_map":{"_head_":"title_w"}}})" "\n";
    for (int i = 0; i < 12; i++) {
      std::string id = "ig" + std::to_string(g) + "-" + std::to_string(i);
      expected[g].push_back(id);
      if (i == 5) body += R"({"_header_":{"found":1}})" "\n";
      if (i % 3 == 0) body += R"( { "id":")" + id + R"(","title_w":"interleaved"})" "\n";
      else if (i % 3 == 1) body += R"({"_head_":"interleaved","id":")" + id + R"("})" "\n";
      else body += R"({"id":")" + id + R"(","title_w":"interleaved"})" "\n";
    }
    body += R"({"_end_":{}})" "\n";
  }
  body += R"({"_end_": {"commit":{}}})" "\n";

  auto update = httpRequest(localServer.getPort(), http::verb::post,
      "/collections/il/_update", std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto lines = splitLines(update.body());
  ASSERT_EQ(3u, lines.size()) << update.body();
  for (int g = 0; g < 2; g++) {
    EXPECT_NE(std::string::npos, lines[g].find(R"("request_id":"ig)" + std::to_string(g) + "\"")) << lines[g];
    EXPECT_EQ(expected[g], idsInUpdateLine(lines[g])) << lines[g];
  }

  HttpReq query(localServer.getPort());
  query.collection("il").matchQuery("title_w", "interleaved").fields({"id"}).limit(100).withStats().execute();
  ASSERT_EQ(200, query.status()) << query.rawResponse();
  EXPECT_EQ((int64_t)24, query.found()) << query.rawResponse();
  localServer.shutdown();
}

TEST_F(HttpApiTest, ndjsonHeaderNoopPreservesSingleBatchAndPipelineParity) {
  struct RunResult {
    std::string response;
    int64_t found = 0;
    std::optional<int64_t> updateVersion;
  };

  auto run = [&](int64_t maxInFlight, RunResult& result) {
    LuxirConfig config;
    config.ingest.stream_batch_docs = 16;
    config.ingest.max_inflight_batches = maxInFlight;
    LuxirNode node(config);
    HttpServer localServer(node, 2, 0);
    localServer.start();

    std::string body =
        R"({"id":"header-a","title_w":"headerparity"})" "\n"
        R"({"_header_":{"found":2}})" "\n"
        R"({"id":"header-b","title_w":"headerparity"})" "\n"
        R"({"_end_":{"commit":{}}})" "\n";
    auto update = httpRequest(localServer.getPort(), http::verb::post,
        "/collections/header_parity/_update", std::move(body), "application/x-ndjson");
    ASSERT_EQ(200, update.result_int()) << update.body();
    auto lines = splitLines(update.body());
    ASSERT_EQ((std::size_t)1, lines.size()) << update.body();
    result.response = update.body();
    result.updateVersion = updateVersionInLine(lines[0]);

    HttpReq query(localServer.getPort());
    query.collection("header_parity").matchQuery("title_w", "headerparity")
        .fields({"id"}).limit(2).withStats().execute();
    ASSERT_EQ(200, query.status()) << query.rawResponse();
    result.found = query.found();

    localServer.shutdown();
  };

  RunResult serial;
  RunResult pipelined;
  run(1, serial);
  run(8, pipelined);

  // A fresh writer assigns version 1 to the sole A+B data message.  Treating
  // _header_ as a barrier would split it and make the response version 2.
  ASSERT_TRUE(serial.updateVersion.has_value()) << serial.response;
  EXPECT_EQ((int64_t)1, *serial.updateVersion) << serial.response;
  EXPECT_EQ((int64_t)2, serial.found);
  expectResponsesMatchApartFromIncarnation(serial.response, pipelined.response);
  EXPECT_EQ(serial.updateVersion, pipelined.updateVersion);
  EXPECT_EQ(serial.found, pipelined.found);
}

TEST_F(HttpApiTest, ndjsonPipelinedBarriersPreserveIntervalsAndCommit) {
  LuxirConfig config;
  config.ingest.stream_batch_docs = 2;
  config.ingest.max_inflight_batches = 8;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  std::vector<std::string> expectedFirst;
  std::vector<std::string> expectedSecond;
  std::string body = R"({"_update_":{"request_id":"first","return_ids":true}})" "\n";
  for (int i = 0; i < 12; i++) {
    std::string id = "barrier-a-" + std::to_string(i);
    expectedFirst.push_back(id);
    body += R"({"id":")" + id + R"(","title_w":"pipelinebarrier"})" "\n";
  }
  body += "{}\n";
  body += R"({"_update_":{"request_id":"second","return_ids":true}})" "\n";
  for (int i = 0; i < 9; i++) {
    std::string id = "barrier-b-" + std::to_string(i);
    expectedSecond.push_back(id);
    body += R"({"id":")" + id + R"(","title_w":"pipelinebarrier"})" "\n";
  }
  body += R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(localServer.getPort(), http::verb::post,
      "/collections/barriers/_update", std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto lines = splitLines(update.body());
  ASSERT_EQ((std::size_t)2, lines.size()) << update.body();
  EXPECT_NE(lines[0].find(R"("request_id":"first")"), std::string::npos);
  EXPECT_NE(lines[1].find(R"("request_id":"second")"), std::string::npos);
  EXPECT_EQ(expectedFirst, idsInUpdateLine(lines[0])) << update.body();
  EXPECT_EQ(expectedSecond, idsInUpdateLine(lines[1])) << update.body();

  HttpReq query(localServer.getPort());
  query.collection("barriers").matchQuery("title_w", "pipelinebarrier")
      .fields({"id"}).limit(21).withStats().execute();
  ASSERT_EQ(200, query.status()) << query.rawResponse();
  EXPECT_EQ((int64_t)21, query.found()) << query.rawResponse();
  auto collection = node.getCollection("barriers");
  EXPECT_FALSE(readDurableIndexInfo(collection->getShard()->getIndexWriter()->dir)->segments.empty());

  localServer.shutdown();
}

TEST_F(HttpApiTest, ndjsonDisconnectDrainsPipelinedBatches) {
  LuxirConfig config;
  config.ingest.stream_batch_docs = 1;
  config.ingest.max_inflight_batches = 8;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  std::string payload(8 * 1024, 'z');
  std::string body;
  for (int i = 0; i < 128; i++) {
    body += R"({"id":"disconnect-)" + std::to_string(i) +
        R"(","title_w":"disconnectpipeline","blob_sc":")" + payload + R"("})" "\n";
  }

  net::io_context cioc;
  beast::tcp_stream stream(cioc);
  tcp::resolver resolver(cioc);
  stream.connect(resolver.resolve("127.0.0.1", std::to_string(localServer.getPort())));
  http::request<http::string_body> request{http::verb::post, "/collections/disconnect/_update", 11};
  request.set(http::field::host, "127.0.0.1");
  request.set(http::field::content_type, "application/x-ndjson");
  request.keep_alive(false);
  request.body() = std::move(body);
  request.prepare_payload();
  http::write(stream, request);

  beast::error_code ec;
  stream.socket().shutdown(tcp::socket::shutdown_both, ec);
  stream.socket().close(ec);
  EXPECT_NO_THROW(localServer.shutdown());
}

// A client that sends "Expect: 100-continue" holds its body until the server
// answers.  Buffered and streaming updates get 100 Continue before their body
// is read; a body refused from its headers alone gets only its final status.
TEST_F(HttpApiTest, expectContinueReleasesTheBody) {
  LuxirConfig config;
  config.ingest.max_request_body = 4096;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();
  HttpServer searchServer(node, 1, 0);
  searchServer.listen("127.0.0.1", ListenerRole::SEARCH);
  searchServer.start();

  // The status of each response, sending the body only after a 100; 0 for a
  // response that does not arrive.
  auto exchange = [&](const char* contentType, std::string body, HttpServer& server) {
    net::io_context cioc;
    beast::tcp_stream stream(cioc);
    tcp::resolver resolver(cioc);
    stream.connect(resolver.resolve("127.0.0.1", std::to_string(server.getPort())));
    http::request<http::string_body> request{http::verb::post, "/collections/expect/_update", 11};
    request.set(http::field::host, "127.0.0.1");
    request.set(http::field::content_type, contentType);
    request.set(http::field::expect, "100-continue");
    request.body() = std::move(body);
    request.prepare_payload();
    http::request_serializer<http::string_body> serializer{request};
    http::write_header(stream, serializer);

    beast::flat_buffer buffer;
    auto status = [&] {  // async, so the timeout applies
      http::response<http::string_body> response;
      beast::error_code readEc;
      stream.expires_after(std::chrono::seconds(10));
      http::async_read(stream, buffer, response, [&](beast::error_code ec, std::size_t) { readEc = ec; });
      cioc.restart();
      cioc.run();
      return readEc ? 0u : response.result_int();
    };
    std::vector<unsigned> statuses{status()};
    if (statuses[0] == 100) {
      http::write(stream, serializer);
      statuses.push_back(status());
    }
    return statuses;
  };

  EXPECT_EQ(std::vector<unsigned>({100, 200}),
            exchange("application/json", R"({"docs":[{"id":"e1","title_w":"expectcontinue"}],"commit":{}})", localServer));
  EXPECT_EQ(std::vector<unsigned>({100, 200}),
            exchange("application/x-ndjson", R"({"id":"e2","title_w":"expectcontinue"})" "\n"
                                             R"({"_end_":{"commit":{}}})" "\n", localServer));
  EXPECT_EQ(std::vector<unsigned>({413}), exchange("application/json", std::string(8192, ' '), localServer));
  EXPECT_EQ(std::vector<unsigned>({404}), exchange("application/x-ndjson", R"({"id":"e3"})" "\n", searchServer));

  HttpReq query(localServer.getPort());
  query.collection("expect").matchQuery("title_w", "expectcontinue").fields({"id"}).limit(10).withStats().execute();
  EXPECT_EQ((int64_t)2, query.found()) << query.rawResponse();
  localServer.shutdown();
}

TEST_F(HttpApiTest, ndjsonMalformedRecordIs400) {
  std::string body =
      R"({"id":"bad1","title_w":"badtoken"})" "\n"
      "{not json\n";

  auto res = httpRequest(port(), http::verb::post, "/collections/main/_update",
                         std::move(body), "application/x-ndjson");
  EXPECT_EQ(400, res.result_int()) << res.body();
  EXPECT_NE(res.body().find(R"("error")"), std::string::npos) << res.body();
  EXPECT_NE(res.body().find("docs_indexed_so_far"), std::string::npos) << res.body();
}

// A single document larger than the debug streaming read buffer forces the framer
// to carry a partial record across multiple real socket reads.
TEST_F(HttpApiTest, ndjsonDocLargerThanReadBuffer) {
  std::string big(200 * 1024, 'x');  // ~200 KiB > 64 KiB read buffer, < record cap
  std::string body =
      R"({"id":"big1","title_w":"bigtoken","blob_sc":")" + big + R"("})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body().substr(0, 200);

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "bigtoken").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, hreq.status());
  EXPECT_EQ((int64_t)1, hreq.found()) << hreq.rawResponse().substr(0, 200);
}

// A buffered (non-streaming) request body past ingest.max_request_body_mb is rejected
// with a clean 413.  We declare an oversized Content-Length; Beast rejects at header
// parse, so no body is actually sent (this is what bounds a single atomic /update).
TEST_F(HttpApiTest, oversizedBufferedBodyIs413) {
  net::io_context cioc;
  beast::tcp_stream stream(cioc);
  tcp::resolver resolver(cioc);
  stream.connect(resolver.resolve("127.0.0.1", std::to_string(port())));
  stream.expires_after(std::chrono::seconds(10));

  std::string header =
      "POST /collections/main/_update HTTP/1.1\r\n"
      "Host: 127.0.0.1\r\n"
      "Content-Type: application/json\r\n"
      "Content-Length: 99000000\r\n"   // ~94 MiB, well past the 32 MiB default
      "Connection: close\r\n"
      "\r\n";
  net::write(stream, net::buffer(header));

  beast::flat_buffer buffer;
  http::response<http::string_body> res;
  beast::error_code ec;
  http::read(stream, buffer, res, ec);
  ASSERT_EQ(413, res.result_int()) << ec.message() << " body=" << res.body();
  EXPECT_NE(res.body().find(R"("error")"), std::string::npos) << res.body();
}

TEST_F(HttpApiTest, ndjsonRequestIdControlEchoed) {
  std::string body =
      R"({"_update_":{"request_id":"stream-req-1"}})" "\n"
      R"({"id":"rid1","title_w":"ridtoken"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto res = httpRequest(port(), http::verb::post, "/collections/main/_update",
                         std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_NE(res.body().find(R"("request_id":"stream-req-1")"), std::string::npos)
      << res.body();
}

TEST_F(HttpApiTest, ndjsonMultipleGroupsReturnMultipleLines) {
  std::string body =
      R"({"_update_":{"request_id":"g1"}})" "\n"
      R"({"id":"mg1","title_w":"mgroup token","title_s":"Group 1"})" "\n"
      R"({"_update_":{"request_id":"g2"}})" "\n"
      R"({"id":"mg2","title_w":"mgroup token","title_s":"Group 2"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto lines = splitLines(update.body());
  ASSERT_EQ(2u, lines.size()) << update.body();
  EXPECT_NE(lines[0].find(R"("request_id":"g1")"), std::string::npos) << update.body();
  EXPECT_NE(lines[1].find(R"("request_id":"g2")"), std::string::npos) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "mgroup").fields({"id"})
      .limit(10).withStats().execute();

  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"mg1", "mg2"}), idsOf(hreq.getDocs()))
      << hreq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonNoGroupReturnsOneLine) {
  std::string body =
      R"({"id":"nog1","title_w":"nogroup token"})" "\n"
      R"({"id":"nog2","title_w":"nogroup token"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto lines = splitLines(update.body());
  ASSERT_EQ(1u, lines.size()) << update.body();
  EXPECT_NE(lines[0].find(R"("update_version")"), std::string::npos) << update.body();
  EXPECT_NE(lines[0].find(R"("writer_epoch")"), std::string::npos) << update.body();
}

TEST_F(HttpApiTest, ndjsonCheckpointMarkerEmitsLineMidStream) {
  std::string body =
      R"({"_update_":{"request_id":"g1","return_ids":true}})" "\n"
      R"({"id":"cp1","title_w":"checkpoint token"})" "\n"
      "{}\n"
      R"({"_update_":{"return_ids":true}})" "\n"
      R"({"id":"cp2","title_w":"checkpoint token"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto lines = splitLines(update.body());
  ASSERT_EQ(2u, lines.size()) << update.body();
  EXPECT_NE(lines[0].find(R"("request_id":"g1")"), std::string::npos) << update.body();
  EXPECT_EQ(lines[1].find(R"("request_id":"g1")"), std::string::npos) << update.body();
  EXPECT_EQ(std::vector<std::string>({"cp1"}), idsInUpdateLine(lines[0])) << update.body();
  EXPECT_EQ(std::vector<std::string>({"cp2"}), idsInUpdateLine(lines[1])) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "checkpoint").fields({"id"})
      .limit(10).withStats().execute();

  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"cp1", "cp2"}), idsOf(hreq.getDocs()))
      << hreq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonCheckpointStatsAreDeltaNotCumulative) {
  std::string body =
      R"({"_update_":{"request_id":"delta","return_ids":true}})" "\n"
      R"({"id":"dlt1","title_w":"deltatoken"})" "\n"
      R"({"id":"dlt2","title_w":"deltatoken"})" "\n"
      "{}\n"
      R"({"_update_":{"return_ids":true}})" "\n"
      R"({"id":"dlt3","title_w":"deltatoken"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto lines = splitLines(update.body());
  ASSERT_EQ(2u, lines.size()) << update.body();
  auto firstIds = idsInUpdateLine(lines[0]);
  auto secondIds = idsInUpdateLine(lines[1]);
  EXPECT_EQ((std::vector<std::string>{"dlt1", "dlt2"}), firstIds) << update.body();
  EXPECT_EQ((std::vector<std::string>{"dlt3"}), secondIds) << update.body();
}

TEST_F(HttpApiTest, ndjsonCheckpointAckArrivesBeforeRequestBodyEnds) {
  net::io_context cioc;
  beast::tcp_stream stream(cioc);
  tcp::resolver resolver(cioc);
  stream.connect(resolver.resolve("127.0.0.1", std::to_string(port())));
  stream.expires_after(std::chrono::seconds(10));

  std::string header =
      "POST /collections/main/_update HTTP/1.1\r\n"
      "Host: 127.0.0.1\r\n"
      "Content-Type: application/x-ndjson\r\n"
      "Transfer-Encoding: chunked\r\n"
      "\r\n";
  net::write(stream, net::buffer(header));

  writeRawHttpChunk(stream,
      R"({"_update_":{"request_id":"g1","return_ids":true}})" "\n"
      R"({"id":"bd1","title_w":"bidirectional token"})" "\n"
      "{}\n");

  beast::flat_buffer buffer;
  http::response_parser<http::buffer_body> parser;
  beast::error_code ec;
  http::read_header(stream, buffer, parser, ec);
  ASSERT_FALSE(ec) << ec.message();
  ASSERT_EQ(200, parser.get().result_int());

  std::string pending;
  std::string err;
  std::string firstLine;
  ASSERT_TRUE(readNextBodyLine(stream, buffer, parser, pending, firstLine, err)) << err;
  EXPECT_NE(firstLine.find(R"("request_id":"g1")"), std::string::npos) << firstLine;
  EXPECT_EQ(std::vector<std::string>({"bd1"}), idsInUpdateLine(firstLine)) << firstLine;

  writeRawHttpChunk(stream,
      R"({"_update_":{"return_ids":true}})" "\n"
      R"({"id":"bd2","title_w":"bidirectional token"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n");

  std::string secondLine;
  ASSERT_TRUE(readNextBodyLine(stream, buffer, parser, pending, secondLine, err)) << err;
  EXPECT_EQ(secondLine.find(R"("request_id":"g1")"), std::string::npos) << secondLine;
  EXPECT_EQ(std::vector<std::string>({"bd2"}), idsInUpdateLine(secondLine)) << secondLine;

  net::write(stream, net::buffer(std::string("0\r\n\r\n")));
  ASSERT_TRUE(drainBody(stream, buffer, parser, pending, err)) << err;
  EXPECT_TRUE(pending.empty()) << pending;

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "bidirectional").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ(std::set<std::string>({"bd1", "bd2"}), idsOf(hreq.getDocs()))
      << hreq.rawResponse();

  stream.socket().shutdown(tcp::socket::shutdown_both, ec);
}

TEST_F(HttpApiTest, ndjsonMidStreamErrorAfterGroupEmittedIsFinalLine) {
  std::string body =
      R"({"_update_":{"request_id":"g1"}})" "\n"
      R"({"id":"eg1","title_w":"egroup token"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n"
      R"({"_update_":{"request_id":"g2"}})" "\n"
      "{not json\n";

  auto res = httpRequest(port(), http::verb::post, "/collections/main/_update",
                         std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, res.result_int()) << res.body();
  auto lines = splitLines(res.body());
  ASSERT_EQ(2u, lines.size()) << res.body();
  EXPECT_NE(lines[0].find(R"("request_id":"g1")"), std::string::npos) << res.body();
  EXPECT_NE(lines.back().find(R"("status":"error")"), std::string::npos) << res.body();
  EXPECT_NE(lines.back().find("docs_indexed_so_far"), std::string::npos) << res.body();
}

TEST_F(HttpApiTest, ndjsonStreamKeepsConnectionAliveAfterFinalLine) {
  net::io_context cioc;
  beast::tcp_stream stream(cioc);
  tcp::resolver resolver(cioc);
  stream.connect(resolver.resolve("127.0.0.1", std::to_string(port())));

  http::request<http::string_body> updateReq(http::verb::post, "/collections/main/_update", 11);
  updateReq.set(http::field::host, "127.0.0.1");
  updateReq.set(http::field::content_type, "application/x-ndjson");
  updateReq.body() =
      R"({"id":"ka1","title_w":"keepalive token"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";
  updateReq.prepare_payload();
  http::write(stream, updateReq);

  beast::flat_buffer buffer;
  http::response<http::string_body> updateRes;
  http::read(stream, buffer, updateRes);
  ASSERT_EQ(200, updateRes.result_int()) << updateRes.body();
  ASSERT_EQ(1u, splitLines(updateRes.body()).size()) << updateRes.body();

  http::request<http::string_body> healthReq(http::verb::get, "/health", 11);
  healthReq.set(http::field::host, "127.0.0.1");
  http::write(stream, healthReq);

  http::response<http::string_body> healthRes;
  http::read(stream, buffer, healthRes);
  EXPECT_EQ(200, healthRes.result_int()) << healthRes.body();
  EXPECT_NE(healthRes.body().find(R"("status")"), std::string::npos) << healthRes.body();

  beast::error_code ec;
  stream.socket().shutdown(tcp::socket::shutdown_both, ec);
}

TEST_F(HttpApiTest, ndjsonUpdateControlDecodesFullRequestAndInlineDeletes) {
  auto seed = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"del-mid","title_w":"deletestream"}],"commit":{}})");
  ASSERT_EQ(200, seed.result_int()) << seed.body();

  std::string body =
      R"({"_update_":{"return_ids":true}})" "\n"
      R"({"id":"dup-full","title_w":"fulldecode one"})" "\n"
      R"({"id":"dup-full","title_w":"fulldecode two"})" "\n"
      R"({"_update_":{"delete_ids":["del-mid"],"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto lines = splitLines(update.body());
  ASSERT_EQ(2u, lines.size()) << update.body();
  EXPECT_EQ((std::vector<std::string>{"dup-full", "dup-full"}), idsInUpdateLine(lines[0]))
      << update.body();

  HttpReq dupReq(port());
  dupReq.collection("main").matchQuery("title_w", "fulldecode").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, dupReq.status()) << dupReq.rawResponse();
  // Local id collisions keep the later document.
  EXPECT_EQ((int64_t)1, dupReq.found()) << dupReq.rawResponse();

  HttpReq delReq(port());
  delReq.collection("main").matchQuery("title_w", "deletestream").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, delReq.status()) << delReq.rawResponse();
  EXPECT_EQ((int64_t)0, delReq.found()) << delReq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonInlineUpdateReturnIdsDefaultFalse) {
  std::string withIds =
      R"({"_update_":{"docs":[{"id":"inline-ret","title_w":"inlinereturn token"}],)"
      R"("return_ids":true,"commit":{}}})" "\n";
  auto returned = httpRequest(port(), http::verb::post, "/collections/main/_update",
                              std::move(withIds), "application/x-ndjson");
  ASSERT_EQ(200, returned.result_int()) << returned.body();
  auto returnedLines = splitLines(returned.body());
  ASSERT_EQ(1u, returnedLines.size()) << returned.body();
  EXPECT_EQ((std::vector<std::string>{"inline-ret"}), idsInUpdateLine(returnedLines[0]))
      << returned.body();

  std::string withoutIds =
      R"({"_update_":{"docs":[{"id":"inline-no-ret","title_w":"inlinereturn token"}],)"
      R"("commit":{}}})" "\n";
  auto omitted = httpRequest(port(), http::verb::post, "/collections/main/_update",
                             std::move(withoutIds), "application/x-ndjson");
  ASSERT_EQ(200, omitted.result_int()) << omitted.body();
  auto omittedLines = splitLines(omitted.body());
  ASSERT_EQ(1u, omittedLines.size()) << omitted.body();
  EXPECT_TRUE(idsInUpdateLine(omittedLines[0]).empty()) << omitted.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "inlinereturn").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ((int64_t)2, hreq.found()) << hreq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonDeferredInlineUpdateEnforcesRequestBodyCap) {
  LuxirConfig config;
  config.ingest.max_request_body = 1024;
  config.ingest.max_record = 4096;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  std::string payload(1500, 'z');
  std::string body =
      R"({"id":"defer-pre","title_w":"defercap token"})" "\n"
      R"({"_update_":{"docs":[{"id":"defer-big","title_w":"defercap token","blob_sc":")" +
      payload + R"("}]}})" "\n";

  auto update = httpRequest(localServer.getPort(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  localServer.shutdown();

  EXPECT_EQ(200, update.result_int()) << update.body();
  EXPECT_NE(update.body().find("_update_ inline request exceeds indexing.max-request-body"),
            std::string::npos) << update.body();
}

TEST_F(HttpApiTest, ndjsonGroupConfigDoesNotStickAfterEnd) {
  std::string body =
      R"({"_update_":{"all_or_none":true}})" "\n"
      R"({"id":"nostick-rolled-back","title_w":"nostickyrolled token"})" "\n"
      R"({"id":"nostick-bad","title_w":"nostickyrolled token","no_such_field":"boom"})" "\n"
      "{}\n"
      R"({"id":"nostick-good","title_w":"nostickygood token"})" "\n"
      R"({"id":"nostick-bad2","title_w":"nostickygood token","no_such_field":"boom"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  ASSERT_EQ(2u, splitLines(update.body()).size()) << update.body();

  HttpReq rolledBackReq(port());
  rolledBackReq.collection("main").matchQuery("title_w", "nostickyrolled").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, rolledBackReq.status()) << rolledBackReq.rawResponse();
  EXPECT_EQ((int64_t)0, rolledBackReq.found()) << rolledBackReq.rawResponse();

  HttpReq goodReq(port());
  goodReq.collection("main").matchQuery("title_w", "nostickygood").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, goodReq.status()) << goodReq.rawResponse();
  EXPECT_EQ((int64_t)1, goodReq.found()) << goodReq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonUpdateCommitAppliesToOpenedGroupAtEof) {
  std::string body =
      R"({"_update_":{"request_id":"commit-open","commit":{}}})" "\n"
      R"({"id":"uc1","title_w":"ucommit token"})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  EXPECT_NE(update.body().find(R"("request_id":"commit-open")"), std::string::npos)
      << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "ucommit").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ((int64_t)1, hreq.found()) << hreq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonUrlCommitCommitsAtEof) {
  std::string body =
      R"({"id":"urlc1","title_w":"urlcommit token"})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update?commit=true",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "urlcommit").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ((int64_t)1, hreq.found()) << hreq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonUrlCommitLeavesUntouchedDefaultUnpublished) {
  auto before = helper.collection().getShard()->getSnapshots().snapshot()->id;
  ASSERT_TRUE(helper.index(flatdoc("id", "pending")).success);
  auto response = httpRequest(port(), http::verb::post, "/collections/main/_update?commit=true",
      "{\"_update_\":{\"collection\":\"other_eof\"}}\n{\"id\":\"other\"}\n", "application/x-ndjson");
  ASSERT_EQ(200, response.result_int()) << response.body();
  EXPECT_EQ(before, helper.collection().getShard()->getSnapshots().snapshot()->id);
  EXPECT_EQ(1, luxirNode->getCollection("other_eof")->getReaderManager().getReader()->liveDocs());
}

TEST_F(HttpApiTest, jsonUrlCommitCommits) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update?commit=true",
                            R"({"docs":[{"id":"jurlc1","title_w":"jsonurlcommit token"}]})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "jsonurlcommit").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ((int64_t)1, hreq.found()) << hreq.rawResponse();
}

// ?commit=true publishes before the response even when the body defers its commit.
TEST_F(HttpApiTest, jsonUrlCommitOverridesDeferredBodyCommit) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update?commit=true",
      R"({"docs":[{"id":"jurlc3","title_w":"jsonurldeferred token"}],"commit":{"commit_within_ms":60000}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "jsonurldeferred").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ((int64_t)1, hreq.found()) << hreq.rawResponse();
}

TEST_F(HttpApiTest, jsonUrlCommitKeepsBodyCommitOptions) {
  helper.getIndexWriter()->setMergeFactor(100);
  for (int i = 0; i < 3; i++) {
    helper.index(flatdoc("id", "http-url-commit-merge-" + std::to_string(i)), UpdateMessage::COMMIT);
  }
  ASSERT_EQ(3u, helper.durableSegmentCount());

  auto response = httpRequest(port(), http::verb::post, "/collections/main/_update?commit=true",
                              R"({"commit":{"max_segments":1}})");
  ASSERT_EQ(200, response.result_int()) << response.body();
  EXPECT_EQ(1u, helper.durableSegmentCount());
}

TEST_F(HttpApiTest, jsonInvalidUrlCommitRejected) {
  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update?commit=no",
                            R"({"docs":[{"id":"jurlc2"}]})");
  ASSERT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(std::string::npos, update.body().find("unknown commit mode 'no'")) << update.body();
}

TEST_F(HttpApiTest, ndjsonEmptyUrlCommitCommitsDefaultCollection) {
  LuxirNode node;
  auto writer = node.getCollection("main")->getShard()->getIndexWriter();
  std::uint64_t before = writer->snapshots.readers.getReader()->commitTime();
  HttpServer localServer(node, 2, 0);
  localServer.start();

  auto update = httpRequest(localServer.getPort(), http::verb::post,
                            "/collections/main/_update?commit=true", "",
                            "application/x-ndjson");
  localServer.shutdown();

  ASSERT_EQ(200, update.result_int()) << update.body();
  EXPECT_EQ(2u, splitLines(update.body()).size()) << update.body();
  auto lines = splitLines(update.body());
  glz::generic_i64 eof;
  ASSERT_FALSE(glz::read_json(eof, lines.back()));
  EXPECT_EQ((uint64_t)CommitId::parse(eof["commits"]["main"]["commit"].get<std::string>()).index_gen, writer->snapshots.readers.getReader()->commitId());
  EXPECT_GT(writer->snapshots.readers.getReader()->commitTime(), before);
}

TEST_F(HttpApiTest, ndjsonAllOrNoneStreamSuccess) {
  std::string body =
      R"({"_update_":{"all_or_none":true}})" "\n"
      R"({"id":"aon1","title_w":"aonsuccess token"})" "\n"
      R"({"id":"aon2","title_w":"aonsuccess token"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "aonsuccess").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ((int64_t)2, hreq.found()) << hreq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonAllOrNoneStreamFailureRollsBack) {
  std::string body =
      R"({"_update_":{"all_or_none":true}})" "\n"
      R"({"id":"aon-good","title_w":"aonfail token"})" "\n"
      R"({"id":"aon-bad","title_w":"aonfail token","no_such_field":"boom"})" "\n"
      R"({"id":"aon-never","title_w":"aonfail token"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, update.result_int()) << update.body();
  EXPECT_NE(update.body().find(R"("status":"error")"), std::string::npos) << update.body();

  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "aonfail").fields({"id"})
      .limit(10).withStats().execute();
  ASSERT_EQ(200, hreq.status()) << hreq.rawResponse();
  EXPECT_EQ((int64_t)0, hreq.found()) << hreq.rawResponse();
}

TEST_F(HttpApiTest, ndjsonAllOrNoneStreamOverCapIs413) {
  LuxirConfig config;
  config.ingest.max_request_body = 1024;
  config.ingest.max_record = 2048;
  LuxirNode node(config);
  HttpServer localServer(node, 2, 0);
  localServer.start();

  std::string payload(700, 'x');
  std::string body =
      R"({"_update_":{"all_or_none":true}})" "\n"
      R"({"id":"cap-a","title_w":"capatomic","blob_sc":")" + payload + R"("})" "\n"
      R"({"id":"cap-b","title_w":"capatomic","blob_sc":")" + payload + R"("})" "\n";

  auto update = httpRequest(localServer.getPort(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  localServer.shutdown();

  EXPECT_EQ(413, update.result_int()) << update.body();
  EXPECT_NE(update.body().find("all_or_none NDJSON group exceeds indexing.max-request-body"),
            std::string::npos) << update.body();
}

TEST_F(HttpApiTest, ndjsonEndRejectsSubmitTimeConfig) {
  std::string body =
      R"({"id":"bad-end","title_w":"badend token"})" "\n"
      R"({"_end_":{"all_or_none":true}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  EXPECT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(update.body().find("_end_ control cannot carry submit-time field 'all_or_none'"),
            std::string::npos) << update.body();
}

TEST_F(HttpApiTest, ndjsonUpdateRejectsUnknownControlField) {
  std::string body =
      R"({"_update_":{"allow_dup":true}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  EXPECT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(update.body().find("unsupported _update_ control field 'allow_dup'"),
            std::string::npos) << update.body();
}

TEST_F(HttpApiTest, ndjsonEndRejectsUnknownControlField) {
  std::string body =
      R"({"id":"bad-end-unknown","title_w":"badendunknown token"})" "\n"
      R"({"_end_":{"all_or_non":true}})" "\n";

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
                            std::move(body), "application/x-ndjson");
  EXPECT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(update.body().find("unsupported _end_ control field 'all_or_non'"),
            std::string::npos) << update.body();
}

// HTTP results match the in-process engine for the same query, and a doc missing
// a requested field omits that key (rows format: missing is structural, no
// null placeholders).
TEST_F(HttpApiTest, matchQueryParityAndNull) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("b1"), "title_w", std::string("dune novel"),
            "title_s", std::string("Dune"), "year_i", (int64_t)1965),
    flatdoc("id", std::string("b2"), "title_w", std::string("dune messiah"),
            "title_s", std::string("Dune Messiah")),  // no year_i
    flatdoc("id", std::string("b3"), "title_w", std::string("foundation"),
            "title_s", std::string("Foundation"), "year_i", (int64_t)1951),
  }, UpdateMessage::COMMIT);

  // Authoritative result from the in-process engine.
  auto* lreq = LocalReq::create(helper.getSearchEngine());
  lreq->collection("main").topDocs("q").matchQuery("title_w", "dune")
      .fields({"id", "title_s", "year_i"}).withStats();
  lreq->execute();
  auto localIds = idsOf(lreq->getDocs());
  lreq->done();

  // Same query over HTTP.
  HttpReq hreq(port());
  hreq.collection("main").matchQuery("title_w", "dune")
      .fields({"id", "title_s", "year_i"}).withStats().execute();

  EXPECT_EQ(200, hreq.status());
  EXPECT_EQ(localIds, idsOf(hreq.getDocs()));
  EXPECT_EQ((int64_t)localIds.size(), hreq.found());
  ASSERT_EQ(2u, localIds.size()) << hreq.rawResponse();

  // b1 has year_i; b2 lacks it -> the key is absent from b2's doc (never null).
  EXPECT_NE(hreq.rawResponse().find(R"("year_i":1965)"), std::string::npos)
      << hreq.rawResponse();
  EXPECT_EQ(hreq.rawResponse().find(R"("year_i":null)"), std::string::npos)
      << hreq.rawResponse();
}

// The root-level shorthand (the body IS one top_docs op, ES-comparable depth)
// returns the same results as the full {"ops": ...} form.
TEST_F(HttpApiTest, rootShorthand) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("s1"), "status_s", std::string("active"),
            "title_w", std::string("alpha")),
    flatdoc("id", std::string("s2"), "status_s", std::string("inactive"),
            "title_w", std::string("beta")),
    flatdoc("id", std::string("s3"), "status_s", std::string("active"),
            "title_w", std::string("gamma")),
  }, UpdateMessage::COMMIT);

  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"match":{"status_s":"active"}},"fields":["id"]})");
  ASSERT_EQ(200, res.result_int()) << res.body();

  HttpReq full(port());
  full.matchQuery("status_s", "active").fields({"id"}).execute();
  ASSERT_EQ(200, full.status());
  expectResponse(explicitQuery(res.body()), full.rawResponse());
  EXPECT_EQ(2u, idsOf(full.getDocs()).size());

  // an unknown root key is rejected with a client-facing error
  auto bad = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"match":{"status_s":"active"}},"limt":10})");
  EXPECT_EQ(400, bad.result_int());
  EXPECT_NE(bad.body().find(R"("error")"), std::string::npos);
}

TEST_F(HttpApiTest, namedOpsPreserveNestedResultsAcrossBatches) {
  helper.indexAll(std::array{
    flatdoc("id", "1", "cat_s", "x", "price_f", 12.5),
    flatdoc("id", "2", "cat_s", "x", "price_f", 15.0),
    flatdoc("id", "3", "cat_s", "y", "price_f", 8.5),
  }, UpdateMessage::COMMIT);

  for (int batchSize : {1, 100}) {
    for (int parallel : {0, -1}) {
      auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
          R"({"request_id":"named","max_parallel":)" + std::to_string(parallel) +
          R"(,"ops":{
            "q1":{"top_docs":{"query":"cat_s:x","fields":["id"],"count_limit":-1,
              "batch_size":)" + std::to_string(batchSize) + R"json(,
              "ops":{"metric":"min(price_f)","q2":"max(price_f)"}}},
            "q2":{"top_docs":{"query":"id:3","fields":["id"]}},
            "metric":"avg(price_f)"
          }})json");
      ASSERT_EQ(200, res.result_int()) << res.body();
      auto lines = splitLines(res.body());
      EXPECT_EQ(batchSize == 1, lines.size() > 1) << res.body();
      std::map<std::string, std::set<std::string>> ids;
      bool sawFound = false, sawNested = false, sawMetric = false;
      for (std::size_t i = 0; i < lines.size(); i++) {
        glz::generic_i64 root;
        ASSERT_FALSE(glz::read_json(root, lines[i])) << lines[i];
        EXPECT_EQ("named", root["request_id"].get_string());
        EXPECT_FALSE(root.contains("docs"));
        EXPECT_FALSE(root.contains("found"));
        EXPECT_EQ(i + 1 < lines.size(), root.contains("more"));
        ASSERT_TRUE(root.contains("ops")) << lines[i];
        for (const auto& [name, op] : root["ops"].get_object()) {
          if (name == "metric") {
            EXPECT_EQ(12, op.as_number());
            sawMetric = true;
            continue;
          }
          ASSERT_TRUE(name == "q1" || name == "q2") << lines[i];
          ASSERT_TRUE(op.contains("docs")) << lines[i];
          for (const auto& doc : op["docs"].get_array()) ids[name].insert(doc["id"].get_string());
          if (name == "q1" && op.contains("found")) {
            EXPECT_EQ(2, op["found"].as_number());
            sawFound = true;
          }
          if (op.contains("ops")) {
            EXPECT_EQ("q1", name);
            EXPECT_EQ(12.5, op["ops"]["metric"].as_number());
            EXPECT_EQ(15, op["ops"]["q2"].as_number());
            sawNested = true;
          }
        }
      }
      EXPECT_EQ((std::set<std::string>{"1", "2"}), ids["q1"]);
      EXPECT_EQ((std::set<std::string>{"3"}), ids["q2"]);
      EXPECT_TRUE(sawFound && sawNested && sawMetric) << res.body();
    }
  }
}

TEST_F(HttpApiTest, urlOverlaysPreserveExplicitResponseShape) {
  helper.index(flatdoc("id", "1"), UpdateMessage::COMMIT);
  const std::string target = "/collections/main/_search?fields=id";
  for (const char* body : {"{}", R"({"time_zone":"UTC"})", R"({"query":"id:1"})"}) {
    auto res = httpRequest(port(), http::verb::post, target, body);
    ASSERT_EQ(200, res.result_int()) << res.body();
    expectResponse(withCommit("{\"docs\":[{\"id\":\"1\"}]}\n"), res.body());
  }
  for (const char* body : {R"({"ops":{"q":{"top_docs":{}}}})",
                           R"json({"ops":{"q":{"top_docs":{}},"metric":"sum(1)"}})json"}) {
    auto res = httpRequest(port(), http::verb::post, target, body);
    ASSERT_EQ(200, res.result_int()) << res.body();
    glz::generic_i64 root;
    ASSERT_FALSE(glz::read_json(root, res.body()));
    EXPECT_FALSE(root.contains("docs"));
    ASSERT_TRUE(root.contains("ops"));
    ASSERT_TRUE(root["ops"].contains("q"));
    EXPECT_EQ("1", root["ops"]["q"]["docs"][0]["id"].get_string());
  }
}

TEST_F(HttpApiTest, shorthandKeepsRootResultsAcrossBatches) {
  helper.indexAll(std::array{flatdoc("id", "1"), flatdoc("id", "2"), flatdoc("id", "3")},
                  UpdateMessage::COMMIT);
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"json({"fields":["id"],"batch_size":1,"count_limit":-1,"ops":{"q":"sum(1)"}})json");
  ASSERT_EQ(200, res.result_int()) << res.body();
  auto lines = splitLines(res.body());
  ASSERT_GT(lines.size(), 1u);
  std::set<std::string> ids;
  bool sawFound = false, sawMetric = false;
  for (const auto& line : lines) {
    glz::generic_i64 root;
    ASSERT_FALSE(glz::read_json(root, line)) << line;
    ASSERT_TRUE(root.contains("docs")) << line;
    for (const auto& doc : root["docs"].get_array()) ids.insert(doc["id"].get_string());
    if (root.contains("found")) {
      EXPECT_EQ(3, root["found"].as_number());
      sawFound = true;
    }
    if (root.contains("ops")) {
      EXPECT_EQ(3, root["ops"]["q"].as_number());
      sawMetric = true;
    }
  }
  EXPECT_EQ((std::set<std::string>{"1", "2", "3"}), ids);
  EXPECT_TRUE(sawFound && sawMetric) << res.body();
}

// ?explain=request echoes the canonical form of the parsed request instead of
// executing it. The echo is itself a valid request body (same query results)
// and echoing the echo is a fixpoint.
TEST_F(HttpApiTest, explainRequestEcho) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("e1"), "status_s", std::string("active"),
            "title_w", std::string("alpha")),
    flatdoc("id", std::string("e2"), "status_s", std::string("inactive"),
            "title_w", std::string("beta")),
  }, UpdateMessage::COMMIT);

  const std::string body =
      R"({"collection":"","flags":["date_iso"],"query":{"match":{"status_s":"active"}},"fields":["id"]})";
  auto echo = httpRequest(port(), http::verb::post,
                          "/collections/main/_search?explain=request", body);
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  const std::string canonical = echo.body();
  // sugar expanded to canonical match, shorthand lowered into ops, collection applied
  EXPECT_NE(canonical.find(R"("ops")"), std::string::npos) << canonical;
  EXPECT_NE(canonical.find(R"("top_docs")"), std::string::npos) << canonical;
  EXPECT_NE(canonical.find(R"("field":"status_s")"), std::string::npos) << canonical;
  EXPECT_NE(canonical.find(R"("val":"active")"), std::string::npos) << canonical;
  EXPECT_NE(canonical.find(R"("collection":"main")"), std::string::npos) << canonical;
  EXPECT_NE(canonical.find(R"("flags":["date_iso"])"), std::string::npos) << canonical;
  EXPECT_EQ(canonical.find("flags_set"), std::string::npos) << canonical;
  // not executed
  EXPECT_EQ(canonical.find(R"("docs")"), std::string::npos) << canonical;
  EXPECT_EQ(canonical.find(R"("found")"), std::string::npos) << canonical;

  // The echo makes q explicit: same result, now wrapped under ops.q.
  auto direct = httpRequest(port(), http::verb::post, "/collections/main/_search", body);
  auto viaEcho = httpRequest(port(), http::verb::post, "/collections/main/_search", canonical);
  ASSERT_EQ(200, viaEcho.result_int()) << viaEcho.body();
  expectResponse(explicitQuery(direct.body()), viaEcho.body());

  // Fixpoint: echoing the echo is byte-identical.
  auto echo2 = httpRequest(port(), http::verb::post,
                           "/collections/main/_search?explain=request", canonical);
  ASSERT_EQ(200, echo2.result_int());
  EXPECT_EQ(canonical, echo2.body());
}

TEST_F(HttpApiTest, explainRequestSkipsEnginePreparation) {
  const std::string body = R"({"query":{"match":{"unmapped_field":"value"}},"offset":-2})";
  auto echo = httpRequest(port(), http::verb::post,
      "/collections/explain_missing/_search?explain=request", body);
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  glz::generic_i64 request;
  ASSERT_FALSE(glz::read_json(request, echo.body()));
  EXPECT_EQ("explain_missing", *request["collection"].get_if<std::string>());
  EXPECT_FALSE(request.contains("request"));
  EXPECT_FALSE(request.contains("resolved_fields"));
  auto& top = request["ops"]["q"]["top_docs"];
  EXPECT_EQ("unmapped_field", *top["query"]["match"]["field"].get_if<std::string>());
  EXPECT_EQ(-2, *top["offset"].get_if<int64_t>());

  auto resolved = httpRequest(port(), http::verb::post,
      "/collections/explain_missing/_search?explain=resolved", body);
  EXPECT_EQ(404, resolved.result_int()) << resolved.body();
}

TEST_F(HttpApiTest, searchGetUrlOnly) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("u1"), "title_w", std::string("dune novel"),
            "title_s", std::string("Dune")),
    flatdoc("id", std::string("u2"), "title_w", std::string("foundation"),
            "title_s", std::string("Foundation")),
  }, UpdateMessage::COMMIT);

  auto res = httpRequest(port(), http::verb::get,
      "/collections/main/_search?query=title_w%3Adune&limit=10&fields=id%2Ctitle_s");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_NE(res.body().find(R"("id":"u1")"), std::string::npos) << res.body();
  EXPECT_NE(res.body().find(R"("title_s":"Dune")"), std::string::npos) << res.body();
  EXPECT_EQ(res.body().find(R"("id":"u2")"), std::string::npos) << res.body();
}

TEST_F(HttpApiTest, searchGetLimitOnlyMatchesAll) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("all1"), "title_w", std::string("one")),
    flatdoc("id", std::string("all2"), "title_w", std::string("two")),
  }, UpdateMessage::COMMIT);

  auto res = httpRequest(port(), http::verb::get,
      "/collections/main/_search?limit=1&fields=id&count_limit=-1");
  ASSERT_EQ(200, res.result_int()) << res.body();
  auto lines = splitLines(res.body());
  ASSERT_EQ(1u, lines.size()) << res.body();
  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, lines[0])) << lines[0];
  ASSERT_NE(nullptr, root["found"].get_if<int64_t>());
  EXPECT_EQ(2, *root["found"].get_if<int64_t>());
  auto* docs = root["docs"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, docs);
  EXPECT_EQ(1u, docs->size());
}

TEST_F(HttpApiTest, searchPostUrlOverlayWins) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("over1"), "title_w", std::string("dune"),
            "title_s", std::string("Dune")),
    flatdoc("id", std::string("over2"), "title_w", std::string("foundation"),
            "title_s", std::string("Foundation")),
  }, UpdateMessage::COMMIT);

  const std::string target =
      "/collections/main/_search?query=title_w%3Adune&limit=10&fields=id%2Ctitle_s";
  auto overlaid = httpRequest(port(), http::verb::post, target,
      R"({"query":"title_w:foundation","limit":0,"fields":["id"]})");
  auto urlOnly = httpRequest(port(), http::verb::get, target);
  ASSERT_EQ(200, overlaid.result_int()) << overlaid.body();
  expectResponse(urlOnly.body(), overlaid.body());
}

TEST_F(HttpApiTest, searchUrlOverlayPreservesSiblingOps) {
  const std::string body = R"({"ops":{
    "q":{"top_docs":{"query":"title_w:body","fields":["id"]}},
    "cats":{"field_facet":{"field":"cat_s"}}
  }})";
  auto echo = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request&query=title_w%3Aurl&fields=title_s", body);
  ASSERT_EQ(200, echo.result_int()) << echo.body();

  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, echo.body())) << echo.body();
  auto* ops = root["ops"].get_if<glz::generic_i64::object_t>();
  ASSERT_NE(nullptr, ops);
  EXPECT_TRUE(ops->contains("cats"));
  auto& td = root["ops"]["q"]["top_docs"];
  EXPECT_EQ("title_w:url", *td["query"]["expr"]["q"].get_if<std::string>());
  auto* fields = td["fields"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, fields);
  ASSERT_EQ(1u, fields->size());
  EXPECT_EQ("title_s", *(*fields)[0].get_if<std::string>());
}

TEST_F(HttpApiTest, searchUrlOverlayEchoPostbackEquivalent) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("ep1"), "title_w", std::string("dune")),
  }, UpdateMessage::COMMIT);

  const std::string target =
      "/collections/main/_search?query=title_w%3Adune&limit=4&fields=id&count_limit=-1";
  auto direct = httpRequest(port(), http::verb::get, target);
  auto echo = httpRequest(port(), http::verb::get, target + "&explain=request");
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  auto postback = httpRequest(port(), http::verb::post, "/collections/main/_search", echo.body());
  ASSERT_EQ(200, postback.result_int()) << postback.body();
  expectResponse(explicitQuery(direct.body()), postback.body());

  auto echo2 = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request", echo.body());
  ASSERT_EQ(200, echo2.result_int()) << echo2.body();
  EXPECT_EQ(echo.body(), echo2.body());
}

TEST_F(HttpApiTest, searchUrlOverlayScalarGrammars) {
  const std::string target =
      "/collections/main/_search?explain=request"
      "&request_id=url%22%5Cvalue&freshness_ms=17&time_zone=UTC&profile=true&max_parallel=1"
      "&query=title_w%3Adune&limit=bad&limit=7&offset=-2&fields=id%2Ctitle_s"
      "&sort=price_i+desc&sort=score&batch_size=5&document_format=columns"
      "&count_limit=-1&get_scores=false";
  auto echo = httpRequest(port(), http::verb::get, target);
  ASSERT_EQ(200, echo.result_int()) << echo.body();

  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, echo.body())) << echo.body();
  EXPECT_EQ("url\"\\value", *root["request_id"].get_if<std::string>());
  EXPECT_EQ(17, *root["freshness_ms"].get_if<int64_t>());
  EXPECT_EQ("UTC", *root["time_zone"].get_if<std::string>());
  EXPECT_TRUE(*root["profile"].get_if<bool>());
  EXPECT_EQ(1, *root["max_parallel"].get_if<int64_t>());
  auto& td = root["ops"]["q"]["top_docs"];
  EXPECT_EQ(7, *td["limit"].get_if<int64_t>());
  EXPECT_EQ(-2, *td["offset"].get_if<int64_t>());
  EXPECT_EQ(5, *td["batch_size"].get_if<int64_t>());
  ASSERT_NE(nullptr, td["get_scores"].get_if<bool>());
  EXPECT_FALSE(*td["get_scores"].get_if<bool>());
  EXPECT_EQ("columns", *td["document_format"].get_if<std::string>());
  EXPECT_EQ(-1, *td["count_limit"].get_if<int64_t>());
  auto* sorts = td["sort"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, sorts);
  ASSERT_EQ(2u, sorts->size());
  EXPECT_EQ("price_i", *(*sorts)[0]["expr"].get_if<std::string>());
  EXPECT_EQ("desc", *(*sorts)[0]["dir"].get_if<std::string>());
  EXPECT_EQ("score", *(*sorts)[1]["expr"].get_if<std::string>());

  auto invalid = httpRequest(port(), http::verb::get,
      "/collections/main/_search?explain=resolved&offset=-2");
  EXPECT_EQ(400, invalid.result_int());
  EXPECT_NE(std::string::npos, invalid.body().find("offset must be >= 0"));
}

TEST_F(HttpApiTest, searchUrlQueryIsJsonStringValue) {
  auto echo = httpRequest(port(), http::verb::get,
      "/collections/main/_search?explain=request&query=title_w%3Adune%22%5Cprobe");
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, echo.body())) << echo.body();
  auto& td = root["ops"]["q"]["top_docs"];
  EXPECT_EQ("title_w:dune\"\\probe", *td["query"]["expr"]["q"].get_if<std::string>());
  EXPECT_FALSE(td.contains("limit"));
}

TEST_F(HttpApiTest, searchUrlVars) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("v1"), "title_w", std::string("dune messiah")),
    flatdoc("id", std::string("v2"), "title_w", std::string("other")),
  }, UpdateMessage::COMMIT);

  // q is vars.q; the last one of a name counts and replaces the body's.
  auto echo = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request&vars.max=4&q=first&other=1&vars.q=%24max+%22&vars.max=5",
      R"({"query":"title_w:$q","vars":{"q":"body","w":2}})");
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, echo.body())) << echo.body();
  EXPECT_EQ(3u, root["vars"].size());
  EXPECT_EQ(2, *root["vars"]["w"].get_if<int64_t>());
  EXPECT_EQ("5", *root["vars"]["max"].get_if<std::string>());
  EXPECT_EQ("$max \"", *root["vars"]["q"].get_if<std::string>());
  EXPECT_FALSE(echo.body().contains("\"body\"")) << echo.body();

  auto found = httpRequest(port(), http::verb::get,
      "/collections/main/_search?query=simple_query(%24q,fields=%5Btitle_w%5D)&q=dune&fields=id");
  ASSERT_EQ(200, found.result_int()) << found.body();
  EXPECT_TRUE(found.body().contains("v1")) << found.body();
  EXPECT_FALSE(found.body().contains("v2")) << found.body();
}

TEST_F(HttpApiTest, searchUrlFieldsGrammar) {
  auto repeated = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request&fields=bad%2C%2C&fields=id%2Ctitle_s",
      R"({"fields":["body"]})");
  ASSERT_EQ(200, repeated.result_int()) << repeated.body();
  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, repeated.body())) << repeated.body();
  auto* fields = root["ops"]["q"]["top_docs"]["fields"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, fields);
  ASSERT_EQ(2u, fields->size());
  EXPECT_EQ("id", *(*fields)[0].get_if<std::string>());
  EXPECT_EQ("title_s", *(*fields)[1].get_if<std::string>());

  auto cleared = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request&fields=", R"({"fields":["body"]})");
  ASSERT_EQ(200, cleared.result_int()) << cleared.body();
  ASSERT_FALSE(glz::read_json(root, cleared.body())) << cleared.body();
  EXPECT_FALSE(root["ops"]["q"]["top_docs"].contains("fields"));

  for (std::string_view value : {"id%2C", "%2Cid", "id%2C%2Ctitle_s"}) {
    auto bad = httpRequest(port(), http::verb::get,
        "/collections/main/_search?fields=" + std::string(value));
    EXPECT_EQ(400, bad.result_int()) << bad.body();
    EXPECT_NE(bad.body().find("invalid URL parameter 'fields': empty list item"),
              std::string::npos) << bad.body();
  }
}

TEST_F(HttpApiTest, searchUrlSortGrammar) {
  auto echo = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request&sort=price_i+desc"
      "&sort=sum%28x_i%2Cy_i%29+asc",
      R"({"sort":[{"field":"old_i","dir":"asc"}]})");
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, echo.body())) << echo.body();
  auto* sorts = root["ops"]["q"]["top_docs"]["sort"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, sorts);
  ASSERT_EQ(2u, sorts->size());
  EXPECT_EQ("price_i", *(*sorts)[0]["expr"].get_if<std::string>());
  EXPECT_EQ("desc", *(*sorts)[0]["dir"].get_if<std::string>());
  EXPECT_EQ("sum(x_i,y_i)", *(*sorts)[1]["expr"].get_if<std::string>());

  auto cleared = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request&sort=",
      R"({"sort":[{"field":"old_i"}]})");
  ASSERT_EQ(200, cleared.result_int()) << cleared.body();
  ASSERT_FALSE(glz::read_json(root, cleared.body())) << cleared.body();
  EXPECT_FALSE(root["ops"]["q"]["top_docs"].contains("sort"));

  auto mixed = httpRequest(port(), http::verb::get,
      "/collections/main/_search?sort=&sort=price_i");
  EXPECT_EQ(400, mixed.result_int()) << mixed.body();
  EXPECT_NE(mixed.body().find("invalid URL parameter 'sort': empty value cannot be combined"),
            std::string::npos) << mixed.body();
}

TEST_F(HttpApiTest, searchUrlKnownValueErrorsNameParam) {
  const std::array badValues{
    std::pair{"freshness_ms", "-1"},
    std::pair{"profile", "TRUE"},
    std::pair{"max_parallel", "1x"},
    std::pair{"limit", "1.0"},
    std::pair{"offset", "9223372036854775808"},
    std::pair{"batch_size", "2147483648"},
    std::pair{"document_format", "row"},
    std::pair{"count_limit", "1x"},
    std::pair{"get_scores", "falsex"},
  };
  for (const auto& [name, value] : badValues) {
    std::string target = "/collections/main/_search?" + std::string(name) + "=" + value;
    auto bad = httpRequest(port(), http::verb::get, target);
    EXPECT_EQ(400, bad.result_int()) << name << ": " << bad.body();
    EXPECT_NE(bad.body().find("invalid URL parameter '" + std::string(name) + "':"),
              std::string::npos) << bad.body();
  }
}

TEST_F(HttpApiTest, searchUrlSemanticValidationMatchesBody) {
  auto urlZone = httpRequest(port(), http::verb::get,
      "/collections/main/_search?time_zone=Not%2FA%2FZone&limit=0");
  auto bodyZone = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"time_zone":"Not/A/Zone","limit":0})");
  EXPECT_EQ(bodyZone.result_int(), urlZone.result_int());
  expectResponse(bodyZone.body(), urlZone.body());

  auto urlParallel = httpRequest(port(), http::verb::get,
      "/collections/main/_search?max_parallel=2&limit=0");
  auto bodyParallel = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"max_parallel":2,"limit":0})");
  EXPECT_EQ(bodyParallel.result_int(), urlParallel.result_int());
  expectResponse(bodyParallel.body(), urlParallel.body());
}

TEST_F(HttpApiTest, searchUrlTopDocsQMaterializationRule) {
  for (std::string_view body : {"{}", R"({"time_zone":"UTC"})"}) {
    auto echo = httpRequest(port(), http::verb::post,
        "/collections/main/_search?explain=request&query=title_w%3Adune", std::string(body));
    ASSERT_EQ(200, echo.result_int()) << echo.body();
    EXPECT_NE(echo.body().find(R"("q":{"top_docs")"), std::string::npos) << echo.body();
  }

  const std::string missingQ = R"({"ops":{"cats":{"field_facet":{"field":"cat_s"}}}})";
  auto bad = httpRequest(port(), http::verb::post,
      "/collections/main/_search?limit=2", missingQ);
  EXPECT_EQ(400, bad.result_int()) << bad.body();
  EXPECT_NE(bad.body().find(
      "URL TopDocs parameters target ops.q, but the request body has no top_docs op named 'q'"),
      std::string::npos) << bad.body();

  auto wrongQ = httpRequest(port(), http::verb::post,
      "/collections/main/_search?fields=id",
      R"({"ops":{"q":{"field_facet":{"field":"cat_s"}}}})");
  EXPECT_EQ(400, wrongQ.result_int()) << wrongQ.body();

  auto lastQTopDocs = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request&limit=2",
      R"({"ops":{"q":{"field_facet":{"field":"cat_s"}},"q":{"top_docs":{"limit":1}}}})");
  EXPECT_EQ(200, lastQTopDocs.result_int()) << lastQTopDocs.body();
  auto lastQFacet = httpRequest(port(), http::verb::post,
      "/collections/main/_search?limit=2",
      R"({"ops":{"q":{"top_docs":{"limit":1}},"q":{"field_facet":{"field":"cat_s"}}}})");
  EXPECT_EQ(400, lastQFacet.result_int()) << lastQFacet.body();

  auto requestOnly = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request&time_zone=UTC", missingQ);
  EXPECT_EQ(200, requestOnly.result_int()) << requestOnly.body();
}

TEST_F(HttpApiTest, searchMethodPolicy) {
  auto head = httpRequest(port(), http::verb::head, "/collections/main/_search");
  EXPECT_EQ(405, head.result_int());
  EXPECT_EQ("GET, POST", head[http::field::allow]);

  auto getBody = httpRequest(port(), http::verb::get, "/collections/main/_search", "{}");
  EXPECT_EQ(400, getBody.result_int()) << getBody.body();
  EXPECT_NE(getBody.body().find("GET _search does not accept a request body; use POST"),
            std::string::npos) << getBody.body();

  auto emptyPost = httpRequest(port(), http::verb::post,
      "/collections/main/_search?limit=0");
  EXPECT_EQ(200, emptyPost.result_int()) << emptyPost.body();
}

// URL-parameter policy: unknown parameters are accepted and ignored (the URL is
// an open channel - correlation ids, middleware); recognized keys enforce values.
TEST_F(HttpApiTest, urlParamPolicy) {
  // bad value on a RECOGNIZED key is an author error
  auto bad = httpRequest(port(), http::verb::post, "/collections/main/_search?explain=foo",
                         R"({"limit":1})");
  EXPECT_EQ(400, bad.result_int());
  EXPECT_NE(bad.body().find(R"("error")"), std::string::npos) << bad.body();

  // unknown params (e.g. a correlation id) pass through; the query executes
  auto unknown = httpRequest(port(), http::verb::post,
                             "/collections/main/_search?trace_id=abc-123&_=17",
                             R"({"limit":1})");
  EXPECT_EQ(200, unknown.result_int()) << unknown.body();

  // unknown params compose with explain (last-wins on repeats)
  auto both = httpRequest(port(), http::verb::post,
                          "/collections/main/_search?trace_id=x&explain=request",
                          R"({"limit":1})");
  EXPECT_EQ(200, both.result_int()) << both.body();
  EXPECT_NE(both.body().find(R"("ops")"), std::string::npos) << both.body();

  auto malformed = httpRequest(port(), http::verb::post,
                               "/collections/main/_search?explain=request", "{not json");
  EXPECT_EQ(400, malformed.result_int());
  EXPECT_NE(malformed.body().find(R"("error")"), std::string::npos) << malformed.body();

  // health ignores params entirely
  auto health = httpRequest(port(), http::verb::get, "/health?explain=request&x=1");
  EXPECT_EQ(200, health.result_int());
}

TEST_F(HttpApiTest, fieldVariantProjectionKeepsLogicalDiscoveryAndExactKeys) {
  SchemaBuilder b;
  auto& author = b.field("author");
  author.type = api::FieldDef::FieldClass::TEXT;
  auto& s = b.variant(author, "s");
  s.type = api::FieldDef::FieldClass::STRING;
  b.normalizer(s, {"nfkc_cf"});
  author.defaults.emplace().value = "s";
  b.set(helper.collection());
  ASSERT_TRUE(helper.indexAll(std::array{
    flatdoc("id", "a", "author", "Le Guin"),
    flatdoc("id", "b", "author", "LE GUIN")
  }, UpdateMessage::COMMIT).success);

  HttpReq discovered(port());
  discovered.matchQuery("author__s", "le guin").batchSize(1).execute();
  ASSERT_EQ(200, discovered.status()) << discovered.rawResponse();
  EXPECT_CONTAINS_DOC(discovered.getDocs(), flatdoc("id", "a", "author", "Le Guin"));
  EXPECT_CONTAINS_DOC(discovered.getDocs(), flatdoc("id", "b", "author", "LE GUIN"));
  EXPECT_EQ(std::string::npos, discovered.rawResponse().find("author__"));

  HttpReq selected(port());
  selected.matchQuery("author__s", "le guin").batchSize(1)
      .fields({"*", "author", "author__s", "author__self", "author"}).execute();
  ASSERT_EQ(200, selected.status()) << selected.rawResponse();
  EXPECT_GE(selected.lineCount(), 2u);
  EXPECT_CONTAINS_DOC(selected.getDocs(), flatdoc("id", "a", "author", "Le Guin",
      "author__s", "le guin", "author__self", "Le Guin"));
  EXPECT_CONTAINS_DOC(selected.getDocs(), flatdoc("id", "b", "author", "LE GUIN",
      "author__s", "le guin", "author__self", "LE GUIN"));
  EXPECT_EQ(std::string::npos, selected.rawResponse().find("\"columns\""));

  HttpReq derived(port());
  derived.matchQuery("author__s", "le guin").fields({"id", "author__*"}).execute();
  ASSERT_EQ(200, derived.status()) << derived.rawResponse();
  EXPECT_CONTAINS_DOC(derived.getDocs(), flatdoc("id", "a", "author__s", "le guin"));
  EXPECT_CONTAINS_DOC(derived.getDocs(), flatdoc("id", "b", "author__s", "le guin"));
}

// A string field containing JSON-significant characters round-trips through the
// renderer's escaping and back via the glaze parse in HttpReq.
TEST_F(HttpApiTest, stringEscaping) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("e1"), "title_w", std::string("findme"),
            "title_s", std::string("a\"b\nc\\d")),
  }, UpdateMessage::COMMIT);

  HttpReq hreq(port());
  hreq.matchQuery("title_w", "findme").fields({"id", "title_s"}).execute();
  ASSERT_EQ(200, hreq.status());

  // Escaping actually happened on the wire...
  EXPECT_NE(hreq.rawResponse().find(R"(\")"), std::string::npos) << hreq.rawResponse();
  EXPECT_NE(hreq.rawResponse().find(R"(\n)"), std::string::npos) << hreq.rawResponse();
  // ...and the value survives a full round-trip.
  auto docs = hreq.getDocs();
  ASSERT_EQ(1u, docs.size());
  const auto* v = find(docs[0], "title_s");
  ASSERT_NE(v, nullptr);
  EXPECT_EQ(std::string("a\"b\nc\\d"), std::get<std::string>(*v));
}

// A multi-valued field present on one doc and absent on another: the present
// doc renders an array, the absent doc omits the key entirely (rows format).
TEST_F(HttpApiTest, multiValuedMissingOmitsKey) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("m1"), "title_w", std::string("multi"),
            "tags_ss", std::vector<std::string>{"x", "y"}),
    flatdoc("id", std::string("m2"), "title_w", std::string("multi")),  // no tags_ss
  }, UpdateMessage::COMMIT);

  HttpReq hreq(port());
  hreq.matchQuery("title_w", "multi").fields({"id", "tags_ss"}).execute();
  ASSERT_EQ(200, hreq.status());

  EXPECT_NE(hreq.rawResponse().find(R"("tags_ss":[)"), std::string::npos) << hreq.rawResponse();
  EXPECT_EQ(hreq.rawResponse().find(R"("tags_ss":null)"), std::string::npos) << hreq.rawResponse();
}

// document_format parses from JSON ("columns") and overrides the HTTP rows
// default: columnar cells keep null placeholders for missing slots.
TEST_F(HttpApiTest, explicitColumnsFormatOverHttp) {
  helper.indexAll(std::array{
    flatdoc("id", std::string("c1"), "title_w", std::string("col fmt"),
            "year_i", (int64_t)2001),
    flatdoc("id", std::string("c2"), "title_w", std::string("col fmt")),
  }, UpdateMessage::COMMIT);

  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"match":{"title_w":"col"}},"fields":["id","year_i"],"document_format":"columns"})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_NE(res.body().find(R"("year_i":2001)"), std::string::npos) << res.body();
  EXPECT_NE(res.body().find(R"("year_i":null)"), std::string::npos) << res.body();
}

// limit > one batch forces the engine to call reply() multiple times, exercising
// the per-connection write queue (multiple NDJSON lines on one connection).
TEST_F(HttpApiTest, streamingMultipleBatches) {
  std::vector<Doc> docs;
  for (int i = 0; i < 250; i++) {
    docs.push_back(flatdoc("id", std::string("d") + std::to_string(i),
                           "title_w", std::string("apple")));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);

  HttpReq hreq(port());
  hreq.matchQuery("title_w", "apple").fields({"id"})
      .limit(250).batchSize(50).withStats().execute();

  EXPECT_EQ(200, hreq.status());
  EXPECT_EQ((int64_t)250, hreq.found());
  EXPECT_EQ(250u, hreq.ids().size());
  EXPECT_GT(hreq.lineCount(), 1u) << "expected multiple NDJSON batches";
}

// Shut the server down while a client connection is open and a (potentially
// streaming) query is in flight, without the client reading the response.  The
// graceful-drain path must release the request arena and return without hanging
// or use-after-free (validated under ASan).
// ---- /_schema ---------------------------------------------------------------

TEST_F(HttpApiTest, schemaGetDefault) {
  auto res = httpRequest(port(), http::verb::get, "/collections/main/_schema");
  ASSERT_EQ(200, res.result_int()) << res.body();
  // The default schema: reserved fields + suffix templates, pretty-printed.
  EXPECT_NE(res.body().find("\"fields\""), std::string::npos);
  EXPECT_NE(res.body().find("\"templates\""), std::string::npos);
  EXPECT_NE(res.body().find("\"id\""), std::string::npos);
  EXPECT_NE(res.body().find("\"_t\""), std::string::npos);
  EXPECT_NE(res.body().find("\"type\": \"text\""), std::string::npos) << "pretty + lowercase";
  EXPECT_NE(res.body().find('\n'), std::string::npos) << "schema responses are pretty-printed";
}

TEST_F(HttpApiTest, schemaSetGetRoundTrip) {
  const std::string schema = R"({
    "fields": {
      "title": {"type": "text", "stored": true,
                "analyzer": {"tokenizer": "unicode_word", "filters": ["nfkc_cf", "fold"]}},
      "year":  {"type": "int", "index": "range"},
      "vec":   {"type": "vector", "dims": 4, "metric": "cosine"}
    }
  })";
  auto set = httpRequest(port(), http::verb::post, "/collections/main/_schema", schema);
  ASSERT_EQ(200, set.result_int()) << set.body();
  EXPECT_NE(set.body().find("\"title\""), std::string::npos);
  EXPECT_NE(set.body().find("\"metric\": \"cosine\""), std::string::npos);

  auto get = httpRequest(port(), http::verb::get, "/collections/main/_schema");
  ASSERT_EQ(200, get.result_int());
  glz::generic written, fetched;
  ASSERT_FALSE(glz::read_json(written, set.body()));
  ASSERT_FALSE(glz::read_json(fetched, get.body()));
  EXPECT_EQ(glz::write_json(written["schema"]).value(), glz::write_json(fetched).value());
  EXPECT_FALSE(written["commit"].get<std::string>().empty());

  // Echo doctrine: GET output is a valid write body, and posting it back is a
  // no-op under BOTH modes (set of identical defs is identity).
  auto setBack = httpRequest(port(), http::verb::post, "/collections/main/_schema", get.body());
  ASSERT_EQ(200, setBack.result_int()) << setBack.body();
  ASSERT_FALSE(glz::read_json(written, setBack.body()));
  EXPECT_EQ(glz::write_json(written["schema"]).value(), glz::write_json(fetched).value());
  auto replaceBack = httpRequest(port(), http::verb::post,
                                 "/collections/main/_schema?mode=replace_all", get.body());
  ASSERT_EQ(200, replaceBack.result_int()) << replaceBack.body();
  ASSERT_FALSE(glz::read_json(written, replaceBack.body()));
  EXPECT_EQ(glz::write_json(written["schema"]).value(), glz::write_json(fetched).value());
}

TEST_F(HttpApiTest, schemaSynonymViewsAndExpectedGeneration) {
  auto resolved = [&] {
    return httpRequest(port(), http::verb::get, "/collections/main/_schema?view=resolved");
  };
  auto before = resolved();
  ASSERT_EQ(200, before.result_int()) << before.body();
  glz::generic_sorted_u64 view;
  ASSERT_FALSE(glz::read_json(view, before.body()));
  auto path = std::format("/collections/main/_schema?expected_generation={}", view["generation"].get<uint64_t>());
  auto response = httpRequest(port(), http::verb::post, path,
      R"({"synonyms":{"products":[["couch","sofa"],{"from":"hp","to":["hewlett packard"],"weight":0.5}],"empty":[]}})");
  ASSERT_EQ(200, response.result_int()) << response.body();
  auto stale = httpRequest(port(), http::verb::post, path, R"({"synonyms":{"products":[]}})");
  EXPECT_EQ(409, stale.result_int()) << stale.body();
  EXPECT_NE(std::string::npos, stale.body().find("schema_generation_conflict"));
  auto malformed = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"synonyms":{"products":[["couch","sofa"],{"from":42,"to":"sofa"}]}})");
  EXPECT_EQ(400, malformed.result_int()) << malformed.body();
  auto get = httpRequest(port(), http::verb::get, "/collections/main/_schema");
  ASSERT_EQ(200, get.result_int()) << get.body();
  auto effective = resolved();
  ASSERT_EQ(200, effective.result_int()) << effective.body();
  glz::generic_sorted_u64 authored, written;
  ASSERT_FALSE(glz::read_json(authored, get.body()));
  ASSERT_FALSE(glz::read_json(written, response.body()));
  ASSERT_FALSE(glz::read_json(view, effective.body()));
  EXPECT_FALSE(authored.contains("generation"));
  EXPECT_EQ(view["generation"].get<uint64_t>(), written["generation"].get<uint64_t>());
  EXPECT_EQ(glz::write_json(authored["synonyms"]).value(), glz::write_json(view["synonyms"]).value());
  EXPECT_EQ(2u, authored["synonyms"]["products"].get<glz::generic_sorted_u64::array_t>().size());
  EXPECT_TRUE(authored["synonyms"]["empty"].get<glz::generic_sorted_u64::array_t>().empty());
}

TEST_F(HttpApiTest, namedSearchSettingsOnTheWire) {
  auto written = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"stored_resources":{"_source_":{}},"search_settings":{
        "shop":{"query":{"instant_query":{"fields":["title_w"],"prefix":false}},"fields":["id"],"get_scores":true},
        "facets":{"ops":{"brand":{"field_facet":{"field":"brand_s"}}}},
        "columns":{"fields":["id"],"document_format":"columns"},
        "source":{"fields":["_source_"]}}})");
  ASSERT_EQ(200, written.result_int()) << written.body();
  for (const char* path : {"/collections/main/_schema", "/collections/main/_schema?view=resolved"}) {
    auto get = httpRequest(port(), http::verb::get, path);
    ASSERT_EQ(200, get.result_int()) << get.body();
    glz::generic_sorted_u64 schema;
    ASSERT_FALSE(glz::read_json(schema, get.body()));
    EXPECT_TRUE(schema["search_settings"]["shop"]["query"].contains("instant_query"));
  }
  auto indexed = httpRequest(port(), http::verb::post, "/collections/main/_update?commit=true",
      R"({"docs":[{"id":"a","title_w":"red chair","brand_s":"one"},{"id":"b","title_w":"blue couch","brand_s":"two"}]})");
  ASSERT_EQ(200, indexed.result_int()) << indexed.body();

  constexpr auto body = R"({"settings":"shop","query":{"instant_query":{"q":"red"}},"get_scores":false})";
  auto shortForm = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs", body);
  ASSERT_EQ(200, shortForm.result_int()) << shortForm.body();
  EXPECT_EQ(R"({"id":"a"})" "\n", shortForm.body());

  auto url = httpRequest(port(), http::verb::get, "/collections/main/_search?settings=shop&query=id:a&format=docs");
  ASSERT_EQ(200, url.result_int()) << url.body();
  EXPECT_TRUE(url.body().contains(R"("id":"a")"));
  EXPECT_FALSE(url.body().contains(R"("id":"b")"));

  auto authored = httpRequest(port(), http::verb::post, "/collections/main/_search?explain=request", body);
  ASSERT_EQ(200, authored.result_int()) << authored.body();
  EXPECT_TRUE(authored.body().contains(R"("settings":"shop")"));
  auto resolved = httpRequest(port(), http::verb::post, "/collections/main/_search?explain=resolved",
      R"({"settings":"shop","query":{"instant_query":{"q":"red"}},"unset":["/get_scores"]})");
  ASSERT_EQ(200, resolved.result_int()) << resolved.body();
  glz::generic_sorted_u64 explained;
  ASSERT_FALSE(glz::read_json(explained, resolved.body()));
  auto& list = explained["request"]["ops"]["q"]["top_docs"];
  EXPECT_FALSE(list.contains("settings"));
  EXPECT_FALSE(list.contains("unset"));
  EXPECT_FALSE(list.contains("get_scores"));
  EXPECT_TRUE(list["query"]["instant_query"].contains("fields"));
  auto replay = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs",
      glz::write_json(explained["request"]).value());
  ASSERT_EQ(200, replay.result_int()) << replay.body();
  EXPECT_EQ(shortForm.body(), replay.body());

  auto facets = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs",
      R"({"settings":"facets"})");
  EXPECT_EQ(400, facets.result_int()) << facets.body();
  EXPECT_TRUE(facets.body().contains("format=docs does not support nested ops"));

  EXPECT_TRUE(facets.body().contains(" (with settings 'facets')"));
  auto columns = httpRequest(port(), http::verb::get, "/collections/main/_search?format=docs&settings=columns");
  EXPECT_EQ(400, columns.result_int()) << columns.body();
  auto defaultFormat = httpRequest(port(), http::verb::get,
      "/collections/main/_search?format=docs&settings=columns&document_format=default&query=id:a");
  ASSERT_EQ(200, defaultFormat.result_int()) << defaultFormat.body();
  EXPECT_EQ(R"({"id":"a"})" "\n", defaultFormat.body());

  auto source = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs&source=true",
      R"({"settings":"source","query":"id:a"})");
  ASSERT_EQ(200, source.result_int()) << source.body();
  EXPECT_TRUE(source.body().contains("red chair")) << source.body();
}

TEST_F(HttpApiTest, schemaBodiesRetainVariantDefaultsAcrossAsyncDispatch) {
  // Both collection creation and schema POST enqueue a non-owning SchemaDef.
  // Its optional string views must survive destruction of the Beast request.
  const std::string schema = R"({"fields":{"author":{
    "type":"string","stored":true,"stored_resource":"_stored_http_schema_",
    "variants":{"words_for_search":"text",
                "folded_for_value":{"type":"string","normalizer":["nfkc_cf"]}},
    "defaults":{"search":"words_for_search","value":"folded_for_value"}
  }},"stored_resources":{"_stored_http_schema_":{}}})";
  auto created = httpRequest(port(), http::verb::post, "/collections/_create",
      R"({"name":"http_schema_body","schema":)" + schema + "}");
  ASSERT_EQ(200, created.result_int()) << created.body();
  for (bool post : {false, true}) {
    if (post) {
      auto set = httpRequest(port(), http::verb::post, "/collections/http_schema_body/_schema", schema);
      ASSERT_EQ(200, set.result_int()) << set.body();
    }
    auto get = httpRequest(port(), http::verb::get, "/collections/http_schema_body/_schema");
    ASSERT_EQ(200, get.result_int()) << get.body();
    glz::generic_i64 json;
    ASSERT_FALSE(glz::read_json(json, get.body()));
    auto& author = json["fields"]["author"];
    EXPECT_EQ("words_for_search", author["defaults"]["search"].get<std::string>());
    EXPECT_EQ("folded_for_value", author["defaults"]["value"].get<std::string>());
    EXPECT_EQ("_stored_http_schema_", author["stored_resource"].get<std::string>());
    EXPECT_EQ("text", author["variants"]["words_for_search"]["type"].get<std::string>());
    EXPECT_EQ("string", author["variants"]["folded_for_value"]["type"].get<std::string>());
  }
  auto update = httpRequest(port(), http::verb::post, "/collections/http_schema_body/_update",
      R"({"docs":[{"id":"a","author":"Le Guin"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto query = httpRequest(port(), http::verb::post,
      "/collections/http_schema_body/_search?fields=id",
      R"({"max_parallel":1,"query":"author:Guin AND author:=\"LE GUIN\""})");
  ASSERT_EQ(200, query.result_int()) << query.body();
  EXPECT_NE(std::string::npos, query.body().find(R"("id":"a")")) << query.body();
  auto deleted = httpRequest(port(), http::verb::post, "/collections/_delete", R"({"name":"http_schema_body"})");
  EXPECT_EQ(200, deleted.result_int()) << deleted.body();
}

TEST_F(HttpApiTest, schemaSetAndReplaceAllModes) {
  auto seed = httpRequest(port(), http::verb::post, "/collections/main/_schema",
                          R"({"fields": {"title": {"type": "text"}}})");
  ASSERT_EQ(200, seed.result_int()) << seed.body();

  // Default mode=set: sets the named definitions, keeps title.
  auto post = httpRequest(port(), http::verb::post, "/collections/main/_schema",
                          R"({"fields": {"published": {"type": "date", "index": "range"}}})");
  ASSERT_EQ(200, post.result_int()) << post.body();
  EXPECT_NE(post.body().find("\"published\""), std::string::npos);
  EXPECT_NE(post.body().find("\"title\""), std::string::npos);

  // set on an EXISTING name replaces that WHOLE definition (not a property merge).
  auto redefine = httpRequest(port(), http::verb::post, "/collections/main/_schema",
                              R"({"fields": {"published": {"type": "date"}}})");
  ASSERT_EQ(200, redefine.result_int()) << redefine.body();
  // Only published's own definition: the geo suffix templates are range-indexed.
  size_t published = redefine.body().find("\"published\"");
  ASSERT_NE(std::string::npos, published) << redefine.body();
  std::string definition = redefine.body().substr(
      published, redefine.body().find('}', published) - published);
  EXPECT_EQ(definition.find("\"index\""), std::string::npos)
      << "whole-definition set dropped the old index property: " << redefine.body();

  // mode=replace_all: title/published gone, reserved fields materialized.
  auto replace = httpRequest(port(), http::verb::post,
                             "/collections/main/_schema?mode=replace_all",
                             R"({"fields": {"price": "int"}})");
  ASSERT_EQ(200, replace.result_int()) << replace.body();
  EXPECT_EQ(replace.body().find("\"title\""), std::string::npos);
  EXPECT_EQ(replace.body().find("\"published\""), std::string::npos);
  EXPECT_NE(replace.body().find("\"price\""), std::string::npos);
  EXPECT_NE(replace.body().find("\"id\""), std::string::npos);
  EXPECT_NE(replace.body().find("\"_version_\""), std::string::npos);
  // The string shorthand reads as {"type": "int"} and writes canonically.
  EXPECT_NE(replace.body().find("\"type\": \"int\""), std::string::npos);

  // Unknown mode: 400 naming the valid modes.
  auto badMode = httpRequest(port(), http::verb::post,
                             "/collections/main/_schema?mode=merge",
                             R"({"fields": {"x": "int"}})");
  EXPECT_EQ(400, badMode.result_int());
  EXPECT_NE(badMode.body().find("valid: set, replace_all"), std::string::npos) << badMode.body();
}

TEST_F(HttpApiTest, schemaErrorsAreTeaching) {
  // Unknown analyzer component: 400 naming the valid set.
  auto badTok = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"fields": {"t": {"type": "text", "analyzer": {"tokenizer": "standard"}}}})");
  EXPECT_EQ(400, badTok.result_int());
  EXPECT_NE(badTok.body().find("unknown tokenizer 'standard'"), std::string::npos) << badTok.body();
  EXPECT_NE(badTok.body().find("whitespace"), std::string::npos) << "lists valid tokenizers";

  // Parameters on a component that takes none: 400 naming the offending key.
  auto badParam = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"fields": {"t": {"type": "text",
          "analyzer": {"filters": [{"name": "lowercase", "params": {"lang": "en"}}]}}}})");
  EXPECT_EQ(400, badParam.result_int());
  EXPECT_NE(badParam.body().find("filter 'lowercase' takes no parameters (got: lang)"), std::string::npos)
      << badParam.body();

  // Unknown FieldDef key: strict dialect, 400.
  auto badKey = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"fields": {"x": {"typ": "int"}}})");
  EXPECT_EQ(400, badKey.result_int());

  // Unknown type name: 400 (enum names are lowercase, exact).
  auto badType = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"fields": {"x": {"type": "INT"}}})");
  EXPECT_EQ(400, badType.result_int());

  // id redefined incompatibly: 400 with a reserved-field message.
  auto badId = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"fields": {"id": {"type": "string"}}})");
  EXPECT_EQ(400, badId.result_int());
  EXPECT_NE(badId.body().find("reserved field 'id'"), std::string::npos) << badId.body();

  // Bare-integer enum values are rejected at parse over JSON (positioned
  // error); the engine-level range check (SchemaTest.unknownEnumValuesRejected)
  // guards the binary/gRPC path where integers do decode.
  auto badEnum = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"fields": {"v": {"type": "vector", "metric": 99}}})");
  EXPECT_EQ(400, badEnum.result_int());
  EXPECT_NE(badEnum.body().find("metric"), std::string::npos) << badEnum.body();
}

TEST_F(HttpApiTest, schemaGetMissingCollectionIs404) {
  auto res = httpRequest(port(), http::verb::get, "/collections/never_created/_schema");
  EXPECT_EQ(404, res.result_int());
  EXPECT_NE(res.body().find("\"error\""), std::string::npos);
}

TEST_F(HttpApiTest, schemaMethodNotAllowed) {
  // The verb carries no schema semantics: writes are POST + ?mode=..., and the
  // 405 teaches that spelling.
  for (auto verb : {http::verb::put, http::verb::patch}) {
    auto res = httpRequest(port(), verb, "/collections/main/_schema",
                           R"({"fields": {}})");
    EXPECT_EQ(405, res.result_int());
    EXPECT_EQ("GET, POST", res[http::field::allow]);
    EXPECT_NE(res.body().find("mode=replace_all"), std::string::npos) << res.body();
  }
}

TEST_F(HttpApiTest, schemaDrivesIndexingEndToEnd) {
  // Install a schema over HTTP, index through it, and query through it: the
  // whole loop on one connection surface.
  auto set = httpRequest(port(), http::verb::post, "/collections/main/_schema", R"({
    "fields": {
      "title": {"type": "text", "analyzer": {"tokenizer": "whitespace", "filters": ["lowercase"]}},
      "year":  {"type": "int", "index": "range"}
    }
  })");
  ASSERT_EQ(200, set.result_int()) << set.body();

  auto update = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"1","title":"DUNE rising","year":1965},
                  {"id":"2","title":"other book","year":2001}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  // lowercase filter applied at index time -> query for "dune" matches "DUNE".
  auto q = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"match":{"title":"dune"}},"fields":["id"]})");
  ASSERT_EQ(200, q.result_int()) << q.body();
  EXPECT_NE(q.body().find(R"("id":"1")"), std::string::npos) << q.body();
  EXPECT_EQ(q.body().find(R"("id":"2")"), std::string::npos) << q.body();

  // Range index installed via the schema answers a range query.
  auto range = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":"year:[1900 TO 1970]","fields":["id"]})");
  ASSERT_EQ(200, range.result_int()) << range.body();
  EXPECT_NE(range.body().find(R"("id":"1")"), std::string::npos) << range.body();
  EXPECT_EQ(range.body().find(R"("id":"2")"), std::string::npos) << range.body();
}

TEST_F(HttpApiTest, shutdownDuringInflightRequest) {
  std::vector<Doc> docs;
  for (int i = 0; i < 250; i++) {
    docs.push_back(flatdoc("id", std::string("s") + std::to_string(i),
                           "title_w", std::string("banana")));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);

  net::io_context cioc;
  tcp::socket sock(cioc);
  tcp::resolver resolver(cioc);
  net::connect(sock, resolver.resolve("127.0.0.1", std::to_string(port())));

  http::request<http::string_body> req(http::verb::post, "/collections/main/_search", 11);
  req.set(http::field::host, "127.0.0.1");
  req.set(http::field::content_type, "application/json");
  req.body() = R"({"query":{"match":{"title_w":"banana"}},"limit":250,"batch_size":50,"fields":["id"]})";
  req.prepare_payload();
  http::write(sock, req);

  // Tear down without reading the response.
  server->shutdown();
  server.reset();
  SUCCEED();  // reaching here means the drain completed without hanging

  beast::error_code ec;
  sock.shutdown(tcp::socket::shutdown_both, ec);
}

TEST_F(HttpApiTest, shutdownDrainsWorkAcrossIoShards) {
  LuxirConfig config;
  config.ingest.stream_batch_docs = 1;
  config.ingest.max_inflight_batches = 8;
  LuxirNode node(config);
  HttpServer localServer(node, 4, 0, 4096);
  localServer.start();

  std::string payload(8 * 1024, 'z');
  std::string seed = R"({"docs":[)";
  for (int i = 0; i < 256; i++) {
    if (i != 0) seed += ',';
    seed += R"({"id":"shutdown-)" + std::to_string(i) +
        R"(","title_w":"shardshutdown","blob_sc":")" + payload + R"("})";
  }
  seed += R"(],"commit":{}})";
  auto update = httpRequest(localServer.getPort(), http::verb::post,
      "/collections/shutdown_shards/_update", std::move(seed));
  ASSERT_EQ(200, update.result_int()) << update.body();

  net::io_context clientIoc;
  tcp::resolver resolver(clientIoc);
  auto endpoint = resolver.resolve("127.0.0.1", std::to_string(localServer.getPort()));
  std::vector<std::unique_ptr<beast::tcp_stream>> connections;
  for (int i = 0; i < 4; i++) {
    auto connection = std::make_unique<beast::tcp_stream>(clientIoc);
    connection->connect(endpoint);
    connections.push_back(std::move(connection));
  }

  for (int i = 0; i < 2; i++) {
    http::request<http::string_body> request{
        http::verb::post, "/collections/shutdown_shards/_search", 11};
    request.set(http::field::host, "127.0.0.1");
    request.set(http::field::content_type, "application/json");
    request.keep_alive(true);
    request.body() =
        R"({"query":{"all":true},"max_parallel":0,"limit":256,"batch_size":16,"fields":["id","blob_sc"]})";
    request.prepare_payload();
    http::write(*connections[i], request);
  }

  for (int i = 2; i < 4; i++) {
    std::string body;
    for (int doc = 0; doc < 64; doc++) {
      body += R"({"id":"shutdown-stream-)" + std::to_string(i) + '-' +
          std::to_string(doc) + R"(","title_w":"shardshutdown","blob_sc":")" +
          payload + R"("})" "\n";
    }
    http::request<http::string_body> request{
        http::verb::post, "/collections/shutdown_stream/_update", 11};
    request.set(http::field::host, "127.0.0.1");
    request.set(http::field::content_type, "application/x-ndjson");
    request.keep_alive(false);
    request.body() = std::move(body);
    request.prepare_payload();
    http::write(*connections[i], request);
  }

  EXPECT_NO_THROW(localServer.shutdown());

  for (auto& connection : connections) {
    beast::error_code ec;
    connection->socket().shutdown(tcp::socket::shutdown_both, ec);
    connection->socket().close(ec);
  }
}

// ?format=docs: every line is a bare document - no envelope, no batching
// visible on the wire regardless of batch_size.
TEST_F(HttpApiTest, docsFormatIsPureDocLines) {
  LuxirTest::clearCollection("http_docs");
  CollectionHelper ch("http_docs");
  for (int i = 0; i < 5; i++) {
    auto commit = i == 4 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT;
    ch.index(flatdoc("id", "d" + std::to_string(i)), commit);
  }

  auto res = httpRequest(port(), http::verb::post, "/collections/http_docs/_search?format=docs",
      R"({"query":{"all":true},"limit":-1,"batch_size":2,"fields":["id"]})");
  ASSERT_EQ(200, res.result_int()) << res.body();

  auto lines = splitLines(res.body());
  ASSERT_EQ(5u, lines.size()) << res.body();
  std::set<std::string> ids;
  for (auto& line : lines) {
    EXPECT_EQ(std::string::npos, line.find("\"docs\"")) << line;  // no envelope
    EXPECT_EQ(std::string::npos, line.find("\"more\"")) << line;
    glz::generic_i64 doc;
    ASSERT_FALSE(glz::read_json(doc, line)) << line;
    ids.insert(*doc["id"].get_if<std::string>());
  }
  EXPECT_EQ(std::set<std::string>({"d0", "d1", "d2", "d3", "d4"}), ids);
}

// The docs format is also selectable in the request body (full form,
// request-level response_format) for clients that cannot set URL params.
TEST_F(HttpApiTest, docsFormatSelectableInBody) {
  LuxirTest::clearCollection("http_docs_body");
  CollectionHelper ch("http_docs_body");
  ch.index(flatdoc("id", std::string("b1")), UpdateMessage::COMMIT);

  auto res = httpRequest(port(), http::verb::post, "/collections/http_docs_body/_search",
      R"({"ops":{"q":{"top_docs":{"query":{"all":true},"fields":["id"]}}},"response_format":"docs"})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_EQ(R"({"id":"b1"})" "\n", res.body());
}

// count_limit puts the count in a _header_ meta record on the first line;
// without it the body is pure documents.
TEST_F(HttpApiTest, docsFormatHeaderCarriesFound) {
  LuxirTest::clearCollection("http_docs_hdr");
  CollectionHelper ch("http_docs_hdr");
  ch.index(flatdoc("id", std::string("h1")), UpdateMessage::NO_COMMIT);
  ch.index(flatdoc("id", std::string("h2")), UpdateMessage::COMMIT);

  auto res = httpRequest(port(), http::verb::post, "/collections/http_docs_hdr/_search?format=docs",
      R"({"query":{"all":true},"limit":-1,"count_limit":-1,"fields":["id"]})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  auto lines = splitLines(res.body());
  ASSERT_EQ(3u, lines.size()) << res.body();
  EXPECT_EQ(R"({"_header_":{"found":2}})", lines[0]);
  EXPECT_EQ(std::string::npos, res.body().find("_header_", lines[0].size())) << res.body();

  auto pure = httpRequest(port(), http::verb::post, "/collections/http_docs_hdr/_search?format=docs",
      R"({"query":{"all":true},"limit":-1,"fields":["id"]})");
  EXPECT_EQ(std::string::npos, pure.body().find("_header_")) << pure.body();
  EXPECT_EQ(2u, splitLines(pure.body()).size());
}

// The docs format rejects requests whose response would need an envelope.
TEST_F(HttpApiTest, docsFormatValidation) {
  auto facet = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs",
      R"({"ops":{"cats":{"field_facet":{"field":"http_facet_s"}}}})");
  EXPECT_EQ(400, facet.result_int()) << facet.body();

  auto columns = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs",
      R"({"query":{"all":true},"document_format":"columns","fields":["id"]})");
  EXPECT_EQ(400, columns.result_int()) << columns.body();
  EXPECT_NE(std::string::npos, columns.body().find("format=docs")) << columns.body();

  auto adaptive = httpRequest(port(), http::verb::post,
      "/collections/main/_search?format=docs&document_format=adaptive",
      R"({"query":{"all":true},"fields":["id"]})");
  EXPECT_EQ(400, adaptive.result_int()) << adaptive.body();
  EXPECT_NE(std::string::npos, adaptive.body().find("ADAPTIVE")) << adaptive.body();

  auto unknown = httpRequest(port(), http::verb::post, "/collections/main/_search?format=lines",
      R"({"query":{"all":true}})");
  EXPECT_EQ(400, unknown.result_int()) << unknown.body();
}

// document_format=adaptive answers with envelopes whose merged documents
// carry sparse fields from docs and dense ones from columns.
TEST_F(HttpApiTest, adaptiveFormat) {
  LuxirTest::clearCollection("http_adaptive");
  CollectionHelper ch("http_adaptive");
  std::vector<Doc> docs{flatdoc("id", "a0", "year_i", (int64_t)2000, "rare_s", "x")};
  for (int i = 1; i < 20; i++) {
    docs.push_back(flatdoc("id", "a" + std::to_string(i), "year_i", (int64_t)(2000 + i)));
  }
  ASSERT_TRUE(ch.indexAll(std::span<const Doc>(docs), UpdateMessage::COMMIT).success);

  auto res = httpRequest(port(), http::verb::post, "/collections/http_adaptive/_search",
      R"({"query":{"all":true},"limit":-1,"fields":["id","year_i","rare_s"],"document_format":"adaptive"})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  size_t rows = 0, withRare = 0;
  for (const auto& line : splitLines(res.body())) {
    glz::generic_i64 body;
    ASSERT_FALSE(glz::read_json(body, line));
    for (const auto& row : body["docs"].get_array()) {
      rows++;
      EXPECT_TRUE(row.contains("year_i"));
      if (row.contains("rare_s")) {
        withRare++;
        EXPECT_EQ("x", row["rare_s"].get_string());
      }
    }
  }
  EXPECT_EQ(20u, rows);
  EXPECT_EQ(1u, withRare);
}

// An engine error before anything streams is a plain HTTP error, not a 200
// with an error line (the docs format has no in-band error representation).
TEST_F(HttpApiTest, docsFormatErrorBeforeFlushIsHttpError) {
  helper.index(flatdoc("id", std::string("de1")), UpdateMessage::COMMIT);
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs",
      R"({"query":{"all":true},"fields":["nosuchfield"]})");
  EXPECT_EQ(400, res.result_int()) << res.body();
  EXPECT_NE(std::string::npos, res.body().find("nosuchfield")) << res.body();
}

// Object-valued sole-underscore-field records are the reserved meta/control
// namespace in streaming ingest: unknown names are an error, never indexed as
// documents. Scalar-valued ones stay documents and undergo document validation.
TEST_F(HttpApiTest, ndjsonUnknownUnderscoreRecordIs400) {
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_update",
      std::string(R"({"_bogus_":{"x":1}})") + "\n", "application/x-ndjson");
  EXPECT_EQ(400, res.result_int()) << res.body();
  EXPECT_NE(std::string::npos, res.body().find("_bogus_")) << res.body();

  // Scalar payload: a document error for an engine field, not an unknown control.
  auto scalar = httpRequest(port(), http::verb::post, "/collections/main/_update",
      std::string(R"({"_version_":42})") + "\n", "application/x-ndjson");
  EXPECT_EQ(std::string::npos, scalar.body().find("unknown control record")) << scalar.body();
  EXPECT_NE(std::string::npos, scalar.body().find("assigned by the engine")) << scalar.body();
  EXPECT_NE(std::string::npos, scalar.body().find("optimistic concurrency is not supported")) << scalar.body();

  // _header_ itself must carry an object.
  auto malformed = httpRequest(port(), http::verb::post, "/collections/main/_update",
      std::string(R"({"_header_":7})") + "\n", "application/x-ndjson");
  EXPECT_EQ(400, malformed.result_int()) << malformed.body();
  EXPECT_NE(std::string::npos, malformed.body().find("_header_")) << malformed.body();
}

// Meta records must not grow the batch arena unboundedly.  Both rotation
// branches need > ingest.stream_batch_size (1MiB) of meta bytes: a
// headers-only prefix (empty batch -> wholesale replacement) and headers
// behind a pending doc (shared accounting -> threshold submit).
TEST_F(HttpApiTest, ndjsonHeaderRecordsInterleaveWithDocs) {
  LuxirTest::clearCollection("http_hdrs");
  std::string headerLine = R"({"_header_":{"pad":")" + std::string(4096, 'h') + R"("}})" "\n";
  std::string megOfHeaders;
  for (int i = 0; i < 300; i++) megOfHeaders += headerLine;  // ~1.2MiB

  std::string body = megOfHeaders;  // empty-batch branch: batch replacement
  body += R"({"id":"hd0","num_i":0})" "\n";
  body += megOfHeaders;             // pending-doc branch: threshold submit
  body += R"({"id":"hd1","num_i":1})" "\n";
  body += R"({"_end_":{"commit":{}}})" "\n";

  auto res = httpRequest(port(), http::verb::post, "/collections/http_hdrs/_update",
                         std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, res.result_int()) << res.body();

  auto check = httpRequest(port(), http::verb::post, "/collections/http_hdrs/_search?format=docs",
      R"({"query":{"all":true},"limit":-1,"count_limit":-1,"fields":["id"]})");
  ASSERT_EQ(200, check.result_int()) << check.body();
  auto lines = splitLines(check.body());
  ASSERT_EQ(3u, lines.size()) << check.body();  // header + 2 docs
  EXPECT_EQ(R"({"_header_":{"found":2}})", lines[0]);
}

TEST_F(HttpApiTest, fusionSubOpsEchoAndStreaming) {
  helper.indexAll(std::array{
      flatdoc("id", "a", "color_s", "red"),
      flatdoc("id", "b", "color_s", "red"),
      flatdoc("id", "c", "color_s", "blue")}, UpdateMessage::COMMIT);
  const std::string body = R"({"ops":{"f":{"fusion":{
    "sources":{"all":{"query":{"all":true},"limit":3}},"rrf":{},
    "limit":2,"batch_size":1,"count_limit":-1,"fields":["id"],
    "ops":{"colors":{"field_facet":{"field":"color_s"}}}
  }}}})";
  auto echo = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request", body);
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  EXPECT_NE(std::string::npos, echo.body().find("colors")) << echo.body();
  auto response = httpRequest(port(), http::verb::post,
      "/collections/main/_search", echo.body());
  ASSERT_EQ(200, response.result_int()) << response.body();
  EXPECT_GE(splitLines(response.body()).size(), 2u) << response.body();
  EXPECT_NE(std::string::npos, response.body().find(R"("found":3)")) << response.body();
  EXPECT_NE(std::string::npos, response.body().find(
      R"("buckets":[{"val":"red","count":2},{"val":"blue","count":1}])"))
      << response.body();
}

// format=docs cannot represent nested results from fusion or its sources.
TEST_F(HttpApiTest, docsFormatRejectsFusionSourceOps) {
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs",
      R"({"ops":{"q":{"fusion":{"sources":{"a":{"query":{"all":true},)"
      R"("ops":{"f":{"field_facet":{"field":"http_facet_s"}}}}},"rrf":{}}}}})");
  EXPECT_EQ(400, res.result_int()) << res.body();
  EXPECT_NE(std::string::npos, res.body().find("nested ops")) << res.body();

  auto fusionOps = httpRequest(port(), http::verb::post,
      "/collections/main/_search?format=docs",
      R"({"ops":{"q":{"fusion":{"sources":{"a":{"query":{"all":true}}},
        "rrf":{},"ops":{"f":{"field_facet":{"field":"http_facet_s"}}}}}}})");
  EXPECT_EQ(400, fusionOps.result_int()) << fusionOps.body();
  EXPECT_NE(std::string::npos, fusionOps.body().find("nested ops")) << fusionOps.body();

  auto explain = httpRequest(port(), http::verb::post,
      "/collections/main/_search?format=docs&explain=request", R"({"query":{"all":true}})");
  EXPECT_EQ(400, explain.result_int()) << explain.body();

  // Body-selected docs must not slip past explain either.
  auto bodyExplain = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request",
      R"({"ops":{"q":{"top_docs":{"query":{"all":true}}}},"response_format":"docs"})");
  EXPECT_EQ(400, bodyExplain.result_int()) << bodyExplain.body();

  // Duplicate op names: the raw ops view keeps both entries (execution is
  // last-wins), so docs framing rejects the ambiguity.
  auto dup = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs",
      R"({"ops":{"q":{"top_docs":{"query":{"all":true},"fields":["id"]}},)"
      R"("q":{"top_docs":{"query":{"all":true},"fields":["id"]}}}})");
  EXPECT_EQ(400, dup.result_int()) << dup.body();
  EXPECT_NE(std::string::npos, dup.body().find("duplicate")) << dup.body();
}

// Multiple DocList ops in one docs-format request: outputs interleave in
// runs, each introduced by an op-named _header_ marker; the op's first marker
// carries its found.  Every doc is attributable by tracking the current
// section.
TEST_F(HttpApiTest, docsFormatMultiOpRunMarkers) {
  LuxirTest::clearCollection("http_docs_multi");
  CollectionHelper ch("http_docs_multi");
  std::vector<Doc> docs;
  for (int i = 0; i < 6; i++) docs.push_back(flatdoc("id", "a" + std::to_string(i), "kind_s", std::string("a")));
  for (int i = 0; i < 4; i++) docs.push_back(flatdoc("id", "b" + std::to_string(i), "kind_s", std::string("b")));
  ASSERT_TRUE(ch.indexAll(docs, UpdateMessage::COMMIT).success);

  auto res = httpRequest(port(), http::verb::post, "/collections/http_docs_multi/_search?format=docs",
      R"({"ops":{)"
      R"("qa":{"top_docs":{"query":{"match":{"kind_s":"a"}},"limit":-1,"batch_size":2,"count_limit":-1,"fields":["id"]}},)"
      R"("qb":{"top_docs":{"query":{"match":{"kind_s":"b"}},"limit":-1,"batch_size":2,"count_limit":-1,"fields":["id"]}})"
      R"(}})");
  ASSERT_EQ(200, res.result_int()) << res.body();

  std::map<std::string, std::set<std::string>> idsByOp;
  std::map<std::string, int64_t> foundByOp;
  std::string current;
  for (auto& line : splitLines(res.body())) {
    glz::generic_i64 root;
    ASSERT_FALSE(glz::read_json(root, line)) << line;
    if (root.contains("_header_")) {
      auto& h = root["_header_"];
      ASSERT_TRUE(h.contains("op")) << line;  // multi-op markers always name their op
      current = *h["op"].get_if<std::string>();
      if (h.contains("found")) foundByOp[current] = *h["found"].get_if<int64_t>();
    } else {
      ASSERT_FALSE(current.empty()) << "doc line before any marker: " << line;
      idsByOp[current].insert(*root["id"].get_if<std::string>());
    }
  }
  EXPECT_EQ(6u, idsByOp["qa"].size()) << res.body();
  EXPECT_EQ(4u, idsByOp["qb"].size()) << res.body();
  EXPECT_EQ(6, foundByOp["qa"]);
  EXPECT_EQ(4, foundByOp["qb"]);
}

// Warnings force a _header_ even without count_limit: degraded execution is
// never silent, docs format included.
TEST_F(HttpApiTest, docsFormatWarningsForceHeader) {
  LuxirTest::clearCollection("http_docs_warn");
  CollectionHelper ch("http_docs_warn");
  ch.index(flatdoc("id", std::string("w1"), "tag_s", std::string("v")), UpdateMessage::COMMIT);

  // Quoted-with-slop on a non-TEXT field degrades to an exact match and warns.
  auto res = httpRequest(port(), http::verb::post, "/collections/http_docs_warn/_search?format=docs",
      R"({"query":{"simple_query":{"q":"\"v\"~2","fields":["tag_s"]}},"fields":["id"]})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  auto lines = splitLines(res.body());
  ASSERT_EQ(2u, lines.size()) << res.body();
  EXPECT_NE(std::string::npos, lines[0].find(R"({"_header_":{"warnings":)")) << res.body();
  EXPECT_NE(std::string::npos, lines[0].find("phrase_slop_inapplicable")) << res.body();
  EXPECT_EQ(R"({"id":"w1"})", lines[1]);

  // Each operation has its own on its first header, whichever comes first.
  res = httpRequest(port(), http::verb::post, "/collections/http_docs_warn/_search?format=docs",
      R"({"ops":{"a":{"top_docs":{"query":"tag_s:v"}},"b":{"top_docs":{"query":{"simple_query":{"q":"\"v\"~2","fields":["tag_s"]}}}}}})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  lines = splitLines(res.body());
  EXPECT_EQ(1, std::ranges::count(lines, std::string(R"({"_header_":{"op":"a"}})"))) << res.body();
  EXPECT_EQ(1, std::ranges::count_if(lines, [](const auto& line) { return line.starts_with(R"({"_header_":{"op":"b","warnings":)"); })) << res.body();
}

// Zero matches: pure mode returns an empty 200 body; with count_limit the body
// is the single header line.
TEST_F(HttpApiTest, docsFormatZeroResults) {
  LuxirTest::clearCollection("http_docs_zero");
  CollectionHelper ch("http_docs_zero");
  ch.index(flatdoc("id", std::string("z1")), UpdateMessage::COMMIT);

  auto pure = httpRequest(port(), http::verb::post, "/collections/http_docs_zero/_search?format=docs",
      R"({"query":{"match":{"id":"nomatch"}},"fields":["id"]})");
  ASSERT_EQ(200, pure.result_int()) << pure.body();
  EXPECT_TRUE(pure.body().empty()) << pure.body();

  auto counted = httpRequest(port(), http::verb::post, "/collections/http_docs_zero/_search?format=docs",
      R"({"query":{"match":{"id":"nomatch"}},"count_limit":-1,"fields":["id"]})");
  ASSERT_EQ(200, counted.result_int()) << counted.body();
  EXPECT_EQ(R"({"_header_":{"found":0}})" "\n", counted.body());
}

// Keep-alive: two docs-format responses on one connection.
TEST_F(HttpApiTest, docsFormatKeepAliveReuse) {
  LuxirTest::clearCollection("http_docs_ka");
  CollectionHelper ch("http_docs_ka");
  ch.index(flatdoc("id", std::string("k1")), UpdateMessage::COMMIT);

  net::io_context cioc;
  beast::tcp_stream stream(cioc);
  tcp::resolver resolver(cioc);
  stream.connect(resolver.resolve("127.0.0.1", std::to_string(port())));

  for (int round = 0; round < 2; round++) {
    http::request<http::string_body> req(http::verb::post,
                                         "/collections/http_docs_ka/_search?format=docs", 11);
    req.set(http::field::host, "127.0.0.1");
    req.set(http::field::content_type, "application/json");
    req.keep_alive(true);
    req.body() = R"({"query":{"all":true},"fields":["id"]})";
    req.prepare_payload();
    http::write(stream, req);

    beast::flat_buffer buffer;
    http::response<http::string_body> res;
    http::read(stream, buffer, res);
    ASSERT_EQ(200, res.result_int()) << "round " << round << ": " << res.body();
    EXPECT_EQ(R"({"id":"k1"})" "\n", res.body()) << "round " << round;
  }
  beast::error_code ec;
  stream.socket().shutdown(tcp::socket::shutdown_both, ec);
}

// The flagship property: format=docs output (header included) pipes straight
// back into streaming /update - the _header_ record is a recognized no-op.
TEST_F(HttpApiTest, docsFormatRoundTripsIntoIngest) {
  LuxirTest::clearCollection("http_rt_src");
  LuxirTest::clearCollection("http_rt_dst");
  CollectionHelper src("http_rt_src");
  for (int i = 0; i < 7; i++) {
    auto commit = i == 6 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT;
    src.index(flatdoc("id", "rt" + std::to_string(i), "num_i", (int64_t)i), commit);
  }

  auto exported = httpRequest(port(), http::verb::post, "/collections/http_rt_src/_search?format=docs",
      R"({"query":{"all":true},"limit":-1,"count_limit":-1,"fields":["id","num_i"]})");
  ASSERT_EQ(200, exported.result_int()) << exported.body();
  ASSERT_EQ(8u, splitLines(exported.body()).size());  // header + 7 docs

  auto import = httpRequest(port(), http::verb::post, "/collections/http_rt_dst/_update?commit=true",
                            std::string(exported.body()), "application/x-ndjson");
  ASSERT_EQ(200, import.result_int()) << import.body();

  // Verify by re-exporting the destination: identical doc lines, same count.
  auto reexported = httpRequest(port(), http::verb::post, "/collections/http_rt_dst/_search?format=docs",
      R"({"query":{"all":true},"limit":-1,"count_limit":-1,"fields":["id","num_i"]})");
  ASSERT_EQ(200, reexported.result_int()) << reexported.body();
  auto a = splitLines(exported.body());
  auto b = splitLines(reexported.body());
  EXPECT_EQ(std::set<std::string>(a.begin(), a.end()), std::set<std::string>(b.begin(), b.end()));
}

// Flow control: a client that stops reading must not cause unbounded
// server-side buffering.  A private server with a tiny stream buffer forces
// the emitter to pause (observable via streamPauseCount) while the client
// withholds reads; draining the response resumes it and every doc arrives.
static std::string expectBackpressureDrains(HttpServer& server, const std::string& body,
                                     size_t expectedDocs) {
  SCOPED_TRACE(body);
  net::io_context cioc;
  tcp::socket sock(cioc);
  sock.open(tcp::v4());
  // Small receive buffer (set before connect) so the kernel absorbs little
  // and the server's write queue backs up quickly.
  sock.set_option(net::socket_base::receive_buffer_size(8192));
  sock.connect(tcp::endpoint(net::ip::make_address("127.0.0.1"),
                             (unsigned short)server.getPort()));

  int64_t pausesBefore = streamPauseCount.load();

  http::request<http::string_body> req(http::verb::post, "/collections/http_bp/_search", 11);
  req.set(http::field::host, "127.0.0.1");
  req.set(http::field::content_type, "application/json");
  req.body() = body;
  req.prepare_payload();
  http::write(sock, req);

  // Withhold reads until the connection backs up and the emitter parks.
  bool paused = false;
  for (int i = 0; i < 400 && !paused; i++) {
    paused = streamPauseCount.load() > pausesBefore;
    if (!paused) std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  EXPECT_TRUE(paused);

  beast::flat_buffer buffer;
  http::response<http::string_body> res;
  http::read(sock, buffer, res);
  EXPECT_EQ(200, res.result_int());

  // Every doc arrived once the client drained the stream.
  size_t count = 0;
  std::string_view text = res.body();
  for (size_t pos = 0; (pos = text.find(R"("id":"bp)", pos)) != std::string_view::npos; pos++) count++;
  EXPECT_EQ(expectedDocs, count);

  beast::error_code ec;
  sock.shutdown(tcp::socket::shutdown_both, ec);
  return res.body();
}

static std::vector<Doc> backpressureDocs() {
  std::string pad(400, 'x');
  std::vector<Doc> docs;
  for (int i = 0; i < 2000; i++) {
    docs.push_back(flatdoc("id", "bp" + std::to_string(i), "pad_s", pad,
                           "k_s", i % 2 ? "odd" : "even"));
  }
  return docs;
}

TEST_F(HttpApiTest, backpressurePausesEmitter) {
  LuxirTest::clearCollection("http_bp");
  CollectionHelper ch("http_bp");
  ASSERT_TRUE(ch.indexAll(backpressureDocs(), UpdateMessage::COMMIT).success);

  HttpServer bpServer(*LuxirTest::luxirNode, 2, 0, /*streamBufferBytes=*/4096);
  bpServer.start();

  expectBackpressureDrains(bpServer,
      R"({"query":{"all":true},"limit":-1,"batch_size":100,"fields":["id","pad_s"]})",
      2000);
  bpServer.shutdown();
}

TEST_F(HttpApiTest, adaptiveZeroMatchesSerialAfterBackpressure) {
  LuxirTest::clearCollection("http_bp");
  FanoutGrainGuard grain(1);
  CollectionHelper ch("http_bp");
  ch.getIndexWriter()->setMergeFactor(100);
  auto docs = backpressureDocs();
  for (size_t first = 0; first < docs.size(); first += 400) {
    ASSERT_TRUE(ch.indexAll(std::span<const Doc>(docs).subspan(first, 400),
                           UpdateMessage::COMMIT).success);
  }
  ASSERT_EQ(5u, ch.getIndexWriter()->snapshots.readers.getReader()->segments().size());
  HttpServer bpServer(*luxirNode, 2, 0, /*streamBufferBytes=*/4096);
  bpServer.start();
  std::string serial;
  for (int parallel : {-2, 0}) {
    auto body = expectBackpressureDrains(bpServer,
        R"({"query":"k_s:odd k_s:even","limit":-1,"batch_size":100,"max_parallel":)"
            + std::to_string(parallel) + R"(,"fields":["id","pad_s"]})", 2000);
    if (parallel == -2) serial = std::move(body);
    else {
      auto expected = splitLines(serial);
      auto actual = splitLines(body);
      EXPECT_EQ(expected.size(), actual.size());
      for (size_t i = 0; i < std::min(expected.size(), actual.size()); i++) {
        expectResponse(expected[i], actual[i]);
      }
    }
  }
  bpServer.shutdown();
}

// An exception inside the batch emitter (here: an unknown output field) must
// still complete the request: the error is recorded on the final response and
// the stream ends, instead of stranding the completion protocol (which would
// leak the request and never answer the client).
TEST_F(HttpApiTest, emitterExceptionCompletesWithError) {
  helper.index(flatdoc("id", std::string("ee1"), "title_w", std::string("emitex")),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", std::string("ee2"), "title_w", std::string("emitex")),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", std::string("ee3"), "title_w", std::string("emitex")),
               UpdateMessage::COMMIT);
  // Three docs at batch_size 1 make the throwing batch a NON-final one (fresh
  // response arena), and "id" first puts its loader tasks in flight when the
  // unknown field's schema lookup throws - exercising the emitter's task-group
  // join and batch-arena cleanup, not just the error surface.
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":{"all":true},"batch_size":1,"fields":["id","nosuchfield"]})");
  EXPECT_EQ(400, res.result_int());
  EXPECT_NE(std::string::npos, res.body().find(R"("error":)")) << res.body();
  EXPECT_NE(std::string::npos, res.body().find("nosuchfield")) << res.body();
}

// A client that disconnects while the emitter is paused must not strand the
// request: the write failure wakes the parked emitter, whose next reply()
// observes CANCEL and completes the request.  A stranded request would hang
// shutdown() here (it drains in-flight work).
TEST_F(HttpApiTest, disconnectWhilePausedCancelsEmitter) {
  LuxirTest::clearCollection("http_bp2");
  CollectionHelper ch("http_bp2");
  std::string pad(400, 'x');
  std::vector<Doc> docs;
  for (int i = 0; i < 2000; i++) {
    docs.push_back(flatdoc("id", "bp" + std::to_string(i), "pad_s", pad));
  }
  ASSERT_TRUE(ch.indexAll(docs, UpdateMessage::COMMIT).success);

  std::optional<HttpServer> bpServer;
  bpServer.emplace(*LuxirTest::luxirNode, 2, 0, /*streamBufferBytes=*/4096);
  bpServer->start();

  net::io_context cioc;
  tcp::socket sock(cioc);
  sock.open(tcp::v4());
  sock.set_option(net::socket_base::receive_buffer_size(8192));
  sock.connect(tcp::endpoint(net::ip::make_address("127.0.0.1"),
                             (unsigned short)bpServer->getPort()));

  int64_t pausesBefore = streamPauseCount.load();

  http::request<http::string_body> req(http::verb::post, "/collections/http_bp2/_search", 11);
  req.set(http::field::host, "127.0.0.1");
  req.set(http::field::content_type, "application/json");
  req.body() = R"({"query":{"all":true},"limit":-1,"batch_size":100,"fields":["id","pad_s"]})";
  req.prepare_payload();
  http::write(sock, req);

  bool paused = false;
  for (int i = 0; i < 400 && !paused; i++) {
    paused = streamPauseCount.load() > pausesBefore;
    if (!paused) std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  ASSERT_TRUE(paused);

  // Hard-close without reading: linger(0) sends RST so the server's in-flight
  // write fails promptly instead of waiting out FIN semantics.
  beast::error_code ec;
  sock.set_option(net::socket_base::linger(true, 0), ec);
  sock.close(ec);

  bpServer->shutdown();  // hangs if the paused request was stranded
  bpServer.reset();
  SUCCEED();
}

// Nothing reads the connection while a search runs; a client that resets it still stops the search.
TEST_F(HttpApiTest, clientResetStopsItsSearch) {
  using Reason = RequestControl::StopReason;
  helper.index(flatdoc("id", "reset"), UpdateMessage::COMMIT);
  std::atomic<bool> held{false};
  std::promise<void> started;
  std::promise<Reason> stopped;
  Signal::listen("searchPrepare", [&](void* request, void*, void*) -> void* {
    if (held.exchange(true)) return nullptr;
    auto& control = static_cast<SearchRequest*>(request)->control;
    started.set_value();
    for (int i = 0; i < 2000 && control.observe() == Reason::NONE; i++) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    stopped.set_value(control.observe());
    return nullptr;
  });

  net::io_context cioc;
  tcp::socket sock(cioc);
  sock.connect(tcp::endpoint(net::ip::make_address("127.0.0.1"), (unsigned short)port()));
  http::request<http::string_body> req(http::verb::post, "/collections/main/_search", 11);
  req.set(http::field::host, "127.0.0.1");
  req.set(http::field::content_type, "application/json");
  req.body() = R"({"max_parallel":1,"query":{"all":true}})";
  req.prepare_payload();
  http::write(sock, req);
  EXPECT_EQ(std::future_status::ready, started.get_future().wait_for(std::chrono::seconds(10)));
  beast::error_code ec;
  sock.set_option(net::socket_base::linger(true, 0), ec);
  sock.close(ec);
  auto seen = stopped.get_future();
  if (held.load()) {
    EXPECT_EQ(Reason::EXTERNAL_STOP, seen.get());
  }
  Signal::unlisten("searchPrepare");
}

TEST_F(HttpApiTest, ndjsonCachedWriterFailsCleanlyAfterCollectionDelete) {
  auto created = httpRequest(port(), http::verb::post, "/collections/_create",
                             R"({"name":"admin_stream_delete"})");
  ASSERT_EQ(200, created.result_int()) << created.body();

  net::io_context cioc;
  beast::tcp_stream stream(cioc);
  tcp::resolver resolver(cioc);
  stream.connect(resolver.resolve("127.0.0.1", std::to_string(port())));
  stream.expires_after(std::chrono::seconds(10));

  std::string header =
      "POST /collections/admin_stream_delete/_update HTTP/1.1\r\n"
      "Host: 127.0.0.1\r\n"
      "Content-Type: application/x-ndjson\r\n"
      "Transfer-Encoding: chunked\r\n"
      "\r\n";
  net::write(stream, net::buffer(header));
  writeRawHttpChunk(stream,
      R"({"_update_":{"request_id":"before-delete","return_ids":true}})" "\n"
      R"({"id":"before","title_w":"before delete"})" "\n"
      "{}\n");

  beast::flat_buffer buffer;
  http::response_parser<http::buffer_body> parser;
  beast::error_code ec;
  http::read_header(stream, buffer, parser, ec);
  ASSERT_FALSE(ec) << ec.message();
  ASSERT_EQ(200, parser.get().result_int());

  std::string pending;
  std::string err;
  std::string firstLine;
  ASSERT_TRUE(readNextBodyLine(stream, buffer, parser, pending, firstLine, err)) << err;
  EXPECT_NE(firstLine.find(R"("before")"), std::string::npos) << firstLine;

  auto deleted = httpRequest(port(), http::verb::post, "/collections/_delete",
                             R"({"name":"admin_stream_delete"})");
  ASSERT_EQ(200, deleted.result_int()) << deleted.body();

  writeRawHttpChunk(stream,
      R"({"id":"after","title_w":"after delete"})" "\n"
      "{}\n");

  std::string errorLine;
  ASSERT_TRUE(readNextBodyLine(stream, buffer, parser, pending, errorLine, err)) << err;
  EXPECT_NE(errorLine.find(R"("status":"error")"), std::string::npos) << errorLine;
  EXPECT_NE(errorLine.find("rejected"), std::string::npos) << errorLine;
  EXPECT_NE(errorLine.find("docs_indexed_so_far"), std::string::npos) << errorLine;

  stream.socket().shutdown(tcp::socket::shutdown_both, ec);
}


// ---- error contract ---------------------------------------------------------

TEST_F(HttpApiTest, errorBodyIsStructuredAndEchoesRequestId) {
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search?request_id=r1",
                         "{not json");
  EXPECT_EQ(400, res.result_int()) << res.body();
  EXPECT_NE(res.body().find(R"({"request_id":"r1","error":{"kind":"invalid_request","code":"invalid_json","message":)"),
            std::string::npos) << res.body();
}

TEST_F(HttpApiTest, wrongMethodIs405OnEveryKnownRoute) {
  struct Case { http::verb method; const char* target; const char* allow; };
  const Case cases[] = {
      {http::verb::get, "/collections/main/_update", "POST"},
      {http::verb::delete_, "/health", "GET"},
      {http::verb::put, "/collections/main/_search", "GET, POST"},
      {http::verb::delete_, "/collections/main/_schema", "GET, POST"},
      {http::verb::post, "/collections/main/_stats", "GET"},
      {http::verb::get, "/collections/_delete", "POST"},
  };
  for (const auto& c : cases) {
    auto res = httpRequest(port(), c.method, c.target);
    EXPECT_EQ(405, res.result_int()) << c.target << " " << res.body();
    EXPECT_EQ(c.allow, res[http::field::allow]) << c.target;
    glz::generic_i64 root;
    ASSERT_FALSE(glz::read_json(root, res.body())) << res.body();
    EXPECT_EQ("invalid_request", root["error"]["kind"].get_string());
    EXPECT_EQ("method_not_allowed", root["error"]["code"].get_string());
  }
  auto unknown = httpRequest(port(), http::verb::get, "/nope");
  EXPECT_EQ(404, unknown.result_int()) << unknown.body();
  EXPECT_NE(unknown.body().find(R"("error":{"kind":"not_found","code":"not_found")"),
            std::string::npos) << unknown.body();
}

TEST_F(HttpApiTest, collectionResolutionStatusesAreUniform) {
  // A name that cannot denote a collection is the request's fault on every route.
  for (const char* target : {"/collections/Bad-Name/_schema", "/collections/Bad-Name/_stats"}) {
    auto res = httpRequest(port(), http::verb::get, target);
    EXPECT_EQ(400, res.result_int()) << target << " " << res.body();
    glz::generic_i64 root;
    ASSERT_FALSE(glz::read_json(root, res.body())) << res.body();
    EXPECT_EQ("invalid_request", root["error"]["kind"].get_string());
    EXPECT_EQ("invalid_collection_name", root["error"]["code"].get_string());
  }
  auto update = httpRequest(port(), http::verb::post, "/collections/Bad-Name/_update",
                            R"({"docs":[{"id":"x"}]})");
  EXPECT_EQ(400, update.result_int()) << update.body();
  EXPECT_NE(update.body().find(R"("code":"invalid_collection_name")"), std::string::npos)
      << update.body();
  // Resolving after submission still uses the same pre-output HTTP status.
  auto search = httpRequest(port(), http::verb::get, "/collections/Bad-Name/_search");
  ASSERT_EQ(400, search.result_int()) << search.body();
  EXPECT_NE(search.body().find(R"("error":{"kind":"invalid_request","code":"invalid_collection_name")"),
            std::string::npos) << search.body();

  // A well-formed name nothing answers to is not found.
  auto missing = httpRequest(port(), http::verb::get, "/collections/http_no_such_coll/_schema");
  EXPECT_EQ(404, missing.result_int()) << missing.body();
  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, missing.body())) << missing.body();
  EXPECT_EQ("not_found", root["error"]["kind"].get_string());
  EXPECT_EQ("collection_not_found", root["error"]["code"].get_string());
}

TEST_F(HttpApiTest, searchFailureBeforeOutputUsesHttpStatus) {
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"request_id":"s1","max_parallel":5,"ops":{"q":{"top_docs":{"query":"title_w:dune"}}}})");
  ASSERT_EQ(400, res.result_int()) << res.body();
  auto lines = splitLines(res.body());
  ASSERT_EQ(1u, lines.size()) << res.body();
  EXPECT_NE(lines[0].find(R"("error":{"kind":"invalid_request","code":"invalid_request","message":"max_parallel)"),
            std::string::npos) << res.body();
  EXPECT_EQ(lines[0].find(R"("docs")"), std::string::npos) << res.body();

  // format=docs has no envelope: before any output the same failure is a
  // plain HTTP error with the same body.
  auto docs = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs",
      R"({"request_id":"s2","max_parallel":5,"ops":{"q":{"top_docs":{"query":"title_w:dune"}}}})");
  EXPECT_EQ(400, docs.result_int()) << docs.body();
  EXPECT_NE(docs.body().find(R"("error":{"kind":"invalid_request")"),
            std::string::npos) << docs.body();

  // A degradation declared while parsing survives a later whole-request error.
  helper.index(flatdoc("id", "warned", "title_w", "dune"), UpdateMessage::COMMIT);
  for (const char* format : {"", "?format=docs"}) {
    auto warned = httpRequest(port(), http::verb::post,
        std::string("/collections/main/_search") + format,
        R"({"query":{"simple_query":{"q":"dune~9","fields":["title_w"]}},"offset":-1})");
    ASSERT_EQ(400, warned.result_int()) << warned.body();
    glz::generic_i64 root;
    ASSERT_FALSE(glz::read_json(root, warned.body())) << warned.body();
    ASSERT_TRUE(root.contains("warnings")) << warned.body();
    EXPECT_EQ("fuzzy_clamped", root["warnings"][0]["code"].get_string());
    EXPECT_TRUE(root.contains("took_us")) << warned.body();
  }
}

TEST_F(HttpApiTest, envelopeEchoesRequestId) {
  helper.index(flatdoc("id", "rid1", "title_w", "requestid token"), UpdateMessage::COMMIT);
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_search?request_id=q9",
                         R"({"query":"title_w:requestid","fields":["id"]})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_NE(res.body().find(R"({"request_id":"q9",)"), std::string::npos) << res.body();
  EXPECT_NE(res.body().find(R"("rid1")"), std::string::npos) << res.body();

  // Docs format: the id rides on the first _header_ even without count_limit.
  auto docs = httpRequest(port(), http::verb::post,
                          "/collections/main/_search?format=docs&request_id=q10",
                          R"({"query":"title_w:requestid","fields":["id"]})");
  ASSERT_EQ(200, docs.result_int()) << docs.body();
  auto lines = splitLines(docs.body());
  ASSERT_EQ(2u, lines.size()) << docs.body();
  EXPECT_EQ(R"({"_header_":{"request_id":"q10"}})", lines[0]) << docs.body();

  // With several operations the header names its own as well.
  auto ops = httpRequest(port(), http::verb::post, "/collections/main/_search?format=docs&request_id=q11",
                         R"({"ops":{"a":{"top_docs":{"query":"title_w:requestid","fields":["id"]}},)"
                         R"("b":{"top_docs":{"query":"title_w:requestid","fields":["id"]}}}})");
  ASSERT_EQ(200, ops.result_int()) << ops.body();
  lines = splitLines(ops.body());
  ASSERT_EQ(4u, lines.size()) << ops.body();
  EXPECT_TRUE(lines[0].starts_with(R"({"_header_":{"request_id":"q11","op":")")) << ops.body();
}

TEST_F(HttpApiTest, updateErrorsAreStructured) {
  // Request-level: rejected before any document; the message is the reason,
  // not a stack trace.
  auto bad = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"request_id":"u1","docs":[{"id":"u1"}],"drop_unmapped":true})");
  ASSERT_EQ(200, bad.result_int()) << bad.body();
  EXPECT_NE(bad.body().find(R"("request_id":"u1")"), std::string::npos) << bad.body();
  EXPECT_NE(bad.body().find(R"("status":"error")"), std::string::npos) << bad.body();
  EXPECT_NE(bad.body().find(R"("error":{"kind":"invalid_request","code":"invalid_request","message":"drop_unmapped requires a non-empty field_map"})"),
            std::string::npos) << bad.body();
  EXPECT_EQ(bad.body().find("Stack trace"), std::string::npos) << bad.body();

  // Per-document: the failed doc names itself and carries the same error object.
  auto partial = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"ok1","title_w":"fine"},{"id":"bad1","bogus":"x"}]})");
  ASSERT_EQ(200, partial.result_int()) << partial.body();
  EXPECT_NE(partial.body().find(R"("status":"partial")"), std::string::npos) << partial.body();
  EXPECT_NE(partial.body().find(R"("errors":[{"id":"bad1","index":1,"error":{"kind":"invalid_request","code":"unknown_field")"),
            std::string::npos) << partial.body();
  EXPECT_NE(partial.body().find(R"("total_errors":1)"), std::string::npos) << partial.body();
  EXPECT_EQ(partial.body().find("error_message"), std::string::npos) << partial.body();
}

TEST_F(HttpApiTest, ndjsonRequestLevelFailureEndsStreamWithStructuredError) {
  std::string body =
      R"({"_update_":{"request_id":"g1"}})" "\n"
      R"({"id":"ng1","title_w":"ndjson group token"})" "\n"
      R"({"_end_":{"commit":{}}})" "\n"
      R"({"_update_":{"request_id":"g2","drop_unmapped":true}})" "\n"
      R"({"id":"ng2","title_w":"never indexed"})" "\n"
      "{}\n";
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_update",
                         std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, res.result_int()) << res.body();
  auto lines = splitLines(res.body());
  ASSERT_EQ(2u, lines.size()) << res.body();
  EXPECT_NE(lines[0].find(R"("request_id":"g1")"), std::string::npos) << res.body();
  EXPECT_NE(lines[0].find(R"("status":"ok")"), std::string::npos) << res.body();
  EXPECT_NE(lines[1].find(R"("request_id":"g2")"), std::string::npos) << res.body();
  EXPECT_NE(lines[1].find(R"("status":"error")"), std::string::npos) << res.body();
  EXPECT_NE(lines[1].find(R"x("error":{"kind":"invalid_request","code":"invalid_request","message":"drop_unmapped requires a non-empty field_map (docs_indexed_so_far=1)"})x"),
            std::string::npos) << res.body();
}


TEST_F(HttpApiTest, deleteInvalidNameIs400) {
  auto res = httpRequest(port(), http::verb::post, "/collections/_delete", R"({"name":"Bad-Name"})");
  EXPECT_EQ(400, res.result_int()) << res.body();
  EXPECT_NE(res.body().find(R"("error":{"kind":"invalid_request","code":"invalid_collection_name")"),
            std::string::npos) << res.body();
}

TEST_F(HttpApiTest, ndjsonTotalErrorsCountsPastRetention) {
  // The stream keeps the first 100 document errors of a group; total_errors
  // still counts every one.
  std::string body = R"({"_update_":{"request_id":"many"}})" "\n";
  for (int i = 0; i < 101; i++) {
    body += R"({"id":"bad)" + std::to_string(i) + R"(","bogus":"x"})" "\n";
  }
  body += "{}\n";
  auto res = httpRequest(port(), http::verb::post, "/collections/main/_update",
                         std::move(body), "application/x-ndjson");
  ASSERT_EQ(200, res.result_int()) << res.body();
  auto lines = splitLines(res.body());
  ASSERT_EQ(1u, lines.size()) << res.body();
  EXPECT_NE(lines[0].find(R"("status":"error")"), std::string::npos) << res.body();
  EXPECT_NE(lines[0].find(R"("total_errors":101)"), std::string::npos) << res.body();
  EXPECT_NE(lines[0].find(R"("id":"bad99")"), std::string::npos) << res.body();
  EXPECT_EQ(lines[0].find(R"("id":"bad100")"), std::string::npos) << res.body();
  EXPECT_EQ(lines[0].find(R"("error":{"kind":"invalid_request","code":"invalid_request")"),
            std::string::npos) << "no request-level error: " << res.body();
}

// An oversized body is never read, but the route and method are known from
// the headers: a wrong method or an unknown path outranks the size.
TEST_F(HttpApiTest, oversizedBodyStillAnswersRouteAndMethodFirst) {
  auto send = [&](std::string_view requestLine) {
    net::io_context cioc;
    beast::tcp_stream stream(cioc);
    tcp::resolver resolver(cioc);
    stream.connect(resolver.resolve("127.0.0.1", std::to_string(port())));
    stream.expires_after(std::chrono::seconds(10));
    std::string header = std::string(requestLine) +
        " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        "Content-Length: 99000000\r\nConnection: close\r\n\r\n";
    net::write(stream, net::buffer(header));
    beast::flat_buffer buffer;
    http::response<http::string_body> res;
    beast::error_code ec;
    http::read(stream, buffer, res, ec);
    return res;
  };
  auto wrongMethod = send("PUT /collections/main/_update?request_id=big1");
  EXPECT_EQ(405, wrongMethod.result_int()) << wrongMethod.body();
  EXPECT_EQ("POST", wrongMethod[http::field::allow]);
  EXPECT_NE(wrongMethod.body().find(R"({"request_id":"big1","error":{"kind":"invalid_request","code":"method_not_allowed")"),
            std::string::npos) << wrongMethod.body();
  auto unknown = send("POST /nope");
  EXPECT_EQ(404, unknown.result_int()) << unknown.body();
  auto tooLarge = send("POST /collections/main/_update?request_id=big2");
  EXPECT_EQ(413, tooLarge.result_int()) << tooLarge.body();
  EXPECT_NE(tooLarge.body().find(R"({"request_id":"big2","error":{"kind":"resource_exhausted","code":"request_too_large")"),
            std::string::npos) << tooLarge.body();
}

TEST_F(HttpApiTest, offsetJsonBody) {
  helper.indexAll(std::array{
    flatdoc("id", "a", "title_w", "dune"),
    flatdoc("id", "b", "title_w", "dune dune"),
    flatdoc("id", "c", "title_w", "dune dune dune"),
    flatdoc("id", "d", "title_w", "dune dune dune dune"),
  }, UpdateMessage::COMMIT);
  HttpReq all(port());
  all.matchQuery("title_w", "dune").fields({"id"}).limit(10).withStats().execute();
  ASSERT_EQ(200, all.status()) << all.rawResponse();
  auto ids = all.ids();
  ASSERT_EQ(4u, ids.size());
  HttpReq page(port());
  page.matchQuery("title_w", "dune").fields({"id"}).offset(1).limit(2).withStats().execute();
  ASSERT_EQ(200, page.status()) << page.rawResponse();
  EXPECT_EQ((std::vector<std::string>{ids[1], ids[2]}), page.ids());
  EXPECT_EQ(4, page.found());
}

TEST_F(HttpApiTest, offsetUrlOverlay) {
  helper.indexAll(std::array{
    flatdoc("id", "a", "title_w", "dune"),
    flatdoc("id", "b", "title_w", "dune dune"),
    flatdoc("id", "c", "title_w", "dune dune dune"),
    flatdoc("id", "d", "title_w", "dune dune dune dune"),
  }, UpdateMessage::COMMIT);
  HttpReq all(port());
  all.matchQuery("title_w", "dune").fields({"id"}).limit(10).execute();
  ASSERT_EQ(200, all.status()) << all.rawResponse();
  auto ids = all.ids();
  ASSERT_EQ(4u, ids.size());
  auto page = httpRequest(port(), http::verb::post,
      "/collections/main/_search?offset=1&limit=2",
      R"({"query":"title_w:dune","fields":["id"],"offset":0,"limit":10,"count_limit":-1})");
  ASSERT_EQ(200, page.result_int()) << page.body();
  auto lines = splitLines(page.body());
  ASSERT_EQ(1u, lines.size());
  glz::generic_i64 root;
  ASSERT_FALSE(glz::read_json(root, lines[0])) << lines[0];
  auto* docs = root["docs"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, docs);
  ASSERT_EQ(2u, docs->size());
  EXPECT_EQ(ids[1], *(*docs)[0]["id"].get_if<std::string>());
  EXPECT_EQ(ids[2], *(*docs)[1]["id"].get_if<std::string>());
  ASSERT_NE(nullptr, root["found"].get_if<int64_t>());
  EXPECT_EQ(4, *root["found"].get_if<int64_t>());
}

} // namespace luxir::test

namespace luxir::test {

// The explain=resolved envelope keeps the canonical request as a replayable member.
static std::string explainedRequest(const http::response<http::string_body>& response) {
  glz::generic_i64 envelope;
  if (glz::read_json(envelope, response.body())) throw std::runtime_error("invalid explain JSON");
  std::string request;
  if (glz::write_json(envelope["request"], request)) throw std::runtime_error("invalid explain request");
  return request;
}

TEST_F(HttpApiTest, explainResolvedFieldVariantsKeepsRequestAndReportsPhysicalTargets) {
  auto schema = httpRequest(port(), http::verb::post, "/collections/main/_schema", R"({"fields":{
    "author":{"type":"text","variants":{"s":"string"}},
    "genre":{"type":"string","variants":{"t":"text"}}
  }})");
  ASSERT_EQ(200, schema.result_int()) << schema.body();
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "author", "Le Guin", "genre", "Science Fiction"),
                           UpdateMessage::COMMIT).success);
  std::string body = R"({"query":"genre:Science AND author:=\"Le Guin\"","fields":["id"],
    "sort":[{"expr":"author"}],"ops":{"authors":{"field_facet":{"field":"author"}}}})";
  auto echo = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=resolved", body);
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  glz::generic_i64 envelope;
  ASSERT_FALSE(glz::read_json(envelope, echo.body()));
  std::string notes;
  ASSERT_FALSE(glz::write_json(envelope["resolved_fields"], notes));
  for (auto detail : {"genre -> genre__t", "author -> author__s", "facet 'authors': author -> author__s"}) {
    EXPECT_NE(std::string::npos, notes.find(detail)) << notes;
  }
  EXPECT_NE(std::string::npos, echo.body().find(R"("field":"author")")) << echo.body();
  EXPECT_EQ(std::string::npos, explainedRequest(echo).find("author__s")) << echo.body();
  auto direct = httpRequest(port(), http::verb::post, "/collections/main/_search", body);
  auto replay = httpRequest(port(), http::verb::post, "/collections/main/_search", explainedRequest(echo));
  ASSERT_EQ(200, direct.result_int()) << direct.body();
  expectResponse(explicitQuery(direct.body()), replay.body());
  auto again = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=resolved", explainedRequest(echo));
  ASSERT_EQ(200, again.result_int()) << again.body();
  EXPECT_EQ(echo.body(), again.body());
}

TEST_F(HttpApiTest, explainResolvedSynonymsReportsTargetsByField) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_w", "sofa", "body_w", "couch"),
      flatdoc("id", "2", "title_w", "bed couch")}, UpdateMessage::COMMIT).success);
  auto schema = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"synonyms":{"products":[["couch","sofa"],["lamp","light"]]}})");
  ASSERT_EQ(200, schema.result_int()) << schema.body();
  auto echo = httpRequest(port(), http::verb::post, "/collections/main/_search?explain=resolved",
      R"({"query":{"instant_query":{"q":"couch","fields":["title_w","body_w"],"typos":false,
      "synonyms":["products",{"from":"couch","to":["couch bed","bed couch","stool"]}]}},"fields":["id"]})");
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  glz::generic_i64 envelope;
  ASSERT_FALSE(glz::read_json(envelope, echo.body()));
  std::string notes;
  ASSERT_FALSE(glz::write_json(envelope["resolved_fields"], notes));
  for (auto line : {"set 'products' entry 1 for 'couch' at [0..1) in 'title_w': 'sofa'",
                    "in 'body_w': 'sofa' (no live document)",
                    "in 'title_w': 'couch bed' (no live document)",
                    "in 'title_w': 'bed couch'\"",
                    "in 'title_w': 'stool' (no live document)"}) {
    EXPECT_TRUE(notes.contains(line)) << notes;
  }
  EXPECT_FALSE(notes.contains("lamp"));
}

TEST_F(HttpApiTest, searchListenerRelaxesWithPhraseSynonymsAndPins) {
  auto schema = httpRequest(port(), http::verb::post, "/collections/main/_schema",
      R"({"synonyms":{"places":[{"from":"metro","to":"new york"}]}})");
  ASSERT_EQ(200, schema.result_int()) << schema.body();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "complete", "title_w", "new york map", "scope_s", "inside"),
      flatdoc("id", "partial", "title_w", "new york", "scope_s", "inside"),
      flatdoc("id", "pin", "title_w", "new york map", "scope_s", "outside")}, UpdateMessage::COMMIT).success);

  HttpServer searchServer(helper.getNode(), 1, 0);
  searchServer.listen("127.0.0.1", ListenerRole::SEARCH);
  searchServer.start();
  auto reply = httpRequest(searchServer.getPort(), http::verb::post, "/collections/main/_search", R"({
    "query":{"instant_query":{"q":"metro map","fields":["title_w"],"synonyms":["places"],
      "prefix":false,"typos":false,"spacing":false,
      "relax":{"typos_below":0,"missing_below":4,"max_missing":1,"drop":"last"}}},
    "filter":["scope_s:inside"],"pins":[{"id":"pin","at":2,"ignore":"filters"}],"explain_pins":true,
    "highlight":{"fields":["title_w"]},"ops":{"scopes":{"field_facet":{"field":"scope_s"}}},
    "fields":["id"],"document_format":"rows","count_limit":-1,"limit":4})");
  ASSERT_EQ(200, reply.result_int()) << reply.body();
  glz::generic_i64 body;
  ASSERT_FALSE(glz::read_json(body, reply.body())) << reply.body();
  EXPECT_EQ(3, body["found"].get<int64_t>());
  EXPECT_EQ(2, body["found_complete"].get<int64_t>());
  EXPECT_EQ(1, body["found_pinned"].get<int64_t>());
  const auto& docs = body["docs"].get<glz::generic_i64::array_t>();
  ASSERT_EQ(3u, docs.size());
  EXPECT_EQ("complete", docs[0]["id"].get<std::string>());
  EXPECT_EQ("pin", docs[1]["id"].get<std::string>());
  EXPECT_EQ("partial", docs[2]["id"].get<std::string>());
  const auto& snippets = docs[1]["_highlight_"]["title_w"].get<glz::generic_i64::array_t>();
  ASSERT_EQ(1u, snippets.size());
  EXPECT_TRUE(snippets[0].get<std::string>().contains("<em>new</em> <em>york</em>"));
  EXPECT_TRUE(reply.body().contains(R"("pins":[{"id":"pin","at":2}])"));
  EXPECT_TRUE(reply.body().contains(R"("buckets":[{"val":"inside","count":2},{"val":"outside","count":1}])"));
}

TEST_F(HttpApiTest, explainResolvedManyVariantTargetsStayInTheBody) {
  std::string schema = "{\"fields\":{";
  std::string request = "{\"ops\":{";
  for (int i = 0; i < 40; i++) {
    std::string name = "f" + std::to_string(i) + std::string(110, 'x');
    if (i) { schema += ','; request += ','; }
    schema += "\"" + name + R"(":{"type":"text","variants":{"s":"string"},"defaults":{"value":"s"}})";
    request += "\"f" + std::to_string(i) + R"(":{"field_facet":{"field":")" + name + R"("}})";
  }
  schema += "}}";
  request += "}}";
  auto set = httpRequest(port(), http::verb::post, "/collections/main/_schema", schema);
  ASSERT_EQ(200, set.result_int()) << set.body();
  auto echo = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=resolved", request);
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  glz::generic_i64 envelope;
  ASSERT_FALSE(glz::read_json(envelope, echo.body()));
  auto* notes = envelope["resolved_fields"].get_if<glz::generic_i64::array_t>();
  ASSERT_NE(nullptr, notes);
  EXPECT_EQ(40u, notes->size());
  std::string encodedNotes;
  ASSERT_FALSE(glz::write_json(envelope["resolved_fields"], encodedNotes));
  EXPECT_GT(encodedNotes.size(), 8192u);
}

TEST_F(HttpApiTest, commitResponseIdentifiesSnapshot) {
  auto response = httpRequest(port(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"snapshot"}],"commit":{}})");
  ASSERT_EQ(200, response.result_int()) << response.body();
  glz::generic_i64 body;
  ASSERT_FALSE(glz::read_json(body, response.body()));
  auto commit = CommitId::parse(body["commit"].get<std::string>()).index_gen;
  auto snapshot = readDurableIndexInfo(helper.getIndexWriter()->dir);
  EXPECT_EQ((uint64_t)commit, snapshot->index_gen);
  EXPECT_EQ(CommitId::parse(body["commit"].get<std::string>()).incarnation, snapshot->incarnation);
  EXPECT_EQ((uint64_t)commit, helper.getIndexWriter()->snapshots.readers.getReader()->commitId());
  auto streamed = httpRequest(port(), http::verb::post,
      "/collections/main/_update?commit=true", "{\"id\":\"streamed\"}\n",
      "application/x-ndjson");
  ASSERT_EQ(200, streamed.result_int()) << streamed.body();
  glz::generic_i64 eof;
  auto lines = splitLines(streamed.body());
  ASSERT_FALSE(lines.empty());
  ASSERT_FALSE(glz::read_json(eof, lines.back())) << streamed.body();
  EXPECT_GT(CommitId::parse(eof["commits"]["main"]["commit"].get<std::string>()).index_gen, commit);
  EXPECT_EQ((uint64_t)CommitId::parse(eof["commits"]["main"]["commit"].get<std::string>()).index_gen,
            readDurableIndexInfo(helper.getIndexWriter()->dir)->index_gen);
}

TEST_F(HttpApiTest, ndjsonEofKeepsAllCommitOutcomesOnFailure) {
  CollectionHelper other(*luxirNode, "eof_failure_other");
  auto cleanup = scope_guard([&] { luxirNode->deleteCollection("eof_failure_other"); });
  auto writer = helper.getIndexWriter();
  Signal::listen("publishWritten", [&](void* source, void*, void*) -> void* {
    if (source == &writer->dir.underlying()) throw FileIOException("commit failed");
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("publishWritten"); });
  for (bool multiple : {false, true}) {
    std::string body = "{\"id\":\"first\"}\n";
    if (multiple) body += "{\"_update_\":{\"collection\":\"eof_failure_other\"}}\n{\"id\":\"second\"}\n";
    auto response = httpRequest(port(), http::verb::post, "/collections/main/_update?commit=true", body, "application/x-ndjson");
    ASSERT_EQ(200, response.result_int()) << response.body();
    auto lines = splitLines(response.body());
    ASSERT_FALSE(lines.empty());
    glz::generic_i64 eof;
    ASSERT_FALSE(glz::read_json(eof, lines.back()));
    EXPECT_EQ("error", eof["status"].get<std::string>());
    EXPECT_EQ("internal", eof["error"]["code"].get<std::string>());
    EXPECT_FALSE(eof.contains("commit"));
    EXPECT_FALSE(eof["commits"]["main"].contains("commit"));
    EXPECT_EQ("internal", eof["commits"]["main"]["error"]["code"].get<std::string>());
    EXPECT_EQ(multiple ? 2u : 1u, eof["commits"].get<glz::generic_i64::object_t>().size());
    if (multiple) {
      EXPECT_EQ(other.collection().getShard()->getSnapshots().snapshot()->id.token(),
                eof["commits"]["eof_failure_other"]["commit"].get<std::string>());
      EXPECT_FALSE(eof["commits"]["eof_failure_other"].contains("error"));
      EXPECT_EQ(1, other.collection().getReaderManager().getReader()->liveDocs());
    }
  }
  auto unary = httpRequest(port(), http::verb::post, "/collections/main/_update", R"({"commit":{}})");
  ASSERT_EQ(200, unary.result_int());
  glz::generic_i64 result; ASSERT_FALSE(glz::read_json(result, unary.body()));
  EXPECT_EQ("error", result["status"].get<std::string>());
}

TEST_F(HttpApiTest, ndjsonEofKeepsDurableTokensAfterReplicaWaitFailure) {
  LuxirNode node;
  CollectionHelper failed(node, "failed"), other(node, "kept");
  HttpServer localServer(node, 2, 0); localServer.start();
  std::atomic<unsigned> parked{0};
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* { parked++; return nullptr; });
  auto unlisten = scope_guard([] { Signal::unlisten("replicationWaitParked"); });
  auto response = std::async(std::launch::async, [&] {
    return httpRequest(localServer.getPort(), http::verb::post,
        "/collections/failed/_update?commit=true&wait_for_replicas=1&wait_for_replicas_timeout_ms=5000",
        "{\"id\":\"first\"}\n{\"_update_\":{\"collection\":\"kept\"}}\n{\"id\":\"second\"}\n",
        "application/x-ndjson");
  });
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (parked < 2 && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  ASSERT_EQ(2u, parked.load());
  auto removed = failed.collection().getShard()->getSnapshots().snapshot()->id.token();
  auto kept = other.collection().getShard()->getSnapshots().snapshot()->id.token();
  node.deleteCollection("failed");
  node.getReplication().installed({"test", "t0", "kept", kept});
  auto result = response.get();
  ASSERT_EQ(200, result.result_int()) << result.body();
  auto lines = splitLines(result.body());
  glz::generic_i64 eof; ASSERT_FALSE(glz::read_json(eof, lines.back()));
  EXPECT_EQ("ok", eof["status"].get<std::string>());
  EXPECT_FALSE(eof.contains("error"));
  EXPECT_EQ(removed, eof["commits"]["failed"]["commit"].get<std::string>());
  EXPECT_EQ("cancelled", eof["commits"]["failed"]["replicas"]["outcome"].get<std::string>());
  EXPECT_FALSE(eof["commits"]["failed"].contains("error"));
  EXPECT_EQ(kept, eof["commits"]["kept"]["commit"].get<std::string>());
  EXPECT_EQ(1, eof["commits"]["kept"]["replicas"]["serving"].get<int64_t>());
  EXPECT_FALSE(eof["commits"]["kept"].contains("error"));
}

TEST_F(HttpApiTest, collapseOverlayRowsColumnsAndDocs) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "z", "key_s", "z"),
      flatdoc("id", "b", "key_s", "a"), flatdoc("id", "c", "key_s", "a"),
      flatdoc("id", "missing")}, UpdateMessage::COMMIT).success);
  auto echo = httpRequest(port(), http::verb::post,
      "/collections/main/_search?explain=request&collapse=key_s", R"({"collapse":{"field":"id","missing":"drop"}})");
  ASSERT_EQ(200, echo.result_int()) << echo.body();
  glz::generic_i64 canonical;
  ASSERT_FALSE(glz::read_json(canonical, echo.body()));
  auto& collapse = canonical["ops"]["q"]["top_docs"]["collapse"];
  EXPECT_EQ("key_s", collapse["field"].get_array()[0].get_string());
  EXPECT_FALSE(collapse.contains("missing")); // default expand
  for (std::string format : {"rows", "columns"}) {
    auto response = httpRequest(port(), http::verb::post,
        "/collections/main/_search?collapse=key_s",
        R"({"fields":["id"],"count_limit":-1,"batch_size":2,"document_format":")" + format + "\"}");
    ASSERT_EQ(200, response.result_int()) << response.body();
    std::vector<std::string> ids;
    for (const auto& line : splitLines(response.body())) {
      glz::generic_i64 body;
      ASSERT_FALSE(glz::read_json(body, line));
      EXPECT_EQ(3, body["found"].get<int64_t>());
      EXPECT_EQ(4, body["found_docs"].get<int64_t>());
      for (const auto& row : body["docs"].get_array()) {
        ids.push_back(row["id"].get_string());
        EXPECT_TRUE(row.contains("_group_"));
      }
    }
    EXPECT_EQ((std::vector<std::string>{"z", "b", "missing"}), ids);
  }
  auto response = httpRequest(port(), http::verb::post,
      "/collections/main/_search?format=docs&collapse=key_s",
      R"({"fields":["id"],"count_limit":-1,"batch_size":1})");
  ASSERT_EQ(200, response.result_int()) << response.body();
  auto lines = splitLines(response.body());
  ASSERT_EQ(4, lines.size());
  glz::generic_i64 header;
  ASSERT_FALSE(glz::read_json(header, lines[0]));
  EXPECT_EQ(3, header["_header_"]["found"].get<int64_t>());
  EXPECT_EQ(4, header["_header_"]["found_docs"].get<int64_t>());
  glz::generic_i64 singleton;
  ASSERT_FALSE(glz::read_json(singleton, lines.back()));
  EXPECT_TRUE(singleton["_group_"]["val"].is_null());
  EXPECT_TRUE(singleton["_group_"]["singleton"].get<bool>());
}

TEST_F(HttpApiTest, int64StringsApplyToEnvelopeAndDocumentStreams) {
  SchemaBuilder schema;
  auto& field = schema.field("stamp");
  field.type = api::FieldDef::FieldClass::DATE;
  field.unit = api::FieldDef::DateUnit::NS;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "stamp", int64_t{1700000000123456789},
      "when_dt", int64_t{1700000000123}, "large_i", int64_t{9007199254740992},
      "values_is", std::vector<int64_t>{INT64_MIN, -9007199254740992, -9007199254740991,
          9007199254740991, 9007199254740992, INT64_MAX}), UpdateMessage::COMMIT).success);
  for (auto format : {"rows", "columns", "adaptive"}) for (auto framing : {"", "?format=docs"}) {
    if (*framing != '\0' && std::string_view(format) != "rows") continue;
    auto json = fmt::format(R"json({{"flags":["int64_str"],"query":"*:*","count_limit":-1,
      "document_format":"{}","fields":["stamp","when_dt","large_i","values_is"]}})json", format);
    auto response = httpRequest(port(), http::verb::post,
        "/collections/main/_search" + std::string(framing), json);
    ASSERT_EQ(200, response.result_int()) << response.body();
    for (auto text : {R"("stamp":"1700000000123456789")", R"("when_dt":1700000000123)",
                      R"("large_i":"9007199254740992")", R"("found":1)",
                      R"("values_is":["-9223372036854775808","-9007199254740992",-9007199254740991,9007199254740991,"9007199254740992","9223372036854775807"])"}) {
      EXPECT_NE(std::string::npos, response.body().find(text)) << response.body();
    }
  }
  auto ordinary = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"query":"*:*","fields":["stamp","when_dt"]})");
  auto explicitDefault = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"flags":[],"query":"*:*","fields":["stamp","when_dt"]})");
  expectResponse(ordinary.body(), explicitDefault.body());
  EXPECT_NE(std::string::npos, ordinary.body().find(R"("stamp":1700000000123456789)"));
  auto rejected = httpRequest(port(), http::verb::post, "/collections/main/_search",
      R"({"ops":{"q":{"flags":["int64_str"],"top_docs":{}}}})");
  EXPECT_EQ(400, rejected.result_int());
  EXPECT_NE(std::string::npos, rejected.body().find("request-level only"));
}

} // namespace luxir::test
