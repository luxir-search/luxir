// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Listener roles, TLS on HTTP, gRPC and replication, and the
// redaction of unclassified errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <thread>

#include <boost/beast/ssl.hpp>
#include <CLI/CLI.hpp>
#include <google/protobuf/descriptor.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/security/credentials.h>

#include "luxir/server/GRPCServer.h"
#include "luxir/server/HttpRouteRegistry.h"
#include "luxir/server/HttpServer.h"
#include "luxir/server/Tls.h"
#include "luxir/store/FileIOException.h"
#include "luxir/util/ApiError.h"
#include "test/CollectionHelper.h"
#include "test/GrpcClient.h"
#include "test/HttpReq.h"
#include "test/LuxirTest.h"
#include "test/TlsTestCerts.h"

namespace luxir::test {

using namespace std::chrono_literals;

namespace {

// One HTTPS request; throws on a failed handshake or connection.
http::response<http::string_body> httpsRequest(int port, const TlsConfig& client, http::verb method,
                                               std::string_view target, std::string body = {}) {
  net::io_context ioc;
  auto ctx = makeClientTlsContext(client);
  beast::ssl_stream<beast::tcp_stream> stream(ioc, *ctx);
  setClientHost(stream.native_handle(), "127.0.0.1");
  beast::get_lowest_layer(stream).connect(tcp::endpoint(net::ip::make_address("127.0.0.1"), (unsigned short)port));
  beast::get_lowest_layer(stream).expires_after(10s);
  stream.handshake(net::ssl::stream_base::client);
  http::request<http::string_body> req(method, target, 11);
  req.set(http::field::host, "127.0.0.1");
  req.set(http::field::content_type, "application/json");
  req.body() = std::move(body);
  req.prepare_payload();
  http::write(stream, req);
  beast::flat_buffer buffer;
  http::response<http::string_body> res;
  http::read(stream, buffer, res);
  return res;
}

// A gRPC server on its own thread, stopped and joined on scope exit.
struct RunningGrpc {
  GRPCServer server;
  std::thread thread;
  RunningGrpc(LuxirNode& node, ListenerRole role, TlsConfig tls = {}) : server(node, 1, 0) {
    server.listen("127.0.0.1", role, std::move(tls));
    thread = std::thread([this] { server.run(); });
    EXPECT_TRUE(server.waitForStart());
  }
  ~RunningGrpc() {
    server.shutdown();
    thread.join();
  }
  std::string address() const { return "localhost:" + std::to_string(server.getPort()); }
};

grpc::Status stats(const std::shared_ptr<grpc::Channel>& channel) {
  api::StatsRequest request;
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + 10s);
  Reply<api::StatsResponse> reply;
  return hppUnaryCall(channel.get(), rpc::Stats, &context, request, &reply);
}

grpc::Status search(const std::shared_ptr<grpc::Channel>& channel) {
  TrivialSearchRequest request;
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + 10s);
  HppClientReaderWriter<api::SearchRequest, api::SearchResponse> stream(channel.get(), rpc::Search, &context);
  stream.WriteLast(request.request, grpc::WriteOptions());
  Reply<api::SearchResponse> reply;
  while (stream.Read(&reply)) {
  }
  return stream.Finish();
}

grpc::Status rawCall(grpc::Channel& channel, const char* path, std::string_view body = "") {
  grpc::Slice slice(body.data(), body.size());
  grpc::ByteBuffer request(&slice, 1), response;
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + 10s);
  grpc::internal::RpcMethod method(path, nullptr, grpc::internal::RpcMethod::NORMAL_RPC);
  return grpc::internal::BlockingUnaryCall<grpc::ByteBuffer, grpc::ByteBuffer>(
      &channel, method, &context, request, &response);
}

// The path of every method that the services of luxir.proto declare.
std::vector<std::string> declaredMethods() {
  std::vector<std::string> paths;
  const auto* searcher = google::protobuf::DescriptorPool::generated_pool()->FindServiceByName("luxir.Searcher");
  for (int s = 0; searcher && s < searcher->file()->service_count(); ++s) {
    const auto* service = searcher->file()->service(s);
    for (int m = 0; m < service->method_count(); ++m) {
      paths.push_back("/" + std::string(service->full_name()) + "/" + std::string(service->method(m)->name()));
    }
  }
  return paths;
}

std::string readFile(const std::string& path) {
  std::ifstream in(path);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

class TransportSecurityTest : public LuxirTest {};

TEST_F(TransportSecurityTest, httpListenersSplitDataAndAdmin) {
  HttpServer data(*luxirNode, 1, 0);
  data.listen("127.0.0.1", ListenerRole::DATA);
  data.start();
  HttpServer admin(*luxirNode, 1, 0);
  admin.listen("127.0.0.1", ListenerRole::ADMIN);
  admin.start();

  // Lifecycle, stats, metrics and replication are admin routes.
  for (auto [method, target] : {std::pair{http::verb::post, "/collections/_create"},
                                {http::verb::post, "/collections/_delete"},
                                {http::verb::get, "/_stats"},
                                {http::verb::get, "/metrics"},
                                {http::verb::get, "/_replication/status"},
                                {http::verb::get, "/collections/main/_snapshot"},
                                {http::verb::post, "/collections/main/_schema"}}) {
    auto res = httpRequest(data.getPort(), method, target, R"({"name":"listener_split"})");
    EXPECT_EQ(404, res.result_int()) << target;
    EXPECT_NE(std::string::npos, res.body().find("wrong_listener")) << target << res.body();
  }
  auto created = httpRequest(admin.getPort(), http::verb::post, "/collections/_create", R"({"name":"listener_split"})");
  EXPECT_EQ(200, created.result_int()) << created.body();
  EXPECT_EQ(200, httpRequest(admin.getPort(), http::verb::get, "/_stats").result_int());

  // Search and update are data routes; listings, schema reads and health are on both.
  auto updated = httpRequest(data.getPort(), http::verb::post, "/collections/listener_split/_update",
                             R"({"docs":[{"id":"a"}],"commit":{}})");
  EXPECT_EQ(200, updated.result_int()) << updated.body();
  EXPECT_EQ(404, httpRequest(admin.getPort(), http::verb::post, "/collections/listener_split/_search", "{}").result_int());
  EXPECT_EQ(200, httpRequest(data.getPort(), http::verb::get, "/collections/listener_split/_doc/a").result_int());
  for (auto target : {"/collections/listener_split/_mget", "/collections/listener_split/_delete"}) {
    EXPECT_EQ(200, httpRequest(data.getPort(), http::verb::post, target, R"({"ids":["none"]})").result_int()) << target;
  }
  for (auto port : {data.getPort(), admin.getPort()}) {
    EXPECT_EQ(200, httpRequest(port, http::verb::get, "/collections").result_int());
    EXPECT_EQ(200, httpRequest(port, http::verb::get, "/collections/listener_split/_schema").result_int());
    EXPECT_EQ(200, httpRequest(port, http::verb::get, "/health").result_int());
  }

  auto deleted = httpRequest(admin.getPort(), http::verb::post, "/collections/_delete", R"({"name":"listener_split"})");
  EXPECT_EQ(200, deleted.result_int()) << deleted.body();
  data.shutdown();
  admin.shutdown();
}

TEST_F(TransportSecurityTest, grpcListenersSplitDataAndAdmin) {
  RunningGrpc data(*luxirNode, ListenerRole::DATA);
  RunningGrpc admin(*luxirNode, ListenerRole::ADMIN);
  auto dataChannel = grpc::CreateChannel(data.address(), grpc::InsecureChannelCredentials());
  auto adminChannel = grpc::CreateChannel(admin.address(), grpc::InsecureChannelCredentials());

  auto refused = stats(dataChannel);
  EXPECT_EQ(grpc::StatusCode::UNIMPLEMENTED, refused.error_code());
  EXPECT_NE(std::string::npos, refused.error_message().find("admin listener")) << refused.error_message();
  EXPECT_TRUE(stats(adminChannel).ok());

  EXPECT_NE(grpc::StatusCode::UNIMPLEMENTED, search(dataChannel).error_code());
  EXPECT_EQ(grpc::StatusCode::UNIMPLEMENTED, search(adminChannel).error_code());
}

TEST_F(TransportSecurityTest, searchListenerOptions) {
  LuxirConfig config;
  CLI::App app;
  config.addOptions(app);
  EXPECT_EQ("127.0.0.1", config.server.search.host);
  app.parse("--server.search.host=0.0.0.0");
  EXPECT_FALSE(config.server.search.http_port.has_value());
  EXPECT_FALSE(config.server.search.grpc_port.has_value());

  app.parse("--server.search.host=::1 --server.search.http.port=0 --server.search.grpc.port=9501");
  config.normalize();
  EXPECT_EQ("::1", config.server.search.host);
  EXPECT_EQ(0, config.server.search.http_port);
  EXPECT_EQ(9501, config.server.search.grpc_port);
  EXPECT_THROW(app.parse("--server.search.http.port=-1"), CLI::ValidationError);
  EXPECT_THROW(app.parse("--server.search.grpc.port=65536"), CLI::ValidationError);
}

TEST_F(TransportSecurityTest, listenersHaveTheirOwnPorts) {
  auto accepts = [](std::string searchHost, int port, bool http) {
    LuxirConfig config;
    config.server.search.host = std::move(searchHost);
    (http ? config.server.search.http_port : config.server.search.grpc_port) = port;
    config.normalize();
    try { config.server.checkPorts(); } catch (const std::invalid_argument&) { return false; }
    return true;
  };
  EXPECT_TRUE(accepts("127.0.0.1", 9404, true));
  EXPECT_TRUE(accepts("127.0.0.1", 0, true));
  for (int port : {9400, 9401, 9402, 9403}) {  // the defaults of the others
    for (bool http : {true, false}) {
      EXPECT_FALSE(accepts("127.0.0.1", port, http)) << port;
      EXPECT_FALSE(accepts("localhost", port, http)) << port;
      EXPECT_TRUE(accepts("127.0.0.2", port, http)) << port;
    }
  }
}

TEST_F(TransportSecurityTest, httpSearchListener) {
  LuxirNode node;
  CollectionHelper h(node, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a", "title_w", "apple"), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(h.index(flatdoc("id", "b", "title_w", "apple"), UpdateMessage::COMMIT).success);
  HttpServer server(node, 1, 0);
  server.listen("127.0.0.1", ListenerRole::SEARCH);
  server.start();

  auto getResponse = httpRequest(server.getPort(), http::verb::get, "/collections/main/_search?query=*%3A*&fields=id");
  ASSERT_EQ(200, getResponse.result_int()) << getResponse.body();
  EXPECT_NE(std::string::npos, getResponse.body().find(R"("id":"a")")) << getResponse.body();
  HttpReq request(server.getPort());
  request.matchQuery("title_w", "apple").limit(2).batchSize(1).fields({"id"}).execute();
  ASSERT_EQ(200, request.status()) << request.rawResponse();
  EXPECT_GT(request.lineCount(), 1u);
  auto ids = request.ids();
  std::ranges::sort(ids);
  EXPECT_EQ((std::vector<std::string>{"a", "b"}), ids);

  for (auto path : {"/health", "/ready"}) {
    EXPECT_EQ(200, httpRequest(server.getPort(), http::verb::get, path).result_int()) << path;
  }
  ASSERT_TRUE(HttpRouteRegistry::global().match("/_plugins/example/ping"));
  HttpServer everything(node, 1, 0);
  everything.listen("127.0.0.1", ListenerRole::ALL);
  everything.start();
  using enum http::verb;
  auto refused = [&](http::verb method, std::string_view path) {
    // The path exists: another listener answers a wrong method with 405.
    EXPECT_EQ(405, httpRequest(everything.getPort(), patch, path).result_int()) << path;
    auto res = httpRequest(server.getPort(), method, path);
    EXPECT_EQ(404, res.result_int()) << path << ' ' << res.body();
    if (method != head) {
      EXPECT_NE(std::string::npos, res.body().find("wrong_listener")) << path << ' ' << res.body();
    }
  };
  for (auto [method, path] : {std::pair{get, "/"},
         {get, "/tenants"}, {post, "/collections/main/_update"},
         {get, "/collections/main/_doc/a/_search"}, {get, "/collections/main/_doc/a"},
         {delete_, "/collections/main/_doc/a"}, {post, "/collections/main/_mget"},
         {post, "/collections/main/_delete"}, {get, "/metrics"},
         {get, "/_replication/status"}, {get, "/_replication/watch"},
         {post, "/_replication/installed"}, {get, "/_plugins/example/ping"},
         {get, "/_plugins/example/control_ping"}, {get, "/_plugins/example/io_ping"},
         {post, "/collections/main/_sample"}, {post, "/collections/main/_example_index"},
         {post, "/health"}, {delete_, "/collections/main/_search"}}) {
    refused(method, path);
  }
  auto noRoute = httpRequest(server.getPort(), get, "/not-a-route?pretty=bad");
  EXPECT_EQ(404, noRoute.result_int()) << noRoute.body();
  for (auto [method, path] : {std::pair{get, "/collections"},
         {get, "/collections/_list"}, {post, "/collections/_list"},
         {post, "/collections/_create"}, {put, "/collections/_create"}, {post, "/collections/_delete"},
         {post, "/collections/_rename"}, {post, "/collections/_swap"}, {post, "/collections/_split"},
         {get, "/collections/main/_schema"}, {post, "/collections/main/_schema"},
         {get, "/_stats"}, {get, "/collections/main/_stats"},
         {get, "/collections/main/_snapshot"}, {head, "/collections/main/_snapshot"},
         {get, "/collections/main/_snapshot/files/index"}, {head, "/collections/main/_snapshot/files/index"}}) {
    refused(method, path);
    refused(method, std::string("/tenants/t0") + path);
  }
  auto update = httpRequest(server.getPort(), post, "/collections/main/_update",
                            "{\"id\":\"c\"}\n", "application/x-ndjson");
  EXPECT_EQ(404, update.result_int());
  EXPECT_NE(std::string::npos, update.body().find("wrong_listener")) << update.body();

  node.beginDrain();
  auto ready = httpRequest(server.getPort(), get, "/ready");
  EXPECT_EQ(503, ready.result_int());
  EXPECT_EQ("{\"status\":\"not ready\"}\n", ready.body());
}

TEST_F(TransportSecurityTest, grpcSearchListener) {
  LuxirConfig config;
  config.server.grpc.reflection = true;
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);

  RunningGrpc data(node, ListenerRole::DATA);
  auto dataChannel = grpc::CreateChannel(data.address(), grpc::InsecureChannelCredentials());
  TlsTestCerts certs;
  RunningGrpc server(node, ListenerRole::SEARCH, certs.server());
  grpc::SslCredentialsOptions options;
  options.pem_root_certs = readFile(certs.caCert);
  auto channel = grpc::CreateChannel(server.address(), grpc::SslCredentials(options));

  auto methods = declaredMethods();
  EXPECT_LT(10u, methods.size());
  EXPECT_EQ(1, std::erase(methods, rpc::Search));
  for (const auto& method : methods) {
    auto refusal = rawCall(*channel, method.c_str());
    EXPECT_EQ(grpc::StatusCode::UNIMPLEMENTED, refusal.error_code()) << method;
    EXPECT_NE(std::string::npos, refusal.error_message().find("search listener")) << method << refusal.error_message();
  }
  for (const char* path : {"/grpc.reflection.v1.ServerReflection/ServerReflectionInfo",
                          "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo"}) {
    std::string_view listServices("\x3a\x00", 2);  // list_services = ""
    EXPECT_TRUE(rawCall(*dataChannel, path, listServices).ok()) << path;
    EXPECT_EQ(grpc::StatusCode::UNIMPLEMENTED, rawCall(*channel, path, listServices).error_code()) << path;
  }
  EXPECT_TRUE(rawCall(*channel, "/grpc.health.v1.Health/Check").ok());
  {
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + 10s);
    grpc::internal::RpcMethod method("/grpc.health.v1.Health/Watch", nullptr, grpc::internal::RpcMethod::SERVER_STREAMING);
    grpc::Slice empty;
    grpc::ByteBuffer request(&empty, 1), response;
    std::unique_ptr<grpc::ClientReader<grpc::ByteBuffer>> watch(
        grpc::internal::ClientReaderFactory<grpc::ByteBuffer>::Create(channel.get(), method, &context, request));
    EXPECT_TRUE(watch->Read(&response));
    context.TryCancel();
    EXPECT_EQ(grpc::StatusCode::CANCELLED, watch->Finish().error_code());
  }
  auto plaintext = grpc::CreateChannel(server.address(), grpc::InsecureChannelCredentials());
  EXPECT_EQ(grpc::StatusCode::UNAVAILABLE, rawCall(*plaintext, "/grpc.health.v1.Health/Check").error_code());

  auto req = localReq(node.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id"}).limit(2).batchSize(1);
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + 10s);
  HppClientReaderWriter<api::SearchRequest, api::SearchResponse> stream(channel.get(), rpc::Search, &context);
  for (std::string_view id : {"search-1", "search-2"}) {
    req->requestId(id);
    ASSERT_TRUE(stream.Write(req->proto));
  }
  ASSERT_TRUE(stream.WritesDone());
  Reply<api::SearchResponse> reply;
  std::map<std::string, int64_t> docsByRequest;
  int batches = 0;
  while (stream.Read(&reply)) {
    ASSERT_FALSE(reply.msg.error.has_value());
    const auto& list = std::get<api::DocList>(reply.msg.ops.at("q")->kind);
    docsByRequest[std::string(reply.msg.request_id)] += list.row_count;
    ++batches;
  }
  auto status = stream.Finish();
  EXPECT_TRUE(status.ok()) << status.error_message();
  EXPECT_EQ(4, batches);
  EXPECT_EQ((std::map<std::string, int64_t>{{"search-1", 2}, {"search-2", 2}}), docsByRequest);
}

TEST_F(TransportSecurityTest, grpcListenersCannotShareAPort) {
  RunningGrpc data(*luxirNode, ListenerRole::DATA);
  GRPCServer searchServer(*luxirNode, 1, data.server.getPort());
  searchServer.listen("127.0.0.1", ListenerRole::SEARCH);
  std::thread thread([&] { EXPECT_FALSE(searchServer.run()); });
  EXPECT_FALSE(searchServer.waitForStart());
  searchServer.shutdown();
  thread.join();
}

TEST_F(TransportSecurityTest, httpsServesAndRefusesPlaintext) {
  TlsTestCerts certs;
  HttpServer server(*luxirNode, 1, 0);
  server.listen("127.0.0.1", ListenerRole::SEARCH, makeServerTlsContext(certs.server()));
  server.start();

  auto res = httpsRequest(server.getPort(), certs.client(), http::verb::get, "/health");
  EXPECT_EQ(200, res.result_int());

  // Plain HTTP to a TLS listener gets no HTTP answer.
  EXPECT_ANY_THROW(httpRequest(server.getPort(), http::verb::get, "/health", {}, "application/json", 5s));

  // A client that does not trust the server's CA fails the handshake.
  TlsTestCerts other;
  EXPECT_ANY_THROW(httpsRequest(server.getPort(), other.client(), http::verb::get, "/health"));
  server.shutdown();
}

TEST_F(TransportSecurityTest, httpsPicksUpARenewedCertificate) {
  TlsTestCerts certs, renewed;
  HttpServer server(*luxirNode, 1, 0);
  server.listenTls(certs.server(), 10ms);
  server.start();
  auto health = [&](const TlsTestCerts& trusted) {
    try {
      return httpsRequest(server.getPort(), trusted.client(), http::verb::get, "/health").result_int() == 200;
    } catch (const std::exception&) { return false; }
  };
  ASSERT_TRUE(health(certs));

  // A file that does not load keeps the previous certificate.
  std::ofstream(certs.serverCert) << "not a certificate";
  std::this_thread::sleep_for(100ms);
  EXPECT_TRUE(health(certs));

  auto replace = std::filesystem::copy_options::overwrite_existing;
  std::filesystem::copy_file(renewed.serverCert, certs.serverCert, replace);
  std::filesystem::copy_file(renewed.serverKey, certs.serverKey, replace);
  bool served = false;
  for (int i = 0; i < 500 && !served; i++) {
    served = health(renewed);
    if (!served) std::this_thread::sleep_for(10ms);
  }
  EXPECT_TRUE(served);
  server.shutdown();
}

TEST_F(TransportSecurityTest, mutualTlsRequiresClientCertificate) {
  TlsTestCerts certs;
  HttpServer server(*luxirNode, 1, 0);
  server.listen("127.0.0.1", ListenerRole::ALL, makeServerTlsContext(certs.server(/*mutual=*/true)));
  server.start();

  EXPECT_EQ(200, httpsRequest(server.getPort(), certs.client(/*withCert=*/true), http::verb::get, "/health").result_int());
  // TLS 1.3 reports a missing client certificate on the first read, not in the handshake.
  EXPECT_ANY_THROW(httpsRequest(server.getPort(), certs.client(), http::verb::get, "/health"));
  server.shutdown();
}

TEST_F(TransportSecurityTest, grpcTlsServesAndRefusesPlaintext) {
  TlsTestCerts certs;
  RunningGrpc server(*luxirNode, ListenerRole::ALL, certs.server());

  grpc::SslCredentialsOptions options;
  options.pem_root_certs = readFile(certs.caCert);
  auto secure = grpc::CreateChannel(server.address(), grpc::SslCredentials(options));
  EXPECT_TRUE(stats(secure).ok());

  auto plaintext = grpc::CreateChannel(server.address(), grpc::InsecureChannelCredentials());
  EXPECT_EQ(grpc::StatusCode::UNAVAILABLE, stats(plaintext).error_code());
}

TEST_F(TransportSecurityTest, grpcMutualTlsRequiresClientCertificate) {
  TlsTestCerts certs;
  RunningGrpc server(*luxirNode, ListenerRole::ALL, certs.server(/*mutual=*/true));

  grpc::SslCredentialsOptions anonymous;
  anonymous.pem_root_certs = readFile(certs.caCert);
  EXPECT_FALSE(stats(grpc::CreateChannel(server.address(), grpc::SslCredentials(anonymous))).ok());

  grpc::SslCredentialsOptions identified = anonymous;
  identified.pem_cert_chain = readFile(certs.clientCert);
  identified.pem_private_key = readFile(certs.clientKey);
  EXPECT_TRUE(stats(grpc::CreateChannel(server.address(), grpc::SslCredentials(identified))).ok());
}

TEST_F(TransportSecurityTest, tlsConfigValidation) {
  TlsConfig tls;
  tls.cert = "cert.pem";
  EXPECT_THROW(tls.validate("tls", true), std::invalid_argument);  // no key
  tls = {};
  tls.ca = "ca.pem";
  EXPECT_THROW(tls.validate("tls", true), std::invalid_argument);  // client CA without a server cert
  EXPECT_NO_THROW(tls.validate("replication.tls", false));         // a client may verify with a CA only
  tls.min_version = "1.1";
  EXPECT_THROW(tls.validate("replication.tls", false), std::invalid_argument);

  TlsTestCerts certs;
  auto wrongKey = certs.server();
  wrongKey.key = certs.clientKey;
  EXPECT_THROW(makeServerTlsContext(wrongKey), std::runtime_error);
}

TEST_F(TransportSecurityTest, followerReplicatesOverHttps) {
  TlsTestCerts certs;
  auto path = std::filesystem::temp_directory_path() / ("luxir-https-follower-" + newUuid());
  LuxirConfig sourceConfig, followerConfig;
  sourceConfig.store.backend = followerConfig.store.backend = "fs";
  sourceConfig.store.data_dir = (path / "source").string();
  followerConfig.store.data_dir = (path / "follower").string();
  followerConfig.replication.retry_ms = 10;
  followerConfig.server.http.port = 0;

  LuxirNode source(sourceConfig);
  HttpServer sourceAdmin(source, 1, 0);
  sourceAdmin.listen("127.0.0.1", ListenerRole::ADMIN, makeServerTlsContext(certs.server(/*mutual=*/true)));
  sourceAdmin.start();
  {
    CollectionHelper h(source, "main");
    ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  }
  auto target = source.getCollection("main")->getShard()->getSnapshots().snapshot()->id;

  followerConfig.replication.source = "https://127.0.0.1:" + std::to_string(sourceAdmin.getPort());
  followerConfig.replication.tls = certs.client(/*withCert=*/true);
  {
    LuxirNode follower(followerConfig);
    bool caughtUp = false;
    for (auto end = std::chrono::steady_clock::now() + 10s; !caughtUp && std::chrono::steady_clock::now() < end;) {
      try {
        caughtUp = follower.getCollection("main")->getShard()->getSnapshots().snapshot()->id == target;
      } catch (const CollectionResolutionError&) {
      }
      if (!caughtUp) std::this_thread::sleep_for(5ms);
    }
    EXPECT_TRUE(caughtUp);
  }
  sourceAdmin.shutdown();
  std::filesystem::remove_all(path);
}

TEST(ErrorRedactionTest, unclassifiedTextNeverReachesTheClient) {
  auto internal = classifyException(std::runtime_error("open /srv/luxir/data/t/t0/x: Permission denied"),
                                    ErrorKind::INTERNAL);
  EXPECT_EQ(ErrorKind::INTERNAL, internal.kind);
  EXPECT_EQ("internal", internal.code);
  EXPECT_EQ(std::string::npos, internal.message.find("/srv")) << internal.message;
  EXPECT_TRUE(internal.message.starts_with("internal error (ref ")) << internal.message;

  // Each failure gets its own reference.
  auto again = classifyException(std::runtime_error("x"), ErrorKind::INTERNAL);
  EXPECT_NE(internal.message, again.message);

  // filesystem and system errors are redacted even while parsing a request.
  auto fsError = classifyException(
      std::filesystem::filesystem_error("open", "/etc/secret", std::make_error_code(std::errc::permission_denied)),
      ErrorKind::INVALID_REQUEST);
  EXPECT_EQ(std::string::npos, fsError.message.find("/etc")) << fsError.message;

  // Classified client errors and request validation while parsing keep their text.
  EXPECT_EQ("bad field", classifyException(RequestError("bad field"), ErrorKind::INTERNAL).message);
  EXPECT_EQ("expected a number",
            classifyException(std::invalid_argument("expected a number"), ErrorKind::INVALID_REQUEST).message);
  EXPECT_EQ("offset must be >= 0",
            classifyException(std::runtime_error("offset must be >= 0"), ErrorKind::INVALID_REQUEST).message);

  // An I/O failure keeps its kind and code but not its text, which names the path.
  auto io = classifyException(FileEIOError("read failed for /srv/luxir/x: EIO"), ErrorKind::INVALID_REQUEST);
  EXPECT_EQ(ErrorKind::INTERNAL, io.kind);
  EXPECT_EQ("file_eio", io.code);
  EXPECT_EQ(std::string::npos, io.message.find("/srv")) << io.message;
  // Other internal errors are written by the engine and keep their text.
  EXPECT_EQ("index writer was superseded",
            classifyException(ApiError(ErrorKind::INTERNAL, "internal", "index writer was superseded"),
                              ErrorKind::INTERNAL).message);
  // ...but not past the parsing phase.
  EXPECT_EQ(std::string::npos,
            classifyException(std::invalid_argument("expected a number"), ErrorKind::INTERNAL).message.find("number"));

  try {
    throw 42;
  } catch (...) {
    EXPECT_TRUE(currentExceptionInfo(ErrorKind::INTERNAL).message.starts_with("internal error (ref "));
  }
}

}  // namespace luxir::test
