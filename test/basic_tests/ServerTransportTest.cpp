// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// --grpc-only and the gRPC Unix domain socket listener, end to end against the
// real `luxir` binary.

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <vector>
#include <CLI/CLI.hpp>
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include "luxir/LuxirConfig.h"
#include "luxir/server/UnixSocket.h"
#include "test/CollectionHelper.h"
#include "test/GrpcClient.h"
#include "test/ServerProcess.h"
#include "test/TlsTestCerts.h"

namespace fs = std::filesystem;

using namespace luxir;
using namespace luxir::test;

namespace {

// TCP ports the process is listening on (Linux /proc).
std::set<int> tcpListeners(pid_t pid) {
  std::set<std::string> inodes;
  std::error_code error;
  for (const auto& fd : fs::directory_iterator(std::format("/proc/{}/fd", pid))) {
    auto target = fs::read_symlink(fd.path(), error).string();
    if (target.starts_with("socket:[")) inodes.insert(target.substr(8, target.size() - 9));
  }
  std::set<int> ports;
  for (const char* table : {"tcp", "tcp6"}) {
    std::ifstream in(std::format("/proc/{}/net/{}", pid, table));
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
      std::istringstream fields(line);
      std::string slot, local, remote, state, queues, timer, retransmit, uid, timeout, inode;
      fields >> slot >> local >> remote >> state >> queues >> timer >> retransmit >> uid >> timeout >> inode;
      if (state == "0A" && inodes.contains(inode)) {
        ports.insert(std::stoi(local.substr(local.find(':') + 1), nullptr, 16));
      }
    }
  }
  return ports;
}

// Waits for the "listening on 127.0.0.1:N (role, ...)" line of a dynamic TCP
// listener and returns N, or 0 if it does not appear.
int loggedPort(ServerProcess& s, const std::string& role) {
  const std::string tail = " (" + role + ", ";
  const std::string marker = "GRPCServer listening on 127.0.0.1:";
  if (!s.readUntil(tail)) return 0;
  auto at = s.output.rfind(marker, s.output.find(tail));
  return at == std::string::npos ? 0 : std::atoi(s.output.c_str() + at + marker.size());
}

std::shared_ptr<grpc::Channel> connect(const std::string& address) {
  // Each call gets its own connection: a shared subchannel would otherwise
  // carry reconnect backoff across server restarts.
  grpc::ChannelArguments arguments;
  arguments.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1);
  return grpc::CreateCustomChannel(address, grpc::InsecureChannelCredentials(), arguments);
}

void deadline(grpc::ClientContext& context) {
  context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(30));
}

// The standard health service, which readiness probes use.
void expectHealthy(const std::shared_ptr<grpc::Channel>& channel) {
  grpc::ClientContext context;
  deadline(context);
  grpc::Slice empty;  // HealthCheckRequest{}: the server as a whole
  grpc::ByteBuffer request(&empty, 1), response;
  grpc::internal::RpcMethod method("/grpc.health.v1.Health/Check", nullptr,
                                   grpc::internal::RpcMethod::NORMAL_RPC);
  auto status = grpc::internal::BlockingUnaryCall<grpc::ByteBuffer, grpc::ByteBuffer>(
      channel.get(), method, &context, request, &response);
  ASSERT_TRUE(status.ok()) << status.error_message();
  grpc::Slice reply;
  ASSERT_TRUE(response.DumpToSingleSlice(&reply).ok());
  EXPECT_EQ(std::string("\x08\x01", 2), std::string((const char*)reply.begin(), reply.size()));  // SERVING
}

// Create, index with a commit, search and delete.  Collection lifecycle goes to
// `admin`, updates and searches to `channel`.
void expectServes(const std::shared_ptr<grpc::Channel>& channel, const std::string& collection,
                  const std::shared_ptr<grpc::Channel>& admin) {
  api::CreateCollectionRequest create;
  create.name = collection;
  Reply<api::CreateCollectionResponse> created;
  grpc::ClientContext createContext;
  deadline(createContext);
  auto status = hppUnaryCall(admin.get(), rpc::CreateCollection, &createContext, create, &created);
  ASSERT_TRUE(status.ok()) << status.error_message();

  CollectionHelper::UpdateBuilder update;
  update.collection(collection);
  update.add(flatdoc("id", "1", "title_w", "first"));
  update.add(flatdoc("id", "2", "title_w", "second"));
  update.commit();
  Reply<api::UpdateResponse> updated;
  grpc::ClientContext updateContext;
  deadline(updateContext);
  status = hppUnaryCall(channel.get(), rpc::Update, &updateContext, update.finish(), &updated);
  ASSERT_TRUE(status.ok()) << status.error_message();
  EXPECT_EQ(api::UpdateResponse_::Status::OK, updated.msg.status);

  TrivialSearchRequest search;
  search.request.collection = collection;
  std::get<api::TopDocs>(search.op.kind).count_limit = -1;
  grpc::ClientContext searchContext;
  deadline(searchContext);
  HppClientReaderWriter<api::SearchRequest, api::SearchResponse> stream(
      channel.get(), rpc::Search, &searchContext);
  ASSERT_TRUE(stream.Write(search.request));
  ASSERT_TRUE(stream.WritesDone());
  Reply<api::SearchResponse> found;
  ASSERT_TRUE(stream.Read(&found));
  const auto* docs = std::get_if<api::DocList>(&found.msg.ops.at("q")->kind);
  ASSERT_NE(nullptr, docs);
  EXPECT_EQ(2, docs->found.value_or(-1));
  while (stream.Read(&found)) {}
  status = stream.Finish();
  ASSERT_TRUE(status.ok()) << status.error_message();

  api::DeleteCollectionRequest remove;
  remove.name = collection;
  Reply<api::DeleteCollectionResponse> removed;
  grpc::ClientContext removeContext;
  deadline(removeContext);
  status = hppUnaryCall(admin.get(), rpc::DeleteCollection, &removeContext, remove, &removed);
  ASSERT_TRUE(status.ok()) << status.error_message();
}

mode_t permissions(const fs::path& path) {
  struct stat info{};
  EXPECT_EQ(0, ::lstat(path.c_str(), &info)) << path;
  EXPECT_TRUE(S_ISSOCK(info.st_mode)) << path;
  return info.st_mode & 0777;
}

class ServerTransportTest : public ::testing::Test {
protected:
  fs::path dir;
  fs::path socket;

  void SetUp() override {
    if (!fs::exists(luxirBinary())) GTEST_SKIP() << "no luxir binary at " << luxirBinary();
    // Short and under /tmp: socket paths are limited to about 107 bytes.
    char pattern[] = "/tmp/luxir_uds_XXXXXX";
    ASSERT_NE(nullptr, ::mkdtemp(pattern));
    dir = pattern;
    socket = dir / "luxir.sock";
  }
  void TearDown() override {
    if (!dir.empty()) fs::remove_all(dir);
  }

  std::string address() const { return "unix://" + socket.string(); }

  // Combined, so that nothing listens on TCP and the socket serves everything.
  std::vector<std::string> socketOptions() const {
    return {"--grpc-only", "--server.admin.combined", "--server.grpc.unix-socket", socket.string()};
  }

  // Starts a server that must fail, with `message` in its output.
  static void expectStartFailure(const std::vector<std::string>& options, const std::string& message) {
    ServerProcess s(options);
    int status = s.wait();
    ASSERT_TRUE(WIFEXITED(status)) << s.output;
    EXPECT_EQ(1, WEXITSTATUS(status)) << s.output;
    EXPECT_NE(std::string::npos, s.output.find(message)) << s.output;
  }
};

TEST_F(ServerTransportTest, grpcOnlyOpensNoHttpListener) {
  ServerProcess s({"--grpc-only", "--server.grpc.port", "0"});
  int port = loggedPort(s, "data");
  int adminPort = loggedPort(s, "admin");
  ASSERT_GT(port, 0) << s.output;
  ASSERT_GT(adminPort, 0) << s.output;
  EXPECT_EQ(std::string::npos, s.output.find("HTTP server listening")) << s.output;
#ifdef __linux__
  EXPECT_EQ((std::set<int>{port, adminPort}), tcpListeners(s.pid()));
#endif
  auto channel = connect("127.0.0.1:" + std::to_string(port));
  expectHealthy(channel);
  expectServes(channel, "grpc_only", connect("127.0.0.1:" + std::to_string(adminPort)));
  int status = s.stop();
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << s.output;
}

TEST_F(ServerTransportTest, unixSocketServesWithoutAnyTcpListener) {
  ServerProcess s(socketOptions());
  ASSERT_TRUE(s.readUntil("GRPCServer listening on " + address())) << s.output;
#ifdef __linux__
  EXPECT_EQ(std::set<int>{}, tcpListeners(s.pid()));
#endif
  EXPECT_EQ((mode_t)0660, permissions(socket));
  auto channel = connect(address());
  expectHealthy(channel);
  expectServes(channel, "over_uds", channel);

  int status = s.stop();
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << s.output;
  EXPECT_FALSE(fs::exists(fs::symlink_status(socket))) << s.output;
}

TEST_F(ServerTransportTest, restartsOverStaleSocket) {
  {
    ServerProcess s(socketOptions());
    ASSERT_TRUE(s.readUntil("GRPCServer listening")) << s.output;
    s.stop(SIGKILL);
  }
  ASSERT_TRUE(fs::is_socket(socket));

  ServerProcess s(socketOptions());
  ASSERT_TRUE(s.readUntil("GRPCServer listening")) << s.output;
  auto channel = connect(address());
  expectServes(channel, "after_restart", channel);
}

// Without --server.admin.combined the socket is the data listener only.
TEST_F(ServerTransportTest, unixSocketIsTheDataListener) {
  ServerProcess s({"--grpc-only", "--server.grpc.unix-socket", socket.string(),
                   "--server.admin.grpc.port", "0"});
  int adminPort = loggedPort(s, "admin");
  ASSERT_GT(adminPort, 0) << s.output;
  ASSERT_TRUE(s.readUntil("GRPCServer listening on " + address())) << s.output;
#ifdef __linux__
  EXPECT_EQ(std::set<int>{adminPort}, tcpListeners(s.pid()));
#endif
  auto channel = connect(address());
  expectServes(channel, "split", connect("127.0.0.1:" + std::to_string(adminPort)));

  api::CreateCollectionRequest create;
  create.name = "refused";
  Reply<api::CreateCollectionResponse> created;
  grpc::ClientContext context;
  deadline(context);
  auto status = hppUnaryCall(channel.get(), rpc::CreateCollection, &context, create, &created);
  EXPECT_EQ(grpc::StatusCode::UNIMPLEMENTED, status.error_code()) << status.error_message();

  int exit = s.stop();
  EXPECT_TRUE(WIFEXITED(exit) && WEXITSTATUS(exit) == 0) << s.output;
  EXPECT_FALSE(fs::exists(fs::symlink_status(socket))) << s.output;
}

TEST_F(ServerTransportTest, unixSocketAlongsideExplicitTcpPort) {
  auto options = socketOptions();
  options.insert(options.end(), {"--server.grpc.port", "0", "--server.grpc.unix-socket-mode", "600"});
  ServerProcess s(options);
  int port = loggedPort(s, "data+admin");
  ASSERT_GT(port, 0) << s.output;
  EXPECT_EQ((mode_t)0600, permissions(socket));
  auto unixChannel = connect(address());
  expectServes(unixChannel, "uds_side", unixChannel);
  auto tcpChannel = connect("127.0.0.1:" + std::to_string(port));
  expectServes(tcpChannel, "tcp_side", tcpChannel);
}

// Writes stay on the socket, and the network only searches.
TEST_F(ServerTransportTest, searchPortBesideUnixSocket) {
  auto options = socketOptions();
  options.insert(options.end(), {"--server.search.grpc.port", "0"});
  ServerProcess s(options);
  int port = loggedPort(s, "search");
  ASSERT_GT(port, 0) << s.output;
  ASSERT_TRUE(s.readUntil("GRPCServer listening on " + address())) << s.output;
#ifdef __linux__
  EXPECT_EQ(std::set<int>{port}, tcpListeners(s.pid()));
#endif
  auto search = connect("127.0.0.1:" + std::to_string(port));
  expectHealthy(search);
  api::CreateCollectionRequest create;
  create.name = "refused";
  Reply<api::CreateCollectionResponse> created;
  grpc::ClientContext context;
  deadline(context);
  auto status = hppUnaryCall(search.get(), rpc::CreateCollection, &context, create, &created);
  EXPECT_EQ(grpc::StatusCode::UNIMPLEMENTED, status.error_code()) << status.error_message();
  auto channel = connect(address());
  expectServes(channel, "over_uds", channel);
}

TEST_F(ServerTransportTest, unixSocketUsesTls) {
  TlsTestCerts certs;
  auto options = socketOptions();
  options.insert(options.end(), {"--tls.cert", certs.serverCert, "--tls.key", certs.serverKey});
  ServerProcess s(options);
  ASSERT_TRUE(s.readUntil("GRPCServer listening on " + address())) << s.output;

  grpc::SslCredentialsOptions trust;
  std::stringstream ca;
  ca << std::ifstream(certs.caCert).rdbuf();
  trust.pem_root_certs = ca.str();
  // gRPC would check the certificate against the socket path: name a host in it.
  grpc::ChannelArguments arguments;
  arguments.SetSslTargetNameOverride("localhost");
  auto secure = grpc::CreateCustomChannel(address(), grpc::SslCredentials(trust), arguments);
  expectHealthy(secure);
  expectServes(secure, "tls_over_uds", secure);

  grpc::ClientContext context;
  deadline(context);
  api::StatsRequest request;
  Reply<api::StatsResponse> reply;
  EXPECT_FALSE(hppUnaryCall(connect(address()).get(), rpc::Stats, &context, request, &reply).ok());
}

TEST_F(ServerTransportTest, refusesSocketOfARunningServer) {
  ServerProcess first(socketOptions());
  ASSERT_TRUE(first.readUntil("GRPCServer listening")) << first.output;
  expectStartFailure(socketOptions(), "is in use by another process");
  auto channel = connect(address());
  expectServes(channel, "still_first", channel);
}

TEST_F(ServerTransportTest, refusesToReplaceANonSocket) {
  std::ofstream(socket) << "keep me";
  expectStartFailure(socketOptions(), "exists and is not a socket");
  std::string content;
  std::getline(std::ifstream(socket) >> std::ws, content);
  EXPECT_EQ("keep me", content);
}

TEST_F(ServerTransportTest, reportsAMissingParentDirectory) {
  socket = dir / "missing" / "luxir.sock";
  expectStartFailure(socketOptions(), "cannot use parent directory " + socket.parent_path().string());
  EXPECT_FALSE(fs::exists(socket.parent_path()));
}

LuxirConfig parseConfig(std::vector<std::string> args) {
  LuxirConfig config;
  CLI::App app;
  config.addOptions(app);
  std::reverse(args.begin(), args.end());  // CLI11 consumes a vector from the back
  app.parse(args);
  config.normalize();
  return config;
}

TEST(ServerTransportConfigTest, grpcOnlyDisablesHttp) {
  EXPECT_TRUE(parseConfig({}).server.http.enabled);
  auto config = parseConfig({"--grpc-only"});
  EXPECT_FALSE(config.server.http.enabled);
  EXPECT_EQ(9401, config.server.grpc.port);
}

// The admin ports keep their places when the data port is a socket.
TEST(ServerTransportConfigTest, unixSocketLeavesTheAdminPort) {
  EXPECT_EQ(9403, parseConfig({}).server.admin.grpc_port);
  EXPECT_EQ(9403, parseConfig({"--server.grpc.unix-socket", "l.sock"}).server.admin.grpc_port);
  EXPECT_EQ(8003, parseConfig({"--server.grpc.unix-socket", "l.sock", "-p", "8000"}).server.admin.grpc_port);
  EXPECT_EQ(7002, parseConfig({"--server.grpc.unix-socket", "l.sock", "--server.grpc.port", "7000"})
                      .server.admin.grpc_port);
  EXPECT_EQ(0, parseConfig({"--server.grpc.unix-socket", "l.sock", "--server.grpc.port", "0"})
                   .server.admin.grpc_port);
}

TEST(ServerTransportConfigTest, unixSocketReplacesTheDerivedTcpPort) {
  for (const char* value : {"/run/l.sock", "unix:/run/l.sock", "unix:///run/l.sock"}) {
    auto config = parseConfig({"--server.grpc.unix-socket", value});
    EXPECT_EQ("/run/l.sock", config.server.grpc.unix_socket) << value;
    EXPECT_LT(config.server.grpc.port, 0) << value;
  }
  EXPECT_EQ("unix:///run/l.sock", unixSocketAddress("/run/l.sock"));
  EXPECT_EQ("unix:l.sock", unixSocketAddress(unixSocketPath("unix:l.sock")));
  EXPECT_EQ(7000, parseConfig({"--server.grpc.unix-socket", "l.sock", "--server.grpc.port", "7000"})
                      .server.grpc.port);
}

TEST(ServerTransportConfigTest, rejectsUnusableSocketSettings) {
  for (const auto& path : {std::string("unix://relative"), std::string("unix:"), std::string("/a#b"),
                           std::string("/a?b"), std::string("/a%41"), "/" + std::string(108, 'x')}) {
    EXPECT_THROW(parseConfig({"--server.grpc.unix-socket", path}), std::invalid_argument) << path;
  }
  for (const char* mode : {"", "abc", "0668", "1777"}) {
    EXPECT_THROW(unixSocketMode(mode), std::invalid_argument) << mode;
  }
  EXPECT_EQ((mode_t)0660, unixSocketMode("660"));
  EXPECT_EQ((mode_t)0666, unixSocketMode("0666"));
}

} // namespace
