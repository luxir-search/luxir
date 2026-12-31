// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <string>
#include <gtest/gtest.h>
#include "test/ServerProcess.h"

namespace fs = std::filesystem;

using luxir::test::ServerProcess;

namespace {

// Signals are process-wide, so this drives the real `luxir` binary rather than
// luxir_main in-process.
class ServerShutdownTest : public ::testing::Test {
protected:
  fs::path dataDir = fs::temp_directory_path() / ("luxir_shutdown_" + std::to_string(getpid()));

  void SetUp() override {
    if (!fs::exists(luxir::test::luxirBinary())) {
      GTEST_SKIP() << "no luxir binary at " << luxir::test::luxirBinary();
    }
    fs::remove_all(dataDir);
  }
  void TearDown() override { fs::remove_all(dataDir); }
};

TEST_F(ServerShutdownTest, sigtermShutsDownCleanly) {
  // Twice: the second start would fail if the first left the write lock held.
  for (int i = 0; i < 2; i++) {
    ServerProcess s({"--no-http", "--server.grpc.port", "0",
                     "--store.backend", "fs", "--store.data-dir", dataDir.string()});
    ASSERT_TRUE(s.readUntil("GRPCServer listening")) << s.output;
    int status = s.stop();
    ASSERT_TRUE(WIFEXITED(status)) << s.output;
    EXPECT_EQ(0, WEXITSTATUS(status)) << s.output;
    EXPECT_NE(std::string::npos, s.output.find("Shutdown complete")) << s.output;
  }
}

TEST_F(ServerShutdownTest, searchListenersStartAndDrain) {
  ServerProcess s({"--server.admin.combined", "--server.http.port=0", "--server.http.threads=1",
                   "--server.grpc.port=0", "--server.grpc.threads=1", "--server.http.max-connections=16",
                   "--server.search.http.port=0", "--server.search.grpc.port=0",
                   "--store.backend", "fs", "--store.data-dir", dataDir.string()});
  ASSERT_TRUE(s.readUntil("(search, max 16 connections)")) << s.output;
  ASSERT_TRUE(s.readUntil("(search, max receive message size")) << s.output;
  int status = s.stop();
  ASSERT_TRUE(WIFEXITED(status)) << s.output;
  EXPECT_EQ(0, WEXITSTATUS(status)) << s.output;
  EXPECT_NE(std::string::npos, s.output.find("Shutdown complete")) << s.output;
}

} // namespace
