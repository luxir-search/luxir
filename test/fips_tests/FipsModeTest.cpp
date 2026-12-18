// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// FIPS mode with the staged OpenSSL FIPS provider (build/<preset>/lib/
// ossl-modules/fips.so).  Its own executable: enabling FIPS mode cannot be
// undone in a process.  Tests run in order: the failure case first.

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <thread>

#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/ssl.hpp>
#include <openssl/evp.h>
#include <openssl/provider.h>

#include "luxir/server/Tls.h"
#include "luxir/util/Fips.h"
#include "test/TlsTestCerts.h"

namespace fs = std::filesystem;
namespace net = boost::asio;
using tcp = net::ip::tcp;

namespace {

const fs::path stage(LUXIR_FIPS_STAGE_DIR);
const fs::path moduleDir = stage / "lib" / "ossl-modules";

bool providerBuilt() { return fs::exists(moduleDir / "fips.so"); }

}  // namespace

TEST(FipsModeTest, refusesToStartWithoutTheModuleConfig) {
  if (!providerBuilt()) GTEST_SKIP() << "no FIPS provider staged at " << moduleDir;
  luxir::FipsConfig config;
  config.enabled = true;
  config.module_dir = moduleDir.string();
  config.config = (stage / "no-such-fipsmodule.cnf").string();
  try {
    luxir::enableFips(config);
    FAIL() << "expected a failure";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string::npos, std::string(e.what()).find("fipsinstall")) << e.what();
  }
  EXPECT_FALSE(luxir::fipsEnabled());
}

TEST(FipsModeTest, approvedAlgorithmsOnly) {
  if (!providerBuilt()) GTEST_SKIP() << "no FIPS provider staged at " << moduleDir;
  // fipsinstall on this host, with the provider release's own openssl.
  auto tools = stage / "tools" / "openssl-fips-provider";
  auto cnf = fs::temp_directory_path() / ("luxir-fipsmodule-" + luxir::newUuid() + ".cnf");
  std::string command = "LD_LIBRARY_PATH='" + (tools / "lib").string() + "' '" + (tools / "bin" / "openssl").string() +
                        "' fipsinstall -module '" + (moduleDir / "fips.so").string() + "' -out '" + cnf.string() +
                        "' > /dev/null 2>&1";
  ASSERT_EQ(0, std::system(command.c_str())) << command;

  luxir::FipsConfig config;
  config.enabled = true;
  config.module_dir = moduleDir.string();
  config.config = cnf.string();
  std::string provider = luxir::enableFips(config);
  fs::remove(cnf);
  EXPECT_NE(std::string::npos, provider.find("3.5.9")) << provider;
  EXPECT_TRUE(luxir::fipsEnabled());

  EVP_MD* md5 = EVP_MD_fetch(nullptr, "MD5", nullptr);
  EXPECT_EQ(nullptr, md5);
  EVP_MD_free(md5);
  EVP_MD* sha = EVP_MD_fetch(nullptr, "SHA2-256", nullptr);
  ASSERT_NE(nullptr, sha);
  EXPECT_STREQ("fips", OSSL_PROVIDER_get0_name(EVP_MD_get0_provider(sha)));
  EVP_MD_free(sha);

  // The default TLS settings are all approved: a mutual TLS handshake works.
  luxir::test::TlsTestCerts certs;
  auto serverCtx = luxir::makeServerTlsContext(certs.server(/*mutual=*/true));
  auto clientCtx = luxir::makeClientTlsContext(certs.client(/*withCert=*/true));
  net::io_context io;
  tcp::acceptor acceptor(io, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
  boost::system::error_code serverError;
  std::thread server([&] {
    net::ssl::stream<tcp::socket> stream(acceptor.accept(), *serverCtx);
    stream.handshake(net::ssl::stream_base::server, serverError);
  });
  net::ssl::stream<tcp::socket> client(io, *clientCtx);
  luxir::setClientHost(client.native_handle(), "127.0.0.1");
  client.next_layer().connect(acceptor.local_endpoint());
  boost::system::error_code clientError;
  client.handshake(net::ssl::stream_base::client, clientError);
  server.join();
  EXPECT_FALSE(clientError) << clientError.message();
  EXPECT_FALSE(serverError) << serverError.message();
}
