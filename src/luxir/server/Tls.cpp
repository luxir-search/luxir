// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/server/Tls.h"

#include <stdexcept>

#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>

namespace luxir {

namespace ssl = boost::asio::ssl;

namespace {

[[noreturn]] void fail(const std::string& what) {
  std::string reason;
  if (unsigned long e = ERR_get_error()) {
    char buf[256];
    ERR_error_string_n(e, buf, sizeof(buf));
    reason = std::string(": ") + buf;
  }
  ERR_clear_error();
  throw std::runtime_error("TLS: " + what + reason);
}

// Protocol floor, suites, and options common to both ends.
void configureCommon(ssl::context& ctx, const TlsConfig& config) {
  SSL_CTX* c = ctx.native_handle();
  int floor = config.min_version == "1.3" ? TLS1_3_VERSION : TLS1_2_VERSION;
  if (SSL_CTX_set_min_proto_version(c, floor) != 1) fail("cannot set min-version " + config.min_version);
  SSL_CTX_set_options(c, SSL_OP_NO_COMPRESSION | SSL_OP_NO_RENEGOTIATION);
  if (SSL_CTX_set_cipher_list(c, config.ciphers.c_str()) != 1) fail("no usable cipher in '" + config.ciphers + "'");
  if (SSL_CTX_set_ciphersuites(c, config.ciphersuites.c_str()) != 1) {
    fail("no usable TLS 1.3 suite in '" + config.ciphersuites + "'");
  }
}

void loadIdentity(ssl::context& ctx, const TlsConfig& config, const std::string& prefix) {
  SSL_CTX* c = ctx.native_handle();
  if (SSL_CTX_use_certificate_chain_file(c, config.cert.c_str()) != 1) fail("cannot load " + prefix + ".cert " + config.cert);
  if (SSL_CTX_use_PrivateKey_file(c, config.key.c_str(), SSL_FILETYPE_PEM) != 1) fail("cannot load " + prefix + ".key " + config.key);
  if (SSL_CTX_check_private_key(c) != 1) fail(prefix + ".key does not match " + prefix + ".cert");
}

}  // namespace

std::shared_ptr<ssl::context> makeServerTlsContext(const TlsConfig& config) {
  auto ctx = std::make_shared<ssl::context>(ssl::context::tls_server);
  configureCommon(*ctx, config);
  SSL_CTX* c = ctx->native_handle();
  SSL_CTX_set_options(c, SSL_OP_CIPHER_SERVER_PREFERENCE);
  loadIdentity(*ctx, config, "tls");
  if (!config.ca.empty()) {
    if (SSL_CTX_load_verify_locations(c, config.ca.c_str(), nullptr) != 1) fail("cannot load tls.client-ca " + config.ca);
    SSL_CTX_set_verify(c, SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT, nullptr);
  }
  return ctx;
}

std::shared_ptr<ssl::context> makeClientTlsContext(const TlsConfig& config) {
  auto ctx = std::make_shared<ssl::context>(ssl::context::tls_client);
  configureCommon(*ctx, config);
  SSL_CTX* c = ctx->native_handle();
  if (!config.ca.empty()) {
    if (SSL_CTX_load_verify_locations(c, config.ca.c_str(), nullptr) != 1) fail("cannot load replication.tls.ca " + config.ca);
  } else if (SSL_CTX_set_default_verify_paths(c) != 1) {
    fail("cannot load the system trust store");
  }
  SSL_CTX_set_verify(c, SSL_VERIFY_PEER, nullptr);
  if (config.enabled()) loadIdentity(*ctx, config, "replication.tls");
  return ctx;
}

void setClientHost(SSL* ssl, const std::string& host) {
  // SNI is for names only; an IP literal is checked against the certificate's
  // IP SANs instead.
  ASN1_OCTET_STRING* ip = a2i_IPADDRESS(host.c_str());
  if (ip) {
    ASN1_OCTET_STRING_free(ip);
    if (X509_VERIFY_PARAM_set1_ip_asc(SSL_get0_param(ssl), host.c_str()) != 1) fail("bad address " + host);
    return;
  }
  if (SSL_set_tlsext_host_name(ssl, host.c_str()) != 1) fail("cannot set SNI " + host);
  if (SSL_set1_host(ssl, host.c_str()) != 1) fail("cannot set host " + host);
}

}  // namespace luxir
