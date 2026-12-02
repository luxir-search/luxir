// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
// TLS plumbing shared by the HTTP server and the replication client.  The gRPC
// server builds its own credentials from the same TlsConfig (GRPCServer.cpp).

#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/ssl/context.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <boost/beast/ssl/ssl_stream.hpp>

#include "luxir/LuxirConfig.h"

namespace luxir {

// The server context of an HTTP listener: certificate chain and key, the
// configured protocol floor and suites, and client verification when a client
// CA is set.  Throws std::runtime_error naming the option that failed.
std::shared_ptr<boost::asio::ssl::context> makeServerTlsContext(const TlsConfig& config);

// A client context for https:// replication sources and peers.  Verifies the
// server against config.ca (or the system trust store) and presents
// config.cert when set.  Host name checks are per connection (setClientHost).
std::shared_ptr<boost::asio::ssl::context> makeClientTlsContext(const TlsConfig& config);

// Sets SNI and the expected certificate host name on a client stream.
void setClientHost(SSL* ssl, const std::string& host);

// One HTTP connection's byte stream: plain TCP or TLS over TCP, chosen when the
// connection is accepted.  It models Beast's AsyncReadStream and
// AsyncWriteStream, so the HTTP code is the same for both; socket(), the
// timeouts and the executor always refer to the underlying TCP stream.
class HttpStream {
public:
  using executor_type = boost::beast::tcp_stream::executor_type;
  using tls_stream = boost::beast::ssl_stream<boost::beast::tcp_stream>;

  std::optional<boost::beast::tcp_stream> plain;
  std::optional<tls_stream> tls;

  // ctx == nullptr: plaintext.
  HttpStream(boost::asio::ip::tcp::socket&& socket, boost::asio::ssl::context* ctx) {
    if (ctx) tls.emplace(std::move(socket), *ctx);
    else plain.emplace(std::move(socket));
  }

  bool isTls() const { return tls.has_value(); }
  boost::beast::tcp_stream& tcp() { return tls ? tls->next_layer() : *plain; }
  boost::asio::ip::tcp::socket& socket() { return tcp().socket(); }
  executor_type get_executor() { return tcp().get_executor(); }
  template <class Duration>
  void expires_after(Duration d) { tcp().expires_after(d); }
  void expires_never() { tcp().expires_never(); }

  template <class MutableBuffers, class Handler>
  void async_read_some(const MutableBuffers& buffers, Handler&& handler) {
    if (tls) tls->async_read_some(buffers, std::forward<Handler>(handler));
    else plain->async_read_some(buffers, std::forward<Handler>(handler));
  }

  template <class ConstBuffers, class Handler>
  void async_write_some(const ConstBuffers& buffers, Handler&& handler) {
    if (tls) tls->async_write_some(buffers, std::forward<Handler>(handler));
    else plain->async_write_some(buffers, std::forward<Handler>(handler));
  }

  // TLS only: the server side of the handshake.
  template <class Handler>
  void async_server_handshake(Handler&& handler) {
    tls->async_handshake(boost::asio::ssl::stream_base::server, std::forward<Handler>(handler));
  }
};

}  // namespace luxir
