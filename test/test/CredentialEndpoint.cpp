// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CredentialEndpoint.h"
#include "luxir/server/Tls.h"

#include <atomic>
#include <boost/asio.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/http.hpp>
#include <deque>
#include <format>
#include <mutex>
#include <thread>

namespace luxir::test {
namespace net = boost::asio;
namespace http = boost::beast::http;
using tcp = net::ip::tcp;
using Error = boost::system::error_code;

struct CredentialEndpoint::Impl {
  struct Connection;
  std::shared_ptr<net::ssl::context> tls; // Outlives all accepted streams.
  net::io_context io;
  tcp::acceptor listener = tcp::acceptor(io, tcp::endpoint(net::ip::address_v4::loopback(), 0));
  const unsigned short port = listener.local_endpoint().port();
  std::mutex mutex;
  std::deque<Reply> script;
  Reply fallback = {503};
  std::vector<Request> seen;
  std::vector<std::shared_ptr<Connection>> parked;  // Touched by the io thread only.
  std::atomic<size_t> held = 0;
  std::thread thread;

  explicit Impl(const TlsConfig& config) : tls(config.cert.empty() ? nullptr : makeServerTlsContext(config)) {
    accept();
    thread = std::thread([this] { io.run(); });
  }

  ~Impl() {
    io.stop();
    thread.join();
  }

  void accept();
};

struct CredentialEndpoint::Impl::Connection : std::enable_shared_from_this<Connection> {
  Impl& endpoint;
  HttpStream client;
  boost::beast::flat_buffer buffer;
  http::request<http::string_body> request;
  http::response<http::string_body> reply;

  Connection(Impl& endpoint, tcp::socket client) : endpoint(endpoint), client(std::move(client), endpoint.tls.get()) {}

  void start() {
    if (client.isTls()) {
      client.async_server_handshake([self = shared_from_this()](Error error) {
        if (!error) self->read();
      });
    } else {
      read();
    }
  }

  void read() {
    http::async_read(client, buffer, request, [self = shared_from_this()](Error error, size_t) {
      if (!error) self->answer();
    });
  }

  void answer() {
    Reply scripted;
    {
      std::lock_guard lock(endpoint.mutex);
      auto header = [&](auto name) -> std::optional<std::string> {
        auto found = request.find(name);
        if (found == request.end()) return std::nullopt;
        return std::string(found->value());
      };
      Request observed{
          .target = std::string(request.target()), .authorization = header(http::field::authorization),
          .sessionToken = request.find("x-amz-security-token") != request.end(),
          .method = std::string(request.method_string()), .bodyLength = request.body().size(),
          .contentLength = header(http::field::content_length),
          .tokenTtl = header("X-aws-ec2-metadata-token-ttl-seconds"), .metadataToken = header("X-aws-ec2-metadata-token"),
          .forwardedFor = request.find("X-Forwarded-For") != request.end(),
          .body = std::move(request.body()), .contentType = header(http::field::content_type),
          .expect = request.find(http::field::expect) != request.end(),
      };
      endpoint.seen.push_back(std::move(observed));
      scripted = endpoint.fallback;
      if (!endpoint.script.empty()) {
        scripted = std::move(endpoint.script.front());
        endpoint.script.pop_front();
      }
    }
    if (scripted.disconnect) return;
    reply = http::response<http::string_body>((http::status)scripted.status, 11);
    reply.set(http::field::content_type, client.isTls() ? "text/xml" : "application/json");
    if (!scripted.location.empty()) reply.set(http::field::location, scripted.location);
    reply.body() = std::move(scripted.body);
    reply.prepare_payload();
    reply.keep_alive(false);
    if (scripted.held) {
      endpoint.parked.push_back(shared_from_this());
      ++endpoint.held;
    } else {
      send();
    }
  }

  void send() {
    http::async_write(client, reply, [self = shared_from_this()](Error error, size_t) {
      if (!error && self->client.tls) {
        self->client.tls->async_shutdown([self](Error) {});
        return;
      }
      Error ignored;
      self->client.socket().shutdown(tcp::socket::shutdown_both, ignored);
    });
  }
};

void CredentialEndpoint::Impl::accept() {
  listener.async_accept([this](Error error, tcp::socket socket) {
    if (error) return;
    std::make_shared<Connection>(*this, std::move(socket))->start();
    accept();
  });
}

CredentialEndpoint::CredentialEndpoint() : CredentialEndpoint(TlsConfig{}) {}
CredentialEndpoint::CredentialEndpoint(const TlsConfig& tls) : impl(std::make_unique<Impl>(tls)) {}
CredentialEndpoint::~CredentialEndpoint() = default;

std::string CredentialEndpoint::origin() const {
  return std::string(impl->tls ? "https" : "http") + "://127.0.0.1:" + std::to_string(impl->port);
}

std::string CredentialEndpoint::credentials(std::string_view access, std::string_view secret, std::string_view token,
                                            std::chrono::system_clock::time_point expiry) {
  return std::format(R"({{"AccessKeyId":"{}","SecretAccessKey":"{}","Token":"{}","Expiration":"{:%FT%TZ}"}})",
                     access, secret, token, std::chrono::floor<std::chrono::seconds>(expiry));
}

void CredentialEndpoint::next(Reply reply) {
  std::lock_guard lock(impl->mutex);
  impl->script.push_back(std::move(reply));
}

void CredentialEndpoint::always(Reply reply) {
  std::lock_guard lock(impl->mutex);
  impl->fallback = std::move(reply);
}

void CredentialEndpoint::release() {
  net::post(impl->io, [endpoint = impl.get()] {
    for (auto& connection : std::exchange(endpoint->parked, {})) {
      --endpoint->held;
      connection->send();
    }
  });
}

size_t CredentialEndpoint::held() const { return impl->held.load(); }

std::vector<CredentialEndpoint::Request> CredentialEndpoint::requests() const {
  std::lock_guard lock(impl->mutex);
  return impl->seen;
}

} // namespace luxir::test
