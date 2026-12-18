// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "S3FaultProxy.h"

#include <algorithm>
#include <atomic>
#include <boost/asio.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <charconv>
#include <deque>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>

namespace luxir::test {
namespace net = boost::asio;
namespace http = boost::beast::http;
using tcp = net::ip::tcp;
using Error = boost::system::error_code;

struct S3FaultProxy::Impl {
  struct Rule {
    Fault fault;
    std::chrono::milliseconds delay;
    unsigned status = 0;
    std::string body = "";
    std::string region = "";
    bool truncated = false;
    std::string_view method = ""; // Empty matches every method.
    std::string keyPrefix = "";
  };
  struct Connection;
  std::atomic<size_t> active = 0;           // Remains alive until queued connections are destroyed.
  net::io_context io;
  tcp::acceptor listener = tcp::acceptor(io, tcp::endpoint(net::ip::address_v4::loopback(), 0));
  std::optional<tcp::endpoint> upstream;
  const unsigned short port = listener.local_endpoint().port();
  std::mutex mutex;
  std::deque<Rule> rules;
  std::vector<std::string> putKeys;
  std::vector<unsigned> faultReplies;
  size_t drops = 0;                        // Connections closed without reading a header.
  std::atomic<size_t> seen = 0;
  std::atomic<size_t> paused = 0;
  std::atomic<size_t> faultedPuts = 0;
  std::atomic<size_t> puts = 0, gets = 0, heads = 0, lists = 0;
  std::atomic<size_t> connected = 0;
  std::vector<std::weak_ptr<Connection>> delayed;
  std::thread thread;

  explicit Impl(std::string_view endpoint) {
    if (!endpoint.empty()) {
      if (!endpoint.starts_with("http://")) throw std::invalid_argument("S3 fault proxy requires an HTTP origin");
      endpoint.remove_prefix(7);
      auto split = endpoint.rfind(':');
      auto host = endpoint.substr(0, split);
      auto service = split == endpoint.npos ? "80" : endpoint.substr(split + 1);
      auto addresses = tcp::resolver(io).resolve(tcp::v4(), host, service);
      upstream = addresses.begin()->endpoint();
    }
    accept();
    thread = std::thread([this] { io.run(); });
  }

  ~Impl() {
    io.stop();
    thread.join();
  }

  void accept();
};

struct S3FaultProxy::Impl::Connection : std::enable_shared_from_this<Connection> {
  Impl& proxy;
  tcp::socket client;
  tcp::socket server;
  net::steady_timer timer;
  net::streambuf header = net::streambuf(64 << 10);
  boost::beast::flat_buffer buffer;
  std::string request;
  std::string rawReply;                     // A deliberately truncated HTTP message.
  std::optional<Rule> rule;
  std::optional<http::response_parser<http::string_body>> parser;
  http::response<http::string_body> reply;
  bool active = false;

  Connection(Impl& proxy, tcp::socket client)
      : proxy(proxy), client(std::move(client)), server(proxy.io), timer(proxy.io) {}

  ~Connection() { finishRequest(); }

  void finishRequest() {
    if (active) {
      --proxy.active;
      active = false;
    }
  }

  void read() {
    net::async_read_until(client, header, "\r\n\r\n", [self = shared_from_this()](Error error, size_t bytes) {
      if (error) return;
      self->request.resize(bytes);
      net::buffer_copy(net::buffer(self->request), self->header.data(), bytes);
      self->header.consume(bytes);
      self->readRequestBody();
    });
  }

  void readRequestBody() {
    auto requestLine = std::string_view(request).substr(0, request.find("\r\n"));
    {
      std::lock_guard lock(proxy.mutex);
      rule.reset();
      auto method = requestLine.substr(0, requestLine.find(' '));
      auto target = requestLine.substr(method.size() + 1);
      target = target.substr(0, target.find(' '));
      auto basename = target.substr(target.rfind('/') + 1);
      if (method == "PUT") proxy.putKeys.emplace_back(target);
      auto match = std::ranges::find_if(proxy.rules, [&](const auto& candidate) {
        return candidate.method.empty() || (method == candidate.method && basename.starts_with(candidate.keyPrefix));
      });
      if (match != proxy.rules.end()) {
        if (match->method == "PUT") ++proxy.faultedPuts;
        rule = std::move(*match);
        proxy.rules.erase(match);
      }
    }
    active = true;
    ++proxy.active;
    ++proxy.seen;
    if (requestLine.starts_with("PUT ")) ++proxy.puts;
    if (requestLine.starts_with("GET ")) {
      if (requestLine.find("list-type=2") != requestLine.npos) ++proxy.lists;
      else ++proxy.gets;
    }
    if (requestLine.starts_with("HEAD ")) ++proxy.heads;
    size_t length = 0;
    std::string_view lines(request);
    auto eol = lines.find("\r\n");
    while (eol != lines.npos) {
      lines.remove_prefix(eol + 2);
      eol = lines.find("\r\n");
      auto line = lines.substr(0, eol);
      auto colon = line.find(':');
      if (colon == line.npos || !boost::beast::iequals(line.substr(0, colon), "Content-Length")) continue;
      auto value = line.substr(colon + 1);
      auto first = value.find_first_not_of(" \t");
      if (first == value.npos) return;
      value.remove_prefix(first);
      auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), length);
      if (error != std::errc() || end != value.data() + value.size() || length > (32 << 20)) return;
      break;
    }
    if (rule && rule->fault == CLOSE_IN_REQUEST_BODY) length /= 2;
    auto headerSize = request.size();
    auto buffered = std::min(length, header.size());
    request.resize(headerSize + length);
    net::buffer_copy(net::buffer(request.data() + headerSize, buffered), header.data(), buffered);
    header.consume(buffered);
    if (buffered == length) {
      dispatch();
    } else {
      net::async_read(client, net::buffer(request.data() + headerSize + buffered, length - buffered),
          [self = shared_from_this()](Error error, size_t) { if (!error) self->dispatch(); });
    }
  }

  void dispatch() {
    if (rule && rule->fault == CLOSE_BEFORE_REPLY) return;
    auto status = http::status::unknown;
    if (rule) {
      switch (rule->fault) {
      case UNAVAILABLE: status = http::status::service_unavailable; break;
      case THROTTLED: status = http::status::too_many_requests; break;
      case TIMED_OUT: status = http::status::request_timeout; break;
      case REDIRECT: status = http::status::moved_permanently; break;
      default: break;
      }
    }
    if (rule && rule->fault == RESPONSE) status = (http::status)rule->status;
    if (status != http::status::unknown) {
      reply = http::response<http::string_body>(status, 11);
      if (rule->fault == RESPONSE) {
        if (!request.starts_with("HEAD ")) reply.body() = rule->body;
        if (!rule->region.empty()) reply.set("x-amz-bucket-region", rule->region);
      }
      reply.prepare_payload();
      if (rule->truncated) {
        reply.content_length(reply.body().size() + 100);
        reply.keep_alive(false);
      }
      send();
    } else if (rule && (rule->fault == DELAY || rule->fault == CLOSE_AND_DELAY || rule->fault == DELAY_AND_DROP)) {
      if (rule->fault == CLOSE_AND_DELAY) {
        Error ignored;
        client.close(ignored);
      }
      pause();
    } else {
      forward();
    }
  }

  void pause() {
    proxy.delayed.push_back(shared_from_this());
    timer.expires_after(rule->delay);
    timer.async_wait([self = shared_from_this()](Error error) { if (!error) self->resume(); });
    ++proxy.paused;
  }

  void resume() {
    if (rule->fault == DELAY_REPLY) send();
    else if (rule->fault == DELAY_AND_DROP) {
      Error ignored;
      client.close(ignored);
    } else forward();
  }

  void forward() {
    if (!proxy.upstream) return;
    if (server.is_open()) writeUpstream();
    else server.async_connect(*proxy.upstream, [self = shared_from_this()](Error error) {
      if (!error) self->writeUpstream();
    });
  }

  void writeUpstream() {
    // Forward the original bytes, including Host and all SigV4 headers.
    net::async_write(server, net::buffer(request), [self = shared_from_this()](Error error, size_t) {
      if (error || (self->rule && self->rule->fault == CLOSE_IN_REQUEST_BODY)) return;
      self->parser.emplace();
      self->parser->body_limit(16 << 20);
      self->parser->skip(self->request.starts_with("HEAD "));
      http::async_read(self->server, self->buffer, *self->parser, [self](Error error, size_t) {
        if (!error) self->received();
      });
    });
  }

  void received() {
    if (rule && !rule->method.empty()) {
      std::lock_guard lock(proxy.mutex);
      proxy.faultReplies.push_back(parser->get().result_int());
    }
    if (rule && rule->fault == LOSE_REPLY) return;
    if (rule && rule->fault == RESPOND_AFTER_APPLY) {
      reply = http::response<http::string_body>((http::status)rule->status, 11);
      if (auto tag = parser->get()[http::field::etag]; !tag.empty()) reply.set(http::field::etag, tag);
      reply.body() = std::move(rule->body);
      reply.prepare_payload();
      reply.keep_alive(false);
      send();
      return;
    }
    reply = parser->release();
    // Persistence is hop by hop. A gateway that closes its socket can still
    // sit behind a persistent client connection, including the stale-socket test.
    if (!reply.keep_alive()) {
      Error ignored;
      server.close(ignored);
      reply.keep_alive(true);
      if (!reply.has_content_length() && !reply.chunked() && !request.starts_with("HEAD ")) reply.prepare_payload();
    }
    if (rule && reply.result() == http::status::partial_content) {
      if (rule->fault == RANGE_INTERVAL || rule->fault == RANGE_TOTAL) {
        auto value = std::string(reply[http::field::content_range]);
        if (rule->fault == RANGE_INTERVAL) value.replace(6, value.find('-') - 6, "9999999");
        else value.replace(value.find('/') + 1, std::string::npos, "9999999");
        reply.set(http::field::content_range, value);
      } else if (rule->fault == CLOSE_BEFORE_BODY || rule->fault == CLOSE_IN_BODY) {
        reply.chunked(false);
        reply.content_length(reply.body().size());
        // The retry has to overwrite the bytes already copied into the destination.
        if (rule->fault == CLOSE_IN_BODY && !reply.body().empty()) reply.body()[0] = '!';
        std::ostringstream stream;
        stream << reply;
        rawReply = std::move(stream).str();
        rawReply.resize(rawReply.find("\r\n\r\n") + 4 + (rule->fault == CLOSE_IN_BODY ? reply.body().size() / 2 : 0));
        net::async_write(client, net::buffer(rawReply), [self = shared_from_this()](Error, size_t) {});
        return;
      }
    }
    if (rule && rule->fault == DELAY_REPLY) pause();
    else send();
  }

  void send() {
    http::async_write(client, reply, [self = shared_from_this()](Error error, size_t) {
      self->finishRequest();
      if (!error && self->reply.keep_alive()) self->read();
    });
  }
};

void S3FaultProxy::Impl::accept() {
  listener.async_accept([this](Error error, tcp::socket socket) {
    if (error) return;
    ++connected;
    bool drop = false;
    {
      std::lock_guard lock(mutex);
      if (drops) { --drops; drop = true; }
    }
    if (!drop) std::make_shared<Connection>(*this, std::move(socket))->read();
    accept();
  });
}

S3FaultProxy::S3FaultProxy(std::string_view upstream) : impl(std::make_unique<Impl>(upstream)) {}
S3FaultProxy::~S3FaultProxy() = default;
std::string S3FaultProxy::endpoint() const { return "http://127.0.0.1:" + std::to_string(impl->port); }
void S3FaultProxy::next(Fault fault, size_t count, std::chrono::milliseconds delay) {
  std::lock_guard lock(impl->mutex);
  for (size_t i = 0; i < count; ++i) impl->rules.push_back({fault, delay});
}
void S3FaultProxy::nextPut(std::string_view prefix, Fault fault, unsigned status) {
  std::lock_guard lock(impl->mutex);
  impl->rules.push_back({.fault = fault, .delay = std::chrono::hours(1), .status = status,
                         .method = "PUT", .keyPrefix = std::string(prefix)});
}
void S3FaultProxy::nextDelete(std::string_view prefix, Fault fault) {
  std::lock_guard lock(impl->mutex);
  impl->rules.push_back({.fault = fault, .delay = std::chrono::hours(1), .method = "DELETE", .keyPrefix = std::string(prefix)});
}
std::vector<std::string> S3FaultProxy::putKeys() const {
  std::lock_guard lock(impl->mutex);
  return impl->putKeys;
}
std::vector<unsigned> S3FaultProxy::faultReplies() const {
  std::lock_guard lock(impl->mutex);
  return impl->faultReplies;
}
size_t S3FaultProxy::pausedRequests() const { return impl->paused.load(); }
size_t S3FaultProxy::faultedPuts() const { return impl->faultedPuts.load(); }
void S3FaultProxy::respond(unsigned status, std::string body, std::string region, bool truncated) {
  std::lock_guard lock(impl->mutex);
  impl->rules.push_back({RESPONSE, {}, status, std::move(body), std::move(region), truncated});
}
void S3FaultProxy::respondAfterApply(unsigned status, std::string body) {
  std::lock_guard lock(impl->mutex);
  impl->rules.push_back({RESPOND_AFTER_APPLY, {}, status, std::move(body)});
}

void S3FaultProxy::releaseDelayed() {
  net::post(impl->io, [proxy = impl.get()] {
    for (auto& delayed : std::exchange(proxy->delayed, {})) {
      if (auto conn = delayed.lock(); conn && conn->timer.cancel()) conn->resume();
    }
  });
}
void S3FaultProxy::dropConnections(size_t count) {
  std::lock_guard lock(impl->mutex);
  impl->drops += count;
}
S3FaultProxy::Counts S3FaultProxy::counts() const {
  return {impl->puts.load(), impl->gets.load(), impl->heads.load(), impl->lists.load()};
}
size_t S3FaultProxy::requests() const { return impl->seen.load(); }
size_t S3FaultProxy::connections() const { return impl->connected.load(); }
size_t S3FaultProxy::inFlight() const { return impl->active.load(); }

} // namespace luxir::test
