// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "S3FaultProxy.h"
#include "luxir/store/object/Crc64Nvme.h"
#include "luxir/store/object/S3List.h"

#include <algorithm>
#include <atomic>
#include <boost/asio.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <charconv>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>

namespace luxir::test {
namespace net = boost::asio;
namespace http = boost::beast::http;
using tcp = net::ip::tcp;
using Error = boost::system::error_code;

namespace {
constexpr size_t bodyCap = 32 << 20;
constexpr size_t relayBytes = 64 << 10;

std::optional<std::string_view> queryField(std::string_view query, std::string_view name) {
  while (!query.empty()) {
    auto amp = query.find('&');
    auto item = query.substr(0, amp);
    auto equal = item.find('=');
    if (item.substr(0, equal) == name) return equal == item.npos ? std::string_view() : item.substr(equal + 1);
    if (amp == query.npos) break;
    query.remove_prefix(amp + 1);
  }
  return {};
}

std::string_view field(std::string_view headers, std::string_view name) {
  for (auto eol = headers.find("\r\n"); eol != headers.npos; eol = headers.find("\r\n")) {
    auto line = headers.substr(0, eol);
    headers.remove_prefix(eol + 2);
    auto colon = line.find(':');
    if (colon == line.npos || !boost::beast::iequals(line.substr(0, colon), name)) continue;
    auto value = line.substr(colon + 1);
    auto first = value.find_first_not_of(" \t");
    return first == value.npos ? std::string_view() : value.substr(first);
  }
  return {};
}

std::optional<S3FaultProxy::Request::Range> byteRange(std::string_view value) {
  if (!value.starts_with("bytes=")) return {};
  value.remove_prefix(6);
  auto dash = value.find('-');
  if (dash == value.npos) return {};
  uint64_t first = 0, last = 0;
  auto a = std::from_chars(value.data(), value.data() + dash, first);
  auto b = std::from_chars(value.data() + dash + 1, value.data() + value.size(), last);
  if (a.ec != std::errc() || a.ptr != value.data() + dash || b.ec != std::errc() ||
      b.ptr != value.data() + value.size() || last < first || last - first == UINT64_MAX) return {};
  return S3FaultProxy::Request::Range{first, last - first + 1};
}

// The client only sees a dropped connection, which looks like a server fault.
void report(std::string_view action, Error error) {
  std::cerr << "S3 fault proxy: cannot " << action << ": " << error.message() << std::endl;
}
} // namespace

struct S3FaultProxy::Impl {
  struct Rule {
    Fault fault;
    std::chrono::milliseconds delay;
    unsigned status = 0;
    std::string body = "";
    std::string region = "";
    bool truncated = false;
    Match match = {};
    std::string keyPrefix = ""; // Used by the basename selectors.
    Headers headers = {};
  };
  struct Signer {
    std::string label;
    std::string expectedToken; // Empty for key-only tracing.
  };
  struct Connection;
  std::atomic<size_t> active = 0;           // Remains alive until queued connections are destroyed.
  net::io_context io;
  tcp::acceptor listener = tcp::acceptor(io, tcp::endpoint(net::ip::address_v4::loopback(), 0));
  net::steady_timer acceptRetry = net::steady_timer(io);
  std::optional<tcp::endpoint> upstream;
  const unsigned short port = listener.local_endpoint().port();
  std::mutex mutex;
  std::deque<Rule> rules;
  std::vector<std::string> putKeys;
  std::vector<unsigned> faultReplies;
  std::vector<Request> trace;
  std::map<std::string, Signer> signers; // Access key to its trace label and optional synthetic token.
  std::map<std::pair<std::string, std::string>, size_t> attempts;
  size_t drops = 0;                        // Connections closed without reading a header.
  std::atomic<size_t> seen = 0;
  std::atomic<size_t> paused = 0;
  std::atomic<size_t> faultedPuts = 0;
  std::atomic<size_t> puts = 0, gets = 0, heads = 0, lists = 0;
  std::atomic<size_t> posts = 0, proofHeads = 0, aborts = 0, removes = 0;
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
  std::optional<http::response_parser<http::empty_body>> responseHeader;
  std::optional<http::response_parser<http::string_body>> parser;
  std::optional<http::response_serializer<http::empty_body>> relayHeader;
  http::response<http::string_body> reply;
  size_t traceIndex = 0;
  std::unique_ptr<char[]> relayBuffer;
  size_t remaining = 0;
  Crc64Nvme requestCrc;
  bool largeRequest = false;
  bool largeReply = false;
  bool truncatedReply = false;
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
      self->largeReply = false;
      self->truncatedReply = false;
      self->request.resize(bytes);
      net::buffer_copy(net::buffer(self->request), self->header.data(), bytes);
      self->header.consume(bytes);
      self->readRequestBody();
    });
  }

  void readRequestBody() {
    auto requestLine = std::string_view(request).substr(0, request.find("\r\n"));
    auto space = requestLine.find(' ');
    if (space == requestLine.npos) return;
    auto method = requestLine.substr(0, space);
    auto target = requestLine.substr(space + 1);
    target = target.substr(0, target.find(' '));
    auto question = target.find('?');
    auto path = target.substr(0, question);
    auto key = path.substr(path.rfind('/') + 1);
    auto query = question == target.npos ? std::string_view() : target.substr(question + 1);
    Request observed{std::string(method), std::string(path), std::string(queryField(query, "uploadId").value_or(""))};
    observed.uploads = queryField(query, "uploads").has_value();
    if (auto part = queryField(query, "partNumber")) {
      auto [end, error] = std::from_chars(part->data(), part->data() + part->size(), observed.partNumber);
      if (error != std::errc() || end != part->data() + part->size()) return;
    }
    observed.checksumHead = method == "HEAD" && boost::beast::iequals(field(request, "x-amz-checksum-mode"), "ENABLED");
    observed.range = byteRange(field(request, "Range"));
    if (auto value = field(request, "Content-Length"); !value.empty()) {
      auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), observed.length);
      if (error != std::errc() || end != value.data() + value.size()) return;
    }
    auto length = observed.length;
    {
      std::lock_guard lock(proxy.mutex);
      rule.reset();
      if (auto signer = field(request, "Authorization"); !proxy.signers.empty() && signer.contains("Credential=")) {
        signer.remove_prefix(signer.find("Credential=") + 11);
        auto known = proxy.signers.find(std::string(signer.substr(0, signer.find('/'))));
        if (known != proxy.signers.end()) {
          const auto& [label, expectedToken] = known->second;
          observed.signer = label;
          observed.tokenMatches = !expectedToken.empty() && field(request, "x-amz-security-token") == expectedToken;
        }
      }
      if (method == "PUT") proxy.putKeys.emplace_back(target);
      observed.attempt = ++proxy.attempts[{std::string(method), std::string(target)}];
      auto match = std::ranges::find_if(proxy.rules, [&](const auto& candidate) {
        auto& selector = candidate.match;
        return (selector.method.empty() || method == selector.method) &&
            (selector.path.empty() || path == selector.path) && key.starts_with(candidate.keyPrefix) &&
            (!selector.uploads || observed.uploads == *selector.uploads) &&
            (!selector.uploadId || observed.uploadId == *selector.uploadId) &&
            (!selector.partNumber || observed.partNumber == *selector.partNumber) &&
            (!selector.attempt || observed.attempt == selector.attempt) &&
            (!selector.offset || (observed.range && observed.range->offset == *selector.offset)) &&
            (!selector.ranged || observed.range.has_value() == *selector.ranged) &&
            (!selector.proof || observed.checksumHead == *selector.proof) &&
            (!selector.abort || !observed.uploadId.empty() == *selector.abort);
      });
      if (match != proxy.rules.end()) {
        if (match->match.method == "PUT") ++proxy.faultedPuts;
        rule = std::move(*match);
        proxy.rules.erase(match);
      }
      traceIndex = proxy.trace.size();
      proxy.trace.push_back(observed);
    }
    active = true;
    ++proxy.active;
    ++proxy.seen;
    if (method == "PUT") ++proxy.puts;
    if (method == "POST") ++proxy.posts;
    if (method == "GET") {
      if (queryField(query, "list-type") == "2") ++proxy.lists;
      else ++proxy.gets;
    }
    if (method == "HEAD") ++proxy.heads;
    if (observed.checksumHead) ++proxy.proofHeads;
    if (method == "DELETE") {
      if (observed.uploadId.empty()) ++proxy.removes;
      else ++proxy.aborts;
    }
    largeRequest = length > bodyCap;
    if (rule && rule->fault == CLOSE_IN_REQUEST_BODY) length /= 2;
    if (largeRequest) {
      // Forward large bodies with backpressure. A late-send fault needs a retained request.
      if (rule && rule->fault == CLOSE_AND_DELAY) return;
      requestCrc = Crc64Nvme();
      remaining = length;
      dispatch();
      return;
    }
    auto headerSize = request.size();
    auto buffered = std::min(length, header.size());
    request.resize(headerSize + length);
    net::buffer_copy(net::buffer(request.data() + headerSize, buffered), header.data(), buffered);
    header.consume(buffered);
    if (buffered == length) {
      bufferedBody(headerSize);
    } else {
      net::async_read(client, net::buffer(request.data() + headerSize + buffered, length - buffered),
          [self = shared_from_this(), headerSize](Error error, size_t) { if (!error) self->bufferedBody(headerSize); });
    }
  }

  void bufferedBody(size_t headerSize) {
    recordBody(Crc64Nvme::digest(std::as_bytes(std::span(request).subspan(headerSize))));
    dispatch();
  }

  void recordBody(uint64_t crc) {
    std::lock_guard lock(proxy.mutex);
    proxy.trace[traceIndex].bodyCrc = crc;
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
      {
        std::lock_guard lock(proxy.mutex);
        proxy.trace[traceIndex].injectedStatus = (unsigned)status;
      }
      reply = http::response<http::string_body>(status, 11);
      if (rule->fault == RESPONSE) {
        if (!request.starts_with("HEAD ")) reply.body() = rule->body;
        if (!rule->region.empty()) reply.set("x-amz-bucket-region", rule->region);
        for (const auto& [name, value] : rule->headers) reply.insert(name, value);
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
    if (rule->fault == DELAY_REPLY) {
      if (largeReply) sendLargeReply();
      else send();
    }
    else if (rule->fault == DELAY_AND_DROP) {
      Error ignored;
      client.close(ignored);
    } else if (rule->fault == DELAY && rule->status) {
      rule->fault = RESPONSE;
      dispatch();
    } else forward();
  }

  void forward() {
    if (!proxy.upstream) return;
    if (server.is_open()) writeUpstream();
    else server.async_connect(*proxy.upstream, [self = shared_from_this()](Error error) {
      if (error) report("connect to the S3 server", error);
      else self->writeUpstream();
    });
  }

  void writeUpstream() {
    // Forward the original bytes, including Host and all SigV4 headers.
    net::async_write(server, net::buffer(request), [self = shared_from_this()](Error error, size_t) {
      if (error) return;
      if (self->largeRequest) self->relay(true);
      else self->readUpstream();
    });
  }

  void relay(bool upload) {
    if (!remaining) {
      if (upload) {
        recordBody(requestCrc.value());
        readUpstream();
      } else {
        finishRequest();
        if (!truncatedReply && responseHeader->get().keep_alive()) read();
      }
      return;
    }
    if (!relayBuffer) relayBuffer = std::make_unique_for_overwrite<char[]>(relayBytes);
    auto size = std::min(remaining, relayBytes);
    auto takeBuffered = [&](auto& buffered) {
      auto copied = net::buffer_copy(net::buffer(relayBuffer.get(), size), buffered.data());
      buffered.consume(copied);
      return copied;
    };
    auto copied = upload ? takeBuffered(header) : takeBuffered(buffer);
    if (copied) {
      relayWrite(upload, copied);
      return;
    }
    auto& from = upload ? client : server;
    from.async_read_some(net::buffer(relayBuffer.get(), size), [self = shared_from_this(), upload](Error error, size_t bytes) {
      if (!error) self->relayWrite(upload, bytes);
    });
  }

  void relayWrite(bool upload, size_t bytes) {
    auto chunk = std::span(relayBuffer.get(), bytes);
    if (upload) requestCrc.update(std::as_bytes(chunk));
    auto& to = upload ? server : client;
    net::async_write(to, net::buffer(chunk.data(), chunk.size()), [self = shared_from_this(), upload](Error error, size_t sent) {
      if (error) return;
      self->remaining -= sent;
      self->relay(upload);
    });
  }

  void readUpstream() {
    if (rule && rule->fault == CLOSE_IN_REQUEST_BODY) return;
    relayHeader.reset();
    responseHeader.emplace();
    responseHeader->body_limit(boost::none);
    responseHeader->skip(request.starts_with("HEAD "));
    http::async_read_header(server, buffer, *responseHeader, [self = shared_from_this()](Error error, size_t) {
      if (!error) self->receivedHeader();
    });
  }

  void receivedHeader() {
    auto length = responseHeader->content_length().value_or(0);
    if (!request.starts_with("HEAD ") && length > bodyCap) {
      largeReply = true;
      if (recordReply(responseHeader->get().result_int(), {})) return;
      remaining = (size_t)length;
      if (rule && (rule->fault == CLOSE_BEFORE_BODY || rule->fault == CLOSE_IN_BODY)) {
        truncatedReply = true;
        remaining = rule->fault == CLOSE_BEFORE_BODY ? 0 : remaining / 2;
      }
      if (rule && rule->fault == DELAY_REPLY) pause();
      else sendLargeReply();
      return;
    }
    parser.emplace(std::move(*responseHeader));
    parser->body_limit(bodyCap);
    http::async_read(server, buffer, *parser, [self = shared_from_this()](Error error, size_t) {
      if (!error) self->received();
    });
  }

  void sendLargeReply() {
    auto& header = responseHeader->get();
    if (truncatedReply) header.keep_alive(false);
    relayHeader.emplace(header);
    http::async_write_header(client, *relayHeader, [self = shared_from_this()](Error error, size_t) {
      if (!error) self->relay(false);
    });
  }

  bool recordReply(unsigned status, std::string_view body) {
    std::lock_guard lock(proxy.mutex);
    auto& observed = proxy.trace[traceIndex];
    observed.upstreamStatus = status;
    if (status >= 400) observed.upstreamCode = s3::errorCode(body);
    if (observed.uploads && observed.method == "POST" && status == 200) {
      constexpr std::string_view start = "<UploadId>";
      if (auto from = body.find(start); from != body.npos) {
        body.remove_prefix(from + start.size());
        observed.initiatedId = body.substr(0, body.find("</UploadId>"));
      }
    }
    if (rule && !rule->match.method.empty()) proxy.faultReplies.push_back(status);
    return observed.lostReply = rule && rule->fault == LOSE_REPLY;
  }

  void received() {
    if (recordReply(parser->get().result_int(), parser->get().body())) return;
    if (rule && rule->fault == RESPOND_AFTER_APPLY) {
      reply = http::response<http::string_body>((http::status)rule->status, 11);
      if (auto tag = parser->get()[http::field::etag]; !tag.empty()) reply.set(http::field::etag, tag);
      reply.body() = std::move(rule->body);
      reply.prepare_payload();
      reply.keep_alive(false);
      send();
      return;
    }
    auto length = parser->content_length().value_or(0);
    reply = parser->release();
    if (rule && rule->fault == OMIT_CHECKSUM) reply.erase("x-amz-checksum-crc64nvme");
    if (rule && rule->fault == COMPOSITE_CHECKSUM) reply.set("x-amz-checksum-type", "COMPOSITE");
    if (rule && rule->fault == WRONG_CHECKSUM) reply.set("x-amz-checksum-crc64nvme", "AAAAAAAAAAA=");
    if (rule && rule->fault == WRONG_LENGTH) reply.content_length(length + 1);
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
    if (error) {
      report("accept a connection", error);
      acceptRetry.expires_after(std::chrono::milliseconds(10));
      acceptRetry.async_wait([this](Error) { accept(); });
      return;
    }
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
void S3FaultProxy::next(Match match, Fault fault, unsigned status, std::string body, Headers headers) {
  std::lock_guard lock(impl->mutex);
  impl->rules.push_back({.fault = fault, .delay = std::chrono::hours(1), .status = status,
                         .body = std::move(body), .match = std::move(match), .headers = std::move(headers)});
}
void S3FaultProxy::nextPut(std::string_view prefix, Fault fault, unsigned status) {
  std::lock_guard lock(impl->mutex);
  impl->rules.push_back({.fault = fault, .delay = std::chrono::hours(1), .status = status,
                         .match = {.method = "PUT"}, .keyPrefix = std::string(prefix)});
}
void S3FaultProxy::nextDelete(std::string_view prefix, Fault fault) {
  std::lock_guard lock(impl->mutex);
  impl->rules.push_back({.fault = fault, .delay = std::chrono::hours(1),
                         .match = {.method = "DELETE", .uploadId = ""}, .keyPrefix = std::string(prefix)});
}
size_t S3FaultProxy::pending() const {
  std::lock_guard lock(impl->mutex);
  return impl->rules.size();
}
std::vector<std::string> S3FaultProxy::putKeys() const {
  std::lock_guard lock(impl->mutex);
  return impl->putKeys;
}
std::vector<unsigned> S3FaultProxy::faultReplies() const {
  std::lock_guard lock(impl->mutex);
  return impl->faultReplies;
}
std::vector<S3FaultProxy::Request> S3FaultProxy::trace() const {
  std::lock_guard lock(impl->mutex);
  return impl->trace;
}
void S3FaultProxy::labelSigner(std::string accessKey, std::string label, std::string expectedToken) {
  std::lock_guard lock(impl->mutex);
  impl->signers[std::move(accessKey)] = {std::move(label), std::move(expectedToken)};
}
size_t S3FaultProxy::pausedRequests() const { return impl->paused.load(); }
size_t S3FaultProxy::faultedPuts() const { return impl->faultedPuts.load(); }
void S3FaultProxy::respond(unsigned status, std::string body, std::string region, bool truncated, Headers headers) {
  std::lock_guard lock(impl->mutex);
  impl->rules.push_back({.fault = RESPONSE, .delay = {}, .status = status, .body = std::move(body),
                         .region = std::move(region), .truncated = truncated, .headers = std::move(headers)});
}
void S3FaultProxy::respondAfterApply(unsigned status, std::string body) {
  std::lock_guard lock(impl->mutex);
  impl->rules.push_back({RESPOND_AFTER_APPLY, {}, status, std::move(body)});
}

void S3FaultProxy::releaseDelayed(size_t count) {
  net::post(impl->io, [proxy = impl.get(), count]() mutable {
    for (auto& delayed : std::exchange(proxy->delayed, {})) {
      if (auto conn = delayed.lock()) {
        if (!count) proxy->delayed.push_back(delayed);
        else if (conn->timer.cancel()) {
          --count;
          conn->resume();
        }
      }
    }
  });
}
void S3FaultProxy::dropConnections(size_t count) {
  std::lock_guard lock(impl->mutex);
  impl->drops += count;
}
S3FaultProxy::Counts S3FaultProxy::counts() const {
  return {impl->puts.load(), impl->gets.load(), impl->heads.load(), impl->lists.load(), impl->posts.load(),
          impl->proofHeads.load(), impl->aborts.load(), impl->removes.load()};
}
size_t S3FaultProxy::requests() const { return impl->seen.load(); }
size_t S3FaultProxy::connections() const { return impl->connected.load(); }
size_t S3FaultProxy::inFlight() const { return impl->active.load(); }

} // namespace luxir::test
