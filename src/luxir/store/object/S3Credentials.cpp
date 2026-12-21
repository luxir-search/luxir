// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "S3Credentials.h"
#include "S3Curl.h"
#include "S3List.h"
#include "luxir/util/DateTime.h"
#include "luxir/util/Uuid.h"
#include "luxir/util/log.h"
#include "luxir/util/luxir_util.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <fcntl.h>
#include <glaze/glaze.hpp>
#include <initializer_list>
#include <mutex>
#include <random>
#include <ranges>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>

namespace luxir {
namespace {

// One credential value of a reply. A second one under the same name is refused: which a server meant is a guess.
struct ReplyField {
  std::string text;
  bool seen = false;
};

struct CredentialReply {
  ReplyField AccessKeyId;
  ReplyField SecretAccessKey;
  ReplyField Token;
  ReplyField Expiration;
  ReplyField RoleArn;    // Optional, like the next: whose credentials these are.
  ReplyField AccountId;
  ReplyField Code;       // An error names itself here. A metadata service says Success.
};

struct ReplyOpts : glz::opts {
  bool validate_skipped = true;
  bool validate_trailing_whitespace = true;
};

} // namespace
} // namespace luxir

template <>
struct glz::from<glz::JSON, luxir::ReplyField> {
  template <auto Opts>
  static void op(luxir::ReplyField& field, is_context auto&& ctx, auto&& it, auto&& end) {
    if (std::exchange(field.seen, true)) {
      ctx.error = error_code::syntax_error;
      return;
    }
    parse<JSON>::op<Opts>(field.text, ctx, it, end);
  }
};

namespace luxir {
namespace {

using Kind = ObjectStoreError::Kind;
using Steady = std::chrono::steady_clock::time_point;
using Millis = std::chrono::milliseconds;
using namespace std::chrono_literals;

constexpr size_t sourceMaxBytes = 64 << 10;  // Bounds a token file and a reply.
constexpr auto fetchRound = 10s;             // One round, connects and its one retry included.
constexpr auto safetyMargin = 30s;           // Credentials stop being handed out this long before they expire.
constexpr auto shortResidual = 60s;          // Usable time up to which a renewal follows within a second.
constexpr auto skewTolerance = 5s;           // Disagreement between the clocks that is worth a log line.
// A later expiry cannot be told from a damaged reply, and would overflow a clock that counts nanoseconds.
constexpr int64_t maxExpiryMillis = 7'258'118'400'000;  // 2200-01-01T00:00:00Z

// Bytes that may not go into a header line.
bool headerUnsafe(std::string_view text) {
  return std::ranges::any_of(text, [](unsigned char c) { return c < 32 || c == 127; });
}

// Sleeps for `time`. False when `stop` ended it.
bool pause(std::stop_token stop, std::chrono::nanoseconds time) {
  std::mutex mutex;
  std::condition_variable_any wake;
  std::unique_lock lock(mutex);
  wake.wait_for(lock, stop, time, [] { return false; });
  return !stop.stop_requested();
}

// `d` stands for a digit and `s` for a sign. Anything else stands for itself.
bool shaped(std::string_view text, std::string_view shape) {
  return std::ranges::equal(text, shape, [](char c, char s) {
    return s == 'd' ? c >= '0' && c <= '9' : s == 's' ? c == '+' || c == '-' : c == s;
  });
}

// A full ISO timestamp: seconds, an optional fraction, then Z or a numeric offset. The date parser also takes
// shorter forms and bare epoch numbers, which an expiry must not be.
std::optional<S3Credentials::Expiry> parseExpiry(std::string_view text) {
  constexpr std::string_view seconds = "dddd-dd-ddTdd:dd:dd";
  if (!shaped(text.substr(0, seconds.size()), seconds)) return {};
  auto rest = text.substr(seconds.size());
  if (rest.starts_with('.')) {
    auto end = std::min(rest.find_first_not_of("0123456789", 1), rest.size());
    if (end == 1 || end > 10) return {};
    rest.remove_prefix(end);
  }
  if (rest != "Z" && !shaped(rest, "sdd:dd")) return {};
  auto parsed = parseDateLiteralRange(text, TimeZone::utc());
  if (!parsed || parsed->range.lo <= 0 || parsed->range.lo >= maxExpiryMillis) return {};
  return S3Credentials::Expiry(Millis(parsed->range.lo));
}

ObjectStoreError credentialError(std::string_view source, Kind kind, std::string_view reason) {
  return ObjectStoreError(kind, "S3 " + std::string(source) + " credentials: " + std::string(reason));
}

class IdentityChanged : public ObjectStoreError {
public:
  explicit IdentityChanged(std::string message) : ObjectStoreError(Kind::CONFIGURATION, std::move(message)) {}
};

struct Reply {
  std::string body;
  CURLcode code = CURLE_OK;
  long status = 0;
  bool oversized = false;
};

size_t receive(char* data, size_t unit, size_t count, void* context) noexcept {
  auto& reply = *(Reply*)context;
  auto size = unit * count;
  if (size > sourceMaxBytes - reply.body.size()) {
    reply.oversized = true;
    return 0;
  }
  try { reply.body.append(data, size); }
  catch (...) { return 0; }
  return size;
}

// One HTTP exchange, bounded by `deadline` and interruptible by `stop`.
Reply exchange(const s3::Url& url, const char* scheme, const char* method,
               std::initializer_list<const char*> lines, const std::string& pin,
               std::stop_token stop, Steady deadline, std::string_view source,
               std::string_view form = {}, const s3::Trust* trust = nullptr) {
  Reply reply;
  using List = std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)>;
  List headers(nullptr, curl_slist_free_all);
  List resolve(nullptr, curl_slist_free_all);
  auto easy = s3::easyHandle();
  s3::Multi multi(curl_multi_init(), curl_multi_cleanup);
  if (!easy || !multi) throw std::bad_alloc();
  auto set = [&](CURLoption name, auto setting) {
    if (curl_easy_setopt(easy.get(), name, setting) != CURLE_OK) {
      throw credentialError(source, Kind::CONFIGURATION, "cannot configure the request");
    }
  };
  auto append = [](List& list, const char* line) {
    auto* head = curl_slist_append(list.get(), line);
    if (!head) throw std::bad_alloc();
    list.release();
    list.reset(head);
    return head;
  };
  auto remaining = std::chrono::ceil<Millis>(deadline - std::chrono::steady_clock::now());
  if (remaining <= 0ms) {
    reply.code = CURLE_OPERATION_TIMEDOUT;
    return reply;
  }
  set(CURLOPT_CURLU, url.get());
  set(CURLOPT_PROTOCOLS_STR, scheme);
  set(CURLOPT_CUSTOMREQUEST, method);
  set(CURLOPT_HTTP_VERSION, (long)CURL_HTTP_VERSION_1_1);
  set(CURLOPT_FOLLOWLOCATION, 0L);
  set(CURLOPT_PROXY, "");
  set(CURLOPT_NETRC, (long)CURL_NETRC_IGNORED);
  set(CURLOPT_NOSIGNAL, 1L);
  set(CURLOPT_SSL_VERIFYPEER, 1L);
  set(CURLOPT_SSL_VERIFYHOST, 2L);
  if (trust) s3::bindTrust(*trust, set);
  set(CURLOPT_FORBID_REUSE, 1L);
  set(CURLOPT_MAXFILESIZE_LARGE, (curl_off_t)sourceMaxBytes);
  set(CURLOPT_TIMEOUT_MS, (long)remaining.count());
  set(CURLOPT_CONNECTTIMEOUT_MS, (long)remaining.count());
  if (!pin.empty()) set(CURLOPT_RESOLVE, append(resolve, pin.c_str()));
  for (const char* line : lines) if (*line) append(headers, line);
  if (headers) set(CURLOPT_HTTPHEADER, headers.get());
  if (!form.empty()) {
    set(CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)form.size());
    set(CURLOPT_POSTFIELDS, form.data());
  }
  set(CURLOPT_WRITEFUNCTION, &receive);
  set(CURLOPT_WRITEDATA, &reply);
  if (curl_multi_add_handle(multi.get(), easy.get()) != CURLM_OK) throw credentialError(source, Kind::CONFIGURATION, "cannot start the request");
  auto removal = scope_guard([&] { curl_multi_remove_handle(multi.get(), easy.get()); });
  std::stop_callback interrupt(stop, [&] { curl_multi_wakeup(multi.get()); });
  reply.code = CURLE_OPERATION_TIMEDOUT;
  for (int running = 1; running && !stop.stop_requested();) {
    if (curl_multi_perform(multi.get(), &running) != CURLM_OK ||
        (running && curl_multi_poll(multi.get(), nullptr, 0, 1000, nullptr) != CURLM_OK)) {
      reply.code = CURLE_FAILED_INIT;
      return reply;
    }
  }
  int left = 0;
  while (auto* message = curl_multi_info_read(multi.get(), &left)) {
    if (message->msg == CURLMSG_DONE) reply.code = message->data.result;
  }
  curl_easy_getinfo(easy.get(), CURLINFO_RESPONSE_CODE, &reply.status);
  return reply;
}

S3Credentials credentialFields(S3Credentials keys, std::string_view expiration, std::string_view source) {
  if (keys.accessKey.empty() || keys.secretKey.empty() || keys.sessionToken.empty() || expiration.empty()) {
    throw credentialError(source, Kind::RETRY_EXHAUSTED, "the reply lacks AccessKeyId, SecretAccessKey, Token or Expiration");
  }
  keys.expiry = parseExpiry(expiration);
  if (!keys.expiry) throw credentialError(source, Kind::RETRY_EXHAUSTED, "the reply has an Expiration that is not a full ISO 8601 timestamp");
  if (headerUnsafe(keys.accessKey) || headerUnsafe(keys.secretKey) || headerUnsafe(keys.sessionToken)) {
    throw credentialError(source, Kind::RETRY_EXHAUSTED, "the reply has control bytes in a credential");
  }
  return keys;
}

S3Credentials parseCredentials(const std::string& body, std::string_view source, std::string_view role = {}) {
  CredentialReply reply;
  // The parser's own message quotes the input, so only the fact of a failure is reported.
  if (glz::read<ReplyOpts{{glz::opts{.error_on_unknown_keys = false}}}>(reply, body)) {
    throw credentialError(source, Kind::RETRY_EXHAUSTED, "the reply is not a JSON object with one string for each credential field");
  }
  // An error stays one, whatever else its body holds.
  if (reply.Code.seen && reply.Code.text != "Success") {
    throw credentialError(source, Kind::RETRY_EXHAUSTED, "the reply carries an error code");
  }
  if (!role.empty() && !reply.Code.seen) throw credentialError(source, Kind::RETRY_EXHAUSTED, "the reply lacks Code");
  return credentialFields({std::move(reply.AccessKeyId.text), std::move(reply.SecretAccessKey.text),
                           std::move(reply.Token.text), {},
                           role.empty() ? std::move(reply.RoleArn.text) : std::string(role),
                           std::move(reply.AccountId.text)}, reply.Expiration.text, source);
}

std::string readCredentialFile(const std::string& path, std::string_view source, std::string_view name) {
  auto invalid = [&](std::string_view what) {
    return credentialError(source, Kind::CONFIGURATION, std::string(name) + ' ' + std::string(what));
  };
  int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) throw invalid("cannot be opened");
  auto closer = scope_guard([&] { ::close(fd); });
  struct stat info;
  if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode)) throw invalid("is not a regular file");
  std::string text(sourceMaxBytes + 1, '\0');
  size_t size = 0;
  while (size < text.size()) {
    auto got = ::read(fd, text.data() + size, text.size() - size);
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) throw invalid("cannot be read");
    if (!got) break;
    size += (size_t)got;
  }
  if (size > sourceMaxBytes) throw invalid("is larger than 64 KiB");
  text.resize(size);
  return text;
}

// The task and pod role endpoint. See the AWS SDK reference, "Container credential provider".
class ContainerCredentials final : public S3CredentialFetcher {
  const std::shared_ptr<const s3::CurlRuntime> runtime = s3::curlRuntime();
  s3::Url url = s3::Url(curl_url(), curl_url_cleanup);  // Parsed once. Every request goes to this target.
  std::string scheme;     // The only protocol a request may use.
  std::string pin;        // Keeps the literal name localhost on loopback, whatever the resolver says of it.
  std::string tokenFile;
  std::string token;
  s3::Trust trust;        // Private trust for the HTTPS credential endpoint, if supplied.
  std::minstd_rand random = std::minstd_rand(std::random_device()());

  static ObjectStoreError error(Kind kind, std::string_view reason) {
    return credentialError("container", kind, reason);
  }

  std::string part(CURLUPart name, unsigned flags = 0) const {
    char* raw = nullptr;
    curl_url_get(url.get(), name, &raw, flags);
    std::unique_ptr<char, decltype(&curl_free)> held(raw, curl_free);
    return held ? std::string(held.get()) : std::string();
  }

  // Plain HTTP carries the credentials in the clear, so it may only reach this host or the node's own agent:
  // the ECS agent at 169.254.170.2, and the EKS Pod Identity agent at 169.254.170.23 or [fd00:ec2::23].
  static bool localAddress(std::string_view host) {
    auto address = s3::ipv4Host(host);
    return s3::loopbackAddress(host) || address == 0xA9FEAA02 || address == 0xA9FEAA17 || s3::ipv6Host(host, "fd00:ec2::23");
  }

  // The Authorization value as it is now. The file is opened again each time: a projected volume replaces it
  // by swapping a symbolic link. A file that cannot be used is an error, never a reason to try the variable.
  std::string authorization() const {
    if (tokenFile.empty()) return token;
    constexpr std::string_view name = "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE";
    auto text = readCredentialFile(tokenFile, "container", name);
    if (text.ends_with('\n')) text.pop_back();
    if (text.ends_with('\r')) text.pop_back();
    if (text.empty() || headerUnsafe(text)) {
      throw error(Kind::CONFIGURATION, "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE is empty or has control bytes");
    }
    return text;
  }

public:
  explicit ContainerCredentials(S3ContainerSettings settings)
      : tokenFile(std::move(settings.tokenFile)), token(std::move(settings.token)) {
    if (!url) throw std::bad_alloc();
    bool relative = !settings.relativeUri.empty();
    auto name = relative ? "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI" : "AWS_CONTAINER_CREDENTIALS_FULL_URI";
    auto invalid = [&](std::string_view what) { return error(Kind::CONFIGURATION, name + (' ' + std::string(what))); };
    if (!relative && settings.fullUri.empty()) {
      throw error(Kind::CONFIGURATION, "set AWS_CONTAINER_CREDENTIALS_RELATIVE_URI or AWS_CONTAINER_CREDENTIALS_FULL_URI");
    }
    // A relative URI is a path and query of the agent. One that starts a new authority is refused.
    if (relative && (!settings.relativeUri.starts_with('/') || settings.relativeUri.starts_with("//"))) {
      throw invalid("must be an absolute path");
    }
    auto text = relative ? settings.relativeOrigin + settings.relativeUri : settings.fullUri;
    bool plain = text.starts_with("http://");
    auto authority = std::string_view(text).substr(plain ? 7 : text.starts_with("https://") ? 8 : text.size());
    authority = authority.substr(0, authority.find_first_of("/?"));
    if (authority.empty() || authority.contains('@') ||
        std::ranges::any_of(text, [](unsigned char c) { return c <= 32 || c == 127 || c == '\\' || c == '#'; }) ||
        curl_url_set(url.get(), CURLUPART_URL, text.c_str(), CURLU_DISALLOW_USER | CURLU_PATH_AS_IS) != CURLUE_OK) {
      throw invalid("must be an HTTP(S) URL without credentials, a fragment, spaces, backslashes or control bytes");
    }
    scheme = part(CURLUPART_SCHEME);
    auto host = part(CURLUPART_HOST);
    if (scheme != (plain ? "http" : "https") || host.empty()) throw invalid("must be an HTTP(S) URL");
    if (plain && s3::localhostName(host)) {
      pin = host + ':' + part(CURLUPART_PORT, CURLU_DEFAULT_PORT) + ":127.0.0.1";
    } else if (plain && !localAddress(host)) {
      throw invalid("may use plain HTTP only for a loopback address, localhost, 169.254.170.2, 169.254.170.23 or "
                    "[fd00:ec2::23]");
    }
    if (tokenFile.empty() && headerUnsafe(token)) {
      throw error(Kind::CONFIGURATION, "AWS_CONTAINER_AUTHORIZATION_TOKEN has control bytes");
    }
    if (!plain) trust = s3::loadTrust(settings.caFile, "S3 container credentials: cannot load the endpoint CA file");
  }

  std::string_view name() const override { return "container"; }

  // Reads the token file once, so a store with an unusable one fails where its options are read.
  void check() const { authorization(); }

  S3Credentials fetch(std::stop_token stop, Steady deadline, std::string_view) override {
    auto cancelled = [] { return error(Kind::CANCELLED, "the fetch was stopped"); };
    for (bool retried = false;; retried = true) {
      if (stop.stop_requested()) throw cancelled();
      auto now = std::chrono::steady_clock::now();
      // A first request that stalls leaves half the round to the second.
      auto value = authorization();
      // Sent as configured: the value names its own scheme, if it has one.
      if (!value.empty()) value.insert(0, "Authorization: ");
      auto reply = exchange(url, scheme.c_str(), "GET", {value.c_str()}, pin,
                            stop, retried ? deadline : now + (deadline - now) / 2, name(), {}, &trust);
      if (stop.stop_requested()) throw cancelled();
      if (reply.oversized || reply.code == CURLE_FILESIZE_EXCEEDED) {
        throw error(Kind::RETRY_EXHAUSTED, "the reply is larger than 64 KiB");
      }
      if (reply.code == CURLE_PEER_FAILED_VERIFICATION || reply.code == CURLE_SSL_CACERT_BADFILE) {
        throw error(Kind::CONFIGURATION, "TLS verification of the endpoint failed");
      }
      if (reply.code == CURLE_OK && reply.status == 200) return parseCredentials(reply.body, name());
      bool transient = reply.code != CURLE_OK || reply.status == 408 || reply.status == 429 || reply.status >= 500;
      auto wait = Millis(std::uniform_int_distribution<int64_t>(100, 300)(random));
      if (transient && !retried && std::chrono::steady_clock::now() + wait < deadline) {
        if (!pause(stop, wait)) throw cancelled();
        continue;
      }
      // A refusal is the endpoint's decision about this workload. Anything else may pass.
      if (reply.code != CURLE_OK) throw error(Kind::RETRY_EXHAUSTED, std::string("no reply: ") + curl_easy_strerror(reply.code));
      throw error(transient ? Kind::RETRY_EXHAUSTED : Kind::CONFIGURATION, "HTTP " + std::to_string(reply.status));
    }
  }
};

std::string_view stripLineEnding(std::string_view text) {
  if (text.ends_with("\r\n")) text.remove_suffix(2);
  else if (text.ends_with('\n')) text.remove_suffix(1);
  return text;
}

bool iamName(std::string_view name, size_t minimum = 1) {
  return name.size() >= minimum && name.size() <= 64 && std::ranges::all_of(name, [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
        std::string_view("_+=,.@-").contains(c);
  });
}

bool imdsRole(std::string_view name) {
  return name != "." && name != ".." && iamName(name);
}

class ImdsCredentials final : public S3CredentialFetcher {
  const std::shared_ptr<const s3::CurlRuntime> runtime = s3::curlRuntime();
  s3::Url url = s3::Url(curl_url(), curl_url_cleanup); // The validated origin stays fixed across all passes.
  std::minstd_rand random = std::minstd_rand(std::random_device()());
public:
  explicit ImdsCredentials(const std::string& origin) {
    if (!url) throw std::bad_alloc();
    if (curl_url_set(url.get(), CURLUPART_URL, origin.c_str(), CURLU_DISALLOW_USER) != CURLUE_OK) {
      throw credentialError(name(), Kind::CONFIGURATION, "cannot configure the endpoint");
    }
  }

  std::string_view name() const override { return "imds"; }

  S3Credentials fetch(std::stop_token stop, Steady deadline, std::string_view pinnedRole) override {
    constexpr auto roles = "/latest/meta-data/iam/security-credentials/";
    auto checkStop = [&] {
      if (stop.stop_requested()) throw credentialError(name(), Kind::CANCELLED, "the fetch was stopped");
    };
    std::string firstRole(pinnedRole); // Keep the first name across a restart even during startup.
    for (bool restarted = false;; restarted = true) {
      auto call = [&](const char* method, const std::string& path, std::string_view stage,
                      std::initializer_list<const char*> headers) -> std::optional<std::string> {
        checkStop();
        auto error = [&](Kind kind, std::string_view reason) {
          return credentialError(name(), kind, std::string(stage) + ": " + std::string(reason));
        };
        if (curl_url_set(url.get(), CURLUPART_PATH, path.c_str(), CURLU_PATH_AS_IS) != CURLUE_OK) {
          throw error(Kind::CONFIGURATION, "cannot configure the request");
        }
        auto reply = exchange(url, "http", method, headers, {}, stop,
                              std::min(deadline, std::chrono::steady_clock::now() + 1s), name());
        checkStop();
        bool oversized = reply.oversized || reply.code == CURLE_FILESIZE_EXCEEDED;
        if (oversized && (reply.status == 200 || reply.status == 0)) {
          throw error(Kind::RETRY_EXHAUSTED, "the reply is larger than 64 KiB");
        }
        if (reply.code == CURLE_OK && reply.status == 200) return std::move(reply.body);
        bool incomplete = reply.code != CURLE_OK && !oversized;
        bool transient = incomplete || reply.status == 408 || reply.status == 429 || reply.status / 100 == 5;
        bool unauthorized = !incomplete && reply.status == 401 && std::string_view(method) == "GET";
        auto wait = transient ? Millis(std::uniform_int_distribution<int>(100, 300)(random)) : 0ms;
        if (!restarted && (transient || unauthorized) && std::chrono::steady_clock::now() + wait < deadline) {
          if (wait != 0ms) pause(stop, wait);
          checkStop();
          return std::nullopt;
        }
        auto kind = transient ? Kind::RETRY_EXHAUSTED : Kind::CONFIGURATION;
        if (incomplete) throw error(kind, "no complete reply");
        throw error(kind, "HTTP " + std::to_string(reply.status));
      };

      auto body = call("PUT", "/latest/api/token", "token", {"Content-Length: 0", "X-aws-ec2-metadata-token-ttl-seconds: 60"});
      if (!body) continue;
      auto token = stripLineEnding(*body);
      if (token.empty() || token.size() > 4096 || !std::ranges::all_of(token, [](char c) { return c >= '!' && c <= '~'; })) {
        throw credentialError(name(), Kind::RETRY_EXHAUSTED, "invalid metadata token");
      }
      auto header = "X-aws-ec2-metadata-token: " + std::string(token);
      auto list = call("GET", roles, "role list", {header.c_str()});
      if (!list) continue;
      auto role = stripLineEnding(*list);
      bool multiple = role.contains('\n') && !role.ends_with('\r') &&
          std::ranges::all_of(role | std::views::split('\n'), [](auto line) {
        std::string_view part(line);
        if (part.ends_with('\r')) part.remove_suffix(1);
        return imdsRole(part);
      });
      bool valid = imdsRole(role);
      if (multiple || (valid && !firstRole.empty() && role != firstRole)) {
        throw IdentityChanged("S3 imds credentials: the role list changed or names multiple roles");
      }
      if (!valid) throw credentialError(name(), Kind::RETRY_EXHAUSTED, "invalid role name");
      if (firstRole.empty()) firstRole = role;
      if (auto json = call("GET", roles + s3::encode(role), "role credentials", {header.c_str()})) {
        return parseCredentials(*json, name(), role);
      }
    }
  }
};

constexpr std::string_view webIdentity = "web-identity";

// Splits the account from the resource after a caller-supplied ARN prefix.
std::string_view arnAccount(std::string_view& arn, std::string_view prefix, std::string_view resource) {
  if (!arn.starts_with(prefix)) return {};
  arn.remove_prefix(prefix.size());
  auto account = arn.substr(0, 12);
  if (!shaped(account, "dddddddddddd") || !arn.substr(12).starts_with(resource)) return {};
  arn.remove_prefix(12 + resource.size());
  return account;
}

bool visible(unsigned char c) { return c >= 0x21 && c <= 0x7e; }

class WebIdentityCredentials final : public S3CredentialFetcher {
  const S3WebIdentitySettings settings;
  const std::shared_ptr<const s3::CurlRuntime> runtime = s3::curlRuntime();
  s3::Url url = s3::Url(curl_url(), curl_url_cleanup); // The validated regional STS destination.
  s3::Trust trust;                // Private roots only when supplied directly by a C++ caller.
  std::string_view account;       // The configured IAM account, borrowed from settings.roleArn.
  std::string_view role;          // The configured ARN's final role name; STS omits the IAM path.
  std::minstd_rand random = std::minstd_rand(std::random_device()());

  static ObjectStoreError error(Kind kind, std::string_view reason) {
    return credentialError(webIdentity, kind, reason);
  }

  std::string token() const {
    auto text = readCredentialFile(settings.tokenFile, name(), "AWS_WEB_IDENTITY_TOKEN_FILE");
    text.resize(stripLineEnding(text).size());
    if (text.size() < 4 || text.size() > 20000 || !std::ranges::all_of(text, visible)) {
      throw error(Kind::CONFIGURATION, "AWS_WEB_IDENTITY_TOKEN_FILE must contain 4 to 20000 visible ASCII bytes");
    }
    return text;
  }

  S3Credentials parse(std::string_view body) const {
    auto fields = s3::stsFields(body);
    auto invalid = [] { return error(Kind::RETRY_EXHAUSTED, "invalid STS credentials reply"); };
    if (!fields) throw invalid();
    auto decode = [&](std::string_view text) {
      try { return s3::textOf(text); }
      catch (const ObjectStoreError&) { throw invalid(); }
    };
    auto keys = credentialFields({decode(fields->accessKey), decode(fields->secretKey), decode(fields->sessionToken),
                                  {}, decode(fields->arn)}, decode(fields->expiration), name());
    auto resource = std::string_view(keys.role);
    auto replyAccount = arnAccount(resource, "arn:aws:sts::", ":assumed-role/");
    auto slash = resource.find('/');
    if (replyAccount.empty() || slash == resource.npos || !iamName(resource.substr(0, slash)) ||
        !iamName(resource.substr(slash + 1), 2)) throw invalid();
    if (replyAccount != account || resource.substr(0, slash) != role) {
      throw IdentityChanged("S3 web-identity credentials: STS returned a different role or account");
    }
    if (resource.substr(slash + 1) != settings.sessionName) throw invalid();
    keys.account = replyAccount;
    return keys;
  }

public:
  explicit WebIdentityCredentials(S3WebIdentitySettings settings) : settings(std::move(settings)) {
    if (!url) throw std::bad_alloc();
    auto resource = std::string_view(this->settings.roleArn);
    account = arnAccount(resource, "arn:aws:iam::", ":role");
    auto slash = resource.rfind('/');
    auto path = resource.substr(0, slash == resource.npos ? 0 : slash + 1);
    role = resource.substr(path.size());
    if (this->settings.roleArn.size() < 20 || this->settings.roleArn.size() > 2048 || account.empty() ||
        !path.starts_with('/') || path.size() == 2 || path.size() > 512 || !std::ranges::all_of(path, visible) ||
        !iamName(role)) {
      throw error(Kind::CONFIGURATION, "AWS_ROLE_ARN must name a commercial IAM role");
    }
    if (!this->settings.sessionName.empty() && !iamName(this->settings.sessionName, 2)) {
      throw error(Kind::CONFIGURATION, "AWS_ROLE_SESSION_NAME must be a valid STS session name");
    }
    if (this->settings.tokenFile.empty()) throw error(Kind::CONFIGURATION, "set AWS_WEB_IDENTITY_TOKEN_FILE");
    auto origin = std::string_view(this->settings.origin);
    if (origin.ends_with('/')) origin.remove_suffix(1);
    if (!origin.starts_with("https://") || origin.size() <= 8 || origin.substr(8).find_first_of("/?#@\\") != origin.npos ||
        !std::ranges::all_of(origin, visible) ||
        curl_url_set(url.get(), CURLUPART_URL, this->settings.origin.c_str(), CURLU_DISALLOW_USER) != CURLUE_OK) {
      throw error(Kind::CONFIGURATION, "STS requires a bare HTTPS origin");
    }
    trust = s3::loadTrust(this->settings.caFile, "S3 web-identity credentials: cannot load the STS CA file");
  }

  std::string_view name() const override { return webIdentity; }
  void check() const { token(); }

  S3Credentials fetch(std::stop_token stop, Steady deadline, std::string_view) override {
    auto checkStop = [&] {
      if (stop.stop_requested()) throw error(Kind::CANCELLED, "the fetch was stopped");
    };
    auto prefix = "Action=AssumeRoleWithWebIdentity&Version=2011-06-15&RoleArn=" + s3::encode(settings.roleArn) +
        "&RoleSessionName=" + s3::encode(settings.sessionName) + "&WebIdentityToken=";
    std::string refused;
    for (bool retried = false;; retried = true) {
      checkStop();
      auto now = std::chrono::steady_clock::now();
      auto current = token();
      checkStop();
      if (current == refused) throw error(Kind::RETRY_EXHAUSTED, "STS refused the unchanged web identity token");
      auto form = prefix + s3::encode(current);
      auto reply = exchange(url, "https", "POST", {"Content-Type: application/x-www-form-urlencoded", "Expect:"}, {},
                            stop, retried ? deadline : now + (deadline - now) / 2, name(), form, &trust);
      checkStop();
      if (reply.code == CURLE_PEER_FAILED_VERIFICATION || reply.code == CURLE_SSL_CACERT_BADFILE) {
        throw error(Kind::CONFIGURATION, "TLS verification of STS failed");
      }
      bool oversized = reply.oversized || reply.code == CURLE_FILESIZE_EXCEEDED;
      bool incomplete = reply.code != CURLE_OK && !oversized;
      if (oversized && reply.status == 200) throw error(Kind::RETRY_EXHAUSTED, "the STS reply is larger than 64 KiB");
      if (reply.code == CURLE_OK && reply.status == 200) return parse(reply.body);
      auto code = reply.code == CURLE_OK && (reply.status == 400 || reply.status == 403) ? s3::stsErrorCode(reply.body) : "";
      bool invalidToken = code == "InvalidIdentityToken" || code == "ExpiredToken" || code == "ExpiredTokenException";
      bool transient = reply.status / 100 != 3 && (incomplete || reply.status == 408 || reply.status == 429 ||
          reply.status / 100 == 5 || invalidToken ||
          (reply.status == 400 && (code == "IDPCommunicationError" || code == "Throttling" || code == "ThrottlingException")));
      auto wait = Millis(std::uniform_int_distribution<int64_t>(100, 300)(random));
      if (transient && !retried && std::chrono::steady_clock::now() + wait < deadline) {
        if (invalidToken) refused = std::move(current);
        pause(stop, wait);
        checkStop();
        continue;
      }
      if (oversized && reply.status == 0) throw error(Kind::RETRY_EXHAUSTED, "the STS reply is larger than 64 KiB");
      throw error(transient ? Kind::RETRY_EXHAUSTED : Kind::CONFIGURATION,
                  reply.status ? "STS HTTP " + std::to_string(reply.status) : "no STS reply");
    }
  }
};

class FixedCredentials final : public S3CredentialProvider {
  Snapshot snapshot;
public:
  explicit FixedCredentials(S3Credentials credentials)
      : snapshot(std::make_shared<const S3CredentialSnapshot>(S3CredentialSnapshot{std::move(credentials)})) {}
  Snapshot credentials() const override { return snapshot; }
};

class RefreshingCredentials final : public S3CredentialProvider {
  const std::unique_ptr<S3CredentialFetcher> fetcher;
  const S3RefreshTuning tuning;
  // What requests see at one moment: the credentials, and the round that requests without usable ones join.
  // The two change together. A request that signed with these credentials and comes back to find them
  // withdrawn therefore joins a round that fetches after they were published, never the one that brought them.
  struct Published {
    Snapshot snapshot;
    std::shared_ptr<S3CredentialRound> round;
  };
  // Replaced whole, so a reader never waits for the worker: with each publication, and when a round ends
  // without one, except by a source that has given up.
  std::atomic<std::shared_ptr<const Published>> state;
  std::atomic<uint64_t> rounds = 0;
  std::atomic<uint64_t> failures = 0;
  std::atomic<uint64_t> unchanged = 0;
  std::atomic<uint64_t> rejections = 0;         // Times that S3 rejected the credentials then published.
  // The newest generation whose token S3 called expired. It and the ones before it are not handed out again.
  std::atomic<uint64_t> refused = 0;
  std::atomic<uint64_t> worked = 0;             // The newest generation that S3 took a request from after a rejection.
  std::mutex mutex;                             // Guards changed.
  std::function<void()> changed;
  std::mutex joining;                           // Serializes stop callers.
  std::mutex sleeping;                          // With `wake`: where the worker waits for its next round.
  std::condition_variable_any wake;             // A rejection ends the wait.
  // The rest belongs to the worker, and to the constructor before it starts one.
  std::string role;                             // The role the source first named, without a session name. Empty until then.
  std::string account;                          // The account it first named. Empty until then.
  bool drifted = false;                         // The source named another role or account, or stopped naming one.
  Steady due;                                   // The next round starts here,
  S3Credentials::Expiry dueUtc;                 // or here if the wall clock gets there first.
  uint32_t misses = 0;                          // Rounds in a row that published nothing.
  bool backingOff = false;                      // `due` is the delay after a round that published nothing.
  uint64_t noticed = 0;                         // The value of `refused` that the schedule has taken in.
  uint32_t refusals = 0;                        // Generations in a row that S3 rejected, with none that worked between them.
  uint32_t failed = 0;                          // Failed rounds since the last publication, for the recovery line.
  bool expired = false;                         // The published credentials ran out, and a log line said so.
  bool skewed = false;                          // The clocks disagree about them, and a log line said so.
  std::minstd_rand random = std::minstd_rand(std::random_device()());
  std::jthread worker;                          // Last: it uses everything above.

  std::string prefix() const { return "S3 credentials (" + std::string(fetcher->name()) + "): "; }

  // In milliseconds, as an expiry is: widening a far one to the clock's nanoseconds would overflow.
  S3Credentials::Expiry utcNow() const { return std::chrono::time_point_cast<Millis>(tuning.utc()); }

  // Time left before the snapshot stops being handed out, on the steady clock and on the wall clock.
  std::pair<std::chrono::nanoseconds, std::chrono::nanoseconds> lefts(const S3CredentialSnapshot& snapshot) const {
    return {snapshot.cutoff - tuning.steady(), *snapshot.credentials.expiry - safetyMargin - utcNow()};
  }

  bool withdrawn(const S3CredentialSnapshot& snapshot) const {
    return snapshot.generation <= refused.load(std::memory_order_acquire);
  }

  // The earlier clock counts. Credentials that S3 rejected have nothing left, whatever their expiry says.
  std::chrono::nanoseconds remaining(const S3CredentialSnapshot& snapshot) const {
    if (withdrawn(snapshot)) return 0s;
    auto [steady, utc] = lefts(snapshot);
    return std::min(steady, utc);
  }

  int64_t uniform(Millis low, Millis high) {
    return std::uniform_int_distribution<int64_t>(low.count(), high.count())(random);
  }

  // Ceilings of 1, 2, 4 ... 60 s with half to full jitter, and at most half the usable time that is left, so
  // several rounds fit before the cutoff. That cap is itself never under a second: once nothing usable is
  // left, a round follows the last one by half a second to a second, and the delays stop growing.
  void backOff(Steady now) {
    Millis ceiling = std::min<Millis>(60s, 1s * (1 << std::min(misses++, 6u)));
    auto left = std::max<std::chrono::nanoseconds>(0s, remaining(*state.load()->snapshot));
    auto cap = std::max<Millis>(1s, std::chrono::duration_cast<Millis>(left / 2));
    due = now + std::min(Millis(uniform(ceiling / 2, ceiling)), cap);
    dueUtc = S3Credentials::Expiry::max();
  }

  // What stays the same from one session of a role to the next: the whole ARN, less the session name that
  // ends arn:PARTITION:sts:REGION:ACCOUNT:assumed-role/ROLE/SESSION. Only that form has one. The path of an
  // IAM role may hold the same words, and there they are part of the role.
  static std::string_view stableRole(std::string_view arn) {
    constexpr std::string_view type = "assumed-role/";
    std::string_view service;
    size_t resource = 0;
    for (int field = 0; field < 5; ++field) {
      auto colon = arn.find(':', resource);
      if (colon == arn.npos) return arn;
      if (field == 2) service = arn.substr(resource, colon - resource);
      resource = colon + 1;
    }
    auto session = arn.rfind('/');
    bool assumed = arn.starts_with("arn:") && service == "sts" && arn.substr(resource).starts_with(type);
    return assumed && session >= resource + type.size() ? arn.substr(0, session) : arn;
  }

  // False when the source repeated the published keys, token and expiry: the cutoff then stays where it was.
  bool accept(S3Credentials fresh) {
    checkS3Credentials(fresh);
    if (!fresh.expiry) throw ObjectStoreError(Kind::CONFIGURATION, prefix() + "the source gave no expiry");
    // Before anything of the reply is used: a source that answers for someone else must not change who writes.
    auto freshRole = std::string(stableRole(fresh.role));
    if ((!role.empty() && freshRole != role) || (!account.empty() && fresh.account != account)) {
      throw IdentityChanged(prefix() + "the source no longer names the role and account it began with");
    }
    auto pin = [&] {
      role = freshRole;
      account = fresh.account;
    };
    auto keys = [](const S3Credentials& c) { return std::tie(c.accessKey, c.secretKey, c.sessionToken); };
    auto before = state.load();
    Snapshot current = before ? before->snapshot : nullptr;
    bool sameKeys = current && keys(current->credentials) == keys(fresh);
    // Keys that S3 rejected are not repaired by the source repeating them, whatever expiry it now states.
    if (sameKeys && (withdrawn(*current) || current->credentials.expiry == fresh.expiry)) {
      pin();
      return false;
    }
    auto now = tuning.steady();
    Millis life = *fresh.expiry - utcNow();
    auto expiry = *fresh.expiry;
    uint64_t generation = current ? current->generation + !sameKeys : 1;
    auto publish = [&] {
      auto snapshot = std::make_shared<const S3CredentialSnapshot>(
          S3CredentialSnapshot{std::move(fresh), now + (life - safetyMargin), generation});
      state.store(std::make_shared<const Published>(Published{std::move(snapshot), std::make_shared<S3CredentialRound>()}));
    };
    // Asked on every load: credentials that are about to end would only start requests that fail.
    if (life <= safetyMargin) {
      // The keys in use, with their end moved up to now, are withdrawn. Other keys leave the ones in use alone.
      if (sameKeys) publish();
      throw ObjectStoreError(Kind::RETRY_EXHAUSTED, prefix() + "the source returned credentials that expire within 30 seconds");
    }
    pin();
    publish();
    // EC2 promises a replacement at least five minutes ahead. Short lifetimes renew in their last third.
    auto lead = std::min<Millis>(life / 3, 5min + Millis(uniform(0s, 60s)));
    due = now + (life - lead);
    dueUtc = expiry - lead;
    misses = 0;
    if (life - safetyMargin <= shortResidual) backOff(now);
    return true;
  }

  // One fetch, and what it left for the requests that joined this round.
  void renew(std::stop_token stop) {
    auto round = state.load()->round;  // The one that this fetch ends, for the requests that have joined it.
    std::optional<ObjectStoreError> error;
    bool fresh = false;
    try {
      fresh = accept(fetcher->fetch(stop, std::chrono::steady_clock::now() + fetchRound, role));
    } catch (const IdentityChanged& e) {
      drifted = true;
      error = e;
    } catch (const ObjectStoreError& e) {
      error = e;
    } catch (...) {
      error.emplace(Kind::CONFIGURATION, prefix() + "the source failed");
    }
    if (stop.stop_requested() || (error && error->kind() == Kind::CANCELLED)) return;
    auto now = tuning.steady();
    auto after = state.load();
    auto left = remaining(*after->snapshot);
    backingOff = !fresh;
    if (fresh) {
      if (failed || expired) LOG_INFO("{}renewed after {} failed fetches", prefix(), failed);
      failed = 0;
      expired = false;
      skewed = false;
    } else {
      backOff(now);
      (error ? failures : unchanged).fetch_add(1, std::memory_order_relaxed);
      auto seconds = std::max<int64_t>(0, std::chrono::floor<std::chrono::seconds>(left).count());
      if (drifted) {
        LOG_ERROR("{}; nothing more is fetched, the current credentials stay in use for {} s, and the store "
                  "has to be opened again", error->what(), seconds);
      } else if (error && !failed++) {
        LOG_WARN("{}; the fetch is repeated, and the current credentials stay in use for {} s", error->what(), seconds);
      }
    }
    rounds.fetch_add(1, std::memory_order_relaxed);
    // A publication brought the next round with it. Without one the same credentials get theirs here, unless
    // the source gave up: its round stays in place, and whoever joins from now on finds it ended.
    if (!drifted && after->round == round) {
      state.store(std::make_shared<const Published>(Published{after->snapshot, std::make_shared<S3CredentialRound>()}));
    }
    if (drifted) round->failure = Kind::CONFIGURATION;
    else if (left <= 0s) round->failure = error ? error->kind() : Kind::RETRY_EXHAUSTED;
    round->ended.store(true, std::memory_order_release);
    std::lock_guard lock(mutex);
    if (changed) changed();
  }

  // Log lines for what the clocks did to the published credentials while the worker slept.
  void observe(const S3CredentialSnapshot& snapshot) {
    auto [steady, utc] = lefts(snapshot);
    auto apart = utc > steady ? utc - steady : steady - utc;
    if (!expired && std::min(steady, utc) <= 0s) {
      expired = true;
      LOG_ERROR("{}expired without a replacement; requests wait for the next fetch", prefix());
    }
    if (!skewed && apart > skewTolerance) {
      skewed = true;
      LOG_WARN("{}the wall clock and the monotonic clock are {} s apart about the expiry; the earlier one counts",
               prefix(), std::chrono::round<std::chrono::seconds>(apart).count());
    }
  }

  // Takes a rejection by S3 into the schedule. The first one is read for at once. One that follows it, with no
  // request that S3 took in between, waits 1, 2, 4 and up to 60 seconds: a source that keeps handing out keys
  // which S3 rejects is not asked once per rejected request. That wait replaces the time of the renewal that
  // the rejected keys had coming, and is the least that the next fetch waits: a later time that a round
  // without a publication left stands, so a rejection does not get past an outage of the source either.
  void notice(Steady now) {
    auto rejected = refused.load(std::memory_order_acquire);
    if (rejected <= noticed) return;
    if (worked.load(std::memory_order_acquire) > noticed) refusals = 0;
    noticed = rejected;
    // Against the one sample taken above: a still newer rejection is the next call's, counted once there.
    if (state.load()->snapshot->generation > rejected) return;  // Replaced before its rejection came in.
    rejections.fetch_add(1, std::memory_order_relaxed);
    Millis wait = 0ms;
    if (refusals) {
      Millis ceiling = std::min<Millis>(60s, 1s * (1 << std::min(refusals - 1, 6u)));
      wait = Millis(uniform(ceiling / 2, ceiling));
    }
    bool repeated = refusals++ > 0;
    due = backingOff ? std::max(due, now + wait) : now + wait;
    dueUtc = S3Credentials::Expiry::max();
    expired = true;
    auto effective = std::chrono::ceil<Millis>(due - now).count();
    std::string_view again = repeated ? ", as it did the ones before" : "";
    if (effective > 0) {
      LOG_ERROR("{}S3 rejected the credentials as expired{}; the next fetch waits {} ms and requests wait for it",
                prefix(), again, effective);
    } else {
      LOG_WARN("{}S3 rejected the credentials as expired{}; they are fetched again and requests wait for that",
               prefix(), again);
    }
  }

  void run(std::stop_token stop) {
    while (!stop.stop_requested() && !drifted) {
      auto now = tuning.steady();
      notice(now);
      if (now >= due || utcNow() >= dueUtc) {
        renew(stop);
        continue;
      }
      auto snapshot = state.load()->snapshot;
      observe(*snapshot);
      // Wakes at the cutoff to report it, and often enough to notice a wall clock that jumped.
      auto wait = std::min<std::chrono::nanoseconds>(due - now, tuning.recheck);
      if (snapshot->cutoff > now) wait = std::min<std::chrono::nanoseconds>(wait, snapshot->cutoff - now);
      std::unique_lock lock(sleeping);
      wake.wait_for(lock, stop, wait, [&] { return refused.load(std::memory_order_acquire) > noticed; });
    }
  }

public:
  RefreshingCredentials(std::unique_ptr<S3CredentialFetcher> source, S3RefreshTuning tuning, std::stop_token stop)
      : fetcher(std::move(source)), tuning(std::move(tuning)) {
    LOG_INFO("S3 credentials: source {}, renewed before they expire", fetcher->name());
    accept(fetcher->fetch(stop, std::chrono::steady_clock::now() + fetchRound));
    rounds = 1;
    worker = std::jthread([this](std::stop_token stopping) { run(stopping); });
  }

  Snapshot credentials() const override {
    auto snapshot = state.load()->snapshot;
    return remaining(*snapshot) > 0s ? snapshot : nullptr;
  }

  bool renews() const override { return true; }

  std::shared_ptr<const S3CredentialRound> round() const override { return state.load()->round; }

  Refresh refresh() const override {
    auto left = std::chrono::floor<std::chrono::seconds>(remaining(*state.load()->snapshot));
    return {rounds.load(std::memory_order_relaxed), failures.load(std::memory_order_relaxed),
            unchanged.load(std::memory_order_relaxed), rejections.load(std::memory_order_relaxed),
            std::max(left, std::chrono::seconds(0))};
  }

  void rejected(uint64_t generation) noexcept override {
    auto known = refused.load(std::memory_order_relaxed);
    while (known < generation && !refused.compare_exchange_weak(known, generation, std::memory_order_release)) {}
    if (known >= generation) return;  // Reported already. The round that it asked for serves this caller too.
    // Taken and released, so the worker is either still ahead of its look at `refused` or already waiting.
    { std::lock_guard lock(sleeping); }
    wake.notify_all();
  }

  void proven(uint64_t generation) noexcept override {
    auto known = worked.load(std::memory_order_relaxed);
    while (known < generation && !worked.compare_exchange_weak(known, generation, std::memory_order_release)) {}
  }

  void listen(std::function<void()> listener) override {
    std::lock_guard lock(mutex);
    if (changed) throw std::logic_error("an S3 credential source that renews itself serves one store");
    changed = std::move(listener);
  }

  void stop() noexcept override {
    std::lock_guard lock(joining);
    worker.request_stop();
    if (worker.joinable()) worker.join();
  }
};

std::string variable(const char* name) {
  const char* value = std::getenv(name);
  return value ? value : "";
}

} // namespace

void checkS3Credentials(const S3Credentials& credentials) {
  for (auto* credential : {&credentials.accessKey, &credentials.secretKey, &credentials.sessionToken}) {
    if (headerUnsafe(*credential)) throw ObjectStoreError(Kind::CONFIGURATION, "S3 credentials contain invalid bytes");
  }
  if (credentials.accessKey.empty() || credentials.secretKey.empty()) {
    throw ObjectStoreError(Kind::CONFIGURATION, "S3 requires AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY");
  }
}

S3ContainerSettings S3ContainerSettings::environment() {
  return {variable("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"), variable("AWS_CONTAINER_CREDENTIALS_FULL_URI"),
          variable("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE"), variable("AWS_CONTAINER_AUTHORIZATION_TOKEN")};
}

S3ImdsSettings S3ImdsSettings::environment() {
  return {variable("AWS_EC2_METADATA_DISABLED"), variable("AWS_EC2_METADATA_SERVICE_ENDPOINT"),
          variable("AWS_EC2_METADATA_SERVICE_ENDPOINT_MODE")};
}

std::string S3ImdsSettings::origin() const {
  auto is = [](std::string_view value, std::string_view lower) {
    return std::ranges::equal(value, lower, [](char a, char b) {
      return (a >= 'A' && a <= 'Z' ? a + ('a' - 'A') : a) == b;
    });
  };
  if (is(disabled, "true")) throw credentialError("imds", Kind::CONFIGURATION, "AWS_EC2_METADATA_DISABLED is true");
  if (!disabled.empty() && !is(disabled, "false")) {
    throw credentialError("imds", Kind::CONFIGURATION, "AWS_EC2_METADATA_DISABLED must be true or false");
  }
  constexpr std::string_view v4 = "http://169.254.169.254", v6 = "http://[fd00:ec2::254]";
  if (endpoint.empty()) {
    if (mode.empty() || is(mode, "ipv4")) return std::string(v4);
    if (is(mode, "ipv6")) return std::string(v6);
    throw credentialError("imds", Kind::CONFIGURATION, "AWS_EC2_METADATA_SERVICE_ENDPOINT_MODE must be IPv4 or IPv6");
  }
  auto value = std::string_view(endpoint);
  if (value.ends_with('/')) value.remove_suffix(1);
  for (auto host : {v4, v6, std::string_view("http://127.0.0.1"), std::string_view("http://[::1]")}) {
    if (!value.starts_with(host)) continue;
    auto port = value.substr(host.size());
    if (port.empty() || port == ":80") return std::string(value);
    if (host == v4 || host == v6 || !port.starts_with(':')) break;
    unsigned number = 0;
    auto [end, ec] = std::from_chars(port.data() + 1, port.data() + port.size(), number);
    if (ec == std::errc{} && end == port.data() + port.size() && number > 0 && number <= 65535) return std::string(value);
  }
  throw credentialError("imds", Kind::CONFIGURATION, "AWS_EC2_METADATA_SERVICE_ENDPOINT must be a permitted HTTP origin");
}

std::unique_ptr<S3CredentialFetcher> s3ContainerCredentials(S3ContainerSettings settings) {
  return std::make_unique<ContainerCredentials>(std::move(settings));
}

std::unique_ptr<S3CredentialFetcher> s3ImdsCredentials(S3ImdsSettings settings) {
  return std::make_unique<ImdsCredentials>(settings.origin());
}

S3WebIdentitySettings S3WebIdentitySettings::environment(std::string_view region) {
  if (!variable("AWS_ENDPOINT_URL_STS").empty() || !variable("AWS_ENDPOINT_URL").empty()) {
    throw credentialError(webIdentity, Kind::CONFIGURATION, "AWS_ENDPOINT_URL_STS and AWS_ENDPOINT_URL must be unset or empty");
  }
  auto separator = region.rfind('-');
  auto lower = [](char c) { return c >= 'a' && c <= 'z'; };
  auto digit = [](char c) { return c >= '0' && c <= '9'; };
  if (region.size() < 6 || region.size() > 63 || region[2] != '-' || region.starts_with("cn-") ||
      separator <= 3 || separator == region.npos || separator + 1 == region.size() ||
      !std::ranges::all_of(region.substr(0, 2), lower) ||
      !std::ranges::all_of(region.substr(3, separator - 3), lower) ||
      !std::ranges::all_of(region.substr(separator + 1), digit)) {
    throw credentialError(webIdentity, Kind::CONFIGURATION, "s3.region must be a commercial AWS region for STS");
  }
  return {variable("AWS_ROLE_ARN"), variable("AWS_WEB_IDENTITY_TOKEN_FILE"), variable("AWS_ROLE_SESSION_NAME"),
          "https://sts." + std::string(region) + ".amazonaws.com/"};
}

std::unique_ptr<S3CredentialFetcher> s3WebIdentityCredentials(S3WebIdentitySettings settings) {
  if (settings.sessionName.empty()) settings.sessionName = "luxir-" + newUuid();
  return std::make_unique<WebIdentityCredentials>(std::move(settings));
}

std::shared_ptr<S3CredentialProvider> s3RefreshingCredentials(std::unique_ptr<S3CredentialFetcher> fetcher,
                                                              S3RefreshTuning tuning, std::stop_token stop) {
  return std::make_shared<RefreshingCredentials>(std::move(fetcher), std::move(tuning), stop);
}

void validateS3Credentials(S3CredentialSource source, std::string_view region) {
  if (source == S3CredentialSource::CONTAINER) ContainerCredentials(S3ContainerSettings::environment()).check();
  if (source == S3CredentialSource::IMDS) S3ImdsSettings::environment().origin();
  if (source == S3CredentialSource::WEB_IDENTITY) WebIdentityCredentials(S3WebIdentitySettings::environment(region)).check();
}

std::shared_ptr<S3CredentialProvider> openS3Credentials(S3CredentialSource source, std::string_view region, std::stop_token stop) {
  if (source == S3CredentialSource::CONTAINER) {
    return s3RefreshingCredentials(s3ContainerCredentials(S3ContainerSettings::environment()), {}, stop);
  }
  if (source == S3CredentialSource::IMDS) return s3RefreshingCredentials(s3ImdsCredentials(S3ImdsSettings::environment()), {}, stop);
  if (source == S3CredentialSource::WEB_IDENTITY) {
    return s3RefreshingCredentials(s3WebIdentityCredentials(S3WebIdentitySettings::environment(region)), {}, stop);
  }
  return s3FixedCredentials({variable("AWS_ACCESS_KEY_ID"), variable("AWS_SECRET_ACCESS_KEY"), variable("AWS_SESSION_TOKEN")});
}

std::shared_ptr<S3CredentialProvider> s3FixedCredentials(S3Credentials credentials) {
  checkS3Credentials(credentials);
  LOG_INFO("S3 credentials: source env");
  if (!credentials.sessionToken.empty()) {
    LOG_WARN("S3 credentials: AWS_SESSION_TOKEN is fixed and cannot renew itself. Restart the node with new "
             "credentials before the session expires, or select credentials=container, credentials=imds or credentials=web-identity");
  }
  return std::make_shared<FixedCredentials>(std::move(credentials));
}

} // namespace luxir
