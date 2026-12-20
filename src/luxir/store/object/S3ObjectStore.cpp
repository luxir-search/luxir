// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "S3ObjectStore.h"
#include "S3Curl.h"
#include "S3List.h"
#include "Crc64Nvme.h"
#include "luxir/store/ReadServiceQueue.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <boost/intrusive/list.hpp>
#include <boost/intrusive/set.hpp>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace luxir {
namespace {

using Kind = ObjectStoreError::Kind;
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using Millis = std::chrono::milliseconds;

// Reads the provider for open or for one attempt. Null while a source that renews itself has nothing usable.
// A typed failure keeps its kind. Any other exception may quote what the provider holds, so it is replaced.
S3CredentialProvider::Snapshot readCredentials(const S3CredentialProvider& provider) {
  S3CredentialProvider::Snapshot result;
  try { result = provider.credentials(); }
  catch (const ObjectStoreError&) { throw; }
  catch (...) { throw ObjectStoreError(Kind::CONFIGURATION, "S3 credential provider failed"); }
  if (result) checkS3Credentials(result->credentials);
  return result;
}

using s3::curlRuntime;
using s3::CurlRuntime;
using s3::Easy;
using s3::easyHandle;
using s3::Multi;
using s3::Url;

bool dnsName(std::string_view text, bool dotted) {
  return !text.empty() && std::ranges::all_of(text, [&](unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || (dotted && c == '.');
  });
}

constexpr size_t kRegionHintBytes = 64;

bool validRegionHint(std::string_view value) {
  return value.size() <= kRegionHintBytes && dnsName(value, false);
}

bool redirectStatus(long status) { return status >= 300 && status < 400; }

void validateNamesAndLimits(const S3Options& options) {
  if (!dnsName(options.bucket, true) || !dnsName(options.region, false)) {
    throw ObjectStoreError(Kind::CONFIGURATION, "invalid S3 bucket or region");
  }
  if (!options.activeTransfers || options.activeTransfers > 4096 || !options.uploadTransfers ||
      options.uploadTransfers > 4096 || !options.maxAttempts || options.maxAttempts > 32) {
    throw ObjectStoreError(Kind::CONFIGURATION, "invalid S3 transfer or attempt limit");
  }
  for (auto duration : {options.timeout, options.uploadTimeout, options.connectTimeout, options.retryBase,
                        options.throttleBase}) {
    if (duration <= Millis(0) || duration > Millis(INT32_MAX)) {
      throw ObjectStoreError(Kind::CONFIGURATION, "S3 timeouts and backoff must be positive 32-bit milliseconds");
    }
  }
  if (options.stallTimeout <= std::chrono::seconds(0) || options.stallTimeout > std::chrono::seconds(INT32_MAX)) {
    throw ObjectStoreError(Kind::CONFIGURATION, "S3 stall timeout must be a positive 32-bit number of seconds");
  }
}

// `renews`: the credentials come from a source that renews them.
std::string bucketUrl(const S3Options& options, bool renews) {
  std::string endpoint = options.endpoint.empty() ? "https://s3." + options.region + ".amazonaws.com" : options.endpoint;
  curlRuntime(); // Option checks reach the URL parser before any store has initialized curl.
  Url url(curl_url(), curl_url_cleanup);
  if (!url) throw std::bad_alloc();
  auto get = [&](CURLUPart part) {
    char* raw = nullptr;
    curl_url_get(url.get(), part, &raw, 0);
    std::unique_ptr<char, decltype(&curl_free)> held(raw, curl_free);
    return held ? std::string(held.get()) : std::string();
  };
  auto invalid = [] { throw ObjectStoreError(Kind::CONFIGURATION, "S3 endpoint must be an HTTP(S) origin without credentials"); };
  if ((!endpoint.starts_with("https://") && !endpoint.starts_with("http://")) ||
      endpoint.find_first_of("@?#\r\n\t ") != std::string::npos ||
      curl_url_set(url.get(), CURLUPART_URL, endpoint.c_str(), (CURLU_DISALLOW_USER | CURLU_PATH_AS_IS)) != CURLUE_OK) invalid();
  if (get(CURLUPART_PATH) != "/") invalid();
  auto host = get(CURLUPART_HOST);
  auto port = get(CURLUPART_PORT);
  if (host.empty() || (!options.pathStyle && host.starts_with('['))) invalid();
  // A source that renews credentials hands out session tokens, which every request carries in a header. In
  // the clear they go only to this machine: to the endpoint's own host when it is a loopback address or the
  // name localhost. A bucket label in front of that host makes another name, which nothing ties to loopback.
  if (renews && endpoint.starts_with("http://") &&
      !(options.pathStyle && (s3::loopbackAddress(host) || s3::localhostName(host)))) {
    throw ObjectStoreError(Kind::CONFIGURATION, "S3 credentials from a source that renews them need an HTTPS endpoint. "
        "Plain HTTP is accepted only with path-style addressing of a loopback address or localhost.");
  }
  auto authority = host + (port.empty() ? "" : ":" + port);
  // A wildcard certificate, as AWS uses, covers one label, so a dotted bucket cannot be a verified host.
  if (!options.pathStyle && options.bucket.contains('.') && endpoint.starts_with("https://")) {
    throw ObjectStoreError(Kind::CONFIGURATION, "Virtual-hosted HTTPS requires a bucket name without dots. "
        "Set --store.option s3.path-style=true or --bucket-sync.option path-style=true.");
  }
  auto scheme = get(CURLUPART_SCHEME) + "://";
  return options.pathStyle ? scheme + authority + '/' + options.bucket + '/'
                           : scheme + options.bucket + '.' + authority + '/';
}

std::string_view trimHeader(std::string_view text) {
  auto first = text.find_first_not_of(" \t\r\n");
  if (first == text.npos) return {};
  return text.substr(first, text.find_last_not_of(" \t\r\n") + 1 - first);
}

bool headerIs(std::string_view actual, std::string_view lower) {
  return std::ranges::equal(actual, lower, [](char a, char b) {
    return (a >= 'A' && a <= 'Z' ? a + ('a' - 'A') : a) == b;
  });
}

bool number(std::string_view text, uint64_t& result) {
  if (text.empty()) return false;
  auto [ptr, error] = std::from_chars(text.data(), text.data() + text.size(), result);
  return error == std::errc() && ptr == text.data() + text.size();
}

bool exactRange(std::string_view header, const ObjectStore::Range& range) {
  if (!header.starts_with("bytes ")) return false;
  header.remove_prefix(6);
  auto dash = header.find('-');
  auto slash = header.find('/');
  if (dash == header.npos || slash == header.npos || dash >= slash) return false;
  uint64_t first = 0, last = 0, total = 0;
  return number(header.substr(0, dash), first) && number(header.substr(dash + 1, slash - dash - 1), last) &&
      number(header.substr(slash + 1), total) && first == range.op.offset &&
      last == range.op.offset + range.op.length - 1 && total == range.totalSize;
}

constexpr size_t kErrorBodyBytes = 16 << 10;
constexpr std::string_view credentialDeadline = "request deadline expired while waiting for credentials";
constexpr std::string_view credentialsMissing = "credentials are not available: the last fetch produced none to use";
constexpr std::string_view credentialsRejected =
    "credentials are not available: S3 rejected the ones in use as expired, and the last fetch produced no others";
constexpr uint32_t throttleCapMultiplier = 20;  // The longest throttling delay ceiling is this many times throttleBase.

// Response text that may appear in a message: letters, digits and the punctuation its kind of token uses.
bool diagnosticToken(std::string_view token, std::string_view punctuation = {}, size_t limit = 64) {
  return !token.empty() && token.size() <= limit && std::ranges::all_of(token, [&](unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || punctuation.contains((char)c);
  });
}

// A bounded header value kept in place: every AWS reply names itself, and most replies succeed.
template<size_t N> struct Token {
  std::array<char, N> text;
  size_t size = 0;
  void set(std::string_view value) {
    size = value.size();
    std::memcpy(text.data(), value.data(), size);
  }
  std::string_view view() const { return {text.data(), size}; }
};

// A server's retry hint. Zero for anything but a plain count of `unit` milliseconds.
Millis retryHint(std::string_view value, uint64_t unit) {
  uint64_t count = 0;
  return number(value, count) ? Millis((int64_t)(std::min<uint64_t>(count, INT32_MAX) * unit)) : Millis(0);
}

using TrustRoots = std::unique_ptr<X509_STORE, decltype(&X509_STORE_free)>;

// A CA file as read when the store opened. Empty for the system trust store.
struct Trust {
  std::string pem;  // Also fills curl's own store, which must not be empty on a host without system roots.
  TrustRoots roots = TrustRoots(nullptr, X509_STORE_free);  // The only certificates a server may chain to.
};

// Leaves the caller's OpenSSL error queue as it found it, however the scope ends.
struct ErrorMark {
  ErrorMark() { ERR_set_mark(); }
  ~ErrorMark() { ERR_pop_to_mark(); }
};

Trust loadTrust(const std::string& path) {
  Trust trust;
  if (path.empty()) return trust;
  auto& [pem, roots] = trust;
  ErrorMark mark;
  auto fail = [&] {
    throw ObjectStoreError(Kind::CONFIGURATION, "S3 TLS trust store cannot be loaded (ca-file " + path + ')');
  };
  using Bio = std::unique_ptr<BIO, decltype(&BIO_free)>;
  Bio file(BIO_new_file(path.c_str(), "rb"), BIO_free);
  std::array<char, 4096> chunk;
  int got = -1;
  while (file && (got = BIO_read(file.get(), chunk.data(), (int)chunk.size())) > 0) {
    pem.append(chunk.data(), (size_t)got);
    if (pem.size() > s3CaFileMaxBytes) fail();
  }
  if (got != 0 || pem.empty()) fail(); // A read error is negative, also after whole certificates.
  Bio bio(BIO_new_mem_buf(pem.data(), (int)pem.size()), BIO_free);
  roots.reset(X509_STORE_new());
  if (!bio || !roots) throw std::bad_alloc();
  // As curl does for its own store: any certificate of the bundle anchors a chain, not only a self-signed root.
  X509_STORE_set_flags(roots.get(), X509_V_FLAG_PARTIAL_CHAIN);
  auto noPassword = [](char*, int, int, void*) { return -1; }; // An encrypted block fails here. It never prompts.
  size_t count = 0;
  while (auto* cert = PEM_read_bio_X509(bio.get(), nullptr, noPassword, nullptr)) {
    bool added = X509_STORE_add_cert(roots.get(), cert) == 1;
    X509_free(cert);
    if (!added) fail();
    ++count;
  }
  // The reader stops at the end of the bundle or at a block it cannot decode.
  auto last = ERR_peek_last_error();
  if (!count || ERR_GET_LIB(last) != ERR_LIB_PEM || ERR_GET_REASON(last) != PEM_R_NO_START_LINE) fail();
  return trust;
}

// Curl calls this for each new TLS connection, after filling its own store, which verification then ignores.
// A failure is a configuration error raised before anything is sent.
CURLcode useTrust(CURL*, void* context, void* roots) {
  bool set = SSL_CTX_set1_verify_cert_store((SSL_CTX*)context, (X509_STORE*)roots) == 1;
  return set ? CURLE_OK : CURLE_SSL_CACERT_BADFILE;
}

// What the option checks prepare for the store that opens with them.
struct Checked {
  std::string baseUrl;
  Trust trust;
};

// `renews`: the provider that the store opens with renews its credentials, whatever source the options name.
Checked checkOptions(const S3Options& options, bool renews = false) {
  validateNamesAndLimits(options);
  renews |= options.credentials != S3CredentialSource::ENV;
  Checked checked = {bucketUrl(options, renews), loadTrust(options.caFile)};
  if (options.endpoint.starts_with("http://")) checked.trust = {}; // Checked for any endpoint, used only with TLS.
  return checked;
}

std::string tlsTrust(CURL* easy, const std::string& caFile, CURLcode code) {
  std::string detail = code == CURLE_SSL_CACERT_BADFILE ? "TLS trust store cannot be loaded" : "TLS verification failed";
  if (!caFile.empty()) return detail + " (ca-file " + caFile + ')';
  char* file = nullptr;
  char* directory = nullptr;
  curl_easy_getinfo(easy, CURLINFO_CAINFO, &file);
  curl_easy_getinfo(easy, CURLINFO_CAPATH, &directory);
  detail += " (CA file ";
  detail += file && *file ? file : "unset";
  detail += ", CA directory ";
  detail += directory && *directory ? directory : "unset";
  detail += ')';
  return detail;
}

std::string encodeChecksum(uint64_t checksum) {
  std::array<unsigned char, 8> bytes;
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (unsigned char)(checksum >> (56 - 8 * i));
  std::array<unsigned char, 13> encoded;
  EVP_EncodeBlock(encoded.data(), bytes.data(), (int)bytes.size());
  return std::string((const char*)encoded.data(), 12);
}

std::optional<uint64_t> decodeChecksum(std::string_view value) {
  if (value.size() != 12 || !value.ends_with('=')) return {};
  std::array<unsigned char, 9> bytes;
  if (EVP_DecodeBlock(bytes.data(), (const unsigned char*)value.data(), (int)value.size()) != 9) return {};
  uint64_t checksum = 0;
  for (size_t i = 0; i < 8; ++i) checksum = (checksum << 8) | bytes[i];
  return encodeChecksum(checksum) == value ? std::optional(checksum) : std::nullopt;
}

std::string payloadHash(std::span<const std::byte> data) {
  std::array<unsigned char, 32> digest;
  if (!EVP_Digest(data.data(), data.size(), digest.data(), nullptr, EVP_sha256(), nullptr)) {
    throw std::runtime_error("cannot hash the S3 payload");
  }
  constexpr std::string_view hex = "0123456789abcdef";
  std::string result;
  result.reserve(64);
  for (auto byte : digest) {
    result += hex[byte >> 4];
    result += hex[byte & 15];
  }
  return result;
}

bool validValidator(std::string_view value) {
  return value.size() > 2 && value.starts_with('"') && value.ends_with('"') &&
      std::ranges::all_of(value.substr(1, value.size() - 2), [](unsigned char c) {
        return c > 32 && c < 127 && c != '"' && c != ',';
      });
}

bool beforeSend(CURLcode code) {
  return code == CURLE_COULDNT_RESOLVE_HOST || code == CURLE_COULDNT_CONNECT ||
      code == CURLE_SSL_CONNECT_ERROR || code == CURLE_PEER_FAILED_VERIFICATION || code == CURLE_SSL_CACERT_BADFILE;
}

bool retryNetwork(CURLcode code) {
  switch (code) {
  case CURLE_COULDNT_RESOLVE_HOST:
  case CURLE_COULDNT_CONNECT:
  case CURLE_SSL_CONNECT_ERROR:
  case CURLE_OPERATION_TIMEDOUT:
  case CURLE_SEND_ERROR:
  case CURLE_RECV_ERROR:
  case CURLE_GOT_NOTHING:
  case CURLE_PARTIAL_FILE:
    return true;
  default:
    return false;
  }
}

} // namespace

struct S3ObjectStore::State {
  struct Attempt;
  struct Waiter {
    std::mutex mutex;
    std::condition_variable ready;
    bool done = false;
    std::exception_ptr error;
    std::optional<Reply> reply;
  };
  struct Request;
  struct ReadLink : ReadQueueLink {  // A ranged read's place among the reads waiting for a slot.
    Request* request = nullptr;
  };
  struct Request : boost::intrusive::list_base_hook<> {
    boost::intrusive::set_member_hook<> timer;
    ReadLink read;                          // Queued in State::reads, by the reactor only.
    Range range = {};                       // Borrowed key, validator and destination for an async range.
    Control control = {Operation::GET, {}};
    std::string hash;                  // Computed by the caller before admission.
    std::optional<Failure> firstAmbiguous; // Set before interpreting an ambiguous reply.
    std::optional<Failure> lastFailure;
    Waiter* waiter = nullptr;           // Sync caller waits until the reactor publishes its result.
    std::unique_ptr<Completion> completion;
    std::exception_ptr error;
    std::unique_ptr<Attempt> attempt;   // Only live while this request owns a connection slot.
    Time deadline;
    Time wake;                         // Retry due time or deadline, whichever should fire first.
    uint32_t attempts = 0;
    uint32_t ambiguousAttempt = 0; // Attempt that set firstAmbiguous.
    uint32_t throttles = 0;        // Attempts answered by a throttling reply. They spend none of maxAttempts.
    // Set while no credentials are usable: the provider's fetch round that this request joined. It waits on
    // the timers alone, with no slot and no place in a ready queue.
    std::shared_ptr<const S3CredentialRound> credentialRound;
    bool credentialsAwaited = false;  // Joined a round since its last attempt was sent. It joins no second one.
    // S3 rejected the token of an attempt and the request went back to be signed with other credentials. That
    // happens once: a second rejection ends the request.
    bool authReplayed = false;

    void markAmbiguous(Kind kind, uint16_t status = 0) noexcept {
      if (conditional() && !firstAmbiguous) {
        firstAmbiguous.emplace(Failure{kind, status});
        ambiguousAttempt = attempts;
      }
    }

    bool ranged() const { return waiter == nullptr; }
    bool writing() const { return control.op >= Operation::PUT; }
    Condition::Admission admission() const {
      if (control.condition) return control.condition->admission;
      if (control.op == Operation::REMOVE) return Condition::CLEANUP;
      return control.lane;
    }
    bool conditional() const { return control.condition.has_value(); }
    bool head() const { return control.op == Operation::HEAD || control.op == Operation::CHECKSUM; }
    std::string_view key() const { return ranged() ? range.key : control.key; }
    const char* method() const {
      switch (control.op) {
      case Operation::HEAD:
      case Operation::CHECKSUM: return "HEAD";
      case Operation::PUT:
      case Operation::PART: return "PUT";
      case Operation::BEGIN:
      case Operation::COMPLETE: return "POST";
      case Operation::ABORT:
      case Operation::REMOVE: return "DELETE";
      default: return "GET";
      }
    }
  };
  using Queue = boost::intrusive::list<Request>;
  struct Earlier {
    bool operator()(const Request& a, const Request& b) const { return a.wake < b.wake; }
  };
  using Timers = boost::intrusive::multiset<Request, boost::intrusive::compare<Earlier>,
      boost::intrusive::member_hook<Request, boost::intrusive::set_member_hook<>, &Request::timer>>;

  struct Attempt {
    State& state;
    Request& request;
    Url url = Url(curl_url(), curl_url_cleanup);  // The easy handle borrows this parsed URL.
    Easy easy = easyHandle();
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers =
        std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)>(nullptr, curl_slist_free_all);
    Reply reply;
    std::string contentRange;
    std::string checksumType;
    std::string errorBody;              // Only the first kErrorBodyBytes from an HTTP error.
    uint64_t errorDropped = 0;          // Bytes of that body past them, which nothing has looked at.
    Token<kRegionHintBytes> bucketRegion; // Validated x-amz-bucket-region, empty when repeated.
    bool sawBucketRegion = false;        // Counts even an invalid or empty header toward duplication.
    Token<64> requestId;                // x-amz-request-id and x-amz-id-2, each kept only as a bounded token.
    Token<128> extendedId;
    Millis retryAfter = Millis(0);      // The longer of a valid Retry-After and x-amz-retry-after.
    std::optional<uint64_t> length;
    std::exception_ptr callbackError;
    const char* invalid = nullptr;       // Protocol error recorded without throwing through curl.
    uint64_t bytes = 0;                 // Reset on every HTTP response, including an internal retry.
    uint64_t generation = 0;            // Of the credentials that signed this attempt, which a rejection names.
    long status = 0;
    bool finalHeaders = false;

    Attempt(State& state, Request& request) : state(state), request(request) {
      if (!url || !easy) throw std::bad_alloc();
    }
    void header(const std::string& line) {
      auto* first = headers.get();
      auto* added = curl_slist_append(first, line.c_str());
      if (!added) throw std::bad_alloc();
      if (!first) headers.reset(added);
    }
    template<class T> void option(CURLoption name, T value) {
      if (curl_easy_setopt(easy.get(), name, value) != CURLE_OK) {
        throw state.failure(Kind::CONFIGURATION, request, "cannot configure curl request");
      }
    }
    bool acceptsBody() const {
      return request.ranged() ? status == 206 : status >= 200 && status < 300;
    }
    // The server's names for this exchange, for whoever asks its operator about a failure. Rendering allocates,
    // so a caller first records whatever must survive a throw.
    std::string ids() const {
      if (!requestId.size && !extendedId.size) return {};
      auto text = requestId.size ? "request id " + std::string(requestId.view()) : std::string();
      if (extendedId.size) text += (text.empty() ? "" : ", ") + ("extended id " + std::string(extendedId.view()));
      return " (" + text + ')';
    }

    size_t responseHeader(std::string_view line) {
      if (line.starts_with("HTTP/")) {
        auto space = line.find(' ');
        uint64_t code = 0;
        if (space == line.npos || !number(line.substr(space + 1, 3), code)) return 0;
        status = (long)code;
        if (status == 408 || (status >= 500 && status <= 599)) {
          request.markAmbiguous(Kind::RETRY_EXHAUSTED, (uint16_t)status);
        }
        finalHeaders = false;
        invalid = nullptr;
        length.reset();
        contentRange.clear();
        checksumType.clear();
        errorBody.clear();
        errorDropped = 0;
        bucketRegion.size = 0;
        sawBucketRegion = false;
        requestId.size = 0;
        extendedId.size = 0;
        retryAfter = Millis(0);
        reply = Reply();
        bytes = 0;
      } else if (trimHeader(line).empty()) {
        if (status < 200) return line.size();
        finalHeaders = true;
        if (request.ranged() && status == 206) {
          if (!exactRange(contentRange, request.range)) invalid = "unexpected Content-Range interval or total size";
          else if (length && *length > request.range.op.length) invalid = "oversized range response";
          else if (!request.range.version.empty() && request.range.version != reply.version) invalid = "unexpected range validator";
        } else if (acceptsBody() && !request.head() && request.control.op != Operation::COMPLETE &&
                   length && *length > request.control.limit) {
          invalid = "response exceeds whole-get limit";
        }
        if (invalid) return 0;
      } else if (!finalHeaders) {
        auto colon = line.find(':');
        if (colon == line.npos) return line.size();
        auto name = line.substr(0, colon);
        auto value = trimHeader(line.substr(colon + 1));
        if ((redirectStatus(status) || status == 400) && headerIs(name, "x-amz-bucket-region")) {
          if (std::exchange(sawBucketRegion, true)) bucketRegion.size = 0;
          else if (validRegionHint(value)) bucketRegion.set(value);
        }
        if (headerIs(name, "x-amz-request-id") && diagnosticToken(value, "-", requestId.text.size())) requestId.set(value);
        if (headerIs(name, "x-amz-id-2") && diagnosticToken(value, "+/=", extendedId.text.size())) extendedId.set(value);
        if (headerIs(name, "retry-after")) retryAfter = std::max(retryAfter, retryHint(value, 1000));
        if (headerIs(name, "x-amz-retry-after")) retryAfter = std::max(retryAfter, retryHint(value, 1));
        if (!acceptsBody()) return line.size();
        if (headerIs(name, "content-range")) {
          if (!contentRange.empty()) invalid = "duplicate Content-Range";
          else contentRange = value;
        } else if (headerIs(name, "etag")) {
          if (!reply.version.empty()) invalid = "duplicate ETag";
          else reply.version = value;
        } else if (request.control.op == Operation::CHECKSUM && headerIs(name, "x-amz-checksum-crc64nvme")) {
          if (reply.checksum || !(reply.checksum = decodeChecksum(value))) invalid = "invalid CRC64NVME checksum";
        } else if (request.control.op == Operation::CHECKSUM && headerIs(name, "x-amz-checksum-type")) {
          checksumType = value;
        } else if (headerIs(name, "content-length")) {
          uint64_t count = 0;
          if (length || !number(value, count)) invalid = "invalid Content-Length";
          else length = count;
        }
      }
      return line.size();
    }

    static size_t headerCallback(char* data, size_t unit, size_t count, void* ctx) noexcept {
      auto& self = *(Attempt*)ctx;
      try { return self.responseHeader(std::string_view(data, unit * count)); }
      catch (...) { self.callbackError = std::current_exception(); return 0; }
    }

    static size_t writeCallback(char* data, size_t unit, size_t count, void* ctx) noexcept {
      auto& self = *(Attempt*)ctx;
      auto delivered = unit * count;
      size_t length = delivered;
      if (!self.acceptsBody()) {
        if (self.finalHeaders && self.status >= 300) {
          auto copy = std::min(length, kErrorBodyBytes - self.errorBody.size());
          self.errorDropped += length - copy;
          try { self.errorBody.append(data, copy); }
          catch (...) { self.callbackError = std::current_exception(); return 0; }
        }
        return length;
      }
      if (!self.finalHeaders || self.invalid) return 0;
      auto& request = self.request;
      if (request.control.op == Operation::COMPLETE && self.reply.bytes.empty()) {
        // AWS sends leading whitespace while assembling parts. Bound the XML,
        // without counting the heartbeat as part of the response document.
        auto body = std::string_view(data, length);
        auto first = body.find_first_not_of(" \t\r\n");
        if (first == body.npos) return delivered;
        data += first;
        length -= first;
      }
      auto limit = request.ranged() ? request.range.op.length : request.control.limit;
      if (length > limit - self.bytes) {
        self.invalid = "oversized response body";
        return 0;
      }
      if (request.ranged()) {
        std::memcpy(request.range.op.dest + self.bytes, data, length);
        if (auto* context = request.range.op.context) context->bytes.fetch_add(length, std::memory_order_relaxed);
      } else {
        try { self.reply.bytes.append(data, length); }
        catch (...) { self.callbackError = std::current_exception(); return 0; }
      }
      self.bytes += length;
      return delivered;
    }
  };

  const std::shared_ptr<const CurlRuntime> runtime; // Survives all curl handles, including on a draining worker.
  const S3Options options;
  const std::shared_ptr<S3CredentialProvider> credentials;
  const bool renews;                   // The credentials come from a source that can replace the ones S3 rejects.
  const std::string baseUrl;
  const std::string signature;
  const Trust trust;
  Multi multi = Multi(curl_multi_init(), curl_multi_cleanup);
  std::mutex mutex;
  std::condition_variable completionReady;
  Queue incoming;                      // Threads submit here under mutex.
  Queue completed;                     // Reactor hands off callback work under mutex.
  bool stopping = false;
  bool ioStopped = false;
  bool attached = false;                // This store listens to the provider, and so stops it.
  std::mutex joinMutex;                 // Serializes external shutdown callers.
  std::thread io;
  std::thread callbacks;
  std::thread::id callbackId;
  Queue ready[Condition::ADMISSION_COUNT]; // Control and small PUTs can proceed during bulk writes.
  // Ranged reads waiting for a CONTROL slot, by ReadClass and then by turns between ReadContexts. Control
  // requests in ready[CONTROL] go before them: an open's HEAD or a manifest PUT does not wait out the
  // range waves of large cold files.
  ReadServiceQueue reads;
  std::vector<std::pair<const char*, ReadClass>> promotions;  // Under mutex: see S3ObjectStore::promoteRange.
  std::atomic<bool> cancelPending = false;  // A stop callback asks the reactor to scan timers.
  std::atomic<bool> credentialsChanged = false;  // A fetch round ended: the reactor scans timers for its waiters.
  Timers timers;                       // One wakeup per queued, delayed or active transfer.
  uint32_t active[Condition::ADMISSION_COUNT] = {};
  std::minstd_rand random = std::minstd_rand(std::random_device()());
  std::atomic<uint64_t> requests = 0;
  std::atomic<uint64_t> attempts = 0;
  std::atomic<uint64_t> retries = 0;
  std::atomic<uint64_t> backoffs = 0;
  std::atomic<uint64_t> ambiguousBegins = 0;
  std::atomic<uint64_t> throttles = 0;
  std::atomic<uint64_t> credentialWaiters = 0;  // Requests with a credentialRound.
  std::atomic<uint64_t> authReplays = 0;        // Requests with authReplayed.
  std::atomic<uint64_t> requestErrors = 0;     // Completions that deliver an exception.
  std::atomic<uint64_t> unknownWrites = 0;     // Completions that return UNKNOWN.
  // The newest generation that this store reported to the provider as rejected. Zero again once a newer one
  // has worked and the provider was told. Reactor only.
  uint64_t rejectedGeneration = 0;

  State(std::shared_ptr<const CurlRuntime> runtime, S3Options options,
        std::shared_ptr<S3CredentialProvider> credentials, Checked checked)
      : runtime(std::move(runtime)), options(std::move(options)), credentials(std::move(credentials)),
        renews(this->credentials->renews()), baseUrl(std::move(checked.baseUrl)),
        signature("aws:amz:" + this->options.region + ":s3"), trust(std::move(checked.trust)) {
    if (!multi) throw std::bad_alloc();
    auto cap = (long)(this->options.activeTransfers + this->options.uploadTransfers + 2);
    if (curl_multi_setopt(multi.get(), CURLMOPT_MAX_TOTAL_CONNECTIONS, cap) != CURLM_OK ||
        curl_multi_setopt(multi.get(), CURLMOPT_MAX_HOST_CONNECTIONS, cap) != CURLM_OK ||
        curl_multi_setopt(multi.get(), CURLMOPT_MAXCONNECTS, cap) != CURLM_OK ||
        curl_multi_setopt(multi.get(), CURLMOPT_PIPELINING, CURLPIPE_NOTHING) != CURLM_OK) {
      throw std::runtime_error("cannot configure S3 connection pool");
    }
  }

  ~State() {
    // The refresh worker wakes this multi, so it ends first, also for a store whose threads never started.
    if (attached) credentials->stop();
    // If the last store owner was released by a callback, the workers still own State
    // until they finish draining. The last worker can reap the other thread here.
    join(io);
    join(callbacks);
  }

  static void join(std::thread& thread) noexcept {
    if (!thread.joinable()) return;
    if (thread.get_id() == std::this_thread::get_id()) thread.detach();
    else thread.join();
  }

  // Opens a store: the first credentials are in hand before the reactor starts or anything is asked of the bucket.
  static std::shared_ptr<State> open(S3Options options, Checked checked, std::shared_ptr<S3CredentialProvider> credentials) {
    if (!credentials) throw std::invalid_argument("S3 needs a credential provider");
    if (!readCredentials(*credentials)) throw ObjectStoreError(Kind::RETRY_EXHAUSTED, "S3 credentials are not available");
    auto state = std::make_shared<State>(curlRuntime(), std::move(options), std::move(credentials), std::move(checked));
    state->start(state);
    return state;
  }

  void start(const std::shared_ptr<State>& self) {
    // Before the reactor: a request that waits for credentials must not miss the end of a fetch round. The
    // worker ends the round first and stores this bit after, so the reactor that takes the bit sees the round.
    credentials->listen([this] {
      credentialsChanged.store(true, std::memory_order_release);
      curl_multi_wakeup(multi.get());
    });
    attached = true;
    callbacks = std::thread([self] { self->deliver(); });
    callbackId = callbacks.get_id();
    try { io = std::thread([self] { self->run(); }); }
    catch (...) {
      markIoStopped();
      join(callbacks);
      throw;
    }
  }

  void stop() noexcept {
    {
      std::lock_guard lock(mutex);
      stopping = true;
      curl_multi_wakeup(multi.get());
    }
    // Outside the reactor's lock. A fetch in flight is interrupted, so a silent endpoint does not hold this up.
    if (attached) credentials->stop();
    if (std::this_thread::get_id() == callbackId) return;
    std::lock_guard lock(joinMutex);
    join(io);
    join(callbacks);
  }

  bool submit(std::unique_ptr<Request>& request) {
    requests.fetch_add(1, std::memory_order_relaxed);
    // Every request passes here, so no probe or part is sent under a key that a later request could not use.
    if (auto key = request->key(); key.size() > s3MaxKeyBytes) {
      auto shown = key.substr(0, 64);
      while (!shown.empty() && ((unsigned char)key[shown.size()] & 0xC0) == 0x80) shown.remove_suffix(1);
      throw ObjectStoreError(Kind::CONFIGURATION, "S3 object key of " + std::to_string(key.size()) +
          " bytes exceeds the limit of " + std::to_string(s3MaxKeyBytes) + " UTF-8 bytes, prefix included (bucket " +
          options.bucket + ", key " + std::string(shown) + "...)");
    }
    auto timeout = request->writing() ? options.uploadTimeout : options.timeout;
    if (request->control.op == Operation::ABORT) timeout = std::min(timeout, Millis(2000));
    request->deadline = Clock::now() + timeout;
    std::lock_guard lock(mutex);
    if (stopping) return false;
    auto notify = incoming.empty();
    incoming.push_back(*request.release());
    if (notify) curl_multi_wakeup(multi.get());
    return true;
  }

  ObjectStoreError failure(Kind kind, const Request& request, std::string_view detail) const {
    return ObjectStoreError(kind, "S3 " + std::string(detail) + " (bucket " + options.bucket +
                                  ", key " + std::string(request.key()) + ")");
  }

  void countAttempt(Request& request) noexcept {
    attempts.fetch_add(1, std::memory_order_relaxed);
    if (request.attempts++) retries.fetch_add(1, std::memory_order_relaxed);
    if (request.ranged()) {
      if (auto* context = request.range.op.context) context->requests.fetch_add(1, std::memory_order_relaxed);
    }
  }

  void begin(Request& request, Time now, const S3CredentialSnapshot& signer) {
    auto attempt = std::make_unique<Attempt>(*this, request);
    const auto& auth = signer.credentials;
    attempt->generation = signer.generation;
    auto url = baseUrl + s3::encode(request.key(), true) + std::string(request.control.query);
    // Parse the object path verbatim before giving it to curl's S3 signer. The
    // signer rejects CURLOPT_PATH_AS_IS on an easy handle in current curl.
    if (curl_url_set(attempt->url.get(), CURLUPART_URL, url.c_str(), CURLU_PATH_AS_IS | CURLU_DISALLOW_USER) != CURLUE_OK) {
      throw failure(Kind::CONFIGURATION, request, "cannot construct the object URL");
    }
    attempt->option(CURLOPT_CURLU, attempt->url.get());
    attempt->option(CURLOPT_PROTOCOLS_STR, options.endpoint.starts_with("http://") ? "http" : "https");
    attempt->option(CURLOPT_HTTP_VERSION, (long)CURL_HTTP_VERSION_1_1);
    attempt->option(CURLOPT_FOLLOWLOCATION, 0L);
    attempt->option(CURLOPT_PROXY, "");
    attempt->option(CURLOPT_NOSIGNAL, 1L);
    attempt->option(CURLOPT_SSL_VERIFYPEER, 1L);
    attempt->option(CURLOPT_SSL_VERIFYHOST, 2L);
    if (trust.roots) {
      curl_blob bundle = {(void*)trust.pem.data(), trust.pem.size(), CURL_BLOB_NOCOPY};
      attempt->option(CURLOPT_CAINFO_BLOB, &bundle);
      attempt->option(CURLOPT_SSL_CTX_FUNCTION, &useTrust);
      attempt->option(CURLOPT_SSL_CTX_DATA, trust.roots.get());
    }
    attempt->option(CURLOPT_HTTP_CONTENT_DECODING, 0L);
    attempt->option(CURLOPT_SUPPRESS_CONNECT_HEADERS, 1L);
    attempt->option(CURLOPT_AWS_SIGV4, signature.c_str());
    attempt->option(CURLOPT_USERNAME, auth.accessKey.c_str());
    attempt->option(CURLOPT_PASSWORD, auth.secretKey.c_str());
    if (!auth.sessionToken.empty()) attempt->header("x-amz-security-token: " + auth.sessionToken);
    if (request.ranged()) {
      auto op = request.range.op;
      auto interval = std::to_string(op.offset) + '-' + std::to_string(op.offset + op.length - 1);
      attempt->option(CURLOPT_RANGE, interval.c_str());
      if (!request.range.version.empty()) attempt->header("If-Match: " + std::string(request.range.version));
    } else if (request.head()) {
      attempt->option(CURLOPT_NOBODY, 1L);
      if (request.control.op == Operation::CHECKSUM) attempt->header("x-amz-checksum-mode: ENABLED");
    } else if (request.writing()) {
      const auto& command = request.control;
      attempt->option(CURLOPT_CUSTOMREQUEST, request.method());
      // Curl can silently replay a stale pooled request. Use a fresh connection
      // when replay would hide a lost conditional reply or create another upload.
      if (request.conditional() || command.op == Operation::BEGIN) attempt->option(CURLOPT_FRESH_CONNECT, 1L);
      if (!request.hash.empty()) {
        attempt->header("x-amz-content-sha256: " + request.hash);
        attempt->header("Expect:");
        attempt->header(command.op == Operation::COMPLETE ? "Content-Type: application/xml"
                                                            : "Content-Type: application/octet-stream");
        attempt->option(CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)command.data.size());
        attempt->option(CURLOPT_POSTFIELDS, command.data.empty() ? "" : (const char*)command.data.data());
      }
      if (command.condition) {
        if (command.condition->version) attempt->header("If-Match: " + std::string(*command.condition->version));
        else attempt->header("If-None-Match: *");
      }
      if (command.op == Operation::BEGIN) attempt->header("x-amz-checksum-algorithm: CRC64NVME");
      if (command.op == Operation::BEGIN || command.op == Operation::COMPLETE) {
        attempt->header("x-amz-checksum-type: FULL_OBJECT");
      }
      if (command.op == Operation::COMPLETE) {
        attempt->header("x-amz-mp-object-size: " + std::to_string(command.checksum->size));
      }
      if (command.checksum) {
        attempt->header("x-amz-checksum-crc64nvme: " + encodeChecksum(command.checksum->crc64nvme));
      }
    }
    attempt->option(CURLOPT_HTTPHEADER, attempt->headers.get());
    attempt->option(CURLOPT_WRITEFUNCTION, &Attempt::writeCallback);
    attempt->option(CURLOPT_WRITEDATA, attempt.get());
    attempt->option(CURLOPT_HEADERFUNCTION, &Attempt::headerCallback);
    attempt->option(CURLOPT_HEADERDATA, attempt.get());
    attempt->option(CURLOPT_PRIVATE, &request);

    auto remaining = std::chrono::ceil<Millis>(request.deadline - std::max(now, Clock::now()));
    if (remaining <= Millis(0)) throw failure(Kind::RETRY_EXHAUSTED, request, "request deadline expired");
    attempt->option(CURLOPT_TIMEOUT_MS, (long)remaining.count());
    attempt->option(CURLOPT_CONNECTTIMEOUT_MS, (long)std::min(options.connectTimeout, remaining).count());
    // A completion can legitimately make no payload progress until assembly ends.
    if (request.control.op != Operation::COMPLETE) {
      attempt->option(CURLOPT_LOW_SPEED_LIMIT, 1L);
      attempt->option(CURLOPT_LOW_SPEED_TIME, (long)options.stallTimeout.count());
    }
    if (curl_multi_add_handle(multi.get(), attempt->easy.get()) != CURLM_OK) {
      throw failure(Kind::CONFIGURATION, request, "cannot start curl transfer");
    }
    countAttempt(request);
    ++active[request.admission()];
    request.attempt = std::move(attempt);
  }

  std::unique_ptr<Attempt> detach(Request& request) noexcept {
    auto attempt = std::move(request.attempt);
    if (attempt) {
      curl_multi_remove_handle(multi.get(), attempt->easy.get());
      --active[request.admission()];
    }
    return attempt;
  }

  void finish(Request& request, std::exception_ptr error, std::optional<Reply> reply = {}) noexcept {
    if (request.timer.is_linked()) timers.erase(timers.iterator_to(request));
    auto& queue = ready[request.admission()];
    if (request.is_linked()) queue.erase(queue.iterator_to(request));
    if (request.read.queued) reads.remove(&request.read);
    if (std::exchange(request.credentialRound, nullptr)) credentialWaiters.fetch_sub(1, std::memory_order_relaxed);
    // Deadline, shutdown and cancellation can interrupt an applying transfer.
    if (error && request.conditional() && (request.firstAmbiguous || request.attempt)) {
      if (request.attempt) request.markAmbiguous(Kind::CANCELLED);
      if (!request.lastFailure) request.lastFailure.emplace(Failure{Kind::DAMAGED});
      try { std::rethrow_exception(error); }
      catch (const ObjectStoreError& e) { request.lastFailure->kind = e.kind(); }
      catch (...) {}

      reply.emplace();
      reply->outcome = Outcome::UNKNOWN;
      reply->firstAmbiguous = std::move(request.firstAmbiguous);
      reply->lastFailure = std::move(request.lastFailure);
      error = {};
      unknownWrites.fetch_add(1, std::memory_order_relaxed);
    } else if (error) {
      requestErrors.fetch_add(1, std::memory_order_relaxed);
    }
    detach(request);
    if (request.waiter) {
      std::unique_ptr<Request> owner(&request);
      auto& waiter = *request.waiter;
      // Signal a blocked caller directly. There is no callback on this path.
      std::lock_guard lock(waiter.mutex);
      waiter.error = std::move(error);
      waiter.reply = std::move(reply);
      owner.reset();
      waiter.done = true;
      waiter.ready.notify_one();
    } else {
      request.error = std::move(error);
      std::lock_guard lock(mutex);
      completed.push_back(request);
      completionReady.notify_one();
    }
  }

  // Ends a request whose next attempt was never sent, for a local reason. The reply to an earlier attempt
  // does not describe this failure, so the last record starts empty and takes only the new kind. The first
  // ambiguity mark stays: an earlier attempt may still have applied.
  void finishUnsent(Request& request, std::exception_ptr error) noexcept {
    if (request.lastFailure) *request.lastFailure = Failure{Kind::DAMAGED};
    finish(request, std::move(error));
  }

  // Why a request that waited for credentials got none.
  static std::string_view missing(const Request& request) {
    return request.authReplayed ? credentialsRejected : credentialsMissing;
  }

  // A slot is free for this request. It takes it only with credentials to sign with. Without any, a source
  // that renews itself is fetching or backing off, and the request joins that round and waits on the timers,
  // where its deadline, cancellation and shutdown still find it. It joins one round, not an outage.
  void startAttempt(Request& request, Time now) noexcept {
    try {
      auto auth = readCredentials(*credentials);
      if (!auth) {
        // The round is taken, and asked whether it has ended, between two samples. One that had ended left
        // what the second sample sees. One that was still open may end at any time from here on, with new
        // keys too: the request joins it all the same, and its end sets the bit that the reactor scans on.
        auto round = credentials->round();
        bool ended = !round || round->ended.load(std::memory_order_acquire);
        auth = readCredentials(*credentials);
        if (!auth) {
          if (ended && round && round->failure) throw failure(*round->failure, request, missing(request));
          if (ended || request.credentialsAwaited) {
            throw failure(Kind::RETRY_EXHAUSTED, request, request.credentialsAwaited
                ? "credentials are not available: they ran out before the request could be sent"
                : "credentials are not available");
          }
          // From here on only local reasons can end the request, and the reply to an earlier attempt describes
          // none of them. The first ambiguity mark stays: that attempt may still have applied.
          if (request.lastFailure) *request.lastFailure = Failure{Kind::DAMAGED};
          request.credentialRound = std::move(round);
          request.credentialsAwaited = true;
          credentialWaiters.fetch_add(1, std::memory_order_relaxed);
          return;
        }
      }
      begin(request, now, *auth);
      request.credentialsAwaited = false;
    } catch (...) {
      finishUnsent(request, std::current_exception());
    }
  }

  // A fetch round ended. Each request that joined it takes that round's own result, whatever later rounds
  // did: back to its queue if the round left credentials to use, and ended with the round's failure if not.
  void resumeWaiters() noexcept {
    if (!credentialsChanged.exchange(false, std::memory_order_acquire)) return;
    if (!credentialWaiters.load(std::memory_order_relaxed)) return;
    auto now = Clock::now();
    for (auto it = timers.begin(); it != timers.end();) {
      auto& request = *it++;
      if (!request.credentialRound || !request.credentialRound->ended.load(std::memory_order_acquire)) continue;
      auto failed = request.credentialRound->failure;
      if (!failed) {
        request.credentialRound.reset();
        credentialWaiters.fetch_sub(1, std::memory_order_relaxed);
        enqueue(request);  // A ranged read that nobody waits for any more is found there, as any queued one is.
        continue;
      }
      try {
        // The request's own end goes first: a deadline that passed while the fetch ran is a timeout, and a
        // ranged read that nobody waits for is abandoned, so a reader that joined it late reads again.
        if (request.deadline <= now) throw failure(Kind::RETRY_EXHAUSTED, request, credentialDeadline);
        if (request.ranged() && request.range.op.context) request.range.op.context->check();
        throw failure(*failed, request, missing(request));
      } catch (...) { finishUnsent(request, std::current_exception()); }
    }
  }

  bool canRetry(const Request& request, Time now) const {
    return request.attempts - request.throttles < options.maxAttempts && now < request.deadline;
  }

  void delay(Request& request, Time wake) {
    timers.erase(timers.iterator_to(request));
    request.wake = wake;
    timers.insert(request);
    backoffs.fetch_add(1, std::memory_order_relaxed);
  }

  void retry(Request& request, Time now, std::string_view detail) {
    if (!canRetry(request, now)) {
      throw failure(Kind::RETRY_EXHAUSTED, request, std::string(detail) + ": retry budget exhausted");
    }
    auto shift = std::min(request.attempts - request.throttles - 1, 5u);
    auto ceiling = options.retryBase * (1u << shift);
    auto millis = std::uniform_int_distribution<int64_t>(ceiling.count() / 2, ceiling.count())(random);
    delay(request, std::min(request.deadline, now + Millis(millis)));
  }

  // The server asked for less traffic, so the wait is longer than after a failed attempt and spends no
  // attempt. Only the deadline bounds it: a request ends once its next attempt could not start in time.
  void retryThrottled(Request& request, Time now, Millis hint, std::string_view detail) {
    throttles.fetch_add(1, std::memory_order_relaxed);
    auto ceiling = options.throttleBase * std::min(1u << std::min(request.throttles++, 5u), throttleCapMultiplier);
    auto wait = std::max(hint, Millis(std::uniform_int_distribution<int64_t>(0, ceiling.count())(random)));
    if (now + wait >= request.deadline) {
      throw failure(Kind::RETRY_EXHAUSTED, request, std::string(detail) + ": throttled past the request deadline");
    }
    delay(request, now + wait);
  }

  void transferDone(Request& request, CURLcode code) noexcept {
    try {
      auto attempt = detach(request);
      auto status = attempt->status;
      auto headers = attempt->finalHeaders;
      auto op = request.control.op;
      auto now = Clock::now();
      bool hadAmbiguity = request.firstAmbiguous.has_value();
      // Both marks come before anything below can throw, string construction included: a write that may
      // have applied must end UNKNOWN, never as an error that says it did not. The second is a provisional
      // reason, kept until a complete 2xx body proves the outcome.
      if (request.conditional() && (!headers || retryNetwork(code)) && !beforeSend(code)) {
        request.markAmbiguous(Kind::RETRY_EXHAUSTED, (uint16_t)status);
      }
      if (status >= 200 && status < 300) request.markAmbiguous(Kind::DAMAGED, (uint16_t)status);
      if (request.conditional()) request.lastFailure.emplace(Failure{Kind::DAMAGED, (uint16_t)status});
      // A conditional request's records of this attempt: the last failure, and the first ambiguous one if
      // this attempt made it.
      auto records = [&](auto&& name) {
        if (!request.conditional()) return;
        name(*request.lastFailure);
        if (request.firstAmbiguous && request.ambiguousAttempt == request.attempts) name(*request.firstAmbiguous);
      };
      auto record = [&](std::string_view replyCode) { records([&](Failure& failure) { failure.code = replyCode; }); };
      // Rendered only where a failure is reported, which is also where the records take them: a reply
      // that succeeds allocates nothing for its ids.
      auto ids = [&] {
        auto text = attempt->ids();
        records([&](Failure& failure) { failure.ids = text; });
        return text;
      };
      auto fail = [&](Kind kind, std::string_view detail) { return failure(kind, request, std::string(detail) + ids()); };
      if (code != CURLE_OK) record("Curl" + std::to_string(code));
      if (attempt->callbackError) std::rethrow_exception(attempt->callbackError);
      if (attempt->invalid) throw fail(Kind::DAMAGED, attempt->invalid);

      // Error bodies must be complete before their status or S3 code is trusted.
      if (retryNetwork(code)) {
        // A Begin that may have applied is repeated. Only the returned ID gets parts, so an attempt
        // without a reply can leave one empty upload for the bucket's lifecycle rule.
        if (op == Operation::BEGIN && !beforeSend(code)) ambiguousBegins.fetch_add(1, std::memory_order_relaxed);
        retry(request, now, curl_easy_strerror(code) + ids());
        return;
      }

      if (code == CURLE_PEER_FAILED_VERIFICATION || code == CURLE_SSL_CACERT_BADFILE) {
        throw failure(Kind::CONFIGURATION, request, tlsTrust(attempt->easy.get(), options.caFile, code));
      }
      if (code != CURLE_OK) throw fail(Kind::DAMAGED, curl_easy_strerror(code));

      bool embeddedError = op == Operation::COMPLETE && status == 200 && s3::isError(attempt->reply.bytes);
      auto errorDocument = embeddedError ? std::string_view(attempt->reply.bytes) : std::string_view(attempt->errorBody);
      // Read leniently for the report: the start of a document that was cut short or is damaged further in
      // still names the code that the failure text shows.
      auto s3Code = s3::errorCode(errorDocument);
      if (!diagnosticToken(s3Code, ".")) s3Code = {};  // AWS KMS codes are dotted.
      // The one reading that a refusal is acted on by: a whole Error document, all of which was kept, naming
      // one Code. Where there is one, its code is the code, however the lenient reading fared.
      auto whole = embeddedError || !attempt->errorDropped ? s3::wholeError(errorDocument) : s3::ErrorFields{};
      auto wholeCode = whole.code;
      bool wholeError = diagnosticToken(wholeCode, ".");
      if (wholeError) s3Code = wholeCode;
      record(s3Code);
      // The first success under credentials newer than the rejected ones ends that run of rejections.
      if (rejectedGeneration && headers && status >= 200 && status < 300 && !embeddedError &&
          attempt->generation > rejectedGeneration) {
        credentials->proven(attempt->generation);
        rejectedGeneration = 0;
      }
      // A complete Error document in a 200 refuses the attempt as its HTTP status would have, so a
      // refusal that S3 can send in either envelope takes one path from here.
      if (embeddedError && (s3Code == "PreconditionFailed" || s3Code == "ConditionalRequestConflict")) {
        if (!wholeError) throw fail(Kind::DAMAGED, "invalid S3 XML response");
        status = s3Code == "PreconditionFailed" ? 412 : 409;
        if (!hadAmbiguity) request.firstAmbiguous.reset();
        request.lastFailure->kind = status == 412 ? Kind::VERSION_CHANGED : Kind::DAMAGED;
        request.lastFailure->status = (uint16_t)status;
      }
      bool redirect = headers && redirectStatus(status);
      auto statusDetail = [&] {
        auto result = std::to_string(status);
        if (!s3Code.empty()) result += ' ' + std::string(s3Code);
        result += ids();
        auto reported = attempt->bucketRegion.view();
        if (status == 400 && reported.empty() && wholeCode == "AuthorizationHeaderMalformed" && validRegionHint(whole.region)) {
          reported = whole.region;
        }
        if (redirect || (status == 400 && (!reported.empty() || s3Code == "IncorrectEndpoint" ||
                                          s3Code == "IllegalLocationConstraintException"))) {
          result += redirect ? ": redirect not followed. " : ". ";
          result += "Check regional endpoint and signing region (configured " + options.region;
          if (!reported.empty()) result += ", reported " + std::string(reported);
          result += ')';
        }
        return result;
      };
      if (redirect) throw failure(Kind::CONFIGURATION, request, statusDetail());
      // S3 rejected the token that signed this attempt, which says nothing against the request, and a source
      // that renews credentials can give others. Only a whole Error document is acted on. A HEAD has no body
      // and so no code, and a signature or clock error names another one.
      bool expiredToken = s3Code == "ExpiredToken" || s3Code == "TokenRefreshRequired";
      if (headers && renews && wholeError && (expiredToken || s3Code == "InvalidToken") &&
          (status == 400 || status == 403 || embeddedError)) {
        // The document refuses this attempt, so the provisional mark of its 200 goes. An earlier attempt that
        // may have applied keeps its mark.
        if (embeddedError && !hadAmbiguity) request.firstAmbiguous.reset();
        auto signer = attempt->generation;
        bool replaced = expiredToken;
        if (expiredToken) {
          // Withdraws that generation. The next attempt takes newer credentials if there are any, and waits
          // otherwise for the one fetch round that serves every request the same generation failed.
          rejectedGeneration = std::max(rejectedGeneration, signer);
          credentials->rejected(signer);
        } else {
          // A token that S3 does not know is not a reason to ask the source. Other credentials than the ones
          // that signed may still be accepted.
          auto current = readCredentials(*credentials);
          replaced = current && current->generation > signer;
        }
        if (replaced && request.authReplayed) {
          throw failure(Kind::CONFIGURATION, request, statusDetail() + ": rejected again with renewed credentials");
        }
        if (replaced) {
          if (!canRetry(request, now)) throw failure(Kind::RETRY_EXHAUSTED, request, statusDetail() + ": retry budget exhausted");
          request.authReplayed = true;
          authReplays.fetch_add(1, std::memory_order_relaxed);
          // From here the request is one that has not been answered. If it ends before it is sent again, by
          // its caller, its deadline or a shutdown, that reason is what its last record says, not this reply.
          // An earlier attempt that may have applied keeps its mark.
          if (request.lastFailure) *request.lastFailure = Failure{Kind::DAMAGED};
          attempt.reset();
          enqueue(request);  // No delay: the wait, if any, is for credentials. The deadline stays where it was.
          return;
        }
      }
      if (headers && op == Operation::CHECKSUM && status == 501) {
        attempt.reset();
        finish(request, {}, Reply());  // No checksum from this store. Only a missing key ends without a reply.
        return;
      }
      if (headers && s3Code == "NoSuchBucket") throw failure(Kind::CONFIGURATION, request, statusDetail());
      // The server does not have the operation, so another attempt cannot help.
      if (headers && status == 501) throw failure(Kind::CONFIGURATION, request, statusDetail());
      // A conditional PUT or Complete has its own 409 rules below. Elsewhere this 409 reports that a
      // conflicting conditional write was in progress, and the same request can be sent again.
      bool aborted = status == 409 && s3Code == "OperationAborted" && !request.conditional();
      // A HEAD reply has no body to carry SlowDown or ServiceUnavailable, so its 503 is read as either. A 503
      // that names a wait is one too. A bare 503 elsewhere stays an outage that spends the attempt budget.
      bool throttled = s3Code == "SlowDown" || status == 429 || (embeddedError && s3Code == "ServiceUnavailable") ||
          (status == 503 && (s3Code == "ServiceUnavailable" || request.head() || attempt->retryAfter > Millis(0)));
      if (headers && (throttled || aborted || s3Code == "RequestTimeout" || (embeddedError && s3Code == "InternalError") ||
          status == 408 || (status >= 500 && status <= 599))) {
        if (status != 429 && !aborted) request.markAmbiguous(Kind::RETRY_EXHAUSTED, (uint16_t)status);
        record(s3Code);  // A 400 RequestTimeout is first marked here. Its ids follow with the detail below.
        if (op == Operation::BEGIN && status != 429 && s3Code != "SlowDown" && !aborted) {
          ambiguousBegins.fetch_add(1, std::memory_order_relaxed);
        }
        if (throttled) retryThrottled(request, now, attempt->retryAfter, statusDetail());
        else retry(request, now, statusDetail());
        return;
      }

      bool missing = headers && status == 404 && !request.key().empty() &&
          (s3Code.empty() || s3Code == "NoSuchKey" || s3Code == "NoSuchVersion" || s3Code == "NotFound");
      if (request.writing()) {
        if (headers && request.conditional() && status == 409) {
          if (op == Operation::PUT) retry(request, now, statusDetail());
          else throw fail(Kind::RETRY_EXHAUSTED, "multipart conflict requires a fresh upload");
          return;
        }
        if (headers && request.conditional() &&
            (status == 412 || (missing && op == Operation::PUT && request.control.condition->version))) {
          if (request.firstAmbiguous) throw failure(Kind::VERSION_CHANGED, request, statusDetail());
          Reply reply;
          reply.outcome = Outcome::REFUSED;
          attempt.reset();
          finish(request, {}, std::move(reply));
          return;
        }
        if (embeddedError) {
          // A well-formed S3 error in a 200 is a refusal of this attempt.
          // Preserve ambiguity from earlier unanswered attempts.
          if (wholeCode.empty()) throw fail(Kind::DAMAGED, "invalid S3 XML response");
          if (!hadAmbiguity && wholeError) request.firstAmbiguous.reset();
          throw failure(Kind::CONFIGURATION, request, statusDetail());
        }
        if (headers && ((op == Operation::ABORT && status == 404 && s3Code == "NoSuchUpload") ||
                        (op == Operation::REMOVE && missing))) {
          attempt.reset();
          finish(request, {}, Reply());
          return;
        }
        if (!headers || (status != 200 && !(status == 204 && (op == Operation::REMOVE || op == Operation::ABORT)))) {
          throw failure(status >= 400 && status < 500 ? Kind::CONFIGURATION : Kind::DAMAGED, request, statusDetail());
        }
        auto& reply = attempt->reply;
        if (op == Operation::PUT && !reply.bytes.empty()) {
          throw fail(Kind::DAMAGED, "unexpected PUT response body");
        }
        if (op == Operation::BEGIN) {
          reply.version = s3::scalar(reply.bytes, "InitiateMultipartUploadResult", "UploadId");
        } else if (op == Operation::COMPLETE) {
          reply.version = s3::scalar(reply.bytes, "CompleteMultipartUploadResult", "ETag");
        }
        if ((op == Operation::PUT || op == Operation::PART || op == Operation::COMPLETE) &&
            !validValidator(reply.version)) throw fail(Kind::DAMAGED, "missing or invalid write ETag");
        Reply result = std::move(reply);
        attempt.reset();
        finish(request, {}, std::move(result));
        return;
      }

      std::optional<Reply> reply;
      if (missing) {
        if (request.ranged()) throw failure(Kind::MISSING, request, statusDetail());
      } else {
        if (headers && status == 412 && request.ranged() && !request.range.version.empty()) {
          throw failure(Kind::VERSION_CHANGED, request, statusDetail());
        }
        if (headers && status == 416) throw failure(Kind::DAMAGED, request, statusDetail());
        if (headers && status >= 300 && status < 500) {
          throw failure(Kind::CONFIGURATION, request, statusDetail());
        }
        // Validate the interval and total first. A short body with valid headers is retryable.
        bool shortBody = request.ranged() ? headers && status == 206 && attempt->bytes < request.range.op.length
            : headers && attempt->acceptsBody() && !request.head() && attempt->length &&
              attempt->bytes < *attempt->length;
        if (headers && request.ranged() && status != 206) {
          throw fail(Kind::DAMAGED, "expected HTTP 206, received " + std::to_string(status));
        }
        if (shortBody) {
          retry(request, Clock::now(), "short body" + ids());
          return;
        }
        if (!headers || !attempt->acceptsBody() ||
            (!request.ranged() && status != 200)) {
          throw fail(Kind::DAMAGED, "unexpected response, HTTP " + std::to_string(status));
        }
        if (op != Operation::LIST && !request.ranged() && attempt->reply.version.empty()) {
          throw fail(Kind::DAMAGED, "missing ETag");
        }
        if (request.head() && !attempt->length) {
          throw fail(Kind::DAMAGED, "missing object size");
        }
        attempt->reply.size = attempt->length.value_or(attempt->bytes);
        if (!attempt->checksumType.empty() && attempt->checksumType != "FULL_OBJECT") attempt->reply.checksum.reset();
        if (!request.ranged()) reply = std::move(attempt->reply);
      }
      if (Clock::now() >= request.deadline) throw failure(Kind::RETRY_EXHAUSTED, request, "request deadline expired");
      attempt.reset(); // No transfer-owned storage survives into the callback queue.
      finish(request, {}, std::move(reply));
    } catch (...) {
      finish(request, std::current_exception());
    }
  }

  void deliver() noexcept {
    for (;;) {
      std::unique_ptr<Request> request;
      {
        std::unique_lock lock(mutex);
        completionReady.wait(lock, [&] { return ioStopped || !completed.empty(); });
        if (completed.empty()) return;
        request.reset(&completed.front());
        completed.pop_front();
      }
      auto callback = std::move(request->completion);
      auto error = std::move(request->error);
      request.reset();
      Completion::finish(std::move(callback), std::move(error));
    }
  }

  bool admitIncoming() {
    Queue accepted;
    std::vector<std::pair<const char*, ReadClass>> promoted;
    {
      std::lock_guard lock(mutex);
      if (stopping) return false;
      accepted.splice(accepted.end(), incoming);
      promoted.swap(promotions);
    }
    for (auto& request : accepted) {
      request.wake = request.deadline;
      timers.insert(request);
    }
    while (!accepted.empty()) {
      auto& request = accepted.front();
      accepted.pop_front();
      enqueue(request);
      if (request.control.stop.stop_requested()) cancelPending.store(true, std::memory_order_relaxed);
    }
    for (auto [dest, cls] : promoted) {
      ReadQueueLink* queued = reads.find(ReadClass::ADVICE, [dest](const ReadQueueLink& link) noexcept {
        return static_cast<const ReadLink&>(link).request->range.op.dest == dest;
      });
      if (queued) reads.reclass(queued, cls, queued->laneContext);
    }
    return true;
  }

  void enqueue(Request& request) noexcept {
    if (!request.ranged()) {
      ready[request.admission()].push_back(request);
      return;
    }
    request.read.request = &request;
    request.read.cls = readClass(request.range.op);
    request.read.laneContext = request.range.op.context;
    reads.push(&request.read);
  }

  // The next ranged read in order of service. A read whose context has expired has no reader waiting:
  // it fails without a request, as the ReadContext contract asks of a source, and the next one is taken.
  Request* takeRead() noexcept {
    while (ReadQueueLink* link = reads.popExpired(false)) {
      Request& request = *static_cast<ReadLink*>(link)->request;
      std::exception_ptr error;
      try {
        request.range.op.context->check();
        throw failure(Kind::CANCELLED, request, "read abandoned");
      } catch (...) { error = std::current_exception(); }
      finish(request, error);
    }
    ReadQueueLink* next = reads.pop();
    return next ? static_cast<ReadLink*>(next)->request : nullptr;
  }

  void expireOrPromote(Time now) noexcept {
    while (!timers.empty() && timers.begin()->wake <= now) {
      auto& request = *timers.begin();
      if (request.deadline <= now) {
        try {
          throw failure(Kind::RETRY_EXHAUSTED, request, request.credentialRound ? credentialDeadline : "request deadline expired");
        } catch (...) { finish(request, std::current_exception()); }
      } else {
        timers.erase(timers.begin());
        request.wake = request.deadline;
        timers.insert(request);
        enqueue(request);
      }
    }
  }

  void cancelRequests() noexcept {
    if (!cancelPending.exchange(false, std::memory_order_relaxed)) return;
    for (auto it = timers.begin(); it != timers.end();) {
      auto& request = *it++;
      if (!request.control.stop.stop_requested()) continue;
      try { throw failure(Kind::CANCELLED, request, "request cancelled"); }
      catch (...) { finish(request, std::current_exception()); }
    }
  }

  bool canStart(Condition::Admission lane) const {
    if (ready[lane].empty() && (lane != Condition::CONTROL || reads.empty())) return false;
    if (lane == Condition::CONTROL) return active[lane] < options.activeTransfers;
    if (lane == Condition::CLEANUP) return active[lane] == 0;
    if (lane == Condition::SMALL_UPLOAD && !active[lane]) return true; // One slot is reserved.
    auto shared = active[Condition::BULK] + active[Condition::SMALL_UPLOAD];
    return shared < options.uploadTransfers + (active[Condition::SMALL_UPLOAD] != 0);
  }

  void eventLoop() {
    while (admitIncoming()) {
      auto now = Clock::now();
      cancelRequests();
      expireOrPromote(now);  // Before the waiters: a request that timed out is not ended by a late fetch result.
      resumeWaiters();
      for (auto lane : {Condition::CONTROL, Condition::SMALL_UPLOAD, Condition::BULK, Condition::CLEANUP}) while (canStart(lane)) {
        Request* request = nullptr;
        if (!ready[lane].empty()) {
          request = &ready[lane].front();
          ready[lane].pop_front();
        } else if (!(request = takeRead())) {
          continue;  // Every queued read had expired.
        }
        startAttempt(*request, now);
      }
      int running = 0;
      if (curl_multi_perform(multi.get(), &running) != CURLM_OK) throw std::runtime_error("S3 curl multi transfer failed");
      int left = 0;
      while (auto* message = curl_multi_info_read(multi.get(), &left)) {
        if (message->msg != CURLMSG_DONE) continue;
        char* value = nullptr;
        curl_easy_getinfo(message->easy_handle, CURLINFO_PRIVATE, &value);
        transferDone(*(Request*)value, message->data.result);
      }
      if (canStart(Condition::CONTROL) || canStart(Condition::SMALL_UPLOAD) || canStart(Condition::BULK) ||
          canStart(Condition::CLEANUP)) continue;
      auto wait = Millis(1000);
      if (!timers.empty()) wait = std::clamp(std::chrono::ceil<Millis>(timers.begin()->wake - Clock::now()), Millis(0), wait);
      if (curl_multi_poll(multi.get(), nullptr, 0, (int)wait.count(), nullptr) != CURLM_OK) {
        throw std::runtime_error("S3 curl multi poll failed");
      }
    }
  }

  void markIoStopped() noexcept {
    std::lock_guard lock(mutex);
    stopping = true;
    ioStopped = true;
    completionReady.notify_all();
  }

  void run() noexcept {
    std::exception_ptr error;
    try {
      eventLoop();
      throw ObjectStoreError(Kind::CANCELLED, "S3 store is stopping");
    } catch (...) { error = std::current_exception(); }

    Queue rest;
    {
      std::lock_guard lock(mutex);
      stopping = true;
      rest.splice(rest.end(), incoming);
    }
    while (!rest.empty()) {
      auto& request = rest.front();
      rest.pop_front();
      finish(request, error);
    }
    while (!timers.empty()) finish(*timers.begin(), error);
    markIoStopped();
  }
};

void validateS3Options(const S3Options& options) {
  checkOptions(options);
  validateS3Credentials(options.credentials);
}

S3ObjectStore::S3ObjectStore(S3Options options, std::stop_token stop) {
  auto checked = checkOptions(options);
  auto credentials = openS3Credentials(options.credentials, stop);
  state = State::open(std::move(options), std::move(checked), std::move(credentials));
}

S3ObjectStore::S3ObjectStore(S3Options options, std::shared_ptr<S3CredentialProvider> credentials) {
  // The provider in hand decides what the endpoint has to be, not only the source that the options name.
  auto checked = checkOptions(options, credentials && credentials->renews());
  state = State::open(std::move(options), std::move(checked), std::move(credentials));
}

S3ObjectStore::~S3ObjectStore() { shutdown(); }

void S3ObjectStore::shutdown() noexcept { state->stop(); }

std::string S3ObjectStore::nameSpace() const { return state->baseUrl; }

S3ObjectStore::Stats S3ObjectStore::stats() const {
  auto refresh = state->credentials->refresh();
  return {state->requests.load(std::memory_order_relaxed), state->attempts.load(std::memory_order_relaxed),
          state->retries.load(std::memory_order_relaxed), state->backoffs.load(std::memory_order_relaxed),
          state->ambiguousBegins.load(std::memory_order_relaxed), state->throttles.load(std::memory_order_relaxed),
          refresh.rounds, refresh.failures, refresh.unchanged,
          state->credentialWaiters.load(std::memory_order_relaxed),
          refresh.remaining ? std::optional<uint64_t>((uint64_t)refresh.remaining->count()) : std::nullopt,
          refresh.rejections, state->authReplays.load(std::memory_order_relaxed),
          state->requestErrors.load(std::memory_order_relaxed), state->unknownWrites.load(std::memory_order_relaxed)};
}

// A MiB takes about as long to transfer as a request waits for its first byte, so larger reads split into parallel ones.
// One file may fill every read slot: a cold column then takes as few waves as the transport allows. Waiting
// reads are admitted by class and by turns between readers, after control requests, so another reader's
// metadata read or an open's HEAD waits for the next free slot, not for the column's queued waves.
ReadSource::Shape S3ObjectStore::rangeShape() const {
  return {1 << 20, 8 << 20, state->options.activeTransfers, sizeof(State::Request)};
}

void S3ObjectStore::promoteRange(const ReadOp& op) noexcept {
  if (op.advisory || !op.dest) return;
  try {
    std::lock_guard lock(state->mutex);
    if (state->stopping) return;
    state->promotions.emplace_back(op.dest, readClass(op));
    curl_multi_wakeup(state->multi.get());
  } catch (...) {}  // A hint: a lost one leaves the read in its place.
}

void S3ObjectStore::getRange(Range range, std::unique_ptr<Completion> done) noexcept {
  std::unique_ptr<State::Request> request;
  try {
    checkReadOp(range.op, range.totalSize);
    if (!range.op.length || range.version.find_first_of("\r\n\0", 0, 3) != std::string_view::npos) {
      throw std::invalid_argument("invalid S3 range or validator");
    }
    request = std::make_unique<State::Request>();
    request->range = range;
    request->completion = std::move(done);
    if (state->submit(request)) return;
    throw ObjectStoreError(Kind::CANCELLED, "S3 store is stopping");
  } catch (...) {
    if (request) done = std::move(request->completion);
    request.reset();
    Completion::finish(std::move(done), std::current_exception());
  }
}

std::optional<S3ObjectStore::Reply> S3ObjectStore::control(Control command) {
  if (command.stop.stop_requested()) throw ObjectStoreError(Kind::CANCELLED, "S3 request cancelled");
  State::Waiter waiter;
  auto request = std::make_unique<State::Request>();
  request->control = command;
  request->waiter = &waiter;
  if (command.op >= Operation::PUT && command.op <= Operation::COMPLETE) {
    request->hash = payloadHash(command.data);
  }
  if (command.stop.stop_requested()) throw ObjectStoreError(Kind::CANCELLED, "S3 request cancelled");
  std::stop_callback wake(command.stop, [&] {
    state->cancelPending.store(true, std::memory_order_relaxed);
    curl_multi_wakeup(state->multi.get());
  });
  if (!state->submit(request)) throw ObjectStoreError(Kind::CANCELLED, "S3 store is stopping");
  std::unique_lock lock(waiter.mutex);
  waiter.ready.wait(lock, [&] { return waiter.done; });
  if (waiter.error) std::rethrow_exception(waiter.error);
  return std::move(waiter.reply);
}

std::optional<ObjectStore::Whole> S3ObjectStore::getWhole(std::string_view key, uint64_t maxBytes, std::stop_token stop) {
  auto reply = control({.op = Operation::GET, .key = key, .limit = maxBytes, .stop = stop});
  if (!reply) return {};
  return Whole{std::move(reply->bytes), std::move(reply->version)};
}

std::optional<ObjectStore::Probe> S3ObjectStore::probe(std::string_view key, std::stop_token stop) {
  auto reply = control({.op = Operation::HEAD, .key = key, .stop = stop});
  if (!reply) return {};
  return Probe{reply->size, std::move(reply->version)};
}

ObjectStore::Mutation S3ObjectStore::put(std::string_view key, std::span<const std::byte> bytes,
                                         Condition condition, std::stop_token stop) {
  if (key.empty() || bytes.size() > maxPartBytes || (condition.version && !validValidator(*condition.version))) {
    throw std::invalid_argument("invalid S3 conditional PUT arguments");
  }
  if (stop.stop_requested()) throw ObjectStoreError(Kind::CANCELLED, "S3 request cancelled");
  auto crc = condition.crc64nvme ? *condition.crc64nvme : Crc64Nvme::digest(bytes);
  auto reply = control({Operation::PUT, key, 4096, {}, bytes, condition, Checksum{bytes.size(), crc}, stop});
  return {reply->outcome, std::move(reply->version), std::move(reply->firstAmbiguous), std::move(reply->lastFailure)};
}

ObjectStore::Upload S3ObjectStore::beginUpload(std::string_view key, std::stop_token stop, Condition::Admission lane) {
  if (key.empty()) throw std::invalid_argument("multipart upload needs an object key");
  auto reply = control({.op = Operation::BEGIN, .key = key, .limit = 64 << 10, .query = "?uploads=", .stop = stop, .lane = lane});
  return {std::string(key), std::move(reply->version), lane};
}

ObjectStore::Part S3ObjectStore::putPart(const Upload& upload, uint32_t number, std::span<const std::byte> bytes,
                                        std::stop_token stop) {
  if (upload.key.empty() || upload.id.empty() || !number || number > maxParts || bytes.empty() || bytes.size() > maxPartBytes) {
    throw std::invalid_argument("invalid S3 multipart part");
  }
  if (stop.stop_requested()) throw ObjectStoreError(Kind::CANCELLED, "S3 request cancelled");
  auto crc = Crc64Nvme::digest(bytes);
  auto query = "?partNumber=" + std::to_string(number) + "&uploadId=" + s3::encode(upload.id);
  auto reply = control({.op = Operation::PART, .key = upload.key, .limit = 4096, .query = query,
                        .data = bytes, .checksum = Checksum{bytes.size(), crc}, .stop = stop, .lane = upload.admission});
  return {number, std::move(reply->version), crc};
}

ObjectStore::Mutation S3ObjectStore::completeUpload(const Upload& upload, std::span<const Part> parts,
                                                   Checksum checksum, std::stop_token stop) {
  if (upload.key.empty() || upload.id.empty() || parts.empty() || parts.size() > maxParts ||
      !checksum.size || checksum.size > maxObjectBytes) throw std::invalid_argument("invalid S3 multipart completion");
  std::string xml = "<CompleteMultipartUpload>";
  uint32_t number = 0;
  for (const auto& part : parts) {
    if (part.number != ++number || !validValidator(part.tag)) throw std::invalid_argument("invalid S3 multipart parts list");
    xml += "<Part><PartNumber>" + std::to_string(number) + "</PartNumber><ETag>" + s3::xmlText(part.tag)
        + "</ETag><ChecksumCRC64NVME>" + encodeChecksum(part.checksum) + "</ChecksumCRC64NVME></Part>";
  }
  xml += "</CompleteMultipartUpload>";
  auto query = "?uploadId=" + s3::encode(upload.id);
  auto condition = Condition::createOnly();
  condition.admission = upload.admission;
  auto reply = control({Operation::COMPLETE, upload.key, 64 << 10, query, std::as_bytes(std::span(xml)),
                        condition, checksum, stop});
  return {reply->outcome, std::move(reply->version), std::move(reply->firstAmbiguous), std::move(reply->lastFailure)};
}

void S3ObjectStore::abortUpload(const Upload& upload, std::stop_token stop) {
  if (upload.key.empty() || upload.id.empty()) throw std::invalid_argument("invalid S3 multipart upload");
  auto query = "?uploadId=" + s3::encode(upload.id);
  control({.op = Operation::ABORT, .key = upload.key, .limit = 4096, .query = query, .stop = stop,
           .lane = upload.admission});
}

std::expected<ObjectStore::Checksum, ObjectStore::ChecksumMiss> S3ObjectStore::checksum(std::string_view key,
                                                                                      std::stop_token stop) {
  auto reply = control({.op = Operation::CHECKSUM, .key = key, .stop = stop});
  if (!reply) return std::unexpected(ChecksumMiss::ABSENT);
  if (!reply->checksum) return std::unexpected(ChecksumMiss::UNAVAILABLE);
  return Checksum{reply->size, *reply->checksum};
}

void S3ObjectStore::remove(std::string_view key, std::stop_token stop) {
  if (key.empty()) throw std::invalid_argument("S3 delete needs an object key");
  control({.op = Operation::REMOVE, .key = key, .limit = 4096, .stop = stop});
}

ObjectStore::Page S3ObjectStore::listPage(std::string_view prefix, char delimiter, std::optional<std::string_view> token,
                                        uint32_t maxKeys, std::stop_token stop, Condition::Admission lane) {
  auto query = "?encoding-type=url&list-type=2&max-keys=" + std::to_string(maxKeys) + "&prefix=" + s3::encode(prefix);
  if (delimiter) query += "&delimiter=" + s3::encode(std::string_view(&delimiter, 1));
  if (token) query += "&continuation-token=" + s3::encode(*token);
  auto reply = control({.op = Operation::LIST, .key = "", .limit = 16 << 20, .query = query, .stop = stop, .lane = lane});
  if (!reply) throw ObjectStoreError(Kind::MISSING, "S3 bucket " + state->options.bucket + " missing during listing");
  auto page = s3::parseList(reply->bytes);
  for (const auto& entry : page.objects) {
    if (!entry.key.starts_with(prefix) || (delimiter && entry.key.find(delimiter, prefix.size()) != entry.key.npos)) {
      throw ObjectStoreError(Kind::DAMAGED, "S3 listing returned a key outside the requested delimiter or prefix");
    }
  }
  for (const auto& key : page.prefixes) {
    if (!delimiter || !key.starts_with(prefix) || key.size() <= prefix.size() ||
        key.find(delimiter, prefix.size()) != key.size() - 1) {
      throw ObjectStoreError(Kind::DAMAGED, "S3 listing returned an invalid common prefix");
    }
  }
  return page;
}

ObjectStore::Page S3ObjectStore::list(std::string_view prefix, char delimiter, std::optional<std::string_view> token, std::stop_token stop, Condition::Admission lane) {
  return listPage(prefix, delimiter, token, 1000, stop, lane);
}

} // namespace luxir
