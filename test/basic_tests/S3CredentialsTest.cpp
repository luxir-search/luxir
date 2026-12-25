// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/server/BucketSyncer.h"
#include "luxir/server/Prometheus.h"
#include "luxir/server/Stats.h"
#include "luxir/store/FileIOException.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/store/object/Crc64Nvme.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/store/object/ObjectUpload.h"
#include "luxir/store/object/S3Curl.h"
#include "luxir/store/object/S3List.h"
#include "luxir/store/object/S3ObjectStore.h"
#include "luxir/util/DateTime.h"
#include "luxir/util/log.h"
#include "luxir/util/luxir_util.h"
#include "spdlog/sinks/callback_sink.h"
#include "test/BucketTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/CredentialEndpoint.h"
#include "test/S3FaultProxy.h"
#include "test/TestProcess.h"
#include "test/TlsTestCerts.h"

#include <barrier>
#include <cstdlib>
#include <expected>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <thread>

namespace luxir::test {
namespace {
using Kind = ObjectStoreError::Kind;
using Endpoint = CredentialEndpoint;
using bucket_test::poll;
using namespace std::chrono_literals;

// Values a failure text or a log line must never repeat: keys, tokens, a role name, an account and the
// endpoint's path.
constexpr std::string_view secrets[] = {"AKIDGEN", "synthetic-secret", "synthetic-token", "synthetic-bearer",
                                        "synthetic-role", "123456789012", "/synthetic-path", "team+read", "team%2Bread"};

void expectRedacted(std::string_view text, const Endpoint& endpoint) {
  for (auto secret : secrets) EXPECT_FALSE(text.contains(secret));
  auto origin = endpoint.origin();
  EXPECT_FALSE(text.contains(std::string_view(origin).substr(origin.find("://") + 3)));
}

// Collects the default logger's lines. Declared before whatever logs from a worker, so it outlives the worker.
class CapturedLog {
  std::shared_ptr<spdlog::logger> previous = spdlog::default_logger();
  mutable std::mutex mutex;
  std::condition_variable released;
  std::string lines;
  std::string held;     // A line with this in it parks the thread that logs it.
  bool parked = false;
public:
  CapturedLog() {
    auto sink = std::make_shared<spdlog::sinks::callback_sink_mt>([this](const spdlog::details::log_msg& line) {
      std::unique_lock lock(mutex);
      std::string_view text(line.payload.data(), line.payload.size());
      lines.append(text) += '\n';
      if (held.empty() || !text.contains(held)) return;
      parked = true;
      released.wait(lock, [&] { return held.empty(); });
      parked = false;
    });
    spdlog::set_default_logger(std::make_shared<spdlog::logger>("captured", std::move(sink)));
  }
  ~CapturedLog() { spdlog::set_default_logger(previous); }
  // The thread that next logs a line with `part` in it stops there, the line taken, until release(). Nothing
  // else can log meanwhile.
  void holdAt(std::string part) {
    std::lock_guard lock(mutex);
    held = std::move(part);
  }
  bool holding() const {
    std::lock_guard lock(mutex);
    return parked;
  }
  void release() {
    std::lock_guard lock(mutex);
    held.clear();
    released.notify_all();
  }
  std::string text() const {
    std::lock_guard lock(mutex);
    return lines;
  }
  size_t count(std::string_view part) const {
    auto all = text();
    size_t found = 0;
    for (auto at = all.find(part); at != all.npos; at = all.find(part, at + 1)) ++found;
    return found;
  }
};

// Both clocks of a refresh, moved by the test. The worker looks at them every few milliseconds.
struct TestClock {
  std::shared_ptr<std::atomic<int64_t>> steadyMs = std::make_shared<std::atomic<int64_t>>(0);
  std::shared_ptr<std::atomic<int64_t>> utcMs = std::make_shared<std::atomic<int64_t>>(0);
  std::chrono::milliseconds recheck = 2ms; // Most tests shorten the worker's real-time wait.

  S3RefreshTuning tuning() const {
    return {[ms = utcMs] { return std::chrono::system_clock::now() + std::chrono::milliseconds(ms->load()); },
            [ms = steadyMs] { return std::chrono::steady_clock::now() + std::chrono::milliseconds(ms->load()); }, recheck};
  }
  std::chrono::system_clock::time_point utc() const { return tuning().utc(); }
  void advanceUtc(std::chrono::milliseconds by) { *utcMs += by.count(); }
  void advance(std::chrono::milliseconds by) {
    *steadyMs += by.count();
    advanceUtc(by);
  }
};

class Finish final : public ObjectStore::Completion {
  std::promise<std::exception_ptr> done;
  void complete(std::exception_ptr error) noexcept override {
    auto result = std::move(done);
    delete this;
    result.set_value(std::move(error));
  }
public:
  explicit Finish(std::promise<std::exception_ptr> done) : done(std::move(done)) {}
};

// One fetch round of the container source.
std::expected<S3Credentials, ObjectStoreError> fetch(S3ContainerSettings settings, std::stop_token stop = {}) {
  try { return s3ContainerCredentials(std::move(settings))->fetch(stop, std::chrono::steady_clock::now() + 10s); }
  catch (const ObjectStoreError& e) { return std::unexpected(e); }
}

std::string session(int generation, std::chrono::system_clock::time_point expiry) {
  auto n = std::to_string(generation);
  return Endpoint::credentials("AKIDGEN" + n, "synthetic-secret-" + n, "synthetic-token-" + n, expiry);
}

// A reply that also says whose credentials it holds. An empty value leaves its field out.
std::string named(std::string body, std::string_view role, std::string_view account) {
  std::string fields;
  if (!role.empty()) fields += "\"RoleArn\":\"" + std::string(role) + "\",";
  if (!account.empty()) fields += "\"AccountId\":\"" + std::string(account) + "\",";
  return body.insert(1, fields);
}

// The label that the proxy traces a request under when credentials of `generation` signed it.
std::string signer(int generation) { return "generation " + std::to_string(generation); }

// The provider of a store with a gate on the call that the reactor makes for every attempt. While the gate is
// closed the reactor stands still there, and fetch rounds end behind its back.
class GatedCredentials final : public S3CredentialProvider {
public:
  // Where the reactor stops: before it samples, or holding the sample it has just taken as the second of an
  // attempt, after the round, which it hands on unchanged once the gate opens, or in the reply that S3
  // rejected credentials with, once the provider knows of it and before the request is queued again.
  enum Hold { NOWHERE, BEFORE_A_SAMPLE, WITH_THE_SECOND_SAMPLE, AFTER_A_REJECTION };
private:
  const std::shared_ptr<S3CredentialProvider> inner;
  mutable std::mutex mutex;
  mutable std::condition_variable opened;
  mutable size_t waiting = 0;
  mutable bool tookRound = false;  // The reactor asked for the round since its last sample.
  Hold hold = NOWHERE;
public:
  explicit GatedCredentials(std::shared_ptr<S3CredentialProvider> inner) : inner(std::move(inner)) {}
  Snapshot credentials() const override {
    std::unique_lock lock(mutex);
    bool second = std::exchange(tookRound, false) && hold == WITH_THE_SECOND_SAMPLE;
    auto early = second ? inner->credentials() : nullptr;
    if (second || hold == BEFORE_A_SAMPLE) {
      ++waiting;
      opened.wait(lock, [&] { return hold == NOWHERE; });
      --waiting;
    }
    return second ? early : inner->credentials();
  }
  bool renews() const override { return inner->renews(); }
  std::shared_ptr<const S3CredentialRound> round() const override {
    std::lock_guard lock(mutex);
    tookRound = true;
    return inner->round();
  }
  Refresh refresh() const override { return inner->refresh(); }
  void rejected(uint64_t generation) noexcept override {
    inner->rejected(generation);
    std::unique_lock lock(mutex);
    if (hold != AFTER_A_REJECTION) return;
    ++waiting;
    opened.wait(lock, [&] { return hold == NOWHERE; });
    --waiting;
  }
  void proven(uint64_t generation) noexcept override { inner->proven(generation); }
  void listen(std::function<void()> changed) override { inner->listen(std::move(changed)); }
  void stop() noexcept override { inner->stop(); }
  void close(Hold at) {
    std::lock_guard lock(mutex);
    hold = at;
    opened.notify_all();
  }
  void open() { close(NOWHERE); }
  bool holdsTheReactor() const {
    std::lock_guard lock(mutex);
    return waiting != 0;
  }
};

std::string settingsError(S3ContainerSettings settings) {
  try { s3ContainerCredentials(std::move(settings)); }
  catch (const ObjectStoreError& e) {
    EXPECT_EQ(Kind::CONFIGURATION, e.kind());
    return e.what();
  }
  return {};
}

TEST(S3CredentialsTest, PlainHttpReachesOnlyThisHostAndTheNodeAgent) {
  for (auto uri : {"http://127.0.0.1:8080/synthetic-path", "http://127.9.9.9/x", "http://[::1]:99/x",
                   "http://169.254.170.2/x", "http://169.254.170.23/x?a=b", "http://[fd00:ec2::23]/x",
                   "http://localhost:1234/x", "http://LOCALHOST/x", "https://credentials.example/x",
                   "https://10.0.0.1:8443/x",
                   // An address counts by its value, however it is written.
                   "http://127.1/x", "http://0177.0.0.1/x", "http://2130706433/x", "http://0x7f.1/x",
                   "http://0251.0376.0252.2/x", "http://[0:0:0:0:0:0:0:1]/x", "http://[FD00:EC2:0:0:0:0:0:23]/x"}) {
    EXPECT_EQ("", settingsError({.fullUri = uri})) << uri;
  }
  for (std::string uri : {"http://credentials.example/synthetic-path", "http://localhost.example/x", "http://localhost./x",
                          "http://169.254.169.254/x", "http://10.0.0.1/x", "http://[::ffff:127.0.0.1]/x",
                          "http://[fd00:ec2::24]/x", "http://synthetic-role@127.0.0.1/x", "http://u:p@127.0.0.1/x",
                          "http://127.0.0.1/x#fragment", "http://127.0.0.1/a b", "http://127.0.0.1/a\\b",
                          "http://127.0.0.1/a\nb", "ftp://127.0.0.1/x", "127.0.0.1/x", "//127.0.0.1/x", "http:///x",
                          "HTTP://127.0.0.1/x",
                          "http://10.1/x", "http://012.0.0.1/x", "http://167772161/x", "http://0xa.1/x",
                          "http://0251.0376.0251.0376/x", "http://[::2]/x", "http://[fd00:ec2::1:23]/x",
                          "http://[::ffff:7f00:1]/x"}) {
    auto error = settingsError({.fullUri = uri});
    EXPECT_TRUE(error.contains("AWS_CONTAINER_CREDENTIALS_FULL_URI")) << uri << ": " << error;
    EXPECT_FALSE(error.contains(uri)) << error;
    for (auto secret : secrets) EXPECT_FALSE(error.contains(secret)) << error;
  }
  EXPECT_EQ("", settingsError({.relativeUri = "/v2/credentials/synthetic-path?x=1"}));
  for (auto path : {"credentials", "//other.example/credentials", "/a#b", "/a b"}) {
    EXPECT_TRUE(settingsError({.relativeUri = path}).contains("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")) << path;
  }
  EXPECT_TRUE(settingsError({}).contains("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI or"));
  EXPECT_TRUE(settingsError({.relativeUri = "/x", .token = "synthetic-bearer\r\nX: y"}).contains("control bytes"));
}

TEST(S3CredentialsTest, TheRelativeUriGoesFirstAndKeepsItsQuery) {
  Endpoint endpoint;
  auto expiry = std::chrono::sys_days(std::chrono::year(2099) / 1 / 2) + 2h + 4min + 5s + 250ms;
  // Fields this client does not know are passed over, whatever their shape.
  endpoint.always({200, R"({"RoleArn":"arn:aws:iam::123456789012:role/synthetic-role","AccessKeyId":"AKIDGEN1",)"
                        R"("Extra":{"nested":[1,2,{"x":null}]},"SecretAccessKey":"synthetic-secret-1",)"
                        R"("Token":"synthetic-token-1","AccountId":"123456789012",)"
                        R"("Expiration":"2099-01-02T03:04:05.250+01:00"})"});
  // The full URI is not read when there is a relative one: this one would be refused.
  auto both = fetch({.relativeUri = "/synthetic-path?id=7", .fullUri = "http://credentials.example/never",
                     .relativeOrigin = endpoint.origin()});
  ASSERT_TRUE(both) << both.error().what();
  EXPECT_EQ("AKIDGEN1", both->accessKey);
  EXPECT_EQ("synthetic-secret-1", both->secretKey);
  EXPECT_EQ("synthetic-token-1", both->sessionToken);
  EXPECT_EQ(expiry, both->expiry);
  EXPECT_EQ("arn:aws:iam::123456789012:role/synthetic-role", both->role);
  EXPECT_EQ("123456789012", both->account);
  ASSERT_TRUE(fetch({.fullUri = endpoint.origin() + "/full"}));
  auto requests = endpoint.requests();
  ASSERT_EQ(2u, requests.size());
  EXPECT_EQ("/synthetic-path?id=7", requests[0].target);
  EXPECT_FALSE(requests[0].authorization);
  EXPECT_EQ("/full", requests[1].target);
}

TEST(S3CredentialsTest, TheTokenFileGoesBeforeTheVariableAndIsOpenedForEveryRequest) {
  Endpoint endpoint;
  endpoint.always({200, session(1, std::chrono::system_clock::now() + 1h)});
  bucket_test::Temp temp;
  std::filesystem::create_directories(temp.path);
  auto write = [&](std::string name, std::string_view text) {
    std::ofstream(temp.path / name, std::ios::binary) << text;
    return (temp.path / name).string();
  };
  write("one", "synthetic-bearer one\n");
  write("two", "synthetic-bearer two\r\n");
  auto link = temp.path / "token";
  std::filesystem::create_symlink("one", link);
  S3ContainerSettings settings = {.fullUri = endpoint.origin() + "/synthetic-path", .tokenFile = link.string(),
                                  .token = "synthetic-bearer variable"};
  auto source = s3ContainerCredentials(settings);
  auto round = [&] { return source->fetch({}, std::chrono::steady_clock::now() + 10s); };
  round();
  // A projected volume replaces the token by renaming a new link over the old one.
  std::filesystem::create_symlink("two", temp.path / "next");
  std::filesystem::rename(temp.path / "next", link);
  round();
  ASSERT_TRUE(fetch({.fullUri = settings.fullUri, .token = settings.token}));
  auto requests = endpoint.requests();
  ASSERT_EQ(3u, requests.size());
  // Sent as written, less one line ending: no scheme is added.
  EXPECT_EQ("synthetic-bearer one", requests[0].authorization);
  EXPECT_EQ("synthetic-bearer two", requests[1].authorization);
  EXPECT_EQ("synthetic-bearer variable", requests[2].authorization);

  // A token file that cannot be used ends the fetch. The variable is not tried in its place, and nothing is sent.
  std::filesystem::create_directory(temp.path / "directory");
  for (auto [path, reason] : {std::pair{(temp.path / "missing").string(), "cannot be opened"},
                              std::pair{(temp.path / "directory").string(), "not a regular file"},
                              std::pair{write("empty", "\n"), "empty or has control bytes"},
                              std::pair{write("control", "synthetic-bearer\x01"), "empty or has control bytes"},
                              std::pair{write("lines", "synthetic-bearer\nsecond\n"), "empty or has control bytes"},
                              std::pair{write("large", std::string((64 << 10) + 1, 'a')), "larger than 64 KiB"}}) {
    settings.tokenFile = path;
    auto failed = fetch(settings);
    ASSERT_FALSE(failed) << path;
    EXPECT_EQ(Kind::CONFIGURATION, failed.error().kind());
    EXPECT_TRUE(std::string_view(failed.error().what()).contains(reason)) << failed.error().what();
    EXPECT_FALSE(std::string_view(failed.error().what()).contains(temp.path.string())) << failed.error().what();
    expectRedacted(failed.error().what(), endpoint);
  }
  EXPECT_EQ(3u, endpoint.requests().size());
}

TEST(S3CredentialsTest, AReplyThatIsNotCompleteCredentialsIsRefused) {
  Endpoint endpoint;
  S3ContainerSettings settings = {.fullUri = endpoint.origin() + "/synthetic-path", .token = "synthetic-bearer"};
  auto body = [](std::string_view expiration, std::string_view extra = "") {
    return R"({"AccessKeyId":"AKIDGEN1","SecretAccessKey":"synthetic-secret-1","Token":"synthetic-token-1",)" +
        std::string(extra) + R"("Expiration":)" + std::string(expiration) + "}";
  };
  auto failure = [&](Endpoint::Reply reply, Kind kind, size_t sent) {
    auto before = endpoint.requests().size();
    endpoint.always(reply);
    auto result = fetch(settings);
    if (result) return std::string("accepted");
    EXPECT_EQ(kind, result.error().kind()) << result.error().what();
    EXPECT_EQ(sent, endpoint.requests().size() - before) << result.error().what();
    expectRedacted(result.error().what(), endpoint);
    return std::string(result.error().what());
  };
  ASSERT_TRUE((endpoint.always({200, body(R"("2099-01-02T03:04:05Z")")}), fetch(settings)));
  // A metadata service marks a good reply. Any other code is an error, complete credentials beside it or not.
  ASSERT_TRUE((endpoint.always({200, body(R"("2099-01-02T03:04:05Z")", R"("Code":"Success",)")}), fetch(settings)));
  EXPECT_EQ("S3 container credentials: the reply carries an error code",
            failure({200, body(R"("2099-01-02T03:04:05Z")", R"("Code":"AccessDenied",)")}, Kind::RETRY_EXHAUSTED, 1));
  for (std::string malformed : {
           std::string("synthetic-token"), "[" + body(R"("2099-01-02T03:04:05Z")") + "]",
           body(R"("2099-01-02T03:04:05Z")") + "synthetic-token",
           body(R"("2099-01-02T03:04:05Z")", R"("AccessKeyId":"AKIDGEN2",)"),
           body(R"("2099-01-02T03:04:05Z")", R"("Unknown":synthetic-token,)"), body("4070908800"), body("null"),
           std::string(R"({"Code":"AccessDenied","Message":"synthetic-role is not allowed"})"),
           std::string(R"({"AccessKeyId":"AKIDGEN1","SecretAccessKey":"synthetic-secret-1","Expiration":"2099-01-02T03:04:05Z"})"),
           std::string(R"({"AccessKeyId":"AKIDGEN1","SecretAccessKey":"synthetic-secret-1","Token":"","Expiration":"2099-01-02T03:04:05Z"})"),
           std::string(R"({"AccessKeyId":"AKIDGEN1","SecretAccessKey":"synthetic-secret\u0001","Token":"synthetic-token-1","Expiration":"2099-01-02T03:04:05Z"})"),
           body(R"("4070908800")"), body(R"("2099-01-02")"), body(R"("2099-01-02T03:04Z")"),
           body(R"("2099-01-02T03:04:05")"), body(R"("2099-01-02 03:04:05Z")"), body(R"("2099-02-30T03:04:05Z")"),
           body(R"("2099-01-02T03:04:05+0100")"), body(R"("9999-12-31T23:59:59Z")"),
           body(R"("2099-01-02T03:04:05Z")", "\"Pad\":\"" + std::string(64 << 10, 'a') + "\",")}) {
    EXPECT_TRUE(failure({200, malformed}, Kind::RETRY_EXHAUSTED, 1).contains("the reply")) << malformed.substr(0, 200);
  }
  // A refusal is not asked again in the same round. An outage or a throttle is, once.
  for (unsigned status : {400u, 401u, 403u, 404u}) {
    EXPECT_EQ("S3 container credentials: HTTP " + std::to_string(status),
              failure({status, R"({"message":"synthetic-token"})"}, Kind::CONFIGURATION, 1));
  }
  for (unsigned status : {408u, 429u, 500u, 503u}) {
    EXPECT_EQ("S3 container credentials: HTTP " + std::to_string(status), failure({status}, Kind::RETRY_EXHAUSTED, 2));
  }
  // A redirect is not followed, here to a path that would answer.
  EXPECT_EQ("S3 container credentials: HTTP 302",
            failure({.status = 302, .location = endpoint.origin() + "/elsewhere"}, Kind::CONFIGURATION, 1));
  // One failed request leaves the round its second.
  endpoint.next({503});
  auto before = endpoint.requests().size();
  ASSERT_TRUE((endpoint.always({200, body(R"("2099-01-02T03:04:05Z")")}), fetch(settings)));
  EXPECT_EQ(2u, endpoint.requests().size() - before);
  for (const auto& request : endpoint.requests()) EXPECT_EQ("synthetic-bearer", request.authorization);
}

TEST(S3CredentialsTest, AnEndpointThatDoesNotAnswerEndsWithTheRoundOrWithAStop) {
  Endpoint endpoint;
  endpoint.always({.status = 200, .held = true});
  S3ContainerSettings settings = {.fullUri = endpoint.origin() + "/synthetic-path"};
  std::stop_source stop;
  auto started = std::chrono::steady_clock::now();
  auto opening = std::async(std::launch::async, [&] {
    try { s3RefreshingCredentials(s3ContainerCredentials(settings), {}, stop.get_token()); }
    catch (const ObjectStoreError& e) { return std::optional(e.kind()); }
    return std::optional<Kind>();
  });
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  stop.request_stop();
  EXPECT_EQ(Kind::CANCELLED, opening.get());
  EXPECT_LT(std::chrono::steady_clock::now() - started, 4s);

  // Nothing listens here: the round ends with a failure that another round may not have.
  auto refused = fetch({.fullUri = "http://127.0.0.1:1/synthetic-path"});
  ASSERT_FALSE(refused);
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, refused.error().kind());
  EXPECT_TRUE(std::string_view(refused.error().what()).starts_with("S3 container credentials: no reply: "));
  expectRedacted(refused.error().what(), endpoint);
}

S3Options readCredentialsOptions(std::map<std::string, std::string> s3) {
  s3["bucket"] = "example-bucket";
  StorageOptions settings(ComponentOptions{{"s3", std::move(s3)}});
  return readS3Options(settings.reader("s3", "test"));
}

TEST(S3CredentialsTest, TheOptionSelectsOneSource) {
  auto read = [](std::map<std::string, std::string> s3) { return readCredentialsOptions(std::move(s3)).credentials; };
  EXPECT_EQ(S3CredentialSource::ENV, read({}));
  EXPECT_EQ(S3CredentialSource::ENV, read({{"credentials", "env"}}));
  for (auto value : {"default", "Container", ""}) {
    try {
      read({{"credentials", value}});
      ADD_FAILURE() << "accepted " << value;
    } catch (const std::exception& e) {
      EXPECT_TRUE(std::string_view(e.what()).contains("'credentials' must be env, container, imds or web-identity")) << e.what();
    }
  }
  // A source that hands out session tokens sends them in the clear only to this machine. Behind a bucket label
  // a loopback address is one no longer, so only path-style addressing of it will do.
  for (auto [endpoint, pathStyle] : {std::pair{"http://10.0.0.1:9000", "true"}, std::pair{"http://127.0.0.1:9000", "false"},
                                     std::pair{"http://localhost:9000", "false"}, std::pair{"http://s3.localhost:9000", "true"}}) {
    for (auto source : {"container", "imds", "web-identity"}) {
      try {
        read({{"credentials", source}, {"endpoint", endpoint}, {"path-style", pathStyle}});
        ADD_FAILURE() << "accepted plain HTTP for renewable credentials at " << endpoint;
      } catch (const ObjectStoreError& e) {
        EXPECT_EQ(Kind::CONFIGURATION, e.kind());
        EXPECT_TRUE(std::string_view(e.what()).contains("need an HTTPS endpoint")) << e.what();
      }
    }
    EXPECT_EQ(S3CredentialSource::ENV, read({{"endpoint", endpoint}, {"path-style", pathStyle}}));
  }
  // The container source is checked against the environment where the option is read, before any request.
  if (bucket_test::env("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI").empty() &&
      bucket_test::env("AWS_CONTAINER_CREDENTIALS_FULL_URI").empty()) {
    for (auto endpoint : {"http://127.0.0.1:9000", "http://localhost:9000", "http://[::1]:9000", "https://s3.example"}) {
      try {
        read({{"credentials", "container"}, {"endpoint", endpoint}, {"path-style", "true"}});
        ADD_FAILURE() << "accepted a container source without its endpoint";
      } catch (const ObjectStoreError& e) {
        EXPECT_EQ(Kind::CONFIGURATION, e.kind());
        EXPECT_TRUE(std::string_view(e.what()).contains("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI or")) << e.what();
      }
    }
  }
}

constexpr std::string_view imdsRoles = "/latest/meta-data/iam/security-credentials/";
constexpr std::string_view imdsCredentialPath = "/latest/meta-data/iam/security-credentials/team%2Bread";

std::string imdsSession(int generation, std::chrono::system_clock::time_point expiry) {
  return session(generation, expiry).insert(1, "\"Code\":\"Success\",");
}

void imdsPass(Endpoint& endpoint, std::string credentials, std::string token = "synthetic-bearer") {
  endpoint.next({200, std::move(token)});
  endpoint.next({200, "team+read"});
  endpoint.next({200, std::move(credentials)});
}

std::expected<S3Credentials, ObjectStoreError> imdsFetch(const Endpoint& endpoint, std::stop_token stop = {}) {
  try { return s3ImdsCredentials({.endpoint = endpoint.origin()})->fetch(stop, std::chrono::steady_clock::now() + 10s); }
  catch (const ObjectStoreError& e) { return std::unexpected(e); }
}

void expectImdsHeaders(const std::vector<Endpoint::Request>& requests) {
  for (const auto& request : requests) {
    EXPECT_EQ(0u, request.bodyLength);
    EXPECT_FALSE(request.authorization);
    EXPECT_FALSE(request.forwardedFor);
    if (request.method == "PUT") {
      EXPECT_EQ("/latest/api/token", request.target);
      EXPECT_EQ("0", request.contentLength);
      EXPECT_EQ("60", request.tokenTtl);
      EXPECT_FALSE(request.metadataToken);
    } else {
      EXPECT_EQ("GET", request.method);
      EXPECT_FALSE(request.tokenTtl);
      EXPECT_TRUE(request.metadataToken && !request.metadataToken->empty());
    }
  }
}

TEST(S3CredentialsTest, ImdsOriginsAreLiteralAndSettingsHavePrecedence) {
  EXPECT_EQ("http://169.254.169.254", S3ImdsSettings().origin());
  EXPECT_EQ("http://169.254.169.254", (S3ImdsSettings{.disabled = "FaLsE", .mode = "iPv4"}.origin()));
  EXPECT_EQ("http://[fd00:ec2::254]", (S3ImdsSettings{.mode = "IPv6"}.origin()));
  for (std::string_view origin : {"http://169.254.169.254:80", "http://[fd00:ec2::254]:80", "http://127.0.0.1",
                                  "http://127.0.0.1:1", "http://[::1]:65535"}) {
    EXPECT_EQ(origin, (S3ImdsSettings{.endpoint = std::string(origin) + '/', .mode = "ignored"}.origin()));
  }
  auto refused = [](const S3ImdsSettings& settings) {
    try { settings.origin(); ADD_FAILURE() << "accepted an invalid IMDS setting"; }
    catch (const ObjectStoreError& e) { EXPECT_EQ(Kind::CONFIGURATION, e.kind()); }
  };
  refused({.disabled = "TrUe", .endpoint = "http://127.0.0.1"});
  refused({.disabled = "yes"});
  refused({.mode = "IPv5"});
  refused({.mode = "IPv\x14"});
  refused({.mode = "IPv\x16"});
  for (auto origin : {"https://127.0.0.1", "http://localhost", "http://127.1", "http://127.0.0.2",
                      "http://[0:0:0:0:0:0:0:1]", "http://[fd00:EC2::254]", "http://169.254.169.254:81",
                      "http://127.0.0.1:0", "http://[::1]:65536", "http://[::1]:", "http://127.0.0.1:+80",
                      "http://127.0.0.1//", "http://[::1]/path", "http://127.0.0.1?", "http://127.0.0.1#",
                      "http://user@127.0.0.1", "http://127.0.0.1.example", " http://127.0.0.1"}) {
    SCOPED_TRACE(origin);
    refused({.endpoint = origin});
  }
}

TEST(S3CredentialsTest, ImdsOpensThroughTheS3Options) {
  if (const char* role = TestProcess::role()) {
    CapturedLog log;
    auto read = [] { return readCredentialsOptions(
        {{"credentials", "imds"}, {"endpoint", bucket_test::env("LUXIR_TEST_S3_ENDPOINT")}, {"path-style", "true"}}); };
    if (std::string_view(role) == "disabled") {
      EXPECT_EQ(S3CredentialSource::ENV, readCredentialsOptions({}).credentials);
      try { read(); ADD_FAILURE() << "the disabled source opened"; }
      catch (const ObjectStoreError& e) {
        EXPECT_EQ(Kind::CONFIGURATION, e.kind());
        EXPECT_TRUE(std::string_view(e.what()).contains("AWS_EC2_METADATA_DISABLED is true"));
      }
      return;
    }
    auto options = read();
    EXPECT_EQ(S3CredentialSource::IMDS, options.credentials);
    TestProcess::reply('V');
    ASSERT_EQ('O', TestProcess::command());
    S3ObjectStore store(options);
    EXPECT_TRUE(store.getWhole("sample", 16).has_value());
    EXPECT_EQ(1u, store.stats().credentialFetches);
    EXPECT_EQ(1u, log.count("S3 credentials: source imds"));
    for (auto secret : secrets) EXPECT_FALSE(log.text().contains(secret));
    EXPECT_FALSE(log.text().contains(bucket_test::env("AWS_EC2_METADATA_SERVICE_ENDPOINT")));
    return;
  }

  Endpoint endpoint;
  S3FaultProxy proxy;
  proxy.labelSigner("AKIDGEN1", signer(1));
  auto edit = [&](std::vector<std::string>& env, std::string_view disabled) {
    std::erase_if(env, [](std::string_view var) {
      return var.starts_with("AWS_EC2_METADATA_") || var.starts_with("AWS_METADATA_SERVICE_") ||
          var.starts_with("AWS_CONTAINER_") || var.starts_with("AWS_ACCESS_KEY_ID=") ||
          var.starts_with("AWS_SECRET_ACCESS_KEY=") || var.starts_with("AWS_SESSION_TOKEN=") ||
          var.starts_with("LUXIR_TEST_S3_ENDPOINT=");
    });
    env.push_back("AWS_EC2_METADATA_DISABLED=" + std::string(disabled));
    env.push_back("AWS_EC2_METADATA_SERVICE_ENDPOINT=" + endpoint.origin() + '/');
    env.push_back("LUXIR_TEST_S3_ENDPOINT=" + proxy.endpoint());
  };
  TestProcess disabled({}, "disabled", [&](auto& env) { edit(env, "TrUe"); });
  ASSERT_EQ(0, disabled.join());
  EXPECT_TRUE(endpoint.requests().empty());

  endpoint.next({200, "synthetic-bearer\r\n"});
  endpoint.next({200, "team+read\n"});
  endpoint.next({200, imdsSession(1, std::chrono::system_clock::now() + 1h)});
  proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 200, "body", {{"ETag", "\"tag\""}});
  TestProcess enabled({}, "enabled", [&](auto& env) { edit(env, "false"); });
  ASSERT_EQ('V', enabled.receive());
  EXPECT_TRUE(endpoint.requests().empty());
  enabled.send('O');
  ASSERT_EQ(0, enabled.join());
  auto requests = endpoint.requests();
  ASSERT_EQ(3u, requests.size());
  expectImdsHeaders(requests);
  EXPECT_EQ("PUT", requests[0].method);
  EXPECT_EQ(imdsRoles, requests[1].target);
  EXPECT_EQ(imdsCredentialPath, requests[2].target);
  EXPECT_TRUE(requests[1].metadataToken == "synthetic-bearer");
  EXPECT_TRUE(requests[2].metadataToken == "synthetic-bearer");
  auto trace = proxy.trace();
  ASSERT_EQ(1u, trace.size());
  EXPECT_EQ(signer(1), trace[0].signer);
}

TEST(S3CredentialsTest, ImdsRestartsFromPutAfterEitherGetReturns401) {
  for (bool credentials : {false, true}) {
    Endpoint endpoint;
    endpoint.next({200, "synthetic-bearer-first"});
    if (credentials) endpoint.next({200, "team+read"});
    endpoint.next({401});
    auto json = imdsSession(1, std::chrono::system_clock::now() + 1h);
    imdsPass(endpoint, named(std::move(json), "synthetic-role", "123456789012"), "synthetic-bearer-second");
    auto provider = s3RefreshingCredentials(s3ImdsCredentials({.endpoint = endpoint.origin()}));
    auto snapshot = provider->credentials();
    ASSERT_TRUE(snapshot);
    EXPECT_EQ("team+read", snapshot->credentials.role);
    EXPECT_TRUE(snapshot->credentials.account == "123456789012");
    EXPECT_TRUE(snapshot->credentials.sessionToken == "synthetic-token-1");
    EXPECT_EQ(1u, provider->refresh().rounds);
    auto requests = endpoint.requests();
    auto restart = credentials ? 3u : 2u;
    ASSERT_EQ(restart + 3, requests.size());
    expectImdsHeaders(requests);
    EXPECT_EQ("PUT", requests[0].method);
    EXPECT_EQ(imdsRoles, requests[1].target);
    EXPECT_TRUE(requests[1].metadataToken == "synthetic-bearer-first");
    if (credentials) {
      EXPECT_EQ(imdsCredentialPath, requests[2].target);
      EXPECT_TRUE(requests[2].metadataToken == "synthetic-bearer-first");
    }
    EXPECT_EQ("PUT", requests[restart].method);
    EXPECT_EQ(imdsRoles, requests[restart + 1].target);
    EXPECT_EQ(imdsCredentialPath, requests[restart + 2].target);
    EXPECT_TRUE(requests[restart + 1].metadataToken == "synthetic-bearer-second");
    EXPECT_TRUE(requests[restart + 2].metadataToken == "synthetic-bearer-second");
  }
}

TEST(S3CredentialsTest, ImdsFailuresAreBoundedAndRedacted) {
  auto ends = [](std::initializer_list<Endpoint::Reply> replies, Kind kind) {
    Endpoint endpoint;
    for (const auto& reply : replies) endpoint.next(reply);
    auto result = imdsFetch(endpoint);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(kind, result.error().kind());
    expectRedacted(result.error().what(), endpoint);
    auto requests = endpoint.requests();
    EXPECT_EQ(replies.size(), requests.size());
    expectImdsHeaders(requests);
  };
  Endpoint::Reply token{200, "synthetic-bearer"};
  Endpoint::Reply role{200, "team+read"};
  ends({token, {401}, token, {401}}, Kind::CONFIGURATION);
  ends({{503}, token, {401}}, Kind::CONFIGURATION);
  ends({{408}, {429}}, Kind::RETRY_EXHAUSTED);
  for (unsigned status : {401u, 403u, 404u, 405u}) {
    ends({{status, "synthetic-bearer"}}, Kind::CONFIGURATION);
  }
  ends({{302, "synthetic-bearer", false, "/synthetic-path"}}, Kind::CONFIGURATION);
  ends({{200, "synthetic-bearer invalid"}}, Kind::RETRY_EXHAUSTED);
  ends({{200, std::string(4097, 'x')}}, Kind::RETRY_EXHAUSTED);
  ends({{200, std::string(65537, 'x')}}, Kind::RETRY_EXHAUSTED);
  ends({{403, std::string(65537, 'x')}}, Kind::CONFIGURATION);
  for (auto invalid : {".", "..", "team/read", "team read", "team+read\n\n"}) {
    ends({token, {200, invalid}}, Kind::RETRY_EXHAUSTED);
  }
  ends({token, {200, "team+read\nteam+read"}}, Kind::CONFIGURATION);
  ends({token, role, {401}, token, {200, "synthetic-role-change"}}, Kind::CONFIGURATION);
  auto noCode = session(1, std::chrono::system_clock::now() + 1h);
  ends({token, role, {200, noCode}}, Kind::RETRY_EXHAUSTED);
  ends({token, role, {200, noCode.insert(1, "\"Code\":\"synthetic-role-error\",")}}, Kind::RETRY_EXHAUSTED);
}

TEST(S3CredentialsTest, ImdsTimesOutEachCallAndStopsWhileHeld) {
  Endpoint stalled;
  stalled.next({.held = true});
  stalled.next({.held = true});
  auto began = std::chrono::steady_clock::now();
  auto timeout = imdsFetch(stalled);
  ASSERT_FALSE(timeout.has_value());
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, timeout.error().kind());
  EXPECT_EQ(2u, stalled.requests().size());
  EXPECT_GE(std::chrono::steady_clock::now() - began, 2s);
  EXPECT_LT(std::chrono::steady_clock::now() - began, 4s);
  expectRedacted(timeout.error().what(), stalled);

  Endpoint held;
  held.next({200, "synthetic-bearer"});
  held.next({.held = true});
  std::stop_source stop;
  auto pending = std::async(std::launch::async, [&] { return imdsFetch(held, stop.get_token()); });
  ASSERT_TRUE(poll([&] { return held.held() == 1; }));
  auto stopRequested = std::chrono::steady_clock::now();
  stop.request_stop();
  auto result = pending.get();
  EXPECT_LT(std::chrono::steady_clock::now() - stopRequested, 500ms);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(Kind::CANCELLED, result.error().kind());
  EXPECT_EQ(2u, held.requests().size());
  expectRedacted(result.error().what(), held);
}

constexpr std::string_view iamRole = "arn:aws:iam::123456789012:role/synthetic-path/team+read";
constexpr std::string_view assumedRole = "arn:aws:sts::123456789012:assumed-role/team+read/synthetic-role+session";
constexpr std::string_view stsNamespace = "https://sts.amazonaws.com/doc/2011-06-15/";
constexpr std::string_view webFormPrefix =
    "Action=AssumeRoleWithWebIdentity&Version=2011-06-15&RoleArn=arn%3Aaws%3Aiam%3A%3A123456789012"
    "%3Arole%2Fsynthetic-path%2Fteam%2Bread&RoleSessionName=synthetic-role%2Bsession&WebIdentityToken=";

std::string stsSession(int generation, std::chrono::system_clock::time_point expiry, std::string_view arn = assumedRole) {
  return std::format(
      "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
      "<AssumeRoleWithWebIdentityResponse xmlns=\"{}\"><AssumeRoleWithWebIdentityResult>"
      "<AssumedRoleUser><Arn>{}</Arn><AssumedRoleId>synthetic-role</AssumedRoleId></AssumedRoleUser>"
      "<Credentials><AccessKeyId>AKIDGEN{}</AccessKeyId><SecretAccessKey>synthetic-secret-{}</SecretAccessKey>"
      "<SessionToken>synthetic-token-{}&amp;more</SessionToken><Expiration>{:%FT%T}.250Z</Expiration></Credentials>"
      "<Audience>synthetic-client</Audience></AssumeRoleWithWebIdentityResult>"
      "<ResponseMetadata><RequestId>synthetic-id</RequestId></ResponseMetadata></AssumeRoleWithWebIdentityResponse>",
      stsNamespace, arn, generation, generation, generation, std::chrono::floor<std::chrono::seconds>(expiry));
}

std::string stsError(std::string_view code) {
  return std::format("<ErrorResponse xmlns=\"{}\"><Error><Type>Sender</Type><Code>{}</Code>"
                     "<Message>synthetic-reply</Message></Error><RequestId>synthetic-id</RequestId></ErrorResponse>",
                     stsNamespace, code);
}

TEST(S3ListTest, StsErrorCodeRequiresOneDirectPath) {
  const std::string error("<Error><Code>Throttling</Code></Error>");
  const auto valid = stsError("Throttling");
  EXPECT_EQ("Throttling", s3::stsErrorCode(valid));
  for (const auto& xml : {
           error,
           "<ErrorResponse><Details>" + error + "</Details></ErrorResponse>",
           std::string("<ErrorResponse><Error><Details><Code>Throttling</Code></Details></Error></ErrorResponse>"),
           "<ErrorResponse>" + error + error + "</ErrorResponse>",
           stsError("Throttling</Code><Code>Throttling"),
           valid.substr(0, valid.size() - 1),
           valid + "trailing junk"}) {
    SCOPED_TRACE(xml);
    EXPECT_TRUE(s3::stsErrorCode(xml).empty());
  }
}

TEST(S3ListTest, StsFieldsRequireUniqueDirectPathsAndBorrowRawText) {
  auto expiry = std::chrono::sys_days(std::chrono::year(2099) / 1 / 2);
  const auto valid = stsSession(1, expiry);
  auto fields = s3::stsFields(valid);
  ASSERT_TRUE(fields.has_value());
  constexpr std::string_view access = "AKIDGEN1";
  constexpr std::string_view secret = "synthetic-secret-1";
  constexpr std::string_view token = "synthetic-token-1&amp;more";
  EXPECT_TRUE(fields->accessKey == access);
  EXPECT_TRUE(fields->secretKey == secret);
  EXPECT_TRUE(fields->sessionToken == token);
  EXPECT_TRUE(fields->expiration == "2099-01-02T00:00:00.250Z");
  EXPECT_TRUE(fields->arn == assumedRole);
  auto tokenOffset = valid.find(token);
  ASSERT_NE(valid.npos, tokenOffset);
  EXPECT_TRUE(fields->sessionToken.data() == valid.data() + tokenOffset);

  for (auto name : {"AssumeRoleWithWebIdentityResult", "Credentials", "AssumedRoleUser",
                    "AccessKeyId", "SecretAccessKey", "SessionToken", "Expiration", "Arn"}) {
    SCOPED_TRACE(name);
    auto first = valid.find('<' + std::string(name) + '>');
    ASSERT_NE(valid.npos, first);
    auto close = "</" + std::string(name) + '>';
    auto last = valid.find(close, first);
    ASSERT_NE(valid.npos, last);
    last += close.size();
    auto element = std::string_view(valid).substr(first, last - first);

    auto duplicate = valid;
    duplicate.insert(last, element);
    EXPECT_FALSE(s3::stsFields(duplicate).has_value());
    auto nested = valid;
    nested.replace(first, element.size(), "<Details>" + std::string(element) + "</Details>");
    EXPECT_FALSE(s3::stsFields(nested).has_value());
  }

  constexpr std::string_view root = "AssumeRoleWithWebIdentityResponse";
  auto wrongRoot = valid;
  wrongRoot.replace(wrongRoot.rfind(root), root.size(), "Other");
  wrongRoot.replace(wrongRoot.find(root), root.size(), "Other");
  const auto truncated = valid.substr(0, valid.size() - 1);
  const auto trailing = valid + "trailing junk";
  EXPECT_FALSE(s3::stsFields(wrongRoot).has_value());
  EXPECT_FALSE(s3::stsFields(truncated).has_value());
  EXPECT_FALSE(s3::stsFields(trailing).has_value());
}

struct WebIdentityEndpoint {
  TlsTestCerts certs;
  Endpoint endpoint = Endpoint(certs.server());
  std::filesystem::path link = certs.dir / "synthetic-token-file"; // The projected token's stable path.

  WebIdentityEndpoint() { rotate("synthetic-bearer+/=\r\n"); }

  void rotate(std::string_view value) {
    auto target = newUuid();
    std::ofstream(certs.dir / target, std::ios::binary) << value;
    std::filesystem::create_symlink(target, certs.dir / "next");
    std::filesystem::rename(certs.dir / "next", link);
  }

  S3WebIdentitySettings settings() const {
    return {std::string(iamRole), link.string(), "synthetic-role+session", endpoint.origin(), certs.caCert};
  }

  std::expected<S3Credentials, ObjectStoreError> fetch(const S3WebIdentitySettings& settings, std::stop_token stop = {}) {
    try { return s3WebIdentityCredentials(settings)->fetch(stop, std::chrono::steady_clock::now() + 10s); }
    catch (const ObjectStoreError& e) { return std::unexpected(e); }
  }

  void expectRedacted(std::string_view text) const {
    for (auto secret : secrets) EXPECT_FALSE(text.contains(secret));
    EXPECT_FALSE(text.contains("synthetic-reply"));
    EXPECT_FALSE(text.contains("synthetic-id"));
    EXPECT_FALSE(text.contains("AssumeRoleWithWebIdentity"));
    EXPECT_FALSE(text.contains(certs.dir.string()));
    EXPECT_FALSE(text.contains(endpoint.origin().substr(8)));
  }
};

TEST(S3CredentialsTest, WebIdentityValidatesOptionsWithoutNetwork) {
  if (TestProcess::role()) {
    auto read = [](const char* region = "us-east-1") {
      return readCredentialsOptions({{"credentials", "web-identity"}, {"region", region},
          {"endpoint", bucket_test::env("LUXIR_TEST_WEBID_ORIGIN")}});
    };
    auto invalid = [&](const char* region = "us-east-1") {
      try { read(region); ADD_FAILURE() << "invalid web identity settings were accepted"; }
      catch (const ObjectStoreError& e) {
        EXPECT_EQ(Kind::CONFIGURATION, e.kind());
        for (auto secret : secrets) EXPECT_FALSE(std::string_view(e.what()).contains(secret));
        EXPECT_FALSE(std::string_view(e.what()).contains(TestProcess::path().string()));
      }
    };
    EXPECT_EQ(S3CredentialSource::WEB_IDENTITY, read().credentials);
    auto standard = S3WebIdentitySettings::environment(readCredentialsOptions({}).region);
    EXPECT_EQ("https://sts.us-east-1.amazonaws.com/", standard.origin);
    auto regional = S3WebIdentitySettings::environment(read("eu-west-2").region);
    EXPECT_EQ("https://sts.eu-west-2.amazonaws.com/", regional.origin);
    EXPECT_TRUE(regional.caFile.empty());
    EXPECT_TRUE(regional.sessionName.empty());
    for (const char* region : {"cn-north-1", "us-gov-west-1", "US-east-1", "us-east-", "us-east-1.example"}) invalid(region);
    for (const char* var : {"AWS_ENDPOINT_URL_STS", "AWS_ENDPOINT_URL"}) {
      setenv(var, bucket_test::env("LUXIR_TEST_WEBID_ORIGIN").c_str(), 1);
      invalid();
      EXPECT_EQ(S3CredentialSource::ENV, readCredentialsOptions({}).credentials);
      unsetenv(var);
    }
    unsetenv("AWS_ROLE_ARN");
    invalid();
    for (auto arn : {"arn:aws-cn:iam::123456789012:role/team+read", "arn:aws:iam::12345678901x:role/team+read",
                     "arn:aws:iam::123456789012:role/synthetic path/team+read", "arn:aws:iam::123456789012:role/path/"}) {
      setenv("AWS_ROLE_ARN", arn, 1);
      invalid();
    }
    setenv("AWS_ROLE_ARN", iamRole.data(), 1);
    for (auto name : {"a", "synthetic-role/session"}) {
      setenv("AWS_ROLE_SESSION_NAME", name, 1);
      invalid();
    }
    unsetenv("AWS_ROLE_SESSION_NAME");
    unsetenv("AWS_WEB_IDENTITY_TOKEN_FILE");
    invalid();
    setenv("AWS_WEB_IDENTITY_TOKEN_FILE", TestProcess::path().parent_path().c_str(), 1);
    invalid();
    return;
  }
  WebIdentityEndpoint sts;
  TestProcess child(sts.link, "web-identity", [&](auto& env) {
    std::erase_if(env, [](std::string_view var) { return var.starts_with("AWS_") || var.starts_with("LUXIR_TEST_WEBID_ORIGIN="); });
    env.push_back("AWS_ROLE_ARN=" + std::string(iamRole));
    env.push_back("AWS_WEB_IDENTITY_TOKEN_FILE=" + sts.link.string());
    env.push_back("AWS_REGION=cn-north-1");
    env.push_back("AWS_DEFAULT_REGION=cn-northwest-1");
    env.push_back("AWS_STS_REGIONAL_ENDPOINTS=legacy");
    env.push_back("AWS_CA_BUNDLE=/synthetic-path");
    env.push_back("LUXIR_TEST_WEBID_ORIGIN=" + sts.endpoint.origin());
  });
  EXPECT_EQ(0, child.join());
  EXPECT_TRUE(sts.endpoint.requests().empty());
}

TEST(S3CredentialsTest, WebIdentityUsesOneUnsignedFormAndParsesTheStsSession) {
  WebIdentityEndpoint sts;
  auto expiry = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now() + 1h);
  sts.endpoint.next({200, stsSession(1, expiry)});
  auto result = sts.fetch(sts.settings());
  ASSERT_TRUE(result);
  EXPECT_TRUE(result->role == assumedRole);
  EXPECT_TRUE(result->account == "123456789012");
  EXPECT_TRUE(result->sessionToken == "synthetic-token-1&more");
  EXPECT_EQ(expiry + 250ms, result->expiry);
  auto requests = sts.endpoint.requests();
  ASSERT_EQ(1u, requests.size());
  const auto& request = requests.front();
  EXPECT_EQ("POST", request.method);
  EXPECT_EQ("/", request.target);
  EXPECT_EQ("application/x-www-form-urlencoded", request.contentType);
  EXPECT_EQ(std::to_string(request.bodyLength), request.contentLength);
  EXPECT_FALSE(request.authorization);
  EXPECT_FALSE(request.sessionToken);
  EXPECT_FALSE(request.expect);
  EXPECT_TRUE(request.body == std::string(webFormPrefix) + "synthetic-bearer%2B%2F%3D");
}

TEST(S3CredentialsTest, WebIdentityChecksCredentialHeadersAfterDecodingXmlReferences) {
  WebIdentityEndpoint sts;
  auto fetch = [&](std::string_view reference) {
    auto xml = stsSession(1, std::chrono::system_clock::now() + 1h);
    xml.replace(xml.find("&amp;"), 5, reference);
    sts.endpoint.next({200, std::move(xml)});
    return sts.fetch(sts.settings());
  };
  auto plus = fetch("&#43;");
  ASSERT_TRUE(plus.has_value());
  constexpr std::string_view token = "synthetic-token-1+more";
  EXPECT_TRUE(plus->sessionToken == token);

  auto cr = fetch("&#13;");
  ASSERT_FALSE(cr.has_value());
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, cr.error().kind());
  EXPECT_TRUE(std::string_view(cr.error().what()).contains("control bytes in a credential"));
  sts.expectRedacted(cr.error().what());
  EXPECT_EQ(2u, sts.endpoint.requests().size());
}

TEST(S3CredentialsTest, WebIdentityRefusesUntrustedCaAndRedirects) {
  WebIdentityEndpoint sts;
  auto rejected = [&](S3WebIdentitySettings settings) {
    auto result = sts.fetch(settings);
    ASSERT_FALSE(result);
    EXPECT_EQ(Kind::CONFIGURATION, result.error().kind());
    sts.expectRedacted(result.error().what());
  };
  auto settings = sts.settings();
  settings.caFile.clear();
  rejected(settings); // The private server CA is not in system trust.
  settings.caFile = sts.link.string();
  rejected(settings); // An invalid CA file.
  for (auto origin : {"http://127.0.0.1", "https://127.0.0.1//", "https://127.0.0.1?", "https://user@127.0.0.1"}) {
    settings = sts.settings();
    settings.origin = origin;
    rejected(settings);
  }
  EXPECT_TRUE(sts.endpoint.requests().empty());

  Endpoint target(sts.certs.server());
  sts.endpoint.next({307, stsError("AccessDenied"), false, target.origin() + "/synthetic-path"});
  rejected(sts.settings());
  EXPECT_EQ(1u, sts.endpoint.requests().size());
  EXPECT_TRUE(target.requests().empty());
}

TEST(S3CredentialsTest, WebIdentityRefusesInvalidTokenFiles) {
  WebIdentityEndpoint sts;
  for (const auto& value : {std::string("abc"), std::string("synthetic-bearer\r"), std::string("synthetic-bearer\n\n"),
                           std::string("synthetic-bearer\x7f"), std::string("synthetic bearer"), std::string(20001, 'x'),
                           std::string((64 << 10) + 1, 'x')}) {
    sts.rotate(value);
    auto result = sts.fetch(sts.settings());
    ASSERT_FALSE(result);
    EXPECT_EQ(Kind::CONFIGURATION, result.error().kind());
    sts.expectRedacted(result.error().what());
  }
  EXPECT_TRUE(sts.endpoint.requests().empty());
}

TEST(S3CredentialsTest, WebIdentityRetriesTransientFailuresOnceAndKeepsTheGeneratedSession) {
  WebIdentityEndpoint sts;
  auto settings = sts.settings();
  settings.sessionName.clear();
  auto source = s3WebIdentityCredentials(settings);
  const Endpoint::Reply transient[] = {
      {.disconnect = true}, {408}, {429}, {503}, {503, std::string((64 << 10) + 1, 'x')},
      {400, stsError("IDPCommunicationError")}, {400, stsError("Throttling")}, {400, stsError("ThrottlingException")},
  };
  for (const auto& reply : transient) {
    SCOPED_TRACE(reply.status);
    auto before = sts.endpoint.requests().size();
    sts.endpoint.next(reply);
    sts.endpoint.next(reply);
    try {
      source->fetch({}, std::chrono::steady_clock::now() + 10s);
      ADD_FAILURE() << "transient STS replies were accepted";
    } catch (const ObjectStoreError& e) {
      EXPECT_EQ(Kind::RETRY_EXHAUSTED, e.kind());
      sts.expectRedacted(e.what());
    }
    EXPECT_EQ(before + 2, sts.endpoint.requests().size());
  }
  auto requests = sts.endpoint.requests();
  ASSERT_EQ(2 * std::size(transient), requests.size());
  for (const auto& request : requests) {
    EXPECT_TRUE(request.body.contains("&RoleSessionName=luxir-"));
    EXPECT_TRUE(request.body == requests.front().body);
  }
}

TEST(S3CredentialsTest, WebIdentityRetriesARefusedTokenOnlyAfterRotation) {
  WebIdentityEndpoint sts;
  const std::pair<unsigned, const char*> rejections[] = {
      {400, "InvalidIdentityToken"}, {403, "ExpiredToken"}, {403, "ExpiredTokenException"},
  };
  for (auto [status, code] : rejections) {
    auto before = sts.endpoint.requests().size();
    sts.endpoint.next({status, stsError(code)});
    auto result = sts.fetch(sts.settings());
    ASSERT_FALSE(result);
    EXPECT_EQ(Kind::RETRY_EXHAUSTED, result.error().kind());
    sts.expectRedacted(result.error().what());
    EXPECT_EQ(before + 1, sts.endpoint.requests().size());
  }

  sts.endpoint.next({400, stsError("InvalidIdentityToken"), true});
  sts.endpoint.next({200, stsSession(1, std::chrono::system_clock::now() + 1h)});
  auto renewal = std::async(std::launch::async, [&] { return sts.fetch(sts.settings()); });
  ASSERT_TRUE(poll([&] { return sts.endpoint.held() == 1; }));
  sts.rotate("synthetic-bearer-second/+=\n");
  sts.endpoint.release();
  ASSERT_TRUE(renewal.get());
  auto requests = sts.endpoint.requests();
  ASSERT_EQ(std::size(rejections) + 2, requests.size());
  EXPECT_TRUE(requests[requests.size() - 2].body == std::string(webFormPrefix) + "synthetic-bearer%2B%2F%3D");
  EXPECT_TRUE(requests.back().body == std::string(webFormPrefix) + "synthetic-bearer-second%2F%2B%3D");
}

TEST(S3CredentialsTest, WebIdentityLeavesTimeForARetryWhenStsStalls) {
  WebIdentityEndpoint sts;
  sts.endpoint.next({.held = true});
  sts.endpoint.next({200, stsSession(1, std::chrono::system_clock::now() + 1h)});
  auto source = s3WebIdentityCredentials(sts.settings());
  auto result = source->fetch({}, std::chrono::steady_clock::now() + 3s);
  EXPECT_TRUE(result.sessionToken == "synthetic-token-1&more");
  EXPECT_EQ(1u, sts.endpoint.held());
  EXPECT_EQ(2u, sts.endpoint.requests().size());
}

TEST(S3CredentialsTest, WebIdentityInterpretsOnlyCompleteStsErrors) {
  WebIdentityEndpoint sts;
  const Endpoint::Reply replies[] = {
      {403, stsError("AccessDenied")}, {403, stsError("IDPRejectedClaim")}, {403, stsError("RegionDisabled")},
      {403, stsError("ThrottlingException")}, {400, stsError("Throttling") + "synthetic-reply"},
      {400, stsError("Throttling</Code><Code>Throttling")}, {400, "<ErrorResponse><Error><Code>Throttling</Code>"},
      {400, "<Error><Code>Throttling</Code></Error>"},
      {400, stsError("Throttling") + std::string((64 << 10) + 1, 'x')},
  };
  for (const auto& reply : replies) {
    auto before = sts.endpoint.requests().size();
    sts.endpoint.next(reply);
    auto result = sts.fetch(sts.settings());
    ASSERT_FALSE(result);
    EXPECT_EQ(Kind::CONFIGURATION, result.error().kind());
    sts.expectRedacted(result.error().what());
    EXPECT_EQ(before + 1, sts.endpoint.requests().size());
  }
}

TEST(S3CredentialsTest, WebIdentityRefusesBadSuccessDocumentsWithoutRetry) {
  WebIdentityEndpoint sts;
  auto valid = stsSession(1, std::chrono::system_clock::now() + 1h);
  auto replace = [&](std::string_view from, std::string_view to) {
    auto changed = valid;
    return changed.replace(changed.find(from), from.size(), to);
  };
  for (const auto& body : {
           valid + "synthetic-reply", valid.substr(0, valid.size() - 1),
           replace("<AssumedRoleUser>", "<!DOCTYPE fake><AssumedRoleUser>"),
           replace("<AccessKeyId>AKIDGEN1</AccessKeyId>", ""),
           replace("</SessionToken>", "</SessionToken><SessionToken>synthetic-token-2</SessionToken>"),
           replace("<Expiration>", "<Expiration><Nested/>"),
           replace("<Credentials>", "<Credentials/><Credentials>"),
           replace("&amp;", "&synthetic-reply;"),
           replace("&amp;more", "&amp;more\n"),
           replace(assumedRole, "synthetic-role"), replace(assumedRole, "arn:aws:sts::123456789012:assumed-role/team+read/other"),
           std::string((64 << 10) + 1, 'x')}) {
    auto before = sts.endpoint.requests().size();
    sts.endpoint.next({200, body});
    auto result = sts.fetch(sts.settings());
    ASSERT_FALSE(result);
    EXPECT_EQ(Kind::RETRY_EXHAUSTED, result.error().kind());
    sts.expectRedacted(result.error().what());
    EXPECT_EQ(before + 1, sts.endpoint.requests().size());
  }
}

TEST(S3CredentialsTest, WebIdentityCancelsAnInFlightPost) {
  WebIdentityEndpoint sts;
  sts.endpoint.next({.held = true});
  std::stop_source stop;
  auto pending = std::async(std::launch::async, [&] { return sts.fetch(sts.settings(), stop.get_token()); });
  ASSERT_TRUE(poll([&] { return sts.endpoint.held() == 1; }));
  auto began = std::chrono::steady_clock::now();
  stop.request_stop();
  auto result = pending.get();
  EXPECT_LT(std::chrono::steady_clock::now() - began, 500ms);
  ASSERT_FALSE(result);
  EXPECT_EQ(Kind::CANCELLED, result.error().kind());
  EXPECT_EQ(1u, sts.endpoint.requests().size());
  sts.expectRedacted(result.error().what());
}

TEST(S3CredentialsTest, WebIdentityRejectsRoleAndAccountDriftAtOpen) {
  WebIdentityEndpoint sts;
  for (auto arn : {"arn:aws:sts::123456789012:assumed-role/synthetic-role/synthetic-role+session",
                   "arn:aws:sts::123456789013:assumed-role/team+read/synthetic-role+session"}) {
    sts.endpoint.next({200, stsSession(1, std::chrono::system_clock::now() + 1h, arn)});
    try {
      s3RefreshingCredentials(s3WebIdentityCredentials(sts.settings()));
      ADD_FAILURE() << "STS role or account drift was accepted";
    } catch (const ObjectStoreError& e) {
      EXPECT_EQ(Kind::CONFIGURATION, e.kind());
      sts.expectRedacted(e.what());
    }
  }
  EXPECT_EQ(2u, sts.endpoint.requests().size());
}

TEST(S3CredentialsTest, AFixedSessionTokenIsWarnedAboutOnce) {
  CapturedLog log;
  auto keys = s3FixedCredentials({"AKIDGEN1", "synthetic-secret-1", ""});
  EXPECT_EQ(0u, log.count("AWS_SESSION_TOKEN"));
  auto fixed = s3FixedCredentials({"AKIDGEN1", "synthetic-secret-1", "synthetic-token-1"});
  EXPECT_EQ(1u, log.count("AWS_SESSION_TOKEN is fixed and cannot renew itself"));
  EXPECT_EQ(2u, log.count("S3 credentials: source env"));
  for (auto secret : secrets) EXPECT_FALSE(log.text().contains(secret)) << log.text();
  EXPECT_EQ("synthetic-token-1", fixed->credentials()->credentials.sessionToken);
  EXPECT_FALSE(fixed->refresh().remaining);
  EXPECT_FALSE(fixed->renews());
  EXPECT_THROW(s3FixedCredentials({"AKIDGEN1", "", ""}), ObjectStoreError);
}

TEST(S3CredentialsTest, ContainerHttpsVerifiesTheCredentialEndpoint) {
  TlsTestCerts certs;
  Endpoint endpoint(certs.server());
  constexpr std::string_view target = "/synthetic-path?version=1";
  constexpr std::string_view authorization = "Bearer synthetic-bearer";
  S3ContainerSettings settings{.fullUri = endpoint.origin() + std::string(target), .token = std::string(authorization)};
  auto expiry = std::chrono::sys_days(std::chrono::year(2099) / 1 / 2) + 2h + 4min + 5s;
  endpoint.next({200, session(1, expiry)});

  for (const auto& [caFile, reason] : {
           std::pair{std::string(), "S3 container credentials: TLS verification of the endpoint failed"},
           std::pair{(certs.dir / "missing.pem").string(), "S3 container credentials: cannot load the endpoint CA file"}}) {
    settings.caFile = caFile;
    auto refused = fetch(settings);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(Kind::CONFIGURATION, refused.error().kind());
    std::string_view message(refused.error().what());
    EXPECT_TRUE(message == reason);
    expectRedacted(message, endpoint);
    EXPECT_FALSE(message.contains(certs.dir.string()));
    EXPECT_TRUE(endpoint.requests().empty());
  }

  settings.caFile = certs.caCert;
  auto result = fetch(settings);
  ASSERT_TRUE(result.has_value());
  constexpr std::string_view access = "AKIDGEN1", secret = "synthetic-secret-1", token = "synthetic-token-1";
  EXPECT_TRUE(result->accessKey == access);
  EXPECT_TRUE(result->secretKey == secret);
  EXPECT_TRUE(result->sessionToken == token);
  EXPECT_EQ(expiry, result->expiry);
  auto requests = endpoint.requests();
  ASSERT_EQ(1u, requests.size());
  EXPECT_EQ("GET", requests[0].method);
  EXPECT_EQ(target, requests[0].target);
  EXPECT_TRUE(requests[0].authorization == authorization);
}

// A store whose credentials come from the endpoint fixture and whose S3 requests go to a proxy that plays the
// bucket from a script and records which generation of credentials signed each request.
class S3RefreshTest : public testing::Test {
protected:
  CapturedLog log;
  Endpoint endpoint;
  TestClock clock;
  S3FaultProxy proxy;
  S3Options options;
  std::mutex failureMutex;
  std::vector<std::string> failures;  // Texts of the errors that requests ended with.
  std::shared_ptr<S3CredentialProvider> provider;
  std::shared_ptr<GatedCredentials> gate;  // Between the store and the provider, when a test asked for one.
  std::unique_ptr<S3ObjectStore> store;

  S3RefreshTest() {
    for (int generation = 1; generation <= 6; ++generation) {
      auto number = std::to_string(generation);
      proxy.labelSigner("AKIDGEN" + number, signer(generation), "synthetic-token-" + number);
    }
    options.endpoint = proxy.endpoint();
    options.bucket = "example-bucket";
    options.pathStyle = true;
    options.timeout = 8s;
    options.retryBase = 10ms;
  }

  Endpoint::Reply renewed(int generation, std::chrono::seconds life = 60min, bool held = false) const {
    return {200, session(generation, clock.utc() + life), held};
  }

  void fetchFirst(Endpoint::Reply first) {
    endpoint.always(std::move(first));
    provider = s3RefreshingCredentials(s3ContainerCredentials({.fullUri = endpoint.origin() + "/synthetic-path"}),
                                       clock.tuning());
  }

  void open(std::optional<Endpoint::Reply> first = {}, bool gated = false) {
    fetchFirst(first ? *first : renewed(1));
    if (gated) gate = std::make_shared<GatedCredentials>(provider);
    store = std::make_unique<S3ObjectStore>(options, gated ? std::shared_ptr<S3CredentialProvider>(gate) : provider);
  }

  void openImds() {
    imdsPass(endpoint, imdsSession(1, clock.utc() + 60min));
    provider = s3RefreshingCredentials(s3ImdsCredentials({.endpoint = endpoint.origin()}), clock.tuning());
    store = std::make_unique<S3ObjectStore>(options, provider);
  }

  void TearDown() override {
    log.release();
    if (gate) gate->open();
    store.reset();
    provider.reset();
    for (const auto& failure : failures) expectRedacted(failure, endpoint);
    expectRedacted(log.text(), endpoint);
  }

  // The kind that `request` failed with, if it failed.
  std::optional<Kind> failed(auto&& request) {
    try { request(); }
    catch (const ObjectStoreError& e) {
      std::lock_guard lock(failureMutex);
      failures.emplace_back(e.what());
      return e.kind();
    }
    return {};
  }

  // One GET of a whole object, answered by whatever rule of the proxy it meets.
  std::optional<Kind> ask(std::stop_token stop = {}) {
    return failed([&] { store->getWhole("sample", 16, stop); });
  }

  // One GET of a whole object, which adds the reply that the proxy has for it.
  std::optional<Kind> get(std::stop_token stop = {}) {
    proxy.next({.ranged = false}, S3FaultProxy::RESPONSE, 200, "body", {{"ETag", "\"tag\""}});
    return ask(stop);
  }

  std::future<std::optional<Kind>> getLater(std::stop_token stop = {}) {
    return std::async(std::launch::async, [this, stop] { return get(stop); });
  }

  // A ranged read of six bytes into `dest`, answered by the proxy.
  std::future<std::exception_ptr> read(char* dest, const ReadContext* context = nullptr) {
    proxy.next({.ranged = true}, S3FaultProxy::RESPONSE, 206, "cdefgh",
               {{"Content-Range", "bytes 2-7/15"}, {"ETag", "\"tag\""}});
    std::promise<std::exception_ptr> done;
    auto result = done.get_future();
    store->getRange({"sample", {}, 15, {2, 6, dest, false, false, context}}, std::make_unique<Finish>(std::move(done)));
    return result;
  }

  // A conditional PUT that the server answered with a 503 and whose retry found nothing to sign with: the
  // credentials have run out and their renewal is held at the endpoint.
  std::future<ObjectStore::Mutation> strandWrite(std::stop_token stop = {}) {
    proxy.next({.method = "PUT"}, S3FaultProxy::DELAY, 503);
    auto write = std::async(std::launch::async, [this, stop] {
      return store->put("sample", {}, ObjectStore::Condition::createOnly(), stop);
    });
    EXPECT_TRUE(poll([&] { return proxy.pausedRequests() == 1; }));
    endpoint.always({.status = 200, .held = true});
    clock.advance(61min);
    EXPECT_TRUE(poll([&] { return endpoint.held() == 1; }));
    proxy.releaseDelayed();
    EXPECT_TRUE(poll([&] { return store->stats().credentialWaiters == 1; }));
    return write;
  }

  // The write ended for a local reason. Its last record is that reason alone, with no status, code or ids of
  // the reply to the attempt before, and the first record still says that attempt may have applied.
  void expectStranded(ObjectStore::Mutation written, std::string_view last) {
    EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, written.outcome);
    EXPECT_EQ(" (first: retryable failure HTTP 503) (last: " + std::string(last) + ')', written.diagnostic());
    EXPECT_EQ(1u, proxy.requests());
  }

  // Renews once as the same role under a new session name, then has the endpoint answer with the keys and
  // expiry already in use for `role` and `account`. That ends the renewal for good. With `began`, the role is
  // that ARN as written until then.
  void expectDrift(std::string_view role, std::string_view account, std::string_view began = {}) {
    constexpr std::string_view sameAccount = "123456789012";
    auto sameRole = [&](std::string_view session) {
      return began.empty() ? "arn:aws:sts::123456789012:assumed-role/synthetic-role/" + std::string(session) : std::string(began);
    };
    open(Endpoint::Reply{200, named(session(1, clock.utc() + 60min), sameRole("one"), sameAccount)});
    auto second = session(2, clock.utc() + 176min);
    endpoint.always({200, named(second, sameRole("two"), sameAccount)});
    clock.advance(56min);
    ASSERT_TRUE(poll([&] { return generation() == 2; }));
    EXPECT_EQ(0u, store->stats().credentialFailures);

    endpoint.always({200, named(second, role == "same" ? sameRole("three") : std::string(role),
                                account == "same" ? sameAccount : account)});
    clock.advance(115min);
    ASSERT_TRUE(poll([&] { return log.count("the source no longer names the role and account it began with") == 1; }));
    EXPECT_EQ(1u, log.count("nothing more is fetched"));
    auto asked = endpoint.requests().size();
    // The credentials of the role it began with stay in use to their end.
    EXPECT_EQ(std::nullopt, get());
    EXPECT_EQ(signer(2), lastSigner());
    clock.advance(10min);
    EXPECT_EQ(Kind::CONFIGURATION, get());
    EXPECT_EQ(Kind::CONFIGURATION, get());
    EXPECT_EQ(asked, endpoint.requests().size());
    EXPECT_EQ(1u, store->stats().credentialFailures);
    EXPECT_EQ(0u, store->stats().credentialWaiters);
  }

  void expectImdsDrift(std::string roles) {
    openImds();
    endpoint.next({200, "synthetic-bearer-renewal"});
    endpoint.next({200, std::move(roles)});
    clock.advance(56min);
    ASSERT_TRUE(poll([&] { return provider->round()->ended.load(std::memory_order_acquire); }));
    EXPECT_EQ(Kind::CONFIGURATION, provider->round()->failure);
    EXPECT_EQ(1u, log.count("nothing more is fetched"));
    EXPECT_EQ(1u, store->stats().credentialFailures);
    EXPECT_EQ(std::nullopt, get());
    EXPECT_EQ(signer(1), lastSigner());
    clock.advance(5min);
    EXPECT_EQ(Kind::CONFIGURATION, get());
    EXPECT_EQ(Kind::CONFIGURATION, get());
    auto requests = endpoint.requests();
    ASSERT_EQ(5u, requests.size());
    EXPECT_EQ("PUT", requests[3].method);
    EXPECT_EQ(imdsRoles, requests[4].target);
    expectImdsHeaders(requests);
  }

  // The generation that requests are signed with now. Zero when there is none.
  uint64_t generation() const {
    auto now = provider->credentials();
    return now ? now->generation : 0;
  }

  std::string lastSigner() const {
    auto trace = proxy.trace();
    return trace.empty() ? "no request" : trace.back().signer;
  }

  void expectSignedWith(int generation, bool tokenMatches = true) const {
    auto trace = proxy.trace();
    ASSERT_FALSE(trace.empty());
    EXPECT_EQ(signer(generation), trace.back().signer);
    EXPECT_EQ(tokenMatches, trace.back().tokenMatches);
  }
};

class S3RefreshTestWebIdentity : public S3RefreshTest {
protected:
  WebIdentityEndpoint sts;

  void openWebIdentity() {
    for (int generation : {1, 2}) {
      auto number = std::to_string(generation);
      proxy.labelSigner("AKIDGEN" + number, signer(generation), "synthetic-token-" + number + "&more");
    }
    sts.endpoint.next({200, stsSession(1, clock.utc() + 60min)});
    provider = s3RefreshingCredentials(s3WebIdentityCredentials(sts.settings()), clock.tuning());
    store = std::make_unique<S3ObjectStore>(options, provider);
  }

  void TearDown() override {
    S3RefreshTest::TearDown();
    for (const auto& failure : failures) sts.expectRedacted(failure);
    sts.expectRedacted(log.text());
  }
};

TEST_F(S3RefreshTestWebIdentity, RenewsWithARotatedTokenAndSignsWithTheReturnedSession) {
  openWebIdentity();
  EXPECT_EQ(std::nullopt, get());
  expectSignedWith(1);

  sts.rotate("synthetic-bearer-second/+=\n");
  sts.endpoint.next({200, stsSession(2, clock.utc() + 118min)});
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  auto snapshot = provider->credentials();
  ASSERT_TRUE(snapshot);
  EXPECT_TRUE(snapshot->credentials.sessionToken == "synthetic-token-2&more");
  EXPECT_EQ(std::nullopt, get());
  expectSignedWith(2);
  auto requests = sts.endpoint.requests();
  ASSERT_EQ(2u, requests.size());
  EXPECT_TRUE(requests[0].body == std::string(webFormPrefix) + "synthetic-bearer%2B%2F%3D");
  EXPECT_TRUE(requests[1].body == std::string(webFormPrefix) + "synthetic-bearer-second%2F%2B%3D");
}

TEST_F(S3RefreshTestWebIdentity, RenewalLatchesRoleDriftUntilReopen) {
  openWebIdentity();
  sts.endpoint.next({200, stsSession(2, clock.utc() + 118min,
      "arn:aws:sts::123456789012:assumed-role/synthetic-role/synthetic-role+session")});
  clock.advance(56min);
  auto round = provider->round();
  ASSERT_TRUE(poll([&] { return round->ended.load(std::memory_order_acquire); }));
  EXPECT_EQ(Kind::CONFIGURATION, round->failure);
  EXPECT_EQ(1u, log.count("nothing more is fetched"));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(1), lastSigner());
  clock.advance(5min);
  EXPECT_EQ(Kind::CONFIGURATION, get());
  EXPECT_EQ(Kind::CONFIGURATION, get());
  EXPECT_EQ(2u, sts.endpoint.requests().size());
}

TEST_F(S3RefreshTest, ImdsRenewsCredentialsIndependentlyOfTheMetadataToken) {
  openImds();
  clock.advance(2min);
  EXPECT_EQ(std::nullopt, get());
  expectSignedWith(1);
  EXPECT_EQ(3u, endpoint.requests().size());

  imdsPass(endpoint, imdsSession(2, clock.utc() + 118min), "synthetic-bearer-renewal");
  clock.advance(54min);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(std::nullopt, get());
  expectSignedWith(2);
  auto requests = endpoint.requests();
  ASSERT_EQ(6u, requests.size());
  expectImdsHeaders(requests);
  EXPECT_EQ("PUT", requests[3].method);
  EXPECT_EQ(imdsRoles, requests[4].target);
  EXPECT_EQ(imdsCredentialPath, requests[5].target);
  EXPECT_TRUE(requests[4].metadataToken == "synthetic-bearer-renewal");
  EXPECT_TRUE(requests[5].metadataToken == "synthetic-bearer-renewal");
}

TEST_F(S3RefreshTest, ImdsStopsRenewingWhenTheRoleChanges) {
  expectImdsDrift("synthetic-role-change");
}

TEST_F(S3RefreshTest, ImdsStopsRenewingWhenThereAreMultipleRoles) {
  expectImdsDrift("team+read\r\nsynthetic-role-change\r\n");
}

TEST_F(S3RefreshTest, ImdsHttpRefusalDoesNotLatchRoleDrift) {
  openImds();
  endpoint.next({200, "synthetic-bearer-renewal"});
  endpoint.next({404, "synthetic-role-change"});
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return store->stats().credentialFailures == 1; }));
  imdsPass(endpoint, imdsSession(2, clock.utc() + 1h));
  clock.advance(2s);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(8u, endpoint.requests().size());
  EXPECT_EQ(0u, log.count("nothing more is fetched"));
}

TEST_F(S3RefreshTest, ManyReadersShareOneRefresh) {
  open();
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(1), lastSigner());
  EXPECT_EQ(1u, log.count("S3 credentials: source container"));
  // A source that renews itself serves one store. A second one is refused and leaves the first alone.
  EXPECT_THROW(S3ObjectStore(options, provider), std::logic_error);
  // The first credentials run out while their replacement is on its way.
  endpoint.next(renewed(2, 121min, true));
  clock.advance(61min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  EXPECT_EQ(nullptr, provider->credentials());
  std::vector<std::future<std::optional<Kind>>> readers;
  for (int reader = 0; reader < 16; ++reader) readers.push_back(getLater());
  std::array<std::array<char, 6>, 8> pages = {};
  std::vector<std::future<std::exception_ptr>> ranges;
  for (auto& page : pages) ranges.push_back(read(page.data()));
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 24; }));
  // They hold no connection while they wait, and none of them asked the endpoint again.
  EXPECT_EQ(1u, proxy.requests());
  EXPECT_EQ(2u, endpoint.requests().size());
  endpoint.release();
  for (auto& reader : readers) EXPECT_EQ(std::nullopt, reader.get());
  for (auto& range : ranges) EXPECT_FALSE(range.get());
  for (auto& page : pages) EXPECT_EQ("cdefgh", std::string_view(page.data(), page.size()));
  auto stats = store->stats();
  EXPECT_EQ(2u, stats.credentialFetches);
  EXPECT_EQ(0u, stats.credentialFailures);
  EXPECT_EQ(0u, stats.credentialWaiters);
  EXPECT_EQ(2u, endpoint.requests().size());
  auto trace = proxy.trace();
  ASSERT_EQ(25u, trace.size());
  for (size_t i = 1; i < trace.size(); ++i) EXPECT_EQ(signer(2), trace[i].signer);
}

TEST_F(S3RefreshTest, ARenewableSourceNeedsHttpsOrThisMachineByItsAddress) {
  fetchFirst(renewed(1));
  // The options name the env source. The provider in hand decides.
  auto opened = [&](std::string endpoint, bool pathStyle) {
    auto changed = options;
    changed.endpoint = std::move(endpoint);
    changed.pathStyle = pathStyle;
    try { S3ObjectStore(changed, provider); }
    catch (const ObjectStoreError& e) {
      EXPECT_EQ(Kind::CONFIGURATION, e.kind());
      EXPECT_TRUE(std::string_view(e.what()).contains("need an HTTPS endpoint")) << e.what();
      return false;
    }
    return true;
  };
  // Virtual-hosted, the requests would go to example-bucket.127.0.0.1, which is no address of this machine.
  EXPECT_FALSE(opened(proxy.endpoint(), false));
  EXPECT_FALSE(opened("http://localhost:" + proxy.endpoint().substr(proxy.endpoint().rfind(':') + 1), false));
  EXPECT_FALSE(opened("http://192.0.2.1:9000", true));
  EXPECT_EQ(0u, proxy.requests());
  // A refused open did not take the provider: the store that may use it still can.
  store = std::make_unique<S3ObjectStore>(options, provider);
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(1), lastSigner());
}

TEST_F(S3RefreshTest, CredentialsThatAreStillValidSurviveFailedRefreshes) {
  open();
  endpoint.always({503});
  clock.advance(56min);  // Past the renewal time, short of the expiry.
  ASSERT_TRUE(poll([&] { return store->stats().credentialFailures == 1; }));
  EXPECT_EQ(std::nullopt, get());
  expectSignedWith(1);
  clock.advance(5s);
  ASSERT_TRUE(poll([&] { return store->stats().credentialFailures >= 2; }));
  EXPECT_EQ(std::nullopt, get());
  expectSignedWith(1);
  auto stats = store->stats();
  EXPECT_EQ(0u, stats.credentialWaiters);
  ASSERT_TRUE(stats.credentialSeconds);
  EXPECT_LT(*stats.credentialSeconds, 240u);
  EXPECT_GT(*stats.credentialSeconds, 120u);
  // The failure is reported when it starts, with its status, and again when it is over.
  EXPECT_EQ(1u, log.count("S3 container credentials: HTTP 503; the fetch is repeated"));
  endpoint.always(renewed(2));
  clock.advance(5s);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(std::nullopt, get());
  expectSignedWith(2);
  EXPECT_EQ(1u, log.count("S3 credentials (container): renewed after"));
  EXPECT_EQ(0u, log.count("expired"));

  // A second renewal, at its own time. The source may start to say whose credentials these are.
  auto failed = store->stats().credentialFailures;
  endpoint.always({200, named(session(3, clock.utc() + 116min), "arn:aws:iam::123456789012:role/synthetic-role", "123456789012")});
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return generation() == 3; }));
  EXPECT_EQ(std::nullopt, get());
  expectSignedWith(3);
  EXPECT_EQ(failed, store->stats().credentialFailures);
  EXPECT_EQ(1u, log.count("S3 credentials (container): renewed after"));

  proxy.labelSigner("AKIDGEN3", signer(3), "synthetic-token-2");
  EXPECT_EQ(std::nullopt, get());
  expectSignedWith(3, false);
}

TEST_F(S3RefreshTest, ExpiredCredentialsStopRequestsUntilTheEndpointAnswersAgain) {
  open();
  // A read and a conditional write are in flight when the credentials run out.
  proxy.next({.method = "GET"}, S3FaultProxy::DELAY, 200, "body", {{"ETag", "\"tag\""}});
  proxy.next({.method = "PUT"}, S3FaultProxy::DELAY, 503);
  auto sent = std::async(std::launch::async, [&] { return store->getWhole("sample", 16)->bytes; });
  auto write = std::async(std::launch::async, [&] {
    return store->put("sample", {}, ObjectStore::Condition::createOnly());
  });
  ASSERT_TRUE(poll([&] { return proxy.pausedRequests() == 2; }));
  endpoint.always({403});
  clock.advance(2h);
  ASSERT_TRUE(poll([&] { return store->stats().credentialFailures >= 1; }));
  EXPECT_EQ(nullptr, provider->credentials());
  EXPECT_EQ(0u, store->stats().credentialSeconds);
  // What was already sent is not cancelled: the read ends with its reply. The write is refused and its retry
  // cannot be signed. That failure is its own: it has no status, and the first attempt's record stays.
  proxy.releaseDelayed();
  EXPECT_EQ("body", sent.get());
  auto written = write.get();
  EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, written.outcome);
  EXPECT_EQ(" (first: retryable failure HTTP 503) (last: configuration failure)", written.diagnostic());
  EXPECT_EQ(2u, proxy.requests());

  // A request joins one fetch round and ends as that round did: a refusal is a matter of configuration,
  // an outage may pass, so the caller's own holding and retrying applies.
  EXPECT_EQ(Kind::CONFIGURATION, get());
  endpoint.always({503});
  // The round that was under way when the endpoint changed has ended. The next one meets the outage.
  auto refused = store->stats().credentialFailures;
  ASSERT_TRUE(poll([&] { return store->stats().credentialFailures > refused; }));
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, get());
  EXPECT_TRUE(failures.back().contains("credentials are not available")) << failures.back();
  EXPECT_EQ(2u, proxy.requests());
  EXPECT_EQ(1u, log.count("S3 credentials (container): expired without a replacement"));

  // The same store works again once the endpoint does.
  endpoint.always(renewed(2));
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(2), lastSigner());
  EXPECT_EQ(1u, log.count("S3 credentials (container): renewed after"));
  EXPECT_EQ(0u, store->stats().credentialWaiters);
}

TEST_F(S3RefreshTest, AWriteCancelledWhileItWaitsForCredentialsForgetsTheOldReply) {
  open();
  std::stop_source stop;
  auto write = strandWrite(stop.get_token());
  stop.request_stop();
  expectStranded(write.get(), "cancelled");
}

TEST_F(S3RefreshTest, AWriteThatTimesOutWhileItWaitsForCredentialsForgetsTheOldReply) {
  options.uploadTimeout = 2s;
  open();
  expectStranded(strandWrite().get(), "retryable failure");
}

TEST_F(S3RefreshTest, AWriteStoppedByShutdownWhileItWaitsForCredentialsForgetsTheOldReply) {
  open();
  auto write = strandWrite();
  store->shutdown();
  expectStranded(write.get(), "cancelled");
}

TEST_F(S3RefreshTest, AWaiterEndsAsItsOwnRoundDid) {
  open({}, true);
  endpoint.next({.status = 503, .held = true});
  endpoint.always({503});
  clock.advance(61min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  auto early = getLater();  // Joins the round whose fetch is held.
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 1; }));
  // The reactor stops at its next attempt and misses the end of that round and all of the one after it.
  auto outage = provider->round();
  gate->close(GatedCredentials::BEFORE_A_SAMPLE);
  auto late = getLater();
  auto release = scope_guard([&] { gate->open(); });  // Before `late` is destroyed, which waits for the reactor.
  ASSERT_TRUE(poll([&] { return gate->holdsTheReactor(); }));
  endpoint.release();
  ASSERT_TRUE(poll([&] { return outage->ended.load(); }));
  endpoint.always({403});
  auto refusal = provider->round();
  ASSERT_NE(outage, refusal);
  ASSERT_TRUE(poll([&] { return refusal->ended.load(); }));
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, outage->failure);
  EXPECT_EQ(Kind::CONFIGURATION, refusal->failure);
  endpoint.always(renewed(2));
  gate->open();
  // The outage that the first request waited out is what ends it, not the refusal that came after.
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, early.get());
  EXPECT_EQ(std::nullopt, late.get());
  EXPECT_EQ(signer(2), lastSigner());
  EXPECT_EQ(0u, store->stats().credentialWaiters);
}

// The renewal ends, with new keys, between the request's second look for keys and its look at the round.
TEST_F(S3RefreshTest, ARenewalThatEndsWhileARequestJoinsItSendsTheRequest) {
  open({}, true);
  endpoint.next(renewed(2, 121min, true));
  clock.advance(61min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  auto renewal = provider->round();
  // The reactor finds no keys, takes the round, finds no keys again, and is held with that answer.
  gate->close(GatedCredentials::WITH_THE_SECOND_SAMPLE);
  auto request = getLater();
  auto release = scope_guard([&] { gate->open(); });  // Before `request` is destroyed, which waits for the reactor.
  ASSERT_TRUE(poll([&] { return gate->holdsTheReactor(); }));
  endpoint.release();
  ASSERT_TRUE(poll([&] { return renewal->ended.load(); }));
  EXPECT_FALSE(renewal->failure);
  EXPECT_EQ(2u, generation());
  gate->open();
  EXPECT_EQ(std::nullopt, request.get());
  EXPECT_EQ(1u, proxy.requests());
  EXPECT_EQ(signer(2), lastSigner());
  EXPECT_EQ(0u, store->stats().credentialWaiters);
  EXPECT_EQ(0u, store->stats().credentialFailures);
}

TEST_F(S3RefreshTest, ATimeoutIsNotTurnedIntoARefusalByALateRound) {
  options.timeout = 1s;
  open({}, true);
  endpoint.always({.status = 403, .held = true});
  clock.advance(61min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  auto waiting = getLater();
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 1; }));
  auto refusal = provider->round();
  gate->close(GatedCredentials::BEFORE_A_SAMPLE);
  auto stopper = getLater();  // Holds the reactor while the first request's time runs out.
  auto release = scope_guard([&] { gate->open(); });  // Before `stopper` is destroyed, which waits for the reactor.
  ASSERT_TRUE(poll([&] { return gate->holdsTheReactor(); }));
  std::this_thread::sleep_for(1100ms);
  endpoint.release();
  ASSERT_TRUE(poll([&] { return refusal->ended.load(); }));
  gate->open();
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, waiting.get());
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, stopper.get());
  std::lock_guard lock(failureMutex);
  for (const auto& failure : failures) EXPECT_TRUE(failure.contains("request deadline expired")) << failure;
}

TEST_F(S3RefreshTest, RangesLeaveAHeldCredentialRoundWhenTheirContextsEnd) {
  open();
  endpoint.always({.status = 403, .held = true});
  clock.advance(61min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  std::array<std::stop_source, 2> stops;
  std::array<ReadContext, 2> stopped = {};
  for (size_t i = 0; i < stopped.size(); ++i) stopped[i].stop = stops[i].get_token();
  ReadContext late;
  std::array<std::array<char, 6>, 4> pages = {};
  auto shutdown = scope_guard([&] { store->shutdown(); }); // Drain reads before their buffers and contexts die.
  std::array cancelled{read(pages[0].data(), &stopped[0]), read(pages[1].data(), &stopped[1])};
  auto wanted = read(pages[3].data());
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 3; }));
  auto abandoned = [](std::exception_ptr error) -> std::optional<bool> {
    if (!error) return {};
    try { std::rethrow_exception(error); }
    catch (const ReadAbandonedError& e) { return e.cancelled; }
    catch (...) { return {}; }
  };
  auto round = provider->round();
  {
    std::barrier start(2); // Let independent stop callbacks race to wake the reactor.
    std::jthread other([&] {
      start.arrive_and_wait();
      stops[1].request_stop();
    });
    start.arrive_and_wait();
    stops[0].request_stop();
  }
  for (auto& result : cancelled) {
    ASSERT_EQ(std::future_status::ready, result.wait_for(2s));
    EXPECT_EQ(true, abandoned(result.get()));
  }
  EXPECT_EQ(1u, store->stats().credentialWaiters);

  late.deadline = ReadContext::Clock::now() + 500ms;
  auto timedOut = read(pages[2].data(), &late);
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 2; }));
  ASSERT_EQ(std::future_status::ready, timedOut.wait_for(2s));
  EXPECT_EQ(false, abandoned(timedOut.get()));
  EXPECT_EQ(1u, store->stats().credentialWaiters);
  EXPECT_EQ(std::future_status::timeout, wanted.wait_for(0s));
  EXPECT_FALSE(round->ended.load(std::memory_order_acquire));
  EXPECT_EQ(1u, endpoint.held());
  endpoint.release();

  auto error = wanted.get();
  ASSERT_TRUE(error);
  try { std::rethrow_exception(error); }
  catch (const ObjectStoreError& e) { EXPECT_EQ(Kind::CONFIGURATION, e.kind()) << e.what(); }
  EXPECT_EQ(0u, store->stats().credentialWaiters);
  EXPECT_EQ(0u, proxy.requests());
}

TEST_F(S3RefreshTest, ARangeResumingAfterRenewalUsesItsTransportDeadline) {
  open();
  endpoint.next(renewed(2, 121min, true));
  clock.advance(61min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  proxy.next({.ranged = true}, S3FaultProxy::DELAY, 206, "cdefgh",
             {{"Content-Range", "bytes 2-7/15"}, {"ETag", "\"tag\""}});
  std::stop_source stop;
  ReadContext context;
  context.stop = stop.get_token();
  context.deadline = ReadContext::Clock::now() + 1500ms;
  std::array<char, 6> page = {};
  auto shutdown = scope_guard([&] { store->shutdown(); });
  auto pending = read(page.data(), &context);
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 1; }));
  endpoint.release();
  ASSERT_TRUE(poll([&] { return proxy.pausedRequests() == 1; }));
  EXPECT_EQ(0u, store->stats().credentialWaiters);

  stop.request_stop();
  EXPECT_EQ(std::future_status::timeout, pending.wait_until(context.deadline + 100ms));
  proxy.releaseDelayed();
  EXPECT_FALSE(pending.get());
  EXPECT_EQ("cdefgh", std::string_view(page.data(), page.size()));
  EXPECT_EQ(1u, proxy.requests());
}

TEST_F(S3RefreshTest, ARepeatedReplyKeepsTheExpiryItHad) {
  open();
  auto first = provider->credentials();
  clock.advance(56min);  // The endpoint still answers with the first credentials and their expiry.
  ASSERT_TRUE(poll([&] { return store->stats().credentialUnchanged >= 1; }));
  clock.advance(5s);
  ASSERT_TRUE(poll([&] { return store->stats().credentialUnchanged >= 2; }));
  EXPECT_EQ(first, provider->credentials());
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(0u, store->stats().credentialFailures);
  clock.advance(4min);
  EXPECT_EQ(nullptr, provider->credentials());
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, get());
  // The same keys with a later expiry are the same signing material for longer.
  endpoint.always({200, session(1, clock.utc() + 60min)});
  ASSERT_TRUE(poll([&] { return generation() == 1; }));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_NE(first, provider->credentials());
  EXPECT_EQ(signer(1), lastSigner());
  endpoint.always(renewed(2, 120min));
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(0u, store->stats().credentialFailures);
}

TEST_F(S3RefreshTest, AnExpiryMovedUpToNowWithdrawsTheKeysAndABadReplacementDoesNot) {
  open();
  // Other keys that are about to end are no replacement. The keys in use stay.
  endpoint.always({200, session(2, clock.utc() + 56min + 20s)});
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return store->stats().credentialFailures >= 1; }));
  EXPECT_EQ(1u, generation());
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(1), lastSigner());
  ASSERT_TRUE(store->stats().credentialSeconds);
  EXPECT_GT(*store->stats().credentialSeconds, 120u);
  // The source now says of the keys in use that they are about to end. They are used no more.
  endpoint.always({200, session(1, clock.utc() + 20s)});
  ASSERT_TRUE(poll([&] { return provider->credentials() == nullptr; }));
  EXPECT_EQ(0u, store->stats().credentialSeconds);
  auto sent = proxy.requests();
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, get());
  EXPECT_EQ(sent, proxy.requests());
  endpoint.always(renewed(2));
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(2), lastSigner());
}

TEST_F(S3RefreshTest, ShortLifetimesAreRefusedOrRenewedWithinASecond) {
  // Thirty seconds are the margin itself: nothing of them could be used.
  try {
    fetchFirst(renewed(1, 30s));
    ADD_FAILURE() << "accepted credentials with nothing usable";
  } catch (const ObjectStoreError& e) {
    EXPECT_EQ(Kind::RETRY_EXHAUSTED, e.kind());
    EXPECT_TRUE(std::string_view(e.what()).contains("expire within 30 seconds")) << e.what();
  }
  // A little more opens the store, and the next fetch follows at once, with no clock moved.
  open(renewed(1, 34s));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(1), lastSigner());
  // Ninety seconds leave a usable minute, the most that is still renewed at once.
  endpoint.always(renewed(2, 90s));
  ASSERT_TRUE(poll([&] { return generation() == 2; }, 6s));
  endpoint.always(renewed(3));
  ASSERT_TRUE(poll([&] { return generation() == 3; }, 6s));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(3), lastSigner());
  EXPECT_EQ(0u, store->stats().credentialFailures);
  // An hour is renewed in its own time.
  auto asked = endpoint.requests().size();
  std::this_thread::sleep_for(1200ms);
  EXPECT_EQ(asked, endpoint.requests().size());
}

TEST_F(S3RefreshTest, ARenewalAsTheSameRoleUnderAnotherSessionNameIsTakenAndAnotherRoleIsNot) {
  expectDrift("arn:aws:sts::123456789012:assumed-role/synthetic-role-b/three", "same");
}

// An IAM path may hold the words that mark an STS session. They mark none there: these are two roles.
TEST_F(S3RefreshTest, ARoleWhosePathLooksLikeASessionIsComparedWhole) {
  expectDrift("arn:aws:iam::123456789012:role/team:assumed-role/group/synthetic-role-b", "same",
              "arn:aws:iam::123456789012:role/team:assumed-role/group/synthetic-role");
}

TEST_F(S3RefreshTest, ARenewalForAnotherAccountEndsTheRenewal) {
  expectDrift("same", "210987654321");
}

TEST_F(S3RefreshTest, ARenewalThatNoLongerNamesItsRoleEndsTheRenewal) {
  expectDrift("", "same");
}

TEST_F(S3RefreshTest, ACancelledWaiterLeavesTheRefreshToTheOthers) {
  open();
  endpoint.next(renewed(2, 121min, true));
  clock.advance(61min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  std::stop_source stop;
  auto cancelled = getLater(stop.get_token());
  auto waiting = getLater();
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 2; }));
  stop.request_stop();
  EXPECT_EQ(Kind::CANCELLED, cancelled.get());
  EXPECT_EQ(1u, store->stats().credentialWaiters);
  EXPECT_EQ(1u, endpoint.held());
  endpoint.release();
  EXPECT_EQ(std::nullopt, waiting.get());
  EXPECT_EQ(signer(2), lastSigner());
  EXPECT_EQ(2u, endpoint.requests().size());
}

TEST_F(S3RefreshTest, ShutdownDoesNotWaitForAnEndpointThatStalls) {
  open();
  endpoint.always({.status = 200, .held = true});
  clock.advance(61min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  auto waiting = getLater();
  std::array<char, 6> page = {};
  auto range = read(page.data());
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 2; }));
  auto started = std::chrono::steady_clock::now();
  store->shutdown();
  EXPECT_LT(std::chrono::steady_clock::now() - started, 1s);
  EXPECT_EQ(Kind::CANCELLED, waiting.get());
  auto ended = range.get();
  ASSERT_TRUE(ended);
  try { std::rethrow_exception(ended); }
  catch (const ObjectStoreError& e) { EXPECT_EQ(Kind::CANCELLED, e.kind()) << e.what(); }
  EXPECT_EQ(0u, proxy.requests());
}

TEST_F(S3RefreshTest, AWallClockThatJumpsEndsCredentialsEarly) {
  clock.recheck = S3RefreshTuning{}.recheck;
  open();
  ASSERT_TRUE(store->stats().credentialSeconds);
  EXPECT_GT(*store->stats().credentialSeconds, 58u * 60);
  // The expiry is a wall-clock time. A clock that moved toward it leaves less, and the log says why.
  log.holdAt("the wall clock and the monotonic clock are 1200 s apart");
  clock.advanceUtc(20min);
  ASSERT_TRUE(poll([&] { return log.holding(); }, 4s));
  EXPECT_LT(*store->stats().credentialSeconds, 40u * 60);
  EXPECT_EQ(1u, endpoint.requests().size());
  // Past the renewal time by the wall clock alone, the renewal runs.
  endpoint.always(renewed(2, 120min));
  clock.advanceUtc(41min);
  log.release();
  ASSERT_TRUE(poll([&] { return generation() == 2; }, 4s));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(2), lastSigner());
}

TEST_F(S3RefreshTest, AWallClockThatStepsBackGivesNoMoreTime) {
  open();
  auto before = *store->stats().credentialSeconds;
  // The monotonic clock still counts from the time the credentials came, and it is the earlier one now.
  clock.advanceUtc(-20min);
  ASSERT_TRUE(poll([&] { return log.count("the wall clock and the monotonic clock are 1200 s apart") == 1; }));
  EXPECT_LE(*store->stats().credentialSeconds, before);
  EXPECT_EQ(1u, endpoint.requests().size());
  // The renewal comes when it was due, forty minutes short of it by the wall clock.
  endpoint.always(renewed(2, 120min));
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(2), lastSigner());
}

// An S3 error reply as AWS writes one. The reply to an expired token repeats the token.
std::string refusal(std::string_view code, std::string_view token = "synthetic-token-0") {
  return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Error><Code>" + std::string(code) +
      "</Code><Message>synthetic message</Message><Token-0>" + std::string(token) + "</Token-0>"
      "<RequestId>SYNTHETICREQUEST</RequestId><HostId>synthetic+host/id=</HostId></Error>";
}

// As much of an error reply as the store keeps. What follows that is not looked at.
constexpr size_t keptErrorBytes = 16 << 10;

// That reply with a token long enough to make it `size` bytes.
std::string refusalOf(std::string_view code, size_t size) {
  return refusal(code, std::string(size - refusal(code, "").size(), 'x'));
}

std::span<const std::byte> payload(std::string_view text) { return std::as_bytes(std::span(text)); }

TEST_F(S3RefreshTest, AnExpiredTokenReplyFetchesOnceAndSendsTheRequestAgain) {
  open();
  struct Case {
    unsigned status;
    const char* code;
    std::string body;
  };
  uint64_t current = 1;
  ASSERT_EQ(keptErrorBytes, refusalOf("TokenRefreshRequired", keptErrorBytes).size());
  // The reply as AWS writes it, with a long token. The same with one that fills the reply to the last byte
  // that is kept. A root tag that ends on another line, end tags with space in them, the one of Code too, and
  // fields that are skipped.
  for (const auto& [status, code, body] : {
           Case{403, "ExpiredToken", refusalOf("ExpiredToken", 8000)},
           Case{400, "TokenRefreshRequired", refusalOf("TokenRefreshRequired", keptErrorBytes)},
           Case{400, "ExpiredToken",
                "<Error\n><Code>ExpiredToken</Code\t><Message>a &amp; b &#x27;&#9;</Message ><Empty/></Error >\n"}}) {
    SCOPED_TRACE(code);
    endpoint.always(renewed((int)current + 1));
    proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, status, body);
    EXPECT_EQ(std::nullopt, get());
    auto trace = proxy.trace();
    ASSERT_EQ(2 * current, trace.size());
    EXPECT_EQ(signer((int)current), trace[trace.size() - 2].signer);
    EXPECT_EQ(status, trace[trace.size() - 2].injectedStatus);
    EXPECT_EQ(signer((int)current + 1), trace.back().signer);
    auto stats = store->stats();
    EXPECT_EQ(current, stats.authReplays);
    EXPECT_EQ(current, stats.credentialRejections);
    EXPECT_EQ(++current, stats.credentialFetches);
    EXPECT_EQ(current, generation());
    EXPECT_EQ(0u, stats.credentialWaiters);
  }
  EXPECT_EQ(4u, endpoint.requests().size());
  // Each rejection came after a request that S3 took, so no fetch was held back.
  EXPECT_EQ(3u, log.count("S3 rejected the credentials as expired; they are fetched again"));
  EXPECT_EQ(0u, log.count("the next fetch waits"));
  EXPECT_EQ(3u, log.count("S3 credentials (container): renewed after"));
}

TEST_F(S3RefreshTest, OtherRefusalsFetchNothingAndAreNotSentAgain) {
  open();
  endpoint.always(renewed(2));
  struct Case {
    unsigned status;
    std::string body;
  };
  std::string expired = "<Error><Code>ExpiredToken</Code>";
  size_t sent = 0;
  for (const auto& [status, body] : {
           Case{403, refusal("AccessDenied")}, Case{403, ""}, Case{403, refusal("SignatureDoesNotMatch")},
           Case{403, refusal("RequestTimeTooSkewed")}, Case{403, refusal("InvalidAccessKeyId")},
           Case{400, refusal("AuthorizationHeaderMalformed")},
           // A token that S3 does not know is no reason to ask the source, and the credentials have not changed.
           Case{400, refusal("InvalidToken")},
           // The code of an expired token in a reply that is not one whole Error document with one Code.
           Case{403, expired + "<Message>cut"}, Case{403, expired + "</Error>trailing"},
           Case{403, expired + "<Code>AccessDenied</Code></Error>"}, Case{403, "<Code>ExpiredToken</Code>"},
           Case{403, expired + "</Error>" + expired + "</Error>"},
           // One whose fields are not all closed, in order and by their own names, or hold what is no text.
           Case{403, expired + "<Message><b>cut</Message></Error>"}, Case{403, expired + "<Message>a</Massage></Error>"},
           Case{403, expired + "<Message>a & b</Message></Error>"}, Case{403, expired + "<Message a=1>text</Message></Error>"},
           Case{403, expired + "<Message><![CDATA[</Error>]]></Message></Error>"}, Case{403, expired + "<!-- --></Error>"},
           Case{403, "<Error><Code>Expired<b/>Token</Code></Error>"}, Case{403, "<Errors><Code>ExpiredToken</Code></Errors>"},
           // One with a reference that XML does not have without a DTD, or to what is no character, and one
           // behind a processing instruction that is not the XML declaration.
           Case{403, expired + "<Message>a&nbsp;b</Message></Error>"}, Case{403, expired + "<Message>a&#0;b</Message></Error>"},
           Case{403, "<?xml-stylesheet href=\"a\"?>" + expired + "</Error>"},
           // One that goes on past what is kept of a reply: by one byte of its own, and as a whole document that
           // is padded up to there and followed by another.
           Case{403, refusalOf("ExpiredToken", keptErrorBytes + 1)},
           Case{403, expired + "</Error>" + std::string(keptErrorBytes - expired.size() - 8, ' ') + expired + "</Error>"},
           // And in a whole one, under a status that does not refuse credentials.
           Case{409, refusal("ExpiredToken")}}) {
    SCOPED_TRACE(std::to_string(status) + ' ' + body);
    proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, status, body);
    EXPECT_EQ(Kind::CONFIGURATION, ask());
    EXPECT_EQ(++sent, proxy.requests());
  }
  // A HEAD is refused without a body, so without a code.
  proxy.next({.method = "HEAD"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  EXPECT_EQ(Kind::CONFIGURATION, failed([&] { store->probe("sample"); }));
  EXPECT_EQ(++sent, proxy.requests());
  // Keys that never change have nothing to fetch.
  S3ObjectStore fixed(options, s3FixedCredentials({"AKIDGEN4", "synthetic-secret-4", "synthetic-token-4"}));
  proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  EXPECT_EQ(Kind::CONFIGURATION, failed([&] { fixed.getWhole("sample", 16); }));
  EXPECT_EQ(++sent, proxy.requests());
  EXPECT_EQ(0u, fixed.stats().authReplays);

  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(1), lastSigner());
  auto stats = store->stats();
  EXPECT_EQ(0u, stats.authReplays);
  EXPECT_EQ(0u, stats.credentialRejections);
  EXPECT_EQ(1u, stats.credentialFetches);
  EXPECT_EQ(1u, endpoint.requests().size());
  EXPECT_EQ(0u, log.count("S3 rejected the credentials"));
}

// The reply to a request comes in after the credentials that signed it were replaced.
TEST_F(S3RefreshTest, ALateRejectionOfReplacedCredentialsFetchesNothing) {
  open();
  int current = 1;
  for (auto [status, code] : {std::pair{403u, "ExpiredToken"}, std::pair{400u, "InvalidToken"}}) {
    SCOPED_TRACE(code);
    proxy.next({.method = "GET"}, S3FaultProxy::DELAY, status, refusal(code));
    auto late = getLater();
    ASSERT_TRUE(poll([&] { return proxy.pausedRequests() == (size_t)current; }));
    endpoint.always(renewed(current + 1, 116min));
    clock.advance(56min);
    ASSERT_TRUE(poll([&] { return generation() == (uint64_t)current + 1; }));
    proxy.releaseDelayed();
    EXPECT_EQ(std::nullopt, late.get());
    auto trace = proxy.trace();
    ASSERT_EQ(2u * current, trace.size());
    EXPECT_EQ(signer(current), trace[trace.size() - 2].signer);
    EXPECT_EQ(status, trace[trace.size() - 2].injectedStatus);
    EXPECT_EQ(signer(current + 1), trace.back().signer);
    ++current;
    EXPECT_EQ(current - 1, (int)store->stats().authReplays);
  }
  // The replacement was not withdrawn, and the source was asked for the two renewals alone.
  std::this_thread::sleep_for(100ms);
  EXPECT_EQ(3u, generation());
  auto stats = store->stats();
  EXPECT_EQ(3u, stats.credentialFetches);
  EXPECT_EQ(0u, stats.credentialRejections);
  EXPECT_EQ(3u, endpoint.requests().size());
  EXPECT_EQ(0u, log.count("S3 rejected the credentials"));
}

TEST_F(S3RefreshTest, EveryRequestOfARejectedGenerationIsSentAgainAfterOneFetch) {
  open();
  for (int i = 0; i < 6; ++i) proxy.next({.ranged = false}, S3FaultProxy::DELAY, 403, refusal("ExpiredToken"));
  for (int i = 0; i < 2; ++i) proxy.next({.ranged = true}, S3FaultProxy::DELAY, 400, refusal("ExpiredToken"));
  std::vector<std::future<std::optional<Kind>>> readers;
  for (int reader = 0; reader < 6; ++reader) readers.push_back(getLater());
  std::array<std::array<char, 6>, 2> pages = {};
  // The ranged reads write into the pages. If the test leaves early, every request is ended before those go.
  // The store itself stays for the readers that still hold it, until TearDown.
  auto drain = scope_guard([&] {
    endpoint.release();
    proxy.releaseDelayed();
    store->shutdown();
  });
  std::vector<std::future<std::exception_ptr>> ranges;
  for (auto& page : pages) ranges.push_back(read(page.data()));
  ASSERT_TRUE(poll([&] { return proxy.pausedRequests() == 8; }));
  // The fetch that the first rejection asks for is held at the endpoint while the other seven come in.
  endpoint.always(renewed(2, 60min, true));
  proxy.releaseDelayed();
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 8; }));
  readers.push_back(getLater());  // A request that comes now waits with them.
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 9; }));
  // They wait for a round. Its fetch may not have reached the endpoint yet, and only a reply that is held
  // there can be released.
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  EXPECT_EQ(2u, endpoint.requests().size());
  EXPECT_EQ(8u, proxy.requests());
  EXPECT_EQ(nullptr, provider->credentials());
  endpoint.release();
  for (auto& reader : readers) EXPECT_EQ(std::nullopt, reader.get());
  for (auto& range : ranges) EXPECT_FALSE(range.get());
  for (auto& page : pages) EXPECT_EQ("cdefgh", std::string_view(page.data(), page.size()));
  auto stats = store->stats();
  EXPECT_EQ(2u, stats.credentialFetches);
  EXPECT_EQ(1u, stats.credentialRejections);
  EXPECT_EQ(8u, stats.authReplays);
  EXPECT_EQ(0u, stats.credentialWaiters);
  EXPECT_EQ(2u, endpoint.requests().size());
  auto trace = proxy.trace();
  ASSERT_EQ(17u, trace.size());
  for (size_t i = 0; i < trace.size(); ++i) EXPECT_EQ(signer(i < 8 ? 1 : 2), trace[i].signer) << i;
  EXPECT_EQ(1u, log.count("S3 rejected the credentials as expired"));
}

TEST_F(S3RefreshTest, ARejectedWriteWaitsNoLongerThanItsOwnDeadline) {
  options.uploadTimeout = 1s;
  open();
  endpoint.always(renewed(2, 60min, true));
  proxy.next({.method = "PUT"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  auto began = std::chrono::steady_clock::now();
  // S3 refused the write outright, so nothing of it may have applied: it ends as an error, not as unknown.
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, failed([&] { store->put("sample", payload("data"), ObjectStore::Condition::createOnly()); }));
  auto took = std::chrono::steady_clock::now() - began;
  EXPECT_GE(took, 900ms);
  EXPECT_LT(took, 4s);
  ASSERT_EQ(1u, failures.size());
  EXPECT_TRUE(failures.back().contains("request deadline expired while waiting for credentials")) << failures.back();
  EXPECT_EQ(1u, proxy.requests());
  EXPECT_EQ(1u, endpoint.held());
  // The fetch that it waited for serves whoever comes next.
  endpoint.release();
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(2), lastSigner());
  EXPECT_EQ(2u, endpoint.requests().size());
}

TEST_F(S3RefreshTest, WithOneAttemptARejectionEndsTheRequestAndStillRenews) {
  options.maxAttempts = 1;
  open();
  endpoint.always(renewed(2));
  proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, ask());
  EXPECT_TRUE(failures.back().contains("403 ExpiredToken: retry budget exhausted")) << failures.back();
  EXPECT_EQ(1u, proxy.requests());
  EXPECT_EQ(0u, store->stats().authReplays);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(2), lastSigner());
  EXPECT_EQ(2u, endpoint.requests().size());
  EXPECT_EQ(2u, proxy.requests());
}

TEST_F(S3RefreshTest, ARequestRejectedTwiceEndsAndTheNextFetchIsHeldBack) {
  open();
  // Each replacement has under a minute of use left, so that its own renewal is due within a second of it.
  for (int number = 2; number <= 4; ++number) endpoint.next(renewed(number, 80s));
  endpoint.always(renewed(5));
  for (int i = 0; i < 4; ++i) proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  auto began = std::chrono::steady_clock::now();
  EXPECT_EQ(Kind::CONFIGURATION, ask());
  EXPECT_TRUE(failures.back().contains("403 ExpiredToken: rejected again with renewed credentials")) << failures.back();
  auto trace = proxy.trace();
  ASSERT_EQ(2u, trace.size());
  EXPECT_EQ(signer(1), trace[0].signer);
  EXPECT_EQ(signer(2), trace[1].signer);
  EXPECT_EQ(1u, store->stats().authReplays);
  // The second keys are withdrawn as the first were. Nothing that S3 took lies between the two rejections, so
  // the source is not asked at once, and a request waits for that fetch: half a second at least. It is
  // rejected with the third keys, waits a second at least for the fourth, and is rejected with those.
  EXPECT_EQ(Kind::CONFIGURATION, ask());
  EXPECT_GE(std::chrono::steady_clock::now() - began, 1500ms);
  trace = proxy.trace();
  ASSERT_EQ(4u, trace.size());
  EXPECT_EQ(signer(3), trace[2].signer);
  EXPECT_EQ(signer(4), trace[3].signer);
  // The fourth rejection holds the fetch back by two seconds at least, which the short life of the keys
  // does not cut: with 1200 ms of them gone, the source has not been asked.
  ASSERT_TRUE(poll([&] { return log.count("as it did the ones before; the next fetch waits") == 3; }));
  EXPECT_EQ(4u, store->stats().credentialRejections);
  clock.advance(1200ms);
  std::this_thread::sleep_for(150ms);
  EXPECT_EQ(4u, endpoint.requests().size());
  EXPECT_EQ(nullptr, provider->credentials());
  clock.advance(3s);
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(5), lastSigner());
  EXPECT_EQ(5u, store->stats().credentialFetches);
  EXPECT_EQ(5u, endpoint.requests().size());
  EXPECT_EQ(2u, store->stats().authReplays);

  // That request was taken, which ends the run: the next rejection is fetched for at once.
  endpoint.always(renewed(6));
  proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(6), lastSigner());
  EXPECT_EQ(3u, log.count("the next fetch waits"));
  EXPECT_EQ(2u, log.count("S3 rejected the credentials as expired; they are fetched again"));
  EXPECT_EQ(3u, store->stats().authReplays);
}

// The source is failing, and its next fetch is seconds away, when S3 rejects the keys in use.
TEST_F(S3RefreshTest, ARejectionDoesNotGetPastAnOutageOfTheSource) {
  open();
  endpoint.always({503});
  clock.advance(56min);
  // Four fetches fail in a row, each within the 1, 2 and 4 seconds that the one before leaves. The fifth is
  // four seconds or more after the fourth.
  for (uint64_t failed = 1; failed <= 4; ++failed) {
    ASSERT_TRUE(poll([&] { return store->stats().credentialFailures == failed; }));
    if (failed < 4) clock.advance(1s * (1 << (failed - 1)));
  }
  auto asked = endpoint.requests().size();
  endpoint.always(renewed(2));
  proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  auto request = getLater();
  ASSERT_TRUE(poll([&] { return log.count("S3 rejected the credentials as expired; the next fetch waits") == 1; }));
  EXPECT_EQ(0u, log.count("they are fetched again"));
  std::this_thread::sleep_for(200ms);
  EXPECT_EQ(asked, endpoint.requests().size());
  EXPECT_EQ(1u, store->stats().credentialWaiters);
  EXPECT_EQ(1u, proxy.requests());
  clock.advance(8s);
  EXPECT_EQ(std::nullopt, request.get());
  EXPECT_EQ(signer(2), lastSigner());
  EXPECT_EQ(asked + 1, endpoint.requests().size());
  EXPECT_EQ(1u, store->stats().credentialRejections);
  EXPECT_EQ(1u, store->stats().authReplays);
}

// The worker has published credentials and has not yet ended the round whose fetch brought them. A request
// that signs with them and is rejected needs a fetch that starts after them, not the end of that round.
TEST_F(S3RefreshTest, ARejectionOfCredentialsWhoseRoundIsStillEndingWaitsForTheNextFetch) {
  open();
  endpoint.always({503});
  clock.advance(61min);
  ASSERT_TRUE(poll([&] { return log.count("expired without a replacement") == 1; }));
  // The recovery is logged after the second keys are published and before their round ends.
  log.holdAt("renewed after");
  endpoint.always(renewed(2));
  ASSERT_TRUE(poll([&] { return log.holding(); }));
  ASSERT_EQ(2u, generation());
  auto fetched = endpoint.requests().size();
  endpoint.always(renewed(3));
  proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  auto request = getLater();
  auto release = scope_guard([&] { log.release(); });  // Before `request` is destroyed, which waits for the worker.
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 1; }));
  EXPECT_EQ(1u, proxy.requests());
  EXPECT_EQ(fetched, endpoint.requests().size());
  log.release();
  EXPECT_EQ(std::nullopt, request.get());
  EXPECT_TRUE(failures.empty());
  auto trace = proxy.trace();
  ASSERT_EQ(2u, trace.size());
  EXPECT_EQ(signer(2), trace[0].signer);
  EXPECT_EQ(signer(3), trace[1].signer);
  EXPECT_EQ(fetched + 1, endpoint.requests().size());
  EXPECT_EQ(1u, store->stats().authReplays);
  EXPECT_EQ(1u, store->stats().credentialRejections);
}

// A fetch is already under way when S3 rejects the keys in use. The rejected request joins it.
TEST_F(S3RefreshTest, ARejectionDuringAFetchIsAnsweredByThatFetch) {
  open();
  // The fetch brings other keys: the request is sent again with them. They had replaced the rejected ones
  // before the worker looked, so there was nothing to withdraw, count or log.
  endpoint.always({200, session(2, clock.utc() + 176min), true});
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  auto replayed = getLater();
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 1; }));
  EXPECT_EQ(2u, endpoint.requests().size());
  endpoint.release();
  EXPECT_EQ(std::nullopt, replayed.get());
  auto trace = proxy.trace();
  ASSERT_EQ(2u, trace.size());
  EXPECT_EQ(signer(1), trace[0].signer);
  EXPECT_EQ(signer(2), trace[1].signer);
  EXPECT_EQ(1u, store->stats().authReplays);
  EXPECT_EQ(0u, store->stats().credentialRejections);
  EXPECT_EQ(0u, log.count("S3 rejected the credentials"));
  EXPECT_EQ(2u, endpoint.requests().size());

  // The fetch brings the rejected keys again, with a later expiry: that round has nothing for the request,
  // which ends without having been sent a second time.
  endpoint.always({200, session(2, clock.utc() + 300min), true});
  clock.advance(116min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  auto ended = getLater();
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 1; }));
  endpoint.always(renewed(3));
  endpoint.release();
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, ended.get());
  EXPECT_TRUE(failures.back().contains("S3 rejected the ones in use as expired")) << failures.back();
  EXPECT_EQ(3u, proxy.requests());
  EXPECT_EQ(2u, store->stats().authReplays);
  // The keys stay withdrawn until the source hands out others.
  ASSERT_TRUE(poll([&] { return generation() == 3; }));
  EXPECT_EQ(1u, store->stats().credentialRejections);
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(3), lastSigner());
}

// Generations count changes of the keys, not keys: a source that goes back to keys it handed out before
// starts a new one, and what S3 said of the old one does not apply to it.
TEST_F(S3RefreshTest, ASourceThatReturnsToEarlierKeysStartsANewGeneration) {
  open();
  endpoint.always({200, session(2, clock.utc() + 176min)});
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  endpoint.always({200, session(1, clock.utc() + 300min)});
  clock.advance(116min);
  ASSERT_TRUE(poll([&] { return generation() == 3; }));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(1), lastSigner());
  // A late rejection of the first generation, which had the same keys.
  provider->rejected(1);
  std::this_thread::sleep_for(50ms);
  EXPECT_EQ(3u, generation());
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(0u, store->stats().credentialRejections);
  EXPECT_EQ(3u, endpoint.requests().size());
}

// The reply that asked for the replay does not describe an end that comes before the replay is sent.
TEST_F(S3RefreshTest, AWriteCancelledBeforeItsReplayIsSentForgetsTheRejection) {
  open({}, true);
  endpoint.always(renewed(2));
  proxy.next({.method = "PUT", .attempt = 1}, S3FaultProxy::CLOSE_BEFORE_REPLY);
  proxy.next({.method = "PUT", .attempt = 2}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  gate->close(GatedCredentials::AFTER_A_REJECTION);
  std::stop_source stop;
  auto write = std::async(std::launch::async, [&] {
    return store->put("sample", payload("payload"), ObjectStore::Condition::createOnly(), stop.get_token());
  });
  // Before `write` is destroyed, which waits for the reactor.
  auto release = scope_guard([&] {
    stop.request_stop();
    gate->open();
  });
  // The reactor stands in the rejection. The cancellation is the first thing it finds when it goes on.
  ASSERT_TRUE(poll([&] { return gate->holdsTheReactor(); }));
  stop.request_stop();
  gate->open();
  auto written = write.get();
  EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, written.outcome);
  ASSERT_TRUE(written.firstAmbiguous && written.lastFailure) << written.diagnostic();
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, written.firstAmbiguous->kind);
  EXPECT_EQ(0u, written.firstAmbiguous->status);
  EXPECT_EQ(Kind::CANCELLED, written.lastFailure->kind);
  EXPECT_EQ(0u, written.lastFailure->status);
  EXPECT_EQ("", written.lastFailure->code);
  EXPECT_EQ("", written.lastFailure->ids);
  EXPECT_EQ(2u, proxy.requests());
}

TEST_F(S3RefreshTest, AnExpiredTokenAddsNoDoubtToAWriteAndRemovesNone) {
  open();
  endpoint.next(renewed(2));
  endpoint.always(renewed(3));
  auto put = [&](std::string_view key) { return store->put(key, payload("payload"), ObjectStore::Condition::createOnly()); };
  auto puts = [&](std::string_view key) {
    auto trace = proxy.trace();
    std::erase_if(trace, [&](const auto& request) { return request.method != "PUT" || !request.path.ends_with(key); });
    return trace;
  };
  auto condition = "<Error><Code>PreconditionFailed</Code></Error>";
  // Refused outright, then refused by its condition: the object was there before, and nothing is in doubt.
  proxy.next({.method = "PUT", .attempt = 1}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  proxy.next({.method = "PUT", .attempt = 2}, S3FaultProxy::RESPONSE, 412, condition);
  auto refused = put("plain");
  EXPECT_EQ(ObjectStore::Outcome::REFUSED, refused.outcome) << refused.diagnostic();
  EXPECT_FALSE(refused.firstAmbiguous);
  EXPECT_EQ(std::nullopt, get());  // S3 took a request of the second keys.

  // An attempt whose reply was lost, then the expired token, then the same refusal: the first attempt may be
  // what put the object there.
  proxy.next({.method = "PUT", .attempt = 1}, S3FaultProxy::CLOSE_BEFORE_REPLY);
  proxy.next({.method = "PUT", .attempt = 2}, S3FaultProxy::RESPONSE, 400, refusal("ExpiredToken"));
  proxy.next({.method = "PUT", .attempt = 3}, S3FaultProxy::RESPONSE, 412, condition);
  auto unknown = put("lost");
  EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, unknown.outcome);
  ASSERT_TRUE(unknown.firstAmbiguous && unknown.lastFailure) << unknown.diagnostic();
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, unknown.firstAmbiguous->kind);
  EXPECT_EQ(0u, unknown.firstAmbiguous->status);
  EXPECT_EQ(Kind::VERSION_CHANGED, unknown.lastFailure->kind);
  EXPECT_EQ(412u, unknown.lastFailure->status);
  EXPECT_EQ("PreconditionFailed", unknown.lastFailure->code);
  // Every attempt carried the same bytes, and the last one the third keys.
  auto sent = puts("lost");
  ASSERT_EQ(3u, sent.size());
  for (const auto& request : sent) {
    EXPECT_EQ(sent[0].bodyCrc, request.bodyCrc);
    EXPECT_EQ(7u, request.length);
  }
  EXPECT_EQ(signer(2), sent[1].signer);
  EXPECT_EQ(signer(3), sent[2].signer);
  EXPECT_EQ(2u, store->stats().authReplays);
  EXPECT_EQ(3u, store->stats().credentialFetches);
}

// The upload of one file as the writer makes it. A part is rejected first, and then the reply to Complete is
// lost, its replay is rejected, and the replay of that is told that the upload is gone.
TEST_F(S3RefreshTest, ALostCompleteThenAnExpiredTokenThenNoSuchUploadStillAllowsAFreshOutput) {
  options.uploadTimeout = 8s;
  open();
  endpoint.next(renewed(2));
  endpoint.always(renewed(3));
  auto tagged = S3FaultProxy::Headers{{"ETag", "\"part\""}};
  S3FaultProxy::Match complete{.method = "POST", .uploads = false, .attempt = 1};
  proxy.next({.method = "POST", .uploads = true}, S3FaultProxy::RESPONSE, 200,
             "<InitiateMultipartUploadResult><UploadId>upload-1</UploadId></InitiateMultipartUploadResult>");
  proxy.next({.method = "PUT", .partNumber = 1, .attempt = 1}, S3FaultProxy::RESPONSE, 400, refusal("ExpiredToken"));
  for (int part = 0; part < 3; ++part) proxy.next({.method = "PUT"}, S3FaultProxy::RESPONSE, 200, "", tagged);
  proxy.next(complete, S3FaultProxy::CLOSE_BEFORE_REPLY);
  complete.attempt = 2;
  proxy.next(complete, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  complete.attempt = 3;
  proxy.next(complete, S3FaultProxy::RESPONSE, 404, "<Error><Code>NoSuchUpload</Code></Error>");
  proxy.next({.method = "HEAD"}, S3FaultProxy::RESPONSE, 404);    // The proof read finds no object.
  proxy.next({.method = "DELETE"}, S3FaultProxy::RESPONSE, 204);  // The abort.
  std::string data = std::string(objectSinglePutBytes, 'a') + "second part";
  try {
    auto session = createObject(*store, "sample", UploadLane::BULK);
    bucket_test::appendUpload(session, data);
    session.seal();
    session.finish();
    ADD_FAILURE() << "expected an unknown outcome";
  } catch (const PublicationOutcomeUnknown& e) {
    std::string_view text = e.what();
    EXPECT_EQ(FileIOException::Retry::FRESH_OUTPUT, e.retry) << text;
    EXPECT_TRUE(text.contains("(last: configuration failure HTTP 404 NoSuchUpload)")) << text;
    EXPECT_TRUE(text.ends_with(" proof=absent")) << text;
    expectRedacted(text, endpoint);
  }
  auto trace = proxy.trace();
  auto sent = [&](std::string_view method, uint32_t part) {
    auto found = trace;
    std::erase_if(found, [&](const auto& request) {
      return request.method != method || request.partNumber != part || request.uploads || request.uploadId != "upload-1";
    });
    return found;
  };
  // The part went twice with the same bytes, under the first keys and then the second.
  auto parts = sent("PUT", 1);
  ASSERT_EQ(2u, parts.size());
  EXPECT_EQ(400u, parts[0].injectedStatus);
  EXPECT_EQ(parts[0].bodyCrc, parts[1].bodyCrc);
  EXPECT_EQ(parts[0].length, parts[1].length);
  EXPECT_GE(parts[0].length, ObjectStore::minPartBytes);
  EXPECT_EQ(signer(1), parts[0].signer);
  EXPECT_EQ(signer(2), parts[1].signer);
  // So did Complete, three times: twice under the second keys and once under the third.
  auto completes = sent("POST", 0);
  ASSERT_EQ(3u, completes.size());
  for (const auto& request : completes) EXPECT_EQ(completes[0].bodyCrc, request.bodyCrc);
  EXPECT_EQ(signer(2), completes[1].signer);
  EXPECT_EQ(signer(3), completes[2].signer);
  EXPECT_EQ(2u, store->stats().authReplays);
  EXPECT_EQ(3u, store->stats().credentialFetches);
  EXPECT_EQ(3u, endpoint.requests().size());
}

TEST_F(S3RefreshTest, AnExpiredTokenInsideACompleteReplyRemovesOnlyThatAttemptsDoubt) {
  open();
  endpoint.next(renewed(2));
  endpoint.next(renewed(3));
  endpoint.always(renewed(4));
  auto tagged = S3FaultProxy::Headers{{"ETag", "\"part\""}};
  struct Answer {
    S3FaultProxy::Fault fault;
    std::string body;
    unsigned status = 200;
  };
  auto complete = [&](std::string_view key, std::initializer_list<Answer> replies) {
    proxy.next({.method = "POST", .uploads = true}, S3FaultProxy::RESPONSE, 200,
               "<InitiateMultipartUploadResult><UploadId>upload-1</UploadId></InitiateMultipartUploadResult>");
    proxy.next({.method = "PUT", .partNumber = 1}, S3FaultProxy::RESPONSE, 200, "", tagged);
    size_t attempt = 0;
    for (const auto& [fault, body, status] : replies) {
      proxy.next({.method = "POST", .uploads = false, .attempt = ++attempt}, fault, fault == S3FaultProxy::RESPONSE ? status : 0, body);
    }
    auto upload = store->beginUpload(key);
    std::vector<ObjectStore::Part> parts = {store->putPart(upload, 1, payload("part"))};
    return store->completeUpload(upload, parts, {4, Crc64Nvme::digest(payload("part"))});
  };
  // The document refuses the attempt whose 200 carried it, and the replay applies: nothing is left in doubt.
  auto applied = complete("plain", {{S3FaultProxy::RESPONSE, refusal("ExpiredToken")},
      {S3FaultProxy::RESPONSE, "<CompleteMultipartUploadResult><ETag>\"whole\"</ETag></CompleteMultipartUploadResult>"}});
  EXPECT_EQ(ObjectStore::Outcome::APPLIED, applied.outcome) << applied.diagnostic();
  EXPECT_FALSE(applied.firstAmbiguous);
  EXPECT_EQ("\"whole\"", applied.version);
  EXPECT_EQ(signer(2), lastSigner());
  // After an attempt that went unanswered, the same document removes no doubt, and neither does the replay.
  auto unknown = complete("lost", {{S3FaultProxy::CLOSE_BEFORE_REPLY, ""}, {S3FaultProxy::RESPONSE, refusal("ExpiredToken")},
      {S3FaultProxy::RESPONSE, "<Error><Code>NoSuchUpload</Code></Error>"}});
  EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, unknown.outcome);
  ASSERT_TRUE(unknown.firstAmbiguous && unknown.lastFailure) << unknown.diagnostic();
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, unknown.firstAmbiguous->kind);
  EXPECT_EQ(0u, unknown.firstAmbiguous->status);
  EXPECT_EQ(" (last: configuration failure HTTP 200 NoSuchUpload)", unknown.diagnostic().substr(unknown.diagnostic().find(" (last")));
  EXPECT_EQ(signer(3), lastSigner());
  EXPECT_EQ(2u, store->stats().authReplays);
  // The document, and then a refusal by the condition: the mark that the 200 came with is gone, so nothing
  // of this upload can have applied.
  auto refused = complete("refused", {{S3FaultProxy::RESPONSE, refusal("ExpiredToken")},
      {S3FaultProxy::RESPONSE, "<Error><Code>PreconditionFailed</Code></Error>", 412}});
  EXPECT_EQ(ObjectStore::Outcome::REFUSED, refused.outcome) << refused.diagnostic();
  EXPECT_FALSE(refused.firstAmbiguous);
  EXPECT_EQ(signer(4), lastSigner());
  EXPECT_EQ(3u, store->stats().authReplays);
  // A 200 whose document is damaged inside a field, or is not XML that needs no DTD, refuses nothing: the
  // mark stays, the request is not sent again, and the source is not asked.
  auto sent = proxy.requests();
  auto field = [](std::string_view code, std::string_view message) {
    return "<Error><Code>" + std::string(code) + "</Code><Message>" + std::string(message) + "</Message></Error>";
  };
  auto whole = field("ExpiredToken", "text");
  int number = 0;
  for (const auto& document : {
           field("ExpiredToken", "<b>cut"), field("PreconditionFailed", "<b>cut"), field("AccessDenied", "<b>cut"),
           field("ExpiredToken", "a&#0;b"), field("ExpiredToken", "a&#xD800;b"), field("ExpiredToken", "a&#x110000;b"),
           field("ExpiredToken", "a&nbsp;b"), field("ExpiredToken", std::string_view("a\0b", 3)),
           "<?xml-stylesheet href=\"a\"?>" + whole, "<?xml version=\"1.0\" kind=\"other\"?>" + whole,
           "<?xml encoding=\"UTF-8\"?>" + whole, "<?xml version=\"2.0\"?>" + whole}) {
    SCOPED_TRACE(document);
    auto damaged = complete("damaged-" + std::to_string(++number), {{S3FaultProxy::RESPONSE, document}});
    EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, damaged.outcome);
    ASSERT_TRUE(damaged.firstAmbiguous && damaged.lastFailure) << damaged.diagnostic();
    EXPECT_EQ(Kind::DAMAGED, damaged.firstAmbiguous->kind);
    EXPECT_EQ(200u, damaged.firstAmbiguous->status);
    EXPECT_EQ(Kind::DAMAGED, damaged.lastFailure->kind);
    EXPECT_EQ(sent += 3, proxy.requests());
  }
  EXPECT_EQ(3u, store->stats().authReplays);
  EXPECT_EQ(3u, store->stats().credentialRejections);
  EXPECT_EQ(4u, endpoint.requests().size());
  EXPECT_EQ(4u, generation());
}

TEST_F(S3RefreshTest, KeysThatS3RejectedStayWithdrawnUntilTheSourceHandsOutOthers) {
  open();
  // The source repeats the keys that S3 has just rejected. That is no repair.
  proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, ask());
  EXPECT_TRUE(failures.back().contains("S3 rejected the ones in use as expired, and the last fetch produced no others")) << failures.back();
  EXPECT_EQ(1u, proxy.requests());
  EXPECT_EQ(nullptr, provider->credentials());
  auto stats = store->stats();
  EXPECT_EQ(0u, stats.credentialSeconds);
  EXPECT_EQ(1u, stats.credentialRejections);
  EXPECT_EQ(1u, stats.authReplays);
  EXPECT_GE(stats.credentialUnchanged, 1u);
  EXPECT_EQ(0u, stats.credentialFailures);
  // Nor is a later expiry for the same keys: two rounds on, at least one of which read it, they stay withdrawn.
  endpoint.always(renewed(1, 180min));
  ASSERT_TRUE(poll([&] { return store->stats().credentialUnchanged >= stats.credentialUnchanged + 2; }));
  EXPECT_EQ(nullptr, provider->credentials());
  EXPECT_EQ(0u, store->stats().credentialSeconds);
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, get());
  EXPECT_TRUE(failures.back().contains("the last fetch produced none to use")) << failures.back();
  // A source that refuses meanwhile is reported as that.
  endpoint.always({403});
  ASSERT_TRUE(poll([&] { return store->stats().credentialFailures >= 2; }));
  EXPECT_EQ(Kind::CONFIGURATION, get());
  EXPECT_EQ(1u, proxy.requests());
  // Other keys end it.
  endpoint.always(renewed(2));
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(2), lastSigner());
  EXPECT_EQ(1u, store->stats().credentialRejections);
  EXPECT_EQ(1u, log.count("S3 rejected the credentials as expired"));
  EXPECT_EQ(0u, log.count("expired without a replacement"));
}

TEST_F(S3RefreshTest, ARejectedRequestEndsAsTheFetchItWaitedForDid) {
  open();
  struct Case {
    unsigned status;
    Kind kind;
  };
  int current = 1;
  for (auto [status, kind] : {Case{503, Kind::RETRY_EXHAUSTED}, Case{403, Kind::CONFIGURATION}}) {
    SCOPED_TRACE(status);
    auto sent = proxy.requests();
    endpoint.always({status});
    proxy.next({.method = "GET"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
    EXPECT_EQ(kind, ask());
    EXPECT_TRUE(failures.back().contains("S3 rejected the ones in use as expired")) << failures.back();
    EXPECT_EQ(sent + 1, proxy.requests());  // The request was not sent again.
    EXPECT_EQ(nullptr, provider->credentials());
    // The store recovers by itself, and a request that S3 takes lets the next rejection fetch at once.
    endpoint.always(renewed(++current));
    ASSERT_TRUE(poll([&] { return generation() == (uint64_t)current; }));
    EXPECT_EQ(std::nullopt, get());
    EXPECT_EQ(signer(current), lastSigner());
  }
  EXPECT_EQ(2u, store->stats().authReplays);
  EXPECT_EQ(2u, store->stats().credentialRejections);
  EXPECT_EQ(0u, log.count("the next fetch waits"));
}

// A conditional write whose first reply, a 501, was cut short, whose retry met an expired token, and whose
// credentials were then not renewed. Neither reply is what ended it.
TEST_F(S3RefreshTest, ACut501BeforeARejectionIsNotWhatAFailedFetchReports) {
  open();
  auto script = [&] {
    endpoint.always({403});
    proxy.respond(501, "<Error><Code>NotImplemented</Code></Error>", {}, true);
    proxy.next({.method = "PUT"}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
  };
  script();
  EXPECT_EQ(" (first: retryable failure HTTP 501 Curl18) (last: configuration failure)",
            store->put("sample", {}, ObjectStore::Condition::createOnly()).diagnostic());
  EXPECT_EQ(2u, proxy.requests());

  endpoint.always(renewed(2));
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  EXPECT_EQ(std::nullopt, get());
  // The probe of a bucket's conditional writes reads the same result as undecided, not as a store without them.
  script();
  try {
    proveObjectConditions(*store, "sample");
    ADD_FAILURE() << "expected the probe to stay undecided";
  } catch (const ObjectStoreError& error) { EXPECT_EQ(Kind::RETRY_EXHAUSTED, error.kind()) << error.what(); }
  EXPECT_EQ(5u, proxy.requests());
}

struct Session {
  std::string access;
  std::string secret;
  std::string token;
  std::chrono::system_clock::time_point expiry; // The server's STS expiration.

  Endpoint::Reply reply(std::chrono::system_clock::time_point until) const {
    return {200, Endpoint::credentials(access, secret, token, until)};
  }
};

// A temporary session from the test server's own STS, asked with the root keys of the fixture. Empty when
// the server issues none.
std::optional<Session> mintSession(const S3Options& options, int durationSeconds) {
  auto runtime = s3::curlRuntime();
  auto easy = s3::easyHandle();
  std::string reply;
  auto user = bucket_test::env("AWS_ACCESS_KEY_ID") + ':' + bucket_test::env("AWS_SECRET_ACCESS_KEY");
  auto signature = "aws:amz:" + options.region + ":sts";
  auto form = "Action=AssumeRole&Version=2011-06-15&DurationSeconds=" + std::to_string(durationSeconds);
  auto receive = +[](char* data, size_t unit, size_t count, void* context) {
    ((std::string*)context)->append(data, unit * count);
    return unit * count;
  };
  curl_easy_setopt(easy.get(), CURLOPT_URL, (options.endpoint + '/').c_str());
  curl_easy_setopt(easy.get(), CURLOPT_PROXY, "");
  curl_easy_setopt(easy.get(), CURLOPT_AWS_SIGV4, signature.c_str());
  curl_easy_setopt(easy.get(), CURLOPT_USERPWD, user.c_str());
  curl_easy_setopt(easy.get(), CURLOPT_POSTFIELDS, form.c_str());
  curl_easy_setopt(easy.get(), CURLOPT_TIMEOUT, 10L);
  curl_easy_setopt(easy.get(), CURLOPT_WRITEFUNCTION, receive);
  curl_easy_setopt(easy.get(), CURLOPT_WRITEDATA, &reply);
  long status = 0;
  if (curl_easy_perform(easy.get()) != CURLE_OK) return {};
  curl_easy_getinfo(easy.get(), CURLINFO_RESPONSE_CODE, &status);
  auto field = [&](std::string_view name) {
    auto open = '<' + std::string(name) + '>';
    auto from = reply.find(open);
    if (from == reply.npos) return std::string();
    from += open.size();
    return reply.substr(from, reply.find("</", from) - from);
  };
  if (status != 200) return {};
  auto expiry = parseDateLiteralRange(field("Expiration"), TimeZone::utc());
  if (!expiry || expiry->range.lo <= 0 || expiry->range.lo >= 7'258'118'400'000) return {};
  Session session{field("AccessKeyId"), field("SecretAccessKey"), field("SessionToken"),
                  std::chrono::system_clock::time_point(std::chrono::milliseconds(expiry->range.lo))};
  if (session.access.empty() || session.secret.empty() || session.token.empty()) return {};
  return session;
}

// The S3 test server behind a proxy of its own, and sessions of that server for the endpoint to hand out one
// after the other. Skipped where no server issues sessions.
class S3SessionTest : public S3RefreshTest {
protected:
  S3Options server;
  std::vector<Session> sessions; // Sessions the parent minted and labelled in the proxy.
  std::unique_ptr<S3ObjectStore> origin;  // The bucket as the fixture's root keys see it, for checks and cleanup.
  std::unique_ptr<S3FaultProxy> wire; // Forwards to the real bucket under the client's own signature.
  std::string prefix = "credentials-test-" + newUuid() + '/'; // Passed to the child as its role.

  void SetUp() override {
    if (const char* role = TestProcess::role()) {
      prefix = role;
      ASSERT_TRUE(std::getenv("AWS_ACCESS_KEY_ID") == nullptr);
      ASSERT_TRUE(std::getenv("AWS_SECRET_ACCESS_KEY") == nullptr);
      ASSERT_TRUE(std::getenv("AWS_SESSION_TOKEN") == nullptr);
      return;
    }
    if (!bucket_test::versityConfigured() || !bucket_test::proxyOrigin()) GTEST_SKIP() << "no plain HTTP S3 test server";
    server = bucket_test::testS3Options();
    origin = std::make_unique<S3ObjectStore>(server);
    wire = std::make_unique<S3FaultProxy>(server.endpoint);
    for (int number = 1; number <= 5; ++number) {
      auto session = mintSession(server, number == 2 ? 1800 : 900);
      if (number == 1 && !session) GTEST_SKIP() << "the S3 test server issues no sessions (start it as rustfs)";
      ASSERT_TRUE(session.has_value()) << "STS failed after opening the first session";
      // The real access ids stay out of the trace: each session is traced under a label.
      wire->labelSigner(session->access, label(number));
      sessions.push_back(std::move(*session));
    }
    server.endpoint = wire->endpoint();
  }

  void TearDown() override {
    S3RefreshTest::TearDown();
    auto text = log.text();
    for (const auto& session : sessions) {
      for (const auto* secret : {&session.access, &session.secret, &session.token}) EXPECT_FALSE(text.contains(*secret));
    }
    if (origin && !sessions.empty()) bucket_test::clean(*origin, prefix);
  }

  static std::string label(int number) { return "session " + std::to_string(number); }

  // These tests use an expiry for the synthetic clock to cross.
  Endpoint::Reply handOut(int number, std::chrono::minutes life = 60min) const {
    const auto& session = sessions[number - 1];
    return session.reply(clock.utc() + life);
  }

  Endpoint::Reply actual(int number) const {
    const auto& session = sessions[number - 1];
    return session.reply(session.expiry);
  }

  std::shared_ptr<S3ObjectStore> openScripted(S3RefreshTuning tuning = {}) {
    provider = s3RefreshingCredentials(s3ContainerCredentials({.fullUri = endpoint.origin() + "/synthetic-path"}),
                                       std::move(tuning));
    return std::make_shared<S3ObjectStore>(server, provider);
  }

  std::shared_ptr<S3ObjectStore> openOnFirst() {
    endpoint.always(handOut(1));
    return openScripted(clock.tuning());
  }

  TestProcess startNodeChild(const std::filesystem::path& path) {
    endpoint.next(actual(1));
    endpoint.always(actual(2));
    return TestProcess(path, prefix, [this](std::vector<std::string>& environment) {
      std::erase_if(environment, [](std::string_view entry) {
        return entry.starts_with("AWS_ACCESS_KEY_ID=") || entry.starts_with("AWS_SECRET_ACCESS_KEY=") ||
            entry.starts_with("AWS_SESSION_TOKEN=") || entry.starts_with("AWS_CONTAINER_") ||
            entry.starts_with("LUXIR_TEST_S3_ENDPOINT=");
      });
      environment.push_back("AWS_CONTAINER_CREDENTIALS_FULL_URI=" + endpoint.origin() + "/synthetic-path");
      environment.push_back("LUXIR_TEST_S3_ENDPOINT=" + wire->endpoint());
    });
  }

  // S3 calls the token of the next request that `match` selects expired, and the endpoint has session `next`.
  void reject(S3FaultProxy::Match match, unsigned status, int next) {
    endpoint.always(handOut(next));
    wire->next(std::move(match), S3FaultProxy::RESPONSE, status, refusal("ExpiredToken"));
  }

  // The requests that the proxy answered itself, each with the request that repeated it: the same method,
  // target and bytes, signed with the next session, and sent on to the server.
  size_t expectRepeats(int firstSession = 1) {
    auto trace = wire->trace();
    size_t rejected = 0;
    for (size_t i = 0; i < trace.size(); ++i) {
      if (!trace[i].injectedStatus) continue;
      auto same = [&](const auto& other) {
        return other.method == trace[i].method && other.path == trace[i].path && other.uploadId == trace[i].uploadId &&
            other.partNumber == trace[i].partNumber;
      };
      auto repeat = std::find_if(trace.begin() + i + 1, trace.end(), same);
      EXPECT_EQ(label(firstSession + (int)rejected), trace[i].signer) << trace[i].method << ' ' << i;
      if (repeat == trace.end()) {
        ADD_FAILURE() << "no repeat of " << trace[i].method << ' ' << i;
        continue;
      }
      EXPECT_EQ(label(firstSession + (int)rejected + 1), repeat->signer) << trace[i].method << ' ' << i;
      EXPECT_EQ(trace[i].bodyCrc, repeat->bodyCrc) << trace[i].method << ' ' << i;
      EXPECT_EQ(trace[i].length, repeat->length) << trace[i].method << ' ' << i;
      EXPECT_EQ(0u, repeat->injectedStatus);
      EXPECT_NE(0u, repeat->upstreamStatus);
      ++rejected;
    }
    return rejected;
  }
};

TEST_F(S3SessionTest, AMultipartUploadCrossesARenewal) {
  auto store = openOnFirst();
  auto key = prefix + "object";
  std::string one(ObjectStore::minPartBytes, 'a');
  std::string two = "second part";
  auto upload = store->beginUpload(key);
  bool completed = false;
  auto cleanup = scope_guard([&] {
    try { if (!completed) origin->abortUpload(upload); } catch (...) {}
  });
  std::vector<ObjectStore::Part> parts = {store->putPart(upload, 1, payload(one))};

  endpoint.always(handOut(2, 116min));
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  parts.push_back(store->putPart(upload, 2, payload(two)));
  Crc64Nvme crc;
  crc.update(payload(one));
  crc.update(payload(two));
  auto result = store->completeUpload(upload, parts, {one.size() + two.size(), crc.value()});
  EXPECT_EQ(ObjectStore::Outcome::APPLIED, result.outcome) << result.diagnostic();
  completed = true;
  auto stored = store->probe(key);
  ASSERT_TRUE(stored);
  EXPECT_EQ(one.size() + two.size(), stored->size);

  // On the wire: the upload began and sent part one under the first session, and everything after the renewal
  // under the second. The exported root keys signed nothing for this store.
  auto trace = wire->trace();
  ASSERT_EQ(5u, trace.size());
  for (size_t i = 0; i < trace.size(); ++i) {
    EXPECT_EQ(label(i < 2 ? 1 : 2), trace[i].signer) << trace[i].method << ' ' << i;
    EXPECT_EQ(200u, trace[i].upstreamStatus) << trace[i].method << ' ' << i;
  }
  EXPECT_EQ(1u, trace[1].partNumber);
  EXPECT_EQ(2u, trace[2].partNumber);
  EXPECT_EQ("POST", trace[3].method);
  EXPECT_EQ(2u, store->stats().credentialFetches);
}

// The server itself judges each repeated request: the bytes of a part against its checksum, the completion
// against the whole object's, and the conditions of a write and of a read.
TEST_F(S3SessionTest, RejectedRequestsAreRepeatedAsTheyWere) {
  auto store = openOnFirst();
  auto key = prefix + "object";
  std::string one(ObjectStore::minPartBytes, 'a');
  std::string two = "second part";
  ObjectStore::Checksum whole = {one.size() + two.size(), Crc64Nvme::digest(payload(one + two))};
  auto upload = store->beginUpload(key);
  bool completed = false;
  auto cleanup = scope_guard([&] {
    try { if (!completed) origin->abortUpload(upload); } catch (...) {}
  });
  reject({.method = "PUT", .partNumber = 1}, 403, 2);
  std::vector<ObjectStore::Part> parts = {store->putPart(upload, 1, payload(one))};
  parts.push_back(store->putPart(upload, 2, payload(two)));
  reject({.method = "POST", .uploads = false}, 400, 3);
  auto result = store->completeUpload(upload, parts, whole);
  EXPECT_EQ(ObjectStore::Outcome::APPLIED, result.outcome) << result.diagnostic();
  completed = true;
  auto stored = origin->checksum(key);
  ASSERT_TRUE(stored);
  EXPECT_EQ(whole.size, stored->size);
  EXPECT_EQ(whole.crc64nvme, stored->crc64nvme);

  // A write that may only create the key. Repeated without its condition it would replace the object.
  reject({.method = "PUT"}, 403, 4);
  auto refused = store->put(key, payload("other"), ObjectStore::Condition::createOnly());
  EXPECT_EQ(ObjectStore::Outcome::REFUSED, refused.outcome) << refused.diagnostic();
  EXPECT_EQ(whole.size, origin->checksum(key).value().size);
  EXPECT_TRUE(store->probe(key));  // S3 takes a request of the fourth session.

  // A read of a version that the key does not hold. Repeated without its validator it would return bytes.
  reject({.method = "GET", .ranged = true}, 403, 5);
  std::array<char, 6> page = {};
  std::promise<std::exception_ptr> done;
  auto read = done.get_future();
  store->getRange({key, "\"0123456789abcdef0123456789abcdef\"", whole.size, {2, 6, page.data()}},
                  std::make_unique<Finish>(std::move(done)));
  auto error = read.get();
  ASSERT_TRUE(error);
  EXPECT_EQ(Kind::VERSION_CHANGED, failed([&] { std::rethrow_exception(error); }));

  EXPECT_EQ(4u, expectRepeats());
  auto stats = store->stats();
  EXPECT_EQ(4u, stats.authReplays);
  EXPECT_EQ(4u, stats.credentialRejections);
  EXPECT_EQ(5u, stats.credentialFetches);
  EXPECT_EQ(5u, endpoint.requests().size());
  EXPECT_EQ(0u, log.count("the next fetch waits"));
}

// A node that writes its index straight to the bucket has acknowledged rows when S3 calls its session
// expired, in the middle of the file that holds them. The flush goes through and the commit is durable.
TEST_F(S3SessionTest, ADirectWriterFlushesAcknowledgedRowsAcrossARejection) {
  if (!TestProcess::role()) {
    bucket_test::Temp scratch;
    auto child = startNodeChild(scratch.path);
    ASSERT_EQ('R', child.receive());
    wire->next({.method = "PUT", .partNumber = 1}, S3FaultProxy::RESPONSE, 403, refusal("ExpiredToken"));
    child.send('C');
    ASSERT_EQ(0, child.join());
    EXPECT_EQ(3u, endpoint.requests().size());
    EXPECT_EQ(1u, expectRepeats());
    auto trace = wire->trace();
    ASSERT_FALSE(trace.empty());
    EXPECT_EQ(label(2), trace.back().signer);
    for (const auto& request : trace) EXPECT_TRUE(request.signer == label(1) || request.signer == label(2)) << request.method;
    return;
  }

  auto config = bucket_test::directWriterConfig(TestProcess::path(), prefix, bucket_test::testS3Options().endpoint);
  config.store.options["s3"]["credentials"] = "container";
  config.index.max_ram_mb = 0;
  config.index.max_inverter_ram_mb = 256;
  {
    LuxirNode writer(config, LuxirNode::Mode::PULL);
    bucket_test::largeStoredSchema(writer);
    ASSERT_TRUE(bucket_test::add(writer, "first"));
    auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
    TestProcess::reply('R');
    ASSERT_EQ('C', TestProcess::command());
    ASSERT_TRUE(bucket_test::largeStoredBatch(writer, 0, 40, false, false).success);  // Acknowledged, in one multipart file.
    CollectionHelper::UpdateBuilder commit;
    auto result = CollectionHelper(writer).submit(commit.commit());
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_FALSE(index->isClosed());
    std::pmr::monotonic_buffer_resource arena;
    api::StatsResponse response;
    gatherStats(writer, {}, response, arena);
    ASSERT_TRUE(response.s3);
    EXPECT_EQ(1u, response.s3->auth_replays);
    EXPECT_EQ(1u, response.s3->credential_rejections);
    EXPECT_EQ(2u, response.s3->credential_fetches);
    ASSERT_TRUE(response.s3->credential_seconds);
    response.s3->credential_seconds = 0;
    EXPECT_TRUE(renderPrometheus(response).contains("luxir_s3_credential_seconds{role=\"storage\"} 0\n"));
  }
  auto readerConfig = bucket_test::readerConfig(bucket_test::writerConfig({}, prefix, true), true);
  readerConfig.store.options["s3"]["credentials"] = "container";
  LuxirNode reader(readerConfig, LuxirNode::Mode::PULL);
  EXPECT_EQ(41u, bucket_test::searchRows(reader).size());
}

TEST_F(S3SessionTest, BucketSyncOpensContainerCredentialsOnFirstTenant) {
  if (!TestProcess::role()) {
    bucket_test::Temp scratch;
    auto child = startNodeChild(scratch.path);
    ASSERT_EQ('R', child.receive());
    EXPECT_TRUE(endpoint.requests().empty());
    EXPECT_TRUE(wire->trace().empty());
    child.send('C');
    ASSERT_EQ(0, child.join());

    EXPECT_EQ(2u, endpoint.requests().size());
    auto trace = wire->trace();
    EXPECT_TRUE(std::ranges::any_of(trace, [&](const auto& request) {
      return request.signer == label(1) && request.method == "PUT" &&
          request.path.ends_with("/STATE") && request.upstreamStatus == 200;
    }));
    EXPECT_TRUE(std::ranges::any_of(trace, [&](const auto& request) {
      return request.signer == label(2) && request.method == "GET" && request.range && request.upstreamStatus == 206;
    }));
    for (const auto& request : trace) EXPECT_TRUE(request.signer == label(1) || request.signer == label(2)) << request.method;
    return;
  }

  auto config = bucket_test::writerConfig(TestProcess::path(), prefix, true);
  config.bucket_sync.options["credentials"] = "container";
  {
    LuxirNode writer(config, LuxirNode::Mode::PULL);
    std::pmr::monotonic_buffer_resource arena;
    api::StatsResponse response;
    gatherStats(writer, {}, response, arena);
    EXPECT_FALSE(response.s3);
    TestProcess::reply('R');
    ASSERT_EQ('C', TestProcess::command());
    ASSERT_TRUE(bucket_test::add(writer, "one"));
    ASSERT_TRUE(poll([&] { return writer.getBucketSyncer()->status().state == "in sync"; }));
  }
  LuxirNode reader(bucket_test::readerConfig(config, true), LuxirNode::Mode::PULL);
  const std::vector<std::pair<std::string, std::string>> expected{{"one", "stored one"}};
  EXPECT_EQ(expected, bucket_test::searchRows(reader));
}

TEST_F(S3SessionTest, ATokenForAnotherSessionDoesNotRetryOrRenew) {
  const auto& first = sessions[0];
  const auto& second = sessions[1];
  ASSERT_TRUE(first.token != second.token);
  endpoint.next(actual(1));
  ASSERT_EQ(std::nullopt, failed([&] { openScripted()->list(prefix, 0, {}); }));

  endpoint.next({200, Endpoint::credentials(first.access, first.secret, second.token, first.expiry)});
  endpoint.always(actual(2));
  auto asked = endpoint.requests().size();
  auto store = openScripted();
  auto before = store->stats();
  EXPECT_EQ(Kind::CONFIGURATION, failed([&] { store->list(prefix, 0, {}); }));
  ASSERT_FALSE(failures.empty());
  EXPECT_TRUE(failures.back().contains("S3 403 InvalidAccessKeyId"));
  auto after = store->stats();
  EXPECT_EQ(before.attempts + 1, after.attempts);
  EXPECT_EQ(1u, before.credentialFetches);
  EXPECT_EQ(before.credentialFetches, after.credentialFetches);
  EXPECT_EQ(before.retries, after.retries);
  EXPECT_EQ(before.credentialRejections, after.credentialRejections);
  EXPECT_EQ(before.authReplays, after.authReplays);
  EXPECT_EQ(asked + 1, endpoint.requests().size());

  auto trace = wire->trace();
  ASSERT_EQ(2u, trace.size());
  EXPECT_EQ(label(1), trace[0].signer);
  EXPECT_EQ(200u, trace[0].upstreamStatus);
  EXPECT_EQ(label(1), trace[1].signer);
  EXPECT_EQ(403u, trace[1].upstreamStatus);
  EXPECT_EQ("InvalidAccessKeyId", trace[1].upstreamCode);
  EXPECT_EQ(0u, trace[1].injectedStatus);
}

TEST_F(S3SessionTest, ARealSessionExpiryTriggersOneRenewal) {
  if (bucket_test::env("LUXIR_TEST_S3_REAL_EXPIRY") != "1") GTEST_SKIP() << "set LUXIR_TEST_S3_REAL_EXPIRY=1";

  // Let RustFS reach its actual expiry before the client's renewal and signing cutoff.
  const auto& first = sessions[0];
  endpoint.next(first.reply(std::chrono::system_clock::now() + 1h));
  endpoint.always(actual(2));
  auto store = openScripted();
  ASSERT_EQ(std::nullopt, failed([&] { store->list(prefix, 0, {}); }));
  std::this_thread::sleep_until(first.expiry + 3s);
  EXPECT_EQ(std::nullopt, failed([&] { store->list(prefix, 0, {}); }));

  auto trace = wire->trace();
  ASSERT_GE(trace.size(), 2u);
  EXPECT_EQ(label(1), trace[0].signer);
  EXPECT_EQ(200u, trace[0].upstreamStatus);
  EXPECT_EQ(label(1), trace[1].signer);
  EXPECT_EQ(400u, trace[1].upstreamStatus);
  EXPECT_EQ("ExpiredToken", trace[1].upstreamCode);
  EXPECT_EQ(0u, trace[1].injectedStatus);
  ASSERT_EQ(3u, trace.size());
  EXPECT_EQ(label(2), trace[2].signer);
  EXPECT_EQ(200u, trace[2].upstreamStatus);
  EXPECT_EQ(2u, endpoint.requests().size());
  auto stats = store->stats();
  EXPECT_EQ(2u, stats.credentialFetches);
  EXPECT_EQ(1u, stats.credentialRejections);
  EXPECT_EQ(1u, stats.authReplays);
}

} // namespace
} // namespace luxir::test
