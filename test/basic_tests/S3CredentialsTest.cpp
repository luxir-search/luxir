// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/StorageRegistry.h"
#include "luxir/store/object/Crc64Nvme.h"
#include "luxir/store/object/S3Curl.h"
#include "luxir/store/object/S3ObjectStore.h"
#include "luxir/util/log.h"
#include "luxir/util/luxir_util.h"
#include "spdlog/sinks/callback_sink.h"
#include "test/BucketTestUtils.h"
#include "test/CredentialEndpoint.h"
#include "test/S3FaultProxy.h"

#include <expected>
#include <fstream>
#include <future>
#include <gtest/gtest.h>

namespace luxir::test {
namespace {
using Kind = ObjectStoreError::Kind;
using Endpoint = CredentialEndpoint;
using bucket_test::poll;
using namespace std::chrono_literals;

// Values a failure text or a log line must never repeat: keys, tokens, a role name, an account and the
// endpoint's path.
constexpr std::string_view secrets[] = {"AKIDGEN", "synthetic-secret", "synthetic-token", "synthetic-bearer",
                                        "synthetic-role", "123456789012", "/synthetic-path"};

void expectRedacted(std::string_view text, const Endpoint& endpoint) {
  for (auto secret : secrets) EXPECT_FALSE(text.contains(secret)) << text;
  EXPECT_FALSE(text.contains(endpoint.origin().substr(7))) << text;
}

// Collects the default logger's lines. Declared before whatever logs from a worker, so it outlives the worker.
class CapturedLog {
  std::shared_ptr<spdlog::logger> previous = spdlog::default_logger();
  mutable std::mutex mutex;
  std::string lines;
public:
  CapturedLog() {
    auto sink = std::make_shared<spdlog::sinks::callback_sink_mt>([this](const spdlog::details::log_msg& line) {
      std::lock_guard lock(mutex);
      lines.append(line.payload.data(), line.payload.size()) += '\n';
    });
    spdlog::set_default_logger(std::make_shared<spdlog::logger>("captured", std::move(sink)));
  }
  ~CapturedLog() { spdlog::set_default_logger(previous); }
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

  S3RefreshTuning tuning() const {
    return {[ms = utcMs] { return std::chrono::system_clock::now() + std::chrono::milliseconds(ms->load()); },
            [ms = steadyMs] { return std::chrono::steady_clock::now() + std::chrono::milliseconds(ms->load()); }, 2ms};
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
  // attempt, after the round, which it hands on unchanged once the gate opens.
  enum Hold { NOWHERE, BEFORE_A_SAMPLE, WITH_THE_SECOND_SAMPLE };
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

TEST(S3CredentialsTest, TheOptionSelectsOneSource) {
  auto read = [](std::map<std::string, std::string> s3) {
    s3["bucket"] = "example-bucket";
    StorageOptions settings(ComponentOptions{{"s3", std::move(s3)}});
    return readS3Options(settings.reader("s3", "test")).credentials;
  };
  EXPECT_EQ(S3CredentialSource::ENV, read({}));
  EXPECT_EQ(S3CredentialSource::ENV, read({{"credentials", "env"}}));
  // The sources of later steps are not names yet, and nothing stands for a chain.
  for (auto value : {"imds", "web-identity", "default", "Container", ""}) {
    try {
      read({{"credentials", value}});
      ADD_FAILURE() << "accepted " << value;
    } catch (const std::exception& e) {
      EXPECT_TRUE(std::string_view(e.what()).contains("'credentials' must be env or container")) << e.what();
    }
  }
  // A source that hands out session tokens sends them in the clear only to this machine. Behind a bucket label
  // a loopback address is one no longer, so only path-style addressing of it will do.
  for (auto [endpoint, pathStyle] : {std::pair{"http://10.0.0.1:9000", "true"}, std::pair{"http://127.0.0.1:9000", "false"},
                                     std::pair{"http://localhost:9000", "false"}, std::pair{"http://s3.localhost:9000", "true"}}) {
    try {
      read({{"credentials", "container"}, {"endpoint", endpoint}, {"path-style", pathStyle}});
      ADD_FAILURE() << "accepted plain HTTP for renewable credentials at " << endpoint;
    } catch (const ObjectStoreError& e) {
      EXPECT_EQ(Kind::CONFIGURATION, e.kind());
      EXPECT_TRUE(std::string_view(e.what()).contains("need an HTTPS endpoint")) << e.what();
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

// The TLS test server stands in for a credentials endpoint whose certificate chains to no system root.
TEST(S3CredentialsTest, AnEndpointWithAnUntrustedCertificateIsRefusedBeforeAnyRequest) {
  auto server = bucket_test::testS3Options();
  if (!server.endpoint.starts_with("https://") || server.caFile.empty()) {
    GTEST_SKIP() << "needs a TLS fixture (tools/s3-test-server start DIR SERVER tls)";
  }
  // The handshake ends before any HTTP is sent: the server's log shows no request for this path.
  auto refused = fetch({.fullUri = server.endpoint + "/synthetic-path", .token = "synthetic-bearer"});
  ASSERT_FALSE(refused);
  EXPECT_EQ(Kind::CONFIGURATION, refused.error().kind());
  EXPECT_STREQ("S3 container credentials: TLS verification of the endpoint failed", refused.error().what());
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
    for (int generation = 1; generation <= 3; ++generation) {
      proxy.labelSigner("AKIDGEN" + std::to_string(generation), signer(generation));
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

  void TearDown() override {
    if (gate) gate->open();
    store.reset();
    provider.reset();
    for (const auto& failure : failures) expectRedacted(failure, endpoint);
    expectRedacted(log.text(), endpoint);
  }

  // One GET of a whole object, answered by the proxy. The kind it failed with, if it failed.
  std::optional<Kind> get(std::stop_token stop = {}) {
    proxy.next({.ranged = false}, S3FaultProxy::RESPONSE, 200, "body", {{"ETag", "\"tag\""}});
    try { store->getWhole("sample", 16, stop); }
    catch (const ObjectStoreError& e) {
      std::lock_guard lock(failureMutex);
      failures.emplace_back(e.what());
      return e.kind();
    }
    return {};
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

  // The generation that requests are signed with now. Zero when there is none.
  uint64_t generation() const {
    auto now = provider->credentials();
    return now ? now->generation : 0;
  }

  std::string lastSigner() const {
    auto trace = proxy.trace();
    return trace.empty() ? "no request" : trace.back().signer;
  }
};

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
  clock.advance(5s);
  ASSERT_TRUE(poll([&] { return store->stats().credentialFailures >= 2; }));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(1), lastSigner());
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
  EXPECT_EQ(signer(2), lastSigner());
  EXPECT_EQ(1u, log.count("S3 credentials (container): renewed after"));
  EXPECT_EQ(0u, log.count("expired"));

  // A second renewal, at its own time. The source may start to say whose credentials these are.
  auto failed = store->stats().credentialFailures;
  endpoint.always({200, named(session(3, clock.utc() + 116min), "arn:aws:iam::123456789012:role/synthetic-role", "123456789012")});
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return generation() == 3; }));
  EXPECT_EQ(std::nullopt, get());
  EXPECT_EQ(signer(3), lastSigner());
  EXPECT_EQ(failed, store->stats().credentialFailures);
  EXPECT_EQ(1u, log.count("S3 credentials (container): renewed after"));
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

TEST_F(S3RefreshTest, AnAbandonedReadIsNotEndedByAFailedRenewal) {
  open();
  endpoint.always({.status = 403, .held = true});
  clock.advance(61min);
  ASSERT_TRUE(poll([&] { return endpoint.held() == 1; }));
  std::stop_source stop;
  ReadContext stopped;
  stopped.stop = stop.get_token();
  ReadContext late;
  late.deadline = ReadContext::Clock::now() + 300ms;
  std::array<std::array<char, 6>, 3> pages = {};
  auto cancelled = read(pages[0].data(), &stopped);
  auto timedOut = read(pages[1].data(), &late);
  auto wanted = read(pages[2].data());
  ASSERT_TRUE(poll([&] { return store->stats().credentialWaiters == 3; }));
  // Their readers leave while the fetch is held. Nothing tells the store until the round ends.
  stop.request_stop();
  ASSERT_TRUE(poll([&] { return late.expired(); }));
  EXPECT_EQ(3u, store->stats().credentialWaiters);
  endpoint.release();
  // A reader that joined one of those fills late must not inherit the refusal: it is told the read was given
  // up, and reads again. The read that someone still waits for ends as the round did.
  auto abandoned = [](std::exception_ptr error) -> std::optional<bool> {
    try { std::rethrow_exception(error); }
    catch (const ReadAbandonedError& e) { return e.cancelled; }
    catch (...) { return {}; }
  };
  EXPECT_EQ(true, abandoned(cancelled.get()));
  EXPECT_EQ(false, abandoned(timedOut.get()));
  try { std::rethrow_exception(wanted.get()); }
  catch (const ObjectStoreError& e) { EXPECT_EQ(Kind::CONFIGURATION, e.kind()) << e.what(); }
  EXPECT_EQ(0u, proxy.requests());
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
  open();
  ASSERT_TRUE(store->stats().credentialSeconds);
  EXPECT_GT(*store->stats().credentialSeconds, 58u * 60);
  // The expiry is a wall-clock time. A clock that moved toward it leaves less, and the log says why.
  clock.advanceUtc(20min);
  ASSERT_TRUE(poll([&] { return log.count("the wall clock and the monotonic clock are 1200 s apart") == 1; }));
  EXPECT_LT(*store->stats().credentialSeconds, 40u * 60);
  EXPECT_EQ(1u, endpoint.requests().size());
  // Past the renewal time by the wall clock alone, the renewal runs.
  endpoint.always(renewed(2, 120min));
  clock.advanceUtc(36min);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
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

struct Session {
  std::string access;
  std::string secret;
  std::string token;
};

// A temporary session from the test server's own STS, asked with the root keys of the fixture. Empty when
// the server issues none.
std::optional<Session> mintSession(const S3Options& options) {
  auto runtime = s3::curlRuntime();
  auto easy = s3::easyHandle();
  std::string reply;
  auto user = bucket_test::env("AWS_ACCESS_KEY_ID") + ':' + bucket_test::env("AWS_SECRET_ACCESS_KEY");
  auto signature = "aws:amz:" + options.region + ":sts";
  auto receive = +[](char* data, size_t unit, size_t count, void* context) {
    ((std::string*)context)->append(data, unit * count);
    return unit * count;
  };
  curl_easy_setopt(easy.get(), CURLOPT_URL, (options.endpoint + '/').c_str());
  curl_easy_setopt(easy.get(), CURLOPT_PROXY, "");
  curl_easy_setopt(easy.get(), CURLOPT_AWS_SIGV4, signature.c_str());
  curl_easy_setopt(easy.get(), CURLOPT_USERPWD, user.c_str());
  curl_easy_setopt(easy.get(), CURLOPT_POSTFIELDS, "Action=AssumeRole&Version=2011-06-15&DurationSeconds=900");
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
  Session session = {field("AccessKeyId"), field("SecretAccessKey"), field("SessionToken")};
  if (status != 200 || session.access.empty() || session.secret.empty() || session.token.empty()) return {};
  return session;
}

TEST_F(S3RefreshTest, AMultipartUploadCrossesARenewalOnAServerWithSessions) {
  if (!bucket_test::versityConfigured() || !bucket_test::proxyOrigin()) GTEST_SKIP() << "no plain HTTP S3 test server";
  auto server = bucket_test::testS3Options();
  auto first = mintSession(server);
  auto second = mintSession(server);
  if (!first || !second) GTEST_SKIP() << "the S3 test server issues no sessions (start it as rustfs)";
  ASSERT_TRUE(first->access != second->access);  // Compared without printing either.
  S3ObjectStore origin(server);
  S3FaultProxy wire(server.endpoint);
  // The real access ids stay out of the trace: each session is traced under a label.
  wire.labelSigner(first->access, "first session");
  wire.labelSigner(second->access, "second session");
  server.endpoint = wire.endpoint();
  // The real sessions last fifteen minutes. The endpoint states the expiry that the test's clock will cross.
  endpoint.always({200, Endpoint::credentials(first->access, first->secret, first->token, clock.utc() + 60min)});
  provider = s3RefreshingCredentials(s3ContainerCredentials({.fullUri = endpoint.origin() + "/synthetic-path"}),
                                     clock.tuning());
  store = std::make_unique<S3ObjectStore>(server, provider);
  auto key = "credentials-test-" + newUuid() + "/object";
  std::string one(ObjectStore::minPartBytes, 'a');
  std::string two = "second part";
  auto bytes = [](std::string_view text) { return std::as_bytes(std::span(text)); };
  auto upload = store->beginUpload(key);
  bool completed = false;
  auto cleanup = scope_guard([&] {
    try { completed ? origin.remove(key) : origin.abortUpload(upload); } catch (...) {}
  });
  std::vector<ObjectStore::Part> parts = {store->putPart(upload, 1, bytes(one))};

  endpoint.always({200, Endpoint::credentials(second->access, second->secret, second->token, clock.utc() + 116min)});
  clock.advance(56min);
  ASSERT_TRUE(poll([&] { return generation() == 2; }));
  parts.push_back(store->putPart(upload, 2, bytes(two)));
  Crc64Nvme crc;
  crc.update(bytes(one));
  crc.update(bytes(two));
  auto result = store->completeUpload(upload, parts, {one.size() + two.size(), crc.value()});
  EXPECT_EQ(ObjectStore::Outcome::APPLIED, result.outcome) << result.diagnostic();
  completed = true;
  auto stored = store->probe(key);
  ASSERT_TRUE(stored);
  EXPECT_EQ(one.size() + two.size(), stored->size);

  // On the wire: the upload began and sent part one under the first session, and everything after the renewal
  // under the second. The exported root keys signed nothing for this store.
  auto trace = wire.trace();
  ASSERT_EQ(5u, trace.size());
  for (size_t i = 0; i < trace.size(); ++i) {
    EXPECT_EQ(i < 2 ? "first session" : "second session", trace[i].signer) << trace[i].method << ' ' << i;
    EXPECT_EQ(200u, trace[i].upstreamStatus) << trace[i].method << ' ' << i;
  }
  EXPECT_EQ(1u, trace[1].partNumber);
  EXPECT_EQ(2u, trace[2].partNumber);
  EXPECT_EQ("POST", trace[3].method);
  EXPECT_EQ(2u, store->stats().credentialFetches);
  for (const auto& secret : {first->access, first->secret, first->token, second->access, second->secret, second->token}) {
    EXPECT_FALSE(log.text().contains(secret));
  }
}

} // namespace
} // namespace luxir::test
