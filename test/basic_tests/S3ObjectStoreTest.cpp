// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/CacheTestUtils.h"
#include "test/BucketTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/ObjectQuery.h"
#include "test/S3FaultProxy.h"
#include "test/SignalGate.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScope.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/store/cache/CacheDirFactory.h"
#include "luxir/store/object/S3Curl.h"
#include "luxir/store/object/S3List.h"
#include "luxir/store/object/S3ObjectStore.h"
#include "luxir/store/object/Crc64Nvme.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/store/object/ObjectUpload.h"
#include "test/S3TestAccess.h"

#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <unistd.h>

namespace luxir::test {

namespace {
using Kind = ObjectStoreError::Kind;
using namespace std::chrono_literals;

constexpr std::string_view payload = "abcdefghijklmno";
constexpr std::string_view sample = "sample";
constexpr uint64_t offset = 2;
constexpr uint64_t length = 6;

class TestCredentials final : public S3CredentialProvider {
  Snapshot snapshot;
public:
  explicit TestCredentials(bool session = true)
      : snapshot(std::make_shared<const S3CredentialSnapshot>(S3CredentialSnapshot{
            {"test-access-marker", "test-secret-marker", session ? "test-session-marker" : ""}})) {}
  Snapshot credentials() const override { return snapshot; }
};

// Credentials that stop being available after a set number of reads.
class ExpiringCredentials final : public S3CredentialProvider {
  TestCredentials fixed;
public:
  mutable std::atomic<int> left = INT_MAX;
  Snapshot credentials() const override {
    if (left-- <= 0) throw std::runtime_error("expired");
    return fixed.credentials();
  }
};

class Finish final : public ObjectStore::Completion {
  std::move_only_function<void(std::exception_ptr)> action;
public:
  explicit Finish(std::move_only_function<void(std::exception_ptr)> action) : action(std::move(action)) {}
  void complete(std::exception_ptr error) noexcept override {
    auto invoke = std::move(action);
    delete this;
    invoke(std::move(error));
  }
};

std::future<std::exception_ptr> get(S3ObjectStore& store, std::string_view key, char* dest,
                                     std::string_view version = {}) {
  std::promise<std::exception_ptr> done;
  auto result = done.get_future();
  store.getRange({key, version, payload.size(), {offset, length, dest}},
      std::make_unique<Finish>([done = std::move(done)](std::exception_ptr e) mutable {
        done.set_value(std::move(e));
      }));
  return result;
}

void checkError(std::exception_ptr error, Kind expected) {
  ASSERT_TRUE(error);
  try {
    std::rethrow_exception(error);
  } catch (const ObjectStoreError& e) {
    EXPECT_EQ(expected, e.kind()) << e.what();
    for (auto secret : {"test-access-marker", "test-secret-marker", "test-session-marker",
                        "Authorization:", "x-amz-security-token:"}) {
      EXPECT_EQ(std::string_view::npos, std::string_view(e.what()).find(secret));
    }
  }
}

// The message of the configuration error that `open` throws. Empty when it returns.
std::string configurationError(auto&& open) {
  try { open(); }
  catch (const ObjectStoreError& e) {
    return (e.kind() == Kind::CONFIGURATION ? "" : "not a configuration error: ") + std::string(e.what());
  }
  return {};
}

S3Options protocolOptions(std::string endpoint) {
  S3Options options;
  options.endpoint = std::move(endpoint);
  options.bucket = "example-bucket";
  options.pathStyle = true;
  options.timeout = 1s;
  options.stallTimeout = 1s;
  options.connectTimeout = 60ms;
  options.maxAttempts = 3;
  options.retryBase = 10ms;
  options.throttleBase = 10ms;
  return options;
}

std::string env(const char* name) {
  auto value = std::getenv(name);
  return value ? value : "";
}

S3Options integrationOptions() {
  auto options = bucket_test::testS3Options();
  options.retryBase = 10ms;
  options.throttleBase = 10ms;
  return options;
}

class S3IntegrationTest : public ::testing::Test {
protected:
  S3Options options;
  std::string prefix = "luxir-" + newUuid() + '/';
  std::unique_ptr<S3ObjectStore> fixture;
  std::set<std::string> copied; // Immutable writer keys already uploaded during this test.

  void SetUp() override {
    options = integrationOptions();
    if (options.endpoint.empty() || options.bucket.empty() || env("AWS_ACCESS_KEY_ID").empty() ||
        env("AWS_SECRET_ACCESS_KEY").empty()) GTEST_SKIP() << "S3 fixture variables are unset";
    fixture = std::make_unique<S3ObjectStore>(options);
  }

  void TearDown() override {
    if (!fixture) return;
    try {
      std::optional<std::string> token;
      std::vector<std::string> keys;
      do {
        auto page = fixture->list(prefix, 0, token);
        for (auto& item : page.objects) keys.push_back(std::move(item.key));
        token = std::move(page.next);
      } while (token);
      for (const auto& key : keys) fixture->remove(key);
    } catch (const std::exception& e) { ADD_FAILURE() << "S3 fixture cleanup: " << e.what(); }
  }

  void put(std::string_view key, std::string_view bytes = payload) {
    auto object = prefix + std::string(key);
    auto current = fixture->probe(object);
    auto condition = current ? ObjectStore::Condition::match(current->version) : ObjectStore::Condition::createOnly();
    ASSERT_EQ(ObjectStore::Outcome::APPLIED, fixture->put(object, std::as_bytes(std::span(bytes)), condition).outcome);
  }

  void upload(DirectoryFactory& writer, const std::string& path = "") {
    constexpr auto root = StorageRoot::AUTHORITATIVE;
    auto dir = writer.directory(root, path);
    for (const auto& child : writer.children(root, path)) {
      auto key = path.empty() ? child.name : path + '/' + child.name;
      if (child.directory) upload(writer, key);
      else if (child.name == "STATE" || child.name == "CATALOG" || copied.insert(key).second) {
        auto bytes = dir->readAll(child.name);
        ASSERT_TRUE(bytes) << key;
        put(key, *bytes);
      }
    }
  }

  S3Options via(S3FaultProxy& proxy) const {
    auto result = options;
    result.endpoint = proxy.endpoint();
    return result;
  }
};

class S3VerifiedCopyTest : public S3IntegrationTest {
protected:
  static constexpr uint64_t width = 8 << 20;
  std::unique_ptr<S3FaultProxy> proxy;
  std::shared_ptr<S3ObjectStore> remote;
  std::shared_ptr<CacheStorage> cache;
  std::unique_ptr<CacheDirectory> sourceDir;
  bucket_test::Temp scratch;

  void SetUp() override {
    S3IntegrationTest::SetUp();
    if (IsSkipped()) return;
    if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
    proxy = std::make_unique<S3FaultProxy>(options.endpoint);
    auto config = via(*proxy);
    config.activeTransfers = 8;
    config.maxAttempts = 3;
    remote = std::make_shared<S3ObjectStore>(config);
    luxir::cache::CacheOptions cacheOptions;
    cacheOptions.capacityBytes = 1 << 20;
    cache = std::make_shared<CacheStorage>(cacheOptions, std::make_shared<StorageMemory>());
    sourceDir = std::make_unique<CacheDirectory>(
        std::make_shared<ObjectDirectory>(remote, prefix, ReadIdentity{}, ObjectDirFactory::defaultMaxWholeBytes), cache);
  }

  void TearDown() override {
    if (cache) {
      auto stats = cache->engine()->stats();
      EXPECT_EQ(0u, stats.fetches);
      EXPECT_EQ(0u, stats.fetchBytes);
      EXPECT_EQ(0u, stats.admissionFailures);
      EXPECT_EQ(0u, stats.residentBytes);
      EXPECT_EQ(0u, stats.files);
    }
    S3IntegrationTest::TearDown();
  }

  FileDescriptor uploadSource(std::string_view bytes) {
    put("source", bytes);
    return {"source", bytes.size(), XXH3_64bits(bytes.data(), bytes.size())};
  }

  auto releaseOnExit() {
    return scope_guard([transport = proxy.get(), held = true]() mutable {
      if (std::exchange(held, false)) transport->releaseDelayed();
    });
  }
};

TEST_F(S3VerifiedCopyTest, DelayedFirstRangeHoldsTheRingInOrder) {
  std::string bytes(4 * width + 7, 'r');
  for (uint64_t i = 0; i < bytes.size(); i += width) bytes[i] = '0' + (char)(i / width);
  auto expected = uploadSource(bytes);
  auto source = sourceDir->openSource(expected.name);
  ASSERT_TRUE(source);
  auto grant = Directory::copyGrant(*source, UINT64_MAX);
  EXPECT_EQ(File::NORMAL_WRITE_BUFFER + 4 * (width + source->shape().queuedBytes), grant);
  auto context = std::make_shared<ReadContext>();
  proxy->next({.method = "GET", .offset = 0}, S3FaultProxy::DELAY);
  FSDirectory dest(scratch.path / "files", scratch.path);
  CopyStats stats;
  auto result = std::async(std::launch::async, [&] { return dest.copyFile(source, expected, "copy", context, grant, stats); });
  auto release = releaseOnExit();
  ASSERT_TRUE(waitForCache([&] {
    return proxy->pausedRequests() == 1 && proxy->counts().gets >= 4 && proxy->inFlight() == 1;
  }));
  EXPECT_EQ(4u, proxy->counts().gets); // Three ranges returned with their slots still occupied.
  EXPECT_FALSE(dest.openFile("copy"));
  release.func();
  EXPECT_TRUE(result.get().matches(expected));
  EXPECT_EQ(std::optional(bytes), dest.readAll("copy"));
  EXPECT_EQ(5u, stats.ranges);
  EXPECT_EQ(bytes.size(), stats.readBytes);
  EXPECT_EQ(1u, stats.files);
  EXPECT_EQ(1u, proxy->counts().heads);
  EXPECT_EQ(0u, proxy->counts().lists);
  // The source counts what the copy asked of it in the copy's read context.
  EXPECT_EQ(stats.ranges, context->requests.load());
  EXPECT_EQ(bytes.size(), context->bytes.load());
  std::vector<uint64_t> offsets;
  for (const auto& request : proxy->trace()) {
    if (request.method != "GET") continue;
    ASSERT_TRUE(request.range);
    EXPECT_EQ(206u, request.upstreamStatus);
    EXPECT_EQ(std::min(width, bytes.size() - request.range->offset), request.range->length);
    offsets.push_back(request.range->offset);
  }
  std::ranges::sort(offsets);
  EXPECT_EQ((std::vector<uint64_t>{0, width, 2 * width, 3 * width, 4 * width}), offsets);
}

TEST_F(S3VerifiedCopyTest, StopAndDeadlineDrainTheAcceptedRead) {
  constexpr uint64_t narrow = 64 << 10;
  auto expected = uploadSource(std::string(narrow + 1, 'r'));
  auto source = sourceDir->openSource(expected.name);
  ASSERT_TRUE(source);
  auto grant = File::NORMAL_WRITE_BUFFER + narrow + source->shape().queuedBytes;
  for (bool stop : {true, false}) {
    SCOPED_TRACE(stop);
    auto context = std::make_shared<ReadContext>();
    std::stop_source cancel;
    if (stop) context->stop = cancel.get_token();
    else context->deadline = ReadContext::Clock::now() + 500ms;
    auto paused = proxy->pausedRequests();
    proxy->next({.method = "GET", .offset = 0}, S3FaultProxy::DELAY);
    RAMDir dest;
    CopyStats stats;
    auto result = std::async(std::launch::async, [&] { return dest.copyFile(source, expected, "copy", context, grant, stats); });
    auto release = releaseOnExit();
    ASSERT_TRUE(waitForCache([&] { return proxy->pausedRequests() > paused; }));
    if (stop) {
      cancel.request_stop();
      EXPECT_EQ(std::future_status::timeout, result.wait_for(25ms));
    } else {
      EXPECT_EQ(std::future_status::timeout, result.wait_until(context->deadline + 25ms));
    }
    release.func();
    try {
      result.get();
      ADD_FAILURE() << "expired copy succeeded";
    } catch (const ApiError& e) {
      EXPECT_EQ(stop ? "request_cancelled" : "deadline_exceeded", e.code);
    }
    EXPECT_FALSE(dest.openFile("copy"));
    EXPECT_EQ(0u, stats.files);
    EXPECT_EQ(1u, stats.ranges);
    EXPECT_EQ(narrow, stats.readBytes);
  }
}

TEST_F(S3VerifiedCopyTest, WriteFailureDrainsAndAReadFailureTakesPrecedenceOverDiskFull) {
  int full = ::open("/dev/full", O_WRONLY | O_CLOEXEC);
  if (full < 0) GTEST_SKIP() << "/dev/full is unavailable";
  auto closeFull = scope_guard([&] { ::close(full); });
  int readOnly = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
  ASSERT_GE(readOnly, 0);
  auto closeReadOnly = scope_guard([&] { ::close(readOnly); });
  auto expected = uploadSource(std::string(2 * width + 1, 'r'));
  auto source = sourceDir->openSource(expected.name);
  ASSERT_TRUE(source);
  auto grant = File::NORMAL_WRITE_BUFFER + 2 * (width + source->shape().queuedBytes);
  auto context = std::make_shared<ReadContext>();
  FSDirectory dest(scratch.path / "files", scratch.path, std::make_shared<FSDirectory::ParentSync>(), scratch.path / "tmp");
  for (auto [fd, failedRead] : {std::pair{full, false}, std::pair{full, true}, std::pair{readOnly, true}}) {
    SCOPED_TRACE(std::format("disk full {}, read failure {}", fd == full, failedRead));
    SignalGate writeFailed("copyWriteFailed");
    Signal::listen("fsFileOpened", [&](void*, void* name, void* openedFd) -> void* {
      if (*(std::string_view*)name == "copy") {
        EXPECT_GE(::dup2(fd, *(int*)openedFd), 0);
      }
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("fsFileOpened"); });
    auto paused = proxy->pausedRequests();
    auto gets = proxy->counts().gets;
    proxy->next({.method = "GET", .offset = width}, S3FaultProxy::DELAY, failedRead ? 412 : 0);
    CopyStats stats;
    auto result = std::async(std::launch::async, [&] { return dest.copyFile(source, expected, "copy", context, grant, stats); });
    auto release = releaseOnExit();
    ASSERT_TRUE(waitForCache([&] { return proxy->pausedRequests() > paused; }));
    ASSERT_TRUE(writeFailed.wait());
    EXPECT_EQ(std::future_status::timeout, result.wait_for(0s));
    release.func();
    try {
      result.get();
      ADD_FAILURE() << "copy with a write error succeeded";
    } catch (const FileSystemIOError& e) {
      EXPECT_FALSE(fd == full && failedRead);
      EXPECT_EQ(fd == full ? ENOSPC : EBADF, e.errorNumber);
    } catch (const StorageReadExpiredError&) {
      EXPECT_TRUE(fd == full && failedRead);
    }
    EXPECT_EQ(gets + 2, proxy->counts().gets);
    EXPECT_EQ(2u, stats.ranges);
    EXPECT_EQ((failedRead ? 1 : 2) * width, stats.readBytes);
    EXPECT_EQ(0u, stats.files);
    EXPECT_FALSE(dest.openFile("copy"));
    EXPECT_TRUE(std::filesystem::is_empty(scratch.path / "tmp"));
  }
}

TEST_F(S3VerifiedCopyTest, ValidationAndRetriesStayWithTheSource) {
  auto expected = uploadSource(payload);
  auto source = sourceDir->openSource(expected.name);
  ASSERT_TRUE(source);
  auto grant = Directory::copyGrant(*source, UINT64_MAX);
  auto context = std::make_shared<ReadContext>();
  RAMDir dest;
  CopyStats stats;
  auto copy = [&](std::string_view name) { return dest.copyFile(source, expected, name, context, grant, stats); };

  proxy->next(S3FaultProxy::CLOSE_IN_BODY);
  EXPECT_TRUE(copy("partial").matches(expected));
  EXPECT_EQ(2u, proxy->counts().gets);
  EXPECT_EQ(1u, remote->stats().retries);
  proxy->next(S3FaultProxy::RANGE_INTERVAL);
  try {
    copy("invalid");
    ADD_FAILURE() << "copy accepted an invalid Content-Range";
  } catch (const ObjectStoreError& e) {
    EXPECT_EQ(Kind::DAMAGED, e.kind());
  }
  EXPECT_EQ(3u, proxy->counts().gets);

  proxy->next(S3FaultProxy::UNAVAILABLE, 3);
  EXPECT_THROW(copy("exhausted"), ReadRetryExhaustedError);
  EXPECT_EQ(6u, proxy->counts().gets);
  EXPECT_EQ(3u, remote->stats().retries);
  put("source", "ABCDEFGHIJKLMNO");
  EXPECT_THROW(copy("replaced"), StorageReadExpiredError);
  EXPECT_EQ(7u, proxy->counts().gets);
  EXPECT_EQ(412u, proxy->trace().back().upstreamStatus);
  EXPECT_EQ(1u, proxy->counts().heads);
  for (auto name : {"invalid", "exhausted", "replaced"}) EXPECT_FALSE(dest.openFile(name));
  EXPECT_EQ(4u, stats.ranges);
  EXPECT_EQ(payload.size(), stats.readBytes);
  EXPECT_EQ(1u, stats.files);
  EXPECT_EQ(0u, stats.mismatches);
}

class S3NodeTest : public S3IntegrationTest, public ::testing::WithParamInterface<int> {};

TEST_P(S3NodeTest, ColdCountsQueryParityAndRefresh) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  LuxirConfig config;
  config.index.merge_factor = 100;
  LuxirNode writer(config, LuxirNode::Mode::PULL);
  CollectionHelper collection(writer);
  for (int i = 0; i < GetParam(); ++i) {
    ASSERT_TRUE(collection.index(flatdoc("id", std::to_string(i), "text_w", "needle thread"),
                                 UpdateMessage::COMMIT).success);
  }
  ASSERT_EQ((size_t)GetParam(), collection.durableSegmentCount());
  upload(writer.collections().storage());

  S3FaultProxy proxy(options.endpoint);
  LuxirConfig readerConfig;
  readerConfig.read_only = true;
  readerConfig.store.backend = "s3";
  readerConfig.store.layers = {"cache"};
  readerConfig.store.options["cache"]["bytes"] = "32MiB";
  readerConfig.store.options["s3"] = {{"endpoint", proxy.endpoint()}, {"region", options.region},
      {"bucket", options.bucket}, {"prefix", prefix}, {"path-style", "true"}};
  LuxirNode reader(readerConfig, LuxirNode::Mode::PULL);
  EXPECT_EQ(7u + GetParam(), proxy.requests());
  auto hits = objectQueryIds(reader);
  EXPECT_EQ(7u + GetParam(), proxy.requests());
  EXPECT_EQ((size_t)GetParam(), hits.size());
  EXPECT_EQ(objectQueryIds(writer), hits);
  EXPECT_EQ(objectQueryIds(writer, true), objectQueryIds(reader, true));

  ASSERT_TRUE(collection.index(flatdoc("id", "new", "text_w", "needle added"), UpdateMessage::COMMIT).success);
  upload(writer.collections().storage());
  EXPECT_EQ(hits, objectQueryIds(reader));
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  auto refreshed = objectQueryIds(reader);
  EXPECT_EQ(hits.size() + 1, refreshed.size());
  EXPECT_EQ(objectQueryIds(writer), refreshed);
}

INSTANTIATE_TEST_SUITE_P(Segments, S3NodeTest, ::testing::Values(1, 10));

TEST_F(S3IntegrationTest, EncodedKeysBoundedGetsProbesAndPages) {
  if (!options.pathStyle && options.endpoint.starts_with("https://")) { // Each request names the bucket in its host.
    EXPECT_EQ("https://" + options.bucket + '.' + options.endpoint.substr(8) + '/', fixture->nameSpace());
  }
  for (auto key : {"a b+%?#&", "b%25", "b\xc3\xa9", "c#", "d/file", "e/the rest"}) put(key);
  auto key = prefix + "a b+%?#&";
  auto full = fixture->getWhole(key, payload.size());
  ASSERT_TRUE(full);
  EXPECT_EQ(payload, full->bytes);
  auto probe = fixture->probe(key);
  ASSERT_TRUE(probe);
  EXPECT_EQ(payload.size(), probe->size);
  EXPECT_EQ(full->version, probe->version);
  EXPECT_FALSE(fixture->probe(prefix + "absent"));
  EXPECT_FALSE(fixture->getWhole(prefix + "absent", 100));
  EXPECT_THROW(fixture->getWhole(key, payload.size() - 1), ObjectStoreError);

  std::optional<std::string> token;
  std::vector<std::string> objects, groups;
  int pages = 0;
  do {
    auto page = S3TestAccess::list(*fixture, prefix, '/', token, 2);
    for (auto& entry : page.objects) objects.push_back(entry.key.substr(prefix.size()));
    for (auto& entry : page.prefixes) groups.push_back(entry.substr(prefix.size()));
    token = std::move(page.next);
    ASSERT_LT(++pages, 5);
  } while (token);
  EXPECT_EQ(3, pages);
  EXPECT_EQ((std::vector<std::string>({"a b+%?#&", "b%25", "b\xc3\xa9", "c#"})), objects);
  EXPECT_EQ((std::vector<std::string>({"d/", "e/"})), groups);
  std::array<char, length> bytes = {};
  EXPECT_FALSE(get(*fixture, key, bytes.data(), full->version).get());
  EXPECT_EQ(payload.substr(offset, length), std::string_view(bytes.data(), bytes.size()));
  put("a b+%?#&", "ABCDEFGHIJKLMNO");
  checkError(get(*fixture, key, bytes.data(), full->version).get(), Kind::VERSION_CHANGED);
}

TEST_F(S3IntegrationTest, RetriesProxyErrorsAndPartialBodiesButRejectsInvalidRanges) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  put(sample);
  auto key = prefix + std::string(sample);
  S3FaultProxy proxy(options.endpoint);
  S3ObjectStore store(via(proxy));
  std::array<char, length> bytes = {};
  for (auto fault : {S3FaultProxy::UNAVAILABLE, S3FaultProxy::THROTTLED, S3FaultProxy::TIMED_OUT,
                     S3FaultProxy::CLOSE_BEFORE_BODY, S3FaultProxy::CLOSE_IN_BODY, S3FaultProxy::DELAY}) {
    auto before = store.stats();
    if (fault == S3FaultProxy::DELAY) {
      proxy.next(fault, 1, 1ms);
    } else {
      proxy.next(fault);
    }
    EXPECT_FALSE(get(store, key, bytes.data()).get());
    EXPECT_EQ(payload.substr(offset, length), std::string_view(bytes.data(), bytes.size()));
    EXPECT_EQ(before.requests + 1, store.stats().requests);
    EXPECT_EQ(before.attempts + (fault == S3FaultProxy::DELAY ? 1 : 2), store.stats().attempts);
    EXPECT_EQ(before.retries + (fault == S3FaultProxy::DELAY ? 0 : 1), store.stats().retries);
  }

  for (auto fault : {S3FaultProxy::RANGE_INTERVAL, S3FaultProxy::RANGE_TOTAL}) {
    auto requests = proxy.requests();
    bytes.fill('!');
    proxy.next(fault);
    checkError(get(store, key, bytes.data()).get(), Kind::DAMAGED);
    EXPECT_EQ(std::string_view("!!!!!!"), std::string_view(bytes.data(), bytes.size()));
    EXPECT_EQ(requests + 1, proxy.requests());
  }
  for (const auto& request : proxy.trace()) {
    ASSERT_TRUE(request.range);
    EXPECT_EQ(offset, request.range->offset);
    EXPECT_EQ(length, request.range->length);
  }
}

TEST_F(S3IntegrationTest, ReusedConnectionCanCloseBeforeAnyResponse) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  put(sample);
  auto key = prefix + std::string(sample);
  S3FaultProxy proxy(options.endpoint);
  auto options = via(proxy);
  options.maxAttempts = 1;
  S3ObjectStore store(options);
  std::array<char, length> bytes = {};
  ASSERT_FALSE(get(store, key, bytes.data()).get());
  proxy.next(S3FaultProxy::CLOSE_BEFORE_REPLY);
  EXPECT_FALSE(get(store, key, bytes.data()).get());
  EXPECT_EQ(2u, proxy.connections());
  EXPECT_EQ(2u, store.stats().requests);
  EXPECT_EQ(2u, store.stats().attempts);
  EXPECT_EQ(0u, store.stats().retries);
  EXPECT_EQ(0u, store.stats().backoffs);
}

TEST_F(S3IntegrationTest, QueuesExcessWorkAndRunsManyTransfersConcurrently) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  put(sample);
  auto key = prefix + std::string(sample);
  for (uint32_t slots : {2, 24}) {
    constexpr size_t reads = 32;
    S3FaultProxy proxy(options.endpoint);
    auto limited = via(proxy);
    limited.activeTransfers = slots;
    S3ObjectStore store(limited);
    proxy.next(S3FaultProxy::DELAY, slots, 5s);
    std::array<std::array<char, length>, reads> bytes = {};
    std::vector<std::future<std::exception_ptr>> results;
    for (auto& buffer : bytes) results.push_back(get(store, key, buffer.data()));
    bool saturated = waitForCache([&] { return proxy.inFlight() >= slots; });
    EXPECT_TRUE(saturated);
    EXPECT_EQ(slots, proxy.requests());
    EXPECT_EQ(slots, store.stats().attempts);
    proxy.releaseDelayed();
    for (auto& result : results) EXPECT_FALSE(result.get());
    for (auto& buffer : bytes) EXPECT_EQ(payload.substr(offset, length), std::string_view(buffer.data(), buffer.size()));
    EXPECT_EQ(reads, store.stats().requests);
    EXPECT_EQ(reads, store.stats().attempts);
    EXPECT_EQ(slots, proxy.connections());
  }
}

TEST_F(S3IntegrationTest, OneColdFileFillsEveryReadSlot) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  constexpr uint32_t slots = 20;  // Above the 16 per file this used to be.
  std::string bytes((slots + 4) << 20, 'x');
  for (size_t at = 0; at < bytes.size(); at += 4096) bytes[at] = (char)('a' + at / 4096 % 26);
  put("column", bytes);
  S3FaultProxy proxy(options.endpoint);
  auto limited = via(proxy);
  limited.activeTransfers = slots;
  auto store = std::make_shared<S3ObjectStore>(limited);
  EXPECT_EQ(slots, store->rangeShape().concurrency);
  CacheDirFactory cache(std::make_unique<ObjectDirFactory>(store, "s3", "test", prefix), 64 << 20);
  auto file = cache.directory(StorageRoot::AUTHORITATIVE, "")->openFile("column");
  proxy.next(S3FaultProxy::DELAY, slots, 5s);
  ReadScope scope(ReadRole::OPERATION, {});
  ReadRound round(scope);
  auto slot = round.require(ReadPart::wholeFile(*file, PartKind::DOCS).whole());
  round.submit();
  EXPECT_TRUE(waitForCache([&] { return proxy.inFlight() >= slots; }));
  std::this_thread::sleep_for(20ms);
  EXPECT_EQ(slots, proxy.inFlight());
  proxy.releaseDelayed();
  round.wait();
  ASSERT_TRUE(round.ok(slot));
  EXPECT_TRUE(bytes == std::string_view(scope.pin(ReadPart::wholeFile(*file, PartKind::DOCS).whole())));
}

TEST_F(S3IntegrationTest, AuthenticationFailureRedactsCredentials) {
  S3ObjectStore bad(options, std::make_shared<TestCredentials>(false));
  auto key = prefix + "secret-check";
  std::array<char, length> bytes = {};
  auto error = get(bad, key, bytes.data()).get();
  checkError(error, Kind::CONFIGURATION);
  ASSERT_TRUE(error);
  try { std::rethrow_exception(error); }
  catch (const ObjectStoreError& e) {
    EXPECT_NE(std::string_view::npos, std::string_view(e.what()).find(options.bucket));
    EXPECT_NE(std::string_view::npos, std::string_view(e.what()).find(key));
  }
}

TEST_F(S3IntegrationTest, CaFileDecidesTrustUpToItsSizeLimit) {
  auto other = env("LUXIR_TEST_S3_OTHER_CA_FILE"); // A valid root that did not sign the server.
  if (!options.endpoint.starts_with("https://") || options.caFile.empty() || other.empty()) {
    GTEST_SKIP() << "needs a TLS fixture (tools/s3-test-server start DIR SERVER tls)";
  }
  put("trusted"); // The fixture's CA file verifies the server.
  auto probe = [&](const std::string& file) {
    auto changed = options;
    changed.caFile = file;
    return configurationError([&] { S3ObjectStore(changed).probe(prefix + "trusted"); });
  };
  EXPECT_EQ("S3 TLS verification failed (ca-file " + other + ") (bucket " + options.bucket + ", key " + prefix + "trusted)",
            probe(other));

  // Blank lines pad the fixture's bundle to the limit, which curl still takes, and then one byte past it.
  bucket_test::Temp scratch;
  std::filesystem::create_directories(scratch.path);
  auto padded = (scratch.path / "padded.pem").string();
  std::ifstream in(options.caFile);
  std::string pem((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  pem.resize(s3::caFileMaxBytes, '\n');
  std::ofstream(padded) << pem;
  EXPECT_EQ("", probe(padded));
  std::ofstream(padded, std::ios::app) << '\n';
  EXPECT_EQ("S3 TLS trust store cannot be loaded (ca-file " + padded + ')', probe(padded));
}

TEST(S3ObjectStoreTest, AddressingAndCaFileAreCheckedBeforeAnyRequest) {
  auto open = [](std::string endpoint, bool pathStyle) {
    auto options = protocolOptions(std::move(endpoint));
    options.bucket = "dotted.bucket";
    options.pathStyle = pathStyle;
    return S3ObjectStore(options, std::make_shared<TestCredentials>()).nameSpace();
  };
  auto read = [](std::map<std::string, std::string> s3) {
    StorageOptions settings(ComponentOptions{{"s3", std::move(s3)}});
    readS3Options(settings.reader("s3", "test"));
  };
  std::string dots = "Virtual-hosted HTTPS requires a bucket name without dots";
  for (auto endpoint : {"", "https://s3.example.test"}) { // The implicit AWS endpoint, then an explicit one.
    EXPECT_TRUE(configurationError([&] { open(endpoint, false); }).contains(dots)) << endpoint;
  }
  EXPECT_TRUE(configurationError([&] { read({{"bucket", "dotted.bucket"}}); }).contains(dots));
  // A prefix leaves room under the S3 key limit for /t/TENANT/i/INCARNATION/ and a 255-byte file name.
  EXPECT_NO_THROW(read({{"bucket", "plain"}, {"prefix", std::string(496, 'p')}}));
  EXPECT_NO_THROW(read({{"bucket", "plain"}, {"prefix", std::string(496, 'p') + '/'}}));
  EXPECT_THROW(read({{"bucket", "plain"}, {"prefix", std::string(497, 'p')}}), ParamError);
  // Neither the host nor the signed path changes to make a dotted bucket work.
  EXPECT_EQ("https://s3.example.test/dotted.bucket/", open("https://s3.example.test", true));
  EXPECT_EQ("http://dotted.bucket.s3.example.test/", open("http://s3.example.test", false));

  bucket_test::Temp scratch;
  std::filesystem::create_directories(scratch.path);
  auto missing = (scratch.path / "missing.pem").string(), empty = (scratch.path / "empty.pem").string();
  auto encrypted = (scratch.path / "encrypted.pem").string();
  std::ofstream(empty) << "no certificate\n";
  // A block that needs a pass phrase is refused without asking for one.
  std::ofstream(encrypted) << "-----BEGIN CERTIFICATE-----\nProc-Type: 4,ENCRYPTED\n"
      "DEK-Info: AES-256-CBC,00112233445566778899AABBCCDDEEFF\n\nAAAAAAAAAAAAAAAAAAAAAA==\n-----END CERTIFICATE-----\n";
  for (const auto& file : {missing, empty, encrypted, scratch.path.string()}) {
    for (auto endpoint : {"https://s3.example.test", "http://s3.example.test"}) { // Checked even where TLS is unused.
      EXPECT_EQ("S3 TLS trust store cannot be loaded (ca-file " + file + ')',
                configurationError([&] { read({{"bucket", "plain"}, {"endpoint", endpoint}, {"ca-file", file}}); }));
    }
  }
}

TEST(S3ObjectStoreTest, RefusedAndUnansweredConnectionsHaveOneRetryBudget) {
  namespace net = boost::asio;
  net::io_context io;
  net::ip::tcp::acceptor refused(io);
  refused.open(net::ip::tcp::v4());
  refused.bind({net::ip::address_v4::loopback(), 0});
  S3FaultProxy proxy;
  proxy.dropConnections(1);
  proxy.next(S3FaultProxy::DELAY, 1, 5s);
  auto creds = std::make_shared<TestCredentials>();
  std::array<char, length> bytes = {};
  auto options = protocolOptions("http://127.0.0.1:" + std::to_string(refused.local_endpoint().port()));
  S3ObjectStore refusedStore(options, creds);
  checkError(get(refusedStore, sample, bytes.data()).get(), Kind::RETRY_EXHAUSTED);
  EXPECT_EQ(1u, refusedStore.stats().requests);
  EXPECT_EQ(3u, refusedStore.stats().attempts);
  EXPECT_EQ(2u, refusedStore.stats().retries);

  options.endpoint = proxy.endpoint();
  options.timeout = 4s;
  options.maxAttempts = 2;
  S3ObjectStore stalled(options, creds);
  checkError(get(stalled, sample, bytes.data()).get(), Kind::RETRY_EXHAUSTED);
  EXPECT_EQ(1u, stalled.stats().requests);
  EXPECT_EQ(2u, stalled.stats().attempts);
  EXPECT_EQ(1u, stalled.stats().retries);
}

TEST(S3ObjectStoreTest, QueueTimeSpendsTheRequestDeadline) {
  constexpr size_t requests = 24;
  S3FaultProxy proxy;
  proxy.next(S3FaultProxy::DELAY, requests, 5s);
  auto options = protocolOptions(proxy.endpoint());
  options.activeTransfers = 1;
  options.timeout = 150ms;
  S3ObjectStore store(options, std::make_shared<TestCredentials>());
  std::array<std::array<char, length>, requests> bytes = {};
  std::vector<std::future<std::exception_ptr>> pending;
  for (auto& buffer : bytes) pending.push_back(get(store, sample, buffer.data()));
  for (auto& result : pending) checkError(result.get(), Kind::RETRY_EXHAUSTED);
  EXPECT_EQ(requests, store.stats().requests);
  EXPECT_LT(store.stats().attempts, requests);
}

// One transfer slot, held by a GET of "busy" until released; every other request answers 404 at once.
struct OneSlotStore {
  std::vector<std::array<char, length>> buffers = std::vector<std::array<char, length>>(8);
  size_t used = 0;
  S3FaultProxy proxy;
  std::unique_ptr<S3ObjectStore> store;
  OneSlotStore() {
    proxy.next({.method = "GET", .path = "/example-bucket/busy"}, S3FaultProxy::DELAY, 404, "<Error><Code>NoSuchKey</Code></Error>");
    auto options = protocolOptions(proxy.endpoint());
    options.activeTransfers = 1;
    options.timeout = 10s;
    store = std::make_unique<S3ObjectStore>(options, std::make_shared<TestCredentials>());
  }
  std::future<std::exception_ptr> read(std::string_view key, bool advisory, bool metadata,
                                       const ReadContext* context = nullptr) {
    if (key != "busy") proxy.next({.method = "GET", .path = "/example-bucket/" + std::string(key)}, S3FaultProxy::RESPONSE, 404,
                                  "<Error><Code>NoSuchKey</Code></Error>");
    std::promise<std::exception_ptr> done;
    auto result = done.get_future();
    store->getRange({key, {}, payload.size(), {offset, length, buffers.at(used++).data(), advisory, metadata, context}},
        std::make_unique<Finish>([done = std::move(done)](std::exception_ptr e) mutable { done.set_value(std::move(e)); }));
    return result;
  }
  const char* dest(size_t i) { return buffers.at(i).data(); }
  std::vector<std::string> served() const {  // Paths in the order requests reached the bucket.
    std::vector<std::string> paths;
    for (const auto& request : proxy.trace()) paths.push_back(request.method + " " + request.path.substr(request.path.rfind('/') + 1));
    return paths;
  }
};

TEST(S3ObjectStoreTest, WaitingReadsGoAfterControlRequestsByClass) {
  OneSlotStore s;
  auto busy = s.read("busy", false, false);
  ASSERT_TRUE(waitForCache([&] { return s.proxy.pausedRequests() == 1; }));
  auto advice = s.read("advice", true, false);
  auto data = s.read("data", false, false);
  auto metadata = s.read("metadata", false, true);
  s.proxy.next({.method = "HEAD"}, S3FaultProxy::RESPONSE, 404);
  auto head = std::async(std::launch::async, [&] { return s.store->probe("head").has_value(); });
  ASSERT_TRUE(waitForCache([&] { return s.store->stats().requests == 5; }));
  s.proxy.releaseDelayed();
  for (auto* result : {&busy, &advice, &data, &metadata}) checkError(result->get(), Kind::MISSING);
  EXPECT_FALSE(head.get());
  // Arrival order was advice, data, metadata, HEAD: an open's HEAD and a metadata read no longer wait
  // out the reads queued ahead of them.
  EXPECT_EQ((std::vector<std::string>{"GET busy", "HEAD head", "GET metadata", "GET data", "GET advice"}), s.served());
}

TEST(S3ObjectStoreTest, PromotedAdviceTakesItsRequiredClass) {
  OneSlotStore s;
  auto busy = s.read("busy", false, false);
  ASSERT_TRUE(waitForCache([&] { return s.proxy.pausedRequests() == 1; }));
  auto first = s.read("first", true, false);
  auto second = s.read("second", true, false);
  auto data = s.read("data", false, false);
  s.store->promoteRange({offset, length, (char*)s.dest(2), false, false, nullptr});  // A demand joined "second".
  s.proxy.releaseDelayed();
  for (auto* result : {&busy, &first, &second, &data}) checkError(result->get(), Kind::MISSING);
  EXPECT_EQ((std::vector<std::string>{"GET busy", "GET data", "GET second", "GET first"}), s.served());
}

TEST(S3ObjectStoreTest, AQueuedReadWhoseReaderStoppedWaitingIsNotSent) {
  OneSlotStore s;
  auto busy = s.read("busy", false, false);
  ASSERT_TRUE(waitForCache([&] { return s.proxy.pausedRequests() == 1; }));
  std::stop_source stop;
  ReadContext context;
  context.stop = stop.get_token();
  auto abandoned = s.read("abandoned", false, false, &context);
  ASSERT_TRUE(waitForCache([&] { return s.store->stats().requests == 2; }));
  stop.request_stop();
  s.proxy.releaseDelayed();
  checkError(busy.get(), Kind::MISSING);
  EXPECT_THROW(std::rethrow_exception(abandoned.get()), ReadAbandonedError);
  EXPECT_EQ((std::vector<std::string>{"GET busy"}), s.served());
}

TEST(S3ObjectStoreTest, RedirectNamesBucketAndKeyWithoutFollowingOrLeakingHeaders) {
  S3FaultProxy proxy, target;
  S3ObjectStore store(protocolOptions(proxy.endpoint()), std::make_shared<TestCredentials>());
  auto redirect = [&] {
    proxy.respond(307, "<Error><Code>TemporaryRedirect</Code><Endpoint>private-xml-endpoint</Endpoint>"
                       "<Message>private-message</Message></Error>", "us-west-2", false,
                  {{"Location", target.endpoint() + "/private-location"}, {"x-amz-request-id", "REDIRECT"}});
  };
  constexpr auto expected = "S3 307 TemporaryRedirect (request id REDIRECT): redirect not followed. "
      "Check regional endpoint and signing region (configured us-east-1, reported us-west-2) (bucket example-bucket, key sample)";
  redirect();
  std::array<char, length> bytes = {};
  auto error = get(store, sample, bytes.data()).get();
  ASSERT_TRUE(error);
  EXPECT_EQ(expected, configurationError([&] { std::rethrow_exception(error); }));
  EXPECT_EQ(1u, store.stats().attempts);
  redirect();
  EXPECT_EQ(expected, configurationError([&] { store.put(sample, {}, ObjectStore::Condition::createOnly()); }));
  EXPECT_EQ(2u, store.stats().attempts);
  redirect();
  ObjectStore::Upload upload{std::string(sample), "upload-id"};
  ObjectStore::Part part{1, "\"tag\"", 0};
  EXPECT_EQ(expected, configurationError([&] { store.completeUpload(upload, std::span(&part, 1), {1, 0}); }));
  EXPECT_EQ(3u, store.stats().attempts);
  EXPECT_EQ(3u, proxy.requests());
  EXPECT_EQ(0u, target.requests());
  EXPECT_EQ(0u, store.stats().unknownWrites);
}

TEST(S3ObjectStoreTest, RedirectAfterAnUnansweredWritePreservesBothRecords) {
  for (bool complete : {false, true}) {
    S3FaultProxy proxy;
    S3ObjectStore store(protocolOptions(proxy.endpoint()), std::make_shared<TestCredentials>());
    proxy.next(S3FaultProxy::CLOSE_BEFORE_REPLY);
    proxy.respond(307, "<Error><Code>TemporaryRedirect</Code></Error>", "us-west-2", false,
                  {{"x-amz-request-id", "REDIRECT"}});
    ObjectStore::Upload upload{std::string(sample), "upload-id"};
    ObjectStore::Part part{1, "\"tag\"", 0};
    auto result = complete ? store.completeUpload(upload, std::span(&part, 1), {1, 0})
                           : store.put(sample, {}, ObjectStore::Condition::createOnly());
    EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, result.outcome);
    ASSERT_TRUE(result.firstAmbiguous && result.lastFailure);
    EXPECT_EQ(Kind::RETRY_EXHAUSTED, result.firstAmbiguous->kind);
    EXPECT_EQ(0u, result.firstAmbiguous->status);
    EXPECT_TRUE(result.firstAmbiguous->code.starts_with("Curl"));
    EXPECT_EQ("configuration failure HTTP 307 TemporaryRedirect (request id REDIRECT)", result.lastFailure->describe());
    EXPECT_EQ(2u, store.stats().attempts);
  }
}

TEST(S3ObjectStoreTest, ReportsOnlySafeS3CodesAndClassifiesErrors) {
  S3FaultProxy proxy;
  auto options = protocolOptions(proxy.endpoint());
  S3ObjectStore store(options, std::make_shared<TestCredentials>());
  auto message = [&](unsigned status, std::string body, Kind kind, std::string region = {},
                     S3FaultProxy::Headers headers = {}) {
    proxy.respond(status, std::move(body), std::move(region), false, std::move(headers));
    try { store.getWhole(sample, 1); }
    catch (const ObjectStoreError& error) {
      EXPECT_EQ(kind, error.kind());
      return std::string(error.what());
    }
    ADD_FAILURE() << "expected an S3 error";
    return std::string();
  };
  EXPECT_EQ("S3 403 InvalidAccessKeyId (bucket example-bucket, key sample)",
      message(403, "<Error><Code>InvalidAccessKeyId</Code><Message>do-not-log</Message></Error>", Kind::CONFIGURATION));
  EXPECT_EQ("S3 404 NoSuchBucket (bucket example-bucket, key sample)",
      message(404, "<Error><Code>NoSuchBucket</Code></Error>", Kind::CONFIGURATION));
  EXPECT_EQ("S3 400 ExpiredToken (bucket example-bucket, key sample)",
      message(400, "<Error><Code>ExpiredToken</Code></Error>", Kind::CONFIGURATION));
  EXPECT_EQ("S3 416 InvalidRange (bucket example-bucket, key sample)",
      message(416, "<Error><Code>InvalidRange</Code></Error>", Kind::DAMAGED));
  EXPECT_EQ("S3 301 PermanentRedirect: redirect not followed. "
            "Check regional endpoint and signing region (configured us-east-1, reported us-west-2) (bucket example-bucket, key sample)",
      message(301, "<?xml version=\"1.0\"?><Error><Code>PermanentRedirect</Code></Error>",
          Kind::CONFIGURATION, "us-west-2"));
  for (auto code : {"bad/key", "invalid code"}) {
    EXPECT_EQ("S3 301: redirect not followed. "
              "Check regional endpoint and signing region (configured us-east-1) (bucket example-bucket, key sample)",
        message(301, "<Error><Code>" + std::string(code) + "</Code></Error>", Kind::CONFIGURATION, "invalid.region"));
  }
  EXPECT_EQ("S3 400 (bucket example-bucket, key sample)",
      message(400, "<Error><Code>" + std::string(65, 'a') + "</Code></Error>", Kind::CONFIGURATION));
  EXPECT_EQ("S3 403 (bucket example-bucket, key sample)",
      message(403, "<Error><Message>" + std::string(16 << 10, 'x') + "</Message><Code>DoNotLog</Code></Error>",
          Kind::CONFIGURATION));
  EXPECT_EQ("S3 403 (bucket example-bucket, key sample)",
      message(403, "<Error><Message><![CDATA[<Code>DoNotLog</Code>]]></Message></Error>", Kind::CONFIGURATION));
  EXPECT_EQ("S3 403 AccessDenied (bucket example-bucket, key sample)",
      message(403, "<Error><Code>AccessDenied</Code><Message>" + std::string(16 << 10, 'x') + "</Message></Error>",
          Kind::CONFIGURATION));
  EXPECT_EQ("S3 400 KMS.DisabledException (bucket example-bucket, key sample)",
      message(400, "<Error><Code>KMS.DisabledException</Code></Error>", Kind::CONFIGURATION));
  // The server's request ids follow the status, also where a reply has no body. An id that is no bounded token is left out.
  S3FaultProxy::Headers ids = {{"x-amz-request-id", "4442587FB7D0A2F9"}, {"x-amz-id-2", "vlR7PnpV2Ce81l0P+w6j/Upck7Jo="}};
  EXPECT_EQ("S3 403 AccessDenied (request id 4442587FB7D0A2F9, extended id vlR7PnpV2Ce81l0P+w6j/Upck7Jo=) "
            "(bucket example-bucket, key sample)",
      message(403, "<Error><Code>AccessDenied</Code></Error>", Kind::CONFIGURATION, {}, ids));
  EXPECT_EQ("S3 403 (extended id abc=) (bucket example-bucket, key sample)",
      message(403, "", Kind::CONFIGURATION, {}, {{"x-amz-request-id", "do not log"}, {"x-amz-id-2", "abc="}}));
  proxy.respond(403, "", {}, false, {ids[0], {"x-amz-id-2", std::string(129, 'a')}});
  EXPECT_EQ("S3 403 (request id 4442587FB7D0A2F9) (bucket example-bucket, key sample)",
            configurationError([&] { store.probe(sample); }));
  proxy.respond(404, "<Error><Code>NoSuchKey</Code></Error>");
  EXPECT_FALSE(store.getWhole(sample, 1));

  auto before = store.stats();
  proxy.respond(400, "<Error><Code>RequestTimeout</Code></Error>");
  proxy.respond(409, "<Error><Code>SlowDown</Code></Error>");
  proxy.respond(404, "<Error><Code>NoSuchKey</Code></Error>");
  EXPECT_FALSE(store.getWhole(sample, 1));
  EXPECT_EQ(before.attempts + 3, store.stats().attempts);
  EXPECT_EQ(before.retries + 2, store.stats().retries);
}

TEST(S3ObjectStoreTest, RegionDiagnosticsUseOnlyValidatedHints) {
  S3FaultProxy proxy;
  S3ObjectStore store(protocolOptions(proxy.endpoint()), std::make_shared<TestCredentials>());
  const std::string check(". Check regional endpoint and signing region (configured us-east-1");
  const std::string key(" (bucket example-bucket, key sample)");
  const std::string auth("S3 400 AuthorizationHeaderMalformed");
  auto reported = [&](std::string_view region) { return check + ", reported " + std::string(region) + ')' + key; };
  auto badAuth = [](std::string_view fields) {
    return "<Error><Code>AuthorizationHeaderMalformed</Code>" + std::string(fields) + "</Error>";
  };
  auto error = [&](std::string body, std::string region = {}, S3FaultProxy::Headers headers = {}) {
    proxy.respond(400, std::move(body), std::move(region), false, std::move(headers));
    return configurationError([&] { store.getWhole(sample, 1); });
  };

  proxy.respond(400, "", "us-west-2", false, {{"x-amz-request-id", "HEAD400"}});
  EXPECT_EQ("S3 400 (request id HEAD400)" + reported("us-west-2"),
            configurationError([&] { store.probe(sample); }));
  auto xmlRegion = badAuth("<Region> \tus-west-2\n </Region><Endpoint>private-endpoint</Endpoint>");
  EXPECT_EQ(auth + reported("us-west-2"), error(xmlRegion));
  EXPECT_EQ(auth + reported("eu-west-1"), error(xmlRegion, "eu-west-1"));
  EXPECT_EQ(auth + reported("us-west-2"), error(xmlRegion, "invalid.region"));
  EXPECT_EQ(auth + reported("us-west-2"), error(xmlRegion, std::string(65, 'x')));
  S3FaultProxy::Headers duplicate = {{"x-amz-bucket-region", "us-east-2"}, {"X-Amz-Bucket-Region", "eu-west-1"}};
  EXPECT_EQ(auth + reported("us-west-2"), error(xmlRegion, {}, duplicate));
  EXPECT_EQ(auth + key, error(badAuth(""), {}, duplicate));
  for (auto fields : {"", "<Region>EU-WEST-1</Region>", "<Region>us-west-2</Region><Region>us-west-2</Region>",
                      "<Message><Region>us-west-2</Region></Message>"}) {
    EXPECT_EQ(auth + key, error(badAuth(fields)));
  }
  EXPECT_EQ(auth + key, error("<Error><Code>AuthorizationHeaderMalformed</Code><Region>us-west-2</Region>"));
  EXPECT_EQ(auth + key, error(xmlRegion + std::string(16 << 10, ' ')));
  EXPECT_EQ("S3 400 ExpiredToken" + key, error("<Error><Code>ExpiredToken</Code><Region>us-west-2</Region></Error>"));
  for (std::string_view code : {"IncorrectEndpoint", "IllegalLocationConstraintException"}) {
    EXPECT_EQ("S3 400 " + std::string(code) + check + ')' + key,
              error("<Error><Code>" + std::string(code) + "</Code></Error>"));
  }
}

TEST(S3ObjectStoreTest, RetriesTruncatedRedirectsAsTransportFailures) {
  S3FaultProxy proxy;
  S3ObjectStore store(protocolOptions(proxy.endpoint()), std::make_shared<TestCredentials>());
  proxy.respond(307, "<Error><Code>TemporaryRedirect</Code></Error>", "us-west-2", true);
  proxy.respond(403, "<Error><Code>AccessDenied</Code></Error>");
  EXPECT_EQ("S3 403 AccessDenied (bucket example-bucket, key sample)",
            configurationError([&] { store.getWhole(sample, 1); }));
  EXPECT_EQ(2u, store.stats().attempts);
}

TEST(S3ListTest, InvalidRegionsDoNotInvalidateTheCodeOfAWholeError) {
  for (std::string_view region : {"<Region>us-west-2</Region><Region/>", "<Region>us-west&#45;2</Region>",
                                  "<Region><Part>us-west-2</Part></Region>"}) {
    auto xml = "<Error><Code>ExpiredToken</Code>" + std::string(region) + "</Error>";
    auto fields = s3::wholeError(xml);
    EXPECT_EQ("ExpiredToken", fields.code);
    EXPECT_TRUE(fields.region.empty());
  }
}

TEST(S3ListTest, WholeErrorCapturesOnlyDirectFields) {
  struct Case {
    std::string_view children;
    std::string_view code = {};
    std::string_view region = {};
  };
  const Case cases[] = {
      {"<Code>ExpiredToken</Code><Details><Code>AccessDenied</Code><Region>eu-west-1</Region></Details>"
       "<Region>us-west-2</Region>", "ExpiredToken", "us-west-2"},
      {"<Details><Code>AccessDenied</Code><Region>eu-west-1</Region></Details>"},
      {"<Code>ExpiredToken</Code><Details><Region>eu-west-1</Region></Details>", "ExpiredToken"},
      {"<Details><Code>AccessDenied</Code></Details><Region>us-west-2</Region>"},
      {"<Code>ExpiredToken</Code><Region>us-west-2</Region><Code>ExpiredToken</Code>"},
      {"<Code>Expired&#84;oken</Code><Region>us-west-2</Region>"},
  };
  for (const auto& [children, code, region] : cases) {
    SCOPED_TRACE(children);
    auto xml = "<Error>" + std::string(children) + "</Error>";
    auto fields = s3::wholeError(xml);
    EXPECT_EQ(code, fields.code);
    EXPECT_EQ(region, fields.region);
  }
}

TEST(S3ListTest, XmlCharacterReferencesDecodeOnce) {
  const std::pair<std::string_view, std::string_view> cases[] = {
      {"&amp;&lt;&gt;&quot;&apos;", "&<>\"'"},
      {"&#0000000000000000043;&#x00002b;", "++"},
      {"&#9;&#xA;&#13;", "\t\n\r"},
      {"&#x20;&#x7F;", " \x7F"},
      {"&#x80;&#x7ff;", "\xC2\x80\xDF\xBF"},
      {"&#x800;&#xD7FF;&#xE000;&#xFFFD;", "\xE0\xA0\x80\xED\x9F\xBF\xEE\x80\x80\xEF\xBF\xBD"},
      {"&#x10000;&#x10FFFF;", "\xF0\x90\x80\x80\xF4\x8F\xBF\xBF"},
      {"&amp;#43;&#38;amp;", "&#43;&amp;"},
  };
  for (const auto& [reference, decoded] : cases) {
    SCOPED_TRACE(reference);
    EXPECT_EQ(decoded, s3::textOf(reference));
    auto xml = "<Error><Code>ExpiredToken</Code><Message>" + std::string(reference) + "</Message></Error>";
    EXPECT_EQ("ExpiredToken", s3::wholeError(xml).code);
  }
}

TEST(S3ListTest, InvalidXmlReferencesAreRejectedByValidationAndDecoding) {
  for (auto reference : {"&#43", "&amp", "&;", "&#;", "&#x;", "&#X2B;", "&#x2G;", "&#4a;", "&unknown;",
                         "&#x110000;", "&#999999999999999999999;", "&#xD800;", "&#xDFFF;",
                         "&#0;", "&#8;", "&#11;", "&#x1F;", "&#xFFFE;", "&#xFFFF;"}) {
    SCOPED_TRACE(reference);
    auto xml = "<Error><Code>ExpiredToken</Code><Message>" + std::string(reference) + "</Message></Error>";
    EXPECT_TRUE(s3::wholeError(xml).code.empty());
    try {
      s3::textOf(reference);
      ADD_FAILURE() << "accepted an invalid XML reference";
    } catch (const ObjectStoreError& e) {
      EXPECT_EQ(Kind::DAMAGED, e.kind());
    }
  }
}

TEST(S3ListTest, ListKeysDecodeXmlReferencesBeforeUrlEscapes) {
  auto page = s3::parseList("<ListBucketResult><EncodingType>url</EncodingType><IsTruncated>false</IsTruncated>"
                           "<Contents><Key>key&#37;2Bpart+tail</Key><Size>3</Size></Contents></ListBucketResult>");
  ASSERT_EQ(1u, page.objects.size());
  EXPECT_EQ("key+part tail", page.objects.front().key);
}

TEST(S3ObjectStoreTest, KeysOverTheAwsLimitAreRefusedBeforeAnyRequest) {
  S3FaultProxy proxy;
  S3ObjectStore store(protocolOptions(proxy.endpoint()), std::make_shared<TestCredentials>());
  auto euros = [](size_t count) { // Three bytes each.
    std::string text;
    while (count--) text += "\xE2\x82\xAC";
    return text;
  };
  // The last is the longest configured prefix, tenant name and incarnation id with a 255-byte file name.
  auto longest = std::string(496, 'p') + "/t/" + std::string(255, 'c') + "/i/" + std::string(11, '0') + '/' +
      std::string(255, 'f');
  for (const auto& key : {std::string(1024, 'k'), euros(341) + 'k', longest}) {
    ASSERT_EQ(s3MaxKeyBytes, key.size());
    proxy.respond(404, "<Error><Code>NoSuchKey</Code></Error>");
    EXPECT_FALSE(store.getWhole(key, 1));
  }
  EXPECT_EQ(3u, proxy.requests());
  std::array<char, length> bytes = {};
  ObjectStore::Part part{1, "\"tag\"", 0};
  for (const auto& key : {std::string(1025, 'k'), euros(341) + "kk"}) {
    ObjectStore::Upload upload{key, "upload-id"};
    std::vector<std::function<void()>> calls = {
        [&] { store.getWhole(key, 1); }, [&] { store.probe(key); }, [&] { (void)store.checksum(key); },
        [&] { if (auto error = get(store, key, bytes.data()).get()) std::rethrow_exception(error); },
        [&] { store.put(key, {}, ObjectStore::Condition::createOnly()); }, [&] { store.beginUpload(key); },
        [&] { store.putPart(upload, 1, std::as_bytes(std::span(payload))); },
        [&] { store.completeUpload(upload, std::span(&part, 1), {1, 0}); },
        [&] { store.abortUpload(upload); }, [&] { store.remove(key); }};
    for (auto& call : calls) {
      auto message = configurationError(call);
      EXPECT_TRUE(message.starts_with("S3 object key of 1025 bytes exceeds the limit of 1024 UTF-8 bytes")) << message;
    }
  }
  EXPECT_EQ(3u, proxy.requests());
}

TEST(S3ObjectStoreTest, ThrottlingRepliesWaitWithinTheDeadlineAndSpendNoAttempt) {
  S3FaultProxy proxy;
  auto options = protocolOptions(proxy.endpoint()); // Three attempts.
  options.timeout = 5s;
  options.throttleBase = 2ms;
  S3ObjectStore store(options, std::make_shared<TestCredentials>());
  std::string slowDown = "<Error><Code>SlowDown</Code></Error>", missing = "<Error><Code>NoSuchKey</Code></Error>";
  // More throttling replies than the attempt budget, in each form S3 sends, and then two ordinary failures.
  for (int round = 0; round < 3; ++round) {
    proxy.respond(503, slowDown);
    proxy.respond(503, "<Error><Code>ServiceUnavailable</Code></Error>");
    proxy.next(S3FaultProxy::THROTTLED);
  }
  proxy.next(S3FaultProxy::UNAVAILABLE, 2);
  proxy.respond(404, missing);
  EXPECT_FALSE(store.getWhole(sample, 1));
  EXPECT_EQ(12u, store.stats().attempts);
  EXPECT_EQ(9u, store.stats().throttles);

  // A HEAD reply has no body to name the throttle, so a 503 on either HEAD waits. So does one that names a wait.
  S3FaultProxy::Headers found = {{"ETag", "\"tag\""}, {"x-amz-checksum-crc64nvme", "AAAAAAAAAAA="}};
  for (bool checksum : {false, true}) {
    proxy.next(S3FaultProxy::UNAVAILABLE, 4);
    proxy.respond(200, "", {}, false, found);
    EXPECT_TRUE(checksum ? store.checksum(sample).has_value() : store.probe(sample).has_value());
  }
  for (int reply = 0; reply < 4; ++reply) proxy.respond(503, "", {}, false, {{"x-amz-retry-after", "1"}});
  proxy.respond(404, missing);
  EXPECT_FALSE(store.getWhole(sample, 1));
  EXPECT_EQ(21u, store.stats().throttles);

  // A clean 429 leaves a conditional write definite, however many arrive. A 503 does not.
  proxy.next(S3FaultProxy::THROTTLED, 4);
  proxy.respond(412, "");
  EXPECT_EQ(ObjectStore::Outcome::REFUSED, store.put(sample, {}, ObjectStore::Condition::createOnly()).outcome);
  proxy.respond(503, slowDown, {}, false, {{"x-amz-request-id", "FIRST"}});
  proxy.respond(412, "", {}, false, {{"x-amz-request-id", "LAST"}});
  EXPECT_EQ(" (first: retryable failure HTTP 503 SlowDown (request id FIRST))"
            " (last: condition refused HTTP 412 (request id LAST))",
            store.put(sample, {}, ObjectStore::Condition::createOnly()).diagnostic());

  // A longer hint from the server is honoured: milliseconds in the AWS header, seconds in Retry-After.
  auto start = std::chrono::steady_clock::now();
  proxy.respond(503, slowDown, {}, false, {{"x-amz-retry-after", "200"}});
  proxy.respond(404, missing);
  EXPECT_FALSE(store.getWhole(sample, 1));
  EXPECT_GE(std::chrono::steady_clock::now() - start, 200ms);
  // A hint past the deadline ends the request without another attempt.
  auto attempts = store.stats().attempts;
  proxy.respond(503, slowDown, {}, false, {{"Retry-After", "60"}});
  try {
    store.getWhole(sample, 1);
    ADD_FAILURE() << "expected the deadline to end the request";
  } catch (const ObjectStoreError& error) {
    EXPECT_EQ(Kind::RETRY_EXHAUSTED, error.kind());
    EXPECT_EQ("S3 503 SlowDown: throttled past the request deadline (bucket example-bucket, key sample)",
              std::string_view(error.what()));
  }
  EXPECT_EQ(attempts + 1, store.stats().attempts);
}

TEST(S3ObjectStoreTest, ThrottlingThatOutlastsTheDeadlineEndsTheRequest) {
  S3FaultProxy proxy;
  auto options = protocolOptions(proxy.endpoint());
  options.timeout = 300ms;
  options.throttleBase = 2ms; // Delays reach 40 ms.
  S3ObjectStore store(options, std::make_shared<TestCredentials>());
  for (int reply = 0; reply < 2000; ++reply) proxy.respond(503, "<Error><Code>SlowDown</Code></Error>");
  std::array<char, length> bytes = {};
  checkError(get(store, sample, bytes.data()).get(), Kind::RETRY_EXHAUSTED);
  EXPECT_GT(store.stats().throttles, options.maxAttempts);
  EXPECT_LE(store.stats().attempts, store.stats().throttles + 1); // The deadline can cut one attempt short.
}

TEST(S3ObjectStoreTest, OperationAbortedIsRetriedAndNotImplementedIsNot) {
  S3FaultProxy proxy;
  S3ObjectStore store(protocolOptions(proxy.endpoint()), std::make_shared<TestCredentials>());
  auto aborted = [&] { proxy.respond(409, "<Error><Code>OperationAborted</Code></Error>"); };
  auto missing = [&] { proxy.respond(404, "<Error><Code>NoSuchKey</Code></Error>"); };
  std::array<char, length> bytes = {};
  ObjectStore::Upload upload{std::string(sample), "upload-id"};
  aborted(), missing();
  EXPECT_FALSE(store.getWhole(sample, 1));
  aborted(), missing();
  checkError(get(store, sample, bytes.data()).get(), Kind::MISSING);
  aborted(), missing();
  EXPECT_NO_THROW(store.remove(sample));
  aborted();
  proxy.respond(200, "<InitiateMultipartUploadResult><UploadId>id</UploadId></InitiateMultipartUploadResult>");
  EXPECT_EQ("id", store.beginUpload(sample).id);
  aborted();
  proxy.respond(200, "", {}, false, {{"ETag", "\"part\""}});
  EXPECT_EQ("\"part\"", store.putPart(upload, 1, std::as_bytes(std::span(payload))).tag);
  EXPECT_EQ(10u, store.stats().attempts);
  EXPECT_EQ(0u, store.stats().ambiguousBegins);

  // An unsupported operation is answered once. A checksum read still reports that there is no checksum,
  // as it does for an object without a full one, and tells both from a key without an object.
  auto beforeGet = store.stats();
  proxy.respond(501, "<Error><Code>NotImplemented</Code></Error>");
  EXPECT_EQ("S3 501 NotImplemented (bucket example-bucket, key sample)",
            configurationError([&] { store.getWhole(sample, 1); }));
  auto afterGet = store.stats();
  EXPECT_EQ(beforeGet.requestErrors + 1, afterGet.requestErrors);
  EXPECT_EQ(beforeGet.unknownWrites, afterGet.unknownWrites);
  using Miss = ObjectStore::ChecksumMiss;
  auto miss = [&] {
    auto result = store.checksum(sample);
    return result ? std::optional<Miss>() : result.error();
  };
  proxy.respond(501, "");
  proxy.respond(200, "", {}, false, {{"ETag", "\"tag\""}});
  proxy.respond(200, "", {}, false, {{"ETag", "\"tag\""}, {"x-amz-checksum-crc64nvme", "AAAAAAAAAAA="},
                                     {"x-amz-checksum-type", "COMPOSITE"}});
  for (int reply = 0; reply < 3; ++reply) EXPECT_EQ(Miss::UNAVAILABLE, miss());
  proxy.respond(404, "");
  EXPECT_EQ(Miss::ABSENT, miss());
  EXPECT_EQ(15u, store.stats().attempts);
  // On a conditional write the reply does not say that nothing was written, so the outcome stays open.
  auto beforeWrites = store.stats();
  ObjectStore::Part part{1, "\"tag\"", 0};
  for (bool complete : {false, true}) {
    proxy.respond(501, "<Error><Code>NotImplemented</Code></Error>");
    auto result = complete ? store.completeUpload(upload, std::span(&part, 1), {1, 0})
                           : store.put(sample, {}, ObjectStore::Condition::createOnly());
    EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, result.outcome);
    EXPECT_EQ(" (first: retryable failure HTTP 501 NotImplemented) (last: configuration failure HTTP 501 NotImplemented)",
              result.diagnostic());
  }
  EXPECT_EQ(17u, store.stats().attempts);
  auto afterWrites = store.stats();
  EXPECT_EQ(beforeWrites.requestErrors, afterWrites.requestErrors);
  EXPECT_EQ(beforeWrites.unknownWrites + 2, afterWrites.unknownWrites);
  // The capability probe names it: a store without conditional writes will not gain them on a retry.
  proxy.respond(501, "<Error><Code>NotImplemented</Code></Error>");
  proxy.respond(404, "<Error><Code>NoSuchKey</Code></Error>"); // The probe removes its key.
  try {
    proveObjectConditions(store, sample);
    ADD_FAILURE() << "expected the probe to reject the store";
  } catch (const ObjectConditionsUnsupported& error) {
    EXPECT_TRUE(std::string_view(error.what()).contains("(last: configuration failure HTTP 501 NotImplemented)")) << error.what();
  }
}

TEST(S3ObjectStoreTest, ARetryThatCannotStartReportsNoReplyOfItsOwn) {
  S3FaultProxy proxy;
  auto credentials = std::make_shared<ExpiringCredentials>();
  S3ObjectStore store(protocolOptions(proxy.endpoint()), credentials);
  // The cut 501 is retried, and the retry fails before it is sent. Its failure is not the 501's.
  for (bool probe : {false, true}) {
    proxy.respond(501, "<Error><Code>NotImplemented</Code></Error>", {}, true);
    credentials->left = 1;
    if (!probe) {
      EXPECT_EQ(" (first: retryable failure HTTP 501 Curl18) (last: configuration failure)",
                store.put(sample, {}, ObjectStore::Condition::createOnly()).diagnostic());
      continue;
    }
    try {
      proveObjectConditions(store, sample);
      ADD_FAILURE() << "expected the probe to stay undecided";
    } catch (const ObjectStoreError& error) { EXPECT_EQ(Kind::RETRY_EXHAUSTED, error.kind()) << error.what(); }
  }
  EXPECT_EQ(2u, proxy.requests());
}

TEST(S3ObjectStoreTest, AReaderThatStopsWaitingDuringAThrottleDelayLeavesTheRangeToTheNext) {
  S3FaultProxy proxy;
  auto options = protocolOptions(proxy.endpoint());
  options.timeout = 5s;
  S3ObjectStore store(options, std::make_shared<TestCredentials>());
  auto read = [&](char* dest, const ReadContext* reader) {
    std::promise<std::exception_ptr> done;
    auto result = done.get_future();
    store.getRange({sample, {}, payload.size(), {offset, length, dest, false, false, reader}},
        std::make_unique<Finish>([done = std::move(done)](std::exception_ptr e) mutable { done.set_value(std::move(e)); }));
    return result;
  };
  std::stop_source stop;
  ReadContext context;
  context.stop = stop.get_token();
  std::array<char, length> first = {}, second = {};
  proxy.respond(503, "<Error><Code>SlowDown</Code></Error>", {}, false, {{"x-amz-retry-after", "300"}});
  auto abandoned = read(first.data(), &context);
  ASSERT_TRUE(waitForCache([&] { return store.stats().throttles == 1; }));
  stop.request_stop();
  // Another reader of the same range is served while the first request waits out its delay, and that
  // request is then dropped without a second attempt.
  proxy.respond(206, std::string(payload.substr(offset, length)), {}, false,
                {{"Content-Range", "bytes 2-7/15"}, {"ETag", "\"tag\""}});
  EXPECT_FALSE(read(second.data(), nullptr).get());
  EXPECT_EQ(payload.substr(offset, length), std::string_view(second.data(), second.size()));
  EXPECT_THROW(std::rethrow_exception(abandoned.get()), ReadAbandonedError);
  EXPECT_EQ(2u, proxy.requests());
}

TEST(S3ObjectStoreTest, RetriesTruncatedMissingResponses) {
  S3FaultProxy proxy;
  S3ObjectStore store(protocolOptions(proxy.endpoint()), std::make_shared<TestCredentials>());
  proxy.respond(404, "<Error><Code>NoSuchKey</Code></Error>", {}, true);
  proxy.respond(403, "<Error><Code>AccessDenied</Code></Error>");
  std::array<char, length> bytes = {};
  checkError(get(store, sample, bytes.data()).get(), Kind::CONFIGURATION);
  EXPECT_EQ(2u, store.stats().attempts);
  EXPECT_EQ(1u, store.stats().retries);

  proxy.respond(404, "", {}, true);
  EXPECT_FALSE(store.probe(sample));
  EXPECT_EQ(3u, store.stats().attempts);
  EXPECT_EQ(1u, store.stats().retries);
}

TEST(S3ObjectStoreTest, ShutdownDuringBackoffAndTransferCompletesQueuedAndRejectedReads) {
  for (auto fault : {S3FaultProxy::UNAVAILABLE, S3FaultProxy::DELAY}) {
    S3FaultProxy proxy;
    proxy.next(fault, 1, 5s);
    auto options = protocolOptions(proxy.endpoint());
    options.activeTransfers = 1;
    options.timeout = 8s;
    options.retryBase = 4s;
    S3ObjectStore store(options, std::make_shared<TestCredentials>());
    std::array<char, length> bytes = {};
    auto result = get(store, sample, bytes.data());
    EXPECT_TRUE(waitForCache([&] { return proxy.requests() != 0; }));
    if (fault == S3FaultProxy::UNAVAILABLE) {
      EXPECT_TRUE(waitForCache([&] { return store.stats().backoffs != 0; }));
    }
    std::array<char, length> queuedBytes = {};
    auto queued = get(store, sample, queuedBytes.data());
    store.shutdown();
    checkError(result.get(), Kind::CANCELLED);
    checkError(queued.get(), Kind::CANCELLED);
    checkError(get(store, sample, bytes.data()).get(), Kind::CANCELLED);
    EXPECT_EQ(3u, store.stats().requests);
  }
}

TEST_F(S3IntegrationTest, WriteLosingTheAppliedReplyStaysUnknownAfterRefusal) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  auto key = prefix + "unknown";
  S3FaultProxy proxy(options.endpoint);
  auto store = std::make_shared<S3ObjectStore>(via(proxy));
  auto bytes = std::as_bytes(std::span(payload));
  proxy.next(S3FaultProxy::LOSE_REPLY);
  EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, store->put(key, bytes, ObjectStore::Condition::createOnly()).outcome);
  auto installed = fixture->getWhole(key, 100);
  ASSERT_TRUE(installed);
  EXPECT_EQ(payload, installed->bytes);
  proxy.next(S3FaultProxy::LOSE_REPLY);
  ObjectDirectory dir(store, prefix, {"test", "test", "", ""}, 100, ObjectAccess::PUBLISH);
  EXPECT_THROW(dir.publishFile("unknown", std::as_bytes(std::span("next", 4)),
                               Directory::PublishCondition::match(installed->version)), PublicationOutcomeUnknown);
  EXPECT_EQ("next", dir.readPublished("unknown")->bytes);
}

TEST_F(S3IntegrationTest, AppliedPutFollowedByMisleading502RemainsUnknown) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  auto key = prefix + "applied-502";
  S3FaultProxy proxy(options.endpoint);
  S3ObjectStore store(via(proxy));
  proxy.respondAfterApply(502, "<Error><Code>NoSuchBucket</Code></Error>");
  auto result = store.put(key, std::as_bytes(std::span(payload)), ObjectStore::Condition::createOnly());
  ASSERT_EQ(ObjectStore::Outcome::UNKNOWN, result.outcome);
  ASSERT_TRUE(result.firstAmbiguous);
  ASSERT_TRUE(result.lastFailure);
  EXPECT_EQ(502u, result.firstAmbiguous->status);
  EXPECT_EQ("NoSuchBucket", result.lastFailure->code);
  EXPECT_EQ(payload, fixture->getWhole(key, 100)->bytes);
}

TEST_F(S3IntegrationTest, AppliedPutWithUnexpectedSuccessBodyRemainsUnknown) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  auto key = prefix + "applied-invalid-200";
  S3FaultProxy proxy(options.endpoint);
  S3ObjectStore store(via(proxy));
  proxy.respondAfterApply(200, "<Error><Code>InternalError</Code></Error>");
  auto result = store.put(key, std::as_bytes(std::span(payload)), ObjectStore::Condition::createOnly());
  EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, result.outcome);
  EXPECT_EQ(payload, fixture->getWhole(key, 100)->bytes);
}

TEST(S3ObjectStoreTest, OneFileMayUseEveryReadSlot) {
  S3FaultProxy proxy;
  auto options = protocolOptions(proxy.endpoint());
  options.activeTransfers = 24;
  EXPECT_EQ(24u, S3ObjectStore(options, std::make_shared<TestCredentials>()).rangeShape().concurrency);
}

TEST(S3ObjectStoreTest, InvalidConditionalSuccessResponses) {
  S3FaultProxy proxy;
  auto options = protocolOptions(proxy.endpoint());
  S3ObjectStore store(options, std::make_shared<TestCredentials>());
  ObjectStore::Upload upload{"sample", "upload-id"};
  std::array parts{ObjectStore::Part{1, "\"tag\"", 0}};
  proxy.respond(200, "<Error><Code>PreconditionFailed</Code></Error>");
  EXPECT_EQ(ObjectStore::Outcome::REFUSED, store.completeUpload(upload, parts, {1, 0}).outcome);
  std::string conflict = "<Error><Code>ConditionalRequestConflict</Code></Error>";
  for (unsigned status : {409u, 200u}) { // S3 can send the conflict in either envelope. Neither is replayed.
    auto before = proxy.requests();
    proxy.respond(status, conflict);
    try {
      store.completeUpload(upload, parts, {1, 0});
      ADD_FAILURE() << "expected the conflict to end the upload";
    } catch (const ObjectStoreError& error) { EXPECT_EQ(Kind::RETRY_EXHAUSTED, error.kind()) << error.what(); }
    EXPECT_EQ(before + 1, proxy.requests());
  }
  // An earlier attempt that may have applied stays in the answer.
  proxy.next(S3FaultProxy::CLOSE_BEFORE_REPLY);
  proxy.respond(200, conflict, {}, false, {{"x-amz-request-id", "4442587FB7D0A2F9"}});
  auto unknown = store.completeUpload(upload, parts, {1, 0});
  EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, unknown.outcome);
  ASSERT_TRUE(unknown.firstAmbiguous && unknown.lastFailure);
  EXPECT_EQ(Kind::RETRY_EXHAUSTED, unknown.lastFailure->kind);
  EXPECT_EQ("retryable failure HTTP 409 ConditionalRequestConflict (request id 4442587FB7D0A2F9)",
            unknown.lastFailure->describe());
  // So does its name when its reply was cut short, or was a timeout that only its body told from a refusal.
  for (bool cut : {true, false}) {
    proxy.respond(cut ? 200 : 400, "<Error><Code>RequestTimeout</Code></Error>", {}, cut, {{"x-amz-request-id", "FIRST"}});
    proxy.respond(412, "", {}, false, {{"x-amz-request-id", "LAST"}});
    EXPECT_EQ(std::string(" (first: retryable failure HTTP ") + (cut ? "200 Curl18" : "400 RequestTimeout") +
                  " (request id FIRST)) (last: condition refused HTTP 412 (request id LAST))",
              store.put(sample, {}, ObjectStore::Condition::createOnly()).diagnostic());
  }
}

TEST_F(S3IntegrationTest, WriteReplaysTheWholeBodyAfterCutAndRetriesConflict) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  auto key = prefix + "cut";
  S3FaultProxy proxy(options.endpoint);
  S3ObjectStore store(via(proxy));
  std::string source(1 << 20, 'x');
  source.back() = 'y';
  auto bytes = std::as_bytes(std::span(source));
  proxy.next(S3FaultProxy::CLOSE_IN_REQUEST_BODY);
  proxy.respond(409, "<Error><Code>ConditionalRequestConflict</Code></Error>");
  EXPECT_EQ(ObjectStore::Outcome::APPLIED, store.put(key, bytes, ObjectStore::Condition::createOnly()).outcome);
  EXPECT_EQ(3u, store.stats().attempts);
  EXPECT_EQ(source, fixture->getWhole(key, source.size())->bytes);
  auto taken = store.put(key, bytes, ObjectStore::Condition::createOnly());
  // The gateway can refuse before it has read the body, and cut the connection before the reply arrives.
  if (taken.firstAmbiguous) {
    EXPECT_EQ(0u, taken.firstAmbiguous->status);
    EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, taken.outcome);
  } else EXPECT_EQ(ObjectStore::Outcome::REFUSED, taken.outcome);
}

TEST_F(S3IntegrationTest, MultipartReplaysPartsAndChecksTheCompletionBody) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  auto key = prefix + "multipart";
  S3FaultProxy proxy(options.endpoint);
  S3ObjectStore store(via(proxy));
  auto bytes = std::as_bytes(std::span(payload));
  auto upload = store.beginUpload(key);
  auto abort = scope_guard([&] { fixture->abortUpload(upload); });
  proxy.next(S3FaultProxy::UNAVAILABLE, 2);
  std::array parts{store.putPart(upload, 1, bytes)};
  EXPECT_EQ(4u, store.stats().attempts);
  ObjectStore::Checksum checksum{bytes.size(), Crc64Nvme::digest(bytes)};
  proxy.respond(409, "<Error><Code>ConditionalRequestConflict</Code></Error>");
  EXPECT_THROW(store.completeUpload(upload, parts, checksum), ObjectStoreError);
  EXPECT_EQ(5u, store.stats().attempts);
  proxy.respond(200, "<Error><Code>InvalidPart</Code><Message>private-body</Message></Error>");
  EXPECT_THROW(store.completeUpload(upload, parts, checksum), ObjectStoreError);
  EXPECT_FALSE(fixture->probe(key));
  proxy.respond(200, std::string(70 << 10, ' ') + "<Error><Code>InternalError</Code></Error>");
  EXPECT_EQ(ObjectStore::Outcome::APPLIED, store.completeUpload(upload, parts, checksum).outcome);
  EXPECT_EQ(8u, store.stats().attempts);
  EXPECT_EQ(payload, fixture->getWhole(key, 100)->bytes);
}

TEST_F(S3IntegrationTest, AbortingAfterUnknownCompleteLeavesTheObject) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  auto key = prefix + "unknown-complete";
  S3FaultProxy proxy(options.endpoint);
  S3ObjectStore store(via(proxy));
  auto bytes = std::as_bytes(std::span(payload));
  auto upload = store.beginUpload(key);
  auto abort = scope_guard([&] { fixture->abortUpload(upload); });
  proxy.next(S3FaultProxy::LOSE_REPLY);
  std::array parts{store.putPart(upload, 1, bytes)};
  EXPECT_EQ(3u, proxy.requests()); // Initiation, the applied part, and its replay.
  proxy.next(S3FaultProxy::LOSE_REPLY);
  // A retry can find that the upload ID has already been consumed.
  proxy.respond(404, "<Error><Code>NoSuchUpload</Code></Error>");
  EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, store.completeUpload(upload, parts, {bytes.size(), parts[0].checksum}).outcome);
  store.abortUpload(upload);
  auto installed = fixture->getWhole(key, 100);
  ASSERT_TRUE(installed);
  EXPECT_EQ(payload, installed->bytes);
}

TEST_F(S3IntegrationTest, ReadsHaveSlotsWhileAnUploadIsActiveAndCancelable) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  put(sample);
  S3FaultProxy proxy(options.endpoint);
  auto configured = via(proxy);
  configured.activeTransfers = 1;
  configured.uploadTransfers = 1;
  S3ObjectStore store(configured);
  std::stop_source stop;
  auto key = prefix + "cancelled";
  proxy.next(S3FaultProxy::DELAY, 1, 5s);
  auto sending = std::async(std::launch::async, [&] {
    return store.put(key, std::as_bytes(std::span(payload)), ObjectStore::Condition::createOnly(), stop.get_token());
  });
  auto cancel = scope_guard([&] { stop.request_stop(); });
  ASSERT_TRUE(waitForCache([&] { return proxy.requests() == 1; }));
  EXPECT_EQ(payload, store.getWhole(prefix + std::string(sample), 100)->bytes);
  EXPECT_EQ(std::future_status::timeout, sending.wait_for(0s));
  stop.request_stop();
  EXPECT_EQ(ObjectStore::Outcome::UNKNOWN, sending.get().outcome);
}

TEST_F(S3IntegrationTest, ControlPublicationCanPassAStalledDataUpload) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  S3FaultProxy proxy(options.endpoint);
  auto configured = via(proxy);
  configured.uploadTransfers = 1;
  auto store = std::make_shared<S3ObjectStore>(configured);
  std::stop_source stop;
  proxy.next(S3FaultProxy::DELAY, 1, 5s);
  auto upload = std::async(std::launch::async, [&] {
    auto data = std::as_bytes(std::span(payload));
    return store->put(prefix + "data", data, ObjectStore::Condition::createOnly(), stop.get_token());
  });
  auto cancel = scope_guard([&] { stop.request_stop(); });
  ASSERT_TRUE(waitForCache([&] { return proxy.requests() == 1; }));
  ObjectDirFactory factory(store, "s3", "test", prefix, 64 << 20, ObjectAccess::PUBLISH);
  auto dir = factory.directory(StorageRoot::AUTHORITATIVE, "");
  EXPECT_TRUE(dir->publishFile("CATALOG", std::as_bytes(std::span(payload)), Directory::PublishMode::CREATE_ONLY));
  EXPECT_EQ(std::future_status::timeout, upload.wait_for(0s));
}

TEST_F(S3IntegrationTest, SmallUploadAndCatalogHaveSlotsDuringABulkUpload) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  S3FaultProxy proxy(options.endpoint);
  auto configured = via(proxy);
  configured.activeTransfers = 1;
  configured.uploadTransfers = 1;
  auto store = std::make_shared<S3ObjectStore>(configured);
  std::stop_source stop;
  std::future<ObjectStore::Mutation> bulk, small;
  auto cancel = scope_guard([&] { stop.request_stop(); });
  auto put = [&](std::string_view name, ObjectStore::Condition condition) {
    return std::async(std::launch::async, [&, name, condition] {
      return store->put(prefix + std::string(name), std::as_bytes(std::span(payload)), condition, stop.get_token());
    });
  };
  proxy.next(S3FaultProxy::DELAY, 2, 5s);
  bulk = put("bulk", ObjectStore::Condition::createOnly());
  ASSERT_TRUE(waitForCache([&] { return proxy.requests() == 1; }));
  auto condition = ObjectStore::Condition::createOnly();
  condition.admission = ObjectStore::Condition::SMALL_UPLOAD;
  small = put("small", condition);
  ASSERT_TRUE(waitForCache([&] { return proxy.requests() == 2; }));
  ObjectDirFactory factory(store, "s3", "test", prefix, 64 << 20, ObjectAccess::PUBLISH);
  auto dir = factory.directory(StorageRoot::AUTHORITATIVE, "");
  EXPECT_TRUE(dir->publishFile("CATALOG", std::as_bytes(std::span(payload)), Directory::PublishMode::CREATE_ONLY));
  EXPECT_EQ(std::future_status::timeout, bulk.wait_for(0s));
  EXPECT_EQ(std::future_status::timeout, small.wait_for(0s));
}

TEST_F(S3IntegrationTest, CleanupDoesNotOccupyThePublicationOrUploadSlot) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  for (bool listing : {true, false}) {
    S3FaultProxy proxy(options.endpoint);
    auto configured = via(proxy);
    configured.activeTransfers = 1;
    configured.uploadTransfers = 1;
    S3ObjectStore store(configured);
    std::stop_source stop;
    proxy.next(S3FaultProxy::DELAY, 1, 5s);
    auto cleanup = std::async(std::launch::async, [&] {
      try {
        if (listing) store.list(prefix, '/', {}, stop.get_token(), ObjectStore::Condition::CLEANUP);
        else store.remove(prefix + "old", stop.get_token());
      } catch (const ObjectStoreError& error) {
        EXPECT_EQ(Kind::CANCELLED, error.kind());
      }
    });
    auto cancel = scope_guard([&] { stop.request_stop(); });
    ASSERT_TRUE(waitForCache([&] { return proxy.requests() == 1; }));
    auto data = std::as_bytes(std::span(payload));
    auto condition = ObjectStore::Condition::createOnly();
    EXPECT_EQ(ObjectStore::Outcome::APPLIED, store.put(prefix + newUuid(), data, condition).outcome);
    condition.admission = ObjectStore::Condition::CONTROL;
    EXPECT_EQ(ObjectStore::Outcome::APPLIED, store.put(prefix + newUuid(), data, condition).outcome);
    EXPECT_EQ(std::future_status::timeout, cleanup.wait_for(0ms));
  }
}

TEST_F(S3IntegrationTest, CancellingMultipartUploadSendsAbort) {
  if (!bucket_test::proxyOrigin()) GTEST_SKIP() << "the forwarding fixture needs an HTTP origin";
  S3FaultProxy proxy(options.endpoint);
  S3ObjectStore store(via(proxy));
  RAMDir dir;
  std::string data((8 << 20) + 5, 'a');
  dir.publishFile("source", std::as_bytes(std::span(data)), Directory::PublishMode::CREATE_ONLY);
  std::stop_source stop;
  UploadWorkers onePart(store, {.bulkBytes = objectUploadPartBytes(data.size())});
  UploadCheck check;
  check.confirmed = [&](uint64_t size) {
    EXPECT_EQ(8u << 20, size);
    stop.request_stop();
  };
  auto key = prefix + "cancelled-parts";
  EXPECT_THROW(uploadOrReuseObject(onePart, key, *dir.openSource("source"), stop.get_token(), check), ObjectStoreError);
  EXPECT_EQ(4u, proxy.requests()); // HEAD, begin, first part, and abort.
  EXPECT_FALSE(fixture->probe(key));
}

TEST(S3ObjectStoreTest, WriteErrorsKeepCredentialsAndPayloadOutOfDiagnostics) {
  S3FaultProxy proxy;
  S3ObjectStore store(protocolOptions(proxy.endpoint()), std::make_shared<TestCredentials>());
  proxy.respond(403, "<Error><Code>AccessDenied</Code><Message>test-access-marker test-secret-marker "
                     "test-session-marker private-payload</Message></Error>");
  try {
    store.put(sample, std::as_bytes(std::span("private-payload", 15)), ObjectStore::Condition::createOnly());
    ADD_FAILURE() << "expected an S3 write error";
  } catch (const ObjectStoreError& error) {
    EXPECT_EQ(Kind::CONFIGURATION, error.kind());
    EXPECT_EQ("S3 403 AccessDenied (bucket example-bucket, key sample)", std::string_view(error.what()));
  }
}

TEST(S3ObjectStoreTest, LastOwnerCanBeReleasedInCompletion) {
  S3FaultProxy proxy;
  proxy.next(S3FaultProxy::UNAVAILABLE);
  auto options = protocolOptions(proxy.endpoint());
  options.maxAttempts = 1;
  auto store = std::make_shared<S3ObjectStore>(options, std::make_shared<TestCredentials>());
  auto* transport = store.get();
  std::array<char, length> bytes = {};
  std::promise<std::exception_ptr> done;
  auto result = done.get_future();
  // The reactor owns the accepted request before the final reference is moved into the callback.
  transport->getRange({sample, {}, payload.size(), {offset, length, bytes.data()}},
      std::make_unique<Finish>([last = std::move(store), done = std::move(done)](std::exception_ptr error) mutable {
        last.reset();
        done.set_value(std::move(error));
      }));
  checkError(result.get(), Kind::RETRY_EXHAUSTED);
}

} // namespace
} // namespace luxir::test
