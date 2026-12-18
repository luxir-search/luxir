// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/FileIOException.h"
#include "luxir/store/object/Crc64Nvme.h"
#include "luxir/store/object/ObjectUpload.h"
#include "luxir/store/object/S3List.h"
#include "test/BucketTestUtils.h"
#include "test/S3FaultProxy.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <future>
#include <set>
#include <xxhash.h>

namespace luxir::test {
namespace {
using namespace bucket_test;
using Proxy = S3FaultProxy;
using Kind = ObjectStoreError::Kind;
using Outcome = ObjectStore::Outcome;

std::span<const std::byte> bytes(std::string_view value) { return std::as_bytes(std::span(value)); }

class S3MultipartUploadTest : public testing::Test {
protected:
  S3Options options;
  std::unique_ptr<S3ObjectStore> origin;
  std::unique_ptr<Proxy> proxy;
  std::string prefix = "multipart-test-" + newUuid() + '/';
  std::string data = std::string(objectSinglePutBytes, 'a') + "second part";
  uint64_t xxh3 = XXH3_64bits(data.data(), data.size());

  void SetUp() override {
    if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
    options = testS3Options();
    if (!options.endpoint.starts_with("http://")) GTEST_SKIP() << "the proxy needs an HTTP origin";
    origin = std::make_unique<S3ObjectStore>(options);
    proxy = std::make_unique<Proxy>(options.endpoint);
    options.endpoint = proxy->endpoint();
    options.maxAttempts = 1;
    options.retryBase = 10ms;
  }

  void TearDown() override {
    if (!proxy) return;
    for (const auto& request : proxy->trace()) {
      if (request.initiatedId.empty()) continue;
      // The wire log can recover an ID whose reply never reached ObjectUpload.
      try { origin->abortUpload({request.path.substr(options.bucket.size() + 2), request.initiatedId}); }
      catch (const std::exception& e) { ADD_FAILURE() << e.what(); }
    }
    clean(*origin, prefix);
  }

  Proxy::Match match(std::string_view method, std::string_view key) const {
    return {.method = std::string(method), .path = '/' + options.bucket + '/' + std::string(key)};
  }

  Proxy::Match post(std::string_view key, bool begin) const {
    auto selector = match("POST", key);
    selector.uploads = begin;
    return selector;
  }

  std::vector<Proxy::Request> requestsFor(std::string_view key) {
    auto path = match("", key).path;
    auto requests = proxy->trace();
    std::erase_if(requests, [&](const auto& request) { return request.path != path; });
    return requests;
  }

  void upload(S3ObjectStore& store, std::string_view key, std::stop_token stop = {}) {
    createObject(store, key, data.size(), [&](uint64_t offset, std::span<std::byte> target, std::stop_token) {
      std::memcpy(target.data(), data.data() + offset, target.size());
    }, xxh3, stop);
  }

  void uploadSmall(S3ObjectStore& store, std::string_view key, std::string_view payload) {
    createObject(store, key, payload.size(), [&](uint64_t offset, std::span<std::byte> dest, std::stop_token) {
      std::memcpy(dest.data(), payload.data() + offset, dest.size());
    }, XXH3_64bits(payload.data(), payload.size()));
  }

  void expectStored(std::string_view key) {
    auto checksum = origin->checksum(key);
    ASSERT_TRUE(checksum);
    EXPECT_EQ(data.size(), checksum->size);
    EXPECT_EQ(Crc64Nvme::digest(bytes(data)), checksum->crc64nvme);
  }
};

TEST_F(S3MultipartUploadTest, LostBeginWithoutIdIsNeverReplayed) {
  options.maxAttempts = 3;
  for (auto fault : {Proxy::DELAY_AND_DROP, Proxy::LOSE_REPLY}) {
    SCOPED_TRACE(fault);
    auto key = prefix + std::to_string(fault);
    S3ObjectStore store(options);
    proxy->next(post(key, true), fault);
    auto paused = proxy->pausedRequests();
    auto result = std::async(std::launch::async, [&] { upload(store, key); });
    auto release = scope_guard([&] { proxy->releaseDelayed(); });
    if (fault == Proxy::DELAY_AND_DROP) {
      ASSERT_TRUE(poll([&] { return proxy->pausedRequests() > paused; }));
      EXPECT_FALSE(origin->probe(key));
      proxy->releaseDelayed();
    }
    EXPECT_THROW(result.get(), ObjectStoreError);
    auto request = proxy->trace().back();
    EXPECT_TRUE(request.uploads);
    EXPECT_EQ(1u, request.attempt);
    EXPECT_EQ(fault == Proxy::LOSE_REPLY ? 200u : 0u, request.upstreamStatus);
    EXPECT_EQ(fault == Proxy::LOSE_REPLY, !request.initiatedId.empty());
    EXPECT_FALSE(origin->probe(key));
  }
  EXPECT_EQ(2u, proxy->counts().posts);
  EXPECT_EQ(0u, proxy->counts().aborts);
  EXPECT_EQ(0u, proxy->counts().puts);
}

TEST_F(S3MultipartUploadTest, PartReplaysTheSameBytesAndIdentity) {
  options.maxAttempts = 3;
  S3ObjectStore store(options);
  auto key = prefix + "part";
  auto part = match("PUT", key);
  part.partNumber = 1;
  part.attempt = 1;
  proxy->next(part, Proxy::DELAY_AND_DROP);
  auto result = std::async(std::launch::async, [&] { upload(store, key); });
  auto release = scope_guard([&] { proxy->releaseDelayed(); });
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 1; }));
  auto requests = proxy->trace();
  auto first = std::ranges::find(requests, 1u, &Proxy::Request::partNumber);
  ASSERT_NE(requests.end(), first);
  ASSERT_FALSE(first->uploadId.empty());
  part.uploadId = first->uploadId;
  part.attempt = 2;
  proxy->next(part, Proxy::LOSE_REPLY);
  proxy->releaseDelayed();
  ASSERT_NO_THROW(result.get());
  auto expected = Crc64Nvme::digest(bytes(data).first(objectSinglePutBytes));
  size_t attempts = 0;
  for (const auto& request : proxy->trace()) {
    if (request.partNumber != 1) continue;
    EXPECT_EQ(++attempts, request.attempt);
    EXPECT_EQ(first->uploadId, request.uploadId);
    EXPECT_EQ(objectSinglePutBytes, request.length);
    EXPECT_EQ(expected, request.bodyCrc);
    EXPECT_EQ(attempts == 1 ? 0u : 200u, request.upstreamStatus);
  }
  EXPECT_EQ(3u, attempts);
  EXPECT_EQ(0u, proxy->counts().heads);
  EXPECT_EQ(0u, proxy->counts().aborts);
  expectStored(key);
}

TEST_F(S3MultipartUploadTest, CompleteProofUsesOneChecksumHead) {
  for (auto proof : {Proxy::LOSE_REPLY, Proxy::DELAY_AND_DROP, Proxy::OMIT_CHECKSUM, Proxy::COMPOSITE_CHECKSUM,
                     Proxy::UNAVAILABLE, Proxy::WRONG_CHECKSUM, Proxy::WRONG_LENGTH}) {
    SCOPED_TRACE(proof);
    S3ObjectStore store(options);
    auto key = prefix + std::to_string(proof);
    auto before = proxy->counts();
    bool absent = proof == Proxy::DELAY_AND_DROP;
    proxy->next(post(key, false), absent ? Proxy::DELAY_AND_DROP : Proxy::LOSE_REPLY);
    if (!absent && proof != Proxy::LOSE_REPLY) proxy->next(match("HEAD", key), proof);
    auto paused = proxy->pausedRequests();
    auto result = std::async(std::launch::async, [&] { upload(store, key); });
    auto release = scope_guard([&] { proxy->releaseDelayed(); });
    if (absent) {
      ASSERT_TRUE(poll([&] { return proxy->pausedRequests() > paused; }));
      EXPECT_FALSE(origin->probe(key));
      proxy->releaseDelayed();
    }
    if (proof == Proxy::LOSE_REPLY) {
      EXPECT_NO_THROW(result.get());
    } else if (proof == Proxy::WRONG_CHECKSUM || proof == Proxy::WRONG_LENGTH) {
      try { result.get(); ADD_FAILURE() << "expected a proof mismatch"; }
      catch (const ObjectStoreError& e) { EXPECT_EQ(Kind::DAMAGED, e.kind()); }
    } else {
      EXPECT_THROW(result.get(), PublicationOutcomeUnknown);
    }
    auto after = proxy->counts();
    EXPECT_EQ(2u, after.posts - before.posts);
    EXPECT_EQ(1u, after.heads - before.heads);
    EXPECT_EQ(1u, after.proofHeads - before.proofHeads);
    EXPECT_EQ(0u, after.gets - before.gets);
    EXPECT_EQ(1u, after.aborts - before.aborts);
    EXPECT_EQ(0u, after.removes - before.removes);
    if (absent) {
      EXPECT_FALSE(origin->probe(key));
    } else expectStored(key);
  }
}

TEST_F(S3MultipartUploadTest, ReuseProofAbortsItsOwnStillOpenUpload) {
  S3ObjectStore store(options);
  auto key = prefix + "reuse";
  RAMDir dir;
  ASSERT_TRUE(dir.publishFile("source", bytes(data), Directory::PublishMode::CREATE_ONLY));
  auto source = dir.openSource("source");
  proxy->next(post(key, false), Proxy::DELAY_AND_DROP);
  auto result = std::async(std::launch::async, [&] { uploadOrReuseObject(store, key, *source, {}, {.xxh3 = xxh3}); });
  auto release = scope_guard([&] { proxy->releaseDelayed(); });
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 1; }));
  ASSERT_EQ(1u, proxy->counts().proofHeads);
  EXPECT_FALSE(origin->probe(key));
  auto winner = origin->put(key, bytes(data), ObjectStore::Condition::createOnly());
  ASSERT_EQ(Outcome::APPLIED, winner.outcome);
  proxy->releaseDelayed();
  ASSERT_NO_THROW(result.get());

  auto requests = requestsFor(key);
  auto begin = std::ranges::find(requests, true, &Proxy::Request::uploads);
  auto abort = std::ranges::find(requests, std::string_view("DELETE"), &Proxy::Request::method);
  ASSERT_NE(requests.end(), begin);
  ASSERT_NE(requests.end(), abort);
  EXPECT_EQ(s3::encode(begin->initiatedId), abort->uploadId);
  EXPECT_EQ(204u, abort->upstreamStatus);
  EXPECT_EQ(2u, proxy->counts().proofHeads);
  EXPECT_EQ(1u, proxy->counts().aborts);
  EXPECT_EQ(0u, proxy->counts().removes);
  auto installed = origin->getWhole(key, data.size());
  ASSERT_TRUE(installed);
  EXPECT_EQ(winner.version, installed->version);
  EXPECT_TRUE(installed->bytes == data);
}

TEST_F(S3MultipartUploadTest, LateCompleteWinsBeforeTheReplay) {
  options.maxAttempts = 2;
  for (auto status : {404u, 412u, 200u}) {
    SCOPED_TRACE(status);
    S3ObjectStore store(options);
    auto key = prefix + std::to_string(status);
    auto before = proxy->counts();
    auto paused = proxy->pausedRequests();
    auto complete = post(key, false);
    complete.attempt = 1;
    proxy->next(complete, Proxy::CLOSE_AND_DELAY);
    complete.attempt = 2;
    auto code = status == 404 ? "NoSuchUpload" : "PreconditionFailed";
    proxy->next(complete, Proxy::DELAY, status, std::string("<Error><Code>") + code + "</Code></Error>");
    auto result = std::async(std::launch::async, [&] { upload(store, key); });
    auto release = scope_guard([&] { proxy->releaseDelayed(); });
    ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == paused + 2; }));
    EXPECT_FALSE(origin->probe(key));
    proxy->releaseDelayed(1);
    ASSERT_TRUE(poll([&] {
      return std::ranges::any_of(requestsFor(key), [](const auto& request) {
        return request.method == "POST" && !request.uploads && request.attempt == 1 && request.upstreamStatus == 200;
      });
    }));
    proxy->releaseDelayed();
    ASSERT_NO_THROW(result.get());
    auto requests = requestsFor(key);
    std::erase_if(requests, [](const auto& request) { return request.method != "POST" || request.uploads; });
    ASSERT_EQ(2u, requests.size());
    EXPECT_EQ(0u, requests[1].upstreamStatus); // The proxy answered the replay.
    EXPECT_EQ(requests[0].uploadId, requests[1].uploadId);
    EXPECT_EQ(requests[0].bodyCrc, requests[1].bodyCrc);
    auto after = proxy->counts();
    EXPECT_EQ(1u, after.proofHeads - before.proofHeads);
    EXPECT_EQ(1u, after.aborts - before.aborts);
    expectStored(key);
  }
}

TEST_F(S3MultipartUploadTest, CompleteCanLandAfterTheCallerReturnsUnknown) {
  for (bool cancel : {false, true}) {
    SCOPED_TRACE(cancel);
    S3ObjectStore store(options);
    auto key = prefix + (cancel ? "cancel" : "absent");
    auto paused = proxy->pausedRequests();
    proxy->next(post(key, false), cancel ? Proxy::DELAY : Proxy::CLOSE_AND_DELAY);
    // Leave abort parked through its deadline so curl cannot replay a stale connection's close.
    proxy->next(match("DELETE", key), Proxy::DELAY_AND_DROP);
    std::stop_source stop;
    auto result = std::async(std::launch::async, [&] { upload(store, key, stop.get_token()); });
    auto release = scope_guard([&] { stop.request_stop(); proxy->releaseDelayed(); });
    ASSERT_TRUE(poll([&] { return proxy->pausedRequests() > paused; }));
    if (cancel) stop.request_stop();
    ASSERT_EQ(std::future_status::ready, result.wait_for(6s));
    EXPECT_THROW(result.get(), PublicationOutcomeUnknown);
    EXPECT_FALSE(origin->probe(key));

    auto requests = requestsFor(key);
    auto proof = std::ranges::find(requests, true, &Proxy::Request::checksumHead);
    if (cancel) {
      EXPECT_EQ(requests.end(), proof); // Cancellation also cancels the proof read.
    } else {
      ASSERT_NE(requests.end(), proof);
      EXPECT_EQ(404u, proof->upstreamStatus);
    }
    auto abort = std::ranges::find(requests, std::string_view("DELETE"), &Proxy::Request::method);
    ASSERT_NE(requests.end(), abort);
    EXPECT_FALSE(abort->uploadId.empty());
    EXPECT_EQ(0u, abort->upstreamStatus);
    ASSERT_EQ(paused + 2, proxy->pausedRequests());
    proxy->releaseDelayed(1);
    ASSERT_TRUE(poll([&] {
      return std::ranges::any_of(requestsFor(key), [](const auto& request) {
        return request.method == "POST" && !request.uploads && request.upstreamStatus == 200;
      });
    }));
    expectStored(key);
  }
  EXPECT_EQ(2u, proxy->counts().aborts);
  EXPECT_EQ(0u, proxy->counts().removes);
}

TEST_F(S3MultipartUploadTest, PartExhaustionDrainsAStalledSiblingBeforeAbort) {
  options.maxAttempts = 2;
  options.uploadTimeout = 20s;
  options.stallTimeout = 30s;
  S3ObjectStore store(options);
  auto key = prefix + "failure";
  auto part = match("PUT", key);
  part.partNumber = 1;
  proxy->next(part, Proxy::DELAY_AND_DROP);
  part.partNumber = 2;
  proxy->next(part, Proxy::UNAVAILABLE);
  proxy->next(part, Proxy::UNAVAILABLE);
  auto result = std::async(std::launch::async, [&] {
    createObject(store, key, data.size(), [&](uint64_t offset, std::span<std::byte> dest, std::stop_token) {
      if (offset && !poll([&] { return proxy->pausedRequests() == 1; }, 5s)) {
        throw std::runtime_error("first part did not reach the proxy gate");
      }
      std::memcpy(dest.data(), data.data() + offset, dest.size());
    }, xxh3);
  });
  auto release = scope_guard([&] { proxy->releaseDelayed(); });
  ASSERT_EQ(std::future_status::ready, result.wait_for(8s));
  try { result.get(); ADD_FAILURE() << "expected part retry exhaustion"; }
  catch (const ObjectStoreError& e) {
    EXPECT_EQ(Kind::RETRY_EXHAUSTED, e.kind());
    EXPECT_TRUE(std::string_view(e.what()).contains("503"));
  }
  auto requests = requestsFor(key);
  auto sibling = std::ranges::find(requests, 1u, &Proxy::Request::partNumber);
  ASSERT_NE(requests.end(), sibling);
  EXPECT_EQ(0u, sibling->upstreamStatus);
  EXPECT_EQ(1, std::ranges::count(requests, 1u, &Proxy::Request::partNumber));
  EXPECT_EQ(2, std::ranges::count(requests, 2u, &Proxy::Request::partNumber));
  auto abort = std::ranges::find(requests, std::string_view("DELETE"), &Proxy::Request::method);
  ASSERT_NE(requests.end(), abort);
  EXPECT_EQ(204u, abort->upstreamStatus);
  EXPECT_EQ(sibling->uploadId, abort->uploadId);
  EXPECT_EQ(1u, proxy->counts().aborts);
  EXPECT_EQ(1u, proxy->counts().posts); // Begin only.
  EXPECT_FALSE(origin->probe(key));
}

TEST_F(S3MultipartUploadTest, AbortUsesItsOwnDeadlineAndPreservesCancellation) {
  options.uploadTimeout = 20s;
  options.stallTimeout = 30s;
  for (auto fault : {Proxy::DELAY_AND_DROP, Proxy::LOSE_REPLY, Proxy::DELAY}) {
    SCOPED_TRACE(fault);
    S3ObjectStore store(options);
    auto key = prefix + std::to_string(fault);
    auto part = match("PUT", key);
    part.partNumber = 1;
    proxy->next(part, Proxy::DELAY_AND_DROP);
    auto pauses = proxy->pausedRequests();
    std::stop_source stop;
    auto result = std::async(std::launch::async, [&] { upload(store, key, stop.get_token()); });
    auto release = scope_guard([&] { stop.request_stop(); proxy->releaseDelayed(); });
    ASSERT_TRUE(poll([&] { return proxy->pausedRequests() > pauses; }));
    auto requests = proxy->trace();
    auto partRequest = std::ranges::find_if(requests, [&](const auto& request) {
      return request.path == part.path && request.partNumber == 1;
    });
    ASSERT_NE(requests.end(), partRequest);
    ASSERT_FALSE(partRequest->uploadId.empty());
    auto abort = match("DELETE", key);
    abort.uploadId = partRequest->uploadId;
    proxy->next(abort, fault);
    stop.request_stop();
    if (fault == Proxy::DELAY_AND_DROP) {
      ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == pauses + 2; }));
      proxy->releaseDelayed();
    }
    ASSERT_EQ(std::future_status::ready, result.wait_for(6s));
    try { result.get(); ADD_FAILURE() << "expected cancellation"; }
    catch (const ObjectStoreError& e) { EXPECT_EQ(Kind::CANCELLED, e.kind()); }
    requests = proxy->trace();
    auto sent = std::ranges::find_if(requests, [&](const auto& request) {
      return request.method == "DELETE" && request.path == abort.path;
    });
    ASSERT_NE(requests.end(), sent);
    EXPECT_EQ(*abort.uploadId, sent->uploadId);
    EXPECT_EQ(fault == Proxy::LOSE_REPLY ? 204u : 0u, sent->upstreamStatus);
    EXPECT_FALSE(origin->probe(key));
  }
  EXPECT_EQ(3u, proxy->counts().aborts);
  EXPECT_EQ(0u, proxy->counts().removes);
}

TEST_F(S3MultipartUploadTest, CompleteErrorsRequireANewUpload) {
  options.maxAttempts = 3;
  S3ObjectStore store(options);
  auto key = prefix + "conflict";
  proxy->next(post(key, false), Proxy::RESPONSE, 200, "<Error><Code>InvalidPart</Code></Error>");
  EXPECT_THROW(upload(store, key), ObjectStoreError);
  proxy->next(post(key, false), Proxy::RESPONSE, 409, "<Error><Code>ConditionalRequestConflict</Code></Error>");
  EXPECT_THROW(upload(store, key), ObjectStoreError);
  EXPECT_FALSE(origin->probe(key));
  EXPECT_EQ(4u, proxy->counts().posts);
  EXPECT_EQ(2u, proxy->counts().aborts);
  ASSERT_NO_THROW(upload(store, key));
  EXPECT_EQ(6u, proxy->counts().posts);
  EXPECT_EQ(6u, proxy->counts().puts);
  EXPECT_EQ(0u, proxy->counts().heads);
  std::set<std::string> sessions;
  auto requests = proxy->trace();
  for (const auto& request : requests) {
    if (!request.initiatedId.empty()) sessions.insert(request.initiatedId);
  }
  ASSERT_EQ(3u, sessions.size());
  for (const auto& id : sessions) {
    auto encoded = s3::encode(id);
    for (uint32_t number : {1u, 2u}) {
      EXPECT_EQ(1, std::ranges::count_if(requests, [&](const auto& request) {
        return request.uploadId == encoded && request.partNumber == number;
      }));
    }
  }
  expectStored(key);
}

TEST_F(S3MultipartUploadTest, FreshCreatesRefuseDefiniteConflictsWithoutProof) {
  options.maxAttempts = 3;
  S3ObjectStore store(options);
  auto key = prefix + "taken";
  ASSERT_NO_THROW(upload(store, key));
  auto before = proxy->counts();
  EXPECT_EQ(2u, before.puts);
  EXPECT_EQ(2u, before.posts);
  EXPECT_EQ(0u, before.heads);
  auto originalLast = data.back();
  for (bool equal : {true, false}) {
    SCOPED_TRACE(equal);
    if (!equal) data.back() = 'x';
    xxh3 = XXH3_64bits(data.data(), data.size());
    try { upload(store, key); ADD_FAILURE() << "expected a definite name conflict"; }
    catch (const ObjectStoreError& e) { EXPECT_EQ(Kind::VERSION_CHANGED, e.kind()); }
  }
  data.back() = originalLast;
  expectStored(key);
  EXPECT_EQ(2u, proxy->counts().aborts);
}

TEST_F(S3MultipartUploadTest, FreshSinglePutReplaysAnIdenticalBodyOnConflict) {
  options.maxAttempts = 2;
  S3ObjectStore store(options);
  auto key = prefix + "small";
  proxy->next(match("PUT", key), Proxy::RESPONSE, 409, "<Error><Code>ConditionalRequestConflict</Code></Error>");
  ASSERT_NO_THROW(uploadSmall(store, key, "small"));
  auto requests = requestsFor(key);
  ASSERT_EQ(2u, requests.size());
  EXPECT_EQ(Crc64Nvme::digest(bytes("small")), requests[0].bodyCrc);
  EXPECT_EQ(requests[0].bodyCrc, requests[1].bodyCrc);
  EXPECT_EQ(200u, requests[1].upstreamStatus);
  EXPECT_EQ(2u, proxy->counts().puts);
  EXPECT_EQ(0u, proxy->counts().posts);
  EXPECT_EQ(0u, proxy->counts().heads);
}

TEST_F(S3MultipartUploadTest, FreshSinglePutUsesBoundedReadbackWithoutAChecksum) {
  for (bool grows : {false, true}) {
    SCOPED_TRACE(grows);
    S3ObjectStore store(options);
    auto key = prefix + (grows ? "grown" : "same");
    auto before = proxy->counts();
    auto paused = proxy->pausedRequests();
    proxy->next(match("PUT", key), Proxy::LOSE_REPLY);
    proxy->next(match("HEAD", key), Proxy::OMIT_CHECKSUM);
    if (grows) proxy->next(match("GET", key), Proxy::DELAY);
    auto result = std::async(std::launch::async, [&] { uploadSmall(store, key, "small"); });
    auto release = scope_guard([&] { proxy->releaseDelayed(); });
    if (grows) {
      ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == paused + 1; }));
      auto original = origin->probe(key);
      ASSERT_TRUE(original);
      ASSERT_EQ(Outcome::APPLIED, origin->put(key, bytes("larger"), ObjectStore::Condition::match(original->version)).outcome);
      proxy->releaseDelayed();
      EXPECT_THROW(result.get(), PublicationOutcomeUnknown);
    } else {
      ASSERT_NO_THROW(result.get());
      auto installed = origin->getWhole(key, 5);
      ASSERT_TRUE(installed);
      EXPECT_EQ("small", installed->bytes);
    }
    auto after = proxy->counts();
    EXPECT_EQ(1u, after.puts - before.puts);
    EXPECT_EQ(2u, after.heads - before.heads);
    EXPECT_EQ(1u, after.proofHeads - before.proofHeads);
    EXPECT_EQ(1u, after.gets - before.gets);
  }
}

TEST_F(S3MultipartUploadTest, ProxyStreamsLargeBodies) {
  S3ObjectStore store(options);
  auto key = prefix + "wide";
  std::string body((32 << 20) + 17, 's');
  body.back() = 'x';
  auto upload = store.beginUpload(key);
  std::array parts{store.putPart(upload, 1, bytes(body))};
  ASSERT_EQ(Outcome::APPLIED, store.completeUpload(upload, parts, {body.size(), parts[0].checksum}).outcome);
  auto received = store.getWhole(key, body.size());
  ASSERT_TRUE(received);
  EXPECT_TRUE(body == received->bytes);
  auto requests = proxy->trace();
  auto part = std::ranges::find(requests, 1u, &Proxy::Request::partNumber);
  ASSERT_NE(requests.end(), part);
  EXPECT_EQ(body.size(), part->length);
  EXPECT_EQ(parts[0].checksum, part->bodyCrc);
}

TEST_F(S3MultipartUploadTest, StartupProbeRejectsAnUnsupportedCompleteCondition) {
  S3ObjectStore store(options);
  auto key = prefix + "probe";
  proxy->next(post(key, false), Proxy::RESPONSE, 200,
              "<CompleteMultipartUploadResult><ETag>\"tag\"</ETag></CompleteMultipartUploadResult>");
  EXPECT_THROW(proveObjectConditions(store, key), ObjectConditionsUnsupported);
  EXPECT_EQ(1u, proxy->counts().aborts);
}

} // namespace
} // namespace luxir::test
