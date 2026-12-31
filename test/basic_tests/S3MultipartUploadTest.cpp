// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/FileIOException.h"
#include "luxir/store/FSDirectory.h"
#include "luxir/store/object/Crc64Nvme.h"
#include "luxir/store/object/ObjectReadSource.h"
#include "luxir/store/object/ObjectUpload.h"
#include "luxir/store/object/S3List.h"
#include "test/BucketTestUtils.h"
#include "test/S3FaultProxy.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <future>
#include <oneapi/tbb/task_arena.h>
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

  void SetUp() override {
    if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
    options = testS3Options();
    if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
    origin = std::make_unique<S3ObjectStore>(options);
    proxy = std::make_unique<Proxy>(options.endpoint);
    options.endpoint = proxy->endpoint();
    options.maxAttempts = 1;
    options.retryBase = 10ms;
    options.throttleBase = 10ms;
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
    auto session = createObject(store, key, UploadLane::BULK, stop);
    appendUpload(session, data);
    EXPECT_EQ(XXH3_64bits(data.data(), data.size()), session.seal());
    session.finish();
  }

  void uploadSmall(S3ObjectStore& store, std::string_view key, std::string_view payload) {
    auto session = createObject(store, key, UploadLane::FOREGROUND);
    appendUpload(session, payload);
    session.seal();
    session.finish();
  }

  void expectStored(std::string_view key) {
    auto checksum = origin->checksum(key);
    ASSERT_TRUE(checksum);
    EXPECT_EQ(data.size(), checksum->size);
    EXPECT_EQ(Crc64Nvme::digest(bytes(data)), checksum->crc64nvme);
  }
};

TEST_F(S3MultipartUploadTest, AmbiguousBeginIsRepeatedAndOnlyTheWinnerIsUsed) {
  options.maxAttempts = 3;
  struct Case {
    Proxy::Fault fault;
    unsigned status = 0;
    const char* code = "";
    bool ambiguous = true; // The failed attempt may have opened an upload.
  };
  int number = 0;
  for (auto [fault, status, code, ambiguous] : {Case{Proxy::UNAVAILABLE}, Case{Proxy::TIMED_OUT},
       Case{Proxy::RESPONSE, 400, "RequestTimeout"}, Case{Proxy::CLOSE_BEFORE_REPLY}, Case{Proxy::LOSE_REPLY},
       Case{Proxy::RESPONSE, 503, "ServiceUnavailable"}, Case{Proxy::THROTTLED, 0, "", false},
       Case{Proxy::RESPONSE, 503, "SlowDown", false}}) {
    SCOPED_TRACE(number);
    auto key = prefix + std::to_string(number++);
    S3ObjectStore store(options);
    proxy->next(post(key, true), fault, status, std::string("<Error><Code>") + code + "</Code></Error>");
    ASSERT_NO_THROW(upload(store, key));
    EXPECT_EQ(ambiguous ? 1u : 0u, store.stats().ambiguousBegins);
    auto requests = requestsFor(key);
    std::vector<Proxy::Request> begins;
    std::ranges::copy_if(requests, std::back_inserter(begins), &Proxy::Request::uploads);
    ASSERT_EQ(2u, begins.size());
    EXPECT_EQ(fault == Proxy::LOSE_REPLY, !begins[0].initiatedId.empty());
    ASSERT_FALSE(begins[1].initiatedId.empty());
    EXPECT_NE(begins[0].initiatedId, begins[1].initiatedId);
    size_t sent = 0;
    for (const auto& request : requests) {
      if (request.uploadId.empty()) continue;
      EXPECT_EQ(s3::encode(begins[1].initiatedId), request.uploadId) << request.method;
      ++sent;
    }
    EXPECT_EQ(3u, sent); // Two parts and Complete.
    expectStored(key);
  }
}

TEST_F(S3MultipartUploadTest, BeginExhaustionSendsNoParts) {
  options.maxAttempts = 3;
  S3ObjectStore store(options);
  auto key = prefix + "exhausted";
  for (int attempt = 0; attempt < 3; ++attempt) proxy->next(post(key, true), Proxy::UNAVAILABLE);
  try { upload(store, key); ADD_FAILURE() << "expected the retry budget to run out"; }
  catch (const ObjectStoreError& e) { EXPECT_EQ(Kind::RETRY_EXHAUSTED, e.kind()); }
  EXPECT_EQ(3u, store.stats().ambiguousBegins);
  EXPECT_EQ(3u, proxy->counts().posts);
  EXPECT_EQ(0u, proxy->counts().puts);
  EXPECT_EQ(0u, proxy->counts().aborts);
  EXPECT_FALSE(origin->probe(key));
}

TEST_F(S3MultipartUploadTest, LostCompleteIsProvenThroughARetriedHead) {
  options.maxAttempts = 3;
  S3ObjectStore store(options);
  auto key = prefix + "proof";
  auto complete = post(key, false);
  proxy->next(complete, Proxy::LOSE_REPLY);
  complete.attempt = 2; // S3 can answer a repeated Complete as if the upload never existed.
  proxy->next(complete, Proxy::RESPONSE, 404, "<Error><Code>NoSuchUpload</Code></Error>");
  proxy->next(match("HEAD", key), Proxy::UNAVAILABLE);
  ASSERT_NO_THROW(upload(store, key));
  std::vector<unsigned> proofs;
  for (const auto& request : requestsFor(key)) {
    if (request.checksumHead) proofs.push_back(request.injectedStatus ? request.injectedStatus : request.upstreamStatus);
  }
  EXPECT_EQ((std::vector<unsigned>{503, 200}), proofs);
  expectStored(key);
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
    // The failed proof read is a 500: a 503 on HEAD would wait as a throttle and then succeed.
    bool failed = proof == Proxy::UNAVAILABLE;
    if (!absent && proof != Proxy::LOSE_REPLY) {
      proxy->next(match("HEAD", key), failed ? Proxy::RESPONSE : proof, failed ? 500 : 0);
    }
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

// The reply to a Complete is lost and its replay is told that the upload is gone. The key stays unknown,
// and only an object that is absent, or a proof read that ran out of retries, allows a new output file.
TEST_F(S3MultipartUploadTest, LostCompleteAllowsAFreshOutputOnlyWithoutAnObject) {
  options.maxAttempts = 2;
  enum Verdict { STORED, DAMAGED, FRESH, UNKNOWN };
  struct Case {
    Verdict verdict;
    bool applied = false;                   // The first Complete reached the bucket before its reply was lost.
    std::optional<Proxy::Fault> proof = {}; // What the checksum HEAD meets, once or for both attempts of a 500.
    unsigned proofStatus = 0;
    unsigned replay = 404;                  // The envelope of the replay's NoSuchUpload.
    bool coded = true;                      // Whether the replay's 404 names NoSuchUpload.
  };
  int number = 0;
  for (auto [verdict, applied, proof, proofStatus, replay, coded] : {
           Case{FRESH}, Case{FRESH, false, {}, 0, 200}, Case{FRESH, false, Proxy::RESPONSE, 500},
           Case{FRESH, true, Proxy::RESPONSE, 500}, Case{STORED, true}, Case{DAMAGED, true, Proxy::WRONG_CHECKSUM},
           Case{DAMAGED, true, Proxy::WRONG_LENGTH}, Case{UNKNOWN, true, Proxy::OMIT_CHECKSUM},
           Case{UNKNOWN, true, Proxy::COMPOSITE_CHECKSUM}, Case{UNKNOWN, false, Proxy::RESPONSE, 501},
           Case{UNKNOWN, false, Proxy::RESPONSE, 403}, Case{UNKNOWN, false, Proxy::DELAY},
           Case{UNKNOWN, false, {}, 0, 404, false}}) {
    SCOPED_TRACE(number);
    S3ObjectStore store(options);
    auto key = prefix + "lost-" + std::to_string(number++);
    auto before = proxy->counts();
    auto paused = proxy->pausedRequests();
    auto complete = post(key, false);
    complete.attempt = 1;
    proxy->next(complete, applied ? Proxy::LOSE_REPLY : Proxy::CLOSE_BEFORE_REPLY);
    complete.attempt = 2;
    proxy->next(complete, Proxy::RESPONSE, replay, coded ? "<Error><Code>NoSuchUpload</Code></Error>" : "");
    size_t proofs = proofStatus == 500 ? 2 : 1;
    if (proof) for (size_t i = 0; i < proofs; ++i) proxy->next(match("HEAD", key), *proof, proofStatus);
    std::stop_source stop;
    auto result = std::async(std::launch::async, [&] { upload(store, key, stop.get_token()); });
    auto release = scope_guard([&] { proxy->releaseDelayed(); });
    if (proof == Proxy::DELAY) { // Cancelled while the proof read waits.
      ASSERT_TRUE(poll([&] { return proxy->pausedRequests() > paused; }));
      stop.request_stop();
    }
    try {
      result.get();
      EXPECT_EQ(STORED, verdict);
    } catch (const PublicationOutcomeUnknown& e) {
      std::string_view text = e.what();
      EXPECT_EQ(verdict == FRESH ? FileIOException::Retry::FRESH_OUTPUT : FileIOException::Retry::NEVER, e.retry) << text;
      EXPECT_TRUE(verdict == FRESH || verdict == UNKNOWN) << text;
      EXPECT_EQ(verdict == FRESH && !proof, text.ends_with(" proof=absent")) << text;
      EXPECT_EQ(verdict == FRESH && proof, text.ends_with(" proof=retry_exhausted")) << text;
    } catch (const ObjectStoreError& e) {
      EXPECT_EQ(DAMAGED, verdict) << e.what();
      EXPECT_EQ(Kind::DAMAGED, e.kind());
    }
    auto after = proxy->counts();
    EXPECT_EQ(2u, after.posts - before.posts - 1); // Complete and its replay, after Begin.
    EXPECT_EQ(proofs, after.proofHeads - before.proofHeads);
    EXPECT_EQ(proofs, after.heads - before.heads);
    EXPECT_EQ(0u, after.gets - before.gets);
    EXPECT_EQ(1u, after.aborts - before.aborts);
    EXPECT_EQ(0u, after.removes - before.removes);
    EXPECT_EQ(applied, origin->probe(key).has_value());
  }
  // A NoSuchUpload that no unanswered attempt preceded is a plain refusal, on Complete and on a part.
  for (bool part : {false, true}) {
    SCOPED_TRACE(part);
    S3ObjectStore store(options);
    auto key = prefix + (part ? "refused-part" : "refused-complete");
    proxy->next(part ? match("PUT", key) : post(key, false), Proxy::RESPONSE, 404, "<Error><Code>NoSuchUpload</Code></Error>");
    try {
      upload(store, key);
      ADD_FAILURE() << "expected the refusal";
    } catch (const ObjectStoreError& e) { EXPECT_EQ(Kind::CONFIGURATION, e.kind()) << e.what(); }
    EXPECT_FALSE(origin->probe(key));
  }
}

TEST_F(S3MultipartUploadTest, ReuseProofAbortsItsOwnStillOpenUpload) {
  S3ObjectStore store(options);
  auto key = prefix + "reuse";
  RAMDir dir;
  ASSERT_TRUE(dir.publishFile("source", bytes(data), Directory::PublishMode::CREATE_ONLY));
  auto source = dir.openSource("source");
  proxy->next(post(key, false), Proxy::DELAY_AND_DROP);
  auto result = std::async(std::launch::async, [&] {
    uploadOrReuseObject(store, key, *source, {}, {.xxh3 = XXH3_64bits(data.data(), data.size())});
  });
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
    auto session = createObject(store, key, UploadLane::BULK);
    auto source = std::string_view(data);
    appendUpload(session, source.substr(0, objectSinglePutBytes + 1));
    if (!poll([&] { return proxy->pausedRequests() == 1; }, 5s)) {
      throw std::runtime_error("first part did not reach the proxy gate");
    }
    appendUpload(session, source.substr(objectSinglePutBytes + 1));
    session.seal();
    session.finish();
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
      auto held = store.uploadWorkers().stats();
      EXPECT_GT(held.allocatedBytes, 0u);
      EXPECT_EQ(held.allocatedBytes, held.flightBytes);
      EXPECT_EQ(0u, held.tailBytes);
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
    EXPECT_EQ(0u, store.uploadWorkers().stats().flightBytes);
    EXPECT_EQ(0u, store.uploadWorkers().stats().allocatedBytes);
  }
}

TEST_F(S3MultipartUploadTest, SmallPutsRunOnTheirFinishingThreads) {
  S3ObjectStore store(options);
  auto firstKey = prefix + "first";
  auto secondKey = prefix + "second";
  proxy->next(match("PUT", firstKey), Proxy::DELAY);
  proxy->next(match("PUT", secondKey), Proxy::DELAY);
  auto first = std::async(std::launch::async, [&] { uploadSmall(store, firstKey, "first"); });
  auto second = std::async(std::launch::async, [&] { uploadSmall(store, secondKey, "second"); });
  auto release = scope_guard([&] { proxy->releaseDelayed(); });
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 2; }));
  auto held = store.uploadWorkers().stats();
  EXPECT_GT(held.flightBytes, 0u);
  EXPECT_EQ(held.allocatedBytes, held.flightBytes);
  EXPECT_EQ(0u, held.tailBytes);
  proxy->releaseDelayed();
  ASSERT_NO_THROW(first.get());
  ASSERT_NO_THROW(second.get());
  EXPECT_EQ(0u, store.uploadWorkers().stats().allocatedBytes);
}

TEST_F(S3MultipartUploadTest, CancellingAnAppliedSinglePutWithNoReplyKeepsItUnknown) {
  S3ObjectStore store(options);
  auto key = prefix + "cancelled";
  std::stop_source stop;
  proxy->next(match("PUT", key), Proxy::DELAY_REPLY);
  auto result = std::async(std::launch::async, [&] {
    auto output = createObject(store, key, UploadLane::FOREGROUND, stop.get_token());
    appendUpload(output, "small");
    output.seal();
    output.finish();
  });
  auto release = scope_guard([&] { proxy->releaseDelayed(); });
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 1; }));
  ASSERT_EQ(200u, proxy->trace().back().upstreamStatus);
  stop.request_stop();
  EXPECT_THROW(result.get(), PublicationOutcomeUnknown);
  auto observed = origin->getWhole(key, 5);
  ASSERT_TRUE(observed);
  EXPECT_EQ("small", observed->bytes);
  EXPECT_EQ(0u, store.uploadWorkers().stats().allocatedBytes);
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

TEST_F(S3MultipartUploadTest, ForegroundFinishesSmallAndMultipartWhileBulkIsStalled) {
  options.uploadTransfers = 1;
  options.uploadTimeout = 15s;
  options.stallTimeout = 15s;
  S3ObjectStore store(options);
  UploadWorkers workers(store, {.bulkBytes = objectSinglePutBytes, .bulkWorkers = 1});
  auto bulkKey = prefix + "bulk";
  auto foregroundKey = prefix + "foreground";
  auto part = match("PUT", bulkKey);
  part.partNumber = 1;
  proxy->next(part, Proxy::DELAY);
  auto send = [&](std::string_view key, UploadLane lane, std::string_view body) {
    auto output = createObject(workers, key, lane);
    appendUpload(output, body);
    output.seal();
    output.finish();
  };
  auto bulk = std::async(std::launch::async, [&] { send(bulkKey, UploadLane::BULK, data); });
  std::future<void> foreground;
  auto release = scope_guard([&] { proxy->releaseDelayed(); });
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 1; }));
  foreground = std::async(std::launch::async, [&] {
    send(prefix + "small", UploadLane::FOREGROUND, "small");
    send(foregroundKey, UploadLane::FOREGROUND, data);
  });
  ASSERT_EQ(std::future_status::ready, foreground.wait_for(8s));
  ASSERT_NO_THROW(foreground.get());
  auto small = origin->getWhole(prefix + "small", 5);
  ASSERT_TRUE(small);
  EXPECT_EQ("small", small->bytes);
  expectStored(foregroundKey);
  EXPECT_FALSE(origin->probe(bulkKey));
  proxy->releaseDelayed();
  ASSERT_NO_THROW(bulk.get());
  expectStored(bulkKey);
}

TEST_F(S3MultipartUploadTest, ForegroundFullPartDrainsBeforeAnotherTinyPut) {
  S3ObjectStore store(options);
  auto firstKey = prefix + "first";
  auto fullKey = prefix + "full";
  auto laterKey = prefix + "later";
  auto part = match("PUT", fullKey);
  part.partNumber = 1;
  proxy->next(match("PUT", firstKey), Proxy::DELAY);
  proxy->next(part, Proxy::DELAY);
  auto first = std::async(std::launch::async, [&] { uploadSmall(store, firstKey, "first"); });
  std::future<void> full, later;
  auto release = scope_guard([&] { proxy->releaseDelayed(); });
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 1; }));
  full = std::async(std::launch::async, [&] {
    auto output = createObject(store, fullKey, UploadLane::FOREGROUND);
    appendUpload(output, data);
    output.seal();
    output.finish();
  });
  ASSERT_TRUE(poll([&] { return store.uploadWorkers().stats().waitingForFlight == 1; }));
  later = std::async(std::launch::async, [&] { uploadSmall(store, laterKey, "later"); });
  ASSERT_TRUE(poll([&] { return store.uploadWorkers().stats().waitingForFlight == 2; }));
  proxy->releaseDelayed(1);
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 2; }));
  EXPECT_TRUE(requestsFor(laterKey).empty());
  proxy->releaseDelayed();
  ASSERT_NO_THROW(first.get());
  ASSERT_NO_THROW(full.get());
  ASSERT_NO_THROW(later.get());
  expectStored(fullKey);
}

TEST_F(S3MultipartUploadTest, OneWorkerArenaResumesWhenFlightCreditReturns) {
  S3ObjectStore store(options);
  UploadWorkers workers(store, {.bulkBytes = objectSinglePutBytes, .bulkWorkers = 1});
  auto key = prefix + "one-worker";
  auto part = match("PUT", key);
  part.partNumber = 1;
  proxy->next(part, Proxy::DELAY);
  oneapi::tbb::task_arena arena(1);
  auto result = std::async(std::launch::async, [&] {
    arena.execute([&] {
      auto output = createObject(workers, key, UploadLane::BULK);
      appendUpload(output, data);
      output.seal();
      output.finish();
    });
  });
  auto release = scope_guard([&] { proxy->releaseDelayed(); });
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 1; }));
  EXPECT_EQ(objectSinglePutBytes, workers.stats().flightBytes);
  EXPECT_EQ(std::future_status::timeout, result.wait_for(0s));
  proxy->releaseDelayed();
  ASSERT_EQ(std::future_status::ready, result.wait_for(8s));
  ASSERT_NO_THROW(result.get());
  expectStored(key);
  EXPECT_EQ(0u, workers.stats().flightBytes);
}

TEST_F(S3MultipartUploadTest, FlightCreditReturnsOnCancelAndFailure) {
  S3ObjectStore store(options);
  UploadWorkers workers(store, {.bulkBytes = objectSinglePutBytes, .bulkWorkers = 1});
  for (bool cancel : {true, false}) {
    SCOPED_TRACE(cancel);
    auto key = prefix + std::to_string(cancel);
    auto part = match("PUT", key);
    part.partNumber = 1;
    auto paused = proxy->pausedRequests();
    proxy->next(part, cancel ? Proxy::DELAY_AND_DROP : Proxy::DELAY, cancel ? 0 : 503);
    auto output = createObject(workers, key, UploadLane::BULK);
    auto release = scope_guard([&] { output.cancel(); proxy->releaseDelayed(); });
    appendUpload(output, data);
    ASSERT_TRUE(poll([&] { return proxy->pausedRequests() > paused; }));
    EXPECT_EQ(objectSinglePutBytes, workers.stats().flightBytes);
    if (cancel) output.cancel();
    else proxy->releaseDelayed();
    ASSERT_TRUE(poll([&] { return workers.stats().flightBytes == 0; }));
    auto expectFailure = [&](auto call) {
      try { call(); ADD_FAILURE() << "upload should fail"; }
      catch (const ObjectStoreError& e) {
        EXPECT_EQ(cancel ? Kind::CANCELLED : Kind::RETRY_EXHAUSTED, e.kind());
        if (!cancel) {
          EXPECT_NE(std::string_view::npos, std::string_view(e.what()).find("503"));
        }
      }
    };
    expectFailure([&] { output.checkFailure(); });
    expectFailure([&] { output.writable(); });
    expectFailure([&] { output.finish(); });
    EXPECT_EQ(0u, workers.stats().tailBytes);
    EXPECT_EQ(0u, workers.stats().allocatedBytes);
    EXPECT_EQ(objectSinglePutBytes, workers.stats().peakFlightBytes);
    EXPECT_FALSE(origin->probe(key));
  }
  EXPECT_EQ(2u, proxy->counts().aborts);
}

TEST_F(S3MultipartUploadTest, KnownWideSourcesAllocateOnlyAfterAdmission) {
  auto size = objectSinglePutBytes * ObjectStore::maxParts + 1;
  auto width = objectUploadPartBytes(size);
  ASSERT_EQ(objectSinglePutBytes + 1, width);
  Temp scratch;
  std::filesystem::create_directories(scratch.path);
  for (auto name : {"first", "second"}) {
    auto path = scratch.path / name;
    { std::ofstream out(path); ASSERT_TRUE(out); }
    std::filesystem::resize_file(path, size);
  }
  FSDirectory dir(scratch.path);
  auto firstSource = dir.openSource("first");
  auto secondSource = dir.openSource("second");
  ASSERT_TRUE(firstSource);
  ASSERT_TRUE(secondSource);

  S3ObjectStore store(options);
  UploadWorkers workers(store, {.bulkBytes = width - 1, .bulkWorkers = 1});
  auto firstKey = prefix + "first";
  auto secondKey = prefix + "second";
  auto part = match("PUT", firstKey);
  part.partNumber = 1;
  proxy->next(part, Proxy::DELAY_AND_DROP);
  std::stop_source firstStop, secondStop;
  auto first = std::async(std::launch::async, [&] {
    uploadOrReuseObject(workers, firstKey, *firstSource, firstStop.get_token());
  });
  std::future<void> second;
  auto release = scope_guard([&] {
    firstStop.request_stop();
    secondStop.request_stop();
    proxy->releaseDelayed();
  });
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 1; }));
  ASSERT_TRUE(poll([&] { return workers.stats().waitingForFlight == 1; }));
  second = std::async(std::launch::async, [&] {
    uploadOrReuseObject(workers, secondKey, *secondSource, secondStop.get_token());
  });
  ASSERT_TRUE(poll([&] { return workers.stats().waitingForFlight == 2; }));
  auto held = workers.stats();
  EXPECT_EQ(width, held.allocatedBytes);
  EXPECT_EQ(width, held.flightBytes);
  EXPECT_EQ(0u, held.tailBytes);
  EXPECT_FALSE(std::ranges::any_of(requestsFor(secondKey), &Proxy::Request::uploads));
  auto firstRequests = requestsFor(firstKey);
  auto firstPart = std::ranges::find(firstRequests, 1u, &Proxy::Request::partNumber);
  ASSERT_NE(firstRequests.end(), firstPart);
  EXPECT_EQ(width, firstPart->length);

  secondStop.request_stop();
  ASSERT_EQ(std::future_status::ready, second.wait_for(3s));
  EXPECT_THROW(second.get(), ObjectStoreError);
  EXPECT_EQ(width, workers.stats().allocatedBytes);
  firstStop.request_stop();
  EXPECT_THROW(first.get(), ObjectStoreError);
  auto recovered = workers.stats();
  EXPECT_EQ(width, recovered.peakFlightBytes);
  EXPECT_EQ(0u, recovered.flightBytes);
  EXPECT_EQ(0u, recovered.tailBytes);
  EXPECT_EQ(0u, recovered.allocatedBytes);
  EXPECT_EQ(0u, recovered.waitingForFlight);
  EXPECT_EQ(1u, proxy->counts().aborts);
  EXPECT_EQ(1u, proxy->counts().posts);
}

TEST_F(S3MultipartUploadTest, CancelsAnAdmissionWaitAndUnwindsAnActivePart) {
  S3ObjectStore store(options);
  UploadWorkers workers(store, {.bulkBytes = objectSinglePutBytes, .bulkWorkers = 1});
  auto firstKey = prefix + "active";
  auto part = match("PUT", firstKey);
  part.partNumber = 1;
  proxy->next(part, Proxy::DELAY_AND_DROP);
  std::optional<ObjectUpload> first(createObject(workers, firstKey, UploadLane::BULK));
  auto second = createObject(workers, prefix + "waiting", UploadLane::BULK);
  std::future<void> producer;
  auto release = scope_guard([&] { second.cancel(); proxy->releaseDelayed(); });
  appendUpload(*first, data);
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 1; }));
  producer = std::async(std::launch::async, [&] { appendUpload(second, data); });
  ASSERT_TRUE(poll([&] { return workers.stats().waitingForFlight == 1; }));
  second.cancel();
  ASSERT_EQ(std::future_status::ready, producer.wait_for(3s));
  EXPECT_THROW(producer.get(), ObjectStoreError);
  EXPECT_EQ(objectSinglePutBytes, workers.stats().flightBytes);
  auto aborts = proxy->counts().aborts;
  first.reset();
  EXPECT_EQ(aborts + 1, proxy->counts().aborts);
  EXPECT_EQ(0u, workers.stats().flightBytes);
  EXPECT_THROW(second.finish(), ObjectStoreError);
  EXPECT_EQ(2u, proxy->counts().aborts);
  EXPECT_EQ(2u, proxy->counts().posts);
  EXPECT_EQ(0u, workers.stats().allocatedBytes);
  EXPECT_EQ(0u, workers.stats().tailBytes);
}

TEST_F(S3MultipartUploadTest, TakenMultipartNameChecksTheSourceWithABoundedBuffer) {
  auto key = prefix + "taken-source";
  auto installed = origin->put(key, bytes(data), ObjectStore::Condition::createOnly());
  ASSERT_EQ(Outcome::APPLIED, installed.outcome);
  auto store = std::make_shared<S3ObjectStore>(options);
  ObjectReadSource source(store, {"s3", options.bucket, key, installed.version}, data.size());
  proxy->next(match("GET", key), Proxy::DELAY);
  auto copy = std::async(std::launch::async, [&] { uploadOrReuseObject(*store, key, source); });
  auto release = scope_guard([&] { proxy->releaseDelayed(); });
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 1; }));
  auto held = store->uploadWorkers().stats();
  EXPECT_GT(held.allocatedBytes, 0u);
  EXPECT_LE(held.allocatedBytes, 1u << 20);
  EXPECT_EQ(held.allocatedBytes, held.flightBytes);
  EXPECT_EQ(0u, held.tailBytes);
  proxy->releaseDelayed();
  ASSERT_NO_THROW(copy.get());
  EXPECT_EQ(1u, proxy->counts().proofHeads);
  EXPECT_EQ(0u, proxy->counts().puts);
  EXPECT_EQ(0u, proxy->counts().posts);
  EXPECT_EQ(0u, store->uploadWorkers().stats().allocatedBytes);
}

TEST_F(S3MultipartUploadTest, SourceReadErrorKeepsTheEarlierPartFailure) {
  auto sourceKey = prefix + "source";
  auto targetKey = prefix + "target";
  auto installed = origin->put(sourceKey, bytes(data), ObjectStore::Condition::createOnly());
  ASSERT_EQ(Outcome::APPLIED, installed.outcome);
  Proxy sourceProxy(testS3Options().endpoint);
  auto sourceOptions = options;
  sourceOptions.endpoint = sourceProxy.endpoint();
  auto sourceStore = std::make_shared<S3ObjectStore>(sourceOptions);
  ObjectReadSource source(sourceStore, {"s3", options.bucket, sourceKey, installed.version}, data.size());
  S3ObjectStore store(options);
  auto part = match("PUT", targetKey);
  part.partNumber = 1;
  proxy->next(part, Proxy::DELAY, 503);
  auto secondRead = match("GET", sourceKey);
  secondRead.attempt = 2;
  sourceProxy.next(secondRead, Proxy::DELAY, 403);
  auto copy = std::async(std::launch::async, [&] { uploadOrReuseObject(store, targetKey, source); });
  auto release = scope_guard([&] { proxy->releaseDelayed(); sourceProxy.releaseDelayed(); });
  ASSERT_TRUE(poll([&] { return proxy->pausedRequests() == 1 && sourceProxy.pausedRequests() == 1; }));
  EXPECT_EQ(data.size(), store.uploadWorkers().stats().flightBytes);
  proxy->releaseDelayed();
  ASSERT_TRUE(poll([&] { return store.uploadWorkers().stats().flightBytes == data.size() - objectSinglePutBytes; }));
  sourceProxy.releaseDelayed();
  try { copy.get(); ADD_FAILURE() << "upload should fail"; }
  catch (const ObjectStoreError& e) {
    EXPECT_EQ(Kind::RETRY_EXHAUSTED, e.kind());
    EXPECT_NE(std::string_view::npos, std::string_view(e.what()).find("503"));
  }
  EXPECT_EQ(1u, proxy->counts().aborts);
  EXPECT_EQ(1u, proxy->counts().posts);
  EXPECT_EQ(0u, store.uploadWorkers().stats().allocatedBytes);
}

} // namespace
} // namespace luxir::test
