// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/server/Stats.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/cache/CacheDirFactory.h"
#include "test/ColdMergeFixture.h"
#include "test/CollectionHelper.h"
#include "test/NestedTestData.h"
#include "test/SignalGate.h"

#include <fcntl.h>
#include <unistd.h>

namespace luxir::test {
namespace {

using namespace bucket_test;
using Mode = LuxirNode::Mode;
using HoldClock = DeadlineScheduler::Clock;

// Sets the first hold of a store outage for one test, and restores it however the test ends.
struct HoldBase {
  std::chrono::milliseconds saved;
  explicit HoldBase(std::chrono::milliseconds base) : saved(std::exchange(IndexWriter::storeRetryBase, base)) {}
  ~HoldBase() { IndexWriter::storeRetryBase = saved; }
};

// Two committed 5 MiB segments. Their merge stages both and writes one stored file in two parts.
struct OutageWriter {
  HoldBase base;
  ColdMergeBucket bucket;
  Temp scratch;
  LuxirNode writer;
  CollectionHelper helper;
  std::shared_ptr<IndexWriter> index;
  int64_t reserved = 0; // The writer's RAM reservation before any merge.

  explicit OutageWriter(std::chrono::milliseconds hold)
      : base(hold), writer(config(scratch), Mode::PULL), helper(writer), index(helper.getIndexWriter()) {
    largeStoredSchema(writer);
    for (int first : {0, 20}) EXPECT_TRUE(largeStoredBatch(writer, first, 20, true, false).success);
    index->testDrain();
    reserved = writer.getIndexRamBudget().reservedBytes();
  }
  ~OutageWriter() { index->close(); }

  LuxirConfig config(const Temp& scratch) {
    auto config = bucket.config(scratch, 64 * MiB, 64 * MiB);
    config.store.options["s3"]["max-attempts"] = "2";
    return config;
  }

  // The merge's Complete gets no reply, and its replay is told that the upload is gone. With late, the
  // bucket has not seen the first attempt yet and receives it when the proxy releases its delayed requests.
  void loseComplete(bool late = false) {
    S3FaultProxy::Match complete{.method = "POST", .uploads = false, .attempt = 1};
    bucket.proxy.next(complete, late ? S3FaultProxy::CLOSE_AND_DELAY : S3FaultProxy::CLOSE_BEFORE_REPLY);
    complete.attempt = 2;
    bucket.proxy.next(complete, S3FaultProxy::RESPONSE, 404, "<Error><Code>NoSuchUpload</Code></Error>");
  }

  // The Completes of merge outputs in wire order: the lost one, its replay, then the rebuilt output's.
  std::vector<S3FaultProxy::Request> completes() {
    auto requests = bucket.proxy.trace();
    std::erase_if(requests, [](const auto& request) {
      return request.method != "POST" || request.uploads || !request.path.contains("/i/");
    });
    return requests;
  }

  std::string key(const S3FaultProxy::Request& request) { return request.path.substr(bucket.options.bucket.size() + 2); }

  // Whether anything deleted a file of the output that this Complete belonged to. Its Abort names an upload.
  bool outputDeleted(const S3FaultProxy::Request& complete) {
    auto output = complete.path.substr(0, complete.path.rfind('_') + 1);
    return std::ranges::any_of(bucket.proxy.trace(), [&](const auto& request) {
      return request.method == "DELETE" && request.uploadId.empty() && request.path.starts_with(output);
    });
  }

  size_t readerRows() { // Rows that a reader opening the bucket now can search.
    Temp cache;
    auto config = bucket.config(cache, 64 * MiB);
    config.read_only = true;
    config.store.options["s3"].erase("write");
    config.store.options["s3"].erase("merge-stage-bytes");
    LuxirNode reader(config, Mode::PULL);
    return searchRows(reader).size();
  }

  // One exhausted request. A HEAD fails with a 500: its 503 would wait as a throttle and not exhaust.
  void fail(S3FaultProxy::Match match, S3FaultProxy::Fault fault = S3FaultProxy::UNAVAILABLE) {
    bool head = match.method == "HEAD" && fault == S3FaultProxy::UNAVAILABLE;
    for (int attempt = 0; attempt < 2; ++attempt) bucket.proxy.next(match, head ? S3FaultProxy::RESPONSE : fault, head ? 500 : 0);
  }

  // Waits for a merge failure and for the worker to finish with it. Not for a worker held at a gate.
  void failed() {
    EXPECT_TRUE(poll([&] { return index->testLastMergeFailure().has_value(); }));
    index->testDrain();
  }

  void select() { // Wakes merge selection without a write. A wake during a selection would only join it.
    index->setMergeFactor(1000);
    index->testDrain();
    index->setMergeFactor(2);
    index->testDrain();
  }

  // A failed merge leaves its inputs as they were and keeps nothing while the writer waits.
  void expectIdle() {
    EXPECT_FALSE(index->testMergeRunning());
    auto hold = index->testMergeHold();
    EXPECT_EQ(0u, hold.stalls);
    EXPECT_EQ(0u, hold.merging);
    EXPECT_EQ(2u, helper.durableSegmentCount());
    EXPECT_EQ(0, writer.getIndexRamBudget().pendingMergeDemandBytes());
    EXPECT_EQ(reserved, writer.getIndexRamBudget().reservedBytes());
    EXPECT_EQ(0u, writer.collections().objectMergeStageStats()->reserved_bytes);
    EXPECT_TRUE(std::filesystem::is_empty(index->dir.privateTemps));
    api::StatsResponse stats;
    std::pmr::monotonic_buffer_resource memory;
    gatherStats(writer, {}, stats, memory);
    EXPECT_EQ(0u, stats.object_upload_tail_bytes);
    EXPECT_EQ(0u, stats.object_upload_flight_bytes);
  }

  void expectMerged(std::chrono::milliseconds delay = 0ms) { // A successful automatic merge ends the episode.
    ASSERT_TRUE(poll([&] { return helper.durableSegmentCount() == 1; }));
    EXPECT_EQ(delay, index->testMergeHold().delay);
    auto rows = searchRows(writer);
    ASSERT_EQ(40u, rows.size());
    for (int i = 0; i < 40; ++i) EXPECT_TRUE(std::ranges::contains(rows, std::pair(std::to_string(i), std::to_string(i))));
  }
};

// The timer alone starts each retry. Every start is held on arrival, so the hold before it is read at rest.
TEST(DirectWriterTest, VersityAutomaticMergeWaitsOutAnOutage) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  for (bool staging : {false, true}) { // Whether the outage reaches the input copy of the first retry.
    SCOPED_TRACE(staging);
    OutageWriter outage(200ms);
    auto& bucket = outage.bucket;
    auto& index = outage.index;
    SignalGate starts("mergeStart", {2, index.get()}, 2, 3), swaps("mergeSwap", {1, index.get()});
    auto begin = S3FaultProxy::Match{.method = "POST", .uploads = true};
    outage.fail(begin);
    if (!staging) outage.fail(begin);
    index->setMergeFactor(2);

    ASSERT_TRUE(starts.wait(2));
    auto hold = index->testMergeHold();
    EXPECT_EQ(200ms, hold.delay);
    EXPECT_GE(starts.arrival(2), hold.due);
    EXPECT_EQ(0u, hold.stalls);
    if (staging) outage.fail({.method = "HEAD", .proof = false});
    starts.open(2);

    ASSERT_TRUE(starts.wait(3));
    hold = index->testMergeHold();
    EXPECT_EQ(400ms, hold.delay); // Doubled, and no shorter retry ran in between.
    EXPECT_GE(starts.arrival(3), hold.due);
    EXPECT_EQ(0u, hold.stalls);
    EXPECT_EQ(staging ? "stage_inputs" : "segment_merge", index->testLastMergeFailure().value().phase);
    starts.open();

    ASSERT_TRUE(swaps.wait());
    ASSERT_NO_FATAL_FAILURE(outage.expectMerged());
    EXPECT_EQ(3u, starts.calls().size()); // Physical merges. The wire saw two attempts of each failed request.
    EXPECT_EQ(1u, swaps.calls().size());
    std::vector<std::string> refused, begun;
    for (const auto& request : bucket.proxy.trace()) {
      if (request.method != "POST" || !request.uploads || !request.path.contains("/i/")) continue;
      (request.injectedStatus == 503 ? refused : begun).push_back(request.path);
    }
    ASSERT_EQ(staging ? 2u : 4u, refused.size());
    ASSERT_EQ(1u, begun.size());
    EXPECT_EQ(refused[0], refused[1]);
    if (!staging) {
      EXPECT_EQ(refused[2], refused[3]);
      EXPECT_NE(refused[0], refused[2]);
    }
    EXPECT_FALSE(std::ranges::contains(refused, begun[0])); // Every start writes a new output.
  }
}

TEST(DirectWriterTest, VersityMergeOutputFailuresHoldOrPark) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  enum Failure { PART, SMALL_PUT, COMPLETE_UNPROVEN, COMPLETE_PROVEN, COMPLETE_CONFLICT, DENIED, FORCED };
  for (auto failure : {PART, SMALL_PUT, COMPLETE_UNPROVEN, COMPLETE_PROVEN, COMPLETE_CONFLICT, DENIED, FORCED}) {
    SCOPED_TRACE(failure);
    OutageWriter outage(failure == FORCED ? 30000ms : 200ms);
    auto& bucket = outage.bucket;
    auto& index = outage.index;
    SignalGate starts("mergeStart", {2, index.get()}, failure == FORCED ? 1 : 2), swaps("mergeSwap", {1, index.get()});
    SignalGate parked("mergeStalledInputs", 0, 0, index.get()), policy("mergePolicyCall", 0, 0, index.get());
    SignalGate copies("mergeStageCopy"), waiting("commitWaitingForMerges");
    auto begin = S3FaultProxy::Match{.method = "POST", .uploads = true};
    auto complete = S3FaultProxy::Match{.method = "POST", .uploads = false};
    if (failure == FORCED) outage.fail(begin);
    if (failure == PART) outage.fail({.method = "PUT", .partNumber = 1});
    if (failure == SMALL_PUT) outage.fail({.method = "PUT", .partNumber = 0});
    if (failure == COMPLETE_UNPROVEN) {
      outage.fail(complete);
      outage.fail({.method = "HEAD", .proof = true});
    }
    if (failure == COMPLETE_PROVEN) outage.fail(complete, S3FaultProxy::LOSE_REPLY);
    if (failure == COMPLETE_CONFLICT) { // S3 can refuse a racing Complete inside a 200. The output is rebuilt.
      bucket.proxy.next(complete, S3FaultProxy::RESPONSE, 200, "<Error><Code>ConditionalRequestConflict</Code></Error>");
    }
    if (failure == DENIED) bucket.proxy.next(begin, S3FaultProxy::RESPONSE, 403, "<Error><Code>AccessDenied</Code></Error>");
    index->setMergeFactor(2);
    if (failure == COMPLETE_PROVEN) { // The checksum read proves the upload, so nothing failed.
      ASSERT_TRUE(swaps.wait());
      EXPECT_EQ(1u, starts.calls().size());
      EXPECT_FALSE(index->testLastMergeFailure());
      EXPECT_TRUE(std::ranges::any_of(bucket.proxy.trace(), [](const auto& request) {
        return request.checksumHead && request.upstreamStatus == 200;
      }));
    } else if (failure == DENIED) { // A refusal is no outage: the inputs park as before.
      outage.failed();
      auto copied = copies.calls().size();
      std::this_thread::sleep_for(2 * IndexWriter::storeRetryBase);
      outage.select();
      auto hold = index->testMergeHold();
      EXPECT_EQ(0ms, hold.delay);
      EXPECT_EQ(1u, hold.stalls);
      EXPECT_FALSE(parked.calls().empty());
      EXPECT_EQ(1u, starts.calls().size());
      EXPECT_EQ(copied, copies.calls().size());
      starts.open();
      EXPECT_TRUE(forceMerge(outage.writer).success);
    } else if (failure == FORCED) { // The hold is long: what it leaves, early wakes and forced merges, at rest.
      ASSERT_TRUE(starts.wait());
      auto commit = outage.helper.submitAsync([](auto& request) { request.commit(true); });
      ASSERT_TRUE(waiting.wait());
      starts.open();
      outage.failed();
      ASSERT_EQ(std::future_status::ready, commit.wait_for(10s)); // The waiting commit does not wait for the retry.
      EXPECT_TRUE(commit.get().success);
      outage.expectIdle();
      auto planned = policy.calls().size(), copied = copies.calls().size(), requests = bucket.proxy.requests();
      outage.select(); // Selection wakes early and neither plans nor reads.
      EXPECT_EQ(std::tuple(1uz, planned, copied, requests),
                std::tuple(starts.calls().size(), policy.calls().size(), copies.calls().size(), bucket.proxy.requests()));
      auto held = index->testMergeHold();
      EXPECT_EQ(30000ms, held.delay);
      outage.fail(begin); // A forced merge neither waits for the hold nor changes it.
      EXPECT_FALSE(forceMerge(outage.writer).success);
      EXPECT_TRUE(forceMerge(outage.writer).success);
      EXPECT_EQ(3u, starts.calls().size());
      EXPECT_EQ(held.due, index->testMergeHold().due);
      ASSERT_LT(HoldClock::now(), held.due) << "the test outlasted the hold";
      ASSERT_NO_FATAL_FAILURE(outage.expectMerged(30000ms));
      continue;
    } else {
      ASSERT_TRUE(starts.wait(2)); // Held at the retry.
      auto hold = index->testMergeHold();
      EXPECT_EQ(200ms, hold.delay);
      EXPECT_GE(starts.arrival(2), hold.due);
      EXPECT_TRUE(index->testLastMergeFailure().has_value());
      starts.open();
      ASSERT_TRUE(swaps.wait());
      EXPECT_EQ(2u, starts.calls().size());
    }
    if (failure == COMPLETE_UNPROVEN) { // Both attempts of the Complete and of its proof read met the outage.
      std::vector<std::string> completes, proofs;
      for (const auto& request : bucket.proxy.trace()) {
        if (request.method == "POST" && !request.uploads && request.injectedStatus == 503) completes.push_back(request.path);
        if (request.checksumHead && request.injectedStatus == 500) proofs.push_back(request.path);
      }
      ASSERT_EQ(2u, completes.size());
      EXPECT_EQ(completes[0], completes[1]);
      EXPECT_EQ(completes, proofs);
    }
    ASSERT_NO_FATAL_FAILURE(outage.expectMerged());
  }
}

// A Complete whose reply was lost and whose replay finds no upload leaves its key unknown for good. When
// the proof read finds no object, or cannot be answered, the automatic merge waits out the hold and writes
// its output again under a new name.
TEST(DirectWriterTest, VersityLostCompleteRebuildsTheMergeOutput) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  enum Proof { ABSENT, EXHAUSTED, DENIED, FORCED };
  auto run = [](Proof proof) { // One writer per case, so a case that fails leaves the others to run.
    OutageWriter outage(2000ms);
    auto& bucket = outage.bucket;
    auto& index = outage.index;
    SignalGate starts("mergeStart", {2, index.get()}, 2), swaps("mergeSwap", {1, index.get()});
    SignalGate parked("mergeStalledInputs", 0, 0, index.get());
    outage.loseComplete();
    if (proof == EXHAUSTED) outage.fail({.method = "HEAD", .proof = true});
    if (proof == DENIED) bucket.proxy.next({.method = "HEAD", .proof = true}, S3FaultProxy::RESPONSE, 403);
    if (proof == FORCED) { // A forced merge reports the failure and holds nothing.
      EXPECT_FALSE(forceMerge(outage.writer).success);
      EXPECT_EQ(0ms, index->testMergeHold().delay);
      starts.open();
      EXPECT_TRUE(forceMerge(outage.writer).success);
    } else if (proof == DENIED) { // A proof read that was refused says nothing about the object: the inputs park.
      index->setMergeFactor(2);
      outage.failed();
      outage.select();
      EXPECT_EQ(0ms, index->testMergeHold().delay);
      EXPECT_EQ(1u, index->testMergeHold().stalls);
      EXPECT_FALSE(parked.calls().empty());
      EXPECT_EQ(1u, starts.calls().size());
      starts.open();
      EXPECT_TRUE(forceMerge(outage.writer).success);
    } else {
      index->setMergeFactor(2);
      outage.failed();
      auto hold = index->testMergeHold();
      EXPECT_EQ(2000ms, hold.delay);
      outage.expectIdle();
      EXPECT_TRUE(parked.calls().empty());
      auto failure = index->testLastMergeFailure().value().message;
      EXPECT_TRUE(failure.contains(proof == ABSENT ? "proof=absent" : "proof=retry_exhausted")) << failure;
      outage.select(); // An early wake starts nothing.
      EXPECT_EQ(1u, starts.calls().size());
      ASSERT_LT(HoldClock::now(), hold.due) << "the test outlasted the hold";
      ASSERT_TRUE(starts.wait(2)); // Only the timer starts the rebuild.
      EXPECT_GE(starts.arrival(2), hold.due);
      starts.open();
      ASSERT_TRUE(swaps.wait());
    }
    ASSERT_NO_FATAL_FAILURE(outage.expectMerged());
    EXPECT_EQ(2u, starts.calls().size());
    EXPECT_EQ(1u, swaps.calls().size());
    auto completes = outage.completes();
    ASSERT_EQ(3u, completes.size());
    auto& lost = completes[0];
    auto& replay = completes[1];
    EXPECT_EQ(std::tuple(lost.path, lost.uploadId, lost.bodyCrc), std::tuple(replay.path, replay.uploadId, replay.bodyCrc));
    EXPECT_EQ(std::pair(0u, 404u), std::pair(lost.upstreamStatus, replay.injectedStatus));
    EXPECT_NE(lost.path, completes[2].path); // The rebuild takes a new name and a new upload.
    EXPECT_NE(lost.uploadId, completes[2].uploadId);
    EXPECT_EQ(200u, completes[2].upstreamStatus);
    std::vector<std::string> other; // What else was asked of the unknown key: one proof read, then its Abort.
    for (const auto& request : bucket.proxy.trace()) {
      if (request.path != lost.path || request.method == "POST" || request.method == "PUT") continue;
      other.push_back(request.checksumHead ? "PROOF" : request.method + ' ' + request.uploadId);
    }
    std::vector<std::string> expected(proof == EXHAUSTED ? 2 : 1, "PROOF");
    expected.push_back("DELETE " + lost.uploadId);
    EXPECT_EQ(expected, other);
    EXPECT_FALSE(outage.outputDeleted(lost)); // The unknown file and its siblings are left alone.
    EXPECT_FALSE(bucket.origin.probe(outage.key(lost)));
  };
  for (auto proof : {ABSENT, EXHAUSTED, DENIED, FORCED}) {
    SCOPED_TRACE(proof);
    run(proof);
  }
}

// The lost Complete can still reach the bucket after the merge was rebuilt. Its object belongs to no
// snapshot: readers never see it, nothing deletes it by name, and the next writer's sweep removes it. With
// older commits in the bucket that sweep first holds every file it does not reference for the retention.
TEST(DirectWriterTest, VersityCompleteLandingAfterTheRebuildIsSweptLater) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  auto run = [](bool exhausted) { // Whether the proof read saw no object or went unanswered.
    OutageWriter outage(200ms);
    auto& bucket = outage.bucket;
    SignalGate swaps("mergeSwap", {1, outage.index.get()});
    outage.loseComplete(true);
    if (exhausted) outage.fail({.method = "HEAD", .proof = true});
    // The Abort never arrives either, so the upload stays open for the late Complete.
    bucket.proxy.next({.method = "DELETE", .abort = true}, S3FaultProxy::DELAY_AND_DROP);
    auto release = scope_guard([&] { bucket.proxy.releaseDelayed(); });
    outage.index->setMergeFactor(2);
    ASSERT_TRUE(swaps.wait());
    ASSERT_NO_FATAL_FAILURE(outage.expectMerged());
    auto completes = outage.completes();
    ASSERT_EQ(3u, completes.size());
    auto lost = completes[0];
    auto orphan = outage.key(lost), winner = outage.key(completes[2]);
    EXPECT_EQ(std::pair(0u, 200u), std::pair(lost.upstreamStatus, completes[2].upstreamStatus));
    EXPECT_FALSE(bucket.origin.probe(orphan));

    bucket.proxy.releaseDelayed(); // The first Complete now reaches the bucket and installs the old output.
    ASSERT_TRUE(poll([&] { return outage.completes()[0].upstreamStatus == 200; }));
    EXPECT_TRUE(bucket.origin.probe(orphan));
    bool aborted = false;
    for (const auto& request : bucket.proxy.trace()) {
      if (request.path != lost.path || request.method != "DELETE") continue;
      EXPECT_EQ(std::pair(lost.uploadId, 0u), std::pair(request.uploadId, request.upstreamStatus));
      aborted = true;
    }
    EXPECT_TRUE(aborted);
    EXPECT_FALSE(outage.outputDeleted(lost));
    auto snapshot = outage.writer.getCollection("main")->getShard()->getSnapshots().snapshot();
    auto name = orphan.substr(orphan.rfind('/') + 1);
    EXPECT_TRUE(std::ranges::none_of(snapshot->files, [&](const auto& file) { return file.name == name; }));
    EXPECT_EQ(40u, outage.readerRows());

    outage.index->close(); // The same writer identity opens again on an empty scratch directory.
    Temp scratch;
    CleanupTime time;
    auto config = outage.config(scratch);
    constexpr int64_t RETENTION_MS = 60'000;
    config.store.retention_ms = RETENTION_MS;
    LuxirNode reopened(config, Mode::PULL, time.clock());
    EXPECT_EQ(40u, searchRows(reopened).size());
    auto& snapshots = reopened.getCollection("main")->getShard()->getSnapshots();
    time.advance(RETENTION_MS - 1);
    snapshots.expire();
    EXPECT_TRUE(bucket.origin.probe(orphan));
    time.advance(1);
    snapshots.expire();
    EXPECT_TRUE(poll([&] { return !bucket.origin.probe(orphan); }));
    EXPECT_TRUE(bucket.origin.probe(winner));
    EXPECT_EQ(40u, outage.readerRows());
  };
  for (bool exhausted : {false, true}) {
    SCOPED_TRACE(exhausted);
    run(exhausted);
  }
}

TEST(SignalGateTest, MergeSignalsOnlyCountTheSelectedWriter) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.index.merge_factor = 1000;
  LuxirNode writer(config, Mode::PULL);
  CollectionHelper selected(writer), other(writer, "other");
  for (auto* helper : {&selected, &other}) {
    for (auto id : {"a", "b"}) ASSERT_TRUE(helper->index(flatdoc("id", id), UpdateMessage::COMMIT).success);
    helper->getIndexWriter()->testDrain();
    ASSERT_EQ(2u, helper->durableSegmentCount());
  }
  auto index = selected.getIndexWriter();
  SignalGate starts("mergeStart", {2, index.get()}, 1, 2), swaps("mergeSwap", {1, index.get()});
  index->setMergeFactor(2);
  ASSERT_TRUE(starts.wait());

  ASSERT_TRUE(forceMerge(writer, "other").success);
  EXPECT_EQ(1u, other.durableSegmentCount());
  EXPECT_EQ(1u, starts.calls().size());
  EXPECT_TRUE(swaps.calls().empty());

  starts.open();
  ASSERT_TRUE(swaps.wait());
  index->testDrain();
  EXPECT_EQ(1u, selected.durableSegmentCount());
}

TEST(DirectWriterTest, LocalSelectionOutageHoldsAutomaticMerges) {
  HoldBase base(200ms);
  Temp scratch;
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = scratch.path;
  config.index.merge_factor = 1000;
  LuxirNode writer(config, Mode::PULL);
  for (auto id : {"a", "b"}) ASSERT_TRUE(add(writer, id));
  auto index = CollectionHelper(writer).getIndexWriter();
  index->testDrain();
  std::atomic<int> plans = 0;
  Signal::listen("mergePolicyCall", [&](void* owner, void*, void*) -> void* {
    if (owner == index.get() && ++plans == 1) throw ReadRetryExhaustedError("injected outage");
    return nullptr;
  });
  auto restore = scope_guard([&] {
    index->close();
    Signal::unlisten("mergePolicyCall");
  });
  SignalGate starts("mergeStart", {2, index.get()}, 1), swaps("mergeSwap", {1, index.get()});
  index->setMergeFactor(2);
  ASSERT_TRUE(starts.wait()); // The first physical merge is the retry: the failed selection admitted no sources.
  auto hold = index->testMergeHold();
  EXPECT_EQ(200ms, hold.delay);
  EXPECT_GE(starts.arrival(1), hold.due);
  EXPECT_EQ(0u, hold.stalls);
  EXPECT_EQ(2, plans.load());
  starts.open();
  ASSERT_TRUE(swaps.wait());
  ASSERT_TRUE(poll([&] { return index->stats(false, false).segments == 1; }));
  EXPECT_EQ(0ms, index->testMergeHold().delay);
}

void closeDuringAutomaticRamRetry(LuxirNode& writer) {
  ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL));
  auto index = CollectionHelper(writer).getIndexWriter();
  auto& ram = writer.getIndexRamBudget();
  index->testDrain();
  auto baseline = ram.reservedBytes();
  ram.setTotalBytes(16 * MiB);
  auto occupied = ram.forceAcquire(ram.totalBytes());
  index->setMergeFactor(3);
  index->testDrain();
  ASSERT_GT(ram.pendingMergeDemandBytes(), 0);

  std::future<void> closed;
  SignalGate resume("beforeResumeMergePlan", 1, 1, index.get());
  SignalGate draining("writerCloseDrain", 0, 0, index.get()), copies("mergeStageCopy");
  ASSERT_TRUE(occupied.tryResize(0));
  ASSERT_TRUE(resume.wait());
  if (auto stage = writer.collections().objectMergeStageStats()) {
    EXPECT_GT(stage->reserved_bytes, 0u);
  }
  closed = std::async(std::launch::async, [&] { index->close(); });
  ASSERT_TRUE(draining.wait());
  EXPECT_EQ(0, ram.pendingMergeDemandBytes());
  resume.open();
  closed.get();

  EXPECT_EQ(baseline, ram.reservedBytes());
  EXPECT_TRUE(copies.calls().empty());
  if (auto stage = writer.collections().objectMergeStageStats()) {
    EXPECT_EQ(0u, stage->reserved_bytes);
    EXPECT_EQ(0u, stage->ranges);
  }
}

TEST(DirectWriterTest, LocalCloseDuringAutomaticRamRetry) {
  Temp scratch;
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = scratch.path;
  config.index.merge_factor = 1000;
  LuxirNode writer(config, Mode::PULL);
  closeDuringAutomaticRamRetry(writer);
}

TEST(DirectWriterTest, VersityCloseDuringAutomaticRamRetry) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  ColdMergeBucket bucket;
  Temp scratch;
  LuxirNode writer(bucket.config(scratch, 64 * MiB, 4 * MiB), Mode::PULL);
  ASSERT_TRUE(writer.collections().objectMergeStageStats());
  closeDuringAutomaticRamRetry(writer);
}

TEST(DirectWriterTest, VersityBusyStagingDefersAutomaticButForcedUsesCache) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  ColdMergeBucket bucket;
  Temp warm, cold;
  uint64_t allowance = 0;
  {
    LuxirNode writer(bucket.config(warm, 64 * MiB), Mode::PULL);
    for (auto name : {"main", "other"}) {
      ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL, 32000, name));
      allowance = std::max(allowance, numberedBytes(inputInventory(writer, bucket.options.bucket, bucket.prefix, name)));
    }
  }
  CacheDirFactory::overflowForTests = false;  // As with a full disk: the cache's refusal stands.
  auto restore = scope_guard([] { CacheDirFactory::overflowForTests = true; });
  LuxirNode writer(bucket.config(cold, kTooSmallCache, allowance), Mode::PULL);
  auto main = CollectionHelper(writer).getIndexWriter();
  CollectionHelper otherHelper(writer, "other");
  auto other = otherHelper.getIndexWriter();
  auto stageStats = [&] { return writer.collections().objectMergeStageStats().value(); };
  SignalGate held("mergeStageCopy", 1), starts("mergeStart");
  main->setMergeFactor(3);
  ASSERT_TRUE(held.wait());
  other->setMergeFactor(3);
  ASSERT_TRUE(poll([&] { return stageStats().busy_deferrals >= 2; }));
  EXPECT_EQ(1u, starts.calls().size());
  EXPECT_FALSE(other->testLastMergeFailure());
  EXPECT_EQ(0u, stageStats().ranges);
  CollectionHelper::UpdateBuilder request;
  auto forced = otherHelper.submit(request.commit(true, 1));
  EXPECT_EQ("cache_memory_limit", forced.error_code);
  EXPECT_TRUE(forced.error_message.contains("staging=busy"));
  EXPECT_EQ(1u, stageStats().fallback_busy);
  held.open();
  ASSERT_TRUE(poll([&] { return stageStats().staged == 2; }));
  main->testDrain();
  other->testDrain();
  EXPECT_EQ(3u, starts.calls().size());
  EXPECT_EQ(1u, main->stats(false, false).segments);
  EXPECT_EQ(1u, other->stats(false, false).segments);
  EXPECT_EQ(0u, stageStats().reserved_bytes);
}

TEST(DirectWriterTest, VersityStagingSpaceFallbackAndStrandedCleanup) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  ColdMergeBucket bucket;
  Temp warm, scratch;
  uint64_t mainBytes = 0, otherBytes = 0;
  {
    LuxirNode writer(bucket.config(warm, 64 * MiB), Mode::PULL);
    ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL));
    ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL, 0, "other"));
    mainBytes = numberedBytes(inputInventory(writer, bucket.options.bucket, bucket.prefix));
    otherBytes = numberedBytes(inputInventory(writer, bucket.options.bucket, bucket.prefix, "other"));
  }
  uint64_t allowance = std::max(mainBytes, otherBytes);
  ASSERT_GT(otherBytes, allowance - mainBytes);
  auto config = bucket.config(scratch, 64 * MiB, allowance);
  std::filesystem::path path;
  {
    LuxirNode writer(config, Mode::PULL);
    auto index = CollectionHelper(writer).getIndexWriter();
    path = index->dir.privateTemps;
    int copies = 0;
    Signal::listen("mergeStageCopy", [&](void*, void*, void*) -> void* {
      if (++copies == 2) throw FileSystemIOError("injected staging disk full", ENOSPC);
      return nullptr;
    });
    Signal::listen("mergeStageRemove", [](void*, void*, void*) -> void* {
      throw std::runtime_error("injected staging cleanup failure");
    });
    auto unlisten = scope_guard([] {
      Signal::unlisten("mergeStageCopy");
      Signal::unlisten("mergeStageRemove");
    });
    auto result = forceMerge(writer);
    ASSERT_TRUE(result.success) << result.error_message;
    index->testDrain();
    auto stats = writer.collections().objectMergeStageStats().value();
    EXPECT_EQ(1u, stats.fallback_space);
    EXPECT_EQ(1u, stats.cleanup_errors);
    EXPECT_EQ(1u, stats.files);
    EXPECT_EQ(0u, stats.staged);
    EXPECT_EQ(mainBytes, stats.reserved_bytes);
    EXPECT_FALSE(std::filesystem::is_empty(path));

    auto other = CollectionHelper(writer, "other").getIndexWriter();
    other->setMergeFactor(3);
    other->testDrain();
    stats = writer.collections().objectMergeStageStats().value();
    EXPECT_EQ(1u, stats.fallback_limit);
    EXPECT_EQ(0u, stats.busy_deferrals);
    EXPECT_EQ(0u, stats.failures);
    EXPECT_EQ(mainBytes, stats.reserved_bytes);
    EXPECT_EQ(1u, other->stats(false, false).segments);
    EXPECT_EQ(2, copies);
  }
  LuxirNode restarted(config, Mode::PULL);
  EXPECT_EQ(1u, CollectionHelper(restarted).durableSegmentCount());
  EXPECT_EQ(1u, CollectionHelper(restarted, "other").durableSegmentCount());
  EXPECT_TRUE(std::filesystem::is_empty(path));
  EXPECT_EQ(0u, restarted.collections().objectMergeStageStats()->reserved_bytes);
}

TEST(DirectWriterTest, VersityStagingUnwindReturnsCopyRamAndScratch) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  int sink = ::open("/dev/null", O_WRONLY | O_CLOEXEC);
  ASSERT_GE(sink, 0);
  auto closeSink = scope_guard([&] { ::close(sink); });
  for (bool failFinish : {true, false}) {
    SCOPED_TRACE(failFinish);
    ColdMergeBucket bucket;
    Temp scratch;
    LuxirNode writer(bucket.config(scratch, 64 * MiB, 4 * MiB), Mode::PULL);
    ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL));
    auto index = CollectionHelper(writer).getIndexWriter();
    auto& ram = writer.getIndexRamBudget();
    index->testDrain();
    auto baseline = ram.reservedBytes();
    Signal::listen("fsFileOpened", [&](void*, void*, void* fd) -> void* {
      EXPECT_GT(ram.reservedBytes(), baseline);
      if (failFinish) {
        // Writes to this fd succeed. Checked finish fails when it syncs the fd.
        EXPECT_GE(::dup2(sink, *(int*)fd), 0);
      }
      return nullptr;
    });
    Signal::listen("mergeOrderStart", [&](void*, void*, void*) -> void* {
      if (!failFinish) throw std::runtime_error("injected failure with private cores open");
      return nullptr;
    });
    auto unlisten = scope_guard([] {
      Signal::unlisten("fsFileOpened");
      Signal::unlisten("mergeOrderStart");
    });
    EXPECT_FALSE(forceMerge(writer).success);
    index->testDrain();
    auto failure = index->testLastMergeFailure();
    ASSERT_TRUE(failure);
    EXPECT_TRUE(failure->message.contains(failFinish ? "File writeback failed:" : "private cores open"));
    auto stats = writer.collections().objectMergeStageStats().value();
    EXPECT_GT(stats.read_bytes, 0u);
    EXPECT_EQ(failFinish ? 1u : 0u, stats.failures);
    EXPECT_EQ(failFinish ? 0u : 1u, stats.staged);
    EXPECT_EQ(0u, stats.fallback_space);
    EXPECT_EQ(0u, stats.reserved_bytes);
    EXPECT_EQ(baseline, ram.reservedBytes());
    EXPECT_TRUE(std::filesystem::is_empty(index->dir.privateTemps));
    EXPECT_EQ(3u, CollectionHelper(writer).durableSegmentCount());
  }
}

TEST(DirectWriterTest, VersityStageRejectsExpiryAndCorruptionWithoutCacheFallback) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  ColdMergeBucket bucket;
  Temp scratch;
  LuxirNode writer(bucket.config(scratch, 64 * MiB, 4 * MiB), Mode::PULL);
  ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL));
  auto inputs = inputInventory(writer, bucket.options.bucket, bucket.prefix);
  auto index = CollectionHelper(writer).getIndexWriter();
  auto file = std::ranges::find_if(inputs.files, [](const auto& entry) { return numbered(entry.second); });
  ASSERT_NE(inputs.files.end(), file);
  auto path = inputs.tree + file->first;
  bucket.proxy.next({.method = "GET", .path = path}, S3FaultProxy::RESPONSE, 412);
  EXPECT_FALSE(forceMerge(writer).success);
  index->testDrain();
  auto failure = index->testLastMergeFailure();
  ASSERT_TRUE(failure);
  EXPECT_NE(std::string::npos, failure->message.find("opened storage file expired"));
  auto key = path.substr(bucket.options.bucket.size() + 2);
  auto current = bucket.origin.probe(key);
  auto bytes = readObjectRanges(bucket.origin, key);
  ASSERT_TRUE(current && bytes && !bytes->empty());
  bytes->back() ^= 1;
  ASSERT_EQ(ObjectStore::Outcome::APPLIED, bucket.origin.put(key, std::as_bytes(std::span(*bytes)),
      ObjectStore::Condition::match(current->version)).outcome);
  EXPECT_FALSE(forceMerge(writer).success);
  index->testDrain();
  auto stats = writer.collections().objectMergeStageStats().value();
  EXPECT_EQ(2u, stats.failures);
  EXPECT_EQ(1u, stats.mismatches);
  EXPECT_EQ(0u, stats.staged + stats.fallback_space + stats.fallback_limit + stats.fallback_ram + stats.fallback_busy);
  EXPECT_EQ(0u, stats.reserved_bytes);
  EXPECT_TRUE(std::filesystem::is_empty(index->dir.privateTemps));
  EXPECT_EQ(3u, CollectionHelper(writer).durableSegmentCount());
}

TEST(DirectWriterTest, VersityTakeoverDuringStageDrainsTheCopy) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  ColdMergeBucket bucket;
  Temp scratch, replacement;
  LuxirNode writer(bucket.config(scratch, 64 * MiB, 4 * MiB), Mode::PULL);
  ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL));
  auto index = CollectionHelper(writer).getIndexWriter();
  auto requests = bucket.proxy.pausedRequests();
  bool armed = false;
  Signal::listen("mergeStageCopy", [&](void*, void*, void*) -> void* {
    if (!std::exchange(armed, true)) bucket.proxy.next({.method = "GET", .offset = 0}, S3FaultProxy::DELAY);
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("mergeStageCopy"); });
  auto merged = std::async(std::launch::async, [&] { return forceMerge(writer); });
  auto release = scope_guard([&] { bucket.proxy.releaseDelayed(); });
  ASSERT_TRUE(poll([&] { return bucket.proxy.pausedRequests() > requests; }));
  auto tip = index->snapshots.snapshot()->id;
  LuxirNode next(bucket.config(replacement, 64 * MiB), Mode::PULL);
  auto refresh = writer.collections().refreshSharedStorage(writer.getControlExecutor());
  ASSERT_TRUE(poll([&] { return index->isClosed(); }));
  EXPECT_EQ(std::future_status::timeout, merged.wait_for(0s));
  bucket.proxy.releaseDelayed();
  refresh.get();
  EXPECT_FALSE(merged.get().success);
  index->testDrain();
  auto stats = writer.collections().objectMergeStageStats().value();
  EXPECT_EQ(0u, stats.staged + stats.fallback_space);
  EXPECT_EQ(0u, stats.reserved_bytes);
  EXPECT_EQ(1u, stats.failures);
  EXPECT_TRUE(std::filesystem::is_empty(index->dir.privateTemps));
  auto reader = next.getCollection("main")->getShard()->getSnapshots().snapshot();
  EXPECT_EQ(tip, reader->id);
  EXPECT_EQ(3u, CollectionHelper(next).durableSegmentCount());
}

TEST(DirectWriterTest, VersityStagesUncommittedNestedInputsAndCarriesLateDeletes) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  for (bool all : {false, true}) {
    SCOPED_TRACE(all);
    ColdMergeBucket bucket;
    Temp scratch, reopened, localScratch;
    LuxirNode writer(bucket.config(scratch, 64 * MiB, 4 * MiB), Mode::PULL);
    CollectionHelper helper(writer);
    auto index = helper.getIndexWriter();
    auto ingest = [&](CollectionHelper& collection, bool uncommitted) {
      nested_test::setSchema(collection.collection());
      for (int i = 0; i < 2; ++i) {
        CollectionHelper::UpdateBuilder request;
        nested_test::add(request, nested_test::DOCS[2 * i]);
        nested_test::add(request, nested_test::DOCS[2 * i + 1]);
        if (!i || !uncommitted) request.commit();
        else collection.getIndexWriter()->perInverterRamBytes = 1;
        EXPECT_TRUE(collection.submit(request).success);
      }
      collection.getIndexWriter()->testDrain();
    };
    ingest(helper, true);
    ASSERT_EQ(2u, index->segInfos.size());
    EXPECT_EQ(1u, helper.durableSegmentCount());
    SignalGate afterCopy("mergeInputDone", 1, 1, index.get());
    index->setMergeFactor(2);
    ASSERT_TRUE(afterCopy.wait());
    if (all) ASSERT_TRUE(helper.deleteByIds({"a", "b", "c", "d"}, UpdateMessage::COMMIT).success);
    else ASSERT_TRUE(helper.deleteById("a", UpdateMessage::COMMIT).success);
    afterCopy.open();
    index->testDrain();
    helper.commit();
    EXPECT_EQ(1u, writer.collections().objectMergeStageStats()->staged);
    EXPECT_EQ(0u, writer.collections().objectMergeStageStats()->reserved_bytes);
    EXPECT_EQ(all ? 0u : 3u, index->stats(false, false).liveDocs);
    auto readConfig = bucket.config(reopened, 64 * MiB);
    readConfig.read_only = true;
    readConfig.store.options["s3"].erase("write");
    readConfig.store.options["s3"].erase("merge-stage-bytes");
    LuxirNode reader(readConfig, Mode::PULL);
    LuxirConfig local;
    local.store.backend = "fs";
    local.store.data_dir = localScratch.path;
    LuxirNode filesystem(local, Mode::PULL);
    CollectionHelper expected(filesystem);
    ingest(expected, false);
    if (all) ASSERT_TRUE(expected.deleteByIds({"a", "b", "c", "d"}, UpdateMessage::COMMIT).success);
    else ASSERT_TRUE(expected.deleteById("a", UpdateMessage::COMMIT).success);
    EXPECT_EQ(nested_test::local(filesystem), nested_test::local(reader));
  }
}

} // namespace
} // namespace luxir::test
