// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/Manifest.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "test/BucketTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/S3FaultProxy.h"
#include "test/SignalGate.h"
#include "test/TestProcess.h"
#include <future>
#include <map>

namespace luxir::test {
namespace {

using namespace bucket_test;
using Mode = LuxirNode::Mode;

enum class Write { SEGMENT, MANIFEST, STATE };

std::string_view basename(Write write) {
  switch (write) {
    case Write::SEGMENT: return "s";
    case Write::MANIFEST: return Manifest::kPrefix;
    case Write::STATE: return "STATE";
  }
  std::unreachable();
}

bool writesState(std::string_view key) { return key.ends_with("/STATE"); }

std::shared_ptr<const CommitSnapshot> snapshot(LuxirNode& node) {
  return node.getCollection("main")->getShard()->getSnapshots().snapshot();
}

struct Versity {
  S3Options options = testS3Options();
  S3ObjectStore store;
  std::string prefix = "luxir-direct-fault-" + newUuid() + '/';
  S3FaultProxy proxy;

  Versity() : store(options), proxy(options.endpoint) {}
  ~Versity() { clean(store, prefix); }

  LuxirConfig writer(const Temp& scratch, bool proxied = true) {
    auto config = directWriterConfig(scratch.path, prefix, proxied ? proxy.endpoint() : options.endpoint);
    config.store.options["s3"]["max-attempts"] = "1"; // Let the writer see the ambiguous outcome.
    return config;
  }

  LuxirConfig reader() { return readerConfig(writerConfig({}, prefix, true), true); }

  LuxirConfig multipartWriter(const Temp& scratch, bool proxied = true) {
    auto config = writer(scratch, proxied);
    config.index.max_ram_mb = 0;
    config.index.max_inverter_ram_mb = 256;
    return config;
  }

  std::optional<S3FaultProxy::Request> segmentPart(uint32_t number) {
    auto trace = proxy.trace();
    auto found = std::ranges::find_if(trace, [&](const auto& request) {
      return request.partNumber == number && request.path.contains("/i/");
    });
    if (found == trace.end()) return {};
    return *found;
  }

  bool aborted(const S3FaultProxy::Request& part) {
    return std::ranges::any_of(proxy.trace(), [&](const auto& request) {
      return request.method == "DELETE" && request.path == part.path && request.uploadId == part.uploadId
          && request.upstreamStatus == 204;
    });
  }

  std::string tree(const CommitSnapshot& commit) const { return prefix + "t/t0/i/" + commit.id.incarnation + '/'; }

  IncarnationState state(const CommitSnapshot& commit) {
    auto body = store.getWhole(tree(commit) + "STATE", 4096).value();
    return IncarnationState::decode({std::move(body.bytes), std::move(body.version)});
  }

  void expectVisible(LuxirNode& reader, std::initializer_list<std::string_view> ids) {
    reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
    std::vector<std::pair<std::string, std::string>> expected;
    for (auto id : ids) expected.emplace_back(id, "stored " + std::string(id));
    EXPECT_EQ(expected, searchRows(reader));
    auto root = snapshot(reader);
    EXPECT_EQ(root->manifestName(), std::string(Manifest::kPrefix) + state(*root).value.tip);
    for (const auto& file : root->files) {
      auto stored = readObjectRanges(store, tree(*root) + file.name);
      ASSERT_TRUE(stored) << file.name;
      EXPECT_EQ(file.size, stored->size()) << file.name;
      EXPECT_EQ(file.xxh3, XXH3_64bits(stored->data(), stored->size())) << file.name;
    }
  }
};

IndexResult commitRow(LuxirNode& node, std::string_view id) {
  return CollectionHelper(node).index(
      flatdoc("id", std::string(id), "text_w", "needle", "title_s", "stored " + std::string(id)), UpdateMessage::COMMIT);
}

void verifyReplyLoss(S3FaultProxy::Fault fault, std::initializer_list<Write> points) {
  for (auto point : points) {
    SCOPED_TRACE(basename(point));
    Versity bucket;
    Temp scratch;
    LuxirNode writer(bucket.writer(scratch), Mode::PULL);
    auto baseline = commitRow(writer, "first");
    ASSERT_TRUE(baseline.success);
    ASSERT_TRUE(baseline.commit);
    LuxirNode reader(bucket.reader(), Mode::PULL);
    bucket.expectVisible(reader, {"first"});
    auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
    auto old = snapshot(writer);
    auto stateBefore = bucket.state(*old);

    bucket.proxy.nextPut(basename(point), fault, fault == S3FaultProxy::RESPONSE ? 403 : 0);
    auto result = commitRow(writer, "second");
    EXPECT_EQ(1u, bucket.proxy.faultedPuts());
    if (fault == S3FaultProxy::LOSE_REPLY || point == Write::STATE) {
      if (fault == S3FaultProxy::LOSE_REPLY) {
        auto replies = bucket.proxy.faultReplies();
        ASSERT_EQ(1u, replies.size());
        EXPECT_EQ(2u, replies.front() / 100);
      }
      ASSERT_TRUE(result.success) << result.error_message;
      ASSERT_TRUE(result.commit);
      EXPECT_FALSE(index->isClosed());
      bucket.expectVisible(reader, {"first", "second"});
      EXPECT_EQ(*result.commit, snapshot(reader)->id);
      // A lost STATE reply must update the local predecessor for the next CAS.
      ASSERT_TRUE(add(writer, "third"));
      bucket.expectVisible(reader, {"first", "second", "third"});
    } else {
      EXPECT_FALSE(result.success);
      EXPECT_FALSE(result.commit);
      EXPECT_FALSE(index->isClosed());
      EXPECT_EQ(stateBefore.version, bucket.state(*old).version);
      bucket.expectVisible(reader, {"first"});
      EXPECT_EQ(*baseline.commit, snapshot(reader)->id);
      ASSERT_TRUE(add(writer, "third"));
      if (point == Write::MANIFEST) bucket.expectVisible(reader, {"first", "second", "third"});
      else bucket.expectVisible(reader, {"first", "third"});
    }
  }
}

TEST(DirectWriterTest, VersityLostAppliedReplies) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  verifyReplyLoss(S3FaultProxy::LOSE_REPLY, {Write::SEGMENT, Write::MANIFEST, Write::STATE});
}

TEST(DirectWriterTest, VersityDroppedCommitWrites) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  verifyReplyLoss(S3FaultProxy::CLOSE_BEFORE_REPLY, {Write::SEGMENT, Write::MANIFEST, Write::STATE});
  verifyReplyLoss(S3FaultProxy::RESPONSE, {Write::SEGMENT});

  Versity bucket;
  Temp scratch;
  LuxirNode writer(bucket.writer(scratch), Mode::PULL);
  ASSERT_TRUE(add(writer, "first"));
  auto old = snapshot(writer);
  auto stateBefore = bucket.state(*old);
  auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
  for (int attempt = 0; attempt < 2; ++attempt) bucket.proxy.nextPut("STATE", S3FaultProxy::CLOSE_BEFORE_REPLY);
  auto result = commitRow(writer, "second");
  EXPECT_EQ(2u, bucket.proxy.faultedPuts());
  EXPECT_FALSE(result.success);
  EXPECT_FALSE(result.commit);
  // Neither attempt reached the bucket, but the writer cannot know that: it keeps the candidate and
  // stays open, and the next commit settles the swap before publishing anything else.
  EXPECT_FALSE(index->isClosed());
  EXPECT_FALSE(index->unresolvedPublicationReason().empty());
  EXPECT_EQ(stateBefore.version, bucket.state(*old).version);
  LuxirNode reader(bucket.reader(), Mode::PULL);
  bucket.expectVisible(reader, {"first"});
  EXPECT_EQ(old->id, snapshot(reader)->id);
  ASSERT_TRUE(add(writer, "third"));
  EXPECT_TRUE(index->unresolvedPublicationReason().empty());
  bucket.expectVisible(reader, {"first", "second", "third"});
}

TEST(DirectWriterTest, VersityLateManifestCannotReplaceLaterCommit) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Versity bucket;
  Temp scratch;
  LuxirNode writer(bucket.writer(scratch), Mode::PULL);
  ASSERT_TRUE(add(writer, "first"));
  auto root = snapshot(writer);
  auto state = bucket.state(*root);
  auto tree = bucket.tree(*root);
  auto late = Manifest::name(root->id.index_gen + 1, state.value.epoch);
  auto before = std::ranges::count_if(bucket.proxy.putKeys(), writesState);
  bucket.proxy.nextPut(late, S3FaultProxy::CLOSE_AND_DELAY);
  auto rejected = commitRow(writer, "second");
  EXPECT_FALSE(rejected.success);
  EXPECT_FALSE(rejected.commit);
  EXPECT_EQ(state.version, bucket.state(*root).version);
  EXPECT_EQ(before, std::ranges::count_if(bucket.proxy.putKeys(), writesState));
  EXPECT_FALSE(bucket.store.probe(tree + late));
  ASSERT_TRUE(add(writer, "third"));
  auto winner = snapshot(writer);
  EXPECT_EQ(root->id.index_gen + 2, winner->id.index_gen);
  auto confirmed = bucket.state(*winner);
  bucket.proxy.releaseDelayed();
  ASSERT_TRUE(poll([&] { return bool(bucket.store.probe(tree + late)); }));
  EXPECT_EQ(confirmed.version, bucket.state(*winner).version);
  LuxirNode reader(bucket.reader(), Mode::PULL);
  bucket.expectVisible(reader, {"first", "second", "third"});
}

TEST(DirectWriterTest, VersityLateStateAgainstAClaim) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  for (bool claimFirst : {false, true}) {
    SCOPED_TRACE(claimFirst);
    Versity bucket;
    Temp scratch, successorScratch;
    LuxirNode writer(bucket.writer(scratch), Mode::PULL);
    ASSERT_TRUE(add(writer, "first"));
    auto root = snapshot(writer);
    auto old = bucket.state(*root);
    bucket.proxy.nextPut("STATE", S3FaultProxy::CLOSE_AND_DELAY);
    bucket.proxy.nextPut("STATE", S3FaultProxy::CLOSE_BEFORE_REPLY);
    auto rejected = commitRow(writer, "late");
    EXPECT_FALSE(rejected.success);
    EXPECT_FALSE(rejected.commit);
    EXPECT_EQ(2u, bucket.proxy.faultedPuts());
    EXPECT_EQ(old.version, bucket.state(*root).version);
    std::unique_ptr<LuxirNode> successor;
    if (claimFirst) successor = std::make_unique<LuxirNode>(bucket.writer(successorScratch, false), Mode::PULL);
    bucket.proxy.releaseDelayed();
    ASSERT_TRUE(poll([&] { return !bucket.proxy.faultReplies().empty(); }));
    EXPECT_EQ(claimFirst ? 412u : 200u, bucket.proxy.faultReplies().front());
    if (!successor) successor = std::make_unique<LuxirNode>(bucket.writer(successorScratch, false), Mode::PULL);
    EXPECT_EQ(root->id.index_gen + !claimFirst, snapshot(*successor)->id.index_gen);
    ASSERT_TRUE(add(*successor, "winner"));
    LuxirNode reader(bucket.reader(), Mode::PULL);
    if (claimFirst) bucket.expectVisible(reader, {"first", "winner"});
    else bucket.expectVisible(reader, {"first", "late", "winner"});
  }
}

TEST(DirectWriterTest, VersityCrashAtPublicationBoundaries) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  enum Boundary { BEFORE_MANIFEST, BEFORE_STATE, AFTER_STATE, MERGE, BITMAP };
  if (const char* role = TestProcess::role()) {
    auto args = std::string_view(role);
    auto split = args.find('|');
    ASSERT_NE(args.npos, split);
    auto rest = args.substr(split + 1);
    auto boundary = rest.find('|');
    ASSERT_NE(rest.npos, boundary);
    auto config = directWriterConfig(TestProcess::path(), std::string(rest.substr(0, boundary)),
                                     std::string(args.substr(0, split)));
    LuxirNode writer(config, Mode::PULL);
    writer.getIndexRamBudget().setTotalBytes(0); // Keep bitmap creation in the commit.
    TestProcess::reply('R');
    ASSERT_EQ('C', TestProcess::command());
    switch (std::stoi(std::string(rest.substr(boundary + 1)))) {
      case MERGE: CollectionHelper(writer).indexAll({}, UpdateMessage::COMMIT, 1); break;
      case BITMAP: CollectionHelper(writer).deleteById("first", UpdateMessage::COMMIT); break;
      default: add(writer, "crashed"); break;
    }
    ADD_FAILURE() << "commit returned before the crash boundary";
    return;
  }

  for (auto boundary : {BEFORE_MANIFEST, BEFORE_STATE, AFTER_STATE, MERGE, BITMAP}) {
    SCOPED_TRACE(boundary);
    Versity bucket;
    Temp seed, killed, restarted;
    CommitId old;
    std::shared_ptr<const CommitSnapshot> seeded;
    {
      LuxirNode writer(bucket.writer(seed), Mode::PULL);
      ASSERT_TRUE(add(writer, "first"));
      if (boundary == MERGE) { ASSERT_TRUE(add(writer, "other")); }
      seeded = snapshot(writer);
      old = seeded->id;
    }
    auto tree = bucket.tree(*seeded);
    auto before = objects(bucket.store, tree);
    std::map<std::string, std::string> filesAtCrash;
    LuxirNode reader(bucket.reader(), Mode::PULL);
    {
      auto childStart = bucket.proxy.putKeys().size();
      TestProcess child(killed.path, bucket.proxy.endpoint() + '|' + bucket.prefix + '|' + std::to_string(boundary));
      ASSERT_EQ('R', child.receive());
      auto match = boundary == MERGE ? Manifest::name(old.index_gen + 2, bucket.state(*seeded).value.epoch)
          : std::string(boundary == BEFORE_MANIFEST || boundary == BITMAP ? Manifest::kPrefix : "STATE");
      bucket.proxy.nextPut(match, boundary == AFTER_STATE ? S3FaultProxy::DELAY_REPLY : S3FaultProxy::DELAY);
      child.send('C');
      ASSERT_TRUE(poll([&] { return bucket.proxy.pausedRequests() == 1; }));
      auto after = objects(bucket.store, tree);
      for (const auto& key : after) {
        if (std::ranges::contains(before, key)) continue;
        auto body = readObjectRanges(bucket.store, key);
        ASSERT_TRUE(body) << key;
        filesAtCrash.emplace(key, std::move(*body));
      }
      ASSERT_FALSE(filesAtCrash.empty());
      EXPECT_EQ(boundary != BEFORE_MANIFEST && boundary != BITMAP, std::ranges::any_of(filesAtCrash, [&](const auto& item) {
        return std::string_view(item.first).substr(tree.size()).starts_with(Manifest::kPrefix);
      }));
      if (boundary == BITMAP) {
        EXPECT_TRUE(std::ranges::any_of(filesAtCrash, [](const auto& item) { return item.first.contains("__L"); }));
      }
      if (boundary == MERGE) bucket.expectVisible(reader, {"first", "other"});
      else if (boundary == AFTER_STATE) bucket.expectVisible(reader, {"crashed", "first"});
      else bucket.expectVisible(reader, {"first"});
      EXPECT_GT(bucket.proxy.putKeys().size(), childStart);
    } // SIGKILL skips the writer's close and keeps the held request unreleased.

    auto earlier = bucket.proxy.putKeys();
    auto durable = snapshot(reader)->id;
    EXPECT_EQ(old.index_gen + (boundary == AFTER_STATE || boundary == MERGE), durable.index_gen);
    LuxirNode writer(bucket.writer(restarted), Mode::PULL);
    EXPECT_EQ(durable, snapshot(writer)->id);
    ASSERT_TRUE(add(writer, "last"));
    if (boundary == MERGE) bucket.expectVisible(reader, {"first", "last", "other"});
    else if (boundary == AFTER_STATE) bucket.expectVisible(reader, {"crashed", "first", "last"});
    else bucket.expectVisible(reader, {"first", "last"});
    for (const auto& [key, bytes] : filesAtCrash) {
      if (auto found = readObjectRanges(bucket.store, key)) {
        EXPECT_EQ(bytes, *found) << key;
      }
      if (boundary != AFTER_STATE && boundary != MERGE) {
        EXPECT_FALSE(std::ranges::any_of(snapshot(reader)->files, [&](const auto& file) {
          return key == tree + file.name;
        })) << key;
      }
    }
    for (const auto& key : bucket.proxy.putKeys() | std::views::drop(earlier.size())) {
      if (key.contains("/i/") && !writesState(key)) {
        EXPECT_FALSE(std::ranges::contains(earlier, key)) << key;
      }
    }
    EXPECT_FALSE(std::filesystem::exists(restarted.path / "t"));
  }
}

TEST(DirectWriterTest, VersityAutomaticFlushWaitsForBucket) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  enum Outcome { RESUME, FAIL, TAKEOVER };
  for (auto outcome : {RESUME, FAIL, TAKEOVER}) {
    SCOPED_TRACE(outcome);
    Versity bucket;
    Temp scratch, successorScratch;
    LuxirNode writer(bucket.writer(scratch), Mode::PULL);
    ASSERT_TRUE(add(writer, "first"));
    auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
    index->perInverterMaxDocs = 1;
    LuxirNode reader(bucket.reader(), Mode::PULL);
    auto root = snapshot(writer);
    auto old = bucket.state(*root);
    auto baseline = bucket.proxy.putKeys().size();
    bucket.proxy.nextPut("s", outcome == FAIL ? S3FaultProxy::DELAY_AND_DROP : S3FaultProxy::DELAY);
    auto update = std::async(std::launch::async, [&] {
      return CollectionHelper(writer).indexAll({
          flatdoc("id", "second", "text_w", "needle", "title_s", "stored second"),
          flatdoc("id", "third", "text_w", "needle", "title_s", "stored third")});
    });
    auto release = scope_guard([&] { bucket.proxy.releaseDelayed(); });
    ASSERT_TRUE(poll([&] { return bucket.proxy.pausedRequests() == 1; }));
    ASSERT_EQ(std::future_status::ready, update.wait_for(10s));
    auto accepted = update.get();
    ASSERT_TRUE(accepted.success);
    EXPECT_FALSE(accepted.commit);
    SignalGate adopted("commitWaitingForMerges");
    auto commit = std::async(std::launch::async, [&] {
      CollectionHelper::UpdateBuilder empty;
      return CollectionHelper(writer).submit(empty.commit(true));
    });
    auto releaseBeforeJoin = scope_guard([&] { bucket.proxy.releaseDelayed(); });
    ASSERT_TRUE(adopted.wait());
    bucket.expectVisible(reader, {"first"});
    EXPECT_EQ(old.version, bucket.state(*root).version);
    auto abandoned = bucket.proxy.putKeys() | std::views::drop(baseline);
    EXPECT_FALSE(std::ranges::any_of(abandoned, writesState));
    EXPECT_EQ(std::future_status::timeout, commit.wait_for(0s));
    std::unique_ptr<LuxirNode> successor;
    if (outcome == TAKEOVER) {
      successor = std::make_unique<LuxirNode>(bucket.writer(successorScratch, false), Mode::PULL);
      writer.collections().refreshSharedStorage(writer.getControlExecutor()).get();
      EXPECT_TRUE(index->isClosed());
    }
    bucket.proxy.releaseDelayed();
    auto result = commit.get();
    EXPECT_EQ(outcome == RESUME, result.success);
    EXPECT_EQ(outcome == RESUME, bool(result.commit));
    if (outcome == RESUME) bucket.expectVisible(reader, {"first", "second", "third"});
    else if (outcome == FAIL) {
      EXPECT_TRUE(index->isClosed());
      EXPECT_EQ(old.version, bucket.state(*root).version);
      EXPECT_FALSE(std::ranges::any_of(bucket.proxy.putKeys() | std::views::drop(baseline), writesState));
      bucket.expectVisible(reader, {"first"});
    } else {
      ASSERT_TRUE(add(*successor, "winner"));
      bucket.expectVisible(reader, {"first", "winner"});
      for (const auto& file : snapshot(reader)->files) {
        EXPECT_FALSE(std::ranges::any_of(abandoned, [&](const auto& key) { return key.ends_with('/' + file.name); }));
      }
    }
  }
}

TEST(DirectWriterTest, VersityUploadAgeFlushesIdleInverterWithoutPublishing) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  for (bool trickle : {false, true}) {
    SCOPED_TRACE(trickle);
    Versity bucket;
    Temp scratch;
    auto config = bucket.multipartWriter(scratch);
    config.store.options["s3"]["upload-max-age-ms"] = "1500";
    LuxirNode writer(config, Mode::PULL);
    largeStoredSchema(writer);
    auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
    auto root = snapshot(writer);
    auto state = bucket.state(*root);
    std::mutex mutex;
    std::vector<DeadlineScheduler::Clock::time_point> deadlines;
    DeadlineScheduler::Clock::time_point firstAttempt;
    std::atomic<int> flushAttempts = 0;
    Signal::listen("idleUploadDeadline", [&](void* owner, void* time, void*) -> void* {
      if (owner == index.get()) {
        std::lock_guard lock(mutex);
        deadlines.push_back(*(DeadlineScheduler::Clock::time_point*)time);
      }
      return nullptr;
    });
    Signal::listen("rejectIdleFlushSubmission", [&](void* owner, void* inverter, void*) -> void* {
      if (owner != index.get() || ++flushAttempts != 1) return nullptr;
      std::lock_guard lock(mutex);
      firstAttempt = DeadlineScheduler::Clock::now();
      return inverter;
    });
    auto unlisten = scope_guard([&] {
      index->close();
      Signal::unlisten("idleUploadDeadline");
      Signal::unlisten("rejectIdleFlushSubmission");
    });
    ASSERT_TRUE(largeStoredBatch(writer, 0, 40, false, false).success);
    ASSERT_TRUE(poll([&] { return bucket.segmentPart(1).has_value(); }));
    if (trickle) {
      for (int i = 0; i < 3; ++i) {
        ASSERT_TRUE(CollectionHelper(writer).index(
            flatdoc("id", "late-" + std::to_string(i), "text_w", "needle", "title_s", "late")).success);
      }
    }
    ASSERT_TRUE(poll([&] {
      return std::ranges::any_of(bucket.proxy.trace(), [](const auto& request) {
        return request.method == "POST" && !request.uploadId.empty() &&
            request.path.contains("/i/") && request.upstreamStatus == 200;
      });
    }));
    EXPECT_EQ(2, flushAttempts.load()); // The timer retried the rejected idle submission.
    {
      std::lock_guard lock(mutex);
      ASSERT_GE(deadlines.size(), trickle ? 6u : 3u); // Each release and the two timer attempts.
      EXPECT_TRUE(std::ranges::all_of(deadlines, [&](auto time) { return time == deadlines.front(); }));
      EXPECT_GE(firstAttempt, deadlines.front());
    }
    EXPECT_EQ(state.version, bucket.state(*root).version);
    CollectionHelper::UpdateBuilder commit;
    auto result = CollectionHelper(writer).submit(commit.commit());
    ASSERT_TRUE(result.success);
    ASSERT_TRUE(result.commit);
    LuxirNode reader(bucket.reader(), Mode::PULL);
    EXPECT_EQ(*result.commit, snapshot(reader)->id);
    EXPECT_EQ(trickle ? 43u : 40u, searchRows(reader).size());
  }
}

TEST(DirectWriterTest, VersityPressureRespectsIdleFlushRetryAfterRefusalAndThrow) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  using Clock = DeadlineScheduler::Clock;
  Versity bucket;
  Temp scratch;
  auto config = bucket.multipartWriter(scratch);
  config.index.pressure_flush_floor_mb = 1;
  LuxirNode writer(config, Mode::PULL);
  largeStoredSchema(writer);
  auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
  auto root = snapshot(writer);
  auto state = bucket.state(*root);
  ASSERT_TRUE(largeStoredBatch(writer, 0, 40, false, false).success);
  ASSERT_TRUE(poll([&] { return bucket.segmentPart(1).has_value(); }));

  std::vector<Clock::time_point> attempts, deadlines;
  SignalGate installed("flushInstalled", 0, 0, index.get());
  Signal::listen("beforeFlushQueueReserve", [&](void* owner, void*, void*) -> void* {
    if (owner == index.get()) {
      attempts.push_back(Clock::now());
      if (attempts.size() == 2) throw std::bad_alloc();
    }
    return nullptr;
  });
  Signal::listen("rejectIdleFlushSubmission", [&](void* owner, void* inverter, void*) -> void* {
    return owner == index.get() && (attempts.size() == 1 || attempts.size() == 3) ? inverter : nullptr;
  });
  Signal::listen("automaticFlushRetry", [&](void* owner, void* time, void*) -> void* {
    if (owner == index.get()) deadlines.push_back(*(Clock::time_point*)time);
    return nullptr;
  });
  auto unlisten = scope_guard([&] {
    index->close();
    Signal::unlisten("beforeFlushQueueReserve");
    Signal::unlisten("rejectIdleFlushSubmission");
    Signal::unlisten("automaticFlushRetry");
  });
  writer.getIndexRamBudget().setTotalBytes(1);
  ASSERT_TRUE(installed.wait());
  writer.getIndexRamBudget().setTotalBytes(0);
  index->testDrain();
  ASSERT_EQ(4u, attempts.size());
  ASSERT_EQ(3u, deadlines.size());
  for (size_t i = 0; i < deadlines.size(); ++i) {
    EXPECT_GE(deadlines[i], attempts[i] + 100ms);
    EXPECT_GE(attempts[i + 1], deadlines[i]);
  }
  EXPECT_EQ(state.version, bucket.state(*root).version);

  CollectionHelper::UpdateBuilder commit;
  ASSERT_TRUE(CollectionHelper(writer).submit(commit.commit()).success);
  LuxirNode reader(bucket.reader(), Mode::PULL);
  std::vector<std::pair<std::string, std::string>> expected;
  for (int i = 0; i < 40; ++i) expected.emplace_back(std::to_string(i), std::to_string(i));
  std::ranges::sort(expected);
  EXPECT_EQ(expected, searchRows(reader));
}

TEST(DirectWriterTest, VersityUploadAgeFlushesBusyInverterOnRelease) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Versity bucket;
  Temp scratch;
  auto config = bucket.multipartWriter(scratch);
  config.store.options["s3"]["upload-max-age-ms"] = "1500";
  LuxirNode writer(config, Mode::PULL);
  largeStoredSchema(writer);
  auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
  auto root = snapshot(writer);
  auto state = bucket.state(*root);
  using Clock = DeadlineScheduler::Clock;
  auto deadline = std::make_shared<std::atomic<Clock::duration::rep>>(0);
  Signal::listen("idleUploadDeadline", [deadline](void*, void* time, void*) -> void* {
    *deadline = ((Clock::time_point*)time)->time_since_epoch().count();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("idleUploadDeadline"); });
  SignalGate scanned("idleUploadReclaimScanned", 0, 0, index.get());
  ASSERT_TRUE(largeStoredBatch(writer, 0, 40, false, false).success);
  ASSERT_GT(deadline->load(), 0);
  SignalGate held("beforeInverterRelease", 1, 1, index.get());
  SignalGate installed("flushInstalled", 0, 0, index.get());
  auto batch = std::async(std::launch::async, [&] {
    return CollectionHelper(writer).index(flatdoc("id", "busy"));
  });
  auto release = scope_guard([&] { held.open(); });
  ASSERT_TRUE(held.wait());
  ASSERT_TRUE(scanned.wait());
  EXPECT_GE(Clock::now().time_since_epoch().count(), deadline->load());
  EXPECT_TRUE(installed.calls().empty());
  held.open();
  ASSERT_TRUE(batch.get().success);
  ASSERT_TRUE(installed.wait());
  EXPECT_EQ(state.version, bucket.state(*root).version);
}

TEST(DirectWriterTest, VersityIdlePartFailureFencesAcknowledgedAdd) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Versity bucket;
  Temp scratch, restarted;
  CommitId durable;
  {
    LuxirNode writer(bucket.multipartWriter(scratch), Mode::PULL);
    largeStoredSchema(writer);
    ASSERT_TRUE(add(writer, "first"));
    auto root = snapshot(writer);
    durable = root->id;
    auto state = bucket.state(*root);
    auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
    bucket.proxy.next({.method = "PUT", .partNumber = 1}, S3FaultProxy::DELAY, 503);
    auto release = scope_guard([&] { bucket.proxy.releaseDelayed(); });
    auto accepted = largeStoredBatch(writer, 0, 40, false, false);
    ASSERT_TRUE(accepted.success);
    ASSERT_FALSE(accepted.commit);
    ASSERT_TRUE(poll([&] { return bucket.proxy.pausedRequests() == 1; }));
    auto part = bucket.segmentPart(1);
    ASSERT_TRUE(part);
    ASSERT_FALSE(index->isClosed());
    bucket.proxy.releaseDelayed();
    ASSERT_TRUE(poll([&] { return index->isClosed() && bucket.aborted(*part); }));
    EXPECT_EQ(state.version, bucket.state(*root).version);
    EXPECT_FALSE(bucket.store.probe(part->path.substr(bucket.options.bucket.size() + 2)));
    LuxirNode reader(bucket.reader(), Mode::PULL);
    bucket.expectVisible(reader, {"first"});
  }
  LuxirNode reopened(bucket.multipartWriter(restarted), Mode::PULL);
  EXPECT_EQ(durable, snapshot(reopened)->id);
  LuxirNode reader(bucket.reader(), Mode::PULL);
  bucket.expectVisible(reader, {"first"});
}

TEST(DirectWriterTest, VersityBeginFailureAfterAnAcknowledgedBatch) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  for (bool exhausted : {false, true}) {
    SCOPED_TRACE(exhausted);
    Versity bucket;
    Temp scratch, restarted;
    CommitId durable;
    {
      auto config = bucket.multipartWriter(scratch);
      if (!exhausted) config.store.options["s3"]["max-attempts"] = "3";
      LuxirNode writer(config, Mode::PULL);
      largeStoredSchema(writer);
      ASSERT_TRUE(add(writer, "first"));
      durable = snapshot(writer)->id;
      auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
      auto begins = [&] {
        return std::ranges::count_if(bucket.proxy.trace(), [](const auto& request) {
          return request.method == "POST" && request.uploads && request.path.contains("/i/");
        });
      };
      ASSERT_TRUE(largeStoredBatch(writer, 0, 20, false, false).success); // 5 MiB stays in the first part.
      ASSERT_EQ(0, begins());
      bucket.proxy.next({.method = "POST", .uploads = true}, S3FaultProxy::UNAVAILABLE);
      auto crossing = largeStoredBatch(writer, 20, 20, false, false); // The same file passes 8 MiB.
      if (exhausted) {
        EXPECT_FALSE(crossing.success);
        ASSERT_TRUE(poll([&] { return index->isClosed(); }));
        EXPECT_EQ(1, begins());
        EXPECT_FALSE(bucket.segmentPart(1));
      } else {
        ASSERT_TRUE(crossing.success);
        EXPECT_EQ(2, begins());
        CollectionHelper::UpdateBuilder commit;
        auto result = CollectionHelper(writer).submit(commit.commit());
        ASSERT_TRUE(result.success);
        ASSERT_TRUE(result.commit);
        durable = *result.commit;
      }
    }
    LuxirNode reopened(bucket.multipartWriter(restarted), Mode::PULL);
    EXPECT_EQ(durable, snapshot(reopened)->id);
    LuxirNode reader(bucket.reader(), Mode::PULL);
    EXPECT_EQ(durable, snapshot(reader)->id);
    EXPECT_EQ(exhausted ? 1u : 41u, searchRows(reader).size());
  }
}

// A flush has no inputs to replay. The lost Complete that lets a merge write its output again still costs
// acknowledged updates here, so the writer is fenced.
TEST(DirectWriterTest, VersityLostCompleteOfAnAcknowledgedFlushFencesTheWriter) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Versity bucket;
  Temp scratch, restarted;
  CommitId durable;
  {
    auto config = bucket.multipartWriter(scratch);
    config.store.options["s3"]["max-attempts"] = "2";
    LuxirNode writer(config, Mode::PULL);
    largeStoredSchema(writer);
    ASSERT_TRUE(add(writer, "first"));
    durable = snapshot(writer)->id;
    auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
    ASSERT_TRUE(largeStoredBatch(writer, 0, 40, false, false).success); // Acknowledged, in one multipart file.
    S3FaultProxy::Match complete{.method = "POST", .uploads = false, .attempt = 1};
    bucket.proxy.next(complete, S3FaultProxy::CLOSE_BEFORE_REPLY);
    complete.attempt = 2;
    bucket.proxy.next(complete, S3FaultProxy::RESPONSE, 404, "<Error><Code>NoSuchUpload</Code></Error>");
    CollectionHelper::UpdateBuilder commit;
    EXPECT_FALSE(CollectionHelper(writer).submit(commit.commit()).success);
    ASSERT_TRUE(poll([&] { return index->isClosed(); }));
    EXPECT_EQ(0u, bucket.proxy.pending());
    EXPECT_TRUE(std::ranges::any_of(bucket.proxy.trace(), [](const auto& request) {
      return request.checksumHead && request.upstreamStatus == 404;
    }));
  }
  LuxirNode reopened(bucket.multipartWriter(restarted), Mode::PULL);
  EXPECT_EQ(durable, snapshot(reopened)->id);
  LuxirNode reader(bucket.reader(), Mode::PULL);
  EXPECT_EQ(durable, snapshot(reader)->id);
  EXPECT_EQ(1u, searchRows(reader).size());
}

TEST(DirectWriterTest, VersityTakeoverAbortsAnActivePart) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Versity bucket;
  Temp scratch, next;
  LuxirNode writer(bucket.multipartWriter(scratch), Mode::PULL);
  largeStoredSchema(writer);
  ASSERT_TRUE(add(writer, "first"));
  CollectionHelper oldWriter(writer);
  auto index = oldWriter.getIndexWriter();
  auto old = snapshot(writer);
  auto state = bucket.state(*old);
  bucket.proxy.next({.method = "PUT", .partNumber = 1}, S3FaultProxy::DELAY);
  auto release = scope_guard([&] { bucket.proxy.releaseDelayed(); });
  ASSERT_TRUE(largeStoredBatch(writer, 0, 40, false, false).success);
  ASSERT_TRUE(poll([&] { return bucket.proxy.pausedRequests() == 1; }));
  auto part = bucket.segmentPart(1);
  ASSERT_TRUE(part);
  LuxirNode successor(bucket.multipartWriter(next, false), Mode::PULL);
  auto claimed = bucket.state(*old);
  ASSERT_EQ(old->id, snapshot(successor)->id);
  EXPECT_GT(claimed.value.epoch, state.value.epoch);
  EXPECT_EQ(claimed.value.tip, state.value.tip);
  writer.collections().refreshSharedStorage(writer.getControlExecutor()).get();
  ASSERT_TRUE(index->isClosed());
  ASSERT_TRUE(poll([&] { return bucket.aborted(*part); }));
  auto rejected = oldWriter.index(flatdoc("id", "fenced"), UpdateMessage::COMMIT);
  EXPECT_FALSE(rejected.success);
  EXPECT_FALSE(rejected.commit);
  EXPECT_EQ(claimed.version, bucket.state(*old).version);
  bucket.proxy.releaseDelayed();
  EXPECT_FALSE(bucket.store.probe(part->path.substr(bucket.options.bucket.size() + 2)));
  ASSERT_TRUE(add(successor, "winner"));
  LuxirNode reader(bucket.reader(), Mode::PULL);
  bucket.expectVisible(reader, {"first", "winner"});
}

TEST(DirectWriterTest, VersityTakeoverDiscardsBusyInverterAfterSweep) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Versity bucket;
  Temp scratch, next;
  LuxirNode writer(bucket.multipartWriter(scratch), Mode::PULL);
  largeStoredSchema(writer);
  ASSERT_TRUE(add(writer, "first"));
  auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
  auto root = snapshot(writer);
  auto& workers = writer.collections().storage().find<ObjectDirFactory>()->transport().uploadWorkers();
  ASSERT_TRUE(largeStoredBatch(writer, 0, 40, false, false).success);
  ASSERT_TRUE(poll([&] {
    auto part = bucket.segmentPart(1);
    return part && part->upstreamStatus == 200 && workers.stats().flightBytes == 0;
  }));
  auto part = bucket.segmentPart(1);
  ASSERT_TRUE(part);
  EXPECT_GT(writer.getIndexRamBudget().reservedBytes(), 0);
  EXPECT_GT(workers.stats().tailBytes, 0u);

  auto wakes = std::make_shared<std::atomic<int>>(0);
  Signal::listen("rejectDeadlineWake", [wakes, index](void* owner, void* slot, void*) -> void* {
    if (owner != index.get() || slot != &index->completionReclaimSlot || !index->isClosed()) return nullptr;
    // Only the retry can sweep. Subsequent wakes cannot clean up after release.
    return ++*wakes == 2 ? nullptr : owner;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("rejectDeadlineWake"); });
  SignalGate swept("fencedIdleInvertersDiscarded", 0, 0, index.get());
  SignalGate held("beforeInverterRelease", 1, 1, index.get());
  auto batch = std::async(std::launch::async, [&] {
    return CollectionHelper(writer).index(flatdoc("id", "busy"));
  });
  auto release = scope_guard([&] { held.open(); });
  ASSERT_TRUE(held.wait());
  LuxirNode successor(bucket.multipartWriter(next, false), Mode::PULL);
  auto claimed = bucket.state(*root);
  ASSERT_EQ(root->id, snapshot(successor)->id);
  writer.collections().refreshSharedStorage(writer.getControlExecutor()).get();
  ASSERT_TRUE(index->isClosed());
  ASSERT_TRUE(swept.wait());
  EXPECT_GE(wakes->load(), 2);
  EXPECT_FALSE(bucket.aborted(*part));
  held.open();
  auto rejected = batch.get();
  EXPECT_FALSE(rejected.success);
  EXPECT_FALSE(rejected.commit);
  EXPECT_EQ("writer_closed", rejected.error_code);
  EXPECT_TRUE(bucket.aborted(*part));
  EXPECT_EQ(1u, swept.calls().size());
  EXPECT_EQ(0, writer.getIndexRamBudget().reservedBytes());
  EXPECT_EQ(0u, workers.stats().allocatedBytes);
  EXPECT_EQ(claimed.version, bucket.state(*root).version);
  EXPECT_FALSE(bucket.store.probe(part->path.substr(bucket.options.bucket.size() + 2)));
  ASSERT_TRUE(add(successor, "winner"));
  LuxirNode reader(bucket.reader(), Mode::PULL);
  bucket.expectVisible(reader, {"first", "winner"});
}

TEST(DirectWriterTest, VersityCrashDuringAndAfterMultipart) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  if (const char* role = TestProcess::role()) {
    auto args = std::string_view(role);
    auto split = args.find('|');
    ASSERT_NE(args.npos, split);
    auto config = directWriterConfig(TestProcess::path(), std::string(args.substr(split + 1)),
                                     std::string(args.substr(0, split)));
    config.index.max_ram_mb = 0;
    config.index.max_inverter_ram_mb = 256;
    LuxirNode writer(config, Mode::PULL);
    TestProcess::reply('R');
    ASSERT_EQ('C', TestProcess::command());
    largeStoredBatch(writer, 0, 76, true, false);
    ADD_FAILURE() << "commit returned before the multipart crash boundary";
    return;
  }

  for (bool completed : {false, true}) {
    SCOPED_TRACE(completed);
    Versity bucket;
    Temp seed, killed, restarted;
    CommitId durable;
    {
      LuxirNode writer(bucket.multipartWriter(seed), Mode::PULL);
      largeStoredSchema(writer);
      ASSERT_TRUE(add(writer, "first"));
      durable = snapshot(writer)->id;
    }
    std::optional<ObjectStore::Upload> cleanup;
    auto abortFixture = scope_guard([&] {
      try { if (cleanup) bucket.store.abortUpload(*cleanup); }
      catch (const std::exception& e) { ADD_FAILURE() << e.what(); }
    });
    std::optional<S3FaultProxy::Request> first;
    std::string key;
    LuxirNode reader(bucket.reader(), Mode::PULL);
    {
      TestProcess child(killed.path, bucket.proxy.endpoint() + '|' + bucket.prefix);
      ASSERT_EQ('R', child.receive());
      if (completed) bucket.proxy.nextPut(Manifest::kPrefix, S3FaultProxy::DELAY);
      else bucket.proxy.next({.method = "PUT", .partNumber = 2}, S3FaultProxy::DELAY);
      child.send('C');
      ASSERT_TRUE(poll([&] { return bucket.proxy.pausedRequests() == 1; }));
      first = bucket.segmentPart(1);
      ASSERT_TRUE(first);
      ASSERT_EQ(200u, first->upstreamStatus);
      key = first->path.substr(bucket.options.bucket.size() + 2);
      if (!completed) {
        auto trace = bucket.proxy.trace();
        auto begin = std::ranges::find_if(trace, [&](const auto& request) {
          return request.path == first->path && request.uploads && !request.initiatedId.empty();
        });
        ASSERT_NE(trace.end(), begin);
        cleanup = ObjectStore::Upload{key, begin->initiatedId};
      }
      EXPECT_EQ(completed, bool(bucket.store.probe(key)));
      bucket.expectVisible(reader, {"first"});
    }
    LuxirNode writer(bucket.multipartWriter(restarted), Mode::PULL);
    EXPECT_EQ(durable, snapshot(writer)->id);
    bucket.expectVisible(reader, {"first"});
    ASSERT_TRUE(add(writer, "last"));
    bucket.expectVisible(reader, {"first", "last"});
    EXPECT_EQ(snapshot(writer)->id, snapshot(reader)->id);
    EXPECT_FALSE(std::ranges::any_of(bucket.proxy.trace(), [&](const auto& request) {
      return request.method == "DELETE" && request.path == first->path && request.uploadId == first->uploadId;
    }));
    EXPECT_FALSE(std::ranges::any_of(bucket.proxy.trace(), [](const auto& request) {
      return request.method == "GET" && (request.uploads || !request.uploadId.empty());
    }));
    EXPECT_FALSE(std::filesystem::exists(restarted.path / "t"));
  }
}

TEST(DirectWriterTest, VersitySameIdTakeoverWhilePublishing) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  for (auto [point, fault] : {std::pair(Write::MANIFEST, S3FaultProxy::DELAY_AND_DROP),
                             std::pair(Write::MANIFEST, S3FaultProxy::DELAY),
                             std::pair(Write::STATE, S3FaultProxy::DELAY)}) {
    SCOPED_TRACE(basename(point));
    SCOPED_TRACE(fault);
    Versity bucket;
    Temp scratch, different, successorScratch;
    LuxirNode writer(bucket.writer(scratch), Mode::PULL);
    ASSERT_TRUE(add(writer, "first"));
    CollectionHelper existing(writer);
    auto index = existing.getIndexWriter();
    auto old = snapshot(writer);
    auto oldState = bucket.state(*old);
    auto before = bucket.proxy.putKeys().size();
    bucket.proxy.nextPut(basename(point), fault);
    auto commit = std::async(std::launch::async, [&] { return commitRow(writer, "fenced"); });
    auto release = scope_guard([&] { bucket.proxy.releaseDelayed(); });
    ASSERT_TRUE(poll([&] { return bucket.proxy.pausedRequests() == 1; }));
    auto differentId = bucket.writer(different, false);
    differentId.node.id = "different-direct-node";
    EXPECT_THROW((void)LuxirNode(differentId, Mode::PULL), ObjectReservationConflict);
    auto abandoned = bucket.proxy.putKeys() | std::views::drop(before);
    LuxirNode successor(bucket.writer(successorScratch, false), Mode::PULL);
    EXPECT_EQ(old->id, snapshot(successor)->id);
    auto claimed = bucket.state(*old);
    EXPECT_EQ(oldState.value.tip, claimed.value.tip);
    EXPECT_NE(oldState.value.epoch, claimed.value.epoch);
    bucket.proxy.releaseDelayed();
    auto outcome = commit.get();
    EXPECT_FALSE(outcome.success);
    EXPECT_FALSE(outcome.commit);
    EXPECT_TRUE(index->isClosed());
    EXPECT_FALSE(existing.index(flatdoc("id", "too late")).success);
    EXPECT_THROW((void)CollectionHelper(writer), CollectionUnavailableError);
    EXPECT_EQ(claimed.version, bucket.state(*old).version);
    if (fault == S3FaultProxy::DELAY_AND_DROP) {
      EXPECT_FALSE(std::ranges::any_of(bucket.proxy.putKeys() | std::views::drop(before), writesState));
    }
    ASSERT_TRUE(add(successor, "winner"));
    LuxirNode reader(bucket.reader(), Mode::PULL);
    bucket.expectVisible(reader, {"first", "winner"});
    for (const auto& file : snapshot(reader)->files) {
      EXPECT_FALSE(std::ranges::any_of(abandoned, [&](const auto& key) { return key.ends_with('/' + file.name); }));
    }
  }
}

TEST(DirectWriterTest, VersityLateBitmapCannotReplaceRetry) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Versity bucket;
  Temp scratch, restarted;
  auto writer = std::make_unique<LuxirNode>(bucket.writer(scratch), Mode::PULL);
  writer->getIndexRamBudget().setTotalBytes(0); // Leave delete retries to the explicit commit.
  auto helper = std::make_unique<CollectionHelper>(*writer);
  ASSERT_TRUE(helper->indexAll({
      flatdoc("id", "a", "text_w", "needle", "title_s", "stored a"),
      flatdoc("id", "b", "text_w", "needle", "title_s", "stored b"),
      flatdoc("id", "c", "text_w", "needle", "title_s", "stored c")}, UpdateMessage::COMMIT).success);
  auto old = snapshot(*writer);
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(old->bytes, arena);
  ASSERT_EQ(1u, info.segments.size());
  auto key = Postings::segmentKey(info.segments.front().seg_id, info.writer_epoch);
  auto first = Postings::getLiveDocsFileName(key, 1, info.writer_epoch);
  auto retry = Postings::getLiveDocsFileName(key, 2, info.writer_epoch);
  auto tree = bucket.tree(*old);

  bucket.proxy.nextPut(first, S3FaultProxy::CLOSE_AND_DELAY);
  EXPECT_FALSE(helper->deleteById("a", UpdateMessage::COMMIT).success);
  EXPECT_EQ(1u, bucket.proxy.pausedRequests());
  EXPECT_FALSE(bucket.store.probe(tree + first));
  LuxirNode reader(bucket.reader(), Mode::PULL);
  bucket.expectVisible(reader, {"a", "b", "c"});
  ASSERT_TRUE(helper->deleteById("b", UpdateMessage::COMMIT).success);
  auto selected = snapshot(*writer);
  EXPECT_TRUE(std::ranges::contains(selected->files, retry, &FileDescriptor::name));
  auto installed = readObjectRanges(bucket.store, tree + retry);
  ASSERT_TRUE(installed);
  bucket.proxy.releaseDelayed();
  ASSERT_TRUE(poll([&] { return bool(bucket.store.probe(tree + first)); }));
  auto late = readObjectRanges(bucket.store, tree + first);
  ASSERT_TRUE(late);
  EXPECT_NE(*late, *installed);
  auto after = readObjectRanges(bucket.store, tree + retry);
  ASSERT_TRUE(after);
  EXPECT_EQ(*after, *installed);
  bucket.expectVisible(reader, {"c"});
  helper.reset();
  writer.reset();
  LuxirNode reopened(bucket.writer(restarted, false), Mode::PULL);
  EXPECT_EQ(selected->id, snapshot(reopened)->id);
  ASSERT_TRUE(add(reopened, "last"));
  ASSERT_TRUE(CollectionHelper(reopened).indexAll({}, UpdateMessage::COMMIT, 1).success);
  bucket.expectVisible(reader, {"c", "last"});
}

} // namespace
} // namespace luxir::test
