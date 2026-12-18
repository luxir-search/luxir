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
      auto stored = store.getWhole(tree(*root) + file.name, file.size);
      ASSERT_TRUE(stored) << file.name;
      EXPECT_EQ(file.size, stored->bytes.size()) << file.name;
      EXPECT_EQ(file.xxh3, XXH3_64bits(stored->bytes.data(), stored->bytes.size())) << file.name;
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
  verifyReplyLoss(S3FaultProxy::LOSE_REPLY, {Write::SEGMENT, Write::MANIFEST, Write::STATE});
}

TEST(DirectWriterTest, VersityDroppedCommitWrites) {
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
  EXPECT_TRUE(index->isClosed());
  EXPECT_EQ(stateBefore.version, bucket.state(*old).version);
  LuxirNode reader(bucket.reader(), Mode::PULL);
  bucket.expectVisible(reader, {"first"});
  EXPECT_EQ(old->id, snapshot(reader)->id);
}

TEST(DirectWriterTest, VersityLateManifestCannotReplaceLaterCommit) {
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
        auto body = bucket.store.getWhole(key, 8 << 20);
        ASSERT_TRUE(body) << key;
        filesAtCrash.emplace(key, std::move(body->bytes));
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
      if (auto found = bucket.store.getWhole(key, 8 << 20)) {
        EXPECT_EQ(bytes, found->bytes) << key;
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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

TEST(DirectWriterTest, VersitySameIdTakeoverWhilePublishing) {
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
  auto installed = bucket.store.getWhole(tree + retry, 1024);
  ASSERT_TRUE(installed);
  bucket.proxy.releaseDelayed();
  ASSERT_TRUE(poll([&] { return bool(bucket.store.probe(tree + first)); }));
  auto late = bucket.store.getWhole(tree + first, 1024);
  ASSERT_TRUE(late);
  EXPECT_NE(late->bytes, installed->bytes);
  auto after = bucket.store.getWhole(tree + retry, 1024);
  ASSERT_TRUE(after);
  EXPECT_EQ(after->bytes, installed->bytes);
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
