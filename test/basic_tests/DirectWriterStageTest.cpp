// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
  ColdMergeBucket bucket;
  Temp scratch;
  LuxirNode writer(bucket.config(scratch, 64 * MiB, 4 * MiB), Mode::PULL);
  ASSERT_TRUE(writer.collections().objectMergeStageStats());
  closeDuringAutomaticRamRetry(writer);
}

TEST(DirectWriterTest, VersityBusyStagingDefersAutomaticButForcedUsesCache) {
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
  LuxirNode writer(bucket.config(cold, 2 * MiB, allowance), Mode::PULL);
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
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
