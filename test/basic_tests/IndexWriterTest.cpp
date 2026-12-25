// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0


#include "luxir/store/OperationReadScope.h"
#include "luxir/reader/SegmentCore.h"
#include "test/StorageTestUtils.h"
#include <glaze/glaze.hpp>
#include <gtest/gtest.h>
#include <array>
#include <iostream>
#include <limits>
#include <filesystem>
#include <thread>
#include <random>
#include <atomic>
#include <condition_variable>
#include <map>
#include <set>
#include <mutex>
#include <memory>
#include <latch>
#include <format>

#include <CLI/CLI.hpp>
#include <oneapi/tbb/flow_graph.h>
#include <luxir/index/Inverter.h>
#include <luxir/server/ProtoUpdateMessage.h>

#include "luxir/index/IndexWriter.h"
#include "luxir/store/CheckedDirFactory.h"
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/search/IndexReader.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"
#include <future>
#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/GrpcClient.h"
#include "luxir/server/GRPCServer.h"
#include <grpcpp/grpcpp.h>
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"
#include "test/SignalGate.h"
#include "test/TestUtils.h"

#define TEST_DEBUG LOG_TRACE
// #define TEST_DEBUG LOG_DEBUG

using namespace std;
using namespace luxir;

class IndexWriterTest : public LuxirTest {
public:
  std::string field = "text_w";

  // Until the guard is destroyed, a publication's reader open fails, so the
  // snapshot is published without a reader and searches reopen it.
  static auto failPublicationOpens() {
    Signal::listen("indexReaderPreparing", [](void*, void*, void*) -> void* {
      throw std::runtime_error("injected publication open failure");
    });
    return scope_guard([] { Signal::unlisten("indexReaderPreparing"); });
  }

  void addDoc(IndexWriter& iw, bool flush = false) {
    auto* inverter = &iw.obtainInverter();
    auto* fieldHandler = &inverter->getIndexHandler(field);
    std::string doc1 = "test";
    inverter->startDoc();
    fieldHandler->index(*inverter, doc1);
    inverter->finishDoc();
    iw.releaseInverter(*inverter, flush);
  }

  // Completes through a future so a lost completion fails the test instead of hanging it.
  class ProbeUpdate final : public UpdateMessage {
  public:
    std::function<void()> body;
    std::promise<void> completed;
    std::atomic<int> completions = 0;
    void handle(IndexWriter& iw) override { unused(iw); if (body) body(); }
    void done(IndexWriter& iw) override { unused(iw); ++completions; completed.set_value(); }
  };

  static bool completes(ProbeUpdate& msg, IndexWriter& iw) {
    auto completed = msg.completed.get_future();
    return iw.submitUpdate(&msg)
        && completed.wait_for(std::chrono::seconds(30)) == std::future_status::ready;
  }
};

TEST_F(IndexWriterTest, closePreservesBorrowedInverter) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  auto& inverter = writer.obtainInverter();
  char* bytes = inverter.pool.alloc(1024);
  std::memset(bytes, 'x', 1024);
  writer.close();
  EXPECT_EQ(bytes[1023], 'x');
  EXPECT_NO_THROW(writer.releaseInverter(inverter));
}

TEST_F(IndexWriterTest, closeIsIdempotentAndRejectsNewEntryPoints) {
  class NoopUpdate final : public UpdateMessage {
  public:
    Blocker blocker;
    bool handled = false;
    void handle(IndexWriter& iw) override { unused(iw); handled = true; }
    void done(IndexWriter& iw) override { unused(iw); blocker.notify(); }
  };

  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  auto heldReader = writer.snapshots.readers.getReader();
  writer.close();
  EXPECT_NO_THROW(writer.close());

  // The graph admits the message and rejects it at the entry node, so it completes
  // with an error without ever being handled.
  NoopUpdate update;
  EXPECT_TRUE(writer.submitUpdate(&update));
  update.blocker.wait();
  EXPECT_TRUE(update.result.errored());
  EXPECT_FALSE(update.handled);

  EXPECT_EQ(heldReader, writer.snapshots.readers.getReader());
  writerSnapshots.close();
  EXPECT_EQ(heldReader->schema(), writerSnapshots.readers.getSchema());
  EXPECT_THROW(writerSnapshots.acquire(), SnapshotExpiredError);
  EXPECT_THROW(writer.snapshots.readers.getReader(), ApiError);
  EXPECT_NE(nullptr, heldReader);
}

namespace {

class TimedCommitMessage final : public UpdateMessage {
  std::mutex mutex;
  std::condition_variable condition;
  bool completed = false;

public:
  TimedCommitMessage() {
    commit = COMMIT;
  }

  void handle(IndexWriter& iw) override {
    unused(iw);
  }

  void done(IndexWriter& iw) override {
    unused(iw);
    // Notify under the lock: a waiter may destroy this message once it sees completion.
    const std::lock_guard<std::mutex> lock(mutex);
    completed = true;
    condition.notify_one();
  }

  bool waitFor(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex);
    return condition.wait_for(lock, timeout, [this]() { return completed; });
  }
};

bool waitForMergesCommit(IndexWriter& iw) {
  class BlockingWaitForMergesCommit final : public UpdateMessage {
  public:
    Blocker blocker;
    bool success = false;

    BlockingWaitForMergesCommit() {
      commit = COMMIT;
      waitForMerges = true;
    }

    void handle(IndexWriter& iw) override {
      unused(iw);
    }

    void done(IndexWriter& iw) override {
      unused(iw);
      success = !result.errored();
      blocker.notify();
    }
  };

  BlockingWaitForMergesCommit msg;
  bool submitted = iw.submitUpdate(&msg);
  assert(submitted);
  unused(submitted);
  msg.blocker.wait();
  return msg.success;
}

// Polls until `done` holds, so a missed event fails the test instead of hanging it.
template <class Done>
bool eventually(Done done) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!done()) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// The graph may still complete a pass that timed out, so it keeps the message.
void runDeletePass(IndexWriter& writer) {
  auto pass = std::make_unique<TimedCommitMessage>();
  pass->commit = UpdateMessage::NO_COMMIT;
  pass->applyOnly = true;
  ASSERT_TRUE(writer.commitFinishNode->try_put(pass.get()));
  if (!pass->waitFor(std::chrono::seconds(10))) {
    (void)pass.release();
    FAIL() << "delete pass did not complete";
  }
  EXPECT_TRUE(pass->result.ok());
}

// Ids of the published live documents, with multiplicity.
std::multiset<std::string> publishedIds(luxir::test::CollectionHelper& helper) {
  auto req = luxir::test::localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id"}).limit(1000);
  req->execute();
  EXPECT_OK(req);
  std::multiset<std::string> ids;
  for (const auto& doc : req->getDocs()) ids.insert(std::get<std::string>(*luxir::test::find(doc, "id")));
  return ids;
}

uint32_t randomForceMergeTarget(Rng& r) {
  if (r.rint(100) >= 12) return 0;
  return (uint32_t)r.rint(3) + 1;
}

bool segmentPrefixAbsent(Directory& dir, uint64_t segId, uint64_t creatorEpoch) {
  std::vector<Directory::FileInfo> files;
  dir.listFiles(files);
  auto prefix = Postings::getIndexFileNamePrefix(segId, creatorEpoch);
  for (const auto& file : files) {
    if (file.name.starts_with(prefix)) return false;
  }
  return true;
}

auto failFileCreation(Directory& dir, std::vector<std::string> filenames) {
  Signal::listen("checkedCreateFile", [&dir, filenames = std::move(filenames)](void* source, void* name, void*) -> void* {
    return source == &dir && std::ranges::contains(filenames, *(std::string_view*)name) ? source : nullptr;
  });
  return scope_guard([] { Signal::unlisten("checkedCreateFile"); });
}

auto failFileCreation(Directory& dir, std::string filename) {
  return failFileCreation(dir, std::vector<std::string>{std::move(filename)});
}

// An uncapped budget runs no delete passes, so packets wait for a commit.
void holdDeletePasses(LuxirNode& node) { node.getIndexRamBudget().setTotalBytes(0); }

// Any finite budget runs passes. This one sits far above what these tests
// reserve (nothing, when they call this), so no release is a pressure event.
void enableDeletePasses(LuxirNode& node, IndexWriter& writer) {
  writer.setMergeFactor(1000);
  writer.perInverterRamBytes = 1;
  node.getIndexRamBudget().setTotalBytes(1 << 30);
}

} // namespace


TEST_F(IndexWriterTest, mergeFactorComesFromNodeConfig) {
  EXPECT_EQ(LuxirConfig{}.index.merge_factor,
            LogMergePolicy::DEFAULT_MERGE_FACTOR);

  LuxirConfig config;
  CLI::App app;
  config.addOptions(app);
  app.parse("--indexing.merge-factor 1000");
  ASSERT_EQ(config.index.merge_factor, 1000);

  LuxirNode node(config);
  luxir::test::CollectionHelper main(node);
  EXPECT_EQ(main.getIndexWriter()->mergeFactor, 1000);
  EXPECT_EQ(node.getOrCreateCollection("other")->getShard()->getIndexWriter()->mergeFactor,
            1000);

  LuxirConfig invalidConfig;
  CLI::App invalidApp;
  invalidConfig.addOptions(invalidApp);
  EXPECT_THROW(invalidApp.parse("--indexing.merge-factor 1"), CLI::ValidationError);
}


// The per-inverter RAM cap is clamped below the MemPool 4 GiB addressability
// ceiling, with headroom for one batch's overshoot past the cap.
TEST_F(IndexWriterTest, inverterRamCapClampedToPoolAddressability) {
  LuxirConfig config;
  CLI::App app;
  config.addOptions(app);
  app.parse("--indexing.max-inverter-ram-mb 8192");
  config.normalize();
  EXPECT_EQ(config.index.max_inverter_ram_mb, IndexConfig::MAX_INVERTER_RAM_CAP_MB);
  // Clamped cap plus a full 256 KiB-block overshoot still fits addressability.
  EXPECT_LE((uint64_t)config.index.max_inverter_ram_mb * 1024 * 1024,
            (uint64_t)MemPool::MAX_BUFFERS * MemPool::BYTE_BLOCK_SIZE - 256 * 1024 * 1024);
}


// The node-wide RAM budget derives from system RAM, and the indexing cap from
// the node budget, unless either is set explicitly.
TEST_F(IndexWriterTest, ramBudgetsDeriveFromNodeBudget) {
  ASSERT_GT(systemRamBytes(), 0);
  LuxirConfig autoConfig;
  autoConfig.normalize();
  EXPECT_EQ(autoConfig.max_ram_mb, systemRamBytes() / (1024 * 1024) / 4);
  EXPECT_EQ(autoConfig.index.max_ram_mb, autoConfig.max_ram_mb / 2);

  auto parsed = [](const std::string& args) {
    LuxirConfig config;
    CLI::App app;
    config.addOptions(app);
    app.parse(args);
    config.normalize();
    return config;
  };

  // The node budget flows to the indexing share; an explicit share overrides it.
  EXPECT_EQ(parsed("--max-ram-mb 16384").index.max_ram_mb, 8192);
  EXPECT_EQ(parsed("--max-ram-mb 16384 --indexing.max-ram-mb 1024").index.max_ram_mb, 1024);
  // 0 is unlimited, and an unlimited node budget leaves indexing unlimited too.
  EXPECT_EQ(parsed("--max-ram-mb 0").index.max_ram_mb, 0);
  // A read-only node never indexes, so it carves out no indexing share.
  EXPECT_EQ(parsed("--read-only --store.backend fs --max-ram-mb 16384").index.max_ram_mb, 0);

  // One inverter may hold the whole indexing budget, but never more than the
  // pool can address - which is all an unlimited budget leaves to bound it.
  EXPECT_EQ(parsed("--max-ram-mb 4096").index.max_inverter_ram_mb, 2048);
  EXPECT_EQ(parsed("--max-ram-mb 0").index.max_inverter_ram_mb,
            IndexConfig::MAX_INVERTER_RAM_CAP_MB);
  EXPECT_EQ(parsed("--max-ram-mb 65536").index.max_inverter_ram_mb,
            IndexConfig::MAX_INVERTER_RAM_CAP_MB);
  EXPECT_EQ(parsed("--max-ram-mb 4096 --indexing.max-inverter-ram-mb 64").index.max_inverter_ram_mb, 64);

  // A node built from a config that never saw normalize() still gets budgets.
  LuxirNode node{LuxirConfig{}};
  EXPECT_EQ(node.getIndexRamBudget().totalBytes(), autoConfig.index.max_ram_mb * 1024 * 1024);
}


TEST_F(IndexWriterTest, automaticMergesCanBeTurnedOff) {
  test::CollectionHelper helper;
  helper.clear();
  auto writer = helper.getIndexWriter();
  auto settle = [&] {
    test::CollectionHelper::UpdateBuilder b;
    helper.submit(b.commit(true));
    return helper.durableSegmentCount();
  };
  writer->setAutomaticMerges(false);
  writer->setMergeFactor(2);
  for (auto id : {"1", "2", "3"}) helper.index(test::flatdoc("id", id), UpdateMessage::COMMIT);
  EXPECT_EQ(3u, settle());
  writer->setAutomaticMerges(true);
  EXPECT_GT(3u, settle());
}

TEST_F(IndexWriterTest, firstCommitAfterReloadCompletes) {
  auto dir = std::make_unique<RAMDir>();
  {
    CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(*dir));
    IndexWriter writer(writerSnapshots);
    writer.setMergeFactor(2);

    // Models a later update that auto-flushed while an earlier commit was in
    // flight. Merge it first to ensure the merged segment preserves the source
    // version envelope used to derive the manifest high-water.
    auto flushAtVersion = [&](uint64_t version, std::string_view value) {
      auto& inverter = writer.obtainInverter(version);
      auto& fieldHandler = inverter.getIndexHandler(field);
      inverter.startDoc();
      fieldHandler.index(inverter, value);
      inverter.finishDoc();
      writer.releaseInverter(inverter, true);
      writer.updateGraph->wait_for_all();
    };
    flushAtVersion(9, "first higher version segment");
    flushAtVersion(10, "second higher version segment");
    writer.commit();
    auto info = luxir::test::readDurableIndexInfo(*dir);
    EXPECT_EQ(info->segments.size(), 1u);
    EXPECT_EQ(info->update_version, 10u);
  }

  CommitSnapshotRegistry snapshots(*dir);

  auto writer = std::make_unique<IndexWriter>(snapshots);
  auto msg = std::make_unique<TimedCommitMessage>();
  ASSERT_TRUE(writer->submitUpdate(msg.get()));

  if (!msg->waitFor(std::chrono::seconds(3))) {
    (void)writer.release();
    (void)msg.release();
    (void)dir.release();
    FAIL() << "first commit after reload did not complete";
  }
  writer->updateGraph->wait_for_all();
  EXPECT_FALSE(msg->result.errored());
  EXPECT_EQ(msg->updateVersion, 11u);
  EXPECT_EQ(luxir::test::readDurableIndexInfo(*dir)->update_version, 11u);
}


TEST_F(IndexWriterTest, failedCommitAdmissionDoesNotLeaveSequencerHole) {
  auto dir = std::make_unique<RAMDir>();
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(*dir));
  auto writer = std::make_unique<IndexWriter>(snapshots);
  auto failed = std::make_unique<TimedCommitMessage>();

  Signal::listen("initiateCommit", [](void*, void*, void*) -> void* {
    throw std::runtime_error("injected commit admission failure");
  });
  bool accepted;
  bool completed;
  size_t suppressed;
  {
    ExpectLog quiet("injected commit admission failure");
    accepted = writer->submitUpdate(failed.get());
    completed = accepted && failed->waitFor(std::chrono::seconds(3));
    suppressed = quiet.suppressed();
  }
  Signal::unlisten("initiateCommit");
  if (!completed) {
    (void)writer.release();
    (void)failed.release();
    (void)dir.release();
    FAIL() << "commit with injected admission failure did not complete";
  }
  ASSERT_TRUE(accepted);
  EXPECT_GT(suppressed, 0u);
  ASSERT_TRUE(failed->result.errored());

  auto subsequent = std::make_unique<TimedCommitMessage>();
  ASSERT_TRUE(writer->submitUpdate(subsequent.get()));
  if (!subsequent->waitFor(std::chrono::seconds(3))) {
    (void)writer.release();
    (void)failed.release();
    (void)subsequent.release();
    (void)dir.release();
    FAIL() << "commit after failed admission did not complete";
  }
  writer->updateGraph->wait_for_all();
  EXPECT_FALSE(subsequent->result.errored());
}


TEST_F(IndexWriterTest, simple) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  auto* inverter = &iw.obtainInverter();
  auto* fieldHandler = &inverter->getIndexHandler(field);

  std::string doc1 = "now is the time for all good men";
  inverter->startDoc();
  fieldHandler->index(*inverter, doc1);
  inverter->finishDoc();

  iw.releaseInverter(*inverter);
  iw.commit();

  IndexReader r1(dir);
  ASSERT_EQ(1, r1.segments().size());
  ASSERT_EQ(1, r1.maxDoc());

  inverter = &iw.obtainInverter();
  fieldHandler = &inverter->getIndexHandler(field);

  doc1 = "to come to the aid";
  inverter->startDoc();
  fieldHandler->index(*inverter, doc1);
  inverter->finishDoc();
  doc1 = "of their country";
  inverter->startDoc();
  fieldHandler->index(*inverter, doc1);
  inverter->finishDoc();

  iw.releaseInverter(*inverter);
  iw.commit();

  IndexReader r2(dir);
  ASSERT_EQ(2, r2.segments().size());
  ASSERT_EQ(3, r2.maxDoc());
  ASSERT_GT(r2.commitTime(), r1.commitTime());
}

// stats() is the one reader that runs concurrently with the commit/merge
// threads, so hammer it while both are active.  It must always observe a
// coherent snapshot: committed segments are a subset of writer-visible ones,
// and live docs never exceed max docs.
TEST_F(IndexWriterTest, statsConcurrentWithCommitsAndMerges) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  std::atomic_bool stop = false;
  std::atomic_uint64_t samples = 0;

  std::thread reader([&]() {
    while (!stop.load(std::memory_order_relaxed)) {
      auto s = iw.stats(true);
      ASSERT_LE(s.committedSegments, s.segments);
      ASSERT_EQ(s.segments, s.segmentStats.size());
      ASSERT_LE(s.liveDocs, s.maxDocs);
      uint64_t committed = 0, maxDocs = 0, liveDocs = 0, segBytes = 0;
      for (const auto& seg : s.segmentStats) {
        if (seg.committed) committed++;
        ASSERT_LE(seg.liveDocs, seg.maxDoc);
        maxDocs += (uint64_t)seg.maxDoc;
        liveDocs += (uint64_t)seg.liveDocs;
        segBytes += seg.bytes;
      }
      // Per-segment records must add up to the rolled-up totals.
      ASSERT_EQ(committed, s.committedSegments);
      ASSERT_EQ(maxDocs, s.maxDocs);
      ASSERT_EQ(liveDocs, s.liveDocs);
      // Segment bytes and totalBytes come from the same listing; a segment
      // that disappeared between the segment snapshot and the listing
      // reports 0, so <= holds even mid-merge.
      ASSERT_LE(segBytes, s.totalBytes);
      samples++;
    }
  });

  for (int round = 0; round < 40; round++) {
    for (int i = 0; i < 5; i++) addDoc(iw);
    iw.commit();
    if (round % 8 == 7) iw.mergeSegments();
  }
  stop.store(true, std::memory_order_relaxed);
  reader.join();

  EXPECT_GT(samples.load(), 0u);
  auto final = iw.stats(true);
  EXPECT_EQ(200u, final.maxDocs);
  EXPECT_EQ(final.segments, final.committedSegments);
}

TEST_F(IndexWriterTest, statsBytes) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  for (int i = 0; i < 3; i++) addDoc(iw);
  iw.commit();
  for (int i = 0; i < 2; i++) addDoc(iw);
  iw.commit();

  auto s = iw.stats(true);
  EXPECT_EQ(s.totalBytes, dir.totalBytes());
  uint64_t segBytes = 0;
  for (const auto& seg : s.segmentStats) {
    EXPECT_GT(seg.bytes, 0u);
    segBytes += seg.bytes;
  }
  // The manifest (and any other non-segment files) account for the gap.
  EXPECT_LT(segBytes, s.totalBytes);
}

// Test retrieving IndexReader from the IndexWriter
TEST_F(IndexWriterTest, getReader) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  auto reader = iw.snapshots.readers.getReader();
  ASSERT_EQ(0, reader->maxDoc());
  ASSERT_EQ(0, reader->segments().size());  // could change depending on impl

  addDoc(iw);

  // no commit, so getIndexReader() should return the same reader
  auto reader2 = iw.snapshots.readers.getReader();
  ASSERT_EQ(reader, reader2);

  // now make it visible.
  iw.commit();
  reader = iw.snapshots.readers.getReader();
  ASSERT_EQ(1, reader->maxDoc());
  ASSERT_EQ(1, reader->segments().size());

  // A commit opens its reader on publication; the first search after it
  // finds the reader published and reopens nothing.
  int searchOpens = 0;
  Signal::listen("indexReaderOpening", [&](void*, void*, void*) -> void* { searchOpens++; return nullptr; });
  auto unlisten = scope_guard([] { Signal::unlisten("indexReaderOpening"); });
  addDoc(iw);
  iw.commit();
  EXPECT_EQ(iw.snapshots.snapshot()->id.index_gen, iw.snapshots.readers.indexReader.load()->commitId());
  reader = iw.snapshots.readers.getReader();
  EXPECT_EQ(2, reader->maxDoc());
  EXPECT_EQ(reader, iw.snapshots.readers.getReader(1));
  EXPECT_EQ(0, searchOpens);

  // When the open on publication fails, freshness decides who reopens.
  {
    auto failing = failPublicationOpens();
    addDoc(iw);
    iw.commit();
  }
  EXPECT_EQ(reader, iw.snapshots.readers.getReader(10000000));  // can be up to 10 seconds old
  std::this_thread::sleep_for(std::chrono::microseconds(1));
  reader2 = iw.snapshots.readers.getReader(1);  // may be at most 1 microsecond old
  EXPECT_NE(reader, reader2);
  EXPECT_EQ(3, reader2->maxDoc());
  EXPECT_EQ(1, searchOpens);
}

// While a search reopens (its open blocked from inside), a request the
// published reader satisfies takes it at once. One that needs the new
// snapshot waits and is counted: freshness_ms=0 always, and a tolerant one
// when the schema changed, since a schema change always forces a reopen.
TEST_F(IndexWriterTest, reopenInProgressBlocksOnlyRequestsThatNeedIt) {
  for (bool schemaChange : {false, true}) {
    SCOPED_TRACE(schemaChange ? "schema" : "commit");
    RAMDir dir;
    CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
    IndexWriter iw(iwSnapshots);
    auto metrics = std::make_shared<Metrics>();
    iw.snapshots.readers.metrics = metrics;
    addDoc(iw);
    iw.commit();
    auto reader = iw.snapshots.readers.getReader();
    {
      auto failing = failPublicationOpens();
      if (schemaChange) iw.setSchema(Schema::createDefaultSchema());
      else {
        addDoc(iw);
        iw.commit();
      }
    }
    auto waits = [&] {
      return metrics->counts().activities[metricActivity(MetricStage::READER_WAIT)].started;
    };
    auto waitFor = [&](uint64_t n) {
      for (int i = 0; i < 10000 && waits() < n; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    };
    std::future<std::shared_ptr<IndexReader>> tolerant, strict;
    bool tolerantReturned = false, strictWaited = false;
    Signal::listen("indexReaderOpening", [&](void*, void*, void*) -> void* {
      if (tolerant.valid()) return nullptr;
      tolerant = std::async(std::launch::async, [&] { return iw.snapshots.readers.getReader(10'000'000); });
      if (schemaChange) waitFor(1);
      else tolerantReturned = tolerant.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
      strict = std::async(std::launch::async, [&] { return iw.snapshots.readers.getReader(0); });
      waitFor(schemaChange ? 2 : 1);
      strictWaited = strict.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout;
      return nullptr;
    });
    auto cleanup = scope_guard([] { Signal::unlisten("indexReaderOpening"); });
    auto fresh = iw.snapshots.readers.getReader();
    ASSERT_TRUE(tolerant.valid() && strict.valid());
    EXPECT_TRUE(strictWaited);
    EXPECT_EQ(fresh, strict.get());
    EXPECT_NE(reader, fresh);
    EXPECT_EQ(iw.getSchema(), fresh->schema());
    if (schemaChange) {
      EXPECT_EQ(fresh, tolerant.get());
      EXPECT_EQ(2u, waits());
    } else {
      EXPECT_TRUE(tolerantReturned);
      EXPECT_EQ(reader, tolerant.get());
      EXPECT_EQ(1u, waits());
    }
  }
}

// A search past its deadline does not wait out a reopen: it takes the reader
// already published. One without a deadline waits for the reopen.
TEST_F(IndexWriterTest, reopenWaitersStopAtTheirDeadline) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  auto& readers = iw.snapshots.readers;
  addDoc(iw);
  iw.commit();
  auto before = readers.getReader();
  {
    auto failing = failPublicationOpens();
    addDoc(iw);
    iw.commit();
  }
  test::SignalGate held("indexReaderOpened", 1, 1, &readers);
  auto opener = std::async(std::launch::async, [&] { return readers.getReader(); });
  ASSERT_TRUE(held.wait());
  EXPECT_EQ(before, readers.getReader(0, std::chrono::steady_clock::now() + std::chrono::milliseconds(50)));
  auto patient = std::async(std::launch::async, [&] { return readers.getReader(); });
  EXPECT_EQ(std::future_status::timeout, patient.wait_for(std::chrono::milliseconds(100)));
  held.open();
  auto fresh = opener.get();
  EXPECT_NE(before, fresh);
  EXPECT_EQ(fresh, patient.get());
}

// With no reader published yet, a search waits for the first open up to its
// deadline, then fails retryably.
TEST_F(IndexWriterTest, aSearchWithNoReaderFailsReaderOpeningAtItsDeadline) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  auto& readers = iw.snapshots.readers;
  addDoc(iw);
  iw.commit();
  readers.indexReader.store(nullptr);
  test::SignalGate held("indexReaderOpened", 1, 1, &readers);
  auto opener = std::async(std::launch::async, [&] { return readers.getReader(); });
  ASSERT_TRUE(held.wait());
  try {
    readers.getReader(0, std::chrono::steady_clock::now() + std::chrono::milliseconds(50));
    ADD_FAILURE() << "expected reader_opening";
  } catch (const ApiError& e) {
    EXPECT_EQ("reader_opening", e.code);
    EXPECT_EQ(ErrorKind::UNAVAILABLE, e.kind);
  }
  held.open();
  EXPECT_NE(nullptr, opener.get());
}

// The reopen tests below share a writer whose last publication opened no
// reader, so the next getReader must reopen.
class ReaderReopenTest : public IndexWriterTest {
public:
  RAMDir dir;
  CommitSnapshotRegistry registry{test::reserveIncarnation(dir)};
  IndexWriter iw{registry};
  ReaderManager& readers = iw.snapshots.readers;
  std::shared_ptr<Metrics> metrics = std::make_shared<Metrics>();
  std::shared_ptr<IndexReader> before;

  void SetUp() override {
    IndexWriterTest::SetUp();
    readers.metrics = metrics;
    addDoc(iw);
    iw.commit();
    before = readers.getReader();
    skipNextPublicationOpen();
  }
  void skipNextPublicationOpen(bool schemaChange = false) {
    auto failing = failPublicationOpens();
    if (schemaChange) iw.setSchema(Schema::createDefaultSchema());
    else {
      addDoc(iw);
      iw.commit();
    }
  }
  uint64_t waits() {
    return metrics->counts().activities[metricActivity(MetricStage::READER_WAIT)].started;
  }
  void waitForWaits(uint64_t n) {
    for (int i = 0; i < 10000 && waits() < n; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
};

// The waiters of a failed open share its failure rather than each retrying
// the open in turn; the next search opens again.
TEST_F(ReaderReopenTest, waitersShareAFailedOpen) {
  std::vector<std::future<std::shared_ptr<IndexReader>>> waiters;
  int opens = 0;
  Signal::listen("indexReaderOpening", [&](void* source, void*, void*) -> void* {
    if (source != &readers || opens++) return nullptr;
    for (int i = 0; i < 3; i++) waiters.push_back(std::async(std::launch::async, [&] { return readers.getReader(); }));
    waitForWaits(3);
    throw std::runtime_error("injected open failure");
  });
  auto cleanup = scope_guard([] { Signal::unlisten("indexReaderOpening"); });
  EXPECT_THROW(readers.getReader(), std::runtime_error);
  ASSERT_EQ(3u, waiters.size());
  for (auto& waiter : waiters) EXPECT_THROW(waiter.get(), std::runtime_error);
  EXPECT_EQ(1, opens);
  auto fresh = readers.getReader();
  EXPECT_NE(before, fresh);
  EXPECT_EQ(2, opens);
}

// The waiters of a failed open fail even when another search starts the next
// open before they run again.
TEST_F(ReaderReopenTest, waitersOfAFailedOpenDoNotWaitForTheNext) {
  test::SignalGate open("indexReaderOpening", 1, 2, &readers, true);  // both fail
  auto opener = std::async(std::launch::async, [&] {
    EXPECT_THROW(readers.getReader(), std::runtime_error);
    EXPECT_THROW(readers.getReader(), std::runtime_error);
  });
  auto release = scope_guard([&] { open.open(); });
  ASSERT_TRUE(open.wait());
  std::vector<std::future<void>> waiters;
  for (int i = 0; i < 16; i++) {
    waiters.push_back(std::async(std::launch::async, [&] { EXPECT_THROW(readers.getReader(), std::runtime_error); }));
  }
  waitForWaits(16);
  open.open(1);
  ASSERT_TRUE(open.wait(2));  // the next open is held
  for (auto& waiter : waiters) EXPECT_EQ(std::future_status::ready, waiter.wait_for(std::chrono::seconds(5)));
}

// A cancelled waiter stops waiting for the reopen and takes the published
// reader, as at its deadline.
TEST_F(ReaderReopenTest, aCancelledWaiterStopsWaiting) {
  test::SignalGate held("indexReaderOpened", 1, 1, &readers);
  auto opener = std::async(std::launch::async, [&] { return readers.getReader(); });
  ASSERT_TRUE(held.wait());
  std::stop_source stop;
  auto waiter = std::async(std::launch::async, [&] {
    return readers.getReader(0, ReaderManager::Clock::time_point::max(), stop.get_token());
  });
  waitForWaits(1);
  EXPECT_EQ(std::future_status::timeout, waiter.wait_for(std::chrono::milliseconds(50)));
  stop.request_stop();
  ASSERT_EQ(std::future_status::ready, waiter.wait_for(std::chrono::seconds(10)));
  EXPECT_EQ(before, waiter.get());
  held.open();
  EXPECT_NE(before, opener.get());
}

// A search's deadline reaches the reader wait: it does not wait out a reopen.
TEST_F(IndexWriterTest, aSearchWaitsForAReopenOnlyUntilItsDeadline) {
  test::CollectionHelper helper;
  ASSERT_TRUE(helper.index(test::flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto& readers = helper.collection().getShard()->getReaderManager();
  readers.getReader();
  {
    auto failing = failPublicationOpens();
    ASSERT_TRUE(helper.index(test::flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  }
  test::SignalGate held("indexReaderOpened", 1, 1, &readers);
  auto opener = std::async(std::launch::async, [&] { return readers.getReader(); });
  ASSERT_TRUE(held.wait());
  auto search = std::async(std::launch::async, [&] {
    auto req = test::localReq(helper.getSearchEngine());
    req->topDocs("hits").allQuery();
    req->control.bindCancellation({}, RequestControl::Clock::now() + std::chrono::milliseconds(50));
    req->execute();
  });
  EXPECT_EQ(std::future_status::ready, search.wait_for(std::chrono::seconds(10)));
  held.open();
  search.wait();
  EXPECT_EQ(2, opener.get()->maxDoc());
}

// A publication that lands during a reopen serves the waiters at once.
TEST_F(ReaderReopenTest, aPublicationDuringAnOpenWakesWaiters) {
  test::SignalGate held("indexReaderOpened", 1, 1, &readers);
  auto opener = std::async(std::launch::async, [&] { return readers.getReader(); });
  ASSERT_TRUE(held.wait());
  auto waiter = std::async(std::launch::async, [&] { return readers.getReader(); });
  waitForWaits(1);
  addDoc(iw);
  iw.commit();  // opens and publishes its reader
  auto published = readers.indexReader.load();
  EXPECT_EQ(std::future_status::ready, waiter.wait_for(std::chrono::seconds(10)));
  held.open();
  EXPECT_EQ(published, waiter.get());
  EXPECT_EQ(published, opener.get());  // the publication wins over the reopen
}

// A deadline already past takes the published reader without opening.
TEST_F(ReaderReopenTest, aPastDeadlineWithAReaderOpensNothing) {
  int opens = 0;
  Signal::listen("indexReaderOpening", [&](void*, void*, void*) -> void* { opens++; return nullptr; });
  auto cleanup = scope_guard([] { Signal::unlisten("indexReaderOpening"); });
  EXPECT_EQ(before, readers.getReader(0, std::chrono::steady_clock::now() - std::chrono::seconds(1)));
  EXPECT_EQ(0, opens);
  EXPECT_EQ(1u, waits());  // counted
}

// Closing the manager ends the waits, a deadline-free one included.
TEST_F(ReaderReopenTest, closeEndsWaiters) {
  test::SignalGate held("indexReaderOpened", 1, 1, &readers);
  auto opener = std::async(std::launch::async, [&] { return readers.getReader(); });
  ASSERT_TRUE(held.wait());
  auto waiter = std::async(std::launch::async, [&] { return readers.getReader(); });
  waitForWaits(1);
  readers.close();
  EXPECT_EQ(std::future_status::ready, waiter.wait_for(std::chrono::seconds(10)));
  EXPECT_THROW(waiter.get(), ApiError);
  held.open();
  opener.wait();
}

// A waiter whose reader predates a schema change must not search it.
TEST_F(ReaderReopenTest, aSchemaChangeWaiterFailsAtItsDeadline) {
  skipNextPublicationOpen(true);
  test::SignalGate held("indexReaderOpened", 1, 1, &readers);
  auto opener = std::async(std::launch::async, [&] { return readers.getReader(); });
  ASSERT_TRUE(held.wait());
  try {
    readers.getReader(10'000'000, std::chrono::steady_clock::now() + std::chrono::milliseconds(50));
    ADD_FAILURE() << "expected reader_opening";
  } catch (const ApiError& e) {
    EXPECT_EQ("reader_opening", e.code);
  }
  held.open();
  EXPECT_EQ(iw.getSchema(), opener.get()->schema());
}

// A search naming min_commit waits for the new view even when its freshness
// tolerates the reader already published.
TEST_F(IndexWriterTest, aMinCommitSearchWaitsForTheReopen) {
  test::CollectionHelper helper;
  ASSERT_TRUE(helper.index(test::flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto& readers = helper.collection().getShard()->getReaderManager();
  readers.getReader();
  {
    auto failing = failPublicationOpens();
    ASSERT_TRUE(helper.index(test::flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  }
  auto token = readers.snapshot()->id.token();
  test::SignalGate held("indexReaderOpened", 1, 1, &readers);
  auto opener = std::async(std::launch::async, [&] { return readers.getReader(); });
  ASSERT_TRUE(held.wait());
  auto floor = std::async(std::launch::async, [&] {
    auto req = test::localReq(helper.getSearchEngine());
    req->topDocs("hits").allQuery();
    req->rawRequest().min_commit = token;
    req->rawRequest().freshness_ms = 10'000;
    req->execute();
    return req->ok() ? req->reader->maxDoc() : -1;
  });
  EXPECT_EQ(std::future_status::timeout, floor.wait_for(std::chrono::milliseconds(300)));
  held.open();
  EXPECT_EQ(2, floor.get());
  opener.wait();
}

// A publication's reader open holds no lock: a search keeps the previous
// reader until the snapshot is advertised, and a search that must reopen (the
// previous publication's open failed) does so without waiting for it.
TEST_F(IndexWriterTest, commitOpeningReaderDoesNotBlockSearches) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  auto metrics = std::make_shared<Metrics>();
  iw.snapshots.readers.metrics = metrics;
  addDoc(iw);
  iw.commit();
  auto reader = iw.snapshots.readers.getReader();
  for (bool previousFailed : {false, true}) {
    SCOPED_TRACE(previousFailed ? "previous failed" : "current");
    if (previousFailed) {
      auto failing = failPublicationOpens();
      addDoc(iw);
      iw.commit();
    }
    auto expected = iw.snapshots.snapshot()->id.index_gen;
    addDoc(iw);
    std::future<std::shared_ptr<IndexReader>> search;
    bool returned = false;
    Signal::listen("indexReaderPreparing", [&](void*, void*, void*) -> void* {
      if (search.valid()) return nullptr;
      search = std::async(std::launch::async, [&] { return iw.snapshots.readers.getReader(0); });
      returned = search.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
      return nullptr;
    });
    auto cleanup = scope_guard([] { Signal::unlisten("indexReaderPreparing"); });
    iw.commit();
    ASSERT_TRUE(search.valid());
    EXPECT_TRUE(returned);
    auto seen = search.get();
    EXPECT_EQ(expected, seen->commitId());
    if (!previousFailed) {
      EXPECT_EQ(reader, seen);
    }
    auto fresh = iw.snapshots.readers.getReader(0);
    EXPECT_EQ(iw.snapshots.snapshot()->id.index_gen, fresh->commitId());
    EXPECT_EQ(fresh, iw.snapshots.readers.indexReader.load());
  }
  EXPECT_EQ(0u, metrics->counts().activities[metricActivity(MetricStage::READER_WAIT)].started);
}

// A collection no search used within idleAfterUs publishes commits without
// opening their readers, and lets go of the reader it has; its next search
// reopens, and marks it searched.
TEST_F(IndexWriterTest, idleCollectionSkipsPublicationOpen) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  auto& readers = iw.snapshots.readers;
  addDoc(iw);
  iw.commit();
  std::weak_ptr<IndexReader> old = readers.getReader();
  int searchOpens = 0;
  Signal::listen("indexReaderOpening", [&](void*, void*, void*) -> void* { searchOpens++; return nullptr; });
  auto unlisten = scope_guard([] { Signal::unlisten("indexReaderOpening"); });

  readers.idleAfterUs = 0;
  addDoc(iw);
  iw.commit();
  EXPECT_TRUE(old.expired());
  auto fresh = readers.getReader(10'000'000);
  EXPECT_EQ(2, fresh->maxDoc());
  EXPECT_EQ(fresh, readers.getReader(0));
  EXPECT_EQ(1, searchOpens);

  readers.idleAfterUs = 60'000'000;
  EXPECT_TRUE(readers.searchedRecently());
  addDoc(iw);
  iw.commit();
  EXPECT_EQ(iw.snapshots.snapshot()->id.index_gen, readers.indexReader.load()->commitId());
  EXPECT_EQ(3, readers.getReader(0)->maxDoc());
  EXPECT_EQ(1, searchOpens);
}

// A publication whose open fails keeps the reader, even when the collection
// turns idle while the open runs: searches that accept it still can.
TEST_F(IndexWriterTest, failedPublicationOpenKeepsTheReader) {
  LuxirNode node;
  test::CollectionHelper h(node);
  auto& readers = h.collection().getReaderManager();
  auto old = readers.getReader();
  readers.idleAfterUs = 500'000;
  test::SignalGate prepare("indexReaderPreparing", 1, 1, &readers, true);
  auto commit = std::async(std::launch::async, [&] { h.commit(); });
  ASSERT_TRUE(prepare.wait());
  while (readers.searchedRecently()) std::this_thread::sleep_for(5ms);
  prepare.open();
  commit.get();
  EXPECT_EQ(old, readers.indexReader.load());
}

// A search-side open that an idle publication overtook serves its search, but
// the manager keeps no reader of the older snapshot, even when none was
// installed.
TEST_F(IndexWriterTest, idlePublicationOvertakesAnOlderOpen) {
  LuxirNode node;
  test::CollectionHelper h(node);
  auto& readers = h.collection().getReaderManager();
  readers.idleAfterUs = 0;
  ASSERT_TRUE(h.index(test::flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  ASSERT_EQ(nullptr, readers.indexReader.load());
  readers.idleAfterUs = 250'000;
  test::SignalGate opened("indexReaderOpened", 1, 1, &readers);
  auto search = std::async(std::launch::async, [&] { return readers.getReader(); });
  ASSERT_TRUE(opened.wait());
  while (readers.searchedRecently()) std::this_thread::sleep_for(5ms);
  ASSERT_TRUE(h.deleteById("a", UpdateMessage::COMMIT).success);
  opened.open();
  EXPECT_EQ(1, search.get()->liveDocs());
  EXPECT_EQ(nullptr, readers.indexReader.load());
  EXPECT_EQ(0, readers.getReader()->liveDocs());
}

// A search that installs the reader of an idle publication's snapshot while
// that publication finishes keeps it for the searches after it.
TEST_F(IndexWriterTest, searchDuringIdlePublicationKeepsItsReader) {
  RAMDir dir;
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter writer(snapshots);
  auto& readers = snapshots.readers;
  readers.idleAfterUs = 100'000;
  while (readers.searchedRecently()) std::this_thread::sleep_for(5ms);
  test::SignalGate notified("testPublicationNotified", 1, 1, &snapshots);
  snapshots.onChange = [&]() noexcept { Signal::emit("testPublicationNotified", &snapshots); };
  auto commit = std::async(std::launch::async, [&] { writer.commit(); });
  ASSERT_TRUE(notified.wait());
  auto fresh = readers.getReader();
  EXPECT_EQ(snapshots.snapshot()->id.index_gen, fresh->commitId());
  notified.open();
  commit.get();
  EXPECT_EQ(fresh, readers.indexReader.load());
}

// An open that an idle publication overtook, and that goes on to open the
// advertised snapshot (here its new schema), installs that reader.
TEST_F(IndexWriterTest, overtakenOpenInstallsTheAdvertisedSnapshot) {
  LuxirNode node;
  test::CollectionHelper h(node);
  auto writer = h.getIndexWriter();
  auto& readers = writer->snapshots.readers;
  readers.idleAfterUs = 0;
  h.commit();
  test::SignalGate opened("indexReaderOpened", 1, 1, &readers);
  test::SignalGate opens("indexReaderOpening", 0, 0, &readers);
  auto search = std::async(std::launch::async, [&] { return readers.getReader(); });
  auto release = scope_guard([&] { opened.open(); });
  ASSERT_TRUE(opened.wait());
  writer->setSchema(Schema::createDefaultSchema());
  opened.open();
  auto result = search.get();
  EXPECT_EQ(writer->getSchema(), result->schema());
  EXPECT_EQ(result, readers.getReader());
  EXPECT_EQ(2u, opens.calls().size());
}

// A reader a publication prepared during an open does not displace the newer
// schema the open went on to read, even once a later commit is advertised.
TEST_F(IndexWriterTest, openKeepsASchemaNewerThanAPreparedReader) {
  LuxirNode node;
  test::CollectionHelper h(node);
  auto writer = h.getIndexWriter();
  auto& readers = writer->snapshots.readers;
  readers.idleAfterUs = 0;
  h.commit();
  readers.idleAfterUs = 60'000'000;
  test::SignalGate first("indexReaderOpened", 1, 1, &readers);
  test::SignalGate second("indexReaderOpening", 2, 2, &readers);
  auto search = std::async(std::launch::async, [&] { return readers.getReader(); });
  auto release = scope_guard([&] { first.open(); second.open(); });
  ASSERT_TRUE(first.wait());
  h.commit();
  ASSERT_TRUE(readers.indexReader.load());
  test::SignalGate fail("indexReaderPreparing", 1, 2, &readers, true);  // both prepares below fail
  fail.open();
  writer->setSchema(Schema::createDefaultSchema());
  auto schema = writer->getSchema();
  first.open();
  ASSERT_TRUE(second.wait(2));  // the open has taken the new schema's snapshot
  h.commit();
  second.open();
  auto result = search.get();
  EXPECT_EQ(schema, result->schema());
  EXPECT_EQ(result, readers.indexReader.load());
}

// An immediate commit responds after its reader is published: a search after
// it sees the update, and no search opens a reader.
TEST_F(IndexWriterTest, immediateCommitIsVisibleWithoutSearchReopen) {
  test::CollectionHelper helper;
  int searchOpens = 0;
  Signal::listen("indexReaderOpening", [&](void*, void*, void*) -> void* { searchOpens++; return nullptr; });
  auto unlisten = scope_guard([] { Signal::unlisten("indexReaderOpening"); });
  for (int i = 0; i < 3; i++) {
    auto id = "doc" + std::to_string(i);
    ASSERT_TRUE(helper.index(test::flatdoc("id", id), UpdateMessage::COMMIT).success);
    auto req = test::localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").matchQuery("id", id).fields({"id"});
    req->execute();
    ASSERT_OK(req);
    EXPECT_EQ(1, req->getDocs().size());
  }
  EXPECT_EQ(0, searchOpens);
}

TEST_F(IndexWriterTest, filterCachePublishesOnlyInstalledReaders) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  auto cache = iw.snapshots.readers.filterCache;

  addDoc(iw);
  iw.commit();
  auto reader = iw.snapshots.readers.getReader();
  EXPECT_EQ(cache.get(), reader->filterCache());
  uint64_t publications = cache->readerPublicationsForTest();
  EXPECT_EQ(reader, iw.snapshots.readers.getReader());
  EXPECT_EQ(publications, cache->readerPublicationsForTest());

  // A prepared reader that is never published does not reach the cache.
  auto unpublished = iw.snapshots.readers.prepare(*iw.snapshots.snapshot());
  EXPECT_EQ(publications, cache->readerPublicationsForTest());

  addDoc(iw);
  iw.commit();
  EXPECT_EQ(publications + 1, cache->readerPublicationsForTest());
  auto newer = iw.snapshots.readers.getReader();
  EXPECT_NE(reader, newer);
  EXPECT_EQ(cache.get(), newer->filterCache());
  EXPECT_EQ(newer, iw.snapshots.readers.getReader());
  EXPECT_EQ(publications + 1, cache->readerPublicationsForTest());

  IndexReader standalone(dir);
  EXPECT_EQ(nullptr, standalone.filterCache());
}

TEST_F(IndexWriterTest, queryContextOwnsAndDeduplicatesFilterUses) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  auto reader = iw.snapshots.readers.getReader();
  MemPool pool;
  Query::Context context(pool, *reader, {}, nullptr,
                         {.schemaGen = 9, .coreGen = 0, .timeZone = {}});
  TermQuery query("text_w", "test");

  auto* first = context.getFilterUse(query);
  ASSERT_NE(nullptr, first);
  EXPECT_EQ(first, context.getFilterUse(query));
  EXPECT_EQ(1u, context.filterUses->size());

  MemPool otherPool;
  Query::Context other(otherPool, *reader, {}, nullptr,
                       context.filterKeyContext,
                       context.filterUses);
  EXPECT_EQ(first, other.getFilterUse(query));
  EXPECT_EQ(1u, other.filterUses->size());
}

TEST_F(IndexWriterTest, booleanAcquiresUsesAfterFilterNormalization) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  auto reader = iw.snapshots.readers.getReader();
  MemPool pool;
  Query::Context context(pool, *reader);
  TermQuery first("text_w", "test");
  TermQuery duplicate("text_w", "test");
  std::array<Query*, 2> filters{&first, &duplicate};
  BooleanQuery query({}, {}, {}, filters);

  ASSERT_NE(nullptr, query.createWeight(context, 0));
  EXPECT_EQ(1u, context.filterUses->size());
}


// Test automatic merging kick-off
TEST_F(IndexWriterTest, autoMerge) {
  // This scope guard no longer needed since LuxirTest clears all listeners.
  // auto cleaner = luxir::scope_guard([](){ luxir::Signal::unlisten("mergeStart");});

  auto iterations = 1;  // increase for more thorough testing
  for (auto iter=0; iter<iterations; iter++) {
    RAMDir dir;
    CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
    IndexWriter iw(iwSnapshots);
    int MERGE_FACTOR = 3;
    iw.setMergeFactor(MERGE_FACTOR);

    // add  segments
    for (int i = 0; i < MERGE_FACTOR - 1; i++) {
      addDoc(iw);
      iw.commit();
    }

    // make sure we're making the segments we think we are:
    auto reader = iw.snapshots.readers.getReader();
    ASSERT_EQ(MERGE_FACTOR - 1, reader->segments().size());
    ASSERT_EQ(MERGE_FACTOR - 1, reader->maxDoc());

    addDoc(iw);

    // MERGE_FACTOR segments of the same size will set off an auto-merge.
    // For this reason, we need a callback to try grabbing the new IndexReader before the merge completes.
    // We need to block the merge operation until we've grabbed a new reader.
    std::latch mergeStart(1);
    auto callback = [&mergeStart](void* a, void* b, void* c) -> void* {
      unused(a,b,c);
      mergeStart.wait();
      return nullptr;
    };

    luxir::Signal::listen("mergeStart", std::move(callback));

    // this should cause a segment flush and a merge to kick off, but we've blocked the merge from completing until
    // later.

    // NOTE: code below deadlocked since the wait() in the commit call work-steals the mergeSegments task (which will
    // only be un-blocked after the commit call completes).
    // Seems like we can't have both the commit work and the merge work be on the same thread.

    /* deadlock version
    iw.commit();
    // pre-merge view
    reader = iw.snapshots.readers.getReader();
    ASSERT_EQ(reader->maxDoc(), MERGE_FACTOR);
    ASSERT_EQ(reader->segments().size(), MERGE_FACTOR);
    mergeStart.count_down(); // let the merge continue
    */

    // What about using an async callback?
    // What if I force it to be called from a separate thread?

    // finish commit callback
    auto finishCommit = [&]() {
      auto reader = iw.snapshots.readers.getReader();  // refresh the reader to see the new doc, but before the merge completes.
      mergeStart.count_down();  // let merge continue
      EXPECT_EQ(reader->maxDoc(), MERGE_FACTOR);
      EXPECT_EQ(reader->segments().size(), MERGE_FACTOR);
    };

    // this commit will cause the segment to flush and the merge to kick off
    iw.commit(std::move(finishCommit), UpdateMessage::CommitType::COMMIT);
    /* not needed to avoid deadlock... using a callback and not a blocker that could work-steal was enough.
    arena.execute([&](){
      iw.commit(UpdateMessage::CommitType::COMMIT, std::move(finishCommit));
    });
    */

    // Now wait until the merge completes.
    // If the commit is run in the same thread, this call can work-steal the mergeSegments task and deadlock.
    iw.updateGraph->wait_for_all();

    // depending on if the merger does a commit on its own, we may not see the merged segment
    // yet.  Currently, if the merger detects no indexing activity, it will request a new commit.

    reader = iw.snapshots.readers.getReader();
    ASSERT_EQ(reader->maxDoc(), MERGE_FACTOR);
    ASSERT_EQ(reader->segments().size(), 1);
  }
}

TEST_F(IndexWriterTest, mergeFailureContainmentRestoresSourcesAndGate) {
  using namespace luxir::test;

  CollectionHelper helper("main");
  auto iw = helper.getIndexWriter();

  std::vector<std::string> expectedIds;
  for (int seg = 0; seg < 2; seg++) {
    for (int i = 0; i < 4; i++) {
      std::string id = "s" + std::to_string(seg) + "_" + std::to_string(i);
      expectedIds.push_back(id);
      helper.index(flatdoc("id", id, "text_w", "merge containment"));
    }
    helper.commit();
  }
  std::sort(expectedIds.begin(), expectedIds.end());

  auto beforeReader = iw->snapshots.readers.getReader();
  ASSERT_EQ(beforeReader->segments().size(), 2u);
  ASSERT_EQ(allIds(helper), expectedIds);

  std::latch mergeStarted(1);
  std::latch releaseMerge(1);
  luxir::Signal::listen("mergeStart", [&](void* a, void* b, void* c) -> void* {
    unused(a, b, c);
    mergeStarted.count_down();
    releaseMerge.wait();
    return nullptr;
  });

  luxir::Signal::listen("segmentMergeBody", [](void*, void*, void*) -> void* {
    throw std::runtime_error("injected segment merge failure");
  });
  std::atomic_bool waitCommitDone = false;
  std::atomic_bool waitCommitSuccess = false;
  {
    // The injected merge failure is contained and logged at error level; drop
    // that one expected line so real failures stand out.  Installed before the
    // threads start and torn down after they join, so the sink swap cannot race
    // a concurrent log.
    ExpectLog quiet("injected segment merge failure");
    std::thread mergeThread([&]() {
      iw->mergeSegments();
    });
    mergeStarted.wait();

    std::thread waitCommitThread([&]() {
      waitCommitSuccess.store(waitForMergesCommit(*iw), std::memory_order_relaxed);
      waitCommitDone.store(true, std::memory_order_relaxed);
    });

    releaseMerge.count_down();
    mergeThread.join();
    waitCommitThread.join();
  }
  luxir::Signal::unlisten("mergeStart");
  luxir::Signal::unlisten("segmentMergeBody");

  EXPECT_FALSE(iw->testMergeRunning());
  EXPECT_EQ(0, LuxirTest::luxirNode->getIndexRamBudget().pendingMergeDemandBytes())
      << "cancelled merge driver leaked published demand";
  EXPECT_TRUE(waitCommitDone.load(std::memory_order_relaxed));
  // Benign ordering: the waitForMerges commit may register before or after the
  // failure tail's decrement walk.  Both orderings succeed - a late joiner sees
  // no outstanding merges and does not wait - so this is not a flaky race, the
  // success holds either way.  Do not "fix" it with added synchronization.
  EXPECT_TRUE(waitCommitSuccess.load(std::memory_order_relaxed));
  auto failure = iw->testLastMergeFailure();
  ASSERT_TRUE(failure.has_value());
  EXPECT_EQ(failure->phase, "segment_merge");
  EXPECT_FALSE(failure->outputPublished);
  EXPECT_EQ(failure->sourceSegIds.size(), 2u);
  EXPECT_TRUE(segmentPrefixAbsent(iw->dir, failure->outputSegId, 1));

  EXPECT_TRUE(waitForMergesCommit(*iw));
  auto afterFailureReader = iw->snapshots.readers.getReader();
  EXPECT_EQ(afterFailureReader->segments().size(), 2u);
  EXPECT_EQ(allIds(helper), expectedIds);

  iw->mergeSegments();
  auto afterSuccessReader = iw->snapshots.readers.getReader();
  EXPECT_EQ(afterSuccessReader->segments().size(), 1u);
  EXPECT_EQ(allIds(helper), expectedIds);
}


// Multithreaded test of IndexWriter updates, commits, merges, and IndexReader reopen during those.
TEST_F(IndexWriterTest, multiThreaded) {
  using namespace luxir::test;
  int requestThreads = 4;
  int docsToAdd = 100;
  int percentReads = 20;
  int percentCommits = 50;  // really stress segment flushing / merging
  int percentWaitForMerges = 30;  // of commits, fraction that wait for in-flight merges before publishing

  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  int MERGE_FACTOR = 3;
  iw.setMergeFactor(MERGE_FACTOR);

  std::atomic_long docsRequested(0);
  std::atomic_long docsAdded(0);
  std::atomic_long docsVisible(0);
  std::atomic_long commitsRequested(0);
  std::atomic_long commits(0);
  std::atomic_long forceMergesRequested(0);
  std::atomic_long forceMergesCompleted(0);
  std::atomic_long forceMergeErrors(0);
  uint64_t requestSeed = rng();

  class UpdateInfo {
  public:
    int32_t seqNum;
    short numAdds;
    byte commitType;
  };
  std::vector<UpdateInfo> updates;
  bool recordUpdates = false;
  if (recordUpdates) {
    updates.reserve(docsToAdd * 2);
  }
  std::mutex testMutex;


  // Holds the build arena + concrete (non-owning) request the test submits.  As a
  // base it is constructed before the ProtoUpdateMessage base (which reads
  // request.commit), so the request is fully built in time (base-from-member idiom).
  struct TestReq {
    std::pmr::monotonic_buffer_resource mr;
    luxir::api::UpdateRequest request;
    TestReq(std::string_view fieldName, int numAdds, bool doCommit, bool waitForMerges,
            uint32_t maxSegments) {
      if (numAdds > 0) {
        luxir::api::Map* docs = luxir::api::build::allocArray(request.docs, numAdds, mr);
        for (int i = 0; i < numAdds; i++) {
          CollectionHelper::convertDocToProto(
              flatdoc(std::string(fieldName), std::string("now is the time for all")), docs[i], mr);
        }
      }
      if (doCommit) {
        auto& params = request.commit.emplace();
        params.wait_for_merges = waitForMerges;
        params.max_segments = maxSegments;
      }
    }
  };

  class TestProtoUpdateMessage : private TestReq, public ProtoUpdateMessage {
  public:
    luxir::api::UpdateRequest& updateRequest;
    std::function<void(TestProtoUpdateMessage&)> callback = nullptr;

    TestProtoUpdateMessage(std::string_view fieldName, int numAdds, bool doCommit,
                           bool waitForMerges, uint32_t maxSegments,
                           std::function<void(TestProtoUpdateMessage&)> callback)
      : TestReq(fieldName, numAdds, doCommit, waitForMerges, maxSegments),
        ProtoUpdateMessage(&this->request),
        updateRequest(this->request),
        callback(std::move(callback)) {}

    void done(IndexWriter& iw) override {
      unused(iw);
      if (callback) {
        callback(*this);
      }
      delete this;
    }
  };

  auto cb = [&](TestProtoUpdateMessage& msg) {
            TEST_DEBUG("done called! adds in this request={}", msg.updateRequest.docs.size());
    if (msg.updateRequest.commit.has_value()) {
      commits++;
      if (msg.updateRequest.commit->max_segments > 0) {
        forceMergesCompleted++;
        if (msg.result.errored()) forceMergeErrors++;
      }
    }
    docsAdded += msg.updateRequest.docs.size();
    if (recordUpdates) {
      std::lock_guard<std::mutex> lock(testMutex);
      for (int i = 0; i < (int)msg.updateRequest.docs.size(); i++) {
        UpdateInfo ui;
        ui.seqNum = msg.updateVersion;
        ui.numAdds = msg.updateRequest.docs.size();
        ui.commitType = (byte)msg.commit;
        updates.push_back(ui);
      }
    }

#ifdef REMOVED
    // this isn't valid test code since done() messages *can* be called out of order.  Updates with a commit
    // have to go through further through the pipeline and can thus have their done() method called later.
    auto localLastUpdateSeen = lastUpdateSeen.load();
    if ((int64_t)msg.seqNum < localLastUpdateSeen) {
      LOG_ERROR("Out of order update done()! {} vs {}", msg.seqNum, localLastUpdateSeen);
      FAIL();
    }
    if ((int64_t)msg.seqNum != localLastUpdateSeen + 1) {
      LOG_ERROR("Update done() skipped a sequence number! this={} last={}", msg.seqNum, localLastUpdateSeen);
      FAIL();
    }
    while ((int64_t)msg.seqNum > localLastUpdateSeen) {
      lastUpdateSeen.compare_exchange_weak(localLastUpdateSeen, (int64_t)msg.seqNum);
      localLastUpdateSeen = lastUpdateSeen.load();
    }
#endif

  };



  try {
    // change to using standard threads
    std::vector<std::thread> threads;

    for (int iter = 0; iter < requestThreads; iter++) {
      // create a thread
      threads.emplace_back([&, iter]() {
                  try {
                    Rng r(requestSeed + (uint64_t)iter);
                    bool writesDone = false;
                    for (;;) {
                      if (writesDone || r.rint(100) < percentReads) {
                        // do this *before* opening the reader, so we can ensure that the reader should see at least
                        // that many updates.
                        auto globalDocsVisible = docsVisible.load();

                        auto reader = iw.snapshots.readers.getReader();
                        auto localDocsVisible = reader->maxDoc();
                        EXPECT_GE(localDocsVisible, globalDocsVisible);
                        while (localDocsVisible > globalDocsVisible) {
                          if (!docsVisible.compare_exchange_weak(globalDocsVisible, localDocsVisible)) {
                            globalDocsVisible = docsVisible.load();
                          }
                        }

                        // LOG_DEBUG("\tvisible docs: {} segs: {}", localDocsVisible, reader->segments().size());

                        /*
                        if (globalDocsVisible >= docsToAdd && globalDocsVisible >= docsAdded) {
                          // we've seen all the docs
                          break;
                        }
                        */
                        if (localDocsVisible >= docsToAdd) {
                          // we've seen all the docs
                          TEST_DEBUG("Reader has all docs visible: localDocsVisible={} docsVisible={}", localDocsVisible, docsVisible.load());
                          break;
                        }

                      }

                      // NOTE: since write submission is async and done in a loop, this can pile up a lot of writes in the queue
                      // really fast!  Perhaps we should yield when docsRequested - docsAdded is too large?
                      if (!writesDone) {
                        // Decide the request shape here; the message builds the concrete
                        // (arena-backed) request from these params and the base ctor reads
                        // commit/wait_for_merges off it.
                        bool doCommit = r.rint(100) < percentCommits;
                        int64_t numAdds = r.rint(doCommit ? 0 : 1,
                                                 3);  // lower bound on number of adds is 0 if we're going to commit

                        // make sure we don't go over the number of docs we want to add
                        // this makes it harder to figure out when we should do final commits.
                        if (numAdds > 0) {
                          for (;;) {
                            auto localDocsRequested = docsRequested.load();
                            numAdds = std::min<int64_t>(numAdds, docsToAdd - localDocsRequested);
                            if (numAdds == 0) {
                              doCommit = true;  // turn into a commit if it wasn't already.
                            }
                            assert(localDocsRequested + numAdds <= docsToAdd);  // sanity check
                            if (docsRequested.compare_exchange_weak(localDocsRequested, localDocsRequested + numAdds)) {
                              break;
                            }
                          }
                        }

                        bool waitForMerges = false;
                        if (doCommit && r.rint(100) < percentWaitForMerges) {
                          waitForMerges = true;
                        }
                        uint32_t maxSegments = doCommit ? randomForceMergeTarget(r) : 0;

                        if (doCommit) {
                          commitsRequested++;
                          if (maxSegments > 0) forceMergesRequested++;
                        }

                        if (doCommit && docsRequested.load() >= docsToAdd) {
                          // we're done with writes as long as we ended with a commit.
                          writesDone = true;
                        }

                        TEST_DEBUG("\tsubmitting update with {} adds, commit={}", numAdds, doCommit);
                        auto* msg = new TestProtoUpdateMessage(
                            field, (int)numAdds, doCommit, waitForMerges, maxSegments, cb);
                        auto success = iw.submitUpdate(msg);
                        if (!success) {
                          FAIL();
                        }
                      }

                      TEST_DEBUG("\t\tdocsRequested: {}, docsAdded: {}, docsVisible: {}, commitsRequested: {}, commits: {}",
                              docsRequested.load(), docsAdded.load(), docsVisible.load(), commitsRequested.load(),
                              commits.load());
                    }
                    TEST_DEBUG("Done with request thread");

                  } catch (std::exception& e) {
                    LOG_ERROR("################# Exception in request thread: {}", e.what());
                    FAIL();
                  }
                }

      );
    }

    // whait for all threads to finish
    for (auto& t : threads) {
      t.join();
    }

    // wait for all IW activity to finish.
    iw.updateGraph->wait_for_all();

    // If request threads are failing to stop, but this block of code above tasks.wait() and uncomment the sleep
    // std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    while (docsRequested.load() < docsToAdd || docsVisible.load() < docsToAdd) {
      auto reader = iw.snapshots.readers.getReader();
      LOG_INFO("### Main Thread docsRequested: {}, docsAdded: {}, docsVisible: {}, commitsRequested: {}, commits: {}",
              docsRequested.load(), docsAdded.load(), reader->maxDoc(), commitsRequested.load(), commits.load());


      if (docsRequested.load() >= docsToAdd && reader->maxDoc() < docsToAdd) {
        if (iw.snapshots.snapshot()->commitTime != reader->commitTime()) {
          LOG_ERROR("Reader not seeing last advertised commit time! {} vs {}", iw.snapshots.snapshot()->commitTime, reader->commitTime());
        }

        auto stats = iw.stats(true);
        LOG_INFO("IndexWriter: segments={} committed={} updates={} commitTime={} activeMerges={}",
                 stats.segments, stats.committedSegments, stats.updateVersion,
                 stats.commitTime, stats.activeMerges);
        for (const auto& seg : stats.segmentStats) {
          LOG_INFO("\t\tsegId={} nDocs={} mergeLevel={} commitTime={}", seg.segId,
                   seg.maxDoc, seg.mergeLevel, seg.firstCommitTime);
        }

        // let's look at the last number of updates:
        if (!recordUpdates) {
          LOG_INFO("Test: consider re-running with recordUpdates=true in this test to see the last updates");
        }
        int start = std::max(0, (int)updates.size() - 100);
        for (int i = start; i < (int)updates.size(); i++) {
          auto& ui = updates[i];
          LOG_INFO("{}: seqNum={} numAdds={} commitType={}", i, ui.seqNum, ui.numAdds, (int)ui.commitType);
        }

        iw.commit();
        reader = iw.snapshots.readers.getReader();
        if (reader->maxDoc() == docsToAdd) {
          LOG_ERROR("FINAL COMMIT MADE DOCS VISIBLE! Test Bug or IW bug?");
          FAIL();
        } else {
          break;
        }
      }

      break; // don't loop anymore - nothing should be
    }


  } catch (std::exception& e) {
    LOG_ERROR("################# Exception in main thread: {}", e.what());
    FAIL();
  }

  EXPECT_EQ(docsRequested.load(), docsToAdd);
  EXPECT_EQ(docsRequested.load(), docsAdded.load());
  EXPECT_EQ(docsRequested.load(), docsVisible.load());
  EXPECT_EQ(commitsRequested.load(), commits.load());
  EXPECT_EQ(forceMergesRequested.load(), forceMergesCompleted.load());
  EXPECT_EQ(0, forceMergeErrors.load());
  EXPECT_FALSE(iw.testMergeRunning());
}


TEST_F(IndexWriterTest, deleteThenReindexInSameInverter) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  ASSERT_TRUE(helper.index(flatdoc("id", "older"), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.deleteById("x").success);
  ASSERT_TRUE(helper.index(flatdoc("id", "x"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(2, helper.getIndexWriter()->snapshots.readers.getReader()->liveDocs());
}

TEST_F(IndexWriterTest, localDeleteThenReindexRemovesOlderContent) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  ASSERT_TRUE(helper.index(flatdoc("id", "x", "text_w", "old"), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.deleteById("x").success);
  ASSERT_TRUE(helper.index(flatdoc("id", "x", "text_w", "new"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(1, helper.getIndexWriter()->snapshots.readers.getReader()->liveDocs());
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("text_w", "old").fields({"id"});
  req->execute();
  ASSERT_OK(req);
  EXPECT_TRUE(req->getDocs().empty());
}

TEST_F(IndexWriterTest, localDeletePreservesNewerArrivalBeforeOlderOverwrite) {
  using namespace luxir::test;
  class SignaledUpdate : public ProtoUpdateMessage {
  public:
    using ProtoUpdateMessage::ProtoUpdateMessage;
    void handle(IndexWriter& iw) override {
      Signal::emit("localIdHandlerEnter", this);
      ProtoUpdateMessage::handle(iw);
      Signal::emit("localIdHandlerComplete", this);
    }
    void done(IndexWriter&) override {}
  };
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  CollectionHelper::UpdateBuilder oldRequest, deleteRequest, newRequest;
  oldRequest.add(flatdoc("id", "x", "text_w", "old"));
  deleteRequest.remove("x");
  newRequest.add(flatdoc("id", "x", "text_w", "new"));
  SignaledUpdate older(&oldRequest.finish()), deletion(&deleteRequest.finish()), newer(&newRequest.finish());
  std::latch releaseOlder(1);
  std::promise<void> olderEntered, deleteComplete, newerComplete;
  auto cleanup = scope_guard([&] {
    if (!releaseOlder.try_wait()) releaseOlder.count_down();
    iw->updateGraph->wait_for_all();
    Signal::unlisten("localIdHandlerEnter");
    Signal::unlisten("localIdHandlerComplete");
  });
  Signal::listen("localIdHandlerEnter", [&](void* msg, void*, void*) -> void* {
    if (msg == &older) { olderEntered.set_value(); releaseOlder.wait(); }
    return nullptr;
  });
  Signal::listen("localIdHandlerComplete", [&](void* msg, void*, void*) -> void* {
    if (msg == &deletion) deleteComplete.set_value();
    if (msg == &newer) newerComplete.set_value();
    return nullptr;
  });
  ASSERT_TRUE(iw->submitUpdate(&older));
  ASSERT_EQ(std::future_status::ready, olderEntered.get_future().wait_for(5s));
  ASSERT_TRUE(iw->submitUpdate(&deletion));
  ASSERT_EQ(std::future_status::ready, deleteComplete.get_future().wait_for(5s));
  ASSERT_TRUE(iw->submitUpdate(&newer));
  ASSERT_EQ(std::future_status::ready, newerComplete.get_future().wait_for(5s));
  releaseOlder.count_down();
  iw->updateGraph->wait_for_all();
  ASSERT_FALSE(older.result.errored());
  ASSERT_FALSE(deletion.result.errored());
  ASSERT_FALSE(newer.result.errored());
  helper.commit();
  EXPECT_EQ(1, iw->snapshots.readers.getReader()->liveDocs());
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("text_w", "new").fields({"id"});
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(1, req->getDocs().size());
}

TEST_F(IndexWriterTest, packetSkipsItsOwnSegment) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  std::atomic<int> applied = 0;
  Signal::listen("deleteAppliedToSegment", [&](void*, void*, void*) -> void* { applied++; return nullptr; });
  auto unlisten = scope_guard([] { Signal::unlisten("deleteAppliedToSegment"); });
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  EXPECT_EQ(1, applied.load());
  EXPECT_EQ(2, iw->snapshots.readers.getReader()->liveDocs());
}

TEST_F(IndexWriterTest, chunkedDeleteApplicationDeletesExactlyTheIds) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  std::vector<Doc> docs;
  for (int i = 0; i < 40; i++) docs.push_back(flatdoc("id", fmt::format("{:02}", i)));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  iw->deleteApplyChunkEntries = 3;
  std::vector<std::string> odd;
  std::multiset<std::string> even;
  for (int i = 0; i < 40; i++) {
    if (i % 2) odd.push_back(fmt::format("{:02}", i));
    else even.insert(fmt::format("{:02}", i));
  }
  odd.push_back("absent");
  ASSERT_TRUE(helper.deleteByIds(odd, UpdateMessage::COMMIT).success);
  EXPECT_EQ(20, iw->snapshots.readers.getReader()->liveDocs());
  EXPECT_EQ(even, publishedIds(helper));
}

TEST_F(IndexWriterTest, unrelatedDeleteDoesNotDeleteLaterReindex) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  holdDeletePasses(node);
  iw->perInverterRamBytes = 1;
  ASSERT_TRUE(helper.deleteById("x").success);
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(1, iw->pendingDeletes.size());
  iw->perInverterRamBytes = SIZE_MAX;
  ASSERT_TRUE(helper.index(flatdoc("id", "x"), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.deleteById("y", UpdateMessage::COMMIT).success);
  EXPECT_EQ(1, iw->snapshots.readers.getReader()->liveDocs());
}

// The open reads no version runs; their first use validates them.
TEST_F(IndexWriterTest, requestBirthsValidateOnFirstUse) {
  RAMDir dir;
  PostingsWriter writer(dir, 1, 1, 3);
  PostingsWriter::VersionRunsWriter versions(writer);
  versions.add(0, 5);
  versions.add(4, 7); // The last boundary is outside maxDoc.
  versions.finish();
  ASSERT_TRUE(writer.finish());
  auto core = SegmentCore::create(dir, 1, 1);
  EXPECT_THROW(core->versionRuns(), SegmentCorruptError);
  EXPECT_THROW(core->versionRuns(), SegmentCorruptError);
  PostingsWriter missing(dir, 2, 1, 1);
  EXPECT_THROW(missing.finish(), std::runtime_error);
}

TEST_F(IndexWriterTest, requestBirthBlocksRoundTrip) {
  for (int mode = 0; mode < 5; mode++) {
    uint32_t count = VersionRuns::BLOCK_SIZE * 2 + (mode == 2 || mode == 4 ? 17 : 0);
    RAMDir dir;
    VersionRunBuilder builder;
    std::vector<VersionRun> expected;
    uint32_t start = 0;
    for (uint32_t i = 0; i < count; i++) {
      uint64_t version = mode == 4 ? (i % 3 == 0 ? UINT64_MAX : i % 3 == 1 ? 1ULL << 63 : i)
          : mode == 0 ? (uint64_t)i + 1 : (uint64_t)(i ^ 7) + 1;
      builder.add(start, version);
      expected.push_back({start, version});
      start += mode == 1 ? 9 : mode == 2 ? i % 7 + 1 : mode == 3 && i >= VersionRuns::BLOCK_SIZE ? 1000 : 1;
    }
    // Empty acquisitions can still replace/remove the first tail run after a seal.
    builder.add(start, 100);
    builder.add(start, expected.back().version);
    EXPECT_EQ(count, builder.size());
    start += 1000; // The final run can cover many documents, even in dense mode.
    PostingsWriter writer(dir, 1, 1, start);
    writer.writeVersionRuns(builder);
    ASSERT_TRUE(writer.finish());
    auto reader = SegmentCore::create(dir, 1, 1);
    const auto& runs = reader->versionRuns();
    ASSERT_EQ(count, runs.size());
    VersionRuns::Cursor cursor(runs);
    EXPECT_EQ(expected.back().version, cursor.birth((int32_t)start - 1));
    VersionRuns::Iterator iterator(runs);
    VersionRunBuilder::Lookup lookup;
    EXPECT_EQ(expected.back().version, builder.birth(start - 1, lookup));
    VersionRun actual;
    for (uint32_t j = 0; j < count; j++) {
      ASSERT_TRUE(iterator.next(actual));
      EXPECT_EQ(expected[j].firstDocId, actual.firstDocId);
      EXPECT_EQ(expected[j].version, actual.version);
      uint32_t backward = count - j - 1;
      EXPECT_EQ(expected[backward].version, builder.birth(expected[backward].firstDocId, lookup));
      EXPECT_EQ(expected[backward].version, cursor.birth((int32_t)expected[backward].firstDocId));
    }
    EXPECT_FALSE(iterator.next(actual));
  }
}

TEST_F(IndexWriterTest, requestBirthBlocksRejectCorruption) {
  for (bool directoryDamage : {false, true}) {
    RAMDir dir;
    auto file = dir.createFile("runs");
    OutputStream stream(file.get());
    VersionRunBuilder builder;
    builder.add(1, 9);
    builder.add(3, 8); // Irregular starts 0, 1, 3.
    VersionRunsOutput output(stream);
    auto count = builder.finish(output, 4);
    auto trailerOff = output.finish(count);
    stream.close();
    dir.finishFile(*file);
    auto input = dir.openFile("runs");
    OperationReadScope holdReads;
    auto hold = holdReads.scope.pin(ReadPart(*input, 0, input->size(), PartKind::CONTROL).whole());
    auto bytes = hold;
    std::vector<char> corrupt(bytes.begin(), bytes.end());
    auto* header = (VersionRunsHeader*)(corrupt.data() + trailerOff);
    if (directoryDamage) {
      auto* directory = (VersionBlockDirectory*)(corrupt.data() + header->directoryOffset);
      directory->offset = header->directoryOffset;
    } else {
      auto* starts = (NumBlockInfo*)(corrupt.data() + sizeof(VersionBlockHeader));
      starts->baseBits = 0;
      starts->scaledSlope = 0; // Decoded boundaries cease to increase.
      starts->setPayload(starts->payloadOffset(), 0);
    }
    EXPECT_THROW(VersionRuns(corrupt.data(), corrupt.size(), trailerOff, count, 4), std::runtime_error);
  }
}

TEST_F(IndexWriterTest, requestBirthRollbackAcrossSealedBlock) {
  using namespace luxir::test;
  CollectionHelper helper;
  for (uint32_t i = 0; i < VersionRuns::BLOCK_SIZE; i++) ASSERT_TRUE(helper.index(Doc{}, UpdateMessage::NO_COMMIT).success);
  CollectionHelper::UpdateBuilder request;
  request.add(Doc{}).add(flatdoc("no_such_field", "fail")).allOrNone();
  auto failed = helper.submit(request);
  ASSERT_FALSE(failed.success);
  auto last = helper.index(Doc{}, UpdateMessage::COMMIT);
  ASSERT_TRUE(last.success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(VersionRuns::BLOCK_SIZE + 1, reader->liveDocs());
  const auto& runs = reader->segments()[0].segmentCore().versionRuns();
  VersionRuns::Cursor cursor(runs);
  EXPECT_EQ(failed.updateVersion, cursor.birth(VersionRuns::BLOCK_SIZE));
  EXPECT_EQ(failed.updateVersion, cursor.birth(VersionRuns::BLOCK_SIZE + 1));
  EXPECT_EQ(last.updateVersion, cursor.birth(VersionRuns::BLOCK_SIZE + 2));
}

TEST_F(IndexWriterTest, requestBirthsPreserveFieldlessDocuments) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto result = helper.index(Doc{}, UpdateMessage::COMMIT);
  ASSERT_TRUE(result.success);
  ASSERT_TRUE(helper.index(Doc{}, UpdateMessage::COMMIT).success);
  helper.getIndexWriter()->mergeSegments();
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"_version_"});
  req->execute();
  ASSERT_OK(req);
  EXPECT_TRUE(containsDoc(req->getDocs(), flatdoc("_version_", (int64_t)result.updateVersion)));
}

TEST_F(IndexWriterTest, requestBirthsCoverRollbackAndEmptyAcquisitions) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  auto first = helper.index(flatdoc("id", "keep"), UpdateMessage::NO_COMMIT);
  ASSERT_TRUE(first.success);
  auto previousVersion = first.updateVersion;
  for (int i = 0; i < 20; i++) {
    auto empty = helper.deleteById("absent");
    ASSERT_TRUE(empty.success);
    EXPECT_GT(empty.updateVersion, previousVersion);
    previousVersion = empty.updateVersion;
    iw->updateGraph->wait_for_all();
    ASSERT_EQ(1, iw->idleInverters.size());
    EXPECT_EQ(2, iw->idleInverters.begin()->first->versionRuns.size());
  }
  CollectionHelper::UpdateBuilder request;
  request.add(flatdoc("id", "rolled-back")).add(flatdoc("no_such_field", "fail")).allOrNone();
  auto failed = helper.submit(request);
  EXPECT_FALSE(failed.success);
  auto last = helper.index(flatdoc("text_w", "anonymous"), UpdateMessage::COMMIT);
  ASSERT_TRUE(last.success);
  auto reader = iw->snapshots.readers.getReader();
  ASSERT_EQ(1, reader->segments().size());
  auto& postings = reader->segments()[0].postingsReader();
  EXPECT_EQ(3, postings.core().versionRuns().runs().size());
  VersionRuns::Cursor versions(postings.core().versionRuns());
  EXPECT_EQ(first.updateVersion, versions.birth(0));
  EXPECT_EQ(failed.updateVersion, versions.birth(1));
  EXPECT_EQ(failed.updateVersion, versions.birth(2));
  EXPECT_EQ(last.updateVersion, versions.birth(3));
  EXPECT_EQ(first.updateVersion, versions.birth(0));
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"_version_"}).limit(-1);
  req->execute();
  ASSERT_OK(req);
  auto docs = req->getDocs();
  ASSERT_EQ(2, docs.size());
  EXPECT_TRUE(containsDoc(docs, flatdoc("_version_", (int64_t)first.updateVersion)));
  EXPECT_TRUE(containsDoc(docs, flatdoc("_version_", (int64_t)last.updateVersion)));
}

TEST_F(IndexWriterTest, requestBirthsMergeDeletedRuns) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(1000);
  auto first = helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT);
  ASSERT_TRUE(first.success);
  ASSERT_TRUE(helper.deleteById("a").success);
  ASSERT_TRUE(helper.index(flatdoc("id", "c"), UpdateMessage::NO_COMMIT).success);
  auto last = helper.index(flatdoc("id", "d"), UpdateMessage::COMMIT);
  ASSERT_TRUE(last.success);
  ASSERT_TRUE(helper.deleteById("c", UpdateMessage::COMMIT).success);
  iw->mergeSegments();
  auto reader = iw->snapshots.readers.getReader();
  ASSERT_EQ(1, reader->segments().size());
  EXPECT_EQ(2, reader->liveDocs());
  auto& runs = reader->segments()[0].segmentCore().versionRuns();
  ASSERT_EQ(2, runs.runs().size());
  VersionRuns::Cursor cursor(runs);
  EXPECT_EQ(first.updateVersion, cursor.birth(0));
  EXPECT_EQ(last.updateVersion, cursor.birth(1));
}

TEST_F(IndexWriterTest, requestBirthMergeMixedBlocks) {
  using namespace luxir::test;
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(1000);
  std::vector<uint64_t> births;
  for (int mode = 0; mode < 3; mode++) {
    for (uint32_t i = 0; i < VersionRuns::BLOCK_SIZE + 3; i++) {
      int count = mode == 0 ? 1 : mode == 1 ? 3 : (int)(i % 3) + 1;
      auto result = helper.indexAll(std::vector<Doc>((size_t)count), UpdateMessage::NO_COMMIT);
      ASSERT_TRUE(result.success);
      births.insert(births.end(), (size_t)count, result.updateVersion);
    }
    helper.commit();
  }
  helper.getIndexWriter()->mergeSegments();
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1, reader->segments().size());
  VersionRuns::Cursor cursor(reader->segments()[0].segmentCore().versionRuns());
  for (size_t i = 0; i < births.size(); i++) EXPECT_EQ(births[i], cursor.birth((int32_t)i));
}

TEST_F(IndexWriterTest, versionIsRetrievalOnly) {
  using namespace luxir::test;
  CollectionHelper helper;
  for (int use = 0; use < 8; use++) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").allQuery();
    if (use == 0) {
      auto& doc = std::get<api::TopDocs>(top.rawOp().kind);
      auto* sort = api::build::allocArray(doc.sort, 1, top.mr());
      sort[0].expr = "_version_";
    } else if (use == 1) top.matchFilter("_version_", "1");
    else if (use == 2) req->facet("f", "_version_");
    else if (use == 3) req->sum("sum", "_version_");
    else if (use == 4) top.exprQuery("_version_:>=1");
    else if (use == 5) top.simpleQuery("1", {"_version_"});
    else if (use == 6) top.simpleQuery("_version_:1", {"text_w"});
    else req->expr("value", "sum(add(_version_, 1))");
    req->execute();
    if (use == 6) {  // typed, it is no field but text
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      continue;
    }
    EXPECT_FALSE(req->ok());
    EXPECT_NE(std::string::npos, req->errorMsg().find("Field '_version_' is retrieval-only"));
  }
}

// Every document exposes its request birth.
TEST_F(IndexWriterTest, versionFieldOverwrite) {
  using namespace luxir::test;
  
  CollectionHelper helper("main");

  Doc doc1 = flatdoc("id", "doc1", "text_w", "hello world");
  auto result1 = helper.index(doc1, UpdateMessage::COMMIT);

  Doc doc2 = flatdoc("id", "doc2", "text_w", "hello version world");
  auto result2 = helper.index(doc2, UpdateMessage::COMMIT);

  Doc doc3 = flatdoc("id", "doc3", "text_w", "hello third world");
  auto result3 = helper.index(doc3, UpdateMessage::COMMIT);
  
  EXPECT_GT(result3.updateVersion, result2.updateVersion);

  auto* req = LocalReq::create(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id", "text_w", "_version_"}).limit(-1);
  req->execute();
  auto docs = req->getDocs();

  req->done();
  ASSERT_EQ(3, docs.size());

  // text_w is STORED by default, so the raw value comes back with the doc.
  Doc expectedDoc1 = flatdoc("id", "doc1", "text_w", std::string("hello world"),
                             "_version_", (int64_t)result1.updateVersion);
  Doc expectedDoc2 = flatdoc("id", "doc2", "text_w", std::string("hello version world"),
                             "_version_", (int64_t)(result2.updateVersion));
  Doc expectedDoc3 = flatdoc("id", "doc3", "text_w", std::string("hello third world"),
                             "_version_", (int64_t)(result3.updateVersion));
  
  bool foundDoc1 = containsDoc(docs, expectedDoc1);
  EXPECT_TRUE(foundDoc1);

  bool foundDoc2 = containsDoc(docs, expectedDoc2);
  EXPECT_TRUE(foundDoc2);

  bool foundDoc3 = containsDoc(docs, expectedDoc3);
  EXPECT_TRUE(foundDoc3);

  // Now index doc2 again with overwrite
  Doc doc2Overwrite = flatdoc("id", "doc2", "text_w", "hello version world again");
  helper.index(doc2Overwrite, UpdateMessage::COMMIT);
  req = LocalReq::create(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id", "text_w", "_version_"}).limit(-1);
  req->execute();
  docs = req->getDocs();

  req->done();
  ASSERT_EQ(3, docs.size());

  /* TODO: not ready yet
  expectedDoc2 = flatdoc("id", "doc2", "_version_", (int64_t)(result4.updateVersion));
  foundDoc2 = containsDoc(docs, expectedDoc2);
  EXPECT_TRUE(foundDoc2);
  */
}

// Id-less slots have births too; the following id still gates at its own birth.
TEST_F(IndexWriterTest, requestBirthsCoverIdlessSlots) {
  using namespace luxir::test;

  CollectionHelper helper("main");

  // One request covers both the anonymous slot and the id-bearing slot.
  std::vector<Doc> docs = {
    flatdoc("text_w", "anonymous filler"),
    flatdoc("id", "sv1", "text_w", "versioned target"),
  };
  helper.indexAll(docs, UpdateMessage::COMMIT);

  // Deleting the versioned doc reads its version during applyDeletes.
  helper.deleteById("sv1", UpdateMessage::COMMIT);

  auto* req = LocalReq::create(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("text_w", "versioned").fields({"text_w"}).limit(-1);
  req->execute();
  auto docs1 = req->getDocs();
  req->done();
  EXPECT_EQ(0u, docs1.size());

  req = LocalReq::create(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("text_w", "anonymous").fields({"text_w"}).limit(-1);
  req->execute();
  auto docs2 = req->getDocs();
  req->done();
  EXPECT_EQ(1u, docs2.size());
}

// Test deletion functionality - verify delete infrastructure works
TEST_F(IndexWriterTest, deletionInfrastructure) {
  using namespace luxir::test;
  
  CollectionHelper helper("main");

  // Delete-by-id on a fresh/empty index - exercises the delete-only inverter path
  // where no documents are indexed but deletes still need to flow through IdHandler.
  auto earlyDelete = helper.deleteById("nonexistent", UpdateMessage::COMMIT);
  EXPECT_TRUE(earlyDelete.success);

  // Add 3 documents with versions (overwrite=true adds _version_ field)
  Doc doc1 = flatdoc("id", "doc1", "text_w", "hello world");
  helper.index(doc1, UpdateMessage::COMMIT);

  // for now, put the doc to be deleted in a seg with another doc since we
  // haven't implemented the logic to drop an entire segment!
  Doc doc2 = flatdoc("id", "doc2", "text_w", "goodbye world");
  helper.index(doc2, UpdateMessage::NO_COMMIT);

  Doc doc3 = flatdoc("id", "doc3", "text_w", "test document");
  auto result3 = helper.index(doc3, UpdateMessage::COMMIT);

  
  // Delete doc2
  auto deleteResult = helper.deleteById("doc2", UpdateMessage::COMMIT);
  EXPECT_TRUE(deleteResult.success);
  EXPECT_GT(deleteResult.updateVersion, result3.updateVersion);
  
  // Verify that the delete was applied at the index level
  auto indexWriter = helper.getIndexWriter();
  // Get a fresh IndexReader after the delete commit
  auto indexReader = indexWriter->snapshots.readers.getReader(0);  // Force fresh reader

  // Check that at least one segment has deletes applied
  bool foundDeletes = false;
  int32_t totalDeletesFound = 0;
  int32_t totalLiveDocs = 0;
  
  for (const auto& segment : indexReader->segments()) {
    const auto& segInfo = segment.segInfo;
    totalDeletesFound += segment.numDeletes();
    totalLiveDocs += segment.numLive();

    if (segInfo.live_gen > 0) {
      foundDeletes = true;

      // Verify delete metadata is consistent
      EXPECT_GT(segInfo.live_gen, 0);
      EXPECT_NE(segment.liveDocs(), nullptr);
      EXPECT_EQ(segment.numLive(), segInfo.live_docs);
      
      // Verify delete bitmap functionality
      int32_t numDocs = segment.maxDoc();
      int32_t deletedCount = 0;
      
      auto* liveDocs = segment.liveDocs();
      ASSERT_NE(liveDocs, nullptr);
      const auto& bitset = liveDocs->bitset();
      
      for (int32_t docId = 0; docId < numDocs; docId++) {
        if (!bitset.get(docId)) {  // if not live, then deleted
          deletedCount++;
        }
      }
      
      EXPECT_EQ(deletedCount, segInfo.max_doc - segInfo.live_docs);
      
      LOG_TRACE("Segment {} has {} live docs (generation {}), verified {} deleted docs of {} total", 
                segInfo.seg_id, segInfo.live_docs, segInfo.live_gen, 
                deletedCount, numDocs);
    } else {
      // Segments without deletes should have consistent state
      EXPECT_EQ(segInfo.live_gen, 0);
      EXPECT_EQ(segment.liveDocs(), nullptr);
      EXPECT_EQ(segment.numDeletes(), 0);
    }
  }
  
  // Verify we found the expected delete
  EXPECT_TRUE(foundDeletes);
  EXPECT_EQ(totalDeletesFound, 1);
  EXPECT_EQ(totalLiveDocs, 2);  // Should have 2 live docs (doc1 and doc3)
  
  // Delete infrastructure verification completed
  
  LOG_TRACE("Delete infrastructure verification completed: {} segments checked, {} total deletes found", 
            indexReader->segments().size(), totalDeletesFound);

  // Now test deleting the same document again - should not create a new live_gen
  uint64_t originalLiveGen = 0;
  for (const auto& segment : indexReader->segments()) {
    const auto& segInfo = segment.segInfo;
    if (segment.numDeletes() > 0) {
      originalLiveGen = segInfo.live_gen;
      break;
    }
  }
  
  EXPECT_GT(originalLiveGen, 0);  // Should have found a segment with deletes
  
  // Delete the same document again
  auto deleteResult2 = helper.deleteById("doc2", UpdateMessage::COMMIT);
  EXPECT_TRUE(deleteResult2.success);
  
  // Get a fresh IndexReader after the second delete
  auto indexReader2 = indexWriter->snapshots.readers.getReader();
  
  // Verify that live_gen did not increment (no new deletes should be applied)
  bool foundDeletedSegment = false;
  for (const auto& segment : indexReader2->segments()) {
    const auto& segInfo = segment.segInfo;
    if (segment.numDeletes() > 0) {
      foundDeletedSegment = true;
      EXPECT_EQ(segInfo.live_gen, originalLiveGen);
      EXPECT_EQ(segInfo.live_docs, 1);
    }
  }
  EXPECT_TRUE(foundDeletedSegment);

  // Test deleting doc3 to verify entire segment deletion
  // First, let's record the current number of segments
  auto initialSegmentCount = indexReader2->segments().size();
  
  // Delete doc3 (which should be in its own segment)
  auto deleteResult3 = helper.deleteById("doc3", UpdateMessage::COMMIT);
  EXPECT_TRUE(deleteResult3.success);
  EXPECT_GT(deleteResult3.updateVersion, deleteResult2.updateVersion);
  
  // Get a fresh IndexReader after deleting doc3
  auto indexReader3 = indexWriter->snapshots.readers.getReader(0);  // Force fresh reader
  
  // Verify that the segment containing doc3 has been completely removed
  auto finalSegmentCount = indexReader3->segments().size();
  EXPECT_LT(finalSegmentCount, initialSegmentCount);
  
  // Verify we now have only 1 live document (doc1)
  EXPECT_EQ(indexReader3->maxDoc(), 1);
  
  // Record the segment ID that should have been deleted (doc3's segment)
  // We need to capture this before adding another document that helps triggers the deletion
  // The deletion happens asynchronously.
  uint64_t deletedSegmentId = 0;
  for (const auto& segment : indexReader2->segments()) {
    bool foundInFinalReader = false;
    for (const auto& finalSegment : indexReader3->segments()) {
      if (finalSegment.segInfo.seg_id == segment.segInfo.seg_id) {
        foundInFinalReader = true;
        break;
      }
    }
    if (!foundInFinalReader) {
      deletedSegmentId = segment.segInfo.seg_id;
      break;
    }
  }
  EXPECT_GT(deletedSegmentId, 0); // Should have found a deleted segment
  
  // Add another document to force another commit, which should wait long enough for the segment to be deleted.
  Doc doc4 = flatdoc("id", "doc4", "text_w", "final document");
  helper.index(doc4, UpdateMessage::COMMIT);
  
  // Verify that the index files for the deleted segment have actually been removed
  // The deletePrefix method should have removed all files starting with the segment prefix
  std::string deletedPrefix = Postings::getIndexFileNamePrefix(deletedSegmentId, 1);

  // Check that no files exist with the deleted segment prefix
  // Use the Directory's listFiles method to get all files
  auto& dir = helper.getIndexWriter()->dir;
  std::vector<Directory::FileInfo> allFiles;
  dir.listFiles(allFiles);

  // Verify that no files exist with the deleted segment's prefix
  for (const auto& file : allFiles) {
    EXPECT_FALSE(file.name.starts_with(deletedPrefix))
      << "File " << file.name << " should have been deleted by deletePrefix() but still exists";
  }
  
  // Verify the new document is searchable and we now have 2 documents
  auto* req2 = LocalReq::create(helper.getSearchEngine());
  req2->collection("main").topDocs("q").allQuery().fields({"id"}).limit(-1);
  req2->execute();
  auto finalDocs2 = req2->getDocs();
  req2->done();
  
  EXPECT_EQ(2, finalDocs2.size()); // doc1 and doc4
}

// test that components in the IndexReader factory methods handle missing files correctly
TEST_F(IndexWriterTest, testMissingFiles) {
  // Create a separate RAMDir for testing the factory methods
  RAMDir testDir;

  // Test missingFileOK = false (should throw on missing files)
  EXPECT_THROW({
      auto reader1 = SegmentCore::create(testDir, 999, 1, false);  // non-existent segment
  }, std::filesystem::filesystem_error);

  // Test missingFileOK = true (should return nullptr on missing files)
  auto reader2 = SegmentCore::create(testDir, 999, 1, true);
  EXPECT_EQ(reader2, nullptr);

  // Test missingFileOK = false (should throw on missing files)
  EXPECT_THROW({
      auto liveDocs1 = LiveDocs::create(testDir, 999, 1, 1, 1, 10, 9, 32, false);  // non-existent segment
  }, std::filesystem::filesystem_error);

  // Test missingFileOK = true (should return nullptr on missing files)
  auto liveDocs2 = LiveDocs::create(testDir, 999, 1, 1, 1, 10, 9, 32, true);
  EXPECT_EQ(liveDocs2, nullptr);
}

//
// This is one of the main tests for testing multithreaded updates with deletes and segment
// merges.  If changes are made to the IndexWriter, pump up opsPerThread to really stress
// test the system.
//
// Shared body for the multithreaded update/delete/read stress test.  When
// mergeFailPercent > 0, a fraction of merges throw mid-flight to exercise the
// merge-failure containment teardown under concurrency.  When
// updateFailPercent > 0, a fraction of updates contain a doc that fails to
// index (unknown field), either as a single-doc update or an all_or_none
// batch.  All injected failures are invisible to queries, so the version
// oracle below must hold exactly as if they were never submitted.
static void runMultithreadedUpdates(uint64_t seed, int mergeFailPercent, int updateFailPercent = 0) {
  using namespace luxir::test;

  CollectionHelper helper("main");

  auto indexWriter = helper.getIndexWriter();
  indexWriter->setMergeFactor(3);  // low merge factor to stress merge concurrency with other operations

  std::atomic<int> injectedDocFailures{0};
  std::atomic<int> forceMergesRequested{0};
  std::atomic<int> forceMergesCompleted{0};
  std::atomic<int> forceMergeErrorResponses{0};

  auto nextCommitMaxSegments = [&](Rng& r) {
    uint32_t maxSegments = randomForceMergeTarget(r);
    if (maxSegments > 0) forceMergesRequested++;
    return maxSegments;
  };

  auto recordForceMergeResponse = [&](uint32_t maxSegments, const IndexResult& result) {
    if (maxSegments == 0) return;
    forceMergesCompleted++;
    if (!result.success) forceMergeErrorResponses++;
  };

  auto checkCommittedResponse = [&](uint32_t maxSegments, const IndexResult& result) {
    recordForceMergeResponse(maxSegments, result);
    if (result.success) return;
    EXPECT_GT(maxSegments, 0u);
    EXPECT_GT(mergeFailPercent, 0);
    EXPECT_EQ(luxir::api::UpdateResponse_::Status::ERROR, result.status);
  };

  auto numThreads = 16;
  auto opsPerThread = 50;  // total operations per thread
  auto docsPerThread = 4;  // number of unique documents per thread.. keep this low to generate high contention.


  // Merge-failure injection.  Driven by an Rng (not a fixed stride) so failure
  // runs - back-to-back, bursts, gaps - occur naturally; future IW failure
  // handling (backoff/quarantine) will branch on consecutiveness.  Field merge
  // tasks emit this signal concurrently, so the listener guards the shared Rng.
  Rng mergeRng(seed ^ 0x9e3779b97f4a7c15ULL);
  std::mutex mergeRngMutex;
  if (mergeFailPercent > 0) {
    luxir::Signal::listen("segmentMergeBody",
        [&mergeRng, &mergeRngMutex, mergeFailPercent](void*, void*, void*) -> void* {
          bool shouldFail = false;
          {
            const std::lock_guard<std::mutex> lock(mergeRngMutex);
            shouldFail = mergeRng.rint(100) < mergeFailPercent;
          }
          if (shouldFail) {
            throw std::runtime_error("injected merge failure (hammer)");
          }
          return nullptr;
        });
  }

  // Injected merge failures are contained and logged at error level.  Suppress
  // exactly those expected lines (matched by message) for the whole run so they
  // do not bury real problems; a genuine unexpected error still surfaces.  When
  // no failures are injected nothing matches, so this is a harmless pass-through.
  ExpectLog quietFailures("injected merge failure (hammer)");

  // True while an enabled injection kind has not fired yet.  Threads run their
  // planned ops and then keep going (bounded) until every enabled kind has fired
  // at least once, so the EXPECT_GT guards at the end can't trip on an unlucky
  // run while every injection stays probabilistic (a deterministic forced
  // failure could mask a bug that killed all the random ones).  The cap turns
  // structurally broken injection into a guard failure instead of an endless
  // loop.
  auto injectionsPending = [&]() {
    return (updateFailPercent > 0 && injectedDocFailures.load() == 0)
        || (mergeFailPercent > 0 && quietFailures.suppressed() == 0);
  };

  std::vector<std::thread> threads;

#ifdef TBB_TEST_VERSION
  std::atomic<bool> done(false);

  std::thread deadlockDetector([&]() {
    while (!done.load()) {
      uint64_t lastUpdateNumber = indexWriter->updateNumber;
      std::this_thread::sleep_for(std::chrono::seconds(1));
      if (indexWriter->updateNumber == lastUpdateNumber) {
        LOG_ERROR("Deadlock detector: No Indexing activity for 1 second!");
        try {
          // If an uncaught exception occured in the updateGraph, waiting for all will throw it.
          indexWriter->updateGraph->wait_for_all();
        } catch (const std::exception& e) {
          LOG_ERROR("Deadlock detector caught exception: {}", e.what());
        }
      }
    }
  });

  oneapi::tbb::task_arena arena(numThreads);

  arena.execute([&]() {
    oneapi::tbb::task_group tg;

    for (int tid = 0; tid < numThreads; tid++) {
        tg.run([&, tid]() {
        Rng r(seed + tid);
        std::vector<int64_t> docVersions(docsPerThread, 0);

        for (int op = 0; op < opsPerThread; op++) {
          // Use numeric IDs: thread 0 uses 1000-1007, thread 1 uses 2000-2007, etc
          // One thread never modifies another threads documents.
          int localDoc = r.rint(docsPerThread);
          std::string docId = std::to_string(localDoc + tid * 1000);
          int64_t lastUpdateVersion = 0;

          int operation = r.rint(3);  // 0 == update, 1 == delete, 2 = read

          if (operation == 0) { // Index
            uint32_t maxSegments = nextCommitMaxSegments(r);
            Doc doc = flatdoc("id", docId);
            auto result = helper.index(doc, UpdateMessage::COMMIT, maxSegments);
            checkCommittedResponse(maxSegments, result);
            // TODO: expose and get LuxirError for actual error message / stack trace.
            docVersions[localDoc] = result.updateVersion;

          } else if (operation == 1) { // Delete
            uint32_t maxSegments = nextCommitMaxSegments(r);
            auto result = helper.deleteById(docId, UpdateMessage::COMMIT, maxSegments);
            checkCommittedResponse(maxSegments, result);
            docVersions[localDoc] = -1; // Mark as deleted
          } else { // Read
            indexWriter->snapshots.readers.getReader();
            // TODO: store, expose, and test the update verision in the IndexReader

            auto* req = LocalReq::create(helper.getSearchEngine());
            req->collection("main").topDocs("q").matchQuery("id", docId).fields({"id", "_version_"});
            req->execute();
            auto docs = req->getDocs();
            req->done();

            if (docVersions[localDoc] <= 0) {
              EXPECT_TRUE(docs.empty());
            } else if (docVersions[localDoc] > 0) {
              EXPECT_EQ(docs.size(), 1);
              if (!docs.empty()) {
                int64_t foundVersion = -1;
                if (auto* val = find(docs[0], "_version_")) {
                  foundVersion = std::get<int64_t>(*val);
                }
                EXPECT_EQ(foundVersion, docVersions[localDoc])
                  << "Thread " << tid << " doc " << docId << " version mismatch"
                  << " expected: " << docVersions[localDoc] << " found: " << foundVersion;
              }
            }

          } // end Read
        } // end for opsPerThread
      });
    }

    tg.wait(); // wait for all threads to finish.
  }); // arena.execute

  done.store(true); // signal the deadlock detector to stop
  deadlockDetector.join();
#endif

   for (int tid = 0; tid < numThreads; tid++) {
      threads.emplace_back([&, tid]() {
      Rng r(seed + tid);
      std::vector<int64_t> docVersions(docsPerThread, 0);

      for (int op = 0; op < opsPerThread || (op < opsPerThread * 10 && injectionsPending()); op++) {
        // Use numeric IDs: thread 0 uses 1000-1007, thread 1 uses 2000-2007, etc
        // One thread never modifies another threads documents.
        int localDoc = r.rint(docsPerThread);
        std::string docId = std::to_string(localDoc + tid * 1000);

        int operation = r.rint(3);  // 0 == update, 1 == delete, 2 = read

        if (operation == 0) { // Index
          uint32_t maxSegments = nextCommitMaxSegments(r);
          // Inject a failing update: the doc must keep its previous state, so
          // docVersions is deliberately NOT updated and the version oracle in
          // the read path verifies the rollback was invisible.
          if (updateFailPercent > 0 && r.rint(100) < updateFailPercent) {
            injectedDocFailures++;
            if (r.rint(2) == 0) {
              // Single doc that fails on an unknown field.
              Doc doc = flatdoc("id", docId, "no_such_field", "boom");
              auto result = helper.index(doc, UpdateMessage::COMMIT, maxSegments);
              recordForceMergeResponse(maxSegments, result);
              ASSERT_FALSE(result.success);
              ASSERT_EQ(luxir::api::UpdateResponse_::Status::ERROR, result.status);
              ASSERT_EQ(1, (int)result.errors.size());
              EXPECT_EQ(docId, result.errors[0].id);
            } else {
              // all_or_none batch: a good update of another owned doc gets
              // indexed, then the bad doc voids the batch; both docs must be
              // left exactly as they were.
              std::string otherId = std::to_string(r.rint(docsPerThread) + tid * 1000);
              CollectionHelper::UpdateBuilder b;
              b.add(flatdoc("id", otherId));
              b.add(flatdoc("id", docId, "no_such_field", "boom"));
              b.allOrNone(true);
              b.commit(false, maxSegments);
              auto result = helper.submit(b);
              recordForceMergeResponse(maxSegments, result);
              ASSERT_FALSE(result.success);
              ASSERT_EQ(luxir::api::UpdateResponse_::Status::ERROR, result.status);
              ASSERT_EQ(1, (int)result.errors.size());
              EXPECT_EQ(docId, result.errors[0].id);
              EXPECT_EQ(1, result.errors[0].index);
            }
            continue;
          }

          Doc doc = flatdoc("id", docId);
          auto result = helper.index(doc, UpdateMessage::COMMIT, maxSegments);
          checkCommittedResponse(maxSegments, result);
          // TODO: expose and get LuxirError for actual error message / stack trace.
          docVersions[localDoc] = result.updateVersion;

        } else if (operation == 1) { // Delete
          uint32_t maxSegments = nextCommitMaxSegments(r);
          auto result = helper.deleteById(docId, UpdateMessage::COMMIT, maxSegments);
          checkCommittedResponse(maxSegments, result);
          docVersions[localDoc] = -1; // Mark as deleted
        } else { // Read
          indexWriter->snapshots.readers.getReader();
          // TODO: store, expose, and test the update verision in the IndexReader

          auto* req = LocalReq::create(helper.getSearchEngine());
          req->collection("main").topDocs("q").matchQuery("id", docId).fields({"id", "_version_"});
          req->execute();
          auto docs = req->getDocs();
          req->done();

          if (docVersions[localDoc] <= 0) {
            EXPECT_TRUE(docs.empty()) << "Thread " << tid << " found deleted doc " << docId;
          } else if (docVersions[localDoc] > 0) {
            EXPECT_EQ(docs.size(), 1) << "Thread " << tid << " doc " << docId << " not found";
            if (!docs.empty()) {
              int64_t foundVersion = -1;
              if (auto* val = find(docs[0], "_version_")) {
                foundVersion = std::get<int64_t>(*val);
              }
              EXPECT_EQ(foundVersion, docVersions[localDoc])
                << "Thread " << tid << " doc " << docId << " version mismatch"
                << " expected: " << docVersions[localDoc] << " found: " << foundVersion;
            }
          }

        } // end Read
      } // end for opsPerThread
    });
  }

  // Wait for all threads
  for (auto& thread : threads) {
    thread.join();
  }

  // make sure we don't leave any tasks in the updateGraph (drains in-flight
  // merges, including injected-failure ones, before we drop the listener).
  indexWriter->updateGraph->wait_for_all();
  EXPECT_GT(forceMergesRequested.load(), 0);
  EXPECT_EQ(forceMergesRequested.load(), forceMergesCompleted.load());
  EXPECT_LE(forceMergeErrorResponses.load(), forceMergesCompleted.load());
  if (mergeFailPercent == 0 && updateFailPercent == 0) {
    EXPECT_EQ(0, forceMergeErrorResponses.load());
  }
  EXPECT_FALSE(indexWriter->testMergeRunning());

  if (mergeFailPercent > 0) {
    // The run is meaningless if no merge actually failed; the version oracle
    // above would still pass.  Assert at least one injected failure landed.
    EXPECT_GT(quietFailures.suppressed(), 0u);
    luxir::Signal::unlisten("segmentMergeBody");
  }

  if (updateFailPercent > 0) {
    EXPECT_GT(injectedDocFailures.load(), 0);
  }
}

TEST_F(IndexWriterTest, testMultithreadedUpdates) {
  runMultithreadedUpdates(rng(), /*mergeFailPercent=*/0);
}

// Same hammer, but a fraction of merges fail mid-flight.  Verifies merge
// failure containment under real contention: contained failures must not
// corrupt visible state (the version oracle holds), wedge the writer
// (wait_for_merges commits still complete - no hang), or crash the
// concurrent source-restoration path.
TEST_F(IndexWriterTest, testMultithreadedUpdatesWithMergeFailures) {
  runMultithreadedUpdates(rng(), /*mergeFailPercent=*/25);
}

// Same hammer, but a fraction of updates contain a failing doc (single-doc and
// all_or_none batch variants).  Verifies per-doc failure recovery under real
// contention: id-map rollback, tombstoning, and inverter reuse racing with
// deletes, commits, and merges.  The version oracle must hold exactly as if
// the failed updates were never submitted.
TEST_F(IndexWriterTest, testMultithreadedUpdatesWithDocFailures) {
  runMultithreadedUpdates(rng(), /*mergeFailPercent=*/0, /*updateFailPercent=*/25);
}

// Doc failures and merge failures together.
TEST_F(IndexWriterTest, testMultithreadedUpdatesWithDocAndMergeFailures) {
  runMultithreadedUpdates(rng(), /*mergeFailPercent=*/25, /*updateFailPercent=*/25);
}

// Test segment merging with deleted documents
TEST_F(IndexWriterTest, segmentMergerWithDeletes) {
  using namespace luxir::test;
  
  CollectionHelper helper("main");
  
  auto indexWriter = helper.getIndexWriter();
  indexWriter->setMergeFactor(3);
  
  // Create first segment with doc1
  Doc doc1 = flatdoc("id", "doc1", "text_w", "hello world");
  helper.index(doc1, UpdateMessage::COMMIT);
  
  // Create second segment with doc2 and doc3 together (tests reordering when doc2 is deleted)
  Doc doc2 = flatdoc("id", "doc2", "text_w", "goodbye world");
  Doc doc3 = flatdoc("id", "doc3", "text_w", "test document");
  helper.index(doc2, UpdateMessage::NO_COMMIT);
  helper.index(doc3, UpdateMessage::COMMIT);
  
  // Verify we have 2 segments
  auto reader1 = indexWriter->snapshots.readers.getReader();
  EXPECT_EQ(2, reader1->segments().size());
  EXPECT_EQ(3, reader1->maxDoc());
  
  // Delete doc2 (should be in the second segment with doc3)
  helper.deleteById("doc2", UpdateMessage::COMMIT);
  
  // Verify the delete was applied
  auto reader2 = indexWriter->snapshots.readers.getReader();
  bool foundDeletes = false;
  for (const auto& segment : reader2->segments()) {
    LOG_TRACE("Segment {}: maxDoc={}, liveDocs={}, numDeletes={}, numLive={}",
             segment.segInfo.seg_id, segment.segInfo.max_doc, 
             segment.segInfo.live_docs, segment.numDeletes(), segment.numLive());
    if (segment.numDeletes() > 0) {
      foundDeletes = true;
      EXPECT_EQ(1, segment.numDeletes());
      EXPECT_EQ(1, segment.numLive());
    }
  }
  EXPECT_TRUE(foundDeletes);
  
  // Add third segment to trigger merge (3 segments total, mergeFactor=3)
  Doc doc4 = flatdoc("id", "doc4", "text_w", "trigger merge");
  helper.index(doc4, UpdateMessage::COMMIT);
  
  // Wait for merge to complete
  indexWriter->updateGraph->wait_for_all();
  
  // Get fresh reader
  auto reader3 = indexWriter->snapshots.readers.getReader();
  
  LOG_TRACE("After merge: {} segments, {} total docs", reader3->segments().size(), reader3->maxDoc());
  for ([[maybe_unused]] const auto& segment : reader3->segments()) {
    LOG_TRACE("Merged segment {}: maxDoc={}, liveDocs={}, numDeletes={}, numLive={}",
             segment.segInfo.seg_id, segment.segInfo.max_doc,
             segment.segInfo.live_docs, segment.numDeletes(), segment.numLive());
  }
  
  // Should have fewer segments now due to merge (likely 1 merged segment)
  EXPECT_LE(reader3->segments().size(), 2);
  
  // Should have 3 live documents (doc1, doc3, doc4) - doc2 was deleted and should be excluded from merge
  EXPECT_EQ(3, reader3->maxDoc());
  
  // Verify we can still search and find the expected documents
  auto* req = LocalReq::create(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id"}).limit(-1);
  req->execute();
  auto docs = req->getDocs();
  req->done();

  EXPECT_EQ(3, docs.size());

  // Verify doc2 is not in results
  bool foundDoc1 = false, foundDoc3 = false, foundDoc4 = false, foundDoc2 = false;
  for (const auto& doc : docs) {
    if (auto* val = find(doc, "id")) {
      const auto& id = std::get<std::string>(*val);
      if (id == "doc1") foundDoc1 = true;
      if (id == "doc2") foundDoc2 = true;
      if (id == "doc3") foundDoc3 = true;
      if (id == "doc4") foundDoc4 = true;
    }
  }
  
  EXPECT_TRUE(foundDoc1);
  EXPECT_FALSE(foundDoc2); // This should be deleted
  EXPECT_TRUE(foundDoc3);
  EXPECT_TRUE(foundDoc4);
}


//
// Test that tests remapping of docs and positions after segment merging and deletes.
// This test also  inadvertently tests the case where a merge and commit happen concurrently,
// and the merge merges a segment before deletes have been applied and "personalDeletes" come into play.
//
TEST_F(IndexWriterTest, segmentMergerPositions) {
  using namespace luxir::test;
  int docsPerSeg = 10;
  int numSegs = 10;

  CollectionHelper helper("main");

  auto indexWriter = helper.getIndexWriter();
  indexWriter->setMergeFactor(numSegs);

  // Track which documents we're deleting for verification later
  std::set<std::string> deletedIds;

  // create segments and delete random documents before committing.
  for (int seg = 0; seg < numSegs; seg++) {  // FIXME - no merge
    for (int doc = 0; doc < docsPerSeg; doc++) {
      int id = seg * 100 + doc; // Unique ID for each document
      std::string idStr = "doc" + std::to_string(id);

      // Add a random number of terms to the text field to make positions of following terms different.
      int nTerms = rng.rint(1, 10);
      std::string textField = "";
      for (int i=0; i<nTerms; i++) {
        textField += " term" + std::to_string(i);
      }
      textField += " hello world ";
      textField += idStr;
      Doc d = flatdoc("id", idStr, "text_w", textField);
      // LOG_DEBUG("Indexing doc:{} text_w:{}", idStr, textField);
      helper.index(d, UpdateMessage::NO_COMMIT);
    }
    // now delete some random document in this segment
    // don't delete all of them since we want enough segments to merge together.
    auto nDeletes = rng.rint(1,docsPerSeg-1);
    for (int del = 0; del < nDeletes; del++) {
      int deleteDocId = seg * 100 + (rng.rint(docsPerSeg)); // Delete random doc in each segment
      std::string deleteIdStr = "doc" + std::to_string(deleteDocId);
      deletedIds.insert(deleteIdStr);
      helper.deleteById(deleteIdStr, UpdateMessage::NO_COMMIT);
    }
    // now finally commit (this tends to kick off the merge at the same time as deletes are applied!)
    helper.commit();
  }

  // wait for previous merge to finish.
  indexWriter->updateGraph->wait_for_all();

  // force another merge to squeeze out deletes
  indexWriter->mergeSegments();

  // verify we have a single segment
  auto reader = indexWriter->snapshots.readers.getReader();
  EXPECT_EQ(1, reader->segments().size());

  auto numDocs = numSegs * docsPerSeg - deletedIds.size();

  EXPECT_EQ(numDocs, reader->maxDoc());

  // Test 2: Verify term/match queries on the "text_w" field for "world" retrieve documents with valid IDs
  auto* req = LocalReq::create(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("text_w", "world").limit(-1).fields({"id", });
  req->execute();
  auto docs = req->getDocs();
  req->done();

  // should be all docs
  ASSERT_EQ(numDocs, docs.size());
  // verify document remapping
  for (int seg = 0; seg < numSegs; seg++) {
    for (int doc = 0; doc < docsPerSeg; doc++) {
      int id = seg * 100 + doc;
      std::string idStr = "doc" + std::to_string(id);

      // Test 1: Verify term/match queries on the "id" field retrieve the correct "id"
      req = LocalReq::create(helper.getSearchEngine());
      req->collection("main").topDocs("q").matchQuery("id", idStr).fields({"id"});
      req->execute();
      docs = req->getDocs();
      req->done();

      bool wasDeleted = deletedIds.find(idStr) != deletedIds.end();
      if (wasDeleted) {
        ASSERT_TRUE(docs.empty());
      } else {
        ASSERT_EQ(docs.size(), 1);
        ASSERT_EQ(idStr, std::get<std::string>(docs[0][0].val));
      }

      // Verify term/match queries on the "text_w" field for the id term is on the right doc.
      req = LocalReq::create(helper.getSearchEngine());
      req->collection("main").topDocs("q").matchQuery("text_w", idStr).fields({"id", });
      req->execute();
      docs = req->getDocs();
      req->done();

      // should be a single result if not deleted.
      if (wasDeleted) {
        ASSERT_EQ(0, docs.size());
      } else {
        ASSERT_EQ(1, docs.size());
        ASSERT_EQ(idStr, std::get<std::string>(docs[0][0].val));
      }

      // Verify that the positions lookups are correct.
      req = LocalReq::create(helper.getSearchEngine());
      req->collection("main").topDocs("q").phraseQuery("text_w", {"world", idStr}).fields({"id", });
      req->execute();
      docs = req->getDocs();
      req->done();

      // should be a single result if not deleted.
      if (wasDeleted) {
        ASSERT_EQ(0, docs.size());
      } else {
        ASSERT_EQ(1, docs.size());
        ASSERT_EQ(idStr, std::get<std::string>(docs[0][0].val));
      }

    }
  }
}


// Test deletes by docid during indexing (when something goes wrong)
TEST_F(IndexWriterTest, inverterDeletes) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  
  // Get an inverter and index some documents, marking some as deleted
  auto& inverter = iw.obtainInverter(1);
  auto& fieldHandler = inverter.getIndexHandler(field);
  
  // Add some normal documents
  inverter.startDoc(); // doc 0
  fieldHandler.index(inverter, "hello world");
  inverter.finishDoc();
  
  inverter.startDoc(); // doc 1
  fieldHandler.index(inverter, "test document");
  inverter.finishDoc();
  
  // Simulate an error on doc 2 - mark it as deleted
  inverter.startDoc(); // doc 2
  // Simulate partial indexing...
  inverter.deleteDoc(2);
  inverter.finishDoc();
  
  inverter.startDoc(); // doc 3
  fieldHandler.index(inverter, "another test");
  inverter.finishDoc();
  
  // Mark doc 1 as deleted too
  inverter.deleteDoc(1);
  
  // Release the inverter to trigger flush
  iw.releaseInverter(inverter);
  iw.commit();
  
  // Verify the segment was created with the correct live docs
  auto reader = iw.snapshots.readers.getReader();
  ASSERT_EQ(1, reader->segments().size());
  
  const auto& segment = reader->segments()[0];
  ASSERT_EQ(4, segment.maxDoc()); // 4 documents total
  ASSERT_EQ(2, segment.numDeletes()); // 2 deleted
  ASSERT_EQ(2, segment.segInfo.live_docs); // 2 live
  
  // Check that liveDocs were written correctly
  auto* liveDocs = segment.liveDocs();
  ASSERT_NE(nullptr, liveDocs);
  
  // Verify which documents are live
  const auto& bitset = liveDocs->bitset();
  EXPECT_TRUE(bitset.get(0));  // doc 0 is live
  EXPECT_FALSE(bitset.get(1)); // doc 1 is deleted
  EXPECT_FALSE(bitset.get(2)); // doc 2 is deleted
  EXPECT_TRUE(bitset.get(3));  // doc 3 is live
}


// A delete at version V can only affect a segment whose minVersion < V; a segment
// whose minVersion is >= V holds only docs newer than the delete, so it must be
// skipped. Under concurrent load this is routine: update/delete messages are
// versioned in order at intake but execute in parallel into different inverters,
// so a delete can be applied in the same commit that flushes a higher-versioned
// segment. We reproduce that partition deterministically by seating inverters at
// chosen versions via obtainInverter and flushing them in one commit whose delete
// set sits between their minVersions. A Signal hook in applyDeletes reports each
// segment the delete is actually applied to. The commit applies its delete to
// three kinds of segment:
//   - OLD:    committed in a prior commit (minVersion 1 < 2)              -> applied
//   - INFLIGHT: flushed in this same commit (minVersion 1 < 2)           -> applied
//   - NEW:    flushed in this same commit but newer (minVersion 3 >= 2)  -> skipped
//
// Before the minVersion fix this case could not be exercised: minVersion was pinned
// to 0, so every segment passed 0 < V and was always a delete candidate.
TEST_F(IndexWriterTest, deleteCandidacyGatedByMinVersion) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);

  std::set<int64_t> applied;  // segIds the delete was applied to this commit
  std::mutex appliedMu;       // applyDeletes fires the hook from parallel per-segment tasks
  luxir::Signal::listen("deleteAppliedToSegment", [&](void* a, void*, void*) -> void* {
    std::lock_guard<std::mutex> lk(appliedMu);
    applied.insert((int64_t)a);
    return nullptr;
  });

  // OLD segment at minVersion 1, holding id "dup", committed on its own first.
  // (commit -> updateVersion 1, which flushes the minVersion-1 inverter.)
  auto& oldInv = iw.obtainInverter(1);
  int64_t oldSeg = oldInv.getSegId();
  oldInv.startDoc();
  oldInv.getIndexHandler("id").index(oldInv, "dup");
  oldInv.finishDoc();
  iw.releaseInverter(oldInv);
  iw.commit();  // updateVersion 1

  // Bump the update counter so the next commit's version clears the membership
  // gate for the minVersion-3 inverter below (commit version must be >= 3).
  iw.commit();  // updateVersion 2, nothing to flush

  // Now flush, in a single commit, three inverters: a delete-bearing inverter at
  // version 2, an in-flight low-version doc inverter at version 1, and a newer
  // doc inverter at version 3. Obtain all before releasing any so the idle pool
  // can't hand back the same object. The commit's maxDeleteVersion is 2 (from the
  // delete), which sits between the low (1) and high (3) inverter minVersions.
  auto& delInv = iw.obtainInverter(2);
  delInv.deleteId("dup", 2);

  auto& inflightInv = iw.obtainInverter(1);
  int64_t inflightSeg = inflightInv.getSegId();
  inflightInv.startDoc();
  inflightInv.getIndexHandler("id").index(inflightInv, "dup");
  inflightInv.finishDoc();

  auto& newInv = iw.obtainInverter(3);
  int64_t newSeg = newInv.getSegId();
  newInv.startDoc();
  newInv.getIndexHandler("id").index(newInv, "dup");
  newInv.finishDoc();

  iw.releaseInverter(delInv);
  iw.releaseInverter(inflightInv);
  iw.releaseInverter(newInv);
  iw.commit();  // updateVersion 3; flushes all three, maxDeleteVersion == 2

  // The delete (version 2) is applied to both the pre-existing OLD segment and
  // the just-flushed INFLIGHT segment (both minVersion 1 < 2), and skipped for
  // NEW (minVersion 3 >= 2), whose docs are all newer than the delete.
  EXPECT_TRUE(applied.contains(oldSeg));
  EXPECT_TRUE(applied.contains(inflightSeg));
  EXPECT_FALSE(applied.contains(newSeg));
}

TEST_F(IndexWriterTest, obtainInverterReusesOldestIdle) {
  // Rotate which inverter is oldest, so map order cannot pass by luck.
  for (size_t oldest = 0; oldest < 4; oldest++) {
    SCOPED_TRACE(oldest);
    RAMDir dir;
    CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
    IndexWriter iw(iwSnapshots);
    std::vector<Inverter*> inverters;
    for (size_t i = 0; i < 4; i++) {
      uint64_t version = i == oldest ? 10 : 20 + i;
      auto& inv = iw.obtainInverter(version);
      inv.startDoc();
      inv.getIndexHandler("id").index(inv, std::to_string(version));
      inv.finishDoc();
      inverters.push_back(&inv);
    }
    for (auto* inv : inverters) iw.releaseInverter(*inv);
    for (uint64_t version : {50, 60}) {
      auto& inv = iw.obtainInverter(version);
      EXPECT_EQ(inverters[oldest], &inv);
      iw.releaseInverter(inv);
    }
  }
}

TEST_F(IndexWriterTest, idRangeClipsDeleteSelection) {
  for (bool wideEnvelope : {false, true}) {
    SCOPED_TRACE(wideEnvelope);
    test::CollectionHelper helper;
    auto iw = helper.getIndexWriter();
    iw->setMergeFactor(100);
    ASSERT_TRUE(helper.indexAll({test::flatdoc("id", "a"), test::flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
    auto* disjoint = iw->segInfos.begin()->second.get();
    ASSERT_TRUE(helper.indexAll({test::flatdoc("id", "x"), test::flatdoc("id", "y")}, UpdateMessage::COMMIT).success);
    std::atomic<int> applied = 0;
    Signal::listen("deleteAppliedToSegment", [&](void*, void*, void*) -> void* { applied++; return nullptr; });
    auto unlisten = scope_guard([] { Signal::unlisten("deleteAppliedToSegment"); });
    ASSERT_TRUE(helper.deleteByIds(wideEnvelope ? std::vector<std::string>{"0", "x", "z"}
                                               : std::vector<std::string>{"x"}, UpdateMessage::COMMIT).success);
    EXPECT_EQ(wideEnvelope ? 2 : 1, applied.load());
    EXPECT_EQ(0, disjoint->liveGen);
    EXPECT_EQ(nullptr, disjoint->sharedSegmentCore.load());
    EXPECT_EQ(nullptr, iw->dir.openFile(Postings::getLiveDocsFileName(Postings::segmentKey(disjoint->segId, 1), 1, 1)));
    EXPECT_EQ(3, iw->snapshots.readers.getReader()->liveDocs());
    helper.clear();
  }
}

TEST_F(IndexWriterTest, idRangeUsesFittedTerms) {
  test::CollectionHelper helper;
  std::string first = std::string(300, 'x') + "first", second = std::string(300, 'x') + "second";
  ASSERT_TRUE(helper.indexAll({test::flatdoc("id", first, "state_s", "first"),
                               test::flatdoc("id", second, "state_s", "second")}, UpdateMessage::COMMIT).success);
  auto range = helper.getIndexWriter()->segInfos.begin()->second->idRange.load();
  ASSERT_NE(nullptr, range);
  EXPECT_LT(range->max.size(), first.size());
  ASSERT_TRUE(helper.deleteById(first, UpdateMessage::COMMIT).success);
  auto req = test::localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"state_s"});
  req->execute();
  ASSERT_OK(req);
  EXPECT_CONTAINS_DOC(req->getDocs(), test::flatdoc("state_s", "second"));
  EXPECT_EQ(1, helper.getIndexWriter()->snapshots.readers.getReader()->liveDocs());
}

TEST_F(IndexWriterTest, idRangeTracksMergeAndReopen) {
  LuxirNode node;
  test::CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(100);
  ASSERT_TRUE(helper.indexAll({test::flatdoc("id", "a"), test::flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({test::flatdoc("id", "y"), test::flatdoc("id", "z")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteByIds({"a", "z"}, UpdateMessage::COMMIT).success);
  iw->mergeSegments();
  ASSERT_EQ(1, iw->segInfos.size());
  auto range = iw->segInfos.begin()->second->idRange.load();
  ASSERT_NE(nullptr, range);
  EXPECT_EQ("b", range->min);
  EXPECT_EQ("y", range->max);
  uint64_t blocks = iw->segInfos.begin()->second->idDictionaryBlocks.load();
  ASSERT_GT(blocks, 0u);
  iw->close();
  IndexWriter reopened(iw->snapshots);
  auto& seg = *reopened.segInfos.begin()->second;
  EXPECT_EQ(nullptr, seg.idRange.load());
  auto version = reopened.stats(false).updateVersion + 1;
  auto& inverter = reopened.obtainInverter(version);
  inverter.deleteId("m", version);
  reopened.releaseInverter(inverter);
  reopened.commit();
  range = seg.idRange.load();
  ASSERT_NE(nullptr, range);
  EXPECT_FALSE(range->empty);
  EXPECT_EQ("b", range->min);
  EXPECT_EQ("y", range->max);
  EXPECT_EQ(blocks, seg.idDictionaryBlocks.load());
}


TEST_F(IndexWriterTest, overwriteSurvivesCommitAheadOfOlderUpdate) {
  using namespace luxir::test;
  class GatedUpdate final : public ProtoUpdateMessage {
  public:
    std::promise<void> entered;
    std::promise<void> handled;
    std::latch* gate = nullptr;
    using ProtoUpdateMessage::ProtoUpdateMessage;
    void handle(IndexWriter& iw) override {
      entered.set_value();
      if (gate) gate->wait();
      ProtoUpdateMessage::handle(iw);
      handled.set_value();
    }
    void done(IndexWriter&) override {}
  };

  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(1000);
  ASSERT_TRUE(helper.index(flatdoc("id", "seed")).success);

  TimedCommitMessage earlyCommit;
  CollectionHelper::UpdateBuilder olderRequest, newerRequest;
  olderRequest.add(flatdoc("id", "dup")).commitWithin(60000);
  newerRequest.add(flatdoc("id", "dup"));
  GatedUpdate older(&olderRequest.finish()), newer(&newerRequest.finish());
  std::latch releaseCommit(1), releaseOlder(1);
  std::promise<void> commitEntered;
  older.gate = &releaseOlder;
  auto cleanup = scope_guard([&] {
    if (!releaseCommit.try_wait()) releaseCommit.count_down();
    if (!releaseOlder.try_wait()) releaseOlder.count_down();
    iw->updateGraph->wait_for_all();
    Signal::unlisten("initiateCommit");
  });
  Signal::listen("initiateCommit", [&](void* msg, void*, void*) -> void* {
    if (msg == &earlyCommit) {
      commitEntered.set_value();
      releaseCommit.wait();
    }
    return nullptr;
  });

  ASSERT_TRUE(iw->submitUpdate(&earlyCommit));
  ASSERT_EQ(std::future_status::ready, commitEntered.get_future().wait_for(5s));
  ASSERT_TRUE(iw->submitUpdate(&older));
  ASSERT_EQ(std::future_status::ready, older.entered.get_future().wait_for(5s));
  ASSERT_TRUE(iw->submitUpdate(&newer));
  ASSERT_EQ(std::future_status::ready, newer.handled.get_future().wait_for(5s));

  // The newer request reuses the seed's inverter. This early commit flushes
  // both, even though the intervening older request has not obtained an inverter.
  releaseCommit.count_down();
  ASSERT_TRUE(earlyCommit.waitFor(5s));
  ASSERT_FALSE(earlyCommit.result.errored());
  ASSERT_EQ(2, iw->snapshots.readers.getReader()->liveDocs());
  {
    std::lock_guard<std::mutex> lock(iw->autoCommitMutex);
    EXPECT_TRUE(iw->autoCommitPending);
  }
  releaseOlder.count_down();
  iw->updateGraph->wait_for_all();
  ASSERT_FALSE(older.result.errored());
  ASSERT_FALSE(newer.result.errored());
  helper.commit();
  EXPECT_TRUE(iw->pendingDeletes.empty());

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("id", "dup").fields({"_version_"});
  req->execute();
  auto docs = req->getDocs();
  ASSERT_EQ(1, docs.size());
  ASSERT_NE(nullptr, find(docs[0], "_version_"));
  EXPECT_EQ((int64_t)newer.updateVersion, std::get<int64_t>(*find(docs[0], "_version_")));
}

TEST_F(IndexWriterTest, overwriteKeepsNewestVersionWithinInverter) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "seed")).success);
  // Requests receive versions at intake, but may obtain the same inverter in
  // the opposite order.
  for (uint64_t version : {3, 2}) {
    auto& inv = iw->obtainInverter(version);
    inv.overwrite = true;
    inv.startDoc();
    inv.getIndexHandler("id").index(inv, "dup");
    inv.finishDoc();
    iw->releaseInverter(inv);
  }
  helper.commit();
  auto& runs = iw->snapshots.readers.getReader()->segments()[0].segmentCore().versionRuns();
  VersionRuns::Cursor cursor(runs);
  EXPECT_EQ(3, cursor.birth(1));
  EXPECT_EQ(2, cursor.birth(2));
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("id", "dup").fields({"_version_"});
  req->execute();
  auto docs = req->getDocs();
  ASSERT_EQ(1, docs.size());
  ASSERT_NE(nullptr, find(docs[0], "_version_"));
  EXPECT_EQ(3, std::get<int64_t>(*find(docs[0], "_version_")));
}

TEST_F(IndexWriterTest, publicationSnapshotsDeletesAndRetainsUnflushedPrefix) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(1000);
  ASSERT_TRUE(helper.index(flatdoc("id", "dup"), UpdateMessage::COMMIT).success);

  auto& older = iw->obtainInverter(2);
  auto& newer = iw->obtainInverter(3);
  for (auto* inv : {&older, &newer}) {
    inv->overwrite = true;
    inv->startDoc();
    inv->getIndexHandler("id").index(*inv, "dup");
    inv->finishDoc();
  }
  iw->releaseInverter(older);
  iw->releaseInverter(newer, true);
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(1, iw->pendingDeletes.size());
  std::weak_ptr<const SortedDeletes> batch = *iw->pendingDeletes.deletes.begin();

  // A merge publication snapshots the future auto-flush, including its delete
  // of the original doc, but does not flush the older buffered overwrite.
  for (int i = 0; i < 2; i++) {
    TimedCommitMessage publication;
    publication.publishOnly = true;
    ASSERT_TRUE(iw->submitUpdate(&publication));
    iw->updateGraph->wait_for_all();
    ASSERT_FALSE(publication.result.errored());
    EXPECT_EQ(1, iw->snapshots.readers.getReader()->liveDocs());
    EXPECT_FALSE(batch.expired());
  }
  helper.commit();
  EXPECT_EQ(1, iw->snapshots.readers.getReader()->liveDocs());
  EXPECT_TRUE(iw->pendingDeletes.empty());
  EXPECT_TRUE(batch.expired());
}

TEST_F(IndexWriterTest, failedDeleteApplicationRetainsDeletesForRetry) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "dup"), UpdateMessage::COMMIT).success);
  Signal::listen("deleteAppliedToSegment", [](void*, void*, void*) -> void* {
    throw std::runtime_error("injected delete application failure");
  });
  {
    ExpectLog quiet("injected delete application failure");
    EXPECT_FALSE(helper.deleteById("dup", UpdateMessage::COMMIT).success);
  }
  iw->updateGraph->wait_for_all();
  Signal::unlisten("deleteAppliedToSegment");
  EXPECT_FALSE(iw->pendingDeletes.empty());
  EXPECT_EQ(1, iw->snapshots.readers.getReader()->liveDocs());
  helper.commit();
  EXPECT_EQ(0, iw->snapshots.readers.getReader()->liveDocs());
  EXPECT_TRUE(iw->pendingDeletes.empty());
}

TEST_F(IndexWriterTest, liveDocsCreationFailureRetainsDeletesForRetry) {
  using namespace luxir::test;
  LuxirConfig config;
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config);
  holdDeletePasses(node);
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(1000);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "dup"), flatdoc("id", "dup"), flatdoc("id", "keep")},
                             UpdateMessage::COMMIT).success);
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(1, iw->segInfos.size());
  auto& seg = *iw->segInfos.begin()->second;
  auto reader = iw->snapshots.readers.getReader();
  auto failedName = Postings::getLiveDocsFileName(Postings::segmentKey(seg.segId, 1), 2, 1);
  {
    auto fault = failFileCreation(iw->dir, failedName);
    ExpectLog quiet("Failed to create liveDocs file");
    auto result = helper.deleteById("dup", UpdateMessage::COMMIT);
    EXPECT_FALSE(result.success);
    EXPECT_NE(std::string::npos, result.error_message.find(failedName));
    iw->updateGraph->wait_for_all();
  }
  EXPECT_FALSE(iw->pendingDeletes.empty());
  EXPECT_EQ(reader, iw->snapshots.readers.getReader());
  EXPECT_EQ(2, reader->liveDocs());
  EXPECT_EQ(1, seg.liveGen);
  EXPECT_EQ(nullptr, iw->dir.openFile(failedName));
  helper.commit();
  EXPECT_EQ(3u, seg.liveGen);
  EXPECT_EQ(1, iw->snapshots.readers.getReader()->liveDocs());
  expectValidInventory(iw->dir, *readDurableIndexInfo(iw->dir));
}

TEST_F(IndexWriterTest, failedLiveDocsInstallSkipsTheAttemptedGeneration) {
  using namespace luxir::test;
  LuxirNode node;
  holdDeletePasses(node);
  CollectionHelper helper(node);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b"), flatdoc("id", "c")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("a", UpdateMessage::COMMIT).success);
  {
    Signal::listen("liveDocsInstall", [](void*, void*, void*) -> void* {
      throw std::runtime_error("injected live docs install failure");
    });
    auto unlisten = scope_guard([] { Signal::unlisten("liveDocsInstall"); });
    ExpectLog quiet("injected live docs install failure");
    auto result = helper.deleteById("b", UpdateMessage::COMMIT);
    ASSERT_FALSE(result.success);
    EXPECT_NE(std::string::npos, result.error_message.find("internal error (ref")) << result.error_message;
  }
  auto writer = helper.getIndexWriter();
  ASSERT_EQ(1u, writer->segInfos.size());
  const auto& seg = *writer->segInfos.begin()->second;
  EXPECT_EQ(1u, seg.liveGen);
  EXPECT_EQ(2, seg.liveDocs);
  EXPECT_TRUE(seg.unsyncedFiles.empty());
  auto state = IncarnationState::read(writer->dir);
  ASSERT_TRUE(state);
  auto abandoned = Postings::getLiveDocsFileName(Postings::segmentKey(seg.segId, seg.creatorEpoch), 2, state->value.epoch);
  EXPECT_FALSE(writer->dir.openFile(abandoned));
  CollectionHelper::UpdateBuilder retry;
  ASSERT_TRUE(helper.submit(retry.commit()).success);
  auto after = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(1u, after->segments.size());
  EXPECT_EQ(3u, after->segments[0].live_gen);
  EXPECT_EQ(1, writer->snapshots.readers.getReader()->liveDocs());
}

TEST_F(IndexWriterTest, liveDocsCreationFailureAbortsFlush) {
  using namespace luxir::test;
  LuxirConfig config;
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config);
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(1000);
  ASSERT_TRUE(helper.index(flatdoc("id", "keep"), UpdateMessage::COMMIT).success);
  iw->updateGraph->wait_for_all();
  int64_t reserved = node.getIndexRamBudget().reservedBytes();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "dup"), flatdoc("id", "dup")},
                             UpdateMessage::NO_COMMIT).success);
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(1, iw->idleInverters.size());
  auto* inverter = iw->idleInverters.begin()->first;
  uint64_t segId = inverter->getPostingsWriter().segId;
  auto failedName = Postings::getLiveDocsFileName(Postings::segmentKey(segId, 1), 1, 1);
  {
    Signal::listen("checkedCreateFile", [&](void* source, void* name, void*) -> void* {
      if (source != &iw->dir || *(std::string_view*)name != failedName) return nullptr;
      EXPECT_NE(nullptr, inverter->sortedDeletes);
      return source;
    });
    auto fault = scope_guard([] { Signal::unlisten("checkedCreateFile"); });
    ExpectLog quiet("Failed to create liveDocs file");
    CollectionHelper::UpdateBuilder commit;
    commit.commit();
    auto result = helper.submit(commit);
    EXPECT_FALSE(result.success);
    EXPECT_NE(std::string::npos, result.error_message.find(failedName));
    iw->updateGraph->wait_for_all();
  }
  EXPECT_FALSE(iw->segInfos.contains(segId));
  EXPECT_TRUE(segmentPrefixAbsent(iw->dir, segId, 1));
  EXPECT_EQ(reserved, node.getIndexRamBudget().reservedBytes());
  EXPECT_EQ(0, node.getIndexRamBudget().drainingBytesCount());
  EXPECT_EQ(0, node.getIndexRamBudget().retainedDeleteBytesCount());
  // The aborted segment held acknowledged updates: the writer must not go on.
  ASSERT_NE(nullptr, iw->getFailureReason());
  EXPECT_FALSE(helper.index(flatdoc("id", "next"), UpdateMessage::COMMIT, true).success);
  expectValidInventory(iw->dir, *readDurableIndexInfo(iw->dir));
}

// An update acknowledged without a commit must not vanish when its inverter's
// flush fails: a later commit must not report success without it.
TEST_F(IndexWriterTest, abortedFlushFailsWriter) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "acked")).success);
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(1, iw->idleInverters.size());
  auto* postings = &iw->idleInverters.begin()->first->getPostingsWriter();
  {
    Signal::listen("postingsBeforeCollapse", [&](void* source, void*, void*) -> void* {
      if (source == postings) throw std::runtime_error("injected flush failure");
      return nullptr;
    });
    auto fault = scope_guard([] { Signal::unlisten("postingsBeforeCollapse"); });
    ExpectLog quiet("injected flush failure");
    // A flush no commit waits on, as a size or RAM-pressure flush would be.
    iw->releaseInverter(iw->obtainInverter(), true);
    iw->updateGraph->wait_for_all();
  }
  ASSERT_NE(nullptr, iw->getFailureReason());
  CollectionHelper::UpdateBuilder commit;
  commit.commit();
  EXPECT_FALSE(helper.submit(commit).success);
}

TEST_F(IndexWriterTest, soleFailedFlushRunsNoCommit) {
  using namespace luxir::test;
  for (bool ambiguous : {false, true}) {
    SCOPED_TRACE(ambiguous);
    LuxirNode node;
    CollectionHelper helper(node);
    auto iw = helper.getIndexWriter();
    auto before = iw->dir.readPublished("STATE");
    ASSERT_TRUE(before);
    {
      Signal::listen("postingsBeforeCollapse", [=](void*, void*, void*) -> void* {
        if (ambiguous) throw PublicationOutcomeUnknown("injected file PUT outcome");
        throw FileIOException("injected file write failure");
      });
      auto unlisten = scope_guard([] { Signal::unlisten("postingsBeforeCollapse"); });
      auto rejected = helper.indexAll({flatdoc("id", "failed")}, UpdateMessage::COMMIT, 1);
      EXPECT_FALSE(rejected.success);
      EXPECT_FALSE(rejected.commit);
      EXPECT_EQ(ambiguous ? "publication_unknown" : "internal", rejected.error_code);
    }
    auto after = iw->dir.readPublished("STATE");
    ASSERT_TRUE(after);
    EXPECT_EQ(before->bytes, after->bytes);
    EXPECT_FALSE(iw->isClosed());
    auto next = helper.index(flatdoc("id", "next"), UpdateMessage::COMMIT);
    ASSERT_TRUE(next.success);
    EXPECT_TRUE(next.commit);
    EXPECT_EQ(std::multiset<std::string>{"next"}, publishedIds(helper));
  }
}

TEST_F(IndexWriterTest, failingFlushDuringCommitAdoption) {
  using namespace luxir::test;
  for (bool disown : {false, true}) {
    SCOPED_TRACE(disown);
    LuxirNode node;
    CollectionHelper helper(node);
    auto iw = helper.getIndexWriter();
    ASSERT_TRUE(helper.index(flatdoc("id", "acked")).success);
    SignalGate flush("postingsBeforeCollapse", 1, 1, nullptr, true);
    SignalGate adopting("commitWaitingForMerges", 1, 1, nullptr, disown);
    iw->releaseInverter(iw->obtainInverter(), true);
    auto commit = std::async(std::launch::async, [&] {
      CollectionHelper::UpdateBuilder empty;
      return helper.submit(empty.commit(true));
    });
    auto unblock = scope_guard([&] { flush.open(); adopting.open(); });
    ASSERT_TRUE(flush.wait());
    ASSERT_TRUE(adopting.wait());
    flush.open();
    adopting.open();
    auto rejected = commit.get();
    EXPECT_FALSE(rejected.success);
    EXPECT_FALSE(rejected.commit);
    iw->testDrain();
    EXPECT_TRUE(iw->isClosed());
  }
}

TEST_F(IndexWriterTest, rejectedBusyFlushReleasesAttachedCommit) {
  using namespace luxir::test;
  for (bool fenced : {false, true}) {
    SCOPED_TRACE(fenced);
    ProbeUpdate commit;
    commit.commit = UpdateMessage::COMMIT;
    commit.waitForMerges = true;
    auto completed = commit.completed.get_future();
    LuxirNode node;
    CollectionHelper helper(node);
    auto iw = helper.getIndexWriter();
    ASSERT_TRUE(helper.index(flatdoc("id", "acked")).success);
    auto before = iw->dir.readPublished("STATE");
    ASSERT_TRUE(before);
    auto& busy = iw->obtainInverter();
    bool released = false;
    auto unblock = scope_guard([&] { if (!released) iw->releaseInverter(busy); });
    SignalGate attached("commitWaitingForMerges");
    ASSERT_TRUE(iw->submitUpdate(&commit));
    ASSERT_TRUE(attached.wait());
    int submissions = 0;
    Signal::listen("rejectBusyFlushSubmission", [&](void* owner, void* inverter, void*) -> void* {
      if (owner != iw.get()) return nullptr;
      ++submissions;
      return inverter;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("rejectBusyFlushSubmission"); });
    if (fenced) iw->fail("test fence before release");
    released = true;
    EXPECT_NO_THROW(iw->releaseInverter(busy));
    ASSERT_EQ(std::future_status::ready, completed.wait_for(std::chrono::seconds(10)));
    iw->testDrain();
    EXPECT_EQ(1, commit.completions.load());
    ASSERT_TRUE(commit.result.errored());
    if (fenced) {
      EXPECT_EQ("writer_closed", commit.result.getError()->info.code);
    }
    EXPECT_EQ(fenced ? 0 : 1, submissions);
    EXPECT_FALSE(commit.resultingCommit);
    EXPECT_TRUE(iw->isClosed());
    auto after = iw->dir.readPublished("STATE");
    ASSERT_TRUE(after);
    EXPECT_EQ(before->bytes, after->bytes);
  }
}

TEST_F(IndexWriterTest, failedFlushCauseIsPrivateOnLaterRpc) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  ASSERT_TRUE(helper.index(flatdoc("id", "acked")).success);
  Signal::listen("postingsBeforeCollapse", [](void*, void*, void*) -> void* {
    throw PublicationOutcomeUnknown("injected PUT of private/prefix/file");
  });
  auto unlisten = scope_guard([] { Signal::unlisten("postingsBeforeCollapse"); });
  auto rejected = helper.indexAll({}, UpdateMessage::COMMIT);
  ASSERT_FALSE(rejected.success);
  EXPECT_FALSE(rejected.commit);
  EXPECT_EQ("publication_unknown", rejected.error_code);
  EXPECT_FALSE(rejected.error_message.contains("private/prefix/file"));

  GRPCServer server(node, 2);
  std::thread serving([&] { server.run(); });
  auto shutdown = scope_guard([&] { server.shutdown(); serving.join(); });
  ASSERT_TRUE(server.waitForStart());
  auto channel = grpc::CreateChannel("localhost:" + std::to_string(server.getPort()), grpc::InsecureChannelCredentials());
  grpc::ClientContext context;
  Reply<api::UpdateResponse> reply;
  CollectionHelper::UpdateBuilder next;
  auto status = hppUnaryCall(channel.get(), rpc::Update, &context, next.add(flatdoc("id", "next")).finish(), &reply);
  EXPECT_FALSE(status.ok());
  EXPECT_TRUE(status.error_message().contains("a flush lost acknowledged updates"));
  EXPECT_FALSE(status.error_message().contains("private/prefix/file"));
}

TEST_F(IndexWriterTest, commitAdoptsCleanupOfRejectedRequest) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  SignalGate cleanup("beforeFlushInstall", 1, 1);
  ProbeUpdate rejected;
  rejected.commit = UpdateMessage::COMMIT;
  rejected.body = [&] {
    auto& inverter = iw->obtainInverter(rejected.updateVersion);
    auto failure = std::make_exception_ptr(FileIOException("injected failed update"));
    inverter.fail(failure);
    iw->releaseInverter(inverter, true);
    std::rethrow_exception(failure);
  };
  ASSERT_TRUE(completes(rejected, *iw));
  ASSERT_TRUE(rejected.result.errored());
  EXPECT_FALSE(rejected.resultingCommit);
  ASSERT_TRUE(cleanup.wait());

  SignalGate adopted("commitWaitingForMerges");
  auto commit = std::async(std::launch::async, [&] {
    CollectionHelper::UpdateBuilder next;
    return helper.submit(next.add(flatdoc("id", "next")).commit(true));
  });
  auto unblock = scope_guard([&] { cleanup.open(); });
  ASSERT_TRUE(adopted.wait());
  EXPECT_EQ(std::future_status::timeout, commit.wait_for(std::chrono::seconds::zero()));
  cleanup.open();
  auto result = commit.get();
  EXPECT_TRUE(result.success);
  EXPECT_TRUE(result.commit);
  EXPECT_FALSE(iw->isClosed());
  EXPECT_EQ(std::multiset<std::string>{"next"}, publishedIds(helper));
}

// A request failing on an inverter only it used loses no acknowledged work.
TEST_F(IndexWriterTest, requestFailureFailsWriterOnlyOnSharedInverter) {
  RAMDir dir;
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter iw(snapshots);
  auto failure = std::make_exception_ptr(std::runtime_error("injected request failure"));
  auto& alone = iw.obtainInverter(1);
  alone.fail(failure);
  iw.releaseInverter(alone, true);
  iw.updateGraph->wait_for_all();
  EXPECT_EQ(nullptr, iw.getFailureReason());

  auto& acked = iw.obtainInverter(2);
  acked.startDoc();
  acked.getIndexHandler("id").index(acked, "a");
  acked.finishDoc();
  iw.releaseInverter(acked);
  auto& shared = iw.obtainInverter(3);
  ASSERT_EQ(&acked, &shared);
  shared.fail(failure);
  iw.releaseInverter(shared, true);
  iw.updateGraph->wait_for_all();
  ASSERT_NE(nullptr, iw.getFailureReason());
  EXPECT_THROW(iw.commit(), IndexWriterClosedError);
}

TEST_F(IndexWriterTest, durableVersionIncludesDeletesAndNeverRegresses) {
  using namespace luxir::test;
  RAMDir dir;
  {
    CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
    IndexWriter iw(iwSnapshots);
    auto& future = iw.obtainInverter(1);
    future.startDoc();
    future.getIndexHandler("id").index(future, "dup");
    future.finishDoc();
    iw.releaseInverter(future);
    // A later no-op request reuses the inverter and advances its envelope.
    auto& noOp = iw.obtainInverter(10);
    iw.releaseInverter(noOp, true);
    iw.updateGraph->wait_for_all();
    iw.commit();
    ASSERT_EQ(10, readDurableIndexInfo(dir)->update_version);

    // Dropping the segment that carries the high-water must not decrease the
    // manifest's update version.
    auto& del = iw.obtainInverter(2);
    del.deleteId("dup", 2);
    iw.releaseInverter(del);
    iw.commit();
    ASSERT_EQ(0, iw.snapshots.readers.getReader()->liveDocs());
    EXPECT_EQ(10, readDurableIndexInfo(dir)->update_version);

    auto& deleteOnly = iw.obtainInverter(20);
    deleteOnly.deleteId("absent", 20);
    iw.releaseInverter(deleteOnly, true);
    iw.updateGraph->wait_for_all();
    iw.commit();
    EXPECT_EQ(20, readDurableIndexInfo(dir)->update_version);
  }
  CommitSnapshotRegistry reopenedSnapshots(dir);
  IndexWriter reopened(reopenedSnapshots);
  reopened.commit();
  EXPECT_EQ(21, readDurableIndexInfo(dir)->update_version);
}

TEST_F(IndexWriterTest, mergingDeleteListsPreservesSharedInputs) {
  using namespace luxir::test;
  for (bool reverse : {false, true}) {
    LuxirNode node;
    CollectionHelper helper(node);
    auto iw = helper.getIndexWriter();
    ASSERT_TRUE(helper.index(flatdoc("id", "dup"), UpdateMessage::COMMIT).success);
    iw->updateGraph->wait_for_all();
    ASSERT_EQ(1, iw->segInfos.size());

    auto pool = std::make_unique<MemPool>();
    auto& idPool = *pool;
    auto deletes = std::make_shared<SortedDeletes>(std::move(pool));
    std::array<uint64_t, 2> versions = reverse
        ? std::array<uint64_t, 2>{3, 2} : std::array<uint64_t, 2>{2, 3};
    for (uint64_t version : versions) {
      TermValHash<IdEntry> hash(idPool, 4);
      hash.try_emplace("dup"sv, -1, version);
      hash.destructiveCompress();
      deletes->addList(hash.detachTable(), 1, version, version);
    }
    iw->segInfos.begin()->second->personalDeletes.deletes.insert(deletes);
    helper.commit();
    EXPECT_EQ(0, iw->snapshots.readers.getReader()->liveDocs());
    // These inputs can be shared by other segments' parallel delete tasks.
    EXPECT_EQ(versions[0], deletes->lists()[0][0].val().deleteWatermark);
    EXPECT_EQ(versions[1], deletes->lists()[1][0].val().deleteWatermark);
    EXPECT_EQ(2, deletes->getSmallestVersion());
    EXPECT_EQ(3, deletes->getLargestVersion());
  }
}

// Test that fields are removed from the index after document deletion and merging
TEST_F(IndexWriterTest, removeFields) {
  using namespace luxir::test;
  
  CollectionHelper helper("main");
  
  auto indexWriter = helper.getIndexWriter();

  // Add document with all field types
  Doc bigDoc = flatdoc(
    "id", "doc1",
    "text_w", "hello world fulltext search",
    "string_s", "single_value",
    "string_ss", std::vector<std::string>{"multi1", "multi2", "multi3"},
    "int_i", 42,
    "int_is", std::vector<int64_t>{100, 200, 300}
  );
  helper.index(bigDoc, UpdateMessage::COMMIT);
  
  // Add dummy document to prevent empty segment
  Doc dummyDoc = flatdoc("id", "doc2");
  helper.index(dummyDoc, UpdateMessage::NO_COMMIT);
  
  // Delete the big document
  helper.deleteById("doc1", UpdateMessage::NO_COMMIT);
  helper.commit();

  indexWriter->mergeSegments();  // synchronous merge

  // Get fresh reader after merge
  auto reader = indexWriter->snapshots.readers.getReader();
  ASSERT_EQ(1, reader->segments().size());
  ASSERT_EQ(reader->liveDocs(), reader->maxDoc());

  auto guard = MemPool::threadLocalPoolGuard();
  // Verify fields from deleted document are gone after merge
  for (const auto& segment : reader->segments()) {
    auto* fieldsReader = segment.postingsReader().fieldInfo("id");
    EXPECT_TRUE((fieldsReader != nullptr)); // id field should remain
    EXPECT_FALSE(((fieldsReader = segment.postingsReader().fieldInfo("text_w")) != nullptr));
    EXPECT_FALSE(((fieldsReader = segment.postingsReader().fieldInfo("string_s")) != nullptr));
    EXPECT_FALSE(((fieldsReader = segment.postingsReader().fieldInfo("string_ss")) != nullptr));
    EXPECT_FALSE(((fieldsReader = segment.postingsReader().fieldInfo("int_i")) != nullptr));
    EXPECT_FALSE(((fieldsReader = segment.postingsReader().fieldInfo("int_is")) != nullptr));
  }
}


// Test concurrent flush and commit - reproduces issue where an already
// flushing segment may not be included in commit
TEST_F(IndexWriterTest, concurrentFlushAndCommit) {
  RAMDir dir;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots);
  int nDocs = 100;  // 100 docs was enough to reliably reproduce the issue with debug/asan at least
  
  // Create a large segment that takes time to flush
  auto& largeInverter = iw.obtainInverter();
  auto& largeFieldHandler = largeInverter.getIndexHandler(field);
  
  // Add many documents to make flush expensive
  for (int i = 0; i < nDocs; i++) {
    largeInverter.startDoc();
    std::string text = "document " + std::to_string(i) + " with some text to make it bigger";
    for (int j = 0; j < 10; j++) {
      text += " extra content " + std::to_string(j);
    }
    largeFieldHandler.index(largeInverter, text);
    largeInverter.finishDoc();
  }
  
  // Create a small segment that's cheap to flush
  auto& smallInverter = iw.obtainInverter();
  auto& smallFieldHandler = smallInverter.getIndexHandler(field);
  
  smallInverter.startDoc();
  smallFieldHandler.index(smallInverter, "tiny doc");
  smallInverter.finishDoc();
  
  // Release large inverter with immediate flush request
  // This starts an async flush of the large segment
  iw.releaseInverter(largeInverter, true);
  
  // Immediately release small inverter without flush request
  // This should be quick
  iw.releaseInverter(smallInverter, false);
  
  // Now commit - this should wait for the large segment flush to complete
  // If it doesn't, we'll be missing the large segment
  iw.commit();
  
  // Verify both segments are present
  auto reader = iw.snapshots.readers.getReader();
  ASSERT_EQ(2, reader->segments().size());
  
  // Verify we have the correct number of documents
  int totalDocs = 0;
  bool foundLargeSegment = false;
  bool foundSmallSegment = false;
  
  for (const auto& segment : reader->segments()) {
    totalDocs += segment.maxDoc();
    if (segment.maxDoc() == nDocs) {
      foundLargeSegment = true;
    } else if (segment.maxDoc() == 1) {
      foundSmallSegment = true;
    }
  }
  
  EXPECT_TRUE(foundLargeSegment);
  EXPECT_TRUE(foundSmallSegment);
  EXPECT_EQ(nDocs + 1, totalDocs);
}

TEST_F(IndexWriterTest, dynamicFieldNameRules) {
  using namespace luxir::test;
  // Doc-supplied names hit the id-like check on first use; a template suffix
  // match must not admit an invalid name.
  CollectionHelper helper("dyn_field_names");
  auto result = helper.indexAll({
    flatdoc("id", "g1", "camelCase_s", "ok"),
    flatdoc("id", "b1", "bad-name_s", "rejected"),
  }, UpdateMessage::COMMIT);
  ASSERT_EQ(luxir::api::UpdateResponse_::Status::PARTIAL, result.status);
  ASSERT_EQ(1u, result.errors.size());
  EXPECT_EQ("b1", result.errors[0].id);
  EXPECT_NE(std::string::npos, result.errors[0].error_message.find("bad-name_s"));
}

// Test coreGen tracking and segment commit_time
TEST_F(IndexWriterTest, testCoreGen) {
  using namespace luxir::test;

  CollectionHelper helper("core_gen_test");
  helper.clear();

  auto iw = helper.getIndexWriter();

  // Get initial coreGen (may not be 0 due to persistent IndexWriter)
  auto reader1 = iw->snapshots.readers.getReader();
  uint64_t initialCoreGen = reader1->coreGen();
  size_t initialSegments = reader1->segments().size();

  // Add multiple documents in single segment and commit
  std::vector<Doc> firstBatch;
  firstBatch.push_back(flatdoc("id", "doc1"));
  firstBatch.push_back(flatdoc("id", "doc2"));
  firstBatch.push_back(flatdoc("id", "doc3"));
  helper.indexAll(firstBatch, UpdateMessage::COMMIT);

  auto reader2 = iw->snapshots.readers.getReader();
  EXPECT_EQ(initialCoreGen + 1, reader2->coreGen()); // First segment added
  EXPECT_EQ(initialSegments + 1, reader2->segments().size());
  
  // Check that the new segment has a commit_time set
  uint64_t firstSegmentCommitTime = 0;
  uint64_t firstSegmentId = 0;
  for (const auto& segment : reader2->segments()) {
    if (segment.segInfo.max_doc == 3) { // Find our newly added segment
      firstSegmentCommitTime = segment.segInfo.commit_time;
      firstSegmentId = segment.segInfo.seg_id;
      EXPECT_GT(firstSegmentCommitTime, 0) << "First segment should have commit_time set";
      break;
    }
  }

  // Add another batch in a new segment
  std::vector<Doc> secondBatch;
  secondBatch.push_back(flatdoc("id", "doc4"));
  secondBatch.push_back(flatdoc("id", "doc5"));
  helper.indexAll(secondBatch, UpdateMessage::COMMIT);

  auto reader3 = iw->snapshots.readers.getReader();
  EXPECT_EQ(initialCoreGen + 2, reader3->coreGen()); // Second segment added
  EXPECT_EQ(initialSegments + 2, reader3->segments().size());
  
  // Check that the second segment has a different commit_time
  uint64_t secondSegmentCommitTime = 0;
  for (const auto& segment : reader3->segments()) {
    if (segment.segInfo.max_doc == 2) { // Find the second segment
      secondSegmentCommitTime = segment.segInfo.commit_time;
      EXPECT_GT(secondSegmentCommitTime, 0) << "Second segment should have commit_time set";
      EXPECT_GT(secondSegmentCommitTime, firstSegmentCommitTime);
    } else if (segment.segInfo.seg_id == firstSegmentId) {
      // Verify first segment's commit_time hasn't changed
      EXPECT_EQ(segment.segInfo.commit_time, firstSegmentCommitTime);
    }
  }

  // Delete a document - this should NOT increment coreGen if segment still has live docs
  uint64_t coreGenBeforeDelete = reader3->coreGen();
  helper.deleteById("doc1", UpdateMessage::COMMIT);

  auto reader4 = iw->snapshots.readers.getReader();
  EXPECT_EQ(coreGenBeforeDelete, reader4->coreGen()); // No segment composition change
  EXPECT_EQ(initialSegments + 2, reader4->segments().size()); // Still have same number of segments
  
  // Verify that segment commit_times haven't changed after delete
  for (const auto& segment : reader4->segments()) {
    if (segment.segInfo.seg_id == firstSegmentId) {
      EXPECT_EQ(segment.segInfo.commit_time, firstSegmentCommitTime);
    } else if (segment.segInfo.max_doc == 2) {
      EXPECT_EQ(segment.segInfo.commit_time, secondSegmentCommitTime);
    }
  }

  // Merge segments - this should increment coreGen
  iw->setMergeFactor(2); // Force merge
  iw->mergeSegments();

  // Add a doc to trigger commit after merge
  Doc doc6 = flatdoc("id", "doc6", field, "test document 6");
  helper.index(doc6, UpdateMessage::COMMIT);

  auto reader5 = iw->snapshots.readers.getReader();
  EXPECT_GT(reader5->coreGen(), coreGenBeforeDelete); // Merge changed segments
  
  // Check that merged segment has a new commit_time
  uint64_t mergedSegmentCommitTime = 0;
  int mergedSegmentCount = 0;
  for (const auto& segment : reader5->segments()) {
    // The merged segment should have more docs than any individual segment before
    if (segment.segInfo.max_doc > 3) {
      mergedSegmentCommitTime = segment.segInfo.commit_time;
      mergedSegmentCount++;
      EXPECT_GT(mergedSegmentCommitTime, 0);
      EXPECT_GT(mergedSegmentCommitTime, secondSegmentCommitTime);
    }
  }
  EXPECT_EQ(mergedSegmentCount, 1);
}

TEST_F(IndexWriterTest, manifestInventorySurvivesReopenAndMerge) {
  for (bool disk : {false, true}) {
    auto path = std::filesystem::temp_directory_path() / "luxir-manifest-inventory";
    std::filesystem::remove_all(path);
    auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
    std::unique_ptr<Directory> dir = disk
        ? std::unique_ptr<Directory>(std::make_unique<FSDirectory>(path))
        : std::unique_ptr<Directory>(std::make_unique<RAMDir>());
    auto verify = [&] {
      auto manifest = test::readDurableIndexInfo(*dir);
      test::expectValidInventory(*dir, *manifest);
      return test::fileInventory(*manifest);
    };
    std::map<std::string, std::pair<uint64_t, uint64_t>> before;
    {
      CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(*dir));
      IndexWriter writer(writerSnapshots);
      addDoc(writer);
      writer.commit();
      addDoc(writer);
      writer.commit();
      before = verify();
      EXPECT_FALSE(before.empty());
      writer.close();
    }
    {
      CommitSnapshotRegistry reopenedSnapshots(*dir);
      IndexWriter reopened(reopenedSnapshots);
      auto& reopenedRuns = reopened.snapshots.readers.getReader()->segments()[0].segmentCore().versionRuns();
      EXPECT_EQ(0, VersionRuns::Cursor(reopenedRuns).birth(0));
      reopened.commit();
      EXPECT_EQ(before, verify());
      reopened.mergeSegments();
      verify();
      auto current = verify();
      for (const auto& [name, descriptor] : before) EXPECT_EQ(current.contains(name), dir->openFile(name) != nullptr);
      std::vector<Directory::FileInfo> files;
      dir->listFiles(files);
      EXPECT_EQ(1, std::ranges::count_if(files, [](const auto& f) { return Manifest::generationOf(f.name) != 0; }));
      EXPECT_EQ(reopened.snapshots.readers.getReader()->liveDocs(), 2);
      reopened.close();
    }
  }
}

TEST_F(IndexWriterTest, responsesIdentifyTheirPublishedSnapshot) {
  test::CollectionHelper helper("commit_ids");
  auto writer = helper.getIndexWriter();
  auto before = test::readDurableIndexInfo(writer->dir);
  auto buffered = helper.index(test::flatdoc("id", "a"));
  ASSERT_TRUE(buffered.success);
  EXPECT_FALSE(buffered.commit);
  auto committed = helper.index(test::flatdoc("id", "b"), UpdateMessage::COMMIT);
  ASSERT_TRUE(committed.success);
  ASSERT_TRUE(committed.commit);
  EXPECT_GT(committed.commit->index_gen, before->index_gen);
  EXPECT_EQ(committed.commit->index_gen, test::readDurableIndexInfo(writer->dir)->index_gen);
  ASSERT_TRUE(helper.index(test::flatdoc("id", "c"), UpdateMessage::COMMIT).success);
  test::CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  auto merged = helper.submit(merge);
  ASSERT_TRUE(merged.success);
  ASSERT_TRUE(merged.commit);
  auto snapshot = test::readDurableIndexInfo(writer->dir);
  EXPECT_EQ(merged.commit->index_gen, snapshot->index_gen);
  EXPECT_EQ(merged.commit->incarnation, snapshot->incarnation);
  EXPECT_EQ(1u, snapshot->segments.size());
  test::expectValidInventory(writer->dir, *snapshot);
  auto finalCommit = writer->commit();
  EXPECT_EQ(finalCommit->index_gen, test::readDurableIndexInfo(writer->dir)->index_gen);
}

TEST_F(IndexWriterTest, failedSchemaChangeLeavesPublicationUntouched) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  auto before = test::readDurableIndexInfo(dir);
  auto schema = writer.getSchema();
  EXPECT_THROW(writer.updateSchema([](const Schema*) -> std::shared_ptr<Schema> {
    throw SchemaError("invalid schema");
  }), SchemaError);
  auto after = test::readDurableIndexInfo(dir);
  EXPECT_EQ(before->index_gen, after->index_gen);
  EXPECT_EQ(before->schema->version.generation(), after->schema->version.generation());
  EXPECT_EQ(before->commit_time, after->commit_time);
  EXPECT_EQ(schema, writer.getSchema());
  writer.setSchema(schema);
  EXPECT_EQ(before->index_gen + 1, test::readDurableIndexInfo(dir)->index_gen);
  EXPECT_EQ(before->schema->version.generation(), schema->gen_);
  EXPECT_NE(schema, writer.getSchema());
}

TEST_F(IndexWriterTest, commitFailingAfterAdoptionDisownsInverters) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  std::latch flushStarted(1), releaseFlush(1);
  IndexWriter writer(writerSnapshots);
  addDoc(writer);  // idle inverter the commit adopts and starts flushing
  auto unlisten = scope_guard([&] {
    if (!releaseFlush.try_wait()) releaseFlush.count_down();
    Signal::unlisten("segmentFlushBody");
    Signal::unlisten("commitWaitingForMerges");
  });
  Signal::listen("segmentFlushBody", [&](void*, void*, void*) -> void* {
    flushStarted.count_down();
    releaseFlush.wait();
    return nullptr;
  });
  Signal::listen("commitWaitingForMerges", [&](void*, void*, void*) -> void* {
    throw std::runtime_error("commit admission failed for the test");
  });
  // Completes like a transport message: deletes itself, and with it the
  // commit state the adopted inverter must no longer point at.
  class SelfDeletingCommit final : public UpdateMessage {
  public:
    std::promise<bool> errored;
    SelfDeletingCommit() {
      commit = COMMIT;
      waitForMerges = true;
    }
    void handle(IndexWriter& iw) override { unused(iw); }
    void done(IndexWriter& iw) override {
      unused(iw);
      std::unique_ptr<SelfDeletingCommit> self(this);
      errored.set_value(result.errored());
    }
  };
  auto* commit = new SelfDeletingCommit();
  auto errored = commit->errored.get_future();
  ASSERT_TRUE(writer.submitUpdate(commit));
  ASSERT_EQ(std::future_status::ready, errored.wait_for(std::chrono::seconds(10)));
  EXPECT_TRUE(errored.get());
  flushStarted.wait();
  releaseFlush.count_down();
  writer.testDrain();
  // The flush finished on its own; a later commit publishes it normally.
  auto later = writer.commit();
  ASSERT_TRUE(later.has_value());
  EXPECT_EQ(1u, writer.snapshots.readers.getReader()->segments().size());
  writer.close();
}

TEST_F(IndexWriterTest, schemaPublicationDoesNotWaitForPendingMergeCommit) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  for (int i = 0; i < 2; i++) {
    addDoc(writer);
    writer.commit();
  }
  std::latch mergeStarted(1), releaseMerge(1), commitWaiting(1);
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
    mergeStarted.count_down();
    releaseMerge.wait();
    return nullptr;
  });
  Signal::listen("commitWaitingForMerges", [&](void*, void*, void*) -> void* {
    commitWaiting.count_down();
    return nullptr;
  });
  std::thread merge([&] { writer.mergeSegments(); });
  mergeStarted.wait();
  TimedCommitMessage commit;
  commit.waitForMerges = true;
  writer.submitUpdate(&commit);
  commitWaiting.wait();
  auto before = test::readDurableIndexInfo(dir);
  auto schema = std::async(std::launch::async, [&] { writer.setSchema(Schema::createDefaultSchema()); });
  bool prompt = schema.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
  EXPECT_TRUE(prompt);
  if (prompt) {
    EXPECT_FALSE(commit.waitFor(std::chrono::milliseconds(0)));
    auto after = test::readDurableIndexInfo(dir);
    EXPECT_EQ(before->index_gen + 1, after->index_gen);
    auto beforeFiles = test::fileInventory(*before), afterFiles = test::fileInventory(*after);
    beforeFiles.erase(std::string(before->schema_file.name));
    afterFiles.erase(std::string(after->schema_file.name));
    EXPECT_EQ(beforeFiles, afterFiles);
  }
  releaseMerge.count_down();
  schema.get();
  merge.join();
  EXPECT_TRUE(commit.waitFor(std::chrono::seconds(10)));
  writer.close();
  Signal::unlisten("mergeStart");
  Signal::unlisten("commitWaitingForMerges");
  auto final = test::readDurableIndexInfo(dir);
  EXPECT_EQ(writer.getSchema()->gen_, final->schema->version.generation());
  EXPECT_GT(final->index_gen, before->index_gen + 1);
}

TEST_F(IndexWriterTest, durablePublicationFailureClosesWriter) {
  auto path = std::filesystem::temp_directory_path() / "luxir-publication-durability";
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto fs = std::make_shared<FSDirectory>(path);
  CheckedDirectory dir(fs, CheckedDirMode::THROW);
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  auto before = test::readDurableIndexInfo(dir);
  auto originalSchema = writer.getSchema();
  int changes = 0;
  writerSnapshots.onChange = [&]() noexcept { changes++; };
  Signal::listen("manifestDurable", [&](void* source, void*, void*) -> void* {
    if (source != &writer) return nullptr; // another test's background merge
    EXPECT_NE(nullptr, dir.openFile(Manifest::name(before->index_gen + 1, before->writer_epoch), {.expectSynced = true}));
    throw std::runtime_error("injected publication failure");
  });
  auto unlisten = scope_guard([] { Signal::unlisten("manifestDurable"); });
  EXPECT_THROW(writer.setSchema(Schema::createDefaultSchema()), std::runtime_error);
  EXPECT_TRUE(writer.isClosed());
  EXPECT_EQ(1, changes); // the failure itself is announced
  EXPECT_EQ(originalSchema, writer.getSchema());
  EXPECT_THROW(writer.setSchema(originalSchema), IndexWriterClosedError);
  EXPECT_THROW(writer.snapshots.readers.getReader(), ApiError);
  Signal::unlisten("manifestDurable");
  writer.close();
  auto visible = test::readDurableIndexInfo(dir);
  EXPECT_EQ(before->index_gen + 1, visible->index_gen);
  CommitSnapshotRegistry reopenedSnapshots(dir);
  IndexWriter reopened(reopenedSnapshots);
  auto next = reopened.commit();
  ASSERT_TRUE(next);
  EXPECT_EQ(visible->index_gen + 1, next->index_gen);
  EXPECT_EQ(visible->incarnation, next->incarnation);
}

TEST_F(IndexWriterTest, initialSchemaIsForCreationOnlyAndResetKeepsIncarnation) {
  RAMDir dir;
  auto schema = Schema::createDefaultSchema();
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots, schema);
  EXPECT_EQ(0u, schema->gen_);
  auto before = test::readDurableIndexInfo(dir);
  EXPECT_EQ(1u, before->index_gen);
  writer.testDeleteAllData();
  auto after = test::readDurableIndexInfo(dir);
  EXPECT_EQ(before->incarnation, after->incarnation);
  EXPECT_GT(after->index_gen, before->index_gen);
  writer.close();
  EXPECT_THROW(IndexWriter(writerSnapshots, schema), std::invalid_argument);
  CommitSnapshotRegistry reopenedSnapshots(dir);
  IndexWriter reopened(reopenedSnapshots);
  EXPECT_EQ(after->schema->version.generation(), reopened.getSchema()->gen_);
}

TEST_F(IndexWriterTest, filesystemCommitsSyncSegmentDataAndDeletes) {
  auto path = std::filesystem::temp_directory_path() / "luxir-checked-commits";
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config);
  test::CollectionHelper helper(node, "main");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  Signal::listen("publishWritten", [&](void* source, void*, void*) -> void* {
    if (source == &writer->dir.underlying()) {
      auto manifest = test::readDurableIndexInfo(writer->dir);
      for (const auto& file : test::manifestFiles(*manifest)) {
        EXPECT_NE(nullptr, writer->dir.openFile(file.name, {.expectSynced = true}));
      }
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("publishWritten"); });
  ASSERT_TRUE(helper.indexAll({test::flatdoc("id", "keep"), test::flatdoc("id", "replace")},
                           UpdateMessage::COMMIT).success);
  for (int i = 0; i < 3; i++) {
    ASSERT_TRUE(helper.index(test::flatdoc("id", "replace", "body_t", "valid"),
                             UpdateMessage::COMMIT).success);
    auto reader = writer->snapshots.readers.getReader();
    EXPECT_EQ(2, reader->liveDocs());
    auto manifest = test::readDurableIndexInfo(writer->dir);
    bool deletes = false;
    for (const auto& seg : manifest->segments) deletes |= seg.live_gen > 0;
    EXPECT_TRUE(deletes);
    test::expectValidInventory(writer->dir, *manifest);
    for (const auto& file : test::manifestFiles(*manifest)) {
      EXPECT_NE(nullptr, writer->dir.openFile(file.name, {.expectSynced = true}));
    }
  }
  ASSERT_TRUE(helper.deleteById("replace", UpdateMessage::COMMIT).success);
  EXPECT_EQ(1, writer->snapshots.readers.getReader()->liveDocs());
}

TEST_F(IndexWriterTest, admittedCommitPublishesDuringClose) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  addDoc(writer);
  std::latch admitted(1), release(1);
  Signal::listen("initiateCommit", [&](void*, void*, void*) -> void* {
    admitted.count_down();
    release.wait();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("initiateCommit"); });
  TimedCommitMessage commit;
  writer.submitUpdate(&commit);
  admitted.wait();
  std::thread close([&] { writer.close(); });
  while (!writer.isClosed()) std::this_thread::yield();
  release.count_down();
  close.join();
  ASSERT_TRUE(commit.waitFor(std::chrono::seconds(5)));
  EXPECT_FALSE(commit.result.errored());
  ASSERT_TRUE(commit.resultingCommit);
  IndexReader reader(dir);
  EXPECT_EQ(1, reader.liveDocs());
  EXPECT_EQ(commit.resultingCommit->index_gen, reader.commitId());
}

TEST_F(IndexWriterTest, noCommitReturnsNoIdentity) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  auto before = test::readDurableIndexInfo(dir);
  EXPECT_FALSE(writer.commit(UpdateMessage::NO_COMMIT));
  EXPECT_EQ(before->index_gen, test::readDurableIndexInfo(dir)->index_gen);
}

TEST_F(IndexWriterTest, recoverySkipsTornCandidatesAndChecksFallbackPresence) {
  for (int damage = 0; damage < 3; damage++) {
    SCOPED_TRACE(damage);
    RAMDir dir;
    {
      CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
      IndexWriter writer(writerSnapshots);
      addDoc(writer);
      writer.commit();
    }
    auto before = test::readDurableIndexInfo(dir);
    uint64_t candidate = before->index_gen + 1;
    std::vector<char> corrupt;
    if (damage == 1) {
      auto bytes = dir.readAll(Manifest::name(before->index_gen, before->writer_epoch)).value();
      corrupt.assign(bytes.begin(), bytes.end());
      corrupt.back() ^= 1;
    }
    auto file = dir.createFile(Manifest::name(candidate, 1));
    OutputStream out(file.get());
    if (corrupt.empty()) out.writeInt(42);
    else out.write(corrupt.data(), corrupt.size());
    out.close();
    dir.finishFile(*file);
    IncarnationState::install(dir, Manifest::tip(candidate, 1));
    if (damage == 2) {
      ASSERT_TRUE(dir.deleteFile(before->segments.front().files.front().name));
      CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
      EXPECT_THROW(IndexWriter{snapshots}, std::runtime_error);
      EXPECT_THROW(IndexReader{dir}, std::runtime_error);
      continue;
    }
    auto recovered = Manifest::load(dir);
    EXPECT_EQ(before->index_gen, recovered.generation);
    EXPECT_EQ(candidate, recovered.highestGeneration);
    CommitSnapshotRegistry recoveredSnapshots(dir);
    EXPECT_THROW(IndexWriter{recoveredSnapshots}, std::runtime_error);
    EXPECT_EQ(1, IndexReader(dir).liveDocs());
  }
}

TEST_F(IndexWriterTest, newestManifestSelectionDoesNotReadData) {
  RAMDir dir;
  {
    CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
    IndexWriter writer(writerSnapshots);
    addDoc(writer);
    writer.commit();
  }
  auto before = test::readDurableIndexInfo(dir);
  ASSERT_TRUE(dir.deleteFile(before->segments.front().files.front().name));
  // Root selection checks only the footer and wire payload. Data damage is
  // reported when opening the affected segment, never by startup hashing.
  EXPECT_EQ(before->index_gen, Manifest::load(dir).generation);
  CommitSnapshotRegistry snapshots(dir);
  EXPECT_NO_THROW(IndexWriter{snapshots});
}

TEST_F(IndexWriterTest, refusesIndexFilesWithoutManifest) {
  for (auto name : {"s01.1_00", "s01.1__L01.2", "s01.1__vec.title_v_02.3_00", "commit_3.1"}) {
    RAMDir dir;
    auto file = dir.createFile(name);
    OutputStream out(file.get());
    out.writeInt(42);
    out.close();
    dir.finishFile(*file);
    CommitSnapshotRegistry snapshots(dir);
    EXPECT_THROW(IndexWriter{snapshots}, std::runtime_error) << name;
    EXPECT_THROW(IndexReader{dir}, std::runtime_error) << name;
    EXPECT_NE(nullptr, dir.openFile(name));
  }
}

TEST_F(IndexWriterTest, manifestEnospcLeavesWriterUsable) {
  if (!std::filesystem::exists("/dev/full")) GTEST_SKIP() << "/dev/full is unavailable";
  auto path = std::filesystem::temp_directory_path() / "luxir-manifest-enospc";
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto fs = std::make_shared<FSDirectory>(path);
  CheckedDirectory dir(fs, CheckedDirMode::THROW);
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  auto before = test::readDurableIndexInfo(dir);
  Signal::listen("publishOpened", [&](void* source, void*, void* file) -> void* {
    if (source == fs.get()) {
      int full = ::open("/dev/full", O_WRONLY);
      if (full < 0) throw FileIOException("cannot open /dev/full");
      auto close = scope_guard([&] { ::close(full); });
      if (::dup2(full, *(int*)file) < 0) throw FileIOException("cannot inject ENOSPC");
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("publishOpened"); });
  addDoc(writer);
  EXPECT_THROW(writer.commit(), std::runtime_error);
  Signal::unlisten("publishOpened");
  EXPECT_FALSE(writer.isClosed());
  EXPECT_EQ(before->index_gen, test::readDurableIndexInfo(dir)->index_gen);
  EXPECT_EQ(0, writer.snapshots.readers.getReader()->liveDocs());
  EXPECT_EQ(before->index_gen + 2, writer.commit()->index_gen);
  EXPECT_EQ(1, writer.snapshots.readers.getReader()->liveDocs());
  test::expectValidInventory(dir, *test::readDurableIndexInfo(dir));
}

TEST_F(IndexWriterTest, failuresBeforeDurabilityLeaveWriterUsable) {
  for (auto signal : {"commitDataSync", "publishWritten", "publishSynced"}) {
    RAMDir dir;
    CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
    IndexWriter writer(writerSnapshots);
    auto before = test::readDurableIndexInfo(dir);
    addDoc(writer);
    Signal::listen(signal, [](void*, void*, void*) -> void* {
      throw std::runtime_error("injected I/O failure");
    });
    EXPECT_THROW(writer.commit(), std::runtime_error);
    Signal::unlisten(signal);
    EXPECT_FALSE(writer.isClosed());
    EXPECT_EQ(before->index_gen, test::readDurableIndexInfo(dir)->index_gen);
    EXPECT_GT(writer.commit()->index_gen, before->index_gen);
    EXPECT_EQ(1, writer.snapshots.readers.getReader()->liveDocs());
  }
}

TEST_F(IndexWriterTest, readersAndSchemaDoNotWaitForDataSync) {
  for (auto signal : {"commitDataSync", "publishWritten"}) {
    RAMDir dir;
    CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
    IndexWriter writer(writerSnapshots);
    addDoc(writer);
    auto before = writer.commit();
    std::latch entered(1), release(1);
    Signal::listen(signal, [&](void*, void*, void*) -> void* {
      entered.count_down();
      release.wait();
      return nullptr;
    });
    addDoc(writer);
    auto commit = std::async(std::launch::async, [&] { return writer.commit(); });
    entered.wait();
    auto read = std::async(std::launch::async, [&] { return writer.snapshots.readers.getReader(); });
    bool readPrompt = read.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    EXPECT_TRUE(readPrompt);
    if (readPrompt) { EXPECT_EQ(before->index_gen, read.get()->commitId()); }
    std::future<void> schema;
    if (std::string_view(signal) == "commitDataSync") {
      schema = std::async(std::launch::async, [&] { writer.setSchema(Schema::createDefaultSchema()); });
      EXPECT_EQ(std::future_status::ready, schema.wait_for(std::chrono::seconds(2)));
    }
    release.count_down();
    commit.get();
    if (schema.valid()) schema.get();
    if (read.valid()) read.get();
    Signal::unlisten(signal);
    EXPECT_EQ(2, writer.snapshots.readers.getReader()->liveDocs());
    EXPECT_EQ(writer.getSchema(), writer.snapshots.readers.getReader()->schema());
  }
}

TEST_F(IndexWriterTest, fatalPublicationMakesCollectionUnavailable) {
  LuxirNode node(LuxirConfig{});
  test::CollectionHelper helper(node, "failed_publication");
  auto writer = helper.getIndexWriter();
  Signal::listen("manifestDurable", [&](void* source, void*, void*) -> void* {
    if (source == writer.get()) throw std::runtime_error("injected publication failure");
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("manifestDurable"); });
  EXPECT_THROW(writer->commit(), std::runtime_error);
  EXPECT_FALSE(helper.collection().getUnavailableReason().empty());
  EXPECT_THROW(node.getCollection("failed_publication"), CollectionUnavailableError);
  auto entries = node.collectionEntries();
  auto failed = std::ranges::find_if(entries, [](const auto& e) { return e.id.name == "failed_publication"; });
  ASSERT_NE(entries.end(), failed);
  EXPECT_FALSE(failed->error.empty());
}

TEST_F(IndexWriterTest, admittedMergePublishesDuringClose) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  for (int i = 0; i < 2; i++) {
    addDoc(writer);
    writer.commit();
  }
  std::latch started(1), release(1);
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
    started.count_down();
    release.wait();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("mergeStart"); });
  std::thread merge([&] { writer.mergeSegments(); });
  started.wait();
  std::thread close([&] { writer.close(); });
  while (!writer.isClosed()) std::this_thread::yield();
  release.count_down();
  merge.join();
  close.join();
  IndexReader reader(dir);
  EXPECT_EQ(2, reader.liveDocs());
  EXPECT_EQ(1u, reader.segments().size());
}

TEST_F(IndexWriterTest, snapshotRetirementPreservesMergeLiveDocs) {
  LuxirNode node;
  test::CollectionHelper helper(node, "merge_live_docs");
  auto writer = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({test::flatdoc("id", "a"), test::flatdoc("id", "b"),
                               test::flatdoc("id", "c"), test::flatdoc("id", "e"),
                               test::flatdoc("id", "f")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(test::flatdoc("id", "d"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("a", UpdateMessage::COMMIT).success);
  auto before = test::readDurableIndexInfo(writer->dir);
  const auto& seg = before->segments.front();
  auto oldLiveDocs = Postings::getLiveDocsFileName(Postings::segmentKey(seg.seg_id, seg.creator_epoch), seg.live_gen, seg.live_epoch);
  std::latch started(1), release(1);
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
    started.count_down();
    release.wait();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("mergeStart"); });
  auto merge = std::async(std::launch::async, [&] { writer->mergeSegments(); });
  started.wait();
  EXPECT_TRUE(helper.deleteById("b", UpdateMessage::COMMIT).success);
  EXPECT_TRUE(writer->pendingDeletes.empty());
  EXPECT_EQ(0, writer->stats(false).retainedDeleteBytes);
  EXPECT_EQ(0, node.getIndexRamBudget().retainedDeleteBytesCount());
  auto intermediate = test::readDurableIndexInfo(writer->dir);
  auto intermediateLiveDocs = Postings::getLiveDocsFileName(
      Postings::segmentKey(seg.seg_id, seg.creator_epoch), intermediate->segments.front().live_gen, intermediate->segments.front().live_epoch);
  for (auto id : {"c", "e", "f"}) {
    EXPECT_TRUE(helper.deleteById(id, UpdateMessage::COMMIT).success);
    EXPECT_EQ(0, node.getIndexRamBudget().retainedDeleteBytesCount());
  }
  writer->setSchema(writer->getSchema());
  EXPECT_EQ(nullptr, writer->dir.openFile(intermediateLiveDocs));
  EXPECT_NE(nullptr, writer->dir.openFile(oldLiveDocs));
  release.count_down();
  EXPECT_NO_THROW(merge.get());
  writer->updateGraph->wait_for_all();
  EXPECT_EQ(0, node.getIndexRamBudget().retainedDeleteBytesCount());
  EXPECT_EQ(1, writer->snapshots.readers.getReader()->liveDocs());
  EXPECT_EQ(nullptr, writer->dir.openFile(oldLiveDocs));
}

TEST_F(IndexWriterTest, applicationFinishingAfterMergeCarriesToOutput) {
  test::CollectionHelper helper("late_merge_delete");
  auto writer = helper.getIndexWriter();
  for (auto id : {"a", "b"}) {
    test::CollectionHelper::UpdateBuilder input;
    std::string json = std::string("{\"id\":\"") + id + "\",\"items_nested\":{\"parts_nested\":{\"tag_s\":\"" + id + "\"}}}";
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
    input.commit(); ASSERT_TRUE(helper.submit(input).success);
  }
  auto pinned = writer->snapshots.readers.getReader();
  std::latch diff(1), releaseMerge(1), application(1), releaseApplication(1), swapped(1);
  Signal::listen("mergeLiveDocsDiff", [&](void*, void*, void*) -> void* {
    diff.count_down(); releaseMerge.wait(); return nullptr;
  });
  auto unlisten = scope_guard([] {
    Signal::unlisten("mergeLiveDocsDiff");
    Signal::unlisten("deleteAppliedToSegment");
    Signal::unlisten("mergeSwap");
  });
  auto merge = std::async(std::launch::async, [&] { writer->mergeSegments(); });
  diff.wait();
  auto sourceId = writer->snapshots.readers.getReader()->segments().front().segInfo.seg_id;
  Signal::listen("deleteAppliedToSegment", [&](void* id, void*, void*) -> void* {
    if ((uint64_t)id == sourceId) { application.count_down(); releaseApplication.wait(); }
    return nullptr;
  });
  Signal::listen("mergeSwap", [&](void*, void*, void*) -> void* {
    swapped.count_down(); return nullptr;
  });
  auto commit = std::async(std::launch::async, [&] {
    return helper.deleteById("a", UpdateMessage::COMMIT);
  });
  application.wait();
  releaseMerge.count_down();
  swapped.wait();
  releaseApplication.count_down();
  EXPECT_TRUE(commit.get().success);
  merge.get();
  writer->updateGraph->wait_for_all();
  EXPECT_EQ(1, writer->snapshots.readers.getReader()->liveDocs());
  EXPECT_EQ(0, writer->stats(false).retainedDeleteBytes);
  auto view = writer->snapshots.readers.getReader()->view("items_nested.parts_nested");
  EXPECT_EQ(2, view->maxDoc()); EXPECT_EQ(1, view->liveDocs());
  EXPECT_EQ(2, pinned->view("items_nested.parts_nested")->liveDocs());
  auto req = test::localReq(helper.getSearchEngine());
  req->collection("late_merge_delete").topDocs().exprQuery("items_nested.parts_nested.tag_s:b").countLimit().limit(0);
  req->execute(1); ASSERT_OK(req); EXPECT_EQ(1, req->getMatchCount());
  writer->mergeSegments();
  EXPECT_EQ(1, writer->snapshots.readers.getReader()->view("items_nested.parts_nested")->maxDoc());
  test::expectValidInventory(writer->dir, *test::readDurableIndexInfo(writer->dir));
}

namespace {

void lateApplicationAcrossTwoMerges(bool carryWhileMerging) {
  LuxirNode node;
  test::CollectionHelper helper(node, "main");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  ASSERT_TRUE(helper.index(test::flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto* source = writer->segInfos.begin()->second.get();
  auto sourceId = source->segId;
  ASSERT_TRUE(helper.index(test::flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({test::flatdoc("id", "c"), test::flatdoc("id", "d")},
                              UpdateMessage::COMMIT).success);
  std::latch diff(1), releaseMerge(1), application(1), releaseApplication(1);
  std::latch secondStarted(1), releaseSecond(1), secondSwapped(1), releaseOutputApplication(1);
  uint64_t firstOutput = 0, secondOutput = 0;
  std::future<test::IndexResult> merge, commit;
  auto cleanup = scope_guard([&] {
    for (auto* gate : {&releaseMerge, &releaseApplication, &releaseSecond, &releaseOutputApplication}) {
      if (!gate->try_wait()) gate->count_down();
    }
    if (commit.valid()) commit.wait();
    if (merge.valid()) merge.wait();
    writer->updateGraph->wait_for_all();
    for (auto hook : {"mergeLiveDocsDiff", "deleteAppliedToSegment", "mergeStart", "mergeSwap"}) {
      Signal::unlisten(hook);
    }
  });
  Signal::listen("mergeLiveDocsDiff", [&](void* seg, void*, void*) -> void* {
    if (firstOutput == 0) {
      firstOutput = ((SegInfo*)seg)->segId;
      diff.count_down(); releaseMerge.wait();
    }
    return nullptr;
  });
  Signal::listen("deleteAppliedToSegment", [&](void* id, void*, void*) -> void* {
    if ((uint64_t)id == sourceId) {
      application.count_down(); releaseApplication.wait();
    }
    // Keep M1's queued publication from consuming O's carry before M2 copies it.
    if (carryWhileMerging && (uint64_t)id == firstOutput) releaseOutputApplication.wait();
    return nullptr;
  });
  Signal::listen("mergeStart", [&](void* level, void*, void*) -> void* {
    if ((int64_t)level == 1) {
      secondStarted.count_down();
      if (carryWhileMerging) releaseSecond.wait();
    }
    return nullptr;
  });
  Signal::listen("mergeSwap", [&](void* id, void*, void*) -> void* {
    if ((uint64_t)id != firstOutput) {
      secondOutput = (uint64_t)id;
      secondSwapped.count_down();
    }
    return nullptr;
  });
  merge = std::async(std::launch::async, [&] {
    test::CollectionHelper::UpdateBuilder request;
    request.commit(false, 2);
    return helper.submit(request);
  });
  diff.wait();
  // The force merge has selected the two smallest segments. Set the factor
  // while it is outstanding so its output chains with the two-doc segment.
  writer->setMergeFactor(2);
  commit = std::async(std::launch::async, [&] {
    return helper.deleteById("a", UpdateMessage::COMMIT);
  });
  application.wait();
  releaseMerge.count_down();
  if (carryWhileMerging) {
    secondStarted.wait();
    auto* output = writer->segInfos.at(firstOutput).get();
    releaseApplication.count_down();
    EXPECT_TRUE(commit.get().success);
    EXPECT_TRUE(output->merging);
    EXPECT_FALSE(output->personalDeletes.empty());
    releaseSecond.count_down();
    secondSwapped.wait();
    releaseOutputApplication.count_down();
  } else {
    secondSwapped.wait();
    EXPECT_EQ(secondOutput, source->mergedIntoSegId);
    releaseApplication.count_down();
    EXPECT_TRUE(commit.get().success);
  }
  EXPECT_TRUE(merge.get().success);
  writer->updateGraph->wait_for_all();
  helper.commit();
  EXPECT_EQ(3, writer->snapshots.readers.getReader()->liveDocs());
  auto* req = test::LocalReq::create(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id"}).limit(-1);
  req->execute();
  EXPECT_FALSE(test::containsDoc(req->getDocs(), test::flatdoc("id", "a")));
  req->done();
  EXPECT_EQ(0, writer->stats(false).retainedDeleteBytes);
  test::expectValidInventory(writer->dir, *test::readDurableIndexInfo(writer->dir));
}

} // namespace

TEST_F(IndexWriterTest, lateApplicationFollowsTwoMergeSwaps) {
  lateApplicationAcrossTwoMerges(false);
}

TEST_F(IndexWriterTest, lateApplicationCarriesOntoMergingOutput) {
  lateApplicationAcrossTwoMerges(true);
}

TEST_F(IndexWriterTest, mergeRetriesLiveDocsDiffBeforeSwap) {
  test::CollectionHelper helper("merge_diff_retry");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  for (auto ids : {std::vector<std::string>{"a", "b"}, std::vector<std::string>{"keep"}}) {
    test::CollectionHelper::UpdateBuilder input;
    for (const auto& id : ids) {
      auto json = "{\"id\":\"" + id + "\",\"items_nested\":{\"parts_nested\":{\"tag_s\":\"live\"}}}";
      input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
    }
    input.commit(); ASSERT_TRUE(helper.submit(input).success);
  }
  auto pinned = writer->snapshots.readers.getReader();
  auto countParts = [&](std::shared_ptr<IndexReader> reader = {}) {
    auto req = test::localReq(helper.getSearchEngine());
    req->collection("merge_diff_retry").topDocs().exprQuery("items_nested.parts_nested.tag_s:live").countLimit().limit(0);
    req->topDocs("rows").allQuery().countLimit().limit(0).rawOp().domain.emplace().to = "items_nested.parts_nested";
    if (reader) req->execute(std::move(reader), false); else req->execute(1);
    EXPECT_OK(req);
    EXPECT_EQ(req->getMatchCount(), req->getMatchCount("rows"));
    return req->getMatchCount();
  };
  EXPECT_EQ(3, countParts());
  std::latch diff(1), release(1), retry(1), releaseRetry(1);
  std::atomic<int> attempts = 0;
  Signal::listen("mergeLiveDocsDiff", [&](void*, void*, void*) -> void* {
    int attempt = attempts++;
    if (attempt == 0) { diff.count_down(); release.wait(); }
    if (attempt == 1) { retry.count_down(); releaseRetry.wait(); }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("mergeLiveDocsDiff"); });
  auto merge = std::async(std::launch::async, [&] { writer->mergeSegments(); });
  diff.wait();
  EXPECT_TRUE(helper.deleteById("a", UpdateMessage::COMMIT).success);
  EXPECT_EQ(2, countParts());
  release.count_down();
  retry.wait();
  EXPECT_TRUE(helper.deleteById("b", UpdateMessage::COMMIT).success);
  EXPECT_TRUE(helper.deleteById("keep", UpdateMessage::COMMIT).success);
  EXPECT_EQ(0, countParts());
  EXPECT_EQ(0, writer->stats(false).retainedDeleteBytes);
  releaseRetry.count_down();
  merge.get();
  writer->updateGraph->wait_for_all();
  EXPECT_EQ(3, attempts.load());
  EXPECT_EQ(0, writer->snapshots.readers.getReader()->liveDocs());
  EXPECT_TRUE(writer->segInfos.empty());
  EXPECT_EQ(0, countParts());
  EXPECT_EQ(3, countParts(pinned));
  test::expectValidInventory(writer->dir, *test::readDurableIndexInfo(writer->dir));
}

TEST_F(IndexWriterTest, failureAfterEmptySwapKeepsRetiredSourcesRetargeted) {
  test::CollectionHelper helper("empty_swap");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  for (auto id : {"a", "b"}) ASSERT_TRUE(helper.index(test::flatdoc("id", id), UpdateMessage::COMMIT).success);
  writer->updateGraph->wait_for_all();
  // Retain the retired records so the rollback decision is observable even
  // if the release worker would otherwise have destroyed them.
  std::vector<SegInfo*> pinned;
  for (auto& [id, source] : writer->segInfos) {
    ++source->preparationPins;
    pinned.push_back(source.get());
  }
  auto unpin = scope_guard([&] {
    for (auto* source : pinned) --source->preparationPins;
  });
  std::promise<void> started, resume;
  auto release = resume.get_future();
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
    started.set_value();
    release.wait();
    return nullptr;
  });
  Signal::listen("mergeSwap", [](void*, void*, void*) -> void* { throw std::runtime_error("after empty swap"); });
  ExpectLog quiet("after empty swap");
  auto merge = std::async(std::launch::async, [&] {
    test::CollectionHelper::UpdateBuilder request;
    return helper.submit(request.commit(true, 1));
  });
  {
    auto unblock = scope_guard([&] { resume.set_value(); });
    EXPECT_EQ(std::future_status::ready, started.get_future().wait_for(std::chrono::seconds(10)));
    EXPECT_TRUE(helper.deleteByIds({"a", "b"}, UpdateMessage::COMMIT).success);
  }
  EXPECT_FALSE(merge.get().success);
  writer->updateGraph->wait_for_all();
  Signal::unlisten("mergeSwap");
  Signal::unlisten("mergeStart");
  auto failure = writer->testLastMergeFailure();
  ASSERT_TRUE(failure);
  EXPECT_FALSE(failure->outputPublished);
  for (auto* source : pinned) EXPECT_EQ(failure->outputSegId, source->mergedIntoSegId);
  EXPECT_TRUE(segmentPrefixAbsent(writer->dir, failure->outputSegId, 1));
  EXPECT_TRUE(test::readDurableIndexInfo(writer->dir)->segments.empty());
}

TEST_F(IndexWriterTest, failedMergeLiveDocsDiffPreservesSources) {
  LuxirConfig config;
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config);
  test::CollectionHelper helper(node, "merge_diff_failure");
  auto writer = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(test::flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(test::flatdoc("id", "keep"), UpdateMessage::COMMIT).success);
  std::latch started(1), release(1);
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
    started.count_down(); release.wait(); return nullptr;
  });
  auto merge = std::async(std::launch::async, [&] { writer->mergeSegments(); });
  started.wait();
  auto outputId = writer->lastSegId.load();
  EXPECT_TRUE(helper.deleteById("a", UpdateMessage::COMMIT).success);
  {
    auto fault = failFileCreation(writer->dir,
        Postings::getLiveDocsFileName(Postings::segmentKey(outputId, 1), 1, 1));
    ExpectLog quiet("Merge failed and was contained");
    release.count_down();
    merge.get();
    writer->updateGraph->wait_for_all();
  }
  EXPECT_TRUE(segmentPrefixAbsent(writer->dir, outputId, 1));
  EXPECT_EQ(1, writer->snapshots.readers.getReader()->liveDocs());
  for (auto& [id, seg] : writer->segInfos) {
    EXPECT_FALSE(seg->merging);
    EXPECT_EQ(-1, seg->mergeDiffLiveGen);
  }
  Signal::unlisten("mergeStart");
  writer->mergeSegments();
  EXPECT_EQ(1, writer->snapshots.readers.getReader()->liveDocs());
  test::expectValidInventory(writer->dir, *test::readDurableIndexInfo(writer->dir));
}

TEST_F(IndexWriterTest, automaticMergePublishesDuringClose) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  writer.setMergeFactor(2);
  addDoc(writer);
  writer.commit();
  std::latch started(1), release(1);
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
    started.count_down();
    release.wait();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("mergeStart"); });
  addDoc(writer);
  // A synchronous commit may execute the paused merge on its waiting thread.
  auto commit = std::async(std::launch::async, [&] { writer.commit(); });
  started.wait();
  std::thread close([&] { writer.close(); });
  while (!writer.isClosed()) std::this_thread::yield();
  release.count_down();
  commit.get();
  close.join();
  IndexReader reader(dir);
  EXPECT_EQ(2, reader.liveDocs());
  EXPECT_EQ(1u, reader.segments().size());
}

TEST_F(IndexWriterTest, retiresOldLiveDocsWithoutMerging) {
  test::CollectionHelper helper("live_docs_retirement");
  auto writer = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({test::flatdoc("id", "a"), test::flatdoc("id", "b"),
                               test::flatdoc("id", "c"), test::flatdoc("id", "keep")},
                              UpdateMessage::COMMIT).success);
  auto held = writer->snapshots.readers.getReader();
  for (auto id : {"a", "b", "c"}) {
    ASSERT_TRUE(helper.deleteById(id, UpdateMessage::COMMIT).success);
    std::vector<Directory::FileInfo> files;
    writer->dir.listFiles(files);
    EXPECT_EQ(1, std::ranges::count_if(files, [](const auto& f) { return f.name.find("__L") != std::string::npos; }));
    test::expectValidInventory(writer->dir, *test::readDurableIndexInfo(writer->dir));
  }
  EXPECT_EQ(4, held->liveDocs());
  EXPECT_EQ(1, writer->snapshots.readers.getReader()->liveDocs());
}

TEST_F(IndexWriterTest, schemaPublicationDoesNotWaitForSegmentUnlinks) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  addDoc(writer);
  std::latch entered(1), release(1);
  std::atomic<bool> paused = false;
  Signal::listen("segmentRetirement", [&](void*, void*, void*) -> void* {
    if (!paused.exchange(true)) { entered.count_down(); release.wait(); }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("segmentRetirement"); });
  auto commit = std::async(std::launch::async, [&] { writer.commit(); });
  entered.wait();
  auto schema = std::async(std::launch::async, [&] { writer.setSchema(Schema::createDefaultSchema()); });
  EXPECT_EQ(std::future_status::ready, schema.wait_for(std::chrono::seconds(2)));
  release.count_down();
  commit.get();
  schema.get();
}

TEST_F(IndexWriterTest, readerRetriesAnyFailureOnlyWhenPublicationChanges) {
  for (bool change : {false, true}) {
    RAMDir dir;
    CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
    IndexWriter writer(writerSnapshots);
    {
      // The reader lags, so the next search reopens.
      auto failing = failPublicationOpens();
      writer.setSchema(Schema::createDefaultSchema());
    }
    bool first = true;
    Signal::listen("indexReaderOpening", [&](void*, void*, void*) -> void* {
      if (std::exchange(first, false)) {
        // Publish without a reader while this open holds the reader lock.
        if (change) {
          auto failing = failPublicationOpens();
          writer.setSchema(Schema::createDefaultSchema());
        }
        throw std::runtime_error("injected reader failure");
      }
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("indexReaderOpening"); });
    if (change) {
      auto reader = writer.snapshots.readers.getReader();
      EXPECT_EQ(reader->schema(), writer.getSchema());
    } else {
      EXPECT_THROW(writer.snapshots.readers.getReader(), std::runtime_error);
    }
  }
}

TEST_F(IndexWriterTest, storageLimitDiscardsPartialOutputBeforeRecovery) {
  LuxirConfig config; config.store.ram_limit_mb = 2;
  LuxirNode node(config);
  test::CollectionHelper h(node, "main");
  SchemaBuilder builder;
  auto& field = builder.field("payload");
  field.type = api::FieldDef::FieldClass::STRING;
  field.index = api::FieldDef::IndexMode::NONE; field.column = false; field.stored = true;
  h.collection().setSchema(builder.build(h.collection().getSchema().get()));
  auto dir = h.collection().getShard()->getDirectory();
  Directory::FileCreateOptions options;
  options.expectedSize = 2 * 1024 * 1024 - node.storageBytes() - 128 * 1024;
  auto pressure = dir->createFile("pressure", options);
  std::string payload(512 * 1024, 'a');
  std::mt19937 random(7);
  for (auto& c : payload) c = (char)(' ' + random() % 95);
  // The staged chunk is charged to indexing RAM until the flush appends it
  // to file 0, where it exceeds the RAM directory's storage limit.
  auto result = h.index(test::flatdoc("id", "large", "payload", payload), UpdateMessage::COMMIT);
  EXPECT_FALSE(result.success);
  EXPECT_EQ(ErrorKind::RESOURCE_EXHAUSTED, result.error_kind);
  EXPECT_EQ("storage_memory_limit", result.error_code);
  EXPECT_TRUE(result.errors.empty());
  pressure.reset();
  ASSERT_TRUE(h.index(test::flatdoc("id", "small", "payload", "small"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(1, h.collection().getReaderManager().getReader()->liveDocs());
}

TEST_F(IndexWriterTest, shadowFrontierWaitsForCompletedHandlers) {
  using namespace luxir::test;
  class HeldUpdate : public ProtoUpdateMessage {
  public:
    std::latch entered{1}, release{1}, finished{1};
    using ProtoUpdateMessage::ProtoUpdateMessage;
    void handle(IndexWriter& writer) override {
      entered.count_down();
      release.wait();
      ProtoUpdateMessage::handle(writer);
      finished.count_down();
    }
    void done(IndexWriter&) override {}
  };
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  auto first = helper.index(flatdoc("id", "first"));
  EXPECT_EQ(first.updateVersion, iw->stats(false, false).completedUpdateVersion);
  EXPECT_EQ(first.updateVersion, iw->stats(false, false).minInverterDocVersion);
  CollectionHelper::UpdateBuilder request;
  request.add(flatdoc("id", "held"));
  HeldUpdate held(&request.finish());
  auto cleanup = scope_guard([&] {
    if (!held.release.try_wait()) held.release.count_down();
    iw->updateGraph->wait_for_all();
  });
  ASSERT_TRUE(iw->submitUpdate(&held));
  held.entered.wait();
  CollectionHelper::UpdateBuilder laterRequest;
  laterRequest.add(flatdoc("id", "later"));
  HeldUpdate later(&laterRequest.finish());
  later.release.count_down();
  ASSERT_TRUE(iw->submitUpdate(&later));
  later.finished.wait();
  EXPECT_GT(held.updateVersion, first.updateVersion);
  EXPECT_EQ(first.updateVersion, iw->stats(false, false).completedUpdateVersion);
  held.release.count_down();
  iw->updateGraph->wait_for_all();
  EXPECT_EQ(later.updateVersion, iw->stats(false, false).completedUpdateVersion);
  helper.commit();
  auto stats = iw->stats(false, false);
  EXPECT_GT(stats.completedUpdateVersion, held.updateVersion);
  EXPECT_EQ(UINT64_MAX, stats.minInverterDocVersion);
  EXPECT_EQ(0, stats.frontierHeldDeleteBytes);
}

// A batch stuck in indexing, on a slow disk write say, delays no other reply.
// A commit still waits for it, and covers the batches replied to before.
TEST_F(IndexWriterTest, slowUpdateDoesNotDelayLaterReplies) {
  using namespace luxir::test;
  class HeldUpdate final : public ProtoUpdateMessage {
  public:
    std::latch release{1};
    std::promise<void> completed;
    using ProtoUpdateMessage::ProtoUpdateMessage;
    void handle(IndexWriter& iw) override {
      release.wait();
      ProtoUpdateMessage::handle(iw);
    }
    void done(IndexWriter&) override { completed.set_value(); }
  };
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  CollectionHelper::UpdateBuilder slowRequest, laterRequest;
  slowRequest.add(flatdoc("id", "slow"));
  laterRequest.add(flatdoc("id", "later"));
  HeldUpdate slow(&slowRequest.finish()), later(&laterRequest.finish());
  later.release.count_down();
  TimedCommitMessage commit;
  auto cleanup = scope_guard([&] {
    if (!slow.release.try_wait()) slow.release.count_down();
    iw->updateGraph->wait_for_all();
  });
  ASSERT_TRUE(iw->submitUpdate(&slow));
  ASSERT_TRUE(iw->submitUpdate(&later));
  ASSERT_EQ(std::future_status::ready, later.completed.get_future().wait_for(5s));
  ASSERT_TRUE(iw->submitUpdate(&commit));
  EXPECT_FALSE(commit.waitFor(100ms));
  slow.release.count_down();
  ASSERT_TRUE(commit.waitFor(5s));
  ASSERT_FALSE(commit.result.errored());
  EXPECT_EQ((std::multiset<std::string>{"later", "slow"}), publishedIds(helper));
}

TEST_F(IndexWriterTest, mergeLevelsBreakAtExactPowersOfMergeFactor) {
  for (int32_t factor = 2; factor <= 32; factor++) {
    LogMergePolicy policy(factor);
    EXPECT_EQ(0, policy.levelForRows(0));
    int32_t level = 0;
    for (int64_t bound = factor; bound <= INT32_MAX; bound *= factor) {
      level++;
      EXPECT_EQ(level - 1, policy.levelForRows((int32_t)bound - 1)) << "factor=" << factor;
      EXPECT_EQ(level, policy.levelForRows((int32_t)bound)) << "factor=" << factor;
    }
    EXPECT_EQ(level, policy.levelForRows(INT32_MAX)) << "factor=" << factor;
  }
  LogMergePolicy floor(0);
  EXPECT_EQ(2, floor.mergeFactor);
  EXPECT_EQ(1, floor.levelForRows(2));
}

TEST_F(IndexWriterTest, rootLevelSequenceAndMergeSizeArithmetic) {
  LogMergePolicy policy(10);
  const std::pair<int32_t, int32_t> sequence[] = {
      {0, 0}, {1, 0}, {9, 0}, {10, 1}, {99, 1}, {100, 2}, {999, 2}, {1000, 3}, {INT32_MAX, 9}};
  for (auto [rows, level] : sequence) {
    SegInfo segment(1, 1, rows);
    EXPECT_EQ(level, policy.level(MergeSegment{.maxDoc = segment.maxDoc, .liveDocs = segment.liveDocs,
                                                .rows = segment.mergeRows}));
    EXPECT_EQ(rows, segment.estimatedLiveMergeRows());
  }
  SegInfo nested(1, 1, PostingsReader::MAX_SEGMENT_DOCS / 2);
  nested.mergeRows = PostingsReader::MAX_SEGMENT_DOCS;
  nested.liveDocs = nested.maxDoc - 1;
  EXPECT_EQ(PostingsReader::MAX_SEGMENT_DOCS - 3, nested.estimatedLiveMergeRows());
  EXPECT_EQ(9, policy.level(MergeSegment{.maxDoc = nested.maxDoc, .liveDocs = nested.liveDocs,
                                          .rows = nested.mergeRows}));
}

TEST_F(IndexWriterTest, failedCommitDoesNotPinMergedAwaySegments) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  writer.setMergeFactor(2);
  addDoc(writer);
  Signal::listen("commitDataSync", [](void*, void*, void*) -> void* {
    throw std::runtime_error("injected I/O failure");
  });
  EXPECT_THROW(writer.commit(), std::runtime_error);
  Signal::unlisten("commitDataSync");
  ASSERT_EQ(1u, writer.segInfos.size());
  auto failedSegId = writer.segInfos.begin()->first;
  auto failedCreatorEpoch = writer.segInfos.begin()->second->creatorEpoch;

  // A second flushed segment merges with the never-published one before any
  // commit succeeds; the merge's own commit then publishes the output.
  addDoc(writer, true);
  writer.updateGraph->wait_for_all();
  writer.commit();
  ASSERT_EQ(1u, writer.segInfos.size());
  EXPECT_NE(failedSegId, writer.segInfos.begin()->first);
  EXPECT_EQ(2, writer.snapshots.readers.getReader()->liveDocs());
  EXPECT_TRUE(writer.segmentsToDelete.empty());
  std::vector<Directory::FileInfo> files;
  dir.listFiles(files);
  auto prefix = Postings::getIndexFileNamePrefix(failedSegId, failedCreatorEpoch);
  EXPECT_FALSE(std::ranges::any_of(files, [&](const auto& file) { return file.name.starts_with(prefix); }));
}

TEST_F(IndexWriterTest, fenceDuringNoCommitKeepsException) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  ProbeUpdate update;
  IndexWriter writer(writerSnapshots);
  update.body = [&] { writer.fail("test fence during admitted update"); };
  ASSERT_TRUE(completes(update, writer));
  writer.testDrain();
  EXPECT_EQ(1, update.completions.load());
  auto* error = update.result.getError();
  ASSERT_TRUE(error);
  EXPECT_EQ("writer_closed", error->info.code);
  ASSERT_TRUE(error->eptr);
  EXPECT_THROW(std::rethrow_exception(error->eptr), IndexWriterClosedError);
}

TEST_F(IndexWriterTest, nonStandardHandlerExceptionCompletesMessage) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  ProbeUpdate update;
  update.commit = UpdateMessage::COMMIT;
  update.body = [] { throw 42; };
  ASSERT_TRUE(completes(update, writer));
  EXPECT_TRUE(update.result.errored());
  addDoc(writer);
  writer.commit();
  EXPECT_EQ(1, writer.snapshots.readers.getReader()->liveDocs());
}

TEST_F(IndexWriterTest, nonStandardCommitExceptionCompletesCommit) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  addDoc(writer);
  Signal::listen("commitDataSync", [](void*, void*, void*) -> void* { throw 42; });
  auto unlisten = scope_guard([] { Signal::unlisten("commitDataSync"); });
  ProbeUpdate commit;
  commit.commit = UpdateMessage::COMMIT;
  ASSERT_TRUE(completes(commit, writer));
  EXPECT_TRUE(commit.result.errored());
  Signal::unlisten("commitDataSync");
  writer.commit();
  EXPECT_EQ(1, writer.snapshots.readers.getReader()->liveDocs());
}

TEST_F(IndexWriterTest, emptyFlushLeavesNoState) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  writer.releaseInverter(writer.obtainInverter(), true);
  writer.updateGraph->wait_for_all();
  EXPECT_TRUE(writer.testIsEmpty());
  EXPECT_TRUE(writer.commit().has_value());
  EXPECT_TRUE(writer.testIsEmpty());
}

TEST_F(IndexWriterTest, forceMergeOfEmptyOrClosedWriterCompletes) {
  RAMDir dir;
  CommitSnapshotRegistry writerSnapshots(test::reserveIncarnation(dir));
  IndexWriter writer(writerSnapshots);
  writer.mergeSegments();
  EXPECT_TRUE(writer.testIsEmpty());
  addDoc(writer);
  writer.mergeSegments();
  EXPECT_EQ(1u, writer.segInfos.size());
  writer.close();
  writer.mergeSegments();
  EXPECT_EQ(1u, writer.segInfos.size());
  EXPECT_FALSE(writer.testMergeRunning());
}

TEST_F(IndexWriterTest, deleteOnlyBufferDoesNotPinDocumentFrontier) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "hot"), UpdateMessage::COMMIT).success);
  auto& deletes = iw->obtainInverter(0);
  deletes.deleteId("held", 1);
  iw->perInverterRamBytes = 1;
  ASSERT_TRUE(helper.index(flatdoc("id", "hot"), UpdateMessage::NO_COMMIT).success);
  iw->updateGraph->wait_for_all();
  EXPECT_EQ(UINT64_MAX, iw->stats(false, false).minInverterDocVersion);
  runDeletePass(*iw);
  EXPECT_TRUE(iw->pendingDeletes.empty());
  EXPECT_EQ(0, node.getIndexRamBudget().retainedDeleteBytesCount());
  iw->releaseInverter(deletes);
}

// A pass takes every packet it may retire at capture.
TEST_F(IndexWriterTest, deletePassTakesEveryRetirablePacket) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b"), flatdoc("id", "c"),
                              flatdoc("id", "keep")}, UpdateMessage::COMMIT).success);
  holdDeletePasses(node);
  iw->perInverterRamBytes = 1;
  for (auto id : {"a", "b", "c"}) ASSERT_TRUE(helper.deleteById(id).success);
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(3, iw->pendingDeletes.size());
  runDeletePass(*iw);
  auto stats = iw->stats(false, false);
  EXPECT_EQ(1, stats.deletePassCount);
  EXPECT_EQ(3, stats.deletePassFacts);
  EXPECT_EQ(stats.deletePassFacts, stats.deletePassNewFacts);
  EXPECT_EQ(3, stats.deletePassProbes);
  EXPECT_EQ(3, stats.deletePassMaxProbes);
  EXPECT_EQ(0, stats.retainedDeleteBytes);
  helper.commit();
  EXPECT_EQ(1, iw->snapshots.readers.getReader()->liveDocs());
}

// Commits record their phase split, and each delete id offered to a segment is
// accounted for once: clipped, unindexed, filtered or probed.
TEST_F(IndexWriterTest, commitPhasesAndDeleteLookups) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b"), flatdoc("id", "c"),
                              flatdoc("id", "keep")}, UpdateMessage::COMMIT).success);
  auto before = iw->stats(false, false);
  ASSERT_TRUE(helper.deleteByIds({"a", "b", "zzz"}, UpdateMessage::COMMIT).success);
  auto stats = iw->stats(false, false);
  EXPECT_GT(stats.commitPhases.commits, before.commitPhases.commits);
  EXPECT_GT(stats.commitPhases.maxNanos, 0u);
  const auto& lookups = stats.deleteLookups;
  EXPECT_EQ(lookups.offered, lookups.clipped + lookups.unindexed + lookups.filtered + lookups.probed);
  EXPECT_LE(lookups.found, lookups.probed);
  EXPECT_GE(lookups.found - before.deleteLookups.found, 2u);
  // "zzz" sorts past the segment's last id.
  EXPECT_GE(lookups.clipped - before.deleteLookups.clipped, 1u);
  EXPECT_GT(stats.indexLock.holds.count, 0u);
  EXPECT_LE(stats.lockedSegmentOpens, stats.segmentOpens);
  EXPECT_EQ(2, iw->snapshots.readers.getReader()->liveDocs());
}

// A merge selection that stalls under the index lock, as a cold reader open
// there does, shows as a long hold attributed to merge selection.
TEST_F(IndexWriterTest, slowMergeSelectionShowsAsLongIndexLockHold) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(2);
  auto stalled = std::make_shared<std::atomic<bool>>(false);
  Signal::listen("mergePolicyCall", [writer = iw.get(), stalled](void* owner, void*, void*) -> void* {
    if (owner == writer && !stalled->exchange(true)) std::this_thread::sleep_for(std::chrono::milliseconds(150));
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("mergePolicyCall"); });
  for (auto id : {"a", "b", "c"}) ASSERT_TRUE(helper.index(flatdoc("id", id), UpdateMessage::COMMIT).success);
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (iw->stats(false, false).indexLock.holds.longCount == 0 && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  auto stats = iw->stats(false, false);
  EXPECT_TRUE(stalled->load());
  EXPECT_GE(stats.indexLock.holds.longCount, 1u);
  EXPECT_GE(stats.indexLock.holds.maxNanos, TimedMutex::LONG_NANOS);
  EXPECT_EQ(std::string_view("merge_selection"), std::string_view(stats.indexLock.maxHoldSite));
}

TEST_F(IndexWriterTest, pinningFlushRequiresRetainedBytesToCoverVictim) {
  using namespace luxir::test;
  for (bool small : {false, true}) {
    LuxirNode node;
    CollectionHelper helper(node);
    auto iw = helper.getIndexWriter();
    auto first = helper.index(flatdoc("id", "old"));
    auto& old = iw->obtainInverter(first.updateVersion);
    auto later = helper.index(flatdoc("id", "young"));
    auto& young = iw->obtainInverter(later.updateVersion);
    young.pool.alloc(1 << 20);
    if (!small) old.pool.alloc(1 << 20);
    auto& packet = iw->obtainInverter(later.updateVersion);
    for (int i = 0; i < 256; i++) packet.deleteId(std::string(100, 'x') + std::to_string(i), later.updateVersion);
    iw->releaseInverter(packet, true);
    iw->updateGraph->wait_for_all();
    iw->releaseInverter(old);
    iw->releaseInverter(young);
    iw->updateGraph->wait_for_all();
    auto stats = iw->stats(false, false);
    EXPECT_EQ(small ? 1 : 0, stats.pinningInverterFlushes);
    EXPECT_EQ(small ? 0 : stats.retainedDeleteBytes, stats.pendingHeldDeleteBytes);
  }
}

// A failed commit's liveDocs generation leaves the sync list once a pass
// supersedes it, so the pass reclaims it and the next commit syncs only the
// current one.
TEST_F(IndexWriterTest, deletePassReclaimsFailedCommitLiveDocs) {
  using namespace luxir::test;
  LuxirConfig config;
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config);
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b"), flatdoc("id", "keep")},
                              UpdateMessage::COMMIT).success);
  holdDeletePasses(node);
  auto& seg = *iw->segInfos.begin()->second;
  auto failed = Postings::getLiveDocsFileName(Postings::segmentKey(seg.segId, 1), 1, 1);
  {
    Signal::listen("commitDataSync", [](void*, void*, void*) -> void* {
      throw std::runtime_error("injected commit failure");
    });
    auto unlisten = scope_guard([] { Signal::unlisten("commitDataSync"); });
    ExpectLog quiet("injected commit failure");
    EXPECT_FALSE(helper.deleteById("a", UpdateMessage::COMMIT).success);
  }
  ASSERT_NE(nullptr, iw->dir.openFile(failed));
  iw->perInverterRamBytes = 1;
  ASSERT_TRUE(helper.deleteById("b").success);
  iw->updateGraph->wait_for_all();
  runDeletePass(*iw);
  EXPECT_EQ(nullptr, iw->dir.openFile(failed));
  EXPECT_EQ(1, seg.unsyncedFiles.size());
  helper.commit(); // CheckedDirectory rejects syncing a generation already reclaimed.
  EXPECT_EQ((std::multiset<std::string>{"keep"}), publishedIds(helper));
}

TEST_F(IndexWriterTest, deletePassRetiresWithoutPublishing) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "dup"), flatdoc("id", "dup"), flatdoc("id", "keep")},
                             UpdateMessage::COMMIT).success);
  auto published = iw->snapshots.readers.getReader();
  auto generation = readDurableIndexInfo(iw->dir)->index_gen;
  enableDeletePasses(node, *iw);
  for (int i = 0; i < 8; i++) {
    ASSERT_TRUE(helper.index(flatdoc("id", "dup"), UpdateMessage::NO_COMMIT).success);
    iw->updateGraph->wait_for_all();
  }
  iw->updateGraph->wait_for_all();
  auto stats = iw->stats(false, false);
  EXPECT_GT(stats.deletePassCount, 0);
  EXPECT_GT(stats.deletePassNanos, 0);
  EXPECT_LE(stats.deletePassMaxNanos, stats.deletePassNanos);
  EXPECT_GT(stats.deletePassRetiredBytes, stats.retainedDeleteBytes);
  EXPECT_GT(stats.deletePassProbes, 0);
  EXPECT_EQ(generation, readDurableIndexInfo(iw->dir)->index_gen);
  EXPECT_EQ(published, iw->snapshots.readers.getReader());
  EXPECT_TRUE(published->segments()[0].liveDocs()->bitset().get(1));
  helper.commit();
  EXPECT_EQ(2, iw->snapshots.readers.getReader()->liveDocs());
  expectValidInventory(iw->dir, *readDurableIndexInfo(iw->dir));
}

TEST_F(IndexWriterTest, deletePassRemovesEmptySegmentsWithoutPublishing) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "hot"), UpdateMessage::COMMIT).success);
  auto published = iw->snapshots.readers.getReader();
  auto committed = readDurableIndexInfo(iw->dir);
  enableDeletePasses(node, *iw);
  for (int i = 0; i < 20; i++) {
    ASSERT_TRUE(helper.index(flatdoc("id", "hot"), UpdateMessage::NO_COMMIT).success);
    iw->updateGraph->wait_for_all();
    EXPECT_EQ(1, iw->stats(false, false).segments);
  }
  EXPECT_EQ(published, iw->snapshots.readers.getReader());
  EXPECT_EQ(1, published->liveDocs());
  expectValidInventory(iw->dir, *committed);
  helper.commit();
  EXPECT_EQ(1, iw->snapshots.readers.getReader()->liveDocs());
  expectValidInventory(iw->dir, *readDurableIndexInfo(iw->dir));
}

TEST_F(IndexWriterTest, deletePassIsLostOnReopen) {
  using namespace luxir::test;
  std::shared_ptr<Directory> dir;
  std::string orphan;
  {
    LuxirNode node;
    CollectionHelper helper(node);
    auto iw = helper.getIndexWriter();
    dir = helper.collection().getShard()->getDirectory();
    ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
    enableDeletePasses(node, *iw);
    ASSERT_TRUE(helper.deleteById("a").success);
    iw->updateGraph->wait_for_all();
    ASSERT_TRUE(iw->pendingDeletes.empty());
    auto& seg = *iw->segInfos.begin()->second;
    orphan = Postings::getLiveDocsFileName(Postings::segmentKey(seg.segId, 1), seg.liveGen, 1);
    EXPECT_NE(nullptr, dir->openFile(orphan));
  }
  CommitSnapshotRegistry snapshots(*dir);
  IndexWriter reopened(snapshots);
  EXPECT_EQ(2, reopened.snapshots.readers.getReader()->liveDocs());
  EXPECT_EQ(nullptr, dir->openFile(orphan));
  expectValidInventory(*dir, *readDurableIndexInfo(*dir));
}

TEST_F(IndexWriterTest, deletePassReclaimsUnpublishedLiveDocs) {
  using namespace luxir::test;
  LuxirConfig config;
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config);
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "dup"), flatdoc("id", "dup"), flatdoc("id", "a"),
      flatdoc("id", "b"), flatdoc("id", "c"), flatdoc("id", "d"), flatdoc("id", "keep")}, UpdateMessage::COMMIT).success);
  auto& seg = *iw->segInfos.begin()->second;
  auto prefix = seg.name() + "__L";
  enableDeletePasses(node, *iw);
  for (auto id : {"a", "b", "c", "d"}) {
    ASSERT_TRUE(helper.deleteById(id).success);
    iw->updateGraph->wait_for_all();
    std::vector<Directory::FileInfo> files;
    iw->dir.listFiles(files);
    EXPECT_EQ(2, std::ranges::count_if(files, [&](const auto& file) { return file.name.starts_with(prefix); }));
    EXPECT_EQ(1, seg.unsyncedFiles.size());
  }
  helper.commit(); // CheckedDirectory rejects syncing a generation already reclaimed.
  EXPECT_EQ(2, iw->snapshots.readers.getReader()->liveDocs());
  expectValidInventory(iw->dir, *readDurableIndexInfo(iw->dir));
}

// A failed pass keeps its packets and retries on a backoff, with no further
// traffic or commit.
TEST_F(IndexWriterTest, failedDeletePassRetriesWithoutCommit) {
  using namespace luxir::test;
  LuxirConfig config;
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config);
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "keep")}, UpdateMessage::COMMIT).success);
  auto& seg = *iw->segInfos.begin()->second;
  auto key = Postings::segmentKey(seg.segId, seg.creatorEpoch);
  enableDeletePasses(node, *iw);
  iw->testDrain();
  SignalGate finished("deletePassFinished", 0, 0, iw.get());
  std::atomic<int> deliveries = 0;
  Signal::listen("rejectDeadlineWake", [&](void* writer, void* slot, void*) -> void* {
    return writer == iw.get() && slot == &iw->deletePassRetrySlot && ++deliveries == 1 ? writer : nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("rejectDeadlineWake"); });
  ExpectLog quiet("Failed to create liveDocs file");
  {
    auto fault = failFileCreation(iw->dir, std::vector<std::string>{
        Postings::getLiveDocsFileName(key, 1, 1), Postings::getLiveDocsFileName(key, 2, 1)});
    ASSERT_TRUE(helper.deleteById("a").success);
    ASSERT_TRUE(finished.wait(2)); // both passes failed while the file fault was still installed
    EXPECT_GT(iw->stats(false, false).retainedDeleteBytes, 0);
  }
  ASSERT_TRUE(eventually([&] { return iw->stats(false, false).retainedDeleteBytes == 0; }));
  iw->updateGraph->wait_for_all();
  EXPECT_GE(deliveries.load(), 3); // one rejected delivery, two real retries
  EXPECT_EQ(1, seg.liveDocs);
  EXPECT_EQ(2, iw->snapshots.readers.getReader()->liveDocs());
  helper.commit();
  EXPECT_EQ((std::multiset<std::string>{"keep"}), publishedIds(helper));
}

TEST_F(IndexWriterTest, failedDeadlineRegistrationUnwindsWriterSetup) {
  RAMDir dir;
  CommitSnapshotRegistry registry(test::reserveIncarnation(dir));
  int registrations = 0;
  Signal::listen("registerDeadlineSlot", [&](void*, void*, void*) -> void* {
    if (++registrations == 2) throw std::bad_alloc();
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("registerDeadlineSlot"); });
  EXPECT_THROW(IndexWriter(registry, Schema::createDefaultSchema()), std::bad_alloc);
  EXPECT_EQ(2, registrations);
  IndexWriter writer(registry, Schema::createDefaultSchema());
  writer.commit();
}

TEST_F(IndexWriterTest, failedDeletePassSubmissionRetriesWhileIdle) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper h(node);
  auto iw = h.getIndexWriter();
  ASSERT_TRUE(h.indexAll({flatdoc("id","a"), flatdoc("id","keep")}, UpdateMessage::COMMIT).success);
  enableDeletePasses(node, *iw);
  iw->testDrain();
  std::atomic<int> attempts = 0;
  Signal::listen("rejectDeletePassSubmission", [&](void* writer, void*, void*) -> void* {
    if (writer != iw.get()) return nullptr;
    int n = ++attempts;
    if (n == 1) throw std::bad_alloc();
    return n == 2 ? writer : nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("rejectDeletePassSubmission"); });
  SignalGate finished("deletePassFinished", 0, 0, iw.get());
  ASSERT_TRUE(h.deleteById("a").success);
  ASSERT_TRUE(finished.wait());
  iw->testDrain();
  EXPECT_EQ(3, attempts.load());
  EXPECT_EQ(0, iw->stats(false, false).retainedDeleteBytes);
}

TEST_F(IndexWriterTest, deleteRetryConsumesOnlyTheCurrentDueDeadline) {
  std::optional<DeadlineScheduler::Clock::time_point> deadline;
  auto due = DeadlineScheduler::Clock::now();
  EXPECT_FALSE(IndexWriter::takeDueDeleteRetry(deadline, due));
  deadline = due;
  EXPECT_FALSE(IndexWriter::takeDueDeleteRetry(deadline, due - DeadlineScheduler::Clock::duration(1)));
  EXPECT_EQ(due, deadline);
  EXPECT_TRUE(IndexWriter::takeDueDeleteRetry(deadline, due));
  EXPECT_FALSE(IndexWriter::takeDueDeleteRetry(deadline, due));
}

TEST_F(IndexWriterTest, storeRetryHoldDoublesToItsCap) {
  using namespace std::chrono_literals;
  std::chrono::milliseconds delay(0);
  DeadlineScheduler::Clock::time_point now(1h);
  for (auto expected : {30s, 60s, 120s, 240s, 300s, 300s}) {
    EXPECT_EQ(now + expected, IndexWriter::holdStoreRetry(delay, now));
    EXPECT_EQ(expected, delay);
  }
}

TEST_F(IndexWriterTest, delayedDeleteWakeHonorsTheNextFailedPassDeadline) {
  using namespace luxir::test;
  LuxirConfig config;
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config);
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b"), flatdoc("id", "keep")}, UpdateMessage::COMMIT).success);
  auto& seg = *iw->segInfos.begin()->second;
  auto key = Postings::segmentKey(seg.segId, seg.creatorEpoch);
  enableDeletePasses(node, *iw);
  ExpectLog quiet("Failed to create liveDocs file");
  SignalGate wake("deleteRetryWake", 1, 1, iw.get()), pass("deletePassFinished", 0, 0, iw.get());
  {
    auto fault = failFileCreation(iw->dir, Postings::getLiveDocsFileName(key, 1, 1));
    ASSERT_TRUE(helper.deleteById("a").success);
    ASSERT_TRUE(wake.wait());
  }
  helper.commit();
  {
    auto fault = failFileCreation(iw->dir, Postings::getLiveDocsFileName(key, seg.liveGen + 1, 1));
    ASSERT_TRUE(helper.deleteById("b").success);
    ASSERT_TRUE(pass.wait(2));
  }
  // Only the serial wake node can consume B, and A still occupies it.
  auto deadlineB = iw->deletePassRetryDue;
  ASSERT_TRUE(deadlineB);
  std::optional<DeadlineScheduler::Clock::time_point> retried;
  Signal::listen("deletePassStart", [&](void* writer, void*, void*) -> void* {
    if (writer == iw.get()) retried = DeadlineScheduler::Clock::now();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("deletePassStart"); });
  wake.open();
  ASSERT_TRUE(pass.wait(3));
  iw->testDrain();
  ASSERT_TRUE(retried);
  EXPECT_GE(*retried, *deadlineB);
  EXPECT_EQ(3u, pass.calls().size());
  EXPECT_EQ(0, iw->stats(false, false).retainedDeleteBytes);
  EXPECT_EQ(1, seg.liveDocs);
}

TEST_F(IndexWriterTest, deletePassCoalescesWhileHandlerPinsFrontier) {
  using namespace luxir::test;
  class HeldUpdate : public ProtoUpdateMessage {
  public:
    std::latch entered{1}, release{1}, finished{1};
    using ProtoUpdateMessage::ProtoUpdateMessage;
    void handle(IndexWriter& writer) override {
      entered.count_down(); release.wait(); ProtoUpdateMessage::handle(writer); finished.count_down();
    }
    void done(IndexWriter&) override {}
  };
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b"), flatdoc("id", "keep")},
                             UpdateMessage::COMMIT).success);
  iw->perInverterRamBytes = 1;
  ASSERT_TRUE(helper.deleteById("b").success);
  iw->updateGraph->wait_for_all();
  CollectionHelper::UpdateBuilder request, laterRequest;
  request.add(flatdoc("id", "held"));
  laterRequest.remove("a");
  HeldUpdate held(&request.finish()), later(&laterRequest.finish());
  auto cleanup = scope_guard([&] {
    if (!held.release.try_wait()) held.release.count_down();
    iw->updateGraph->wait_for_all();
  });
  ASSERT_TRUE(iw->submitUpdate(&held));
  ASSERT_TRUE(eventually([&] { return held.entered.try_wait(); }));
  later.release.count_down();
  ASSERT_TRUE(iw->submitUpdate(&later));
  ASSERT_TRUE(eventually([&] { return later.finished.try_wait(); }));
  ASSERT_TRUE(eventually([&] { return iw->stats(false, false).flushing == 0; }));
  runDeletePass(*iw);
  auto before = iw->stats(false, false);
  EXPECT_EQ(1, before.deletePassCount);
  EXPECT_EQ(2, iw->segInfos.begin()->second->liveDocs);
  EXPECT_EQ(3, iw->snapshots.readers.getReader()->liveDocs());
  EXPECT_GT(before.deletePassRetiredBytes, 0);
  EXPECT_GT(before.frontierHeldDeleteBytes, 0);
  EXPECT_EQ(before.retainedDeleteBytes, before.pendingHeldDeleteBytes);
  EXPECT_EQ(0, before.pendingRetirableDeleteBytes);
  EXPECT_EQ(0, before.mergeCarryDeleteBytes);
  for (int i = 0; i < 8; i++) {
    auto& inverter = iw->obtainInverter(later.updateVersion + 1);
    inverter.deleteId("a", later.updateVersion + 1);
    iw->releaseInverter(inverter, true);
  }
  EXPECT_TRUE(eventually([&] { return iw->stats(false, false).flushing == 0; }));
  EXPECT_EQ(before.deletePassCount, iw->stats(false, false).deletePassCount);
  held.release.count_down();
  iw->updateGraph->wait_for_all();
  auto after = iw->stats(false, false);
  EXPECT_GT(after.deletePassRetiredBytes, before.deletePassRetiredBytes);
  EXPECT_EQ(2, after.liveDocs); // keep and held
  // The frontier stops at the last completed request, so the later+1 packets
  // stay held until a request at that version completes.
  EXPECT_EQ(later.updateVersion, after.completedUpdateVersion);
  EXPECT_EQ(8, iw->pendingDeletes.size());
  EXPECT_GT(after.pendingHeldDeleteBytes, 0);
  EXPECT_EQ(after.retainedDeleteBytes, after.pendingHeldDeleteBytes);
  ASSERT_EQ(later.updateVersion + 1, helper.deleteById("absent").updateVersion);
  iw->updateGraph->wait_for_all();
  EXPECT_TRUE(iw->pendingDeletes.empty());
  EXPECT_EQ(0, iw->stats(false, false).retainedDeleteBytes);
}

// The frontier, not a pass, takes a packet out of pressure, and retiring the
// packet ends its discount.
TEST_F(IndexWriterTest, frontierMarksPacketRetirable) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  auto& budget = node.getIndexRamBudget();
  auto base = helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT);
  ASSERT_TRUE(base.success);
  holdDeletePasses(node);
  uint64_t next = base.updateVersion + 1;
  auto& inverter = iw->obtainInverter(next);
  inverter.deleteId("a", next);
  iw->releaseInverter(inverter, true);
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(1, iw->pendingDeletes.size());
  auto bytes = (int64_t)(*iw->pendingDeletes.deletes.begin())->memSize();
  EXPECT_EQ(0, budget.retirableDeleteBytesCount());
  ASSERT_EQ(next, helper.deleteById("absent").updateVersion);
  EXPECT_EQ(bytes, budget.retirableDeleteBytesCount());
  helper.commit();
  iw->updateGraph->wait_for_all();
  EXPECT_EQ(0, budget.retirableDeleteBytesCount());
}

TEST_F(IndexWriterTest, deletePassRetiresDuringMergeAndCarriesRetiredVersion) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "dup"), flatdoc("id", "dup"), flatdoc("id", "a"),
      flatdoc("id", "b"), flatdoc("id", "c"), flatdoc("id", "keep")}, UpdateMessage::COMMIT).success);
  holdDeletePasses(node);
  iw->setMergeFactor(1000);
  iw->perInverterRamBytes = 1;
  ASSERT_TRUE(helper.deleteById("a").success);
  iw->updateGraph->wait_for_all();
  runDeletePass(*iw);
  iw->updateGraph->wait_for_all();
  auto& source = *iw->segInfos.begin()->second;
  auto captured = Postings::getLiveDocsFileName(Postings::segmentKey(source.segId, 1), source.liveGen, 1);
  std::latch started(1), release(1), waiting(1);
  std::future<IndexResult> trigger;
  TimedCommitMessage oldCommit;
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    iw->updateGraph->wait_for_all();
    Signal::unlisten("mergeStart"); Signal::unlisten("commitWaitingForMerges"); Signal::unlisten("manifestDurable");
  });
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* { started.count_down(); release.wait(); return nullptr; });
  // Four documents put the trigger segment at the six-document source's level (factor 2).
  iw->setMergeFactor(2);
  trigger = std::async(std::launch::async, [&] {
    return helper.indexAll({flatdoc("id", "d0"), flatdoc("id", "d1"), flatdoc("id", "d2"), flatdoc("id", "d3")},
                           UpdateMessage::NO_COMMIT);
  });
  ASSERT_TRUE(eventually([&] { return started.try_wait(); }));
  Signal::listen("commitWaitingForMerges", [&](void*, void*, void*) -> void* { waiting.count_down(); return nullptr; });
  oldCommit.waitForMerges = true;
  ASSERT_TRUE(iw->submitUpdate(&oldCommit));
  ASSERT_TRUE(eventually([&] { return waiting.try_wait(); }));
  auto b = helper.deleteById("b");
  ASSERT_TRUE(b.success);
  auto c = helper.deleteById("c");
  ASSERT_TRUE(c.success);
  ASSERT_TRUE(eventually([&] { return iw->stats(false, false).flushing == 0; }));
  runDeletePass(*iw);
  EXPECT_NE(nullptr, iw->dir.openFile(captured));
  EXPECT_EQ(0, node.getIndexRamBudget().retainedDeleteBytesCount());
  auto prepared = c.updateVersion;
  EXPECT_TRUE(iw->pendingDeletes.empty());
  EXPECT_GT(prepared, oldCommit.updateVersion);
  iw->setSchema(iw->getSchema());
  EXPECT_LT(readDurableIndexInfo(iw->dir)->update_version, prepared);
  Signal::listen("manifestDurable", [&, prepared](void*, void*, void*) -> void* {
    EXPECT_GE(readDurableIndexInfo(iw->dir)->update_version, prepared); return nullptr;
  });
  release.count_down();
  EXPECT_TRUE(oldCommit.waitFor(std::chrono::seconds(10)));
  EXPECT_TRUE(trigger.get().success);
  iw->updateGraph->wait_for_all();
  EXPECT_EQ(6, iw->snapshots.readers.getReader()->liveDocs());
  EXPECT_EQ(nullptr, iw->dir.openFile(captured));
  Signal::unlisten("manifestDurable");
  iw->close();
  CommitSnapshotRegistry reopenedSnapshots(iw->dir);
  IndexWriter reopened(reopenedSnapshots);
  EXPECT_GE(reopened.updateNumber.load(), prepared);
  reopened.commit();
  EXPECT_GT(readDurableIndexInfo(iw->dir)->update_version, prepared);
}

// A pass, not the next commit, applies a packet that a late pass carried to a
// merge output: the carry itself starts the pass.
TEST_F(IndexWriterTest, deletePassAppliesMergeCarriedPacket) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto sourceId = iw->segInfos.begin()->second->segId;
  ASSERT_TRUE(helper.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  enableDeletePasses(node, *iw);
  std::latch diff(1), releaseMerge(1), application(1), releaseApplication(1), swapped(1), publish(1);
  std::atomic<uint64_t> outputId = 0;
  std::future<void> merge;
  auto cleanup = scope_guard([&] {
    for (auto* gate : {&releaseMerge, &releaseApplication, &publish}) {
      if (!gate->try_wait()) gate->count_down();
    }
    if (merge.valid()) merge.wait();
    iw->updateGraph->wait_for_all();
    for (auto hook : {"mergeLiveDocsDiff", "deleteAppliedToSegment", "mergeSwap", "initiateCommit"}) {
      Signal::unlisten(hook);
    }
  });
  Signal::listen("mergeLiveDocsDiff", [&](void*, void*, void*) -> void* {
    diff.count_down(); releaseMerge.wait(); return nullptr;
  });
  Signal::listen("deleteAppliedToSegment", [&](void* id, void*, void*) -> void* {
    if ((uint64_t)id == sourceId) { application.count_down(); releaseApplication.wait(); }
    return nullptr;
  });
  Signal::listen("mergeSwap", [&](void* id, void*, void*) -> void* {
    outputId = (uint64_t)id; swapped.count_down(); return nullptr;
  });
  merge = std::async(std::launch::async, [&] { iw->mergeSegments(); });
  diff.wait();
  // The merge's publication is the next commit; hold it until the passes ran.
  Signal::listen("initiateCommit", [&](void*, void*, void*) -> void* { publish.wait(); return nullptr; });
  ASSERT_TRUE(helper.deleteById("a").success);
  application.wait();
  releaseMerge.count_down();
  swapped.wait();
  releaseApplication.count_down();
  ASSERT_TRUE(eventually([&] {
    auto stats = iw->stats(false, false);
    return stats.deletePassCount == 2 && stats.mergeCarryDeleteBytes == 0;
  }));
  EXPECT_EQ(1, iw->segInfos.at(outputId)->liveDocs);
  EXPECT_EQ(2, iw->snapshots.readers.getReader()->liveDocs());
  publish.count_down();
  merge.get();
  iw->updateGraph->wait_for_all();
  EXPECT_EQ((std::multiset<std::string>{"b"}), publishedIds(helper));
}

// A commit retires only packets through its own version. One that flushes an
// inverter holding a newer delete leaves that packet to a pass, without
// another commit.
TEST_F(IndexWriterTest, packetStraddlingOlderCommitRetiresByPass) {
  using namespace luxir::test;
  class HandledUpdate final : public ProtoUpdateMessage {
  public:
    std::promise<void> handled;
    using ProtoUpdateMessage::ProtoUpdateMessage;
    void handle(IndexWriter& iw) override { ProtoUpdateMessage::handle(iw); handled.set_value(); }
    void done(IndexWriter&) override {}
  };
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "old"), flatdoc("id", "keep")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "seed")).success);
  TimedCommitMessage early;
  CollectionHelper::UpdateBuilder request;
  request.remove("old");
  HandledUpdate newer(&request.finish());
  std::latch release(1);
  std::promise<void> entered;
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    iw->updateGraph->wait_for_all();
    Signal::unlisten("initiateCommit");
  });
  Signal::listen("initiateCommit", [&](void* msg, void*, void*) -> void* {
    if (msg == &early) {
      entered.set_value();
      release.wait();
    }
    return nullptr;
  });
  ASSERT_TRUE(iw->submitUpdate(&early));
  ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
  // The newer delete lands in the seed's idle inverter, which the early commit adopts.
  ASSERT_TRUE(iw->submitUpdate(&newer));
  ASSERT_EQ(std::future_status::ready, newer.handled.get_future().wait_for(5s));
  release.count_down();
  ASSERT_TRUE(early.waitFor(5s));
  ASSERT_FALSE(early.result.errored());
  iw->updateGraph->wait_for_all();
  ASSERT_FALSE(newer.result.errored());
  auto stats = iw->stats(false, false);
  EXPECT_EQ(1, stats.deletePassCount);
  EXPECT_EQ(0, stats.retainedDeleteBytes);
  EXPECT_EQ((std::multiset<std::string>{"keep", "seed"}), publishedIds(helper));
}

// A commit applies the packets flushed for it without a racing pass; when it
// fails, they return to passes instead of waiting for the next commit.
TEST_F(IndexWriterTest, failedCommitReleasesItsPacketsToPasses) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b"), flatdoc("id", "keep")},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("a", UpdateMessage::COMMIT).success);
  EXPECT_EQ(0, iw->stats(false, false).deletePassCount);
  {
    Signal::listen("commitDataSync", [](void*, void*, void*) -> void* {
      throw std::runtime_error("injected commit failure");
    });
    auto unlisten = scope_guard([] { Signal::unlisten("commitDataSync"); });
    ExpectLog quiet("injected commit failure");
    EXPECT_FALSE(helper.deleteById("b", UpdateMessage::COMMIT).success);
    iw->updateGraph->wait_for_all();
  }
  auto stats = iw->stats(false, false);
  EXPECT_EQ(1, stats.deletePassCount);
  EXPECT_EQ(0, stats.retainedDeleteBytes);
  EXPECT_EQ(2, iw->snapshots.readers.getReader()->liveDocs());
  helper.commit();
  EXPECT_EQ((std::multiset<std::string>{"keep"}), publishedIds(helper));
}

// Packets apply unmerged: a document goes when any watermark outranks its
// birth, as the merged maximum would decide; an equal watermark spares it.
// One-fact chunks put a document's hits from different packets in different
// tasks, and it counts once.
TEST_F(IndexWriterTest, overlappingPacketsApplyTheirMaximumWatermark) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "pad"), UpdateMessage::COMMIT).success);
  auto birth = helper.indexAll({flatdoc("id", "lowEqual"), flatdoc("id", "lowHigh"), flatdoc("id", "equalHigh"),
                                flatdoc("id", "low"), flatdoc("id", "highHigh")}, UpdateMessage::COMMIT).updateVersion;
  holdDeletePasses(node);
  iw->deleteApplyChunkEntries = 1;
  auto packet = [&](std::initializer_list<std::pair<std::string_view, uint64_t>> facts) {
    auto& inverter = iw->obtainInverter(birth + 1);
    for (auto [id, watermark] : facts) inverter.deleteId(id, watermark);
    iw->releaseInverter(inverter, true);
  };
  packet({{"lowEqual", birth - 1}, {"lowHigh", birth - 1}, {"low", birth - 1}});
  packet({{"lowEqual", birth}, {"equalHigh", birth}});
  packet({{"lowHigh", birth + 1}, {"equalHigh", birth + 1}, {"highHigh", birth + 1}});
  packet({{"highHigh", birth + 1}});
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(4, iw->pendingDeletes.size());
  helper.commit();
  EXPECT_EQ((std::multiset<std::string>{"pad", "lowEqual", "low"}), publishedIds(helper));
  EXPECT_EQ(3, iw->snapshots.readers.getReader()->liveDocs());
}

TEST_F(IndexWriterTest, takeoverFencesTheOldWriterOnRam) {
  RAMDir dir;
  CommitSnapshotRegistry firstSnapshots(test::reserveIncarnation(dir)), secondSnapshots(dir);
  IndexWriter first(firstSnapshots);
  EXPECT_EQ(1u, IncarnationState::read(dir)->value.epoch);
  IndexWriter second(secondSnapshots);
  EXPECT_EQ(2u, IncarnationState::read(dir)->value.epoch);
  addDoc(first, true);
  addDoc(second, true);
  auto winner = second.commit();
  auto info = test::readDurableIndexInfo(dir);
  ASSERT_EQ(1u, info->segments.size());
  EXPECT_EQ(2u, info->segments[0].creator_epoch);
  EXPECT_EQ(2u, second.stats(true).segmentStats.at(0).creatorEpoch);
  EXPECT_EQ(2u, secondSnapshots.readers.stats(true).segmentStats.at(0).creatorEpoch);
  EXPECT_FALSE(first.wasSuperseded());
  try { first.commit(); FAIL() << "stale writer committed"; }
  catch (const std::exception& e) { EXPECT_NE(std::string::npos, std::string(e.what()).find("superseded")); }
  EXPECT_TRUE(first.isClosed());
  EXPECT_TRUE(first.wasSuperseded());
  EXPECT_FALSE(second.wasSuperseded());
  EXPECT_EQ(winner->index_gen, test::readDurableIndexInfo(dir)->index_gen);
  EXPECT_EQ(1, IndexReader(dir).liveDocs());
  test::expectValidInventory(dir, *info);
}

TEST_F(IndexWriterTest, statePublicationLostReplyReconcilesTheTip) {
  RAMDir dir;
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter writer(snapshots);
  auto before = IncarnationState::read(dir).value();
  Signal::listen("statePublished", [](void*, void*, void*) -> void* { throw FileIOException("lost reply"); });
  auto unlisten = scope_guard([] { Signal::unlisten("statePublished"); });
  addDoc(writer);
  EXPECT_NO_THROW(writer.commit());
  EXPECT_FALSE(writer.isClosed());
  EXPECT_EQ(before.value.rev + 1, IncarnationState::read(dir)->value.rev);
  EXPECT_EQ(1, IndexReader(dir).liveDocs());
}

TEST_F(IndexWriterTest, statePublishedListenerCannotCertifyNonApplication) {
  RAMDir dir;
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter writer(snapshots);
  auto before = IncarnationState::read(dir).value();
  bool injected = false;
  Signal::listen("statePublished", [&](void* source, void*, void*) -> void* {
    if (source == &dir && !injected) {
      injected = true;
      throw PublicationNotApplied(FileIOException("lost reply after STATE applied").info());
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("statePublished"); });
  addDoc(writer);
  auto committed = writer.commit();
  ASSERT_TRUE(committed);
  EXPECT_TRUE(injected);
  EXPECT_TRUE(Manifest::read(dir, committed->index_gen, before.value.epoch));
  EXPECT_FALSE(writer.isClosed());
  addDoc(writer);
  EXPECT_TRUE(writer.commit());
  EXPECT_EQ(2, IndexReader(dir).liveDocs());
}

TEST_F(IndexWriterTest, statePublicationLostReplyAfterTakeoverFencesWriter) {
  RAMDir dir;
  CommitSnapshotRegistry firstSnapshots(test::reserveIncarnation(dir)), secondSnapshots(dir);
  IndexWriter first(firstSnapshots);
  std::unique_ptr<IndexWriter> second;
  bool injected = false;
  Signal::listen("statePublished", [&](void*, void*, void*) -> void* {
    if (injected) return nullptr;
    injected = true;
    second = std::make_unique<IndexWriter>(secondSnapshots);
    addDoc(*second);
    second->commit();
    throw FileIOException("lost reply after takeover");
  });
  auto unlisten = scope_guard([] { Signal::unlisten("statePublished"); });
  addDoc(first);
  try { first.commit(); FAIL() << "stale writer committed"; }
  catch (const std::exception& e) { EXPECT_NE(std::string::npos, std::string(e.what()).find("superseded")); }
  EXPECT_TRUE(first.isClosed());
  EXPECT_EQ(2u, test::readDurableIndexInfo(dir)->writer_epoch);
  EXPECT_EQ(2, IndexReader(dir).liveDocs());
}

namespace {
// Owns the first request after timing out. The real directory arbitrates all
// deliveries, regardless of which request reaches it first.
class PendingStateDirectory : public DelegatingDirectory {
public:
  struct Swap {
    std::vector<std::byte> bytes;
    PublishCondition condition;
  };
  bool defer = false;
  int extraRounds = 1;
  int sends = 0, applications = 0;
  std::function<void()> queued;
  std::function<void()> afterRead;
  std::function<std::optional<PublicationVersion>(const Swap&)> replay;
private:
  std::optional<Swap> pending;
public:
  PendingStateDirectory() : DelegatingDirectory(std::make_shared<RAMDir>()) {}

  std::optional<PublicationVersion> apply(const Swap& swap) {
    auto applied = delegate->publishFile("STATE", swap.bytes, swap.condition);
    if (applied) ++applications;
    return applied;
  }

  std::optional<PublicationVersion> deliver() {
    auto swap = std::move(pending).value();
    pending.reset();
    return apply(swap);
  }

  std::optional<PublicationVersion> publishFile(std::string_view name, std::span<const std::byte> bytes,
                                                PublishCondition condition) override {
    if (name != "STATE" || !defer) return delegate->publishFile(name, bytes, condition);
    Swap swap{{bytes.begin(), bytes.end()}, condition};
    if (++sends == 1) {
      pending = std::move(swap);
      if (queued) queued();
      throw FileIOException("first STATE request timed out");
    }
    if (pending) {
      EXPECT_EQ(pending->condition.mode, swap.condition.mode);
      EXPECT_EQ(pending->condition.version, swap.condition.version);
      EXPECT_EQ(pending->bytes, swap.bytes);
    }
    return replay ? replay(swap) : apply(swap);
  }

  std::optional<Publication> readPublished(std::string_view name) override {
    auto observed = delegate->readPublished(name);
    if (name == "STATE" && defer && afterRead) afterRead();
    return observed;
  }

  std::optional<std::chrono::milliseconds> publicationRetryDelay(int rounds) const noexcept override {
    if (rounds < extraRounds) return std::chrono::milliseconds::zero();
    return {};
  }
};
}

TEST_F(IndexWriterTest, definiteStateFailureLeavesWriterUsable) {
  for (auto signal : {"publishWritten", "publishSynced"}) {
    SCOPED_TRACE(signal);
    RAMDir dir;
    CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
    IndexWriter writer(snapshots);
    auto before = IncarnationState::read(dir).value();
    auto generation = test::readDurableIndexInfo(dir)->index_gen;
    int sends = 0;
    Signal::listen(signal, [&](void* source, void* name, void*) -> void* {
      if (source == &dir && *(std::string_view*)name == "STATE") {
        ++sends;
        throw StorageMemoryLimitError();
      }
      return nullptr;
    });
    auto unlisten = scope_guard([&] { Signal::unlisten(signal); });
    addDoc(writer);
    EXPECT_THROW(writer.commit(), PublicationNotApplied);
    Signal::unlisten(signal);
    EXPECT_EQ(1, sends);
    auto after = IncarnationState::read(dir).value();
    EXPECT_EQ(before.version, after.version);
    EXPECT_EQ(before.value.tip, after.value.tip);
    EXPECT_FALSE(dir.openFile(Manifest::name(generation + 1, before.value.epoch)));
    EXPECT_FALSE(writer.isClosed());
    ASSERT_EQ(generation + 2, writer.commit()->index_gen);
    EXPECT_EQ(1, IndexReader(dir).liveDocs());
  }
}

// Accepted versions advance while commits fail; the durable version stays at
// the last published commit and catches up once one lands.
TEST_F(IndexWriterTest, durableUpdateVersionTracksPublishedCommits) {
  RAMDir dir;
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter writer(snapshots);
  addDoc(writer);
  ASSERT_TRUE(writer.commit());
  auto committed = writer.stats(false, false);
  EXPECT_EQ(committed.updateVersion, committed.durableUpdateVersion);
  EXPECT_EQ(IncarnationState::read(dir).value().value.epoch, committed.writerEpoch);

  Signal::listen("publishWritten", [&](void* source, void* name, void*) -> void* {
    if (source == &dir && *(std::string_view*)name == "STATE") throw StorageMemoryLimitError();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("publishWritten"); });
  ProbeUpdate update;
  ASSERT_TRUE(completes(update, writer));
  EXPECT_EQ(committed.writerEpoch, update.writerEpoch);
  addDoc(writer);
  EXPECT_THROW(writer.commit(), PublicationNotApplied);
  auto failed = writer.stats(false, false);
  EXPECT_GT(failed.updateVersion, update.updateVersion);
  EXPECT_EQ(committed.durableUpdateVersion, failed.durableUpdateVersion);
  EXPECT_LT(failed.durableUpdateVersion, update.updateVersion);

  Signal::unlisten("publishWritten");
  ASSERT_TRUE(writer.commit());
  auto recovered = writer.stats(false, false);
  EXPECT_EQ(recovered.updateVersion, recovered.durableUpdateVersion);
  EXPECT_GE(recovered.durableUpdateVersion, update.updateVersion);
  EXPECT_EQ(committed.writerEpoch, recovered.writerEpoch);
  EXPECT_EQ(2, IndexReader(dir).liveDocs());
}

// A reopened writer restarts its versions from the durable one under a new
// epoch: the version of an update it never published is assigned again, so a
// token is compared only within its own epoch.
TEST_F(IndexWriterTest, reopenedWriterVersionsCarryANewEpoch) {
  RAMDir dir;
  uint64_t epoch = 0, dropped = 0;
  {
    CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
    IndexWriter writer(snapshots);
    ASSERT_TRUE(writer.commit());
    ProbeUpdate update;
    ASSERT_TRUE(completes(update, writer));
    epoch = update.writerEpoch;
    dropped = update.updateVersion;
    auto stats = writer.stats(false, false);
    EXPECT_EQ(epoch, stats.writerEpoch);
    EXPECT_EQ(dropped, stats.updateVersion);
    EXPECT_LT(stats.durableUpdateVersion, dropped);
  }
  CommitSnapshotRegistry snapshots(dir);
  IndexWriter writer(snapshots);
  auto opened = writer.stats(false, false);
  EXPECT_NE(epoch, opened.writerEpoch);
  EXPECT_EQ(opened.updateVersion, opened.durableUpdateVersion);
  ProbeUpdate update;
  ASSERT_TRUE(completes(update, writer));
  EXPECT_EQ(opened.writerEpoch, update.writerEpoch);
  EXPECT_EQ(dropped, update.updateVersion);
}

TEST_F(IndexWriterTest, lostStateReplyAndObservationResolveAfterRefusal) {
  for (int lostReads : {1, 2}) {
    SCOPED_TRACE(lostReads);
    PendingStateDirectory dir;
    CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
    IndexWriter writer(snapshots);
    dir.defer = true;
    dir.extraRounds = lostReads;
    std::optional<Directory::PublicationVersion> applied;
    dir.queued = [&] { applied = dir.deliver(); };
    dir.replay = [&](const auto& swap) {
      auto result = dir.apply(swap);
      EXPECT_FALSE(result);
      return result;
    };
    int reads = 0;
    dir.afterRead = [&] { if (++reads <= lostReads) throw FileIOException("STATE observation lost"); };
    addDoc(writer);
    auto committed = writer.commit();
    ASSERT_TRUE(committed);
    EXPECT_EQ(2, dir.sends);
    EXPECT_EQ(1, dir.applications);
    EXPECT_EQ(lostReads + 1, reads);
    ASSERT_TRUE(applied);
    EXPECT_EQ(*applied, IncarnationState::read(dir.underlying())->version);
    EXPECT_EQ(committed->index_gen, IndexReader(dir.underlying()).commitId());

    dir.defer = false;
    addDoc(writer);
    EXPECT_TRUE(writer.commit());
    EXPECT_EQ(2, IndexReader(dir).liveDocs());
  }
}

// A swap whose outcome stays unknown keeps its candidate and leaves the writer
// usable: later commits fail (never publishing over it) until one settles it,
// whether the first request lands late or a replay installs it.
TEST_F(IndexWriterTest, unresolvedStateSwapKeepsCandidateUntilALaterCommitResolvesIt) {
  for (bool rejected : {false, true}) {
    for (bool lands : {false, true}) {
      SCOPED_TRACE(std::format("rejected={} lands={}", rejected, lands));
      PendingStateDirectory dir;
      CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
      IndexWriter writer(snapshots);
      auto before = IncarnationState::read(dir).value();
      auto generation = test::readDurableIndexInfo(dir)->index_gen + 1;
      dir.defer = true;
      dir.replay = [=](const auto&) -> std::optional<Directory::PublicationVersion> {
        if (rejected) throw PublicationNotApplied(FileIOException("replay rejected before send").info());
        throw FileIOException("replay reply lost");
      };
      ExpectLog quiet({"is written but whether STATE names it", "is still unresolved", "STATE swap for"});
      addDoc(writer);
      try {
        writer.commit();
        ADD_FAILURE() << "claimed success with a pending STATE request";
      } catch (const FileIOException& e) {
        EXPECT_STREQ("first STATE request timed out", e.what());
        EXPECT_EQ(nullptr, dynamic_cast<const PublicationNotApplied*>(&e));
      }
      EXPECT_FALSE(writer.isClosed());
      EXPECT_EQ(nullptr, writer.getFailureReason());
      EXPECT_EQ("first STATE request timed out", writer.unresolvedPublicationReason());
      EXPECT_EQ(2, dir.sends);
      EXPECT_EQ(0, dir.applications);
      EXPECT_EQ(before.version, IncarnationState::read(dir)->version);
      auto candidate = Manifest::read(dir, generation, before.value.epoch);
      ASSERT_TRUE(candidate);
      std::pmr::monotonic_buffer_resource arena;
      test::expectValidInventory(dir, Manifest::decode(candidate, arena));

      // Still unknown: the next commit replays the same swap, fails, and
      // publishes nothing of its own.
      addDoc(writer);
      EXPECT_THROW(writer.commit(), FileIOException);
      EXPECT_FALSE(writer.isClosed());
      EXPECT_EQ(4, dir.sends);
      EXPECT_EQ(0, dir.applications);
      EXPECT_EQ(before.version, IncarnationState::read(dir)->version);
      EXPECT_FALSE(dir.openFile(Manifest::name(generation + 1, before.value.epoch)));

      // Storage recovers. Either the first request lands late, or the replay
      // of the next commit installs the candidate; then that commit publishes.
      if (lands) {
        ASSERT_TRUE(dir.deliver());
      }
      dir.defer = false;
      auto committed = writer.commit();
      ASSERT_TRUE(committed);
      EXPECT_EQ(generation + 1, committed->index_gen);
      EXPECT_EQ("", writer.unresolvedPublicationReason());
      if (!lands) {
        EXPECT_FALSE(dir.deliver()) << "the late request must not apply over a later swap";
      }
      IndexReader reader(dir);
      EXPECT_EQ(generation + 1, reader.commitId());
      EXPECT_EQ(2, reader.liveDocs());
      EXPECT_EQ(2, writer.snapshots.readers.getReader()->liveDocs());
      addDoc(writer);
      EXPECT_EQ(generation + 2, writer.commit()->index_gen);
      EXPECT_EQ(3, IndexReader(dir).liveDocs());
    }
  }
}

// While a swap is unresolved, STATE may name its candidate, so nothing the
// candidate references may be retired, even when a delete pass empties one
// of its segments.
TEST_F(IndexWriterTest, unresolvedStateSwapHoldsFileRetirement) {
  PendingStateDirectory dir;
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter writer(snapshots);
  auto before = IncarnationState::read(dir).value();
  auto generation = test::readDurableIndexInfo(dir)->index_gen + 1;
  // Sequenced like requests, so the delete below reaches the pass frontier.
  auto update = [&](bool add) {
    ProbeUpdate msg;
    msg.body = [&] {
      auto& inverter = writer.obtainInverter(msg.updateVersion);
      if (add) {
        inverter.startDoc();
        inverter.getIndexHandler("id").index(inverter, "a");
        inverter.finishDoc();
      } else {
        inverter.deleteId("a", msg.updateVersion);
      }
      writer.releaseInverter(inverter, true);
    };
    return completes(msg, writer);
  };
  ASSERT_TRUE(update(true));
  dir.defer = true;
  dir.replay = [](const auto&) -> std::optional<Directory::PublicationVersion> {
    throw FileIOException("replay reply lost");
  };
  ExpectLog quiet({"is written but whether STATE names it", "STATE swap for"});
  EXPECT_THROW(writer.commit(), FileIOException);
  ASSERT_NE("", writer.unresolvedPublicationReason());
  auto candidate = Manifest::read(dir, generation, before.value.epoch);
  ASSERT_TRUE(candidate);
  std::pmr::monotonic_buffer_resource arena;
  auto candidateInfo = Manifest::decode(candidate, arena);
  ASSERT_EQ(1u, candidateInfo.segments.size());

  ASSERT_TRUE(update(false));
  writer.updateGraph->wait_for_all();
  runDeletePass(writer);
  EXPECT_FALSE(writer.segInfos.contains(candidateInfo.segments[0].seg_id)) << "test premise: the pass emptied it";
  test::expectValidInventory(dir, candidateInfo);

  // The late request lands: the candidate is the published state.
  ASSERT_TRUE(dir.deliver());
  dir.defer = false;
  test::expectValidInventory(dir, *test::readDurableIndexInfo(dir));
  auto committed = writer.commit();
  ASSERT_TRUE(committed);
  EXPECT_EQ(generation + 1, committed->index_gen);
  EXPECT_EQ(0, IndexReader(dir).liveDocs());
}

TEST_F(IndexWriterTest, lateStateRequestAndReplayApplyOnlyOnce) {
  for (bool firstWins : {false, true}) {
    SCOPED_TRACE(firstWins);
    PendingStateDirectory dir;
    CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
    IndexWriter writer(snapshots);
    dir.defer = true;
    dir.replay = [&](const auto& swap) {
      if (firstWins) { EXPECT_TRUE(dir.deliver()); }
      auto applied = dir.apply(swap);
      if (!firstWins) { EXPECT_FALSE(dir.deliver()); }
      EXPECT_EQ(!firstWins, applied.has_value());
      return applied;
    };
    addDoc(writer);
    auto committed = writer.commit();
    ASSERT_TRUE(committed);
    EXPECT_EQ(2, dir.sends);
    EXPECT_EQ(1, dir.applications);
    IndexReader reader(dir);
    EXPECT_EQ(committed->index_gen, reader.commitId());
    EXPECT_EQ(1, reader.liveDocs());
  }
}

TEST_F(IndexWriterTest, takeoverBetweenStateObservationAndReplayFencesWriter) {
  PendingStateDirectory dir;
  CommitSnapshotRegistry firstSnapshots(test::reserveIncarnation(dir)), secondSnapshots(dir.underlying());
  IndexWriter first(firstSnapshots);
  std::unique_ptr<IndexWriter> second;
  auto before = IncarnationState::read(dir).value();
  dir.defer = true;
  int reads = 0;
  dir.afterRead = [&] { ++reads; };
  dir.replay = [&](const auto& swap) {
    EXPECT_EQ(1, reads);
    second = std::make_unique<IndexWriter>(secondSnapshots);
    EXPECT_FALSE(dir.deliver());
    return dir.apply(swap);
  };
  addDoc(first);
  EXPECT_THROW(first.commit(), WriterSupersededError);
  EXPECT_TRUE(first.isClosed());
  EXPECT_EQ(2, dir.sends);
  EXPECT_EQ(0, dir.applications);
  auto current = IncarnationState::read(dir.underlying()).value();
  EXPECT_EQ(before.value.epoch + 1, current.value.epoch);
  EXPECT_EQ(before.value.tip, current.value.tip);
}

TEST_F(IndexWriterTest, invalidOrConflictingStateStopsRecovery) {
  for (bool invalid : {false, true}) {
    SCOPED_TRACE(invalid);
    PendingStateDirectory dir;
    CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
    IndexWriter writer(snapshots);
    auto before = IncarnationState::read(dir).value();
    auto generation = test::readDurableIndexInfo(dir)->index_gen;
    dir.defer = true;
    dir.queued = [&] {
      auto changed = before.value;
      ++changed.rev;
      changed.tip = Manifest::tip(generation + 2, changed.epoch);
      auto bytes = invalid ? "{" : glz::write_json(changed).value();
      EXPECT_TRUE(dir.underlying().publishFile("STATE", std::as_bytes(std::span(bytes)),
          Directory::PublishCondition::match(before.version)));
    };
    addDoc(writer);
    try {
      writer.commit();
      ADD_FAILURE() << "claimed success against invalid or conflicting STATE";
    } catch (const std::runtime_error& e) {
      EXPECT_STREQ(invalid ? "first STATE request timed out" : "STATE publication conflict within one writer epoch", e.what());
    }
    EXPECT_EQ(1, dir.sends);
    EXPECT_TRUE(writer.isClosed());
  }
}

TEST_F(IndexWriterTest, firstStateObservationConfirmsTipRetainedByNewOwner) {
  PendingStateDirectory dir;
  auto& store = dir.underlying();
  CommitSnapshotRegistry firstSnapshots(test::reserveIncarnation(dir)), secondSnapshots(store);
  IndexWriter first(firstSnapshots);
  std::unique_ptr<IndexWriter> second;
  std::optional<CommitId> later;
  dir.defer = true;
  dir.queued = [&] {
    EXPECT_TRUE(dir.deliver());
    second = std::make_unique<IndexWriter>(secondSnapshots);
  };
  int reads = 0;
  dir.afterRead = [&] {
    if (++reads != 1) return;
    ASSERT_TRUE(second);
    addDoc(*second);
    later = second->commit();
  };
  addDoc(first);
  auto committed = first.commit();
  ASSERT_TRUE(committed);
  ASSERT_TRUE(later);
  EXPECT_EQ(1, reads);
  EXPECT_EQ(1, dir.sends);
  EXPECT_EQ(1, dir.applications);
  EXPECT_EQ(committed->index_gen + 1, later->index_gen);
  EXPECT_EQ(later->index_gen, IndexReader(store).commitId());

  EXPECT_TRUE(first.isClosed());
  EXPECT_THROW(first.commit(), IndexWriterClosedError);
  EXPECT_EQ(2, IndexReader(store).liveDocs());
}

TEST_F(IndexWriterTest, observedTakeoverFencesAddsWhileSupersededCallbackIsBlocked) {
  for (bool applied : {false, true}) {
    SCOPED_TRACE(applied);
    PendingStateDirectory dir;
    auto& store = dir.underlying();
    CommitSnapshotRegistry firstSnapshots(test::reserveIncarnation(dir)), secondSnapshots(store);
    IndexWriter first(firstSnapshots);
    std::unique_ptr<IndexWriter> second;
    dir.defer = true;
    dir.queued = [&] {
      if (applied) { EXPECT_TRUE(dir.deliver()); }
      second = std::make_unique<IndexWriter>(secondSnapshots);
    };
    std::promise<void> atCallback, released;
    auto callback = atCallback.get_future();
    auto release = released.get_future();
    first.onSuperseded = [&] { atCallback.set_value(); release.wait(); };
    addDoc(first);
    auto commit = std::async(std::launch::async, [&] { return first.commit(); });
    {
      auto unblock = scope_guard([&] { released.set_value(); });
      ASSERT_EQ(std::future_status::ready, callback.wait_for(std::chrono::seconds(10)));
      ProbeUpdate add;
      add.body = [&] { ADD_FAILURE() << "fenced writer handled an add"; addDoc(first); };
      ASSERT_TRUE(completes(add, first));
      EXPECT_TRUE(add.result.errored());
    }
    if (applied) {
      auto token = commit.get();
      ASSERT_TRUE(token);
      EXPECT_EQ(Manifest::load(store).generation, token->index_gen);
    } else {
      EXPECT_THROW(commit.get(), WriterSupersededError);
    }
  }
}

TEST_F(IndexWriterTest, retainedTipFencesTheOldWriterImmediately) {
  PendingStateDirectory dir;
  auto& store = dir.underlying();
  CommitSnapshotRegistry firstSnapshots(test::reserveIncarnation(dir)), secondSnapshots(store);
  IndexWriter first(firstSnapshots);
  std::unique_ptr<IndexWriter> second;
  dir.defer = true;
  dir.queued = [&] {
    EXPECT_TRUE(dir.deliver());
    second = std::make_unique<IndexWriter>(secondSnapshots);
  };
  addDoc(first);
  auto committed = first.commit();
  ASSERT_TRUE(committed);
  ASSERT_TRUE(second);
  EXPECT_EQ(committed->index_gen, Manifest::load(store).generation);
  auto retained = store.readPublished("STATE");
  ASSERT_TRUE(retained);

  EXPECT_TRUE(first.isClosed());
  EXPECT_THROW(first.commit(), IndexWriterClosedError);
  auto after = store.readPublished("STATE");
  ASSERT_TRUE(after);
  EXPECT_EQ(retained->bytes, after->bytes);
  EXPECT_EQ(retained->version, after->version);
}

TEST_F(IndexWriterTest, failedConfirmingStateSyncRetainsTheCandidate) {
  auto path = std::filesystem::absolute(std::filesystem::temp_directory_path()) / ("luxir-confirm-state-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  FSDirectory dir(path);
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter writer(snapshots);
  auto before = test::readDurableIndexInfo(dir);
  bool replyLost = false;
  int syncs = 0;
  Signal::listen("statePublished", [&](void* source, void*, void*) -> void* {
    if (source != &dir) return nullptr;
    replyLost = true;
    throw FileIOException("lost reply");
  });
  Signal::listen("fsDirectorySyncOpened", [&](void* directory, void*, void*) -> void* {
    if (*(const std::filesystem::path*)directory == path && replyLost) {
      ++syncs;
      throw FileIOException("confirming STATE sync failed");
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] {
    Signal::unlisten("statePublished");
    Signal::unlisten("fsDirectorySyncOpened");
  });
  addDoc(writer);
  EXPECT_THROW(writer.commit(), FileIOException);
  EXPECT_EQ(1, syncs);
  EXPECT_TRUE(writer.isClosed());
  auto candidate = Manifest::read(dir, before->index_gen + 1, before->writer_epoch);
  ASSERT_TRUE(candidate);
  std::pmr::monotonic_buffer_resource arena;
  test::expectValidInventory(dir, Manifest::decode(candidate, arena));
}

TEST_F(IndexWriterTest, stateDirectorySyncFailureCannotAcknowledgeCommit) {
  auto path = std::filesystem::absolute(std::filesystem::temp_directory_path()) / ("luxir-state-sync-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  FSDirectory dir(path);
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter writer(snapshots);
  auto generation = test::readDurableIndexInfo(dir)->index_gen;
  int pipe[2];
  ASSERT_EQ(0, ::pipe(pipe));
  auto close = scope_guard([&] { ::close(pipe[0]); ::close(pipe[1]); });
  bool publishingState = false;
  int syncs = 0;
  Signal::listen("publishSynced", [&](void* source, void* name, void*) -> void* {
    if (source == &dir && *(std::string_view*)name == "STATE") publishingState = true;
    return nullptr;
  });
  Signal::listen("fsDirectorySyncOpened", [&](void* directory, void* fd, void*) -> void* {
    if (publishingState && *(const std::filesystem::path*)directory == path && ++syncs == 1) {
      EXPECT_GE(::dup2(pipe[0], *(int*)fd), 0);
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] {
    Signal::unlisten("publishSynced");
    Signal::unlisten("fsDirectorySyncOpened");
  });
  addDoc(writer);
  EXPECT_THROW(writer.commit(), PublicationNotDurable);
  EXPECT_TRUE(writer.isClosed());
  EXPECT_EQ(1, syncs);
  EXPECT_EQ(generation, snapshots.snapshot()->id.index_gen);
  Signal::unlisten("fsDirectorySyncOpened");
  EXPECT_EQ(generation + 1, test::readDurableIndexInfo(dir)->index_gen);
  std::array<std::string, 1> names{"STATE"};
  EXPECT_NO_THROW(dir.sync(names));
}

TEST_F(IndexWriterTest, stateTipIgnoresHigherUnpublishedCandidates) {
  RAMDir dir;
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter writer(snapshots);
  auto current = test::readDurableIndexInfo(dir);
  auto gen = current->index_gen;
  current.info.index_gen += 10;
  std::vector<std::byte> bytes;
  ASSERT_TRUE(api::encode(*current, bytes));
  Manifest::commit(dir, current->index_gen, bytes, current->writer_epoch);
  EXPECT_EQ(gen, Manifest::load(dir).generation);
  EXPECT_EQ(gen, IndexReader(dir).commitId());
}

TEST_F(IndexWriterTest, failedSegmentPrefixDoesNotDeleteAnotherEpoch) {
  RAMDir dir;
  for (auto epoch : {3u, 108u}) {
    auto name = Postings::getIndexFileName(Postings::segmentKey(4, epoch), 0);
    dir.publishFile(name, {}, Directory::PublishMode::CREATE_ONLY);
  }
  dir.deletePrefix(Postings::getIndexFileNamePrefix(4, 3));
  EXPECT_FALSE(dir.openFile("s04.3_00"));
  EXPECT_TRUE(dir.openFile("s04.30_00"));
  EXPECT_EQ(0u, Manifest::generationOf("commit_42"));
  EXPECT_EQ(42u, Manifest::generationOf("commit_42.7"));
  EXPECT_FALSE(Manifest::indexFile("s04_00"));
}

TEST_F(IndexWriterTest, takeoverDuringStateCasFencesCandidate) {
  RAMDir dir;
  CommitSnapshotRegistry firstSnapshots(test::reserveIncarnation(dir)), secondSnapshots(dir);
  IndexWriter first(firstSnapshots);
  std::unique_ptr<IndexWriter> second;
  bool takeover = false;
  Signal::listen("publishSynced", [&](void* source, void* name, void*) -> void* {
    if (source != &dir || *(std::string_view*)name != "STATE" || takeover) return nullptr;
    takeover = true;
    second = std::make_unique<IndexWriter>(secondSnapshots);
    addDoc(*second);
    second->commit();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("publishSynced"); });
  addDoc(first);
  try { first.commit(); FAIL() << "stale STATE CAS applied"; }
  catch (const std::exception& e) { EXPECT_NE(std::string::npos, std::string(e.what()).find("superseded")); }
  EXPECT_TRUE(takeover);
  EXPECT_TRUE(first.isClosed());
  auto winner = test::readDurableIndexInfo(dir);
  EXPECT_EQ(2u, winner->writer_epoch);
  EXPECT_EQ(1, IndexReader(dir).liveDocs());
  test::expectValidInventory(dir, *winner);
}

TEST_F(IndexWriterTest, idTypeSurvivesMergeAndReopen) {
  using namespace luxir::test;
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(1000);
  ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  auto check = [](IndexReader& reader, size_t segments) {
    EXPECT_EQ(2, reader.liveDocs());
    EXPECT_EQ(segments, reader.segments().size());
    for (const auto& seg : reader.segments()) {
      auto* field = seg.postingsReader().fieldInfo("id");
      ASSERT_NE(nullptr, field);
      EXPECT_EQ(FieldType::ID, field->type);
    }
  };
  check(*iw->snapshots.readers.getReader(), 2);
  iw->mergeSegments();
  iw->commit();
  check(*iw->snapshots.readers.getReader(), 1);
  iw->close();
  CommitSnapshotRegistry snapshots(iw->dir);
  IndexWriter reopened(snapshots);
  check(*reopened.snapshots.readers.getReader(), 1);
}
