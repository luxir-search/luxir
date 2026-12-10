// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SignalGate.h"
#include "test/TestUtils.h"
#include "luxir/server/Stats.h"
#include "luxir/server/Prometheus.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"
#include <future>
#include <latch>

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

class SnapshotFreshnessTest : public LuxirTest {
protected:
  std::filesystem::path path;
  std::atomic<int64_t> timeMs = 100'000;
  std::unique_ptr<LuxirNode> writer;
  std::unique_ptr<LuxirNode> reader;
  LuxirConfig config(bool readOnly) {
    LuxirConfig cfg;
    cfg.node.id = readOnly ? "reader" : "writer";
    cfg.store.backend = "shared_fs";
    cfg.store.data_dir = path.string();
    cfg.store.retention_ms = 4000;
    cfg.store.refresh_poll_ms = 100;
    cfg.store.refresh_margin_ms = 1000;
    cfg.store.checked_dir.sync = "throw";
    cfg.read_only = readOnly;
    cfg.server.http.port = 0;
    return cfg;
  }
  auto clock() { return [this] { return LuxirNode::Clock::time_point(std::chrono::milliseconds(timeMs.load())); }; }
  void SetUp() override {
    LuxirTest::SetUp();
    path = std::filesystem::temp_directory_path() / ("luxir-freshness-" + newUuid());
    writer = std::make_unique<LuxirNode>(config(false), LuxirNode::Mode::PULL, clock());
    CollectionHelper h(*writer, "main");
    ASSERT_TRUE(h.index(flatdoc("id", "one"), UpdateMessage::COMMIT).success);
    reader = std::make_unique<LuxirNode>(config(true), LuxirNode::Mode::PULL, clock());
  }
  void TearDown() override {
    reader.reset(); writer.reset();
    std::filesystem::remove_all(path);
    LuxirTest::TearDown();
  }
  ReaderManager& manager() { return reader->getCollection("main")->getReaderManager(); }
  void refresh() { reader->collections().refreshSharedStorage(reader->getControlExecutor()).get(); }
  void expectStale() {
    auto req = localReq(reader->getSearchEngine());
    req->topDocs("hits").allQuery(); req->execute(-2);
    EXPECT_EQ(ErrorKind::UNAVAILABLE, req->errorKind());
    EXPECT_EQ("storage_refresh_stale", req->errorCode());
  }
};

TEST_F(SnapshotFreshnessTest, UnchangedObservationRenewsAgeAndReportsEffectiveValues) {
  auto original = manager().getReader();
  timeMs += 1500;
  expectStale();
  refresh();
  EXPECT_EQ(original, manager().getReader());
  auto stats = manager().freshnessStats();
  EXPECT_TRUE(stats.admissible);
  EXPECT_EQ(0u, stats.ageMs);
  EXPECT_EQ(1u, stats.rejections);
  timeMs += 250;
  std::pmr::monotonic_buffer_resource arena;
  api::StatsRequest request; request.collections = true;
  api::StatsResponse response;
  gatherStats(*reader, request, response, arena);
  ASSERT_EQ(1u, response.collections.size());
  auto& freshness = response.collections[0].shards[0].index.freshness;
  ASSERT_TRUE(freshness);
  EXPECT_EQ(100u, freshness->poll_interval_ms);
  EXPECT_EQ(1000u, freshness->admission_margin_ms);
  EXPECT_EQ(4000u, freshness->retention_ms);
  EXPECT_EQ(250u, freshness->observation_age_ms);
  EXPECT_EQ(150u, freshness->refresh_lag_ms);
  EXPECT_NE(std::string::npos, renderPrometheus(response).find("luxir_storage_refresh_lag_seconds"));
}

TEST_F(SnapshotFreshnessTest, FailedStateAndCatalogReadsNeverRenewFreshness) {
  auto dir = writer->getCollection("main")->getShard()->getDirectory();
  auto catalog = writer->collections().storage().directory(StorageRoot::AUTHORITATIVE, "t/t0");
  for (auto [file, name] : {std::pair{dir, "STATE"}, std::pair{catalog, "CATALOG"}}) {
    auto saved = file->readAll(name).value();
    auto before = manager().freshnessStats().observations;
    file->publishFile(name, std::as_bytes(std::span("{", 1)), Directory::PublishMode::REPLACE);
    timeMs += 1500;
    refresh();
    EXPECT_EQ(before, manager().freshnessStats().observations);
    expectStale();
    file->publishFile(name, std::as_bytes(std::span(saved)), Directory::PublishMode::REPLACE);
    refresh();
    EXPECT_TRUE(manager().freshnessStats().admissible);
  }
  EXPECT_EQ(2u, manager().freshnessStats().failures);
}

TEST_F(SnapshotFreshnessTest, BoundRequestKeepsItsSnapshotAfterNewCommitAndStaleAdmission) {
  auto req = localReq(reader->getSearchEngine());
  req->reader = manager().getReader();
  auto bound = req->reader;
  CollectionHelper h(*writer, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "two"), UpdateMessage::COMMIT).success);
  refresh();
  EXPECT_EQ(2, manager().getReader()->liveDocs());
  EXPECT_NE(bound, manager().getReader());
  timeMs += 1500;
  expectStale();
  req->topDocs("hits").allQuery(); req->execute(-2);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(bound, req->reader);
  EXPECT_EQ(1, req->reader->liveDocs());
}

TEST_F(SnapshotFreshnessTest, RegressingStateDoesNotRollBackOrRenewTheInstalledReader) {
  auto dir = writer->getCollection("main")->getShard()->getDirectory();
  auto previous = dir->readAll("STATE").value();
  CollectionHelper h(*writer, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "two"), UpdateMessage::COMMIT).success);
  auto latest = dir->readAll("STATE").value();
  refresh();
  auto installed = manager().snapshot();
  dir->publishFile("STATE", std::as_bytes(std::span(previous)), Directory::PublishMode::REPLACE);
  auto restore = scope_guard([&] { dir->publishFile("STATE", std::as_bytes(std::span(latest)), Directory::PublishMode::REPLACE); });
  timeMs += 1500;
  refresh();
  EXPECT_EQ(installed, manager().snapshot());
  EXPECT_EQ(1u, manager().freshnessStats().failures);
  expectStale();
}

TEST_F(SnapshotFreshnessTest, CommitsDuringOpenDoNotStarveRefresh) {
  CollectionHelper h(*writer, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "two"), UpdateMessage::COMMIT).success);
  auto* registry = &reader->getCollection("main")->getShard()->getSnapshots();
  Signal::listen("sharedSnapshotConfirming", [&](void* source, void*, void*) -> void* {
    if (source == registry) { EXPECT_TRUE(h.index(flatdoc("id", "three"), UpdateMessage::COMMIT).success); }
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("sharedSnapshotConfirming"); });
  refresh();
  EXPECT_EQ(2, manager().getReader()->liveDocs());
  EXPECT_TRUE(manager().freshnessStats().admissible);
  Signal::unlisten("sharedSnapshotConfirming");
  refresh();
  EXPECT_EQ(3, manager().getReader()->liveDocs());
}

TEST_F(SnapshotFreshnessTest, ReplacedIncarnationCannotRenewOldAdmission) {
  auto old = reader->getCollection("main");
  auto bound = old->getReaderManager().getReader();
  writer->deleteCollection("main");
  CollectionHelper h(*writer, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "replacement"), UpdateMessage::COMMIT).success);
  refresh();
  EXPECT_NE(old, reader->getCollection("main"));
  EXPECT_TRUE(old->getReaderManager().isClosed());
  EXPECT_THROW(old->getReaderManager().getReader(), ApiError);
  EXPECT_NE(bound->incarnation(), manager().getReader()->incarnation());
  EXPECT_EQ(1, bound->liveDocs());
}

TEST_F(SnapshotFreshnessTest, SupersededObservationDoesNotRenewTheOldManager) {
  auto old = reader->getCollection("main");
  auto* registry = &old->getShard()->getSnapshots();
  auto count = old->getReaderManager().freshnessStats().observations;
  std::promise<void> entered, resume;
  auto gate = resume.get_future().share();
  bool released = false;
  Signal::listen("sharedSnapshotConfirming", [&, gate](void* source, void*, void*) -> void* {
    if (source == registry) { entered.set_value(); gate.wait(); }
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    if (!released) resume.set_value();
    Signal::unlisten("sharedSnapshotConfirming");
  });
  auto pending = reader->collections().refreshSharedStorage(reader->getControlExecutor());
  entered.get_future().wait();
  writer->deleteCollection("main");
  CollectionHelper h(*writer, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "replacement"), UpdateMessage::COMMIT).success);
  timeMs += 1500;
  resume.set_value(); released = true;
  pending.get();
  EXPECT_EQ(count, old->getReaderManager().freshnessStats().observations);
  expectStale();
  Signal::unlisten("sharedSnapshotConfirming");
  refresh();
  EXPECT_TRUE(old->getReaderManager().isClosed());
  EXPECT_TRUE(manager().freshnessStats().admissible);
}

TEST_F(SnapshotFreshnessTest, QueuedObservationDoesNotExtendTheMargin) {
  std::promise<void> resume;
  auto gate = resume.get_future().share();
  auto release = scope_guard([&] { resume.set_value(); });
  // Occupy both real control threads; admission must reject without waiting for them.
  std::latch running(2);
  for (int i = 0; i < 2; ++i) reader->getControlExecutor().enqueue([&, gate] { running.count_down(); gate.wait(); });
  running.wait();
  auto pending = reader->collections().refreshSharedStorage(reader->getControlExecutor());
  timeMs += 1500;
  expectStale();
  EXPECT_EQ(std::future_status::timeout, pending.wait_for(1ms));
}

TEST_F(SnapshotFreshnessTest, SlowObservationIsDatedFromItsStart) {
  auto* registry = &reader->getCollection("main")->getShard()->getSnapshots();
  Signal::listen("sharedSnapshotObserved", [&](void* source, void*, void*) -> void* {
    if (source == registry) timeMs += 1500;
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("sharedSnapshotObserved"); });
  refresh();
  EXPECT_EQ(1500u, manager().freshnessStats().ageMs);
  expectStale();
}

TEST_F(SnapshotFreshnessTest, PeriodicControlObservationKeepsAnIdleIndexFresh) {
  reader.reset();
  auto cfg = config(true); cfg.store.refresh_poll_ms = 5;
  reader = std::make_unique<LuxirNode>(cfg, LuxirNode::Mode::SERVE, clock());
  auto count = manager().freshnessStats().observations;
  auto original = manager().getReader();
  timeMs += 500;
  auto deadline = std::chrono::steady_clock::now() + 2s;
  auto renewed = [&] {
    auto stats = manager().freshnessStats();
    return stats.observations > count && stats.ageMs == 0;
  };
  while (!renewed() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
  EXPECT_TRUE(renewed());
  EXPECT_EQ(original, manager().getReader());
}

TEST_F(SnapshotFreshnessTest, PolicyOrderingAndLocalOptOut) {
  auto local = LuxirTest::luxirNode->collections().storage().freshness;
  EXPECT_FALSE(local.enabled());
  EXPECT_FALSE(LuxirTest::luxirNode->getCollection("main")->getReaderManager().freshnessStats().policy.enabled());
  reader.reset();
  for (auto values : {std::array<int64_t, 3>{0, 100, 1000}, {100, 100, 1000}, {10, 1000, 1000}, {10, 100, 0}}) {
    auto cfg = config(true);
    cfg.store.refresh_poll_ms = values[0]; cfg.store.refresh_margin_ms = values[1]; cfg.store.retention_ms = values[2];
    EXPECT_THROW(LuxirNode node(cfg, LuxirNode::Mode::PULL), std::invalid_argument);
  }
  auto cfg = config(true);
  cfg.store.refresh_poll_ms = cfg.store.refresh_margin_ms = -1;
  reader = std::make_unique<LuxirNode>(cfg, LuxirNode::Mode::PULL, clock());
  EXPECT_EQ(1000ms, reader->collections().storage().freshness.poll);
  EXPECT_EQ(2000ms, reader->collections().storage().freshness.margin);
  reader.reset();
  cfg.store.backend = "fs";
  reader = std::make_unique<LuxirNode>(cfg, LuxirNode::Mode::SERVE, clock());
  EXPECT_FALSE(reader->collections().storage().freshness.enabled());
  timeMs += 100'000;
  EXPECT_NO_THROW(manager().getReader());
}

TEST_F(SnapshotFreshnessTest, SearchWaitsForTheReopenInProgress) {
  auto& readers = manager();
  auto waits = [&] { return readers.metrics->counts().activities[metricActivity(MetricStage::READER_WAIT)].started; };
  auto base = waits();
  readers.testSetFilterCache(std::make_shared<FilterCache>(FilterCacheConfig{}));
  SignalGate held("indexReaderOpened", 1, 1, &readers);
  auto opener = std::async(std::launch::async, [&] { return readers.getReader(); });
  ASSERT_TRUE(held.wait());
  auto waiter = std::async(std::launch::async, [&] { return readers.getReader(); });
  for (int i = 0; i < 10000 && waits() == base; i++) std::this_thread::sleep_for(1ms);
  EXPECT_EQ(base + 1, waits());
  held.open();
  auto fresh = opener.get();
  EXPECT_EQ(fresh, waiter.get());
}

TEST_F(SnapshotFreshnessTest, PastDeadlineSearchNeverAdmitsAnOlderReader) {
  auto original = manager().getReader();
  CollectionHelper h(*writer, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "two"), UpdateMessage::COMMIT).success);
  refresh();
  manager().indexReader.store(original);
  try {
    manager().getReader(0, std::chrono::steady_clock::now());
    ADD_FAILURE() << "expected reader_opening";
  } catch (const ApiError& e) {
    EXPECT_EQ("reader_opening", e.code);
  }
  EXPECT_EQ(2, manager().getReader()->liveDocs());
}
