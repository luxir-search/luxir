// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "spdlog/sinks/ostream_sink.h"
#include "luxir/store/OperationReadScope.h"
#include "test/StorageTestUtils.h"
#include <gtest/gtest.h>
#include <chrono>
#include <functional>
#include <thread>
#include <latch>
#include <set>
#include <utility>
#include "luxir/util/Signal.h"
#include <filesystem>
#include "test/TestUtils.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/DelegatingDirectory.h"
#include "test/LuxirTest.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

class CommitSnapshotTest : public LuxirTest {};

TEST_F(CommitSnapshotTest, retentionUsesTheLastReferenceAndSurvivesPinLimits) {
  RAMDir dir;
  auto time = CommitSnapshotRegistry::Clock::now(), start = time;
  CommitSnapshotRegistry snapshots(reserveIncarnation(dir), {}, [&] { return time; }, {}, "t0", 100ms);
  IndexWriter writer(snapshots);
  auto first = snapshots.acquire();
  writer.commit();
  auto second = snapshots.snapshot();
  ASSERT_GT(second->id.index_gen, first->id.index_gen);
  ASSERT_EQ(first->files, second->files);
  time += 10ms;
  writer.setSchema(Schema::createDefaultSchema());
  auto third = snapshots.snapshot();
  snapshots.setPolicy({1ms, 0});
  EXPECT_EQ(0u, snapshots.stats().budgetDrops);
  EXPECT_FALSE(snapshots.reclaimOldestPin());
  auto firstExpiry = start + 100ms;
  auto secondExpiry = start + 110ms;
  time = firstExpiry;
  snapshots.expire();
  EXPECT_EQ(0u, snapshots.stats().pins);
  EXPECT_FALSE(dir.openFile(first->manifestName()));
  EXPECT_TRUE(dir.openFile(second->manifestName()));
  for (const auto& file : first->files) EXPECT_TRUE(dir.openFile(file.name));
  auto old = snapshots.resolve(first->bytes); // Its schema still opens after pin expiry.
  EXPECT_EQ(0, IndexReader(dir, *old).liveDocs());
  time = secondExpiry - 1us;
  snapshots.expire();
  for (const auto& file : second->files) EXPECT_TRUE(dir.openFile(file.name));
  time = secondExpiry;
  snapshots.expire();
  EXPECT_FALSE(dir.openFile(second->manifestName()));
  for (const auto& file : second->files) EXPECT_FALSE(dir.openFile(file.name));
  for (const auto& file : third->files) EXPECT_TRUE(dir.openFile(file.name));
}

TEST_F(CommitSnapshotTest, startupRetainsAllHistoryForAFullWindow) {
  RAMDir dir;
  std::shared_ptr<const CommitSnapshot> first, second, third;
  {
    CommitSnapshotRegistry snapshots(reserveIncarnation(dir), {}, CommitSnapshotRegistry::Clock::now, {}, "t0", 1h);
    IndexWriter writer(snapshots);
    first = snapshots.snapshot();
    writer.setSchema(Schema::createDefaultSchema());
    second = snapshots.snapshot();
    writer.setSchema(Schema::createDefaultSchema());
    third = snapshots.snapshot();
  }
  ASSERT_TRUE(dir.openFile(first->manifestName())); // Closing preserves time holds.
  auto time = CommitSnapshotRegistry::Clock::now(), start = time;
  CommitSnapshotRegistry snapshots(dir, {}, [&] { return time; }, {}, "t0", 100ms);
  IndexWriter reopened(snapshots);
  time = start + 100ms - 1us;
  snapshots.expire();
  for (const auto& old : {first, second}) {
    EXPECT_TRUE(dir.openFile(old->manifestName()));
    for (const auto& file : old->files) EXPECT_TRUE(dir.openFile(file.name));
  }
  time = start + 100ms;
  snapshots.expire();
  for (const auto& old : {first, second}) {
    EXPECT_FALSE(dir.openFile(old->manifestName()));
    for (const auto& file : old->files) EXPECT_FALSE(dir.openFile(file.name));
  }
  EXPECT_TRUE(dir.openFile(third->manifestName()));
  for (const auto& file : third->files) EXPECT_TRUE(dir.openFile(file.name));
}

namespace {
struct ManifestReads : DelegatingDirectory {
  std::set<std::string> roots;
  using DelegatingDirectory::DelegatingDirectory;
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    if (name.starts_with(Manifest::kPrefix)) roots.emplace(name);
    return delegate->openFile(name, options);
  }
};
}

TEST_F(CommitSnapshotTest, writerOpenHoldsHistoryWithoutReadingIt) {
  auto store = std::make_shared<RAMDir>();
  std::vector<std::shared_ptr<const CommitSnapshot>> commits;
  {
    CommitSnapshotRegistry snapshots(reserveIncarnation(*store), {}, CommitSnapshotRegistry::Clock::now, {}, "t0", 1h);
    IndexWriter writer(snapshots);
    for (int i = 0; i < 40; i++) {
      writer.setSchema(Schema::createDefaultSchema());
      commits.push_back(snapshots.snapshot());
    }
  }
  auto current = commits.back();
  commits.pop_back();
  // Left by a crash before publication; it has no commit to be found through.
  auto stray = Manifest::name(current->id.index_gen + 1, 1);
  store->finishFile(*store->createFile(stray));
  auto time = CommitSnapshotRegistry::Clock::now(), start = time;
  ManifestReads dir(store);
  {
    CommitSnapshotRegistry snapshots(dir, {}, [&] { return time; }, {}, "t0", 100ms);
    IndexWriter reopened(snapshots);
    EXPECT_EQ(std::set{current->manifestName()}, dir.roots);
  }
  // Closed before the window ended: the next open finds the same files.
  time = start + 50ms;
  dir.roots.clear();
  CommitSnapshotRegistry snapshots(dir, {}, [&] { return time; }, {}, "t0", 100ms);
  IndexWriter reopened(snapshots);
  EXPECT_EQ(std::set{current->manifestName()}, dir.roots);
  reopened.setSchema(Schema::createDefaultSchema()); // Superseded inside the window.
  time = start + 150ms - 1us;
  snapshots.expire();
  for (const auto& old : commits) {
    EXPECT_TRUE(store->openFile(old->manifestName()));
    for (const auto& file : old->files) EXPECT_TRUE(store->openFile(file.name));
  }
  time = start + 150ms;
  snapshots.expire();
  for (const auto& old : commits) {
    EXPECT_FALSE(store->openFile(old->manifestName()));
    for (const auto& file : old->files) EXPECT_FALSE(store->openFile(file.name));
  }
  EXPECT_FALSE(store->openFile(stray));
  auto latest = snapshots.snapshot();
  EXPECT_TRUE(store->openFile(latest->manifestName()));
  for (const auto& file : latest->files) EXPECT_TRUE(store->openFile(file.name));
}

TEST_F(CommitSnapshotTest, laterSweepsDoNotRenewHistory) {
  RAMDir dir;
  auto time = CommitSnapshotRegistry::Clock::now();
  CommitSnapshotRegistry snapshots(reserveIncarnation(dir), {}, [&] { return time; }, {}, "t0", 100ms);
  IndexWriter writer(snapshots);
  auto first = snapshots.snapshot();
  writer.setSchema(Schema::createDefaultSchema());
  for (int i = 0; i < 3; i++) {
    time += 40ms;
    snapshots.sweepOrphans();
  }
  snapshots.expire();
  EXPECT_FALSE(dir.openFile(first->manifestName()));
  EXPECT_TRUE(dir.openFile(snapshots.snapshot()->manifestName()));
}

namespace {
struct ManifestDeletesFail : DelegatingDirectory {
  void retireFile(std::string_view name, std::stop_token owner) override {
    if (name.starts_with(Manifest::kPrefix)) throw FileIOException("injected manifest delete failure");
    delegate->retireFile(name, owner);
  }
  using DelegatingDirectory::DelegatingDirectory;
};

struct HistoryReadFailsOnce : DelegatingDirectory {
  int readsUntilFailure = 0;
  using DelegatingDirectory::DelegatingDirectory;
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    if (name.starts_with(Manifest::kPrefix) && readsUntilFailure && --readsUntilFailure == 0) {
      throw FileIOException("injected manifest read failure");
    }
    return delegate->openFile(name, options);
  }
};
}

TEST_F(CommitSnapshotTest, rediscoveredManifestsDoNotExtendSharedFileHold) {
  LuxirNode node;
  CollectionHelper h(node, "main");
  auto writer = h.getIndexWriter();
  auto store = std::make_shared<RAMDir>();
  ManifestDeletesFail dir(store);
  auto time = CommitSnapshotRegistry::Clock::now();
  CommitSnapshotRegistry snapshots(reserveIncarnation(dir), {}, [&] { return time; }, {}, "t0", 100ms);
  auto advance = [&] {
    auto next = writer->snapshots.snapshot();
    for (const auto& file : next->files) {
      if (!store->openFile(file.name)) store->linkFile(writer->dir, file.name);
    }
    snapshots.commit(next, {});
    snapshots.sweepOrphans();
    return next;
  };
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto first = advance();
  ASSERT_TRUE(writer->commit());
  auto second = advance();
  ASSERT_NE(first->manifestName(), second->manifestName());
  ASSERT_EQ(first->files, second->files);
  auto file = std::ranges::find_if(first->files, [](const auto& file) { return Manifest::segmentDataFile(file.name); });
  ASSERT_NE(first->files.end(), file);
  const auto& name = file->name;
  time += 10ms;
  ASSERT_TRUE(h.deleteById("a", UpdateMessage::COMMIT).success);
  auto current = advance();
  ASSERT_FALSE(std::ranges::contains(current->files, name, &FileDescriptor::name));
  time += 90ms;
  snapshots.sweepOrphans();
  EXPECT_TRUE(store->openFile(name));
  time += 10ms;
  snapshots.sweepOrphans();
  EXPECT_FALSE(store->openFile(name));
  EXPECT_TRUE(store->openFile(first->manifestName()));
  EXPECT_TRUE(store->openFile(second->manifestName()));
}

TEST_F(CommitSnapshotTest, historyImportResumesWithinOriginalWindow) {
  auto store = std::make_shared<RAMDir>();
  HistoryReadFailsOnce dir(store);
  std::string first, second;
  {
    CommitSnapshotRegistry snapshots(reserveIncarnation(dir), {}, CommitSnapshotRegistry::Clock::now, {}, "t0", 1h);
    IndexWriter writer(snapshots);
    first = snapshots.snapshot()->manifestName();
    writer.setSchema(Schema::createDefaultSchema());
    second = snapshots.snapshot()->manifestName();
    writer.setSchema(Schema::createDefaultSchema());
  }
  auto time = CommitSnapshotRegistry::Clock::now();
  CommitSnapshotRegistry snapshots(dir, {}, [&] { return time; }, {}, "t0", 100ms);
  snapshots.openLocalSnapshot();
  dir.readsUntilFailure = 2;
  EXPECT_THROW(snapshots.sweepOrphans(), FileIOException);
  time += 40ms;
  snapshots.sweepOrphans();
  time += 59ms;
  snapshots.sweepOrphans();
  EXPECT_TRUE(store->openFile(first));
  EXPECT_TRUE(store->openFile(second));
  time += 1ms;
  snapshots.sweepOrphans();
  EXPECT_FALSE(store->openFile(first));
  EXPECT_FALSE(store->openFile(second));
}

TEST_F(CommitSnapshotTest, stalledStatePublicationDoesNotConsumeRetention) {
  auto path = std::filesystem::temp_directory_path() / "luxir-retention-publication";
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  FSDirFactory factory(path);
  auto dir = factory.directory(StorageRoot::AUTHORITATIVE, "index");
  auto time = CommitSnapshotRegistry::Clock::now();
  CommitSnapshotRegistry snapshots(reserveIncarnation(*dir), {}, [&] { return time; }, {}, "t0", 20ms);
  IndexWriter writer(snapshots);
  auto previous = snapshots.snapshot();
  bool stalled = false;
  Signal::listen("publishSynced", [&](void*, void* value, void*) -> void* {
    if (*(std::string_view*)value == "STATE") {
      stalled = true;
      std::this_thread::sleep_for(60ms);
      time += 60ms;
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("publishSynced"); });
  writer.commit();
  ASSERT_TRUE(stalled);
  time += 20ms - 1us;
  snapshots.expire();
  EXPECT_TRUE(dir->openFile(previous->manifestName()));
  time += 1us;
  snapshots.expire();
  EXPECT_FALSE(dir->openFile(previous->manifestName()));
}

TEST_F(CommitSnapshotTest, slowTransferSurvivesDeletesAndMerge) {
  auto path = std::filesystem::temp_directory_path() / "luxir-snapshot-transfer";
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  ASSERT_TRUE(h.indexAll({flatdoc("id", "a"), flatdoc("id", "b"), flatdoc("id", "c")},
                        UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.deleteById("a", UpdateMessage::COMMIT).success);
  auto pin = w->snapshots.acquire();
  ASSERT_TRUE(h.deleteById("b", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.index(flatdoc("id", "d"), UpdateMessage::COMMIT, 1).success);
  ASSERT_EQ(1u, w->snapshots.readers.getReader()->segments().size());
  uint64_t bytes = 0;
  for (const auto& desc : pin->files) {
    auto file = w->snapshots.openFile(pin->id, desc.name);
    OperationReadScope holdReads;
    auto hold = holdReads.scope.pin(ReadPart(*file, 0, file->size(), PartKind::CONTROL).whole());
    auto data = hold;
    EXPECT_EQ(desc.xxh3, XXH3_64bits(data.data(), data.size()));
    EXPECT_TRUE(w->snapshots.touch(pin->id, data.size()));
    bytes += desc.size;
  }
  for (const auto& file : pin->files) {
    if (std::ranges::find(w->snapshots.snapshot()->files, file) != w->snapshots.snapshot()->files.end()) bytes -= file.size;
  }
  EXPECT_EQ(bytes, w->snapshots.stats().retainedBytes);
  auto names = pin->files;
  auto inFlight = w->snapshots.openFile(pin->id, names.front().name);
  w->snapshots.testEvictOldest();
  EXPECT_EQ(0u, w->snapshots.stats().retainedBytes);
  for (const auto& file : names) {
    bool current = std::ranges::find(w->snapshots.snapshot()->files, file) != w->snapshots.snapshot()->files.end();
    EXPECT_EQ(current, w->dir.openFile(file.name) != nullptr);
  }
  OperationReadScope holdReads;
  auto hold = holdReads.scope.pin(ReadPart(*inFlight, 0, inFlight->size(), PartKind::CONTROL).whole());
  auto data = hold;
  EXPECT_EQ(names.front().xxh3, XXH3_64bits(data.data(), data.size()));
  expectValidInventory(w->dir, *readDurableIndexInfo(w->dir));
}

TEST_F(CommitSnapshotTest, budgetCountsUniqueRetiredBytesAndEvictsOldest) {
  LuxirNode node;
  CollectionHelper h(node, "main");
  auto w = h.getIndexWriter();
  w->snapshots.setPolicy({60s, 0});
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto first = w->snapshots.acquire();
  auto second = w->snapshots.acquire();
  EXPECT_EQ(0u, w->snapshots.stats().retainedBytes); // current never counts
  auto desc = first->files.front();
  auto inFlight = w->snapshots.openFile(first->id, desc.name);
  w->snapshots.setPolicy({60s, UINT64_MAX});
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT, 1).success);
  uint64_t bytes = 0;
  for (const auto& file : first->files) {
    if (std::ranges::find(w->snapshots.snapshot()->files, file) == w->snapshots.snapshot()->files.end()) bytes += file.size;
  }
  EXPECT_EQ(bytes, w->snapshots.stats().retainedBytes); // not twice the bytes
  auto current = w->snapshots.acquire();
  w->snapshots.setPolicy({60s, bytes - 1});
  EXPECT_EQ(1u, w->snapshots.stats().budgetDrops);
  EXPECT_EQ(1u, w->snapshots.stats().pins);
  EXPECT_FALSE(w->snapshots.touch(first->id, 1));
  EXPECT_THROW(w->snapshots.openFile(second->id, desc.name), SnapshotExpiredError);
  OperationReadScope holdReads;
  auto hold = holdReads.scope.pin(ReadPart(*inFlight, 0, inFlight->size(), PartKind::CONTROL).whole()); // eviction never interrupts an already-open file
  auto data = hold;
  EXPECT_EQ(desc.xxh3, XXH3_64bits(data.data(), data.size()));
  EXPECT_NE(nullptr, w->snapshots.openFile(current->id, current->files.front().name));
}

TEST_F(CommitSnapshotTest, idleExpiryIsLazyAndOnlyBytesRenew) {
  RAMDir dir;
  auto time = CommitSnapshotRegistry::Clock::now();
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir), {}, [&] { return time; });
  IndexWriter writer(snapshots);
  snapshots.setPolicy({100ms, UINT64_MAX});
  auto first = snapshots.acquire();
  writer.setSchema(Schema::createDefaultSchema());
  auto active = snapshots.acquire();
  time += 60ms;
  EXPECT_TRUE(snapshots.touch(first->id, 0));
  EXPECT_TRUE(snapshots.touch(active->id, 1));
  time += 40ms;
  EXPECT_EQ(1u, snapshots.stats().idleDrops);
  EXPECT_FALSE(snapshots.touch(first->id, 1));
  EXPECT_TRUE(snapshots.touch(active->id, 0));
  time += 60ms;
  EXPECT_EQ(2u, snapshots.stats().idleDrops);
  EXPECT_EQ(0u, snapshots.stats().pins);
}

TEST_F(CommitSnapshotTest, reacquireRenewsSharedPin) {
  RAMDir dir;
  auto time = CommitSnapshotRegistry::Clock::now();
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir), {}, [&] { return time; });
  IndexWriter writer(snapshots);
  snapshots.setPolicy({100ms, UINT64_MAX});
  auto first = snapshots.acquire();
  time += 90ms;
  EXPECT_EQ(first, snapshots.acquire());
  time += 90ms;
  EXPECT_EQ(1u, snapshots.stats().pins);
  time += 10ms;
  EXPECT_EQ(0u, snapshots.stats().pins);
}

TEST_F(CommitSnapshotTest, currentSnapshotsAreFreeAndRetiredSchemasConsumeBudget) {
  LuxirNode node;
  CollectionHelper h(node, "main");
  auto w = h.getIndexWriter();
  w->snapshots.setPolicy({60s, 0});
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto pin = w->snapshots.acquire();
  std::ostringstream log;
  {
    auto previous = spdlog::default_logger();
    auto gap = logs::settings().rateLimitMs.exchange(0);
    auto restore = scope_guard([&] {
      spdlog::set_default_logger(previous);
      logs::settings().rateLimitMs = gap;
    });
    spdlog::set_default_logger(std::make_shared<spdlog::logger>(
        "captured", std::make_shared<spdlog::sinks::ostream_sink_mt>(log)));
    w->setSchema(Schema::createDefaultSchema());
  }
  EXPECT_NE(std::string::npos, log.str().find("pin-retained-bytes")) << log.str();
  auto reader = w->snapshots.readers.getReader();
  EXPECT_NE(pin->id.index_gen, reader->commitId());
  EXPECT_EQ(1u, w->snapshots.stats().budgetDrops);
  EXPECT_EQ(0u, w->snapshots.stats().retainedBytes);
  EXPECT_FALSE(w->dir.openFile(pin->schema->file.name));
  EXPECT_THROW(w->snapshots.openFile(pin->id, "../write.lock"), ApiError);
  w->snapshots.testEvictOldest();
  EXPECT_THROW(w->snapshots.openFile(pin->id, pin->files.front().name), SnapshotExpiredError);
  EXPECT_EQ(1, reader->liveDocs());
}

TEST_F(CommitSnapshotTest, writerlessManagerInstallsExplicitSnapshots) {
  LuxirNode node;
  CollectionHelper h(node, "main");
  auto w = h.getIndexWriter();
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto pin = w->snapshots.acquire();
  RAMDir follower;
  for (const auto& desc : pin->files) {
    auto input = w->snapshots.openFile(pin->id, desc.name);
    OperationReadScope holdReads;
    auto hold = holdReads.scope.pin(ReadPart(*input, 0, input->size(), PartKind::CONTROL).whole());
    auto bytes = hold;
    auto file = follower.createFile(desc.name);
    OutputStream out(file.get());
    out.write(bytes.data(), bytes.size());
    out.close();
    follower.finishFile(*file);
  }
  CommitSnapshotRegistry installed(follower);
  auto& readers = installed.readers;
  auto snapshot = installed.resolve(pin->bytes);
  installed.publish(snapshot, readers.prepare(*snapshot));
  auto first = readers.getReader();
  EXPECT_EQ(1, first->liveDocs());
  w->setSchema(Schema::createDefaultSchema());
  snapshot = w->snapshots.readers.snapshot();
  installed.publish(snapshot, readers.prepare(*snapshot));
  auto second = readers.getReader(UINT64_MAX);
  EXPECT_NE(first->schema(), second->schema());
  EXPECT_EQ(&first->segments()[0], &second->segments()[0]);
  EXPECT_EQ(pin->schema->gen_, first->schema()->gen_);
  EXPECT_EQ(w->snapshots.readers.snapshot()->schema, second->schema());
  ASSERT_TRUE(h.index(flatdoc("id", "missing"), UpdateMessage::COMMIT).success);
  EXPECT_THROW(readers.prepare(*w->snapshots.readers.snapshot()), std::exception);
  EXPECT_EQ(second, readers.getReader()); // a failed install leaves the old view serving
}

TEST_F(CommitSnapshotTest, restartReclaimsFilesOfLostPins) {
  RAMDir persisted;
  {
    LuxirNode node;
    CollectionHelper h(node, "main");
    auto w = h.getIndexWriter();
    ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
    auto pin = w->snapshots.acquire();
    ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT, 1).success);
    ASSERT_GT(w->snapshots.stats().retainedBytes, 0u);
    // Capture the real directory before orderly shutdown releases pins.
    std::vector<Directory::FileInfo> files;
    w->dir.listFiles(files);
    for (const auto& info : files) {
      auto input = w->dir.openFile(info.name);
      OperationReadScope holdReads;
      auto hold = holdReads.scope.pin(ReadPart(*input, 0, input->size(), PartKind::CONTROL).whole());
      auto bytes = hold;
      auto file = persisted.createFile(info.name);
      OutputStream out(file.get());
      out.write(bytes.data(), bytes.size());
      out.close();
      persisted.finishFile(*file);
    }
  }
  auto before = persisted.totalBytes();
  CommitSnapshotRegistry reopenedSnapshots(persisted);
  IndexWriter reopened(reopenedSnapshots);
  EXPECT_LT(persisted.totalBytes(), before);
  EXPECT_EQ(2, reopened.snapshots.readers.getReader()->liveDocs());
  EXPECT_EQ(0u, reopened.snapshots.stats().pins);
  expectValidInventory(persisted, *readDurableIndexInfo(persisted));
}

TEST_F(CommitSnapshotTest, droppedPinCannotUnlinkRecreatedCollection) {
  auto path = std::filesystem::temp_directory_path() / "luxir-pin-recreation";
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  LuxirNode node(config);
  CollectionHelper old(node, "main");
  auto writer = old.getIndexWriter();
  ASSERT_TRUE(old.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success);
  auto pin = writer->snapshots.acquire();
  auto name = pin->files.front().name;
  ASSERT_TRUE(old.index(flatdoc("id", "merged"), UpdateMessage::COMMIT, 1).success);
  std::latch collected(1), resume(1);
  Signal::listen("snapshotPinDropped", [&](void* source, void*, void*) -> void* {
    if (source == &writer->snapshots) {
      collected.count_down();
      resume.wait();
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("snapshotPinDropped"); });
  std::thread release([&] { writer->snapshots.testEvictOldest(); });
  collected.wait();
  node.deleteCollection("main");
  CollectionHelper fresh(node, "main");
  auto result = fresh.index(flatdoc("id", "new"), UpdateMessage::COMMIT);
  resume.count_down();
  release.join();
  Signal::unlisten("snapshotPinDropped");
  ASSERT_TRUE(result.success);
  auto current = fresh.getIndexWriter();
  EXPECT_NE(nullptr, current->dir.openFile(name));
  EXPECT_EQ(1, fresh.collection().getReaderManager().getReader()->liveDocs());
}

TEST_F(CommitSnapshotTest, twoRequestsShareOnePin) {
  LuxirNode node;
  CollectionHelper h(node, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto& snapshots = h.collection().getShard()->getSnapshots();
  auto first = snapshots.acquire();
  auto id = first->id;
  auto name = first->files.front().name;
  first.reset(); // End of the snapshot request does not release the pin.
  auto second = snapshots.acquire();
  EXPECT_EQ(id, second->id);
  EXPECT_EQ(1u, snapshots.stats().pins);
  EXPECT_NE(nullptr, snapshots.openFile(id, name));
  EXPECT_TRUE(snapshots.touch(second->id, 1));
  snapshots.testEvictOldest();
  EXPECT_THROW(snapshots.openFile(second->id, name), SnapshotExpiredError);
}

TEST_F(CommitSnapshotTest, concurrentBudgetEviction) {
  LuxirNode node;
  CollectionHelper h(node, "main");
  auto& snapshots = h.collection().getShard()->getSnapshots();
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto first = snapshots.acquire();
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT, 1).success);
  std::latch start(2);
  std::thread release([&] { start.count_down(); start.wait(); snapshots.testEvictOldest(); });
  start.count_down();
  start.wait();
  snapshots.setPolicy({60s, 0});
  release.join();
  auto stats = snapshots.stats();
  EXPECT_EQ(0u, stats.pins);
  EXPECT_EQ(0u, stats.retainedBytes);
  EXPECT_LE(stats.budgetDrops, 1u);
  for (const auto& file : first->files) {
    bool current = std::ranges::find(snapshots.snapshot()->files, file) != snapshots.snapshot()->files.end();
    EXPECT_EQ(current, snapshots.dir.openFile(file.name) != nullptr);
  }
  expectValidInventory(snapshots.dir, *readDurableIndexInfo(snapshots.dir));
}

TEST_F(CommitSnapshotTest, fallbackDoesNotSweepNewestFiles) {
  LuxirNode node;
  CollectionHelper h(node, "main");
  auto writer = h.getIndexWriter();
  writer->setMergeFactor(100);
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto previous = writer->snapshots.snapshot();
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  auto newest = writer->snapshots.snapshot();
  writer->close();
  writer->dir.publishFile(previous->manifestName(), Manifest::withFooter(*previous->bytes), Directory::PublishMode::REPLACE);
  writer->dir.publishFile(newest->manifestName(), std::as_bytes(std::span("torn", 4)), Directory::PublishMode::REPLACE);
  auto fallback = Manifest::load(writer->dir);
  EXPECT_EQ(previous->id.index_gen, fallback.generation);
  EXPECT_EQ(newest->id.index_gen, fallback.highestGeneration);
  CommitSnapshotRegistry recovered(writer->dir);
  // Recovery must copy into a new incarnation through the catalog. A direct
  // writer cannot change identity inside this directory or sweep its data.
  EXPECT_THROW(IndexWriter{recovered}, std::runtime_error);
  EXPECT_EQ(1, IndexReader(writer->dir).liveDocs());
  for (const auto& desc : newest->files) EXPECT_NE(nullptr, writer->dir.openFile(desc.name));
}

namespace {
class ListCountingDirectory : public DelegatingDirectory {
public:
  std::atomic<int> lists{0};
  std::function<void()> afterNextList;
  using DelegatingDirectory::DelegatingDirectory;
  void listFiles(std::vector<FileInfo>& target) override {
    lists++;
    delegate->listFiles(target);
    if (auto hook = std::exchange(afterNextList, {})) hook();
  }
};
}

// STATE alone selects the root, so a healthy tip loads without a listing; a
// torn tip still falls back to the newest intact generation the listing shows.
TEST_F(CommitSnapshotTest, loadListsOnlyToFallBack) {
  LuxirNode node;
  CollectionHelper h(node, "main");
  auto writer = h.getIndexWriter();
  writer->setMergeFactor(100);
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto previous = writer->snapshots.snapshot();
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  auto newest = writer->snapshots.snapshot();
  auto& catalog = node.collections().catalog();
  ListCountingDirectory dir(catalog.directory(*catalog.current("main")));

  auto healthy = Manifest::load(dir);
  EXPECT_EQ(0, dir.lists.load()) << "a healthy tip was loaded with a listing";
  EXPECT_EQ(newest->id.index_gen, healthy.generation);
  EXPECT_EQ(healthy.generation, healthy.highestGeneration);
  EXPECT_FALSE(healthy.listed);
  // Asked for, the listing is taken once and kept.
  auto names = healthy.listingOf(dir).size();
  EXPECT_GT(names, 0u);
  EXPECT_EQ(names, healthy.listingOf(dir).size());
  EXPECT_EQ(1, dir.lists.load());

  writer->close();
  dir.publishFile(previous->manifestName(), Manifest::withFooter(*previous->bytes), Directory::PublishMode::REPLACE);
  dir.publishFile(newest->manifestName(), std::as_bytes(std::span("torn", 4)), Directory::PublishMode::REPLACE);
  dir.lists = 0;
  auto fallback = Manifest::load(dir);
  EXPECT_EQ(1, dir.lists.load()) << "the fallback did not list exactly once";
  EXPECT_TRUE(fallback.listed);
  EXPECT_EQ(previous->id.index_gen, fallback.generation);
  EXPECT_EQ(newest->id.index_gen, fallback.highestGeneration);
  fallback.listingOf(dir);
  EXPECT_EQ(1, dir.lists.load()) << "the fallback's listing was not reused";
}

TEST_F(CommitSnapshotTest, loadRetriesWhenStateAdvancesDuringFallbackListing) {
  auto store = std::make_shared<RAMDir>();
  CommitSnapshotRegistry snapshots(reserveIncarnation(*store), {}, CommitSnapshotRegistry::Clock::now, {}, "t0", 1h);
  IndexWriter writer(snapshots);
  writer.commit(); // Retention keeps the initial generation available for fallback.
  auto torn = snapshots.snapshot();
  ASSERT_TRUE(store->deleteFile(torn->manifestName()));

  ListCountingDirectory dir(store);
  dir.afterNextList = [&] { writer.commit(); };
  auto loaded = Manifest::load(dir);
  EXPECT_EQ(1, dir.lists.load());
  EXPECT_GT(loaded.generation, torn->id.index_gen);
  EXPECT_EQ(snapshots.snapshot()->id.index_gen, loaded.generation);
}

TEST_F(CommitSnapshotTest, segmentNamesSurviveEmptySnapshotAndRestart) {
  auto path = std::filesystem::temp_directory_path() / "luxir-empty-restart";
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  uint64_t oldSegment = 0;
  std::string incarnation;
  {
    LuxirNode node(config);
    CollectionHelper h(node, "main");
    ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
    auto info = readDurableIndexInfo(h.getIndexWriter()->dir);
    oldSegment = info->segments.front().seg_id;
    incarnation = info->incarnation;
    ASSERT_TRUE(h.deleteById("a", UpdateMessage::COMMIT).success);
    auto empty = readDurableIndexInfo(h.getIndexWriter()->dir);
    ASSERT_TRUE(empty->segments.empty());
    EXPECT_GE(empty->last_seg_id, oldSegment);
  }
  LuxirNode reopened(config);
  CollectionHelper h(reopened, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  auto info = readDurableIndexInfo(h.getIndexWriter()->dir);
  EXPECT_EQ(incarnation, info->incarnation);
  EXPECT_GT(info->segments.front().seg_id, oldSegment);
}

TEST_F(CommitSnapshotTest, storagePressureDropsOldestPin) {
  LuxirConfig config; config.store.ram_limit_mb = 2;
  LuxirNode node(config);
  CollectionHelper first(node, "main"), second(node, "other");
  for (auto* h : {&first, &second}) {
    ASSERT_TRUE(h->index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
    h->collection().getShard()->getSnapshots().acquire();
    ASSERT_TRUE(h->index(flatdoc("id", "b"), UpdateMessage::COMMIT, 1).success);
    h->collection().getReaderManager().getReader();
    h->getIndexWriter()->close(); // Its tasks can still release files after the reply.
  }
  auto& snapshots = first.collection().getShard()->getSnapshots();
  ASSERT_GT(snapshots.stats().retainedBytes, 0);
  auto current = snapshots.acquire();
  Directory::FileCreateOptions options; options.expectedSize = 2 * 1024 * 1024 - node.storageBytes() + 1;
  auto file = snapshots.dir.createFile("download", options);
  EXPECT_EQ(1, snapshots.stats().pins);
  EXPECT_NO_THROW(snapshots.openFile(current->id, current->files.front().name));
  EXPECT_EQ(1, snapshots.stats().budgetDrops);
  EXPECT_EQ(1, second.collection().getShard()->getSnapshots().stats().pins);
  EXPECT_LE(node.storageBytes(), 2 * 1024 * 1024);
}

TEST_F(CommitSnapshotTest, storagePressureSkipsOpenTransfersAndCurrent) {
  LuxirConfig config; config.store.ram_limit_mb = 2;
  LuxirNode node(config);
  CollectionHelper first(node, "main"), second(node, "other");
  std::shared_ptr<InputFile> transfer;
  for (auto* h : {&first, &second}) {
    auto& snapshots = h->collection().getShard()->getSnapshots();
    ASSERT_TRUE(h->index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
    auto old = snapshots.acquire();
    if (h == &first) transfer = snapshots.openFile(old->id, old->files.front().name);
    ASSERT_TRUE(h->index(flatdoc("id", "b"), UpdateMessage::COMMIT, 1).success);
    h->collection().getReaderManager().getReader();
    h->getIndexWriter()->close(); // Its tasks can still release files after the reply.
  }
  auto& snapshots = first.collection().getShard()->getSnapshots();
  snapshots.acquire(); // The current pin must also survive allocation failure.
  auto allocate = [&] {
    Directory::FileCreateOptions options; options.expectedSize = 2 * 1024 * 1024 - node.storageBytes() + 1;
    return snapshots.dir.createFile("download", options);
  };
  auto file = allocate();
  EXPECT_EQ(2, snapshots.stats().pins);
  EXPECT_EQ(0, second.collection().getShard()->getSnapshots().stats().pins);
  file.reset();
  EXPECT_THROW(allocate(), ApiError);
  EXPECT_EQ(2, snapshots.stats().pins);
  transfer.reset();
  EXPECT_NO_THROW(file = allocate());
  EXPECT_EQ(1, snapshots.stats().pins);
}

TEST_F(CommitSnapshotTest, failedSegmentRetirementIsRetried) {
  LuxirNode node;
  CollectionHelper h(node, "main");
  auto writer = h.getIndexWriter();
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto old = writer->snapshots.snapshot();
  bool fail = true;
  Signal::listen("segmentRetirement", [&](void* source, void*, void*) -> void* {
    if (source == writer.get() && std::exchange(fail, false)) throw std::runtime_error("injected retirement failure");
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("segmentRetirement"); });
  ASSERT_TRUE(h.deleteById("a", UpdateMessage::COMMIT).success);
  ASSERT_FALSE(fail);
  for (const auto& file : old->files) EXPECT_TRUE(writer->dir.openFile(file.name)) << file.name;
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  auto current = writer->snapshots.snapshot();
  for (const auto& file : old->files) {
    if (std::ranges::contains(current->files, file.name, &FileDescriptor::name)) continue;
    EXPECT_FALSE(writer->dir.openFile(file.name)) << file.name;
  }
  EXPECT_FALSE(writer->dir.openFile(old->manifestName()));
}

TEST_F(CommitSnapshotTest, base36TmpEpochNamesAreIndexFiles) {
  constexpr uint64_t epoch = 38401;
  auto live = Postings::getLiveDocsFileName(Postings::segmentKey(12, 2), 3, epoch);
  ASSERT_TRUE(live.ends_with(".tmp"));
  for (const auto& file : {live, Manifest::name(3, epoch), Postings::getSourceFileName(1, epoch),
                          Postings::getSegmentOverlayFileName(12, "Geo_Shape.X", 3, 1, 2, epoch)}) {
    EXPECT_TRUE(Manifest::indexFile(file)) << file;
    EXPECT_EQ(epoch, Manifest::fileEpoch(file)) << file;
  }
}

namespace {
struct ManifestDeletesFailWhile : DelegatingDirectory {
  bool failing = false;
  std::string prefix{Manifest::kPrefix};
  using DelegatingDirectory::DelegatingDirectory;
  void retireFile(std::string_view name, std::stop_token owner) override {
    if (failing && name.starts_with(prefix)) throw FileIOException("injected delete failure");
    delegate->retireFile(name, owner);
  }
};
}

TEST_F(CommitSnapshotTest, failedUnlinkIsRetriedUntilItSucceeds) {
  auto ram = std::make_shared<RAMDir>();
  ManifestDeletesFailWhile dir(ram);
  CommitSnapshotRegistry snapshots(reserveIncarnation(dir));
  IndexWriter writer(snapshots);
  auto first = snapshots.snapshot();
  dir.failing = true;
  writer.setSchema(Schema::createDefaultSchema());
  writer.setSchema(Schema::createDefaultSchema());  // its retry fails too
  EXPECT_TRUE(ram->openFile(first->manifestName()));
  dir.failing = false;
  writer.setSchema(Schema::createDefaultSchema());
  EXPECT_FALSE(ram->openFile(first->manifestName()));
  EXPECT_TRUE(ram->openFile(snapshots.snapshot()->manifestName()));
}

// Expiry reached through a pinned open records a failed unlink too.
TEST_F(CommitSnapshotTest, unlinkFailedByPinExpiryIsRetried) {
  auto ram = std::make_shared<RAMDir>();
  ManifestDeletesFailWhile dir(ram);
  auto time = CommitSnapshotRegistry::Clock::now();
  CommitSnapshotRegistry snapshots(reserveIncarnation(dir), {}, [&] { return time; });
  IndexWriter writer(snapshots);
  snapshots.setPolicy({100ms, UINT64_MAX});
  auto old = snapshots.acquire();
  auto name = old->schema->file.name;
  writer.setSchema(Schema::createDefaultSchema());
  ASSERT_TRUE(snapshots.holds(name));
  dir.prefix = name;
  dir.failing = true;
  time += 101ms;
  EXPECT_THROW(snapshots.openFile(old->id, name), SnapshotExpiredError);
  EXPECT_FALSE(snapshots.holds(name));
  EXPECT_TRUE(ram->openFile(name));
  dir.failing = false;
  snapshots.retire({});
  EXPECT_FALSE(ram->openFile(name));
}

namespace {
struct DeletesThrowWhile : RAMDir {
  bool failing = true;
  bool deleteFile(std::string_view name) override {
    if (failing) throw 1;  // not a std::exception
    return RAMDir::deleteFile(name);
  }
  void put(const std::string& name) { finishFile(*createFile(name)); }
};
}

// A failed unlink, whatever it throws, stays recorded until it succeeds:
// newer failures cannot displace it, and retirements rotate through them all.
TEST_F(CommitSnapshotTest, unlinkFailuresStayRecordedUntilTheyGo) {
  LogLevelGuard quiet;
  DeletesThrowWhile dir;
  CommitSnapshotRegistry registry(dir);
  std::vector<std::string> names;
  for (int i = 0; i <= 4096; i++) dir.put(names.emplace_back("f" + std::to_string(i)));
  registry.retire({names.data(), 1});
  registry.retire({names.data() + 1, 4096});  // the last does not fit
  dir.failing = false;
  for (int i = 0; i < 64; i++) registry.retire({});  // 64 retries each
  size_t left = 0;
  for (const auto& name : names) left += dir.openFile(name) != nullptr;
  EXPECT_EQ(1u, left);
  EXPECT_TRUE(dir.openFile(names.back()));
}

// A sweep that finds recorded failures again leaves them to the retry budget.
TEST_F(CommitSnapshotTest, sweepLeavesRecordedFailuresToTheRetryBudget) {
  LogLevelGuard quiet;
  struct : RAMDir {
    bool failing = false;
    int attempts = 0;
    bool deleteFile(std::string_view name) override {
      if (!failing) return RAMDir::deleteFile(name);
      attempts++;
      throw FileIOException("injected delete failure");
    }
  } dir;
  CommitSnapshotRegistry registry(reserveIncarnation(dir));
  IndexWriter writer(registry);
  std::vector<std::string> names;
  for (int i = 0; i < 128; i++) dir.finishFile(*dir.createFile(names.emplace_back(Manifest::name(100 + i, 4))));
  dir.failing = true;
  registry.retire(names);
  ASSERT_EQ(128, dir.attempts);
  dir.attempts = 0;
  registry.sweepOrphans();
  EXPECT_EQ(64, dir.attempts);
}
