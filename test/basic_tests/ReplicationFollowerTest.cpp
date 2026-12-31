// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/LuxirTest.h"
#include "test/StorageTestUtils.h"
#include "test/CollectionHelper.h"
#include "luxir/index/SegmentMerger.h"
#include "luxir/reader/OwnershipShape.h"
#include "test/HttpReq.h"
#include "test/SchemaBuilder.h"
#include "test/NestedTestData.h"
#include "luxir/server/HttpServer.h"
#include "luxir/server/Scrubber.h"
#include "luxir/server/ReplicationFollower.h"
#include "luxir/server/Promotion.h"
#include "luxir/server/ReplicationSource.h"
#include "luxir/server/CommitWaits.h"
#include "luxir/server/ReplicationState.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/CorruptionMarker.h"
#include "luxir/luxir_main.h"
#include <sstream>
#include <filesystem>
#include <fstream>
#include <latch>
#include <future>
#include <deque>
#include <unistd.h>
#include <CLI/CLI.hpp>

namespace luxir::test {
using namespace std::chrono_literals;

class ReplicationFollowerTest : public LuxirTest {
protected:
  std::filesystem::path path;
  LuxirConfig sourceConfig, followerConfig;
  std::unique_ptr<LuxirNode> source, follower;
  std::unique_ptr<HttpServer> sourceServer, followerServer;
  int sourcePort = 0;
  // Replication time for a node started with manualClock(): only advance() moves it,
  // so its floors expire and its failed syncs retry exactly when a test says.
  const LuxirNode::Clock::time_point epoch = LuxirNode::Clock::now();
  std::atomic<int64_t> elapsedMs{0};
  LuxirNode::Now manualClock() { return [this] { return epoch + std::chrono::milliseconds(elapsedMs.load()); }; }
  void advance(std::chrono::milliseconds by) { elapsedMs += by.count(); }
  void SetUp() override {
    LuxirTest::SetUp();
    // Canonical, as the server reports it: macOS reaches its temporary directory through a symlink.
    path = std::filesystem::canonical(std::filesystem::temp_directory_path()) / ("luxir-follower-" + newUuid());
    sourceConfig.store.backend = followerConfig.store.backend = "fs";
    sourceConfig.store.checked_dir.sync = followerConfig.store.checked_dir.sync = "throw";
    sourceConfig.store.data_dir = (path / "source").string();
    followerConfig.store.data_dir = (path / "follower").string();
    sourceConfig.replication.follower_timeout_ms = 1000;
    followerConfig.replication.retry_ms = 10; // reconnect and retry without the production second
    followerConfig.server.http.port = 0; // no fixed listener: a name per process
  }
  void startSource() {
    source = std::make_unique<LuxirNode>(sourceConfig);
    sourceServer = std::make_unique<HttpServer>(*source, 1, sourcePort);
    sourceServer->start();
    sourcePort = sourceServer->getPort();
  }
  void stopSource() { sourceServer.reset(); source.reset(); }
  void startFollower(LuxirNode::Now clock = LuxirNode::Clock::now) {
    followerConfig.replication.source = "http://127.0.0.1:" + std::to_string(sourcePort);
    follower = std::make_unique<LuxirNode>(followerConfig, LuxirNode::Mode::SERVE, std::move(clock));
    followerServer = std::make_unique<HttpServer>(*follower, 1, 0);
    followerServer->start();
  }
  void stopFollower() { followerServer.reset(); follower.reset(); }
  void TearDown() override {
    stopFollower(); stopSource();
    std::filesystem::remove_all(path);
    LuxirTest::TearDown();
  }
  template<class Predicate> bool until(Predicate predicate) {
    auto end = std::chrono::steady_clock::now() + 10s;
    do { if (predicate()) return true; std::this_thread::sleep_for(5ms); } while (std::chrono::steady_clock::now() < end);
    return false;
  }
  bool caughtUp(std::string name = "main") {
    auto target = source->getCollection(name)->getShard()->getSnapshots().snapshot()->id;
    return until([&] {
      try { return follower->getCollection(name)->getShard()->getSnapshots().snapshot()->id == target; }
      catch (const CollectionNotFoundError&) { return false; }
      catch (const CollectionUnavailableError&) { return false; }
    });
  }
  // Serves "main" on the follower, then stops the source and republishes "main" there as a
  // new incarnation sharing the served files. Returns the follower's copy; the source stays stopped.
  std::shared_ptr<Collection> serveThenReplaceIncarnation() {
    startSource(); startFollower();
    { CollectionHelper h(*source, "main"); EXPECT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
    EXPECT_TRUE(caughtUp());
    auto old = follower->getCollection("main");
    stopSource();
    FSDirFactory factory(sourceConfig.store.data_dir);
    TenantCatalog storage(factory, "t0", "test", newUuid());
    storage.adopt();
    auto selected = *storage.current("main");
    storage.activate("main", copySnapshot(storage, "main", selected, Manifest::load(*storage.directory(selected))));
    return old;
  }
  bool caughtUp(const CollectionId& id) {
    auto target = source->getCollection(id)->getShard()->getSnapshots().snapshot()->id;
    return until([&] {
      try { return follower->getCollection(id)->getShard()->getSnapshots().snapshot()->id == target; }
      catch (const CollectionResolutionError&) { return false; }
    });
  }
  bool acknowledged(const CollectionId& id) {
    return until([&] {
      return std::ranges::any_of(source->getReplication().status(), [&](const auto& row) { return row.collection == id; });
    });
  }
  std::string status() { return httpRequest(followerServer->getPort(), http::verb::get, "/_replication/status").body(); }
  bool stateIs(std::string_view state) {
    glz::generic json;
    if (glz::read_json(json, status()) || !json.contains("collections")) return false;
    for (const auto& row : json["collections"].get<glz::generic::array_t>()) if (row["state"].get<std::string>() == state) return true;
    return false;
  }
  std::pair<int, std::string> command(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    std::ostringstream output;
    auto cout = std::cout.rdbuf(output.rdbuf()), cerr = std::cerr.rdbuf(output.rdbuf());
    auto level = spdlog::get_level();
    auto restore = scope_guard([&] { std::cout.rdbuf(cout); std::cerr.rdbuf(cerr); spdlog::set_level(level); });
    int code = luxir_main((int)argv.size(), argv.data(), luxir::addConfiguredPlugins);
    return {code, output.str()};
  }
  std::pair<int, std::string> pull(std::string url = {}) {
    if (url.empty()) url = "http://127.0.0.1:" + std::to_string(sourcePort);
    // Both requested server ports are occupied by the source: pull must not bind.
    return command({"luxir", "--server.http.port", std::to_string(sourcePort),
        "--server.grpc.port", std::to_string(sourcePort), "pull", url, followerConfig.store.data_dir});
  }
  std::pair<int, std::string> promote(std::string dir = {}, std::vector<std::string> options = {}) {
    std::vector<std::string> args{"luxir"};
    args.insert(args.end(), options.begin(), options.end());
    args.insert(args.end(), {"promote", dir.empty() ? followerConfig.store.data_dir : dir});
    return command(std::move(args));
  }
  std::filesystem::path makeLocalUnreadable() {
    auto snapshot = follower->getCollection("main")->getShard()->getSnapshots().snapshot();
    auto id = snapshot->id;
    stopFollower();
    auto dir = path / "follower" / "t" / "t0" / "i" / id.incarnation;
    auto root = dir / snapshot->manifestName();
    std::filesystem::rename(root, root.string() + ".saved");
    // ELOOP is independent of the test process's filesystem privileges.
    std::filesystem::create_symlink(root.filename(), root);
    return dir;
  }
  void exerciseSnapshots() {
    startSource(); startFollower();
    ASSERT_TRUE(caughtUp());
    EXPECT_EQ(0, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
    CollectionHelper h(*source, "main");
    ASSERT_TRUE(h.indexAll({flatdoc("id", "a"), flatdoc("id", "c")}, UpdateMessage::COMMIT).success);
    ASSERT_TRUE(caughtUp());
    auto col = follower->getCollection("main");
    EXPECT_FALSE(col->getShard()->getIndexWriter());
    HttpReq search(followerServer->getPort());
    search.matchQuery("id", "a").withStats().execute();
    EXPECT_EQ(200, search.status()); EXPECT_EQ(1, search.found());
    EXPECT_THROW(follower->createCollection("blocked"), ReadOnlyError);
    EXPECT_THROW(follower->deleteCollection("main"), ReadOnlyError);
    EXPECT_THROW(col->setSchema(col->getSchema()), ReadOnlyError);
    EXPECT_EQ(403, httpRequest(followerServer->getPort(), http::verb::post, "/collections/main/_update", "{\"id\":\"x\"}\n", "application/x-ndjson").result_int());
    ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
    ASSERT_TRUE(caughtUp());
    auto beforeDelete = col->getShard()->getSnapshots().snapshot();
    ASSERT_TRUE(h.deleteById("a", UpdateMessage::COMMIT).success);
    ASSERT_TRUE(caughtUp());
    EXPECT_EQ(2, col->getReaderManager().getReader()->liveDocs());
    auto afterDelete = col->getShard()->getSnapshots().snapshot();
    uint64_t missingBytes = 0;
    for (const auto& file : afterDelete->files) if (std::ranges::find(beforeDelete->files, file) == beforeDelete->files.end()) missingBytes += file.size;
    std::pmr::monotonic_buffer_resource deleteArena;
    api::ReplicationStatus deleteStats;
    follower->getFollower()->stats(deleteStats, deleteArena);
    EXPECT_GT(missingBytes, 0u);
    EXPECT_EQ(missingBytes, deleteStats.collections[0].bytes_downloaded);
    auto previousReader = col->getReaderManager().getReader();
    SchemaBuilder builder; builder.field("extra_s").type = api::FieldDef::FieldClass::STRING;
    h.collection().setSchema(builder.build(h.collection().getSchema().get()));
    ASSERT_TRUE(caughtUp());
    EXPECT_EQ(&previousReader->segments()[0], &col->getReaderManager().getReader()->segments()[0]);
    std::pmr::monotonic_buffer_resource arena;
    api::ReplicationStatus stats;
    follower->getFollower()->stats(stats, arena);
    ASSERT_EQ(1u, stats.collections.size());
    auto installedSchema = col->getSchema();
    EXPECT_EQ(installedSchema->file.size, stats.collections[0].bytes_downloaded);
    EXPECT_NE(nullptr, col->getShard()->getSnapshots().dir.openFile(installedSchema->file.name));
    EXPECT_EQ(h.collection().getSchema()->binding, installedSchema->binding);
    EXPECT_NE(nullptr, installedSchema->getFieldTypePtr("extra_s"));
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    ASSERT_TRUE(h.submit(merge).success);
    ASSERT_TRUE(caughtUp());
    EXPECT_EQ(2, col->getReaderManager().getReader()->liveDocs());
    EXPECT_EQ(200, httpRequest(followerServer->getPort(), http::verb::get, "/_stats?collections=true").result_int());
  }
};

TEST_F(ReplicationFollowerTest, largeFileUsesLargeSocketReads) {
  startSource();
  CollectionHelper h(*source, "main");
  SchemaBuilder builder;
  auto& field = builder.field("payload");
  field.type = api::FieldDef::FieldClass::STRING;
  field.index = api::FieldDef::IndexMode::NONE; field.column = false; field.stored = true;
  h.collection().setSchema(builder.build(h.collection().getSchema().get()));
  std::string payload(8 * 1024 * 1024, 'a');
  uint32_t random = 1;
  for (auto& c : payload) { random = random * 1664525 + 1013904223; c = (char)(' ' + (random >> 24) % 95); }
  ASSERT_TRUE(h.index(flatdoc("id", "a", "payload", payload), UpdateMessage::COMMIT).success);
  size_t reads = 0, bytes = 0;
  auto join = scope_guard([&] { stopFollower(); });
  Signal::listen("replicationBodyRead", [&](void* received, void* length, void*) -> void* {
    if (*(uint64_t*)length >= 1024 * 1024) { reads++; bytes += *(size_t*)received; }
    return nullptr;
  });
  startFollower();
  ASSERT_TRUE(caughtUp());
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  stopFollower();
  ASSERT_GT(reads, 0u);
  EXPECT_GT(bytes, 1024 * 1024u);
  EXPECT_GE(bytes / reads, 32 * 1024u);
}

TEST_F(ReplicationFollowerTest, fewDeletesShipASparseLiveDocsFile) {
  startSource(); startFollower();
  CollectionHelper h(*source, "main");
  std::vector<Doc> docs;
  for (int i = 0; i < 1000; i++) docs.push_back(flatdoc("id", std::to_string(i)));
  ASSERT_TRUE(h.indexAll(std::span<const Doc>(docs), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  auto col = follower->getCollection("main");
  auto before = col->getShard()->getSnapshots().snapshot();
  ASSERT_TRUE(h.deleteById("7", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  // One delete in 1000 docs ships a 28-byte file instead of a 152-byte bitmap.
  std::vector<FileDescriptor> added;
  for (const auto& file : col->getShard()->getSnapshots().snapshot()->files) {
    if (std::ranges::find(before->files, file) == before->files.end()) added.push_back(file);
  }
  ASSERT_EQ(1u, added.size());
  EXPECT_EQ(28u, added[0].size);
  std::pmr::monotonic_buffer_resource arena;
  api::ReplicationStatus stats;
  follower->getFollower()->stats(stats, arena);
  EXPECT_EQ(28u, stats.collections[0].bytes_downloaded);
  EXPECT_EQ(999, col->getReaderManager().getReader()->liveDocs());
  HttpReq search(followerServer->getPort());
  search.matchQuery("id", "7").withStats().execute();
  EXPECT_EQ(200, search.status()); EXPECT_EQ(0, search.found());
}

class ReplicationMatrixTest : public ReplicationFollowerTest,
                              public ::testing::WithParamInterface<std::pair<std::string, std::string>> {
  void SetUp() override {
    ReplicationFollowerTest::SetUp();
    sourceConfig.store.backend = GetParam().first;
    followerConfig.store.backend = GetParam().second;
  }
};

INSTANTIATE_TEST_SUITE_P(Storage, ReplicationMatrixTest,
    ::testing::Values(std::pair<std::string, std::string>{"fs", "fs"}, std::pair<std::string, std::string>{"fs", "ram"},
                      std::pair<std::string, std::string>{"ram", "fs"}, std::pair<std::string, std::string>{"ram", "ram"}),
    [](const auto& info) { return info.param.first + "_" + info.param.second; });

TEST_F(ReplicationFollowerTest, restartsBindingAndAcknowledgment) {
  followerConfig.server.http.port = 9500;
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  std::pmr::monotonic_buffer_resource arena;
  api::ReplicationStatus before;
  follower->getFollower()->stats(before, arena);
  stopFollower(); startFollower();
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  ASSERT_TRUE(caughtUp());
  api::ReplicationStatus after;
  follower->getFollower()->stats(after, arena);
  char host[256] = {};
  ASSERT_EQ(0, ::gethostname(host, sizeof(host) - 1));
  EXPECT_EQ(std::string(host) + ":9500", after.follower);
  EXPECT_EQ(follower->nodeId(), after.follower);
  EXPECT_EQ(before.follower, after.follower);
  stopFollower();
  followerConfig.node.id = "reader-a";
  startFollower();
  EXPECT_EQ("reader-a", follower->nodeId());
  ASSERT_TRUE(until([&] {
    return std::ranges::any_of(source->getReplication().status(), [](const auto& row) { return row.follower == "reader-a"; });
  }));
  followerConfig.node.id.clear();
  stopSource(); startSource();
  ASSERT_TRUE(until([&] { return !source->getReplication().status().empty() && !source->getReplication().status()[0].commit.incarnation.empty(); }));
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  stopFollower();
  auto different = followerConfig; different.replication.source = "http://127.0.0.1:1";
  EXPECT_NO_THROW(LuxirNode repointed(different));
  auto unbound = sourceConfig; unbound.replication.source = followerConfig.replication.source;
  stopSource();
  EXPECT_THROW(LuxirNode invalid(unbound), std::invalid_argument);
}

// A segment written by an index-sorting merge survives a source restart
// (manifest and schema round trip) and installs on a follower in its merged
// order. The FS source also spills the merge's stored-field scratch.
TEST_F(ReplicationFollowerTest, reorderedMergeRestartsAndReplicates) {
  auto idleMs = IndexWriter::sortPassIdleMs.exchange(-1);
  auto restoreIdle = scope_guard([&] { IndexWriter::sortPassIdleMs = idleMs; });
  auto saved = SegmentMerger::storedRunBodyBytes;
  SegmentMerger::storedRunBodyBytes = 64;
  bool reordered = false, spilled = false;
  Signal::listen("mergeReorder", [&](void* merged, void*, void*) -> void* { reordered |= *(bool*)merged; return nullptr; });
  Signal::listen("storedFieldsReorderScratch", [&](void*, void* spill, void*) -> void* { spilled |= *(bool*)spill; return nullptr; });
  auto restore = scope_guard([&] {
    SegmentMerger::storedRunBodyBytes = saved;
    Signal::unlisten("mergeReorder");
    Signal::unlisten("storedFieldsReorderScratch");
  });
  // "id:k_i" in index order.
  auto order = [](int port) {
    auto res = httpRequest(port, http::verb::post, "/collections/main/_search",
                           R"({"query":{"all":true},"sort":"_docid_","limit":-1,"fields":["id","k_i"]})");
    EXPECT_EQ(200, (int)res.result_int()) << res.body();
    std::vector<std::string> docs;
    const std::string& body = res.body();
    for (size_t at = body.find("\"id\":\""); at != std::string::npos; at = body.find("\"id\":\"", at + 1)) {
      size_t end = body.find('"', at + 6);
      size_t key = body.find("\"k_i\":", at);
      docs.push_back(body.substr(at + 6, end - at - 6) + ":" + std::to_string(std::stoi(body.substr(key + 6))));
    }
    return docs;
  };
  startSource(); startFollower();
  {
    CollectionHelper h(*source, "main");
    h.getIndexWriter()->setMergeFactor(1000);
    SchemaBuilder original;
    auto& historical = original.templ("_tag");
    historical.type = api::FieldDef::FieldClass::STRING;
    historical.column = false;
    original.set(h.collection());
    for (int segment = 0; segment < 3; segment++) {
      std::vector<Doc> batch;
      for (int i = 0; i < 20; i++) {
        int n = segment * 20 + i;
        batch.push_back(flatdoc("id", "d" + std::to_string(n), "k_i", (int64_t)((n * 7) % 13),
                                "body_t", "doc " + std::to_string(n), "key_tag", "old"));
      }
      ASSERT_TRUE(h.indexAll(batch, UpdateMessage::COMMIT).success);
    }
    SchemaBuilder b;
    auto& tag = b.field("key_tag");
    tag.type = api::FieldDef::FieldClass::STRING;
    tag.column = true;
    b.indexSort("k_i");
    b.indexSort("key_tag");
    b.set(h.collection());
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    ASSERT_TRUE(h.submit(merge).success);
    ASSERT_EQ(1u, h.durableSegmentCount());
  }
  EXPECT_TRUE(reordered);
  EXPECT_TRUE(spilled);
  std::vector<std::string> expected;
  for (int key = 0; key < 13; ++key) {
    for (int n = 0; n < 60; ++n) {
      if (n * 7 % 13 == key) expected.push_back("d" + std::to_string(n) + ":" + std::to_string(key));
    }
  }
  EXPECT_EQ(expected, order(sourcePort));
  ASSERT_TRUE(caughtUp());
  EXPECT_EQ(expected, order(followerServer->getPort()));
  {
    auto reader = follower->getCollection("main")->getReaderManager().getReader();
    ASSERT_EQ(1u, reader->segments().size());
    const auto& sort = reader->segments()[0].segInfo.sort;
    ASSERT_TRUE(sort);
    ASSERT_EQ(1u, sort->keys.size());
    EXPECT_EQ("k_i", sort->keys.front().field);
    EXPECT_EQ(FieldType::INT, sort->keys.front().type);
  }
  stopFollower();
  stopSource(); startSource();
  EXPECT_EQ("k_i,key_tag", describe(source->getCollection("main")->getSchema()->indexSort));
  auto reopened = source->getCollection("main")->getReaderManager().getReader();
  ASSERT_EQ(1u, reopened->segments().size());
  EXPECT_EQ("k_i", describe(reopened->segments()[0].segInfo.sort));
  EXPECT_EQ(expected, order(sourcePort));
}

TEST_F(ReplicationFollowerTest, ramRestartKeepsOldUntilRealCommitAndOrphanDelete) {
  sourceConfig.store.backend = "ram";
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success); }
  { CollectionHelper h(*source, "orphan"); ASSERT_TRUE(h.index(flatdoc("id", "orphan"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp()); ASSERT_TRUE(caughtUp("orphan"));
  auto old = follower->getCollection("main");
  stopSource();
  ASSERT_TRUE(until([&] { return stateIs("stale"); }));
  EXPECT_EQ(1, old->getReaderManager().getReader()->liveDocs());
  startSource();
  ASSERT_TRUE(until([&] { return stateIs("orphan"); }));
  EXPECT_EQ(old, follower->getCollection("main"));
  { CollectionHelper h(*source, "main"); SchemaBuilder builder; builder.field("extra_s").type = api::FieldDef::FieldClass::STRING; h.collection().setSchema(builder.build(h.collection().getSchema().get())); }
  ASSERT_TRUE(until([&] { return stateIs("waiting"); }));
  EXPECT_EQ(old, follower->getCollection("main"));
  follower->deleteCollection("orphan");
  EXPECT_THROW(follower->getCollection("orphan"), CollectionNotFoundError);
  std::atomic<int> searches = 0, failures = 0;
  std::jthread queries([&](std::stop_token stop) {
    while (!stop.stop_requested()) {
      try {
        HttpReq search(followerServer->getPort());
        search.matchQuery("id", "old").withStats().execute();
        if (search.status() != 200) failures++;
      } catch (...) { failures++; }
      searches++;
    }
  });
  ASSERT_TRUE(until([&] { return searches > 0; }));
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "new"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  queries.request_stop(); queries.join();
  EXPECT_EQ(0, failures);
  EXPECT_NE(old, follower->getCollection("main"));
  // An admitted request can still be acquiring its reader from the old collection.
  EXPECT_EQ(1, old->getReaderManager().getReader()->liveDocs());
  stopFollower(); startFollower();
  ASSERT_TRUE(caughtUp());
  HttpReq search(followerServer->getPort());
  EXPECT_EQ(1, search.matchQuery("id", "new").withStats().execute().found());
  source->deleteCollection("main");
  ASSERT_TRUE(until([&] { return follower->collectionEntries().empty(); }));
}

TEST_F(ReplicationFollowerTest, ramFollowerAndPinLossReuseVerifiedFiles) {
  followerConfig.store.backend = "ram";
  startSource();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  std::atomic<int> verified = 0;
  std::atomic<bool> expired = false;
  Signal::listen("replicationPinGone", [&](void*, void*, void*) -> void* { expired = true; return nullptr; });
  Signal::listen("replicationFileVerified", [&](void*, void*, void*) -> void* {
    if (++verified == 1) {
      auto& snapshots = h.collection().getShard()->getSnapshots();
      snapshots.testEvictOldest();
    }
    return nullptr;
  });
  auto join = scope_guard([&] { stopFollower(); });
  startFollower(manualClock()); // the failed sync waits for advance()
  ASSERT_TRUE(until([&] { return stateIs("error"); }));
  glz::generic retry; ASSERT_FALSE(glz::read_json(retry, status()));
  EXPECT_GT(retry["collections"][0]["next_retry"].get<double>(), 0);
  advance(60s);
  ASSERT_TRUE(caughtUp());
  EXPECT_EQ(2, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  EXPECT_EQ(h.collection().getShard()->getSnapshots().snapshot()->files.size(), (size_t)verified.load());
  EXPECT_TRUE(expired.load());
  stopFollower(); // Join signal emitters before captured locals leave scope.
}

TEST_P(ReplicationMatrixTest, connectionFailureResumesRangeAndDroppedTransferRefetches) {
  startSource();
  CollectionHelper h(*source, "main");
  SchemaBuilder builder;
  auto& field = builder.field("payload");
  field.type = api::FieldDef::FieldClass::STRING;
  field.index = api::FieldDef::IndexMode::NONE; field.column = false; field.stored = true;
  h.collection().setSchema(builder.build(h.collection().getSchema().get()));
  std::string payload(8 * 1024 * 1024, 'a');
  uint32_t random = 1;
  for (auto& c : payload) { random = random * 1664525 + 1013904223; c = (char)(' ' + (random >> 24) % 95); }
  ASSERT_TRUE(h.index(flatdoc("id", "a", "payload", payload), UpdateMessage::COMMIT).success);
  std::atomic<int> interrupted = 0, resumed = 0;
  std::atomic<bool> gone{false};
  auto join = scope_guard([&] { stopFollower(); });
  Signal::listen("replicationRangeResume", [&](void*, void*, void*) -> void* { resumed++; return nullptr; });
  Signal::listen("replicationDownloadProgress", [&](void* progress, void*, void*) -> void* {
    if (*(uint64_t*)progress < 256 * 1024) return nullptr;
    if (interrupted.fetch_add(1) == 0) {
      sourceServer.reset();
      sourceServer = std::make_unique<HttpServer>(*source, 1, sourcePort);
      sourceServer->start();
    }
    return nullptr;
  });
  startFollower();
  ASSERT_TRUE(caughtUp());
  EXPECT_GT(resumed.load(), 0);
  stopFollower();
  Signal::unlisten("replicationDownloadProgress");
  // A fresh follower loses its pin during the large file itself.
  followerConfig.store.data_dir = (path / "lost-pin").string();
  interrupted = 0;
  Signal::listen("replicationPinGone", [&](void*, void*, void*) -> void* { gone = true; return nullptr; });
  Signal::listen("replicationDownloadProgress", [&](void* progress, void*, void*) -> void* {
    if (*(uint64_t*)progress >= 256 * 1024 && interrupted.fetch_add(1) == 0) {
      auto& snapshots = h.collection().getShard()->getSnapshots();
      snapshots.testEvictOldest();
    }
    return nullptr;
  });
  startFollower();
  ASSERT_TRUE(caughtUp());
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  EXPECT_TRUE(gone.load());
  stopFollower();
}

TEST_P(ReplicationMatrixTest, corruptDownloadLeavesOldReaderServing) {
  startSource(); startFollower(manualClock()); // the failed sync waits for advance()
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  auto old = follower->getCollection("main")->getReaderManager().getReader();
  auto& dir = h.getIndexWriter()->dir;
  std::mutex mutex;
  std::string name, original;
  auto write = [&](const std::string& bytes) {
    dir.publishFile(name, std::as_bytes(std::span(bytes)), Directory::PublishMode::REPLACE);
  };
  Signal::listen("replicationDownloadStart", [&](void* descriptor, void*, void*) -> void* {
    std::lock_guard lock(mutex);
    if (!name.empty()) return nullptr;
    name = ((FileDescriptor*)descriptor)->name;
    original = dir.readAll(name).value();
    auto corrupt = original;
    if (!corrupt.empty()) { corrupt[0] ^= 1; write(corrupt); }
    return nullptr;
  });
  auto join = scope_guard([&] { stopFollower(); });
  ASSERT_TRUE(h.index(flatdoc("id", "new"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(until([&] { return stateIs("error"); }));
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  std::pmr::monotonic_buffer_resource arena;
  api::ReplicationStatus retry;
  follower->getFollower()->stats(retry, arena);
  ASSERT_EQ(1u, retry.collections.size());
  EXPECT_GT(retry.collections[0].next_retry, retry.last_contact);
  EXPECT_NE(std::string::npos, retry.collections[0].last_error.find("checksum mismatch"));
  { std::lock_guard lock(mutex); write(original); }
  advance(60s);
  ASSERT_TRUE(caughtUp());
  EXPECT_EQ(2, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  EXPECT_EQ(1, old->liveDocs());
}

TEST_F(ReplicationFollowerTest, deleteWhileDownloadIsPendingCannotResurrectCollection) {
  startSource(); startFollower();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  auto id = follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id.incarnation;
  auto directory = path / "follower" / "t" / "t0" / "i" / id;
  std::latch downloading(1), resume(1);
  auto join = scope_guard([&] { if (!resume.try_wait()) resume.count_down(); stopFollower(); });
  Signal::listen("replicationFileVerified", [&](void*, void*, void*) -> void* {
    downloading.count_down(); resume.wait(); return nullptr;
  });
  ASSERT_TRUE(h.index(flatdoc("id", "new"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(until([&] { return downloading.try_wait(); }));
  source->deleteCollection("main");
  ASSERT_TRUE(until([&] { return follower->collectionEntries().empty(); }));
  EXPECT_TRUE(std::filesystem::exists(directory)); // The running download still owns the directory.
  resume.count_down();
  ASSERT_TRUE(until([&] { return !std::filesystem::exists(directory); }));
  stopFollower();
  EXPECT_TRUE(std::filesystem::is_empty(path / "follower" / "t" / "t0" / "i"));
}

TEST_F(ReplicationFollowerTest, deletedStagedIncarnationIsRemoved) {
  startSource(); startFollower(); ASSERT_TRUE(caughtUp()); stopFollower();
  CollectionHelper h(*source, "staged");
  ASSERT_TRUE(h.index(flatdoc("id", "new"), UpdateMessage::COMMIT).success);
  auto id = h.collection().getShard()->getSnapshots().snapshot()->id.incarnation;
  std::latch downloading(1), resume(1);
  auto join = scope_guard([&] { if (!resume.try_wait()) resume.count_down(); stopFollower(); });
  Signal::listen("replicationFileVerified", [&](void*, void*, void*) -> void* {
    if (!downloading.try_wait()) downloading.count_down();
    resume.wait(); return nullptr;
  });
  startFollower();
  ASSERT_TRUE(until([&] { return downloading.try_wait(); }));
  source->deleteCollection("staged");
  ASSERT_TRUE(until([&] { return status().find("staged") == std::string::npos; }));
  resume.count_down();
  ASSERT_TRUE(until([&] {
    auto entries = follower->collections().catalog().read().entries;
    return std::ranges::none_of(entries, [&](const auto& entry) { return entry.id == id; });
  }));
  EXPECT_FALSE(std::filesystem::exists(path / "follower" / "t" / "t0" / "i" / id));
  EXPECT_THROW(follower->getCollection("staged"), CollectionNotFoundError);
}

TEST_F(ReplicationFollowerTest, preparedIncarnationActivatesBeforeAdvancing) {
  // 1. snapshotRootDurable signals durable and holds N until finishPrepare.
  // 2. After N+1 is advertised, replicationMappingReady signals mapping and
  //    holds the watcher's rename pass until finishMapping. Let N prepare.
  // 3. replicationDownloadStart signals probeStarted after N+1 has had a
  //    scheduling opportunity. replicationMappingDeferred signals missedPass
  //    when the probe's worker cannot take the mapping lock.
  // 4. Release the rename pass. An idle worker runs the skipped pass, which
  //    activates N with no new catalog response; then N+1 advances.
  followerConfig.replication.downloads = 1;
  followerConfig.replication.retry_ms = 1000;
  sourceConfig.replication.follower_timeout_ms = 60'000;
  const CollectionId blocker{"z", "blocker"}, renamed{"z", "renamed"}, probe{"zz", "probe"};
  startSource();
  source->getOrCreateCollection(blocker);
  startFollower(); ASSERT_TRUE(caughtUp()); ASSERT_TRUE(caughtUp(blocker));
  stopFollower();
  std::optional<CollectionHelper> h(std::in_place, *source, "incoming"); // released before the source stops
  ASSERT_TRUE(h->indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  auto first = h->collection().getShard()->getSnapshots().snapshot()->id;

  std::latch durable(1), mapping(1), probeStarted(1), missedPass(1), finishPrepare(1), finishMapping(1);
  std::atomic<bool> earlyDownload{false}, unacknowledged{false};
  std::atomic<unsigned> catalogs{0};
  Signal::listen("replicationCatalogReceived", [&](void*, void*, void*) -> void* { ++catalogs; return nullptr; });
  Signal::listen("snapshotRootDurable", [&](void*, void*, void*) -> void* {
    if (!durable.try_wait()) { durable.count_down(); finishPrepare.wait(); }
    return nullptr;
  });
  Signal::listen("replicationMappingReady", [&](void* tenant, void*, void*) -> void* {
    if (*(std::string*)tenant == blocker.tenant && !mapping.try_wait()) {
      mapping.count_down(); finishMapping.wait();
      // Leave the old route selected so a rename acknowledgment cannot drive another pass.
      throw FileIOException("blocker mapping failed");
    }
    return nullptr;
  });
  Signal::listen("replicationDownloadStart", [&](void*, void* name, void*) -> void* {
    auto& id = *(CollectionId*)name;
    if (id.name == "incoming" && durable.try_wait()) {
      if (!finishMapping.try_wait()) earlyDownload = true;
      // N is acknowledged once its activation, sweep included, has returned.
      else if (std::ranges::none_of(source->getReplication().status(), [&](const auto& row) {
        return row.collection == id && row.commit == first;
      })) unacknowledged = true;
    }
    if (id == probe) {
      if (!probeStarted.try_wait()) probeStarted.count_down();
      // The manual clock parks the probe in backoff for the rest of the test.
      throw FileIOException("probe transfer failed");
    }
    return nullptr;
  });
  Signal::listen("replicationMappingDeferred", [&](void*, void*, void*) -> void* {
    if (probeStarted.try_wait() && !missedPass.try_wait()) missedPass.count_down();
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    for (auto* gate : {&finishPrepare, &finishMapping}) if (!gate->try_wait()) gate->count_down();
    stopFollower();
  });
  startFollower(manualClock());
  ASSERT_TRUE(until([&] { return durable.try_wait(); }));
  ASSERT_TRUE(h->deleteById("a", UpdateMessage::COMMIT).success);
  auto next = h->collection().getShard()->getSnapshots().snapshot();
  source->getOrCreateCollection(probe);
  source->renameCollection(blocker, renamed);
  ASSERT_TRUE(until([&] { return mapping.try_wait(); }));
  finishPrepare.count_down();
  // With equal scheduling times, t0 runs before zz if the advance is eligible.
  ASSERT_TRUE(until([&] { return probeStarted.try_wait(); }));
  ASSERT_FALSE(earlyDownload.load());
  ASSERT_TRUE(until([&] { return missedPass.try_wait(); }));
  auto beforeRetry = catalogs.load();
  finishMapping.count_down();
  ASSERT_TRUE(caughtUp("incoming"));
  EXPECT_FALSE(unacknowledged.load());
  EXPECT_EQ(beforeRetry, catalogs.load());
  auto target = path / "follower" / "t" / "t0" / "i" / next->id.incarnation;
  EXPECT_TRUE(std::filesystem::exists(target / next->manifestName()));
  for (const auto& file : next->files) EXPECT_TRUE(std::filesystem::exists(target / file.name)) << file.name;

  h.reset();
  stopFollower(); stopSource();
  startFollower();
  EXPECT_EQ(next->id, follower->getCollection("incoming")->getShard()->getSnapshots().snapshot()->id);
}

TEST_F(ReplicationFollowerTest, deletedPreparedIncarnationIsRemoved) {
  startSource();
  CollectionHelper h(*source, "removed");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto snapshot = h.collection().getShard()->getSnapshots().snapshot();
  auto target = path / "follower" / "t" / "t0" / "i" / snapshot->id.incarnation;
  std::latch prepared(1), resume(1);
  Signal::listen("replicationPrepared", [&](void* name, void*, void*) -> void* {
    if (((CollectionId*)name)->name == "removed") { prepared.count_down(); resume.wait(); }
    return nullptr;
  });
  auto cleanup = scope_guard([&] { if (!resume.try_wait()) resume.count_down(); stopFollower(); });
  startFollower();
  ASSERT_TRUE(until([&] { return prepared.try_wait(); }));
  source->deleteCollection("removed");
  ASSERT_TRUE(until([&] { return status().find("removed") == std::string::npos; }));
  EXPECT_TRUE(std::filesystem::exists(target / snapshot->manifestName()));
  resume.count_down();
  ASSERT_TRUE(until([&] {
    return !follower->collections().get(CollectionId::of("removed")) && !std::filesystem::exists(target);
  }));
  EXPECT_THROW(follower->getCollection("removed"), CollectionNotFoundError);
}

TEST_F(ReplicationFollowerTest, writerAndReadOnlyOpenFollowerLayout) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto id = follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  stopFollower();
  auto config = followerConfig; config.replication.source.clear(); config.read_only = true;
  {
    LuxirNode reader(config);
    auto col = reader.getCollection("main");
    EXPECT_EQ(id, col->getShard()->getSnapshots().snapshot()->id);
    EXPECT_EQ(1, col->getReaderManager().getReader()->liveDocs());
  }
  config.read_only = false;
  EXPECT_THROW(LuxirNode writer(config), std::runtime_error);
  ASSERT_EQ(0, promote().first);
  {
    LuxirNode writer(config);
    CollectionHelper h(writer, "main");
    auto promoted = h.collection().getShard()->getSnapshots().snapshot()->id;
    EXPECT_NE(id.incarnation, promoted.incarnation);
    EXPECT_FALSE(std::filesystem::exists(path / "follower" / "node" / "replication.json"));
    EXPECT_FALSE(std::filesystem::exists(path / "follower" / "t" / "t0" / "i" / id.incarnation));
    EXPECT_EQ(1, h.collection().getReaderManager().getReader()->liveDocs());
    ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
    EXPECT_EQ(2, h.collection().getReaderManager().getReader()->liveDocs());
  }
}

TEST_F(ReplicationFollowerTest, unavailableSourceKeepsReplica) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto directory = source->getCollection("main")->getShard()->getDirectory();
  auto manifest = Manifest::load(*directory);
  stopSource();
  directory->deleteFile(Manifest::name(manifest.generation, manifest.epoch));
  startSource();
  ASSERT_TRUE(until([&] { return stateIs("stale"); }));
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, rootBeforeActivationCrashKeepsOldIncarnation) {
  sourceConfig.store.backend = "ram";
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto old = follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  stopSource(); startSource();
  ASSERT_TRUE(until([&] { return stateIs("waiting"); }));
  Signal::listen("snapshotRootDurable", [](void*, void*, void*) -> void* { throw std::runtime_error("interrupted before catalog activation"); });
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "new"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(until([&] { return stateIs("error"); }));
  stopFollower(); stopSource();
  Signal::unlisten("snapshotRootDurable");
  startFollower();
  EXPECT_EQ(old, follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id);
  startSource();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "new"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
}

TEST_F(ReplicationFollowerTest, corruptLocalCollectionIsFetchedAgain) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto snapshot = follower->getCollection("main")->getShard()->getSnapshots().snapshot();
  auto id = snapshot->id;
  stopFollower();
  std::filesystem::remove(path / "follower" / "t" / "t0" / "i" / id.incarnation / snapshot->manifestName());
  startFollower();
  ASSERT_TRUE(caughtUp());
}

TEST_F(ReplicationFollowerTest, unreadableStartupPreservesDataUntilEligibleInstall) {
  sourceConfig.store.backend = "ram";
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto retained = makeLocalUnreadable();
  stopSource(); startFollower();
  EXPECT_THROW(follower->getCollection("main"), CollectionUnavailableError);
  EXPECT_TRUE(std::filesystem::exists(retained));
  EXPECT_NE(std::string::npos, httpRequest(followerServer->getPort(), http::verb::get, "/_stats?collections=true").body().find("collection_unavailable"));
  std::pmr::monotonic_buffer_resource arena;
  EXPECT_FALSE(follower->getReplication().catalog(arena).collections.front().available);
  startSource();
  ASSERT_TRUE(until([&] { return stateIs("waiting"); }));
  stopFollower(); startFollower();
  ASSERT_TRUE(until([&] { return stateIs("waiting"); }));
  EXPECT_THROW(follower->getCollection("main"), CollectionUnavailableError);
  EXPECT_TRUE(std::filesystem::exists(retained));
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "new"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(until([&] {
    try { return follower->getCollection("main")->getReaderManager().getReader()->liveDocs() == 1; }
    catch (const CollectionUnavailableError&) { return false; }
  }));
  EXPECT_TRUE(until([&] { return !std::filesystem::exists(retained); }));
}

TEST_F(ReplicationFollowerTest, abandonedRepairKeepsUnreadableIncarnation) {
  sourceConfig.store.backend = "ram";
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto retained = makeLocalUnreadable();
  Signal::listen("snapshotRootDurable", [](void*, void*, void*) -> void* { throw std::runtime_error("interrupted repair"); });
  startFollower();
  ASSERT_TRUE(until([&] { return status().find("interrupted repair") != std::string::npos; }));
  stopSource(); startSource();
  ASSERT_TRUE(until([&] { return stateIs("waiting"); }));
  EXPECT_TRUE(std::filesystem::exists(retained));
  EXPECT_THROW(follower->getCollection("main"), CollectionUnavailableError);
}

TEST_F(ReplicationFollowerTest, unreadableStartupCanBeDeletedBySourceOrAsOrphan) {
  for (bool orphan : {false, true}) {
    startSource(); startFollower();
    ASSERT_TRUE(caughtUp());
    auto retained = makeLocalUnreadable();
    source->deleteCollection("main");
    if (orphan) { stopSource(); startSource(); source->deleteCollection("main"); }
    startFollower();
    if (orphan) {
      ASSERT_TRUE(until([&] { return stateIs("orphan"); }));
      EXPECT_TRUE(std::filesystem::exists(retained));
      follower->deleteCollection("main");
    }
    ASSERT_TRUE(until([&] { return follower->collectionEntries().empty(); }));
    EXPECT_TRUE(until([&] { return !std::filesystem::exists(retained); }));
    stopFollower(); stopSource();
    std::filesystem::remove_all(path);
  }
}

TEST_F(ReplicationFollowerTest, sameBootAbsenceSurvivesFollowerRestart) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  stopFollower();
  source->deleteCollection("main");
  startFollower();
  ASSERT_TRUE(until([&] { return follower->collectionEntries().empty(); }));
}

TEST_F(ReplicationFollowerTest, sourceCatalogNeverRegresses) {
  startSource(); startFollower();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  auto& sourceRegistry = h.collection().getShard()->getSnapshots();
  auto old = sourceRegistry.snapshot();
  sourceRegistry.acquire(); // preserve real files while publishing the older root
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  auto served = follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  auto latest = sourceRegistry.snapshot();
  ASSERT_TRUE(until([&] {
    return std::ranges::any_of(source->getReplication().status(), [&](const auto& row) { return row.commit == latest->id; });
  }));
  sourceRegistry.publish(old);
  std::pmr::monotonic_buffer_resource arena;
  EXPECT_EQ(latest->id.token(), source->getReplication().catalog(arena).collections.front().commit);
  EXPECT_TRUE(stateIs("serving"));
  EXPECT_EQ(served, follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id);
  sourceRegistry.publish(latest);
  ASSERT_TRUE(until([&] { return stateIs("serving"); }));
  stopFollower(); startFollower();
  EXPECT_EQ(served, follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id);
}

TEST_F(ReplicationFollowerTest, readyOnceTheFirstCatalogIsInstalled) {
  startSource();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto status = [](HttpServer& server) { return httpRequest(server.getPort(), http::verb::get, "/ready").result_int(); };
  EXPECT_EQ(200, status(*sourceServer));
  Signal::listen("snapshotRootDurable", [](void*, void*, void*) -> void* { throw std::runtime_error("interrupted root"); });
  auto unlisten = scope_guard([] { Signal::unlisten("snapshotRootDurable"); });
  startFollower(manualClock());
  ASSERT_TRUE(until([&] { return stateIs("error"); }));
  EXPECT_EQ(503, status(*followerServer));
  Signal::unlisten("snapshotRootDurable");
  advance(60s);  // past the sync retry
  ASSERT_TRUE(until([&] { return status(*followerServer) == 200; }));
  // Later lag does not take the follower out again.
  Signal::listen("snapshotRootDurable", [](void*, void*, void*) -> void* { throw std::runtime_error("interrupted root"); });
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(until([&] { return stateIs("error"); }));
  EXPECT_EQ(200, status(*followerServer));
}

TEST_F(ReplicationFollowerTest, readyGivesUpOnACollectionThatKeepsFailing) {
  startSource();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  Signal::listen("snapshotRootDurable", [](void*, void*, void*) -> void* { throw std::runtime_error("interrupted root"); });
  auto unlisten = scope_guard([] { Signal::unlisten("snapshotRootDurable"); });
  startFollower(manualClock());
  EXPECT_TRUE(until([&] {
    advance(60s);
    return httpRequest(followerServer->getPort(), http::verb::get, "/ready").result_int() == 200;
  }));
}

TEST_F(ReplicationFollowerTest, restartedFollowerIsReadyWithoutItsSource) {
  startSource();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  startFollower();
  ASSERT_TRUE(caughtUp());
  stopFollower(); stopSource();
  startFollower();
  EXPECT_TRUE(until([&] { return httpRequest(followerServer->getPort(), http::verb::get, "/ready").result_int() == 200; }));
}

TEST_F(ReplicationFollowerTest, sweepKeepsInstalledRootAfterInterruptedNewerRoot) {
  startSource(); startFollower();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  stopFollower();
  auto& registry = h.collection().getShard()->getSnapshots();
  ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  auto middle = registry.acquire();
  ASSERT_TRUE(h.index(flatdoc("id", "c"), UpdateMessage::COMMIT).success);
  Signal::listen("snapshotRootDurable", [](void*, void*, void*) -> void* { throw std::runtime_error("interrupted newer root"); });
  startFollower();
  ASSERT_TRUE(until([&] { return stateIs("error"); }));
  Signal::unlisten("snapshotRootDurable");
  registry.publish(middle);
  ASSERT_TRUE(caughtUp());
  // Publication precedes orphan sweeping; wait for the worker's post-sweep state.
  ASSERT_TRUE(until([&] {
    std::pmr::monotonic_buffer_resource arena;
    api::ReplicationStatus stats;
    follower->getFollower()->stats(stats, arena);
    return stats.collections.front().serving_commit == middle->id.token();
  }));
  auto& local = follower->getCollection("main")->getShard()->getSnapshots().dir;
  EXPECT_EQ(middle->id.index_gen, Manifest::load(local).generation);
  stopFollower(); startFollower();
  EXPECT_EQ(middle->id, follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id);
}

TEST_F(ReplicationFollowerTest, barriersCountFsAndRamAndReadYourWrite) {
  startSource(); startFollower();
  auto ramConfig = followerConfig; ramConfig.store.backend = "ram";
  LuxirNode ram(ramConfig);
  ASSERT_TRUE(until([&] { return source->getReplication().status().size() == 2; }));
  for (std::string wanted : {"1", "2", "all"}) {
    auto reply = httpRequest(sourcePort, http::verb::post,
        "/collections/main/_update?commit=true&wait_for_replicas=" + wanted,
        "{\"id\":\"" + wanted + "\"}\n", "application/x-ndjson");
    ASSERT_EQ(200, reply.result_int()) << reply.body();
    auto end = reply.body().find_last_not_of("\r\n ");
    auto begin = reply.body().rfind('\n', end);
    auto line = std::string_view(reply.body()).substr(begin == std::string::npos ? 0 : begin + 1);
    glz::generic json; ASSERT_FALSE(glz::read_json(json, line));
    auto& outcome = json["commits"]["main"];
    ASSERT_TRUE(outcome.contains("replicas")) << reply.body();
    EXPECT_EQ("satisfied", outcome["replicas"]["outcome"].get<std::string>());
    EXPECT_GE(outcome["replicas"]["serving"].get<double>(), wanted == "1" ? 1 : 2);
    auto token = outcome["commit"].get<std::string>();
    auto search = httpRequest(followerServer->getPort(), http::verb::get,
        "/collections/main/_search?query=id:" + wanted + "&min_commit=" + token + "&count_limit=-1");
    EXPECT_EQ(200, search.result_int()) << search.body();
    EXPECT_NE(std::string::npos, search.body().find("\"found\":1"));
  }
  auto partial = httpRequest(sourcePort, http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"partial"}],"commit":{"wait_for_replicas":{"count":3},"wait_for_replicas_timeout_ms":100}})");
  glz::generic json; ASSERT_FALSE(glz::read_json(json, partial.body()));
  EXPECT_EQ(3, json["replicas"]["wanted"].get<double>());
  // Three of two can never serve, so the barrier always runs out its timeout;
  // how many replicas caught up inside it depends on load. The count-2 barrier
  // below checks that both serve.
  EXPECT_LE(json["replicas"]["serving"].get<double>(), 2);
  EXPECT_EQ("timed_out", json["replicas"]["outcome"].get<std::string>());
  auto ndjson = httpRequest(sourcePort, http::verb::post, "/collections/main/_update",
      "{\"id\":\"end\"}\n{\"_end_\":{\"commit\":{\"wait_for_replicas\":{\"count\":2},\"commit_within_ms\":60000}}}\n", "application/x-ndjson");
  ASSERT_FALSE(glz::read_json(json, ndjson.body())) << ndjson.body();
  EXPECT_EQ("satisfied", json["replicas"]["outcome"].get<std::string>());
  EXPECT_EQ(2, json["replicas"]["serving"].get<double>());
}

TEST_F(ReplicationFollowerTest, slowBarrierDoesNotHoldLaterCommitAndFloorWaits) {
  startSource(); startFollower();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  std::atomic<bool> paused{false};
  std::latch resume(1);
  auto join = scope_guard([&] { if (!resume.try_wait()) resume.count_down(); stopFollower(); });
  Signal::listen("replicationFileVerified", [&](void*, void*, void*) -> void* {
    if (!paused.exchange(true)) resume.wait();
    return nullptr;
  });
  auto first = std::async(std::launch::async, [&] {
    return httpRequest(sourcePort, http::verb::post, "/collections/main/_update",
        R"({"docs":[{"id":"new"}],"commit":{"wait_for_replicas":{"count":1},"wait_for_replicas_timeout_ms":5000}})");
  });
  ASSERT_TRUE(until([&] { return paused.load(); }));
  auto second = httpRequest(sourcePort, http::verb::post, "/collections/main/_update",
      R"({"commit":{"wait_for_replicas":{"count":0}}})");
  glz::generic json; ASSERT_FALSE(glz::read_json(json, second.body()));
  auto token = json["commit"].get<std::string>();
  std::atomic<bool> parked{false};
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* { parked = true; return nullptr; });
  auto search = std::async(std::launch::async, [&] {
    return httpRequest(followerServer->getPort(), http::verb::get,
        "/collections/main/_search?query=id:new&count_limit=-1&min_commit=" + token + "&min_commit_timeout_ms=5000&freshness_ms=60000");
  });
  ASSERT_TRUE(until([&] { return parked.load(); }));
  resume.count_down();
  auto searched = search.get();
  EXPECT_EQ(200, searched.result_int());
  EXPECT_NE(std::string::npos, searched.body().find("\"found\":1"));
  auto reply = first.get(); ASSERT_FALSE(glz::read_json(json, reply.body()));
  EXPECT_EQ("satisfied", json["replicas"]["outcome"].get<std::string>());
  ASSERT_TRUE(caughtUp());
  stopFollower();
}

TEST_F(ReplicationFollowerTest, allDropsExpiredMembersAndDoesNotAddNewOnes) {
  sourceConfig.replication.follower_timeout_ms = 1000;
  sourceConfig.replication.pin_idle_timeout_ms = 100;
  std::atomic<int> ticks{0};
  auto close = scope_guard([&] { stopFollower(); stopSource(); });
  Signal::listen("replicationExpiryTick", [&](void*, void*, void*) -> void* { ticks++; return nullptr; });
  startSource(); startFollower();
  ASSERT_TRUE(until([&] { return source->getReplication().status().size() == 1; }));
  ASSERT_TRUE(caughtUp());
  auto prior = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id.token();
  httpRequest(sourcePort, http::verb::post, "/_replication/installed",
      "{\"follower\":\"leaving\",\"tenant\":\"t0\",\"collection\":\"main\",\"commit\":\"" + prior + "\"}");
  std::atomic<bool> parked{false};
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* { parked = true; return nullptr; });
  auto pending = std::async(std::launch::async, [&] {
    return httpRequest(sourcePort, http::verb::post, "/collections/main/_update",
        R"({"docs":[{"id":"a"}],"commit":{"wait_for_replicas":{"all":{}},"wait_for_replicas_timeout_ms":5000}})");
  });
  ASSERT_TRUE(until([&] { return parked.load(); }));
  auto seen = httpRequest(sourcePort, http::verb::get, "/_replication/watch?follower=late&timeout_ms=0");
  glz::generic catalog; ASSERT_FALSE(glz::read_json(catalog, seen.body()));
  auto cursor = catalog["cursor"].get<std::string>();
  std::jthread late([&](std::stop_token stop) {
    while (!stop.stop_requested()) httpRequest(sourcePort, http::verb::get,
        "/_replication/watch?follower=late&timeout_ms=100&since=" + cursor);
  });
  EXPECT_EQ(std::future_status::ready, pending.wait_for(3s));
  auto response = pending.get();
  EXPECT_GT(ticks.load(), 0);
  glz::generic json; ASSERT_FALSE(glz::read_json(json, response.body()));
  EXPECT_EQ("satisfied", json["replicas"]["outcome"].get<std::string>());
  EXPECT_EQ(1, json["replicas"]["wanted"].get<double>());
  EXPECT_EQ(1, json["replicas"]["serving"].get<double>());
}

TEST_F(ReplicationFollowerTest, searchFloorTimeoutMismatchAndWriterWait) {
  startSource();
  auto id = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  auto future = id; future.index_gen++;
  auto path = "/collections/main/_search?query=id:a&min_commit=" + future.token();
  auto timeout = httpRequest(sourcePort, http::verb::get, path + "&min_commit_timeout_ms=10");
  EXPECT_EQ(503, timeout.result_int()); EXPECT_NE(std::string::npos, timeout.body().find("stale_replica"));
  std::atomic<bool> parked{false};
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* { parked = true; return nullptr; });
  auto pending = std::async(std::launch::async, [&] { return httpRequest(sourcePort, http::verb::get, path + "&min_commit_timeout_ms=5000"); });
  ASSERT_TRUE(until([&] { return parked.load(); }));
  CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(200, pending.get().result_int());
  auto mismatch = httpRequest(sourcePort, http::verb::post, "/collections/main/_search",
      "{\"min_commit\":\"" + newUuid() + ":1\",\"query\":\"id:a\"}");
  EXPECT_EQ(409, mismatch.result_int());
  EXPECT_NE(std::string::npos, mismatch.body().find("commit_incarnation_mismatch"));
}

TEST_F(ReplicationFollowerTest, shutdownCancelsParkedWaits) {
  startSource();
  auto id = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  id.index_gen += 100;
  std::atomic<int> parked{0};
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* { parked++; return nullptr; });
  auto search = std::async(std::launch::async, [&] {
    try { httpRequest(sourcePort, http::verb::get, "/collections/main/_search?min_commit=" + id.token() + "&min_commit_timeout_ms=600000"); }
    catch (const boost::system::system_error&) {}
  });
  auto commit = std::async(std::launch::async, [&] {
    try { httpRequest(sourcePort, http::verb::post, "/collections/main/_update",
        R"({"commit":{"wait_for_replicas":{"count":10},"wait_for_replicas_timeout_ms":600000}})"); }
    catch (const boost::system::system_error&) {}
  });
  ASSERT_TRUE(until([&] { return parked.load() == 2; }));
  sourceServer.reset();
  search.get(); commit.get();
}

TEST_F(ReplicationFollowerTest, eofCommitsOnlyTouchedCollections) {
  startSource(); startFollower();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "main"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  source->createCollection("other");
  std::latch resume(1);
  auto join = scope_guard([&] { resume.count_down(); stopFollower(); });
  Signal::listen("replicationFileVerified", [&](void*, void*, void*) -> void* { resume.wait(); return nullptr; });
  auto response = httpRequest(sourcePort, http::verb::post,
      "/collections/main/_update?commit=true&wait_for_replicas=1&wait_for_replicas_timeout_ms=10",
      "{\"_update_\":{\"collection\":\"other\"}}\n{\"id\":\"other\"}\n", "application/x-ndjson");
  ASSERT_EQ(200, response.result_int()) << response.body();
  auto end = response.body().find_last_not_of("\r\n ");
  auto begin = response.body().rfind('\n', end);
  glz::generic json;
  ASSERT_FALSE(glz::read_json(json, std::string_view(response.body()).substr(begin == std::string::npos ? 0 : begin + 1)));
  EXPECT_EQ(source->getCollection("other")->getShard()->getSnapshots().snapshot()->id.token(), json["commits"]["other"]["commit"].get<std::string>());
  EXPECT_EQ(0, json["commits"]["other"]["replicas"]["serving"].get<double>());
  EXPECT_EQ("timed_out", json["commits"]["other"]["replicas"]["outcome"].get<std::string>());
}

TEST_F(ReplicationFollowerTest, emptySnapshotCannotParkANewerCommit) {
  startSource();
  std::latch resume(1);
  std::atomic<bool> received{false};
  Signal::listen("replicationEmptySnapshotReceived", [&](void*, void*, void*) -> void* {
    if (!received.exchange(true)) resume.wait();
    return nullptr;
  });
  auto join = scope_guard([&] { if (!resume.try_wait()) resume.count_down(); stopFollower(); });
  startFollower();
  ASSERT_TRUE(until([&] { return received.load(); }));
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto token = h.collection().getShard()->getSnapshots().snapshot()->id.token();
  ASSERT_TRUE(until([&] { return status().find(token) != std::string::npos; }));
  resume.count_down();
  EXPECT_TRUE(caughtUp());
  stopFollower();
}

TEST_F(ReplicationFollowerTest, promotionPersistsParentBeforeRecordingTarget) {
  startSource();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_EQ(0, pull().first);
  bool parentSynced = false, recorded = false;
  auto root = std::filesystem::weakly_canonical(path);
  Signal::listen("fsSynced", [&](void* directory, void* file, void*) -> void* {
    auto& dir = *(std::filesystem::path*)directory;
    if (dir == root / "follower" / "t" / "t0" / "i" && !file) parentSynced = true;
    if (dir == root / "follower" / "node" && file && *(std::string*)file == "replication.json") {
      EXPECT_TRUE(parentSynced);
      recorded = true;
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("fsSynced"); });
  ASSERT_EQ(0, promote().first);
  EXPECT_TRUE(recorded);
  auto config = followerConfig; config.replication.source.clear();
  LuxirNode promoted(config);
  EXPECT_EQ(1, promoted.getCollection("main")->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, promotionRebuildsInvalidRecordedTargets) {
  startSource();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  for (auto damage : {"missing", "empty", "corrupt", "wrong_incarnation"}) {
    followerConfig.store.data_dir = (path / damage).string();
    ASSERT_EQ(0, pull().first);
    FSDirectory metadata(std::filesystem::path(followerConfig.store.data_dir) / "node");
    auto state = ReplicationState::read(metadata.readAll("replication.json").value());
    std::string target;
    {
      FSDirFactory factory(followerConfig.store.data_dir);
      TenantCatalog catalog(factory, "t0", "test", newUuid());
      catalog.adopt();
      target = catalog.reserve("main");
    }
    state.collection(CollectionId::of("main")).promoted = target;
    state.write(metadata);
    if (std::string_view(damage) != "missing") {
      FSDirectory dir(std::filesystem::path(followerConfig.store.data_dir) / "t" / "t0" / "i" / target);
      dir.sync({});
      auto snapshot = source->getCollection("main")->getShard()->getSnapshots().snapshot();
      if (std::string_view(damage) == "wrong_incarnation") Manifest::write(dir, snapshot->manifestName(), *snapshot->bytes);
      if (std::string_view(damage) == "corrupt") Manifest::write(dir, 1, {}, 1);
    }
    ASSERT_EQ(0, promote().first);
    auto config = followerConfig; config.replication.source.clear();
    LuxirNode promoted(config);
    auto col = promoted.getCollection("main");
    EXPECT_NE(target, col->getShard()->getSnapshots().snapshot()->id.incarnation);
    EXPECT_EQ(1, col->getReaderManager().getReader()->liveDocs());
  }
}

TEST_F(ReplicationFollowerTest, promotionRetriesOnlyUnpromotedCollections) {
  startSource(); startFollower();
  for (auto name : {"main", "broken"}) {
    CollectionHelper h(*source, name);
    ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
    ASSERT_TRUE(caughtUp(name)) << status();
  }
  auto old = follower->getCollection("broken")->getShard()->getSnapshots().snapshot()->id;
  stopFollower();
  bool fail = true;
  Signal::listen("replicationPromotingCollection", [&](void* name, void*, void*) -> void* {
    if (fail && *(std::string*)name == "broken") throw std::runtime_error("transient promotion failure");
    return nullptr;
  });
  auto config = followerConfig; config.replication.source.clear();
  auto first = promote();
  EXPECT_NE(0, first.first);
  EXPECT_NE(std::string::npos, first.second.find("broken ERROR: transient promotion failure")) << first.second;
  // No writer opens any collection until every one is promoted.
  ASSERT_TRUE(std::filesystem::exists(path / "follower" / "node" / "replication.json"));
  EXPECT_THROW(LuxirNode writer(config), std::runtime_error);
  FSDirectory metadata(std::filesystem::path(followerConfig.store.data_dir) / "node");
  auto target = ReplicationState::read(metadata.readAll("replication.json").value()).collection(CollectionId::of("main")).promoted;
  ASSERT_FALSE(target.empty());
  fail = false;
  ASSERT_EQ(0, promote().first);
  EXPECT_FALSE(std::filesystem::exists(path / "follower" / "node" / "replication.json"));
  EXPECT_NE(0, promote().first); // no longer a follower directory
  LuxirNode promoted(config);
  EXPECT_EQ(target, promoted.getCollection("main")->getShard()->getSnapshots().snapshot()->id.incarnation);
  auto collection = promoted.getCollection("broken");
  EXPECT_NE(old.incarnation, collection->getShard()->getSnapshots().snapshot()->id.incarnation);
  EXPECT_EQ(1, collection->getReaderManager().getReader()->liveDocs());
}


TEST_F(ReplicationFollowerTest, deleteAndRecreateCompletesPendingWaits) {
  startSource();
  auto id = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  id.index_gen += 100;
  std::atomic<int> parked{0};
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* { parked++; return nullptr; });
  auto floor = std::async(std::launch::async, [&] {
    return httpRequest(sourcePort, http::verb::get, "/collections/main/_search?min_commit=" + id.token());
  });
  auto barrier = std::async(std::launch::async, [&] {
    return httpRequest(sourcePort, http::verb::post, "/collections/main/_update", R"({"commit":{"wait_for_replicas":{"count":1}}})");
  });
  ASSERT_TRUE(until([&] { return parked == 2; }));
  source->deleteCollection("main"); source->createCollection("main");
  EXPECT_EQ(std::future_status::ready, floor.wait_for(1s));
  EXPECT_EQ(std::future_status::ready, barrier.wait_for(1s));
  EXPECT_EQ(503, floor.get().result_int());
  auto response = barrier.get();
  EXPECT_EQ(200, response.result_int());
  glz::generic result;
  ASSERT_FALSE(glz::read_json(result, response.body()));
  EXPECT_EQ("ok", result["status"].get<std::string>());
  EXPECT_FALSE(result["commit"].get<std::string>().empty());
  EXPECT_EQ("cancelled", result["replicas"]["outcome"].get<std::string>());
}

TEST_F(ReplicationFollowerTest, promotionReusesFilesAcrossIncarnations) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto ramConfig = followerConfig; ramConfig.store.backend = "ram";
  auto fsConfig = followerConfig; fsConfig.store.data_dir = (path / "second").string();
  LuxirNode ram(ramConfig), fs(fsConfig);
  HttpServer ramServer(ram, 1, 0); ramServer.start();
  auto old = source->getCollection("main")->getShard()->getSnapshots().snapshot();
  // Discovery lists placeholders before the initial snapshot is installed.
  for (auto* replica : {&ram, &fs}) ASSERT_TRUE(until([&] {
    try { return replica->getCollection("main")->getShard()->getSnapshots().snapshot()->id == old->id; }
    catch (const CollectionResolutionError&) { return false; }
  }));
  auto ramFile = ram.getCollection("main")->getShard()->getSnapshots().dir.openFile(old->files.front().name);
  stopFollower(); stopSource();
  ASSERT_EQ(0, promote().first);
  sourceConfig = followerConfig; sourceConfig.replication.source.clear();
  source = std::make_unique<LuxirNode>(sourceConfig);
  auto promoted = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  std::atomic<unsigned> staged{0};
  std::promise<void> ready;
  auto staging = ready.get_future();
  std::latch resume(1);
  bool released = false;
  auto cleanup = scope_guard([&] {
    if (!released) resume.count_down();
    ram.getFollower()->stop(); fs.getFollower()->stop();
    Signal::unlisten("snapshotRootDurable");
  });
  Signal::listen("snapshotRootDurable", [&](void*, void*, void*) -> void* {
    if (++staged == 2) ready.set_value();
    resume.wait();
    return nullptr;
  });
  sourceServer = std::make_unique<HttpServer>(*source, 1, sourcePort); sourceServer->start();
  ASSERT_EQ(std::future_status::ready, staging.wait_for(10s));
  for (auto* replica : {&ram, &fs})
    EXPECT_EQ(old->id, replica->getCollection("main")->getShard()->getSnapshots().snapshot()->id);
  released = true; resume.count_down();
  for (auto* replica : {&ram, &fs}) {
    ASSERT_TRUE(until([&] { return replica->getCollection("main")->getShard()->getSnapshots().snapshot()->id == promoted; }));
    api::ReplicationStatus status; std::pmr::monotonic_buffer_resource arena;
    replica->getFollower()->stats(status, arena);
    ASSERT_EQ(1, status.collections.size());
    EXPECT_EQ(0, status.collections.front().bytes_downloaded);
  }
  EXPECT_EQ(ramFile, ram.getCollection("main")->getShard()->getSnapshots().dir.openFile(old->files.front().name));
}

TEST_F(ReplicationFollowerTest, eofReportsEachTouchedCollection) {
  startSource();
  for (bool wait : {false, true}) {
    auto target = std::string("/collections/main/_update?commit=true") + (wait ? "&wait_for_replicas=1&wait_for_replicas_timeout_ms=0" : "");
    auto response = httpRequest(sourcePort, http::verb::post, target,
        "{\"id\":\"main\"}\n{\"_update_\":{\"collection\":\"other\"}}\n{\"id\":\"other\"}\n", "application/x-ndjson");
    auto end = response.body().find_last_not_of("\r\n ");
    auto begin = response.body().rfind('\n', end);
    glz::generic json;
    ASSERT_FALSE(glz::read_json(json, std::string_view(response.body()).substr(begin == std::string::npos ? 0 : begin + 1))) << response.body();
    for (auto name : {"main", "other"}) {
      auto& result = json["commits"][name];
      EXPECT_EQ(source->getCollection(name)->getShard()->getSnapshots().snapshot()->id.token(), result["commit"].get<std::string>());
      EXPECT_FALSE(json.contains("replicas"));
      EXPECT_EQ(wait, result.contains("replicas"));
      if (wait) {
        EXPECT_EQ(1, result["replicas"]["wanted"].get<double>());
        EXPECT_EQ("timed_out", result["replicas"]["outcome"].get<std::string>());
      }
    }
  }
}

TEST_F(ReplicationFollowerTest, shutdownBarrierStillReportsSuccessfulCommit) {
  startSource();
  std::atomic<bool> parked{false};
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* { parked = true; return nullptr; });
  auto response = std::async(std::launch::async, [&] {
    return httpRequest(sourcePort, http::verb::post, "/collections/main/_update", R"({"commit":{"wait_for_replicas":{"count":1}}})");
  });
  ASSERT_TRUE(until([&] { return parked.load(); }));
  source->getCommitWaits().close();
  glz::generic json;
  ASSERT_FALSE(glz::read_json(json, response.get().body()));
  EXPECT_EQ("ok", json["status"].get<std::string>());
  EXPECT_EQ("cancelled", json["replicas"]["outcome"].get<std::string>());
}


TEST_F(ReplicationFollowerTest, followerFloorWaitsAcrossIncarnations) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  sourceServer.reset();
  source->deleteCollection("main");
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success); }
  auto next = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  std::atomic<bool> parked{false};
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* { parked = true; return nullptr; });
  auto response = std::async(std::launch::async, [&] {
    return httpRequest(followerServer->getPort(), http::verb::get, "/collections/main/_search?min_commit=" + next.token());
  });
  ASSERT_TRUE(until([&] { return parked.load(); }));
  sourceServer = std::make_unique<HttpServer>(*source, 1, sourcePort); sourceServer->start();
  EXPECT_EQ(200, response.get().result_int());
}

TEST_F(ReplicationFollowerTest, followerFloorSurvivesRemovalAndIncarnationSwitch) {
  startSource(); startFollower(manualClock());
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto old = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  std::atomic<bool> parked{false};
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* { parked = true; return nullptr; });
  old.index_gen += 100;
  auto removed = std::async(std::launch::async, [&] {
    return httpRequest(followerServer->getPort(), http::verb::get,
        "/collections/main/_search?min_commit=" + old.token() + "&min_commit_timeout_ms=5000");
  });
  // Stopping the follower fails a parked request, which the stopped clock never expires,
  // so a failed assertion cannot block in the future's destructor.
  auto abortRemoved = scope_guard([&] { stopFollower(); });
  ASSERT_TRUE(until([&] { return parked.load(); }));
  source->deleteCollection("main");
  ASSERT_TRUE(until([&] { return follower->collectionEntries().empty(); }));
  EXPECT_EQ(std::future_status::timeout, removed.wait_for(0ms));
  sourceServer.reset();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success); }
  auto next = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  parked = false;
  auto switched = std::async(std::launch::async, [&] {
    return httpRequest(followerServer->getPort(), http::verb::get, "/collections/main/_search?min_commit=" + next.token());
  });
  auto abortSwitched = scope_guard([&] { stopFollower(); });
  ASSERT_TRUE(until([&] { return parked.load(); }));
  sourceServer = std::make_unique<HttpServer>(*source, 1, sourcePort); sourceServer->start();
  ASSERT_EQ(std::future_status::ready, switched.wait_for(10s));
  EXPECT_EQ(200, switched.get().result_int());
  // On a follower, only expiry ends a floor from the old incarnation.
  EXPECT_EQ(std::future_status::timeout, removed.wait_for(0ms));
  advance(5000ms);
  follower->getCommitWaits().poll();
  ASSERT_EQ(std::future_status::ready, removed.wait_for(10s));
  EXPECT_EQ(409, removed.get().result_int());
}

TEST_P(ReplicationMatrixTest, snapshotsBarriersAndRestarts) {
  exerciseSnapshots();
  if (HasFatalFailure()) return;
  auto commitAndRead = [&](std::string id, int wanted = 1) {
    auto response = httpRequest(sourcePort, http::verb::post, "/collections/main/_update",
        "{\"docs\":[{\"id\":\"" + id + "\"}],\"commit\":{\"wait_for_replicas\":{\"all\":{}}}}");
    glz::generic result;
    ASSERT_FALSE(glz::read_json(result, response.body())) << response.body();
    EXPECT_EQ(wanted, result["replicas"]["wanted"].get<double>());
    EXPECT_EQ(wanted, result["replicas"]["serving"].get<double>());
    EXPECT_EQ("satisfied", result["replicas"]["outcome"].get<std::string>());
    auto search = httpRequest(followerServer->getPort(), http::verb::get,
        "/collections/main/_search?query=id:" + id + "&count_limit=-1&min_commit=" + result["commit"].get<std::string>());
    EXPECT_EQ(200, search.result_int());
    EXPECT_NE(std::string::npos, search.body().find("\"found\":1"));
  };
  commitAndRead("barrier");
  stopFollower(); startFollower();
  ASSERT_TRUE(caughtUp());
  api::ReplicationStatus restarted; std::pmr::monotonic_buffer_resource arena;
  follower->getFollower()->stats(restarted, arena);
  EXPECT_EQ(followerConfig.store.backend == "ram", restarted.collections[0].bytes_downloaded > 0);
  auto old = follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  stopSource();
  ASSERT_TRUE(until([&] { return stateIs("stale"); }));
  EXPECT_EQ(old, follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id);
  startSource();
  if (sourceConfig.store.backend == "ram") {
    ASSERT_TRUE(until([&] { return stateIs("waiting"); }));
    EXPECT_EQ(old, follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id);
    ASSERT_TRUE(until([&] { return source->getReplication().status().size() == 1; }));
  } else {
    ASSERT_TRUE(caughtUp());
    // A follower is known before it says what it serves, and only then does a commit wait for it.
    ASSERT_TRUE(acknowledged(CollectionId::of("main")));
  }
  commitAndRead("restarted", sourceConfig.store.backend == "ram" ? 0 : 1);
  EXPECT_EQ(sourceConfig.store.backend == "ram", source->storageBytes() > 0);
  EXPECT_EQ(followerConfig.store.backend == "ram", follower->storageBytes() > 0);
}

TEST_F(ReplicationFollowerTest, fullDiskLeavesOldReaderServingAndRetries) {
  startSource(); startFollower();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  std::atomic<bool> full{true};
  Signal::listen("replicationDownloadWrite", [&](void*, void*, void*) -> void* {
    if (full.load()) throw std::system_error(std::make_error_code(std::errc::no_space_on_device));
    return nullptr;
  });
  auto join = scope_guard([&] { stopFollower(); });
  ASSERT_TRUE(h.index(flatdoc("id", "new"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(until([&] { return stateIs("error"); }));
  EXPECT_NE(std::string::npos, status().find("No space left on device"));
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  full = false;
  ASSERT_TRUE(caughtUp());
}

TEST_F(ReplicationFollowerTest, ramLimitKeepsOldSnapshotAndChargesReadersUntilRelease) {
  followerConfig.store.backend = "ram"; followerConfig.store.ram_limit_mb = 1;
  startSource(); startFollower();
  CollectionHelper h(*source, "main");
  SchemaBuilder builder; auto& field = builder.field("payload");
  field.type = api::FieldDef::FieldClass::STRING;
  field.index = api::FieldDef::IndexMode::NONE; field.column = false; field.stored = true;
  h.collection().setSchema(builder.build(h.collection().getSchema().get()));
  ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  auto old = follower->getCollection("main")->getReaderManager().getReader();
  std::string payload(2 * 1024 * 1024, 'a'); uint32_t random = 1;
  for (auto& c : payload) { random = random * 1664525 + 1013904223; c = (char)(' ' + (random >> 24) % 95); }
  ASSERT_TRUE(h.index(flatdoc("id", "new", "payload", payload), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(until([&] { return stateIs("error"); }));
  EXPECT_NE(std::string::npos, status().find("RAM storage memory limit exceeded"));
  EXPECT_LE(follower->storageBytes(), 1024 * 1024);
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  auto memory = follower->storageBytes(CollectionId::of("main"));
  EXPECT_GT(memory, 0);
  auto memoryStats = httpRequest(followerServer->getPort(), http::verb::get, "/_stats");
  glz::generic memoryJson; ASSERT_FALSE(glz::read_json(memoryJson, memoryStats.body()));
  EXPECT_EQ(1024 * 1024, memoryJson["memory"]["storage_ram"]["limit_bytes"].get<double>());
  auto stats = httpRequest(followerServer->getPort(), http::verb::get, "/_stats?collections=true");
  glz::generic json; ASSERT_FALSE(glz::read_json(json, stats.body()));
  EXPECT_EQ(memory, json["collections"][0]["storage_ram_bytes"].get<double>());
  source->deleteCollection("main");
  ASSERT_TRUE(until([&] { return follower->collectionEntries().empty(); }));
  auto retired = std::string(old->incarnation());
  EXPECT_EQ(0u, follower->storageBytes(CollectionId::of("main")));
  EXPECT_GT(follower->collections().catalog().bytes(retired), 0); // The old reader still owns its incarnation's data.
  old.reset();
  ASSERT_TRUE(until([&] { return follower->collections().catalog().bytes(retired) == 0; }));
}

class ReplicationPullTest : public ReplicationFollowerTest, public ::testing::WithParamInterface<std::string> {
  void SetUp() override {
    ReplicationFollowerTest::SetUp();
    sourceConfig.store.backend = GetParam();
  }
};
INSTANTIATE_TEST_SUITE_P(Storage, ReplicationPullTest, ::testing::Values("fs", "ram"));

TEST_P(ReplicationPullTest, copiesEmptyAndPopulatedCollectionsThenSeedsAndPromotes) {
  startSource();
  source->createCollection("empty");
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  auto snapshot = source->getCollection("main")->getShard()->getSnapshots().snapshot();
  uint64_t bytes = 0;
  auto empty = source->getCollection("empty")->getShard()->getSnapshots().snapshot();
  for (const auto& current : {snapshot, empty}) for (const auto& file : current->files) bytes += file.size;
  auto first = pull();
  ASSERT_EQ(0, first.first) << first.second;
  EXPECT_NE(std::string::npos, first.second.find("main " + snapshot->id.token()));
  EXPECT_NE(std::string::npos, first.second.find("Pull: 2 installed, 0 failed, transferred=" + std::to_string(bytes) + " reused=0"));
  for (const auto& row : source->getReplication().status()) EXPECT_TRUE(row.commit.incarnation.empty()); // Pull is not serving.
  {
    auto config = followerConfig; config.read_only = true;
    LuxirNode restored(config);
    EXPECT_EQ(1, restored.getCollection("main")->getReaderManager().getReader()->liveDocs());
    EXPECT_EQ(0, restored.getCollection("empty")->getReaderManager().getReader()->liveDocs());
  }
  auto again = pull();
  ASSERT_EQ(0, again.first) << again.second;
  EXPECT_NE(std::string::npos, again.second.find("Pull: 2 installed, 0 failed, transferred=0 reused=" + std::to_string(bytes)));
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success); }
  ASSERT_EQ(0, pull().first);
  startFollower();
  ASSERT_TRUE(caughtUp());
  auto current = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  ASSERT_TRUE(until([&] {
    return std::ranges::any_of(source->getReplication().status(), [&](const auto& row) {
      return row.collection == CollectionId::of("main") && row.commit == current;
    });
  }));
  api::ReplicationStatus status; std::pmr::monotonic_buffer_resource arena;
  follower->getFollower()->stats(status, arena);
  for (const auto& row : status.collections) EXPECT_EQ(0, row.bytes_downloaded);
  EXPECT_EQ(2, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  stopFollower();
  ASSERT_EQ(0, promote().first);
  auto config = followerConfig; config.replication.source.clear();
  LuxirNode writer(config);
  CollectionHelper h(writer, "main");
  EXPECT_NE(snapshot->id.incarnation, h.collection().getShard()->getSnapshots().snapshot()->id.incarnation);
  ASSERT_TRUE(h.index(flatdoc("id", "c"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(3, h.collection().getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, pullReusesFilesAfterSourcePromotion) {
  startSource();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_EQ(0, pull().first);
  auto destination = followerConfig.store.data_dir;
  followerConfig.store.data_dir = (path / "promoted").string();
  ASSERT_EQ(0, pull().first);
  stopSource();
  ASSERT_EQ(0, promote().first);
  sourceConfig.store.data_dir = followerConfig.store.data_dir;
  startSource();
  followerConfig.store.data_dir = destination;
  auto result = pull();
  ASSERT_EQ(0, result.first) << result.second;
  EXPECT_NE(std::string::npos, result.second.find("Pull: 1 installed, 0 failed, transferred=0 reused="));
}

TEST_F(ReplicationFollowerTest, pullAcceptsNewSourceAndRefusesUnrelatedData) {
  startSource();
  ASSERT_EQ(0, pull().first);
  auto wrong = pull("http://127.0.0.1:1");
  EXPECT_NE(0, wrong.first);
  EXPECT_NE(std::string::npos, wrong.second.find("Connection refused"));
  followerConfig.store.data_dir = (path / "unrelated").string();
  std::filesystem::create_directories(followerConfig.store.data_dir);
  auto sentinel = std::filesystem::path(followerConfig.store.data_dir) / "unrelated";
  { std::ofstream file(sentinel); file << "keep me"; }
  auto unrelated = pull();
  EXPECT_EQ(1, unrelated.first);
  EXPECT_NE(std::string::npos, unrelated.second.find("Pull failed: data directory fs:" + followerConfig.store.data_dir + ": "));
  EXPECT_NE(std::string::npos, unrelated.second.find("no LAYOUT marker but is not empty (first entries: \"unrelated\")"));
  EXPECT_NE(std::string::npos, unrelated.second.find("check the path or finish an interrupted copy"));
  EXPECT_EQ(std::string::npos, unrelated.second.find("reindex"));
  EXPECT_TRUE(std::filesystem::exists(sentinel));
  followerConfig.store.data_dir = (path / "offline").string();
  stopSource();
  auto offline = pull();
  EXPECT_NE(0, offline.first);
  EXPECT_NE(std::string::npos, offline.second.find("Pull failed:"));
  EXPECT_NE(std::string::npos, offline.second.find("Connection refused"));
}

TEST_F(ReplicationFollowerTest, pullInstallsReadyCollectionsWhenOneFails) {
  startSource();
  for (auto name : {"aaa", "main"}) {
    CollectionHelper h(*source, name); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  }
  unsigned installs = 0;
  Signal::listen("snapshotRootDurable", [&](void*, void*, void*) -> void* {
    if (installs++ == 0) throw std::runtime_error("interrupted installation");
    return nullptr;
  });
  auto result = pull();
  EXPECT_NE(0, result.first);
  EXPECT_NE(std::string::npos, result.second.find("ERROR: interrupted installation"));
  EXPECT_NE(std::string::npos, result.second.find("Pull: 1 installed, 1 failed")) << result.second;
  FSDirFactory storage(followerConfig.store.data_dir, true);
  TenantCatalog catalog(storage);
  EXPECT_FALSE(catalog.current("aaa")); EXPECT_TRUE(catalog.current("main"));
  auto retry = pull();
  EXPECT_EQ(0, retry.first) << retry.second;
}

TEST_F(ReplicationFollowerTest, pullRetriesLostPinAndKeepsVerifiedFiles) {
  startSource();
  CollectionHelper h(*source, "main");
  for (auto id : {"a", "b"}) ASSERT_TRUE(h.index(flatdoc("id", id), UpdateMessage::COMMIT).success);
  auto snapshot = h.collection().getShard()->getSnapshots().snapshot();
  uint64_t bytes = 0; for (const auto& file : snapshot->files) bytes += file.size;
  unsigned verified = 0;
  Signal::listen("replicationFileVerified", [&](void*, void*, void*) -> void* {
    if (++verified == 1) h.collection().getShard()->getSnapshots().testEvictOldest();
    return nullptr;
  });
  auto result = pull();
  EXPECT_EQ(0, result.first) << result.second;
  EXPECT_EQ(snapshot->files.size(), verified);
  EXPECT_NE(std::string::npos, result.second.find("Pull: 1 installed, 0 failed, transferred=" + std::to_string(bytes) + " reused="));
}

TEST_F(ReplicationFollowerTest, pullRejectsEmptyArgumentsBeforeCreatingDirectory) {
  auto emptySource = command({"luxir", "pull", "", followerConfig.store.data_dir});
  EXPECT_NE(0, emptySource.first);
  EXPECT_FALSE(std::filesystem::exists(followerConfig.store.data_dir));
  auto emptyDirectory = command({"luxir", "pull", "http://127.0.0.1:1", ""});
  EXPECT_NE(0, emptyDirectory.first);
  EXPECT_NE(std::string::npos, emptyDirectory.second.find("nonempty"));
}

TEST_F(ReplicationFollowerTest, emptyCreateAndSameBootRecreateInstallImmediately) {
  startSource(); startFollower();
  ASSERT_TRUE(caughtUp());
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto old = follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  source->deleteCollection("main");
  source->createCollection("main");
  ASSERT_TRUE(caughtUp());
  auto current = follower->getCollection("main");
  EXPECT_NE(old.incarnation, current->getShard()->getSnapshots().snapshot()->id.incarnation);
  EXPECT_EQ(0, current->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, waitingSurvivesFollowerRestartThenSameBootRecreateWins) {
  sourceConfig.store.backend = "ram";
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp()) << status();
  stopSource(); startSource();
  ASSERT_TRUE(until([&] { return stateIs("waiting"); }));
  stopFollower(); startFollower();
  ASSERT_TRUE(until([&] { return stateIs("waiting"); }));
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  source->deleteCollection("main");
  // Apply the deletion before the recreate can carry its predecessor's history.
  ASSERT_TRUE(until([&] { return follower->collectionEntries().empty(); })) << status();
  source->createCollection("main");
  ASSERT_TRUE(caughtUp()) << status();
  EXPECT_EQ(0, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, promoteRequiresAFollowerDirectory) {
  auto missing = (path / "invalid").string();
  EXPECT_NE(0, promote(missing).first);
  EXPECT_NE(0, command({"luxir", "--replicate-from", "http://127.0.0.1:1", "promote", missing}).first);
  EXPECT_FALSE(std::filesystem::exists(missing));
}

TEST_F(ReplicationFollowerTest, acknowledgesServingWhileDiscoveryAdvances) {
  startSource();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto first = h.collection().getShard()->getSnapshots().snapshot()->id;
  std::latch release(1);
  std::atomic<unsigned> installs{0};
  Signal::listen("snapshotRootDurable", [&](void*, void*, void*) -> void* {
    if (++installs == 1) {
      h.index(flatdoc("id", "b"), UpdateMessage::COMMIT);
      auto next = h.collection().getShard()->getSnapshots().snapshot()->id.token();
      EXPECT_TRUE(until([&] {
        std::pmr::monotonic_buffer_resource arena;
        api::ReplicationStatus stats;
        follower->getFollower()->stats(stats, arena);
        return !stats.collections.empty() && stats.collections[0].source_commit == next;
      }));
    } else release.wait();
    return nullptr;
  });
  // Start the node before the server starts its follower threads.
  auto cleanup = scope_guard([&] { release.count_down(); stopFollower(); });
  startFollower();
  ASSERT_TRUE(until([&] { return installs.load() >= 2; }));
  EXPECT_TRUE(until([&] {
    auto rows = source->getReplication().status();
    return std::ranges::any_of(rows, [&](const auto& row) { return row.commit == first; });
  }));
}

TEST_F(ReplicationFollowerTest, watchOnlyFollowersDoNotCountForAll) {
  startSource();
  httpRequest(sourcePort, http::verb::get, "/_replication/watch?follower=watcher&timeout_ms=0");
  auto response = httpRequest(sourcePort, http::verb::post, "/collections/main/_update",
      R"({"commit":{"wait_for_replicas":{"all":{}},"wait_for_replicas_timeout_ms":0}})");
  glz::generic json; ASSERT_FALSE(glz::read_json(json, response.body()));
  EXPECT_EQ(0, json["replicas"]["wanted"].get<double>());
  EXPECT_EQ("satisfied", json["replicas"]["outcome"].get<std::string>());
}

TEST_F(ReplicationFollowerTest, restartReusesVerifiedCandidateFiles) {
  startSource();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  Signal::listen("snapshotRootDurable", [](void*, void*, void*) -> void* { throw std::runtime_error("stop before catalog activation"); });
  startFollower();
  ASSERT_TRUE(until([&] { return stateIs("error"); }));
  stopFollower(); Signal::unlisten("snapshotRootDurable");
  startFollower(); ASSERT_TRUE(caughtUp());
  api::ReplicationStatus status; std::pmr::monotonic_buffer_resource arena;
  follower->getFollower()->stats(status, arena);
  for (const auto& row : status.collections) EXPECT_EQ(0, row.bytes_downloaded);
}

TEST_F(ReplicationFollowerTest, fallbackWriterChangesIncarnation) {
  startSource();
  std::shared_ptr<Directory> dir;
  Manifest old, newer;
  CommitId before;
  {
    CollectionHelper h(*source, "main");
    ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
    dir = h.collection().getShard()->getDirectory();
    old = Manifest::load(*dir);
    h.commit(); newer = Manifest::load(*dir);
    ASSERT_GT(newer.generation, old.generation);
    before = h.collection().getShard()->getSnapshots().snapshot()->id;
  }
  startFollower(); ASSERT_TRUE(caughtUp());
  stopSource();
  Manifest::write(*dir, old.generation, *old.bytes, old.epoch);
  dir->deleteFile(Manifest::name(newer.generation, newer.epoch));
  auto file = dir->createFile(Manifest::name(newer.generation, newer.epoch));
  OutputStream out(file.get()); out.write((char)0); out.close(); dir->finishFile(*file);
  std::array<std::string, 2> names{Manifest::name(old.generation, old.epoch), Manifest::name(newer.generation, newer.epoch)};
  dir->sync(names);
  startSource(); ASSERT_TRUE(caughtUp());
  EXPECT_NE(before.incarnation, source->getCollection("main")->getShard()->getSnapshots().snapshot()->id.incarnation);
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, repointReusesExistingFollowerDirectory) {
  startSource();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_EQ(0, pull().first);
  int previousPort = sourcePort;
  stopSource();
  net::io_context io;
  tcp::acceptor reserved(io); reserved.open(tcp::v4());
  reserved.set_option(net::socket_base::reuse_address(true));
  reserved.bind({net::ip::make_address("127.0.0.1"), (uint16_t)previousPort});
  sourcePort = 0; startSource();
  ASSERT_NE(previousPort, sourcePort);
  auto copied = pull();
  ASSERT_EQ(0, copied.first) << copied.second;
  EXPECT_NE(std::string::npos, copied.second.find("transferred=0 reused="));
  startFollower(); ASSERT_TRUE(caughtUp());
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, pullReportsIncarnationChangeDuringTransfer) {
  startSource();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_EQ(0, pull().first);
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success); }
  bool recreate = true;
  Signal::listen("replicationDownloadStart", [&](void*, void*, void*) -> void* {
    if (std::exchange(recreate, false)) { source->deleteCollection("main"); source->createCollection("main"); }
    return nullptr;
  });
  auto interrupted = pull();
  EXPECT_NE(0, interrupted.first);
  EXPECT_NE(std::string::npos, interrupted.second.find("source incarnation changed"));
  EXPECT_EQ(0, pull().first);
}

TEST_F(ReplicationFollowerTest, followsCollectionsOfEveryTenant) {
  startSource();
  CollectionId docs{"acme", "docs"};
  { CollectionHelper h(*source, docs); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  startFollower();
  auto target = source->getCollection(docs)->getShard()->getSnapshots().snapshot()->id;
  ASSERT_TRUE(until([&] {
    try { return follower->getCollection(docs)->getShard()->getSnapshots().snapshot()->id == target; }
    catch (const CollectionResolutionError&) { return false; }
  })) << status();
  EXPECT_EQ(1, follower->getCollection(docs)->getReaderManager().getReader()->liveDocs());
  EXPECT_TRUE(std::filesystem::exists(path / "follower" / "t" / "acme" / "i" / target.incarnation));
  EXPECT_NE(std::string::npos, status().find("\"tenant\":\"acme\""));
  ASSERT_TRUE(until([&] {
    return std::ranges::any_of(source->getReplication().status(), [&](const auto& row) { return row.collection == docs; });
  }));
}


TEST_F(ReplicationFollowerTest, nodeIdConfig) {
  LuxirConfig config;
  CLI::App app;
  config.addOptions(app);
  app.parse("--node.id reader-a");
  EXPECT_EQ("reader-a", config.node.id);
  EXPECT_NO_THROW(config.normalize());

  config.node.id = std::string(250, 'n') + " :\"~!";
  EXPECT_EQ(config.node.id, LuxirNode(config).nodeId());
  for (const auto& id : std::vector<std::string>{".", "..", "a/b", "a\\b", "\n", "\x7f", "\x80",
                                               std::string("a\0b", 3), std::string(256, 'n')}) {
    config.node.id = id;
    EXPECT_THROW(config.normalize(), std::invalid_argument);
  }
  EXPECT_THROW(LuxirNode{config}, std::invalid_argument); // a config assembled in code is checked too
  config.node.id.clear();
  EXPECT_NO_THROW(config.normalize()); // empty requests automatic resolution
}

TEST_F(ReplicationFollowerTest, tenantFilterConfig) {
  LuxirConfig config;
  CLI::App app;
  config.addOptions(app);
  app.parse("--replication.tenants beta,alpha,beta --replication.max-acknowledgments 17");
  EXPECT_EQ((std::vector<std::string>{"alpha", "beta"}), config.replication.tenantFilter());
  EXPECT_EQ(17u, config.replication.max_acknowledgments);
  config.replication.tenants.clear();
  EXPECT_TRUE(config.replication.tenantFilter().empty());
  for (auto tenants : {",alpha", "alpha,", "alpha,,beta", "Alpha", "alpha/beta", "alpha, beta"}) {
    config.replication.tenants = tenants;
    EXPECT_THROW(config.replication.validate(), InvalidCollectionNameError) << tenants;
  }
  config.replication.tenants.clear();
  config.replication.max_acknowledgments = 0;
  EXPECT_THROW(config.replication.validate(), std::invalid_argument);
}

TEST_F(ReplicationFollowerTest, filteredFollowerIgnoresOtherTenants) {
  startSource();
  CollectionId alpha{"alpha", "docs"}, beta{"beta", "docs"};
  source->createCollection(alpha); source->createCollection(beta);
  followerConfig.replication.tenants = "alpha";
  std::pmr::monotonic_buffer_resource received;
  auto join = scope_guard([&] { stopFollower(); });
  Signal::listen("replicationCatalogReceived", [&](void* value, void*, void*) -> void* {
    // Also enforce membership locally if a peer returns an unfiltered catalog.
    *(api::ReplicationCatalog*)value = source->getReplication().catalog(received);
    return nullptr;
  });
  startFollower();
  ASSERT_TRUE(caughtUp(alpha)); ASSERT_TRUE(acknowledged(alpha));
  EXPECT_THROW(follower->getCollection(beta), CollectionNotFoundError);
  EXPECT_THROW(follower->getCollection("main"), CollectionNotFoundError);
  source->deleteCollection(beta);
  { CollectionHelper h(*source, alpha); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp(alpha));
  std::pmr::monotonic_buffer_resource arena;
  api::ReplicationStatus stats;
  follower->getFollower()->stats(stats, arena);
  ASSERT_EQ(1u, stats.collections.size());
  EXPECT_EQ("alpha", stats.collections[0].tenant);
  for (const auto& row : source->getReplication().status()) EXPECT_EQ(alpha, row.collection);
}

TEST_F(ReplicationFollowerTest, narrowerRestartOrphansCopiesAndDropsBarrierMembership) {
  // Retain source liveness throughout restart so subscription change, not expiry, releases membership.
  sourceConfig.replication.follower_timeout_ms = 60000;
  followerConfig.server.http.port = 9500; // the restarted follower keeps its name
  startSource();
  CollectionId alpha{"alpha", "docs"}, beta{"beta", "docs"};
  source->createCollection(alpha); source->createCollection(beta);
  startFollower();
  ASSERT_TRUE(caughtUp(alpha)); ASSERT_TRUE(caughtUp(beta)); ASSERT_TRUE(acknowledged(beta));
  auto token = source->getCollection(beta)->getShard()->getSnapshots().snapshot()->id;
  auto barrier = source->getReplication().capture({api::AllReplicas{}}, beta, token);
  ASSERT_EQ(1u, barrier.members.size());
  stopFollower();
  followerConfig.replication.tenants = "alpha";
  startFollower();
  ASSERT_TRUE(until([&] { return source->getReplication().progress(barrier, beta, token).wanted == 0; }));
  ASSERT_TRUE(stateIs("orphan"));
  auto before = follower->getCollection(beta)->getShard()->getSnapshots().snapshot()->id;
  source->deleteCollection(beta);
  { CollectionHelper h(*source, alpha); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp(alpha));
  EXPECT_EQ(before, follower->getCollection(beta)->getShard()->getSnapshots().snapshot()->id);
  // Restart disconnected: the filter alone authorizes orphan deletion.
  stopFollower(); sourceServer.reset();
  startFollower();
  EXPECT_TRUE(stateIs("orphan"));
  EXPECT_NO_THROW(follower->getFollower()->deleteOrphan(beta));
  EXPECT_THROW(follower->getCollection(beta), CollectionNotFoundError);
  EXPECT_THROW(follower->getFollower()->deleteOrphan(alpha), ReadOnlyError);
  std::pmr::monotonic_buffer_resource arena;
  api::ReplicationStatus stats;
  follower->getFollower()->stats(stats, arena);
  EXPECT_FALSE(std::ranges::any_of(stats.collections, [](const auto& row) { return row.tenant == "beta"; }));
  FSDirectory dir(std::filesystem::path(followerConfig.store.data_dir) / "node");
  EXPECT_FALSE(ReplicationState::read(dir.readAll("replication.json").value()).tenants.contains("beta"));
}

TEST_F(ReplicationFollowerTest, reinclusionRestoresDeletedLocalCopy) {
  startSource();
  CollectionId beta{"beta", "docs"};
  { CollectionHelper h(*source, beta); ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success); }
  startFollower(); ASSERT_TRUE(caughtUp(beta));
  auto original = follower->getCollection(beta)->getShard()->getSnapshots().snapshot()->id;
  stopFollower();
  followerConfig.replication.tenants = "t0";
  startFollower();
  follower->getFollower()->deleteOrphan(beta);
  EXPECT_THROW(follower->getCollection(beta), CollectionNotFoundError);
  stopFollower();
  followerConfig.replication.tenants.clear();
  startFollower();
  ASSERT_TRUE(caughtUp(beta)) << status();
  EXPECT_EQ(original, follower->getCollection(beta)->getShard()->getSnapshots().snapshot()->id);
  EXPECT_EQ(1, follower->getCollection(beta)->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, excludedHistorySurvivesUntilReinclusion) {
  startSource();
  CollectionId beta{"beta", "docs"};
  { CollectionHelper h(*source, beta); ASSERT_TRUE(h.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success); }
  startFollower(); ASSERT_TRUE(caughtUp(beta));
  auto saved = [&] {
    FSDirectory dir(std::filesystem::path(followerConfig.store.data_dir) / "node");
    return ReplicationState::read(dir.readAll("replication.json").value()).collection(beta);
  };
  ASSERT_TRUE(until([&] { return !saved().boot.empty(); }));
  stopFollower();
  auto history = saved();
  followerConfig.replication.tenants = "t0";
  source->deleteCollection(beta);
  startFollower(); ASSERT_TRUE(caughtUp()); ASSERT_TRUE(stateIs("orphan"));
  stopFollower();
  EXPECT_EQ(history.boot, saved().boot);
  EXPECT_EQ(history.replace_empty, saved().replace_empty);
  EXPECT_EQ(history.advertised, saved().advertised);
  followerConfig.replication.tenants.clear();
  startFollower();
  ASSERT_TRUE(until([&] {
    try { follower->getCollection(beta); return false; }
    catch (const CollectionUnavailableError&) { return false; } // delete still in progress
    catch (const CollectionNotFoundError&) { return true; }
  })); // same-boot catalog absence becomes authoritative again
}

TEST_F(ReplicationFollowerTest, invalidCatalogIsRejectedBeforeApplyingAnyEntry) {
  startSource(); startFollower(); ASSERT_TRUE(caughtUp());
  stopFollower();
  auto serving = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  source->deleteCollection("main");
  std::array<api::ReplicationCatalogEntry, 2> entries;
  std::string token = serving.token();
  std::string digest(16, '0'); // well-formed; these catalogs fail for other reasons
  std::atomic<int> mode{0};
  auto join = scope_guard([&] { stopFollower(); });
  Signal::listen("replicationCatalogReceived", [&](void* value, void*, void*) -> void* {
    // Fault injection into a real HTTP catalog: no partial absence or entry can be applied.
    entries = {{{.manifest_xxh3 = digest, .commit = token, .tenant = "alpha", .collection = "docs", .available = true},
                {.manifest_xxh3 = digest, .commit = token, .tenant = "alpha", .collection = "docs", .available = true}}};
    if (mode == 1) entries[1].tenant = "Bad";
    if (mode == 2) entries[1] = {.manifest_xxh3 = digest, .commit = "malformed", .tenant = "beta", .collection = "docs", .available = true};
    if (mode == 3) entries[1] = {.manifest_xxh3 = digest, .commit = "not-a-uuid:1", .tenant = "beta", .collection = "docs", .available = true};
    if (mode == 4) entries[1] = {.manifest_xxh3 = {}, .commit = {}, .tenant = "beta", .collection = "docs", .available = true};
    ((api::ReplicationCatalog*)value)->collections = entries;
    return nullptr;
  });
  for (mode = 0; mode < 5; mode++) {
    startFollower();
    ASSERT_TRUE(until([&] {
      std::pmr::monotonic_buffer_resource arena;
      api::ReplicationStatus stats;
      follower->getFollower()->stats(stats, arena);
      return !stats.connected.value_or(false) && !stats.collections.empty() && !stats.collections[0].last_error.empty();
    }));
    EXPECT_EQ(serving, follower->getCollection("main")->getShard()->getSnapshots().snapshot()->id);
    EXPECT_THROW(follower->getCollection(CollectionId{"alpha", "docs"}), CollectionNotFoundError);
    stopFollower();
  }
}

TEST_F(ReplicationFollowerTest, followersFetchFilesFromPeersAndVerifyAnnouncements) {
  startSource(); startFollower();
  {
    // A stored payload larger than one socket write exercises a whole peer transfer.
    CollectionHelper h(*source, "main");
    SchemaBuilder builder;
    auto& field = builder.field("payload");
    field.type = api::FieldDef::FieldClass::STRING;
    field.index = api::FieldDef::IndexMode::NONE;
    field.column = false;
    field.stored = true;
    h.collection().setSchema(builder.build(h.collection().getSchema().get()));
    std::string payload(2 * 1024 * 1024, 'a');
    uint32_t random = 1;
    for (auto& c : payload) { random = random * 1664525 + 1013904223; c = (char)(' ' + (random >> 24) % 95); }
    ASSERT_TRUE(h.indexAll({flatdoc("id", "a", "payload", payload), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(caughtUp());
  std::atomic<int> fromSource{0}, fromPeer{0};
  Signal::listen("replicationFileOpened", [&](void*, void*, void*) -> void* { fromSource++; return nullptr; });
  Signal::listen("replicationFileOpenedByIdentity", [&](void*, void*, void*) -> void* { fromPeer++; return nullptr; });
  auto unlisten = scope_guard([] {
    Signal::unlisten("replicationFileOpened"); Signal::unlisten("replicationFileOpenedByIdentity");
  });
  auto second = followerConfig;
  second.store.data_dir = (path / "second").string();
  // A dead peer is skipped; the live one serves every file.
  second.replication.peers = "http://127.0.0.1:1,http://127.0.0.1:" + std::to_string(followerServer->getPort());
  LuxirNode peerFed(second);
  auto target = source->getCollection("main")->getShard()->getSnapshots().snapshot()->id;
  ASSERT_TRUE(until([&] {
    try { return peerFed.getCollection("main")->getShard()->getSnapshots().snapshot()->id == target; }
    catch (const CollectionResolutionError&) { return false; }
  }));
  EXPECT_EQ(2, peerFed.getCollection("main")->getReaderManager().getReader()->liveDocs());
  EXPECT_GT(fromPeer.load(), 0);
  EXPECT_EQ(0, fromSource.load());

  // A manifest that does not match its announcement is never installed.
  std::deque<std::string> tampered;
  Signal::listen("replicationCatalogReceived", [&](void* catalog, void*, void*) -> void* {
    for (auto& entry : ((api::ReplicationCatalog*)catalog)->collections) {
      if (entry.manifest_xxh3.empty()) continue;
      tampered.push_back(CommitSnapshot::digestText(CommitSnapshot::parseDigest(entry.manifest_xxh3) ^ 1));
      const_cast<api::ReplicationCatalogEntry&>(entry).manifest_xxh3 = tampered.back();
    }
    return nullptr;
  });
  auto untamper = scope_guard([] { Signal::unlisten("replicationCatalogReceived"); });
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "c"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(until([&] { return status().find("manifest does not match its announcement") != std::string::npos; })) << status();
  EXPECT_EQ(2, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, corruptPeerCopiesAreFetchedAgainFromTheSource) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto installed = follower->getCollection("main")->getShard()->getSnapshots().snapshot();
  auto largest = std::ranges::max_element(installed->files, {}, &FileDescriptor::size);
  {
    // Same size, different bytes: the peer still offers it by identity.
    std::fstream file(path / "follower" / "t" / "t0" / "i" / installed->id.incarnation / largest->name,
                      std::ios::in | std::ios::out | std::ios::binary);
    char byte = 0;
    file.read(&byte, 1);
    file.seekp(0);
    byte = (char)~byte;
    file.write(&byte, 1);
  }
  std::atomic<int> fromSource{0};
  Signal::listen("replicationFileOpened", [&](void*, void*, void*) -> void* { fromSource++; return nullptr; });
  auto unlisten = scope_guard([] { Signal::unlisten("replicationFileOpened"); });
  auto second = followerConfig;
  second.store.data_dir = (path / "second").string();
  second.replication.peers = "http://127.0.0.1:" + std::to_string(followerServer->getPort());
  LuxirNode peerFed(second);
  ASSERT_TRUE(until([&] {
    try { return peerFed.getCollection("main")->getShard()->getSnapshots().snapshot()->id == installed->id; }
    catch (const CollectionResolutionError&) { return false; }
  }));
  EXPECT_EQ(2, peerFed.getCollection("main")->getReaderManager().getReader()->liveDocs());
  EXPECT_GT(fromSource.load(), 0);
}

// Full verification at startup refuses a damaged local copy, the follower
// fetches the file again, and promotion under the same policy refuses to link
// a damaged file.
TEST_F(ReplicationFollowerTest, corruptLocalFilesAreRefetchedAndNeverPromoted) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto installed = follower->getCollection("main")->getShard()->getSnapshots().snapshot();
  auto largest = *std::ranges::max_element(installed->files, {}, &FileDescriptor::size);
  auto flip = [&] {
    std::fstream file(path / "follower" / "t" / "t0" / "i" / installed->id.incarnation / largest.name,
                      std::ios::in | std::ios::out | std::ios::binary);
    char byte = 0;
    file.read(&byte, 1);
    file.seekp(0);
    byte = (char)~byte;
    file.write(&byte, 1);
  };
  stopFollower();
  flip();
  followerConfig.store.verify_on_open = "full";
  std::atomic<int> refetched{0};
  Signal::listen("replicationDownloadStart", [&](void* descriptor, void*, void*) -> void* {
    if (((FileDescriptor*)descriptor)->name == largest.name) refetched++;
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("replicationDownloadStart"); });
  startFollower();
  ASSERT_TRUE(caughtUp());
  EXPECT_EQ(1, refetched.load());
  EXPECT_EQ(2, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  stopFollower(); stopSource();
  flip();
  auto [code, output] = promote({}, {"--store.verify-on-open", "full"});
  EXPECT_NE(0, code);
  EXPECT_NE(std::string::npos, output.find("checksum mismatch: " + largest.name)) << output;
}

// A scrub hit on a follower repairs the copy in place: the collection is
// unavailable until the next sync re-verifies the local files, fetches only
// the damaged one and installs the same incarnation again.
TEST_F(ReplicationFollowerTest, scrubHitIsRepairedByTheNextSync) {
  followerConfig.store.scrub_max_bytes_per_sec = 0;
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto installed = follower->getCollection("main")->getShard()->getSnapshots().snapshot();
  auto largest = *std::ranges::max_element(installed->files, {}, &FileDescriptor::size);
  auto dir = path / "follower" / "t" / "t0" / "i" / installed->id.incarnation;
  {
    std::fstream file(dir / largest.name, std::ios::in | std::ios::out | std::ios::binary);
    char byte = 0;
    file.read(&byte, 1); file.seekp(0); byte = (char)~byte; file.write(&byte, 1);
  }
  std::atomic<int> downloads{0};
  std::vector<std::string> names;
  std::mutex namesMutex;
  Signal::listen("replicationDownloadStart", [&](void* descriptor, void*, void*) -> void* {
    std::lock_guard lock(namesMutex);
    names.push_back(((FileDescriptor*)descriptor)->name); downloads++;
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("replicationDownloadStart"); });
  EXPECT_EQ(1u, follower->getScrubber().scrub());
  EXPECT_TRUE(until([&] {
    try { return follower->getCollection("main")->getShard() != nullptr; }
    catch (const CollectionUnavailableError&) { return false; }
  }));
  ASSERT_TRUE(caughtUp());
  EXPECT_EQ(2, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  EXPECT_EQ(1, downloads.load());
  { std::lock_guard lock(namesMutex); EXPECT_EQ(std::vector<std::string>{largest.name}, names); }
  EXPECT_TRUE(std::ranges::none_of(std::filesystem::directory_iterator(dir), [](const auto& entry) {
    return entry.path().filename().string().starts_with("corrupted_");
  }));
  // Repaired, so a second pass finds nothing.
  EXPECT_EQ(0u, follower->getScrubber().scrub());
}

TEST_F(ReplicationFollowerTest, installPreservesMarkerWrittenAfterStaging) {
  startSource();
  auto snapshot = source->getCollection("main")->getShard()->getSnapshots().snapshot();
  followerConfig.replication.source = "http://127.0.0.1:" + std::to_string(sourcePort);
  LuxirNode replica(followerConfig, LuxirNode::Mode::PULL);
  auto& catalog = replica.collections().catalog();
  auto dir = catalog.directory(catalog.reserve("main", snapshot->id.incarnation));
  CorruptionMarker::write(*dir, std::array{std::string("s0_absent")}, "before staging");
  std::vector<std::string> suspects{snapshot->files.at(0).name};
  Signal::listen("snapshotRootDurable", [&](void*, void*, void*) -> void* {
    CorruptionMarker::write(*dir, suspects, "after staging");
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("snapshotRootDurable"); });
  std::ostringstream output;
  ASSERT_TRUE(replica.getFollower()->pull(output)) << output.str();
  EXPECT_EQ(suspects, CorruptionMarker::read(*dir).suspects);
}

TEST_F(ReplicationFollowerTest, repairDownloadsIntactSuspectFile) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto collection = follower->getCollection("main");
  auto snapshot = collection->getShard()->getSnapshots().snapshot();
  std::array<FileDescriptor, 1> suspects{snapshot->files.front()};
  std::array<std::string, 1> names{suspects[0].name};
  std::vector<std::string> downloads;
  std::mutex mutex;
  Signal::listen("replicationDownloadStart", [&](void* descriptor, void*, void*) -> void* {
    std::lock_guard lock(mutex);
    downloads.push_back(((FileDescriptor*)descriptor)->name);
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("replicationDownloadStart"); });
  follower->collections().fail(CollectionId::of("main"), collection, "suspect intact file", names);
  follower->getFollower()->repair(CollectionId::of("main"), collection, "suspect intact file", suspects);
  ASSERT_TRUE(caughtUp());
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  { std::lock_guard lock(mutex); EXPECT_EQ(std::vector<std::string>{names[0]}, downloads); }
}

TEST_F(ReplicationFollowerTest, staleRepairLeavesUnrelatedReplacementAvailable) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto old = follower->getCollection("main");
  std::array<FileDescriptor, 1> suspects{old->getShard()->getSnapshots().snapshot()->files.front()};
  source->deleteCollection("main"); source->createCollection("main");
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "new"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto current = follower->getCollection("main");
  ASSERT_NE(old, current);
  auto files = current->getShard()->getSnapshots().snapshot()->files;
  ASSERT_NE(files.end(), std::ranges::find(files, suspects[0].name, &FileDescriptor::name));
  ASSERT_EQ(files.end(), std::ranges::find(files, suspects[0]));
  std::atomic<unsigned> downloads{0};
  std::atomic<bool> processed{false};
  Signal::listen("replicationDownloadStart", [&](void*, void*, void*) -> void* { downloads++; return nullptr; });
  Signal::listen("replicationRepairProcessed", [&](void*, void*, void*) -> void* { processed = true; return nullptr; });
  auto cleanup = scope_guard([&] { stopFollower(); });
  old->fail("late scrub result");
  follower->getFollower()->repair(CollectionId::of("main"), old, "late scrub result", suspects);
  ASSERT_TRUE(until([&] { return processed.load(); }));
  EXPECT_EQ(current, follower->getCollection("main"));
  EXPECT_EQ(1, current->getReaderManager().getReader()->liveDocs());
  EXPECT_EQ(0u, downloads.load());
}

TEST_F(ReplicationFollowerTest, delayedRepairRefetchesSuspectsLinkedIntoReplacement) {
  auto old = serveThenReplaceIncarnation();
  std::array<FileDescriptor, 1> suspects{old->getShard()->getSnapshots().snapshot()->files.front()};
  // The report arrives once the replacement is visible, before the follower records the switch.
  std::atomic<bool> reported{false};
  std::atomic<unsigned> downloads{0}, otherDownloads{0};
  Signal::listen("replicationDownloadStart", [&](void* descriptor, void*, void*) -> void* {
    if (!reported) return nullptr;
    if (((FileDescriptor*)descriptor)->name == suspects[0].name) downloads++;
    else otherDownloads++;
    return nullptr;
  });
  auto* catalog = &follower->collections().catalog("t0");
  Signal::listen("catalogRead", [&](void* reader, void*, void*) -> void* {
    if (reader != catalog || reported) return nullptr;
    try { if (follower->getCollection("main") == old) return nullptr; }
    catch (const CollectionUnavailableError&) { return nullptr; }
    reported = true;
    old->fail("late scrub result");
    follower->getFollower()->repair(CollectionId::of("main"), old, "late scrub result", suspects);
    return nullptr;
  });
  auto cleanup = scope_guard([&] { stopFollower(); });
  startSource();
  ASSERT_TRUE(until([&] { return downloads.load() == 1; }));
  ASSERT_TRUE(caughtUp());
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
  EXPECT_EQ(1u, downloads.load());
  EXPECT_EQ(0u, otherDownloads.load());
}

// A report that arrives before a mapping attempt fails still reaches the replacement on the retry.
TEST_F(ReplicationFollowerTest, repairSurvivesFailedMappingAttempt) {
  auto old = serveThenReplaceIncarnation();
  std::array<FileDescriptor, 1> suspects{old->getShard()->getSnapshots().snapshot()->files.front()};
  std::atomic<bool> reported{false};
  std::atomic<unsigned> downloads{0};
  Signal::listen("replicationDownloadStart", [&](void* descriptor, void*, void*) -> void* {
    if (reported && ((FileDescriptor*)descriptor)->name == suspects[0].name) downloads++;
    return nullptr;
  });
  Signal::listen("replicationMappingReady", [&](void*, void*, void*) -> void* {
    if (reported.exchange(true)) return nullptr;
    old->fail("late scrub result");
    follower->getFollower()->repair(CollectionId::of("main"), old, "late scrub result", suspects);
    throw std::runtime_error("injected mapping failure");
  });
  auto cleanup = scope_guard([&] { stopFollower(); });
  startSource();
  ASSERT_TRUE(until([&] { return downloads.load() >= 1; }));
  ASSERT_TRUE(caughtUp());
  EXPECT_EQ(1, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, promotionPreservesSuspectFiles) {
  startSource(); startFollower();
  { CollectionHelper h(*source, "main"); ASSERT_TRUE(h.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success); }
  ASSERT_TRUE(caughtUp());
  auto snapshot = follower->getCollection("main")->getShard()->getSnapshots().snapshot();
  auto suspect = *std::ranges::max_element(snapshot->files, {}, &FileDescriptor::size);
  auto dir = path / "follower" / "t" / "t0" / "i" / snapshot->id.incarnation;
  stopFollower(); stopSource();
  {
    FSDirectory sourceDir(dir);
    std::array<std::string, 2> suspects{suspect.name, "s0_absent"};
    CorruptionMarker::write(sourceDir, suspects, "pending scrub hit");
    std::fstream file(dir / suspect.name, std::ios::in | std::ios::out | std::ios::binary);
    char byte = 0;
    file.read(&byte, 1); file.seekp(0); byte = (char)~byte; file.write(&byte, 1);
  }
  auto [code, output] = promote();
  ASSERT_EQ(0, code) << output;
  {
    FSDirFactory factory(followerConfig.store.data_dir);
    TenantCatalog storage(factory);
    auto selected = storage.current("main");
    ASSERT_TRUE(selected);
    EXPECT_NE(snapshot->id.incarnation, *selected);
    EXPECT_EQ(std::vector<std::string>{suspect.name}, CorruptionMarker::read(*storage.directory(*selected)).suspects);
  }
  auto writerConfig = followerConfig;
  writerConfig.replication.source.clear();
  LuxirNode writer(writerConfig);
  EXPECT_THROW(writer.getCollection("main"), CollectionUnavailableError);
  EXPECT_NE(std::string::npos, writer.collections().get(CollectionId::of("main"))->getUnavailableReason().find("checksum mismatch: " + suspect.name));
}

// A replica reopens each installed snapshot from the reader it serves: an
// unchanged segment keeps its PostingsReader and live docs, a changed one
// only its PostingsReader, and a new one is opened.
TEST_F(ReplicationFollowerTest, replicaReopenSharesUnchangedSegments) {
  startSource(); startFollower();
  CollectionHelper h(*source, "main");
  ASSERT_TRUE(h.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.indexAll({flatdoc("id", "c"), flatdoc("id", "d")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.deleteById("a", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  auto& readers = follower->getCollection("main")->getReaderManager();
  auto before = readers.getReader();
  ASSERT_EQ(2u, before->segments().size());
  ASSERT_TRUE(h.deleteById("c", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  auto deleted = readers.getReader();
  ASSERT_EQ(2u, deleted->segments().size());
  EXPECT_EQ(2, deleted->liveDocs());
  for (size_t i = 0; i < 2; i++) {
    EXPECT_EQ(&before->segments()[i].postingsReader(), &deleted->segments()[i].postingsReader());
  }
  EXPECT_EQ(before->segments()[0].liveDocs(), deleted->segments()[0].liveDocs());
  EXPECT_NE(nullptr, deleted->segments()[1].liveDocs());
  ASSERT_TRUE(h.index(flatdoc("id", "e"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp());
  auto added = readers.getReader();
  ASSERT_EQ(3u, added->segments().size());
  for (size_t i = 0; i < 2; i++) {
    EXPECT_EQ(&deleted->segments()[i].postingsReader(), &added->segments()[i].postingsReader());
    EXPECT_EQ(deleted->segments()[i].liveDocs(), added->segments()[i].liveDocs());
  }
  before.reset();
  deleted.reset();
  HttpReq search(followerServer->getPort());
  search.matchQuery("id", "d").withStats().execute();
  EXPECT_EQ(200, search.status());
  EXPECT_EQ(1, search.found());
}

}

namespace luxir::test {
TEST_F(ReplicationFollowerTest, renameAndSwapReuseIncarnationsAndPromote) {
  startSource();
  CollectionHelper a(*source, "a"), b(*source, "b");
  ASSERT_TRUE(a.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(b.indexAll({flatdoc("id", "b"), flatdoc("id", "c")}, UpdateMessage::COMMIT).success);
  startFollower(); ASSERT_TRUE(caughtUp()); ASSERT_TRUE(caughtUp("a")); ASSERT_TRUE(caughtUp("b"));
  auto first = follower->getCollection("a"), second = follower->getCollection("b");
  std::atomic<int> downloads{0};
  Signal::listen("replicationDownloadStart", [&](void*, void*, void*) -> void* { downloads++; return nullptr; });
  auto unlisten = scope_guard([] { Signal::unlisten("replicationDownloadStart"); });
  source->renameCollection(CollectionId::of("a"), CollectionId::of("renamed"));
  ASSERT_TRUE(caughtUp("renamed"));
  EXPECT_EQ(first, follower->getCollection("renamed"));
  EXPECT_THROW(follower->getCollection("a"), CollectionNotFoundError);
  std::atomic<bool> stop{false}, valid{true};
  auto observer = std::async(std::launch::async, [&] {
    while (!stop) {
      auto left = follower->collections().get(CollectionId::of("renamed"));
      auto right = follower->collections().get(CollectionId::of("b"));
      if ((left != first && left != second) || (right != first && right != second)) valid = false;
    }
  });
  auto stopObserver = scope_guard([&] { stop = true; });
  source->swapCollections(CollectionId::of("renamed"), CollectionId::of("b"));
  bool converged = caughtUp("renamed") && caughtUp("b");
  stop = true; observer.get();
  ASSERT_TRUE(converged); EXPECT_TRUE(valid); EXPECT_EQ(0, downloads);
  EXPECT_EQ(first, follower->getCollection("b"));
  EXPECT_EQ(CollectionId::of("b"), first->getId());
  stopFollower();
  auto result = promote(); ASSERT_EQ(0, result.first) << result.second;
  followerConfig.replication.source.clear();
  LuxirNode promoted(followerConfig);
  EXPECT_EQ(1, promoted.getCollection("b")->getReaderManager().getReader()->liveDocs());
  EXPECT_EQ(2, promoted.getCollection("renamed")->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, restartAfterDurableMappingBeforeLookupPublication) {
  startSource();
  CollectionHelper a(*source, "a"), b(*source, "b");
  ASSERT_TRUE(a.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(b.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  startFollower(); ASSERT_TRUE(caughtUp("a")); ASSERT_TRUE(caughtUp("b"));
  auto before = follower->getCollection("a");
  auto wanted = source->collections().catalog().current("b");
  auto* collections = &follower->collections();
  Signal::listen("collectionMappingPublished", [collections](void* owner, void*, void*) -> void* {
    if (owner == collections) throw FileIOException("stop after durable catalog");
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("collectionMappingPublished"); });
  source->swapCollections(CollectionId::of("a"), CollectionId::of("b"));
  ASSERT_TRUE(until([&] { return follower->collections().catalog().current("a") == wanted; }));
  EXPECT_EQ(before, follower->getCollection("a"));
  stopFollower();
  Signal::unlisten("collectionMappingPublished");
  startFollower(); ASSERT_TRUE(caughtUp("a")); ASSERT_TRUE(caughtUp("b"));
}
}

namespace luxir::test {
TEST_F(ReplicationFollowerTest, swapMakesMissingCounterpartUnavailableWhileDownloading) {
  startSource();
  CollectionHelper a(*source, "a"), b(*source, "b");
  ASSERT_TRUE(a.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(b.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  startFollower(); ASSERT_TRUE(caughtUp("a")); ASSERT_TRUE(caughtUp("b"));
  stopFollower();
  source->deleteCollection("a");
  CollectionHelper c(*source, "c");
  ASSERT_TRUE(c.indexAll({flatdoc("id", "c"), flatdoc("id", "d")}, UpdateMessage::COMMIT).success);
  source->swapCollections(CollectionId::of("b"), CollectionId::of("c"));
  std::atomic<bool> paused{false};
  std::promise<void> blocked;
  auto downloadStarted = blocked.get_future();
  std::latch resume(1);
  bool released = false;
  Signal::listen("replicationDownloadStart", [&](void*, void* name, void*) -> void* {
    // main may still need its initial schema file; only pause the missing counterpart.
    if (*(CollectionId*)name == CollectionId::of("b") && !paused.exchange(true)) {
      blocked.set_value();
      resume.wait();
    }
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    if (!released) resume.count_down();
    stopFollower();
    Signal::unlisten("replicationDownloadStart");
  });
  startFollower();
  ASSERT_EQ(std::future_status::ready, downloadStarted.wait_for(10s));
  ASSERT_TRUE(caughtUp("c"));
  {
    // c can flip before the remapping finishes removing a. Join that transition.
    auto transition = follower->collections().catalog().transition();
    EXPECT_THROW(follower->getCollection("a"), CollectionNotFoundError);
    EXPECT_THROW(follower->getCollection("b"), CollectionUnavailableError);
    EXPECT_EQ(1, follower->getCollection("c")->getReaderManager().getReader()->liveDocs());
  }
  released = true; resume.count_down();
  ASSERT_TRUE(caughtUp("b")); ASSERT_TRUE(caughtUp("c"));
  EXPECT_THROW(follower->getCollection("a"), CollectionNotFoundError);
  auto rejected = httpRequest(followerServer->getPort(), http::verb::post, "/collections/_swap", R"({"a":"b","b":"c"})");
  EXPECT_EQ(403, rejected.result_int());
}
}

namespace luxir::test {
TEST_F(ReplicationFollowerTest, failedDownloadDoesNotBlockOtherNames) {
  followerConfig.replication.downloads = 2;
  startSource();
  for (auto name : {"a", "b", "c"}) {
    CollectionHelper h(*source, name);
    ASSERT_TRUE(h.index(flatdoc("id", name), UpdateMessage::COMMIT).success);
  }
  startFollower();
  ASSERT_TRUE(caughtUp("a")); ASSERT_TRUE(caughtUp("b")); ASSERT_TRUE(caughtUp("c"));
  stopFollower();
  for (auto name : {"stuck", "ready"}) {
    CollectionHelper h(*source, name);
    ASSERT_TRUE(h.index(flatdoc("id", name), UpdateMessage::COMMIT).success);
  }
  std::atomic<bool> fail{true};
  auto cleanup = scope_guard([&] { stopFollower(); Signal::unlisten("replicationDownloadStart"); });
  Signal::listen("replicationDownloadStart", [&](void*, void* name, void*) -> void* {
    if (fail && ((CollectionId*)name)->name == "stuck") throw FileIOException("download unavailable");
    return nullptr;
  });
  startFollower();
  ASSERT_TRUE(until([&] { return status().find("download unavailable") != std::string::npos; }));
  auto a = follower->getCollection("a"), b = follower->getCollection("b"), c = follower->getCollection("c");
  source->renameCollection(CollectionId::of("a"), CollectionId::of("renamed"));
  source->swapCollections(CollectionId::of("b"), CollectionId::of("c"));
  ASSERT_TRUE(caughtUp("ready")); ASSERT_TRUE(caughtUp("renamed"));
  ASSERT_TRUE(caughtUp("b")); ASSERT_TRUE(caughtUp("c"));
  EXPECT_EQ(a, follower->getCollection("renamed"));
  EXPECT_EQ(c, follower->getCollection("b")); EXPECT_EQ(b, follower->getCollection("c"));
  EXPECT_THROW(follower->getCollection("stuck"), CollectionUnavailableError);
  fail = false;
  ASSERT_TRUE(caughtUp("stuck"));
}
}

namespace luxir::test {
TEST_F(ReplicationFollowerTest, swappedUnreadableIncarnationStaysReservedForRepair) {
  startSource();
  for (auto name : {"a", "b"}) {
    CollectionHelper h(*source, name);
    ASSERT_TRUE(h.index(flatdoc("id", name), UpdateMessage::COMMIT).success);
  }
  startFollower(); ASSERT_TRUE(caughtUp("a")); ASSERT_TRUE(caughtUp("b"));
  auto broken = follower->getCollection("b")->getShard()->getSnapshots().snapshot();
  stopFollower();
  auto directory = path / "follower" / "t" / "t0" / "i" / broken->id.incarnation;
  std::filesystem::remove(directory / broken->manifestName());
  source->swapCollections(CollectionId::of("a"), CollectionId::of("b"));
  std::atomic<bool> fail{true};
  auto cleanup = scope_guard([&] { stopFollower(); Signal::unlisten("snapshotRootDurable"); });
  Signal::listen("snapshotRootDurable", [&](void*, void*, void*) -> void* {
    if (fail) throw FileIOException("repair interrupted");
    return nullptr;
  });
  startFollower(); ASSERT_TRUE(caughtUp("b"));
  EXPECT_THROW(follower->getCollection("a"), CollectionUnavailableError);
  auto entries = follower->collections().catalog().read().entries;
  auto entry = std::ranges::find(entries, broken->id.incarnation, &TenantCatalog::Entry::id);
  ASSERT_NE(entry, entries.end()); EXPECT_EQ("reserved", entry->state); EXPECT_EQ("a", entry->name);
  EXPECT_TRUE(IncarnationState::read(*follower->collections().catalog().directory(broken->id.incarnation)));
  fail = false; ASSERT_TRUE(caughtUp("a"));
}
}

namespace luxir::test {
TEST_F(ReplicationFollowerTest, incompatibleManifestKeepsLocalCopy) {
  followerConfig.replication.retry_ms = 1000;
  startSource();
  CollectionHelper main(*source, "main"), healthy(*source, "healthy");
  ASSERT_TRUE(main.index(flatdoc("id", "old"), UpdateMessage::COMMIT).success);
  startFollower(); ASSERT_TRUE(caughtUp()) << status(); ASSERT_TRUE(caughtUp("healthy")) << status();
  auto local = follower->getCollection("main")->getShard()->getSnapshots().snapshot();
  stopFollower();
  ASSERT_TRUE(main.index(flatdoc("id", "new"), UpdateMessage::COMMIT).success);
  auto& snapshots = main.collection().getShard()->getSnapshots();
  auto valid = snapshots.snapshot();
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(valid->bytes, arena);
  info.version = IndexFormat::VERSION + 1;
  auto bytes = std::make_shared<std::vector<std::byte>>();
  ASSERT_TRUE(api::encode(info, *bytes));
  auto incompatible = std::make_shared<CommitSnapshot>(*valid);
  incompatible->bytes = bytes; incompatible->digest = CommitSnapshot::digestOf(*bytes);
  snapshots.publish(incompatible, snapshots.readers.getReader());
  startFollower(manualClock());
  ASSERT_TRUE(until([&] { return status().find(IndexFormatError(info.version).what()) != std::string::npos; }));
  ASSERT_TRUE(healthy.index(flatdoc("id", "progress"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(caughtUp("healthy")); // other work runs while this collection is backed off
  auto& installed = follower->getCollection("main")->getShard()->getSnapshots();
  EXPECT_EQ(local->id, installed.snapshot()->id);
  EXPECT_EQ(1, installed.readers.getReader()->liveDocs());
  for (const auto& file : local->files) EXPECT_TRUE(installed.dir.openFile(file.name));
  snapshots.publish(valid, snapshots.readers.getReader());
  while (snapshots.testEvictOldest()) {} // discard pins of the incompatible bytes
  // A retry can still precede the new announcement, and then backs off again.
  ASSERT_TRUE(until([&] { advance(1s); return installed.snapshot()->id == valid->id; })) << status();
  EXPECT_EQ(2, follower->getCollection("main")->getReaderManager().getReader()->liveDocs());
}

TEST_F(ReplicationFollowerTest, promotionPreservesIncompatibleSavedTarget) {
  startSource();
  CollectionHelper main(*source, "main");
  ASSERT_TRUE(main.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  startFollower(); ASSERT_TRUE(caughtUp()); stopFollower();
  std::string selected, target, root;
  {
    FSDirFactory factory(followerConfig.store.data_dir);
    TenantCatalog catalog(factory, "t0", "test", newUuid());
    catalog.adopt();
    selected = catalog.current("main").value();
    target = copySnapshot(catalog, "main", selected, Manifest::load(*catalog.directory(selected)));
    auto directory = catalog.directory(target);
    auto manifest = Manifest::load(*directory);
    std::pmr::monotonic_buffer_resource arena;
    auto info = Manifest::decode(manifest.bytes, arena);
    info.version = IndexFormat::VERSION + 1;
    std::vector<std::byte> bytes;
    ASSERT_TRUE(api::encode(info, bytes));
    root = Manifest::name(info.index_gen, info.writer_epoch);
    ASSERT_TRUE(directory->publishFile(root, Manifest::withFooter(bytes), Directory::PublishMode::REPLACE));
    auto metadata = factory.directory(StorageRoot::NODE_PRIVATE, "");
    auto state = ReplicationState::read(metadata->readAll("replication.json").value());
    state.incarnation("t0", selected).promoted = target;
    state.write(*metadata);
  }
  auto result = promote();
  EXPECT_NE(0, result.first) << result.second;
  EXPECT_NE(std::string::npos, result.second.find(IndexFormatError(IndexFormat::VERSION + 1).what()));
  EXPECT_EQ(selected, selectedIncarnation(followerConfig.store.data_dir));
  auto base = path / "follower";
  EXPECT_TRUE(std::filesystem::exists(base / "t" / "t0" / "i" / target / root));
  EXPECT_TRUE(std::filesystem::exists(base / "node" / "replication.json"));
}

TEST_F(ReplicationFollowerTest, promoteRefusesAnUnreadableDirectory) {
  auto older = path / "older-layout";
  std::filesystem::create_directories(older / "t");
  std::filesystem::create_directories(older / "node");
  std::ofstream(older / "node" / "replication.json") << "{}";
  std::ofstream(older / "t" / "LAYOUT") << "tenant/collection/incarnation 1\n";
  auto refused = promote(older.string());
  EXPECT_EQ(1, refused.first);
  EXPECT_NE(std::string::npos, refused.second.find("Promote failed: data directory fs:" + older.string() + ": ")) << refused.second;
  EXPECT_NE(std::string::npos, refused.second.find("no LAYOUT marker but is not empty (first entries: \"t\")")) << refused.second;
  EXPECT_NE(std::string::npos, refused.second.find("check the path or finish an interrupted copy")) << refused.second;
  EXPECT_EQ(std::string::npos, refused.second.find("reindex"));
}

TEST_F(ReplicationFollowerTest, largestSpaceMergeRowsTravelWithManifest) {
  sourceConfig.index.merge_factor = 10;
  startSource();
  {
    CollectionHelper helper(*source);
    CollectionHelper::UpdateBuilder input;
    nested_test::add(input, R"({"id":"a","items_nested":[{},{},{},{},{},{},{},{},{},{},{},{}]})");
    input.commit(); ASSERT_TRUE(helper.submit(input).success);
    ASSERT_TRUE(helper.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  }
  startFollower(); ASSERT_TRUE(caughtUp());
  auto check = [&](size_t segments) {
    auto leader = source->getCollection("main")->getShard()->getSnapshots().snapshot();
    auto replica = follower->getCollection("main")->getShard()->getSnapshots().snapshot();
    EXPECT_EQ(*leader->bytes, *replica->bytes);
    std::pmr::monotonic_buffer_resource arena;
    auto info = Manifest::decode(replica->bytes, arena);
    ASSERT_EQ(segments, info.segments.size());
    EXPECT_EQ(12, info.segments[0].merge_rows);
    if (segments == 2) { EXPECT_FALSE(info.segments[1].merge_rows); }
    auto writer = source->getCollection("main")->getShard()->getIndexWriter();
    auto stats = writer->stats(true, false);
    ASSERT_EQ(segments, stats.segmentStats.size());
    auto nested = std::ranges::find(stats.segmentStats, info.segments[0].seg_id, &IndexWriter::SegmentStats::segId);
    ASSERT_NE(stats.segmentStats.end(), nested);
    EXPECT_EQ(1, nested->mergeLevel);
  };
  check(2);
  {
    CollectionHelper helper(*source);
    CollectionHelper::UpdateBuilder input;
    input.commit(true, 1); ASSERT_TRUE(helper.submit(input).success);
  }
  ASSERT_TRUE(caughtUp()); check(1);
  stopFollower(); stopSource(); startSource(); startFollower();
  ASSERT_TRUE(caughtUp()); check(1);
}

TEST_F(ReplicationFollowerTest, nestedSpacesPublishRootDeletesAndReloadTheirSchema) {
  startSource();
  {
    CollectionHelper h(*source);
    nested_test::setSchema(h.collection());
    for (int batch = 0; batch < 2; batch++) {
      SchemaBuilder settings;
      auto& outer = settings.field("items"); outer.type = api::FieldDef::FieldClass::NESTED; outer.reverse_map = batch != 0;
      auto& inner = settings.field("items.parts"); inner.type = api::FieldDef::FieldClass::NESTED; inner.reverse_map = batch == 0;
      settings.set(h.collection());
      CollectionHelper::UpdateBuilder input;
      for (int i = batch * 2; i < batch * 2 + 2; i++) nested_test::add(input, nested_test::DOCS[i]);
      input.commit(); ASSERT_TRUE(h.submit(input).success);
    }
  }
  startFollower(); ASSERT_TRUE(caughtUp());
  EXPECT_EQ(nested_test::INITIAL, nested_test::local(*source));
  EXPECT_EQ(nested_test::INITIAL, nested_test::local(*follower));
  EXPECT_EQ(nested_test::rowOperations(*source), nested_test::rowOperations(*follower));
  auto originalProjection = nested_test::retrieval(*source);
  EXPECT_EQ(originalProjection, nested_test::retrieval(*follower));
  auto replica = follower->getCollection("main");
  auto old = replica->getReaderManager().getReader();
  ASSERT_EQ(2u, old->segments().size());
  for (size_t i = 0; i < old->segments().size(); i++) {
    EXPECT_EQ(i != 0, old->segments()[i].segmentCore().ownership("items")->hasReverseMap());
    auto* parts = old->segments()[i].segmentCore().ownership("items.parts");
    if (i == 0) { ASSERT_NE(nullptr, parts); EXPECT_TRUE(parts->hasReverseMap()); }
    else EXPECT_EQ(nullptr, parts);
  }
  auto leaderOld = source->getCollection("main")->getReaderManager().getReader();
  {
    CollectionHelper h(*source);
    CollectionHelper::UpdateBuilder input;
    input.commit(true, 1); ASSERT_TRUE(h.submit(input).success);
  }
  ASSERT_TRUE(caughtUp());
  auto merged = replica->getReaderManager().getReader();
  ASSERT_EQ(1u, merged->segments().size());
  EXPECT_TRUE(merged->segments()[0].segmentCore().ownership("items")->hasReverseMap());
  EXPECT_FALSE(merged->segments()[0].segmentCore().ownership("items.parts")->hasReverseMap());
  EXPECT_EQ(nested_test::INITIAL, nested_test::local(*source));
  EXPECT_EQ(nested_test::INITIAL, nested_test::local(*follower));
  EXPECT_EQ(nested_test::rowOperations(*source), nested_test::rowOperations(*follower));
  EXPECT_EQ(nested_test::INITIAL, nested_test::local(*source, leaderOld));
  EXPECT_EQ(originalProjection, nested_test::retrieval(*source, leaderOld));
  EXPECT_EQ(originalProjection, nested_test::retrieval(*follower, old));
  EXPECT_EQ(nested_test::retrieval(*source), nested_test::retrieval(*follower));
  EXPECT_EQ(nested_test::INITIAL, nested_test::local(*follower, old));
  auto before = replica->getShard()->getSnapshots().snapshot();
  {
    CollectionHelper h(*source);
    ASSERT_TRUE(h.deleteById("a", UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(caughtUp());
  auto current = replica->getReaderManager().getReader();
  ASSERT_EQ(1u, current->segments().size());
  EXPECT_EQ(merged->segments()[0].segmentCoreShared(), current->segments()[0].segmentCoreShared());
  auto child = current->view("items");
  EXPECT_NE(child->segments()[0].liveCountBounds().first, child->segments()[0].liveCountBounds().second);
  auto after = replica->getShard()->getSnapshots().snapshot();
  uint64_t bytes = 0; size_t files = 0;
  for (const auto& file : after->files) {
    if (std::ranges::find(before->files, file) != before->files.end()) continue;
    bytes += file.size; ++files;
    EXPECT_NE(std::string::npos, file.name.find("__L")) << file.name;
  }
  EXPECT_EQ(1u, files);
  std::pmr::monotonic_buffer_resource arena;
  api::ReplicationStatus stats; follower->getFollower()->stats(stats, arena);
  ASSERT_EQ(1u, stats.collections.size()); EXPECT_EQ(bytes, stats.collections[0].bytes_downloaded);
  const nested_test::Counts deleted{{"notes",1},{"part_notes",1},{"implicit",1},{"group",1},{"explicit",1},{"exists",2},
      {"deep",1},{"deep_group",1},{"rows",2},{"rows.up",2},{"parts",1},
      {"parts.up",1},{"parts.root",1},{"parts.two",1}};
  EXPECT_EQ(deleted, nested_test::local(*source)); EXPECT_EQ(deleted, nested_test::local(*follower));
  EXPECT_EQ(nested_test::rowOperations(*source), nested_test::rowOperations(*follower));
  EXPECT_EQ(2, child->segments()[0].liveCountBounds().first);
  EXPECT_EQ(2, child->segments()[0].liveCountBounds().second);
  auto deletedProjection = nested_test::retrieval(*source);
  EXPECT_EQ(deletedProjection, nested_test::retrieval(*follower));
  EXPECT_EQ(originalProjection, nested_test::retrieval(*follower, old));
  EXPECT_EQ(nested_test::INITIAL, nested_test::local(*source, leaderOld));
  EXPECT_EQ(nested_test::INITIAL, nested_test::local(*follower, old));
  EXPECT_EQ(after->files, replica->getShard()->getSnapshots().snapshot()->files);
  EXPECT_EQ(after->files, source->getCollection("main")->getShard()->getSnapshots().snapshot()->files);
  {
    CollectionHelper h(*source);
    SchemaBuilder schema;
    schema.field("later").type = api::FieldDef::FieldClass::NESTED;
    auto& code = schema.field("later.code");
    code.type = api::FieldDef::FieldClass::STRING; code.stored = true; code.column = false;
    schema.set(h.collection());
    auto req = localReq(source->getSearchEngine());
    req->topDocs().exprQuery("later:*").countLimit().limit(0);
    req->execute(1); ASSERT_OK(req); EXPECT_EQ(0, req->getMatchCount());
    ASSERT_TRUE(caughtUp());
    auto empty = localReq(follower->getSearchEngine());
    empty->topDocs().allQuery().countLimit().limit(0).rawOp().domain.emplace().to = "later";
    empty->execute(1); ASSERT_OK(empty); EXPECT_EQ(0, empty->getMatchCount());
    CollectionHelper::UpdateBuilder input;
    nested_test::add(input, R"({"id":"late","later":{"code":"stored"}})");
    input.commit(); ASSERT_TRUE(h.submit(input).success);
  }
  ASSERT_TRUE(caughtUp());
  child.reset(); current.reset(); merged.reset(); old.reset(); leaderOld.reset();
  replica.reset(); before.reset(); after.reset();
  stopFollower(); stopSource(); startSource(); startFollower(); ASSERT_TRUE(caughtUp());
  EXPECT_EQ(deleted, nested_test::local(*source)); EXPECT_EQ(deleted, nested_test::local(*follower));
  EXPECT_EQ(nested_test::rowOperations(*source), nested_test::rowOperations(*follower));
  EXPECT_EQ(deletedProjection, nested_test::retrieval(*source));
  EXPECT_EQ(deletedProjection, nested_test::retrieval(*follower));
  for (auto* node : {source.get(), follower.get()}) {
    auto schema = node->getCollection("main")->getSchema();
    EXPECT_TRUE(((const NestedFieldType*)schema->resolveInput("items").fieldType)->reverseMap);
    EXPECT_FALSE(((const NestedFieldType*)schema->resolveInput("items.parts").fieldType)->reverseMap);
    auto reader = node->getCollection("main")->getReaderManager().getReader();
    EXPECT_TRUE(reader->segments()[0].segmentCore().ownership("items")->hasReverseMap());
    EXPECT_FALSE(reader->segments()[0].segmentCore().ownership("items.parts")->hasReverseMap());
    auto req = localReq(node->getSearchEngine());
    req->topDocs().allQuery().countLimit().fields({"code"}).rawOp().domain.emplace().to = "later";
    req->execute(1); ASSERT_OK(req); EXPECT_EQ(1, req->getMatchCount());
    EXPECT_TRUE(containsDoc(req->getDocs(), flatdoc("code", "stored")));
  }
}

}
