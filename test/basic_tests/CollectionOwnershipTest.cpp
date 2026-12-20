// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/CollectionHelper.h"
#include "test/HttpReq.h"
#include "test/TestUtils.h"
#include "luxir/server/HttpServer.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/server/ReplicationSource.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"
#include <atomic>
#include <thread>

using namespace luxir;
using namespace luxir::test;

namespace {
RAMDirFactory* sharedStore = nullptr;

class SharedRAM : public DirectoryFactory {
public:
  std::atomic<uint64_t> operations{0};
private:
  RAMDirFactory& shared;
  RAMDirFactory local;
  DirectoryFactory& root(StorageRoot root) { return root == StorageRoot::AUTHORITATIVE ? shared : local; }
public:
  explicit SharedRAM(RAMDirFactory& shared) : shared(shared) {}
  std::string describe() const override { return "ownership_test"; }
  std::shared_ptr<StorageMemory> memory() override { return shared.memory(); }
  std::shared_ptr<Directory> directory(StorageRoot r, std::string_view path, ViewOptions options = {}) override {
    operations++;
    return root(r).directory(r, path, std::move(options));
  }
  std::vector<Child> children(StorageRoot r, std::string_view path) override { operations++; return root(r).children(r, path); }
  bool removeTree(StorageRoot r, std::string_view path) override { operations++; return root(r).removeTree(r, path); }
};

const bool registered = [] {
  StorageRegistry::global().addBackend("ownership_test", [](const StorageContext&) {
    if (!sharedStore) throw std::logic_error("ownership test has no shared store");
    return std::make_unique<SharedRAM>(*sharedStore);
  });
  return true;
}();
}

class CollectionOwnershipTest : public LuxirTest {
protected:
  RAMDirFactory shared;
  std::unique_ptr<LuxirNode> a, b;
  void SetUp() override { LuxirTest::SetUp(); sharedStore = &shared; }
  void TearDown() override { b.reset(); a.reset(); sharedStore = nullptr; LuxirTest::TearDown(); }
  LuxirConfig config(std::string id) {
    LuxirConfig config;
    config.node.id = std::move(id);
    config.store.backend = "ownership_test";
    config.store.checked_dir.sync = "throw";
    config.server.http.port = 0;
    return config;
  }
  void startA() { a = std::make_unique<LuxirNode>(config("A")); }
  void startB() { b = std::make_unique<LuxirNode>(config("B")); }
  std::string catalogBytes() {
    return shared.directory(StorageRoot::AUTHORITATIVE, "t/t0")->readAll("CATALOG").value();
  }
  // Updates without a commit of their own (each acknowledged before any
  // commit) race `end`, which ends the writer of `c` on A. Returns the
  // documents acknowledged: each update is in the final commit or refused
  // whole, so they are exactly the documents that commit holds.
  template <class End> int64_t raceUpdates(CollectionHelper& c, End&& end, int iteration) {
    constexpr int threads = 4, batches = 40, batchDocs = 5;
    std::atomic<int64_t> acknowledged{0};
    std::vector<std::thread> writers;
    for (int t = 0; t < threads; t++) {
      writers.emplace_back([&, t] {
        for (int batch = 0; batch < batches; batch++) {
          std::vector<Doc> docs;
          for (int d = 0; d < batchDocs; d++) {
            docs.push_back(flatdoc("id", std::to_string(t) + "_" + std::to_string(batch) + "_" + std::to_string(d)));
          }
          if (c.indexAll(docs).success) acknowledged += batchDocs;
        }
      });
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100 * (iteration % 8)));
    end();
    for (auto& writer : writers) writer.join();
    return acknowledged.load();
  }
  template <class F> void servedBy(F&& operation, std::string_view node = "A") {
    try { operation(); ADD_FAILURE() << "operation succeeded"; }
    catch (const CollectionUnavailableError& e) {
      EXPECT_NE(std::string::npos, std::string(e.what()).find("served by " + std::string(node)));
    }
  }
};

TEST_F(CollectionOwnershipTest, otherNodeServesPlaceholdersWithoutChangingTheStore) {
  startA();
  CollectionHelper c(*a, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success);
  auto before = catalogBytes();
  startB();
  EXPECT_EQ("served by A", b->collections().get(CollectionId::of("c"))->getUnavailableReason());
  servedBy([&] { CollectionHelper update(*b, "c"); update.index(flatdoc("id", "blocked")); });
  servedBy([&] { b->getOrCreateCollection("c"); });
  EXPECT_EQ(before, catalogBytes());
  ASSERT_TRUE(c.index(flatdoc("id", "second"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(2, c.collection().getReaderManager().getReader()->liveDocs());
  a->createCollection("late");
  before = catalogBytes();
  servedBy([&] { b->getOrCreateCollection("late"); });
  EXPECT_EQ(before, catalogBytes());
}

TEST_F(CollectionOwnershipTest, detachCommitsBufferedDocumentsAndAttachOpensThem) {
  startA();
  CollectionHelper c(*a, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success);
  startB();
  ASSERT_TRUE(c.index(flatdoc("id", "buffered")).success);
  auto incarnation = *a->collections().catalog().current("c");
  a->detachCollection("c", "B");
  EXPECT_TRUE(c.getIndexWriter()->isClosed());
  servedBy([&] { a->getCollection("c"); }, "B");
  auto rejected = c.index(flatdoc("id", "late")); // A request retaining the old collection.
  EXPECT_FALSE(rejected.success);
  EXPECT_EQ(ErrorKind::UNAVAILABLE, rejected.error_kind);
  std::pmr::monotonic_buffer_resource arena;
  auto advertised = a->getReplication().catalog(arena);
  auto row = std::ranges::find_if(advertised.collections, [](const auto& row) { return row.collection == "c"; });
  ASSERT_NE(advertised.collections.end(), row); // Unavailable is not a deletion to followers.
  EXPECT_FALSE(row->available);
  EXPECT_EQ(2, b->attachCollection("c")->getReaderManager().getReader()->liveDocs());
  EXPECT_EQ(incarnation, b->collections().catalog().current("c"));
  CollectionHelper writing(*b, "c");
  ASSERT_TRUE(writing.index(flatdoc("id", "third"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(3, writing.collection().getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, forceAttachTakesOverTheLastCommitOfAStoppedNode) {
  startA();
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "durable"), UpdateMessage::COMMIT).success); }
  startB();
  auto before = catalogBytes();
  auto placeholder = b->collections().get(CollectionId::of("c"));
  servedBy([&] { b->attachCollection("c"); });
  EXPECT_EQ(before, catalogBytes());
  EXPECT_EQ(placeholder, b->collections().get(CollectionId::of("c")));
  a.reset();
  EXPECT_EQ(1, b->attachCollection("c", true)->getReaderManager().getReader()->liveDocs());
  EXPECT_EQ("B", b->collections().catalog().find("c")->node);
}

TEST_F(CollectionOwnershipTest, failedFinalCommitRefusesDetachAndCloseUnlessDiscarding) {
  startA();
  CollectionHelper c(*a, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "durable"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(c.index(flatdoc("id", "buffered")).success);
  startB();
  auto writer = c.getIndexWriter();
  Signal::listen("commitDataSync", [&](void* source, void*, void*) -> void* {
    if (source == writer.get()) throw std::runtime_error("injected final commit failure");
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("commitDataSync"); });
  EXPECT_THROW(a->detachCollection("c", "B"), std::runtime_error);
  EXPECT_THROW(a->closeCollection("c"), std::runtime_error);
  // Refused whole: still loaded, still owned here, still taking updates.
  EXPECT_FALSE(writer->isClosed());
  EXPECT_EQ("A", b->collections().catalog().find("c")->node);
  ASSERT_TRUE(c.index(flatdoc("id", "after")).success);
  EXPECT_NO_THROW(a->detachCollection("c", "B", true));
  EXPECT_TRUE(writer->isClosed());
  EXPECT_EQ("B", b->collections().catalog().find("c")->node);
  servedBy([&] { a->getCollection("c"); }, "B");
  EXPECT_EQ(1, b->attachCollection("c")->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, detachAfterARefusedOneCommitsTheKeptUpdates) {
  startA();
  CollectionHelper c(*a, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "buffered")).success);
  startB();
  auto writer = c.getIndexWriter();
  {
    Signal::listen("commitDataSync", [&](void* source, void*, void*) -> void* {
      if (source == writer.get()) throw std::runtime_error("injected final commit failure");
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("commitDataSync"); });
    EXPECT_THROW(a->detachCollection("c", "B"), std::runtime_error);
  }
  a->detachCollection("c", "B");
  EXPECT_EQ(1, b->attachCollection("c")->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, detachOfAFailedWriterDropsItsUpdatesAndSucceeds) {
  startA();
  CollectionHelper c(*a, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "durable"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(c.index(flatdoc("id", "buffered")).success);
  startB();
  auto writer = c.getIndexWriter();
  writer->fail("injected publication failure");
  int closes = 0;
  Signal::listen("writerCloseDrain", [&](void* source, void*, void*) -> void* {
    if (source == writer.get()) ++closes;
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("writerCloseDrain"); });
  EXPECT_NO_THROW(a->detachCollection("c", "B"));
  EXPECT_EQ(1, closes);
  servedBy([&] { a->getCollection("c"); }, "B");
  EXPECT_EQ(1, b->attachCollection("c")->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, attachAndDetachValidateTheirTargetsAndLoadedState) {
  startA(); a->createCollection("c"); startB();
  EXPECT_THROW(a->attachCollection("missing"), CollectionNotFoundError);
  EXPECT_THROW(a->attachCollection("missing", true), CollectionNotFoundError);
  EXPECT_THROW(a->attachCollection("c"), CollectionExistsError);
  EXPECT_THROW(a->attachCollection("c", true), CollectionExistsError);
  EXPECT_THROW(a->detachCollection("missing", "B"), CollectionNotFoundError);
  servedBy([&] { b->detachCollection("c", "A"); });
  auto before = catalogBytes();
  for (auto target : {"A", "", ".", "../B", "B\\C"}) EXPECT_THROW(a->detachCollection("c", target), std::invalid_argument);
  EXPECT_EQ(before, catalogBytes());
}

TEST_F(CollectionOwnershipTest, detachRefusesAStagedReplacement) {
  startA(); auto collection = a->createCollection("c");
  auto candidate = a->collections().stage(CollectionId::of("c"), "00000000001");
  auto before = catalogBytes();
  EXPECT_THROW(a->detachCollection("c", "B"), CollectionUnavailableError);
  EXPECT_FALSE(collection->getShard()->getIndexWriter()->isClosed());
  EXPECT_EQ(before, catalogBytes());
  a->collections().discard(candidate);
}

TEST_F(CollectionOwnershipTest, failedAssignmentUnloadsToTheCurrentOwner) {
  startA(); auto collection = a->createCollection("c");
  auto& catalog = a->collections().catalog();
  auto incarnation = *catalog.current("c");
  Signal::listen("catalogRead", [&](void* source, void*, void*) -> void* {
    if (source == &catalog) {
      EXPECT_TRUE(collection->getShard()->getIndexWriter()->isClosed());
      TenantCatalog other(shared, "t0", "A", a->nodeLifetime());
      EXPECT_TRUE(other.assign(incarnation, "A", "C"));
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("catalogRead"); });
  EXPECT_THROW(a->detachCollection("c", "B"), CollectionUnavailableError);
  servedBy([&] { a->getCollection("c"); }, "C");
  EXPECT_EQ("C", catalog.find("c")->node);
}

TEST_F(CollectionOwnershipTest, assignmentIoFailureStillUnloadsTheClosedWriter) {
  startA(); auto collection = a->createCollection("c");
  auto& catalog = a->collections().catalog();
  Signal::listen("catalogRead", [&](void* source, void*, void*) -> void* {
    if (source == &catalog) throw FileIOException("injected assignment failure");
    return nullptr;
  });
  EXPECT_THROW(a->detachCollection("c", "B"), FileIOException);
  Signal::unlisten("catalogRead");
  EXPECT_TRUE(collection->getShard()->getIndexWriter()->isClosed());
  servedBy([&] { a->getCollection("c"); });
  EXPECT_NE(collection, a->attachCollection("c"));
}

TEST_F(CollectionOwnershipTest, deletionAfterForceAssignmentCannotBecomeAnAutoCreate) {
  startA(); a->createCollection("c"); startB(); a.reset();
  auto& catalog = b->collections().catalog();
  auto placeholder = b->collections().get(CollectionId::of("c"));
  Signal::listen("catalogPublished", [&](void* source, void*, void*) -> void* {
    if (source == &catalog) {
      TenantCatalog owner(shared, "t0", "B", b->nodeLifetime());
      owner.remove("c");
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("catalogPublished"); });
  EXPECT_THROW(b->attachCollection("c", true), CollectionUnavailableError);
  EXPECT_FALSE(catalog.find("c"));
  EXPECT_EQ(placeholder, b->collections().get(CollectionId::of("c")));
}

TEST_F(CollectionOwnershipTest, failedAttachKeepsThePlaceholderAndUpdatesItsReason) {
  startA(); a->createCollection("c"); startB();
  a->detachCollection("c", "B");
  auto placeholder = b->collections().get(CollectionId::of("c"));
  Signal::listen("collectionInitialized", [](void*, void*, void*) -> void* { throw std::runtime_error("injected open failure"); });
  EXPECT_THROW(b->attachCollection("c"), std::runtime_error);
  Signal::unlisten("collectionInitialized");
  EXPECT_EQ(placeholder, b->collections().get(CollectionId::of("c")));
  // The reason is client-visible: it names the failure, the detail goes to the log.
  EXPECT_EQ("failed to load (see server log)", placeholder->getUnavailableReason());
  EXPECT_NE(placeholder, b->attachCollection("c"));
}

TEST_F(CollectionOwnershipTest, detachAndReattachPreserveTheCachePolicy) {
  startA(); a->createCollection("c");
  a->collections().setCacheBytes("", "c", 4096);
  auto incarnation = *a->collections().catalog().current("c");
  a->detachCollection("c", "B");
  auto collection = a->attachCollection("c", true);
  EXPECT_EQ(4096u, collection->getReaderManager().filterCache->configuration().maxBytes);
  EXPECT_EQ(incarnation, a->collections().catalog().current("c"));
}

TEST_F(CollectionOwnershipTest, detachKeepsTheFilesystemCollectionForTheTarget) {
  auto cfg = config("A");
  cfg.store.backend = "fs";
  auto path = std::filesystem::temp_directory_path() / ("luxir-detach-" + newUuid());
  auto cleanup = scope_guard([&] { b.reset(); a.reset(); std::filesystem::remove_all(path); });
  cfg.store.data_dir = path.string();
  a = std::make_unique<LuxirNode>(cfg);
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "durable"), UpdateMessage::COMMIT).success); }
  {
    auto readOnly = cfg; readOnly.read_only = true;
    LuxirNode reader(readOnly);
    EXPECT_THROW(reader.detachCollection("c", "B"), ReadOnlyError);
    EXPECT_THROW(reader.attachCollection("c", true), ReadOnlyError);
  }
  auto incarnation = *a->collections().catalog().current("c");
  a->detachCollection("c", "B"); a.reset();
  cfg.node.id = "B";
  b = std::make_unique<LuxirNode>(cfg);
  EXPECT_EQ(incarnation, b->collections().catalog().current("c"));
  EXPECT_EQ(1, b->getCollection("c")->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, followerRefusesWriterHandoffHooks) {
  LuxirConfig cfg;
  cfg.node.id = "follower";
  cfg.replication.source = "http://127.0.0.1:1";
  LuxirNode follower(cfg, LuxirNode::Mode::PULL);
  EXPECT_THROW(follower.detachCollection("main", "B"), ReadOnlyError);
  EXPECT_THROW(follower.attachCollection("main", true), ReadOnlyError);
}

TEST_F(CollectionOwnershipTest, startupLeavesAnotherNodesReservation) {
  startA();
  auto& catalog = a->collections().catalog();
  bool visited = false;
  Signal::listen("catalogPublished", [&](void* source, void*, void*) -> void* {
    if (source != &catalog || visited || !catalog.find("d")) return nullptr;
    visited = true;
    auto before = catalogBytes();
    startB();
    EXPECT_EQ(before, catalogBytes());
    EXPECT_EQ("reserved", catalog.find("d")->state);
    return nullptr;
  });
  a->createCollection("d");
  ASSERT_TRUE(visited);
  EXPECT_EQ("active", catalog.find("d")->state);
  servedBy([&] { b->getCollection("d"); });
}

TEST_F(CollectionOwnershipTest, anotherNodeWinsTheDefaultReservation) {
  TenantCatalog::initialize(shared, true);
  bool raced = false;
  Signal::listen("catalogRead", [&](void*, void*, void*) -> void* {
    if (!raced) { raced = true; startA(); }
    return nullptr;
  });
  startB();
  ASSERT_TRUE(raced);
  EXPECT_EQ("served by A", b->collections().get(CollectionId::of("main"))->getUnavailableReason());
  EXPECT_EQ("A", a->collections().catalog().find("main")->node);
}

TEST_F(CollectionOwnershipTest, conditionalClaimCannotFenceTheNewlyAssignedWriter) {
  startA();
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success); }
  auto id = *a->collections().catalog().current("c");
  auto lifetime = a->nodeLifetime();
  a.reset();
  TenantCatalog catalog(shared, "t0", "A", lifetime);
  ASSERT_TRUE(catalog.assign(id, "A", "B"));
  auto epoch = IncarnationState::read(*catalog.directory(id))->value.epoch;
  bool raced = false;
  Signal::listen("collectionClaimChecked", [&](void*, void* value, void*) -> void* {
    const auto& entry = *(TenantCatalog::Entry*)value;
    if (entry.id != id || entry.node != "B" || raced) return nullptr;
    raced = true;
    EXPECT_TRUE(catalog.assign(id, "B", "A"));
    startA();
    CollectionHelper c(*a, "c");
    EXPECT_TRUE(c.index(flatdoc("id", "second"), UpdateMessage::COMMIT).success);
    return nullptr;
  });
  startB();
  ASSERT_TRUE(raced);
  servedBy([&] { b->getCollection("c"); });
  EXPECT_EQ(epoch + 1, IncarnationState::read(*catalog.directory(id))->value.epoch);
  EXPECT_EQ(2, a->getCollection("c")->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, lifecycleRequiresTheOwnerInsideTheCatalogMutation) {
  startA(); a->createCollection("c");
  auto replacement = a->collections().catalog().reserve("c");
  startB(); b->createCollection("b");
  auto before = catalogBytes();
  auto placeholder = b->collections().get(CollectionId::of("c"));
  servedBy([&] { b->deleteCollection("c"); });
  EXPECT_EQ(placeholder, b->collections().get(CollectionId::of("c")));
  servedBy([&] { b->renameCollection(CollectionId::of("c"), CollectionId::of("renamed")); });
  servedBy([&] { b->swapCollections(CollectionId::of("c"), CollectionId::of("b")); });
  auto& catalog = b->collections().catalog();
  servedBy([&] { catalog.remove("c"); });
  servedBy([&] { catalog.rename("c", "renamed"); });
  servedBy([&] { catalog.swap("c", "b"); });
  servedBy([&] { catalog.activate("c", replacement); });
  servedBy([&] { catalog.removeIncarnation(replacement); });
  EXPECT_FALSE(catalog.assign(replacement, "B", "B"));
  EXPECT_THROW(b->createCollection("c"), CollectionExistsError);
  EXPECT_EQ(before, catalogBytes());
}

TEST_F(CollectionOwnershipTest, sharedCleanupKeepsOtherNodesEntriesAndOrphanTrees) {
  startA();
  auto& catalog = a->collections().catalog();
  auto pending = catalog.reserve("pending_a");
  auto retiring = catalog.reserve("retiring_a");
  catalog.retire("retiring_a");
  TenantCatalog other(a->collections().storage(), "t0", "B", newUuid());
  auto removed = other.reserve("pending_b");
  auto orphan = shared.directory(StorageRoot::AUTHORITATIVE, "t/t0/i/ffffffffffe");
  orphan->publishFile("data", {}, Directory::PublishMode::CREATE_ONLY);
  startB();
  EXPECT_EQ("reserved", catalog.owned(pending).state);
  EXPECT_EQ("retiring", catalog.owned(retiring).state);
  EXPECT_FALSE(other.find("pending_b"));
  EXPECT_FALSE(other.directory(removed)->readPublished("STATE"));
  EXPECT_TRUE(orphan->openFile("data"));
  a.reset(); startA();
  EXPECT_FALSE(a->collections().catalog().find("pending_a"));
  EXPECT_FALSE(a->collections().catalog().directory(retiring)->readPublished("STATE"));
  EXPECT_TRUE(orphan->openFile("data"));
}

TEST_F(CollectionOwnershipTest, failedCreateRollsBackOnlyItsOwnIncarnation) {
  startA(); startB();
  bool raced = false;
  Signal::listen("collectionInitialized", [&](void* value, void*, void*) -> void* {
    auto& collection = *(Collection*)value;
    if (collection.getId().name != "d" || raced) return nullptr;
    raced = true;
    auto& catalog = a->collections().catalog();
    catalog.retire("d", *catalog.current("d"));
    CollectionHelper replacement(*b, "d");
    EXPECT_TRUE(replacement.index(flatdoc("id", "winner"), UpdateMessage::COMMIT).success);
    throw std::runtime_error("first create failed");
  });
  EXPECT_THROW(a->createCollection("d"), std::runtime_error);
  ASSERT_TRUE(raced);
  auto entry = b->collections().catalog().find("d");
  ASSERT_TRUE(entry);
  EXPECT_EQ("B", entry->node);
  EXPECT_EQ("active", entry->state);
  EXPECT_EQ(2u, b->collections().catalog().incarnations("d").size()); // The retired first create keeps its reader window.
  EXPECT_EQ(1, b->getCollection("d")->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, createReconcilesTheInitialStateDirectorySyncFailure) {
  auto path = std::filesystem::weakly_canonical(std::filesystem::temp_directory_path()) / ("luxir-create-" + newUuid());
  auto cleanup = scope_guard([&] { a.reset(); std::filesystem::remove_all(path); });
  auto cfg = config("A");
  cfg.store.backend = "fs";
  cfg.store.data_dir = path;
  a = std::make_unique<LuxirNode>(cfg);
  auto& catalog = a->collections().catalog();
  auto caller = std::this_thread::get_id();
  std::filesystem::path initialDirectory;
  int syncs = 0, syncsAtClaim = 0;
  Signal::listen("catalogPublished", [&, caller](void* source, void*, void*) -> void* {
    if (std::this_thread::get_id() != caller) return nullptr;
    if (source == &catalog && initialDirectory.empty()) {
      if (auto entry = catalog.find("c")) initialDirectory = path / "t/t0/i" / entry->id;
    }
    return nullptr;
  });
  Signal::listen("fsDirectorySyncOpened", [&, caller](void* directory, void*, void*) -> void* {
    if (std::this_thread::get_id() != caller) return nullptr;
    if (*(const std::filesystem::path*)directory == initialDirectory && ++syncs == 1) {
      throw FileIOException("initial STATE directory sync failed");
    }
    return nullptr;
  });
  Signal::listen("publishOpened", [&, caller](void*, void* name, void*) -> void* {
    if (std::this_thread::get_id() != caller) return nullptr;
    if (syncs && !syncsAtClaim && *(std::string_view*)name == "STATE") syncsAtClaim = syncs;
    return nullptr;
  });
  auto unlisten = scope_guard([] {
    Signal::unlisten("catalogPublished");
    Signal::unlisten("fsDirectorySyncOpened");
    Signal::unlisten("publishOpened");
  });
  EXPECT_TRUE(a->createCollection("c")->getShard());
  EXPECT_EQ(2, syncsAtClaim);
  EXPECT_THROW(a->createCollection("c"), CollectionExistsError);
}

TEST_F(CollectionOwnershipTest, mutationRechecksAssignmentAfterAConflict) {
  startA(); startB(); b->createCollection("b");
  auto& catalog = b->collections().catalog();
  auto id = *catalog.current("b");
  std::string assigned;
  Signal::listen("catalogRead", [&](void* source, void*, void*) -> void* {
    if (source == &catalog) {
      EXPECT_TRUE(a->collections().catalog().assign(id, "B", "A"));
      assigned = catalogBytes();
    }
    return nullptr;
  });
  servedBy([&] { catalog.rename("b", "renamed"); });
  EXPECT_EQ(assigned, catalogBytes());
  EXPECT_EQ(id, catalog.current("b"));
}

TEST_F(CollectionOwnershipTest, sameIdRestartReopensItsCollections) {
  startA();
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success); }
  a->createCollection(CollectionId{"other", "c"});
  auto& empty = a->collections().catalog("empty");
  empty.reserve("unused"); empty.remove("unused");
  ASSERT_TRUE(empty.read().entries.empty());
  auto previous = a->nodeLifetime();
  auto id = *a->collections().catalog().current("c");
  a.reset(); startA();
  EXPECT_NE(previous, a->nodeLifetime());
  for (auto tenant : {"t0", "other", "empty"}) EXPECT_EQ(a->nodeLifetime(), a->collections().catalog(tenant).read().nodes.at("A"));
  EXPECT_TRUE(a->collections().catalog("empty").read().entries.empty());
  a->createCollection(CollectionId{"empty", "new"});
  EXPECT_EQ(id, a->collections().catalog().current("c"));
  EXPECT_EQ(1, a->getCollection("c")->getReaderManager().getReader()->liveDocs());
  for (const auto& name : {CollectionId::of("c"), CollectionId{"other", "c"}, CollectionId{"empty", "new"}}) {
    CollectionHelper c(*a, name);
    EXPECT_TRUE(c.index(flatdoc("id", "after"), UpdateMessage::COMMIT).success);
  }
}

TEST_F(CollectionOwnershipTest, newOwnerRetainsThePreviousOwnersSnapshots) {
  startA();
  std::shared_ptr<const CommitSnapshot> old;
  std::shared_ptr<Directory> dir;
  std::string incarnation;
  {
    CollectionHelper c(*a, "c");
    ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success);
    old = c.collection().getShard()->getSnapshots().snapshot();
    dir = c.collection().getShard()->getDirectory();
    ASSERT_TRUE(c.index(flatdoc("id", "second"), UpdateMessage::COMMIT, 1).success);
    incarnation = *a->collections().catalog().current("c");
  }
  ASSERT_TRUE(a->collections().catalog().assign(incarnation, "A", "B"));
  a.reset(); startB();
  ASSERT_TRUE(dir->openFile(old->manifestName()));
  CollectionHelper c(*b, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "third"), UpdateMessage::COMMIT, 1).success);
  EXPECT_TRUE(dir->openFile(old->manifestName()));
  for (const auto& file : old->files) EXPECT_TRUE(dir->openFile(file.name));
  EXPECT_EQ(1, IndexReader(*dir, *old).liveDocs());
  EXPECT_EQ(3, c.collection().getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, sharedFilesystemReopensOnlyTheAssignedCollections) {
  auto cfg = config("A");
  cfg.store.backend = "shared_fs";
  auto path = std::filesystem::temp_directory_path() / ("luxir-shared-fs-" + newUuid());
  auto cleanup = scope_guard([&] { b.reset(); a.reset(); std::filesystem::remove_all(path); });
  cfg.store.data_dir = path.string();
  a = std::make_unique<LuxirNode>(cfg);
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success); }
  cfg.node.id = "B";
  b = std::make_unique<LuxirNode>(cfg);
  EXPECT_FALSE(b->collections().storage().exclusive());
  servedBy([&] { b->getCollection("c"); });
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "second"), UpdateMessage::COMMIT).success); }
  auto incarnation = *a->collections().catalog().current("c");
  ASSERT_TRUE(a->collections().catalog().assign(incarnation, "A", "B"));
  a.reset(); b.reset();
  b = std::make_unique<LuxirNode>(cfg);
  EXPECT_EQ(incarnation, b->collections().catalog().current("c"));
  EXPECT_EQ(2, b->getCollection("c")->getReaderManager().getReader()->liveDocs());
  { CollectionHelper c(*b, "c"); ASSERT_TRUE(c.index(flatdoc("id", "third"), UpdateMessage::COMMIT).success); }
  cfg.node.id = "A";
  a = std::make_unique<LuxirNode>(cfg);
  servedBy([&] { a->getCollection("c"); }, "B");
}

TEST_F(CollectionOwnershipTest, sharedFilesystemRecoversFromMissingTipByListing) {
  auto cfg = config("A");
  cfg.store.backend = "shared_fs";
  auto path = std::filesystem::temp_directory_path() / ("luxir-shared-fs-" + newUuid());
  auto cleanup = scope_guard([&] { a.reset(); std::filesystem::remove_all(path); });
  cfg.store.data_dir = path;
  a = std::make_unique<LuxirNode>(cfg, LuxirNode::Mode::PULL);
  std::shared_ptr<Directory> dir;
  std::string incarnation, missing;
  {
    CollectionHelper collection(*a);
    ASSERT_TRUE(collection.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success);
    ASSERT_TRUE(collection.index(flatdoc("id", "second"), UpdateMessage::COMMIT).success);
    auto shard = collection.collection().getShard();
    auto latest = shard->getSnapshots().snapshot();
    incarnation = latest->id.incarnation;
    missing = latest->manifestName();
    dir = shard->getDirectory();
  }
  a.reset();
  ASSERT_TRUE(dir->deleteFile(missing));
  a = std::make_unique<LuxirNode>(cfg, LuxirNode::Mode::PULL);
  EXPECT_NE(incarnation, a->collections().catalog().current("main"));
  EXPECT_EQ(1, a->getCollection("main")->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, sharedFilesystemReassignmentFencesOldWriterOnRefresh) {
  auto cfg = config("A");
  cfg.store.backend = "shared_fs";
  cfg.store.data_dir = std::filesystem::temp_directory_path() / ("luxir-shared-fs-" + newUuid());
  auto cleanup = scope_guard([&] { b.reset(); a.reset(); std::filesystem::remove_all(cfg.store.data_dir); });
  a = std::make_unique<LuxirNode>(cfg, LuxirNode::Mode::PULL);
  CollectionHelper old(*a);
  ASSERT_TRUE(old.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success);
  cfg.node.id = "B";
  b = std::make_unique<LuxirNode>(cfg, LuxirNode::Mode::PULL);
  ASSERT_TRUE(b->attachCollection("main", true));
  ASSERT_FALSE(old.getIndexWriter()->isClosed());
  a->collections().refreshSharedStorage(a->getControlExecutor()).get();
  EXPECT_TRUE(old.getIndexWriter()->isClosed());
  EXPECT_FALSE(old.index(flatdoc("id", "refused")).success);
  EXPECT_EQ(1, b->getCollection("main")->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, sharedFilesystemRefusesToFollow) {
  auto cfg = config("A");
  cfg.store.backend = "shared_fs";
  cfg.replication.source = "http://127.0.0.1:1";
  EXPECT_THROW(LuxirNode node(cfg), std::invalid_argument);
}

TEST_F(CollectionOwnershipTest, exclusiveStartupAdoptsAllEntriesInOneMutation) {
  auto cfg = config("A");
  cfg.store.backend = "fs";
  auto path = std::filesystem::temp_directory_path() / ("luxir-ownership-" + newUuid());
  auto cleanup = scope_guard([&] { b.reset(); a.reset(); std::filesystem::remove_all(path); });
  cfg.store.data_dir = path.string();
  a = std::make_unique<LuxirNode>(cfg);
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success); }
  auto id = *a->collections().catalog().current("c");
  auto rev = a->collections().catalog().read().rev;
  a.reset(); cfg.node.id = "B";
  b = std::make_unique<LuxirNode>(cfg);
  EXPECT_TRUE(b->collections().storage().exclusive());
  EXPECT_EQ((std::map<std::string, std::string>{{"B", b->nodeLifetime()}}), b->collections().catalog().read().nodes);
  EXPECT_EQ(rev + 1, b->collections().catalog().read().rev);
  for (const auto& entry : b->collections().catalog().read().entries) EXPECT_EQ("B", entry.node);
  EXPECT_EQ(id, b->collections().catalog().current("c"));
  EXPECT_EQ(1, b->getCollection("c")->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, sharedStoreRefusesOnlyTheRandomFallback) {
  EXPECT_THROW(LuxirNode node(config("")), std::invalid_argument);
  EXPECT_TRUE(shared.children(StorageRoot::AUTHORITATIVE, "").empty());
  a = std::make_unique<LuxirNode>(config(newUuid()));
  EXPECT_FALSE(a->getConfig().node.random);
  EXPECT_FALSE(a->collections().storage().exclusive());
}

TEST_F(CollectionOwnershipTest, handoffMovesPendingRetirementsToTheTarget) {
  auto cfg = config("A"); cfg.store.retention_ms = 1000;
  a = std::make_unique<LuxirNode>(cfg);
  a->createCollection("c");
  auto& catalog = a->collections().catalog();
  auto old = *catalog.current("c");
  catalog.retire("c", old);
  a->deleteCollection("c");
  a->createCollection("c");
  auto time = TenantCatalog::Clock::time_point(std::chrono::milliseconds(*catalog.owned(old).retired_ms + 1000));
  cfg.node.id = "B"; b = std::make_unique<LuxirNode>(cfg);
  a->detachCollection("c", "B");
  TenantCatalog previous(a->collections().storage(), "t0", "A", a->nodeLifetime(), [&] { return time; });
  previous.expire();
  EXPECT_TRUE(catalog.directory(old)->readPublished("STATE"));
  b->attachCollection("c");
  EXPECT_TRUE(b->collections().catalog().hasPendingRetirements());
  TenantCatalog target(b->collections().storage(), "t0", "B", b->nodeLifetime(), [&] { return time; });
  target.expire();
  EXPECT_FALSE(target.directory(old)->readPublished("STATE"));
  EXPECT_TRUE(target.current("c"));
}

TEST_F(CollectionOwnershipTest, forceAttachMovesTheDeadOwnersPendingRetirements) {
  auto cfg = config("A"); cfg.store.retention_ms = 1000;
  a = std::make_unique<LuxirNode>(cfg);
  a->createCollection("c");
  auto& catalog = a->collections().catalog();
  auto old = *catalog.current("c");
  catalog.retire("c", old); a->deleteCollection("c"); a->createCollection("c");
  auto time = TenantCatalog::Clock::time_point(std::chrono::milliseconds(*catalog.owned(old).retired_ms + 1000));
  a.reset();
  cfg.node.id = "B"; b = std::make_unique<LuxirNode>(cfg);
  b->attachCollection("c", true);
  EXPECT_TRUE(b->collections().catalog().hasPendingRetirements());
  TenantCatalog target(b->collections().storage(), "t0", "B", b->nodeLifetime(), [&] { return time; });
  target.expire();
  EXPECT_FALSE(target.directory(old)->readPublished("STATE"));
  EXPECT_TRUE(target.current("c"));
}

TEST_F(CollectionOwnershipTest, startupCachesRetiredOnlyTenantsForExpiry) {
  startA();
  auto& retired = a->collections().catalog("old");
  auto id = retired.reserve("c"); retired.activate("c", id); retired.retire("c");
  a.reset(); startA(); startB();
  auto& recovered = a->collections().catalog("old");
  EXPECT_TRUE(recovered.hasPendingRetirements());
  EXPECT_FALSE(b->collections().catalog("old").hasPendingRetirements());
  auto& otherOperations = b->collections().storage().find<SharedRAM>()->operations;
  auto before = otherOperations.load();
  b->collections().expireRetirements();
  EXPECT_EQ(before, otherOperations.load());
  auto& operations = a->collections().storage().find<SharedRAM>()->operations;
  before = operations.load();
  a->collections().expireRetirements();
  EXPECT_GT(operations.load(), before);
  EXPECT_TRUE(recovered.hasPendingRetirements());
  EXPECT_TRUE(recovered.directory(id)->readPublished("STATE"));
}

TEST_F(CollectionOwnershipTest, expiryDoesNoStoreAccessWithoutPendingRetirements) {
  startA();
  auto& operations = a->collections().storage().find<SharedRAM>()->operations;
  auto before = operations.load();
  a->collections().expireRetirements();
  EXPECT_EQ(before, operations.load());
  auto& catalog = a->collections().catalog("old");
  auto id = catalog.reserve("abandoned"); catalog.retire("abandoned");
  EXPECT_TRUE(catalog.hasPendingRetirements());
  a->collections().expireRetirements();
  EXPECT_FALSE(catalog.hasPendingRetirements());
  EXPECT_FALSE(catalog.directory(id)->readPublished("STATE"));
  before = operations.load();
  a->collections().expireRetirements();
  EXPECT_EQ(before, operations.load());
}

TEST_F(CollectionOwnershipTest, sameIdReplacementFencesCatalogMutationsEvenAfterAConflict) {
  startA();
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success); }
  auto& catalog = a->collections().catalog();
  bool restarted = false;
  Signal::listen("catalogRead", [&](void* source, void*, void*) -> void* {
    if (source == &catalog && !restarted) { restarted = true; b = std::make_unique<LuxirNode>(config("A")); }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("catalogRead"); });
  EXPECT_THROW(a->createCollection("new"), NodeSupersededError);
  ASSERT_TRUE(restarted);
  Signal::unlisten("catalogRead");
  EXPECT_NE(a->nodeLifetime(), b->nodeLifetime());
  auto before = catalogBytes();
  EXPECT_THROW(a->renameCollection(CollectionId::of("c"), CollectionId::of("renamed")), NodeSupersededError);
  EXPECT_THROW(a->detachCollection("c", "B"), NodeSupersededError);
  EXPECT_THROW(a->deleteCollection("c"), NodeSupersededError);
  EXPECT_THROW(catalog.cleanup(false), NodeSupersededError);
  EXPECT_EQ(before, catalogBytes());
  CollectionHelper c(*b, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "second"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(2, c.collection().getReaderManager().getReader()->liveDocs());
  EXPECT_EQ(ErrorKind::UNAVAILABLE, classifyException(NodeSupersededError("A"), ErrorKind::INTERNAL).kind);
}

TEST_F(CollectionOwnershipTest, supersededAttachCannotClaimState) {
  startA(); a->createCollection("c");
  a->detachCollection("c", "B");
  b = std::make_unique<LuxirNode>(config("A"));
  auto collection = b->attachCollection("c", true);
  auto dir = collection->getShard()->getDirectory();
  auto before = IncarnationState::read(*dir);
  EXPECT_THROW(a->attachCollection("c", true), NodeSupersededError);
  EXPECT_EQ(before->version, IncarnationState::read(*dir)->version);
  CollectionHelper c(*b, "c");
  EXPECT_TRUE(c.index(flatdoc("id", "after"), UpdateMessage::COMMIT).success);
}

TEST_F(CollectionOwnershipTest, claimRetryChecksTheReplacementLifetime) {
  startA(); a->createCollection("c");
  auto id = *a->collections().catalog().current("c");
  bool restarted = false;
  Signal::listen("collectionClaimChecked", [&](void*, void* value, void*) -> void* {
    if (((TenantCatalog::Entry*)value)->id == id && !restarted) {
      restarted = true;
      b = std::make_unique<LuxirNode>(config("A"));
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("collectionClaimChecked"); });
  EXPECT_THROW(a->collections().catalog().claim("c", id, "active"), NodeSupersededError);
  ASSERT_TRUE(restarted);
  CollectionHelper c(*b, "c");
  EXPECT_TRUE(c.index(flatdoc("id", "after"), UpdateMessage::COMMIT).success);
}

TEST_F(CollectionOwnershipTest, untouchedTenantBelongsToItsFirstProcessUntilRestart) {
  startA(); b = std::make_unique<LuxirNode>(config("A"));
  a->createCollection(CollectionId{"late", "c"});
  EXPECT_THROW(b->createCollection((CollectionId{"late", "other"})), NodeSupersededError);
  b.reset(); b = std::make_unique<LuxirNode>(config("A"));
  CollectionHelper c(*b, CollectionId{"late", "c"});
  EXPECT_TRUE(c.index(flatdoc("id", "after"), UpdateMessage::COMMIT).success);
}

TEST_F(CollectionOwnershipTest, demotedWriterServesReadsAndRefusesUpdates) {
  startA();
  CollectionHelper c(*a, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(c.index(flatdoc("id", "buffered")).success);
  a->demoteCollection(CollectionId::of("c"));
  a->demoteCollection(CollectionId::of("c")); // idempotent
  EXPECT_TRUE(c.getIndexWriter()->isClosed());
  EXPECT_EQ(2, c.collection().getReaderManager().getReader()->liveDocs()); // demote committed the buffered doc
  EXPECT_THROW(c.collection().getShard()->requireIndexWriter(), ReadOnlyError);
  a->detachCollection("c", "B"); // a demoted writer is handed off without a second commit
  servedBy([&] { a->getCollection("c"); }, "B");
}

TEST_F(CollectionOwnershipTest, readOnlyAttachServesTheSelectedSnapshotWithoutTheAssignment) {
  startA();
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "durable"), UpdateMessage::COMMIT).success); }
  startB();
  auto collection = b->attachCollection(CollectionId::of("c"), Collections::Role::READ_ONLY);
  EXPECT_EQ(1, collection->getReaderManager().getReader()->liveDocs());
  EXPECT_TRUE(collection->getShard()->isReadOnly());
  EXPECT_EQ("A", b->collections().catalog().find("c")->node);
}

TEST_F(CollectionOwnershipTest, demotedShardRefusesSchemaUpdates) {
  startA();
  CollectionHelper c(*a, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success);
  a->demoteCollection(CollectionId::of("c"));
  EXPECT_THROW(c.collection().setSchema(std::make_shared<Schema>()), ReadOnlyError);
  api::SchemaDef def;
  EXPECT_THROW(c.collection().updateSchema(def, api::SchemaRequest_::Mode::SET), ReadOnlyError);
}

TEST_F(CollectionOwnershipTest, readOnlyAttachOnAWriterNodeRefusesUpdates) {
  startA();
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "durable"), UpdateMessage::COMMIT).success); }
  startB();
  auto attached = b->attachCollection(CollectionId::of("c"), Collections::Role::READ_ONLY);
  EXPECT_THROW(attached->getShard()->requireIndexWriter(), ReadOnlyError);
  auto& catalog = b->collections().catalog();
  EXPECT_EQ("A", catalog.find("c")->node);
}

TEST_F(CollectionOwnershipTest, closeOfAFailedWriterDropsItsUpdatesAndSucceeds) {
  startA();
  CollectionHelper c(*a, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "durable"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(c.index(flatdoc("id", "buffered")).success);
  auto writer = c.getIndexWriter();
  writer->fail("injected publication failure");
  EXPECT_NO_THROW(a->closeCollection(CollectionId::of("c")));
  EXPECT_TRUE(writer->isClosed());
  EXPECT_THROW(a->closeCollection(CollectionId::of("c")), CollectionNotFoundError); // nothing loaded to close
  auto reopened = a->attachCollection(CollectionId::of("c"));
  EXPECT_EQ(1, reopened->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, closeKeepsTheAssignmentAndForceAttachTakesIt) {
  startA();
  CollectionHelper c(*a, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "first"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(c.index(flatdoc("id", "buffered")).success);
  a->closeCollection(CollectionId::of("c"));
  EXPECT_TRUE(c.getIndexWriter()->isClosed());
  EXPECT_THROW(c.collection().getShard()->requireIndexWriter(), ReadOnlyError); // refused before the final commit
  EXPECT_EQ("A", a->collections().catalog().find("c")->node);
  startB();
  auto view = b->attachCollection(CollectionId::of("c"), Collections::Role::READ_ONLY);
  EXPECT_EQ(2, view->getReaderManager().getReader()->liveDocs()); // close committed the buffered doc
  b->closeCollection(CollectionId::of("c"));
  EXPECT_THROW(b->closeCollection(CollectionId::of("c")), CollectionNotFoundError);
  auto writer = b->attachCollection(CollectionId::of("c"), Collections::Role::WRITER, true);
  EXPECT_EQ("B", b->collections().catalog().find("c")->node);
  EXPECT_EQ(2, writer->getReaderManager().getReader()->liveDocs());
}

TEST_F(CollectionOwnershipTest, reopenHealsAPlaceholderLeftByAFailedStartupOpen) {
  startA();
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "durable"), UpdateMessage::COMMIT).success); }
  a.reset();
  Signal::listen("collectionInitialized", [](void*, void*, void*) -> void* { throw std::runtime_error("injected transient read failure"); });
  auto unlisten = scope_guard([] { Signal::unlisten("collectionInitialized"); });
  startA();
  Signal::unlisten("collectionInitialized");
  auto id = CollectionId::of("c");
  auto placeholder = a->collections().get(id);
  ASSERT_FALSE(placeholder->getShard());
  EXPECT_EQ("failed to load (see server log)", placeholder->getUnavailableReason());
  auto reopened = a->reopenCollection(id);
  EXPECT_NE(placeholder, reopened);
  EXPECT_EQ(1, reopened->getReaderManager().getReader()->liveDocs());
  CollectionHelper c(*a, "c");
  EXPECT_TRUE(c.index(flatdoc("id", "after"), UpdateMessage::COMMIT).success);
  EXPECT_THROW(a->reopenCollection(id), CollectionExistsError); // healthy now
  EXPECT_THROW(a->reopenCollection("missing"), CollectionNotFoundError);
}

TEST_F(CollectionOwnershipTest, reopenKeepsAFailedReadOnlyViewReadOnly) {
  startA();
  { CollectionHelper c(*a, "c"); ASSERT_TRUE(c.index(flatdoc("id", "durable"), UpdateMessage::COMMIT).success); }
  startB();
  auto id = CollectionId::of("c");
  auto view = b->attachCollection(id, Collections::Role::READ_ONLY);
  view->fail("injected failure");
  auto reopened = b->reopenCollection(id);
  EXPECT_NE(view, reopened);
  EXPECT_TRUE(reopened->getShard()->isReadOnly());
  EXPECT_EQ(1, reopened->getReaderManager().getReader()->liveDocs());
  EXPECT_EQ("A", b->collections().catalog().find("c")->node);
}

// Reopen owns the name: a detach or close that starts meanwhile fails fast. A
// controller move that lands while it opens wins: the reopened writer is
// closed again and the name answers "served by" the new owner.
TEST_F(CollectionOwnershipTest, reopenRacingDetachAndAMoveRefusesTheMovedAssignment) {
  startA();
  CollectionHelper c(*a, "c");
  ASSERT_TRUE(c.index(flatdoc("id", "durable"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(c.index(flatdoc("id", "buffered")).success);
  startB();
  auto id = CollectionId::of("c");
  a->collections().get(id)->fail("injected failure");
  std::shared_ptr<IndexWriter> reopenedWriter;
  bool raced = false;
  Signal::listen("collectionInitialized", [&](void* value, void*, void*) -> void* {
    auto& collection = *(Collection*)value;
    if (raced || collection.getId().name != "c") return nullptr;
    raced = true;
    reopenedWriter = collection.getShard()->getIndexWriter();
    EXPECT_THROW(a->detachCollection("c", "B"), CollectionUnavailableError);
    EXPECT_THROW(a->closeCollection(id), CollectionUnavailableError);
    EXPECT_THROW(a->reopenCollection(id), CollectionUnavailableError);
    b->attachCollection("c", true);
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("collectionInitialized"); });
  servedBy([&] { a->reopenCollection(id); }, "B");
  ASSERT_TRUE(raced);
  ASSERT_TRUE(reopenedWriter);
  EXPECT_TRUE(reopenedWriter->isClosed());
  servedBy([&] { a->getCollection("c"); }, "B");
  EXPECT_EQ("B", b->collections().catalog().find("c")->node);
  EXPECT_EQ(1, b->getCollection("c")->getReaderManager().getReader()->liveDocs()); // the buffered update was dropped
}

// Every path that ends a writer (demote, close, detach) leaves each update in
// its final commit or refused whole: none is acknowledged and then dropped.
TEST_F(CollectionOwnershipTest, updatesRacingDemoteAreInTheFinalCommitOrRefused) {
  startA();
  for (int iteration = 0; iteration < 15; iteration++) {
    std::string name = "demote_" + std::to_string(iteration);
    CollectionHelper c(*a, name);
    auto acknowledged = raceUpdates(c, [&] { a->demoteCollection(CollectionId::of(name)); }, iteration);
    EXPECT_EQ(acknowledged, c.collection().getReaderManager().getReader()->liveDocs()) << name;
  }
}

TEST_F(CollectionOwnershipTest, updatesRacingCloseAreInTheFinalCommitOrRefused) {
  startA();
  for (int iteration = 0; iteration < 15; iteration++) {
    std::string name = "close_" + std::to_string(iteration);
    int64_t acknowledged = 0;
    {
      CollectionHelper c(*a, name);
      acknowledged = raceUpdates(c, [&] { a->closeCollection(CollectionId::of(name)); }, iteration);
    }
    auto reopened = a->attachCollection(CollectionId::of(name));
    EXPECT_EQ(acknowledged, reopened->getReaderManager().getReader()->liveDocs()) << name;
  }
}

TEST_F(CollectionOwnershipTest, updatesRacingDetachAreInTheFinalCommitOrRefused) {
  startA();
  startB();
  for (int iteration = 0; iteration < 15; iteration++) {
    std::string name = "detach_" + std::to_string(iteration);
    int64_t acknowledged = 0;
    {
      CollectionHelper c(*a, name);
      acknowledged = raceUpdates(c, [&] { a->detachCollection(name, "B"); }, iteration);
    }
    auto attached = b->attachCollection(CollectionId::of(name));
    EXPECT_EQ(acknowledged, attached->getReaderManager().getReader()->liveDocs()) << name;
  }
}

// An NDJSON stream holds its writer: a demote between its batches ends the
// stream at a batch boundary. Every batch it acknowledged is in the final
// commit, and only whole batches are (a batch admitted before the demote but
// not yet reported when the stream ended is in it too).
TEST_F(CollectionOwnershipTest, streamRacingDemoteKeepsWhatItAcknowledged) {
  auto settings = config("A");
  settings.ingest.stream_batch_docs = 3;
  a = std::make_unique<LuxirNode>(settings);
  HttpServer server(*a, 2, 0);
  server.start();
  constexpr int docs = 600;
  std::string body;
  for (int d = 0; d < docs; d++) body += "{\"id\":\"" + std::to_string(d) + "\"}\n";
  for (int iteration = 0; iteration < 10; iteration++) {
    std::string name = "stream_" + std::to_string(iteration);
    a->createCollection(name);
    std::string response;
    std::thread stream([&] {
      response = httpRequest(server.getPort(), http::verb::post, "/collections/" + name + "/_update", body,
                             "application/x-ndjson").body();
    });
    std::this_thread::sleep_for(std::chrono::microseconds(300 * (iteration % 6)));
    a->demoteCollection(CollectionId::of(name));
    stream.join();
    int64_t acknowledged = docs;
    if (auto at = response.find("docs_indexed_so_far="); at != std::string::npos) {
      acknowledged = std::stoll(response.substr(at + std::string_view("docs_indexed_so_far=").size()));
    } else {
      EXPECT_EQ(std::string::npos, response.find("\"status\":\"error\"")) << response;
    }
    auto collection = a->getCollection(name);
    int64_t live = collection->getReaderManager().getReader()->liveDocs();
    EXPECT_LE(acknowledged, live) << name << ": " << response;
    EXPECT_EQ(0, live % 3) << name << ": " << response;
  }
  server.shutdown();
}

TEST_F(CollectionOwnershipTest, stoppedAdmissionRefusesUpdatesAndSchemaChanges) {
  startA();
  CollectionHelper c(*a, "c");
  auto writer = c.getIndexWriter();
  writer->stopAdmission();
  EXPECT_TRUE(writer->admissionStopped());
  api::SchemaDef def;
  EXPECT_THROW(c.collection().updateSchema(def, api::SchemaRequest_::Mode::SET), ReadOnlyError);
  EXPECT_FALSE(c.index(flatdoc("id", "refused"), UpdateMessage::COMMIT).success);
  writer->resumeAdmission();
  EXPECT_TRUE(c.index(flatdoc("id", "admitted"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(1, c.collection().getReaderManager().getReader()->liveDocs());
}
