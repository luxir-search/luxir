// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/CollectionHelper.h"
#include "test/ObjectQuery.h"
#include "test/RamObjectStore.h"
#include "test/SchemaBuilder.h"
#include "luxir/reader/SourceReader.h"
#include "luxir/server/CommitWaits.h"
#include "luxir/server/Scrubber.h"
#include "luxir/store/SourceFiles.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/util/Signal.h"

using namespace luxir;
using namespace luxir::test;

namespace {
using Op = RamObjectStore::Operation;
using Request = RamObjectStore::Request;
using Counts = std::array<size_t, Op::NUM_OPERATIONS>;

constexpr auto root = StorageRoot::AUTHORITATIVE;
std::weak_ptr<RamObjectStore> testStore;

const bool registered = [] {
  StorageRegistry::global().addBackend("ram_object", [](const StorageContext&) {
    return std::make_unique<ObjectDirFactory>(testStore.lock(), "ram_object", newUuid(), "export");
  });
  return true;
}();

LuxirConfig objectConfig(const std::shared_ptr<RamObjectStore>& store) {
  testStore = store;
  LuxirConfig config;
  config.read_only = true;
  config.store.backend = "ram_object";
  config.store.layers = {"cache"};
  config.store.options["cache"]["bytes"] = "32MiB";
  return config;
}

Counts counts(std::span<const Request> requests) {
  Counts result = {};
  for (const auto& request : requests) ++result[request.operation];
  return result;
}

std::exception_ptr readOne(ReadSource& source, ReadOp op) {
  std::promise<std::exception_ptr> completion;
  auto result = completion.get_future();
  source.read(std::span(&op, 1), [&](size_t i, std::exception_ptr error) {
    EXPECT_EQ(0u, i);
    completion.set_value(std::move(error));
  });
  return result.get();
}

} // namespace

class ObjectStoreQueryTest : public ::testing::TestWithParam<int> {};

TEST_P(ObjectStoreQueryTest, ColdCountsQueryParityAndRefresh) {
  LuxirConfig config;
  config.index.merge_factor = 100;
  LuxirNode writer(config, LuxirNode::Mode::PULL);
  CollectionHelper collection(writer);
  for (int i = 0; i < GetParam(); ++i) {
    ASSERT_TRUE(collection.index(flatdoc("id", std::to_string(i), "text_w", "needle thread"),
                                 UpdateMessage::COMMIT).success);
  }
  ASSERT_EQ((size_t)GetParam(), collection.durableSegmentCount());

  auto store = std::make_shared<RamObjectStore>();
  store->import(writer.collections().storage(), "export");
  LuxirNode reader(objectConfig(store), LuxirNode::Mode::PULL);
  auto requests = store->takeRequests();
  // LAYOUT, CATALOG, STATE, manifest, a CATALOG probe and tenant discovery,
  // plus the schema and one cache chunk per segment in this fixture.
  EXPECT_EQ((Counts{4, 1, 1, 1 + (size_t)GetParam()}), counts(requests));

  auto hits = objectQueryIds(reader);
  EXPECT_EQ((Counts{0, 0, 0, 0}), counts(store->takeRequests()));
  EXPECT_EQ((size_t)GetParam(), hits.size());
  EXPECT_EQ(objectQueryIds(writer), hits);
  EXPECT_EQ(objectQueryIds(writer, true), objectQueryIds(reader, true));

  ASSERT_TRUE(collection.index(flatdoc("id", "new", "text_w", "needle added"), UpdateMessage::COMMIT).success);
  store->import(writer.collections().storage(), "export");
  EXPECT_EQ(hits, objectQueryIds(reader));
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  auto refreshed = objectQueryIds(reader);
  EXPECT_EQ(hits.size() + 1, refreshed.size());
  EXPECT_EQ(objectQueryIds(writer), refreshed);
}

INSTANTIATE_TEST_SUITE_P(Segments, ObjectStoreQueryTest, ::testing::Values(1, 10));

TEST(ObjectStoreTest, ChangedCatalogAfterStateDoesNotRenewTheOldReader) {
  LuxirNode writer(LuxirConfig(), LuxirNode::Mode::PULL);
  CollectionHelper old(writer);
  ASSERT_TRUE(old.index(flatdoc("id", "old", "text_w", "needle"), UpdateMessage::COMMIT).success);
  auto store = std::make_shared<RamObjectStore>();
  store->import(writer.collections().storage(), "export");
  LuxirNode reader(objectConfig(store), LuxirNode::Mode::PULL);
  auto previous = reader.getCollection("main");
  auto& registry = previous->getShard()->getSnapshots();
  auto before = registry.readers.freshnessStats().observations;
  {
    Signal::listen("sharedSnapshotConfirming", [&](void* source, void*, void*) -> void* {
      if (source == &registry) {
        writer.deleteCollection("main");
        CollectionHelper replacement(writer);
        EXPECT_TRUE(replacement.index(flatdoc("id", "new", "text_w", "needle"), UpdateMessage::COMMIT).success);
        store->import(writer.collections().storage(), "export");
      }
      return nullptr;
    });
    auto cleanup = scope_guard([] { Signal::unlisten("sharedSnapshotConfirming"); });
    reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  }
  EXPECT_EQ(before, registry.readers.freshnessStats().observations);
  EXPECT_NE(previous, reader.getCollection("main"));
  EXPECT_EQ((std::vector<std::string>{"new"}), objectQueryIds(reader));
}

TEST(ObjectStoreTest, StartupRetriesACatalogRemapAfterState) {
  LuxirNode writer(LuxirConfig(), LuxirNode::Mode::PULL);
  CollectionHelper old(writer);
  ASSERT_TRUE(old.index(flatdoc("id", "old", "text_w", "needle"), UpdateMessage::COMMIT).success);
  auto store = std::make_shared<RamObjectStore>();
  store->import(writer.collections().storage(), "export");
  bool moved = false;
  Signal::listen("sharedSnapshotConfirming", [&](void*, void*, void*) -> void* {
    if (!std::exchange(moved, true)) {
      writer.deleteCollection("main");
      CollectionHelper replacement(writer);
      EXPECT_TRUE(replacement.index(flatdoc("id", "new", "text_w", "needle"), UpdateMessage::COMMIT).success);
      store->import(writer.collections().storage(), "export");
    }
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("sharedSnapshotConfirming"); });
  LuxirNode reader(objectConfig(store), LuxirNode::Mode::PULL);
  EXPECT_EQ((std::vector<std::string>{"new"}), objectQueryIds(reader));
}

TEST(ObjectStoreTest, TwoSwapsUseOnlyTheConfirmedBindings) {
  LuxirNode writer(LuxirConfig(), LuxirNode::Mode::PULL);
  for (auto name : {"a", "b", "c"}) {
    ASSERT_TRUE(CollectionHelper(writer, name).index(flatdoc("id", name), UpdateMessage::COMMIT).success);
  }
  auto store = std::make_shared<RamObjectStore>();
  store->import(writer.collections().storage(), "export");
  auto config = objectConfig(store);
  config.store.open_threads = 1;
  LuxirNode reader(config, LuxirNode::Mode::PULL);
  auto a = reader.getCollection("a"), b = reader.getCollection("b"), c = reader.getCollection("c");
  writer.swapCollections(CollectionId::of("a"), CollectionId::of("b"));
  store->import(writer.collections().storage(), "export");
  bool swapped = false;
  Signal::listen("sharedSnapshotConfirming", [&](void*, void*, void*) -> void* {
    if (!std::exchange(swapped, true)) {
      writer.swapCollections(CollectionId::of("b"), CollectionId::of("c"));
      store->import(writer.collections().storage(), "export");
    }
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("sharedSnapshotConfirming"); });
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  EXPECT_EQ(b, reader.getCollection("a"));
  EXPECT_EQ(c, reader.getCollection("b"));
  EXPECT_EQ(a, reader.getCollection("c"));
}

TEST(ObjectStoreTest, RenameDuringConfirmationReusesTheReader) {
  LuxirNode writer(LuxirConfig(), LuxirNode::Mode::PULL);
  ASSERT_TRUE(CollectionHelper(writer).index(flatdoc("id", "old"), UpdateMessage::COMMIT).success);
  auto store = std::make_shared<RamObjectStore>();
  store->import(writer.collections().storage(), "export");
  LuxirNode reader(objectConfig(store), LuxirNode::Mode::PULL);
  auto old = reader.getCollection("main");
  bool renamed = false;
  Signal::listen("sharedSnapshotConfirming", [&](void*, void*, void*) -> void* {
    if (!std::exchange(renamed, true)) {
      writer.renameCollection(CollectionId::of("main"), CollectionId::of("renamed"));
      store->import(writer.collections().storage(), "export");
      store->takeRequests();
    }
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("sharedSnapshotConfirming"); });
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  EXPECT_EQ(old, reader.getCollection("renamed"));
  EXPECT_THROW(reader.getCollection("main"), CollectionNotFoundError);
  EXPECT_EQ(0u, counts(store->takeRequests())[Op::RANGE]);
}

TEST(ObjectStoreTest, MovingReadersPublishCommitsUnderTheNewName) {
  LuxirNode writer(LuxirConfig(), LuxirNode::Mode::PULL);
  ASSERT_TRUE(CollectionHelper(writer).index(flatdoc("id", "old"), UpdateMessage::COMMIT).success);
  auto store = std::make_shared<RamObjectStore>();
  store->import(writer.collections().storage(), "export");
  std::optional<CommitWaits::CommitResult> onOldName;
  LuxirNode reader(objectConfig(store), LuxirNode::Mode::PULL);
  auto reused = reader.getCollection("main");
  auto floor = reused->getShard()->getSnapshots().snapshot()->id;
  ++floor.index_gen;
  auto& waits = reader.getCommitWaits();
  waits.awaitCommit(CollectionId::of("main"), floor, waits.deadlineAfter(30000), {},
                    [&](auto result) { onOldName = std::move(result); });
  writer.renameCollection(CollectionId::of("main"), CollectionId::of("renamed"));
  ASSERT_TRUE(CollectionHelper(writer, "renamed").index(flatdoc("id", "new"), UpdateMessage::COMMIT).success);
  store->import(writer.collections().storage(), "export");
  Signal::listen("collectionMappingPublished", [&](void* source, void*, void*) -> void* {
    if (source == &reader.collections()) {
      EXPECT_FALSE(onOldName);
      EXPECT_LT(reused->getShard()->getSnapshots().snapshot()->id.index_gen, floor.index_gen);
    }
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("collectionMappingPublished"); });
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  ASSERT_TRUE(onOldName);
  EXPECT_TRUE(onOldName->error);
  EXPECT_EQ(reused, reader.getCollection("renamed"));
  EXPECT_EQ(floor, reused->getShard()->getSnapshots().snapshot()->id);
}

TEST(ObjectStoreTest, UnseenConfirmedNamesHavePlaceholdersOnBothPasses) {
  LuxirNode writer(LuxirConfig(), LuxirNode::Mode::PULL);
  ASSERT_TRUE(CollectionHelper(writer).index(flatdoc("id", "first"), UpdateMessage::COMMIT).success);
  auto store = std::make_shared<RamObjectStore>();
  store->import(writer.collections().storage(), "export");
  auto config = objectConfig(store);
  config.store.open_threads = 1;
  LuxirNode reader(config, LuxirNode::Mode::PULL);
  int remaps = 0;
  Signal::listen("sharedSnapshotConfirming", [&](void*, void*, void*) -> void* {
    if (remaps == 0 || (remaps == 1 && reader.collections().get(CollectionId::of("first")))) {
      if (remaps == 1) {
        EXPECT_THROW(reader.getCollection("main"), CollectionUnavailableError);
      }
      ++remaps;
      writer.renameCollection(CollectionId::of("main"), CollectionId::of(remaps == 1 ? "first" : "second"));
      EXPECT_TRUE(CollectionHelper(writer).index(flatdoc("id", "replacement"), UpdateMessage::COMMIT).success);
      store->import(writer.collections().storage(), "export");
    }
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("sharedSnapshotConfirming"); });
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  EXPECT_EQ(2, remaps);
  EXPECT_THROW(reader.getCollection("main"), CollectionUnavailableError);
  EXPECT_TRUE(reader.getCollection("second")->getShard());
}

TEST(ObjectStoreTest, BoundSourceDataCanDisappearBeforeItIsRead) {
  LuxirNode writer(LuxirConfig(), LuxirNode::Mode::PULL);
  CollectionHelper collection(writer);
  SchemaBuilder schema;
  schema.storedResource(Postings::SOURCE_RESOURCE);
  schema.set(collection.collection());
  ASSERT_TRUE(collection.index(flatdoc("id", "one"), UpdateMessage::COMMIT).success);
  auto snapshot = collection.collection().getShard()->getSnapshots().snapshot();
  auto descriptor = std::ranges::find_if(snapshot->files, [](const auto& f) { return isSourceDataFile(f.name); });
  ASSERT_NE(snapshot->files.end(), descriptor);
  auto store = std::make_shared<RamObjectStore>();
  store->import(writer.collections().storage(), "export");
  LuxirNode reader(objectConfig(store), LuxirNode::Mode::PULL);
  store->takeRequests(); // Startup includes the CATALOG confirmation probe.
  auto shard = reader.getCollection("main")->getShard();
  ASSERT_NE(nullptr, shard);
  auto dir = shard->getDirectory();
  auto source = dir->openSource(descriptor->name, {.allowDeferredMissing = true, .size = descriptor->size});
  ASSERT_NE(nullptr, source);
  auto key = "export/t/" + CollectionId::of("main").tenant + "/i/" + snapshot->id.incarnation + '/' + descriptor->name;
  EXPECT_EQ(0u, counts(store->takeRequests())[Op::PROBE]);
  store->erase(key);

  char dest = '!';
  auto expired = readOne(*source, {0, 1, &dest});
  ASSERT_TRUE(expired);
  EXPECT_THROW(std::rethrow_exception(expired), ReadExpiredError);
  EXPECT_EQ('!', dest);
  EXPECT_EQ((std::vector<Request>{{Op::RANGE, key, 0, 1}}), store->takeRequests());
  EXPECT_FALSE(dir->openFile(descriptor->name, {.size = descriptor->size}));
  EXPECT_EQ((std::vector<Request>{{Op::PROBE, key}}), store->takeRequests());

  auto index = shard->getReaderManager().getReader();
  ASSERT_EQ(1u, index->segments().size());
  auto stored = index->segments()[0].source();
  ASSERT_NE(nullptr, stored);
  SourceReader::Cursor cursor;
  source::Record record;
  EXPECT_EQ(SourceReader::Status::UNREADABLE, stored->fetch(0, cursor, record));
  EXPECT_FALSE(stored->healthy());
}

TEST(ObjectStoreTest, BoundedWholeGetAndPagedListing) {
  RAMDirFactory writer;
  auto dir = writer.directory(root, "test");
  for (auto name : {"z", "a", "b"}) {
    dir->publishFile(name, std::as_bytes(std::span("data", 4)), Directory::PublishMode::CREATE_ONLY);
  }
  auto store = std::make_shared<RamObjectStore>(std::chrono::milliseconds(0), 2);
  store->import(writer);
  ObjectDirFactory factory(store, "ram_object", "test", "", 3);
  auto view = factory.directory(root, "test");
  std::vector<Directory::FileInfo> files;
  view->listFiles(files);
  ASSERT_EQ(3u, files.size());
  EXPECT_EQ("a", files[0].name);
  EXPECT_EQ("b", files[1].name);
  EXPECT_EQ("z", files[2].name);
  EXPECT_EQ((Counts{0, 0, 2, 0}), counts(store->takeRequests()));
  view->listPrefix("z", files);  // appends, and asks the store for no other name
  ASSERT_EQ(4u, files.size());
  EXPECT_EQ("z", files[3].name);
  EXPECT_EQ(4u, files[3].size);
  EXPECT_EQ((Counts{0, 0, 1, 0}), counts(store->takeRequests()));
  EXPECT_THROW(view->readPublished("a"), ObjectStoreError);
  auto object = store->getWhole("test/a", 4);
  ASSERT_TRUE(object);
  EXPECT_EQ("data", object->bytes);
  auto probed = store->probe("test/a");
  ASSERT_TRUE(probed);
  EXPECT_EQ(probed->version, object->version);
  EXPECT_EQ(probed->size, object->bytes.size());
  auto held = view->openSource("a");
  ASSERT_NE(nullptr, held);
  dir->publishFile("a", std::as_bytes(std::span("next", 4)), Directory::PublishMode::REPLACE);
  store->import(writer);
  char dest = '!';
  auto expired = readOne(*held, {0, 1, &dest});
  ASSERT_TRUE(expired);
  EXPECT_THROW(std::rethrow_exception(expired), ReadExpiredError);
  EXPECT_EQ('!', dest);
  EXPECT_THROW(view->deletePrefix("never"), ReadOnlyError);
  EXPECT_TRUE(factory.children(StorageRoot::NODE_PRIVATE, "").empty());
  EXPECT_TRUE(factory.diskPath().empty());
  EXPECT_FALSE(factory.exclusive());
  EXPECT_TRUE(factory.sharedReads());
}

TEST(ObjectStoreTest, SizeMismatchIsTerminalAndShutdownCompletesEachOp) {
  RAMDirFactory writer;
  writer.directory(root, "")->publishFile("a", std::as_bytes(std::span("abc", 3)), Directory::PublishMode::CREATE_ONLY);
  auto store = std::make_shared<RamObjectStore>(std::chrono::milliseconds(1));
  store->import(writer);
  ObjectDirFactory factory(store, "ram_object", "test");
  auto dir = factory.directory(root, "");
  auto mismatched = dir->openSource("a", {.allowDeferredMissing = true, .size = 2});
  char dest = '!';
  auto failure = readOne(*mismatched, {0, 1, &dest});
  ASSERT_TRUE(failure);
  try { std::rethrow_exception(failure); }
  catch (const ObjectStoreError& error) { EXPECT_EQ(ObjectStoreError::Kind::DAMAGED, error.kind()); }
  EXPECT_EQ('!', dest);
  EXPECT_EQ((std::vector<Request>{{Op::RANGE, "a", 0, 1}}), store->takeRequests());

  auto source = dir->openSource("a", {.allowDeferredMissing = true, .size = 3});
  std::array<char, 3> buffer = {};
  const ReadOp ops[] = {{0, 1, &buffer[0]}, {1, 1, &buffer[1]}, {2, 1, &buffer[2]}};
  std::array<std::promise<std::exception_ptr>, 3> completed;
  std::promise<std::exception_ptr> inFlight;
  ReadOp beforeShutdown = {0, 1, &dest};
  source->read(std::span(&beforeShutdown, 1), [&](size_t, std::exception_ptr error) {
    inFlight.set_value(std::move(error));
  });
  store->shutdown();
  if (auto error = inFlight.get_future().get()) {
    try { std::rethrow_exception(error); }
    catch (const ObjectStoreError& e) { EXPECT_EQ(ObjectStoreError::Kind::CANCELLED, e.kind()); }
  } else EXPECT_EQ('a', dest);
  source->read(ops, [&](size_t i, std::exception_ptr error) { completed.at(i).set_value(std::move(error)); });
  for (auto& completion : completed) {
    auto error = completion.get_future().get();
    ASSERT_TRUE(error);
    try { std::rethrow_exception(error); }
    catch (const ObjectStoreError& e) { EXPECT_EQ(ObjectStoreError::Kind::CANCELLED, e.kind()); }
  }
  EXPECT_EQ((std::array<char, 3>{}), buffer);
}

TEST(ObjectStoreTest, RequiresReadOnlyAndCacheAndRefusesVerification) {
  auto store = std::make_shared<RamObjectStore>();
  LuxirNode writer(LuxirConfig(), LuxirNode::Mode::PULL);
  store->import(writer.collections().storage(), "export");
  auto config = objectConfig(store);
  config.read_only = false;
  EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument);
  config.read_only = true;
  config.store.layers.clear();
  config.store.options.clear();
  EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument);
  config = objectConfig(store);
  config.store.verify_on_open = "full";
  EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument);
  config.store.verify_on_open = "none";
  config.store.scrub_interval_s = 1;
  EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument);
  config.store.scrub_interval_s = 0;
  LuxirNode reader(config, LuxirNode::Mode::PULL);
  EXPECT_THROW(reader.getScrubber().scrub(), ReadOnlyError);
}
