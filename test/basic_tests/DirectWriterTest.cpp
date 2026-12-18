// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/CheckedDirFactory.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/server/BucketSyncer.h"
#include "luxir/server/Stats.h"
#include "luxir/store/object/ObjectRetirement.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/util/Signal.h"
#include "test/BucketTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/RamObjectStore.h"
#include "test/S3FaultProxy.h"
#include "test/SchemaBuilder.h"
#include "test/SignalGate.h"
#include <future>

namespace luxir::test {
namespace {

using namespace bucket_test;
using Mode = LuxirNode::Mode;

std::shared_ptr<ObjectStore> fixtureReader;
const bool registered = [] {
  StorageRegistry::global().addBackend("direct_writer_ram", [](const StorageContext& ctx) {
    return std::make_unique<ObjectDirFactory>(fixtureReader, "direct_writer_ram", "fixture", "", 32 << 20,
        ObjectAccess::WRITE, std::stop_token(), ctx.config.store.data_dir);
  });
  return true;
}();

LuxirConfig ramWriterConfig(const std::filesystem::path& scratch) {
  LuxirConfig config;
  config.node.id = "direct-fixture";
  config.store.backend = "direct_writer_ram";
  config.store.data_dir = scratch;
  config.store.layers = {"cache"};
  config.store.options["cache"]["bytes"] = "32MiB";
  return config;
}

TEST(DirectWriterTest, FinishedFilesAndSizeLimit) {
  Temp scratch;
  auto store = std::make_shared<RamObjectStore>();
  ObjectDirFactory factory(store, "fixture", "writer", "direct", 32 << 20,
                           ObjectAccess::WRITE, std::stop_token(), scratch.path);
  auto dir = factory.directory(StorageRoot::AUTHORITATIVE, "");
  constexpr size_t limit = 8 << 20;
  auto file = dir->createFile("full");
  OutputStream out(file.get());
  std::string data(limit, 'x');
  RAMFile staged("tail");
  OutputStream tail(&staged);
  out.write(data.data(), limit / 2);
  tail.write(data.data(), limit / 2);
  tail.close();
  out.appendFile(staged);
  out.close();
  EXPECT_FALSE(store->probe("direct/full"));
  dir->finishFile(*file);
  auto object = store->getWhole("direct/full", limit);
  ASSERT_TRUE(object);
  EXPECT_EQ(data, object->bytes);
  EXPECT_EQ(limit, file->descriptor().size);
  EXPECT_EQ(XXH3_64bits(data.data(), data.size()), file->descriptor().xxh3);

  auto large = dir->createFile("large");
  OutputStream tooLarge(large.get());
  tooLarge.write(data.data(), data.size());
  EXPECT_THROW(tooLarge.write('x'), FileIOException);
  EXPECT_THROW(tooLarge.close(), FileIOException);
  EXPECT_FALSE(store->probe("direct/large"));

  auto conflicting = dir->createFile("full");
  OutputStream different(conflicting.get());
  different.write('y');
  different.close();
  EXPECT_THROW(dir->finishFile(*conflicting), FileIOException);
  EXPECT_EQ(data, store->getWhole("direct/full", limit)->bytes);
}

TEST(DirectWriterTest, RetirementWaitsForTheWindowAndAnOpenFile) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  CleanupTime time;
  auto config = ramWriterConfig(scratch.path);
  config.store.retention_ms = 100;
  LuxirNode writer(config, Mode::PULL, time.clock());
  ASSERT_TRUE(add(writer, "one"));
  auto shard = writer.getCollection("main")->getShard();
  auto& registry = shard->getSnapshots();
  auto old = registry.snapshot();
  ASSERT_EQ(2u, old->files.size()); // One physical segment file and the schema.
  auto file = shard->getDirectory()->openFile(old->files.front().name,
      OpenOptions{.allowDeferredMissing = true, .size = old->files.front().size});
  ASSERT_TRUE(file);
  auto prefix = "t/t0/i/" + old->id.incarnation + '/';
  auto dataKey = prefix + old->files.front().name;
  auto manifestKey = prefix + old->manifestName();

  ASSERT_TRUE(add(writer, "two"));
  ASSERT_TRUE(CollectionHelper(writer).indexAll({}, UpdateMessage::COMMIT, 1).success);
  ASSERT_EQ(2u, registry.snapshot()->files.size());
  ASSERT_NE(old->files.front().name, registry.snapshot()->files.front().name);
  time.advance(99);
  registry.expire();
  EXPECT_TRUE(store->probe(dataKey));
  EXPECT_TRUE(store->probe(manifestKey));

  time.advance(1);
  registry.expire();
  ASSERT_TRUE(poll([&] { return !store->probe(manifestKey); }));
  EXPECT_TRUE(store->probe(dataKey));
  file.reset();
  EXPECT_TRUE(poll([&] { return !store->probe(dataKey); }));
  writer.collections().refreshSharedStorage(writer.getControlExecutor()).get();
  EXPECT_EQ(2u, searchRows(writer).size());
}

TEST(DirectWriterTest, SharedReservationFencesBothBootstrapOrders) {
  for (bool directWaits : {false, true}) {
    SCOPED_TRACE(directWaits);
    auto store = std::make_shared<RamObjectStore>();
    auto directClient = store->client();
    auto syncClient = store->client();
    fixtureReader = directClient;
    auto clear = scope_guard([] { fixtureReader.reset(); });
    Temp directScratch, syncScratch;
    auto direct = ramWriterConfig(directScratch.path);
    auto sync = writerConfig(syncScratch.path, "", false);
    std::promise<void> atPut, released;
    auto waiting = atPut.get_future();
    auto release = released.get_future().share();
    auto* loser = directWaits ? directClient.get() : syncClient.get();
    Signal::listen("ramObjectBeforePut", [&](void* client, void* data, void*) -> void* {
      auto& put = *(RamObjectStore::PutAttempt*)data;
      if (client == loser && put.key == ObjectDirFactory::writerReservation) {
        atPut.set_value();
        release.wait();
      }
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("ramObjectBeforePut"); });
    std::unique_ptr<LuxirNode> syncing;
    std::future<std::unique_ptr<LuxirNode>> writing;
    auto unblock = scope_guard([&] { if (release.wait_for(0s) != std::future_status::ready) released.set_value(); });
    auto openDirect = [&] { return std::make_unique<LuxirNode>(direct, Mode::PULL); };
    if (directWaits) writing = std::async(std::launch::async, openDirect);
    else {
      syncing = std::make_unique<LuxirNode>(sync, Mode::PULL, LuxirNode::Clock::now, syncClient);
      ASSERT_TRUE(add(*syncing, "one"));
    }
    ASSERT_EQ(std::future_status::ready, waiting.wait_for(10s));
    EXPECT_FALSE(store->probe("LAYOUT"));
    if (directWaits) {
      syncing = std::make_unique<LuxirNode>(sync, Mode::PULL, LuxirNode::Clock::now, store->client());
      ASSERT_TRUE(add(*syncing, "one"));
      ASSERT_TRUE(inSync(*syncing));
      released.set_value();
      EXPECT_THROW(writing.get(), ObjectReservationConflict);
      syncing.reset();
      LuxirNode reopened(sync, Mode::PULL, LuxirNode::Clock::now, store->client());
      EXPECT_TRUE(inSync(reopened));
    } else {
      auto writer = openDirect();
      ASSERT_TRUE(add(*writer, "one"));
      released.set_value();
      ASSERT_TRUE(poll([&] { return syncing->getBucketSyncer()->status().state == "stopped"; }));
      writer.reset();
      auto reopened = openDirect();
      EXPECT_EQ(1u, searchRows(*reopened).size());
    }
    auto marker = store->getWhole(ObjectDirFactory::writerReservation, 128);
    ASSERT_TRUE(marker);
    EXPECT_TRUE(marker->bytes.starts_with(directWaits ? "sync:" : "direct:"));
  }
}

TEST(DirectWriterTest, MarkerWithoutLayoutCanReopen) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  auto config = ramWriterConfig(scratch.path);
  auto owner = "direct:" + config.node.id;
  ASSERT_EQ(ObjectStore::Outcome::APPLIED, store->put(ObjectDirFactory::writerReservation,
      std::as_bytes(std::span(owner)), ObjectStore::Condition::createOnly()).outcome);
  LuxirNode writer(config, Mode::PULL);
  EXPECT_TRUE(add(writer, "one"));
  api::StatsResponse stats;
  std::pmr::monotonic_buffer_resource memory;
  gatherStats(writer, {}, stats, memory);
  std::string json;
  ASSERT_TRUE(api::write_json(stats, json));
  EXPECT_EQ(0u, stats.object_retirement_dropped);
  EXPECT_TRUE(json.contains(R"("object_retirement_dropped":)"));
}

TEST(DirectWriterTest, SameIdTakeoverFencesOnRefreshWithUnchangedTip) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch, replacement;
  auto config = ramWriterConfig(scratch.path);
  LuxirNode writer(config, Mode::PULL);
  ASSERT_TRUE(add(writer, "one"));
  auto original = writer.getCollection("main")->getShard()->requireIndexWriter();
  config.store.data_dir = replacement.path;
  LuxirNode successor(config, Mode::PULL);
  EXPECT_EQ(original->snapshots.snapshot()->id,
            successor.getCollection("main")->getShard()->getSnapshots().snapshot()->id);
  writer.collections().refreshSharedStorage(writer.getControlExecutor()).get();
  EXPECT_TRUE(original->isClosed());
  EXPECT_THROW((void)CollectionHelper(writer), CollectionUnavailableError);
}

TEST(DirectWriterTest, TreeRetirementWaitsForColdRangeAndRetriesFailedDelete) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  auto config = ramWriterConfig(scratch.path);
  config.store.retention_ms = 100;
  LuxirNode writer(config, Mode::PULL);
  ASSERT_TRUE(add(writer, "one"));
  auto shard = writer.getCollection("main")->getShard();
  auto snapshot = shard->getSnapshots().snapshot();
  auto segment = snapshot->files.front();
  auto dir = shard->getDirectory();
  auto file = dir->openFile(segment.name); // Versioned source, separate from the writer's manifest-bound cache entry.
  ASSERT_TRUE(file);
  auto prefix = "t/t0/i/" + snapshot->id.incarnation + '/';
  auto key = prefix + segment.name;
  auto original = store->getWhole(key, 8 << 20);
  ASSERT_TRUE(original);
  writer.deleteCollection(CollectionId::of("main"));
  shard.reset();
  auto retired = writer.collections().catalog().owned(snapshot->id.incarnation);
  ASSERT_TRUE(retired.retired_ms);
  auto expired = TenantCatalog::Clock::time_point(std::chrono::milliseconds(*retired.retired_ms + 100));
  TenantCatalog catalog(writer.collections().storage(), "t0", config.node.id, writer.nodeLifetime(), [=] { return expired; });
  catalog.expire();
  EXPECT_FALSE(store->probe(prefix + "STATE"));
  EXPECT_EQ("retiring", catalog.owned(snapshot->id.incarnation).state);
  EXPECT_THROW(dir->openFile(segment.name, {.allowDeferredMissing = true, .size = segment.size}), ReadExpiredError);
  store->takeRequests();
  {
    OperationReadScope reads;
    auto bytes = reads.scope.pin(ReadPart::wholeFile(*file, PartKind::CONTROL).whole());
    EXPECT_EQ(original->bytes, std::string_view(bytes.data(), bytes.size()));
  }
  EXPECT_TRUE(std::ranges::any_of(store->takeRequests(), [&](const auto& request) {
    return request.operation == RamObjectStore::RANGE && request.key == key;
  }));
  file.reset();
  {
    bool attempted = false;
    Signal::listen("ramObjectBeforeRemove", [&](void*, void* data, void*) -> void* {
      if (*(std::string_view*)data != key) return nullptr;
      attempted = true;
      return data;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("ramObjectBeforeRemove"); });
    ASSERT_TRUE(poll([&] { catalog.expire(); return attempted; }));
  }
  EXPECT_EQ("retiring", catalog.owned(snapshot->id.incarnation).state);
  catalog.expire();
  EXPECT_TRUE(objects(*store, prefix).empty());
  EXPECT_TRUE(catalog.read().entries.empty());
}

TEST(DirectWriterTest, CheckedClaimCancelsOnlyItsOwnPut) {
  Temp scratch;
  auto store = std::make_shared<RamObjectStore>();
  CheckedDirFactory factory(std::make_unique<ObjectDirFactory>(store, "fixture", "writer", "", 32 << 20,
      ObjectAccess::WRITE, std::stop_token(), scratch.path), CheckedDirMode::THROW);
  auto claim = factory.directory(StorageRoot::AUTHORITATIVE, "claim", {.account = {}, .writer = true});
  auto old = claim->createFile("old");
  OutputStream out(old.get());
  out.write('a');
  out.close();
  SignalGate put("ramObjectBeforePut", 1, 1, store.get());
  auto result = std::async(std::launch::async, [&] { claim->finishFile(*old); });
  auto release = scope_guard([&] { put.open(); });
  ASSERT_TRUE(put.wait());
  claim->stopWrites();
  auto next = factory.directory(StorageRoot::AUTHORITATIVE, "claim", {.account = {}, .writer = true});
  auto current = next->createFile("new");
  OutputStream newOut(current.get());
  newOut.write('b');
  newOut.close();
  next->finishFile(*current);
  put.open();
  EXPECT_THROW(result.get(), ObjectStoreError);
  EXPECT_FALSE(store->probe("claim/old"));
  EXPECT_TRUE(store->probe("claim/new"));
}

TEST(DirectWriterTest, RetirementKeepsHintReplacingCancelledDelete) {
  auto store = std::make_shared<RamObjectStore>();
  ASSERT_EQ(ObjectStore::Outcome::APPLIED, store->put("file", {}, ObjectStore::Condition::createOnly()).outcome);
  ObjectRetirement retirement(store);
  SignalGate remove("ramObjectBeforeRemove", 1, 1, store.get(), true);
  std::stop_source first, second;
  retirement.retire("file", first.get_token());
  ASSERT_TRUE(remove.wait());
  first.request_stop();
  retirement.retire("file", second.get_token());
  remove.open();
  ASSERT_TRUE(remove.wait(2));
  EXPECT_TRUE(poll([&] { return !store->probe("file"); }));
}

TEST(DirectWriterTest, VersityCommitRestartAndFence) {
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
  auto options = testS3Options();
  S3ObjectStore store(options);
  auto prefix = "luxir-direct-" + newUuid() + '/';
  auto cleanup = scope_guard([&] { clean(store, prefix); });
  Temp firstScratch, nextScratch, replacementScratch;
  S3FaultProxy writerProxy(options.endpoint), readerProxy(options.endpoint);
  auto config = readerConfig(writerConfig(firstScratch.path, prefix, true), true);
  config.store.options["s3"]["endpoint"] = writerProxy.endpoint();
  auto readConfig = config;
  readConfig.store.options["s3"]["endpoint"] = readerProxy.endpoint();
  config.read_only = false;
  config.node.id = "direct-fixture";
  config.store.data_dir = firstScratch.path;
  config.store.options["s3"]["write"] = "true";
  S3FaultProxy::Counts writerCounts, readerCounts;
  auto count = [](const S3FaultProxy& proxy, S3FaultProxy::Counts& previous, std::string_view phase) {
    auto current = proxy.counts();
    S3FaultProxy::Counts delta{current.puts - previous.puts, current.gets - previous.gets,
                              current.heads - previous.heads, current.lists - previous.lists};
    fmt::print("direct storage {}: PUT {} GET {} HEAD {} LIST {}\n",
               phase, delta.puts, delta.gets, delta.heads, delta.lists);
    previous = current;
    return delta;
  };
  auto addGenerated = [](LuxirNode& node, std::string title) {
    CollectionHelper::UpdateBuilder update;
    update.add(flatdoc("text_w", "needle", "title_s", std::move(title))).returnIds().commit();
    return CollectionHelper(node).submit(update);
  };

  auto writer = std::make_unique<LuxirNode>(config, Mode::PULL);
  count(writerProxy, writerCounts, "writer bootstrap");
  SchemaBuilder schema;
  schema.idMode(api::SchemaDef::IdMode::GENERATE);
  schema.set(*writer->getCollection("main"));
  count(writerProxy, writerCounts, "set generated IDs");
  auto firstAdd = addGenerated(*writer, "one");
  ASSERT_TRUE(firstAdd.success);
  ASSERT_EQ(1u, firstAdd.ids.size());
  auto first = count(writerProxy, writerCounts, "writer commit");
  EXPECT_EQ(3u, first.puts); // Segment, immutable manifest, then STATE.
  EXPECT_EQ(1u, first.gets);
  EXPECT_EQ(0u, first.heads);
  EXPECT_EQ(0u, first.lists);
  LuxirNode reader(readConfig, Mode::PULL);
  count(readerProxy, readerCounts, "reader open");
  auto original = searchRows(reader);
  count(readerProxy, readerCounts, "reader search");
  ASSERT_EQ(1u, original.size());
  EXPECT_EQ("one", original.front().second);
  EXPECT_EQ(firstAdd.ids.front(), original.front().first);
  EXPECT_FALSE(original.front().first.empty());
  writer.reset();
  EXPECT_FALSE(std::filesystem::exists(firstScratch.path / "t"));

  config.store.data_dir = nextScratch.path;
  writer = std::make_unique<LuxirNode>(config, Mode::PULL);
  count(writerProxy, writerCounts, "writer restart");
  std::string secondId;
  {
    Signal::listen("commitDataSync", [&](void*, void*, void*) -> void* {
      writerProxy.next(S3FaultProxy::DELAY); // Let the immutable manifest through.
      writerProxy.next(S3FaultProxy::DELAY, 1, 1h); // Pause STATE before it reaches the bucket.
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("commitDataSync"); });
    auto append = std::async(std::launch::async, [&] { return addGenerated(*writer, "two"); });
    auto release = scope_guard([&] { writerProxy.releaseDelayed(); });
    ASSERT_TRUE(poll([&] { return writerProxy.counts().puts == writerCounts.puts + 3 && writerProxy.inFlight() == 1; }));
    reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
    EXPECT_EQ(original, searchRows(reader));
    count(readerProxy, readerCounts, "reader refresh before STATE");
    EXPECT_EQ(std::future_status::timeout, append.wait_for(0s));
    writerProxy.releaseDelayed();
    auto secondAdd = append.get();
    ASSERT_TRUE(secondAdd.success);
    ASSERT_EQ(1u, secondAdd.ids.size());
    secondId = secondAdd.ids.front();
    EXPECT_NE(firstAdd.ids.front(), secondId);
  }
  auto second = count(writerProxy, writerCounts, "writer append commit");
  EXPECT_EQ(3u, second.puts);
  EXPECT_EQ(2u, second.gets);
  EXPECT_EQ(0u, second.heads);
  EXPECT_EQ(0u, second.lists);
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  count(readerProxy, readerCounts, "reader refresh");
  auto appended = searchRows(reader);
  count(readerProxy, readerCounts, "reader search after refresh");
  ASSERT_EQ(2u, appended.size());
  EXPECT_EQ(writer->getCollection("main")->getShard()->getSnapshots().snapshot()->id,
            reader.getCollection("main")->getShard()->getSnapshots().snapshot()->id);
  EXPECT_TRUE(std::ranges::contains(appended, original.front()));
  EXPECT_TRUE(std::ranges::contains(appended, std::pair(secondId, std::string("two"))));

  config.store.data_dir = replacementScratch.path;
  LuxirNode replacement(config, Mode::PULL);
  EXPECT_FALSE(addGenerated(*writer, "fenced").success);
  EXPECT_THROW(addGenerated(*writer, "fenced again"), CollectionUnavailableError);
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  EXPECT_EQ(appended, searchRows(reader));
}

} // namespace
} // namespace luxir::test
