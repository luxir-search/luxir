// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <CLI/CLI.hpp>
#include "test/CollectionHelper.h"
#include "test/ReadSources.h"
#include "test/CacheTestUtils.h"
#include "test/TestUtils.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/server/Prometheus.h"
#include "luxir/server/Stats.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScope.h"
#include "luxir/store/ReadOnlyDirectory.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/cache/CacheDirFactory.h"
#include "luxir/index/SegmentMerger.h"
#include "luxir/reader/PointsReader.h"

using namespace luxir;
using namespace luxir::test;

namespace {
constexpr uint64_t CAPACITY = 32ULL << 20;

LuxirConfig cachedConfig(std::string backend = "ram", std::string path = {}) {
  LuxirConfig config;
  config.store.backend = std::move(backend);
  config.store.data_dir = std::move(path);
  config.node.id = "cache-test";
  config.store.layers = {"cache"};
  config.store.options = {{"cache", {{"bytes", "32MiB"}}}};
  config.store.checked_dir.sync = "throw";
  config.server.http.port = 0;
  return config;
}

void query(LuxirNode& node, const CollectionId& id, uint64_t found = 2) {
  auto req = localReq(node.getSearchEngine());
  req->tenant = id.tenant;
  req->collection(id.name);
  req->topDocs("q").matchQuery("text_w", "needle").withStats().fields({"id"});
  req->execute(-2);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(found, req->responses[0]->proto.ops.at("q")->docList()->found.value());
  EXPECT_EQ(0u, req->readPinnedPeak());
  EXPECT_STREQ("headroom", req->readScope.protection());
}

void populate(LuxirNode& node, const CollectionId& id = CollectionId::of("main")) {
  CollectionHelper h(node, id);
  ASSERT_TRUE(h.indexAll({flatdoc("id", "one", "text_w", "needle thread"),
                         flatdoc("id", "two", "text_w", "needle cache")}, UpdateMessage::COMMIT).success);
}

class ObservedDirectory final : public DelegatingDirectory {
public:
  std::shared_ptr<CountingReadSource> counted;
  std::shared_ptr<GatedReadSource> gate;
  bool gating = false;
  using DelegatingDirectory::DelegatingDirectory;
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override {
    auto source = delegate->openSource(name, options);
    if (!source) return {};
    counted = std::make_shared<CountingReadSource>(std::move(source));
    if (!gating) return counted;
    gate = std::make_shared<GatedReadSource>(counted);
    return gate;
  }
};

class ObservedFactory final : public DelegatingDirFactory {
public:
  std::shared_ptr<ObservedDirectory> view;
  ObservedFactory() : DelegatingDirFactory(std::make_unique<RAMDirFactory>()) {}
  bool exclusive() const override { return true; }
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override {
    view = std::make_shared<ObservedDirectory>(delegate->directory(root, path, std::move(options)));
    return view;
  }
};
}

class CacheLayerTest : public LuxirTest, public ::testing::WithParamInterface<std::string> {};

TEST_P(CacheLayerTest, NodeQueriesChargeTheNodeTenantAndIncarnation) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-cache-layer-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(GetParam(), path.string());
  LuxirNode node(config, LuxirNode::Mode::PULL);
  auto& factory = node.collections().storage();
  auto* cache = factory.find<CacheDirFactory>();
  ASSERT_NE(nullptr, cache);
  EXPECT_EQ(GetParam() != "shared_fs", factory.exclusive());
  EXPECT_EQ(GetParam() == "shared_fs", factory.sharedReads());
  auto root = factory.memory();
  ASSERT_NE(nullptr, root);
  for (const CollectionId& id : {CollectionId("alpha", "main"), CollectionId("beta", "main")}) {
    populate(node, id);
    for (int i = 0; i < 8; ++i) query(node, id);
    CollectionHelper(node, id).clear();
    populate(node, id);
    query(node, id);
    auto collection = node.getCollection(id);
    auto dir = collection->getShard()->getDirectory();
    auto caps = dir->capabilities();
    EXPECT_TRUE(caps & Directory::CACHED);
    EXPECT_FALSE(caps & Directory::MEMORY_MAPPED);
    EXPECT_EQ(GetParam() == "shared_fs", (bool)(caps & Directory::REMOTE));
    auto file = dir->openFile("STATE");
    EXPECT_FALSE(ReadAdvice::isDirect(*file));
    auto tenant = root->child(id.tenant);
    EXPECT_GT(node.storageBytes(id), 0u);
    EXPECT_GE(tenant->bytes(), node.storageBytes(id));
    EXPECT_GE(root->bytes(), tenant->bytes());
  }
  auto stats = cache->cacheStorage()->engine()->stats();
  EXPECT_GT(stats.fetches, 0u);
  EXPECT_GT(stats.residentBytes, 0u);
  EXPECT_LE(stats.chargedBytes, CAPACITY);
  std::pmr::monotonic_buffer_resource resource;
  api::StatsResponse response;
  gatherStats(node, {}, response, resource);
  ASSERT_TRUE(response.memory->range_cache);
  EXPECT_EQ("headroom", response.memory->range_cache->mode);
  EXPECT_EQ(CAPACITY / 8, response.memory->range_cache->headroom_reserve_bytes);
  EXPECT_EQ(0u, response.memory->range_cache->drain_admission_failures);
  if (GetParam() != "ram") {
    EXPECT_TRUE(waitForCache([&] { return root->bytes() == cache->cacheStorage()->engine()->stats().chargedBytes; }));
  } else {
    EXPECT_GT(root->bytes(), stats.chargedBytes); // The RAM source owns its separate immutable allocations.
  }
}

TEST_P(CacheLayerTest, BackendStaysDirectUnlessTheLayerIsSelected) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-cache-default-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(GetParam(), path.string());
  config.store.layers.clear(); config.store.options.clear();
  LuxirNode node(config, LuxirNode::Mode::PULL);
  auto& factory = node.collections().storage();
  EXPECT_EQ(nullptr, factory.find<CacheDirFactory>());
  auto dir = factory.directory(StorageRoot::AUTHORITATIVE, "");
  EXPECT_FALSE(dir->capabilities() & Directory::CACHED);
  EXPECT_TRUE(ReadAdvice::isDirect(*dir->openFile("LAYOUT")));
  EXPECT_EQ(0u, node.getSearchEngine().requestPinBytes());
}

INSTANTIATE_TEST_SUITE_P(Backends, CacheLayerTest, ::testing::Values("ram", "fs", "shared_fs"));

TEST(CacheLayerConfigurationTest, OptionsRequireAPositiveCapAndRejectUnknownOrRepeatedLayers) {
  for (auto value : {"", "0", "-1", "1.5", "9223372036854775808", "18446744073709551616", "garbage"}) {
    auto config = cachedConfig();
    if (*value) config.store.options["cache"]["bytes"] = value;
    else config.store.options["cache"].erase("bytes");
    EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument) << value;
  }
  auto config = cachedConfig();
  config.store.options["cache"]["byets"] = "1G";
  EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument);
  config.store.options["cache"].erase("byets");
  config.store.layers.push_back("cache");
  EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument);
  config.store.layers.clear();
  EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument);
}

TEST(CacheLayerConfigurationTest, HeadroomOptionsExposeTheEffectiveGapAndForcedRecording) {
  for (bool enabled : {false, true}) {
    auto config = cachedConfig();
    CLI::App app; config.addOptions(app);
    app.parse(enabled ? "--store.option cache.headroom=true --store.option cache.headroom-reserve-bytes=3MiB"
                      : "--store.option cache.headroom=false --store.option cache.headroom-reserve-bytes=3MiB");
    LuxirNode node(config, LuxirNode::Mode::PULL);
    auto stats = node.collections().storage().find<CacheDirFactory>()->stats();
    EXPECT_EQ(enabled, stats.headroom);
    EXPECT_EQ(3u << 20, stats.headroomReserveBytes);
  }
  for (auto value : {"32MiB", "33MiB"}) {
    auto config = cachedConfig();
    config.store.options["cache"]["headroom-reserve-bytes"] = value;
    EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument);
  }
}

TEST(CacheLayerConfigurationTest, ReadOptionsReachTheCacheAndTheFsReadPool) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-cache-read-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  {
    auto config = cachedConfig("fs", path.string());
    CLI::App app; config.addOptions(app);
    app.parse("--store.option cache.max-read-bytes=64KiB --store.option cache.merge-amplification=2"
              " --store.option cache.merge-gap-bytes=1MiB --store.option cache.io-threads=2");
    LuxirNode node(config, LuxirNode::Mode::PULL);
    populate(node);
    query(node, CollectionId::of("main"));
    EXPECT_NE(std::string::npos, node.collections().storage().describe().find(
        "max-read-bytes=65536,merge-amplification=2,merge-gap-bytes=1048576,io-threads=2]"));
    auto dir = node.getCollection("main")->getShard()->getDirectory();
    auto source = dir->openSource("STATE");
    EXPECT_EQ(2u, source->shape().concurrency);
    EXPECT_EQ(0u, source->shape().gapBytes);  // Local reads keep the ratio alone.
  }
  for (auto [key, value] : {std::pair{"max-read-bytes", "0"}, {"max-read-bytes", "2GiB"}, {"merge-amplification", "0.5"},
                            {"merge-gap-bytes", "2GiB"}, {"io-threads", "0"}}) {
    auto config = cachedConfig();
    config.store.options["cache"][key] = value;
    EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument) << key << "=" << value;
  }
}

TEST(CacheLayerConfigurationTest, PinLimitIsConfiguredSeparatelyFromHeapAndStorageLimits) {
  auto config = cachedConfig();
  CLI::App app; config.addOptions(app);
  app.parse("--store.option cache.request-pin-bytes=1 --store.option cache.headroom=false");
  LuxirNode node(config, LuxirNode::Mode::PULL);
  populate(node);
  auto req = localReq(node.getSearchEngine());
  req->topDocs("q").matchQuery("text_w", "needle").withStats();
  req->execute(-2);
  EXPECT_FALSE(req->ok());
  EXPECT_EQ(ErrorKind::RESOURCE_EXHAUSTED, req->errorKind());
  EXPECT_EQ("request_pin_limit_exceeded", req->errorCode());
  EXPECT_NE(std::string::npos, req->errorMsg().find("pin limit"));
  EXPECT_EQ(0u, req->readPinnedBytes());
}

TEST(CacheLayerConfigurationTest, ReadOnlySharedNodeQueriesThroughTheCacheAndFollowsNewCommits) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-cache-readonly-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig("shared_fs", path.string());
  config.store.layers.clear(); config.store.options.clear();
  LuxirNode writer(config, LuxirNode::Mode::PULL);
  populate(writer);
  config = cachedConfig("shared_fs", path.string());
  config.read_only = true; config.node.id = "cache-reader";
  LuxirNode reader(config, LuxirNode::Mode::PULL);
  query(reader, CollectionId::of("main"));
  auto dir = reader.getCollection("main")->getShard()->getDirectory();
  EXPECT_TRUE(dir->capabilities() & Directory::CACHED);
  EXPECT_THROW(dir->createFile("no-write"), ReadOnlyError);
  auto source = dir->openSource("STATE");
  EXPECT_EQ("shared_fs", source->identity().backend);
  auto fetches = reader.collections().storage().find<CacheDirFactory>()->cacheStorage()->engine()->stats().fetches;
  CollectionHelper h(writer, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "three", "text_w", "needle new"), UpdateMessage::COMMIT).success);
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  query(reader, CollectionId::of("main"), 3);
  EXPECT_GT(reader.collections().storage().find<CacheDirFactory>()->cacheStorage()->engine()->stats().fetches, fetches);
}

TEST(CacheLayerConfigurationTest, SearchProfilesAndServiceStatsCountColdReads) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-cache-reads-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig("shared_fs", path.string());
  config.store.layers.clear(); config.store.options.clear();
  LuxirNode writer(config, LuxirNode::Mode::PULL);
  {
    // Larger than a few cache chunks, so the request reads more than the reader's open did.
    std::vector<Doc> docs;
    for (int i = 0; i < 30000; i++) docs.push_back(flatdoc("id", std::to_string(i), "text_w", "w" + std::to_string(i)));
    CollectionHelper h(writer, "main");
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  config = cachedConfig("shared_fs", path.string());
  config.read_only = true; config.node.id = "cache-reader";
  LuxirNode reader(config, LuxirNode::Mode::PULL);
  auto service = [&](LuxirNode& node) {
    std::pmr::monotonic_buffer_resource resource;
    api::StatsResponse response;
    gatherStats(node, {}, response, resource);
    auto& s = *response.service;
    return std::array{s.search_read_rounds, s.search_read_ranges, s.search_read_bytes,
                      s.search_source_requests, s.search_source_bytes};
  };
  auto profiled = [&](LuxirNode& node) {
    auto req = localReq(node.getSearchEngine());
    req->collection("main").profile();
    req->topDocs("q").matchQuery("text_w", "w29999").fields({"id"});
    req->execute(-2);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    auto& p = *req->responses.back()->proto.profile;
    return std::array{p.read_rounds, p.read_ranges, p.read_bytes, p.source_requests, p.source_bytes};
  };
  auto cold = profiled(reader);
  EXPECT_GT(cold[0], 0u); EXPECT_GE(cold[1], cold[0]); EXPECT_GE(cold[2], cold[1]);
  EXPECT_GT(cold[3], 0u); EXPECT_GE(cold[4], 64u << 10);  // Whole chunks, from preads.
  EXPECT_EQ(cold, service(reader));
  EXPECT_EQ((std::array<uint64_t, 5>{}), profiled(reader));  // Warm: the cache holds it all.
  EXPECT_EQ(cold, service(reader));
  EXPECT_EQ((std::array<uint64_t, 5>{}), profiled(writer));  // Direct images read nothing in rounds.
  EXPECT_EQ((std::array<uint64_t, 5>{}), service(writer));
}

TEST(CacheLayerConfigurationTest, NodeStatsExportCacheFetchesAndResidency) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-cache-stats-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig("shared_fs", path.string());
  config.store.layers.clear(); config.store.options.clear();
  LuxirNode writer(config, LuxirNode::Mode::PULL);
  {
    // Larger than a few cache chunks, so the request reads more than the reader's open did.
    std::vector<Doc> docs;
    for (int i = 0; i < 30000; i++) docs.push_back(flatdoc("id", std::to_string(i), "text_w", "w" + std::to_string(i)));
    CollectionHelper h(writer, "main");
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  config = cachedConfig("shared_fs", path.string());
  config.read_only = true; config.node.id = "cache-reader";
  LuxirNode reader(config, LuxirNode::Mode::PULL);
  auto search = [&] {
    auto req = localReq(reader.getSearchEngine());
    req->collection("main");
    req->topDocs("q").matchQuery("text_w", "w29999").fields({"id"});
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
  };
  auto* cache = reader.collections().storage().find<CacheDirFactory>();
  ASSERT_NE(nullptr, cache);
  auto settled = [&] { return waitForCache([&] { return cache->stats().loadingBytes == 0; }); };
  auto rangeCache = [](LuxirNode& node, std::string* metrics = nullptr) {
    std::pmr::monotonic_buffer_resource resource;
    api::StatsResponse response;
    gatherStats(node, {}, response, resource);
    if (metrics) *metrics = renderPrometheus(response);
    return response.memory->range_cache;
  };
  ASSERT_TRUE(settled());
  auto before = rangeCache(reader);
  ASSERT_TRUE(before);
  EXPECT_EQ(CAPACITY, before->capacity_bytes);
  EXPECT_EQ(64u << 10, before->chunk_bytes);
  search();
  ASSERT_TRUE(settled());
  std::string metrics;
  auto cold = rangeCache(reader, &metrics);
  EXPECT_GT(cold->fetches, before->fetches);
  EXPECT_GT(cold->fetch_bytes, before->fetch_bytes);
  EXPECT_GT(cold->resident_bytes, 0u);
  EXPECT_LE(cold->charged_bytes, cold->peak_charged_bytes);
  EXPECT_LE(cold->charged_bytes, CAPACITY);
  EXPECT_EQ(0u, cold->admission_failures);
  EXPECT_NE(std::string::npos, metrics.find("luxir_range_cache_fetches_total " + std::to_string(cold->fetches) + "\n"));
  EXPECT_NE(std::string::npos, metrics.find("luxir_range_cache_fetch_bytes_total " + std::to_string(cold->fetch_bytes) + "\n"));
  search();  // Warm: the cache holds it all.
  ASSERT_TRUE(settled());
  auto warm = rangeCache(reader);
  EXPECT_EQ(cold->fetches, warm->fetches);
  EXPECT_EQ(cold->fetch_bytes, warm->fetch_bytes);
  EXPECT_FALSE(rangeCache(writer, &metrics));  // No cache layer, no section and no series.
  EXPECT_EQ(std::string::npos, metrics.find("luxir_range_cache_"));
}

TEST(CacheLayerConfigurationTest, SourceWrappersFillTheCacheAndExpiryKeepsItsIdentity) {
  auto observed = std::make_unique<ObservedFactory>();
  auto* observer = observed.get();
  auto cache = std::make_unique<CacheDirFactory>(std::move(observed), CAPACITY);
  auto storage = cache->cacheStorage();
  ReadOnlyDirFactory readonly(std::move(cache));
  auto dir = readonly.directory(StorageRoot::AUTHORITATIVE, "test");
  auto sourceDir = observer->view;
  std::string bytes(128 * 1024, 'x');
  sourceDir->publishFile("f", std::as_bytes(std::span(bytes)), Directory::PublishMode::CREATE_ONLY);
  EXPECT_EQ(bytes, dir->readPublished("f")->bytes);
  EXPECT_EQ(0u, storage->engine()->stats().fetches); // Publication control reads bypass the range cache.
  auto file = dir->openFile("f");
  auto counted = sourceDir->counted;
  ReadScope scope(ReadRole::OPERATION, {});
  auto range = ReadPart::wholeFile(*file, PartKind::DOCS).whole();
  EXPECT_EQ(bytes, std::string_view(scope.pin(range)));
  auto count = counted->snapshot().ops;
  EXPECT_GT(count, 0u);
  EXPECT_EQ(bytes, std::string_view(scope.pin(range)));
  EXPECT_EQ(count, counted->snapshot().ops);
  EXPECT_THROW(dir->deleteFile("f"), ReadOnlyError);

  sourceDir->publishFile("expired", std::as_bytes(std::span(bytes)), Directory::PublishMode::CREATE_ONLY);
  sourceDir->gating = true;
  auto expired = dir->openFile("expired");
  auto gate = sourceDir->gate;
  ReadRound round(scope);
  auto drain = scope_guard([&] { gate->setEnqueueLimit(0); for (auto t : gate->pending()) gate->complete(t); });
  auto slot = round.require(ReadPart::wholeFile(*expired, PartKind::DOCS).whole());
  round.submit();
  ASSERT_TRUE(waitForCache([&] { return !gate->pending().empty(); }));
  for (auto t : gate->pending()) gate->complete(t, readSourceError(gate->identity(), ESTALE));
  round.wait();
  ASSERT_FALSE(round.ok(slot));
  try { std::rethrow_exception(round.error(slot)); }
  catch (const StorageReadExpiredError& error) {
    EXPECT_EQ(ErrorKind::UNAVAILABLE, error.kind);
    EXPECT_EQ("storage_read_expired", error.code);
    EXPECT_EQ(gate->identity(), error.identity());
    EXPECT_EQ(ESTALE, error.sourceError().value());
    EXPECT_NE(std::string_view::npos, std::string_view(error.what()).find(error.identity().version));
  }
  sourceDir->publishFile("expired", std::as_bytes(std::span(bytes)), Directory::PublishMode::REPLACE);
  sourceDir->gating = false;
  auto replacement = dir->openFile("expired");
  EXPECT_NE(gate->identity(), sourceDir->counted->identity());
  EXPECT_EQ(bytes, std::string_view(scope.pin(ReadPart::wholeFile(*replacement, PartKind::DOCS).whole())));
}

TEST(CacheLayerConfigurationTest, CheckedWrapperEnforcesBothOpenPathsAndRamLimitStillBoundsCacheFills) {
  auto config = cachedConfig();
  config.store.ram_limit_mb = 1;
  LuxirNode node(config, LuxirNode::Mode::PULL);
  auto& factory = node.collections().storage();
  auto dir = factory.directory(StorageRoot::NODE_PRIVATE, "test");
  auto file = dir->createFile("unsynced");
  OutputStream out(file.get()); out.writeBytes("bytes"); out.close(); dir->finishFile(*file);
  EXPECT_THROW(dir->openFile("unsynced", {.expectSynced = true}), std::runtime_error);
  EXPECT_THROW(dir->openSource("unsynced", {.expectSynced = true}), std::runtime_error);
  std::string name = "unsynced";
  dir->sync(std::span(&name, 1));
  EXPECT_NO_THROW(dir->openFile(name, {.expectSynced = true}));
  EXPECT_NO_THROW(dir->openSource(name, {.expectSynced = true}));

  std::string bytes(600 * 1024, 'x');
  dir->publishFile("large", std::as_bytes(std::span(bytes)), Directory::PublishMode::CREATE_ONLY);
  auto large = dir->openFile("large");
  ReadScope scope(ReadRole::OPERATION, {});
  try {
    scope.pin(ReadPart::wholeFile(*large, PartKind::COLUMN).whole());
    FAIL() << "source plus cache must fit the RAM storage limit";
  } catch (const CacheMemoryLimitError& error) {
    EXPECT_EQ(ErrorKind::RESOURCE_EXHAUSTED, error.kind);
    EXPECT_EQ("cache_memory_limit", error.code);
  }
  auto storage = factory.find<CacheDirFactory>()->cacheStorage();
  EXPECT_TRUE(waitForCache([&] { return storage->engine()->stats().loadingBytes == 0; }));
  EXPECT_LE(node.storageBytes(), 1u << 20);
}

TEST(CacheLayerConfigurationTest, ChunkSizeOptionReachesTheCache) {
  // A chunk is at least a page, so the non-default size is two pages.
  uint64_t chunk = 2 * minCacheChunk();
  if (chunk > (64 << 10)) GTEST_SKIP() << "only the default chunk size fits this page size";
  auto config = cachedConfig();
  config.store.options["cache"]["chunk-bytes"] = std::to_string(chunk >> 10) + "KiB";
  {
    LuxirNode node(config, LuxirNode::Mode::PULL);
    populate(node);
    query(node, CollectionId::of("main"));
    EXPECT_NE(std::string::npos,
              node.collections().storage().describe().find("chunk-bytes=" + std::to_string(chunk) + ","));
    EXPECT_EQ(chunk, node.collections().storage().find<CacheDirFactory>()->chunkBytes());
  }
  for (auto invalid : {"2KiB", "12KiB", "128KiB"}) {
    config.store.options["cache"]["chunk-bytes"] = invalid;
    EXPECT_THROW((LuxirNode(config, LuxirNode::Mode::PULL)), std::invalid_argument) << invalid;
  }
}

// A force merge whose inputs are several times the cache: each batch releases
// what it read, and a term merge holds only windows of its sources.
class CacheLimitedMergeTest : public ::testing::TestWithParam<std::tuple<bool, const char*>> {};

TEST_P(CacheLimitedMergeTest, MergesInputsLargerThanTheCache) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-cache-merge-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig("fs", path.string());
  auto [sorted, cacheBytes] = GetParam();
  config.store.options["cache"]["bytes"] = cacheBytes;
  config.index.merge_factor = 1000;
  LuxirNode node(config, LuxirNode::Mode::PULL);
  CollectionHelper h(node);
  if (sorted) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string error;
    ASSERT_TRUE(api::read_json(def, R"({"index_sort":{"keys":[{"field":"rank_i"}]}})", arena, &error)) << error;
    h.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  }
  constexpr int SEGMENTS = 4, DOCS = 8000, WORDS = 250;
  uint64_t random = 7;
  auto next = [&] { return random = random * 6364136223846793005ULL + 1442695040888963407ULL; };
  for (int seg = 0; seg < SEGMENTS; ++seg) {
    CollectionHelper::UpdateBuilder update;
    for (int i = 0; i < DOCS; ++i) {
      int id = seg * DOCS + i;
      std::string words = i % 2 ? "needle thread " : "needle ";
      for (int w = 0; w < WORDS; ++w) words += "w" + std::to_string((next() >> 33) % (w % 2 ? 50 : 100000)) + " ";
      update.add(flatdoc("id", std::to_string(id), "body_w", words, "rank_i", (int)(next() % 1000),
                         "key_s", "key-" + std::to_string(next())));
    }
    ASSERT_TRUE(h.submit(update.commit()).success);
  }
  std::vector<std::string> deleted;
  for (int i = 0; i < SEGMENTS * DOCS; i += 97) deleted.push_back(std::to_string(i));
  ASSERT_TRUE(h.deleteByIds(deleted, UpdateMessage::COMMIT).success);

  auto counts = [&] {
    std::vector<uint64_t> out;
    auto count = [&](auto build) {
      auto req = localReq(node.getSearchEngine());
      req->collection("main");
      auto& top = req->topDocs("q");
      build(top);
      top.withStats().limit(1);
      req->execute(-2);
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      out.push_back(req->responses[0]->proto.ops.at("q")->docList()->found.value());
    };
    for (auto term : {"needle", "thread", "w0", "w7", "w49", "w1234"})
      count([&](auto& top) { top.matchQuery("body_w", term); });
    count([&](auto& top) { top.phraseQuery("body_w", {"needle", "thread"}); });
    for (int i = 0; i < 40; ++i) {
      auto first = "w" + std::to_string(i), second = "w" + std::to_string((i * 7) % 50);
      count([&](auto& top) { top.phraseQuery("body_w", {first, second}); });
    }
    return out;
  };
  auto before = counts();
  uint64_t bytes = 0;
  for (auto& file : std::filesystem::recursive_directory_iterator(path))
    if (file.is_regular_file()) bytes += file.file_size();
  ASSERT_GT(bytes, 2 * (16ULL << 20));

  CollectionHelper::UpdateBuilder merge;
  auto merged = h.submit(merge.commit(true, 1));
  ASSERT_TRUE(merged.success) << merged.error_code << " " << merged.error_message;
  ASSERT_EQ(1u, h.durableSegmentCount());
  EXPECT_EQ(before, counts());
}

// Points and ordinals of several values, with more bytes of points than the
// smallest cache holds: a merge reads their leaves a window at a time.
TEST_P(CacheLimitedMergeTest, MergesColumnsLargerThanTheCache) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-cache-columns-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig("fs", path.string());
  auto [sorted, cacheBytes] = GetParam();
  config.store.options["cache"]["bytes"] = cacheBytes;
  config.index.merge_factor = 1000;
  LuxirNode node(config, LuxirNode::Mode::PULL);
  CollectionHelper h(node);
  if (sorted) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string error;
    ASSERT_TRUE(api::read_json(def, R"({"index_sort":{"keys":[{"field":"rank_i"}]}})", arena, &error)) << error;
    h.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  }
  constexpr int SEGMENTS = 4, DOCS = 10000, POINTS = 24;
  uint64_t random = 11;
  auto next = [&] { return random = random * 6364136223846793005ULL + 1442695040888963407ULL; };
  // By value; the merge gives documents new ids, so each point names its document by key.
  std::vector<std::pair<int64_t, int64_t>> expected;
  for (int seg = 0; seg < SEGMENTS; ++seg) {
    CollectionHelper::UpdateBuilder update;
    for (int i = 0; i < DOCS; ++i) {
      std::vector<int64_t> when;
      for (int v = 0; v < POINTS; ++v) when.push_back((int64_t)(next() >> 17));
      std::vector<std::string> tags;
      for (int v = 0; v < 4; ++v) tags.push_back("tag" + std::to_string((next() >> 33) % 5000));
      update.add(flatdoc("id", std::to_string(seg * DOCS + i), "when_dts", when, "tags_ss", tags,
                         "rank_i", (int)((next() >> 33) % 1000), "key_i", seg * DOCS + i));
      for (auto value : when) expected.emplace_back(value, seg * DOCS + i);
    }
    ASSERT_TRUE(h.submit(update.commit()).success);
  }
  uint64_t leaves = 0;
  auto pointsOf = [&](bool merged) {
    std::vector<std::pair<int64_t, int64_t>> values;
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    EXPECT_EQ(merged ? 1u : (size_t)SEGMENTS, reader->segments().size());
    for (auto& segment : reader->segments()) {
      OperationReadScope reads;
      ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
      auto& postings = segment.postingsReader();
      auto field = postings.fieldInfo("when_dts");
      leaves += field->points()->leavesBytes;
      IntColReader keys(postings, *postings.fieldInfo("key_i"));
      IntColReader::BlockValues keyAt(keys, false);
      ColumnRange window;
      PointsReader points(postings, *field, &window);
      std::vector<int64_t> leaf(points.maxPointsPerLeaf());
      std::vector<uint32_t> docs(leaf.size()), scratch(leaf.size());
      for (uint32_t i = 0; i < points.leafCount(); ++i) {
        auto n = points.decodeLeafInto(i, leaf, docs, scratch);
        for (uint32_t p = 0; p < n; ++p) values.emplace_back(leaf[p], keyAt.valueAt(docs[p]));
      }
    }
    std::ranges::sort(values);
    return values;
  };
  std::ranges::sort(expected);
  ASSERT_EQ(expected, pointsOf(false));
  ASSERT_GT(leaves, 4ULL << 20);

  CollectionHelper::UpdateBuilder merge;
  auto merged = h.submit(merge.commit(true, 1));
  ASSERT_TRUE(merged.success) << merged.error_code << " " << merged.error_message;
  EXPECT_EQ(expected, pointsOf(true));
}

INSTANTIATE_TEST_SUITE_P(Orders, CacheLimitedMergeTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Values("16MiB", "8MiB", "4MiB")));

namespace {
// How a force merge is made to fail, and what it must leave behind: every
// document, unchanged, in this process and after a restart.
struct MergeFault {
  const char* name;
  const char* signal;    // a Signal to throw from (nullptr: none)
  int after;             // emissions of it that pass first
  bool indexSort;
  const char* cacheBytes;
  int fullFileAfter;     // >= 0: that many files opened by the merge write normally, the next to /dev/full
};
std::ostream& operator<<(std::ostream& out, const MergeFault& fault) { return out << fault.name; }
}  // namespace

class MergeFaultTest : public ::testing::TestWithParam<MergeFault> {};

TEST_P(MergeFaultTest, FailedMergeKeepsEveryDocument) {
  auto fault = GetParam();
  if (fault.fullFileAfter >= 0 && !std::filesystem::exists("/dev/full")) GTEST_SKIP() << "/dev/full is unavailable";
  auto path = std::filesystem::temp_directory_path() / ("luxir-merge-fault-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig("fs", path.string());
  config.store.options["cache"]["bytes"] = "64MiB";
  config.index.merge_factor = 1000;
  constexpr int SEGMENTS = 4, DOCS = 3000, WORDS = 120;
  auto contents = [&](LuxirNode& node) {
    std::vector<uint64_t> out;
    auto run = [&](auto build) {
      auto req = localReq(node.getSearchEngine());
      req->collection("main");
      auto& top = req->topDocs("q");
      build(top);
      top.withStats().fields({"id", "key_s", "rank_i"}).limit(SEGMENTS * DOCS);
      req->execute(-2);
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      if (!req->ok()) return;
      out.push_back(req->responses[0]->proto.ops.at("q")->docList()->found.value());
      // Order-free digest of the returned rows: a merge may renumber documents.
      std::vector<uint64_t> rows;
      for (auto& doc : req->getAllDocs("q")) rows.push_back(std::hash<std::string>{}(test::docToString(doc)));
      std::ranges::sort(rows);
      uint64_t digest = 0;
      for (auto row : rows) digest = digest * 1099511628211ULL + row;
      out.push_back(rows.size());
      out.push_back(digest);
    };
    run([&](auto& top) { top.matchQuery("body_w", "needle"); });
    for (auto term : {"thread", "w0", "w7", "w49", "w1234"}) run([&](auto& top) { top.matchQuery("body_w", term); });
    run([&](auto& top) { top.phraseQuery("body_w", {"needle", "thread"}); });
    return out;
  };
  std::vector<uint64_t> before;
  {
    LuxirNode node(config);
    CollectionHelper h(node);
    if (fault.indexSort) {
      std::pmr::monotonic_buffer_resource arena;
      api::SchemaDef def;
      std::string error;
      ASSERT_TRUE(api::read_json(def, R"({"index_sort":{"keys":[{"field":"rank_i"}]}})", arena, &error)) << error;
      h.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
    }
    uint64_t random = 7;
    auto next = [&] { return random = random * 6364136223846793005ULL + 1442695040888963407ULL; };
    for (int seg = 0; seg < SEGMENTS; ++seg) {
      CollectionHelper::UpdateBuilder update;
      for (int i = 0; i < DOCS; ++i) {
        int id = seg * DOCS + i;
        std::string words = i % 2 ? "needle thread " : "needle ";
        for (int w = 0; w < WORDS; ++w) words += "w" + std::to_string((next() >> 33) % (w % 2 ? 50 : 100000)) + " ";
        update.add(flatdoc("id", std::to_string(id), "body_w", words, "rank_i", (int)(next() % 1000),
                           "key_s", "key-" + std::to_string(next())));
      }
      ASSERT_TRUE(h.submit(update.commit()).success);
    }
    before = contents(node);
    ASSERT_FALSE(HasFailure());
  }

  {
    // The restart with the cache size under test.
    auto limited = config;
    limited.store.options["cache"]["bytes"] = fault.cacheBytes;
    limited.store.options["cache"]["overflow-bytes"] = "0";  // A small cache alone would only slow the merge down.
    LuxirNode node(limited);
    CollectionHelper h(node);
    std::atomic<int> emitted = 0, opened = 0;
    std::atomic<bool> merging = false;
    Signal::listen("mergeOrderStart", [&](void*, void*, void*) -> void* { merging = true; return nullptr; });
    if (fault.signal) {
      Signal::listen(fault.signal, [&](void*, void*, void*) -> void* {
        if (emitted++ == fault.after) throw std::runtime_error("injected merge failure");
        return nullptr;
      });
    }
    if (fault.fullFileAfter >= 0) {
      Signal::listen("fsFileOpened", [&](void*, void*, void* fd) -> void* {
        if (merging && opened++ == fault.fullFileAfter) {
          int full = ::open("/dev/full", O_WRONLY);
          EXPECT_GE(::dup2(full, *(int*)fd), 0);
          ::close(full);
        }
        return nullptr;
      });
    }
    auto unlisten = scope_guard([&] {
      Signal::unlisten("mergeOrderStart");
      Signal::unlisten("fsFileOpened");
      if (fault.signal) Signal::unlisten(fault.signal);
    });
    CollectionHelper::UpdateBuilder merge;
    auto merged = h.submit(merge.commit(true, 1));
    h.getIndexWriter()->testDrain();
    fprintf(stderr, "FAULT %s merged=%d emitted=%d opened=%d segments=%zu %s\n", fault.name, (int)merged.success,
            emitted.load(), opened.load(), h.durableSegmentCount(), merged.error_message.c_str());
    EXPECT_FALSE(merged.success) << "the fault did not fail the merge";
  }

  {
    LuxirNode node(config);
    EXPECT_EQ(before, contents(node)) << "after restart";
    CollectionHelper h(node);
    CollectionHelper::UpdateBuilder merge;
    auto merged = h.submit(merge.commit(true, 1));
    EXPECT_TRUE(merged.success) << merged.error_message;
    EXPECT_EQ(1u, h.durableSegmentCount());
    EXPECT_EQ(before, contents(node)) << "after the retried merge";
  }
}

INSTANTIATE_TEST_SUITE_P(Faults, MergeFaultTest, ::testing::Values(
    MergeFault{"cacheFull", nullptr, 0, false, "2MiB", -1},
    MergeFault{"cacheFullSorted", nullptr, 0, true, "2MiB", -1},
    MergeFault{"firstLane", "mergeFieldLane", 0, false, "64MiB", -1},
    MergeFault{"thirdLane", "mergeFieldLane", 2, false, "64MiB", -1},
    MergeFault{"midTerms", "mergePostingStreams", 500, true, "64MiB", -1},
    MergeFault{"lastBatch", "segmentMergeBody", 2, true, "64MiB", -1},
    MergeFault{"mergedOutput", "mergeVectorOverlayPrepare", 0, false, "64MiB", -1},
    MergeFault{"diskFull0", nullptr, 0, false, "64MiB", 0},
    MergeFault{"diskFull1", nullptr, 0, true, "64MiB", 1}));
