// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/luxir_main.h"
#include "luxir/server/BucketSyncer.h"
#include "luxir/server/HttpServer.h"
#include "luxir/server/Prometheus.h"
#include "luxir/server/Stats.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/store/SourceFiles.h"
#include "test/SchemaBuilder.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/RamObjectStore.h"

#include <cstdlib>
#include <future>
#include <latch>
#include <set>
#if defined(__linux__)
#include <spawn.h>
#include <sys/wait.h>
#endif

namespace luxir::test {
namespace {

using namespace std::chrono_literals;
using Mode = LuxirNode::Mode;
using Outcome = ObjectStore::Outcome;

std::shared_ptr<ObjectStore> fixtureReader;
const bool registered = [] {
  StorageRegistry::global().addBackend("bucket_sync_ram", [](const StorageContext& ctx) {
    return std::make_unique<ObjectDirFactory>(fixtureReader, "bucket_sync_ram", "reader",
                                               std::string(ctx.params.getString("prefix")));
  });
  return true;
}();

std::string env(const char* key) {
  auto* value = std::getenv(key);
  return value ? value : "";
}

struct Temp {
  std::filesystem::path path = std::filesystem::temp_directory_path() / ("luxir-bucket-sync-" + newUuid());
  ~Temp() { std::filesystem::remove_all(path); }
};

bool poll(auto&& predicate, std::chrono::seconds timeout = 12s) {
  auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) return true;
    std::this_thread::sleep_for(5ms);
  }
  return predicate();
}

struct CleanupTime {
  std::shared_ptr<std::atomic<int64_t>> ms = std::make_shared<std::atomic<int64_t>>(0);

  LuxirNode::Now clock() const {
    return [elapsed = ms, start = LuxirNode::Clock::now()] { return start + std::chrono::milliseconds(elapsed->load()); };
  }
  void advance(int64_t by) { *ms += by; }
};

S3Options testS3Options() {
  S3Options options;
  options.endpoint = env("LUXIR_TEST_S3_ENDPOINT");
  options.bucket = env("LUXIR_TEST_S3_BUCKET");
  options.pathStyle = true;
  if (auto region = env("AWS_REGION"); !region.empty()) options.region = region;
  return options;
}

bool versityConfigured() {
  return !env("LUXIR_TEST_S3_ENDPOINT").empty() && !env("LUXIR_TEST_S3_BUCKET").empty() &&
         !env("AWS_ACCESS_KEY_ID").empty() && !env("AWS_SECRET_ACCESS_KEY").empty();
}

LuxirConfig writerConfig(const std::filesystem::path& path, std::string prefix, bool s3, int64_t interval = 0) {
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path;
  config.bucket_sync.interval_ms = interval;
  config.bucket_sync.options = {{"bucket", "fixture"}, {"prefix", std::move(prefix)}};
  if (s3) {
    auto options = testS3Options();
    config.bucket_sync.options["bucket"] = options.bucket;
    config.bucket_sync.options["endpoint"] = options.endpoint;
    config.bucket_sync.options["region"] = options.region;
    config.bucket_sync.options["path-style"] = "true";
  }
  return config;
}

LuxirConfig readerConfig(const LuxirConfig& writer, bool s3) {
  LuxirConfig config;
  config.read_only = true;
  config.store.backend = s3 ? "s3" : "bucket_sync_ram";
  config.store.layers = {"cache"};
  config.store.options["cache"]["bytes"] = "32MiB";
  if (s3) config.store.options["s3"] = writer.bucket_sync.options;
  else config.store.options["bucket_sync_ram"]["prefix"] = writer.bucket_sync.options.at("prefix");
  return config;
}

bool inSync(LuxirNode& node) {
  return poll([&] { return node.getBucketSyncer()->status().state == "in sync"; });
}

std::vector<std::pair<std::string, std::string>> searchRows(LuxirNode& node) {
  auto req = localReq(node.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("text_w", "needle").fields({"id", "title_s"}).limit(-1);
  req->execute(-2);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  std::vector<std::pair<std::string, std::string>> rows;
  for (const auto& doc : req->getAllDocs()) {
    auto* id = find(doc, "id");
    auto* title = find(doc, "title_s");
    if (id && title) rows.emplace_back(std::get<std::string>(*id), std::get<std::string>(*title));
  }
  std::ranges::sort(rows);
  return rows;
}

bool add(LuxirNode& node, std::string id) {
  return CollectionHelper(node).index(flatdoc("id", id, "text_w", "needle thread", "title_s", "stored " + id),
                                      UpdateMessage::COMMIT).success;
}

int run(std::vector<std::string> args) {
  std::vector<char*> argv;
  for (auto& arg : args) argv.push_back(arg.data());
  auto level = spdlog::get_level();
  auto restore = scope_guard([&] { spdlog::set_level(level); });
  return luxir_main((int)argv.size(), argv.data(), addConfiguredPlugins);
}

std::vector<std::string> objects(ObjectStore& store, std::string_view prefix) {
  std::vector<std::string> result;
  std::optional<std::string> token;
  do {
    auto page = store.list(prefix, 0, token);
    for (auto& object : page.objects) result.push_back(std::move(object.key));
    token = std::move(page.next);
  } while (token);
  return result;
}

void clean(ObjectStore& store, std::string_view prefix) {
  try { for (const auto& object : objects(store, prefix)) store.remove(object); }
  catch (const std::exception& error) { ADD_FAILURE() << error.what(); }
}

class BucketSyncerTest : public testing::TestWithParam<bool> {};

TEST_P(BucketSyncerTest, ReaderTracksStoredFieldsAcrossMerge) {
  bool s3 = GetParam();
  if (s3 && !versityConfigured()) GTEST_SKIP() << "versitygw is unset";
  Temp dir;
  auto prefix = "luxir-sync-" + newUuid() + '/';
  auto config = writerConfig(dir.path, prefix, s3);
  auto ram = s3 ? nullptr : std::make_shared<RamObjectStore>();
  std::shared_ptr<ObjectStore> backend = ram;
  if (s3) backend = std::make_shared<S3ObjectStore>(testS3Options());
  fixtureReader = ram ? ram->client() : nullptr;
  auto cleanup = scope_guard([&] { clean(*backend, prefix); fixtureReader.reset(); });
  CleanupTime time;
  config.bucket_sync.retention_ms = 100;
  config.replication.pin_idle_timeout_ms = 3;
  std::atomic<bool> authorized = false;
  Signal::listen("bucketCleanupAuthorized", [&](void*, void*, void*) -> void* {
    authorized = true;
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("bucketCleanupAuthorized"); });
  LuxirNode writer(config, Mode::PULL, time.clock(), ram ? ram->client() : nullptr);
  ASSERT_TRUE(add(writer, "one"));
  ASSERT_TRUE(inSync(writer)) << writer.getBucketSyncer()->status().error;
  LuxirNode reader(readerConfig(config, s3), Mode::PULL);
  EXPECT_EQ(searchRows(writer), searchRows(reader));
  ASSERT_EQ(1u, searchRows(reader).size());
  auto old = reader.getCollection("main")->getShard()->getSnapshots().snapshot();
  auto tree = prefix + "t/t0/i/" + old->id.incarnation + '/';
  time.advance(3); // The first transfer pin can expire once the writer has moved on.
  ASSERT_TRUE(add(writer, "two"));
  ASSERT_TRUE(CollectionHelper(writer).indexAll({}, UpdateMessage::COMMIT, 1).success);
  ASSERT_TRUE(inSync(writer)) << writer.getBucketSyncer()->status().error;
  ASSERT_TRUE(poll([&] { return authorized.load(); }));
  time.advance(99);
  EXPECT_TRUE(backend->probe(tree + old->manifestName()));
  for (const auto& file : old->files) {
    auto observed = backend->getWhole(tree + file.name, file.size);
    ASSERT_TRUE(observed) << file.name;
    EXPECT_EQ(file.size, observed->bytes.size());
  }
  EXPECT_EQ(1u, searchRows(reader).size());
  time.advance(1);
  ASSERT_TRUE(poll([&] { return !backend->probe(tree + old->manifestName()); }));
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  EXPECT_EQ(searchRows(writer), searchRows(reader));
  EXPECT_EQ(2u, searchRows(reader).size());
  EXPECT_EQ(1u, reader.getCollection("main")->getReaderManager().getReader()->segments().size());
  std::pmr::monotonic_buffer_resource arena;
  api::StatsResponse stats;
  gatherStats(writer, {}, stats, arena);
  ASSERT_TRUE(stats.bucket_sync);
  EXPECT_EQ("in sync", stats.bucket_sync->state);
  EXPECT_EQ(stats.bucket_sync->local_generation, stats.bucket_sync->bucket_generation);
  EXPECT_NE(renderPrometheus(stats).find("luxir_bucket_sync"), std::string::npos);
  EXPECT_THROW(writer.attachCollection(CollectionId::of("main"), true), ReadOnlyError);
  auto current = writer.getCollection("main")->getShard()->getSnapshots().snapshot();
  for (const auto& file : old->files) {
    bool kept = std::ranges::any_of(current->files, [&](const auto& next) { return next.name == file.name; });
    EXPECT_TRUE(poll([&] {
      time.advance(100);
      return bool(backend->probe(tree + file.name)) == kept;
    })) << file.name;
  }
  ASSERT_TRUE(stats.bucket_cleanup);
  EXPECT_GT(stats.bucket_cleanup->keys_removed, 0u);
  EXPECT_NE(renderPrometheus(stats).find("luxir_bucket_cleanup_keys_removed_total"), std::string::npos);
  std::string json;
  ASSERT_TRUE(api::write_json(stats, json));
  EXPECT_NE(json.find("\"keys_removed\""), std::string::npos) << json;
}

INSTANTIATE_TEST_SUITE_P(Stores, BucketSyncerTest, testing::Values(false, true),
                         [](const auto& param) { return param.param ? "Versity" : "RAM"; });

TEST(BucketSyncerRecovery, SupersededAndRevokedPinTakesNewest) {
  Temp dir;
  auto ram = std::make_shared<RamObjectStore>();
  auto config = writerConfig(dir.path, "", false);
  config.bucket_sync.interval_ms = 400;
  bool pause = false;
  std::atomic<bool> paused = false;
  std::mutex mutex;
  std::set<std::string> completed;
  std::latch resume(1);
  Signal::listen("bucketFileUploaded", [&](void*, void* value, void*) -> void* {
    bool wait = false;
    {
      std::lock_guard lock(mutex);
      if (!pause) return nullptr;
      completed.insert(((FileDescriptor*)value)->name);
      if (completed.size() == 2) wait = !paused.exchange(true);
    }
    if (wait) resume.wait();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("bucketFileUploaded"); });
  LuxirNode writer(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
  auto unlock = scope_guard([&] { if (!resume.try_wait()) resume.count_down(); });
  ASSERT_TRUE(add(writer, "initial"));
  ASSERT_TRUE(inSync(writer));
  ram->takeRequests();
  {
    std::lock_guard lock(mutex);
    pause = true;
  }
  ASSERT_TRUE(add(writer, "old-a"));
  ASSERT_TRUE(add(writer, "old-b"));
  ASSERT_TRUE(add(writer, "old-c"));
  ASSERT_TRUE(poll([&] { return paused.load(); }));
  auto previous = writer.getBucketSyncer()->status().remote;
  ASSERT_TRUE(add(writer, "middle"));
  ASSERT_TRUE(add(writer, "new"));
  auto& snapshots = writer.getCollection("main")->getShard()->getSnapshots();
  ASSERT_TRUE(snapshots.testEvictOldest());
  while (snapshots.testEvictOldest()) {}
  std::set<std::string> proven;
  {
    std::lock_guard lock(mutex);
    pause = false;
    proven = completed;
  }
  resume.count_down();
  ASSERT_TRUE(poll([&] {
    auto state = writer.getBucketSyncer()->status();
    return state.state == "retrying" && state.error.find("snapshot pin expired") != std::string::npos;
  }));
  ASSERT_TRUE(inSync(writer)) << writer.getBucketSyncer()->status().error;
  ASSERT_GE(proven.size(), 2u);
  for (const auto& request : ram->takeRequests()) {
    if (request.operation != RamObjectStore::PUT) continue;
    auto name = request.key.substr(request.key.rfind('/') + 1);
    if (completed.contains(name)) {
      EXPECT_EQ(1u, proven.erase(name)) << name;
    }
  }
  EXPECT_TRUE(proven.empty());
  auto newest = writer.getBucketSyncer()->status().remote;
  EXPECT_GE(newest, previous + 3);
  for (const auto& key : objects(*ram, "t/")) {
    auto [generation, epoch] = Manifest::candidate(key.substr(key.rfind('/') + 1));
    if (generation > previous) {
      EXPECT_EQ(newest, generation);
    }
  }
}

TEST(BucketSyncerRecovery, AppliedControlWritesWithLostReplies) {
  Temp dir;
  auto ram = std::make_shared<RamObjectStore>();
  auto config = writerConfig(dir.path, "", false);
  std::mutex mutex;
  std::set<std::string> lost;
  Signal::listen("ramObjectAfterPut", [&](void*, void* value, void*) -> void* {
    auto& attempt = *(RamObjectStore::PutAttempt*)value;
    auto slash = attempt.key.rfind('/');
    auto name = slash == std::string_view::npos ? attempt.key : attempt.key.substr(slash + 1);
    std::string stage;
    if (name == "BUCKET_SYNC") stage = "reservation";
    else if (name == "CATALOG") stage = attempt.condition.version ? "activate" : "catalog";
    else if (name == "STATE") stage = attempt.condition.version ? "swap" : "initial state";
    else if (name.starts_with(Manifest::kPrefix)) stage = "manifest";
    else if (name.starts_with("s")) stage = "data";
    if (stage.empty()) return nullptr;
    std::lock_guard lock(mutex);
    return lost.insert(std::move(stage)).second ? &lost : nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("ramObjectAfterPut"); });
  fixtureReader = ram->client();
  auto cleanup = scope_guard([] { fixtureReader.reset(); });
  LuxirNode writer(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
  ASSERT_TRUE(add(writer, "lost"));
  ASSERT_TRUE(inSync(writer)) << writer.getBucketSyncer()->status().error;
  LuxirNode reader(readerConfig(config, false), Mode::PULL);
  EXPECT_EQ(searchRows(writer), searchRows(reader));
  ASSERT_EQ(1u, searchRows(reader).size());
  std::lock_guard lock(mutex);
  EXPECT_EQ((std::set<std::string>{"activate", "catalog", "data", "initial state", "manifest", "reservation", "swap"}), lost);
}

TEST(BucketSyncerRecovery, LateStateReplyAfterRestartDoesNotFenceItsOwnSwap) {
  Temp dir;
  auto ram = std::make_shared<RamObjectStore>();
  auto config = writerConfig(dir.path, "", false);
  auto writer = std::make_unique<LuxirNode>(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
  ASSERT_TRUE(add(*writer, "initial"));
  ASSERT_TRUE(inSync(*writer));
  std::string key, candidate, version;
  std::atomic<bool> captured = false;
  Signal::listen("ramObjectBeforePut", [&](void*, void* value, void*) -> void* {
    auto& attempt = *(RamObjectStore::PutAttempt*)value;
    if (!attempt.key.ends_with("/STATE")) return nullptr;
    if (!captured.load()) {
      key = attempt.key;
      candidate.assign((const char*)attempt.bytes.data(), attempt.bytes.size());
      version = *attempt.condition.version;
      captured = true;
    }
    return &captured; // The server has not applied this request yet.
  });
  auto unlisten = scope_guard([] { Signal::unlisten("ramObjectBeforePut"); Signal::unlisten("bucketStateBeforeSwap"); });
  ASSERT_TRUE(add(*writer, "late"));
  ASSERT_TRUE(poll([&] { return captured.load(); }));
  writer.reset();
  Signal::unlisten("ramObjectBeforePut");
  std::atomic<bool> replayed = false;
  Signal::listen("bucketStateBeforeSwap", [&](void*, void*, void*) -> void* {
    if (!replayed.exchange(true)) {
      auto late = ram->put(key, std::as_bytes(std::span(candidate)), ObjectStore::Condition::match(version));
      EXPECT_EQ(Outcome::APPLIED, late.outcome);
    }
    return nullptr;
  });
  writer = std::make_unique<LuxirNode>(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
  EXPECT_TRUE(inSync(*writer)) << writer->getBucketSyncer()->status().error;
  EXPECT_TRUE(replayed.load());
  writer.reset();
}

TEST(BucketSyncerRecovery, StaleCopyStopsAndOnlyOneCurrentCopyCanClaim) {
  Temp original, stale, twin;
  auto ram = std::make_shared<RamObjectStore>();
  auto config = writerConfig(original.path, "", false);
  auto writer = std::make_unique<LuxirNode>(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
  ASSERT_TRUE(add(*writer, "old"));
  ASSERT_TRUE(inSync(*writer));
  {
    std::latch durable(1), resume(1);
    Signal::listen("bucketStateIntent", [&](void*, void*, void*) -> void* {
      durable.count_down();
      resume.wait();
      return nullptr;
    });
    auto release = scope_guard([&] {
      if (!resume.try_wait()) resume.count_down();
      writer.reset();
      Signal::unlisten("bucketStateIntent");
    });
    ASSERT_TRUE(add(*writer, "next"));
    ASSERT_TRUE(poll([&] { return durable.try_wait(); }));
    std::filesystem::copy(original.path, stale.path, std::filesystem::copy_options::recursive);
    resume.count_down();
    ASSERT_TRUE(inSync(*writer));
  }
  writer = std::make_unique<LuxirNode>(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
  ASSERT_TRUE(add(*writer, "newest"));
  ASSERT_TRUE(inSync(*writer));
  auto tip = writer->getBucketSyncer()->status().remote;
  auto staleConfig = config;
  staleConfig.store.data_dir = stale.path;
  LuxirNode old(staleConfig, Mode::PULL, LuxirNode::Clock::now, ram->client());
  ASSERT_TRUE(poll([&] { return old.getBucketSyncer()->status().state == "stopped"; }));
  EXPECT_NE(old.getBucketSyncer()->status().error.find("differs"), std::string::npos);
  EXPECT_TRUE(add(old, "writes stay local"));
  EXPECT_EQ(tip, writer->getBucketSyncer()->status().remote);

  writer.reset();
  std::filesystem::copy(original.path, twin.path, std::filesystem::copy_options::recursive);
  auto twinConfig = config;
  twinConfig.store.data_dir = twin.path;
  std::latch ready(2), race(1);
  Signal::listen("bucketCatalogBeforeSwap", [&](void*, void*, void*) -> void* {
    ready.count_down();
    race.wait();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("bucketCatalogBeforeSwap"); });
  LuxirNode left(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
  LuxirNode right(twinConfig, Mode::PULL, LuxirNode::Clock::now, ram->client());
  auto release = scope_guard([&] { if (!race.try_wait()) race.count_down(); });
  ASSERT_TRUE(poll([&] { return ready.try_wait(); }));
  race.count_down();
  auto states = [&] {
    return std::pair(left.getBucketSyncer()->status().state, right.getBucketSyncer()->status().state);
  };
  ASSERT_TRUE(poll([&] {
    auto [a, b] = states();
    return (a == "in sync" && b == "stopped") || (a == "stopped" && b == "in sync");
  }));
}

TEST(BucketSyncerRecovery, RestoringOnlyTenantsCannotReplaceNewerBucketHistory) {
  Temp dir, backup, displaced;
  auto ram = std::make_shared<RamObjectStore>();
  auto config = writerConfig(dir.path, "", false);
  auto open = [&] { return std::make_unique<LuxirNode>(config, Mode::PULL, LuxirNode::Clock::now, ram->client()); };
  auto writer = open();
  ASSERT_TRUE(add(*writer, "old"));
  ASSERT_TRUE(inSync(*writer));
  writer.reset();
  std::filesystem::copy(dir.path / "t", backup.path, std::filesystem::copy_options::recursive);
  writer = open();
  ASSERT_TRUE(add(*writer, "new"));
  ASSERT_TRUE(inSync(*writer));
  writer->renameCollection(CollectionId::of("main"), CollectionId::of("renamed"));
  ASSERT_TRUE(inSync(*writer));
  auto generation = writer->getBucketSyncer()->status().remote;
  writer.reset();
  auto contents = [&] {
    std::map<std::string, std::string> result;
    for (const auto& key : objects(*ram, "")) result.emplace(key, ram->getWhole(key, 8 << 20)->bytes);
    return result;
  };
  auto saved = contents();
  std::filesystem::rename(dir.path / "t", displaced.path);
  std::filesystem::copy(backup.path, dir.path / "t", std::filesystem::copy_options::recursive);
  auto stopped = [&] {
    return poll([&] { return writer->getBucketSyncer()->status().state == "stopped"; });
  };
  writer = open();
  ASSERT_TRUE(stopped());
  EXPECT_NE(std::string::npos, writer->getBucketSyncer()->status().error.find("differs"));
  for (int i = 0; i < 3; ++i) ASSERT_TRUE(add(*writer, "after-restore-" + std::to_string(i)));
  EXPECT_GT(writer->getBucketSyncer()->status().local, generation);
  writer.reset();
  writer = open();
  ASSERT_TRUE(stopped());
  EXPECT_NE(std::string::npos, writer->getBucketSyncer()->status().error.find("differs"));
  EXPECT_EQ(saved, contents());
}

TEST(BucketSyncerRecovery, PullFromABucketReaderRestoresAWriter) {
  Temp original, restored;
  auto ram = std::make_shared<RamObjectStore>();
  fixtureReader = ram->client();
  auto cleanup = scope_guard([] { fixtureReader.reset(); });
  auto config = writerConfig(original.path, "old", false);
  {
    LuxirNode writer(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
    ASSERT_TRUE(add(writer, "kept"));
    ASSERT_TRUE(inSync(writer));
  }
  {
    LuxirNode reader(readerConfig(config, false), Mode::PULL);
    HttpServer server(reader, 1, 0);
    server.start();
    ASSERT_EQ(0, run({"luxir", "pull", "http://127.0.0.1:" + std::to_string(server.getPort()), restored.path}));
  }
  ASSERT_EQ(0, run({"luxir", "promote", restored.path}));
  auto old = objects(*ram, "old/");
  config.store.data_dir = restored.path;
  {
    LuxirNode same(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
    EXPECT_TRUE(poll([&] { return same.getBucketSyncer()->status().state == "stopped"; }));
    EXPECT_EQ(old, objects(*ram, "old/"));
  }
  config.bucket_sync.options["prefix"] = "new";
  LuxirNode writer(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
  ASSERT_TRUE(add(writer, "after"));
  ASSERT_TRUE(inSync(writer)) << writer.getBucketSyncer()->status().error;
  LuxirNode reader(readerConfig(config, false), Mode::PULL);
  EXPECT_EQ(2u, searchRows(reader).size());
  EXPECT_EQ(searchRows(writer), searchRows(reader));
}

TEST(BucketSyncerRecovery, FailedCreateReleasesTheCollectionName) {
  Temp dir;
  auto ram = std::make_shared<RamObjectStore>();
  LuxirNode writer(writerConfig(dir.path, "", false), Mode::PULL, LuxirNode::Clock::now, ram->client());
  Signal::listen("publishOpened", [](void*, void* value, void*) -> void* {
    if (*(std::string_view*)value == "CATALOG") throw FileIOException("catalog write failed");
    return nullptr;
  });
  EXPECT_THROW(writer.createCollection(CollectionId::of("failed")), FileIOException);
  Signal::unlisten("publishOpened");
  EXPECT_NO_THROW(writer.createCollection(CollectionId::of("main")));
  EXPECT_NO_THROW(writer.createCollection(CollectionId::of("second")));
}

class BucketCatalogTest : public testing::Test {
protected:
  Temp dir;
  std::shared_ptr<RamObjectStore> ram = std::make_shared<RamObjectStore>();
  LuxirConfig config = writerConfig(dir.path, "", false);
  LuxirNode::Now clock = LuxirNode::Clock::now;
  std::unique_ptr<LuxirNode> writer;

  void open() { writer = std::make_unique<LuxirNode>(config, Mode::PULL, clock, ram->client()); }
  bool index(std::string_view name, std::string_view id = "one") {
    return CollectionHelper(*writer, name).index(flatdoc("id", std::string(id), "text_w", "needle"), UpdateMessage::COMMIT).success;
  }
  std::shared_ptr<const CommitSnapshot> snapshot(std::string_view name) {
    return writer->getCollection(name)->getShard()->getSnapshots().snapshot();
  }
  TenantCatalog::Names names() {
    auto catalog = ram->getWhole("t/t0/CATALOG", 64 << 20);
    return catalog ? TenantCatalog::activeNames(TenantCatalog::decode(catalog->bytes)) : TenantCatalog::Names();
  }
};

class BucketCleanupFaults : public BucketCatalogTest, public testing::WithParamInterface<bool> {};

TEST_P(BucketCleanupFaults, UnknownAuthorizationStartsAFullWindowAfterResolution) {
  bool trees = GetParam();
  CleanupTime time;
  clock = time.clock();
  config.bucket_sync.retention_ms = 100;
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(inSync(*writer));
  auto id = snapshot("main")->id.incarnation;
  auto owner = trees ? std::string("t/t0/i/") : "t/t0/i/" + id + '/';
  auto control = trees ? std::string("t/t0/CATALOG") : owner + "STATE";
  auto orphan = owner + (trees ? "00000000001/" : "") + Manifest::name(1000, 1);
  writer.reset();
  ASSERT_EQ(Outcome::APPLIED, ram->put(orphan, {}, ObjectStore::Condition::createOnly()).outcome);

  std::atomic<bool> armed = false, lost = false, block = true, authorized = false;
  Signal::listen("bucketCleanupAuthorizing", [&](void*, void* path, void*) -> void* {
    if (*(std::string*)path == owner) armed = true;
    return nullptr;
  });
  Signal::listen("ramObjectAfterPut", [&](void*, void* value, void*) -> void* {
    auto& attempt = *(RamObjectStore::PutAttempt*)value;
    if (attempt.key == control && armed.load() && !lost.exchange(true)) return &lost;
    return nullptr;
  });
  Signal::listen("ramObjectBeforeWhole", [&](void*, void* key, void*) -> void* {
    return *(std::string_view*)key == control && lost.load() && block.load() ? &block : nullptr;
  });
  Signal::listen("bucketCleanupAuthorized", [&](void*, void* path, void*) -> void* {
    if (*(std::string_view*)path == owner) authorized = true;
    return nullptr;
  });
  auto disconnect = scope_guard([&] {
    writer.reset();
    for (auto signal : {"bucketCleanupAuthorizing", "ramObjectAfterPut", "ramObjectBeforeWhole", "bucketCleanupAuthorized"}) {
      Signal::unlisten(signal);
    }
  });

  open();
  ASSERT_TRUE(poll([&] { return lost.load() && writer->getBucketSyncer()->status().state == "retrying"; }));
  time.advance(5000);
  EXPECT_TRUE(ram->probe(orphan));
  EXPECT_FALSE(authorized.load());
  block = false;
  ASSERT_TRUE(poll([&] { return authorized.load(); }));
  time.advance(99);
  EXPECT_TRUE(ram->probe(orphan));
  time.advance(1);
  EXPECT_TRUE(poll([&] { return !ram->probe(orphan); }));
}
INSTANTIATE_TEST_SUITE_P(Owners, BucketCleanupFaults, testing::Bool(),
                         [](const auto& param) { return param.param ? "Catalog" : "State"; });

TEST_F(BucketCatalogTest, FailedSecondPageAndStalledDeleteLeavePublicationFree) {
  ram = std::make_shared<RamObjectStore>(0ms, 1);
  config.bucket_sync.retention_ms = 20;
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(inSync(*writer));
  auto tree = "t/t0/i/" + snapshot("main")->id.incarnation + '/';
  writer.reset();
  auto orphan = tree + Manifest::name(1, 999);
  auto unknown = tree + "notes";
  for (const auto& key : {orphan, unknown}) ASSERT_EQ(Outcome::APPLIED, ram->put(key, {}, ObjectStore::Condition::createOnly()).outcome);

  std::latch releaseList(1), releaseDelete(1);
  std::atomic<bool> listing = false, deleting = false;
  Signal::listen("ramObjectBeforeList", [&](void*, void* value, void*) -> void* {
    auto& attempt = *(RamObjectStore::ListAttempt*)value;
    if (attempt.cleanup && attempt.prefix == tree && attempt.token && !listing.exchange(true)) {
      releaseList.wait();
      return &listing;
    }
    return nullptr;
  });
  Signal::listen("ramObjectBeforeRemove", [&](void*, void* value, void*) -> void* {
    if (*(std::string_view*)value == orphan && !deleting.exchange(true)) {
      releaseDelete.wait();
      return &deleting;
    }
    return nullptr;
  });
  auto disconnect = scope_guard([&] {
    if (!releaseList.try_wait()) releaseList.count_down();
    if (!releaseDelete.try_wait()) releaseDelete.count_down();
    writer.reset();
    Signal::unlisten("ramObjectBeforeList");
    Signal::unlisten("ramObjectBeforeRemove");
  });

  open();
  ASSERT_TRUE(poll([&] { return listing.load(); }));
  ASSERT_TRUE(index("main", "beside list"));
  ASSERT_TRUE(inSync(*writer));
  EXPECT_TRUE(ram->probe(orphan));
  releaseList.count_down();
  ASSERT_TRUE(poll([&] { return deleting.load(); }));
  EXPECT_NE(std::string::npos, writer->getBucketSyncer()->cleanupStatus().error.find("listing fault"));
  ASSERT_TRUE(index("main", "beside delete"));
  ASSERT_TRUE(inSync(*writer));
  EXPECT_TRUE(ram->probe(orphan));
  releaseDelete.count_down();
  EXPECT_TRUE(poll([&] { return !ram->probe(orphan); }));
  EXPECT_NE(std::string::npos, writer->getBucketSyncer()->cleanupStatus().error.find("delete fault"));
  EXPECT_TRUE(ram->probe(unknown));
}

TEST_F(BucketCatalogTest, CleanupGoesOnWhilePublicationFailsAndPastARefusedDelete) {
  config.bucket_sync.retention_ms = 20;
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(inSync(*writer));
  auto tree = "t/t0/i/" + snapshot("main")->id.incarnation + '/';
  writer.reset();
  auto locked = tree + Manifest::name(1, 999), orphan = tree + Manifest::name(1, 998);
  for (const auto& key : {locked, orphan}) ASSERT_EQ(Outcome::APPLIED, ram->put(key, {}, ObjectStore::Condition::createOnly()).outcome);

  std::atomic<bool> full = true, refusing = true;
  std::atomic<int> refused = 0;
  Signal::listen("bucketFileUploading", [&](void*, void*, void*) -> void* {
    if (full.load()) throw std::runtime_error("bucket is full");
    return nullptr;
  });
  Signal::listen("ramObjectBeforeRemove", [&](void*, void* key, void*) -> void* {
    if (*(std::string_view*)key == locked && refusing.load()) {
      ++refused;
      throw ObjectStoreError(ObjectStoreError::Kind::CONFIGURATION, "object is locked");
    }
    return nullptr;
  });
  auto disconnect = scope_guard([&] {
    writer.reset();
    Signal::unlisten("bucketFileUploading");
    Signal::unlisten("ramObjectBeforeRemove");
  });
  auto local = config;
  local.bucket_sync.options.clear();
  writer = std::make_unique<LuxirNode>(local, Mode::PULL);
  ASSERT_TRUE(index("main", "pending"));
  writer.reset();
  open();
  EXPECT_TRUE(poll([&] { return !ram->probe(orphan); }));
  auto status = writer->getBucketSyncer()->status(CollectionId::of("main"));
  EXPECT_LT(status.remote, status.local);
  EXPECT_TRUE(poll([&] { return refused.load() >= 2; }));
  EXPECT_NE(std::string::npos, writer->getBucketSyncer()->cleanupStatus().error.find("locked"));
  refusing = false;
  EXPECT_TRUE(poll([&] { return !ram->probe(locked); }));
  full = false;
  EXPECT_TRUE(inSync(*writer));
}

class BucketCleanupTreeRace : public BucketCatalogTest, public testing::WithParamInterface<bool> {};

TEST_P(BucketCleanupTreeRace, NeverBoundTreeNeedsAFreshCatalogSwapAndADrainedReplica) {
  bool copyWins = GetParam();
  Temp backup;
  CleanupTime time;
  clock = time.clock();
  config.bucket_sync.retention_ms = 100;
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(inSync(*writer));

  auto* original = writer->getBucketSyncer();
  std::latch release(1), releaseSwap(1);
  std::atomic<bool> paused = false, authorizing = false, authorized = false;
  Signal::listen("bucketCleanupAuthorizing", [&](void* syncer, void* path, void*) -> void* {
    if (syncer == original && *(std::string*)path == "t/t0/i/") {
      authorizing = true;
      releaseSwap.wait();
    }
    return nullptr;
  });
  Signal::listen("bucketStateConfirmed", [&](void*, void* value, void*) -> void* {
    if (*(bool*)value && !paused.exchange(true)) release.wait();
    return nullptr;
  });
  Signal::listen("bucketCleanupAuthorized", [&](void*, void* path, void*) -> void* {
    if (*(std::string_view*)path == "t/t0/i/") authorized = true;
    return nullptr;
  });
  auto disconnect = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    if (!releaseSwap.try_wait()) releaseSwap.count_down();
    writer.reset();
    Signal::unlisten("bucketStateConfirmed");
    Signal::unlisten("bucketCleanupAuthorizing");
    Signal::unlisten("bucketCleanupAuthorized");
  });

  ASSERT_TRUE(index("unbound"));
  ASSERT_TRUE(poll([&] { return paused.load(); }));
  auto tree = "t/t0/i/" + snapshot("unbound")->id.incarnation + '/';
  auto version = ram->probe("t/t0/CATALOG")->version;
  auto keys = objects(*ram, tree);
  ASSERT_FALSE(keys.empty());
  ASSERT_FALSE(names().contains("unbound"));
  std::filesystem::copy(dir.path, backup.path, std::filesystem::copy_options::recursive);
  writer->deleteCollection("unbound");
  ASSERT_TRUE(inSync(*writer));
  EXPECT_EQ(version, ram->probe("t/t0/CATALOG")->version);
  EXPECT_FALSE(authorized.load());
  release.count_down();
  // A check that met the unfinished local delete comes back after a retention window.
  ASSERT_TRUE(poll([&] {
    if (authorizing) return true;
    time.advance(100);
    return false;
  }));
  if (!copyWins) {
    releaseSwap.count_down();
    ASSERT_TRUE(poll([&] { return authorized.load(); }));
  }
  auto clone = config;
  clone.store.data_dir = backup.path;
  LuxirNode copy(clone, Mode::PULL, clock, ram->client());
  if (copyWins) {
    ASSERT_TRUE(inSync(copy));
    EXPECT_TRUE(names().contains("unbound"));
    releaseSwap.count_down();
    ASSERT_TRUE(poll([&] { return writer->getBucketSyncer()->status().state == "stopped"; }));
    EXPECT_FALSE(authorized.load());
    time.advance(100);
    for (const auto& key : keys) EXPECT_TRUE(ram->probe(key));
  } else {
    ASSERT_TRUE(poll([&] { return copy.getBucketSyncer()->status().state == "stopped"; }));
    EXPECT_NE(version, ram->probe("t/t0/CATALOG")->version);
    EXPECT_FALSE(names().contains("unbound"));
    EXPECT_EQ(keys, objects(*ram, tree));
    time.advance(100);
    EXPECT_TRUE(poll([&] { return objects(*ram, tree).empty(); }));
  }
}
INSTANTIATE_TEST_SUITE_P(Owners, BucketCleanupTreeRace, testing::Bool(),
                         [](const auto& param) { return param.param ? "CopyWins" : "OriginalWins"; });

TEST_F(BucketCatalogTest, SourceFileReturnsAcrossTheMergeGap) {
  auto local = config;
  local.bucket_sync.options.clear();
  writer = std::make_unique<LuxirNode>(local, Mode::PULL);
  {
    CollectionHelper helper(*writer);
    SchemaBuilder schema;
    auto& source = schema.storedResource(Postings::SOURCE_RESOURCE);
    source.min_file_bytes = 0;
    source.max_files = 100;
    schema.set(helper.collection());
    ASSERT_TRUE(index("main", "p"));
    ASSERT_TRUE(index("main", "q"));
  }
  writer.reset();

  CleanupTime time;
  clock = time.clock();
  config.bucket_sync.retention_ms = 100;
  open();
  ASSERT_TRUE(inSync(*writer));
  CollectionHelper helper(*writer);
  auto iw = helper.getIndexWriter();
  auto tip = snapshot("main");
  auto tree = "t/t0/i/" + tip->id.incarnation + '/';
  auto file = std::ranges::find_if(tip->files, [](const auto& descriptor) { return isSourceDataFile(descriptor.name); });
  ASSERT_NE(file, tip->files.end());
  auto contains = [&](const CommitSnapshot& snap) {
    return std::ranges::any_of(snap.files, [&](const auto& candidate) { return candidate.name == file->name; });
  };

  std::atomic<bool> diff = false, authorized = false;
  std::latch release(1);
  Signal::listen("mergeLiveDocsDiff", [&](void*, void*, void*) -> void* {
    if (!diff.exchange(true)) release.wait();
    return nullptr;
  });
  Signal::listen("bucketCleanupAuthorized", [&](void*, void* path, void*) -> void* {
    if (*(std::string_view*)path == tree) authorized = true;
    return nullptr;
  });
  auto merge = std::async(std::launch::async, [&] { iw->mergeSegments(); });
  auto disconnect = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    if (merge.valid()) merge.wait();
    writer->getBucketSyncer()->stop();
    Signal::unlisten("mergeLiveDocsDiff");
    Signal::unlisten("bucketCleanupAuthorized");
  });
  ASSERT_TRUE(poll([&] { return diff.load(); }));
  auto sentinel = tree + Manifest::name(1000, 1);
  ASSERT_EQ(Outcome::APPLIED, ram->put(sentinel, {}, ObjectStore::Condition::createOnly()).outcome);
  ASSERT_TRUE(helper.deleteById("p", UpdateMessage::COMMIT).success);
  EXPECT_FALSE(contains(*snapshot("main")));
  EXPECT_TRUE(iw->dir.openSource(file->name));
  ASSERT_TRUE(inSync(*writer));
  ASSERT_TRUE(poll([&] { return authorized.load(); }));
  ASSERT_TRUE(poll([&] {
    time.advance(100);
    return !ram->probe(sentinel);
  }));
  EXPECT_TRUE(ram->probe(tree + file->name));

  release.count_down();
  merge.get();
  ASSERT_TRUE(inSync(*writer));
  EXPECT_TRUE(contains(*snapshot("main")));
  EXPECT_TRUE(ram->probe(tree + file->name));
}

class BucketCleanupFileRace : public BucketCatalogTest, public testing::WithParamInterface<bool> {};

TEST_P(BucketCleanupFileRace, AbandonedFilesRequireTheWinningState) {
  bool copyWins = GetParam();
  Temp backup;
  CleanupTime time;
  clock = time.clock();
  config.bucket_sync.retention_ms = 100;
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(inSync(*writer));
  auto base = snapshot("main");
  auto tree = "t/t0/i/" + base->id.incarnation + '/';

  auto* original = writer->getBucketSyncer();
  std::latch release(1), releaseSwap(1);
  std::atomic<bool> paused = false, authorized = false, armed = false, swapping = false;
  Signal::listen("bucketStateBeforeSwap", [&](void* syncer, void*, void*) -> void* {
    if (copyWins && syncer == original && armed.load() && !swapping.exchange(true)) releaseSwap.wait();
    return nullptr;
  });
  Signal::listen("bucketManifest", [&](void*, void*, void*) -> void* {
    if (!paused.exchange(true)) release.wait();
    return nullptr;
  });
  Signal::listen("bucketCleanupAuthorized", [&](void*, void* path, void*) -> void* {
    if (*(std::string_view*)path == tree) authorized = true;
    return nullptr;
  });
  auto disconnect = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    if (!releaseSwap.try_wait()) releaseSwap.count_down();
    writer.reset();
    Signal::unlisten("bucketStateBeforeSwap");
    Signal::unlisten("bucketManifest");
    Signal::unlisten("bucketCleanupAuthorized");
  });
  ASSERT_TRUE(index("main", "retired"));
  ASSERT_TRUE(poll([&] { return paused.load(); }));
  auto staged = snapshot("main");
  auto stagedFile = std::ranges::find_if(staged->files, [&](const auto& file) {
    return Manifest::segmentDataFile(file.name) && std::ranges::none_of(base->files, [&](const auto& f) { return f.name == file.name; });
  });
  ASSERT_NE(staged->files.end(), stagedFile);
  auto abandoned = tree + stagedFile->name;
  ASSERT_TRUE(ram->probe(abandoned));
  std::filesystem::copy(dir.path, backup.path, std::filesystem::copy_options::recursive);
  CollectionHelper helper(*writer);
  ASSERT_TRUE(helper.deleteById("retired", UpdateMessage::COMMIT).success);
  auto& registry = writer->getCollection("main")->getShard()->getSnapshots();
  while (registry.testEvictOldest()) {}
  ASSERT_FALSE(registry.dir.openSource(stagedFile->name));
  armed = true;
  release.count_down();
  if (copyWins) {
    ASSERT_TRUE(poll([&] { return swapping.load(); }));
  } else {
    ASSERT_TRUE(inSync(*writer));
    ASSERT_TRUE(poll([&] { return authorized.load(); }));
  }
  auto clone = config;
  clone.store.data_dir = backup.path;
  LuxirNode copy(clone, Mode::PULL, clock, ram->client());
  if (copyWins) {
    ASSERT_TRUE(inSync(copy));
    auto current = copy.getCollection("main")->getShard()->getSnapshots().snapshot();
    EXPECT_TRUE(std::ranges::any_of(current->files, [&](const auto& file) { return file.name == stagedFile->name; }));
    releaseSwap.count_down();
    ASSERT_TRUE(poll([&] { return writer->getBucketSyncer()->status().state == "stopped"; }));
    time.advance(100);
    EXPECT_TRUE(ram->probe(abandoned));
  } else {
    ASSERT_TRUE(poll([&] { return copy.getBucketSyncer()->status().state == "stopped"; }));
    EXPECT_NE(copy.getBucketSyncer()->status().error.find("STATE differs"), std::string::npos);
    EXPECT_TRUE(ram->probe(abandoned));
    time.advance(100);
    EXPECT_TRUE(poll([&] { return !ram->probe(abandoned); }));
  }
}
INSTANTIATE_TEST_SUITE_P(Owners, BucketCleanupFileRace, testing::Bool(),
                         [](const auto& param) { return param.param ? "CopyWins" : "OriginalWins"; });

TEST_F(BucketCatalogTest, TwinsReplayAnInheritedCatalogIntentThenOnlyOneClaims) {
  Temp twin;
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(index("other"));
  ASSERT_TRUE(inSync(*writer));
  std::string inherited;
  std::atomic<bool> saved = false;
  Signal::listen("bucketCatalogIntent", [&](void*, void* value, void*) -> void* {
    inherited = TenantCatalog::decode(*(std::string*)value).op;
    saved = true;
    return nullptr;
  });
  Signal::listen("ramObjectBeforePut", [&](void*, void* value, void*) -> void* {
    auto& attempt = *(RamObjectStore::PutAttempt*)value;
    return attempt.key == "t/t0/CATALOG" ? &saved : nullptr;
  });
  auto cleanSignals = scope_guard([&] {
    writer.reset();
    Signal::unlisten("bucketCatalogIntent");
    Signal::unlisten("ramObjectBeforePut");
  });
  writer->swapCollections(CollectionId::of("main"), CollectionId::of("other"));
  ASSERT_TRUE(poll([&] { return saved.load(); }));
  writer.reset();
  Signal::unlisten("bucketCatalogIntent");
  Signal::unlisten("ramObjectBeforePut");
  auto clone = config;
  clone.store.data_dir = twin.path;
  std::filesystem::copy(dir.path, twin.path, std::filesystem::copy_options::recursive);

  std::latch racing(2), release(1);
  Signal::listen("bucketCatalogBeforeSwap", [&](void*, void* value, void*) -> void* {
    if (TenantCatalog::decode(*(std::string*)value).op != inherited) {
      racing.count_down();
      release.wait();
    }
    return nullptr;
  });
  auto unlisten = scope_guard([&] { Signal::unlisten("bucketCatalogBeforeSwap"); });
  open();
  LuxirNode other(clone, Mode::PULL, LuxirNode::Clock::now, ram->client());
  auto finish = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    writer.reset();
  });
  ASSERT_TRUE(poll([&] { return racing.try_wait(); }));
  release.count_down();
  ASSERT_TRUE(poll([&] {
    auto a = writer->getBucketSyncer()->status().state;
    auto b = other.getBucketSyncer()->status().state;
    return (a == "in sync" && b == "stopped") || (a == "stopped" && b == "in sync");
  }));
  EXPECT_EQ(2u, names().size());
  auto& winner = writer->getBucketSyncer()->status().state == "in sync" ? *writer : other;
  for (auto name : {"main", "other"}) {
    EXPECT_EQ(winner.getCollection(name)->getShard()->getSnapshots().snapshot()->id.incarnation, names().at(name));
  }
}

TEST_F(BucketCatalogTest, CommitBesideRenameWakesABusyReplicaByIncarnation) {
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(inSync(*writer));
  auto incarnation = snapshot("main")->id.incarnation;
  writer.reset();

  std::atomic<bool> claimed = false;
  std::latch release(1);
  Signal::listen("bucketClaimed", [&](void*, void*, void*) -> void* {
    if (!claimed.exchange(true)) release.wait();
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    writer.reset();
    Signal::unlisten("bucketClaimed");
  });
  open();
  ASSERT_TRUE(poll([&] { return claimed.load(); }));
  {
    auto guard = writer->collections().catalog().transition();
    writer->renameCollection(CollectionId::of("main"), CollectionId::of("renamed"));
    ASSERT_TRUE(index("renamed", "after rename"));
  }
  auto tip = snapshot("renamed")->id.index_gen;
  ASSERT_TRUE(poll([&] { return names() == TenantCatalog::Names{{"renamed", incarnation}}; }));
  release.count_down();
  ASSERT_TRUE(inSync(*writer));
  EXPECT_EQ(tip, writer->getBucketSyncer()->status(CollectionId::of("renamed")).remote);
}

TEST_F(BucketCatalogTest, ReplayedTipStartsANewPublishInterval) {
  config.bucket_sync.interval_ms = 500;
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(inSync(*writer));
  std::atomic<unsigned> intents = 0, confirmations = 0;
  std::atomic<bool> lose = true;
  std::atomic<std::chrono::steady_clock::duration::rep> confirmedAt = 0;
  std::latch release(1);
  std::string tip = snapshot("main")->manifestName();
  Signal::listen("bucketStateIntent", [&](void*, void* value, void*) -> void* {
    auto& next = ((IncarnationState::Value*)value)->tip;
    if (std::exchange(tip, next) == next) return nullptr; // Authorizes cleanup.
    if (intents.fetch_add(1) == 0) release.wait();
    else {
      auto confirmed = std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(confirmedAt.load()));
      EXPECT_GE(std::chrono::steady_clock::now() - confirmed, 500ms);
    }
    return nullptr;
  });
  Signal::listen("ramObjectBeforePut", [&](void*, void* value, void*) -> void* {
    auto& attempt = *(RamObjectStore::PutAttempt*)value;
    return intents.load() && attempt.key.ends_with("/STATE") && lose.exchange(false) ? &lose : nullptr;
  });
  Signal::listen("bucketStateConfirmed", [&](void*, void* value, void*) -> void* {
    if (*(bool*)value && confirmations.fetch_add(1) == 0) {
      confirmedAt = std::chrono::steady_clock::now().time_since_epoch().count();
    }
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    writer.reset();
    Signal::unlisten("bucketStateIntent");
    Signal::unlisten("ramObjectBeforePut");
    Signal::unlisten("bucketStateConfirmed");
  });
  ASSERT_TRUE(index("main", "two"));
  ASSERT_TRUE(poll([&] { return intents.load() == 1; }));
  ASSERT_TRUE(index("main", "three"));
  release.count_down();
  ASSERT_TRUE(inSync(*writer));
  EXPECT_EQ(2u, confirmations.load());
  EXPECT_FALSE(lose.load());
}

TEST_F(BucketCatalogTest, RemovingAReplicaBeforeItReportsReadyDoesNotRescheduleIt) {
  open();
  std::atomic<bool> confirmed = false, ready = false;
  std::latch release(1);
  Signal::listen("bucketStateConfirmed", [&](void*, void* value, void*) -> void* {
    if (*(bool*)value && !confirmed.exchange(true)) release.wait();
    return nullptr;
  });
  Signal::listen("bucketReplicaReady", [&](void*, void*, void*) -> void* {
    ready = true;
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    writer.reset();
    Signal::unlisten("bucketStateConfirmed");
    Signal::unlisten("bucketReplicaReady");
  });
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(poll([&] { return confirmed.load(); }));
  writer->deleteCollection("main");
  ASSERT_TRUE(inSync(*writer)); // The tenant has removed the replica from its scheduler.
  release.count_down();
  writer.reset();
  EXPECT_FALSE(ready.load());
  EXPECT_TRUE(names().empty());
}

TEST_F(BucketCatalogTest, SmallCollectionsPublishWhileMultipartFileLanesAreStalled) {
  auto local = config;
  local.bucket_sync.options.clear();
  local.index.merge_factor = 100;
  writer = std::make_unique<LuxirNode>(local, Mode::PULL);
  {
    CollectionHelper bulk(*writer, "bulk");
    std::string payload(9 << 20, ' ');
    uint32_t state = 314159;
    for (auto& c : payload) {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      c = (char)(' ' + state % 95);
    }
    for (int i = 0; i < 8; ++i) {
      ASSERT_TRUE(bulk.index(flatdoc("id", std::to_string(i), "body_t", payload), UpdateMessage::COMMIT).success);
    }
  }
  ASSERT_GE(std::ranges::count_if(snapshot("bulk")->files, [](const auto& f) { return f.size > (8 << 20); }), 8);
  writer->deleteCollection("main");
  writer.reset();

  std::atomic<int> stalled = 0;
  std::latch release(1);
  Signal::listen("bucketFileUploading", [&](void*, void* value, void*) -> void* {
    if (((FileDescriptor*)value)->size > (8 << 20)) {
      ++stalled;
      release.wait();
    }
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    release.count_down();
    writer.reset();
    Signal::unlisten("bucketFileUploading");
  });
  open();
  ASSERT_TRUE(poll([&] { return stalled.load() >= 7; }));
  for (int i = 0; i < 12; ++i) ASSERT_TRUE(index("small_" + std::to_string(i)));
  ASSERT_TRUE(poll([&] { return names().size() == 12 && !names().contains("bulk"); }));
}

TEST_F(BucketCatalogTest, SwapProjectsTheReadyIncarnationOnlyOnce) {
  open();
  ASSERT_TRUE(index("a"));
  ASSERT_TRUE(inSync(*writer));
  auto a = snapshot("a")->id.incarnation;
  std::latch release(1);
  std::atomic<bool> blocked = false;
  Signal::listen("bucketFileUploading", [&](void*, void*, void*) -> void* {
    if (!blocked.exchange(true)) release.wait();
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    writer.reset();
    Signal::unlisten("bucketFileUploading");
  });
  ASSERT_TRUE(index("b"));
  auto b = snapshot("b")->id.incarnation;
  ASSERT_TRUE(poll([&] { return blocked.load(); }));
  writer->swapCollections(CollectionId::of("a"), CollectionId::of("b"));
  ASSERT_TRUE(poll([&] { return names() == TenantCatalog::Names{{"b", a}}; }));
  release.count_down();
  ASSERT_TRUE(inSync(*writer));
  EXPECT_EQ((TenantCatalog::Names{{"a", b}, {"b", a}}), names());

  std::pmr::monotonic_buffer_resource arena;
  api::StatsResponse stats;
  api::StatsRequest request;
  request.collections = true;
  gatherStats(*writer, request, stats, arena);
  ASSERT_EQ(2u, stats.collections.size());
  EXPECT_TRUE(stats.collections[0].bucket_sync);
  EXPECT_NE(std::string::npos, renderPrometheus(stats).find("tenant=\"t0\",collection=\"a\""));
}

TEST_F(BucketCatalogTest, CommitsDoNotTouchTheCatalog) {
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(index("other"));
  ASSERT_TRUE(inSync(*writer));
  ram->takeRequests();
  ASSERT_TRUE(index("main", "two"));
  ASSERT_TRUE(inSync(*writer));
  auto requests = ram->takeRequests();
  auto touches = [&](std::string_view name) {
    return std::ranges::any_of(requests, [&](const auto& request) { return request.key.ends_with(name); });
  };
  EXPECT_TRUE(touches("/STATE"));
  EXPECT_FALSE(touches("/CATALOG"));
  EXPECT_FALSE(touches(snapshot("other")->id.incarnation + "/STATE"));
}

TEST_F(BucketCatalogTest, PendingRemovalResolvesBeforeTheRecreatedName) {
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(inSync(*writer));
  auto old = names();
  std::latch release(1);
  std::mutex mutex;
  std::vector<TenantCatalog::Names> applied;
  std::atomic<bool> removing = false;
  Signal::listen("bucketCatalogIntent", [&](void*, void* data, void*) -> void* {
    if (TenantCatalog::decode(*(std::string*)data).entries.empty() && !removing.exchange(true)) release.wait();
    return nullptr;
  });
  Signal::listen("ramObjectAfterPut", [&](void*, void* value, void*) -> void* {
    auto& attempt = *(RamObjectStore::PutAttempt*)value;
    if (attempt.key == "t/t0/CATALOG") {
      std::lock_guard lock(mutex);
      applied.push_back(TenantCatalog::activeNames(TenantCatalog::decode(
          std::string_view((const char*)attempt.bytes.data(), attempt.bytes.size()))));
    }
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    writer.reset();
    Signal::unlisten("bucketCatalogIntent");
    Signal::unlisten("ramObjectAfterPut");
  });
  writer->deleteCollection("main");
  ASSERT_TRUE(poll([&] { return removing.load(); }));
  ASSERT_TRUE(index("main"));
  auto replacement = snapshot("main")->id.incarnation;
  EXPECT_EQ(old, names());
  release.count_down();
  ASSERT_TRUE(inSync(*writer));
  EXPECT_EQ((TenantCatalog::Names{{"main", replacement}}), names());
  std::lock_guard lock(mutex);
  ASSERT_GE(applied.size(), 2u);
  EXPECT_TRUE(applied.front().empty());
  EXPECT_EQ(names(), applied.back());
}

TEST_F(BucketCatalogTest, DeletingAfterStateAppliedDoesNotRecreateTheDirectory) {
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(inSync(*writer));
  auto path = dir.path / "t/t0/i" / snapshot("main")->id.incarnation;
  std::latch release(1);
  std::atomic<bool> applied = false;
  Signal::listen("bucketStateApplied", [&](void*, void* value, void*) -> void* {
    if (*(bool*)value && !applied.exchange(true)) release.wait();
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    writer.reset();
    Signal::unlisten("bucketStateApplied");
  });
  ASSERT_TRUE(index("main", "two"));
  ASSERT_TRUE(poll([&] { return applied.load(); }));
  writer->deleteCollection("main");
  EXPECT_FALSE(std::filesystem::exists(path));
  release.count_down();
  ASSERT_TRUE(inSync(*writer));
  EXPECT_TRUE(names().empty());
  EXPECT_FALSE(std::filesystem::exists(path));
}

TEST_F(BucketCatalogTest, MissingTenantJournalCannotClaimAnOccupiedCatalog) {
  open();
  ASSERT_TRUE(index("main"));
  CollectionId independent("other", "docs");
  auto indexOther = [&](std::string_view id) {
    return CollectionHelper(*writer, independent).index(flatdoc("id", std::string(id)), UpdateMessage::COMMIT).success;
  };
  ASSERT_TRUE(indexOther("before"));
  ASSERT_TRUE(inSync(*writer));
  writer.reset();
  auto original = ram->getWhole("t/t0/CATALOG", 64 << 20);
  int removed = 0;
  for (const auto& file : std::filesystem::directory_iterator(dir.path / "t/t0")) {
    if (file.path().filename().string().starts_with("bucket-sync-")) removed += std::filesystem::remove(file.path());
  }
  ASSERT_EQ(1, removed);
  open();
  ASSERT_TRUE(poll([&] { return writer->getBucketSyncer()->status().state == "stopped"; }));
  ASSERT_TRUE(indexOther("after"));
  EXPECT_TRUE(poll([&] { return writer->getBucketSyncer()->status(independent).state == "in sync"; }));
  EXPECT_EQ(original->bytes, ram->getWhole("t/t0/CATALOG", 64 << 20)->bytes);
}

TEST_F(BucketCatalogTest, MissingReplicaJournalCannotClaimAnOccupiedState) {
  open();
  ASSERT_TRUE(index("main"));
  ASSERT_TRUE(inSync(*writer));
  auto relative = "t/t0/i/" + snapshot("main")->id.incarnation;
  writer.reset();
  auto original = ram->getWhole(relative + "/STATE", 64 << 20);
  int removed = 0;
  for (const auto& file : std::filesystem::directory_iterator(dir.path / relative)) {
    if (file.path().filename().string().starts_with("bucket-sync-")) removed += std::filesystem::remove(file.path());
  }
  ASSERT_EQ(1, removed);
  open();
  ASSERT_TRUE(poll([&] { return writer->getBucketSyncer()->status().state == "stopped"; }));
  EXPECT_EQ(original->bytes, ram->getWhole(relative + "/STATE", 64 << 20)->bytes);
  EXPECT_EQ(names().at("main"), relative.substr(relative.rfind('/') + 1));
}

TEST_F(BucketCatalogTest, RecoveryHoldFollowsRenamesSwapsAndRepeatedRecovery) {
  config.store.retention_ms = 60'000;
  config.bucket_sync.retention_ms = 20;
  open();
  ASSERT_TRUE(index("other"));
  ASSERT_TRUE(index("main"));
  auto oldTip = snapshot("main");
  ASSERT_TRUE(index("main", "two"));
  auto latest = snapshot("main");
  ASSERT_TRUE(inSync(*writer));
  auto oldBinding = names();
  auto corrupt = [&](const CommitSnapshot& commit) {
    std::filesystem::resize_file(dir.path / "t/t0/i" / commit.id.incarnation / commit.manifestName(), 1);
  };
  writer.reset();
  ASSERT_TRUE(std::filesystem::exists(dir.path / "t/t0/i" / oldTip->id.incarnation / oldTip->manifestName()));
  corrupt(*latest);
  open();
  ASSERT_TRUE(poll([&] { return writer->getBucketSyncer()->status().state == "stopped"; }));
  auto state = writer->getBucketSyncer()->status(CollectionId::of("main"));
  EXPECT_NE(std::string::npos, state.error.find("recovered at generation " + std::to_string(oldTip->id.index_gen)));
  EXPECT_NE(std::string::npos, state.error.find("BUCKET_SYNC_HOLD"));
  EXPECT_EQ(oldBinding, names());

  ASSERT_TRUE(index("main", "local only"));
  auto firstRecovery = snapshot("main");
  writer.reset();
  corrupt(*firstRecovery);
  open();
  ASSERT_TRUE(poll([&] { return writer->getBucketSyncer()->status().state == "stopped"; }));
  auto held = snapshot("main")->id.incarnation;
  EXPECT_NE(firstRecovery->id.incarnation, held);
  writer->renameCollection(CollectionId::of("main"), CollectionId::of("renamed"));
  ASSERT_TRUE(poll([&] { return names().contains("renamed"); }));
  EXPECT_EQ(oldBinding.at("main"), names().at("renamed"));
  writer->swapCollections(CollectionId::of("renamed"), CollectionId::of("other"));
  ASSERT_TRUE(poll([&] { return names().at("other") == oldBinding.at("main"); }));
  EXPECT_EQ(oldBinding.at("other"), names().at("renamed"));
  auto predecessor = "t/t0/i/" + oldBinding.at("main") + '/';
  EXPECT_TRUE(ram->probe(predecessor + "STATE"));
  ASSERT_TRUE(std::filesystem::remove(dir.path / "t/t0/i" / held / "BUCKET_SYNC_HOLD"));
  ASSERT_TRUE(inSync(*writer));
  EXPECT_EQ(held, names().at("other"));
  EXPECT_TRUE(ram->probe(predecessor + "STATE")); // Locally retiring incarnations still count.
  writer.reset();
  config.store.retention_ms = 0;
  open();
  ASSERT_TRUE(inSync(*writer));
  EXPECT_TRUE(poll([&] { return objects(*ram, predecessor).empty(); }));
  EXPECT_TRUE(ram->probe("t/t0/i/" + oldBinding.at("other") + "/STATE"));
}

TEST_F(BucketCatalogTest, CatalogProgressesWhileFourFileUploadsStall) {
  auto local = config;
  local.bucket_sync.options.clear();
  local.index.merge_factor = 100;
  writer = std::make_unique<LuxirNode>(local, Mode::PULL);
  ASSERT_TRUE(index("main"));
  for (int i = 0; i < 5; ++i) ASSERT_TRUE(index("busy", std::to_string(i)));
  auto busy = "/" + snapshot("busy")->id.incarnation + "/s";
  auto main = snapshot("main")->id.incarnation;
  writer.reset();

  std::latch release(1), waiting(4);
  std::atomic<unsigned> blocked = 0;
  Signal::listen("ramObjectBeforePut", [&](void*, void* data, void*) -> void* {
    auto& attempt = *(RamObjectStore::PutAttempt*)data;
    if (attempt.key.find(busy) != std::string_view::npos && blocked.fetch_add(1) < 4) {
      waiting.count_down();
      release.wait();
    }
    return nullptr;
  });
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    writer.reset();
    Signal::unlisten("ramObjectBeforePut");
  });
  open();
  ASSERT_TRUE(poll([&] { return waiting.try_wait(); }));
  ASSERT_TRUE(poll([&] { return names() == TenantCatalog::Names{{"main", main}}; }));
  writer->renameCollection(CollectionId::of("main"), CollectionId::of("renamed"));
  ASSERT_TRUE(poll([&] { return names() == TenantCatalog::Names{{"renamed", main}}; }));
  release.count_down();
  ASSERT_TRUE(inSync(*writer));
}

TEST(BucketSyncerRecovery, NodeShutdownDrainsCurrentWriterCommit) {
  Temp dir;
  auto ram = std::make_shared<RamObjectStore>();
  auto config = writerConfig(dir.path, "", false);
  std::latch resume(1);
  std::atomic<bool> committing = false, done = false, closing = false;
  auto writer = std::make_unique<LuxirNode>(config, Mode::PULL, LuxirNode::Clock::now, ram->client());
  ASSERT_TRUE(add(*writer, "initial"));
  ASSERT_TRUE(inSync(*writer));
  ASSERT_TRUE(CollectionHelper(*writer).index(flatdoc("id", "late", "text_w", "needle")).success);
  auto collection = writer->getCollection("main");
  std::weak_ptr<Collection> lifetime = collection;
  auto index = collection->getShard()->getIndexWriter();
  collection.reset();
  Signal::listen("commitDataSync", [&](void*, void*, void*) -> void* {
    committing = true;
    resume.wait();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("commitDataSync"); });
  std::future<void> closed;
  auto release = scope_guard([&] {
    if (!resume.try_wait()) resume.count_down();
    if (closed.valid()) closed.wait();
  });
  index->commit([&] { done = true; }, UpdateMessage::COMMIT);
  index.reset();
  ASSERT_TRUE(poll([&] { return committing.load(); }));
  closed = std::async(std::launch::async, [&] {
    closing = true;
    writer.reset();
  });
  ASSERT_TRUE(poll([&] { return closing.load(); }));
  resume.count_down();
  closed.get();
  EXPECT_TRUE(done);
  EXPECT_TRUE(lifetime.expired());
}

#if defined(__linux__)
TEST(BucketSyncCrashWorker, RunToCheckpoint) {
  auto hook = env("LUXIR_BUCKET_CRASH_HOOK");
  if (hook.empty()) GTEST_SKIP() << "subprocess worker";
  bool sweep = hook == "bucketCleanupStateRemoved";
  bool remove = hook == "bucketCatalogRemoval" || sweep;
  std::atomic<bool> armed = false;
  std::string_view signal = hook;
  if (remove && !sweep) signal = "bucketCatalogIntent";
  if (hook == "bucketInitialStateMissingJournal") signal = "bucketInitialState";
  Signal::listen(signal, [&](void*, void* value, void*) -> void* {
    if (remove && !armed.load()) return nullptr;
    if (remove && !sweep && !TenantCatalog::decode(*(std::string*)value).entries.empty()) return nullptr;
    if (hook == "bucketStateIntent" && ((IncarnationState::Value*)value)->tip.empty()) return nullptr;
    if ((hook == "bucketStateApplied" || hook == "bucketStateConfirmed") && !*(bool*)value) return nullptr;
    std::_Exit(71);
  });
  auto config = writerConfig(env("LUXIR_BUCKET_CRASH_PATH"), env("LUXIR_BUCKET_CRASH_PREFIX"), true);
  if (sweep) config.bucket_sync.retention_ms = 20;
  LuxirNode writer(config, Mode::PULL);
  ASSERT_TRUE(inSync(writer));
  if (remove) {
    armed = true;
    writer.deleteCollection("main");
    ASSERT_TRUE(inSync(writer));
    if (sweep) {
      EXPECT_TRUE(poll([&] { return writer.getBucketSyncer()->cleanupStatus().removed > 1; }));
    }
  }
}

TEST(BucketSyncerRecovery, VersityRestartsFromDurableCheckpoints) {
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
  auto backend = std::make_shared<S3ObjectStore>(testS3Options());
  std::string program = "/proc/self/exe";
  std::string filter = "--gtest_filter=BucketSyncCrashWorker.RunToCheckpoint";
  for (auto hook : {"bucketReservationIntent", "bucketReserved", "bucketCatalogReserved", "bucketInitialState",
                    "bucketClaimed", "bucketFileUploaded", "bucketManifest", "bucketStateIntent",
                    "bucketStateApplied", "bucketStateConfirmed", "bucketActivated",
                    "bucketCatalogIntent", "bucketCatalogApplied", "bucketCatalogConfirmed", "bucketCatalogClaimed",
                    "bucketCatalogRemoval", "bucketInitialStateMissingJournal", "bucketCleanupStateRemoved"}) {
    SCOPED_TRACE(hook);
    Temp dir;
    auto prefix = "luxir-sync-crash-" + newUuid() + '/';
    auto cleanup = scope_guard([&] { clean(*backend, prefix); });
    auto configured = writerConfig(dir.path, prefix, true);
    {
      auto local = configured;
      local.bucket_sync.options.clear();
      LuxirNode writer(local, Mode::PULL);
      ASSERT_TRUE(add(writer, "survives"));
    }
    bool sweeping = std::string_view(hook) == "bucketCleanupStateRemoved";
    bool removing = std::string_view(hook) == "bucketCatalogRemoval" || sweeping;
    std::string removedTree;
    if (removing) {
      LuxirNode seed(configured, Mode::PULL);
      ASSERT_TRUE(inSync(seed));
      auto tip = seed.getCollection("main")->getShard()->getSnapshots().snapshot();
      removedTree = prefix + "t/t0/i/" + tip->id.incarnation + '/';
    }
    std::vector<std::string> vars;
    for (char** value = environ; *value; ++value) vars.emplace_back(*value);
    vars.push_back("LUXIR_BUCKET_CRASH_HOOK=" + std::string(hook));
    vars.push_back("LUXIR_BUCKET_CRASH_PATH=" + dir.path.string());
    vars.push_back("LUXIR_BUCKET_CRASH_PREFIX=" + prefix);
    std::vector<char*> environment;
    for (auto& value : vars) environment.push_back(value.data());
    environment.push_back(nullptr);
    std::array args{program.data(), filter.data(), (char*)nullptr};
    pid_t child;
    ASSERT_EQ(0, posix_spawn(&child, program.c_str(), nullptr, nullptr, args.data(), environment.data()));
    int status = 0;
    bool exited = poll([&] { return waitpid(child, &status, WNOHANG) == child; });
    if (!exited) {
      kill(child, SIGKILL);
      waitpid(child, &status, 0);
    }
    ASSERT_TRUE(exited);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(71, WEXITSTATUS(status));
    if (std::string_view(hook) == "bucketInitialStateMissingJournal") {
      auto incarnations = std::filesystem::directory_iterator(dir.path / "t/t0/i");
      ASSERT_NE(incarnations, std::filesystem::directory_iterator());
      auto path = incarnations->path();
      auto key = prefix + "t/t0/i/" + path.filename().string() + "/STATE";
      auto observed = backend->getWhole(key, 1 << 20);
      ASSERT_TRUE(observed);
      EXPECT_EQ(0u, IncarnationState::decode({observed->bytes, observed->version}).value.epoch);
      int removed = 0;
      for (const auto& file : std::filesystem::directory_iterator(path)) {
        if (file.path().filename().string().starts_with("bucket-sync-")) removed += std::filesystem::remove(file.path());
      }
      ASSERT_EQ(1, removed);
      LuxirNode writer(configured, Mode::PULL);
      ASSERT_TRUE(poll([&] { return writer.getBucketSyncer()->status().state == "stopped"; }));
      EXPECT_NE(std::string::npos, writer.getBucketSyncer()->status().error.find("STATE differs"));
      EXPECT_EQ(observed->bytes, backend->getWhole(key, 1 << 20)->bytes);
      continue;
    }
    if (sweeping) {
      EXPECT_FALSE(backend->probe(removedTree + "STATE"));
      EXPECT_FALSE(objects(*backend, removedTree).empty());
    }
    if (removing) configured.bucket_sync.retention_ms = 20;
    auto readConfig = readerConfig(configured, true);
    std::unique_ptr<LuxirNode> reader;
    if (std::string_view(hook) == "bucketReservationIntent") {
      EXPECT_TRUE(objects(*backend, prefix).empty());
    } else {
      reader = std::make_unique<LuxirNode>(readConfig, Mode::PULL);
      if (reader->collections().get(CollectionId::of("main"))) {
        EXPECT_EQ(1u, searchRows(*reader).size());
      }
    }
    LuxirNode writer(configured, Mode::PULL);
    ASSERT_TRUE(inSync(writer)) << writer.getBucketSyncer()->status().error;
    if (reader) reader->collections().refreshSharedStorage(reader->getControlExecutor()).get();
    else reader = std::make_unique<LuxirNode>(readConfig, Mode::PULL);
    if (removing) {
      EXPECT_TRUE(reader->collections().entries().empty());
      auto catalog = backend->getWhole(prefix + "t/t0/CATALOG", 64 << 20);
      ASSERT_TRUE(catalog);
      EXPECT_TRUE(TenantCatalog::decode(catalog->bytes).entries.empty());
      EXPECT_TRUE(poll([&] { return objects(*backend, removedTree).empty(); }));
      continue;
    }
    EXPECT_EQ(searchRows(writer), searchRows(*reader));
    EXPECT_EQ(1u, searchRows(*reader).size());
  }
}
#endif

} // namespace
} // namespace luxir::test
