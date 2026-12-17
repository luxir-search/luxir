// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/luxir_main.h"
#include "luxir/server/BucketSyncer.h"
#include "luxir/server/HttpServer.h"
#include "luxir/server/Prometheus.h"
#include "luxir/server/Stats.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/StorageRegistry.h"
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
  LuxirNode writer(config, Mode::PULL, LuxirNode::Clock::now, ram ? ram->client() : nullptr);
  ASSERT_TRUE(add(writer, "one"));
  ASSERT_TRUE(inSync(writer)) << writer.getBucketSyncer()->status().error;
  LuxirNode reader(readerConfig(config, s3), Mode::PULL);
  EXPECT_EQ(searchRows(writer), searchRows(reader));
  ASSERT_EQ(1u, searchRows(reader).size());
  ASSERT_TRUE(add(writer, "two"));
  ASSERT_TRUE(CollectionHelper(writer).indexAll({}, UpdateMessage::COMMIT, false, 1).success);
  ASSERT_TRUE(inSync(writer)) << writer.getBucketSyncer()->status().error;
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
  EXPECT_THROW(writer.createCollection(CollectionId::of("second")), ApiError);
  EXPECT_THROW(writer.renameCollection(CollectionId::of("main"), CollectionId::of("to")), ReadOnlyError);
  EXPECT_THROW(writer.deleteCollection("main"), ReadOnlyError);
  EXPECT_THROW(writer.attachCollection(CollectionId::of("main"), true), ReadOnlyError);
  if (s3) {
    std::cout << "Bucket sync keys after merge\n";
    for (auto& key : objects(*backend, prefix)) std::cout << key.substr(prefix.size()) << '\n';
  }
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
  EXPECT_NE(old.getBucketSyncer()->status().error.find("STATE differs"), std::string::npos);
  EXPECT_TRUE(add(old, "writes stay local"));
  EXPECT_EQ(tip, writer->getBucketSyncer()->status().remote);

  writer.reset();
  std::filesystem::copy(original.path, twin.path, std::filesystem::copy_options::recursive);
  auto twinConfig = config;
  twinConfig.store.data_dir = twin.path;
  std::latch ready(2), race(1);
  Signal::listen("bucketStateBeforeSwap", [&](void*, void*, void*) -> void* {
    ready.count_down();
    race.wait();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("bucketStateBeforeSwap"); });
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
  EXPECT_NE(std::string::npos, writer->getBucketSyncer()->status().error.find("STATE differs"));
  for (int i = 0; i < 3; ++i) ASSERT_TRUE(add(*writer, "after-restore-" + std::to_string(i)));
  EXPECT_GT(writer->getBucketSyncer()->status().local, generation);
  writer.reset();
  writer = open();
  ASSERT_TRUE(stopped());
  EXPECT_NE(std::string::npos, writer->getBucketSyncer()->status().error.find("STATE differs"));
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
  EXPECT_THROW(writer.createCollection(CollectionId::of("second")), ApiError);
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
  Signal::listen(hook, [&](void*, void* value, void*) -> void* {
    if (hook == "bucketStateIntent" && ((IncarnationState::Value*)value)->tip.empty()) return nullptr;
    if ((hook == "bucketStateApplied" || hook == "bucketStateConfirmed") && !*(bool*)value) return nullptr;
    std::_Exit(71);
  });
  LuxirNode writer(writerConfig(env("LUXIR_BUCKET_CRASH_PATH"), env("LUXIR_BUCKET_CRASH_PREFIX"), true), Mode::PULL);
  ASSERT_TRUE(inSync(writer));
}

TEST(BucketSyncerRecovery, VersityRestartsFromDurableCheckpoints) {
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
  auto backend = std::make_shared<S3ObjectStore>(testS3Options());
  std::string program = "/proc/self/exe";
  std::string filter = "--gtest_filter=BucketSyncCrashWorker.RunToCheckpoint";
  for (auto hook : {"bucketReservationIntent", "bucketReserved", "bucketCatalogReserved", "bucketInitialState",
                    "bucketClaimed", "bucketFileUploaded", "bucketManifest", "bucketStateIntent",
                    "bucketStateApplied", "bucketStateConfirmed", "bucketActivated"}) {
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
    EXPECT_EQ(searchRows(writer), searchRows(*reader));
    EXPECT_EQ(1u, searchRows(*reader).size());
  }
}
#endif

} // namespace
} // namespace luxir::test
