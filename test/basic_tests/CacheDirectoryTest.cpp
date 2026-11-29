// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <future>
#include <barrier>
#include "luxir/store/cache/CacheDirectory.h"
#include "luxir/store/StorageAllocationAccount.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/VerifiedDirectory.h"
#include "test/CollectionHelper.h"
#include "test/BenchmarkReadIndex.h"
#include "test/ReadSources.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {
constexpr uint64_t CHUNK = 4096;

cache::CacheOptions options(uint64_t budget = 4ULL << 20) {
  cache::CacheOptions result;
  result.chunkBytes = CHUNK;
  result.capacityBytes = budget;
  result.reclaimReserveBytes = 0;
  return result;
}

void put(Directory& dir, std::string_view name, std::string_view bytes) {
  auto file = dir.createFile(name);
  OutputStream out(file.get()); out.writeBytes(bytes); out.close(); dir.finishFile(*file);
}

bool waitFor(auto&& predicate) {
  auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

class Sources final : public DelegatingDirectory {
public:
  std::map<std::string, std::shared_ptr<ReadSource>, std::less<>> sources;
  explicit Sources(std::shared_ptr<Directory> dir) : DelegatingDirectory(std::move(dir)) {}
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions opts = {}) override {
    auto source = delegate->openSource(name, opts);
    auto it = sources.find(name);
    return it != sources.end() && source && it->second->identity() == source->identity() ? it->second : source;
  }
};

struct Fixture {
  std::shared_ptr<RAMDir> ram = std::make_shared<RAMDir>();
  std::shared_ptr<StorageMemory> node = std::make_shared<StorageMemory>();
  std::shared_ptr<StorageMemory> tenant = node->child("tenant");
  std::shared_ptr<StorageMemory> incarnation = tenant->child("incarnation");
  std::shared_ptr<CacheStorage> cache;
  std::shared_ptr<Sources> sources = std::make_shared<Sources>(ram);
  CacheDirectory dir;
  explicit Fixture(uint64_t budget = 4ULL << 20)
      : cache(std::make_shared<CacheStorage>(options(budget), node)), dir(sources, cache, incarnation) {}
};

TEST(CacheDirectoryTest, ReservationsAreBoundedNonReclaimingAndRollBackTheHierarchy) {
  int reclaimed = 0;
  auto node = std::make_shared<StorageMemory>(128, nullptr, [&] { ++reclaimed; return true; });
  auto tenant = std::make_shared<StorageMemory>(64, node);
  auto incarnation = tenant->child("old");
  StorageAllocationAccount account(incarnation);
  ASSERT_TRUE(account.tryReserve(64));
  EXPECT_FALSE(account.tryReserve(1));
  EXPECT_FALSE(account.tryReserve(UINT64_MAX));
  EXPECT_EQ(64u, node->bytes()); EXPECT_EQ(64u, tenant->bytes()); EXPECT_EQ(64u, incarnation->bytes());
  account.release(64);
  std::vector<std::jthread> threads;
  for (int i = 0; i < 8; ++i) threads.emplace_back([&] {
    for (int j = 0; j < 1000; ++j) if (account.tryReserve(17)) account.release(17);
  });
  threads.clear();
  EXPECT_EQ(0u, node->bytes()); EXPECT_EQ(0u, incarnation->bytes()); EXPECT_EQ(0, reclaimed);
}

TEST(CacheDirectoryTest, FilesChargeTheirIncarnationOnceAndKeepItAfterUnlink) {
  auto node = std::make_shared<StorageMemory>();
  auto ram = std::make_shared<RAMDir>(node->child("source"));
  put(*ram, "f", std::string(3 * CHUNK, 'x'));
  auto sourceBytes = node->bytes();
  auto tenant = node->child("tenant"), incarnation = tenant->child("old");
  {
    auto cache = std::make_shared<CacheStorage>(options(), node);
    CacheDirectory dir(ram, cache, incarnation);
    auto before = node->bytes();
    auto a = dir.openFile("f");
    auto fileBytes = incarnation->bytes();
    auto b = dir.openFile("f");
    EXPECT_EQ(fileBytes, incarnation->bytes());
    EXPECT_EQ(sourceBytes + cache->engine()->stats().chargedBytes, node->bytes());
    EXPECT_GT(node->bytes(), before);
    ReadScope reads(ReadRole::REQUEST, {});
    auto av = reads.pin(ReadPart::wholeFile(*a, PartKind::COLUMN).whole());
    auto bv = reads.pin(ReadPart::wholeFile(*b, PartKind::COLUMN).whole());
    EXPECT_EQ(av.data(), bv.data());
    ASSERT_TRUE(dir.deleteFile("f"));
    EXPECT_EQ(std::string(3 * CHUNK, 'x'), std::string_view(av));
    EXPECT_EQ(incarnation->bytes(), tenant->bytes());
    EXPECT_EQ(sourceBytes + cache->engine()->stats().chargedBytes, node->bytes());
  }
  EXPECT_EQ(0u, incarnation->bytes()); EXPECT_EQ(0u, node->bytes());
}

TEST(CacheDirectoryTest, VerifiedOpensUseTheHeldSourceOnRAMAndPread) {
  std::string path = "/tmp/luxir-cache-directory-XXXXXX";
  ASSERT_NE(nullptr, ::mkdtemp(path.data()));
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  for (std::shared_ptr<Directory> source : {std::shared_ptr<Directory>(std::make_shared<RAMDir>()),
                                          std::shared_ptr<Directory>(std::make_shared<FSDirectory>(path))}) {
    auto cache = std::make_shared<CacheStorage>(options(), std::make_shared<StorageMemory>());
    CacheDirectory dir(source, cache);
    EXPECT_FALSE(dir.readAll("missing"));
    put(dir, "empty", ""); EXPECT_EQ("", *dir.readAll("empty"));
    auto file = dir.createFile("held");
    OutputStream out(file.get()); out.writeBytes("original"); out.close(); dir.finishFile(*file);
    auto descriptor = file->descriptor();
    FileVerification verification;
    verification.open(dir, std::span(&descriptor, 1), true, {}); verification.run();
    EXPECT_EQ(0u, cache->engine()->stats().fetches); // Checksum streaming does not fill the cache.
    VerifiedDirectory verified(dir, verification);
    dir.deleteFile("held"); put(dir, "held", "replaced");
    auto held = verified.openFile("held");
    EXPECT_FALSE(ReadAdvice::isDirect(*held));
    ReadScope scope(ReadRole::OPERATION, {});
    EXPECT_EQ("original", std::string_view(scope.pin(ReadPart::wholeFile(*held, PartKind::CONTROL).whole())));
    EXPECT_EQ("replaced", *dir.readAll("held"));
  }
}

TEST(CacheDirectoryTest, ConcurrentOverlapJoinsARealDelayedFillAndProtectsSlack) {
  Fixture f;
  std::string bytes(3 * CHUNK + 7, 'x');
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (char)(i % 127);
  put(*f.ram, "f", bytes);
  auto counted = std::make_shared<CountingReadSource>(f.ram->openSource("f"));
  auto delayed = std::make_shared<DelayingReadSource>(counted, ReadDelay{.latency = 1ms, .concurrency = 2});
  auto gate = std::make_shared<GatedReadSource>(delayed);
  f.sources->sources["f"] = gate;
  auto file = f.dir.openFile("f");
  auto part = ReadPart::wholeFile(*file, PartKind::DOCS);
  ReadScope a(ReadRole::REQUEST, {}), b(ReadRole::REQUEST, {});
  auto first = std::async(std::launch::async, [&] { return a.pin(part.subrange(CHUNK - 4, 6)); });
  auto drain = scope_guard([&] { gate->setEnqueueLimit(0); for (auto t : gate->pending()) gate->complete(t); });
  ASSERT_TRUE(waitFor([&] { return !gate->pending().empty(); }));
  auto second = std::async(std::launch::async, [&] { return b.pin(part.subrange(CHUNK - 2, 4)); });
  EXPECT_TRUE(waitFor([&] { return f.cache->engine()->stats().joins != 0; }));
  for (auto ticket : gate->pending()) gate->complete(ticket);
  auto av = first.get(), bv = second.get();
  EXPECT_EQ(av.data() + 2, bv.data()); EXPECT_EQ(1u, counted->snapshot().ops);
  f.cache->engine()->reclaim(8 * CHUNK, true);
  EXPECT_EQ(0, std::memcmp(av.data(), bytes.data() + CHUNK - 4, 6 + kReadViewSlack));
}

TEST(CacheDirectoryTest, AdjacentRetirementRepeatedAdoptionAndLargePartsKeepTheirViews) {
  Fixture f;
  std::string bytes(1ULL << 20, 'q');
  put(*f.ram, "f", bytes);
  auto file = f.dir.openFile("f"); auto part = ReadPart::wholeFile(*file, PartKind::DOCS);
  { ReadScope warm(ReadRole::OPERATION, {}); EXPECT_EQ(bytes, std::string_view(warm.pin(part.whole()))); }
  ReadScope keep(ReadRole::REQUEST, {});
  ReadView view;
  auto tail = keep.pin(part.subrange(bytes.size() - 8, 8));
  auto adopt = [&] {
    ReadRound round(keep); auto slot = round.require(part.subrange(CHUNK - 4, 2));
    round.submit(); round.wait(); ASSERT_TRUE(round.ok(slot)); view = round.view(slot); round.adopt();
  };
  adopt(); adopt();
  auto bookkeeping = f.cache->engine()->stats().engineBytes;
  for (int i = 0; i < 100; ++i) adopt();
  EXPECT_EQ(bookkeeping, f.cache->engine()->stats().engineBytes);
  EXPECT_GT(f.cache->engine()->reclaim(bytes.size(), true), 0u);
  EXPECT_EQ(0, std::memcmp(view.data(), bytes.data() + CHUNK - 4, 2 + kReadViewSlack));
  EXPECT_EQ("qqqqqqqq", std::string_view(tail));
  EXPECT_EQ(f.node->bytes(), f.cache->engine()->stats().chargedBytes);
}

TEST(CacheDirectoryTest, SourceFailureRetriesButExpiryIsTerminalAndMappedWithIdentity) {
  Fixture f;
  put(*f.ram, "f", std::string(4 * CHUNK, 'x'));
  auto gate = std::make_shared<GatedReadSource>(f.ram->openSource("f")); f.sources->sources["f"] = gate;
  auto file = f.dir.openFile("f"); auto part = ReadPart::wholeFile(*file, PartKind::DOCS);
  ReadScope scope(ReadRole::REQUEST, {});
  auto drain = scope_guard([&] { gate->setEnqueueLimit(0); for (auto t : gate->pending()) gate->complete(t); });
  for (int error : {EIO, 0, ESTALE}) {
    ReadRound round(scope);
    auto slot = round.require(part.subrange(error == ESTALE ? 2 * CHUNK : 0, 1));
    round.submit(); ASSERT_TRUE(waitFor([&] { return !gate->pending().empty(); }));
    for (auto ticket : gate->pending()) gate->complete(ticket, error ? readSourceError(gate->identity(), error) : nullptr);
    round.wait();
    if (!error) { ASSERT_TRUE(round.ok(slot)); round.adopt(); continue; }
    ASSERT_FALSE(round.ok(slot));
    if (error == EIO) { EXPECT_THROW(std::rethrow_exception(round.error(slot)), std::system_error); }
    else {
      try { std::rethrow_exception(round.error(slot)); }
      catch (const StorageReadExpiredError& expired) {
        EXPECT_EQ(ErrorKind::UNAVAILABLE, expired.kind); EXPECT_EQ("storage_read_expired", expired.code);
        EXPECT_EQ(gate->identity(), expired.identity()); EXPECT_EQ(ESTALE, expired.sourceError().value());
        EXPECT_THROW(std::rethrow_exception(expired.cause()), ReadExpiredError);
      }
    }
  }
  EXPECT_EQ('x', scope.pin(part.subrange(0, 1))[0]);
  EXPECT_THROW(scope.pin(part.subrange(3 * CHUNK, 1)), StorageReadExpiredError);
  EXPECT_TRUE(gate->pending().empty());
  EXPECT_EQ(0u, f.cache->engine()->stats().loadingBytes);
}

TEST(CacheDirectoryTest, AllPinnedExhaustionMapsFieldsAndRollsBackAccounting) {
  Fixture f;
  put(*f.ram, "f", std::string(8ULL << 20, 'x'));
  auto file = f.dir.openFile("f"); auto part = ReadPart::wholeFile(*file, PartKind::COLUMN);
  {
    ReadScope scope(ReadRole::REQUEST, {});
    auto kept = scope.pin(part.subrange(0, (2ULL << 20) - kReadViewSlack));
    EXPECT_THROW(scope.pin(part.whole()), CacheMemoryLimitError);
    try { scope.pin(part.subrange(2ULL << 20, (2ULL << 20) - kReadViewSlack)); FAIL(); }
    catch (const CacheMemoryLimitError& full) {
      EXPECT_EQ(ErrorKind::RESOURCE_EXHAUSTED, full.kind); EXPECT_EQ("cache_memory_limit", full.code);
      EXPECT_EQ(4ULL << 20, full.details().budget()); EXPECT_GT(full.details().needed(), 0u);
      EXPECT_TRUE(full.details().scanned()); EXPECT_GT(full.details().pinnedObserved(), 0u);
      EXPECT_THROW(std::rethrow_exception(full.cause()), cache::CacheFullError);
    }
    EXPECT_EQ('x', kept.front()); EXPECT_EQ('x', kept.back());
    EXPECT_EQ(0u, f.cache->engine()->stats().loadingBytes);
    EXPECT_EQ(f.node->bytes(), f.cache->engine()->stats().chargedBytes);
    EXPECT_LE(f.node->bytes(), 4ULL << 20);
  }
  f.cache->engine()->reclaim(8ULL << 20, true);
  ReadScope retry(ReadRole::REQUEST, {});
  EXPECT_EQ('x', retry.pin(part.subrange(2ULL << 20, (2ULL << 20) - kReadViewSlack))[0]);
}

TEST(CacheDirectoryTest, QueriesStayCorrectWhileMoreThanTheBudgetCyclesThroughTheCache) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "one", "text_w", "needle thread"));
  helper.index(flatdoc("id", "two", "text_w", "needle cache"));
  helper.commit();
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot(); snapshot.openCores.clear();
  auto source = std::make_shared<Sources>(std::shared_ptr<Directory>(&writer->dir, [](Directory*) {}));
  put(*source, "churn", std::string(8ULL << 20, 'x'));
  source->sources["churn"] = std::make_shared<DelayingReadSource>(source->openSource("churn"), ReadDelay{.latency = 10us});
  auto node = std::make_shared<StorageMemory>();
  auto cache = std::make_shared<CacheStorage>(options(), node);
  CacheDirectory dir(source, cache, node->child("tenant")->child("incarnation"));
  auto reader = std::make_shared<IndexReader>(dir, snapshot);
  auto file = dir.openFile("churn");
  std::barrier start(2);
  std::atomic<bool> finished = false;
  auto worker = std::async(std::launch::async, [&] {
    auto done = scope_guard([&] { finished = true; });
    start.arrive_and_wait();
    for (uint64_t offset = 0; offset < file->size(); offset += 64 * CHUNK) {
      ReadScope scope(ReadRole::OPERATION, {});
      auto view = scope.pin(ReadPart(*file, offset, 64 * CHUNK - kReadViewSlack, PartKind::COLUMN).whole());
      EXPECT_EQ('x', view.front()); EXPECT_EQ('x', view.back());
    }
  });
  start.arrive_and_wait();
  for (int i = 0; i < 100 || !finished; ++i) {
    auto req = localReq(helper.getSearchEngine());
    req->topDocs("q").matchQuery("text_w", "needle").withStats();
    req->execute(reader); ASSERT_TRUE(req->ok()) << req->errorMsg();
    ASSERT_EQ(2, req->responses[0]->proto.ops.at("q")->docList()->found.value());
  }
  worker.get();
  EXPECT_GT(cache->engine()->stats().discardedChunks, 0u);
  EXPECT_TRUE(waitFor([&] { return node->bytes() == cache->engine()->stats().chargedBytes; }));
  EXPECT_LE(node->bytes(), 4ULL << 20);
}
TEST(CacheDirectoryTest, SourceThrottlingRetriesInsideTheSharedFetch) {
  Fixture f;
  put(*f.ram, "f", std::string(4 * CHUNK, 'x'));
  auto source = std::make_shared<DelayingReadSource>(f.ram->openSource("f"),
      ReadDelay{.latency = 1ms, .throttleEvery = 2});
  f.sources->sources["f"] = source;
  auto file = f.dir.openFile("f"); auto part = ReadPart::wholeFile(*file, PartKind::DOCS);
  ReadScope scope(ReadRole::REQUEST, {});
  EXPECT_EQ('x', scope.pin(part.subrange(0, 1))[0]);
  EXPECT_EQ('x', scope.pin(part.subrange(2 * CHUNK, 1))[0]);
  EXPECT_EQ(1u, f.cache->engine()->stats().fetchRetries);
}

TEST(CacheDirectoryTest, NodeRefusalAtConstructionIsAnAPIResourceError) {
  int reclaimed = 0;
  auto node = std::make_shared<StorageMemory>(1, nullptr, [&] { ++reclaimed; return true; });
  EXPECT_THROW(CacheStorage(options(), node), CacheMemoryLimitError);
  EXPECT_EQ(0u, node->bytes()); EXPECT_EQ(0, reclaimed);
}

TEST(CacheDirectoryTest, BenchmarkModesReopenAndWarmTheSameSnapshotWithoutReusingCores) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "one", "text_w", "needle"), UpdateMessage::COMMIT);
  auto writer = helper.getIndexWriter();
  auto original = writer->snapshots.readers.getReader();
  for (auto mode : {"ram", "mmap", "cache-ram", "cache-fs"}) {
    BenchmarkReadIndex reads(*writer, mode);
    auto reader = reads.reader();
    EXPECT_NE(original->segments()[0].segmentCoreShared(), reader->segments()[0].segmentCoreShared());
    EXPECT_EQ(!std::string_view(mode).starts_with("cache-"),
        ReadAdvice::isDirect(*reader->segments()[0].segmentCoreShared()->getFile(0)));
    auto req = localReq(helper.getSearchEngine());
    req->topDocs("q").matchQuery("text_w", "needle").withStats();
    req->execute(reader); ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(1, req->responses[0]->proto.ops.at("q")->docList()->found.value());
    EXPECT_TRUE(reads.stayedWarm());
  }
}

} // namespace
