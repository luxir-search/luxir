// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <future>
#include <barrier>
#include <fstream>
#include <semaphore>
#include "luxir/store/FSReadHandle.h"
#include "luxir/store/cache/CacheDirectory.h"
#include "luxir/store/StorageAllocationAccount.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/VerifiedDirectory.h"
#include "test/CollectionHelper.h"
#include "test/BenchmarkReadIndex.h"
#include "test/ReadSources.h"
#include "test/CacheTestUtils.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {
const uint64_t CHUNK = minCacheChunk();

cache::CacheOptions options(uint64_t budget = 4ULL << 20) {
  cache::CacheOptions result;
  result.headroom = false;
  result.chunkBytes = CHUNK;
  result.capacityBytes = budget;
  result.reclaimReserveBytes = 0;
  return result;
}

void put(Directory& dir, std::string_view name, std::string_view bytes) {
  auto file = dir.createFile(name);
  OutputStream out(file.get()); out.writeBytes(bytes); out.close(); dir.finishFile(*file);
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
  explicit Fixture(uint64_t budget = 4ULL << 20) : Fixture(options(budget)) {}
  explicit Fixture(const cache::CacheOptions& settings)
      : cache(std::make_shared<CacheStorage>(settings, node)), dir(sources, cache, incarnation) {}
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
  ASSERT_TRUE(waitForCache([&] { return !gate->pending().empty(); }));
  auto second = std::async(std::launch::async, [&] { return b.pin(part.subrange(CHUNK - 2, 4)); });
  EXPECT_TRUE(waitForCache([&] { return f.cache->engine()->stats().joins != 0; }));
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
    round.submit(); ASSERT_TRUE(waitForCache([&] { return !gate->pending().empty(); }));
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
  EXPECT_TRUE(waitForCache([&] { return node->bytes() == cache->engine()->stats().chargedBytes; }));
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

TEST(CacheDirectoryTest, ASourceGapOrTheKnobMergesScatteredAsksIntoOneRead) {
  class GapSource final : public ReadSource {
    std::shared_ptr<ReadSource> inner;
    uint64_t gap;
  public:
    GapSource(std::shared_ptr<ReadSource> inner, uint64_t gap) : inner(std::move(inner)), gap(gap) {}
    uint64_t size() const override { return inner->size(); }
    const ReadIdentity& identity() const override { return inner->identity(); }
    Shape shape() const override { auto shape = inner->shape(); shape.gapBytes = gap; return shape; }
    void read(std::span<const ReadOp> ops, ReadDone done) noexcept override { inner->read(ops, std::move(done)); }
  };
  // Source gap, knob, ops for eight asks on every other chunk. A set knob wins, even under a chunk.
  for (auto [gap, knob, ops] : {std::tuple{0ul, 0ul, 8ul}, {CHUNK, 0ul, 1ul}, {0ul, CHUNK, 1ul}, {4 * CHUNK, CHUNK / 2, 8ul}}) {
    auto settings = options();
    settings.mergeGapBytes = knob;
    Fixture f(settings);
    put(*f.ram, "f", std::string(16 * CHUNK, 'x'));
    auto counted = std::make_shared<CountingReadSource>(f.ram->openSource("f"));
    f.sources->sources["f"] = std::make_shared<GapSource>(counted, gap);
    auto file = f.dir.openFile("f"); auto part = ReadPart::wholeFile(*file, PartKind::DOCS);
    ReadScope scope(ReadRole::REQUEST, {});
    ReadRound round(scope);
    for (uint64_t i = 0; i < 8; ++i) round.require(part.subrange(i * 2 * CHUNK, 1));
    round.submit(); round.wait();
    for (size_t i = 0; i < 8; ++i) { ASSERT_TRUE(round.ok(i)) << i; EXPECT_EQ('x', round.view(i)[0]); }
    EXPECT_EQ(ops, counted->snapshot().ops) << gap << " " << knob;
    EXPECT_EQ(ops == 1 ? 7 * CHUNK : 0, f.cache->engine()->stats().gapBytes);
  }
}

TEST(CacheDirectoryTest, ManyColdFilesOnPreadQueueOnTheReadPoolWithoutRefusals) {
  std::string path = "/tmp/luxir-cache-pool-XXXXXX";
  ASSERT_NE(nullptr, ::mkdtemp(path.data()));
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  const int files = 64, ranges = 4;
  const uint64_t stride = 512 * 1024;
  auto wanted = [&](size_t slot) { return (char)('a' + (slot / ranges + slot % ranges) % 26); };
  for (int i = 0; i < files; ++i) {
    auto name = std::filesystem::path(path) / std::to_string(i);
    std::ofstream out(name, std::ios::binary);
    for (int r = 0; r < ranges; ++r) {
      out.seekp((std::streamoff)(r * stride));
      out.put(wanted(i * ranges + r));
    }
    out.close();
    ASSERT_TRUE(out);
    std::filesystem::resize_file(name, (ranges - 1) * stride + CHUNK);  // Sparse.
  }

  for (bool fromCompletion : {false, true}) {
    SCOPED_TRACE(fromCompletion);
    auto node = std::make_shared<StorageMemory>();
    auto incarnation = node->child("incarnation");
    {
      auto reads = std::make_shared<FSReadContext>();
      auto fs = std::make_shared<FSDirectory>(path, std::filesystem::path(), std::make_shared<FSDirectory::ParentSync>(),
                                             std::filesystem::path(), reads);
      auto pool = reads->pool();
      ASSERT_EQ(4u, pool->concurrency());
      auto settings = options(64ULL << 20);
      settings.maxReadBytes = CHUNK;
      settings.transientRetries = 0;
      auto cache = std::make_shared<CacheStorage>(settings, node);
      CacheDirectory dir(fs, cache, incarnation);
      std::vector<std::shared_ptr<InputFile>> opened;
      for (int i = 0; i < files; ++i) opened.push_back(dir.openFile(std::to_string(i)));
      auto require = [&](ReadRound& round) {
        for (auto& file : opened) {
          for (int r = 0; r < ranges; ++r) round.require(ReadPart(*file, r * stride, 1, PartKind::DOCS).whole());
        }
      };
      auto verify = [&](ReadRound& round) {
        round.wait();
        size_t settled = 0;
        for (int i = 0; i < files * ranges; ++i) {
          if (round.ok(i)) {
            ++settled;
            EXPECT_EQ(wanted(i), round.view(i)[0]) << i;
          }
        }
        EXPECT_EQ(files * ranges, settled);
      };
      auto before = incarnation->bytes();
      ReadScope scope(ReadRole::REQUEST, {});
      ReadRound round(scope);
      require(round);

      // The marker after the trigger read is queued before the callback can submit. It parks the
      // last worker after the callback has returned and ahead of every read the callback submitted.
      struct Gates {
        std::counting_semaphore<4> parked;
        std::counting_semaphore<4> leave;
        std::binary_semaphore submitted;
        Gates() : parked(0), leave(0), submitted(0) {}
      };
      auto parkWorkers = [&](const std::shared_ptr<Gates>& gates, int count) {
        for (int i = 0; i < count; ++i) {
          if (!pool->enqueue([gates] { gates->parked.release(); gates->leave.acquire(); })) return false;
        }
        for (int i = 0; i < count; ++i) {
          if (!gates->parked.try_acquire_for(10s)) return false;
        }
        return true;
      };
      auto gates = std::make_shared<Gates>();
      auto trigger = fs->openSource("0");
      char byte = 0;
      std::binary_semaphore start(0), callbackDone(0);
      std::exception_ptr triggerError;
      bool ranInline = false;
      auto caller = std::this_thread::get_id();
      std::jthread submitter;
      {
        bool issuedTrigger = false;
        bool releasedStart = false;
        auto release = scope_guard([&] {
          if (!releasedStart) start.release();
          gates->leave.release(4);
          if (issuedTrigger) callbackDone.acquire();
        });
        ASSERT_TRUE(parkWorkers(gates, fromCompletion ? 3 : 4));
        if (fromCompletion) {
          issuedTrigger = true;
          ReadOp op = {0, 1, &byte};
          trigger->read(std::span(&op, 1), [&](size_t, std::exception_ptr error) noexcept {
            triggerError = std::move(error);
            ranInline = std::this_thread::get_id() == caller;
            if (!triggerError && !ranInline) {
              start.acquire();
              round.submit();
            }
            callbackDone.release();
          });
          ASSERT_TRUE(pool->enqueue([gates] { gates->submitted.release(); gates->leave.acquire(); }));
          start.release();
          releasedStart = true;
        } else {
          submitter = std::jthread([&] { round.submit(); gates->submitted.release(); });
        }
        ASSERT_TRUE(gates->submitted.try_acquire_for(10s)) << "submit blocked with the pool occupied";
        auto queued = cache->engine()->stats();
        EXPECT_EQ(files * ranges * CHUNK, queued.loadingBytes);
        EXPECT_EQ(0u, queued.fetches);
        EXPECT_EQ(0u, queued.fetchFailures);
        EXPECT_EQ(0u, queued.fetchRetries);
        EXPECT_EQ(before + queued.loadingBytes, incarnation->bytes());
        EXPECT_EQ(queued.chargedBytes, node->bytes());
      }
      if (submitter.joinable()) submitter.join();
      ASSERT_FALSE(triggerError);
      ASSERT_FALSE(ranInline);
      if (fromCompletion) { EXPECT_EQ(wanted(0), byte); }
      verify(round);  // The round rejects multiple settlements of any slot.
      auto cold = cache->engine()->stats();
      EXPECT_EQ((uint64_t)(files * ranges), cold.fetches);
      EXPECT_EQ(0u, cold.fetchFailures);
      EXPECT_EQ(0u, cold.fetchRetries);
      EXPECT_EQ(0u, cold.loadingBytes);

      ReadScope warmScope(ReadRole::REQUEST, {});
      ReadRound warm(warmScope);
      require(warm);
      warm.submit();
      verify(warm);
      EXPECT_EQ(cold.fetches, cache->engine()->stats().fetches);

      // Wait for the workers to leave the completions before checking teardown's accounts.
      auto drain = std::make_shared<Gates>();
      auto release = scope_guard([&] { drain->leave.release(4); });
      ASSERT_TRUE(parkWorkers(drain, 4));
    }
    EXPECT_EQ(0u, incarnation->bytes());
    EXPECT_EQ(0u, node->bytes());
  }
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
