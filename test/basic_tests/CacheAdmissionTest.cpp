// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
// Required asks that find the cache's cap reached: they wait for room that reclaim, fills or other
// requests can give back, and only when nothing but their own request's pins is in the way are they
// read past the cache, or fail when there is no overflow directory.
#include "test/LuxirTest.h"

#include <atomic>
#include <filesystem>
#include <future>
#include <random>
#include <thread>
#include "luxir/store/CacheRound.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/cache/RangeCache.h"
#include "luxir/util/Uuid.h"
#include "test/ReadSources.h"

namespace luxir::test {
namespace {
using namespace std::chrono_literals;
constexpr uint64_t CHUNK = 64 * 1024;

class Pins final : public PinAccount {
  std::atomic<uint64_t> held = 0;
public:
  void charge(uint64_t bytes) override { held += bytes; }
  void release(uint64_t bytes) noexcept override { held -= bytes; }
  uint64_t bytes() const { return held; }
};

cache::CacheOptions options(uint64_t capacity, uint64_t reserve) {
  cache::CacheOptions result;
  result.capacityBytes = capacity;
  result.chunkBytes = CHUNK;
  result.headroom = false;  // A headroom drain refuses by design; these are recorded asks.
  result.reclaimReserveBytes = reserve;
  return result;
}

std::shared_ptr<ReadSource> source(uint64_t size, ReadDelay delay = {}) {
  auto data = std::shared_ptr<char[]>(new char[(size_t)size]);
  for (uint64_t i = 0; i < size; ++i) data[i] = (char)(i % 251);
  std::shared_ptr<ReadSource> ram = std::make_shared<RAMReadSource>(std::move(data), size,
      ReadIdentity{"admission", "files", "one", std::to_string(size)});
  if (!delay.slows()) return ram;
  return std::make_shared<DelayingReadSource>(std::move(ram), delay);
}

// One request: a ledger that keeps what its rounds pinned until the request ends.
struct Request {
  std::shared_ptr<cache::CacheCore> core;
  std::shared_ptr<Pins> pins = std::make_shared<Pins>();
  std::shared_ptr<cache::Ledger> ledger;
  RequestControl* control;
  Request(std::shared_ptr<cache::CacheCore> core, RequestControl* control = nullptr)
      : core(std::move(core)), ledger(this->core->createLedger(ReadRole::REQUEST, pins)), control(control) {}
  ~Request() { core->release(*ledger); }
  // Reads [offset, offset + length) and keeps it pinned; the error when the read failed.
  std::exception_ptr read(const std::shared_ptr<cache::FileState>& file, uint64_t size, uint64_t offset, uint64_t length) {
    cache::Round round(core, ledger, ReadRole::REQUEST, pins, control);
    size_t slot = round.require({file, ReadExtent(size, offset, length), PartKind::DOCS});
    round.submit();
    round.wait();
    if (!round.ok(slot)) return round.error(slot);
    EXPECT_EQ((char)(offset % 251), round.view(slot)[0]);
    round.adopt();
    return nullptr;
  }
};

std::string describe(const std::exception_ptr& error) {
  try { std::rethrow_exception(error); } catch (const std::exception& e) { return e.what(); }
}

}  // namespace

// The failure seen as HTTP 429 "cache full" with the cache full of evictable and loading bytes:
// concurrent cold requests, each well under the cap, keep the cache at its cap with slow fills in
// flight and advice competing for room. No required read may fail.
TEST(CacheAdmission, ConcurrentColdRequestsUnderTheCapNeverFail) {
  for (uint64_t reserve : {(uint64_t)0, 4 * CHUNK}) {
    SCOPED_TRACE(reserve);
    // Eight requests pin at most 8 MiB together: the cap holds them, not also every fill and advice.
    constexpr uint64_t capacity = 256 * CHUNK;
    auto core = std::make_shared<cache::RangeCache>(options(capacity, reserve));
    uint64_t size = 4 * capacity;
    auto src = source(size, ReadDelay{.latency = 300us, .concurrency = 64});
    auto file = core->open(src->identity(), src->size(), src, nullptr);
    std::atomic<bool> done = false;
    std::atomic<uint64_t> failures = 0;
    std::string firstFailure;
    std::mutex failureMu;
    auto client = [&](uint32_t seed) {
      std::mt19937_64 random(seed);
      for (int request = 0; request < 60; ++request) {
        Request reads(core);
        // A few 64 KiB and 256 KiB reads per request.
        for (int i = 0; i < 4; ++i) {
          uint64_t length = (random() & 1) ? CHUNK : 4 * CHUNK;
          uint64_t offset = (random() % (size / CHUNK - 4)) * CHUNK;
          if (auto error = reads.read(file, size, offset, length)) {
            if (failures++ == 0) {
              std::lock_guard lock(failureMu);
              firstFailure = describe(error);
            }
          }
        }
      }
    };
    // Advice, as read-ahead and rescore prefetch issue it, filling whatever room it finds.
    auto advice = std::async(std::launch::async, [&] {
      std::mt19937_64 random(99);
      auto pins = std::make_shared<Pins>();
      while (!done) {
        auto ledger = core->createLedger(ReadRole::REQUEST, pins);
        {
          cache::Round round(core, ledger, ReadRole::REQUEST, pins);
          for (int i = 0; i < 8; ++i) {
            round.advise({file, ReadExtent(size, (random() % (size / CHUNK - 8)) * CHUNK, 8 * CHUNK), PartKind::DOCS});
          }
          round.submit();
          round.wait();
        }
        core->release(*ledger);
        std::this_thread::sleep_for(200us);
      }
    });
    std::vector<std::thread> clients;
    for (uint32_t t = 0; t < 8; ++t) clients.emplace_back(client, t + 1);
    for (auto& thread : clients) thread.join();
    done = true;
    advice.get();
    EXPECT_EQ(0u, failures.load()) << firstFailure;
    auto stats = core->stats();
    EXPECT_EQ(0u, stats.admissionFailures);
    EXPECT_LE(stats.peakChargedBytes, capacity);
  }
}

// Another request's pins go when it ends: a cold read waits for that instead of failing.
TEST(CacheAdmission, ColdReadWaitsForAnotherRequestsPins) {
  constexpr uint64_t capacity = 32 * CHUNK;
  auto core = std::make_shared<cache::RangeCache>(options(capacity, 0));
  uint64_t size = 4 * capacity;
  auto src = source(size);
  auto file = core->open(src->identity(), src->size(), src, nullptr);
  auto holder = std::make_unique<Request>(core);
  uint64_t offset = 0;
  while (!holder->read(file, size, offset, CHUNK)) offset += CHUNK;  // Until the holder's pins fill the cap.
  ASSERT_GT(offset, capacity / 2);
  auto waiter = std::async(std::launch::async, [&] {
    Request reads(core);
    return reads.read(file, size, size - CHUNK, CHUNK);
  });
  EXPECT_EQ(std::future_status::timeout, waiter.wait_for(50ms)) << "a read with others' pins in the way waits";
  holder.reset();
  auto error = waiter.get();
  EXPECT_FALSE(error) << describe(error);
  EXPECT_LT(0u, core->stats().admissionWaits);
}

// Waiting cannot free what the request itself holds: it fails at once, with the reason.
TEST(CacheAdmission, ARequestWhosePinsFillTheCapFailsFast) {
  constexpr uint64_t capacity = 32 * CHUNK;
  auto opts = options(capacity, 0);
  opts.admissionWaitMs = 60'000;  // Any wait at all would show.
  auto core = std::make_shared<cache::RangeCache>(opts);
  uint64_t size = 4 * capacity;
  auto src = source(size);
  auto file = core->open(src->identity(), src->size(), src, nullptr);
  Request reads(core);
  auto started = std::chrono::steady_clock::now();
  uint64_t offset = 0;
  std::exception_ptr error;
  while (!(error = reads.read(file, size, offset, CHUNK))) offset += CHUNK;
  EXPECT_LT(std::chrono::steady_clock::now() - started, 5s);
  EXPECT_GT(offset, capacity / 2);
  EXPECT_NE(std::string::npos, describe(error).find("cache full")) << describe(error);
}

// Fills a round claimed for itself are not issued until it is done planning: they are no reason to
// wait either.
TEST(CacheAdmission, ARoundWhoseOwnReadsExceedTheCapFailsFast) {
  constexpr uint64_t capacity = 32 * CHUNK;
  auto opts = options(capacity, 0);
  opts.admissionWaitMs = 60'000;
  auto core = std::make_shared<cache::RangeCache>(opts);
  uint64_t size = 4 * capacity;
  auto src = source(size);
  auto file = core->open(src->identity(), src->size(), src, nullptr);
  auto pins = std::make_shared<Pins>();
  auto ledger = core->createLedger(ReadRole::REQUEST, pins);
  auto started = std::chrono::steady_clock::now();
  {
    cache::Round round(core, ledger, ReadRole::REQUEST, pins);
    size_t first = round.require({file, ReadExtent(size, 0, 24 * CHUNK), PartKind::DOCS});
    size_t second = round.require({file, ReadExtent(size, 2 * capacity, 24 * CHUNK), PartKind::DOCS});
    round.submit();
    round.wait();
    EXPECT_TRUE(round.ok(first));
    ASSERT_FALSE(round.ok(second));
    EXPECT_NE(std::string::npos, describe(round.error(second)).find("cache full"));
  }
  EXPECT_LT(std::chrono::steady_clock::now() - started, 5s);
  core->release(*ledger);
}

// The request's deadline bounds the wait.
TEST(CacheAdmission, TheRequestDeadlineEndsTheWait) {
  constexpr uint64_t capacity = 32 * CHUNK;
  auto opts = options(capacity, 0);
  opts.admissionWaitMs = 60'000;
  auto core = std::make_shared<cache::RangeCache>(opts);
  uint64_t size = 4 * capacity;
  auto src = source(size);
  auto file = core->open(src->identity(), src->size(), src, nullptr);
  Request holder(core);
  uint64_t offset = 0;
  while (!holder.read(file, size, offset, CHUNK)) offset += CHUNK;
  RequestControl control;
  auto started = std::chrono::steady_clock::now();
  control.bindCancellation({}, started + 200ms);
  Request reads(core, &control);
  EXPECT_THROW(reads.read(file, size, size - CHUNK, CHUNK), RequestInterrupted);
  auto waited = std::chrono::steady_clock::now() - started;
  EXPECT_GE(waited, 150ms);
  EXPECT_LT(waited, 10s);
}

// With an overflow directory the same asks are read past the cache.
class CacheOverflowReads : public ::testing::Test {
protected:
  static constexpr uint64_t capacity = 32 * CHUNK;
  static constexpr uint64_t size = 4 * capacity;
  std::filesystem::path directory = std::filesystem::temp_directory_path() / ("luxir-overflow-" + newUuid());
  std::shared_ptr<cache::RangeCache> core;
  std::shared_ptr<cache::FileState> file;

  void open(cache::CacheOptions opts, std::shared_ptr<ReadSource> src, cache::OverflowLimits limits = {}) {
    core = std::make_shared<cache::RangeCache>(opts);
    EXPECT_TRUE(core->setOverflowDirectory("/nonexistent/fallback", true));
    EXPECT_TRUE(core->setOverflowDirectory(directory, false, limits));
    file = core->open(src->identity(), src->size(), src, nullptr);
  }
  void TearDown() override {
    file.reset();
    auto stats = core->stats();
    EXPECT_LE(stats.peakChargedBytes, capacity + cache::overdraftBytes(capacity));
    EXPECT_TRUE(spaceReturned());
    core.reset();
    EXPECT_TRUE(!std::filesystem::exists(directory) || std::filesystem::is_empty(directory)) << "overflow files have no names";
    std::filesystem::remove_all(directory);
  }
  // A thread of the cache unmaps what ended.
  bool spaceReturned() {
    for (int i = 0; i < 500 && core->stats().overflowLiveBytes; ++i) std::this_thread::sleep_for(10ms);
    return core->stats().overflowLiveBytes == 0;
  }
  static void expectBytes(ReadView view, uint64_t offset) {
    for (uint64_t i = 0; i < view.size(); ++i) {
      if (view[i] != (char)((offset + i) % 251)) { FAIL() << "wrong byte at " << offset + i; }
    }
  }
};

TEST_F(CacheOverflowReads, OneReadLargerThanTheCap) {
  open(options(capacity, 0), source(size, ReadDelay{.latency = 100us, .concurrency = 4}));
  Request reads(core);
  cache::Round round(core, reads.ledger, ReadRole::REQUEST, reads.pins);
  size_t slot = round.require({file, ReadExtent(size, 100, size - 200), PartKind::TERM_BLOCKS});
  round.submit();
  round.wait();
  ASSERT_TRUE(round.ok(slot)) << describe(round.error(slot));
  auto view = round.view(slot);
  round.adopt();
  expectBytes(view, 100);  // Adopted by the request like pins.
  EXPECT_LE(size - 200, core->stats().overflowLiveBytes);
  // A second read of the request inside it takes no more space.
  EXPECT_FALSE(reads.read(file, size, 7 * CHUNK, 40 * CHUNK));
  EXPECT_EQ(1u, core->stats().overflowReads);
}

TEST_F(CacheOverflowReads, ARequestWhosePinsFillTheCapReadsOn) {
  open(options(capacity, 0), source(size));
  Request reads(core);
  for (uint64_t offset = 0; offset < size; offset += CHUNK) {
    auto error = reads.read(file, size, offset, CHUNK);
    ASSERT_FALSE(error) << offset << ": " << describe(error);
  }
  auto stats = core->stats();
  EXPECT_LT(0u, stats.overflowReads);
  EXPECT_GT(size / CHUNK, stats.overflowReads) << "what fits is cached";
  // The first directory stays, unless it was a fallback.
  EXPECT_FALSE(core->setOverflowDirectory("/elsewhere"));
  EXPECT_FALSE(core->setOverflowDirectory("/elsewhere", true));
  // Another request goes on too, on a cache pinned full.
  Request other(core);
  EXPECT_FALSE(other.read(file, size, size - CHUNK, CHUNK));
}

// A wait would only decide what is kept, and every read of the request would wait again.
TEST_F(CacheOverflowReads, ReadsDoNotWaitForRoomOthersHold) {
  auto opts = options(capacity, 0);
  opts.admissionWaitMs = 60'000;
  open(opts, source(size));
  Request holder(core);
  for (uint64_t offset = 0; offset < capacity; offset += CHUNK) ASSERT_FALSE(holder.read(file, size, offset, CHUNK));
  Request reads(core);
  for (uint64_t offset = capacity; offset < size; offset += CHUNK) {
    auto error = reads.read(file, size, offset, CHUNK);
    ASSERT_FALSE(error) << offset << ": " << describe(error);
  }
  EXPECT_LT(0u, core->stats().overflowReads);
  EXPECT_EQ(0u, core->stats().admissionWaits);
}

TEST_F(CacheOverflowReads, ARoundWhoseReadsTogetherExceedTheCap) {
  open(options(capacity, 0), source(size));
  Request reads(core);
  cache::Round round(core, reads.ledger, ReadRole::REQUEST, reads.pins);
  size_t first = round.require({file, ReadExtent(size, 0, 24 * CHUNK), PartKind::DOCS});
  size_t second = round.require({file, ReadExtent(size, 2 * capacity, 24 * CHUNK), PartKind::DOCS});
  round.submit();
  round.wait();
  ASSERT_TRUE(round.ok(first)) << describe(round.error(first));
  ASSERT_TRUE(round.ok(second)) << describe(round.error(second));
  expectBytes(round.view(first), 0);
  expectBytes(round.view(second), 2 * capacity);
}

TEST_F(CacheOverflowReads, ConcurrentRequestsPinningMoreThanTheCap) {
  for (bool headroom : {false, true}) {
    SCOPED_TRACE(headroom);
    auto opts = options(capacity, 4 * CHUNK);
    opts.headroom = headroom;
    file.reset();
    open(opts, source(size, ReadDelay{.latency = 100us, .concurrency = 16}));
    std::vector<std::future<std::string>> clients;
    for (uint32_t t = 0; t < 8; ++t) {
      clients.push_back(std::async(std::launch::async, [&, t] {
        std::mt19937_64 random(t);
        for (int request = 0; request < 10; ++request) {
          Request reads(core);
          for (int i = 0; i < 12; ++i) {
            uint64_t chunks = 1 + random() % 8;
            uint64_t offset = (random() % (size / CHUNK - chunks)) * CHUNK;
            if (auto error = reads.read(file, size, offset, chunks * CHUNK)) return describe(error);
          }
        }
        return std::string();
      }));
    }
    for (auto& client : clients) EXPECT_EQ("", client.get());
    EXPECT_LT(0u, core->stats().overflowReads);
  }
}

// Reports one error for the op at an offset, a number of times.
class FailingReadSource final : public ReadSource {
  std::shared_ptr<ReadSource> inner;
  uint64_t offset;
  std::errc error;
  std::atomic<int> left;
public:
  FailingReadSource(std::shared_ptr<ReadSource> inner, uint64_t offset, std::errc error, int times)
      : inner(std::move(inner)), offset(offset), error(error), left(times) {}
  uint64_t size() const override { return inner->size(); }
  const ReadIdentity& identity() const override { return inner->identity(); }
  Shape shape() const override { return inner->shape(); }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    for (size_t i = 0; i < ops.size(); ++i) {
      if (ops[i].offset <= offset && offset < ops[i].offset + ops[i].length && left-- > 0) {
        done(i, std::make_exception_ptr(std::system_error(std::make_error_code(error))));
      } else {
        inner->read(ops.subspan(i, 1), [&done, i](size_t, std::exception_ptr failed) { done(i, std::move(failed)); });
      }
    }
  }
};

TEST_F(CacheOverflowReads, SourceErrorsAreRetriedOrReported) {
  auto bad = std::make_shared<FailingReadSource>(source(size), 50 * CHUNK, std::errc::resource_unavailable_try_again, 2);
  open(options(capacity, 0), bad);
  {
    Request reads(core);
    auto error = reads.read(file, size, 0, size);
    EXPECT_FALSE(error) << describe(error);
  }
  file.reset();
  open(options(capacity, 0), std::make_shared<FailingReadSource>(source(size), 50 * CHUNK, std::errc::io_error, 1));
  Request reads(core);
  auto error = reads.read(file, size, 0, size);
  ASSERT_TRUE(error);
  EXPECT_THROW(std::rethrow_exception(error), std::system_error);
  error = reads.read(file, size, 0, size);
  EXPECT_FALSE(error) << describe(error);
}

TEST_F(CacheOverflowReads, TheDeadlineEndsAnOverflowRead) {
  open(options(capacity, 0), source(size, ReadDelay{.latency = 100ms, .concurrency = 1}));
  RequestControl control;
  control.bindCancellation({}, std::chrono::steady_clock::now() + 150ms);
  std::shared_ptr<Pins> pins;
  {
    Request reads(core, &control);
    pins = reads.pins;
    auto started = std::chrono::steady_clock::now();
    EXPECT_THROW(reads.read(file, size, 0, size), RequestInterrupted);
    EXPECT_LT(std::chrono::steady_clock::now() - started, 2s);
  }
  // The account can end with the request, before the op left in flight reports.
  EXPECT_LT(0u, core->stats().overflowLiveBytes);
  EXPECT_EQ(0u, pins->bytes());
  // The op left in flight holds its space until it reports.
  EXPECT_TRUE(spaceReturned());
}

// What nobody waits for any more is not read on.
TEST_F(CacheOverflowReads, AnInterruptedOverflowReadStops) {
  auto counted = std::make_shared<CountingReadSource>(source(size));
  auto opts = options(capacity, 0);
  opts.maxReadBytes = CHUNK;
  open(opts, std::make_shared<DelayingReadSource>(counted, ReadDelay{.latency = 10ms, .concurrency = 1}));
  RequestControl control;
  control.bindCancellation({}, std::chrono::steady_clock::now() + 50ms);
  {
    Request reads(core, &control);
    EXPECT_THROW(reads.read(file, size, 0, size), RequestInterrupted);
  }
  EXPECT_TRUE(spaceReturned());  // So no op is in flight.
  EXPECT_GT(size / CHUNK / 2, counted->snapshot().ops);
}

// A full disk does not pass by waiting, for a read the cache can never take.
TEST_F(CacheOverflowReads, AFullDiskFailsAtOnce) {
  auto opts = options(capacity, 0);
  opts.admissionWaitMs = 60'000;
  open(opts, source(size), {.freeBytes = UINT64_MAX / 2});
  Request reads(core);
  auto started = std::chrono::steady_clock::now();
  auto error = reads.read(file, size, 0, size);
  ASSERT_TRUE(error);
  EXPECT_THROW(std::rethrow_exception(error), cache::CacheFullError);
  EXPECT_LT(std::chrono::steady_clock::now() - started, 10s);
}

// The reads of a round that overflow go to the source together, within its concurrency, and neighbours
// as one read.
TEST_F(CacheOverflowReads, ARoundOverflowsAllItsReadsAtOnce) {
  class Wide final : public ReadSource {  // Memory takes one op at a time.
    std::shared_ptr<ReadSource> inner = source(CacheOverflowReads::size);
  public:
    uint64_t size() const override { return inner->size(); }
    const ReadIdentity& identity() const override { return inner->identity(); }
    Shape shape() const override { return {.preferredBytes = 0, .maxBytes = 0, .concurrency = 8}; }
    void read(std::span<const ReadOp> ops, ReadDone done) noexcept override { inner->read(ops, std::move(done)); }
  };
  auto slow = std::make_shared<DelayingReadSource>(std::make_shared<Wide>(), ReadDelay{.latency = 20ms, .concurrency = 8});
  open(options(capacity, 0), slow);
  Request holder(core);
  ASSERT_FALSE(holder.read(file, size, 0, capacity - 4 * CHUNK));
  for (uint64_t offset = capacity - 4 * CHUNK; !core->stats().overflowReads; offset += CHUNK) {
    ASSERT_FALSE(holder.read(file, size, offset, CHUNK));
  }
  auto before = core->stats();
  Request reads(core);
  cache::Round round(core, reads.ledger, ReadRole::REQUEST, reads.pins);
  std::vector<uint64_t> offsets;
  for (uint64_t i = 0; i < 24; ++i) offsets.push_back((40 + 3 * i) * CHUNK);
  offsets.push_back(41 * CHUNK);  // Next to the first.
  for (uint64_t offset : offsets) round.require({file, ReadExtent(size, offset, CHUNK - kReadViewSlack), PartKind::DOCS});
  round.submit();
  round.wait();
  EXPECT_LT(4u, slow->peakConcurrency());
  for (size_t i = 0; i < offsets.size(); ++i) {
    ASSERT_TRUE(round.ok(i)) << describe(round.error(i));
    expectBytes(round.view(i), offsets[i]);
  }
  EXPECT_GE(24u, core->stats().overflowReads - before.overflowReads);
  EXPECT_LE(slow->peakConcurrency(), 9u);
}

// What the request already holds of a range takes no more room.
TEST_F(CacheOverflowReads, OverlappingReadsThatFitStayInTheCache) {
  open(options(capacity, 0), source(size));
  Request reads(core);
  ASSERT_FALSE(reads.read(file, size, 0, 18 * CHUNK));
  ASSERT_FALSE(reads.read(file, size, 9 * CHUNK, 17 * CHUNK));
  EXPECT_EQ(0u, core->stats().overflowReads);
}

// Without usable scratch space a read waits for room in the cache, as without a directory.
TEST_F(CacheOverflowReads, WithoutScratchSpaceReadsWaitForRoom) {
  for (bool broken : {true, false}) {
    SCOPED_TRACE(broken);
    file.reset();
    auto src = source(size);
    core = std::make_shared<cache::RangeCache>(options(capacity, 0));
    if (broken) ASSERT_TRUE(core->setOverflowDirectory("/proc/luxir-overflow"));
    else ASSERT_TRUE(core->setOverflowDirectory(directory, false, {.freeBytes = UINT64_MAX / 2}));
    file = core->open(src->identity(), src->size(), src, nullptr);
    auto holder = std::make_unique<Request>(core);
    uint64_t offset = 0;
    std::exception_ptr full;
    while (!(full = holder->read(file, size, offset, CHUNK))) offset += CHUNK;
    EXPECT_THROW(std::rethrow_exception(full), cache::CacheFullError);
    EXPECT_NE(std::string::npos, describe(full).find("not read past the cache")) << describe(full);
    auto waiter = std::async(std::launch::async, [&] {
      Request reads(core);
      return reads.read(file, size, size - CHUNK, CHUNK);
    });
    EXPECT_EQ(std::future_status::timeout, waiter.wait_for(50ms));
    holder.reset();
    auto error = waiter.get();
    EXPECT_FALSE(error) << describe(error);
  }
}

TEST_F(CacheOverflowReads, ScratchSpaceIsBounded) {
  auto opts = options(capacity, 0);
  opts.admissionWaitMs = 100;
  open(opts, source(size), {.maxBytes = 3 * capacity});
  auto first = std::make_unique<Request>(core);
  ASSERT_FALSE(first->read(file, size, 0, 2 * capacity));
  Request second(core);
  auto error = second.read(file, size, capacity, 2 * capacity);
  ASSERT_TRUE(error);
  EXPECT_THROW(std::rethrow_exception(error), cache::CacheFullError);
  EXPECT_GE(3 * capacity, core->stats().overflowLiveBytes);
  first.reset();
  EXPECT_FALSE(second.read(file, size, capacity, 2 * capacity));
}

// Bytes past the cache are the request's pins too.
TEST_F(CacheOverflowReads, ThePinCeilingHolds) {
  class Ceiling final : public PinAccount {
  public:
    std::atomic<uint64_t> held = 0;
    void charge(uint64_t bytes) override {
      if (held + bytes > capacity / 2) throw std::length_error("pin ceiling");
      held += bytes;
    }
    void release(uint64_t bytes) noexcept override { held -= bytes; }
  };
  open(options(capacity, 0), source(size));
  auto pins = std::make_shared<Ceiling>();
  auto ledger = core->createLedger(ReadRole::REQUEST, pins);
  {
    cache::Round round(core, ledger, ReadRole::REQUEST, pins);
    size_t slot = round.require({file, ReadExtent(size, 0, 2 * capacity), PartKind::DOCS});
    round.submit();
    round.wait();
    ASSERT_FALSE(round.ok(slot));
    EXPECT_THROW(std::rethrow_exception(round.error(slot)), std::length_error);
  }
  core->release(*ledger);
  EXPECT_EQ(0u, pins->held);
}

}  // namespace luxir::test
