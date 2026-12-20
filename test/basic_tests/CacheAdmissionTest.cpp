// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
// Required asks that find the cache's cap reached: they wait for room that reclaim, fills or other
// requests can give back, and fail only when nothing but their own request's pins is in the way.
#include "test/LuxirTest.h"

#include <atomic>
#include <future>
#include <random>
#include <thread>
#include "luxir/store/CacheRound.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/cache/RangeCache.h"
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

}  // namespace luxir::test
