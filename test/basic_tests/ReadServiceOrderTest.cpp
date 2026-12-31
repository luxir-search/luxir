// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <semaphore>
#include <unistd.h>
#include "luxir/store/CacheRound.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/ReadIOPool.h"
#include "luxir/store/cache/RangeCache.h"
#include "test/LuxirTest.h"
#include "test/ReadSources.h"

using namespace luxir;
using namespace luxir::test;

namespace {

std::shared_ptr<ReadContext> stoppedContext(std::stop_source& stop) {
  auto context = std::make_shared<ReadContext>();
  context->stop = stop.get_token();
  return context;
}

// One cold file on the production cache, one op per chunk and one op at a time; ops wait for drain().
struct GatedFile {
  uint64_t chunk = (uint64_t)::getpagesize();
  uint64_t bytes;
  std::shared_ptr<cache::RangeCache> cache;
  std::shared_ptr<GatedReadSource> gated;
  std::shared_ptr<CountingReadSource> counted;
  std::shared_ptr<cache::FileState> file;

  explicit GatedFile(uint32_t chunks) : bytes(chunks * chunk) {
    cache::CacheOptions options;
    options.capacityBytes = 16ULL << 20;
    options.chunkBytes = chunk;
    options.maxReadBytes = chunk;
    options.headroom = false;
    options.reclaimReserveBytes = 0;
    cache = std::make_shared<cache::RangeCache>(options);
    std::shared_ptr<char[]> data(new char[bytes]());
    gated = std::make_shared<GatedReadSource>(std::make_shared<RAMReadSource>(data, bytes, ReadIdentity{"test", "order", "f", ""}));
    counted = std::make_shared<CountingReadSource>(gated);
    file = cache->open(counted->identity(), bytes, counted, {});
  }
  std::unique_ptr<cache::Round> round(ReadContextPtr context = {}) {
    return std::make_unique<cache::Round>(cache, cache->createLedger(ReadRole::REQUEST, {}), ReadRole::REQUEST,
                                          std::shared_ptr<PinAccount>(), nullptr, std::move(context));
  }
  cache::CacheRead at(uint32_t first, uint32_t chunks = 1, PartKind kind = PartKind::DOCS) {
    // Short of the last chunk's end, so the extent's slack stays within its chunks.
    return {file, ReadExtent(bytes, first * chunk, chunks * chunk - 64), kind};
  }
  void drain() {  // A completion issues the next op inline, so this releases ops in issue order.
    for (auto pending = gated->pending(); !pending.empty(); pending = gated->pending()) gated->complete(pending.front());
  }
  std::vector<uint64_t> issued() const {
    std::vector<uint64_t> chunks;
    for (const auto& op : counted->snapshot().submissions) chunks.push_back(op.offset / chunk);
    return chunks;
  }
};

} // namespace

TEST(ReadServiceOrderTest, PoolServesMetadataThenDataThenAdviceByContextTurns) {
  auto pool = std::make_shared<ReadIOPool>(1);
  std::binary_semaphore parked(0), resume(0);
  ASSERT_TRUE(pool->enqueue([&] { parked.release(); resume.acquire(); }));
  parked.acquire();
  std::vector<std::string> ran;  // Appended by the one worker only.
  ReadContext x, y;
  std::stop_source stop;
  auto expired = stoppedContext(stop);
  stop.request_stop();
  auto add = [&](std::string name, bool advisory, bool metadata, const ReadContext* context) {
    ReadOp op = {0, 0, nullptr, advisory, metadata, context};
    ASSERT_TRUE(pool->enqueue([&ran, name] { ran.push_back(name); }, &op));
  };
  add("a1", true, false, &x);
  for (auto name : {"x1", "x2", "x3"}) add(name, false, false, &x);
  add("y1", false, false, &y);
  add("m1", false, true, &y);
  add("expired", true, false, expired.get());
  resume.release();
  pool.reset();  // Drains accepted work.
  // An expired op first (it gives up without I/O), then metadata, then data by turns; advice gets
  // every fourth turn while required reads wait.
  EXPECT_EQ((std::vector<std::string>{"expired", "m1", "x1", "y1", "a1", "x2", "x3"}), ran);
}

TEST(ReadServiceOrderTest, ASmallReadIsNotQueuedBehindAnotherRequestsLongReadOfTheSameFile) {
  GatedFile f(33);
  auto large = f.round(std::make_shared<ReadContext>()), small = f.round(std::make_shared<ReadContext>());
  large->require(f.at(0, 32));
  large->submit();
  small->require(f.at(32));
  small->submit();
  f.drain();
  large->wait(); small->wait();
  EXPECT_TRUE(small->ok(0));
  auto issued = f.issued();
  ASSERT_EQ(33u, issued.size());
  // The long read's first op was already issued, and its lane had the next turn: the small read is third
  // rather than last.
  EXPECT_EQ(32u, issued[2]);
}

TEST(ReadServiceOrderTest, AdviceJoinedByAMetadataReadMovesUpTheFileQueue) {
  GatedFile f(3);
  auto busy = f.round(), data = f.round(), advice = f.round(), metadata = f.round();
  busy->require(f.at(0));
  busy->submit();  // Issued: the file's one op.
  data->require(f.at(2));
  data->submit();
  advice->advise(f.at(1));
  advice->submit();
  metadata->require(f.at(1, 1, PartKind::COLUMN_INDEX));
  metadata->submit();  // Joins the queued advice.
  f.drain();
  busy->wait(); data->wait(); advice->wait(); metadata->wait();
  EXPECT_TRUE(metadata->ok(0));
  EXPECT_EQ((std::vector<uint64_t>{0, 1, 2}), f.issued());
}

TEST(ReadServiceOrderTest, QueuedAdviceIsGivenBackOnceItsContextExpires) {
  GatedFile f(4);
  std::stop_source stop;
  auto busy = f.round(), advice = f.round(stoppedContext(stop)), later = f.round();
  busy->require(f.at(0));
  busy->submit();
  advice->advise(f.at(1, 2));
  advice->submit();
  auto dropped = f.cache->stats().advisoryDropped;
  stop.request_stop();
  later->require(f.at(3));
  later->submit();
  EXPECT_EQ(dropped + 2, f.cache->stats().advisoryDropped);
  f.drain();
  busy->wait(); later->wait();
  EXPECT_EQ((std::vector<uint64_t>{0, 3}), f.issued());
  auto again = f.round();  // The given-back chunks are absent and read again.
  again->require(f.at(1));
  again->submit();
  f.drain();
  again->wait();
  EXPECT_TRUE(again->ok(0));
  EXPECT_EQ(0u, f.cache->stats().loadingBytes);
}

TEST(ReadServiceOrderTest, PoolServesPromotedAdviceAsRequired) {
  auto pool = std::make_shared<ReadIOPool>(1);
  std::binary_semaphore parked(0), resume(0);
  ASSERT_TRUE(pool->enqueue([&] { parked.release(); resume.acquire(); }));
  parked.acquire();
  std::vector<std::string> ran;  // Appended by the one worker only.
  ReadContext x;
  char dest[3];
  auto add = [&](std::string name, char* at) {
    ReadOp op = {0, 1, at, true, false, &x};
    ASSERT_TRUE(pool->enqueue([&ran, name] { ran.push_back(name); }, &op));
  };
  add("a1", &dest[0]);
  add("a2", &dest[1]);
  add("a3", &dest[2]);
  pool->promote(ReadOp{0, 1, &dest[2], false, false, &x});  // A required read joined a3.
  resume.release();
  pool.reset();  // Drains accepted work.
  EXPECT_EQ((std::vector<std::string>{"a3", "a1", "a2"}), ran);
}

TEST(ReadServiceOrderTest, ARequiredReadIsIssuedWhileAdviceHoldsItsFilesOnlySlot) {
  GatedFile f(3);
  auto advice = f.round(), first = f.round(), second = f.round();
  advice->advise(f.at(0));
  advice->submit();  // Issued: the file's one op. The source may keep it queued behind other advice.
  first->require(f.at(1));
  first->submit();
  second->require(f.at(2));
  second->submit();
  // The first required read goes out beside the advice; the second waits for it, not for the advice.
  EXPECT_EQ((std::vector<uint64_t>{0, 1}), f.issued());
  f.drain();
  advice->wait(); first->wait(); second->wait();
  EXPECT_TRUE(first->ok(0));
  EXPECT_TRUE(second->ok(0));
  EXPECT_EQ((std::vector<uint64_t>{0, 1, 2}), f.issued());
}

TEST(ReadServiceOrderTest, ARequiredReadJoiningIssuedAdviceAsksTheSourceToServeItAsRequired) {
  GatedFile f(1);
  auto advice = f.round(), demand = f.round();
  advice->advise(f.at(0));
  advice->submit();
  demand->require(f.at(0, 1, PartKind::COLUMN_INDEX));
  demand->submit();  // Joins the advisory op in flight.
  auto promoted = f.counted->snapshot().promotions;
  ASSERT_EQ(1u, promoted.size());
  EXPECT_EQ(0u, promoted[0].offset);
  EXPECT_EQ(f.chunk, promoted[0].length);
  EXPECT_FALSE(promoted[0].advisory);
  EXPECT_TRUE(promoted[0].metadata);
  f.drain();
  advice->wait(); demand->wait();
  EXPECT_TRUE(demand->ok(0));
  EXPECT_EQ((std::vector<uint64_t>{0}), f.issued());
}
