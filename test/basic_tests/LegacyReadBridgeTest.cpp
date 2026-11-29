// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <thread>

#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/SegmentCore.h"
#include "luxir/store/AcquireJoin.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/VerifiedDirectory.h"
#include "test/GatedStorage.h"
#include "test/LuxirTest.h"
#include "test/StrictStorage.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr std::string_view payload = "0123456789abcdefghijklmnopqrstuvwxyz";

FileDescriptor put(Directory& dir, std::string_view name, std::string_view bytes = payload) {
  auto file = dir.createFile(name);
  OutputStream out(file.get());
  out.writeBytes(bytes);
  out.close();
  dir.finishFile(*file);
  return file->descriptor();
}

std::string_view contents(const HeldRange& hold) {
  return {hold.bytes().data(), hold.bytes().size()};
}

// Completes each batch on its own thread, as a remote backend would.
class ThreadedInputFile : public InputFile {
  std::shared_ptr<InputFile> delegate;
  std::vector<std::jthread> threads;

public:
  explicit ThreadedInputFile(std::shared_ptr<InputFile> delegate) : delegate(std::move(delegate)) { copyImage(*this->delegate); }
  ~ThreadedInputFile() override { threads.clear(); }
  size_t size() override { return delegate->size(); }
  HeldRange acquire(ByteRange range) override { return delegate->acquire(range); }
  void acquireBatch(std::span<const ByteRange> ranges, AcquireDone done) noexcept override {
    try {
      threads.emplace_back([this, requested = std::vector(ranges.begin(), ranges.end()), done] {
        delegate->acquireBatch(requested, done);
      });
    } catch (...) {
      done({}, std::current_exception());
    }
  }
};

} // namespace

TEST(LegacyReadBridgeTest, movesReleaseOnceAcrossThreads) {
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::make_shared<RAMDir>(), counters);
  put(dir, "data");
  auto file = dir.openFile("data");
  ASSERT_NE(nullptr, file);
  auto kept = file->acquire({0, 2});
  {
    auto incoming = file->acquire({2, 3});
    auto moved = std::move(incoming);
    kept = std::move(moved);
    EXPECT_EQ("234", contents(kept));
    EXPECT_EQ(1u, counters->liveStats().holds);
    EXPECT_EQ(3u, counters->liveStats().bytes);
  }
  EXPECT_EQ(1u, counters->liveStats().holds);
  {
    std::jthread thread([incoming = std::move(kept)]() mutable {
      auto hold = std::move(incoming);
      EXPECT_EQ("234", contents(hold));
    });
  }
  EXPECT_EQ(0u, counters->liveStats().holds);
  EXPECT_EQ(0u, counters->liveStats().bytes);
  EXPECT_EQ(2u, counters->liveStats().peakHolds);
  EXPECT_EQ(5u, counters->liveStats().peakBytes);
}

TEST(LegacyReadBridgeTest, batchReportsErrorsThroughDone) {
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::make_shared<RAMDir>(), counters, StrictWholeFiles::DENY);
  auto name = Postings::getIndexFileName(Postings::segmentKey(1, 1), 0u);
  put(dir, name);
  auto file = dir.openFile(name);
  ASSERT_NE(nullptr, file);
  ByteRange outside[] = {{0, 2}, {1, UINT64_MAX}};
  ByteRange whole[] = {{0, 2}, {0, file->size()}};
  for (auto ranges : {std::span<const ByteRange>(outside), std::span<const ByteRange>(whole)}) {
    int calls = 0;
    std::exception_ptr error;
    file->acquireBatch(ranges, [&](std::vector<HeldRange>&& holds, std::exception_ptr failure) {
      ++calls;
      EXPECT_TRUE(holds.empty());
      error = failure;
    });
    EXPECT_EQ(1, calls);
    EXPECT_NE(nullptr, error);
  }
  EXPECT_EQ(0u, counters->fileStats(name).batches);
}

TEST(LegacyReadBridgeTest, joinWaitsForBatchesCompletingElsewhere) {
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::make_shared<RAMDir>(), counters);
  put(dir, "a");
  put(dir, "b");
  ThreadedInputFile a(dir.openFile("a")), b(dir.openFile("b"));
  std::vector<HeldRange> fromA, fromB;
  ByteRange ranges[] = {{0, 2}, {10, 1}};
  {
    AcquireJoin join;
    join.acquire(a, ranges, [&](auto&& holds) { fromA = std::move(holds); });
    join.acquire(b, std::span(ranges, 1), [&](auto&& holds) { fromB = std::move(holds); });
    join.wait();
  }
  ASSERT_EQ(2u, fromA.size());
  ASSERT_EQ(1u, fromB.size());
  EXPECT_EQ("a", contents(fromA[1]));
  EXPECT_EQ("01", contents(fromB[0]));
  EXPECT_EQ(1u, counters->fileStats("a").batches);
  EXPECT_EQ(1u, counters->fileStats("b").batches);

  AcquireJoin failing;
  ByteRange outside[] = {{1, UINT64_MAX}};
  failing.acquire(a, outside, [](auto&&) { FAIL(); });
  failing.acquire(b, ranges, [](auto&&) { throw FileIOException("take failed"); });
  EXPECT_ANY_THROW(failing.wait());
  EXPECT_EQ(3u, counters->liveStats().holds);  // the failed take's holds released before wait() returned
  fromA.clear();
  fromB.clear();
}

TEST(LegacyReadBridgeTest, joinDestroyedWithoutWaitWaitsForItsBatches) {
  auto counters = std::make_shared<StrictStorageCounters>();
  auto gated = std::make_shared<GatedDirectory>(std::make_shared<RAMDir>(), 2, std::chrono::milliseconds(50));
  StrictDirectory dir(gated, counters);
  put(dir, "a");
  auto file = dir.openFile("a");
  std::vector<HeldRange> taken;
  ByteRange ranges[] = {{0, 2}};
  {
    AcquireJoin join;
    join.acquire(*file, ranges, [&](auto&& holds) { taken = std::move(holds); });
  }
  EXPECT_EQ(1u, taken.size());
  EXPECT_TRUE(gated->gate->timedOut());
}
