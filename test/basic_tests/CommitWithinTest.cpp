// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <chrono>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/index/IndexWriter.h"
#include "luxir/util/Signal.h"
#include "test/CollectionHelper.h"
#include "test/LuxirTest.h"
#include "test/SignalGate.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

using namespace std::chrono_literals;

bool waitForIds(CollectionHelper& helper, size_t count, std::chrono::milliseconds limit) {
  auto deadline = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < deadline) {
    if (allIds(helper).size() == count) return true;
    std::this_thread::sleep_for(10ms);
  }
  return allIds(helper).size() == count;
}

uint64_t commits(CollectionHelper& helper) {
  return helper.collection().getMetrics().counts().commits[(size_t)MetricOutcome::OK];
}

IndexResult addWithin(CollectionHelper& helper, const std::string& id, uint64_t withinMs) {
  CollectionHelper::UpdateBuilder request;
  request.add(flatdoc("id", id, "text_w", "commit within"));
  request.commitWithin(withinMs);
  return helper.submit(request);
}

}  // namespace

class CommitWithinTest : public LuxirTest {};

TEST_F(CommitWithinTest, defersAndCommitsByDeadline) {
  CollectionHelper helper("main");
  // The response must not wait for the deferred commit; visibility follows.
  ASSERT_TRUE(addWithin(helper, "d1", 100).success);
  EXPECT_TRUE(waitForIds(helper, 1, 10s));
}

TEST_F(CommitWithinTest, coalescesToOneCommitPerWindow) {
  CollectionHelper helper("main");
  uint64_t before = commits(helper);
  // No hour-long window closes during the test, so the last update's short window
  // is the one deadline, and its commit covers every pending update.
  constexpr size_t docs = 20;
  for (size_t i = 0; i + 1 < docs; i++) {
    ASSERT_TRUE(addWithin(helper, "d" + std::to_string(i), 3'600'000).success);
  }
  ASSERT_TRUE(addWithin(helper, "d" + std::to_string(docs - 1), 1).success);
  EXPECT_TRUE(waitForIds(helper, docs, 10s));
  // The commit counts once its stage ends, just after publication.
  auto deadline = std::chrono::steady_clock::now() + 10s;
  while (commits(helper) == before && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
  EXPECT_EQ(before + 1, commits(helper));
}

TEST_F(CommitWithinTest, explicitCommitSatisfiesPendingDeadline) {
  CollectionHelper helper("main");
  auto writer = helper.getIndexWriter();
  // A window beyond the steady clock's representable range: its deadline must
  // saturate (an overflow would wrap it into the past and commit at once), and
  // the deadline must never be what makes this visible.
  ASSERT_TRUE(addWithin(helper, "d1", (uint64_t)1 << 62).success);
  {
    std::lock_guard lock(writer->autoCommitMutex);
    EXPECT_GT(writer->autoCommitDeadline, DeadlineScheduler::Clock::now() + std::chrono::hours(24 * 365));
  }
  uint64_t before = commits(helper);
  writer->commit();
  EXPECT_EQ((std::vector<std::string>{"d1"}), allIds(helper));
  EXPECT_EQ(before + 1, commits(helper));
  // The satisfied deadline leaves nothing for a trailing auto-commit to do.
  std::lock_guard lock(writer->autoCommitMutex);
  EXPECT_FALSE(writer->autoCommitPending);
}

TEST_F(CommitWithinTest, updateDuringAutoCommitKeepsItsWindow) {
  CollectionHelper helper("main");
  // Hold the first auto-commit before publication while a second update with
  // its own short window arrives. Once the held commit publishes, the second
  // update's window has passed, so its commit must follow at once rather than
  // be paced like a failed commit's retry.
  std::promise<void> entered, release;
  auto releasedFuture = release.get_future().share();
  std::atomic<bool> first = true;
  Signal::listen("commitDataSync", [&](void*, void*, void*) -> void* {
    if (first.exchange(false)) {
      entered.set_value();
      releasedFuture.wait();
    }
    return nullptr;
  });
  ASSERT_TRUE(addWithin(helper, "d0", 1).success);
  entered.get_future().wait();
  auto start = std::chrono::steady_clock::now();
  std::thread late([&] { EXPECT_TRUE(addWithin(helper, "d1", 50).success); });
  std::this_thread::sleep_for(200ms);
  release.set_value();
  EXPECT_TRUE(waitForIds(helper, 2, 10s));
  auto elapsed = std::chrono::steady_clock::now() - start;
  late.join();
  Signal::unlisten("commitDataSync");
  EXPECT_LT(elapsed, 900ms);
}

// A commit sequenced ahead of an update cannot answer that update's window,
// even when it publishes after the window has passed.
TEST_F(CommitWithinTest, earlierCommitCannotAnswerALaterWindow) {
  LuxirConfig config;
  config.server.workers = 4;
  LuxirNode node(config);
  CollectionHelper helper(node);
  auto writer = helper.getIndexWriter();
  SignalGate sync("commitDataSync", 1, 2, writer.get());
  SignalGate initiated("initiateCommit");
  writer->commit([] {});  // ahead of every update below
  ASSERT_TRUE(sync.wait(1));
  ASSERT_TRUE(addWithin(helper, "a", 1).success);
  ASSERT_TRUE(initiated.wait(2));  // the auto-commit for a, ahead of b
  ASSERT_TRUE(addWithin(helper, "b", 10).success);
  sync.open(1);  // the explicit commit publishes; the auto-commit reaches its sync
  ASSERT_TRUE(sync.wait(2));
  std::this_thread::sleep_for(30ms);  // b's window passes
  ASSERT_TRUE(addWithin(helper, "c", 3'600'000).success);
  sync.open();
  // The auto-commit covers a; b's passed window commits b and c right after.
  EXPECT_TRUE(waitForIds(helper, 3, 3s));
}

// A failed auto-commit leaves its group to a retry a second later, and so
// does a failed retry. No window fires sooner: neither one still open when the
// commit fails nor one added while the retry waits.
TEST_F(CommitWithinTest, failedAutoCommitRetriesArePaced) {
  LuxirConfig config;
  config.server.workers = 4;
  LuxirNode node(config);
  CollectionHelper helper(node);
  auto writer = helper.getIndexWriter();
  SignalGate sync("commitDataSync", 1, 2, writer.get(), true);  // the first two fail
  ASSERT_TRUE(addWithin(helper, "a", 1).success);
  ASSERT_TRUE(sync.wait(1));
  ASSERT_TRUE(addWithin(helper, "b", 100).success);  // open when the commit fails
  auto start = std::chrono::steady_clock::now();
  sync.open();
  std::this_thread::sleep_for(200ms);
  ASSERT_TRUE(addWithin(helper, "c", 1).success);
  ASSERT_TRUE(sync.wait(2));
  EXPECT_GE(std::chrono::steady_clock::now() - start, 900ms);
  ASSERT_TRUE(sync.wait(3));
  EXPECT_GE(std::chrono::steady_clock::now() - start, 1800ms);
  EXPECT_TRUE(waitForIds(helper, 3, 10s));
}

// A longer window pending at the failure does not postpone the retry.
TEST_F(CommitWithinTest, failedAutoCommitRetryIgnoresLongerWindows) {
  LuxirConfig config;
  config.server.workers = 4;
  LuxirNode node(config);
  CollectionHelper helper(node);
  auto writer = helper.getIndexWriter();
  SignalGate sync("commitDataSync", 1, 1, writer.get(), true);  // the first fails
  ASSERT_TRUE(addWithin(helper, "a", 1).success);
  ASSERT_TRUE(sync.wait(1));
  ASSERT_TRUE(addWithin(helper, "b", 3'600'000).success);
  auto start = std::chrono::steady_clock::now();
  sync.open();
  EXPECT_TRUE(waitForIds(helper, 2, 5s));
  EXPECT_GE(std::chrono::steady_clock::now() - start, 900ms);
}

}  // namespace luxir::test
