// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/util/TimedMutex.h"
#include <gtest/gtest.h>
#include <chrono>
#include <latch>
#include <mutex>
#include <string_view>
#include <thread>

namespace luxir {

// A hold past the long threshold is counted and attributed to its site; the
// locker that waited behind it records a wait.
TEST(TimedMutexTest, recordsHoldsWaitsAndTheLongestHoldsSite) {
  TimedMutex mutex;
  std::latch held(1);
  std::thread holder([&] {
    TimedMutex::Site site("slow");
    std::lock_guard lock(mutex);
    held.count_down();
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
  });
  held.wait();
  EXPECT_FALSE(mutex.heldByCurrentThread());
  {
    std::lock_guard lock(mutex);
    EXPECT_TRUE(mutex.heldByCurrentThread());
  }
  holder.join();
  EXPECT_FALSE(mutex.heldByCurrentThread());

  std::lock_guard lock(mutex);
  const auto& counts = mutex.countsLocked();
  EXPECT_EQ(2u, counts.holds.count);
  EXPECT_EQ(1u, counts.holds.longCount);
  EXPECT_GE(counts.holds.maxNanos, TimedMutex::LONG_NANOS);
  EXPECT_EQ(std::string_view("slow"), std::string_view(counts.maxHoldSite));
  EXPECT_EQ(1u, counts.waits.count);
  EXPECT_GT(counts.waits.nanos, 0u);
  uint64_t bucketed = 0;
  for (auto n : counts.holds.buckets) bucketed += n;
  EXPECT_EQ(counts.holds.count, bucketed);
}

} // namespace luxir
