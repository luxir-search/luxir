// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <atomic>

#include "luxir/index/MergeReservations.h"

using namespace luxir;

TEST(IndexRamBudgetTest, hundredMillionInvertedRowsRefusePlacementBeforeAllocating) {
  IndexRamBudget pool(256LL << 20);
  MergeReservations reserves(pool);
  try {
    reserves.reservePermutation(100000000);
    FAIL() << "expected the forward permutation to exceed the configured cap";
  } catch (const MergeBudgetLimit& error) {
    EXPECT_EQ(400000000, error.required);
    EXPECT_EQ(256LL << 20, error.limit);
    EXPECT_EQ("index_sort_order_budget", error.code);
  }
  EXPECT_EQ(0, pool.reservedBytes());
}

TEST(IndexRamBudgetTest, completionKeepsTheFieldLeaseForTheOverlay) {
  IndexRamBudget pool(100);
  auto first = pool.registerMergeDemand([] {});
  auto second = pool.registerMergeDemand([] {});
  first.publish(100, 100);
  second.publish(100, 100);
  {
    MergeReservations merge(pool);
    merge.resume(first);
    merge.require(merge.output, 100);
    auto field = merge.output.splitWork(80);
    merge.returnWork(field);
    MergeReservations other(pool);
    EXPECT_THROW(other.resume(second), MergeBudgetBusy);
    merge.require(merge.workspace, 80);
    EXPECT_EQ(100, pool.reservedBytes());
  }
  MergeReservations other(pool);
  other.resume(second);
  EXPECT_EQ(100, other.credit.size());
}

TEST(IndexRamBudgetTest, UnlimitedBudgetAlwaysAcquires) {
  IndexRamBudget budget;

  EXPECT_TRUE(budget.tryAcquire(1024));
  EXPECT_TRUE(budget.tryAcquire(2048));
  EXPECT_EQ(3072, budget.reservedBytes());

  budget.release(1024);
  budget.release(2048);
  EXPECT_EQ(0, budget.reservedBytes());
}

TEST(IndexRamBudgetTest, TryAcquireRespectsTotal) {
  IndexRamBudget budget(10);

  EXPECT_TRUE(budget.tryAcquire(6));
  EXPECT_FALSE(budget.tryAcquire(5));
  EXPECT_EQ(6, budget.reservedBytes());

  budget.release(6);
  EXPECT_TRUE(budget.tryAcquire(10));
  budget.release(10);
}

TEST(IndexRamBudgetTest, ForceAcquireAllowsBoundedOverdraft) {
  IndexRamBudget budget(10);

  auto guard = budget.forceAcquire(25);
  EXPECT_EQ(25, budget.reservedBytes());
  EXPECT_FALSE(budget.tryAcquire(1));

  guard.release();
  EXPECT_EQ(0, budget.reservedBytes());
}

TEST(IndexRamBudgetTest, GuardReleasesOnDestructionAndMove) {
  IndexRamBudget budget(10);

  {
    auto guard = budget.tryAcquireGuard(7);
    ASSERT_TRUE(guard.has_value());
    EXPECT_EQ(7, budget.reservedBytes());

    IndexRamBudget::Guard moved = std::move(*guard);
    EXPECT_EQ(7, budget.reservedBytes());
  }

  EXPECT_EQ(0, budget.reservedBytes());
  EXPECT_TRUE(budget.tryAcquire(10));
  budget.release(10);
}

TEST(IndexRamBudgetTest, GuardForceResizeReportsOverBudget) {
  IndexRamBudget budget(10);
  IndexRamBudget::Guard guard(budget, 0);

  EXPECT_FALSE(guard.forceResize(8));
  EXPECT_EQ(8, budget.reservedBytes());
  EXPECT_TRUE(guard.forceResize(25)); // overdraws like forceAcquire
  EXPECT_EQ(25, budget.reservedBytes());
  EXPECT_FALSE(guard.forceResize(3));
  EXPECT_EQ(3, budget.reservedBytes());

  guard.release();
  EXPECT_EQ(0, budget.reservedBytes());

  IndexRamBudget uncapped;
  IndexRamBudget::Guard unGuard(uncapped, 0);
  EXPECT_FALSE(unGuard.forceResize(1 << 30)); // uncapped never reports over
}

TEST(IndexRamBudgetTest, GuardResizeIsAtomic) {
  IndexRamBudget budget(10);
  auto guard = budget.tryAcquireGuard(4);
  ASSERT_TRUE(guard.has_value());

  EXPECT_TRUE(guard->tryResize(8));
  EXPECT_EQ(8, budget.reservedBytes());
  EXPECT_FALSE(guard->tryResize(11));
  EXPECT_EQ(8, budget.reservedBytes());
  EXPECT_TRUE(guard->tryResize(3));
  EXPECT_EQ(3, budget.reservedBytes());
}

TEST(IndexRamBudgetTest, MergeDemandAggregatesCapsAndUnregisters) {
  IndexRamBudget budget(10);
  std::atomic<int> pressurePings = 0;
  auto pressure = budget.registerPressureListener([&]() {
    pressurePings.fetch_add(1, std::memory_order_relaxed);
  });
  auto first = budget.registerMergeDemand([]() {});
  auto second = budget.registerMergeDemand([]() {});
  auto guard = budget.tryAcquireGuard(6);
  ASSERT_TRUE(guard.has_value());

  first.publish(3);
  EXPECT_EQ(3, budget.pendingMergeDemandBytes());
  EXPECT_FALSE(budget.pressureNeeded());

  second.publish(8);
  EXPECT_EQ(10, budget.pendingMergeDemandBytes());
  EXPECT_TRUE(budget.pressureNeeded());
  EXPECT_FALSE(budget.needsImmediateRelief());
  EXPECT_GT(pressurePings.load(std::memory_order_relaxed), 0);

  first.reset();
  EXPECT_EQ(8, budget.pendingMergeDemandBytes());
  second.publish(0);
  EXPECT_EQ(0, budget.pendingMergeDemandBytes());
  EXPECT_FALSE(budget.pressureNeeded());
}

// Demand claims at most half the pool from inverters: a whole-pool demand
// sheds them only once they hold more than the other half.
TEST(IndexRamBudgetTest, MergeDemandPressureCappedAtHalfBudget) {
  IndexRamBudget budget(10);
  auto demand = budget.registerMergeDemand([]() {});
  demand.publish(100);
  auto guard = budget.tryAcquireGuard(5);
  ASSERT_TRUE(guard.has_value());
  EXPECT_FALSE(budget.pressureNeeded());
  EXPECT_TRUE(guard->tryResize(6));
  EXPECT_TRUE(budget.pressureNeeded());
  EXPECT_FALSE(budget.needsImmediateRelief());
  guard->forceResize(11);
  EXPECT_TRUE(budget.needsImmediateRelief());
}

TEST(IndexRamBudgetTest, CompletionWaitsForActualReleaseOfTheIdleInverter) {
  IndexRamBudget budget(256);
  auto idle = budget.forceAcquire(96);
  int wakes = 0;
  auto merge = budget.registerMergeDemand([&] { ++wakes; });
  merge.publish(200, 200);
  EXPECT_FALSE(budget.needsImmediateRelief());
  EXPECT_TRUE(budget.needsCompletionSpace());
  ASSERT_TRUE(idle.tryMarkDrainingForPressure());
  EXPECT_FALSE(budget.needsImmediateRelief());
  EXPECT_EQ(0, wakes);
  idle.release();
  EXPECT_EQ(1, wakes);
  ASSERT_TRUE(budget.tryAcquireGuard(200));
}

TEST(IndexRamBudgetTest, DrainingDiscountsPressureUntilReservationRelease) {
  IndexRamBudget budget(10);
  std::atomic<int> admissionPings = 0;
  auto demand = budget.registerMergeDemand([&]() {
    admissionPings.fetch_add(1, std::memory_order_relaxed);
    EXPECT_FALSE(budget.pressureNeeded());
  });
  auto guard = budget.tryAcquireGuard(10);
  ASSERT_TRUE(guard.has_value());

  demand.publish(5);
  EXPECT_TRUE(budget.pressureNeeded());
  EXPECT_TRUE(guard->tryMarkDrainingForPressure());
  EXPECT_EQ(10, budget.reservedBytes());
  EXPECT_EQ(10, budget.drainingBytesCount());
  EXPECT_FALSE(budget.pressureNeeded());

  guard->release();
  EXPECT_EQ(0, budget.reservedBytes());
  EXPECT_EQ(0, budget.drainingBytesCount());
  EXPECT_EQ(1, admissionPings.load(std::memory_order_relaxed));
}

TEST(IndexRamBudgetTest, DrainingGrowthCountsForAdmissionNotPressure) {
  IndexRamBudget budget(10);
  std::atomic<int> admissionPings = 0;
  std::atomic<int> pressurePings = 0;
  auto demand = budget.registerMergeDemand([&]() { admissionPings.fetch_add(1, std::memory_order_relaxed); });
  auto pressure = budget.registerPressureListener([&]() { pressurePings.fetch_add(1, std::memory_order_relaxed); });
  demand.publish(2);
  auto guard = budget.forceAcquire(8);
  guard.markDraining();

  guard.adjustSize(5);
  EXPECT_EQ(13, guard.size());
  EXPECT_EQ(13, budget.reservedBytes());
  EXPECT_EQ(13, budget.drainingBytesCount());
  EXPECT_FALSE(budget.pressureNeeded());
  EXPECT_FALSE(budget.tryAcquireGuard(2).has_value());
  EXPECT_EQ(0, admissionPings.load(std::memory_order_relaxed));
  EXPECT_EQ(0, pressurePings.load(std::memory_order_relaxed));

  guard.release();
  EXPECT_EQ(0, budget.reservedBytes());
  EXPECT_EQ(0, budget.drainingBytesCount());
  EXPECT_EQ(1, admissionPings.load(std::memory_order_relaxed));
  EXPECT_EQ(0, pressurePings.load(std::memory_order_relaxed));
}

TEST(IndexRamBudgetTest, PartialDrainingTransfersRetainedDeletes) {
  IndexRamBudget budget(80);
  auto inverter = budget.forceAcquire(100);
  inverter.markDraining(60);
  inverter.adjustSize(20);
  EXPECT_EQ(60, budget.drainingBytesCount());
  inverter.clearDraining();
  EXPECT_EQ(0, budget.drainingBytesCount());
  EXPECT_TRUE(budget.pressureNeeded());
  EXPECT_TRUE(inverter.tryMarkDrainingForPressure(60));
  auto packet = inverter.transferToRetainedDeletes(60);
  auto moved = std::move(packet);
  EXPECT_EQ(60, moved.size());
  EXPECT_EQ(120, budget.reservedBytes());
  EXPECT_EQ(60, budget.drainingBytesCount());
  EXPECT_EQ(60, budget.retainedDeleteBytesCount());
  EXPECT_FALSE(budget.tryAcquire(1));
  EXPECT_FALSE(budget.pressureNeeded());
  inverter.release();
  EXPECT_EQ(60, budget.reservedBytes());
  EXPECT_EQ(0, budget.drainingBytesCount());
  moved.release();
  EXPECT_EQ(0, budget.retainedDeleteBytesCount());
  EXPECT_EQ(0, budget.reservedBytes());
}

TEST(IndexRamBudgetTest, RetainedDeleteTransferSizeMismatch) {
  for (int64_t actual : {40, 80}) {
    IndexRamBudget budget(100);
    auto inverter = budget.forceAcquire(100);
    inverter.markDraining(60);
    inverter.adjustSize(20);
    auto packet = inverter.transferToRetainedDeletes(actual);
    EXPECT_EQ(actual, packet.size());
    EXPECT_EQ(actual, budget.retainedDeleteBytesCount());
    EXPECT_EQ(120 + std::max((int64_t)0, actual - 60), budget.reservedBytes());
    EXPECT_EQ(60, budget.drainingBytesCount());
    EXPECT_EQ(120 - std::min(actual, (int64_t)60), inverter.size());
    inverter.release();
    EXPECT_EQ(0, budget.drainingBytesCount());
    EXPECT_EQ(actual, budget.reservedBytes());
    packet.release();
    EXPECT_EQ(0, budget.reservedBytes());
    EXPECT_EQ(0, budget.retainedDeleteBytesCount());
  }
}

TEST(IndexRamBudgetTest, liveDeleteBytesCountTwiceForPressure) {
  IndexRamBudget budget(100);
  auto inverter = budget.forceAcquire(0);
  inverter.forceResize(60, 30);
  EXPECT_EQ(60, budget.reservedBytes());
  EXPECT_EQ(30, budget.liveDeleteBytesCount());
  EXPECT_FALSE(budget.pressureNeeded());
  inverter.forceResize(80, 30);
  EXPECT_FALSE(budget.overBudget());
  EXPECT_TRUE(budget.pressureNeeded());

  // Draining hands the packet to plain reservations, so it counts once.
  EXPECT_TRUE(inverter.tryMarkDrainingForPressure(30));
  EXPECT_EQ(0, budget.liveDeleteBytesCount());
  EXPECT_FALSE(budget.pressureNeeded());
  inverter.clearDraining();
  EXPECT_EQ(30, budget.liveDeleteBytesCount());
  inverter.release();
  EXPECT_EQ(0, budget.liveDeleteBytesCount());
  EXPECT_EQ(0, budget.reservedBytes());
}

TEST(IndexRamBudgetTest, retirablePacketsLeavePressureNotAdmission) {
  IndexRamBudget budget(100);
  auto inverter = budget.forceAcquire(80);
  inverter.markDraining(80);
  auto packet = inverter.transferToRetainedDeletes(80);
  inverter.release();
  auto other = budget.forceAcquire(40);
  EXPECT_TRUE(budget.pressureNeeded());
  packet.markRetirable();
  packet.markRetirable();
  EXPECT_EQ(80, budget.retirableDeleteBytesCount());
  EXPECT_TRUE(budget.overBudget());
  EXPECT_FALSE(budget.pressureNeeded());
  packet.release();
  EXPECT_EQ(0, budget.retirableDeleteBytesCount());
  EXPECT_EQ(0, budget.retainedDeleteBytesCount());
  EXPECT_EQ(40, budget.reservedBytes());
}
