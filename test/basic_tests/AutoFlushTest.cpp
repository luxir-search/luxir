// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Inverter auto-flush: the size-based flush is checked ONCE per update message, at
// the end of the batch (never mid-request). A whole message stays in one inverter,
// so within-request id overwrites stay correct; a non-stop stream is byte-batched
// into many messages that accumulate in the reused idle inverter, and the
// per-message check flushes it once it grows past a cap. Mid-request flush is
// rejected because it splits a request's shared updateVersion across segments and
// breaks version-gated overwrite deletes. See ProtoUpdateMessage.cpp.

#include "test/StorageTestUtils.h"
#include <gtest/gtest.h>

#include <chrono>
#include <latch>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "luxir/index/IndexRamBudget.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/index/MergeCostModel.h"
#include "luxir/schema/Schema.h"
#include "luxir/server/Stats.h"
#include "luxir/search/IndexReader.h"
#include "luxir/store/Directory.h"
#include "luxir/util/Signal.h"
#include "luxir/util/luxir_util.h"
#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SignalGate.h"

using namespace luxir;
using namespace luxir::test;

class AutoFlushTest : public LuxirTest {};

namespace {
// Restores an IndexWriter's auto-flush caps on scope exit. Tests share the "main"
// collection and clear() does not reset the caps, so a tiny test cap must be undone
// or it starves later tests' segments.
struct CapGuard {
  std::shared_ptr<IndexWriter> iw;
  size_t ram;
  size_t docs;
  size_t floor;
  explicit CapGuard(std::shared_ptr<IndexWriter> w)
    : iw(std::move(w)), ram(iw->perInverterRamBytes), docs(iw->perInverterMaxDocs),
      floor(iw->pressureFlushFloorBytes) {}
  ~CapGuard() {
    iw->perInverterRamBytes = ram;
    iw->perInverterMaxDocs = docs;
    iw->pressureFlushFloorBytes = floor;
  }
};

// Restores the node-wide IndexRamBudget cap on scope exit (the node is shared
// across tests).
struct BudgetTotalGuard {
  IndexRamBudget& budget;
  int64_t saved;
  explicit BudgetTotalGuard(IndexRamBudget& b) : budget(b), saved(b.totalBytes()) {}
  ~BudgetTotalGuard() { budget.setTotalBytes(saved); }
};

// An uncapped budget runs no delete passes, so packets wait for a commit.
void holdDeletePasses(LuxirNode& node) { node.getIndexRamBudget().setTotalBytes(0); }
}  // namespace

// A single update message never splits mid-request, even far past the cap: it lands
// in ONE segment, and a duplicate id within the message is overwritten in memory
// (straddling would-be flush boundaries). If the request were split, the two copies
// would share one updateVersion and the earlier one could not be superseded.
TEST_F(AutoFlushTest, completionCanClaimAQuietInverterBelowThePressureFloor) {
  LuxirNode node;
  CollectionHelper h(node);
  auto w = h.getIndexWriter();
  auto& budget = node.getIndexRamBudget();
  budget.setTotalBytes(256LL << 20);
  auto& victim = w->obtainInverter();
  auto& busy = w->obtainInverter();
  auto& text = victim.getIndexHandler("body_t");
  victim.startDoc();
  text.index(victim, "pending");
  victim.finishDoc();
  victim.pool.alloc(3 << 20);
  w->releaseInverter(victim);
  ASSERT_LT(victim.ramGuard.size(), 4 << 20);
  SignalGate flushed("flushInstalled", 0, 0, w.get());
  auto claim = budget.registerMergeDemand([] {});
  claim.publish(254LL << 20, 254LL << 20);
  w->testDrain();
  EXPECT_TRUE(flushed.calls().empty());
  std::atomic<int> wakes = 0;
  Signal::listen("rejectDeadlineWake", [&](void* target, void*, void*) -> void* {
    return target == w.get() && ++wakes == 1 ? target : nullptr;
  });
  auto clear = scope_guard([] { Signal::unlisten("rejectDeadlineWake"); });
  w->releaseInverter(busy);
  ASSERT_TRUE(flushed.wait());
  EXPECT_GE(wakes.load(), 2);
  claim.publish(0);
  w->testDrain();
  EXPECT_EQ(1u, flushed.calls().size());
}

TEST_F(AutoFlushTest, singleMessageKeptWholeAndOverwritesResolve) {
  CollectionHelper helper;
  CapGuard capGuard(helper.getIndexWriter());
  helper.getIndexWriter()->perInverterMaxDocs = 5;  // tiny cap: a split, if it happened, would be visible

  const int nDocs = 23;
  std::vector<Doc> docs;
  for (int i = 0; i < nDocs; i++) {
    // Two docs (indices 1 and 17, straddling the 5/10/15 would-be flush points) reuse id "dup".
    std::string id = (i == 1 || i == 17) ? "dup" : ("id" + std::to_string(i));
    docs.push_back(flatdoc("id", id, "foo_w", "brown fox jumped"));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);  // one message, overwrite mode

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(reader->segments().size(), 1u)
      << "a single message must stay in one inverter/segment (no mid-request flush)";

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->topDocs("q").allQuery().withStats().limit(100);
  req->execute();
  ASSERT_OK(req);
  // 23 docs, two share id "dup" -> 22 unique live docs (the earlier "dup" was overwritten).
  EXPECT_EQ(req->getMatchCount("q"), nDocs - 1);
}

// A non-stop stream is many small messages that accumulate in the reused idle
// inverter; the per-message end-of-batch check flushes it once it passes the cap,
// so a run of small messages produces multiple bounded segments.
TEST_F(AutoFlushTest, accumulationAcrossMessagesFlushesAtBoundaries) {
  CollectionHelper helper;
  CapGuard capGuard(helper.getIndexWriter());
  helper.getIndexWriter()->perInverterMaxDocs = 5;

  const int nDocs = 24;
  for (int i = 0; i < nDocs; i++) {
    // One doc per message, no commit: each message reuses+grows the same idle inverter.
    helper.index(flatdoc("id", "id" + std::to_string(i), "foo_w", "brown fox jumped"),
                 UpdateMessage::NO_COMMIT);
  }
  helper.commit();

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  EXPECT_GT(reader->segments().size(), 1u)
      << "per-message flush should bound accumulation into multiple segments";

  int64_t totalDocs = 0;
  for (const auto& seg : reader->segments()) totalDocs += seg.maxDoc();
  EXPECT_EQ(totalDocs, nDocs);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->topDocs("q").allQuery().withStats().limit(100);
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(req->getMatchCount("q"), nDocs);
}

TEST_F(AutoFlushTest, deleteOnlyGrowthAccountsAndFlushes) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  auto& budget = node.getIndexRamBudget();
  holdDeletePasses(node);
  iw->deleteOnlyFlushFloor = 1;
  std::vector<Doc> base;
  for (int i = 0; i < 1088; i++) base.push_back(flatdoc("id", std::to_string(i)));
  ASSERT_TRUE(helper.indexAll(base, UpdateMessage::COMMIT).success);
  EXPECT_EQ(34, iw->stats(false).deleteOnlyFlushCap);
  ASSERT_TRUE(helper.deleteById("repeat").success);
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(1, iw->idleInverters.size());
  auto* inverter = iw->idleInverters.begin()->first;
  size_t initialSize = inverter->memSize();
  int64_t initialReserved = budget.reservedBytes();
  for (int i = 0; i < 32; i++) {
    ASSERT_TRUE(helper.deleteByIds({"repeat", std::string(100, 'x') + std::to_string(i)}).success);
  }
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(1, iw->idleInverters.size());
  EXPECT_EQ(inverter, iw->idleInverters.begin()->first);
  EXPECT_GT(inverter->memSize(), initialSize);
  EXPECT_GT(budget.reservedBytes(), initialReserved);
  ASSERT_TRUE(helper.deleteById(std::string(100, 'y')).success);
  iw->updateGraph->wait_for_all();
  EXPECT_FALSE(iw->pendingDeletes.empty());
  EXPECT_EQ(1, iw->segInfos.size());
  EXPECT_EQ(1, iw->stats(false).deleteOnlyKneeFlushes);
}

TEST_F(AutoFlushTest, retainedDeletesTransferWithoutDraining) {
  for (int shape : {0, 1, 2, 3}) {
    SCOPED_TRACE(shape); // overwrite-only, delete-only, overwrite+delete, mixed
    LuxirNode node;
    CollectionHelper helper(node);
    auto iw = helper.getIndexWriter();
    auto& budget = node.getIndexRamBudget();
    holdDeletePasses(node);
    if (shape != 1) {
      ASSERT_TRUE(helper.index(flatdoc("id", std::string(200, 'a')), UpdateMessage::NO_COMMIT).success);
    }
    if (shape == 3) {
      ASSERT_TRUE(helper.index(flatdoc("id", std::string(100, 'x')), UpdateMessage::NO_COMMIT).success);
    }
    if (shape != 0) {
      ASSERT_TRUE(helper.deleteById("absent").success);
    }
    iw->updateGraph->wait_for_all();
    ASSERT_EQ(1, iw->idleInverters.size());
    auto& inverter = iw->obtainInverter(iw->idleInverters.begin()->first->currVersion);
    int64_t packetBytes = (int64_t)inverter.retainedDeleteBytes();
    int64_t before = budget.reservedBytes();
    std::latch started(1), release(1);
    auto cleanup = scope_guard([&] {
      if (!release.try_wait()) release.count_down();
      iw->updateGraph->wait_for_all();
      Signal::unlisten("segmentFlushBody");
    });
    Signal::listen("segmentFlushBody", [&](void* source, void*, void*) -> void* {
      if (source == &inverter) { started.count_down(); release.wait(); }
      return nullptr;
    });
    iw->releaseInverter(inverter, true);
    started.wait();
    EXPECT_EQ(before, budget.reservedBytes());
    EXPECT_EQ(before - packetBytes, budget.drainingBytesCount());
    release.count_down();
    iw->updateGraph->wait_for_all();
    Signal::unlisten("segmentFlushBody");
    ASSERT_EQ(1, iw->pendingDeletes.size());
    const auto& packet = **iw->pendingDeletes.deletes.begin();
    ASSERT_EQ(1, packet.lists().size());
    EXPECT_EQ(shape == 3 ? 3 : shape == 2 ? 2 : 1, packet.lists()[0].size());
    EXPECT_GT(packet.getSmallestVersion(), 0);
    EXPECT_EQ(packetBytes, packet.memSize());
    EXPECT_EQ(packetBytes, budget.retainedDeleteBytesCount());
    EXPECT_EQ(packetBytes, budget.reservedBytes());
    EXPECT_EQ(packetBytes, iw->stats(false).retainedDeleteBytes);
    helper.commit();
    iw->updateGraph->wait_for_all();
    EXPECT_EQ(0, budget.retainedDeleteBytesCount());
    EXPECT_EQ(0, budget.reservedBytes());
  }
}

TEST_F(AutoFlushTest, rollbackRetainedDeleteAccounting) {
  for (bool priorWrites : {false, true}) {
    LuxirNode node;
    CollectionHelper helper(node);
    auto iw = helper.getIndexWriter();
    auto& budget = node.getIndexRamBudget();
    holdDeletePasses(node);
    if (priorWrites) {
      ASSERT_TRUE(helper.index(flatdoc("id", "old"), UpdateMessage::NO_COMMIT).success);
      ASSERT_TRUE(helper.deleteById("absent").success);
    }
    CollectionHelper::UpdateBuilder request;
    request.add(flatdoc("id", "new")).add(flatdoc("id", "old"))
        .add(flatdoc("id", "bad", "no_such_field", "fail"))
        .allOrNone();
    if (priorWrites) request.remove("absent").remove("rolled-back");
    EXPECT_FALSE(helper.submit(request).success);
    auto& inverter = iw->obtainInverter();
    iw->releaseInverter(inverter, true);
    iw->updateGraph->wait_for_all();
    if (priorWrites) {
      ASSERT_EQ(1, iw->pendingDeletes.size());
      EXPECT_EQ((*iw->pendingDeletes.deletes.begin())->memSize(), budget.retainedDeleteBytesCount());
    } else {
      EXPECT_TRUE(iw->pendingDeletes.empty());
      EXPECT_EQ(0, budget.retainedDeleteBytesCount());
      EXPECT_EQ(0, budget.reservedBytes());
    }
  }
}

TEST_F(AutoFlushTest, retainedDeleteStatsReachApi) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  holdDeletePasses(node);
  iw->perInverterRamBytes = 1;
  ASSERT_TRUE(helper.deleteById("absent").success);
  iw->updateGraph->wait_for_all();
  uint64_t bytes = (uint64_t)node.getIndexRamBudget().retainedDeleteBytesCount();
  ASSERT_GT(bytes, 0);
  api::StatsRequest request;
  request.collections = true;
  api::StatsResponse response;
  std::pmr::monotonic_buffer_resource resource;
  gatherStats(node, request, response, resource);
  EXPECT_EQ(bytes, response.memory->indexing_budget.retained_delete_bytes);
  EXPECT_EQ(bytes, response.collections[0].shards[0].index.retained_delete_bytes);
}

// The delete inverter is larger, but its flush frees RAM only once a pass retires
// its packet. Shedding the docs inverter alone meets the target, so it stays.
TEST_F(AutoFlushTest, pressurePrefersImmediateRelief) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  auto& budget = node.getIndexRamBudget();
  auto& deletes = iw->obtainInverter(1);
  for (int i = 0; i < 1000; i++) deletes.deleteId(std::string(100, 'x') + std::to_string(i), 1);
  auto& docs = iw->obtainInverter(1);
  auto& text = docs.getIndexHandler("text_w");
  docs.startDoc();
  text.index(docs, "reclaimable text");
  docs.finishDoc();
  size_t relief = deletes.memSize() - deletes.retainedDeleteBytes();
  docs.pool.alloc(relief + 16384);
  iw->pressureFlushFloorBytes = relief + 1;
  ASSERT_GT(docs.memSize(), iw->pressureFlushFloorBytes);
  ASSERT_GT(deletes.memSize(), docs.memSize());
  iw->releaseInverter(deletes);
  iw->releaseInverter(docs);
  budget.setTotalBytes(budget.reservedBytes() + budget.liveDeleteBytesCount() - (int64_t)docs.memSize() / 2);
  iw->updateGraph->wait_for_all();
  EXPECT_TRUE(iw->idleInverters.contains(&deletes));
  EXPECT_TRUE(iw->pendingDeletes.empty());
  EXPECT_EQ(1, iw->segInfos.size());
  budget.setTotalBytes(0);
}

// An inverter's delete bytes outlive its flush as a packet while its successor
// refills, so pressure sheds it once both would not fit, before reservations do.
TEST_F(AutoFlushTest, pressureCountsPacketLeftBehind) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  auto& budget = node.getIndexRamBudget();
  iw->pressureFlushFloorBytes = 1;
  std::vector<Doc> docs;
  for (int i = 0; i < 2000; i++) docs.push_back(flatdoc("id", std::string(100, 'x') + std::to_string(i)));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::NO_COMMIT).success);
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(0, iw->segInfos.size());
  int64_t deletes = budget.liveDeleteBytesCount();
  ASSERT_GT(deletes, 0);
  budget.setTotalBytes(budget.reservedBytes() + deletes / 2);
  EXPECT_FALSE(budget.overBudget());
  iw->updateGraph->wait_for_all();
  EXPECT_EQ(1, iw->segInfos.size());
  EXPECT_EQ(0, budget.liveDeleteBytesCount());
  budget.setTotalBytes(0);
}

// Unique ids with overwrite on and no commit: no id collides, but every flush
// leaves a packet holding the inverter's whole id hash. Delete passes retire
// them, so the bytes held stay a small fraction of those fed.
TEST_F(AutoFlushTest, uniqueOverwritesRetireWithoutCommit) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  auto& budget = node.getIndexRamBudget();
  iw->setMergeFactor(INT32_MAX); // a quiet policy merge can publish a commit
  auto commits = [&] { return helper.collection().getMetrics().counts().commits[(size_t)MetricOutcome::OK]; };
  const auto initialCommits = commits();
  iw->perInverterRamBytes = 1; // every batch flushes
  int64_t peak = 0;
  std::vector<Doc> batch(500, flatdoc("id", std::string()));
  int64_t sent = 0;
  auto sendBatch = [&] {
    for (auto& doc : batch) std::get<std::string>(doc[0].val) = std::to_string(sent++);
    return helper.indexAll(batch, UpdateMessage::NO_COMMIT).success;
  };
  {
    SignalGate installs("beforeFlushInstall", 1, 2), retired("deletePassFinished", 0, 0, iw.get());
    ASSERT_TRUE(sendBatch());
    ASSERT_TRUE(installs.wait());
    ASSERT_TRUE(sendBatch());
    ASSERT_TRUE(installs.wait(2));
    installs.open(1);
    ASSERT_TRUE(retired.wait());
    auto progress = iw->stats(false, false);
    EXPECT_EQ(batch.size(), progress.deletePassNewFacts);
    EXPECT_GT(progress.deletePassRetiredBytes, 0u);
  }
  while (sent < scaleTestWork(25'000)) {
    ASSERT_TRUE(sendBatch());
    peak = std::max(peak, budget.retainedDeleteBytesCount());
    if (sent % (5 * batch.size())) continue;
    iw->testDrain();
    ASSERT_EQ(0, budget.retainedDeleteBytesCount());
    ASSERT_EQ((uint64_t)sent, iw->stats(false, false).deletePassNewFacts);
  }
  auto stats = iw->stats(false, false);
  EXPECT_EQ(initialCommits, commits());
  EXPECT_GT((int64_t)stats.deletePassRetiredBytes, 8 * peak);
  helper.commit();
}

// An inverter whose memory is nearly all overwrite ids frees almost nothing at its
// flush, but the flush turns that hash into a packet the next delete pass retires.
// With nothing else to shed, pressure flushes it.
TEST_F(AutoFlushTest, pressureShedsIdHeavyInverter) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  std::vector<Doc> docs;
  for (int i = 0; i < 2000; i++) docs.push_back(flatdoc("id", std::string(100, 'x') + std::to_string(i)));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::NO_COMMIT).success);
  iw->updateGraph->wait_for_all();
  ASSERT_EQ(1, iw->idleInverters.size());
  auto* inverter = iw->idleInverters.begin()->first;
  iw->pressureFlushFloorBytes = inverter->memSize() / 2;
  ASSERT_LT(inverter->memSize() - inverter->retainedDeleteBytes(), iw->pressureFlushFloorBytes);
  node.getIndexRamBudget().setTotalBytes(1);
  iw->updateGraph->wait_for_all();
  EXPECT_TRUE(iw->idleInverters.empty());
  EXPECT_EQ(1, iw->segInfos.size());
  node.getIndexRamBudget().setTotalBytes(0);
}

// Of two id-heavy inverters only the older one pins the delete frontier: the
// younger one's packet would wait for it anyway. Pressure that one flush meets
// sheds the older, though it is smaller.
TEST_F(AutoFlushTest, pressureShedsOldestIdHeavyInverter) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  auto& budget = node.getIndexRamBudget();
  auto fill = [](Inverter& inverter, int docs, char c) {
    inverter.overwrite = true;
    for (int i = 0; i < docs; i++) {
      inverter.startDoc();
      inverter.getIndexHandler("id").index(inverter, std::string(100, c) + std::to_string(i));
      inverter.finishDoc();
    }
  };
  auto& older = iw->obtainInverter(1);
  fill(older, 1000, 'a');
  auto& younger = iw->obtainInverter(2);
  fill(younger, 3000, 'b');
  iw->releaseInverter(older);
  iw->releaseInverter(younger);
  // Above both inverters' immediate relief, so only the deferred tier can pick either.
  iw->pressureFlushFloorBytes = std::max(older.memSize() - older.retainedDeleteBytes(),
                                         younger.memSize() - younger.retainedDeleteBytes()) + 1;
  ASSERT_LE(iw->pressureFlushFloorBytes, older.memSize());
  ASSERT_GT(younger.memSize(), older.memSize());
  budget.setTotalBytes(budget.reservedBytes() + budget.liveDeleteBytesCount() - (int64_t)older.memSize() / 2);
  iw->updateGraph->wait_for_all();
  EXPECT_EQ(1, iw->idleInverters.size());
  EXPECT_TRUE(iw->idleInverters.contains(&younger));
  EXPECT_EQ(1, iw->segInfos.size());
  budget.setTotalBytes(0);
}

// With the inverter cap far above the budget, only pressure bounds an inverter whose
// memory is nearly all overwrite ids. Retirable packets are left out, as pressure
// leaves them out: the next pass frees them.
TEST_F(AutoFlushTest, uniqueOverwritesAboveInverterCapStayInBudget) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  auto& budget = node.getIndexRamBudget();
  int64_t total = 512 << 10;
  iw->perInverterRamBytes = 64 << 20;
  iw->pressureFlushFloorBytes = total / 16; // the default floor is above this budget
  budget.setTotalBytes(total);
  int64_t peak = 0;
  std::vector<Doc> batch(500, flatdoc("id", std::string()));
  for (int64_t done = 0; done < scaleTestWork(100'000); done += (int64_t)batch.size()) {
    for (size_t i = 0; i < batch.size(); i++) std::get<std::string>(batch[i][0].val) = std::to_string(done + (int64_t)i);
    ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::NO_COMMIT).success);
    peak = std::max(peak, budget.liveDeleteBytesCount() + budget.retainedDeleteBytesCount()
                              - budget.retirableDeleteBytesCount());
  }
  EXPECT_LE(peak, 2 * total);
  helper.commit();
}

// Waits for the budget's reservations to drain back to at most `bound` (the
// last inverter is destroyed shortly AFTER its flush is observable, so a
// post-commit check must poll).
static void awaitDrain(IndexRamBudget& budget, int64_t bound) {
  for (int i = 0; i < 5000 && budget.reservedBytes() > bound; i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_LE(budget.reservedBytes(), bound) << "inverter RAM accounting leaked";
}

// Global indexing RAM budget: an over-budget release flushes the largest idle
// inverter even though no per-inverter cap was hit, so accumulation across
// messages is also bounded by the shared (node-wide) budget.
TEST_F(AutoFlushTest, overBudgetReleaseFlushesIdleInverter) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  CapGuard capGuard(iw);
  iw->pressureFlushFloorBytes = 1;  // any idle inverter is a valid victim

  auto& budget = LuxirTest::luxirNode->getIndexRamBudget();
  BudgetTotalGuard budgetGuard(budget);
  const int64_t baselineReserved = budget.reservedBytes();
  budget.setTotalBytes(1);  // any accounted inverter RAM overdraws the cap

  const int nDocs = 8;
  for (int i = 0; i < nDocs; i++) {
    // One doc per message. The first release accounts the inverter's RAM, trips
    // the budget, and pressure-flushes it from the idle pool (no commit involved).
    helper.index(flatdoc("id", "id" + std::to_string(i), "foo_w", "brown fox jumped"),
                 UpdateMessage::NO_COMMIT);
  }
  budget.setTotalBytes(budgetGuard.saved);  // commit-time flushes/merges run unpressured
  helper.commit();

  auto reader = iw->snapshots.readers.getReader();
  EXPECT_GT(reader->segments().size(), 1u)
      << "an over-budget release should flush an idle inverter into its own segment";

  int64_t totalDocs = 0;
  for (const auto& seg : reader->segments()) totalDocs += seg.maxDoc();
  EXPECT_EQ(totalDocs, nDocs);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->topDocs("q").allQuery().withStats().limit(100);
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(req->getMatchCount("q"), nDocs);

  // The release side: every inverter was destroyed after the commit, so the
  // guards returned all accounted bytes.
  awaitDrain(budget, baselineReserved);
}

// The floor: an over-budget release does not shed inverters smaller than
// pressureFlushFloorBytes - tiny segments give no meaningful RAM relief (e.g.
// when merge reservations hold most of the budget).
TEST_F(AutoFlushTest, pressureFlushRespectsFloor) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  CapGuard capGuard(iw);  // floor left at its default, far above these tiny inverters

  auto& budget = LuxirTest::luxirNode->getIndexRamBudget();
  BudgetTotalGuard budgetGuard(budget);
  budget.setTotalBytes(1);

  const int nDocs = 8;
  for (int i = 0; i < nDocs; i++) {
    helper.index(flatdoc("id", "id" + std::to_string(i), "foo_w", "brown fox jumped"),
                 UpdateMessage::NO_COMMIT);
  }
  budget.setTotalBytes(budgetGuard.saved);
  helper.commit();

  auto reader = iw->snapshots.readers.getReader();
  EXPECT_EQ(reader->segments().size(), 1u)
      << "below-floor inverters must not be pressure-flushed";
}

// The pressure gate allows concurrent sheds and discounts in-flight flushes:
// while the pool stays over cap net of flushes already draining, every release
// sheds another idle inverter (the old gate allowed only one shed in flight,
// capping the drain rate at one single-threaded flush); once the in-flight
// flushes cover the overage, fresh inverters are NOT shed, so a shed burst
// does not respawn as a stream of floor-sized segments.  Flushes are held in
// flight via the segmentFlushBody test seam.
TEST(PressureShedDirectTest, concurrentShedsWithInFlightDiscount) {
  RAMDir dir;
  auto schema = std::make_shared<Schema>();
  schema->fieldTypeMap["body"] = std::make_shared<TextFieldType>(
      "body", FieldType::INDEX_DOCS_FREQS_POSITIONS, "whitespace");

  IndexRamBudget budget(0);  // per-step caps set below
  std::atomic<int> flushesStarted{0};
  std::atomic<bool> releaseFlushes{false};
  Signal::listen("segmentFlushBody", [&](void*, void*, void*) -> void* {
    flushesStarted.fetch_add(1);
    while (!releaseFlushes.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return nullptr;
  });
  auto cleanup = luxir::scope_guard([]() { Signal::unlisten("segmentFlushBody"); });

  {
    CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
    IndexWriter iw(iwSnapshots, schema, &budget);
    iw.pressureFlushFloorBytes = 1;  // every inverter is a valid victim

    // Three concurrently-busy inverters so obtainInverter cannot reuse an
    // idle one: A and B sizable, C small.
    auto addDocs = [](Inverter& inv, int n) {
      for (int i = 0; i < n; i++) {
        inv.startDoc();
        inv.getIndexHandler("body").index(
            inv, std::string_view("some repeated body text for sizing"));
        inv.finishDoc();
      }
    };
    auto& invA = iw.obtainInverter();
    addDocs(invA, 30);
    auto& invB = iw.obtainInverter();
    addDocs(invB, 30);
    auto& invC = iw.obtainInverter();
    addDocs(invC, 1);

    budget.setTotalBytes(1);  // any accounted inverter RAM overdraws the cap
    iw.releaseInverter(invA);  // resyncs A's guard, over cap -> shed A
    int64_t rA = budget.reservedBytes();
    ASSERT_GT(rA, 1);
    iw.releaseInverter(invB);  // over cap even net of A's in-flight flush -> shed B too
    for (int i = 0; i < 5000 && flushesStarted.load() < 2; i++) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(flushesStarted.load(), 2)
        << "second over-budget release must shed with a flush already in flight";

    // Cap between C's size and A+B: the pool is over cap, but the in-flight
    // flushes cover the overage, so releasing C must not shed it.
    int64_t rAB = budget.reservedBytes();
    budget.setTotalBytes(rAB / 2);
    iw.releaseInverter(invC);
    int64_t rC = budget.reservedBytes() - rAB;
    ASSERT_LT(rC, rAB / 2) << "test premise: C must fit under the cap alone";
    ASSERT_GT(budget.reservedBytes(), rAB / 2) << "test premise: pool over cap";
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    EXPECT_EQ(flushesStarted.load(), 2)
        << "in-flight flushes cover the overage; C must not be shed";

    budget.setTotalBytes(0);  // unlimited: commit-time flushes run unpressured
    releaseFlushes.store(true);
    iw.commit();

    auto reader = iw.snapshots.readers.getReader();
    EXPECT_EQ(reader->segments().size(), 3u);  // A shed, B shed, C at commit
    int64_t totalDocs = 0;
    for (const auto& seg : reader->segments()) totalDocs += seg.maxDoc();
    EXPECT_EQ(totalDocs, 61);
  }
}

// Update admission: while the budget is over its cap with a flush draining,
// a batch that adds documents is held (pressure alone discounts draining
// inverters, so without the hold each new generation of inverters fills while
// the old ones drain, without bound). A commit submitted behind it waits too,
// so it still covers the batch; both run once the flush releases its RAM.
TEST(PressureShedDirectTest, fullBudgetHoldsDocumentBatchesUntilFlushDrains) {
  RAMDir dir;
  auto schema = std::make_shared<Schema>();
  schema->fieldTypeMap["body"] = std::make_shared<TextFieldType>(
      "body", FieldType::INDEX_DOCS_FREQS_POSITIONS, "whitespace");

  class DocBatch final : public UpdateMessage {
  public:
    int docs;
    bool flush;
    std::atomic<bool> finished{false};
    DocBatch(int docs, bool flush) : docs(docs), flush(flush) {}
    bool addsDocuments() const override { return true; }
    void handle(IndexWriter& iw) override {
      auto& inverter = iw.obtainInverter(updateVersion, schema);
      for (int i = 0; i < docs; i++) {
        inverter.startDoc();
        inverter.getIndexHandler("body").index(inverter, std::string_view("some repeated body text for sizing"));
        inverter.finishDoc();
      }
      iw.releaseInverter(inverter, flush);
    }
    void done(IndexWriter& iw) override {
      unused(iw);
      finished.store(true);
    }
  };
  auto await = [](auto&& done) {
    for (int i = 0; i < 5000 && !done(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return done();
  };

  IndexRamBudget budget(1);  // any accounted inverter RAM overdraws the cap
  // Admitted request bytes (UpdateAdmission) stay charged until their update
  // completes, which a held batch never reaches: they must not hold it.
  auto requestBytes = budget.forceAcquireTransient(1000);
  std::atomic<int> flushesStarted{0};
  std::atomic<bool> releaseFlushes{false};
  Signal::listen("segmentFlushBody", [&](void*, void*, void*) -> void* {
    flushesStarted.fetch_add(1);
    while (!releaseFlushes.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return nullptr;
  });
  auto cleanup = luxir::scope_guard([]() { Signal::unlisten("segmentFlushBody"); });

  {
    CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
    IndexWriter iw(iwSnapshots, schema, &budget);
    DocBatch first(30, true), second(30, false);
    ASSERT_TRUE(iw.submitUpdate(&first));
    ASSERT_TRUE(await([&] { return first.finished.load() && flushesStarted.load() == 1; }));
    ASSERT_TRUE(budget.admissionHeld()) << "test premise: over cap with a flush draining";

    ASSERT_TRUE(iw.submitUpdate(&second));
    std::atomic<bool> committed{false};
    iw.commit([&] { committed.store(true); });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    EXPECT_EQ(iw.heldUpdateBatches(), 2u);
    auto held = iw.stats(false, false);
    EXPECT_EQ(held.heldUpdateBatches, 2u);
    EXPECT_EQ(held.heldUpdateBatchesTotal, 2u);
    EXPECT_GE(held.heldUpdateLongestWaitMicros, 100'000u);
    EXPECT_FALSE(second.finished.load()) << "a document batch must wait while the flush drains";
    EXPECT_FALSE(committed.load()) << "a commit must not overtake the batch held before it";

    releaseFlushes.store(true);
    ASSERT_TRUE(await([&] { return committed.load(); }));
    EXPECT_TRUE(second.finished.load());
    EXPECT_EQ(iw.heldUpdateBatches(), 0u);
    auto released = iw.stats(false, false);
    EXPECT_EQ(released.heldUpdateBatchesTotal, 2u);
    EXPECT_GE(released.heldUpdateLongestWaitMicros, held.heldUpdateLongestWaitMicros);
    int64_t totalDocs = 0;
    for (const auto& seg : iw.snapshots.readers.getReader()->segments()) totalDocs += seg.maxDoc();
    EXPECT_EQ(totalDocs, 60);
  }
}

// Demand publication itself must wake an idle writer.  There is deliberately
// no releaseInverter call after demand appears: without the pressure-listener
// registry this inverter would pin the pool forever and the merge driver would
// have no writer-side event on which to trigger shedding.
TEST(PressureShedDirectTest, mergeDemandWakesIdleWriter) {
  RAMDir dir;
  auto schema = std::make_shared<Schema>();
  schema->fieldTypeMap["body"] = std::make_shared<TextFieldType>(
      "body", FieldType::INDEX_DOCS_FREQS_POSITIONS, "whitespace");

  IndexRamBudget budget;
  std::atomic<int> flushesStarted = 0;
  Signal::listen("segmentFlushBody", [&](void*, void*, void*) -> void* {
    flushesStarted.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  });
  auto cleanup = luxir::scope_guard([]() { Signal::unlisten("segmentFlushBody"); });

  {
    CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
    IndexWriter iw(iwSnapshots, schema, &budget);
    iw.pressureFlushFloorBytes = 1;
    auto& inverter = iw.obtainInverter();
    for (int i = 0; i < 30; i++) {
      inverter.startDoc();
      inverter.getIndexHandler("body").index(
          inverter, std::string_view("some repeated body text for sizing"));
      inverter.finishDoc();
    }
    iw.releaseInverter(inverter);

    int64_t parked = budget.reservedBytes();
    ASSERT_GT(parked, 0);
    budget.setTotalBytes(parked);
    auto demand = budget.registerMergeDemand([]() {});
    demand.publish(1);

    for (int i = 0; i < 5000 && flushesStarted.load(std::memory_order_relaxed) == 0; i++) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(1, flushesStarted.load(std::memory_order_relaxed));

    demand.publish(0);
    budget.setTotalBytes(0);
    iw.commit();
    EXPECT_EQ(1u, iw.snapshots.readers.getReader()->segments().size());
  }
}

// A merge waiting on a whole pool of demand must not turn every batch of large
// documents into its own segment: demand claims at most half the pool from
// inverters, and only an inverter holding a fair share of that half is shed for
// it.  (Uncapped demand flushed all 40 batches as 40 segments.)
TEST(PressureShedDirectTest, mergeDemandDoesNotShedEveryBatch) {
  RAMDir dir;
  auto schema = std::make_shared<Schema>();
  schema->fieldTypeMap["body"] = std::make_shared<TextFieldType>(
      "body", FieldType::INDEX_DOCS_FREQS_POSITIONS, "whitespace");

  IndexRamBudget budget;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots, schema, &budget);
  iw.setMergeFactor(1000);  // count flushed segments only
  iw.pressureFlushFloorBytes = 1;

  int docOrd = 0;
  auto addBatch = [&]() {  // 20 docs of ~7 KB
    auto& inverter = iw.obtainInverter();
    for (int d = 0; d < 20; d++, docOrd++) {
      std::string body;
      for (int w = 0; w < 1000; w++) body += "w" + std::to_string((docOrd * 7919 + w * 104729) % 50000) + " ";
      inverter.startDoc();
      inverter.getIndexHandler("body").index(inverter, std::string_view(body));
      inverter.finishDoc();
    }
    iw.releaseInverter(inverter);
  };

  addBatch();
  int64_t first = budget.reservedBytes();
  addBatch();
  int64_t perBatch = budget.reservedBytes() - first;
  ASSERT_GT(perBatch, 0);
  // Inverters keep half of the pool: about five batches.
  int64_t cap = 2 * (first + 4 * perBatch);
  budget.setTotalBytes(cap);
  auto demand = budget.registerMergeDemand([]() {});
  demand.publish(cap);  // a merge that wants the whole pool

  const int batches = 40;
  for (int i = 2; i < batches; i++) addBatch();

  demand.publish(0);
  budget.setTotalBytes(0);
  iw.commit();
  auto segments = iw.snapshots.readers.getReader()->segments().size();
  EXPECT_GT(segments, 1u) << "inverters past half the pool still yield to merge demand";
  EXPECT_LE(segments, (size_t)batches / 3) << "merge demand shed small inverters";
}

// Hold the demand-triggered inverter flush.  Once it releases its reservation,
// the budget callback must admit multiple field batches, which are then held at
// segmentMergeBody.  This is the regression shape: without published demand the
// idle inverter parks the pool and merging remains serial until that inverter
// happens to be released by some unrelated event.
TEST(PressureShedDirectTest, mergeDemandRestoresParallelAdmission) {
  RAMDir dir;
  auto schema = std::make_shared<Schema>();
  for (int field = 0; field < 6; field++) {
    std::string name = "text" + std::to_string(field);
    schema->fieldTypeMap[name] = std::make_shared<TextFieldType>(
        name, FieldType::INDEX_DOCS_FREQS_POSITIONS, "whitespace");
  }

  IndexRamBudget budget;
  CommitSnapshotRegistry iwSnapshots(test::reserveIncarnation(dir));
  IndexWriter iw(iwSnapshots, schema, &budget);
  iw.setMergeFactor(2);
  iw.termPartitionMinBytes = INT64_MAX;
  iw.pressureFlushFloorBytes = 1;

  auto addDoc = [&](Inverter& inverter, int ord) {
    inverter.startDoc();
    for (int field = 0; field < 6; field++) {
      std::string name = "text" + std::to_string(field);
      std::string value = "common term" + std::to_string(ord);
      inverter.getIndexHandler(name).index(inverter, value);
    }
    inverter.finishDoc();
  };

  auto& firstSource = iw.obtainInverter();
  addDoc(firstSource, 0);
  iw.releaseInverter(firstSource, true);
  iw.commit();
  ASSERT_EQ(1u, iw.snapshots.readers.getReader()->segments().size());

  // Keep the parked inverter busy while obtaining the second source inverter,
  // then hold that source flush.  Releasing the parked inverter while the source
  // is held leaves it idle before the source flush triggers the automatic merge.
  auto& parkedInverter = iw.obtainInverter();
  addDoc(parkedInverter, 10);
  auto& secondSource = iw.obtainInverter();
  addDoc(secondSource, 1);

  std::atomic<int> sourceFlushesStarted = 0;
  std::atomic<int> pressureFlushesStarted = 0;
  std::atomic<int> mergeBodies = 0;
  std::atomic<int64_t> serialLane = 0;
  std::atomic<int64_t> maxDemand = 0;
  std::atomic<int32_t> maxHypotheticalStreams = 0;
  std::atomic<bool> releaseSourceFlush = false;
  std::atomic<bool> releasePressureFlush = false;
  std::atomic<bool> releaseMerges = false;
  auto cleanup = luxir::scope_guard([&]() {
    releaseSourceFlush.store(true, std::memory_order_relaxed);
    releasePressureFlush.store(true, std::memory_order_relaxed);
    releaseMerges.store(true, std::memory_order_relaxed);
    iw.close();
    Signal::unlisten("segmentFlushBody");
    Signal::unlisten("segmentMergeBody");
    Signal::unlisten("mergeAdmissionDemand");
    Signal::unlisten("mergeSerialLane");
  });

  Signal::listen("segmentFlushBody", [&](void* a, void*, void*) -> void* {
    if (a == &secondSource) {
      sourceFlushesStarted.fetch_add(1, std::memory_order_relaxed);
      while (!releaseSourceFlush.load(std::memory_order_relaxed)) {
        std::this_thread::yield();
      }
    } else if (a == &parkedInverter) {
      pressureFlushesStarted.fetch_add(1, std::memory_order_relaxed);
      while (!releasePressureFlush.load(std::memory_order_relaxed)) {
        std::this_thread::yield();
      }
    }
    return nullptr;
  });
  Signal::listen("segmentMergeBody", [&](void*, void*, void*) -> void* {
    mergeBodies.fetch_add(1, std::memory_order_relaxed);
    while (!releaseMerges.load(std::memory_order_relaxed)) {
      std::this_thread::yield();
    }
    return nullptr;
  });
  Signal::listen("mergeSerialLane", [&](void*, void* lane, void*) -> void* {
    serialLane = *(int64_t*)lane;
    return nullptr;
  });
  Signal::listen("mergeAdmissionDemand", [&](void* a, void* b, void*) -> void* {
    int64_t demand = *(int64_t*)a;
    int64_t previous = maxDemand.load(std::memory_order_relaxed);
    while (previous < demand
           && !maxDemand.compare_exchange_weak(
               previous, demand, std::memory_order_relaxed)) {
    }
    int32_t streams = *(int32_t*)b;
    int32_t previousStreams = maxHypotheticalStreams.load(std::memory_order_relaxed);
    while (previousStreams < streams
           && !maxHypotheticalStreams.compare_exchange_weak(
               previousStreams, streams, std::memory_order_relaxed)) {
    }
    return nullptr;
  });

  iw.releaseInverter(secondSource, true);
  for (int i = 0; i < 5000
                  && sourceFlushesStarted.load(std::memory_order_relaxed) == 0; i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_EQ(1, sourceFlushesStarted.load(std::memory_order_relaxed));

  iw.releaseInverter(parkedInverter);
  int64_t cap = 16 * MergeCostModel::LIGHT_BYTES;
  // Let row-version metadata finish. The first denied purchase must be the field lane.
  parkedInverter.ramGuard.forceResize(cap - (128 << 10));
  budget.setTotalBytes(cap);
  releaseSourceFlush.store(true, std::memory_order_relaxed);

  for (int i = 0; i < 5000
                  && pressureFlushesStarted.load(std::memory_order_relaxed) == 0; i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_EQ(1, pressureFlushesStarted.load(std::memory_order_relaxed));
  EXPECT_GT(serialLane.load(), MergeCostModel::LIGHT_BYTES);
  EXPECT_EQ(6 * serialLane.load(),
            maxDemand.load(std::memory_order_relaxed))
      << "all six text batches fit the expanded virtual stream schedule";
  EXPECT_EQ(18, maxHypotheticalStreams.load(std::memory_order_relaxed));

  releasePressureFlush.store(true, std::memory_order_relaxed);
  for (int i = 0; i < 5000 && mergeBodies.load(std::memory_order_relaxed) < 2; i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_GE(mergeBodies.load(std::memory_order_relaxed), 2)
      << "flush release must admit another batch while the head remains held";

  releaseMerges.store(true, std::memory_order_relaxed);
  for (int i = 0; i < 5000 && iw.testMergeRunning(); i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_FALSE(iw.testMergeRunning());
  EXPECT_EQ(0, budget.pendingMergeDemandBytes());
  budget.setTotalBytes(0);
  iw.commit();
}

// A flush grows the draining reservation to its largest workspace: here a
// sparse multi-valued string field's ord slots, rank->docid table and spilled
// ords (its 1000 terms sort in place), held until the inverter is destroyed.
TEST(FlushWorkspaceTest, flushGrowsDrainingReservation) {
  IndexRamBudget budget;
  RAMDir dir;
  {
    Inverter inverter(dir, 1, 1, Schema::createDefaultSchema(), &budget);
    auto& tags = inverter.getIndexHandler("tags_ss");
    for (int d = 0; d < 1000; d++) {
      inverter.startDoc();
      if (d % 2 == 0) {
        std::string a = "a" + std::to_string(d), b = "b" + std::to_string(d);
        std::string_view vals[] = {a, b};
        tags.index(inverter, std::span<const std::string_view>(vals));
      }
      inverter.finishDoc();
    }
    inverter.ramGuard.forceResize((int64_t)inverter.memSize());
    inverter.ramGuard.markDraining();
    int64_t atDrain = inverter.ramGuard.size();
    inverter.flush();
    EXPECT_GT(inverter.ramGuard.size() - atDrain, 500 * (int64_t)(sizeof(uint32_t) + sizeof(int32_t)));
    EXPECT_EQ(inverter.ramGuard.size(), budget.reservedBytes());
    EXPECT_EQ(inverter.ramGuard.size(), budget.drainingBytesCount());
  }
  EXPECT_EQ(0, budget.reservedBytes());
  EXPECT_EQ(0, budget.drainingBytesCount());
}
