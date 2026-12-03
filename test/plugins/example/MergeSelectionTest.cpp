// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <future>
#include <map>
#include <mutex>
#include <vector>

#include "luxir/plugin/Plugin.h"
#include "luxir/store/cache/CacheOptions.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/util/Signal.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/SchemaBuilder.h"
#include "test/SignalGate.h"
#include "test/StrictStorage.h"
#include "test/NestedTestData.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {

IndexResult batch(CollectionHelper& h, std::string_view prefix, std::initializer_list<int> values,
                  bool wait = false, int target = 0) {
  CollectionHelper::UpdateBuilder b;
  int i = 0;
  for (int value : values) b.add(flatdoc("id", std::string(prefix) + std::to_string(i++), "ts_i", value));
  return h.submit(b.commit(wait, target));
}

class PublishedLayouts {
  using Layout = std::vector<std::pair<uint64_t, int>>;
  struct Captures {
    std::mutex mutex;
    std::map<uint64_t, Layout> layouts;
  };
  std::shared_ptr<Captures> captures = std::make_shared<Captures>();
public:
  explicit PublishedLayouts(IndexWriter& writer) {
    Signal::listen("manifestDurable", [&writer, state = captures](void* src, void*, void*) -> void* {
      if (src == &writer) {
        auto info = readDurableIndexInfo(writer.dir);
        std::lock_guard lock(state->mutex);
        auto& layout = state->layouts[info->index_gen];
        for (auto& seg : info->segments) layout.emplace_back(seg.seg_id, seg.live_docs);
      }
      return nullptr;
    });
  }
  ~PublishedLayouts() { Signal::unlisten("manifestDurable"); }
  bool included(uint64_t id) const {
    std::lock_guard lock(captures->mutex);
    return std::ranges::any_of(captures->layouts, [id](const auto& commit) {
      return std::ranges::contains(commit.second, id, &Layout::value_type::first);
    });
  }
  Layout of(const IndexResult& result) const {
    std::lock_guard lock(captures->mutex);
    return captures->layouts.at(result.commit.value().index_gen);
  }
};

class MergeSelectionTest : public LuxirTest {
  int64_t savedIdle = IndexWriter::sortPassIdleMs.exchange(-1);
protected:
  std::unique_ptr<LuxirNode> node;
  void SetUp() override {
    initPlugins(addConfiguredPlugins);
    LuxirConfig config;
    config.store.backend = "ram";
    node = std::make_unique<LuxirNode>(config);
  }
  void TearDown() override {
    node.reset();
    IndexWriter::sortPassIdleMs = savedIdle;
  }
  static void sorted(CollectionHelper& h) {
    h.getIndexWriter()->setMergeFactor(100);
    SchemaBuilder b;
    b.indexSort("ts_i");
    b.set(h.collection());
  }
  static void boundsPolicy(CollectionHelper& h, bool committedOnly = false) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string json = std::format(R"({{"merge_policy":{{"name":"example_bounds_overlap","params":{{"field":"ts_i","committed_only":{}}}}}}})", committedOnly);
    ASSERT_TRUE(api::read_json(def, json, arena));
    h.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  }
  static Inverter& single(IndexWriter& writer, std::string_view id, int64_t key) {
    auto& inverter = writer.obtainInverter();
    inverter.startDoc();
    inverter.getIndexHandler("id").index(inverter, id);
    inverter.getIndexHandler("ts_i").index(inverter, key);
    inverter.finishDoc();
    return inverter;
  }
};

TEST_F(MergeSelectionTest, ordinaryPairWinsWhileDisjointFlushAttemptsInstallation) {
  CollectionHelper h(*node, "selection_progress");
  auto w = h.getIndexWriter();
  boundsPolicy(h);
  ASSERT_TRUE(batch(h, "a", {0,2}, true).success);
  std::future<IndexResult> waiter;
  auto& c = single(*w, "c", 9);
  SignalGate cFlush("segmentFlushBody", 1, 1, &c), installing("beforeFlushInstall", 0, 0, &c);
  SignalGate bounds("boundsPolicyRead", 1), admitted("mergeStart", 1), swaps("mergeSwap");
  PublishedLayouts published(*w);
  w->releaseInverter(c, true);
  ASSERT_TRUE(cFlush.wait());
  waiter = std::async(std::launch::async, [&] { return batch(h, "b", {1,3}, true); });
  ASSERT_TRUE(bounds.wait());
  cFlush.open();
  ASSERT_TRUE(installing.wait());
  EXPECT_EQ(std::future_status::timeout, waiter.wait_for(0s));
  bounds.open();
  ASSERT_TRUE(admitted.wait());
  EXPECT_EQ(1u, bounds.calls().size());
  admitted.open();
  ASSERT_EQ(std::future_status::ready, waiter.wait_for(10s));
  auto result = waiter.get();
  ASSERT_TRUE(result.success);
  ASSERT_TRUE(swaps.wait());
  EXPECT_TRUE(std::ranges::contains(published.of(result), std::pair<uint64_t,int>{swaps.calls()[0][0], 4}));
}

TEST_F(MergeSelectionTest, laterFlushCannotChargeCoveredWaiter) {
  CollectionHelper h(*node, "selection_cutoff");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  ASSERT_TRUE(batch(h, "a", {1}, true).success);
  std::future<IndexResult> older, later;
  SignalGate checks("mergeSelection", 1, 2, w.get()), waiting("commitWaitingForMerges");
  SignalGate writing("commitDataSync", 1, 1, w.get());
  older = std::async(std::launch::async, [&] { return batch(h, "b", {9}, true); });
  ASSERT_TRUE(checks.wait());
  SignalGate flushing("segmentFlushBody", 1);
  later = std::async(std::launch::async, [&] { return batch(h, "c", {19}, true); });
  ASSERT_TRUE(waiting.wait(2));
  ASSERT_TRUE(flushing.wait());
  checks.open(1);
  ASSERT_TRUE(writing.wait());
  flushing.open();
  ASSERT_TRUE(checks.wait(2));
  writing.open();
  ASSERT_EQ(std::future_status::ready, older.wait_for(10s));
  EXPECT_TRUE(older.get().success);
  EXPECT_EQ(std::future_status::timeout, later.wait_for(0s));
  EXPECT_EQ(2u, checks.calls().size());
  checks.open();
  ASSERT_EQ(std::future_status::ready, later.wait_for(10s));
  EXPECT_TRUE(later.get().success);
  w->testDrain();
}

TEST_F(MergeSelectionTest, waiterPublishesAfterDueSuccessor) {
  CollectionHelper h(*node, "selection_successor");
  auto w = h.getIndexWriter();
  w->setMergeFactor(2);
  ASSERT_TRUE(batch(h, "a", {1,2}, true).success);
  ASSERT_TRUE(batch(h, "b", {3}, true).success);
  std::future<IndexResult> waiter;
  SignalGate started("mergeStart", 2), swaps("mergeSwap");
  PublishedLayouts published(*w);
  waiter = std::async(std::launch::async, [&] { return batch(h, "c", {4}, true); });
  ASSERT_TRUE(started.wait(2));
  EXPECT_EQ(std::future_status::timeout, waiter.wait_for(0s));
  started.open();
  ASSERT_EQ(std::future_status::ready, waiter.wait_for(10s));
  auto result = waiter.get();
  ASSERT_TRUE(result.success);
  ASSERT_EQ(2u, swaps.calls().size());
  EXPECT_EQ((std::vector<std::pair<uint64_t,int>>{{swaps.calls()[1][0], 4}}), published.of(result));
}

TEST_F(MergeSelectionTest, blockedPolicyDoesNotBlockOtherWritersDeadline) {
  CollectionHelper a(*node, "deadline_a"), b(*node, "deadline_b");
  auto wa = a.getIndexWriter(), wb = b.getIndexWriter();
  boundsPolicy(a);
  ASSERT_TRUE(batch(a, "a", {1}, true).success);
  ASSERT_TRUE(batch(a, "b", {9}, true).success);
  wa->testDrain();
  for (bool retryDelete : {false, true}) {
    SignalGate bounds("boundsPolicyRead", 1), sort("sortWake"), retry("deleteRetryWake");
    wa->setMergeFactor(retryDelete ? 301 : 300);
    ASSERT_TRUE(bounds.wait());
    DeadlineScheduler::global().arm(retryDelete ? wa->deletePassRetrySlot : wa->sortPassSlot, DeadlineScheduler::Clock::now());
    auto& first = retryDelete ? retry : sort;
    ASSERT_TRUE(first.wait());
    EXPECT_EQ((uintptr_t)wa.get(), first.calls()[0][0]);
    DeadlineScheduler::global().arm(wb->sortPassSlot, DeadlineScheduler::Clock::now());
    ASSERT_TRUE(sort.wait(retryDelete ? 1 : 2));
    EXPECT_EQ((uintptr_t)wb.get(), sort.calls().back()[0]);
    bounds.open();
    wa->testDrain();
    wb->testDrain();
  }
}

TEST_F(MergeSelectionTest, coldIneligibleListDrainsOnce) {
  CollectionHelper h(*node, "inspect_cold");
  sorted(h);
  CollectionHelper::UpdateBuilder deletes;
  for (int i = 0; i < 4; ++i) {
    CollectionHelper::UpdateBuilder docs;
    nested_test::add(docs, R"({"id":"owner)" + std::to_string(i) + R"(","ts_i":2,"parts_nested":[{"n_i":1}]})");
    auto id = "delete" + std::to_string(i);
    docs.add(flatdoc("id", id, "ts_i", 1));
    ASSERT_TRUE(h.submit(docs.commit()).success);
    deletes.remove(id);
  }
  ASSERT_TRUE(h.submit(deletes.commit()).success);
  auto source = h.getIndexWriter();
  source->close();
  CommitSnapshotRegistry snapshots(source->dir);
  IndexWriter w(snapshots);
  SignalGate calls("mergePolicyCall", 0, 0, &w), inspect("inspectRootOwnership", 1, 1), swaps("mergeSwap");
  IndexWriter::sortPassIdleMs = 0;
  w.setMergeFactor(99);
  ASSERT_TRUE(inspect.wait());
  class Waiter final : public UpdateMessage {
  public:
    int completions = 0;
    void handle(IndexWriter&) override {}
    void done(IndexWriter&) override { ++completions; }
  } waiter;
  waiter.commit = UpdateMessage::COMMIT;
  waiter.waitForMerges = true;
  SignalGate waiting("commitWaitingForMerges");
  auto drain = scope_guard([&] { inspect.open(); w.testDrain(); });
  ASSERT_TRUE(w.submitUpdate(&waiter));
  ASSERT_TRUE(waiting.wait());
  inspect.open();
  w.testDrain();
  EXPECT_EQ(1, waiter.completions);
  EXPECT_TRUE(waiter.resultingCommit);
  EXPECT_EQ(4u, inspect.calls().size());
  EXPECT_EQ(1u, calls.calls().size());
  EXPECT_TRUE(swaps.calls().empty());
  EXPECT_FALSE(w.testMergeRunning());
  w.setMergeFactor(98);
  w.testDrain();
  EXPECT_EQ(4u, inspect.calls().size()); // all four physical classifications hit the cache
  EXPECT_TRUE(swaps.calls().empty());
}

TEST_F(MergeSelectionTest, flushInstallsWhileColdOwnershipIsInspected) {
  CollectionHelper h(*node, "inspect_family");
  sorted(h);
  CollectionHelper::UpdateBuilder docs;
  nested_test::add(docs, R"({"id":"owner","ts_i":2,"parts_nested":[{"n_i":1}]})");
  docs.add(flatdoc("id","dead","ts_i",1));
  ASSERT_TRUE(h.submit(docs.commit()).success);
  ASSERT_TRUE(h.deleteById("dead", UpdateMessage::COMMIT).success);
  auto old = h.getIndexWriter();
  old->close();
  CommitSnapshotRegistry snapshots(old->dir);
  IndexWriter w(snapshots);
  SignalGate read("inspectRootOwnership", 1), installed("flushInstalled", 0, 0, &w);
  IndexWriter::sortPassIdleMs = 0;
  w.setMergeFactor(99);
  ASSERT_TRUE(read.wait());
  w.releaseInverter(single(w, "later", 3), true);
  ASSERT_TRUE(installed.wait());
  read.open();
  w.testDrain();
  EXPECT_EQ(1u, read.calls().size());
}

class ForceOrigin final : public UpdateMessage {
public:
  std::atomic<int> completions = 0;
  explicit ForceOrigin(int target) { commit = COMMIT; maxSegments = target; }
  void handle(IndexWriter&) override {}
  void done(IndexWriter&) override { ++completions; }
};

TEST_F(MergeSelectionTest, coldInspectionRefusalCanRetryWithoutAWrite) {
  CollectionHelper h(*node, "inspect_budget");
  sorted(h);
  ASSERT_TRUE(h.indexAll({flatdoc("id","missing"), flatdoc("id","present","ts_i",1), flatdoc("id","dead")},
                         UpdateMessage::COMMIT, true).success);
  ASSERT_TRUE(h.deleteById("dead", UpdateMessage::COMMIT).success);
  auto old = h.getIndexWriter();
  old->close();
  CommitSnapshotRegistry snapshots(old->dir);
  IndexRamBudget budget(1);
  IndexWriter w(snapshots, {}, &budget);
  ForceOrigin force(1);
  ASSERT_TRUE(w.submitUpdate(&force));
  w.testDrain();
  ASSERT_EQ(1, force.completions.load());
  ASSERT_TRUE(force.result.errored());
  ASSERT_TRUE(force.resultingCommit);
  EXPECT_EQ(ErrorKind::RESOURCE_EXHAUSTED, force.result.getError()->info.kind);
  ASSERT_TRUE(force.result.getError()->eptr);
  EXPECT_THROW(std::rethrow_exception(force.result.getError()->eptr), ApiError);
  SignalGate retry("sortWake", 1), swap("mergeSwap");
  IndexWriter::sortPassIdleMs = 0;
  w.setMergeFactor(99);
  ASSERT_TRUE(retry.wait()); // the cold generation could not acquire its inspection reservation
  EXPECT_FALSE(w.testMergeRunning());
  EXPECT_TRUE(swap.calls().empty());
  budget.setTotalBytes(1 << 20);
  retry.open();
  ASSERT_TRUE(swap.wait());
  w.testDrain();
  EXPECT_EQ(1u, swap.calls().size());
  auto reader = snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  EXPECT_EQ("ts_i", describe(reader->segments().front().segInfo.sort));
}

TEST_F(MergeSelectionTest, countProvesTheColdPrefixWithoutABitmap) {
  CollectionHelper h(*node, "inspect_counts");
  SchemaBuilder schema;
  // Install the postings-only version first, then request its column.
  auto& historical = schema.templ("_tag");
  historical.type = api::FieldDef::FieldClass::STRING;
  historical.column = false;
  schema.set(h.collection());
  ASSERT_TRUE(h.indexAll({flatdoc("id","a","t_tag","a"), flatdoc("id","b","t_tag","b"),
                          flatdoc("id","c","t_tag","c")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.deleteById("a", UpdateMessage::COMMIT).success);
  SchemaBuilder current;
  auto& field = current.field("t_tag");
  field.type = api::FieldDef::FieldClass::STRING;
  field.column = true;
  current.indexSort("t_tag");
  current.set(h.collection());
  auto old = h.getIndexWriter();
  old->close();
  CommitSnapshotRegistry snapshots(old->dir);
  IndexRamBudget budget(1);
  IndexWriter w(snapshots, {}, &budget);
  SignalGate loads("inspectLiveBitmap"), swaps("mergeSwap"), calls("mergeSelection", 0, 0, &w);
  IndexWriter::sortPassIdleMs = 0;
  w.setMergeFactor(99);
  w.testDrain();
  EXPECT_EQ(1u, calls.calls().size());
  EXPECT_TRUE(loads.calls().empty());
  EXPECT_TRUE(swaps.calls().empty());
  EXPECT_FALSE(w.testMergeRunning());
}

TEST_F(MergeSelectionTest, ordinaryPairRetriesInspectionAndExpiresItsOrderViolation) {
  CollectionHelper h(*node, "pair_retry");
  sorted(h);
  ASSERT_TRUE(h.indexAll({flatdoc("id","a","ts_i",3,"note_s","x"), flatdoc("id","b","ts_i",2),
                          flatdoc("id","dead","ts_i",7)}, UpdateMessage::COMMIT, true).success);
  ASSERT_TRUE(batch(h, "c", {1,4}, true).success);
  ASSERT_TRUE(h.deleteById("dead", UpdateMessage::COMMIT).success);
  auto w = h.getIndexWriter();
  auto before = readDurableIndexInfo(w->dir);
  SignalGate retry("sortWake", 1), swapped("mergeSwap");
  int intersections = 0;
  Signal::listen("inspectFieldPresence", [&](void*, void* value, void*) -> void* {
    auto& record = *(const DecodedFieldRecord*)value;
    if (std::string_view(record.name) == "note_s" && ++intersections == 1) throw std::runtime_error("presence unavailable");
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("inspectFieldPresence"); });
  Signal::listen("indexSortOrder", [](void* order, void*, void*) -> void* {
    std::ranges::sort(*(std::vector<uint64_t>*)order);
    return nullptr;
  });
  auto restore = scope_guard([] { Signal::unlisten("indexSortOrder"); });
  w->setMergeFactor(2);
  ASSERT_TRUE(retry.wait());
  EXPECT_TRUE(swapped.calls().empty());
  retry.open();
  w->testDrain();
  ASSERT_GE(intersections, 2);
  ASSERT_TRUE(w->lastMergeFailure);
  EXPECT_EQ("verify_index_sort", w->lastMergeFailure->phase);
  auto same = readDurableIndexInfo(w->dir);
  ASSERT_EQ(2u, same->segments.size());
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(before->segments[i].seg_id, same->segments[i].seg_id);
    EXPECT_EQ(before->segments[i].live_gen, same->segments[i].live_gen);
  }
  api::SchemaDef plain;
  plain.index_sort.emplace();
  h.collection().updateSchema(plain, api::SchemaRequest_::Mode::SET);
  w->setMergeFactor(99);
  w->setMergeFactor(2);
  ASSERT_TRUE(swapped.wait());
  w->testDrain();
  EXPECT_EQ(1u, swapped.calls().size());
}

TEST_F(MergeSelectionTest, coldNumericReadRefusalRetriesTheAdmittedPair) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  LuxirNode cached(config);
  CollectionHelper h(cached, "cold_key");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  // The numeric blocks must extend past the cache chunk that holds the header.
  SplitMix64 random(17);
  for (auto prefix : {"a", "b"}) {
    std::vector<Doc> docs;
    for (int i = 0; i < 12000; ++i)
      docs.push_back(flatdoc("id", prefix + std::to_string(i), "ts_i", (int64_t)random()));
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  sorted(h);
  auto counts = cached.collections().storage().find<StrictLayer>()->counters;
  counts->discardUnpinned();
  auto& reader = w->snapshots.readers.getReader()->segments()[0].postingsReader();
  auto blocks = reader.fieldInfo("ts_i")->numberColumn()->blocks();
  std::atomic<int> refusals = 0;
  counts->observeRounds([&](auto asks) {
    for (const auto& ask : asks) {
      if (ask.kind == PartKind::COLUMN && ask.extent.offset() == blocks.location.offset() &&
          ask.extent.length() == blocks.bytes && refusals.exchange(1) == 0)
        throw cache::CacheFullError(blocks.bytes, 1024, 1024, 0, 1024, true);
    }
  });
  auto restore = scope_guard([&] { counts->observeRounds({}); });
  SignalGate swapped("mergeSwap");
  w->setMergeFactor(2);
  EXPECT_TRUE(swapped.wait());
  w->testDrain();
  EXPECT_EQ(1, refusals.load());
  EXPECT_EQ(1u, swapped.calls().size());
}

TEST_F(MergeSelectionTest, unpublishedCatalogRefusalRetriesAndExpiredCatalogStalls) {
  for (bool expired : {false, true}) {
    SCOPED_TRACE(expired);
    LuxirConfig config;
    config.store.backend = "ram";
    config.store.layers = {"strict"};
    LuxirNode cached(config);
    CollectionHelper h(cached, "catalog_retry");
    auto w = h.getIndexWriter();
    w->setMergeFactor(100);
    for (auto id : {"a", "b"}) {
      w->releaseInverter(single(*w, id, 1), true);
      w->testDrain();
    }
    ASSERT_EQ(2u, w->segInfos.size());
    for (auto& [id, seg] : w->segInfos) {
      ASSERT_EQ(0, seg->firstCommitTime);
      ASSERT_FALSE(seg->sharedSegmentCore.load());
    }
    auto counts = cached.collections().storage().find<StrictLayer>()->counters;
    counts->discardUnpinned();
    std::atomic<int> attempts = 0;
    counts->observeRounds([&](auto asks) {
      for (const auto& ask : asks) if (ask.kind == PartKind::CATALOG) {
        ++attempts;
        if (expired) throw ReadExpiredError({"ram", "catalog_retry", "a", "1"}, ESTALE);
        if (attempts == 1) throw cache::CacheFullError(ask.extent.length(), 1024, 1024, 0, 1024, true);
      }
    });
    auto restore = scope_guard([&] { counts->observeRounds({}); });
    SignalGate swapped("mergeSwap"), retries("sortWake");
    w->setMergeFactor(2);
    if (expired) {
      w->testDrain();
      auto failure = w->testLastMergeFailure();
      ASSERT_TRUE(failure);
      EXPECT_EQ("admit_sources", failure->phase);
      EXPECT_NE(std::string::npos, failure->message.find("incarnation=a"));
      w->setMergeFactor(100);
      w->setMergeFactor(2);
      w->testDrain();
      EXPECT_EQ(1, attempts.load());
      EXPECT_TRUE(retries.calls().empty());
      EXPECT_TRUE(swapped.calls().empty());
    } else {
      ASSERT_TRUE(swapped.wait());
      w->testDrain();
      EXPECT_EQ(1u, retries.calls().size());
      EXPECT_EQ(1u, swapped.calls().size());
    }
  }
}

TEST_F(MergeSelectionTest, expiredInspectionCauseStallsTheCapturedPair) {
  CollectionHelper h(*node, "expired_presence");
  sorted(h);
  ASSERT_TRUE(h.indexAll({flatdoc("id","a","note_s","value"), flatdoc("id","b"), flatdoc("id","gone")},
                         UpdateMessage::COMMIT).success);
  ASSERT_TRUE(batch(h, "c", {1,2}, true).success);
  ASSERT_TRUE(h.deleteById("gone", UpdateMessage::COMMIT).success);
  auto w = h.getIndexWriter();
  int attempts = 0;
  Signal::listen("inspectFieldPresence", [&](void*, void* field, void*) -> void* {
    if (std::string_view(((const DecodedFieldRecord*)field)->name) == "note_s") {
      ++attempts;
      throw StorageReadExpiredError(ReadExpiredError({"ram", "expired_presence", "note", "1"}, ESTALE), {});
    }
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("inspectFieldPresence"); });
  SignalGate swaps("mergeSwap");
  for (int i = 0; i < 2; ++i) {
    w->setMergeFactor(100);
    w->setMergeFactor(2);
    w->testDrain();
  }
  EXPECT_EQ(1, attempts);
  ASSERT_TRUE(w->lastMergeFailure);
  EXPECT_NE(std::string::npos, w->lastMergeFailure->message.find("incarnation=note"));
  EXPECT_TRUE(swaps.calls().empty());
}

TEST_F(MergeSelectionTest, stalledPairAndQueuedFlushCannotStarveSecondPolicyProposal) {
  CollectionHelper h(*node, "second_pair");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  ASSERT_TRUE(batch(h, "a", {1,2}, true).success);
  ASSERT_TRUE(batch(h, "b", {3,4}, true).success);
  {
    SignalGate fail("mergeStart", 1, 1, nullptr, true);
    w->setMergeFactor(2);
    ASSERT_TRUE(fail.wait());
    fail.open();
    w->testDrain();
  }
  ASSERT_TRUE(batch(h, "c", {10,11,12,13,14,15,16,17}, true).success);
  w->testDrain(); // Publication can request a check after releasing the waiting commit.
  auto& e = single(*w, "e", 99);
  SignalGate writing("segmentFlushBody", 1, 1, &e), installing("beforeFlushInstall", 0, 0, &e);
  w->releaseInverter(e, true);
  ASSERT_TRUE(writing.wait());
  std::future<IndexResult> waiter;
  SignalGate selection("mergeSelection", 1, 1, w.get()), installed("flushInstalled", 0, 0, w.get());
  SignalGate stalled("mergeStalledInputs", 1), policy("mergePolicyCall", 0, 0, w.get()), admitted("mergeStart", 1), swaps("mergeSwap");
  PublishedLayouts published(*w);
  waiter = std::async(std::launch::async, [&] { return batch(h, "d", {18,19,20,21,22,23,24,25}, true); });
  ASSERT_TRUE(selection.wait());
  ASSERT_TRUE(installed.wait()); // E is held, so this is D. Both pairs now exist.
  selection.open();
  ASSERT_TRUE(stalled.wait());
  writing.open();
  ASSERT_TRUE(installing.wait());
  stalled.open();
  ASSERT_TRUE(admitted.wait());
  EXPECT_EQ(1u, policy.calls().size());
  admitted.open();
  ASSERT_EQ(std::future_status::ready, waiter.wait_for(10s));
  auto result = waiter.get();
  ASSERT_TRUE(result.success);
  ASSERT_TRUE(swaps.wait());
  EXPECT_TRUE(std::ranges::contains(published.of(result), std::pair<uint64_t, int>{swaps.calls()[0][0], 16}));
}

TEST_F(MergeSelectionTest, orderStallTracksOnlyAdmittedLiveGenerations) {
  CollectionHelper h(*node, "admitted_stall");
  sorted(h);
  auto w = h.getIndexWriter();
  // Keep both floating-point segments unpublished until the new schema is installed.
  w->perInverterRamBytes = 1;
  for (auto name : {"a", "b"}) {
    std::vector<Doc> docs;
    for (int i : {4,3,2,1}) docs.push_back(flatdoc("id", name + std::to_string(i), "ts_i", i, "emb_v", std::vector<float>(16, 0.25f)));
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::NO_COMMIT).success);
    w->testDrain();
  }
  SchemaBuilder schema;
  auto& vector = schema.field("emb_v");
  vector.type = api::FieldDef::FieldClass::VECTOR;
  vector.dims = 16;
  vector.metric = api::VectorMetric::HAMMING;
  schema.indexSort("ts_i");
  schema.set(h.collection());
  std::vector<Doc> docs;
  for (int i : {4,3,2,1}) docs.push_back(flatdoc("id", "c" + std::to_string(i), "ts_i", i, "emb_v", std::vector<float>(16, 1.0f)));
  ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  int attempts = 0;
  Signal::listen("indexSortOrder", [&](void* value, void*, void*) -> void* {
    ++attempts;
    std::ranges::sort(*(std::vector<uint64_t>*)value);
    return nullptr;
  });
  auto restore = scope_guard([] { Signal::unlisten("indexSortOrder"); });
  auto check = [&] {
    w->setMergeFactor(100);
    w->setMergeFactor(3);
    w->testDrain();
  };
  check();
  ASSERT_EQ(1, attempts);
  ASSERT_TRUE(h.deleteById("c4", UpdateMessage::COMMIT).success);
  check();
  EXPECT_EQ(1, attempts);
  ASSERT_TRUE(h.deleteById("a4", UpdateMessage::COMMIT).success);
  check();
  EXPECT_EQ(2, attempts);
  api::SchemaDef plain;
  plain.index_sort.emplace();
  h.collection().updateSchema(plain, api::SchemaRequest_::Mode::SET);
  SignalGate swapped("mergeSwap");
  check();
  EXPECT_EQ(1u, swapped.calls().size());
}

TEST_F(MergeSelectionTest, expiredPrivateCatalogRetriesWithANewOutput) {
  for (bool overlay : {false, true}) {
    SCOPED_TRACE(overlay);
    LuxirConfig config;
    config.store.backend = "ram";
    config.store.layers = {"strict"};
    LuxirNode strict(config);
    CollectionHelper h(strict, "expired_output");
    auto w = h.getIndexWriter();
    w->setMergeFactor(100);
    if (overlay) {
      SchemaBuilder schema;
      schema.indexSort("ts_i");
      auto& vec = schema.field("emb_v");
      vec.type = api::FieldDef_::FieldClass::VECTOR;
      vec.column = true;
      vec.metric = api::VectorMetric::L2;
      schema.set(h.collection());
      for (auto id : {"a","b"}) {
        CollectionHelper::UpdateBuilder docs;
        nested_test::add(docs, std::string(R"({"id":")") + id + R"(","ts_i":2,"parts_nested":[{"n_i":1}],"emb_v":[1,2]})");
        ASSERT_TRUE(h.submit(docs.commit(true)).success);
      }
      h.commit({"vec.emb_v"});
      ASSERT_TRUE(w->testActiveVectorOverlayName("vec.emb_v"));
    } else {
      sorted(h);
      ASSERT_TRUE(batch(h, "a", {3,1}, true).success);
      ASSERT_TRUE(batch(h, "b", {2,4}, true).success);
    }
    auto counts = strict.collections().storage().find<StrictLayer>()->counters;
    std::atomic<bool> verifying = false;
    auto hook = overlay ? "mergedPostingsReader" : "verifyIndexSort";
    Signal::listen(hook, [&](void*, void*, void*) -> void* { verifying = true; return nullptr; });
    bool expired = false;
    counts->observeRounds([&](auto asks) {
      if (verifying && !expired && std::ranges::any_of(asks, [](const auto& ask) { return ask.kind == PartKind::CATALOG; })) {
        expired = true;
        throw ReadExpiredError({"ram", "expired_output", "private", "1"}, ESTALE);
      }
    });
    auto remove = scope_guard([&] { counts->observeRounds({}); Signal::unlisten(hook); });
    PublishedLayouts published(*w);
    SignalGate retry("sortWake", 1), swapped("mergeSwap");
    w->setMergeFactor(2);
    ASSERT_TRUE(retry.wait());
    auto failure = w->testLastMergeFailure();
    ASSERT_TRUE(failure);
    EXPECT_EQ(overlay ? "merged_postings_reader" : "verify_index_sort", failure->phase);
    EXPECT_NE(std::string::npos, failure->message.find("incarnation=private"));
    EXPECT_FALSE(failure->outputPublished);
    retry.open();
    ASSERT_TRUE(swapped.wait());
    w->testDrain();
    ASSERT_EQ(1u, swapped.calls().size());
    auto output = swapped.calls()[0][0];
    EXPECT_NE(failure->outputSegId, output);
    EXPECT_TRUE(published.included(output));
    EXPECT_FALSE(published.included(failure->outputSegId));
    if (overlay) { EXPECT_FALSE(w->snapshots.readers.getReader()->segments().front().segInfo.sort); }
  }
}

TEST_F(MergeSelectionTest, finishedVerificationRefusalPreservesTheForceError) {
  CollectionHelper h(*node, "verify_refusal");
  sorted(h);
  ASSERT_TRUE(batch(h, "a", {3,1}, true).success);
  ASSERT_TRUE(batch(h, "b", {2}, true).success);
  auto w = h.getIndexWriter();
  auto before = readDurableIndexInfo(w->dir);
  for (bool expired : {false, true}) {
    Signal::listen("verifyIndexSort", [expired](void*, void*, void*) -> void* {
      if (expired) throw StorageReadExpiredError(ReadExpiredError({"ram", "verify_refusal", "private", "1"}, ESTALE), {});
      throw ResourceExhaustedError("finished column refused", "cache_memory_limit");
    });
    auto remove = scope_guard([] { Signal::unlisten("verifyIndexSort"); });
    ForceOrigin force(1);
    ASSERT_TRUE(w->submitUpdate(&force));
    w->testDrain();
    ASSERT_EQ(1, force.completions.load());
    ASSERT_TRUE(force.resultingCommit);
    ASSERT_TRUE(force.result.errored());
    auto& error = *force.result.getError();
    EXPECT_EQ(expired ? ErrorKind::UNAVAILABLE : ErrorKind::RESOURCE_EXHAUSTED, error.info.kind);
    EXPECT_EQ(expired ? "storage_read_expired" : "cache_memory_limit", error.info.code);
    EXPECT_NE(std::string::npos, error.info.message.find("Data commit succeeded"));
    EXPECT_THROW(std::rethrow_exception(error.eptr), ApiError);
    auto after = readDurableIndexInfo(w->dir);
    EXPECT_TRUE(std::ranges::equal(before->segments, after->segments, {}, &api::SegmentInfo::seg_id, &api::SegmentInfo::seg_id));
  }
}

TEST_F(MergeSelectionTest, newOrdinaryPairPreemptsInspectedSingleton) {
  CollectionHelper h(*node, "inspect_priority");
  sorted(h);
  ASSERT_TRUE(batch(h, "a", {2,1}, true).success);
  ASSERT_TRUE(batch(h, "b", {4,3}, true).success);
  auto w = h.getIndexWriter();
  SignalGate probe("inspectSortCandidate", 1), started("mergeStart"), idle("sortPass");
  IndexWriter::sortPassIdleMs = 0;
  w->setMergeFactor(99);
  ASSERT_TRUE(probe.wait());
  w->setMergeFactor(2);
  probe.open();
  w->testDrain();
  ASSERT_EQ(1u, started.calls().size());
  EXPECT_EQ(2u, started.calls()[0][1]);
  EXPECT_TRUE(idle.calls().empty());
}

TEST_F(MergeSelectionTest, changedSortAndFlushQuietnessInvalidateProbe) {
  for (bool changeSort : {true, false}) {
    SCOPED_TRACE(changeSort);
    IndexWriter::sortPassIdleMs = -1;
    CollectionHelper h(*node, changeSort ? "inspect_schema" : "inspect_flush");
    sorted(h);
    ASSERT_TRUE(batch(h, "a", {2,1}, true).success);
    auto w = h.getIndexWriter();
    SignalGate probe("inspectSortCandidate", 1), idle("sortPass");
    IndexWriter::sortPassIdleMs = 0;
    w->setMergeFactor(99);
    ASSERT_TRUE(probe.wait());
    if (changeSort) {
      api::SchemaDef def;
      def.index_sort.emplace();
      h.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
    } else {
      IndexWriter::sortPassIdleMs = 60000;
      ASSERT_TRUE(batch(h, "b", {3}).success);
      EXPECT_EQ(2u, h.durableSegmentCount());
    }
    probe.open();
    w->testDrain();
    EXPECT_TRUE(idle.calls().empty());
  }
}

TEST_F(MergeSelectionTest, lastBusyInverterReturnsWithoutFlushing) {
  CollectionHelper h(*node, "inspect_quiet");
  sorted(h);
  ASSERT_TRUE(batch(h, "a", {2,1}, true).success);
  auto w = h.getIndexWriter();
  auto& buffered = single(*w, "buffered", 3);
  SignalGate wake("sortWake"), idle("sortPass"), flushes("segmentFlushBody");
  IndexWriter::sortPassIdleMs = 0;
  DeadlineScheduler::global().arm(w->sortPassSlot, DeadlineScheduler::Clock::now());
  EXPECT_TRUE(wake.wait());
  w->testDrain();
  EXPECT_TRUE(idle.calls().empty());
  w->releaseInverter(buffered);
  w->testDrain();
  EXPECT_EQ(1u, idle.calls().size());
  EXPECT_TRUE(flushes.calls().empty());
}

TEST_F(MergeSelectionTest, pinnedGenerationRetiresAfterProbe) {
  CollectionHelper h(*node, "inspect_retire");
  sorted(h);
  ASSERT_TRUE(batch(h, "a", {3,2,1}, true).success);
  ASSERT_TRUE(h.deleteById("a0", UpdateMessage::COMMIT).success);
  auto w = h.getIndexWriter();
  auto old = readDurableIndexInfo(w->dir);
  auto& seg = old->segments.front();
  ASSERT_GT(seg.live_gen, 0u);
  auto file = Postings::getLiveDocsFileName(Postings::segmentKey(seg.seg_id, seg.creator_epoch), seg.live_gen, seg.live_epoch);
  SignalGate probe("inspectSortCandidate", 1), idle("sortPass");
  IndexWriter::sortPassIdleMs = 0;
  w->setMergeFactor(99);
  ASSERT_TRUE(probe.wait());
  EXPECT_EQ(seg.live_gen, probe.calls()[0][2]);
  ASSERT_TRUE(h.deleteById("a1", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.deleteById("a2", UpdateMessage::COMMIT).success);
  EXPECT_EQ(0u, h.durableSegmentCount());
  EXPECT_TRUE(w->dir.openFile(file));
  probe.open();
  w->testDrain();
  EXPECT_TRUE(w->segmentsToDelete.empty());
  EXPECT_FALSE(w->dir.openFile(file));
  EXPECT_TRUE(idle.calls().empty());
}

TEST_F(MergeSelectionTest, forceIntentOnEitherSideOfAdmission) {
  for (bool admitted : {false, true}) {
    SCOPED_TRACE(admitted);
    IndexWriter::sortPassIdleMs = -1;
    CollectionHelper h(*node, admitted ? "force_after" : "force_before");
    sorted(h);
    ASSERT_TRUE(batch(h, "a", {2,1}, true).success);
    ASSERT_TRUE(batch(h, "b", {4,3}, true).success);
    auto w = h.getIndexWriter();
    std::future<IndexResult> force;
    SignalGate probe("inspectSortCandidate", admitted ? 0 : 1);
    SignalGate started("mergeStart", admitted ? 1 : 0), waiting("commitWaitingForMerges"), idle("sortPass");
    IndexWriter::sortPassIdleMs = 0;
    w->setMergeFactor(99);
    ASSERT_TRUE(admitted ? started.wait() : probe.wait());
    force = std::async(std::launch::async, [&] { return batch(h, "", {}, true, 1); });
    ASSERT_TRUE(waiting.wait());
    EXPECT_TRUE(w->testMergeRunning()); // synchronizes with intent installation
    probe.open();
    started.open();
    ASSERT_EQ(std::future_status::ready, force.wait_for(10s));
    EXPECT_TRUE(force.get().success);
    w->testDrain();
    EXPECT_EQ((size_t)admitted, idle.calls().size());
    ASSERT_EQ((size_t)admitted + 1, started.calls().size());
    EXPECT_EQ((uintptr_t)-1, started.calls().back()[0]);
    EXPECT_FALSE(w->testMergeRunning());
  }
}

TEST_F(MergeSelectionTest, forcedSingletonRechecksItsLiveGeneration) {
  CollectionHelper h(*node);
  sorted(h);
  ASSERT_TRUE(batch(h, "a", {3,2,1}, true).success);
  auto w = h.getIndexWriter();
  std::future<IndexResult> force;
  SignalGate probe("inspectSortCandidate", 1), started("mergeStart");
  force = std::async(std::launch::async, [&] { return batch(h, "", {}, true, 1); });
  ASSERT_TRUE(probe.wait());
  ASSERT_TRUE(h.deleteById("a0", UpdateMessage::COMMIT).success);
  probe.open();
  ASSERT_EQ(std::future_status::ready, force.wait_for(10s));
  ASSERT_TRUE(force.get().success);
  w->testDrain();
  auto attempts = probe.calls();
  ASSERT_EQ(2u, attempts.size());
  EXPECT_LT(attempts[0][2], attempts[1][2]);
  EXPECT_EQ(1u, started.calls().size());
  EXPECT_EQ((std::vector<std::string>{"a1", "a2"}), allIds(h));
}


TEST_F(MergeSelectionTest, forceTransfersIntentBeforeItsPhysicalTail) {
  CollectionHelper h(*node, "force_handoff");
  auto w = h.getIndexWriter();
  w->setMergeFactor(2);
  ASSERT_TRUE(batch(h, "a", {1}, true).success);
  std::future<IndexResult> force, waiter;
  SignalGate origin("forceEnqueued", 1), physical("mergeSelection", 1);
  SignalGate waiting("commitWaitingForMerges"), admitted("mergeStart", 1), swap("mergeSwap");
  PublishedLayouts published(*w);
  force = std::async(std::launch::async, [&] { return batch(h, "b", {2}, false, 2); });
  ASSERT_TRUE(origin.wait());
  ASSERT_TRUE(physical.wait());
  waiter = std::async(std::launch::async, [&] { return batch(h, "", {}, true); });
  ASSERT_TRUE(waiting.wait());
  physical.open();
  // The initiating commit still occupies the commit node. The physical tail
  // must admit the ordinary pair and carry the waiter without its help.
  ASSERT_TRUE(admitted.wait());
  // Both the commit node and admitted successor are gated. The force has
  // dropped its hold; only the ordinary successor can still cover the waiter.
  auto* covered = (UpdateMessage*)waiting.calls().front()[0];
  EXPECT_EQ(1u, covered->commitInfo->leftToFlush);
  origin.open();
  admitted.open();
  auto result = waiter.get();
  ASSERT_TRUE(result.success);
  ASSERT_EQ(1u, swap.calls().size());
  EXPECT_EQ((std::vector<std::pair<uint64_t,int>>{{swap.calls()[0][0], 2}}), published.of(result));
  EXPECT_TRUE(force.get().success);
}

TEST_F(MergeSelectionTest, forcePublicationWakesPolicyOnlyForNewInput) {
  for (bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    CollectionHelper h(*node, rewrites ? "stamp_merged" : "stamp_unchanged");
    auto w = h.getIndexWriter();
    boundsPolicy(h, true);
    ASSERT_TRUE(batch(h, "a", {0}, true).success);
    ASSERT_TRUE(batch(h, "b", {4}, true).success);
    if (rewrites) { ASSERT_TRUE(batch(h, "c", {2}, true).success); }
    w->testDrain();
    std::future<IndexResult> force;
    SignalGate publish("commitDataSync", 2, 2, w.get()), policy("mergePolicyCall", 0, 0, w.get()), swaps("mergeSwap");
    force = std::async(std::launch::async, [&] { return batch(h, "", {}, true, 2); });
    ASSERT_TRUE(publish.wait(2));
    ASSERT_TRUE(policy.wait());
    EXPECT_FALSE(w->testMergeRunning()); // no-work cutoff under the policy lock
    EXPECT_EQ((size_t)rewrites, swaps.calls().size());
    publish.open();
    ASSERT_TRUE(force.get().success);
    w->testDrain();
    if (rewrites) {
      ASSERT_EQ(2u, swaps.calls().size());
      auto info = readDurableIndexInfo(w->dir);
      ASSERT_EQ(1u, info->segments.size());
      EXPECT_EQ(swaps.calls().back()[0], info->segments.front().seg_id);
      EXPECT_EQ(3, info->segments.front().live_docs);
    } else {
      EXPECT_TRUE(swaps.calls().empty());
      EXPECT_EQ(1u, policy.calls().size());
    }
  }
}

TEST_F(MergeSelectionTest, failedProbeHandsJoinedFlushToOrdinaryMerge) {
  CollectionHelper h(*node, "probe_joined");
  sorted(h);
  ASSERT_TRUE(batch(h, "a", {4,3,2}, true).success);
  ASSERT_TRUE(h.deleteById("a0", UpdateMessage::COMMIT).success);
  auto w = h.getIndexWriter();
  auto old = readDurableIndexInfo(w->dir);
  const auto& seg = old->segments.front();
  ASSERT_GT(seg.live_gen, 0u);
  auto file = Postings::getLiveDocsFileName(Postings::segmentKey(seg.seg_id, seg.creator_epoch), seg.live_gen, seg.live_epoch);
  std::future<IndexResult> waiter;
  SignalGate probe("inspectSortCandidate", 1, 1, w.get(), true), swaps("mergeSwap");
  PublishedLayouts published(*w);
  IndexWriter::sortPassIdleMs = 0;
  w->setMergeFactor(2);
  ASSERT_TRUE(probe.wait());
  ASSERT_TRUE(h.deleteById("a1", UpdateMessage::COMMIT).success);
  SignalGate joined("flushInstalled", 0, 0, w.get());
  waiter = std::async(std::launch::async, [&] { return batch(h, "b", {6,5}, true); });
  ASSERT_TRUE(joined.wait());
  EXPECT_TRUE(w->dir.openFile(file));
  probe.open();
  auto result = waiter.get();
  ASSERT_TRUE(result.success);
  w->testDrain();
  ASSERT_EQ(1u, swaps.calls().size());
  EXPECT_EQ((std::vector<std::pair<uint64_t,int>>{{swaps.calls()[0][0], 3}}), published.of(result));
  EXPECT_FALSE(w->dir.openFile(file));
}

TEST_F(MergeSelectionTest, failedSingletonProbeRetriesWithoutAWrite) {
  CollectionHelper h(*node, "probe_retry");
  sorted(h);
  ASSERT_TRUE(batch(h, "a", {2,1}, true).success);
  auto w = h.getIndexWriter();
  SignalGate probe("inspectSortCandidate", 1, 1, w.get(), true), retry("sortWake", 1, 1, w.get());
  std::promise<uint64_t> swapped;
  auto output = swapped.get_future();
  Signal::listen("mergeSwap", [&](void* id, void* writer, void*) -> void* {
    if (writer == w.get()) swapped.set_value((uintptr_t)id);
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("mergeSwap"); });
  SignalGate delivery("rejectDeadlineWake", 1, 1, w.get(), true);
  delivery.open(); // lose the first deadline delivery carrying the probe retry
  IndexWriter::sortPassIdleMs = 0;
  w->setMergeFactor(99);
  ASSERT_TRUE(probe.wait());
  probe.open();
  ASSERT_TRUE(retry.wait());
  EXPECT_EQ(2u, delivery.calls().size());
  EXPECT_FALSE(w->testMergeRunning());
  EXPECT_EQ(1u, probe.calls().size());
  EXPECT_EQ(std::future_status::timeout, output.wait_for(0s));
  retry.open();
  ASSERT_EQ(std::future_status::ready, output.wait_for(10s));
  w->testDrain();
  EXPECT_TRUE(w->segInfos.contains(output.get()));
}

TEST_F(MergeSelectionTest, throwingSelectionSubmissionRetriesWithoutAWrite) {
  CollectionHelper h(*node, "submit_retry");
  auto w = h.getIndexWriter();
  w->setMergeFactor(2);
  ASSERT_TRUE(batch(h, "a", {1}, true).success);
  std::future<IndexResult> waiter;
  SignalGate submit("rejectMergeSubmit", 1, 1, w.get(), true), retry("sortWake", 1), swaps("mergeSwap");
  SignalGate publication("commitDataSync", 1, 1, w.get());
  submit.open();
  waiter = std::async(std::launch::async, [&] { return batch(h, "b", {2}, true); });
  ASSERT_TRUE(publication.wait()); // rollback released the adopting waiter
  ASSERT_TRUE(retry.wait());
  EXPECT_FALSE(w->testMergeRunning());
  EXPECT_TRUE(swaps.calls().empty());
  retry.open();
  ASSERT_TRUE(swaps.wait());
  publication.open();
  EXPECT_TRUE(waiter.get().success);
  w->testDrain();
  EXPECT_EQ(1u, h.durableSegmentCount());
}

TEST_F(MergeSelectionTest, rejectedQueuedForceCompletesOnceAndResumesPolicy) {
  CollectionHelper h(*node, "force_queue");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  ASSERT_TRUE(batch(h, "a", {1}, true).success);
  ASSERT_TRUE(batch(h, "b", {2}, true).success);
  w->testDrain();
  ForceOrigin first(2), queued(2);
  auto drain = scope_guard([&] { w->testDrain(); });
  SignalGate physical("mergeSelection", 1), enqueued("forceEnqueued"), swaps("mergeSwap");
  Signal::listen("rejectMergeSubmit", [&queued](void*, void* msg, void*) -> void* {
    return ((MergeMessage*)msg)->forcedBy == &queued ? msg : nullptr;
  });
  auto clear = scope_guard([] { Signal::unlisten("rejectMergeSubmit"); });
  ASSERT_TRUE(w->submitUpdate(&first));
  ASSERT_TRUE(physical.wait());
  ASSERT_TRUE(w->submitUpdate(&queued));
  ASSERT_TRUE(enqueued.wait(2));
  w->setMergeFactor(2);
  physical.open();
  w->testDrain();
  EXPECT_EQ(1, first.completions.load());
  EXPECT_FALSE(first.result.errored());
  EXPECT_EQ(1, queued.completions.load());
  ASSERT_TRUE(queued.result.errored());
  EXPECT_NE(std::string::npos, queued.result.what().find("merge graph rejected"));
  ASSERT_TRUE(queued.result.getError()->eptr);
  EXPECT_THROW(std::rethrow_exception(queued.result.getError()->eptr), std::runtime_error);
  EXPECT_TRUE(queued.resultingCommit);
  EXPECT_EQ(1u, swaps.calls().size());
  EXPECT_EQ(1u, h.durableSegmentCount());
  EXPECT_FALSE(w->testMergeRunning());
}

TEST_F(MergeSelectionTest, failedDataCommitReleasesUntransferredForceIntent) {
  CollectionHelper h(*node, "force_data_failure");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  ASSERT_TRUE(batch(h, "a", {1}, true).success);
  ASSERT_TRUE(batch(h, "b", {2}, true).success);
  w->testDrain();
  ForceOrigin force(2);
  auto drain = scope_guard([&] { w->testDrain(); });
  SignalGate data("commitDataSync", 1, 1, w.get(), true), swaps("mergeSwap");
  ASSERT_TRUE(w->submitUpdate(&force));
  ASSERT_TRUE(data.wait());
  w->setMergeFactor(2);
  data.open();
  w->testDrain();
  EXPECT_EQ(1, force.completions.load());
  EXPECT_TRUE(force.result.errored());
  EXPECT_FALSE(force.resultingCommit);
  EXPECT_EQ(0, w->forceMergeIntents);
  EXPECT_EQ(1u, swaps.calls().size());
}

TEST_F(MergeSelectionTest, throwingLayoutSubmissionCompletesForceOnce) {
  CollectionHelper h(*node, "force_submit");
  auto w = h.getIndexWriter();
  ASSERT_TRUE(batch(h, "a", {1}, true).success);
  ForceOrigin force(1);
  SignalGate publish("submitMergePublication", 1, 1, w.get(), true);
  publish.open();
  ASSERT_TRUE(w->submitUpdate(&force));
  w->testDrain();
  EXPECT_EQ(1, force.completions.load());
  ASSERT_TRUE(force.result.errored());
  EXPECT_NE(std::string::npos, force.result.what().find("injected failure at submitMergePublication"));
  ASSERT_TRUE(force.result.getError()->eptr);
  EXPECT_THROW(std::rethrow_exception(force.result.getError()->eptr), std::runtime_error);
  EXPECT_TRUE(force.resultingCommit);
  EXPECT_FALSE(w->testMergeRunning());
}

TEST_F(MergeSelectionTest, rejectedEnqueueAndCloseWithPostedWake) {
  CollectionHelper h(*node, "selection_reject");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  ASSERT_TRUE(batch(h, "a", {0}, true).success);
  ASSERT_TRUE(batch(h, "b", {1}, true).success);
  w->testDrain();
  std::future<void> closed;
  SignalGate wake("sortWake", 1, 1, w.get()), closing("writerCloseDrain", 0, 0, w.get()),
      calls("mergePolicyCall", 0, 0, w.get());
  auto rejects = std::make_shared<std::atomic<int>>(0);
  Signal::listen("rejectMergeSubmit", [target = w.get(), rejects](void* writer, void*, void*) -> void* {
    if (writer != target) return nullptr;
    ++*rejects;
    return writer;
  });
  auto clear = scope_guard([] { Signal::unlisten("rejectMergeSubmit"); });
  w->setMergeFactor(2);
  EXPECT_EQ(1, rejects->load());
  EXPECT_FALSE(w->testMergeRunning());
  EXPECT_EQ(2u, h.durableSegmentCount());
  Signal::unlisten("rejectMergeSubmit");
  ASSERT_TRUE(wake.wait());
  closed = std::async(std::launch::async, [&] { w->close(); });
  ASSERT_TRUE(closing.wait());
  wake.open();
  ASSERT_EQ(std::future_status::ready, closed.wait_for(10s));
  closed.get();
  EXPECT_FALSE(w->testMergeRunning());
  EXPECT_TRUE(calls.calls().empty());
}

} // namespace
