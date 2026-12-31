// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <future>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "luxir/plugin/Plugin.h"
#include "luxir/store/cache/CacheOptions.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/SourceFiles.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/util/Signal.h"
#include "luxir/util/random.h"
#include "test/CacheTestUtils.h"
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
  static void boundsPolicy(CollectionHelper& h, bool committedOnly = false, int minCandidates = 0) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string json = std::format(R"({{"merge_policy":{{"name":"example_bounds_overlap","params":{{"field":"ts_i","committed_only":{},"min_candidates":{}}}}}}})",
                                   committedOnly, minCandidates);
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
                         UpdateMessage::COMMIT).success);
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
  budget.setTotalBytes(16 << 20);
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
                          flatdoc("id","dead","ts_i",7)}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(batch(h, "c", {1,4}, true).success);
  ASSERT_TRUE(h.deleteById("dead", UpdateMessage::COMMIT).success);
  auto w = h.getIndexWriter();
  auto before = readDurableIndexInfo(w->dir);
  SignalGate retry("sortWake", 1, 0, w.get()), swapped("mergeSwap");
  int intersections = 0;
  Signal::listen("inspectFieldPresence", [&](void*, void* value, void*) -> void* {
    auto& record = *(const DecodedFieldRecord*)value;
    if (std::string_view(record.name) == "note_s" && ++intersections == 1) throw std::runtime_error("presence unavailable");
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("inspectFieldPresence"); });
  Signal::listen("indexSortOrder", [](void*, void*, void*) -> void* {
    return (void*)1;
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

TEST_F(MergeSelectionTest, coldNumericReadRefusalStallsOnlyTheAdmittedPair) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  LuxirNode cached(config);
  CollectionHelper h(cached, "cold_key");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  // The numeric blocks must extend past the cache chunk that holds the header.
  SplitMix64 random(17);
  auto install = [&](std::string_view prefix) {
    std::vector<Doc> docs;
    for (int i = 0; i < 12000; ++i)
      docs.push_back(flatdoc("id", std::string(prefix) + std::to_string(i), "ts_i", (int64_t)random()));
    return h.indexAll(docs, UpdateMessage::COMMIT).success;
  };
  ASSERT_TRUE(install("a"));
  ASSERT_TRUE(install("b"));
  sorted(h);
  w->testDrain();
  w->setMergeLimitDefaults(MergeLimitDefaults{.maxDocs = 24000, .vectorMaxDocs = 24000, .remoteMaxDocs = 24000});
  auto counts = cached.collections().storage().find<StrictLayer>()->counters;
  counts->discardUnpinned();
  auto original = w->snapshots.readers.getReader();
  auto& reader = original->segments()[0].postingsReader();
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
  SignalGate starts("mergeStart"), stalled("mergeStalledInputs"), swapped("mergeSwap");
  w->setMergeFactor(2);
  w->testDrain();
  ASSERT_EQ(1, refusals.load());
  ASSERT_EQ(1u, starts.calls().size());
  ASSERT_TRUE(stalled.wait());
  // The new proposal includes C, but the live-docs cap trims it to A+B again.
  ASSERT_TRUE(install("c"));
  w->testDrain();
  EXPECT_GE(stalled.calls().size(), 2u);
  ASSERT_EQ(1u, starts.calls().size());
  EXPECT_TRUE(swapped.calls().empty());
  ASSERT_TRUE(install("d"));
  w->testDrain();
  ASSERT_EQ(2u, starts.calls().size());
  ASSERT_EQ(1u, swapped.calls().size());
  auto layout = readDurableIndexInfo(w->dir);
  ASSERT_EQ(3u, layout->segments.size());
  for (auto& seg : original->segments()) {
    EXPECT_TRUE(std::ranges::contains(layout->segments, seg.segInfo.seg_id, &api::SegmentInfo::seg_id));
  }
  EXPECT_TRUE(std::ranges::contains(layout->segments, swapped.calls()[0][0], &api::SegmentInfo::seg_id));

  int placements = 0;
  Signal::listen("mergeExtentsPlaced", [&](void*, void*, void*) -> void* {
    ++placements;
    auto resident = [&] {
      OperationReadScope probe;
      return probe.scope.tryPin(reader.core().part(blocks, PartKind::COLUMN).whole()).has_value();
    };
    EXPECT_TRUE(resident());
    counts->discardUnpinned();
    EXPECT_FALSE(resident());
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("mergeExtentsPlaced"); });
  CollectionHelper::UpdateBuilder force;
  ASSERT_TRUE(h.submit(force.commit(true, 1)).success);
  w->testDrain();
  EXPECT_EQ(3u, starts.calls().size());
  EXPECT_EQ(2u, swapped.calls().size());
  EXPECT_EQ(1, placements);
}

TEST_F(MergeSelectionTest, pointAdmissionReleasesEachSparseShape) {
  CollectionHelper h(*node, "point_count");
  SchemaBuilder schema;
  for (auto name : {"aa", "bb"}) {
    auto& f = schema.field(name);
    f.type = api::FieldDef::FieldClass::INT;
    f.index = api::FieldDef::IndexMode::RANGE;
    f.multi = api::FieldDef::MultiMode::ARRAY;
  }
  schema.set(h.collection());
  std::vector<Doc> docs;
  for (int i = 0; i < 65536; ++i) {
    auto id = std::to_string(i);
    if (i % 3) docs.push_back(flatdoc("id", id, "aa", i % 7 ? vec_i(i,3,1) : vec_i(i,3),
                                      "bb", i % 5 ? vec_i(i,2) : vec_i(i,2,9)));
    else docs.push_back(flatdoc("id", id));
  }
  ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.deleteById("1", UpdateMessage::COMMIT).success);
  auto old = h.getIndexWriter();
  old->close();
  auto counts = std::make_shared<StrictStorageCounters>(minCacheChunk());
  StrictDirectory dir(std::shared_ptr<Directory>(old, &old->dir), counts);
  CommitSnapshotRegistry snapshots(dir);
  IndexRamBudget budget;
  IndexWriter writer(snapshots, {}, &budget);
  Signal::listen("mergeRowMaps", [&](void*, void*, void*) -> void* { budget.setTotalBytes(1); return nullptr; });
  int seen = 0;
  Signal::listen("countPointSpans", [&](void* source, void* record, void*) -> void* {
    auto& root = *(PostingsReader*)source;
    auto first = root.fieldInfo("aa");
    auto resident = [&](auto slice, PartKind kind) {
      OperationReadScope probe;
      return probe.scope.tryPin(root.core().part(slice, kind).whole()).has_value();
    };
    counts->discardUnpinned();
    bool inFirst = ((DecodedFieldRecord*)record)->name == first->name;
    EXPECT_EQ(inFirst, resident(first->docsBitmap(), PartKind::DOCS_BITMAP));
    EXPECT_EQ(inFirst, resident(first->endValueRanks(), PartKind::COLUMN_INDEX));
    if (++seen == 2) budget.setTotalBytes(0);
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("mergeRowMaps"); Signal::unlisten("countPointSpans"); });
  writer.mergeSegments();
  EXPECT_EQ(2, seen);
}

TEST_F(MergeSelectionTest, serialMinimumRefinesDeletedPointMultiplicity) {
  CollectionHelper h(*node, "point_minimum");
  SchemaBuilder schema;
  auto& f = schema.field("point");
  f.type = api::FieldDef::FieldClass::INT;
  f.index = api::FieldDef::IndexMode::RANGE;
  f.multi = api::FieldDef::MultiMode::ARRAY;
  schema.set(h.collection());
  std::vector<int64_t> many(65536, 7);
  ASSERT_TRUE(h.indexAll({flatdoc("id","dead","point",many), flatdoc("id","live","point",9)},
                         UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.deleteById("dead", UpdateMessage::COMMIT).success);
  auto& budget = node->getIndexRamBudget();
  auto cap = budget.totalBytes();
  auto restore = scope_guard([&] { budget.setTotalBytes(cap); Signal::unlisten("mergeHeaderLane"); });
  Signal::listen("mergeHeaderLane", [&](void* pool, void* minimum, void*) -> void* {
    if (pool == &budget) budget.setTotalBytes(*(int64_t*)minimum - 1);
    return nullptr;
  });
  SignalGate spans("countPointSpans"), swaps("mergeSwap");
  h.getIndexWriter()->mergeSegments();
  EXPECT_EQ(1u, spans.calls().size());
  EXPECT_EQ(1u, swaps.calls().size());
}

TEST_F(MergeSelectionTest, residentDictionaryAdmitsShortKeysBelowTheHeaderMinimum) {
  CollectionHelper h(*node, "resident_terms");
  for (int src = 0; src < 2; ++src) {
    std::vector<Doc> docs;
    for (int i = 0; i < 4096; ++i) docs.push_back(flatdoc("id", std::to_string(4096 * src + i)));
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto& budget = node->getIndexRamBudget();
  auto limit = budget.totalBytes();
  int64_t headerMinimum = 0, refined = 0;
  auto restore = scope_guard([&] {
    budget.setTotalBytes(limit);
    Signal::unlisten("mergeHeaderLane");
    Signal::unlisten("mergeSerialLane");
  });
  Signal::listen("mergeHeaderLane", [&](void* pool, void* minimum, void*) -> void* {
    if (pool == &budget) {
      headerMinimum = *(int64_t*)minimum;
      budget.setTotalBytes(headerMinimum - 1);
    }
    return nullptr;
  });
  Signal::listen("mergeSerialLane", [&](void* pool, void*, void* minimum) -> void* {
    if (pool == &budget) refined = *(int64_t*)minimum;
    return nullptr;
  });
  h.getIndexWriter()->mergeSegments();
  EXPECT_GT(refined, 0);
  EXPECT_LT(refined, headerMinimum);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  EXPECT_EQ(8192, reader->segments().front().postingsReader().maxDoc());
}

TEST_F(MergeSelectionTest, copiedStoredRangesReleaseThePreviousSource) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  LuxirNode cached(config);
  CollectionHelper h(cached, "stored_copy");
  SchemaBuilder schema;
  auto& field = schema.field("payload");
  field.type = api::FieldDef::FieldClass::TEXT;
  field.index = api::FieldDef::IndexMode::NONE;
  field.stored = true;
  schema.storedResource("_stored_").max_docs_per_chunk = 1;
  schema.set(h.collection());
  SplitMix64 random(17);
  for (int src = 0; src < 2; ++src) {
    std::vector<Doc> docs;
    for (int i = 0; i < 128; ++i) {
      std::string text(4096, ' ');
      for (auto& ch : text) ch = (char)('!' + random() % 90);
      docs.push_back(flatdoc("id", std::to_string(128 * src + i), "payload", text));
    }
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto snapshot = h.getIndexWriter()->snapshots.readers.getReader();
  auto& first = snapshot->segments().front().postingsReader();
  auto region = first.fieldInfo("_stored_")->stored()->chunks();
  ASSERT_GT(region.bytes, 4u << 16);
  auto counts = cached.collections().storage().find<StrictLayer>()->counters;
  counts->discardUnpinned();
  int sources = 0;
  counts->observeRounds([](auto asks) {
    for (const auto& ask : asks)
      if (ask.kind == PartKind::STORED) { EXPECT_LE(ask.extent.length(), 65536u); }
  });
  Signal::listen("storedFieldsMergeSource", [&](void*, void*, void* copy) -> void* {
    EXPECT_TRUE(*(bool*)copy);
    if (++sources == 2) {
      counts->discardUnpinned();
      OperationReadScope probe;
      EXPECT_FALSE(probe.scope.tryPin(first.core().part(region, PartKind::STORED).subrange(131072, 4096)));
    }
    return nullptr;
  });
  auto cleanup = scope_guard([&] { counts->observeRounds({}); Signal::unlisten("storedFieldsMergeSource"); });
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(h.submit(merge.commit(true, 1)).success);
  EXPECT_EQ(2, sources);
}

TEST_F(MergeSelectionTest, plainColumnsReleaseTheirValueWindowBeforeTheNextExtent) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  LuxirNode cached(config);
  CollectionHelper h(cached, "column_extent_eviction");
  SchemaBuilder schema;
  for (auto name : {"value", "tag"}) {
    auto& f = schema.field(name);
    f.type = std::string_view(name) == "tag" ? api::FieldDef::FieldClass::STRING : api::FieldDef::FieldClass::INT;
    f.index = api::FieldDef::IndexMode::NONE;
    f.column = true;
  }
  schema.set(h.collection());
  SplitMix64 random(271);
  for (int source = 0; source < 2; ++source) {
    std::vector<Doc> docs;
    for (int i = 0; i < 36864; ++i) {
      int64_t value = (int64_t)random();
      docs.push_back(flatdoc("id", std::to_string(source * 36864 + i), "value", value, "tag", std::to_string(value)));
    }
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto counts = cached.collections().storage().find<StrictLayer>()->counters;
  counts->discardUnpinned();
  auto snapshot = h.getIndexWriter()->snapshots.readers.getReader();
  auto& first = snapshot->segments().front().postingsReader();
  counts->observeRounds([](auto requests) {
    for (auto& request : requests) {
      if (request.kind == PartKind::COLUMN) { EXPECT_LE(request.extent.length(), 2u << 16); }
    }
  });
  std::atomic<int> checks = 0;
  Signal::listen("mergeColumnSource", [&](void* owner, void* rec, void*) -> void* {
    auto& reader = *(PostingsReader*)owner;
    if (reader.core().id() == first.core().id()) return nullptr;
    auto& field = *(DecodedFieldRecord*)rec;
    auto* old = first.fieldInfo((std::string_view)field.name);
    if (!old || (!old->numberColumn() && !old->bytesColumn())) return nullptr;
    auto slice = old->numberColumn() ? old->numberColumn()->blocks() : old->bytesColumn()->values;
    // An interior cache chunk cannot share the adjacent block directory or another field.
    EXPECT_GT(slice.bytes, 3u << 16);
    counts->discardUnpinned();
    OperationReadScope probe;
    EXPECT_FALSE(probe.scope.tryPin(first.core().part(slice, PartKind::COLUMN).subrange(slice.bytes - (1u << 16) - 4096, 4096)))
        << (std::string_view)field.name;
    ++checks;
    return nullptr;
  });
  auto cleanup = scope_guard([&] { counts->observeRounds({}); Signal::unlisten("mergeColumnSource"); });
  CollectionHelper::UpdateBuilder force;
  ASSERT_TRUE(h.submit(force.commit(true, 1)).success);
  EXPECT_EQ(2, checks.load());
}

TEST_F(MergeSelectionTest, droppedOriginalReadersReleaseAtTheirLastPlacement) {
  for (bool interleave : {false, true}) {
    SCOPED_TRACE(interleave);
    LuxirConfig config;
    config.store.backend = "ram";
    config.store.layers = {"strict"};
    LuxirNode cached(config);
    CollectionHelper h(cached);
    auto w = h.getIndexWriter();
    w->setMergeFactor(100);
    SchemaBuilder schema;
    schema.storedResource("_source_");
    schema.storedResource("_stored_").stored_copy = false;
    if (interleave) schema.indexSort("ts_i");
    schema.set(h.collection());
    // Source two opens at key 4, after source zero has emitted 1 and 3.
    for (auto pair : {std::array{1,3}, std::array{2,5}, std::array{4,6}}) {
      CollectionHelper::UpdateBuilder b;
      for (int key : pair) b.add(flatdoc("id",std::to_string(key),"ts_i",key,"body_t","original"));
      ASSERT_TRUE(h.submit(b.commit(true)).success);
    }
    auto manifest = readDurableIndexInfo(w->dir);
    std::vector<std::shared_ptr<InputFile>> originals;
    for (auto& seg : manifest->segments) {
      auto file = std::ranges::find_if(seg.files, [](const auto& f) { return isSourceDataFile(f.name); });
      ASSERT_NE(seg.files.end(), file);
      originals.push_back(w->dir.openFile(file->name, {.size = file->size}));
    }
    ASSERT_EQ(3u, originals.size());
    SchemaBuilder disable;
    disable.storedResource("_source_").enabled = false;
    disable.set(h.collection());
    auto counts = cached.collections().storage().find<StrictLayer>()->counters;
    bool checked = false;
    Signal::listen("mergeOpenOriginal", [&](void* writer, void* ord, void*) -> void* {
      if (writer != w.get() || (uintptr_t)ord != 2) return nullptr;
      counts->discardUnpinned();
      OperationReadScope probe;
      for (int i : {0,1}) {
        bool pinned = (bool)probe.scope.tryPin(ReadPart::wholeFile(*originals[i], PartKind::STORED).whole());
        EXPECT_EQ(interleave && i == 1, pinned);
      }
      checked = true;
      return nullptr;
    });
    auto stop = scope_guard([] { Signal::unlisten("mergeOpenOriginal"); });
    CollectionHelper::UpdateBuilder force;
    ASSERT_TRUE(h.submit(force.commit(true, 1)).success);
    EXPECT_TRUE(checked);
    EXPECT_EQ((std::vector<std::string>{"1","2","3","4","5","6"}), allIds(h));
  }
}

TEST_F(MergeSelectionTest, disjointPostingDictionariesPriceFromHeaders) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  LuxirNode cached(config);
  CollectionHelper h(cached, "range_price");
  SchemaBuilder schema;
  auto& key = schema.field("key_i");
  key.type = api::FieldDef::FieldClass::INT;
  key.index = api::FieldDef::IndexMode::NONE;
  key.column = true;
  schema.indexSort("key_i");
  schema.set(h.collection());
  for (char prefix : {'a', 'z'}) {
    std::vector<Doc> docs;
    std::string repeated;
    for (int n = 0; n < 48; ++n) { repeated += ' '; repeated += prefix; }
    for (int i = 2047; i >= 0; --i) {
      auto term = std::format("{}{:04}", prefix, i);
      docs.push_back(flatdoc("id", term, "key_i", i, "body_t", term + repeated));
    }
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto w = h.getIndexWriter();
  auto counts = cached.collections().storage().find<StrictLayer>()->counters;
  counts->discardUnpinned();
  auto& budget = cached.getIndexRamBudget();
  // Both sides together add 768 KiB of position deltas to dictionary
  // routing and placement. One side and the complete field lane fit here.
  budget.setTotalBytes(3328 << 10);
  SignalGate walks("mergePostingPriceWalk", 0, 0, &w->dir);
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(h.submit(merge.commit(true, 1)).success);
  EXPECT_TRUE(walks.calls().empty());
  EXPECT_EQ(1u, h.durableSegmentCount());
}

TEST_F(MergeSelectionTest, invertedStringSingletonSortsWithoutReadingDictionaryBytes) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  LuxirNode cached(config);
  CollectionHelper h(cached, "local_ords");
  SchemaBuilder schema;
  schema.indexSort("key_s");
  schema.set(h.collection());
  std::vector<Doc> docs;
  for (int i = 96; i >= 0; --i) docs.push_back(flatdoc("id", std::to_string(i), "key_s", std::format("k{:03}", i)));
  ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  auto counts = cached.collections().storage().find<StrictLayer>()->counters;
  std::array<uint64_t, 3> before;
  auto reads = [&] { return std::array{counts->checksOf(PartKind::TERM_BLOCKS), counts->checksOf(PartKind::TERM_OFFSETS),
                                       counts->checksOf(PartKind::TERM_TRIE)}; };
  Signal::listen("mergeOrderStart", [&](void*, void*, void*) -> void* { before = reads(); return nullptr; });
  int placements = 0;
  Signal::listen("mergeExtentsPlaced", [&](void*, void*, void*) -> void* {
    ++placements;
    EXPECT_EQ(before, reads());
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("mergeOrderStart"); Signal::unlisten("mergeExtentsPlaced"); });
  CollectionHelper::UpdateBuilder force;
  ASSERT_TRUE(h.submit(force.commit(true, 1)).success);
  EXPECT_EQ(1, placements);
}

TEST_F(MergeSelectionTest, unpublishedCatalogRefusalParksOnFirstAttempt) {
  for (bool expired : {false, true}) {
    SCOPED_TRACE(expired);
    LuxirConfig config;
    config.store.backend = "ram";
    config.store.layers = {"strict"};
    LuxirNode cached(config);
    CollectionHelper h(cached, "catalog_retry");
    auto w = h.getIndexWriter();
    w->setMergeFactor(100);
    auto flush = [&](std::initializer_list<std::string_view> ids) {
      auto& inverter = w->obtainInverter();
      for (auto id : ids) {
        inverter.startDoc();
        inverter.getIndexHandler("id").index(inverter, id);
        inverter.finishDoc();
      }
      w->releaseInverter(inverter, true);
      w->testDrain();
    };
    flush({"a"});
    flush({"b"});
    ASSERT_EQ(2u, w->segInfos.size());
    for (auto& [id, seg] : w->segInfos) {
      ASSERT_EQ(0, seg->firstCommitTime);
      ASSERT_FALSE(seg->sharedSegmentCore.load());
    }
    auto counts = cached.collections().storage().find<StrictLayer>()->counters;
    counts->discardUnpinned();
    auto attempts = std::make_shared<std::atomic<int>>(0);
    counts->observeRounds([attempts, expired](auto asks) {
      for (const auto& ask : asks) if (ask.kind == PartKind::CATALOG) {
        ++*attempts;
        if (expired) throw ReadExpiredError({"ram", "catalog_retry", "a", "1"}, ESTALE);
        throw cache::CacheFullError(ask.extent.length(), 1024, 1024, 0, 1024, true);
      }
    });
    auto restore = scope_guard([&] { counts->observeRounds({}); });
    SignalGate stalled("mergeStalledInputs", 0, 0, w.get()), wakes("sortWake", 0, 0, w.get()), starts("mergeStart");
    w->setMergeFactor(2);
    w->testDrain();
    auto last = w->testLastMergeFailure();
    ASSERT_TRUE(last);
    EXPECT_EQ("admit_sources", last->phase);
    if (expired) {
      EXPECT_NE(std::string::npos, last->message.find("incarnation=a"));
    } else {
      EXPECT_NE(std::string::npos, last->message.find("cache full"));
    }
    flush({"c", "d"}); // Another log level; the parked proposal is unchanged.
    ASSERT_TRUE(stalled.wait());
    std::this_thread::sleep_for(350ms); // Observe the absence of a timed retry.
    EXPECT_EQ(1, attempts->load());
    EXPECT_TRUE(wakes.calls().empty());

    flush({"e"}); // Joins A+B's level and changes the proposal.
    EXPECT_EQ(2, attempts->load());
    EXPECT_TRUE(wakes.calls().empty());
    EXPECT_TRUE(starts.calls().empty());
  }
}

TEST_F(MergeSelectionTest, idleSortCacheRefusalParksUntilLiveDocsChange) {
  CollectionHelper h(*node, "probe_cache_retry");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  ASSERT_TRUE(h.indexAll({flatdoc("id","a","note_s","x"), flatdoc("id","b"),
                         flatdoc("id","c"), flatdoc("id","d")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.deleteById("d", UpdateMessage::COMMIT).success);
  SchemaBuilder schema;
  schema.indexSort("note_s");
  schema.set(h.collection());
  w->testDrain();

  auto asks = std::make_shared<std::atomic<int>>(0);
  Signal::listen("inspectLiveBitmap", [writer = w.get(), asks](void* owner, void*, void*) -> void* {
    if (owner == writer) {
      ++*asks;
      throw CacheMemoryLimitError(cache::CacheFullError(1024, 1024, 1024, 0, 1024, true), {});
    }
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("inspectLiveBitmap"); });
  SignalGate wakes("sortWake", 0, 0, w.get()), starts("mergeStart"), checks("mergeSelection", 0, 0, w.get());
  IndexWriter::sortPassIdleMs = 0;
  w->setMergeFactor(99);
  w->testDrain();
  ASSERT_TRUE(h.indexAll({flatdoc("id","e","note_s","y")}, UpdateMessage::COMMIT).success);
  w->testDrain();
  ASSERT_GE(checks.calls().size(), 2u);
  std::this_thread::sleep_for(350ms); // Observe the absence of a timed retry.
  EXPECT_EQ(1, asks->load());
  EXPECT_TRUE(wakes.calls().empty());

  ASSERT_TRUE(h.deleteById("c", UpdateMessage::COMMIT).success);
  w->testDrain();
  EXPECT_EQ(2, asks->load());
  EXPECT_TRUE(wakes.calls().empty());
  EXPECT_TRUE(starts.calls().empty());
}

TEST_F(MergeSelectionTest, idleSortCacheRefusalOnlyParksTheCapturedOrder) {
  for (bool duringProbe : {false, true}) {
    SCOPED_TRACE(duringProbe);
    IndexWriter::sortPassIdleMs = -1;
    CollectionHelper h(*node, duringProbe ? "sort_during_refusal" : "sort_after_refusal");
    auto w = h.getIndexWriter();
    ASSERT_TRUE(h.indexAll({flatdoc("id","a","ts_i",3,"note_s","x"), flatdoc("id","b","ts_i",2),
                           flatdoc("id","c","ts_i",1)}, UpdateMessage::COMMIT).success);
    ASSERT_TRUE(h.deleteById("b", UpdateMessage::COMMIT).success);
    SchemaBuilder old;
    old.indexSort("note_s");
    old.set(h.collection());
    w->testDrain();
    auto before = readDurableIndexInfo(w->dir);
    ASSERT_EQ(1u, before->segments.size());
    ASSERT_GT(before->segments.front().live_gen, 0u);

    SignalGate probes("inspectSortCandidate", duringProbe ? 1 : 0, 0, w.get()), swaps("mergeSwap");
    auto attempts = std::make_shared<std::atomic<int>>(0);
    Signal::listen("inspectLiveBitmap", [writer = w.get(), attempts](void* owner, void*, void*) -> void* {
      if (owner == writer) {
        ++*attempts;
        throw CacheMemoryLimitError(cache::CacheFullError(1024, 1024, 1024, 0, 1024, true), {});
      }
      return nullptr;
    });
    auto remove = scope_guard([] { Signal::unlisten("inspectLiveBitmap"); });
    IndexWriter::sortPassIdleMs = 0;
    w->setMergeFactor(99);
    ASSERT_TRUE(probes.wait());
    if (!duringProbe) {
      w->testDrain();
      ASSERT_EQ(1, attempts->load());
      ASSERT_EQ(1u, w->stalledMerges.size());
      EXPECT_TRUE(w->stalledMerges.front().order);
    }

    SchemaBuilder next;
    next.indexSort("ts_i");
    next.set(h.collection());
    probes.open();
    w->testDrain();
    ASSERT_EQ(1, attempts->load());
    auto calls = probes.calls();
    ASSERT_GE(calls.size(), 2u);
    EXPECT_EQ(calls[0][1], calls[1][1]);
    EXPECT_EQ(before->segments.front().live_gen, calls[0][2]);
    EXPECT_EQ(calls[0][2], calls[1][2]);
    ASSERT_EQ(1u, swaps.calls().size());
    auto after = w->snapshots.readers.getReader();
    ASSERT_EQ(1u, after->segments().size());
    EXPECT_EQ("ts_i", describe(after->segments().front().segInfo.sort));
  }
}

TEST_F(MergeSelectionTest, policyCacheRefusalWaitsForExternalSelection) {
  CollectionHelper h(*node, "policy_cache_retry");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  ASSERT_TRUE(batch(h, "a", {1}, true).success);
  ASSERT_TRUE(batch(h, "b", {2}, true).success);
  w->testDrain();

  auto calls = std::make_shared<std::atomic<int>>(0);
  Signal::listen("mergePolicyCall", [writer = w.get(), calls](void* owner, void*, void*) -> void* {
    if (owner == writer) {
      ++*calls;
      throw CacheMemoryLimitError(cache::CacheFullError(1024, 1024, 1024, 0, 1024, true), {});
    }
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("mergePolicyCall"); });
  SignalGate wakes("sortWake", 0, 0, w.get()), starts("mergeStart");
  w->setMergeFactor(2);
  w->testDrain();
  std::this_thread::sleep_for(350ms); // Observe the absence of a timed retry.
  EXPECT_EQ(1, calls->load());
  EXPECT_TRUE(wakes.calls().empty());
  w->releaseInverter(single(*w, "c", 3), true);
  w->testDrain();
  EXPECT_EQ(2, calls->load());
  EXPECT_TRUE(wakes.calls().empty());
  EXPECT_TRUE(starts.calls().empty());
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

TEST_F(MergeSelectionTest, policyWithFourCandidateMinimumRunsItsSecondSpec) {
  CollectionHelper h(*node, "four_candidates");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  ASSERT_TRUE(batch(h, "a", {1}, true).success);
  ASSERT_TRUE(batch(h, "b", {1}, true).success);
  {
    SignalGate fail("mergeStart", 1, 1, nullptr, true);
    fail.open();
    w->setMergeFactor(2);
    w->testDrain();
    ASSERT_EQ(1u, fail.calls().size());
  }
  ASSERT_EQ(1u, w->stalledMerges.size());
  auto parked = w->stalledMerges.front().sources;
  w->setMergeFactor(100);
  ASSERT_TRUE(batch(h, "c", {9}, true).success);
  ASSERT_TRUE(batch(h, "d", {9}, true).success);
  w->testDrain();

  SignalGate policy("mergePolicyCall", 0, 0, w.get()), swaps("mergeSwap");
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
    EXPECT_EQ(1u, policy.calls().size());
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("mergeStart"); });
  boundsPolicy(h, false, 4);
  w->testDrain();
  ASSERT_EQ(1u, swaps.calls().size());
  auto after = readDurableIndexInfo(w->dir);
  ASSERT_EQ(3u, after->segments.size());
  for (const auto& source : parked) {
    EXPECT_TRUE(std::ranges::contains(after->segments, source.first, &api::SegmentInfo::seg_id));
  }
}

TEST_F(MergeSelectionTest, cappedLevelReplansPastManyStalls) {
  CollectionHelper h(*node, "many_stalls");
  auto w = h.getIndexWriter();
  w->setMergeLimitDefaults(MergeLimitDefaults{.maxDocs = 2, .vectorMaxDocs = 2, .remoteMaxDocs = 2});
  w->setMergeFactor(2);
  constexpr int pairs = 8;
  {
    SignalGate fail("mergeStart", 1, pairs, nullptr, true);
    fail.open();
    for (int i = 0; i < 2 * pairs; ++i) {
      w->releaseInverter(single(*w, std::to_string(i), i), true);
      w->testDrain();
    }
    ASSERT_EQ((size_t)pairs, fail.calls().size());
  }
  SignalGate policy("mergePolicyCall", 0, 0, w.get()), starts("mergeStart");
  w->setMergeFactor(3);
  w->testDrain();
  EXPECT_EQ((size_t)pairs, policy.calls().size());
  EXPECT_TRUE(starts.calls().empty());
  ASSERT_EQ((size_t)pairs, w->stalledMerges.size());
  size_t sources = 0;
  size_t votes = 0;
  for (const auto& stall : w->stalledMerges) {
    sources += stall.sources.size();
    votes += stall.votedProposal.size();
  }
  EXPECT_EQ(2 * pairs, sources);
  // Each proposal saves a vote for the stall that blocked it, the last one too.
  EXPECT_EQ(pairs * (pairs + 1), votes);
}

// The float segment keeps live vectors and one deletion. New segments use
// BIT, so choosing a side requires an off-lock membership read. Its two live
// rows put it on a pair's log policy level.
static void installHistoricalVector(CollectionHelper& h) {
  auto w = h.getIndexWriter();
  w->perInverterRamBytes = 1;
  ASSERT_TRUE(h.indexAll({flatdoc("id","float","emb_v",std::vector<float>(16, 0.5f)),
                          flatdoc("id","float2","emb_v",std::vector<float>(16, 0.5f)),
                          flatdoc("id","gone")}, UpdateMessage::NO_COMMIT).success);
  w->testDrain();
  SchemaBuilder schema;
  auto& field = schema.field("emb_v");
  field.type = api::FieldDef::FieldClass::VECTOR;
  field.dims = 16;
  field.metric = api::VectorMetric::HAMMING;
  schema.set(h.collection());
  ASSERT_TRUE(h.deleteById("gone", UpdateMessage::COMMIT).success);
  w->testDrain();
}

static IndexResult bitPair(CollectionHelper& h, std::string prefix, bool wait) {
  CollectionHelper::UpdateBuilder batch;
  batch.add(flatdoc("id",prefix+"0","emb_v",std::vector<float>(16,1)));
  batch.add(flatdoc("id",prefix+"1","emb_v",std::vector<float>(16,1)));
  return h.submit(batch.commit(wait));
}

TEST_F(MergeSelectionTest, flushDuringIncompatibleVoteGetsItsOrdinaryPair) {
  CollectionHelper h(*node, "vote_flush");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  installHistoricalVector(h);
  ASSERT_TRUE(bitPair(h, "b", true).success);
  std::future<IndexResult> waiter;
  PublishedLayouts published(*w);
  SignalGate vote("inspectMergeMembership", 1, 1, w.get()), flush("flushInstalled", 0, 0, w.get()), swap("mergeSwap");
  w->setMergeFactor(2);
  ASSERT_TRUE(vote.wait());
  waiter = std::async(std::launch::async, [&] { return bitPair(h, "c", true); });
  ASSERT_TRUE(flush.wait());
  vote.open();
  auto result = waiter.get();
  ASSERT_TRUE(result.success);
  w->testDrain();
  ASSERT_EQ(1u, swap.calls().size());
  EXPECT_TRUE(std::ranges::contains(published.of(result), std::pair<uint64_t,int>{swap.calls()[0][0], 4}));
}

TEST_F(MergeSelectionTest, disjointFlushDoesNotRepeatAStalledVectorVote) {
  CollectionHelper h(*node, "stalled_vote");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  w->perInverterRamBytes = 1;
  ASSERT_TRUE(h.indexAll({flatdoc("id","first","emb_v",std::vector<float>(16, 0.5f)),
                          flatdoc("id","other")}, UpdateMessage::NO_COMMIT).success);
  w->testDrain();
  installHistoricalVector(h);
  {
    SignalGate fail("mergeStart", 1, 1, nullptr, true);
    w->setMergeFactor(2);
    ASSERT_TRUE(fail.wait());
    fail.open();
    w->testDrain();
  }
  w->setMergeFactor(100);
  ASSERT_TRUE(bitPair(h, "bit", true).success);
  w->testDrain();
  std::future<IndexResult> waiter;
  SignalGate vote("inspectMergeMembership", 1, 2, w.get()), flush("flushInstalled", 0, 0, w.get());
  w->setMergeFactor(3);
  ASSERT_TRUE(vote.wait());
  // The nine-row flush changes the policy inputs but belongs to a different tier.
  waiter = std::async(std::launch::async, [&] { return batch(h, "later", {1,2,3,4,5,6,7,8,9}, true); });
  ASSERT_TRUE(flush.wait());
  vote.open(1);
  ASSERT_EQ(std::future_status::ready, waiter.wait_for(5s));
  EXPECT_TRUE(waiter.get().success);
  w->testDrain();
  EXPECT_EQ(1u, vote.calls().size());
  EXPECT_EQ(4u, h.durableSegmentCount());
}

TEST_F(MergeSelectionTest, crossedLayoutsTryAnotherGroup) {
  CollectionHelper h(*node, "crossed_layouts");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  SchemaBuilder schema;
  auto& left = schema.field("left");
  auto& right = schema.field("right");
  for (auto* field : {&left, &right}) {
    field->type = api::FieldDef::FieldClass::STRING;
    field->column = true;
  }
  using Mode = api::FieldDef::IndexMode;
  for (bool leftIndexed : {false, true}) {
    left.index = leftIndexed ? Mode::MATCH : Mode::NONE;
    right.index = leftIndexed ? Mode::NONE : Mode::MATCH;
    schema.set(h.collection());
    for (int i = 0; i < 2; ++i) {
      auto id = std::format("{}{}", leftIndexed ? "new" : "old", i);
      ASSERT_TRUE(h.index(flatdoc("id", id, "left", "l", "right", "r"), UpdateMessage::COMMIT).success);
    }
  }
  right.index = Mode::MATCH;
  schema.set(h.collection());
  w->testDrain();
  auto before = readDurableIndexInfo(w->dir);
  ASSERT_EQ(4u, before->segments.size());

  SignalGate starts("mergeStart", 1, 1, nullptr, true), swaps("mergeSwap");
  w->setMergeFactor(4);
  ASSERT_TRUE(starts.wait());
  starts.open();
  w->testDrain();
  ASSERT_EQ(1u, swaps.calls().size());
  EXPECT_EQ(2u, starts.calls().size());
  auto failure = w->testLastMergeFailure();
  ASSERT_TRUE(failure);
  EXPECT_EQ((std::vector<uint64_t>{before->segments[0].seg_id, before->segments[1].seg_id}), failure->sourceSegIds);
  auto reader = w->snapshots.readers.getReader();
  ASSERT_EQ(3u, reader->segments().size());
  auto* merged = reader->findSegment(swaps.calls()[0][0]);
  ASSERT_NE(nullptr, merged);
  auto& postings = merged->postingsReader();
  EXPECT_EQ(2, postings.maxDoc());
  ASSERT_NE(nullptr, postings.fieldInfo("left"));
  ASSERT_NE(nullptr, postings.fieldInfo("right"));
  EXPECT_NE(nullptr, postings.fieldInfo("left")->ordColumn());
  EXPECT_NE(nullptr, postings.fieldInfo("right")->bytesColumn());
}

TEST_F(MergeSelectionTest, sparseLayoutsSkipExpensiveStartingPoints) {
  CollectionHelper h(*node, "sparse_layouts");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  SchemaBuilder schema;
  auto& left = schema.field("left");
  auto& right = schema.field("right");
  auto& heavy = schema.field("heavy");
  for (auto* field : {&left, &right, &heavy}) {
    field->type = api::FieldDef::FieldClass::STRING;
    field->column = true;
  }
  using Mode = api::FieldDef::IndexMode;
  heavy.index = Mode::NONE;
  const std::string large(512 << 10, 'h');
  auto layout = [&](bool leftIndexed) {
    left.index = leftIndexed ? Mode::MATCH : Mode::NONE;
    right.index = leftIndexed ? Mode::NONE : Mode::MATCH;
    schema.set(h.collection());
  };
  layout(false);
  ASSERT_TRUE(h.index(flatdoc("id", "a", "left", "l", "right", "r", "heavy", large), UpdateMessage::COMMIT).success);
  layout(true);
  ASSERT_TRUE(h.index(flatdoc("id", "b", "left", "l", "right", "r", "heavy", large), UpdateMessage::COMMIT).success);
  layout(false);
  ASSERT_TRUE(h.index(flatdoc("id", "c", "left", "l"), UpdateMessage::COMMIT).success);
  layout(true);
  ASSERT_TRUE(h.index(flatdoc("id", "d", "right", "r"), UpdateMessage::COMMIT).success);
  w->testDrain();
  auto before = readDurableIndexInfo(w->dir);
  ASSERT_EQ(4u, before->segments.size());

  // Allow the small columns' fixed buffers but refuse the large dictionary estimate.
  w->maxMergeWorkingSetBytes = (1024 + 256) << 10;
  w->setMergeFactor(4);
  w->testDrain();
  auto reader = w->snapshots.readers.getReader();
  ASSERT_EQ(3u, reader->segments().size());
  EXPECT_NE(nullptr, reader->findSegment(before->segments[0].seg_id));
  EXPECT_NE(nullptr, reader->findSegment(before->segments[1].seg_id));
  EXPECT_EQ(nullptr, reader->findSegment(before->segments[2].seg_id));
  EXPECT_EQ(nullptr, reader->findSegment(before->segments[3].seg_id));
  EXPECT_FALSE(w->testLastMergeFailure());
}

TEST_F(MergeSelectionTest, compatibleLayoutsSkipExpensiveStartingPoint) {
  CollectionHelper h(*node, "compatible_layouts");
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  SchemaBuilder schema;
  auto& field = schema.field("value");
  field.type = api::FieldDef::FieldClass::STRING;
  field.column = true;
  field.index = api::FieldDef::IndexMode::NONE;
  schema.set(h.collection());
  const std::string large(512 << 10, 'h');
  ASSERT_TRUE(h.index(flatdoc("id", "a", "value", large), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.index(flatdoc("id", "b", "value", "b"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.index(flatdoc("id", "c", "value", "c"), UpdateMessage::COMMIT).success);
  w->testDrain();
  auto before = readDurableIndexInfo(w->dir);
  ASSERT_EQ(3u, before->segments.size());

  w->maxMergeWorkingSetBytes = (1024 + 256) << 10;
  w->setMergeFactor(3);
  w->testDrain();
  auto after = readDurableIndexInfo(w->dir);
  ASSERT_EQ(2u, after->segments.size());
  EXPECT_EQ(before->segments[0].seg_id, after->segments[0].seg_id);
  EXPECT_EQ(2, after->segments[1].max_doc);
  EXPECT_FALSE(w->testLastMergeFailure());
}

static void addDisputedPresenceSources(CollectionHelper& h, int liveRows = 1) {
  auto w = h.getIndexWriter();
  w->setMergeFactor(100);
  SchemaBuilder schema;
  auto& field = schema.field("value");
  field.type = api::FieldDef::FieldClass::INT;
  schema.set(h.collection());
  CollectionHelper::UpdateBuilder old;
  old.add(flatdoc("id", "old0", "value", 1));
  old.add(flatdoc("id", "gone"));
  for (int i = 1; i < liveRows; ++i) old.add(flatdoc("id", "old" + std::to_string(i)));
  // Not committed yet, so the type can still change.
  ASSERT_TRUE(h.submit(old).success);
  field.type = api::FieldDef::FieldClass::DATE;
  schema.set(h.collection());
  for (std::string prefix : {"new", "peer"}) {
    CollectionHelper::UpdateBuilder batch;
    for (int i = 0; i < liveRows; ++i) batch.add(flatdoc("id", prefix + std::to_string(i), "value", 2));
    ASSERT_TRUE(h.submit(batch.commit(true)).success);
  }
  ASSERT_TRUE(h.deleteById("gone", UpdateMessage::COMMIT).success);
  w->testDrain();
}

TEST_F(MergeSelectionTest, disputedPresenceReadRetriesWithoutAWrite) {
  CollectionHelper h(*node, "disputed_presence_retry");
  addDisputedPresenceSources(h);
  auto w = h.getIndexWriter();
  auto before = readDurableIndexInfo(w->dir);
  ASSERT_EQ(3u, before->segments.size());

  int attempts = 0;
  Signal::listen("inspectFieldPresence", [&](void*, void* field, void*) -> void* {
    if (std::string_view(((const DecodedFieldRecord*)field)->name) == "value" && ++attempts == 1)
      throw std::runtime_error("disputed field presence read failed");
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("inspectFieldPresence"); });
  ExpectLog refused("disputed field presence read failed");
  SignalGate swap("mergeSwap");
  w->setMergeFactor(3);
  ASSERT_TRUE(swap.wait());
  w->testDrain();
  EXPECT_EQ(2, attempts);
  EXPECT_EQ(1u, refused.suppressed());
  auto after = readDurableIndexInfo(w->dir);
  ASSERT_EQ(2u, after->segments.size());
  EXPECT_EQ(before->segments[0].seg_id, after->segments[0].seg_id);
  EXPECT_EQ(2, after->segments[1].max_doc);
}

TEST_F(MergeSelectionTest, disputedPresenceRamRefusalWakesWithoutAWrite) {
  CollectionHelper h(*node, "disputed_presence_budget");
  // One delete out of 65 rows is sparse on disk and reserves RAM on decode.
  addDisputedPresenceSources(h, 64);
  auto old = h.getIndexWriter();
  old->close();
  CommitSnapshotRegistry snapshots(old->dir);
  IndexRamBudget budget(1);
  IndexWriter w(snapshots, {}, &budget);
  SignalGate swap("mergeSwap");
  w.setMergeFactor(3);
  w.testDrain();

  auto failure = w.testLastMergeFailure();
  ASSERT_TRUE(failure);
  EXPECT_EQ("admit_sources", failure->phase);
  EXPECT_TRUE(failure->message.contains("configured limit is 1"));
  EXPECT_TRUE(swap.calls().empty());

  budget.setTotalBytes(16 << 20);
  ASSERT_TRUE(swap.wait());
  w.testDrain();
  EXPECT_EQ(2u, snapshots.readers.getReader()->segments().size());
}

TEST_F(MergeSelectionTest, retiringIdleCandidateDuringOrdinaryVoteRestartsSelection) {
  CollectionHelper h(*node);
  sorted(h);
  ASSERT_TRUE(batch(h, "s", {5,4,3,2,1}, true).success);
  auto retiredId = readDurableIndexInfo(h.getIndexWriter()->dir)->segments.front().seg_id;
  installHistoricalVector(h);
  auto w = h.getIndexWriter();
  SignalGate probe("inspectSortCandidate", 1, 1, w.get()), vote("inspectMergeMembership", 1, 1, w.get()), swaps("mergeSwap");
  SignalGate admits("admitSortCandidate", 0, 0, w.get());
  IndexWriter::sortPassIdleMs = 0;
  w->setMergeFactor(2);
  ASSERT_TRUE(probe.wait());
  ASSERT_TRUE(bitPair(h, "b", false).success);
  probe.open();
  ASSERT_TRUE(vote.wait());
  ASSERT_TRUE(h.deleteByIds({"s0","s1","s2","s3","s4"}, UpdateMessage::COMMIT).success);
  vote.open();
  w->testDrain();
  EXPECT_TRUE(std::ranges::none_of(admits.calls(), [&](const auto& call) { return call[1] == retiredId; }));
  EXPECT_TRUE(swaps.calls().empty());
  EXPECT_EQ((std::vector<std::string>{"b0","b1","float","float2"}), allIds(h));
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
  Signal::listen("indexSortOrder", [&](void*, void*, void*) -> void* {
    ++attempts;
    return (void*)1;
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
  SignalGate swapped("mergeSwap");
  h.collection().updateSchema(plain, api::SchemaRequest_::Mode::SET);
  ASSERT_TRUE(swapped.wait());
  w->testDrain();
  EXPECT_EQ(1u, swapped.calls().size());
}

TEST_F(MergeSelectionTest, expiredPrivateCatalogRetriesWithANewOutput) {
  for (int phase = 0; phase < 3; ++phase) {
    SCOPED_TRACE(phase);
    bool overlay = phase != 0, vectorPage = phase == 2;
    IvfTestGuard train;
    LuxirConfig config;
    config.store.backend = "ram";
    config.store.layers = {"strict"};
    LuxirNode strict(config);
    CollectionHelper h(strict, "expired_output");
    auto w = h.getIndexWriter();
    w->setMergeFactor(100);
    if (overlay) {
      SchemaBuilder schema;
      if (!vectorPage) schema.indexSort("ts_i");
      auto& vec = schema.field("emb_v");
      vec.type = api::FieldDef_::FieldClass::VECTOR;
      vec.column = true;
      vec.metric = api::VectorMetric::L2;
      if (vectorPage) vec.ann = rabitqAnn(1);
      schema.set(h.collection());
      for (auto id : {"a","b"}) {
        CollectionHelper::UpdateBuilder docs;
        if (vectorPage) {
          // Force an interior value page that cannot be resident with the catalog.
          for (int i = 0; i < 64; ++i)
            docs.add(flatdoc("id", id + std::to_string(i), "emb_v", std::vector<float>(512, (float)i)));
        } else {
          nested_test::add(docs, std::string(R"({"id":")") + id + R"(","ts_i":2,"parts_nested":[{"n_i":1}],"emb_v":[1,2,3,4,5,6,7,8]})");
        }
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
    auto hook = vectorPage ? "vectorBuildField" : overlay ? "mergedPostingsReader" : "verifyIndexSort";
    Signal::listen(hook, [&](void*, void*, void*) -> void* { verifying = true; return nullptr; });
    bool expired = false;
    counts->observeRounds([&](auto asks) {
      if (verifying && !expired && std::ranges::any_of(asks, [&](const auto& ask) { return ask.kind == (vectorPage ? PartKind::VECTORS : PartKind::CATALOG); })) {
        if (vectorPage) {
          for (const auto& ask : asks) { EXPECT_LE(ask.extent.length(), 64u << 10); }
        }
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
    EXPECT_EQ(vectorPage ? "merge_vector_overlay" : overlay ? "merged_postings_reader" : "verify_index_sort", failure->phase);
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
  // One row: the log policy levels a's one live row alike.
  waiter = std::async(std::launch::async, [&] { return batch(h, "b", {6}, true); });
  ASSERT_TRUE(joined.wait());
  EXPECT_TRUE(w->dir.openFile(file));
  probe.open();
  auto result = waiter.get();
  ASSERT_TRUE(result.success);
  w->testDrain();
  ASSERT_EQ(1u, swaps.calls().size());
  EXPECT_EQ((std::vector<std::pair<uint64_t,int>>{{swaps.calls()[0][0], 2}}), published.of(result));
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
  EXPECT_NE(std::string::npos, queued.result.what().find("see server log"));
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
  EXPECT_NE(std::string::npos, force.result.what().find("see server log"));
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
