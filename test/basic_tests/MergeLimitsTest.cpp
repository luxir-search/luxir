// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Collection merge limits (MergePolicyDef max_merged_segment_bytes,
// max_merged_segment_docs, deletes_pct_allowed, idle_merge_after_ms), the
// merge working-set gate, the log policy's cap-fill and idle merges and the
// writer's delete-reclaim merges.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <format>
#include <map>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "luxir/server/LuxirNode.h"
#include "luxir/index/LogMergePolicy.h"
#include "luxir/index/MergePolicyRegistry.h"
#include "luxir/index/SegmentMerger.h"
#include "luxir/reader/Postings.h"
#include "test/CollectionHelper.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/SignalGate.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {

class MergeLimitsTest : public LuxirTest {
protected:
  // Sets the collection's merge_policy (a MergePolicyDef in JSON).
  static void setMergePolicy(CollectionHelper& helper, std::string_view json) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string text = R"({"merge_policy":)" + std::string(json) + "}";
    ASSERT_TRUE(api::read_json(def, text, arena)) << text;
    helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  }

  // One segment of `docs` documents with ids prefix0..; waits for the merges
  // it starts.
  static void addSegment(CollectionHelper& helper, std::string_view prefix, int docs = 2) {
    CollectionHelper::UpdateBuilder request;
    for (int i = 0; i < docs; i++) request.add(flatdoc("id", std::format("{}{}", prefix, i), "tag_s", "t"));
    request.commit(true);
    ASSERT_TRUE(helper.submit(request).success);
  }

  static void addSegments(CollectionHelper& helper, std::string_view prefix, int segments, int docs = 2) {
    for (int s = 0; s < segments; s++) addSegment(helper, std::format("{}{}_", prefix, s), docs);
  }

  static void deleteIds(CollectionHelper& helper, std::initializer_list<std::string> ids) {
    ASSERT_TRUE(helper.deleteByIds(ids, UpdateMessage::COMMIT).success);
  }

  static void forceMergeToOne(CollectionHelper& helper) {
    CollectionHelper::UpdateBuilder update;
    update.commit(true, 1);
    ASSERT_TRUE(helper.submit(update).success);
  }

  static std::vector<IndexWriter::SegmentStats> segments(CollectionHelper& helper) {
    auto stats = helper.getIndexWriter()->stats(true).segmentStats;
    std::ranges::sort(stats, {}, &IndexWriter::SegmentStats::minUpdateVersion);
    return stats;
  }

  // One terminal segment of 8 docs (ids a0_0..a3_1) under a doc cap of 8.
  static void buildTerminalSegment(CollectionHelper& helper, std::string_view extra) {
    setMergePolicy(helper, R"({"params":{"merge_factor":2},"max_merged_segment_docs":8)" + std::string(extra) + "}");
    addSegments(helper, "a", 4);
  }

  // Live docs of each segment, ascending.
  static std::vector<int32_t> liveDocs(CollectionHelper& helper) {
    std::vector<int32_t> live;
    for (const auto& segment : segments(helper)) live.push_back(segment.liveDocs);
    std::ranges::sort(live);
    return live;
  }
};

}  // namespace

TEST_F(MergeLimitsTest, defaultsFollowCollectionKind) {
  auto generic = resolveMergeLimits(nullptr, false, false);
  EXPECT_EQ(MergeLimits::DEFAULT_MAX_BYTES, generic.maxMergedSegmentBytes);
  EXPECT_EQ(MergeLimits::DEFAULT_MAX_DOCS, generic.maxMergedSegmentDocs);
  EXPECT_EQ(MergeLimits::DEFAULT_DELETES_PCT_ALLOWED, generic.deletesPctAllowed);
  EXPECT_EQ(MergeLimits::DEFAULT_IDLE_MERGE_AFTER_MS, generic.idleMergeAfterMs);
  auto vectors = resolveMergeLimits(nullptr, false, true);
  EXPECT_EQ(MergeLimits::VECTOR_MAX_BYTES, vectors.maxMergedSegmentBytes);
  EXPECT_EQ(MergeLimits::VECTOR_MAX_DOCS, vectors.maxMergedSegmentDocs);
  auto remote = resolveMergeLimits(nullptr, true, true);
  EXPECT_EQ(MergeLimits::REMOTE_MAX_BYTES, remote.maxMergedSegmentBytes);
  EXPECT_EQ(MergeLimits::REMOTE_MAX_DOCS, remote.maxMergedSegmentDocs);
  // Explicit fields win, 0 included.
  api::MergePolicyDef def;
  def.max_merged_segment_bytes = 0;
  def.deletes_pct_allowed = 50;
  def.idle_merge_after_ms = 0;
  auto explicitLimits = resolveMergeLimits(&def, true, false);
  EXPECT_EQ(0u, explicitLimits.maxMergedSegmentBytes);
  EXPECT_EQ(MergeLimits::REMOTE_MAX_DOCS, explicitLimits.maxMergedSegmentDocs);
  EXPECT_EQ(50, explicitLimits.deletesPctAllowed);
  EXPECT_EQ(0, explicitLimits.idleMergeAfterMs);
}

TEST_F(MergeLimitsTest, invalidLimitsFailTheSchema) {
  CollectionHelper helper("merge_limits_invalid");
  std::pmr::monotonic_buffer_resource arena;
  for (std::string_view json : {R"({"deletes_pct_allowed":0})", R"({"max_merged_segment_docs":4294967296})",
                                 R"({"idle_merge_after_ms":2592000001})"}) {
    api::SchemaDef def;
    std::string text = R"({"merge_policy":)" + std::string(json) + "}";
    ASSERT_TRUE(api::read_json(def, text, arena)) << text;
    EXPECT_ANY_THROW(helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET)) << json;
  }
}

// Background merges stop short of the doc cap and segments over half of it
// stop merging; a force merge overrides the cap.
TEST_F(MergeLimitsTest, naturalMergesRespectMaxMergedSegmentDocs) {
  CollectionHelper helper("merge_limits_docs");
  setMergePolicy(helper, R"({"params":{"merge_factor":2},"max_merged_segment_docs":6})");
  addSegments(helper, "a", 8);
  EXPECT_EQ((std::vector<int32_t>{4, 4, 4, 4}), liveDocs(helper));
  for (const auto& segment : segments(helper)) EXPECT_TRUE(segment.terminal);
  forceMergeToOne(helper);
  EXPECT_EQ(std::vector<int32_t>{16}, liveDocs(helper));
}

TEST_F(MergeLimitsTest, naturalMergesRespectMaxMergedSegmentBytes) {
  CollectionHelper helper("merge_limits_bytes");
  // Docs large enough that their terms, not per-segment overhead, size a segment.
  auto addBulky = [&](std::string_view prefix) {
    CollectionHelper::UpdateBuilder request;
    for (int i = 0; i < 20; i++) {
      std::string body;
      for (int w = 0; w < 300; w++) body += std::format("{}d{}w{} ", prefix, i, w);
      request.add(flatdoc("id", std::format("{}{}", prefix, i), "body_t", body));
    }
    request.commit(true);
    ASSERT_TRUE(helper.submit(request).success);
  };
  setMergePolicy(helper, R"({"params":{"merge_factor":2},"max_merged_segment_docs":0,"max_merged_segment_bytes":0})");
  addBulky("p");
  uint64_t cap = helper.getIndexWriter()->segInfos.begin()->second->mergeBytes() * 5 / 2;
  setMergePolicy(helper, std::format(R"({{"params":{{"merge_factor":2}},"max_merged_segment_docs":0,)"
                                     R"("max_merged_segment_bytes":{}}})", cap));
  for (int s = 0; s < 8; s++) addBulky(std::format("a{}_", s));
  auto iw = helper.getIndexWriter();
  EXPECT_GE(iw->segInfos.size(), 3u);
  for (const auto& [segId, seg] : iw->segInfos) EXPECT_LE(seg->mergeBytes(), cap) << segId;
  // Both caps 0: unlimited, so merging resumes.
  setMergePolicy(helper, R"({"params":{"merge_factor":2},"max_merged_segment_docs":0,"max_merged_segment_bytes":0})");
  for (int s = 0; s < 4; s++) addBulky(std::format("b{}_", s));
  uint64_t largest = 0;
  for (const auto& [segId, seg] : iw->segInfos) largest = std::max(largest, seg->mergeBytes());
  EXPECT_GT(largest, cap);
}

// The source files a segment references are carried by a merge, not rewritten:
// they stay out of the size the caps and the log policy levels see, for a
// flushed segment and for a merged one that lists its inputs' files.
TEST_F(MergeLimitsTest, mergeBytesLeaveOutSharedSourceFiles) {
  CollectionHelper helper("merge_limits_shared_sources");
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(100);
  {
    SchemaBuilder b;
    auto& source = b.storedResource(Postings::SOURCE_RESOURCE);
    source.min_file_bytes = 0;  // a merge references the inputs' files as they are
    source.max_files = 100;
    b.set(helper.collection());
  }
  auto check = [&](size_t expectedSegments) {
    ASSERT_EQ(expectedSegments, iw->segInfos.size());
    for (const auto& [segId, seg] : iw->segInfos) {
      ASSERT_FALSE(seg->sharedFiles.empty()) << segId;
      uint64_t all = 0, shared = 0;
      for (const auto& file : seg->baseFiles) all += file.size;
      for (const auto& file : seg->sharedFiles) shared += file.size;
      ASSERT_GT(shared, 0u) << segId;
      EXPECT_EQ(all - shared, seg->mergeBytes()) << segId;
      EXPECT_EQ(seg->mergeBytes(), seg->liveMergeBytes()) << segId;
    }
  };
  addSegment(helper, "a");
  addSegment(helper, "b");
  check(2);
  forceMergeToOne(helper);
  check(1);
  EXPECT_EQ(2u, iw->segInfos.begin()->second->sharedFiles.size());
}

// A segment's deletes bring it back under half of the cap, and lower its
// log policy level, so it merges with smaller segments again.
TEST_F(MergeLimitsTest, mostlyDeletedLargeSegmentRejoinsMerges) {
  CollectionHelper helper("merge_limits_rejoin");
  setMergePolicy(helper, R"({"params":{"merge_factor":2},"max_merged_segment_docs":6,"deletes_pct_allowed":100})");
  addSegments(helper, "a", 2);
  ASSERT_EQ(std::vector<int32_t>{4}, liveDocs(helper));
  deleteIds(helper, {"a0_0", "a0_1", "a1_0"});
  addSegment(helper, "b", 1);
  auto stats = segments(helper);
  ASSERT_EQ(1u, stats.size());
  EXPECT_EQ(2, stats[0].maxDoc);
  EXPECT_EQ(2, stats[0].liveDocs);
}

// Deletes move segments down to a live-row level no flush lands on: the next
// flush still starts the merge that level has due.
TEST_F(MergeLimitsTest, levelLoweredByDeletesMergesOnAnotherLevelsFlush) {
  CollectionHelper helper("merge_limits_lowered");
  setMergePolicy(helper, R"({"params":{"merge_factor":3},"deletes_pct_allowed":100})");
  // 9 docs are level 2 at merge_factor 3; with one deleted, 8 are level 1.
  addSegments(helper, "a", 2, 9);
  deleteIds(helper, {"a0_0", "a1_0"});
  addSegment(helper, "b", 9);
  deleteIds(helper, {"b0"});
  ASSERT_EQ((std::vector<int32_t>{8, 8, 8}), liveDocs(helper));
  addSegment(helper, "c", 9);
  EXPECT_EQ((std::vector<int32_t>{9, 24}), liveDocs(helper));
}

// A log policy level whose live size reaches a cap merges without waiting for
// merge_factor segments.
TEST_F(MergeLimitsTest, capFillMergesNearTerminalSegments) {
  CollectionHelper helper("merge_limits_fill");
  setMergePolicy(helper, R"({"params":{"merge_factor":10},"max_merged_segment_docs":6})");
  addSegments(helper, "a", 2);
  EXPECT_EQ((std::vector<int32_t>{2, 2}), liveDocs(helper));
  addSegment(helper, "b");
  EXPECT_EQ(std::vector<int32_t>{6}, liveDocs(helper));
}

// The demo's static collection: 20 segments past half the byte cap and a
// tail of 9 + 8 + 8 small segments on three levels, each short of
// merge_factor. Ordinary selection leaves the tail; one idle pass merges it,
// and the next finds nothing.
TEST_F(MergeLimitsTest, idleMergePacksTheSmallSegmentTail) {
  MergeLimits limits{.maxMergedSegmentBytes = 1000, .maxMergedSegmentDocs = 0};
  LogMergePolicy policy(10, limits);
  std::vector<MergeSegment> segments;
  auto add = [&](int32_t docs, uint64_t bytes) {
    segments.push_back({.segId = segments.size() + 1, .maxDoc = docs, .liveDocs = docs, .rows = docs,
                        .bytes = bytes, .terminal = limits.terminal(bytes, docs)});
  };
  for (int i = 0; i < 20; i++) add(100'000, 550 + 5 * i);
  struct Level { int count; int32_t docs; uint64_t bytes; };
  MergeSpec tail;
  for (const Level& level : {Level{9, 5000, 20}, Level{8, 500, 8}, Level{8, 50, 2}}) {
    for (int i = 0; i < level.count; i++) {
      add(level.docs, level.bytes);
      tail.push_back(segments.back().segId);
    }
  }
  ASSERT_EQ(45u, segments.size());
  EXPECT_TRUE(policy.findMerges(segments).empty());
  EXPECT_EQ(std::vector<MergeSpec>{tail}, policy.findIdleMerges(segments, false));

  segments.resize(20);
  add(49'400, 260);
  EXPECT_TRUE(policy.findMerges(segments).empty());
  EXPECT_TRUE(policy.findIdleMerges(segments, false).empty());

  // Small flushes that follow do not rewrite the merged tail: an idle merge
  // grows its largest source four times, so they merge with each other.
  for (int i = 0; i < 3; i++) {
    add(50, 2);
    EXPECT_TRUE(policy.findIdleMerges(segments, false).empty());
  }
  add(50, 2);
  EXPECT_EQ(std::vector<MergeSpec>{(MergeSpec{22, 23, 24, 25})}, policy.findIdleMerges(segments, false));

  // Once the collection settles, doubling the largest source is enough.
  segments.resize(22);
  EXPECT_TRUE(policy.findIdleMerges(segments, true).empty());
  add(50, 2);
  EXPECT_TRUE(policy.findIdleMerges(segments, false).empty());
  EXPECT_EQ(std::vector<MergeSpec>{(MergeSpec{22, 23})}, policy.findIdleMerges(segments, true));

  // Segments between a quarter and half of a cap merge then as well.
  segments.clear();
  for (int i = 0; i < 3; i++) add(10, 300);
  EXPECT_TRUE(policy.findIdleMerges(segments, false).empty());
  EXPECT_EQ(std::vector<MergeSpec>{(MergeSpec{1, 2, 3})}, policy.findIdleMerges(segments, true));

  // A bin closes before the segment that would carry it past a cap.
  segments.clear();
  for (int i = 0; i < 6; i++) add(10, 200);
  EXPECT_EQ(std::vector<MergeSpec>{(MergeSpec{1, 2, 3, 4, 5})}, policy.findIdleMerges(segments, false));
}

// A collection that goes quiet after every flush settles each time, keeps few
// segments, and rewrites each row a small number of times.
TEST_F(MergeLimitsTest, idleMergesOfATrickleSettle) {
  LogMergePolicy policy(10, MergeLimits{.maxMergedSegmentBytes = 0, .maxMergedSegmentDocs = 0});
  std::vector<MergeSegment> segments;
  uint64_t nextId = 1;
  int64_t written = 0, rewritten = 0;
  auto add = [&](int32_t docs) {
    segments.push_back({.segId = nextId++, .maxDoc = docs, .liveDocs = docs, .rows = docs, .bytes = (uint64_t)docs});
  };
  auto merge = [&](const MergeSpec& spec) {
    int32_t docs = 0;
    for (auto id : spec) docs += std::ranges::find(segments, id, &MergeSegment::segId)->liveDocs;
    std::erase_if(segments, [&](const auto& segment) { return std::ranges::contains(spec, segment.segId); });
    rewritten += docs;
    add(docs);
  };
  for (int flush = 0; flush < 500; flush++) {
    int32_t docs = 50 + (int32_t)rng.rint(100);
    add(docs);
    written += docs;
    int passes = 0;
    for (std::vector<MergeSpec> found; ++passes < 20;) {
      found = policy.findMerges(segments);
      if (found.empty()) found = policy.findIdleMerges(segments, false);
      if (found.empty()) break;
      merge(found.front());
    }
    ASSERT_LT(passes, 5);
    ASSERT_LE(segments.size(), 20u);
  }
  EXPECT_LT(rewritten, 4 * written);
  // The flushes stop for good.
  for (std::vector<MergeSpec> found; !(found = policy.findIdleMerges(segments, true)).empty();) merge(found.front());
  EXPECT_LE(segments.size(), 10u);
}

// An idle merge waits idle_merge_after_ms past the last flush, and each flush
// restarts the wait.
TEST_F(MergeLimitsTest, idleMergeWaitsForTheCollectionToGoQuiet) {
  CollectionHelper helper("idle_merge_quiet");
  setMergePolicy(helper, R"({"params":{"merge_factor":10},"idle_merge_after_ms":2000})");
  SignalGate starts("mergeStart");
  addSegments(helper, "a", 3);
  std::this_thread::sleep_for(400ms);
  auto lastWrite = std::chrono::steady_clock::now();
  addSegment(helper, "b");
  ASSERT_TRUE(starts.wait());
  EXPECT_GE(std::chrono::duration_cast<std::chrono::milliseconds>(starts.arrival(1) - lastWrite).count(), 2000);
  helper.getIndexWriter()->testDrain();
  EXPECT_EQ(std::vector<int32_t>{8}, liveDocs(helper));
  // A lone segment has nothing to merge with in later quiet periods.
  std::this_thread::sleep_for(2500ms);
  EXPECT_EQ(1u, starts.calls().size());
}

// Deletes and overwrites arrive before, during and between idle merges.
TEST_F(MergeLimitsTest, idleMergesKeepDeletesAndOverwrites) {
  CollectionHelper helper("idle_merge_deletes");
  setMergePolicy(helper, R"({"params":{"merge_factor":10},"idle_merge_after_ms":20})");
  std::atomic<int> merges = 0;
  Signal::listen("mergeSwap", [&](void*, void*, void*) -> void* { ++merges; return nullptr; });
  Signal::listen("mergeStart", [](void*, void*, void*) -> void* {
    std::this_thread::sleep_for(20ms);  // so that some deletes find a merge running
    return nullptr;
  });
  auto unlisten = scope_guard([] {
    Signal::unlisten("mergeSwap");
    Signal::unlisten("mergeStart");
  });
  std::map<std::string, int64_t> expected;
  for (int step = 0; step < 60; ++step) {
    std::vector<Doc> docs;
    for (int i = 0, n = 1 + (int)rng.rint(6); i < n; ++i) {
      auto id = std::to_string(rng.rint(150));
      if (std::ranges::any_of(docs, [&](const Doc& doc) { return std::get<std::string>(*find(doc, "id")) == id; })) continue;
      docs.push_back(flatdoc("id", id, "n_i", (int64_t)step));
      expected[id] = step;
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    std::vector<std::string> gone;
    for (const auto& [id, n] : expected) if (rng.rint(20) == 0) gone.push_back(id);
    if (!gone.empty()) {
      ASSERT_TRUE(helper.deleteByIds(gone, UpdateMessage::COMMIT).success);
    }
    for (const auto& id : gone) expected.erase(id);
    std::this_thread::sleep_for(std::chrono::milliseconds(rng.rint(60)));
  }
  auto check = [&] {
    auto req = localReq(helper.getSearchEngine());
    req->collection(helper.collection().getId().name).topDocs("q").allQuery().fields({"id", "n_i"}).limit(-1);
    req->execute();
    ASSERT_OK(req);
    std::map<std::string, int64_t> found;
    auto docs = req->getAllDocs();
    for (const auto& doc : docs) found[std::get<std::string>(*find(doc, "id"))] = std::get<int64_t>(*find(doc, "n_i"));
    EXPECT_EQ(expected.size(), docs.size());
    EXPECT_EQ(expected, found);
  };
  check();
  std::this_thread::sleep_for(600ms);  // long enough to settle
  helper.getIndexWriter()->testDrain();
  check();
  EXPECT_GT(merges, 0);
}

// Two equal segments wait until the collection settles, ten quiet periods in.
TEST_F(MergeLimitsTest, settledCollectionMergesWhatIdleMergesLeft) {
  CollectionHelper helper("idle_merge_settled");
  setMergePolicy(helper, R"({"params":{"merge_factor":10},"idle_merge_after_ms":100})");
  SignalGate starts("mergeStart");
  addSegment(helper, "a");
  auto lastWrite = std::chrono::steady_clock::now();
  addSegment(helper, "b");
  ASSERT_TRUE(starts.wait());
  EXPECT_GE(std::chrono::duration_cast<std::chrono::milliseconds>(starts.arrival(1) - lastWrite).count(), 1000);
  helper.getIndexWriter()->testDrain();
  EXPECT_EQ(std::vector<int32_t>{4}, liveDocs(helper));
}

// A failed idle merge stalls its set like any merge: the quiet timer does not
// retry it while the set is unchanged, and it merges once a member changes.
TEST_F(MergeLimitsTest, failedIdleMergeNeitherSpinsNorIsLost) {
  CollectionHelper helper("idle_merge_failure");
  setMergePolicy(helper, R"({"params":{"merge_factor":10},"idle_merge_after_ms":500})");
  {
    SignalGate fail("mergeStart", 1, 1, nullptr, true);
    addSegments(helper, "a", 4);
    ASSERT_TRUE(fail.wait());
    fail.open();
    std::this_thread::sleep_for(1500ms);
    EXPECT_EQ(1u, fail.calls().size());
  }
  helper.getIndexWriter()->testDrain();
  EXPECT_EQ((std::vector<int32_t>{2, 2, 2, 2}), liveDocs(helper));
  deleteIds(helper, {"a0_0"});
  addSegment(helper, "b");
  auto deadline = std::chrono::steady_clock::now() + 10s;
  while (liveDocs(helper) != std::vector<int32_t>{9} && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(20ms);
  }
  EXPECT_EQ(std::vector<int32_t>{9}, liveDocs(helper));
}

TEST_F(MergeLimitsTest, reclaimRewritesTerminalSegmentPastDeletesPct) {
  CollectionHelper helper("merge_limits_reclaim");
  buildTerminalSegment(helper, "");
  ASSERT_EQ(std::vector<int32_t>{8}, liveDocs(helper));
  deleteIds(helper, {"a0_0", "a1_0"});  // 25%
  addSegment(helper, "b", 1);
  bool rewritten = false;
  for (const auto& segment : segments(helper)) rewritten |= segment.maxDoc == 6 && segment.liveDocs == 6;
  EXPECT_TRUE(rewritten);
  EXPECT_EQ(1u, helper.getIndexWriter()->stats(false).reclaimMerges);
}

TEST_F(MergeLimitsTest, incompatibleReclaimKeepsWinner) {
  CollectionHelper helper("incompatible_reclaim");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  SchemaBuilder schema;
  auto& field = schema.field("value");
  field.type = api::FieldDef::FieldClass::STRING;
  field.column = true;
  field.index = api::FieldDef::IndexMode::MATCH;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder small;
  for (int i = 0; i < 8; ++i) small.add(flatdoc("id", "small" + std::to_string(i), "value", "indexed"));
  ASSERT_TRUE(helper.submit(small.commit(true)).success);

  field.index = api::FieldDef::IndexMode::NONE;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder large;
  for (int i = 0; i < 4; ++i) {
    large.add(flatdoc("id", "large" + std::to_string(i), "value", std::string(4096, (char)('a' + i))));
  }
  ASSERT_TRUE(helper.submit(large.commit(true)).success);
  auto before = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(2u, before->segments.size());
  auto bytes = [](const auto& seg) {
    return std::accumulate(seg.files.begin(), seg.files.end(), uint64_t{0},
                           [](uint64_t sum, const auto& file) { return sum + file.size; });
  };
  auto heavyBytes = bytes(before->segments[1]);
  auto byteCap = 3 * heavyBytes / 4;
  ASSERT_LT(bytes(before->segments[0]), heavyBytes / 4);
  // After deletes the older segment is terminal by docs and the newer one
  // by bytes. They fit together, but the newer one has more dead bytes.
  setMergePolicy(helper, std::format(R"({{"max_merged_segment_docs":10,"max_merged_segment_bytes":{}}})", byteCap));
  SignalGate swaps("mergeSwap");
  deleteIds(helper, {"small0", "small1", "large0", "large1"});
  writer->setMergeFactor(99);
  writer->testDrain();
  ASSERT_EQ(2u, swaps.calls().size());
  auto rewritten = segments(helper);
  ASSERT_EQ(2u, rewritten.size());
  auto first = std::ranges::find(rewritten, swaps.calls()[0][0], &IndexWriter::SegmentStats::segId);
  ASSERT_NE(rewritten.end(), first);
  EXPECT_EQ(2, first->maxDoc);
  EXPECT_EQ((std::vector<int32_t>{2, 6}), liveDocs(helper));
  for (const auto& seg : rewritten) EXPECT_EQ(seg.liveDocs, seg.maxDoc);
  EXPECT_EQ(2u, writer->stats(false).reclaimMerges);
  EXPECT_FALSE(writer->testLastMergeFailure());
}

TEST_F(MergeLimitsTest, rightmostReclaimWinnerKeepsCompatibleLeftNeighbor) {
  CollectionHelper helper("reclaim_left");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  addSegment(helper, "left", 8);
  SchemaBuilder schema;
  auto& field = schema.field("payload");
  field.type = api::FieldDef::FieldClass::STRING;
  field.column = true;
  field.index = api::FieldDef::IndexMode::NONE;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder right;
  for (int i = 0; i < 4; ++i) {
    right.add(flatdoc("id", "right" + std::to_string(i), "tag_s", "t", "payload", std::string(4096, (char)('a' + i))));
  }
  ASSERT_TRUE(helper.submit(right.commit(true)).success);
  auto before = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(2u, before->segments.size());
  auto bytes = [](const auto& seg) {
    return std::accumulate(seg.files.begin(), seg.files.end(), uint64_t{0},
                           [](uint64_t sum, const auto& file) { return sum + file.size; });
  };
  auto rightBytes = bytes(before->segments[1]);
  ASSERT_LT(bytes(before->segments[0]), rightBytes / 4);
  setMergePolicy(helper, std::format(R"({{"max_merged_segment_docs":10,"max_merged_segment_bytes":{}}})",
                                     3 * rightBytes / 4));
  deleteIds(helper, {"left0", "left1", "right0", "right1"});
  writer->setMergeFactor(99);
  writer->testDrain();
  EXPECT_EQ(std::vector<int32_t>{8}, liveDocs(helper));
  EXPECT_EQ(1u, writer->stats(false).reclaimMerges);
  EXPECT_FALSE(writer->testLastMergeFailure());
}

TEST_F(MergeLimitsTest, reclaimLeavesSegmentUnderDeletesPct) {
  CollectionHelper helper("merge_limits_no_reclaim");
  buildTerminalSegment(helper, "");
  deleteIds(helper, {"a0_0"});  // 12.5%
  addSegment(helper, "b", 1);
  bool kept = false;
  for (const auto& segment : segments(helper)) kept |= segment.maxDoc == 8 && segment.liveDocs == 7;
  EXPECT_TRUE(kept);
  EXPECT_EQ(0u, helper.getIndexWriter()->stats(false).reclaimMerges);
}

TEST_F(MergeLimitsTest, reclaimDisabledAtOneHundredPct) {
  CollectionHelper helper("merge_limits_reclaim_off");
  buildTerminalSegment(helper, R"(,"deletes_pct_allowed":100)");
  deleteIds(helper, {"a0_0", "a1_0", "a2_0"});
  addSegment(helper, "b", 1);
  bool kept = false;
  for (const auto& segment : segments(helper)) kept |= segment.maxDoc == 8 && segment.liveDocs == 5;
  EXPECT_TRUE(kept);
}

// The node default (no caps) merges on; a collection override caps it, and a
// later change applies from the next merge decision.
TEST_F(MergeLimitsTest, collectionOverrideAppliesFromNextDecision) {
  CollectionHelper helper("merge_limits_override");
  setMergePolicy(helper, R"({"params":{"merge_factor":2},"max_merged_segment_docs":6})");
  addSegments(helper, "a", 6);
  EXPECT_EQ((std::vector<int32_t>{4, 4, 4}), liveDocs(helper));
  setMergePolicy(helper, R"({"params":{"merge_factor":2},"max_merged_segment_docs":0})");
  // Uncapped, the three 4-doc segments are a due merge: the next flush starts it.
  addSegments(helper, "b", 2);
  EXPECT_EQ((std::vector<int32_t>{4, 12}), liveDocs(helper));
}

// Cap admission stops at the first source that does not fit: a later, smaller
// source never leapfrogs it, so append-only segments keep disjoint update
// version ranges.
TEST_F(MergeLimitsTest, appendOnlySegmentsKeepDisjointVersionRanges) {
  CollectionHelper helper("merge_limits_versions");
  setMergePolicy(helper, R"({"params":{"merge_factor":4},"max_merged_segment_docs":7})");
  int s = 0;
  for (int docs : {3, 3, 3, 1}) addSegment(helper, std::format("a{}_", s++), docs);
  EXPECT_EQ((std::vector<int32_t>{1, 3, 6}), liveDocs(helper));
  auto stats = segments(helper);
  for (size_t i = 1; i < stats.size(); i++) {
    EXPECT_LT(stats[i - 1].maxUpdateVersion, stats[i].minUpdateVersion);
  }
}

// A background merge admits no source that pushes its most expensive field's
// estimated working set past maxMergeWorkingSetBytes; a force merge still runs.
TEST_F(MergeLimitsTest, naturalMergesRespectMaxMergeWorkingSet) {
  CollectionHelper helper("merge_limits_working_set");
  auto iw = helper.getIndexWriter();
  setMergePolicy(helper, R"({"params":{"merge_factor":2}})");
  iw->maxMergeWorkingSetBytes = 1;  // any second source passes it
  addSegments(helper, "a", 4);
  EXPECT_EQ((std::vector<int32_t>{2, 2, 2, 2}), liveDocs(helper));
  forceMergeToOne(helper);
  EXPECT_EQ(std::vector<int32_t>{8}, liveDocs(helper));
}

// A packing force merge (respect_merge_caps) builds no segment over the caps:
// it packs adjacent segments first-fit until no two non-terminal segments
// remain, or stops once it reaches max_segments.
TEST_F(MergeLimitsTest, packingForceMergeRespectsCaps) {
  CollectionHelper helper("merge_limits_packing");
  auto iw = helper.getIndexWriter();
  // Hold background merges off so only the force merge shapes the layout.
  Signal::listen("rejectMergeSubmit", [target = iw.get()](void* writer, void* msg, void*) -> void* {
    return writer == target && ((MergeMessage*)msg)->forcedBy == nullptr ? msg : nullptr;
  });
  auto clear = scope_guard([] { Signal::unlisten("rejectMergeSubmit"); });
  setMergePolicy(helper, R"({"max_merged_segment_docs":6})");
  auto pack = [&](uint32_t maxSegments) {
    CollectionHelper::UpdateBuilder update;
    update.commit(true, maxSegments, true);
    ASSERT_TRUE(helper.submit(update).success);
  };
  addSegments(helper, "a", 7);
  pack(6);
  EXPECT_EQ((std::vector<int32_t>{2, 2, 2, 2, 2, 4}), liveDocs(helper));
  pack(1);
  // 14 docs under a cap of 6 need 3 segments.
  EXPECT_EQ((std::vector<int32_t>{4, 4, 6}), liveDocs(helper));
  pack(1);
  EXPECT_EQ((std::vector<int32_t>{4, 4, 6}), liveDocs(helper));
}

// A packing force merge stays inside the merge working-set gate.
TEST_F(MergeLimitsTest, packingForceMergeRespectsWorkingSet) {
  CollectionHelper helper("merge_limits_packing_working_set");
  auto iw = helper.getIndexWriter();
  setMergePolicy(helper, R"({"params":{"merge_factor":2}})");
  iw->maxMergeWorkingSetBytes = 1;  // any second source passes it
  addSegments(helper, "a", 4);
  CollectionHelper::UpdateBuilder update;
  update.commit(true, 1, true);
  ASSERT_TRUE(helper.submit(update).success);
  EXPECT_EQ((std::vector<int32_t>{2, 2, 2, 2}), liveDocs(helper));
}

// The working set merge admission prices for merging these root spaces: its
// most expensive field's SegmentMerger::estimateFieldCost.
static int64_t mergeWorkingSet(IndexWriter& iw, const std::vector<PostingsReader*>& readers) {
  std::map<std::string, std::vector<SegmentMerger::FieldCostSource>> fields;
  int64_t rows = 0;
  for (auto* reader : readers) {
    rows += reader->maxDoc();
    for (int32_t ordinal = 0; ordinal < reader->numFields(); ordinal++) {
      const auto* record = reader->fieldInfo(ordinal);
      if (record->stored()) continue;
      fields[std::string(std::string_view(record->name))].push_back({record, record->numValues, reader->maxDoc()});
    }
  }
  SegmentMerger::FieldCostContext context;
  context.mergedMaxDoc = context.rootMaxDoc = rows;
  context.rootSpace = true;
  context.filesystemTemps = !iw.dir.privateTemps.empty();
  context.ordMapSpillMinBytes = iw.ordMapSpillMinBytes;
  context.idFilter = iw.idFilterOptions;
  int64_t cost = 0;
  for (const auto& [name, sources] : fields) cost = std::max(cost, SegmentMerger::estimateFieldCost(sources, context));
  return cost;
}

// A first source beside which no other fits the working set is left out, and
// the rest of the proposal still merges.
TEST_F(MergeLimitsTest, workingSetLeavesOutAHeavyFirstSource) {
  // The first segment carries a field the two after it lack.
  auto build = [](CollectionHelper& helper) {
    CollectionHelper::UpdateBuilder request;
    for (int i = 0; i < 2; i++) {
      std::vector<std::string> many;
      for (int v = 0; v < 2000; v++) many.push_back(std::format("v{}_{}", i, v));
      request.add(flatdoc("id", std::format("h{}", i), "tag_s", "t", "many_ss", many));
    }
    request.commit(true);
    ASSERT_TRUE(helper.submit(request).success);
    addSegments(helper, "p", 2);
  };
  CollectionHelper priced("merge_limits_priced");
  setMergePolicy(priced, R"({"params":{"merge_factor":100}})");
  build(priced);
  auto pricedWriter = priced.getIndexWriter();
  auto reader = pricedWriter->snapshots.readers.getReader();
  ASSERT_EQ(3u, reader->segments().size());
  std::vector<PostingsReader*> heavy, light;
  for (const auto& segment : reader->segments()) {
    (segment.postingsReader().fieldInfo("many_ss") ? heavy : light).push_back(&segment.postingsReader());
  }
  ASSERT_EQ(1u, heavy.size());
  ASSERT_EQ(2u, light.size());
  int64_t together = std::max({mergeWorkingSet(*pricedWriter, light), mergeWorkingSet(*pricedWriter, {light[0]}),
                               mergeWorkingSet(*pricedWriter, {light[1]})});
  ASSERT_GT(mergeWorkingSet(*pricedWriter, heavy), together);

  CollectionHelper helper("merge_limits_heavy_first");
  setMergePolicy(helper, R"({"params":{"merge_factor":3}})");
  helper.getIndexWriter()->maxMergeWorkingSetBytes = together;  // fits the two light segments
  build(helper);
  EXPECT_EQ((std::vector<int32_t>{2, 4}), liveDocs(helper));
}

TEST_F(MergeLimitsTest, lowerCapAdmitsSubsetOfStalledMerge) {
  CollectionHelper helper("cap_after_stall");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  addSegments(helper, "a", 3);
  auto before = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(3u, before->segments.size());
  {
    SignalGate fail("mergeStart", 1, 1, nullptr, true);
    writer->setMergeFactor(3);
    ASSERT_TRUE(fail.wait());
    fail.open();
    writer->testDrain();
  }
  auto failure = writer->testLastMergeFailure();
  ASSERT_TRUE(failure);
  EXPECT_EQ((std::vector{before->segments[0].seg_id, before->segments[1].seg_id, before->segments[2].seg_id}),
            failure->sourceSegIds);
  EXPECT_EQ((std::vector<int32_t>{2, 2, 2}), liveDocs(helper));

  setMergePolicy(helper, R"({"params":{"merge_factor":3},"max_merged_segment_docs":4})");
  writer->testDrain();
  EXPECT_EQ((std::vector<int32_t>{2, 4}), liveDocs(helper));
}

TEST_F(MergeLimitsTest, nodeDefaultsReplaceConstantsButNotExplicitFields) {
  MergeLimitDefaults node;
  node.maxBytes = 7;
  node.maxDocs = 70;
  node.vectorMaxBytes = 8;
  node.vectorMaxDocs = 80;
  node.remoteMaxBytes = 9;
  node.remoteMaxDocs = 90;
  auto generic = resolveMergeLimits(nullptr, false, false, node);
  EXPECT_EQ(7u, generic.maxMergedSegmentBytes);
  EXPECT_EQ(70, generic.maxMergedSegmentDocs);
  auto vectors = resolveMergeLimits(nullptr, false, true, node);
  EXPECT_EQ(8u, vectors.maxMergedSegmentBytes);
  EXPECT_EQ(80, vectors.maxMergedSegmentDocs);
  auto remote = resolveMergeLimits(nullptr, true, true, node);
  EXPECT_EQ(9u, remote.maxMergedSegmentBytes);
  EXPECT_EQ(90, remote.maxMergedSegmentDocs);
  api::MergePolicyDef def;
  def.max_merged_segment_docs = 5;
  auto explicitLimits = resolveMergeLimits(&def, true, false, node);
  EXPECT_EQ(9u, explicitLimits.maxMergedSegmentBytes);
  EXPECT_EQ(5, explicitLimits.maxMergedSegmentDocs);
}

// --indexing.merge-max-* reaches the writers a node opens. The default schema
// declares vector suffixes, so its collections take the vector caps.
TEST_F(MergeLimitsTest, nodeDefaultsCapAWritersMerges) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.index.merge_factor = 2;
  config.index.merge_max_docs_vector = 8;
  LuxirNode node(config);
  CollectionHelper helper(node);
  addSegments(helper, "a", 8);
  EXPECT_EQ((std::vector<int32_t>{8, 8}), liveDocs(helper));
}
