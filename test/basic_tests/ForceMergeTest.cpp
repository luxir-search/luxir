// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/StorageTestUtils.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/index/CommitSnapshotRegistry.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/schema/Schema.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

using namespace std::chrono_literals;

IndexResult commit(CollectionHelper& helper, uint32_t maxSegments = 0,
                   bool waitForMerges = false) {
  CollectionHelper::UpdateBuilder request;
  request.commit(waitForMerges, maxSegments);
  return helper.submit(request);
}

bool addSegment(CollectionHelper& helper, std::string_view prefix, int count) {
  CollectionHelper::UpdateBuilder request;
  for (int i = 0; i < count; i++) {
    request.add(flatdoc("id", std::string(prefix) + std::to_string(i),
                        "text_w", std::string("force merge")));
  }
  request.commit();
  return helper.submit(request).success;
}

void enableL2VectorSuffix(Collection& collection) {
  SchemaBuilder b;
  auto& f = b.templ("_v");
  f.type = luxir::api::FieldDef_::FieldClass::VECTOR;
  f.column = true;
  f.metric = luxir::api::VectorMetric::L2;
  b.set(collection);
}

class AsyncForceCommit final : public UpdateMessage {
  std::promise<bool> completed;

public:
  AsyncForceCommit(uint32_t maxSegments, bool waitForMerges) {
    commit = COMMIT;
    this->maxSegments = (int32_t)maxSegments;
    this->waitForMerges = waitForMerges;
  }

  std::future<bool> getFuture() { return completed.get_future(); }
  void handle(IndexWriter& iw) override { unused(iw); }
  void done(IndexWriter& iw) override {
    unused(iw);
    completed.set_value(!result.errored());
    delete this;
  }
};

std::future<bool> submitForce(IndexWriter& writer, uint32_t maxSegments,
                              bool waitForMerges = false) {
  auto* message = new AsyncForceCommit(maxSegments, waitForMerges);
  auto future = message->getFuture();
  if (!writer.submitUpdate(message)) {
    delete message;
    throw std::runtime_error("Force-merge test submission rejected");
  }
  return future;
}

class MergeGate {
  std::promise<void> startedPromise;
  std::shared_future<void> started;
  std::promise<void> releasePromise;
  std::shared_future<void> release;
  std::atomic_bool first = true;
  bool opened = false;

public:
  MergeGate()
    : started(startedPromise.get_future().share()),
      release(releasePromise.get_future().share()) {
    Signal::listen("mergeStart", [this](void*, void*, void*) -> void* {
      if (first.exchange(false)) {
        startedPromise.set_value();
        release.wait();
      }
      return nullptr;
    });
  }

  ~MergeGate() {
    open();
    Signal::unlisten("mergeStart");
  }

  bool waitStarted() { return started.wait_for(10s) == std::future_status::ready; }
  void open() {
    if (!opened) {
      opened = true;
      releasePromise.set_value();
    }
  }
};

} // namespace

class ForceMergeTest : public LuxirTest {};

TEST_F(ForceMergeTest, concurrentUncommittedIngestionDoesNotBlockPublish) {
  CollectionHelper helper("main");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  ASSERT_TRUE(addSegment(helper, "base-a-", 2));
  ASSERT_TRUE(addSegment(helper, "base-b-", 2));

  MergeGate gate;
  auto force = submitForce(*writer, 1);
  ASSERT_TRUE(gate.waitStarted());

  ASSERT_TRUE(helper.index(flatdoc("id", "later-uncommitted", "text_w",
                                   "later uncommitted document"),
                           UpdateMessage::NO_COMMIT).success);

  gate.open();
  ASSERT_EQ(std::future_status::ready, force.wait_for(10s));
  EXPECT_TRUE(force.get());
  EXPECT_EQ(1u, helper.durableSegmentCount());
  EXPECT_EQ((std::vector<std::string>{"base-a-0", "base-a-1", "base-b-0", "base-b-1"}),
            allIds(helper));

  writer->commit();
  EXPECT_EQ((std::vector<std::string>{"base-a-0", "base-a-1", "base-b-0", "base-b-1",
                                      "later-uncommitted"}),
            allIds(helper));
}

TEST_F(ForceMergeTest, overlappingRequestsSerializeThroughDurablePublish) {
  CollectionHelper helper("main");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  ASSERT_TRUE(addSegment(helper, "overlap-a-", 2));
  ASSERT_TRUE(addSegment(helper, "overlap-b-", 2));

  MergeGate gate;
  auto first = submitForce(*writer, 1);
  ASSERT_TRUE(gate.waitStarted());
  auto second = submitForce(*writer, 1);
  gate.open();

  ASSERT_EQ(std::future_status::ready, first.wait_for(10s));
  ASSERT_EQ(std::future_status::ready, second.wait_for(10s));
  EXPECT_TRUE(first.get());
  EXPECT_TRUE(second.get());
  EXPECT_EQ(1u, helper.durableSegmentCount());
}

TEST_F(ForceMergeTest, waitForMergesComposesWithMaxSegments) {
  CollectionHelper helper("main");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  ASSERT_TRUE(addSegment(helper, "wait-a-", 1));
  writer->setMergeFactor(2);

  MergeGate gate;
  ASSERT_TRUE(addSegment(helper, "wait-b-", 1));
  ASSERT_TRUE(gate.waitStarted());
  auto force = submitForce(*writer, 1, /*waitForMerges=*/true);
  gate.open();

  ASSERT_EQ(std::future_status::ready, force.wait_for(10s));
  EXPECT_TRUE(force.get());
  EXPECT_TRUE(eventually([&] { return !writer->testMergeRunning(); }));
  EXPECT_EQ(1u, helper.durableSegmentCount());
}

TEST_F(ForceMergeTest, mergeFailureReturnsErrorAndPreservesSources) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-aborted-nested-merge-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.store.checked_dir.sync = "throw";
  auto check = [](CollectionHelper& helper) {
    EXPECT_EQ((std::vector<std::string>{"failure-a-0", "failure-a-1", "failure-b-0", "failure-b-1", "nested"}),
              allIds(helper));
    auto req = localReq(helper.getSearchEngine());
    req->topDocs().exprQuery("items_nested.parts_nested.tag_s:intact").countLimit().limit(0);
    req->execute(1); EXPECT_OK(req); EXPECT_EQ(1, req->getMatchCount());
  };
  {
    LuxirNode node(config);
    CollectionHelper helper(node, "main");
    enableL2VectorSuffix(helper.collection());
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(100);
    ASSERT_TRUE(addSegment(helper, "failure-a-", 2));
    ASSERT_TRUE(addSegment(helper, "failure-b-", 2));
    CollectionHelper::UpdateBuilder nested;
    nested.addRaw([](auto& doc, auto& arena) {
      ASSERT_TRUE(api::read_json(doc, R"({"id":"nested","items_nested":{"parts_nested":{"tag_s":"intact"}}})", arena));
    });
    nested.commit(); ASSERT_TRUE(helper.submit(nested).success);
    helper.commit({"vec.embedding_v"});
    ASSERT_TRUE(writer->testActiveVectorOverlayName("vec.embedding_v"));

    Signal::listen("mergedPostingsReader", [](void*, void*, void*) -> void* {
      throw std::runtime_error("injected client merge failure");
    });
    IndexResult result;
    {
      ExpectLog quiet("injected client merge failure");
      result = commit(helper, 1);
    }
    Signal::unlisten("mergedPostingsReader");

    EXPECT_FALSE(result.success);
    EXPECT_EQ(IndexResult::Status::ERROR, result.status);
    EXPECT_NE(std::string::npos, result.error_message.find("Data commit succeeded"));
    EXPECT_EQ(3u, helper.durableSegmentCount());
    check(helper);
    expectValidInventory(writer->dir, *readDurableIndexInfo(writer->dir));
  }
  {
    LuxirNode node(config);
    CollectionHelper helper(node, "main");
    EXPECT_EQ(3u, helper.durableSegmentCount());
    check(helper);
    expectValidInventory(helper.getIndexWriter()->dir, *readDurableIndexInfo(helper.getIndexWriter()->dir));
    EXPECT_TRUE(commit(helper, 1).success);
    EXPECT_EQ(1u, helper.durableSegmentCount());
    check(helper);
  }
}

TEST_F(ForceMergeTest, targetAboveOneSelectsSmallestLiveSegmentsAndPolicyRecovers) {
  CollectionHelper helper("main");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  ASSERT_TRUE(addSegment(helper, "large-", 5));
  ASSERT_TRUE(addSegment(helper, "small-", 2));
  ASSERT_TRUE(addSegment(helper, "medium-", 4));
  ASSERT_TRUE(addSegment(helper, "tiny-", 1));

  ASSERT_TRUE(commit(helper, 3).success);
  auto info = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(3u, info.info.segments.size());
  std::vector<int32_t> liveDocs;
  for (const auto& segment : info.info.segments) liveDocs.push_back(segment.live_docs);
  std::sort(liveDocs.begin(), liveDocs.end());
  EXPECT_EQ((std::vector<int32_t>{3, 4, 5}), liveDocs);

  writer->setMergeFactor(2);
  ASSERT_TRUE(addSegment(helper, "policy-", 1));
  EXPECT_TRUE(commit(helper, 0, /*waitForMerges=*/true).success);
  writer->testDrain();  // Publishing the merged layout queues a policy check.
  EXPECT_TRUE(eventually([&] { return !writer->testMergeRunning(); }));
}

// A max_segments commit rewrites its own flushes once: the policy merges those
// flushes would start hold off until the force merge has run.
TEST_F(ForceMergeTest, policyMergesYieldToPendingForceMerge) {
  RAMDir dir;
  auto schema = std::make_shared<Schema>();
  schema->fieldTypeMap["body"] = std::make_shared<TextFieldType>(
      "body", FieldType::INDEX_DOCS_FREQS_POSITIONS, "whitespace");
  std::atomic<int> merges{0};
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
    merges++;
    return nullptr;
  });
  auto cleanup = luxir::scope_guard([]() { Signal::unlisten("mergeStart"); });

  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter iw(snapshots, schema);
  iw.setMergeFactor(2);
  // Three concurrently busy inverters, released idle: the commit flushes all
  // three, and any two of them fill a merge level.
  std::vector<Inverter*> inverters;
  for (int i = 0; i < 3; i++) {
    Inverter& inverter = iw.obtainInverter();
    for (int doc = 0; doc < 10; doc++) {
      inverter.startDoc();
      inverter.getIndexHandler("body").index(inverter, std::string_view("force merge body"));
      inverter.finishDoc();
    }
    inverters.push_back(&inverter);
  }
  for (Inverter* inverter : inverters) iw.releaseInverter(*inverter);

  iw.mergeSegments();
  EXPECT_EQ(1, merges.load());
  EXPECT_EQ(1u, readDurableIndexInfo(dir)->segments.size());
  EXPECT_TRUE(eventually([&] { return !iw.testMergeRunning(); }));
}

TEST_F(ForceMergeTest, dirtySingletonRewritesAndCleanSingletonStillPublishes) {
  CollectionHelper helper("main");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  ASSERT_TRUE(addSegment(helper, "singleton-", 3));
  EXPECT_TRUE(helper.deleteById("singleton-1", UpdateMessage::COMMIT).success);

  auto dirty = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(1u, dirty.info.segments.size());
  uint64_t dirtySegId = dirty.info.segments[0].seg_id;
  ASSERT_LT(dirty.info.segments[0].live_docs, dirty.info.segments[0].max_doc);

  ASSERT_TRUE(commit(helper, 1).success);
  auto rewritten = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(1u, rewritten.info.segments.size());
  EXPECT_NE(dirtySegId, rewritten.info.segments[0].seg_id);
  EXPECT_EQ(2, rewritten.info.segments[0].max_doc);
  EXPECT_EQ(2, rewritten.info.segments[0].live_docs);
  uint64_t cleanSegId = rewritten.info.segments[0].seg_id;
  uint64_t beforeNoOpGen = rewritten.info.index_gen;

  ASSERT_TRUE(commit(helper, 1).success);
  auto noOp = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(1u, noOp.info.segments.size());
  EXPECT_EQ(cleanSegId, noOp.info.segments[0].seg_id);
  EXPECT_GT(noOp.info.index_gen, beforeNoOpGen);
}

TEST_F(ForceMergeTest, dropsFieldsWithNoSurvivingValues) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& terms = schema.field("postings_s");
  terms.type = api::FieldDef::FieldClass::STRING;
  terms.column = false;
  terms.stored = true;
  auto& vector = schema.field("gone_v");
  vector.type = api::FieldDef::FieldClass::VECTOR;
  vector.multi = api::FieldDef::MultiMode::ARRAY;
  vector.metric = api::VectorMetric::L2;
  schema.set(helper.collection());

  const std::vector<std::string> fields{"raw_sc", "tag_s", "tags_ss", "postings_s", "body_w", "gone_v"};
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "dead", "raw_sc", "raw", "tag_s", "tag", "tags_ss", vecs("a", "b"),
              "postings_s", "term", "body_w", "text", "gone_v",
              std::vector<std::vector<float>>{{1, 0}, {0, 1}}),
      flatdoc("id", "survivor", "blank_w", " ")}, UpdateMessage::COMMIT).success);
  {
    auto reader = writer->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
    auto& postings = reader->segments()[0].postingsReader();
    for (const auto& field : fields) ASSERT_NE(nullptr, postings.fieldInfo(field)) << field;
    EXPECT_TRUE(postings.fieldInfo("tag_s")->ordColumn());
    EXPECT_TRUE(postings.fieldInfo("tags_ss")->endValueRanks());
    EXPECT_FALSE(postings.fieldInfo("postings_s")->ordColumn());
    EXPECT_TRUE(postings.fieldInfo("gone_v")->owners());
  }
  ASSERT_TRUE(helper.deleteById("dead", UpdateMessage::COMMIT).success);

  for (int pass = 0; pass < 2; pass++) {
    if (pass == 1) {
      ASSERT_TRUE(helper.index(flatdoc("id", "another"), UpdateMessage::COMMIT).success);
    }
    ASSERT_TRUE(commit(helper, 1).success);
    auto reader = writer->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
    auto& postings = reader->segments()[0].postingsReader();
    auto req = localReq(helper.getSearchEngine());
    req->topDocs().allQuery().fields(fields).limit(-1);
    for (const auto& field : fields) {
      EXPECT_EQ(nullptr, postings.fieldInfo(field)) << field;
      req->topDocs(field).existsQuery(field).countLimit().limit(0);
    }
    req->topDocs("blank").existsQuery("blank_w").countLimit().limit(0);
    req->topDocs("knn").fields({"id"}).limit(1).rawQuery() = qb::knn(req->mr, "gone_v", {1.f, 0.f}, 1);
    req->execute();
    ASSERT_OK(req);
    auto docs = req->getDocs();
    ASSERT_EQ((size_t)pass + 1, docs.size());
    for (const auto& doc : docs) {
      for (const auto& field : fields) EXPECT_EQ(nullptr, find(doc, field)) << field;
    }
    for (const auto& field : fields) {
      ASSERT_NE(nullptr, req->docList(field));
      EXPECT_EQ(0, req->docList(field)->found) << field;
    }
    EXPECT_EQ(1, req->getMatchCount("blank"));
    ASSERT_NE(nullptr, req->docList("knn"));
    EXPECT_EQ(0, req->docList("knn")->row_count);
  }
}

TEST_F(ForceMergeTest, emptyCommitIsResumeForm) {
  CollectionHelper helper("main");
  helper.getIndexWriter()->setMergeFactor(100);
  ASSERT_TRUE(addSegment(helper, "resume-a-", 1));
  ASSERT_TRUE(addSegment(helper, "resume-b-", 1));

  CollectionHelper::UpdateBuilder empty;
  empty.commit(false, 1);
  EXPECT_TRUE(helper.submit(empty).success);
  EXPECT_EQ(1u, helper.durableSegmentCount());
}

// Segments flushed out of time order (b, a, untimed n, c), each with
// descending times, force-merged into one. Returns the merged doc order.
static std::vector<std::string> mergedOrder(bool indexSort) {
  LuxirConfig config;
  config.store.backend = "ram";
  LuxirNode node(config);
  CollectionHelper helper(node);
  helper.getIndexWriter()->setMergeFactor(100);
  if (indexSort) {
    SchemaBuilder b;
    b.indexSort("ts_i");
    b.set(helper.collection());
  }
  const std::pair<std::string, int> segments[] = {{"b", 200}, {"a", 100}, {"n", 0}, {"c", 300}};
  for (const auto& [prefix, base] : segments) {
    CollectionHelper::UpdateBuilder request;
    for (int i = 0; i < 2; i++) {
      std::string id = prefix + std::to_string(i);
      request.add(base ? flatdoc("id", id, "ts_i", (int64_t)(base - i)) : flatdoc("id", id));
    }
    request.commit();
    EXPECT_TRUE(helper.submit(request).success);
  }
  EXPECT_TRUE(commit(helper, 1, true).success);
  EXPECT_EQ(1u, helper.durableSegmentCount());

  auto* req = LocalReq::create(helper.getSearchEngine());
  req->topDocs("q").allQuery().fields({"id"}).limit(-1);
  req->execute();
  std::vector<std::string> ids;
  for (const auto& doc : req->getDocs()) ids.push_back(std::get<std::string>(*find(doc, "id")));
  req->done();
  return ids;
}

// Without an index sort sources concatenate in creation order; with one the
// documents themselves are sorted, and those without a value go last.
TEST_F(ForceMergeTest, indexSortOrdersMergedDocuments) {
  EXPECT_EQ(vecs("b0", "b1", "a0", "a1", "n0", "n1", "c0", "c1"), mergedOrder(false));
  EXPECT_EQ(vecs("a1", "a0", "b1", "b0", "c1", "c0", "n0", "n1"), mergedOrder(true));
}

} // namespace luxir::test
