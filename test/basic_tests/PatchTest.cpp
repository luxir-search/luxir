// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Partial updates against the writer: one commit per request, ordering with
// writes that land between a patch's resolution and the indexing of its
// result, and versions across a writer reopen. The operations themselves are in SourcePatchTest and the
// HTTP surface in PatchHttpTest.

#include <gtest/gtest.h>

#include <chrono>
#include <functional>
#include <future>
#include <latch>
#include <memory_resource>

#include "luxir/index/IndexWriter.h"
#include "luxir/reader/Postings.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/server/ProtoUpdateMessage.h"
#include "luxir/store/IncarnationState.h"
#include "luxir/store/Directory.h"
#include "luxir/util/Signal.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/StorageTestUtils.h"
#include "test/TestUtils.h"

namespace luxir::test {

using namespace std::chrono_literals;

namespace {

// The request a JsonUpdate parses, constructed before its message base.
struct ParsedRequest {
  std::pmr::monotonic_buffer_resource arena;
  api::UpdateRequest request;
  using Edit = std::function<void(api::UpdateRequest&, std::pmr::memory_resource&)>;
  explicit ParsedRequest(std::string_view json, const Edit& edit = {}) {
    std::string err;
    EXPECT_TRUE(api::read_json(request, json, arena, &err)) << err;
    if (edit) edit(request, arena);
  }
};

// An update request written as JSON, kept alive with its message, which
// reports completion instead of deleting itself.
class JsonUpdate final : private ParsedRequest, public ProtoUpdateMessage {
public:
  std::promise<void> completed;

  explicit JsonUpdate(std::string_view json, const Edit& edit = {}) : ParsedRequest(json, edit), ProtoUpdateMessage(&request) {}
  void done(IndexWriter&) override { completed.set_value(); }
  bool waitFor(std::chrono::milliseconds timeout) {
    return completed.get_future().wait_for(timeout) == std::future_status::ready;
  }
};

void enableSource(CollectionHelper& helper) {
  SchemaBuilder b;
  b.storedResource(Postings::SOURCE_RESOURCE);
  b.set(helper.collection());
}

// The n_i values of the live documents with id `id`.
std::vector<int64_t> values(CollectionHelper& helper, std::string_view id) {
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("id", std::string(id)).fields({"n_i"}).limit(-1);
  req->execute();
  EXPECT_TRUE(req->ok()) << req->toString();
  std::vector<int64_t> out;
  for (const auto& doc : req->getDocs()) {
    const auto* value = find(doc, "n_i");
    out.push_back(value ? std::get<int64_t>(*value) : -1);
  }
  return out;
}

// Runs `other` while a patch of "a" (n_i 1 -> 2) is resolved but its patched
// document not yet indexed, after `other`'s commit, if any, was admitted:
// its write must win wherever it lands. Returns a's n_i values after a commit.
std::vector<int64_t> raceWithPatch(CollectionHelper& helper, std::string_view other) {
  auto iw = helper.getIndexWriter();
  EXPECT_TRUE(helper.index(flatdoc("id", "a", "n_i", 1)).success);
  JsonUpdate patch(R"({"patches":[{"id":"a","ops":[{"op":"increment","path":"n_i","value":1}]}]})");
  JsonUpdate write(other);
  bool commits = write.commit != UpdateMessage::NO_COMMIT;
  std::latch release(1);
  std::promise<void> resolved, admitted;
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    iw->updateGraph->wait_for_all();
    Signal::unlisten("patchesResolved");
    Signal::unlisten("initiateCommit");
  });
  Signal::listen("initiateCommit", [&](void* msg, void*, void*) -> void* {
    if (msg == static_cast<UpdateMessage*>(&write)) admitted.set_value();
    return nullptr;
  });
  Signal::listen("patchesResolved", [&](void* msg, void*, void*) -> void* {
    if (msg == static_cast<UpdateMessage*>(&patch)) {
      resolved.set_value();
      release.wait();
    }
    return nullptr;
  });

  EXPECT_TRUE(iw->submitUpdate(&patch));
  EXPECT_EQ(std::future_status::ready, resolved.get_future().wait_for(5s));
  EXPECT_TRUE(iw->submitUpdate(&write));
  // A committing write flushes while the patch's commit waits.
  if (commits) {
    EXPECT_EQ(std::future_status::ready, admitted.get_future().wait_for(5s));
  } else {
    EXPECT_TRUE(write.waitFor(10s));
  }
  release.count_down();
  EXPECT_TRUE(patch.waitFor(10s));
  if (commits) {
    EXPECT_TRUE(write.waitFor(10s));
  }
  iw->updateGraph->wait_for_all();
  EXPECT_FALSE(patch.result.errored()) << patch.result.what();
  EXPECT_FALSE(write.result.errored()) << write.result.what();
  EXPECT_EQ(1u, patch.patchOutcomes.size());
  if (!patch.patchOutcomes.empty()) {
    EXPECT_EQ(api::PatchResult::Status::UPDATED, patch.patchOutcomes[0].status);
  }
  helper.commit();
  return values(helper, "a");
}

}  // namespace

class PatchTest : public LuxirTest {};

// A patch request is answered after one commit, which publishes its patched,
// deleted and created documents: searchable without another commit.
TEST_F(PatchTest, patchRequestCommitsOnce) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 1)).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "n_i", 5)).success);
  auto completed = [&] {
    return node.metrics->counts().activities[metricActivity(MetricStage::COMMIT)].completed[(size_t)MetricOutcome::OK];
  };
  iw->updateGraph->wait_for_all();
  auto commits = completed();

  JsonUpdate patch(R"({"patches":[{"id":"a","ops":[{"op":"increment","path":"n_i","value":1}]},)"
                   R"({"id":"b","delete_doc":true},{"id":"c","upsert":true,"ops":[{"op":"set","path":"n_i","value":7}]}]})");
  ASSERT_TRUE(iw->submitUpdate(&patch));
  ASSERT_TRUE(patch.waitFor(10s));
  iw->updateGraph->wait_for_all();
  ASSERT_FALSE(patch.result.errored()) << patch.result.what();
  EXPECT_EQ(commits + 1, completed());
  ASSERT_TRUE(patch.resultingCommit.has_value());
  EXPECT_EQ(std::vector<int64_t>{2}, values(helper, "a"));
  EXPECT_EQ(std::vector<int64_t>{}, values(helper, "b"));
  EXPECT_EQ(std::vector<int64_t>{7}, values(helper, "c"));
}

// An overwrite or a delete of a patched id that flushes after the patch
// resolved, but before its patched document is indexed, wins: its packet
// stays pending and reaches the patched document's segment.
TEST_F(PatchTest, overwriteBetweenResolutionAndIndexingWins) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  EXPECT_EQ(std::vector<int64_t>{100}, raceWithPatch(helper, R"({"docs":[{"id":"a","n_i":100}],"commit":{}})"));
}

TEST_F(PatchTest, deleteBetweenResolutionAndIndexingWins) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  EXPECT_EQ(std::vector<int64_t>{}, raceWithPatch(helper, R"({"delete_ids":["a"],"commit":{}})"));
}

// The same writes, not committed: still in an inverter while the patch commits.
TEST_F(PatchTest, uncommittedWritesBeforePatchCommitWin) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  EXPECT_EQ(std::vector<int64_t>{100}, raceWithPatch(helper, R"({"docs":[{"id":"a","n_i":100}]})"));
  EXPECT_EQ(std::vector<int64_t>{}, raceWithPatch(helper, R"({"delete_ids":["a"]})"));
}

// A second message's patch of the same id, admitted while the first
// message's commit is between resolution and indexing, builds on the first's
// patched document.
TEST_F(PatchTest, concurrentPatchesOfOneIdBothApply) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 1)).success);

  JsonUpdate first(R"({"patches":[{"id":"a","ops":[{"op":"increment","path":"n_i","value":1}]}]})");
  JsonUpdate second(R"({"patches":[{"id":"a","ops":[{"op":"increment","path":"n_i","value":10}]}]})");
  std::latch release(1);
  std::promise<void> resolved, secondAdmitted;
  auto cleanup = scope_guard([&] {
    if (!release.try_wait()) release.count_down();
    iw->updateGraph->wait_for_all();
    Signal::unlisten("patchesResolved");
    Signal::unlisten("initiateCommit");
  });
  Signal::listen("initiateCommit", [&](void* msg, void*, void*) -> void* {
    if (msg == static_cast<UpdateMessage*>(&second)) secondAdmitted.set_value();
    return nullptr;
  });
  Signal::listen("patchesResolved", [&](void* msg, void*, void*) -> void* {
    if (msg == static_cast<UpdateMessage*>(&first)) {
      resolved.set_value();
      release.wait();
    }
    return nullptr;
  });

  ASSERT_TRUE(iw->submitUpdate(&first));
  ASSERT_EQ(std::future_status::ready, resolved.get_future().wait_for(5s));
  // The second commit is admitted before the first's patched document is indexed.
  ASSERT_TRUE(iw->submitUpdate(&second));
  ASSERT_EQ(std::future_status::ready, secondAdmitted.get_future().wait_for(5s));
  release.count_down();
  ASSERT_TRUE(first.waitFor(10s));
  ASSERT_TRUE(second.waitFor(10s));
  iw->updateGraph->wait_for_all();
  ASSERT_FALSE(first.result.errored()) << first.result.what();
  ASSERT_FALSE(second.result.errored()) << second.result.what();
  helper.commit();
  EXPECT_EQ(std::vector<int64_t>{12}, values(helper, "a"));
}

// A version handed out before a reopen is never handed out again, so a stale
// if_version cannot match a document written after it: neither when the open
// that handed it out never committed, nor when a schema change published the
// old version again meanwhile.
TEST_F(PatchTest, versionsAreNotReusedAfterReopen) {
  RAMDir dir;
  uint64_t last = 0;
  for (int open = 0; open < 4; open++) {
    SCOPED_TRACE(open);
    CommitSnapshotRegistry snapshots(open ? dir : reserveIncarnation(dir));
    IndexWriter writer(snapshots);
    if (open == 1) writer.setSchema(Schema::createDefaultSchema());
    JsonUpdate update(open ? R"({"docs":[{"id":"a"}]})" : R"({"docs":[{"id":"a"}],"commit":{}})");
    ASSERT_TRUE(writer.submitUpdate(&update));
    ASSERT_TRUE(update.waitFor(10s));
    EXPECT_GT(update.updateVersion, last);
    last = update.updateVersion;
    if (open == 3) {
      // A commit covers the versions before it: the count of opens restarts.
      EXPECT_EQ(3u, IncarnationState::read(dir)->value.opens);
      writer.commit();
      EXPECT_EQ(0u, IncarnationState::read(dir)->value.opens);
    }
  }
}

// The id a document is indexed under is the text of its JSON id: 7 is "7",
// not "007", so a patch of "007" cannot write document "7".
TEST_F(PatchTest, numericIdDoesNotPatchAnotherDocument) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "007", "n_i", 1)).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "7", "n_i", 2), UpdateMessage::COMMIT).success);
  for (std::string op : {"replace", "merge"}) {
    JsonUpdate patch(R"({"patches":[{"id":"007","ops":[{"op":")" + op + R"(","value":{"id":7,"n_i":100}}]}]})");
    ASSERT_TRUE(iw->submitUpdate(&patch));
    ASSERT_TRUE(patch.waitFor(10s));
    ASSERT_EQ(1u, patch.patchOutcomes.size());
    EXPECT_EQ(api::PatchResult::Status::ERROR, patch.patchOutcomes[0].status) << op;
  }
  EXPECT_EQ(std::vector<int64_t>{1}, values(helper, "007"));
  EXPECT_EQ(std::vector<int64_t>{2}, values(helper, "7"));
}

// The writer fails after a commit resolved its patches: releasing the patch
// inverter destroys it, and the commit must fail without touching it.
TEST_F(PatchTest, writerFailureDuringPatchCommitFailsTheRequest) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 1), UpdateMessage::COMMIT).success);
  Signal::listen("patchesResolved", [&](void*, void*, void*) -> void* {
    iw->fail("injected writer failure");
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("patchesResolved"); });
  JsonUpdate patch(R"({"patches":[{"id":"a","ops":[{"op":"increment","path":"n_i","value":1}]}]})");
  ASSERT_TRUE(iw->submitUpdate(&patch));
  ASSERT_TRUE(patch.waitFor(10s));
  EXPECT_TRUE(patch.result.errored());
  iw->updateGraph->wait_for_all();
  EXPECT_TRUE(iw->busyInverters.empty());
  EXPECT_TRUE(iw->flushingInverters.empty());
}

// A failed flush of patched documents loses nothing that was acknowledged: it
// fails its request, and the writer goes on.
TEST_F(PatchTest, failedFlushOfPatchedDocsFailsOnlyTheRequest) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 1), UpdateMessage::COMMIT).success);
  std::string increment = R"({"patches":[{"id":"a","ops":[{"op":"increment","path":"n_i","value":1}]}]})";
  {
    Signal::listen("postingsBeforeCollapse", [](void*, void*, void*) -> void* {
      throw std::runtime_error("injected flush failure");
    });
    auto unlisten = scope_guard([] { Signal::unlisten("postingsBeforeCollapse"); });
    ExpectLog quiet("injected flush failure");
    JsonUpdate patch(increment);
    ASSERT_TRUE(iw->submitUpdate(&patch));
    ASSERT_TRUE(patch.waitFor(10s));
    EXPECT_TRUE(patch.result.errored());
    iw->updateGraph->wait_for_all();
  }
  EXPECT_EQ(nullptr, iw->getFailureReason());
  EXPECT_TRUE(iw->pinnedPatchVersions.empty());
  EXPECT_EQ(std::vector<int64_t>{1}, values(helper, "a"));
  JsonUpdate patch(increment);
  ASSERT_TRUE(iw->submitUpdate(&patch));
  ASSERT_TRUE(patch.waitFor(10s));
  EXPECT_FALSE(patch.result.errored()) << patch.result.what();
  EXPECT_EQ(std::vector<int64_t>{2}, values(helper, "a"));
}

// A rejected request completes without a commit and must not keep holding
// delete retirement.
TEST_F(PatchTest, rejectedPatchesReleaseTheirPin) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  auto iw = helper.getIndexWriter();
  JsonUpdate patch(R"({"patches":[{"id":"a","ops":[{"op":"set","path":"id","value":"b"}]}]})");
  ASSERT_TRUE(iw->submitUpdate(&patch));
  ASSERT_TRUE(patch.waitFor(10s));
  EXPECT_TRUE(patch.result.errored());
  iw->updateGraph->wait_for_all();
  EXPECT_TRUE(iw->pinnedPatchVersions.empty());
}

// A collection that is not searched keeps no reader. Its patches still resolve
// outside the serial commit, without counting as searches.
TEST_F(PatchTest, idleCollectionResolvesOutsideTheCommit) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  auto iw = helper.getIndexWriter();
  auto& readers = iw->snapshots.readers;
  readers.idleAfterUs = 0;
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 1), UpdateMessage::COMMIT).success);
  ASSERT_FALSE(readers.indexReader.load());
  size_t resolved = 0;
  Signal::listen("resolvingPatches", [&](void* msg, void*, void*) -> void* {
    resolved = static_cast<UpdateMessage*>(msg)->patchSpeculations.size();
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("resolvingPatches"); });
  JsonUpdate patch(R"({"patches":[{"id":"a","ops":[{"op":"increment","path":"n_i","value":1}]},{"id":"b","upsert":true}]})");
  ASSERT_TRUE(iw->submitUpdate(&patch));
  ASSERT_TRUE(patch.waitFor(10s));
  EXPECT_FALSE(patch.result.errored()) << patch.result.what();
  EXPECT_EQ(2u, resolved);
  EXPECT_FALSE(readers.indexReader.load());
  EXPECT_EQ(std::vector<int64_t>{2}, values(helper, "a"));
}

// When the final document of an id does not index, every patch from the first
// that changed it on failed, also one that found nothing left to change.
TEST_F(PatchTest, unindexableResultFailsTheWholeChain) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  auto iw = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 1), UpdateMessage::COMMIT).success);
  JsonUpdate patch(R"({"patches":[{"id":"a","ops":[{"op":"set","path":"n_i","value":"x"}]},)"
                   R"({"id":"a","ops":[{"op":"set","path":"n_i","value":"x"}]}]})");
  ASSERT_TRUE(iw->submitUpdate(&patch));
  ASSERT_TRUE(patch.waitFor(10s));
  ASSERT_EQ(2u, patch.patchOutcomes.size());
  for (const auto& outcome : patch.patchOutcomes) EXPECT_EQ(api::PatchResult::Status::ERROR, outcome.status);
  EXPECT_EQ(std::vector<int64_t>{1}, values(helper, "a"));
}

// A patch works on JSON, which would turn bytes into base64 text.
TEST_F(PatchTest, sourceWithBytesIsNotPatched) {
  LuxirNode node;
  CollectionHelper helper(node);
  enableSource(helper);
  auto iw = helper.getIndexWriter();
  std::array<std::byte, 2> raw{std::byte{'h'}, std::byte{'i'}};
  JsonUpdate add(R"({"commit":{}})", [&](api::UpdateRequest& request, std::pmr::memory_resource& arena) {
    auto* doc = api::build::allocArray(request.docs, 1, arena);
    api::build::mapSlot<api::Val>(doc->fields, 2, "id", arena)->kind = std::string_view("a");
    api::build::mapSlot<api::Val>(doc->fields, 2, "t_s", arena)->kind = ::hpp_proto::bytes_view(raw);
  });
  ASSERT_TRUE(iw->submitUpdate(&add));
  ASSERT_TRUE(add.waitFor(10s));
  ASSERT_FALSE(add.result.errored()) << add.result.what();
  JsonUpdate patch(R"({"patches":[{"id":"a","ops":[{"op":"increment","path":"n_i","value":1}]}]})");
  ASSERT_TRUE(iw->submitUpdate(&patch));
  ASSERT_TRUE(patch.waitFor(10s));
  ASSERT_EQ(1u, patch.patchOutcomes.size());
  EXPECT_EQ(api::PatchResult::Status::ERROR, patch.patchOutcomes[0].status);
  EXPECT_NE(std::string::npos, patch.patchOutcomes[0].error.find("bytes")) << patch.patchOutcomes[0].error;
}

}  // namespace luxir::test
