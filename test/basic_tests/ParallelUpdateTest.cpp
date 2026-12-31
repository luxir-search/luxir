// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// A large update message is split into chunks indexed into separate inverters in
// parallel (ProtoUpdateMessage::handle).  The split must be invisible: duplicate
// ids, deletes, per-doc errors, return_ids and status read exactly as for a
// message indexed whole.  The chunk size is lowered so small inputs split.

#include <gtest/gtest.h>
#include <atomic>
#include <random>
#include <set>

#include "luxir/index/IndexWriter.h"
#include "luxir/store/FileIOException.h"
#include "luxir/util/Signal.h"
#include "luxir/util/log.h"
#include "luxir/util/luxir_util.h"
#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

using ResponseStatus = luxir::api::UpdateResponse_::Status;

static constexpr const char* BAD_FIELD = "no_such_field";
static constexpr int N_DOCS = 40;

class ParallelUpdateTest : public LuxirTest {
public:
  struct ChunkGuard {
    std::shared_ptr<IndexWriter> iw;
    size_t saved;
    explicit ChunkGuard(std::shared_ptr<IndexWriter> w)
      : iw(std::move(w)), saved(iw->parallelUpdateChunkDocs) {
      iw->parallelUpdateChunkDocs = 4;  // 40 docs -> up to 10 chunks
    }
    ~ChunkGuard() { iw->parallelUpdateChunkDocs = saved; }
  };

  // Docs "d0".."d39" with text_w "<word> n<i>".
  static std::vector<Doc> docs(std::string_view word) {
    std::vector<Doc> out;
    for (int i = 0; i < N_DOCS; i++) {
      out.push_back(flatdoc("id", "d" + std::to_string(i), "text_w",
                            std::string(word) + " n" + std::to_string(i)));
    }
    return out;
  }

  static void addAll(CollectionHelper::UpdateBuilder& b, const std::vector<Doc>& docs) {
    for (const auto& doc : docs) b.add(doc);
  }

  static int64_t count(CollectionHelper& helper, std::string_view word) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").matchQuery("text_w", word).withStats().limit(0);
    req->execute();
    EXPECT_OK(req);
    return req->getMatchCount("q");
  }

  static int64_t countAll(CollectionHelper& helper) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").allQuery().withStats().limit(0);
    req->execute();
    EXPECT_OK(req);
    return req->getMatchCount("q");
  }
};


// Copies of one id fall in different contiguous chunks; they are indexed in one
// inverter so only the last survives.  The request lands in several segments.
TEST_F(ParallelUpdateTest, duplicateIdsAcrossChunksLastWins) {
  CollectionHelper helper("main");
  ChunkGuard guard(helper.getIndexWriter());

  auto in = docs("plain");
  in[1] = flatdoc("id", "dup", "text_w", "vone");
  in[18] = flatdoc("id", "dup", "text_w", "vtwo");
  in[37] = flatdoc("id", "dup", "text_w", "vthree");
  CollectionHelper::UpdateBuilder b;
  addAll(b, in);
  b.commit();
  auto result = helper.submit(b);
  ASSERT_EQ(ResponseStatus::OK, result.status);

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  EXPECT_GT(reader->segments().size(), 1u) << "the request should have been split";
  EXPECT_EQ(N_DOCS - 2, countAll(helper));
  EXPECT_EQ(0, count(helper, "vone"));
  EXPECT_EQ(0, count(helper, "vtwo"));
  EXPECT_EQ(1, count(helper, "vthree"));
}


// A failed later copy leaves the earlier copy in place, as in an unsplit request.
TEST_F(ParallelUpdateTest, failedLaterDuplicateKeepsEarlierCopy) {
  CollectionHelper helper("main");
  ChunkGuard guard(helper.getIndexWriter());

  auto in = docs("plain");
  in[2] = flatdoc("id", "dup", "text_w", "vgood");
  in[30] = flatdoc("id", "dup", "text_w", "vbad", BAD_FIELD, "boom");
  CollectionHelper::UpdateBuilder b;
  addAll(b, in);
  b.commit();
  auto result = helper.submit(b);
  ASSERT_EQ(ResponseStatus::PARTIAL, result.status);
  ASSERT_EQ(1u, result.errors.size());
  EXPECT_EQ(30, result.errors[0].index);
  EXPECT_EQ(1, count(helper, "vgood"));
  EXPECT_EQ(0, count(helper, "vbad"));
  EXPECT_EQ(N_DOCS - 1, countAll(helper));
}


TEST_F(ParallelUpdateTest, overwritesCommittedDocs) {
  CollectionHelper helper("main");
  ChunkGuard guard(helper.getIndexWriter());

  CollectionHelper::UpdateBuilder first;
  addAll(first, docs("old"));
  first.commit();
  ASSERT_EQ(ResponseStatus::OK, helper.submit(first).status);
  CollectionHelper::UpdateBuilder second;
  addAll(second, docs("new"));
  second.commit();
  ASSERT_EQ(ResponseStatus::OK, helper.submit(second).status);

  EXPECT_EQ(N_DOCS, countAll(helper));
  EXPECT_EQ(0, count(helper, "old"));
  EXPECT_EQ(N_DOCS, count(helper, "new"));
}


// delete_ids apply to versions below the request's, so an id deleted and
// re-added in the same request survives whichever chunk re-adds it.
TEST_F(ParallelUpdateTest, deleteIdsAndReaddInSameRequest) {
  CollectionHelper helper("main");
  ChunkGuard guard(helper.getIndexWriter());

  helper.index(flatdoc("id", "a", "text_w", "olda"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "b", "text_w", "oldb"), UpdateMessage::COMMIT);

  auto in = docs("plain");
  in[35] = flatdoc("id", "a", "text_w", "newa");
  CollectionHelper::UpdateBuilder b;
  addAll(b, in);
  b.remove("a").remove("b");
  b.commit();
  ASSERT_EQ(ResponseStatus::OK, helper.submit(b).status);

  EXPECT_EQ(0, count(helper, "olda"));
  EXPECT_EQ(0, count(helper, "oldb"));
  EXPECT_EQ(1, count(helper, "newa"));
  EXPECT_EQ(N_DOCS, countAll(helper));
}


// Errors and returned ids are merged in request order across chunks.
TEST_F(ParallelUpdateTest, errorsAndReturnIdsInRequestOrder) {
  CollectionHelper helper("main");
  ChunkGuard guard(helper.getIndexWriter());

  auto in = docs("plain");
  in[5] = flatdoc("id", "d5", "text_w", "bad", BAD_FIELD, "boom");
  in[33] = flatdoc("id", "d33", "text_w", "bad", BAD_FIELD, "boom");
  CollectionHelper::UpdateBuilder b;
  addAll(b, in);
  b.returnIds(true);
  b.commit();
  auto result = helper.submit(b);
  ASSERT_EQ(ResponseStatus::PARTIAL, result.status);
  ASSERT_EQ(2u, result.errors.size());
  EXPECT_EQ(5, result.errors[0].index);
  EXPECT_EQ("d5", result.errors[0].id);
  EXPECT_EQ(33, result.errors[1].index);
  EXPECT_EQ("d33", result.errors[1].id);

  std::vector<std::string> expected;
  for (int i = 0; i < N_DOCS; i++) {
    if (i != 5 && i != 33) expected.push_back("d" + std::to_string(i));
  }
  EXPECT_EQ(expected, result.ids);
  EXPECT_EQ(N_DOCS - 2, countAll(helper));
}


// Documents without an id get generated ids that ascend in request order.
TEST_F(ParallelUpdateTest, generatedIdsAreDistinctAcrossChunks) {
  CollectionHelper helper("main");
  ChunkGuard guard(helper.getIndexWriter());

  SchemaBuilder schema;
  schema.idMode(luxir::api::SchemaDef::IdMode::GENERATE);
  schema.set(helper.collection());

  CollectionHelper::UpdateBuilder b;
  for (int i = 0; i < N_DOCS; i++) b.add(flatdoc("text_w", "plain"));
  b.returnIds(true);
  b.commit();
  auto result = helper.submit(b);
  ASSERT_EQ(ResponseStatus::OK, result.status);
  ASSERT_EQ((size_t)N_DOCS, result.ids.size());
  EXPECT_EQ((size_t)N_DOCS, std::set<std::string>(result.ids.begin(), result.ids.end()).size());
  EXPECT_TRUE(std::ranges::is_sorted(result.ids));
  EXPECT_EQ(N_DOCS, countAll(helper));
}


// A commit after a split request without one flushes every chunk's inverter.
TEST_F(ParallelUpdateTest, commitAfterSplitRequestSeesAllDocs) {
  CollectionHelper helper("main");
  ChunkGuard guard(helper.getIndexWriter());

  CollectionHelper::UpdateBuilder b;
  addAll(b, docs("plain"));
  ASSERT_EQ(ResponseStatus::OK, helper.submit(b).status);
  helper.commit();
  EXPECT_EQ(N_DOCS, countAll(helper));
}


namespace {

// Incompressible whitespace-separated text of about `bytes` bytes.
std::string randomText(size_t bytes, uint64_t seed) {
  static constexpr char alphabet[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  std::mt19937_64 rng(seed);
  std::string out;
  out.reserve(bytes + 32);
  while (out.size() < bytes) {
    for (int i = 0; i < 24; i++) out.push_back(alphabet[rng() % 62]);
    out.push_back(' ');
  }
  return out;
}

}  // namespace


// One chunk hits a segment-fatal error while indexing (its stored stream
// spills to a file that cannot be created). The request reports an error, so
// none of its other chunks may be published by a later commit.
TEST_F(ParallelUpdateTest, chunkFailingWhileIndexingLeavesNoDocs) {
  CollectionHelper helper("main");
  auto iw = helper.getIndexWriter();
  ChunkGuard guard(iw);

  // Docs 36..39 share the last non-empty chunk for every chunk count, and only
  // their stored text outgrows the in-memory staged stream.
  CollectionHelper::UpdateBuilder b;
  for (int i = 0; i < N_DOCS; i++) {
    std::string text = "plain n" + std::to_string(i);
    if (i == 36) text = randomText(10u << 20, 1);
    else if (i > 36) text = randomText(1u << 20, (uint64_t)i);
    b.add(flatdoc("id", "d" + std::to_string(i), "text_w", text));
  }

  std::atomic<int> injected{0}, releases{0};
  Signal::listen("stagedStreamToFile", [&](void*, void*, void*) -> void* {
    if (injected.fetch_add(1) == 0) throw FileIOException("injected spill failure");
    return nullptr;
  });
  Signal::listen("beforeInverterRelease", [&](void* writer, void*, void*) -> void* {
    if (writer == iw.get()) releases++;
    return nullptr;
  });
  IndexResult result;
  {
    ExpectLog quiet("injected spill failure");
    auto unlisten = scope_guard([] {
      Signal::unlisten("stagedStreamToFile");
      Signal::unlisten("beforeInverterRelease");
    });
    result = helper.submit(b);
  }
  ASSERT_GE(injected.load(), 1) << "no staged stream spilled while indexing";
  ASSERT_GT(releases.load(), 1) << "the request was not split";
  ASSERT_FALSE(result.success);

  helper.commit();
  EXPECT_EQ(nullptr, iw->getFailureReason());
  EXPECT_EQ(0, countAll(helper));
}


// A split request carries its commit and one chunk's flush fails. The commit
// reports the error, so no chunk of the request may be published later: the
// other chunks may already be installed, so the writer fails.
TEST_F(ParallelUpdateTest, chunkFailingAtFlushPublishesNoDocs) {
  // The writer fails here, so it must not be the node the other tests share.
  LuxirNode node;
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  ChunkGuard guard(iw);

  CollectionHelper::UpdateBuilder b;
  addAll(b, docs("plain"));
  b.commit();

  std::atomic<int> flushes{0}, releases{0};
  Signal::listen("postingsBeforeCollapse", [&](void*, void*, void*) -> void* {
    if (flushes.fetch_add(1) == 0) throw FileIOException("injected flush failure");
    return nullptr;
  });
  Signal::listen("beforeInverterRelease", [&](void* writer, void*, void*) -> void* {
    if (writer == iw.get()) releases++;
    return nullptr;
  });
  ExpectLog quiet("injected flush failure");
  IndexResult result;
  {
    auto unlisten = scope_guard([] {
      Signal::unlisten("postingsBeforeCollapse");
      Signal::unlisten("beforeInverterRelease");
    });
    result = helper.submit(b);
  }
  ASSERT_GE(flushes.load(), 1);
  ASSERT_GT(releases.load(), 1) << "the request was not split";
  ASSERT_FALSE(result.success);
  EXPECT_FALSE(result.commit);

  EXPECT_FALSE(helper.index(flatdoc("id", "next", "text_w", "next"), UpdateMessage::COMMIT).success);
  EXPECT_NE(nullptr, iw->getFailureReason());
}
