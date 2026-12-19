// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/util/random.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

class ListPartsTest : public ::testing::Test {
protected:
  CollectionHelper helper;
  std::shared_ptr<StrictStorageCounters> counts;
  std::shared_ptr<Directory> source;
  std::shared_ptr<IndexReader> cached;

  // Three segments read through a cached storage layer that counts source reads.
  void SetUp() override {
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(8);
    for (int seg = 0; seg < 3; ++seg) {
      std::vector<Doc> docs;
      SplitMix64 rng(seg);
      for (int i = 0; i < 1024; ++i) {
        auto text = std::format("alpha beta gamma t{:016x} t{:016x} t{:016x}", rng(), rng(), rng());
        docs.push_back(flatdoc("id", std::format("{}-{}", seg, i), "body_w", text, "n_i", (int64_t)i,
                               "host_sc", std::format("host-{}", rng() % 50), "empty_sc", ""));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    auto snapshot = *writer->snapshots.snapshot();
    snapshot.openCores.clear();
    auto previous = std::exchange(StrictStorageCounters::productionEngine, true);
    counts = std::make_shared<StrictStorageCounters>(minCacheChunk());
    StrictStorageCounters::productionEngine = previous;
    source = std::make_shared<StrictDirectory>(std::shared_ptr<Directory>(writer, &writer->dir), counts,
                                               StrictWholeFiles::DENY);
    cached = std::make_shared<IndexReader>(*source, snapshot);
    ASSERT_EQ(3u, cached->segments().size());
  }

  // Source reads a search on body_w and n_i costs from here on.
  uint64_t searchReads() {
    auto before = counts->sourceReads();
    auto req = localReq(helper.getSearchEngine());
    req->reader = cached;
    req->topDocs().limit(5).matchQuery("body_w", "alpha").fields({"n_i"});
    req->execute(-2);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return counts->sourceReads() - before;
  }
};

TEST_F(ListPartsTest, listsPartsWithoutReadingStorage) {
  auto before = counts->sourceReads();
  std::string_view fields[] = {"body_w"};
  auto metadata = cached->listParts();
  auto some = cached->listParts(fields);
  auto all = cached->listParts({}, true);
  EXPECT_EQ(before, counts->sourceReads());

  auto count = [](const auto& parts, auto&& pick) { return std::ranges::count_if(parts, pick); };
  auto isData = [](const auto& part) { return !isMetadata(part.kind); };
  EXPECT_EQ(0, count(metadata, isData));
  EXPECT_GT(count(some, isData), 0);
  EXPECT_GT(count(all, isData), count(some, isData));
  for (const auto& part : some) {
    if (isData(part)) {
      EXPECT_EQ("body_w", part.field);
    }
  }
  // A header and a catalog per segment, and the file 0 header at offset 0 is listed.
  EXPECT_EQ(3, count(metadata, [](const auto& p) { return p.kind == PartKind::CATALOG; }));
  EXPECT_GE(count(metadata, [](const auto& p) { return p.kind == PartKind::HEADER && p.offset == 0; }), 3);
  EXPECT_GE(count(metadata, [](const auto& p) { return p.kind == PartKind::TERM_TRIE && p.field == "body_w"; }), 3);
  for (const auto& part : all) {
    EXPECT_GT(part.length, 0u) << part.file;
    EXPECT_NE(std::string::npos, part.file.find(".")) << part.file;
  }
}

TEST_F(ListPartsTest, listsTheOrdinalsOfAStringDictionary) {
  std::string_view fields[] = {"host_sc"};
  auto metadata = cached->listParts();
  auto parts = cached->listParts(fields);
  auto count = [](const auto& parts, field_parts::Slice slice, PartKind kind) {
    return std::ranges::count_if(parts, [&](const auto& part) {
      return part.field == "host_sc" && part.kind == kind && part.offset == slice.location.offset() && part.length == slice.bytes;
    });
  };
  for (auto& segment : cached->segments()) {
    const auto& info = *segment.postingsReader().fieldInfo("host_sc");
    ASSERT_TRUE(info.bytesColumn()->dictionary());
    auto descriptors = info.ordBlockMetadata(segment.maxDoc());
    EXPECT_GT(count(parts, info.bytesColumn()->ordValues(), PartKind::COLUMN), 0);
    EXPECT_GT(count(parts, descriptors, PartKind::COLUMN_INDEX), 0);
    EXPECT_GT(count(metadata, descriptors, PartKind::COLUMN_INDEX), 0);
  }
}

// A column of empty strings stays plain and takes no bytes to read.
TEST_F(ListPartsTest, emptyStringColumnSortsFromCachedStorage) {
  for (auto& segment : cached->segments()) {
    const auto* column = segment.postingsReader().fieldInfo("empty_sc")->bytesColumn();
    ASSERT_TRUE(column);
    EXPECT_FALSE(column->dictionary());
    EXPECT_EQ(0u, column->values.bytes);
  }
  auto req = localReq(helper.getSearchEngine());
  req->reader = cached;
  qb::sort(req->topDocs().limit(5).allQuery().fields({"empty_sc"}), "empty_sc", qb::ASC);
  req->execute(-2);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
}

TEST_F(ListPartsTest, warmingBeforeASearchLeavesNothingCold) {
  auto cold = searchReads();
  EXPECT_GT(cold, 0u);
  // Drop what the search cached, then warm and let the advised fills finish.
  counts->discardUnpinned();
  auto advised = cached->warm({}, true);
  EXPECT_GT(advised, 0u);
  uint64_t seen = ~0ull;
  int steady = 0;
  EXPECT_TRUE(waitForCache([&] {
    auto now = counts->sourceReads();
    steady = now == seen ? steady + 1 : 0;
    seen = now;
    return steady >= 20;
  }));
  EXPECT_EQ(0u, searchReads());
}

} // namespace
} // namespace luxir::test
