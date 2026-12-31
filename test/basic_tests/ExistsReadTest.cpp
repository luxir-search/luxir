// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <format>
#include <memory>
#include <string>
#include <vector>
#include "luxir/index/IndexWriter.h"
#include "luxir/reader/Postings.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/IndexReader.h"
#include "luxir/server/LuxirNode.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

constexpr const char* word = "word_s";
constexpr const char* sparse = "sparse_i";  // On a third of the documents.
constexpr const char* full = "full_i";      // On every document.
constexpr const char* first = "first_i";    // On a third of the first segment's documents.

void buildIndex(CollectionHelper& collection, int segments) {
  collection.getIndexWriter()->setMergeFactor(segments + 2);
  // Enough chunks that the open does not bring in the bitmaps with its own reads.
  const int docs = 12000 * (int)(minCacheChunk() / 4096);
  for (int segment = 0; segment < segments; ++segment) {
    std::vector<Doc> batch;
    for (int doc = 0; doc < docs; ++doc) {
      bool rare = segment == 0 && doc % 9 == 0;
      auto fields = flatdoc("id", std::format("s{}d{}", segment, doc), word, rare ? "rare" : "common", full, (int64_t)doc);
      if (doc % 3 == 0) {
        fields.push_back({sparse, (int64_t)(doc * 7919 % 6000)});
        if (segment == 0) fields.push_back({first, (int64_t)doc});
      }
      batch.push_back(std::move(fields));
    }
    ASSERT_TRUE(collection.indexAll(batch, UpdateMessage::COMMIT).success);
  }
}

LocalReqHandle search(CollectionHelper& collection, std::shared_ptr<IndexReader> reader, std::string_view field,
                      const char* term = nullptr) {
  auto req = localReq(collection.getSearchEngine());
  req->reader = std::move(reader);
  auto& top = req->topDocs().limit(5).countLimit().getScores().fields({"_score_"});
  auto exists = qb::exists(top.mr(), field);
  if (term) top.matchQuery(word, term).filter(exists);
  else top.rawQuery() = exists;
  req->execute(-2);
  return req;
}

// A reader over its own cold cache.
struct Cold {
  std::shared_ptr<StrictStorageCounters> counts = std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0);
  std::shared_ptr<IndexReader> reader;

  explicit Cold(const std::shared_ptr<Directory>& shared) {
    StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
    reader = std::make_shared<IndexReader>(dir);
  }
  uint64_t rounds() const { return counts->readCounts().rounds; }
  // Whether a read asked for the bitmap of the segment's documents with `field`.
  bool readsBitmap(IndexReader::Segment& segment, std::string_view field) const {
    auto bitmap = segment.postingsReader().fieldInfo(field)->docsBitmap();
    auto file = Postings::getIndexFileName(segment.segmentCore().segmentName(), bitmap.location.filenum());
    return counts->fileStats(file).parts.contains({bitmap.location.offset(), bitmap.bytes});
  }
};

} // namespace

// The bitmaps of a sparse field come in one round whatever the number of
// segments, and a warm repeat reads nothing. A field on every document is
// answered from the metadata.
TEST(ExistsReadTest, ColdBitmapsOfAllSegmentsShareOneRound) {
  for (int segments : {1, 10}) {
    SCOPED_TRACE(segments);
    LuxirNode node;
    CollectionHelper collection(node);
    ASSERT_NO_FATAL_FAILURE(buildIndex(collection, segments));
    auto writer = collection.getIndexWriter();
    auto shared = std::shared_ptr<Directory>(writer, &writer->dir);
    auto direct = std::make_shared<IndexReader>(*shared);
    ASSERT_FALSE(direct->hasCachedBaseImages());
    ASSERT_EQ((size_t)segments, direct->segments().size());

    auto expected = search(collection, direct, sparse);
    ASSERT_TRUE(expected->ok()) << expected->errorMsg();
    ASSERT_GT(expected->getMatchCount(), 0);
    Cold cold(shared);
    ASSERT_TRUE(cold.reader->hasCachedBaseImages());
    auto rounds = cold.rounds(), sources = cold.counts->sourceReads();
    SkipStatsScope stats;
    auto actual = search(collection, cold.reader, sparse);
    ASSERT_TRUE(actual->ok()) << actual->errorMsg();
    EXPECT_EQ(expected->getMatchCount(), actual->getMatchCount());
    EXPECT_EQ(1, SkipStats::existsPartRounds);
    EXPECT_EQ(1u, cold.rounds() - rounds);
    EXPECT_GT(cold.counts->sourceReads(), sources);
    for (auto& segment : cold.reader->segments()) EXPECT_TRUE(cold.readsBitmap(segment, sparse)) << segment.ord;

    sources = cold.counts->sourceReads();
    auto warm = search(collection, cold.reader, sparse);
    ASSERT_TRUE(warm->ok()) << warm->errorMsg();
    EXPECT_EQ(expected->getMatchCount(), warm->getMatchCount());
    EXPECT_EQ(sources, cold.counts->sourceReads());

    Cold trivial(shared);
    sources = trivial.counts->sourceReads();
    auto every = search(collection, trivial.reader, full);
    ASSERT_TRUE(every->ok()) << every->errorMsg();
    EXPECT_EQ(search(collection, direct, full)->getMatchCount(), every->getMatchCount());
    EXPECT_EQ(sources, trivial.counts->sourceReads());
  }
}

// A segment without the field, or one a term leaves without a match, does not
// read a bitmap.
TEST(ExistsReadTest, PrunedSegmentsReadNoBitmap) {
  LuxirNode node;
  CollectionHelper collection(node);
  ASSERT_NO_FATAL_FAILURE(buildIndex(collection, 4));
  auto writer = collection.getIndexWriter();
  auto shared = std::shared_ptr<Directory>(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*shared);
  auto check = [&](std::string_view field, const char* term, bool pruned) {
    SCOPED_TRACE(std::format("{} {}", field, term ? term : ""));
    auto expected = search(collection, direct, field, term);
    ASSERT_TRUE(expected->ok()) << expected->errorMsg();
    ASSERT_GT(expected->getMatchCount(), 0);
    Cold cold(shared);
    auto actual = search(collection, cold.reader, field, term);
    ASSERT_TRUE(actual->ok()) << actual->errorMsg();
    EXPECT_EQ(expected->getMatchCount(), actual->getMatchCount());
    for (auto& segment : cold.reader->segments()) {
      if (!segment.postingsReader().fieldInfo(field)) {
        EXPECT_NE(0, segment.ord);
        continue;
      }
      EXPECT_EQ(!pruned || segment.ord == 0, cold.readsBitmap(segment, field)) << segment.ord;
    }
  };
  check(first, nullptr, true);
  check(sparse, "rare", true);
  check(sparse, "common", false);
}

} // namespace luxir::test
