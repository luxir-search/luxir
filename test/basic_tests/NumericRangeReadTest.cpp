// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <format>
#include <string>
#include <vector>
#include "luxir/index/IndexWriter.h"
#include "luxir/reader/Postings.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/IndexReader.h"
#include "luxir/server/LuxirNode.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

constexpr const char* body = "body_w";
constexpr const char* number = "number_i";

// Each segment holds a dense or sparse INT RANGE column with points.
void buildIndex(CollectionHelper& collection, int segments, bool sparse) {
  SchemaBuilder schema;
  auto& text = schema.field(body);
  text.type = api::FieldDef::FieldClass::TEXT;
  text.stored = false;
  schema.analyzer(text, "whitespace");
  auto& numeric = schema.field(number);
  numeric.type = api::FieldDef::FieldClass::INT;
  numeric.index = api::FieldDef::IndexMode::RANGE;
  schema.set(collection.collection());
  collection.getIndexWriter()->setMergeFactor(segments + 2);
  for (int segment = 0; segment < segments; ++segment) {
    std::vector<Doc> batch;
    for (int doc = 0; doc < 3000; ++doc) {
      auto id = std::format("s{}d{}", segment, doc);
      // Only the first segment holds "rare".
      std::string word = segment == 0 && doc % 5 == 0 ? "beta rare" : doc % 2 ? "alpha" : "beta";
      if (sparse && doc % 3 == 0) batch.push_back(flatdoc("id", id, body, word));
      else batch.push_back(flatdoc("id", id, body, word, number, (int64_t)((doc * 7919 + segment) % 6000)));
    }
    ASSERT_TRUE(collection.indexAll(batch).success);
    collection.commit();
  }
}

LocalReqHandle rangeRequest(CollectionHelper& collection, std::shared_ptr<IndexReader> reader, bool term,
                            bool range = true, std::string_view word = "alpha") {
  auto req = localReq(collection.getSearchEngine());
  req->reader = std::move(reader);
  auto& top = req->topDocs();
  auto& mr = top.mr();
  top.limit(5).countLimit().getScores().documentFormat(api::DocFormat::COLUMNS).fields({"_score_"});
  auto rangeQuery = qb::range(mr, number, qb::valI64(mr, 1000), nullptr, nullptr, qb::valI64(mr, 2500));
  if (!term) top.rawQuery() = rangeQuery;
  else if (range) top.matchQuery(body, word).filter(rangeQuery);
  else top.matchQuery(body, word);
  req->execute(-2);
  return req;
}

struct Reads {
  uint64_t rounds;
  uint64_t sources;
};

Reads readsOf(const StrictStorageCounters& counts) {
  return {counts.readCounts().rounds, counts.sourceReads()};
}

} // namespace

// A cold numeric range reads its parts for every segment in one shared round;
// the answer matches direct images and a warm repeat reads nothing.
TEST(NumericRangeReadTest, ColdRangeReadsAllSegmentsInOneRound) {
  for (bool sparse : {false, true}) {
    for (int segments : {1, 2, 10}) {
      SCOPED_TRACE(std::format("sparse={} segments={}", sparse, segments));
      LuxirNode node;
      CollectionHelper collection(node);
      ASSERT_NO_FATAL_FAILURE(buildIndex(collection, segments, sparse));
      auto writer = collection.getIndexWriter();
      auto shared = std::shared_ptr<Directory>(writer, &writer->dir);
      auto direct = std::make_shared<IndexReader>(*shared);
      ASSERT_FALSE(direct->hasCachedBaseImages());
      ASSERT_EQ((size_t)segments, direct->segments().size());
      for (bool term : {false, true}) {
        SCOPED_TRACE(term);
        auto expected = rangeRequest(collection, direct, term);
        ASSERT_TRUE(expected->ok()) << expected->errorMsg();
        ASSERT_GT(expected->getMatchCount(), 0);

        // The rounds the same request takes without its range, on its own cold cache.
        uint64_t baseline = 0;
        if (term) {
          auto counts = std::make_shared<StrictStorageCounters>(4096, 1.0);
          StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
          auto cached = std::make_shared<IndexReader>(dir);
          auto before = readsOf(*counts);
          auto alone = rangeRequest(collection, cached, true, false);
          ASSERT_TRUE(alone->ok()) << alone->errorMsg();
          baseline = readsOf(*counts).rounds - before.rounds;
          ASSERT_GT(baseline, 0u);
        }

        auto counts = std::make_shared<StrictStorageCounters>(4096, 1.0);
        StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
        auto cached = std::make_shared<IndexReader>(dir);
        ASSERT_TRUE(cached->hasCachedBaseImages());
        auto before = readsOf(*counts);
        SkipStatsScope stats;
        auto cold = rangeRequest(collection, cached, term);
        ASSERT_TRUE(cold->ok()) << cold->errorMsg();
        EXPECT_EQ(expected->getMatchCount(), cold->getMatchCount());
        auto after = readsOf(*counts);
        EXPECT_EQ(1, SkipStats::numericPartRounds);
        // One round for the range on top of the term's own, whatever the number of segments.
        EXPECT_EQ(baseline + 1, after.rounds - before.rounds);
        EXPECT_GT(after.sources, before.sources);

        auto warm = rangeRequest(collection, cached, term);
        ASSERT_TRUE(warm->ok()) << warm->errorMsg();
        EXPECT_EQ(expected->getMatchCount(), warm->getMatchCount());
        EXPECT_EQ(after.sources, counts->sourceReads());
        EXPECT_EQ(1, SkipStats::numericPartRounds);
      }
    }
  }
}

// A segment the term proves empty reads none of the range's parts.
TEST(NumericRangeReadTest, PrunedSegmentsReadNoRangeParts) {
  LuxirNode node;
  CollectionHelper collection(node);
  ASSERT_NO_FATAL_FAILURE(buildIndex(collection, 4, false));
  auto writer = collection.getIndexWriter();
  auto shared = std::shared_ptr<Directory>(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*shared);
  auto expected = rangeRequest(collection, direct, true, true, "rare");
  ASSERT_TRUE(expected->ok()) << expected->errorMsg();
  ASSERT_GT(expected->getMatchCount(), 0);

  auto counts = std::make_shared<StrictStorageCounters>(4096, 1.0);
  StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir);
  SkipStatsScope stats;
  auto cold = rangeRequest(collection, cached, true, true, "rare");
  ASSERT_TRUE(cold->ok()) << cold->errorMsg();
  EXPECT_EQ(expected->getMatchCount(), cold->getMatchCount());
  EXPECT_EQ(1, SkipStats::numericPartRounds);
  for (auto& segment : cached->segments()) {
    const auto* info = segment.postingsReader().fieldInfo(number);
    ASSERT_NE(nullptr, info);
    auto blocks = info->numberColumn()->blocks();
    auto file = Postings::getIndexFileName(segment.segmentCore().segmentName(), blocks.location.filenum());
    bool asked = counts->fileStats(file).parts.contains({blocks.location.offset(), blocks.bytes});
    EXPECT_EQ(segment.ord == 0, asked) << segment.ord;
  }
}

} // namespace luxir::test
