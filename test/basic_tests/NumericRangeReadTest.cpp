// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <format>
#include <string>
#include <utility>
#include <vector>
#include "luxir/index/IndexWriter.h"
#include "luxir/query/CatalogPredicates.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/TermFactsCache.h"
#include "luxir/query/TermReadResolver.h"
#include "luxir/reader/Postings.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/IndexReader.h"
#include "luxir/codec/NumColumnFormat.h"
#include "luxir/server/LuxirNode.h"
#include "test/CacheTestUtils.h"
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

// Each segment holds a dense or sparse RANGE column with points.
void buildIndex(CollectionHelper& collection, int segments, bool sparse, bool lateMiss = false,
                api::FieldDef::FieldClass type = api::FieldDef::FieldClass::INT) {
  SchemaBuilder schema;
  auto& text = schema.field(body);
  text.type = api::FieldDef::FieldClass::TEXT;
  text.stored = false;
  schema.analyzer(text, "whitespace");
  auto& numeric = schema.field(number);
  numeric.type = type;
  numeric.index = api::FieldDef::IndexMode::RANGE;
  schema.set(collection.collection());
  collection.getIndexWriter()->setMergeFactor(segments + 2);
  // Enough chunks that the open does not bring in the column with its own reads.
  const int docs = 3000 * (int)(minCacheChunk() / 4096);
  for (int segment = 0; segment < segments; ++segment) {
    std::vector<Doc> batch;
    for (int doc = 0; doc < docs; ++doc) {
      auto id = std::format("s{}d{}", segment, doc);
      // Only the first segment holds "rare".
      std::string word = segment == 0 && doc % 5 == 0 ? "beta rare" : doc % 2 ? "alpha" : "beta";
      if (lateMiss && doc % 11 == 0) word += " zulu";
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

// Segment s holds the values [s * 3000, s * 3000 + 3000) in docid order; with
// `sparse`, every third document has none.
void buildBands(CollectionHelper& collection, int segments, api::FieldDef::IndexMode mode, bool sparse) {
  SchemaBuilder schema;
  auto& text = schema.field(body);
  text.type = api::FieldDef::FieldClass::TEXT;
  text.stored = false;
  schema.analyzer(text, "whitespace");
  auto& numeric = schema.field(number);
  numeric.type = api::FieldDef::FieldClass::INT;
  numeric.index = mode;
  numeric.column = true;
  schema.set(collection.collection());
  collection.getIndexWriter()->setMergeFactor(segments + 2);
  for (int segment = 0; segment < segments; ++segment) {
    std::vector<Doc> batch;
    for (int doc = 0; doc < 3000; ++doc) {
      auto id = std::format("s{}d{}", segment, doc);
      if (sparse && doc % 3 == 0) batch.push_back(flatdoc("id", id, body, "alpha"));
      else batch.push_back(flatdoc("id", id, body, "alpha", number, (int64_t)(segment * 3000 + doc)));
    }
    ASSERT_TRUE(collection.indexAll(batch).success);
    collection.commit();
  }
}

// Whether a cached read asked for exactly this part of a segment.
bool asked(const StrictStorageCounters& counts, IndexReader::Segment& segment, const auto& part) {
  auto file = Postings::getIndexFileName(segment.segmentCore().segmentName(), part.location.filenum());
  return counts.fileStats(file).parts.contains({part.location.offset(), part.bytes});
}

} // namespace

// A cold numeric range reads its parts for every segment in one shared round,
// or with a term in the term's postings wave; the answer matches direct images
// and a warm repeat reads nothing.
TEST(NumericRangeReadTest, ColdRangeReadsAllSegmentsInOneRound) {
  using Type = api::FieldDef::FieldClass;
  for (auto [type, sparse] : {std::pair(Type::INT, false), {Type::INT, true}, {Type::DATE, false}}) {
    for (int segments : {1, 2, 10}) {
      SCOPED_TRACE(std::format("type={} sparse={} segments={}", (int)type, sparse, segments));
      LuxirNode node;
      CollectionHelper collection(node);
      ASSERT_NO_FATAL_FAILURE(buildIndex(collection, segments, sparse, false, type));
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
          auto counts = std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0);
          StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
          auto cached = std::make_shared<IndexReader>(dir);
          auto before = readsOf(*counts);
          auto alone = rangeRequest(collection, cached, true, false);
          ASSERT_TRUE(alone->ok()) << alone->errorMsg();
          baseline = readsOf(*counts).rounds - before.rounds;
          ASSERT_GT(baseline, 0u);
        }

        auto counts = std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0);
        StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
        auto cached = std::make_shared<IndexReader>(dir);
        ASSERT_TRUE(cached->hasCachedBaseImages());
        auto before = readsOf(*counts);
        SkipStatsScope stats;
        auto cold = rangeRequest(collection, cached, term);
        ASSERT_TRUE(cold->ok()) << cold->errorMsg();
        EXPECT_EQ(expected->getMatchCount(), cold->getMatchCount());
        auto after = readsOf(*counts);
        // Alone, one round whatever the number of segments. With a term, the parts wait for the
        // term's proof: they share the term's postings round when one misses, else take the one
        // round after the dictionary.
        EXPECT_EQ(term ? 0 : 1, SkipStats::numericPartRounds);
        EXPECT_EQ(term ? std::max<uint64_t>(baseline, 2) : 1, after.rounds - before.rounds);
        EXPECT_GT(after.sources, before.sources);

        auto warm = rangeRequest(collection, cached, term);
        ASSERT_TRUE(warm->ok()) << warm->errorMsg();
        EXPECT_EQ(expected->getMatchCount(), warm->getMatchCount());
        EXPECT_EQ(after.sources, counts->sourceReads());
        EXPECT_EQ(term ? 0 : 1, SkipStats::numericPartRounds);
      }
    }
  }
}

// A segment the term proves empty reads none of the range's parts.
TEST(NumericRangeReadTest, PrunedSegmentsReadNoRangeParts) {
  LuxirNode node;
  CollectionHelper collection(node);
  ASSERT_NO_FATAL_FAILURE(buildIndex(collection, 4, false, true));
  auto writer = collection.getIndexWriter();
  auto shared = std::shared_ptr<Directory>(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*shared);
  auto search = [&](const auto& reader, bool unrestricted) {
    auto req = localReq(collection.getSearchEngine());
    req->reader = reader;
    auto& top = req->topDocs().limit(5).countLimit().getScores().fields({"_score_"});
    auto& mr = top.mr();
    auto numeric = qb::range(mr, number, qb::valI64(mr, 1000), nullptr, nullptr, qb::valI64(mr, 2500));
    auto rare = qb::match(mr, body, "rare");
    auto live = qb::match(mr, body, "alpha");
    auto branch = qb::boolean(mr, {rare}, {}, {}, {numeric});
    top.rawQuery() = qb::boolean(mr, {}, {unrestricted ? numeric : branch, live}, {}, {}, 1);
    req->execute(-2);
    return req;
  };
  for (auto& segment : direct->segments())
    EXPECT_FALSE(proof::recordExcludesTerm(segment.postingsReader().fieldInfo(body), "rare"));
  auto expected = search(direct, false);
  ASSERT_TRUE(expected->ok()) << expected->errorMsg();
  ASSERT_GT(expected->getMatchCount(), 0);

  auto counts = std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0);
  StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir);
  SkipStatsScope stats;
  auto cold = search(cached, false);
  ASSERT_TRUE(cold->ok()) << cold->errorMsg();
  EXPECT_EQ(expected->getMatchCount(), cold->getMatchCount());
  // The parts are read with the terms, once "rare" settles the branch's segments.
  EXPECT_EQ(0, SkipStats::numericPartRounds);
  auto asked = [&](IndexReader::Segment& segment) {
    const auto* info = segment.postingsReader().fieldInfo(number);
    auto blocks = info->numberColumn()->blocks();
    auto file = Postings::getIndexFileName(segment.segmentCore().segmentName(), blocks.location.filenum());
    return counts->fileStats(file).parts.contains({blocks.location.offset(), blocks.bytes});
  };
  for (auto& segment : cached->segments()) EXPECT_EQ(segment.ord == 0, asked(segment)) << segment.ord;
  auto unrestricted = search(cached, true);
  auto control = search(direct, true);
  ASSERT_TRUE(unrestricted->ok()) << unrestricted->errorMsg();
  ASSERT_TRUE(control->ok()) << control->errorMsg();
  EXPECT_EQ(control->getMatchCount(), unrestricted->getMatchCount());
  // The terms are resolved already, so nothing hands off to the request batch.
  EXPECT_EQ(1, SkipStats::numericPartRounds);
  for (auto& segment : cached->segments()) EXPECT_TRUE(asked(segment)) << segment.ord;
}

// A column-only count settled by the leaf zones reads the column index and
// none of its value blocks; a segment outside the intervals reads neither.
TEST(NumericRangeReadTest, ColumnOnlyZoneCountReadsNoValues) {
  constexpr int64_t L = NumColumnFormat::LEAF_ZONE_SIZE;
  LuxirNode node;
  CollectionHelper collection(node);
  ASSERT_NO_FATAL_FAILURE(buildBands(collection, 2, api::FieldDef::IndexMode::NONE, false));
  auto writer = collection.getIndexWriter();
  auto shared = std::shared_ptr<Directory>(writer, &writer->dir);
  for (bool disjoint : {false, true}) {
    SCOPED_TRACE(disjoint);
    auto counts = std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0);
    StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir);
    auto req = localReq(collection.getSearchEngine());
    req->reader = cached;
    auto& top = req->topDocs().limit(0).countLimit();
    auto& mr = top.mr();
    if (disjoint) {
      std::vector<std::string> members;
      for (int64_t i = 0; i < L; i++) {
        members.push_back(std::to_string(L + i));
        members.push_back(std::to_string(3 * L + i));
      }
      top.rawQuery() = qb::anyOf(mr, number, members);
    } else {
      top.rawQuery() = qb::range(mr, number, qb::valI64(mr, L), nullptr, qb::valI64(mr, 3 * L - 1), nullptr);
    }
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(2 * L, req->getMatchCount());
    for (auto& segment : cached->segments()) {
      const auto* column = segment.postingsReader().fieldInfo(number)->numberColumn();
      EXPECT_EQ(segment.ord == 0, asked(*counts, segment, column->index())) << segment.ord;
      EXPECT_FALSE(asked(*counts, segment, column->blocks())) << segment.ord;
    }
  }
}

// A segment the range covers reads only its documents with a value, and one it
// misses reads nothing; only the segment it crosses reads the column. The parts
// are read in one wave once the term's dictionary settles the conjunction's
// segments; here the term's postings need no wave of their own. Left to the
// suppliers, a column-only count reads the column index first, then the rest.
TEST(NumericRangeReadTest, CoveredSegmentsReadOnlyTheirDocs) {
  for (auto mode : {api::FieldDef::IndexMode::RANGE, api::FieldDef::IndexMode::NONE}) {
    SCOPED_TRACE((int)mode);
    LuxirNode node;
    CollectionHelper collection(node);
    ASSERT_NO_FATAL_FAILURE(buildBands(collection, 3, mode, true));
    auto writer = collection.getIndexWriter();
    auto shared = std::shared_ptr<Directory>(writer, &writer->dir);
    auto search = [&](std::shared_ptr<IndexReader> reader, bool range = true) {
      auto req = localReq(collection.getSearchEngine());
      req->reader = std::move(reader);
      auto& top = req->topDocs().limit(5).countLimit().getScores().fields({"_score_"});
      auto& mr = top.mr();
      top.matchQuery(body, "alpha");
      if (range) top.filter(qb::range(mr, number, qb::valI64(mr, 3000), nullptr, qb::valI64(mr, 7000), nullptr));
      req->execute(-2);
      return req;
    };
    auto expected = search(std::make_shared<IndexReader>(*shared));
    ASSERT_TRUE(expected->ok()) << expected->errorMsg();
    ASSERT_EQ(2000 + 1001 - 334, expected->getMatchCount());
    // The rounds of a cold request, without the range or with its parts left to the supplier.
    auto roundsOf = [&](bool range, bool declared) {
      auto counts = std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0);
      StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
      auto previous = std::exchange(TermReadResolver::disableFieldPartsForTests, !declared);
      auto restore = scope_guard([&] { TermReadResolver::disableFieldPartsForTests = previous; });
      auto req = search(std::make_shared<IndexReader>(dir), range);
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      return counts->readCounts().rounds;
    };
    auto termOnly = roundsOf(false, true);
    auto supplied = roundsOf(true, false);
    if (fourKiBCacheChunks()) { EXPECT_EQ(termOnly + (mode == api::FieldDef::IndexMode::NONE ? 2 : 1), supplied); }

    auto counts = std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0);
    StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir);
    SkipStatsScope stats;
    auto cold = search(cached);
    ASSERT_TRUE(cold->ok()) << cold->errorMsg();
    EXPECT_EQ(expected->getMatchCount(), cold->getMatchCount());
    EXPECT_EQ(0, SkipStats::numericPartRounds);
    if (fourKiBCacheChunks()) { EXPECT_EQ(termOnly + 1, counts->readCounts().rounds); }
    for (auto& segment : cached->segments()) {
      SCOPED_TRACE(segment.ord);
      const auto* info = segment.postingsReader().fieldInfo(number);
      EXPECT_EQ(segment.ord != 0, asked(*counts, segment, info->docsBitmap()));
      EXPECT_EQ(segment.ord == 2, asked(*counts, segment, info->numberColumn()->index()));
      EXPECT_EQ(segment.ord == 2, asked(*counts, segment, info->numberColumn()->blocks()));
      if (info->points()) {
        EXPECT_EQ(segment.ord == 2, asked(*counts, segment, info->points()->leaves()));
      }
    }
  }
}

// A range declares the parts its suppliers read: nothing where it misses the
// column's bounds, the documents with a value where it covers them, else the
// column.
TEST(NumericRangeReadTest, DeclaresOnlyThePartsTheBoundsLeaveOpen) {
  LuxirNode node;
  CollectionHelper collection(node);
  ASSERT_NO_FATAL_FAILURE(buildBands(collection, 3, api::FieldDef::IndexMode::NONE, true));
  auto writer = collection.getIndexWriter();
  auto shared = std::shared_ptr<Directory>(writer, &writer->dir);
  auto counts = std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0);
  StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
  auto declared = [&](NumericPredicateQuery range) {
    auto req = localReq(collection.getSearchEngine());
    req->reader = std::make_shared<IndexReader>(dir);
    req->schema = req->reader->schema();
    auto& planning = *req->createPlanningContext(*req->reader);
    range.validateLogical(planning);
    auto before = counts->sourceReads();
    ReadDeclarer reads;
    reads.root(range, planning, 0);
    EXPECT_EQ(before, counts->sourceReads());
    std::vector<uint8_t> parts(3);
    // A range that misses every segment declares nothing, so the request never
    // creates its term facts.
    if (!planning.sharedTermFacts || !*planning.sharedTermFacts) return parts;
    auto* field = (**planning.sharedTermFacts).getCachedFieldInfo(number);
    if (field && field->cold && field->cold->requested) {
      for (size_t i = 0; i < parts.size(); ++i) parts[i] = field->cold->requested->fieldParts(i);
    }
    return parts;
  };
  EXPECT_EQ((std::vector<uint8_t>{0, FIELD_PRESENCE, FIELD_COLUMN}), declared({number, 3000, 7000}));
  EXPECT_EQ((std::vector<uint8_t>{0, 0, 0}), declared({number, 20000, 30000}));
  EXPECT_EQ((std::vector<uint8_t>{FIELD_PRESENCE, FIELD_PRESENCE, FIELD_PRESENCE}), declared({number, 0, 9000}));
  const std::array<PointsReader::ValueRange, 2> intervals = {{{0, 2999}, {6000, 7000}}};
  EXPECT_EQ((std::vector<uint8_t>{FIELD_PRESENCE, 0, FIELD_COLUMN}), declared({number, intervals}));
}

} // namespace luxir::test
