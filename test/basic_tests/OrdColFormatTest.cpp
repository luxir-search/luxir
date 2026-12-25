// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <bit>
#include <array>
#include <cstdio>
#include <format>
#include <cstring>
#include <iterator>
#include <numeric>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/codec/LinearPack.h"
#include "luxir/index/MergeCostModel.h"
#include "luxir/index/OrdColWriter.h"
#include "luxir/index/IndexSortKeys.h"
#include "luxir/reader/ColumnShape.h"
#include "luxir/reader/OrdinalPoints.h"
#include "luxir/search/ops/DomainIter.h"
#include "luxir/search/SortField.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/util/Uuid.h"
#include "luxir/util/luxir_util.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/LuxirTest.h"
#include "test/TestIndex.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class OrdFormatGuard {
  OrdColWriter::FormatOverride saved;

public:
  explicit OrdFormatGuard(OrdColWriter::FormatOverride value)
      : saved(OrdColWriter::setFormatOverrideForTests(value)) {}
  ~OrdFormatGuard() { OrdColWriter::setFormatOverrideForTests(saved); }
};

class OrdSortModeGuard {
  StringSortMode saved;
public:
  explicit OrdSortModeGuard(StringSortMode mode) : saved(SortField::setStringSortModeForTests(mode)) {}
  ~OrdSortModeGuard() { SortField::setStringSortModeForTests(saved); }
};

class OrdBulkMinHitsGuard {
  int32_t saved;

public:
  explicit OrdBulkMinHitsGuard(int32_t value)
      : saved(OrdColReader::setBulkMinHitsForTests(value)) {}
  ~OrdBulkMinHitsGuard() {
    OrdColReader::setBulkMinHitsForTests(saved);
  }
};

struct FacetOutput {
  std::vector<std::pair<std::string, int64_t>> buckets;
  int64_t missing = 0;
  bool operator==(const FacetOutput&) const = default;
};

std::string ordinalTerm(int32_t ord) {
  char buf[16];
  snprintf(buf, sizeof(buf), "%08d", ord);
  return buf;
}

void verifyPredictedShape(bool descending, bool jitter) {
  OrdFormatGuard guard(OrdColWriter::FormatOverride::PREDICTED);
  TestIndex index;
  TestField field(index, "shape_s");
  field.startIndexing();
  constexpr int32_t count = 4101;
  std::vector<int32_t> expected(count);
  for (int32_t doc = 0; doc < count; doc++) {
    int32_t value = descending ? count - 1 - doc : doc;
    if (jitter && (doc & 1) == 0 && doc + 1 < count) value++;
    else if (jitter && (doc & 1) != 0) value--;
    expected[doc] = value + 1;
    field.add(doc, ordinalTerm(value));
  }
  index.flush();
  field.startReading();
  for (int32_t doc = 0; doc < count; doc++) {
    ASSERT_EQ(doc, field.nextDoc());
    ASSERT_EQ(expected[doc], field.ord());
  }
  ASSERT_EQ(-1, field.nextDoc());
  EXPECT_EQ(field_parts::OrdMode::PREDICTED, field.fieldInfo().ordColumn()->mode);
  EXPECT_EQ(field_parts::OrdIndexing::DOC_ID, field.fieldInfo().ordColumn()->indexing);
  EXPECT_EQ(13, OrdColumnFormat::directWidth(field.fieldInfo().indexedTotals().numTerms, 1));
  if (!jitter) {
    EXPECT_EQ(0u, field.fieldInfo().ordColumn()->valuesBytes);
  }
}

std::vector<char> encodeDocOrds(int32_t count, uint8_t bits) {
  std::vector<char> encoded(LinearPack::byteSize((uint64_t)count, bits));
  LinearPack::Writer writer(encoded.data(), bits);
  for (int32_t doc = 0; doc < count; doc++) {
    writer.append((uint32_t)doc + 1);
  }
  writer.finish();
  return encoded;
}

} // namespace

class OrdColFormatTest : public LuxirTest {};

TEST_F(OrdColFormatTest, sortVerificationObservesFinishedOrdinals) {
  OrdFormatGuard direct(OrdColWriter::FormatOverride::DIRECT);
  TestIndex index;
  TestField field(index, "tag_s");
  field.startIndexing();
  field.add(1, "a");
  field.add(2, "b");
  index.flush();
  auto info = readDurableIndexInfo(index.dir);
  SegmentCore core(index.dir, info->segments[0].seg_id, info->segments[0].creator_epoch);
  auto& reader = core.rootReader();
  auto* record = reader.fieldInfo("tag_s");
  ASSERT_EQ(2, record->docsWithField);
  IndexSortKey key{"tag_s", IndexSortKey::Order::ASC, true, FieldType::STRING};
  EXPECT_EQ(1u, scanIndexSortPrefix(reader, std::span(&key, 1), 1u));
  auto values = core.slice(record->ordColumn()->values(), PartKind::COLUMN);
  std::memset(const_cast<char*>(values.data()), 0, values.size());
  EXPECT_EQ(0u, scanIndexSortPrefix(reader, std::span(&key, 1)));
  EXPECT_EQ(0u, scanIndexSortPrefix(reader, std::span(&key, 1), 1u));
}

TEST_F(OrdColFormatTest, sortCursorVisitsSparseOrdinalRowsOnce) {
  TestIndex index;
  TestField field(index, "tags_ss");
  field.startIndexing();
  constexpr int buckets = 4;
  for (int b = 0; b < buckets; ++b) field.addStrings(b * 65536 + 7, {"z", "a"});
  index.flush();
  index.initReader();
  auto& reader = index.reader->segments()[0].postingsReader();
  IndexSortKey key{"tags_ss", IndexSortKey::Order::ASC, false, FieldType::STRING};
  IndexSortKeyCursor cursor(reader, key);
  int present = 0;
  for (int doc = 0; doc < reader.maxDoc(); ++doc) {
    auto value = cursor.key(doc);
    if (value) {
      EXPECT_EQ(present * 65536 + 7, doc);
      EXPECT_EQ(1u, *value);
      ++present;
    }
  }
  EXPECT_EQ(buckets, present);
  EXPECT_EQ(buckets, cursor.ordinalAdvances());
}

TEST_F(OrdColFormatTest, directDocIdAndRankShapes) {
  OrdFormatGuard guard(OrdColWriter::FormatOverride::DIRECT);
  {
    TestIndex index;
    TestField field(index, "dense_s");
    field.startIndexing();
    for (int32_t doc = 0; doc < 10; doc++) {
      if (doc != 2 && doc != 7) field.add(doc, ordinalTerm(doc));
    }
    index.flush();
    field.startReading();
    ASSERT_EQ(0, field.nextDoc());
    EXPECT_EQ(field_parts::OrdMode::DIRECT, field.fieldInfo().ordColumn()->mode);
    EXPECT_EQ(field_parts::OrdIndexing::DOC_ID, field.fieldInfo().ordColumn()->indexing);
  }
  {
    TestIndex index;
    TestField field(index, "sparse_s");
    field.startIndexing();
    field.add(1, "a");
    field.add(20, "b");
    index.flush();
    field.startReading();
    ASSERT_EQ(1, field.nextDoc());
    EXPECT_EQ(field_parts::OrdMode::DIRECT, field.fieldInfo().ordColumn()->mode);
    EXPECT_EQ(field_parts::OrdIndexing::RANK, field.fieldInfo().ordColumn()->indexing);
  }
}

TEST_F(OrdColFormatTest, declaredMultiObservedSingleUsesDocIdWithoutMono) {
  OrdFormatGuard guard(OrdColWriter::FormatOverride::DIRECT);
  TestIndex index;
  TestField field(index, "tags_ss");
  field.startIndexing();
  field.addStrings(0, {"a"});
  field.addStrings(1, {"b"});
  index.flush();
  field.startReading();
  ASSERT_EQ(0, field.nextDoc());
  EXPECT_EQ(field_parts::OrdIndexing::DOC_ID, field.fieldInfo().ordColumn()->indexing);
  EXPECT_FALSE(field.fieldInfo().endValueRanks());
  ASSERT_FALSE(field.ordReader->multiValued());

  std::vector<int32_t> sortedDocs = {0, 1};
  int32_t calls = 0;
  OrdColReader::getSingleValues(field.currentSegment()->postingsReader(),
                               field.fieldInfo(), sortedDocs,
      [&](size_t inputIndex, int32_t doc, int32_t ord) {
        EXPECT_EQ((size_t)calls, inputIndex);
        EXPECT_EQ(calls, doc);
        EXPECT_EQ(calls + 1, ord);
        calls++;
      });
  EXPECT_EQ(2, calls);
}

TEST_F(OrdColFormatTest, columnShapeSeeksInAnyOrder) {
  TestIndex index;
  TestField field(index, "tags_ss");
  field.startIndexing();
  field.addStrings(1, {"a", "b"});
  field.addStrings(3, {"c"});
  field.addStrings(6, {"d", "e", "f"});
  index.flush();
  field.startReading();
  ASSERT_EQ(1, field.nextDoc());
  ColumnShape shape(field.currentSegment()->postingsReader(), field.fieldInfo());
  ASSERT_TRUE(shape.multiValued());
  ColumnShape::Cursor cursor(shape);
  auto count = [&](int32_t doc) { return cursor.seek(doc) ? cursor.count() : -1; };
  EXPECT_EQ(1, count(3));
  EXPECT_EQ(2, count(1));
  EXPECT_EQ(2, count(1));
  EXPECT_EQ(-1, count(2));
  EXPECT_EQ(-1, count(2));
  EXPECT_EQ(1, count(3));
  EXPECT_EQ(3, count(6));
  EXPECT_EQ(-1, count(5));
  EXPECT_EQ(3, count(6));

  TestIndex denseIndex;
  TestField dense(denseIndex, "tag_s");
  dense.startIndexing();
  for (int32_t doc = 0; doc < 3; doc++) dense.add(doc, "v");
  denseIndex.flush();
  dense.startReading();
  ASSERT_EQ(0, dense.nextDoc());
  ColumnShape denseShape(dense.currentSegment()->postingsReader(), dense.fieldInfo());
  ColumnShape::Cursor denseCursor(denseShape);
  EXPECT_TRUE(denseCursor.seek(2));
  EXPECT_TRUE(denseCursor.seek(0));
  EXPECT_EQ(1, denseCursor.count());
}

TEST_F(OrdColFormatTest, observedMultiUsesRankAndMono) {
  OrdFormatGuard guard(OrdColWriter::FormatOverride::DIRECT);
  TestIndex index;
  TestField field(index, "tags_ss");
  field.startIndexing();
  field.addStrings(0, {"a", "b"});
  field.addStrings(1, {"c"});
  index.flush();
  field.startReading();
  ASSERT_EQ(0, field.nextDoc());
  EXPECT_EQ(field_parts::OrdIndexing::RANK, field.fieldInfo().ordColumn()->indexing);
  EXPECT_TRUE(field.fieldInfo().endValueRanks());
  EXPECT_TRUE(field.ordReader->multiValued());
}

TEST_F(OrdColFormatTest, bitWidthOneAndThirtyTwoDecode) {
  {
    OrdFormatGuard guard(OrdColWriter::FormatOverride::DIRECT);
    TestIndex index;
    TestField field(index, "one_s");
    field.startIndexing();
    field.add(0, "a");
    field.add(1, "b");
    index.flush();
    field.startReading();
    ASSERT_EQ(0, field.nextDoc());
    EXPECT_EQ(1, OrdColumnFormat::directWidth(field.fieldInfo().indexedTotals().numTerms, 1));
    EXPECT_EQ(1, field.ord());
    ASSERT_EQ(1, field.nextDoc());
    EXPECT_EQ(2, field.ord());
  }

  std::vector<uint32_t> values = {0, 1, INT32_MAX, 42};
  std::vector<char> encoded(LinearPack::byteSize(values.size(), 32));
  LinearPack::Writer writer(encoded.data(), 32);
  for (uint32_t value : values) writer.append(value);
  writer.finish();
  OrdColReader reader(encoded.data(), (int32_t)values.size(), 32);
  for (int32_t doc = 0; doc < (int32_t)values.size(); doc++) {
    EXPECT_EQ((int32_t)values[doc], reader.ordAt(doc));
  }
}

TEST_F(OrdColFormatTest, arrayDomainAlwaysUsesPointOrds) {
  constexpr int32_t count = 1024;
  std::vector<char> encoded = encodeDocOrds(count, 11);
  OrdColReader reader(encoded.data(), count, 11);
  ArrDocSet domain(std::vector<int32_t>{0, 127, 128, 511, 512, 1023});
  OrdBulkMinHitsGuard threshold(0);
  OrdColReader::ForEachOrdStats stats;
  std::vector<std::pair<int32_t, int64_t>> seen;
  int64_t missing = 0;

  forEachOrdValue(&domain, reader, OrdMap::SegToGlobal::identity(), count,
      missing,
      [&](int32_t doc, int64_t ord) {
        seen.emplace_back(doc, ord);
      },
      &stats);

  ASSERT_EQ(domain.docs().size(), seen.size());
  for (auto [doc, ord] : seen) EXPECT_EQ(doc, ord);
  EXPECT_EQ(0, missing);
  EXPECT_EQ((int64_t)seen.size(), stats.pointLoads);
  EXPECT_EQ(0, stats.bulkLoads);
  EXPECT_EQ(0, stats.bulkBlocks);
}

TEST_F(OrdColFormatTest, docIdIndexedBitDomainChoosesPerBlockAtThreshold) {
  constexpr int32_t count = 256;
  std::vector<char> encoded = encodeDocOrds(count, 9);
  OrdColReader reader(encoded.data(), count, 9);
  ASSERT_TRUE(reader.docIdIndexed());
  RAMBitDocSet domain(count);
  for (int32_t doc : {0, 64, 127, 128, 129, 191, 255}) {
    domain.mutableBits().set(doc);
  }
  OrdBulkMinHitsGuard threshold(4);
  OrdColReader::ForEachOrdStats stats;
  std::vector<int32_t> seen;
  int64_t missing = 0;

  forEachOrdValue(&domain, reader, OrdMap::SegToGlobal::identity(), count,
      missing,
      [&](int32_t doc, int64_t ord) {
        EXPECT_EQ(doc, ord);
        seen.push_back(doc);
      },
      &stats);

  EXPECT_EQ((std::vector<int32_t>{0, 64, 127, 128, 129, 191, 255}), seen);
  EXPECT_EQ(0, missing);
  EXPECT_EQ(3, stats.pointLoads);
  EXPECT_EQ(4, stats.bulkLoads);
  EXPECT_EQ(1, stats.pointBlocks);
  EXPECT_EQ(1, stats.bulkBlocks);
}

TEST_F(OrdColFormatTest, bitDomainScalesThresholdForTailBlock) {
  constexpr int32_t count = 192;
  std::vector<char> encoded = encodeDocOrds(count, 8);
  OrdColReader reader(encoded.data(), count, 8);
  RAMBitDocSet domain(count);
  for (int32_t doc = 65; doc < 128; doc++) {
    domain.mutableBits().set(doc);
  }
  for (int32_t doc = 128; doc < 160; doc++) {
    domain.mutableBits().set(doc);
  }
  OrdBulkMinHitsGuard threshold(64);
  OrdColReader::ForEachOrdStats stats;
  std::vector<int32_t> seen;
  int64_t missing = 0;

  forEachOrdValue(&domain, reader, OrdMap::SegToGlobal::identity(), count,
      missing,
      [&](int32_t doc, int64_t ord) {
        EXPECT_EQ(doc, ord);
        seen.push_back(doc);
      },
      &stats);

  ASSERT_EQ(95, (int32_t)seen.size());
  EXPECT_EQ(65, seen.front());
  EXPECT_EQ(127, seen[62]);
  EXPECT_EQ(128, seen[63]);
  EXPECT_EQ(159, seen.back());
  EXPECT_EQ(63, stats.pointLoads);
  EXPECT_EQ(32, stats.bulkLoads);
  EXPECT_EQ(1, stats.pointBlocks);
  EXPECT_EQ(1, stats.bulkBlocks);
  EXPECT_EQ(0, missing);
}

TEST_F(OrdColFormatTest, rankIndexedArrayDomainAlwaysUsesPointOrds) {
  TestIndex index;
  TestField field(index, "tags_ss");
  field.startIndexing();
  field.addStrings(0, {"a", "b"});
  field.addStrings(2, {"c"});
  field.addStrings(5, {"d", "e", "f"});
  index.flush();
  field.startReading();
  ASSERT_EQ(0, field.nextDoc());
  ASSERT_EQ(field_parts::OrdIndexing::RANK, field.fieldInfo().ordColumn()->indexing);
  ASSERT_TRUE(field.ordReader->multiValued());

  ArrDocSet domain(std::vector<int32_t>{0, 1, 2, 4, 5});
  OrdBulkMinHitsGuard threshold(0);
  OrdColReader::ForEachOrdStats stats;
  std::vector<int32_t> seenDocs;
  int64_t missing = 0;

  forEachOrdValue(&domain, *field.ordReader, OrdMap::SegToGlobal::identity(),
      6, missing,
      [&](int32_t doc, int64_t ord) {
        EXPECT_GE(ord, 0);
        seenDocs.push_back(doc);
      },
      &stats);

  EXPECT_EQ((std::vector<int32_t>{0, 0, 2, 5, 5, 5}), seenDocs);
  EXPECT_EQ(2, missing);
  EXPECT_EQ(6, stats.pointLoads);
  EXPECT_EQ(0, stats.bulkLoads);
  EXPECT_EQ(0, stats.bulkBlocks);
}

TEST_F(OrdColFormatTest, rankIndexedBitAndAllDomainsKeepFixedBulkOrds) {
  TestIndex index;
  TestField field(index, "tags_ss");
  field.startIndexing();
  field.addStrings(0, {"a", "b"});
  field.addStrings(2, {"c"});
  field.addStrings(5, {"d", "e", "f"});
  index.flush();
  field.startReading();
  ASSERT_EQ(0, field.nextDoc());
  ASSERT_EQ(field_parts::OrdIndexing::RANK, field.fieldInfo().ordColumn()->indexing);
  ASSERT_TRUE(field.ordReader->multiValued());

  RAMBitDocSet domain(6);
  for (int32_t doc : {0, 1, 2, 4, 5}) {
    domain.mutableBits().set(doc);
  }
  OrdBulkMinHitsGuard threshold(0);
  OrdColReader::ForEachOrdStats stats;
  std::vector<int32_t> seenDocs;
  int64_t missing = 0;

  forEachOrdValue(&domain, *field.ordReader, OrdMap::SegToGlobal::identity(),
      6, missing,
      [&](int32_t doc, int64_t ord) {
        EXPECT_GE(ord, 0);
        seenDocs.push_back(doc);
      },
      &stats);

  EXPECT_EQ((std::vector<int32_t>{0, 0, 2, 5, 5, 5}), seenDocs);
  EXPECT_EQ(2, missing);
  EXPECT_EQ(0, stats.pointLoads);
  EXPECT_EQ(6, stats.bulkLoads);
  EXPECT_EQ(0, stats.pointBlocks);
  EXPECT_EQ(0, stats.bulkBlocks);

  stats = {};
  seenDocs.clear();
  missing = 0;
  forEachOrdValue(nullptr, *field.ordReader, OrdMap::SegToGlobal::identity(),
      6, missing,
      [&](int32_t doc, int64_t ord) {
        EXPECT_GE(ord, 0);
        seenDocs.push_back(doc);
      },
      &stats);

  EXPECT_EQ((std::vector<int32_t>{0, 0, 2, 5, 5, 5}), seenDocs);
  EXPECT_EQ(3, missing);
  EXPECT_EQ(0, stats.pointLoads);
  EXPECT_EQ(6, stats.bulkLoads);
  EXPECT_EQ(0, stats.pointBlocks);
  EXPECT_EQ(0, stats.bulkBlocks);
}

// The batched walk produces, for every column and domain shape, exactly the
// values and missing count a per-doc read finds: docid and rank indexing,
// direct and predicted formats, a multi-valued doc whose values straddle
// batches, array / bitset / all-docs domains and the complements of each,
// with every 128-doc block decoded by point, by the default policy, and in
// bulk.
TEST_F(OrdColFormatTest, batchedOrdWalkMatchesPerDocValues) {
  constexpr int32_t numDocs = 1100;
  constexpr int32_t straddleDoc = 301;
  enum class Shape { DOCID, RANK, MULTI };
  for (auto format : {OrdColWriter::FormatOverride::DIRECT,
                      OrdColWriter::FormatOverride::PREDICTED}) {
    for (Shape shape : {Shape::DOCID, Shape::RANK, Shape::MULTI}) {
      SCOPED_TRACE(::testing::Message()
                   << "format=" << (int)format << " shape=" << (int)shape);
      OrdFormatGuard guard(format);
      TestIndex index;
      TestField field(index, shape == Shape::MULTI ? "f_ss" : "f_s");
      field.startIndexing();
      for (int32_t doc = 0; doc < numDocs; doc++) {
        if (shape == Shape::DOCID) {
          if (doc % 9 != 4) field.add(doc, ordinalTerm((doc * 37) % 500));
        } else if (shape == Shape::RANK) {
          if (doc % 11 == 0) field.add(doc, ordinalTerm((doc * 37) % 500));
        } else if (doc == straddleDoc || doc % 5 != 0) {
          int32_t count = doc == straddleDoc ? 400 : 1 + doc % 4;
          std::vector<std::string> terms;
          for (int32_t j = 0; j < count; j++) {
            terms.push_back(ordinalTerm((doc * 7 + j * 13) % 997));
          }
          field.addStrings(doc, std::vector<std::string_view>(
                                    terms.begin(), terms.end()));
        }
      }
      index.flush();
      field.startReading();
      ASSERT_GE(field.nextDoc(), 0);
      ASSERT_EQ(shape == Shape::DOCID ? field_parts::OrdIndexing::DOC_ID
                                      : field_parts::OrdIndexing::RANK,
                field.fieldInfo().ordColumn()->indexing);
      ASSERT_EQ(format == OrdColWriter::FormatOverride::PREDICTED,
                field.fieldInfo().ordColumn()->mode == field_parts::OrdMode::PREDICTED);
      ASSERT_EQ(shape == Shape::MULTI, field.ordReader->multiValued());
      PostingsReader& postings = field.currentSegment()->postingsReader();
      int32_t maxDoc = postings.maxDoc();
      OrdColReader& reader = *field.ordReader;

      using Values = std::vector<std::pair<int32_t, int64_t>>;
      auto expected = [&](const std::vector<int32_t>& docs, int64_t& missing) {
        Values values;
        missing = docs.size();
        if (!reader.multiValued()) {
          OrdColReader::getSingleValues(postings, field.fieldInfo(), docs, [&](size_t, int32_t doc, int32_t ord) {
            values.emplace_back(doc, (int64_t)ord - 1);
            --missing;
          });
        } else {
          OrdColReader::BulkOrds ordinals(reader);
          for (int32_t doc : docs) {
            int32_t rank = reader.docsReader().rankOf(doc);
            if (rank < 0) continue;
            auto [first, end] = reader.getStartEndValueRank(rank);
            for (auto i = first; i < end; ++i) values.emplace_back(doc, (int64_t)ordinals.valueAt(i) - 1);
            --missing;
          }
        }
        return values;
      };

      std::vector<std::vector<int32_t>> domains = {{}, {}, {}, {}};
      for (int32_t doc = 0; doc < maxDoc; doc++) {
        if (doc % 7 == 1 || doc == straddleDoc) domains[0].push_back(doc);
        if (doc % 3 != 2) domains[1].push_back(doc);
        if (doc % 13 == 0 || doc == straddleDoc) domains[2].push_back(doc);
        if (doc % 10 != 3) domains[3].push_back(doc);
      }
      for (int32_t minHits : {0, OrdColReader::DEFAULT_BULK_MIN_HITS,
                              (int32_t)OrdColReader::BULK_SIZE}) {
        OrdBulkMinHitsGuard threshold(minHits);
        auto walk = [&](DocSet* domain, const std::vector<int32_t>& walked,
                        bool complement) {
          SCOPED_TRACE(::testing::Message()
                       << "minHits=" << minHits << " walked=" << walked.size()
                       << " complement=" << complement);
          Values got;
          int64_t missing = 0;
          auto collect = [&](int32_t doc, int64_t ord) {
            got.emplace_back(doc, ord);
          };
          if (complement) {
            DomainView view(domain, maxDoc);
            RequestMemTracker tracker(SIZE_MAX);
            forEachComplementOrdValue(view, index.pool, reader, missing,
                                      tracker, "ord walk", collect);
          } else {
            forEachOrdValue(domain, reader, OrdMap::SegToGlobal::identity(),
                            maxDoc, missing, collect);
          }
          int64_t expectedMissing = 0;
          EXPECT_EQ(expected(walked, expectedMissing), got);
          EXPECT_EQ(expectedMissing, missing);
        };

        std::vector<int32_t> all(maxDoc);
        std::iota(all.begin(), all.end(), 0);
        walk(nullptr, all, false);
        for (size_t i = 0; i < domains.size(); i++) {
          const std::vector<int32_t>& docs = domains[i];
          std::vector<int32_t> complementDocs;
          std::set_difference(all.begin(), all.end(), docs.begin(), docs.end(),
                              std::back_inserter(complementDocs));
          RAMBitDocSet bits(maxDoc);
          for (int32_t doc : docs) bits.mutableBits().set(doc);
          ArrDocSet array{std::vector<int32_t>(docs)};
          // Array and bitset domains of the same docs walk alike.
          walk(&array, docs, false);
          walk(&bits, docs, false);
          walk(&array, complementDocs, true);
          walk(&bits, complementDocs, true);
        }
      }
    }
  }
}

TEST_F(OrdColFormatTest, predictedAscendingDescendingAndJitterWithTailBlock) {
  verifyPredictedShape(false, false);
  verifyPredictedShape(true, false);
  verifyPredictedShape(false, true);
}

TEST_F(OrdColFormatTest, directAndPredictedFacetsMatch) {
  CollectionHelper helper;
  auto run = [&](const std::vector<Doc>& docs, std::string_view field,
                 OrdColWriter::FormatOverride format) {
    OrdFormatGuard guard(format);
    helper.clear();
    helper.indexAll(docs, UpdateMessage::COMMIT);
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& top = req->topDocs("q").countLimit().allQuery();
    auto& facet = top.facet("f", field).limit(-1);
    std::get<luxir::api::FieldFacet>(facet.rawOp().kind).missing = true;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->toString();
    const auto* result = req->docList("q")->ops.at("f")->facetResult();
    const auto& ids = std::get<luxir::api::ColStr>(result->bucket_ids->kind).v;
    FacetOutput out;
    for (size_t i = 0; i < ids.size(); i++) {
      out.buckets.emplace_back(ids[i], result->counts[i]);
    }
    out.missing = result->missing.value_or(0);
    return out;
  };

  std::vector<std::pair<std::vector<Doc>, std::string>> shapes;
  std::vector<Doc> dense;
  std::vector<Doc> mid;
  std::vector<Doc> sparse;
  std::vector<Doc> multi;
  for (int32_t i = 0; i < 10; i++) {
    std::string id = std::to_string(i);
    std::string value(1, (char)('a' + i % 5));
    dense.push_back(flatdoc("id", id, "cat_s", value));
    mid.push_back(i < 6 ? flatdoc("id", id, "cat_s", value)
                         : flatdoc("id", id));
    sparse.push_back(i < 3 ? flatdoc("id", id, "cat_s", value)
                            : flatdoc("id", id));
    multi.push_back(i < 7
        ? flatdoc("id", id, "cat_ss",
                  std::vector<std::string>{value, std::string(1, (char)('f' + i % 3))})
        : flatdoc("id", id));
  }
  shapes.emplace_back(std::move(dense), "cat_s");
  shapes.emplace_back(std::move(mid), "cat_s");
  shapes.emplace_back(std::move(sparse), "cat_s");
  shapes.emplace_back(std::move(multi), "cat_ss");
  for (const auto& [docs, field] : shapes) {
    EXPECT_EQ(run(docs, field, OrdColWriter::FormatOverride::DIRECT),
              run(docs, field, OrdColWriter::FormatOverride::PREDICTED));
  }
}

TEST_F(OrdColFormatTest, directAndPredictedFacetsMatchAcrossBlocksAndSparseDomain) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  constexpr int32_t count = 9'013;
  docs.reserve(count);
  for (int32_t doc = 0; doc < count; doc++) {
    std::string id = ordinalTerm(doc);
    std::string value = ordinalTerm((doc * 37) % 1'003);
    docs.push_back(doc % 97 == 0
        ? flatdoc("id_s", id, "cat_s", value, "gate_s", "yes")
        : flatdoc("id_s", id, "cat_s", value));
  }

  auto run = [&](OrdColWriter::FormatOverride format) {
    OrdFormatGuard guard(format);
    helper.clear();
    EXPECT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& top = req->topDocs("q").countLimit().limit(10);
    top.rawQuery() = qb::match(top.mr(), "gate_s", "yes");
    auto& facet = top.facet("f", "cat_s").limit(-1);
    std::get<luxir::api::FieldFacet>(facet.rawOp().kind).missing = true;
    req->execute(false);
    EXPECT_OK(req);
    EXPECT_EQ(93, req->getMatchCount());
    const auto* result = req->docList("q")->ops.at("f")->facetResult();
    const auto& ids = std::get<luxir::api::ColStr>(result->bucket_ids->kind).v;
    FacetOutput out;
    for (size_t i = 0; i < ids.size(); i++) {
      out.buckets.emplace_back(ids[i], result->counts[i]);
    }
    out.missing = result->missing.value_or(0);
    return out;
  };

  EXPECT_EQ(run(OrdColWriter::FormatOverride::DIRECT),
            run(OrdColWriter::FormatOverride::PREDICTED));
}

TEST_F(OrdColFormatTest, automaticSelectionRequiresBothSavingsGates) {
  {
    TestIndex index;
    TestField field(index, "small_s");
    field.startIndexing();
    for (int32_t doc = 0; doc < 100; doc++) field.add(doc, ordinalTerm(doc));
    index.flush();
    field.startReading();
    ASSERT_EQ(0, field.nextDoc());
    EXPECT_EQ(field_parts::OrdMode::DIRECT, field.fieldInfo().ordColumn()->mode);
  }
  {
    TestIndex index;
    TestField field(index, "large_s");
    field.startIndexing();
    for (int32_t doc = 0; doc < 4101; doc++) field.add(doc, ordinalTerm(doc));
    index.flush();
    field.startReading();
    ASSERT_EQ(0, field.nextDoc());
    EXPECT_EQ(field_parts::OrdMode::PREDICTED, field.fieldInfo().ordColumn()->mode);
  }
}

TEST_F(OrdColFormatTest, mergeOrdTermSafetyMargin) {
  EXPECT_TRUE(MergeCostModel::ordTermsFit(0, MergeCostModel::MAX_MERGED_ORD_TERMS));
  EXPECT_FALSE(MergeCostModel::ordTermsFit(MergeCostModel::MAX_MERGED_ORD_TERMS, 1));
  EXPECT_FALSE(MergeCostModel::ordTermsFit(0, -1));
}

TEST_F(OrdColFormatTest, mergeDocCountSafetyMargin) {
  EXPECT_TRUE(MergeCostModel::docsFit(0, PostingsReader::MAX_SEGMENT_DOCS));
  EXPECT_FALSE(MergeCostModel::docsFit(PostingsReader::MAX_SEGMENT_DOCS, 1));
  EXPECT_FALSE(MergeCostModel::docsFit(0, -1));
  EXPECT_TRUE(MergeCostModel::docsFit(
      PostingsReader::MAX_SEGMENT_DOCS - 5, 5));
}

TEST_F(OrdColFormatTest, mergeVectorCountFitsOverlayIds) {
  static_assert(MergeCostModel::MAX_SEGMENT_VECTORS == std::numeric_limits<uint32_t>::max());
  EXPECT_TRUE(MergeCostModel::vectorsFit(0, MergeCostModel::MAX_SEGMENT_VECTORS));
  EXPECT_FALSE(MergeCostModel::vectorsFit(MergeCostModel::MAX_SEGMENT_VECTORS, 1));
  EXPECT_FALSE(MergeCostModel::vectorsFit(0, -1));
  // A multi-valued field passes the cap well before the doc cap.
  EXPECT_FALSE(MergeCostModel::vectorsFit(4LL * PostingsReader::MAX_SEGMENT_DOCS, 1LL << 30));
}

TEST_F(OrdColFormatTest, stringSortMissingLastAcrossSegmentsBothDirections) {
  OrdFormatGuard guard(OrdColWriter::FormatOverride::PREDICTED);
  CollectionHelper helper;
  helper.index(flatdoc("id_s", "doc1", "name_s", "c"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "doc2"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "doc3", "name_s", "a"), UpdateMessage::COMMIT);
  helper.index(flatdoc("id_s", "doc4", "name_s", "b"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "doc5"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "doc6", "name_s", "d"), UpdateMessage::COMMIT);

  auto sortedIds = [&](qb::SortDir direction) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& top = req->topDocs("q").countLimit().allQuery().limit(10)
        .fields({"id_s", "name_s"});
    qb::sort(top, "name_s", direction);
    req->execute(false);
    EXPECT_OK(req);
    const auto& ids = std::get<luxir::api::ColStr>(
        req->docList("q")->columns.at("id_s").kind).v;
    return std::vector<std::string>(ids.begin(), ids.end());
  };

  EXPECT_EQ((std::vector<std::string>{"doc3", "doc4", "doc1", "doc6", "doc2", "doc5"}),
            sortedIds(qb::ASC));
  EXPECT_EQ((std::vector<std::string>{"doc6", "doc1", "doc4", "doc3", "doc2", "doc5"}),
            sortedIds(qb::DESC));
}

TEST_F(OrdColFormatTest, predictedInputSegmentsMergeWithFacetAndSortParity) {
  OrdFormatGuard guard(OrdColWriter::FormatOverride::PREDICTED);
  CollectionHelper helper;
  for (int32_t segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int32_t i = 0; i < 300; i++) {
      int32_t doc = segment * 300 + i;
      docs.push_back(flatdoc("id_s", ordinalTerm(doc),
                             "cat_s", ordinalTerm((doc * 13) % 41),
                             "sort_s", ordinalTerm((doc * 173) % 607)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  struct Snapshot {
    FacetOutput facet;
    std::vector<std::string> sortedIds;
    bool operator==(const Snapshot&) const = default;
  };
  auto snapshot = [&]() {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& top = req->topDocs("q").countLimit().allQuery().limit(100)
        .fields({"id_s", "sort_s"});
    qb::sort(top, "sort_s", qb::ASC);
    auto& facet = top.facet("f", "cat_s").limit(-1);
    std::get<luxir::api::FieldFacet>(facet.rawOp().kind).missing = true;
    req->execute(false);
    EXPECT_OK(req);

    Snapshot out;
    const auto* facetResult = req->docList("q")->ops.at("f")->facetResult();
    const auto& bucketIds =
        std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind).v;
    for (size_t i = 0; i < bucketIds.size(); i++) {
      out.facet.buckets.emplace_back(bucketIds[i], facetResult->counts[i]);
    }
    out.facet.missing = facetResult->missing.value_or(0);
    const auto& ids = std::get<luxir::api::ColStr>(
        req->docList("q")->columns.at("id_s").kind).v;
    out.sortedIds.assign(ids.begin(), ids.end());
    return out;
  };

  Snapshot before = snapshot();
  CollectionHelper::UpdateBuilder request;
  request.commit(true, 1);
  ASSERT_TRUE(helper.submit(request).success);
  EXPECT_EQ(before, snapshot());
}

TEST_F(OrdColFormatTest, indexedStringModesPreserveValuesAndSelectExtrema) {
  for (auto format : {OrdColWriter::FormatOverride::DIRECT, OrdColWriter::FormatOverride::PREDICTED}) {
    OrdFormatGuard guard(format);
    for (bool array : {false, true}) {
      CollectionHelper helper;
      helper.clear();
      SchemaBuilder schema;
      auto& field = schema.field("value");
      field.type = api::FieldDef::FieldClass::STRING;
      field.multi = array ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
      schema.normalizer(field, {"nfkc_cf"});
      schema.set(helper.collection());
      ASSERT_TRUE(helper.index(flatdoc("id", "a", "value", vecs("Z", "b", "B", "", "a"),
                                      "ref_ss", vecs("z", "b", "", "a")), UpdateMessage::NO_COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("id", "gone", "value", vecs("zz", "zz"), "ref_ss", vecs("zz")), UpdateMessage::COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("id", "b", "value", vecs("y", "m", "y"),
                                      "ref_ss", vecs("y", "m")), UpdateMessage::NO_COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("id", "c", "value", "q", "ref_ss", "q"), UpdateMessage::NO_COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("id", "d", "value", vecs()), UpdateMessage::NO_COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("id", "e"), UpdateMessage::COMMIT).success);
      ASSERT_TRUE(helper.deleteById("gone", UpdateMessage::COMMIT).success);
      for (int merge = 0; merge < 2; merge++) {
        auto req = localReq(helper.getSearchEngine());
        auto& top = req->collection("main").topDocs("q").allQuery().limit(-1).fields({"id", "value"});
        qb::sort(top, "id", qb::ASC);
        req->execute(false);
        ASSERT_OK(req);
        const auto& rows = std::get<api::ArrArrStr>(req->docList("q")->columns.at("value").kind).v;
        ASSERT_EQ(5u, rows.size());
        EXPECT_EQ(array ? (std::vector<std::string>{"z", "b", "b", "", "a"})
                        : (std::vector<std::string>{"", "a", "b", "z"}),
                  std::vector<std::string>(rows[0].v.begin(), rows[0].v.end()));
        EXPECT_EQ(array ? (std::vector<std::string>{"y", "m", "y"})
                        : (std::vector<std::string>{"m", "y"}),
                  std::vector<std::string>(rows[1].v.begin(), rows[1].v.end()));
        EXPECT_EQ("q", rows[2].v[0]);
        EXPECT_TRUE(rows[3].v.empty());
        EXPECT_TRUE(rows[4].v.empty());
        for (auto sortMode : {StringSortMode::SEGMENT, StringSortMode::GLOBAL})
        for (bool parallel : {false, true}) for (auto dir : {qb::ASC, qb::DESC}) for (int limit : {2, -1}) {
          OrdSortModeGuard sortGuard(sortMode);
          auto run = [&](std::string_view name) {
            auto sorted = localReq(helper.getSearchEngine());
            auto& docs = sorted->collection("main").topDocs("q").allQuery().limit(limit).fields({"id"});
            qb::sort(docs, name, dir);
            sorted->execute(parallel);
            EXPECT_TRUE(sorted->ok()) << sorted->errorMsg();
            auto ids = std::get<api::ColStr>(sorted->docList("q")->columns.at("id").kind).v;
            return std::vector<std::string>(ids.begin(), ids.end());
          };
          EXPECT_EQ(run("ref_ss"), run("value"));
        }
        auto match = localReq(helper.getSearchEngine());
        match->collection("main").topDocs("q").matchQuery("value", "b").countLimit();
        match->topDocs("exists").existsQuery("value").countLimit();
        match->execute(false);
        ASSERT_OK(match);
        EXPECT_EQ(1, match->getMatchCount("q"));
        EXPECT_EQ(3, match->getMatchCount("exists"));
        auto scores = localReq(helper.getSearchEngine());
        scores->collection("main").topDocs("value").matchQuery("value", "b").getScores();
        scores->topDocs("reference").matchQuery("ref_ss", "b").getScores();
        scores->execute(false);
        ASSERT_OK(scores);
        auto scoreOf = [&](std::string_view op) {
          return std::get<api::ColFloat>(scores->docList(op)->columns.at("_score_").kind).v[0];
        };
        EXPECT_FLOAT_EQ(scoreOf("reference"), scoreOf("value"));
        auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
        for (auto& segment : reader->segments()) if (auto* info = segment.postingsReader().fieldInfo("value")) {
          EXPECT_EQ(array, (info->flags & FieldType::MULTI_ARRAY) != 0);
          EXPECT_EQ(format == OrdColWriter::FormatOverride::PREDICTED,
                    info->ordColumn()->mode == field_parts::OrdMode::PREDICTED);
        }
        if (!merge) {
          CollectionHelper::UpdateBuilder update;
          update.commit(true, 1);
          ASSERT_TRUE(helper.submit(update).success);
        }
      }
    }
  }
}

TEST_F(OrdColFormatTest, indexedStringMixedModesMergeKeepsSurvivingSequences) {
  CollectionHelper helper;
  auto setMode = [&](bool array) {
    SchemaBuilder schema;
    auto& f = schema.field("value");
    f.type = api::FieldDef::FieldClass::STRING;
    f.multi = array ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
    schema.set(helper.collection());
  };
  setMode(true);
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "value", vecs("z", "a", "z")), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "gone", "value", vecs("x", "b", "x")), UpdateMessage::COMMIT).success);
  setMode(false);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "value", vecs("y", "b", "y")), UpdateMessage::COMMIT).success);
  setMode(true);
  ASSERT_TRUE(helper.index(flatdoc("id", "missing"), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "c", "value", ""), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("gone", UpdateMessage::COMMIT).success);
  for (int merge = 0; merge < 2; merge++) {
    auto req = localReq(helper.getSearchEngine());
    auto& docs = req->collection("main").topDocs("q").allQuery().fields({"id", "value"});
    qb::sort(docs, "id", qb::ASC);
    req->execute(false);
    ASSERT_OK(req);
    const auto& rows = std::get<api::ArrArrStr>(req->docList("q")->columns.at("value").kind).v;
    ASSERT_EQ(4u, rows.size());
    EXPECT_EQ((std::vector<std::string>{"z", "a", "z"}), std::vector<std::string>(rows[0].v.begin(), rows[0].v.end()));
    EXPECT_EQ((std::vector<std::string>{"b", "y"}), std::vector<std::string>(rows[1].v.begin(), rows[1].v.end()));
    ASSERT_EQ(1u, rows[2].v.size());
    EXPECT_EQ("", rows[2].v[0]);
    EXPECT_TRUE(rows[3].v.empty());
    if (!merge) {
      CollectionHelper::UpdateBuilder update;
      update.commit(true, 1);
      ASSERT_TRUE(helper.submit(update).success);
    }
  }
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  EXPECT_NE(0, reader->segments()[0].postingsReader().fieldInfo("value")->flags & FieldType::MULTI_ARRAY);
}

// Multi-valued SET ord columns merge by replaying the source columns through
// term ord maps, here across single- and multi-valued sources with a delete.
TEST_F(OrdColFormatTest, setMergeReplaysSourceColumns) {
  CollectionHelper helper;
  helper.clear();
  SchemaBuilder schema;
  auto& field = schema.field("value");
  field.type = api::FieldDef::FieldClass::STRING;
  field.multi = api::FieldDef::MultiMode::SET;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "value", vecs("z", "b", "a")), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "gone", "value", vecs("x", "b")), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "value", "y"), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "c"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "d", "value", vecs("c", "y", "b")), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("gone", UpdateMessage::COMMIT).success);

  CollectionHelper::UpdateBuilder update;
  update.commit(true, 1);
  ASSERT_TRUE(helper.submit(update).success);

  auto req = localReq(helper.getSearchEngine());
  auto& top = req->collection("main").topDocs("q").allQuery().limit(-1).fields({"id", "value"});
  qb::sort(top, "id", qb::ASC);
  req->execute(false);
  ASSERT_OK(req);
  const auto& rows = std::get<api::ArrArrStr>(req->docList("q")->columns.at("value").kind).v;
  std::vector<std::vector<std::string>> values;
  for (const auto& row : rows) values.emplace_back(row.v.begin(), row.v.end());
  EXPECT_EQ((std::vector<std::vector<std::string>>{{"a", "b", "z"}, {"y"}, {}, {"b", "c", "y"}}), values);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  EXPECT_EQ(0, reader->segments()[0].postingsReader().fieldInfo("value")->flags & FieldType::MULTI_ARRAY);
}

// Replay merges spill their term ord maps to scratch files past a threshold;
// SET and ARRAY columns read back the same either way. RAM-only storage has no
// private temps and keeps the maps on the heap whatever the threshold.
TEST_F(OrdColFormatTest, replayOrdMapsSpillMatchesHeap) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-ordmaps-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  for (bool array : {false, true}) {
    std::vector<std::vector<std::vector<std::string>>> results;
    for (auto [spill, disk] : {std::pair{false, true}, std::pair{true, true}, std::pair{true, false}}) {
      LuxirConfig config;
      config.store.backend = disk ? "fs" : "ram";
      config.store.data_dir = (path / (std::to_string(array) + std::to_string(spill))).string();
      LuxirNode node(config);
      CollectionHelper helper(node);
      SchemaBuilder schema;
      auto& field = schema.field("value");
      field.type = api::FieldDef::FieldClass::STRING;
      field.multi = array ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
      schema.set(helper.collection());
      helper.getIndexWriter()->ordMapSpillMinBytes = spill ? 1 : INT64_MAX;
      std::atomic<int> spilled = 0, replays = 0;
      Signal::listen("mergeOrdColumnByReplay", [&](void*, void* b, void*) -> void* {
        replays++;
        spilled += *(bool*)b;
        return nullptr;
      });
      ASSERT_TRUE(helper.index(flatdoc("id", "a", "value", vecs("z", "b", "z")), UpdateMessage::NO_COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("id", "gone", "value", vecs("x")), UpdateMessage::COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("id", "b", "value", vecs("y", "b")), UpdateMessage::NO_COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("id", "c"), UpdateMessage::COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("id", "d", "value", vecs("c", "a", "y")), UpdateMessage::COMMIT).success);
      ASSERT_TRUE(helper.deleteById("gone", UpdateMessage::COMMIT).success);
      CollectionHelper::UpdateBuilder update;
      update.commit(true, 1);
      ASSERT_TRUE(helper.submit(update).success);
      Signal::unlisten("mergeOrdColumnByReplay");
      EXPECT_LT(0, replays.load());
      EXPECT_EQ(spill && disk ? replays.load() : 0, spilled.load());

      auto req = localReq(helper.getSearchEngine());
      auto& top = req->collection("main").topDocs("q").allQuery().limit(-1).fields({"id", "value"});
      qb::sort(top, "id", qb::ASC);
      req->execute(false);
      ASSERT_OK(req);
      auto& values = results.emplace_back();
      for (const auto& row : std::get<api::ArrArrStr>(req->docList("q")->columns.at("value").kind).v) {
        values.emplace_back(row.v.begin(), row.v.end());
      }
    }
    EXPECT_EQ(results[0], results[1]);
    EXPECT_EQ(results[0], results[2]);
    EXPECT_EQ(array ? (std::vector<std::vector<std::string>>{{"z", "b", "z"}, {"y", "b"}, {}, {"c", "a", "y"}})
                    : (std::vector<std::vector<std::string>>{{"b", "z"}, {"b", "y"}, {}, {"a", "c", "y"}}),
              results[1]);
  }
}

// column: false keeps an indexed string's postings and docs-with-field set
// (exists, scoring) but writes no ord column, at flush or merge.
TEST_F(OrdColFormatTest, indexedStringWithoutColumnKeepsPostingsOnly) {
  CollectionHelper helper;
  helper.clear();
  SchemaBuilder schema;
  auto& field = schema.field("cells");
  field.type = api::FieldDef::FieldClass::STRING;
  field.multi = api::FieldDef::MultiMode::SET;
  field.column = false;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "cells", vecs("x", "y")), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "none"), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "gone", "cells", vecs("y")), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "cells", vecs("y", "z")), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("gone", UpdateMessage::COMMIT).success);
  for (int merge = 0; merge < 2; merge++) {
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    int32_t withField = 0;
    int64_t postings = 0;
    for (auto& segment : reader->segments()) if (auto* info = segment.postingsReader().fieldInfo("cells")) {
      EXPECT_FALSE(info->hasColumn());
      EXPECT_EQ(0, info->flags & FieldType::COLUMN_STORED);
      ASSERT_TRUE(info->terms());
      postings += info->indexedTotals().sumDocFreq;
      withField += info->docsWithField;
    }
    EXPECT_EQ(merge ? 4 : 5, postings);
    EXPECT_EQ(merge ? 2 : 3, withField);  // the deleted doc leaves at merge
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("y").matchQuery("cells", "y").countLimit();
    req->topDocs("exists").existsQuery("cells").countLimit();
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(2, req->getMatchCount("y"));
    EXPECT_EQ(2, req->getMatchCount("exists"));
    auto facet = localReq(helper.getSearchEngine());
    facet->collection("main").topDocs("q").allQuery().facet("f", "cells");
    facet->execute(false);
    EXPECT_FALSE(facet->ok());
    if (!merge) {
      CollectionHelper::UpdateBuilder update;
      update.commit(true, 1);
      ASSERT_TRUE(helper.submit(update).success);
    }
  }
}

// Dropping the column is a schema change merges can honor; adding one is not,
// since segments written without it hold only the postings.
TEST_F(OrdColFormatTest, indexedStringColumnCanBeDroppedButNotAdded) {
  CollectionHelper helper;
  helper.clear();
  auto setColumn = [&](bool column) {
    SchemaBuilder schema;
    auto& field = schema.field("tag");
    field.type = api::FieldDef::FieldClass::STRING;
    field.column = column;
    schema.set(helper.collection());
  };
  setColumn(true);
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "tag", "old"), UpdateMessage::COMMIT).success);
  setColumn(false);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "tag", "new"), UpdateMessage::COMMIT).success);
  EXPECT_THROW(setColumn(true), SchemaError);

  CollectionHelper::UpdateBuilder update;
  update.commit(true, 1);
  ASSERT_TRUE(helper.submit(update).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  EXPECT_FALSE(reader->segments()[0].postingsReader().fieldInfo("tag")->hasColumn());
  auto exists = localReq(helper.getSearchEngine());
  exists->collection("main").topDocs("q").existsQuery("tag").countLimit();
  exists->execute(false);
  ASSERT_OK(exists);
  EXPECT_EQ(2, exists->getMatchCount("q"));
}

TEST_F(OrdColFormatTest, arrayDocumentDedupChargesReusesAndReleasesScratch) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& field = schema.field("values");
  field.type = api::FieldDef::FieldClass::STRING;
  field.multi = api::FieldDef::MultiMode::ARRAY;
  schema.set(helper.collection());
  std::vector<std::string> values;
  for (int i = 0; i < 256; i++) values.push_back(std::to_string(i));
  auto repeats = values;
  values.insert(values.end(), repeats.begin(), repeats.end());
  ASSERT_TRUE(helper.indexAll({flatdoc("values", values), flatdoc("values", values)}, UpdateMessage::COMMIT).success);
  auto index = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = index->segments()[0];
  const auto& columnInfo = *segment.postingsReader().fieldInfo("values");
  OrdColReader column(segment.postingsReader(), columnInfo);
  for (size_t ceiling : {SIZE_MAX, size_t{1}}) {
    RequestMemTracker tracker(ceiling);
    {
      OrdValueBatches values(nullptr, column, OrdMap::SegToGlobal::identity(), segment.maxDoc(), false, nullptr);
      DistinctOrdValueBatches distinct(values, tracker, "values");
      OrdValueBatches::Batch batch;
      if (ceiling == 1) {
        EXPECT_THROW(distinct.next(batch), ResourceExhaustedError);
      } else {
        size_t peak = 0;
        int count = 0;
        while (distinct.next(batch)) {
          count += batch.size;
          EXPECT_GT(tracker.bytes(), 0u);
          if (peak == 0) peak = tracker.peak();
          EXPECT_EQ(peak, tracker.peak());
        }
        EXPECT_EQ(512, count);
      }
    }
    EXPECT_EQ(0u, tracker.bytes());
  }
}

TEST_F(OrdColFormatTest, pointWindowsMatchWholeColumn) {
  using Format = OrdColWriter::FormatOverride;
  for (auto format : {Format::DIRECT, Format::PREDICTED}) {
    OrdFormatGuard guard(format);
    CollectionHelper helper;
    helper.clear();
    constexpr int32_t count = 4101;
    std::vector<Doc> docs;
    for (int32_t doc = 0; doc < count * 3; ++doc) {
      auto row = flatdoc("id", ordinalTerm(doc));
      if (doc % 3 == 1) {
        int32_t index = doc / 3;
        int32_t key = index < 4096 && index % 4 < 2 ? index ^ 1 : index;
        row.emplace_back("sparse_s", ordinalTerm(key));
        row.emplace_back("linear_s", ordinalTerm(index));
      }
      docs.push_back(std::move(row));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    auto& postings = reader->segments().front().postingsReader();
    auto& core = postings.core();
    for (const char* name : {"sparse_s", "linear_s"}) {
      const auto& field = *postings.fieldInfo(name);
      EXPECT_EQ(field_parts::OrdIndexing::RANK, field.ordColumn()->indexing);
      EXPECT_FALSE(OrdColReader::Points::addressableByDoc(field, postings.maxDoc()));
      OrdColReader whole(postings, field);
      OrdColReader::Points points(field, core, postings.maxDoc());
      EXPECT_FALSE(points.allDocsPresent());
      EXPECT_TRUE(points.positiveEntries());
      EXPECT_EQ(format == Format::PREDICTED, points.hasBlockRecords());
      auto docFor = [](int64_t index) { return (int32_t)index * 3 + 1; };
      if (points.hasBlockRecords()) {
        auto metadata = core.slice(points.metadataSlice(), PartKind::COLUMN_INDEX);
        auto predictions = points.bindMetadata(metadata);
        EXPECT_THROW(points.bindMetadata(metadata.first(metadata.size() - 1)), SegmentCorruptError);
        std::optional<OrdColReader::Points::CheckedBlock> previous;
        for (uint64_t block = 0; block < 2; ++block) {
          previous = predictions.blockAt(block, previous ? &*previous : nullptr);
          const auto& info = *previous;
          EXPECT_EQ(block == 1 || std::string_view(name) == "linear_s", info.record().bits == 0);
          int64_t first = block * OrdColReader::BLOCK_SIZE;
          for (int64_t index = first; index < std::min<int64_t>(first + OrdColReader::BLOCK_SIZE, count); ++index) {
            auto [window, residual] = points.residualWindow(index % OrdColReader::BLOCK_SIZE, info);
            auto view = window.bind(residual.bytes ? core.slice(residual, PartKind::COLUMN) : ReadView());
            EXPECT_EQ(whole.ordAt(docFor(index)), points.predictedOrd(index - first, info, view.select64(index - first)));
          }
        }
      } else {
        EXPECT_NE(0, points.directWindow(127).window.firstBit);
        for (int64_t at = 0; at < count;) {
          auto [window, slice] = points.directWindow(at);
          auto view = window.bind(core.slice(slice, PartKind::COLUMN));
          for (uint64_t index = window.first; index < window.end; ++index) {
            EXPECT_EQ(whole.ordAt(docFor(index)), points.directOrd(index, view));
          }
          at = window.end;
        }
      }
    }
  }
}

TEST_F(OrdColFormatTest, wideOrdinalPointGeometry) {
  using Points = OrdColReader::Points;
  using Record = OrdColReader::PredictedBlockInfo;
  constexpr uint64_t block = (uint64_t)UINT32_MAX + 1;
  constexpr int64_t index = block * OrdColReader::BLOCK_SIZE + 128;
  constexpr int64_t count = index + 1;
  field_parts::OrdColumn column{seg_location(1, 17), 0, field_parts::OrdMode::PREDICTED, field_parts::OrdIndexing::RANK};
  Points points(column, 4, 2, count, 7);
  EXPECT_EQ((uint64_t)block * sizeof(Record), points.recordSlice(block).location.offset() - column.location.offset());
  CollectionHelper helper;
  helper.clear();
  ASSERT_TRUE(helper.indexAll(std::vector<Doc>{flatdoc("id", "1")}, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& core = reader->segments().front().postingsReader().core();
  OperationReadScope reads;
  ReadScopeAccess pins(reads.scope);
  Points::Cursor cursor(points, core, pins);
  auto decode = [&](uint64_t number, int64_t key, const Points::CheckedBlock* previous = nullptr) {
    Record record{0, key, 0, 0};
    return points.decodeRecord(number, ReadView((const char*)&record, sizeof(record)), previous);
  };
  auto before = decode(UINT32_MAX, 3);
  auto after = decode(block, 5, &before);
  EXPECT_EQ(3, cursor.ordInBlock(before, OrdColReader::BLOCK_SIZE - 1));
  EXPECT_EQ(5, cursor.ordInBlock(after, 0));
  EXPECT_EQ(5, cursor.ordInBlock(after, 128));
  EXPECT_EQ(3, cursor.ordInBlock(decode(UINT32_MAX, 3, &after), 0));
  EXPECT_EQ(2, cursor.ordInBlock(decode(block - 3, 2, &before), 0));
  EXPECT_EQ(5, cursor.ordInBlock(decode(block, 5), 128));
  EXPECT_THROW(cursor.ordInBlock(after, 129), SegmentCorruptError);
  auto [window, residual] = points.residualWindow(128, after);
  EXPECT_EQ(128u, window.first);
  EXPECT_EQ(129u, window.end);
  EXPECT_EQ(0u, residual.bytes);

  column.mode = field_parts::OrdMode::DIRECT;
  column.valuesBytes = LinearPack::packedByteSize(count, 3);
  Points direct(column, 4, 2, count, 7);
  auto point = direct.directWindow(index - 3);
  EXPECT_EQ((index - 3) * 3 / 8, point.slice.location.offset() - column.location.offset());
  EXPECT_EQ(7, point.window.firstBit);
  EXPECT_EQ(2u, point.window.bytes);
  std::array<char, 16> split{};
  split[0] = (char)0x80;
  split[1] = 2;
  EXPECT_EQ(6, direct.directOrd(index - 3, point.window.bind(ReadView(split.data(), point.slice.bytes))));  // Stored 5.
}

TEST_F(OrdColFormatTest, rejectsDamagedOrdinalPoints) {
  using Points = OrdColReader::Points;
  using Record = OrdColReader::PredictedBlockInfo;
  field_parts::OrdColumn col{seg_location(1, 17), 513, field_parts::OrdMode::PREDICTED, field_parts::OrdIndexing::RANK};
  Points points(col, 4, 2, 4099, 5);
  std::optional<Points::CheckedBlock> previous;
  auto read = [&](uint64_t block, const Record& record, size_t bytes = sizeof(Record)) {
    previous = points.decodeRecord(block, ReadView((const char*)&record, bytes), previous ? &*previous : nullptr);
  };
  EXPECT_THROW(read(0, {0, 1, 0, 33}), SegmentCorruptError);
  EXPECT_THROW(read(0, {514, 1, 0, 0}), SegmentCorruptError);
  EXPECT_THROW(read(0, {1, 1, 0, 1}), SegmentCorruptError);
  EXPECT_THROW(read(1, {512, 1, 0, 4}), SegmentCorruptError);
  EXPECT_THROW(read(1, {512, 1, 0, 0}), SegmentCorruptError);
  EXPECT_THROW(read(2, {512, 1, 0, 1}), SegmentCorruptError);
  EXPECT_THROW(read(0, {0, 1, 0, 1}, sizeof(Record) - 1), SegmentCorruptError);
  EXPECT_NO_THROW(read(0, {0, 1, 0, 1}));
  EXPECT_THROW(read(1, {513, 1, 0, 0}), SegmentCorruptError);
  EXPECT_NO_THROW(read(1, {512, 1, 0, 1}));
  for (int64_t intercept : std::array<int64_t, 7>{INT64_MIN, -1, 0, 1, 5, 6, INT64_MAX}) {
    for (int64_t slope : std::array<int64_t, 5>{INT64_MIN, -8192, 0, 8192, INT64_MAX}) {
      Record record{0, intercept, slope, 1};
      auto block = points.decodeRecord(0, ReadView((const char*)&record, sizeof(record)));
      for (uint32_t rank : {0u, 2u, OrdColReader::BLOCK_SIZE - 1}) {
        for (uint32_t residual : {0u, 1u, UINT32_MAX}) {
          __int128 expected = (__int128)intercept +
              (((__int128)rank * slope) >> OrdColumnFormat::BLOCK_SLOPE_SHIFT) + residual;
          if (expected < 1 || expected > 5) {
            EXPECT_THROW(points.predictedOrd(rank, block, residual), SegmentCorruptError);
          } else {
            EXPECT_EQ((int32_t)expected, points.predictedOrd(rank, block, residual));
          }
        }
      }
    }
  }

  col.mode = field_parts::OrdMode::DIRECT;
  col.valuesBytes = 1;
  Points direct(col, 4, 2, 2, 5);
  auto window = direct.directWindow(0).window;
  std::array<char, 16> bytes{};
  EXPECT_EQ(1, direct.directOrd(0, window.bind(ReadView(bytes.data(), 1))));  // Stored less one.
  bytes[0] = 5;
  EXPECT_THROW(direct.directOrd(0, window.bind(ReadView(bytes.data(), 1))), SegmentCorruptError);
}

// Damage to a RUNS block: its descriptor, its run layout and its run
// ordinals. No read may return an ordinal outside the dictionary, leave the
// block, or walk runs without advancing.
TEST_F(OrdColFormatTest, damagedRunBlocksFailEveryRead) {
  using Record = OrdColumnFormat::PredictedBlockInfo;
  OrdFormatGuard guard(OrdColWriter::FormatOverride::RUNS);
  TestIndex index;
  TestField field(index, "tag_s");
  field.startIndexing();
  for (int32_t doc = 0; doc < 300; doc++) field.add(doc, ordinalTerm(doc / 60));
  index.flush();
  auto info = readDurableIndexInfo(index.dir);
  SegmentCore core(index.dir, info->segments[0].seg_id, info->segments[0].creator_epoch);
  auto& postings = core.rootReader();
  const auto& record = *postings.fieldInfo("tag_s");
  ASSERT_EQ(field_parts::OrdMode::RUNS, record.ordColumn()->mode);
  uint64_t payloadBytes = record.ordColumn()->valuesBytes;
  auto* descriptor = const_cast<char*>(core.slice(record.ordBlockMetadata(postings.maxDoc()), PartKind::COLUMN_INDEX).data());
  auto* payload = const_cast<char*>(core.slice(record.ordColumn()->values(), PartKind::COLUMN).data());
  Record saved;
  std::memcpy(&saved, descriptor, sizeof(saved));
  ASSERT_EQ(5, saved.runs);
  ASSERT_EQ(3, saved.bits);
  std::string savedPayload(payload, payloadBytes);

  OrdColReader reader(postings, record);
  std::vector<int32_t> docs(300), docsOut(300), ordsOut(300);
  std::iota(docs.begin(), docs.end(), 0);
  auto walk = [&] {
    OrdColReader::RunCursor cursor(reader);
    int64_t runs = 1;
    for (cursor.seek(0); cursor.end < 300; cursor.next()) ASSERT_LE(++runs, 300);
  };
  auto restore = [&] {
    std::memcpy(descriptor, &saved, sizeof(saved));
    std::memcpy(payload, savedPayload.data(), payloadBytes);
  };
  auto rejectsAll = [&] {
    EXPECT_THROW(reader.ordAt(299), SegmentCorruptError);
    OrdColReader::PointOrds points(reader);
    EXPECT_THROW(points.ordAt(299), SegmentCorruptError);
    OrdColReader::BulkOrds bulk(reader);
    EXPECT_THROW(bulk.valueAt(299), SegmentCorruptError);
    EXPECT_THROW(reader.presentOrdsAt(docs, docsOut.data(), ordsOut.data()), SegmentCorruptError);
    EXPECT_THROW(walk(), SegmentCorruptError);
  };
  EXPECT_NO_THROW(walk());

  auto damaged = [&](auto&& edit) {
    Record out = saved;
    edit(out);
    return out;
  };
  for (const Record& bad : {
           damaged([](Record& r) { r.runs = 0; }), damaged([](Record& r) { r.runs = 301; }),
           damaged([](Record& r) { r.runs = 1; }), damaged([](Record& r) { r.bits = 0; }),
           damaged([](Record& r) { r.runs = 200; }),  // Its layout overruns the payload.
           damaged([](Record& r) { r.bits = 33; }), damaged([](Record& r) { r.scaledSlope = 1; }),
           damaged([&](Record& r) { r.payloadOffset = payloadBytes + 1; }),
           damaged([](Record& r) { r.intercept = 6; }),
           damaged([](Record& r) { r.intercept = (1ll << 32) + 1; })}) {
    std::memcpy(descriptor, &bad, sizeof(bad));
    rejectsAll();
    restore();
  }
  std::memset(payload + BlockRuns::bytes(300, saved.runs), 0xff, 2);  // Every run decodes ordinal 8.
  rejectsAll();
  restore();

  // Any bytes in the layout: reads stay in the dictionary or throw, and a walk ends.
  size_t layoutBytes = BlockRuns::bytes(300, saved.runs);
  for (size_t at = 0; at < layoutBytes; at++) {
    for (char byte : {(char)0, (char)1, (char)0x7f, (char)0xff}) {
      payload[at] = byte;
      for (int32_t doc : docs) {
        int32_t ord = reader.ordAt(doc);
        ASSERT_TRUE(ord >= 1 && ord <= 5);
      }
      try {
        walk();
        OrdColReader::PointOrds points(reader);
        for (int32_t doc : docs) points.ordAt(doc);
      } catch (const SegmentCorruptError&) {
      }
      uint32_t frame[OrdColReader::BULK_SIZE + 1];
      frame[OrdColReader::BULK_SIZE] = 0xabcdef;
      reader.unpack(128, OrdColReader::BULK_SIZE, frame);
      ASSERT_EQ(0xabcdefu, frame[OrdColReader::BULK_SIZE]);
      restore();
    }
  }
}

// Damaged `_s` ord column bytes fail each OrdColReader read, point and bulk,
// rather than reading outside the column or yielding an ordinal outside the
// dictionary: 5 terms take 3 bits, stored less one, so DIRECT bits can
// decode 6 to 8.
TEST_F(OrdColFormatTest, ordColReaderRejectsDamagedColumns) {
  using Format = OrdColWriter::FormatOverride;
  using Record = OrdColumnFormat::PredictedBlockInfo;
  for (auto format : {Format::DIRECT, Format::PREDICTED}) {
    SCOPED_TRACE((int)format);
    OrdFormatGuard guard(format);
    TestIndex index;
    TestField field(index, "tag_s");
    field.startIndexing();
    for (int32_t doc = 0; doc < 300; doc++) field.add(doc, ordinalTerm(doc % 5));
    index.flush();
    auto info = readDurableIndexInfo(index.dir);
    SegmentCore core(index.dir, info->segments[0].seg_id, info->segments[0].creator_epoch);
    auto& postings = core.rootReader();
    const auto& record = *postings.fieldInfo("tag_s");
    ASSERT_EQ(5u, record.indexedTotals().numTerms);
    ASSERT_EQ(format == Format::PREDICTED ? field_parts::OrdMode::PREDICTED : field_parts::OrdMode::DIRECT,
              record.ordColumn()->mode);
    bool predicted = format == Format::PREDICTED;
    auto bytes = predicted ? core.slice(record.ordBlockMetadata(postings.maxDoc()), PartKind::COLUMN_INDEX)
                           : core.slice(record.ordColumn()->values(), PartKind::COLUMN);
    ASSERT_GE(bytes.size(), predicted ? sizeof(Record) : 1);
    auto* target = const_cast<char*>(bytes.data());
    Record saved;
    std::memcpy(&saved, target, predicted ? sizeof(saved) : 1);
    auto expectCorrupt = [&](auto&& damage) {
      auto restore = scope_guard([&] { std::memcpy(target, &saved, predicted ? sizeof(saved) : 1); });
      OrdColReader reader(postings, record);
      EXPECT_EQ(1, reader.ordAt(0));
      damage(target);
      EXPECT_THROW(reader.ordAt(0), SegmentCorruptError);
      OrdColReader::BulkOrds bulk(reader);
      EXPECT_THROW(bulk.valueAt(0), SegmentCorruptError);
      std::array<int32_t, 1> docs{0}, docsOut, ordsOut;
      EXPECT_THROW(reader.presentOrdsAt(docs, docsOut.data(), ordsOut.data()), SegmentCorruptError);
    };
    if (predicted) {
      auto descriptor = [&](Record damaged) {
        return [damaged](char* at) { std::memcpy(at, &damaged, sizeof(damaged)); };
      };
      uint64_t payload = record.ordColumn()->valuesBytes;
      expectCorrupt(descriptor({0, 1, 0, 33}));
      expectCorrupt(descriptor({payload + 1, 1, 0, 0}));
      expectCorrupt(descriptor({0, 1, 0, 32}));  // 300 values of 32 bits overrun the payload.
      expectCorrupt(descriptor({0, 6, 0, 0}));  // numTerms + 1.
      expectCorrupt(descriptor({0, (1ll << 32) + 1, 0, 0}));  // Narrowed to 32 bits, a valid 1.
      expectCorrupt(descriptor({0, 0, 0, 0}));  // A missing marker in a dense column.
    } else {
      for (char low : {(char)5, (char)6, (char)7}) {
        expectCorrupt([&, low](char* at) { *at = (char)((*at & ~7) | low); });
      }
    }
  }
}

// Sort and facets read the ord column through OrdColReader, so the same
// damage fails the request.
TEST_F(OrdColFormatTest, damagedOrdColumnFailsSortAndFacet) {
  using Format = OrdColWriter::FormatOverride;
  using Record = OrdColumnFormat::PredictedBlockInfo;
  for (auto format : {Format::DIRECT, Format::PREDICTED}) {
    SCOPED_TRACE((int)format);
    OrdFormatGuard guard(format);
    CollectionHelper helper;
    helper.clear();
    std::vector<Doc> docs;
    for (int32_t i = 0; i < 300; i++) docs.push_back(flatdoc("id", ordinalTerm(i), "tag_s", ordinalTerm(i % 5)));
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
    auto& postings = reader->segments().front().postingsReader();
    const auto& record = *postings.fieldInfo("tag_s");
    ASSERT_EQ(5u, record.indexedTotals().numTerms);
    bool predicted = format == Format::PREDICTED;
    ASSERT_EQ(predicted, record.ordColumn()->mode == field_parts::OrdMode::PREDICTED);
    auto bytes = predicted ? postings.core().slice(record.ordBlockMetadata(postings.maxDoc()), PartKind::COLUMN_INDEX)
                           : postings.core().slice(record.ordColumn()->values(), PartKind::COLUMN);
    auto* target = const_cast<char*>(bytes.data());
    Record saved;
    std::memcpy(&saved, target, sizeof(saved));
    auto restore = scope_guard([&] { std::memcpy(target, &saved, sizeof(saved)); });
    if (predicted) {
      Record damaged{0, 6, 0, 0};  // Every value decodes numTerms + 1.
      std::memcpy(target, &damaged, sizeof(damaged));
    } else {
      *target = (char)((*target & ~7) | 7);
    }
    auto expectCorrupt = [&](auto&& build) {
      auto req = localReq(luxirNode->getSearchEngine());
      req->collection("main");
      build(req->topDocs("q").countLimit().allQuery());
      req->execute(false);
      EXPECT_FALSE(req->ok());
      EXPECT_EQ("segment_corrupt", req->errorCode()) << req->toString();
    };
    expectCorrupt([](auto& top) { top.facet("f", "tag_s").limit(-1); });
    expectCorrupt([](auto& top) { qb::sort(top.limit(10), "tag_s", qb::ASC); });
  }
}

TEST_F(OrdColFormatTest, sharedBlockChecksBoundDescriptorsAndOrdinals) {
  using Record = OrdColumnFormat::PredictedBlockInfo;
  auto invalid = [](const Record& record, uint64_t span, uint64_t payloadBytes) {
    return OrdColumnFormat::invalidBlock(record, span, payloadBytes) != nullptr;
  };
  EXPECT_FALSE(invalid({0, 1, 0, 0}, 4096, 0));  // A 0-bit block needs no payload.
  EXPECT_TRUE(invalid({0, 1, 0, 33}, 4096, 1u << 20));
  EXPECT_TRUE(invalid({1, 1, 0, 0}, 4096, 0));
  EXPECT_FALSE(invalid({0, 1, 0, 3}, 4096, 1536));
  EXPECT_TRUE(invalid({0, 1, 0, 3}, 4096, 1535));
  EXPECT_TRUE(invalid({1, 1, 0, 3}, 4096, 1536));
  EXPECT_FALSE(invalid({2, 1, 0, 3}, 5, 4));  // A tail block of 5 values takes 2 bytes.
  EXPECT_TRUE(invalid({0, 1, 0, 3, 0, 1}, 4096, 1536));  // A run count outside a RUNS column.

  EXPECT_TRUE(OrdColumnFormat::ordInRange(1, 1, 4));
  EXPECT_TRUE(OrdColumnFormat::ordInRange(5, 1, 4));
  EXPECT_FALSE(OrdColumnFormat::ordInRange(0, 1, 4));
  EXPECT_FALSE(OrdColumnFormat::ordInRange(6, 1, 4));
  EXPECT_TRUE(OrdColumnFormat::ordInRange(0, 0, 4));

  auto inRange = [](const Record& record, uint32_t first, uint32_t last) {
    return OrdColumnFormat::predictionsInRange(record, first, last, 1, 4);
  };
  EXPECT_TRUE(inRange({0, 1, 0, 0}, 0, 127));
  EXPECT_TRUE(inRange({0, 1, 0, 2}, 0, 127));  // 1 + 3 = 5.
  EXPECT_FALSE(inRange({0, 1, 0, 3}, 0, 127));  // 1 + 7 > 5.
  EXPECT_FALSE(inRange({0, 0, 0, 0}, 0, 127));
  EXPECT_TRUE(inRange({0, 2, 16384, 0}, 0, 3));  // 2 to 5.
  EXPECT_FALSE(inRange({0, 2, 16384, 0}, 0, 4));
  EXPECT_FALSE(inRange({0, 5, -8192, 0}, 0, 127));  // Falls to 5 - 64.
  EXPECT_TRUE(inRange({0, 5, -8192, 0}, 0, 7));  // 5 down to 2.

  EXPECT_EQ(0, OrdColumnFormat::predictedWidth(0));
  EXPECT_EQ(0, OrdColumnFormat::predictedWidth(1));
  EXPECT_EQ(3, OrdColumnFormat::predictedWidth(8));
  EXPECT_EQ(4, OrdColumnFormat::predictedWidth(9));

  EXPECT_EQ(0, OrdColumnFormat::directWidth(0, 0));
  EXPECT_EQ(0, OrdColumnFormat::directWidth(0, 1));
  EXPECT_EQ(0, OrdColumnFormat::directWidth(1, 1));
  EXPECT_EQ(1, OrdColumnFormat::directWidth(1, 0));
  EXPECT_EQ(1, OrdColumnFormat::directWidth(2, 1));
  EXPECT_EQ(10, OrdColumnFormat::directWidth(1024, 1));
  EXPECT_EQ(11, OrdColumnFormat::directWidth(1024, 0));
  EXPECT_EQ(11, OrdColumnFormat::directWidth(1025, 1));
}

// DIRECT stores each ordinal less one when no entry is missing, so 2^k terms
// take k bits per value and a single term none. A sparse DOC_ID column keeps
// zero for a missing doc and bit_width(numTerms) bits.
TEST_F(OrdColFormatTest, directPacksOrdinalsFromMinOrdinal) {
  OrdFormatGuard guard(OrdColWriter::FormatOverride::DIRECT);
  enum class Shape { DENSE, SPARSE_RANK, MULTI_RANK, SPARSE_DOC_ID };
  constexpr int32_t count = 4000;  // A third of it still holds every term.
  for (int32_t terms : {1, 2, 4, 1024, 1025}) {
    for (auto shape : {Shape::DENSE, Shape::SPARSE_RANK, Shape::MULTI_RANK, Shape::SPARSE_DOC_ID}) {
      bool multi = shape == Shape::MULTI_RANK;
      if (multi && terms == 1) continue;  // A set of one term is single-valued.
      SCOPED_TRACE(std::format("{} terms, shape {}", terms, (int)shape));
      const char* name = multi ? "tags_ss" : "tag_s";
      TestIndex index;
      TestField field(index, name);
      field.startIndexing();
      std::vector<int32_t> encoded;  // The ordinal of each encoded entry.
      std::vector<int32_t> single(count);  // The ordinal of each doc, 0 when missing.
      int32_t present = 0;
      for (int32_t doc = 0; doc < count; doc++) {
        int32_t ord = (multi ? doc : present) % terms + 1;
        if (multi) {
          int32_t next = (doc + 1) % terms + 1;
          field.addStrings(doc, {ordinalTerm(ord - 1), ordinalTerm(next - 1)});
          encoded.push_back(std::min(ord, next));
          encoded.push_back(std::max(ord, next));
          continue;
        }
        bool has = shape == Shape::SPARSE_RANK ? doc % 3 == 0 : shape == Shape::DENSE || doc % 4 != 0;
        if (has) field.add(doc, ordinalTerm(ord - 1));
        present += has;
        single[doc] = has ? ord : 0;
        if (has || shape != Shape::SPARSE_RANK) encoded.push_back(single[doc]);
      }
      index.flush();
      auto info = readDurableIndexInfo(index.dir);
      SegmentCore core(index.dir, info->segments[0].seg_id, info->segments[0].creator_epoch);
      auto& postings = core.rootReader();
      ASSERT_EQ(count, postings.maxDoc());
      const auto& record = *postings.fieldInfo(name);
      ASSERT_EQ((uint64_t)terms, record.indexedTotals().numTerms);
      const auto& column = *record.ordColumn();
      ASSERT_EQ(field_parts::OrdMode::DIRECT, column.mode);
      bool docIndexed = shape == Shape::DENSE || shape == Shape::SPARSE_DOC_ID;
      ASSERT_EQ(docIndexed ? field_parts::OrdIndexing::DOC_ID : field_parts::OrdIndexing::RANK, column.indexing);
      auto width = (uint8_t)std::bit_width((uint32_t)(shape == Shape::SPARSE_DOC_ID ? terms : terms - 1));
      EXPECT_EQ(OrdColumnFormat::directBytes(encoded.size(), width), column.valuesBytes);
      OrdColReader reader(postings, record);
      OrdColReader::BulkOrds bulk(reader);
      OrdColReader::Points points(record, core, postings.maxDoc());
      ASSERT_EQ(encoded.size(), points.valueCount());
      for (size_t i = 0; i < encoded.size(); i++) {
        ASSERT_EQ(encoded[i], bulk.valueAt((int64_t)i));
        auto [window, slice] = points.directWindow((int64_t)i);
        auto view = window.bind(slice.bytes ? core.slice(slice, PartKind::COLUMN) : ReadView());
        ASSERT_EQ(encoded[i], points.directOrd((int64_t)i, view));
      }
      if (!multi) {
        for (int32_t doc = 0; doc < count; doc++) ASSERT_EQ(single[doc], reader.ordAt(doc));
      }
    }
  }
}

// A dense single-term DIRECT column has no payload: retrieval, facets and sort
// read it all the same.
TEST_F(OrdColFormatTest, singleTermDirectColumnStoresNoPayload) {
  OrdFormatGuard guard(OrdColWriter::FormatOverride::DIRECT);
  CollectionHelper helper;
  helper.clear();
  std::vector<Doc> docs;
  for (int32_t i = 0; i < 100; i++) docs.push_back(flatdoc("id", ordinalTerm(i), "one_s", "x"));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  const auto& column = *reader->segments().front().postingsReader().fieldInfo("one_s")->ordColumn();
  EXPECT_EQ(field_parts::OrdMode::DIRECT, column.mode);
  EXPECT_EQ(0u, column.valuesBytes);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q").countLimit().allQuery().limit(100).fields({"one_s"});
  qb::sort(top, "one_s", qb::ASC);
  top.facet("f", "one_s").limit(-1);
  req->execute(false);
  ASSERT_OK(req);
  const auto* list = req->docList("q");
  const auto& values = std::get<luxir::api::ColStr>(list->columns.at("one_s").kind).v;
  EXPECT_EQ(std::vector<std::string>(100, "x"), std::vector<std::string>(values.begin(), values.end()));
  const auto* result = list->ops.at("f")->facetResult();
  EXPECT_EQ(std::vector<std::string>{"x"}, (std::vector<std::string>(
      std::get<luxir::api::ColStr>(result->bucket_ids->kind).v.begin(),
      std::get<luxir::api::ColStr>(result->bucket_ids->kind).v.end())));
  EXPECT_EQ(100, result->counts[0]);
}
