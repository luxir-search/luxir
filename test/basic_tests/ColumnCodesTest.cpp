// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <random>

#include "luxir/reader/IntColReader.h"
#include "luxir/search/ColumnCodes.h"
#include "luxir/LuxirConfig.h"
#include "test/CollectionHelper.h"
#include "test/TestReadScope.h"

namespace luxir::test {
namespace {

class ColumnCodesTest : public LuxirTest {
protected:
  CollectionHelper helper{"column_codes"};
  ColumnCodesCache& cache = luxirNode->getColumnCodes();
  const uint64_t limit = cache.limit();
  const int32_t minDocs = cache.minDocs;
  std::mt19937 rng{testing::UnitTest::GetInstance()->random_seed() + 1u};

  void SetUp() override {
    cache.setMaxBytes(8 << 20);
    cache.minDocs = 1;
    helper.getIndexWriter()->setAutomaticMerges(false);
  }
  void TearDown() override {
    cache.setMaxBytes(limit);
    cache.minDocs = minDocs;
  }

  ReaderManager& readers() { return helper.getIndexWriter()->snapshots.readers; }

  void prime(std::initializer_list<std::string_view> columns) {
    for (auto column : columns) readers().columnCodes->prime("", column);
    readers().columnCodes->opened(*readers().getReader());
    cache.waitIdle();
  }
};

TEST_F(ColumnCodesTest, codesBoundTheirValues) {
  std::vector<Doc> docs;
  for (int i = 0; i < 5000; i++) {
    Doc doc = flatdoc("id", std::to_string(i));
    int64_t skewed = (int64_t)std::exp2((double)(rng() % 6000) / 100.0);
    if (i % 7 != 0) doc.push_back({"skewed_i", i % 11 == 0 ? -skewed : skewed});
    if (i % 3 != 0) doc.push_back({"few_i", i % 5});
    if (i % 5 != 0) doc.push_back({"many_is", std::vector<int64_t>{skewed, -5, i}});
    doc.push_back({"real_d", i == 17 ? INFINITY : (double)skewed / 7 - 100});
    docs.push_back(std::move(doc));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  prime({"skewed_i", "few_i", "many_is", "real_d"});

  auto reader = readers().getReader();
  auto& segment = reader->segments().front();
  TestReadScope reads;
  for (std::string_view name : {"skewed_i", "few_i", "many_is", "real_d"}) {
    SCOPED_TRACE(name);
    const auto& field = *segment.postingsReader().fieldInfo(name);
    ColumnCodesSearch search;
    const auto* codes = search.find(*reader, segment, field, 1);
    ASSERT_NE(nullptr, codes);
    auto known = codes->known();
    ASSERT_LT(known.size(), ColumnCodes::MOST);
    int64_t before = INT64_MIN;
    size_t used = 0;
    for (const auto& values : known) {
      if (values.min > values.max) continue;
      used++;
      EXPECT_LT(before, values.max);
      before = values.max;
    }
    IntColReader column(segment.postingsReader(), field);
    IntColReader::SparseIterator docsWith(column);
    std::vector<int32_t> count(known.size());
    int32_t highest = 0;  // documents that have the largest value of all
    int32_t next = docsWith.next();
    for (int32_t doc = 0; doc < segment.maxDoc(); doc++) {
      uint8_t code = codes->byDoc()[doc];
      if (doc != next) {
        EXPECT_EQ(known.size(), code) << doc;
        continue;
      }
      ASSERT_LT(code, known.size()) << doc;
      count[code]++;
      auto [from, to] = column.multiValued() ? column.getStartEndValueRank(docsWith.rank())
          : std::pair<int64_t, int64_t>{docsWith.rank(), docsWith.rank() + 1};
      int64_t largest = INT64_MIN;
      for (int64_t rank = from; rank < to; rank++) {
        int64_t value = column.valueColumn().valueAt(rank);
        largest = std::max(largest, value);
        EXPECT_LE(known[code].min, value);
        EXPECT_GE(known[code].max, value);
      }
      highest += largest == known.back().max;
      next = docsWith.next();
    }
    // Nothing else shares the code of the largest value.
    EXPECT_EQ(highest, count.back());
    if (name == "few_i") EXPECT_EQ(5u, used);
    else EXPECT_GT(used, 100u);
    for (size_t code = 0; code < known.size(); code++) EXPECT_EQ(count[code] > 0, known[code].min <= known[code].max) << code;
  }
  EXPECT_EQ(4u, cache.stats().tables);
  EXPECT_GE(cache.stats().bytes, 4u * 5000u);
}

TEST_F(ColumnCodesTest, limitAndSmallColumns) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "n_i", 1), flatdoc("id", "b", "n_i", 2)}, UpdateMessage::COMMIT).success);
  auto reader = readers().getReader();
  auto& segment = reader->segments().front();
  const auto& field = *segment.postingsReader().fieldInfo("n_i");
  auto found = [&] {
    ColumnCodesSearch().find(*reader, segment, field, 1000);
    cache.waitIdle();
    ColumnCodesSearch search;
    return search.find(*reader, segment, field, 1000) != nullptr;
  };
  cache.setMaxBytes(0);
  EXPECT_FALSE(found());
  cache.setMaxBytes(8 << 20);
  cache.minDocs = 3;
  EXPECT_FALSE(found());
  EXPECT_EQ(0u, cache.stats().bytes);
  cache.minDocs = 2;
  EXPECT_TRUE(found()) << reader->segments().size() << " segments, " << field.docsWithField << " documents, "
                       << cache.stats().refused << " refused, " << cache.stats().built << " built";
  EXPECT_FALSE(cache.eligible(*segment.postingsReader().fieldInfo("id")));
}

TEST_F(ColumnCodesTest, limitFollowsTheMemoryOfTheNode) {
  for (int64_t mb : {0, 1600}) {
    LuxirConfig config;
    config.max_ram_mb = mb;
    config.resolveRamBudgets();
    EXPECT_EQ(mb == 0 ? INT64_MAX : 100 << 20, config.search.column_codes_max_bytes);
  }
}

} // namespace
} // namespace luxir::test
