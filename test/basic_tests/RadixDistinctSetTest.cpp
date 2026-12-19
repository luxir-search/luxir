// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestUtils.h"
#include "luxir/util/RadixDistinctSet.h"
#include "luxir/search/SearchOverrides.h"

#include <map>
#include <mutex>
#include <set>

using namespace luxir;
using namespace luxir::test;

namespace {
uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

std::set<int64_t> distinctOf(const RadixDistinctSet<int64_t>& set) {
  std::set<int64_t> keys;
  std::mutex mutex;
  size_t visited = 0;
  set.forEachDistinct([&](const auto& part) {
    std::lock_guard lock(mutex);
    for (int64_t key : part) keys.insert(key);
    visited += part.size();
  });
  EXPECT_EQ(keys.size(), visited) << "partitions must be disjoint";
  EXPECT_EQ(keys.size(), set.distinctCount());
  return keys;
}
} // namespace

// Every test buffers after 4096 distinct keys instead of the production size.
class RadixDistinctSetTest : public LuxirTest {
protected:
  SearchOverridesGuard<size_t> spill{radixDistinctSpillForTests};
  void SetUp() override {
    LuxirTest::SetUp();
    radixDistinctSpillForTests = 4096;
  }
};

// Unique, repeating and mixed inputs, merged in every spilled/unspilled
// combination, match an ordinary set.
TEST_F(RadixDistinctSetTest, matchesSetAcrossSpillAndMerge) {
  struct Shape { int64_t rows; int64_t keys; };
  // 60K unique keys spill; 60K rows over 3K keys repeat and never spill;
  // 40K rows over 30K keys spill and keep duplicates in buffers; 100K rows
  // over 20K keys spill early, then repeat and fold back into a set.
  std::vector<Shape> shapes = {{60'000, 60'000}, {60'000, 3'000}, {40'000, 30'000}, {100'000, 20'000}, {10, 10}, {0, 1}};
  for (size_t a = 0; a < shapes.size(); a++) for (size_t b = 0; b < shapes.size(); b++) {
    RadixDistinctSet<int64_t> left, right;
    std::set<int64_t> expected;
    auto fill = [&](RadixDistinctSet<int64_t>& set, Shape shape, uint64_t salt) {
      for (int64_t i = 0; i < shape.rows; i++) {
        // Shared key space across both sides, so merging must deduplicate.
        int64_t key = (int64_t)mix(mix((uint64_t)i ^ salt) % (uint64_t)shape.keys);
        set.insert(key);
        expected.insert(key);
      }
    };
    fill(left, shapes[a], 1);
    fill(right, shapes[b], 2);
    if (left.entries() < right.entries()) left.swap(right);
    left.merge(right);
    EXPECT_EQ(expected, distinctOf(left)) << a << "," << b;
  }
}

// A repeating key stream compacts its buffers instead of keeping every row.
TEST_F(RadixDistinctSetTest, repeatedKeysAfterSpillStayCompact) {
  RadixDistinctSet<int64_t> set;
  for (int64_t i = 0; i < 20'000; i++) set.insert((int64_t)mix((uint64_t)i));
  ASSERT_TRUE(set.partitioned());
  for (int32_t round = 0; round < 40; round++) {
    for (int64_t i = 0; i < 20'000; i++) set.insert((int64_t)mix((uint64_t)i));
    // Duplicates stay within GROWTH times the keys, or MIN_CHECK per buffer.
    using Radix = RadixDistinctSet<int64_t>;
    EXPECT_LE(set.entries(), (size_t)20'000 * 4 + Radix::PARTS * Radix::MIN_CHECK) << round;
  }
  EXPECT_FALSE(set.partitioned()) << "a repeating stream folds back into a set";
  EXPECT_EQ(20'000u, set.distinctCount());
}

// Workers that saw the same keys merge into a compact union, not one copy of
// every key per worker.
TEST_F(RadixDistinctSetTest, mergingRepeatedWorkersStaysCompact) {
  using Radix = RadixDistinctSet<int64_t>;
  constexpr int64_t keys = 100'000;
  constexpr int32_t workers = 16;
  Radix merged;
  for (int32_t w = 0; w < workers; w++) {
    Radix worker;
    for (int64_t i = 0; i < keys; i++) worker.insert((int64_t)mix((uint64_t)i));
    ASSERT_TRUE(worker.partitioned());
    if (merged.entries() < worker.entries()) merged.swap(worker);
    merged.merge(worker);
    EXPECT_LE(merged.entries(), (size_t)keys * 4 + Radix::PARTS * Radix::MIN_CHECK) << w;
  }
  EXPECT_EQ((size_t)keys, merged.distinctCount());
}

// Facet and collapse distinct counts over a numeric key large enough to take
// the partitioned path agree between serial and parallel execution and with a
// brute-force oracle.
TEST_F(RadixDistinctSetTest, numericDistinctCountsAcrossWorkers) {
  CollectionHelper helper;
  constexpr int32_t segments = 4, perSegment = 25'000;
  constexpr int64_t keys = 60'000;
  std::map<std::string, std::set<int64_t>> byColor;
  std::set<int64_t> all;
  // The default missing policy counts each document without a key as its own group.
  std::map<std::string, int64_t> missingByColor;
  int64_t missing = 0;
  for (int32_t segment = 0; segment < segments; segment++) {
    std::vector<Doc> docs;
    for (int32_t local = 0; local < perSegment; local++) {
      int64_t id = (int64_t)segment * perSegment + local;
      std::string color = "c" + std::to_string(mix((uint64_t)id) % 3);
      if (id % 1000 == 7) {
        docs.push_back(flatdoc("id", std::to_string(id), "color_s", color));
        missingByColor[color]++;
        missing++;
        continue;
      }
      int64_t key = (int64_t)mix(mix((uint64_t)id) % keys);
      byColor[color].insert(key);
      all.insert(key);
      docs.push_back(flatdoc("id", std::to_string(id), "color_s", color, "key_i", key));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (int32_t parallel : {1, -1}) {
    auto facet = localReq(helper.getSearchEngine());
    ASSERT_TRUE(api::read_json(facet->rawRequest(), R"({"collection":"main","limit":0,"ops":{
        "c":{"field_facet":{"field":"color_s","limit":-1,"count_distinct":"key_i"}},
        "t":{"query_facet":{"buckets":{"all":"*:*"},"count_distinct":"key_i"}}}})", facet->mr));
    facet->execute(parallel);
    ASSERT_TRUE(facet->ok()) << facet->errorMsg();
    const auto& colors = *facet->docList()->ops.at("c")->facetResult();
    ASSERT_EQ(byColor.size(), colors.counts.size());
    const auto& labels = std::get<api::ColStr>(colors.bucket_ids->kind);
    for (size_t i = 0; i < colors.counts.size(); i++) {
      std::string label(labels.v[i]);
      EXPECT_EQ((int64_t)byColor[label].size() + missingByColor[label], colors.counts[i])
          << label << " parallel=" << parallel;
    }
    EXPECT_EQ((int64_t)all.size() + missing, facet->docList()->ops.at("t")->facetResult()->counts[0]);

    auto collapse = localReq(helper.getSearchEngine());
    ASSERT_TRUE(api::read_json(collapse->rawRequest(), R"({"collection":"main","query":"*:*",
        "fields":[],"limit":5,"count_limit":-1,"collapse":"key_i"})", collapse->mr));
    collapse->execute(parallel);
    ASSERT_TRUE(collapse->ok()) << collapse->errorMsg();
    EXPECT_EQ((int64_t)all.size() + missing, collapse->docList()->found.value_or(-1)) << "parallel=" << parallel;
  }
}
