// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <map>
#include <random>
#include <set>

#include "luxir/query/PrefixFrequency.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/util/thread.h"
#include "test/CollectionHelper.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

TEST(PrefixFrequencyTest, estimatesFromDictionaryBounds) {
  EXPECT_EQ(0, (PrefixFieldStats{}).estimate());
  EXPECT_EQ(9, (PrefixFieldStats{9, 9, 1, 100, 9, 9}).estimate());
  EXPECT_EQ(80, (PrefixFieldStats{80, 30, 2, 100, 80, 80}).estimate());
  EXPECT_EQ(58, (PrefixFieldStats{80, 30, 2, 100, 30, 80}).estimate());
  EXPECT_EQ(97, (PrefixFieldStats{350, 40, 11, 100, 40, 100}).estimate());
  EXPECT_EQ(50, (PrefixFieldStats{80, 30, 2, 100, 30, 50}).estimate());
  EXPECT_EQ(2, (PrefixFieldStats{4, 2, 2, 3, 2, 3}).estimate());
}

namespace {
using Values = std::array<std::vector<std::string>, 3>;
using Rows = std::vector<std::vector<Values>>;
constexpr std::array names{"tags_ss", "kind_s", "id"};

struct Reference {
  PrefixFieldStats stats;
  int64_t count = 0;

  Reference(const Rows& rows, size_t field, std::string_view prefix) {
    for (const auto& segment : rows) {
      std::map<std::string, int32_t> dfs;
      int32_t n = 0;
      bool disjoint = true;
      for (const auto& doc : segment) {
        std::set<std::string> values(doc[field].begin(), doc[field].end());
        n += !values.empty();
        disjoint &= values.size() <= 1;
        bool matched = false;
        for (const auto& value : values) {
          if (value.starts_with(prefix)) {
            ++dfs[value];
            matched = true;
          }
        }
        count += matched;
      }
      int32_t sum = 0, largest = 0;
      for (auto& [term, df] : dfs) {
        sum += df;
        largest = std::max(largest, df);
      }
      stats.sum += sum;
      stats.largest += largest;
      stats.terms += (int64_t)dfs.size();
      stats.docsWithField += n;
      stats.lower += disjoint ? sum : largest;
      stats.upper += std::min(sum, n);
    }
  }
};

void offerSets(FilterCache::Use& use, PrefixQuery& query, Query::Context& context) {
  auto* weight = query.createWeight(context, 0);
  for (auto& segment : context.topReader.segments()) {
    use.offerRaw((size_t)segment.ord, QueryPrep::materializeRawFilter(*weight, nullptr, segment), 100);
  }
}
} // namespace

TEST(PrefixFrequencyTest, randomRawUnionsAndDictionaryFacts) {
  std::mt19937 random(781);
  for (int segmentCount : {1, 4, 11}) {
    SCOPED_TRACE(segmentCount);
    LuxirConfig config;
    config.queryCacheBytes = 0;
    config.index.merge_factor = 1000;
    LuxirNode node(config);
    CollectionHelper helper(node);
    Rows rows;
    std::vector<std::string> deletes;
    for (int seg = 0; seg < segmentCount; ++seg) {
      auto& expected = rows.emplace_back();
      std::vector<Doc> docs;
      for (int i = 0; i < 64; ++i) {
        auto& values = expected.emplace_back();
        std::string id = std::format("{}{:02}{}", i < 48 ? "ax" : "by", i, seg);
        values[2] = {id};
        if (i != 0 && random() % 4) values[1] = {random() % 2 ? "az" : "by"};
        for (auto term : {"ax", "ay", "az", "by", "bz"}) {
          if ((seg != 0 || segmentCount == 1) && (i == 0 || random() % 3 == 0)) values[0].push_back(term);
        }
        Doc doc = flatdoc("id", id);
        if (!values[0].empty()) doc.push_back(flatdoc("tags_ss", values[0])[0]);
        if (!values[1].empty()) doc.push_back(flatdoc("kind_s", values[1][0])[0]);
        docs.push_back(std::move(doc));
        if (i % 10 == 0) deletes.push_back(id);
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    ASSERT_TRUE(helper.deleteByIds(deletes, UpdateMessage::COMMIT).success);
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ((size_t)segmentCount, reader->segments().size());

    for (std::string_view prefix : {"a", "ax000", "no", ""}) {
      SCOPED_TRACE(prefix);
      MemPool pool;
      Query::Context context(pool, *reader);
      PrefixQuery tags(names[0], prefix), kind(names[1], prefix), id(names[2], prefix), copy(names[0], prefix);
      auto fields = std::array{tags.declareFrequency(context), kind.declareFrequency(context),
                              id.declareFrequency(context), copy.declareFrequency(context)};
      oneapi::tbb::task_arena arena(4);
      FanoutScope tasks(&arena, FanoutPolicy::EVERY);
      ASSERT_TRUE(PrefixFrequency::collect(fields, segmentCount == 4 ? nullptr : &tasks));
      EXPECT_EQ(&fields.front().statistics(), &fields.back().statistics());
      int64_t largest = 0;
      for (size_t i = 0; i < names.size(); ++i) {
        Reference expected(rows, i, prefix);
        const auto& got = fields[i].statistics();
        EXPECT_EQ(expected.stats.sum, got.sum);
        EXPECT_EQ(expected.stats.largest, got.largest);
        EXPECT_EQ(expected.stats.terms, got.terms);
        EXPECT_EQ(expected.stats.docsWithField, got.docsWithField);
        EXPECT_EQ(expected.stats.lower, got.lower);
        EXPECT_EQ(expected.stats.upper, got.upper);
        auto one = std::span(fields).subspan(i, 1);
        EXPECT_EQ(expected.count <= got.lower, PrefixFrequency::atMost(one, got.lower));
        EXPECT_FALSE(PrefixFrequency::atMost(one, expected.count - 1));
        EXPECT_TRUE(PrefixFrequency::atMost(one, expected.count));
        EXPECT_TRUE(PrefixFrequency::atMost(one, got.upper));
        largest = std::max(largest, expected.count);
      }
      EXPECT_FALSE(PrefixFrequency::atMost(fields, largest - 1));
      EXPECT_TRUE(PrefixFrequency::atMost(fields, largest));
    }
  }
}

TEST(PrefixFrequencyTest, keptSetsAndWholeWordLimits) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  config.index.merge_factor = 1000;
  LuxirNode node(config);
  CollectionHelper helper(node);
  for (int seg = 0; seg < 3; ++seg) {
    ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", std::format("{}a", seg), "body_w", "foo food foot", "kind_s", "fresh"),
      flatdoc("id", std::format("{}b", seg), "body_w", "food", "kind_s", "frozen"),
      flatdoc("id", std::format("{}c", seg), "body_w", "bar", "kind_s", "old")
    }, UpdateMessage::COMMIT).success);
  }
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  FilterCache cache({.minSegmentDocs = 0, .admissionThreshold = 1, .maxMetadataBytes = 1 << 20});
  ASSERT_TRUE(cache.onReaderPublished(*reader));
  PrefixQuery body("body_w", "fo"), kind("kind_s", "fr");
  size_t payload = 0;
  for (int phase = 0; phase < 4; ++phase) {
    SCOPED_TRACE(phase);
    if (phase == 3) {
      auto bytes = cache.configuration().maxBytes;
      cache.resize(1);
      cache.sweep();
      cache.resize(bytes);
      EXPECT_EQ(0u, cache.bytesUsed());
    }
    MemPool pool;
    auto uses = std::make_shared<FilterCache::UseRegistry>(&cache, *reader);
    Query::Context context(pool, *reader, {}, nullptr, {}, uses);
    if (phase == 0) {
      offerSets(*context.getFilterUse(body, FilterCache::AdmissionLane::EXPANSION), body, context);
      payload = cache.bytesUsed();
      ASSERT_GT(payload, 0u);
    }
    auto fields = std::array{body.declareFrequency(context), kind.declareFrequency(context)};
    auto beforeCollect = context.multiTermBudget().postingsCharged();
    ASSERT_TRUE(PrefixFrequency::collect(fields));
    EXPECT_EQ(12, fields[0].statistics().sum);
    EXPECT_EQ(6, fields[0].statistics().largest);
    EXPECT_EQ(9, fields[0].statistics().terms);
    EXPECT_EQ(6, fields[1].statistics().sum);
    EXPECT_EQ(phase == 0 ? 18 : 0, context.multiTermBudget().postingsCharged() - beforeCollect);
    EXPECT_FALSE(PrefixFrequency::atMost(fields, 5));
    EXPECT_TRUE(PrefixFrequency::atMost(fields, 6));
    if (phase == 0) {
      EXPECT_EQ(payload, cache.bytesUsed());
    }
  }

  std::pair<int64_t, int64_t> admittedCharge;
  oneapi::tbb::task_arena arena(4);
  for (bool warm : {false, true}) {
    for (auto limits : {MultiTermLimits{.maxExpansions = 2}, MultiTermLimits{.maxTermsExamined = 4},
                        MultiTermLimits{.maxPostings = 11},
                        MultiTermLimits{.maxTermsExamined = 60, .maxPostings = 30}}) {
      FilterCache cold({.minSegmentDocs = 0, .admissionThreshold = 1});
      ASSERT_TRUE(cold.onReaderPublished(*reader));
      auto& target = warm ? cache : cold;
      const auto before = target.counters();
      MemPool pool;
      auto uses = std::make_shared<FilterCache::UseRegistry>(&target, *reader);
      MultiTermBudget budget(limits);
      Query::Context context(pool, *reader, {&budget}, nullptr, {}, uses);
      auto fields = std::array{body.declareFrequency(context), kind.declareFrequency(context)};
      FanoutScope tasks(&arena, FanoutPolicy::EVERY);
      if (limits.maxPostings != 30) {
        EXPECT_FALSE(PrefixFrequency::collect(fields, &tasks));
        EXPECT_THROW(fields[1].statistics(), std::logic_error);
        EXPECT_EQ(0u, uses->size());
        EXPECT_EQ(before.residentBytes, target.counters().residentBytes);
        EXPECT_EQ(before.metadataBytes, target.counters().metadataBytes);
      } else {
        ASSERT_TRUE(PrefixFrequency::collect(fields, &tasks));
        auto charged = std::pair{budget.termsExamined(), budget.postingsCharged()};
        EXPECT_EQ(18, charged.second);
        if (warm) {
          EXPECT_EQ(admittedCharge, charged);
        } else {
          admittedCharge = charged;
        }
        EXPECT_FALSE(PrefixFrequency::atMost(std::span(fields).first(1), 5));
        EXPECT_EQ(charged, (std::pair{budget.termsExamined(), budget.postingsCharged()}));
        auto* weight = fields[0].createWeight(0);
        EXPECT_EQ(&budget, &context.multiTermBudget());
        EXPECT_EQ(2, QueryPrep::materializeRawFilter(*weight, nullptr, reader->segments()[0])->card());
        EXPECT_EQ(charged, (std::pair{budget.termsExamined(), budget.postingsCharged()}));
      }
    }
  }
}

TEST(PrefixFrequencyTest, ledgerKeepsRawStatisticsBySegmentIdentity) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  config.index.merge_factor = 1000;
  LuxirNode node(config);
  CollectionHelper helper(node);
  std::vector<Doc> docs;
  for (int i = 0; i < 64; ++i) {
    std::vector<std::string> tags{"a000"};
    for (int j = i + 1; j <= 96; j += 64) tags.push_back(std::format("a{:03}", j));
    docs.push_back(flatdoc("id", std::format("old{}", i), "tags_ss", tags));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "both", "tags_ss", std::vector<std::string>{"a000", "abc"}),
      flatdoc("id", "first", "tags_ss", std::vector<std::string>{"a000"}),
      flatdoc("id", "deleted", "tags_ss", std::vector<std::string>{"abc"}),
      flatdoc("id", "other1", "tags_ss", std::vector<std::string>{"by"}),
      flatdoc("id", "other2", "tags_ss", std::vector<std::string>{"by"})
  }, UpdateMessage::COMMIT).success);

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  FilterCache cache({.minSegmentDocs = 0, .admissionThreshold = 1});
  ASSERT_TRUE(cache.onReaderPublished(*reader));
  PrefixQuery query("tags_ss", "a");
  {
    MemPool pool;
    auto uses = std::make_shared<FilterCache::UseRegistry>(&cache, *reader);
    Query::Context context(pool, *reader, {}, nullptr, {}, uses);
    auto handle = query.declareFrequency(context);
    ASSERT_TRUE(PrefixFrequency::collect(std::span(&handle, 1)));
    auto* use = context.getFilterUse(query, FilterCache::AdmissionLane::EXPANSION);
    auto whole = use->loadPrefixTerms(0);
    auto partial = use->loadPrefixTerms(1);
    ASSERT_TRUE(whole && partial);
    EXPECT_EQ(160, whole->sum);
    EXPECT_EQ(64, whole->largest);
    EXPECT_EQ(97, whole->terms);
    EXPECT_EQ(4, partial->sum);
    EXPECT_EQ(2, partial->largest);
    EXPECT_EQ(2, partial->terms);
    offerSets(*use, query, context);
    ASSERT_TRUE(use->cardinality(1).has_value());
    EXPECT_EQ(3, *use->cardinality(1));
  }

  ASSERT_TRUE(helper.deleteByIds({"deleted"}, UpdateMessage::COMMIT).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  cache.onReaderPublished(*reader);
  {
    MemPool pool;
    auto uses = std::make_shared<FilterCache::UseRegistry>(&cache, *reader);
    Query::Context context(pool, *reader, {}, nullptr, {}, uses);
    auto handle = query.declareFrequency(context);
    ASSERT_TRUE(PrefixFrequency::collect(std::span(&handle, 1)));
    EXPECT_EQ(0, context.multiTermBudget().postingsCharged());
    EXPECT_FALSE(context.getFilterUse(query)->look(0).has_value());
    EXPECT_FALSE(PrefixFrequency::atMost(std::span(&handle, 1), 66));
    EXPECT_TRUE(PrefixFrequency::atMost(std::span(&handle, 1), 67));
  }

  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  ASSERT_TRUE(cache.onReaderPublished(*reader));
  MemPool pool;
  auto uses = std::make_shared<FilterCache::UseRegistry>(&cache, *reader);
  Query::Context context(pool, *reader, {}, nullptr, {}, uses);
  auto handle = query.declareFrequency(context);
  ASSERT_TRUE(PrefixFrequency::collect(std::span(&handle, 1)));
  EXPECT_EQ(163, context.multiTermBudget().postingsCharged());
  EXPECT_EQ(66, handle.statistics().largest);
  EXPECT_FALSE(PrefixFrequency::atMost(std::span(&handle, 1), 65));
  EXPECT_TRUE(PrefixFrequency::atMost(std::span(&handle, 1), 66));
  cache.validateForTest();
}

TEST(PrefixFrequencyTest, boundedProofVisitsTheWidestSegmentAndStops) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  config.index.merge_factor = 1000;
  LuxirNode node(config);
  CollectionHelper helper(node);
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "small0", "tags_ss", std::vector<std::string>{"a0", "a1"}),
      flatdoc("id", "small1", "tags_ss", std::vector<std::string>{"a0", "a1"}),
      flatdoc("id", "small2", "tags_ss", std::vector<std::string>{"b"}),
      flatdoc("id", "small3", "tags_ss", std::vector<std::string>{"b"})
  }, UpdateMessage::COMMIT).success);
  std::vector<Doc> docs;
  for (int i = 0; i < 9000; ++i) {
    auto id = std::to_string(i);
    std::vector<std::string> tags = i % 2
        ? std::vector<std::string>{"b"}
        : std::vector<std::string>{"ax" + id, "ay" + id};
    docs.push_back(flatdoc("id", id, "tags_ss", tags));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  FilterCache cache({.minSegmentDocs = 0, .admissionThreshold = 1});
  ASSERT_TRUE(cache.onReaderPublished(*reader));
  MemPool pool;
  auto uses = std::make_shared<FilterCache::UseRegistry>(&cache, *reader);
  Query::Context context(pool, *reader, {}, nullptr, {}, uses);
  PrefixQuery query("tags_ss", "a"), same("tags_ss", "a");
  auto handle = query.declareFrequency(context);
  ASSERT_TRUE(PrefixFrequency::collect(std::span(&handle, 1)));
  auto charged = context.multiTermBudget().postingsCharged();
  auto duplicate = same.declareFrequency(context);
  ASSERT_TRUE(PrefixFrequency::collect(std::span(&duplicate, 1)));
  EXPECT_EQ(charged, context.multiTermBudget().postingsCharged());

  auto* use = context.getFilterUse(query, FilterCache::AdmissionLane::EXPANSION);
  {
    SkipStatsScope work;
    EXPECT_FALSE(PrefixFrequency::atMost(std::span(&handle, 1), 3));
    EXPECT_EQ(2, SkipStats::prefixProofDocs);
    EXPECT_EQ(1, SkipStats::multitermExpansions);
    EXPECT_EQ(0, SkipStats::multitermUnionBuilds);
    EXPECT_FALSE(use->cardinality(0).has_value());
    EXPECT_FALSE(use->cardinality(1).has_value());
  }
  {
    SkipStatsScope work;
    EXPECT_TRUE(PrefixFrequency::atMost(std::array{handle, duplicate}, 4504));
    EXPECT_EQ(1, SkipStats::multitermExpansions);
    EXPECT_FALSE(use->cardinality(0).has_value());
    EXPECT_EQ(4500, use->cardinality(1));
  }
  EXPECT_TRUE(PrefixFrequency::atMost(std::span(&handle, 1), 4503));
  EXPECT_TRUE(use->look(0).has_value());
}
