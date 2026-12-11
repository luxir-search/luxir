// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/api/build.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/util/Float16.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;
namespace build = luxir::api::build;

// ---- Float16 unit tests ----

TEST(Float16, roundTripExact) {
  float exact[] = {1.0f, 0.5f, 2.0f, 0.25f, 65504.0f, 0.00006103515625f};
  for (float v : exact) {
    uint16_t bits = encodeF16(v);
    float decoded = decodeF16(bits);
    EXPECT_EQ(v, decoded) << "roundtrip failed for " << v;
  }
}

TEST(Float16, monotonicity) {
  uint16_t prev = 0;
  float prevF = 0.0f;
  for (uint16_t b = 1; b <= 0x7BFF; b++) {
    float f = decodeF16(b);
    ASSERT_GT(f, prevF) << "monotonicity violated at bits=" << b;
    ASSERT_GT(b, prev);
    prevF = f;
    prev = b;
  }
}

TEST(Float16, encodeMonotonic) {
  float vals[] = {1e-7f, 1e-6f, 1e-5f, 1e-4f, 1e-3f, 0.01f, 0.1f, 0.5f,
                  1.0f, 2.0f, 10.0f, 100.0f, 1000.0f, 65504.0f};
  uint16_t prevBits = 0;
  for (float v : vals) {
    uint16_t bits = encodeF16(v);
    ASSERT_GT(bits, prevBits) << "encode monotonicity failed at " << v;
    prevBits = bits;
  }
}

TEST(Float16, clampTiny) {
  uint16_t bits = encodeF16(1e-30f);
  EXPECT_EQ(0x0001, bits);
  EXPECT_GT(decodeF16(bits), 0.0f);
}

TEST(Float16, clampLarge) {
  uint16_t bits = encodeF16(100000.0f);
  EXPECT_EQ(0x7BFF, bits);
  EXPECT_EQ(65504.0f, decodeF16(bits));
}

TEST(Float16, nearestRounding) {
  float onePlusEps = std::nextafter(1.0f, 2.0f);
  uint16_t bits = encodeF16(onePlusEps);
  EXPECT_EQ(0x3C00, bits);
}

TEST(Float16, subnormalBoundary) {
  // 2^-24 is the smallest positive float that encodes to subnormal f16 0x0001
  float twoNeg24 = std::ldexp(1.0f, -24);
  uint16_t bits = encodeF16(twoNeg24);
  EXPECT_EQ(0x0001, bits);

  // 1.5 * 2^-24 rounds to 0x0001 or 0x0002
  float oneAndHalfNeg24 = 1.5f * twoNeg24;
  uint16_t bits2 = encodeF16(oneAndHalfNeg24);
  EXPECT_GE(bits2, 0x0001);
  EXPECT_LE(bits2, 0x0002);

  // 2^-14 - eps: should be max subnormal (0x03FF) or min normal (0x0400)
  float twoNeg14 = std::ldexp(1.0f, -14);
  float justBelow = std::nextafter(twoNeg14, 0.0f);
  uint16_t bits3 = encodeF16(justBelow);
  EXPECT_TRUE(bits3 == 0x03FF || bits3 == 0x0400)
      << "expected max subnormal or min normal, got 0x" << std::hex << bits3;

  // 65504 should encode to 0x7BFF
  EXPECT_EQ(0x7BFF, encodeF16(65504.0f));

  // 65520 is above 65504, should still clamp to 0x7BFF
  EXPECT_EQ(0x7BFF, encodeF16(65520.0f));
}

// ---- Integration tests ----

namespace {

void addJsonDoc(CollectionHelper::UpdateBuilder& update, std::string_view json) {
  update.addRaw([json](api::Map& doc, std::pmr::memory_resource& mr) {
    std::string error;
    if (!api::read_json(doc, json, mr, &error)) {
      throw std::runtime_error("bad test JSON: " + error);
    }
  });
}

struct ScoredDoc {
  std::string id;
  float score;
};

std::vector<ScoredDoc> querySparse(
    SearchEngine& engine, std::string_view field,
    std::initializer_list<std::pair<std::string_view, float>> terms,
    int limit = 10, std::string_view collection = "main") {
  auto req = localReq(engine);
  auto& cur = req->collection(collection).topDocs("q");
  auto& mr = cur.mr();

  auto& sq = cur.rawQuery().kind.emplace<api::SparseQuery>();
  sq.field = build::arenaStr(mr, field);

  using MapPair = std::pair<std::string_view, float>;
  size_t n = terms.size();
  auto* pairs = (MapPair*)mr.allocate(sizeof(MapPair) * n, alignof(MapPair));
  size_t i = 0;
  for (auto& [t, w] : terms) {
    new (&pairs[i]) MapPair(build::arenaStr(mr, t), w);
    i++;
  }
  sq.vector = api::map_view<std::string_view, float>(
      std::span<const MapPair>(pairs, n));

  cur.getScores().fields({"id"}).limit(limit);
  req->execute();

  std::vector<ScoredDoc> result;
  if (!req->ok()) return result;

  const auto* dl = req->docList("q");
  if (!dl || dl->row_count == 0) return result;

  const auto* idCol = dl->columns.find("id");
  const auto* scoreCol = dl->columns.find("_score_");
  if (!idCol || !scoreCol) return result;

  const auto& ids = std::get<api::ColStr>(idCol->kind).v;
  const auto& scores = std::get<api::ColFloat>(scoreCol->kind).v;
  for (int j = 0; j < dl->row_count; j++) {
    result.push_back({std::string(ids[j]), scores[j]});
  }
  return result;
}

std::vector<ScoredDoc> querySparsePar(
    SearchEngine& engine, std::string_view field,
    std::span<const int32_t> indices, std::span<const float> values,
    int limit = 10, std::string_view collection = "main") {
  auto req = localReq(engine);
  auto& cur = req->collection(collection).topDocs("q");
  auto& mr = cur.mr();

  auto& sq = cur.rawQuery().kind.emplace<api::SparseQuery>();
  sq.field = build::arenaStr(mr, field);

  auto* idxBuf = build::allocArray(sq.indices, indices.size(), mr);
  std::copy(indices.begin(), indices.end(), idxBuf);
  auto* valBuf = build::allocArray(sq.values, values.size(), mr);
  std::copy(values.begin(), values.end(), valBuf);

  cur.getScores().fields({"id"}).limit(limit);
  req->execute();

  std::vector<ScoredDoc> result;
  if (!req->ok()) return result;

  const auto* dl = req->docList("q");
  if (!dl || dl->row_count == 0) return result;

  const auto* idCol = dl->columns.find("id");
  const auto* scoreCol = dl->columns.find("_score_");
  if (!idCol || !scoreCol) return result;

  const auto& ids = std::get<api::ColStr>(idCol->kind).v;
  const auto& scores = std::get<api::ColFloat>(scoreCol->kind).v;
  for (int j = 0; j < dl->row_count; j++) {
    result.push_back({std::string(ids[j]), scores[j]});
  }
  return result;
}

std::string queryError(
    SearchEngine& engine, std::string_view field,
    std::initializer_list<std::pair<std::string_view, float>> terms,
    std::string_view collection = "main") {
  auto req = localReq(engine);
  auto& cur = req->collection(collection).topDocs("q");
  auto& mr = cur.mr();

  auto& sq = cur.rawQuery().kind.emplace<api::SparseQuery>();
  sq.field = build::arenaStr(mr, field);

  using MapPair = std::pair<std::string_view, float>;
  size_t n = terms.size();
  auto* pairs = (MapPair*)mr.allocate(sizeof(MapPair) * n, alignof(MapPair));
  size_t i = 0;
  for (auto& [t, w] : terms) {
    new (&pairs[i]) MapPair(build::arenaStr(mr, t), w);
    i++;
  }
  sq.vector = api::map_view<std::string_view, float>(
      std::span<const MapPair>(pairs, n));

  cur.fields({"id"}).limit(10);
  req->execute();
  return req->errorMsg();
}

float dotProduct(
    const std::vector<std::pair<std::string, float>>& docVec,
    const std::vector<std::pair<std::string, float>>& queryVec) {
  float sum = 0.0f;
  for (const auto& [qt, qw] : queryVec) {
    for (const auto& [dt, dw] : docVec) {
      if (qt == dt) {
        sum += qw * decodeF16(encodeF16(dw));
        break;
      }
    }
  }
  return sum;
}

} // namespace

class SparseVectorTest : public LuxirTest {
protected:
  void SetUp() override {
    LuxirTest::SetUp();
    SchemaBuilder sb;
    auto& sv = sb.field("sv");
    sv.type = api::FieldDef::FieldClass::SPARSE_VECTOR;
    auto& tag = sb.field("tag_s");
    tag.type = api::FieldDef::FieldClass::STRING;
    tag.index = api::FieldDef_::IndexMode::MATCH;
    auto& body = sb.field("body_w");
    body.type = api::FieldDef::FieldClass::TEXT;
    sb.set(*luxirNode->getCollection("main"));
  }
};

TEST_F(SparseVectorTest, stringMapBasic) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"apple": 1.0, "banana": 2.0}})");
  addJsonDoc(b, R"({"id": "2", "sv": {"apple": 3.0, "cherry": 1.5}})");
  addJsonDoc(b, R"({"id": "3", "sv": {"banana": 1.0}})");
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv", {{"apple", 1.0f}});
  ASSERT_EQ(2u, results.size());
  EXPECT_EQ("2", results[0].id);
  EXPECT_EQ("1", results[1].id);
  EXPECT_NEAR(decodeF16(encodeF16(3.0f)), results[0].score, 1e-3f);
  EXPECT_NEAR(decodeF16(encodeF16(1.0f)), results[1].score, 1e-3f);
}

TEST_F(SparseVectorTest, dotProductScoring) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"a": 2.0, "b": 3.0, "c": 1.0}})");
  addJsonDoc(b, R"({"id": "2", "sv": {"a": 1.0, "b": 1.0}})");
  addJsonDoc(b, R"({"id": "3", "sv": {"c": 5.0}})");
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv",
      {{"a", 1.0f}, {"b", 2.0f}, {"c", 0.5f}});
  ASSERT_EQ(3u, results.size());
  EXPECT_EQ("1", results[0].id);
  EXPECT_EQ("2", results[1].id);
  EXPECT_EQ("3", results[2].id);

  std::vector<std::pair<std::string, float>> qvec = {{"a", 1.0f}, {"b", 2.0f}, {"c", 0.5f}};
  float expected1 = dotProduct({{"a", 2.0f}, {"b", 3.0f}, {"c", 1.0f}}, qvec);
  float expected2 = dotProduct({{"a", 1.0f}, {"b", 1.0f}}, qvec);
  float expected3 = dotProduct({{"c", 5.0f}}, qvec);
  EXPECT_NEAR(expected1, results[0].score, 0.05f);
  EXPECT_NEAR(expected2, results[1].score, 0.05f);
  EXPECT_NEAR(expected3, results[2].score, 0.05f);
}

TEST_F(SparseVectorTest, parallelArrayFormat) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"indices": [100, 200], "values": [1.5, 2.5]}})");
  addJsonDoc(b, R"({"id": "2", "sv": {"indices": [100, 300], "values": [3.0, 1.0]}})");
  b.commit();
  helper.submit(b);

  int32_t indices[] = {100};
  float values[] = {1.0f};
  auto results = querySparsePar(helper.getSearchEngine(), "sv",
      std::span(indices), std::span(values));
  ASSERT_EQ(2u, results.size());
  EXPECT_EQ("2", results[0].id);
  EXPECT_EQ("1", results[1].id);
}

TEST_F(SparseVectorTest, parallelArrayIntValues) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"indices": [1, 2], "values": [1, 2]}})");
  b.commit();
  helper.submit(b);

  int32_t indices[] = {1, 2};
  float values[] = {1.0f, 1.0f};
  auto results = querySparsePar(helper.getSearchEngine(), "sv",
      std::span(indices), std::span(values));
  ASSERT_EQ(1u, results.size());
  EXPECT_EQ("1", results[0].id);
  EXPECT_GT(results[0].score, 0.0f);
}

TEST_F(SparseVectorTest, emptyVector) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"apple": 1.0}})");
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv", {{"zzz", 1.0f}});
  EXPECT_EQ(0u, results.size());
}

TEST_F(SparseVectorTest, nullFieldValue) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": null})");
  addJsonDoc(b, R"({"id": "2", "sv": {"apple": 1.0}})");
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv", {{"apple", 1.0f}});
  ASSERT_EQ(1u, results.size());
  EXPECT_EQ("2", results[0].id);
}

TEST_F(SparseVectorTest, indexErrorNegativeWeight) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"apple": -1.0}})");
  b.commit();
  auto result = helper.submit(b);
  EXPECT_FALSE(result.success);
}

TEST_F(SparseVectorTest, indexErrorZeroWeightOmitted) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"apple": 0.0, "banana": 1.0}})");
  b.commit();
  auto result = helper.submit(b);
  EXPECT_TRUE(result.success);

  auto results = querySparse(helper.getSearchEngine(), "sv", {{"apple", 1.0f}});
  EXPECT_EQ(0u, results.size());
  results = querySparse(helper.getSearchEngine(), "sv", {{"banana", 1.0f}});
  ASSERT_EQ(1u, results.size());
}

TEST_F(SparseVectorTest, indexErrorMismatchedLengths) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"indices": [1, 2], "values": [1.0]}})");
  b.commit();
  auto result = helper.submit(b);
  EXPECT_FALSE(result.success);
}

TEST_F(SparseVectorTest, indexErrorNanWeight) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"apple": "NaN"}})");
  b.commit();
  auto result = helper.submit(b);
  EXPECT_FALSE(result.success);
}

TEST_F(SparseVectorTest, indexErrorInfWeight) {
  CollectionHelper helper;
  {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, R"({"id": "1", "sv": {"apple": 1e38}})");
    b.commit();
    auto result = helper.submit(b);
    // 1e38 is a valid finite float, it should succeed (clamped to f16 max)
    EXPECT_TRUE(result.success);
  }
}

TEST_F(SparseVectorTest, queryErrorOnNonSparseField) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "tag_s": "hello"})");
  b.commit();
  helper.submit(b);

  auto err = queryError(helper.getSearchEngine(), "tag_s", {{"hello", 1.0f}});
  EXPECT_NE(std::string::npos, err.find("non-sparse_vector"));
}

TEST_F(SparseVectorTest, queryErrorNegativeWeight) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"apple": 1.0}})");
  b.commit();
  helper.submit(b);

  auto err = queryError(helper.getSearchEngine(), "sv", {{"apple", -1.0f}});
  EXPECT_FALSE(err.empty());
}

TEST_F(SparseVectorTest, queryErrorInfWeight) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"apple": 1.0}})");
  b.commit();
  helper.submit(b);

  auto err = queryError(helper.getSearchEngine(), "sv",
      {{"apple", std::numeric_limits<float>::infinity()}});
  EXPECT_FALSE(err.empty());
}

TEST_F(SparseVectorTest, queryZeroWeightOmitted) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"apple": 1.0, "banana": 2.0}})");
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv",
      {{"apple", 0.0f}, {"banana", 1.0f}});
  ASSERT_EQ(1u, results.size());
  EXPECT_NEAR(decodeF16(encodeF16(2.0f)), results[0].score, 0.01f);
}

TEST_F(SparseVectorTest, multiSegmentSearch) {
  CollectionHelper helper;

  {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, R"({"id": "1", "sv": {"cat": 2.0, "dog": 1.0}})");
    b.commit();
    helper.submit(b);
  }
  {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, R"({"id": "2", "sv": {"cat": 1.0, "fish": 3.0}})");
    b.commit();
    helper.submit(b);
  }
  {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, R"({"id": "3", "sv": {"dog": 4.0}})");
    b.commit();
    helper.submit(b);
  }

  auto results = querySparse(helper.getSearchEngine(), "sv",
      {{"cat", 1.0f}, {"dog", 1.0f}});
  ASSERT_EQ(3u, results.size());
  EXPECT_EQ("3", results[0].id);
  EXPECT_EQ("1", results[1].id);
  EXPECT_EQ("2", results[2].id);
}

TEST_F(SparseVectorTest, afterMerge) {
  CollectionHelper helper;

  {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, R"({"id": "1", "sv": {"x": 1.0}})");
    b.commit();
    helper.submit(b);
  }
  {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, R"({"id": "2", "sv": {"x": 2.0}})");
    b.commit();
    helper.submit(b);
  }

  {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, R"({"id": "3", "sv": {"x": 3.0}})");
    b.commit(false, 1);
    helper.submit(b);
  }

  auto results = querySparse(helper.getSearchEngine(), "sv", {{"x", 1.0f}});
  ASSERT_EQ(3u, results.size());
  EXPECT_EQ("3", results[0].id);
  EXPECT_EQ("2", results[1].id);
  EXPECT_EQ("1", results[2].id);
}

TEST_F(SparseVectorTest, withDeletions) {
  CollectionHelper helper;
  {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, R"({"id": "1", "sv": {"term": 10.0}})");
    addJsonDoc(b, R"({"id": "2", "sv": {"term": 5.0}})");
    addJsonDoc(b, R"({"id": "3", "sv": {"term": 1.0}})");
    b.commit();
    helper.submit(b);
  }

  helper.deleteById("1");
  helper.commit();

  auto results = querySparse(helper.getSearchEngine(), "sv", {{"term", 1.0f}});
  ASSERT_EQ(2u, results.size());
  EXPECT_EQ("2", results[0].id);
  EXPECT_EQ("3", results[1].id);
}

TEST_F(SparseVectorTest, withFilter) {
  CollectionHelper helper;
  {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, R"({"id": "1", "sv": {"word": 10.0}, "tag_s": "A"})");
    addJsonDoc(b, R"({"id": "2", "sv": {"word": 5.0}, "tag_s": "B"})");
    addJsonDoc(b, R"({"id": "3", "sv": {"word": 1.0}, "tag_s": "A"})");
    b.commit();
    helper.submit(b);
  }

  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  auto& mr = cur.mr();

  cur.rawQuery() = qb::sparse(mr, "sv", {{"word", 1.0f}});
  cur.filter(qb::match(mr, "tag_s", "A"));
  cur.getScores().fields({"id"}).limit(10);
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();

  const auto* dl = req->docList("q");
  ASSERT_NE(nullptr, dl);
  ASSERT_EQ(2, dl->row_count);
  const auto& ids = std::get<api::ColStr>(dl->columns.at("id").kind).v;
  EXPECT_EQ("1", ids[0]);
  EXPECT_EQ("3", ids[1]);
}

TEST_F(SparseVectorTest, overwriteDoc) {
  CollectionHelper helper;
  {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, R"({"id": "1", "sv": {"term": 1.0}})");
    b.commit();
    helper.submit(b);
  }

  {
    CollectionHelper::UpdateBuilder b;
    b.overwrite();
    addJsonDoc(b, R"({"id": "1", "sv": {"term": 10.0}})");
    b.commit();
    helper.submit(b);
  }

  auto results = querySparse(helper.getSearchEngine(), "sv", {{"term", 1.0f}});
  ASSERT_EQ(1u, results.size());
  EXPECT_EQ("1", results[0].id);
  EXPECT_NEAR(decodeF16(encodeF16(10.0f)), results[0].score, 0.1f);
}

TEST_F(SparseVectorTest, manyTermsPerDoc) {
  CollectionHelper helper;
  std::string json = R"({"id": "1", "sv": {)";
  for (int i = 0; i < 100; i++) {
    if (i > 0) json += ", ";
    json += "\"t" + std::to_string(i) + "\": " + std::to_string(1.0f + i * 0.1f);
  }
  json += "}}";

  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, json);
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv",
      {{"t0", 1.0f}, {"t50", 1.0f}, {"t99", 1.0f}});
  ASSERT_EQ(1u, results.size());
  EXPECT_EQ("1", results[0].id);
  EXPECT_GT(results[0].score, 0.0f);
}

TEST_F(SparseVectorTest, manyDocsTopK) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  for (int i = 0; i < 50; i++) {
    std::string json = R"({"id": ")" + std::to_string(i) +
        R"(", "sv": {"common": )" + std::to_string(0.1f + i * 0.2f) + "}}";
    addJsonDoc(b, json);
  }
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv",
      {{"common", 1.0f}}, 5);
  ASSERT_EQ(5u, results.size());
  for (size_t i = 1; i < results.size(); i++) {
    EXPECT_GE(results[i-1].score, results[i].score);
  }
  EXPECT_EQ("49", results[0].id);
}

TEST_F(SparseVectorTest, parallelArrayAndStringMapSameField) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"apple": 2.0, "banana": 1.0}})");
  addJsonDoc(b, R"({"id": "2", "sv": {"indices": [100], "values": [3.0]}})");
  b.commit();
  helper.submit(b);

  auto r1 = querySparse(helper.getSearchEngine(), "sv", {{"apple", 1.0f}});
  ASSERT_EQ(1u, r1.size());
  EXPECT_EQ("1", r1[0].id);

  int32_t idx[] = {100};
  float val[] = {1.0f};
  auto r2 = querySparsePar(helper.getSearchEngine(), "sv",
      std::span(idx), std::span(val));
  ASSERT_EQ(1u, r2.size());
  EXPECT_EQ("2", r2[0].id);
}

TEST_F(SparseVectorTest, stringMapKeysNamedValuesIndices) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"values": 1.2, "ethics": 0.9}})");
  addJsonDoc(b, R"({"id": "2", "sv": {"indices": 2.5, "other": 0.5}})");
  b.commit();
  auto result = helper.submit(b);
  EXPECT_TRUE(result.success) << "Should index docs with 'values'/'indices' string keys";

  auto r1 = querySparse(helper.getSearchEngine(), "sv", {{"values", 1.0f}});
  ASSERT_EQ(1u, r1.size());
  EXPECT_EQ("1", r1[0].id);

  auto r2 = querySparse(helper.getSearchEngine(), "sv", {{"indices", 1.0f}});
  ASSERT_EQ(1u, r2.size());
  EXPECT_EQ("2", r2[0].id);
}

TEST_F(SparseVectorTest, queryViaJson) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"term_a": 2.0}})");
  addJsonDoc(b, R"({"id": "2", "sv": {"term_a": 1.0}})");
  b.commit();
  helper.submit(b);

  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  std::pmr::memory_resource& mr = cur.mr();

  std::string_view queryJson = R"({"sparse": {"field": "sv", "vector": {"term_a": 1.5}}})";
  api::Query parsed;
  std::string error;
  if (!api::read_json(parsed, queryJson, mr, &error)) {
    FAIL() << "Failed to parse query JSON: " << error;
  }
  cur.rawQuery() = parsed;
  cur.getScores().fields({"id"}).limit(10);
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();

  const auto* dl = req->docList("q");
  ASSERT_NE(nullptr, dl);
  ASSERT_EQ(2, dl->row_count);
  const auto& ids = std::get<api::ColStr>(dl->columns.at("id").kind).v;
  const auto& scores = std::get<api::ColFloat>(dl->columns.at("_score_").kind).v;
  EXPECT_EQ("1", ids[0]);
  EXPECT_EQ("2", ids[1]);
  EXPECT_NEAR(1.5f * decodeF16(encodeF16(2.0f)), scores[0], 0.05f);
  EXPECT_NEAR(1.5f * decodeF16(encodeF16(1.0f)), scores[1], 0.05f);
}

TEST_F(SparseVectorTest, blockMaxWandPruningMedium) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;

  // 200 docs (> 128 = DOCS_BLOCK_SIZE) to ensure impact blocks are written
  for (int i = 0; i < 200; i++) {
    std::string json = R"({"id": "lo)" + std::to_string(i) +
        R"(", "sv": {"common": 0.1, "rare": 0.01}})";
    addJsonDoc(b, json);
  }
  addJsonDoc(b, R"({"id": "hi", "sv": {"common": 0.1, "rare": 50.0}})");
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv",
      {{"common", 0.1f}, {"rare", 1.0f}}, 1);
  ASSERT_GE(results.size(), 1u);
  EXPECT_EQ("hi", results[0].id);
}

TEST_F(SparseVectorTest, blockMaxWandPruningLarge) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;

  // 5000 docs (> 4096 = L1 group boundary) to exercise L1 group impacts.
  // Each doc gets a distinct weight so the top-K ranking is unambiguous.
  for (int i = 0; i < 5000; i++) {
    float w = 0.01f + (float)i * 0.01f;
    std::string json = R"({"id": "d)" + std::to_string(i) +
        R"(", "sv": {"term": )" + std::to_string(w) + "}}";
    addJsonDoc(b, json);
  }
  // One high-scoring doc
  addJsonDoc(b, R"({"id": "best", "sv": {"term": 500.0}})");
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv",
      {{"term", 1.0f}}, 5);
  ASSERT_GE(results.size(), 1u);
  EXPECT_EQ("best", results[0].id);
  EXPECT_NEAR(decodeF16(encodeF16(500.0f)), results[0].score, 1.0f);

  // Verify descending order (ties allowed from f16 rounding)
  for (size_t i = 1; i < results.size(); i++) {
    EXPECT_GE(results[i-1].score, results[i].score);
  }
}

TEST_F(SparseVectorTest, f16PrecisionInScoring) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"t": 1.0002}})");
  addJsonDoc(b, R"({"id": "2", "sv": {"t": 1.0}})");
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv", {{"t", 1.0f}});
  ASSERT_EQ(2u, results.size());
  EXPECT_EQ(results[0].score, results[1].score);
}

TEST_F(SparseVectorTest, largeWeightClampsToF16Max) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"t": 100000.0}})");
  addJsonDoc(b, R"({"id": "2", "sv": {"t": 65504.0}})");
  b.commit();
  helper.submit(b);

  auto results = querySparse(helper.getSearchEngine(), "sv", {{"t", 1.0f}});
  ASSERT_EQ(2u, results.size());
  EXPECT_EQ(results[0].score, results[1].score);
  EXPECT_NEAR(65504.0f, results[0].score, 1.0f);
}

TEST_F(SparseVectorTest, sparseInBooleanWithTerm) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"term": 2.0}, "body_w": "hello world"})");
  addJsonDoc(b, R"({"id": "2", "sv": {"term": 1.0}, "body_w": "hello"})");
  addJsonDoc(b, R"({"id": "3", "body_w": "hello world foo"})");
  b.commit();
  helper.submit(b);

  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  auto& mr = cur.mr();

  cur.rawQuery() = qb::boolean(mr,
      {},
      {qb::sparse(mr, "sv", {{"term", 1.0f}}),
       qb::match(mr, "body_w", "hello")});
  cur.getScores().fields({"id"}).limit(10);
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();

  const auto* dl = req->docList("q");
  ASSERT_NE(nullptr, dl);
  EXPECT_GE(dl->row_count, 1);
}

TEST_F(SparseVectorTest, sparseWithSelectiveFilter) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  for (int i = 0; i < 50; i++) {
    std::string tag = (i % 10 == 0) ? "rare" : "common";
    std::string json = R"({"id": ")" + std::to_string(i) +
        R"(", "sv": {"t": )" + std::to_string(1.0f + i * 0.1f) +
        R"(}, "tag_s": ")" + tag + R"("})";
    addJsonDoc(b, json);
  }
  b.commit();
  helper.submit(b);

  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  auto& mr = cur.mr();

  cur.rawQuery() = qb::sparse(mr, "sv", {{"t", 1.0f}});
  cur.filter(qb::match(mr, "tag_s", "rare"));
  cur.getScores().fields({"id"}).limit(10);
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();

  const auto* dl = req->docList("q");
  ASSERT_NE(nullptr, dl);
  EXPECT_EQ(5, dl->row_count);
}

TEST_F(SparseVectorTest, indexDuplicateTermRejected) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id": "1", "sv": {"indices": [5, 5], "values": [1.0, 2.0]}})");
  b.commit();
  auto result = helper.submit(b);
  EXPECT_FALSE(result.success);
}

TEST_F(SparseVectorTest, presenceSurvivesMerge) {
  CollectionHelper helper;
  for (int segment = 0; segment < 2; segment++) {
    CollectionHelper::UpdateBuilder b;
    addJsonDoc(b, segment == 0 ? R"({"id":"a","sv":{"x":2}})" : R"({"id":"b","sv":{"y":3}})");
    addJsonDoc(b, segment == 0 ? R"({"id":"empty","sv":{}})" : R"({"id":"zero","sv":{"x":0}})");
    b.commit(true, segment == 0 ? 0 : 1);
    ASSERT_TRUE(helper.submit(b).success);
    auto req = localReq(helper.getSearchEngine());
    auto& op = req->collection("main").topDocs("q").fields({"id"}).limit(10);
    op.rawQuery() = qb::exists(req->mr, "sv");
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    ASSERT_NE(nullptr, req->docList("q"));
    EXPECT_EQ(segment + 1, req->docList("q")->row_count);
  }
}

TEST_F(SparseVectorTest, nestedSparseQuery) {
  CollectionHelper helper;
  SchemaBuilder schema;
  schema.field("items").type = api::FieldDef::FieldClass::NESTED;
  schema.field("items.sv").type = api::FieldDef::FieldClass::SPARSE_VECTOR;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder b;
  addJsonDoc(b, R"({"id":"a","items":[{"sv":{"x":2}},{"sv":{"x":5}}]})");
  addJsonDoc(b, R"({"id":"b","items":[{"sv":{"y":3}},{"sv":{"x":1}}]})");
  b.commit();
  ASSERT_TRUE(helper.submit(b).success);
  auto results = querySparse(helper.getSearchEngine(), "items.sv", {{"x", 1.0f}});
  ASSERT_EQ(2u, results.size());
  EXPECT_EQ("a", results[0].id);
  EXPECT_FLOAT_EQ(5.0f, results[0].score);
  EXPECT_EQ("b", results[1].id);
  EXPECT_FLOAT_EQ(1.0f, results[1].score);
}
