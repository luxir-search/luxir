// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <memory_resource>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/api/build.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/FilterCache.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ops/FacetOp.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

namespace {

namespace api = luxir::api;
namespace build = luxir::api::build;
using namespace luxir;
using namespace luxir::test;

api::QueryFacet& queryFacet(OpCursor& cursor) {
  return cursor.rawOp().kind.emplace<api::QueryFacet>();
}

api::QueryBucket* addBuckets(api::QueryFacet& facet,
                             std::pmr::memory_resource& mr,
                             size_t count) {
  return build::allocArray(facet.buckets, count, mr);
}

void setBucket(api::QueryBucket& bucket, std::pmr::memory_resource& mr,
               std::string_view name, const api::Query& query) {
  bucket.name = build::arenaStr(mr, name);
  auto* stored = build::allocMessage<api::Query>(mr);
  *stored = query;
  bucket.query = stored;
}

void setSelected(api::QueryFacet& facet, std::pmr::memory_resource& mr,
                 std::initializer_list<std::string_view> names,
                 bool scalar = false) {
  auto* selected = build::allocMessage<api::Val>(mr);
  if (scalar) {
    selected->kind = build::arenaStr(mr, *names.begin());
  } else {
    auto& strings = selected->kind.emplace<api::ArrStr>();
    auto* values = build::allocArray(strings.v, names.size(), mr);
    size_t i = 0;
    for (std::string_view name : names) {
      values[i++] = build::arenaStr(mr, name);
    }
  }
  facet.selected = selected;
}

void expectError(LocalReq& request, std::string_view text) {
  ExpectLog quiet("Search request rejected");
  request.execute();
  ASSERT_FALSE(request.ok());
  EXPECT_NE(std::string::npos, request.errorMsg().find(text))
      << request.errorMsg();
}

std::vector<std::pair<std::string, int64_t>> queryRows(
    const api::FacetResult& result) {
  const auto& ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
  std::vector<std::pair<std::string, int64_t>> rows;
  for (size_t i = 0; i < ids.size(); i++) {
    rows.emplace_back(ids[i], result.counts[i]);
  }
  return rows;
}

api::ExprOp& addExprOp(api::QueryFacet& facet,
                       std::pmr::memory_resource& mr,
                       std::string_view name,
                       std::string_view expression,
                       size_t capacity = 1) {
  auto* op = build::mapSlot<api::SearchOp>(facet.ops, capacity, name, mr);
  auto& expr = op->kind.emplace<api::ExprOp>();
  expr.expr = build::arenaStr(mr, expression);
  return expr;
}

api::FieldFacet& addFieldFacetOp(api::QueryFacet& facet,
                                 std::pmr::memory_resource& mr,
                                 std::string_view name,
                                 std::string_view field,
                                 size_t capacity = 1) {
  auto* op = build::mapSlot<api::SearchOp>(
      facet.ops, capacity, name, mr);
  auto& child = op->kind.emplace<api::FieldFacet>();
  child.field = build::arenaStr(mr, field);
  child.limit = -1;
  return child;
}

struct VectorFacetDoc {
  float x;
  int64_t price;
  bool keep;
  bool hasVector;
  std::string_view brand;
};

constexpr std::array VECTOR_FACET_DOCS{
  VectorFacetDoc{0.0f, 0, true, true, "red"},
  VectorFacetDoc{1.0f, 10, true, true, "blue"},
  VectorFacetDoc{2.0f, 20, false, true, "red"},
  VectorFacetDoc{3.0f, 30, true, true, "blue"},
  VectorFacetDoc{0.0f, 40, true, false, "red"},
  VectorFacetDoc{4.0f, 50, false, true, "blue"},
};

void installVectorFacetSchema(Collection& collection) {
  SchemaBuilder schema;
  auto& vectors = schema.templ("_v");
  vectors.type = api::FieldDef::FieldClass::VECTOR;
  vectors.column = true;
  vectors.metric = api::VectorMetric::L2;
  vectors.dims = 2;
  schema.set(collection);
}

void indexVectorFacetCorpus(CollectionHelper& helper) {
  helper.indexAll(std::array{
    flatdoc("id", "a", "scope_s", "keep", "brand_s", "red",
            "price_i", 0, "embedding_v", std::vector<float>{0, 0}),
    flatdoc("id", "b", "scope_s", "keep", "brand_s", "blue",
            "price_i", 10, "embedding_v", std::vector<float>{1, 0}),
    flatdoc("id", "c", "scope_s", "drop", "brand_s", "red",
            "price_i", 20, "embedding_v", std::vector<float>{2, 0}),
  }, UpdateMessage::COMMIT);
  helper.indexAll(std::array{
    flatdoc("id", "d", "scope_s", "keep", "brand_s", "blue",
            "price_i", 30, "embedding_v", std::vector<float>{3, 0}),
    flatdoc("id", "e", "scope_s", "keep", "brand_s", "red",
            "price_i", 40),
    flatdoc("id", "f", "scope_s", "drop", "brand_s", "blue",
            "price_i", 50, "embedding_v", std::vector<float>{4, 0}),
  }, UpdateMessage::COMMIT);
}

std::vector<const VectorFacetDoc*> bruteKnn(
    float queryX, size_t k, bool keepOnly) {
  std::vector<std::pair<float, const VectorFacetDoc*>> candidates;
  for (const VectorFacetDoc& doc : VECTOR_FACET_DOCS) {
    if (!doc.hasVector || (keepOnly && !doc.keep)) continue;
    float delta = doc.x - queryX;
    candidates.push_back({delta * delta, &doc});
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const auto& left, const auto& right) {
              return left.first < right.first;
            });
  std::vector<const VectorFacetDoc*> result;
  size_t count = std::min(k, candidates.size());
  result.reserve(count);
  for (size_t i = 0; i < count; i++) {
    result.push_back(candidates[i].second);
  }
  return result;
}

TEST(QueryFacetJson, ObjectFormPreservesOrderAndQuerySugar) {
  std::pmr::monotonic_buffer_resource mr;
  api::SearchOp op;
  ASSERT_TRUE(api::read_json(op, R"json({"query_facet":{
    "buckets":{
      "cheap":"price_i:[* TO 100]",
      "mid":{"range":{"field":"price_i","gte":100,"lt":1000}}
    },
    "ops":{"metric":{"expr_op":"count"}},
    "selected":"cheap"
  }})json", mr));

  const auto& facet = std::get<api::QueryFacet>(op.kind);
  ASSERT_EQ(2u, facet.buckets.size());
  EXPECT_EQ("cheap", facet.buckets[0].name);
  EXPECT_EQ("mid", facet.buckets[1].name);
  ASSERT_TRUE(facet.buckets[0].query.has_value());
  EXPECT_EQ("price_i:[* TO 100]",
            std::get<api::ExprQuery>(facet.buckets[0].query->kind).q);
  EXPECT_TRUE(std::holds_alternative<api::RangeQuery>(
      facet.buckets[1].query->kind));
  ASSERT_TRUE(facet.selected.has_value());
  EXPECT_EQ("cheap", std::get<std::string_view>(facet.selected->kind));
  ASSERT_NE(nullptr, facet.ops.find("metric"));
}

TEST(QueryFacetJson, RejectsInvalidBucketObjectsAndUnknownKeys) {
  for (std::string_view json : {
           R"({"query_facet":{"buckets":{"":{"all":true}}}})",
           R"({"query_facet":{"buckets":{"a":{"all":true},"a":{"all":true}}}})",
           R"({"query_facet":{"buckets":[{"name":"a","query":{"all":true}}]}})",
           R"({"query_facet":{"buckets":{"a":{"all":true}},"bogus":1}})",
       }) {
    std::pmr::monotonic_buffer_resource mr;
    api::SearchOp op;
    std::string error;
    EXPECT_FALSE(api::read_json(op, json, mr, &error)) << json;
    EXPECT_FALSE(error.empty()) << json;
  }
}

TEST(QueryFacetJson, SelectedArrayAndEchoUseObjectForm) {
  std::pmr::monotonic_buffer_resource mr;
  api::SearchOp op;
  ASSERT_TRUE(api::read_json(op, R"json({"query_facet":{
    "buckets":{"cheap":"price_i:[* TO 100]","mid":{"all":true}},
    "ops":{"metric":{"expr_op":"count"}},
    "selected":["cheap","mid"],"selection_mode":"all"
  }})json", mr));
  const auto& facet = std::get<api::QueryFacet>(op.kind);
  ASSERT_TRUE(facet.selected.has_value());
  ASSERT_TRUE(std::holds_alternative<api::ArrStr>(facet.selected->kind));
  EXPECT_EQ(api::SelectionMode::ALL, facet.selection_mode.value_or(api::SelectionMode::ANY));

  std::string encoded;
  ASSERT_TRUE(api::write_json(op, encoded));
  EXPECT_EQ(R"({"query_facet":{"buckets":{"cheap":{"expr":{"q":"price_i:[* TO 100]"}},"mid":{"all":true}},"ops":{"metric":{"expr_op":{"expr":"count"}}},"selected":["cheap","mid"],"selection_mode":"all"}})",
            encoded);

  std::pmr::monotonic_buffer_resource echoMr;
  api::SearchOp echoed;
  ASSERT_TRUE(api::read_json(echoed, encoded, echoMr));
  const auto& echoedFacet = std::get<api::QueryFacet>(echoed.kind);
  ASSERT_EQ(2u, echoedFacet.buckets.size());
  EXPECT_EQ("cheap", echoedFacet.buckets[0].name);
  EXPECT_EQ("mid", echoedFacet.buckets[1].name);
}

class QueryFacetParserTest : public LuxirTest {
protected:
  std::unique_ptr<CollectionHelper> helper;

  void SetUp() override {
    helper = std::make_unique<CollectionHelper>();
  }

  api::QueryFacet& addValidFacet(OpCursor& cursor) {
    auto& facet = queryFacet(cursor);
    auto* buckets = addBuckets(facet, cursor.mr(), 2);
    setBucket(buckets[0], cursor.mr(), "cheap", qb::all());
    setBucket(buckets[1], cursor.mr(), "mid",
              qb::match(cursor.mr(), "brand_s", "acme"));
    return facet;
  }
};

TEST_F(QueryFacetParserTest, ProgrammaticNamesAndSelectionsAreValidated) {
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().facet("prices", "brand_s");
    auto& op = cursor.rawOp();
    ASSERT_TRUE(api::read_json(op, R"({"query_facet":{"buckets":{}}})", cursor.mr()));
    expectError(*request, "query_facet buckets must be nonempty");
  }
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().facet("prices", "brand_s");
    auto& facet = queryFacet(cursor);
    auto* buckets = addBuckets(facet, cursor.mr(), 1);
    setBucket(buckets[0], cursor.mr(), "", qb::all());
    expectError(*request, "query_facet bucket names must be nonempty");
  }
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().facet("prices", "brand_s");
    auto& facet = queryFacet(cursor);
    auto* buckets = addBuckets(facet, cursor.mr(), 2);
    setBucket(buckets[0], cursor.mr(), "same", qb::all());
    setBucket(buckets[1], cursor.mr(), "same", qb::all());
    expectError(*request, "duplicate query_facet bucket name 'same'");
  }
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().facet("prices", "brand_s");
    auto& facet = addValidFacet(cursor);
    setSelected(facet, cursor.mr(), {"unknown"}, true);
    expectError(*request, "selected bucket name 'unknown'");
  }
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().facet("prices", "brand_s");
    auto& facet = addValidFacet(cursor);
    setSelected(facet, cursor.mr(), {"cheap", "cheap"});
    expectError(*request, "duplicate selected bucket name 'cheap'");
  }
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().facet("prices", "brand_s");
    auto& facet = addValidFacet(cursor);
    auto* selected = build::allocMessage<api::Val>(cursor.mr());
    selected->kind = int64_t{1};
    facet.selected = selected;
    expectError(*request, "selected values must be strings");
  }
}

TEST_F(QueryFacetParserTest, SelectedPlacementMatchesOtherFacets) {
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->facet("prices", "brand_s");
    auto& facet = addValidFacet(cursor);
    setSelected(facet, cursor.mr(), {"cheap"}, true);
    expectError(*request, "facet 'prices' at request root: selected is only supported on facets directly inside TopDocs.ops");
  }
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& outer = request->facet("outer", "brand_s");
    auto& cursor = outer.facet("prices", "brand_s");
    auto& facet = addValidFacet(cursor);
    setSelected(facet, cursor.mr(), {"cheap"}, true);
    expectError(*request, "facet 'prices' at nested facet bucket: selected is only supported on facets directly inside TopDocs.ops");
  }
}

TEST_F(QueryFacetParserTest, SelectionModeAllAllowsEmptySelection) {
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().facet("prices", "brand_s");
    auto& facet = addValidFacet(cursor);
    facet.selection_mode = api::SelectionMode::ALL;
    request->execute();
    ASSERT_OK(request);
  }
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().facet("prices", "brand_s");
    auto& facet = addValidFacet(cursor);
    facet.selection_mode = (api::SelectionMode)99;
    expectError(*request, "facet 'prices': selection_mode must be ANY or ALL");
  }
}

TEST_F(QueryFacetParserTest, ValidationPrecedesExecution) {
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().facet("prices", "brand_s");
    auto& facet = queryFacet(cursor);
    auto* buckets = addBuckets(facet, cursor.mr(), 1);
    buckets[0].name = build::arenaStr(cursor.mr(), "cheap");
    expectError(*request, "query_facet bucket 'cheap' requires a query");
  }
  {
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().facet("prices", "brand_s");
    auto& facet = queryFacet(cursor);
    auto* buckets = addBuckets(facet, cursor.mr(), 1);
    setBucket(buckets[0], cursor.mr(), "bad",
              qb::match(cursor.mr(), "nope_x", "acme"));
    expectError(*request, "nope_x");
  }
  {
    helper->index(flatdoc("id", "1", "brand_s", "acme"),
                  UpdateMessage::COMMIT);
    auto request = localReq(luxirNode->getSearchEngine());
    auto& cursor = request->topDocs("q").allQuery().countLimit()
        .facet("prices", "brand_s");
    auto& facet = addValidFacet(cursor);
    setSelected(facet, cursor.mr(), {"cheap", "mid"});
    facet.selection_mode = api::SelectionMode::ALL;
    request->execute(false);
    ASSERT_TRUE(request->ok()) << request->errorMsg();
    EXPECT_EQ(1, request->getMatchCount("q"));
    EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                  {"cheap", 1}, {"mid", 1}}),
              queryRows(*request->docList("q")->ops.at("prices")->facetResult()));
  }
}

TEST_F(QueryFacetParserTest, UnusedSelectionRefinerIsNotPlanned) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "stock_s", "yes"),
    flatdoc("id", "2", "brand_s", "beta", "stock_s", "yes"),
    flatdoc("id", "3", "brand_s", "acme", "stock_s", "no"),
  }, UpdateMessage::COMMIT);

  SkipStatsScope stats;
  auto request = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"json({"ops":{"q":{"top_docs":{
    "limit":0,
    "filter":[{"match":{"field":"stock_s","val":"yes"}}],
    "ops":{"brands":{"query_facet":{
      "buckets":{"acme":{"match":{"field":"brand_s","val":"acme"}},
                 "beta":{"match":{"field":"brand_s","val":"beta"}}},
      "selected":"acme"}}}}}}})json",
      request->rawRequest(), request->mr);
  request->collection("main");
  request->execute(false);
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(1, SkipStats::selectionRefinersElided);
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"acme", 1}, {"beta", 1}}),
            queryRows(*request->docList("q")->ops.at("brands")->facetResult()));
}

TEST_F(QueryFacetParserTest, OrderedOverlappingBucketsRespectIncomingDomain) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "scope_s", "keep", "brand_s", "acme", "price_i", 50),
    flatdoc("id", "2", "scope_s", "keep", "brand_s", "acme", "price_i", 100),
    flatdoc("id", "3", "scope_s", "keep", "brand_s", "beta", "price_i", 150),
    flatdoc("id", "4", "scope_s", "drop", "brand_s", "beta", "price_i", 250),
    flatdoc("id", "5", "scope_s", "keep", "brand_s", "gamma", "price_i", 900),
  }, UpdateMessage::COMMIT);

  auto request = localReq(helper.getSearchEngine());
  auto& top = request->topDocs("q").allQuery().countLimit()
      .matchFilter("scope_s", "keep");
  auto& cursor = top.facet("tiers", "brand_s");
  auto& facet = queryFacet(cursor);
  auto* buckets = addBuckets(facet, cursor.mr(), 4);
  setBucket(buckets[0], cursor.mr(), "cheap",
            qb::range(cursor.mr(), "price_i", nullptr, nullptr, nullptr,
                      qb::valI64(cursor.mr(), 100)));
  setBucket(buckets[1], cursor.mr(), "mid",
            qb::range(cursor.mr(), "price_i",
                      qb::valI64(cursor.mr(), 100), nullptr, nullptr,
                      qb::valI64(cursor.mr(), 300)));
  setBucket(buckets[2], cursor.mr(), "under_200",
            qb::range(cursor.mr(), "price_i", nullptr, nullptr, nullptr,
                      qb::valI64(cursor.mr(), 200)));
  setBucket(buckets[3], cursor.mr(), "zero",
            qb::match(cursor.mr(), "brand_s", "none"));
  request->execute(false);

  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(4, request->getMatchCount("q"));
  const auto& result = *request->docList("q")->ops.at("tiers")->facetResult();
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"cheap", 1}, {"mid", 2}, {"under_200", 3}, {"zero", 0}}),
            queryRows(result));
  EXPECT_FALSE(result.missing.has_value());
  EXPECT_EQ(0, result.offset);
}

TEST_F(QueryFacetParserTest, JsonExprBucketsExecuteEndToEnd) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "price_i", 50),
    flatdoc("id", "2", "brand_s", "beta", "price_i", 100),
    flatdoc("id", "3", "brand_s", "acme", "price_i", 150),
  }, UpdateMessage::COMMIT);

  auto request = localReq(helper.getSearchEngine());
  parseQueryRequest(R"json({"ops":{"q":{"top_docs":{
    "query":{"all":true},"ops":{"tiers":{"query_facet":{"buckets":{
      "cheap":"price_i:[* TO 100]","acme":"brand_s:acme"
    }}}}
  }}}})json", request->rawRequest(), request->mr);
  request->execute(false);

  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"cheap", 2}, {"acme", 2}}),
            queryRows(*request->docList("q")->ops.at("tiers")->facetResult()));
}

TEST_F(QueryFacetParserTest, PerBucketExprAndStringFacetSubOps) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "price_i", 20),
    flatdoc("id", "2", "brand_s", "beta", "price_i", 80),
  }, UpdateMessage::COMMIT);
  helper.indexAll(std::array{
    flatdoc("id", "3", "brand_s", "acme", "price_i", 120),
    flatdoc("id", "4", "brand_s", "gamma", "price_i", 180),
  }, UpdateMessage::COMMIT);

  auto request = localReq(helper.getSearchEngine());
  auto& cursor = request->topDocs("q").allQuery().facet("tiers", "brand_s");
  auto& facet = queryFacet(cursor);
  auto* buckets = addBuckets(facet, cursor.mr(), 2);
  setBucket(buckets[0], cursor.mr(), "cheap",
            qb::range(cursor.mr(), "price_i", nullptr, nullptr, nullptr,
                      qb::valI64(cursor.mr(), 100)));
  setBucket(buckets[1], cursor.mr(), "all", qb::all());
  addExprOp(facet, cursor.mr(), "avg_price", "avg(price_i)", 2);
  addFieldFacetOp(facet, cursor.mr(), "brands", "brand_s", 2);
  request->execute();

  ASSERT_TRUE(request->ok()) << request->errorMsg();
  const auto& result = *request->docList("q")->ops.at("tiers")->facetResult();
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"cheap", 2}, {"all", 4}}), queryRows(result));
  const auto& avgs = std::get<api::ArrVal>(
      result.ops.at("avg_price")->kind).v;
  ASSERT_EQ(2u, avgs.size());
  EXPECT_DOUBLE_EQ(50.0, avgs[0].asDouble());
  EXPECT_DOUBLE_EQ(100.0, avgs[1].asDouble());

  const auto& brands = std::get<api::ArrVal>(result.ops.at("brands")->kind).v;
  ASSERT_EQ(2u, brands.size());
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"acme", 1}, {"beta", 1}}),
            queryRows(std::get<api::FacetResult>(brands[0].kind)));
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"acme", 2}, {"beta", 1}, {"gamma", 1}}),
            queryRows(std::get<api::FacetResult>(brands[1].kind)));
}

TEST_F(QueryFacetParserTest, QueryFacetNestsUnderFieldFacetBuckets) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "price_i", 20),
    flatdoc("id", "2", "brand_s", "beta", "price_i", 80),
    flatdoc("id", "3", "brand_s", "acme", "price_i", 120),
    flatdoc("id", "4", "brand_s", "gamma", "price_i", 180),
  }, UpdateMessage::COMMIT);

  auto request = localReq(helper.getSearchEngine());
  auto& brands = request->topDocs("q").allQuery()
      .facet("brands", "brand_s").limit(-1);
  auto& nestedCursor = brands.facet("tiers", "brand_s");
  auto& tiers = queryFacet(nestedCursor);
  auto* buckets = addBuckets(tiers, nestedCursor.mr(), 2);
  setBucket(buckets[0], nestedCursor.mr(), "low",
            qb::range(nestedCursor.mr(), "price_i", nullptr, nullptr,
                      nullptr, qb::valI64(nestedCursor.mr(), 100)));
  setBucket(buckets[1], nestedCursor.mr(), "high",
            qb::range(nestedCursor.mr(), "price_i",
                      qb::valI64(nestedCursor.mr(), 100), nullptr,
                      nullptr, nullptr));
  request->execute();

  ASSERT_TRUE(request->ok()) << request->errorMsg();
  const auto& outer = *request->docList("q")->ops.at("brands")->facetResult();
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"acme", 2}, {"beta", 1}, {"gamma", 1}}), queryRows(outer));
  const auto& nested = std::get<api::ArrVal>(outer.ops.at("tiers")->kind).v;
  ASSERT_EQ(3u, nested.size());
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"low", 1}, {"high", 1}}),
            queryRows(std::get<api::FacetResult>(nested[0].kind)));
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"low", 1}, {"high", 0}}),
            queryRows(std::get<api::FacetResult>(nested[1].kind)));
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"low", 0}, {"high", 1}}),
            queryRows(std::get<api::FacetResult>(nested[2].kind)));
}

TEST_F(QueryFacetParserTest, SelectedAnyIsSidewaysAndFiltersSiblings) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "price_i", 50),
    flatdoc("id", "2", "brand_s", "acme", "price_i", 150),
    flatdoc("id", "3", "brand_s", "globex", "price_i", 50),
    flatdoc("id", "4", "brand_s", "globex", "price_i", 250),
    flatdoc("id", "5", "brand_s", "initech", "price_i", 50),
    flatdoc("id", "6", "brand_s", "initech", "price_i", 150),
  }, UpdateMessage::COMMIT);

  auto request = localReq(helper.getSearchEngine());
  auto& top = request->topDocs("q").allQuery().countLimit();
  auto& cursor = top.facet("tiers", "brand_s");
  auto& facet = queryFacet(cursor);
  auto* buckets = addBuckets(facet, cursor.mr(), 3);
  setBucket(buckets[0], cursor.mr(), "cheap",
            qb::range(cursor.mr(), "price_i", nullptr, nullptr, nullptr,
                      qb::valI64(cursor.mr(), 100)));
  setBucket(buckets[1], cursor.mr(), "mid",
            qb::range(cursor.mr(), "price_i",
                      qb::valI64(cursor.mr(), 100), nullptr, nullptr,
                      qb::valI64(cursor.mr(), 200)));
  setBucket(buckets[2], cursor.mr(), "other",
            qb::range(cursor.mr(), "price_i",
                      qb::valI64(cursor.mr(), 200), nullptr, nullptr,
                      nullptr));
  setSelected(facet, cursor.mr(), {"cheap", "mid"});
  top.facet("brands", "brand_s").limit(-1);
  request->execute();

  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(5, request->getMatchCount("q"));
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"cheap", 3}, {"mid", 2}, {"other", 1}}),
            queryRows(*request->docList("q")->ops.at("tiers")->facetResult()));
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"acme", 2}, {"initech", 2}, {"globex", 1}}),
            queryRows(*request->docList("q")->ops.at("brands")->facetResult()));
}

TEST_F(QueryFacetParserTest, SelectedAllUsesStrictIncomingDomain) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "price_i", 50),
    flatdoc("id", "2", "brand_s", "acme", "price_i", 150),
    flatdoc("id", "3", "brand_s", "globex", "price_i", 50),
    flatdoc("id", "4", "brand_s", "globex", "price_i", 250),
    flatdoc("id", "5", "brand_s", "initech", "price_i", 50),
    flatdoc("id", "6", "brand_s", "initech", "price_i", 150),
  }, UpdateMessage::COMMIT);

  auto request = localReq(helper.getSearchEngine());
  auto& top = request->topDocs("q").allQuery().countLimit();
  auto& cursor = top.facet("tiers", "brand_s");
  auto& facet = queryFacet(cursor);
  auto* buckets = addBuckets(facet, cursor.mr(), 3);
  setBucket(buckets[0], cursor.mr(), "under_200",
            qb::range(cursor.mr(), "price_i", nullptr, nullptr, nullptr,
                      qb::valI64(cursor.mr(), 200)));
  setBucket(buckets[1], cursor.mr(), "acme",
            qb::match(cursor.mr(), "brand_s", "acme"));
  setBucket(buckets[2], cursor.mr(), "all", qb::all());
  setSelected(facet, cursor.mr(), {"under_200", "acme"});
  facet.selection_mode = api::SelectionMode::ALL;
  top.facet("brands", "brand_s").limit(-1);
  request->execute();

  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(2, request->getMatchCount("q"));
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"under_200", 2}, {"acme", 2}, {"all", 2}}),
            queryRows(*request->docList("q")->ops.at("tiers")->facetResult()));
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{{"acme", 2}}),
            queryRows(*request->docList("q")->ops.at("brands")->facetResult()));
}

TEST_F(QueryFacetParserTest, EmptyIndexKeepsBucketAndNestedOpSlotsAligned) {
  CollectionHelper helper;
  auto request = localReq(helper.getSearchEngine());
  auto& cursor = request->facet("tiers", "brand_s");
  auto& facet = queryFacet(cursor);
  auto* buckets = addBuckets(facet, cursor.mr(), 2);
  setBucket(buckets[0], cursor.mr(), "all", qb::all());
  setBucket(buckets[1], cursor.mr(), "none",
            qb::match(cursor.mr(), "brand_s", "none"));
  addExprOp(facet, cursor.mr(), "avg_price", "avg(price_i)", 2);
  addFieldFacetOp(facet, cursor.mr(), "brands", "brand_s", 2);
  request->execute();

  ASSERT_TRUE(request->ok()) << request->errorMsg();
  const auto& result = *request->responses[0]->proto.ops.at("tiers")->facetResult();
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"all", 0}, {"none", 0}}), queryRows(result));
  const auto& avgs = std::get<api::ArrVal>(
      result.ops.at("avg_price")->kind).v;
  ASSERT_EQ(2u, avgs.size());
  EXPECT_TRUE(avgs[0].isNull());
  EXPECT_TRUE(avgs[1].isNull());
  const auto& brands = std::get<api::ArrVal>(result.ops.at("brands")->kind).v;
  ASSERT_EQ(2u, brands.size());
  for (const api::Val& value : brands) {
    const auto& child = std::get<api::FacetResult>(value.kind);
    EXPECT_TRUE(std::get<api::ColStr>(child.bucket_ids->kind).v.empty());
    EXPECT_TRUE(child.counts.empty());
  }
}

TEST_F(QueryFacetParserTest, RandomTermAndRangeBucketsMatchDocumentOracle) {
  struct ModelDoc {
    int tag;
    int64_t price;
    bool keep;
  };
  struct BucketSpec {
    bool term;
    int tag;
    int64_t low;
    int64_t high;
  };

  std::mt19937 random(0x51a7u);
  CollectionHelper helper;
  std::vector<ModelDoc> docs;
  for (int i = 0; i < 60; i++) {
    ModelDoc doc{
      .tag = (int)(random() % 4),
      .price = (int64_t)(random() % 100),
      .keep = (random() & 1) != 0,
    };
    docs.push_back(doc);
    std::string tag = "t" + std::to_string(doc.tag);
    helper.index(
        flatdoc("id", std::to_string(i), "tag_s", tag,
                "scope_s", doc.keep ? "keep" : "drop",
                "price_i", doc.price),
        i == 59 || i % 13 == 12
            ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT);
  }

  for (int iteration = 0; iteration < 30; iteration++) {
    bool filtered = (random() & 1) != 0;
    size_t bucketCount = 1 + random() % 3;
    auto request = localReq(helper.getSearchEngine());
    auto& top = request->topDocs("q").allQuery();
    if (filtered) top.matchFilter("scope_s", "keep");
    auto& cursor = top.facet("random", "tag_s");
    auto& facet = queryFacet(cursor);
    auto* buckets = addBuckets(facet, cursor.mr(), bucketCount);
    std::vector<BucketSpec> specs;
    for (size_t bucket = 0; bucket < bucketCount; bucket++) {
      BucketSpec spec{};
      spec.term = (random() & 1) != 0;
      spec.tag = (int)(random() % 4);
      spec.low = (int64_t)(random() % 80);
      spec.high = spec.low + 1 + (int64_t)(random() % 30);
      specs.push_back(spec);
      std::string name = "b" + std::to_string(bucket);
      if (spec.term) {
        std::string tag = "t" + std::to_string(spec.tag);
        setBucket(buckets[bucket], cursor.mr(), name,
                  qb::match(cursor.mr(), "tag_s", tag));
      } else {
        setBucket(buckets[bucket], cursor.mr(), name,
                  qb::range(cursor.mr(), "price_i",
                            qb::valI64(cursor.mr(), spec.low), nullptr,
                            nullptr, qb::valI64(cursor.mr(), spec.high)));
      }
    }
    request->execute();
    ASSERT_TRUE(request->ok())
        << "iteration=" << iteration << " " << request->errorMsg();

    std::vector<std::pair<std::string, int64_t>> expected;
    for (size_t bucket = 0; bucket < specs.size(); bucket++) {
      int64_t count = 0;
      for (const ModelDoc& doc : docs) {
        if (filtered && !doc.keep) continue;
        const BucketSpec& spec = specs[bucket];
        if ((spec.term && doc.tag == spec.tag)
            || (!spec.term && doc.price >= spec.low
                               && doc.price < spec.high)) {
          count++;
        }
      }
      expected.emplace_back("b" + std::to_string(bucket), count);
    }
    EXPECT_EQ(expected,
              queryRows(*request->docList("q")->ops.at("random")->facetResult()))
        << "iteration=" << iteration << " filtered=" << filtered;
  }
}

TEST_F(QueryFacetParserTest, PreparedAndStreamingBucketsMatchOracle) {
  CollectionHelper helper;
  installVectorFacetSchema(helper.collection());
  indexVectorFacetCorpus(helper);

  for (bool filtered : {false, true}) {
    auto request = localReq(helper.getSearchEngine());
    auto& top = request->topDocs("q").allQuery();
    if (filtered) top.matchFilter("scope_s", "keep");
    auto& cursor = top.facet("mixed", "brand_s");
    auto& facet = queryFacet(cursor);
    auto* buckets = addBuckets(facet, cursor.mr(), 2);
    setBucket(buckets[0], cursor.mr(), "near",
              qb::knn(cursor.mr(), "embedding_v", {0, 0}, 4, 0, true));
    setBucket(buckets[1], cursor.mr(), "red",
              qb::match(cursor.mr(), "brand_s", "red"));
    request->execute();

    ASSERT_TRUE(request->ok()) << request->errorMsg();
    int64_t red = 0;
    for (const VectorFacetDoc& doc : VECTOR_FACET_DOCS) {
      if ((!filtered || doc.keep) && doc.brand == "red") red++;
    }
    EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                  {"near", (int64_t)bruteKnn(0, 4, filtered).size()},
                  {"red", red}}),
              queryRows(*request->docList("q")->ops.at("mixed")->facetResult()))
        << "filtered=" << filtered;
  }
}

TEST_F(QueryFacetParserTest, PreparedBucketSubOpsStayAligned) {
  CollectionHelper helper;
  installVectorFacetSchema(helper.collection());
  indexVectorFacetCorpus(helper);

  auto request = localReq(helper.getSearchEngine());
  auto& cursor = request->topDocs("q").allQuery().facet("mixed", "brand_s");
  auto& facet = queryFacet(cursor);
  auto* buckets = addBuckets(facet, cursor.mr(), 2);
  setBucket(buckets[0], cursor.mr(), "near",
            qb::knn(cursor.mr(), "embedding_v", {0, 0}, 2, 0, true));
  setBucket(buckets[1], cursor.mr(), "red",
            qb::match(cursor.mr(), "brand_s", "red"));
  addExprOp(facet, cursor.mr(), "avg_price", "avg(price_i)");
  request->execute();

  ASSERT_TRUE(request->ok()) << request->errorMsg();
  const auto& result = *request->docList("q")->ops.at("mixed")->facetResult();
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"near", 2}, {"red", 3}}), queryRows(result));
  const auto& avgs = std::get<api::ArrVal>(
      result.ops.at("avg_price")->kind).v;
  ASSERT_EQ(2u, avgs.size());
  auto nearest = bruteKnn(0, 2, false);
  double expectedNear = (double)(nearest[0]->price + nearest[1]->price) / 2;
  EXPECT_DOUBLE_EQ(expectedNear, avgs[0].asDouble());
  EXPECT_DOUBLE_EQ(20.0, avgs[1].asDouble());
}

TEST_F(QueryFacetParserTest, PreparedBucketKeepsEmptySlotsAligned) {
  CollectionHelper helper;
  installVectorFacetSchema(helper.collection());

  auto request = localReq(helper.getSearchEngine());
  auto& cursor = request->facet("mixed", "brand_s");
  auto& facet = queryFacet(cursor);
  auto* buckets = addBuckets(facet, cursor.mr(), 2);
  setBucket(buckets[0], cursor.mr(), "near",
            qb::knn(cursor.mr(), "embedding_v", {0, 0}, 2, 0, true));
  setBucket(buckets[1], cursor.mr(), "all", qb::all());
  addExprOp(facet, cursor.mr(), "avg_price", "avg(price_i)");
  request->execute();

  ASSERT_TRUE(request->ok()) << request->errorMsg();
  const auto& result =
      *request->responses[0]->proto.ops.at("mixed")->facetResult();
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"near", 0}, {"all", 0}}), queryRows(result));
  const auto& avgs = std::get<api::ArrVal>(
      result.ops.at("avg_price")->kind).v;
  ASSERT_EQ(2u, avgs.size());
  EXPECT_TRUE(avgs[0].isNull());
  EXPECT_TRUE(avgs[1].isNull());
}

TEST_F(QueryFacetParserTest, SelectedPreparedAndStreamingBucketsWork) {
  CollectionHelper helper;
  installVectorFacetSchema(helper.collection());
  indexVectorFacetCorpus(helper);

  for (bool selectPrepared : {false, true}) {
    auto request = localReq(helper.getSearchEngine());
    auto& top = request->topDocs("q").allQuery().countLimit().limit(0);
    auto& cursor = top.facet("mixed", "brand_s");
    auto& facet = queryFacet(cursor);
    auto* buckets = addBuckets(facet, cursor.mr(), 2);
    setBucket(buckets[0], cursor.mr(), "near",
              qb::knn(cursor.mr(), "embedding_v", {0, 0}, 2, 0, true));
    setBucket(buckets[1], cursor.mr(), "red",
              qb::match(cursor.mr(), "brand_s", "red"));
    setSelected(facet, cursor.mr(),
                {selectPrepared ? "near" : "red"}, true);
    request->execute();

    ASSERT_TRUE(request->ok()) << request->errorMsg();
    EXPECT_EQ(selectPrepared ? 2 : 3, request->getMatchCount("q"));
    EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                  {"near", 2}, {"red", 3}}),
              queryRows(*request->docList("q")->ops.at("mixed")->facetResult()))
        << "selectPrepared=" << selectPrepared;
  }
}

class NestedQueryFacetTest : public LuxirTest {
protected:
  struct ModelDoc {
    int ts;
    bool dense;
    bool rare;
    int price;
    int cat;
    bool live = true;
  };

  std::vector<ModelDoc> docs;

  void index(CollectionHelper& helper) {
    std::mt19937 random(0x9e57u);
    for (int i = 0; i < 1200; i++) {
      ModelDoc doc{
        .ts = (int)(random() % 1000),
        .dense = random() % 10 < 4,
        .rare = random() % 97 == 0,
        .price = (int)(random() % 100),
        .cat = (int)(random() % 5),
      };
      docs.push_back(doc);
      helper.index(
          flatdoc("id", std::to_string(i), "ts_i", (int64_t)doc.ts,
                  "tag_s", doc.dense ? "d" : "o", "rare_s", doc.rare ? "yes" : "no",
                  "price_i", (int64_t)doc.price, "cat_s", "c" + std::to_string(doc.cat)),
          i % 300 == 299 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT);
    }
    std::vector<std::string> deleted;
    for (int i = 0; i < 1200; i += 7) {
      deleted.push_back(std::to_string(i));
      docs[(size_t)i].live = false;
    }
    ASSERT_TRUE(helper.deleteByIds(deleted, UpdateMessage::COMMIT).success);
  }

  static std::string body(std::string_view parent, bool filtered) {
    std::string nested = R"j({"query_facet":{"buckets":{
      "dense":"tag_s:d","sparse":"rare_s:yes","cheap":"price_i:[10 TO 40]","none":"tag_s:x"},
      "ops":{"avg":"avg(price_i)","cats":{"field_facet":{"field":"cat_s","limit":-1}}}}})j";
    std::string range = R"({"range_facet":{"field":"ts_i","start":0,"end":1000,"gap":25,
      "ops":{"f":)" + nested + "}}}";
    std::string terms = R"({"field_facet":{"field":"cat_s","limit":-1,"ops":{"f":)" + nested + "}}}";
    std::string deep = R"({"range_facet":{"field":"ts_i","start":0,"end":1000,"gap":250,
      "ops":{"t":)" + terms + "}}}";
    std::string op = parent == "range" ? range : parent == "terms" ? terms : deep;
    std::string filter = filtered ? R"j(,"filter":["price_i:[0 TO 70]"])j" : "";
    return R"({"ops":{"q":{"top_docs":{"query":{"all":true},"limit":0)" + filter
        + R"(,"ops":{"h":)" + op + "}}}}}";
  }

  std::string run(CollectionHelper& helper, std::string_view parent, bool filtered,
                   DomainSourceRoute route) {
    SearchOverridesGuard guard(domainSourceRouteForTests);
    domainSourceRouteForTests = route;
    auto request = localReq(helper.getSearchEngine());
    parseQueryRequest(body(parent, filtered), request->rawRequest(), request->mr);
    request->execute();
    EXPECT_TRUE(request->ok()) << request->errorMsg();
    std::string json;
    EXPECT_TRUE(api::write_json(request->responses[0]->proto, json));
    return json;
  }

  void expectRoutesAgree(CollectionHelper& helper) {
    for (std::string_view parent : {"range", "terms", "deep"}) {
      for (bool filtered : {false, true}) {
        std::string expected = run(helper, parent, filtered, DomainSourceRoute::PER_DOMAIN);
        for (auto route : {DomainSourceRoute::AUTO, DomainSourceRoute::AUTO,
                           DomainSourceRoute::MEMBERSHIP}) {
          EXPECT_EQ(expected, run(helper, parent, filtered, route))
              << parent << " filtered=" << filtered << " route=" << (int)route;
        }
      }
    }
  }
};

TEST_F(NestedQueryFacetTest, RoutesMatchPerDomainEvaluationAndOracle) {
  CollectionHelper helper;
  index(helper);
  expectRoutesAgree(helper);

  auto request = localReq(helper.getSearchEngine());
  parseQueryRequest(body("range", true), request->rawRequest(), request->mr);
  request->execute();
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  const auto& histogram = *request->docList("q")->ops.at("h")->facetResult();
  const auto& nested = std::get<api::ArrVal>(histogram.ops.at("f")->kind).v;
  ASSERT_EQ(40u, nested.size());
  for (size_t bucket = 0; bucket < nested.size(); bucket++) {
    int64_t dense = 0, sparse = 0, cheap = 0;
    for (const ModelDoc& doc : docs) {
      if (!doc.live || doc.price > 70 || doc.ts / 25 != (int)bucket) continue;
      dense += doc.dense;
      sparse += doc.rare;
      cheap += doc.price >= 10 && doc.price <= 40;
    }
    EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                  {"dense", dense}, {"sparse", sparse}, {"cheap", cheap}, {"none", 0}}),
              queryRows(std::get<api::FacetResult>(nested[bucket].kind)))
        << "bucket=" << bucket;
  }
}

TEST_F(NestedQueryFacetTest, RoutesMatchWithoutRequestOwnedMembership) {
  CollectionHelper helper;
  helper.getIndexWriter()->snapshots.readers.filterCache =
      std::make_shared<FilterCache>(FilterCacheConfig{.admissionThreshold = 100});
  index(helper);
  DomainSourceStats stats;
  SearchOverridesGuard guard(QueryPrep::disableFilterOwnForTests, domainSourceStatsForTests);
  QueryPrep::disableFilterOwnForTests = true;
  domainSourceStatsForTests = &stats;
  expectRoutesAgree(helper);
  EXPECT_EQ(0u, stats.rents.load() + stats.buys.load() + stats.borrows.load());
}

class BucketQueryMembershipTest : public LuxirTest {
protected:
  static constexpr int segments = 2;
  static constexpr int buckets = 24;

  void index(CollectionHelper& helper) {
    for (int segment = 0; segment < segments; segment++) {
      std::vector<Doc> docs;
      for (int bucket = 0; bucket < buckets; bucket++) {
        auto id = std::to_string(segment * buckets + bucket);
        docs.push_back(flatdoc("id", id + "a", "ts_i", (int64_t)bucket,
                               "tag_s", "red", "present_s", "yes"));
        docs.push_back(flatdoc("id", id + "b", "ts_i", (int64_t)bucket,
                               "tag_s", "blue", "present_s", "yes"));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    EXPECT_EQ(segments, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());
  }

  std::string run(CollectionHelper& helper, std::string_view child, DomainSourceRoute route,
                  DomainSourceStats* stats = nullptr) {
    SearchOverridesGuard guard(domainSourceRouteForTests, domainSourceStatsForTests);
    domainSourceRouteForTests = route;
    domainSourceStatsForTests = stats;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::string(R"({"collection":"main","limit":0,"ops":{"h":{"range_facet":{
      "field":"ts_i","start":0,"end":24,"gap":1,"ops":{"f":)") + std::string(child) + "}}}}}", req->rawRequest(), req->mr);
    req->execute(1);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::string json;
    EXPECT_TRUE(api::write_json(req->responses[0]->proto, json));
    return json;
  }
};

TEST_F(BucketQueryMembershipTest, DeclinedMembershipSurvivesSingleBucketBlocks) {
  CollectionHelper helper;
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.admissionThreshold = 100});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  index(helper);
  constexpr auto child = R"({"query_facet":{"buckets":{"red":"tag_s:red","blue":"tag_s:blue","all":"*:*"}}})";
  DomainSourceStats perDomain;
  auto expected = run(helper, child, DomainSourceRoute::PER_DOMAIN, &perDomain);
  EXPECT_EQ(0u, perDomain.rents.load() + perDomain.buys.load() + perDomain.borrows.load());

  SearchOverridesGuard guard(forcedFacetBucketBlockBuckets, facetBucketBlockCounter);
  for (size_t blockSize : {24u, 1u}) {
    forcedFacetBucketBlockBuckets = blockSize;
    size_t blocks = 0;
    facetBucketBlockCounter = &blocks;
    DomainSourceStats stats;
    EXPECT_EQ(expected, run(helper, child, DomainSourceRoute::AUTO, &stats));
    EXPECT_EQ(buckets / blockSize, blocks);
    EXPECT_EQ(2 * segments, stats.rents.load());
    EXPECT_EQ(2 * segments, stats.buys.load());
    EXPECT_EQ(2 * segments * (buckets - 2), stats.borrows.load());
  }
  facetBucketBlockCounter = nullptr;
  DomainSourceStats membership;
  EXPECT_EQ(expected, run(helper, child, DomainSourceRoute::MEMBERSHIP, &membership));
  EXPECT_EQ(0u, membership.rents.load());
  EXPECT_EQ(2 * segments, membership.buys.load());
  EXPECT_EQ(2 * segments * (buckets - 1), membership.borrows.load());
}

TEST_F(BucketQueryMembershipTest, CacheDisabledStillSharesDomainVariantMembership) {
  CollectionHelper helper;
  helper.getIndexWriter()->snapshots.readers.filterCache =
      std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
  index(helper);
  constexpr auto child = R"({"query_facet":{"buckets":{"all":"*:*"}},"domain":{"filter":["tag_s:red"]}})";
  auto expected = run(helper, child, DomainSourceRoute::PER_DOMAIN);
  DomainSourceStats stats;
  EXPECT_EQ(expected, run(helper, child, DomainSourceRoute::AUTO, &stats));
  EXPECT_EQ(segments, stats.rents.load());
  EXPECT_EQ(segments, stats.buys.load());
  EXPECT_EQ(segments * (buckets - 2), stats.borrows.load());
}

TEST_F(BucketQueryMembershipTest, ResidentAndRejectedPublicationsAreReusable) {
  CollectionHelper helper;
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{
      .minSegmentDocs = 0, .admissionThreshold = 1});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  index(helper);

  constexpr auto red = R"({"query_facet":{"buckets":{"red":"tag_s:red"}}})";
  auto expected = run(helper, red, DomainSourceRoute::PER_DOMAIN);
  DomainSourceStats build;
  auto before = cache->counters();
  EXPECT_EQ(expected, run(helper, red, DomainSourceRoute::AUTO, &build));
  EXPECT_EQ(segments, cache->counters().builds - before.builds);
  EXPECT_EQ(0u, build.rents.load());
  EXPECT_EQ(segments, build.buys.load());
  EXPECT_EQ(segments * (buckets - 1), build.borrows.load());
  DomainSourceStats resident;
  EXPECT_EQ(expected, run(helper, red, DomainSourceRoute::AUTO, &resident));
  EXPECT_EQ(0u, resident.rents.load() + resident.buys.load());
  EXPECT_EQ(segments * buckets, resident.borrows.load());

  // Every raw doc matches the term, so publication is rejected.
  constexpr auto present = R"({"query_facet":{"buckets":{"present":"present_s:yes"}}})";
  expected = run(helper, present, DomainSourceRoute::PER_DOMAIN);
  before = cache->counters();
  DomainSourceStats rejected;
  EXPECT_EQ(expected, run(helper, present, DomainSourceRoute::AUTO, &rejected));
  EXPECT_EQ(segments, cache->counters().publishRejects - before.publishRejects);
  EXPECT_EQ(0u, rejected.rents.load());
  EXPECT_EQ(segments, rejected.buys.load());
  EXPECT_EQ(segments * (buckets - 1), rejected.borrows.load());
}

} // namespace
