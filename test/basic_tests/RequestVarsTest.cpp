// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// SearchRequest.vars: one map of values for the $names in every expression.

#include <string>
#include <string_view>
#include <vector>

#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestUtils.h"
#include "luxir/server/JsonRequest.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class RequestVarsTest : public LuxirTest {
protected:
  using Ids = std::vector<std::string>;
  CollectionHelper helper{"main"};

  void SetUp() override {
    ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "title_w", "$brand red", "brand_s", "acme", "price_i", 10),
      flatdoc("id", "b", "title_w", "red", "brand_s", "acme", "price_i", 30),
      flatdoc("id", "c", "title_w", "red", "brand_s", "other", "price_i", 20),
    }, UpdateMessage::COMMIT).success);
  }

  LocalReqHandle run(std::string_view json) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    return req;
  }

  static Ids idsOf(const api::DocList& list) {
    Ids out;
    for (auto id : std::get<api::ColStr>(list.columns.at("id").kind).v) out.emplace_back(id);
    return out;
  }

  Ids found(std::string_view json) {
    auto req = run(json);
    EXPECT_OK(req);
    return req->ok() ? idsOf(*req->docList()) : Ids{};
  }
};

TEST_F(RequestVarsTest, everyExpressionReadsThem) {
  auto req = run(R"j({
    "query": "rescore(simple_query($q, fields=[title_w]), expr=price_i * $w)", "filter": ["brand_s:$brand"],
    "sort": ["score + $w desc"], "fields": ["id"],
    "ops": {
      "total": "sum(price_i * $w)",
      "brands": {"domain": {"query": "title_w:$q"}, "field_facet": {"field": "brand_s", "ops": {"sum": "sum(price_i) * $w"}}},
      "buckets": {"query_facet": {"buckets": {"cheap": "price_i:<=$max"}}},
      "cheap": {"top_docs": {"query": "price_i:<=$max", "fields": ["id"]}}},
    "vars": {"q": "red", "brand": "acme", "w": 2, "max": "10", "unused": [1, 2]}})j");
  ASSERT_OK(req);
  EXPECT_EQ((Ids{"b", "a"}), idsOf(*req->docList()));
  const auto& ops = req->docList()->ops;
  EXPECT_EQ(80, ops.at("total")->asInt());
  EXPECT_EQ(80, std::get<api::ArrVal>(ops.at("brands")->facetResult()->ops.at("sum")->kind).v[0].asInt());
  EXPECT_EQ(1, ops.at("buckets")->facetResult()->counts[0]);
  EXPECT_EQ(Ids{"a"}, idsOf(*ops.at("cheap")->docList()));

  auto fused = run(R"j({"ops": {"f": {"fusion": {"rrf": {}, "fields": ["id"], "filter": ["brand_s:$brand"],
      "sources": {"x": {"query": "title_w:$q", "sort": ["price_i desc"]}}}}}, "vars": {"q": "red", "brand": "acme"}})j");
  ASSERT_OK(fused);
  EXPECT_EQ((Ids{"b", "a"}), idsOf(*fused->docList("f")));
}

TEST_F(RequestVarsTest, valuesAndStructuredTextAreNotReadForNames) {
  EXPECT_EQ(Ids{"a"}, found(R"j({"query": "simple_query($q, fields=[title_w])", "fields": ["id"],
      "vars": {"q": "$brand", "brand": "red"}})j"));
  EXPECT_EQ(Ids{"a"}, found(R"j({"query": {"simple_query": {"q": "$brand", "fields": ["title_w"]}}, "fields": ["id"],
      "vars": {"brand": "red"}})j"));
  EXPECT_EQ(Ids{"a"}, found(R"j({"query": {"match": {"title_w": "$brand"}}, "fields": ["id"], "vars": {"brand": "red"}})j"));
}

TEST_F(RequestVarsTest, textOfAVariableIsNoScoreExpression) {
  for (std::string_view query : {"rescore(*:*, $q)", "rescore(*:*, expr=$q)"}) {
    auto req = run(R"j({"vars": {"q": "$w", "w": 7}, "query": ")j" + std::string(query) + "\"}");
    ASSERT_FALSE(req->ok()) << query;
    EXPECT_TRUE(req->errorMsg().contains("variable $q is not a numeric")) << req->errorMsg();
  }
}

TEST_F(RequestVarsTest, nullLeavesARangeOpen) {
  EXPECT_EQ((Ids{"a", "c", "b"}), found(R"j({"query": "price_i:<=$max", "sort": "price_i", "fields": ["id"],
      "vars": {"max": null}})j"));
}

TEST_F(RequestVarsTest, aNameWithoutAValueIsAnError) {
  for (std::string_view body : {R"j({"query": "title_w:$q", "vars": {"Q": "secret"}})j",
                                R"j({"query": {"all": true}, "filter": ["brand_s:$q"], "vars": {"Q": "secret"}})j",
                                R"j({"query": {"all": true}, "sort": ["price_i * $q"], "vars": {"Q": "secret"}})j",
                                R"j({"ops": {"m": "sum(price_i * $q)"}, "vars": {"Q": "secret"}})j"}) {
    auto req = run(body);
    ASSERT_FALSE(req->ok()) << body;
    EXPECT_TRUE(req->errorMsg().contains("undefined variable $q")) << req->errorMsg();
    EXPECT_FALSE(req->errorMsg().contains("secret")) << req->errorMsg();
  }
}

} // namespace
