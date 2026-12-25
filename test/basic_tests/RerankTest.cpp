// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The core rerank stages: vector, query, phrase and expr.

#include <gtest/gtest.h>

#include <map>

#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class RerankTest : public LuxirTest {
protected:
  CollectionHelper helper;

  LocalReqHandle search(std::string json) {
    auto req = localReq(helper.getSearchEngine());
    req->docFormatDefault = api::DocFormat::ROWS;
    std::string error;
    if (!api::read_json(req->rawRequest(), api::build::arenaStr(req->mr, json), req->mr, &error))
      throw std::runtime_error(error + "\n" + json);
    req->execute(false);
    return req;
  }

  static std::string ids(const LocalReqHandle& req) {
    std::string result = req->ok() ? "" : req->errorMsg();
    for (const auto& doc : req->getAllDocs()) result += std::get<std::string>(*find(doc, "id"));
    return result;
  }

  // A numeric column by document id; documents without a value are left out.
  static std::map<std::string, float> column(const LocalReqHandle& req, std::string_view name) {
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::map<std::string, float> result;
    for (const auto& doc : req->getAllDocs()) {
      if (const auto* value = find(doc, name)) result[std::get<std::string>(*find(doc, "id"))] = std::get<float>(*value);
    }
    return result;
  }

  // The returned scores by document id; needs document_format columns.
  static std::map<std::string, float> scoresOf(const LocalReqHandle& req) {
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::map<std::string, float> result;
    const auto& scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
    auto docs = req->getAllDocs();
    EXPECT_EQ(docs.size(), scores.size());
    for (size_t i = 0; i < docs.size(); i++) result[std::get<std::string>(*find(docs[i], "id"))] = scores[i];
    return result;
  }

  static std::string list(std::string stages, std::string rest = R"("limit":20)", std::string query = RANKED) {
    return R"({"fields":["id"],"query":)" + query + R"(,"rerank":[)" + stages + "]," + rest + "}";
  }

  // Ranks by the document's rank_i.
  static constexpr const char* RANKED = R"({"rescore":{"query":"*:*","expr":"rank_i"}})";

  void vectorSchema(api::VectorMetric metric, api::VectorEncoding encoding, int32_t dims, bool multi) {
    helper.clear();
    SchemaBuilder b;
    auto& f = b.templ("_v");
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.dims = dims;
    f.metric = metric;
    f.encoding = encoding;
    if (multi) f.multi = api::FieldDef::MultiMode::DEFAULT;
    b.set(helper.collection());
  }

  // a..e, ranked in that order, in two segments.
  void indexText() {
    helper.clear();
    auto doc = [](std::string id, int64_t rank, std::string body) {
      return flatdoc("id", id, "rank_i", rank, "body_w", body, "cat_s", id < "c" ? "x" : "y");
    };
    ASSERT_TRUE(helper.indexAll({doc("a", 5, "red big shoes"), doc("d", 2, "big shoes red"), doc("b", 4, "big red shoes")},
                                UpdateMessage::COMMIT).success);
    ASSERT_TRUE(helper.indexAll({doc("c", 3, "shoes"), doc("e", 1, "other words")}, UpdateMessage::COMMIT).success);
  }
};

} // namespace

// An exact kNN over the whole index is the oracle for the stage's score.
TEST_F(RerankTest, vectorMatchesExactKnn) {
  using Metric = api::VectorMetric;
  using Encoding = api::VectorEncoding;
  constexpr int32_t DIMS = 8;
  SplitMix64 rng(7);
  auto vec = [&] {
    std::vector<float> v(DIMS);
    for (auto& x : v) x = (float)(rng() % 200) / 100.0f - 0.995f;
    return v;
  };
  for (auto metric : {Metric::L2, Metric::IP, Metric::COSINE}) {
    for (auto encoding : {Encoding::F32, Encoding::F16, Encoding::BF16, Encoding::SQ8}) {
      for (bool multi : {false, true}) {
        vectorSchema(metric, encoding, DIMS, multi);
        for (int segment = 0; segment < 3; segment++) {
          std::vector<Doc> docs;
          for (int i = 0; i < 6; i++) {
            std::string id(1, (char)('a' + segment * 6 + i));
            if (i == 4) docs.push_back(flatdoc("id", id, "rank_i", (int64_t)i));
            else if (multi) docs.push_back(flatdoc("id", id, "rank_i", (int64_t)i, "emb_v", std::vector<std::vector<float>>{vec(), vec()}));
            else docs.push_back(flatdoc("id", id, "rank_i", (int64_t)i, "emb_v", vec()));
          }
          ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
        }
        std::string query = R"("emb_v","query":[0.3,-0.2,0.9,0.1,-0.7,0.4,0.2,-0.5])";
        auto exact = search(R"({"fields":["id"],"get_scores":true,"document_format":"columns","limit":20,"query":{"knn":{"field":)" + query + R"(,"k":20,"exact":true}}})");
        auto stage = search(list(R"({"vector":{"field":)" + query + R"(},"score_column":"own"})"));
        auto expected = ids(exact);
        ASSERT_EQ(15u, expected.size()) << expected;
        EXPECT_EQ(expected, ids(stage).substr(0, 15));  // then those without a vector
        auto own = column(stage, "own");
        ASSERT_EQ(15u, own.size());
        auto scores = scoresOf(exact);
        ASSERT_EQ(15u, scores.size());
        for (auto [id, score] : scores) EXPECT_FLOAT_EQ(score, own[id]) << id;
      }
    }
  }
}

TEST_F(RerankTest, vectorValidation) {
  vectorSchema(api::VectorMetric::COSINE, api::VectorEncoding::F32, 2, false);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "rank_i", (int64_t)1, "emb_v", std::vector<float>{1, 0})}, UpdateMessage::COMMIT).success);
  EXPECT_EQ("a", ids(search(list(R"({"vector":{"field":"emb_v","query":[1,0]}})"))));
  for (std::string bad : {R"("field":"emb_v","query":[1,0,0])", R"("field":"emb_v","query":[0,0])", R"("field":"emb_v")",
                          R"("field":"rank_i","query":[1,0])", R"("query":[1,0])"}) {
    EXPECT_FALSE(search(list(R"({"vector":{)" + bad + "}}"))->ok()) << bad;
  }
}

// The stage scores a hit as the query itself would.
TEST_F(RerankTest, queryScoresLikeTheFirstPhase) {
  indexText();
  for (std::string query : {R"("body_w:red")", R"J("body_w:(red OR shoes)")J", R"("body_w:\"red shoes\"")",
                            R"({"dis_max":{"queries":["body_w:big","body_w:shoes"],"tie":0.3}})",
                            R"({"rescore":{"query":"body_w:big","expr":"score * rank_i"}})", R"("body_w:absent")"}) {
    auto first = search(R"({"fields":["id"],"get_scores":true,"document_format":"columns","query":)" + query + "}");
    auto stage = search(list(R"({"query":)" + query + R"(,"combine":"_rerank","score_column":"own"})"));
    auto scores = scoresOf(first);
    EXPECT_EQ(first->getAllDocs().size(), scores.size()) << query;
    EXPECT_EQ(scores, column(stage, "own")) << query;
  }
  EXPECT_EQ("bacde", ids(search(list(R"J({"query":"id:b","combine":"score + 2 * def(_rerank * 0 + 1, 0)"})J"))));
  EXPECT_FALSE(search(list(R"({"query":"id:b"})"))->ok());  // no combine
}

TEST_F(RerankTest, queryRejectsKnn) {
  vectorSchema(api::VectorMetric::L2, api::VectorEncoding::F32, 2, false);
  auto req = search(list(R"({"query":{"knn":{"field":"emb_v","query":[1,0],"k":3}},"combine":"_rerank"})"));
  EXPECT_FALSE(req->ok());
  EXPECT_TRUE(req->errorMsg().contains("vector")) << req->errorMsg();
}

TEST_F(RerankTest, phrases) {
  indexText();
  auto own = [&](std::string phrase) {
    std::string result;
    for (auto [id, score] : column(search(list(R"({"phrase":{)" + phrase + R"(},"combine":"_rerank","score_column":"own"})")), "own")) {
      EXPECT_GT(score, 0);
      result += id;
    }
    return result;
  };
  EXPECT_EQ("b", own(R"("text":"big red shoes","fields":["body_w"])"));
  EXPECT_EQ("abd", own(R"("text":"big red shoes","fields":["body_w"],"slop":4)"));
  EXPECT_EQ("b", own(R"("text":"big red shoes","fields":["body_w"],"shingles":[2])"));
  EXPECT_EQ("ad", own(R"("text":"big shoes","fields":["body_w"],"shingles":[2,3])"));
  // One word is no phrase, and neither is a run longer than the text.
  EXPECT_EQ("", own(R"("text":"red","fields":["body_w"])"));
  EXPECT_EQ("", own(R"("text":"big red","fields":["body_w"],"shingles":[3])"));
  // Shingles sum: "big red", "red shoes" and the triple all match b.
  auto score = [&](std::string shingles) {
    return column(search(list(R"({"phrase":{"text":"big red shoes","fields":["body_w^2"],"shingles":)" + shingles
        + R"(},"combine":"_rerank","score_column":"own"})")), "own")["b"];
  };
  EXPECT_FLOAT_EQ(score("[2]") + score("[3]"), score("[2,3]"));
  EXPECT_EQ("bacde", ids(search(list(R"J({"phrase":{"text":"big red shoes","fields":["body_w"]},"combine":"score + 100 * def(_rerank, 0)"})J"))));
  for (std::string bad : {R"("text":"a b")", R"("fields":["body_w"])", R"("text":"a b","fields":["body_w"],"shingles":[1])",
                          R"("text":"a b","fields":["cat_s"])", R"("text":"a b","fields":["body_w"],"slop":-1)"}) {
    EXPECT_FALSE(search(list(R"({"phrase":{)" + bad + R"(},"combine":"_rerank"})"))->ok()) << bad;
  }
}

TEST_F(RerankTest, expressions) {
  indexText();
  auto order = [&](std::string stage) { return ids(search(list(stage))); };
  EXPECT_EQ("edcba", order(R"({"expr":"-rank_i"})"));
  EXPECT_EQ("edcba", order(R"({"expr":"_rank"})"));
  EXPECT_EQ("abcde", order(R"({"expr":"_first"})"));
  EXPECT_EQ("cbade", order(R"({"expr":"_rank","window":3})"));
  // Red: a, b and d; the rest have no score and follow in their order.
  EXPECT_EQ("dbace", order(R"({"expr":{"expr":"red * 0 - rank_i","signals":{"red":{"query":"body_w:red"}}}})"));
  EXPECT_EQ("cbade", order(R"({"expr":"rank_i * $sign","vars":{"sign":-1},"window":3})"));
  auto scores = scoresOf(search(list(R"J({"expr":"normalize(rank_i) + window_rank(-rank_i)","window":5})J", R"("get_scores":true,"document_format":"columns")")));
  EXPECT_EQ((std::map<std::string, float>{{"a", 6}, {"b", 4.75f}, {"c", 3.5f}, {"d", 2.25f}, {"e", 1}}), scores);
  scores = scoresOf(search(list(R"J({"expr":"normalize(1) + 10 * normalize(normalize(rank_i) * 2)"})J", R"("get_scores":true,"document_format":"columns")")));
  EXPECT_EQ((std::map<std::string, float>{{"a", 11}, {"b", 8.5f}, {"c", 6}, {"d", 3.5f}, {"e", 1}}), scores);
  // A signal shadows a field, which col() still reads.
  EXPECT_EQ("bacde", order(R"J({"expr":{"expr":"def(rank_i * 0 + 100, col(\"rank_i\"))","signals":{"rank_i":{"query":"id:b"}}}})J"));
  for (std::string bad : {R"("expr":"")", R"("expr":"nope")", R"("expr":"$missing")", R"("expr":"score","combine":"score")",
                          R"J("expr":"let(x, 1, normalize(x))")J", R"J("expr":"raw(a)")J", R"("expr":{"expr":"score","signals":{"score":{"query":"id:a"}}})",
                          R"("expr":{"expr":"x","signals":{"x":{}}})"}) {
    EXPECT_FALSE(search(list("{" + bad + "}"))->ok()) << bad;
  }
  // The functions are of rerank expressions only.
  EXPECT_FALSE(search(R"J({"query":{"rescore":{"query":"*:*","expr":"normalize(rank_i)"}}})J")->ok());
}

// Every page of a list comes from one order, whatever its offset and limit.
TEST_F(RerankTest, pagesJoin) {
  indexText();
  for (int window = 1; window <= 6; window++) {
    std::string stages = R"({"expr":"_rank","window":)" + std::to_string(window) + "}";
    auto all = ids(search(list(stages)));
    ASSERT_EQ(5u, all.size()) << all;
    for (size_t limit = 1; limit <= 3; limit++) {
      std::string joined;
      for (size_t offset = 0; offset < 5; offset += limit) {
        joined += ids(search(list(stages, "\"offset\":" + std::to_string(offset) + ",\"limit\":" + std::to_string(limit))));
      }
      EXPECT_EQ(all, joined) << window << " " << limit;
    }
  }
}

TEST_F(RerankTest, fusionSources) {
  indexText();
  auto fused = [&](std::string stage, std::string rest = "") {
    return search(R"({"ops":{"q":{"fusion":{"linear":{"normalization":"none"},"fields":["id"],"get_scores":true,"document_format":"columns","sources":{
        "ranked":{"query":{"rescore":{"query":"*:*","expr":"rank_i"}},"limit":3},
        "red words":{"query":{"rescore":{"query":"body_w:red","expr":"10 - rank_i"}},"limit":3}},"rerank":[)" + stage + "]" + rest + "}}}}");
  };
  // ranked: a 5, b 4, c 3; red words: d 8, b 6, a 5.
  auto scores = [&](std::string expr) { return scoresOf(fused(R"({"expr":")" + expr + "\"}")); };
  using Scores = std::map<std::string, float>;
  EXPECT_EQ((Scores{{"a", 10}, {"b", 10}, {"c", 3}, {"d", 8}}), scores("score"));
  EXPECT_EQ((Scores{{"a", 5}, {"b", 4}, {"c", 3}, {"d", -1}}), scores("def(raw(ranked), -1)"));
  EXPECT_EQ((Scores{{"a", 5}, {"b", 4}, {"c", 3}, {"d", 0}}), scores("def(ranked, 0)"));
  EXPECT_EQ((Scores{{"a", 3}, {"b", 2}, {"c", 0}, {"d", 1}}), scores(R"(def(rank(\"red words\"), 0))"));
  EXPECT_FALSE(fused(R"J({"expr":"rank(nope)"})J")->ok());
  EXPECT_FALSE(fused(R"({"expr":"score"})", R"(,"collapse":{"field":"cat_s"})")->ok());
  auto shallow = [&](int window) {
    return search(R"({"ops":{"q":{"fusion":{"rrf":{},"sources":{"a":{"query":"*:*","limit":2}},"rerank":[{"expr":"score","window":)"
        + std::to_string(window) + "}]}}}}")->hasWarning("rerank_window");
  };
  EXPECT_FALSE(shallow(2));
  EXPECT_TRUE(shallow(3));
}

TEST_F(RerankTest, facetBuckets) {
  indexText();
  auto req = search(R"({"ops":{"cats":{"field_facet":{"field":"cat_s","ops":{"q":{"top_docs":{"query":"*:*","fields":["id"],"limit":1,
      "rerank":[{"query":"body_w:red","combine":"rank_i * 0 - rank_i"}]}}}}}}})");
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  std::string json;
  ASSERT_TRUE(api::write_json(**req->responses.front()->proto.ops.find("cats"), json));
  EXPECT_TRUE(json.contains("\"id\":\"b\"") && json.contains("\"id\":\"e\"")) << json;
}
