// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include "luxir/plugin/Registries.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"

using namespace luxir;
using namespace luxir::test;

namespace {
class MmrRerankerTest : public LuxirTest {
protected:
  CollectionHelper helper;

  // Six documents ranked a..f by their score field, in two segments. a, b and
  // c are near duplicates, d and e point elsewhere and f has no vector.
  void index(api::VectorMetric metric, api::VectorEncoding encoding = api::VectorEncoding::F32) {
    initPlugins(addConfiguredPlugins);
    helper.clear();
    SchemaBuilder b;
    auto& f = b.templ("_v");
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.dims = 2;
    f.metric = metric;
    f.encoding = encoding;
    b.set(helper.collection());
    auto doc = [](std::string id, int64_t rank, std::vector<float> v) {
      return flatdoc("id", id, "rank_i", rank, "emb_v", v);
    };
    ASSERT_TRUE(helper.indexAll({doc("a", 10, {1, 0}), doc("d", 7, {0, 1}), doc("c", 8, {1, 0})}, UpdateMessage::COMMIT).success);
    ASSERT_TRUE(helper.indexAll({doc("b", 9, {1, 0}), doc("e", 6, {-1, 0}), flatdoc("id", "f", "rank_i", (int64_t)5)},
                                UpdateMessage::COMMIT).success);
  }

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

  static constexpr std::string_view RANKED = R"("query":{"rescore":{"query":"*:*","expr":"rank_i"}},"fields":["id"],"limit":6)";
  LocalReqHandle mmr(std::string params, std::string rest = "") {
    return search("{" + std::string(RANKED) + rest + R"(,"rerank":[{"example_mmr":{"field":"emb_v",)" + params + "}}]}");
  }
};
}

// Relevance is 1, .8, .6, .4, .2, 0 for a..f. At lambda .5 the objectives are:
// a .5; then b -.1, c -.2, d .2, e .6, f 0 -> e (cosine -1 to a); then d .2.
// What is left has a duplicate in the list (b -.1, c -.2), so f (0) precedes it.
TEST_F(MmrRerankerTest, greedyOrderMatchesTheDefinition) {
  index(api::VectorMetric::COSINE);
  EXPECT_EQ("abcdef", ids(search("{" + std::string(RANKED) + "}")));
  auto req = mmr(R"("lambda":0.5)", R"(,"get_scores":true)");
  EXPECT_EQ("aedfbc", ids(req));
  auto docs = req->getAllDocs();
  float objective[] = {0.5f, 0.6f, 0.2f, 0.0f, -0.1f, -0.2f};
  for (size_t i = 0; i < docs.size(); i++) {
    EXPECT_NEAR(objective[i], std::get<float>(*find(docs[i], "_mmr_")), 1e-5) << i;
  }
  EXPECT_EQ("abcdef", ids(mmr(R"("lambda":1)")));
  EXPECT_EQ("aebcdf", ids(mmr(R"("lambda":0.5,"k":2)")));
}

TEST_F(MmrRerankerTest, metricsAndEncodings) {
  for (auto metric : {api::VectorMetric::IP, api::VectorMetric::COSINE}) {
    for (auto encoding : {api::VectorEncoding::SQ8, api::VectorEncoding::BF16}) {
      index(metric, encoding);
      EXPECT_EQ("aedfbc", ids(mmr(R"("lambda":0.5)")));
    }
  }
  // L2 similarities to a: b, c 1; d 1/3; e 1/5.
  index(api::VectorMetric::L2);
  EXPECT_EQ("ad", ids(mmr(R"("lambda":0.5)")).substr(0, 2));
}

TEST_F(MmrRerankerTest, fusionOfTextAndVectors) {
  index(api::VectorMetric::COSINE);
  std::string fusion = R"({"ops":{"q":{"fusion":{"rrf":{},"explain_sources":true,"fields":["id"],"limit":6,"sources":{
    "text":{)" + std::string(R"("query":{"rescore":{"query":"*:*","expr":"rank_i"}},"limit":6)") + R"(},
    "vector":{"query":{"knn":{"field":"emb_v","query":[1,0],"k":4,"exact":true}},"limit":4}}
    %s}}}})";
  auto with = [&](std::string extra) { return std::string(fusion).replace(fusion.find("%s"), 2, extra); };
  auto before = ids(search(with("")));
  EXPECT_EQ("acb", before.substr(0, 3)) << before;  // the kNN ties by document order
  auto req = search(with(R"(,"rerank":[{"example_mmr":{"field":"emb_v","lambda":0.5,"k":3}}])"));
  auto after = ids(req);
  EXPECT_EQ('a', after[0]) << after;
  EXPECT_FALSE(after.substr(0, 3).contains('b') || after.substr(0, 3).contains('c')) << after;
  std::string json;
  ASSERT_TRUE(api::write_json(**req->responses.front()->proto.ops.find("q"), json));
  EXPECT_TRUE(json.contains("_fusion_sources_") && json.contains("_mmr_")) << json;
  EXPECT_FALSE(search(with(R"(,"rerank":[{"example_mmr":{"field":"emb_v"}}],
    "row_ops":{"r":{"top_docs":{}}})"))->ok());
}

TEST_F(MmrRerankerTest, rejectsUnusableFields) {
  index(api::VectorMetric::COSINE);
  EXPECT_FALSE(mmr(R"("lambda":2)")->ok());
  EXPECT_FALSE(search(R"({"rerank":[{"example_mmr":{}}]})")->ok());
  EXPECT_FALSE(search(R"({"rerank":[{"example_mmr":{"field":"rank_i"}}]})")->ok());
}
