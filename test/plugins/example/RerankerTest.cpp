// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <thread>
#include "luxir/plugin/Registries.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"

using namespace luxir;
using namespace luxir::test;
void completeLateRerankers();
bool waitForLateReranker();
namespace {
class RerankerTest : public LuxirTest {
protected:
  CollectionHelper helper;
  void SetUp() override {
    initPlugins(addConfiguredPlugins);
    helper.clear();
    ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "cat_s", "x"), flatdoc("id", "b", "cat_s", "x")}, UpdateMessage::COMMIT).success);
    ASSERT_TRUE(helper.indexAll({flatdoc("id", "c", "cat_s", "y"), flatdoc("id", "d", "cat_s", "y")}, UpdateMessage::COMMIT).success);
  }
  LocalReqHandle search(std::string json, api::DocFormat format = api::DocFormat::ROWS) {
    auto req = localReq(helper.getSearchEngine());
    req->docFormatDefault = format;
    std::string error;
    if (!api::read_json(req->rawRequest(), api::build::arenaStr(req->mr, json), req->mr, &error))
      throw std::runtime_error(error + "\n" + json);
    req->execute(false);
    return req;
  }
  std::vector<std::string> ids(const LocalReqHandle& req) {
    std::vector<std::string> result;
    for (const auto& doc : req->getAllDocs()) result.push_back(std::get<std::string>(*find(doc, "id")));
    return result;
  }
  std::string stage(std::string mode = "reverse", int window = 3) {
    return R"({"name":"example_rank","window":)" + std::to_string(window)
        + R"(,"params":{"mode":")" + mode + R"("}})";
  }
};
}
TEST(RerankerRegistryTest, registrationValidation) {
  RerankerRegistry r;
  auto maker = [](DecoratorContext&, const ParamReader&) -> std::shared_ptr<Reranker> { return {}; };
  r.add("rank", maker);
  EXPECT_THROW(r.add("rank", maker), std::invalid_argument);
  EXPECT_THROW(r.add("Bad-Name", maker), std::invalid_argument);
  EXPECT_THROW(r.add("empty", {}), std::invalid_argument);
  r.freeze();
  EXPECT_THROW(r.add("later", maker), std::logic_error);
}
TEST_F(RerankerTest, collectsWindowThenPagesAndStreams) {
  auto baseline = search(R"({"fields":["id"],"limit":4})");
  ASSERT_TRUE(baseline->ok()) << baseline->errorMsg();
  auto expected = ids(baseline);
  std::reverse(expected.begin(), expected.begin() + 3);
  for (auto format : {api::DocFormat::ROWS, api::DocFormat::COLUMNS, api::DocFormat::ADAPTIVE}) {
    auto req = search(R"({"fields":["id"],"batch_size":1,"limit":4,"count_limit":-1,"rerank":[)" + stage() + "]}", format);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(expected, ids(req));
    EXPECT_EQ(4, req->getMatchCount());
    auto page = search(R"({"fields":["id"],"offset":2,"limit":2,"rerank":[)" + stage() + "]}", format);
    ASSERT_TRUE(page->ok()) << page->errorMsg();
    EXPECT_EQ((std::vector<std::string>{expected[2], expected[3]}), ids(page));
    auto small = search(R"({"fields":["id"],"limit":1,"rerank":[)" + stage() + "]}", format);
    ASSERT_TRUE(small->ok()) << small->errorMsg();
    EXPECT_EQ((std::vector<std::string>{expected[0]}), ids(small));
  }
}
TEST_F(RerankerTest, chainsPreserveInitialTieOrderAndStageScores) {
  auto req = search(R"({"fields":["id"],"get_scores":true,"limit":4,"rerank":[
    {"name":"example_rank","window":3,"score_column":"first"},
    {"name":"example_rank","window":3,"params":{"mode":"tie"}}]})");
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(ids(search(R"({"fields":["id"],"limit":4})")), ids(req));
  auto docs = req->getAllDocs();
  ASSERT_EQ(4u, docs.size());
  for (int i = 0; i < 3; ++i) {
    ASSERT_NE(nullptr, find(docs[i], "first"));
    EXPECT_EQ((float)i, std::get<float>(*find(docs[i], "first")));
  }
  EXPECT_EQ(nullptr, find(docs[3], "first"));
}
TEST_F(RerankerTest, asynchronousAndExplicitOrder) {
  auto expected = ids(search(R"({"fields":["id"],"limit":4})"));
  std::reverse(expected.begin(), expected.begin() + 3);
  for (std::string mode : {"async", "permutation", "column"}) {
    auto req = search(R"({"fields":["id"],"limit":4,"rerank":[)" + stage(mode) + "]}");
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(expected, ids(req));
    if (mode == "column") { EXPECT_NE(nullptr, find(req->getAllDocs()[0], "feature")); }
  }
}
TEST_F(RerankerTest, failuresAreAtomicAndLateCompletionIsSafe) {
  auto expected = ids(search(R"({"fields":["id"],"limit":4})"));
  for (std::string mode : {"throw", "never", "late", "bad_score", "bad_order"}) {
    for (std::string policy : {"skip", "fail"}) {
      auto req = search(R"({"fields":["id"],"limit":4,"rerank":[{"name":"example_rank","window":3,
        "timeout_ms":5,"on_error":")" + policy + R"(","params":{"mode":")" + mode + R"("}}]})");
      if (policy == "skip") {
        ASSERT_TRUE(req->ok()) << req->errorMsg();
        EXPECT_EQ(expected, ids(req));
        EXPECT_FALSE(req->responses.back()->proto.warnings.empty());
      } else EXPECT_FALSE(req->ok());
    }
  }
  // All requests above have been destroyed. ASan checks late callbacks here.
  completeLateRerankers();
}
TEST_F(RerankerTest, validatesBeforeExecution) {
  for (std::string invalid : {
      R"({"name":"missing"})", R"({"name":"example_rank","window":0})",
      R"({"name":"example_rank","window":10001})", R"({"name":"example_rank","timeout_ms":0})",
      R"({"name":"example_rank","on_error":"ignore"})", R"({"name":"example_rank","params":{"unknown":1}})"}) {
    auto req = search(R"({"limit":0,"rerank":[)" + invalid + "]}");
    EXPECT_FALSE(req->ok()) << invalid;
  }
  for (std::string restriction : {R"("sort":"id asc")", R"("collapse":{"field":"cat_s"})",
                                 R"("diversify":{"field":"cat_s","max_per_key":1})"}) {
    EXPECT_FALSE(search("{" + restriction + R"(,"rerank":[)" + stage() + "]}")->ok());
  }
}
TEST_F(RerankerTest, fusionAndDecorators) {
  std::string base = R"({"ops":{"q":{"fusion":{"rrf":{},"sources":{"a":{"query":"*:*","limit":4}},"fields":["id"],"limit":4)";
  auto expected = ids(search(base + "}}}}"));
  ASSERT_EQ(4u, expected.size());
  std::reverse(expected.begin(), expected.begin() + 3);
  auto req = search(base + R"(,"decorate":{"label":{"text":"yes"}},"rerank":[)" + stage() + "]}}}}");
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(expected, ids(req));
  for (auto& doc : req->getAllDocs()) EXPECT_EQ(std::string("yes"), std::get<std::string>(*find(doc, "label")));
}
TEST_F(RerankerTest, emptyAndBeyondEnd) {
  for (std::string prefix : {R"("query":"id:missing",)", R"("offset":100,)", R"("limit":0,)"}) {
    auto req = search("{" + prefix + R"("fields":["id"],"rerank":[)" + stage() + "]}");
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_TRUE(ids(req).empty());
  }
  helper.clear();
  auto req = search(R"({"fields":["id"],"rerank":[)" + stage() + "]}");
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_TRUE(ids(req).empty());
}
TEST_F(RerankerTest, bucketChildrenAndFirstPhaseFacetDomain) {
  auto req = search(R"({"ops":{"cats":{"field_facet":{"field":"cat_s","ops":{"q":{"top_docs":{
    "fields":["id"],"limit":1,"rerank":[{"name":"example_rank","window":2}]}}}}}}})");
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  auto* cats = req->responses.front()->proto.ops.find("cats");
  ASSERT_NE(nullptr, cats);
  std::string json;
  ASSERT_TRUE(api::write_json(**cats, json));
  EXPECT_TRUE(json.contains("\"id\":\"b\"")) << json;
  EXPECT_TRUE(json.contains("\"id\":\"d\"")) << json;
  auto facets = search(R"({"fields":["id"],"limit":1,"rerank":[{"name":"example_rank","window":2}],
    "ops":{"cats":{"field_facet":{"field":"cat_s"}}}})");
  ASSERT_TRUE(facets->ok()) << facets->errorMsg();
  ASSERT_TRUE(api::write_json(**facets->responses.front()->proto.ops.find("q"), json));
  EXPECT_TRUE(json.contains("cats")) << json;
}
TEST_F(RerankerTest, wireRoundTrip) {
  auto req = localReq(helper.getSearchEngine());
  auto text = api::build::arenaStr(req->mr, R"({"rerank":[{"name":"example_rank","window":7,"timeout_ms":10,"on_error":"skip","score_column":"stage"}]})");
  ASSERT_TRUE(api::read_json(req->rawRequest(), text, req->mr));
  std::vector<std::byte> wire;
  ASSERT_TRUE(api::encode(req->rawRequest(), wire));
  auto size = wire.size(); wire.resize(size + 16);
  api::SearchRequest roundtrip;
  ASSERT_TRUE(api::decode(roundtrip, std::span<const std::byte>(wire).first(size), req->mr));
  auto& top = std::get<api::TopDocs>((**roundtrip.ops.find("q")).kind);
  ASSERT_EQ(1u, top.rerank.size());
  EXPECT_EQ(7, top.rerank[0].window);
  EXPECT_EQ("stage", top.rerank[0].score_column);
}

TEST_F(RerankerTest, skippedStagePreservesEarlierStage) {
  auto expected = ids(search(R"({"fields":["id"],"limit":4,"rerank":[)" + stage() + "]}"));
  auto req = search(R"({"fields":["id"],"limit":4,"rerank":[)" + stage()
    + R"(,{"name":"example_rank","window":4,"on_error":"skip","params":{"mode":"bad_score"}}]})");
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(expected, ids(req));
}

TEST_F(RerankerTest, cancellationCannotBeSkipped) {
  {
    auto req = localReq(helper.getSearchEngine());
    req->waitCancellation = std::stop_source{};
    auto json = api::build::arenaStr(req->mr, R"({"fields":["id"],"rerank":[
      {"name":"example_rank","timeout_ms":10000,"on_error":"skip","params":{"mode":"late"}}]})");
    ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr));
    std::thread caller([&] { req->execute(false); });
    bool started = waitForLateReranker();
    req->waitCancellation.request_stop();
    caller.join();
    EXPECT_TRUE(started);
    EXPECT_FALSE(req->ok());
  }
  completeLateRerankers();
}
TEST_F(RerankerTest, pausedEmissionRetainsRankingAndColumns) {
  class PausingReq : public LocalReq {
  public:
    using LocalReq::LocalReq;
    std::function<void()> resume;
    bool paused = false;
    ReplyStatus reply(SearchResponse& response) override {
      LocalReq::reply(response);
      if (!response.last && !paused) { paused = true; return ReplyStatus::PAUSE; }
      return ReplyStatus::OK;
    }
    void resumeWhenDrained(std::function<void()> callback) override { resume = std::move(callback); }
  };
  auto* arena = createArena();
  auto* paused = arenaCreate<PausingReq>(*arena, helper.getSearchEngine(), *arena);
  LocalReqHandle req(paused);
  req->docFormatDefault = api::DocFormat::ROWS;
  auto json = api::build::arenaStr(req->mr, R"({"fields":["id"],"limit":4,"batch_size":1,
    "rerank":[{"name":"example_rank","window":3,"score_column":"stage"}]})");
  ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr));
  helper.getSearchEngine().dispatch(*req.get(), -1, SearchEngine::Receiver::MAY_EXECUTE);
  ASSERT_TRUE(paused->resume);
  auto resume = std::move(paused->resume);
  std::thread resumer([resume = std::move(resume)] { resume(); });
  resumer.join();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ((std::vector<std::string>{"c", "b", "a", "d"}), ids(req));
  auto docs = req->getAllDocs();
  ASSERT_EQ(4u, docs.size());
  EXPECT_EQ(2.0f, std::get<float>(*find(docs[0], "stage")));
  EXPECT_EQ(nullptr, find(docs[3], "stage"));
}

TEST_F(RerankerTest, skippedColumnsRemainSelectable) {
  for (auto format : {api::DocFormat::ROWS, api::DocFormat::COLUMNS, api::DocFormat::ADAPTIVE}) {
    auto req = search(R"({"fields":["id","stage","feature"],"limit":4,"rerank":[
      {"name":"example_rank","score_column":"stage","on_error":"skip","params":{"mode":"throw_column"}}]})", format);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ((std::vector<std::string>{"a", "b", "c", "d"}), ids(req));
    for (const auto& doc : req->getAllDocs()) {
      EXPECT_EQ(nullptr, find(doc, "stage"));
      EXPECT_EQ(nullptr, find(doc, "feature"));
    }
  }
}
