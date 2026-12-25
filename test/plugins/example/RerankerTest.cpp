// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <latch>
#include <thread>

#include "luxir/plugin/Registries.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"

using namespace luxir;
using namespace luxir::test;

extern std::latch* exampleRerankerEntered;

namespace {

// The runner's contract with registered rerankers; the core stages are tested
// in RerankTest.
class RerankerTest : public LuxirTest {
protected:
  CollectionHelper helper;

  // Every search ranks a, b, c, d: all score alike and tie by position.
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

  static std::string ids(const LocalReqHandle& req) {
    std::string result = req->ok() ? "" : req->errorMsg();
    for (const auto& doc : req->getAllDocs()) result += std::get<std::string>(*find(doc, "id"));
    return result;
  }

  static std::string stage(std::string mode, int window = 3, std::string rest = "") {
    return R"({"example_rank":{"mode":")" + mode + R"("},"window":)" + std::to_string(window) + rest + "}";
  }

  static std::string list(std::string stages, std::string rest = R"("limit":4)") {
    return R"({"fields":["id"],"rerank":[)" + stages + "]," + rest + "}";
  }
};

} // namespace

TEST(RerankerRegistryTest, registrationValidation) {
  RerankerRegistry r;
  auto maker = [](RerankContext&, const ParamReader&) -> std::shared_ptr<Reranker> { return {}; };
  r.add("rank", maker);
  EXPECT_THROW(r.add("rank", maker), std::invalid_argument);
  EXPECT_THROW(r.add("Bad-Name", maker), std::invalid_argument);
  EXPECT_THROW(r.add("vector", maker), std::invalid_argument);
  EXPECT_THROW(r.add("empty", {}), std::invalid_argument);
  r.freeze();
  EXPECT_THROW(r.add("later", maker), std::logic_error);
}

TEST_F(RerankerTest, scoresOrdersAndPages) {
  EXPECT_EQ("abcd", ids(search(R"({"fields":["id"]})")));
  for (std::string mode : {"position", "reverse"}) {
    for (auto format : {api::DocFormat::ROWS, api::DocFormat::COLUMNS, api::DocFormat::ADAPTIVE}) {
      auto req = search(list(stage(mode), R"("limit":4,"batch_size":1,"count_limit":-1)"), format);
      EXPECT_EQ("cbad", ids(req));
      EXPECT_EQ(4, req->getMatchCount());
      EXPECT_EQ("ad", ids(search(list(stage(mode), R"("offset":2,"limit":2)"), format)));
      EXPECT_EQ("c", ids(search(list(stage(mode), R"("limit":1)"), format)));
      EXPECT_EQ("d", ids(search(list(stage(mode), R"("offset":3,"limit":5)"), format)));
    }
  }
  EXPECT_EQ("abcd", ids(search(list(stage("tie")))));
  EXPECT_EQ("", ids(search(list(stage("position"), R"("limit":0)"))));
  EXPECT_EQ("", ids(search(list(stage("position"), R"("offset":100)"))));
  EXPECT_EQ("", ids(search(list(stage("position"), R"("query":"id:missing")"))));
  helper.clear();
  EXPECT_EQ("", ids(search(list(stage("position")))));
}

// _position_ is the hit's place in its stage's window, whatever later stages do.
TEST_F(RerankerTest, columnsStayWithTheirHits) {
  auto req = search(list(stage("position", 3, R"(,"score_column":"own")") + "," + R"({"vars":{"k":3},"expr":"$k - _rank","window":2})"));
  EXPECT_EQ("cbad", ids(req));
  auto second = search(list(stage("position", 3, R"(,"score_column":"own")") + "," + R"({"expr":"_rank","window":3})", R"("get_scores":true)"));
  EXPECT_EQ("abcd", ids(second));
  auto docs = second->getAllDocs();
  for (int64_t i = 0; i < 3; i++) {
    EXPECT_EQ(i, std::get<int64_t>(*find(docs[(size_t)i], "_position")));
    EXPECT_EQ((float)i, std::get<float>(*find(docs[(size_t)i], "own")));
  }
  EXPECT_EQ(nullptr, find(docs[3], "_position"));
  EXPECT_EQ(nullptr, find(docs[3], "own"));
}

// Hits without a score go below the others, and later stages see that.
TEST_F(RerankerTest, unscoredHits) {
  EXPECT_EQ("bdac", ids(search(list(stage("odd", 4)))));
  // Their old score (1, as high as any) must not count.
  EXPECT_EQ("bdac", ids(search(list(stage("odd", 4) + R"J(,{"expr":"def(score, -5)","window":4})J"))));
  EXPECT_EQ("bdac", ids(search(list(stage("odd", 4) + R"J(,{"expr":"normalize(score)","window":4})J"))));
  EXPECT_EQ("acbd", ids(search(list(stage("odd", 4, R"J(,"combine":"def(_rerank, 2)")J")))));
}

TEST_F(RerankerTest, failures) {
  for (std::string mode : {"throw", "infinite", "bad_order", "bad_column"}) {
    EXPECT_FALSE(search(list(stage(mode)))->ok()) << mode;
    // The stage before keeps its effect, and the columns stay selectable.
    auto req = search(R"({"fields":["id","own"],"rerank":[)" + stage(mode, 3, R"(,"on_error":"skip","score_column":"own")") + "]}");
    EXPECT_EQ("abcd", ids(req)) << mode;
    EXPECT_TRUE(req->hasWarning("rerank_skipped"));
    EXPECT_EQ(nullptr, find(req->getAllDocs()[0], "own"));
    EXPECT_EQ("cbad", ids(search(list(R"({"expr":"_rank","window":3},{"example_rank":{"mode":")" + mode
        + R"("},"window":3,"on_error":"skip"})")))) << mode;
  }
}

TEST_F(RerankerTest, validatesBeforeExecution) {
  for (std::string invalid : std::initializer_list<std::string>{
      R"({"plugin":{"name":"missing"}})", R"({"window":3})", stage("position", 0), stage("position", 10001),
      stage("position", 3, R"(,"on_error":"ignore")"), stage("position", 3, R"(,"vars":{"a":1})"),
      stage("position", 3, R"(,"score_column":"_position")"), stage("position", 3, R"(,"score_column":"_x")"),
      stage("position", 3, R"J(,"combine":"_rerank + nope(1)")J"),
      stage("reverse", 3, R"(,"combine":"_rerank")"), stage("position", 2) + "," + stage("position", 3),
      stage("position") + "," + stage("position"),  // the same column twice
      stage("reverse") + R"(,{"expr":"score","window":3})",
      R"({"example_rank":{"unknown":1}})"}) {
    EXPECT_FALSE(search(list(invalid, R"("limit":0)"))->ok()) << invalid;
  }
  for (std::string rest : {R"("sort":"id asc")", R"("collapse":{"field":"cat_s"})", R"("diversify":{"field":"cat_s","max_per_key":1})",
                           R"("row_ops":{"r":{"top_docs":{}}})"}) {
    EXPECT_FALSE(search(list(stage("position"), rest))->ok()) << rest;
  }
}

TEST_F(RerankerTest, cancellationCannotBeSkipped) {
  std::latch entered(1);
  exampleRerankerEntered = &entered;
  auto req = localReq(helper.getSearchEngine());
  std::stop_source stop;
  req->control.bindCancellation(stop.get_token());
  auto json = api::build::arenaStr(req->mr, list(stage("spin", 3, R"(,"on_error":"skip")")));
  ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr));
  std::thread caller([&] { req->execute(false); });
  entered.wait();
  stop.request_stop();
  caller.join();
  EXPECT_FALSE(req->ok());
}

TEST_F(RerankerTest, fusionAndDecorators) {
  std::string base = R"({"ops":{"q":{"fusion":{"rrf":{},"sources":{"a":{"query":"*:*","limit":4)";
  std::string rest = R"(}},"fields":["id"],"limit":4)";
  EXPECT_EQ("abcd", ids(search(base + rest + "}}}}")));
  auto req = search(base + rest + R"(,"decorate":{"label":{"text":"yes"}},"rerank":[)" + stage("position") + "]}}}}");
  EXPECT_EQ("cbad", ids(req));
  for (auto& doc : req->getAllDocs()) EXPECT_EQ(std::string("yes"), std::get<std::string>(*find(doc, "label")));
  EXPECT_FALSE(search(base + R"(,"rerank":[)" + stage("position") + "]" + rest + "}}}}")->ok());
}

TEST_F(RerankerTest, bucketChildrenAndFirstPhaseFacetDomain) {
  auto req = search(R"({"ops":{"cats":{"field_facet":{"field":"cat_s","ops":{"q":{"top_docs":{
    "fields":["id"],"limit":1,"rerank":[)" + stage("position", 2) + "]}}}}}}}");
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  std::string json;
  ASSERT_TRUE(api::write_json(**req->responses.front()->proto.ops.find("cats"), json));
  EXPECT_TRUE(json.contains("\"id\":\"b\"") && json.contains("\"id\":\"d\"")) << json;
  auto faceted = search(list(stage("position", 2), R"("limit":1,"ops":{"cats":{"field_facet":{"field":"cat_s"}}})"));
  ASSERT_TRUE(faceted->ok()) << faceted->errorMsg();
  json.clear();
  ASSERT_TRUE(api::write_json(**faceted->responses.front()->proto.ops.find("q"), json));
  EXPECT_TRUE(json.contains("\"x\"") && json.contains("\"y\"")) << json;
}

TEST_F(RerankerTest, wireRoundTrip) {
  auto req = localReq(helper.getSearchEngine());
  auto text = api::build::arenaStr(req->mr, list(stage("tie", 7, R"(,"combine":"score","on_error":"skip","score_column":"own")")));
  ASSERT_TRUE(api::read_json(req->rawRequest(), text, req->mr));
  std::vector<std::byte> wire;
  ASSERT_TRUE(api::encode(req->rawRequest(), wire));
  auto size = wire.size();
  wire.resize(size + 16);
  api::SearchRequest decoded;
  ASSERT_TRUE(api::decode(decoded, std::span<const std::byte>(wire).first(size), req->mr));
  std::string json;
  ASSERT_TRUE(api::write_json(decoded, json));
  api::SearchRequest again;
  std::string error;
  ASSERT_TRUE(api::read_json(again, api::build::arenaStr(req->mr, json), req->mr, &error)) << error << json;
  for (auto* request : {&decoded, &again}) {
    auto& top = std::get<api::TopDocs>((**request->ops.find("q")).kind);
    ASSERT_EQ(1u, top.rerank.size());
    const auto& stage = top.rerank[0];
    EXPECT_EQ("example_rank", std::get<api::PluginRerank>(stage.kind).name);
    EXPECT_EQ(7, stage.window);
    EXPECT_EQ("score", stage.combine);
    EXPECT_EQ("own", stage.score_column);
  }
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
  auto json = api::build::arenaStr(req->mr, list(stage("position", 3, R"(,"score_column":"own")"), R"("limit":4,"batch_size":1)"));
  ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr));
  helper.getSearchEngine().dispatch(*req.get(), -1, SearchEngine::Receiver::MAY_EXECUTE);
  ASSERT_TRUE(paused->resume);
  auto resume = std::move(paused->resume);
  std::thread resumer([resume = std::move(resume)] { resume(); });
  resumer.join();
  EXPECT_EQ("cbad", ids(req));
  auto docs = req->getAllDocs();
  ASSERT_EQ(4u, docs.size());
  EXPECT_EQ(2.0f, std::get<float>(*find(docs[0], "own")));
  EXPECT_EQ(nullptr, find(docs[3], "own"));
}
