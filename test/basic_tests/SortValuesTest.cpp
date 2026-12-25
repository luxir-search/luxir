// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The _sort_ returned field: a document's values under its list's sort.

#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "luxir/server/JsonResponse.h"
#include <glaze/glaze.hpp>

namespace luxir::test {
namespace {

std::string json(const glz::generic_i64& value) {
  std::string out;
  EXPECT_FALSE(glz::write_json(value, out));
  return out;
}

class SortValuesTest : public LuxirTest {
protected:
  CollectionHelper helper;

  void SetUp() override {
    LuxirTest::SetUp();
    // Two segments; d has none of the sort fields.
    ASSERT_TRUE(helper.indexAll({
        flatdoc("id", "a", "n_i", (int64_t)3, "s_s", "x", "t_sc", "q", "m_is", vec_i(1, 5),
                "tags_ss", vecs("p", "r"), "key_s", "g1", "when_dt", "2024-01-02", "body_w", "red red"),
        flatdoc("id", "b", "n_i", (int64_t)1, "s_s", "y", "t_sc", "o", "m_is", vec_i(2, 9),
                "key_s", "g1", "when_dt", "2024-01-01", "body_w", "red blue")},
        UpdateMessage::COMMIT).success);
    ASSERT_TRUE(helper.indexAll({
        flatdoc("id", "c", "n_i", (int64_t)2, "s_s", "z", "m_is", vec_i(4), "key_s", "g2",
                "when_dt", "2024-01-03", "body_w", "red blue green"),
        flatdoc("id", "d", "body_w", "blue")}, UpdateMessage::COMMIT).success);
    ASSERT_EQ(2u, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());
  }

  // Every returned row over every batch, as rendered JSON.
  std::vector<glz::generic_i64> rows(std::string_view request, std::string_view op = "q") {
    auto req = localReq(helper.getSearchEngine());
    EXPECT_TRUE(api::read_json(req->rawRequest(), request, req->mr)) << request;
    req->execute(-1);
    EXPECT_OK(req);
    std::vector<glz::generic_i64> out;
    for (auto* response : req->responses) {
      glz::generic_i64 body;
      EXPECT_FALSE(glz::read_json(body, renderSearchResponseBody(response->proto)));
      if (!body["ops"].contains(op)) continue;
      for (auto& row : body["ops"][op]["docs"].get_array()) out.push_back(row);
    }
    return out;
  }

  // "id=<_sort_ as JSON>" per row, in rank order.
  std::vector<std::string> sortValues(std::string_view sort, std::string_view format = "rows",
                                      int batch = 100) {
    std::string request = R"({"collection":"main","fields":["id","_sort_"],"sort":)" + std::string(sort)
        + R"(,"document_format":")" + std::string(format) + R"(","batch_size":)" + std::to_string(batch) + "}";
    std::vector<std::string> out;
    for (auto& row : rows(request)) {
      out.push_back(row["id"].get_string() + "=" + (row.contains("_sort_") ? json(row["_sort_"]) : ""));
    }
    return out;
  }
};

TEST_F(SortValuesTest, columnAndExpressionClausesInEveryFormat) {
  std::vector<std::string> expected{R"(a=[3,"x"])", R"(c=[2,"z"])", R"(b=[1,"y"])", "d=[null,null]"};
  for (auto format : {"rows", "columns", "adaptive"}) {
    for (int batch : {1, 3, 100}) {
      EXPECT_EQ(expected, sortValues(R"(["n_i desc","s_s asc"])", format, batch)) << format << batch;
    }
  }
  EXPECT_EQ((std::vector<std::string>{R"(a=[6,"a"])", R"(c=[4,"c"])", R"(b=[2,"b"])", R"(d=[null,"d"])"}),
            sortValues(R"(["n_i * 2 desc","id asc"])"));
  // A string column without an index, and the document order clause.
  auto unindexed = sortValues(R"(["t_sc asc","_docid_ asc"])");
  ASSERT_EQ(4u, unindexed.size());
  EXPECT_EQ(R"(b=["o",1])", unindexed[0]);
  EXPECT_EQ(R"(a=["q",0])", unindexed[1]);
}

TEST_F(SortValuesTest, multiValuedFieldsReportTheValueTheyRankBy) {
  EXPECT_EQ((std::vector<std::string>{"a=[1]", "b=[2]", "c=[4]", "d=[null]"}), sortValues(R"("m_is asc")"));
  EXPECT_EQ((std::vector<std::string>{"b=[9]", "a=[5]", "c=[4]", "d=[null]"}), sortValues(R"("m_is desc")"));
  auto tags = sortValues(R"(["tags_ss desc","id asc"])");
  EXPECT_EQ(R"(a=["r","a"])", tags[0]);
}

TEST_F(SortValuesTest, modePicksTheReportedValue) {
  EXPECT_EQ((std::vector<std::string>{"c=[4]", "a=[5]", "b=[9]", "d=[null]"}),
            sortValues(R"({"field":"m_is","dir":"asc","mode":"max"})"));
  EXPECT_EQ((std::vector<std::string>{"c=[4]", "b=[2]", "a=[1]", "d=[null]"}),
            sortValues(R"({"field":"m_is","dir":"desc","mode":"min"})"));
  EXPECT_EQ(R"(a=["p"])", sortValues(R"({"field":"tags_ss","dir":"desc","mode":"min"})")[0]);
  EXPECT_EQ((std::vector<std::string>{"a=[3]", "c=[4]", "b=[5.5]", "d=[null]"}),
            sortValues(R"({"field":"m_is","dir":"asc","mode":"avg"})"));
}

TEST_F(SortValuesTest, missingLiteralPlacesButStaysNull) {
  // d sorts as 0, ahead of the others, but reports no value.
  EXPECT_EQ((std::vector<std::string>{"d=[null]", "b=[1]", "c=[2]", "a=[3]"}),
            sortValues(R"({"field":"n_i","dir":"asc","missing":0})"));
  EXPECT_EQ("d=[null]", sortValues(R"({"field":"n_i * 2","dir":"asc","missing":0})")[0]);
}

TEST_F(SortValuesTest, datesRenderAsTheReturnedField) {
  auto found = rows(R"({"collection":"main","fields":["id","when_dt","_sort_"],"sort":"when_dt desc"})");
  ASSERT_EQ(4u, found.size());
  for (size_t i = 0; i < 3; i++) EXPECT_EQ(json(found[i]["when_dt"]), json(found[i]["_sort_"][0]));
  EXPECT_EQ("c", found[0]["id"].get_string());
}

TEST_F(SortValuesTest, scoreClausesAndScoreRankedLists) {
  for (auto sort : {"", R"(,"sort":["score desc","n_i asc"])", R"(,"sort":"score * 2 desc")"}) {
    auto found = rows(std::string(R"({"collection":"main","query":"body_w:red","get_scores":true,)")
        + R"("fields":["id","_sort_"],"document_format":"columns")" + sort + "}");
    ASSERT_EQ(3u, found.size()) << sort;
    for (auto& row : found) {
      double score = row["_score_"].as_number();
      if (std::string_view(sort).find("* 2") != std::string_view::npos) score *= 2;
      EXPECT_FLOAT_EQ(score, row["_sort_"][0].as_number()) << sort;
    }
  }
}

TEST_F(SortValuesTest, onlyReturnedWhenNamed) {
  for (auto& row : rows(R"({"collection":"main","fields":["id"],"sort":"n_i desc"})")) {
    EXPECT_FALSE(row.contains("_sort_"));
  }
  for (auto& row : rows(R"({"collection":"main","sort":"n_i desc"})")) EXPECT_FALSE(row.contains("_sort_"));
}

TEST_F(SortValuesTest, collapseFusionAndRowOperations) {
  // Under collapse it is the returned head's values, which head_sort picks.
  auto heads = rows(R"({"collection":"main","fields":["id","_sort_"],"sort":"n_i desc","get_scores":true,
      "filter":["body_w:red"],"collapse":{"field":"key_s","head_sort":"n_i asc"}})");
  ASSERT_EQ(2u, heads.size());
  EXPECT_EQ("b", heads[0]["id"].get_string());
  EXPECT_EQ(1, heads[0]["_sort_"][0].as_number());
  EXPECT_EQ(3, heads[0]["_group_"]["rank"][0].as_number());
  EXPECT_EQ(2, heads[1]["_sort_"][0].as_number());

  // A fused list ranks by its fused score.
  auto fused = rows(R"({"ops":{"f":{"fusion":{"rrf":{},"sources":{
      "up":{"query":"body_w:red","sort":"n_i asc","limit":3},
      "down":{"query":"body_w:red","sort":"n_i desc","limit":3}},
      "get_scores":true,"fields":["id","_sort_"],"document_format":"rows"}}}})", "f");
  ASSERT_EQ(3u, fused.size());
  for (auto& row : fused) EXPECT_EQ(json(row["_score_"]), json(row["_sort_"][0]));

  // A diversified list keeps its sort.
  auto diverse = rows(R"({"collection":"main","fields":["id","n_i","_sort_"],"sort":"n_i desc",
      "diversify":{"field":"key_s","max_per_key":1}})");
  ASSERT_FALSE(diverse.empty());
  EXPECT_EQ("a", diverse[0]["id"].get_string());
  for (auto& row : diverse) {
    if (row.contains("n_i")) {
      EXPECT_EQ(json(row["n_i"]), json(row["_sort_"][0])) << json(row);
    }
  }

  // A row operation's list has its own sort.
  auto outer = rows(R"({"ops":{"q":{"top_docs":{"sort":"id asc","limit":1,"fields":["id"],"row_ops":{
      "self":{"top_docs":{"sort":"n_i desc","fields":["id","_sort_"]}}}}}}})");
  ASSERT_EQ(1u, outer.size());
  EXPECT_EQ(3, outer[0]["self"]["docs"][0]["_sort_"][0].as_number());
}

} // namespace
} // namespace luxir::test
