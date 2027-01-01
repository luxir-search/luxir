// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// What _missing_, _typos_ and _spacing_ say about the hits of a list. The numbers of random
// texts are in TypoToleranceTest.

#include <format>
#include <ranges>
#include <string>
#include <vector>

#include <glaze/glaze.hpp>

#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"

namespace luxir::test {
namespace {

class MatchKeysTest : public LuxirTest {
protected:
  CollectionHelper helper{"main"};

  void SetUp() override {
    helper.indexAll({
        flatdoc("id", "1", "title_un", "the martian", "price_i", 5),
        flatdoc("id", "2", "title_un", "the martin chronicles", "price_i", 3),
        flatdoc("id", "3", "title_un", "wifi router", "price_i", 2),
        flatdoc("id", "4", "title_un", "blade runner", "price_i", 4)}, UpdateMessage::COMMIT);
    helper.indexAll({
        flatdoc("id", "5", "title_un", "red shoes", "price_i", 1),
        flatdoc("id", "6", "title_un", "red planet", "price_i", 6),
        flatdoc("id", "7", "title_un", "amazon com", "price_i", 7)}, UpdateMessage::COMMIT);
  }

  // Every correction at once, and as many missing words as may be.
  static std::string box(std::string_view q, std::string_view more = R"("relax":{"typos_below":"always","missing_below":"always"})") {
    return std::format(R"({{"instant_query":{{"q":"{}","fields":["title_un"],"prefix":false{}{}}}}})", q, more.empty() ? "" : ",", more);
  }

  // The rows in their order, each with its three numbers, or the error.
  std::string rows(std::string_view query, std::string_view more = "", std::string_view collection = "main") {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{},"limit":20,"fields":["id","_missing_","_typos_","_spacing_"]{}{}}})",
                                  query, more.empty() ? "" : ",", more), req->rawRequest(), req->mr);
    req->collection(collection).execute();
    if (!req->ok()) return req->errorMsg();
    std::string out;
    for (auto& doc : req->getDocs()) {
      if (!out.empty()) out += " ";
      out += std::get<std::string>(*find(doc, "id")) + ":";
      for (auto key : {"_missing_", "_typos_", "_spacing_"}) out += std::to_string(std::get<int64_t>(*find(doc, key)));
    }
    return out;
  }
};

TEST_F(MatchKeysTest, countsOfHits) {
  constexpr std::string_view byId = R"("sort":["id","_typos_"])";
  EXPECT_EQ("1:000 2:010", rows(box("martian"), byId));
  EXPECT_EQ("3:001", rows(box("wi-fi"), byId));
  EXPECT_EQ("4:001", rows(box("bladerunner"), byId));
  EXPECT_EQ("4:010", rows(box("blade runer"), byId));
  EXPECT_EQ("7:001", rows(box("amazon.com"), byId));
  EXPECT_EQ("2:010 1:110", rows(box("martin chronicels"), R"("sort":["_missing_","id"])"));
  EXPECT_EQ("1:100 2:110 5:100 6:100", rows(box("red martian"), byId));
  // The operator does not need the other word, so nothing is missing or changed.
  EXPECT_EQ("1:000 2:000", rows(box("the martian", R"("operator":"or")"), byId));
  EXPECT_EQ("1:000 5:000 6:000", rows(box("red | martian", R"("relax":false)"), byId));
  EXPECT_EQ("1:000 2:000 3:000 4:000 5:000 6:000 7:000", rows(box(""), byId));
  // A quote matches as it is, or not.
  EXPECT_EQ("1:000 2:010", rows(box("\\\"the\\\" martian"), byId));
  helper.indexAll({flatdoc("id", "8", "title_un", "c s lewis")}, UpdateMessage::COMMIT);
  EXPECT_EQ("8:001", rows(box("cs lewis"), byId));
  // A word that is optional between its neighbors is not missing, but is not as typed.
  EXPECT_EQ("4:001", rows(box("blade and runner", R"("optional_between":["and"])"), byId));
  EXPECT_EQ("4:011", rows(box("blade and runer", R"("optional_between":["and"])"), byId));
  EXPECT_EQ("4:100", rows(box("blade and runner", R"("optional_between":[],"relax":{"missing_below":"always"})"), byId));
}

TEST_F(MatchKeysTest, initialsBesideACorrectedWord) {
  helper.indexAll({flatdoc("id", "8", "title_un", "j. r. r. tolkien")}, UpdateMessage::COMMIT);
  EXPECT_EQ("8:011", rows(box("jrr tolkein", "")));
  helper.indexAll({flatdoc("id", "9", "title_un", "tolkein street")}, UpdateMessage::COMMIT);
  EXPECT_EQ("8:011", rows(box("jrr tolkein", R"("relax":{"max_missing":0})")));
  EXPECT_EQ("", rows(box("jrr tolkein", R"("relax":false)")));
}

// The same word stands at two places, with initials beside one neighbor and not the other.
TEST_F(MatchKeysTest, initialsOfARepeatedWord) {
  helper.clear();
  helper.indexAll({flatdoc("id", "1", "title_un", "C. S. Lewis on Forester"), flatdoc("id", "2", "title_un", "Anderson M. D. Clinic"),
                   flatdoc("id", "3", "title_un", "CS Studies"), flatdoc("id", "4", "title_un", "CS Today"),
                   flatdoc("id", "5", "title_un", "MD Studies"), flatdoc("id", "6", "title_un", "MD Today")}, UpdateMessage::COMMIT);
  EXPECT_EQ("1:100 3:100 4:100", rows(box("cs forester", ""), R"("sort":["_missing_","id"])"));  // the letters stand elsewhere
  EXPECT_EQ("1:101 3:200 4:200", rows(box("cs lewis cs forester", "")));
  EXPECT_EQ("2:101", rows(box("md anderson md clinic", R"("relax":{"max_missing":1})")));
}

TEST_F(MatchKeysTest, sorts) {
  auto sorted = [&](std::string_view q, std::string_view sort) {
    std::string ids;
    for (auto row : std::views::split(rows(box(q), std::format(R"("sort":{})", sort)), ' ')) ids += *row.begin();
    return ids;
  };
  EXPECT_EQ("1562", sorted("red martian", R"("_typos_")"));  // then by score
  EXPECT_EQ("5162", sorted("red martian", R"(["_typos_","price_i"])"));
  EXPECT_EQ("2516", sorted("red martian", R"(["_typos_ desc","price_i"])"));
  EXPECT_EQ("5216", sorted("red martian", R"(["price_i","_typos_"])"));
  EXPECT_EQ("5126", sorted("red martian", R"(["_typos_ * 3 + price_i"])"));
  EXPECT_EQ("2516", sorted("red martian", R"(["let(t, _typos_, t * 10 + _missing_) desc","price_i"])"));
  EXPECT_EQ("12", sorted("martian", R"("_typos_")"));
  EXPECT_EQ("21", sorted("martian", R"(["price_i","_typos_"])"));
}

TEST_F(MatchKeysTest, inFrontOfOtherSorts) {
  auto sorted = [&](std::string_view query, std::string_view sort) {
    std::string ids;
    for (auto row : std::views::split(rows(query, std::format(R"("sort":{})", sort)), ' ')) ids += *row.begin();
    return ids;
  };
  EXPECT_EQ("5162", sorted(box("red martian"), R"("price_i")"));
  EXPECT_EQ("6152", sorted(box("red martian"), R"("price_i desc")"));
  // A score has the corrections in it.
  EXPECT_EQ("21", sorted(std::format(R"({{"rescore":{{"query":{},"expr":"1"}}}})", box("the martian")), R"(["score","price_i"])"));
}

// The sort that a list has got, what of it was not compared, and the values of its results.
TEST_F(MatchKeysTest, resolvedSort) {
  auto resolvedOf = [&](std::string_view query, std::string_view sort) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{},"fields":["_sort_"],"sort":{},"document_format":"rows"}})", query, sort), req->rawRequest(), req->mr);
    req->rawRequest().collection = "main";
    std::string out;
    for (const auto& note : helper.getSearchEngine().explain(req->rawRequest(), {}).notes) {
      if (note.starts_with("op ") && note.find("step") == note.npos) out += note + "\n";
    }
    req->execute();
    if (!req->ok()) return req->errorMsg();
    glz::generic_i64 body;
    EXPECT_FALSE(glz::read_json(body, renderSearchResponseBody(req->responses.back()->proto)));
    for (auto& row : body["ops"]["q"]["docs"].get_array()) out += glz::write_json(row["_sort_"]).value();
    return out;
  };
  auto resolved = [&](std::string_view q, std::string_view sort) { return resolvedOf(box(q), sort); };
  EXPECT_EQ("op q: sort _missing_ asc, _typos_ asc, price_i asc\nop q: _missing_ is 0 for every result and not compared\n[0,0,5][0,1,3]",
            resolved("martian", R"(["_typos_","price_i"])"));
  EXPECT_EQ("op q: sort price_i asc, _missing_ asc, _spacing_ desc, id asc\n"
            "op q: _missing_ is 0 for every result and not compared\nop q: _spacing_ is 1 for every result and not compared\n[2,0,1,\"3\"]",
            resolved("wi-fi", R"(["price_i","_spacing_ desc","id"])"));
  EXPECT_TRUE(resolved("martian", R"(["_missing_","_typos_"])").starts_with("op q: sort _missing_ asc, _typos_ asc, score desc\n"));
  EXPECT_EQ("op q: sort _missing_ asc, _typos_ asc, price_i asc; name a match key to write another order\n"
            "op q: _missing_ is 0 for every result and not compared\n[0,0,5][0,1,3]", resolved("martian", R"("price_i")"));
  EXPECT_EQ("[0,5][1,3]", resolved("martian", R"(["_missing_ + _typos_","price_i"])"));
  EXPECT_EQ("op q: no match key is compared before the sort: the list has 2 instant_query, and 0 of them relax\n[5]",
            resolvedOf(std::format(R"({{"boolean":{{"required":[{},{}]}}}})", box("martian", R"("relax":false)"), box("the", R"("relax":false)")),
                       R"("price_i")"));
  EXPECT_EQ("op q: no match key is compared before the sort: with collapse.sort it only picks the best document of each group; "
            "name _missing_ in it to have the closest one\n[3][5]",
            resolved("martian", R"-("price_i","collapse":{"field":"id","sort":["m"],"ops":{"m":"sum(price_i)"}})-"));
  EXPECT_EQ("sort '_typos_': mode and missing apply to field values; '_typos_' has exactly one value per document",
            rows(box("martian"), R"("sort":{"expr":"_typos_","missing":"_first"})"));
}

TEST_F(MatchKeysTest, whichQueryTheyAreAbout) {
  constexpr std::string_view byId = R"("sort":["id","_typos_"])";
  auto simple = R"({"simple_query":{"q":"martian","fields":["title_un"],"typos":true}})";
  auto of = [&](std::string_view field, std::string_view query) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{},"fields":["id","{}"]}})", query, field), req->rawRequest(), req->mr);
    req->collection("main").execute();
    return req->ok() ? std::string("ok") : req->errorMsg();
  };
  EXPECT_EQ("ok", of("_typos_", simple));
  EXPECT_EQ("fields '_missing_' would be 0 for every result: a simple_query leaves out no words, and all have to match it. "
            "Use '_typos_' or '_spacing_'.", of("_missing_", simple));
  EXPECT_EQ("fields '_typos_' needs one instant_query or simple_query in the list's query, and this list has none.",
            of("_typos_", R"("title_un:martian")"));
  EXPECT_EQ("fields '_typos_' needs one instant_query or simple_query in the list's query, and this list has none.",
            of("_typos_", std::format(R"({{"boolean":{{"filter":[{}]}}}})", simple)));
  EXPECT_EQ("fields '_typos_' needs one instant_query or simple_query in the list's query, and this list has 2. "
            "Put the text into one of them.",
            of("_typos_", std::format(R"({{"boolean":{{"required":[{},{}]}}}})", simple, simple)));

  auto both = [&](std::string_view clause, std::string_view first, std::string_view second) {
    return rows(std::format(R"({{"boolean":{{"{}":[{},{}]}}}})", clause, first, second), byId);
  };
  // The one that relaxes, or the only instant_query.
  EXPECT_EQ("1:000 2:010", both("required", box("martian"), box("the", R"("relax":false)")));
  EXPECT_EQ("2:000", both("required", box("martin", R"("relax":false)"), simple));
  // A hit of another clause has none of the words.
  EXPECT_EQ("1:000 2:010 5:100", both("optional", box("martian", ""), R"("title_un:shoes")"));
  EXPECT_EQ("1:000 5:200", both("optional", box("the martian", R"("relax":false)"), R"("title_un:shoes")"));
  // So they come last where the keys are named, also with a simple_query, for which nothing comes in front.
  auto beside = R"({"boolean":{"optional":[{"simple_query":{"q":"martain","fields":["title_un"],"typos":true}},"title_un:shoes"]}})";
  EXPECT_EQ("1:010 2:010 5:100", rows(beside, R"("sort":["_typos_","id"])"));
  EXPECT_EQ("5:100 2:010 1:010", rows(beside, R"("sort":"price_i")"));
}

// The sort of a list also finds the best document of each group, when no rows are asked for.
TEST_F(MatchKeysTest, groupsByMetric) {
  for (auto sort : {R"("_typos_")", R"(["_typos_ + 1","price_i"])", R"("price_i")"}) {
    for (int limit : {0, 5}) {
      SCOPED_TRACE(std::format("{} {}", sort, limit));
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(std::format(R"-({{"query":{},"limit":{},"count_limit":-1,"fields":["id","_typos_"],"sort":{},
          "collapse":{{"field":"id","sort":["m"],"ops":{{"m":"sum(price_i)"}}}}}})-", box("martian"), limit, sort), req->rawRequest(), req->mr);
      req->collection("main").execute();
      ASSERT_OK(req);
      EXPECT_EQ(2, req->getMatchCount());
      EXPECT_EQ(limit ? 2u : 0u, req->getDocs().size());
    }
  }
}

TEST_F(MatchKeysTest, nestedRows) {
  SchemaBuilder schema;
  schema.field("items").type = api::FieldDef::FieldClass::NESTED;
  schema.field("items.text").type = api::FieldDef::FieldClass::TEXT;
  CollectionHelper nested{"nested"};
  schema.set(nested.collection());
  CollectionHelper::UpdateBuilder input;
  for (auto json : {R"({"id":"a","items":[{"text":"green doar"},{"text":"red door"}]})",
                    R"({"id":"b","items":[{"text":"gren doar"},{"text":"door"},{"text":"grean"}]})",
                    R"({"id":"c","items":[{"text":"door"}]})"}) {
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit();
  ASSERT_TRUE(nested.submit(input).success);
  auto typed = [](std::string_view q) {
    return std::format(R"({{"instant_query":{{"q":"{}","fields":["items.text"],"prefix":false}}}})", q);
  };
  // Each word is in the row that has it best.
  EXPECT_EQ("a:000 b:010", rows(typed("green door"), "", "nested"));
  EXPECT_EQ("b:010 a:000", rows(typed("green door"), R"("sort":"_typos_ desc")", "nested"));
}

// Where a list has no such numbers, asking for them is an error.
TEST_F(MatchKeysTest, onlyInLists) {
  auto error = [&](std::string_view body) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(body, req->rawRequest(), req->mr);
    req->collection("main").execute();
    return req->ok() ? "" : req->errorMsg();
  };
  EXPECT_EQ("fields '_typos_' is not available in a fusion. Use it in the sort or fields of a list.",
            error(std::format(R"({{"ops":{{"f":{{"fusion":{{"rrf":{{}},"sources":{{"a":{{"query":{}}}}},"fields":["_typos_"]}}}}}}}})", box("martian"))));
  for (auto body : {R"-({"query":{"rescore":{"query":"title_un:red","expr":"score / (1 + _typos_)"}}})-",
                    R"-({"query":"title_un:red","ops":{"m":"sum(_typos_)"}})-"}) {
    EXPECT_NE(std::string::npos, error(body).find(
        "'_typos_' is not available here. Use it in the sort or fields of a list.")) << error(body);
  }
}

} // namespace
} // namespace luxir::test
