// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// What _missing_, _typos_ and _spacing_ say about the hits of a list. The numbers of random
// texts are in TypoToleranceTest.

#include <format>
#include <string>
#include <vector>

#include "luxir/server/JsonRequest.h"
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
  constexpr std::string_view byId = R"("sort":"id")";
  EXPECT_EQ("1:000 2:010", rows(box("martian"), byId));
  EXPECT_EQ("3:001", rows(box("wi-fi"), byId));
  EXPECT_EQ("4:001", rows(box("bladerunner"), byId));
  EXPECT_EQ("4:010", rows(box("blade runer"), byId));
  EXPECT_EQ("7:001", rows(box("amazon.com"), byId));
  EXPECT_EQ("2:010 1:110", rows(box("martin chronicels"), byId));
  EXPECT_EQ("1:100 2:110 5:100 6:100", rows(box("red martian"), byId));
  // The operator does not need the other word, so nothing is missing or changed.
  EXPECT_EQ("1:000 2:000", rows(box("the martian", R"("operator":"or")"), byId));
  EXPECT_EQ("1:000 5:000 6:000", rows(box("red | martian", R"("relax":false)"), byId));
  EXPECT_EQ("1:000 2:000 3:000 4:000 5:000 6:000 7:000", rows(box(""), byId));
  // A quote matches as it is, or not.
  EXPECT_EQ("1:000 2:010", rows(box("\\\"the\\\" martian"), byId));
}

TEST_F(MatchKeysTest, whichQueryTheyAreAbout) {
  constexpr std::string_view byId = R"("sort":"id")";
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
  EXPECT_EQ("1:010 2:010 5:100", both("optional", R"({"simple_query":{"q":"martain","fields":["title_un"],"typos":true}})",
                                      R"("title_un:shoes")"));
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
}

} // namespace
} // namespace luxir::test
