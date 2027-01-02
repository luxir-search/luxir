// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <oneapi/tbb/global_control.h>

#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <thread>

#include "luxir/api/padded_input.h"
#include "luxir/codec/NumColumnFormat.h"
#include "luxir/index/NormsWriter.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/BooleanWeight.h"
#include "luxir/query/ClosenessSource.h"
#include "luxir/query/FirstFoundQuery.h"
#include "luxir/query/SimpleQueryLowering.h"
#include "luxir/query/KnnQuery.h"
#include "luxir/query/MultiTermQuery.h"
#include "luxir/query/QueryStats.h"
#include "luxir/query/RescoreQuery.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/FilterCache.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/WordRows.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TaskSpawnCounter.h"
#include "test/TestReadScope.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

void expectSameList(const api::DocList& want, const api::DocList& got, std::string_view facetName);

std::string_view openQuoteDetail(const LocalReq& req) {
  const auto& profile = req.responses.back()->proto.profile;
  if (!profile) return {};
  for (const auto& op : profile->ops) {
    if (op.name != "q") continue;
    for (const auto& piece : op.pieces) {
      if (piece.kind == "open_quote" && !piece.details.empty()) return piece.details.front();
    }
  }
  return {};
}

std::vector<std::string_view> quoteAttempts(const LocalReq& req) {
  std::vector<std::string_view> result;
  const auto& profile = req.responses.back()->proto.profile;
  if (!profile) return result;
  for (const auto& op : profile->ops) {
    if (op.name != "q") continue;
    for (const auto& piece : op.pieces) {
      if (piece.kind == "open_quote" && !piece.details.empty()) result.push_back(piece.details.front());
    }
  }
  return result;
}

} // namespace

class InstantQueryTest : public LuxirTest {
protected:
  CollectionHelper helper{"main"};
  CollectionHelper* searched = &helper;

  void SetUp() override { index(helper); }

  static void index(CollectionHelper& to) {
    to.indexAll({
        flatdoc("id", "1", "title_un", "blade runner", "body_un", "a replicant story with wifi", "views_i", 1000),
        flatdoc("id", "2", "title_un", "the running man", "body_un", "arnold runs fast", "views_i", 10),
        flatdoc("id", "3", "title_un", "bladed weapons", "body_un", "the story of a blade", "views_i", -5)},
        UpdateMessage::COMMIT);
  }

  // The list for one query in the form of a request. Unless that says how it relaxes, the
  // list always goes on to every correction, and no word may be missing.
  LocalReqHandle run(std::string_view json, std::string_view q = {}, bool completeAtCaret = false, int limit = -1) {
    auto req = localReq(searched->getSearchEngine());
    auto& top = req->collection("main").topDocs("q").fields({"id"}).getScores().limit(limit);
    std::string error;
    EXPECT_TRUE(api::read_json(top.rawQuery(), json, top.mr(), &error)) << json << ": " << error;
    if (auto* query = std::get_if<api::InstantQuery>(&top.rawQuery().kind)) {
      if (q.data()) query->q = q;
      if (!completeAtCaret && !query->prefix) query->prefix.emplace().off = true;
      if (!query->relax) {
        auto& relax = query->relax.emplace();
        relax.typos_below.emplace().kind = int64_t{1000};
        relax.max_missing = 0;
      }
    }
    req->execute();
    return req;
  }

  LocalReqHandle type(std::string_view q, std::string_view settings = "", bool completeAtCaret = false) {
    return run(std::format(R"({{"instant_query":{{"fields":["title_un","body_un"]{}}}}})", settings), q, completeAtCaret);
  }

  std::map<std::string, float> scores(LocalReqHandle req) {
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::map<std::string, float> out;
    if (!req->ok()) return out;
    for (const auto* response : req->responses) {
      const auto* op = response->proto.ops.find("q");
      const auto* list = op ? (**op).docList() : nullptr;
      if (!list || list->row_count == 0) continue;
      auto ids = std::get<api::ColStr>(list->columns.at("id").kind).v;
      auto values = std::get<api::ColFloat>(list->columns.at("_score_").kind).v;
      for (size_t i = 0; i < ids.size(); ++i) out.emplace(ids[i], values[i]);
    }
    return out;
  }

  static std::vector<std::pair<std::string, uint32_t>> ranked(const LocalReq& req) {
    std::vector<std::pair<std::string, uint32_t>> hits;
    for (const auto* response : req.responses) {
      const auto* op = response->proto.ops.find("q");
      const auto* list = op ? (**op).docList() : nullptr;
      if (!list || list->row_count == 0) continue;
      auto ids = std::get<api::ColStr>(list->columns.at("id").kind).v;
      auto scores = std::get<api::ColFloat>(list->columns.at("_score_").kind).v;
      for (size_t i = 0; i < ids.size(); ++i) hits.emplace_back(ids[i], std::bit_cast<uint32_t>(scores[i]));
    }
    return hits;
  }

  std::string ids(std::string_view q, std::string_view settings = "") {
    std::string out;
    for (const auto& [id, score] : scores(type(q, settings))) out += id;
    return out;
  }
};

TEST_F(InstantQueryTest, curlyApostrophesInSearchBoxes) {
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "straight", "title_un", "D\u00d6N'T", "title_t", "D\u00d6N'T"),
      flatdoc("id", "left", "title_un", "D\u00d6N\u2018T", "title_t", "D\u00d6N\u2018T"),
      flatdoc("id", "right", "title_un", "D\u00d6N\u2019T", "title_t", "D\u00d6N\u2019T")},
      UpdateMessage::COMMIT).success);
  for (std::string_view field : {"title_un", "title_t"}) {
    for (std::string_view mark : {"'", "\u2018", "\u2019"}) {
      auto word = std::format("{}{}t", field == "title_un" ? "d\u00f6n" : "don", mark);
      for (std::string_view query : {"simple_query", "instant_query"}) {
        auto json = std::format(R"({{"{}":{{"q":"{}","fields":["{}"],"typos":false,"spacing":false}}}})",
                                query, word, field);
        EXPECT_EQ(3u, scores(run(json)).size()) << json;
      }
    }
  }
}

TEST_F(InstantQueryTest, spacingIsIndependentOfLetters) {
  helper.indexAll({flatdoc("id", "4", "body_un", "blade runner"),
                   flatdoc("id", "5", "title_un", "amazon com"),
                   flatdoc("id", "6", "body_un", "amazon com")}, UpdateMessage::COMMIT);
  auto found = [&](std::string_view box, std::string_view q, std::string_view fields, std::string_view settings) {
    std::string hits;
    for (const auto& [id, score] : scores(run(
             std::format(R"({{"{}":{{"q":"{}","fields":{}{} }}}})", box, q, fields, settings)))) hits += id;
    return hits;
  };
  constexpr auto both = R"(["title_un","body_un"])";
  constexpr auto noLetters = R"(,"typos":false)";
  constexpr auto noSpacing = R"(,"typos":false,"spacing":false)";
  EXPECT_EQ("14", found("instant_query", "bladerunner", both, noLetters));
  EXPECT_EQ("", found("instant_query", "bladerunner", both, noSpacing));
  EXPECT_EQ("", found("simple_query", "bladerunner", both, noLetters));
  EXPECT_EQ("14", found("simple_query", "bladerunner", both, R"(,"typos":false,"spacing":true)"));
  EXPECT_TRUE(scores(type("bladerunner", noLetters, true)).contains("1"));
  EXPECT_TRUE(scores(type("bladerunner", noSpacing, true)).empty());
  EXPECT_EQ("14", found("instant_query", "runer", both, R"(,"spacing":false)"));
  EXPECT_EQ("", found("instant_query", "runer", both, noLetters));
  EXPECT_EQ("1", found("instant_query", "wi-fi", both, noLetters));
  EXPECT_EQ("", found("instant_query", "wi-fi", both, noSpacing));

  constexpr auto onlyBody = R"([{"field":"title_un","spacing":false},{"field":"body_un","spacing":true}])";
  EXPECT_EQ("4", found("instant_query", "bladerunner", onlyBody, noSpacing));
  EXPECT_EQ("6", found("instant_query", "amazon.com", onlyBody, noLetters));
  EXPECT_EQ("4", found("simple_query", "bladerunner",
                       R"([{"field":"title_un","typos":false},"body_un"])", R"(,"typos":true)"));
}

TEST_F(InstantQueryTest, optionalBetweenItsNeighbors) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "procter & gamble"),
                               flatdoc("id", "2", "title_un", "procter and gamble"),
                               flatdoc("id", "3", "title_un", "gamble procter", "body_un", "and"),
                               flatdoc("id", "4", "title_un", "procter", "body_un", "gamble"),
                               flatdoc("id", "5", "title_un", "q&a")}, UpdateMessage::COMMIT).success);
  constexpr std::string_view first = R"(,"relax":false,"optional_between":["and"])", off = R"(,"relax":false,"optional_between":[])";
  auto found = [&](std::string_view q, std::string_view settings, bool caret = false) {
    std::string out;
    for (const auto& [id, score] : scores(type(q, settings, caret))) out += id;
    return out;
  };
  EXPECT_EQ("123", found("procter and gamble", first));
  EXPECT_EQ("23", found("procter and gamble", off));
  EXPECT_EQ("123", found("proctor and gambel", first));
  EXPECT_EQ("123", found("procter and gamble", R"(,"relax":false,"typos":false,"spacing":false,"optional_between":["and"])"));
  EXPECT_EQ("1", found("procter plus gamble", R"(,"relax":false,"typos":false,"optional_between":["plus"])"));
  // Quoted, excluded or needed, it is a word as any other.
  EXPECT_EQ("23", found("procter +and gamble", first));
  EXPECT_EQ("2", found("\"procter and gamble\"", first));
  EXPECT_EQ("23", found("procter \"and\" gamble", first));
  EXPECT_EQ("14", found("procter -and gamble", first));
  // The last word may be begun, but one letter is a whole word.
  EXPECT_EQ("123", found("procter and gam", first, true));
  EXPECT_EQ("23", found("procter and g", first, true));
  EXPECT_EQ("5", found("q and a", first, true));

  // It is no gap: what is behind stands as close as in the text itself. If all words are asked
  // for, a little is left out of the score for each one that is missing.
  auto scoreOf = [&](std::string_view q, std::string_view id, std::string_view settings) { return scores(type(q, settings)).at(std::string(id)); };
  float exact = scoreOf("procter gamble", "1", first);
  EXPECT_FLOAT_EQ(0.96f * exact, scoreOf("procter and gamble", "1", first));
  constexpr std::string_view either = R"(,"relax":false,"operator":"or","optional_between":["and"])";
  EXPECT_FLOAT_EQ(exact, scoreOf("procter and gamble", "1", either));

  auto simple = [&](std::string_view settings) {
    return scores(run(std::format(R"({{"simple_query":{{"q":"procter and gamble","fields":["title_un","body_un"],
                                       "operator":"and"{}}}}})", settings))).contains("1");
  };
  EXPECT_FALSE(simple(""));
  EXPECT_FALSE(simple(R"(,"typos":true,"optional_between":[])"));
  EXPECT_TRUE(simple(R"(,"typos":true,"optional_between":["and"])"));
  EXPECT_TRUE(simple(R"(,"optional_between":["and"])"));
}

TEST_F(InstantQueryTest, andIsOptionalByDefault) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "procter & gamble")}, UpdateMessage::COMMIT).success);
  auto found = [&](std::string_view box, std::string_view settings) {
    return !scores(run(std::format(R"({{"{}":{{"q":"procter and gamble","fields":["title_un","body_un"],"operator":"and"{}}}}})",
                                   box, settings))).empty();
  };
  EXPECT_TRUE(found("instant_query", ""));
  EXPECT_TRUE(found("instant_query", R"(,"typos":false,"spacing":false)"));
  EXPECT_FALSE(found("instant_query", R"(,"optional_between":[])"));
  EXPECT_FALSE(found("instant_query", R"(,"optional_between":["or"])"));
  // It comes with corrections.
  EXPECT_FALSE(found("simple_query", ""));
  EXPECT_FALSE(found("simple_query", R"(,"spacing":true)"));
  EXPECT_TRUE(found("simple_query", R"(,"typos":true)"));
  EXPECT_TRUE(found("simple_query", R"(,"fields":["body_un",{"field":"title_un","typos":true}])"));
  EXPECT_FALSE(found("simple_query", R"(,"typos":true,"optional_between":[])"));
}

// Where a word is very frequent, a text is worth more without it, as it is shorter then.
TEST_F(InstantQueryTest, titleWithTheOptionalWordIsFirst) {
  helper.clear();
  std::vector<Doc> docs{flatdoc("id", "1", "title_un", "tales: romeo & juliet"), flatdoc("id", "2", "title_un", "tales of romeo & juliet"),
                        flatdoc("id", "3", "title_un", "tales of romeo and juliet")};
  for (int i = 4; i < 30; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_un",
                           "a history of salt and pepper in all the cold countries of the north and what people there have made of them"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  for (auto proximity : {"true", "false"}) {
    SCOPED_TRACE(proximity);
    auto ranked = [&](std::string_view q, std::string_view more = "") {
      auto found = scores(type(q, std::format(R"(,"proximity":{},"optional_between":["and","of"]{})", proximity, more)));
      EXPECT_EQ(3, found.size());
      return found["3"] > found["2"] && found["2"] > found["1"];
    };
    EXPECT_TRUE(ranked("tales of romeo and juliet"));
    // What has everything that a document lacking a word has is still the better one.
    EXPECT_TRUE(ranked("tales of romeo and juliet theatre", R"(,"relax":{"missing_below":"always"},"factors":{"missing":1})"));
  }
}

// Without corrections a text that has no listed word is searched as if there were no list.
TEST_F(InstantQueryTest, optionalWordsLeaveOtherTextsAlone) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "romeo & juliet", "body_un", "a play and a film", "name_s", "nurse"),
                               flatdoc("id", "2", "title_un", "juliet meets romeo", "body_un", "wi-fi"),
                               flatdoc("id", "3", "title_un", "romeo romeo", "body_un", "juliet and wi fi")}, UpdateMessage::COMMIT).success);
  std::string request;
  auto search = [&](std::string_view q, std::string_view list) {
    request = std::format(R"({{"simple_query":{{"q":"{}","fields":["title_un^2","body_un","name_s"]{}}}}})", q, list);
    return scores(run(request));
  };
  auto looksUpTogether = [&] {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{}}})", request), req->rawRequest(), req->mr);
    auto notes = helper.getSearchEngine().explain(req->rawRequest(), {}).notes;
    return std::ranges::any_of(notes, [](const auto& note) { return note.starts_with("simple_query words:"); });
  };
  for (auto fields : {R"()", R"(,"fields":["title_un^2","body_un"])"}) {
    for (auto settings : {R"()", R"(,"operator":"and")", R"(,"min_match":2)", R"(,"proximity":true)", R"(,"proximity":true,"operator":"and")",
                          R"(,"proximity":true,"min_match":2)"}) {
      SCOPED_TRACE(std::format("{} {}", fields, settings));
      const std::string plain = std::format("{}{}", settings, fields), list = plain + R"(,"optional_between":["and"])";
      for (auto q : {"romeo juliet", "romeo romeo juliet", "nurse romeo juliet", "romeo wi-fi juliet", "and juliet romeo", "romeo (and | meets) juliet"}) {
        auto expected = search(q, plain);
        const bool together = looksUpTogether();
        EXPECT_EQ(expected, search(q, list)) << q;
        EXPECT_EQ(together, looksUpTogether()) << q;
      }
      // For one word of several the neighbors say as much, unless closeness counts.
      search("romeo and juliet", list);
      const std::string_view set = settings;
      EXPECT_EQ(set.contains("operator") || (set.contains("proximity") && !set.contains("min_match")), looksUpTogether());
    }
  }
}

// A field that drops the word has none to leave out.
TEST_F(InstantQueryTest, optionalWordBesideAStopWordField) {
  helper.clear();
  SchemaBuilder schema;
  std::string error;
  ASSERT_TRUE(api::read_json(schema.field("stopped"), R"({"type":"text","analyzer":{"tokenizer":"unicode_word",
      "filters":["lowercase",{"name":"stop","params":{"words":["and"]}}]}})", schema.mr(), &error)) << error;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "stopped", "romeo & juliet"), flatdoc("id", "2", "title_un", "romeo & juliet"),
                               flatdoc("id", "3", "stopped", "romeo and juliet", "title_un", "and"),
                               flatdoc("id", "4", "stopped", "romeo", "title_un", "juliet")}, UpdateMessage::COMMIT).success);
  auto request = [&](std::string_view fields) {
    return std::format(R"({{"instant_query":{{"q":"romeo and juliet","fields":[{}],"relax":false,"optional_between":["and","&"]}}}})", fields);
  };
  auto found = [&](std::string_view fields) {
    std::string out;
    for (const auto& [id, score] : scores(run(request(fields)))) out += id;
    return out;
  };
  EXPECT_EQ("13", found(R"("stopped")"));  // there it is no word that has to be found
  EXPECT_EQ("2", found(R"("title_un")"));
  EXPECT_EQ("23", found(R"("stopped","title_un")"));

  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(std::format(R"({{"query":{}}})", request(R"("stopped","title_un")")), req->rawRequest(), req->mr);
  std::string notes;
  for (const auto& note : helper.getSearchEngine().explain(req->rawRequest(), {}).notes) if (note.contains("optional_between")) notes += note + "\n";
  EXPECT_EQ("instant_query optional_between 'and' is no word in 'stopped' and has no effect there\n"
            "instant_query optional_between '&' is no word in 'stopped' and has no effect there\n"
            "instant_query optional_between '&' is no word in 'title_un' and has no effect there\n", notes);
}

TEST_F(InstantQueryTest, correctionsAtTheCaret) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "blade"),
                             flatdoc("id", "2", "title_un", "bladerunner"),
                             flatdoc("id", "3", "title_un", "blade runner")}, UpdateMessage::COMMIT).success);
  auto found = [&](std::string_view text, std::string_view mode) {
    return scores(type(text, std::format(R"(,"prefix":{{"typos":{}}},"relax":false)", mode), true));
  };
  auto all = found("bladr", "true");
  EXPECT_TRUE(all.contains("1"));
  EXPECT_TRUE(all.contains("2"));
  auto whole = found("bladr", R"("whole")");
  EXPECT_TRUE(whole.contains("1"));
  EXPECT_FALSE(whole.contains("2"));
  EXPECT_TRUE(found("bladr", "false").empty());
  EXPECT_TRUE(found("bladr ", "false").contains("1"));
  EXPECT_TRUE(found("blad", "false").contains("2"));
  EXPECT_TRUE(found("bladeru", "false").contains("2"));
  EXPECT_TRUE(found("bladerunner ", "false").contains("3"));

  // It is the word being typed in a field that does not complete it, too.
  auto finished = [&](std::string_view text, bool corrects) {
    return scores(run(std::format(R"({{"instant_query":{{"fields":[{{"field":"title_un","prefix":false}},"body_un"],
        "prefix":{{"typos":{}}},"typos":{{"no_edit_words":["runer"]}},"relax":false}}}})", corrects), text, true));
  };
  EXPECT_TRUE(finished("blaed", true).contains("1"));
  EXPECT_TRUE(finished("blaed", false).empty());
  EXPECT_TRUE(finished("blaed ", false).contains("1"));

  auto badField = run(R"({"instant_query":{"fields":[{"field":"title_un","prefix":{"typos":"whole"}}]}})");
  EXPECT_FALSE(badField->ok());
  EXPECT_TRUE(badField->errorMsg().contains("Set 'prefix.typos' on instant_query"));
}

TEST_F(InstantQueryTest, completionFollowsTheCaret) {
  auto found = [&](std::string_view q, std::string_view settings = "") {
    return scores(run(std::format(R"({{"instant_query":{{"fields":["title_un"],"typos":false{}}}}})", settings),
                      q, true));
  };
  EXPECT_TRUE(found("blad").contains("1"));
  EXPECT_TRUE(found("blad", R"(,"caret":99)").contains("1"));
  EXPECT_TRUE(found("blad ").empty());
  EXPECT_TRUE(found("blad", R"(,"prefix":false,"caret":4)").empty());
  EXPECT_TRUE(found("blad runner", R"(,"caret":2)").contains("1"));
  EXPECT_TRUE(found("blad runner", R"(,"caret":5)").empty());
  EXPECT_TRUE(scores(run(R"({"instant_query":{"fields":["title_un"],"typos":[4]}})", "ruen", true)).contains("1"));
  EXPECT_TRUE(scores(run(R"({"instant_query":{"fields":["title_un"]}})", "ruen", true)).empty());
  helper.indexAll({flatdoc("id", "4", "title_un", "caf\xc3\xa9s runner")}, UpdateMessage::COMMIT);
  EXPECT_TRUE(found("caf\xc3\xa9 runner", R"(,"caret":4)").contains("4"));
  EXPECT_TRUE(found("caf\xc3\xa9 runner", R"(,"caret":5)").empty());
}

TEST_F(InstantQueryTest, completionCanBeDisabledPerField) {
  helper.indexAll({flatdoc("id", "4", "title_un", "blad", "tag_s", "AB-123"),
                   flatdoc("id", "5", "body_un", "bladed", "tag_s", "AB-12")}, UpdateMessage::COMMIT);
  auto found = [&](std::string_view q, std::string_view fields) {
    return scores(run(std::format(R"({{"instant_query":{{"fields":{},"typos":false}}}})", fields), q, true));
  };
  EXPECT_EQ(3u, found("blad", R"(["title_un"])").size());
  auto hits = found("blad", R"([{"field":"title_un","prefix":false},"body_un"])");
  EXPECT_FALSE(hits.contains("1"));
  EXPECT_TRUE(hits.contains("3"));
  EXPECT_TRUE(hits.contains("4"));
  EXPECT_TRUE(hits.contains("5"));
  EXPECT_EQ(2u, found("AB-12", R"(["tag_s"])").size());
  EXPECT_EQ(1u, found("AB-12", R"([{"field":"tag_s","prefix":false}])").size());

  helper.indexAll({flatdoc("id", "6", "title_un", "ruen"), flatdoc("id", "7", "body_un", "runner")},
                  UpdateMessage::COMMIT);
  auto first = scores(run(R"({"instant_query":{"fields":[{"field":"title_un","prefix":false},"body_un"],
                              "typos":[4],"relax":false}})", "ruen", true));
  EXPECT_TRUE(first.contains("6"));
  EXPECT_FALSE(first.contains("7"));  // The literal in title counts even without completion.

  ASSERT_TRUE(helper.indexAll({flatdoc("id", "8", "title_un", "blxding"),
                               flatdoc("id", "9", "body_un", "blxding")}, UpdateMessage::COMMIT).success);
  auto repaired = scores(run(R"({"instant_query":{"fields":[{"field":"title_un","prefix":false},"body_un"],
                                 "typos":[4,7],"proximity":false}})", "blad", true));
  EXPECT_TRUE(repaired.contains("1"));  // Blade is a whole-word correction in title.
  EXPECT_FALSE(repaired.contains("8"));
  EXPECT_TRUE(repaired.contains("9"));
}

TEST_F(InstantQueryTest, anUnfinishedWordCanSplitOrJoin) {
  helper.indexAll({flatdoc("id", "4", "title_un", "blade red runners"),
                   flatdoc("id", "5", "title_un", "blade runners"),
                   flatdoc("id", "6", "title_un", "bladerust")}, UpdateMessage::COMMIT);
  auto found = [&](std::string_view q, std::string_view settings = "") {
    return scores(run(std::format(R"({{"instant_query":{{"fields":["title_un","body_un"],"typos":[100]{}}}}})", settings),
                      q, true));
  };
  const auto early = found("bladeru", R"(,"relax":false)");
  EXPECT_EQ(1u, early.size());
  EXPECT_TRUE(early.contains("6"));
  const auto late = found("bladeru");
  EXPECT_EQ(3u, late.size());
  EXPECT_TRUE(late.contains("1"));
  EXPECT_TRUE(late.contains("5"));
  EXPECT_TRUE(late.contains("6"));
  const auto both = found("bladerunner", R"(,"relax":false)");
  EXPECT_TRUE(both.contains("1"));
  EXPECT_TRUE(both.contains("5"));
  EXPECT_FALSE(found("blader", R"(,"relax":false)").contains("1"));
  EXPECT_TRUE(found("wi f").contains("1"));

  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "Blade Runner"),
                              flatdoc("id", "2", "title_un", "Blade: Trinity"),
                              flatdoc("id", "3", "title_un", "Blade Runner 2049")}, UpdateMessage::COMMIT).success);
  constexpr auto first = R"(,"relax":false,"proximity":false)";
  auto repaired = scores(type("bladeru", first, true));
  ASSERT_EQ(3u, repaired.size());
  EXPECT_GT(repaired.at("1"), repaired.at("2"));
  EXPECT_GT(repaired.at("3"), repaired.at("2"));
  EXPECT_EQ(scores(type("blade ", first)), scores(type("bladeru ", first, true)));
}

// What begins words of more than a few documents is not the beginning of two, but can be two as it is.
TEST_F(InstantQueryTest, beginningsOfKnownWordsAreNotSplit) {
  for (int known : {10, 11}) {
    helper.clear();
    std::vector<Doc> docs;
    for (int i = 0; i < 45; i++) {
      docs.push_back(flatdoc("id", std::to_string(i), "title_un", i < 6 ? "hasan" : i < known ? "hasanlu" : i < 24 ? "has ant" : i < 40 ? "has an" : "other"));
    }
    docs.push_back(flatdoc("id", "gone", "title_un", "hasani"));
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 3).success);
    helper.deleteByIds({"gone"}, UpdateMessage::COMMIT);
    EXPECT_EQ(known == 10 ? 40 : known + 16, scores(type("hasan", R"(,"relax":{"typos_below":100,"max_missing":0})", true)).size()) << known;
    EXPECT_EQ(6 + 16, scores(type("hasan ", R"(,"relax":{"typos_below":100,"max_missing":0})")).size()) << known;
  }
}

// Two very common halves hold back the split of a known word only once it is finished.
TEST_F(InstantQueryTest, commonHalvesCountOnceFinished) {
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < 1001; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_un",
                           i < 500 ? "as an as trend the hunger" : "as an as trust the hunger"));
  }
  docs.push_back(flatdoc("id", "one", "title_un", "asan astronomy"));
  docs.push_back(flatdoc("id", "two", "title_un", "asan astrology"));
  docs.push_back(flatdoc("id", "completion", "title_un", "asanlu"));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  constexpr auto steps = R"(,"relax":{"typos_below":"always","max_missing":0},"proximity":false)";
  auto atCaret = scores(type("asan", steps, true));
  auto finished = scores(type("asan ", steps, true));
  EXPECT_EQ(1004u, atCaret.size());
  EXPECT_EQ(2u, finished.size());
  for (auto id : {"one", "two"}) {
    EXPECT_TRUE(atCaret.contains(id));
    EXPECT_TRUE(finished.contains(id));
  }
  EXPECT_TRUE(atCaret.contains("completion"));
  EXPECT_EQ(1003u, scores(type("astr", steps, true)).size());
  EXPECT_TRUE(scores(type("thehunge", steps, true)).contains("0"));
}

TEST_F(InstantQueryTest, correctionLimitUsesIndexedCounts) {
  helper.clear();
  std::vector<std::string> terms;
  for (size_t at = 0; at < 4; ++at) for (char c = 'a'; c <= 'z'; ++c) {
    std::string term = "abcd";
    if (term[at] == c) continue;
    term[at] = c;
    terms.push_back(std::move(term));
  }
  std::ranges::sort(terms);
  std::vector<Doc> docs;
  for (size_t i = 0; i < 65; ++i) docs.push_back(flatdoc("id", std::to_string(i), "title_un", terms[i]));
  docs.push_back(flatdoc("id", "deleted", "title_un", terms[64]));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("deleted", UpdateMessage::COMMIT).success);
  const auto hits = scores(type("abcd ", R"(,"relax":false)", true));
  EXPECT_EQ(64u, hits.size());
  EXPECT_FALSE(hits.contains("63"));
  EXPECT_TRUE(hits.contains("64"));
}

TEST_F(InstantQueryTest, eitherWordMayBeMissing) {
  helper.clear();
  helper.indexAll({flatdoc("id", "1", "title_un", "King Ralph"),
                   flatdoc("id", "2", "title_un", "Ralph Breaks the Internet"),
                   flatdoc("id", "3", "title_un", "Point Break"),
                   flatdoc("id", "4", "title_un", "Star Trek"),
                   flatdoc("id", "5", "title_un", "The Help"),
                   flatdoc("id", "6", "title_un", "Pure Pwnage: Teh Movie"),
                   flatdoc("id", "7", "title_un", "The Pebble and the Penguin"),
                   flatdoc("id", "8", "title_un", "Atlas"),
                   flatdoc("id", "9", "title_un", "Dune Messiah Paperback"),
                   flatdoc("id", "0", "title_un", "Paperback")}, UpdateMessage::COMMIT);
  auto rank = [](const LocalReqHandle& req) {
    std::string order;
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    if (req->ok()) {
      for (const auto& doc : req->getDocs()) order += std::get<std::string>(*find(doc, "id"));
    }
    return order;
  };
  auto found = [&](std::string_view q, std::string_view settings = R"(,"relax":true)") {
    auto order = rank(type(q, settings, true));
    std::ranges::sort(order);
    return order;
  };

  EXPECT_EQ("5", found("rhe help"));
  EXPECT_EQ("", found("rhe"));
  EXPECT_EQ("67", found("teh pebbl"));
  auto ralph = rank(type("ralph brek", R"(,"relax":true)", true));
  ASSERT_EQ(4u, ralph.size());
  std::ranges::sort(ralph.begin(), ralph.begin() + 2);
  EXPECT_EQ("34", ralph.substr(0, 2));  // Free whole corrections of absent "brek".
  std::ranges::sort(ralph);
  EXPECT_EQ("1234", ralph);
  EXPECT_EQ("12", found("+ralph brek"));
  EXPECT_EQ("34", found("ralph +brek"));
  EXPECT_EQ("", found("+rhe help"));
  EXPECT_EQ("9", found(R"("dune messiah" hardcover pap)"));

  EXPECT_EQ("", found("rhe atlas help", R"(,"relax":{"max_missing":1})"));
  EXPECT_EQ("58", found("rhe atlas help", R"(,"relax":{"max_missing":2})"));
  EXPECT_EQ("1", found("king brek ralph", R"(,"caret":9,"relax":{"max_missing":1})"));
  EXPECT_EQ("1234", found("king brek ralph", R"(,"caret":9,"relax":{"max_missing":2})"));
}

TEST_F(InstantQueryTest, firstStepStaysAheadOfOmissions) {
  helper.clear();
  helper.indexAll({flatdoc("id", "1", "title_un", "Blade Runner"),
                   flatdoc("id", "2", "title_un", "Blade Runner 2049"),
                   flatdoc("id", "3", "title_un", "Blade Trinity"),
                   flatdoc("id", "4", "title_un", "The Running Man")}, UpdateMessage::COMMIT);
  auto first = scores(type("blade runn", R"(,"relax":false)", true));
  ASSERT_EQ(2u, first.size());
  EXPECT_TRUE(first.contains("1"));
  EXPECT_TRUE(first.contains("2"));
  auto relaxed = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"instant_query":{"q":"blade runn","fields":["title_un"],"relax":true}},
                        "count_limit":-1,"fields":["id"]})", relaxed->rawRequest(), relaxed->mr);
  relaxed->collection("main").execute();
  ASSERT_OK(relaxed);
  ASSERT_EQ(4u, relaxed->docList()->row_count);
  EXPECT_EQ(2, relaxed->docList()->found_complete);
  std::string order;
  for (const auto& doc : relaxed->getDocs()) order += std::get<std::string>(*find(doc, "id"));
  std::ranges::sort(order.begin(), order.begin() + 2);
  EXPECT_EQ("12", order.substr(0, 2));
  std::ranges::sort(order.begin() + 2, order.end());
  EXPECT_EQ("34", order.substr(2));
}

TEST_F(InstantQueryTest, aTypedBeginningCanAlsoCorrectAsAWholeWord) {
  helper.clear();
  helper.indexAll({flatdoc("id", "1", "title_un", "Himeko"),
                   flatdoc("id", "2", "title_un", "Home")}, UpdateMessage::COMMIT);
  auto first = scores(type("hime", R"(,"relax":false)", true));
  ASSERT_EQ(1u, first.size());
  EXPECT_TRUE(first.contains("1"));
  EXPECT_EQ(first, scores(type("hime", R"(,"relax":true)", true)));
  auto corrected = scores(type("hime", R"(,"relax":true,"typos":[4])", true));
  ASSERT_EQ(2u, corrected.size());
  EXPECT_EQ(first.at("1"), corrected.at("1"));
  EXPECT_GT(corrected.at("1"), corrected.at("2"));

  helper.indexAll({flatdoc("id", "3", "title_un", "Hime")}, UpdateMessage::COMMIT);
  auto exact = scores(type("hime", R"(,"relax":true)", true));
  ASSERT_EQ(2u, exact.size());
  EXPECT_FALSE(exact.contains("2"));

  const struct {
    std::string_view typed, whole, beginning;
    int beginningCopies;
    float finishedRatio;
  } absent[] = {
      {"beacst", "beast", "beastly", 2, 0.0f},
      {"elephnat", "elephant", "elephants", 1, 0.25f},
  };
  constexpr std::string_view firstStep = R"(,"relax":false,"proximity":false)";
  for (const auto& c : absent) {
    SCOPED_TRACE(c.typed);
    helper.clear();
    std::vector<Doc> docs{flatdoc("id", "0", "title_un", std::string(c.whole))};
    for (int i = 0; i < c.beginningCopies; ++i) {
      docs.push_back(flatdoc("id", std::to_string(i + 1), "title_un", std::string(c.beginning)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto caret = scores(type(c.typed, firstStep, true));
    auto literal = scores(type(std::format("{} ", c.beginning), R"(,"typos":false,"proximity":false)", true));
    ASSERT_EQ(docs.size(), caret.size());
    EXPECT_FLOAT_EQ(literal.at("1"), caret.at("1"));
    EXPECT_FLOAT_EQ(1.1f * caret.at("1"), caret.at("0"));
    auto finished = scores(type(std::format("{} ", c.typed), firstStep, true));
    ASSERT_EQ(c.finishedRatio > 0.0f ? 2u : 1u, finished.size());
    if (c.finishedRatio > 0.0f) {
      EXPECT_FLOAT_EQ(c.finishedRatio * finished.at("0"), finished.at("1"));
    }
    EXPECT_EQ(caret, scores(type(c.typed, R"(,"relax":{"typos_below":10,"missing_below":10,"max_missing":0},"proximity":false)", true)));
  }
}

TEST_F(InstantQueryTest, relaxationGatesAreIndependent) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "blade runner"),
                             flatdoc("id", "2", "title_un", "blaze runner"),
                             flatdoc("id", "3", "title_un", "blade"),
                             flatdoc("id", "4", "title_un", "runner"),
                             flatdoc("id", "5", "title_un", "bladerunner")}, UpdateMessage::COMMIT).success);
  auto finished = [&](std::string_view q, std::string_view relax) {
    return ids(q, std::format(R"(,"relax":{},"spacing":false)", relax));
  };
  EXPECT_EQ("12", finished("blade runner ", R"({"typos_below":2,"missing_below":1})"));
  auto missingOnly = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"instant_query":{"q":"blade runner ","fields":["title_un"],"spacing":false,
      "relax":{"typos_below":1,"missing_below":2}}},"count_limit":-1,"fields":["id"]})",
      missingOnly->rawRequest(), missingOnly->mr);
  missingOnly->execute();
  ASSERT_OK(missingOnly);
  EXPECT_EQ(4, missingOnly->getMatchCount());
  EXPECT_EQ(1, missingOnly->docList()->found_complete);
  EXPECT_EQ("13", finished("blade runner ", R"({"typos_below":0,"missing_below":"always","drop":"last"})"));
  EXPECT_EQ("124", finished("blade runner ", R"({"typos_below":0,"missing_below":"always","drop":"first"})"));
  EXPECT_EQ("1234", finished("blade runner ", R"({"typos_below":"always","missing_below":"always"})"));
  EXPECT_EQ("1", finished("blaed runner ", R"({"typos_below":0,"missing_below":0})"));
  EXPECT_EQ("1", finished("blade runner blue ", R"({"typos_below":0,"missing_below":1})"));
  EXPECT_EQ("1234", finished("blade runner blue ", R"({"typos_below":0,"missing_below":2})"));
  EXPECT_EQ("13", finished("blade runner blue ", R"({"typos_below":0,"missing_below":"always","drop":"last"})"));

  auto begun = [&](std::string_view relax) {
    return scores(type("bladeru", std::format(R"(,"typos":false,"relax":{})", relax), true));
  };
  EXPECT_FALSE(begun(R"({"typos_below":0,"max_missing":0})").contains("1"));
  EXPECT_TRUE(begun(R"({"typos_below":"always","max_missing":0})").contains("1"));
  EXPECT_TRUE(begun(R"({"typos_below":20,"max_missing":0})").contains("1"));

  // The step for the split changes no letters, also where the fields differ.
  helper.indexAll({flatdoc("id", "6", "body_un", "blade runner")}, UpdateMessage::COMMIT);
  auto differing = [&](std::string_view q, std::string_view below) {
    std::string hits;
    for (const auto& [id, score] : scores(run(std::format(R"({{"instant_query":{{"typos":false,
        "fields":[{{"field":"title_un","spacing":false}},"body_un"],"relax":{{"typos_below":{},"max_missing":0}}}}}})", below), q, true))) {
      hits += id;
    }
    return hits;
  };
  EXPECT_EQ("5", differing("bladeru", "0"));
  for (auto below : {"20", R"("always")"}) {
    EXPECT_EQ("56", differing("bladeru", below)) << below;
    EXPECT_EQ("", differing("bladr", below)) << below;
  }
}

TEST_F(InstantQueryTest, valueOnlyListsKeepTheirLoweringWhenNoSynonymApplies) {
  helper.clear();
  constexpr const char* words[]{"red", "blue", "green", "yellow"};
  std::vector<Doc> docs;
  for (int i = 0; i < 48; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "sku_ss", vecs(words[rng() % 4], words[rng() % 4])));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef schema;
  ASSERT_TRUE(api::read_json(schema, R"({"synonyms":{"unused":[["hp","hewlett"]],"hasRed":[["red","ruby"]]}})", arena));
  helper.collection().updateSchema(schema, api::SchemaRequest::Mode::SET);
  for (int i = 0; i < 24; ++i) {
    bool enabled = i % 2 == 0;
    bool idField = i >= 4 && i % 5 == 0;
    std::string text = i < 4 ? "red blue" : std::format("{} {}", words[rng() % 4], words[rng() % 4]);
    if (idField) text = std::format("{} {}", rng() % 48, rng() % 48);
    if (i % 3 == 2) text += ' ';
    auto search = [&](std::string_view synonyms) {
      return run(std::format(R"({{"instant_query":{{"fields":[{{"field":"{}","synonyms":{}}}],
        "operator":"{}","prefix":{},"relax":{}{}}}}})", idField ? "id" : "sku_ss", enabled,
        i % 4 == 3 ? "or" : "and", i % 3 != 0, i % 4 < 2 ? "false" : R"({"typos_below":99,"max_missing":1})",
        synonyms), text, true);
    };
    auto baseline = search("");
    ASSERT_OK(baseline);
    for (auto settings : {R"(,"synonyms":[])", enabled ? R"(,"synonyms":["unused"])" : R"(,"synonyms":["hasRed"])"}) {
      SCOPED_TRACE(::testing::Message() << text << " " << i << " " << settings);
      auto actual = search(settings);
      ASSERT_OK(actual);
      EXPECT_EQ(ranked(*baseline), ranked(*actual));
      EXPECT_EQ(baseline->getMatchCount(), actual->getMatchCount());
      auto* a = static_cast<RootOp::Calc*>(baseline->rootCalc.get());
      auto* b = static_cast<RootOp::Calc*>(actual->rootCalc.get());
      for (; a && b; a = static_cast<RootOp::Calc*>(a->earlier.get()), b = static_cast<RootOp::Calc*>(b->earlier.get())) {
        auto* left = static_cast<TopDocsReq*>(a->getOp().subOps.at("q"));
        auto* right = static_cast<TopDocsReq*>(b->getOp().subOps.at("q"));
        EXPECT_EQ(left->requirements.countLimit, right->requirements.countLimit);
        ASSERT_TRUE(left->resultQuery && right->resultQuery);
        EXPECT_TRUE(left->resultQuery->equals(*right->resultQuery));
      }
      EXPECT_EQ(a == nullptr, b == nullptr);
    }
  }
}

// "always" is there without a run that counts, and finds what waiting for any count finds.
TEST_F(InstantQueryTest, alwaysWaitsForNoCount) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "blade runner"),
                             flatdoc("id", "2", "title_un", "blaze runner"),
                             flatdoc("id", "3", "title_un", "blade"),
                             flatdoc("id", "4", "title_un", "runner"),
                             flatdoc("id", "5", "title_un", "bladerunner")}, UpdateMessage::COMMIT).success);
  auto stepsOf = [](const LocalReq& req) {
    std::vector<const TopDocsReq*> out;
    for (auto* root = static_cast<RootOp::Calc*>(req.rootCalc.get()); root; root = static_cast<RootOp::Calc*>(root->earlier.get())) {
      out.push_back(static_cast<TopDocsReq*>(root->getOp().subOps.at("q")));
    }
    return out;
  };
  auto search = [&](std::string_view q, std::string_view relax, std::string_view settings = "", int limit = -1) {
    auto req = run(std::format(R"({{"instant_query":{{"fields":["title_un","body_un"],"relax":{}{}}}}})", relax, settings), q, true, limit);
    EXPECT_OK(req);
    return req;
  };
  struct Case { std::string_view q, always; size_t runs; std::string_view counted; size_t countedRuns; std::string_view settings = ""; };
  for (const auto& c : {
           Case{"blade runner ", R"({"typos_below":"always","max_missing":0})", 1, R"({"typos_below":9,"max_missing":0})", 2},
           Case{"bladeru", R"({"typos_below":"always"})", 1, R"({"typos_below":9})", 2, R"(,"typos":false)"},
           Case{"blade runner blue ", R"({"typos_below":0,"missing_below":"always"})", 2, R"({"typos_below":0,"missing_below":9})", 3},
           Case{"blade runner blue ", R"({"typos_below":9,"missing_below":"always"})", 2, R"({"typos_below":9,"missing_below":9})", 3},
           Case{"blade runner blue ", R"({"missing_below":"always","max_missing":1})", 2, R"({"max_missing":1})", 2},
           Case{"blade runner blue ", R"({"typos_below":"always","missing_below":"always"})", 2,
                R"({"typos_below":"always","missing_below":9})", 3}}) {
    SCOPED_TRACE(std::format("{} {}", c.q, c.always));
    auto always = search(c.q, c.always, c.settings), counted = search(c.q, c.counted, c.settings);
    EXPECT_EQ(c.runs, stepsOf(*always).size());
    EXPECT_EQ(c.countedRuns, stepsOf(*counted).size());
    auto hits = scores(std::move(always));
    EXPECT_FALSE(hits.empty());
    EXPECT_EQ(scores(std::move(counted)), hits);
  }

  // The corrected hits count as first results, and stand ahead of those that lack a word.
  auto ordered = [&](std::string_view relax) {
    std::string hits;
    for (const auto& doc : search("blade runner ", relax, R"(,"spacing":false,"factors":{"typos":0.01,"missing":1})")->getDocs()) {
      hits += std::get<std::string>(*find(doc, "id"));
    }
    return hits;
  };
  EXPECT_EQ("12", ordered(R"({"typos_below":"always","missing_below":2})"));
  EXPECT_EQ(4u, ordered(R"({"typos_below":9,"missing_below":2})").size());
  EXPECT_TRUE(ordered(R"({"typos_below":"always","missing_below":3})").starts_with("12"));
  EXPECT_TRUE(ordered(R"({"typos_below":9,"missing_below":3})").ends_with("2"));

  // Without a page only a threshold needs a count.
  for (auto [below, limit] : {std::pair(R"("always")", 0), std::pair("9", -1)}) {
    auto req = search("blade runner ", std::format(R"({{"typos_below":0,"missing_below":{}}})", below), "", 0);
    auto steps = stepsOf(*req);
    ASSERT_EQ(2u, steps.size()) << below;
    EXPECT_EQ(limit, steps.back()->requirements.countLimit) << below;
  }

  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"instant_query":{"q":"blade runner ","fields":["title_un"],
      "relax":{"typos_below":5,"missing_below":"always"}}}})", req->rawRequest(), req->mr);
  auto notes = helper.getSearchEngine().explain(req->collection("main").rawRequest(), {}).notes;
  EXPECT_TRUE(std::ranges::any_of(notes, [](const auto& note) {
    return note.ends_with(": step 0 of the query; the next one runs for fewer than 5 documents (typos_below), always (missing_below)");
  }));
}

TEST_F(InstantQueryTest, proximityRanksHitsThatLackWords) {
  helper.clear();
  SchemaBuilder schema;
  auto& title = schema.field("title_name");
  title.parent = "_name";
  title.endpos = true;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_name", "blade runner"),
                             flatdoc("id", "2", "title_name", "blade quite far from runner"),
                             flatdoc("id", "3", "title_name", "blade runner movie"),
                             flatdoc("id", "4", "title_name", "toy us"),
                             flatdoc("id", "5", "title_name", "toy quite far from us"),
                             flatdoc("id", "6", "title_name", "evan"),
                             flatdoc("id", "7", "title_name", "evan mcgregor"),
                             flatdoc("id", "8", "title_name", "blade theatre")}, UpdateMessage::COMMIT).success);
  auto search = [&](std::string_view q, std::string_view proximity, std::string_view drop = "any") {
    return scores(run(std::format(R"({{"instant_query":{{"fields":["title_name"],"typos":false,
        "spacing":false,"proximity":{},"relax":{{"missing_below":"always","drop":"{}"}}}}}})", proximity, drop), q, true));
  };
  constexpr auto enabled = "true";
  constexpr auto disabled = R"({"missing":false})";
  auto on = search("blade runner movie ", enabled);
  auto off = search("blade runner movie ", disabled);
  ASSERT_EQ(on.size(), off.size());
  EXPECT_GT(on.at("1"), on.at("2"));
  EXPECT_GT(on.at("1"), off.at("1"));
  EXPECT_EQ(on.at("3"), off.at("3"));
  EXPECT_EQ(off.at("1"), search("blade runner movie ", "false").at("1"));
  EXPECT_EQ(on.at("1"), 0.1f * search("blade runner ", enabled).at("1"));
  EXPECT_EQ(on.at("1"), search("blade runner movie ", enabled, "last").at("1"));
  EXPECT_FALSE(search("blade runner movie ", enabled, "first").contains("1"));
  EXPECT_EQ(on.at("1"), search("movie blade runner ", enabled, "first").at("1"));
  auto toys = search("toy r us ", enabled);
  EXPECT_GT(toys.at("4"), toys.at("5"));
  EXPECT_EQ(toys.at("4"), 0.1f * search("toy us ", enabled).at("4"));
  EXPECT_EQ(search("evan mcgregor ", enabled), search("evan mcgregor ", disabled));
  EXPECT_EQ(search("blade movie t", enabled).at("8"), search("blade movie t", disabled).at("8"));
  EXPECT_GT(search("blade runner t", enabled).at("1"), search("blade runner t", disabled).at("1"));
}

TEST_F(InstantQueryTest, shortenedProximityShares) {
  helper.clear();
  SchemaBuilder schema;
  std::string error;
  constexpr auto stopped = R"({"type":"text","endpos":true,"analyzer":{"tokenizer":"unicode_word",
      "filters":[{"name":"stop","params":{"words":["the"]}}]}})";
  ASSERT_TRUE(api::read_json(schema.field("title_stop"), stopped, schema.mr(), &error)) << error;
  ASSERT_TRUE(api::read_json(schema.field("title_wide"), R"({"type":"text","endpos":true,
      "analyzer":{"tokenizer":"whitespace"}})", schema.mr(), &error)) << error;
  ASSERT_TRUE(api::read_json(schema.field("body_keep"), R"({"type":"text","analyzer":{"tokenizer":"unicode_word"}})",
                             schema.mr(), &error)) << error;
  ASSERT_TRUE(api::read_json(schema.field("title_unicode"), R"({"type":"text","endpos":true,
      "analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]}})", schema.mr(), &error)) << error;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "pair", "title_stop", "blade runner", "title_wide", "blade runner"),
      flatdoc("id", "leading_stop", "title_stop", "the blade runner"),
      flatdoc("id", "middle_stop", "title_stop", "blade the runner"),
      flatdoc("id", "vocabulary", "body_keep", "the wi fi"),
      flatdoc("id", "begun", "title_wide", "blade theatre"),
      flatdoc("id", "no_beginning", "title_wide", "blade movie"),
      flatdoc("id", "joined", "title_wide", "bladerunner"),
      flatdoc("id", "wide", "title_wide", "blade wi-fi runner"),
      flatdoc("id", "initials_start", "title_unicode", "NYSE Chicago"),
      flatdoc("id", "initials_whole", "title_unicode", "NYSE"),
      flatdoc("id", "dotted", "title_unicode", "Love.com")
  }, UpdateMessage::COMMIT).success);

  SearchOverridesGuard guard(TypoQuery::checkDropsForTests);
  TypoQuery::checkDropsForTests = true;
  auto check = [&](std::string_view q, std::string_view fields, std::string_view id, float multiplier,
                   bool spacing = false) {
    SCOPED_TRACE(q);
    auto search = [&](bool proximity, int limit = -1) {
      return run(std::format(R"({{"instant_query":{{"fields":[{}],"typos":false,"spacing":{},
          "proximity":{},"relax":{{"missing_below":"always","max_missing":2}}}}}})", fields, spacing, proximity), q, true, limit);
    };
    auto text = scores(search(false));
    auto all = search(true);
    ASSERT_OK(all);
    ASSERT_NE(all->docList(), nullptr);
    ASSERT_GT(all->docList()->row_count, 0);
    std::string first(std::get<api::ColStr>(all->docList()->columns.at("id").kind).v.front());
    auto withBonus = scores(std::move(all));
    std::string hit(id);
    ASSERT_TRUE(text.contains(hit));
    ASSERT_TRUE(withBonus.contains(hit));
    ASSERT_GT(text.at(hit), 0.0f);
    EXPECT_FLOAT_EQ(withBonus.at(hit), multiplier * text.at(hit));
    auto limited = scores(search(true, 1));
    ASSERT_EQ(limited.size(), 1u);
    EXPECT_EQ(limited.begin()->first, first);
    EXPECT_EQ(limited.begin()->second, withBonus.at(first));
  };
  // Whole runs add 1 + 0.25 + 0.25. A one-position discrepancy earns
  // half the average of the two slot prices, or a quarter of their sum.
  check("the blade runner ", R"("title_stop","body_keep")", "leading_stop", 2.5f);
  check("the blade runner ", R"("title_stop","body_keep")", "pair", 2.0f);
  check("blade the runner ", R"("title_stop","body_keep")", "middle_stop", 2.5f);
  check("blade the runner ", R"("title_stop","body_keep")", "pair", 1.25f);
  check("blade (the) runner ", R"("title_stop","body_keep")", "middle_stop", 2.5f);
  check("blade (the) runner ", R"("title_stop","body_keep")", "pair", 1.25f);
  check("blade movie season t", R"("title_wide")", "begun", 1.0f);
  check("blade movie season t", R"("title_wide")", "no_beginning", 2.5f);
  // The joined word is a single literal slot, with only the start and whole shares.
  check("blade runner movie ", R"("title_wide")", "joined", 1.5f, true);
  check("blade movie wi-fi runner ", R"("title_wide","body_keep")", "wide", 2.5f);
  check("blade off-site runner ", R"("title_wide","body_keep")", "pair", 2.5f);
  // Joined initials earn only the 0.25 start share and, on their own, the 0.25 whole share.
  check("n y s e wipro", R"("title_unicode")", "initials_start", 1.25f, true);
  check("n y s e wipro", R"("title_unicode")", "initials_whole", 1.5f, true);
  // The literal dot reading covers two places in one slot and earns both shares.
  check("love.com for", R"("title_unicode")", "dotted", 1.5f, true);
}

TEST_F(InstantQueryTest, requestFactorsPriceTheSameHits) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "blade runner"),
                             flatdoc("id", "2", "title_un", "blaze runner"),
                             flatdoc("id", "3", "title_un", "blade"),
                             flatdoc("id", "4", "title_un", "bladerunner")}, UpdateMessage::COMMIT).success);
  auto priced = [&](std::string_view factors) {
    return scores(type("blade runner ", std::format(
        R"(,"proximity":false,"relax":{{"typos_below":"always","missing_below":"always","max_missing":1}}{})", factors)));
  };
  auto defaults = priced("");
  ASSERT_EQ(4u, defaults.size());
  EXPECT_EQ(defaults, priced(R"(,"factors":{"typos":0.2,"spacing":0.5,"missing":0.1,"whole_word":1.1})"));
  auto doubled = priced(R"(,"factors":{"typos":0.4,"spacing":1,"missing":0.2})");
  ASSERT_EQ(4u, doubled.size());
  EXPECT_EQ(defaults.at("1"), doubled.at("1"));
  for (auto id : {"2", "3", "4"}) EXPECT_EQ(2 * defaults.at(id), doubled.at(id)) << id;

  // Of three words "blade" lacks two.
  auto partial = [&](std::string_view factors) {
    return scores(type("blade runner violet ", std::format(
        R"(,"typos":false,"spacing":false,"proximity":false,"relax":{{"missing_below":"always"}}{})", factors)));
  };
  EXPECT_EQ(partial(""), partial(R"(,"factors":{"missing":0.1})"));
  EXPECT_EQ(4 * partial("").at("3"), partial(R"(,"factors":{"missing":0.2})").at("3"));
  EXPECT_EQ(scores(type("blaed ")), scores(type("blaed ", R"(,"factors":{"typos":0.4})")));

  auto whole = [&](int factor) {
    return scores(type("blade", std::format(R"(,"proximity":false,"relax":false,"factors":{{"whole_word":{}}})", factor),
                       true));
  };
  auto ordinary = whole(1);
  auto raised = whole(512);
  ASSERT_EQ(ordinary.size(), raised.size());
  EXPECT_EQ(512 * ordinary.at("3"), raised.at("3"));
  EXPECT_EQ(ordinary.at("4"), raised.at("4"));

  for (auto [factors, hint] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
           {R"({"typos":0})", R"("typos": false)"}, {R"({"spacing":0})", R"("spacing": false)"},
           {R"({"missing":0})", R"("max_missing": 0)"}, {R"({"missing":2})", "at most 1"},
           {R"({"whole_word":0.5})", "Use 1"}, {R"({"typos":0.8,"spacing":0.4})", "typos (0.8) exceeds factors.spacing (0.4)"},
           {R"({"spacing":0.1})", "typos (0.2, the default) exceeds factors.spacing (0.1)"},
           {R"({"typos":0.6})", "typos (0.6) exceeds factors.spacing (0.5, the default)"}}) {
    auto bad = type("", std::format(R"(,"factors":{})", factors));
    EXPECT_FALSE(bad->ok()) << factors;
    EXPECT_TRUE(bad->errorMsg().contains(hint)) << bad->errorMsg();
  }
  // The order matters where both are on, in the query or in one of its fields.
  auto ordered = [&](std::string_view field, std::string_view settings) {
    return run(std::format(R"({{"instant_query":{{"fields":[{{"field":"title_un"{}}}],"qualifiers":["title_*"]{},
                               "factors":{{"typos":0.8,"spacing":0.4}}}}}})", field, settings), "blade");
  };
  for (auto [field, settings] : {std::pair("", R"(,"typos":false)"), {"", R"(,"spacing":false)"}}) EXPECT_OK(ordered(field, settings)) << settings;
  for (auto [field, settings] : {std::pair("", ""), {R"(,"spacing":true)", R"(,"spacing":false)"},
                                 {R"(,"typos":true)", R"(,"typos":false)"}, {R"(,"spacing":false)", ""}}) {
    auto bad = ordered(field, settings);
    EXPECT_FALSE(bad->ok()) << field << settings;
    EXPECT_TRUE(bad->errorMsg().contains("typos (0.8) exceeds factors.spacing (0.4)")) << bad->errorMsg();
  }
}

TEST_F(InstantQueryTest, splittingAnExistingBeginningCostsSpacing) {
  helper.clear();
  helper.indexAll({flatdoc("id", "1", "title_un", "Dave Made a Maze"),
                   flatdoc("id", "2", "title_un", "Madeas Big Happy Family")}, UpdateMessage::COMMIT);
  auto split = scores(type("madea", R"(,"relax":true)", true));
  auto literal = scores(type("made "));
  ASSERT_EQ(2u, split.size());
  EXPECT_FLOAT_EQ((literal.at("1") * 1.1f) * 0.5f, split.at("1"));
  EXPECT_GT(split.at("2"), split.at("1"));
}

TEST_F(InstantQueryTest, prefixPricesUseReaderTotals) {
  helper.clear();
  CollectionHelper five{"five"};
  CollectionHelper twenty{"twenty"};
  SchemaBuilder schema;
  for (auto name : {"title_name", "title_plain"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::TEXT;
    field.endpos = name == std::string_view("title_name");
    schema.analyzer(field, "whitespace");
  }
  const std::array titles{"amber rock", "amber moss", "amber rocky", "amber rock rock", "cedar moss",
                          "cedar shake", "turquoise quartz", "amber shale", "cedar", "silver shale"};
  auto write = [&](CollectionHelper& to, int segments) {
    to.getIndexWriter()->setMergeFactor(1000);
    schema.set(to.collection());
    int batch = 240 / segments;
    for (int first = 0; first < 240; first += batch) {
      std::vector<Doc> docs;
      for (int i = first; i < first + batch; ++i) {
        auto title = i < 5 ? "rare ray" : titles[(size_t)(i % titles.size())];
        docs.push_back(flatdoc("id", std::to_string(i), "title_name", title, "title_plain", title));
      }
      ASSERT_TRUE(to.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    auto reader = to.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ((size_t)segments, reader->segments().size());
    ASSERT_TRUE(reader->findFrequentWords("title_name"));
    ASSERT_FALSE(reader->findFrequentWords("title_plain"));
  };
  write(helper, 1);
  write(five, 5);
  write(twenty, 20);
  using Row = std::pair<std::string, uint32_t>;
  auto hits = [&](CollectionHelper& from, std::string_view collection, std::string_view field, std::string_view q) {
    auto req = localReq(from.getSearchEngine());
    auto& top = req->collection(collection).topDocs("q").fields({"id"}).getScores().limit(-1);
    std::string error;
    auto json = std::format(R"({{"instant_query":{{"q":"{}","fields":["{}"],"relax":true,"proximity":false}}}})", q, field);
    EXPECT_TRUE(api::read_json(top.rawQuery(), json, top.mr(), &error)) << error;
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::vector<Row> out;
    if (!req->ok()) return out;
    const auto& scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
    for (const auto& doc : req->getDocs()) {
      out.emplace_back(std::get<std::string>(*find(doc, "id")), std::bit_cast<uint32_t>(scores[out.size()]));
    }
    return out;
  };
  for (auto field : {"title_name", "title_plain"}) {
    SCOPED_TRACE(field);
    for (auto q : {"a", "amber r", "sh", "ra", "ambersh", "cedar shake ", "amberrock "}) {
      SCOPED_TRACE(q);
      auto expected = hits(helper, "main", "title_name", q);
      ASSERT_FALSE(expected.empty());
      auto compare = [&](CollectionHelper& from, std::string_view collection) {
        SCOPED_TRACE(collection);
        auto actual = hits(from, collection, field, q);
        EXPECT_TRUE(std::ranges::equal(expected | std::views::take(10), actual | std::views::take(10)));
        std::ranges::sort(actual);
        auto sorted = expected;
        std::ranges::sort(sorted);
        EXPECT_EQ(sorted, actual);
      };
      compare(helper, "main");
      compare(five, "five");
      compare(twenty, "twenty");
    }
  }
}

TEST_F(InstantQueryTest, commonWordsSkipSplittingInEveryStep) {
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < 2003; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i + 10), "title_un", i < 1001 ? "wifi" : "wi fi"));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);
  auto wifi = [&](std::string_view relax) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"wifi ","fields":["title_un"],"relax":{}}}}},
                                      "limit":3000,"get_scores":true,"fields":["id"]}})", relax),
                      req->rawRequest(), req->mr);
    req->collection("main").execute();
    return scores(std::move(req));
  };
  auto first = wifi("false");
  auto later = wifi(R"({"typos_below":2003,"missing_below":2003,"max_missing":0})");
  EXPECT_TRUE(first.contains("10"));
  EXPECT_FALSE(first.contains("1011"));
  EXPECT_TRUE(later.contains("10"));
  EXPECT_FALSE(later.contains("1011"));
}

TEST_F(InstantQueryTest, rareWordSkipsAVeryCommonSplitInEveryStep) {
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < 1600; ++i) docs.push_back(flatdoc("id", std::to_string(i), "title_un", "as an"));
  for (auto id : {"asan1", "asan2", "asan3"}) docs.push_back(flatdoc("id", id, "title_un", "asan"));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto asan = [&](std::string_view relax, bool caret = false) {
    return scores(run(std::format(R"({{"instant_query":{{"fields":["title_un"],"relax":{}}}}})", relax),
                      caret ? "asan" : "asan ", caret, 1603));
  };
  for (auto relax : {"false", R"({"typos_below":1603,"missing_below":1603,"max_missing":0})"}) {
    auto found = asan(relax);
    EXPECT_EQ(3u, found.size());
    for (auto id : {"asan1", "asan2", "asan3"}) EXPECT_TRUE(found.contains(id));
  }
  EXPECT_EQ(3u, asan("false", true).size());
  ASSERT_TRUE(helper.deleteByIds({"asan2", "asan3"}, UpdateMessage::COMMIT).success);
  EXPECT_EQ(1601u, asan("false").size());
  ASSERT_TRUE(helper.deleteById("asan1", UpdateMessage::COMMIT).success);
  EXPECT_EQ(1600u, asan("false").size());
}

TEST_F(InstantQueryTest, veryCommonHalvesRefuseASplitInTheirFieldOnly) {
  helper.clear();
  std::vector<Doc> docs{flatdoc("id", "title", "title_un", "the old man and the sea", "body_un", "a boat"),
                        flatdoc("id", "known1", "title_un", "oldman", "body_un", "oldman"),
                        flatdoc("id", "known2", "title_un", "other", "body_un", "oldman")};
  for (int i = 0; i < 1600; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", "other",
                           "body_un", i < 400 ? "an old man" : "a man who owned some of the houses here and was old"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto oldman = [&](std::string_view fields) {
    return scores(run(std::format(R"({{"instant_query":{{"fields":[{}],"relax":false}}}})", fields), "oldman ", false, 4000));
  };
  // One title has the pair and two bodies the word: the other bodies show that a space is missing.
  auto found = oldman(R"("title_un","body_un")");
  EXPECT_EQ(3u, found.size());
  EXPECT_TRUE(found.contains("title"));
  EXPECT_EQ(2u, oldman(R"("body_un")").size());

  // Now they are very common in titles too. By themselves these have the pair too rarely, but
  // the bodies prove it for both.
  docs.clear();
  for (int i = 0; i < 2100; ++i) {
    docs.push_back(flatdoc("id", std::format("more{}", i), "title_un", i < 600 ? "old man" : "man of old", "body_un", "an old man"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  EXPECT_EQ(1u, oldman(R"("title_un")").size());
  found = oldman(R"("title_un","body_un")");
  EXPECT_EQ(2503u, found.size());
  EXPECT_TRUE(found.contains("title"));
}

TEST_F(InstantQueryTest, explainReportsWhenCorrectionsAreCut) {
  std::vector<Doc> docs;
  for (int at = 0; at < 5; ++at) {
    for (char c = 'f'; c < 't'; ++c) {
      std::string term = "abcde";
      term[(size_t)at] = c;
      docs.push_back(flatdoc("id", term, "title_un", term));
    }
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);
  auto& search = helper.getSearchEngine();
  auto request = localReq(search);
  parseQueryRequest(R"({"query":{"instant_query":{"q":"abcde ","fields":["title_un"],"relax":false}}})",
                    request->rawRequest(), request->mr);
  request->collection("main");
  auto notes = search.explain(request->rawRequest(), "").notes;
  EXPECT_TRUE(std::ranges::any_of(notes, [](const std::string& note) {
    return note.find("'abcde': kept 64 of 70 spelling corrections") != note.npos;
  }));
  EXPECT_EQ(64u, scores(type("abcde ", R"(,"relax":false)", true)).size());
}

TEST_F(InstantQueryTest, freeCorrectionsCanCombineWithSpacing) {
  helper.clear();
  helper.indexAll({flatdoc("id", "1", "title_un", "blade wifi"),
                   flatdoc("id", "2", "title_un", "webcam color")}, UpdateMessage::COMMIT);
  for (auto [typed, literal, id] : {
           std::tuple{"blaed wi fi ", "blade wifi ", "1"},
           std::tuple{"web cam colur ", "webcam color ", "2"}}) {
    auto combined = scores(type(typed, R"(,"relax":false)"));
    auto exact = scores(type(literal, R"(,"relax":false)"));
    ASSERT_TRUE(combined.contains(id));
    ASSERT_TRUE(exact.contains(id));
    EXPECT_FLOAT_EQ(exact.at(id) * 0.5f, combined.at(id));
  }
}

TEST_F(InstantQueryTest, freeFinishedSplitsOfAbsentWords) {
  const struct {
    std::string_view query, pair, correction, separate;
    int copies;
    float price;
    bool caret = false;
    float repairPrice = 0.0f;
    bool twoFields = false;
  } cases[] = {
      // The separate halves keep these pairs below ten times chance.
      {"startrek ", "star trek", "starred", "star solo|solo trek", 8, 1.0f, false, 0.0625f},
      {"startrek ", "star trek", "starred", "star solo|solo trek", 8, 1.0f, false, 0.0625f, true},
      {"ironman ", "iron man", "roman", "iron solo|solo man", 6, 1.0f},
      {"madmax ", "mad max", "madman", "", 4, 1.0f},
      {"madmax ", "mad max", "madman", "fury road", 1, 1.0f, false, 1.0f},
      {"theri ", "the ri", "their", "the solo|solo ri", 2, 0.5f},
      {"theri", "the ri", "theirhouse", "the solo|solo ri", 2, 0.5f, true},
      {"theri", "the ri", "their", "", 4, 1.0f, true, 1.1f},
      {"theri", "the riot", "their", "", 4, 1.0f, true, 1.1f},
      {"theri ", "the ri", "their", "", 4, 1.0f, false, 1.0f},
      {"nowhere ", "now here", "nowher", "now solo|solo here", 3, 0.5f},
      {"icecream ", "ice cream", "icecreams", "ice solo|solo cream", 2, 0.5f},
      {"bladerunner ", "blade runner", "", "", 0, 1.0f},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.query);
    std::vector<Doc> docs{flatdoc("id", "0", "title_un", std::format("{} witness", c.pair))};
    auto add = [&](std::string text, std::string_view field = "title_un") {
      docs.push_back(flatdoc("id", std::to_string(docs.size()), std::string(field), std::move(text)));
    };
    for (int n = 0; n < c.copies; ++n) {
      // The witness has the same document frequency that the split scores with.
      add(std::format("{} {}", c.correction, c.price == 0.5f && n + 1 < c.copies ? "witness" : "solo"),
          c.twoFields ? "body_un" : "title_un");
    }
    if (!c.separate.empty()) for (int n = 0; n < 4; ++n) {
      for (auto text : c.separate | std::views::split('|')) add(std::string(std::string_view(text)));
    }
    std::map<std::string, float> one;
    for (size_t batch : {docs.size(), (docs.size() + 2) / 3}) {
      helper.clear();
      helper.getIndexWriter()->setAutomaticMerges(false);
      for (size_t at = 0; at < docs.size(); at += batch) {
        ASSERT_TRUE(helper.indexAll(std::span(docs).subspan(at, std::min(batch, docs.size() - at)), UpdateMessage::COMMIT).success);
      }
      auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
      EXPECT_EQ((docs.size() + batch - 1) / batch, reader->segments().size());
      auto hits = scores(c.twoFields
          ? run(R"({"instant_query":{"fields":[{"field":"title_un","typos":false},"body_un"],"relax":false,"proximity":false}})",
                c.query, c.caret)
          : type(c.query, R"(,"relax":false,"proximity":false)", c.caret));
      auto witness = scores(type(c.caret ? "witn" : "witness ",
                                 R"(,"typos":false,"proximity":false)", c.caret));
      ASSERT_EQ((size_t)c.copies + 1, hits.size());
      ASSERT_TRUE(hits.contains("0"));
      ASSERT_TRUE(witness.contains("0"));
      float pairScore = witness.at("0");
      if (c.caret && c.pair == "the ri") {
        auto full = scores(type("witness ", R"(,"typos":false,"proximity":false)"));
        pairScore = std::max(pairScore, full.at("0") * 1.1f);
      }
      EXPECT_FLOAT_EQ(pairScore * c.price, hits.at("0"));
      if (c.repairPrice > 0.0f) {
        auto literal = scores(type(std::format("{} ", c.correction), R"(,"typos":false,"proximity":false)"));
        EXPECT_FLOAT_EQ(literal.at("1") * c.repairPrice, hits.at("1"));
        if (c.repairPrice == 0.0625f) {
          EXPECT_GT(hits.at("0"), hits.at("1"));
        }
      }
      if (c.price == 0.5f && !c.caret) {
        EXPECT_GT(hits.at("1"), hits.at("0"));
      }
      if (one.empty()) {
        one = hits;
      } else {
        EXPECT_EQ(one, hits);
      }
    }
  }

  const struct {
    std::string_view query, correction;
    int written;
    float splitPrice;
  } grouped[] = {{"startrek ", "startrec", 0, 1.0f}, {"startrek ", "startrec", 6, 0.5f},
                 {"startr", "starxr", 0, 1.0f}};
  for (const auto& c : grouped) {
    SCOPED_TRACE(std::format("{} written={}", c.query, c.written));
    helper.clear();
    std::vector<Doc> docs;
    auto add = [&](std::string_view field, std::string_view text, int copies) {
      for (int n = 0; n < copies; ++n) {
        docs.push_back(flatdoc("id", std::to_string(docs.size()), std::string(field), std::string(text)));
      }
    };
    add("title_un", "star trek witness", 3);
    add("body_un", "star trek witness", 10);
    add("body_un", c.correction, 5);
    add("body_un", "startrek", c.written);
    for (auto field : {"title_un", "body_un"}) {
      add(field, "star alone", 24);
      add(field, "trek alone", 24);
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto actual = scores(run(R"({"instant_query":{"fields":[{"field":"title_un","typos":false},"body_un"],
                                  "relax":false,"proximity":false}})", c.query, true));
    bool finished = c.query.ends_with(' ');
    auto exact = scores(type(finished ? "witness " : "witn", R"(,"typos":false,"proximity":false)", !finished));
    for (auto id : {"0", "3"}) {
      ASSERT_TRUE(actual.contains(id));
      EXPECT_FLOAT_EQ(exact.at(id) * c.splitPrice, actual.at(id));
    }
    if (c.written == 0) {
      auto correction = scores(type(std::format("{} ", c.correction), R"(,"typos":false,"proximity":false)"));
      ASSERT_TRUE(actual.contains("13"));
      float end = finished ? 1.0f : 1.1f;
      EXPECT_FLOAT_EQ((correction.at("13") * 0.25f) * end, actual.at("13"));
    }
  }
}

TEST_F(InstantQueryTest, begunSplitChanceUsesTheSuffixRange) {
  const struct {
    const char* pair;
    int corrections;
    float splitPrice, repairPrice;
  } cases[] = {
      // Repetitions and different completions count the same three documents.
      {"blade runner runner runner witness", 3, 1.0f, 1.0f},
      {"blade runner running witness", 3, 1.0f, 1.0f},
      {"blade runner runner runner witness", 2, 1.0f, 0.25f},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(std::format("{} with {} corrections", c.pair, c.corrections));
    for (int segments : {1, 3}) {
      helper.clear();
      helper.getIndexWriter()->setAutomaticMerges(false);
      std::vector<Doc> docs;
      auto add = [&](const char* text) {
        docs.push_back(flatdoc("id", std::to_string(docs.size()), "body_un", text));
      };
      for (int i = 0; i < 3; i++) add(c.pair);
      for (int i = 0; i < c.corrections; i++) add("bladexu marker");
      for (int i = 0; i < 5; i++) add(i + c.corrections < 3 ? "marker" : "filler");
      size_t batch = segments == 1 ? docs.size() : (docs.size() + 2) / 3;
      for (size_t at = 0; at < docs.size(); at += batch) {
        ASSERT_TRUE(helper.indexAll(std::span(docs).subspan(at, std::min(batch, docs.size() - at)), UpdateMessage::COMMIT).success);
      }
      auto found = [&](std::string_view text) {
        return scores(run(R"({"instant_query":{"fields":["body_un"],"relax":false,"proximity":false}})", text, true));
      };
      auto typed = found("bladeru");
      ASSERT_EQ((size_t)c.corrections + 3, typed.size());
      EXPECT_FLOAT_EQ(found("witn").at("0") * c.splitPrice, typed.at("0"));
      // The two-edit repair "blade" keeps the shared correction frequency at three.
      EXPECT_FLOAT_EQ((found("marker ").at("3") * c.repairPrice) * 1.1f, typed.at("3"));
    }
  }
}

TEST_F(InstantQueryTest, onlyTheLargestFieldCanMakeASplitFree) {
  for (int corrections : {5, 900}) {
    SCOPED_TRACE(corrections);
    helper.clear();
    std::vector<Doc> docs;
    auto add = [&](const char* field, const char* value, int copies) {
      for (int i = 0; i < copies; ++i) {
        docs.push_back(flatdoc("id", std::to_string(docs.size()), field, value));
      }
    };
    // The 900 adjacent pairs in body are fewer than by chance. Title's 12 are ten times as many.
    add("body_un", "the thud witness", 900);
    add("body_un", "the apart thud", 9100);
    add("title_un", "the thud witness", 12);
    add("title_un", "words of other titles", 40);
    add("body_un", "thetx marker", corrections);
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

    auto found = [&](std::string_view text) {
      return scores(run(R"({"instant_query":{"fields":[{"field":"title_un","typos":false},"body_un"],
                            "relax":false,"proximity":false}})", text, true, 2048));
    };
    auto actual = found("theth");
    auto witness = found("witn");
    auto correction = found("marker ");
    for (auto id : {"0", "10000"}) {
      ASSERT_TRUE(actual.contains(id)) << id;
      // Free if it is more frequent than the correction.
      EXPECT_FLOAT_EQ(witness.at(id) * (corrections < 900 ? 1.0f : 0.5f), actual.at(id));
    }
    ASSERT_TRUE(actual.contains("10052"));
    // The two are often together only because both are frequent, so the correction keeps its price.
    EXPECT_FLOAT_EQ(correction.at("10052") * 1.1f, actual.at("10052"));
  }
}

TEST_F(InstantQueryTest, wholeAlternativesAtTheCaretEarnATenth) {
  auto found = [&](std::string_view q, bool caret) {
    return scores(type(q, R"(,"proximity":false)", caret));
  };
  const struct {
    const char* typed;
    const char* repair;
    const char* exact;
  } cases[] = {{"dont", "Don't", "don't "}, {"dont", "Dent", "dent "},
               {"daddys", "Daddy's Home 2", "daddy's "},
               {"time code", "Timecode", "time code "},
               {"starwar", "Star War", "starwar "}};
  for (const auto& c : cases) {
    SCOPED_TRACE(c.typed);
    helper.clear();
    bool pair = std::string_view(c.typed) == "starwar";
    // For the one-token join, keep the same score base with either length normalization.
    std::vector<Doc> docs{flatdoc("id", "whole", "title_un", c.repair),
                          flatdoc("id", "longer", "title_un", pair ? "Star Wars" : "unrelated")};
    if (std::string_view(c.typed) == "dont") {
      docs.push_back(flatdoc("id", "other", "title_un", std::string_view(c.repair) == "Dent" ? "Don't" : "Dent"));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto typed = found(c.typed, true);
    auto exact = found(c.exact, false);
    ASSERT_TRUE(typed.contains("whole") && exact.contains("whole"));
    EXPECT_FLOAT_EQ(exact.at("whole") * 1.1f, typed.at("whole"));
    if (pair) {
      EXPECT_TRUE(typed.contains("longer"));
      EXPECT_FALSE(exact.contains("longer"));
    }
  }

  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "Maria Stone"),
                               flatdoc("id", "2", "title_un", "Maria Stonezart")}, UpdateMessage::COMMIT).success);
  auto names = found("maria stonez", true);
  auto first = found("maria ", false);
  auto last = found("stone ", false);
  ASSERT_TRUE(names.contains("1") && names.contains("2"));
  EXPECT_FLOAT_EQ(0.2f * (first.at("1") + 1.1f * last.at("1")), names.at("1"));
  EXPECT_GT(names.at("2"), names.at("1"));
}

TEST_F(InstantQueryTest, caretCorrectionsShareTheCut) {
  std::vector<std::string> words;
  for (size_t i : {1u, 2u, 3u, 4u}) for (char c = 'j'; c <= 'z' && words.size() < 64; ++c) {
    auto word = std::string("abcdefgh");
    word[i] = c;
    words.push_back(std::move(word));
  }
  std::ranges::sort(words);
  for (bool present : {false, true}) {
    helper.clear();
    std::vector<Doc> docs;
    for (const auto& word : words) docs.push_back(flatdoc("id", word, "body_un", word));
    docs.push_back(flatdoc("id", "beginning1", "body_un", "abjdefghijkl"));
    docs.push_back(flatdoc("id", "beginning2", "body_un", "abjdefghijkl"));
    if (present) docs.push_back(flatdoc("id", "literal", "body_un", "abcdefghijk"));
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto actual = scores(type("abcdefgh", R"(,"typos":[4,12],"proximity":false)", true));
    EXPECT_EQ(65u + present, actual.size());
    EXPECT_TRUE(actual.contains("beginning1"));
    EXPECT_TRUE(actual.contains("beginning2"));
    EXPECT_FALSE(actual.contains(words.back()));
  }
}

TEST_F(InstantQueryTest, beginningOnlyRepairsKeepTheirExpansionRoom) {
  LuxirConfig config;
  config.search.multiterm_max_postings = 5;
  LuxirNode node(config);
  CollectionHelper limited(node);
  searched = &limited;
  std::vector<Doc> docs;
  for (int i = 0; i < 8; ++i) docs.push_back(flatdoc("id", std::to_string(i), "body_un", "elephants"));
  docs.push_back(flatdoc("id", "beginning", "body_un", "elephantiasis"));
  ASSERT_TRUE(limited.indexAll(docs, UpdateMessage::COMMIT).success);
  auto actual = scores(type("elephnat", R"(,"typos":[4,7],"proximity":false)", true));
  EXPECT_EQ(9u, actual.size());
  EXPECT_TRUE(actual.contains("beginning"));
}

TEST_F(InstantQueryTest, overlapYieldingToBeginningsUsesTheRequestBudget) {
  LuxirConfig config;
  config.search.multiterm_max_postings = 10;
  LuxirNode node(config);
  CollectionHelper limited(node);
  for (auto [repair, steps] : {std::pair("elephantiasis", true), {"blephantiasis", false}}) {
    SCOPED_TRACE(repair);
    limited.clear();
    std::vector<Doc> docs;
    for (int i = 0; i < 8; ++i) {
      docs.push_back(flatdoc("id", std::to_string(i), "body_un", "elephants", "tag_s", i < 3 ? "early" : "other"));
    }
    docs.push_back(flatdoc("id", "beginning", "body_un", repair));
    ASSERT_TRUE(limited.indexAll(docs, UpdateMessage::COMMIT).success);

    auto req = localReq(limited.getSearchEngine());
    auto& earlier = req->collection("main").topDocs("earlier").countLimit();
    ASSERT_TRUE(api::read_json(earlier.rawQuery(), R"({"instant_query":{"q":"earl","fields":["tag_s"],"typos":false}})",
                              earlier.mr()));
    auto& top = req->topDocs("q").fields({"id"}).getScores().countLimit();
    std::string_view relax = steps ? R"({"typos_below":20,"missing_below":20,"max_missing":0})" : "false";
    ASSERT_TRUE(api::read_json(top.rawQuery(), std::format(R"({{"instant_query":{{"q":"elephnat","fields":["body_un"],
                "typos":[4,7],"relax":{},"proximity":false}}}})", relax), top.mr()));
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(3, req->getMatchCount("earlier"));
    EXPECT_EQ(4, req->multiTermBudget.postingsCharged());
    EXPECT_FALSE(req->hasWarning("typo_tolerance_limited"));  // typed text gives none
    auto actual = scores(std::move(req));
    EXPECT_EQ(9u, actual.size());
    EXPECT_TRUE(actual.contains("beginning"));
  }
}

TEST_F(InstantQueryTest, aBegunSplitBelowTheLeftCountFloorDoesNotUseTheBudget) {
  LuxirConfig config;
  config.search.multiterm_max_postings = 950;
  LuxirNode node(config);
  CollectionHelper limited(node);
  searched = &limited;
  std::vector<Doc> docs;
  for (int i = 0; i < 900; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_name", "therm"));
  }
  for (int i = 0; i < 100; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i + 900), "title_name", "th",
                           "body_un", i < 40 ? "th ermines" : "ermines"));
  }
  docs.push_back(flatdoc("id", "repair", "body_un", "therxylophone"));
  ASSERT_TRUE(limited.indexAll(docs, UpdateMessage::COMMIT).success);

  // Only the literal and corrected beginnings charge their 901 postings.
  auto req = run(R"({"instant_query":{"fields":[{"field":"title_name","typos":false},"body_un"],
                     "typos":[5],"proximity":false}})", "therm", true, 1024);
  EXPECT_EQ(901, req->multiTermBudget.postingsCharged());
  auto actual = scores(std::move(req));
  EXPECT_EQ(901u, actual.size());
  EXPECT_TRUE(actual.contains("repair"));
}

TEST_F(InstantQueryTest, deadSpellingsDoNotBlockLiveCorrections) {
  helper.clear();
  helper.indexAll({flatdoc("id", "1", "title_un", "blaed"),
                   flatdoc("id", "2", "title_un", "blade"),
                   flatdoc("id", "3", "title_un", "abcdgfzz"),
                   flatdoc("id", "4", "title_un", "abcdxyzz"),
                   flatdoc("id", "5", "title_un", "other")}, UpdateMessage::COMMIT);
  ASSERT_TRUE(helper.deleteByIds({"1", "3"}, UpdateMessage::COMMIT).success);
  EXPECT_EQ("2", ids("blaed ", R"(,"relax":false)"));
  EXPECT_EQ("4", ids("abcdefzz ", R"(,"relax":false,"typos":[4,7])"));
  EXPECT_EQ("2", ids("blaed", R"(,"prefix":true,"relax":false)"));
}

TEST_F(InstantQueryTest, everyWordIsNeeded) {
  EXPECT_EQ("13", ids("blade story"));
  EXPECT_EQ("1", ids("blade wifi"));
  EXPECT_EQ("13", ids("blade wifi", R"(,"operator":"or")"));
  EXPECT_EQ("1", ids("blaed runer"));
  EXPECT_EQ("", ids("blaed runer", R"(,"typos":[6])"));
  EXPECT_EQ("2", ids("man -blaed"));
  EXPECT_EQ("2", ids("run* views_i:10", R"(,"qualifiers":["views_i"])"));
  EXPECT_EQ("1", ids("by:runner", R"(,"qualifiers":{"by":{"fields":["title_un"]}})"));
  EXPECT_EQ("", ids("by:story", R"(,"qualifiers":{"by":{"fields":["title_un"]}})"));
  EXPECT_EQ("1", ids("title_un:runner", R"(,"qualifiers":["title_*"])"));
  EXPECT_EQ("", ids("title_un:runner"));

  // Turning off letter corrections keeps spacing.
  EXPECT_EQ("", ids("blaed", R"(,"typos":false)"));
  EXPECT_EQ("", ids("replicnat", R"(,"typos":false)"));
  EXPECT_EQ("1", ids("replicnat"));
  EXPECT_EQ("1", ids("wi-fi", R"(,"typos":false)"));
}

// Initials are rare, and that alone must not put them before what most people mean.
TEST_F(InstantQueryTest, rareInitialsDoNotWinABeginning) {
  helper.clear();
  std::vector<Doc> docs{flatdoc("id", "initials", "title_un", "T.H. Kelly", "views_i", 3),
                        flatdoc("id", "hobbit", "title_un", "The Hobbit", "views_i", 90000)};
  for (int i = 0; i < 60; i++) docs.push_back(flatdoc("id", std::to_string(i), "title_un", "the other", "views_i", 1));
  helper.indexAll(docs, UpdateMessage::COMMIT);
  auto priced = [&](std::string_view q) {
    return scores(type(q, R"(,"popularity":{"field":"views_i","reference":1000})", true));
  };
  for (auto q : {"t", "th"}) {
    auto hits = priced(q);
    EXPECT_GT(hits.at("hobbit"), hits.at("initials")) << q;
  }
  // They are found as before. A finished word is no beginning.
  for (auto q : {"th k", "th "}) {
    auto hits = priced(q);
    EXPECT_EQ(1u, hits.size()) << q;
    EXPECT_TRUE(hits.contains("initials")) << q;
  }
}

// Initials are often typed together. A name has them with spaces, with points, or together.
TEST_F(InstantQueryTest, initialsTypedTogether) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "lewis", "title_un", "C. S. Lewis"), flatdoc("id", "points", "title_un", "C.S. Lewis"),
                               flatdoc("id", "far", "title_un", "C and S and Lewis"), flatdoc("id", "apart", "title_un", "Lewis, by C. S. Dent"),
                               flatdoc("id", "tolkien", "title_un", "J R R Tolkien"), flatdoc("id", "ymca", "title_un", "The Y.M.C.A. Story"),
                               flatdoc("id", "hms", "title_un", "HMS Pinafore"), flatdoc("id", "h.m.s", "title_un", "H.M.S. Pinafore"),
                               flatdoc("id", "cs", "title_un", "CS Studies"), flatdoc("id", "cs2", "title_un", "CS Today"),
                               flatdoc("id", "cs3", "title_un", "CS 101"), flatdoc("id", "cs4", "title_un", "CS")},
                              UpdateMessage::COMMIT).success);
  using Ids = std::set<std::string>;
  auto found = [&](std::string_view q, std::string settings = "") {
    Ids ids;
    for (const auto& [id, _] : scores(type(q, settings + R"(,"proximity":false,"relax":false)", true))) ids.insert(id);
    return ids;
  };
  // The letters stand directly beside the other word, once that is finished.
  EXPECT_EQ((Ids{"lewis", "points", "apart"}), found("cs lew"));
  EXPECT_EQ((Ids{"lewis", "points"}), found("cs lewis "));
  EXPECT_EQ(Ids{"points"}, found("lewis cs "));  // that is one word there
  EXPECT_EQ(Ids{"apart"}, found("cs dent "));
  EXPECT_EQ(Ids{"tolkien"}, found("jrr tolkien "));
  EXPECT_EQ(Ids{"tolkien"}, found("jrr t"));
  EXPECT_EQ(Ids{"ymca"}, found("ymca "));
  EXPECT_EQ((Ids{"hms", "h.m.s"}), found("h m s pinafore "));
  // It is a change of spacing, not of letters.
  EXPECT_EQ(Ids{"tolkien"}, found("jrr tolkien ", R"(,"typos":false)"));
  EXPECT_EQ(Ids{}, found("jrr tolkien ", R"(,"spacing":false)"));
  auto price = [&](std::string settings) { return scores(type("jrr tolkien ", R"(,"proximity":false)" + settings)).at("tolkien"); };
  EXPECT_FLOAT_EQ(2 * price(""), price(R"(,"factors":{"spacing":1})"));
  // Alone they may be anywhere, but the word itself comes first.
  auto alone = scores(type("cs ", R"(,"proximity":false)"));
  EXPECT_TRUE(alone.contains("apart"));
  EXPECT_GT(alone.at("cs"), alone.at("lewis"));
  // The other word can be corrected.
  EXPECT_EQ(Ids{"tolkien"}, found("jrr tolkein "));
  EXPECT_EQ(Ids{}, found("jrr tolkein ", R"(,"typos":false)"));
}

TEST_F(InstantQueryTest, joinedInitialsEarnWholeProximity) {
  helper.clear();
  SchemaBuilder schema;
  auto& title = schema.field("title_name");
  title.parent = "_name";
  title.endpos = true;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_name", "NYSE Wipro")}, UpdateMessage::COMMIT).success);
  auto search = [&](bool proximity) {
    return scores(run(std::format(R"({{"instant_query":{{"fields":["title_name"],"typos":false,
        "spacing":true,"proximity":{},"relax":false}}}})", proximity), "n y s e wipro ", true));
  };
  auto text = search(false), whole = search(true);
  ASSERT_TRUE(text.contains("1"));
  ASSERT_TRUE(whole.contains("1"));
  EXPECT_FLOAT_EQ(whole.at("1"), 2.5f * text.at("1"));
}

// The documents of a row outlive the request, and no answer depends on whether they do. Nothing
// is in the body of any document.
TEST_F(InstantQueryTest, documentsOfInitialsAreKept) {
  helper.clear();
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  auto add = [&](std::string id, std::string title) {
    return helper.indexAll({flatdoc("id", id, "title_un", title)}, UpdateMessage::NO_COMMIT).success;
  };
  for (int i = 0; i < 30; i++) ASSERT_TRUE(add(std::format("smith{}", i), "J R R Smith"));
  for (int i = 0; i < 3; i++) ASSERT_TRUE(add(std::format("tolkien{}", i), i ? "J. R. R. Tolkien" : "R. Tolkien and J. Smith"));
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "jrr", "title_un", "JRR Library")}, UpdateMessage::COMMIT).success);
  auto expectSame = [&](std::string_view q, size_t found) {
    auto first = scores(type(q, R"(,"typos":false,"relax":false)"));
    EXPECT_EQ(found, first.size());
    // The letters are read for "tolkien" from the second request on.
    auto hits = cache->counters().hits;
    for (int i = 0; i < 3; i++) ASSERT_EQ(first, scores(type(q, R"(,"typos":false,"relax":false)"))) << i;
    EXPECT_GT(cache->counters().hits, hits);
    cache->clear();
    EXPECT_EQ(first, scores(type(q, R"(,"typos":false,"relax":false)")));
  };
  expectSame("jrr smith", 30);
  expectSame("jrr tolkien", 2);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "tolkien1", "title_un", "Another"), flatdoc("id", "more", "title_un", "J.R.R. Tolkien"),
                               flatdoc("id", "tolkien3", "title_un", "J R R Tolkien")}, UpdateMessage::COMMIT).success);
  expectSame("jrr smith", 30);
  expectSame("jrr tolkien", 3);
}

TEST_F(InstantQueryTest, stringReadingChangesAcrossCachedSegments) {
  helper.clear();
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 2});
  auto& readers = helper.getIndexWriter()->snapshots.readers;
  readers.filterCache = cache;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "shoe", "brand_s", "Nike", "title_un", "shoe"), flatdoc("id", "unbranded")},
                             UpdateMessage::COMMIT).success);
  // Count the dictionary lookups for the single value's reading across reader changes.
  auto search = [&](std::string_view q, int limit = -1) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q");
    EXPECT_TRUE(api::read_json(top.rawOp(), R"({"top_docs":{"sort":["id asc"],"query":{
        "instant_query":{"fields":["title_un"],"relax":false,
        "qualifiers":{"brand":{"fields":["brand_s"],"filter":true,"typos":true,"greedy":false}}}}}})", top.mr()));
    top.fields({"id"}).limit(limit).countLimit();
    std::get<api::InstantQuery>(top.rawQuery().kind).q = q;
    req->execute(1);
    EXPECT_OK(req);
    return req;
  };
  auto ids = [](const LocalReq& req) {
    std::vector<std::string> out;
    for (const auto& doc : req.getAllDocs()) out.push_back(std::get<std::string>(*find(doc, "id")));
    return out;
  };
  // One sighting per key does not admit a set.
  auto admissions = cache->counters().admissions;
  auto entries = cache->entryCountForTest();
  for (auto q : {"brand:n", "brand:ni", "brand:nik", "brand:nike"}) {
    EXPECT_EQ(std::vector<std::string>{"shoe"}, ids(*search(q))) << q;
  }
  EXPECT_EQ(admissions, cache->counters().admissions);
  EXPECT_EQ(entries, cache->entryCountForTest());  // These readings are not worth one.

  for (int i = 0; i < 3; ++i) ASSERT_EQ(std::vector<std::string>{"shoe"}, ids(*search("brand:ni")));
  auto hits = cache->counters().hits;
  {
    SkipStatsScope stats;
    auto warm = search("brand:ni");
    ASSERT_EQ(1, warm->getMatchCount());
    ASSERT_EQ(1u, warm->docList()->typed_values.size());
    EXPECT_EQ(api::TypedValue::Reading::BEGINNING, warm->docList()->typed_values.front().reading);
    EXPECT_GT(cache->counters().hits, hits);
    EXPECT_GT(SkipStats::cacheFirstQueryContextsOmitted, 0);
  }
  auto count = search("brand:ni", 0);
  ASSERT_EQ(1, count->getMatchCount());
  ASSERT_EQ(1u, count->docList()->typed_values.size());
  EXPECT_EQ(api::TypedValue::Reading::BEGINNING, count->docList()->typed_values.front().reading);

  for (int i = 0; i < 3; ++i) ASSERT_EQ(std::vector<std::string>{"shoe"}, ids(*search("brand:NKIE")));
  hits = cache->counters().hits;
  auto near = search("brand:NKIE", 0);
  ASSERT_EQ(1, near->getMatchCount());
  ASSERT_EQ(1u, near->docList()->typed_values.size());
  EXPECT_EQ(api::TypedValue::Reading::NEAREST, near->docList()->typed_values.front().reading);
  EXPECT_GT(cache->counters().hits, hits);

  auto noteFor = [&](LocalReq& req, std::string_view expected) {
    auto notes = helper.getSearchEngine().explain(req.rawRequest(), {}).notes;
    EXPECT_TRUE(std::ranges::any_of(notes, [&](const auto& note) {
      return note.starts_with("op q: ") && note.contains(expected);
    })) << expected;
  };
  noteFor(*count, "prefix query 'ni*'");
  noteFor(*near, "nearest values 'Nike'");

  int walks = 0;
  Signal::listen("firstFoundDictionaryLookup", [&](void*, void*, void*) -> void* {
    ++walks;
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("firstFoundDictionaryLookup"); });
  for (auto q : {"brand:nkie ", "brand:nkie sho", "brand:nkie shoe"}) {
    EXPECT_EQ(std::vector<std::string>{"shoe"}, ids(*search(q))) << q;
  }
  EXPECT_EQ(1, walks);

  auto before = readers.getReader();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "exact", "brand_s", "ni"),
                               flatdoc("id", "exact-typo", "brand_s", "NKIE"),
                               flatdoc("id", "exact-lower", "brand_s", "nkie", "title_un", "shoe"),
                               flatdoc("id", "other", "brand_s", "Puma")}, UpdateMessage::COMMIT).success);
  auto after = readers.getReader();
  ASSERT_EQ(before->segments().size() + 1, after->segments().size());
  auto newReading = search("brand:nkie shoe");
  EXPECT_EQ(std::vector<std::string>{"exact-lower"}, ids(*newReading));
  EXPECT_TRUE(newReading->docList()->typed_values.empty());
  EXPECT_EQ(2, walks);
  auto exact = search("brand:ni");
  EXPECT_EQ(std::vector<std::string>{"exact"}, ids(*exact));
  EXPECT_TRUE(exact->docList()->typed_values.empty());
  auto exactTypo = search("brand:NKIE");
  EXPECT_EQ(std::vector<std::string>{"exact-typo"}, ids(*exactTypo));
  EXPECT_TRUE(exactTypo->docList()->typed_values.empty());
  for (int i = 0; i < 3; ++i) ASSERT_EQ(std::vector<std::string>{"exact"}, ids(*search("brand:ni")));

  ASSERT_TRUE(helper.deleteById("exact", UpdateMessage::COMMIT).success);
  EXPECT_EQ(after->coreGen(), readers.getReader()->coreGen());
  // The term is still in the dictionary. The live-doc mask removes its hit.
  auto deleted = search("brand:ni");
  EXPECT_EQ(std::vector<std::string>{"shoe"}, ids(*deleted));
  ASSERT_EQ(1u, deleted->docList()->typed_values.size());
  EXPECT_EQ(api::TypedValue::Reading::BEGINNING, deleted->docList()->typed_values.front().reading);
}

TEST_F(InstantQueryTest, stringFiltersTryExactCaseAndBeginningInOrder) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "title_un", "shoe", "brand_s", "Nike"),
      flatdoc("id", "b", "title_un", "shoe", "maker_s", "NIKE"),
      flatdoc("id", "c", "title_un", "camera", "brand_s", "Nikon"),
      flatdoc("id", "d", "title_un", "shoe", "maker_s", "nik"),
      flatdoc("id", "Part9", "title_un", "shoe", "brand_s", "Asics")}, UpdateMessage::COMMIT).success);
  using Reading = api::TypedValue::Reading;
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s","maker_s"],"filter":true},
      "mixed":{"fields":["year_i","brand_s"],"filter":true},"part":{"fields":["id"],"filter":true}})";
  auto check = [&](std::string_view q, std::string_view want, Reading reading = Reading::AS_TYPED,
                   std::initializer_list<std::string_view> cases = {}, std::string_view extra = "") {
    SCOPED_TRACE(q);
    auto req = type(q, std::string(settings) + std::string(extra), true);
    ASSERT_OK(req);
    auto values = req->docList()->typed_values;
    if (reading == Reading::AS_TYPED) {
      EXPECT_TRUE(values.empty());
    } else {
      ASSERT_EQ(1u, values.size());
      EXPECT_EQ(reading, values.front().reading);
      EXPECT_TRUE(std::ranges::equal(cases, values.front().values));
    }
    std::string hits;
    for (const auto& [id, score] : scores(std::move(req))) hits += id;
    EXPECT_EQ(want, hits);
  };
  check("brand:nik", "d");
  check("brand:Nike", "a");
  check("brand:nike", "ab", Reading::OTHER_CASE, {"NIKE", "Nike"});
  check("brand:ni ", "", Reading::NOT_FOUND);
  check("mixed:ni", "ac", Reading::BEGINNING);
  check("brand:\"ni", "abcd", Reading::BEGINNING);
  check("brand:\"ni\"", "", Reading::NOT_FOUND);
  check("brand:\"nike\"", "ab", Reading::OTHER_CASE, {"NIKE", "Nike"});
  check("brand:\"Nike\"", "a");
  check("brand:ni camera", "c", Reading::BEGINNING, {}, R"(,"caret":7)");
  check("brand:ni*", "abcd");
  check("brand:never", "", Reading::NOT_FOUND);
  auto missing = type("brand:never", settings, true);
  ASSERT_OK(missing);
  EXPECT_TRUE(renderSearchResponseBody(missing->responses.front()->proto).contains(R"("reading":"not_found")"));

  check("brand:\xff", "", Reading::NOT_FOUND);
  check("brand:ni", "", Reading::NOT_FOUND, {}, R"(,"prefix":false)");
  check("brand:nike", "ab", Reading::OTHER_CASE, {"NIKE", "Nike"}, R"(,"prefix":false)");
  check("-(brand:nike)", "Part9cd", Reading::OTHER_CASE, {"NIKE", "Nike"});
  check("-brand:ni", "Part9abcd", Reading::NOT_FOUND);
  check("part:Par", "Part9", Reading::BEGINNING);
  check("part:par", "", Reading::NOT_FOUND);
  check("camera brand:nik", "c", Reading::BEGINNING);
  check("camera brand:nik", "", Reading::AS_TYPED, {}, R"(,"prefix":false)");
  check("camera brand:\"nik\"", "");
  check("camera brand:ni", "c", Reading::BEGINNING);

  auto finishedField = run(R"({"instant_query":{"relax":false,"fields":[{"field":"brand_s","prefix":false}],
      "qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}})", "brand:ni", true);
  ASSERT_OK(finishedField);
  EXPECT_EQ(0, finishedField->docList()->row_count);
}

TEST_F(InstantQueryTest, stringReadingsUseTheFieldsOwnRowSpaces) {
  helper.clear();
  SchemaBuilder schema;
  schema.field("items").type = api::FieldDef::FieldClass::NESTED;
  schema.field("items.brand").type = api::FieldDef::FieldClass::STRING;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder input;
  for (auto json : {R"({"id":"a","items":[{"brand":"Nike"}]})",
                    R"({"id":"b","brand_s":"ni","items":[{"brand":"Nikon"}]})"}) {
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit();
  ASSERT_TRUE(helper.submit(input).success);
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["items.brand"],"filter":true},
      "both":{"fields":["items.brand","brand_s"],"filter":true,"typos":true}})";
  auto nested = type("brand:ni", settings, true);
  ASSERT_OK(nested);
  ASSERT_EQ(1u, nested->docList()->typed_values.size());
  EXPECT_EQ(api::TypedValue::Reading::BEGINNING, nested->docList()->typed_values.front().reading);
  EXPECT_EQ(2u, scores(std::move(nested)).size());

  auto exact = type("both:ni", settings, true);
  ASSERT_OK(exact);
  EXPECT_TRUE(exact->docList()->typed_values.empty());
  auto hits = scores(std::move(exact));
  EXPECT_EQ(1u, hits.size());
  EXPECT_TRUE(hits.contains("b"));

  auto nearest = type("both:NKIE", settings, true);
  ASSERT_OK(nearest);
  ASSERT_EQ(1u, nearest->docList()->typed_values.size());
  EXPECT_EQ(api::TypedValue::Reading::NEAREST, nearest->docList()->typed_values.front().reading);
  auto nearestHits = scores(std::move(nearest));
  EXPECT_EQ(1u, nearestHits.size());
  EXPECT_TRUE(nearestHits.contains("a"));
}

TEST_F(InstantQueryTest, qualifierTyposChooseTheClosestStringValues) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Nike")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "b", "maker_s", "NIKE"),
      flatdoc("id", "c", "brand_s", "Nikes"),
      flatdoc("id", "d", "brand_s", "Sci-Fi"),
      flatdoc("id", "e", "brand_s", "SKU123"),
      flatdoc("id", "f", "brand_s", "\xc3\x89" "cole"),
      flatdoc("id", "g", "brand_s", "ibm")}, UpdateMessage::COMMIT).success);
  using Reading = api::TypedValue::Reading;
  auto check = [&](std::string_view q, std::string_view want, Reading reading,
                   std::initializer_list<std::string_view> values = {}, std::string_view typos = "true",
                   bool instant = true) {
    SCOPED_TRACE(q);
    SCOPED_TRACE(typos);
    auto fields = std::format(R"("fields":["title_un"],"typos":false,"qualifiers":{{
        "brand":{{"fields":["brand_s","maker_s"],"filter":true,"typos":{}}}}})", typos);
    auto req = instant ? run(std::format(R"({{"instant_query":{{{},"relax":false}}}})", fields), q, true)
                       : run(std::format(R"({{"simple_query":{{{},"q":"{}"}}}})", fields, q));
    ASSERT_OK(req);
    auto changed = req->docList()->typed_values;
    if (reading == Reading::AS_TYPED) {
      EXPECT_TRUE(changed.empty());
    } else {
      ASSERT_EQ(1u, changed.size());
      EXPECT_EQ(reading, changed.front().reading);
      EXPECT_EQ("brand", changed.front().name);
      EXPECT_EQ(q.starts_with('-') ? 7 : 6, changed.front().start);
      EXPECT_TRUE(std::ranges::equal(values, changed.front().values));
    }
    std::string ids;
    for (const auto& [id, score] : scores(std::move(req))) ids += id;
    EXPECT_EQ(want, ids);
  };
  check("brand:NKIE", "ab", Reading::NEAREST, {"NIKE", "Nike"}, "[4,4]");
  check("brand:NKIE", "ab", Reading::NEAREST, {"NIKE", "Nike"}, "true", false);
  check("brand:Nike", "a", Reading::AS_TYPED, {}, "true", false);
  check("brand:nike", "ab", Reading::OTHER_CASE, {"NIKE", "Nike"}, "true", false);
  check("brand:IBM", "g", Reading::OTHER_CASE, {"ibm"}, "true", false);
  check("brand:IBM", "", Reading::AS_TYPED, {}, "false", false);
  check("brand:sku123", "e", Reading::OTHER_CASE, {"SKU123"}, R"({"no_edits":["digit_words"]})", false);
  check("brand:nike", "ab", Reading::OTHER_CASE, {"NIKE", "Nike"}, R"({"no_edit_words":["NIKE"]})", false);
  check("brand:nike", "ab", Reading::OTHER_CASE, {"NIKE", "Nike"});
  check("brand:nik", "abc", Reading::BEGINNING, {}, "[3]");
  check("brand:nki", "", Reading::NOT_FOUND);
  check("brand:scifi ", "d", Reading::NEAREST, {"Sci-Fi"});
  check("brand:\xc3\xa9" "ocle", "f", Reading::NEAREST, {"\xc3\x89" "cole"}, R"({"no_edits":["first_letter"]})");
  check("brand:skv123", "e", Reading::NEAREST, {"SKU123"}, R"({"no_edits":["digits"]})");
  check("brand:sku124", "", Reading::NOT_FOUND, {}, R"({"no_edits":["digits"]})");
  check("brand:skv123", "", Reading::NOT_FOUND, {}, R"({"no_edits":["digit_words"]})");
  check("brand:bike", "", Reading::NOT_FOUND, {}, R"({"no_edits":["first_letter"]})");
  check("brand:nkie", "", Reading::NOT_FOUND, {}, R"({"no_edit_words":["NKIE"]})");
  check("brand:nkie", "", Reading::NOT_FOUND, {}, "false");
  check("brand:\"nkie", "ab", Reading::NEAREST, {"NIKE", "Nike"});
  check("brand:\"nkie\"", "", Reading::NOT_FOUND);
  check("brand:nkie*", "", Reading::AS_TYPED);
  check("brand:nkie~0", "", Reading::AS_TYPED);
  check("-brand:nkie", "abcdefg", Reading::NOT_FOUND);
  auto excluded = run(R"({"boolean":{"required":["*:*"],"prohibited":[{"simple_query":{
      "q":"brand:nkie","fields":["title_un"],"qualifiers":{"brand":{"fields":["brand_s"],"filter":true,"typos":true}}
  }}]}})");
  ASSERT_OK(excluded);
  EXPECT_EQ(7, excluded->docList()->row_count);
}

TEST_F(InstantQueryTest, qualifierTyposOverrideTextFieldSettings) {
  constexpr auto settings = R"("fields":[{"field":"title_un","typos":false}],"typos":false,"spacing":false,
      "operator":"and","qualifiers":{"title":{"fields":["title_un"],"typos":true},
                                    "literal":{"fields":["title_un"],"typos":false}})";
  for (auto key : {"simple_query", "instant_query"}) {
    auto query = [&](std::string_view q) {
      return run(std::format(R"({{"{}":{{"q":"{}",{}}}}})", key, q, settings));
    };
    auto corrected = query("title:runer");
    ASSERT_OK(corrected);
    auto notes = helper.getSearchEngine().explain(corrected->rawRequest(), {}).notes;
    EXPECT_TRUE(std::ranges::any_of(notes, [](const auto& note) { return note.contains("qualifier 'title' typos: on"); }));
    EXPECT_TRUE(scores(std::move(corrected)).contains("1"));
    EXPECT_TRUE(scores(query("title:blade literal:runer")).empty());
    EXPECT_TRUE(scores(query("runer")).empty());
  }
  auto inherited = run(R"({"simple_query":{"q":"title:runer","fields":[{"field":"title_un","typos":true}],
      "qualifiers":{"title":{"fields":["title_un"],"typos":false}}}})");
  EXPECT_TRUE(scores(std::move(inherited)).empty());
}

TEST_F(InstantQueryTest, unusedQualifierTyposDoNotChangeTheBox) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "rock", "title_un", "rock and roll live", "body_un", "rock & roll")},
                              UpdateMessage::COMMIT).success);
  auto query = [](const LocalReq& req) {
    auto& root = static_cast<RootOp::Calc*>(req.rootCalc.get())->getOp();
    return static_cast<const TopDocsReq&>(*root.subOps.at("q")).query;
  };
  auto check = [&](std::string_view kind, std::string_view fields, std::string_view extras) {
    for (auto text : {R"(\"rock and roll\" live)", "rock and roll", R"(\"rock and roll)", "live | rock and roll"}) {
      SCOPED_TRACE(::testing::Message() << kind << " " << fields << " " << extras << " " << text);
      auto search = [&](std::string_view typos) {
        return run(std::format(R"({{"{}":{{"q":"{}","fields":[{}],"typos":false,"spacing":false,
            "qualifiers":{{"author":{{"fields":["author_t"]{}}}}}{}}}}})", kind, text, fields, typos, extras));
      };
      auto plain = search("");
      auto unused = search(R"(,"typos":true)");
      ASSERT_OK(plain);
      ASSERT_OK(unused);
      ASSERT_NE(nullptr, query(*plain));
      ASSERT_NE(nullptr, query(*unused));
      EXPECT_TRUE(query(*plain)->equals(*query(*unused)));
      EXPECT_EQ(scores(std::move(plain)), scores(std::move(unused)));
    }
  };
  check("simple_query", R"("title_un")", "");
  check("simple_query", R"("title_un","body_un")", R"(,"min_match":2)");
  check("simple_query", R"("title_un","body_un")", R"(,"operator":"and","proximity":true)");
  check("instant_query", R"("title_un","body_un")", R"(,"tie":0.3,"relax":false)");
  // A field of the box has its own spacing when it is used as a name.
  for (auto [box, field, ok] : {std::tuple(true, false, true), {false, true, false}}) {
    auto req = run(std::format(R"({{"instant_query":{{"fields":[{{"field":"title_un","spacing":{}}}],"typos":false,"spacing":{},
        "qualifiers":{{"title_un":{{"typos":true}}}},"factors":{{"typos":0.8,"spacing":0.4}},"relax":false}}}})", field, box), "rock");
    EXPECT_EQ(ok, req->ok()) << box << field;
  }
  // Wrong settings of a name are an error before anybody types it.
  for (auto qualifiers : {R"("author":{"fields":["author_t"],"typos":true})", R"("author_t":{"typos":true})", R"("*_t":{"typos":true})"}) {
    for (auto text : {"rock and roll", "author:roll"}) {
      auto req = run(std::format(R"({{"instant_query":{{"fields":["title_un"],"typos":false,"qualifiers":{{{}}},
          "factors":{{"typos":0.8,"spacing":0.4}},"relax":false}}}})", qualifiers), text);
      EXPECT_FALSE(req->ok()) << qualifiers << " " << text;
      EXPECT_TRUE(req->errorMsg().contains("typos (0.8) exceeds factors.spacing (0.4)"));
    }
  }
}

TEST_F(InstantQueryTest, qualifierTyposRejectNonStringFilters) {
  for (auto qualifiers : {R"({"year":{"fields":["year_i"],"typos":true}})",
                          R"({"part":{"fields":["id"],"filter":true,"typos":true}})",
                          R"({"year_i":{"typos":true}})"}) {
    auto req = type("blade", std::format(R"(,"qualifiers":{})", qualifiers));
    EXPECT_FALSE(req->ok());
    EXPECT_TRUE(req->errorMsg().contains("'typos' on a filter requires a STRING field")) << req->errorMsg();
  }
  auto mixed = type("blade", R"(,"qualifiers":{"any":{"fields":["brand_s","title_un"],"filter":true,"typos":true}})");
  EXPECT_FALSE(mixed->ok());
  EXPECT_TRUE(mixed->errorMsg().contains("cannot be combined with a TEXT field")) << mixed->errorMsg();

  // What people type is never an error, whatever a pattern lets them name.
  for (auto q : {"year_i:1982", "title_un:blade", "id:1", "nosuch:thing", "brand_s:nkie"}) {
    EXPECT_OK(type(q, R"(,"qualifiers":{"*":{"filter":true,"typos":true},"nosuch":{"filter":true,"typos":true}})"));
  }
}

TEST_F(InstantQueryTest, qualifierTyposLimitOnlyTheWinningExpansions) {
  LuxirConfig config;
  config.search.multiterm_max_expansions = 1;
  LuxirNode node(config);
  CollectionHelper limited(node);
  searched = &limited;
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "near", "brand_s", "Nike"),
                               flatdoc("id", "far", "brand_s", "Nikes")}, UpdateMessage::COMMIT).success);
  constexpr auto settings = R"(,"prefix":false,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true,"typos":[4,4]}})";
  auto nearest = type("brand:nkie", settings, true);
  ASSERT_OK(nearest);
  ASSERT_EQ(1u, nearest->docList()->typed_values.size());
  EXPECT_EQ(api::TypedValue::Reading::NEAREST, nearest->docList()->typed_values.front().reading);
  EXPECT_EQ(1, nearest->docList()->row_count);
  auto tied = type("brand:niker", settings, true);
  ASSERT_OK(tied);
  ASSERT_EQ(1u, tied->docList()->typed_values.size());
  EXPECT_EQ(api::TypedValue::Reading::LIMITED, tied->docList()->typed_values.front().reading);
  EXPECT_EQ(0, tied->docList()->row_count);
}

TEST_F(InstantQueryTest, onlyImplicitStringBeginningsFallBackAtLimits) {
  using Reading = api::TypedValue::Reading;
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{"brand":{"fields":["brand_s"],"filter":true}})";
  for (bool minimum : {false, true}) {
    LuxirConfig config;
    if (minimum) config.search.multiterm_min_prefix_length = 2;
    else config.search.multiterm_max_expansions = 1;
    LuxirNode node(config);
    CollectionHelper limited(node);
    searched = &limited;
    ASSERT_TRUE(limited.indexAll({flatdoc("id", "shoe", "brand_s", "Nike"),
                                 flatdoc("id", "camera", "brand_s", "Nikon")}, UpdateMessage::COMMIT).success);
    auto req = type("brand:n", settings, true);
    ASSERT_OK(req);
    EXPECT_EQ(0, req->docList()->row_count);
    ASSERT_EQ(1u, req->docList()->typed_values.size());
    EXPECT_EQ(Reading::LIMITED, req->docList()->typed_values.front().reading);
    if (!minimum) {
      auto explicitPrefix = type("brand:n*", settings, true);
      EXPECT_EQ("too_many_expansions", explicitPrefix->errorCode());
    }
    EXPECT_EQ(1u, scores(type("brand:Nike", settings, true)).size());
  }
}

// Both words of "harry poter" are somewhere, but no document has both. Then the word that
// stands beside harry so often counts as if it had been typed.
TEST_F(InstantQueryTest, likelyCorrectionsAreFree) {
  auto fill = [&](std::initializer_list<std::pair<std::string_view, int>> titles) {
    helper.clear();
    std::vector<Doc> docs;
    for (auto [title, times] : titles) {
      for (int i = 0; i < times; i++) docs.push_back(flatdoc("id", std::to_string(docs.size()), "title_un", std::string(title)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  };
  // What the first document keeps of the score that it has for the right words.
  auto keeps = [&](std::string_view typed, std::string_view right, std::string settings = "") {
    settings += R"(,"proximity":false)";
    std::string id = "0";
    auto hits = scores(type(std::format("{} ", typed), settings));
    return hits.contains(id) ? hits.at(id) / scores(type(std::format("{} ", right), settings)).at(id) : 0.0f;
  };
  fill({{"harry potter", 30}, {"poter street", 1}, {"harry smith", 5}, {"other people", 300}});
  EXPECT_FLOAT_EQ(1.0f, keeps("harry poter", "harry potter"));
  EXPECT_FLOAT_EQ(1.0f, keeps("harry poter", "harry potter", R"(,"factors":{"typos":0.1})"));
  EXPECT_FLOAT_EQ(0.0f, keeps("harry poter", "harry potter", R"(,"typos":false)"));
  EXPECT_FLOAT_EQ(0.0f, keeps("harry poter", "harry potter", R"(,"typos":{"no_edit_words":["poter"]})"));
  EXPECT_FLOAT_EQ(0.0f, keeps("harry poter", "harry potter", R"(,"relax":{"typos_below":0,"max_missing":0})"));
  // Without a first step there is none that is empty.
  EXPECT_FLOAT_EQ(0.2f, keeps("harry poter", "harry potter", R"(,"relax":{"typos_below":"always","max_missing":0})"));

  // A document has the words as typed, so they can be right.
  fill({{"harry potter", 30}, {"harry poter", 1}, {"other people", 300}});
  EXPECT_FLOAT_EQ(0.2f, keeps("harry poter", "harry potter"));

  // Both are common words that meet by chance.
  fill({{"and content other", 75}, {"content other and", 75}, {"other content and", 75}, {"and other content", 75}, {"consent form", 1}});
  EXPECT_FLOAT_EQ(0.2f, keeps("and consent", "and content"));

  // Tolkien is free beside JRR. Then the initials beside it only cost their spacing.
  fill({{"J. R. R. Tolkien", 1}, {"JRR Tolkien", 1}, {"Tolkein Street", 1}, {"other people", 300}});
  std::string plain = R"(,"proximity":false)";
  auto full = scores(type("jrr tolkien ", R"(,"factors":{"spacing":1})" + plain)), hits = scores(type("jrr tolkein ", plain));
  EXPECT_FLOAT_EQ(0.5f, hits["0"] / full["0"]);
  EXPECT_FLOAT_EQ(1.0f, hits["1"] / full["1"]);
}

TEST_F(InstantQueryTest, thousandsAreSpacing) {
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "title_un", "20,000 leagues"),
      flatdoc("id", "b", "title_un", "20000 leagues"),
      flatdoc("id", "c", "title_un", "20 000 leagues"),
      flatdoc("id", "d", "title_un", "1,001 nights"),
      flatdoc("id", "e", "title_un", "10,000 bc"),
      flatdoc("id", "f", "title_un", "1,000,000 stars"),
      flatdoc("id", "g", "title_un", "3,5 apples"),
      flatdoc("id", "h", "title_un", "1,2,3 apples"),
      flatdoc("id", "i", "title_un", "1234,567 apples")}, UpdateMessage::COMMIT).success);
  constexpr std::string_view spacing = R"(,"typos":[100])";
  EXPECT_EQ("abc", ids("20000 leagues", spacing));
  EXPECT_EQ("abc", ids("20,000 leagues", spacing));
  EXPECT_EQ("abc", ids("20 000 leagues", spacing));
  EXPECT_EQ("d", ids("1001 nights", spacing));
  EXPECT_EQ("e", ids("10 000 bc", spacing));
  EXPECT_EQ("f", ids("1000000 stars", spacing));
  EXPECT_EQ("", ids("35 apples", spacing));
  EXPECT_EQ("", ids("123 apples", spacing));
  EXPECT_EQ("", ids("1234567 apples", spacing));
}

// With few results the list goes on, first with any correction and without one of the
// words, then without two.
TEST_F(InstantQueryTest, fewResultsGoOn) {
  helper.indexAll({flatdoc("id", "4", "title_un", "wifi story")}, UpdateMessage::COMMIT);
  auto list = [&](std::string_view q, std::string_view relax) {
    std::string out;
    auto req = type(q, std::format(R"(,"relax":{},"qualifiers":{{"by":{{"fields":["title_un","body_un"]}}}})", relax));
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    for (const auto& doc : req->getDocs()) out += std::get<std::string>(*find(doc, "id"));
    return out;
  };
  struct Case { std::string_view q, first, corrected, oneLess, twoLess; };
  for (const auto& [q, first, corrected, oneLess, twoLess] : std::initializer_list<Case>{
           {"blade replicant wifi", "1", "1", "1", "134"}, {"blade story wifi", "1", "1", "134", "134"},
           {"bladed", "3", "31", "31", "31"}, {"blade", "13", "13", "13", "13"}, {"nosuch blade", "", "", "13", "13"},
           // A required part can supply the scoring match when every free word is omitted.
           {"+blade story wifi", "1", "1", "13", "13"}, {"by:blade story wifi", "1", "1", "13", "13"},
           {"+blade +wifi", "1", "1", "1", "1"}, {"by:blade by:wifi", "1", "1", "1", "1"},
           {"+(blade wifi)", "1", "1", "1", "1"}, {"(blade wifi)", "1", "1", "134", "134"},
           {"\"blade runner\" wifi", "1", "1", "1", "1"}, {"weapons | man blade wifi", "", "", "3", "23"},
           {"blade wifi -runner", "", "", "34", "34"}}) {
    auto sorted = [](std::string ids) { std::ranges::sort(ids); return ids; };
    auto expect = [&](std::string_view ids, std::string_view relax) {
      EXPECT_EQ(sorted(std::string(ids)), sorted(list(q, relax))) << q << " " << relax;
    };
    expect(first, "false");
    expect(first, R"({"typos_below":0,"missing_below":0,"max_missing":1})");
    expect(corrected, R"({"max_missing":0})");
    expect(oneLess, R"({"max_missing":1})");
    for (auto relax : {"true", "{}", R"({"typos_below":20,"missing_below":20,"max_missing":2})"}) expect(twoLess, relax);
    expect(first.empty() ? oneLess : first, R"({"typos_below":1,"missing_below":1})");
    EXPECT_TRUE(list(q, "true").starts_with(first)) << q;
  }
}

// Only one query of a list can say that it has too few results.
TEST_F(InstantQueryTest, whereItCanRelax) {
  auto box = [](std::string_view q, std::string_view relax) {
    return std::format(R"({{"instant_query":{{"q":"{}","fields":["title_un","body_un"],"prefix":false{}{}}}}})",
                       q, relax.empty() ? "" : R"(,"relax":)", relax);
  };
  // The ids of a list, or its error.
  auto list = [&](const std::string& body) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{{},"fields":["id"]}})", body), req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    if (!req->ok()) return std::string(req->errorMsg());
    std::string out;
    for (const auto& doc : req->getDocs()) out += std::get<std::string>(*find(doc, "id"));
    std::ranges::sort(out);
    return out;
  };
  auto refused = [&](const std::string& body, std::string_view why) {
    auto error = list(body);
    EXPECT_TRUE(error.contains(std::format("instant_query 'relax' cannot be on here: {}", why))) << body << ": " << error;
    EXPECT_TRUE(error.contains("Leave 'relax' out")) << error;
  };
  for (std::string_view around : {R"("query":{})", R"("query":{{"boolean":{{"required":[{}],"filter":["*:*"]}}}})"}) {
    auto typed = box("blade wifi", "");
    EXPECT_EQ("13", list(std::vformat(around, std::make_format_args(typed)))) << around;
  }
  for (std::string_view around : {R"("filter":[{}])", R"("query":{{"boolean":{{"optional":[{}]}}}})", R"("query":{{"boolean":{{"filter":[{}]}}}})",
                                  R"("query":{{"boolean":{{"required":["*:*"],"prohibited":[{}]}}}})"}) {
    auto with = [&](std::string box) { return std::vformat(around, std::make_format_args(box)); };
    bool excludes = around.contains("prohibited");
    EXPECT_EQ(excludes ? "23" : "1", list(with(box("blade wifi", "")))) << around;  // all words
    EXPECT_EQ(excludes ? "2" : "13", list(with(box("bladed", "")))) << around;      // any correction
    EXPECT_EQ(excludes ? "12" : "3", list(with(box("bladed", "false")))) << around;
    for (auto q : {"blade wifi", "", "blade"}) {
      for (auto relax : {"true", R"({"typos_below":5,"missing_below":5})", R"({"max_missing":0})"}) refused(with(box(q, relax)), "steps need a path");
    }
  }
  auto two = [&](std::string first, std::string second) {
    return std::format(R"("query":{{"boolean":{{"required":[{},{}]}}}})", first, second);
  };
  EXPECT_EQ("1", list(two(box("blade wifi", ""), box("blade", ""))));
  EXPECT_EQ("13", list(two(box("blade wifi", ""), box("blade", "false"))));
  EXPECT_EQ("13", list(two(box("blade", "false"), box("blade wifi", "true"))));
  EXPECT_EQ("1", list(two(box("blade wifi", "false"), box("blade", "false"))));
  for (auto q : {"blade", "\\\"blade\\\"", ""}) {
    for (auto relax : {"", "true"}) refused(two(box("blade wifi", "true"), box(q, relax)), "the list requires more than one query");
    refused(two(box(q, ""), box("blade wifi", "true")), "the list requires more than one query");
  }
}

// What simple_query finds does not depend on how much there is.
TEST_F(InstantQueryTest, simpleQueryHasNoSteps) {
  EXPECT_EQ(2u, scores(run(R"({"simple_query":{"q":"bladed","fields":["title_un","body_un"],"operator":"and","typos":true}})")).size());
  auto req = run(R"({"simple_query":{"q":"blade wifi","fields":["title_un","body_un"],"operator":"and","typos":true}})");
  EXPECT_EQ(1, req->docList()->row_count);
  auto& root = static_cast<RootOp::Calc*>(req->rootCalc.get())->getOp();
  EXPECT_EQ(0, static_cast<TopDocsReq&>(*root.subOps.at("q")).step->takers);
}

TEST_F(InstantQueryTest, nothingTypedFindsEverything) {
  for (auto q : {"", "  ", "&", "\"", "\"&", "()", "-", "+ | -", "\\"}) EXPECT_EQ("123", ids(q)) << q;
  EXPECT_EQ("1", ids("& runner"));
  EXPECT_EQ("2", ids("(-blade)"));
}

TEST_F(InstantQueryTest, typingFilterValuesNarrowsResults) {
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "year_i", 1979, "price_i", 80, "released_dt", "2009-12-31", "historic_dt", "1500-01-01"),
      flatdoc("id", "b", "year_i", 1982, "price_i", 100, "released_dt", "2010-01-01"),
      flatdoc("id", "c", "year_i", 1983, "price_i", 199, "released_dt", "2012-04-10"),
      flatdoc("id", "d", "year_i", 1991, "price_i", 450, "released_dt", "2012-04-15T10:30:00Z"),
      flatdoc("id", "e", "year_i", 2019, "price_i", 520, "released_dt", "2012-04-16"),
      flatdoc("id", "f", "year_i", 2020, "price_i", 600, "released_dt", "2012-05-01")},
      UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{
    "year":{"fields":["year_i"]},"price":{"fields":["price_i"]},"released":{"fields":["released_dt"]},
    "mixed":{"fields":["year_i","historic_dt"]}})";
  auto found = [&](std::string_view q) {
    std::string hits;
    for (const auto& [id, score] : scores(type(q, settings, true))) hits += id;
    return hits;
  };
  auto narrow = [&](std::string_view start, std::string_view end, std::string_view expected) {
    std::string previous = found(start);
    for (size_t len = start.size() + 1; len <= end.size(); ++len) {
      auto q = end.substr(0, len);
      auto next = found(q);
      EXPECT_TRUE(std::ranges::includes(previous, next)) << q << " " << previous << " -> " << next;
      previous = std::move(next);
    }
    EXPECT_EQ(expected, previous);
  };
  narrow("year:", "year:<1983", "ab");
  narrow("price:100..", "price:100..500", "bcd");
  narrow("released:", "released:2012-04-15", "d");
  narrow("released:2010..", "released:2010..2012-04", "bcde");
  EXPECT_EQ("d", found("released:2012-04-15T1"));
  EXPECT_EQ("", found("year:19 "));
  EXPECT_EQ("", found("year:1984"));  // Exact inside the bounds, even if absent.
  EXPECT_EQ("a", found("mixed:1000..1"));  // Year 1000 precedes the date at epoch tick 1.
}

TEST_F(InstantQueryTest, numericFilterBeginnings) {
  LuxirConfig config;
  config.search.multiterm_min_prefix_length = 3;
  config.search.multiterm_max_expansions = 1;
  config.search.multiterm_max_terms_examined = 1;
  config.search.multiterm_max_postings = 1;
  LuxirNode node(config);
  CollectionHelper limited(node);
  searched = &limited;
  SchemaBuilder schema;
  for (auto field : {"cost", "tiny_cost"}) {
    auto& decimal = schema.field(field);
    decimal.type = api::FieldDef::FieldClass::DECIMAL;
    decimal.scale = 2;
  }
  schema.set(limited.collection());
  ASSERT_TRUE(limited.indexAll({
      flatdoc("id", "a", "price_i", 105, "price_f", 105.75, "price_d", 105.75, "cost", "105.75",
              "tiny_f", 0.54, "tiny_d", 0.54, "tiny_cost", ".54", "tag_s", "1bag"),
      flatdoc("id", "b", "price_i", 190, "price_f", 190.55, "price_d", 190.55, "cost", "190.55",
              "tiny_f", 0.62, "tiny_d", 0.62, "tiny_cost", ".62"),
      flatdoc("id", "c", "price_i", 250, "price_f", 250.5, "price_d", 250.5, "cost", "250.50", "tag_s", "1*")},
      UpdateMessage::COMMIT).success);

  using Reading = api::TypedValue::Reading;
  auto check = [&](std::string_view fields, std::string_view text, std::string_view want, Reading reading) {
    SCOPED_TRACE(::testing::Message() << fields << " " << text);
    auto req = type(std::format("n:{}", text), std::format(R"(,"relax":false,"qualifiers":{{
        "n":{{"fields":[{}],"filter":true}}}})", fields), true);
    ASSERT_OK(req);
    auto values = req->docList()->typed_values;
    if (reading == Reading::AS_TYPED) {
      EXPECT_TRUE(values.empty());
    } else {
      ASSERT_EQ(1u, values.size());
      EXPECT_EQ(reading, values.front().reading);
    }
    std::string hits;
    for (const auto& [id, score] : scores(std::move(req))) hits += id;
    EXPECT_EQ(want, hits);
  };
  for (auto field : {R"("price_i")", R"("price_f")", R"("price_d")", R"("cost")"}) {
    check(field, "1", "ab", Reading::BEGINNING);
    check(field, "19", "b", Reading::BEGINNING);
    check(field, "19 ", "", Reading::NOT_FOUND);
    check(field, "19*", "b", Reading::AS_TYPED);
    check(field, "160", "", Reading::BEGINNING);
    check(field, "10..19", "ab", Reading::BEGINNING);
    check(field, "<19", "ab", Reading::BEGINNING);
    check(field, "-", "abc", Reading::LEFT_OUT);
    check(field, ".", "abc", Reading::LEFT_OUT);
  }
  for (auto field : {R"("price_f")", R"("price_d")", R"("cost")"}) {
    check(field, "19.", "", Reading::BEGINNING);
    check(field, "+19", "b", Reading::BEGINNING);
  }
  for (auto field : {R"("tiny_f")", R"("tiny_d")", R"("tiny_cost")"}) {
    check(field, ".5", "a", Reading::BEGINNING);
    check(field, ".54", "a", Reading::AS_TYPED);
  }
  check(R"("price_i","tag_s")", "1*", "abc", Reading::AS_TYPED);
  check(R"("absent_d")", "19", "", Reading::BEGINNING);
}

TEST_F(InstantQueryTest, typedFilterValuesReportWhatChanged) {
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "title_un", "caf\u00e9", "year_i", 1982, "price_i", 100,
              "offset_i", -1982, "active_b", false, "released_dt", "2012-04-15"),
      flatdoc("id", "b", "title_un", "caf\u00e9", "year_i", 1990, "price_i", 400, "offset_i", -1990,
              "active_b", true, "released_dt", "2012-05-01"),
      flatdoc("id", "c", "year_i", 2019, "price_i", 600, "offset_i", -2019, "short_i", 19)},
      UpdateMessage::COMMIT).success);
  using Reading = api::TypedValue::Reading;
  constexpr std::string_view settings = R"(,"relax":false,"typos":false,"spacing":false,"qualifiers":{
    "year":{"fields":["year_i"]},"price":{"fields":["price_i"]},"released":{"fields":["released_dt"]},
    "offset":{"fields":["offset_i"]},"active":{"fields":["active_b"]},
    "pooled":{"fields":["year_i","short_i"]},"unused":{"fields":["year_i","absent_i"]},
    "mixed":{"fields":["year_i","title_un"],"filter":true}})";
  auto check = [&](std::string_view q, std::string_view ids, Reading reading = Reading::AS_TYPED,
                   int start = 0, int end = 0, std::string_view options = "") {
    SCOPED_TRACE(q);
    auto req = type(q, std::string(settings) + std::string(options), true);
    ASSERT_OK(req);
    ASSERT_NE(nullptr, req->docList());
    auto values = req->docList()->typed_values;
    if (reading == Reading::AS_TYPED) {
      EXPECT_TRUE(values.empty());
    } else {
      ASSERT_EQ(1u, values.size());
      EXPECT_EQ(reading, values.front().reading);
      EXPECT_EQ(start, values.front().start);
      EXPECT_EQ(end, values.front().end);
      EXPECT_EQ(q.substr(0, q.find(':')).substr(q.find_first_not_of("-(")), values.front().name);
    }
    std::string hits;
    for (const auto& [id, score] : scores(std::move(req))) hits += id;
    EXPECT_EQ(ids, hits);
  };
  check("year:19", "ab", Reading::BEGINNING, 5, 7);
  check("year:1982", "a");
  check("pooled:19", "c");
  check("unused:19", "ab", Reading::BEGINNING, 7, 9);  // no document has the second field
  check("offset:-19", "ab", Reading::BEGINNING, 7, 10);
  check("active:F", "a", Reading::BEGINNING, 7, 8);
  check("year:19.", "ab", Reading::BEGINNING, 5, 8);  // on the way to 19..
  check("released:2012-05.", "b");
  check("released:2012-04-1.", "a", Reading::BEGINNING, 9, 19);
  check("active:false", "a");
  check("year:<1900", "");
  check("price:100..5", "abc", Reading::OPEN_END, 11, 12);
  check("released:2012-04..2010", "ab", Reading::OPEN_END, 18, 22);
  check("released:\"2012-04-1", "a", Reading::BEGINNING, 9, 19);
  check("released:\"2012-04-1\"", "");
  check("year:", "123abc", Reading::LEFT_OUT, 5, 5);
  check("year:>", "123abc", Reading::LEFT_OUT, 5, 6);
  check("year:-", "123abc", Reading::LEFT_OUT, 5, 6);
  check("-year:>", "123abc", Reading::LEFT_OUT, 6, 7);
  check("released:2012-13", "123abc", Reading::LEFT_OUT, 9, 16);
  check("year:> runner", "");
  check("mixed:> runner", "1");  // The text analyzer ignores the punctuation.
  check("mixed:weapons runner", "");
  check("-(year:19)", "123abc", Reading::NOT_FOUND, 7, 9);
  check("-(price:100..5)", "123abc");
  check("year:19", "", Reading::NOT_FOUND, 5, 7, R"(,"prefix":false)");
  check("year:>", "", Reading::AS_TYPED, 0, 0, R"(,"prefix":false)");

  auto middle = type("runner | year:> | weapons", std::string(settings) + R"(,"caret":15)", true);
  ASSERT_OK(middle);
  ASSERT_EQ(0, middle->docList()->row_count);
  ASSERT_EQ(1u, middle->docList()->typed_values.size());
  EXPECT_EQ(Reading::LEFT_OUT, middle->docList()->typed_values.front().reading);
  EXPECT_TRUE(renderSearchResponseBody(middle->responses.front()->proto).contains(R"("reading":"left_out")"));

  constexpr std::string_view first = R"({"instant_query":{"q":"cafe year:19","fields":["title_un"],
      "qualifiers":{"year":{"fields":["year_i"]}}}})";
  constexpr std::string_view second = R"({"instant_query":{"q":"offset:-19","fields":["title_un"],
      "relax":false,"qualifiers":{"offset":{"fields":["offset_i"]}}}})";
  auto selected = run(std::format(R"({{"boolean":{{"required":[{},{}]}}}})", first, second));
  ASSERT_OK(selected);
  ASSERT_NE(nullptr, selected->docList());
  ASSERT_EQ(1u, selected->docList()->typed_values.size());
  EXPECT_EQ("year", selected->docList()->typed_values.front().name);
}

TEST_F(InstantQueryTest, typedFilterValuesAreInFirstBatch) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "title_un", "caf\u00e9", "year_i", 1982),
                               flatdoc("id", "b", "title_un", "caf\u00e9", "year_i", 1990)},
                              UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  auto& list = req->collection("main").topDocs("q").fields({"id"}).limit(-1).batchSize(1);
  ASSERT_TRUE(api::read_json(list.rawQuery(), R"({"instant_query":{
    "q":"caf\u00e9 year:\\1\\9","fields":["title_un"],"relax":false,"qualifiers":{"year":{"fields":["year_i"]}}
  }})", list.mr()));
  req->execute();
  ASSERT_OK(req);
  auto& first = req->responses.front()->proto;
  ASSERT_EQ(1, req->docList()->row_count);
  EXPECT_EQ(2u, req->getAllDocs().size());
  constexpr auto json = R"("typed_values":[{"start":10,"end":14,"name":"year","reading":"beginning"}])";
  EXPECT_TRUE(renderSearchResponseBody(first).contains(json));
  for (size_t i = 1; i < req->responses.size(); ++i) {
    EXPECT_FALSE(renderSearchResponseBody(req->responses[i]->proto).contains("typed_values"));
  }
  DocLinesState state;
  std::string marker;
  auto runs = renderDocRuns(first);
  ASSERT_EQ(1u, runs.size());
  EXPECT_TRUE(frameDocRun(runs.front(), state, {}, marker));
  EXPECT_TRUE(marker.contains(json));
  std::vector<std::byte> wire;
  ASSERT_TRUE(api::encode(*req->docList(), wire));
  api::DocList decoded;
  std::pmr::monotonic_buffer_resource memory;
  ASSERT_TRUE(api::decode(decoded, api::copyToPaddedInput(wire, memory), memory));
  ASSERT_EQ(1u, decoded.typed_values.size());
  const auto& value = decoded.typed_values.front();
  EXPECT_EQ(10, value.start);
  EXPECT_EQ(14, value.end);
  EXPECT_EQ("year", value.name);
  EXPECT_EQ(api::TypedValue::Reading::BEGINNING, value.reading);
}

TEST_F(InstantQueryTest, minusOfAWord) {
  helper.indexAll({flatdoc("id", "4", "title_un", "brass fitting 10an", "sku_s", "-10an", "price_f", -0.1),
                   flatdoc("id", "5", "price_f", 0.1)}, UpdateMessage::COMMIT);
  EXPECT_EQ("4", ids("-10an fitting"));
  EXPECT_EQ("4", ids("fitting -10an"));
  EXPECT_EQ("4", ids("fitting (-10an)"));
  EXPECT_EQ("13", ids(" -blade"));
  // Elsewhere it is a sign, and always before something that only a syntax has.
  EXPECT_EQ("2", ids("man -blade"));
  EXPECT_EQ("2345", ids("-\"blade runner\""));
  EXPECT_EQ("2345", ids("-title_un:blade", R"(,"qualifiers":["title_un"])"));
  EXPECT_EQ("", ids("-nosuch:blade"));  // no name, so a word
  EXPECT_EQ("12345", ids("-nosuch:(blade)"));  // without documents that have both
  EXPECT_EQ("1245", ids("-weap*"));
  // It belongs to the value of a string.
  EXPECT_EQ("4", scores(run(R"({"instant_query":{"fields":["sku_s"]}})", "-10an")).begin()->first);
  EXPECT_TRUE(scores(run(R"({"instant_query":{"fields":["sku_s"]}})", "10an")).empty());
  EXPECT_EQ("4", ids("price:(-.1)", R"(,"qualifiers":{"price":{"fields":["price_f"]}})"));
}

TEST_F(InstantQueryTest, anOpenExclusionGroupExcludesBothAlternatives) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "4", "title_un", "fug"),
                             flatdoc("id", "5", "title_un", "fugitive")}, UpdateMessage::COMMIT).success);
  auto simple = run(R"({"simple_query":{"q":"-(blade | fug","fields":["title_un","body_un"],"operator":"and"}})");
  auto instant = scores(type("-(blade | fug", "", true));
  auto asTyped = scores(std::move(simple));
  for (const auto* found : {&asTyped, &instant}) {
    EXPECT_EQ(2u, found->size());
    EXPECT_TRUE(found->contains("2"));
    EXPECT_TRUE(found->contains("5"));
  }
  EXPECT_EQ(instant, scores(type("-(blade | fug)", "", true)));
}

TEST_F(InstantQueryTest, typingTheGuideQuery) {
  helper.clear();
  helper.collection().setSchema(Schema::createDefaultSchema(true));
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "blade", "title_name", "Blade Runner", "cast_names", "Harrison Ford", "genre_s", "thriller"),
      flatdoc("id", "fugitive", "title_name", "The Fugitive", "cast_names", "Harrison Ford", "genre_s", "thriller"),
      flatdoc("id", "drama", "title_name", "The Fugitive", "cast_names", "Harrison Ford", "genre_s", "drama"),
      flatdoc("id", "other", "title_name", "Blade Runner", "cast_names", "Ryan Gosling", "genre_s", "thriller")},
      UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"({"instant_query":{"fields":["title_name","cast_names"],
      "qualifiers":{"genre":{"fields":["genre_s"],"filter":true},"actor":{"fields":["cast_names"]}},
      "relax":{"max_missing":2}}})";
  constexpr std::string_view q = R"((blaed | fugitve) -genre:drama actor:"harrison fo)";
  for (size_t n = 0; n <= q.size(); n++) {
    auto typed = q.substr(0, n);
    SCOPED_TRACE(typed);
    auto hits = scores(run(settings, typed, true));
    if (typed == "(blaed | fugitve" || typed == q) {
      EXPECT_TRUE(hits.contains("blade"));
      EXPECT_TRUE(hits.contains("fugitive"));
    }
    if (typed.ends_with("-genre:drama") || typed == q) {
      EXPECT_FALSE(hits.contains("drama"));
    }
    if (typed == q) {
      EXPECT_EQ(2u, hits.size());
    }
  }
}

TEST_F(InstantQueryTest, pointInsideAWord) {
  helper.indexAll({
      flatdoc("id", "4", "title_un", "c. e. brock"), flatdoc("id", "5", "title_un", "c.e. brock"),
      flatdoc("id", "6", "title_un", "ce brock"), flatdoc("id", "7", "title_un", "c brock"),
      flatdoc("id", "8", "title_un", "f.b.i. agent"), flatdoc("id", "9", "title_un", "fbi agent")},
      UpdateMessage::COMMIT);
  for (auto typos : {"", R"(,"typos":false)"}) {
    for (auto q : {"c.e. brock", "c.e brock", "c-e brock"}) EXPECT_EQ("456", ids(q, typos)) << q;
  }
  EXPECT_EQ("89", ids("f.b.i agent"));
  EXPECT_EQ("89", ids("f.b.i agent", R"(,"typos":false)"));
  EXPECT_EQ("8", ids("f.b.i agent", R"(,"typos":false,"spacing":false)"));
  // A document counts as much as if only the other one were typed.
  auto text = [&](std::string_view q) { return scores(type(q, R"(,"proximity":false)")); };
  EXPECT_EQ(text("ce")["6"], text("c.e")["6"]);
  EXPECT_EQ(text("c-e")["4"], text("c.e")["4"]);

  // One word over a point is replaced and corrected as any other.
  helper.indexAll({flatdoc("id", "a", "title_un", "amazon.com"), flatdoc("id", "b", "title_un", "amazin things"),
                   flatdoc("id", "c", "title_un", "com port")}, UpdateMessage::COMMIT);
  float exact = text("amazon.com")["a"];
  for (auto q : {"amazom.com", "amazin.com"}) {
    EXPECT_EQ("a", ids(q)) << q;
    EXPECT_EQ(exact, text(q)["a"]) << q;
  }
}

// A point is an apostrophe to an index that has them the other way round, and
// that one is not read as a hyphen.
TEST_F(InstantQueryTest, pointIsTheBetterOfTwoReadings) {
  static constexpr std::string_view WORDS[] = {"c", "e", "ce", "d", "amazon", "amazin", "amazom", "com", "con", "brock", "block"};
  std::mt19937_64 rng(31);
  auto word = [&] { return std::string(WORDS[rng() % std::size(WORDS)]); };
  auto with = [](std::string text, char point, char apostrophe) {
    for (char& c : text) c = c == '.' ? point : c == '\'' ? apostrophe : c;
    return text;
  };
  std::vector<Doc> docs;
  for (int i = 0; i < 90; i++) {  // which one list can hold
    std::string title, body;
    for (auto* text : {&title, &body}) {
      for (size_t n = 1 + rng() % 5; n > 0; n--) *text += word() + std::array{"", " ", " ", ".", ".", "-", "'"}[rng() % 7];
    }
    // Where only spaces divide, nothing has a hyphen, or the second reading would find it.
    std::string whole = rng() % 2 ? title : body;
    std::ranges::replace(whole, '-', '.');
    docs.push_back(flatdoc("id", std::format("r{}", i), "a_un", title, "b_un", body, "w_wl", whole,
                           "c_un", with(title, '\'', '.'), "d_un", with(body, '\'', '.'), "x_wl", with(whole, '\'', '.')));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);
  size_t bothReadings = 0;
  for (int round = 0; round < 1000; round++) {
    std::string q = word() + "." + word();
    if (rng() % 4 == 0) q += "." + word();
    if (rng() % 3 == 0) q += "-" + word();
    if (rng() % 3 > 0) q += " " + word();
    if (rng() % 3 == 0) q = word() + " " + q;
    std::string settings = std::array{"", R"(,"typos":[3,5])", R"(,"typos":false)"}[rng() % 3];
    if (rng() % 3 == 0) settings += R"(,"operator":"or")";
    if (rng() % 2 == 0) settings += R"(,"tie":0.4)";
    // In one step. Corrections can be free if a first step finds nothing, as one reading alone may.
    auto of = [&](std::string_view fields, const std::string& text) {
      return scores(run(std::format(R"({{"instant_query":{{"fields":[{}],"proximity":false,
          "relax":{{"typos_below":"always","max_missing":0}}{}}}}})", fields, settings), text));
    };
    bool wholes = rng() % 2 == 0;
    std::string_view fields = wholes ? R"("a_un","b_un","w_wl")" : R"("a_un","b_un")";
    auto expected = of(wholes ? R"("c_un","d_un","x_wl")" : R"("c_un","d_un")", with(q, '\'', '\''));
    for (const auto& [id, score] : of(fields, with(q, '-', '\''))) {
      auto [at, only] = expected.try_emplace(id, score);
      bothReadings += !only;
      at->second = std::max(at->second, score);
    }
    auto actual = of(fields, q);
    for (const auto& [id, score] : actual) EXPECT_EQ(expected[id], score) << id << ": " << q << settings;
    ASSERT_EQ(expected.size(), actual.size()) << q << settings;
    ASSERT_FALSE(HasFailure());
  }
  EXPECT_GT(bothReadings, 1000u);
}

// Where all of it is a word somewhere, each part is as typed, so another word for
// one of them costs. Over a point it says nothing about any part.
TEST_F(InstantQueryTest, partOfAWordThatExists) {
  auto score = [&](std::string whole, std::string_view q) {
    helper.indexAll({flatdoc("id", "4", "title_un", "kilo lima zebra"), flatdoc("id", "5", "tag_wl", whole)}, UpdateMessage::COMMIT);
    return scores(run(R"({"instant_query":{"fields":["title_un","tag_wl"],"proximity":false}})", q))["4"];
  };
  float nowhere = score("x", "kilo-lima-zebro");
  float costly = score("kilo-lima-zebro", "kilo-lima-zebro");
  EXPECT_LT(0, costly);
  EXPECT_LT(costly, nowhere);
  for (auto q : {"kilo.lima-zebro", "kilo-lima.zebro", "kilo.lima.zebro"}) {
    EXPECT_EQ(nowhere, score("x", q)) << q;
    EXPECT_EQ(nowhere, score(q, q)) << q;
  }
}

TEST_F(InstantQueryTest, anUnfinishedSplitWalksBeyondItsSample) {
  std::vector<Doc> docs;
  constexpr int32_t n = 36'000;
  for (int32_t i = 0; i < n; i++) {
    auto text = i % 13 == 0 ? "blade runner" :
        i % 11 == 0 ? "blade long runner" : "blade in a long story";
    docs.push_back(flatdoc("id", std::to_string(100 + i), "title_un", text));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  constexpr auto exact = R"({"match_phrase_prefix":{"field":"title_un","text":"blade ru"}})";
  constexpr auto split = R"({"instant_query":{"q":"bladeru","fields":["title_un"],"typos":[100]}})";
  for (auto query : {exact, split}) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").limit(0).countLimit();
    std::string error;
    ASSERT_TRUE(api::read_json(top.rawQuery(), query, top.mr(), &error)) << error;
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(1 + (n + 12) / 13, req->docList()->found);
  }
  auto expected = scores(run(exact));
  auto actual = scores(run(split, {}, true));
  EXPECT_EQ(expected.size(), actual.size());
  for (const auto& [id, score] : expected) EXPECT_TRUE(actual.contains(id)) << id;

  // The positional reader in the large segment is forward-only.
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = *std::ranges::max_element(reader->segments(), {}, [](auto& s) { return s.maxDoc(); });
  ASSERT_GT(segment.maxDoc(), 32768);
  MemPool pool;
  Query::Context context(pool, *reader);
  std::array places{TypedWords::Place{}};
  std::array fields{TypedWords::Field{"title_un"}};
  std::array words{TypedWords::Word{.form = "bladeru", .unfinished = true}};
  TypedWords typed{places, fields, words};
  typed.rules.loosest = Reading::SPACING;
  typed.rules.replaceMissing = false;
  TypoQuery query(typed, 0.0f, 0);
  auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
  ASSERT_NE(nullptr, supplier);
  auto* plan = supplier->resolve(pool, Query::PlanContext::fromLeadCost(n, Query::ExecutionUse::MATCH_WINDOWS));
  EXPECT_FALSE(plan->supportsReset());
}

TEST_F(InstantQueryTest, openQuoteIsAPhraseToTheEnd) {
  EXPECT_EQ("1", ids("\"blade runner"));
  EXPECT_EQ("", ids("\"runner blade"));
  EXPECT_EQ("", ids("\"blaed runner"));
  EXPECT_EQ("1", ids("story title_un:\"blade runner", R"(,"qualifiers":["title_un"])"));
  EXPECT_EQ("23", ids("-\"blade runner"));
  EXPECT_EQ("3", ids("(weapons \"the story of) a"));
  EXPECT_EQ("1", ids("runner\" blade"));  // as in simple_query no quote can open there
  constexpr auto exactLetters = R"(,"typos":false,"spacing":false,"relax":false)";
  EXPECT_TRUE(scores(type("((blade run", exactLetters, true)).contains("1"));
  EXPECT_TRUE(scores(type("((blade run))", exactLetters, true)).empty());
  EXPECT_TRUE(scores(type("(\"blade run", exactLetters, true)).contains("1"));
  EXPECT_TRUE(scores(type("(\"blade run\")", exactLetters, true)).empty());
}

TEST_F(InstantQueryTest, unicodePhraseDelimiters) {
  EXPECT_EQ("1", ids("title_un:\u201Dblade runner\u201C", R"(,"qualifiers":["title_un"])"));
  EXPECT_EQ("23", ids("-\uFF02blade runner\""));
  EXPECT_TRUE(scores(type("\u201Cblade run", R"(,"caret":10)", true)).contains("1"));
  EXPECT_TRUE(scores(type("\u201Cblade run\u201D", R"(,"caret":11)", true)).empty());
  constexpr auto exact = R"(,"caret":19,"typos":false,"spacing":false)";
  EXPECT_TRUE(scores(type("\u00ABblade runner\u00BB repl", exact, true)).contains("1"));
}

TEST_F(InstantQueryTest, theLastWordOfAnOpenQuoteCanComplete) {
  helper.indexAll({flatdoc("id", "4", "title_un", "blade red runner"),
                   flatdoc("id", "5", "title_un", "blade running")},
                   UpdateMessage::COMMIT);
  auto found = [&](std::string_view q, std::string_view settings = "") {
    return scores(run(std::format(R"({{"instant_query":{{"fields":["title_un"]{}}}}})", settings), q, true));
  };
  const auto prefix = found("\"blade run");
  EXPECT_EQ(prefix, found("\"\x02 blade run"));
  EXPECT_EQ(found("\"blade "), found("\"blade\x03"));
  EXPECT_EQ(2u, prefix.size());
  EXPECT_TRUE(prefix.contains("1"));
  EXPECT_TRUE(prefix.contains("5"));
  EXPECT_TRUE(found("\"blade rnne").empty());  // no correction inside the phrase
  EXPECT_TRUE(found("\"bladeru").empty());    // no split inside the phrase
  EXPECT_EQ(3u, found("\"blade ").size());
  EXPECT_TRUE(found("\"blade run", R"(,"prefix":false)").empty());
  EXPECT_TRUE(found("\"blade run\"", R"(,"caret":10)").empty());
  EXPECT_TRUE(found("\"blade run", R"(,"caret":0)").empty());
  EXPECT_EQ(found("blad", R"(,"typos":false)"), found("\"blad"));
  EXPECT_EQ(found("blade", R"(,"typos":false)"), found("\"blade"));
  auto both = [&](std::string_view q) {
    return scores(run(R"({"instant_query":{"fields":["title_un^1.3","body_un^0.7"],"tie":0.43,"typos":false}})", q, true));
  };
  EXPECT_EQ(both("blad"), both("\"blad"));
  EXPECT_TRUE(found("\"blade r").contains("1"));
  std::vector<Doc> docs;
  for (int i = 0; i < 60; i++) docs.push_back(flatdoc("id", std::to_string(10 + i), "title_un", std::format("other run{:02}", i)));
  docs.push_back(flatdoc("id", "70", "title_un", "blade runzz"));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  EXPECT_TRUE(found("\"blade run").contains("70"));
}

TEST_F(InstantQueryTest, openPhraseAcrossWindowsRanksItsWords) {
  std::vector<Doc> docs;
  for (int i = 0; i < 10'000; i++) {
    auto text = i % 83 == 0 ? "red red fox red red fog" :
        i % 7 == 0 ? "red red fox" : i % 3 == 0 ? "red fox red" : "red red rock";
    docs.push_back(flatdoc("id", std::to_string(100 + i), "title_un", text));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto phrase = scores(run(R"({"match_phrase_prefix":{"field":"title_un","text":"red red fo"}})"));
  constexpr auto open = R"({"instant_query":{"fields":["title_un"],"typos":false,"spacing":false,"relax":false}})";
  auto strict = run(open, "red red fo", true);
  ASSERT_OK(strict);
  auto expected = ranked(*strict);
  std::erase_if(expected, [&](const auto& hit) { return !phrase.contains(hit.first); });
  ASSERT_GT(expected.size(), 10u);
  for (int64_t count : {0, -1}) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").fields({"id"}).getScores().limit(10).countLimit(count);
    std::string error;
    ASSERT_TRUE(api::read_json(top.rawQuery(), open, top.mr(), &error)) << error;
    std::get<api::InstantQuery>(top.rawQuery().kind).q = "\"red red fo";
    req->execute();
    ASSERT_OK(req);
    EXPECT_TRUE(std::ranges::equal(std::span(expected).first(10), ranked(*req)));
    if (count < 0) {
      EXPECT_EQ((int64_t)expected.size(), req->docList()->found);
    }
  }
}

TEST_F(InstantQueryTest, openQuoteRanksWithTheTitleEvenWhenTheBodyQualifies) {
  helper.clear();
  std::string body = "one two three four five six seven eight nine ten turn right eleven twelve thirteen";
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "body", "title_un", "one two three", "body_un", body),
                               flatdoc("id", "title", "title_un", "turn then right", "body_un", body)},
                              UpdateMessage::COMMIT).success);
  auto req = run(R"({"instant_query":{"fields":["title_un^4","body_un"],"proximity":false,"relax":false}})", "\"turn ri", true);
  ASSERT_OK(req);
  auto hits = ranked(*req);
  ASSERT_EQ(2u, hits.size());
  EXPECT_EQ("title", hits[0].first);
  EXPECT_EQ("body", hits[1].first);
  // Both qualify in the body. Each term occurs once and each field is at
  // its average length. The title wins both places at weight 4 and df 1.
  EXPECT_NEAR(2 * 4 * std::log(2.0) / 2.2, std::bit_cast<float>(hits[0].second), 1e-6);
  EXPECT_NEAR(2 * std::log1p(0.5 / 2.5) / 2.2, std::bit_cast<float>(hits[1].second), 1e-6);
}

TEST_F(InstantQueryTest, openQuoteMatchesFilteredStrictTypedScores) {
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  auto& cache = luxirNode->getWordRows();
  auto restoreCache = scope_guard([&, limit = cache.limit()] { cache.setMaxBytes(limit); });
  cache.setMaxBytes(0);
  SearchOverridesGuard restoreRoute(TopDocsReq::disableOpenQuoteTryForTests);
  auto& rng = LuxirTest::rng;
  constexpr std::array vocabulary{"the", "there", "to", "and", "three", "therefore", "other", "throw"};
  auto words = [&](size_t n) {
    std::string text;
    while (n-- > 0) {
      if (!text.empty()) text += ' ';
      text += vocabulary[rng() % vocabulary.size()];
    }
    return text;
  };
  std::vector<std::string> deleted;
  for (int segment = 0; segment < 4; ++segment) {
    std::vector<Doc> docs;
    for (int i = 0; i < 96; ++i) {
      auto id = std::to_string(96 * segment + i);
      docs.push_back(flatdoc("id", id, "title_un", words(4 + rng() % 7), "body_un", words(8 + rng() % 23),
                             "views_i", (int64_t)(rng() % 90), "tag_s", i % 3 == 0 ? "keep" : "other"));
      if (i % 13 == 0) deleted.push_back(std::move(id));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteByIds(deleted, UpdateMessage::COMMIT).success);
  constexpr auto typed = R"({"instant_query":{"fields":[{"field":"title_un","weight":2,"proximity":{"completions":true}},
      "body_un^0.7"],"tie":0.3,"typos":false,"spacing":false,"relax":false,"optional_between":[],
      "popularity":{"field":"views_i","reference":23},"factors":{"whole_word":1.4}}})";
  auto page = [&](std::string_view text, int64_t offset, bool walk, bool filter, int limit = 10, int count = 0,
                  bool facet = false) {
    TopDocsReq::disableOpenQuoteTryForTests = walk;
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").profile().topDocs("q").fields({"id"}).getScores().limit(limit).offset(offset);
    if (count != 0) top.countLimit(count);
    EXPECT_TRUE(api::read_json(top.rawQuery(), typed, top.mr()));
    std::get<api::InstantQuery>(top.rawQuery().kind).q = text;
    if (filter) top.matchFilter("tag_s", "keep");
    if (facet) top.facet("tags", "tag_s");
    req->execute();
    return req;
  };
  size_t rejected = 0, accepted = 0, triedCold = 0, triedWarm = 0;
  for (size_t finished = 0; finished <= 3; ++finished) {
    if (finished == 2) {
      cache.setMaxBytes(1 << 20);
      auto& readers = writer->snapshots.readers;
      constexpr std::array fields{"title_un", "body_un"};
      for (auto field : fields) readers.wordRows->prime("", field);
      auto reader = readers.getReader();
      readers.wordRows->opened(*reader);
      cache.waitIdle();
      TestReadScope reads;
      WordRowsSearch tables;
      auto& segment = reader->segments().front();
      for (auto field : fields) {
        const auto* record = reader->field(field).at(segment);
        ASSERT_NE(nullptr, record);
        EXPECT_NE(nullptr, tables.find(*reader, segment, *record, 1));
      }
    }
    for (size_t letters = 1; letters <= 3; ++letters) {
      for (int trial = 0; trial < 4; ++trial) {
        std::string quote = finished ? words(finished) + " " : "";
        auto begun = std::string_view(vocabulary[rng() % vocabulary.size()]);
        quote += begun.substr(0, letters);
        std::string before = trial % 2 ? words(1 + rng() % 2) + " " : "";
        SCOPED_TRACE(before + "\"" + quote);
        auto membership = run(std::format(R"({{"boolean":{{"optional":[
            {{"match_phrase_prefix":{{"field":"title_un","text":"{0}"}}}},
            {{"match_phrase_prefix":{{"field":"body_un","text":"{0}"}}}}]}}}})", quote));
        auto phrase = scores(std::move(membership));
        auto strict = run(typed, before + quote, true);
        TopDocsReq::disableOpenQuoteTryForTests = true;
        auto quoted = run(typed, before + "\"" + quote, true);
        ASSERT_OK(strict);
        ASSERT_OK(quoted);
        auto expected = ranked(*strict);
        rejected += std::erase_if(expected, [&](const auto& hit) { return !phrase.contains(hit.first); });
        accepted += expected.size();
        EXPECT_EQ(expected, ranked(*quoted));

        std::string text = before + '"' + quote;
        if (trial == 3) text += "\" " + words(1);
        auto fast = page(text, trial, false, trial % 2 != 0);
        auto walk = page(text, trial, true, trial % 2 != 0);
        ASSERT_OK(fast);
        ASSERT_OK(walk);
        EXPECT_EQ(ranked(*walk), ranked(*fast));
        EXPECT_FALSE(fast->docList()->found.has_value());
        EXPECT_FALSE(walk->docList()->found.has_value());
        if (trial != 3) {
          auto counted = page(text, trial + 1, false, trial % 2 != 0, 10, -1, true);
          auto walked = page(text, trial + 1, true, trial % 2 != 0, 10, -1, true);
          ASSERT_OK(counted);
          ASSERT_OK(walked);
          expectSameList(*walked->docList(), *counted->docList(), "tags");
        }
        if (trial == 1) {
          auto exact = page(text, 0, true, true, 0, -1);
          ASSERT_OK(exact);
          ASSERT_TRUE(exact->docList()->found);
          for (auto [limit, count] : {std::pair{0, -2}, {10, -1}, {10, -2}, {10, 5}}) {
            auto counted = page(text, 0, false, true, limit, count);
            auto walked = page(text, 0, true, true, limit, count);
            ASSERT_OK(counted);
            ASSERT_OK(walked);
            EXPECT_EQ(ranked(*walked), ranked(*counted));
            const auto& found = *counted->docList();
            EXPECT_FALSE(found.found_estimated);
            EXPECT_EQ(found.found_gte ? count : *exact->docList()->found, found.found);
            if (limit == 0) { EXPECT_TRUE(openQuoteDetail(*counted).empty()); }
          }
        }
        auto detail = openQuoteDetail(*fast);
        if (trial == 3) {
          EXPECT_TRUE(detail.empty());
        } else {
          (finished < 2 ? triedCold : triedWarm) += !detail.empty();
        }
      }
    }
  }
  EXPECT_GT(rejected, 0u);
  EXPECT_GT(accepted, 0u);
  EXPECT_GT(triedCold, 0u);
  EXPECT_GT(triedWarm, 0u);
}

TEST_F(InstantQueryTest, explicitPrefixOffWinsWhenAFieldIsNamedTwice) {
  auto with = [&](std::string_view fields, std::string_view text) {
    return scores(run(std::format(R"({{"instant_query":{{"fields":[{}],"typos":false}}}})", fields), text, true));
  };
  EXPECT_TRUE(with(R"("title_un")", "runn").contains("1"));
  for (auto fields : {R"("title_un",{"field":"title_un","prefix":false})",
                      R"({"field":"title_un","prefix":false},"title_un")"}) {
    EXPECT_TRUE(with(fields, "runn").empty());
    EXPECT_TRUE(with(fields, "runner").contains("1"));
  }
}

TEST_F(InstantQueryTest, orderOfTheFieldsIsTheirWeight) {
  helper.indexAll({flatdoc("id", "4", "title_un", "blade", "tag_s", "k"), flatdoc("id", "5", "body_un", "blade", "tag_s", "j"),
                   flatdoc("id", "6", "title_un", "k", "body_un", "j", "tag_s", "blade")}, UpdateMessage::COMMIT);
  for (auto q : {"blade", "\"blade\"", "blad*"}) {
    auto of = [&](std::string_view fields) {
      return scores(run(std::format(R"({{"instant_query":{{"fields":[{}],"tie":1}}}})", fields), q));
    };
    auto named = [&](std::string_view fields) {
      return scores(type(std::format("by:{}", q), std::format(R"(,"tie":1,"qualifiers":{{"by":{{"fields":[{}]}}}})", fields)));
    };
    auto both = [&](std::string_view fields) {
      auto out = of(fields);
      EXPECT_EQ(out, named(fields)) << q << fields;
      return out;
    };
    auto ordered = both(R"("body_un","title_un","tag_s")");
    EXPECT_EQ(5u, ordered.size());
    EXPECT_EQ(both(R"("body_un^1","title_un^0.33333334","tag_s^0.2")"), ordered);
    EXPECT_EQ(both(R"("body_un","body_un","title_un","body_un","tag_s")"), ordered);
    auto written = both(R"("body_un^1","title_un^1","tag_s^3")");
    EXPECT_EQ(written, both(R"("body_un","title_un","tag_s^3")"));
    for (auto id : {"4", "6"}) EXPECT_LT(ordered[id], written[id]) << q;
  }
}

// Explain says which weights were used, also where the request has none.
TEST_F(InstantQueryTest, explainShowsTheWeights) {
  auto notes = [&](std::string_view q) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q");
    EXPECT_TRUE(api::read_json(top.rawQuery(), R"({"instant_query":{"fields":["title_un","body_un"],"prefix":false,
        "optional_between":["and","x-y"]}})", top.mr()));
    std::get<api::InstantQuery>(top.rawQuery().kind).q = q;
    return helper.getSearchEngine().explain(req->rawRequest(), {}).notes;
  };
  EXPECT_TRUE(std::ranges::contains(notes("\"blade runner\""), std::string("instant_query fields: title_un^1, body_un^0.33333334")));
  EXPECT_TRUE(std::ranges::contains(notes("blade wi-fi"), std::string("instant_query typos: blade wi-fi in title_un^1, body_un^0.33333334")));
  EXPECT_TRUE(std::ranges::contains(notes("blade and wi-fi"), std::string("instant_query optional between their neighbors: and, factor 0.96 for each one that is missing")));
  EXPECT_TRUE(std::ranges::contains(notes("blade"), std::string("instant_query optional_between 'x-y' is several words in 'title_un' and has no effect there")));
}

// The best field and a share of the others, for whatever is typed.
TEST_F(InstantQueryTest, tieOverTheFields) {
  for (float tie : {0.0f, 0.3f, 1.0f}) {
    for (std::string_view word : {"blade", "\"a blade\"", "stor*", "wifi~1"}) {
      auto expected = scores(run(std::format(
          R"x({{"expr":{{"q":"dis_max(queries=[boost(title_un:{0}, boost=2), body_un:{0}], tie={1})"}}}})x",
          word.starts_with('"') ? "\\\"a blade\\\"" : word, tie)));
      auto actual = scores(run(std::format(R"({{"instant_query":{{"fields":["title_un^2","body_un"],"tie":{}}}}})", tie), word));
      ASSERT_EQ(expected.size(), actual.size()) << word;
      EXPECT_FALSE(actual.empty()) << word;
      for (const auto& [id, score] : expected) EXPECT_FLOAT_EQ(score, actual[id]) << word << " " << tie << " " << id;
    }
  }
}

// The list stays as it is until the value of a name follows.
TEST_F(InstantQueryTest, nameWithoutAValueYet) {
  static constexpr std::string_view NAMES = R"(,"qualifiers":{"title_un":{},"by":{"fields":["title_un"]},"n":{"fields":["views_i"],"filter":true}})";
  for (auto name : {"title_un:", "by:", "By:", "n:", "n: ", "+by:", "-by:", "by:\"", "by:\"\"", "by:(", "by:()", "| by:"}) {
    EXPECT_EQ("13", ids(std::format("story {}", name), NAMES)) << name;
    EXPECT_EQ("123", ids(name, NAMES)) << name;
  }
  EXPECT_EQ("13", ids("by: story", NAMES));
  EXPECT_EQ("13", ids("-by: story", NAMES));
  EXPECT_EQ("1", ids("runner | by: story", NAMES));
  EXPECT_EQ("13", ids("story blade:", NAMES));  // no name, so a word
  EXPECT_EQ("", ids("story nosuch:", NAMES));
  EXPECT_EQ("", ids("story by:"));
}

TEST_F(InstantQueryTest, popularityOrdersWhatNothingScores) {
  helper.indexAll({flatdoc("id", "4", "title_un", "x", "tag_s", "k", "views_i", 1000),
                   flatdoc("id", "5", "title_un", "y", "tag_s", "k", "views_i", 10)}, UpdateMessage::COMMIT);
  double some = 1 + 2 * std::log1p(10) / std::log1p(1000);
  for (auto q : {"tag_s:k", "(tag_s:k)", "tag_s:k | tag_s:j", "tag_s:k -blade", "-blade* -running", "(-blade -running)"}) {
    static constexpr std::string_view NAMES = R"(,"qualifiers":{"tag_s":{"filter":true}})";
    auto plain = scores(type(q, NAMES));
    EXPECT_EQ(2u, plain.size()) << q;
    for (const auto& [id, score] : plain) EXPECT_EQ(1.0f, score) << q;
    auto popular = scores(type(q, std::format(R"({},"popularity":{{"field":"views_i","reference":1000}})", NAMES)));
    EXPECT_FLOAT_EQ(3.0f, popular["4"]) << q;
    EXPECT_FLOAT_EQ((float)some, popular["5"]) << q;
  }
}

TEST_F(InstantQueryTest, popularity) {
  auto text = scores(type("story"));
  auto expect = [&](std::string_view field, double strength, std::map<std::string, double> values) {
    auto actual = scores(type("story", std::format(
        R"(,"popularity":{{"field":"{}","reference":1000,"strength":{}}})", field, strength)));
    ASSERT_EQ(values.size(), actual.size());
    for (auto [id, value] : values) {
      EXPECT_FLOAT_EQ((float)(text[id] * (1 + strength * std::log1p(value) / std::log1p(1000))), actual[id]) << field << id;
    }
  };
  expect("views_i", 2, {{"1", 1000}, {"3", 0}});
  expect("views_i", 0, {{"1", 0}, {"3", 0}});
  helper.indexAll({flatdoc("id", "4", "title_un", "story", "sales_is", std::vector<int64_t>{3, 70}, "size_f", 1.5f)},
                  UpdateMessage::COMMIT);
  text = scores(type("story"));
  expect("sales_is", 0.5, {{"1", 0}, {"3", 0}, {"4", 70}});
  expect("size_f", 1, {{"1", 0}, {"3", 0}, {"4", 1.5}});

  // Unset it is 2, and it orders what nothing was typed for.
  auto all = scores(type("", R"(,"popularity":{"field":"views_i","reference":1000})"));
  EXPECT_FLOAT_EQ(3.0f, all["1"]);
  EXPECT_FLOAT_EQ(1.0f, all["4"]);
}

TEST_F(InstantQueryTest, recency) {
  helper.clear();
  SchemaBuilder schema;
  auto& nanos = schema.field("released_ns");
  nanos.type = api::FieldDef::FieldClass::DATE;
  nanos.unit = api::FieldDef::DateUnit::NS;
  schema.set(helper.collection());
  SearchOverridesGuard clock(forcedDateMathNowEpochMillis);
  constexpr int64_t day = 86400000;
  const int64_t now = *parseDateToEpochMillis("2026-01-01");
  forcedDateMathNowEpochMillis = now;
  const std::optional<int64_t> dates[] = {std::nullopt, now, now - 365 * day, now + 365 * day,
      now - 730 * day, parseDateToEpochMillis("1950-01-01"), parseDateToEpochMillis("2099-01-01"),
      parseDateToEpochMillis("1700-01-01")};
  std::vector<Doc> docs;
  for (size_t i = 0; i < std::size(dates); ++i) {
    auto& doc = docs.emplace_back(flatdoc("id", std::to_string(i), "title_un", "story", "views_i", 10));
    if (dates[i]) {
      int64_t date = *dates[i];
      // The other date is farther from now on the same side.
      doc.insert(doc.end(), {{"released_dt", date}, {"released_ns", date * 1000000}, {"released_ld", date},
          {"released_dts", vec_i(date, date < now ? date - day : date + day)}});
    }
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  const auto plain = scores(type("story"));
  ASSERT_EQ(std::size(dates), plain.size());

  auto entry = [](std::string_view field, std::string_view halfLife) {
    return std::format(R"({{"field":"{}","half_life":"{}"}})", field, halfLife);
  };
  std::string year = entry("released_ns", "1y"), week = entry("released_ns", "1w");
  auto factor = [&](size_t i, int64_t halfLife) {
    return dates[i] ? 1 + 0.5 * std::exp2(-std::abs((double)(now - *dates[i])) / (double)halfLife) : 1.0;
  };
  auto check = [&](std::string_view settings, int64_t halfLife, int64_t secondHalfLife = 0,
                   double popularity = 1.0) {
    const auto boosted = scores(type("story", settings));
    ASSERT_EQ(plain.size(), boosted.size());
    for (size_t i = 0; i < std::size(dates); ++i) {
      std::string id = std::to_string(i);
      double combined = factor(i, halfLife) * (secondHalfLife ? factor(i, secondHalfLife) : 1.0) * popularity;
      EXPECT_FLOAT_EQ((float)(plain.at(id) * combined), boosted.at(id)) << settings << ' ' << id;
    }
    if (popularity == 1.0) {
      EXPECT_EQ(std::bit_cast<uint32_t>(plain.at("0")), std::bit_cast<uint32_t>(boosted.at("0")));
    }
  };
  for (auto field : {"released_dt", "released_ns", "released_ld", "released_dts"}) {
    check(",\"recency\":" + entry(field, "365d"), 365 * day);
  }
  EXPECT_EQ(plain, scores(type("story", ",\"recency\":" + entry("absent_dt", "365d"))));
  for (auto [literal, millis] : std::array<std::pair<std::string_view, int64_t>, 5>{{
      {"31536000s", 365 * day}, {"525600m", 365 * day}, {"8760h", 365 * day},
      {"1000y", 365000 * day}, {"7d", 7 * day}}}) {
    check(",\"recency\":" + entry("released_ns", literal), millis);
  }
  check(std::format(R"(,"recency":[{},{}])", year, week), 365 * day, 7 * day);
  check(std::format(R"(,"recency":[{},{}],"popularity":{{"field":"views_i","reference":10}})", year, week),
        365 * day, 7 * day, 3.0);
  const auto strong = scores(type("story", R"(,"recency":{"field":"released_ns","half_life":"1d",
      "strength":9223372036854775808})"));
  ASSERT_TRUE(strong.contains("1"));
  EXPECT_FLOAT_EQ((float)(plain.at("1") * 0x1p63), strong.at("1"));

  auto zero = type("story", R"(,"recency":[{"field":"released_dt","half_life":"1d","strength":0}])");
  ASSERT_OK(zero);
  auto* root = static_cast<RootOp::Calc*>(zero->rootCalc.get());
  const auto& top = static_cast<const TopDocsReq&>(*root->getOp().subOps.at("q"));
  EXPECT_EQ(nullptr, dynamic_cast<const RescoreQuery*>(top.query));
  EXPECT_EQ(plain, scores(std::move(zero)));

  // Dates equally far from now tie to the last bit, also where the age is a tiny part of the date.
  docs = {flatdoc("id", "before", "title_un", "moments", "released_dt", now - 1),
          flatdoc("id", "after", "title_un", "moments", "released_dt", now + 1)};
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  const auto close = scores(type("moments", R"(,"recency":{"field":"released_dt","half_life":"1s","strength":1000000})"));
  ASSERT_EQ(2u, close.size());
  EXPECT_EQ(close.at("before"), close.at("after"));
}

TEST_F(InstantQueryTest, invalidRecency) {
  SchemaBuilder schema;
  auto& date = schema.field("no_column_dt");
  date.type = api::FieldDef::FieldClass::DATE;
  date.column = false;
  schema.set(helper.collection());
  auto check = [&](std::string_view entry, std::string_view error) {
    auto req = type("story", std::format(R"(,"recency":{})", entry));
    EXPECT_FALSE(req->ok()) << entry;
    EXPECT_NE(std::string::npos, req->errorMsg().find(error)) << entry << ": " << req->errorMsg();
  };
  check(R"({"half_life":"1d"})", "requires a 'field'");
  check(R"({"field":"released_dt"})", "requires a 'half_life'");
  check(R"({"field":"released_dt","half_life":""})", "requires a 'half_life'");
  check(R"({"field":"views_i","half_life":"1d"})", "index it as a date field");
  check(R"({"field":"no_column_dt","half_life":"1d"})", "must have a column");
  check(R"({"field":"nosuch","half_life":"1d"})", "nosuch");
  check(R"({"field":"released_dt","half_life":"1M"})", "months have no fixed length. Use days");
  for (auto bad : {"0s", "+1h", "-1d", "1", "s", "1.5h", "1ms", "1H", "1 d", " 1d", "1d ",
                   "9223372036854775808s", "9223372036854776s"}) {
    check(std::format(R"({{"field":"released_dt","half_life":"{}"}})", bad),
          "'half_life' must be a positive whole number");
  }
  check(R"({"field":"released_dt","half_life":"1d","strength":-1})", "'strength' must be finite and >= 0");
  api::InstantField field;
  field.field = "title_un";
  // The JSON reader rejects these spellings before the query parser sees them.
  for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    api::Recency recency{"released_dt", "1d", bad};
    auto req = localReq(helper.getSearchEngine());
    auto& query = req->collection("main").topDocs("q").rawQuery().kind.emplace<api::InstantQuery>();
    query.q = "story";
    query.fields = {&field, 1};
    query.recency = {&recency, 1};
    req->execute();
    EXPECT_FALSE(req->ok());
    EXPECT_NE(std::string::npos, req->errorMsg().find("'strength' must be finite and >= 0")) << req->errorMsg();
  }
}

TEST_F(InstantQueryTest, wrongSettingsAreRefused) {
  for (auto [settings, error] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
      {R"("typos":true)", "instant_query requires a non-empty 'fields' list"},
      {R"("fields":["views_i"])", "views_i"},
      {R"("fields":["title_*"])", "title_*"},
      {R"("fields":["title_un^0"])", "instant_query: weight of field 'title_un' must be finite and > 0"},
      {R"("fields":["title_un"],"tie":1.5)", "instant_query 'tie' must be finite and in [0, 1] (got 1.5)"},
      {R"("fields":["title_un"],"typos":[4,8,15])", "instant_query 'typos' takes one or two lengths"},
      {R"("fields":["title_un"],"relax":{"typos_below":-1,"missing_below":-1})", "Use a count of 0 or more, or"},
      {R"("fields":["title_un"],"relax":{"max_missing":3})", "relax.max_missing"},
      {R"("fields":["title_un"],"relax":{"off":true,"max_missing":1})", "Write 'relax': false by itself"},
      {R"("fields":["title_un"],"analyzer":"nosuch")", "nosuch"},
      {R"("fields":["title_un"],"caret":-1)", "instant_query 'caret' must not be negative"},
      {R"("fields":["title_un"],"prefix":{"length_weight":"adaptive"})", "Set 'prefix.length_weight' on an instant_query field entry"},
      {R"("fields":["title_un"],"prefix":{"length_weight":0.5})", "Set 'prefix.length_weight' on an instant_query field entry"},
      {R"("fields":[{"field":"tag_s","prefix":{"length_weight":"adaptive"}}])", "field 'tag_s' prefix.length_weight requires TEXT"},
      {R"("fields":[{"field":"tag_s","prefix":{"length_weight":0.5}}])", "field 'tag_s' prefix.length_weight requires TEXT"},
      {R"("fields":[{"field":"title_un","prefix":{"length_weight":"adaptive"}},{"field":"title_un","prefix":{"length_weight":0.5}}])",
       "conflicting 'prefix.length_weight' settings for field 'title_un'"},
      {R"("fields":[{"field":"title_un","prefix":{"length_weight":0.3}},{"field":"title_un","prefix":{"length_weight":0.5}}])",
       "conflicting 'prefix.length_weight' settings for field 'title_un'"},
      {R"("fields":["title_un"],"optional_between":["and so"])", "instant_query 'optional_between' got 'and so'"},
      {R"("fields":["title_un"],"qualifiers":{"a b":{"fields":["tag_s"],"filter":true}})", "instant_query qualifier 'a b'"},
      {R"("fields":["title_un"],"popularity":[{"field":"views_i","reference":5},{"field":"views_i","reference":5}])",
       "instant_query takes only one 'popularity' for now"},
      {R"("fields":["title_un"],"popularity":{"reference":5})", "popularity requires a 'field'"},
      {R"("fields":["title_un"],"popularity":{"field":"views_i"})", "popularity requires a finite 'reference' > 0"},
      {R"("fields":["title_un"],"popularity":{"field":"views_i","reference":-1})", "popularity requires a finite 'reference' > 0"},
      {R"("fields":["title_un"],"popularity":{"field":"views_i","reference":9,"strength":-1})", "'strength' must be finite and >= 0"},
      {R"("fields":["title_un"],"popularity":{"field":"tag_s","reference":9})", "field 'tag_s' must be numeric and have a column"},
      {R"("fields":["title_un"],"popularity":{"field":"nosuch","reference":9})", "nosuch"},
      {R"("fields":["title_un"],"popularity":{"field":"a\")) + ln(views_i","reference":9})", "a\")) + ln(views_i"}}) {
    auto req = run(std::format(R"({{"instant_query":{{"q":"x",{}}}}})", settings));
    EXPECT_FALSE(req->ok()) << settings;
    EXPECT_NE(std::string::npos, req->errorMsg().find(error)) << settings << ": " << req->errorMsg();
  }
  for (auto unknown : {R"("min_match":1)", R"("optional_between":true)", R"("prefix":"none")", R"("fill_below":3)"}) {
    api::Query query;
    std::pmr::monotonic_buffer_resource arena;
    EXPECT_FALSE(api::read_json(query, std::format(R"({{"instant_query":{{{}}}}})", unknown), arena)) << unknown;
  }
}

TEST_F(InstantQueryTest, prefixLengthWeightMustBeFiniteAndInRange) {
  constexpr auto error = "field 'title_un' prefix.length_weight requires a finite number from 0 to 1";
  for (auto weight : {"-0.01", "1.00000001"}) {
    auto req = run(std::format(R"({{"instant_query":{{"fields":[{{"prefix":{{"length_weight":{}}},"field":"title_un"}}]}}}})",
                               weight), "bla", true);
    EXPECT_FALSE(req->ok()) << weight;
    EXPECT_TRUE(req->errorMsg().contains(error)) << req->errorMsg();
  }
  for (double weight : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    api::InstantField field{.field = "title_un", .weight = {}};
    field.prefix.emplace().length_weight.emplace().kind = weight;
    auto req = localReq(helper.getSearchEngine());
    auto& query = req->collection("main").topDocs("q").rawQuery().kind.emplace<api::InstantQuery>();
    query.q = "bla";
    query.fields = {&field, 1};
    req->execute();
    EXPECT_FALSE(req->ok());
    EXPECT_TRUE(req->errorMsg().contains(error)) << req->errorMsg();
  }
}

TEST_F(InstantQueryTest, anyBytesAreAQuery) {
  static constexpr std::string_view PIECES[] = {
      "blade", "story", "wi-fi", "&", "1000", "-3", "\xff", "caf\xc3\xa9", "title_un:", "views_i:", "nosuch:", "by:", "\"", "\"",
      "\"a b\"~2", "(", ")", "|", "+", "-", "*", "~", "~9", "\\", ":", "^2", " ", " ", "\t"};
  static constexpr std::string_view SETTINGS[] = {
      "", R"(,"typos":false,"tie":0.5,"qualifiers":["*"])", R"(,"operator":"or","typos":[3,5],"qualifiers":{"*":{"filter":true}})",
      R"(,"qualifiers":{"by":{"fields":["title_un","body_un^2"]},"views_i":{"fields":["views_i"],"filter":true}},"popularity":{"field":"views_i","reference":9})"};
  // A server with a limit too, which only what is expanded can exceed.
  LuxirConfig config;
  config.search.multiterm_max_terms_examined = 12;
  LuxirNode node(config);
  CollectionHelper limited(node);
  index(limited);
  std::mt19937_64 rng(9);
  size_t refused = 0;
  uint64_t uncorrected = uncorrectedWords;
  for (int round = 0; round < 2000; round++) {
    searched = round % 2 ? &limited : &helper;
    std::string q;
    for (size_t n = rng() % 14; n > 0; n--) q += rng() % 8 ? std::string(PIECES[rng() % std::size(PIECES)]) : std::string(1, (char)rng());
    auto req = type(q, SETTINGS[rng() % std::size(SETTINGS)], round % 3 != 0);
    if (searched == &limited && !req->ok()) {
      ASSERT_EQ("too_many_terms_examined", req->errorCode());
      ASSERT_TRUE(q.contains('*') || q.contains('~')) << testing::PrintToString(q);
      refused++;
    } else {
      ASSERT_TRUE(req->ok()) << testing::PrintToString(q) << ": " << req->errorMsg();
    }
    ASSERT_TRUE(req->respWarnings().empty()) << testing::PrintToString(q) << ": " << req->respWarnings()[0].message;
  }
  EXPECT_GT(refused, 10u);
  EXPECT_GT(uncorrectedWords, uncorrected + 100);
}

// A word that is given up counts once in a search, in whichever step that is and whatever
// else asks for its corrections. Each query of a box has its own words.
TEST_F(InstantQueryTest, givesUpAWordOnce) {
  LuxirConfig config;
  config.search.multiterm_max_terms_examined = 2;
  LuxirNode node(config);
  CollectionHelper limited(node);
  index(limited);
  for (auto [q, words] : std::initializer_list<std::pair<std::string_view, uint64_t>>{
           {"replicnat runner", 2}, {"(replicnat) story runner", 3}, {"replicnat | weapons story runner", 4}, {"story (blade) runner", 3}}) {
    for (std::string_view settings : {"", R"("sort":"views_i desc",)", R"("collapse":"views_i",)", R"("min_score":0.01,)"}) {
      auto req = localReq(limited.getSearchEngine());
      parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":["title_un","body_un"],"prefix":false}}}},{}"count_limit":-1}})", q, settings),
                        req->rawRequest(), req->mr);
      uint64_t before = uncorrectedWords;
      req->collection("main").execute();
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(words, uncorrectedWords - before) << q << " " << settings;
      EXPECT_TRUE(req->docList()->found_complete.has_value()) << q;  // it came to the steps with less words
    }
  }
}

// Whatever finds out while it is planned that it cannot do all that was asked:
// simple_query reports it, instant_query does not.
TEST_F(InstantQueryTest, planningAddsNoWarning) {
  LuxirConfig config;
  config.search.multiterm_max_terms_examined = 2;
  LuxirNode node(config);
  CollectionHelper limited(node);
  index(limited);
  std::string longer(300, 'x');
  helper.indexAll({flatdoc("id", "4", "tag_s", longer)}, UpdateMessage::COMMIT);
  for (auto [collection, q, code] : std::initializer_list<std::tuple<CollectionHelper*, std::string, std::string_view>>{
      {&limited, "replicnat", "typo_tolerance_limited"}, {&helper, longer + "~", "fitted_terms"}}) {
    searched = collection;
    for (std::string_view around : {"{}", R"({{"boolean":{{"required":[{}],"filter":[{{"exists":{{"field":"id"}}}}]}}}})"}) {
      auto warnings = [&](std::string_view query) {
        auto req = run(std::vformat(around, std::make_format_args(query)));
        EXPECT_TRUE(req->ok()) << req->errorMsg();
        std::vector<std::string> codes;
        for (const auto& w : req->respWarnings()) codes.emplace_back(w.code);
        return codes;
      };
      EXPECT_EQ(std::vector{std::string(code)},
                warnings(std::format(R"({{"simple_query":{{"q":"{}","fields":["body_un","tag_s"],"typos":true}}}})", q)));
      EXPECT_TRUE(warnings(std::format(R"({{"instant_query":{{"q":"{}","fields":["body_un","tag_s"]}}}})", q)).empty()) << code;
    }
  }

  searched = &limited;
  uint64_t before = uncorrectedWords;
  std::string_view word = R"("q":"replicnat","fields":["body_un"])";
  EXPECT_TRUE(run(std::format(R"({{"instant_query":{{{}}}}})", word))->ok());
  EXPECT_EQ(before + 1, uncorrectedWords);
  // Behind an open quote it is the completions that are given up.
  limited.indexAll({flatdoc("id", "5", "body_un", "story ra rb rc")}, UpdateMessage::COMMIT);
  EXPECT_TRUE(run(R"({"instant_query":{"q":"\"story r","fields":["body_un"],"relax":false}})", {}, true)->ok());
  EXPECT_EQ(before + 2, uncorrectedWords);
  // The same words of both in one search: each does as it would alone.
  for (auto both : {R"({{"boolean":{{"required":[{{"instant_query":{{{0}}}}},{{"simple_query":{{{0},"typos":true}}}}]}}}})",
                    R"({{"boolean":{{"required":[{{"simple_query":{{{0},"typos":true}}}},{{"instant_query":{{{0}}}}}]}}}})"}) {
    EXPECT_EQ(1u, run(std::vformat(both, std::make_format_args(word)))->respWarnings().size()) << both;
  }
}

namespace {

LocalReqHandle runSelectionList(CollectionHelper& helper, std::string_view body, int32_t maxParallel = -1) {
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(body, req->rawRequest(), req->mr);
  req->collection(helper.collection().getId().name).execute(maxParallel);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return req;
}

int32_t selectionStep(const LocalReq& req) {
  auto* root = static_cast<RootOp::Calc*>(req.rootCalc.get());
  const auto* step = static_cast<const TopDocsReq&>(*root->getOp().subOps.at("q")).step;
  return step ? step->step : 0;
}

int requestRounds(const LocalReq& req) {
  int count = 0;
  for (auto* root = static_cast<RootOp::Calc*>(req.rootCalc.get()); root; root = static_cast<RootOp::Calc*>(root->earlier.get())) ++count;
  return count;
}

LocalReqHandle suggest(CollectionHelper& helper, std::string_view q,
                       std::optional<int32_t> caret = {}, std::string_view querySettings = {},
                       std::string_view listSettings = {}, std::string_view menuSettings = {}) {
  auto req = localReq(helper.getSearchEngine());
  auto& top = req->collection(helper.collection().getId().name).topDocs("q");
  EXPECT_TRUE(api::read_json(top.rawOp(), std::format(R"({{"top_docs":{{
      "query":{{"instant_query":{{"fields":["title_un"],"prefix":false,
      "qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true}},"year":{{"fields":["year_i"]}}}}
      {}}}}},"ops":{{"values":{{"typed_facet":{{}}{}}}}},"fields":["id"]{}
      }}}})", querySettings, menuSettings, listSettings), top.mr()));
  auto& list = std::get<api::TopDocs>(top.rawOp().kind);
  if (!list.limit) list.limit = -1;
  if (!list.count_limit) list.count_limit = -1;
  auto& box = std::get<api::InstantQuery>(top.rawQuery().kind);
  box.q = q;
  box.caret = caret;
  req->execute();
  return req;
}

const api::FacetResult* typedMenu(const LocalReq& req) {
  auto* list = req.docList();
  auto* op = list ? list->ops.find("values") : nullptr;
  return op ? (**op).facetResult() : nullptr;
}

std::map<std::string, int64_t> choices(const api::FacetResult& menu) {
  std::map<std::string, int64_t> result;
  if (!menu.bucket_ids) return result;
  auto labels = std::get<api::ColStr>(menu.bucket_ids->kind).v;
  for (size_t i = 0; i < labels.size(); i++) result.emplace(labels[i], menu.counts[i]);
  return result;
}

TEST_F(InstantQueryTest, greedyQualifiersTakeTheLongestWholeValue) {
  using Reading = api::TypedValue::Reading;
  helper.clear();
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "brand_s", "Calvin", "title_un", "klein jeans"),
      flatdoc("id", "b", "brand_s", "Calvin Klein", "title_un", "jeans"),
      flatdoc("id", "c", "brand_s", "Nike", "title_un", "shoes"),
      flatdoc("id", "d", "brand_s", "Amazon", "title_un", "fire tv"),
      flatdoc("id", "e", "maker_s", "Calvin Klein", "title_un", "jeans"),
      flatdoc("id", "f", "brand_ss", std::vector<std::string>{"Calvin", "Klein"}, "title_un", "jeans"),
      flatdoc("id", "g", "brand_s", "Calvin Klein", "model_s", "Blue Label", "title_un", "jeans")},
      UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"(,"relax":false,"typos":false,"qualifiers":{
      "brand":{"fields":["brand_s","maker_s","brand_ss"],"filter":true},
      "model":{"fields":["model_s"],"filter":true}})";
  EXPECT_EQ("beg", ids("brand:calvin klein jeans", settings));
  EXPECT_EQ("beg", ids("brand:calvin \t klein jeans", settings));
  EXPECT_EQ("c", ids("brand:nike shoes", settings));
  EXPECT_EQ("d", ids("brand:\"amazon\" fire tv", settings));
  EXPECT_EQ("a", ids("brand:calvin klein | shoes", settings));
  EXPECT_EQ("a", ids("shoes | brand:calvin klein", settings));
  EXPECT_EQ("f", ids("brand:(Calvin Klein) jeans", settings));
  EXPECT_EQ("", ids("-brand:calvin klein jeans", settings));
  EXPECT_EQ("g", ids("brand:calvin klein model:blue label jeans", settings));
  EXPECT_EQ("a", ids("brand:calvin klein jeans", R"(,"relax":false,"typos":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true,"greedy":false}})"));

  auto exact = type("brand:Calvin Klein jeans", settings);
  ASSERT_OK(exact);
  auto values = exact->docList()->typed_values;
  ASSERT_EQ(1u, values.size());
  EXPECT_EQ(Reading::AS_TYPED, values.front().reading);
  EXPECT_EQ(6, values.front().start);
  EXPECT_EQ(18, values.front().end);
  auto otherCase = type("brand:Calvin klein jeans", settings);
  ASSERT_OK(otherCase);
  ASSERT_EQ(1u, otherCase->docList()->typed_values.size());
  EXPECT_EQ(Reading::OTHER_CASE, otherCase->docList()->typed_values.front().reading);

  ASSERT_TRUE(helper.indexAll({flatdoc("id", "h", "brand_s", "Nike Shoes", "title_un", "sandals")}, UpdateMessage::COMMIT).success);
  EXPECT_EQ("h", ids("brand:nike shoes", settings));
}

TEST_F(InstantQueryTest, greedyQualifierMissBoundsDictionaryLookups) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Nike")}, UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"(,"relax":false,"typos":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true}})";
  int bounds = 0, readings = 0;
  Signal::listen("greedyQualifierPrefixLookup", [&](void*, void*, void*) -> void* { ++bounds; return nullptr; });
  Signal::listen("firstFoundDictionaryLookup", [&](void*, void*, void*) -> void* { ++readings; return nullptr; });
  auto restore = scope_guard([] {
    Signal::unlisten("greedyQualifierPrefixLookup");
    Signal::unlisten("firstFoundDictionaryLookup");
  });
  for (int words : {2, 40}) {
    SCOPED_TRACE(words);
    bounds = readings = 0;
    std::string q = "brand:Nike";
    for (int i = 1; i < words; ++i) q += " junk";
    EXPECT_EQ("", ids(q, settings));
    EXPECT_EQ(1, bounds);
    EXPECT_EQ(1, readings);
  }
}

TEST_F(InstantQueryTest, greedyQualifierDoesNotPruneAcrossANormalizationChange) {
  helper.clear();
  SchemaBuilder schema;
  auto& reverse = schema.field("brand_reverse");
  reverse.type = api::FieldDef::FieldClass::STRING;
  schema.normalizer(reverse, {"example_reverse"});
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Calvin"),
                               flatdoc("id", "b", "brand_reverse", "Calvin Klein Jeans", "title_un", "camping"),
                               flatdoc("id", "c", "brand_reverse", "foo", "title_un", "bar"),
                               flatdoc("id", "d", "brand_reverse", "bar foo"),
                               flatdoc("id", "e", "brand_reverse", "bar foo")},
                              UpdateMessage::COMMIT).success);
  EXPECT_EQ("b", ids("brand:Calvin Klein Jeans", R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s","brand_reverse"],"filter":true}})"));
  EXPECT_EQ("b", ids("brand:calven klein jeans camping", R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s","brand_reverse"],"filter":true,"typos":true}})"));
  EXPECT_EQ("c", ids("brand:foo bar", R"(,"relax":false,"prefix":false,"qualifiers":{
      "brand":{"fields":["brand_reverse"],"filter":true,"typos":true}})"));
}

TEST_F(InstantQueryTest, greedyQualifierBeginningsCompareFoldedDocFreqs) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "brand_s", "Ozark"), flatdoc("id", "b", "brand_s", "Ozark Trail", "title_un", "bottle"),
      flatdoc("id", "c", "brand_s", "ozark tools", "title_un", "bottle"),
      flatdoc("id", "d", "brand_s", "Nike", "title_un", "g gopher"),
      flatdoc("id", "e", "brand_s", "NIKE", "title_un", "g gopher"),
      flatdoc("id", "f", "brand_s", "Nike Gear"),
      flatdoc("id", "g", "brand_s", "Apple", "title_un", "watch"),
      flatdoc("id", "h", "brand_s", "Apple Watch Bands"), flatdoc("id", "i", "brand_s", "apple watch bands"),
      flatdoc("id", "j", "brand_s", "Calvin Klein"), flatdoc("id", "k", "brand_s", "Nike Gears")}, UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"(,"relax":false,"typos":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true}})";
  for (auto [q, expected] : {std::pair("brand:ozark t", "bc"), {"brand:nike g", "de"},
                             {"brand:apple watch", "hi"}, {"brand:calvin ", "j"}}) {
    SCOPED_TRACE(q);
    std::string found;
    for (auto& [id, score] : scores(type(q, settings, true))) found += id;
    EXPECT_EQ(expected, found);
  }
  EXPECT_EQ("g", ids("brand:apple watch", settings));
  auto notes = helper.getSearchEngine().explain(type("brand:ozark t", settings, true)->rawRequest(), {}).notes;
  EXPECT_TRUE(std::ranges::any_of(notes, [](const auto& note) { return note.contains("chose 'ozark t' as a beginning"); }));
  auto both = runSelectionList(helper, R"({"ops":{
      "q":{"top_docs":{"count_limit":-1,"query":{"instant_query":{"q":"brand:ozark t","fields":["title_un"],
        "relax":false,"qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}}}},
      "bottle":{"top_docs":{"count_limit":-1,"query":{"instant_query":{"q":"brand:ozark t bottle","caret":13,
        "fields":["title_un"],"relax":false,"qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}}}}}})");
  ASSERT_OK(both);
  EXPECT_EQ(2, both->getMatchCount());
  EXPECT_EQ(2, both->getMatchCount("bottle"));
  ASSERT_TRUE(helper.deleteById("e", UpdateMessage::COMMIT).success);
  auto nike = type("brand:nike g", settings, true);
  ASSERT_OK(nike);
  ASSERT_EQ(1u, ranked(*nike).size());
  EXPECT_EQ("d", ranked(*nike).front().first);
}

TEST_F(InstantQueryTest, greedyQualifierMenuReplacesTheWholeUnicodeValue) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Caf\xc3\xa9 du Monde"),
                              flatdoc("id", "b", "brand_s", "Caf\xc3\xa9 du Nord")}, UpdateMessage::COMMIT).success);
  auto req = runSelectionList(helper, R"({"query":{"instant_query":{"q":"brand:Caf\u00e9 du Monde","caret":12,
      "fields":["title_un"],"relax":false,"qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}},
      "count_limit":-1,"ops":{"values":{"typed_facet":{}}}})");
  ASSERT_OK(req);
  EXPECT_EQ(1, req->getMatchCount());
  auto reports = req->docList()->typed_values;
  ASSERT_EQ(1u, reports.size());
  EXPECT_EQ(api::TypedValue::Reading::AS_TYPED, reports.front().reading);
  EXPECT_EQ(6, reports.front().start);
  EXPECT_EQ(19, reports.front().end);
  auto* menu = typedMenu(*req);
  ASSERT_TRUE(menu && menu->typed);
  EXPECT_EQ((std::map<std::string, int64_t>{{"Caf\xc3\xa9 du Monde", 1}, {"Caf\xc3\xa9 du Nord", 1}}), choices(*menu));
  EXPECT_EQ(6, menu->typed->start);
  EXPECT_EQ(19, menu->typed->end);

  auto early = type("brand:Caf\xc3\xa9 du Monde", R"(,"caret":8,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true}})", true);
  ASSERT_OK(early);
  ASSERT_EQ(1u, early->docList()->typed_values.size());
  EXPECT_EQ(19, early->docList()->typed_values.front().end);
}

TEST_F(InstantQueryTest, greedyQualifierIsOptInForSimpleQueryAndRequiresStrings) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "nike", "title_un", "shoes"),
                               flatdoc("id", "b", "brand_s", "nike shoes")}, UpdateMessage::COMMIT).success);
  for (auto [setting, expected] : {std::pair("", "a"), {R"(,"greedy":true)", "b"}}) {
    auto req = run(std::format(R"({{"simple_query":{{"q":"brand:nike shoes","fields":["title_un"],
        "qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true{}}}}}}}}})", setting));
    ASSERT_OK(req);
    ASSERT_EQ(1u, ranked(*req).size());
    EXPECT_EQ(expected, ranked(*req).front().first);
  }
  for (auto field : {"year_i", "released_dt", "title_un", "id"}) {
    auto req = type("shoes", std::format(R"(,"qualifiers":{{"x":{{"fields":["{}"],"filter":true,"greedy":true}}}})", field));
    EXPECT_FALSE(req->ok());
    EXPECT_TRUE(req->errorMsg().contains("'greedy': true"));
  }
}

TEST_F(InstantQueryTest, greedyQualifierKeepsItsSpanOnRetry) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Ozark Trail", "title_un", "socks"),
                              flatdoc("id", "b", "brand_s", "Ozark Trail Expedition", "title_un", "camp")},
                              UpdateMessage::COMMIT).success);
  auto req = type("camp brand:ozark trail", R"(,"relax":false,"typos":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true}})", true);
  ASSERT_OK(req);
  EXPECT_EQ(2, requestRounds(*req));
  ASSERT_EQ(1u, ranked(*req).size());
  EXPECT_EQ("b", ranked(*req).front().first);
  auto reports = req->docList()->typed_values;
  ASSERT_EQ(1u, reports.size());
  EXPECT_EQ(api::TypedValue::Reading::BEGINNING, reports.front().reading);
  EXPECT_EQ(11, reports.front().start);
  EXPECT_EQ(22, reports.front().end);

  auto relaxed = type("camp imaginary brand:ozark trail", R"(,"typos":false,
      "relax":{"typos_below":0,"missing_below":1,"drop":"last"},
      "qualifiers":{"brand":{"fields":["brand_s"],"filter":true}})", true);
  ASSERT_OK(relaxed);
  EXPECT_EQ(3, requestRounds(*relaxed));
  ASSERT_EQ(1u, ranked(*relaxed).size());
  EXPECT_EQ("b", ranked(*relaxed).front().first);
}

TEST_F(InstantQueryTest, greedyQualifierProbesUseTheTypedInputNestingAllowance) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Ozark Trail")}, UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  auto& list = req->collection("main").topDocs("q").withStats();
  api::Query query;
  ASSERT_TRUE(api::read_json(query, R"({"instant_query":{"q":"brand:ozark trail","fields":["title_un"],"relax":false,
      "qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}})", list.mr()));
  for (int i = 0; i < 127; ++i) query = qb::boost(list.mr(), query);
  list.rawQuery() = query;
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(1, req->getMatchCount());
}

TEST_F(InstantQueryTest, greedyQualifierKeepsTheWholeValueOnRefusal) {
  LuxirConfig config;
  config.search.multiterm_max_postings = 1;
  LuxirNode node(config);
  CollectionHelper limited(node);
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "a", "brand_s", "ozark", "title_un", "t"),
                                flatdoc("id", "b", "brand_s", "ozark trail"),
                                flatdoc("id", "c", "brand_s", "ozark tools")}, UpdateMessage::COMMIT).success);
  searched = &limited;
  auto req = type("brand:ozark t", R"(,"relax":false,"typos":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true}})", true);
  ASSERT_OK(req);
  ASSERT_EQ(1u, ranked(*req).size());
  EXPECT_EQ("a", ranked(*req).front().first);
  EXPECT_EQ(1, requestRounds(*req));
}

TEST_F(InstantQueryTest, greedyTyposChooseFewestEditsThenLongest) {
  using Reading = api::TypedValue::Reading;
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Calvin", "title_un", "klein jeans"),
                               flatdoc("id", "b", "brand_s", "Calvin Klein", "title_un", "jeans 501"),
                               flatdoc("id", "c", "maker_s", "CALVIN KLEIN", "title_un", "jeans"),
                               flatdoc("id", "d", "brand_s", "Nike", "title_un", "shoes"),
                               flatdoc("id", "e", "brand_s", "Star Wars")}, UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s","maker_s"],"filter":true,"typos":true}})";
  auto req = type("brand:calven klein jeans", settings);
  ASSERT_OK(req);
  EXPECT_EQ(2u, ranked(*req).size());
  auto reports = req->docList()->typed_values;
  ASSERT_EQ(1u, reports.size());
  EXPECT_EQ(Reading::NEAREST, reports.front().reading);
  EXPECT_EQ(6, reports.front().start);
  EXPECT_EQ(18, reports.front().end);
  EXPECT_EQ((std::vector<std::string_view>{"CALVIN KLEIN", "Calvin Klein"}),
            std::vector<std::string_view>(reports.front().values.begin(), reports.front().values.end()));
  EXPECT_EQ("d", ids("brand:nikee shoes", settings));
  EXPECT_EQ("e", ids("brand:sta wars", settings));
  std::string longQuery = "brand:calven klein";
  for (int i = 0; i < 60; i++) longQuery += " words";
  auto longBox = type(longQuery, settings);
  ASSERT_OK(longBox);
  ASSERT_EQ(1u, longBox->docList()->typed_values.size());
  EXPECT_EQ(18, longBox->docList()->typed_values.front().end);
}

TEST_F(InstantQueryTest, greedyTyposLockTheWholeValueAndCompareCounts) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Ozark", "title_un", "trial tent"),
                               flatdoc("id", "b", "brand_s", "Ozark Trail", "title_un", "tent"),
                               flatdoc("id", "d", "brand_s", "Nike", "title_un", "shoes"),
                               flatdoc("id", "e", "brand_s", "Purple", "title_un", "seat"),
                               flatdoc("id", "f", "brand_s", "Purple Leaf"),
                               flatdoc("id", "g", "brand_s", "Purple Leaf"),
                               flatdoc("id", "h", "brand_s", "Foo"),
                               flatdoc("id", "i", "brand_s", "Foo Bar"),
                               flatdoc("id", "j", "brand_s", "Foo Bar")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "c", "brand_s", "OZARK TRAIL", "title_un", "tent"),
                              flatdoc("id", "other", "brand_s", "Other")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("c", UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true,"typos":true}})";
  EXPECT_EQ("b", ids("brand:ozark trial tent", settings));
  EXPECT_EQ("d", ids("brand:nike shoes", settings));
  EXPECT_EQ("e", ids("brand:purple seat", settings));
  EXPECT_EQ("ij", ids("brand:foo ar", settings));
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "k", "brand_s", "OZARK", "title_un", "trial tent")}, UpdateMessage::COMMIT).success);
  EXPECT_EQ("ak", ids("brand:ozark trial tent", settings));
}

TEST_F(InstantQueryTest, greedyTyposAtTheCaretUseWholeValues) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "b", "brand_s", "Calvin Klein", "title_un", "jeans"),
                               flatdoc("id", "c", "brand_s", "Ozark", "title_un", "trail"),
                               flatdoc("id", "d", "brand_s", "Ozark"), flatdoc("id", "e", "brand_s", "Ozark"),
                               flatdoc("id", "f", "brand_s", "Ozark Trail"), flatdoc("id", "g", "brand_s", "Ozark Trail"),
                               flatdoc("id", "h", "brand_s", "Ozark Tray"), flatdoc("id", "i", "brand_s", "Ozark Tray")},
                              UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true,"typos":true}})";
  for (auto [query, end] : {std::pair("brand:calven kl", 12), {"brand:calven klei", 17},
                           {"brand:calven klein ", 18}, {"brand:calven klein j", 18}, {"brand:ozark trai", 11}}) {
    SCOPED_TRACE(query);
    auto req = type(query, settings, true);
    ASSERT_OK(req);
    auto reports = req->docList()->typed_values;
    ASSERT_EQ(1u, reports.size());
    EXPECT_EQ(end, reports.front().end);
  }
  auto menu = runSelectionList(helper, R"({"query":{"instant_query":{"q":"brand:calven klei",
      "caret":17,"fields":["title_un"],"relax":false,
      "qualifiers":{"brand":{"fields":["brand_s"],"filter":true,"typos":true}}}},
      "count_limit":-1,"ops":{"values":{"typed_facet":{}}}})");
  ASSERT_OK(menu);
  auto* facet = typedMenu(*menu);
  ASSERT_TRUE(facet && facet->typed);
  EXPECT_EQ(6, facet->typed->start);
  EXPECT_EQ(17, facet->typed->end);
  EXPECT_EQ(1, menu->getMatchCount());
}

TEST_F(InstantQueryTest, greedyTyposRespectTheMinimumPrefixLength) {
  LuxirConfig config;
  config.search.multiterm_min_prefix_length = 5;
  LuxirNode node(config);
  CollectionHelper limited(node);
  searched = &limited;
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "a", "brand_s", "Nike", "title_un", "shoes")}, UpdateMessage::COMMIT).success);
  for (auto greedy : {"false", "true"}) {
    SCOPED_TRACE(greedy);
    auto req = type("brand:nkie shoes", std::format(R"(,"caret":10,"relax":false,"qualifiers":{{
        "brand":{{"fields":["brand_s"],"filter":true,"typos":true,"greedy":{}}}}})", greedy), true);
    ASSERT_OK(req);
    EXPECT_EQ(0, req->docList()->row_count);
    auto values = req->docList()->typed_values;
    ASSERT_EQ(1u, values.size());
    EXPECT_EQ(api::TypedValue::Reading::LIMITED, values.front().reading);
  }
}

TEST_F(InstantQueryTest, greedyTyposKeepTheExactHashedValue) {
  helper.clear();
  SchemaBuilder schema;
  auto& raw = schema.field("brand_raw");
  raw.type = api::FieldDef::FieldClass::STRING;
  raw.long_terms = api::FieldDef::LongTerms::HASH128;
  auto& folded = schema.field("brand_folded");
  folded.type = api::FieldDef::FieldClass::STRING;
  schema.normalizer(folded, {"nfkc_cf"});
  schema.set(helper.collection());
  std::string brand;
  for (int i = 0; i < 90; ++i) brand += "\xef\xbc\xa1";
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_raw", brand, "title_un", "shoes"),
                               flatdoc("id", "b", "brand_folded", std::string(89, 'a') + 'b', "title_un", "shoes")},
                              UpdateMessage::COMMIT).success);
  EXPECT_EQ("a", ids("brand:" + brand + " shoes", R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_raw","brand_folded"],"filter":true,"typos":true}})"));
}

TEST_F(InstantQueryTest, greedyTyposKeepOneScopedScanThroughAnEmptyListRetry) {
  helper.clear();
  SchemaBuilder schema;
  schema.field("items").type = api::FieldDef::FieldClass::NESTED;
  schema.field("items.brand").type = api::FieldDef::FieldClass::STRING;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder input;
  for (auto json : {R"({"id":"a","size_i":190,"items":[{"brand":"Calvin Klein"}]})",
                    R"({"id":"b","size_i":19,"items":[{"brand":"Calvin"}]})"}) {
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit();
  ASSERT_TRUE(helper.submit(input).success);
  int scans = 0;
  Signal::listen("nearestValueDictionaryScan", [&](void*, void*, void*) -> void* { ++scans; return nullptr; });
  auto restore = scope_guard([] { Signal::unlisten("nearestValueDictionaryScan"); });
  auto req = type("brand:calven klein size:19", R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["items.brand"],"filter":true,"typos":true},"size":{"fields":["size_i"]}})", true);
  ASSERT_OK(req);
  EXPECT_EQ(2, requestRounds(*req));
  ASSERT_EQ(1u, ranked(*req).size());
  EXPECT_EQ("a", ranked(*req).front().first);
  EXPECT_EQ(1, scans);
  ASSERT_EQ(2u, req->docList()->typed_values.size());
  EXPECT_EQ(api::TypedValue::Reading::NEAREST, req->docList()->typed_values.front().reading);
  EXPECT_EQ(18, req->docList()->typed_values.front().end);
}

TEST_F(InstantQueryTest, greedyTyposRespectProtectionsAndOptions) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Calvin", "title_un", "klein"),
                               flatdoc("id", "b", "brand_s", "Calvin Klein", "title_un", "501"),
                               flatdoc("id", "c", "brand_s", "1abc de")}, UpdateMessage::COMMIT).success);
  auto settings = [](std::string_view typos) {
    return std::format(R"(,"relax":false,"qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true,"typos":{}}}}})", typos);
  };
  EXPECT_EQ("b", ids("brand:calven klein 501", settings(R"({"no_edits":["digits"]})")));
  EXPECT_EQ("a", ids("brand:calven klein", settings(R"({"no_edit_words":["KLEIN"]})")));
  EXPECT_EQ("c", ids("brand:a1bc de", settings("true")));
  EXPECT_EQ("", ids("brand:a1bc de", settings(R"({"no_edits":["digits"]})")));
  EXPECT_EQ("", ids("brand:dalvin klein", settings(R"({"no_edits":["first_letter"]})")));
  EXPECT_EQ("", ids("brand:calven klein", settings("false")));
  EXPECT_EQ("", ids("brand:\"calven klein\"", settings("true")));
  for (auto [greedy, expected] : {std::pair("false", "a"), {"true", "b"}}) {
    auto req = run(std::format(R"({{"simple_query":{{"q":"brand:calven klein","fields":["title_un"],
        "qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true,"greedy":{},"typos":true}}}}}}}})", greedy));
    ASSERT_OK(req);
    ASSERT_EQ(1u, ranked(*req).size());
    EXPECT_EQ(expected, ranked(*req).front().first);
  }
}

TEST_F(InstantQueryTest, greedyTyposCacheLosingCutsBeforeAdmission) {
  LuxirConfig config;
  config.search.multiterm_max_expansions = 1;
  LuxirNode node(config);
  CollectionHelper limited(node);
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "a", "brand_s", "Calvin Klein"),
                                flatdoc("id", "b", "brand_s", "Calvin Kleon"),
                                flatdoc("id", "c", "brand_s", "Calvin Klean Jeans"),
                                flatdoc("id", "d", "brand_s", "Nike", "title_un", "shoes")}, UpdateMessage::COMMIT).success);
  searched = &limited;
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true,"typos":true}})";
  int scans = 0;
  Signal::listen("nearestValueDictionaryScan", [&](void*, void*, void*) -> void* { ++scans; return nullptr; });
  auto restore = scope_guard([] { Signal::unlisten("nearestValueDictionaryScan"); });
  EXPECT_EQ("c", ids("brand:calven klean jeans", settings));
  EXPECT_EQ(1, scans);
  scans = 0;
  EXPECT_EQ("c", ids("brand:calven klean jeans", settings));
  EXPECT_EQ("", ids("brand:calven klean", settings));
  EXPECT_EQ(0, scans);
  EXPECT_EQ("d", ids("brand:nikee shoes", settings));
  EXPECT_EQ(1, scans);
}

TEST_F(InstantQueryTest, greedyTyposReuseReachAcrossKeystrokesAndDeletes) {
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Calvin Klein", "title_un", "jeans"),
                               flatdoc("id", "b", "brand_s", "Nike", "title_un", "shoes")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "drop", "brand_s", "Other"), flatdoc("id", "stay")}, UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true,"typos":true}})";
  int scans = 0;
  Signal::listen("nearestValueDictionaryScan", [&](void*, void*, void*) -> void* { ++scans; return nullptr; });
  auto restore = scope_guard([] { Signal::unlisten("nearestValueDictionaryScan"); });
  constexpr std::string_view text = "brand:calven klein jeans";
  int atReach = 0;
  for (size_t i = 7; i <= text.size(); ++i) {
    auto req = type(text.substr(0, i), settings, true);
    ASSERT_OK(req);
    if (i == std::string_view("brand:calven klein j").size()) atReach = scans;
    if (atReach) {
      EXPECT_EQ(atReach, scans) << text.substr(0, i);
    }
  }
  EXPECT_GT(atReach, 0);
  EXPECT_EQ("a", ids(text, settings));
  EXPECT_EQ(atReach, scans);
  auto before = writer->snapshots.readers.getReader()->coreGen();
  ASSERT_TRUE(helper.deleteById("drop", UpdateMessage::COMMIT).success);
  EXPECT_EQ(before, writer->snapshots.readers.getReader()->coreGen());
  EXPECT_EQ("a", ids(text, settings));
  EXPECT_EQ(atReach, scans);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "c", "brand_s", "CALVIN KLEIN", "title_un", "jeans")}, UpdateMessage::COMMIT).success);
  EXPECT_EQ("ac", ids(text, settings));
  EXPECT_EQ(atReach + 1, scans);

  scans = 0;
  for (auto q : {"brand:nike sh", "brand:nike shoes", "brand:nike shoes"}) ids(q, settings);
  EXPECT_EQ(1, scans);
  scans = 0;
  EXPECT_EQ("", ids("brand:nothing close", settings));
  EXPECT_EQ(1, scans);
  EXPECT_EQ("", ids("brand:nothing closer", settings));
  EXPECT_EQ(1, scans);
}

TEST_F(InstantQueryTest, greedyTyposReuseRequiresLimitsAndMarkedEnds) {
  helper.clear();
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Foo", "title_un", "abc"),
                               flatdoc("id", "b", "brand_s", "Foo Xycdefg"),
                               flatdoc("id", "c", "brand_s", "Foo Xycdefg"),
                               flatdoc("id", "d", "brand_s", "Calvin Klein", "title_un", "jeans socks")},
                              UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true,"typos":true}})";
  int scans = 0;
  Signal::listen("nearestValueDictionaryScan", [&](void*, void*, void*) -> void* { ++scans; return nullptr; });
  auto restore = scope_guard([] { Signal::unlisten("nearestValueDictionaryScan"); });
  for (bool reversed : {false, true}) {
    cache->clear();
    scans = 0;
    auto check = [&](bool longTail) {
      EXPECT_EQ(longTail ? "bc" : "a", ids(longTail ? "brand:foo abcdefg" : "brand:foo abc", settings));
    };
    check(reversed);
    check(!reversed);
    EXPECT_EQ(2, scans);

    scans = 0;
    auto ends = [&](bool escaped) {
      EXPECT_EQ(escaped ? "" : "d", ids(escaped ? "brand:calven klein\\ jeans socks"
                                                 : "brand:calven klein jeans socks", settings));
    };
    ends(reversed);
    ends(!reversed);
    EXPECT_EQ(reversed ? 2 : 1, scans);
  }
}

TEST_F(InstantQueryTest, greedyTyposCachedAndFreshAgreeAtEveryEnd) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "Calvin Klein"),
                               flatdoc("id", "b", "brand_s", "Calvin")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "c", "brand_s", "Calvin Cline"),
                               flatdoc("id", "d", "brand_s", "Calvin Kline Jeans")}, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  FieldResolver resolver(*schema);
  const auto& target = resolver.resolveLocal("brand_s", OpClass::SEARCH);
  auto read = [&](std::string_view text, bool fresh, bool protectFirst = false) {
    MultiTermBudget budget(MultiTermLimits{.maxPostings = fresh ? INT64_MAX : 0});
    MemPool pool;
    Query::Context context(pool, *reader, {&budget});
    GreedyNearestField field{&target, "calven", {4, 7}, {}};
    for (size_t end = 6; end <= text.size(); ++end) {
      if (end < text.size() && text[end] != ' ') continue;
      int edits = end >= 7 ? 2 : 1;
      SimpleQueryNearestField pattern{"brand_s", text.substr(0, end), edits, false, protectFirst, {}, edits == 2 ? 7 : 0};
      field.ends.push_back({pattern, field.ends.size(), true});
    }
    FirstFoundQuery::scanNearest(field, context.planningContext(), context.arena());
    using Result = std::tuple<int, int64_t, int64_t, std::vector<std::string>>;
    std::vector<std::optional<Result>> result(field.ends.size());
    for (const auto& end : field.ends) if (auto* hit = end.hit) {
      result[end.cut].emplace(hit->edits, hit->docFreq, hit->expansions, hit->terms);
    }
    return result;
  };
  std::mt19937 random(0x1e6dd);
  for (int iteration = 0; iteration < 48; ++iteration) {
    std::string text = "calven klein jeans socks";
    if (iteration % 2) text[7 + random() % (text.size() - 7)] = (char)('a' + random() % 26);
    text.resize(7 + random() % (text.size() - 6));
    SCOPED_TRACE(text);
    EXPECT_EQ(read(text, true), read(text, false));
  }
  ASSERT_TRUE(read("calven klein", false, true).back());
  EXPECT_EQ(read("malven klein", true, true), read("malven klein", false, true));
}

TEST_F(InstantQueryTest, greedyTyposCountTheWholeValueAgainstThePostingsLimit) {
  LuxirConfig config;
  config.search.multiterm_max_postings = 2;
  LuxirNode node(config);
  CollectionHelper limited(node);
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "a", "brand_s", "ozark", "title_un", "trial tent"),
                                flatdoc("id", "b", "brand_s", "ozark trail", "title_un", "tent"),
                                flatdoc("id", "c", "brand_s", "Ozark Trail", "title_un", "tent")}, UpdateMessage::COMMIT).success);
  searched = &limited;
  EXPECT_EQ("a", ids("brand:ozark trial tent", R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true,"typos":true}})"));
}

TEST_F(InstantQueryTest, greedyQualifierChargesTheWholeValueAtTheCaretOnce) {
  LuxirConfig config;
  config.search.multiterm_max_postings = 1;
  LuxirNode node(config);
  CollectionHelper limited(node);
  searched = &limited;
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "a", "brand_s", "Calvin Klein")}, UpdateMessage::COMMIT).success);
  auto req = type("brand:calvin klein", R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true,"typos":true}})", true);
  ASSERT_OK(req);
  EXPECT_EQ(1, req->docList()->row_count);
  auto values = req->docList()->typed_values;
  ASSERT_EQ(1u, values.size());
  EXPECT_EQ(api::TypedValue::Reading::OTHER_CASE, values.front().reading);
}

TEST_F(InstantQueryTest, greedyTyposKeepTheOriginalReadingWhenTheWalkIsRefused) {
  LuxirConfig config;
  config.search.multiterm_max_terms_examined = 5;
  LuxirNode node(config);
  CollectionHelper limited(node);
  std::vector<Doc> docs{flatdoc("id", "a", "brand_s", "Ozark", "title_un", "trial")};
  for (char last = 'a'; last < 'l'; ++last) {
    docs.push_back(flatdoc("id", std::string("b") + last, "brand_s", std::string("Ozark Tria") + last));
  }
  ASSERT_TRUE(limited.indexAll(docs, UpdateMessage::COMMIT).success);
  searched = &limited;
  int scans = 0;
  Signal::listen("nearestValueDictionaryScan", [&](void*, void*, void*) -> void* { ++scans; return nullptr; });
  auto restore = scope_guard([] { Signal::unlisten("nearestValueDictionaryScan"); });
  EXPECT_EQ("a", ids("brand:Ozark trial", R"(,"relax":false,"qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true,"typos":true}})"));
  EXPECT_EQ(1, scans);
}

TEST_F(InstantQueryTest, greedyQualifierMatchesQuotedScores) {
  helper.clear();
  const char* brands[] = {"Calvin Klein", "Warner Bros.", "Red-Blue Company"};
  const char* titles[] = {"jeans", "orange juice", "new book", "sneakers"};
  std::string longValue = "fleet";
  for (int i = 0; i < 40; ++i) longValue += " aa";
  std::vector<Doc> docs{flatdoc("id", "long", "brand_s", longValue, "title_un", "jeans")};
  for (int i = 0; i < 40; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "brand_s", brands[rng.rint(std::size(brands))],
                           "title_un", titles[rng.rint(std::size(titles))]));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  constexpr std::string_view settings = R"(,"relax":false,"qualifiers":{"brand":{"fields":["brand_s"],"filter":true}})";
  EXPECT_EQ("long", ids(std::format("brand:{} jeans", longValue), settings));
  auto longer = type(std::format("brand:{} {}", longValue, std::string(260, 'z')), settings);
  ASSERT_OK(longer);
  ASSERT_EQ(1u, longer->docList()->typed_values.size());
  EXPECT_EQ((int32_t)longValue.size() + 6, longer->docList()->typed_values.front().end);
  for (int i = 0; i < 30; ++i) {
    auto brand = brands[rng.rint(std::size(brands))];
    auto title = titles[rng.rint(std::size(titles))];
    auto bare = std::format("brand:{} {}", brand, title);
    SCOPED_TRACE(bare);
    EXPECT_EQ(scores(type(std::format("brand:\"{}\" {}", brand, title), settings)), scores(type(bare, settings)));
  }
}

TEST_F(InstantQueryTest, emptyListRetriesTheNumberBeforeRelaxing) {
  using Reading = api::TypedValue::Reading;
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "old", "year_i", 1990),
                               flatdoc("id", "ordinary", "title_un", "laptop", "price_i", 19, "brand_s", "A"),
                               flatdoc("id", "gaming", "title_un", "gaming laptop", "price_i", 190, "brand_s", "B")},
                              UpdateMessage::COMMIT).success);
  auto search = [&](std::string_view q, std::string_view relax = "false", std::string_view list = "") {
    return runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{
        "q":"{}","fields":["title_un"],"relax":{},"typos":false,
        "qualifiers":{{"price":{{"fields":["price_i"]}},"year":{{"fields":["year_i"]}}}}}}}},
        "fields":["id"],"count_limit":-1{}}})", q, relax, list));
  };
  auto check = [&](const LocalReq& req, int expectedRounds, int64_t found, Reading reading) {
    ASSERT_TRUE(req.ok()) << req.toString();
    ASSERT_NE(nullptr, req.docList());
    EXPECT_EQ(expectedRounds, requestRounds(req));
    EXPECT_EQ(found, req.getMatchCount());
    const auto values = req.docList()->typed_values;
    if (reading == Reading::AS_TYPED) EXPECT_TRUE(values.empty());
    else {
      ASSERT_EQ(1u, values.size());
      EXPECT_EQ(reading, values.front().reading);
    }
  };
  check(*search("price:19"), 1, 1, Reading::AS_TYPED);
  check(*search("year:19"), 1, 1, Reading::BEGINNING);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "unknown", "year_i", 0)}, UpdateMessage::COMMIT).success);
  check(*search("year:19", R"({"typos_below":0,"missing_below":0})"), 2, 1, Reading::BEGINNING);
  auto gaming = search("gaming laptop price:19", R"({"typos_below":0,"missing_below":1})",
                       R"(,"ops":{"brands":{"field_facet":{"field":"brand_s"}}})");
  check(*gaming, 2, 1, Reading::BEGINNING);
  ASSERT_EQ(1u, gaming->getAllDocs().size());
  EXPECT_EQ("gaming", std::get<std::string>(*find(gaming->getAllDocs().front(), "id")));
  auto* facet = (**gaming->docList()->ops.find("brands")).facetResult();
  ASSERT_NE(nullptr, facet);
  EXPECT_EQ((std::map<std::string, int64_t>{{"B", 1}}), choices(*facet));
  EXPECT_EQ(0, selectionStep(*gaming));
  check(*search("gaming laptop price:19."), 2, 1, Reading::BEGINNING);  // on the way to 19..
  check(*search("gaming laptop price:<100"), 1, 0, Reading::AS_TYPED);
  check(*search("gaming laptop price:19 "), 1, 0, Reading::AS_TYPED);
  auto afterDrop = search("laptop imaginary price:19", R"({"typos_below":0,"missing_below":1,"drop":"last"})");
  check(*afterDrop, 3, 2, Reading::BEGINNING);
  EXPECT_EQ(1, selectionStep(*afterDrop));
}

TEST_F(InstantQueryTest, emptyListRetriesAfterFilteringAndSelecting) {
  using Reading = api::TypedValue::Reading;
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "NI", "tag_s", "exact"),
                               flatdoc("id", "b", "brand_s", "Nike", "tag_s", "prefix", "group_s", "same"),
                               flatdoc("id", "c", "brand_s", "Nikon", "tag_s", "prefix", "group_s", "same")},
                              UpdateMessage::COMMIT).success);
  constexpr std::string_view box = R"({"instant_query":{"q":"brand:ni","fields":["title_un"],
      "relax":false,"qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}})";
  constexpr std::string_view filter = R"(,"filter":["tag_s:prefix"])";
  constexpr std::string_view selection = R"(,"ops":{"tags":{"field_facet":{"field":"tag_s","selected":["prefix"]}}})";
  constexpr std::string_view collapse = R"(,"sort":"id asc","collapse":{"field":"group_s","missing":"drop"})";
  auto search = [&](std::string_view extra, int limit = -1, int count = -1) {
    return runSelectionList(helper, std::format(R"({{"query":{},"limit":{},"count_limit":{},"fields":["id"],"batch_size":1{}}})",
                                              box, limit, count, extra));
  };
  auto checkFacet = [](const LocalReq& req, std::string_view name, const std::map<std::string, int64_t>& expected) {
    int batches = 0;
    for (const auto* response : req.responses) {
      auto* list = response->proto.ops.find("q");
      if (!list) continue;
      auto* op = (**list).docList()->ops.find(name);
      if (!op) continue;
      ++batches;
      ASSERT_NE(nullptr, (**op).facetResult());
      EXPECT_EQ(expected, choices(*(**op).facetResult()));
    }
    EXPECT_EQ(1, batches) << name;
  };
  auto exact = search("");
  ASSERT_OK(exact);
  EXPECT_EQ(1, requestRounds(*exact));
  EXPECT_EQ(1, exact->getMatchCount());
  ASSERT_EQ(1u, exact->docList()->typed_values.size());
  EXPECT_EQ(Reading::OTHER_CASE, exact->docList()->typed_values.front().reading);

  constexpr std::string_view latePage = R"(,"offset":100,"filter":["tag_s:prefix"])";
  for (auto extra : {filter, selection, collapse, latePage}) {
    SCOPED_TRACE(extra);
    auto req = search(extra);
    ASSERT_OK(req);
    EXPECT_EQ(2, requestRounds(*req));
    EXPECT_EQ(extra == collapse ? 1 : 2, req->getMatchCount());
    ASSERT_EQ(1u, req->docList()->typed_values.size());
    EXPECT_EQ(Reading::BEGINNING, req->docList()->typed_values.front().reading);
    if (extra == selection) checkFacet(*req, "tags", {{"exact", 1}, {"prefix", 2}});
  }
  for (auto extra : {std::string_view(), filter, selection, collapse}) {
    auto req = search(extra, 0, 0);
    ASSERT_OK(req);
    EXPECT_EQ(extra.empty() ? 1 : 2, requestRounds(*req));
    EXPECT_EQ(0, req->docList()->row_count);
    EXPECT_FALSE(req->docList()->found.has_value());
    ASSERT_EQ(1u, req->docList()->typed_values.size());
    EXPECT_EQ(extra.empty() ? Reading::OTHER_CASE : Reading::BEGINNING, req->docList()->typed_values.front().reading);
  }
  auto withMenu = search(R"(,"filter":["tag_s:prefix"],"ops":{"values":{"typed_facet":{}}})");
  ASSERT_OK(withMenu);
  EXPECT_EQ(2, requestRounds(*withMenu));
  EXPECT_EQ(2, withMenu->getMatchCount());
  checkFacet(*withMenu, "values", {{"Nike", 1}, {"Nikon", 1}});

  auto pair = runSelectionList(helper, std::format(R"({{"ops":{{
      "q":{{"top_docs":{{"query":{},"count_limit":-1}}}},
      "filtered":{{"top_docs":{{"query":{},"count_limit":-1{}}}}}}}}})", box, box, filter));
  ASSERT_OK(pair);
  EXPECT_EQ(2, requestRounds(*pair));
  for (auto [name, found, reading] : {std::tuple("q", 1, Reading::OTHER_CASE), {"filtered", 2, Reading::BEGINNING}}) {
    ASSERT_NE(nullptr, pair->docList(name));
    EXPECT_EQ(found, pair->getMatchCount(name));
    ASSERT_EQ(1u, pair->docList(name)->typed_values.size());
    EXPECT_EQ(reading, pair->docList(name)->typed_values.front().reading);
  }
}

TEST_F(InstantQueryTest, emptyListRespectsTheBeginningBudget) {
  using Reading = api::TypedValue::Reading;
  LuxirConfig config;
  config.search.multiterm_max_postings = 1;
  LuxirNode node(config);
  CollectionHelper limited(node);
  auto search = [&](std::string_view extra = "", int count = -1) {
    return runSelectionList(limited, std::format(R"({{"query":{{"instant_query":{{"q":"brand:ni",
        "fields":["title_un"],"relax":false,"qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true}}}}}}}},
        "count_limit":{}{}}})", count, extra), 1);
  };
  auto empty = search();
  ASSERT_OK(empty);
  EXPECT_EQ(1, requestRounds(*empty));
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "a", "brand_s", "ni", "tag_s", "exact"),
                                flatdoc("id", "b", "brand_s", "Nike", "tag_s", "prefix"),
                                flatdoc("id", "c", "brand_s", "Nikon", "tag_s", "prefix")}, UpdateMessage::COMMIT).success);
  auto exact = search();
  ASSERT_OK(exact);
  EXPECT_EQ(1, requestRounds(*exact));
  EXPECT_EQ(1, exact->getMatchCount());
  EXPECT_TRUE(exact->docList()->typed_values.empty());
  for (auto* record : exact->records) EXPECT_EQ(0, record->budget.postingsCharged());
  auto page = search(R"(,"limit":1)", 0);
  ASSERT_OK(page);
  EXPECT_EQ(1, requestRounds(*page));
  auto* root = static_cast<RootOp::Calc*>(page->rootCalc.get());
  const auto& op = static_cast<const TopDocsReq&>(*root->getOp().subOps.at("q"));
  EXPECT_EQ(1, op.topCount);
  EXPECT_EQ(0, op.requirements.countLimit);
  auto refused = search(R"(,"filter":["tag_s:prefix"])");
  ASSERT_OK(refused);
  EXPECT_EQ(2, requestRounds(*refused));
  EXPECT_EQ(0, refused->getMatchCount());
  ASSERT_EQ(1u, refused->docList()->typed_values.size());
  EXPECT_EQ(Reading::LIMITED, refused->docList()->typed_values.front().reading);
}

TEST_F(InstantQueryTest, caretBeginningNeedsOneRequiredBoxAtTheRoot) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "ni", "tag_s", "exact"),
                               flatdoc("id", "b", "brand_s", "Nike", "tag_s", "prefix")}, UpdateMessage::COMMIT).success);
  constexpr std::string_view box = R"({"instant_query":{"q":"brand:ni","fields":["title_un"],
        "relax":false,"qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}})";
  auto check = [&](std::string_view query) {
    SCOPED_TRACE(query);
    auto req = runSelectionList(helper, std::format(R"({{"query":{},"count_limit":-1,"filter":["tag_s:prefix"]}})", query));
    ASSERT_OK(req);
    EXPECT_EQ(1, requestRounds(*req));
    EXPECT_EQ(0, req->getMatchCount());
    auto notes = helper.getSearchEngine().explain(req->rawRequest(), {}).notes;
    EXPECT_TRUE(std::ranges::any_of(notes, [](const auto& note) { return note.contains("caret value uses the index-wide reading"); }));
  };
  check(std::format(R"({{"boolean":{{"filter":[{}]}}}})", box));
  check(std::format(R"({{"boolean":{{"optional":[{}],"min_match":1}}}})", box));
  check(std::format(R"({{"boolean":{{"required":[{0},{0}]}}}})", box));

  auto nested = runSelectionList(helper, std::format(R"({{"ops":{{"q":{{"top_docs":{{"ops":{{"child":{{"top_docs":{{
      "query":{},"count_limit":-1,"filter":["tag_s:prefix"]}}}}}}}}}}}}}})", box));
  ASSERT_OK(nested);
  EXPECT_EQ(1, requestRounds(*nested));
  ASSERT_NE(nullptr, nested->docList());
  auto child = nested->docList()->ops.find("child");
  ASSERT_NE(nullptr, child);
  EXPECT_EQ(0, (**child).docList()->found);

  auto fused = runSelectionList(helper, std::format(R"({{"ops":{{"f":{{"fusion":{{"rrf":{{}},"sources":{{
      "s":{{"query":{},"filter":["tag_s:prefix"]}}}}}}}}}}}})", box));
  ASSERT_OK(fused);
  EXPECT_EQ(1, requestRounds(*fused));
  EXPECT_EQ(0, fused->docList("f")->row_count);

  auto simple = runSelectionList(helper, R"({"query":{"simple_query":{"q":"brand:ni","fields":["title_un"],
      "qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}},"filter":["tag_s:prefix"],"count_limit":-1})");
  ASSERT_OK(simple);
  EXPECT_EQ(1, requestRounds(*simple));
  EXPECT_EQ(0, simple->getMatchCount());
  auto threshold = runSelectionList(helper, std::format(R"({{"query":{},"min_score":2,"count_limit":-1}})", box));
  ASSERT_OK(threshold);
  EXPECT_EQ(2, requestRounds(*threshold));
  EXPECT_EQ(0, threshold->getMatchCount());
  ASSERT_EQ(1u, threshold->docList()->typed_values.size());
  EXPECT_EQ(api::TypedValue::Reading::BEGINNING, threshold->docList()->typed_values.front().reading);
}

TEST_F(InstantQueryTest, emptyCaretValueAlsoHasNoHitsWithAStar) {
  helper.clear();
  const char* titles[] = {"gaming laptop", "office laptop", "office desktop", "monitor"};
  const char* brands[] = {"ni", "Nikon", "Nike", "Nokia", "Dell"};
  int prices[] = {0, 19, 20, 150, 190, 199, 200};
  std::vector<Doc> docs;
  for (int i = 0; i < 24; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", titles[rng.rint(std::size(titles))],
                           "brand_s", brands[rng.rint(std::size(brands))], "price_i", prices[rng.rint(std::size(prices))],
                           "tag_s", i % 2 == 0 ? "stock" : "backorder"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  const char* text[] = {"", "gaming ", "office laptop ", "monitor gaming ", "laptop stand "};
  const char* values[] = {"price:19", "price:20", "price:16", "brand:ni", "brand:no", "brand:de", "brand:xx"};
  for (auto relax : {"false", R"({"typos_below":3,"missing_below":2})"}) {
    for (int i = 0; i < 50; ++i) {
      auto q = std::format("{}{}", text[rng.rint(std::size(text))], values[rng.rint(std::size(values))]);
      bool inStock = rng.rint(2) == 1;
      SCOPED_TRACE(q);
      auto search = [&](std::string_view suffix) {
        return runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{
            "q":"{}{}","fields":["title_un"],"relax":{},"qualifiers":{{
            "price":{{"fields":["price_i"]}},"brand":{{"fields":["brand_s"],"filter":true}}}}}}}},
            "count_limit":-1{}}})", q, suffix, relax, inStock ? R"(,"filter":["tag_s:stock"])" : ""));
      };
      auto typed = search("");
      ASSERT_OK(typed);
      if (typed->getMatchCount() == 0) {
        auto star = search("*");
        ASSERT_OK(star);
        EXPECT_EQ(0, star->getMatchCount());
      }
    }
  }
}

// A list can take its matches from the cache and leave out its query. The menu beside it
// is there or not, whatever the list does.
TEST_F(InstantQueryTest, typedFacetBesideACachedList) {
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < 60; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", i % 2 ? "blade" : "runner",
                           "brand_s", i % 3 ? "Nike" : "Nikon", "year_i", 2000 + i % 4));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto idsOf = [](const LocalReq& req) {
    std::vector<std::string> out;
    for (const auto& doc : req.getDocs()) out.push_back(std::get<std::string>(*find(doc, "id")));
    return out;
  };
  for (std::string_view list : {R"(,"limit":3,"count_limit":0,"sort":["year_i asc","id asc"])",
                                R"(,"limit":3,"count_limit":0,"sort":["year_i asc","id asc"],"filter":["year_i:[2001 TO 2002]"])",
                                R"(,"limit":3,"count_limit":0)", R"(,"limit":3,"count_limit":1000)"}) {
    // Nothing is suggested for a range.
    for (auto [q, open] : {std::pair("brand:Nike", true), {"blade brand:Nike", true}, {"-brand:Nikon brand:Nike", true},
                           {"brand:Nike year:2001..2002", false}, {"-brand:Nikon year:2001..2002", false}}) {
      SCOPED_TRACE(std::format("{} {}", q, list));
      std::map<std::string, int64_t> menu;
      std::vector<std::string> ids;
      for (int repeat = 0; repeat < 8; repeat++) {
        auto req = suggest(helper, q, {}, "", list);
        ASSERT_OK(req);
        ASSERT_NE(nullptr, typedMenu(*req));
        EXPECT_EQ(open, typedMenu(*req)->typed.has_value());
        if (repeat == 0) {
          menu = choices(*typedMenu(*req));
          ids = idsOf(*req);
          EXPECT_EQ(3, ids.size());
        }
        EXPECT_EQ(menu, choices(*typedMenu(*req)));
        EXPECT_EQ(ids, idsOf(*req));
      }
    }
  }
}

TEST_F(InstantQueryTest, typedFacetUsesTheFixedBoxAndRoutedFilters) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "title_un", "blade", "brand_s", "Nike", "tenant_i", 1, "group_i", 1),
                               flatdoc("id", "b", "title_un", "runner", "brand_s", "Nikon", "tenant_i", 1, "group_i", 1),
                               flatdoc("id", "c", "title_un", "blade", "brand_s", "Nike", "tenant_i", 1, "group_i", 1)},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "d", "title_un", "blade", "brand_s", "ni", "tenant_i", 1, "group_i", 1),
                               flatdoc("id", "e", "title_un", "blade", "brand_s", "Nikon", "tenant_i", 2, "group_i", 1),
                               flatdoc("id", "dead", "title_un", "blade", "brand_s", "Nintendo", "tenant_i", 1)},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("dead", UpdateMessage::COMMIT).success);
  using Counts = std::map<std::string, int64_t>;
  auto check = [&](std::string_view q, const Counts& wanted, std::string_view list,
                   std::string_view domain = "", std::string_view settings = R"(,"relax":false)") {
    SCOPED_TRACE(q);
    auto at = q.find("brand:ni");
    std::optional<int32_t> caret = at == std::string_view::npos ? std::nullopt : std::optional((int32_t)at + 8);
    auto req = suggest(helper, q, caret, settings, list, domain);
    ASSERT_OK(req);
    auto* menu = typedMenu(*req);
    ASSERT_TRUE(menu && menu->typed);
    EXPECT_EQ(wanted, choices(*menu));
  };
  constexpr auto tenant = R"(,"filter":["tenant_i:1"])";
  check("blade brand:ni", {{"Nike", 2}, {"ni", 1}}, tenant);
  check("blade | brand:", {{"Nike", 2}, {"Nikon", 1}, {"ni", 1}}, tenant);
  check("blade | (runner brand:ni", {{"Nike", 2}, {"Nikon", 1}, {"ni", 1}}, tenant);
  check("blade | -brand:ni | runner", {{"Nike", 2}, {"Nikon", 1}, {"ni", 1}}, tenant);
  check("-(blade brand:ni)", {{"Nike", 2}, {"Nikon", 1}, {"ni", 1}}, tenant);
  check("blade brand:ni", {{"Nike", 2}, {"Nikon", 1}, {"ni", 1}}, tenant,
        R"(,"domain":{"query":{"all":true},"apply_parent_filters":true})");
  check("blade brand:ni", {{"ni", 1}}, tenant, R"(,"domain":{"filter":["brand_s:ni"]})");
  check("brand:ni", {{"Nike", 2}, {"Nikon", 1}, {"ni", 1}},
        R"(,"filter":["tenant_i:1",{"query":"brand_s:ni","except_ops":["values"]}])");
  constexpr auto orBox = R"(,"relax":false,"operator":"or")";
  check("+blade | brand:ni", {{"Nike", 2}, {"ni", 1}}, tenant, "", orBox);
  check("blade brand:ni", {{"Nike", 2}, {"ni", 1}}, tenant, "", orBox);
  check("blade | brand:ni runner", {{"Nike", 2}, {"Nikon", 1}, {"ni", 1}}, tenant, "", orBox);

  auto selected = runSelectionList(helper, R"({"query":{"instant_query":{
      "q":"brand:ni","fields":["title_un"],"prefix":false,"relax":false,
      "qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}},
      "ops":{"values":{"typed_facet":{}},"tenants":{"field_facet":{"field":"tenant_i","selected":[2]}}}})");
  ASSERT_OK(selected);
  ASSERT_NE(nullptr, typedMenu(*selected));
  EXPECT_EQ((Counts{{"Nikon", 1}}), choices(*typedMenu(*selected)));

  auto grouped = suggest(helper, "blade brand:ni", {}, R"(,"relax":false)",
                          R"(,"collapse":"group_i","filter":["tenant_i:1"])");
  ASSERT_OK(grouped);
  ASSERT_NE(nullptr, typedMenu(*grouped));
  EXPECT_EQ((Counts{{"Nike", 2}, {"ni", 1}}), choices(*typedMenu(*grouped)));
  EXPECT_EQ(1, grouped->docList()->found);
}

TEST_F(InstantQueryTest, typedFacetKeepsTheReadingsOfOtherValues) {
  LuxirConfig config;
  config.search.multiterm_max_expansions = 1;
  LuxirNode node(config);
  CollectionHelper limited(node);
  ASSERT_TRUE(limited.indexAll({
      flatdoc("id", "a", "brand_s", "Nike", "genre_s", "thriller", "year_i", 1998, "released_dt", "2012-04-01"),
      flatdoc("id", "b", "brand_s", "New Balance", "genre_s", "thriller", "year_i", 2018, "released_dt", "2018-04-01")
  }, UpdateMessage::COMMIT).success);
  for (auto [value, reading, count] : {
      std::tuple("brand:ni", api::TypedValue::Reading::NOT_FOUND, 0),
      std::tuple("year:19", api::TypedValue::Reading::NOT_FOUND, 0),
      std::tuple("released:2012-0", api::TypedValue::Reading::AS_TYPED, 0),
      std::tuple("year:2000..5", api::TypedValue::Reading::AS_TYPED, 0),
      std::tuple("brand:nike", api::TypedValue::Reading::OTHER_CASE, 1),
      std::tuple("year:1998", api::TypedValue::Reading::AS_TYPED, 1),
      std::tuple("brand:n", api::TypedValue::Reading::NOT_FOUND, 0)}) {
    SCOPED_TRACE(value);
    auto req = runSelectionList(limited, std::format(R"({{"count_limit":-1,"query":{{"instant_query":{{
        "q":"{} genre:t","fields":["title_un"],"relax":false,
        "qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true}},
          "year":{{"fields":["year_i"]}},"released":{{"fields":["released_dt"]}},
          "genre":{{"fields":["genre_s"],"filter":true}}}}}}}},
        "ops":{{"values":{{"typed_facet":{{}}}}}}}})", value));
    ASSERT_OK(req);
    EXPECT_EQ(count, req->docList()->found);
    auto reports = req->docList()->typed_values;
    auto other = std::ranges::find_if(reports, [](const auto& report) { return report.name != "genre"; });
    if (reading == api::TypedValue::Reading::AS_TYPED) {
      EXPECT_EQ(reports.end(), other);
    } else {
      ASSERT_NE(reports.end(), other);
      EXPECT_EQ(reading, other->reading);
    }
    auto* menu = typedMenu(*req);
    ASSERT_TRUE(menu && menu->typed);
    auto buckets = choices(*menu);
    if (count) EXPECT_EQ((std::map<std::string, int64_t>{{"thriller", count}}), buckets);
    else EXPECT_TRUE(buckets.empty());
  }
}

// With a menu as without it, typed text is no reason to warn.
TEST_F(InstantQueryTest, typedFacetAddsNoWarning) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "title_un", "blade", "brand_s", "Nike", "price_i", 5)}, UpdateMessage::COMMIT).success);
  auto req = runSelectionList(helper, R"({"query":{"instant_query":{"q":"price:abc blade~9 brand:ni","fields":["title_un"],
      "qualifiers":{"price":{"fields":["price_i"]},"brand":{"fields":["brand_s"],"filter":true}}}},
      "ops":{"values":{"typed_facet":{}}}})");
  ASSERT_OK(req);
  auto* menu = typedMenu(*req);
  ASSERT_TRUE(menu && menu->typed);
  EXPECT_TRUE(req->respWarnings().empty());
}

TEST_F(InstantQueryTest, typedFacetReturnsAnExactQuotedEdit) {
  helper.clear();
  constexpr std::string_view odd = "a\"b\\c\xc2\xab\xe2\x80\x9e\xef\xbc\x82\xf0\x9f\x8e\xb5";
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "odd", "brand_s", std::string(odd)),
                               flatdoc("id", "digit", "brand_s", "7up"),
                               flatdoc("id", "nike", "brand_s", "Nike"),
                               flatdoc("id", "ni", "brand_s", "ni"),
                               flatdoc("id", "bad", "brand_s", "a\x01")}, UpdateMessage::COMMIT).success);
  constexpr auto settings = R"(,"relax":false)";
  for (auto [q, caret, key, start, end] : {
      std::tuple{"brand:a", 7, odd, 6, 7},
      std::tuple{"brand:\"a\" | *:*", 8, odd, 6, 9},
      std::tuple{"brand:(-\"7", 10, std::string_view("7up"), 8, 10},
      std::tuple{"brand:NIq", 8, std::string_view("Nike"), 6, 9},
      std::tuple{"brand:( ", 7, std::string_view("Nike"), 7, 7}}) {
    SCOPED_TRACE(q);
    auto req = suggest(helper, q, caret, settings);
    ASSERT_OK(req);
    auto* menu = typedMenu(*req);
    ASSERT_TRUE(menu && menu->typed && menu->bucket_ids);
    EXPECT_EQ(start, menu->typed->start);
    EXPECT_EQ(end, menu->typed->end);
    auto labels = std::get<api::ColStr>(menu->bucket_ids->kind).v;
    auto chosen = std::ranges::find(labels, key);
    ASSERT_NE(labels.end(), chosen);
    ASSERT_EQ(labels.size(), menu->text.size());
    auto edit = menu->text[(size_t)(chosen - labels.begin())];
    EXPECT_TRUE(edit.starts_with('"') && edit.ends_with('"'));
    if (end == start || std::string_view(q).ends_with(" *:*")) continue;
    auto changed = std::string(q).replace((size_t)start, (size_t)(end - start), edit);
    auto hits = scores(type(changed, R"(,"relax":false,"qualifiers":{
        "brand":{"fields":["brand_s"],"filter":true}})", true));
    if (key == "7up") {
      EXPECT_FALSE(hits.contains("digit"));
      EXPECT_EQ(4u, hits.size());
    } else {
      EXPECT_EQ(1u, hits.size());
      EXPECT_TRUE(hits.contains(key == odd ? "odd" : "nike"));
    }
  }
  for (auto q : {"year:2", "brand:n*", "brand:n~0", "brand:a..b", "brand:ni "}) {
    auto req = suggest(helper, q);
    ASSERT_OK(req);
    ASSERT_NE(nullptr, typedMenu(*req));
    EXPECT_FALSE(typedMenu(*req)->typed);
  }
  auto empty = suggest(helper, "brand:zzz");
  ASSERT_OK(empty);
  ASSERT_TRUE(typedMenu(*empty) && typedMenu(*empty)->typed);
  EXPECT_TRUE(typedMenu(*empty)->counts.empty());
}

TEST_F(InstantQueryTest, typedFacetRoundTripsRandomQuotedValues) {
  helper.clear();
  constexpr std::string_view marks[] = {"a", " ", "\"", "\\", "\xc2\xab", "\xc2\xbb",
                                        "\xe2\x80\x9c", "\xe2\x80\x9d", "\xe2\x80\x9e", "\xe2\x80\x9f",
                                        "\xef\xbc\x82", "\xf0\x9f\x8e\xb5"};
  std::vector<Doc> docs;
  for (int i = 100; i < 120; i++) {
    std::string label = std::format("v{} ", i);
    for (int j = 0; j < 8; j++) label += marks[rng.rint((uint64_t)std::size(marks))];
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", "blade", "brand_s", label));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  for (int i = 100; i < 120; i++) {
    auto q = std::format("blade brand:v{} ", i);
    auto req = suggest(helper, q, (int32_t)q.size() - 1);
    ASSERT_OK(req);
    auto* menu = typedMenu(*req);
    ASSERT_TRUE(menu && menu->typed);
    ASSERT_EQ(1u, menu->text.size());
    size_t start = (size_t)menu->typed->start;
    q.replace(start, (size_t)menu->typed->end - start, menu->text[0]);
    auto hits = scores(type(q, R"(,"relax":false,"qualifiers":{"brand":{"fields":["brand_s"],"filter":true}})", true));
    EXPECT_EQ(1u, hits.size());
    EXPECT_TRUE(hits.contains(std::to_string(i)));
  }
}

TEST_F(InstantQueryTest, typedFacetSurvivesRetries) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "title_un", "blade", "brand_s", "Nike"),
                               flatdoc("id", "b", "title_un", "blame", "brand_s", "Nikon"),
                               flatdoc("id", "c", "title_un", "other", "brand_s", "Nico")}, UpdateMessage::COMMIT).success);
  auto retried = suggest(helper, "blade brand:ni", {}, R"(,"relax":{"typos_below":100,"max_missing":0})",
                          R"(,"batch_size":1)");
  ASSERT_OK(retried);
  EXPECT_GT(selectionStep(*retried), 0);
  ASSERT_NE(nullptr, typedMenu(*retried));
  EXPECT_EQ((std::map<std::string, int64_t>{{"Nike", 1}, {"Nikon", 1}}), choices(*typedMenu(*retried)));
  int menus = 0;
  for (const auto* response : retried->responses) {
    const auto* op = response->proto.ops.find("q");
    if (op && (**op).docList() && (**op).docList()->ops.contains("values")) menus++;
  }
  EXPECT_EQ(1, menus);
  EXPECT_EQ(1, std::ranges::count(retried->records, std::string_view("q/values"), &OpRecord::name));
}

TEST_F(InstantQueryTest, typedFacetRejectsUnsupportedRequestShapes) {
  constexpr auto box = R"({"instant_query":{"fields":["title_un"],"q":"brand:n","qualifiers":{
      "brand":{"fields":["brand_s"],"filter":true}}}})";
  for (const auto& json : {std::string(R"({"ops":{"q":{"typed_facet":{}}}})"),
                           std::format(R"({{"query":{{"boolean":{{"required":[{}]}}}},"ops":{{"values":{{"typed_facet":{{}}}}}}}})", box),
                           std::format(R"({{"query":{},"min_score":1,"ops":{{"values":{{"typed_facet":{{}}}}}}}})", box),
                           std::format(R"({{"query":{},"ops":{{"one":{{"typed_facet":{{}}}},"two":{{"typed_facet":{{}}}}}}}})", box)}) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main").execute();
    EXPECT_FALSE(req->ok()) << json;
    EXPECT_TRUE(req->errorMsg().contains("typed_facet")) << req->errorMsg();
  }
  for (auto q : {"brand:n", "brand:n*"}) {
    auto req = suggest(helper, q, {}, "", "", R"(,"domain":{"apply_parent_filters":true})");
    EXPECT_FALSE(req->ok());
    EXPECT_TRUE(req->errorMsg().contains("apply_parent_filters requires domain.query")) << req->errorMsg();
  }
}

TEST_F(InstantQueryTest, typedFacetRunsWhenAuthoredDomainsFillTheListPlan) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "n", "brand_s", "Nike")}, UpdateMessage::COMMIT).success);
  std::string ops = R"("values":{"typed_facet":{}})";
  for (size_t i = 0; i < DomainVariantPlan::MAX_NON_DEFAULT_VARIANTS; i++) {
    std::format_to(std::back_inserter(ops), R"(,"f{}":{{"field_facet":{{"field":"brand_s"}},"domain":{{"query":"views_i:{}"}}}})", i, i);
  }
  auto req = runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{
      "q":"brand:n","fields":["title_un"],"prefix":false,"relax":false,
      "qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true}}}}}}}},"limit":0,"count_limit":0,"ops":{{{}}}}})", ops));
  ASSERT_OK(req);
  ASSERT_NE(nullptr, typedMenu(*req));
  EXPECT_TRUE(typedMenu(*req)->typed);
  EXPECT_EQ(DomainVariantPlan::MAX_NON_DEFAULT_VARIANTS + 1, req->docList()->ops.size());
}

TEST_F(InstantQueryTest, typedFacetKeepsTheListPlanAndScores) {
  helper.clear();
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int i = 0; i < 256; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", i % 3 ? "blade runner" : "blade other runner",
                           "brand_s", i % 2 ? "Nike" : "Nikon", "year_i", 2000 + i));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto run = [&](std::string_view q, std::string_view filter, std::string_view sort, int64_t count, bool menu) {
    std::string_view ops = menu ? R"(,"ops":{"values":{"typed_facet":{}}})" : "";
    SkipStatsScope stats;
    auto req = runSelectionList(helper, std::format(R"({{"profile":true,"limit":3,"count_limit":{},
        "get_scores":{},"fields":["id"],"query":{{"instant_query":{{
          "q":"{}","fields":["title_un"],"relax":false,"prefix":false,
          "qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true}}}}}}}}
        {}{}{}}})", count, sort.empty(), q, filter, sort, ops), 1);
    auto* root = static_cast<RootOp::Calc*>(req->rootCalc.get());
    const auto& plan = static_cast<const TopDocsReq&>(*root->getOp().subOps.at("q"));
    EXPECT_TRUE(plan.subOps.empty());
    EXPECT_TRUE(plan.domainVariants.empty());
    EXPECT_FALSE(plan.requirements.needExactDomain);
    EXPECT_EQ(menu, root->getOp().subOps.contains("q/values"));
    EXPECT_FALSE(req->responses.back()->proto.ops.contains("q/values"));
    if (menu) {
      EXPECT_NE(nullptr, typedMenu(*req));
    }
    return std::tuple{std::move(req), SkipStats::constantLimitOnlyCollections,
                      SkipStats::cacheFirstFieldSortWeightSkips, SkipStats::wholeFieldSortHits};
  };
  auto compare = [&](std::string_view q, std::string_view filter, std::string_view sort, int64_t count) {
    auto [plain, early, cacheSkip, cacheHit] = run(q, filter, sort, count, false);
    auto [menu, menuEarly, menuCacheSkip, menuCacheHit] = run(q, filter, sort, count, true);
    if (sort.empty()) {
      expectSameList(*plain->docList(), *menu->docList(), "");
    } else {
      auto ids = [](const api::DocList& list) {
        auto values = std::get<api::ColStr>(list.columns.at("id").kind).v;
        return std::vector<std::string_view>(values.begin(), values.end());
      };
      EXPECT_EQ(ids(*plain->docList()), ids(*menu->docList()));
      EXPECT_EQ(plain->docList()->found, menu->docList()->found);
      EXPECT_EQ(plain->docList()->found_gte, menu->docList()->found_gte);
    }
    EXPECT_EQ(early, menuEarly);
    EXPECT_EQ(cacheSkip, menuCacheSkip);
    EXPECT_EQ(cacheHit, menuCacheHit);
    const auto& profile = menu->responses.back()->proto.profile;
    EXPECT_TRUE(profile);
    if (profile) {
      EXPECT_TRUE(std::ranges::any_of(profile->ops, [](const auto& op) { return op.name == "values"; }));
      EXPECT_FALSE(std::ranges::any_of(profile->ops, [](const auto& op) { return op.name.contains('/'); }));
    }
    return std::tuple{early, cacheSkip, cacheHit};
  };
  EXPECT_GT(std::get<0>(compare("brand:Nike", "", "", 0)), 0);
  compare("brand:", R"(,"filter":["year_i:[2010 TO 2020]"])", "", -1);
  // A filter exception for the menu cannot change the list's score.
  auto except = run("brand:", R"(,"filter":[{"query":"year_i:[2010 TO 2020]","except_ops":["values"]}])", "", -1, true);
  auto plain = run("brand:", R"(,"filter":["year_i:[2010 TO 2020]"])", "", -1, false);
  expectSameList(*std::get<0>(plain)->docList(), *std::get<0>(except)->docList(), "");
  auto scores = std::get<api::ColFloat>(std::get<0>(except)->docList()->columns.at("_score_").kind).v;
  EXPECT_TRUE(std::ranges::all_of(scores, [](float score) { return score == 0; }));
  constexpr auto sort = R"(,"sort":["year_i asc","id asc"])";
  constexpr auto phrase = R"(,"filter":[{"phrase":{"field":"title_un","text":"blade runner"}}])";
  for (int i = 0; i < 4; i++) run("brand:", phrase, sort, -1, false);
  auto [early, cacheSkip, cacheHit] = compare("brand:", phrase, sort, -1);
  EXPECT_GT(cacheSkip, 0);
  EXPECT_GT(cacheHit, 0);
  auto notes = helper.getSearchEngine().explain(std::get<0>(except)->rawRequest(), {}).notes;
  EXPECT_TRUE(std::ranges::any_of(notes, [](const auto& note) {
    return note.starts_with("op values:") && note.contains("brand_s");
  }));
  EXPECT_FALSE(std::ranges::any_of(notes, [](const auto& note) { return note.contains("q/values"); }));

  auto warned = suggest(helper, "brand:", {}, "", "",
      R"(,"domain":{"query":{"simple_query":{"q":"blade~3","fields":["title_un"]}}})");
  ASSERT_OK(warned);
  EXPECT_TRUE(std::ranges::any_of(warned->respWarnings(), [](const auto& warning) {
    return warning.code == "fuzzy_clamped" && warning.message.starts_with("op 'values': ");
  }));
}

TEST_F(InstantQueryTest, typedFacetUsesItsOwnExpansionLimits) {
  constexpr std::string_view codes[] = {"", "too_many_terms_examined", "too_many_expansion_postings", "too_many_expansions"};
  for (size_t kind = 0; kind < std::size(codes); kind++) {
    bool refused = false;
    bool succeeded = false;
    for (int cap = kind == 0 ? 0 : 1; cap <= (kind == 0 ? 0 : 12); cap++) {
      SCOPED_TRACE(::testing::Message() << codes[kind] << " " << cap);
      LuxirConfig config;
      if (kind == 1) config.search.multiterm_max_terms_examined = cap;
      if (kind == 2) config.search.multiterm_max_postings = cap;
      if (kind == 3) config.search.multiterm_max_expansions = cap;
      LuxirNode node(config);
      CollectionHelper limited(node);
      limited.getIndexWriter()->setAutomaticMerges(false);
      ASSERT_TRUE(limited.indexAll({
          flatdoc("id", "a", "title_un", "blade", "brand_s", "Ni", "tag_s", "prod1"),
          flatdoc("id", "b", "title_un", "blade", "brand_s", "Nike", "tag_s", "prod2")
      }, UpdateMessage::COMMIT).success);
      ASSERT_TRUE(limited.indexAll({
          flatdoc("id", "c", "title_un", "blade", "tag_s", "prod3"),
          flatdoc("id", "d", "title_un", "blade", "tag_s", "prod4")
      }, UpdateMessage::COMMIT).success);
      ASSERT_TRUE(limited.indexAll({flatdoc("id", "e", "title_un", "blade", "tag_s", "prod5")},
                                  UpdateMessage::COMMIT).success);
      auto run = [&](bool menu) {
        std::string_view op = menu ? R"(,"ops":{"values":{"typed_facet":{},
            "domain":{"filter":[{"prefix":{"field":"tag_s","prefix":"prod"}}]}}})" : "";
        auto req = localReq(limited.getSearchEngine());
        parseQueryRequest(std::format(R"({{"get_scores":true,"fields":["id"],"count_limit":-1,
            "query":{{"instant_query":{{"q":"blade brand:Ni","fields":["title_un"],"prefix":false,"relax":false,
              "qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true}}}}}}}}{}}})", op), req->rawRequest(), req->mr);
        req->collection("main").execute(1);
        return req;
      };
      auto plain = run(false);
      auto menu = run(true);
      ASSERT_OK(plain);
      if (menu->ok()) {
        succeeded = true;
        expectSameList(*plain->docList(), *menu->docList(), "");
      } else {
        refused = true;
        EXPECT_NE(0u, kind);
        EXPECT_EQ(codes[kind], menu->errorCode());
        EXPECT_TRUE(menu->errorMsg().contains("op 'values'")) << menu->errorMsg();
      }
    }
    EXPECT_TRUE(succeeded);
    EXPECT_EQ(kind != 0, refused);
  }
}

TEST_F(InstantQueryTest, typedFacetStartsASeparateAllowanceAfterCorrections) {
  LuxirConfig config;
  config.search.multiterm_max_terms_examined = 3;
  LuxirNode node(config);
  CollectionHelper limited(node);
  limited.getIndexWriter()->setAutomaticMerges(false);
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "a", "title_un", "blade", "brand_s", "Nike", "tag_s", "prod1")},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "b", "title_un", "blade", "tag_s", "prod2")},
                              UpdateMessage::COMMIT).success);
  // The first list step can keep the typed spelling, but the menu corrects
  // it into the part of the index the filter admits.
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "c", "title_un", "bladde")}, UpdateMessage::COMMIT).success);
  auto req = runSelectionList(limited, R"({"limit":0,"count_limit":-1,
      "query":{"instant_query":{"q":"bladde brand:","fields":["title_un"],"spacing":false,"relax":false,
        "qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}},
      "filter":[{"prefix":{"field":"tag_s","prefix":"prod"}}],
      "ops":{"values":{"typed_facet":{}}}})", 1);
  ASSERT_OK(req);
  EXPECT_EQ(0, req->docList()->found);
  auto* menu = typedMenu(*req);
  ASSERT_TRUE(menu && menu->typed);
  EXPECT_EQ((std::map<std::string, int64_t>{{"Nike", 1}}), choices(*menu));
  auto record = std::ranges::find(req->records, std::string_view("q/values"), &OpRecord::name);
  ASSERT_NE(req->records.end(), record);
  EXPECT_EQ(2, (*record)->budget.termsExamined());
}

TEST_F(InstantQueryTest, typedFacetReusesAnAdmittedBeginning) {
  LuxirConfig config;
  config.search.multiterm_max_postings = 2;
  LuxirNode node(config);
  CollectionHelper limited(node);
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "a", "brand_s", "Nike"),
                               flatdoc("id", "b", "brand_s", "Nikon")}, UpdateMessage::COMMIT).success);
  auto req = runSelectionList(limited, R"({"count_limit":-1,"query":{"instant_query":{
      "q":"brand:ni","fields":["title_un"],"relax":false,
      "qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}},"ops":{"values":{"typed_facet":{}}}})", 1);
  ASSERT_OK(req);
  ASSERT_TRUE(typedMenu(*req) && typedMenu(*req)->typed);
  EXPECT_EQ(2, req->docList()->found);
  auto record = std::ranges::find(req->records, std::string_view("q/values"), &OpRecord::name);
  ASSERT_NE(req->records.end(), record);
  EXPECT_EQ(0, (*record)->budget.postingsCharged());
}

TEST_F(InstantQueryTest, typedFacetFollowsFieldFacetLimits) {
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < 25; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "brand_s", std::format("brand{}", i)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  for (auto [limit, expected] : {std::pair("", 5), {R"("limit":0)", 0},
                                 {R"("limit":30)", 25}, {R"("limit":-2)", 25}}) {
    SCOPED_TRACE(limit);
    auto req = runSelectionList(helper, std::format(R"({{"limit":0,"count_limit":0,
        "query":{{"instant_query":{{"q":"brand:","fields":["title_un"],
          "qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true}}}}}}}},
        "ops":{{"values":{{"typed_facet":{{{}}}}}}}}})", limit));
    ASSERT_OK(req);
    ASSERT_EQ(1u, req->responses.size());
    auto* menu = typedMenu(*req);
    ASSERT_TRUE(menu && menu->typed);
    EXPECT_EQ(expected, menu->counts.size());
    EXPECT_EQ(expected, menu->text.size());
  }
}

TEST_F(InstantQueryTest, typedFacetClosesAtPrefixLimits) {
  LuxirConfig config;
  config.search.multiterm_min_prefix_length = 2;
  config.search.multiterm_max_expansions = 1;
  LuxirNode node(config);
  CollectionHelper limited(node);
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "a", "brand_s", "Nike"),
                               flatdoc("id", "b", "brand_s", "Nikon")}, UpdateMessage::COMMIT).success);
  for (auto q : {"brand:N", "brand:NI"}) {
    auto req = suggest(limited, q);
    ASSERT_OK(req);
    ASSERT_NE(nullptr, typedMenu(*req));
    EXPECT_FALSE(typedMenu(*req)->typed);
    EXPECT_TRUE(typedMenu(*req)->counts.empty());
  }
  auto empty = suggest(limited, "brand:");
  ASSERT_OK(empty);
  ASSERT_TRUE(typedMenu(*empty) && typedMenu(*empty)->typed);
  EXPECT_EQ(2u, typedMenu(*empty)->counts.size());
}

TEST_F(InstantQueryTest, stringReadingSurvivesRelaxationWithinOneExpansionBudget) {
  LuxirConfig config;
  config.search.multiterm_max_postings = 3;
  LuxirNode node(config);
  CollectionHelper limited(node);
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "a", "title_un", "runner", "brand_s", "Nike"),
                               flatdoc("id", "b", "title_un", "runer", "brand_s", "Nike"),
                               flatdoc("id", "c", "title_un", "runner", "brand_s", "Nikon")},
                              UpdateMessage::COMMIT).success);
  auto req = runSelectionList(limited, R"({"fields":["id"],"limit":-1,"count_limit":-1,
      "query":{"instant_query":{"q":"runner brand:ni","fields":["title_un"],"spacing":false,
        "qualifiers":{"brand":{"fields":["brand_s"],"filter":true}},
        "relax":{"typos_below":10,"max_missing":0}}}})", 1);
  ASSERT_OK(req);
  EXPECT_GT(selectionStep(*req), 0);
  EXPECT_EQ(3, req->getMatchCount());
  EXPECT_EQ(3u, req->getAllDocs().size());
  ASSERT_EQ(1u, req->docList()->typed_values.size());
  EXPECT_EQ(api::TypedValue::Reading::BEGINNING, req->docList()->typed_values.front().reading);
}

void expectSameCounts(const api::DocList& want, const api::DocList& got) {
  EXPECT_EQ(want.found, got.found);
  EXPECT_EQ(want.found_gte, got.found_gte);
  EXPECT_EQ(want.found_complete, got.found_complete);
}

void expectSameRows(const api::DocList& want, const api::DocList& got, std::string_view facetName) {
  auto facet = [&](const api::DocList& list) {
    std::string json;
    if (const auto* op = list.ops.find(facetName)) {
      EXPECT_TRUE(api::write_json(**op, json));
    }
    return json;
  };
  EXPECT_EQ(facet(want), facet(got));
  ASSERT_EQ(want.row_count, got.row_count);
  if (want.row_count == 0) return;
  auto ids = [](const api::DocList& list) {
    auto values = std::get<api::ColStr>(list.columns.at("id").kind).v;
    return std::vector<std::string_view>(values.begin(), values.end());
  };
  EXPECT_EQ(ids(want), ids(got));
  auto bits = [](const api::DocList& list) {
    std::vector<uint32_t> scores;
    for (float score : std::get<api::ColFloat>(list.columns.at("_score_").kind).v) {
      scores.push_back(std::bit_cast<uint32_t>(score));
    }
    return scores;
  };
  EXPECT_EQ(bits(want), bits(got));
}

void expectSameList(const api::DocList& want, const api::DocList& got, std::string_view facetName) {
  expectSameCounts(want, got);
  expectSameRows(want, got, facetName);
}

} // namespace

TEST_F(InstantQueryTest, rankingPublishesOnlyPartsAfterTheOwnerWindow) {
  SearchOverridesGuard overrides(segmentPartDocs, disableTopDocsFilterFold);
  segmentPartDocs = 4096;
  disableTopDocsFilterFold = true;
  helper.clear();
  constexpr int32_t resume = 3 * 4096 + 13;
  constexpr int32_t tail = 5 * 4096 + 13;
  std::vector<Doc> docs;
  for (int32_t i = 0; i < 6 * 4096; i++) {
    auto gate = i == resume - 256 || i == resume - 1 || i == resume || i == 4 * 4096 || i == 5 * 4096
        ? "split" : i == tail - 1 || i == tail + 256 ? "tail" : "other";
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", i % 2 ? "blade" : "guard bladed blade",
                           "gate_s", gate, "tag_s", i % 2 ? "odd" : "even"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_EQ(1u, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());
  oneapi::tbb::global_control width(oneapi::tbb::global_control::max_allowed_parallelism, 8);
  auto run = [&](std::string_view gate, int32_t parallel) {
    return runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{"q":"guard bla","fields":["title_un"],
        "typos":false,"spacing":false,"proximity":false,
        "relax":{{"typos_below":10,"missing_below":10,"max_missing":1}}}}}},
        "filter":["gate_s:{}"],"count_limit":-1,"limit":10,"fields":["id"],"get_scores":true,
        "ops":{{"tag":{{"field_facet":{{"field":"tag_s"}}}}}}}})", gate), parallel);
  };
  for (auto gate : {"split", "tail"}) {
    SCOPED_TRACE(gate);
    bool splits = std::string_view(gate) == "split";
    auto serial = run(gate, -2);
    ASSERT_OK(serial);
    ASSERT_EQ(splits ? 5 : 2, serial->getMatchCount());
    EXPECT_EQ(splits ? 3 : 1, serial->docList()->found_complete);
    ASSERT_NE(nullptr, serial->docList()->ops.find("tag"));
    uint64_t published = fanoutPublishedStreams.load();
    uint64_t opened = fanoutRankingStreamsOpened.load();
    std::vector<int32_t> frontiers;
    if (splits) {
      Signal::listen("rankingOwnerStart", [&](void* position, void*, void*) -> void* {
        frontiers.push_back(*static_cast<const int32_t*>(position));
        auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (fanoutRankingStreamsOpened.load() == opened && std::chrono::steady_clock::now() < until) {
          pollReadRequest();
          std::this_thread::yield();
        }
        return nullptr;
      });
    }
    auto stop = scope_guard([] { Signal::unlisten("rankingOwnerStart"); });
    auto parallel = run(gate, -1);
    ASSERT_OK(parallel);
    expectSameList(*serial->docList(), *parallel->docList(), "tag");
    // The complete and relaxed passes each publish two helpers.
    EXPECT_EQ(published + (splits ? 4u : 0u), fanoutPublishedStreams.load());
    if (splits) {
      EXPECT_EQ(std::vector<int32_t>({resume, resume}), frontiers);
      EXPECT_GT(fanoutRankingStreamsOpened.load(), opened);
    }
  }
}

TEST_F(InstantQueryTest, typedTextIsDividedOnceItsFiltersAreCached) {
  SearchOverridesGuard overrides(segmentPartDocs, disableTopDocsFilterFold);
  segmentPartDocs = 4096;
  helper.clear();
  std::vector<Doc> docs;
  for (int32_t i = 0; i < 6 * 4096; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", i % 4096 == 0 ? "blade guard" : i % 3 ? "blade" : "guard",
                           "cat_i", i % 20, "views_i", (i * 7919) % 5000));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto& readers = helper.getIndexWriter()->snapshots.readers;
  // Two searches of the request: for all words, then with one of them missing.
  auto run = [&](std::string_view filters, int32_t parallel) {
    return runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{"q":"guard blade","fields":["title_un"],
        "typos":false,"spacing":false,"relax":{{"typos_below":10,"missing_below":10,"max_missing":1}},
        "popularity":{{"field":"views_i","reference":1000}}}}}},"filter":[{}],"limit":10,"fields":["id"],
        "get_scores":true}})", filters), parallel);
  };
  auto published = [&](std::string_view filters) {
    auto serial = run(filters, -2);
    uint64_t before = fanoutPublishedStreams.load();
    auto parallel = run(filters, -1);
    uint64_t after = fanoutPublishedStreams.load();
    EXPECT_TRUE(serial->ok() && parallel->ok());
    expectSameList(*serial->docList(), *parallel->docList(), "");
    return after - before;
  };
  readers.filterCache = nullptr;
  EXPECT_EQ(0u, published(R"("cat_i:[0 TO 9]")"));
  readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  for (int i = 0; i < 3; i++) published(R"("cat_i:[0 TO 9]")");
  uint64_t cached = published(R"("cat_i:[0 TO 9]")");
  disableTopDocsFilterFold = true;
  uint64_t apart = published(R"("cat_i:[0 TO 9]")");
  disableTopDocsFilterFold = false;
  EXPECT_LT(0u, cached);
  EXPECT_EQ(apart, cached);
  // One that is not cached yet keeps them all in the query.
  EXPECT_EQ(0u, [&] {
    uint64_t before = fanoutPublishedStreams.load();
    EXPECT_OK(run(R"("cat_i:[0 TO 9]","views_i:[100 TO 4000]")", -1));
    return fanoutPublishedStreams.load() - before;
  }());
}

TEST_F(InstantQueryTest, sparseScoredConjunctionPausesBeforeItsFirstMatch) {
  helper.clear();
  constexpr int32_t firstMatch = 4 * 4096 + 5;
  constexpr int32_t secondMatch = 5 * 4096 + 7;
  std::vector<Doc> docs;
  for (int32_t i = 0; i < 6 * 4096; i++) {
    const char* words[] = {"anchor", "runner", "anchorage", "running"};
    auto title = i == firstMatch || i == secondMatch ? "anchor runner" : words[i % 4];
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", title));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments()[0];
  MemPool pool;
  Query::Context context(pool, *reader);
  std::array places{TypedWords::Place{}};
  std::array fields{TypedWords::Field{"title_un"}};
  std::array anchors{TypedWords::Word{.form = "anch", .unfinished = true}};
  std::array runners{TypedWords::Word{.form = "runn", .unfinished = true}};
  TypedWords anchorWords(places, fields, anchors), runnerWords(places, fields, runners);
  anchorWords.rules.replaceMissing = runnerWords.rules.replaceMissing = false;
  TypoQuery anchor(anchorWords, 0.0f, 0), runner(runnerWords, 0.0f, 0);
  std::array<Query*, 2> required{&anchor, &runner};
  BooleanQuery query(required, {}, {}, {});
  auto* supplier = query.createWeight(context, Query::NEED_SCORES)->scorerSupplier(pool, segment);
  ASSERT_NE(nullptr, supplier);
  auto plan = supplier->planBulk(Query::ExecutionUse::SCORED_WINDOWS, {});
  ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
  auto* bulk = dynamic_cast<BooleanQuery::ConjunctionBulkScorer*>(supplier->buildBulk(pool, plan));
  ASSERT_NE(nullptr, bulk);
  bulk->setTopKDepth(10, false);

  ScoreWindow out;
  float floor = std::numeric_limits<float>::lowest();
  int32_t limit = segment.maxDoc();
  bulk->pauseAt(4096);
  int32_t cursor = bulk->scoreNextWindow(out, nullptr, 0, limit, floor);
  EXPECT_GE(cursor, 4096);
  ASSERT_LT(cursor, firstMatch);
  EXPECT_EQ(0, out.size);
  bulk->pauseAt(PostingsReader::END);
  std::vector<int32_t> found;
  while (cursor < limit) {
    int32_t next = bulk->scoreNextWindow(out, nullptr, cursor, limit, floor);
    ASSERT_GT(next, cursor);
    found.insert(found.end(), out.docs.begin(), out.docs.begin() + out.size);
    cursor = next;
  }
  EXPECT_EQ(std::vector<int32_t>({firstMatch, secondMatch}), found);
}

TEST_F(InstantQueryTest, expansionStreamsPreserveScoresCountsAndDomains) {
  SearchOverridesGuard overrides(segmentPartDocs, rankingMinGrainNs, MultiTermQuery::Weight::maxLazyStateBytes);
  segmentPartDocs = 4096;
  rankingMinGrainNs = 1;
  helper.clear();
  auto& readers = helper.getIndexWriter()->snapshots.readers;
  readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  std::vector<Doc> docs;
  for (int i = 0; i < 6 * 4096; i++) {
    const char* words[] = {"blade runner witness", "bladed running witness", "blade runner",
                           "bladexu marker", "blaze runner witness", "runner blade"};
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", words[i % std::size(words)],
                          "views_i", i % 83, "tag_s", i < segmentPartDocs ? "early" : i % 5 ? "keep" : "drop"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_EQ(1u, readers.getReader()->segments().size());
  auto typed = [](std::string_view text, std::string_view settings = "", int32_t maxMissing = 0) {
    return std::format(R"({{"instant_query":{{"q":"{}","fields":["title_un"],
        "relax":{{"typos_below":30000,"missing_below":30000,"max_missing":{}}}{}}}}})", text, maxMissing, settings);
  };
  auto search = [&](std::string_view query, int parallel, std::string_view settings = "") {
    return runSelectionList(helper, std::format(
        R"({{"query":{},"limit":13,"get_scores":true,"fields":["id"]{}}})", query, settings), parallel);
  };
  auto compare = [&](std::string_view query, std::string_view settings = "", bool splits = false) {
    SCOPED_TRACE(std::format("{} {}", query, settings));
    auto serial = search(query, -2, settings);
    ASSERT_OK(serial);
    ASSERT_NE(nullptr, serial->docList());
    ASSERT_GT(serial->docList()->row_count, 0);
    uint64_t streams = fanoutPublishedStreams.load();
    for (int i = 0; i < 3; i++) {
      auto divided = search(query, -1, settings);
      ASSERT_OK(divided);
      expectSameList(*serial->docList(), *divided->docList(), "tag");
      EXPECT_EQ(serial->docList()->found_estimated, divided->docList()->found_estimated);
    }
    if (splits) {
      EXPECT_GT(fanoutPublishedStreams.load(), streams);
    }
  };
  uint64_t streams = fanoutPublishedStreams.load();
  for (auto text : {"b", "bl", "bla", "blade ru", "blade runner wi", "balde ru"}) {
    compare(typed(text));
  }
  EXPECT_GT(fanoutPublishedStreams.load(), streams);
  compare(typed("blade ru", R"(,"popularity":{"field":"views_i","reference":20})"), "", true);
  compare(typed("blade ru"), R"(,"count_limit":-1)", true);
  compare(typed("blade ru"), R"(,"count_limit":37)");
  compare(typed("blade ru"), R"(,"count_limit":-1,"ops":{"tag":{"field_facet":{"field":"tag_s"}}})", true);
  compare(typed("blade runner wi", "", 1), R"(,"count_limit":-1,"ops":{"tag":{"field_facet":{"field":"tag_s"}}})");
  compare(typed("bladeru"));

  compare(typed("b"), R"(,"count_limit":-1,"filter":["tag_s:keep"])");

  for (std::string_view query : {R"({"prefix":{"field":"title_un","prefix":"bla"}})",
                                R"({"wildcard":{"field":"title_un","pattern":"bla?e"}})",
                                R"({"fuzzy":{"field":"title_un","term":"blxde","max_edits":1}})"}) {
    compare(query, R"(,"count_limit":-1)");
    compare(std::format(R"({{"boolean":{{"optional":[{},"title_un:runner"]}}}})", query), "", true);
    compare(typed("ru"), std::format(R"(,"count_limit":-1,"filter":[{}])", query));
  }

  auto cached = std::format(R"({{"boolean":{{"required":[{}],"filter":[{{"prefix":{{
      "field":"title_un","prefix":"ru"}}}}]}}}})", typed("bl"));
  uint64_t opened = fanoutRankingStreamsOpened.load();
  uint64_t cacheHits = readers.filterCache->counters().hits;
  compare(cached, R"(,"count_limit":-1)");
  EXPECT_EQ(opened, fanoutRankingStreamsOpened.load());
  EXPECT_GT(readers.filterCache->counters().hits, cacheHits);

  MultiTermQuery::Weight::maxLazyStateBytes = sizeof(TermsEnum::PostingsState);
  compare(typed("b"), R"(,"count_limit":-1)", true);
}

TEST_F(InstantQueryTest, openQuoteTryAtTheGateAndChildLists) {
  SearchOverridesGuard restore(TopDocsReq::disableOpenQuoteTryForTests, forcedDateMathNowEpochMillis);
  forcedDateMathNowEpochMillis = *parseDateToEpochMillis("2026-01-01");
  constexpr std::string_view query = R"({"profile":true,"query":{"instant_query":{
      "q":"anchor \"red fo","fields":["title_un"],"proximity":false,
      "popularity":{"field":"views_i","reference":10},
      "recency":{"field":"released_dt","half_life":"1y"},
      "relax":{"typos_below":20,"missing_below":0}}},"limit":10,"get_scores":true,"fields":["id"])";
  constexpr std::string_view tags = R"(,"ops":{"tags":{"field_facet":{"field":"tag_s"}}})";
  for (int confirmed : {19, 20, 21}) {
    SCOPED_TRACE(confirmed);
    helper.clear();
    helper.collection().setSchema(Schema::createDefaultSchema(true));
    helper.getIndexWriter()->setAutomaticMerges(false);
    for (int first : {0, 40}) {
      std::vector<Doc> docs;
      for (int i = first; i < first + (first == 0 ? 40 : 41); ++i) {
        bool promoted = i <= confirmed;
        bool phrase = promoted || (confirmed == 21 && i == 80);
        docs.push_back(flatdoc("id", std::to_string(i), "views_i", promoted ? 100 : 0, "tag_s", phrase ? "phrase" : "separate",
            "released_dt", "2025-01-01", "title_un", phrase ? "anchor red fox spacer" : "anchor red spacer fox"));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    ASSERT_TRUE(helper.deleteById("0", UpdateMessage::COMMIT).success);
    auto runRoute = [&](bool walk, std::string_view extra) {
      TopDocsReq::disableOpenQuoteTryForTests = walk;
      return runSelectionList(helper, std::format("{}{}}}", query, extra));
    };
    auto fast = runRoute(false, tags);
    auto walk = runRoute(true, tags);
    ASSERT_OK(fast);
    ASSERT_OK(walk);
    EXPECT_EQ(ranked(*walk), ranked(*fast));
    EXPECT_FALSE(fast->docList()->found.has_value());
    const bool retry = confirmed < 20;
    auto detail = openQuoteDetail(*fast);
    EXPECT_TRUE(detail.contains(std::format("64 candidates, confirmed {}", confirmed))) << detail;
    EXPECT_TRUE(detail.contains(retry ? "retry at depth" : "taken")) << detail;
    EXPECT_EQ(retry ? 1 : 0, selectionStep(*fast));
    EXPECT_TRUE(openQuoteDetail(*walk).empty());

    const int phrases = confirmed + (confirmed == 21);
    const auto* finalList = fast->responses.back()->proto.ops.at("q")->docList();
    const auto& facet = *finalList->ops.at("tags")->facetResult();
    ASSERT_EQ(retry ? 1u : 2u, facet.counts.size());
    auto buckets = std::get<api::ColStr>(facet.bucket_ids->kind).v;
    auto phrase = std::ranges::find(buckets, std::string_view("phrase"));
    ASSERT_NE(buckets.end(), phrase);
    EXPECT_EQ(phrases, facet.counts[(size_t)(phrase - buckets.begin())]);
    if (!retry) {
      auto separate = std::ranges::find(buckets, std::string_view("separate"));
      ASSERT_NE(buckets.end(), separate);
      EXPECT_EQ(80 - phrases, facet.counts[(size_t)(separate - buckets.begin())]);
    }

    auto exactOptions = std::format(R"(,"count_limit":-1,"offset":2{})", tags);
    auto counted = runRoute(false, exactOptions);
    auto countedSlowly = runRoute(true, exactOptions);
    ASSERT_OK(counted);
    ASSERT_OK(countedSlowly);
    expectSameList(*countedSlowly->docList(), *counted->docList(), "tags");
    EXPECT_EQ(phrases, counted->docList()->found);
    auto attempts = quoteAttempts(*counted);
    ASSERT_EQ(retry ? 2u : 1u, attempts.size());
    EXPECT_TRUE(attempts.back().contains(retry ? "retry with phrase" : "page taken, counting phrase"));
    for (const auto* req : {&*fast, &*counted}) {
      for (const auto& op : req->responses.back()->proto.profile->ops) {
        if (op.name == "q") { EXPECT_FALSE(op.pieces.empty()); }
      }
    }

    if (confirmed != 20) continue;
    auto estimated = runRoute(false, R"(,"count_limit":-2)");
    auto bounded = runRoute(false, R"(,"count_limit":20)");
    auto flagged = runRoute(false, R"(,"flags":["estimate_count"])");
    ASSERT_OK(estimated);
    ASSERT_OK(bounded);
    ASSERT_OK(flagged);
    EXPECT_EQ(estimated->docList()->found, flagged->docList()->found);
    EXPECT_TRUE(openQuoteDetail(*flagged).contains("taken"));
    EXPECT_TRUE(openQuoteDetail(*estimated).contains("taken"));
    EXPECT_TRUE(openQuoteDetail(*bounded).contains("taken"));
    EXPECT_EQ(20, estimated->docList()->found);  // The sampler can count this segment cheaply.
    EXPECT_FALSE(estimated->docList()->found_estimated);
    EXPECT_EQ(20, bounded->docList()->found);
    EXPECT_TRUE(bounded->docList()->found_gte);

    for (auto count : {0, 20, 21, 100, -1, -2}) {
      SCOPED_TRACE(count);
      auto options = std::format(R"(,"flags":["estimate_count"],"count_limit":{})", count);
      auto checked = runRoute(false, options);
      auto exact = runRoute(true, options);
      ASSERT_OK(checked);
      ASSERT_OK(exact);
      EXPECT_EQ(ranked(*exact), ranked(*checked));
      EXPECT_EQ(exact->docList()->found, checked->docList()->found);
      EXPECT_FALSE(checked->docList()->found_estimated);
      if (count == 21) { EXPECT_TRUE(openQuoteDetail(*checked).contains("retry at depth")); }
      if (count == 100) { EXPECT_TRUE(openQuoteDetail(*checked).empty()); }
    }

    auto childLists = [&](bool walkQuote) {
      return runRoute(walkQuote, R"(,"ops":{
        "rows":{"top_docs":{"limit":-1,"batch_size":2,"sort":["id asc"],"fields":["id"]}},
        "tags":{"field_facet":{"field":"tag_s","ops":{
          "sample":{"top_docs":{"limit":40,"sort":["id asc"],"fields":["id"]}}}}}})");
    };
    auto withLists = childLists(false);
    auto walked = childLists(true);
    ASSERT_OK(withLists);
    ASSERT_OK(walked);
    EXPECT_TRUE(openQuoteDetail(*withLists).empty());
    EXPECT_EQ(ranked(*walked), ranked(*withLists));
    auto childIds = [](const LocalReq& request) {
      std::vector<std::string_view> ids;
      for (const auto* response : request.responses) {
        const auto* result = response->proto.ops.find("q");
        const auto* rows = result ? (**result).docList()->ops.find("rows") : nullptr;
        if (!rows || (**rows).docList()->row_count == 0) continue;
        auto batch = std::get<api::ColStr>((**rows).docList()->columns.at("id").kind).v;
        ids.insert(ids.end(), batch.begin(), batch.end());
      }
      return ids;
    };
    auto ids = childIds(*withLists);
    EXPECT_EQ(childIds(*walked), ids);
    ASSERT_EQ((size_t)confirmed, ids.size());
    EXPECT_TRUE(std::ranges::all_of(ids, [&](auto id) { return std::stoi(std::string(id)) <= confirmed; }));
    auto* foundTags = withLists->responses.back()->proto.ops.at("q")->docList()->ops.at("tags")->facetResult();
    ASSERT_EQ(1u, foundTags->counts.size());
    auto samples = std::get<api::ArrVal>(foundTags->ops.at("sample")->kind).v;
    ASSERT_EQ(1u, samples.size());
    EXPECT_EQ(confirmed, samples[0].docList()->row_count);
    EXPECT_TRUE(std::ranges::equal(ids, std::get<api::ColStr>(samples[0].docList()->columns.at("id").kind).v));

    // A list below a facet needs the exact domain even without a direct child list.
    auto nested = runRoute(false, R"(,"ops":{"tags":{"field_facet":{"field":"tag_s","ops":{
        "sample":{"top_docs":{"limit":40}}}}}})");
    ASSERT_OK(nested);
    EXPECT_TRUE(openQuoteDetail(*nested).empty());
    EXPECT_EQ(1u, nested->docList()->ops.at("tags")->facetResult()->counts.size());
  }
}

TEST_F(InstantQueryTest, openQuoteChoosesOneDeeperTry) {
  SearchOverridesGuard restore(TopDocsReq::disableOpenQuoteTryForTests);
  struct Case {
    int words, finished, firstHit, moreHits, limit, secondDepth;
    bool early;
    std::string_view finalAction;
  };
  for (const auto& c : {
           Case{240, 12, 0, 12, 10, 0, false, "taken"},
           Case{3000, 3000, 90, 12, 10, 2560, true, "page taken, counting phrase"},
           Case{2400, 200, 96, 12, 10, 4096, false, "taken"},
           Case{4500, 4500, 4200, 12, 32, 4096, false, "retry with phrase"},
           Case{4500, 4500, 4200, 12, 32, 4096, true, "retry with phrase"},
           Case{2400, 200, 200, 0, 10, 4096, false, "taken"},
       }) {
    SCOPED_TRACE(std::format("{} words, {} finished, hits at {}, early {}", c.words, c.finished, c.firstHit, c.early));
    helper.clear();
    SchemaBuilder schema;
    auto& title = schema.field("title_un");
    title.parent = "_un";
    title.common_grams = 1500;
    schema.set(helper.collection());
    CollectionHelper::UpdateBuilder docs;
    for (int i = 0; i < c.words; ++i) {
      bool hit = (c.early && i == 0) || (i >= c.firstHit && i < c.firstHit + c.moreHits);
      docs.add(flatdoc("id", std::to_string(i), "title_un", hit ? "alpha beta water gap"
              : i < c.finished ? "alpha beta gap water" : "alpha gap beta water"));
    }
    ASSERT_TRUE(helper.submit(docs.commit()).success);
    auto search = [&](bool oracle, bool disablePairs = false) {
      TopDocsReq::disableOpenQuoteTryForTests = oracle;
      return runSelectionList(helper, std::format(R"({{"profile":true,"flags":{},"query":{{"instant_query":{{
          "q":"\"alpha beta wa","fields":["title_un"],"relax":false,"proximity":false}}}},
          "limit":{},"count_limit":-1,"get_scores":true,"fields":["id"]}})",
          disablePairs ? R"(["no_common_grams"])" : "[]", c.limit), 1);
    };
    auto tried = search(false);
    auto oracle = search(true);
    ASSERT_OK(tried);
    ASSERT_OK(oracle);
    EXPECT_EQ(ranked(*oracle), ranked(*tried));
    expectSameCounts(*oracle->docList(), *tried->docList());
    EXPECT_EQ(c.moreHits + c.early, tried->docList()->found);
    auto attempts = quoteAttempts(*tried);
    ASSERT_EQ(c.secondDepth ? 2u : 1u, attempts.size());
    EXPECT_TRUE(attempts.front().contains("depth 64"));
    EXPECT_TRUE(attempts.front().contains("filtered 1 segments"));
    EXPECT_TRUE(attempts.back().contains(c.finalAction)) << attempts.back();
    if (c.secondDepth) {
      EXPECT_TRUE(attempts.front().contains(std::format("retry at depth {}", c.secondDepth))) << attempts.front();
      EXPECT_TRUE(attempts.back().contains(std::format("depth {}, checked {}, reused 64",
          c.secondDepth, std::min(c.finished, c.secondDepth) - 64))) << attempts.back();
    }
    if (c.words == 240) {
      auto bypassed = search(false, true);
      ASSERT_OK(bypassed);
      EXPECT_EQ(ranked(*oracle), ranked(*bypassed));
      EXPECT_TRUE(openQuoteDetail(*bypassed).contains("64 candidates, confirmed 12"));
      EXPECT_TRUE(openQuoteDetail(*bypassed).contains("filtered 0 segments"));
    }
  }
}

TEST_F(InstantQueryTest, openQuoteLeadParityAcrossFieldsAndSegments) {
  helper.clear();
  helper.getIndexWriter()->setAutomaticMerges(false);
  SearchOverridesGuard restore(TopDocsReq::disableOpenQuoteTryForTests);
  std::minstd_rand rng(32041);
  constexpr std::array words{"red", "green", "blue", "water", "watch"};
  auto text = [&] {
    std::string result;
    for (int i = 0; i < 14; ++i) {
      if (i) result += ' ';
      result += words[rng() % words.size()];
    }
    return result;
  };
  for (int segment = 0; segment < 3; ++segment) {
    SchemaBuilder schema;
    auto& title = schema.field("title_un");
    title.parent = "_un";
    auto& body = schema.field("body_un");
    body.parent = "_un";
    schema.analyzer(body, "whitespace", {"lowercase"});
    if (segment > 0) title.common_grams = 1500;
    if (segment == 2) body.common_grams = 1500;
    schema.set(helper.collection());
    CollectionHelper::UpdateBuilder docs;
    for (int i = 0; i < 125; ++i) {
      docs.add(flatdoc("id", std::format("{}-{}", segment, i), "title_un", text(),
                       "body_un", "RED " + text(), "tag_s", i % 2 ? "odd" : "even"));
    }
    docs.add(flatdoc("id", std::format("body-{}", segment), "title_un", "water red blue",
                     "body_un", "RED BLUE WATER", "tag_s", "even"));
    ASSERT_TRUE(helper.submit(docs.commit()).success);
  }
  ASSERT_TRUE(helper.deleteById("2-4", UpdateMessage::COMMIT).success);
  for (int i = 0; i < 18; ++i) {
    std::string finished = i == 0 ? "red blue " : "";
    if (i > 0) {
      for (int j = 0; j <= i % 3; ++j) finished += std::string(words[rng() % 3]) + " ";
    }
    auto typed = finished + std::string(std::string_view("wat").substr(0, 1 + i % 3));
    auto fields = i % 2 ? R"(["title_un"])" : R"(["title_un^2","body_un"])";
    SCOPED_TRACE(typed);
    for (bool disablePairs : {false, true}) {
      for (int count : {-1, -2, 0, 5}) {
        auto facets = count == -1 ? R"(,"ops":{"tags":{"field_facet":{"field":"tag_s"}}})" : "";
        auto body = std::format(R"({{"profile":true,"flags":{},"query":{{"instant_query":{{
          "q":"\"{}","fields":{},"relax":false,"proximity":false}}}},"offset":{},"limit":{},"count_limit":{},
          "get_scores":true,"fields":["id"]{}}})",
          disablePairs ? R"(["no_common_grams"])" : "[]", typed, fields, i % 4, 6 + i % 5, count, facets);
        TopDocsReq::disableOpenQuoteTryForTests = false;
        auto tried = runSelectionList(helper, body, 1);
        TopDocsReq::disableOpenQuoteTryForTests = true;
        auto oracle = runSelectionList(helper, body, 1);
        ASSERT_OK(tried);
        ASSERT_OK(oracle);
        EXPECT_EQ(ranked(*oracle), ranked(*tried));
        if (i == 0 && count == -1) {
          auto legs = disablePairs ? "filtered 0 segments" : "filtered 1 segments";
          EXPECT_TRUE(openQuoteDetail(*tried).contains(legs)) << openQuoteDetail(*tried);
        }
        if (count <= 0) expectSameList(*oracle->docList(), *tried->docList(), "tags");
        else {
          // A bounded pass can stop while the other already has the exact total.
          auto want = oracle->docList()->found.value_or(0);
          auto got = tried->docList()->found.value_or(0);
          EXPECT_EQ(std::min<int64_t>(want, count), std::min<int64_t>(got, count));
        }
      }
    }
  }
}

TEST_F(InstantQueryTest, openQuoteExactCountUsesPhraseBoundsForRangeFacet) {
  SearchOverridesGuard restore(TopDocsReq::disableOpenQuoteTryForTests);
  constexpr std::string_view query = R"({"profile":true,"query":{"instant_query":{
      "q":"\"blade run","fields":["title_un"],"proximity":false,"relax":false}},
      "limit":10,"count_limit":-1,"get_scores":true,"fields":["id"],
      "ops":{"numbers":{"range_facet":{"field":"n_i","bounds":"data","gap":1}}}})";
  for (int candidates : {3, (int)ListStep::OpenQuote::DEPTH}) {
    SCOPED_TRACE(candidates);
    helper.clear();
    std::vector<Doc> docs;
    for (int i = 0; i < candidates; ++i) {
      bool phrase = i != candidates - 1;
      docs.push_back(flatdoc("id", std::to_string(i),
          "title_un", phrase ? "blade runner spare" : "blade spare runner",
          "n_i", phrase ? 0 : 100000));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    TopDocsReq::disableOpenQuoteTryForTests = false;
    auto fast = runSelectionList(helper, query);
    ASSERT_OK(fast);
    TopDocsReq::disableOpenQuoteTryForTests = true;
    auto slow = runSelectionList(helper, query);
    ASSERT_OK(slow);
    expectSameList(*slow->docList(), *fast->docList(), "numbers");
    EXPECT_EQ(candidates - 1, fast->docList()->found);
    const auto& counts = fast->docList()->ops.at("numbers")->facetResult()->counts;
    ASSERT_EQ(1u, counts.size());
    EXPECT_EQ(candidates - 1, counts.front());
    EXPECT_TRUE(openQuoteDetail(*fast).contains(std::format(
        "{} candidates, confirmed {}, page taken, counting phrase", candidates, candidates - 1)));
  }
}

TEST_F(InstantQueryTest, openQuoteTryUnderfilledHeapAndCountModes) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "phrase", "title_un", "blade runner", "tag_s", "phrase"),
                               flatdoc("id", "separate", "title_un", "blade red runner", "tag_s", "separate")},
                              UpdateMessage::COMMIT).success);
  auto request = [&](std::string_view text, std::string_view options = "") {
    return std::format(R"({{"profile":true,"query":{{"instant_query":{{"q":"\"{}","fields":["title_un"]}}}},
      "get_scores":true,"fields":["id"]{}}})", text, options);
  };
  auto search = [&](std::string_view text, std::string_view options = "") {
    return runSelectionList(helper, request(text, options), 1);
  };
  for (auto [text, asked, confirmed] : {std::tuple{"blade run", 2, 1}, std::tuple{"red run", 1, 1},
                                       std::tuple{"runner bl", 2, 0}, std::tuple{"absent run", 0, 0}}) {
    SCOPED_TRACE(text);
    auto req = search(text);
    ASSERT_OK(req);
    EXPECT_EQ(confirmed, req->docList()->row_count);
    EXPECT_TRUE(openQuoteDetail(*req).contains(std::format("{} candidates, confirmed {}, taken", asked, confirmed)));
    EXPECT_FALSE(req->docList()->found.has_value());
  }
  auto bounded = search("blade run", R"(,"count_limit":1)");
  auto underBound = search("blade run", R"(,"count_limit":2)");
  auto estimate = search("blade run", R"(,"count_limit":-2)");
  auto exact = search("blade run", R"(,"count_limit":-1,"ops":{"tags":{"field_facet":{"field":"tag_s"}}})");
  for (const auto* req : {&*bounded, &*underBound, &*estimate, &*exact}) {
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(1, req->docList()->found);
    EXPECT_EQ(ranked(*exact), ranked(*req));
  }
  EXPECT_TRUE(openQuoteDetail(*bounded).contains("taken"));
  EXPECT_TRUE(openQuoteDetail(*underBound).contains("taken"));
  EXPECT_TRUE(openQuoteDetail(*estimate).contains("taken"));
  EXPECT_FALSE(estimate->docList()->found_estimated);
  EXPECT_TRUE(openQuoteDetail(*exact).contains("page taken, counting phrase"));
  EXPECT_EQ(1u, exact->docList()->ops.at("tags")->facetResult()->counts.size());
  auto noFacet = search("blade run", R"(,"count_limit":-1)");
  ASSERT_OK(noFacet);
  EXPECT_EQ(1, noFacet->docList()->found);
  EXPECT_TRUE(openQuoteDetail(*noFacet).contains("2 candidates, confirmed 1, taken"));

  auto withMenu = search("blade run", R"(,"count_limit":-1,"ops":{"values":{"typed_facet":{}}})");
  ASSERT_OK(withMenu);
  expectSameList(*noFacet->docList(), *withMenu->docList(), "");
  EXPECT_EQ(openQuoteDetail(*noFacet), openQuoteDetail(*withMenu));
  ASSERT_NE(nullptr, typedMenu(*withMenu));
  EXPECT_FALSE(typedMenu(*withMenu)->typed);

  for (int limit : {0, 10}) {
    for (int bound : {0, 1, 2, -1, -2}) {
      SCOPED_TRACE(std::format("limit {}, count_limit {}", limit, bound));
      auto facet = search("blade run", std::format(R"(,"limit":{},"count_limit":{},
          "ops":{{"tags":{{"field_facet":{{"field":"tag_s"}}}}}})", limit, bound));
      ASSERT_OK(facet);
      EXPECT_EQ(limit > 0 ? 1 : 0, facet->docList()->row_count);
      if (bound != 0) { EXPECT_EQ(1, facet->docList()->found); }
      else { EXPECT_FALSE(facet->docList()->found.has_value()); }
      EXPECT_FALSE(facet->docList()->found_gte);
      EXPECT_FALSE(facet->docList()->found_estimated);
      auto* tags = facet->docList()->ops.at("tags")->facetResult();
      ASSERT_EQ(1u, tags->counts.size());
      EXPECT_EQ(1, tags->counts[0]);
      if (limit == 0) {
        EXPECT_TRUE(openQuoteDetail(*facet).empty());
      } else {
        EXPECT_TRUE(openQuoteDetail(*facet).contains(bound == -1 ? "page taken, counting phrase" : "retry with phrase"));
      }
    }
  }
  auto none = search("runner bl", R"(,"ops":{"tags":{"field_facet":{"field":"tag_s"}}})");
  ASSERT_OK(none);
  EXPECT_TRUE(none->docList()->ops.at("tags")->facetResult()->counts.empty());

  for (auto options : {R"(,"sort":["id asc"])", R"(,"offset":60,"limit":10)", R"(,"min_score":0,"count_limit":-1)"}) {
    auto req = search("blade run", options);
    ASSERT_OK(req);
    EXPECT_TRUE(openQuoteDetail(*req).empty());
  }
  std::vector<std::string> notes;
  auto explain = localReq(helper.getSearchEngine());
  parseQueryRequest(request("blade run"), explain->rawRequest(), explain->mr);
  // Execute with the same note sink so profiling can also prove no try ran.
  explain->resolvedFields = &notes;
  explain->collection("main").execute(1);
  ASSERT_OK(explain);
  EXPECT_TRUE(std::ranges::any_of(notes, [](const auto& note) { return note.contains("requires the open phrase"); }));
  EXPECT_TRUE(openQuoteDetail(*explain).empty());
}

TEST_F(InstantQueryTest, pinsUseThePhraseMembershipOfAnOpenQuote) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "red fox"),
                               flatdoc("id", "2", "title_un", "red swift fox")}, UpdateMessage::COMMIT).success);
  auto req = runSelectionList(helper, R"({"profile":true,"query":{"instant_query":{
      "q":"\"red fo","fields":["title_un"],"relax":false}},"pins":["2"],
      "get_scores":true,"fields":["id"],"document_format":"rows","count_limit":-1})");
  ASSERT_OK(req);
  EXPECT_TRUE(openQuoteDetail(*req).empty());
  EXPECT_EQ(2, req->docList()->found);
  EXPECT_EQ(1, req->docList()->found_pinned);
  auto docs = req->docList()->docs;
  ASSERT_EQ(2u, docs.size());
  EXPECT_EQ("2", std::get<std::string_view>(docs[0].fields.at("id")->kind));
  EXPECT_FALSE(docs[0].fields.contains("_score_"));
  EXPECT_TRUE(docs[1].fields.contains("_score_"));
}

TEST_F(InstantQueryTest, latePinUsesTheOrganicPrefixBeforeSkippingRelaxation) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "computer amber"),
                               flatdoc("id", "2", "title_un", "computer amber"),
                               flatdoc("id", "3", "title_un", "computer")}, UpdateMessage::COMMIT).success);
  constexpr std::string_view body = R"({"query":{"instant_query":{
      "q":"computer amber ","fields":["title_un"],"typos":false,
      "relax":{"typos_below":0,"missing_below":20,"max_missing":1}}},
      "pins":[{"id":"1","at":20}],"fields":["id"],"limit":1})";
  auto req = runSelectionList(helper, body);
  ASSERT_OK(req);
  EXPECT_EQ(0, selectionStep(*req));
  auto docs = req->getAllDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_EQ("2", std::get<std::string>(*find(docs[0], "id")));

  auto evidence = runSelectionList(helper, R"({"query":{"instant_query":{
      "q":"computer amber ","fields":["title_un"],"typos":false,
      "relax":{"typos_below":0,"missing_below":20,"max_missing":1}}},
      "pins":["3"],"get_scores":true,"document_format":"rows","fields":["id"],"limit":1})");
  ASSERT_OK(evidence);
  EXPECT_GT(selectionStep(*evidence), 0);
  ASSERT_EQ(1u, evidence->docList()->docs.size());
  EXPECT_TRUE(evidence->docList()->docs[0].fields.contains("_score_"));
}

TEST_F(InstantQueryTest, openQuoteEstimateIsNotLimitedToTheRankedHits) {
  SearchOverridesGuard restore(TopDocsReq::disableOpenQuoteTryForTests);
  helper.clear();
  std::vector<Doc> docs;
  constexpr int64_t phrases = 20000;
  for (int i = 0; i < 2 * phrases; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", i % 2 ? "blade red runner" : "blade runner"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  for (bool walk : {false, true}) {
    SCOPED_TRACE(walk);
    TopDocsReq::disableOpenQuoteTryForTests = walk;
    auto req = runSelectionList(helper, R"({"profile":true,"count_limit":-2,"fields":["id"],
        "query":{"instant_query":{"q":"\"blade run","fields":["title_un"]}}})", 1);
    ASSERT_OK(req);
    if (!walk) { EXPECT_TRUE(openQuoteDetail(*req).contains("taken")); }
    EXPECT_TRUE(req->docList()->found_estimated);
    EXPECT_NEAR((double)phrases, (double)req->docList()->found.value_or(0), 0.2 * (double)phrases);
  }
}

TEST_F(InstantQueryTest, openQuoteEstimateKeepsToTheDomain) {
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < 100; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", "red fox", "tag_s", i < 70 ? "keep" : "other"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto req = runSelectionList(helper, R"({"ops":{"q":{"top_docs":{"limit":10,"count_limit":-2,"fields":["id"],
      "query":{"instant_query":{"q":"\"red fo","fields":["title_un"]}}},"domain":{"filter":["tag_s:keep"]}}}})");
  ASSERT_OK(req);
  EXPECT_EQ(10, req->docList()->row_count);
  EXPECT_EQ(70, req->docList()->found);
  EXPECT_FALSE(req->docList()->found_estimated);
}

TEST_F(InstantQueryTest, openQuoteHighlightsItsPhrase) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "The Road to the Sea and the Sky")}, UpdateMessage::COMMIT).success);
  auto rows = [&](std::string_view query) {
    auto req = runSelectionList(helper, std::format(R"({{"query":{},"highlight":{{}},"fields":["title_un"],"document_format":"rows"}})", query));
    std::string json;
    EXPECT_TRUE(api::write_json(*req->docList(), json));
    return json;
  };
  auto phrase = rows(R"({"match_phrase_prefix":{"field":"title_un","text":"to the s"}})");
  EXPECT_TRUE(phrase.contains("The Road <em>")) << phrase;
  EXPECT_EQ(phrase, rows(R"({"instant_query":{"q":"\"to the s","fields":["title_un"]}})"));
  auto beside = rows(R"({"instant_query":{"q":"road \"to the s","fields":["title_un"]}})");
  EXPECT_TRUE(beside.contains("The <em>Road</em> <em>")) << beside;
  EXPECT_TRUE(rows(R"({"instant_query":{"q":"\"roa","fields":["title_un"]}})").contains("The <em>Road</em> to the Sea"));
}

TEST_F(InstantQueryTest, underfilledOpenQuoteHandsConfirmedRowsToRelaxation) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "first", "title_un", "anchor blade runner"),
      flatdoc("id", "later", "title_un", "blade runner"),
      flatdoc("id", "separate", "title_un", "anchor blade near runner")},
      UpdateMessage::COMMIT).success);
  SearchOverridesGuard restore(TopDocsReq::disableOpenQuoteTryForTests);
  auto search = [&](bool walk, std::string_view filter = "") {
    TopDocsReq::disableOpenQuoteTryForTests = walk;
    return runSelectionList(helper, std::format(R"({{"profile":true,"query":{{"instant_query":{{
      "q":"anchor \"blade ru","fields":["title_un"],"relax":{{"typos_below":0,"missing_below":2,"max_missing":1}}}}}},
      "count_limit":3,"get_scores":true,"fields":["id"]{}}})", filter));
  };
  auto tried = search(false);
  auto walked = search(true);
  ASSERT_OK(tried);
  ASSERT_OK(walked);
  EXPECT_TRUE(openQuoteDetail(*tried).contains("2 candidates, confirmed 1, taken"));
  EXPECT_EQ(1, selectionStep(*tried));
  EXPECT_EQ(2, tried->docList()->found);
  EXPECT_EQ(ranked(*walked), ranked(*tried));
  ASSERT_EQ(2u, ranked(*tried).size());
  EXPECT_EQ("first", ranked(*tried).front().first);

  // Two documents have the words, but one the phrase: too few without the selection.
  auto selected = search(false, R"(,"filter":[{"query":"-id:separate","selection":true}])");
  ASSERT_OK(selected);
  EXPECT_EQ(ranked(*walked), ranked(*selected));
}

TEST_F(InstantQueryTest, openQuoteAcrossFieldsInASeparateSegment) {
  helper.clear();
  helper.getIndexWriter()->setAutomaticMerges(false);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "split", "title_un", "red", "body_un", "fox", "tag_s", "keep")},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "phrase", "title_un", "red fox", "tag_s", "keep"),
                               flatdoc("id", "filtered", "body_un", "red fox", "tag_s", "drop")},
                              UpdateMessage::COMMIT).success);
  ASSERT_EQ(2u, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());
  SearchOverridesGuard restore(TopDocsReq::disableOpenQuoteTryForTests);
  for (bool walk : {false, true}) {
    TopDocsReq::disableOpenQuoteTryForTests = walk;
    for (int count : {-1, -2, 0, 1, 2}) {
      auto req = runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{
        "q":"\"red fo","fields":["title_un","body_un"],"relax":false}}}},
        "filter":["tag_s:keep"],"limit":10,"count_limit":{},"get_scores":true,"fields":["id"]}})", count));
      ASSERT_OK(req);
      ASSERT_EQ(1u, ranked(*req).size());
      EXPECT_EQ("phrase", ranked(*req).front().first);
      if (count != 0) EXPECT_EQ(1, req->docList()->found);
      else EXPECT_FALSE(req->docList()->found.has_value());
    }
  }
}

TEST_F(InstantQueryTest, openQuoteRelaxationCountsOnlyPhraseMatches) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "phrase", "title_un", "robert blade runner", "tag_s", "yes"),
      flatdoc("id", "separate", "title_un", "robbert blade near runner", "tag_s", "no"),
      flatdoc("id", "joined", "title_un", "robbert bladerunner", "tag_s", "no")},
      UpdateMessage::COMMIT).success);
  for (auto [relax, key, words] : {
           std::tuple{R"("typos_below":1,"missing_below":0)", "_typos_", "<em>robert</em>"},
           std::tuple{R"("typos_below":0,"missing_below":1,"max_missing":1)", "_missing_", "robert"}}) {
    auto req = runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{
        "q":"robbert \"blade ru","fields":["title_un"],"spacing":false,"relax":{{{}}}}}}},
        "limit":10,"count_limit":-1,"sort":["{}","score desc"],"get_scores":true,
        "highlight":{{}},"fields":["id","title_un","{}"],"document_format":"rows",
        "ops":{{"tags":{{"field_facet":{{"field":"tag_s"}}}}}}}})", relax, key, key));
    ASSERT_OK(req);
    EXPECT_EQ(1, selectionStep(*req));
    EXPECT_EQ(1, req->docList()->found);
    auto docs = req->getDocs();
    ASSERT_EQ(1u, docs.size());
    ASSERT_NE(nullptr, find(docs[0], "id"));
    ASSERT_NE(nullptr, find(docs[0], key));
    EXPECT_EQ("phrase", std::get<std::string>(*find(docs[0], "id")));
    EXPECT_EQ(1, std::get<int64_t>(*find(docs[0], key)));
    std::string rows;
    ASSERT_TRUE(api::write_json(*req->docList(), rows));
    EXPECT_TRUE(rows.contains(std::format("{} <em>blade</em> <em>runner</em>", words))) << rows;
    const auto* tags = req->docList()->ops.at("tags")->facetResult();
    ASSERT_EQ(1u, tags->counts.size());
    EXPECT_EQ(1, tags->counts[0]);
    EXPECT_EQ("yes", std::get<api::ColStr>(tags->bucket_ids->kind).v[0]);
  }
}

TEST_F(InstantQueryTest, openQuoteWithWordsAfterTheCaretStillReadsTheWholePhrase) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "exact", "title_un", "blade run story"),
                               flatdoc("id", "completion", "title_un", "blade runner story")},
                              UpdateMessage::COMMIT).success);
  constexpr auto settings = R"({"instant_query":{"fields":["title_un"],"caret":10,"relax":false}})";
  auto closed = scores(run(settings, "\"blade run story\"", true));
  EXPECT_TRUE(closed.contains("exact"));
  EXPECT_FALSE(closed.contains("completion"));
  EXPECT_EQ(closed, scores(run(settings, "\"blade run story", true)));
}

TEST_F(InstantQueryTest, aFieldWithoutPositionsKeepsTheLegacyOpenQuote) {
  helper.clear();
  SchemaBuilder schema;
  auto& plain = schema.field("plain");
  plain.parent = "_un";
  plain.index_options = api::FieldDef::IndexOptions::DOCS;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "body", "body_un", "blade runner"),
                               flatdoc("id", "plain", "plain", "blade away run")},
                              UpdateMessage::COMMIT).success);
  constexpr auto quoted = R"({"instant_query":{"fields":["body_un","plain^0.5"],"relax":false}})";
  const auto expected = scores(run(R"({"dis_max":{"tie":0,"queries":[
      {"match_phrase_prefix":{"field":"body_un","text":"blade run"}},
      {"boost":{"query":{"match":{"field":"plain","val":"blade run","operator":"and"}},"boost":0.5}}]}})"));
  EXPECT_EQ(2u, expected.size());
  EXPECT_EQ(expected, scores(run(quoted, "\"blade run", true)));
}

TEST_F(InstantQueryTest, fieldsWithDifferentPlacesKeepTheLegacyOpenQuote) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "split", "title_un", "new york runner"),
                               flatdoc("id", "joined", "body_w", "new-york runner")},
                              UpdateMessage::COMMIT).success);
  constexpr auto quoted = R"({"instant_query":{"fields":["title_un^1","body_w^1"],"relax":false}})";
  const auto expected = scores(run(R"({"dis_max":{"tie":0,"queries":[
      {"match_phrase_prefix":{"field":"title_un","text":"new-york ru"}},
      {"match_phrase_prefix":{"field":"body_w","text":"new-york ru"}}]}})"));
  EXPECT_EQ(2u, expected.size());
  EXPECT_EQ(expected, scores(run(quoted, "\"new-york ru", true)));
}

namespace {

TEST_F(InstantQueryTest, adaptivePrefixLengthWithPopularity) {
  helper.clear();
  helper.collection().setSchema(Schema::createDefaultSchema(true));
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  constexpr auto potter = "Harry Potter and the Prisoner of Azkaban at Hogwarts School of Witchcraft and Wizardry";
  std::vector<Doc> titles{flatdoc("id", "potter", "title_name", potter, "views_i", 100000, "year_i", 1999),
                          flatdoc("id", "hardcore", "title_name", "Hardcore"),
                          flatdoc("id", "hardball", "title_name", "Hardball"),
                          flatdoc("id", "art1", "title_name", "Art"),
                          flatdoc("id", "art2", "title_name", "Art history"),
                          flatdoc("id", "artist", "title_name", "Artist")};
  for (int32_t i = 0; i < 2 * DocsEnumMeta::L1_DOCS; ++i) {
    titles.push_back(flatdoc("id", std::to_string(i), "title_name", "Harvey"));
  }
  ASSERT_TRUE(helper.indexAll(titles, UpdateMessage::COMMIT, 1).success);

  SearchOverridesGuard guard(TypoQuery::exhaustiveProximityForTests, TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  constexpr auto halfPrefix = R"({"length_weight":0.5})";
  constexpr auto adaptivePrefix = R"({"length_weight":"adaptive"})";
  auto search = [&](std::string_view q, std::string_view prefix, bool popular = true) {
    return runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{"q":"{}","relax":false,
      "qualifiers":{{"year":{{"fields":["year_i"],"filter":true}}}},
      "fields":[{{"field":"title_name","prefix":{},"proximity":{{"start":0.25,"whole":0.25}}}}]{}}}}},
      "limit":10,"count_limit":0,"get_scores":true,"fields":["id"]}})", q, prefix,
      popular ? R"(,"popularity":{"field":"views_i","reference":100000,"strength":0.5})" : ""), -2);
  };
  auto rankedIds = [](const LocalReq& req) {
    return std::get<api::ColStr>(req.docList()->columns.at("id").kind).v;
  };
  auto half = search("har", halfPrefix);
  auto adaptive = search("har", adaptivePrefix);
  ASSERT_OK(half);
  ASSERT_OK(adaptive);
  ASSERT_GT(half->docList()->row_count, 0);
  ASSERT_GT(adaptive->docList()->row_count, 0);
  EXPECT_NE("potter", rankedIds(*half).front());
  EXPECT_EQ("potter", rankedIds(*adaptive).front());
  auto grouped = search("((har", adaptivePrefix);
  ASSERT_OK(grouped);
  expectSameRows(*adaptive->docList(), *grouped->docList(), "unused");
  auto emptyName = search("year: har", adaptivePrefix);
  ASSERT_OK(emptyName);
  expectSameRows(*adaptive->docList(), *emptyName->docList(), "unused");
  TypoQuery::exhaustiveProximityForTests = true;
  auto exhaustive = search("har", adaptivePrefix);
  ASSERT_OK(exhaustive);
  expectSameRows(*exhaustive->docList(), *adaptive->docList(), "unused");
  TypoQuery::exhaustiveProximityForTests = false;

  ASSERT_TRUE(helper.indexAll({flatdoc("id", "potter2", "title_name", potter, "views_i", 100000),
                              flatdoc("id", "har", "title_name", "Har")}, UpdateMessage::COMMIT).success);
  ASSERT_EQ(2u, writer->snapshots.readers.getReader()->segments().size());
  auto both = search("har", adaptivePrefix);
  ASSERT_OK(both);
  ASSERT_GE(both->docList()->row_count, 2);
  auto ids = rankedIds(*both).first(2);
  EXPECT_NE(ids[0], ids[1]);
  EXPECT_TRUE(ids[0].starts_with("potter") && ids[1].starts_with("potter"));
  auto values = std::get<api::ColFloat>(both->docList()->columns.at("_score_").kind).v;
  EXPECT_EQ(std::bit_cast<uint32_t>(values[0]), std::bit_cast<uint32_t>(values[1]));
  auto notes = helper.getSearchEngine().explain(both->rawRequest(), {}).notes;
  EXPECT_TRUE(std::ranges::any_of(notes, [](const auto& note) {
    return note.starts_with("Completion 'har' in 'title_name': BM25 b ") && note.contains("(1 whole, ")
        && !note.contains("BM25 b 0 (");
  }));

  auto same = [&](std::string_view q, bool popular = true) {
    SCOPED_TRACE(q);
    auto before = search(q, halfPrefix, popular);
    auto after = search(q, adaptivePrefix, popular);
    ASSERT_OK(before);
    ASSERT_OK(after);
    ASSERT_GT(before->docList()->row_count, 0);
    expectSameRows(*before->docList(), *after->docList(), "unused");
  };
  ASSERT_NO_FATAL_FAILURE(same("art"));           // Two of the three titles have the whole word.
  ASSERT_NO_FATAL_FAILURE(same("har", false));   // No popularity.
  ASSERT_NO_FATAL_FAILURE(same("potter har"));
  ASSERT_NO_FATAL_FAILURE(same("potter-har"));
  ASSERT_NO_FATAL_FAILURE(same("potter | har"));
  ASSERT_NO_FATAL_FAILURE(same("year:1999 har"));
  ASSERT_NO_FATAL_FAILURE(same("harx"));          // Corrected beginning of Harry.
  ASSERT_NO_FATAL_FAILURE(same("har "));
  auto finished = search("har", "false");
  auto finishedAdaptive = search("har", R"({"off":true,"length_weight":"adaptive"})");
  ASSERT_OK(finished);
  ASSERT_OK(finishedAdaptive);
  ASSERT_EQ(1, finished->docList()->row_count);
  expectSameRows(*finished->docList(), *finishedAdaptive->docList(), "unused");
}

TEST_F(InstantQueryTest, numericPrefixLengthWeight) {
  helper.clear();
  SchemaBuilder schema;
  auto& titleType = schema.field("title_un");
  titleType.parent = "_un";
  titleType.b = 1.0f;
  auto& noLength = schema.field("no_length_un");
  noLength.parent = "_un";
  noLength.b = 0.0f;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "short", "title_un", "Book Harry", "no_length_un", "Book Harry", "tag_s", "novel"),
                              flatdoc("id", "long", "title_un", "Book about young Harry Potter",
                                      "no_length_un", "Book about young Harry Potter")}, UpdateMessage::COMMIT).success);
  auto search = [&](std::string_view q, std::string_view fields, bool atCaret = true) {
    return run(std::format(R"({{"instant_query":{{"fields":[{}],"proximity":false,"relax":false,"typos":false,"spacing":false}}}})",
                           fields), q, atCaret);
  };
  constexpr auto title = R"("title_un")";
  constexpr auto half = R"({"field":"title_un","prefix":{"length_weight":0.5}})";
  constexpr auto zero = R"({"field":"title_un","prefix":{"length_weight":0}})";
  constexpr auto full = R"({"field":"title_un","prefix":{"length_weight":1}})";
  auto check = [&](const LocalReqHandle& want, const LocalReqHandle& got) {
    ASSERT_OK(want);
    ASSERT_OK(got);
    ASSERT_EQ(2, want->docList()->row_count);
    EXPECT_EQ(ranked(*want), ranked(*got));
  };
  ASSERT_NO_FATAL_FAILURE(check(search("har", title), search("har", half)));
  ASSERT_NO_FATAL_FAILURE(check(run(R"({"match":{"no_length_un":"harry"}})"), search("har", zero)));
  ASSERT_NO_FATAL_FAILURE(check(run(R"({"match":{"title_un":"harry"}})"), search("har", full)));
  auto mixed = std::format(R"({},"tag_s")", full);
  ASSERT_NO_FATAL_FAILURE(check(search("har", mixed), search("\"har", mixed)));
  auto finished = search("book harry", title, false);
  ASSERT_OK(finished);
  ASSERT_NO_FATAL_FAILURE(check(finished, search("book har", full)));
  auto less = search("book har", half);
  ASSERT_OK(less);
  EXPECT_NE(ranked(*finished), ranked(*less));
}

TEST_F(InstantQueryTest, adaptivePrefixLengthAtOneQuarter) {
  helper.clear();
  SchemaBuilder schema;
  auto& title = schema.field("title_name");
  title.parent = "_name";
  title.endpos = true;
  title.b = 1.0f;
  auto& reference = schema.field("reference_name");
  reference = title;
  reference.b = 0.5f;
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  constexpr int32_t segmentSize = 4 * NumColumnFormat::LEAF_ZONE_SIZE;
  for (int32_t segment = 0; segment < 2; ++segment) {
    std::vector<Doc> docs;
    for (int32_t i = 0; i < segmentSize; ++i) {
      const char* text = "Other";
      if (i < 4) text = i % 2 ? "Har" : "A long title about Har";
      else if (i < 8) text = "Harvey";
      else if (i >= segmentSize - 8) text = "Harry Potter and the Prisoner of Azkaban";
      docs.push_back(flatdoc("id", std::to_string(segment * segmentSize + i), "title_name", text,
                             "reference_name", text, "views_i", i < 8 ? 1000 : 0));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("0", UpdateMessage::COMMIT).success);
  auto reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  ASSERT_EQ(2 * segmentSize, reader->maxDoc());

  auto search = [&](std::string_view fields, int32_t limit = -1, std::string_view settings = R"(,"relax":false)") {
    return runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{"q":"har","fields":[{}],
      "popularity":{{"field":"views_i","reference":1000}}{}}}}},
      "limit":{},"count_limit":0,"get_scores":true,"fields":["id"]}})", fields, settings, limit), -2);
  };
  constexpr auto adaptiveField = R"({"field":"title_name","prefix":{"length_weight":"adaptive"},"proximity":{"start":0.25,"whole":0.25}})";
  constexpr auto halfField = R"({"field":"reference_name","prefix":{"length_weight":0.5},"proximity":{"start":0.25,"whole":0.25}})";
  // The estimate uses the sum of 32 postings for this rare prefix. Eight have the whole word,
  // including the deleted one. The two scorers both use b = 0.25.
  auto adaptive = search(adaptiveField);
  auto half = search(halfField);
  ASSERT_OK(adaptive);
  ASSERT_OK(half);
  ASSERT_EQ(31, adaptive->docList()->row_count);
  expectSameRows(*half->docList(), *adaptive->docList(), "unused");

  SearchOverridesGuard guard(TypoQuery::exhaustiveProximityForTests, TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  TypoQuery::exhaustiveProximityForTests = true;
  auto exhaustive = search(adaptiveField, 5);
  TypoQuery::exhaustiveProximityForTests = false;
  auto pruned = search(adaptiveField, 5);
  ASSERT_OK(exhaustive);
  ASSERT_OK(pruned);
  ASSERT_EQ(5, pruned->docList()->row_count);
  expectSameRows(*exhaustive->docList(), *pruned->docList(), "unused");

  auto relaxed = search(adaptiveField, -1, "");
  ASSERT_OK(relaxed);
  EXPECT_EQ(0, selectionStep(*relaxed));
  expectSameRows(*adaptive->docList(), *relaxed->docList(), "unused");

  // Both fields are in one analysis group. The unchanged field wins the tie=0 combination.
  constexpr auto noProximity = R"(,"relax":false,"proximity":false)";
  auto alone = search(R"({"field":"reference_name","prefix":{"length_weight":0.5}})", -1, noProximity);
  auto mixed = search(R"({"field":"title_name","weight":0.01,"prefix":{"length_weight":"adaptive"}},"reference_name")", -1, noProximity);
  ASSERT_OK(alone);
  ASSERT_OK(mixed);
  ASSERT_EQ(31, alone->docList()->row_count);
  expectSameRows(*alone->docList(), *mixed->docList(), "unused");
}

TEST_F(InstantQueryTest, adaptivePrefixLengthWithoutNorms) {
  helper.clear();
  SchemaBuilder schema;
  auto& title = schema.field("title_un");
  title.parent = "_un";
  title.norms = false;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "short", "title_un", "Harvey", "tag_s", "movie", "views_i", 5),
                              flatdoc("id", "long", "title_un", "Harry Potter", "views_i", 10)},
                             UpdateMessage::COMMIT).success);
  auto search = [&](std::string_view prefix, std::string_view q) {
    return run(std::format(R"({{"instant_query":{{"fields":[{{"field":"title_un","prefix":{}}}],
      "qualifiers":["tag_*"],"popularity":{{"field":"views_i","reference":10}},"relax":false}}}})", prefix), q, true);
  };
  auto half = search("true", "har");
  auto adaptive = search(R"({"length_weight":"adaptive"})", "har");
  ASSERT_OK(half);
  ASSERT_OK(adaptive);
  ASSERT_EQ(2, adaptive->docList()->row_count);
  expectSameRows(*half->docList(), *adaptive->docList(), "unused");
  auto notes = helper.getSearchEngine().explain(adaptive->rawRequest(), {}).notes;
  EXPECT_TRUE(std::ranges::none_of(notes, [](const auto& note) { return note.contains("BM25 b "); }));
  auto qualified = search(R"({"length_weight":"adaptive"})", "tag_s:movie ");
  ASSERT_OK(qualified);
  EXPECT_EQ(1, qualified->docList()->row_count);
}

// The letters are highlighted, and so is an unfinished name behind them.
TEST_F(InstantQueryTest, initialsAreHighlighted) {
  helper.clear();
  // More documents have CS than C. S., or that would be found anywhere.
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "Lewis and C. S. Dent on C. S. Lewis, C"), flatdoc("id", "2", "title_un", "CS"),
                               flatdoc("id", "3", "title_un", "CS Today")}, UpdateMessage::COMMIT).success);
  for (auto [q, marked] : {std::pair("cs lew", "<em>Lewis</em> and <em>C</em>. <em>S</em>. Dent on <em>C</em>. <em>S</em>. <em>Lewis</em>, C"),
                           {"cs lewis ", "<em>Lewis</em> and C. S. Dent on <em>C</em>. <em>S</em>. <em>Lewis</em>, C"}}) {
    auto req = runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":["title_un"]}}}},
        "limit":1,"highlight":{{}},"fields":["title_un"],"document_format":"rows"}})", q));
    ASSERT_OK(req);
    std::string rows;
    ASSERT_TRUE(api::write_json(*req->docList(), rows));
    EXPECT_NE(std::string::npos, rows.find(marked)) << rows;
  }
}

TEST_F(InstantQueryTest, neighborsOfAMissingWordAreHighlighted) {
  helper.clear();
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_un", "Procter & Gamble and Gamble")}, UpdateMessage::COMMIT).success);
  auto req = runSelectionList(helper, R"({"query":{"instant_query":{"q":"proctor and gam","fields":["title_un"],"optional_between":["and"]}},
      "highlight":{},"fields":["title_un"],"document_format":"rows"})");
  ASSERT_OK(req);
  std::string rows;
  ASSERT_TRUE(api::write_json(*req->docList(), rows));
  EXPECT_TRUE(rows.contains("<em>Procter</em> &amp; <em>Gamble</em> <em>and</em> <em>Gamble</em>")) << rows;
}

} // namespace

// What has none but frequent words is mostly not priced, and the page, the counts and what
// else is asked for are as if it were.
TEST_F(InstantQueryTest, frequentWordsAreRarelyPriced) {
  helper.clear();
  auto& rng = LuxirTest::rng;
  const std::array words{"the", "of", "and", "a", "was", "were", "love", "history", "war", "peace", "modern", "chess",
                         "theory", "w", "s", "limeliters", "limelight", "ashe"};
  int id = 0;
  for (int size : {9000, 5000, 300}) {
    std::vector<Doc> docs;
    auto text = [&](int most) {
      std::string out;
      // Each word is in half as many documents as the one before.
      for (int n = 1 + (int)(rng() % (uint32_t)most); n > 0; n--) {
        auto word = std::min((size_t)std::countr_zero((uint32_t)rng() | 1u << 31), words.size() - 1);
        out.append(words[word]).append(" ");
      }
      return out;
    };
    for (int i = 0; i < size; i++) {
      docs.push_back(flatdoc("id", std::to_string(id++), "title_un", text(rng() % 8 ? 6 : 40), "tag_s", rng() % 3 ? "no" : "yes",
                             "views_i", (int64_t)(rng() % 50)));
      if (rng() % 4) docs.back().push_back({"body_un", text(60)});
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (int i = 0; i < 100; i++) ASSERT_TRUE(helper.deleteById(std::to_string(rng() % (uint32_t)id)).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "last", "title_un", "the")}, UpdateMessage::COMMIT).success);

  const std::array factors{"", R"(,"factors":{"typos":0.9,"missing":0.7,"spacing":1})", R"(,"factors":{"typos":0.001,"missing":0.9,"whole_word":50})"};
  const std::array<std::string_view, 9> asks{
      "", R"(,"count_limit":-1)", R"(,"count_limit":300)", R"(,"filter":["tag_s:yes"],"count_limit":-1)",
      R"(,"count_limit":-1,"ops":{"tag":{"field_facet":{"field":"tag_s"}}})", R"(,"min_score":0.5,"count_limit":-1)",
      R"(,"collapse":"views_i","count_limit":-1)", R"(,"sort":["_typos_","score desc","id"],"count_limit":-1)",
      R"(,"sort":["views_i desc","id"],"count_limit":-1)"};
  int64_t most = 0, scored = 0;  // of the list alone
  for (std::string_view q : {"the history of love", "the limeliters", "w a s ", "the war and peace of chess", "limelihgt of th", "ashe theory"}) {
    for (int form = 0; form < 6; form++) {
      const char* fields = R"("fields":["title_un","body_un^0.5"])";
      std::string query = form == 0
          ? std::format(R"("simple_query":{{"q":"{}",{},"typos":true}})", q, fields)
          : std::format(R"("instant_query":{{"q":"{}",{}{}{}}})", q, fields, factors[(size_t)form % 3],
                        std::array{"", R"(,"proximity":false,"tie":0.3)", "", R"(,"proximity":false)", R"(,"operator":"or","tie":1)",
                                   R"(,"relax":{"typos_below":100000,"missing_below":100000})"}[(size_t)form]);
      for (std::string_view ask : asks) {
        if (!ask.empty() && rng() % 3 == 0) continue;
        SCOPED_TRACE(std::format("{} {}", query, ask));
        auto body = std::format(R"({{"query":{{{}}},"limit":10,"get_scores":true,"fields":["id"]{}}})", query, ask);
        SearchOverridesGuard guard(TypoQuery::exhaustiveProximityForTests, TypoQuery::lookAheadForTests);
        SkipStatsScope stats;
        TypoQuery::exhaustiveProximityForTests = true;
        auto want = runSelectionList(helper, body, 1);
        ASSERT_OK(want);
        TypoQuery::exhaustiveProximityForTests = false;
        int64_t all = SkipStats::typoDocsScored;
        for (int parallel : {1, -1, -1}) {
          TypoQuery::lookAheadForTests = parallel == 1;
          SkipStats::typoDocsScored = 0;
          auto got = runSelectionList(helper, body, parallel);
          ASSERT_OK(got);
          expectSameRows(*want->docList(), *got->docList(), "tag");
          if (ask.contains("count_limit\":-1")) expectSameCounts(*want->docList(), *got->docList());
          if (parallel != 1 || form > 0 || !ask.empty() || q != "the history of love") continue;
          most = all;
          scored = SkipStats::typoDocsScored;
        }
      }
    }
  }
  EXPECT_LE(scored, most / 4);
}

TEST_F(InstantQueryTest, borrowedBonusAndRelaxThreshold) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{
    "title_name":{"type":"text","endpos":true,"analyzer":{"tokenizer":"whitespace"}},
    "author_names":{"type":"text","endpos":true,"multi":"array","analyzer":{"tokenizer":"whitespace"}}
  }})", arena));
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  constexpr int32_t size = 32768;
  std::vector<Doc> docs;
  docs.reserve(size);
  for (int32_t i = 0; i < size; ++i) {
    std::string title = i < 10 ? "t" : i < 20 ? "red t amber"
        : i % 59 == 1 ? "t red amber orchard and peach"
        : i % 5 < 3 ? "the red amber orchard and peach" : "red amber forest under pale moon";
    std::vector<std::string> author{i % 11 == 0 ? "trask reed" : "alex reed", "john dale", "june cole"};
    docs.push_back(flatdoc("id", std::to_string(i), "title_name", std::move(title), "author_names", std::move(author)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  ASSERT_EQ(helper.getIndexWriter()->snapshots.readers.getReader()->segments().size(), 1u);
  SearchOverridesGuard guard(TypoQuery::exhaustiveProximityForTests);
  for (auto q : {"t", "red t"}) {
    auto run = [&](std::string_view options, int32_t limit, int32_t count, bool exhaustive = false) {
      TypoQuery::exhaustiveProximityForTests = exhaustive;
      return runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{"q":"{}",
        "fields":["title_name","author_names"]{}}}}},"limit":{},"count_limit":{},"get_scores":true,
        "fields":["id"],"max_parallel":-2}})", q, options, limit, count));
    };
    auto counted = run(R"(,"relax":false)", 0, -1);
    ASSERT_OK(counted);
    int64_t matches = counted->docList()->found.value_or(0);
    auto want = run(R"(,"relax":false)", 10, 0, true);
    ASSERT_OK(want);
    for (auto [options, limit] : {std::pair{"", 10}, {R"(,"typos":false)", 10},
                                {R"(,"relax":false)", 10}, {R"(,"relax":false)", 20}}) {
      SCOPED_TRACE(std::format("{} [{}] limit {}", q, options, limit));
      SkipStatsScope stats;
      auto got = run(options, limit, 0);
      ASSERT_OK(got);
      EXPECT_EQ(selectionStep(*got), 0);
      if (limit == 10) expectSameList(*want->docList(), *got->docList(), "unused");
      auto& top = static_cast<const TopDocsReq&>(*static_cast<RootOp::Calc*>(got->rootCalc.get())->getOp().subOps.at("q"));
      fmt::print("Cross bonus [{}] [{}] matched {} limit {} heap {} scored {} passed {} facts {} text {} positions {} front {}\n",
                 q, options, matches, limit, top.topCount,
                 SkipStats::typoDocsScored, SkipStats::typoDocsPassedOver, SkipStats::proximityFactCuts,
                 SkipStats::proximityTextCuts, SkipStats::proximityPositionDocs, SkipStats::typoFrontDocsScored);
      if (limit == 10) {
        EXPECT_EQ(top.topCount, 10);
        if (std::string_view(q) == "t") {
          EXPECT_LT(SkipStats::typoDocsScored, matches / 20);
        } else {
          EXPECT_LT(SkipStats::proximityPositionDocs, matches / 5);
        }
      }
    }
    if (std::string_view(q) != "t") {
      auto options = std::format(R"(,"relax":{{"typos_below":{},"missing_below":{},"max_missing":1}})", size + 1, size + 1);
      auto compact = run(options, 10, 0);
      auto full = run(options, 10, -1);
      ASSERT_OK(compact);
      ASSERT_OK(full);
      EXPECT_GT(selectionStep(*compact), 0);
      EXPECT_EQ(selectionStep(*compact), selectionStep(*full));
      expectSameRows(*full->docList(), *compact->docList(), "unused");
    }
  }
}

TEST_F(InstantQueryTest, shortRelaxStepKeepsAllHits) {
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  constexpr std::pair<std::string_view, int> cases[] = {
      {"amber", 9}, {"bread", 10}, {"clock", 11}, {"denim", 19}, {"eagle", 20}, {"forest", 21}};
  for (int segment = 0; segment < 4; ++segment) {
    std::vector<Doc> docs;
    for (int i = segment; i < 24; i += 4) {
      std::string title = "computer";
      std::string body;
      for (auto [word, hits] : cases) {
        if (i < hits) title.append(" ").append(word);
        // For three words: all of them, two and one with a typo, or one alone.
        body += std::vformat(i < 3 ? "{0}one {0}two {0}six " : i < hits ? "{0}one {0}twos " : "{0}one ", std::make_format_args(word));
      }
      docs.push_back(flatdoc("id", std::to_string(i), "title_name", std::move(title), "body_w", std::move(body)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (bool merged : {false, true}) {
    if (merged) writer->mergeSegments();
    ASSERT_EQ(writer->snapshots.readers.getReader()->segments().size(), merged ? 1u : 4u);
    for (int parallel : {-2, -1}) for (bool further : {false, true}) {
      for (auto [word, hits] : cases) {
        SCOPED_TRACE(std::format("{} hits, merged={}, max_parallel={}, further={}", hits, merged, parallel, further));
        auto run = [&](int offset, int limit) {
          auto text = further ? std::format(R"("q":"{0}one {0}two {0}six ","fields":["body_w"])", word)
              : std::format(R"("q":"computer {} ","fields":["title_name"],"typos":false)", word);
          return runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{{},
            "relax":{{"typos_below":20,"missing_below":20,"max_missing":{}}}}}}},
            "offset":{},"limit":{},"count_limit":0,"get_scores":true,"fields":["id"]}})",
              text, 1 + further, offset, limit), parallel);
        };
        constexpr int offset = 3, limit = 7, pageEnd = offset + limit;
        auto compact = run(offset, limit);
        auto full = run(0, 24);
        ASSERT_OK(compact);
        ASSERT_OK(full);
        // The shortcut needs enough hits to cover the offset as well.
        EXPECT_EQ(selectionStep(*compact), further + (hits < (further ? 20 : pageEnd)));
        EXPECT_EQ(selectionStep(*full), further + (hits < 20));
        auto list = [](const LocalReq& req) -> const TopDocsReq& {
          auto& root = static_cast<RootOp::Calc*>(req.rootCalc.get())->getOp();
          return static_cast<const TopDocsReq&>(*root.subOps.at("q"));
        };
        auto step = [&](const LocalReq& req) -> const ListStep& { return *list(req).step; };
        EXPECT_EQ(pageEnd, list(*compact).pageEnd);
        EXPECT_EQ(pageEnd, list(*compact).rowsToKeep);
        EXPECT_EQ(pageEnd, list(*compact).topCount);
        std::vector<segdoc> first;
        for (auto* req : {&*compact, &*full}) {
          ASSERT_EQ(selectionStep(*req) > 0, step(*req).first.has_value());
          if (!step(*req).first) continue;
          EXPECT_EQ(step(*req).first->size(), (size_t)(further ? 3 : hits));
          EXPECT_EQ(step(*req).firstSource, nullptr);
          if (first.empty()) first.assign_range(*step(*req).first);
          EXPECT_TRUE(std::ranges::equal(*step(*req).first, first));
        }
        const auto& want = *full->docList();
        const auto& got = *compact->docList();
        expectSameCounts(want, got);
        ASSERT_EQ(got.row_count, limit);
        auto ids = [](const api::DocList& list) { return std::get<api::ColStr>(list.columns.at("id").kind).v; };
        auto scores = [](const api::DocList& list) { return std::get<api::ColFloat>(list.columns.at("_score_").kind).v; };
        auto bits = [](float score) { return std::bit_cast<uint32_t>(score); };
        EXPECT_TRUE(std::ranges::equal(ids(want).subspan(offset, limit), ids(got)));
        EXPECT_TRUE(std::ranges::equal(scores(want).subspan(offset, limit), scores(got), {}, bits, bits));
      }
    }
  }
}

// Documents that lack a word are not looked for if they cannot get into the page. A list that
// counts always has them, and it has the same page.
TEST_F(InstantQueryTest, fullPageNeedsNoMissingWords) {
  auto& rng = LuxirTest::rng;
  auto any = [&](auto&& from) { return std::string(from[rng() % std::size(from)]); };
  const std::array words{"garden", "gardens", "gardem", "summer", "sumer", "winter", "winters", "market", "markte", "red"};
  const std::array typed{"garden", "summer", "winter", "market", "gardn", "red", "markte"};
  size_t spared = 0, further = 0, second = 0, rescored = 0, beside = 0, summed = 0;
  for (int round = 0; round < 4; round++) {
    helper.clear();
    std::vector<Doc> docs;
    for (int i = 0; i < 240; i++) {
      std::string title = any(words), body = any(words);
      for (size_t n = rng() % 3; n > 0; n--) title += " " + any(words);
      for (size_t n = rng() % 5; n > 0; n--) body += " " + any(words);
      docs.push_back(flatdoc("id", std::to_string(i), "title_un", title, "body_un", body, "views_i", (int64_t)(rng() % 40),
                             "tag_s", any(words), "more_un", any(std::array{"x y", "x x y", "x y y z z", "y x x x"})));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1 + round % 3).success);
    for (int i = 0; i < 150; i++) {
      std::string q = any(typed);
      for (size_t n = 1 + rng() % 2; n > 0; n--) {
        // Beside the last three, a document can lack all other words.
        const auto word = any(typed);
        switch (rng() % 7) {
          case 0: q += " | " + word; break;
          case 1: q = std::format("({} {}) {}", word, any(typed), q); break;
          case 2: q += std::format(" \\\"{}\\\"", word); break;
          default: q += " " + word;
        }
      }
      if (rng() % 2) q += " ";
      const int offset = rng() % 3 ? 0 : 1 + (int)(rng() % 12), limit = 1 + (int)(rng() % 12);
      std::string query = std::format(
          R"({{"instant_query":{{"q":"{}","fields":["title_un^2","body_un"],"relax":{{"typos_below":{},"missing_below":{},"max_missing":{},"drop":"{}"}},
              "factors":{{"missing":{},"typos":{}}}{}}}}})", q, any(std::array{"0", "5", "20", "\"always\""}), any(std::array{"5", "20", "60", "\"always\""}),
          1 + rng() % 2, any(std::array{"any", "last", "first"}), any(std::array{"0.1", "0.5", "1"}), any(std::array{"0.2", "0.5"}),
          any(std::array{"", R"(,"typos":false)", R"(,"popularity":{"field":"views_i","reference":10})"}));
      // The clauses of a required Boolean may be scored as one with those around it.
      std::string around = any(std::array{"Q", "Q", "Q", "Q", R"({"boolean":{"required":[Q],"optional":["tag_s:red"]}})",
                                          R"({"boolean":{"required":[Q,"more_un:x"]}})", R"({"boolean":{"required":[Q,"more_un:x"]}})",
                                          R"({"boolean":{"required":[Q,"more_un:x"]}})", R"({"boolean":{"required":["more_un:x",Q,"more_un:y"]}})",
                                          R"({"boolean":{"required":[{"boolean":{"required":["more_un:x","more_un:y"]}},Q]}})",
                                          R"({"boolean":{"required":[{"boost":{"query":{"boolean":{"required":["more_un:x",Q]}},"boost":1.7}},"more_un:y"]}})"});
      query = around.replace(around.find('Q'), 1, query);
      if (rng() % 4 == 0) query = std::format(R"({{"rescore":{{"query":{},"expr":"(1 + views_i) * score"}}}})", query);
      const std::string more = any(std::array{"", "", "", R"("collapse":"tag_s",)", R"("sort":"views_i desc",)", R"("sort":["views_i desc","_missing_"],)",
                                              R"("sort":["_typos_","_missing_","score desc"],)", R"("filter":["tag_s:garden"],)"});
      auto run = [&](std::string_view count) {
        return runSelectionList(helper, std::format(R"({{"query":{},{}{}"offset":{},"limit":{},"get_scores":true,"fields":["id"]}})",
                                                    query, more, count, offset, limit), rng() % 2 ? -2 : -1);
      };
      SCOPED_TRACE(std::format("{} {} offset {} limit {}", query, more, offset, limit));
      auto page = run(""), counted = run(R"("count_limit":-1,)");
      ASSERT_OK(page);
      ASSERT_OK(counted);
      expectSameRows(*counted->docList(), *page->docList(), "unused");
      ASSERT_FALSE(HasFailure());
      const bool sparing = selectionStep(*page) < selectionStep(*counted);
      EXPECT_FALSE(sparing && (more.contains("sort") || more.contains("collapse")));
      spared += sparing;
      second += sparing && offset > 0;
      rescored += sparing && query.contains("rescore");
      beside += sparing && q.find_first_of("(|\\") != std::string::npos;
      summed += sparing && query.contains("more_un");
      EXPECT_FALSE(sparing && query.contains("more_un:y"));
      further += selectionStep(*page) > 0;
    }
  }
  EXPECT_GT(spared, 20u);
  EXPECT_GT(second, 0u);
  EXPECT_GT(rescored, 0u);
  EXPECT_GT(beside, 0u);
  EXPECT_GT(summed, 0u);
  EXPECT_GT(further, 100u);
}

// A page has the same scores to the last bit whatever the query cache has for its words and
// however many threads there are.
TEST_F(InstantQueryTest, sameScoresColdAndRepeated) {
  auto& rng = LuxirTest::rng;
  auto any = [&](auto&& from) { return std::string(from[rng() % std::size(from)]); };
  const std::array words{"garden", "gardens", "gardem", "summer", "sumer", "summergarden", "winter", "winters", "market", "red"};
  const std::array typed{"garden", "summer", "winter", "gardn", "sumemr", "red", "markte", "summergarden", "wintermarket"};
  SkipStatsScope stats;
  int64_t examined[3] = {};  // by the requests with a new cache
  size_t early = 0, mixed = 0;
  for (int round = 0; round < 3; round++) {
    helper.clear();
    std::vector<Doc> docs;
    for (int i = 0; i < 400; i++) {
      std::string title = any(words), body = any(words);
      for (size_t n = rng() % 3; n > 0; n--) title += " " + any(words);
      for (size_t n = rng() % 5; n > 0; n--) body += " " + any(words);
      docs.push_back(flatdoc("id", std::to_string(i), "title_un", title, "body_un", body, "views_i", (int64_t)(rng() % 40)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1 + round * 2).success);
    if (round > 0) {
      ASSERT_TRUE(helper.deleteById("7", UpdateMessage::COMMIT).success);
    }
    for (int i = 0; i < 60; i++) {
      std::string q;
      for (size_t n = 1 + rng() % 3; n > 0; n--) {
        const auto a = any(typed), b = any(typed);
        switch (rng() % 7) {
          case 0: q += std::format("({} {}) ", a, b); break;
          case 1: q += std::format("{} | {} ", a, b); break;
          case 2: q += std::format("\\\"{} {}\\\" ", a, b); break;
          default: q += a + " ";
        }
      }
      if (rng() % 2) q.pop_back();
      const auto body = std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":["title_un^2","body_un"],
          "relax":{{"max_missing":{}}}{}}}}},"limit":{},"get_scores":true,"fields":["id"]}})", q, 1 + rng() % 2,
          any(std::array{"", R"(,"popularity":{"field":"views_i","reference":10})"}), 1 + rng() % 12);
      SCOPED_TRACE(body);
      std::optional<LocalReqHandle> first;
      for (size_t maxBytes : {0, 1 << 24}) for (int parallel : {-2, -1, 1, 0}) {
        helper.getIndexWriter()->snapshots.readers.testSetFilterCache(std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = maxBytes}));
        for (int64_t& sum : examined) {
          int64_t before = SkipStats::typoTermsExamined;
          auto req = runSelectionList(helper, body, parallel);
          ASSERT_OK(req);
          if (parallel == -2 && maxBytes > 0) sum += SkipStats::typoTermsExamined - before;
          if (!first) first.emplace(std::move(req));
          else {
            EXPECT_EQ(selectionStep(**first), selectionStep(*req));
            expectSameRows(*(*first)->docList(), *req->docList(), "unused");
          }
        }
        ASSERT_FALSE(HasFailure()) << maxBytes << " " << parallel;
      }
      early += selectionStep(**first) == 0;
      mixed += selectionStep(**first) > 0 && q.find_first_of("(|\\") != std::string::npos;
    }
  }
  EXPECT_LT(examined[2], examined[0] / 2);
  EXPECT_GT(early, 20u);
  EXPECT_GT(mixed, 20u);
}

TEST_F(InstantQueryTest, caretAndRemainingMatchContract) {
  struct Text {
    std::string_view title;
    std::string_view body = {};
    std::string_view author = {};
    int repeat = 1;
    bool deleted = false;
  };
  struct Example {
    std::string_view text;
    std::string first;
    std::string expanded;
    std::string_view settings = {};
    int complete = -1;
  };
  constexpr std::string_view mixed = R"("title_name",{"field":"body_un","prefix":false})";
  constexpr std::string_view named = R"(,"qualifiers":{"by":{"fields":["author_name"]}})";
  constexpr std::string_view filtered = R"(,"qualifiers":{"by":{"fields":["author_name"],"filter":true}})";
  constexpr std::string_view noTypos = R"(,"typos":false)";
  const struct {
    std::vector<Text> docs;
    std::vector<Example> examples;
    std::string_view fields = R"("title_name")";
  } cases[] = {
      {{{"Don't Look Up"}}, {{"dont", "a", "a"}, {"dont ", "a", "a"}, {"dont", "a", "a", noTypos}, {"dont", "", "", R"(,"typos":false,"spacing":false)"}}},
      {{{"Men's Shoes"}}, {{"shoes mens", "a", "a"}, {"mens shoes", "a", "a"}}},
      {{{"20000 Leagues"}, {"20,000 Leagues"}}, {{"20000", "ab", "ab"}, {"20000 ", "ab", "ab"}}},
      {{{"werewolf"}, {"we're"}}, {{"were", "ab", "ab"}}},
      {{{"20"}, {"2.0"}}, {{"20", "a", "a"}}, R"("title_w")"},
      {{{"wifi router"}, {"wi fi cable"}},
       {{"wifi", "ab", "ab"}, {"wifi ", "ab", "ab"}, {"wifi", "ab", "ab", noTypos}, {"wifi", "a", "a", R"(,"typos":false,"spacing":false)"}}},
      {{{.title = "their", .repeat = 3000}, {"the i"}}, {{"thei", std::string(3000, 'a'), std::string(3000, 'a')}}},
      {{{"blade"}, {"", "glad"}}, {{"blad", "a", "a"}, {"blad ", "ab", "ab"}}, mixed},
      {{{"blade"}, {.title = "", .body = "glad", .repeat = 10}}, {{"blad", "a", "abbbbbbbbbb"}}, mixed},
      {{{"Dune"}, {.title = "", .body = "done", .repeat = 3}},
       {{"dune", "a", "a"}, {"dune ", "a", "a"}}, R"("title_name","body_un")"},
      {{{"no where"}, {"now"}, {"here"}, {.title = "now here", .repeat = 2, .deleted = true}},
       {{"nowhere ", "a", "a", R"(,"typos":[12])"}, {"nowher", "a", "a", R"(,"typos":[12])"}}},
      {{{"redabcdeword"}, {"red abcdxending"}}, {{"red abcde", "ba", "ba"}}},
      {{{"Dune Messiah"}, {"Dune"}},
       {{R"(\"dune messiah\" paperback )", "", "a", {}, 0}, {"(dune messiah) paperback ", "", "a", {}, 0},
        {R"(\"dune messiah\" paperback )", "", "a", noTypos, 0}, {"(dune messiah) paperback ", "", "a", noTypos, 0}}},
      {{{"Dune Messiah"}},
       {{"+dune paperback ", "", "a", {}, 0}, {R"(\"dune\" paperback )", "", "a", {}, 0},
        {"(dune) paperback ", "", "a", {}, 0}, {"dune messiah paperback ", "", "a", {}, 0},
        {"+dune paperback ", "", "a", noTypos, 0}, {R"(\"dune\" paperback )", "", "a", noTypos, 0},
        {"(dune) paperback ", "", "a", noTypos, 0}, {"dune messiah paperback ", "", "a", noTypos, 0}}},
      {{{"Dune Hardcover", "", "Frank Herbert"}},
       {{"by:herbert paperback", "", "a", named, 0}, {"by:herbert paperback", "", "", filtered},
        {"by:* paperback ", "", "", named},
        {"(blade) | by:herbert paperback ", "", "", filtered}}},
      {{{"", "Amazon.com"}}, {{"amazon-com", "a", "a", noTypos}, {"amazon-com ", "a", "a", noTypos}}, R"("body_un")"},
      {{{"Dune Paperback"}, {"Dune"}}, {{"(dune) paperback", "a", "ab", {}, 1}}},
      {{{"blade bladed"}, {.title = "", .body = "glad", .repeat = 10},
        {"unrelated"}, {.title = "blades", .deleted = true}}, {{"blad", "a", "abbbbbbbbbb"}}, mixed},
      {{{"Dune"}, {.title = "done", .repeat = 10}, {.title = "Dune", .deleted = true},
        {.title = "done", .deleted = true}}, {{"dune ", "a", "abbbbbbbbbb"}}},
      {{{"Dune"}, {.title = "done", .repeat = 9}, {.title = "Dune", .deleted = true},
        {.title = "done", .repeat = 2, .deleted = true}}, {{"dune ", "a", "a"}}},
  };

  auto check = [&](const auto& c) {
    for (const auto& e : c.examples) {
      for (bool relax : {false, true}) {
        SCOPED_TRACE(std::format("{}{} relax={}", e.text, e.settings, relax));
        auto req = runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":[{}],
            "relax":{}{}}}}},"limit":-1,"count_limit":-1,"fields":["label_s"],
            "ops":{{"labels":{{"field_facet":{{"field":"label_s"}}}}}}}})",
            e.text, c.fields, relax ? R"({"typos_below":10000,"missing_below":10000,"max_missing":1})" : "false", e.settings));
        ASSERT_OK(req);
        EXPECT_TRUE(req->respWarnings().empty());
        const auto& want = relax ? e.expanded : e.first;
        EXPECT_EQ(want.size(), req->getMatchCount());
        std::string hits;
        for (const auto& doc : req->getAllDocs()) hits += std::get<std::string>(*find(doc, "label_s"));
        EXPECT_EQ(want, hits);
        if (relax && e.complete >= 0) {
          EXPECT_EQ(1, selectionStep(*req));
          EXPECT_EQ(e.complete, req->docList()->found_complete);
          const auto* facet = req->docList()->ops.at("labels")->facetResult();
          ASSERT_EQ(want.size(), facet->counts.size());
          for (auto count : facet->counts) EXPECT_EQ(1, count);
        }
      }
    }
  };
  for (const auto& c : cases) {
    helper.clear();
    helper.collection().setSchema(Schema::createDefaultSchema(true));
    auto writer = helper.getIndexWriter();
    writer->setAutomaticMerges(false);
    std::vector<Doc> docs;
    std::vector<std::string> deletes;
    for (size_t i = 0; i < c.docs.size(); ++i) {
      const auto& row = c.docs[i];
      for (int n = 0; n < row.repeat; ++n) {
        auto id = std::to_string(docs.size());
        auto document = flatdoc("id", id, "label_s", std::string(1, (char)('a' + i)));
        if (!row.title.empty()) document.emplace_back(c.fields == R"("title_w")" ? "title_w" : "title_name", std::string(row.title));
        if (!row.body.empty()) document.emplace_back("body_un", std::string(row.body));
        if (!row.author.empty()) document.emplace_back("author_name", std::string(row.author));
        if (row.deleted) deletes.push_back(id);
        docs.push_back(std::move(document));
      }
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    if (!deletes.empty()) {
      ASSERT_TRUE(helper.index(flatdoc("id", "extra"), UpdateMessage::COMMIT).success);
      ASSERT_TRUE(helper.deleteByIds(deletes, UpdateMessage::COMMIT).success);
    }
    ASSERT_NO_FATAL_FAILURE(check(c));
    if (!deletes.empty()) {
      writer->mergeSegments();
      auto reader = writer->snapshots.readers.getReader();
      ASSERT_EQ(1u, reader->segments().size());
      ASSERT_EQ(reader->liveDocs(), reader->maxDoc());
      ASSERT_NO_FATAL_FAILURE(check(c));
    }
  }
}

TEST_F(InstantQueryTest, listSurvivesLayoutChanges) {
  std::mt19937 rng((uint32_t)rng_seed);  // --gtest_random_seed gives others
  SCOPED_TRACE(std::format("rng_seed {}", rng_seed));
  static constexpr std::string_view words[][2] = {
      {"blade", "runner"}, {"harry", "potter"}, {"data", "base"}, {"dune", "messiah"},
      {"star", "wars"}, {"winter", "garden"}, {"planet", "signal"}, {"focus", "camera"},
  };
  constexpr int live = 36;
  SearchOverridesGuard clock(forcedDateMathNowEpochMillis);
  const int64_t now = *parseDateToEpochMillis("2026-01-01");
  forcedDateMathNowEpochMillis = now;
  std::vector<Doc> docs;
  for (int i = 0; i < live; i++) {
    const auto& title = words[i % std::size(words)];
    const auto& body = words[rng() % std::size(words)];
    docs.push_back(flatdoc("id", std::to_string(i), "key_i", i, "views_i", (int)(rng() % 1000),
        "tag_s", i % 3 ? "movie" : "book", "title_name", std::format("{} {}", title[0], title[1]),
        "body_un", std::format("{} {} {}", body[0], body[0], body[1])));
    if (i % 3 != 0) docs.back().push_back({"released_dt", now + (int64_t)(i - 18) * 86400000});
  }
  // This corpus fits in the split sample in every layout. Tombstones omit searched fields
  // because raw scoring statistics still include their postings until a merge drops them.
  std::vector<std::string> deleted;
  for (int i = 0; i < 12; i++) deleted.push_back(std::format("dead{}", i));
  auto checkLayout = [&](CollectionHelper& to, size_t segments, size_t maxDoc) {
    auto reader = to.getIndexWriter()->snapshots.readers.getReader();
    EXPECT_EQ(segments, reader->segments().size());
    EXPECT_EQ(maxDoc, reader->maxDoc());
    EXPECT_EQ(live, reader->liveDocs());
  };
  SchemaBuilder schema;
  auto& title = schema.field("title_name");
  title.parent = "_name";
  title.endpos = true;
  auto indexLayout = [&](CollectionHelper& to, size_t segments) {
    schema.set(to.collection());
    to.getIndexWriter()->setAutomaticMerges(false);
    const size_t size = docs.size() / segments;
    for (size_t start = 0; start < docs.size(); start += size) {
      CollectionHelper::UpdateBuilder batch;
      for (size_t i = start; i < start + size; i++) {
        if (i % 3 == 0) batch.add(flatdoc("id", deleted[i / 3], "tag_s", "deleted"));
        batch.add(docs[i]);
      }
      batch.commit(false);
      ASSERT_TRUE(to.submit(batch).success);
    }
    ASSERT_TRUE(to.deleteByIds(deleted, UpdateMessage::COMMIT).success);
    checkLayout(to, segments, docs.size() + deleted.size());
  };
  helper.clear();
  CollectionHelper three("three"), twelve("twelve");
  ASSERT_NO_FATAL_FAILURE(indexLayout(helper, 1));
  ASSERT_NO_FATAL_FAILURE(indexLayout(three, 3));
  std::ranges::shuffle(docs, rng);
  ASSERT_NO_FATAL_FAILURE(indexLayout(twelve, 12));

  // Reader-local document IDs break score ties by default.
  auto request = [](std::string_view text, size_t caret, int options) {
    return std::format(R"({{"query":{{"instant_query":{{"q":"{}","caret":{},"fields":[{},"body_un"],
       "proximity":{},"relax":{}{}{}{}{}{}}}}},"limit":{},"count_limit":-1,"get_scores":true,"fields":["id"],
       "sort":["score desc","key_i asc"],"ops":{{"kind":{{"field_facet":{{"field":"tag_s"}}}}}}}})",
       text, caret, (options & 7) == 2 ? R"({"field":"title_name","weight":2,"spacing":false})" : R"("title_name^2")",
       (options & 1) != 0, options == 15 ? R"({"typos_below":24,"missing_below":24,"max_missing":2})"
           : std::format(R"({{"typos_below":{},"missing_below":{},"max_missing":{},"drop":"{}"}})",
                         std::array{"0", "24", R"("always")"}[options % 3],
                         std::array{"0", "12", R"("always")"}[(options / 3) % 3], (options / 2) % 3,
                         std::array{"any", "first", "last"}[(options / 5) % 3]),
       options & 4 ? R"(,"popularity":{"field":"views_i","reference":1000})" : "",
       options & 16 ? R"(,"recency":{"field":"released_dt","half_life":"7d"})" : "",
       (options & 7) == 6 ? R"(,"spacing":false)" : "",
       std::array{"", R"(,"prefix":{"typos":"whole"},"typos":{"no_edits":["first_letter","digits"]})",
                  R"(,"prefix":{"typos":false},"typos":{"no_edits":["digit_words"]})"}[options % 3],
       options == 15 ? "" : std::format(R"(,"factors":{{"typos":{},"spacing":{},"missing":{},"whole_word":{}}})",
           std::array{0.05, 0.15, 0.25}[options % 3], std::array{0.25, 0.45, 1.0}[(options / 2) % 3],
           std::array{0.02, 0.2, 0.85}[(options / 3) % 3], std::array{1.0, 5.0, 64.0}[(options / 5) % 3]),
       options & 8 ? 10 : 100);
  };
  std::vector<std::string> queries{request("bladerunner zzyzx", 17, 15)};
  for (int i = 0; i < 32; i++) {
    const auto& first = words[rng() % std::size(words)];
    const auto& second = words[rng() % std::size(words)];
    const bool joined = i % 5 == 0;
    std::string text;
    for (int w = 0; w < 1 + i / 8; w++) {
      std::string word(w < 2 && !(joined && w == 1) ? first[w] : second[w % 2]);
      if (w == 0 && joined) word += first[1];
      if (w == 0 && !joined && i % 3 == 0) std::swap(word[1], word[2]);
      if (w == i / 8 && i % 3 == 1) word.resize(2 + rng() % (word.size() - 2));
      if (w) text += ' ';
      text += word;
    }
    const size_t caret = i % 3 == 2 ? 2 : text.size();
    queries.push_back(request(text, caret, i));
  }
  SearchOverridesGuard scoring(TypoQuery::exhaustiveProximityForTests);
  for (bool merged : {false, true}) {
    if (merged) {
      for (auto* to : {&three, &twelve}) {
        to->getIndexWriter()->mergeSegments();
        checkLayout(*to, 1, live);
      }
    }
    for (const auto& query : queries) {
      SCOPED_TRACE(query);
      TypoQuery::exhaustiveProximityForTests = true;
      auto want = runSelectionList(helper, query);
      TypoQuery::exhaustiveProximityForTests = false;
      ASSERT_OK(want);
      EXPECT_TRUE(want->respWarnings().empty());
      if (&query == &queries.front()) {
        EXPECT_GT(want->getMatchCount(), 0);
        EXPECT_EQ(0, want->docList()->found_complete);
        EXPECT_GT(selectionStep(*want), 0);
      }
      for (auto* to : {&three, &twelve}) {
        SCOPED_TRACE(std::format("{}, merged={}", to->collection().getId().name, merged));
        auto got = runSelectionList(*to, query);
        ASSERT_OK(got);
        EXPECT_TRUE(got->respWarnings().empty());
        EXPECT_EQ(selectionStep(*want), selectionStep(*got));
        expectSameList(*want->docList(), *got->docList(), "kind");
      }
    }
  }
}

TEST_F(InstantQueryTest, exactSpellingChoicesSurviveReindexing) {
  constexpr std::pair<std::string_view, std::string_view> words[] = {
      {"mad", "max"}, {"mad", "trail"}, {"furiosa", "max"}, {"madman", "road"},
      {"madman", "highway"}, {"madman", "drive"}, {"blade", "runner"}, {"bladerunner", "sequel"},
      {"harry", "potter"}, {"winter", "garden"}, {"don't", "look"}, {"star", "trek"},
      {"amazon.com", "sale"}, {"dune", "messiah"}, {"home", "alone"}, {"where", "now"},
  };
  CollectionHelper many("many"), reindexed("reindexed");
  auto index = [&](CollectionHelper& to, size_t batchSize, bool replace) {
    to.clear();
    to.getIndexWriter()->setAutomaticMerges(false);
    std::vector<Doc> batch;
    for (size_t i = 0; i < std::size(words); ++i) {
      auto [a, b] = words[i];
      batch.push_back(flatdoc("id", std::to_string(i), "key_i", (int)i, "body_un", std::format("{} {}", a, b)));
      if (batch.size() != batchSize) continue;
      ASSERT_TRUE(to.indexAll(batch, UpdateMessage::COMMIT).success);
      if (replace) {
        batch.pop_back();
        ASSERT_TRUE(to.indexAll(batch, UpdateMessage::COMMIT).success);
      }
      batch.clear();
    }
  };
  ASSERT_NO_FATAL_FAILURE(index(helper, std::size(words), false));
  ASSERT_NO_FATAL_FAILURE(index(many, 4, false));
  ASSERT_NO_FATAL_FAILURE(index(reindexed, 4, true));
  auto dirty = reindexed.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(std::size(words), dirty->liveDocs());
  ASSERT_EQ(std::size(words) + 12, dirty->maxDoc());
  ASSERT_GT(dirty->segments().size(), 1);

  std::mt19937 rng{(uint32_t)rng_seed};
  for (int i = 0; i < 35; ++i) {
    const auto [a, b] = words[6 + rng() % 4];
    std::vector<std::string> tokens;
    bool unfinished = i >= 3;
    switch (i % 7) {
      case 0: tokens = {"madmax"}; break;  // One pair, fewer than the correction, but ten times chance.
      case 1: tokens = {"dont"}; break;
      case 2: tokens = {"wherenow"}; break;
      case 3: tokens = {std::string(b), std::string(a) + b.front()}; break;
      case 4: tokens = {std::string(a), std::string(b.substr(0, b.size() - 1))}; break;
      case 5: tokens = {std::string(a) + std::string(b.substr(0, b.size() - 1))}; break;
      case 6:
        tokens = {std::string(a), std::string(b)};
        std::swap(tokens.back()[1], tokens.back()[2]);
        break;
    }
    std::vector<TypedWords::Place> places(tokens.size());
    std::vector<TypedWords::Word> typed;
    for (size_t j = 0; j < tokens.size(); ++j) {
      typed.push_back({.form = tokens[j], .first = (int32_t)j, .unfinished = unfinished && j + 1 == tokens.size()});
      if (j + 1 < tokens.size()) places[j].next = TypedWords::Link::SPACE;
    }
    std::string joined;
    if (tokens.size() == 2) {
      joined = tokens[0] + tokens[1];
      typed.push_back({.form = joined, .places = 2, .kind = TypedWords::Word::Kind::JOIN,
                       .mark = (int32_t)tokens[0].size(), .unfinished = unfinished});
    }
    std::string text = tokens[0];
    if (tokens.size() == 2) text += " " + tokens[1];
    if (!unfinished) text += ' ';
    SCOPED_TRACE(text);
    for (auto reading : {Reading::SPACING, Reading::CORRECTED}) {
      const std::array fields{TypedWords::Field{.name = "body_un"}};
      auto readings = [&](CollectionHelper& to) {
        auto reader = to.getIndexWriter()->snapshots.readers.getReader();
        MemPool pool;
        Query::Context context(pool, *reader);
        TypedWords words{places, fields, typed, {.loosest = reading}};
        const auto& options = Spellings::choose(context, words);
        std::vector<std::tuple<int32_t, int32_t, std::string, std::string, Spelling::Kind, Reading, int32_t>> seen;
        for (const auto& edge : options.edges) for (const auto& s : edge.spellings) {
          if (s.in(0) != Spelling::Presence::ABSENT) {
            seen.emplace_back(edge.first, edge.places, s.term, s.second, s.kind, s.from, s.edits);
          }
        }
        std::ranges::sort(seen);
        return seen;
      };
      auto want = readings(helper);
      if (i == 0) {
        EXPECT_TRUE(std::ranges::contains(want, std::tuple{0, 1, std::string("mad"), std::string("max"),
                                                         Spelling::Kind::SPLIT, Reading::TYPED, 0}));
      }
      EXPECT_EQ(want, readings(many));
      EXPECT_EQ(want, readings(reindexed));
    }
    auto request = std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":["body_un"],"proximity":{},"relax":{}}}}},
        "limit":-1,"count_limit":-1,"get_scores":true,"fields":["id"],"sort":["score desc","key_i asc"]}})",
        text, i % 2 != 0, i % 3 ? R"({"typos_below":100,"missing_below":100,"max_missing":1})" : "false");
    auto want = runSelectionList(helper, request);
    auto clean = runSelectionList(many, request);
    auto copied = runSelectionList(reindexed, request);
    ASSERT_OK(want);
    ASSERT_OK(clean);
    ASSERT_OK(copied);
    for (const auto* req : {want.get(), clean.get(), copied.get()}) EXPECT_TRUE(req->respWarnings().empty());
    expectSameList(*want->docList(), *clean->docList(), "");
    // These splits are fully counted. Raw scoring statistics include the deleted copies until a merge,
    // so the reindexed layout must retain the same hits and readings even when its scores and order differ.
    auto ids = [](const LocalReq& req) {
      std::set<std::string> result;
      for (const auto& doc : req.getAllDocs()) result.insert(std::get<std::string>(*find(doc, "id")));
      return result;
    };
    EXPECT_EQ(ids(*want), ids(*copied));
    expectSameCounts(*want->docList(), *copied->docList());
    EXPECT_EQ(selectionStep(*want), selectionStep(*clean));
    EXPECT_EQ(selectionStep(*want), selectionStep(*copied));
  }
}

TEST_F(InstantQueryTest, typedTextWithSparseFieldFeatures) {
  helper.clear();
  SchemaBuilder schema;
  std::string error;
  for (auto [name, definition] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
           {"no_norms", R"({"parent":"_w","norms":false})"},
           {"docs_only", R"({"parent":"_w","index_options":"docs"})"},
           {"freqs_only", R"({"parent":"_w","index_options":"freqs"})"},
           {"no_docs", R"({"parent":"_w"})"},
           {"stopped", R"({"type":"text","analyzer":{"tokenizer":"whitespace",
                       "filters":[{"name":"stop","params":{"words":["gone"]}}]}})"}}) {
    ASSERT_TRUE(api::read_json(schema.field(name), definition, schema.mr(), &error)) << name << ": " << error;
  }
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "no_norms", "blade runner"),
      flatdoc("id", "2", "docs_only", "blade runner"), flatdoc("id", "3", "freqs_only", "blade blade runner"),
      flatdoc("id", "4", "stopped", "gone blade runner"), flatdoc("id", "5", "no_norms", "c s lewis", "docs_only", "c s lewis"),
      flatdoc("id", "6", "freqs_only", "c s lewis")}, UpdateMessage::COMMIT).success);
  constexpr auto fields = R"({"instant_query":{"fields":["no_norms","docs_only","freqs_only","no_docs","stopped"],"proximity":true}})";
  for (const auto* text : {"blaed runn", "bladerunner", "\"blade runn", "\"blade runner\"", "gone blade", "gone ", "cs lew", "cs"}) {
    SCOPED_TRACE(text);
    auto req = run(fields, text, true);
    ASSERT_OK(req);
    EXPECT_TRUE(req->respWarnings().empty());
    if (std::string_view(text) == "blaed runn") {
      EXPECT_EQ(4, req->docList()->row_count);
    }
  }
  auto stopped = run(R"({"instant_query":{"fields":["stopped"],"proximity":true}})", "gone blade", true);
  ASSERT_OK(stopped);
  EXPECT_TRUE(stopped->respWarnings().empty());
  EXPECT_EQ(1, stopped->docList()->row_count);
}

TEST_F(InstantQueryTest, emptySingletonAndDeletedLists) {
  helper.clear();
  helper.collection().setSchema(Schema::createDefaultSchema(true));
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  constexpr auto query = R"({"query":{"instant_query":{"q":"blaed runn","fields":["title_name"],"typos":true,
      "proximity":true,"popularity":{"field":"views_i","reference":1000},
      "recency":{"field":"released_dt","half_life":"1y"},"relax":{"typos_below":10,"missing_below":10,"max_missing":1}}},
      "count_limit":-1,"get_scores":true,"fields":["id"],"ops":{"kind":{"field_facet":{"field":"tag_s"}}}})";
  auto check = [&](int maxDoc, int live, int found) {
    auto reader = writer->snapshots.readers.getReader();
    EXPECT_EQ(maxDoc, reader->maxDoc());
    EXPECT_EQ(live, reader->liveDocs());
    auto req = runSelectionList(helper, query);
    ASSERT_OK(req);
    EXPECT_TRUE(req->respWarnings().empty());
    EXPECT_EQ(found, req->getMatchCount());
    const auto& list = *req->docList();
    EXPECT_EQ(found, list.row_count);
    if (found) {
      EXPECT_GT(std::get<api::ColFloat>(list.columns.at("_score_").kind).v[0], 0.0f);
      ASSERT_TRUE(list.ops.contains("kind"));
      const auto& facet = *list.ops.at("kind")->facetResult();
      ASSERT_EQ(1u, facet.counts.size());
      EXPECT_EQ(1, facet.counts[0]);
      EXPECT_EQ("movie", std::get<api::ColStr>(facet.bucket_ids->kind).v[0]);
    } else if (const auto* op = list.ops.find("kind")) {
      EXPECT_TRUE((**op).facetResult()->counts.empty());
    }
  };
  const auto film = flatdoc("id", "film", "title_name", "blade runner", "views_i", 30,
                            "tag_s", "movie", "released_dt", "2026-01-01");
  ASSERT_NO_FATAL_FAILURE(check(0, 0, 0));
  ASSERT_TRUE(helper.index(film, UpdateMessage::COMMIT).success);
  ASSERT_NO_FATAL_FAILURE(check(1, 1, 1));
  ASSERT_TRUE(helper.deleteById("film", UpdateMessage::COMMIT).success);
  ASSERT_NO_FATAL_FAILURE(check(0, 0, 0));  // A commit drops a fully deleted segment.
  ASSERT_TRUE(helper.indexAll({film, flatdoc("id", "unrelated")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("film", UpdateMessage::COMMIT).success);
  ASSERT_NO_FATAL_FAILURE(check(2, 1, 0));  // The reader can still see the dead postings.
}

static void checkRequiredTypedCandidateBatches(CollectionHelper& helper, bool raw, int titleLengths) {
  SCOPED_TRACE(raw);
  SCOPED_TRACE(titleLengths);
  SearchOverridesGuard testSettings(NormsWriter::rawLayoutsForTests, forcedDateMathNowEpochMillis);
  NormsWriter::rawLayoutsForTests = raw;
  const int64_t now = *parseDateToEpochMillis("2026-01-01");
  forcedDateMathNowEpochMillis = now;
  constexpr std::string_view recency = R"(,"recency":{"field":"released_dt","half_life":"7d"})";
  helper.clear();
  helper.collection().setSchema(Schema::createDefaultSchema(true));
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  const std::array titles{"the blade runner", "of the blue moon", "the boy", "blade reunion",
                          "the blade rush", "of the board", "red leaf", "the reindeer"};
  constexpr int lateTitle = 38001;
  for (int segment = 0; segment < 2; ++segment) {
    std::vector<Doc> docs;
    for (int i = 0; i < (segment == 0 ? 39025 : 11217); ++i) {
      auto title = std::format("{} bword{} rword{}", titles[(size_t)i % titles.size()], i % 19, i % 19);
      for (int extra = i % titleLengths; extra > 0; --extra) title += " extra";
      bool highPopularity = segment == 0 && lateTitle < i && i <= lateTitle + 16;
      if (i == lateTitle || highPopularity) title = "b";
      docs.push_back(flatdoc("id", std::to_string(segment * 40000 + i),
          "title_name", std::move(title), "author_name", i % 4 == 0 ? "herbert" : "other",
          "tag_s", i % 3 == 0 ? "yes" : "no",
          "wide_s", segment == 0 && i % 20 != 0 ? "yes" : "no", "views_i", i % 19,
          "front_i", highPopularity ? 5000 : 0));
      if (i % 5 != 0) docs.back().push_back({"factor_d", (i % 19) * 0.125});
      if (i % 3 != 0) docs.back().push_back({"released_dt", now + (int64_t)(i / 600 % 31 - 15) * 86400000});
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("0", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("1", UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(TypoQuery::disableCandidateConjunctionsForTests,
      TypoQuery::exhaustiveProximityForTests);
  std::atomic<bool> batched = false;
  std::atomic<bool> floored = false;
  std::atomic<int64_t> pricedWithFloor = 0;
  std::atomic<int64_t> unfloored = 0;
  Signal::listen("typedCandidateBatch", [&](void* arg, void* bounded, void*) -> void* {
    if (*(int32_t*)arg > 1) batched.store(true);
    if (*(bool*)bounded) {
      floored.store(true);
      pricedWithFloor += *(int32_t*)arg;
    } else {
      unfloored += *(int32_t*)arg;
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("typedCandidateBatch"); });
  constexpr auto body = R"({{"query":{{"instant_query":{{"q":"{}","fields":["title_name"],
      "qualifiers":{{"by":{{"fields":["author_name"]}},"kind":{{"fields":["tag_s"],"filter":true}}}},
      "proximity":true,"relax":false{}}}}},"limit":10,"get_scores":true,"fields":["id"],"max_parallel":-2{}}})";
  auto pricing = LuxirTest::rng;
  for (auto q : {"(the | of) b", "by:herbert kind:yes b", "by:herbert blade r"}) {
    for (int execution : {0, 1, 2, 3, 4, 5, 6}) {
      SCOPED_TRACE(q);
      SCOPED_TRACE(execution);
      const auto extra = std::array{
          "", R"(,"count_limit":-1)", R"(,"ops":{"tag":{"field_facet":{"field":"tag_s"}}})", "",
          R"(,"min_score":0.01,"count_limit":-1,"ops":{"tag":{"field_facet":{"field":"tag_s"}}})",
          R"(,"collapse":"views_i","count_limit":-1,"ops":{"tag":{"field_facet":{"field":"tag_s"}}})",
          R"(,"sort":"views_i desc","count_limit":-1,"ops":{"tag":{"field_facet":{"field":"tag_s"}}})"};
      std::string options = execution == 3
          ? std::format(R"(,"popularity":{{"field":"views_i","reference":19}}{})", recency) : "";
      if (execution >= 4) {
        options += std::format(R"(,"factors":{{"typos":{},"spacing":{},"missing":{},"whole_word":{}}})",
            std::array{0.03, 0.17, 0.39}[pricing() % 3], std::array{0.4, 0.8, 1.0}[pricing() % 3],
            std::array{0.04, 0.24, 0.8}[pricing() % 3], std::array{1.0, 16.0, 1024.0}[pricing() % 3]);
      }
      auto json = std::format(body, q, options, extra[execution]);
      TypoQuery::disableCandidateConjunctionsForTests = true;
      TypoQuery::exhaustiveProximityForTests = execution != 0;
      auto want = runSelectionList(helper, json);
      ASSERT_OK(want);
      ASSERT_GT(want->docList()->row_count, 0);
      TypoQuery::disableCandidateConjunctionsForTests = false;
      TypoQuery::exhaustiveProximityForTests = false;
      auto got = runSelectionList(helper, json);
      ASSERT_OK(got);
      expectSameCounts(*want->docList(), *got->docList());
      expectSameRows(*want->docList(), *got->docList(), "tag");
      auto* root = static_cast<RootOp::Calc*>(got->rootCalc.get());
      EXPECT_EQ(execution == 1 || execution == 2,
                static_cast<const TopDocsReq&>(*root->getOp().subOps.at("q")).splitPositionalRanking);
    }
  }
  for (int limit : {0, 10}) {
    SCOPED_TRACE(limit);
    auto json = std::format(R"({{"query":{{"instant_query":{{"q":"blade blue moon ",
        "fields":["title_name"],"typos":false,"proximity":true,"relax":{{"typos_below":8000,"missing_below":8000,"max_missing":1}}{}}}}},
        "limit":{},"count_limit":-1,"get_scores":true,"fields":["id"],
        "ops":{{"tag":{{"field_facet":{{"field":"tag_s","selected":["yes"]}}}}}}}})", recency, limit);
    TypoQuery::exhaustiveProximityForTests = true;
    auto exhaustive = runSelectionList(helper, json);
    TypoQuery::exhaustiveProximityForTests = false;
    auto competitive = runSelectionList(helper, json);
    ASSERT_OK(exhaustive);
    ASSERT_OK(competitive);
    EXPECT_EQ(selectionStep(*exhaustive), selectionStep(*competitive));
    expectSameCounts(*exhaustive->docList(), *competitive->docList());
    expectSameRows(*exhaustive->docList(), *competitive->docList(), "tag");
  }
  // The wide filter has matches only in the first segment. Competitive
  // pruning can shrink its batches before the child sees them.
  constexpr std::string_view popularity = R"(,"popularity":{"field":"views_i","reference":19})";
  auto typed = [](std::string_view boost, bool proximity = true) {
    return std::format(R"({{"instant_query":{{"q":"b","fields":["title_name"],"prefix":true,"proximity":{},"relax":false{}}}}})",
                       proximity, boost);
  };
  auto top = [&](const std::string& query, std::string_view filter) {
    return runSelectionList(helper, std::format(R"({{"query":{},"filter":[{}],"limit":10,"count_limit":0,"get_scores":true,
        "fields":["id"],"max_parallel":-2}})", query, filter));
  };
  auto inBoolean = [&](std::string_view clause) {
    return std::format(R"({{"boolean":{{"required":[{}],{}}}}})", typed(popularity), clause);
  };
  auto words = typed("", false), popularWords = typed(popularity, false);
  auto close = typed(""), popularClose = typed(popularity);
  // Filters and exclusions alike, whether they are below the factor of the
  // popularity or there is none.
  for (auto [reference, query, filter] : std::initializer_list<std::tuple<std::string, std::string, std::string_view>>{
           {close, close, R"("wide_s:yes")"}, {close, close, R"("-wide_s:no")"},
           {popularClose, popularClose, R"("wide_s:yes")"}, {popularClose, popularClose, R"("-wide_s:no")"},
           {popularClose, popularClose, R"("*:*","wide_s:yes")"},
           {popularClose, inBoolean(R"("filter":["wide_s:yes"])"), ""}, {popularClose, inBoolean(R"("prohibited":["wide_s:no"])"), ""},
           {words, words, R"("wide_s:yes")"}, {words, words, R"("-wide_s:no")"},
           {popularWords, popularWords, R"("wide_s:yes")"}, {popularWords, popularWords, R"("-wide_s:no")"}}) {
    SCOPED_TRACE(query);
    SCOPED_TRACE(filter);
    SearchOverridesGuard fold(disableTopDocsFilterFold);
    disableTopDocsFilterFold = true;
    auto want = top(reference, R"("wide_s:yes")");
    disableTopDocsFilterFold = false;
    batched.store(false);
    floored.store(false);
    SkipStatsScope stats;
    auto got = top(query, filter);
    ASSERT_OK(want);
    ASSERT_OK(got);
    auto ids = std::get<api::ColStr>(want->docList()->columns.at("id").kind).v;
    ASSERT_FALSE(ids.empty());
    if (reference == close || reference == words) {
      EXPECT_EQ(ids.front(), std::to_string(lateTitle));
    }
    expectSameRows(*want->docList(), *got->docList(), "tag");
    EXPECT_TRUE(batched.load());
    EXPECT_TRUE(floored.load());
    // The typed text has a floor of its own to look ahead with, also below a factor.
    if (reference == popularClose) {
      EXPECT_GT(SkipStats::typoDocsPassedOver, 0);
    }
  }
  // A filter that everything passes leaves the query as it is without one.
  for (auto [filter, rules] : {std::pair(R"("wide_s:yes")", BooleanQuery::R6_FILTERS_BELOW),
                               std::pair(R"("*:*")", BooleanQuery::R5_MATCH_ALL_ELIMINATE)}) {
    auto list = top(typed(popularity), filter);
    ASSERT_OK(list);
    auto& root = *static_cast<RootOp::Calc*>(list->rootCalc.get());
    auto* query = dynamic_cast<const BooleanQuery*>(static_cast<const TopDocsReq&>(*root.getOp().subOps.at("q")).query);
    ASSERT_NE(query, nullptr);
    MemPool pool;
    auto view = query->normalizationForTest(pool);
    EXPECT_EQ(view.ruleMask, rules | BooleanQuery::R4_SINGLE_CLAUSE_UNWRAP);
    EXPECT_EQ(view.singleChildType, std::type_index(typeid(RescoreQuery)));
  }

  constexpr auto qualified = R"({{"instant_query":{{"q":"kind:yes b","fields":["title_name"],
      "qualifiers":{{"kind":{{"fields":["wide_s"],"filter":true}}}},
      "proximity":true,"relax":false{}}}}})";
  constexpr std::string_view hasFactor = R"(,"filter":[{"exists":{"field":"factor_d"}}])";
  for (auto [factor, filter] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
           {"", ""}, {"def(factor_d, 0.5)", ""}, {"0.25", ""}, {"0", ""}, {"factor_d", ""}, {"factor_d", hasFactor}}) {
    SCOPED_TRACE(std::format("{} {}", factor, filter));
    auto query = factor.empty()
        ? std::format(qualified, R"(,"popularity":{"field":"factor_d","reference":1})")
        : std::format(R"({{"rescore":{{"query":{},"expr":"score * {}"}}}})",
                      std::format(qualified, ""), factor);
    for (std::string_view complete : {"",
        R"(,"count_limit":-1,"ops":{"tag":{"field_facet":{"field":"tag_s"}}})"}) {
      auto request = std::format(R"({{"query":{},"limit":10,"get_scores":true,"fields":["id"],
          "max_parallel":-2{}{}}})", query, filter, complete);
      auto run = [&]() {
        auto req = localReq(helper.getSearchEngine());
        parseQueryRequest(request, req->rawRequest(), req->mr);
        req->collection(helper.collection().getId().name).execute();
        return req;
      };
      TypoQuery::disableCandidateConjunctionsForTests = true;
      TypoQuery::exhaustiveProximityForTests = true;
      auto exhaustive = run();
      TypoQuery::disableCandidateConjunctionsForTests = false;
      TypoQuery::exhaustiveProximityForTests = false;
      floored.store(false);
      auto ranked = run();
      if (factor == "factor_d" && filter.empty()) {
        EXPECT_FALSE(exhaustive->ok());
        EXPECT_FALSE(ranked->ok());
        EXPECT_EQ(exhaustive->errorMsg(), ranked->errorMsg());
      } else {
        ASSERT_OK(exhaustive);
        ASSERT_OK(ranked);
        expectSameCounts(*exhaustive->docList(), *ranked->docList());
        expectSameRows(*exhaustive->docList(), *ranked->docList(), "tag");
        if (factor.empty()) {
          EXPECT_TRUE(floored.load());
        }
      }
    }
  }
  if (raw || titleLengths != 9) return;
  SearchOverridesGuard fold(disableTopDocsFilterFold);
  disableTopDocsFilterFold = true;
  std::string sparse;
  for (int i = 0; i < 80; ++i) {
    if (i != 0) sparse += ',';
    sparse += std::format("\"id:{}\"", i * 200 + 3);
  }
  auto compare = [&](const std::string& request) {
    TypoQuery::disableCandidateConjunctionsForTests = true;
    TypoQuery::exhaustiveProximityForTests = true;
    auto exhaustive = runSelectionList(helper, request);
    TypoQuery::disableCandidateConjunctionsForTests = false;
    TypoQuery::exhaustiveProximityForTests = false;
    if (SkipStats::enabled) SkipStats::reset();
    unfloored.store(0);
    pricedWithFloor.store(0);
    auto ranked = runSelectionList(helper, request);
    EXPECT_TRUE(exhaustive->ok());
    EXPECT_TRUE(ranked->ok());
    if (!exhaustive->ok() || !ranked->ok()) return ranked;
    expectSameCounts(*exhaustive->docList(), *ranked->docList());
    expectSameRows(*exhaustive->docList(), *ranked->docList(), "tag");
    return ranked;
  };
  for (std::string_view popularity : {"", R"(,"popularity":{"field":"views_i","reference":19})"}) {
    auto query = std::format(qualified, popularity);
    for (int limit : {10, 1000}) {
      SCOPED_TRACE(std::format("{} {}", popularity, limit));
      auto request = std::format(R"({{"query":{},"filter":[{{"boolean":{{"optional":[{}]}}}}],
          "limit":{},"count_limit":0,"get_scores":true,"fields":["id"],"max_parallel":-2}})", query, sparse, limit);
      auto ranked = compare(request);
      ASSERT_EQ(std::min(limit, 80), ranked->docList()->row_count);
      EXPECT_GT(unfloored.load(), 0);
      EXPECT_LE(unfloored.load(), 160);
      if (limit == 10) {
        // An empty run can grow. All probes together should still price
        // fewer documents than one full competitive batch.
        EXPECT_GT(pricedWithFloor.load(), 0);
        EXPECT_LT(pricedWithFloor.load(), DocsEnumMeta::L1_DOCS);
      }
    }
  }
  for (std::string_view sort : {"", R"(,"sort":"views_i desc")"}) {
    SCOPED_TRACE(sort);
    auto request = std::format(R"({{"query":{{"instant_query":{{"q":"kind:yes blade b",
        "fields":["title_name"],"qualifiers":{{"kind":{{"fields":["wide_s"],"filter":true}}}},
        "proximity":true,"typos":false,"relax":{{"typos_below":20000,"missing_below":20000,"max_missing":1}},
        "popularity":{{"field":"front_i","reference":1,"strength":20}}}}}},"limit":10,"count_limit":-1,
        "get_scores":true,"fields":["id"],"max_parallel":-2{}}})", sort);
    SkipStatsScope stats;
    auto ranked = compare(request);
    ASSERT_GT(selectionStep(*ranked), 0);
    auto* root = static_cast<RootOp::Calc*>(ranked->rootCalc.get());
    const auto& top = static_cast<const TopDocsReq&>(*root->getOp().subOps.at("q"));
    EXPECT_EQ(sort.empty(), top.followsFirstStep());
    EXPECT_EQ(sort.empty(), SkipStats::typoFrontDocsScored > 0);
  }
  constexpr auto bare = R"({{"query":{},"limit":10,"count_limit":0,"get_scores":true,"fields":["id"],"max_parallel":-2}})";
  // Under a factor whose floor reaches a typed text that is scored one document at a time.
  auto factor = [](std::string_view query, std::string_view more = "") {
    return std::format(R"({{"rescore":{{"query":{},"expr":"(1 + views_i) * score"{}}}}})", query, more);
  };
  std::string blade = close;
  blade.replace(blade.find(R"("b")"), 3, R"("blade")");
  for (const auto& query : {
           factor(std::format(R"({{"dis_max":{{"queries":[{},{}]}}}})", close, blade)),
           factor(std::format(R"({{"boolean":{{"optional":[{},"title_name:extra"]}}}})", close)),
           std::format(R"({{"boolean":{{"required":[{}],"prohibited":["wide_s:no"]}}}})", factor(close, R"(,"min_score":2)")),
           // no title has all of these
           std::string(R"({"instant_query":{"q":"blade bword3 rword4 b","fields":["title_name"],"proximity":true,"typos":false,
               "relax":{"typos_below":20000,"missing_below":20000,"max_missing":1},
               "popularity":{"field":"front_i","reference":1,"strength":20}}})")}) {
    SCOPED_TRACE(query);
    auto ranked = compare(std::format(bare, query));
    ASSERT_OK(ranked);
    EXPECT_EQ(10, ranked->docList()->row_count);
    EXPECT_EQ(query.contains(R"("relax":{)"), selectionStep(*ranked) > 0);
  }
  {
    // Some titles have all words, but fewer than the page takes.
    SkipStatsScope stats;
    auto ranked = compare(R"({"query":{"instant_query":{"q":"reunion bword3 rword3 b","fields":["title_name"],
        "proximity":true,"typos":false,"relax":{"typos_below":20000,"missing_below":20000,"max_missing":1},
        "popularity":{"field":"views_i","reference":19}}},"filter":["wide_s:no"],"limit":100,"count_limit":0,
        "get_scores":true,"fields":["id"],"max_parallel":-2})");
    ASSERT_OK(ranked);
    EXPECT_EQ(100, ranked->docList()->row_count);
    EXPECT_GT(selectionStep(*ranked), 0);
    auto* root = static_cast<RootOp::Calc*>(ranked->rootCalc.get());
    const auto& top = static_cast<const TopDocsReq&>(*root->getOp().subOps.at("q"));
    EXPECT_TRUE(top.followsFirstStep());
    ASSERT_TRUE(top.step->first.has_value());
    EXPECT_FALSE(top.step->first->empty());
  }
  // Beside another scoring clause only dear scores wait for what all clauses match.
  for (const auto& [query, dear, phrase] : {std::tuple(words, false, "the blade"), std::tuple(close, true, "of the")}) {
    SCOPED_TRACE(query);
    floored.store(false);
    compare(std::format(bare, std::format(R"({{"boolean":{{"required":[{},"title_name:extra"]}}}})", query)));
    EXPECT_EQ(dear, floored.load());
    // The positions of an excluded phrase are read only for what reaches the
    // floor. Later requests can find it in the filter cache.
    auto excluded = std::format(bare, std::format(R"({{"boolean":{{"required":[{}],"filter":["wide_s:yes"],
        "prohibited":["title_name:\"{}\""]}}}})", query, phrase));
    SkipStatsScope stats;
    ASSERT_OK(runSelectionList(helper, excluded));
    EXPECT_LT(SkipStats::phraseVerifies, 2000);
    compare(excluded);
  }
  compare(R"({"query":{"boolean":{"optional":[{"instant_query":{"q":"b","fields":["title_name"],
      "proximity":true,"relax":false}},{"boost":{"query":"title_name:extra","boost":0.301}},
      {"boost":{"query":"title_name:blade","boost":1.515}}]}},"limit":10,"count_limit":-1,
      "get_scores":true,"fields":["id"],"max_parallel":-2})");
}

TEST_F(InstantQueryTest, requiredTypedCandidateBatchesPreserveScores) {
  ASSERT_NO_FATAL_FAILURE(checkRequiredTypedCandidateBatches(helper, false, 9));
  ASSERT_NO_FATAL_FAILURE(checkRequiredTypedCandidateBatches(helper, true, 9));
  ASSERT_NO_FATAL_FAILURE(checkRequiredTypedCandidateBatches(helper, false, 28));
}

TEST_F(InstantQueryTest, openQuotesBesideAFilterThatLeavesOutSegments) {
  helper.clear();
  helper.getIndexWriter()->setAutomaticMerges(false);
  const std::array words{"read", "reading", "reader", "red"};
  for (int segment = 0; segment < 4; ++segment) {
    std::vector<Doc> docs;
    for (int i = 0; i < 40 * (segment + 1); ++i) {
      docs.push_back(flatdoc("id", std::format("{}-{}", segment, i), "tag_s", std::to_string(segment), "title_un",
          std::format("{} more n{}", words[(size_t)i % 4], i % 7), "body_un", std::format("well {}", words[(size_t)i % 3])));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (std::string_view fields : {R"(["title_un"])", R"(["title_un","body_un^0.5"])"}) {
    for (std::string_view typed : {R"(\"read)", R"(\"more n)", R"(\"reading more n)", "read"}) {
      SCOPED_TRACE(std::format("{} {}", fields, typed));
      auto found = [&](std::string_view filter) {
        auto got = runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":{},"relax":false,
            "typos":false}}}}{},"limit":1000,"fields":["id"],"get_scores":true}})", typed, fields, filter));
        EXPECT_OK(got);
        return scores(std::move(got));
      };
      auto all = found("");
      EXPECT_GT(all.size(), 20u);
      std::erase_if(all, [](const auto& hit) { return !hit.first.starts_with("2-"); });
      EXPECT_FALSE(all.empty());
      for (int again = 0; again < 2; ++again) EXPECT_EQ(all, found(R"(,"filter":["tag_s:2"])"));
    }
  }
}

TEST_F(InstantQueryTest, competitivePrefixPositionRanges) {
  SearchOverridesGuard guard(ClosenessSource::routeForTests, TypoQuery::exhaustiveProximityForTests);
  ClosenessSource::routeForTests = ClosenessSource::Route::WINDOWS;
  SchemaBuilder schema;
  auto& title = schema.field("title_name");
  title.parent = "_name";
  title.endpos = true;
  constexpr int32_t segmentRows = 18 * DocsEnumMeta::L1_DOCS;
  for (int segments : {1, 2}) {
    helper.clear();
    helper.getIndexWriter()->setAutomaticMerges(false);
    schema.set(helper.collection());
    for (int segment = 0; segment < segments; ++segment) {
      std::vector<Doc> docs;
      docs.reserve(segmentRows);
      for (int32_t row = 0; row < segmentRows; ++row) {
        int32_t id = segment * segmentRows + row;
        // "pyth" only begins words, "jupy" is one too, in the last segment.
        bool last = row >= segmentRows - 16;
        auto pyth = std::format("pyth{}", id % 4093);
        auto jupy = row == segmentRows - 1 && segment + 1 == segments ? "jupy" : std::format("jupy{}", id % 4093);
        auto text = last ? std::format("{} {} red green", pyth, jupy) : std::format("red green {} {}", pyth, jupy);
        // Most titles are too long to compete, which leaves few to read.
        if (row >= 128 && !last && row % 32 != 0) {
          for (int n = 0; n < 5; ++n) text += " red blue yellow white black brown";
        }
        docs.push_back(flatdoc("id", std::to_string(id), "title_name", std::move(text)));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    ASSERT_EQ((size_t)segments, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());
    for (auto prefix : {"pyth", "jupy"}) {
      SCOPED_TRACE(std::format("{} in {} segments", prefix, segments));
      auto request = std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":["title_name"],
          "typos":false,"relax":false}}}},"limit":10,"fields":["id"],"get_scores":true,"max_parallel":-2}})", prefix);
      TypoQuery::exhaustiveProximityForTests = true;
      auto want = runSelectionList(helper, request);
      ASSERT_OK(want);
      TypoQuery::exhaustiveProximityForTests = false;
      auto got = runSelectionList(helper, request);
      ASSERT_OK(got);
      ASSERT_EQ(10, got->docList()->row_count);
      expectSameRows(*want->docList(), *got->docList(), "unused");
    }
  }
  helper.clear();
  helper.collection().setSchema(Schema::createDefaultSchema(true));
}

// Few documents need the positions of a beginning. They are not read in all that have the word
// beside it, nor does each of them open all its lists again.
TEST_F(InstantQueryTest, beginningIsReadInFewDocuments) {
  SearchOverridesGuard guard(ClosenessSource::routeForTests, TypoQuery::exhaustiveProximityForTests);
  ClosenessSource::routeForTests = ClosenessSource::Route::WINDOWS;
  SchemaBuilder schema;
  auto& title = schema.field("title_name");
  title.parent = "_name";
  title.endpos = true;
  helper.clear();
  schema.set(helper.collection());
  constexpr int32_t rows = 6 * DocsEnumMeta::L1_DOCS;
  std::vector<Doc> docs;
  for (int32_t row = 0; row < rows; ++row) {
    auto last = std::format("m{}", row % 400);
    auto text = row % 5000 == 4000 ? std::format("{} the old x {}", last, last) : std::format("the green {} x x x x", last);
    docs.push_back(flatdoc("id", std::to_string(row), "title_name", std::move(text)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto request = R"({"query":{"instant_query":{"q":"the old m","fields":["title_name"],"typos":false}},
      "limit":4,"fields":["id"],"get_scores":true,"max_parallel":-2})";
  TypoQuery::exhaustiveProximityForTests = true;
  auto want = runSelectionList(helper, request);
  ASSERT_OK(want);
  TypoQuery::exhaustiveProximityForTests = false;
  SkipStatsScope stats;
  auto got = runSelectionList(helper, request);
  ASSERT_OK(got);
  ASSERT_EQ(4, got->docList()->row_count);
  expectSameRows(*want->docList(), *got->docList(), "unused");
  EXPECT_GT(SkipStats::proximityUnionPostings, 0);
  EXPECT_LT(SkipStats::proximityUnionPostings, rows);
  helper.clear();
  helper.collection().setSchema(Schema::createDefaultSchema(true));
}

TEST_F(InstantQueryTest, splitRelaxedRankingRecordsCount) {
  helper.clear();
  helper.getIndexWriter()->snapshots.readers.filterCache =
      std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  std::vector<Doc> docs;
  for (int i = 0; i < 96; ++i) {
    std::string title = "other";
    if (i % 2 == 0) title += " alpha";
    if (i % 3 == 0) title += " beta";
    docs.push_back(flatdoc("id", std::to_string(i), "title_name", std::move(title)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  SkipStatsScope stats;
  auto result = runSelectionList(helper, R"({"query":{"instant_query":{"q":"alpha beta ",
      "fields":["title_name"],"typos":false,"spacing":false,"proximity":true,"relax":{"typos_below":128,"missing_below":128,"max_missing":1}}},
      "limit":10,"count_limit":-1,"get_scores":true,"fields":["id"],"max_parallel":-2})");
  ASSERT_OK(result);
  auto* root = static_cast<RootOp::Calc*>(result->rootCalc.get());
  const auto& top = static_cast<const TopDocsReq&>(*root->getOp().subOps.at("q"));
  ASSERT_TRUE(top.splitPositionalRanking);
  ASSERT_TRUE(top.wholeMembershipPlan.hasCacheUse());
  EXPECT_GT(selectionStep(*result), 0);
  EXPECT_EQ(result->docList()->found, 64);
  EXPECT_EQ(result->docList()->found_complete, 16);
  EXPECT_GT(SkipStats::canonicalCountFactsRecorded, 0);
}

TEST_F(InstantQueryTest, incompleteTallyOmitsZeroCompleteCount) {
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < 384; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_name", "alpha", "views_i", i % 17));
  }
  docs.push_back(flatdoc("id", "complete", "title_name", "alpha beta", "views_i", 30));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto run = [&](int limit) {
    return runSelectionList(helper, std::format(R"({{"query":{{"instant_query":{{
      "q":"alpha beta ","fields":["title_name"],"typos":false,
      "relax":{{"typos_below":1000,"missing_below":1000,"max_missing":1}},"popularity":{{"field":"views_i","reference":20}}
    }}}},"limit":10,"count_limit":{},"fields":["id"],"max_parallel":-2}})", limit));
  };
  auto bounded = run(23);
  ASSERT_OK(bounded);
  EXPECT_TRUE(bounded->docList()->found_gte);
  EXPECT_FALSE(bounded->docList()->found_complete.has_value());
  auto exact = run(-1);
  ASSERT_OK(exact);
  EXPECT_EQ(exact->docList()->found_complete, 1);
  ASSERT_TRUE(helper.deleteById("complete", UpdateMessage::COMMIT).success);
  auto none = run(-1);
  ASSERT_OK(none);
  EXPECT_EQ(none->docList()->found_complete, 0);
}

TEST_F(InstantQueryTest, rescoredWindowsMatchPull) {
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  const std::array titles{"alpha beta", "alpha beta", "alpha blue", "alpha",
                          "beta alpha", "webcam", "web cam", "other"};
  for (int segment = 0; segment < 5; ++segment) {
    std::vector<Doc> docs;
    int size = segment == 4 ? 3 : 389;
    for (int i = 0; i < size; ++i) {
      double value = std::array{0.0, 1.0, (double)std::nextafter(1.0f, 2.0f), 1e30}[i % 4];
      Doc doc = flatdoc("id", std::to_string(segment * 400 + i), "title_un", titles[i % titles.size()],
                        "body_un", i % 5 == 0 ? "beta alpha" : "other words",
                        "f_d", value, "group_i", i % 11, "keep_i", i % 3);
      if (i % 13 != 0) doc.push_back({"missing_d", value});
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  struct Case {
    const char* q;
    const char* box;
    const char* request;
    int64_t count;
    bool tallies;
    bool nested = false;
    const char* factor = "f_d";
    bool boosted = false;
  };
  for (const auto& c : std::array{
           Case{"alpha b", R"(,"relax":false,"proximity":false)", "", -1, true},
           Case{"alpha b", R"(,"relax":false,"proximity":true)", "", -1, false},
           Case{"alpha b", R"(,"relax":false,"proximity":false)", R"(,"filter":["keep_i:1"])", 23, true},
           Case{"alpha beta ", R"(,"operator":"or","relax":false,"proximity":true)", "", -1, false},
           Case{"alpha beta ", R"(,"relax":{"typos_below":4000,"missing_below":4000,"max_missing":1},"proximity":true)",
                R"(,"filter":["keep_i:1"],"ops":{"group":{"field_facet":{"field":"group_i"}}})", -1, false},
           Case{"alpha beta ", R"(,"relax":{"typos_below":4000,"missing_below":4000,"max_missing":1},"proximity":true)", "", 23, true},
           Case{"alpha beta ", R"(,"relax":{"typos_below":4000,"missing_below":4000,"max_missing":1},"proximity":true)",
                R"(,"filter":["keep_i:1"])", 23, true, false, "f_d", true},
           Case{"web cam ", R"(,"relax":false,"proximity":true)", "", -1, false},
           Case{"alpha b", R"(,"relax":false,"proximity":true)", "", -1, false, true},
           Case{"alpha b", R"(,"relax":false,"proximity":false)", R"(,"collapse":"group_i")", -1, false},
           Case{"alpha b", R"(,"relax":false,"proximity":true)", R"(,"min_score":0.5)", -1, false},
           Case{"alpha b", R"(,"relax":false,"proximity":true)",
                R"(,"filter":["keep_i:1"],"ops":{"group":{"field_facet":{"field":"group_i"}}})",
                -1, false, false, "-0.0"},
           Case{"alpha b", R"(,"relax":false,"proximity":true)", "", 0, false, false, "(f_d / 7)"},
           Case{"alpha b", R"(,"relax":false,"proximity":false)", "", 0, false}}) {
    SCOPED_TRACE(std::format("{} {} {} {} nested={}", c.q, c.box, c.request, c.count, c.nested));
    auto request = [&](std::string_view factor, bool pull, bool parallel, std::optional<int64_t> count = {}) {
      auto req = localReq(helper.getSearchEngine());
      auto box = std::format(R"({{"instant_query":{{"q":"{}","fields":["title_un","body_un"]{}}}}})", c.q, c.box);
      auto query = box;
      if (!factor.empty()) {
        query = std::format(R"({{"rescore":{{"query":{},"expr":"score * {}{}"}}}})", box, factor, pull ? " + 0" : "");
      }
      if (c.nested) query = std::format(R"({{"rescore":{{"query":{},"expr":"score * 2"}}}})", query);
      if (c.boosted) query = std::format(R"({{"boost":{{"query":{},"boost":2}}}})", query);
      auto body = std::format(R"({{"query":{},"get_scores":true,"fields":["id"],"limit":10,"count_limit":{}{}}})",
                              query, count.value_or(c.count), c.request);
      parseQueryRequest(body, req->rawRequest(), req->mr);
      req->collection("main").execute(parallel);
      return req;
    };
    auto want = [&] {
      SearchOverridesGuard guard(TypoQuery::exhaustiveProximityForTests);
      TypoQuery::exhaustiveProximityForTests = true;
      return request(c.factor, c.factor != std::string_view("-0.0"), false);
    }();
    auto got = request(c.factor, false, true);
    ASSERT_TRUE(want->ok()) << want->errorMsg();
    ASSERT_TRUE(got->ok()) << got->errorMsg();
    const auto& a = *want->docList();
    const auto& b = *got->docList();
    if (c.count > 0 && c.request == std::string_view{}) {
      auto plain = request({}, false, false);
      ASSERT_OK(plain);
      EXPECT_TRUE(b.found_gte);
      EXPECT_EQ(plain->docList()->found, b.found);
      EXPECT_EQ(plain->docList()->found_gte, b.found_gte);
      EXPECT_EQ(plain->docList()->found_complete, b.found_complete);
    }
    if (c.count > 0 && (a.found_gte || b.found_gte)) {
      auto exact = request(c.factor, true, false, -1);
      ASSERT_OK(exact);
      const auto& total = *exact->docList();
      for (const auto* list : {&a, &b}) {
        ASSERT_TRUE(list->found.has_value());
        if (list->found_gte) {
          EXPECT_LE(c.count, *list->found);
          EXPECT_LE(list->found, total.found);
          EXPECT_LE(list->found_complete, total.found_complete);
          EXPECT_LE(list->found_complete, list->found);
        } else {
          EXPECT_EQ(total.found, list->found);
          EXPECT_EQ(total.found_complete, list->found_complete);
        }
      }
    } else {
      expectSameCounts(a, b);
    }
    expectSameRows(a, b, "group");
    if (c.tallies) {
      SkipStatsScope stats;
      auto serial = request(c.factor, false, false);
      ASSERT_TRUE(serial->ok()) << serial->errorMsg();
      EXPECT_GT(SkipStats::rescoreWindowDocs, 0);
      auto* root = static_cast<RootOp::Calc*>(serial->rootCalc.get());
      EXPECT_TRUE(static_cast<const TopDocsReq&>(*root->getOp().subOps.at("q")).tallies);
    }
    if (c.request == std::string_view{} && c.count == -1) {
      for (std::string_view invalid : {"missing_d", "(f_d * 1e100)"}) {
        auto exact = request(invalid, true, false);
        auto windowed = request(invalid, false, false);
        ASSERT_FALSE(exact->ok());
        ASSERT_FALSE(windowed->ok());
        EXPECT_EQ(exact->errorMsg(), windowed->errorMsg());
      }
    }
  }
}

TEST_F(InstantQueryTest, relaxWithSelections) {
  std::mt19937 rng(41239);
  auto box = [](std::string_view q, std::string_view relax, std::string_view op = "and") {
    return std::format(R"({{"instant_query":{{"q":"{}","fields":["title_un"],"prefix":false,
        "typos":false,"relax":{},"operator":"{}"}}}})", q, relax, op);
  };
  const std::array fixed = {box("studio red headphones", "false"),
      std::format(R"({{"boolean":{{"optional":[{},{},{}]}}}})",
          box("studio red", "false"), box("studio headphones", "false"), box("red headphones", "false")),
      box("studio red headphones", "false", "or")};
  std::array<int, 3> steps{};
  for (int batch = 0; batch < 3; ++batch) {
    std::vector<Doc> docs;
    for (int i = 0; i < 36; ++i) {
      docs.push_back(flatdoc("id", std::to_string(batch * 36 + i),
          "title_un", std::array{"studio red headphones", "studio red", "red headphones",
                                 "studio headphones", "studio", "red", "headphones"}[rng() % 7],
          "in_i", (int)(rng() % 3), "brand_i", (int)(rng() % 4), "color_i", (int)(rng() % 4),
          "group_i", (int)(rng() % 8)));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
    for (int trial = 0; trial < 30; ++trial) {
      const int below = 1 + (int)(rng() % 25);
      const int tenant = (int)(rng() % 3);
      const int brand = (int)(rng() % 5);
      const int color = (int)(rng() % 5);
      const int64_t countLimit = std::array<int64_t, 4>{-1, 0, 1, -2}[rng() % 4];
      const int limit = rng() % 2 ? 0 : 3;
      const bool routed = rng() % 3 == 0;
      const bool all = rng() % 2;
      std::string grouping = std::array<std::string, 3>{"", R"(,"collapse":"group_i")",
          R"(,"diversify":{"field":"group_i","max_per_key":2})"}[rng() % 3];
      auto request = [&](std::string_view query, bool selected, int size, int64_t count) {
        std::string filter = routed && selected
            ? std::format(R"(,{{"query":"brand_i:{}","except_ops":["brand"],"selection":true}})", brand) : "";
        std::string brandSelection = !routed && selected ? std::format(R"(,"selected":[{}])", brand) : "";
        std::string colorSelection = selected && trial % 3 ? std::format(R"(,"selected":[{}])", color) : "";
        return runSelectionList(helper, std::format(R"({{"query":{},"filter":["in_i:{}"{}],
            "sort":"group_i desc","limit":{},"count_limit":{}{},"ops":{{
              "brand":{{"field_facet":{{"field":"brand_i"{},"selection_mode":"{}"}}}},
              "color":{{"field_facet":{{"field":"color_i"{}}}}}
            }}}})", query, tenant, filter, size, count, grouping, brandSelection,
            all && !brandSelection.empty() ? "all" : "any", colorSelection));
      };
      int expected = 0;
      std::optional<LocalReqHandle> shown;
      for (; expected < 3; ++expected) {
        shown.emplace(request(fixed[(size_t)expected], true, limit, -1));
        auto base = request(fixed[(size_t)expected], false, 0, -1);
        ASSERT_TRUE((*shown)->ok() && base->ok());
        if (expected == 2 || ((*shown)->getMatchCount() > 0 && base->getMatchCount() >= below)) break;
      }
      auto actual = request(box("studio red headphones", std::format(R"({{"typos_below":0,"missing_below":{}}})", below)),
                            true, limit, countLimit);
      ASSERT_TRUE(actual->ok());
      SCOPED_TRACE(std::format("batch {}, trial {}, below {}", batch, trial, below));
      EXPECT_EQ(expected, selectionStep(*actual));
      if (countLimit != 0) {
        EXPECT_EQ((*shown)->docList()->found, actual->docList()->found);
      }
      for (auto name : {"brand", "color"}) {
        std::string a, b;
        ASSERT_TRUE(api::write_json(**actual->docList()->ops.find(name), a));
        ASSERT_TRUE(api::write_json(**(*shown)->docList()->ops.find(name), b));
        EXPECT_EQ(b, a) << name;
      }
      steps[(size_t)expected]++;
    }
  }
  for (int n : steps) EXPECT_GT(n, 0);
}

// Documents outside the domain of a list do not decide whether it relaxes.
TEST_F(InstantQueryTest, relaxCountsWithinTheDomain) {
  std::vector<Doc> docs;
  for (int i = 0; i < 48; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "brand_s", "x", "tenant_s", i < 8 ? "t1" : "t2",
                           "title_un", i >= 3 && i < 8 ? "studio" : "studio headphones"));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);
  for (auto mode : {"any", "all"}) {
    auto req = localReq(helper.getSearchEngine());
    auto json = std::format(R"({{"ops":{{"q":{{"domain":{{"filter":["tenant_s:t1"]}},"top_docs":{{
        "query":{{"instant_query":{{"q":"studio headphones","fields":["title_un"],"prefix":false,"typos":false,
            "relax":{{"missing_below":20,"max_missing":1}}}}}},"count_limit":-1,"fields":["id"],
        "ops":{{"brand":{{"field_facet":{{"field":"brand_s","selected":["x"],"selection_mode":"{}"}}}}}}}}}}}}}})", mode);
    ASSERT_TRUE(api::read_json(req->rawRequest(), build::arenaStr(req->mr, json), req->mr)) << json;
    req->collection(helper.collection().getId().name).execute(-2);
    ASSERT_TRUE(req->ok());
    EXPECT_EQ(8, req->getMatchCount("q")) << mode;
  }
}

TEST_F(InstantQueryTest, relaxWithDomainConsumingQuery) {
  SchemaBuilder schema;
  auto& vector = schema.templ("_v");
  vector.type = api::FieldDef::FieldClass::VECTOR;
  vector.column = true;
  vector.metric = api::VectorMetric::L2;
  schema.set(helper.collection());
  helper.indexAll({
      flatdoc("id", "4", "brand_s", "selected", "title_un", "studio headphones", "body_v", std::vector<float>{0.7f, 0.7f}),
      flatdoc("id", "5", "brand_s", "selected", "title_un", "studio headphones", "body_v", std::vector<float>{0.6f, 0.8f}),
      flatdoc("id", "6", "brand_s", "other", "title_un", "studio speaker", "body_v", std::vector<float>{1, 0}),
      flatdoc("id", "7", "brand_s", "other", "title_un", "studio speaker", "body_v", std::vector<float>{0.99f, 0.01f})},
      UpdateMessage::COMMIT);
  for (auto [mode, brand, prepares, reason] : {
           std::tuple{"any", "selected", 4, "too few without selections"},
           std::tuple{"all", "selected", 3, "too few without selections"},
           std::tuple{"all", "other", 2, "none with selections"}}) {
    int64_t prepared = KnnQuery::prepareCallsForTests.load();
    auto req = runSelectionList(helper, std::format(R"({{"profile":true,"query":{{"boolean":{{"required":[
        {{"instant_query":{{"q":"studio headphones","fields":["title_un"],"prefix":false,
            "typos":false,"relax":{{"typos_below":1,"missing_below":1}}}}}},
        {{"knn":{{"field":"body_v","query":[1,0],"k":2,"exact":true}}}}
      ]}}}},"min_score":0.01,"count_limit":-1,"fields":["id"],
      "ops":{{"brand":{{"field_facet":{{"field":"brand_s","selected":["{}"],"selection_mode":"{}"}}}}}}}})", brand, mode));
    ASSERT_TRUE(req->ok());
    EXPECT_EQ(1, selectionStep(*req)) << mode;
    EXPECT_EQ(2, req->getMatchCount());
    EXPECT_EQ(prepares, KnnQuery::prepareCallsForTests.load() - prepared) << mode;
    ASSERT_TRUE(req->responses.back()->proto.profile.has_value());
    for (const auto& doc : req->getDocs()) {
      const auto& id = std::get<std::string>(*find(doc, "id"));
      EXPECT_EQ(brand == std::string_view("selected"), id == "4" || id == "5");
    }
    bool explained = false;
    for (const auto& op : req->responses.back()->proto.profile->ops)
      for (const auto& piece : op.pieces)
        for (auto detail : piece.details) explained |= detail.contains(reason);
    EXPECT_TRUE(explained);
  }
}

// With a free core the small segments go first, by their living documents. Nothing is ever
// published here, so all run on this thread.
TEST_F(InstantQueryTest, smallSegmentsFirst) {
  FanoutGrainGuard grain(10'000'000'000);
  SearchOverridesGuard guard(TopDocsReq::visitsForTests);
  std::vector<int32_t> visits;
  TopDocsReq::visitsForTests = &visits;
  helper.clear();
  helper.getIndexWriter()->setAutomaticMerges(false);
  auto visited = [&](std::string_view box = {}, std::string_view list = {}, LoadTopology cores = {4, 8}) {
    LoadRegistry registry(cores);
    LoadRegistry::Registration owner(registry);
    FanoutLoadGuard load(&owner);
    visits.clear();
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"bla","fields":["title_un"]{}}}}},"limit":3{}}})", box, list),
                      req->rawRequest(), req->mr);
    req->collection("main").execute(0);
    EXPECT_OK(req);
    return visits;
  };
  using Visits = std::vector<int32_t>;
  // Documents of each segment, and those that stay.
  constexpr std::pair<int, int> sizes[] = {{30, 28}, {50, 5}, {10, 9}, {40, 30}, {20, 15}};
  std::vector<std::string> gone;
  for (size_t s = 0; s < std::size(sizes); s++) {
    if (s == 3) { EXPECT_EQ((Visits{0, 1, 2}), visited()); }  // too few
    std::vector<Doc> docs;
    for (int i = 0; i < sizes[s].first; i++) {
      docs.push_back(flatdoc("id", std::format("{}-{}", s, i), "title_un", "blade", "views_i", i + 1, "cat_s", "in"));
      if (i >= sizes[s].second) gone.push_back(std::format("{}-{}", s, i));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  constexpr auto popularity = R"(,"popularity":{"field":"views_i","reference":20})";
  constexpr auto filter = R"(,"filter":["cat_s:in"])", counted = R"(,"filter":["cat_s:in"],"count_limit":-1)";
  EXPECT_EQ((Visits{2, 4, 0, 3, 1}), visited());
  EXPECT_EQ((Visits{0, 1, 2, 3, 4}), visited({}, {}, {1, 2}));  // just the other thread of the core is free
  EXPECT_EQ((Visits{2, 4, 0, 3, 1}), visited(popularity));
  EXPECT_EQ((Visits{2, 4, 0, 3, 1}), visited({}, filter));
  EXPECT_EQ((Visits{0, 1, 2, 3, 4}), visited(popularity, filter));  // a floor skips by the zones of the column
  EXPECT_EQ((Visits{2, 4, 0, 3, 1}), visited(popularity, counted));  // but not where all are counted
  ASSERT_TRUE(helper.deleteByIds(gone, UpdateMessage::COMMIT).success);
  EXPECT_EQ((Visits{1, 2, 4, 0, 3}), visited());
}
