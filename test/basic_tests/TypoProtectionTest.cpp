// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <limits>
#include <random>

#include <uni_algo/conv.h>

#include "luxir/query/DigitEdits.h"
#include "luxir/reader/SimilarPattern.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"

namespace luxir::test {
namespace {

constexpr std::u32string_view DIGITS = U"01\u0661\uff11";
constexpr std::u32string_view ALPHABET = U"abc01\u0661\uff11";

int distance(std::u32string_view typed, std::u32string_view term, bool beginning, bool swaps,
             bool protectDigits) {
  // Enumerate the unbanded edit graph. An edge either matches, edits one
  // unit, or takes two units in the opposite order.
  auto editable = [&](char32_t c) { return !protectDigits || !DIGITS.contains(c); };
  constexpr int unreachable = std::numeric_limits<int>::max() / 2;
  std::vector<std::vector<int>> cost(typed.size() + 1, std::vector<int>(term.size() + 1, unreachable));
  cost[0][0] = 0;
  for (size_t i = 0; i <= typed.size(); ++i) {
    for (size_t j = 0; j <= term.size(); ++j) {
      auto offer = [&](size_t a, size_t b, int edit) {
        cost[a][b] = std::min(cost[a][b], cost[i][j] + edit);
      };
      if (i < typed.size() && editable(typed[i])) offer(i + 1, j, 1);
      if (j < term.size() && editable(term[j])) offer(i, j + 1, 1);
      if (i == typed.size() || j == term.size()) continue;
      if (typed[i] == term[j]) offer(i + 1, j + 1, 0);
      else if (editable(typed[i]) && editable(term[j])) offer(i + 1, j + 1, 1);
      if (swaps && i + 1 < typed.size() && j + 1 < term.size() && typed[i] == term[j + 1]
          && typed[i + 1] == term[j] && editable(typed[i]) && editable(typed[i + 1])) {
        offer(i + 2, j + 2, 1);
      }
    }
  }
  return beginning ? std::ranges::min(cost.back()) : cost.back().back();
}

TEST(DigitEditsTest, editOracle) {
  std::mt19937 random((uint32_t)LuxirTest::rng_seed);
  auto unit = [&] { return ALPHABET[random() % ALPHABET.size()]; };
  for (int n = 0; n < 2500; ++n) {
    std::u32string typed;
    for (size_t k = random() % 13; k > 0; --k) typed += unit();
    std::u32string term = typed;
    for (size_t k = random() % 5; k > 0; --k) {
      size_t at = random() % (term.size() + 1);
      if (at == term.size()) term += unit();
      else switch (random() % 4) {
        case 0: term.erase(at, 1); break;
        case 1: term.insert(at, 1, unit()); break;
        case 2: term[at] = unit(); break;
        case 3: if (at + 1 < term.size()) std::swap(term[at], term[at + 1]); break;
      }
    }
    auto from = una::utf32to8(typed), to = una::utf32to8(term);
    SCOPED_TRACE(from + " -> " + to);
    bool hasDigit = typed.find_first_of(DIGITS) != typed.npos;
    EXPECT_EQ(hasDigit, hasDecimalDigit(from));
    for (int limit : {1, 2}) {
      for (bool beginning : {false, true}) {
        for (bool swaps : {false, true}) {
          SimilarPattern pattern(from, limit, beginning, swaps);
          int legal = distance(typed, term, beginning, swaps, true);
          EXPECT_EQ(legal <= limit ? std::optional(legal) : std::nullopt, digitPreservingEdits(pattern, to));
          int ordinary = distance(typed, term, beginning, swaps, false);
          auto digitWords = hasDecimalDigit(from) ? std::optional<int>{} : pattern.edits(to);
          EXPECT_EQ(!hasDigit && ordinary <= limit ? std::optional(ordinary) : std::nullopt, digitWords);
        }
      }
    }
  }
}

class TypoProtectionTest : public LuxirTest {
protected:
  CollectionHelper helper{"typo_protection"};

  void init(std::vector<Doc> docs) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef schema;
    ASSERT_TRUE(api::read_json(schema, R"({"fields":{
      "title":{"type":"text","analyzer":"standard"},
      "raw":{"type":"text","analyzer":"whitespace"}}})", arena));
    helper.collection().updateSchema(schema, api::SchemaRequest_::Mode::SET);
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  auto request(std::string_view type, std::string_view text, std::string_view typos,
               std::string_view extra, std::string_view field) {
    auto req = localReq(helper.getSearchEngine());
    auto json = std::format(R"({{"query":{{"{}":{{"q":"{}","fields":["{}"],"operator":"and","typos":{}{}}}}},"fields":["id"],"limit":200}})",
                            type, text, field, typos, extra);
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(helper.collection().getId().name).execute(-2);
    return req;
  }

  std::vector<std::string> hits(std::string_view type, std::string_view text, std::string_view typos,
                               std::string_view extra = {}, std::string_view field = "title") {
    auto req = request(type, text, typos, extra, field);
    EXPECT_OK(req);
    auto* result = req->docList();
    if (!result || !result->row_count) return {};
    auto& ids = std::get<api::ColStr>(result->columns.at("id").kind).v;
    std::vector<std::string> sorted(ids.begin(), ids.end());
    std::ranges::sort(sorted);
    return sorted;
  }
};

TEST_F(TypoProtectionTest, finishedWordsInBothQueries) {
  init({flatdoc("id", "card", "title", "rtx3080"), flatdoc("id", "year", "title", "1984"),
        flatdoc("id", "arabic", "title", "id\u0661"), flatdoc("id", "swap", "title", "q1a")});
  const std::vector<std::string> card{"card"}, year{"year"}, arabic{"arabic"}, swapped{"swap"};
  constexpr auto digits = R"({"lengths":[1],"no_edits":"digits"})";
  constexpr auto digitWords = R"({"lengths":[1],"no_edits":"digit_words"})";
  for (auto type : {"simple_query", "instant_query"}) {
    SCOPED_TRACE(type);
    std::string_view extra = type == std::string_view("instant_query") ? R"(,"prefix":false,"relax":false)" : "";
    EXPECT_EQ(card, hits(type, "rtx308x", "[1]", extra));
    EXPECT_TRUE(hits(type, "rtx308x", digits, extra).empty());
    EXPECT_EQ(card, hits(type, "rxt3080", digits, extra));
    EXPECT_TRUE(hits(type, "rxt3080", digitWords, extra).empty());
    EXPECT_EQ(year, hits(type, "1985", "[1]", extra));
    EXPECT_TRUE(hits(type, "1985", digits, extra).empty());
    EXPECT_TRUE(hits(type, "198", digits, extra).empty());
    EXPECT_TRUE(hits(type, "19840", digits, extra).empty());
    EXPECT_EQ(arabic, hits(type, "id\u0662", "[1]", extra));
    EXPECT_TRUE(hits(type, "id\u0662", digits, extra).empty());
    EXPECT_TRUE(hits(type, "di\u0661", digitWords, extra).empty());
    EXPECT_TRUE(hits(type, "qa1", digits, extra).empty());
    EXPECT_EQ(swapped, hits(type, "qa1", R"({"lengths":[1,1],"no_edits":"digits"})", extra));
    auto invalid = request(type, "", R"({"no_edits":"unknown"})", extra, "title");
    EXPECT_FALSE(invalid->ok());
    EXPECT_NE(std::string::npos, invalid->errorMsg().find("no_edits"));
  }
}

TEST_F(TypoProtectionTest, firstLetterAndDigitsCanBothBeProtected) {
  init({flatdoc("id", "blade", "title", "blade"), flatdoc("id", "number", "title", "blade2"),
        flatdoc("id", "beginning", "title", "bladerunner")});
  constexpr auto fixed = R"(,"relax":false)";
  constexpr auto protectedEdits = R"({"lengths":[1],"no_edits":["digits","first_letter"]})";
  for (auto q : {"lade", "xlade", "ablade", "lbade", "blade3"}) {
    SCOPED_TRACE(q);
    EXPECT_FALSE(hits("simple_query", q, "[1]").empty());
    EXPECT_TRUE(hits("simple_query", q, protectedEdits).empty());
  }
  EXPECT_EQ((std::vector<std::string>{"blade"}), hits("simple_query", "blaxe", protectedEdits));
  EXPECT_TRUE(hits("instant_query", "lbade", protectedEdits, fixed).empty());
  EXPECT_FALSE(hits("instant_query", "bla", protectedEdits, fixed).empty());
}

TEST_F(TypoProtectionTest, listsFollowAnalysisAndMissingWords) {
  init({flatdoc("id", "lower", "title", "nuke shoe"), flatdoc("id", "case", "raw", "nuke shoe"),
        flatdoc("id", "joined", "title", "wifi")});
  constexpr auto listed = R"({"lengths":[1],"no_edit_words":["Nike","Wi","FI"]})";
  constexpr auto fixed = R"(,"prefix":false,"relax":false)";
  const std::vector<std::string> lower{"lower"}, raw{"case"}, joined{"joined"};
  EXPECT_EQ(lower, hits("simple_query", "nike shoe", "[1]"));
  EXPECT_TRUE(hits("simple_query", "nike shoe", listed).empty());
  EXPECT_EQ(raw, hits("simple_query", "nike shoe", listed, "", "raw"));
  EXPECT_TRUE(hits("instant_query", "nike shoe", listed, fixed).empty());
  EXPECT_EQ(lower, hits("instant_query", "nike shoe", listed, R"(,"prefix":false)"));
  EXPECT_EQ(joined, hits("simple_query", "wi fi", listed));
  EXPECT_EQ(joined, hits("instant_query", "wi fi", listed, fixed));
}

TEST_F(TypoProtectionTest, caretLeavesExactCompletionsAvailable) {
  init({flatdoc("id", "card", "title", "rtx3080"), flatdoc("id", "brand", "title", "nikes"),
        flatdoc("id", "numbered", "title", "sku1")});
  constexpr auto digits = R"({"lengths":[1],"no_edits":"digits"})";
  constexpr auto digitWords = R"({"lengths":[1],"no_edits":"digit_words"})";
  constexpr auto listed = R"({"lengths":[1],"no_edit_words":["Nike"]})";
  constexpr auto fixed = R"(,"relax":false)";
  const std::vector<std::string> card{"card"}, brand{"brand"}, numbered{"numbered"};
  EXPECT_EQ(card, hits("instant_query", "rxt308", digits, fixed));
  EXPECT_TRUE(hits("instant_query", "rxt308", digitWords, fixed).empty());
  EXPECT_TRUE(hits("instant_query", "rtx309", digits, fixed).empty());
  EXPECT_EQ(card, hits("instant_query", "rtx308", digitWords, fixed));
  EXPECT_EQ(brand, hits("instant_query", "nike", listed, fixed));
  EXPECT_EQ(numbered, hits("instant_query", "sku", digits, fixed));
  EXPECT_EQ(numbered, hits("instant_query", "skux", digits, fixed));
}

TEST_F(TypoProtectionTest, filtersBeforeKeepingCorrections) {
  constexpr std::string_view typed = "abcdefgh";
  std::vector<Doc> docs{flatdoc("id", "valid", "title", "abcxefgh")};
  // Keep the last letter so a distractor cannot be a legal completion of a
  // beginning whose last typed letter was deleted.
  for (size_t i = 0; i + 1 < typed.size(); ++i) {
    for (char digit = '0'; digit <= '9'; ++digit) {
      std::string candidate(typed);
      candidate[i] = digit;
      for (int j = 0; j < 2; ++j) {
        docs.push_back(flatdoc("id", std::to_string(docs.size()), "title", candidate));
      }
    }
  }
  init(std::move(docs));
  const std::vector<std::string> valid{"valid"};
  EXPECT_EQ(valid, hits("simple_query", typed, R"({"lengths":[1],"no_edits":"digits"})"));
  EXPECT_EQ(valid, hits("instant_query", typed, R"({"lengths":[1],"no_edits":"digits"})", R"(,"relax":false)"));
}

} // namespace
} // namespace luxir::test
