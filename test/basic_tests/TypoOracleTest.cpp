// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <fstream>
#include <print>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <initializer_list>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "test/CollectionHelper.h"
#include "test/LuxirTest.h"
#include "test/TypoOracle.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Oracle = TypoOracle;
using Reading = Oracle::Reading;
using Kind = Oracle::Kind;

// Words between spaces, "_" being a removed word.
Oracle::Value value(std::string_view text) {
  Oracle::Value out;
  int32_t position = 0;
  for (size_t at = 0; at < text.size(); position++) {
    size_t end = std::min(text.find(' ', at), text.size());
    if (text.substr(at, end - at) != "_") out.push_back({std::string(text.substr(at, end - at)), position});
    at = end + 1;
  }
  return out;
}

Oracle::Document doc(std::initializer_list<std::string_view> titles,
                     std::initializer_list<std::string_view> bodies = {}) {
  Oracle::Document d;
  for (auto t : titles) d.fields["title"].push_back(value(t));
  for (auto b : bodies) d.fields["body"].push_back(value(b));
  return d;
}

// Words of the query between spaces and hyphens; "*" ends an unfinished word.
// k1 = 0 makes a word's score its idf, whatever its tf and the field's length.
Oracle::Query query(std::string_view text, float k1 = 0.0f) {
  Oracle::Query q;
  std::string spaces(text);
  std::ranges::replace(spaces, '-', ' ');
  size_t end = 0;
  for (auto& token : value(spaces)) {
    end = text.find(token.text, end) + token.text.size();
    bool unfinished = token.text.ends_with('*');
    if (unfinished) token.text.pop_back();
    auto next = end < text.size() && text[end] == '-' ? Oracle::Link::HYPHEN : Oracle::Link::SPACE;
    q.places.push_back({std::move(token.text), token.position, next, false, unfinished});
  }
  q.fields.push_back({.name = "title", .bm25 = {k1, 0.75f}});
  return q;
}

float idf(int64_t docFreq, int64_t docs) {
  return (float)std::log1p(((double)(docs - docFreq) + 0.5) / ((double)docFreq + 0.5));
}

// The scores of all documents, 0 for one that does not match.
std::vector<float> scores(const std::vector<Oracle::Document>& docs, const Oracle::Query& q,
                          Oracle::Rules rules = {}) {
  std::vector<float> out(docs.size());
  for (const auto& m : Oracle(docs, q, rules).matches()) out[(size_t)m.doc] = m.score;
  return out;
}

using Scores = std::vector<float>;

} // namespace

TEST(TypoOracleTest, distance) {
  EXPECT_EQ(Oracle::distance("color", "colour"), 1);
  EXPECT_EQ(Oracle::distance("teh", "the"), 1);
  EXPECT_EQ(Oracle::distance("ca", "abc"), 3);  // no edit inside a swap
  EXPECT_EQ(Oracle::distance("caf\u00e9", "cafe"), 1);
  EXPECT_EQ(Oracle::distance("", "ab"), 2);
  EXPECT_EQ(Oracle::beginningDistance("iphonx", "iphones"), 1);
  EXPECT_EQ(Oracle::beginningDistance("iphonx", "iphon"), 2);  // only lacks the last letter
  EXPECT_EQ(Oracle::beginningDistance("ab", "xyz"), 2);
}

TEST(TypoOracleTest, movedSpaces) {
  std::vector docs{doc({"tshirt"}), doc({"t shirt"}), doc({"shirt"})};
  float join = idf(1, 3);
  float words = idf(1, 3) + idf(2, 3);
  EXPECT_EQ(scores(docs, query("t shirt")), (Scores{0.5f * join, words, 0}));
  EXPECT_EQ(scores(docs, query("t-shirt")), (Scores{join, words, 0}));
  // "shrt" is replaced, for free while it is nowhere, but a join is not corrected.
  EXPECT_EQ(scores(docs, query("t-shrt")), (Scores{0, words, 0}));
  std::vector many(10, doc({"t shirt"}));
  many.push_back(doc({"shrt"}));
  EXPECT_EQ(scores(many, query("t-shrt"))[0], 0.2f * (2 * idf(10, 11)));
  // The pair is one word with its own frequency.
  EXPECT_EQ(scores(docs, query("tshirt")), (Scores{join, 0.5f * idf(1, 3), 0.2f * idf(2, 3)}));

  // A place belongs to one part.
  EXPECT_EQ(scores({doc({"newyork yorktimes"})}, query("new york times")), (Scores{0}));
  // Both words may find their halves in one document.
  EXPECT_EQ(scores({doc({"new york times"})}, query("newyork yorktimes")), (Scores{2 * idf(1, 1)}));
  // With a mark between the two it is as good.
  EXPECT_EQ(scores({doc({"wi-fi"}), doc({"wifu"})}, query("wi fi")), (Scores{0.5f * idf(1, 2), 0}));
  EXPECT_EQ(scores({doc({"wi-fi"})}, query("wi-fi")), (Scores{idf(1, 1)}));
  // Nothing joins across a removed word.
  EXPECT_EQ(scores({doc({"webcam"})}, query("web _ cam")), (Scores{0}));
}

TEST(TypoOracleTest, freeReplacements) {
  // A space change costs half even beside a free correction.
  std::vector docs{doc({"webcam color"}), doc({"web cam color"}), doc({"web cam"})};
  float web = idf(2, 3);
  float color = idf(2, 3);
  float webcam = idf(1, 3);
  EXPECT_EQ(scores(docs, query("web cam colur")), (Scores{0.5f * (webcam + color), web + web + color, 0}));
  // A deleted body does not make the typo present.
  auto q = query("web cam colur");
  q.fields.push_back({.name = "body", .bm25 = {0.0f, 0.75f}});
  docs.push_back(doc({}, {"colur"}));
  docs.back().deleted = true;
  EXPECT_EQ(scores(docs, q), (Scores{0.5f * (webcam + color), web + web + color, 0, 0}));

  // This split ties the one-edit correction and occurs more than ten times as often as chance.
  docs = {doc({"ice cream"}), doc({"icecreams"}), doc({"icecreamsx"})};
  EXPECT_EQ(scores(docs, query("icecream")),
            (Scores{idf(1, 3), idf(1, 3), 0.25f * idf(1, 3)}));
  docs[0] = doc({"ice"});
  EXPECT_EQ(scores(docs, query("icecream")), (Scores{0, idf(1, 3), 0.25f * idf(1, 3)}));
  // A marked form and a correction each get their own price.
  EXPECT_EQ(scores({doc({"wi-fi"}), doc({"wifis"})}, query("wifi")), (Scores{idf(1, 2), idf(1, 2)}));
  EXPECT_EQ(scores({doc({"wi-fi"}), doc({"wi-fi"}), doc({"wifis"})}, query("wifi")),
            (Scores{idf(2, 3), idf(2, 3), idf(1, 3)}));
  EXPECT_EQ(scores({doc({"childrens"})}, query("children's")), (Scores{idf(1, 1)}));
  // So may a point, but not between digits: 3.5 is not 35.
  EXPECT_EQ(scores({doc({"c.e"}), doc({"ce"})}, query("ce")), (Scores{0.5f * idf(1, 2), idf(1, 2)}));
  EXPECT_EQ(scores({doc({"node.js"}), doc({"3.5"})}, query("node js")), (Scores{0.5f * idf(1, 2), 0}));
  EXPECT_EQ(scores({doc({"3.5"})}, query("35")), (Scores{0}));
  EXPECT_EQ(scores({doc({"3.5"})}, query("3 5")), (Scores{0}));
  EXPECT_EQ(scores({doc({"35"})}, query("3.5")), (Scores{0}));
  // If the word exists, a mark changes nothing for its corrections.
  EXPECT_EQ(scores({doc({"summers"}), doc({"summer"}), doc({"summer's"})}, query("summers")),
            (Scores{idf(1, 3), 0.2f * idf(1, 3), 0.5f * idf(1, 3)}));
}

TEST(TypoOracleTest, corrections) {
  // The corrections share the largest frequency, the word keeps its own.
  std::vector docs{doc({"summer"}), doc({"sumer"}), doc({"sumer"}), doc({"sumner"}), doc({"winter"})};
  EXPECT_EQ(scores(docs, query("summer")), (Scores{idf(1, 5), 0.2f * idf(2, 5), 0.2f * idf(2, 5),
                                                  0.2f * idf(2, 5), 0}));

  // Four letters: ten times the count of the typed word.
  docs.assign(9, doc({"jacket ford"}));
  docs.push_back(doc({"frod"}));
  Oracle nine(docs, query("frod"));
  EXPECT_EQ(nine.matches().size(), 1u);
  docs.push_back(doc({"ford ford"}));
  Oracle ten(docs, query("frod"));
  EXPECT_EQ(ten.matches().size(), 11u);
  ASSERT_NE(ten.word(0).find(Kind::CORRECTION, "ford"), nullptr);
  EXPECT_EQ(ten.word(0).find(Kind::CORRECTION, "ford")->count, 10);
  auto q = query("frod");
  q.lengths = {5, 9};
  EXPECT_EQ(Oracle(docs, q).matches().size(), 1u);
  q.lengths = {4, 9};
  EXPECT_EQ(Oracle(docs, q).matches().size(), 11u);

  // Closest first, then the most frequent, then by bytes; 64 stay.
  docs.clear();
  for (int i = 0; i < 70; i++) docs.push_back(doc({std::format("letter{}{}", (char)('a' + i / 10), i % 10)}));
  docs.push_back(doc({"letterz letterg9"}));
  Oracle cut(docs, query("letterzz"));
  const auto& spellings = cut.word(0).spellings;
  EXPECT_EQ(cut.word(0).candidates, 71);
  ASSERT_EQ(spellings.size(), 65u);  // with the typed word
  EXPECT_EQ(spellings[1].word, "letterz");
  EXPECT_EQ(spellings[2].word, "letterg9");
  EXPECT_EQ(spellings[3].word, "lettera0");
  EXPECT_EQ(spellings[64].word, "letterg1");
}

TEST(TypoOracleTest, splits) {
  // As frequent as the word itself, and the leftmost of equals.
  std::vector docs{doc({"a bcd"}), doc({"ab cd"}), doc({"abcd"})};
  Oracle even(docs, query("abcd"));
  EXPECT_NE(even.word(0).find(Kind::SPLIT, "a"), nullptr);
  EXPECT_EQ(even.word(0).find(Kind::SPLIT, "ab"), nullptr);
  docs.push_back(doc({"ab cd"}));
  EXPECT_NE(Oracle(docs, query("abcd")).word(0).find(Kind::SPLIT, "ab"), nullptr);
  docs.push_back(doc({"abcd"}));
  docs.push_back(doc({"abcd"}));
  EXPECT_EQ(Oracle(docs, query("abcd")).word(0).spellings.size(), 1u);
  // A common word is not split, an absent one always is.
  docs = {doc({"abcd"}), doc({"ab cd"}), doc({"x"})};
  Scores split{idf(1, 3), 0.5f * idf(1, 3), 0};
  EXPECT_EQ(scores(docs, query("abcd"), {.splitCount = 0, .splitShare = 4}), (Scores{idf(1, 3), 0, 0}));
  EXPECT_EQ(scores(docs, query("abcd"), {.splitCount = 0, .splitShare = 3, .commonSplitShare = 1}), split);
  // Nor is a word that is somewhere split into two common ones, unless they stand together far more often.
  EXPECT_EQ(scores(docs, query("abcd"), {.splitCount = 0, .splitShare = 3}), (Scores{idf(1, 3), 0, 0}));
  EXPECT_EQ(scores(docs, query("abcd"), {.splitCount = 0, .splitShare = 3, .commonSplitRatio = 1}), split);
  EXPECT_EQ(scores(docs, query("abcd"), {.splitCount = 1, .splitShare = 4}), split);
  EXPECT_EQ(scores({doc({"ab cd"})}, query("abcd"), {.splitCount = 0}), (Scores{idf(1, 1)}));
  // A mark of the word belongs to neither half, but the point of a number is none.
  EXPECT_EQ(scores({doc({"c e"}), doc({"ce"}), doc({"c x e"})}, query("c.e")),
            (Scores{idf(1, 3), idf(1, 3), 0}));
  EXPECT_EQ(scores({doc({"3 5"})}, query("3.5")), (Scores{0}));
  // The halves stand in one value, side by side.
  EXPECT_EQ(scores({doc({"ab", "cd"}), doc({"cd ab"}), doc({"ab _ cd"})}, query("abcd")), (Scores{0, 0, 0}));
  // Never before a combining mark.
  EXPECT_EQ(scores({doc({"e \u0301a"}), doc({"e\u0301 a"})}, query("e\u0301a")), (Scores{0, idf(1, 2)}));
}

TEST(TypoOracleTest, fields) {
  std::vector docs{doc({"summer"}, {"sumer"}), doc({"x"}, {"y"})};
  auto q = query("summer");
  q.fields[0].weight = 3.0f;
  q.fields.push_back({.name = "body", .bm25 = {0.0f, 0.75f}});
  float title = 3.0f * idf(1, 2);
  float body = idf(1, 2);
  EXPECT_EQ(scores(docs, q), (Scores{title, 0}));
  // The correction in the body adds to the title only where it is allowed.
  q.tie = 1.0f;
  EXPECT_EQ(scores(docs, q), (Scores{title, 0}));
  q.places[0].word = "sumxer";
  EXPECT_EQ(scores(docs, q), (Scores{title + body, 0}));
  q.tie = 0.5f;
  EXPECT_EQ(scores(docs, q), (Scores{0.5f * title + 0.5f * (title + body), 0}));
  // Rounded as (1 - tie) * best + tie * sum, each product on its own.
  docs = {doc({"summer"}, {"summer"}), doc({"x"}, {"y"}), doc({"x"}, {"y"})};
  q.places[0].word = "summer";
  q.tie = 0.3f;
  EXPECT_EQ(scores(docs, q)[0], 3.2367363f);
}

TEST(TypoOracleTest, optionalWords) {
  std::vector docs{doc({"webcam"}), doc({"web shop"}), doc({"webcam shop"}), doc({"webcam web"})};
  auto q = query("web cam shop");
  float web = idf(2, 4);
  float join = 0.5f * idf(3, 4);
  float shop = idf(2, 4);
  // Each part has its own factor.
  q.minMatch = 1;
  EXPECT_EQ(scores(docs, q), (Scores{join, web + shop, join + shop, web}));
  q.minMatch = 2;  // a join covers two
  EXPECT_EQ(scores(docs, q), (Scores{join, web + shop, join + shop, join}));
  // All of them: the same as without a number, the factor is on the document.
  for (int32_t all : {0, 3, 9}) {
    q.minMatch = all;
    EXPECT_EQ(scores(docs, q), (Scores{0, 0, 0.5f * (2 * join + shop), 0}));
  }
  q.closeness = 1.0f;
  EXPECT_EQ(Oracle(docs, q).matches().size(), 1u);
  q.minMatch = 2;  // only the document with a complete path can earn a bonus
  auto optional = scores(docs, q);
  EXPECT_EQ(optional[0], join);
  EXPECT_EQ(optional[1], web + shop);
  EXPECT_GT(optional[2], join + shop);
  EXPECT_EQ(optional[3], join);
  q.closeness = 0.0f;
  q.excluded = {"shop"};
  EXPECT_EQ(scores(docs, q), (Scores{join, 0, 0, join}));

  // Added in typed order, also where that changes the last bit.
  docs = {doc({"a b c"}), doc({"b c"}), doc({"b c"}), doc({"c"}), doc({"x"})};
  float typed = idf(1, 5) + idf(3, 5) + idf(4, 5);
  EXPECT_NE(typed, idf(4, 5) + idf(3, 5) + idf(1, 5));
  q = query("a b c");
  EXPECT_EQ(scores(docs, q)[0], typed);
  q.minMatch = 1;
  EXPECT_EQ(scores(docs, q)[0], typed);

  // The best reading of a part need not be the first one that has it.
  q = query("summer x");
  q.fields[0].weight = 10.0f;
  q.fields.push_back({.name = "body", .bm25 = {0.0f, 0.75f}});
  q.minMatch = 1;
  EXPECT_EQ(scores({doc({"sumer"}, {"summer"})}, q), (Scores{0.2f * (10.0f * idf(1, 1))}));

  // A replacement is free or not as it is with all words.
  q = query("web cam colur");
  q.minMatch = 1;
  docs = {doc({"webcam color"}), doc({"web"})};
  EXPECT_EQ(scores(docs, q)[0], 0.5f * idf(1, 2) + idf(1, 2));
  docs.push_back(doc({"colur"}));
  EXPECT_EQ(scores(docs, q)[0], 0.5f * idf(1, 3) + 0.2f * idf(1, 3));

  // The last word may be unfinished.
  q = query("summer iphonx*");
  q.minMatch = 1;
  EXPECT_EQ(scores({doc({"iphonez"}), doc({"summer"}), doc({"summer iphonez"})}, q),
            (Scores{idf(2, 3), idf(2, 3), idf(2, 3) + idf(2, 3)}));

  // A repeated word counts and scores as often as it was typed.
  q = query("red red blue blue");
  docs = {doc({"red"}), doc({"red blue"})};
  float red = idf(2, 2);
  float blue = idf(1, 2);
  for (int32_t places : {1, 2, 3, 4}) {
    q.minMatch = places;
    EXPECT_EQ(scores(docs, q), (Scores{places <= 2 ? red + red : 0, red + red + blue + blue}));
  }
}

TEST(TypoOracleTest, omissions) {
  std::vector docs{doc({"web cam color"}), doc({"webcam color"}), doc({"webcam"}), doc({"web colour"}), doc({"color"})};
  float web = idf(2, 5), cam = idf(1, 5), color = idf(3, 5);
  float join = 0.5f * idf(2, 5), colour = 0.2f * color;
  float all = web + cam + color, joined = 0.5f * (idf(2, 5) + color);
  auto q = query("web cam color");
  // The factor is on the document if it has all words, else on each place.
  q.omissions = 1;
  EXPECT_EQ(scores(docs, q), (Scores{all, joined, 0.1f * join, 0.1f * (web + colour), 0}));
  // What lacks one place is not scored as if it lacked two.
  q.omissions = 2;
  EXPECT_EQ(scores(docs, q), (Scores{all, joined, 0.1f * join, 0.1f * (web + colour), 0.01f * color}));
  // The words that must be there. A join covers two.
  q.places[2].needed = true;
  EXPECT_EQ(scores(docs, q), (Scores{all, joined, 0, 0.1f * (web + colour), 0.01f * color}));
  q.places[0].needed = true;
  EXPECT_EQ(scores(docs, q), (Scores{all, joined, 0, 0.1f * (web + colour), 0}));
  q.places[1].needed = true;
  EXPECT_EQ(scores(docs, q), (Scores{all, joined, 0, 0, 0}));
  q = query("web cam color");
  q.minMatch = 1;
  q.places[1].needed = true;
  EXPECT_EQ(scores(docs, q), (Scores{all, join + color, join, 0, 0}));

  // A free correction and a spacing change together cover every word.
  docs = {doc({"summers wi fi"}), doc({"wifi"})};
  q = query("sumers wifi");
  q.loosest = Reading::SPACING;
  q.omissions = 1;
  EXPECT_EQ(scores(docs, q), (Scores{idf(1, 2), 0.1f * idf(1, 2)}));
}

TEST(TypoOracleTest, closenessOfShortenedPaths) {
  std::vector docs{doc({"blade runner"}), doc({"blade far away runner"}), doc({"bladerunner"}),
                   doc({"blade theatre"}), doc({"movie"})};
  auto check = [&](std::string_view text, int32_t missing, size_t hit, bool earnsBonus, int64_t everyday = 1000) {
    auto q = query(text);
    q.omissions = missing;
    q.closeness = 1.0f;
    q.lengths = {{99, 99}};
    auto on = scores(docs, q, {.everydayCount = everyday});
    q.missingCloseness = false;
    auto off = scores(docs, q, {.everydayCount = everyday});
    ASSERT_GT(off[hit], 0.0f);
    if (earnsBonus) EXPECT_GT(on[hit], off[hit]);
    else EXPECT_EQ(on[hit], off[hit]);
  };
  check("blade movie runner", 1, 0, true);
  check("movie blade runner", 1, 2, true);
  check("movie blade runner season", 2, 2, true);
  check("blade movie t*", 1, 3, false);
  check("blade runner t*", 1, 0, true);
  check("blade movie", 1, 0, false);
  // Two documents have "runner", three "blade".
  check("blade movie runner", 1, 0, true, 2);
  check("blade movie runner", 1, 0, false, 1);
}

TEST(TypoOracleTest, orderWithOmissions) {
  auto order = [](const std::vector<Oracle::Document>& docs) {
    auto q = query("red shoes");
    q.fields = {{.name = "title", .weight = 10.0f, .bm25 = {0.0f, 0.75f}}, {.name = "body", .weight = 0.1f, .bm25 = {0.0f, 0.75f}}};
    q.omissions = 1;
    std::string out;
    for (const auto& m : Oracle(docs, q).ranked()) {
      out += std::format("{}{} ", m.doc, m.guarded ? " guarded" : m.lacks > 0 ? " lacks one" : "");
    }
    return out;
  };
  // Behind the last document that has all words uncorrected everything goes by score.
  EXPECT_EQ(order({doc({"red"}), doc({}, {"red shoe"}), doc({}, {"red shoes"}), doc({"red shoe"})}),
            "3 2 guarded 0 lacks one 1 ");
  EXPECT_EQ(order({doc({"red"}), doc({}, {"red shoe"}), doc({"shoes"}), doc({"red shoe"})}),
            "3 2 lacks one 0 lacks one 1 ");
  // Corrected words may be worth more to a document that has the typed ones too.
  EXPECT_EQ(order({doc({"red"}), doc({"red shoe"}, {"red shoes"})}), "1 guarded 0 lacks one ");
}

TEST(TypoOracleTest, closeness) {
  std::vector docs{
    doc({"a b"}), doc({"a b x"}), doc({"x a b"}), doc({"a x b"}), doc({"a x x b"}), doc({"b a"}),
    doc({"a x x x b"}), doc({"a x x x x b"}), doc({"a x x x x x x x b"}), doc({"a x x x x x x x x b"}),
    doc({"a", "b"}), doc({"x", "a b"}),
  };
  auto q = query("a b");
  q.closeness = 1.0f;
  float u = idf(12, 12);
  float text = u + u;
  EXPECT_EQ(scores(docs, q), (Scores{text + 1.5f * text, text + 1.25f * text, text + 1.5f * text, text + 0.5f * u,
                                     text + 0.25f * u, text + 0.25f * u, text + 0.25f * u, text + 0.125f * u,
                                     text + 0.125f * u, text, text, text + 1.5f * text}));
  // A removed word is a gap that has to be there.
  q = query("a _ b");
  q.closeness = 0.5f;
  EXPECT_EQ(scores({doc({"a _ b"}), doc({"a b"})}, q),
            (Scores{2 * idf(2, 2) + 0.5f * 1.5f * 2 * idf(2, 2), 2 * idf(2, 2) + 0.5f * 0.5f * idf(2, 2)}));

  // A chain goes one way: x apart forwards, or b before a backwards, not both.
  EXPECT_EQ(scores({doc({"b a c"})}, [] { auto q = query("a b c"); q.closeness = 1.0f; return q; }()),
            (Scores{3 * idf(1, 1) + 0.5f * idf(1, 1)}));

  // One word has only the start and the whole value; a correction never the
  // latter; a half-typed word is not looked for backwards, a whole one is.
  q = query("summer");
  q.closeness = 1.0f;
  u = idf(3, 3);
  EXPECT_EQ(scores({doc({"summer"}), doc({"summer x"}), doc({"x summer"})}, q),
            (Scores{u + 0.5f * u, u + 0.25f * u, u + 0.5f * u}));
  EXPECT_EQ(scores({doc({"sumner"})}, q), (Scores{1.25f * idf(1, 1)}));
  q = query("a b*");
  q.closeness = 1.0f;
  EXPECT_EQ(scores({doc({"bc a"})}, q), (Scores{2 * idf(1, 1)}));
  auto backwards = query("b* a");
  backwards.closeness = 1.0f;
  EXPECT_EQ(scores({doc({"a bc"})}, backwards), (Scores{2 * idf(1, 1)}));
  u = idf(1, 1);
  EXPECT_EQ(scores({doc({"b a"})}, q), (Scores{u + 1.1f * u + 0.25f * u}));

  // Each reading has its own occurrences: the exact words stand far apart.
  docs = {doc({"beautiful x x x x x x x x summer beautigul summer"}), doc({"x"})};
  q = query("beautiful summer");
  q.closeness = 1.0f;
  EXPECT_EQ(scores(docs, q), (Scores{2 * idf(1, 2), 0}));
}

TEST(TypoOracleTest, literalTitleSurvivesTheMoreExpensiveAlias) {
  std::vector docs{doc({"spider man homecoming"}, {"spiderman"}), doc({"spider man", "homecoming"})};
  auto q = query("spider-man homecoming");
  q.closeness = 1.0f;
  q.fields[0].weight = 1.0f / idf(2, 2);
  q.fields.push_back({.name = "body", .weight = 2.1f / idf(1, 1), .bm25 = {0.0f, 0.75f}});
  Oracle reference(docs, q);

  auto alone = reference.ranked(Oracle::Paths::TEXT_WINNERS, false);
  ASSERT_EQ(alone.size(), 2u);
  EXPECT_EQ(alone.front().doc, 1);
  EXPECT_FLOAT_EQ(alone.front().score, 4.0f);
  EXPECT_FLOAT_EQ(alone.back().score, 3.1f);
  EXPECT_EQ(alone.back().completePaths[0], 2);

  auto safe = reference.ranked();
  EXPECT_EQ(safe.front().doc, 0);
  EXPECT_FLOAT_EQ(safe.front().score, 7.5f);
  EXPECT_EQ(safe.front().score, reference.ranked(Oracle::Paths::EXHAUSTIVE).front().score);

  // Across fields there is still a literal hit for each token. No one
  // positional field supplies the entire original path.
  docs[0] = doc({"spider homecoming"}, {"spiderman", "man"});
  EXPECT_EQ(Oracle(docs, q).match(0)->bonus, Oracle(docs, q).match(0, Oracle::Paths::TEXT_WINNERS, false)->bonus);
}

TEST(TypoOracleTest, spacingLaneAlsoPricesFreeCorrections) {
  auto q = query("turn-key installation");
  q.lengths = {{4, 8}};
  q.closeness = 1.0f;
  q.fields[0].weight = 1.5f / idf(2, 3);
  q.fields.push_back({.name = "body", .weight = 0.8f / idf(2, 2), .bm25 = {0.0f, 0.75f}});
  q.popularity = Oracle::Popularity{1.0, 1.0};
  std::vector docs{doc({"turnkey installation"}, {"torn", "key"}),
                   doc({"turnkey", "installation"}, {"torn", "key"}), doc({"keyinstallation"})};
  docs[1].popularity = {std::exp2(3.2 / 3.1 - 1) - 1};
  for (int32_t segment : {0, 1}) {
    docs[2].segment = segment;
    Oracle reference(docs, q);
    auto ranked = reference.ranked();
    ASSERT_EQ(ranked.size(), 2u);
    EXPECT_EQ(ranked.front().doc, 1);
    EXPECT_EQ(ranked.front().parts.front().reading, Reading::TYPED);
    EXPECT_FLOAT_EQ(ranked.front().score, 3.2f);
    EXPECT_FLOAT_EQ(ranked.back().score, 3.1f);
    for (const auto& hit : ranked) {
      EXPECT_EQ(reference.match(hit.doc)->score, hit.score);
    }
    EXPECT_FLOAT_EQ(reference.match(0, Oracle::Paths::EXHAUSTIVE)->score, 6.75f);
  }
}

TEST(TypoOracleTest, optionalPathKeepsMixedTextAndItsDiscountedBonus) {
  auto q = query("harry poter");
  q.closeness = 1.0f;
  q.lengths = {{4, 8}};
  q.minMatch = 1;
  q.excluded = {"other"};
  q.fields[0].weight = 1.0f / idf(3, 4);
  q.popularity = Oracle::Popularity{0.3, 1.0};
  std::vector docs{doc({"dirty harry"}), doc({"harry", "potter"}), doc({"harry potter"}),
                   doc({"other potter poter"})};
  docs[0].popularity = {1.0};
  auto optional = Oracle(docs, q).ranked();
  ASSERT_EQ(optional.size(), 3u);
  EXPECT_EQ(optional.front().doc, 2);
  EXPECT_FLOAT_EQ(optional.front().score, 1.7f);
  EXPECT_FLOAT_EQ(optional[1].score, 1.3f);
  EXPECT_FLOAT_EQ(optional[2].score, 1.2f);
  q.minMatch = 0;
  EXPECT_FLOAT_EQ(Oracle(docs, q).ranked().front().score, 0.9f);
}

TEST(TypoOracleTest, finalRoundingCannotBringBackALosingPrefix) {
  auto q = query("a-b c");
  q.loosest = Reading::TYPED;
  q.closeness = 1.0f;
  q.fields[0].weight = 0.5f / idf(1, 1);
  q.fields.push_back({.name = "body", .weight = std::nextafter(1.0f / idf(1, 1), 4.0f),
                      .bm25 = {0.0f, 0.75f}, .positions = false});
  q.fields.push_back({.name = "last", .weight = 4.0f / idf(1, 1), .bm25 = {0.0f, 0.75f}, .positions = false});
  auto text = doc({"a b"}, {"ab"});
  text.fields["last"] = {value("c")};
  Oracle reference({text}, q);
  auto selected = reference.match(0);
  auto exhaustive = reference.match(0, Oracle::Paths::EXHAUSTIVE);
  ASSERT_TRUE(selected && exhaustive);
  EXPECT_EQ(selected->text, exhaustive->text);
  EXPECT_EQ(selected->parts.front().unit->places, 2);
  EXPECT_EQ(exhaustive->parts.front().unit->places, 1);
  EXPECT_GT(exhaustive->score, selected->score);
}

TEST(TypoOracleTest, leadingWordAndValueHoles) {
  auto q = query("red");
  q.closeness = 1.0f;
  q.fields[0].start = 0.0f;  // whole still counts
  q.places[0].leading = 1;
  q.places[0].trailing = 2;
  std::vector docs(50, doc({"other"}));
  docs[0] = doc({"the _ red", "the"});
  docs[0].intervals["title"] = {{0, 5}, {0, 1}};
  docs[1] = doc({"the"});
  float u = idf(1, 50);
  EXPECT_FLOAT_EQ(Oracle(docs, q).match(0)->score, u + 0.25f * u);
  docs.push_back(doc({"other"}));
  EXPECT_FLOAT_EQ(Oracle(docs, q).match(0)->score, idf(1, 51));  // exactly 2% in the other documents

  docs.pop_back();
  docs[0] = doc({"_ _ red", "the"});  // lead in a different value
  docs[0].intervals["title"] = {{0, 5}, {0, 1}};
  EXPECT_FLOAT_EQ(Oracle(docs, q).match(0)->score, u);
  docs[0].fields["title"][0] = value("the _ red");
  q.places[0].pipe = true;
  EXPECT_FLOAT_EQ(Oracle(docs, q).match(0)->score, u);
}

TEST(TypoOracleTest, originalSegmentationAndTypedPositionsBelongToTheField) {
  auto q = query("a-b c");
  q.closeness = 1.0f;
  q.fields[0].weight = 1.0f / idf(1, 1);
  std::vector docs{doc({"ab c"})};
  EXPECT_FLOAT_EQ(Oracle(docs, q).match(0)->score, 4.5f);
  q.fields[0].source = {{0, 2, 0, 0}, {2, 1, 1, 1}};
  EXPECT_FLOAT_EQ(Oracle(docs, q).match(0)->score, 5.0f);

  q = query("a-b-c d");
  q.closeness = 1.0f;
  q.fields[0].weight = 1.0f / idf(1, 1);
  q.fields[0].source = {{0, 3, 0, 0, "a-b-c"}, {3, 1, 1, 1}};
  docs = {doc({"a-b-c d"})};
  Oracle wide(docs, q);
  ASSERT_TRUE(wide.match(0));
  EXPECT_EQ(wide.match(0)->completePaths[0], 1);
  EXPECT_FLOAT_EQ(wide.match(0)->score, 5.0f);
}

TEST(TypoOracleTest, shortenedRunEndsUseFieldPositions) {
  auto q = query("a-b c movie");
  q.closeness = 1.0f;
  q.omissions = 1;
  q.fields[0].weight = 1.0f / idf(1, 1);
  q.fields[0].source = {{0, 2, 0, 0}, {2, 1, 1, 1}, {3, 1, 2, 2}};
  Oracle reference({doc({"ab c"})}, q);
  auto result = reference.match(0);
  ASSERT_TRUE(result);
  EXPECT_EQ(result->lacks, 1);
  EXPECT_FLOAT_EQ(result->score, 2.5f * (0.1f * result->text));
}

TEST(TypoOracleTest, linksStartAtTheEndOfASplit) {
  auto q = query("bladeru* movie");
  q.loosest = Reading::SPACING;
  q.lengths = std::pair(100, 100);
  q.closeness = 1.0f;
  std::vector docs{doc({"blade runner movie"}), doc({"blade", "runner movie"}), doc({"blade running"})};
  Oracle reference(docs, q);
  auto result = reference.match(0);
  ASSERT_TRUE(result);
  EXPECT_FLOAT_EQ(result->bonus, 1.25f * result->text);  // exact gap, no literal whole share
  EXPECT_FALSE(reference.match(1));
}

namespace {

struct PathStudy {
  struct Difference {
    int64_t scores = 0, first = 0, orderedTen = 0, setOfTen = 0;
  };

  int64_t requests = 0, priced = 0, ambiguous = 0;
  std::array<int64_t, 3> complete{}, multiple{};
  Difference plain, safe, safeguard;

  static std::vector<int32_t> top(const std::vector<Oracle::Match>& hits) {
    std::vector<int32_t> out;
    for (const auto& hit : hits | std::views::take(10)) out.push_back(hit.doc);
    return out;
  }

  static void compare(Difference& totals, std::vector<int32_t> a, std::vector<int32_t> b,
                      const std::map<int32_t, float>& scores, const std::vector<Oracle::Match>& hits) {
    for (const auto& hit : hits) totals.scores += scores.at(hit.doc) != hit.score;
    totals.first += !a.empty() && a.front() != b.front();
    totals.orderedTen += a != b;
    std::ranges::sort(a);
    std::ranges::sort(b);
    totals.setOfTen += a != b;
  }

  void add(const Oracle& reference, std::string_view work = {}, std::span<const std::string> workIds = {}) {
    auto exhaustive = reference.ranked(Oracle::Paths::EXHAUSTIVE);
    auto selected = reference.ranked(Oracle::Paths::TEXT_WINNERS, false);
    auto protectedPaths = reference.ranked();
    ++requests;
    ASSERT_EQ(exhaustive.size(), selected.size());
    ASSERT_EQ(exhaustive.size(), protectedPaths.size());
    priced += (int64_t)exhaustive.size();
    std::map<int32_t, float> exact, withSafeguard;
    for (const auto& hit : exhaustive) {
      ambiguous += std::ranges::any_of(hit.completePaths, [](uint8_t n) { return n > 1; });
      for (size_t r = 0; r < complete.size(); r++) {
        complete[r] += hit.completePaths[r] != 0;
        multiple[r] += hit.completePaths[r] > 1;
      }
      exact.emplace(hit.doc, hit.score);
    }
    for (const auto& hit : protectedPaths) withSafeguard.emplace(hit.doc, hit.score);
    for (const auto& hit : selected) {
      EXPECT_LE(hit.score, withSafeguard.at(hit.doc));
      EXPECT_LE(withSafeguard.at(hit.doc), exact.at(hit.doc));
    }
    compare(plain, top(exhaustive), top(selected), exact, selected);
    compare(safe, top(exhaustive), top(protectedPaths), exact, protectedPaths);
    compare(safeguard, top(protectedPaths), top(selected), withSafeguard, selected);
    if (!work.empty() && !exhaustive.empty()
        && (exhaustive.front().doc != selected.front().doc || protectedPaths.front().doc != selected.front().doc)) {
      auto id = [&](const auto& hits) -> std::string_view { return workIds[(size_t)hits.front().doc]; };
      std::println("work {} first exhaustive/ordinary/safeguard: {}/{}/{}", work, id(exhaustive),
                   id(selected), id(protectedPaths));
    }
  }

  void print(std::string_view corpus) const {
    std::println("{}: {} requests, {} priced, {} ambiguous. Lanes {}/{}, {}/{}, {}/{}",
                 corpus, requests, priced, ambiguous, multiple[0], complete[0], multiple[1], complete[1],
                 multiple[2], complete[2]);
    auto difference = [](std::string_view name, const Difference& d) {
      std::println("{}: scores {}, first {}, ordered ten {}, set of ten {}", name, d.scores, d.first,
                   d.orderedTen, d.setOfTen);
    };
    difference("exhaustive vs text winners", plain);
    difference("exhaustive vs safeguarded", safe);
    difference("safeguard effect", safeguard);
  }
};

} // namespace

TEST(TypoOracleTest, randomCompletePaths) {
  PathStudy study;
  for (uint32_t seed : {20261225u, 148337u, 34937u}) {
    std::mt19937 rng(seed);
    const std::string fragments[] = {"mar", "vel", "hard", "ware", "game"};
    for (int trial = 0; trial < 120; trial++) {
      std::vector<Oracle::Document> docs(20);
      auto q = query("mar-vel hard ware game", (rng() & 1) ? 0.0f : 1.2f);
      q.fields.push_back({.name = "body", .weight = 0.5f + (float)(rng() % 4) * 0.5f});
      q.closeness = 1.0f;
      q.minMatch = (int32_t)(rng() % 3);
      q.tie = (rng() & 1) ? 0.0f : 0.2f;
      q.places[rng() % q.places.size()].unfinished = (rng() % 3) == 0;
      if (rng() % 4 == 0) {
        q.places[2].word = "hardwar";
        q.places[3].word = "game";
      }
      if (rng() % 5 == 0) {
        q.places[0].pipe = q.places[1].pipe = true;
        q.places[0].next = q.places[1].next = Oracle::Link::BARRIER;
      }
      if (rng() % 6 == 0) {
        q.places[0].word = "marvel";
        q.places.erase(q.places.begin() + 1);
      }
      for (auto& doc : docs) {
        doc.segment = (int32_t)(rng() % 3);
        doc.deleted = (rng() % 17) == 0;
        for (const auto& field : q.fields) {
          auto& values = doc.fields[field.name];
          for (int32_t p = 0; p < (int32_t)std::size(fragments); p++) {
            uint32_t draw = rng() % 8;
            if (values.empty() || draw == 0) values.emplace_back();
            if (draw <= 1) continue;
            auto& current = values.back();
            if (draw == 2 && p + 1 < (int32_t)std::size(fragments)) {
              current.push_back({fragments[p] + fragments[p + 1], p});
              ++p;
            } else {
              if (draw == 3) current.push_back({"noise", p});
              current.push_back({fragments[p], p});
            }
          }
        }
      }
      // A fully literal work beside competing joined and spaced renditions.
      docs[0] = doc({"mar vel hard ware game"}, {"marvel", "hardware"});
      study.add(Oracle(docs, q));
      auto chosen = Oracle(docs, q).matches();
      q.closeness = 0.0f;
      auto off = Oracle(docs, q).matches();
      ASSERT_EQ(chosen.size(), off.size());
      for (size_t i = 0; i < off.size(); i++) {
        EXPECT_EQ(chosen[i].doc, off[i].doc);
        EXPECT_GE(chosen[i].score, off[i].score);
      }
    }
  }
  EXPECT_GT(study.ambiguous, 0);
  EXPECT_GT(study.plain.scores, 0);
  study.print("random");
}

TEST(TypoOracleTest, replayTitlePaths) {
  const char* docsPath = std::getenv("LUXIR_TYPO_ORACLE_TITLES");
  const char* sessionsPath = std::getenv("LUXIR_TYPO_ORACLE_SESSIONS");
  if (!docsPath || !sessionsPath) GTEST_SKIP() << "Supply analyzed titles and typing requests as TSV";
  // Titles: work id, normalized title, then any normalized alternate titles.
  // Requests: target work id, normalized keystroke text with * at the caret.
  std::ifstream input(docsPath), sessions(sessionsPath);
  ASSERT_TRUE(input && sessions);
  std::vector<Oracle::Document> docs;
  std::vector<std::string> workIds;
  for (std::string line; std::getline(input, line);) {
    size_t column = 0;
    auto& d = docs.emplace_back();
    for (auto cell : line | std::views::split('	')) {
      std::string_view text(cell);
      if (column == 0) workIds.emplace_back(text);
      else if (!text.empty()) d.fields[column == 1 ? "title" : "body"].push_back(value(text));
      ++column;
    }
  }
  ASSERT_FALSE(docs.empty());
  PathStudy study;
  for (std::string line; std::getline(sessions, line);) {
    size_t tab = line.find('	');
    ASSERT_NE(tab, std::string::npos);
    auto q = query(std::string_view(line).substr(tab + 1), 1.2f);
    if (q.places.empty()) continue;
    q.closeness = 1.0f;
    q.fields.push_back({.name = "body", .weight = 1.0f / 3.0f});
    study.add(Oracle(docs, q), std::string_view(line).substr(0, tab), workIds);
  }
  ASSERT_GT(study.requests, 0);
  study.print("titles");
}

TEST(TypoOracleTest, loosestReading) {
  std::vector docs{doc({"summers"}), doc({"summer's"}), doc({"summer"})};
  float u = idf(1, 3);
  auto all = [&](std::string_view text, Oracle::Reading loosest, bool replaceMissing = true) {
    auto q = query(text);
    q.loosest = loosest;
    q.replaceMissing = replaceMissing;
    return scores(docs, q);
  };
  EXPECT_EQ(all("summers", Oracle::Reading::SPACING), (Scores{u, 0.5f * u, 0}));
  EXPECT_EQ(all("summers", Oracle::Reading::TYPED), (Scores{u, 0, 0}));
  EXPECT_EQ(all("sum mers", Oracle::Reading::SPACING), (Scores{0.5f * u, 0, 0}));
  EXPECT_EQ(all("sum mers", Oracle::Reading::TYPED), (Scores{0, 0, 0}));
  EXPECT_EQ(all("sum-mers", Oracle::Reading::TYPED), (Scores{u, 0, 0}));
  // What is nowhere is replaced as if it had been typed, unless that is off.
  EXPECT_EQ(all("sumers", Oracle::Reading::TYPED), (Scores{u, 0, 0}));
  EXPECT_EQ(all("sumers", Oracle::Reading::TYPED, false), (Scores{0, 0, 0}));
  EXPECT_EQ(all("sumers", Oracle::Reading::CORRECTED, false), (Scores{0.2f * u, 0, 0}));
  // A free correction is available in both the spacing and corrected readings.
  docs = {doc({"summers wifi"}), doc({"summers wi-fi"})};
  u = idf(2, 2);
  EXPECT_EQ(all("sumers wifi", Oracle::Reading::SPACING), (Scores{u + idf(1, 2), 0.5f * (u + idf(1, 2))}));
  EXPECT_EQ(all("sumers wifi", Oracle::Reading::CORRECTED), (Scores{u + idf(1, 2), 0.5f * (u + idf(1, 2))}));
}

TEST(TypoOracleTest, wordAtTheCaret) {
  std::vector docs{doc({"iphone"}), doc({"iphones"}), doc({"iphonic"}), doc({"x"})};
  float u = idf(2, 4);
  EXPECT_EQ(scores(docs, query("iphone*")), (Scores{u * 1.1f, u, 0.2f * u, 0}));
  // Nothing begins like it. The nearest repairs share the same frequency.
  docs.push_back(doc({"iphone"}));
  u = idf(2, 5);
  EXPECT_EQ(scores(docs, query("iphonx*")), (Scores{1.1f * u, u, u, 0, 1.1f * u}));
  // Something does: its own. A split does not make them a further edit.
  u = idf(1, 4);
  EXPECT_EQ(scores({doc({"iphonxa"}), doc({"iphonez"}), doc({"iphonez"}), doc({"iph onxyz"})},
                   query("iphonx*")), (Scores{u, 0.2f * u, 0.2f * u, 0.5f * u}));
  // Explicit lengths apply at the caret. A repair can qualify as a beginning
  // even when it is too many edits away as a whole word.
  u = idf(2, 5);
  auto five = query("iphox*");
  five.lengths = std::pair(5, 9);
  EXPECT_EQ(scores(docs, five), (Scores{u, u, u, 0, u}));
  EXPECT_EQ(scores(docs, query("iphonex*")), (Scores{1.1f * u, 1.1f * u, 1.1f * (0.25f * u), 0, 1.1f * u}));
  // tf 1, once per document.
  EXPECT_EQ(scores({doc({"ab ac ad"}), doc({"ab x x"})}, query("a*", 1.2f))[0],
            scores({doc({"ab ac ad"}), doc({"ab x x"})}, query("a*", 1.2f))[1]);
  // The second half of a split, and a join, may be unfinished too. A join is not
  // corrected.
  EXPECT_EQ(scores({doc({"webcamera"})}, query("web camra*")), (Scores{0}));
  EXPECT_EQ(scores({doc({"ice cream"}), doc({"icecreams"})}, query("icecre*")),
            (Scores{0.5f * idf(1, 2), idf(1, 2)}));
  EXPECT_EQ(scores({doc({"tshirts"})}, query("t shi*")), (Scores{0.5f * idf(1, 1)}));
  // Marks are exact whole forms, even at the caret.
  EXPECT_EQ(scores({doc({"wi-fi"})}, query("wifi*")), (Scores{1.1f * idf(1, 1)}));
  EXPECT_EQ(scores({doc({"wi-fi"})}, query("wi fi*")), (Scores{0.5f * (1.1f * idf(1, 1))}));
}

TEST(TypoOracleTest, caretPresenceCountsOnlyLiveLiteralMatches) {
  auto q = query("blad*");
  q.fields.push_back({.name = "body", .complete = false});
  std::vector docs{doc({"blade"}), doc({}, {"glad"})};
  EXPECT_EQ(Oracle(docs, q).word(0).count, 1);
  EXPECT_FALSE(Oracle(docs, q).match(1));
  docs[0].deleted = true;
  EXPECT_EQ(Oracle(docs, q).word(0).count, 0);
  EXPECT_EQ(Oracle(docs, q).match(1)->parts.front().spellings[1]->from, Reading::TYPED);
}

TEST(TypoOracleTest, caretRepairsRespectTheFieldsThatAllowThem) {
  auto q = query("blad*");
  q.lengths = std::pair(4, 7);
  q.fields.push_back({.name = "body", .complete = false});
  std::vector docs{doc({"bladed"}), doc({}, {"blade"}), doc({}, {"blxding"}), doc({"blxding"})};
  Oracle mixed(docs, q);
  EXPECT_TRUE(mixed.match(0));
  EXPECT_TRUE(mixed.match(1));
  EXPECT_FALSE(mixed.match(2));
  EXPECT_TRUE(mixed.match(3));

  q.fields[0].typos = false;
  Oracle literalTitle(docs, q);
  EXPECT_TRUE(literalTitle.match(0));
  EXPECT_TRUE(literalTitle.match(1));
  EXPECT_FALSE(literalTitle.match(3));
}

TEST(TypoOracleTest, caretBeforeFinishedWords) {
  std::vector docs{doc({"dune messiah novel"}), doc({"dune messiah story"}), doc({"dunebuggy messiah novel"})};
  EXPECT_EQ(scores(docs, query("dune mess* novel")),
            (Scores{idf(2, 3) + idf(3, 3) + idf(2, 3), 0, 0}));
  EXPECT_EQ(scores({doc({"tshirts novel"}), doc({"tshirts story"})}, query("t-shi* novel")),
            (Scores{idf(2, 2) + idf(1, 2), 0}));
}

TEST(TypoOracleTest, beginningKeepsOnlyNearestCorrections) {
  auto q = query("abcdefghij*");
  std::vector docs{doc({"abcdefghik"}), doc({"abcdefghxk"}), doc({"abcdefghxk"}), doc({"abcdefghijz"})};
  float repaired = 1.1f * idf(2, 4);
  EXPECT_EQ(scores(docs, q), (Scores{0.2f * repaired, 0.2f * (0.25f * repaired), 0.2f * (0.25f * repaired), idf(1, 4)}));
  docs.pop_back();
  float peak = 1.1f * idf(2, 3);
  EXPECT_EQ(scores(docs, q), (Scores{peak, 0.25f * peak, 0.25f * peak}));
  // The high-count term beats byte order. Among equal counts the last bytes
  // lose the 64th slot. All 65 candidates are one substitution away.
  docs.clear();
  for (int i = 0; i < 65; i++) docs.push_back(doc({std::format("abcdefghik{:02}", i)}));
  docs.push_back(docs.back());
  Oracle oracle(docs, q);
  const auto& word = oracle.word(0);
  EXPECT_EQ(word.candidates, 65);
  EXPECT_EQ(word.spellings.size(), 65u); // the typed beginning and 64 corrections
  EXPECT_NE(word.find(Kind::CORRECTION, "abcdefghik62"), nullptr);
  EXPECT_EQ(word.find(Kind::CORRECTION, "abcdefghik63"), nullptr);
  EXPECT_NE(word.find(Kind::CORRECTION, "abcdefghik64"), nullptr);
}

TEST(TypoOracleTest, beginningNeedsOneMoreLetterPerEdit) {
  auto found = [](std::string_view text, std::string_view corrected, bool present,
                  std::optional<std::pair<int32_t, int32_t>> lengths = {}) {
    auto q = query(text);
    q.lengths = lengths;
    // The longer indexed term can only enter through the beginning reading.
    std::vector docs{doc({std::string(corrected) + "zzz"})};
    if (present) docs.push_back(doc({q.places[0].word}));
    return Oracle(docs, q).match(0).has_value();
  };
  EXPECT_FALSE(found("abcd*", "abcx", false));
  EXPECT_TRUE(found("abcde*", "abcdx", false));
  EXPECT_FALSE(found("abcde*", "abcdx", true));
  EXPECT_TRUE(found("abcdef*", "abcdex", true));
  EXPECT_FALSE(found("abcdefg*", "abcdexx", false));
  EXPECT_TRUE(found("abcdefgh*", "abcdefxx", false));
  EXPECT_FALSE(found("abcdefghi*", "abcdefgxx", true));
  EXPECT_TRUE(found("abcdefghij*", "abcdefghxx", true));
  EXPECT_TRUE(found("abcd*", "abcx", false, std::pair(4, 5)));
  EXPECT_TRUE(found("abcde*", "abcdx", false, std::pair(4, 5)));
  EXPECT_TRUE(found("abcde*", "abcxx", false, std::pair(4, 5)));
  EXPECT_TRUE(found("abcdef*", "abcdxx", false, std::pair(4, 5)));
}

TEST(TypoOracleTest, splitAtTheCaret) {
  auto shortHalf = query("newy*");
  shortHalf.lengths = std::pair(5, 9);
  EXPECT_EQ(scores({doc({"new york"})}, shortHalf), (Scores{0}));
  EXPECT_EQ(scores({doc({"new york"})}, query("newyo*")), (Scores{idf(1, 1)}));
  // The finished split is too rare. The begun split scores one occurrence
  // at the same length and exact "yo" gets no bonus.
  auto q = query("newyo*", 1.2f);
  auto s = scores({doc({"new yo new yo"}), doc({"new york x x"}), doc({"newyo x x x"}), doc({"newyo x x x"})}, q);
  EXPECT_FLOAT_EQ(s[0], 0.5f * idf(2, 4) / 2.2f);
  EXPECT_EQ(s[0], s[1]);
  // Not if more documents have a word that begins with it. Finished it is split.
  std::vector docs{doc({"new york"}), doc({"newyo"}), doc({"new yo"}), doc({"newyou"})};
  auto split = [&](std::string_view typed, Oracle::Rules rules) {
    auto spellings = Oracle(docs, query(typed), rules).word(0).spellings;
    return std::ranges::any_of(spellings, [](const auto& spelling) { return spelling.kind == Kind::SPLIT; });
  };
  docs.push_back(doc({"new york"}));
  EXPECT_TRUE(split("newyo*", {.begunSplitCount = 2, .begunSplitShare = 6}));
  EXPECT_FALSE(split("newyo*", {.begunSplitCount = 1, .begunSplitShare = 6}));
  EXPECT_TRUE(split("newyo*", {.begunSplitCount = 0, .begunSplitShare = 2}));
  EXPECT_FALSE(split("newyo*", {.begunSplitCount = 0, .begunSplitShare = 3}));
  EXPECT_TRUE(split("newyo", {.begunSplitCount = 1, .begunSplitShare = 6}));
}

TEST(TypoOracleTest, explanation) {
  // Typed and with other spaces: the join costs half, the split is free.
  std::vector docs{doc({"new york times"}), doc({"newyork times"})};
  auto q = query("newyork times");
  Oracle spaces(docs, q);
  auto split = spaces.match(0);
  ASSERT_TRUE(split);
  ASSERT_EQ(split->parts.size(), 2u);
  for (const auto& part : split->parts) EXPECT_EQ(part.reading, Reading::SPACING);
  EXPECT_EQ(split->parts[0].spellings[0]->kind, Kind::SPLIT);
  EXPECT_EQ(split->parts[0].spellings[0]->second, "york");
  EXPECT_EQ(split->parts[1].changes, 0);
  // Of equal scores the one with fewer changes.
  Oracle together({doc({"ab"}), doc({"a b"})}, query("a b"));
  auto same = together.match(1);
  ASSERT_TRUE(same);
  EXPECT_EQ(same->parts[0].reading, Reading::TYPED);
  EXPECT_EQ(same->parts.size(), 2u);
  // Then term bytes, not the more frequent one.
  Oracle bytes({doc({"colour color"}), doc({"colour"})}, query("colur"));
  EXPECT_EQ(bytes.match(0)->parts[0].spellings[0]->word, "color");
  // Fewer changes come before term bytes and the order of the fields.
  q = query("summertime");
  q.fields[0].weight = 4.0f;
  q.fields.push_back({.name = "body", .bm25 = {0.0f, 0.75f}});
  Oracle fields({doc({"aummertimes"}, {"summertimes"})}, q);
  EXPECT_EQ(fields.match(0)->score, idf(1, 1));
  EXPECT_EQ(fields.match(0)->parts[0].field, 1u);

  // If words may be missing, each part has its reading, the larger factor of equals.
  q = query("web cam color x");
  q.minMatch = 1;
  Oracle missing({doc({"webcam color"})}, q);
  auto optional = missing.match(0);
  ASSERT_TRUE(optional);
  ASSERT_EQ(optional->parts.size(), 2u);
  EXPECT_EQ(optional->parts[0].reading, Reading::SPACING);
  EXPECT_EQ(optional->parts[1].reading, Reading::TYPED);
  // A score of 0 is a match, with all the words that are there.
  q.fields[0].weight = 0.0f;
  Oracle worthless({doc({"webcam color"})}, q);
  optional = worthless.match(0);
  ASSERT_TRUE(optional);
  EXPECT_EQ(optional->score, 0.0f);
  EXPECT_EQ(optional->parts.size(), 2u);
  // The larger factor comes before fewer changes: two free edits, not one join.
  q = query("ab cdefghijk color x");
  q.fields[0].weight = 0.0f;
  q.minMatch = 1;
  Oracle edited({doc({"ab cdefghixx abcdefghijk color"})}, q);
  optional = edited.match(0);
  ASSERT_TRUE(optional);
  EXPECT_EQ(optional->parts.size(), 3u);
}

TEST(TypoOracleTest, termFrequencyAndLength) {
  // 3 documents of 2 words on average, the pair twice among 5 words, k1 1.2 and
  // b 0.75: idf ln(1 + 2.5 / 1.5) times 2 / (2 + 1.2 (0.25 + 0.75 * 5 / 2)).
  std::vector docs{doc({"ice cream x ice cream"}), doc({"cream"}), doc({""})};
  auto s = scores(docs, query("icecream", 1.2f));
  EXPECT_FLOAT_EQ(s[0], 0.43113374f);
  // Closeness counts it once: 1 / (1 + 2.55) for starting the value.
  auto q = query("icecream", 1.2f);
  q.closeness = 1.0f;
  EXPECT_FLOAT_EQ(scores(docs, q)[0], 0.43113374f + 0.25f * 0.27628993f);
}

TEST(TypoOracleTest, onlyCompletionsHalveLengthNormalization) {
  std::vector docs{doc({"thekil"}), doc({"the kil"}), doc({"the killer of the lost city returns"})};
  auto actual = scores(docs, query("the kil*", 1.2f));
  Similarity::FieldStats field{.maxDoc = 3, .docsWithField = 3, .sumTotalTermFreq = 10};
  auto price = [&](float b, int64_t df, int32_t tf, int32_t length) {
    return Similarity(1.2f, b).getScorer(1.0f, field, Similarity::TermStats{.docFreq = df})
        .score((float)tf, SmallFloat::intToByte4(length));
  };
  EXPECT_FLOAT_EQ(actual[0], 0.5f * (1.1f * price(0.375f, 1, 1, 1)));
  EXPECT_FLOAT_EQ(actual[2], price(0.75f, 2, 2, 7) + price(0.375f, 2, 1, 7));
}

TEST(TypoOracleTest, missingBetweenNeighbors) {
  std::vector docs{doc({"romeo juliet"}), doc({"romeo and juliet"}), doc({"juliet romeo"}), doc({"romeo x juliet"}),
                   doc({"romeo"}, {"juliet"})};
  auto between = [](std::string_view text) {
    auto q = query(text);
    q.places[1].between = true;
    return q;
  };
  float romeo = idf(5, 5), juliet = idf(4, 5);
  auto q = between("romeo and juliet");
  EXPECT_EQ(scores(docs, q), (Scores{0.96f * (romeo + juliet), romeo + idf(1, 5) + juliet, 0, 0, 0}));
  EXPECT_EQ(Oracle(docs, q).counts(0), (Oracle::Count{0, 0, 1}));
  // The neighbors are as close as if nothing stood between them.
  q.closeness = 1.0f;
  auto direct = query("romeo juliet");
  direct.closeness = 1.0f;
  EXPECT_EQ(scores(docs, q)[0], 0.96f * scores(docs, direct)[0]);
  // Of the last word one letter is too little, unless it is the word.
  EXPECT_EQ(scores(docs, between("romeo and j*"))[0], 0);
  EXPECT_GT(scores(docs, between("romeo and ju*"))[0], 0);
  EXPECT_GT(scores({doc({"romeo j"})}, between("romeo and j*"))[0], 0);
  // Corrected neighbors cost what they do elsewhere.
  docs.push_back(doc({"romoe"}));
  EXPECT_EQ(scores(docs, between("romoe and juliet"))[0], 0.96f * (0.2f * (idf(5, 6) + idf(4, 6))));
}

TEST(TypoOracleTest, popularity) {
  // 1 + 2 ln(1 + v) / ln(1 + 99)
  Oracle::Popularity p{2.0, 99.0};
  EXPECT_FLOAT_EQ(Oracle::popularityFactor(p, {9.0}), 2.0f);
  EXPECT_FLOAT_EQ(Oracle::popularityFactor(p, {-5.0, 3.0, 99.0}), 3.0f);
  EXPECT_FLOAT_EQ(Oracle::popularityFactor(p, {9999.0}), 5.0f);
  EXPECT_EQ(Oracle::popularityFactor(p, {}), 1.0f);
  EXPECT_EQ(Oracle::popularityFactor(p, {-5.0}), 1.0f);
}

class TypoOracleEngineTest : public LuxirTest {};

// Without typos the engine's scores are known already: the same documents and the
// same score bits, so the reference has the engine's statistics and arithmetic.
TEST_F(TypoOracleEngineTest, plainWords) {
  CollectionHelper helper{"main"};
  helper.getIndexWriter()->setMergeFactor(100);  // a merge would forget the deleted ones
  std::mt19937 rng{20261222};
  std::vector<Oracle::Document> docs(200);
  for (size_t i = 0; i < docs.size(); i++) {
    Doc indexed = flatdoc("id", std::to_string(i));
    for (std::string field : {"title_names", "body_names"}) {
      std::vector<std::string> texts(rng() % 3);
      for (std::string& text : texts) {
        for (size_t n = 1 + rng() % 12; n > 0; n--) {
          text += std::format("{}w{}", text.empty() ? "" : " ", rng() % 9);
        }
        docs[i].fields[field].push_back(value(text));
      }
      if (!texts.empty()) indexed.push_back({field, texts});
    }
    ASSERT_TRUE(helper.index(indexed).success);
    if (i % 50 == 49) helper.commit();
  }
  // Deleted documents still count.
  for (size_t i = 3; i < docs.size(); i += 10) {
    docs[i].deleted = true;
    helper.deleteById(std::to_string(i));
  }
  helper.commit();

  auto check = [&](const std::string& text, const std::vector<std::string>& words, float tie,
                   size_t fields = 2, int32_t minMatch = 0) {
    Oracle::Query q;
    for (const std::string& w : words) q.places.push_back({w, (int32_t)q.places.size()});
    q.fields = {{.name = "title_names", .weight = 3.0f}, {.name = "body_names", .weight = 0.7f}};
    q.fields.resize(fields);
    q.tie = tie;
    q.minMatch = minMatch;
    q.lengths = std::pair(99, 99);
    std::map<std::string, float> expected;
    for (const auto& m : Oracle(docs, q).matches()) expected[std::to_string(m.doc)] = m.score;

    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").exprQuery(text).fields({"id"}).getScores()
        .limit(1000).batchSize(1000);
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    std::map<std::string, float> actual;
    const auto& columns = req->docList()->columns;
    const auto& ids = std::get<api::ColStr>(columns.at("id").kind).v;
    for (size_t i = 0; i < ids.size(); i++) {
      actual[std::string(ids[i])] = std::get<api::ColFloat>(columns.at("_score_").kind).v[i];
    }
    EXPECT_GT(expected.size(), 10u);
    EXPECT_EQ(expected, actual) << text;
  };
  for (int a = 0; a < 9; a++) {
    std::string w = std::format("w{}", a);
    for (float tie : {0.0f, 0.3f, 1.0f}) {
      check(std::format("dis_max(queries=[title_names:{}^3, body_names:{}^0.7], tie={})", w, w, tie),
            {w}, tie);
    }
    std::string v = std::format("w{}", (a + 1) % 9);
    check(std::format("simple_query({} {}, fields=[title_names^3, body_names^0.7], operator=AND)", w, v),
          {w, v}, 1.0f);
    check(std::format("simple_query({} {}, fields=[title_names^3], operator=OR)", w, v), {w, v}, 1.0f, 1, 1);
  }
}
