// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "luxir/util/LiteralSearch.h"
#include "luxir/util/automaton/RegExpParser.h"
#include "luxir/util/automaton/RequiredLiteral.h"
#include "luxir/util/automaton/WildcardCompiler.h"

using namespace luxir;
using namespace luxir::automaton;

namespace {

RequiredLiteral find(const ByteDfa& dfa) {
  return requiredLiteral(dfa.view(), dfa.commonPrefixAndState().second, dfa.commonSuffix());
}

RequiredLiteral find(std::string_view pattern, bool regex, bool caseInsensitive = false) {
  Budget budget(10'000'000);
  return find(regex ? compileRegex(pattern, budget, nullptr, caseInsensitive)
                    : compileWildcard(pattern, budget, nullptr, caseInsensitive));
}

std::string pick(std::mt19937& rng, std::vector<std::string> options) {
  return options[rng() % options.size()];
}

std::string randomRegex(std::mt19937& rng, int depth) {
  if (depth == 0) {
    return pick(rng, {"a", "b", "ab", "ba", "\\.", ".", ".*", ".*", "[ab]", "[^a]", "[a-b]*",
                      "\xc3\xa9", "\xc3\xa8", "[\xc3\xa8-\xc3\xa9]", "(ab|b)", "()"});
  }
  std::string left = randomRegex(rng, depth - 1);
  switch (rng() % 5) {
    case 0: return "(" + left + "|" + randomRegex(rng, depth - 1) + ")";
    case 1: return "(" + left + ")" + pick(rng, {"?", "*", "+", "{0,2}", "{2}", "{1,}"});
    default: return left + randomRegex(rng, depth - 1);
  }
}

std::string randomWildcard(std::mt19937& rng) {
  std::string pattern;
  for (int i = 1 + (int)(rng() % 7); i > 0; i--) {
    pattern += pick(rng, {"a", "b", "ab", "*", "*", "?", "\\*", "\\a", "\xc3\xa9"});
  }
  return pattern;
}

} // namespace

TEST(RequiredLiteralTest, Shapes) {
  struct Case { const char* pattern; bool regex; const char* literal; bool decides; };
  for (auto [pattern, regex, literal, decides] : {
      Case{"*timeout*", false, "timeout", true},
      {"**aab**", false, "aab", true},
      {"pre*timeout*", false, "timeout", true},   // decides what follows the prefix
      {"*a\\*b*", false, "a*b", true},
      {"*\xc3\xa9*", false, "\xc3\xa9", true},
      {"*ab*abc*", false, "abc", false},
      {"*foo?bars*", false, "bars", false},
      {"*foo*.html", false, "foo", false},        // the suffix is tested already
      {"*html*.html", false, "", false},
      {"*foo", false, "", false},
      {"*?*", false, "", false},
      {"dead*beef", false, "", false},
      {"????dead*", false, "", false},            // required, but nothing is scanned before it
      {".*timeout.*", true, "timeout", false},    // `.` rejects invalid UTF-8
      {".*(foo|bar).*", true, "", false},
      {".*(foobar|foobaz).*", true, "fooba", false},
      {".*(foo)?bar.*", true, "bar", false},
      {".*(foo)*ba.*", true, "ba", false},
      {".*(foo)*b.*", true, "", false},           // one byte must decide
      {".*(foo){2}.*", true, "foofoo", false},
      {".*(foo){0,2}.*", true, "", false},
      {".*fo+bar.*", true, "obar", false},
      {".*[0-9]ab[^c]d.*", true, "ab", false},
      {".*x(\xc3\xa8|\xc3\xa9).*", true, "x\xc3", false},  // a shared lead byte
      {"[0-9]+abc.*", true, "", false},
      {"[^\xc3\xa9]*abc.*", true, "", false},      // a dead character beyond ASCII
      {"[^\xf0\x9f\x98\x80]*abc.*", true, "", false},
      {"[a-h].*abc.*", true, "abc", false}}) {
    auto found = find(pattern, regex);
    EXPECT_EQ(found.bytes, literal) << pattern;
    EXPECT_EQ(found.decides, decides) << pattern;
    EXPECT_EQ(found.dense.empty(), found.bytes.empty()) << pattern;
  }
  EXPECT_NE(find(".*abc.*", true).dense[0], 0);
  EXPECT_EQ(find("[a-h].*abc.*", true).dense[0], 0);
  EXPECT_EQ(find("*error404*", false, true).bytes, "404");
  EXPECT_EQ(find("*Error*", false, true).bytes, "");
}

// A match without the literal would be lost, and a term with it would be
// wrongly accepted when it decides.
TEST(RequiredLiteralTest, Exhaustive) {
  std::vector<std::string> corpus{""};
  for (size_t begin = 0, length = 0; length < 6; length++) {
    size_t end = corpus.size();
    for (; begin < end; begin++) {
      for (const char* unit : {"a", "b", ".", "\xc3\xa9", "\xc3"}) corpus.push_back(corpus[begin] + unit);
    }
  }
  std::mt19937 rng(0x51d7);
  int literals = 0;
  int deciding = 0;
  for (int i = 0; i < 4500; i++) {
    bool regex = i % 3 != 0;
    std::string pattern = regex ? randomRegex(rng, 1 + (int)(rng() % 3)) : randomWildcard(rng);
    Budget budget(10'000'000);
    ByteDfa dfa = regex ? compileRegex(pattern, budget, nullptr, i % 7 == 0)
                        : compileWildcard(pattern, budget, nullptr, i % 7 == 0);
    auto [prefix, start] = dfa.commonPrefixAndState();
    auto found = find(dfa);
    if (found.bytes.empty()) continue;
    literals++;
    deciding += found.decides;
    for (const std::string& rest : corpus) {
      auto state = start;
      for (char c : rest) state = dfa.step(state, (uint8_t)c);
      bool contains = rest.find(found.bytes) != std::string::npos;
      ASSERT_TRUE(contains || !dfa.isMatch(state)) << pattern << " literal " << found.bytes;
      ASSERT_TRUE(!found.decides || contains == dfa.isMatch(state)) << pattern << " on " << rest;
    }
  }
  EXPECT_GT(literals, 200);
  EXPECT_GT(deciding, 10);
}

TEST(RequiredLiteralTest, SearchMatchesStringFind) {
  std::mt19937 rng(0x7e11);
  for (int i = 0; i < 50'000; i++) {
    // Bytes past the text would complete a match if they were not masked.
    std::string buffer(255 + LiteralSearch::OVERREAD, 'a');
    size_t length = rng() % (i % 2 ? 256 : 40);
    for (size_t k = 0; k < length; k++) buffer[k] = rng() % 4 ? 'a' : 'b';
    std::string literal(1 + rng() % (i % 3 ? 5 : 40), 'a');
    if (rng() % 2) literal[rng() % literal.size()] = 'b';
    std::string_view text(buffer.data(), length);
    auto expected = (int32_t)text.find(literal);
    ASSERT_EQ(LiteralSearch::find(text.data(), (int32_t)length, literal), expected) << text << " " << literal;
    ASSERT_EQ(LiteralSearch::findScalar(text.data(), (int32_t)length, literal), expected);
  }
}
