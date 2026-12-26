// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <format>
#include <random>
#include <string>
#include <vector>

#include "luxir/analysis/AnalysisRegistry.h"
#include "luxir/query/TypedText.h"
#include "luxir/schema/Schema.h"
#include "test/LuxirTest.h"

using namespace luxir;

// The places and words that typed text becomes, without an index.
class TypedTextTest : public LuxirTest {
protected:
  using Unit = TypedText::Unit;

  std::pmr::monotonic_buffer_resource arena;
  std::shared_ptr<Schema> schema = makeSchema();
  FieldResolver resolver{*schema};
  const Analyzer* named = nullptr;

  std::shared_ptr<Schema> makeSchema() {
    api::SchemaDef def;
    std::string error;
    EXPECT_TRUE(api::read_json(def, R"({"fields":{
      "words":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]}},
      "more":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]}},
      "strict":{"type":"text","long_terms":"reject","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]}},
      "whole":{"type":"text","analyzer":{"tokenizer":"whitespace","filters":["lowercase"]}},
      "stemmed":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf","kstem"]}},
      "stopped":{"type":"text","analyzer":{"tokenizer":"unicode_word",
                 "filters":["nfkc_cf",{"name":"stop","params":{"words":["of","the"]}}]}},
      "spans":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["span2"]}},
      "tag":"string", "sku":"string", "folded":{"type":"string","normalizer":["nfkc_cf"]}, "id":"id"
    }})", arena, &error)) << error;
    return Schema::fromProto(def);
  }

  TypedText read(std::vector<Unit> units, std::vector<std::string_view> names) {
    std::vector<ResolvedWeightedField> fields;
    for (auto name : names) fields.push_back({name, &resolver.resolve(name, OpClass::SEARCH), 1.0f});
    return readTypedText(units, fields, named, resolver, arena);
  }

  // Each place with what follows it: a space, a mark, a barrier, or a point. Then for each
  // group the words by the places they begin at, /n if they cover several; '+'
  // is the seam of two written together, '=' a value.
  std::string show(const TypedText& text) {
    std::string out;
    for (const auto& place : text.words.places) out += " -|."[(int)place.next];
    int32_t groups = 0;
    for (const auto& field : text.words.fields) groups = std::max(groups, field.group + 1);
    std::vector<TypedWords::Word> words(text.words.words.begin(), text.words.words.end());
    std::ranges::stable_sort(words, {}, [](const auto& word) { return std::pair(word.first, word.places); });
    for (int32_t group = 0; group < groups; group++) {
      out += " [";
      for (const auto& word : words) {
        if (word.group != group) continue;
        std::string form(word.form);
        if (word.kind == TypedWords::Word::Kind::JOIN) form.insert((size_t)word.mark, "+");
        if (word.kind == TypedWords::Word::Kind::VALUE) form.insert(0, "=");
        out += std::format("{}{}:{}", out.back() == '[' ? "" : " ", word.first, form);
        if (word.places > 1) out += std::format("/{}", word.places);
      }
      out += "]";
    }
    return out;
  }

  std::string show(std::vector<Unit> units, std::vector<std::string_view> fields) {
    return show(read(std::move(units), std::move(fields)));
  }
};

TEST_F(TypedTextTest, groupsDivideTheSameText) {
  EXPECT_EQ("-  [0:wi 0:wi+fi/2 1:fi] [0:wi-fi/2] [0:=Wi-Fi/2] [0:=wi-fi/2]",
            show({{"Wi-Fi"}}, {"words", "whole", "tag", "folded"}));
  EXPECT_EQ("  [0:c'e] [0:c'e.] [0:=c'e.]", show({{"c'e."}}, {"words", "whole", "tag"}));
  EXPECT_EQ("-  [0:ab 0:ab+123/2 1:123] [0:ab-123/2] [0:=AB-123/2]", show({{"AB-123"}}, {"words", "whole", "tag"}));
  EXPECT_EQ("--  [0:rock 0:rock+n/2 1:n 1:n+roll/2 2:roll]", show({{"rock-n-roll"}}, {"words"}));
  // No mark is one, and only one mark is.
  EXPECT_EQ("   [0:a 0:a+b/2 1:b]", show({{"a--b"}}, {"words"}));
  EXPECT_EQ("   [0:a 0:a+b/2 1:b]", show({{"a/b"}}, {"words"}));
}

TEST_F(TypedTextTest, unitsJoinIfNothingStandsBetween) {
  EXPECT_EQ("   [0:run 0:run+fast/2 1:fast]", show({{"run"}, {"fast"}}, {"words"}));
  EXPECT_EQ("|  [0:run 1:fast]", show({{"run", true}, {"fast"}}, {"words"}));

  // Punctuation has no place, also in a string.
  auto text = read({{"rock"}, {"&"}, {"roll"}}, {"words", "tag"});
  EXPECT_EQ("   [0:rock 0:rock+roll/2 1:roll] [0:=rock 1:=roll]", show(text));
  EXPECT_EQ(0, text.units[1].places);
  EXPECT_EQ(1, text.units[2].first);
  EXPECT_EQ("|  [0:rock 1:roll]", show({{"rock"}, {"&", true}, {"roll"}}, {"words"}));

  // A word that a filter drops leaves a gap, inside a unit too.
  EXPECT_EQ("   [0:state 1:art]", show({{"state"}, {"of"}, {"art"}}, {"stopped"}));
  EXPECT_EQ("   [0:state 1:art]", show({{"state-of-art"}}, {"stopped"}));
  EXPECT_EQ("    [0:state 2:art] [0:state 0:state+of/2 1:of 1:of+art/2 2:art]",
            show({{"state"}, {"of"}, {"art"}}, {"stopped", "words"}));
}

TEST_F(TypedTextTest, pointInsideAWordIsAHyphenAsWell) {
  EXPECT_EQ(".  [0:c 0:c.e/2 0:c+e/2 1:e] [0:c.e./2] [0:=c.e./2]", show({{"c.e."}}, {"words", "whole", "tag"}));
  EXPECT_EQ("..  [0:f 0:f+b/2 0:f.b.i/3 1:b 1:b+i/2 2:i]", show({{"f.b.i"}}, {"words"}));
  // Both readings join with their neighbors.
  EXPECT_EQ(" .   [0:a 0:a+c/2 0:a+c.e/3 1:c 1:c.e/2 1:c+e/2 1:c.e+b/3 2:e 2:e+b/2 3:b]",
            show({{"a"}, {"c.e"}, {"b"}}, {"words"}));
  EXPECT_EQ("   [0:3.5 0:3.5+st/2 1:st]", show({{"3.5"}, {".st."}}, {"words"}));
}

TEST_F(TypedTextTest, formsAreTheOnesOfTheIndex) {
  // The seam is where the second word begins, whatever the stemmer does.
  EXPECT_EQ("   [0:pony 0:ponies+ride/2 1:ride]", show({{"Ponies"}, {"rides"}}, {"stemmed"}));
  // Characters that are words of their own do not join.
  EXPECT_EQ("   [0:\u6771 1:\u4eac]", show({{"\u6771\u4eac"}}, {"words"}));

  std::string longWord(300, 'x');
  auto text = read({{longWord}, {"ab"}}, {"words", "strict", "sku", "id"});
  PackedTerm::TermBuffer scratch;
  auto hashed = *PackedTerm::fitTerm(TermPolicy::HASH128, longWord, scratch);
  EXPECT_EQ(std::format("   [0:={0} 1:ab] [1:ab] [0:={0} 1:=ab] [0:={0} 1:=ab]", hashed), show(text));
}

TEST_F(TypedTextTest, overlappingTokensNeedAQueryOfTheirOwn) {
  auto text = read({{"a"}, {"xb"}, {"c"}}, {"words", "spans", "tag"});
  EXPECT_TRUE(text.units[1].apart);
  EXPECT_EQ("|  [0:a 1:c] [0:a 1:c] [0:=a 1:=c]", show(text));
}

TEST_F(TypedTextTest, fieldsWithEqualAnalysisAreOneGroup) {
  auto groups = [&](std::vector<std::string_view> names) {
    std::string out;
    for (const auto& field : read({{"a"}}, names).words.fields) out += std::to_string(field.group);
    return out;
  };
  EXPECT_EQ("0010223", groups({"words", "more", "whole", "words", "tag", "sku", "folded"}));
  EXPECT_EQ("012", groups({"words", "strict", "id"}));
  named = globalAnalysisRegistry().compiledAnalyzer("whitespace").get();
  EXPECT_EQ("00102", groups({"words", "whole", "strict", "stemmed", "tag"}));
  EXPECT_EQ("  [0:Wi-Fi]", show({{"Wi-Fi"}}, {"words", "whole"}));
}

// Each group's words are the terms that a match of the units has in its fields,
// and lie one after the other: as typed the longest from each place on, and with
// a hyphen for each point inside a word the shortest.
TEST_F(TypedTextTest, wordsAreTheTermsOfAMatch) {
  std::mt19937_64 rng(24);
  static constexpr std::string_view PIECES[] = {"wi", "fi", "The", "of", "-", "-", "'", ".", "&", "/", "3", "\u00e9", "\u6771", "ing"};
  static constexpr std::string_view FIELDS[] = {"words", "whole", "stemmed", "stopped"};
  for (int round = 0; round < 2000; round++) {
    std::vector<std::string> typed(1 + rng() % 4);
    for (auto& text : typed) {
      for (size_t n = 1 + rng() % 5; n > 0; n--) text += PIECES[rng() % std::size(PIECES)];
    }
    std::vector<Unit> units;
    for (const auto& text : typed) units.push_back({text, rng() % 4 == 0});
    auto text = read(units, {FIELDS[0], FIELDS[1], FIELDS[2], FIELDS[3]});
    for (int32_t reading = 0; reading < 8; reading++) {
      size_t group = (size_t)reading / 2;
      bool hyphens = reading % 2;
      if (hyphens && FIELDS[group] == "stopped") continue;  // of a dropped word nothing is there but the whole
      std::vector<std::string> expected, actual;
      auto& chain = *resolver.chain(resolver.resolve(FIELDS[group], OpClass::SEARCH));
      for (const auto& unit : units) {
        std::string typed(unit.text);
        for (size_t i = 1; hyphens && i + 1 < typed.size(); i++) {
          if (typed[i] == '.' && (typed[i - 1] != '3' || typed[i + 1] != '3')) typed[i] = '-';
        }
        chain.setValue(typed);
        chain.reset();
        while (chain.tail->incrementToken()) expected.emplace_back(chain.getToken().text);
      }
      std::vector<TypedWords::Word> words(text.words.words.begin(), text.words.words.end());
      std::ranges::sort(words, {}, [&](const auto& w) { return std::pair(w.first, hyphens ? w.places : -w.places); });
      int32_t end = 0;
      for (const auto& word : words) {
        if (word.group != (int32_t)group || word.kind == TypedWords::Word::Kind::JOIN || word.first < end) continue;
        actual.emplace_back(word.form);
        EXPECT_LT(word.first, word.end());
        end = word.end();
      }
      EXPECT_LE(end, (int32_t)text.words.places.size());
      if (hyphens) {  // a word of both readings has its points
        for (auto* terms : {&expected, &actual}) {
          for (auto& term : *terms) std::ranges::replace(term, '.', '-');
        }
      }
      EXPECT_EQ(expected, actual) << FIELDS[group] << hyphens;
    }
    ASSERT_FALSE(HasFailure()) << show(text);
  }
}
