// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <format>
#include <random>
#include <string>
#include <vector>

#include "luxir/analysis/AnalysisRegistry.h"
#include "luxir/query/SimpleQueryLowering.h"
#include "luxir/query/TypedLayout.h"
#include "luxir/query/TypedText.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/search/FilterKey.h"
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

// Only between two words that are not listed themselves, and if nothing divides them.
TEST_F(TypedTextTest, listedWordsAreOptionalBetweenTheirNeighbors) {
  std::vector<std::string_view> names{"words"}, entries{"And", "the"};
  auto between = [&](std::vector<Unit> units) {
    std::vector<ResolvedWeightedField> fields;
    for (auto name : names) fields.push_back({name, &resolver.resolve(name, OpClass::SEARCH), 1.0f});
    auto text = readTypedText(units, fields, named, resolver, arena, {}, {}, false, true, nullptr, entries);
    std::string out;
    for (const auto& place : text.words.places) out += place.between ? 'x' : '.';
    return out;
  };
  EXPECT_EQ(".x.", between({{"romeo"}, {"and"}, {"juliet"}}));
  EXPECT_EQ(".x.x.", between({{"rock-AND-roll"}, {"and"}, {"soul"}}));
  EXPECT_EQ("....", between({{"lion"}, {"and"}, {"the"}, {"witch"}}));
  EXPECT_EQ("...", between({{"and"}, {"romeo"}, {"and"}}));
  EXPECT_EQ("...", between({{"romeo", true}, {"and"}, {"juliet"}}));
  EXPECT_EQ("...", between({{"romeo"}, {"and", true}, {"juliet"}}));
  EXPECT_EQ("...", between({{"romeo"}, {.text = "and", .literal = true}, {"juliet"}}));
  EXPECT_EQ("...", between({{"romeo"}, {"ands"}, {"juliet"}}));
  names = {"tag", "stopped"};
  EXPECT_EQ(".x.", between({{"romeo"}, {"and"}, {"juliet"}}));
  EXPECT_EQ("..", between({{"romeo"}, {"the"}, {"juliet"}}));  // no place, so nothing is missing
  entries = {"x-y", "&"};
  EXPECT_EQ("....", between({{"romeo"}, {"x-y"}, {"juliet"}}));
}

// Three and more are one word as well, all of them. A letter at the caret may be the
// beginning of the next one.
TEST_F(TypedTextTest, singleLettersJoin) {
  EXPECT_EQ("     [0:h 0:h+m/2 0:+hms/3 1:m 1:m+s/2 2:s 2:s+pinafore/2 3:pinafore]",
            show({{"H M S Pinafore"}}, {"words"}));
  EXPECT_EQ(" |  [0:h 0:h+m/2 1:m 2:s]", show({{"h"}, {"m", true}, {"s"}}, {"words"}));
  EXPECT_EQ("    [0:h 0:h+5/2 1:5 1:5+s/2 2:s]", show({{"h 5 s"}}, {"words"}));
  EXPECT_EQ("     [0:h 0:h+m/2 0:+hms/3 0:+hmsp/4 1:m 1:m+s/2 2:s 2:s+p/2 3:p]",
            show({{.text = "h m s p", .caret = 7}}, {"words"}));
}

TEST_F(TypedTextTest, pointInsideAWordIsAHyphenAsWell) {
  EXPECT_EQ(".  [0:c 0:c.e/2 0:c+e/2 1:e] [0:c.e./2] [0:=c.e./2]", show({{"c.e."}}, {"words", "whole", "tag"}));
  EXPECT_EQ("..  [0:f 0:f+b/2 0:f.b.i/3 0:+fbi/3 1:b 1:b+i/2 2:i]", show({{"f.b.i"}}, {"words"}));
  // Both readings join with their neighbors.
  EXPECT_EQ(" .   [0:a 0:a+c/2 0:a+c.e/3 0:+aceb/4 1:c 1:c.e/2 1:c+e/2 1:c.e+b/3 2:e 2:e+b/2 3:b]",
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

TEST_F(TypedTextTest, scoringLayoutPreservesDroppedPositionsOnlyInItsGroup) {
  const CoerceContext coerce;
  SimpleQueryOptions options(coerce);
  api::InstantField fields[]{{.field = "stopped", .weight = {}}, {.field = "more", .weight = {}}};
  options.instantFields = fields;
  options.schema = schema.get();
  options.fieldResolver = &resolver;
  options.words.emplace();
  options.searchBox = true;
  options.captureLayout = true;

  auto grouped = parseSimpleQuery("state of art", options, arena).root.words;
  ASSERT_NE(grouped, nullptr);
  ASSERT_NE(grouped->layout, nullptr);
  ASSERT_EQ(grouped->layout->runs.size(), 2u);
  EXPECT_EQ(grouped->layout->runs[0], (TypedLayout::Run{0, 0, 3, 3}));
  EXPECT_EQ(grouped->layout->runs[1], (TypedLayout::Run{1, 0, 3, 3}));
  for (size_t i = 0; i < grouped->typed.words.size(); i++) {
    const auto& token = grouped->typed.words[i];
    const auto& position = grouped->layout->words[i];
    if (token.form == "art") {
      EXPECT_EQ(position.first, 2);
    }
    if (token.form == "of") {
      EXPECT_EQ(token.group, 1);
    }
  }

  options.instantFields = std::span(fields).first(1);
  auto text = parseSimpleQuery("the state of the art the", options, arena).root.words;
  ASSERT_NE(text, nullptr);
  ASSERT_EQ(text->layout->runs.size(), 1u);
  EXPECT_EQ(text->layout->runs[0], (TypedLayout::Run{0, 0, 2, 6}));
  ASSERT_EQ(text->layout->words.size(), 2u);
  EXPECT_EQ(text->layout->words[0], (TypedLayout::Word{0, 1, 1, TypedLayout::Origin::ORIGINAL}));
  EXPECT_EQ(text->layout->words[1], (TypedLayout::Word{0, 4, 4, TypedLayout::Origin::ORIGINAL}));

  options.captureLayout = false;
  auto off = parseSimpleQuery("the state of the art the", options, arena).root.words;
  ASSERT_NE(off, nullptr);
  EXPECT_EQ(off->layout, nullptr);
  EXPECT_EQ(off->typed, text->typed);
}

TEST_F(TypedTextTest, scoringLayoutFollowsOriginalWordsThroughPointDeduplication) {
  const CoerceContext coerce;
  SimpleQueryOptions options(coerce);
  api::InstantField fields[]{{.field = "words", .weight = {}}, {.field = "whole", .weight = {}}};
  options.instantFields = fields;
  options.schema = schema.get();
  options.fieldResolver = &resolver;
  options.words.emplace();
  options.searchBox = true;
  options.captureLayout = true;
  options.operator_ = api::Match_::Operator::AND;
  auto root = parseSimpleQuery("c.e. bro", options, arena, 8).root;
  const auto* text = root.words;
  ASSERT_NE(text, nullptr);
  bool original = false, mark = false, join = false, unfinished = false;
  for (size_t i = 0; i < text->typed.words.size(); i++) {
    const auto& token = text->typed.words[i];
    const auto& geometry = text->layout->words[i];
    if (token.form == "c.e" && token.group == 0) {
      original = true;
      EXPECT_EQ(geometry.origin, TypedLayout::Origin::ORIGINAL);
      EXPECT_EQ(geometry.first, geometry.last);
    }
    if (token.form == "e" && token.group == 0) {
      mark = true;
      EXPECT_EQ(geometry.origin, TypedLayout::Origin::MARK);
      EXPECT_EQ(geometry.first, 0);
    }
    if (token.first == 0 && token.kind == TypedWords::Word::Kind::JOIN) {
      join = true;
      EXPECT_EQ(geometry.origin, TypedLayout::Origin::JOIN);
      EXPECT_LE(geometry.first, geometry.last);
    }
    if (token.form == "bro") {
      unfinished = true;
      EXPECT_TRUE(token.unfinished);
      Spelling completion{.term = "bro", .kind = Spelling::Kind::COMPLETION};
      EXPECT_EQ(geometry.origin, TypedLayout::Origin::ORIGINAL);
      EXPECT_EQ(geometry.spelling(completion), TypedLayout::Origin::COMPLETION);
    }
  }
  EXPECT_TRUE(original && mark && join && unfinished);
  const TypedLayout::Word source{0, 0, 0, TypedLayout::Origin::ORIGINAL};
  Spelling split{.term = "blade", .second = "runner", .kind = Spelling::Kind::SPLIT};
  Spelling free{.term = "color", .kind = Spelling::Kind::CORRECTION, .from = Reading::TYPED};
  EXPECT_EQ(source.spelling(split), TypedLayout::Origin::SPLIT);
  EXPECT_EQ(source.spelling(free), TypedLayout::Origin::FREE_CORRECTION);
}

TEST_F(TypedTextTest, scoringLayoutKeepsJoinedLettersApartFromTheJoinedPair) {
  const CoerceContext coerce;
  SimpleQueryOptions options(coerce);
  api::InstantField field{.field = "words", .weight = {}};
  options.instantFields = std::span(&field, 1);
  options.schema = schema.get();
  options.fieldResolver = &resolver;
  options.words.emplace();
  options.searchBox = true;
  options.captureLayout = true;
  auto text = parseSimpleQuery("n y s e wipro", options, arena).root.words;
  ASSERT_NE(text, nullptr);
  ASSERT_NE(text->layout, nullptr);
  ASSERT_EQ(text->layout->words.size(), text->typed.words.size());
  std::vector<std::string_view> joined;
  for (size_t i = 0; i < text->typed.words.size(); i++) {
    const auto& word = text->typed.words[i];
    const auto& position = text->layout->words[i];
    EXPECT_EQ(position.first, word.first) << word.form;
    EXPECT_EQ(position.last, word.end() - 1) << word.form;
    if (word.places > 1) joined.push_back(word.form);
  }
  EXPECT_EQ(std::ranges::count(joined, std::string_view("nyse")), 1);
  EXPECT_EQ(std::ranges::count(joined, std::string_view("ewipro")), 1);
}

TEST_F(TypedTextTest, scoringLayoutExcludesBothPipeOperands) {
  const CoerceContext coerce;
  SimpleQueryOptions options(coerce);
  api::InstantField field{.field = "words", .weight = {}};
  options.instantFields = std::span(&field, 1);
  options.schema = schema.get();
  options.fieldResolver = &resolver;
  options.words.emplace();
  options.searchBox = true;
  options.captureLayout = true;
  auto text = parseSimpleQuery("left red | blue right", options, arena).root.words;
  ASSERT_NE(text, nullptr);
  ASSERT_EQ(text->layout->runs.size(), 2u);
  for (size_t i = 0; i < text->typed.words.size(); i++) {
    const auto& token = text->typed.words[i];
    const auto& geometry = text->layout->words[i];
    if (token.form == "red" || token.form == "blue" || token.kind == TypedWords::Word::Kind::JOIN) {
      EXPECT_EQ(geometry.run, -1) << token.form;
    } else {
      EXPECT_GE(geometry.run, 0) << token.form;
      EXPECT_EQ(geometry.first, 0);
    }
  }

  auto nested = parseSimpleQuery("left | (blue right)", options, arena).root;
  bool groupFound = false;
  auto visit = [&](this auto&& visit, const SimpleQueryNode& q) -> void {
    if (q.clauses) {
      for (auto list : {q.clauses->required, q.clauses->optional}) {
        for (const auto& child : list) visit(child);
      }
    }
    if (q.words && std::ranges::any_of(q.words->typed.words, [](const auto& word) { return word.form == "blue"; })) {
      groupFound = true;
      EXPECT_EQ(q.words->layout, nullptr);
    }
  };
  visit(nested);
  EXPECT_TRUE(groupFound);
}

TEST_F(TypedTextTest, scoringLayoutIsNotPartOfMembership) {
  auto text = read({{"red"}}, {"words"});
  const TypedLayout::Run noHole[]{ {0, 0, 1, 1} };
  const TypedLayout::Run hole[]{ {0, 0, 1, 2} };
  const TypedLayout::Word red[]{ {0, 0, 0, TypedLayout::Origin::ORIGINAL} };
  TypedLayout first{noHole, red};
  TypedLayout second{hole, red};
  TypoQuery a(text.words, 0.0f, 0, 0, nullptr, &first);
  TypoQuery b(text.words, 0.0f, 0, 0, nullptr, &second);
  TypoQuery aCopy(text.words, 0.0f, 0, 0, nullptr, &first);
  EXPECT_TRUE(a.equals(aCopy));
  EXPECT_FALSE(a.equals(b));
  EXPECT_NE(a.hash(), b.hash());

  auto key = [](const TypoQuery& query) {
    FilterKeyBuilder builder;
    FilterKeyContext context{};
    auto scope = query.appendFilterKey(builder, context);
    return std::move(builder).finishStructural(scope, context);
  };
  EXPECT_EQ(key(a), key(b));
}
