// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <initializer_list>
#include <limits>
#include <random>
#include <utility>

#include "luxir/query/TypedText.h"
#include "luxir/schema/Schema.h"
#include "luxir/util/ApiError.h"
#include "test/LuxirTest.h"

using namespace luxir;

class SynonymsTest : public LuxirTest {
protected:
  using Unit = TypedText::Unit;

  std::shared_ptr<Schema> schema = makeSchema();
  FieldResolver resolver{*schema};

  static std::shared_ptr<Schema> makeSchema() {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string error;
    EXPECT_TRUE(api::read_json(def, R"({"fields":{
      "plain":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["lowercase"]}},
      "same":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["lowercase"]}},
      "stopped":{"type":"text","analyzer":{"tokenizer":"unicode_word",
                 "filters":["lowercase",{"name":"stop","params":{"words":["of"]}}]}},
      "reject":{"type":"text","long_terms":"reject"},
      "spans":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["span2"]}},
      "exact":"string", "folded":{"type":"string","normalizer":["lowercase"]}, "id":"id"
    }})", arena, &error)) << error;
    return Schema::fromProto(def);
  }

  std::vector<SynonymMatch> match(std::span<const Unit> units, const Synonyms& synonyms,
                                 std::initializer_list<std::string_view> names,
                                 std::span<const TypedText::Source> source = {}, std::optional<size_t> quoted = {}) {
    std::pmr::monotonic_buffer_resource arena;
    std::vector<ResolvedWeightedField> fields;
    for (auto name : names) fields.push_back({name, &resolver.resolve(name, OpClass::SEARCH)});
    auto read = readTypedText(units, fields, nullptr, resolver, arena, source, {}, false, true, nullptr, {}, quoted,
                              &synonyms);
    std::vector<SynonymMatch> matches(read.synonymMatches.begin(), read.synonymMatches.end());
    std::ranges::sort(matches);
    return matches;
  }
};

TEST_F(SynonymsTest, validatesAndHashesEntryContent) {
  auto id = [](std::vector<SynonymEntry> entries) { return Synonyms(std::move(entries)).identity(); };
  EXPECT_THROW(id({{{"one"}}}), RequestError);
  EXPECT_THROW(id({{{}, {"target"}}}), RequestError);
  EXPECT_THROW(id({{{"  \t"}, {"target"}}}), RequestError);
  EXPECT_THROW(id({{{"source"}, {""}}}), RequestError);
  for (double weight : {0.0, -1.0, 1.01, std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_THROW(id({{{"source"}, {"target"}, weight}}), RequestError);
  }
  auto base = id({{{"ab", "c"}, {"target"}, 0.5}});
  EXPECT_EQ(base, id({{{"ab", "c"}, {"target"}, 0.5}}));
  EXPECT_NE(base, id({{{"a", "bc"}, {"target"}, 0.5}}));
  EXPECT_NE(base, id({{{"ab", "c"}, {"other"}, 0.5}}));
  EXPECT_NE(base, id({{{"ab", "c"}, {"target"}, 1.0}}));
  EXPECT_NE(id({{{"ab", "c"}}}), id({{{"ab"}, {"c"}}}));
  EXPECT_NE(id({{{"a"}, {"b", "c"}}}), id({{{"a", "b"}, {"c"}}}));
  EXPECT_NE(id({}), base);
}

TEST_F(SynonymsTest, requestJsonRoundTripsWithPresentEmptyEntries) {
  std::pmr::monotonic_buffer_resource arena;
  for (std::string_view json : {R"({"synonyms":[]})",
        R"({"fields":[{"field":"plain","synonyms":false}],"factors":{"synonyms":0.75},
            "synonyms":["named",["couch","sofa"],{"from":"seat","to":["bench","chair"],"weight":0.5}]})"}) {
    api::InstantQuery input, output;
    ASSERT_TRUE(api::read_json(input, json, arena));
    std::string encoded;
    ASSERT_TRUE(api::write_json(input, encoded));
    ASSERT_TRUE(api::read_json(output, encoded, arena)) << encoded;
    ASSERT_TRUE(output.synonyms);
    if (json == R"({"synonyms":[]})") {
      EXPECT_TRUE(output.synonyms->entries.empty());
      continue;
    }
    ASSERT_EQ(3u, output.synonyms->entries.size());
    EXPECT_EQ("named", std::get<std::string_view>(output.synonyms->entries[0].kind));
    EXPECT_EQ("sofa", std::get<api::ArrStr>(output.synonyms->entries[1].kind).v[1]);
    const auto& rule = std::get<api::SynonymRule>(output.synonyms->entries[2].kind);
    EXPECT_EQ("seat", rule.from.front());
    EXPECT_EQ("chair", rule.to.back());
    EXPECT_EQ(0.5, rule.weight);
    EXPECT_EQ(false, output.fields[0].synonyms);
    ASSERT_TRUE(output.factors);
    EXPECT_EQ(0.75, output.factors->synonyms);
  }
}

TEST_F(SynonymsTest, longestKeepsCoincidentAndCrossingSources) {
  const Synonyms synonyms({{{"hot dog", "hot-dog"}, {"sausage"}}, {{"dog"}, {"puppy"}},
                           {{"dog cart", "trolley"}}, {{"hotdog"}, {"frank"}}});
  const Unit units[]{{"Hot"}, {"Dog"}, {"Cart"}};
  const std::vector<SynonymMatch> expected{{0, 0, 2, 0, 0}, {0, 0, 2, 0, 1}, {0, 1, 3, 2, 0}};
  EXPECT_EQ(expected, match(units, synonyms, {"plain", "same"}));
  const Unit hyphen[]{{"hot-dog"}};
  const std::vector<SynonymMatch> marked{{0, 0, 2, 0, 0}, {0, 0, 2, 0, 1}};
  EXPECT_EQ(marked, match(hyphen, synonyms, {"plain"}));
}

TEST_F(SynonymsTest, repeatedAndEqualReadingsExpandAnEntryOnce) {
  SynonymEntry entry;
  for (int i = 0; i < 256; ++i) {
    entry.from.push_back(i % 2 ? "HP" : "hp");
    entry.from.push_back(i % 2 ? "Laptop" : "laptop");
  }
  const Synonyms synonyms(std::vector{std::move(entry)});
  const Unit units[]{{"hp"}};
  std::pmr::monotonic_buffer_resource arena;
  const std::array fields{ResolvedWeightedField{"plain", &resolver.resolve("plain", OpClass::SEARCH)}};
  memtrack::AllocScope track;
  auto read = readTypedText(units, fields, nullptr, resolver, arena, {}, {}, false, false, nullptr, {}, {}, &synonyms);
  auto bytes = track.bytes();
  ASSERT_NE(nullptr, read.words.synonyms);
  ASSERT_EQ(1u, read.words.synonyms->targets.size());
  EXPECT_EQ("laptop", read.words.synonyms->targets.front().target.front());
  if (memtrack::counting_enabled) {
    EXPECT_LT(bytes, 1024 * 1024);
  }
}

TEST_F(SynonymsTest, gapsAndAnalysisGroups) {
  const Synonyms synonyms({{{"STATE of ART"}, {"design"}}, {{"state art"}, {"craft"}}, {{"art"}, {"paint"}}});
  const Unit units[]{{"state"}, {"of"}, {"art"}};
  const std::vector<SynonymMatch> longest{{0, 0, 3, 0, 0}, {1, 0, 3, 0, 0}, {2, 2, 3, 2, 0}};
  EXPECT_EQ(longest, match(units, synonyms, {"plain", "stopped", "exact"}));
  const Unit noGap[]{{"state"}, {"art"}};
  const std::vector<SynonymMatch> adjacent{{0, 0, 2, 1, 0}};
  EXPECT_EQ(adjacent, match(noGap, synonyms, {"stopped"}));
  const Unit retained[]{{"state", true}, {"art"}};
  const TypedText::Source withSilent[]{{"state", 0}, {"of"}, {"art", 1}};
  const std::vector<SynonymMatch> gap{{0, 0, 2, 0, 0}, {1, 1, 2, 2, 0}};
  EXPECT_EQ(gap, match(retained, synonyms, {"stopped", "exact"}, withSilent));
}

TEST_F(SynonymsTest, respectsRunsStrictUnitsAndCarets) {
  const Synonyms synonyms({{{"hot dog"}, {"sausage"}}, {{"dog"}, {"puppy"}}});
  const Unit barrier[]{{"hot", true}, {"dog"}};
  const std::vector<SynonymMatch> dog{{0, 1, 2, 1, 0}};
  EXPECT_EQ(dog, match(barrier, synonyms, {"plain"}));
  const Unit words[]{{"hot"}, {"dog"}};
  const TypedText::Source broken[]{{"hot", 0, true}, {"dog", 1, true, true}};
  EXPECT_EQ(dog, match(words, synonyms, {"plain"}, broken));
  EXPECT_TRUE(match(words, synonyms, {"plain"}, {}, 1).empty());
  const Unit caret[]{{"hot"}, {.text = "dog", .caret = 3}};
  const std::vector<SynonymMatch> both{{0, 0, 2, 0, 0}, {1, 0, 2, 0, 0}};
  EXPECT_EQ(both, match(caret, synonyms, {"plain", "exact"}));
  const Unit beginning[]{{"hot"}, {.text = "do", .caret = 2}};
  EXPECT_TRUE(match(beginning, synonyms, {"plain", "exact"}).empty());
}

TEST_F(SynonymsTest, valueOnlyGroupsReadSourceUnitsIndependently) {
  const Synonyms synonyms({{{"US", "united states"}}, {{"US steel"}, {"company"}}});
  const Unit units[]{{"us"}, {"STEEL"}};
  const std::vector<SynonymMatch> folded{{1, 0, 2, 1, 0}};
  EXPECT_EQ(folded, match(units, synonyms, {"exact", "folded", "id"}));
  const Unit exact[]{{"US"}};
  const std::vector<SynonymMatch> both{{0, 0, 1, 0, 0}, {1, 0, 1, 0, 0}, {2, 0, 1, 0, 0}};
  EXPECT_EQ(both, match(exact, synonyms, {"exact", "folded", "id"}));
}

TEST_F(SynonymsTest, unusableSourceReadings) {
  const std::string longWord(300, 'x');
  const Synonyms synonyms({{{longWord}, {"long"}}, {{"of"}, {"short"}}, {{"xb"}, {"letter"}}});
  const Unit longUnit[]{{longWord}};
  const std::vector<SynonymMatch> hashed{{0, 0, 1, 0, 0}};
  EXPECT_EQ(hashed, match(longUnit, synonyms, {"plain", "reject"}));
  const Unit stopped[]{{"of"}};
  EXPECT_TRUE(match(stopped, synonyms, {"stopped"}).empty());
  const Unit spanned[]{{"xb"}};
  EXPECT_TRUE(match(spanned, synonyms, {"spans"}).empty());
}

namespace {

struct ReferenceWord {
  std::string form;
  int32_t first;
  int32_t end;
  int32_t position;
  int32_t run;
};

// The random vocabulary is ASCII, with hyphens as the only intra-unit breaks.
// Model these four fields directly, independently of the production reader.
std::vector<ReferenceWord> referenceWords(std::span<const TypedText::Unit> units, int32_t group) {
  std::vector<ReferenceWord> out;
  int32_t place = 0, position = 0, run = 0;
  auto fold = [](std::string_view text) {
    std::string form(text);
    std::ranges::replace(form, 'B', 'b');
    return form;
  };
  for (const auto& unit : units) {
    auto hyphen = unit.text.find('-');
    int32_t width = hyphen == std::string_view::npos ? 1 : 2;
    if (group < 2) {
      auto put = [&](std::string_view term, int32_t first) {
        ++position;
        if (group != 1 || term != "of") out.push_back({fold(term), first, first + 1, position, run});
      };
      put(unit.text.substr(0, hyphen), place);
      if (width == 2) put(unit.text.substr(hyphen + 1), place + 1);
    } else {
      out.push_back({group == 2 ? std::string(unit.text) : fold(unit.text), place, place + width, ++position, run});
    }
    place += width;
    run += unit.barrier;
  }
  return out;
}

std::vector<SynonymMatch> reference(std::span<const TypedText::Unit> units, const Synonyms& synonyms) {
  std::vector<SynonymMatch> all, kept;
  if (synonyms.getParts().empty()) return kept;
  auto entries = synonyms.getParts().front().set->getEntries();
  for (int32_t group = 0; group < 4; ++group) {
    auto text = referenceWords(units, group);
    for (size_t entry = 0; entry < entries.size(); ++entry) {
      for (size_t side = 0; side < entries[entry].from.size(); ++side) {
        std::string_view input = entries[entry].from[side];
        std::vector<TypedText::Unit> source;
        for (size_t first = 0; first < input.size();) {
          size_t end = std::min(input.size(), input.find(' ', first));
          source.push_back({input.substr(first, end - first)});
          first = end + 1;
        }
        auto words = referenceWords(source, group);
        if (words.empty()) continue;
        for (size_t i = 0; i + words.size() <= text.size(); ++i) {
          bool matches = true;
          for (size_t j = 0; j < words.size(); ++j) {
            const auto& t = text[i + j];
            matches &= t.form == words[j].form && t.run == text[i].run
                && t.position - text[i].position == words[j].position - words[0].position;
          }
          if (matches) all.push_back({group, text[i].first, text[i + words.size() - 1].end, entry, side});
        }
      }
    }
  }
  for (const auto& hit : all) {
    if (std::ranges::none_of(all, [&](const auto& other) {
          return other.group == hit.group && other.first <= hit.first && other.end >= hit.end
              && (other.first < hit.first || other.end > hit.end);
        })) kept.push_back(hit);
  }
  std::ranges::sort(kept);
  return kept;
}

} // namespace

TEST_F(SynonymsTest, agreesWithReferenceOnRandomTextsAndEntries) {
  constexpr std::string_view vocabulary[]{"a", "B", "b", "of", "a-b", "of-B", "B-of", "b-a"};
  std::mt19937_64 random(83);
  for (int round = 0; round < 500; ++round) {
    SCOPED_TRACE(round);
    std::vector<Unit> units(1 + random() % 12);
    for (auto& unit : units) unit = {vocabulary[random() % std::size(vocabulary)], random() % 5 == 0};
    std::vector<SynonymEntry> entries(random() % 15);
    for (auto& entry : entries) {
      size_t sides = 1 + random() % 4;
      if (sides == 1 || random() % 2 == 0) entry.to = {"target"};
      for (size_t i = 0; i < sides; ++i) {
        size_t first = random() % units.size();
        size_t count = std::min(units.size() - first, 1 + (size_t)(random() % 4));
        std::string side(units[first].text);
        for (size_t j = 1; j < count; ++j) {
          side += ' ';
          side += units[first + j].text;
        }
        entry.from.push_back(std::move(side));
      }
    }
    const Synonyms synonyms(std::move(entries));
    ASSERT_EQ(reference(units, synonyms), match(units, synonyms, {"plain", "same", "stopped", "exact", "folded"}));
  }
}
