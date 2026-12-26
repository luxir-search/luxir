// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstring>
#include <format>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <glaze/glaze.hpp>

#include "luxir/index/IndexWriter.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

// Prefix and exact phrase queries run on a variant that indexes prefixes or
// word pairs of the same analysis (DerivedTerms). Only the plan may change, so
// every check compares with `plain`, the same text without variants.
class VariantRoutingTest : public LuxirTest {
protected:
  CollectionHelper helper{"main"};

  // An analyzer up to its last listed filter; the array stays open.
  static constexpr std::string_view WORDS = R"("tokenizer":"whitespace","filters":["lowercase")";
  static constexpr std::string_view STOP_THE =
      R"("tokenizer":"whitespace","filters":["lowercase",{"name":"stop","params":{"words":["the"]}})";
  static constexpr std::string_view STACKED = R"("tokenizer":"whitespace","filters":["example_stack")";

  static std::string text(std::string_view chain, std::string_view more = "") {
    return std::format(R"({{"type":"text","multi":true,"analyzer":{{{}]}}{}}})", chain, more);
  }
  static std::string fields(std::string_view chain, std::string_view more = "") {
    return std::format(R"({{"fields":{{"plain":{},"body":{}}}}})", text(chain), text(chain, more));
  }
  // `body` with variants for prefixes and pairs, and `plain` without.
  static std::string schema(std::string_view chain, int minGram = 2, int maxGram = 3) {
    std::string variants;
    for (std::string filter : {std::format(R"({{"name":"example_prefixes","params":{{"min":{},"max":{}}}}})", minGram, maxGram),
                               std::string(R"("example_pairs")")}) {
      variants += std::format(R"({}"{}":{{"type":"text","index_options":"docs","norms":false,"analyzer":{{{},{}]}}}})",
                              variants.empty() ? "" : ",", variants.empty() ? "grams" : "pairs", chain, filter);
    }
    return fields(chain, R"(,"variants":{)" + variants + "}");
  }

  void setSchema(std::string_view json, api::SchemaRequest_::Mode mode = api::SchemaRequest_::Mode::SET) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string error;
    ASSERT_TRUE(api::read_json(def, json, arena, &error)) << error << json;
    helper.collection().updateSchema(def, mode);
  }

  void add(const std::string& id, const std::vector<std::string>& values) {
    ASSERT_TRUE(helper.index(flatdoc("id", id, "plain", values, "body", values)).success);
  }

  LocalReqHandle request(std::string_view json) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(api::build::arenaStr(req->mr, json), req->rawRequest(), req->mr);
    req->collection("main");
    return req;
  }

  // Ids and scores of every hit, best first, then the count of a request that
  // reads no hits.
  std::string run(std::string_view query) {
    auto req = request(std::format(R"({{"query":{},"fields":["id","_score_"],"limit":-1,"document_format":"columns"}})", query));
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg() << query;
    std::string out;
    auto docs = req->getDocs();
    if (!docs.empty()) {
      const auto& scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
      for (size_t i = 0; i < docs.size(); i++) {
        out += std::format("{}:{} ", std::get<std::string>(*find(docs[i], "id")), scores[i]);
      }
    }
    auto count = request(std::format(R"({{"query":{},"limit":0,"count_limit":-1}})", query));
    count->execute(false);
    EXPECT_TRUE(count->ok()) << count->errorMsg() << query;
    return out + std::to_string(count->docList()->found.value());
  }

  // What ?explain=resolved says of the query as a filter, or as the ranked query.
  std::string notes(std::string_view query, bool scored = false) {
    auto req = request(scored ? std::format(R"({{"query":{},"count_limit":0}})", query)
        : std::format(R"({{"query":{{"boolean":{{"required":[{{"all":true}}],"filter":[{}]}}}}}})", query));
    std::string out;
    for (const auto& note : helper.getSearchEngine().explain(req->rawRequest(), "")) out += note + "\n";
    return out;
  }

  static std::string prefix(std::string_view field, std::string_view text) {
    return std::format(R"({{"prefix":{{"field":"{}","prefix":"{}"}}}})", field, text);
  }
  static std::string phrase(std::string_view field, std::string_view text, int slop = 0) {
    return std::format(R"({{"phrase":{{"field":"{}","text":"{}","slop":{}}}}})", field, text, slop);
  }

  template <class Make>
  void check(Make make, bool routed) {
    std::string query = make("body");
    EXPECT_EQ(run(make("plain")), run(query)) << query;
    EXPECT_EQ(routed, notes(query).contains("body -> body__")) << query << notes(query);
  }
  void checkPrefix(std::string_view text, bool routed) {
    check([&](std::string_view field) { return prefix(field, text); }, routed);
  }
  void checkPhrase(std::string_view text, bool routed, int slop = 0) {
    check([&](std::string_view field) { return phrase(field, text, slop); }, routed);
  }
};

TEST_F(VariantRoutingTest, prefixLengthsCountCodePointsAfterFolding) {
  setSchema(schema(WORDS));
  add("1", {"Quick quest q"});
  add("2", {"\u00c9t\u00e9 \u00e9toile", "quiet"});
  add("3", {"\u65e5\u672c\u8a9e\u8f9e\u66f8 qu"});
  helper.commit();
  for (auto text : {"qu", "QUI", "\u00c9T", "\u00e9t\u00e9", "\u65e5\u672c", "\u65e5\u672c\u8a9e", "zz"}) checkPrefix(text, true);
  // Outside the indexed lengths, in code points rather than bytes.
  for (auto text : {"", "q", "\u00c9", "\u65e5", "quic", "\u65e5\u672c\u8a9e\u8f9e"}) checkPrefix(text, false);
  // Options that change which terms match keep the dictionary scan.
  for (auto option : {R"("max_expansions":1)", R"("case_insensitive":true)"}) {
    check([&](std::string_view f) {
      return std::format(R"({{"prefix":{{"field":"{}","prefix":"qu",{}}}}})", f, option);
    }, false);
  }
  check([](std::string_view f) {
    return std::format(R"({{"boolean":{{"required":[{{"boost":{{"query":{},"boost":2.5}}}}],"optional":[{}],"prohibited":[{}]}}}})",
                       prefix(f, "qu"), prefix(f, "\u00e9t"), prefix(f, "\u65e5\u672c"));
  }, true);
}

TEST_F(VariantRoutingTest, pairsFollowPhrasePositions) {
  setSchema(schema(STOP_THE));
  add("1", {"a b c"});
  add("2", {"a the b", "c a"});  // a hole, then a value boundary between b and c
  add("3", {"a a a b _ b"});
  add("4", {"a+b c", "a b+c"});  // the pairs' separator inside a word
  std::string longWord(300, 'x');
  add("5", {longWord + " b"});
  helper.commit();
  for (auto text : {"a b", "A B", "b c", "c a", "a a", "b a"}) checkPhrase(text, true);
  // Holes, the filler, ambiguous pairs, other lengths, hashed words, slop.
  for (auto text : {"a the b", "_ b", "a+b c", "a b+c", "a b c", "a"}) checkPhrase(text, false);
  checkPhrase(longWord + " b", false);
  EXPECT_FALSE(notes(phrase("body", "a b"), true).contains("body__pairs"));  // scores need the positions
  checkPhrase("a b", false, 1);
}

// A pair filter joins tokens in stream order: for a, b, b2 (at b's position),
// c it never sees "b c", which the positions match.
TEST_F(VariantRoutingTest, stackedTokensKeepPhrasesOnPositions) {
  setSchema(schema(STACKED));
  add("1", {"a b c"});
  helper.commit();
  for (auto terms : {R"(["b","c"])", R"(["b2","c"])", R"(["a","b"])", R"(["a","b2"])"}) {
    auto make = [&](std::string_view f) {
      return std::format(R"({{"phrase":{{"field":"{}","terms":{}}}}})", f, terms);
    };
    EXPECT_TRUE(run(make("body")).ends_with(" 1")) << terms;
    check(make, false);
  }
  checkPrefix("b2", true);
}

// Typed text becomes the same prefix and phrase queries.
TEST_F(VariantRoutingTest, simpleQueryRoutes) {
  setSchema(schema(WORDS));
  add("1", {"quick brown fox"});
  add("2", {"quiet fox", "brown"});
  add("3", {"brown quick fox"});
  add("4", {"fox"});
  helper.commit();
  auto check = [&](std::string_view input, std::string_view variant) {
    auto make = [&](std::string_view f) {
      return std::format(R"({{"simple_query":{{"q":"{}","fields":["{}^2.5"],"qualifiers":{{"n":{{"fields":["{}"],"filter":true}}}}}}}})",
                         input, f, f);
    };
    EXPECT_EQ(run(make("plain")), run(make("body"))) << input;
    auto note = notes(make("body"));
    EXPECT_EQ(!variant.empty(), note.contains("body -> body__")) << input << note;
    EXPECT_TRUE(note.contains(variant)) << input << note;
  };
  for (auto input : {"qu*", "+qu* fox", "fox -qui*", "fox | qu*"}) check(input, "body -> body__grams");
  for (auto input : {R"(\"quick fox\")", R"(fox -\"quick brown\")", R"(fox n:\"brown quick\")"}) check(input, "body -> body__pairs");
  for (auto input : {"q*", "quic*", R"(\"quick fox\"~1)", R"(\"quick brown fox\")", "n:quick"}) check(input, "");
}

TEST_F(VariantRoutingTest, routesOnlyWhenEverySegmentHasTheVariant) {
  setSchema(fields(WORDS));
  add("old", {"quick fox"});
  helper.commit();
  setSchema(schema(WORDS));
  add("new", {"quick fox"});
  helper.commit();
  checkPrefix("qu", false);
  checkPhrase("quick fox", false);
  add("old", {"quick fox"});  // leaves the first segment without live documents
  helper.commit();
  checkPrefix("qu", true);
  checkPhrase("quick fox", true);

  setSchema(schema(WORDS, 1, 2));  // existing segments hold other lengths
  checkPrefix("q", false);
  checkPhrase("quick fox", true);
  setSchema(fields(WORDS));  // drop the variants, index without them, add them back
  checkPrefix("qu", false);
  add("gap", {"quick fox"});
  helper.commit();
  setSchema(schema(WORDS));
  checkPrefix("qu", false);
  checkPhrase("quick fox", false);
}

TEST_F(VariantRoutingTest, randomTextMatchesUnroutedQueries) {
  setSchema(schema(STOP_THE));
  std::mt19937 rng(17);
  auto pick = [&](size_t n) { return (size_t) (rng() % n); };
  auto word = [&] {
    if (pick(8) == 0) return std::string("the");
    std::string w;
    for (size_t n = 1 + pick(4); n > 0; n--) w += "abc"[pick(3)];
    return w;
  };
  for (int commit = 0; commit < 3; commit++) {
    for (int i = 0; i < 60; i++) {
      std::vector<std::string> values(1 + pick(3));
      for (auto& value : values) {
        for (size_t n = pick(12); n > 0; n--) value += word() + " ";
      }
      add(std::to_string(pick(120)), values);  // some replace an earlier document
    }
    helper.commit();
  }
  for (int i = 0; i < 60; i++) {
    std::string p = word(), a = word(), b = word();
    checkPrefix(p, p.size() == 2 || p.size() == 3);
    checkPhrase(a + " " + b, a != "the" && b != "the");
    check([&](std::string_view f) {
      return std::format(R"({{"boolean":{{"required":[{}],"filter":[{}],"prohibited":[{}]}}}})", prefix(f, p),
                         phrase(f, "a b"), phrase(f, "b " + b));
    }, true);
  }
}

// An output holds what its type made of the value, not the field's text.
TEST_F(VariantRoutingTest, pluginOutputsStayApart) {
  setSchema(R"({"fields":{"mail":{"type":"text","plugin_type":{"name":"example_site"},"ignore_malformed":true,
      "analyzer":{"tokenizer":"whitespace"}},
    "both":{"type":"text","plugin_type":{"name":"example_site"},"ignore_malformed":true,
      "analyzer":{"tokenizer":"whitespace"},
      "variants":{"x_grams":{"type":"text","analyzer":{"tokenizer":"whitespace","filters":["example_prefixes"]}}}}}})");
  for (auto [id, text] : {std::pair{"1", "john@x.com"}, {"2", "joe"}}) {
    ASSERT_TRUE(helper.index(flatdoc("id", std::string(id), "mail", std::string(text), "both", std::string(text))).success);
  }
  helper.commit();
  for (auto field : {"mail", "both"}) {
    EXPECT_TRUE(run(prefix(field, "jo")).ends_with(" 2")) << run(prefix(field, "jo"));
    EXPECT_EQ("0", run(prefix(field, "x.")));
    EXPECT_EQ("0", run(prefix(std::string(field) + "__site", "jo")));
    EXPECT_TRUE(run(prefix(std::string(field) + "__site", "x.")).ends_with(" 1"));
  }
  EXPECT_TRUE(notes(prefix("both", "jo")).contains("both -> both__x_grams"));
  EXPECT_FALSE(notes(prefix("both__site", "x.")).contains("prefix:"));
}

// While a field was declared on its own, its template's variants were not
// indexed for it.
TEST_F(VariantRoutingTest, fieldThatHidItsTemplateLacksVariants) {
  using enum api::SchemaRequest_::Mode;
  std::string both = schema(WORDS), body = both.substr(both.find(R"("body":)") + 7);
  body.resize(body.size() - 2);
  std::string withTemplate = std::format(R"({{"templates":{{"_t":{}}}}})", body);
  std::string withField = std::format(R"({{"templates":{{"_t":{}}},"fields":{{"title_t":{}}}}})", body, text(WORDS));
  auto count = [&](std::string_view field) { return run(prefix(field, "qu")).back(); };
  auto index = [&](const std::string& id) {
    ASSERT_TRUE(helper.index(flatdoc("id", id, "title_t", "quick fox", "other_t", "quick fox")).success);
    helper.commit();
  };
  setSchema(withTemplate, REPLACE_ALL);
  index("1");
  EXPECT_TRUE(notes(prefix("title_t", "qu")).contains("title_t__grams"));
  setSchema(withField, REPLACE_ALL);
  index("2");
  EXPECT_EQ('2', count("title_t"));
  setSchema(withTemplate, REPLACE_ALL);
  EXPECT_EQ('2', count("title_t"));
  EXPECT_FALSE(notes(prefix("title_t", "qu")).contains("title_t__grams"));
  EXPECT_TRUE(notes(prefix("other_t", "qu")).contains("other_t__grams"));
  // Unrelated updates, and declaring the field with the variants, keep that.
  setSchema(R"({"fields":{"n":"int"}})");
  EXPECT_EQ('2', count("title_t"));
  setSchema(std::format(R"({{"fields":{{"title_t":{}}}}})", body));
  EXPECT_EQ('2', count("title_t"));
  glz::generic view;
  ASSERT_FALSE(glz::read_json(view, helper.getIndexWriter()->snapshots.readers.resolvedSchema()));
  auto& representations = view["fields"]["title_t"]["representations"];
  EXPECT_TRUE(representations["self"]["coverage_complete"].get_boolean());
  EXPECT_FALSE(representations["grams"]["coverage_complete"].get_boolean());
}

TEST_F(VariantRoutingTest, nestedFieldsRouteInTheirView) {
  std::string both = schema(WORDS), fields = both.substr(0, both.size() - 2);
  for (auto name : {"plain", "body"}) {
    fields.replace(fields.find(std::format(R"("{}":)", name)), strlen(name) + 3, std::format(R"("items.{}":)", name));
  }
  setSchema(fields + R"(,"items":"nested"}})");
  for (auto [id, value] : {std::pair{"1", "quick fox"}, {"2", "brown fox"}}) {
    CollectionHelper::UpdateBuilder input;
    auto json = std::format(R"({{"id":"{0}","items":[{{"plain":"{1}","body":"{1}"}},{{"plain":"x","body":"x"}}]}})", id, value);
    input.addRaw([&](auto& doc, auto& arena) { EXPECT_TRUE(api::read_json(doc, json, arena)); });
    ASSERT_TRUE(helper.submit(input).success);
  }
  helper.commit();
  for (const auto& make : {std::function([](std::string_view f) { return prefix(f, "qu"); }),
                           std::function([](std::string_view f) { return phrase(f, "brown fox"); })}) {
    auto joined = [&](std::string_view f) {
      return std::format(R"({{"to_parent":{{"path":"items","query":{}}}}})", make(f));
    };
    EXPECT_EQ(run(joined("plain")), run(joined("body")));
    EXPECT_TRUE(run(joined("body")).ends_with(" 1"));
  }
  EXPECT_TRUE(notes(R"({"to_parent":{"path":"items","query":)" + prefix("body", "qu") + "}}").contains("items.body__grams"));
}

// A merge counts as old as its oldest source.
TEST_F(VariantRoutingTest, mergeKeepsTheOldestSchema) {
  setSchema(fields(WORDS));
  add("old", {"quick fox"});
  helper.commit();
  setSchema(schema(WORDS));
  add("new", {"quick fox"});
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  ASSERT_EQ(1, helper.durableSegmentCount());
  checkPrefix("qu", false);
  checkPhrase("quick fox", false);
}

// A routed query looks up the variant's term, so an overlay that proves terms
// absent answers for that term, and only for its own segment.
TEST_F(VariantRoutingTest, membershipOverlaysProveVariantTerms) {
  auto json = schema(WORDS);
  json.insert(json.size() - 1, R"(,"segment_overlays":[)"
      R"({"name":"g","kind":"example_absent_prefix","fields":["body__grams"],"params":{"prefix":"qq"}},)"
      R"({"name":"p","kind":"example_absent_prefix","fields":["body__pairs"],"params":{"prefix":"mm+"}}])");
  setSchema(json);
  auto mergeAll = [&] {  // only merges build overlays
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    ASSERT_TRUE(helper.submit(merge).success);
    ASSERT_EQ(1, helper.durableSegmentCount());
  };
  auto checkAll = [&] {
    for (auto text : {"qq", "aa", "mm"}) checkPrefix(text, true);
    for (auto text : {"mm zz", "aa zz"}) checkPhrase(text, true);
  };
  add("1", {"aa zz"});
  helper.commit();
  add("2", {"aa mm", "rr zz"});
  mergeAll();
  checkAll();
  add("3", {"qqx", "mm zz"});  // a segment without overlays
  helper.commit();
  checkAll();

  // Overlays of this kind claim the same of any segment. Over document 3 that
  // is wrong, and the lost hits show that the variants' terms were asked for.
  mergeAll();
  auto count = [&](const std::string& query) {
    auto req = request(std::format(R"({{"query":{},"limit":0,"count_limit":-1}})", query));
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->docList()->found.value();
  };
  EXPECT_EQ(1, count(prefix("plain", "qq")));
  EXPECT_EQ(0, count(prefix("body", "qq")));
  EXPECT_EQ(1, count(phrase("plain", "mm zz")));
  EXPECT_EQ(0, count(phrase("body", "mm zz")));
}

// Requests must be valid UTF-8, but indexed terms need not be.
TEST_F(VariantRoutingTest, malformedBytesCountAsCharacters) {
  setSchema(schema(R"("tokenizer":"whitespace","filters":["example_reverse","example_reverse")"));
  add("1", {"qu\x80ick", "q\x80", "\xe6\x97"});
  helper.commit();
  checkPrefix("qu", true);
}

TEST_F(VariantRoutingTest, prefixLengthsAreValidated) {
  for (auto [low, high] : {std::pair{0, 2}, {3, 2}}) {
    EXPECT_THROW(setSchema(schema(WORDS, low, high)), SchemaError);
  }
}
