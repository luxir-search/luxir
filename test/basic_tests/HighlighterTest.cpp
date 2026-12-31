// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <random>

#include <uni_algo/ranges_conv.h>

#include "luxir/analysis/PositionCheckpoints.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/Highlighter.h"
#include "luxir/search/Collector.h"
#include "luxir/query/FieldResolver.h"
#include "luxir/query/QueryVisitor.h"
#include "luxir/query/TermQuery.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/util/Signal.h"
#include "test/CollectionHelper.h"
#include "test/GrpcClient.h"
#include "test/GrpcLuxirTest.h"
#include "test/LocalReq.h"
#include "test/NestedTestData.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

constexpr auto column = "_highlight_";

const api::Val* field(const api::DocList& list, size_t row, std::string_view name) {
  const api::Val* value = nullptr;
  if (const auto* col = list.columns.find(column)) value = &std::get<api::ColVal>(col->kind).v[row];
  if (!value && row < list.docs.size()) {
    if (auto* v = list.docs[row].fields.find(column)) value = v->pointer();
  }
  if (!value || value->isNull()) return nullptr;
  auto* found = std::get<api::Map>(value->kind).fields.find(name);
  return found ? found->pointer() : nullptr;
}

std::vector<std::string_view> tagged(const api::DocList& list, size_t row = 0,
                                     std::string_view name = "body_w") {
  std::vector<std::string_view> strings;
  if (auto* v = field(list, row, name)) {
    for (const auto& entry : std::get<api::ArrVal>(v->kind).v) strings.push_back(entry.asString());
  }
  return strings;
}

class HighlighterTest : public LuxirTest {
protected:
  CollectionHelper helper;

  LocalReqHandle run(std::string_view json, int parallel = 1) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main").execute(parallel);
    return req;
  }

  LocalReqHandle run(std::string_view json, HighlightPathStats& stats) {
    SearchOverridesGuard observe(highlightPathStats);
    highlightPathStats = &stats;
    return run(json);
  }

  void expectWhole(std::string_view json, const api::DocList& fast) {
    SearchOverridesGuard disable(disableHighlightPostings);
    disableHighlightPostings = true;
    auto slow = run(json);
    ASSERT_OK(slow);
    std::string a, b;
    ASSERT_TRUE(api::write_json(fast, a));
    ASSERT_TRUE(api::write_json(*slow->docList(), b));
    EXPECT_EQ(a, b);
  }

  static std::string top(std::string_view query, std::string_view options = "{}") {
    return std::format(R"({{"query":{},"highlight":{},"fields":["id"],"document_format":"rows"}})", query, options);
  }
};

TEST_F(HighlighterTest, collectsPositiveQueryUnits) {
  ASSERT_TRUE(helper.index(flatdoc("id", "x", "body_w", "red fox red thing blue bath bat",
                                   "other_w", "red", "n_i", 1), UpdateMessage::COMMIT).success);
  struct Case { std::string_view query, result; };
  for (auto [query, result] : {
      Case{R"("body_w:red")", "<em>red</em> fox <em>red</em> thing blue bath bat"},
      {R"({"any_of":{"field":"body_w","values":["red","thing"]}})",
       "<em>red</em> fox <em>red</em> <em>thing</em> blue bath bat"},
      {R"({"multi_match":{"text":"red","fields":["body_w","other_w"],"mode":"combined"}})",
       "<em>red</em> fox <em>red</em> thing blue bath bat"},
      {R"({"phrase":{"field":"body_w","text":"red fox"}})",
       "<em>red</em> <em>fox</em> red thing blue bath bat"},
      {R"({"phrase":{"field":"body_w","text":"fox thing","slop":1}})",
       "red <em>fox</em> red <em>thing</em> blue bath bat"},
      {R"({"match_phrase_prefix":{"field":"body_w","text":"blue ba"}})",
       "red fox red thing <em>blue</em> <em>bath</em> bat"},
      {R"({"prefix":{"field":"body_w","prefix":"ba","max_expansions":1}})",
       "red fox red thing blue <em>bath</em> <em>bat</em>"},
      {R"({"wildcard":{"field":"body_w","pattern":"ba*"}})",
       "red fox red thing blue <em>bath</em> <em>bat</em>"},
      {R"({"regex":{"field":"body_w","pattern":"ba.*"}})",
       "red fox red thing blue <em>bath</em> <em>bat</em>"},
      {R"({"fuzzy":{"field":"body_w","term":"foz","max_edits":1}})",
       "red <em>fox</em> red thing blue bath bat"},
      {R"({"boolean":{"required":["body_w:red"],"filter":["body_w:fox"],"prohibited":["body_w:bad"]}})",
       "<em>red</em> <em>fox</em> <em>red</em> thing blue bath bat"},
      {R"({"constant_score":{"query":"body_w:red"}})", "<em>red</em> fox <em>red</em> thing blue bath bat"},
      {R"("body_w:red^2")", "<em>red</em> fox <em>red</em> thing blue bath bat"},
      {R"JSON("rescore(body_w:red,n_i)")JSON", "<em>red</em> fox <em>red</em> thing blue bath bat"},
      {R"("n_i:[0 TO 9]")", ""}, {R"("id:x")", ""}}) {
    SCOPED_TRACE(query);
    auto req = run(top(query));
    ASSERT_OK(req);
    ASSERT_EQ(req->docList()->row_count, 1);
    auto expected = result.empty() ? std::vector<std::string_view>() : std::vector<std::string_view>{result};
    EXPECT_EQ(expected, tagged(*req->docList()));
    if (query.find("multi_match") != std::string_view::npos) {
      EXPECT_EQ((std::vector<std::string_view>{"<em>red</em>"}), tagged(*req->docList(), 0, "other_w"));
    }
  }

  auto prohibited = run(R"({"query":"*:*","fields":["id"],"document_format":"rows",
      "highlight":{"query":{"boolean":{"required":["body_w:red"],"prohibited":["body_w:fox"]}}}})");
  ASSERT_OK(prohibited);
  EXPECT_EQ((std::vector<std::string_view>{"<em>red</em> fox <em>red</em> thing blue bath bat"}),
            tagged(*prohibited->docList()));

  auto filtered = run(R"({"query":"body_w:red","filter":["body_w:fox"],"highlight":{},
                           "fields":["id"],"document_format":"rows"})");
  ASSERT_OK(filtered);
  EXPECT_EQ((std::vector<std::string_view>{"<em>red</em> fox <em>red</em> thing blue bath bat"}),
            tagged(*filtered->docList()));
}

TEST_F(HighlighterTest, curlyApostrophePrefixKeepsSourceSpelling) {
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "body_un", "Please d\u00f6n\u2019t go"), UpdateMessage::COMMIT).success);
  auto req = run(top(R"({"prefix":{"field":"body_un","prefix":"d\u00f6n\u2018"}})"));
  ASSERT_OK(req);
  ASSERT_EQ(1, req->docList()->row_count);
  EXPECT_EQ((std::vector<std::string_view>{"Please <em>d\u00f6n\u2019t</em> go"}), tagged(*req->docList(), 0, "body_un"));
}

TEST_F(HighlighterTest, curlyApostropheExactTermMatchesWholeText) {
  std::string text;
  for (int i = 0; i < 3000; ++i) text += "filler ";
  text += "Please d\u00f6n\u2019t go";
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "body_un", text), UpdateMessage::COMMIT).success);
  auto json = top(R"({"match":{"body_un":"d\u00f6n\u2018t"}})", R"({"fragment_size":20,"max_fragments":1})");
  HighlightPathStats stats;
  auto req = run(json, stats);
  ASSERT_OK(req);
  EXPECT_EQ(1u, stats.count(HighlightPath::POSTINGS));
  auto fragments = tagged(*req->docList(), 0, "body_un");
  ASSERT_EQ(1u, fragments.size());
  EXPECT_TRUE(fragments.front().contains("<em>d\u00f6n\u2019t</em>"));
  expectWhole(json, *req->docList());
}

TEST_F(HighlighterTest, variantsAndStoredStringPrimary) {
  SchemaBuilder b;
  using Type = api::FieldDef::FieldClass;
  auto& body = b.field("body");
  body.type = Type::STRING;
  body.stored = true;
  body.defaults.emplace().search = "stem";
  auto& stem = b.variant(body, "stem");
  stem.type = Type::TEXT;
  b.analyzer(stem, "unicode_word", {"nfkc_cf", "kstem"});
  auto& plain = b.variant(body, "plain");
  plain.type = Type::TEXT;
  b.analyzer(plain, "whitespace", {"lowercase"});
  b.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "body", "PONIES blue running"),
      flatdoc("id", "b", "body", "red" + std::string(20000, ' ') + "blue"),
      flatdoc("id", "c", "body", "red blue"),
      flatdoc("id", "d", "body", "red    blue")}, UpdateMessage::COMMIT).success);

  auto req = run(top(R"("body__stem:pony OR body__plain:blue")", R"({"fields":["body__stem"]})"));
  ASSERT_OK(req);
  EXPECT_EQ((std::vector<std::string_view>{"<em>PONIES</em> <em>blue</em> running"}),
            tagged(*req->docList(), 0, "body__stem"));
  auto apart = run(top(R"("body__stem:red OR body__plain:blue")", R"({"fields":["body"]})"));
  ASSERT_OK(apart);
  bool foundB = false;
  for (int i = 0; i < apart->docList()->row_count; ++i) {
    if (apart->docList()->docs[(size_t)i].fields.at("id")->asString() == "b") {
      foundB = true;
      EXPECT_EQ((std::vector<std::string_view>{"<em>red</em>", "<em>blue</em>"}),
                tagged(*apart->docList(), (size_t)i, "body"));
    }
  }
  EXPECT_TRUE(foundB);
  auto byteWindows = run(R"({"query":"body__stem:red OR body__plain:blue","sort":"id asc",
      "fields":["id"],"document_format":"rows","highlight":{"max_fragments":1,"fragment_size":6}})");
  ASSERT_OK(byteWindows);
  auto& page = *byteWindows->docList();
  ASSERT_EQ(4, page.row_count);
  ASSERT_EQ("c", page.docs[2].fields.at("id")->asString());
  ASSERT_EQ("d", page.docs[3].fields.at("id")->asString());
  EXPECT_EQ((std::vector<std::string_view>{"<em>red</em> <em>blue</em>"}), tagged(page, 2, "body"));
  EXPECT_EQ((std::vector<std::string_view>{"<em>red</em>"}), tagged(page, 3, "body"));

  auto single = top(R"("body__plain:blue")");
  HighlightPathStats stats;
  auto variant = run(single, stats);
  ASSERT_OK(variant);
  EXPECT_EQ(1u, stats.count(HighlightPath::POSTINGS));
  EXPECT_EQ(3u, stats.count(HighlightPath::NO_ENTRY));
  expectWhole(single, *variant->docList());

  auto duplicate = run(top(R"("body__stem:absent")", R"({"fields":["body","body__stem"]})"));
  EXPECT_FALSE(duplicate->ok());
  EXPECT_NE(std::string::npos, duplicate->errorMsg().find("body__stem"));
}

TEST_F(HighlighterTest, wholePartsAndEscapingSourceBackedText) {
  SchemaBuilder b;
  b.storedResource(Postings::SOURCE_RESOURCE);
  b.storedResource(Postings::STORED_DEFAULT_RESOURCE).stored_copy = false;
  auto& body = b.field("body_w");
  body.parent = "_w";
  body.multi = api::FieldDef::MultiMode::ARRAY;
  b.analyzer(body, "unicode_word", {"nfkc_cf"});
  static const api::AnalyzerComponent charFilters[] = {{.name = "html_strip", .params = {}}};
  body.analyzer->char_filters = charFilters;
  b.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "body_w", vecs("absent", "<b>Red</b> & \" ' >")),
                           UpdateMessage::COMMIT).success);
  auto runHighlight = [&](std::string_view opts) { return run(top(R"("body_w:red")", opts)); };
  auto escaped = runHighlight(R"({"max_fragments":0})");
  ASSERT_OK(escaped);
  EXPECT_EQ((std::vector<std::string_view>{"&lt;b&gt;<em>Red</em>&lt;/b&gt; &amp; &quot; &#39; &gt;"}),
            tagged(*escaped->docList()));
  auto raw = runHighlight(R"({"escape_html":false,"pre_tag":"[","post_tag":"]"})");
  ASSERT_OK(raw);
  EXPECT_EQ((std::vector<std::string_view>{"<b>[Red]</b> & \" ' >"}), tagged(*raw->docList()));
  auto emptyTags = runHighlight(R"({"escape_html":false,"pre_tag":"","post_tag":""})");
  ASSERT_OK(emptyTags);
  EXPECT_EQ((std::vector<std::string_view>{"<b>Red</b> & \" ' >"}), tagged(*emptyTags->docList()));
  auto parts = runHighlight(R"({"format":"parts"})");
  ASSERT_OK(parts);
  const auto* highlights = field(*parts->docList(), 0, "body_w");
  ASSERT_NE(nullptr, highlights);
  const auto& fragment = std::get<api::Map>(std::get<api::ArrVal>(highlights->kind).v[0].kind).fields;
  EXPECT_EQ(1, fragment.at("value")->asInt());
  EXPECT_EQ(0, fragment.at("start")->asInt());
  const auto& p = std::get<api::ArrStr>(fragment.at("parts")->kind).v;
  EXPECT_EQ((std::vector<std::string_view>{"<b>", "Red", "</b> & \" ' >"}), std::vector(p.begin(), p.end()));
  auto json = renderSearchResponseBody(parts->responses.front()->proto);
  EXPECT_NE(std::string::npos, json.find(R"("parts":["<b>","Red")")) << json;
}

TEST_F(HighlighterTest, partsStartsCountCodePointsInEachValue) {
  SchemaBuilder b;
  auto& body = b.field("body_w");
  body.parent = "_w";
  body.multi = api::FieldDef::MultiMode::ARRAY;
  b.set(helper.collection());
  const std::string prefix = "\xc3\xa9\xe6\x97\xa5\xf0\x9f\x98\x80 ";
  for (bool rareFirst : {true, false}) {
    auto id = rareFirst ? "first" : "second";
    auto first = rareFirst ? "fox" : "red";
    auto second = rareFirst ? "red" : "fox";
    ASSERT_TRUE(helper.index(flatdoc("id", id, "body_w",
        vecs(prefix + first + " " + prefix + second + " " + prefix + "red", "absent", prefix + "red")),
        UpdateMessage::COMMIT).success);
    auto query = std::format(R"Q("id:{} AND (body_w:red OR body_w:fox)")Q", id);
    struct Expected { int value, start; std::string_view match; };
    auto expect = [&](int maxFragments, std::initializer_list<Expected> expected) {
      auto opts = std::format(R"({{"format":"parts","fragment_size":1,"max_fragments":{}}})", maxFragments);
      auto req = run(top(query, opts));
      ASSERT_OK(req);
      const auto* highlights = field(*req->docList(), 0, "body_w");
      ASSERT_NE(nullptr, highlights);
      auto fragments = std::get<api::ArrVal>(highlights->kind).v;
      ASSERT_EQ(expected.size(), fragments.size());
      size_t i = 0;
      for (auto [value, start, match] : expected) {
        const auto& fragment = std::get<api::Map>(fragments[i++].kind).fields;
        EXPECT_EQ(value, fragment.at("value")->asInt());
        EXPECT_EQ(start, fragment.at("start")->asInt());
        auto parts = std::get<api::ArrStr>(fragment.at("parts")->kind).v;
        EXPECT_EQ((std::vector<std::string_view>{"", match, ""}), std::vector(parts.begin(), parts.end()));
      }
    };
    expect(1, {{0, rareFirst ? 4 : 12, "fox"}});
    expect(4, {{0, 4, first}, {0, 12, second}, {0, 20, "red"}, {2, 4, "red"}});
  }
}

TEST_F(HighlighterTest, phraseAcrossValues) {
  SchemaBuilder b;
  auto& body = b.field("body_w");
  body.parent = "_w";
  body.multi = api::FieldDef::MultiMode::ARRAY;
  std::pmr::monotonic_buffer_resource wire;
  ASSERT_TRUE(api::read_json(body.analyzer.emplace(),
      R"({"tokenizer":"whitespace","filters":[{"name":"stop","params":{"words":["the"]}}]})", wire));
  b.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "body_w", vecs("new", "", "york", "train")),
      flatdoc("id", "b", "body_w", vecs("new the", "", "york"))}, UpdateMessage::COMMIT).success);
  for (int slop : {199, 200, 201}) {
    auto req = run(std::format(R"({{"sort":"id asc","fields":["id"],"document_format":"rows",
      "highlight":{{"query":{{"phrase":{{"field":"body_w","text":"new york","slop":{}}}}},
                    "max_fragments":0}}}})", slop));
    ASSERT_OK(req);
    ASSERT_EQ(2, req->docList()->row_count);
    using Strings = std::vector<std::string_view>;
    EXPECT_EQ((slop >= 200 ? Strings{"<em>new</em>", "<em>york</em>"} : Strings{}), tagged(*req->docList()));
    EXPECT_EQ((slop >= 201 ? Strings{"<em>new</em> the", "<em>york</em>"} : Strings{}), tagged(*req->docList(), 1));
  }
}

TEST_F(HighlighterTest, fittedTermsAndRejectedValue) {
  std::string longWord(2000, 'x');
  auto schema = [&](api::FieldDef::LongTerms policy) {
    SchemaBuilder b;
    auto& body = b.field("body_w");
    body.parent = "_w";
    body.long_terms = policy;
    body.multi = api::FieldDef::MultiMode::ARRAY;
    body.defaults.emplace().search = "self";
    auto& variant = b.variant(body, "ok");
    variant.parent = "_w";
    variant.long_terms = api::FieldDef::LongTerms::TRUNCATE;
    b.set(helper.collection());
  };
  schema(api::FieldDef::LongTerms::TRUNCATE);
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "body_w", vecs("one", "two " + longWord, "three")),
                           UpdateMessage::COMMIT).success);
  auto fit = run(top("\"body_w:" + longWord + "\""));
  ASSERT_OK(fit);
  auto texts = tagged(*fit->docList());
  ASSERT_EQ(1u, texts.size());
  EXPECT_NE(std::string_view::npos, texts.front().find("<em>" + longWord + "</em>"));
  schema(api::FieldDef::LongTerms::REJECT);
  auto req = run(R"({"fields":["id"],"document_format":"rows",
     "highlight":{"query":"body_w:one OR body_w:two OR body_w:three"}})");
  ASSERT_OK(req);
  EXPECT_EQ((std::vector<std::string_view>{"<em>one</em>", "<em>three</em>"}), tagged(*req->docList()));

  auto barrier = run(R"({"fields":["id"],"document_format":"rows","highlight":{"format":"parts",
    "max_fragments":0,"query":{"boolean":{"optional":[
      {"phrase":{"field":"body_w","text":"one three","slop":300}},
      {"phrase":{"field":"body_w","text":"one two","slop":100}},"body_w__ok:two"]}}}})");
  ASSERT_OK(barrier);
  auto* value = field(*barrier->docList(), 0, "body_w");
  ASSERT_NE(nullptr, value);
  auto pieces = std::get<api::ArrVal>(value->kind).v;
  ASSERT_EQ(1u, pieces.size());
  const auto& piece = std::get<api::Map>(pieces.front().kind).fields;
  EXPECT_EQ(1, piece.at("value")->asInt());
  auto parts = std::get<api::ArrStr>(piece.at("parts")->kind).v;
  ASSERT_EQ(3u, parts.size());
  EXPECT_EQ("two", parts[1]);

}

TEST_F(HighlighterTest, fusionCollapseOffsetAndNullColumns) {
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "1", "body_w", "red lower", "group_s", "same", "rank_i", 1),
      flatdoc("id", "2", "body_w", "blue head", "group_s", "same", "rank_i", 2),
      flatdoc("id", "3", "body_w", "green", "group_s", "other", "rank_i", 3)}, UpdateMessage::COMMIT).success);
  auto unionPage = run(R"({"ops":{"f":{"fusion":{"rrf":{},"sources":{
      "red":{"query":"body_w:red"},"blue":{"query":"body_w:blue"}},"fields":["id"],
      "document_format":"rows","highlight":{}}}}})");
  ASSERT_OK(unionPage);
  auto* unionList = unionPage->docList("f");
  ASSERT_EQ(2, unionList->row_count);
  for (size_t row = 0; row < 2; ++row) {
    EXPECT_EQ((std::vector<std::string_view>{unionList->docs[row].fields.at("id")->asString() == "1"
        ? "<em>red</em> lower" : "<em>blue</em> head"}), tagged(*unionList, row));
  }

  auto fusion = run(R"({"ops":{"f":{"fusion":{"rrf":{},"sources":{
      "red":{"query":"body_w:red"},"blue":{"query":"body_w:blue"},"disabled":{"highlight":{}}},
      "weights":{"disabled":0},"collapse":{"field":"group_s","head_sort":"rank_i desc"},
      "fields":["id"],"document_format":"rows","highlight":{}}}}})");
  ASSERT_OK(fusion);
  auto* list = fusion->docList("f");
  ASSERT_EQ(1, list->row_count);
  EXPECT_EQ("2", list->docs[0].fields.at("id")->asString());
  EXPECT_EQ((std::vector<std::string_view>{"<em>blue</em> head"}), tagged(*list));

  auto collapse = run(R"({"query":"body_w:red OR body_w:blue","sort":"rank_i asc",
      "collapse":{"field":"group_s","head_sort":"rank_i desc"},"fields":["id"],
      "document_format":"rows","highlight":{}})");
  ASSERT_OK(collapse);
  EXPECT_EQ("2", collapse->docList()->docs[0].fields.at("id")->asString());
  EXPECT_EQ((std::vector<std::string_view>{"<em>blue</em> head"}), tagged(*collapse->docList()));

  auto streaming = run(R"({"sort":"id desc","offset":1,"batch_size":1,"fields":["id"],
      "document_format":"columns","highlight":{"query":"body_w:blue OR body_w:red"}})", -1);
  ASSERT_OK(streaming);
  ASSERT_GE(streaming->responses.size(), 2u);
  EXPECT_EQ(1, streaming->docList()->offset);
  EXPECT_EQ((std::vector<std::string_view>{"<em>blue</em> head"}), tagged(*streaming->docList()));
  const auto* second = streaming->responses[1]->proto.ops.at("q")->docList();
  EXPECT_EQ(2, second->offset);
  EXPECT_EQ((std::vector<std::string_view>{"<em>red</em> lower"}), tagged(*second));

  auto noMarks = run(R"({"fields":["id"],"document_format":"columns","highlight":{"query":"body_w:absent"}})");
  ASSERT_OK(noMarks);
  const auto* missing = noMarks->docList()->columns.find(column);
  ASSERT_NE(nullptr, missing);
  EXPECT_TRUE(std::get<api::ColVal>(missing->kind).v.front().isNull());
}

TEST_F(HighlighterTest, overrideScopeAndValidationWithNoHits) {
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "body_w", "red blue"), UpdateMessage::COMMIT).success);
  auto req = run(R"({"query":{"expr":"body_w:red","_name":"label"},"matched_queries":{},
      "highlight":{"query":{"expr":"body_w:blue","_name":"label"}},"fields":["id"],"document_format":"rows"})");
  ASSERT_OK(req);
  EXPECT_EQ((std::vector<std::string_view>{"red <em>blue</em>"}), tagged(*req->docList()));
  EXPECT_EQ("label", std::get<api::ArrStr>(req->docList()->docs[0].fields.at("_matched_queries_")->kind).v.front());

  auto rewritten = run(R"({"fields":["id"],"highlight":{"query":
      {"match_phrase_prefix":{"field":"body_w","text":"red blu"}}},"document_format":"rows"})");
  ASSERT_OK(rewritten);
  EXPECT_EQ((std::vector<std::string_view>{"<em>red</em> <em>blue</em>"}), tagged(*rewritten->docList()));

  auto browse = run(R"({"highlight":{},"fields":["id"],"document_format":"rows"})");
  ASSERT_OK(browse);
  EXPECT_EQ(nullptr, browse->docList()->docs[0].fields.find(column));
  for (auto [options, message] : {
      std::pair{R"({"max_fragments":-1})", "max_fragments"}, {R"({"max_fragments":101})", "max_fragments"},
      {R"({"fragment_size":0})", "fragment_size"}, {R"({"fragment_size":65537})", "fragment_size"},
      {R"({"format":"parts","escape_html":false})", "escape_html"}, {R"({"format":"parts","pre_tag":""})", "pre_tag"},
      {R"({"format":"parts","post_tag":""})", "post_tag"}, {R"({"fields":["body*"]})", "body*"},
      {R"({"fields":["id"]})", "id"}, {R"({"fields":["unknown"]})", "unknown"},
      {R"({"query":"missing:nope"})", "missing"}}) {
    SCOPED_TRACE(options);
    auto error = run(top(R"("body_w:absent")", options));
    EXPECT_FALSE(error->ok());
    EXPECT_NE(std::string::npos, error->errorMsg().find(message));
  }
  for (auto json : {
    R"({"ops":{"f":{"fusion":{"rrf":{},"sources":{"bad":{"highlight":{}}}}}}})",
    R"({"row_ops":{"bad":{"top_docs":{"highlight":{}}}}})"}) {
    auto error = run(json);
    EXPECT_FALSE(error->ok());
    EXPECT_NE(std::string::npos, error->errorMsg().find("highlight"));
  }
}

TEST_F(HighlighterTest, nestedViewDoesNotExposeChildMatchesOnParents) {
  nested_test::setSchema(helper.collection());
  CollectionHelper::UpdateBuilder request;
  nested_test::add(request, nested_test::DOCS[0]);
  request.commit();
  ASSERT_TRUE(helper.submit(request).success);
  auto req = run(R"({"ops":{
      "parents":{"top_docs":{"query":"items.note_w:red","fields":["id"],"document_format":"rows","highlight":{}}},
      "notes":{"domain":{"to":"items"},"top_docs":{"query":"note_w:red","fields":["color"],
               "document_format":"rows","highlight":{"fields":["note_w"]}}}}})");
  ASSERT_OK(req);
  EXPECT_EQ(nullptr, req->docList("parents")->docs[0].fields.find(column));
  EXPECT_EQ((std::vector<std::string_view>{"<em>red</em> child"}), tagged(*req->docList("notes"), 0, "note_w"));
}

TEST_F(HighlighterTest, vectorAndGeoClausesSupplyNoMarks) {
  SchemaBuilder b;
  auto& vector = b.field("emb_v");
  vector.type = api::FieldDef::FieldClass::VECTOR;
  vector.dims = 2;
  vector.metric = api::VectorMetric::L2;
  b.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "body_w", "red fox", "emb_v", std::vector<float>{1, 0},
      "loc_p", "0,0"), UpdateMessage::COMMIT).success);
  for (auto query : {
      R"({"knn":{"field":"emb_v","query":[1,0],"k":1,"exact":true}})",
      R"({"geo_box":{"field":"loc_p","min_lat":-1,"max_lat":1,"min_lon":-1,"max_lon":1}})"}) {
    auto req = run(top(query));
    ASSERT_OK(req);
    ASSERT_EQ(1, req->docList()->row_count);
    EXPECT_EQ(nullptr, req->docList()->docs[0].fields.find(column));
  }
}

TEST_F(HighlighterTest, patternCanCancelDuringAnalysis) {
  class StoppingPattern final : public Query, public TermPredicate {
    std::stop_source& stop;
    mutable int seen = 0;
  public:
    explicit StoppingPattern(std::stop_source& stop) : Query(QueryKind::TEST), stop(stop) {}
    bool accepts(std::string_view) const override {
      if (++seen == 1200) stop.request_stop();
      return true;
    }
    void visitImpl(QueryVisitor& visitor, Context&, float boost) const override {
      visitor.pattern("body_t", *this, boost, *this);
    }
    FilterKeyScope appendFilterKey(FilterKeyBuilder&, const FilterKeyContext&) const override {
      return FilterKeyScope::UNCACHEABLE;
    }
    Weight* createWeight(Context&, int32_t, float) override {
      throw std::logic_error("highlight predicate must not execute");
    }
    int tested() const { return seen; }
  };
  std::string text;
  for (int i = 0; i < 8192; ++i) text += "hit ";
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "body_t", text), UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto req = localReq(helper.getSearchEngine());
  req->schema = reader->schema();
  FieldResolver resolver(*req->schema);
  Query::Context context(req->requestPool, *reader);
  std::stop_source stop;
  StoppingPattern pattern(stop);
  req->control.bindCancellation(stop.get_token());
  auto hl = makeHighlighter(*req, resolver, {}, nullptr);
  HitDecorator::QuerySource source{&pattern, context};
  hl->bind({&source, 1});
  ASSERT_EQ(1u, hl->storedInputs().size());

  auto& postings = reader->segments()[0].postingsReader();
  auto* resource = postings.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
  ASSERT_NE(nullptr, resource);
  StoredFieldsReader stored(postings, *resource);
  ASSERT_TRUE(stored.readField(0, "body_t", [&](std::span<const std::string_view> values) {
    segdoc doc(0, 0);
    uint32_t row = 0;
    api::Val out;
    auto input = [&](size_t, uint32_t) { return values; };
    auto before = req->memoryTracker.bytes();
    EXPECT_THROW(hl->decorate({&doc, 1}, {&row, 1}, input, {&out, 1}, req->mr), RequestInterrupted);
    EXPECT_GE(pattern.tested(), 1200);
    EXPECT_LT(pattern.tested(), 8192);
    EXPECT_EQ(RequestControl::StopReason::EXTERNAL_STOP, req->control.latchedReason());
    EXPECT_EQ(before, req->memoryTracker.bytes());
  }));
}

TEST_F(HighlighterTest, randomizedPartsAndWitnesses) {
  std::mt19937 random(73261);
  struct Token { std::string_view term; size_t start, end; int position; };
  using Range = std::tuple<size_t, size_t, size_t>;
  using Values = std::vector<std::string>;
  std::vector<Values> bodies;
  std::vector<std::vector<std::vector<Token>>> tokens;
  std::vector<Doc> docs;
  const std::string_view words[] = {"red", "rust", "blue", "x", "<&", "\xE4\xB8\xAD"};
  for (int doc = 0; doc < 32; ++doc) {
    auto& values = bodies.emplace_back();
    auto& byValue = tokens.emplace_back();
    int position = 0;
    size_t n = 1 + random() % 3;
    for (size_t v = 0; v < n; ++v) {
      auto& text = values.emplace_back();
      auto& list = byValue.emplace_back();
      size_t length = 4 + random() % 24;
      for (size_t t = 0; t < length; ++t) {
        if (t) text += std::string(1 + random() % 3, ' ');
        auto word = words[random() % std::size(words)];
        size_t start = text.size();
        text += word;
        list.push_back({word, start, text.size(), position++});
      }
      position += TextFieldType::POSITION_INCREMENT_GAP;
    }
    docs.push_back(flatdoc("id", std::to_string(doc), "seq_i", doc, "body_w", values));
  }
  SchemaBuilder b;
  auto& body = b.field("body_w");
  body.parent = "_w";
  body.multi = api::FieldDef::MultiMode::ARRAY;
  b.set(helper.collection());
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  const std::string_view queries[] = {
      R"("body_w:red")", R"("body_w:ru*")", R"({"phrase":{"field":"body_w","text":"red blue"}})",
      R"({"phrase":{"field":"body_w","text":"red blue","slop":2}})"};
  auto escape = [](std::string_view input) {
    std::string out;
    for (char c : input) {
      if (c == '<') out += "&lt;";
      else if (c == '&') out += "&amp;";
      else out += c;
    }
    return out;
  };
  for (size_t kind = 0; kind < std::size(queries); ++kind) {
    SCOPED_TRACE(queries[kind]);
    auto request = [&](std::string_view options) {
      return run(std::format(R"({{"query":{},"sort":"seq_i asc","limit":-1,
          "fields":["seq_i"],"document_format":"rows","highlight":{}}})", queries[kind], options));
    };
    for (auto max : {0, 3}) {
      auto spec = [&](std::string_view extra) {
        return std::format(R"({{"max_fragments":{},"fragment_size":17{}}})", max, extra);
      };
      auto parts = request(spec(R"(,"format":"parts")"));
      auto taggedHtml = request(spec(""));
      auto taggedRaw = request(spec(R"(,"escape_html":false)"));
      ASSERT_OK(parts);
      ASSERT_OK(taggedHtml);
      ASSERT_OK(taggedRaw);
      const auto& list = *parts->docList();
      ASSERT_GT(list.row_count, 0);
      for (size_t row = 0; row < (size_t)list.row_count; ++row) {
        auto doc = (size_t)list.docs[row].fields.at("seq_i")->asInt();
        SCOPED_TRACE(doc);
        auto* result = field(list, row, "body_w");
        ASSERT_NE(nullptr, result);
        std::vector<std::string> html, raw;
        std::set<Range> actual, expected;
        for (const auto& fragment : std::get<api::ArrVal>(result->kind).v) {
          const auto& map = std::get<api::Map>(fragment.kind).fields;
          auto ordinal = (size_t)map.at("value")->asInt();
          ASSERT_LT(ordinal, bodies[doc].size());
          auto start = map.at("start")->asInt();
          ASSERT_GE(start, 0);
          std::string_view source = bodies[doc][ordinal];
          una::ranges::utf8_view chars(source);
          auto first = std::ranges::next(chars.begin(), (ptrdiff_t)start, chars.end());
          ASSERT_NE(first, chars.end());
          auto byteStart = (size_t)(first.begin() - source.begin());
          const auto& strings = std::get<api::ArrStr>(map.at("parts")->kind).v;
          ASSERT_EQ(1u, strings.size() % 2);
          std::string joined;
          auto& h = html.emplace_back();
          auto& r = raw.emplace_back();
          for (size_t j = 0; j < strings.size(); ++j) {
            auto piece = strings[j];
            bool mark = (j % 2) != 0;
            if (mark) {
              actual.emplace(ordinal, byteStart + joined.size(), byteStart + joined.size() + piece.size());
              h += "<em>";
              r += "<em>";
            }
            h += escape(piece);
            r += piece;
            if (mark) { h += "</em>"; r += "</em>"; }
            joined += piece;
          }
          EXPECT_EQ(joined, source.substr(byteStart, joined.size()));
        }
        auto htmlViews = tagged(*taggedHtml->docList(), row);
        auto rawViews = tagged(*taggedRaw->docList(), row);
        EXPECT_EQ(html, std::vector<std::string>(htmlViews.begin(), htmlViews.end()));
        EXPECT_EQ(raw, std::vector<std::string>(rawViews.begin(), rawViews.end()));
        for (size_t v = 0; v < tokens[doc].size(); ++v) {
          for (auto token : tokens[doc][v]) {
            bool witness = false;
            if (kind == 0) witness = token.term == "red";
            if (kind == 1) witness = token.term.starts_with("ru");
            if (kind >= 2 && (token.term == "red" || token.term == "blue")) {
              for (const auto& value : tokens[doc]) for (auto other : value) {
                if (other.term != (token.term == "red" ? "blue" : "red")) continue;
                int delta = token.term == "red" ? other.position - token.position : token.position - other.position;
                witness |= std::abs(delta - 1) <= (kind == 2 ? 0 : 2);
              }
            }
            if (witness) expected.emplace(v, token.start, token.end);
          }
        }
        ASSERT_FALSE(actual.empty());
        if (!max && kind < 3) EXPECT_EQ(expected, actual);
        else EXPECT_TRUE(std::ranges::includes(expected, actual));
      }
    }
  }
}

TEST_F(HighlighterTest, postingsWindowsMatchWholeText) {
  api::SchemaDef def;
  std::pmr::monotonic_buffer_resource arena;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{"id":"id","body":{"type":"text","multi":true,"stored":true,
    "analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf",{"name":"stop","params":{"words":["the"]}}]}}}})", arena));
  helper.collection().setSchema(Schema::fromProto(def));
  std::mt19937 rng(59023);
  std::string_view fillers[] = {"preamble ", "previous ", "the ", "quick ", "caf\xc3\xa9 ", "\xe6\x97\xa5 ", "&<> "};
  for (int segment = 0; segment < 2; ++segment) {
    for (int doc = 0; doc < 2; ++doc) {
      std::string first, second = "fox red red fox ";
      for (int i = 0; i < 255; ++i) first += "preamble ";
      first += "red fox "; // Positions 255 and 256.
      for (int i = 0; i < 3200; ++i) {
        first += i % 683 == 0 ? "red fox red fog rot " : fillers[rng() % std::size(fillers)];
        second += fillers[rng() % std::size(fillers)];
      }
      first += "red";
      auto id = std::to_string(2 * segment + doc);
      auto v = doc ? vecs(first, second) : vecs("", first, "", second);
      if (segment && doc) {
        v.clear(); // A long array with value spans but no interior anchors.
        for (size_t off = 0; off < first.size();) {
          size_t end = std::min(first.find(' ', off + 190), first.size());
          v.push_back(first.substr(off, end - off));
          off = end + 1;
        }
        v.emplace_back("red fox red red fox");
      }
      if (segment) v.back() += " extra";
      ASSERT_TRUE(helper.index(flatdoc("id", id, "body", v), doc ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT).success);
    }
  }
  ASSERT_TRUE(helper.index(flatdoc("id", "short", "body", vecs("red fox red red rot extra")), UpdateMessage::COMMIT).success);

  std::string_view queries[] = {
    R"("body:red")", R"("body:red OR body:extra OR body:neverpresent")",
    R"({"phrase":{"field":"body","text":"red fox"}})",
    R"({"phrase":{"field":"body","text":"red red","slop":2}})",
    R"({"phrase":{"field":"body","text":"red fox","slop":201}})",
    R"({"match_phrase_prefix":{"field":"body","text":"red fo"}})"};
  for (auto query : queries) {
    SCOPED_TRACE(query);
    for (auto [size, count, format] : {std::tuple{1, 1, "tagged"}, {5, 1, "parts"},
        {150, 3, "tagged"}, {2100, 5, "parts"}, {65536, 100, "tagged"}}) {
      auto json = top(query, std::format(R"({{"fragment_size":{},"max_fragments":{},"format":"{}"}})", size, count, format));
      HighlightPathStats stats;
      auto fast = run(json, stats);
      ASSERT_OK(fast);
      ASSERT_EQ(5, fast->docList()->row_count);
      EXPECT_EQ(4u, stats.count(HighlightPath::POSTINGS));
      EXPECT_EQ(1u, stats.count(HighlightPath::NO_ENTRY));
      EXPECT_GT(stats.buckets.load(), 0u);
      expectWhole(json, *fast->docList());
    }
  }
}

TEST_F(HighlighterTest, instantSynonymTargetsHighlightOnBothPaths) {
  api::SchemaDef schema;
  std::pmr::monotonic_buffer_resource arena;
  ASSERT_TRUE(api::read_json(schema, R"({"fields":{"body_w":{"type":"text","stored":true,
    "analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf",{"name":"stop","params":{"words":["of"]}}]}}}})", arena));
  helper.collection().updateSchema(schema, api::SchemaRequest_::Mode::SET);
  std::string filler;
  for (int i = 0; i < 3000; ++i) filler += "filler ";
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "body_w", filler + "sofa"),
      flatdoc("id", "2", "body_w", filler + "new york city"),
      flatdoc("id", "3", "body_w", filler + "united states of america"),
      flatdoc("id", "4", "body_w", filler + "wrong states united of america"),
      flatdoc("id", "5", "body_w", filler + "united states america")}, UpdateMessage::COMMIT).success);
  for (auto [text, target, marks] : {
      std::tuple{"couch", "sofa", "<em>sofa</em>"},
      {"nyc", "new york city", "<em>new</em> <em>york</em> <em>city</em>"},
      {"usa", "united states of america", "<em>united</em> <em>states</em> of <em>america</em>"},
      {"wrong", "united states of america", "<em>wrong</em> states united of america"}}) {
    SCOPED_TRACE(text);
    auto query = std::format(R"({{"instant_query":{{"q":"{}","fields":["body_w"],"prefix":false,
        "typos":false,"spacing":false,"proximity":false,"relax":false,"synonyms":[{{"from":"{}","to":"{}"}}]}}}})",
        text, text, target);
    auto json = top(query, R"({"fragment_size":80,"max_fragments":1})");
    HighlightPathStats stats;
    auto fast = run(json, stats);
    ASSERT_OK(fast);
    ASSERT_EQ(std::string_view(text) == "wrong" ? 2 : 1, fast->docList()->row_count);
    EXPECT_EQ((size_t)fast->docList()->row_count, stats.count(HighlightPath::POSTINGS));
    bool marked = false;
    for (int32_t row = 0; row < fast->docList()->row_count; ++row) {
      auto fragments = tagged(*fast->docList(), (size_t)row);
      ASSERT_EQ(1u, fragments.size());
      marked |= fragments.front().contains(marks);
    }
    EXPECT_TRUE(marked);
    expectWhole(json, *fast->docList());
  }
}

TEST_F(HighlighterTest, contextMarksInAdjacentBuckets) {
  std::string text;
  for (int i = 0; i < 255; ++i) text += "filler ";
  text += "a b" + std::string(20000, ' ');
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "body_w", text), UpdateMessage::COMMIT).success);
  auto json = top(R"("body_w:a OR body_w:b")", R"({"fragment_size":5,"max_fragments":1})");
  HighlightPathStats stats;
  auto fast = run(json, stats);
  ASSERT_OK(fast);
  EXPECT_EQ(1u, stats.count(HighlightPath::POSTINGS));
  EXPECT_EQ(2u, stats.buckets.load());
  EXPECT_EQ((std::vector<std::string_view>{"<em>a</em> <em>b</em>"}), tagged(*fast->docList()));
  expectWhole(json, *fast->docList());
}

TEST_F(HighlighterTest, stalePostingsSkipCheckpointAnalysis) {
  auto schema = [&](bool lower) {
    SchemaBuilder builder;
    auto& body = builder.field("body");
    body.type = api::FieldDef::FieldClass::TEXT;
    body.stored = true;
    if (lower) builder.analyzer(body, "whitespace", {"lowercase"});
    else builder.analyzer(body, "whitespace", {});
    builder.set(helper.collection());
  };
  schema(false);
  std::string text = "red ";
  for (int i = 0; i < 4000; ++i) text += "filler ";
  text += "blue BLUE";
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "body", text), UpdateMessage::COMMIT).success);
  schema(true);
  auto json = top(R"("body:red OR body:blue")", R"({"fragment_size":20,"max_fragments":2})");
  HighlightPathStats stats;
  auto fast = run(json, stats);
  ASSERT_OK(fast);
  EXPECT_EQ(1u, stats.count(HighlightPath::MISMATCH));
  EXPECT_EQ(0u, stats.buckets.load());
  expectWhole(json, *fast->docList());
  EXPECT_EQ(2u, tagged(*fast->docList(), 0, "body").size());
}

TEST_F(HighlighterTest, postingsAvailabilityFallbacks) {
  SchemaBuilder schema;
  auto& field = schema.field("plain");
  field.type = api::FieldDef::FieldClass::TEXT;
  field.stored = true;
  field.index_options = api::FieldDef::IndexOptions::DOCS;
  schema.set(helper.collection());
  std::string text = "red fox" + std::string(17000, ' ');
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "plain", text), UpdateMessage::COMMIT).success);
  for (auto [json, path] : {
      std::pair(top(R"("plain:red")"), HighlightPath::NO_POSITIONS),
      {top(R"("id:one")", R"({"query":"plain:red"})"), HighlightPath::UNBOUND},
      {top(R"({"prefix":{"field":"plain","prefix":"re"}})"), HighlightPath::INELIGIBLE},
      {top(R"("plain:red")", R"({"max_fragments":0})"), HighlightPath::INELIGIBLE}}) {
    SCOPED_TRACE(json);
    HighlightPathStats stats;
    auto fast = run(json, stats);
    ASSERT_OK(fast);
    EXPECT_EQ(1u, stats.count(path));
    expectWhole(json, *fast->docList());
  }
}

TEST_F(HighlighterTest, markedPhrasesHighlightTheAcceptedValueOnBothPaths) {
  std::pmr::monotonic_buffer_resource mr;
  api::SchemaDef schema;
  ASSERT_TRUE(api::read_json(schema, R"({"fields":{"body_w":{"type":"text","endpos":true,"multi":"array",
    "analyzer":{"tokenizer":"whitespace","filters":[{"name":"stop","params":{"words":["the"]}}]}}}})", mr));
  helper.collection().updateSchema(schema, api::SchemaRequest_::Mode::SET);
  std::string longValue = "red fox ";
  for (int i = 0; i < 3000; ++i) longValue += "padding ";
  longValue += "red fox the";
  ASSERT_TRUE(helper.index(flatdoc("id", "x", "body_w",
      std::vector<std::string>{"red fox", longValue, "red fox the"}),
      UpdateMessage::COMMIT).success);
  for (auto query : {
      R"({"phrase":{"field":"body_w","text":"red fox the\u0003"}})",
      R"({"match_phrase_prefix":{"field":"body_w","text":"red fo the\u0003"}})"}) {
    auto json = top(query, R"({"max_fragments":3,"fragment_size":54})");
    HighlightPathStats stats;
    auto fast = run(json, stats);
    ASSERT_OK(fast);
    ASSERT_EQ(1, stats.rows[(size_t)HighlightPath::POSTINGS].load());
    const auto excerpts = tagged(*fast->docList());
    ASSERT_EQ(2, excerpts.size());
    for (auto excerpt : excerpts) {
      EXPECT_TRUE(excerpt.contains("<em>red</em> <em>fox</em> the")) << excerpt;
    }
    expectWhole(json, *fast->docList());
  }
}

TEST_F(HighlighterTest, checkpointsFallBackAfterMultiBecomesSingle) {
  SchemaBuilder schema;
  auto& body = schema.field("body_w");
  body.parent = "_w";
  body.multi = api::FieldDef::MultiMode::ARRAY;
  schema.set(helper.collection());
  std::string first = "red " + std::string(17000, ' ');
  // Committed values would refuse the change to a single-valued field.
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "body_w", vecs(first, "blue"))).success);
  body.multi = api::FieldDef::MultiMode::SINGLE;
  schema.set(helper.collection());
  helper.commit();

  for (auto fields : {R"(["id"])", R"(["id","body_w"])"}) {
    SCOPED_TRACE(fields);
    auto req = run(std::format(R"({{"query":"body_w:red","fields":{},"highlight":{{}},"document_format":"rows"}})", fields));
    EXPECT_OK(req);
    if (!req->ok()) continue;
    ASSERT_EQ(1, req->docList()->row_count);
    EXPECT_EQ((std::vector<std::string_view>{"<em>red</em>"}), tagged(*req->docList()));
    EXPECT_EQ(std::string_view(fields).find("body_w") != std::string_view::npos,
              req->docList()->docs[0].fields.contains("body_w"));
  }
}

TEST_F(HighlighterTest, postingOutsideCheckpointSpanFallsBack) {
  std::string text = "green red" + std::string(17000, ' ');
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "body_w", text), UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto req = localReq(helper.getSearchEngine());
  req->schema = reader->schema();
  FieldResolver resolver(*req->schema);
  Query::Context context(req->requestPool, *reader);
  TermQuery query("body_w", "red");
  context.createRootWeight(query, Query::NEED_SCORES);
  auto highlighter = makeHighlighter(*req, resolver, {}, nullptr);
  HitDecorator::QuerySource source{&query, context};
  highlighter->bind({&source, 1});
  ASSERT_EQ(2u, highlighter->storedInputs().size());
  std::string entry;
  PositionCheckpoints::encode(std::array<uint32_t, 1>{1}, {}, entry);
  std::string_view inputs[] = {text, entry};
  auto stored = [&](size_t input, uint32_t) { return std::span(inputs).subspan(input, 1); };
  segdoc doc(0, 0);
  uint32_t row = 0;
  api::Val out;
  HighlightPathStats stats;
  SearchOverridesGuard observe(highlightPathStats);
  highlightPathStats = &stats;
  highlighter->decorate({&doc, 1}, {&row, 1}, stored, {&out, 1}, req->mr);
  EXPECT_EQ(1u, stats.count(HighlightPath::GAP));
  EXPECT_FALSE(out.isNull());
}

TEST_F(HighlighterTest, cachedPostingsStayBoundThroughDecoration) {
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "body_w", std::string(17000, ' ') + "red fox red fox"),
                           UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  for (bool phrase : {true, false}) {
    auto counts = std::make_shared<StrictStorageCounters>();
    StrictDirectory dir(std::shared_ptr<Directory>(writer, &writer->dir), counts, StrictWholeFiles::DENY);
    auto reader = std::make_shared<IndexReader>(dir, snapshot);
    std::atomic<bool> retrieving = false;
    std::atomic<size_t> extra = 0;
    Signal::listen("retrievalBatch", [&](void*, void*, void*) -> void* { retrieving = true; return nullptr; });
    counts->observeChecks([&](std::string_view, ReadExtent, PartKind kind) {
      if (retrieving && (kind == PartKind::DOCS || kind == PartKind::POSITIONS || kind == PartKind::TERM_BLOCKS ||
                        kind == PartKind::TERM_TRIE || kind == PartKind::TERM_OFFSETS)) ++extra;
    });
    auto clear = scope_guard([&] { Signal::unlisten("retrievalBatch"); counts->observeChecks({}); });
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    auto query = phrase ? R"({"phrase":{"field":"body_w","text":"red fox"}})" : R"("body_w:red")";
    auto json = std::format(R"({{"query":{},"highlight":{{}},"fields":["body_w"],"document_format":"rows"}})", query);
    parseQueryRequest(json, req->rawRequest(), req->mr);
    HighlightPathStats stats;
    SearchOverridesGuard observe(highlightPathStats);
    highlightPathStats = &stats;
    req->collection("main").execute(1);
    ASSERT_OK(req);
    ASSERT_EQ(1, req->docList()->row_count);
    EXPECT_TRUE(retrieving);
    EXPECT_GT(counts->sourceReads(), 0u);
    EXPECT_EQ(0u, extra.load());
    EXPECT_EQ(1u, stats.count(phrase ? HighlightPath::POSTINGS : HighlightPath::UNBOUND));
    EXPECT_EQ(1u, tagged(*req->docList()).size());
  }
}

TEST_F(HighlighterTest, analysisEstimateCountsAgainstRequestMemory) {
  std::string text = "hit " + std::string(256 * 1024, ' ');
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "body_t", text), UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  forcedRequestMemoryMaxBytes = 480 * 1024;
  auto req = run(R"({"query":"body_t:hit","fields":["id"],"highlight":{"query":"body_t:absent"}})");
  EXPECT_EQ("request_memory_exceeded", req->errorCode()) << req->errorMsg();
  EXPECT_NE(std::string::npos, req->errorMsg().find("highlight analysis")) << req->errorMsg();
}

class HighlighterGrpcTest : public GrpcLuxirTest {};

TEST_F(HighlighterGrpcTest, optionalScalarPresenceAndUnknownFormat) {
  CollectionHelper helper;
  SchemaBuilder b;
  auto& body = b.field("body_w");
  body.parent = "_w";
  body.multi = api::FieldDef::MultiMode::ARRAY;
  b.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "body_w",
      vecs("\xc3\x89" "arlier sentence.    <red>", "<red> a", "b <red>", "<red>")), UpdateMessage::COMMIT).success);
  for (int mode : {0, 1, 2, 3}) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").allQuery().fields({"id"})
        .documentFormat(api::DocFormat::ROWS).rawOp();
    auto* spec = api::build::allocMessage<api::Highlight>(req->mr);
    auto* query = api::build::allocMessage<api::Query>(req->mr);
    query->kind.emplace<api::ExprQuery>().q = "body_w:\"<red>\"";
    spec->query = query;
    spec->escape_html = false;
    spec->max_fragments = 0;
    spec->fragment_size = 5;
    spec->pre_tag = "";
    spec->post_tag = "!";
    if (mode == 1) spec->format = api::Highlight::Format::PARTS;
    if (mode == 2) spec->format = (api::Highlight::Format)123;
    if (mode == 3) {
      spec->format = api::Highlight::Format::PARTS;
      spec->max_fragments = 1;
      spec->escape_html.reset();
      spec->pre_tag.reset();
      spec->post_tag.reset();
    }
    std::get<api::TopDocs>(top.kind).highlight = spec;
    grpc::ClientContext context;
    HppClientReaderWriter<api::SearchRequest, api::SearchResponse> stream(getChannel().get(), rpc::Search, &context);
    ASSERT_TRUE(stream.Write(req->proto));
    ASSERT_TRUE(stream.WritesDone());
    Reply<api::SearchResponse> reply;
    ASSERT_TRUE(stream.Read(&reply));
    if (!mode) {
      ASSERT_FALSE(reply.msg.error) << reply.msg.error->message;
      EXPECT_EQ((std::vector<std::string_view>{"\xc3\x89" "arlier sentence.    <red>!", "<red>! a", "b <red>!", "<red>!"}),
                tagged(*reply.msg.ops.at("q")->docList()));
    } else if (mode == 3) {
      ASSERT_FALSE(reply.msg.error) << reply.msg.error->message;
      auto* result = field(*reply.msg.ops.at("q")->docList(), 0, "body_w");
      ASSERT_NE(nullptr, result);
      auto fragments = std::get<api::ArrVal>(result->kind).v;
      ASSERT_EQ(1u, fragments.size());
      const auto& fragment = std::get<api::Map>(fragments.front().kind).fields;
      EXPECT_EQ(0, fragment.at("value")->asInt());
      EXPECT_EQ(21, fragment.at("start")->asInt());
      auto parts = std::get<api::ArrStr>(fragment.at("parts")->kind).v;
      EXPECT_EQ((std::vector<std::string_view>{"", "<red>", ""}), std::vector(parts.begin(), parts.end()));
    } else {
      ASSERT_TRUE(reply.msg.error);
      EXPECT_NE(std::string_view::npos, reply.msg.error->message.find("highlight.format"));
    }
    EXPECT_FALSE(stream.Read(&reply));
    EXPECT_TRUE(stream.Finish().ok());
  }
}

} // namespace
} // namespace luxir::test
