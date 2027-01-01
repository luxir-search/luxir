// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Behavior tests for the simple_query arm end-to-end: request envelope
// validation, lowering through ProtobufQueryParser/QueryBuilder, match
// behavior over a real index, and the warnings channel on the response.

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <map>
#include <random>
#include <ranges>
#include <set>

#include "luxir/query/SimpleQueryInput.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/FilterCache.h"
#include "luxir/util/Signal.h"
#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace std;
using namespace luxir;
using namespace luxir::test;

using Operator = luxir::api::Match_::Operator;

class SimpleQueryTest : public LuxirTest {
public:
  CollectionHelper helper{"main"};

  void SetUp() override {
    helper.index(flatdoc("id", "d1", "title_un", "Blade Runner",
                         "body_un", "a replicant story", "tag_s", "scifi"),
                 UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d2", "title_un", "The Running Man",
                         "body_un", "arnold runs fast", "tag_s", "action"),
                 UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d3", "title_un", "Bladed Weapons",
                         "body_un", "swords and knives", "tag_s", "scifi"),
                 UpdateMessage::COMMIT);
  }


  // run q over the given fields; returns doc ids (empty on error)
  std::vector<Doc> search(std::string_view q, std::initializer_list<std::string> fields,
                          std::function<void(luxir::api::SimpleQuery&)> tweak = {}) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.simpleQuery(q, fields).fields({"id"}).limit(-1);
    if (tweak) {
      tweak(std::get<luxir::api::SimpleQuery>(cur.rawQuery().kind));
    }
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->getDocs();
  }

  static bool hasId(const std::vector<Doc>& docs, std::string_view id) {
    return containsDoc(docs, flatdoc("id", std::string(id)));
  }
};

TEST_F(SimpleQueryTest, bareWordsOverFields) {
  // OR semantics: any clause may match; scores sum across fields
  auto docs = search("blade story", {"title_un", "body_un"});
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "d1"));

  docs = search("blade swords", {"title_un", "body_un"});
  EXPECT_EQ(2u, docs.size());  // d1 (blade), d3 (swords)
}

TEST_F(SimpleQueryTest, mustAndMustNot) {
  auto docs = search("+running +man", {"title_un"});
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "d2"));

  // '-' is a unary prohibition that RESTRICTS even under the default OR
  // (classic QueryParser): scifi-tagged docs minus those with "blade" in the
  // title leaves d3 (d1 is excluded)
  docs = search("tag_s:scifi -blade", {"title_un"});
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "d3"));

  // a purely negative query is "everything except": all docs minus title:blade
  docs = search("-blade", {"title_un"});
  EXPECT_EQ(2u, docs.size());  // d2, d3
  EXPECT_FALSE(hasId(docs, "d1"));
}

TEST_F(SimpleQueryTest, fieldedTermStaysOnField) {
  auto docs = search("tag_s:scifi", {"title_un"});
  EXPECT_EQ(2u, docs.size());

  // unknown field name degrades to literal text against the fields: no error
  docs = search("price:10", {"title_un", "body_un"});
  EXPECT_EQ(0u, docs.size());
}

TEST_F(SimpleQueryTest, numericFieldExactMatch) {
  // popularity:10 style: field:value on a numeric column is an exact match
  // (a degenerate [10,10] range), lowered to a NumericPredicateQuery
  helper.index(flatdoc("id", "n1", "title_un", "alpha", "pop_i", "10"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "n2", "title_un", "beta", "pop_i", "20"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "n3", "title_un", "gamma", "pop_i", "10"), UpdateMessage::COMMIT);

  auto docs = search("pop_i:10", {"title_un"});
  EXPECT_EQ(2u, docs.size());
  EXPECT_TRUE(hasId(docs, "n1"));
  EXPECT_TRUE(hasId(docs, "n3"));

  // a quoted value is the same exact match (quotes are just delimiters)
  EXPECT_EQ(2u, search("pop_i:\"10\"", {"title_un"}).size());

  // combines with text clauses like any other leaf
  docs = search("pop_i:10 +alpha", {"title_un"});
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "n1"));

  EXPECT_TRUE(search("alpha pop_i:20", {"title_un"}).empty());
  docs = search("alpha pop_i:*", {"title_un"});
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "n1"));
}

TEST_F(SimpleQueryTest, nameWithoutAValue) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "shoe", "title_un", "shoes", "brand_s", "Acme"),
                              flatdoc("id", "brand", "title_un", "brand")}, UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  auto& top = req->collection("main").topDocs("q").fields({"id"}).limit(-1);
  ASSERT_TRUE(api::read_json(top.rawQuery(), R"({"simple_query":{"q":"shoes brand:",
      "fields":["title_un"],"qualifiers":{"brand":{"fields":["brand_s"]}}}})", top.mr()));
  req->execute();
  ASSERT_OK(req);
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "shoe"));
  EXPECT_TRUE(req->hasWarning("qualifier_without_value"));
}

TEST_F(SimpleQueryTest, numericFieldSyntaxDegradesWithWarning) {
  // wildcard/fuzzy have no numeric meaning, and a non-numeric value cannot be
  // a numeric query: both degrade to text (matching nothing over the text
  // fields here) and declare why, rather than failing the request
  auto run = [&](std::string_view q, std::string_view warnCode) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").simpleQuery(q, {"title_un"}).fields({"id"}).limit(-1);
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_TRUE(req->hasWarning(warnCode)) << q;
  };
  run("pop_i:one*", "numeric_field_value");
  run("pop_i:10~1", "numeric_field_syntax");
  run("pop_i:abc", "numeric_field_value");
}

class SimpleQueryRangeTest : public SimpleQueryTest {
protected:
  LocalReqHandle query(std::string_view json, std::string_view text = {}, std::string_view zone = "UTC") {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").timeZone(zone).topDocs("q").fields({"id"}).limit(-1);
    std::string error;
    EXPECT_TRUE(api::read_json(top.rawQuery(), json, top.mr(), &error)) << error;
    if (auto* simple = std::get_if<api::SimpleQuery>(&top.rawQuery().kind)) simple->q = text;
    if (auto* instant = std::get_if<api::InstantQuery>(&top.rawQuery().kind)) instant->q = text;
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req;
  }

  static std::vector<std::string> ids(const LocalReqHandle& req) {
    std::vector<std::string> hits;
    for (const auto& doc : req->getDocs()) hits.push_back(std::get<std::string>(*find(doc, "id")));
    std::ranges::sort(hits);
    return hits;
  }

  LocalReqHandle box(const char* kind, std::string_view text, std::string_view zone = "UTC") {
    auto options = kind == std::string_view("instant_query") ? R"(,"relax":false,"prefix":false)" : "";
    return query(fmt::format(R"({{"{}":{{"fields":["title_w"],"qualifiers":["*"]{}}}}})", kind, options), text, zone);
  }
};

TEST_F(SimpleQueryRangeTest, numericRangesUseOneValue) {
  SchemaBuilder schema;
  auto& price = schema.field("cost");
  price.type = api::FieldDef::FieldClass::DECIMAL;
  price.scale = 2;
  schema.variant(price, "label").type = api::FieldDef::FieldClass::STRING;
  price.defaults.emplace().value = "label";
  schema.set(helper.collection());
  std::vector<Doc> docs;
  for (int64_t n : {-5, 0, 5, 19, 190, 1999}) {
    docs.push_back(flatdoc("id", std::to_string(n), "price_i", n, "price_f", (double)n, "price_d", (double)n,
                           "cost", std::to_string(n), "spans_is", std::vector<int64_t>{n}));
  }
  docs.push_back(flatdoc("id", "split", "spans_is", std::vector<int64_t>{1, 600}));
  docs.push_back(flatdoc("id", "max", "price_i", INT64_MAX));
  docs.push_back(flatdoc("id", "fraction", "price_f", 19.55, "price_d", 19.55, "cost", "19.55"));
  docs.push_back(flatdoc("id", "label", "code_s", "19.5a"));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  struct Case { std::string_view value, bounds; };
  for (const auto& [value, bounds] : std::initializer_list<Case>{
           {">5", R"(,"gt":"5")"}, {">=5", R"(,"gte":"5")"}, {"<5", R"(,"lt":"5")"},
           {"<=5", R"(,"lte":"5")"}, {"-5..5", R"(,"gte":"-5","lte":"5")"},
           {"5..", R"(,"gte":"5")"}, {"..5", R"(,"lte":"5")"}, {"5..*", R"(,"gte":"5")"},
           {"*..5", R"(,"lte":"5")"}, {"*..*", ""}}) {
    for (auto field : {"price_i", "price_f", "price_d", "cost"}) {
      auto text = fmt::format("{}:{}", field, value);
      SCOPED_TRACE(text);
      auto rangeField = field == std::string_view("cost") ? "cost__self" : field;
      auto wanted = ids(query(fmt::format(R"({{"range":{{"field":"{}"{}}}}})", rangeField, bounds)));
      ASSERT_FALSE(wanted.empty());
      for (auto kind : {"simple_query", "instant_query"}) EXPECT_EQ(wanted, ids(box(kind, text))) << kind;
    }
  }
  using Ids = std::vector<std::string>;
  auto window = ids(query(R"({"range":{"field":"spans_is","gte":"100","lte":"500"}})"));
  ASSERT_EQ((Ids{"190"}), window);
  for (auto kind : {"simple_query", "instant_query"}) {
    EXPECT_EQ(window, ids(box(kind, "spans_is:100..500")));
    EXPECT_EQ((Ids{"-5", "0", "1999", "max"}), ids(box(kind, "price_i:(<5 | >=1999)")));
    EXPECT_EQ((Ids{"19", "190", "1999", "max"}), ids(box(kind, "price_i:* -price_i:-5..5")));
    for (std::string_view field : {"price_i", "price_f", "price_d", "cost"}) {
      Ids expected{"19", "190", "1999"};
      if (field != "price_i") expected.push_back("fraction");
      EXPECT_EQ(expected, ids(box(kind, fmt::format("{}:19*", field)))) << kind << " " << field;
      if (field != "price_i") {
        EXPECT_EQ((Ids{"fraction"}), ids(box(kind, fmt::format("{}:19.5*", field)))) << kind << " " << field;
      }
    }
    EXPECT_EQ((Ids{"max"}), ids(box(kind, "price_i:922337203685477580*")));
    EXPECT_TRUE(ids(box(kind, "price_i:9223372036854775808*")).empty());
    EXPECT_EQ((Ids{"0"}), ids(box(kind, "price_i:0*")));
    auto reversed = box(kind, "price_i:100..5");
    EXPECT_TRUE(ids(reversed).empty());
    EXPECT_EQ(kind == std::string_view("simple_query"), reversed->hasWarning("range_reversed"));
  }
  for (auto text : {"price_i:5..oops", "price_i:\\>5", "price_i:0\\.\\.5", "price_i:0..\\*", "price_i:\"0..5\""}) {
    auto rejected = box("simple_query", text);
    EXPECT_TRUE(ids(rejected).empty()) << text;
    EXPECT_TRUE(rejected->hasWarning("numeric_field_value")) << text;
  }
  constexpr std::string_view aliases = R"({"simple_query":{"fields":["title_w"],
    "qualifiers":{"price":{"fields":["price_i","cost"]}}}})";
  EXPECT_EQ((Ids{"-5", "0", "5"}), ids(query(aliases, "price:-5..5")));
  constexpr std::string_view mixedPrefix = R"({"simple_query":{"fields":["title_w"],
    "qualifiers":{"price":{"fields":["price_i","price_d","code_s"],"filter":true}}}})";
  EXPECT_EQ((Ids{"19", "190", "1999", "fraction", "label"}), ids(query(mixedPrefix, "price:19*")));
  EXPECT_EQ((Ids{"fraction", "label"}), ids(query(mixedPrefix, "price:19.5*")));
  // Fields that cannot read the ends leave the range to the others.
  constexpr std::string_view mixed = R"({"simple_query":{"fields":["title_w"],
    "qualifiers":{"when":{"fields":["price_i","made_dt"]}}}})";
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "made", "made_dt", "2012-04-15")}, UpdateMessage::COMMIT).success);
  EXPECT_EQ((Ids{"made"}), ids(query(mixed, "when:2012-04..2012-05")));
  EXPECT_EQ((Ids{"1999", "made"}), ids(query(mixed, "when:1999..2012")));
}

TEST_F(SimpleQueryRangeTest, dateRangesUseCalendarWindows) {
  SchemaBuilder schema;
  auto& stamp = schema.field("stamp_ns");
  stamp.type = api::FieldDef::FieldClass::DATE;
  stamp.unit = api::FieldDef::DateUnit::NS;
  schema.set(helper.collection());
  std::vector<Doc> docs;
  for (auto [id, instant, day] : {
           std::tuple{"pre", "2011-12-31T23:59:59.999999999Z", "2011-12-31"},
           {"start", "2012-01-01T05:00:00Z", "2012-01-01"}, {"leap", "2012-02-29T12:00:00Z", "2012-02-29"},
           {"beforeDST", "2012-03-11T06:59:59.999999999Z", "2012-03-11"}, {"dst", "2012-03-11T07:00:00Z", "2012-03-11"},
           {"april", "2012-05-01T03:59:59.999999999Z", "2012-04-30"}, {"may", "2012-05-01T04:00:00Z", "2012-05-01"},
           {"dec", "2013-01-01T04:59:59.999999999Z", "2012-12-31"}, {"next", "2013-01-01T05:00:00Z", "2013-01-01"}}) {
    docs.push_back(flatdoc("id", id, "stamp_dt", instant, "stamp_ns", instant, "day_ld", day));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  constexpr auto zone = "America/New_York";
  struct Case { std::string_view value, bounds; };
  for (auto field : {"stamp_dt", "stamp_ns", "day_ld"}) {
    for (auto [text, bounds] : std::initializer_list<Case>{
             {"2012", R"(,"gte":"2012-01","lte":"2012-12")"}, {"\"2012\"", R"(,"gte":"2012-01","lte":"2012-12")"},
             {"2012-02", R"(,"gte":"2012-02","lte":"2012-02")"}, {"2012-02-29", R"(,"gte":"2012-02-29","lte":"2012-02-29")"},
             {">2012", R"(,"gt":"2012-12")"}, {">=2012", R"(,"gte":"2012-01")"},
             {"<2012", R"(,"lt":"2012-01")"}, {"<=2012", R"(,"lte":"2012-12")"}, {">2012-04", R"(,"gt":"2012-04")"},
             {"2012..2012-02", R"(,"gte":"2012-01","lte":"2012-02")"}, {"2012-04..2012", R"(,"gte":"2012-04","lte":"2012-12")"},
             {"2012..*", R"(,"gte":"2012-01")"}, {"..2012", R"(,"lte":"2012-12")"}, {"*..2012", R"(,"lte":"2012-12")"},
             {">12345", R"(,"gt":"12345")"}, {"<now-7d", R"(,"lt":"now-7d")"},
             {">=2012-04||+1M", R"(,"gte":"2012-04||+1M")"}}) {
      auto typed = fmt::format("{}:{}", field, text);
      SCOPED_TRACE(typed);
      auto wanted = ids(query(fmt::format(R"({{"range":{{"field":"{}"{}}}}})", field, bounds), {}, zone));
      ASSERT_FALSE(wanted.empty());
      for (auto kind : {"simple_query", "instant_query"}) EXPECT_EQ(wanted, ids(box(kind, typed, zone))) << kind;
    }
  }
  auto nanos = ids(query(R"({"range":{"field":"stamp_ns","gt":"2012-03-11T01:59:59.999999999","lte":"2012-03-11T03:00:00.000000000"}})", {}, zone));
  ASSERT_EQ((std::vector<std::string>{"dst"}), nanos);
  for (auto kind : {"simple_query", "instant_query"}) {
    EXPECT_EQ(nanos, ids(box(kind, "stamp_ns:2012-03-11T03:00:00.000000000..2012-03-11T03:00:00.000000000", zone)));
  }
}

TEST_F(SimpleQueryRangeTest, textAndStringKeepPunctuationAndFiltersCanUsePrefixes) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "ni1", "title_w", "a..b >5", "brand_s", ">5"),
                              flatdoc("id", "ni2", "title_w", "thriller", "brand_s", "thriller", "mix_i", 1),
                              flatdoc("id", "ni3", "title_w", "other", "brand_s", "thriller extra"),
                              flatdoc("id", "other", "title_w", "other", "brand_s", "1..2")}, UpdateMessage::COMMIT).success);
  using Ids = std::vector<std::string>;
  for (auto kind : {"simple_query", "instant_query"}) {
    EXPECT_EQ((Ids{"ni1"}), ids(box(kind, "title_w:a..b")));
    EXPECT_EQ((Ids{"ni1"}), ids(box(kind, "title_w:>5")));
    EXPECT_EQ((Ids{"ni1"}), ids(box(kind, "brand_s:>5")));
    EXPECT_EQ((Ids{"other"}), ids(box(kind, "brand_s:\"1..2\"")));
    auto options = kind == std::string_view("instant_query") ? R"(,"relax":false,"prefix":false)" : "";
    auto config = fmt::format(R"({{"{}":{{"fields":["title_w"],
        "qualifiers":{{"brand":{{"fields":["brand_s"],"filter":true}},"id":{{"filter":true}},
                       "mixed":{{"fields":["brand_s","mix_i"],"filter":true}}}}{}}}}})", kind, options);
    EXPECT_EQ((Ids{"ni2", "ni3"}), ids(query(config, "brand:thr*")));
    EXPECT_EQ((Ids{"ni1", "ni2", "ni3"}), ids(query(config, "id:ni*")));
    EXPECT_EQ((Ids{"other"}), ids(query(config, "mixed:1..2")));
    EXPECT_EQ((Ids{"ni2", "ni3"}), ids(query(config, "mixed:thr*")));
  }
}

TEST_F(SimpleQueryTest, phraseAndPrefix) {
  auto docs = search("\"blade runner\"", {"title_un"});
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "d1"));

  // phrase must not match reordered terms
  EXPECT_EQ(0u, search("\"runner blade\"", {"title_un"}).size());

  // last-token prefix, explicit: runn* matches runner/running/runs
  docs = search("runn*", {"title_un", "body_un"});
  EXPECT_EQ(2u, docs.size());  // d1 (runner), d2 (running, runs)
}

TEST_F(SimpleQueryTest, unicodePhraseDelimiters) {
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q")
      .simpleQuery("title_un:\u201Eblade runner\u201C~bad", {"body_un"}, {"title_un"})
      .fields({"id"}).limit(-1);
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "d1"));
  EXPECT_TRUE(req->hasWarning("phrase_slop_malformed"));

  docs = search("-\u00BBblade runner\"", {"title_un"});
  EXPECT_EQ(2u, docs.size());
  EXPECT_FALSE(hasId(docs, "d1"));
}

TEST_F(SimpleQueryTest, fuzzyTerm) {
  // "bladee" is one edit from both "blade" (deletion) and "bladed" (substitution)
  auto docs = search("bladee~1", {"title_un"});
  EXPECT_EQ(2u, docs.size());
  EXPECT_TRUE(hasId(docs, "d1"));
  EXPECT_TRUE(hasId(docs, "d3"));
}

TEST_F(SimpleQueryTest, operatorAndMinMatch) {
  // default operator AND: every clause must match
  auto docs = search("blade replicant", {"title_un", "body_un"},
                     [](luxir::api::SimpleQuery& sq) { sq.operator_ = Operator::AND; });
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "d1"));

  // min_match: at least 2 of 3 optional clauses
  docs = search("blade replicant swords", {"title_un", "body_un"},
                [](luxir::api::SimpleQuery& sq) { sq.min_match = 2; });
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "d1"));

  docs = search("replicant | arnold", {"title_un", "body_un"}, [](api::SimpleQuery& sq) {
    sq.operator_ = Operator::AND;
    sq.min_match = 2;
  });
  EXPECT_EQ(2u, docs.size());
  EXPECT_TRUE(hasId(docs, "d1"));
  EXPECT_TRUE(hasId(docs, "d2"));
}

TEST_F(SimpleQueryTest, pipeBindsTighterThanAnd) {
  auto ids = [&](std::string_view q) {
    std::string out;
    for (auto id : {"d1", "d2", "d3"}) {
      if (hasId(search(q, {"title_un", "body_un"},
                       [](luxir::api::SimpleQuery& sq) { sq.operator_ = Operator::AND; }), id)) out += id;
    }
    return out;
  };
  EXPECT_EQ("d1d2", ids("replicant | arnold a | the"));  // (replicant or arnold) and (a or the)
  EXPECT_EQ("d2", ids("replicant | arnold fast"));
  EXPECT_EQ("d1d2", ids("replicant | (arnold fast)"));
  EXPECT_EQ("d1", ids("replicant | -arnold blade"));
  EXPECT_EQ("d1d3", ids("replicant | -arnold | swords"));
}

TEST_F(SimpleQueryTest, qualifiersFilterAndSearch) {
  // ids with their score relative to the same word without the qualifier
  auto run = [&](std::string_view q) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q");
    std::string message;
    EXPECT_TRUE(api::read_json(top.rawQuery(), fmt::format(R"({{"simple_query":{{"q":"{}","fields":["title_un"],
        "qualifiers":{{"kind":{{"fields":["tag_s"],"filter":true}},"any":{{"fields":["body_un","title_un^2"]}},"has":{{"fields":["tag_s","body_un"]}},"words":{{"fields":["body_un"],"filter":true}}}}}}}})",
        q), top.mr(), &message)) << message;
    top.fields({"id"}).getScores().limit(-1);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::map<std::string, float> scores;
    if (!req->ok()) return scores;
    const auto& columns = req->docList()->columns;
    if (req->docList()->row_count == 0) return scores;  // and no columns
    const auto& ids = std::get<api::ColStr>(columns.at("id").kind).v;
    for (size_t i = 0; i < ids.size(); i++) {
      scores[std::string(ids[i])] = std::get<api::ColFloat>(columns.at("_score_").kind).v[i];
    }
    return scores;
  };
  using Scores = std::map<std::string, float>;
  float blade = run("blade").at("d1"), running = run("running").at("d2");
  EXPECT_GT(blade, 0.0f);
  EXPECT_EQ((Scores{{"d1", blade}}), run("blade running kind:scifi"));
  EXPECT_EQ((Scores{{"d1", blade}, {"d2", running}}), run("blade running -kind:nosuch"));
  EXPECT_EQ(Scores{}, run("blade kind:action"));
  EXPECT_EQ((Scores{{"d1", 0.0f}, {"d3", 0.0f}}), run("kind:scifi"));
  EXPECT_EQ((Scores{{"d1", blade}, {"d3", 0.0f}}), run("blade | kind:scifi"));
  EXPECT_EQ((Scores{{"d1", 2 * blade}}), run("any:blade"));
  EXPECT_EQ((Scores{{"d1", 2 * blade}}), run("any:(blade kind:(action | scifi))"));
  EXPECT_EQ((Scores{{"d1", 1.0f}, {"d2", 1.0f}, {"d3", 1.0f}}), run("has:*"));
  EXPECT_EQ(Scores{}, run("tag_s:scifi"));
  // An exact value: all terms of a word, the phrase of a quoted one.
  EXPECT_EQ((Scores{{"d3", 0.0f}}), run("words:knives-swords"));
  EXPECT_EQ(Scores{}, run(R"(words:\"knives swords\")"));
  EXPECT_EQ((Scores{{"d3", 0.0f}}), run(R"(words:\"swords and knives\")"));
}

// Every document that a combination of words and values can make, named by what
// it holds, against what the input asks for.
TEST_F(SimpleQueryTest, alternativesBesideFilters) {
  struct Has { bool dune, messiah, herbert, year, book; };
  std::map<std::string, Has> docs;
  for (int bits = 0; bits < 32; bits++) {
    Has has{(bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0, (bits & 8) != 0, (bits & 16) != 0};
    std::string title = fmt::format("{} {} {}", has.dune ? "dune" : "x", has.messiah ? "messiah" : "x", has.herbert ? "herbert" : "x");
    std::string id = fmt::format("{} {} {}", title, has.year ? 1965 : 2000, has.book ? "book" : "film");
    helper.index(flatdoc("id", id, "title_un", title, "year_i", has.year ? 1965 : 2000, "kind_s", has.book ? "book" : "film"),
                 bits == 31 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT);
    docs[id] = has;
  }
  auto check = [&](std::string_view q, Operator op, int minMatch, bool (*wanted)(const Has&)) {
    SCOPED_TRACE(fmt::format("{} min_match {}", q, minMatch));
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q");
    std::string message;
    EXPECT_TRUE(api::read_json(top.rawQuery(), fmt::format(R"({{"simple_query":{{"q":"{}","fields":["title_un"],"operator":"{}",
        "min_match":{},"qualifiers":{{"year_i":{{}},"year":{{"fields":["year_i"]}},"kind":{{"fields":["kind_s"],"filter":true}}}}}}}})",
        q, op == Operator::AND ? "and" : "or", minMatch), top.mr(), &message)) << message;
    top.fields({"id"}).limit(-1);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::set<std::string> found, want;
    if (req->docList()->row_count > 0) {
      for (auto id : std::get<api::ColStr>(req->docList()->columns.at("id").kind).v) found.emplace(id);
    }
    for (const auto& [id, has] : docs) {
      if (wanted(has)) want.insert(id);
    }
    EXPECT_EQ(want, found);
  };
  check("dune year_i:1965", Operator::OR, 0, [](const Has& d) { return d.dune && d.year; });
  // '+' under OR requires its operand, and the rest of the run only ranks.
  check("+dune | year:1965 herbert", Operator::OR, 0, [](const Has& d) { return d.dune; });
  check("year:1965 | +dune", Operator::OR, 0, [](const Has& d) { return d.dune; });
  check("+year:1965 | dune herbert", Operator::OR, 0, [](const Has& d) { return d.year; });
  check("+year:1965 | kind:book", Operator::OR, 0, [](const Has& d) { return d.year; });
  check("+dune | year:1965 herbert", Operator::AND, 0, [](const Has& d) { return (d.dune || d.year) && d.herbert; });
  // What only excludes values restricts as the values do.
  check("dune kind:(-film)", Operator::OR, 0, [](const Has& d) { return d.dune && d.book; });
  // A sign or a '|' before a name that is text is for the whole group.
  check("dune -nosuch:(messiah)", Operator::OR, 0, [](const Has& d) { return d.dune && !d.messiah; });
  check("dune | nosuch:(messiah herbert)", Operator::AND, 0, [](const Has& d) { return d.dune; });
  // A filter has no vote of its own, but it can give the one of its alternatives.
  check("dune | messiah", Operator::OR, 2, [](const Has& d) { return d.dune && d.messiah; });
  check("dune | year:1965 | messiah", Operator::OR, 2, [](const Has& d) { return d.dune || d.year || d.messiah; });
  check("dune | year:1965 herbert", Operator::OR, 2, [](const Has& d) { return (d.dune || d.year) && d.herbert; });
  check("dune | year:1965 messiah | kind:book", Operator::OR, 2,
        [](const Has& d) { return (d.dune || d.year) && (d.messiah || d.book); });
}

TEST_F(SimpleQueryTest, warningsRideTheResponse) {
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q")
      .simpleQuery("blade~9", {"title_un"})
      .fields({"id"}).limit(-1);
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_TRUE(req->hasWarning("fuzzy_clamped"));
  EXPECT_EQ(2u, req->getDocs().size());  // still served (blade, bladed): clamp-and-declare
}

TEST_F(SimpleQueryTest, minMatchNeverBindsToFieldExpansion) {
  // one user clause over two fields with min_match=2: it must not require
  // the term in BOTH fields (the expansion boolean is not a clause list),
  // and inapplicability is silent - it depends on what the user typed
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.simpleQuery("blade", {"title_un", "body_un"}).fields({"id"}).limit(-1);
  std::get<luxir::api::SimpleQuery>(cur.rawQuery().kind).min_match = 2;
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1u, req->getDocs().size());  // d1 matches via title alone
  EXPECT_TRUE(req->respWarnings().empty());
}

TEST_F(SimpleQueryTest, minMatchCountsMixedFieldTypeClauses) {
  // 2 of 3 clauses: an exact STRING match counts alongside analyzed TEXT ones
  auto docs = search("tag_s:scifi blade swords", {"title_un", "body_un"},
                     [](luxir::api::SimpleQuery& sq) { sq.min_match = 2; });
  EXPECT_EQ(2u, docs.size());
  EXPECT_TRUE(hasId(docs, "d1"));  // scifi + blade
  EXPECT_TRUE(hasId(docs, "d3"));  // scifi + swords
}

TEST_F(SimpleQueryTest, quotedValueOnStringFieldIsExactMatch) {
  // quoted text against an unanalyzed STRING field is one exact term - it
  // used to lower as a PhraseQuery and error the whole request
  helper.index(flatdoc("id", "d4", "title_un", "extra doc", "tag_s", "in stock"),
               UpdateMessage::COMMIT);
  auto docs = search("tag_s:\"in stock\"", {"title_un"});
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(hasId(docs, "d4"));
}

TEST_F(SimpleQueryTest, minMatchOnRequiredTopLevelIsSilentlyInapplicable) {
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  // '+runner' is a required clause, so the top level is not optional-only and
  // min_match cannot apply - that is user-input-contingent, so it costs no
  // warning
  cur.simpleQuery("blade +runner", {"title_un"}).fields({"id"}).limit(-1);
  std::get<luxir::api::SimpleQuery>(cur.rawQuery().kind).min_match = 2;
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1u, req->getDocs().size());  // both required terms: d1
  EXPECT_TRUE(req->respWarnings().empty());
}

// Text that a field refuses is searched as well as the fields allow.  It never
// fails the request, and it costs no warning.
TEST_F(SimpleQueryTest, typedTextNeverFails) {
  LuxirConfig config;
  config.search.multiterm_min_prefix_length = 3;
  LuxirNode node(config);
  CollectionHelper strict(node, "strict");
  auto arena = std::make_unique<std::pmr::monotonic_buffer_resource>();
  api::SchemaDef schema;
  std::string error;
  ASSERT_TRUE(api::read_json(schema, R"({"fields":{
      "title":{"type":"text","analyzer":"standard"}, "tags":{"type":"text","analyzer":"standard","index_options":"freqs"},
      "stored":{"type":"text","index_options":"freqs","stored_phrases":true},
      "sku":{"type":"string","long_terms":"reject"}, "short":{"type":"text","long_terms":"reject"},
      "code":{"type":"string","index":"none","column":true}, "count":{"type":"int"}, "price":{"type":"decimal","scale":2},
      "ip":{"type":"ip"}, "day":{"type":"date"}, "vec":{"type":"vector","dims":2}, "at":{"type":"geo_point"},
      "attrs":{"type":"flattened","long_terms":"reject"}, "sub":{"type":"nested"}, "sub.name":{"type":"text"}}})",
      *arena, &error)) << error;
  strict.collection().updateSchema(schema, api::SchemaRequest_::Mode::SET);
  strict.indexAll({flatdoc("id", "a", "title", "quick brown", "sku", "s1"),
                   flatdoc("id", "b", "title", "brown quick", "short", "quick", "stored", "brown quick"),
                   flatdoc("id", "c", "tags", "brown quick", "sku", "quick"),
                   flatdoc("id", "d", "title", "qu", "stored", "quick brown"),
                   flatdoc("id", "e", "title", "_version_ 1")}, UpdateMessage::COMMIT);
  std::string lengthy(300, 'x');
  auto run = [&](std::string q, std::string_view options, bool quiet, std::string_view kind = "simple_query") {
    for (size_t at; (at = q.find("LONG")) != std::string::npos;) q.replace(at, 4, lengthy);
    auto req = localReq(strict.getSearchEngine());
    auto& top = req->collection("strict").topDocs("q").fields({"id"}).limit(-1);
    EXPECT_TRUE(api::read_json(top.rawQuery(), fmt::format(R"({{"{}":{{{}}}}})", kind, options), top.mr(), &error)) << error;
    visit([&](auto& query) { if constexpr (requires { query.q; }) query.q = build::arenaStr(top.mr(), q); }, top.rawQuery().kind);
    req->execute();
    EXPECT_TRUE(req->ok()) << q << ": " << req->errorMsg();
    if (!req->ok()) return std::string("failed");
    EXPECT_TRUE(!quiet || req->respWarnings().empty()) << q << ": " << req->respWarnings()[0].message;
    std::string ids;
    for (const auto& doc : req->getDocs()) ids += std::get<std::string>(*find(doc, "id"));
    std::ranges::sort(ids);
    return ids;
  };

  std::string_view all = R"("fields":["title","tags","stored","sku","short","id"],"qualifiers":["*","_version_"])";
  std::string_view and_ = R"("operator":"and","fields":["title","tags"])";
  std::string_view own = R"("fields":["title"],"qualifiers":{"t":{"fields":["title","tags"]},"f":{"fields":["tags"],"filter":true},"s":{"fields":["sku","title"]},"k":{"fields":["sku"],"filter":true}})";
  struct Case { std::string_view q, options, ids; };
  for (const Case& c : std::initializer_list<Case>{
      // A name that is only retrieved.
      {"_version_:1", all, "e"}, {"_version_:*", all, ""}, {"-_version_:1 quick", all, "abcd"},
      // Prefixes shorter than the limit are words, with what stands around them.
      {"qui*", all, "abcd"}, {"qu*", all, "d"}, {"title:qu*", all, "d"}, {"title:(qu* s1)", all, "d"},
      {"quick -qu*", all, "abc"}, {"t:qu*", own, "d"},
      // Values that a field rejects.  The 1 of LONG~1 is a word of its own.
      {"LONG", all, ""}, {"LONG quick", all, "abcd"}, {"+LONG quick", all, ""}, {"quick -LONG", all, "abcd"},
      {"LONG~ \"LONG\" LONG*", all, ""}, {"short:LONG sku:LONG~1 sku:\"LONG\" sku:s1", all, "ae"},
      {"sku:(LONG s1)", all, "a"}, {"s:LONG s:s1", own, "a"},
      // As a filter such a value has no document.
      {"quick k:s1", own, "a"}, {"quick k:s1*", own, ""}, {"quick k:LONG", own, ""},
      {"quick -k:LONG", own, "ab"}, {"quick | k:LONG", own, "ab"},
      // Phrases where the field has no positions are all of their words.
      {"\"quick brown\"", all, "acd"}, {"\"brown quick\"~0", and_, "bc"}, {"tags:\"quick brown\"~1", all, "c"},
      {"tags:\"quick fox\"", all, ""}, {"tags:(\"quick brown\")", all, "c"}, {"quick -\"quick brown\"", all, "b"},
      {"\"quick brown\"", and_, "ac"}, {"t:\"quick brown\"", own, "ac"}, {"f:\"quick brown\"", own, "c"}}) {
    EXPECT_EQ(c.ids, run(std::string(c.q), c.options, true)) << c.q;
  }
  EXPECT_EQ("c", run("\"quick brown", R"("fields":["tags"])", true, "instant_query"));
  EXPECT_EQ("", run("\"quick bro", R"("fields":["tags"])", true, "instant_query"));
  EXPECT_EQ("d", run("\"quick brown", R"("fields":["stored"])", true, "instant_query"));
  EXPECT_EQ("", run("\"quick bro", R"("fields":["stored"])", true, "instant_query"));
  // Whatever a name leads to, and whatever follows it.
  for (auto name : {"title", "tags", "stored", "sku", "short", "code", "count", "price", "ip", "day", "vec", "at", "attrs",
                    "attrs.a", "attrs.LONG", "sub", "sub.name", "id", "_version_", "none"}) {
    for (std::string_view value : {"x", "1", "x*", "1*", "xyz*", "x~", "1~1", "*", "\"a b\"", "\"a b\"~2", "\"1\"", "LONG", "LONG*",
                                   "LONG~", "\"LONG a\"", "(x 1 \"a b\" LONG x* xyz~)", "\\*", "\xff", "\"\xff \xe3\""}) {
      run(fmt::format("{}:{} -{}:{}", name, value, name, value), all, false);
      run(fmt::format("{}:{}", name, value), all, true, "instant_query");
    }
  }
}

// What a text field finds no word in is no clause beside others.
TEST_F(SimpleQueryTest, clausesWithoutAWord) {
  CollectionHelper words("words");
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef schema;
  std::string error;
  ASSERT_TRUE(api::read_json(schema, R"({"fields":{"title":{"type":"text","analyzer":"standard"}, "artist":{"type":"string"},
      "body":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":[{"name":"lowercase"},{"name":"stop","params":{"words":["the"]}}]}}}})",
      arena, &error)) << error;
  words.collection().updateSchema(schema, api::SchemaRequest_::Mode::SET);
  words.indexAll({flatdoc("id", "a", "title", "rock roll"), flatdoc("id", "b", "title", "rock", "artist", "!!!"),
                  flatdoc("id", "c", "title", "roll"), flatdoc("id", "d", "body", "the red car"),
                  flatdoc("id", "e", "title", "the car"), flatdoc("id", "f", "body", "theater car")}, UpdateMessage::COMMIT);
  std::string_view title = R"("operator":"and","fields":["title"],"qualifiers":["title"])", both = R"("operator":"and","fields":["title","artist"])";
  std::string_view body = R"("operator":"and","fields":["body"])", stops = R"("operator":"and","fields":["title","body"])";
  std::string_view two = R"("min_match":2,"fields":["title"])";
  std::string_view own = R"("operator":"and","fields":["title"],"qualifiers":{"f":{"fields":["title"],"filter":true}})";
  struct Case { std::string_view q, options, ids; };
  for (const Case& c : std::initializer_list<Case>{
      {"rock & roll", title, "a"}, {"rock & roll", both, "a"}, {"rock \"&\" roll", title, "a"}, {"rock +& roll", title, "a"},
      {"rock -& roll", title, "a"}, {"rock &* roll", title, "a"}, {"rock &~1 roll", title, "a"}, {"& -rock", title, "cdef"},
      {"rock & | roll", title, "a"}, {"rock | & roll", title, "a"}, {"rock | & | roll", title, "abc"}, {"& | rock | roll", title, "abc"},
      {"rock ( & ) roll", title, "a"}, {"rock title:& roll", title, "a"}, {"rock title:(& !) roll", title, "a"}, {"rock f:& roll", own, "a"},
      {"rock & roll", two, "a"}, {"rock &", two, "ab"},
      // Alone it is what it was.
      {"!!!", both, "b"}, {"(!!!)", both, "b"}, {"!!!", title, ""}, {"rock !!!", both, "ab"},
      // A stop word of every field, of only one, and as the start of a word.
      {"the car", body, "df"}, {"the car", stops, "e"}, {"the* car", body, "f"}}) {
    auto req = localReq(words.getSearchEngine());
    auto& top = req->collection("words").topDocs("q").fields({"id"}).limit(-1);
    ASSERT_TRUE(api::read_json(top.rawQuery(), fmt::format(R"({{"simple_query":{{{}}}}})", c.options), top.mr(), &error)) << error;
    std::get<api::SimpleQuery>(top.rawQuery().kind).q = c.q;
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_TRUE(req->respWarnings().empty()) << c.q;
    std::string ids;
    for (const auto& doc : req->getDocs()) ids += std::get<std::string>(*find(doc, "id"));
    std::ranges::sort(ids);
    EXPECT_EQ(c.ids, ids) << c.q << " " << c.options;
  }

  auto req = localReq(words.getSearchEngine());
  auto& top = req->collection("words").topDocs("q").fields({"id"}).limit(-1);
  ASSERT_TRUE(api::read_json(top.rawQuery(), R"({"instant_query":{"q":"\"the","fields":["body"]}})", top.mr(), &error));
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_EQ("f", std::get<std::string>(*find(docs[0], "id")));
}

// A key path of a flattened field is a target of its own.
TEST_F(SimpleQueryTest, keyPathsAsNames) {
  SchemaBuilder schema;
  schema.field("attrs").type = api::FieldDef::FieldClass::FLATTENED;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder batch;
  batch.addRaw([](api::Map& doc, std::pmr::memory_resource& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"a","attrs":{"color":"red","size":"L"}})", mr));
  }).commit();
  ASSERT_TRUE(helper.submit(batch).success);
  auto found = [&](std::string_view q, std::string_view options) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").countLimit();
    EXPECT_TRUE(api::read_json(top.rawQuery(), fmt::format(R"({{"simple_query":{{"q":"{}","fields":["title_un"],{}}}}})", q, options), top.mr()));
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->docList()->found.value_or(-1);
  };
  for (auto [q, one, whole, paths] : {std::tuple{"attrs.color:red", 1, 1, 1}, {"attrs.size:L", 0, 1, 1}, {"attrs:red", 0, 1, 0},
                                      {"attrs.color:*", 1, 1, 1}, {"attrs.size:*", 0, 1, 1}, {"attrs:*", 0, 1, 0}}) {
    EXPECT_EQ(one, found(q, R"("qualifiers":["attrs.color"])")) << q;
    EXPECT_EQ(whole, found(q, R"("qualifiers":["attrs"])")) << q;
    EXPECT_EQ(paths, found(q, R"("qualifiers":["attrs.*"])")) << q;
    EXPECT_EQ(1, found(q, R"("qualifiers":["*"])")) << q;
    EXPECT_EQ(0, found(q, R"("qualifiers":[])")) << q;
  }
}

TEST_F(SimpleQueryTest, envelopeErrors) {
  // the never-fails contract covers the string, not the request shape
  auto expectError = [&](std::initializer_list<std::string> fields, std::string_view msgPart) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").simpleQuery("foo", fields).fields({"id"});
    req->execute();
    EXPECT_FALSE(req->ok());
    EXPECT_NE(std::string::npos, req->errorMsg().find(msgPart)) << req->errorMsg();
  };
  expectError({}, "non-empty 'fields'");
  expectError({"popularity_i"}, "simple_query fields is not supported on int field");   // numeric column field
  expectError({"zzz_no_such"}, "not a queryable");    // unresolvable name
  expectError({"title_*"}, "not a queryable");        // no patterns
  expectError({"title_un^0"}, "simple_query: weight of field 'title_un' must be finite and > 0 (got 0)");
}

TEST_F(SimpleQueryTest, typosSetting) {
  auto run = [&](std::string_view q, std::optional<api::Typos> typos) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.simpleQuery(q, {"title_un", "body_un"}).fields({"id"}).limit(-1).withStats();
    std::get<api::SimpleQuery>(cur.rawQuery().kind).typos = typos;
    req->execute();
    return req;
  };
  auto error = [&](std::vector<int32_t> lengths, bool off = false) {
    auto req = run("blade", api::Typos{.lengths = api::TypoLengths{lengths}, .off = off});
    EXPECT_FALSE(req->ok());
    return req->errorMsg();
  };
  EXPECT_NE(std::string::npos, error({4, 8, 15}).find("takes one or two lengths, like [4,8]; got 3"));
  EXPECT_NE(std::string::npos, error({0}).find("use positive lengths"));
  EXPECT_NE(std::string::npos, error({4, -1}).find("use positive lengths"));
  EXPECT_NE(std::string::npos, error({8, 4}).find("give one length or two in nondecreasing order"));
  EXPECT_NE(std::string::npos, error({4}, true).find("write false alone"));

  // Off is the request without the setting.
  for (auto q : {"blade story", "+runs -blade", "zzz:blade", "\"blade runner\"", "blad~", ""}) {
    auto without = run(q, {});
    auto off = run(q, api::Typos{.lengths = {}, .off = true});
    ASSERT_TRUE(off->ok()) << off->errorMsg();
    without->responses[0]->proto.took_us = off->responses[0]->proto.took_us = 0;
    std::string expected, actual;
    ASSERT_TRUE(api::write_json(without->responses[0]->proto, expected));
    ASSERT_TRUE(api::write_json(off->responses[0]->proto, actual));
    EXPECT_EQ(expected, actual) << q;
  }
}

TEST_F(SimpleQueryTest, plainWordsMayBeSpelledDifferently) {
  auto found = [&](std::string_view q, std::vector<int32_t> lengths = {}) {
    std::string ids;
    auto docs = search(q, {"title_un", "body_un", "tag_s"}, [&](api::SimpleQuery& sq) {
      sq.operator_ = Operator::AND;
      sq.typos = api::Typos{.lengths = api::TypoLengths{lengths}};
    });
    for (std::string_view id : {"d1", "d2", "d3"}) if (hasId(docs, id)) ids += id;
    return ids;
  };
  EXPECT_EQ("d1", found("blaed runer"));
  EXPECT_EQ("d1d3", found("+blaed scifi"));  // bladed is as close
  EXPECT_EQ("d1d3", found("title_un:blaed"));
  EXPECT_EQ("d1", found("bladerunner"));
  EXPECT_EQ("d1d2", found("runer | arnlod"));
  EXPECT_EQ("d3", found("scifi -blade"));
  EXPECT_EQ("d1d3", found("scifi -blaed"));
  EXPECT_EQ("d1d3", found("scifi -(blaed)"));
  for (auto literal : {"\"blaed\"", "blaed~0", "title_un:\"blaed\"", "tag_s:scfii", "blaed*", "blaed runer | \"x\" \"y\""}) {
    EXPECT_EQ("", found(literal)) << literal;
  }
  EXPECT_EQ("", found("blaed", {6}));
  EXPECT_EQ("d1d3", found("blaed", {5}));
  EXPECT_EQ("", found("replacnat", {5}));  // needs two
  EXPECT_EQ("", found(""));

  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q").simpleQuery("blade -runs wi-fi", {"title_un^2", "body_un"});
  std::get<api::SimpleQuery>(cur.rawQuery().kind).typos.emplace();
  auto notes = helper.getSearchEngine().explain(req->rawRequest(), {}).notes;
  EXPECT_TRUE(std::ranges::contains(notes, std::string("simple_query typos: blade wi-fi in title_un^2, body_un^1")));
}

TEST_F(SimpleQueryTest, typosOverNestedFields) {
  SchemaBuilder schema;
  schema.field("items").type = api::FieldDef::FieldClass::NESTED;
  for (auto name : {"name", "items.text", "items.more"}) schema.field(name).type = api::FieldDef::FieldClass::TEXT;
  CollectionHelper nested{"nested"};
  schema.set(nested.collection());
  CollectionHelper::UpdateBuilder input;
  input.addRaw([&](auto& doc, auto& arena) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"a","items":[{"text":"quick brown"},{"text":"turtle"}]})", arena));
  });
  for (auto json : {R"({"id":"b","items":[{"text":"green door","more":"green door"}]})",
                    R"({"id":"c","items":[{"text":"green door"},{"more":"green door"}]})"}) {
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit();
  ASSERT_TRUE(nested.submit(input).success);
  auto run = [&](std::string_view q, std::initializer_list<std::string> fields) {
    auto req = localReq(nested.getSearchEngine());
    auto& cur = req->collection("nested").topDocs("q").getScores();
    auto& sq = std::get<api::SimpleQuery>(cur.simpleQuery(q, fields).fields({"id"}).rawQuery().kind);
    sq.operator_ = Operator::AND;
    sq.typos.emplace();
    req->execute();
    return req;
  };
  // Each word may be in another child, as without typos.
  for (auto q : {"qiuck turtel", "items.text:qiuck turtle"}) {
    auto req = run(q, {"items.text", "items.more"});
    ASSERT_OK(req);
    EXPECT_EQ(1u, req->getDocs().size()) << q;
  }
  // The fields of one row count together, whatever is typed.
  for (auto q : {"green", "\"green\"", "\"green door\"", "gree*", "green~1"}) {
    auto req = run(q, {"items.text", "items.more"});
    ASSERT_OK(req);
    const auto& score = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
    ASSERT_EQ(2u, score.size()) << q;
    EXPECT_GT(score[0], 1.2f * score[1]) << q;
    EXPECT_EQ("b", std::get<std::string>(*find(req->getDocs()[0], "id"))) << q;
  }
  EXPECT_NE(std::string::npos, run("a", {"name", "items.text"})->errorMsg().find("mixes nested paths '' and 'items'"));
}

// Every document that is found without typos is found with them, unless a word is
// typed twice, which counts twice for min_match. Where no word has another
// spelling or several places, they are the same with the same score.
TEST_F(SimpleQueryTest, typosOnlyAddDocuments) {
  static constexpr std::string_view WORDS[] = {"kilo", "lima", "mike", "nova", "oscar", "papa", "quebec", "romeo", "zulu"};
  std::mt19937_64 rng(6);
  auto pick = [&](size_t n) { return (size_t)(rng() % n); };
  auto words = [&](size_t most) {
    std::string out;
    for (size_t n = pick(most + 1); n > 0; n--) out += std::format("{}{}", WORDS[pick(8)], pick(5) == 0 ? "-" : " ");
    return out + "end";
  };
  CollectionHelper random{"random"};
  for (int doc = 0; doc < 300; doc++) {
    std::string body = words(6);  // body_wl has kilo-lima as one word, which is a spelling of kilo lima
    random.index(flatdoc("id", std::to_string(doc), "title_un", words(3), "body_un", body, "body_wl", body,
                         "tag_s", std::string(WORDS[pick(8)])),
                 doc % 100 == 99 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT);
  }
  using Scores = std::map<std::string, float>;
  auto run = [&](std::string_view q, bool whole, Operator op, int32_t minMatch, const std::optional<api::Typos>& typos) {
    auto req = localReq(random.getSearchEngine());
    auto& cur = req->collection("random").topDocs("q");
    if (whole) cur.simpleQuery(q, {"title_un^2", "body_un", "body_wl", "tag_s"});
    else cur.simpleQuery(q, {"title_un^2", "body_un", "tag_s"});
    auto& sq = std::get<api::SimpleQuery>(cur.fields({"id"}).getScores().limit(-1).rawQuery().kind);
    sq.operator_ = op;
    sq.min_match = minMatch;
    sq.typos = typos;
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    Scores out;
    for (const auto* batch : req->responses) {
      const auto* list = batch->proto.ops.at("q")->docList();
      if (!list->columns.contains("id")) continue;  // no document
      const auto& ids = std::get<api::ColStr>(list->columns.at("id").kind).v;
      const auto& scores = std::get<api::ColFloat>(list->columns.at("_score_").kind).v;
      for (size_t i = 0; i < ids.size(); i++) out.emplace(ids[i], scores[i]);
    }
    return out;
  };
  const int32_t never[] = {100};
  size_t found = 0, minimums = 0;
  for (int round = 0; round < 400; round++) {
    std::vector<std::string_view> left(std::begin(WORDS), std::end(WORDS));
    std::ranges::shuffle(left, rng);
    auto word = [&] { auto w = left.back(); left.pop_back(); return w; };
    std::string q;
    if (pick(4) == 0) q = "& ";  // nothing, or a word of body_wl
    bool whole = pick(2) == 0;
    bool same = !whole;
    while (left.size() > 3 && (q.size() < 3 || pick(6) != 0)) {
      static constexpr std::string_view BEFORE[] = {"", "", "", "", "+", "-", "| ", "| ", "title_un:", "tag_s:"};
      q += BEFORE[pick(std::size(BEFORE))];
      switch (pick(9)) {
        case 0: q += std::format("\"{} {}\"", word(), word()); break;
        case 1: q += std::format("({} {})", word(), word()); break;
        case 2: q += std::format("({} | {})", word(), word()); break;
        case 3: q += std::format("{}-{}", word(), word()); same = false; break;
        default: q += word();
      }
      q += ' ';
    }
    auto op = pick(2) ? Operator::AND : Operator::OR;
    int32_t minMatch = (int32_t)pick(5);
    SCOPED_TRACE(std::format("{} whole={} op={} min_match={}", q, whole, (int)op, minMatch));
    Scores off = run(q, whole, op, minMatch, {});
    Scores exact = run(q, whole, op, minMatch, api::Typos{.lengths = api::TypoLengths{never}});
    Scores on = run(q, whole, op, minMatch, api::Typos{});
    for (const auto& [id, score] : off) {
      ASSERT_TRUE(exact.contains(id)) << id;
      ASSERT_TRUE(on.contains(id)) << id;
      if (same) { ASSERT_NEAR(score, exact.at(id), 1e-5f * std::max(1.0f, score)) << id; }
    }
    if (same) { ASSERT_EQ(off.size(), exact.size()); }
    found += !off.empty();
    minimums += op == Operator::OR && minMatch > 1 && !off.empty();
  }
  EXPECT_GT(found, 200u);
  EXPECT_GT(minimums, 50u);
}

// min_match counts each word of a unit that a field splits, also if a document
// has two of them written as one, and everything else as one clause.
TEST_F(SimpleQueryTest, minMatchCountsWordsBesideClauses) {
  static constexpr std::string_view WORDS[] = {"kilo", "lima", "mike", "nova", "oscar", "papa", "quebec", "romeo"};
  std::mt19937_64 rng(8);
  auto pick = [&](size_t n) { return (size_t)(rng() % n); };
  auto shuffled = [&] {
    std::vector<std::string> words(std::begin(WORDS), std::end(WORDS));
    std::ranges::shuffle(words, rng);
    return words;
  };
  CollectionHelper random{"random"};
  std::vector<std::array<std::vector<std::string>, 2>> docs(90);  // title and body, no word twice
  for (size_t d = 0; d < docs.size(); d++) {
    auto words = shuffled();
    for (size_t n = pick(6); words.size() > n;) {
      std::string word = words.back();
      words.pop_back();
      if (pick(3) == 0 && !words.empty()) {
        word += words.back();
        words.pop_back();
      }
      docs[d][pick(2)].push_back(word);
    }
    auto text = [&](size_t field) {
      std::string out;
      for (const auto& word : docs[d][field]) out += word + " ";
      return out;
    };
    random.index(flatdoc("id", std::to_string(d), "title_un", text(0), "body_un", text(1)),
                 d % 30 == 29 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT);
  }
  size_t split = 0;
  for (int round = 0; round < 300; round++) {
    // Each vote is for a doc that has any of these tokens. Places of a unit or of
    // neighbors have what is written together in common.
    std::vector<std::vector<std::string>> votes;
    auto left = shuffled();
    auto word = [&] { auto w = left.back(); left.pop_back(); return w; };
    std::string q;
    size_t clauses = 0, places = 0, others = 0;
    bool joins = false, named = false;
    auto place = [&](const std::string& w) {
      if (joins) {
        std::string both = votes.back().front() + w;
        votes.back().push_back(both);
        votes.push_back({w, both});
      } else {
        votes.push_back({w});
      }
      joins = true;
      places++;
    };
    for (size_t n = 1 + pick(5); clauses < n && left.size() > 1; clauses++) {
      size_t kind = pick(7);
      if (kind == 0) {
        auto w = word();
        q += w + "* ";
        votes.push_back({w});
        for (auto next : WORDS) votes.back().push_back(w + std::string(next));
      } else if (kind == 1 && !std::exchange(named, true)) {
        auto w = word();
        q += "title_un:" + w + " ";
        votes.push_back({"title", w});
      } else {
        auto w = word();
        place(w);
        q += w;
        if (kind < 4) {
          w = word();
          place(w);
          q += "-" + w;
        }
        q += " ";
        continue;
      }
      joins = false;
      others++;
    }
    auto minMatch = (int32_t)pick(6);
    size_t needed = std::max<size_t>(1, std::min((size_t)minMatch, clauses));
    std::set<std::string> expected;
    for (size_t d = 0; d < docs.size(); d++) {
      auto has = [&](size_t field, const std::string& token) { return std::ranges::contains(docs[d][field], token); };
      auto count = std::ranges::count_if(votes, [&](const auto& tokens) {
        if (tokens[0] == "title") return has(0, tokens[1]);
        return std::ranges::any_of(tokens, [&](const auto& t) { return has(0, t) || has(1, t); });
      });
      if ((size_t)count >= needed) expected.insert(std::to_string(d));
    }
    auto req = localReq(random.getSearchEngine());
    auto& cur = req->collection("random").topDocs("q").simpleQuery(q, {"title_un", "body_un"}).fields({"id"}).limit(-1);
    auto& sq = std::get<api::SimpleQuery>(cur.rawQuery().kind);
    const int32_t never[] = {100};
    sq.typos = api::Typos{.lengths = api::TypoLengths{never}};
    sq.min_match = minMatch;
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    std::set<std::string> found;
    for (const auto& doc : req->getDocs()) found.insert(std::get<std::string>(*find(doc, "id")));
    ASSERT_EQ(expected, found) << q << " min_match " << minMatch;
    split += others > 0 && places > 1 && needed > 1 && places + others > clauses;
  }
  EXPECT_GT(split, 50u);
}

TEST_F(SimpleQueryTest, emptyStringMatchesNothing) {
  EXPECT_EQ(0u, search("", {"title_un"}).size());
  EXPECT_EQ(0u, search("+ | -", {"title_un"}).size());
}

TEST_F(SimpleQueryTest, wholeInputStarMatchesAll) {
  EXPECT_EQ(3u, search("*", {"title_un"}).size());
}

// How deep one part of the input goes changes nothing about the others.
TEST_F(SimpleQueryTest, exclusionHoldsBesideDeepAlternatives) {
  for (int levels : {30, 33, 63}) {
    std::string right = "blade";
    for (int i = 0; i < levels; i++) right = "(" + right + ") | blade blade";
    auto found = [&](std::string_view excluded) {
      auto docs = search(std::format("{:(>29}-({}){:)>29} {}", "", excluded, "", right), {"title_un", "body_un"},
                         [](api::SimpleQuery& sq) { sq.operator_ = Operator::AND; });
      return docs.size() == 1 && hasId(docs, "d1");
    };
    EXPECT_FALSE(found("blade runner")) << levels;
    EXPECT_TRUE(found("zz yy")) << levels;
  }
}

// The deepest input in the deepest place of a request: what is typed does not
// draw on the nesting the request has left, and its own is bounded.
TEST_F(SimpleQueryTest, deepestInputFitsTheDeepestRequest) {
  for (auto [before, after] : {std::pair{"(", ") | running arnold"}, {"running arnold | nosuch:(", ")"}}) {
    std::string q = "nosuch:\"blade runner\" | running arnold";
    for (int i = 0; i < SIMPLE_QUERY_LEVELS - 1; i++) q = before + q + after;
    for (int around : {0, 127, 128}) {
      auto req = localReq(helper.getSearchEngine());
      auto& cur = req->collection("main").topDocs("q").withStats().matchedQueries(true);
      cur.simpleQuery(q, {"title_un^2", "body_un"}).fields({"id"});
      std::get<api::SimpleQuery>(cur.rawQuery().kind).operator_ = Operator::AND;
      api::Query query = cur.rawQuery();
      query.name = "typed";
      for (int i = 0; i < around; i++) query = qb::boolean(cur.mr(), {qb::match(cur.mr(), "title_un", "man")}, {query});
      cur.rawQuery() = query;
      req->execute(false);
      if (around == 128) {
        EXPECT_TRUE(req->errorMsg().contains("nesting exceeds")) << req->errorMsg();
        continue;
      }
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_FALSE(req->hasWarning("depth_clamped"));
      EXPECT_EQ(1, req->getMatchCount("q"));
      EXPECT_TRUE(hasId(req->getDocs(), "d2"));
    }
  }
}

TEST_F(SimpleQueryTest, planningDoesNotMultiplyWithGroupNesting) {
  auto descriptions = [&](int depth) {
    std::string q = "blade";
    for (int i = 0; i < depth; i++) q = "(+(" + q + ") +runner) weapons";
    SkipStatsScope stats;
    EXPECT_EQ(2u, search(q, {"title_un"}).size()) << q;  // d1, d3
    return SkipStats::booleanDescriptions;
  };
  int64_t shallow = descriptions(2);
  EXPECT_GT(shallow, 0);
  EXPECT_LT(descriptions(4), 6 * shallow);
}

// Random input, made as a tree and written out, against the rules of the guide
// applied to the tree for each document by itself.
class TypedInputTest : public LuxirTest {
protected:
  // name:value, name:"value" or name:( ... ).  t is text, k, y and p are values
  // that filter, p in either of two fields; site is no name, so text.  They are
  // the request's own names, or fields of the schema that patterns let be typed,
  // or the request has no names at all.
  struct Unit {
    std::string name, value;
    std::vector<Unit> members;
    char sign = ' ';
    bool pipe = false;  // before it
    bool unfinished = false;
  };
  struct Book { std::string title, kind; int year; };
  // Which books a clause admits, and whether it supplies a filter or no clause.
  struct Says { bool holds, filter; bool empty = false; };
  struct Part : Says { bool plus = false, pipe = false; };

  static constexpr std::string_view WORDS[] = {"dune", "messiah", "herbert", "site"};
  CollectionHelper helper{"typed"};
  std::vector<Book> books;
  enum class Names { OWN, SCHEMA, NONE } names = Names::OWN;
  bool all = false;  // the operator is AND
  bool completes = false, fieldCompletes = false;
  int minMatch = 0;

  size_t upTo(size_t n) { return (size_t)rng.rint((uint64_t)n); }
  static std::string bare(const std::string& text) {
    return text[0] == '"' ? text.substr(1, text.size() - 1 - text.ends_with('"')) : text;
  }

  std::vector<Unit> level(int depth) {
    std::vector<Unit> units(1 + upTo(4));
    for (Unit& u : units) {
      u.sign = "   +--"[upTo(6)];
      u.pipe = &u != &units[0] && upTo(3) == 0;
      u.name = std::array{"", "", "t", "k", "y", "p", "site"}[upTo(7)];
      size_t form = upTo(depth == 0 ? 3 : 5);
      if (form >= 3) u.members = level(depth - 1);
      else if (form == 2) u.value = std::array{"dune messiah", "messiah dune", "book", "1965"}[upTo(4)];
      else u.value = std::array{"dune", "messiah", "herbert", "site", "book", "film", "1965", "2000"}[upTo(8)];
      if (form == 2) u.value = "\"" + u.value + "\"";
    }
    return units;
  }

  // Whether a text is typed twice.
  static bool repeats(const std::vector<Unit>& units, std::set<std::string>& texts) {
    return std::ranges::any_of(units, [&](const Unit& u) {
      if (u.name == "site" && !texts.insert(u.name).second) return true;
      return u.members.empty() ? !texts.insert(bare(u.value)).second : repeats(u.members, texts);
    });
  }

  std::string typed(const std::string& name) const {
    if (names != Names::SCHEMA) return name;
    return name == "t" ? "title_un" : name == "k" ? "kind_s" : name == "y" ? "year_i" : name;
  }

  // Whether the name of a unit has a meaning.
  bool named(const Unit& u) const {
    return names != Names::NONE && (u.name == "t" || u.name == "k" || u.name == "y" || u.name == "p");
  }

  bool omits(const Unit& u, std::span<const std::string> scope) const {
    if (!completes || !u.unfinished) return false;
    bool own = named(u);
    if (own ? u.name != "y" : scope.empty() || scope.back() != "y") return false;
    return (!own && !u.name.empty()) || u.value.find_first_not_of("-0123456789") != std::string::npos;
  }

  void write(std::vector<Unit>& units, std::string& out, std::vector<std::pair<Unit*, size_t>>& carets,
             bool excluded = false) const {
    bool first = true;
    for (Unit& u : units) {
      if (!first) out += u.pipe ? " |" : " ";
      first = false;
      if (u.sign != ' ') out += u.sign;
      if (!u.name.empty()) out += typed(u.name) + ":";
      bool prohibited = excluded || u.sign == '-';
      if (u.members.empty()) {
        out += u.value;
        if (u.value[0] != '"' && !prohibited) carets.emplace_back(&u, out.size());
      } else {
        out += '(';
        write(u.members, out, carets, prohibited);
        out += ')';
      }
    }
  }

  // In instant_query a '-' before a digit, or at the very beginning, is part of
  // its word.  It still excludes a value or a phrase.
  void readMinus(std::vector<Unit>& units, bool beginning = true) const {
    for (Unit& u : units) {
      if (!u.members.empty()) {
        readMinus(u.members, false);
      } else if (u.sign == '-' && u.value[0] != '"' && (u.name.empty() || !named(u))
                 && (beginning || (u.name.empty() && std::isdigit(u.value[0])))) {
        u.sign = ' ';
        (u.name.empty() ? u.value : u.name).insert(0, "-");
      }
      beginning = false;
    }
  }

  // The words of a text in the title, in order if it is a phrase.
  bool inTitle(const Book& book, const std::string& text, bool unfinished) const {
    auto has = [&](const std::string& words) { return (" " + book.title + " ").contains(" " + words + " "); };
    if (text[0] == '"') {
      if (unfinished && !text.ends_with('"')) return (" " + book.title + " ").contains(" " + bare(text));
      return has(bare(text));
    }
    if (unfinished && text == "dunemes") return (" " + book.title + " ").contains(" dune mes");
    if (unfinished && !text.contains(':')) {
      return std::ranges::any_of(std::views::split(book.title, ' '), [&](auto word) {
        return std::string_view(word.begin(), word.end()).starts_with(text);
      });
    }
    size_t colon = text.find(':');
    if (colon < text.size() - 1 && std::isalpha(text[colon + 1])) return false;  // site:dune is one word
    bool some = false, every = true;
    for (auto part : std::views::split(std::string_view(text).substr(text[0] == '-'), ':')) {
      if (part.empty()) continue;  // after "site:"
      bool found = has(std::string(part.begin(), part.end()));
      some |= found;
      every &= found;
    }
    return all ? every : some;
  }

  // A value in a field, or if that cannot read it, in the one around the group.
  Says value(const Book& book, std::span<const std::string> names, const std::string& text, bool atCaret = false) const {
    std::string bare = TypedInputTest::bare(text);
    for (const auto& name : names | std::views::reverse) {
      if (name == "k") return {book.kind == bare, true};
      if (name == "p") return {book.kind == bare || std::to_string(book.year) == bare, true};
      if (name == "y" && bare.find_first_not_of("-0123456789") == bare.npos) return {std::to_string(book.year) == bare, true};
      if (name == "t") break;
    }
    return {inTitle(book, text, atCaret && completes && fieldCompletes), false};
  }

  // The parts that a unit is for the level it stands in.
  void add(const Book& book, std::vector<std::string>& names, const Unit& u, bool pipe, std::vector<Part>& parts) const {
    bool named = this->named(u);
    auto inside = [&]() -> Says {
      if (named) names.push_back(u.name);
      Says says = u.members.empty() ? value(book, names, u.value, u.unfinished) : eval(book, names, u.members, 0);
      if (named) names.pop_back();
      return says;
    };
    bool plus = u.sign == '+';
    if (named && u.members.empty()) {
      // A value that the name cannot read leaves the name as text before it.
      if (u.name == "y" && !u.value.contains("1965") && !u.value.contains("2000")) named = false;
    }
    if (named || u.name.empty()) {
      Says says = inside();
      if (!says.empty) parts.push_back({says, plus, pipe});
    } else if (u.members.empty() && u.value[0] != '"') {
      parts.push_back({value(book, names, u.name + ":" + u.value), plus, pipe});
    } else {
      Says name = value(book, names, u.name), rest = inside();
      if (rest.empty) {
        parts.push_back({name, plus, pipe});
      } else if (all || u.sign != ' ') {  // one unit, as if in parentheses
        parts.push_back({judge({{name}, {rest}}, false, false, 0), plus, pipe});
      } else {
        parts.push_back({name, false, pipe});
        parts.push_back({rest, false, false});
      }
    }
  }

  Says eval(const Book& book, std::vector<std::string>& names, const std::vector<Unit>& units, int least) const {
    std::vector<Part> parts;
    bool excluded = false, excludesValue = false, hasExclusion = false, reaches = false;
    auto collect = [&](this auto&& self, const std::vector<Unit>& list) -> void {
      for (size_t i = 0; i < list.size(); i++) {
        const Unit& u = list[i];
        bool pipe = u.pipe && reaches;
        bool nextPipe = i + 1 < list.size() && list[i + 1].pipe;
        if (all && u.sign == ' ' && u.name.empty() && !u.members.empty() && !pipe && !nextPipe) {
          reaches = false;
          self(u.members);
          reaches = false;
        } else if (omits(u, names)) {
          // An unfinished year that cannot be read consumes both adjacent pipes.
          reaches = false;
        } else if (u.sign != '-') {
          size_t before = parts.size();
          add(book, names, u, pipe, parts);
          reaches |= parts.size() != before;
        } else {
          std::vector<Part> one;
          add(book, names, u, false, one);
          if (one.empty()) continue;
          hasExclusion = true;
          excluded |= one[0].holds;
          excludesValue |= one[0].filter;
          reaches = pipe;
        }
      }
    };
    collect(units);
    if (parts.empty() && !hasExclusion) return {true, false, true};
    return judge(parts, excluded, excludesValue, all ? 0 : least);
  }

  // '|' binds tighter than the space.  A filter restricts, except beside another
  // alternative; there it adds no score, and the run is one clause.  Under OR a
  // '+' requires its unit, and the filters beside that say nothing.
  Says judge(const std::vector<Part>& parts, bool excluded, bool excludesValue, int least) const {
    bool holds = true, restricts = false;
    std::vector<bool> ranked;  // clauses of which some have to match
    bool required = false;
    size_t searching = 0;
    auto runs = parts | std::views::chunk_by([](const Part&, const Part& next) { return next.pipe; });
    for (auto run : runs) searching += !std::ranges::all_of(run, &Part::filter);
    for (auto run : runs) {
      bool any = std::ranges::any_of(run, &Part::holds);
      bool filters = std::ranges::all_of(run, &Part::filter), mixed = !filters && std::ranges::any_of(run, &Part::filter);
      if (!all && std::ranges::any_of(run, &Part::plus)) {
        for (const Part& p : run) {
          if (p.plus) (p.filter && filters ? restricts : required) = true;
          if (p.plus) holds &= p.holds;
          else if (!p.filter) ranked.push_back(p.holds);
        }
      } else if (filters) {
        restricts = true;
        holds &= any;
      } else if (mixed || (all && (searching > 1 || std::ranges::distance(run) == 1))) {
        if (all) holds &= any;
        else ranked.push_back(any);
        required |= all;
      } else {
        for (const Part& p : run) ranked.push_back(p.holds);
      }
    }
    if (!required && !ranked.empty()) {
      holds &= std::ranges::count(ranked, true) >= std::clamp<int64_t>(least, 1, (int64_t)ranked.size());
    }
    bool scores = required || !ranked.empty();
    return {holds && !excluded, !scores && (restricts || excludesValue)};
  }
};

TEST_F(TypedInputTest, typedFacetDomainAgreesWithEachExactEdit) {
  std::vector<Doc> docs;
  for (int bits = 0; bits < 16; bits++) {
    std::string title;
    for (size_t w = 0; w < std::size(WORDS); w++) title += fmt::format("{}{}", w ? " " : "", bits >> w & 1 ? WORDS[w] : "x");
    books.push_back({title, fmt::format("book{}", bits), bits & 2 ? 1965 : 2000});
    const auto& book = books.back();
    docs.push_back(flatdoc("id", std::to_string(bits), "title_un", book.title, "kind_s", book.kind, "year_i", book.year));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  for (int round = 0; round < 200; round++) {
    names = Names::OWN;
    all = round % 2 == 0;
    auto units = level(2);
    Unit suggestion{.name = "k", .value = "b", .members = {}, .sign = round % 7 == 0 ? '+' : ' ', .pipe = upTo(3) == 0};
    Unit* slot;
    if (round % 3 == 0) {
      units.push_back({.name = "", .value = "", .members = level(1), .pipe = upTo(3) == 0});
      units.back().members.push_back(suggestion);
      slot = &units.back().members.back();
    } else {
      units.push_back(suggestion);
      slot = &units.back();
    }
    std::string q;
    std::vector<std::pair<Unit*, size_t>> carets;
    write(units, q, carets);
    auto at = std::ranges::find(carets, slot, &decltype(carets)::value_type::first);
    ASSERT_NE(carets.end(), at);
    readMinus(units);
    SCOPED_TRACE(q);
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("typed").topDocs("q");
    ASSERT_TRUE(api::read_json(top.rawOp(), fmt::format(R"({{"top_docs":{{"limit":0,"count_limit":0,
        "ops":{{"values":{{"typed_facet":{{"limit":20}}}}}},
        "query":{{"instant_query":{{"fields":["title_un"],"operator":"{}","prefix":false,"relax":false,
            "typos":false,"spacing":false,"qualifiers":{{
            "t":{{"fields":["title_un"]}},"k":{{"fields":["kind_s"],"filter":true}},
            "y":{{"fields":["year_i"]}},"p":{{"fields":["year_i","kind_s"],"filter":true}}}}}}}}
        }}}})", all ? "and" : "or"), top.mr()));
    auto& box = std::get<api::InstantQuery>(top.rawQuery().kind);
    box.q = q;
    box.caret = (int32_t)at->second;
    req->execute();
    ASSERT_OK(req);
    auto* result = req->docList()->ops.at("values")->facetResult();
    ASSERT_TRUE(result && result->typed);
    std::set<std::string> found, want;
    if (result->bucket_ids) {
      for (auto id : std::get<api::ColStr>(result->bucket_ids->kind).v) found.emplace(id);
    }
    for (const auto& book : books) {
      // Only this document has this label, so its bucket says exactly whether
      // the fixed box with that quoted value admits it.
      slot->value = fmt::format("\"{}\"", book.kind);
      std::vector<std::string> scope;
      if (eval(book, scope, units, 0).holds) want.insert(book.kind);
    }
    EXPECT_EQ(want, found);
  }
}

TEST_F(TypedInputTest, randomInputFollowsTheGuide) {
  for (int bits = 0; bits < 64; bits++) {
    std::string title;
    for (size_t w = 0; w < std::size(WORDS); w++) title += fmt::format("{}{}", w ? " " : "", bits >> w & 1 ? WORDS[w] : "x");
    books.push_back({title, bits & 16 ? "book" : "film", bits & 32 ? 1965 : 2000});
  }
  std::vector<Doc> docs;
  for (size_t i = 0; i < books.size(); i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", books[i].title, "kind_s", books[i].kind, "year_i", books[i].year));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  enum { AS_TYPED, TYPOS, INSTANT };
  for (int round = 0; round < 6000; round++) {
    int how = round % 3;
    auto units = level(2);
    names = (Names)upTo(3);
    all = upTo(2) == 0;
    std::set<std::string> texts;
    // For min_match the engine takes equal clauses together, and typos count the
    // parts of a word.
    minMatch = how == INSTANT ? 0 : (int)upTo(how == TYPOS || repeats(units, texts) ? 2 : 3);
    completes = how == INSTANT && upTo(2) == 0;
    fieldCompletes = upTo(2) == 0;
    Unit& last = units.back();
    bool open = how == INSTANT && last.members.empty() && last.value[0] == '"'
        && last.sign != '-' && (last.name.empty() || last.name == "t") && upTo(2) == 0;
    if (open) {
      if (last.value.ends_with("messiah\"")) last.value.resize(last.value.size() - 5);
      else last.value.pop_back();
      last.unfinished = true;
    }
    std::string q;
    std::vector<std::pair<Unit*, size_t>> carets;
    write(units, q, carets);
    std::optional<size_t> caret;
    if (open) {
      if (upTo(2) == 0) q.insert(q.rfind('"') + 1, "\x02 ");
      caret = q.size();
    } else if (how == INSTANT && !carets.empty()) {
      auto [at, offset] = carets[upTo(carets.size())];
      caret = offset;
      at->unfinished = true;
      // A short enough word to distinguish a completion from a term.
      if (at->value == "messiah" && (at->name.empty() || at->name == "t")) {
        at->value = upTo(2) == 0 ? "mes" : "dunemes";
        auto start = offset - std::string_view("messiah").size();
        q.replace(start, std::string_view("messiah").size(), at->value);
        caret = start + at->value.size();
      }
    }
    if (how == INSTANT) readMinus(units);
    std::string_view qualifiers = names == Names::NONE ? "{}" : names == Names::SCHEMA
        ? R"({"*":{"filter":true},"*_un":{},"year_i":{},"p":{"fields":["year_i","kind_s"],"filter":true}})"
        : R"({"t":{"fields":["title_un"]},"k":{"fields":["kind_s"],"filter":true},"y":{"fields":["year_i"]},
            "p":{"fields":["year_i","kind_s"],"filter":true}})";
    std::string settings = fmt::format(R"("fields":["title_un"],"operator":"{}","qualifiers":{})", all ? "and" : "or", qualifiers);
    if (how == INSTANT) {
      auto fields = fmt::format(R"({{"field":"title_un","prefix":{}}})", fieldCompletes);
      settings = fmt::format(R"("fields":[{}],"operator":"{}","qualifiers":{},
                                "prefix":{},"relax":{{"typos_below":1000,"max_missing":0}})",
                             fields, all ? "and" : "or", qualifiers, completes);
      // A caret at zero when we did not mark a word.
      fmt::format_to(std::back_inserter(settings), R"(,"caret":{})", caret.value_or(0));
    }
    else fmt::format_to(std::back_inserter(settings), R"(,"min_match":{})", minMatch);
    if (how != AS_TYPED) settings += R"(,"typos":[100])";  // no word is long enough for a correction
    SCOPED_TRACE(fmt::format("{}: {} {}", q, how == INSTANT ? "instant_query" : "simple_query", settings));
    std::vector<size_t> wanted, found;
    std::vector<std::string> around;
    for (size_t i = 0; i < books.size(); i++) {
      if (eval(books[i], around, units, minMatch).holds) wanted.push_back(i);
    }
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("typed").topDocs("q").fields({"id"}).limit(-1);
    std::string error;
    ASSERT_TRUE(api::read_json(top.rawQuery(), fmt::format(R"({{"{}":{{{}}}}})", how == INSTANT ? "instant_query" : "simple_query", settings),
                               top.mr(), &error)) << error;
    if (how == INSTANT) std::get<api::InstantQuery>(top.rawQuery().kind).q = q;
    else std::get<api::SimpleQuery>(top.rawQuery().kind).q = q;
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    if (req->docList()->row_count > 0) {
      for (auto id : std::get<api::ColStr>(req->docList()->columns.at("id").kind).v) found.push_back(std::stoul(std::string(id)));
    }
    std::ranges::sort(found);
    ASSERT_EQ(wanted, found);
  }
}

// Plain input runs as the ordinary query it stands for: the same plan with the
// same skipping, not only the same hits.
class SimpleQueryExecutionTest : public LuxirTest {
protected:
  static constexpr int32_t SEGMENT_DOCS = 16384;

  struct Run {
    std::vector<std::pair<std::string, uint32_t>> hits;  // id and score bits
    std::optional<int64_t> found;
    std::vector<std::string> routes;
    std::map<std::string, int64_t> work;

    int64_t blocks() const { return work.at("docBlocks") + work.at("freqBlocks"); }
  };

  CollectionHelper helper{"simple_execution"};

  // Each segment's first documents repeat the words in short fields. The rest
  // hold them once in long fields and cannot compete with a full heap.
  void index(int32_t segments) {
    auto writer = helper.getIndexWriter();
    // A repeated query must not reuse the filter or count of the one before.
    writer->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
    writer->setMergeFactor(100);
    for (int32_t segment = 0; segment < segments; segment++) {
      std::vector<Doc> docs;
      for (int32_t doc = 0; doc < SEGMENT_DOCS; doc++) {
        std::string text = doc < 64 ? "common shared common shared"
            : doc % 2 ? "common a b c d e f g h i j k l m n o p"
                      : "common shared a b c d e f g h i j k l m n o p";
        docs.push_back(flatdoc("id", std::format("{}:{}", segment, doc), "title_w", text,
                               "body_w", text + " pad", "tag_s", doc % 4 ? "in" : "out"));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    ASSERT_EQ((size_t)segments, writer->snapshots.readers.getReader()->segments().size());
  }

  Run run(std::function_ref<void(OpCursor&)> query, bool filtered, int64_t countLimit, int64_t limit) {
    Run out;
    Signal::listen("conjunctionSelection", [&](void* payload, void*, void*) -> void* {
      auto& plan = *static_cast<SkipStats::ConjunctionSelection*>(payload);
      out.routes.push_back(std::format("segment {}: conjunction route {}, {} clauses, cost {}",
                                       plan.segment, plan.route, plan.clauses, plan.leadCost));
      return nullptr;
    });
    Signal::listen("topDocsCollector", [&](void* payload, void*, void*) -> void* {
      auto& selected = *static_cast<SkipStats::CollectorSelection*>(payload);
      out.routes.push_back(std::format("segment {}: collector {}", selected.segment, (int)selected.collector));
      return nullptr;
    });
    auto unlisten = scope_guard([] {
      Signal::unlisten("topDocsCollector");
      Signal::unlisten("conjunctionSelection");
    });
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("simple_execution").topDocs("q");
    query(top);
    if (filtered) top.matchFilter("tag_s", "in");
    top.fields({"id"}).getScores().limit(limit).countLimit(countLimit);
    SkipStatsScope stats;
    req->execute(1);
    out.work = {
      {"docBlocks", SkipStats::docBlocksDecoded},
      {"freqBlocks", SkipStats::tfreqBlocksDecoded},
      {"countBlocks", SkipStats::countBulkFillBlocks},
      {"countsBesideRanking", SkipStats::exactCountTopKCompositions + SkipStats::wholeTopKCountConstant},
      {"advances", SkipStats::advanceCalls},
      {"headerSteps", SkipStats::l0HeaderSteps + SkipStats::l1GroupSteps},
      {"maxScoreWindows", SkipStats::maxScoreOuterWindows},
      {"termSeeks", SkipStats::termDictionarySeeks},
      {"expansions", SkipStats::multitermExpansions + SkipStats::multitermUnionBuilds},
    };
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    if (const auto* list = req->docList(); list != nullptr) {
      out.found = list->found;
      const auto& ids = std::get<api::ColStr>(list->columns.at("id").kind).v;
      const auto& scores = std::get<api::ColFloat>(list->columns.at("_score_").kind).v;
      for (size_t i = 0; i < ids.size(); i++) {
        out.hits.emplace_back(ids[i], std::bit_cast<uint32_t>(scores[i]));
      }
    }
    return out;
  }

  void check(std::string_view q, std::initializer_list<std::string> fields, Operator op,
             std::function_ref<api::Query(std::pmr::memory_resource&)> ordinary) {
    auto simple = [&](OpCursor& top) {
      top.simpleQuery(q, fields);
      std::get<api::SimpleQuery>(top.rawQuery().kind).operator_ = op;
    };
    auto handBuilt = [&](OpCursor& top) { top.rawQuery() = ordinary(top.mr()); };
    for (bool filtered : {false, true}) {
      for (int64_t countLimit : {0, -1}) {
        SCOPED_TRACE(std::format("{} fields={} op={} filtered={} count_limit={}",
                                 q, fields.size(), (int)op, filtered, countLimit));
        Run expected = run(handBuilt, filtered, countLimit, 10);
        Run actual = run(simple, filtered, countLimit, 10);
        EXPECT_EQ(10u, actual.hits.size());
        EXPECT_EQ(countLimit != 0, actual.found.has_value());
        EXPECT_EQ(expected.hits, actual.hits);
        EXPECT_EQ(expected.found, actual.found);
        EXPECT_EQ(expected.routes, actual.routes);
        EXPECT_EQ(expected.work, actual.work);
        EXPECT_EQ(0, actual.work.at("expansions"));
        if (countLimit == 0) { EXPECT_FALSE(actual.routes.empty()); }
        // An exact count normally runs beside a ranking that still skips. A
        // conjunction of field groups, and a union with a boosted term, count
        // and rank in one full pass.
        bool weighted = std::ranges::any_of(fields, [](const auto& f) { return f.contains('^'); });
        if (countLimit == 0 || fields.size() == 1 || (op != Operator::AND && !weighted)) {
          Run exhaustive = run(simple, filtered, countLimit, -1);
          EXPECT_LT(2 * actual.blocks(), exhaustive.blocks());
        }
      }
    }
  }

  void checkShapes() {
    constexpr auto OR = Operator::OPERATOR_UNSPECIFIED;
    auto overFields = [](std::pmr::memory_resource& mr, std::string_view word) {
      return qb::boolean(mr, {}, {qb::match(mr, "title_w", word), qb::match(mr, "body_w", word)});
    };
    check("common", {"body_w"}, OR, [](auto& mr) { return qb::match(mr, "body_w", "common"); });
    check("common", {"title_w", "body_w"}, OR, [&](auto& mr) { return overFields(mr, "common"); });
    for (auto op : {OR, Operator::AND}) {
      check("common shared", {"body_w"}, op,
            [&](auto& mr) { return qb::match(mr, "body_w", "common shared", op); });
    }
    check("common shared", {"title_w", "body_w"}, OR, [&](auto& mr) {
      return qb::boolean(mr, {}, {overFields(mr, "common"), overFields(mr, "shared")});
    });
    check("common shared", {"title_w", "body_w"}, Operator::AND, [&](auto& mr) {
      return qb::boolean(mr, {overFields(mr, "common"), overFields(mr, "shared")});
    });
    // A weighted field is the same leaf with a boost.
    auto overWeighted = [](std::pmr::memory_resource& mr, std::string_view word) {
      return qb::boolean(mr, {}, {qb::boost(mr, qb::match(mr, "title_w", word), 3.0f), qb::match(mr, "body_w", word)});
    };
    check("common", {"body_w^3"}, OR,
          [](auto& mr) { return qb::boost(mr, qb::match(mr, "body_w", "common"), 3.0f); });
    check("common shared", {"title_w^3", "body_w^1"}, OR, [&](auto& mr) {
      return qb::boolean(mr, {}, {overWeighted(mr, "common"), overWeighted(mr, "shared")});
    });
    check("common shared", {"title_w^3", "body_w"}, Operator::AND, [&](auto& mr) {
      return qb::boolean(mr, {overWeighted(mr, "common"), overWeighted(mr, "shared")});
    });
  }
};

TEST_F(SimpleQueryExecutionTest, oneSegment) {
  ASSERT_NO_FATAL_FAILURE(index(1));
  checkShapes();
}

TEST_F(SimpleQueryExecutionTest, severalSegments) {
  ASSERT_NO_FATAL_FAILURE(index(3));
  checkShapes();
}
