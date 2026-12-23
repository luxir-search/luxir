// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Behavior tests for the simple_query arm end-to-end: request envelope
// validation, lowering through ProtobufQueryParser/QueryBuilder, match
// behavior over a real index, and the warnings channel on the response.

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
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
  run("pop_i:1*", "numeric_field_syntax");
  run("pop_i:10~1", "numeric_field_syntax");
  run("pop_i:abc", "numeric_field_value");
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
        "min_match":{},"qualifiers":{{"year":{{"fields":["year_i"],"filter":true}},"kind":{{"fields":["kind_s"],"filter":true}}}}}}}})",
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
  auto run = [&](std::string q, std::string_view options, bool quiet) {
    for (size_t at; (at = q.find("LONG")) != std::string::npos;) q.replace(at, 4, lengthy);
    auto req = localReq(strict.getSearchEngine());
    auto& top = req->collection("strict").topDocs("q").fields({"id"}).limit(-1);
    EXPECT_TRUE(api::read_json(top.rawQuery(), fmt::format(R"({{"simple_query":{{{}}}}})", options), top.mr(), &error)) << error;
    std::get<api::SimpleQuery>(top.rawQuery().kind).q = build::arenaStr(top.mr(), q);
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
      {"quick k:s1", own, "a"}, {"quick k:LONG", own, ""}, {"quick -k:LONG", own, "ab"}, {"quick | k:LONG", own, "ab"},
      // Phrases where the field has no positions are all of their words.
      {"\"quick brown\"", all, "acd"}, {"\"brown quick\"~0", and_, "bc"}, {"tags:\"quick brown\"~1", all, "c"},
      {"tags:\"quick fox\"", all, ""}, {"tags:(\"quick brown\")", all, "c"}, {"quick -\"quick brown\"", all, "b"},
      {"\"quick brown\"", and_, "ac"}, {"t:\"quick brown\"", own, "ac"}, {"f:\"quick brown\"", own, "c"}}) {
    EXPECT_EQ(c.ids, run(std::string(c.q), c.options, true)) << c.q;
  }
  // Whatever a name leads to, and whatever follows it.
  for (auto name : {"title", "tags", "stored", "sku", "short", "code", "count", "price", "ip", "day", "vec", "at", "attrs",
                    "attrs.a", "attrs.LONG", "sub", "sub.name", "id", "_version_", "none"}) {
    for (std::string_view value : {"x", "1", "x*", "1*", "xyz*", "x~", "1~1", "*", "\"a b\"", "\"a b\"~2", "\"1\"", "LONG", "LONG*",
                                   "LONG~", "\"LONG a\"", "(x 1 \"a b\" LONG x* xyz~)", "\\*", "\xff", "\"\xff \xe3\""}) {
      run(fmt::format("{}:{} -{}:{}", name, value, name, value), all, false);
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

TEST_F(SimpleQueryTest, emptyStringMatchesNothing) {
  EXPECT_EQ(0u, search("", {"title_un"}).size());
  EXPECT_EQ(0u, search("+ | -", {"title_un"}).size());
}

TEST_F(SimpleQueryTest, wholeInputStarMatchesAll) {
  EXPECT_EQ(3u, search("*", {"title_un"}).size());
}

TEST_F(SimpleQueryTest, expansionSplicesIntoRequestTree) {
  // after execution the simple_query arm has been replaced by its structured
  // expansion (same request-storage lifetime), so serializing the request
  // shows the canonical equivalent - the echo-mode contract, same as expr
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.simpleQuery("tag_s:scifi", {"title_un"}).fields({"id"}).limit(-1);
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_TRUE(std::holds_alternative<luxir::api::Match>(cur.rawQuery().kind));

  // a q that parses to nothing has no structured equivalent to splice; the
  // string arm stays put and the query matches no documents
  auto req2 = localReq(helper.getSearchEngine());
  auto& cur2 = req2->collection("main").topDocs("q");
  cur2.simpleQuery("+ | -", {"title_un"}).fields({"id"}).limit(-1);
  req2->execute();
  ASSERT_TRUE(req2->ok()) << req2->errorMsg();
  EXPECT_TRUE(std::holds_alternative<luxir::api::SimpleQuery>(cur2.rawQuery().kind));
  EXPECT_EQ(0u, req2->getDocs().size());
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
  };
  struct Book { std::string title, kind; int year; };
  // What a unit says of one book.  Only `filter` is the same for all of them.
  struct Says { bool holds, filter; };
  struct Part : Says { bool plus = false, pipe = false; };

  static constexpr std::string_view WORDS[] = {"dune", "messiah", "herbert", "site"};
  CollectionHelper helper{"typed"};
  std::vector<Book> books;
  enum class Names { OWN, SCHEMA, NONE } names = Names::OWN;
  bool all = false;  // the operator is AND
  int minMatch = 0;

  size_t upTo(size_t n) { return (size_t)rng.rint((uint64_t)n); }
  static std::string bare(const std::string& text) { return text[0] == '"' ? text.substr(1, text.size() - 2) : text; }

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

  std::string write(const std::vector<Unit>& units) const {
    std::string out;
    for (const Unit& u : units) {
      if (!out.empty()) out += u.pipe ? " | " : " ";
      if (u.sign != ' ') out += u.sign;
      if (!u.name.empty()) out += typed(u.name) + ":";
      out += u.members.empty() ? u.value : "(" + write(u.members) + ")";
    }
    return out;
  }

  // The words of a text in the title, in order if it is a phrase.
  bool inTitle(const Book& book, const std::string& text) const {
    auto has = [&](const std::string& words) { return (" " + book.title + " ").contains(" " + words + " "); };
    if (text[0] == '"') return has(bare(text));
    size_t colon = text.find(':');
    if (colon < text.size() - 1 && std::isalpha(text[colon + 1])) return false;  // site:dune is one word
    bool some = false, every = true;
    for (auto part : std::views::split(text, ':')) {
      if (part.empty()) continue;  // after "site:"
      bool found = has(std::string(part.begin(), part.end()));
      some |= found;
      every &= found;
    }
    return all ? every : some;
  }

  // A value in a field, or if that cannot read it, in the one around the group.
  Says value(const Book& book, std::span<const std::string> names, const std::string& text) const {
    std::string bare = TypedInputTest::bare(text);
    for (const auto& name : names | std::views::reverse) {
      if (name == "k") return {book.kind == bare, true};
      if (name == "p") return {book.kind == bare || std::to_string(book.year) == bare, true};
      if (name == "y" && (bare == "1965" || bare == "2000")) return {book.year == std::stoi(bare), true};
      if (name == "t") break;
    }
    return {inTitle(book, text), false};
  }

  // The parts that a unit is for the level it stands in.
  void add(const Book& book, std::vector<std::string>& names, const Unit& u, bool pipe, std::vector<Part>& parts) const {
    bool named = this->names != Names::NONE && (u.name == "t" || u.name == "k" || u.name == "y" || u.name == "p");
    auto inside = [&]() -> Says {
      if (named) names.push_back(u.name);
      Says says = u.members.empty() ? value(book, names, u.value) : eval(book, names, u.members, 0);
      if (named) names.pop_back();
      return says;
    };
    bool plus = u.sign == '+';
    if (named && u.members.empty()) {
      // A value that the name cannot read leaves the name as text before it.
      if (u.name == "y" && !u.value.contains("1965") && !u.value.contains("2000")) named = false;
    }
    if (named || u.name.empty()) {
      parts.push_back({inside(), plus, pipe});
    } else if (u.members.empty() && u.value[0] != '"') {
      parts.push_back({value(book, names, u.name + ":" + u.value), plus, pipe});
    } else {
      Says name = value(book, names, u.name), rest = inside();
      if (all || u.sign != ' ') {  // one unit, as if in parentheses
        parts.push_back({judge({{name}, {rest}}, false, false, 0), plus, pipe});
      } else {
        parts.push_back({name, false, pipe});
        parts.push_back({rest, false, false});
      }
    }
  }

  Says eval(const Book& book, std::vector<std::string>& names, const std::vector<Unit>& units, int least) const {
    std::vector<Part> parts;
    bool excluded = false, excludesValue = false, reaches = false;
    for (const Unit& u : units) {
      if (u.sign != '-') {
        add(book, names, u, u.pipe && reaches, parts);
        reaches = true;
        continue;
      }
      std::vector<Part> one;
      add(book, names, u, false, one);
      excluded |= one[0].holds;
      excludesValue |= one[0].filter;
      reaches &= u.pipe;  // '|' on both sides reaches through
    }
    return judge(parts, excluded, excludesValue, least);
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
  for (int round = 0; round < 3000; round++) {
    auto units = level(2);
    names = (Names)upTo(3);
    all = upTo(2) == 0;
    std::set<std::string> texts;
    minMatch = (int)upTo(repeats(units, texts) ? 2 : 3);  // for min_match the engine takes equal clauses together
    std::string q = write(units);
    SCOPED_TRACE(fmt::format("{}: {} min_match {}", q, all ? "and" : "or", minMatch));
    std::vector<size_t> wanted, found;
    std::vector<std::string> around;
    for (size_t i = 0; i < books.size(); i++) {
      if (eval(books[i], around, units, minMatch).holds) wanted.push_back(i);
    }
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("typed").topDocs("q").fields({"id"}).limit(-1);
    std::string error;
    std::string_view qualifiers = names == Names::NONE ? "{}" : names == Names::SCHEMA
        ? R"({"*":{"filter":true},"*_un":{},"p":{"fields":["year_i","kind_s"],"filter":true}})"
        : R"({"t":{"fields":["title_un"]},"k":{"fields":["kind_s"],"filter":true},"y":{"fields":["year_i"],"filter":true},
            "p":{"fields":["year_i","kind_s"],"filter":true}})";
    ASSERT_TRUE(api::read_json(top.rawQuery(), fmt::format(R"({{"simple_query":{{"fields":["title_un"],"operator":"{}","min_match":{},
        "qualifiers":{}}}}})", all ? "and" : "or", minMatch, qualifiers), top.mr(), &error)) << error;
    std::get<api::SimpleQuery>(top.rawQuery().kind).q = q;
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
