// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Parse tests for ExprParser: (string, schema, options) -> api::Query subtree,
// no engine.  Structural assertions on the emitted tree plus the rigorous
// parse-error contract (expr never degrades; errors carry byte offsets).
// Behaviors adapted from Lucene's classic TestQueryParser where the dialects
// overlap (precedence, ranges, decorations), with the deliberate deviations
// pinned: bare words error, +/- and AND/OR do not mix, positional specials
// instead of reserved-char sprawl.

#include <gtest/gtest.h>

#include <memory_resource>
#include <string>
#include <vector>

#include "luxir/query/ExprParser.h"
#include "luxir/schema/Schema.h"

#include "test/LuxirTest.h"

using namespace std;
using namespace luxir;

using Operator = luxir::api::Match_::Operator;

class ExprParserTest : public LuxirTest {
public:
  std::pmr::monotonic_buffer_resource arena;
  std::shared_ptr<Schema> schema = Schema::createDefaultSchema();
  std::vector<std::pair<std::string_view, ::hpp_proto::indirect_view<api::Val>>> varPairs;
  std::vector<api::Val> varVals;

  ExprParserTest() {
    // title/body analyzed text; status/url unanalyzed strings; count/rating/
    // created numeric column fields
    schema->fieldTypeMap["title"] = std::make_shared<TextFieldType>("title");
    schema->fieldTypeMap["body"] = std::make_shared<TextFieldType>("body");
    schema->fieldTypeMap["status"] = std::make_shared<StrFieldType>("status");
    schema->fieldTypeMap["url"] = std::make_shared<StrFieldType>("url");
    schema->fieldTypeMap["count"] = std::make_shared<IntFieldType>("count");
    schema->fieldTypeMap["rating"] = std::make_shared<FloatFieldType>("rating");
    schema->fieldTypeMap["created"] = std::make_shared<DateFieldType>("created");
    varVals.reserve(16);  // stable addresses for the map entries
  }

  void bindVar(std::string_view name, api::Val v) {
    varVals.push_back(v);
    varPairs.push_back({name, ::hpp_proto::indirect_view<api::Val>{&varVals.back()}});
  }

  const api::Query* parse(std::string_view q) {
    ExprOptions opts;
    opts.schema = schema.get();
    opts.vars = api::Vars(std::span(varPairs.data(), varPairs.size()));
    return parseExpr(q, opts, arena);
  }

  // parse expecting an error; returns the message
  std::string parseErr(std::string_view q) {
    try {
      parse(q);
    } catch (const std::exception& e) {
      return e.what();
    }
    ADD_FAILURE() << "expected a parse error for: " << q;
    return {};
  }

  static void expectContains(const std::string& msg, std::string_view needle) {
    EXPECT_NE(msg.find(needle), std::string::npos) << "message: " << msg;
  }

  // --- structural accessors (assert the arm, return it) ---
  static const api::Match& asMatch(const api::Query& q) {
    const auto* m = std::get_if<api::Match>(&q.kind);
    EXPECT_NE(nullptr, m);
    return *m;
  }
  static const api::BooleanQuery& asBool(const api::Query& q) {
    const auto* b = std::get_if<api::BooleanQuery>(&q.kind);
    EXPECT_NE(nullptr, b);
    return *b;
  }
  static const api::PhraseQuery& asPhrase(const api::Query& q) {
    const auto* p = std::get_if<api::PhraseQuery>(&q.kind);
    EXPECT_NE(nullptr, p);
    return *p;
  }
  static const api::PrefixQuery& asPrefix(const api::Query& q) {
    const auto* p = std::get_if<api::PrefixQuery>(&q.kind);
    EXPECT_NE(nullptr, p);
    return *p;
  }
  static const api::ExistsQuery& asExists(const api::Query& q) {
    const auto* e = std::get_if<api::ExistsQuery>(&q.kind);
    EXPECT_NE(nullptr, e);
    return *e;
  }
  static const api::FuzzyQuery& asFuzzy(const api::Query& q) {
    const auto* f = std::get_if<api::FuzzyQuery>(&q.kind);
    EXPECT_NE(nullptr, f);
    return *f;
  }
  static const api::RangeQuery& asRange(const api::Query& q) {
    const auto* r = std::get_if<api::RangeQuery>(&q.kind);
    EXPECT_NE(nullptr, r);
    return *r;
  }
  static const api::BoostQuery& asBoost(const api::Query& q) {
    const auto* b = std::get_if<api::BoostQuery>(&q.kind);
    EXPECT_NE(nullptr, b);
    return *b;
  }
  static const api::ConstantScoreQuery& asConstantScore(const api::Query& q) {
    const auto* c = std::get_if<api::ConstantScoreQuery>(&q.kind);
    EXPECT_NE(nullptr, c);
    return *c;
  }
  static const api::RescoreQuery& asRescore(const api::Query& q) {
    const auto* r = std::get_if<api::RescoreQuery>(&q.kind);
    EXPECT_NE(nullptr, r);
    return *r;
  }
  static std::string_view matchVal(const api::Query& q) {
    const auto& m = asMatch(q);
    return m.val.has_value() ? m.val->asString() : std::string_view{};
  }
  static std::string_view valStr(const ::hpp_proto::optional_indirect_view<api::Val>& v) {
    return v.has_value() ? v->asString() : std::string_view{};
  }
};

// ---------- fielded terms and arm selection ----------

TEST_F(ExprParserTest, fieldedTerm) {
  const auto& m = asMatch(*parse("title:dune"));
  EXPECT_EQ("title", m.field);
  EXPECT_EQ("dune", valStr(m.val));
  EXPECT_EQ(Operator::OPERATOR_UNSPECIFIED, m.operator_);
}

TEST_F(ExprParserTest, numericFieldTermIsMatch) {
  // arm choice follows the SCHEMA, never the value's lexical shape
  EXPECT_EQ("10", matchVal(*parse("count:10")));
  EXPECT_EQ("-5", matchVal(*parse("count:-5")));  // '-' after ':' binds to the value
  EXPECT_EQ("3.5", matchVal(*parse("rating:3.5")));
}

TEST_F(ExprParserTest, unknownFieldErrors) {
  expectContains(parseErr("bogus:x"), "unknown field 'bogus'");
  expectContains(parseErr("bogus:x"), "byte 0");
}

TEST_F(ExprParserTest, bareWordErrorsAndNamesFixes) {
  auto msg = parseErr("dune");
  expectContains(msg, "unfielded term 'dune'");
  expectContains(msg, "simple_query");
}

TEST_F(ExprParserTest, phraseArmPerFieldType) {
  // analyzed TEXT: a positional phrase
  const auto& p = asPhrase(*parse("title:\"dune messiah\""));
  EXPECT_EQ("title", p.field);
  EXPECT_EQ("dune messiah", p.text);
  // unanalyzed STRING: one exact term
  EXPECT_EQ("in stock", matchVal(*parse("status:\"in stock\"")));
  // numeric: quotes only delimit
  EXPECT_EQ("10", matchVal(*parse("count:\"10\"")));
  // single quotes work the same (JSON friendliness)
  EXPECT_EQ("dune messiah", asPhrase(*parse("title:'dune messiah'")).text);
}

TEST_F(ExprParserTest, phraseSlopSuffixIsStrict) {
  EXPECT_EQ(2, asPhrase(*parse("title:\"dune messiah\"~2")).slop);
  EXPECT_EQ(0, asPhrase(*parse("title:'dune messiah'~0")).slop);

  for (std::string_view q : {"title:\"a b\"~", "title:\"a b\"~-1",
                             "title:\"a b\"~xyz", "title:\"a b\"~2x",
                             "title:\"a b\"~2147483648"}) {
    auto msg = parseErr(q);
    expectContains(msg, "phrase slop");
    expectContains(msg, "byte");
  }

  expectContains(parseErr("status:\"in stock\"~2"), "non-TEXT field 'status'");
  expectContains(parseErr("count:\"10\"~2"), "non-TEXT field 'count'");

  // slop and score decorations compose: sloppy phrase inside the wrapper
  const auto& sloppyBoosted = asBoost(*parse("title:\"dune messiah\"~2^3"));
  ASSERT_TRUE(sloppyBoosted.query.has_value());
  EXPECT_EQ(2, asPhrase(*sloppyBoosted.query).slop);
  EXPECT_FLOAT_EQ(3.0f, *sloppyBoosted.boost);
}

TEST_F(ExprParserTest, positionalSpecialsNeedNoEscaping) {
  // ':' splits only at the first colon; '*' and '~' only at token end
  EXPECT_EQ("https://x.com/a?b=1", matchVal(*parse("url:https://x.com/a?b=1")));
  EXPECT_EQ("12:30:00", matchVal(*parse("status:12:30:00")));
  EXPECT_EQ("a*b", matchVal(*parse("status:a*b")));
  EXPECT_EQ("a~b", matchVal(*parse("status:a~b")));
  EXPECT_EQ("a~2x", matchVal(*parse("status:a~2x")));
  EXPECT_EQ("a^b", matchVal(*parse("status:a^b")));
}

TEST_F(ExprParserTest, quotesArePositionalToo) {
  // a quote is special only where a value can begin; mid-word it is a byte,
  // so apostrophes in ordinary text do not need escaping
  EXPECT_EQ("don't", matchVal(*parse("title:don't")));
  EXPECT_EQ("say\"hi\"", matchVal(*parse("status:say\"hi\"")));

  const auto& b = asBool(*parse("title:(can't won't)"));
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("can't", matchVal(b.optional[0]));
  EXPECT_EQ("won't", matchVal(b.optional[1]));

  // raw-text function arguments carry apostrophes through verbatim
  const auto& m = asMatch(*parse("match(don't stop, field=title)"));
  EXPECT_EQ("don't stop", valStr(m.val));
  // ...and a WHOLE-value quote still protects grammar characters
  EXPECT_EQ("a, don't", valStr(asMatch(*parse("match(\"a, don't\", field=title)")).val));

  // fuzzy suffix still binds after a quote byte
  EXPECT_EQ("don't", asFuzzy(*parse("title:don't~1")).term);
}

TEST_F(ExprParserTest, escapes) {
  EXPECT_EQ("a:b", matchVal(*parse("status:a\\:b")));   // escaped colon does not split
  EXPECT_EQ("ab*", matchVal(*parse("status:ab\\*")));   // escaped star is literal
  EXPECT_EQ("a b", matchVal(*parse("status:a\\ b")));   // escaped space joins
  EXPECT_EQ("say \"hi\"", matchVal(*parse("status:\"say \\\"hi\\\"\"")));
  expectContains(parseErr("status:a\\"), "dangling '\\'");
}

// ---------- boolean composition ----------

TEST_F(ExprParserTest, juxtapositionIsShould) {
  const auto& b = asBool(*parse("title:a title:b"));
  EXPECT_EQ(2u, b.optional.size());
  EXPECT_TRUE(b.required.empty());
  EXPECT_EQ("a", matchVal(b.optional[0]));
  EXPECT_EQ("b", matchVal(b.optional[1]));
}

TEST_F(ExprParserTest, plusMinusBuckets) {
  const auto& b = asBool(*parse("+title:a title:b -title:c"));
  ASSERT_EQ(1u, b.required.size());
  ASSERT_EQ(1u, b.optional.size());
  ASSERT_EQ(1u, b.prohibited.size());
  EXPECT_EQ("a", matchVal(b.required[0]));
  EXPECT_EQ("b", matchVal(b.optional[0]));
  EXPECT_EQ("c", matchVal(b.prohibited[0]));
}

TEST_F(ExprParserTest, singleClauseUnwraps) {
  EXPECT_EQ("a", matchVal(*parse("title:a")));
  const auto& required = asBool(*parse("+title:a"));
  ASSERT_EQ(1u, required.required.size());
  EXPECT_EQ("a", matchVal(required.required[0]));
  EXPECT_EQ("a", matchVal(*parse("(title:a)")));  // group of one is itself
}

TEST_F(ExprParserTest, pureNegativeGetsMatchAll) {
  const auto& b = asBool(*parse("-title:a"));
  ASSERT_EQ(1u, b.required.size());
  EXPECT_TRUE(std::holds_alternative<bool>(b.required[0].kind));
  ASSERT_EQ(1u, b.prohibited.size());
  EXPECT_EQ("a", matchVal(b.prohibited[0]));
  // several negatives fold into ONE all-except level
  const auto& b2 = asBool(*parse("-title:a -title:b"));
  EXPECT_EQ(1u, b2.required.size());
  EXPECT_EQ(2u, b2.prohibited.size());
}

TEST_F(ExprParserTest, andOrPrecedence) {
  // a OR b AND c == a OR (b AND c)
  const auto& b = asBool(*parse("title:a OR title:b AND title:c"));
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("a", matchVal(b.optional[0]));
  const auto& andRun = asBool(b.optional[1]);
  EXPECT_EQ(2u, andRun.required.size());
}

TEST_F(ExprParserTest, notUnderAndMergesProhibited) {
  const auto& b = asBool(*parse("title:a AND NOT title:b"));
  ASSERT_EQ(1u, b.required.size());
  ASSERT_EQ(1u, b.prohibited.size());
  EXPECT_EQ("a", matchVal(b.required[0]));
  EXPECT_EQ("b", matchVal(b.prohibited[0]));
}

TEST_F(ExprParserTest, notAloneAndUnderOr) {
  const auto& b = asBool(*parse("NOT title:a"));
  EXPECT_EQ(1u, b.required.size());  // non-scoring match-all
  EXPECT_EQ(1u, b.prohibited.size());

  // a OR NOT b: the NOT leg is its own all-except node
  const auto& o = asBool(*parse("title:a OR NOT title:b"));
  ASSERT_EQ(2u, o.optional.size());
  const auto& leg = asBool(o.optional[1]);
  EXPECT_EQ(1u, leg.prohibited.size());
}

TEST_F(ExprParserTest, mixingErrors) {
  expectContains(parseErr("+title:a AND title:b"), "+/- prefixes cannot mix with AND/OR");
  expectContains(parseErr("title:a title:b AND title:c"),
                 "mix of AND/OR and juxtaposed clauses");
  expectContains(parseErr("AND title:a"), "cannot start with AND/OR");
  expectContains(parseErr("title:a AND"), "expected a clause after AND/OR");
  expectContains(parseErr("title:a AND OR title:b"), "cannot be used as a term");
  expectContains(parseErr("- title:a"), "immediately after '-'");
  expectContains(parseErr("NOT NOT title:a"), "at most one of +/-/NOT");
}

TEST_F(ExprParserTest, groupsNestAndKeepMode) {
  // groups let infix and prefix styles compose across levels
  const auto& b = asBool(*parse("+(title:a OR title:b) -status:x"));
  ASSERT_EQ(1u, b.required.size());
  EXPECT_EQ(2u, asBool(b.required[0]).optional.size());
  EXPECT_EQ(1u, b.prohibited.size());
  expectContains(parseErr("()"), "empty parentheses");
  expectContains(parseErr("(title:a"), "unmatched '('");
  expectContains(parseErr("title:a)"), "unexpected ')'");
}

// ---------- field groups (boolean scopes with distribution) ----------

TEST_F(ExprParserTest, fieldGroupDistributes) {
  const auto& b = asBool(*parse("title:(dune OR messiah)"));
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("title", asMatch(b.optional[0]).field);
  EXPECT_EQ("dune", matchVal(b.optional[0]));
  EXPECT_EQ("title", asMatch(b.optional[1]).field);
  EXPECT_EQ("messiah", matchVal(b.optional[1]));
}

TEST_F(ExprParserTest, fieldGroupJuxtapositionAndDecorations) {
  const auto& b = asBool(*parse("title:(dune mess* fuzz~1 \"a b\")"));
  ASSERT_EQ(4u, b.optional.size());
  EXPECT_EQ("dune", matchVal(b.optional[0]));
  EXPECT_EQ("mess", asPrefix(b.optional[1]).prefix);
  EXPECT_EQ("fuzz", asFuzzy(b.optional[2]).term);
  EXPECT_EQ("a b", asPhrase(b.optional[3]).text);
}

TEST_F(ExprParserTest, numericScopeSignBindsToValue) {
  // in a numeric field's group, '-' before a number is the value's sign
  EXPECT_EQ("-5", matchVal(*parse("count:(-5)")));
  EXPECT_EQ("-.5", matchVal(*parse("rating:(-.5)")));

  const auto& b = asBool(*parse("count:(10 -5)"));
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("10", matchVal(b.optional[0]));
  EXPECT_EQ("-5", matchVal(b.optional[1]));

  // exclusion in a numeric scope is spelled NOT
  const auto& n = asBool(*parse("count:(NOT -5)"));
  ASSERT_EQ(1u, n.prohibited.size());
  EXPECT_EQ("-5", matchVal(n.prohibited[0]));

  // '-' before a non-number, or in a non-numeric scope, is still an operator
  const auto& t = asBool(*parse("title:(-foo)"));
  ASSERT_EQ(1u, t.prohibited.size());
  EXPECT_EQ("foo", matchVal(t.prohibited[0]));
  const auto& a = asBool(*parse("count:(-abc)"));
  ASSERT_EQ(1u, a.prohibited.size());
}

TEST_F(ExprParserTest, fieldGroupInnerOverrideAndRanges) {
  const auto& b = asBool(*parse("title:(dune OR status:live)"));
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("status", asMatch(b.optional[1]).field);

  const auto& r = asBool(*parse("count:(>=10 AND <20)"));
  ASSERT_EQ(2u, r.required.size());
  EXPECT_EQ("10", valStr(asRange(r.required[0]).gte));
  EXPECT_EQ("20", valStr(asRange(r.required[1]).lt));
}

// ---------- ranges and comparisons ----------

TEST_F(ExprParserTest, ranges) {
  const auto& r = asRange(*parse("count:[1 TO 10]"));
  EXPECT_EQ("count", r.field);
  EXPECT_EQ("1", valStr(r.gte));
  EXPECT_EQ("10", valStr(r.lte));
  EXPECT_FALSE(r.gt.has_value());

  const auto& ex = asRange(*parse("count:{1 TO 10}"));
  EXPECT_EQ("1", valStr(ex.gt));
  EXPECT_EQ("10", valStr(ex.lt));

  const auto& mixed = asRange(*parse("count:[1 TO 10}"));
  EXPECT_TRUE(mixed.gte.has_value());
  EXPECT_TRUE(mixed.lt.has_value());

  const auto& open = asRange(*parse("count:[* TO 10]"));
  EXPECT_FALSE(open.gte.has_value());
  EXPECT_FALSE(open.gt.has_value());
  EXPECT_EQ("10", valStr(open.lte));

  // date endpoints carry colons without escaping
  const auto& d = asRange(*parse("created:[2020-01-01T10:30:00Z TO *]"));
  EXPECT_EQ("2020-01-01T10:30:00Z", valStr(d.gte));
  EXPECT_FALSE(d.lte.has_value());
}

TEST_F(ExprParserTest, comparisons) {
  EXPECT_EQ("1990", valStr(asRange(*parse("count:>=1990")).gte));
  EXPECT_EQ("1990", valStr(asRange(*parse("count:>1990")).gt));
  EXPECT_EQ("1990", valStr(asRange(*parse("count:<=1990")).lte));
  EXPECT_EQ("1990", valStr(asRange(*parse("count:<1990")).lt));
}

TEST_F(ExprParserTest, juxtaposedSameFieldRangesError) {
  // count:(>5 <10) as OR matches nearly everything; make the writer pick
  expectContains(parseErr("count:(>5 <10)"), "combine as OR");
  expectContains(parseErr("count:[1 TO 5] count:[10 TO 20]"), "combine as OR");
  // explicit operators, required prefixes, and different fields are all fine
  EXPECT_EQ(2u, asBool(*parse("count:(>5 AND <10)")).required.size());
  EXPECT_EQ(2u, asBool(*parse("count:(>5 OR <10)")).optional.size());
  EXPECT_EQ(2u, asBool(*parse("count:(+>5 +<10)")).required.size());
  EXPECT_EQ(2u, asBool(*parse("count:* rating:*")).optional.size());
}

TEST_F(ExprParserTest, termRanges) {
  // term-backed fields take ranges too (byte order over the terms dictionary)
  const auto& r = asRange(*parse("status:[alpha TO mike]"));
  EXPECT_EQ("status", r.field);
  EXPECT_EQ("alpha", valStr(r.gte));
  EXPECT_EQ("mike", valStr(r.lte));
  EXPECT_EQ("m", valStr(asRange(*parse("status:>=m")).gte));
  EXPECT_EQ("m", valStr(asRange(*parse("title:{m TO *]")).gt));
}

TEST_F(ExprParserTest, rangeErrors) {
  expectContains(parseErr("count:[1 TO 2"), "expected ']' or '}'");
  expectContains(parseErr("count:[1 2]"), "expected TO");
  expectContains(parseErr("count:[TO 2]"), "expected a range endpoint");
  expectContains(parseErr("count:>="), "expected a range endpoint");
  expectContains(parseErr("[1 TO 2]"), "a range needs a field");
}

// ---------- decorations ----------

TEST_F(ExprParserTest, prefixAndFuzzy) {
  EXPECT_EQ("mess", asPrefix(*parse("title:mess*")).prefix);
  EXPECT_EQ("stat", asPrefix(*parse("status:stat*")).prefix);
  EXPECT_EQ("10", asPrefix(*parse("count:10*")).prefix);

  const auto& f = asFuzzy(*parse("title:dune~"));
  EXPECT_EQ("dune", f.term);
  EXPECT_FALSE(f.max_edits.has_value());  // bare ~ = AUTO, not Lucene's 2

  EXPECT_EQ(1, *asFuzzy(*parse("title:dune~1")).max_edits);
  EXPECT_EQ(2, *asFuzzy(*parse("title:dune~2")).max_edits);
  EXPECT_EQ("dune", matchVal(*parse("title:dune~0")));  // ~0 = exact
}

TEST_F(ExprParserTest, decorationErrors) {
  expectContains(parseErr("title:dune~3"), "exceeds the maximum of 2");
  // old Lucene float similarity: a teaching error, not a silent literal
  expectContains(parseErr("title:roam~0.8"), "whole number of edits");
  expectContains(parseErr("count:10~1"), "Fuzzy query is not supported on int field");
  expectContains(parseErr("title:ab*~1"), "cannot combine '*' and '~'");
}

TEST_F(ExprParserTest, scoreDecorationsLowerToWrappers) {
  const auto& boosted = asBoost(*parse("title:dune^2"));
  ASSERT_TRUE(boosted.query.has_value());
  EXPECT_FLOAT_EQ(2.0f, *boosted.boost);
  EXPECT_EQ("dune", matchVal(*boosted.query));

  const auto& constant = asConstantScore(*parse("title:dune^=1.5"));
  ASSERT_TRUE(constant.query.has_value());
  EXPECT_FLOAT_EQ(1.5f, *constant.score);
  EXPECT_EQ("dune", matchVal(*constant.query));

  const auto& group = asBoost(*parse("(title:dune OR title:messiah)^3"));
  EXPECT_EQ(2u, asBool(*group.query).optional.size());
  const auto& phrase = asBoost(*parse("title:\"dune messiah\"^4"));
  EXPECT_EQ("dune messiah", asPhrase(*phrase.query).text);
}

TEST_F(ExprParserTest, boostFunctionForm) {
  const auto& boosted = asBoost(*parse("boost(match(dune, field=title), boost=2)"));
  ASSERT_TRUE(boosted.query.has_value());
  EXPECT_FLOAT_EQ(2.0f, *boosted.boost);
  EXPECT_EQ("dune", matchVal(*boosted.query));
}

TEST_F(ExprParserTest, rescoreFunctionHasQueryAndValuePositions) {
  const auto& rescore =
      asRescore(*parse("rescore(title:luxir, mul(score,$factor))"));
  ASSERT_TRUE(rescore.query.has_value());
  EXPECT_EQ("luxir", matchVal(*rescore.query));
  EXPECT_EQ("mul(score,$factor)", rescore.expr);

  const auto& named =
      asRescore(*parse("rescore(query=title:luxir, expr=add(score,count))"));
  EXPECT_EQ("add(score,count)", named.expr);
}

TEST_F(ExprParserTest, scoreDecorationErrors) {
  expectContains(parseErr("title:dune^"), "requires a number");
  expectContains(parseErr("title:dune^="), "requires a number");
  expectContains(parseErr("title:dune^2^3"), "at most one score decoration");
  expectContains(parseErr("title:dune^2^=3"), "at most one score decoration");
  expectContains(parseErr("title:dune^-2"), "must not be negative");
}

TEST_F(ExprParserTest, existsAndMatchAll) {
  EXPECT_TRUE(std::holds_alternative<bool>(parse("*:*")->kind));

  EXPECT_EQ("title", asExists(*parse("title:*")).field);
  EXPECT_EQ("count", asExists(*parse("count:*")).field);
}

// ---------- $var binding ----------

TEST_F(ExprParserTest, varBinding) {
  api::Val s;
  s.kind = std::string_view("dune messiah");
  bindVar("q", s);
  api::Val n;
  n.kind = (int64_t)42;
  bindVar("n", n);

  // bound as VALUES, never re-parsed: the whole string is one Match value
  EXPECT_EQ("dune messiah", matchVal(*parse("title:$q")));
  // the Val splices verbatim, arm and all
  const auto& m = asMatch(*parse("count:$n"));
  EXPECT_EQ(42, m.val->asInt());
  // range endpoints too
  EXPECT_EQ(42, asRange(*parse("count:>=$n")).gte->asInt());
}

TEST_F(ExprParserTest, varErrors) {
  expectContains(parseErr("title:$nope"), "undefined variable $nope");
  expectContains(parseErr("$x"), "a $variable is a value, not a clause");
  // '$' mid-token is a literal byte
  EXPECT_EQ("costs$5", matchVal(*parse("status:costs$5")));
  // in a positional slot only a name alone is a variable
  EXPECT_EQ("$5 mug", valStr(asMatch(*parse("match($5 mug, field=title)")).val));
  EXPECT_EQ("$5] mug", valStr(asMatch(*parse("match($5] mug, field=title)")).val));
  expectContains(parseErr("match($5, field=title)"), "undefined variable $5");
}

TEST_F(ExprParserTest, varArguments) {
  const int64_t numbers[] = {0, 2};
  api::Val list, none, weight;
  list.kind = api::ArrInt{numbers};
  none.kind = api::ArrVal{};
  weight.kind = 2.0f;
  bindVar("list", list);
  bindVar("none", none);
  bindVar("weight", weight);
  const auto& phrase = std::get<api::PhraseQuery>(parse("phrase(field=title, terms=[red, mug], positions=$list)")->kind);
  EXPECT_TRUE(std::ranges::equal(numbers, phrase.positions));
  EXPECT_TRUE(std::get<api::PhraseQuery>(parse("phrase(field=title, terms=$none, positions=$none)")->kind).positions.empty());
  EXPECT_EQ(2.0f, std::get<api::BoostQuery>(parse("boost(title:dune, boost=$weight)")->kind).boost);
  // the score is an expression in both spellings and keeps its names
  for (auto text : {"rescore(title:dune, $weight)", "rescore(title:dune, expr=$weight)"}) {
    EXPECT_EQ("$weight", std::get<api::RescoreQuery>(parse(text)->kind).expr);
  }
  for (auto text : {"rescore(title:dune, $nope, 7)", "rescore(title:dune, $nope, expr=7)"}) {
    expectContains(parseErr(text), "duplicate argument 'expr'");
  }
}

// ---------- the function form ----------

TEST_F(ExprParserTest, functionMatch) {
  // raw-text positional: multi-word, unquoted; named args follow
  const auto& m = asMatch(*parse("match(dune messiah, field=title, operator=AND, min_match=2)"));
  EXPECT_EQ("title", m.field);
  EXPECT_EQ("dune messiah", valStr(m.val));
  EXPECT_EQ(Operator::AND, m.operator_);
  EXPECT_EQ(2, m.min_match);
  // quotes PROTECT, never MEAN: quoted and unquoted deliver the same bytes
  EXPECT_EQ("dune messiah", valStr(asMatch(*parse("match(\"dune messiah\", field=title)")).val));
  EXPECT_EQ("a, b", valStr(asMatch(*parse("match(\"a, b\", field=title)")).val));
}

TEST_F(ExprParserTest, functionVariety) {
  const auto& p = asPhrase(*parse("phrase(dune messiah, field=title)"));
  EXPECT_EQ("dune messiah", p.text);
  EXPECT_EQ(7, asPhrase(*parse("phrase(dune messiah, field=title, slop=7)")).slop);

  const auto* mpp = std::get_if<api::MatchPhrasePrefixQuery>(&parse(
      "match_phrase_prefix(dune mess, field=title, slop=1, max_expansions=5)")->kind);
  ASSERT_NE(nullptr, mpp);
  EXPECT_EQ("dune mess", mpp->text);
  EXPECT_EQ("title", mpp->field);
  EXPECT_EQ(1, mpp->slop);
  EXPECT_EQ(5, mpp->max_expansions);

  const auto& f = asFuzzy(*parse("fuzzy(smith, field=status, max_edits=2, prefix_length=0)"));
  EXPECT_EQ("smith", f.term);
  EXPECT_EQ(2, *f.max_edits);
  EXPECT_EQ(0, *f.prefix_length);

  const auto& ff = asFuzzy(*parse("fuzzy(smith, field=status, fuzziness=\"AUTO:3,6\", "
                                  "transpositions=false, rewrite=CONSTANT_SCORE, rewrite_size=5)"));
  EXPECT_EQ("AUTO:3,6", *ff.fuzziness);
  EXPECT_FALSE(*ff.transpositions);
  EXPECT_EQ(api::FuzzyRewrite::CONSTANT_SCORE, ff.rewrite);
  EXPECT_EQ(5, ff.rewrite_size);

  const auto& fm = asMatch(*parse("match(dune messiah, field=title, fuzziness=AUTO, "
                                  "prefix_length=0, fuzzy_rewrite=top_terms_boost)"));
  EXPECT_EQ("AUTO", *fm.fuzziness);
  EXPECT_EQ(0, *fm.prefix_length);
  EXPECT_EQ(api::FuzzyRewrite::TOP_TERMS_BOOST, *fm.fuzzy_rewrite);
  expectContains(parseErr("fuzzy(x, field=status, rewrite=SOMETIMES)"),
                 "expects TOP_TERMS_BLENDED_FREQS");

  const auto& pre = asPrefix(*parse("prefix(mess, field=title)"));
  EXPECT_EQ("mess", pre.prefix);

  const auto& r = asRange(*parse("range(field=count, gte=1990, lt=2000)"));
  EXPECT_EQ("1990", valStr(r.gte));
  EXPECT_EQ("2000", valStr(r.lt));

  EXPECT_TRUE(std::holds_alternative<bool>(parse("all()")->kind));
  EXPECT_EQ("title", asExists(*parse("exists(title)")).field);

  const auto* cs = std::get_if<api::ConstantScoreQuery>(&parse("constant_score(status:live, score=2.5)")->kind);
  ASSERT_NE(nullptr, cs);
  EXPECT_FLOAT_EQ(2.5f, *cs->score);
  EXPECT_EQ("live", matchVal(*cs->query));
}

TEST_F(ExprParserTest, functionBooleanAndLists) {
  const auto* bq = std::get_if<api::BooleanQuery>(
      &parse("boolean(required=[status:live, title:dune], optional=[title:messiah], min_match=1)")->kind);
  ASSERT_NE(nullptr, bq);
  EXPECT_EQ(2u, bq->required.size());
  EXPECT_EQ(1u, bq->optional.size());
  EXPECT_EQ(1, bq->min_match);

  const auto* sq = std::get_if<api::SimpleQuery>(
      &parse("simple_query(dune messiah, fields=[title^3, body], operator=AND)")->kind);
  ASSERT_NE(nullptr, sq);
  EXPECT_EQ("dune messiah", sq->q.value_or(std::string_view{}));
  ASSERT_EQ(2u, sq->fields.size());
  EXPECT_EQ("title", sq->fields[0].field);
  EXPECT_EQ(3.0f, sq->fields[0].weight);
  EXPECT_FALSE(sq->fields[1].weight);
  EXPECT_EQ(Operator::AND, sq->operator_);
}

TEST_F(ExprParserTest, qualifiersAreAListOfNames) {
  static constexpr std::string_view NAMES[] = {"title", "*_attr"};
  api::Val names;
  names.kind = api::ArrStr{.v = NAMES};
  bindVar("names", names);
  for (auto q : {R"(simple_query(title:dune, fields=[body], qualifiers=[title, "*_attr"]))",
                 "simple_query(title:dune, fields=[body], qualifiers=$names)"}) {
    const auto* sq = std::get_if<api::SimpleQuery>(&parse(q)->kind);
    ASSERT_NE(nullptr, sq) << q;
    EXPECT_EQ("title:dune", sq->q.value_or(std::string_view{}));
    ASSERT_EQ(std::size(NAMES), sq->qualifiers.size()) << q;
    for (size_t i = 0; i < std::size(NAMES); i++) {
      EXPECT_EQ(NAMES[i], sq->qualifiers[i].first);
      EXPECT_TRUE(sq->qualifiers[i].second.fields.empty());
      EXPECT_FALSE(sq->qualifiers[i].second.filter.value_or(false));
    }
  }
  expectContains(parseErr("simple_query(x, fields=[body], qualifiers={title: {filter: true}})"), "use the structured form");
  expectContains(parseErr("simple_query(x, fields=[body], qualifiers=title)"), "expects a list");
}

TEST_F(ExprParserTest, functionVarArgs) {
  api::Val s;
  s.kind = std::string_view("+dune -messiah");
  bindVar("input", s);
  // end-user input rides through as a value, untouched
  const auto* sq =
      std::get_if<api::SimpleQuery>(&parse("simple_query($input, fields=[title])")->kind);
  ASSERT_NE(nullptr, sq);
  EXPECT_EQ("+dune -messiah", sq->q.value_or(std::string_view{}));
}

TEST_F(ExprParserTest, typosArgument) {
  api::Val list, text, flag;
  const int64_t numbers[] = {4, 8};
  list.kind = api::ArrInt{numbers};
  text.kind = std::string_view("4,8");
  flag.kind = false;
  bindVar("list", list);
  bindVar("text", text);
  bindVar("flag", flag);
  std::string expr;
  auto typos = [&](std::string_view value) {
    expr = fmt::format("simple_query(dune, fields=[title], typos={})", value);  // the query points into it
    const auto& query = *parse(expr);
    return *std::get<api::SimpleQuery>(query.kind).typos;
  };
  EXPECT_TRUE(!typos("true").off && !typos("true").lengths);
  EXPECT_TRUE(typos("false").off && typos("$flag").off);
  for (auto value : {"[4,8]", "\"4,8\"", "$list", "$text", "{lengths: [4,8]}"}) {
    EXPECT_TRUE(std::ranges::equal(numbers, typos(value).lengths->v)) << value;
  }
  const std::array<std::string_view, 2> protections{"digits", "first_letter"};
  EXPECT_TRUE(std::ranges::equal(protections, typos("{no_edits: [digits, first_letter]}").no_edits->v));
  EXPECT_EQ("first_letter", typos("{no_edits: first_letter}").no_edits->v.front());
  for (auto value : {"[]", "maybe", "\"4,\"", "\"\""}) {
    expectContains(parseErr(fmt::format("simple_query(dune, fields=[title], typos={})", value)),
                   "argument 'typos' expects true, false, or one or two lengths, like [4,8]");
  }
}

TEST_F(ExprParserTest, instantQuery) {
  api::Val typed;
  typed.kind = std::string_view("dune (mess");
  bindVar("input", typed);
  const auto& query = std::get<api::InstantQuery>(parse(
      "instant_query($input, fields=[title^2, {field: body, spacing: true}], qualifiers=[title], "
      "typos=[4,8], spacing=false, optional_between=[and], tie=0.1, proximity={missing: false}, "
      "popularity={field: count, reference: 100}, recency={field: released_dt, half_life: 365d})")->kind);
  EXPECT_EQ("dune (mess", query.q.value_or(std::string_view{}));
  EXPECT_EQ(2u, query.fields.size());
  EXPECT_EQ(2u, query.typos->lengths->v.size());
  EXPECT_EQ(0.1f, query.tie);
  EXPECT_EQ(2.0f, query.fields[0].weight);
  EXPECT_FALSE(query.fields[1].weight);
  EXPECT_EQ(false, query.spacing);
  ASSERT_TRUE(query.proximity);
  EXPECT_EQ(false, query.proximity->missing);
  EXPECT_EQ("and", query.optional_between->v.front());
  EXPECT_EQ(true, query.fields[1].spacing);
  EXPECT_TRUE(query.qualifiers.contains("title"));
  ASSERT_EQ(1u, query.popularity.size());
  EXPECT_EQ("count", query.popularity[0].field);
  EXPECT_EQ(100, query.popularity[0].reference);
  EXPECT_FALSE(query.popularity[0].strength);
  ASSERT_EQ(1u, query.recency.size());
  EXPECT_EQ("released_dt", query.recency[0].field);
  EXPECT_EQ("365d", query.recency[0].half_life);
  EXPECT_FALSE(query.recency[0].strength);
  for (auto [list, entries] : std::initializer_list<std::pair<std::string_view, size_t>>{
      {"[]", 0}, {"[ ]", 0}, {"[{field: count, reference: 9}]", 1}, {"[{field: count, reference: 9}, {field: rating, reference: 5}]", 2}}) {
    auto text = fmt::format("instant_query(x, fields=[title], popularity={})", list);
    EXPECT_EQ(entries, std::get<api::InstantQuery>(parse(text)->kind).popularity.size()) << text;
  }
  const auto& prefix = std::get<api::InstantQuery>(
      parse("instant_query(x, fields=[title], prefix={typos: whole})")->kind).prefix;
  ASSERT_TRUE(prefix);
  EXPECT_EQ(api::InstantPrefix::CaretTypos::WHOLE, prefix->typos);
  auto lengthWeight = [&](std::string_view value) {
    auto text = fmt::format("instant_query(x, fields=[{{field: title, prefix: {{length_weight: {}}}}}])", value);
    return std::get<api::InstantQuery>(parse(text)->kind).fields.front().prefix->length_weight->kind;
  };
  EXPECT_EQ(true, std::get<bool>(lengthWeight("adaptive")));
  EXPECT_EQ(0.3, std::get<double>(lengthWeight("0.3")));
  const auto& listed = std::get<api::InstantQuery>(parse("instant_query(x, fields=[title], "
      "recency=[{field: released_dt, half_life: 365d}, {field: released_dt, half_life: 7d, strength: 1}])")->kind);
  ASSERT_EQ(2u, listed.recency.size());
  EXPECT_EQ("365d", listed.recency[0].half_life);
  EXPECT_EQ("7d", listed.recency[1].half_life);
  EXPECT_EQ(1.0, listed.recency[1].strength);
  auto relax = [&](std::string_view value) {
    return *std::get<api::InstantQuery>(parse(fmt::format("instant_query(x, fields=[title], relax={}, tie=0)", value))->kind).relax;
  };
  EXPECT_FALSE(relax("true").off);
  EXPECT_TRUE(relax("false").off);
  EXPECT_FALSE(relax("{typos_below: 5}").missing_below);
  auto settings = relax("{max_missing: 1, typos_below: 5, missing_below: always, drop: last}");
  EXPECT_EQ(5, std::get<int64_t>(settings.typos_below->kind));
  EXPECT_TRUE(std::get<bool>(settings.missing_below->kind));
  EXPECT_EQ(1, settings.max_missing);
  EXPECT_EQ(api::Relax::Drop::LAST, settings.drop);
  expectContains(parseErr("instant_query(dune, fields=[title], relax=20)"), "expects true or false");
  expectContains(parseErr("instant_query(dune, fields=[title], relax={above: 2})"), "Use typos_below, missing_below, max_missing, or drop");
  const auto& factors = std::get<api::InstantQuery>(parse(
      "instant_query(x, fields=[title], factors={whole_word: 20, spacing: 0.25})")->kind).factors;
  ASSERT_TRUE(factors);
  EXPECT_EQ(20.0, factors->whole_word);
  EXPECT_EQ(0.25, factors->spacing);
  const auto& completion = std::get<api::InstantQuery>(
      parse("instant_query(dune, fields=[title], prefix=false, caret=2)")->kind);
  ASSERT_TRUE(completion.prefix);
  EXPECT_TRUE(completion.prefix->off);
  EXPECT_EQ(2, completion.caret);
}

TEST_F(ExprParserTest, functionErrors) {
  expectContains(parseErr("bogus(x)"), "unknown query function 'bogus'");
  expectContains(parseErr("match(x, bogus=1)"), "unknown argument 'bogus' for match()");
  expectContains(parseErr("match(x, field=title, field=body)"), "duplicate argument");
  expectContains(parseErr("match(field=title, x)"), "positional argument after named");
  expectContains(parseErr("boolean(x)"), "takes only named arguments");
  expectContains(parseErr("all(x)"), "all() takes no arguments");
  expectContains(parseErr("expr(status:live)"), "not callable within expr");
  expectContains(parseErr("geo_distance(field=geo, lat=0, lon=0, radius_meters=1)"),
                 "unknown query function 'geo_distance'");
  expectContains(parseErr("match(x, min_match=abc)"), "expects a number");
  expectContains(parseErr("match(x, operator=XOR)"), "expects AND or OR");
  expectContains(parseErr("knn(field=status, query=[1,2])"),
                 "unknown query function 'knn'");
  expectContains(parseErr("match(a"), "unterminated match(...) call");
  expectContains(parseErr("simple_query(x, fields=title)"), "expects a list");
}

TEST_F(ExprParserTest, functionsIgnoreAmbientField) {
  // arguments are strictly node-local: the scope field does not leak in
  const auto& b = asBool(*parse("title:(dune OR match(x, field=body))"));
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("body", asMatch(b.optional[1]).field);
}

// ---------- limits / robustness ----------

TEST_F(ExprParserTest, nestingBudget) {
  std::string deep;
  for (int i = 0; i < 200; i++) deep += "(";
  deep += "title:a";
  for (int i = 0; i < 200; i++) deep += ")";
  expectContains(parseErr(deep), "nesting exceeds the supported depth");

  // an explicit budget is honored (the request-shared counter)
  int budget = 8;
  ExprOptions opts;
  opts.schema = schema.get();
  opts.nestingBudget = &budget;
  EXPECT_THROW(parseExpr("((((((((title:a))))))))", opts, arena), std::runtime_error);
  EXPECT_EQ(8, budget);  // restored on unwind
}

TEST_F(ExprParserTest, emptyAndTrailing) {
  expectContains(parseErr(""), "empty expression");
  expectContains(parseErr("   "), "empty expression");
  expectContains(parseErr("title:"), "expected a value after 'title:'");
  expectContains(parseErr(":x"), "expected a field name before ':'");

  // whitespace after the colon is an error, with a hint when a value follows
  const char* hint = "no whitespace allowed between ':' and the value";
  expectContains(parseErr("title: dune"), hint);
  expectContains(parseErr("title: (dune OR messiah)"), hint);
  expectContains(parseErr("title: AND count:5"), hint);
  EXPECT_EQ(std::string::npos, parseErr("title:  ").find(hint));
  EXPECT_EQ(std::string::npos, parseErr("(title: )").find(hint));
}

TEST_F(ExprParserTest, unicodeAndBinarySafety) {
  // U+3000 is whitespace; other multi-byte sequences pass through opaquely
  const auto& b = asBool(*parse("title:a\xE3\x80\x80title:b"));
  EXPECT_EQ(2u, b.optional.size());
  EXPECT_EQ("caf\xC3\xA9", matchVal(*parse("title:caf\xC3\xA9")));

  // embedded NUL bytes are ordinary value bytes, not terminators
  std::string withNul = "status:a";
  withNul.push_back('\0');
  withNul += "b";
  auto val = matchVal(*parse(withNul));
  EXPECT_EQ(3u, val.size());

  // a lone high byte cannot make the parser read out of bounds
  EXPECT_EQ("\xE3", matchVal(*parse(std::string("status:\xE3"))));
}

TEST_F(ExprParserTest, keywordBoundaryIsByteExact) {
  // a keyword ends only at real whitespace/structure: the full U+3000
  // sequence delimits, but another 0xE3-lead character (hiragana) or an
  // embedded NUL byte is an ordinary token byte
  const auto& b = asBool(*parse("title:(a AND\xE3\x80\x80题)"));
  ASSERT_EQ(2u, b.required.size());  // U+3000: AND is the operator
  EXPECT_EQ("\xE9\xA2\x98", matchVal(b.required[1]));

  const auto& j = asBool(*parse("title:(a AND\xE3\x81\x82)"));
  ASSERT_EQ(2u, j.optional.size());  // hiragana: one juxtaposed term
  EXPECT_EQ("AND\xE3\x81\x82", matchVal(j.optional[1]));

  std::string withNul = "title:(a AND";
  withNul.push_back('\0');
  withNul += "b)";
  const auto& n = asBool(*parse(withNul));
  ASSERT_EQ(2u, n.optional.size());  // NUL: one juxtaposed term "AND\0b"
  EXPECT_EQ(5u, matchVal(n.optional[1]).size());
}

TEST_F(ExprParserTest, functionMultiMatch) {
  const auto& match = std::get<api::MultiMatchQuery>(parse(
      "multi_match(dune messiah, fields=[title^2, body], mode=per_field, operator=and, min_match=2)")->kind);
  EXPECT_EQ("dune messiah", match.text);
  EXPECT_EQ(api::MultiMatchQuery::Mode::PER_FIELD, match.mode);
  EXPECT_EQ(Operator::AND, match.operator_);
  EXPECT_EQ(2, match.min_match);
  ASSERT_EQ(2u, match.fields.size());
  EXPECT_EQ("title", match.fields[0].field);
  ASSERT_TRUE(match.fields[0].weight);
  EXPECT_FLOAT_EQ(2.0f, *match.fields[0].weight);
  EXPECT_EQ("body", match.fields[1].field);
  EXPECT_FALSE(match.fields[1].weight);
  EXPECT_EQ(api::MultiMatchQuery::Mode::COMBINED,
      std::get<api::MultiMatchQuery>(parse("multi_match(dune, fields=[title])")->kind).mode);
  EXPECT_EQ(api::MultiMatchQuery::Mode::PER_FIELD,
      std::get<api::MultiMatchQuery>(parse("multi_match(dune, fields=[title], mode=PER_FIELD)")->kind).mode);
  expectContains(parseErr("multi_match(dune, fields=[title], mode=best_fields)"), "expects COMBINED or PER_FIELD");
  for (auto field : {"a^", "a^x", "a^1^2", "^2"}) {
    expectContains(parseErr(std::string("multi_match(dune, fields=[") + field + "])"), "invalid weighted field");
  }
  expectContains(parseErr("combined_fields(dune, fields=[title])"), "unknown query function 'combined_fields'");
}

TEST_F(ExprParserTest, functionTieArguments) {
  const auto& multi = std::get<api::MultiMatchQuery>(parse(
      "multi_match(dune, fields=[title, body], tie=0.25)")->kind);
  ASSERT_TRUE(multi.tie);
  EXPECT_FLOAT_EQ(0.25f, *multi.tie);
  const auto& disMax = std::get<api::DisMaxQuery>(parse(
      "dis_max(queries=[title:dune, body:dune], tie=0.25)")->kind);
  ASSERT_TRUE(disMax.tie);
  EXPECT_FLOAT_EQ(0.25f, *disMax.tie);
  for (auto query : {"multi_match(dune, fields=[title], tie_breaker=0.25)",
                     "dis_max(queries=[title:dune], tie_breaker=0.25)"}) {
    expectContains(parseErr(query), "unknown argument 'tie_breaker'");
  }
}

TEST_F(ExprParserTest, functionOptionsObjects) {
  const auto& match = std::get<api::MultiMatchQuery>(parse(
      "multi_match(dune messiah, fields=[title^2, body], mode=per_field, phrase={slop: 2})")->kind);
  EXPECT_EQ("dune messiah", match.text);
  EXPECT_EQ(api::MultiMatchQuery::Mode::PER_FIELD, match.mode);
  ASSERT_EQ(2u, match.fields.size());
  EXPECT_EQ(2.0f, match.fields[0].weight);
  ASSERT_TRUE(match.phrase);
  EXPECT_EQ(2, match.phrase->slop);
  EXPECT_FALSE(std::get<api::MultiMatchQuery>(parse("multi_match(dune, fields=[title])")->kind).phrase);
  const auto& empty = std::get<api::MultiMatchQuery>(parse(
      "multi_match(dune, fields=[title], mode=per_field, phrase={})")->kind);
  ASSERT_TRUE(empty.phrase);
  EXPECT_EQ(0, empty.phrase->slop);

  api::Val slop;
  slop.kind = (int64_t)3;
  bindVar("gap", slop);
  const auto& quoted = std::get<api::MultiMatchQuery>(parse(
      R"(multi_match(dune, fields=[title], mode=per_field, phrase={"slop": $gap}))")->kind);
  ASSERT_TRUE(quoted.phrase);
  EXPECT_EQ(3, quoted.phrase->slop);
  EXPECT_EQ(1, std::get<api::MultiMatchQuery>(parse(
      "multi_match(dune, fields=[title], mode=per_field, phrase={'slop': 1})")->kind).phrase->slop);
}

TEST_F(ExprParserTest, optionsObjectErrors) {
  std::string unknown = "multi_match(dune, fields=[title], phrase={bogus:1})";
  expectContains(parseErr(unknown), "byte " + std::to_string(unknown.find("bogus"))
      + ": unknown member 'bogus' in object 'phrase'");
  std::string duplicate = R"(multi_match(dune, fields=[title], phrase={slop:1, "slop":2}))";
  expectContains(parseErr(duplicate), "byte " + std::to_string(duplicate.find(R"("slop")"))
      + ": duplicate member 'slop' in object 'phrase'");
  for (auto value : {"{slop=2}", "{slop:1 slop:2}", "{slop:1,}", "{slop:1", "2", "{slop:x}"}) {
    expectContains(parseErr(std::string("multi_match(dune, fields=[title], phrase=") + value + ")"),
                   "expr parse error at byte ");
  }
  expectContains(parseErr(R"(multi_match(dune, fields=[title], phrase={"":1}))"),
                 "unknown member '' in object 'phrase'");
}

TEST_F(ExprParserTest, optionsObjectsUseSharedBudget) {
  int budget = 2;
  ExprOptions opts;
  opts.schema = schema.get();
  opts.nestingBudget = &budget;
  EXPECT_THROW(parseExpr("multi_match(dune, fields=[title], phrase={})", opts, arena), std::runtime_error);
  EXPECT_EQ(2, budget);
  budget = 8;
  EXPECT_NO_THROW(parseExpr("multi_match(dune, fields=[title], phrase={})", opts, arena));
  EXPECT_EQ(8, budget);
}
