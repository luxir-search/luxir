// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Parse tests for SimpleQueryParser: (string, schema, options) -> query tree,
// no engine.  Structural assertions on the tree, written as the request it stands
// for.  Behaviors adapted from Lucene's TestSimpleQueryParser where the dialects
// overlap (operators, negation, precedence, never-fails edge cases), plus the
// Luxir fielded-term extension and FieldType-directed arm selection.

#include <gtest/gtest.h>

#include <chrono>
#include <functional>
#include <limits>
#include <memory_resource>
#include <string>

#include "luxir/api/build.h"
#include "luxir/api/weighted_field.h"
#include "luxir/query/SimpleQueryLowering.h"
#include "luxir/schema/Schema.h"

#include "test/LuxirTest.h"

using namespace std;
using namespace luxir;

using Operator = luxir::api::Match_::Operator;

class SimpleQueryParserTest : public LuxirTest {
public:
  std::pmr::monotonic_buffer_resource arena;
  std::shared_ptr<Schema> schema = Schema::createDefaultSchema();
  std::vector<std::string_view> fields{"body"};  // name or name^weight
  std::string_view qualifiers = R"(["*"])";  // as in a JSON request
  Operator op = Operator::OPERATOR_UNSPECIFIED;
  int32_t minMatch = 0;
  std::optional<TypedWords::Rules> words;
  bool searchBox = false;

  struct Parsed {
    const api::Query* root;  // null = nothing
    std::span<const api::Warning> warnings;
  };

  SimpleQueryParserTest() {
    // title/body analyzed text; status/url unanalyzed strings; count/rating/
    // created numeric column fields (exact-match arm only)
    schema->fieldTypeMap["title"] = std::make_shared<TextFieldType>("title");
    schema->fieldTypeMap["body"] = std::make_shared<TextFieldType>("body");
    schema->fieldTypeMap["status"] = std::make_shared<StrFieldType>("status");
    schema->fieldTypeMap["url"] = std::make_shared<StrFieldType>("url");
    schema->fieldTypeMap["count"] = std::make_shared<IntFieldType>("count");
    schema->fieldTypeMap["rating"] = std::make_shared<FloatFieldType>("rating");
    schema->fieldTypeMap["created"] = std::make_shared<DateFieldType>("created");
  }

  api::Query asRequest(const SimpleQueryNode& node) {
    if (node.unit) return *node.unit;
    if (node.words) return shown(*node.words);
    api::BooleanQuery lists;
    auto copy = [&](std::span<const SimpleQueryNode> from, std::span<const api::Query>& to) {
      std::ranges::transform(from, api::build::allocArray(to, from.size(), arena),
                             [&](const SimpleQueryNode& n) { return asRequest(n); });
    };
    copy(node.clauses->required, lists.required);
    copy(node.clauses->optional, lists.optional);
    copy(node.clauses->prohibited, lists.prohibited);
    copy(node.clauses->filter, lists.filter);
    lists.min_match = node.clauses->min_match;
    api::Query q;
    q.kind = lists;
    return q;
  }

  // Words that are looked up together, as a match in the field "~": the ones of
  // the first field, each with the space, mark or barrier after it.
  api::Query shown(const SimpleQueryWords& words) {
    std::string text;
    for (const auto& word : words.typed.words) {
      if (word.group != 0 || word.kind == TypedWords::Word::Kind::JOIN) continue;
      text += word.form;
      text += " -|."[(int)words.typed.places[(size_t)word.end() - 1].next];
    }
    text.pop_back();
    if (words.min_match > 0) text += fmt::format("@{}", words.min_match);
    auto* val = api::build::allocMessage<api::Val>(arena);
    val->kind = api::build::arenaStr(arena, text);
    api::Match match;
    match.field = "~";
    match.val = val;
    api::Query q;
    q.kind = match;
    return q;
  }

  // The words that a document may lack if the request relaxes, in the one query that has
  // some, and how many it always has.
  std::string mayLack(std::string_view q) {
    std::string out;
    std::function<void(const SimpleQueryNode&)> visit = [&](const SimpleQueryNode& node) {
      if (node.clauses) {
        for (auto list : {node.clauses->required, node.clauses->optional, node.clauses->prohibited, node.clauses->filter}) {
          for (const auto& child : list) visit(child);
        }
      }
      if (!node.words) return;
      const auto& [typed, minMatch, tie, layout, proximity, may, phrases] = *node.words;
      auto needed = std::ranges::count_if(typed.places, [](const auto& place) { return place.needed; });
      EXPECT_TRUE(may >= 0 || needed == 0) << q;
      if (may < 0) return;
      EXPECT_TRUE(out.empty() && minMatch == 0) << q;
      for (const auto& word : typed.words) {
        if (word.group == 0 && word.kind != TypedWords::Word::Kind::JOIN && !typed.places[(size_t)word.first].needed) {
          out += std::string(word.form) + " ";
        }
      }
      out += fmt::format("+{}", needed);
    };
    visit(lower(q).root);
    return out;
  }

  SimpleQueryResult lower(std::string_view q, std::optional<size_t> caret = {}, std::vector<std::string>* notes = nullptr) {
    SimpleQueryOptions opts(CoerceContext{});
    std::vector<api::SimpleField> weighted(fields.size());
    for (size_t i = 0; i < fields.size(); i++) {
      EXPECT_TRUE(api::splitWeightedField(fields[i], weighted[i].field, weighted[i].weight)) << fields[i];
    }
    opts.fields = weighted;
    opts.schema = schema.get();
    opts.operator_ = op;
    opts.min_match = minMatch;
    opts.words = words;
    opts.searchBox = searchBox;
    FieldResolver resolver(*schema, notes);
    if (notes) opts.fieldResolver = &resolver;
    api::SimpleQuery request;
    std::string error;
    EXPECT_TRUE(api::read_json(request, fmt::format(R"({{"qualifiers":{}}})", qualifiers), arena, &error)) << error;
    opts.qualifiers = request.qualifiers;
    return parseSimpleQuery(q, opts, arena, caret);
  }

  Parsed parse(std::string_view q) {
    auto result = lower(q);
    if (!result.root) return {nullptr, result.warnings};
    auto* root = api::build::allocMessage<api::Query>(arena);
    *root = asRequest(result.root);
    return {root, result.warnings};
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
  static std::string_view matchVal(const api::Query& q) {
    const auto& m = asMatch(q);
    return m.val.has_value() ? m.val->asString() : std::string_view{};
  }
  static bool hasWarning(const Parsed& r, std::string_view code) {
    for (const auto& w : r.warnings) {
      if (w.code == code) return true;
    }
    return false;
  }

  // The tree in the input's own notation: +required, optional, -prohibited,
  // #filter, and leaf^boost.  An asserted min_match shows as @n.
  static std::string show(const api::Query* q) {
    if (q == nullptr) return "nothing";
    if (std::holds_alternative<bool>(q->kind)) return "*:*";
    if (const auto* m = std::get_if<api::Match>(&q->kind)) return fmt::format("{}:{}", m->field, m->val->asString());
    if (const auto* p = std::get_if<api::PhraseQuery>(&q->kind)) return fmt::format("{}:\"{}\"~{}", p->field, p->text, p->slop);
    if (const auto* p = std::get_if<api::PrefixQuery>(&q->kind)) return fmt::format("{}:{}*", p->field, p->prefix);
    if (const auto* e = std::get_if<api::ExistsQuery>(&q->kind)) return fmt::format("{}:*", e->field);
    if (const auto* f = std::get_if<api::FuzzyQuery>(&q->kind)) {
      return fmt::format("{}:{}~{}", f->field, f->term, f->max_edits ? std::to_string(*f->max_edits) : "");
    }
    if (const auto* b = std::get_if<api::BoostQuery>(&q->kind)) return fmt::format("{}^{}", show(&*b->query), *b->boost);
    if (const auto* c = std::get_if<api::ConstantScoreQuery>(&q->kind)) return fmt::format("const{}", show(&*c->query));
    const auto& b = asBool(*q);
    std::string clauses;
    for (const auto& c : b.filter) clauses += " #" + show(&c);
    for (const auto& c : b.required) clauses += " +" + show(&c);
    for (const auto& c : b.optional) clauses += " " + show(&c);
    for (const auto& c : b.prohibited) clauses += " -" + show(&c);
    if (b.min_match > 0) clauses += fmt::format(" @{}", b.min_match);
    return "(" + clauses.substr(1) + ")";
  }
};

// '+' and a name need their word, also where it is looked up together with others.
TEST_F(SimpleQueryParserTest, wordsThatMayBeMissing) {
  words.emplace();
  fields = {"title"};
  qualifiers = R"({"title":{},"b":{"fields":["body"]}})";
  struct Case { std::string_view q, all, any; };
  for (const auto& [q, all, any] : std::initializer_list<Case>{
           {"+red title:blue green large", "green large +2", ""}, {"red large", "red large +0", ""}, {"red", "red +0", ""},
           {"+red +blue", "", ""}, {"title:red title:blue", "", ""}, {"b:red green", "green +0", ""}, {"red -green", "red +0", ""},
           {"\"red blue\" green", "green +0", ""}, {"(red blue) green", "red blue green +0", ""},
           {"((red blue))", "red blue +0", ""}, {"(+red blue) green", "blue green +1", ""},
           {"red | blue green", "green +0", ""}, {"red | +blue green", "green +0", ""}, {"red | blue", "", ""},
           {"title:(red blue) green", "green +0", ""}, {"+title:red blue", "blue +1", ""}}) {
    op = Operator::AND;
    EXPECT_EQ(all, mayLack(q)) << q;
    op = Operator::OR;
    EXPECT_EQ(any, mayLack(q)) << q;
  }
}

TEST_F(SimpleQueryParserTest, singleTerm) {
  auto r = parse("foo");
  ASSERT_NE(nullptr, r.root);
  const auto& m = asMatch(*r.root);
  EXPECT_EQ("body", m.field);
  EXPECT_EQ("foo", matchVal(*r.root));
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, juxtapositionIsOptionalByDefault) {
  auto r = parse("foo bar");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_TRUE(b.required.empty());
  EXPECT_EQ("foo", matchVal(b.optional[0]));
  EXPECT_EQ("bar", matchVal(b.optional[1]));
}

TEST_F(SimpleQueryParserTest, plusIsUnaryRequired) {
  // '+' is a unary modifier on the next clause, not an infix operator: the
  // default operator applies only to the bare clause (classic QueryParser /
  // Google precedence).  '+foo bar' = require foo, bar optional.
  auto r = parse("+foo bar");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(1u, b.required.size());
  EXPECT_EQ("foo", matchVal(b.required[0]));
  ASSERT_EQ(1u, b.optional.size());
  EXPECT_EQ("bar", matchVal(b.optional[0]));

  // all-'+' is a pure conjunction (how the benchmark corpus expresses AND)
  const auto& b2 = asBool(*parse("+foo +bar").root);
  ASSERT_EQ(2u, b2.required.size());
  EXPECT_TRUE(b2.optional.empty());

  // a '+' glued to a term is literal (operators are only operators at a
  // clause boundary): "foo+" is the single term "foo+"
  EXPECT_EQ("foo+", matchVal(*parse("foo+").root));
}

TEST_F(SimpleQueryParserTest, minusIsUnaryProhibitedAndRestricts) {
  // '-foo bar' restricts: prohibit foo, bar optional (not the old widening
  // "all-except-foo OR bar")
  auto r = parse("-foo bar");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(1u, b.prohibited.size());
  EXPECT_EQ("foo", matchVal(b.prohibited[0]));
  ASSERT_EQ(1u, b.optional.size());
  EXPECT_EQ("bar", matchVal(b.optional[0]));
  EXPECT_TRUE(b.required.empty());
}

TEST_F(SimpleQueryParserTest, plusBindsOnlyWhenAdjacent) {
  // whitespace between '+' and its clause drops it, mirroring the '-' rule
  auto r = parse("+ foo");
  EXPECT_EQ("foo", matchVal(*r.root));
}

TEST_F(SimpleQueryParserTest, defaultOperatorAnd) {
  op = Operator::AND;
  auto r = parse("foo bar");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(2u, b.required.size());
  // the operator also drives multi-term combination within an analyzed token
  EXPECT_EQ(Operator::AND, asMatch(b.required[0]).operator_);
}

TEST_F(SimpleQueryParserTest, orConjunction) {
  // under the default OR, '|' is a no-op: both clauses are already optional
  const auto& b = asBool(*parse("foo | bar").root);
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_TRUE(b.required.empty());

  // under AND, '|' binds tighter than the space: it makes one required clause
  // of its two operands.  Parentheses give the other reading.
  op = Operator::AND;
  EXPECT_EQ("(+(body:foo body:bar) +body:baz)", show(parse("foo | bar baz").root));
  EXPECT_EQ("(+body:foo +(body:bar body:baz))", show(parse("foo bar | baz").root));
  EXPECT_EQ("(body:foo (+body:bar +body:baz))", show(parse("foo | (bar baz)").root));
  EXPECT_EQ("(body:foo body:bar)", show(parse("foo | bar").root));
}

TEST_F(SimpleQueryParserTest, negation) {
  auto r = parse("-foo");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(1u, b.prohibited.size());
  ASSERT_EQ(1u, b.required.size());  // the non-scoring match-all companion
  EXPECT_TRUE(std::holds_alternative<bool>(b.required[0].kind));
  EXPECT_EQ("foo", matchVal(b.prohibited[0]));
}

TEST_F(SimpleQueryParserTest, operatorsAreLiteralMidToken) {
  // '+' '|' are operators ONLY at a clause boundary; glued into a term they
  // are ordinary bytes and pass through to analysis (the distinguishing rule)
  EXPECT_EQ("c++", matchVal(*parse("c++").root));
  EXPECT_EQ("a+b", matchVal(*parse("a+b").root));
  EXPECT_EQ("a|b", matchVal(*parse("a|b").root));

  // the rule extends into fielded values too
  EXPECT_EQ("+foo", matchVal(*parse("status:+foo").root));
  EXPECT_EQ("a|b", matchVal(*parse("status:a|b").root));

  // space-separated, the same characters are operators again
  EXPECT_EQ(2u, asBool(*parse("a | b").root).optional.size());
  const auto& b = asBool(*parse("a +b").root);
  ASSERT_EQ(1u, b.required.size());
  EXPECT_EQ("b", matchVal(b.required[0]));
  ASSERT_EQ(1u, b.optional.size());
  EXPECT_EQ("a", matchVal(b.optional[0]));
}

TEST_F(SimpleQueryParserTest, stackedLeadingSignsFirstWins) {
  // only the FIRST sign at a boundary is a modifier; the rest are literal
  // term bytes. '+-foo' = require the term "-foo".
  const auto& required = asBool(*parse("+-foo").root);
  ASSERT_EQ(1u, required.required.size());
  EXPECT_EQ("-foo", matchVal(required.required[0]));

  // '-+foo' = prohibit the term "+foo"; a pure-negative level gets a match-all
  // companion so it means "everything except"
  const auto& b = asBool(*parse("-+foo").root);
  ASSERT_EQ(1u, b.prohibited.size());
  EXPECT_EQ("+foo", matchVal(b.prohibited[0]));
  ASSERT_EQ(1u, b.required.size());
  EXPECT_TRUE(std::holds_alternative<bool>(b.required[0].kind));

  // '--foo' no longer cancels: '-' modifier + literal term "-foo"
  const auto& b2 = asBool(*parse("--foo").root);
  ASSERT_EQ(1u, b2.prohibited.size());
  EXPECT_EQ("-foo", matchVal(b2.prohibited[0]));

  // '-|foo' = prohibit the term "|foo" (the '|' is literal after the sign)
  const auto& b3 = asBool(*parse("-|foo").root);
  ASSERT_EQ(1u, b3.prohibited.size());
  EXPECT_EQ("|foo", matchVal(b3.prohibited[0]));
}

TEST_F(SimpleQueryParserTest, signsAroundParentheses) {
  EXPECT_EQ(show(parse("(-foo bar)").root), show(parse("(-foo bar").root));
  EXPECT_EQ(show(parse("(+foo)").root), show(parse("(+foo").root));
  EXPECT_EQ(show(parse("+foo").root), show(parse(")+foo").root));
}

TEST_F(SimpleQueryParserTest, whitespaceBreaksNegation) {
  // '- foo' is not a negation: the not resets at whitespace (Lucene behavior)
  auto r = parse("- foo");
  EXPECT_EQ("foo", matchVal(*r.root));
}

TEST_F(SimpleQueryParserTest, precedenceGroups) {
  // '+' applies to the group; the bare word stays optional (default OR)
  auto r = parse("foo +(bar | baz)");
  const auto& outer = asBool(*r.root);
  ASSERT_EQ(1u, outer.required.size());  // the +(...) group
  ASSERT_EQ(1u, outer.optional.size());  // bare foo
  EXPECT_EQ("foo", matchVal(outer.optional[0]));
  const auto& inner = asBool(outer.required[0]);
  ASSERT_EQ(2u, inner.optional.size());
}

TEST_F(SimpleQueryParserTest, neverFailsEdges) {
  EXPECT_EQ(nullptr, parse("").root);
  EXPECT_EQ(nullptr, parse("   ").root);
  EXPECT_EQ(nullptr, parse("-").root);
  EXPECT_EQ(nullptr, parse("+ | -").root);
  EXPECT_EQ(nullptr, parse("()").root);

  // Groups may end with the input. Stray closing parentheses and quotes are harmless.
  EXPECT_EQ("foo", matchVal(*parse("((foo").root));
  EXPECT_EQ("foo", matchVal(*parse("foo)").root));
  EXPECT_EQ("foo", matchVal(*parse("\"foo").root));  // unterminated quote reparses
}

TEST_F(SimpleQueryParserTest, wholeInputStarMatchesAll) {
  auto r = parse(" * ");
  ASSERT_NE(nullptr, r.root);
  EXPECT_TRUE(std::holds_alternative<bool>(r.root->kind));
}

TEST_F(SimpleQueryParserTest, escapes) {
  EXPECT_EQ("+foo", matchVal(*parse("\\+foo").root));
  EXPECT_EQ("foo\"bar", matchVal(*parse("foo\\\"bar").root));
  EXPECT_EQ("a:b", matchVal(*parse("a\\:b").root));  // escaped colon is never structural
  EXPECT_EQ("foo", matchVal(*parse("foo\\").root));  // trailing escape dropped
  EXPECT_EQ(nullptr, parse("\\").root);
}

TEST_F(SimpleQueryParserTest, ideographicSpaceSeparates) {
  auto r = parse("foo\xE3\x80\x80"
                 "bar");
  const auto& b = asBool(*r.root);
  EXPECT_EQ(2u, b.optional.size());
}

TEST_F(SimpleQueryParserTest, prefixOperator) {
  auto r = parse("abc*");
  const auto* p = std::get_if<api::PrefixQuery>(&r.root->kind);
  ASSERT_NE(nullptr, p);
  EXPECT_EQ("abc", p->prefix);
  EXPECT_EQ("body", p->field);

  // '*' is only special at token end
  EXPECT_EQ("ab*c", matchVal(*parse("ab*c").root));
  // escaped star is literal
  EXPECT_EQ("abc*", matchVal(*parse("abc\\*").root));
  // and so *:* is a word like any other
  EXPECT_EQ("*:*", matchVal(*parse("\\*:\\*").root));
  EXPECT_EQ("*", matchVal(*parse("\\*").root));
}

TEST_F(SimpleQueryParserTest, fuzzyOperator) {
  auto r = parse("abc~1");
  const auto* f = std::get_if<api::FuzzyQuery>(&r.root->kind);
  ASSERT_NE(nullptr, f);
  EXPECT_EQ("abc", f->term);
  EXPECT_EQ(1, f->max_edits.value());

  // bare ~ = AUTO (unset), the engine picks by term length
  const auto* fAuto = std::get_if<api::FuzzyQuery>(&parse("abc~").root->kind);
  ASSERT_NE(nullptr, fAuto);
  EXPECT_FALSE(fAuto->max_edits.has_value());

  // ~0 is a plain term
  EXPECT_EQ("abc", matchVal(*parse("abc~0").root));

  // a '~' is a fuzzy operator only as a clean trailing suffix (digits then a
  // token boundary); mangled fuzzy syntax is a literal byte, so the whole
  // thing reads as one term (like '*' anywhere but the token end)
  EXPECT_EQ("abc~xyz", matchVal(*parse("abc~xyz").root));
  EXPECT_EQ("abc~2+d", matchVal(*parse("abc~2+d").root));
}

TEST_F(SimpleQueryParserTest, fuzzyClampDeclared) {
  auto r = parse("abc~7");
  const auto* f = std::get_if<api::FuzzyQuery>(&r.root->kind);
  ASSERT_NE(nullptr, f);
  EXPECT_EQ(2, f->max_edits.value());
  EXPECT_TRUE(hasWarning(r, "fuzzy_clamped"));
}

TEST_F(SimpleQueryParserTest, phrase) {
  auto r = parse("\"foo bar\"");
  const auto* p = std::get_if<api::PhraseQuery>(&r.root->kind);
  ASSERT_NE(nullptr, p);
  EXPECT_EQ("foo bar", p->text);
  EXPECT_EQ("body", p->field);
}

TEST_F(SimpleQueryParserTest, phraseSlopSuffixMatrix) {
  auto r = parse("\"foo bar\"~2");
  const auto* p = std::get_if<api::PhraseQuery>(&r.root->kind);
  ASSERT_NE(nullptr, p);
  EXPECT_EQ(2, p->slop);
  EXPECT_TRUE(r.warnings.empty());

  auto r0 = parse("\"foo bar\"~0");
  ASSERT_NE(nullptr, std::get_if<api::PhraseQuery>(&r0.root->kind));
  EXPECT_EQ(0, std::get<api::PhraseQuery>(r0.root->kind).slop);
  EXPECT_TRUE(r0.warnings.empty());

  for (std::string_view suffix : {"~", "~-1", "~xyz", "~2x"}) {
    auto malformed = parse(std::string("\"foo bar\"") + std::string(suffix));
    ASSERT_NE(nullptr, std::get_if<api::PhraseQuery>(&malformed.root->kind));
    EXPECT_EQ(0, std::get<api::PhraseQuery>(malformed.root->kind).slop) << suffix;
    EXPECT_TRUE(hasWarning(malformed, "phrase_slop_malformed")) << suffix;
  }

  auto overflow = parse("\"foo bar\"~999999999999999999999999");
  EXPECT_EQ(std::numeric_limits<int32_t>::max(),
            std::get<api::PhraseQuery>(overflow.root->kind).slop);
  EXPECT_TRUE(hasWarning(overflow, "phrase_slop_clamped"));

  auto fielded = parse("title:\"foo bar\"~7");
  EXPECT_EQ(7, std::get<api::PhraseQuery>(fielded.root->kind).slop);

  auto nonText = parse("status:\"in stock\"~0");
  EXPECT_EQ("in stock", matchVal(*nonText.root));
  EXPECT_TRUE(hasWarning(nonText, "phrase_slop_inapplicable"));

  fields = {"title", "status"};
  auto mixed = parse("\"foo bar\"~3");
  const auto& expanded = asBool(*mixed.root);
  ASSERT_EQ(2u, expanded.optional.size());
  EXPECT_EQ(3, std::get<api::PhraseQuery>(expanded.optional[0].kind).slop);
  EXPECT_TRUE(hasWarning(mixed, "phrase_slop_inapplicable"));
}

TEST_F(SimpleQueryParserTest, multiFieldExpansionSums) {
  fields = {"title", "body"};
  auto r = parse("foo");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("title", asMatch(b.optional[0]).field);
  EXPECT_EQ("body", asMatch(b.optional[1]).field);
  EXPECT_EQ("foo", matchVal(b.optional[0]));
}

TEST_F(SimpleQueryParserTest, weightBoostsItsField) {
  fields = {"title^3", "status^1", "body"};
  EXPECT_EQ("(title:foo^3 status:foo body:foo)", show(parse("foo").root));
  EXPECT_EQ("(title:foo*^3 status:foo* body:foo*)", show(parse("foo*").root));
  EXPECT_EQ("(title:foo~1^3 status:foo~1 body:foo~1)", show(parse("foo~1").root));
  EXPECT_EQ("(title:\"foo bar\"~2^3 status:foo bar body:\"foo bar\"~2)", show(parse("\"foo bar\"~2").root));
  // It belongs to the list, not to the name.
  EXPECT_EQ("title:foo", show(parse("title:foo").root));

  fields = {"title^0.5"};
  EXPECT_EQ("title:foo^0.5", show(parse("foo").root));
  // A field named twice keeps its place and the largest weight.
  fields = {"title", "body^2", "title^3", "body"};
  EXPECT_EQ("(title:foo^3 body:foo^2)", show(parse("foo").root));

  for (auto bad : {"title^0", "title^-1", "title^inf", "title^nan"}) {
    fields = {"body", bad};
    EXPECT_THROW(parse("foo"), std::runtime_error) << bad;
  }
}

TEST_F(SimpleQueryParserTest, fieldedTerm) {
  auto r = parse("status:in_stock");
  const auto& m = asMatch(*r.root);
  EXPECT_EQ("status", m.field);
  EXPECT_EQ("in_stock", matchVal(*r.root));
}

TEST_F(SimpleQueryParserTest, fieldedDecorations) {
  // '-' immediately after 'field:' binds to the value
  EXPECT_EQ("-10", matchVal(*parse("status:-10").root));

  const auto* p = std::get_if<api::PrefixQuery>(&parse("title:ab*").root->kind);
  ASSERT_NE(nullptr, p);
  EXPECT_EQ("title", p->field);
  EXPECT_EQ("ab", p->prefix);

  const auto* f = std::get_if<api::FuzzyQuery>(&parse("title:abc~1").root->kind);
  ASSERT_NE(nullptr, f);
  EXPECT_EQ("title", f->field);
  EXPECT_EQ("abc", f->term);

  // field:* = documents supplied with the field
  const auto* has = std::get_if<api::ExistsQuery>(&parse("title:*").root->kind);
  ASSERT_NE(nullptr, has);
  EXPECT_EQ("title", has->field);
}

TEST_F(SimpleQueryParserTest, fieldedPhrase) {
  auto r = parse("title:\"foo bar\"");
  const auto* p = std::get_if<api::PhraseQuery>(&r.root->kind);
  ASSERT_NE(nullptr, p);
  EXPECT_EQ("title", p->field);
  EXPECT_EQ("foo bar", p->text);
}

TEST_F(SimpleQueryParserTest, unknownFieldDegradesToText) {
  // the Gmail rule: a colon token with an unknown head is literal text
  auto r = parse("price:10");
  const auto& m = asMatch(*r.root);
  EXPECT_EQ("body", m.field);
  EXPECT_EQ("price:10", matchVal(*r.root));
  EXPECT_TRUE(r.warnings.empty());  // unknown names are normal text, not declared

  // "re: your email" - empty value never blows up
  auto r2 = parse("re: your email");
  const auto& b = asBool(*r2.root);
  ASSERT_EQ(3u, b.optional.size());
  EXPECT_EQ("re:", matchVal(b.optional[0]));
  EXPECT_EQ("your", matchVal(b.optional[1]));
}

TEST_F(SimpleQueryParserTest, onlyFirstColonIsStructural) {
  auto r = parse("url:https://x");
  const auto& m = asMatch(*r.root);
  EXPECT_EQ("url", m.field);
  EXPECT_EQ("https://x", matchVal(*r.root));
}

TEST_F(SimpleQueryParserTest, unknownFieldPhraseSplits) {
  // unknown head before a quote: 'price:' is literal text, the phrase parses
  // separately (never an error)
  auto r = parse("price:\"a b\"");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("price:", matchVal(b.optional[0]));
  EXPECT_NE(nullptr, std::get_if<api::PhraseQuery>(&b.optional[1].kind));
}

TEST_F(SimpleQueryParserTest, depthClampDeclared) {
  std::string q(100, '(');
  q += "foo";
  q += std::string(100, ')');
  auto r = parse(q);
  ASSERT_NE(nullptr, r.root);
  EXPECT_EQ("foo", matchVal(*r.root));
  EXPECT_TRUE(hasWarning(r, "depth_clamped"));
}

TEST_F(SimpleQueryParserTest, mixedFieldedAndBare) {
  fields = {"title", "body"};
  auto r = parse("status:in_stock forrest gump");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(3u, b.optional.size());
  EXPECT_EQ("status", asMatch(b.optional[0]).field);   // fielded stays single
  asBool(b.optional[1]);                                // bare words expand per field
}

// ---- FieldType-directed arm selection (the schema-aware emission) ----

TEST_F(SimpleQueryParserTest, quotedValueOnStringFieldIsExactMatch) {
  // STRING is unanalyzed: the quoted text is one exact term, not a phrase
  auto r = parse("status:\"in stock\"");
  const auto& m = asMatch(*r.root);
  EXPECT_EQ("status", m.field);
  EXPECT_EQ("in stock", matchVal(*r.root));
}

TEST_F(SimpleQueryParserTest, unfieldedPhraseSelectsArmPerField) {
  fields = {"title", "status"};
  auto r = parse("\"a b\"");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_NE(nullptr, std::get_if<api::PhraseQuery>(&b.optional[0].kind));  // TEXT
  EXPECT_EQ("a b", matchVal(b.optional[1]));                               // STRING: exact term
  EXPECT_EQ("status", asMatch(b.optional[1]).field);
}

TEST_F(SimpleQueryParserTest, matchOperatorOnlyOnTextLeaves) {
  op = Operator::AND;
  // analyzed TEXT carries the operator (it shapes multi-term combination);
  // unanalyzed STRING is a single term, so it stays unset in the echo
  EXPECT_EQ(Operator::AND, asMatch(*parse("title:foo").root).operator_);
  EXPECT_EQ(Operator::OPERATOR_UNSPECIFIED, asMatch(*parse("status:foo").root).operator_);
}

// ---- numeric column fields: exact match; wildcard/fuzzy and bad values degrade ----

TEST_F(SimpleQueryParserTest, numericFieldExactMatch) {
  auto r = parse("count:10");
  ASSERT_EQ(1u, asBool(*r.root).filter.size());
  const auto& leaf = asBool(*r.root).filter.front();
  const auto& m = asMatch(leaf);
  EXPECT_EQ("count", m.field);
  EXPECT_EQ("10", matchVal(leaf));
  EXPECT_EQ(Operator::OPERATOR_UNSPECIFIED, m.operator_);
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, floatFieldExactMatch) {
  auto r = parse("rating:4.5");
  EXPECT_EQ("(#rating:4.5)", show(r.root));
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, dateFieldExactMatch) {
  auto r = parse("created:2024-01-01");
  EXPECT_EQ("(#created:2024-01-01)", show(r.root));
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, quotedNumericValueIsExactMatch) {
  // quotes on a numeric field are value delimiters, not a phrase
  auto r = parse("count:\"10\"");
  EXPECT_EQ("(#count:10)", show(r.root));
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, invalidNumericPrefixDegrades) {
  for (auto q : {"rating:x*", "count:4.5*"}) {
    auto r = parse(q);
    ASSERT_NE(nullptr, r.root);
    const auto* leaf = std::get_if<api::Match>(&r.root->kind);
    ASSERT_NE(nullptr, leaf);
    EXPECT_EQ("body", leaf->field);
    EXPECT_EQ(q, leaf->val->asString());
    EXPECT_TRUE(hasWarning(r, "numeric_field_value"));
  }
}

TEST_F(SimpleQueryParserTest, numericFieldFuzzyDegrades) {
  for (std::string_view q : {"count:10~1", "count:10~", "count:10~7", "count:10~99999999999"}) {
    auto r = parse(q);
    EXPECT_EQ("body", asMatch(*r.root).field);
    EXPECT_EQ(q, matchVal(*r.root));
    ASSERT_EQ(1u, r.warnings.size());
    EXPECT_EQ("numeric_field_syntax", r.warnings[0].code);
  }
  EXPECT_EQ("(#count:10)", show(parse("count:10~0").root));
  EXPECT_EQ("(#count:10)", show(parse("count:(10~00)").root));
  qualifiers = R"({"title":{"filter":true},"status":{"filter":true}})";
  EXPECT_EQ("(#status:in_stock)", show(parse("status:in_stock~0").root));
  const auto phrase = parse("title:quick\\ brown~0");
  ASSERT_EQ(1u, asBool(*phrase.root).filter.size());
  EXPECT_EQ(Operator::AND, asMatch(asBool(*phrase.root).filter.front()).operator_);
}

TEST_F(SimpleQueryParserTest, numericFieldExistenceStar) {
  // field:* is the universal has-a-value idiom, independent of field type.
  auto r = parse("count:*");
  EXPECT_EQ("(#count:*)", show(r.root));
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, numericBeginningHasOneLeafPerField) {
  EXPECT_EQ("(#rating:10*)", show(parse("rating:10*").root));
  EXPECT_EQ("(#rating:10*)", show(parse("rating:1\\0*").root));
  EXPECT_EQ("(#*:* -rating:10*)", show(parse("-rating:10*").root));
  qualifiers = R"({"value":{"fields":["count","rating","status"],"filter":true}})";
  EXPECT_EQ("(#(count:19* rating:19* status:19*))", show(parse("value:19*").root));
  EXPECT_EQ("(#(rating:19.5* status:19.5*))", show(parse("value:19.5*").root));
}

TEST_F(SimpleQueryParserTest, openRangeEndIsNotAPrefix) {
  auto r = parse("count:10..*");
  ASSERT_EQ(1u, asBool(*r.root).filter.size());
  const auto* range = std::get_if<api::RangeQuery>(&asBool(*r.root).filter.front().kind);
  ASSERT_NE(nullptr, range);
  ASSERT_TRUE(range->gte);
  EXPECT_EQ("10", range->gte->asString());
  EXPECT_FALSE(range->gt || range->lte || range->lt);
}

TEST_F(SimpleQueryParserTest, starColonStarIsMatchAll) {
  EXPECT_TRUE(std::holds_alternative<bool>(parse("*:*").root->kind));
  // composes like any clause
  auto r = parse("*:* -foo");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(1u, b.prohibited.size());
}

TEST_F(SimpleQueryParserTest, numericFieldBadValueDegrades) {
  // not a number: literal text over the default field, never a build error
  auto r = parse("count:abc");
  const auto& m = asMatch(*r.root);
  EXPECT_EQ("body", m.field);
  EXPECT_EQ("count:abc", matchVal(*r.root));
  EXPECT_TRUE(hasWarning(r, "numeric_field_value"));
}

TEST_F(SimpleQueryParserTest, numericFieldBadQuotedValueDegrades) {
  // degrades like an unknown field: the head stays literal text and the
  // value stays a phrase (dropping the head would silently widen results)
  auto r = parse("created:\"not-a-date\"");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("created:", matchVal(b.optional[0]));
  ASSERT_NE(nullptr, std::get_if<api::PhraseQuery>(&b.optional[1].kind));
  EXPECT_TRUE(hasWarning(r, "numeric_field_value"));
}

TEST_F(SimpleQueryParserTest, numericFieldNotColumnStoredDegradesSilently) {
  // a numeric field without a column cannot be match-queried; it is not
  // targetable and degrades to text like an unknown field (no warning)
  schema->fieldTypeMap["qty"] = std::make_shared<IntFieldType>("qty", FieldType::INDEX_DOCS);
  auto r = parse("qty:5");
  EXPECT_EQ("body", asMatch(*r.root).field);
  EXPECT_EQ("qty:5", matchVal(*r.root));
  EXPECT_TRUE(r.warnings.empty());
}

// ---- min_match binds to user clauses, never to per-field expansion ----

TEST_F(SimpleQueryParserTest, minMatchBindsToUserClauses) {
  fields = {"title", "body"};
  minMatch = 2;
  auto r = parse("foo bar");
  const auto& b = asBool(*r.root);
  EXPECT_EQ(2, b.min_match);
  ASSERT_EQ(2u, b.optional.size());   // two user clauses, each a field expansion
  EXPECT_EQ(0, asBool(b.optional[0]).min_match);  // expansion untouched
}

TEST_F(SimpleQueryParserTest, minMatchOnSingleClauseIsSilentlyInapplicable) {
  fields = {"title", "body"};
  minMatch = 2;
  // one user clause: its field expansion must NOT absorb min_match (that
  // would require the term in BOTH fields).  Whether min_match applies is
  // contingent on user input, so inapplicability costs no warning.
  auto r = parse("foo");
  const auto& b = asBool(*r.root);
  EXPECT_EQ(0, b.min_match);
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, minMatchOnRequiredClausesIsSilentlyInapplicable) {
  minMatch = 2;
  auto r = parse("foo +bar");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(1u, b.required.size());  // +bar; foo is optional
  EXPECT_EQ(0, b.min_match);         // a required clause is present: inapplicable
  EXPECT_TRUE(r.warnings.empty());
  op = Operator::AND;
  EXPECT_EQ("(body:foo body:bar)", show(parse("foo | bar").root));
  EXPECT_EQ("(body:foo body:bar)", show(parse("(foo | bar").root));
}

// ---- quote-aware grouping ----

TEST_F(SimpleQueryParserTest, parensInsidePhrasesAreNotStructural) {
  // the ')' inside the phrase must not close the group
  auto r = parse("(\"a ) b\" c)");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(2u, b.optional.size());
  const auto* p = std::get_if<api::PhraseQuery>(&b.optional[0].kind);
  ASSERT_NE(nullptr, p);
  EXPECT_EQ("a ) b", p->text);
  EXPECT_EQ("c", matchVal(b.optional[1]));

  // '(' inside a phrase does not open a group either
  auto r2 = parse("\"(a\" b");
  const auto& b2 = asBool(*r2.root);
  ASSERT_EQ(2u, b2.optional.size());
  EXPECT_NE(nullptr, std::get_if<api::PhraseQuery>(&b2.optional[0].kind));
}

TEST_F(SimpleQueryParserTest, unmatchedParenFloodStaysWellBehaved) {
  std::string q(1000, '(');
  q += "foo";
  auto r = parse(q);
  ASSERT_NE(nullptr, r.root);
  EXPECT_EQ("foo", matchVal(*r.root));
  ASSERT_EQ(1u, r.warnings.size());
  EXPECT_TRUE(hasWarning(r, "depth_clamped"));
}

TEST_F(SimpleQueryParserTest, unmatchedQuoteDoesNotPoisonLaterGroups) {
  // the unterminated quote degrades and its contents reparse - the group
  // after it must still be a group (an unpaired quote is not a quote)
  auto r = parse("\"foo +(bar | baz)");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(1u, b.required.size());  // the +(...) group
  ASSERT_EQ(1u, b.optional.size());  // bare foo
  EXPECT_EQ("foo", matchVal(b.optional[0]));
  const auto& inner = asBool(b.required[0]);
  EXPECT_EQ(2u, inner.optional.size());
}

TEST_F(SimpleQueryParserTest, escapedQuoteDoesNotProtectParens) {
  // an escaped quote is a literal character, so the group is structural
  auto r = parse("x\\\" (a b)");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("x\"", matchVal(b.optional[0]));
  EXPECT_EQ(2u, asBool(b.optional[1]).optional.size());
}

TEST_F(SimpleQueryParserTest, minMatchCountsGroupsAsClauses) {
  minMatch = 2;
  auto r = parse("(a b) (c d");
  const auto& b = asBool(*r.root);
  EXPECT_EQ(2, b.min_match);
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, bareAndGroupsShareTheContainingLevel) {
  op = Operator::AND;
  struct Case { std::string_view grouped, flat; };
  for (bool lookUpWords : {false, true}) {
    if (lookUpWords) words.emplace();
    for (auto [grouped, flat] : std::initializer_list<Case>{
             {"a (b (c d)) e", "a b c d e"}, {"a (b (c d", "a b c d"},
             {"a (b | c) d", "a b | c d"}, {"a (b | (c d))", "a b | (c d)"},
             {"(a -b) (+c d)", "a -b +c d"}, {"a (\"b c\" d)", "a \"b c\" d"},
             {"(()) (&)", "&"}, {"f(x", "f x"}, {":(", ":"}, {":)", ":"},
             {"(500) days of summer", "500 days of summer"}, {"iphone (red)", "iphone red"},
             {"8 pack)", "8 pack"}}) {
      SCOPED_TRACE(grouped);
      EXPECT_EQ(show(parse(flat).root), show(parse(grouped).root));
    }
  }
  std::vector<std::string> flatNotes, groupedNotes;
  lower("a b c", {}, &flatNotes);
  lower("a (b (c", {}, &groupedNotes);
  EXPECT_TRUE(std::ranges::any_of(flatNotes, [](const auto& note) { return note.contains("positions for group"); }));
  EXPECT_EQ(flatNotes, groupedNotes);
}

TEST_F(SimpleQueryParserTest, closingWhatWasTypedInAGroup) {
  for (bool instant : {false, true}) {
    searchBox = instant;
    op = instant ? Operator::AND : Operator::OR;
    for (std::string_view q : {"(blade (title:\"runner story\" fugi))", "-(blade | \"fugitive story\")",
                               "title:((\"blade runner\") | fugitve)"}) {
      size_t groups = 0;
      bool quote = false;
      for (size_t n = 0; n <= q.size(); n++) {
        if (n > 0) {
          char c = q[n - 1];
          if (c == '"') quote = !quote;
          if (c == '(') groups++;
          if (c == ')') groups--;
        }
        auto typed = q.substr(0, n);
        SCOPED_TRACE(typed);
        std::string closed(typed);
        if (quote && instant) closed += '"';
        closed.append(groups, ')');
        EXPECT_EQ(show(parse(typed).root), show(parse(closed).root));
      }
    }
  }
}

TEST_F(SimpleQueryParserTest, minMatchAfterEmptyGroupIsSilentlyInapplicable) {
  minMatch = 2;
  auto r = parse("() a");  // the empty group is nothing; one clause remains
  EXPECT_EQ("a", matchVal(*r.root));
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, minMatchOnMatchAllIsSilentlyInapplicable) {
  minMatch = 2;
  auto r = parse("*");
  EXPECT_TRUE(std::holds_alternative<bool>(r.root->kind));
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, minMatchOnEmptyInputStaysSilent) {
  // "at least N of zero clauses" is unsatisfiable: matching nothing IS the
  // semantics honored, so no warning
  minMatch = 2;
  auto r = parse("   ");
  EXPECT_EQ(nullptr, r.root);
  EXPECT_TRUE(r.warnings.empty());
}

TEST_F(SimpleQueryParserTest, quotesOpenOnlyWhereAValueBegins) {
  // mid-token quotes are ordinary term bytes (apostrophe-safe search boxes)
  EXPECT_EQ("can\"t", matchVal(*parse("can\"t").root));

  auto r = parse("say\"hi there\"");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("say\"hi", matchVal(b.optional[0]));
  EXPECT_EQ("there\"", matchVal(b.optional[1]));

  // ...but a quote still opens a phrase at a boundary or after one sign
  const auto* p = std::get_if<api::PhraseQuery>(&parse("\"foo bar\"").root->kind);
  ASSERT_NE(nullptr, p);
  const auto& neg = asBool(*parse("-\"foo bar\"").root);
  ASSERT_EQ(1u, neg.prohibited.size());
  EXPECT_NE(nullptr, std::get_if<api::PhraseQuery>(&neg.prohibited[0].kind));
}

TEST_F(SimpleQueryParserTest, unknownFieldQuotedValueKeepsPhrase) {
  // site: is not a field; the head stays literal text and the quoted value
  // is still a phrase over the default fields
  auto r = parse("site:\"foo bar\"");
  const auto& b = asBool(*r.root);
  ASSERT_EQ(2u, b.optional.size());
  EXPECT_EQ("site:", matchVal(b.optional[0]));
  const auto* p = std::get_if<api::PhraseQuery>(&b.optional[1].kind);
  ASSERT_NE(nullptr, p);
  EXPECT_EQ("foo bar", p->text);
}

TEST_F(SimpleQueryParserTest, unterminatedFieldedQuote) {
  // the unpaired quote is not a quote: the token continues without it
  // (this used to emit the phrase bytes twice and lose the field entirely)
  auto r = parse("status:\"abc");
  const auto& m = asMatch(*r.root);
  EXPECT_EQ("status", m.field);
  EXPECT_EQ("abc", matchVal(*r.root));
}

TEST_F(SimpleQueryParserTest, parenTableMatchesQuoteRule) {
  // a boundary quote protects parens inside the phrase...
  auto r = parse("(\"a )\" b)");
  const auto& g = asBool(*r.root);
  ASSERT_EQ(2u, g.optional.size());
  const auto* p = std::get_if<api::PhraseQuery>(&g.optional[0].kind);
  ASSERT_NE(nullptr, p);
  EXPECT_EQ("a )", p->text);

  // ...but a mid-token quote does not hide a real group behind it
  r = parse("say\"hi (a b)");
  const auto& t = asBool(*r.root);
  ASSERT_EQ(2u, t.optional.size());
  EXPECT_EQ("say\"hi", matchVal(t.optional[0]));
  EXPECT_EQ(2u, asBool(t.optional[1]).optional.size());
}

// ---- corners where one character changes what its neighbors mean ----

TEST_F(SimpleQueryParserTest, corners) {
  struct Case { std::string_view q, any, all; };  // the tree under OR and under AND
  for (const auto& c : {
      // under AND '|' joins the units beside it, even after an explicit '+'
      Case{"a | +b c", "(+body:b body:a body:c)", "(+(body:a body:b) +body:c)"},
      {"a |+b c", "(+body:b body:a body:c)", "(+(body:a body:b) +body:c)"},
      {"a |-b | c", "(body:a body:c -body:b)", "(body:a body:c -body:b)"},
      {"a ||+-b", "(+body:-b body:a)", "(body:a body:-b)"},
      {"a | b | c d", "(body:a body:b body:c body:d)", "(+(body:a body:b body:c) +body:d)"},
      {"a | b c | d", "(body:a body:b body:c body:d)", "(+(body:a body:b) +(body:c body:d))"},
      {"(a | b c) d", "((body:a body:b body:c) body:d)", "(+(body:a body:b) +body:c +body:d)"},
      {"a (| b) c", "(body:a body:b body:c)", "(+body:a +body:b +body:c)"},
      {"a (b |) c", "(body:a body:b body:c)", "(+body:a +body:b +body:c)"},
      {"a (| (b) |) c", "(body:a body:b body:c)", "(+body:a +body:b +body:c)"},
      {"a | b -c", "(body:a body:b -body:c)", "(body:a body:b -body:c)"},
      {"site:\"a b\" | c", "(body:site: body:\"a b\"~0 body:c)", "((+body:site: +body:\"a b\"~0) body:c)"},
      {"title:a | b c", "(title:a body:b body:c)", "(+(title:a body:b) +body:c)"},
      {"site:(a | b c)", "(body:site: (body:a body:b body:c))", "(+body:site: +(+(body:a body:b) +body:c))"},
      // an exclusion is no alternative, but '|' on both sides of it reaches through
      {"a | -b c", "(body:a body:c -body:b)", "(+body:a +body:c -body:b)"},
      {"a -b | c", "(body:a body:c -body:b)", "(+body:a +body:c -body:b)"},
      {"a | -b | c", "(body:a body:c -body:b)", "(body:a body:c -body:b)"},
      {"a | -b | -c | d", "(body:a body:d -body:b -body:c)", "(body:a body:d -body:b -body:c)"},
      {"a | -b -c | d", "(body:a body:d -body:b -body:c)", "(+body:a +body:d -body:b -body:c)"},
      {"a | -b | c d", "(body:a body:c body:d -body:b)", "(+(body:a body:c) +body:d -body:b)"},
      {"-b | a | c", "(body:a body:c -body:b)", "(body:a body:c -body:b)"},
      {"site:\"x y\" | -b | c", "(body:site: body:\"x y\"~0 body:c -body:b)",
       "((+body:site: +body:\"x y\"~0) body:c -body:b)"},
      {"-a | b", "(body:b -body:a)", "(+body:b -body:a)"},
      {"| a b", "(body:a body:b)", "(+body:a +body:b)"},
      // several '|' in a row are one
      {"a || b c", "(body:a body:b body:c)", "(+(body:a body:b) +body:c)"},
      {"||a ||| (|| b)", "(body:a body:b)", "(body:a body:b)"},
      {"a||b |", "body:a||b", "body:a||b"},
      // an empty phrase or group takes the sign and the '|' before it
      {"a | \"\" b", "(body:a body:b)", "(+body:a +body:b)"},
      {"a | () b", "(body:a body:b)", "(+body:a +body:b)"},
      {"a -\"\"b", "(body:a body:b)", "(+body:a +body:b)"},
      // An unpaired quote takes the sign. An open group keeps it.
      {"-\"a", "body:a", "body:a"},
      {"a | \"b", "(body:a body:b)", "(body:a body:b)"},
      {"+(a", "(+body:a)", "(+body:a)"},
      {"\"-a", "body:-a", "body:-a"},
      {"(-a", "(+*:* -body:a)", "(+*:* -body:a)"},
      // only a unit ends the boundary a sign needs
      {"(a)-b", "(body:a body:-b)", "(+body:a +body:-b)"},
      {"()-b", "(+*:* -body:b)", "(+*:* -body:b)"},
      {"(title:\"\")-b", "body:-b", "body:-b"},
      {"(site:\"\")-b", "(body:site: body:-b)", "(+body:site: +body:-b)"},
      {":a", "body::a", "body::a"},
      // a sign before a name that is text covers its phrase too
      {"-site:\"a b\"", "(+*:* -(body:site: body:\"a b\"~0))", "(+*:* -(+body:site: +body:\"a b\"~0))"},
      {"+site:\"a b\" c", "(+(body:site: body:\"a b\"~0) body:c)", "(+(+body:site: +body:\"a b\"~0) +body:c)"},
      {"c | -site:\"a b\" | d", "(body:c body:d -(body:site: body:\"a b\"~0))",
       "(body:c body:d -(+body:site: +body:\"a b\"~0))"},
      {"-count:\"x\"~2", "(+*:* -(body:count: body:\"x\"~2))", "(+*:* -(+body:count: +body:\"x\"~2))"},
      {"-site:\"\" a", "(body:a -body:site:)", "(+body:a -body:site:)"},
      // suffixes
      {"a*~1", "body:a*~1", "body:a*~1"},
      {"a~99999999999", "body:a", "body:a"},
      {"*:*~2", "(*:* body:~2)", "(+*:* +body:~2)"},
      // a group ends the boundary if something is in it
      {"-((a )\"x) \"b\"", "(body:\"b\"~0 -(body:a body:\"x))", "(+body:\"b\"~0 -(+body:a +body:\"x))"},
      {"(( )\"x) b\" c)", "(body:\"x) b\"~0 body:c)", "(+body:\"x) b\"~0 +body:c)"}}) {
    SCOPED_TRACE(c.q);
    op = Operator::OR;
    EXPECT_EQ(c.any, show(parse(c.q).root));
    op = Operator::AND;
    EXPECT_EQ(c.all, show(parse(c.q).root));
  }
}

TEST_F(SimpleQueryParserTest, aNameNeedsAnAdjacentValue) {
  op = Operator::AND;
  words.emplace();
  qualifiers = R"({"title":{},"by":{"fields":["title"]}})";
  for (bool instant : {false, true}) {
    searchBox = instant;
    for (auto [typed, expected] : {std::pair{"title: blade", "blade"}, {"blade title: run", "blade run"},
                                 {"-title: blade", "blade"}, {"a | title: b", "a | () b"},
                                 {"title:\"\"", ""}, {"title:()", ""}, {"+BY: blade", "blade"},
                                 {"title:~1", ""}, {"title:\"", ""}, {"title:(", ""}}) {
      SCOPED_TRACE(typed);
      auto r = parse(typed);
      EXPECT_EQ(show(parse(expected).root), show(r.root));
      ASSERT_EQ(instant ? 0u : 1u, r.warnings.size());
      if (!instant) {
        EXPECT_TRUE(hasWarning(r, "qualifier_without_value"));
      }
    }
    auto unknown = parse("terminator: dark fate");
    EXPECT_EQ("~:terminator: dark fate", show(unknown.root));
    EXPECT_TRUE(unknown.warnings.empty());
  }
}

TEST_F(SimpleQueryParserTest, nameBeforeGroup) {
  qualifiers = R"(["title","status","count"])";
  struct Case { std::string_view q, any, all; };  // the tree under OR and under AND
  for (const auto& c : {
      Case{"title:(a b)", "(title:a title:b)", "(+title:a +title:b)"},
      {"title:(\"a b\"~2 c* d~1)", "(title:\"a b\"~2 title:c* title:d~1)", "(+title:\"a b\"~2 +title:c* +title:d~1)"},
      {"c title:(a | b)", "(body:c (title:a title:b))", "(+body:c +(title:a title:b))"},
      // the sign and the '|' are for the group
      {"-title:(a b) c", "(body:c -(title:a title:b))", "(+body:c -(+title:a +title:b))"},
      {"+title:(a b) c", "(+(title:a title:b) body:c)", "(+(+title:a +title:b) +body:c)"},
      {"title:(a b) | c", "((title:a title:b) body:c)", "((+title:a +title:b) body:c)"},
      // a name inside wins, for what it stands before
      {"title:(a status:x (b status:(y z)) c)", "(title:a status:x (title:b (status:y status:z)) title:c)",
       "(+title:a +status:x +title:b +(+status:y +status:z) +title:c)"},
      {"title:(a *:*)", "(title:a *:*)", "(+title:a +*:*)"},
      // text that looks like a name is text of the field
      {"title:(site:a)", "title:site:a", "title:site:a"},
      {"title:(-site:\"a b\" c)", "(title:c -(title:site: title:\"a b\"~0))", "(+title:c -(+title:site: +title:\"a b\"~0))"},
      // a value the field cannot read is text for what is around the group
      {"count:(1 | 2)", "(#(count:1 count:2))", "(#(count:1 count:2))"},
      {"count:(a 1 b* \"c d\")", "(#count:1 body:a body:b* body:\"c d\"~0 @1)", "(#count:1 +body:a +body:b* +body:\"c d\"~0)"},
      {"title:(count:(a 1))", "(#count:1 title:a @1)", "(#count:1 +title:a)"},
      {"title:(count:a)", "title:count:a", "title:count:a"},
      // nothing inside says nothing, like ()
      {"title:()", "nothing", "nothing"},
      {"a title:() b", "(body:a body:b)", "(+body:a +body:b)"},
      {"title:()-b", "body:-b", "body:-b"},
      // of a name that is text, a sign covers both parts, and so does '|' under AND
      {"a -site:(b c)", "(body:a -(body:site: (body:b body:c)))", "(+body:a -(+body:site: +(+body:b +body:c)))"},
      {"a +site:(b)", "(+(body:site: body:b) body:a)", "(+body:a +(+body:site: +body:b))"},
      {"a | site:(b c)", "(body:a body:site: (body:b body:c))", "(body:a (+body:site: +(+body:b +body:c)))"},
      {"site:(a b) | c d", "(body:site: (body:a body:b) body:c body:d)",
       "(+((+body:site: +(+body:a +body:b)) body:c) +body:d)"},
      {"-site:() a", "(body:a -body:site:)", "(+body:a -body:site:)"},
      {"site:()-a", "(body:site: body:-a)", "(+body:site: +body:-a)"},
      {"title:(-site:(a))", "(+*:* -(title:site: title:a))", "(+*:* -(+title:site: +title:a))"},
      // The name has to touch the opening parenthesis.
      {"title: (a)", "body:a", "body:a"},
      {"title:(a", "title:a", "title:a"},
      {"title:\"(a)", "body:a", "body:a"},
      {"title\\:(a)", "(body:title: body:a)", "(+body:title: +body:a)"},
      {"rating:(1)", "(body:rating: body:1)", "(+body:rating: +body:1)"}}) {
    SCOPED_TRACE(c.q);
    op = Operator::OR;
    EXPECT_EQ(c.any, show(parse(c.q).root));
    op = Operator::AND;
    EXPECT_EQ(c.all, show(parse(c.q).root));
  }
  EXPECT_EQ("'a' is not a valid integer value for field 'count'; treated as text",
            parse("count:(1 a)").warnings[0].message);
  EXPECT_TRUE(parse("count:(1 2) site:(1) rating:(1)").warnings.empty());
  // A parenthesis beyond the depth limit cannot attach a value to the name.
  std::string nested = std::string(63, '(') + "title:(a)" + std::string(63, ')');  // the result refers to it
  auto deep = parse(nested);
  EXPECT_EQ("body:a", show(deep.root));
  EXPECT_TRUE(hasWarning(deep, "depth_clamped"));
  EXPECT_TRUE(hasWarning(deep, "qualifier_without_value"));
}

TEST_F(SimpleQueryParserTest, warningsFollowTheInput) {
  auto codes = [&](std::string_view q) {
    std::string out;
    for (const auto& w : parse(q).warnings) out += fmt::format("{} ", w.code);
    return out;
  };
  // Each kind is declared once, for the first text that caused it.
  EXPECT_EQ("numeric_field_value fuzzy_clamped phrase_slop_malformed ", codes("count:x a~5 \"b c\"~z count:y d~9"));
  EXPECT_EQ("'x' is not a valid integer value for field 'count'; treated as text",
            parse("count:x count:y").warnings[0].message);
  EXPECT_EQ("phrase_slop_clamped exists_field_unknown ", codes("\"a b\"~99999999999 site:* site:a"));
  // Depth is declared where the first ignored parenthesis stands.
  EXPECT_EQ("fuzzy_clamped depth_clamped numeric_field_value ",
            codes("a~5 " + std::string(64, '(') + "count:x" + std::string(64, ')') + " b~6"));
  // A name that the request does not have is text.
  qualifiers = "[]";
  EXPECT_EQ("", codes("count:x count:* status:\"a b\" status:\"a site:* title:(b)"));
}

// ---- qualifiers: names of the schema, and the request's own ----

TEST_F(SimpleQueryParserTest, qualifiersWithoutFieldsAreSchemaNames) {
  struct Case { std::string_view qualifiers, q, tree; };
  for (const auto& c : std::initializer_list<Case>{
      {"{}", "a title:b", "(body:a body:title:b)"},
      {"{}", "title:*", "body:title:*"},
      {R"(["title","nosuch"])", "title:a status:b Title:c nosuch:d", "(title:a body:status:b body:Title:c body:nosuch:d)"},
      {R"(["*"])", "title:a count:1 nosuch:b new_s:*", "(#count:1 title:a body:nosuch:b new_s:* @1)"},
      // the schema is asked for what is typed, so the field need not exist
      {R"(["*_s"])", "new_s:a new_t:b status:c _x_s:d", "(new_s:a body:new_t:b body:status:c body:_x_s:d)"},
      {R"(["t*e","*t*"])", "title:(a status:b) count:1 url:c", "(#count:1 (title:a status:b) body:url:c @1)"},
      // a filter, where the field can read the value
      {R"({"*":{"filter":true}})", "a status:x -count:1 rating:*", "(#status:x #rating:* body:a -count:1 @1)"},
      {R"({"*":{"filter":true}})", "count:x status:y*", "(#status:y* body:count:x @1)"},
      // the name itself, then the longest pattern, then the first in byte order
      {R"({"*":{"filter":true},"title":{},"titl*":{"filter":true}})", "title:a body:b", "(#body:b title:a @1)"},
      {R"({"*":{},"st*":{"filter":true}})", "status:a title:b", "(#status:a title:b @1)"},
      {R"({"sta*":{},"*tus":{"filter":true}})", "status:a", "(#status:a)"},
      {R"({"*tus":{"filter":true},"sta*":{}})", "status:a", "(#status:a)"},
      {R"({"*":{},"*":{"filter":true}})", "status:a", "(#status:a)"},
      // the request's own names before those of the schema
      {R"({"*":{"filter":true},"status":{},"Status":{"fields":["title"]}})", "status:a url:b", "(#url:b title:a @1)"}}) {
    SCOPED_TRACE(fmt::format("{} with {}", c.q, c.qualifiers));
    qualifiers = c.qualifiers;
    EXPECT_EQ(c.tree, show(parse(c.q).root));
  }
}

TEST_F(SimpleQueryParserTest, qualifiersWithFieldsAreOwnNames) {
  qualifiers = R"({"t":{"fields":["title^2","body"]}, "n":{"fields":["count"]}, "s":{"fields":["status"],"filter":true}, "one":{"fields":["title"]}})";
  struct Case { std::string_view q, any, all; };  // the tree under OR and under AND
  for (const auto& c : {
      Case{"t:a", "(title:a^2 body:a)", "(title:a^2 body:a)"},
      {"t:a* one:b~1", "((title:a*^2 body:a*) title:b~1)", "(+(title:a*^2 body:a*) +title:b~1)"},
      {"T:a", "(title:a^2 body:a)", "(title:a^2 body:a)"},
      {"-t:\"a b\"~2", "(+*:* -(title:\"a b\"~2^2 body:\"a b\"~2))", "(+*:* -(title:\"a b\"~2^2 body:\"a b\"~2))"},
      // having a value scores the same for one field as for several
      {"t:*", "const(title:* body:*)", "const(title:* body:*)"},
      {"one:*", "consttitle:*", "consttitle:*"},
      {"title:a status:b", "(body:title:a body:status:b)", "(+body:title:a +body:status:b)"},
      {"title:(a)", "(body:title: body:a)", "(+body:title: +body:a)"},
      {"t:(a b)", "((title:a^2 body:a) (title:b^2 body:b))", "(+(title:a^2 body:a) +(title:b^2 body:b))"},
      // each value of a filter's group is a filter
      {"n:(1 | 2)", "(#(count:1 count:2))", "(#(count:1 count:2))"},
      {"a n:(1 | 2)", "(#(count:1 count:2) body:a @1)", "(#(count:1 count:2) +body:a)"},
      {"n:(1 2)", "(#count:1 #count:2)", "(#count:1 #count:2)"},
      {"a -n:(1 2)", "(body:a -(#count:1 #count:2))", "(+body:a -(#count:1 #count:2))"},
      {"n:(b 1)", "(#count:1 body:b @1)", "(#count:1 +body:b)"},
      {"n:(one:a 1 s:x)", "(#count:1 #status:x title:a @1)", "(#count:1 #status:x +title:a)"},
      {"t:(a n:(b 1))", "((title:a^2 body:a) (#count:1 (title:b^2 body:b) @1))",
       "(+(title:a^2 body:a) +(#count:1 +(title:b^2 body:b)))"},
      {"a | n:(1 b)", "(body:a (#count:1 body:b @1))", "(body:a (#count:1 +body:b))"},
      {"n:(x:\"1\" | 2)", "(#(count:1 count:2) body:x: @1)", "((#count:1 +body:x:) (#count:2))"},
      // a filter restricts its level under OR too
      {"n:1", "(#count:1)", "(#count:1)"},
      {"a b n:1", "(#count:1 body:a body:b @1)", "(#count:1 +body:a +body:b)"},
      {"a n:1 s:\"x y\"", "(#count:1 #status:x y body:a @1)", "(#count:1 #status:x y +body:a)"},
      {"+a b +n:1", "(#count:1 +body:a body:b)", "(#count:1 +body:a +body:b)"},
      {"a -n:1", "(body:a -count:1)", "(+body:a -count:1)"},
      {"n:1 -a", "(#count:1 -body:a)", "(#count:1 -body:a)"},
      {"a n:*", "(#count:* body:a @1)", "(#count:* +body:a)"},
      {"a \"\" n:1", "(#count:1 body:a @1)", "(#count:1 +body:a)"},
      // Bare AND groups put filters and exclusions in the containing list.
      {"a (n:1)", "(#count:1 body:a @1)", "(#count:1 +body:a)"},
      {"a (b n:1)", "(body:a (#count:1 body:b @1))", "(#count:1 +body:a +body:b)"},
      // and so does a group that only excludes, if a filter is among that
      {"-n:1", "(#*:* -count:1)", "(#*:* -count:1)"},
      {"a n:(-1)", "(#(#*:* -count:1) body:a @1)", "(#(#*:* -count:1) +body:a)"},
      {"a (-n:1 -b)", "(#(#*:* -count:1 -body:b) body:a @1)", "(+body:a -count:1 -body:b)"},
      {"a (-b)", "(body:a (+*:* -body:b))", "(+body:a -body:b)"},
      // beside '|' it is an alternative without a score
      {"a | n:1", "(body:a (#count:1))", "(body:a (#count:1))"},
      {"n:1 | a b", "(((#count:1) body:a) body:b)", "(+((#count:1) body:a) +body:b)"},
      {"a | -b | n:1", "(body:a (#count:1) -body:b)", "(body:a (#count:1) -body:b)"},
      {"a | (n:1 s:x)", "(body:a (#count:1 #status:x))", "(body:a (#count:1 #status:x))"},
      // and alternatives that are all filters are one filter
      {"a n:1 | n:2", "(#(count:1 count:2) body:a @1)", "(#(count:1 count:2) +body:a)"},
      // a '+' under OR requires its alternative, and the filters beside it say nothing
      {"+a | n:1 b", "(+body:a body:b)", "(+(body:a (#count:1)) +body:b)"},
      {"n:1 | a | +b", "(+body:b body:a)", "((#count:1) body:a body:b)"},
      {"+n:1 | a b", "(+(#count:1) body:a body:b)", "(+((#count:1) body:a) +body:b)"},
      {"+n:1 | n:2 a", "(#count:1 body:a @1)", "(#(count:1 count:2) +body:a)"},
      {"n:1 | n:2", "(#(count:1 count:2))", "(#(count:1 count:2))"},
      {"n:1 | -a", "(#count:1 -body:a)", "(#count:1 -body:a)"},
      // what the field cannot match is text
      {"a n:x", "(body:a body:n:x)", "(+body:a +body:n:x)"},
      {"n:x* s:x~1", "(body:n:x* body:s:x~1)", "(+body:n:x* +body:s:x~1)"},
      {"n:\"x y\"", "(body:n: body:\"x y\"~0)", "(+body:n: +body:\"x y\"~0)"}}) {
    SCOPED_TRACE(c.q);
    op = Operator::OR;
    EXPECT_EQ(c.any, show(parse(c.q).root));
    op = Operator::AND;
    EXPECT_EQ(c.all, show(parse(c.q).root));
  }
  // one value, so all of its terms, under OR too
  op = Operator::OR;
  qualifiers = R"({"b":{"fields":["body"],"filter":true}})";
  auto value = parse("b:sci-fi");
  EXPECT_EQ(Operator::AND, std::get<api::Match>(asBool(*value.root).filter[0].kind).operator_);
  // A value in any of several fields: those that can read it.
  qualifiers = R"({"who":{"fields":["count","status","count","rating"],"filter":true}, "n":{"fields":["count","rating"],"filter":true}})";
  EXPECT_EQ("(#(count:1 status:1 rating:1) body:a @1)", show(parse("a who:1").root));
  EXPECT_EQ("(#(count:1 status:1 rating:1) -status:x)", show(parse("who:1 -who:x").root));
  EXPECT_EQ("(#(count:* status:* rating:*))", show(parse("who:*").root));
  EXPECT_EQ("(#rating:1.5)", show(parse("n:1.5").root));
  EXPECT_EQ("body:n:x", show(parse("n:x").root));
  EXPECT_EQ("numeric_field_value", parse("n:x").warnings[0].code);
  qualifiers = R"({"n":{"fields":["count"],"filter":true},"s":{"fields":["status"],"filter":true}})";
  minMatch = 2;
  EXPECT_EQ("(#count:1 body:a body:b body:c @2)", show(parse("a b c n:1").root));
  // A filter has no vote of its own: alternatives with one are a single clause.
  EXPECT_EQ("((body:a (#count:1)) body:b @2)", show(parse("a | n:1 b").root));
  EXPECT_EQ("((body:a body:b (#count:1)) body:c @2)", show(parse("a | b | n:1 c").root));
  EXPECT_EQ("(body:a body:b body:c @2)", show(parse("a | b c").root));
  for (auto each : {Operator::OR, Operator::AND}) {
    op = each;
    EXPECT_EQ("(body:a (#count:1))", show(parse("a | n:1").root));
    EXPECT_EQ("(#count:2 body:a (#count:1) @1)", show(parse("a | n:1 n:2").root));
  }

  auto unreadable = parse("n:x");
  ASSERT_EQ(1u, unreadable.warnings.size());
  EXPECT_EQ("'x' is not a valid integer value for field 'n'; treated as text", unreadable.warnings.front().message);
  EXPECT_TRUE(parse("s:x*").warnings.empty());
  EXPECT_TRUE(hasWarning(parse("s:x~1"), "numeric_field_syntax"));
  EXPECT_TRUE(parse("title:a title:* N:1").warnings.empty());
}

// The same spelling can lead to one field for searching and to another for
// having a value, so the order of a qualifier's fields must not matter.
TEST_F(SimpleQueryParserTest, hasValueResolvesFieldsOnItsOwn) {
  api::SchemaDef def;
  std::string error;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{"id":"id","body":{"type":"text"},
      "genre":{"type":"string","index":"none","column":false,"stored":true,"variants":{"t":{"type":"text"}},"defaults":{"search":"t"}}}})",
      arena, &error)) << error;
  schema = Schema::fromProto(def, nullptr);
  for (std::string_view order : {R"(["genre","genre__t"])", R"(["genre__t","genre"])"}) {
    SCOPED_TRACE(order);
    std::string binding = fmt::format(R"({{"g":{{"fields":{}}}}})", order);
    qualifiers = binding;
    auto r = parse("g:*");
    EXPECT_EQ("constgenre__t:*", show(r.root));
    EXPECT_TRUE(r.warnings.empty());
  }
}

TEST_F(SimpleQueryParserTest, everyQualifierIsChecked) {
  auto error = [&](std::string_view json) -> std::string {
    qualifiers = json;
    try {
      parse("foo");
    } catch (const std::exception& e) {
      return e.what();
    }
    return "accepted";
  };
  for (auto [json, part] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
      {R"({"x":{"fields":["title","nosuch"]}})", "nosuch"},
      {R"({"x":{"fields":["title","count"]}})", "not supported on int field"},
      {R"({"x":{"fields":["title^0"]}})", "must be finite and > 0"},
      {R"({"x":{"fields":["count","nosuch"],"filter":true}})", "nosuch"},
      {R"({"x":{"fields":["count^2"],"filter":true}})", "field 'count' has a weight, but a filter adds no score"},
      {R"({"x":{"fields":["count^2"]}})", "field 'count' has a weight, but a filter adds no score"},
      {R"({"x":{"fields":[{"field":""}],"filter":true}})", ""}}) {
    auto text = error(json);
    EXPECT_TRUE(text.starts_with("simple_query qualifier 'x': ")) << json << ": " << text;
    EXPECT_TRUE(text.contains(part)) << json << ": " << text;
  }
  for (auto name : {"", "*", "a*", "a b", "a:b", "a\\\"b", "a\u201Db", "a(", ")", "a\\\\b", "-a", "+a", "|a", "\xe3\x80\x80"}) {
    EXPECT_TRUE(error(fmt::format(R"({{"{}":{{"fields":["count"],"filter":true}}}})", name)).contains("a name with 'fields' must not be empty")) << name;
  }
  EXPECT_TRUE(error(R"({"year":{"fields":["count"],"filter":true},"Year":{"fields":["status"],"filter":true}})").contains("differs only in case"));
  EXPECT_EQ("accepted", error(R"({"price-usd":{"fields":["count"],"filter":true},"#":{"fields":["status"],"filter":true}})"));
}

// ---- the input itself: units and where they stand ----

TEST_F(SimpleQueryParserTest, unicodePhraseDelimiters) {
  using Kind = SimpleQueryUnit::Kind;
  for (std::string_view q : {"\u201Cred fox\u201D", "\u201Ered fox\u201C", "\u201Dred fox\u201D",
                            "\u201Fred fox\u201D", "\u00ABred fox\u00BB", "\u00BBred fox\u00AB",
                            "\uFF02red fox\uFF02", "\"red fox\u201D", "\u201Cred fox\""}) {
    SCOPED_TRACE(q);
    auto input = parseSimpleQueryInput(q, arena);
    ASSERT_EQ(1u, input.units.size());
    EXPECT_EQ(Kind::PHRASE, input.units[0].kind);
    EXPECT_FALSE(input.units[0].openQuote);
    EXPECT_EQ("red fox", input.units[0].text);
  }

  for (std::string_view q : {"'red fox'", "\u2018red fox\u2019", "\u2033red fox\u2033", "\u300Cred fox\u300D"}) {
    SCOPED_TRACE(q);
    auto input = parseSimpleQueryInput(q, arena);
    ASSERT_EQ(2u, input.units.size());
    EXPECT_EQ(Kind::WORD, input.units[0].kind);
    EXPECT_EQ(Kind::WORD, input.units[1].kind);
  }
}

TEST_F(SimpleQueryParserTest, unitsKeepTheirPlaceInTheInput) {
  using Kind = SimpleQueryUnit::Kind;
  using Sign = SimpleQueryUnit::Sign;
  std::string_view q = "+title:\u201E\u00E9\\\u201Dx\u00BB~2 12\u201D drill \\\uFF02tail "
                       "-(foo\\:bar | (baz*) \"open) site:qux~1 *:* -title:(a) site:(b)";
  auto input = parseSimpleQueryInput(q, arena);
  struct Expected {
    Kind kind;
    std::string_view raw, value, head, text;
    Sign sign = Sign::NONE;
    size_t members = 0;
  };
  const Expected expected[] = {
      {Kind::PHRASE, "+title:\u201E\u00E9\\\u201Dx\u00BB~2", "\u00E9\\\u201Dx", "title:", "\u00E9\u201Dx", Sign::REQUIRED},
      {Kind::WORD, "12\u201D", "12\u201D", "", "12\u201D"},
      {Kind::WORD, "drill", "drill", "", "drill"},
      {Kind::WORD, "\\\uFF02tail", "\\\uFF02tail", "", "\uFF02tail"},
      {Kind::GROUP, "-(foo\\:bar | (baz*) \"open)", "foo\\:bar | (baz*) \"open", "", "", Sign::PROHIBITED, 5},
      {Kind::WORD, "foo\\:bar", "foo\\:bar", "", "foo:bar"},
      {Kind::PIPE, "|", "", "", ""},
      {Kind::GROUP, "(baz*)", "baz*", "", "", Sign::NONE, 1},
      {Kind::PREFIX, "baz*", "baz", "", "baz"},
      {Kind::WORD, "open", "open", "", "open"},
      {Kind::FUZZY, "site:qux~1", "qux", "site:", "qux"},
      {Kind::ALL, "*:*", "", "", ""},
      {Kind::GROUP, "-title:(a)", "a", "title:", "", Sign::PROHIBITED, 1},
      {Kind::WORD, "a", "a", "", "a"},
      {Kind::GROUP, "site:(b)", "b", "site:", "", Sign::NONE, 1},
      {Kind::WORD, "b", "b", "", "b"}};
  EXPECT_EQ(q, input.raw);
  ASSERT_EQ(std::size(expected), input.units.size());
  auto slice = [&](SourceSpan span) { return q.substr(span.start, span.end - span.start); };
  for (size_t i = 0; i < input.units.size(); i++) {
    const auto& unit = input.units[i];
    const auto& want = expected[i];
    SCOPED_TRACE(want.raw);
    EXPECT_EQ(want.kind, unit.kind);
    EXPECT_EQ(want.raw, slice(unit.raw));
    EXPECT_EQ(want.value, slice(unit.value));
    EXPECT_EQ(want.head, unit.head);
    EXPECT_EQ(want.text, unit.text);
    EXPECT_EQ(want.sign, unit.sign);
    EXPECT_EQ(want.members, unit.members);
  }
  // Text without escapes is not copied.
  EXPECT_EQ(q.data() + input.units[2].value.start, input.units[2].text.data());
  EXPECT_EQ(2, input.units[0].slop);
  EXPECT_EQ("site:qux", input.units[10].token);
  EXPECT_EQ(1, input.units[10].edits);
}

TEST_F(SimpleQueryParserTest, caretInTheInput) {
  struct Case {
    std::string_view q;
    size_t caret;
    std::string_view value;
    size_t offset = 0;
  };
  for (auto [q, caret, value, offset] : std::initializer_list<Case>{
           {"ultra", 5, "ultra", 5}, {"ultra ", 6, ""}, {"(ultra)", 7, ""}, {"(ultra)", 6, "ultra", 5},
           {"(ultra", 6, "ultra", 5}, {"f(x", 3, "x", 1}, {"(500", 4, "500", 3}, {"8 pack)", 7, ""},
           {"(\"new yor", 9, "new yor", 7}, {"iphone (red)", 12, ""}, {"-(blade | fug", 13, "fug", 3},
           {"\"ultra\"", 7, ""}, {"\"new yor", 8, "new yor", 7}, {"\"new yor ", 9, ""},
           {"\u00BBnew yor", 9, "new yor", 7}, {"\u201Cnew y\\or", 10, "new yor", 6},
           {"\u201Cnew yor\u201D", 13, ""}, {"\u00ABred fox\u201D drill", 16, "drill", 3},
           {"\"new yor today", 8, "new yor today", 7}, {"red ultr", 3, "red", 3}, {"red ultr", 4, ""},
           {"red\xe3\x80\x80ultr", 6, ""}, {"\xc3\xa9" "clair noir", 2, "\xc3\xa9" "clair", 2},
           {"name:ultr", 9, "name:ultr", 9}, {"ultr*", 4, ""}, {"ultr~", 4, ""},
           {"-ultr", 5, "-ultr", 5}, {"red -ultr", 9, ""}, {"a |-5", 5, "-5", 2},
           {"na\\me:ultr", 8, "name:ultr", 7}, {"\"new y\\or", 8, "new yor", 6}}) {
    SCOPED_TRACE(q);
    auto input = parseSimpleQueryInput(q, arena, {.searchBox = true}, caret);
    if (value.empty()) {
      EXPECT_FALSE(input.caret);
      continue;
    }
    ASSERT_TRUE(input.caret);
    const auto& unit = input.units[input.caret->unit];
    EXPECT_EQ(value, unit.kind == SimpleQueryUnit::Kind::PHRASE ? unit.text : unit.token);
    EXPECT_EQ(offset, input.caret->offset);
  }
  EXPECT_FALSE(parseSimpleQueryInput("ultra", arena, {.searchBox = true}).caret);
}

TEST_F(SimpleQueryParserTest, caretAfterUnmatchedUnicodeDelimiter) {
  std::string_view q = "name:\u201Cab\\c";
  auto input = parseSimpleQueryInput(q, arena, {}, q.size());
  ASSERT_TRUE(input.caret);
  const auto& unit = input.units[input.caret->unit];
  EXPECT_EQ(SimpleQueryUnit::Kind::WORD, unit.kind);
  EXPECT_EQ("name:abc", unit.token);
  EXPECT_EQ(8u, input.caret->offset);
}

TEST_F(SimpleQueryParserTest, unfinishedWords) {
  api::SchemaDef def;
  std::string error;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{
    "body":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf",{"name":"stop","params":{"words":["the"]}}]}},
    "whole":{"type":"text","analyzer":{"tokenizer":"whitespace","filters":["lowercase"]}},
    "count":"int", "sku":"string", "id":"id"}})", arena, &error)) << error;
  schema = Schema::fromProto(def);
  searchBox = true;
  words.emplace();
  op = Operator::AND;
  fields = {"body", "whole"};
  qualifiers = R"({"name":{"fields":["body"]},"tag":{"fields":["sku"],"filter":true},"count":{},"sku":{},"id":{}})";
  auto active = [&](std::string_view q, std::optional<size_t> caret) {
    std::vector<std::string_view> forms;
    auto visit = [&](this auto&& self, const SimpleQueryNode& n) -> void {
      if (n.words) {
        for (const auto& w : n.words->typed.words) {
          if (w.unfinished) forms.push_back(w.form);
        }
      }
      if (n.clauses) {
        for (auto list : {n.clauses->required, n.clauses->optional, n.clauses->filter, n.clauses->prohibited}) {
          for (const auto& child : list) self(child);
        }
      }
    };
    visit(lower(q, caret).root);
    std::ranges::sort(forms);
    return forms;
  };
  using Forms = std::vector<std::string_view>;
  for (const auto& [q, expected] : std::initializer_list<std::pair<std::string_view, Forms>>{
           {"ultra", {"ultra", "ultra"}}, {"ultra ", {}}, {"\"ultra\"", {}}, {"(ultra)", {}},
           {"red ultr", {"redultr", "redultr", "ultr", "ultr"}},
           {"c.e. bro", {"bro", "bro", "c.e.bro", "c.ebro", "ebro"}},
           {"c.e", {"c.e", "c.e", "ce", "e"}}, {"wi-", {"wi", "wi-"}}, {"what?", {"what", "what?"}},
           {"t-shi", {"shi", "t-shi", "tshi"}}, {"\"new yor", {"yor", "yor"}},
           {"name:ultr", {"ultr"}}, {"tag:ultr", {}}, {"-ultr", {"-ultr", "ultr"}}, {"red -ultr", {}},
           {"ultr*", {}}, {"ultr~", {}}, {"count:196", {}}, {"sku:AB-12", {"AB-12"}}, {"id:AB-12", {"AB-12"}}}) {
    EXPECT_EQ(expected, active(q, q.size())) << q;
  }
  // Same name syntax, now bound as an exact qualifier.
  qualifiers = R"({"name":{"fields":["sku"],"filter":true}})";
  EXPECT_EQ(Forms{}, active("name:ultr", 9));
  EXPECT_EQ(Forms{}, active("messiah dune", {}));
  EXPECT_EQ((Forms{"messiah", "messiah"}), active("messiah dune", 4));
  fields = {"body", "sku", "id"};
  EXPECT_EQ((Forms{"12", "AB-12", "AB-12", "ab12"}), active("AB-12", 5));
  fields = {"body"};
  EXPECT_EQ((Forms{"the"}), active("the the", 7)); // the finished stop word is dropped
  EXPECT_EQ((Forms{"dunethe", "the"}), active("dune the", 8));
  EXPECT_EQ(Forms{}, active("dune the ", 9));
  std::vector<std::string> notes;
  lower("dune mess", 9, &notes);
  EXPECT_TRUE(std::ranges::any_of(notes, [](const std::string& note) { return note.contains(" dune mess* in "); }));

  auto second = lower("red red", 7);
  ASSERT_TRUE(second.root.words);
  const auto& typed = second.root.words->typed;
  ASSERT_EQ(2u, typed.places.size());
  EXPECT_FALSE(typed.places[0].needed);
  EXPECT_FALSE(typed.places[1].needed);
  ASSERT_GE(typed.words.size(), 2u);
  auto first = typed.words[0], last = typed.words[1];
  ASSERT_EQ("red", first.form);
  ASSERT_EQ("red", last.form);
  last.first = first.first;
  EXPECT_FALSE(first.unfinished);
  EXPECT_TRUE(last.unfinished);
  EXPECT_NE(first, last);
  EXPECT_NE(typed, lower("red red").root.words->typed);
}

TEST_F(SimpleQueryParserTest, caretDoesNotChangeOmissionEligibility) {
  searchBox = true;
  words.emplace();
  using Forms = std::vector<std::string_view>;
  struct Case {
    std::string_view text;
    Operator op;
    int32_t minMatch;
    bool mayLack;
    Forms unfinished;
  };
  for (const auto& c : std::initializer_list<Case>{
           {"red | blu", Operator::AND, 1, false, {"blu"}},
           {"red blu", Operator::OR, 1, false, {"blu", "redblu"}},
           {"red blu", Operator::AND, 0, true, {"blu", "redblu"}}}) {
    op = c.op;
    for (bool space : {false, true}) {
      std::string q(c.text);
      if (space) q += ' ';
      SCOPED_TRACE(fmt::format("{} '{}'", c.minMatch, q));
      auto root = lower(q, q.size()).root;
      ASSERT_TRUE(root.words);
      EXPECT_EQ(c.minMatch, root.words->min_match);
      EXPECT_EQ(c.mayLack, root.words->min_remaining >= 0);
      const auto& typed = root.words->typed;
      ASSERT_EQ(2u, typed.places.size());
      EXPECT_FALSE(typed.places[0].needed);
      EXPECT_FALSE(typed.places[1].needed);
      Forms unfinished;
      for (const auto& word : typed.words) {
        if (word.unfinished) unfinished.push_back(word.form);
      }
      std::ranges::sort(unfinished);
      EXPECT_EQ(space ? Forms{} : c.unfinished, unfinished);
    }
  }
}

// Plain words of one list are one query where that finds what they find apart.
// Whatever is typed, ten times as much takes about ten times as long, and by far
// not a hundred times.
TEST_F(SimpleQueryParserTest, timeGrowsWithTheInput) {
  using namespace std::chrono;
  static constexpr std::string_view PIECES[] = {
      "-a ", "+a ", "| a ", "a ", "a.", "a-", "a\"", "\"", "\" ", "a:\" ", "(a \" ", "(", ")", ")(", "()", "-(a ", "(a) ", "a~1", "a* ",
      "\\", ":", "a:", "-1 ", "& ", "f#_t:a ", "f#_s:a-b ", "f#_s:(a) ", "f#: ", "\"a b\" c-d "};  // # is a number
  fields = {"title", "body", "status"};
  auto text = [](std::string_view piece, size_t size) {
    std::string q(size / 3, ' ');
    for (int i = 0; q.size() < size; i++) {
      for (char c : piece) c == '#' ? q += std::to_string(i) : q += c;
    }
    return q;
  };
  auto time = [&](const std::string& q) {
    arena.release();
    auto start = steady_clock::now();
    lower(q);
    return steady_clock::now() - start;
  };
  for (int mode = 0; mode < 3; mode++) {
    if (mode > 0) words.emplace();
    searchBox = mode == 2;
    op = searchBox ? Operator::AND : Operator::OR;
    minMatch = searchBox ? 0 : 3;
    for (auto piece : PIECES) {
      size_t size = piece.contains('#') ? 30000 : 1500;  // lists by name show their second power late
      auto little = text(piece, size), much = text(piece, 10 * size);
      double times = 0;
      for (int again = 0; again == 0 || (times > 30 && again < 5); again++) times = duration<double>(time(much)) / time(little);
      EXPECT_LT(times, 30) << piece << " mode " << mode;
    }
  }
}

TEST_F(SimpleQueryParserTest, plainWordsAreLookedUpTogether) {
  api::SchemaDef def;
  std::string error;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{"status":"string",
    "spans":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["span2"]}},
    "body":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]}},
    "title":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]}}}})", arena, &error)) << error;
  schema = Schema::fromProto(def);
  words.emplace();
  auto expect = [&](Operator operator_, int32_t min, std::string_view q, std::string_view expected) {
    op = operator_;
    minMatch = min;
    EXPECT_EQ(expected, show(parse(q).root)) << q << " min_match " << min;
  };
  constexpr auto AND = Operator::AND, OR = Operator::OR;
  expect(AND, 0, "a b c", "~:a b c");
  expect(AND, 0, "a +b c", "~:a|b c");  // nothing joins over a sign
  expect(AND, 0, "a \"b c\" d", "(+~:a|d +body:\"b c\"~0)");
  expect(AND, 0, "a -b c", "(+~:a|c -body:b)");
  expect(AND, 0, "a -(b c) d", "(+~:a|d -(+body:b +body:c))");
  expect(AND, 0, "a b* c~ d~0 e\\ f", "(+~:a +body:b* +body:c~ +body:d +body:e f)");
  expect(AND, 0, "rock & roll wi-fi", "~:rock roll wi-fi");
  expect(AND, 0, "a | b c", "(+~:a|b@1 +~:c)");
  expect(AND, 0, "a | b", "~:a|b@1");
  expect(AND, 0, "(a b) | c", "(~:a b ~:c)");
  expect(AND, 0, "a title:(b c)", "(+~:a +~:b c)");
  expect(AND, 0, "nosuch:\"a b\" c", "(+~:nosuch|c +body:\"a b\"~0)");
  // A unit of several places has the operator inside.
  expect(AND, 0, "wi-fi | a | b c", "(+(~:wi-fi ~:a|b@1) +~:c)");
  expect(OR, 0, "+wi-fi +a b", "(+~:wi-fi@1 +~:a ~:b)");

  expect(OR, 0, "a b c", "~:a b c@1");
  expect(OR, 2, "a | b c", "~:a|b c@2");
  expect(OR, 9, "a b c", "~:a b c");
  expect(OR, 9, "wi-fi c", "~:wi-fi c@2");  // of two clauses
  expect(OR, 2, "+a b c", "(+~:a ~:b c@1)");
  expect(OR, 2, "\"a b\" c", "(body:\"a b\"~0 ~:c @2)");
  expect(OR, 1, "\"a b\" c d", "(body:\"a b\"~0 ~:c d@1 @1)");
  expect(OR, 3, "\"a b\" c d", "(body:\"a b\"~0 ~:c d @2)");
  expect(OR, 2, "\"a b\" c d", "(#((+~:c d@1 +(body:\"a b\"~0 @1)) ~:c d) body:\"a b\"~0 ~:c d@1 @1)");
  expect(OR, 2, "a b title:c", "(#((+~:a b@1 +(~:c @1)) ~:a b) ~:a b@1 ~:c @1)");

  // A word whose tokens overlap is looked up as it is.
  fields = {"spans"};
  expect(AND, 0, "a xb c", "(+spans:xb +~:a|c)");
  // Without a text field words are values.
  fields = {"status"};
  expect(AND, 0, "a b", "(+status:a +status:b)");
  fields = {"body"};
  expect(AND, 0, "status:a b", "(+status:a +~:b)");
}
