// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <map>
#include <tuple>
#include "test/TestIndex.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/query/FuzzyQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/QueryBuilder.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/query/AllQuery.h"

using namespace luxir;
using namespace luxir::test;

namespace {
struct RecordingVisitor : QueryVisitor {
  std::map<std::string, float> terms;
  std::vector<Occur> occurrences;
  std::vector<QueryKind> leaves;
  bool includeProhibited = false;
  void term(std::string_view field, std::string_view text, float boost) override {
    terms.emplace(std::string(field) + ":" + std::string(text), boost);
  }
  QueryVisitor* sub(Occur occur, const Query& parent) override {
    occurrences.push_back(occur);
    return includeProhibited ? this : QueryVisitor::sub(occur, parent);
  }
  void leaf(const Query& query) override { leaves.push_back(query.getKind()); }
};
struct PatternVisitor : RecordingVisitor {
  const TermPredicate* predicate = nullptr;
  std::string_view field;
  float boost = 0;
  void pattern(std::string_view field, const TermPredicate& predicate,
               float boost, const Query&) override {
    this->field = field;
    this->predicate = &predicate;
    this->boost = boost;
  }
};
class QueryVisitorTest : public LuxirTest {};
}

TEST_F(QueryVisitorTest, rawTreeTermsOccurrencesAndBoosts) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  field.add(0, "apple");
  field.add(1, "apply");
  field.add(2, "banana");
  ti.flush();
  field.startReading();
  Query::Context context(ti.pool, *ti.reader);
  TermQuery term("foo_w", "required", 2), filter("foo_w", "filter"), prohibited("foo_w", "no");
  BoostQuery boosted(&term, 3);
  std::string_view phraseTerms[] = {"one", "two"};
  int32_t positions[] = {0, 1};
  PhraseQuery phrase("foo_w", phraseTerms, positions);
  FuzzyQuery fuzzy("foo_w", "apple", 1, 0, 0, 2);
  PrefixQuery prefix("foo_w", "a");
  std::string_view fields[] = {"title", "body"};
  float weights[] = {3, 2};
  CombinedFieldQuery::Term entries[] = {{0, "x", 0.5f}, {1, "y", 1}};
  CombinedFieldQuery combined(fields, weights, entries);
  Query* must[] = {&boosted};
  Query* should[] = {&phrase, &fuzzy, &prefix, &combined};
  Query* filters[] = {&filter};
  Query* mustNot[] = {&prohibited};
  BooleanQuery root(must, should, mustNot, filters);
  RecordingVisitor visitor;
  root.visit(visitor, context, 2);
  EXPECT_EQ((std::map<std::string, float>{{"foo_w:required", 12}, {"foo_w:one", 2},
      {"foo_w:two", 2}, {"foo_w:apple", 4}, {"foo_w:apply", 3.2f},
      {"foo_w:filter", 1}, {"title:x", 3}, {"body:y", 4}}), visitor.terms);
  EXPECT_EQ((std::vector<QueryVisitor::Occur>{QueryVisitor::Occur::MUST,
      QueryVisitor::Occur::SHOULD, QueryVisitor::Occur::SHOULD,
      QueryVisitor::Occur::FILTER, QueryVisitor::Occur::MUST_NOT}), visitor.occurrences);
  EXPECT_EQ((std::vector<QueryKind>{prefix.getKind()}), visitor.leaves);
  RecordingVisitor all;
  all.includeProhibited = true;
  root.visit(all, context, 2);
  EXPECT_EQ(1, all.terms.at("foo_w:no"));
}

TEST_F(QueryVisitorTest, fuzzyInspectionSharesExpansionWithEveryWeight) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  field.add(0, "apple");
  field.add(1, "apply");
  ti.flush();
  field.startReading();
  for (bool visitFirst : {true, false}) {
    MultiTermBudget budget({.maxTermsExamined = 100});
    Query::Context context(ti.pool, *ti.reader, Query::Context::Limits(&budget));
    FuzzyQuery fuzzy("foo_w", "apple", 1, 0);
    RecordingVisitor visitor;
    if (visitFirst) fuzzy.visit(visitor, context);
    else fuzzy.createWeight(context, Query::NEED_SCORES);
    auto charge = budget.termsExamined();
    EXPECT_GT(charge, 0);
    fuzzy.visit(visitor, context);
    fuzzy.createWeight(context, Query::NEED_SCORES);
    fuzzy.createWeight(context, 0);
    EXPECT_EQ(charge, budget.termsExamined());
    EXPECT_EQ(2u, visitor.terms.size());
  }
}

TEST_F(QueryVisitorTest, caseVariantsFollowExecutionRepresentation) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  field.add(0, "Foo");
  field.add(1, "foo");
  ti.flush();
  field.startReading();
  auto schema = Schema::createDefaultSchema();
  QueryBuilder builder(ti.pool, *schema, CoerceContext{});
  auto* query = builder.createMatchQuery("foo_w", "Foo", QueryBuilder::Operator::OR, 0, 1, true);
  Query::Context context(ti.pool, *ti.reader);
  RecordingVisitor before;
  query->visit(before, context);
  EXPECT_EQ(1u, before.leaves.size());
  EXPECT_TRUE(before.terms.empty());
  PatternVisitor pattern;
  query->visit(pattern, context);
  ASSERT_NE(nullptr, pattern.predicate);
  EXPECT_TRUE(pattern.predicate->accepts("Foo"));
  EXPECT_TRUE(pattern.predicate->accepts("FOO"));
  EXPECT_FALSE(pattern.predicate->accepts("Food"));
  query->createWeight(context, 0);
  RecordingVisitor unscored;
  query->visit(unscored, context);
  EXPECT_EQ(before.leaves, unscored.leaves);
  query->createWeight(context, Query::NEED_SCORES);
  RecordingVisitor after;
  query->visit(after, context, 2);
  EXPECT_TRUE(after.leaves.empty());
  EXPECT_EQ((std::map<std::string, float>{{"foo_w:Foo", 2}, {"foo_w:foo", 1.8f}}), after.terms);
  PatternVisitor scored;
  query->visit(scored, context, 2);
  EXPECT_EQ(nullptr, scored.predicate);
  EXPECT_EQ(after.terms, scored.terms);
}

TEST_F(QueryVisitorTest, patternsTestIndexedTerms) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  field.add(0, "apple");
  ti.flush();
  field.startReading();
  auto schema = Schema::createDefaultSchema();
  QueryBuilder builder(ti.pool, *schema, CoerceContext{});
  Query::Context context(ti.pool, *ti.reader);
  for (const auto& [query, accepted, rejected] : {
      std::tuple<const Query*, std::string_view, std::string_view>{
          builder.createPrefixQuery("foo_w", "ap", 1), "apricot", "maple"},
      {builder.createPrefixQuery("foo_w", "AP", 1, true), "aPril", "maple"},
      {builder.createWildcardQuery("foo_w", "a?ple"), "apple", "amplex"},
      {builder.createRegexQuery("foo_w", "ap(p|r)[a-z]+"), "apricot", "aport"}}) {
    PatternVisitor visitor;
    query->visit(visitor, context, 2);
    ASSERT_NE(nullptr, visitor.predicate);
    EXPECT_EQ("foo_w", visitor.field);
    EXPECT_EQ(2, visitor.boost);
    EXPECT_TRUE(visitor.predicate->accepts(accepted)) << accepted;
    EXPECT_FALSE(visitor.predicate->accepts(rejected)) << rejected;
    RecordingVisitor fallback;
    query->visit(fallback, context);
    EXPECT_EQ((std::vector{query->getKind()}), fallback.leaves);
    EXPECT_TRUE(fallback.terms.empty());
  }
}

TEST_F(QueryVisitorTest, explicitSetAndEmptyQueries) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  field.add(0, "x");
  ti.flush();
  field.startReading();
  Query::Context context(ti.pool, *ti.reader);
  std::string_view terms[] = {"a", "b"};
  TermInSetQuery set("foo_w", terms);
  RecordingVisitor visitor;
  set.visit(visitor, context);
  AllQuery all;
  MatchNoDocsQuery none;
  all.visit(visitor, context);
  none.visit(visitor, context);
  EXPECT_EQ(2u, visitor.terms.size());
  EXPECT_TRUE(visitor.leaves.empty());
}

TEST_F(QueryVisitorTest, phraseKeepsItsTermsTogether) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  field.add(0, "two");
  field.add(1, "twice");
  ti.flush();
  field.startReading();
  Query::Context context(ti.pool, *ti.reader);
  struct PhraseVisitor : RecordingVisitor {
    std::vector<std::string> phrases;
    void phrase(std::string_view field, std::span<const std::span<const std::string_view>> slots,
                std::span<const int32_t> positions, int32_t slop, float) override {
      std::string out(field);
      for (size_t i = 0; i < slots.size(); i++) {
        out += " " + std::to_string(positions[i]) + ":";
        for (auto term : slots[i]) out += " " + std::string(term);
      }
      phrases.push_back(out + " ~" + std::to_string(slop));
    }
  };
  std::string_view phraseTerms[] = {"one", "two"};
  int32_t positions[] = {0, 1};
  PhraseQuery phrase("foo_w", phraseTerms, positions, 2);
  TermQuery term("foo_w", "one");
  auto schema = Schema::createDefaultSchema();
  QueryBuilder builder(ti.pool, *schema, CoerceContext{});
  auto* prefix = builder.createMatchPhrasePrefixQuery("foo_w", "one tw", 3);
  auto* lonePrefix = builder.createMatchPhrasePrefixQuery("foo_w", "tw");
  Query* should[] = {&phrase, prefix, lonePrefix, &term};
  BooleanQuery root({}, should, {}, {});
  PhraseVisitor visitor;
  root.visit(visitor, context, 1);
  EXPECT_EQ((std::vector<std::string>{"foo_w 0: one 1: two ~2",
      "foo_w 0: one 1: twice two ~3", "foo_w 0: twice two ~0"}), visitor.phrases);
  EXPECT_EQ((std::map<std::string, float>{{"foo_w:one", 1}}), visitor.terms);
  RecordingVisitor fallback;
  prefix->visit(fallback, context, 2);
  EXPECT_EQ((std::map<std::string, float>{{"foo_w:one", 2}, {"foo_w:twice", 2},
      {"foo_w:two", 2}}), fallback.terms);
}
