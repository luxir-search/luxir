// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/QueryBuilder.h"
#include "luxir/query/TermQuery.h"
#include "luxir/util/StrRef.h"

using namespace luxir;
using namespace luxir::test;

// Exercises query-time analysis for phrase queries (QueryBuilder), reached
// through the protobuf parser. The index side and the query side must run the
// same analyzer for an analyzed field, so an uppercase query has to match a
// case-folded index. body_un is unicode_word + nfkc_cf (case folding); body_w
// is whitespace, case- and accent-sensitive (no analysis changes the bytes).
class QueryAnalysisTest : public LuxirTest {
public:
  CollectionHelper helper;

  static std::vector<std::byte> bytes(std::string_view text) {
    return std::vector<std::byte>((const std::byte*)text.data(),
                                  (const std::byte*)text.data() + text.size());
  }

  QueryAnalysisTest() {
    helper.index(flatdoc("id", "d1", "body_un", "Welcome Thomas Anderson here",
                         "body_w", "Welcome Thomas Anderson here"), UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d2", "body_un", "Anderson met Thomas",
                         "body_w", "Anderson met Thomas"), UpdateMessage::COMMIT);
  }

  // Run a phrase-over-text query and return the total match count.
  int64_t phraseTextCount(std::string_view field, std::string_view text) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").phraseText(field, text).withStats();
    req->execute();
    return req->getMatchCount();
  }

  // Run a match query (default OR) and return the total match count.
  int64_t matchCount(std::string_view field, std::string_view value) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").matchQuery(field, value).withStats();
    req->execute();
    return req->getMatchCount();
  }

  // Run a match query with min_match set, return the total match count.
  int64_t matchMinMatchCount(std::string_view field, std::string_view value, int minMatch) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q").matchQuery(field, value);
    std::get<luxir::api::Match>(cur.rawQuery().kind).min_match = minMatch;
    cur.withStats();
    req->execute();
    return req->getMatchCount();
  }
};

TEST_F(QueryAnalysisTest, textPhraseAnalyzedAndCaseFolded) {
  // Uppercase query text against a case-folded field still matches.
  EXPECT_EQ(1, phraseTextCount("body_un", "Thomas Anderson"));
  EXPECT_EQ(1, phraseTextCount("body_un", "THOMAS ANDERSON"));
}

TEST_F(QueryAnalysisTest, defaultTextStemsAtIndexAndQueryTime) {
  helper.index(flatdoc("id", "stem", "body_t", "PONIES aided Italians CAF\xc3\x89S",
                       "raw_un", "PONIES aided Italians"), UpdateMessage::COMMIT);
  EXPECT_EQ(1, matchCount("body_t", "pony"));
  EXPECT_EQ(1, matchCount("body_t", "PONIES"));
  EXPECT_EQ(1, matchCount("body_t", "italy"));
  EXPECT_EQ(1, matchCount("body_t", "cafe"));
  EXPECT_EQ(1, phraseTextCount("body_t", "PONY AID ITALIAN"));
  EXPECT_EQ(0, phraseTextCount("body_t", "aid pony"));
  EXPECT_EQ(0, matchCount("raw_un", "pony"));
  EXPECT_EQ(1, matchCount("raw_un", "PONIES"));

  for (auto [prefix, count] : {std::pair{"PONY", 1}, {"PONIES", 0}}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").prefixQuery("body_t", prefix).withStats();
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(count, req->getMatchCount()); // prefixes fold without stemming
  }

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").phraseTerms("body_t", {"ponies", "aided"}).withStats();
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(0, req->getMatchCount()); // explicit terms stay verbatim
}

TEST_F(QueryAnalysisTest, defaultTextRemovesPossessivesBeforeStemming) {
  helper.index(flatdoc("id", "title", "title_t", "Winter's Tale American\xe2\x80\x99s",
                       "title_un", "Winter's Tale"), UpdateMessage::COMMIT);
  EXPECT_EQ(1, matchCount("title_t", "winter"));
  EXPECT_EQ(1, matchCount("title_t", "WINTER\xef\xbc\x87S"));
  EXPECT_EQ(1, phraseTextCount("title_t", "Winter Tale"));
  EXPECT_EQ(1, matchCount("title_t", "american")); // american -> america after stripping
  EXPECT_EQ(1, matchCount("title_t", "AMERICAN'S"));
  EXPECT_EQ(0, matchCount("title_un", "winter"));
}

TEST_F(QueryAnalysisTest, textPhraseOrderMatters) {
  // Reversed order is not an adjacent phrase in either doc.
  EXPECT_EQ(0, phraseTextCount("body_un", "Anderson Thomas"));
}

TEST_F(QueryAnalysisTest, singleTokenTextCollapsesToTermQuery) {
  // One analyzed token => TermQuery (PhraseQuery needs >= 2). Matches both docs.
  EXPECT_EQ(2, phraseTextCount("body_un", "ANDERSON"));
}

TEST_F(QueryAnalysisTest, emptyAnalysisMatchesNothing) {
  // Non-empty input that analyzes to zero tokens => MatchNoDocsQuery, no crash.
  EXPECT_EQ(0, phraseTextCount("body_un", "   "));
  EXPECT_EQ(0, phraseTextCount("body_un", " ... "));
}

TEST_F(QueryAnalysisTest, wordListAnalyzed) {
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").phraseQuery("body_un", {"THOMAS", "ANDERSON"}).withStats();
  req->execute();
  EXPECT_EQ(1, req->getMatchCount());
}

TEST_F(QueryAnalysisTest, wordListEntryFlattensToMultiplePositions) {
  // A single words[] entry that the analyzer splits into several tokens expands
  // to several phrase positions (flatten, like text). "Thomas Anderson" as one
  // entry -> [thomas, anderson].
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").phraseQuery("body_un", {"Thomas Anderson"}).withStats();
  req->execute();
  EXPECT_EQ(1, req->getMatchCount());
}

TEST_F(QueryAnalysisTest, wordListWithPositionsAdjustsForExpansion) {
  // words + positions: one position per word. "Thomas Anderson" is one word
  // entry that analyzes to two tokens, so it consumes an extra position and the
  // following word ("here", given position 1) is shifted to 2. The phrase then
  // matches d1's "... Thomas Anderson here" (relative deltas 0,1,2). Without
  // the shift, "here" would collide with "anderson" and never match.
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  auto& ph = cur.rawQuery().kind.emplace<luxir::api::PhraseQuery>();
  ph.field = "body_un";
  auto& mr = cur.mr();
  std::string_view* w = build::allocArray(ph.words, 2, mr);
  w[0] = build::arenaStr(mr, "Thomas Anderson");
  w[1] = build::arenaStr(mr, "here");
  std::int32_t* pos = build::allocArray(ph.positions, 2, mr);
  pos[0] = 0;
  pos[1] = 1;
  cur.withStats();
  req->execute();
  EXPECT_EQ(1, req->getMatchCount());
}

TEST_F(QueryAnalysisTest, preAnalyzedTermsUsedVerbatim) {
  // terms[] are already analyzed: they must match the index bytes exactly.
  {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").phraseTerms("body_un", {"thomas", "anderson"}).withStats();
    req->execute();
    EXPECT_EQ(1, req->getMatchCount());  // already folded -> matches
  }
  {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").phraseTerms("body_un", {"Thomas", "Anderson"}).withStats();
    req->execute();
    EXPECT_EQ(0, req->getMatchCount());  // NOT analyzed; uppercase misses folded index
  }
}

TEST_F(QueryAnalysisTest, preAnalyzedTermsBinUsedVerbatim) {
  // terms_bin is the binary equivalent of terms: already analyzed, verbatim.
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  auto& ph = cur.rawQuery().kind.emplace<luxir::api::PhraseQuery>();
  ph.field = "body_un";
  auto& mr = cur.mr();
  auto* tb = build::allocArray(ph.terms_bin, 2, mr);
  tb[0] = build::arenaBytes(mr, bytes("thomas"));
  tb[1] = build::arenaBytes(mr, bytes("anderson"));
  cur.withStats();
  req->execute();
  EXPECT_EQ(1, req->getMatchCount());
}

TEST_F(QueryAnalysisTest, multiplePhraseInputsRejected) {
  // Only one of text / words / terms / terms_bin may be set.
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  auto& ph = cur.rawQuery().kind.emplace<luxir::api::PhraseQuery>();
  ph.field = "body_un";
  ph.text = "Thomas Anderson";
  auto& mr = cur.mr();
  std::string_view* w = build::allocArray(ph.words, 1, mr);
  w[0] = build::arenaStr(mr, "here");
  cur.withStats();
  req->execute();
  ASSERT_FALSE(req->responses.empty());
  EXPECT_TRUE(hasError(req->responses[0]->proto));
}

TEST_F(QueryAnalysisTest, positionsWithoutTermsRejected) {
  // positions with no phrase input is a malformed request.
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  auto& ph = cur.rawQuery().kind.emplace<luxir::api::PhraseQuery>();
  ph.field = "body_un";
  auto& mr = cur.mr();
  std::int32_t* pos = build::allocArray(ph.positions, 2, mr);
  pos[0] = 0;
  pos[1] = 1;
  cur.withStats();
  req->execute();
  ASSERT_FALSE(req->responses.empty());
  EXPECT_TRUE(hasError(req->responses[0]->proto));
}

TEST_F(QueryAnalysisTest, caseSensitiveFieldRespectsCase) {
  // body_w is whitespace-only, case-sensitive: query analysis leaves bytes alone.
  EXPECT_EQ(1, phraseTextCount("body_w", "Thomas Anderson"));   // exact case matches
  EXPECT_EQ(0, phraseTextCount("body_w", "thomas anderson"));   // wrong case misses
}

TEST_F(QueryAnalysisTest, structuredSlopPassesThrough) {
  helper.index(flatdoc("id", "d3", "body_un", "Anderson Thomas"), UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  auto& phrase = cur.rawQuery().kind.emplace<api::PhraseQuery>();
  phrase.field = "body_un";
  phrase.text = "Thomas Anderson";
  phrase.slop = 2;
  cur.withStats();
  req->execute();
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(2, req->getMatchCount());
}

TEST_F(QueryAnalysisTest, structuredNegativeSlopRejected) {
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  auto& phrase = cur.rawQuery().kind.emplace<api::PhraseQuery>();
  phrase.field = "body_un";
  phrase.text = "Thomas Anderson";
  phrase.slop = -1;
  cur.withStats();
  req->execute();
  EXPECT_FALSE(req->ok());
  EXPECT_NE(req->errorMsg().find("slop must be nonnegative"), std::string::npos);
}

TEST_F(QueryAnalysisTest, paragraphScalePhraseMatchesAcrossInputForms) {
  constexpr std::string_view sentence =
      "the search engine reads each document and records useful terms while "
      "the query planner reorders repeated words so every matching passage "
      "returns the same ranked result without changing its meaning";
  std::string paragraph;
  for (int32_t i = 0; i < 14; i++) {
    if (!paragraph.empty()) paragraph.push_back(' ');
    paragraph.append(sentence);
  }

  std::vector<std::string_view> words;
  for (size_t begin = 0; begin < paragraph.size();) {
    size_t end = paragraph.find(' ', begin);
    if (end == std::string::npos) end = paragraph.size();
    words.emplace_back(paragraph.data() + begin, end - begin);
    begin = end + 1;
  }
  ASSERT_GT(words.size(), 256u);

  helper.index(flatdoc("id", "long", "body_w", paragraph),
               UpdateMessage::COMMIT);

  {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q")
        .phraseText("body_w", paragraph).withStats();
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(1, req->getMatchCount());
  }

  for (bool analyzedWords : {true, false}) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    auto& phrase = cur.rawQuery().kind.emplace<api::PhraseQuery>();
    phrase.field = "body_w";
    auto& input = analyzedWords ? phrase.words : phrase.terms;
    auto* values = api::build::allocArray(input, words.size(), cur.mr());
    for (size_t i = 0; i < words.size(); i++) values[i] = words[i];
    cur.withStats();
    req->execute();
    ASSERT_TRUE(req->ok())
        << (analyzedWords ? "words: " : "terms: ") << req->errorMsg();
    EXPECT_EQ(1, req->getMatchCount())
        << (analyzedWords ? "words" : "terms");
  }
}

TEST(QueryBuilderPhraseCanonicalization, validatesAndNormalizesSlots) {
  MemPool pool;
  auto schema = Schema::createDefaultSchema();
  schema->fieldTypeMap["no_positions"] = std::make_shared<TextFieldType>(
      "no_positions", FieldType::INDEX_DOCS_FREQS);
  QueryBuilder builder(pool, *schema, CoerceContext{});

  std::vector<std::string_view> terms = {"a", "a", "b"};
  std::vector<int32_t> positions = {
      std::numeric_limits<int32_t>::max() - 1,
      std::numeric_limits<int32_t>::max() - 1,
      std::numeric_limits<int32_t>::max()};
  auto* query = dynamic_cast<PhraseQuery*>(
      builder.createPhraseFromTerms("body_w", terms, positions, 7));
  ASSERT_NE(query, nullptr);
  ASSERT_EQ(2u, query->getTerms().size());
  EXPECT_EQ("a", query->getTerms()[0]);
  EXPECT_EQ("b", query->getTerms()[1]);
  EXPECT_EQ((std::vector<int32_t>{0, 1}),
            std::vector<int32_t>(query->getPositions().begin(), query->getPositions().end()));
  EXPECT_EQ(7, query->getSlop());

  std::vector<std::string_view> sameOffsetTerms = {"a", "b"};
  std::vector<int32_t> sameOffsetPositions = {10, 10};
  auto* sameOffset = dynamic_cast<PhraseQuery*>(
      builder.createPhraseFromTerms("body_w", sameOffsetTerms, sameOffsetPositions, 1));
  ASSERT_NE(sameOffset, nullptr);
  EXPECT_EQ((std::vector<int32_t>{0, 0}),
            std::vector<int32_t>(sameOffset->getPositions().begin(),
                                 sameOffset->getPositions().end()));

  std::vector<int32_t> holePositions = {5, 9};
  auto* hole = dynamic_cast<PhraseQuery*>(
      builder.createPhraseFromTerms("body_w", sameOffsetTerms, holePositions, 1));
  ASSERT_NE(hole, nullptr);
  EXPECT_EQ((std::vector<int32_t>{0, 4}),
            std::vector<int32_t>(hole->getPositions().begin(), hole->getPositions().end()));

  std::vector<std::string_view> one = {"a", "a"};
  std::vector<int32_t> same = {5, 5};
  EXPECT_NE(nullptr, dynamic_cast<TermQuery*>(
      builder.createPhraseFromTerms("body_w", one, same, 99)));

  std::vector<std::string_view> ab = {"a", "b"};
  std::vector<int32_t> negative = {-1, 0};
  std::vector<int32_t> decreasing = {2, 1};
  EXPECT_THROW(builder.createPhraseFromTerms("body_w", ab, negative, 0), std::runtime_error);
  EXPECT_THROW(builder.createPhraseFromTerms("body_w", ab, decreasing, 0), std::runtime_error);
  EXPECT_THROW(builder.createPhraseFromTerms("body_w", ab, {}, -1), std::runtime_error);
  EXPECT_THROW(builder.createPhraseFromTerms("no_positions", ab, {}, 0), std::runtime_error);
}

TEST(QueryBuilderPhraseCanonicalization, rejectsNormalizedOverflow) {
  MemPool pool;
  auto schema = Schema::createDefaultSchema();
  QueryBuilder builder(pool, *schema, CoerceContext{});

  std::vector<std::string_view> values = {"a b", "c"};
  std::vector<int32_t> positions = {0, std::numeric_limits<int32_t>::max()};
  EXPECT_THROW(builder.createPhraseQuery("body_w", values, positions, 1),
               std::runtime_error);

  std::vector<std::string_view> dropped = {"...", "Thomas", "Anderson"};
  std::vector<int32_t> droppedPositions = {0, 1, 2};
  auto* query = dynamic_cast<PhraseQuery*>(
      builder.createPhraseQuery("body_un", dropped, droppedPositions, 3));
  ASSERT_NE(query, nullptr);
  EXPECT_EQ((std::vector<int32_t>{0, 1}),
            std::vector<int32_t>(query->getPositions().begin(), query->getPositions().end()));

  std::string_view single = "Thomas";
  EXPECT_NE(nullptr, dynamic_cast<TermQuery*>(builder.createPhraseQuery(
      "body_un", std::span<const std::string_view>(&single, 1), {}, 50)));
}

// --- max term length (indexed terms fit PackedTerm::MAX_LEN) -----------------

TEST_F(QueryAnalysisTest, oversizedTextTokenHashesConsistently) {
  std::string longTok(PackedTerm::MAX_LEN + 17, 'x');
  helper.index(flatdoc("id", "d3", "body_w", "before " + longTok + " after"), UpdateMessage::COMMIT);
  // Index and query time hash identically; the unhashed prefix is a different term.
  EXPECT_EQ(1, matchCount("body_w", longTok));
  EXPECT_EQ(0, matchCount("body_w", longTok.substr(0, PackedTerm::MAX_LEN)));
  EXPECT_EQ(0, matchCount("body_w", longTok.substr(PackedTerm::MAX_LEN)));  // the cut tail is not a term
  // Hashing keeps one token per token: phrase positions stay adjacent.
  EXPECT_EQ(1, phraseTextCount("body_w", "before " + longTok + " after"));
}

TEST_F(QueryAnalysisTest, oversizedStringValuesHaveDistinctHashes) {
  std::string prefix(PackedTerm::MAX_LEN, 'y');
  ASSERT_TRUE(helper.index(flatdoc("id", "d3", "tag_s", prefix + "first"), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "d4", "tag_s", prefix + "second"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(1, matchCount("tag_s", prefix + "first"));
  EXPECT_EQ(1, matchCount("tag_s", prefix + "second"));
  EXPECT_EQ(0, matchCount("tag_s", prefix));
  EXPECT_EQ(0, matchCount("tag_s", prefix + "anything"));
  EXPECT_EQ(0, matchCount("tag_s", prefix.substr(1)));
}

TEST_F(QueryAnalysisTest, oversizedIdHashesConsistently) {
  std::string longId(PackedTerm::MAX_LEN + 9, 'i');
  helper.index(flatdoc("id", longId, "body_w", "first"), UpdateMessage::NO_COMMIT, true /*overwrite*/);
  helper.index(flatdoc("id", longId, "body_w", "second"), UpdateMessage::COMMIT, true /*overwrite*/);
  // The same oversized id overwrites, it does not duplicate.
  EXPECT_EQ(0, matchCount("body_w", "first"));
  EXPECT_EQ(1, matchCount("body_w", "second"));
  // Delete-by-id hashes the same way and finds the doc.
  helper.deleteById(longId, UpdateMessage::COMMIT);
  EXPECT_EQ(0, matchCount("body_w", "second"));
}

// --- match (parseMatch) query-time analysis -----------------------------------

TEST_F(QueryAnalysisTest, matchSingleTermCaseFolded) {
  // Uppercase match query against a case-folded field matches (the parity fix);
  // one analyzed term collapses to a TermQuery. d1 and d2 both contain anderson.
  EXPECT_EQ(2, matchCount("body_un", "ANDERSON"));
}

TEST_F(QueryAnalysisTest, matchMultiTermDefaultsToOr) {
  // "Thomas here" -> [thomas, here]; default operator OR. d1 has both, d2 has
  // thomas only -> both match.
  EXPECT_EQ(2, matchCount("body_un", "Thomas here"));
}

TEST_F(QueryAnalysisTest, matchAndRequiresAllTerms) {
  // Same terms with operator AND: only d1 contains both thomas and here.
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("body_un", "Thomas here",
                                     luxir::api::Match_::Operator::AND).withStats();
  req->execute();
  EXPECT_EQ(1, req->getMatchCount());
}

TEST_F(QueryAnalysisTest, matchEmptyAnalyzesToNothing) {
  // Non-empty input that analyzes to zero tokens -> MatchNoDocsQuery.
  EXPECT_EQ(0, matchCount("body_un", " ... "));
}

TEST_F(QueryAnalysisTest, matchOnNonTextFieldIsVerbatim) {
  // ID / STRING fields are matched verbatim (no analysis), so case matters.
  EXPECT_EQ(1, matchCount("id", "d1"));
  EXPECT_EQ(0, matchCount("id", "D1"));
}

TEST_F(QueryAnalysisTest, matchMinShouldMatch) {
  // d1: "welcome thomas anderson here"; d2: "anderson met thomas".
  // "welcome here met" -> d1 has {welcome,here}=2, d2 has {met}=1.
  EXPECT_EQ(2, matchCount("body_un", "welcome here met"));             // OR baseline
  EXPECT_EQ(1, matchMinMatchCount("body_un", "welcome here met", 2));  // >=2 -> only d1
  EXPECT_EQ(0, matchMinMatchCount("body_un", "welcome here met", 3));  // all three -> none
  EXPECT_EQ(0, matchMinMatchCount("body_un", "welcome here met", 10)); // clamped to 3 -> none
}

TEST_F(QueryAnalysisTest, matchMinShouldMatchMissingTermLowersCeiling) {
  // "zzz" exists nowhere, so only 2 of the 3 terms can ever match.
  EXPECT_EQ(2, matchMinMatchCount("body_un", "thomas anderson zzz", 2));  // both real terms present
  EXPECT_EQ(0, matchMinMatchCount("body_un", "thomas anderson zzz", 3));  // can't reach 3 -> none
}

TEST_F(QueryAnalysisTest, booleanMinMatchOptionalClauses) {
  // The same min-should-match scorer, reached through parseBoolean.
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  auto& mr = cur.mr();
  cur.rawQuery() = qb::boolean(mr, /*required=*/{},
      /*optional=*/{qb::match(mr, "body_un", "welcome"),
                    qb::match(mr, "body_un", "here"),
                    qb::match(mr, "body_un", "met")},
      /*prohibited=*/{}, /*filter=*/{}, /*minMatch=*/2);
  cur.withStats();
  req->execute();
  EXPECT_EQ(1, req->getMatchCount());  // only d1 has >= 2 of welcome/here/met
}

TEST_F(QueryAnalysisTest, booleanMinMatchComposesWithRequired) {
  // min_match >= 1 makes the optional group a constraint alongside required
  // clauses; unset means the optionals only rank.
  auto run = [&](int minMatch) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    auto& mr = cur.mr();
    cur.rawQuery() = qb::boolean(mr, /*required=*/{qb::match(mr, "body_un", "anderson")},
        /*optional=*/{qb::match(mr, "body_un", "thomas"), qb::match(mr, "body_un", "welcome")},
        /*prohibited=*/{}, /*filter=*/{}, minMatch);
    cur.withStats();
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->getMatchCount();
  };
  EXPECT_EQ(2, run(0));  // both docs have anderson; optionals rank only
  EXPECT_EQ(2, run(1));  // both also have thomas
  EXPECT_EQ(1, run(2));  // only d1 has thomas AND welcome
}

TEST_F(QueryAnalysisTest, matchMinShouldMatchManyTerms) {
  // Terms with distinct doc frequencies (a:4, b:3, c:2, d:1) exercise the
  // cost-ordered lead/tail split across several thresholds.
  helper.clear();
  helper.index(flatdoc("id", "d1", "body_un", "a b c d"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "d2", "body_un", "a b c"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "d3", "body_un", "a b"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "d4", "body_un", "a"), UpdateMessage::COMMIT);

  EXPECT_EQ(4, matchMinMatchCount("body_un", "a b c d", 1));  // OR -> all have 'a'
  EXPECT_EQ(3, matchMinMatchCount("body_un", "a b c d", 2));  // d1,d2,d3
  EXPECT_EQ(2, matchMinMatchCount("body_un", "a b c d", 3));  // d1,d2
  EXPECT_EQ(1, matchMinMatchCount("body_un", "a b c d", 4));  // d1 (conjunction)
}

TEST_F(QueryAnalysisTest, matchMinShouldMatchScoreIncludesAllMatches) {
  // A doc that matches all three terms must score identically under OR and
  // under min_match=2: the scorer stops iterating at minMatch but score() has
  // to complete the tail so the BM25 sum covers every matching term.
  helper.clear();
  helper.index(flatdoc("id", "x", "body_un", "alpha beta gamma"), UpdateMessage::COMMIT);

  auto score = [&](int minMatch) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q").matchQuery("body_un", "alpha beta gamma");
    if (minMatch > 0) std::get<luxir::api::Match>(cur.rawQuery().kind).min_match = minMatch;
    cur.withStats();
    req->execute();
    EXPECT_EQ(1, req->getMatchCount());
    const auto* dl = req->docList("q");
    const auto& scores = std::get<luxir::api::ColFloat>(dl->columns.at("_score_").kind).v;
    float s = scores[0];
    return s;
  };

  EXPECT_FLOAT_EQ(score(0), score(2));  // OR vs min-should-match, same matched set
}

// Set the query-named analyzer on whichever arm the cursor built.
static void setAnalyzer(OpCursor& cur, std::string_view analyzer) {
  std::visit([&](auto& arm) {
    if constexpr (requires { arm.analyzer; }) arm.analyzer = analyzer;
  }, cur.rawQuery().kind);
}

// A query-named analyzer replaces the field's for match, phrase, and
// simple_query text. body_un folds case, so THOMAS matches by default.
TEST_F(QueryAnalysisTest, queryAnalyzerOverridesFieldAnalyzer) {
  auto count = [&](auto build, std::string_view analyzer) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = build(req->collection("main").topDocs("q"));
    setAnalyzer(cur, analyzer);
    cur.withStats();
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->getMatchCount();
  };
  auto match = [](OpCursor& c) -> OpCursor& { return c.matchQuery("body_un", "THOMAS"); };
  auto phrase = [](OpCursor& c) -> OpCursor& { return c.phraseText("body_un", "THOMAS ANDERSON"); };
  auto simple = [](OpCursor& c) -> OpCursor& { return c.simpleQuery("THOMAS", {"body_un"}); };
  for (std::string_view analyzer : {"", "standard"}) {
    EXPECT_EQ(2, count(match, analyzer)) << analyzer;
    EXPECT_EQ(1, count(phrase, analyzer)) << analyzer;
    EXPECT_EQ(2, count(simple, analyzer)) << analyzer;
  }
  for (std::string_view analyzer : {"whitespace", "keyword"}) {
    EXPECT_EQ(0, count(match, analyzer)) << analyzer;
    EXPECT_EQ(0, count(phrase, analyzer)) << analyzer;
    EXPECT_EQ(0, count(simple, analyzer)) << analyzer;
  }
  // keyword keeps the whole value as one term
  auto exact = [](OpCursor& c) -> OpCursor& { return c.matchQuery("body_w", "Thomas"); };
  EXPECT_EQ(2, count(exact, "keyword"));
  auto twoWords = [](OpCursor& c) -> OpCursor& { return c.matchQuery("body_w", "Thomas met"); };
  EXPECT_EQ(2, count(twoWords, ""));
  EXPECT_EQ(0, count(twoWords, "keyword"));

  auto expr = [&](std::string_view q) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").exprQuery(q).withStats();
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->getMatchCount();
  };
  EXPECT_EQ(2, expr("match(THOMAS, field=body_un)"));
  EXPECT_EQ(0, expr("match(THOMAS, field=body_un, analyzer=whitespace)"));
  EXPECT_EQ(0, expr("phrase(THOMAS ANDERSON, field=body_un, analyzer=whitespace)"));

  ASSERT_TRUE(helper.index(flatdoc("id", "stem", "body_w", "pony aid"), UpdateMessage::COMMIT).success);
  auto stemMatch = [](OpCursor& c) -> OpCursor& { return c.matchQuery("body_w", "PONIES"); };
  auto stemPhrase = [](OpCursor& c) -> OpCursor& { return c.phraseText("body_w", "PONIES AIDED"); };
  auto stemSimple = [](OpCursor& c) -> OpCursor& {
    return c.simpleQuery(R"(+id:stem +PONIES +"PONIES AIDED")", {"body_w"});
  };
  EXPECT_EQ(1, count(stemMatch, "english"));
  EXPECT_EQ(1, count(stemPhrase, "english"));
  EXPECT_EQ(1, count(stemSimple, "english"));
  EXPECT_EQ(0, count(stemSimple, "standard"));
  EXPECT_EQ(1, expr("match(PONIES, field=body_w, analyzer=english)"));
  EXPECT_EQ(1, expr("phrase(PONIES AIDED, field=body_w, analyzer=english)"));
}

TEST_F(QueryAnalysisTest, caseInsensitiveExpandsOverrideTokens) {
  ASSERT_TRUE(helper.index(flatdoc("id", "stem", "body_t", "Ponies CAF\u00c9",
                                  "body_un", "Ponies"), UpdateMessage::COMMIT).success);
  auto count = [&](std::string_view field, bool caseInsensitive, std::string_view value = "PONIES") {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q").matchQuery(field, value).withStats();
    auto& match = std::get<api::Match>(cur.rawQuery().kind);
    match.analyzer = "whitespace";
    match.case_insensitive = caseInsensitive;
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->getMatchCount();
  };
  EXPECT_EQ(0, count("body_un", false));
  EXPECT_EQ(1, count("body_un", true));
  EXPECT_EQ(0, count("body_t", true));  // simple case expansion cannot bridge stemming
  EXPECT_EQ(0, count("body_t", true, "CAF\u00c9"));  // nor the field's accent folding
}

TEST_F(QueryAnalysisTest, queryAnalyzerErrors) {
  auto error = [&](auto build, std::string_view analyzer, std::string_view code) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = build(req->collection("main").topDocs("q"));
    setAnalyzer(cur, analyzer);
    req->execute();
    EXPECT_FALSE(req->ok());
    EXPECT_EQ(ErrorKind::INVALID_REQUEST, req->errorKind()) << req->errorMsg();
    EXPECT_EQ(code, req->errorCode()) << req->errorMsg();
    if (code == "unknown_analyzer") {
      EXPECT_NE(std::string::npos, req->errorMsg().find("valid analyzers: ")) << req->errorMsg();
    }
  };
  auto match = [](OpCursor& c) -> OpCursor& { return c.matchQuery("body_un", "x"); };
  for (std::string_view name : {"nope", "body_un", "_wl"}) error(match, name, "unknown_analyzer");
  auto phrase = [](OpCursor& c) -> OpCursor& { return c.phraseText("body_un", "x y"); };
  error(phrase, "body_un", "unknown_analyzer");
  auto expr = [](OpCursor& c) -> OpCursor& { return c.exprQuery("match(x, field=body_un, analyzer=_wl)"); };
  error(expr, "", "unknown_analyzer");
  auto onId = [](OpCursor& c) -> OpCursor& { return c.matchQuery("id", "d1"); };
  error(onId, "standard", "invalid_analyzer");
  auto terms = [](OpCursor& c) -> OpCursor& { return c.phraseTerms("body_un", {"a", "b"}); };
  error(terms, "standard", "invalid_analyzer");
  // validated even when no clause is analyzed
  auto simple = [](OpCursor& c) -> OpCursor& { return c.simpleQuery("d1", {"id"}); };
  error(simple, "nope", "unknown_analyzer");
}
