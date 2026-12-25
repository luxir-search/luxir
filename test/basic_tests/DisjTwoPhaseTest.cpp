// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/query/BooleanWeight.h"
#include "luxir/query/MinScoreQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/query/TermQuery.h"
#include "luxir/reader/SkipStats.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace api = luxir::api;

namespace {

struct DisjTwoPhaseGuard {
  bool saved = BooleanQuery::DisjunctionScorer::disableDisjTwoPhaseForTests;

  explicit DisjTwoPhaseGuard(bool disabled) {
    BooleanQuery::DisjunctionScorer::disableDisjTwoPhaseForTests = disabled;
  }

  ~DisjTwoPhaseGuard() {
    BooleanQuery::DisjunctionScorer::disableDisjTwoPhaseForTests = saved;
  }
};

struct TwoWayDisjGuard {
  bool saved = BooleanQuery::DisjunctionScorer::disableTwoWayForTests;

  explicit TwoWayDisjGuard(bool disabled) {
    BooleanQuery::DisjunctionScorer::disableTwoWayForTests = disabled;
  }

  ~TwoWayDisjGuard() {
    BooleanQuery::DisjunctionScorer::disableTwoWayForTests = saved;
  }
};

struct SkipStatsGuard {
  bool saved = SkipStats::enabled;

  SkipStatsGuard() {
    SkipStats::enabled = true;
    SkipStats::reset();
  }

  ~SkipStatsGuard() {
    SkipStats::enabled = saved;
    SkipStats::reset();
  }
};

struct WholeMembershipPlanGuard {
  bool saved = QueryPrep::disableWholeMembershipPlanForTests;

  WholeMembershipPlanGuard() {
    QueryPrep::disableWholeMembershipPlanForTests = true;
  }

  ~WholeMembershipPlanGuard() {
    QueryPrep::disableWholeMembershipPlanForTests = saved;
  }
};

} // namespace

class DisjTwoPhaseTest : public LuxirTest {
public:
  enum class Iteration {
    NEXT,
    ADVANCE,
    MIXED,
  };

  struct DirectRun {
    std::map<int32_t, float> scores;
    int64_t phraseVerifies = 0;
  };

  struct RequestRun {
    int64_t count = 0;
    std::set<std::string> ids;
    std::map<std::string, float> scores;
    int64_t phraseVerifies = 0;
  };

  CollectionHelper helper;

  static std::set<int32_t> docsOf(const DirectRun& run) {
    std::set<int32_t> docs;
    for (const auto& [doc, score] : run.scores) {
      unused(score);
      docs.insert(doc);
    }
    return docs;
  }

  static RequestRun readRequestRun(LocalReq& req) {
    RequestRun run;
    run.count = req.getMatchCount();
    const api::DocList* docs = req.docList();
    if (docs == nullptr) {
      ADD_FAILURE() << "missing doc list";
      return run;
    }
    const api::Column* ids = docs->columns.find("id");
    const api::Column* scores = docs->columns.find("_score_");
    if (ids == nullptr || scores == nullptr) {
      ADD_FAILURE() << "missing id or score column";
      return run;
    }
    const auto& idValues = std::get<api::ColStr>(ids->kind).v;
    const auto& scoreValues = std::get<api::ColFloat>(scores->kind).v;
    EXPECT_EQ(idValues.size(), scoreValues.size());
    for (size_t i = 0; i < std::min(idValues.size(), scoreValues.size()); i++) {
      std::string id(idValues[i]);
      run.ids.insert(id);
      run.scores.emplace(std::move(id), scoreValues[i]);
    }
    run.phraseVerifies = SkipStats::phraseVerifies;
    return run;
  }

  DirectRun runStandalone(bool disabled, Iteration iteration = Iteration::NEXT) {
    DisjTwoPhaseGuard disjGuard(disabled);
    SkipStatsGuard statsGuard;
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    MemPool pool;
    Query::Context context(pool, *reader);
    std::string_view phraseTerms[] = {"sa", "sb"};
    int32_t phrasePositions[] = {0, 1};
    PhraseQuery phrase("body_w", phraseTerms, phrasePositions);
    TermQuery term("body_w", "st");
    auto& segment = context.topReader.segments()[0];
    Query::Scorer* members[] = {
      phrase.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment),
      term.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment)};
    if (members[0] == nullptr || members[1] == nullptr) {
      ADD_FAILURE() << "missing standalone member scorer";
      return {};
    }
    uint8_t memberTwoPhase[] = {1, 0};
    auto* scorer = pool.make<BooleanQuery::DisjunctionScorer>(
        pool, members, memberTwoPhase, !disabled);
    EXPECT_EQ(!BooleanQuery::DisjunctionScorer::disableTwoWayForTests,
              scorer->usesTwoWayMergeForTests());

    DirectRun run;
    if (iteration == Iteration::ADVANCE) {
      constexpr std::array<int32_t, 5> targets = {0, 1, 2, 4, 15};
      for (int32_t target : targets) {
        int32_t doc = scorer->advance(target);
        if (doc == PostingsReader::END) {
          break;
        }
        run.scores.emplace(doc, scorer->score());
      }
    } else if (iteration == Iteration::MIXED) {
      int32_t doc = scorer->next();
      run.scores.emplace(doc, scorer->score());
      doc = scorer->advance(2);
      run.scores.emplace(doc, scorer->score());
      doc = scorer->next();
      run.scores.emplace(doc, scorer->score());
      EXPECT_EQ(PostingsReader::END, scorer->advance(15));
    } else {
      for (int32_t doc = scorer->next(); doc != PostingsReader::END;
           doc = scorer->next()) {
        run.scores.emplace(doc, scorer->score());
      }
    }
    run.phraseVerifies = SkipStats::phraseVerifies;
    return run;
  }

  DirectRun runConjunction(bool disabled) {
    DisjTwoPhaseGuard disjGuard(disabled);
    SkipStatsGuard statsGuard;
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    MemPool pool;
    Query::Context context(pool, *reader);
    std::string_view firstTerms[] = {"ca", "cb"};
    std::string_view secondTerms[] = {"cc", "cd"};
    int32_t positions[] = {0, 1};
    PhraseQuery first("body_w", firstTerms, positions);
    PhraseQuery second("body_w", secondTerms, positions);
    TermQuery required("body_w", "ce");
    auto& segment = context.topReader.segments()[0];
    Query::Scorer* groupMembers[] = {
      first.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment),
      second.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment)};
    auto* requiredScorer =
      required.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment);
    if (groupMembers[0] == nullptr || groupMembers[1] == nullptr
        || requiredScorer == nullptr) {
      ADD_FAILURE() << "missing conjunction member scorer";
      return {};
    }
    uint8_t groupMemberTwoPhase[] = {1, 1};
    auto* group = pool.make<BooleanQuery::DisjunctionScorer>(
        pool, groupMembers, groupMemberTwoPhase, !disabled);
    Query::Scorer* all[] = {group, requiredScorer};
    int64_t costs[] = {5, 4};
    uint8_t allTwoPhase[] = {(uint8_t)!disabled, 0};
    Query::Scorer* scoring[] = {group, requiredScorer};
    auto* scorer = pool.make<BooleanQuery::ConjunctionScorer>(
      pool, all, costs, allTwoPhase, scoring, true, true);

    DirectRun run;
    for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
      run.scores.emplace(doc, scorer->score());
    }
    run.phraseVerifies = SkipStats::phraseVerifies;
    return run;
  }

  RequestRun runScoredConjunction(bool disabled) {
    DisjTwoPhaseGuard disjGuard(disabled);
    WholeMembershipPlanGuard wholeGuard;
    SkipStatsGuard statsGuard;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& cur = req->topDocs("q");
    cur.countLimit().getScores().limit(32).batchSize(33).fields({"id"});
    api::Query group = qb::boolean(
      cur.mr(), {},
      {qb::boost(cur.mr(),
                 qb::phraseWords(cur.mr(), "body_w", {"ca", "cb"}),
                 0x1p24f),
       qb::phraseWords(cur.mr(), "body_w", {"cc", "cd"}),
       qb::match(cur.mr(), "body_w", "ct")});
    cur.rawQuery() = qb::boolean(
      cur.mr(), {group, qb::match(cur.mr(), "body_w", "ce")});
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return readRequestRun(*req);
  }

  RequestRun runLegacyMaxScoreConjunction() {
    SkipStatsGuard statsGuard;
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    MemPool pool;
    Query::Context context(pool, *reader);
    std::string_view firstTerms[] = {"ca", "cb"};
    std::string_view secondTerms[] = {"cc", "cd"};
    int32_t positions[] = {0, 1};
    PhraseQuery first("body_w", firstTerms, positions);
    PhraseQuery second("body_w", secondTerms, positions);
    TermQuery term("body_w", "ct");
    TermQuery required("body_w", "ce");
    auto& segment = context.topReader.segments()[0];
    Query::Scorer* groupMembers[] = {
      first.createWeight(context, Query::NEED_SCORES, 0x1p24f)->createScorer(pool, segment),
      second.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment),
      term.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment)};
    auto* requiredScorer =
      required.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment);
    if (groupMembers[0] == nullptr || groupMembers[1] == nullptr
        || groupMembers[2] == nullptr
        || requiredScorer == nullptr) {
      ADD_FAILURE() << "missing legacy conjunction member scorer";
      return {};
    }
    auto* group = pool.make<BooleanQuery::MaxScoreDisjunctionScorer>(
      pool, groupMembers, segment.maxDoc());
    Query::Scorer* all[] = {group, requiredScorer};
    int64_t costs[] = {5, 4};
    uint8_t allTwoPhase[] = {0, 0};
    Query::Scorer* scoring[] = {group, requiredScorer};
    auto* scorer = pool.make<BooleanQuery::ConjunctionScorer>(
      pool, all, costs, allTwoPhase, scoring, true, true);

    RequestRun run;
    for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
      EXPECT_GE(doc, 5);
      EXPECT_LE(doc, 9);
      std::string id = "c" + std::to_string(doc - 5);
      run.ids.insert(id);
      run.scores.emplace(std::move(id), scorer->score());
      run.count++;
    }
    run.phraseVerifies = SkipStats::phraseVerifies;
    return run;
  }

  void assertScoredRouting(bool disabled) {
    DisjTwoPhaseGuard disjGuard(disabled);
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    MemPool pool;
    Query::Context context(pool, *reader);
    std::string_view firstTerms[] = {"ca", "cb"};
    std::string_view secondTerms[] = {"cc", "cd"};
    int32_t positions[] = {0, 1};
    PhraseQuery first("body_w", firstTerms, positions);
    PhraseQuery second("body_w", secondTerms, positions);
    Query* optional[] = {&first, &second};
    BooleanQuery group({}, optional, {}, {});
    auto& segment = context.topReader.segments()[0];

    auto* standaloneWeight = group.createWeight(context, Query::NEED_SCORES);
    auto* standaloneSupplier = standaloneWeight->scorerSupplier(pool, segment);
    ASSERT_NE(standaloneSupplier, nullptr);
    auto* standalone = buildScorerForTests(
      pool, *standaloneSupplier, std::numeric_limits<int64_t>::max());
    EXPECT_NE(dynamic_cast<BooleanQuery::MaxScoreDisjunctionScorer*>(standalone),
              nullptr);

    auto* drivenWeight = group.createWeight(context, Query::NEED_SCORES);
    auto* drivenSupplier = drivenWeight->scorerSupplier(pool, segment);
    ASSERT_NE(drivenSupplier, nullptr);
    auto* drivenPlan = resolveScorerPlanForTests(
        pool, *drivenSupplier, 1);
    auto* driven = dynamic_cast<BooleanQuery::DisjunctionScorer*>(
        drivenPlan->build(pool));
    ASSERT_NE(driven, nullptr);
    EXPECT_EQ(disabled ? Query::ReportedTwoPhase::NO
                       : Query::ReportedTwoPhase::YES,
              drivenPlan->shape().reportedTwoPhase);
  }

  RequestRun runProhibited(bool disabled) {
    DisjTwoPhaseGuard disjGuard(disabled);
    WholeMembershipPlanGuard wholeGuard;
    SkipStatsGuard statsGuard;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& cur = req->topDocs("q");
    cur.countLimit().getScores().limit(32).batchSize(33).fields({"id"});
    cur.rawQuery() = qb::boolean(
      cur.mr(), {qb::match(cur.mr(), "body_w", "pc")}, {},
      {qb::phraseWords(cur.mr(), "body_w", {"pa", "pb"}),
       qb::match(cur.mr(), "body_w", "pd")});
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return readRequestRun(*req);
  }

  void SetUp() override {
    LuxirTest::SetUp();
    helper.indexAll({
      flatdoc("id", "s0", "body_w", "sa sb"),
      flatdoc("id", "s1", "body_w", "st"),
      flatdoc("id", "s2", "body_w", "sa x sb"),
      flatdoc("id", "s3", "body_w", "sa x sb st"),
      flatdoc("id", "s4", "body_w", "sa sb st"),
      flatdoc("id", "c0", "body_w", "ca cb ce"),
      flatdoc("id", "c1", "body_w", "cc cd ce"),
      flatdoc("id", "c2", "body_w", "ca x cb ce"),
      flatdoc("id", "c3", "body_w", "ca x cb"),
      flatdoc("id", "c4", "body_w", "ca cb cc cd ct ce"),
      flatdoc("id", "p0", "body_w", "pc pa pb"),
      flatdoc("id", "p1", "body_w", "pc pa x pb"),
      flatdoc("id", "p2", "body_w", "pc pd"),
      flatdoc("id", "p3", "body_w", "pc pa x pb pd"),
      flatdoc("id", "p4", "body_w", "pc clean"),
      flatdoc("id", "p5", "body_w", "pa pb")
    }, UpdateMessage::COMMIT);
  }
};

TEST_F(DisjTwoPhaseTest, standaloneSelfDrivesAndScoresEveryConfirmedMember) {
  DirectRun deferred = runStandalone(false);
  DirectRun eager = runStandalone(true);

  EXPECT_EQ(eager.scores, deferred.scores);
  EXPECT_EQ((std::set<int32_t>{0, 1, 3, 4}), docsOf(deferred));
  EXPECT_EQ(4, deferred.phraseVerifies);
  EXPECT_EQ(eager.phraseVerifies, deferred.phraseVerifies);
}

TEST_F(DisjTwoPhaseTest, twoWayMergeMatchesGenericHeapForNextAndAdvance) {
  for (bool disableTwoPhase : {false, true}) {
    DirectRun directNext;
    DirectRun directAdvance;
    DirectRun directMixed;
    {
      TwoWayDisjGuard guard(false);
      directNext = runStandalone(disableTwoPhase);
      directAdvance = runStandalone(disableTwoPhase, Iteration::ADVANCE);
      directMixed = runStandalone(disableTwoPhase, Iteration::MIXED);
    }

    DirectRun genericNext;
    DirectRun genericAdvance;
    DirectRun genericMixed;
    {
      TwoWayDisjGuard guard(true);
      genericNext = runStandalone(disableTwoPhase);
      genericAdvance = runStandalone(disableTwoPhase, Iteration::ADVANCE);
      genericMixed = runStandalone(disableTwoPhase, Iteration::MIXED);
    }

    EXPECT_EQ(genericNext.scores, directNext.scores);
    EXPECT_EQ(genericAdvance.scores, directAdvance.scores);
    EXPECT_EQ(genericMixed.scores, directMixed.scores);
    EXPECT_EQ(directNext.scores, directAdvance.scores);
    EXPECT_EQ(genericNext.phraseVerifies, directNext.phraseVerifies);
    EXPECT_EQ(genericAdvance.phraseVerifies, directAdvance.phraseVerifies);
    EXPECT_EQ(genericMixed.phraseVerifies, directMixed.phraseVerifies);
  }
}

TEST_F(DisjTwoPhaseTest, conjunctionDefersPhraseVerificationUntilAlignment) {
  DirectRun deferred = runConjunction(false);
  DirectRun eager = runConjunction(true);

  EXPECT_EQ(eager.scores, deferred.scores);
  EXPECT_EQ((std::set<int32_t>{5, 6, 9}), docsOf(deferred));
  EXPECT_EQ(5, deferred.phraseVerifies);
  EXPECT_EQ(6, eager.phraseVerifies);
}

TEST_F(DisjTwoPhaseTest, scoredConjunctionRoutesPlainAndMatchesLegacyBits) {
  assertScoredRouting(false);
  assertScoredRouting(true);
  RequestRun deferred = runScoredConjunction(false);
  RequestRun eager = runScoredConjunction(true);
  RequestRun legacy = runLegacyMaxScoreConjunction();

  EXPECT_EQ((std::set<std::string>{"c0", "c1", "c4"}), deferred.ids);
  EXPECT_EQ(legacy.count, deferred.count);
  EXPECT_EQ(legacy.ids, deferred.ids);
  EXPECT_EQ(eager.count, deferred.count);
  EXPECT_EQ(eager.ids, deferred.ids);
  EXPECT_EQ(5, deferred.phraseVerifies);
  EXPECT_EQ(6, eager.phraseVerifies);
  EXPECT_LT(deferred.phraseVerifies, eager.phraseVerifies);
  ASSERT_EQ(legacy.scores.size(), deferred.scores.size());
  ASSERT_EQ(eager.scores.size(), deferred.scores.size());
  for (const auto& [id, expected] : legacy.scores) {
    ASSERT_TRUE(deferred.scores.contains(id));
    ASSERT_TRUE(eager.scores.contains(id));
    EXPECT_EQ(std::bit_cast<uint32_t>(expected),
              std::bit_cast<uint32_t>(deferred.scores.at(id))) << id;
    EXPECT_EQ(std::bit_cast<uint32_t>(expected),
              std::bit_cast<uint32_t>(eager.scores.at(id))) << id;
  }
}

// A range inside one zone cannot say whether it matches before it runs, but
// its scorer is exact, and so is a Boolean that excludes or unions it.
TEST_F(DisjTwoPhaseTest, unknownEmptinessKeepsAnExactProtocolUnderExclusion) {
  helper.clear();
  CollectionHelper::UpdateBuilder input;
  for (int64_t i = 0; i < 300; i++) input.add(flatdoc("id", std::to_string(i), "n_i", i));
  input.commit(); ASSERT_TRUE(helper.submit(input).success);
  auto req = localReq(helper.getSearchEngine());
  auto range = [&](int64_t low, int64_t high) {
    return qb::range(req->mr, "n_i", qb::valI64(req->mr, low), nullptr, qb::valI64(req->mr, high), nullptr);
  };
  auto excluded = qb::boolean(req->mr, {qb::all()}, {}, {range(10, 20)});
  req->topDocs().countLimit().rawQuery() = qb::boolean(req->mr, {qb::all()}, {}, {excluded});
  auto either = qb::boolean(req->mr, {}, {range(10, 20), range(40, 50)});
  req->topDocs("union").countLimit().rawQuery() = qb::boolean(req->mr, {qb::all()}, {}, {either});
  req->execute(1); ASSERT_OK(req);
  EXPECT_EQ(11, req->getMatchCount());
  EXPECT_EQ(278, req->getMatchCount("union"));
}

// A conjunction asks a two-phase union for a candidate and then to confirm it,
// so a clause inside is asked twice about each doc, at every level.
TEST_F(DisjTwoPhaseTest, nestedClausesVerifyADocOncePerLevel) {
  constexpr int DOCS = 200, LEVELS = 8;
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < DOCS; i++) {
    std::string body = i % 3 ? "alpha beta pad delta" : "alpha beta delta";
    if (i % 2) body += " gamma";
    if (i % 5 < 3) body += " omega";
    docs.push_back(flatdoc("id", std::to_string(i), "body_w", body));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];

  using Clauses = std::initializer_list<Query*>;
  MemPool pool;
  auto clauses = [&](Clauses from) {
    auto to = pool.make_span<Query*>(from.size());
    std::ranges::copy(from, to.begin());
    return to;
  };
  auto boolean = [&](Clauses required, Clauses optional, Clauses prohibited = {}, int minMatch = 0) {
    return pool.make<BooleanQuery>(clauses(required), clauses(optional), clauses(prohibited), clauses({}), minMatch);
  };
  auto term = [&](std::string_view text) { return pool.make<TermQuery>("body_w", text); };
  std::string_view words[] = {"beta", "delta"};
  int32_t positions[] = {0, 1};
  auto* phrase = pool.make<PhraseQuery>("body_w", words, positions);
  std::function<Query*(Query*)> shapes[] = {
    [&](Query* inner) { return boolean({term("alpha"), boolean({}, {phrase, inner})}, {}); },
    [&](Query* inner) { return boolean({term("alpha"), boolean({}, {phrase, boolean({inner}, {}, {term("gamma")})})}, {}); },
    [&](Query* inner) {
      return boolean({term("gamma"), boolean({}, {phrase, boolean({}, {term("alpha"), term("beta"), inner}, {}, 2)})}, {});
    },
    [&](Query* inner) { return boolean({}, {inner, term("beta"), term("delta")}, {}, 2); },
    [&](Query* inner) { return pool.make<MinScoreQuery>(inner, 0.0f); }};
  for (auto& shape : shapes) {
    SCOPED_TRACE(&shape - shapes);
    Query* query = term("omega");
    for (int i = 0; i < LEVELS; i++) query = shape(query);
    Query::Context context(pool, *reader);
    auto* supplier = query->createWeight(context, 0)->scorerSupplier(pool, segment, Query::SupplierExecutionMode::RAW_MEMBERSHIP);
    constexpr auto ALL = std::numeric_limits<int64_t>::max();
    std::vector<int32_t> pulled, walked;
    auto* pull = buildScorerForTests(pool, *supplier, ALL);
    for (int32_t doc = pull->next(); doc != PostingsReader::END; doc = pull->next()) pulled.push_back(doc);

    SkipStatsGuard statsGuard;
    auto* scorer = buildScorerForTests(pool, *supplier, ALL, Query::ExecutionUse::COUNT_WINDOWS);
    auto verified = [] { return SkipStats::boundedVerifies + SkipStats::minScoreChecks; };
    for (int32_t doc = 0; (doc = scorer->advanceWindow(doc, DOCS)) < DOCS; doc++) {
      walked.push_back(doc);
      int64_t before = verified();
      EXPECT_EQ(doc, scorer->advanceWindow(doc, doc + 1));
      EXPECT_EQ(before, verified());
    }
    EXPECT_EQ(pulled, walked);
    EXPECT_GT(walked.size(), 0u);
    EXPECT_GT(verified(), 0);
    EXPECT_LE(verified(), 2 * LEVELS * DOCS);
  }
}

// A union asks each member from where the union goes on, which can be before a
// doc the member returned already. Nothing in between matches, also not a doc
// that a clause inside accepted and an exclusion took back.
TEST_F(DisjTwoPhaseTest, askingFromBeforeTheLastAnswerFindsNothingNew) {
  constexpr int DOCS = 60, MATCH = 50;
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < DOCS; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "body_w", i >= 1 && i < 6 ? "alpha beta gamma" : i == MATCH ? "omega" : "pad"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  MemPool pool;
  auto clauses = [&](std::initializer_list<Query*> from) {
    auto to = pool.make_span<Query*>(from.size());
    std::ranges::copy(from, to.begin());
    return to;
  };
  auto term = [&](std::string_view text) { return pool.make<TermQuery>("body_w", text); };
  Query* both = pool.make<BooleanQuery>(clauses({term("alpha"), term("beta")}), clauses({}), clauses({}), clauses({}), 0);
  Query* query = pool.make<BooleanQuery>(clauses({}), clauses({both, term("omega")}), clauses({term("gamma")}), clauses({}), 0);
  Query::Context context(pool, *reader);
  auto* supplier = query->createWeight(context, 0)->scorerSupplier(
      pool, reader->segments()[0], Query::SupplierExecutionMode::RAW_MEMBERSHIP);
  auto* scorer = buildScorerForTests(pool, *supplier, std::numeric_limits<int64_t>::max(), Query::ExecutionUse::COUNT_WINDOWS);
  for (int from = 0; from < DOCS; from++) {
    int32_t doc = scorer->advanceWindow(from, DOCS);
    EXPECT_EQ(from <= MATCH ? MATCH : DOCS, std::min(doc, DOCS)) << "from " << from;
  }
}

TEST_F(DisjTwoPhaseTest, prohibitedDisjunctionDefersThroughMandNot) {
  RequestRun deferred = runProhibited(false);
  RequestRun eager = runProhibited(true);

  EXPECT_EQ(eager.count, deferred.count);
  EXPECT_EQ(eager.ids, deferred.ids);
  EXPECT_EQ(eager.scores, deferred.scores);
  EXPECT_EQ((std::set<std::string>{"p1", "p4"}), deferred.ids);
  EXPECT_EQ(2, deferred.phraseVerifies);
  EXPECT_EQ(4, eager.phraseVerifies);
}
