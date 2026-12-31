// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <deque>
#include <format>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/TestIndex.h"
#include "test/TestUtils.h"
#include "luxir/query/BooleanWeight.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/RescoreQuery.h"
#include "luxir/server/Stats.h"
#include "luxir/value/ValueExprParser.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/query/TermQuery.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/search/Collector.h"
#include "luxir/search/SearchOverrides.h"

using namespace luxir;
using namespace luxir::test;

using ScorerMode = MultiTermQuery::Weight::ScorerMode;

namespace {

class ScorerModeGuard {
  ScorerMode saved;

public:
  explicit ScorerModeGuard(ScorerMode mode)
    : saved(MultiTermQuery::Weight::scorerModeForTests) {
    MultiTermQuery::Weight::scorerModeForTests = mode;
  }

  ~ScorerModeGuard() {
    MultiTermQuery::Weight::scorerModeForTests = saved;
  }
};

class DenseFillGuard {
  bool saved;

public:
  explicit DenseFillGuard(bool disabled)
    : saved(MultiTermQuery::disableDenseFillForTests) {
    MultiTermQuery::disableDenseFillForTests = disabled;
  }

  ~DenseFillGuard() {
    MultiTermQuery::disableDenseFillForTests = saved;
  }
};

class TruthfulCostGuard {
  bool saved;

public:
  explicit TruthfulCostGuard(bool disabled)
    : saved(MultiTermQuery::disableTruthfulCostForTests) {
    MultiTermQuery::disableTruthfulCostForTests = disabled;
  }

  ~TruthfulCostGuard() {
    MultiTermQuery::disableTruthfulCostForTests = saved;
  }
};

class StateBudgetGuard {
  size_t saved;

public:
  explicit StateBudgetGuard(size_t bytes)
    : saved(MultiTermQuery::Weight::maxLazyStateBytes) {
    MultiTermQuery::Weight::maxLazyStateBytes = bytes;
  }

  ~StateBudgetGuard() {
    MultiTermQuery::Weight::maxLazyStateBytes = saved;
  }
};

class SkipStatsGuard {
  bool saved;

public:
  SkipStatsGuard() : saved(SkipStats::enabled) {
    SkipStats::reset();
    SkipStats::enabled = true;
  }

  ~SkipStatsGuard() {
    SkipStats::enabled = saved;
    SkipStats::reset();
  }
};

// Every term starts with "q" so one prefix query unions the whole corpus.
void buildCorpus(TestField& field, const std::map<int32_t, std::string>& docs) {
  field.startIndexing();
  for (auto& [doc, body] : docs) {
    field.add(doc, body);
  }
  field.testIndex.flush();
  field.startReading();
}

void append(std::map<int32_t, std::string>& docs, int32_t doc,
            const std::string& term) {
  auto& body = docs[doc];
  if (!body.empty()) body.push_back(' ');
  body.append(term);
}

// 6000 single-doc (pulsed) terms spread over ~48k docs: sparse-rare unions,
// many empty windows, deferral of terms whose docs sit deep in the segment.
std::map<int32_t, std::string> pulsedSparseDocs() {
  std::map<int32_t, std::string> docs;
  for (int32_t i = 0; i < 6000; i++) {
    append(docs, i * 8 + 3, "q" + std::to_string(i));
  }
  return docs;
}

// Every postings block shape in one segment (3000 docs): contiguous full
// blocks, dense word blocks, packed blocks, StreamVByte tails at the 127/128/
// 129 boundaries, and pulsed terms with early and late first docs.
std::map<int32_t, std::string> mixedShapeDocs() {
  std::map<int32_t, std::string> docs;
  for (int32_t i = 0; i < 3000; i++) {
    append(docs, i, "qall");                             // contiguous
    for (int32_t j = 0; j < 4; j++) {
      if (((i * 31 + j * 17) % 5) < 3) {
        append(docs, i, "qdense" + std::to_string(j));   // ~60% word blocks
      }
    }
    for (int32_t j = 0; j < 20; j++) {
      if (i % 60 == j * 3) {
        append(docs, i, "qmid" + std::to_string(j));     // docFreq 50 tails
      }
    }
  }
  for (int32_t f : {127, 128, 129}) {                    // tail boundaries
    for (int32_t i = 0; i < f; i++) {
      append(docs, i * 20 + 7, "qedge" + std::to_string(f));
    }
  }
  for (int32_t j = 0; j < 50; j++) {
    append(docs, (j * 97) % 3000, "qone" + std::to_string(j));  // pulsed
  }
  append(docs, 2999, "qlast");   // pulsed at the segment's final doc
  return docs;
}

struct DrivePattern {
  int32_t nextSteps;   // next() calls between advances
  int32_t stride;      // 0 = pure next()
};

constexpr DrivePattern kPatterns[] = {
    {0, 0},          // pure next()
    {3, 2500},       // strides within and just past a window
    {1, 9000},       // every step jumps multiple windows
    {5, 40000},      // giant strides toward maxDoc
};

struct ConstantTopKRun {
  std::vector<TopDocsCollector::ScoreDoc> docs;
  int64_t exactPartitions = 0;
  int64_t deadOuterJumps = 0;
  int64_t requiredIntersectionWindows = 0;
  int64_t requiredProbeCandidates = 0;
};

ConstantTopKRun runConstantTopK(
    const std::vector<std::vector<int32_t>>& clauseDocs,
    std::span<const float> contributions, int32_t maxDoc, int32_t topK,
    bool allowPruning, bool reverseClauses = false) {
  assert(clauseDocs.size() == contributions.size());
  MemPool pool;
  auto makeBulk = [&]() -> BulkScorer* {
    auto scorers = pool.make_span<Query::Scorer*>(clauseDocs.size());
    auto costs = pool.make_span<int64_t>(clauseDocs.size());
    int64_t aggregateCost = 0;
    for (size_t i = 0; i < clauseDocs.size(); i++) {
      size_t source = reverseClauses ? clauseDocs.size() - 1 - i : i;
      auto words = pool.make_span<uint64_t>(FixedBitSet::sizeInWords(maxDoc));
      std::fill(words.begin(), words.end(), 0);
      FixedBitSet bits(words.data(), maxDoc);
      for (int32_t doc : clauseDocs[source]) {
        bits.set(doc);
      }
      scorers[i] = pool.make<MultiTermQuery::Scorer>(
          bits, maxDoc, contributions[source]);
      costs[i] = (int64_t) clauseDocs[source].size();
      aggregateCost += costs[i];
    }
    return pool.make<BooleanQuery::MaxScoreBulkScorer>(
        pool, scorers, costs, std::span<Query::Scorer*>{}, maxDoc,
        aggregateCost, false, false, 0, true);
  };
  auto* bulk = makeBulk();
  TopDocsCollector collector(topK);
  ConstantTopKRun run;
  {
    SkipStatsGuard stats;
    collectTopKWindowed(0, bulk, nullptr, collector, nullptr, maxDoc,
                        allowPruning, makeBulk);
    run.exactPartitions = SkipStats::maxScoreExactConstantPartitions;
    run.deadOuterJumps = SkipStats::maxScoreDeadOuterJumps;
    run.requiredIntersectionWindows =
        SkipStats::maxScoreRequiredIntersectionWindows;
    run.requiredProbeCandidates = SkipStats::maxScoreRequiredProbeCandidates;
  }
  auto sorted = collector.sort();
  run.docs.assign(sorted.begin(), sorted.end());
  return run;
}

void expectSameScoreDocs(const ConstantTopKRun& expected,
                         const ConstantTopKRun& actual) {
  ASSERT_EQ(expected.docs.size(), actual.docs.size());
  for (size_t i = 0; i < expected.docs.size(); i++) {
    EXPECT_EQ(expected.docs[i].doc, actual.docs[i].doc) << "i=" << i;
    EXPECT_EQ(std::bit_cast<uint32_t>(expected.docs[i].score),
              std::bit_cast<uint32_t>(actual.docs[i].score)) << "i=" << i;
  }
}

ConstantTopKRun runPrefixDisjunctionTopK(
    TestIndex& ti, ScorerMode mode, bool allowPruning,
    bool reverseClauses = false) {
  ScorerModeGuard modeGuard(mode);
  auto poolGuard = ti.pool.rewindScopeGuard();
  Query::Context context(ti.pool, *ti.reader);
  PrefixQuery a("body_w", "a");
  PrefixQuery b("body_w", "b");
  std::array<Query*, 2> optional = reverseClauses
      ? std::array<Query*, 2>{&b, &a}
      : std::array<Query*, 2>{&a, &b};
  BooleanQuery query({}, optional, {}, {});
  auto* weight = query.createWeight(
      context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  auto* supplier = weight->scorerSupplier(
      ti.pool, context.topReader.segments()[0]);
  EXPECT_NE(nullptr, supplier);
  auto* bulk = supplier == nullptr ? nullptr : supplier->bulkScorer(ti.pool);
  EXPECT_NE(nullptr, dynamic_cast<BooleanQuery::MaxScoreBulkScorer*>(bulk));

  TopDocsCollector collector(10);
  ConstantTopKRun run;
  if (bulk != nullptr) {
    SkipStatsGuard stats;
    collectTopKWindowed(0, bulk, nullptr, collector, nullptr,
                        context.topReader.segments()[0].maxDoc(), allowPruning);
    run.exactPartitions = SkipStats::maxScoreExactConstantPartitions;
    run.deadOuterJumps = SkipStats::maxScoreDeadOuterJumps;
    run.requiredIntersectionWindows =
        SkipStats::maxScoreRequiredIntersectionWindows;
    run.requiredProbeCandidates = SkipStats::maxScoreRequiredProbeCandidates;
  }
  auto sorted = collector.sort();
  run.docs.assign(sorted.begin(), sorted.end());
  return run;
}

ConstantTopKRun runQueryTopK(TestIndex& ti, Query& query, bool allowPruning,
                             int32_t topK) {
  auto poolGuard = ti.pool.rewindScopeGuard();
  Query::Context context(ti.pool, *ti.reader);
  auto* weight = query.createWeight(
      context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  auto* supplier = weight->scorerSupplier(
      ti.pool, context.topReader.segments()[0]);
  ConstantTopKRun run;
  if (supplier == nullptr) {
    return run;
  }
  TopDocsCollector collector(topK);
  collectTopKWindowed(0, supplier->bulkScorer(ti.pool), nullptr, collector, nullptr,
                      context.topReader.segments()[0].maxDoc(), allowPruning);
  auto sorted = collector.sort();
  run.docs.assign(sorted.begin(), sorted.end());
  return run;
}


std::vector<int32_t> collectDocs(TestIndex& ti, ScorerMode mode,
                                 DrivePattern pattern) {
  ScorerModeGuard guard(mode);
  auto g = ti.pool.rewindScopeGuard();
  PrefixQuery pq("body_w", "q");
  Query::Context ctx(ti.pool, *ti.reader);
  auto* weight = pq.createWeight(ctx, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  auto* scorer = weight->createScorer(ti.pool, ctx.topReader.segments()[0]);
  if (scorer == nullptr) return {};
  std::vector<int32_t> docs;
  int32_t sinceAdvance = 0;
  int32_t d = scorer->next();
  while (d != PostingsReader::END) {
    docs.push_back(d);
    if (pattern.stride > 0 && ++sinceAdvance >= pattern.nextSteps) {
      sinceAdvance = 0;
      d = scorer->advance(d + pattern.stride);
    } else {
      d = scorer->next();
    }
  }
  return docs;
}

void expectModeParity(TestIndex& ti) {
  for (const auto& pattern : kPatterns) {
    auto eager = collectDocs(ti, ScorerMode::FORCE_EAGER, pattern);
    EXPECT_EQ(eager, collectDocs(ti, ScorerMode::FORCE_WINDOWED, pattern))
        << "windowed, stride=" << pattern.stride;
    EXPECT_EQ(eager, collectDocs(ti, ScorerMode::FORCE_HEAP, pattern))
        << "heap, stride=" << pattern.stride;
    EXPECT_EQ(eager, collectDocs(ti, ScorerMode::AUTO, pattern))
        << "auto, stride=" << pattern.stride;
  }
}

void expectSelectionAndEarlyExit(TestIndex& ti) {
  struct Expect {
    ScorerMode mode;
    bool eager, windowed, heap;
  };
  for (auto [mode, eager, windowed, heap] :
       {Expect{ScorerMode::FORCE_EAGER, true, false, false},
        Expect{ScorerMode::FORCE_WINDOWED, false, true, false},
        Expect{ScorerMode::FORCE_HEAP, false, false, true}}) {
    ScorerModeGuard guard(mode);
    auto g = ti.pool.rewindScopeGuard();
    PrefixQuery pq("body_w", "q");
    Query::Context ctx(ti.pool, *ti.reader);
    auto* weight =
        pq.createWeight(ctx, Query::NEED_SCORES | Query::ALLOW_PRUNING);
    auto* scorer = weight->createScorer(ti.pool, ctx.topReader.segments()[0]);
    ASSERT_NE(scorer, nullptr);
    EXPECT_EQ(eager, dynamic_cast<MultiTermQuery::Scorer*>(scorer) != nullptr);
    EXPECT_EQ(windowed,
              dynamic_cast<UnionLazyScorer*>(scorer) != nullptr);
    EXPECT_EQ(heap, dynamic_cast<UnionHeapScorer*>(scorer) != nullptr);
    for (int i = 0; i < 3; i++) {
      ASSERT_NE(PostingsReader::END, scorer->next());
    }
    scorer->setMinCompetitiveScore(
        std::nextafter(1.0f, std::numeric_limits<float>::infinity()));
    EXPECT_EQ(PostingsReader::END, scorer->next());
  }
}

void expectTermShape(const Query::ScorerShape& shape,
                     Query::MatchState matchState) {
  EXPECT_EQ(matchState, shape.matchState);
  EXPECT_EQ(Query::DirectScorerKind::TERM, shape.directKind);
  EXPECT_EQ(Query::ReportedTwoPhase::NO, shape.reportedTwoPhase);
  EXPECT_EQ(Query::ClauseShape::DIRECT, shape.windowFillClause);
  EXPECT_EQ(Query::ClauseShape::DIRECT, shape.termDisjunctionClause);
  EXPECT_EQ(Query::IndependentTermAccess::SUPPORTED, shape.independentTerm);
  EXPECT_EQ(Query::DocsOnlyAccess::SUPPORTED, shape.docsOnly);
  EXPECT_EQ(Query::DirectDocSetAccess::UNSUPPORTED, shape.directDocSet);
}

void expectDocSetShape(const Query::ScorerShape& shape,
                       Query::MatchState matchState) {
  EXPECT_EQ(matchState, shape.matchState);
  EXPECT_EQ(Query::DirectScorerKind::DOC_SET, shape.directKind);
  EXPECT_EQ(Query::ReportedTwoPhase::NO, shape.reportedTwoPhase);
  EXPECT_EQ(Query::ClauseShape::DIRECT, shape.windowFillClause);
  EXPECT_EQ(Query::ClauseShape::NONE, shape.termDisjunctionClause);
  EXPECT_EQ(Query::IndependentTermAccess::UNSUPPORTED,
            shape.independentTerm);
  EXPECT_EQ(Query::DocsOnlyAccess::UNSUPPORTED, shape.docsOnly);
  EXPECT_EQ(Query::DirectDocSetAccess::SUPPORTED, shape.directDocSet);
}

void expectMultiTermShape(const Query::ScorerShape& shape,
                          Query::MatchState matchState,
                          Query::ClauseShape windowFillClause) {
  EXPECT_EQ(matchState, shape.matchState);
  EXPECT_EQ(Query::DirectScorerKind::OTHER, shape.directKind);
  EXPECT_EQ(Query::ReportedTwoPhase::NO, shape.reportedTwoPhase);
  EXPECT_EQ(windowFillClause, shape.windowFillClause);
  EXPECT_EQ(Query::ClauseShape::NONE, shape.termDisjunctionClause);
  EXPECT_EQ(Query::IndependentTermAccess::UNSUPPORTED,
            shape.independentTerm);
  EXPECT_EQ(Query::DocsOnlyAccess::UNSUPPORTED, shape.docsOnly);
  EXPECT_EQ(Query::DirectDocSetAccess::UNSUPPORTED, shape.directDocSet);
}

}  // namespace

class MultiTermScorerModesTest : public LuxirTest {};

TEST_F(MultiTermScorerModesTest, pulsedSparseParity) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, pulsedSparseDocs());

  EXPECT_EQ(6000u, collectDocs(ti, ScorerMode::FORCE_EAGER, {0, 0}).size());
  expectModeParity(ti);
  expectSelectionAndEarlyExit(ti);
}

// A sweep adds the score of the members among the candidates and leaves the
// others alone, or drops them.
TEST_F(MultiTermScorerModesTest, sweepsFindTheMembers) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, pulsedSparseDocs());
  auto members = collectDocs(ti, ScorerMode::FORCE_EAGER, {0, 0});
  int32_t maxDoc = ti.reader->segments()[0].maxDoc();
  PrefixQuery prefix("body_w", "q");
  Query::Context context(ti.pool, *ti.reader);
  for (int32_t step : {1, 40, 20000}) {
    std::vector<int32_t> candidates;
    for (int32_t doc = 0; doc < maxDoc; doc += 1 + (int32_t) (random() % step)) candidates.push_back(doc);
    for (auto mode : {ScorerMode::FORCE_EAGER, ScorerMode::FORCE_WINDOWED, ScorerMode::FORCE_HEAP}) {
      ScorerModeGuard guard(mode);
      auto* weight = prefix.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
      for (bool required : {false, true}) {
        auto* scorer = weight->createScorer(ti.pool, ti.reader->segments()[0]);
        auto docs = candidates;
        std::vector<float> scores(docs.size(), 0.5f);
        int32_t half = (int32_t) docs.size() / 2;
        int32_t kept = scorer->applyToCandidates(docs.data(), scores.data(), half, required);
        int32_t rest = scorer->applyToCandidates(
            docs.data() + half, scores.data() + half, (int32_t) docs.size() - half, required);
        std::vector<int32_t> found;
        for (auto [from, count] : {std::pair(0, kept), std::pair(half, rest)}) {
          for (int32_t i = from; i < from + count; i++) {
            if (scores[(size_t) i] == 1.5f) found.push_back(docs[(size_t) i]);
            else EXPECT_TRUE(!required && scores[(size_t) i] == 0.5f) << docs[(size_t) i];
          }
        }
        std::vector<int32_t> expected;
        std::ranges::set_intersection(candidates, members, std::back_inserter(expected));
        EXPECT_EQ(expected, found) << step << " " << required;
        if (!required) { EXPECT_EQ(candidates, docs); }
      }
    }
  }
}

TEST_F(MultiTermScorerModesTest, prefixFillsUnalignedWindows) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());
  auto expected = collectDocs(ti, ScorerMode::FORCE_EAGER, {0, 0});
  auto& segment = ti.reader->segments()[0];
  for (auto mode : {ScorerMode::FORCE_WINDOWED, ScorerMode::FORCE_HEAP}) {
    ScorerModeGuard guard(mode);
    Query::Context context(ti.pool, *ti.reader);
    PrefixQuery prefix("body_w", "q");
    auto* weight = prefix.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
    auto* scorer = weight->createScorer(ti.pool, segment);
    for (int32_t from = 3; from + 2 < segment.maxDoc();) {
      int32_t to = std::min(from + 2559, segment.maxDoc() - 1);
      std::vector<uint64_t> bits((size_t)(to - from + 63) / 64);
      scorer->fillWindowBits(bits, from, to);
      for (int32_t doc = from; doc < to; doc++) {
        int32_t bit = doc - from;
        EXPECT_EQ(std::ranges::binary_search(expected, doc), (bool)(bits[(size_t)bit / 64] >> (bit & 63) & 1));
      }
      EXPECT_EQ(std::ranges::binary_search(expected, to), scorer->advanceWindow(to, to + 1) == to);
      from = to + 3;
    }
  }
}

// Scored terms of every postings shape (pulsed, headerless tail-only, one
// full block, full blocks plus a tail), with varied tfs and doc lengths:
// block-max pruned top-k, alone and in a disjunction, equals exhaustive.
TEST_F(MultiTermScorerModesTest, prunedTopKMatchesExhaustiveAcrossPostingsShapes) {
  constexpr int32_t maxDoc = 3000;
  const std::vector<int32_t> dfs = {1, 2, 60, 127, 128, 129, 300, 1000};
  std::map<int32_t, std::string> docs;
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    for (int32_t i = 0; i < doc % 13; i++) append(docs, doc, "filler");
  }
  for (int32_t df : dfs) {
    std::string term = "s" + std::to_string(df);
    for (int32_t k = 0; k < df; k++) {
      int32_t doc = (k * (maxDoc / df) + df) % maxDoc;
      for (int32_t tf = 0; tf < 1 + (doc * 7 + k) % 4; tf++) append(docs, doc, term);
    }
  }
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, docs);

  // TermQuery keeps a view of its term, so the names outlive the queries.
  std::vector<std::string> termNames;
  termNames.reserve(dfs.size());
  std::vector<std::unique_ptr<TermQuery>> termQueries;
  std::vector<Query*> optional;
  for (int32_t df : dfs) {
    SCOPED_TRACE(df);
    termNames.push_back("s" + std::to_string(df));
    termQueries.push_back(std::make_unique<TermQuery>("body_w", termNames.back()));
    optional.push_back(termQueries.back().get());
    for (int32_t topK : {1, 5}) {
      auto exhaustive = runQueryTopK(ti, *termQueries.back(), false, topK);
      auto pruned = runQueryTopK(ti, *termQueries.back(), true, topK);
      EXPECT_EQ(exhaustive.docs.size(), (size_t) std::min(df, topK));
      expectSameScoreDocs(exhaustive, pruned);
    }
  }
  // A pruned disjunction may add clause scores in another order, so scores
  // can differ in the last bits; the docs must not.
  BooleanQuery query({}, optional, {}, {});
  for (int32_t topK : {3, 10, 50}) {
    SCOPED_TRACE(topK);
    auto exhaustive = runQueryTopK(ti, query, false, topK);
    auto pruned = runQueryTopK(ti, query, true, topK);
    ASSERT_EQ(exhaustive.docs.size(), (size_t) topK);
    ASSERT_EQ(exhaustive.docs.size(), pruned.docs.size());
    for (size_t i = 0; i < exhaustive.docs.size(); i++) {
      EXPECT_EQ(exhaustive.docs[i].doc, pruned.docs[i].doc) << "i=" << i;
      EXPECT_FLOAT_EQ(exhaustive.docs[i].score, pruned.docs[i].score) << "i=" << i;
    }
  }
}

TEST_F(MultiTermScorerModesTest, mixedShapeParity) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());

  EXPECT_EQ(3000u, collectDocs(ti, ScorerMode::FORCE_EAGER, {0, 0}).size());
  expectModeParity(ti);
  expectSelectionAndEarlyExit(ti);
}

TEST_F(MultiTermScorerModesTest,
       uniformConstantLatticeTerminatesAfterTopKScoreSaturates) {
  constexpr int32_t maxDoc = 9000;
  std::vector<std::vector<int32_t>> clauses(2);
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    if (doc % 2 == 0) clauses[0].push_back(doc);
    if (doc % 3 == 0) clauses[1].push_back(doc);
  }
  std::array<float, 2> contributions = {1.0f, 1.0f};

  auto exhaustive = runConstantTopK(
      clauses, contributions, maxDoc, 10, false);
  auto pruned = runConstantTopK(
      clauses, contributions, maxDoc, 10, true);
  auto reversed = runConstantTopK(
      clauses, contributions, maxDoc, 10, true, true);
  expectSameScoreDocs(exhaustive, pruned);
  expectSameScoreDocs(exhaustive, reversed);
  EXPECT_GT(pruned.exactPartitions, 0);
  EXPECT_GT(pruned.deadOuterJumps, 0);
}

// Constant scores that differ, some of whose sums round and some not. A page
// where one clause never matches is as final as one where all do.
TEST_F(MultiTermScorerModesTest, mixedConstantsMatchTheExhaustiveOrder) {
  constexpr int32_t maxDoc = 20000;
  constexpr std::array<float, 6> weights = {2.0f, 1.0f, 0.5f, 1.2f, 0.3f, 0.1f};
  for (int32_t round = 0; round < 60; round++) {
    std::vector<std::vector<int32_t>> clauses((size_t) (2 + random() % 4));
    std::vector<float> contributions;
    for (auto& clause : clauses) {
      contributions.push_back(weights[random() % weights.size()]);
      int32_t gap = 1 << (random() % 12);
      for (int32_t doc = (int32_t) (random() % gap); doc < maxDoc; doc += 1 + (int32_t) (random() % gap)) {
        clause.push_back(doc);
      }
    }
    SCOPED_TRACE(round);
    expectSameScoreDocs(runConstantTopK(clauses, contributions, maxDoc, 10, false),
                        runConstantTopK(clauses, contributions, maxDoc, 10, true));
  }

  std::vector<std::vector<int32_t>> clauses(2);
  for (int32_t doc = 0; doc < maxDoc; doc += 2) clauses[1].push_back(doc);
  std::array<float, 2> boosted = {2.0f, 1.0f};
  EXPECT_GT(runConstantTopK(clauses, boosted, maxDoc, 10, true).deadOuterJumps, 0);
  clauses[0] = clauses[1];
  EXPECT_GT(runConstantTopK(clauses, boosted, maxDoc, 10, true).deadOuterJumps, 0);
}

TEST_F(MultiTermScorerModesTest,
       requiredIntersectionFindsLateScoreWinnersWithoutRequiredProbes) {
  constexpr int32_t maxDoc = 9000;
  std::vector<std::vector<int32_t>> clauses(2);
  for (int32_t doc = 0; doc < 2000; doc++) {
    clauses[(size_t) (doc & 1)].push_back(doc);
  }
  for (int32_t doc : {5000, 7000}) {
    clauses[0].push_back(doc);
    clauses[1].push_back(doc);
  }
  std::array<float, 2> contributions = {1.0f, 1.0f};

  auto exhaustive = runConstantTopK(
      clauses, contributions, maxDoc, 10, false);
  auto pruned = runConstantTopK(
      clauses, contributions, maxDoc, 10, true);
  auto reversed = runConstantTopK(
      clauses, contributions, maxDoc, 10, true, true);
  expectSameScoreDocs(exhaustive, pruned);
  expectSameScoreDocs(exhaustive, reversed);
  EXPECT_GT(pruned.requiredIntersectionWindows, 0);
  EXPECT_EQ(0, pruned.requiredProbeCandidates);
}

TEST_F(MultiTermScorerModesTest,
       requiredIntersectionMatchesExhaustiveAcrossMultiTermScorerModes) {
  std::map<int32_t, std::string> docs;
  for (int32_t doc = 0; doc < 200; doc++) {
    append(docs, doc, doc % 2 == 0 ? "aalpha" : "bbeta");
  }
  append(docs, 4500, "aalpha");
  append(docs, 4500, "bbeta");
  append(docs, 5000, "other");
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, docs);

  for (ScorerMode mode : {ScorerMode::FORCE_EAGER,
                          ScorerMode::FORCE_WINDOWED,
                          ScorerMode::FORCE_HEAP}) {
    auto exhaustive = runPrefixDisjunctionTopK(ti, mode, false);
    auto pruned = runPrefixDisjunctionTopK(ti, mode, true);
    auto reversed = runPrefixDisjunctionTopK(ti, mode, true, true);
    expectSameScoreDocs(exhaustive, pruned);
    expectSameScoreDocs(exhaustive, reversed);
    EXPECT_GT(pruned.requiredIntersectionWindows, 0);
    EXPECT_EQ(0, pruned.requiredProbeCandidates);
  }
}

TEST_F(MultiTermScorerModesTest,
       constantLatticeUsesRepeatedFloatAdditionAndRejectsMixedValues) {
  constexpr int32_t maxDoc = 9000;
  std::vector<std::vector<int32_t>> clauses(3);
  for (int32_t doc = 0; doc < maxDoc; doc += 7) {
    for (auto& clause : clauses) clause.push_back(doc);
  }
  std::array<float, 3> uniform = {0.1f, 0.1f, 0.1f};
  auto uniformExhaustive = runConstantTopK(
      clauses, uniform, maxDoc, 3, false);
  auto uniformPruned = runConstantTopK(
      clauses, uniform, maxDoc, 3, true);
  expectSameScoreDocs(uniformExhaustive, uniformPruned);
  ASSERT_FALSE(uniformPruned.docs.empty());
  float repeated = 0.0f;
  for (float contribution : uniform) repeated += contribution;
  EXPECT_EQ(std::bit_cast<uint32_t>(repeated),
            std::bit_cast<uint32_t>(uniformPruned.docs[0].score));
  EXPECT_GT(uniformPruned.exactPartitions, 0);

  std::array<float, 3> mixed = {0.1f, 0.1f, 0.2f};
  auto mixedExhaustive = runConstantTopK(
      clauses, mixed, maxDoc, 3, false);
  auto mixedPruned = runConstantTopK(
      clauses, mixed, maxDoc, 3, true);
  expectSameScoreDocs(mixedExhaustive, mixedPruned);
  EXPECT_EQ(0, mixedPruned.exactPartitions);
}

TEST_F(MultiTermScorerModesTest,
       constantDisjunctionOrderAndParallelMergeMatchExhaustive) {
  CollectionHelper helper;
  for (int32_t segment = 0; segment < 3; segment++) {
    for (int32_t doc = 0; doc < 64; doc++) {
      std::string body;
      if (doc % 2 == 0) body = "alpha";
      if (doc % 3 == 0) body += body.empty() ? "beta" : " beta";
      if (body.empty()) body = "other";
      helper.index(
          flatdoc("id", "s" + std::to_string(segment) + "d"
                            + std::to_string(doc),
                  "body_w", body),
          doc == 63 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT);
    }
  }

  auto run = [&](bool reverseClauses, bool parallel, bool exhaustive) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q");
    auto alpha = qb::prefix(top.mr(), "body_w", "a");
    auto beta = qb::prefix(top.mr(), "body_w", "b");
    top.rawQuery() = reverseClauses
        ? qb::boolean(top.mr(), {}, {beta, alpha})
        : qb::boolean(top.mr(), {}, {alpha, beta});
    top.fields({"id"}).getScores().limit(10);
    if (exhaustive) top.countLimit();
    req->execute(parallel);
    EXPECT_TRUE(req->ok()) << req->toString();

    std::vector<std::pair<std::string, uint32_t>> result;
    const auto* docs = req->docList("q");
    if (docs == nullptr) return result;
    const auto* idColumn = docs->columns.find("id");
    const auto* scoreColumn = docs->columns.find("_score_");
    if (idColumn == nullptr || scoreColumn == nullptr) return result;
    const auto* ids = std::get_if<luxir::api::ColStr>(&idColumn->kind);
    const auto* scores =
        std::get_if<luxir::api::ColFloat>(&scoreColumn->kind);
    if (ids == nullptr || scores == nullptr) return result;
    EXPECT_EQ(ids->v.size(), scores->v.size());
    for (size_t i = 0; i < std::min(ids->v.size(), scores->v.size()); i++) {
      result.emplace_back(
          std::string(ids->v[i]), std::bit_cast<uint32_t>(scores->v[i]));
    }
    return result;
  };

  auto exhaustive = run(false, false, true);
  ASSERT_EQ(10u, exhaustive.size());
  EXPECT_EQ(exhaustive, run(false, false, false));
  EXPECT_EQ(exhaustive, run(true, false, false));
  EXPECT_EQ(exhaustive, run(false, true, false));
  EXPECT_EQ(exhaustive, run(true, true, false));
}

// AUTO spills to the eager union when the retained-state budget is exceeded.
TEST_F(MultiTermScorerModesTest, stateBudgetSpillsToEager) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());

  auto eager = collectDocs(ti, ScorerMode::FORCE_EAGER, {0, 0});
  StateBudgetGuard stateBudget(
      4 * sizeof(TermsEnum::PostingsState));
  {
    ScorerModeGuard guard(ScorerMode::AUTO);
    auto g = ti.pool.rewindScopeGuard();
    PrefixQuery pq("body_w", "q");
    Query::Context ctx(ti.pool, *ti.reader);
    auto* weight = dynamic_cast<MultiTermQuery::Weight*>(
        pq.createWeight(ctx, Query::NEED_SCORES | Query::ALLOW_PRUNING));
    ASSERT_NE(weight, nullptr);
    auto* supplier =
        weight->scorerSupplier(ti.pool, ctx.topReader.segments()[0]);
    Query::PlanContext buildContext =
        MultiTermQuery::Weight::scorerBuildContext(1);
    expectMultiTermShape(
        supplier->describeScorer(buildContext),
        Query::MatchState::UNKNOWN, Query::ClauseShape::UNKNOWN);
    SkipStatsGuard statsGuard;
    auto* scorer = dynamic_cast<MultiTermQuery::Scorer*>(
        weight->createScorer(ti.pool, ctx.topReader.segments()[0]));
    ASSERT_NE(scorer, nullptr);
    EXPECT_TRUE(weight->expansionMemoUsesBitsetForTests(
        ctx.topReader.segments()[0]));
    EXPECT_EQ(0u, weight->expansionMemoRetainedStatesForTests(
        ctx.topReader.segments()[0]));
    auto* second = dynamic_cast<MultiTermQuery::Scorer*>(
        buildScorerForTests(ti.pool, *supplier, 1));
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(scorer->bitWordsForTests(), second->bitWordsForTests());
    EXPECT_EQ(1, SkipStats::multitermExpansions);
    expectMultiTermShape(
        supplier->describeScorer(buildContext),
        Query::MatchState::NONEMPTY, Query::ClauseShape::DIRECT);
  }
  EXPECT_EQ(eager, collectDocs(ti, ScorerMode::AUTO, {0, 0}));
}

TEST_F(MultiTermScorerModesTest, stateBudgetReleasesPoolAtSpill) {
  constexpr int32_t numTerms = 514;
  TestIndex ti;
  TestField field(ti, "body_w");
  std::map<int32_t, std::string> docs;
  for (int32_t i = 0; i < numTerms; i++) docs[i] = "q" + std::to_string(i);
  buildCorpus(field, docs);

  Query::Context context(ti.pool, *ti.reader);
  PrefixQuery prefix("body_w", "q");
  auto& segment = ti.reader->segments()[0];
  ScorerModeGuard mode(ScorerMode::FORCE_HEAP);
  StateBudgetGuard budget(numTerms * sizeof(TermsEnum::PostingsState));
  auto* weight = (MultiTermQuery::Weight*) prefix.createWeight(
      context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  auto* supplier = weight->scorerSupplier(ti.pool, segment);
  auto retainedContext = MultiTermQuery::Weight::scorerBuildContext(1);
  auto* retainedPlan = supplier->resolve(ti.pool, retainedContext);
  EXPECT_FALSE(weight->expansionMemoUsesBitsetForTests(segment));
  EXPECT_EQ(numTerms, weight->expansionMemoRetainedStatesForTests(segment));
  EXPECT_GT(weight->expansionMemoPoolBytesForTests(segment),
            numTerms * sizeof(TermsEnum::PostingsState));

  // Cross a chunk boundary, spill from the first chunk, and retain no states.
  for (size_t maxStates : {513u, 8u, 0u}) {
    SCOPED_TRACE(maxStates);
    StateBudgetGuard spillBudget(maxStates * sizeof(TermsEnum::PostingsState));
    auto buildContext = MultiTermQuery::Weight::scorerBuildContext(1);
    EXPECT_TRUE(supplier->fillExpansionMemo(buildContext));
    EXPECT_TRUE(weight->expansionMemoUsesBitsetForTests(segment));
    EXPECT_EQ(0u, weight->expansionMemoRetainedStatesForTests(segment));
    EXPECT_EQ(MemPool::STATIC_BUFFER_SIZE,
              weight->expansionMemoPoolBytesForTests(segment));
    EXPECT_FALSE(supplier->fillExpansionMemo(buildContext));
    auto* scorer = supplier->resolve(ti.pool, buildContext)->build(ti.pool);
    ASSERT_NE(nullptr, dynamic_cast<MultiTermQuery::Scorer*>(scorer));
    for (int32_t doc = 0; doc < numTerms; doc++) EXPECT_EQ(doc, scorer->next());
    EXPECT_EQ(PostingsReader::END, scorer->next());
  }

  // Spilling other budgets must preserve the original plan's retained states.
  EXPECT_FALSE(supplier->fillExpansionMemo(retainedContext));
  auto* retained = retainedPlan->build(ti.pool);
  ASSERT_NE(nullptr, dynamic_cast<UnionHeapScorer*>(retained));
  for (int32_t doc = 0; doc < numTerms; doc++) EXPECT_EQ(doc, retained->next());
  EXPECT_EQ(PostingsReader::END, retained->next());
}

// AUTO gathers the lists at once for a consumer that is known to ask for as
// many windows as cost the same through cursors. Whatever others say can be
// wrong, so the cursors serve a number of windows and no more.
TEST_F(MultiTermScorerModesTest, cursorsGiveWayToTheGatheredUnion) {
  constexpr int32_t maxDoc = 500000;
  constexpr int32_t stride = 3500;
  std::map<int32_t, std::string> docs;
  for (int32_t t = 0; t < 80; t++) {
    for (int32_t doc = t; doc < maxDoc; doc += stride) append(docs, doc, std::format("q{}", t));
    for (int32_t doc = t; t < 2 && doc < maxDoc; doc += 8 * stride) append(docs, doc, std::format("r{}", t));
  }
  append(docs, maxDoc - 1, "last");
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, docs);
  auto& segment = ti.reader->segments()[0];

  ScorerModeGuard guard(ScorerMode::AUTO);
  enum Gathered { AT_ONCE, LATER, NEVER };
  auto expectGathered = [&](Gathered expected, std::string_view prefix, std::vector<int32_t> candidates = {},
                            int64_t prefixSpan = Query::PlanContext{}.prefixSpan, size_t maxBytes = 0,
                            bool uncertain = false) {
    SCOPED_TRACE(std::format("{} {} {}", prefix, candidates.size(), prefixSpan));
    RequestMemTracker memory(maxBytes);
    google::protobuf::Arena arena;
    auto* planning = luxir::arenaCreate<Query::PlanningContext>(
        arena, ti.pool, *ti.reader, Query::PlanningContext::Limits{}, nullptr,
        FilterKeyContext{}, nullptr, &memory);
    PrefixQuery query("body_w", prefix);
    auto* weight = (MultiTermQuery::Weight*) query.createWeight(
        *Query::Context::create(&arena, *planning), Query::NEED_SCORES | Query::ALLOW_PRUNING);
    auto* supplier = weight->scorerSupplier(ti.pool, segment);
    auto context = supplier->makePlanContext(
        Query::Demand::fromLeadCost(candidates.empty() ? maxDoc : (int64_t) candidates.size()));
    context.prefixSpan = prefixSpan;
    context.prefixUncertain = uncertain;
    supplier->fillExpansionMemo(context);
    EXPECT_EQ(expected == AT_ONCE ? Query::ClauseShape::DIRECT : Query::ClauseShape::NONE,
              supplier->describeScorer(context).windowFillClause);
    EXPECT_EQ(0u, memory.peak());  // A plan that is only described takes none.

    auto* scorer = supplier->resolve(ti.pool, context)->build(ti.pool);
    if (prefix == "none") {
      EXPECT_EQ(nullptr, scorer);
      EXPECT_EQ(0u, memory.peak());
      return;
    }
    auto usesBitset = [&]() { return weight->expansionMemoUsesBitsetForTests(segment); };
    EXPECT_EQ(expected == AT_ONCE, usesBitset());
    EXPECT_EQ(expected == AT_ONCE, dynamic_cast<UnionLazyScorer*>(scorer) == nullptr);
    for (int32_t doc : candidates) {
      auto found = std::ranges::find_if(docs.lower_bound(doc), docs.end(),
                                        [&](const auto& entry) { return entry.second.contains(prefix); });
      EXPECT_EQ(found == docs.end() ? PostingsReader::END : found->first, scorer->advance(doc));
    }
    for (const auto& [doc, body] : docs) {
      if (candidates.empty() && body.contains(prefix)) { EXPECT_EQ(doc, scorer->next()); }
    }
    if (candidates.empty()) { EXPECT_EQ(PostingsReader::END, scorer->next()); }
    EXPECT_EQ(expected != NEVER, usesBitset());
    EXPECT_EQ(expected != NEVER ? RAMBitDocSet::ramBytesForSize(maxDoc) : 0, memory.peak());
  };
  expectGathered(AT_ONCE, "q", {}, maxDoc);
  // Says nothing, or what a filter can make wrong, or too little, and then
  // reads everything.
  expectGathered(LATER, "q");
  expectGathered(LATER, "q", {}, maxDoc, 0, true);
  expectGathered(LATER, "q", {}, 2 * DocsEnumMeta::L1_DOCS);
  // Has few docs to look up.
  expectGathered(NEVER, "q", {1000, 100000, 200000, 300000, 400000}, maxDoc);
  expectGathered(NEVER, "r", {}, maxDoc);
  expectGathered(NEVER, "none", {}, maxDoc);
  // Without the memory for a bitset the cursors do.
  expectGathered(NEVER, "q", {}, maxDoc, 1);
  expectGathered(NEVER, "q", {}, maxDoc / 2, 1);

  // Many consumers that look up few docs share the windows.
  Query::Context context(ti.pool, *ti.reader);
  PrefixQuery query("body_w", "q");
  auto* weight = (MultiTermQuery::Weight*) query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  auto* supplier = weight->scorerSupplier(ti.pool, segment);
  int32_t scorers = 0;
  for (; !weight->expansionMemoUsesBitsetForTests(segment); scorers++) {
    ASSERT_LT(scorers, 100);
    auto planContext = supplier->makePlanContext(Query::Demand::fromLeadCost(5));
    auto* scorer = supplier->resolve(ti.pool, planContext)->build(ti.pool);
    for (int32_t doc = 7000; doc < maxDoc; doc += 100 * 1000) EXPECT_EQ(docs.lower_bound(doc)->first, scorer->advance(doc));
  }
  EXPECT_GT(scorers, 1);
}

// The unions of a conjunction are planned with room for the bitset of each, and
// one of them does not get it.
TEST_F(MultiTermScorerModesTest, conjunctionWithRoomForOneBitset) {
  constexpr int32_t maxDoc = 200000;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    std::string body = doc % 3 == 0 ? "other" : "third";
    if (doc % 7 == 0) body += std::format(" q{}", doc / 7 % 200);
    if (doc % 5 == 0) body += std::format(" r{}", doc / 5 % 200);
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", body));
  }
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  auto run = [&](bool nested, int32_t bitsets) {
    forcedRequestMemoryMaxBytes = 0;
    auto name = std::format("room{}{}", nested, bitsets);
    CollectionHelper helper(name);
    EXPECT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    forcedRequestMemoryMaxBytes = (size_t) bitsets * RAMBitDocSet::ramBytesForSize(maxDoc) * 3 / 2;
    SkipStatsGuard stats;
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection(name).topDocs("q").fields({"id"}).getScores().limit(1000);
    auto& mr = top.mr();
    auto other = qb::match(mr, "body_w", "other");
    auto q = qb::prefix(mr, "body_w", "q");
    auto r = qb::prefix(mr, "body_w", "r");
    top.rawQuery() = nested ? qb::boolean(mr, {other, qb::boolean(mr, {}, {q, r})}, {})
                            : qb::boolean(mr, {other}, {q, r}, {}, {}, 1);
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->toString();
    EXPECT_EQ(bitsets, SkipStats::multitermUnionBuilds);
    return req->toString();
  };
  for (bool nested : {false, true}) EXPECT_EQ(run(nested, 2), run(nested, 1)) << nested;
}

// The docs of a small bucket lead the union, however many hits are asked for.
TEST_F(MultiTermScorerModesTest, smallBucketKeepsTheCursors) {
  constexpr int32_t maxDoc = 60000;
  CollectionHelper helper;
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    std::string body = doc % 10 == 0 ? "q" + std::to_string(doc / 10 % 20) : "other";
    if (doc == 400 || doc == 20000 || doc == 20001) body += " rare";
    helper.index(flatdoc("id", std::to_string(doc), "body_w", body, "cat_s", "a"),
                 doc == maxDoc - 1 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT);
  }
  SkipStatsGuard stats;
  auto req = localReq(helper.getSearchEngine());
  auto& all = req->collection("main").topDocs("all").matchQuery("body_w", "rare").limit(0);
  auto& top = all.facet("cat", "cat_s").topDocs("top").fields({"id"}).limit(1000);
  top.rawQuery() = qb::prefix(top.mr(), "body_w", "q");
  req->execute();
  ASSERT_OK(req);
  const auto& facet = std::get<api::FacetResult>(req->docList("all")->ops.at("cat")->kind);
  const auto& tops = std::get<api::ArrVal>(facet.ops.at("top")->kind).v;
  EXPECT_EQ(2u, std::get<api::ColStr>(tops[0].docList()->columns.find("id")->kind).v.size());
  EXPECT_EQ(0, SkipStats::multitermUnionBuilds);
}

// A score floor above the constant leaves no window, also not for the doc that
// the scorer is on.
TEST_F(MultiTermScorerModesTest, exhaustedUnionFillsNoWindow) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, {{3, "qa"}, {70, "qb"}, {130, "qa"}, {200, "other"}});
  for (ScorerMode mode : {ScorerMode::FORCE_EAGER, ScorerMode::FORCE_WINDOWED, ScorerMode::FORCE_HEAP}) {
    ScorerModeGuard guard(mode);
    Query::Context context(ti.pool, *ti.reader);
    PrefixQuery query("body_w", "q");
    auto* weight = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
    auto* scorer = weight->createScorer(ti.pool, ti.reader->segments()[0]);
    EXPECT_EQ(70, scorer->advance(5));
    scorer->setMinCompetitiveScore(2.0f);
    std::array<uint64_t, 3> bits{};
    scorer->fillWindowBits(bits, 0, 192);
    EXPECT_EQ((std::array<uint64_t, 3>{}), bits);
    EXPECT_EQ(PostingsReader::END, scorer->next());
  }
}

// All consumers of an expansion read one set, which is charged once and goes
// with the segment.
TEST_F(MultiTermScorerModesTest, consumersShareOneSet) {
  constexpr int32_t maxDoc = 20000;
  TestIndex ti;
  TestField field(ti, "body_w");
  std::map<int32_t, std::string> docs;
  for (int32_t doc = 0; doc < maxDoc; doc += 1 + doc % 3) docs[doc] = "q" + std::to_string(doc % 2);
  docs[maxDoc - 1] = "other";
  buildCorpus(field, docs);
  auto& segment = ti.reader->segments()[0];

  RequestMemTracker tracker(0);
  google::protobuf::Arena arena;
  auto* planning = luxir::arenaCreate<Query::PlanningContext>(
      arena, ti.pool, *ti.reader, Query::PlanningContext::Limits{}, nullptr,
      FilterKeyContext{}, nullptr, &tracker);
  PrefixQuery prefix("body_w", "q");
  auto* weight = (MultiTermQuery::Weight*) prefix.createWeight(
      *Query::Context::create(&arena, *planning), Query::NEED_SCORES);
  auto read = [&](Query::Scorer* scorer) {
    auto* eager = dynamic_cast<MultiTermQuery::Scorer*>(scorer);
    EXPECT_NE(nullptr, eager);
    for (const auto& [doc, text] : docs) {
      if (text != "other") { EXPECT_EQ(doc, scorer->next()); }
    }
    EXPECT_EQ(PostingsReader::END, scorer->next());
    return eager->bitWordsForTests();
  };
  for (int round = 0; round < 2; round++) {
    auto* words = read(weight->createScorer(ti.pool, segment));
    EXPECT_TRUE(weight->expansionMemoUsesBitsetForTests(segment));
    EXPECT_EQ(words, read(weight->createScorer(ti.pool, segment)));
    EXPECT_EQ(RAMBitDocSet::ramBytesForSize(maxDoc), tracker.bytes());
    weight->releaseSegmentState(segment);
    EXPECT_EQ(0u, tracker.bytes());
  }
}

TEST_F(MultiTermScorerModesTest, randomListsMatchTheEagerUnion) {
  for (int32_t maxDoc : {150, 5000, 50000}) {
    SCOPED_TRACE(maxDoc);
    auto below = [&](int32_t bound) { return (int32_t) (random() % bound); };
    std::map<int32_t, std::string> docs;
    int32_t terms = 1 + below(maxDoc < 50000 ? 300 : 80);
    for (int32_t t = 0; t < terms; t++) {
      // One doc, a list without a full block, or a longer one.
      int32_t kind = below(8);
      int32_t length = kind < 4 ? 1 : kind < 7 ? 2 + below(126) : 128 + below(1000);
      int32_t stride = 1 + below(1 + 2 * maxDoc / length);
      std::string term(1, "pqr"[below(3)]);
      term += std::to_string(t);
      for (int32_t doc = below(maxDoc); doc < maxDoc && length > 0; doc += 1 + below(stride), length--) {
        append(docs, doc, term);
      }
    }
    append(docs, maxDoc - 1, "last");
    TestIndex ti;
    TestField field(ti, "body_w");
    buildCorpus(field, docs);
    expectModeParity(ti);
    for (int32_t i = 0; i < 6; i++) {
      DrivePattern pattern{below(5), below(maxDoc)};
      EXPECT_EQ(collectDocs(ti, ScorerMode::FORCE_EAGER, pattern),
                collectDocs(ti, ScorerMode::AUTO, pattern))
          << pattern.nextSteps << " " << pattern.stride;
    }
    std::vector<int32_t> brute;
    for (const auto& [doc, body] : docs) {
      if (body.starts_with("q") || body.contains(" q")) brute.push_back(doc);
    }
    EXPECT_EQ(brute, collectDocs(ti, ScorerMode::AUTO, {0, 0}));
  }
}

// A supplier driven by few candidates keeps the lazy union;
// unscored and non-pruning contexts stay eager.
TEST_F(MultiTermScorerModesTest, drivenSupplierSelection) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());

  struct Expect {
    int32_t flags;
    bool lazy;
  };
  for (auto [flags, lazy] :
       {Expect{Query::NEED_SCORES | Query::ALLOW_PRUNING, true},
        Expect{Query::NEED_SCORES, false},
        Expect{0, false}}) {
    ScorerModeGuard guard(ScorerMode::AUTO);
    auto g = ti.pool.rewindScopeGuard();
    PrefixQuery pq("body_w", "q");
    Query::Context ctx(ti.pool, *ti.reader);
    auto* weight = pq.createWeight(ctx, flags);
    auto* supplier =
        weight->scorerSupplier(ti.pool, ctx.topReader.segments()[0]);
    ASSERT_NE(supplier, nullptr);
    auto* scorer = buildScorerForTests(
        ti.pool, *supplier, 1);
    ASSERT_NE(scorer, nullptr);
    EXPECT_EQ(lazy, dynamic_cast<UnionLazyScorer*>(scorer) != nullptr)
        << "flags=" << flags;
    EXPECT_EQ(!lazy, dynamic_cast<MultiTermQuery::Scorer*>(scorer) != nullptr)
        << "flags=" << flags;
  }
}

TEST_F(MultiTermScorerModesTest, supplierScorerShapes) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, {{0, "qalpha"}, {1, "qbeta"}, {2, "other"}});

  auto guard = ti.pool.rewindScopeGuard();
  auto& segment = ti.reader->segments()[0];
  Query::Context context(ti.pool, *ti.reader);
  Query::PlanContext buildContext{
      .demand = Query::Demand::fromLeadCost(1),
  };

  TermQuery presentTerm("body_w", "qalpha");
  auto* presentWeight = presentTerm.createWeight(context, 0);
  auto* presentSupplier = presentWeight->scorerSupplier(ti.pool, segment);
  ASSERT_NE(nullptr, presentSupplier);
  expectTermShape(presentSupplier->describeScorer(buildContext),
                  Query::MatchState::NONEMPTY);

  TermQuery missingTerm("body_w", "missing");
  auto* missingWeight = missingTerm.createWeight(context, 0);
  auto* missingSupplier = missingWeight->scorerSupplier(ti.pool, segment);
  ASSERT_NE(nullptr, missingSupplier);
  expectTermShape(missingSupplier->describeScorer(buildContext),
                  Query::MatchState::EMPTY);

  DocSetBuilder docsBuilder(segment.maxDoc());
  docsBuilder.add(1);
  auto docs = docsBuilder.build();
  QueryPrep::DocSetSupplier docsSupplier(docs.get(), segment);
  expectDocSetShape(docsSupplier.describeScorer(buildContext),
                    Query::MatchState::NONEMPTY);
  QueryPrep::DocSetSupplier nullDocsSupplier(nullptr, segment);
  expectDocSetShape(nullDocsSupplier.describeScorer(buildContext),
                    Query::MatchState::EMPTY);
  DocSetBuilder emptyBuilder(segment.maxDoc());
  auto emptyDocs = emptyBuilder.build();
  QueryPrep::DocSetSupplier emptyDocsSupplier(emptyDocs.get(), segment);
  expectDocSetShape(emptyDocsSupplier.describeScorer(buildContext),
                    Query::MatchState::EMPTY);

  // Weights of one query share its expansions, so each query needs its own
  // address for the lifetime of the context.
  std::deque<PrefixQuery> prefixes;
  struct ModeShape {
    ScorerMode mode;
    Query::ClauseShape windowFillClause;
  };
  for (auto [mode, windowFillClause] : {
           // AUTO may overflow retained state into the eager fill-capable
           // scorer, so its fill answer is open rather than a definite NONE.
           ModeShape{ScorerMode::AUTO, Query::ClauseShape::UNKNOWN},
           ModeShape{ScorerMode::FORCE_EAGER, Query::ClauseShape::DIRECT},
           ModeShape{ScorerMode::FORCE_WINDOWED, Query::ClauseShape::NONE},
           ModeShape{ScorerMode::FORCE_HEAP, Query::ClauseShape::NONE}}) {
    ScorerModeGuard modeGuard(mode);
    PrefixQuery& prefix = prefixes.emplace_back("body_w", "q");
    auto* prefixWeight = prefix.createWeight(
        context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
    auto* prefixSupplier = prefixWeight->scorerSupplier(ti.pool, segment);
    ASSERT_NE(nullptr, prefixSupplier);
    expectMultiTermShape(
        prefixSupplier->describeScorer(
            MultiTermQuery::Weight::scorerBuildContext(1)),
        Query::MatchState::UNKNOWN, windowFillClause);

    Query::PlanContext modeContext =
        MultiTermQuery::Weight::scorerBuildContext(1);
    EXPECT_TRUE(prefixSupplier->fillExpansionMemo(modeContext));
    // AUTO gathers short lists, and there are no others here.
    Query::ClauseShape resolvedWindowFill =
        mode == ScorerMode::FORCE_EAGER || mode == ScorerMode::AUTO
        ? Query::ClauseShape::DIRECT
        : Query::ClauseShape::NONE;
    expectMultiTermShape(
        prefixSupplier->describeScorer(modeContext),
        Query::MatchState::NONEMPTY, resolvedWindowFill);
    EXPECT_FALSE(prefixSupplier->fillExpansionMemo(modeContext));
  }

  {
    DenseFillGuard denseFillGuard(true);
    ScorerModeGuard modeGuard(ScorerMode::FORCE_EAGER);
    PrefixQuery& prefix = prefixes.emplace_back("body_w", "q");
    auto* prefixWeight = prefix.createWeight(context, 0);
    auto* prefixSupplier = prefixWeight->scorerSupplier(ti.pool, segment);
    ASSERT_NE(nullptr, prefixSupplier);
    expectMultiTermShape(
        prefixSupplier->describeScorer(
            MultiTermQuery::Weight::scorerBuildContext(1)),
        Query::MatchState::UNKNOWN, Query::ClauseShape::NONE);
  }

  PrefixQuery emptyPrefix("body_w", "z");
  auto* emptyPrefixWeight = emptyPrefix.createWeight(context, 0);
  auto* emptyPrefixSupplier =
      emptyPrefixWeight->scorerSupplier(ti.pool, segment);
  ASSERT_NE(nullptr, emptyPrefixSupplier);
  expectMultiTermShape(emptyPrefixSupplier->describeScorer(buildContext),
                       Query::MatchState::UNKNOWN,
                       Query::ClauseShape::DIRECT);
  EXPECT_TRUE(emptyPrefixSupplier->fillExpansionMemo(buildContext));
  expectMultiTermShape(emptyPrefixSupplier->describeScorer(buildContext),
                       Query::MatchState::EMPTY,
                       Query::ClauseShape::DIRECT);

  PrefixQuery absentField("missing_w", "q");
  auto* absentWeight = absentField.createWeight(context, 0);
  auto* absentSupplier = absentWeight->scorerSupplier(ti.pool, segment);
  ASSERT_NE(nullptr, absentSupplier);
  expectMultiTermShape(absentSupplier->describeScorer(buildContext),
                       Query::MatchState::EMPTY,
                       Query::ClauseShape::DIRECT);
}

TEST_F(MultiTermScorerModesTest,
       expansionMemoReusedAcrossSuppliersAndScorerBuilds) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, {{0, "qalpha"}, {1, "qbeta"}, {2, "other"}});

  auto run = [&](size_t maxStates) {
    StateBudgetGuard stateBudget(
        maxStates * sizeof(TermsEnum::PostingsState));
    auto guard = ti.pool.rewindScopeGuard();
    auto& segment = ti.reader->segments()[0];
    Query::Context context(ti.pool, *ti.reader);
    PrefixQuery prefix("body_w", "q");
    auto* weight = dynamic_cast<MultiTermQuery::Weight*>(
        prefix.createWeight(context, 0));
    ASSERT_NE(weight, nullptr);
    Query::PlanContext buildContext =
        MultiTermQuery::Weight::scorerBuildContext(1);

    SkipStatsGuard statsGuard;
    auto* firstSupplier = weight->scorerSupplier(ti.pool, segment);
    ASSERT_NE(firstSupplier, nullptr);
    firstSupplier->describeScorer(buildContext);
    firstSupplier->describeScorer(buildContext);
    EXPECT_EQ(0, SkipStats::multitermExpansions);
    EXPECT_TRUE(firstSupplier->fillExpansionMemo(buildContext));
    EXPECT_TRUE(weight->expansionMemoUsesBitsetForTests(segment));
    EXPECT_EQ(0u, weight->expansionMemoRetainedStatesForTests(segment));
    auto* first = dynamic_cast<MultiTermQuery::Scorer*>(
        buildScorerForTests(ti.pool, *firstSupplier, 1));
    ASSERT_NE(first, nullptr);

    auto* secondSupplier = weight->scorerSupplier(ti.pool, segment);
    ASSERT_NE(secondSupplier, nullptr);
    EXPECT_FALSE(secondSupplier->fillExpansionMemo(buildContext));
    auto* second = dynamic_cast<MultiTermQuery::Scorer*>(
        buildScorerForTests(ti.pool, *secondSupplier, 1));
    ASSERT_NE(second, nullptr);
    auto* third = dynamic_cast<MultiTermQuery::Scorer*>(
        weight->createScorer(ti.pool, segment));
    ASSERT_NE(third, nullptr);

    EXPECT_EQ(first->bitWordsForTests(), second->bitWordsForTests());
    EXPECT_EQ(first->bitWordsForTests(), third->bitWordsForTests());
    for (auto* scorer : {first, second, third}) {
      EXPECT_EQ(0, scorer->next());
      EXPECT_EQ(1, scorer->next());
      EXPECT_EQ(PostingsReader::END, scorer->next());
    }
    EXPECT_EQ(1, SkipStats::multitermExpansions);
  };

  run(2);
  run(0);
}

TEST_F(MultiTermScorerModesTest,
       eagerBulkPlansKeepBudgetAndIndependentCounts) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());
  auto& segment = ti.reader->segments()[0];
  RAMBitDocSet filter(segment.maxDoc());
  for (int32_t doc = 0; doc < segment.maxDoc(); doc += 3) {
    filter.mutableBits().set(doc);
  }

  for (size_t maxStates : {0u, 1000u}) {
    auto guard = ti.pool.rewindScopeGuard();
    Query::Context context(ti.pool, *ti.reader);
    PrefixQuery prefix("body_w", "q");
    auto* weight = (MultiTermQuery::Weight*) prefix.createWeight(
        context, Query::NEED_SCORES, 3.5f);
    auto* supplier = weight->scorerSupplier(ti.pool, segment);
    SkipStatsGuard stats;
    auto makePlan = [&](Query::ExecutionUse use) {
      StateBudgetGuard budget(maxStates * sizeof(TermsEnum::PostingsState));
      return supplier->planBulk(use, {});
    };
    auto plan = makePlan(Query::ExecutionUse::COUNT_WINDOWS);
    EXPECT_EQ(0, SkipStats::multitermExpansions);
    ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
    EXPECT_FALSE(plan.hasConstantCount());
    auto* bulk = supplier->buildBulk(ti.pool, plan);
    ASSERT_NE(nullptr, bulk);
    EXPECT_TRUE(weight->expansionMemoUsesBitsetForTests(segment));
    EXPECT_EQ(maxStates == 0, weight->expansionMemoRetainedStatesForTests(segment) == 0);
    EXPECT_TRUE(bulk->willCountDense());
    EXPECT_EQ(3000, countMatchesWindowed(bulk, nullptr, nullptr, segment.maxDoc()));
    EXPECT_GT(SkipStats::countBulkFillWordBlocks, 0);

    auto secondPlan = makePlan(Query::ExecutionUse::MATCH_WINDOWS);
    auto* second = supplier->buildBulk(ti.pool, secondPlan);
    ASSERT_NE(nullptr, second);
    DocSetBuilder builder(segment.maxDoc());
    EXPECT_EQ(1000, countMatchesWindowed(second, &filter, &builder, segment.maxDoc()));
    auto docs = builder.build();
    ASSERT_EQ(1000, docs->card());
    for (int32_t doc = 0; doc < segment.maxDoc(); doc++) {
      EXPECT_EQ(doc % 3 == 0, docs->get(doc));
    }
    auto* scored = supplier->buildBulk(
        ti.pool, makePlan(Query::ExecutionUse::SCORED_WINDOWS));
    ScoreWindow window;
    scored->scoreNextWindow(window, nullptr, 0, segment.maxDoc(), 3.0f);
    ASSERT_GT(window.size, 0);
    for (int32_t i = 0; i < window.size; i++) {
      EXPECT_EQ(i, window.docs[(size_t) i]);
      EXPECT_FLOAT_EQ(3.5f, window.scores[(size_t) i]);
    }
    EXPECT_EQ(1, SkipStats::multitermExpansions);
  }
}

TEST_F(MultiTermScorerModesTest, bulkPlanningPreservesLazyAndConstraintContracts) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, {{0, "qalpha qbeta"}, {1, "other"}});
  Query::Context context(ti.pool, *ti.reader);
  PrefixQuery prefix("body_w", "q");
  auto& segment = ti.reader->segments()[0];
  SkipStatsGuard stats;
  auto* lazy = prefix.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING)
      ->scorerSupplier(ti.pool, segment);
  EXPECT_EQ(Query::ScorerSupplier::BulkAnswer::NO,
            lazy->planBulk(Query::ExecutionUse::SCORED_WINDOWS, {}).available);
  auto* eager = prefix.createWeight(context, 0)->scorerSupplier(ti.pool, segment);
  for (bool constant : {false, true}) {
    Query::ScorerSupplier::BulkScorerContext constraints;
    constraints.requireConstantCount = constant;
    constraints.requireFilterConsumption = !constant;
    auto plan = eager->planBulk(Query::ExecutionUse::COUNT_WINDOWS, constraints);
    EXPECT_EQ(Query::ScorerSupplier::BulkAnswer::NO, plan.available);
    EXPECT_FALSE(plan.hasConstantCount());
  }
  EXPECT_EQ(0, SkipStats::multitermExpansions);
}

TEST_F(MultiTermScorerModesTest, emptyExpansionKeepsFilterOnlyBulkValid) {
  if (LuxirTest::cachedStorage()) GTEST_SKIP() << "cached terms plan no bulk before they are read";
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, {{0, "qalpha"}, {1, "other"}});
  for (std::string_view name : {"body_w", "missing_w"}) {
    auto guard = ti.pool.rewindScopeGuard();
    Query::Context context(ti.pool, *ti.reader);
    PrefixQuery prefix(name, "absent");
    Query* filters[] = {&prefix};
    BooleanQuery query({}, {}, {}, filters);
    auto& segment = context.topReader.segments()[0];
    auto* supplier = query.createWeight(context, 0)->scorerSupplier(ti.pool, segment);
    auto plan = supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, {});
    ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
    auto* bulk = supplier->buildBulk(ti.pool, plan);
    ASSERT_NE(nullptr, bulk);
    EXPECT_EQ(0, countMatchesWindowed(bulk, nullptr, nullptr, segment.maxDoc()));
  }
}

TEST_F(MultiTermScorerModesTest,
       supplierCostStaysMaxDocUntilExpansionMemoIsFilled) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, {{0, "rare_a"}, {1, "other"}, {2, "rare_b"}});

  auto guard = ti.pool.rewindScopeGuard();
  auto& segment = ti.reader->segments()[0];
  Query::Context context(ti.pool, *ti.reader);
  PrefixQuery prefix("body_w", "rare_");
  auto* weight = prefix.createWeight(context, 0);
  auto* supplier = weight->scorerSupplier(ti.pool, segment);
  ASSERT_NE(supplier, nullptr);

  SkipStatsGuard statsGuard;
  EXPECT_EQ(segment.maxDoc(), supplier->cost());
  EXPECT_EQ(0, SkipStats::multitermExpansions);
  EXPECT_TRUE(supplier->fillExpansionMemo(
      MultiTermQuery::Weight::scorerBuildContext(segment.maxDoc())));
  EXPECT_EQ(2, supplier->cost());
  EXPECT_EQ(1, SkipStats::multitermExpansions);
}

TEST_F(MultiTermScorerModesTest,
       truthfulCostMakesRareMultiTermLeadCommonTermConjunction) {
  constexpr int32_t maxDoc = 1000;
  TestIndex ti;
  TestField field(ti, "body_w");
  field.startIndexing();
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    std::string body = "common";
    if (doc == 100) body += " rare_a";
    if (doc == 700) body += " rare_b";
    field.add(doc, body);
  }
  ti.flush();
  field.startReading();

  struct Run {
    int64_t count;
    int64_t advanceCalls;
    int64_t sparseFallbacks;
    int64_t denseWindows;
    std::unique_ptr<DocSet> docs;
  };
  auto run = [&](bool disableTruthfulCost) {
    TruthfulCostGuard costGuard(disableTruthfulCost);
    auto poolGuard = ti.pool.rewindScopeGuard();
    Query::Context context(ti.pool, *ti.reader);
    TermQuery common("body_w", "common");
    PrefixQuery rare("body_w", "rare_");
    std::array<Query*, 2> mandatory = {&common, &rare};
    BooleanQuery query(mandatory, {}, {}, {});
    auto* weight = query.createWeight(context, 0);
    auto& segment = context.topReader.segments()[0];

    SkipStatsGuard statsGuard;
    auto* supplier = weight->scorerSupplier(ti.pool, segment);
    EXPECT_NE(supplier, nullptr);
    auto* bulk = supplier == nullptr
        ? nullptr : supplier->bulkScorer(ti.pool);
    EXPECT_NE(bulk, nullptr);
    int64_t count = 0;
    DocSetBuilder docsBuilder(segment.maxDoc());
    int32_t next = bulk == nullptr
        ? PostingsReader::END
        : bulk->countNextWindow(
            count, &docsBuilder, nullptr, 0, segment.maxDoc());
    EXPECT_EQ(PostingsReader::END, next);
    auto docs = docsBuilder.build();
    EXPECT_EQ(count, docs->card());
    return Run{
      count,
      SkipStats::advanceCalls,
      SkipStats::conjCountFallbacks,
      SkipStats::conjDenseCountWindows,
      std::move(docs),
    };
  };

  Run maxDocCostOracle = run(true);
  Run truthfulCost = run(false);
  EXPECT_EQ(2, maxDocCostOracle.count);
  EXPECT_EQ(maxDocCostOracle.count, truthfulCost.count);
  EXPECT_EQ(1, maxDocCostOracle.sparseFallbacks);
  EXPECT_EQ(maxDocCostOracle.sparseFallbacks,
            truthfulCost.sparseFallbacks);
  EXPECT_EQ(0, maxDocCostOracle.denseWindows);
  EXPECT_EQ(maxDocCostOracle.denseWindows, truthfulCost.denseWindows);
  EXPECT_LT(truthfulCost.advanceCalls, maxDocCostOracle.advanceCalls);
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    EXPECT_EQ(maxDocCostOracle.docs->get(doc), truthfulCost.docs->get(doc));
  }
  EXPECT_TRUE(truthfulCost.docs->get(100));
  EXPECT_TRUE(truthfulCost.docs->get(700));
}

TEST_F(MultiTermScorerModesTest, eagerWindowFillCopiesUnalignedMaskedRange) {
  constexpr int32_t maxDoc = 192;
  uint64_t words[FixedBitSet::sizeInWords(maxDoc)] = {};
  FixedBitSet bits(words, maxDoc);
  for (int32_t doc : {0, 60, 61, 63, 64, 65, 92, 124, 125, 126,
                      127, 128, 137, 138, 139, 190}) {
    bits.set(doc);
  }

  DenseFillGuard denseFillGuard(false);
  MultiTermQuery::Scorer scorer(bits, maxDoc, 1.0f);
  EXPECT_EQ(nullptr, scorer.windowFilterProbeDocsEnum());

  constexpr int32_t windowStart = 61;
  constexpr int32_t windowEnd = 139;
  uint64_t windowWords[2] = {1ULL << 5, 0};
  scorer.fillWindowBits(windowWords, windowStart, windowEnd);

  for (int32_t relative = 0; relative < 128; relative++) {
    bool expected = relative == 5
        || (relative < windowEnd - windowStart
            && bits.get(windowStart + relative));
    EXPECT_EQ(expected,
              (windowWords[relative >> 6] & (1ULL << (relative & 63))) != 0)
        << "relative=" << relative;
  }

}

TEST_F(MultiTermScorerModesTest, unionFillKeepsFirstDocOfInnerWindow) {
  constexpr int32_t start = 61;
  constexpr int32_t boundary = start + DocsEnumMeta::L1_DOCS;
  constexpr int32_t end = boundary + 67;
  TestIndex index;
  TestField field(index, "body_w");
  buildCorpus(field, {{start, "qalpha"}, {boundary - 1, "qbeta"}, {boundary, "qalpha"},
                      {boundary + 17, "qbeta"}, {end, "qbeta"}});
  auto& segment = index.reader->segments().front();
  auto& postings = segment.postingsReader();
  TermsEnum terms(index.pool, postings, *postings.fieldInfo("body_w"));
  ASSERT_TRUE(terms.seek("qalpha"));
  auto alpha = terms.docsState();
  ASSERT_TRUE(terms.seek("qbeta"));
  std::array lists{DocsOnlyEnum(alpha), DocsOnlyEnum(terms.docsState())};
  std::array<uint64_t, UnionLazyScorer::WINDOW_WORDS> scratch;
  UnionLazyScorer scorer(lists, scratch, segment.maxDoc(), 1.0f);
  std::vector<uint64_t> bits((size_t)(end - start + 63) / 64);
  scorer.fillWindowBits(bits, start, end);
  for (int32_t doc = start; doc < end; doc++) {
    int32_t relative = doc - start;
    bool expected = doc == start || doc == boundary - 1 || doc == boundary || doc == boundary + 17;
    ASSERT_EQ(expected, (bits[(size_t)relative >> 6] >> (relative & 63) & 1) != 0) << doc;
  }
}

// firstDocLowerBound is a lower bound for every term and exact below the
// full-block threshold, across pulsed, tail, and packed postings.
TEST_F(MultiTermScorerModesTest, firstDocLowerBound) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());

  auto guard = ti.pool.rewindScopeGuard();
  auto* seg = field.currentSegment();
  TermsEnum te(guard.pool(), seg->postingsReader(), field.fieldInfo());
  int32_t pulsed = 0, tails = 0, packed = 0;
  while (te.nextTerm()) {
    auto state = te.postingsState();
    int32_t lowerBound = DocsOnlyEnum::firstDocLowerBound(state);
    DocsOnlyEnum docsEnum(state);
    int32_t first = docsEnum.nextDoc();
    ASSERT_NE(PostingsReader::END, first);
    ASSERT_LE(lowerBound, first) << (std::string_view) te.term();
    if (state.docsEnd == state.docsStart) {
      ASSERT_EQ(lowerBound, first) << (std::string_view) te.term();
      pulsed++;
    } else if (state.docFreq < Postings::DOCS_BLOCK_SIZE) {
      ASSERT_EQ(lowerBound, first) << (std::string_view) te.term();
      tails++;
    } else {
      ASSERT_EQ(0, lowerBound) << (std::string_view) te.term();
      packed++;
    }
  }
  // The corpus must actually cover all three classes, including the 127/128
  // docFreq boundary on either side of the tail rule.
  EXPECT_GT(pulsed, 0);
  EXPECT_GT(tails, 20);
  EXPECT_GT(packed, 5);
}

TEST_F(MultiTermScorerModesTest, releaseAndRefillSegmentState) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());
  auto& segment = ti.reader->segments()[0];
  for (auto mode : {ScorerMode::FORCE_HEAP, ScorerMode::FORCE_WINDOWED,
                    ScorerMode::FORCE_EAGER}) {
    SCOPED_TRACE((int)mode);
    ScorerModeGuard modeGuard(mode);
    Query::Context context(ti.pool, *ti.reader);
    PrefixQuery prefix("body_w", "q");
    auto* weight = (MultiTermQuery::Weight*)prefix.createWeight(
        context, Query::NEED_SCORES | Query::ALLOW_PRUNING, 2.5f);
    auto collect = [&]() {
      MemPool scratch;
      auto* scorer = weight->createScorer(scratch, segment);
      EXPECT_NE(nullptr, scorer);
      if (mode == ScorerMode::FORCE_HEAP) {
        EXPECT_NE(nullptr, dynamic_cast<UnionHeapScorer*>(scorer));
      }
      if (mode == ScorerMode::FORCE_WINDOWED) {
        EXPECT_NE(nullptr, dynamic_cast<UnionLazyScorer*>(scorer));
      }
      if (mode == ScorerMode::FORCE_EAGER) {
        EXPECT_NE(nullptr, dynamic_cast<MultiTermQuery::Scorer*>(scorer));
      }
      std::vector<std::pair<int32_t, float>> docs;
      if (scorer) {
        for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
          docs.emplace_back(doc, scorer->score());
        }
      }
      return docs;
    };
    auto expected = collect();
    ASSERT_FALSE(expected.empty());
    EXPECT_EQ(2.5f, expected.front().second);
    EXPECT_GT(weight->expansionMemoHeapBytesForTests(segment), 0u);
    auto arenaBytes = context.arena().SpaceUsed();
    uint64_t processRefills = multitermExpansionRefills.load(std::memory_order_relaxed);
    for (uint64_t cycle = 1; cycle <= 3; cycle++) {
      weight->releaseSegmentState(segment);
      weight->releaseSegmentState(segment);
      EXPECT_EQ(0u, weight->expansionMemoHeapBytesForTests(segment));
      EXPECT_EQ(expected, collect());
      EXPECT_EQ(arenaBytes, context.arena().SpaceUsed());
      EXPECT_EQ(cycle, weight->expansionRefillsForTests());
      EXPECT_EQ(processRefills + cycle, multitermExpansionRefills.load(std::memory_order_relaxed));
    }
    weight->releaseSegmentState(segment);
    auto matches = QueryPrep::materialize(*weight, segment, nullptr);
    EXPECT_EQ(expected.size(), matches->card());
    weight->releaseSegmentState(segment);
    EXPECT_EQ(0u, weight->expansionMemoHeapBytesForTests(segment));
    EXPECT_EQ(expected.size(), matches->card());
  }
}

TEST_F(MultiTermScorerModesTest, releaseCoversAllBudgetsAndEmptyExpansion) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());
  Query::Context context(ti.pool, *ti.reader);
  auto& segment = ti.reader->segments()[0];
  PrefixQuery prefix("body_w", "q");
  auto* weight = (MultiTermQuery::Weight*)prefix.createWeight(context, 0);
  MemPool scratch;
  auto* supplier = weight->scorerSupplier(scratch, segment);
  auto large = supplier->makePlanContext(Query::Demand::fromLeadCost(1));
  auto medium = large;
  medium.multiTermMaxLazyStateBytes /= 2;
  auto spilled = large;
  spilled.multiTermMaxLazyStateBytes = 0;
  for (auto build : {large, medium, spilled}) EXPECT_TRUE(supplier->fillExpansionMemo(build));
  auto* spillScorer = supplier->resolve(scratch, spilled)->build(scratch);
  ASSERT_NE(nullptr, spillScorer);
  int32_t count = 0;
  while (spillScorer->next() != PostingsReader::END) ++count;
  EXPECT_EQ(3000, count);
  weight->releaseSegmentState(segment);
  EXPECT_EQ(0u, weight->expansionMemoHeapBytesForTests(segment));
  for (auto build : {large, medium, spilled}) EXPECT_TRUE(supplier->fillExpansionMemo(build));
  EXPECT_EQ(3u, weight->expansionRefillsForTests());
  weight->releaseSegmentState(segment);

  PrefixQuery empty("body_w", "unmatched");
  auto* emptyWeight = (MultiTermQuery::Weight*)empty.createWeight(context, 0);
  auto* emptySupplier = emptyWeight->scorerSupplier(scratch, segment);
  EXPECT_TRUE(emptySupplier->fillExpansionMemo(large));
  EXPECT_FALSE(emptySupplier->fillExpansionMemo(large));
  EXPECT_EQ(Query::MatchState::EMPTY, emptySupplier->describeScorer(large).matchState);
  EXPECT_EQ(0, emptySupplier->cost());
  emptyWeight->releaseSegmentState(segment);
  EXPECT_EQ(Query::MatchState::UNKNOWN, emptySupplier->describeScorer(large).matchState);
  EXPECT_EQ(0, emptySupplier->cost());
  EXPECT_TRUE(emptySupplier->fillExpansionMemo(large));
  EXPECT_EQ(1u, emptyWeight->expansionRefillsForTests());
  EXPECT_EQ(nullptr, emptySupplier->resolve(scratch, large)->build(scratch));
}

TEST_F(MultiTermScorerModesTest, materializationDoesNotReleaseLiveHeapScorer) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());
  ScorerModeGuard mode(ScorerMode::FORCE_HEAP);
  Query::Context context(ti.pool, *ti.reader);
  auto& segment = ti.reader->segments()[0];
  PrefixQuery prefix("body_w", "q");
  auto* weight = (MultiTermQuery::Weight*)prefix.createWeight(
      context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  {
    auto release = scope_guard([&]() noexcept { weight->releaseSegmentState(segment); });
    MemPool scratch;
    auto* scorer = weight->createScorer(scratch, segment);
    ASSERT_NE(nullptr, dynamic_cast<UnionHeapScorer*>(scorer));
    EXPECT_EQ(0, scorer->next());
    auto matches = QueryPrep::materialize(*weight, segment, nullptr);
    int32_t count = 1;
    while (scorer->next() != PostingsReader::END) ++count;
    EXPECT_EQ(matches->card(), count);
    EXPECT_EQ(0u, weight->expansionRefillsForTests());
  }
  EXPECT_EQ(0u, weight->expansionMemoHeapBytesForTests(segment));
}

TEST_F(MultiTermScorerModesTest, wrapperReleasePreservesPreparedResults) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());
  Query::Context context(ti.pool, *ti.reader);
  auto& segment = ti.reader->segments()[0];
  PrefixQuery mandatory("body_w", "q"), optional("body_w", "qmid");
  PrefixQuery prohibited("body_w", "qlast"), filter("body_w", "qdense");
  std::array<Query*, 1> must{&mandatory}, should{&optional}, mustNot{&prohibited}, filters{&filter};
  BooleanQuery boolean(must, should, mustNot, filters, 1);
  ConstantScoreQuery constant(&boolean, 2.0f);
  ForcePrepareQuery force(&constant);
  ValueExprOptions options{ti.reader->schema().get(), {}};
  auto* program = ValueExprParser(options, context.arena()).parse("3.0");
  RescoreQuery rescore(&force, program, 3.0f);
  auto* weight = rescore.createWeight(context, Query::NEED_SCORES);
  Query::Weight::PrepareContext prepareContext{*ti.reader, {}, nullptr, nullptr};
  QueryPrep::PreparedSource source;
  source.weight = weight;
  source.setPrepared(weight->prepare(prepareContext));
  ASSERT_NE(nullptr, source.prepared);
  auto collect = [&](Query::SegmentSource& from) {
    MemPool scratch;
    std::vector<std::pair<int32_t, float>> docs;
    auto* scorer = QueryPrep::createScorer(scratch, segment, from);
    if (scorer) {
      for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
        docs.emplace_back(doc, scorer->score());
      }
    }
    return docs;
  };
  auto expected = collect(source.segmentSource());
  ASSERT_FALSE(expected.empty());
  EXPECT_EQ(3.0f, expected.front().second);
  uint64_t before = multitermExpansionRefills.load(std::memory_order_relaxed);
  source.prepared->releaseSegmentState(segment);
  EXPECT_EQ(expected, collect(source.segmentSource()));
  EXPECT_GT(multitermExpansionRefills.load(std::memory_order_relaxed), before);
  source.releaseSegmentState(segment);
  EXPECT_EQ(expected, collect(*weight));
  weight->releaseSegmentState(segment);
  EXPECT_EQ(expected, collect(source.segmentSource()));

  api::StatsResponse stats;
  std::pmr::monotonic_buffer_resource memory;
  gatherStats(*luxirNode, {}, stats, memory);
  EXPECT_EQ(multitermExpansionRefills.load(std::memory_order_relaxed), stats.multiterm_expansion_refills);
}

TEST_F(MultiTermScorerModesTest, exceptionalSegmentExitReleasesState) {
  TestIndex ti;
  TestField field(ti, "body_w");
  buildCorpus(field, mixedShapeDocs());
  Query::Context context(ti.pool, *ti.reader);
  auto& segment = ti.reader->segments()[0];
  PrefixQuery prefix("body_w", "q");
  auto* weight = (MultiTermQuery::Weight*)prefix.createWeight(context, 0);
  EXPECT_THROW({
    auto release = scope_guard([&]() noexcept { weight->releaseSegmentState(segment); });
    MemPool scratch;
    auto* supplier = weight->scorerSupplier(scratch, segment);
    supplier->resolve(scratch, supplier->makePlanContext(Query::Demand::fromLeadCost(1)));
    throw std::runtime_error("abandon resolved plan");
  }, std::runtime_error);
  EXPECT_EQ(0u, weight->expansionMemoHeapBytesForTests(segment));
  EXPECT_EQ(3000, QueryPrep::materialize(*weight, segment, nullptr)->card());
  EXPECT_EQ(1u, weight->expansionRefillsForTests());
}
