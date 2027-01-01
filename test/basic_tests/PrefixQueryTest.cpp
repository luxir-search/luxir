// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <random>
#include <ranges>

#include "test/LuxirTest.h"
#include "test/TestIndex.h"
#include "test/TestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/ParseContext.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/ProtobufQueryParser.h"
#include "luxir/query/QueryBuilder.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/query/TermQuery.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/Collector.h"

using namespace luxir;
using namespace luxir::test;

// Drive PrefixQuery::Weight::createScorer directly to assert per-segment doc ids.
class PrefixQueryTest : public LuxirTest {
protected:
  // Collect the docs a prefix query matches in one segment, in iteration order.
  std::vector<int32_t> prefixDocs(TestIndex& ti, std::string_view field,
                                  std::string_view prefix, int segOrd, int32_t flags = 0) {
    auto g = ti.pool.rewindScopeGuard();
    PrefixQuery pq(field, prefix);
    Query::Context ctx(ti.pool, *ti.reader);
    auto* weight = pq.createWeight(ctx, flags);
    Query::Scorer* scorer = weight->createScorer(ti.pool, ctx.topReader.segments()[segOrd]);
    std::vector<int32_t> docs;
    if (scorer != nullptr) {
      for (int32_t d = scorer->next(); d != PostingsReader::END; d = scorer->next()) {
        docs.push_back(d);
      }
    }
    return docs;
  }
};

using ScorerMode = MultiTermQuery::Weight::ScorerMode;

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

class SkipStatsGuard {
  bool savedEnabled;

public:
  SkipStatsGuard() : savedEnabled(SkipStats::enabled) {
    SkipStats::reset();
    SkipStats::enabled = true;
  }

  ~SkipStatsGuard() {
    SkipStats::enabled = savedEnabled;
    SkipStats::reset();
  }
};

static void buildSparsePrefixIndex(TestIndex& ti) {
  constexpr std::array<int32_t, 15> docs = {
      0, 2, 5, 127, 4095, 4096, 4100, 5000,
      8191, 8192, 9000, 12000, 16000, 18000, 20000};
  TestField field(ti, "foo_w");
  field.startIndexing();
  for (size_t i = 0; i < docs.size(); i++) {
    std::string body = "pre";
    body.push_back((char) ('a' + i));
    if ((i & 1) == 0) body.append(" common");
    field.add(docs[i], body);
  }
  ti.flush();
  field.startReading();
}

static std::vector<TopDocsCollector::ScoreDoc> runPrefixTopK(
    TestIndex& ti, int32_t k, ScorerMode mode, bool conjunction = false,
    bool allowPruning = true) {
  ScorerModeGuard guard(mode);
  PrefixQuery prefix("foo_w", "pre");
  TermQuery common("foo_w", "common");
  Query* required[] = {&prefix, &common};
  BooleanQuery both(required, {}, {}, {});
  Query& query = conjunction ? (Query&) both : (Query&) prefix;

  MemPool pool;
  Query::Context context(pool, *ti.reader);
  int32_t flags = Query::NEED_SCORES
      | (allowPruning ? Query::ALLOW_PRUNING : 0);
  auto* weight = query.createWeight(context, flags);
  TopDocsCollector collector(k);
  for (auto& segment : context.topReader.segments()) {
    auto* scorer = weight->createScorer(pool, segment);
    if (scorer != nullptr) {
      collectTopK(segment.ord, scorer, nullptr, nullptr, collector, allowPruning);
    }
  }
  auto sorted = collector.sort();
  return {sorted.begin(), sorted.end()};
}

static void expectSamePrefixTopK(
    std::span<const TopDocsCollector::ScoreDoc> expected,
    std::span<const TopDocsCollector::ScoreDoc> actual) {
  ASSERT_EQ(expected.size(), actual.size());
  for (size_t i = 0; i < expected.size(); i++) {
    EXPECT_EQ(expected[i].doc, actual[i].doc) << "rank=" << i;
    EXPECT_EQ(std::bit_cast<uint32_t>(expected[i].score),
              std::bit_cast<uint32_t>(actual[i].score)) << "rank=" << i;
  }
}

struct PrefixDecodeRun {
  std::vector<TopDocsCollector::ScoreDoc> docs;
  int64_t hits;
  int64_t blocks;
  int64_t wordBlocks;
};

static PrefixDecodeRun runPrefixDecode(
    TestIndex& ti, ScorerMode mode, bool allowPruning,
    bool conjunction = false, int64_t topCount = 10) {
  ScorerModeGuard modeGuard(mode);
  SkipStatsGuard statsGuard;
  PrefixQuery prefix("foo_w", "pre");
  TermQuery early("foo_w", "preearly");
  Query* required[] = {&prefix, &early};
  BooleanQuery both(required, {}, {}, {});
  Query& query = conjunction ? (Query&) both : (Query&) prefix;
  MemPool pool;
  Query::Context context(pool, *ti.reader);
  int32_t flags = Query::NEED_SCORES
      | (allowPruning ? Query::ALLOW_PRUNING : 0);
  auto* weight = query.createWeight(context, flags);
  TopDocsCollector collector(topCount);
  for (auto& segment : context.topReader.segments()) {
    auto* supplier = weight->scorerSupplier(pool, segment);
    auto* scorer = supplier == nullptr ? nullptr : buildScorerForTests(
        pool, *supplier, std::numeric_limits<int64_t>::max());
    if (scorer == nullptr) {
      ADD_FAILURE() << "prefix scorer missing";
      return {};
    }
    collectTopK(segment.ord, scorer, nullptr, nullptr, collector, allowPruning);
  }
  auto sorted = collector.sort();
  return {{sorted.begin(), sorted.end()}, collector.totalHits(),
          SkipStats::docBlocksDecoded, SkipStats::countBulkFillWordBlocks};
}

TEST_F(PrefixQueryTest, singleSegment) {
  TestIndex ti;
  TestField f(ti, "foo_w");
  f.startIndexing();
  f.add(0, "apple apricot");
  f.add(1, "banana");
  f.add(2, "apricot avocado");
  f.add(3, "cherry");
  f.add(4, "apple");
  ti.flush();
  f.startReading();

  using V = std::vector<int32_t>;
  // Several terms share the prefix; a doc matching two of them appears once.
  EXPECT_EQ(prefixDocs(ti, "foo_w", "ap", 0), (V{0, 2, 4}));
  EXPECT_EQ(prefixDocs(ti, "foo_w", "apr", 0), (V{0, 2}));
  EXPECT_EQ(prefixDocs(ti, "foo_w", "a", 0), (V{0, 2, 4}));
  EXPECT_EQ(prefixDocs(ti, "foo_w", "av", 0), (V{2}));
  EXPECT_EQ(prefixDocs(ti, "foo_w", "b", 0), (V{1}));
  // An exact full term is just a one-term prefix.
  EXPECT_EQ(prefixDocs(ti, "foo_w", "apple", 0), (V{0, 4}));
  // Empty prefix matches every doc that has the field.
  EXPECT_EQ(prefixDocs(ti, "foo_w", "", 0), (V{0, 1, 2, 3, 4}));
  EXPECT_TRUE(prefixDocs(ti, "foo_w", "z", 0).empty());
  EXPECT_TRUE(prefixDocs(ti, "foo_w", "cherryX", 0).empty());
  EXPECT_TRUE(prefixDocs(ti, "foo_w", "bb", 0).empty());
  // No matches: field absent in the index.
  EXPECT_TRUE(prefixDocs(ti, "missing_w", "a", 0).empty());
}

TEST_F(PrefixQueryTest, advanceAndScore) {
  TestIndex ti;
  TestField f(ti, "foo_w");
  f.startIndexing();
  f.add(0, "apple");
  f.add(2, "apricot");
  f.add(4, "avocado");
  f.add(5, "banana");
  ti.flush();
  f.startReading();

  // advance() jumps to the first match >= target.
  {
    auto g = ti.pool.rewindScopeGuard();
    PrefixQuery pq("foo_w", "a");  // matches docs 0, 2, 4
    Query::Context ctx(ti.pool, *ti.reader);
    auto* weight = pq.createWeight(ctx, 0);
    auto* scorer = weight->createScorer(ti.pool, ctx.topReader.segments()[0]);
    ASSERT_NE(scorer, nullptr);
    EXPECT_EQ(scorer->advance(2), 2);    // lands on an exact match
    EXPECT_EQ(scorer->advance(3), 4);    // skips to the next match
    EXPECT_EQ(scorer->advance(5), PostingsReader::END);  // past the last match
  }

  // With NEED_SCORES, every hit gets the constant boost (1.0 by default).
  {
    auto g = ti.pool.rewindScopeGuard();
    PrefixQuery pq("foo_w", "a");
    Query::Context ctx(ti.pool, *ti.reader);
    auto* weight = pq.createWeight(ctx, Query::NEED_SCORES);
    EXPECT_TRUE(weight->isConstantScoring());
    auto* scorer = weight->createScorer(ti.pool, ctx.topReader.segments()[0]);
    ASSERT_NE(scorer, nullptr);
    EXPECT_EQ(scorer->next(), 0);
    EXPECT_FLOAT_EQ(scorer->score(), 1.0f);
  }
}

TEST_F(PrefixQueryTest, multiSegment) {
  TestIndex ti;
  TestField f(ti, "foo_w");
  f.startIndexing();
  f.add(0, "apple");
  f.add(1, "apricot");
  ti.flush();
  f.startIndexing();
  f.add(0, "avocado");
  f.add(1, "banana");
  ti.flush();
  f.startReading();

  using V = std::vector<int32_t>;
  // Each segment is scored independently with its own doc-id space / maxDoc.
  EXPECT_EQ(prefixDocs(ti, "foo_w", "a", 0), (V{0, 1}));  // apple, apricot
  EXPECT_EQ(prefixDocs(ti, "foo_w", "a", 1), (V{0}));     // avocado
  EXPECT_TRUE(prefixDocs(ti, "foo_w", "b", 0).empty());   // no b* in seg 0
  EXPECT_EQ(prefixDocs(ti, "foo_w", "b", 1), (V{1}));     // banana
}

TEST_F(PrefixQueryTest, lazyScoredPathMatchesMaterialized) {
  TestIndex ti;
  buildSparsePrefixIndex(ti);

  for (int32_t k : {5, 15, 30}) {
    auto materialized = runPrefixTopK(ti, k, ScorerMode::FORCE_EAGER);
    auto lazy = runPrefixTopK(ti, k, ScorerMode::AUTO);
    auto heap = runPrefixTopK(ti, k, ScorerMode::FORCE_HEAP);
    expectSamePrefixTopK(materialized, lazy);
    expectSamePrefixTopK(materialized, heap);
  }

  auto materializedConjunction =
      runPrefixTopK(ti, 4, ScorerMode::FORCE_EAGER, true);
  auto lazyConjunction = runPrefixTopK(ti, 4, ScorerMode::AUTO, true);
  expectSamePrefixTopK(materializedConjunction, lazyConjunction);
  expectSamePrefixTopK(runPrefixTopK(ti, 4, ScorerMode::FORCE_HEAP, true),
                       lazyConjunction);
  expectSamePrefixTopK(runPrefixTopK(ti, 5, ScorerMode::AUTO, false, false),
                       runPrefixTopK(ti, 5, ScorerMode::AUTO));
  expectSamePrefixTopK(runPrefixTopK(ti, 4, ScorerMode::AUTO, true, false),
                       lazyConjunction);

  auto first = runPrefixTopK(ti, 15, ScorerMode::AUTO);
  auto second = runPrefixTopK(ti, 15, ScorerMode::AUTO);
  expectSamePrefixTopK(first, second);

  auto top10 = runPrefixTopK(ti, 10, ScorerMode::AUTO);
  auto top1000 = runPrefixTopK(ti, 1000, ScorerMode::AUTO);
  ASSERT_EQ(10u, top10.size());
  ASSERT_GE(top1000.size(), top10.size());
  expectSamePrefixTopK(top10, std::span(top1000).first(top10.size()));
}

TEST_F(PrefixQueryTest, exactCountKeepsDeletesAndFiltersAcrossSegments) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "d1", "body_w", "prealpha prebeta", "keep_s", "yes"),
      flatdoc("id", "d2", "body_w", "prebeta", "keep_s", "yes"),
      flatdoc("id", "d3", "body_w", "other", "keep_s", "yes"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "d4", "body_w", "prealpha", "keep_s", "no"),
      flatdoc("id", "d5", "body_w", "prebeta predelta", "keep_s", "yes"),
      flatdoc("id", "d6", "body_w", "other", "keep_s", "no"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("d2", UpdateMessage::COMMIT).success);

  for (bool parallel : {false, true}) {
    for (bool filtered : {false, true}) {
      for (int32_t limit : {0, 2}) {
        SCOPED_TRACE(::testing::Message() << "parallel=" << parallel
            << " filtered=" << filtered << " limit=" << limit);
        auto req = localReq(helper.getSearchEngine());
        req->collection("main");
        auto& top = req->topDocs("q").exprQuery("body_w:pre*")
            .countLimit().getScores().fields({"id"}).limit(limit);
        if (filtered) top.matchFilter("keep_s", "yes");
        req->execute(parallel);
        ASSERT_TRUE(req->ok()) << req->errorMsg();
        EXPECT_EQ(filtered ? 2 : 3, req->getMatchCount("q"));
        auto docs = req->getDocs("q");
        ASSERT_EQ((size_t) limit, docs.size());
        std::vector<std::string> ids;
        for (const auto& doc : docs) {
          const auto* id = find(doc, "id");
          ASSERT_NE(nullptr, id);
          ids.push_back(std::get<std::string>(*id));
          EXPECT_TRUE(ids.back() == "d1" || ids.back() == "d5"
                      || (!filtered && ids.back() == "d4"));
        }
        if (limit == 2) {
          EXPECT_NE(ids[0], ids[1]);
          const auto* result = req->docList("q");
          ASSERT_NE(nullptr, result);
          const auto* column = result->columns.find("_score_");
          ASSERT_NE(nullptr, column);
          const auto* scores = std::get_if<api::ColFloat>(&column->kind);
          ASSERT_NE(nullptr, scores);
          ASSERT_EQ(docs.size(), scores->v.size());
          // Folded filters make prefix a required AUTO_UNIFORM clause.
          for (float score : scores->v) {
            EXPECT_FLOAT_EQ(filtered ? 0.0f : 1.0f, score);
          }
        }
      }
    }
  }
}

TEST_F(PrefixQueryTest, lazyRoutingKeepsCountMaterialized) {
  TestIndex ti;
  buildSparsePrefixIndex(ti);
  auto& segment = ti.reader->segments()[0];

  {
    ScorerModeGuard guard(ScorerMode::AUTO);
    MemPool pool;
    Query::Context context(pool, *ti.reader);
    PrefixQuery prefix("foo_w", "pre");
    auto* weight = prefix.createWeight(
        context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
    EXPECT_TRUE(weight->allowsPruning());
    auto* supplier = weight->scorerSupplier(pool, segment);
    auto* scorer = buildScorerForTests(
        pool, *supplier, std::numeric_limits<int64_t>::max());
    ASSERT_NE(dynamic_cast<UnionLazyScorer*>(scorer), nullptr);
    EXPECT_EQ(0, scorer->next());
    scorer->setMinCompetitiveScore(
        std::nextafter(1.0f, std::numeric_limits<float>::infinity()));
    EXPECT_EQ(PostingsReader::END, scorer->next());
  }

  {
    ScorerModeGuard guard(ScorerMode::FORCE_HEAP);
    MemPool pool;
    Query::Context context(pool, *ti.reader);
    PrefixQuery prefix("foo_w", "pre");
    auto* weight = prefix.createWeight(
        context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
    auto* supplier = weight->scorerSupplier(pool, segment);
    auto* scorer = buildScorerForTests(
        pool, *supplier, std::numeric_limits<int64_t>::max());
    ASSERT_NE(dynamic_cast<UnionHeapScorer*>(scorer), nullptr);
    EXPECT_EQ(0, scorer->next());
    scorer->setMinCompetitiveScore(
        std::nextafter(1.0f, std::numeric_limits<float>::infinity()));
    EXPECT_EQ(PostingsReader::END, scorer->next());
  }

  {
    ScorerModeGuard guard(ScorerMode::AUTO);
    MemPool pool;
    Query::Context context(pool, *ti.reader);
    PrefixQuery prefix("foo_w", "pre");
    auto* weight = prefix.createWeight(context, Query::NEED_SCORES);
    EXPECT_FALSE(weight->allowsPruning());
    auto* supplier = weight->scorerSupplier(pool, segment);
    auto* scorer = buildScorerForTests(
        pool, *supplier, std::numeric_limits<int64_t>::max());
    ASSERT_NE(dynamic_cast<MultiTermQuery::Scorer*>(scorer), nullptr);
    EXPECT_EQ(dynamic_cast<UnionLazyScorer*>(scorer), nullptr);
  }

  // Conjunction-driven consumption (finite leadCost) keeps the lazy union.
  {
    ScorerModeGuard guard(ScorerMode::AUTO);
    MemPool pool;
    Query::Context context(pool, *ti.reader);
    PrefixQuery prefix("foo_w", "pre");
    auto* weight = prefix.createWeight(
        context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
    auto* supplier = weight->scorerSupplier(pool, segment);
    auto* scorer = buildScorerForTests(pool, *supplier, 1);
    ASSERT_NE(dynamic_cast<UnionLazyScorer*>(scorer), nullptr);
  }

  // Unscored contexts stay eager no matter which mode is forced.
  for (ScorerMode mode : {ScorerMode::AUTO, ScorerMode::FORCE_EAGER,
                          ScorerMode::FORCE_HEAP}) {
    ScorerModeGuard guard(mode);
    MemPool pool;
    Query::Context context(pool, *ti.reader);
    PrefixQuery prefix("foo_w", "pre");
    auto* scorer = prefix.createWeight(context, 0)->createScorer(pool, segment);
    ASSERT_NE(dynamic_cast<MultiTermQuery::Scorer*>(scorer), nullptr);
    EXPECT_EQ(dynamic_cast<UnionLazyScorer*>(scorer), nullptr);
    int32_t count = 0;
    for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
      count++;
    }
    EXPECT_EQ(15, count);
  }

  for (ScorerMode mode : {ScorerMode::AUTO, ScorerMode::FORCE_EAGER,
                          ScorerMode::FORCE_HEAP}) {
    ScorerModeGuard guard(mode);
    PrefixQuery prefix("foo_w", "pre");
    ConstantScoreQuery constant(&prefix, 2.5f);
    MemPool pool;
    Query::Context context(pool, *ti.reader);
    auto* scorer = constant.createWeight(
        context, Query::NEED_SCORES | Query::ALLOW_PRUNING)
        ->createScorer(pool, segment);
    ASSERT_NE(scorer, nullptr);
    int32_t count = 0;
    for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
      EXPECT_FLOAT_EQ(2.5f, scorer->score());
      count++;
    }
    EXPECT_EQ(15, count);
  }
}

TEST_F(PrefixQueryTest, forcedCursorsTakeAnyNumberOfTerms) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  constexpr int32_t termCount =
      (int32_t) MultiTermQuery::Weight::MAX_LAZY_TERMS + 1;
  for (int32_t doc = 0; doc < termCount; doc++) {
    field.add(doc, "pre" + std::to_string(doc));
  }
  ti.flush();
  field.startReading();

  // Every term is a pulsed single-doc term.
  for (ScorerMode mode : {ScorerMode::FORCE_HEAP, ScorerMode::FORCE_WINDOWED}) {
    ScorerModeGuard guard(mode);
    MemPool pool;
    Query::Context context(pool, *ti.reader);
    PrefixQuery prefix("foo_w", "pre");
    auto* scorer = prefix.createWeight(
        context, Query::NEED_SCORES | Query::ALLOW_PRUNING)
        ->createScorer(pool, context.topReader.segments()[0]);
    if (mode == ScorerMode::FORCE_HEAP) {
      ASSERT_NE(dynamic_cast<UnionHeapScorer*>(scorer), nullptr);
    } else {
      ASSERT_NE(dynamic_cast<UnionLazyScorer*>(scorer), nullptr);
    }
    int32_t count = 0;
    for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
      count++;
    }
    EXPECT_EQ(termCount, count);
  }
}

TEST_F(PrefixQueryTest, lazyRoutingPinsPruningLeadAndDecodeVolume) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  std::string lateBody = "preearly";
  for (int32_t term = 0; term < 16; term++) {
    lateBody.append(" prelate").append(std::to_string(term));
  }
  constexpr int32_t docCount = 20000;
  for (int32_t doc = 0; doc < docCount; doc++) {
    bool late = doc >= 13000 && doc <= 19350 && ((doc - 13000) % 50) == 0;
    field.add(doc, late ? lateBody : "preearly");
  }
  ti.flush();
  field.startReading();

  auto eager = runPrefixDecode(ti, ScorerMode::FORCE_EAGER, true);
  auto lazy = runPrefixDecode(ti, ScorerMode::AUTO, true);
  auto heap = runPrefixDecode(ti, ScorerMode::FORCE_HEAP, true);
  auto exactCount = runPrefixDecode(ti, ScorerMode::AUTO, false);
  auto exactCountKnob = runPrefixDecode(ti, ScorerMode::FORCE_EAGER, false);
  auto driven = runPrefixDecode(ti, ScorerMode::AUTO, true, true);
  auto drivenKnob = runPrefixDecode(ti, ScorerMode::FORCE_EAGER, true, true);
  auto lazyUnfilled =
      runPrefixDecode(ti, ScorerMode::AUTO, true, false, docCount + 1);
  auto eagerUnfilled =
      runPrefixDecode(ti, ScorerMode::FORCE_EAGER, true, false, docCount + 1);

  expectSamePrefixTopK(eager.docs, lazy.docs);
  expectSamePrefixTopK(eager.docs, heap.docs);
  EXPECT_EQ(10, heap.hits);
  EXPECT_LE(heap.blocks, lazyUnfilled.blocks);
  expectSamePrefixTopK(eager.docs, exactCount.docs);
  expectSamePrefixTopK(exactCount.docs, exactCountKnob.docs);
  expectSamePrefixTopK(driven.docs, drivenKnob.docs);
  expectSamePrefixTopK(lazyUnfilled.docs, eagerUnfilled.docs);
  EXPECT_EQ(10, eager.hits);
  EXPECT_EQ(10, lazy.hits);
  EXPECT_EQ(docCount, exactCount.hits);
  EXPECT_EQ(docCount, exactCountKnob.hits);
  EXPECT_EQ(10, driven.hits);
  EXPECT_EQ(docCount, lazyUnfilled.hits);
  EXPECT_GT(eager.blocks, 0);
  // Eager union can OR dense blocks without decoding them. Compare pruning
  // against exhaustive lazy iteration, and check eager work is independent
  // of whether the collector fills.
  EXPECT_GT(eager.wordBlocks, 0);
  EXPECT_EQ(exactCount.blocks, exactCountKnob.blocks);
  EXPECT_EQ(exactCount.blocks, eager.blocks);
  EXPECT_EQ(exactCount.wordBlocks, eager.wordBlocks);
  EXPECT_EQ(driven.blocks, drivenKnob.blocks);
  EXPECT_LT(lazy.blocks, lazyUnfilled.blocks);
  EXPECT_EQ(eager.blocks, eagerUnfilled.blocks);
  EXPECT_EQ(eager.wordBlocks, eagerUnfilled.wordBlocks);
}

TEST_F(PrefixQueryTest, fieldTypeValidation) {
  auto schema = Schema::createDefaultSchema();
  schema->fieldTypeMap["no_column"] = std::make_shared<IntFieldType>("no_column", FieldType::INDEX_DOCS);
  schema->fieldTypeMap["interval"] = std::make_shared<RangeFieldType>("interval", FieldType::INT);
  MemPool pool;
  QueryBuilder builder(pool, *schema, CoerceContext{});

  EXPECT_NE(builder.createPrefixQuery("foo_s", "ab"), nullptr);   // STRING
  EXPECT_NE(builder.createPrefixQuery("foo_w", "ab"), nullptr);   // TEXT
  EXPECT_NE(builder.createPrefixQuery("id", "d"), nullptr);       // ID
  EXPECT_THROW(builder.createPrefixQuery("foo_sc", "ab"), std::runtime_error);  // STRING column only
  EXPECT_NE(builder.createPrefixQuery("foo_i", "1"), nullptr);   // INT column
  EXPECT_THROW(builder.createPrefixQuery("no_column", "1"), RequestError);
  for (auto field : {"foo_dt", "foo_b", "foo_ip", "foo_p", "interval"}) {
    EXPECT_THROW(builder.createPrefixQuery(field, "1"), RequestError) << field;
  }
  EXPECT_THROW(builder.createPrefixQuery("foo_i", "1.2"), RequestError);
}

// End-to-end coverage for protobuf parsing, query building, and execution.
class PrefixQueryE2ETest : public LuxirTest {
public:
  CollectionHelper helper;

  PrefixQueryE2ETest() {
    helper.index(flatdoc("id", "d1", "body_w", "apple apricot", "color_s", "red"),
                 UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d2", "body_w", "banana", "color_s", "reddish"),
                 UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d3", "body_w", "apricot avocado", "color_s", "blue"),
                 UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "d4", "body_w", "cherry apple", "color_s", "red"),
                 UpdateMessage::COMMIT);
  }

  int64_t prefixCount(std::string_view field, std::string_view prefix) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").prefixQuery(field, prefix).withStats();
    req->execute();
    return req->getMatchCount();
  }

  std::vector<std::string> prefixIds(std::string_view field, std::string_view prefix) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").prefixQuery(field, prefix).fields({"id"}).limit(100);
    req->execute();
    std::vector<std::string> ids;
    for (auto& doc : req->getDocs()) {
      if (auto* v = find(doc, "id")) ids.push_back(std::get<std::string>(*v));
    }
    std::sort(ids.begin(), ids.end());
    return ids;
  }
};

TEST_F(PrefixQueryE2ETest, textField) {
  EXPECT_EQ(prefixCount("body_w", "ap"), 3);   // apple, apricot -> d1, d3, d4
  EXPECT_EQ(prefixCount("body_w", "a"), 3);    // + avocado, still d1, d3, d4
  EXPECT_EQ(prefixCount("body_w", "ban"), 1);  // banana -> d2
  EXPECT_EQ(prefixCount("body_w", ""), 4);     // every doc has an indexed term
  EXPECT_EQ(prefixCount("body_w", "z"), 0);    // no matches
}

TEST_F(PrefixQueryE2ETest, asBooleanFilter) {
  // Exercises prefix as a filter clause under conjunction planning.
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& cur = req->topDocs("q");
  cur.rawQuery() = qb::boolean(cur.mr(),
      /*required=*/{qb::match(cur.mr(), "body_w", "apple")},
      /*optional=*/{}, /*prohibited=*/{},
      /*filter=*/{qb::prefix(cur.mr(), "color_s", "re")});
  cur.fields({"id"}).limit(100);
  req->execute();

  std::vector<std::string> ids;
  for (auto& doc : req->getDocs()) {
    if (auto* v = find(doc, "id")) ids.push_back(std::get<std::string>(*v));
  }
  std::sort(ids.begin(), ids.end());
  EXPECT_EQ(ids, (std::vector<std::string>{"d1", "d4"}));
}

TEST_F(PrefixQueryE2ETest, textPrefixIsNormalized) {
  // multiterm input folds the way the field folds (never tokenized), so a
  // capitalized prefix finds lowercased indexed terms
  helper.index(flatdoc("id", "d5", "title_un", "Blade Runner"), UpdateMessage::COMMIT);
  EXPECT_EQ(prefixCount("title_un", "Runn"), 1);
  EXPECT_EQ(prefixCount("title_un", "runn"), 1);
  EXPECT_EQ(prefixCount("title_un", "BLADE"), 1);
  // STRING fields are unanalyzed: the prefix stays verbatim
  EXPECT_EQ(prefixCount("color_s", "RED"), 0);
}

TEST_F(PrefixQueryE2ETest, stringField) {
  EXPECT_EQ(prefixCount("color_s", "re"), 3);    // red (d1, d4), reddish (d2)
  EXPECT_EQ(prefixCount("color_s", "red"), 3);   // "red" still matches "reddish"
  EXPECT_EQ(prefixCount("color_s", "redd"), 1);  // only reddish -> d2
  EXPECT_EQ(prefixIds("color_s", "blue"), (std::vector<std::string>{"d3"}));
  EXPECT_EQ(prefixIds("color_s", "re"), (std::vector<std::string>{"d1", "d2", "d4"}));
}

namespace {

using FieldClass = api::FieldDef::FieldClass;

// Expand the formatter's shortest text to plain decimal for the text oracle.
template<typename T>
std::string floatText(T value) {
  if (!std::isfinite(value)) return {};
  std::string text = fmt::format("{}", value);
  size_t e = text.find('e');
  if (e == std::string::npos) return text;
  int exponent = std::stoi(text.substr(e + 1));
  text.resize(e);
  size_t start = text.starts_with('-') ? 1 : 0;
  size_t point = text.find('.');
  int whole = (int)((point == std::string::npos ? text.size() : point) - start) + exponent;
  if (point != std::string::npos) text.erase(point, 1);
  if (whole <= 0) text.insert(start, "0." + std::string((size_t)(-whole), '0'));
  else if ((size_t)whole < text.size() - start) text.insert(start + (size_t)whole, 1, '.');
  else text.resize(start + (size_t)whole, '0');
  return text;
}

bool matchesNumericText(std::string_view text, std::string_view prefix) {
  if (prefix.empty()) return true;
  std::string needle(prefix.starts_with('+') ? prefix.substr(1) : prefix);
  if (needle.starts_with('.')) needle.insert(0, 1, '0');
  if (needle.starts_with("-.")) needle.insert(1, 1, '0');
  if (text.empty()) return false;
  if (needle.find('.') == std::string::npos) return text.starts_with(needle);
  std::string padded(text);
  if (padded.find('.') == std::string::npos) padded += '.';
  if (padded.size() < needle.size()) padded.resize(needle.size(), '0');
  return padded.starts_with(needle);
}

template<typename T, typename ToText>
void checkNumericPrefixes(FieldClass type, const std::vector<T>& values, ToText toText,
                          const std::vector<std::string>& prefixes) {
  auto collection = fmt::format("numeric_prefix_{}", (int)type);
  CollectionHelper helper(collection);
  SchemaBuilder schema;
  for (bool multi : {false, true}) {
    auto& field = schema.field(multi ? "values" : "value");
    field.type = type;
    field.index = api::FieldDef::IndexMode::NONE;
    field.column = true;
    field.multi = multi ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SINGLE;
    if (type == FieldClass::DECIMAL) field.scale = 2;
  }
  schema.set(helper.collection());
  auto second = [&](size_t i) { return (i + values.size() / 2) % values.size(); };
  std::vector<Doc> docs{flatdoc("id", "missing")};
  std::vector<std::string> text;
  // The update helper uses float arrays for dense vectors. A double array
  // holds the same FLOAT values exactly and goes through numeric ingestion.
  using ArrayElement = std::conditional_t<std::is_same_v<T, float>, double, T>;
  for (size_t i = 0; i < values.size(); i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "value", values[i],
                          "values", std::vector<ArrayElement>{values[i], values[second(i)]}));
    text.push_back(toText(values[i]));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  for (bool multi : {false, true}) {
    for (const auto& prefix : prefixes) {
      SCOPED_TRACE(fmt::format("{} multi={} prefix={}", (int)type, multi, prefix));
      std::vector<size_t> want;
      for (size_t i = 0; i < text.size(); i++) {
        if (matchesNumericText(text[i], prefix) || (multi && matchesNumericText(text[second(i)], prefix))) {
          want.push_back(i);
        }
      }
      auto req = localReq(helper.getSearchEngine());
      req->collection(collection).topDocs("q").prefixQuery(multi ? "values" : "value", prefix)
          .fields({"id"}).limit((int)docs.size());
      req->execute(false);
      ASSERT_OK(req);
      std::vector<size_t> got;
      for (const auto& doc : req->getAllDocs()) {
        const auto& id = std::get<std::string>(*find(doc, "id"));
        ASSERT_NE("missing", id);
        got.push_back(std::stoull(id));
      }
      std::ranges::sort(got);
      ASSERT_EQ(want, got);
    }
  }
}

std::vector<int64_t> fixedSamples(int unit) {
  std::vector<int64_t> values{INT64_MIN, INT64_MIN + 1, INT64_MAX - 1, INT64_MAX, 0, 1, -1};
  auto addNeighbors = [&](const __int128 end) {
    for (int offset = -1; offset <= 1; offset++) {
      __int128 value = end + offset;
      if (value >= INT64_MIN && value <= INT64_MAX) values.push_back((int64_t)value);
    }
  };
  for (__int128 power = unit; power <= INT64_MAX; power *= 10) {
    for (int coefficient : {-20, -19, 19, 20}) addNeighbors(coefficient * power);
  }
  for (int end : {1900, 1950, 1951, 1990, 1991, -1991, -1990, -1951, -1950, 99, 100, -99, -100}) {
    addNeighbors(end);
  }
  std::mt19937_64 rng(29);
  for (int i = 0; i < 300; i++) values.push_back((int64_t)rng());
  return values;
}

template<typename T>
void checkFloatingPrefixes(FieldClass type) {
  using Limits = std::numeric_limits<T>;
  const T infinity = Limits::infinity();
  std::vector<T> values{0, -T(0), infinity, -infinity, Limits::quiet_NaN(), Limits::max(), -Limits::max()};
  auto addNeighbors = [&](T end) {
    for (T value : {std::nextafter(end, -infinity), end, std::nextafter(end, infinity)}) {
      values.push_back(value);
      values.push_back(-value);
    }
  };
  for (int power = 0; power <= Limits::max_exponent10; power++) {
    for (int coefficient : {1, 2, 19, 20}) {
      auto text = fmt::format("{}e{}", coefficient, power);
      T end;
      auto result = std::from_chars(text.data(), text.data() + text.size(), end);
      if (result.ec == std::errc()) addNeighbors(end);
    }
  }
  for (T end : {Limits::denorm_min(), Limits::min(), (T)0.5, (T)1.0000015, (T)1.0000000000000002,
                (T)19.5, (T)19.503, (T)19.51, (T)19.9, (T)20.0}) addNeighbors(end);
  std::mt19937_64 rng(12);
  using Bits = std::conditional_t<std::is_same_v<T, float>, uint32_t, uint64_t>;
  for (int i = 0; i < 250; i++) {
    T value = std::bit_cast<T>((Bits)rng());
    if (std::isfinite(value)) values.push_back(value);
  }
  checkNumericPrefixes(type, values, floatText<T>,
      {"", "1", "-1", "19", "-19", "19.", "19.9", "-19.9", "19.50", "19.500", "-19.50",
       "0", "-0", "0.", "-0.", "+.5", "-.5", "01", "1.0000015", "1.0000000000000002",
       "1.000000000000000200000000000000000000", "1.000000000000000200000000000000000001",
       "0." + std::string(370, '0'), floatText(Limits::denorm_min()), floatText(Limits::max())});
}

} // namespace

TEST_F(PrefixQueryTest, numericIntAndDecimalText) {
  checkNumericPrefixes(FieldClass::INT, fixedSamples(1), [](int64_t v) { return std::to_string(v); },
      {"", "19", "+19", "-19", "0", "-0", "00", "019", "9223372036854775807", "-9223372036854775808",
       "9223372036854775808", std::string(400, '9')});
  std::vector<std::string> decimals;
  for (int64_t scaled : fixedSamples(100)) {
    std::string text = std::to_string(scaled);
    size_t sign = text.starts_with('-') ? 1 : 0;
    if (text.size() - sign < 3) text.insert(sign, 3 - (text.size() - sign), '0');
    text.insert(text.size() - 2, 1, '.');
    decimals.push_back(std::move(text));
  }
  checkNumericPrefixes(FieldClass::DECIMAL, decimals, [](const std::string& v) { return v; },
      {"", "19", "-19", "19.", "19.9", "19.50", "19.500", "19.501", "-19.50",
       "0", "-0", "-0.00", ".5", "+.5", "-.5", "019", "92233720368547758.07", "-92233720368547758.08"});
}

TEST_F(PrefixQueryTest, numericFloatingText) {
  checkFloatingPrefixes<float>(FieldClass::FLOAT);
  checkFloatingPrefixes<double>(FieldClass::DOUBLE);
}

TEST_F(PrefixQueryTest, numericExpressionOptionsAndErrors) {
  LuxirConfig config;
  config.search.multiterm_min_prefix_length = 5;
  LuxirNode node(config);
  CollectionHelper helper(node);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "year_i", 19), flatdoc("id", "b", "year_i", 1999),
      flatdoc("id", "c", "year_i", -1999), flatdoc("id", "d", "year_i", 20),
      flatdoc("id", "e")}, UpdateMessage::COMMIT).success);
  for (auto [text, count] : {std::pair("year_i:19*", 2), {"year_i:-19*", 1}, {"year_i:*", 4},
                            {"prefix(19, field=year_i, max_expansions=-1)", 2}}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").exprQuery(text).countLimit();
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(count, req->getMatchCount());
  }
  for (int options : {INT32_MIN, -1, 0, 1, INT32_MAX}) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q").prefixQuery("year_i", "19", options).countLimit();
    std::get<api::PrefixQuery>(cur.rawQuery().kind).case_insensitive = true;
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(2, req->getMatchCount());
  }
  for (auto text : {"1e1", "1.1", "--1", "+", ".", " 19", "xx"}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").prefixQuery("year_i", text);
    req->execute(false);
    EXPECT_FALSE(req->ok());
    EXPECT_NE(std::string::npos, req->errorMsg().find("as an integer"));
  }
}

// Docs a capped prefix query matches in one segment, in iteration order, plus
// how many terms the expansion has.
static std::pair<std::vector<int32_t>, size_t> cappedPrefixDocs(
    TestIndex& ti, std::string_view prefix, int32_t maxExpansions, int32_t flags) {
  MemPool pool;
  Query::Context context(pool, *ti.reader);
  PrefixQuery query("foo_w", prefix, maxExpansions);
  auto* weight = static_cast<MultiTermQuery::Weight*>(query.createWeight(context, flags));
  auto& segment = context.topReader.segments()[0];
  auto* scorer = weight->createScorer(pool, segment);
  std::vector<int32_t> docs;
  if (scorer == nullptr) return {docs, 0};
  for (int32_t d = scorer->next(); d != PostingsReader::END; d = scorer->next()) {
    docs.push_back(d);
  }
  return {docs, weight->expansionTermCountForTests(segment)};
}

// max_expansions keeps the highest-docFreq terms (ties to the lower term) and
// matches exactly the union of those terms, scored or not.
TEST_F(PrefixQueryTest, maxExpansionsKeepsHighestDocFreqTerms) {
  TestIndex ti;
  TestField f(ti, "foo_w");
  f.startIndexing();
  // docFreq: paa=1, pbb=2, pcc=5, pdd=2, pee=3, other=1
  f.add(0, "pcc pbb");
  f.add(1, "pcc pee");
  f.add(2, "pcc");
  f.add(3, "pcc paa");
  f.add(4, "pcc");
  f.add(5, "pee other");
  f.add(6, "pee pdd");
  f.add(7, "pbb");
  f.add(8, "pdd");
  ti.flush();
  f.startReading();

  using V = std::vector<int32_t>;
  for (int32_t flags : {0, Query::NEED_SCORES | Query::ALLOW_PRUNING}) {
    SCOPED_TRACE(::testing::Message() << "flags=" << flags);
    // pcc
    EXPECT_EQ(cappedPrefixDocs(ti, "p", 1, flags), (std::pair{V{0, 1, 2, 3, 4}, (size_t) 1}));
    // pcc, pee
    EXPECT_EQ(cappedPrefixDocs(ti, "p", 2, flags), (std::pair{V{0, 1, 2, 3, 4, 5, 6}, (size_t) 2}));
    // pcc, pee, pbb (ties with pdd and wins as the lower term)
    EXPECT_EQ(cappedPrefixDocs(ti, "p", 3, flags), (std::pair{V{0, 1, 2, 3, 4, 5, 6, 7}, (size_t) 3}));
    // a cap above the expansion is the unbounded query
    EXPECT_EQ(cappedPrefixDocs(ti, "p", 50, flags), (std::pair{V{0, 1, 2, 3, 4, 5, 6, 7, 8}, (size_t) 5}));
    EXPECT_EQ(cappedPrefixDocs(ti, "p", 0, flags), cappedPrefixDocs(ti, "p", 50, flags));
    EXPECT_EQ(cappedPrefixDocs(ti, "z", 2, flags), (std::pair{V{}, (size_t) 0}));
  }

  // The cap is part of query identity.
  EXPECT_FALSE(PrefixQuery("foo_w", "p", 2).equals(PrefixQuery("foo_w", "p")));
  EXPECT_TRUE(PrefixQuery("foo_w", "p", 2).equals(PrefixQuery("foo_w", "p", 2)));
}

// A capped expansion of a huge prefix keeps the highest-df terms.
TEST_F(PrefixQueryTest, maxExpansionsKeepsHugePrefixSelection) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  constexpr int32_t termCount = 5000;
  for (int32_t doc = 0; doc < termCount; doc++) {
    std::string body = "pre" + std::to_string(doc);
    // A few terms repeat so they outrank the single-doc terms.
    if (doc >= 7 && doc < 7 + 3 * 4) body = "prehot" + std::to_string(doc % 3);
    field.add(doc, body);
  }
  ti.flush();
  field.startReading();

  MemPool pool;
  Query::Context context(pool, *ti.reader);
  PrefixQuery prefix("foo_w", "pre", 3);
  auto* scorer = prefix.createWeight(
      context, Query::NEED_SCORES | Query::ALLOW_PRUNING)
      ->createScorer(pool, context.topReader.segments()[0]);
  ASSERT_NE(scorer, nullptr);
  std::vector<int32_t> docs;
  for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
    docs.push_back(doc);
  }
  std::vector<int32_t> expected;
  for (int32_t doc = 7; doc < 7 + 3 * 4; doc++) expected.push_back(doc);
  EXPECT_EQ(expected, docs);
}

TEST_F(PrefixQueryTest, maxExpansionsValidation) {
  auto schema = Schema::createDefaultSchema();
  MemPool pool;
  QueryBuilder builder(pool, *schema, CoerceContext{});
  int32_t cap = std::numeric_limits<int32_t>::max();
  EXPECT_NE(builder.createPrefixQuery("foo_w", "ab", cap), nullptr);
  EXPECT_NE(builder.createPrefixQuery("foo_w", "ab", cap, true), nullptr);
  EXPECT_THROW(builder.createPrefixQuery("foo_w", "ab", -1), std::runtime_error);
}

// The expression language and protobuf carry max_expansions end to end.
TEST_F(PrefixQueryE2ETest, maxExpansions) {
  helper.index(flatdoc("id", "d5", "body_w", "apple"), UpdateMessage::COMMIT);
  auto count = [&](std::string_view q) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").exprQuery(q).countLimit();
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->getMatchCount();
  };
  // apple (d1, d4, d5) outranks apricot (d1, d3) and avocado (d3)
  EXPECT_EQ(count("prefix(a, field=body_w)"), 4);
  EXPECT_EQ(count("prefix(a, field=body_w, max_expansions=1)"), 3);
  EXPECT_EQ(count("prefix(a, field=body_w, max_expansions=2)"), 4);

  EXPECT_EQ(count("prefix(a, field=body_w, max_expansions=1000000000)"), 4);
}

TEST_F(PrefixQueryTest, maxExpansionsAbove4096) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  for (int32_t doc = 0; doc < 5001; doc++) field.add(doc, std::format("pre{:05}", doc));
  ti.flush();
  field.startReading();
  auto [docs, terms] = cappedPrefixDocs(ti, "pre", 5000, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  ASSERT_EQ(5000u, docs.size());
  EXPECT_EQ(5000u, terms);
  for (int32_t doc = 0; doc < 5000; doc++) EXPECT_EQ(doc, docs[doc]);
}

TEST_F(PrefixQueryTest, selectionMemoryGrowsWithMatchesAndIsReleased) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  for (int32_t doc = 0; doc < 10; doc++) field.add(doc, "pre" + std::to_string(doc));
  ti.flush();
  field.startReading();
  for (size_t ceiling : {128u, 4096u}) {
    MemPool pool;
    google::protobuf::Arena arena;
    RequestMemTracker tracker(ceiling);
    auto* planning = luxir::arenaCreate<Query::PlanningContext>(
        arena, pool, *ti.reader, Query::PlanningContext::Limits{}, nullptr,
        FilterKeyContext{}, nullptr, &tracker);
    auto* context = Query::Context::create(&arena, *planning);
    PrefixQuery query("foo_w", "pre", 1'000'000'000);
    auto* weight = query.createWeight(*context, 0);
    auto& segment = ti.reader->segments()[0];
    if (ceiling == 128) {
      EXPECT_THROW(weight->createScorer(pool, segment), ResourceExhaustedError);
    } else {
      auto* scorer = weight->createScorer(pool, segment);
      ASSERT_NE(nullptr, scorer);
      for (int32_t doc = 0; doc < 10; doc++) EXPECT_EQ(doc, scorer->next());
      EXPECT_EQ(PostingsReader::END, scorer->next());
      EXPECT_GT(tracker.peak(), 0u);
      EXPECT_LE(tracker.peak(), ceiling);
      weight->releaseSegmentState(segment);
    }
    EXPECT_EQ(0u, tracker.bytes());
  }
}

TEST_F(PrefixQueryTest, gatheredSetIsChargedBeforeItIsMade) {
  constexpr int32_t maxDoc = 20000;
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  for (int32_t doc = 0; doc < maxDoc; doc++) field.add(doc, "pre" + std::to_string(doc % 400));
  ti.flush();
  field.startReading();
  size_t bytes = RAMBitDocSet::ramBytesForSize(maxDoc);
  for (bool fits : {false, true}) {
    MemPool pool;
    RequestMemTracker tracker(fits ? bytes : bytes - 1);
    google::protobuf::Arena arena;
    auto* planning = luxir::arenaCreate<Query::PlanningContext>(
        arena, pool, *ti.reader, Query::PlanningContext::Limits{}, nullptr,
        FilterKeyContext{}, nullptr, &tracker);
    PrefixQuery query("foo_w", "pre");
    auto* weight = query.createWeight(*Query::Context::create(&arena, *planning), 0);
    auto& segment = ti.reader->segments()[0];
    if (!fits) {
      EXPECT_THROW(weight->createScorer(pool, segment), ResourceExhaustedError);
    } else {
      auto* scorer = weight->createScorer(pool, segment);
      int32_t matches = 0;
      while (scorer->next() != PostingsReader::END) matches++;
      EXPECT_EQ(maxDoc, matches);
      EXPECT_EQ(bytes, tracker.bytes());
      weight->releaseSegmentState(segment);
    }
    EXPECT_EQ(fits ? bytes : 0, tracker.peak());
    EXPECT_EQ(0u, tracker.bytes());
  }
}

TEST_F(PrefixQueryTest, cappedSelectionSpillsToBitset) {
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  for (int32_t doc = 0; doc < 10; doc++) field.add(doc, "pre" + std::to_string(doc));
  ti.flush();
  field.startReading();
  MemPool pool;
  Query::Context context(pool, *ti.reader);
  PrefixQuery query("foo_w", "pre", 5);
  auto* weight = (MultiTermQuery::Weight*) query.createWeight(
      context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  auto& segment = ti.reader->segments()[0];
  auto* supplier = weight->scorerSupplier(pool, segment);
  auto buildContext = supplier->makePlanContext(Query::Demand::fromLeadCost(1));
  buildContext.multiTermMaxLazyStateBytes = sizeof(TermsEnum::PostingsState);
  auto* scorer = supplier->resolve(pool, buildContext)->build(pool);
  ASSERT_NE(nullptr, scorer);
  EXPECT_TRUE(weight->expansionMemoUsesBitsetForTests(segment));
  EXPECT_EQ(0u, weight->expansionMemoRetainedStatesForTests(segment));
  for (int32_t doc = 0; doc < 5; doc++) {
    EXPECT_EQ(doc, scorer->next());
    EXPECT_FLOAT_EQ(1.0f, scorer->score());
  }
  EXPECT_EQ(PostingsReader::END, scorer->next());
}

// Whatever part a beginning plays in a request, it finds the set that another
// request gathered, and the answers are those of a node without a cache.
TEST(PrefixQueryCacheTest, everyRoleSharesOneSet) {
  LuxirConfig cachedConfig;
  LuxirConfig plainConfig;
  plainConfig.queryCacheBytes = 0;
  cachedConfig.index.parallel_update_chunk_docs = plainConfig.index.parallel_update_chunk_docs = 0;
  LuxirNode cachedNode(cachedConfig);
  LuxirNode plainNode(plainConfig);
  CollectionHelper cached(cachedNode);
  CollectionHelper plain(plainNode);
  for (int32_t segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    std::vector<std::string> gone;
    for (int32_t i = 0; i < 1200; i++) {
      std::string id = std::format("d{}_{}", segment, i);
      // The last segment has a word with "a" in every doc.
      std::string body = segment == 2 ? "a0" : "x";
      for (int32_t w = 1 + (int32_t) (random() % 6); w > 0; w--) {
        body += std::format(" {}{}", "abc"[random() % 3], random() % (w == 1 ? 9 : 700));
      }
      if (segment == 1 && random() % 10 == 0) gone.push_back(id);
      docs.push_back(flatdoc("id", id, "body_w", body, "cat_s", std::to_string(random() % 5)));
    }
    for (auto* helper : {&cached, &plain}) {
      ASSERT_TRUE(helper->indexAll(docs, UpdateMessage::COMMIT).success);
      if (!gone.empty()) {
        ASSERT_TRUE(helper->deleteByIds(gone, UpdateMessage::COMMIT).success);
      }
    }
  }

  constexpr int ROLES = 9;
  auto run = [&](LuxirNode& node, int role, std::string_view word) {
    auto req = localReq(node.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    auto& mr = cur.mr();
    auto prefix = qb::prefix(mr, "body_w", word);
    auto lead = qb::match(mr, "body_w", "x");
    switch (role % 3) {
      case 0: cur.rawQuery() = role < 6 ? prefix
          : qb::boolean(mr, {}, {prefix, qb::prefix(mr, "body_w", "c")}); break;
      case 1: cur.rawQuery() = role < 6 ? qb::boolean(mr, {lead, prefix})
          : qb::boolean(mr, {lead}, {}, {prefix}); break;
      case 2: cur.rawQuery() = role < 6 ? qb::boolean(mr, {lead}, {prefix})
          : qb::boolean(mr, {lead}, {}, {}, {prefix}); break;
    }
    cur.fields({"id"}).limit(20).getScores();
    if (role >= 3) cur.countLimit();
    if (role >= 3 && role < 6) cur.facet("f", "cat_s");
    req->execute(false);
    EXPECT_OK(req);
    std::string json;
    for (const auto* response : req->responses) {
      for (const auto& [name, value] : response->proto.ops) EXPECT_TRUE(api::write_json(*value, json));
    }
    return json;
  };
  std::vector<std::pair<int, std::string>> requests;
  for (int role = 0; role < ROLES; role++) {
    for (auto word : {"a", "b1", "c", "nothing"}) requests.emplace_back(role, word);
  }
  for (int round = 0; round < 4; round++) {
    std::shuffle(requests.begin(), requests.end(), std::mt19937((uint32_t) random()));
    for (const auto& [role, word] : requests) {
      EXPECT_EQ(run(plainNode, role, word), run(cachedNode, role, word)) << role << " " << word;
    }
  }
  auto saved = SkipStats::enabled;
  SkipStats::reset();
  SkipStats::enabled = true;
  for (const auto& [role, word] : requests) {
    // The lists of these have no full block, so the first request that the
    // cache knew left the whole set there.
    if (word == "b1" || word == "c") run(cachedNode, role, word);
  }
  EXPECT_EQ(0, SkipStats::multitermExpansions);
  SkipStats::enabled = saved;
}

// Once the cache knows a prefix, segments without any of its words are not
// asked for them again.
TEST(PrefixQueryCacheTest, segmentsWithoutWordsAreRemembered) {
  LuxirNode node;
  CollectionHelper helper(node);
  for (int32_t segment = 0; segment < 3; segment++) {
    ASSERT_TRUE(helper.indexAll({flatdoc("id", std::to_string(segment), "body_w", segment == 1 ? "a some z" : "a z")},
                                UpdateMessage::COMMIT).success);
  }
  auto matches = [&](std::string_view word) {
    auto req = localReq(node.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.rawQuery() = qb::prefix(cur.mr(), "body_w", word);
    req->execute(false);
    EXPECT_OK(req);
    return req->getDocs().size();
  };
  auto saved = SkipStats::enabled;
  for (auto [word, count] : {std::pair("so", 1u), {"nothing", 0u}}) {
    for (int i = 0; i < 3; i++) {
      SkipStats::reset();
      SkipStats::enabled = true;
      EXPECT_EQ(count, matches(word));
      SkipStats::enabled = saved;
      EXPECT_EQ(i < 2 ? 3 : (int) count, SkipStats::multitermExpansions) << word << " " << i;
    }
  }
}

TEST_F(PrefixQueryTest, numericPrefixReusesSegmentsAfterNewExtremes) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  writer->snapshots.readers.filterCache = cache;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "year_i", 19), flatdoc("id", "b", "year_i", 20)},
                             UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "c", "year_i", 190), flatdoc("id", "d", "year_i", 200)},
                             UpdateMessage::COMMIT).success);
  auto count = [&](std::string_view prefix, bool box = false) -> int64_t {
    auto reader = writer->snapshots.readers.getReader();
    auto schema = helper.collection().getSchema();
    MemPool pool;
    google::protobuf::Arena arena;
    auto* query = [&]() -> Query* {
      if (!box) return QueryBuilder(pool, *schema, CoerceContext{}).createPrefixQuery("year_i", prefix);

      api::Query wire;
      if (!api::read_json(wire, R"({"simple_query":{
          "q":"year:19*","fields":["body_w"],"qualifiers":{"year":{"fields":["year_i"]}}}})", pool)) {
        ADD_FAILURE() << "invalid box request";
        return nullptr;
      }
      ParseView view(*schema, nullptr, &reader);
      ParseContext context(pool, *schema, arena, CoerceContext{}, "q", nullptr, &view);
      auto* filter = dynamic_cast<BooleanQuery*>(ProtobufQueryParser(context).parse(wire));
      if (!filter || filter->getFilter().size() != 1) {
        ADD_FAILURE() << "expected one filter leaf";
        return nullptr;
      }
      return filter->getFilter().front();
    }();
    EXPECT_NE(nullptr, query);
    if (!query) return -1;
    EXPECT_EQ(QueryKind::NUMERIC_PREDICATE, query->getKind());
    Query::Context ctx(pool, *reader);
    auto* use = ctx.getFilterUse(*query);
    auto* weight = query->createWeight(ctx, 0);
    int64_t docs = 0;
    for (auto& segment : reader->segments()) {
      EXPECT_NE(nullptr, QueryPrep::filterSupplier(
          pool, *weight, use, *reader, segment, QueryPrep::FilterSupplierMode::EXHAUSTIVE_CLAUSE));
      auto* set = use ? use->rawDocSet((size_t)segment.ord) : nullptr;
      EXPECT_NE(nullptr, set);
      if (set) docs += set->card();
    }
    return docs;
  };
  EXPECT_EQ(2, count("19"));
  EXPECT_EQ(2, count("19"));
  EXPECT_EQ(2, count("19", true));
  auto before = cache->counters();
  ASSERT_GT(before.hits, 0u);

  ASSERT_TRUE(helper.indexAll({flatdoc("id", "e", "year_i", INT64_MIN),
      flatdoc("id", "f", "year_i", 1900), flatdoc("id", "g", "year_i", INT64_MAX)},
      UpdateMessage::COMMIT).success);
  EXPECT_EQ(3, count("19", true));
  auto afterBox = cache->counters();
  EXPECT_GE(afterBox.hits, before.hits + 2);
  EXPECT_EQ(3, count("+19"));
  EXPECT_GE(cache->counters().hits, afterBox.hits + 2);
}

// A clause whose alternatives match nothing in the segment is read by windows
// only if they hold enough of its matches.
TEST(PrefixQueryCacheTest, fewMatchesOfTheOnlyLiveClauseArePulled) {
  LuxirNode node;
  CollectionHelper helper(node);
  std::vector<Doc> docs;
  for (int32_t i = 0; i < 20000; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "body_w",
                           i % 4000 == 0 ? "a rare z" : i % 10 == 0 ? "a often z" : "a z"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  std::optional<bool> pulled;
  Signal::listen("topDocsCollector", [&](void* payload, void*, void*) -> void* {
    pulled = static_cast<SkipStats::CollectorSelection*>(payload)->collector == SkipStats::Collector::PULL;
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("topDocsCollector"); });
  // A prefix asked for again is known to match nothing.
  std::string prefix = "n";
  for (auto [word, count] : {std::pair("rare", 5), {"often", 1995}}) {
    for (int64_t limit : {0, 10}) {
      prefix += "o";
      auto req = localReq(node.getSearchEngine());
      auto& top = req->collection("main").topDocs("q");
      top.rawQuery() = qb::boolean(top.mr(), {}, {qb::match(top.mr(), "body_w", word), qb::prefix(top.mr(), "body_w", prefix)});
      top.limit(limit).countLimit();
      SkipStatsGuard stats;
      pulled.reset();
      req->execute(false);
      EXPECT_OK(req);
      EXPECT_EQ(count, req->getMatchCount());
      EXPECT_EQ(count == 5, pulled) << word << " " << limit;
    }
  }
}

// The domain of a facet over alternatives is not collected a doc at a time,
// whichever way their scores combine and however many of them a segment has
// words for, unless the segment has few matches.
// An offer to the cache needs no request memory beyond the set itself, and
// typed prefixes leave a filter's history alone.
TEST_F(PrefixQueryTest, offersNeedNoMemoryAndPrefixesHaveTheirOwnHistory) {
  constexpr int32_t maxDoc = 20000;
  TestIndex ti;
  TestField field(ti, "foo_w");
  field.startIndexing();
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    field.add(doc, (doc % 100 == 0 ? "few" : "many") + std::to_string(doc % 50));
  }
  ti.flush();
  CommitSnapshotRegistry snapshots(ti.dir, {.maxBytes = 1 << 20, .minSegmentDocs = 0, .admissionHistorySize = 4});
  snapshots.openLocalSnapshot();
  auto reader = snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  size_t bitset = RAMBitDocSet::ramBytesForSize(maxDoc);

  // One request for a prefix: the bitset it read, and whether the cache shares it.
  auto request = [&](std::string_view text, size_t ceiling, auto&& check) {
    MemPool pool;
    RequestMemTracker tracker(ceiling);
    google::protobuf::Arena arena;
    auto* planning = luxir::arenaCreate<Query::PlanningContext>(
        arena, pool, *reader, Query::PlanningContext::Limits{}, nullptr,
        FilterKeyContext{.schemaGen = reader->schema()->gen_, .timeZone = {}}, nullptr, &tracker);
    auto& context = *Query::Context::create(&arena, *planning);
    PrefixQuery query("foo_w", text);
    auto* weight = query.createWeight(context, 0);
    auto* use = context.getFilterUse(query, FilterCache::AdmissionLane::EXPANSION);
    // The accounting that charges what a request keeps in its use.
    use->enableRoutedAccounting(0, tracker, "test");
    auto* scorer = weight->createScorer(pool, segment);
    auto resident = use->look(0);
    check(scorer, resident ? resident->docSet() : nullptr);
    EXPECT_LE(tracker.peak(), ceiling);
    weight->releaseSegmentState(segment);
    EXPECT_EQ(0u, tracker.bytes());
  };
  auto notKept = [](Query::Scorer*, DocSet* set) { EXPECT_EQ(nullptr, set); };
  request("many", bitset, notKept);
  request("many", bitset, [](Query::Scorer* scorer, DocSet* set) {
    auto* eager = dynamic_cast<MultiTermQuery::Scorer*>(scorer);
    ASSERT_NE(nullptr, eager);
    ASSERT_NE(nullptr, set);
    ASSERT_EQ(DocSet::BITSET, set->type);
    EXPECT_EQ(eager->bitWordsForTests(), ((BitDocSet*) set)->bits().words);
    EXPECT_EQ(maxDoc - maxDoc / 100, set->card());
  });
  // A small set is kept as an array when there is memory to make one.
  request("few", bitset, notKept);
  request("few", bitset, notKept);
  request("few", 2 * bitset, [](Query::Scorer*, DocSet* set) {
    ASSERT_NE(nullptr, set);
    EXPECT_EQ(DocSet::ARRAY, set->type);
    EXPECT_EQ(maxDoc / 100, set->card());
  });

  MemPool pool;
  PrefixQuery filter("foo_w", "many1");
  auto filterAdmitted = [&]() {
    Query::Context context(pool, *reader, {}, nullptr,
        FilterKeyContext{.schemaGen = reader->schema()->gen_, .timeZone = {}});
    return context.getFilterUse(filter)->wasAdmitted();
  };
  EXPECT_FALSE(filterAdmitted());
  for (int32_t i = 20; i < 40; i++) request("many" + std::to_string(i), bitset, [](Query::Scorer*, DocSet*) {});
  EXPECT_TRUE(filterAdmitted());
}

TEST(PrefixQueryCacheTest, facetOverAlternativesIsNotPulled) {
  CollectionHelper helper;
  struct Row { size_t segment; std::string id, title, body; int cat; };
  std::vector<Row> rows;
  for (size_t segment = 0; segment < 4; segment++) {
    std::vector<Doc> docs;
    std::vector<std::string> gone;
    for (int32_t i = 0; i < 9000; i++) {
      Row row{segment, std::format("d{}_{}", segment, i), "x", "x", (int)(random() % 4)};
      // No title begins with "a" in the second segment, and the third has no titles.
      if (random() % 3 == 0) row.title += std::format(" {}{}", segment == 1 ? 'b' : "ab"[random() % 2], random() % 40);
      for (auto w = random() % 4; w > 0; w--) row.body += std::format(" {}{}", "abc"[random() % 3], random() % 40);
      if (segment == 2) row.title.clear();
      docs.push_back(flatdoc("id", row.id, "body_w", row.body, "cat_s", std::to_string(row.cat)));
      if (segment != 2) docs.back().push_back(flatdoc("title_w", row.title)[0]);
      if (segment == 3 && random() % 10 == 0) gone.push_back(row.id);
      else rows.push_back(std::move(row));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    if (!gone.empty()) {
      ASSERT_TRUE(helper.deleteByIds(gone, UpdateMessage::COMMIT).success);
    }
  }

  std::array<bool, 4> pulled{};
  Signal::listen("topDocsCollector", [&](void* payload, void*, void*) -> void* {
    const auto& selected = *static_cast<SkipStats::CollectorSelection*>(payload);
    pulled.at((size_t)selected.segment) = selected.collector == SkipStats::Collector::PULL;
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("topDocsCollector"); });
  struct Clause { bool title, prefix; std::string word; float boost; };
  auto run = [&](const std::vector<Clause>& clauses, bool best, const std::string& filter, bool facet) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q");
    std::pmr::vector<api::Query> alternatives(&top.mr());
    for (const auto& clause : clauses) {
      auto field = clause.title ? "title_w" : "body_w";
      alternatives.push_back(qb::boost(top.mr(), clause.prefix ? qb::prefix(top.mr(), field, clause.word)
                                                               : qb::match(top.mr(), field, clause.word), clause.boost));
    }
    top.rawQuery() = best ? qb::disMax(top.mr(), {alternatives[0], alternatives[1]}, 0.3f)
                          : qb::boolean(top.mr(), {}, alternatives);
    if (!filter.empty()) top.rawQuery() = qb::boolean(top.mr(), {top.rawQuery()}, {}, {}, {qb::match(top.mr(), "cat_s", filter)});
    top.fields({"id"}).getScores().limit(10);
    if (facet) top.countLimit().facet("f", "cat_s");
    SkipStatsGuard stats;
    req->execute(false);
    EXPECT_OK(req);
    return req;
  };
  auto page = [](const LocalReq& req) {
    std::vector<std::pair<std::string, float>> page;
    auto& columns = req.docList()->columns;
    const auto* ids = columns.find("id");
    if (ids == nullptr) return page;
    auto& scores = std::get<api::ColFloat>(columns.find("_score_")->kind).v;
    for (auto id : std::get<api::ColStr>(ids->kind).v) page.emplace_back(id, scores[page.size()]);
    return page;
  };
  // Few matches are read once. The prefix has the lists of one word, and in
  // these segments half as many docs as where every title begins with "b".
  run({{true, false, "b1", 1}, {true, true, "b4", 1}}, true, "", true);
  EXPECT_TRUE(pulled[0] && pulled[3]);
  for (int round = 0; round < 60; round++) {
    bool best = random() % 2 == 0;
    std::string filter = random() % 2 == 0 ? "" : std::to_string(random() % 4);
    std::vector<Clause> clauses;
    for (auto n = best ? 2 : 2 + random() % 2; n > 0; n--) {
      bool prefix = random() % 2 == 0;
      std::string word(1, "abc"[random() % 3]);
      if (!prefix || random() % 2 == 0) word += std::to_string(random() % 45);
      clauses.push_back({random() % 2 == 0, prefix, word, (float)(1 + random() % 3)});
    }
    std::map<int, int64_t> cats;
    std::array<int64_t, 4> matches{};
    for (const auto& row : rows) {
      if (!filter.empty() && filter != std::to_string(row.cat)) continue;
      if (std::ranges::any_of(clauses, [&](const Clause& clause) {
        for (auto word : std::views::split(clause.title ? row.title : row.body, ' ')) {
          std::string_view w(word);
          if (clause.prefix ? w.starts_with(clause.word) : w == clause.word) return true;
        }
        return false;
      })) matches[row.segment]++, cats[row.cat]++;
    }
    std::string trace = best ? "dis_max" : "or";
    for (const auto& c : clauses) trace += std::format(" {}:{}{}^{}", c.title ? "title" : "body", c.word, c.prefix ? "*" : "", c.boost);
    if (!filter.empty()) trace += " filter " + filter;
    SCOPED_TRACE(trace);
    pulled = {};
    auto counted = run(clauses, best, filter, true);
    int64_t total = 0;
    for (size_t segment = 0; segment < pulled.size(); segment++) {
      total += matches[segment];
      EXPECT_TRUE(!pulled[segment] || !filter.empty() || matches[segment] * BooleanQuery::kCountApartMinDensityInverse < 9000) << segment;
    }
    EXPECT_EQ(total, counted->getMatchCount());
    const auto& ops = counted->docList()->ops;
    std::vector<int64_t> counts, expected;
    if (const auto* f = ops.find("f")) {
      auto& found = std::get<api::FacetResult>((*f)->kind).counts;
      counts.assign(found.begin(), found.end());
    }
    for (const auto& [cat, count] : cats) expected.push_back(count);
    std::ranges::sort(expected, std::greater());
    EXPECT_EQ(expected, counts);
    EXPECT_EQ(page(*run(clauses, best, filter, false)), page(*counted));
  }
}
