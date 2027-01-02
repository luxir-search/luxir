// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/query/BooleanQuery.h"
#include "luxir/query/AllQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/MinScoreQuery.h"
#include "luxir/query/ParseContext.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/ProtobufQueryParser.h"
#include "luxir/query/RescoreQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/search/Collector.h"
#include "luxir/util/luxir_util.h"
#include "luxir/value/ValueExprParser.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

std::vector<std::string> resultIds(const LocalReq& req) {
  const api::DocList* docs = req.docList();
  if (docs == nullptr) return {};
  const auto& ids = std::get<api::ColStr>(docs->columns.at("id_s").kind).v;
  return {ids.begin(), ids.end()};
}

std::vector<float> resultScores(const LocalReq& req) {
  const api::DocList* docs = req.docList();
  if (docs == nullptr) return {};
  const auto& scores =
      std::get<api::ColFloat>(docs->columns.at("_score_").kind).v;
  return {scores.begin(), scores.end()};
}

ValueProgram* parseValue(google::protobuf::Arena& arena, Schema& schema,
                         std::string_view expression) {
  ValueExprOptions options{&schema, {}};
  return ValueExprParser(options, arena).parse(expression);
}

struct TopKResult {
  std::vector<TopDocsCollector::ScoreDoc> docs;
  int64_t visited;
};

TopKResult collect(IndexReader& reader, Query& query, bool pruning,
                   int64_t count = 7, float multiplier = 1.0f) {
  MemPool pool;
  Query::Context context(pool, reader);
  int32_t flags = Query::NEED_SCORES
      | (pruning ? Query::ALLOW_PRUNING : 0);
  Query::Weight* weight = query.createWeight(context, flags, multiplier);
  TopDocsCollector collector(count);
  for (auto& segment : reader.segments()) {
    Query::Scorer* scorer = weight->createScorer(pool, segment);
    if (scorer != nullptr) {
      collectTopK(segment.ord, scorer, nullptr, nullptr, collector, pruning);
    }
  }
  int64_t visited = collector.totalHits();
  std::span<TopDocsCollector::ScoreDoc> sorted = collector.sort();
  return {{sorted.begin(), sorted.end()}, visited};
}

void expectSameTopK(IndexReader& reader, Query& query, std::string_view label,
                    int64_t count = 7, float multiplier = 1.0f) {
  TopKResult exhaustive = collect(reader, query, false, count, multiplier);
  TopKResult pruned = collect(reader, query, true, count, multiplier);
  ASSERT_EQ(exhaustive.docs.size(), pruned.docs.size()) << label;
  for (size_t i = 0; i < exhaustive.docs.size(); i++) {
    EXPECT_EQ(exhaustive.docs[i].doc, pruned.docs[i].doc) << label << " rank " << i;
    EXPECT_EQ(std::bit_cast<uint32_t>(exhaustive.docs[i].score),
              std::bit_cast<uint32_t>(pruned.docs[i].score))
        << label << " rank " << i;
  }
}

} // namespace

class RescoreQueryTest : public LuxirTest {};

TEST_F(RescoreQueryTest, nativeDecayPruningMatchesExhaustiveResults) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int i = 0; i < 400; i++) {
    docs.push_back(flatdoc("id_s", std::to_string(i), "body_w", "alpha",
                          "v_i", (i * 37) % 401 - 200));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  TermQuery child("body_w", "alpha");
  for (auto name : {"gauss_decay", "exp_decay", "linear_decay"}) {
    std::string expression = fmt::format("score * {}(v_i, 0, 50, 10, 0.3)", name);
    auto* program = parseValue(arena, *schema, expression);
    RescoreQuery query(&child, program);
    expectSameTopK(*reader, query, name);
  }
}

TEST_F(RescoreQueryTest, scoredWindowsResumeWithDeletes) {
  using Use = Query::ExecutionUse;
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int i = 0; i < 4800; i++) {
    Doc doc = flatdoc("id", std::to_string(i),
                      "body_w", i % 3 == 0 ? "alpha alpha beta" : "alpha beta beta",
                      "v_i", 1 + i % 5);
    if (i % 4 != 0) doc.push_back(flatdoc("m_is", vec_i(2, i % 7 + 1))[0]);
    docs.push_back(std::move(doc));
    if (i == 2399) {
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
      docs.clear();
    }
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("12", UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  TermQuery alpha("body_w", "alpha"), beta("body_w", "beta");
  Query* terms[] = {&alpha, &beta};
  BooleanQuery conjunction(terms, {}, {}, {}), disjunction({}, terms, {}, {});
  for (Query* child : {static_cast<Query*>(&alpha), static_cast<Query*>(&conjunction),
                       static_cast<Query*>(&disjunction)}) {
    for (auto text : {"score * 3", "v_i * score", "score * (1 + def(max(m_is), 0))",
                      "score * (1 + log1p(max(0, v_i)))",
                      "score * (1 + exp_decay(v_i, 0, 3))"}) {
      SCOPED_TRACE(text);
      RescoreQuery query(child, parseValue(arena, *schema, text));
      MemPool pool;
      Query::Context context(pool, *reader);
      auto* weight = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING, 0.37f);
      for (auto& segment : reader->segments()) {
        auto* live = segment.liveDocSet();
        auto* supplier = weight->scorerSupplier(pool, segment);
        ASSERT_NE(nullptr, supplier);
        auto plan = supplier->planBulk(Use::SCORED_WINDOWS, {});
        ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
        auto* bulk = supplier->buildBulk(pool, plan);
        ASSERT_NE(nullptr, bulk);
        bulk->setTopKDepth(10, true);
        auto* pull = query.createWeight(context, Query::NEED_SCORES, 0.37f)
            ->createScorer(pool, segment);
        float floor = std::numeric_limits<float>::lowest();
        for (int32_t min = 0; min < segment.maxDoc();) {
          int32_t max = std::min(min + 257, segment.maxDoc());
          ScoreWindow out;
          int32_t next = bulk->scoreNextWindow(out, live, min, max, floor);
          int32_t end = std::min(next, max);
          int32_t i = 0;
          for (int32_t doc = pull->docId() < min ? pull->advance(min) : pull->docId();
               doc < end; doc = pull->next()) {
            if (live != nullptr && !live->get(doc)) continue;
            float score = pull->score();
            if (score < floor) continue;
            ASSERT_LT(i, out.size);
            EXPECT_EQ(doc, out.docs[i]);
            EXPECT_EQ(std::bit_cast<uint32_t>(score), std::bit_cast<uint32_t>(out.scores[i]));
            i++;
          }
          ASSERT_EQ(i, out.size);
          if (i != 0) floor = std::max(floor, out.scores[i - 1]);
          ASSERT_GT(end, min);
          min = end;
        }
      }
    }
  }
}

TEST_F(RescoreQueryTest, unsupportedScoredPlansStayOnPull) {
  using Use = Query::ExecutionUse;
  CollectionHelper helper;
  std::vector<Doc> docs(512, flatdoc("body_w", "alpha beta", "cat_s", "keep", "v_i", 1));
  docs[0].push_back(flatdoc("m_is", vec_i(2, 3))[0]);
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  TermQuery alpha("body_w", "alpha"), beta("body_w", "beta");
  Query* terms[] = {&alpha, &beta};
  MemPool pool;
  Query::Context context(pool, *reader);
  TermQuery keep("cat_s", "keep"), negative("body_w", "alpha", -1.0f);
  Query* gate[] = {&keep};
  BooleanQuery filtered(terms, {}, {}, gate), excluded(terms, {}, gate, {});
  MinScoreQuery threshold(&alpha, 0.01f);
  for (auto [child, expr] : {
           std::pair<Query*, const char*>{&alpha, "score * (score > 1 ? 3 : 1)"},
           {&threshold, "score * 3"}, {&filtered, "score * 3"},
           {&excluded, "score * 3"}, {&negative, "score * 3"},
           {&alpha, "score * max(m_is)"}, {&alpha, "v_i"},
           {&alpha, "score * -1"}}) {
    RescoreQuery query(child, parseValue(arena, *schema, expr));
    auto* weight = query.createWeight(context, Query::NEED_SCORES);
    auto* supplier = weight->scorerSupplier(pool, reader->segments()[0]);
    EXPECT_EQ(Query::ScorerSupplier::BulkAnswer::NO,
              supplier->planBulk(Use::SCORED_WINDOWS, {}).available) << expr;
  }
}

TEST_F(RescoreQueryTest, filteredCollapseNamesAndFacetsMatchPull) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int i = 0; i < 2400; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "body_w", "alpha",
        "v_i", 1 + i % 5, "group_s", std::to_string(i % 23),
        "cat_s", i % 4 == 1 ? "skip" : "keep"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("12", UpdateMessage::COMMIT).success);
  auto collapsed = [&](int limit) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q");
    auto inner = qb::match(top.mr(), "body_w", "alpha");
    inner.name = "inner";
    top.rawQuery() = qb::rescore(top.mr(), inner, "score * v_i");
    top.rawQuery().name = "outer";
    top.matchFilter("cat_s", "keep").fields({"id"}).getScores()
        .matchedQueries(true).documentFormat(api::DocFormat::COLUMNS).countLimit().limit(limit);
    auto& docList = std::get<api::TopDocs>(top.rawOp().kind);
    auto* collapse = api::build::allocMessage<api::Collapse>(top.mr());
    api::build::allocArray(collapse->field, 1, top.mr())[0] = "group_s";
    docList.collapse = collapse;
    top.facet("categories", "cat_s");
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req;
  };
  auto actual = collapsed(10);
  auto expected = [&] {
    TermQuery::disableScoredBulkForTests = true;
    auto restore = scope_guard([]() noexcept { TermQuery::disableScoredBulkForTests = false; });
    return collapsed(-1);
  }();
  ASSERT_TRUE(actual->ok() && expected->ok());
  EXPECT_EQ(expected->getMatchCount(), actual->getMatchCount());
  const auto& a = *actual->docList();
  const auto& e = *expected->docList();
  const auto& ids = std::get<api::ColStr>(a.columns.at("id").kind).v;
  const auto& scores = std::get<api::ColFloat>(a.columns.at("_score_").kind).v;
  const auto& named = std::get<api::ColVal>(a.columns.at("_matched_queries_").kind).v;
  ASSERT_EQ(10u, ids.size());
  for (size_t i = 0; i < ids.size(); i++) {
    EXPECT_EQ(std::get<api::ColStr>(e.columns.at("id").kind).v[i], ids[i]);
    EXPECT_EQ(std::bit_cast<uint32_t>(std::get<api::ColFloat>(e.columns.at("_score_").kind).v[i]),
              std::bit_cast<uint32_t>(scores[i]));
    const auto& match = std::get<api::Map>(named[i].kind).fields;
    const auto& pullMatch = std::get<api::Map>(
        std::get<api::ColVal>(e.columns.at("_matched_queries_").kind).v[i].kind).fields;
    for (auto name : {"inner", "outer"}) {
      EXPECT_EQ(std::bit_cast<uint32_t>(std::get<float>((*pullMatch.find(name))->kind)),
                std::bit_cast<uint32_t>(std::get<float>((*match.find(name))->kind)));
    }
    EXPECT_EQ(scores[i], std::get<float>((*match.find("outer"))->kind));
  }
  auto facet = [](const api::DocList& list) {
    return std::get<api::FacetResult>((*list.ops.find("categories"))->kind).counts[0];
  };
  EXPECT_EQ(facet(e), facet(a));
}

TEST_F(RescoreQueryTest, sumPlansWithExactCountAndFacets) {
  struct Case { int terms; bool any; bool ties; std::optional<bool> windows; int depth = 10; bool tiny = false; };
  constexpr Case cases[] = {
    {1, false, false, true}, {2, true, false, true}, {3, false, true, true},
    {5, false, false, true}, {17, false, false, true}, {17, false, true, std::nullopt},
    {3, true, false, false}, {3, false, true, true, 100},
    {2, false, false, false, 10, true},
  };
  for (int segments : {1, 3}) {
    SCOPED_TRACE(segments);
    CollectionHelper helper;
    for (int seg = 0; seg < segments; seg++) {
      std::vector<Doc> docs;
      for (int i = 0; i < 4600; i++) {
        std::string body;
        for (int term = 0; term < 17; term++) {
          if (i % 128 >= term) body += fmt::format(" distinct{}", term);
          if (i % 128 < 112) body += fmt::format(" tied{}", term);
        }
        if (i < 301) body += " narrow0";
        if (i == 0 || (i >= 301 && i < 601)) body += " narrow1";
        docs.push_back(flatdoc("id", fmt::format("{}-{}", seg, i), "body_w", body,
            "v_i", i < 512 ? 12 : 0, "cat_s", i % 2 ? "a" : "b"));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    ASSERT_TRUE(helper.deleteById("0-8", UpdateMessage::COMMIT).success);
    for (auto [n, any, ties, windows, depth, tiny] : cases) {
      SCOPED_TRACE(fmt::format("terms={} any={} ties={} depth={} tiny={}", n, any, ties, depth, tiny));
      for (bool facet : {false, true}) {
        auto search = [&](bool exhaustive) {
          auto req = localReq(helper.getSearchEngine());
          auto& top = req->collection("main").topDocs("q");
          std::vector<api::Query> terms;
          for (int term = 0; term < n; term++) {
            auto text = fmt::format("{}{}", tiny ? "narrow" : ties ? "tied" : "distinct", term);
            auto query = qb::match(top.mr(), "body_w", text);
            terms.push_back(term == 0 ? query
                : qb::boost(top.mr(), query, std::ldexp(1.0f, -20 - term % 8)));
          }
          api::Query sum = n == 1 ? terms.front()
              : any ? qb::boolean(top.mr(), std::span<const api::Query>{}, terms)
                    : qb::boolean(top.mr(), terms);
          top.rawQuery() = qb::rescore(top.mr(), sum, "score * v_i");
          top.fields({"id"}).getScores().limit(exhaustive ? -1 : depth).countLimit();
          if (facet) top.facet("categories", "cat_s");
          req->execute(false);
          EXPECT_TRUE(req->ok()) << req->errorMsg();
          return req;
        };
        int64_t evaluated;
        auto got = [&] {
          SkipStatsScope stats;
          auto result = search(false);
          evaluated = SkipStats::rescoreWindowDocs;
          if (depth == 100) {
            EXPECT_GT(SkipStats::conjDenseScoredWindows, 0);
          }
          return result;
        }();
        auto want = [&] {
          TermQuery::disableScoredBulkForTests = true;
          auto restore = scope_guard([]() noexcept { TermQuery::disableScoredBulkForTests = false; });
          return search(true);
        }();
        ASSERT_TRUE(want->ok() && got->ok());
        EXPECT_EQ(want->getMatchCount(), got->getMatchCount());
        // std::sort may retain ties on a given library. In that case the
        // large tied plan may score windows, with the same pull bits.
        if (windows) {
          EXPECT_EQ(*windows, evaluated > 0) << "facet=" << facet;
        }
        if (windows.value_or(false) && depth == 10 && (facet || n <= 5)) {
          EXPECT_LT(evaluated, got->getMatchCount()) << "facet=" << facet;
        }
        const auto& gotIds = std::get<api::ColStr>(got->docList()->columns.at("id").kind).v;
        const auto& wantIds = std::get<api::ColStr>(want->docList()->columns.at("id").kind).v;
        auto gotScores = resultScores(*got);
        auto wantScores = resultScores(*want);
        ASSERT_EQ((size_t)(tiny ? segments : depth), gotIds.size());
        for (size_t i = 0; i < gotIds.size(); i++) {
          EXPECT_EQ(wantIds[i], gotIds[i]);
          EXPECT_EQ(std::bit_cast<uint32_t>(wantScores[i]), std::bit_cast<uint32_t>(gotScores[i]));
        }
        if (facet) {
          auto categories = [](const LocalReq& req) -> const api::FacetResult* {
            for (const auto* response : req.responses | std::views::reverse) {
              auto* op = response->proto.ops.find("q");
              if (op == nullptr || (*op)->docList() == nullptr) continue;
              auto* value = (*op)->docList()->ops.find("categories");
              if (value != nullptr) return (*value)->facetResult();
            }
            return nullptr;
          };
          const auto* a = categories(*got);
          const auto* b = categories(*want);
          ASSERT_NE(nullptr, a);
          ASSERT_NE(nullptr, b);
          ASSERT_EQ((tiny ? 1u : 2u), a->counts.size());
          EXPECT_TRUE(std::ranges::equal(a->counts, b->counts));
        }
      }
    }
  }
}

TEST_F(RescoreQueryTest, scoredWindowsSkipColumnZonesAndResume) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  constexpr int32_t zone = NumColumnFormat::LEAF_ZONE_SIZE;
  for (int32_t i = 0; i < 9 * zone; i++) {
    // The second zone beats the first and can latch a high child floor if
    // it sees its local factor. The last wins with a lower child score.
    int32_t value = i < zone ? 10 : i < 2 * zone ? 11 : i >= 8 * zone ? 64 : 0;
    docs.push_back(flatdoc("id", std::to_string(i), "v_i", value,
        "best_first_i", i < zone ? 10 : 0,
        "body_w", i < 2 * zone ? "alpha alpha alpha alpha alpha alpha alpha alpha"
                               : "alpha padding padding padding padding padding padding padding"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  TermQuery term("body_w", "alpha");
  for (auto [field, expected] : {std::pair{"best_first_i", zone}, {"v_i", 3 * zone}}) {
    SCOPED_TRACE(field);
    RescoreQuery query(&term, parseValue(arena, *schema, fmt::format("score * {}", field)));
    MemPool pool;
    Query::Context context(pool, *reader);
    auto& segment = reader->segments().front();
    auto* supplier = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING)
        ->scorerSupplier(pool, segment);
    auto plan = supplier->planBulk(Query::ExecutionUse::SCORED_WINDOWS, {});
    ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
    auto* bulk = supplier->buildBulk(pool, plan);
    ASSERT_NE(nullptr, bulk);
    auto* raw = term.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment);
    TopDocsCollector oracle(10);
    for (int32_t doc = raw->next(); doc != PostingsReader::END; doc = raw->next()) {
      int value = doc < zone ? 10 : doc < 2 * zone ? 11 : doc >= 8 * zone ? 64 : 0;
      if (field == std::string_view("best_first_i")) value = doc < zone ? 10 : 0;
      oracle.collect(segment.ord, doc, (float)((double)raw->score() * value));
    }
    auto want = oracle.sort();
    ASSERT_EQ(10u, want.size());
    EXPECT_EQ(field == std::string_view("v_i") ? 8 * zone : 0, want.front().doc.docId());
    TopDocsCollector collector(10);
    SkipStatsScope stats;
    collectTopKWindowed(segment.ord, bulk, nullptr, collector, nullptr, segment.maxDoc());
    auto got = collector.sort();
    ASSERT_EQ(want.size(), got.size());
    for (size_t i = 0; i < got.size(); i++) {
      EXPECT_EQ(want[i].doc, got[i].doc);
      EXPECT_EQ(std::bit_cast<uint32_t>(want[i].score),
                std::bit_cast<uint32_t>(got[i].score));
    }
    EXPECT_GT(SkipStats::rescoreWindowDocs, 0);
    EXPECT_LE(SkipStats::rescoreWindowDocs, expected);
  }
}

TEST_F(RescoreQueryTest, clippedImpactBoundDoesNotCoverTheRestOfTheZone) {
  CollectionHelper helper;
  constexpr int32_t block = Postings::DOCS_BLOCK_SIZE;
  constexpr int32_t zone = NumColumnFormat::LEAF_ZONE_SIZE;
  std::vector<Doc> docs;
  for (int32_t i = 0; i < 4 * zone; i++) {
    docs.push_back(flatdoc("v_i", i < zone ? 2 : 1,
        "body_w", i < block ? "alpha padding padding padding padding padding padding padding"
                            : "alpha alpha alpha alpha alpha alpha alpha alpha"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  TermQuery term("body_w", "alpha");
  RescoreQuery query(&term, parseValue(arena, *schema, "score * v_i"));
  MemPool pool;
  Query::Context context(pool, *reader);
  auto& segment = reader->segments().front();
  auto* raw = term.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment);
  ASSERT_EQ(0, raw->next());
  float weak = raw->score() * 2.0f;
  ASSERT_EQ(block, raw->advance(block));
  float strong = raw->score() * 2.0f;
  ASSERT_GT(strong, weak);
  float floor = std::midpoint(weak, strong);
  auto* supplier = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING)
      ->scorerSupplier(pool, segment);
  auto plan = supplier->planBulk(Query::ExecutionUse::SCORED_WINDOWS, {});
  ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
  auto* bulk = supplier->buildBulk(pool, plan);
  ASSERT_NE(nullptr, bulk);
  bulk->setTopKDepth(10, true);

  ScoreWindow window;
  EXPECT_GE(bulk->scoreNextWindow(window, nullptr, 0, block, floor), block);
  EXPECT_EQ(0, window.size);
  bulk->scoreNextWindow(window, nullptr, block, zone, floor);
  ASSERT_GT(window.size, 0);
  EXPECT_EQ(block, window.docs[0]);
  EXPECT_EQ(std::bit_cast<uint32_t>(strong), std::bit_cast<uint32_t>(window.scores[0]));
}

TEST_F(RescoreQueryTest, factorsNarrowOnlyAfterMultiplication) {
  constexpr double factor = 1.0 + 0x1.fffffep-25;
  CollectionHelper helper;
  std::vector<Doc> docs(1024, flatdoc("body_w", "alpha", "v_d", factor));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  TermQuery term("body_w", "alpha");
  MemPool pool;
  Query::Context context(pool, *reader);
  auto& segment = reader->segments().front();
  auto* raw = term.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment);
  ASSERT_EQ(0, raw->next());
  float unscaled = raw->score();
  float want = (float)((double)unscaled * factor);
  ASSERT_NE(want, unscaled * (float)factor);
  for (const auto& source : {std::string("v_d"), fmt::format("{:.17g}", factor)}) {
    SCOPED_TRACE(source);
    auto text = fmt::format("score * {}", source);
    RescoreQuery query(&term, parseValue(arena, *schema, text));
    auto* supplier = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING)
        ->scorerSupplier(pool, segment);
    auto plan = supplier->planBulk(Query::ExecutionUse::SCORED_WINDOWS, {});
    ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
    auto* bulk = supplier->buildBulk(pool, plan);
    ASSERT_NE(nullptr, bulk);
    bulk->setTopKDepth(10, true);
    ScoreWindow window;
    bulk->scoreNextWindow(window, nullptr, 0, segment.maxDoc(), want);
    ASSERT_GT(window.size, 0);
    EXPECT_EQ(0, window.docs[0]);
    EXPECT_EQ(std::bit_cast<uint32_t>(want), std::bit_cast<uint32_t>(window.scores[0]));
  }
}

TEST_F(RescoreQueryTest, liveFactorFloorOnBestLast) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  constexpr int32_t zone = NumColumnFormat::LEAF_ZONE_SIZE;
  for (int32_t i = 0; i < 12 * zone; i++) {
    bool strong = i < zone || i >= 11 * zone;
    docs.push_back(flatdoc("id", std::to_string(i), "v_i", 100 + i / zone,
        "body_w", strong ? "alpha alpha alpha alpha alpha alpha alpha alpha"
                         : "alpha padding padding padding padding padding padding padding"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  TermQuery term("body_w", "alpha");
  RescoreQuery query(&term, parseValue(arena, *schema, "score * v_i"));
  auto want = collect(*reader, query, false, 10);
  auto pull = collect(*reader, query, true, 10);
  MemPool pool;
  Query::Context context(pool, *reader);
  auto& segment = reader->segments().front();
  auto* supplier = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING)
      ->scorerSupplier(pool, segment);
  auto plan = supplier->planBulk(Query::ExecutionUse::SCORED_WINDOWS, {});
  ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
  auto* bulk = supplier->buildBulk(pool, plan);
  ASSERT_NE(nullptr, bulk);
  TopDocsCollector collector(10);
  SkipStatsScope stats;
  collectTopKWindowed(segment.ord, bulk, nullptr, collector, nullptr, segment.maxDoc());
  auto got = collector.sort();
  ASSERT_EQ(want.docs.size(), got.size());
  for (size_t i = 0; i < got.size(); i++) {
    EXPECT_EQ(want.docs[i].doc, got[i].doc);
    EXPECT_EQ(std::bit_cast<uint32_t>(want.docs[i].score),
              std::bit_cast<uint32_t>(got[i].score));
  }
  EXPECT_LT(SkipStats::rescoreRawDocs, segment.maxDoc() / 2);
  EXPECT_LE(SkipStats::rescoreWindowDocs,
            pull.visited + 2 * (int32_t)BoundValueProgram::SCALAR_BLOCK_SIZE);
}

TEST_F(RescoreQueryTest, sparseFirstZoneKeepsLaterZonePruning) {
  constexpr int32_t zone = NumColumnFormat::LEAF_ZONE_SIZE;
  constexpr int32_t zoneCount = 80;
  constexpr int32_t maxDepth = zone + 8;
  auto factor = [](int32_t doc) {
    int32_t leaf = doc / zone;
    return leaf == 2 || leaf % 8 == 1 ? 100000 + doc * 7919 % 100000 : doc % 3;
  };
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < zoneCount * zone; doc++) {
    bool dense = doc / zone == 1 || doc / zone == 2;
    docs.push_back(flatdoc("body_w", dense || doc % 64 == 2 ? "alpha" : "other",
                           "v_i", factor(doc)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  TermQuery term("body_w", "alpha");
  RescoreQuery query(&term, parseValue(arena, *schema, "score * v_i"));
  MemPool pool;
  Query::Context context(pool, *reader);
  auto& segment = reader->segments().front();
  auto* raw = term.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment);
  TopDocsCollector oracle(maxDepth);
  for (int32_t doc = raw->next(); doc != PostingsReader::END; doc = raw->next()) {
    oracle.collect(segment.ord, doc, (float)((double)raw->score() * factor(doc)));
  }
  auto want = oracle.sort();
  ASSERT_EQ((size_t)maxDepth, want.size());

  for (auto [depth, countLimit] : {std::pair{10, 0}, {maxDepth, 0}, {4, 256}}) {
    SCOPED_TRACE(fmt::format("depth={} countLimit={}", depth, countLimit));
    auto* supplier = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING)
        ->scorerSupplier(pool, segment);
    auto plan = supplier->planBulk(Query::ExecutionUse::SCORED_WINDOWS, {});
    ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
    auto* bulk = supplier->buildBulk(pool, plan);
    ASSERT_NE(nullptr, bulk);
    TopDocsCollector collector(depth);
    MaxScoreAccumulator accumulator;
    accumulator.holdUntilHits(countLimit, false);
    SkipStatsScope stats;
    collectTopKWindowed(segment.ord, bulk, nullptr, collector, &accumulator, segment.maxDoc());
    if (countLimit != 0) {
      EXPECT_GE(collector.totalHits(), countLimit);
      EXPECT_TRUE(collector.countIncomplete);
    }
    auto got = collector.sort();
    ASSERT_EQ((size_t)depth, got.size());
    for (size_t i = 0; i < got.size(); i++) {
      EXPECT_EQ(want[i].doc, got[i].doc);
      EXPECT_EQ(std::bit_cast<uint32_t>(want[i].score), std::bit_cast<uint32_t>(got[i].score));
    }
    // The two dense zones and the sparse zones with competitive bounds.
    EXPECT_GT(SkipStats::rescoreRawDocs, 0);
    EXPECT_LE(SkipStats::rescoreRawDocs, 2 * zone + (zoneCount / 8 + 2) * 8);
  }
}

TEST_F(RescoreQueryTest, risingFloorStopsSegmentBeforeProbingMoreZones) {
  constexpr int32_t zone = NumColumnFormat::LEAF_ZONE_SIZE;
  constexpr float multiplier = 1.25f;
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int32_t i = 0; i < 24 * zone; i++) {
    docs.push_back(flatdoc("body_w", "alpha", "v_i", i % 2 == 0 ? 10 : 1));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto schema = helper.collection().getSchema();
  auto& segment = reader->segments().front();
  MemPool pool;
  Query::Context context(pool, *reader);
  TermQuery term("body_w", "alpha");
  auto* pull = term.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment);
  ASSERT_EQ(0, pull->next());
  float tie = (float)((double)pull->score() * 10) * multiplier;
  google::protobuf::Arena arena;
  RescoreQuery query(&term, parseValue(arena, *schema, "score * v_i"));
  auto* supplier = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING,
                                      multiplier)
      ->scorerSupplier(pool, segment);
  auto plan = supplier->planBulk(Query::ExecutionUse::SCORED_WINDOWS, {});
  ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
  auto* bulk = supplier->buildBulk(pool, plan);
  ASSERT_NE(nullptr, bulk);

  SkipStatsScope stats;
  ScoreWindow window;
  int32_t next = bulk->scoreNextWindow(window, nullptr, 0, segment.maxDoc(), tie);
  ASSERT_GT(next, 0);
  ASSERT_LE(next, zone);
  ASSERT_GT(window.size, 0);
  EXPECT_EQ(0, window.docs.front());
  EXPECT_EQ(std::bit_cast<uint32_t>(tie), std::bit_cast<uint32_t>(window.scores.front()));
  ASSERT_EQ(1, SkipStats::rescoreZoneProbes);

  float aboveTie = std::nextafter(tie, std::numeric_limits<float>::infinity());
  EXPECT_EQ(PostingsReader::END,
            bulk->scoreNextWindow(window, nullptr, next, segment.maxDoc(), aboveTie));
  EXPECT_EQ(0, window.size);
  EXPECT_EQ(1, SkipStats::rescoreZoneProbes);
}

TEST_F(RescoreQueryTest, scoredWindowRetainsRoundedTie) {
  CollectionHelper helper;
  std::vector<Doc> docs(2048, flatdoc("body_w", "alpha"));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  auto& segment = reader->segments()[0];
  MemPool pool;
  Query::Context context(pool, *reader);
  TermQuery term("body_w", "alpha");
  auto* pull = term.createWeight(context, Query::NEED_SCORES)->createScorer(pool, segment);
  ASSERT_TRUE(std::isfinite(pull->getScoreBounds(PostingsReader::END).hi));
  ASSERT_EQ(0, pull->next());
  const float rawScore = pull->score();
  // Find a reachable positive child score whose rounded product divides back
  // to the next float. A single exact floor must keep this doc.
  float boost = 1.5f / rawScore;
  google::protobuf::Arena arena;
  auto* program = parseValue(arena, *schema, "score * 3");
  for (int attempt = 0; attempt < 64; attempt++) {
    float childScore = boost * rawScore;
    float floor = childScore * 3.0f;
    if (floor / 3.0f > childScore) {
      TermQuery scaled("body_w", "alpha", boost);
      RescoreQuery query(&scaled, program);
      auto* weight = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
      auto* supplier = weight->scorerSupplier(pool, segment);
      auto plan = supplier->planBulk(Query::ExecutionUse::SCORED_WINDOWS, {});
      ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, plan.available);
      auto* bulk = supplier->buildBulk(pool, plan);
      ASSERT_NE(nullptr, bulk);
      ScoreWindow out;
      bulk->scoreNextWindow(out, nullptr, 0, 1, floor);
      ASSERT_EQ(1, out.size);
      EXPECT_EQ(floor, out.scores[0]);
      return;
    }
    boost = std::nextafter(boost, std::numeric_limits<float>::infinity());
  }
  FAIL() << "no rounded tie in test data";
}

TEST_F(RescoreQueryTest, columnWindowBoundsMatchExhaustiveResults) {
  CollectionHelper helper;
  std::mt19937 gen((uint32_t)rng_seed);
  auto jitter = [&](int span) { return (int)(gen() % (uint32_t)span); };
  std::vector<Doc> docs;
  for (int i = 0; i < 6000; i++) {
    // Values cluster by leaf-sized doc range with many ties, so per-leaf
    // bounds differ and ties recur across and within leaves.
    int cluster = (i / 512) % 7;
    Doc doc = flatdoc("id_s", std::to_string(i),
                      "body_w", i % 3 == 0 ? "alpha beta" : "alpha",
                      "v_i", cluster * 40 - 120 + jitter(4),
                      "d_d", (double)(cluster - 3) * 2.5 + jitter(3) * 0.25,
                      "when_dt", int64_t{1700000000000} + cluster * 3600000,
                      "m_is", vec_i(cluster - 3, jitter(5)));
    if (jitter(3) != 0) {
      doc.push_back(flatdoc("sp_i", cluster * 11 - 30 + jitter(3))[0]);
    }
    docs.push_back(std::move(doc));
    if (i == 3100) {
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
      docs.clear();
    }
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  AllQuery all;
  TermQuery term("body_w", "alpha");
  // Every eligible shape, plus those the bounds must leave unproven.
  for (std::string_view expression : {
           "v_i", "2.5 * v_i", "-v_i", "0 - v_i * 1.5", "abs(v_i)",
           "d_d", "d_d * -2.0", "v_i + d_d",
           "def(sp_i, 0)", "def(sp_i, 1000) * 2", "-def(sp_i, -3)",
           "1 / (abs(v_i) + 1)", "1 / (abs(def(sp_i, 7)) + 1)",
           "sqrt(abs(v_i))", "log(abs(v_i) + 1)", "log1p(abs(d_d))",
           "pow(v_i, 2)", "pow(abs(v_i) + 1, 0.5)", "pow(abs(v_i) + 1, -1)",
           "v_i > 20 ? v_i : 0 - v_i", "def(sp_i, 0) > 5 ? 3 : 1",
           "max(v_i, def(sp_i, 0))", "min(v_i, d_d * 4)",
           "score * def(sp_i, 1)", "score + v_i", "min(score, v_i)",
           "max(score, d_d)", "(score + v_i) / 2", "score - v_i",
           "gauss_decay(v_i, 0, 50, 10, 0.3)",
           "score * exp_decay(def(sp_i, 0), 0, 20)",
           "linear_decay(when_dt, 1700000000000, 3600000)",
           "max(m_is) + v_i", "min(m_is) * 2", "count(m_is) + d_d"}) {
    auto* program = parseValue(arena, *schema, expression);
    for (Query* child : {(Query*)&all, (Query*)&term}) {
      RescoreQuery query(child, program);
      for (int64_t count : {3, 7, 25}) {
        expectSameTopK(*reader, query, expression, count);
      }
      expectSameTopK(*reader, query, expression, 7, 0.25f);
    }
  }
}

TEST_F(RescoreQueryTest, columnWindowsSkipWithoutChildBlocks) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int i = 0; i < 5000; i++) {
    docs.push_back(flatdoc("id_s", std::to_string(i), "v_i", 4 - i / 1000));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  AllQuery all;
  RescoreQuery query(&all, parseValue(arena, *schema, "1 + v_i * 2"));
  TopKResult pruned = collect(*reader, query, true, 5);
  TopKResult exhaustive = collect(*reader, query, false, 5);
  expectSameTopK(*reader, query, "1 + v_i * 2", 5);
  EXPECT_EQ(5000, exhaustive.visited);
  // Once the heap holds the top value, the lower leaves are skipped.
  EXPECT_LT(pruned.visited, exhaustive.visited / 2);
}

TEST_F(RescoreQueryTest, recencyWindowBoundsWithMissingDates) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  constexpr int64_t now = 1700000000000, day = 86400000;
  for (int i = 0; i < 6000; ++i) {
    auto& doc = docs.emplace_back(flatdoc("id", std::to_string(i)));
    if (i % 3 != 0) doc.push_back({"when_dt", i < 4000 ? now - 7 * day : now});
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  auto* program = parseValue(arena, *schema, fmt::format(
      "score * (1 + 0.5 * exp_decay(when_dt, {}, {}, 0, 0.5, 0))", now, day));
  MemPool pool;
  auto* bound = program->bind(pool, reader->segments()[0], program->resolveFields(pool, *reader));
  auto score = ValueBounds::floatingRange(1.0, 1.0);
  EXPECT_DOUBLE_EQ(1.5, bound->boundsForScore(score).doubleMax);
  ASSERT_TRUE(bound->hasColumnWindows());
  EXPECT_GT(bound->columnWindowUpTo(0), 1);
  const auto& old = bound->boundsForColumnWindow(score);
  EXPECT_EQ(BoundsCertainty::BOUNDED, old.certainty);
  EXPECT_FALSE(old.mayBeMissing);
  EXPECT_DOUBLE_EQ(1.0, old.doubleMin);
  EXPECT_NEAR(1 + 0.5 / 128, old.doubleMax, 1e-12);

  AllQuery all;
  RescoreQuery query(&all, program);
  expectSameTopK(*reader, query, "recency");
}

// Whether a multi-valued field's column gets per-leaf bounds is decided per
// segment, by whether any document there holds two values.
TEST_F(RescoreQueryTest, arrayFieldWindowsMatchExhaustiveResults) {
  CollectionHelper helper;
  helper.clear();
  helper.getIndexWriter()->setMergeFactor(100);
  std::mt19937 gen((uint32_t)rng_seed);
  auto jitter = [&](int span) { return (int)(gen() % (uint32_t)span); };
  constexpr int PER_SEGMENT = 3000;
  int next = 0;
  auto makeDoc = [&](int i, bool twoValues) {
    // Neighboring leaves differ and the peak is in the second segment, so a
    // leaf looked up there by the wrong rank would skip the best documents.
    int cluster = (i / 512) * 5 % 17;
    int64_t n = (cluster - 6) * 40 + jitter(4);
    double d = (double)(cluster - 6) * 2.5 + jitter(3) * 0.25;
    Doc doc = flatdoc("id", std::to_string(i), "n_is", twoValues ? vec_i(n, n + 1) : vec_i(n),
                      "d_ds", twoValues ? std::vector<double>{d, d - 40.0} : std::vector<double>{d},
                      "f_fs", std::vector<double>{d}, "v_i", n);
    // Missing, an empty array, or a value; NaN evaluates as missing.
    int kind = jitter(4);
    if (kind == 0) doc.push_back({"sp_is", std::vector<int64_t>{}});
    if (kind > 1) doc.push_back({"sp_is", vec_i(cluster * 11 - 30 + jitter(3))});
    bool nan = jitter(700) == 0;
    doc.push_back({"nan_ds", std::vector<double>{nan ? std::numeric_limits<double>::quiet_NaN() : d}});
    return doc;
  };
  auto addSegment = [&](int twoValuesEvery) {
    std::vector<Doc> docs;
    for (int i = 0; i < PER_SEGMENT; i++, next++) {
      docs.push_back(makeDoc(next, twoValuesEvery != 0 && i % twoValuesEvery == 1));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  };
  auto check = [&](std::string_view label) {
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    auto schema = helper.collection().getSchema();
    google::protobuf::Arena arena;
    AllQuery all;
    for (std::string_view expression : {
             "min(n_is)", "max(n_is) * -1.5", "avg(n_is)", "median(n_is)", "def(sum(n_is), 0)",
             "score * (log(1.2 * max(min(n_is), 0) + 2) / 2.302585092994046)",
             "max(n_is * 2 + 1)", "max(abs(n_is))", "min(n_is) + max(d_ds)", "-min(d_ds)",
             "max(f_fs)", "min(f_fs) * -2", "1 / (abs(min(n_is)) + 1)", "min(n_is) * v_i",
             "def(min(sp_is), 0)", "def(max(sp_is), 1000)", "-def(min(sp_is), -3)", "count(sp_is)",
             "def(max(sp_is + v_i), 0)", "def(max(nan_ds), 0)", "-def(min(nan_ds), 100)",
             "gauss_decay(n_is, 0, 50, 10, 0.3)", "score * exp_decay(sp_is, 0, 20)",
             "exp_decay(sp_is, 0, 20, 0, 0.5, 0.4)"}) {
      RescoreQuery query(&all, parseValue(arena, *schema, expression));
      for (int64_t count : {3, 25}) {
        expectSameTopK(*reader, query, fmt::format("{}: {}", label, expression), count);
      }
    }
  };
  addSegment(0);
  check("one value");
  addSegment(4);
  addSegment(0);
  check("mixed segments");
  // An update gives documents of the first segment a second value, in a new one.
  std::vector<Doc> updates;
  for (int i = 0; i < 600; i++) updates.push_back(makeDoc(i * 2, i % 4 == 0));
  ASSERT_TRUE(helper.indexAll(updates, UpdateMessage::COMMIT).success);
  check("after update");
}

TEST_F(RescoreQueryTest, arrayFieldWindowsSkipInSingleValuedSegments) {
  google::protobuf::Arena arena;
  AllQuery all;
  for (bool twoValues : {false, true}) {
    CollectionHelper helper;
    helper.clear();
    std::vector<Doc> docs;
    for (int i = 0; i < 5000; i++) {
      int64_t n = 4 - i / 1000;
      docs.push_back(flatdoc("id", std::to_string(i),
                             "n_is", twoValues && i == 4999 ? vec_i(n, 3) : vec_i(n)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    auto schema = helper.collection().getSchema();
    std::string_view expression = "score * (log(1.2 * min(n_is) + 2) / 2.302585092994046)";
    RescoreQuery query(&all, parseValue(arena, *schema, expression));
    expectSameTopK(*reader, query, expression, 5);
    int64_t visited = collect(*reader, query, true, 5).visited;
    if (twoValues) {
      EXPECT_EQ(5000, visited);
    } else {
      EXPECT_LT(visited, 2500);
    }
  }
}

TEST_F(RescoreQueryTest, fieldMetadataBelongsToEachWeight) {
  CollectionHelper first("first");
  CollectionHelper second("second");
  ASSERT_TRUE(first.index(flatdoc("aaa_i", 1, "popularity_i", 3),
                          UpdateMessage::COMMIT).success);
  ASSERT_TRUE(second.index(flatdoc("popularity_i", 29), UpdateMessage::COMMIT).success);
  auto firstReader = first.getIndexWriter()->snapshots.readers.getReader();
  auto secondReader = second.getIndexWriter()->snapshots.readers.getReader();
  google::protobuf::Arena arena;
  auto schema = first.collection().getSchema();
  auto* program = parseValue(arena, *schema, "popularity_i");
  AllQuery all;
  ForcePrepareQuery forced(&all);
  for (bool prepare : {false, true}) {
    RescoreQuery query(prepare ? (Query*)&forced : &all, program);
    MemPool firstPool;
    MemPool secondPool;
    Query::Context firstContext(firstPool, *firstReader);
    Query::Context secondContext(secondPool, *secondReader);
    auto* firstWeight = query.createWeight(firstContext, Query::NEED_SCORES);
    auto* secondWeight = query.createWeight(secondContext, Query::NEED_SCORES);
    std::unique_ptr<Query::Weight::PreparedWeight> firstPrepared;
    std::unique_ptr<Query::Weight::PreparedWeight> secondPrepared;
    if (prepare) {
      Query::Weight::PrepareContext firstPrepare{*firstReader, {}, nullptr, nullptr};
      Query::Weight::PrepareContext secondPrepare{*secondReader, {}, nullptr, nullptr};
      firstPrepared = firstWeight->prepare(firstPrepare);
      secondPrepared = secondWeight->prepare(secondPrepare);
    }
    auto& firstSource = firstPrepared ? (Query::SegmentSource&)*firstPrepared : *firstWeight;
    auto& secondSource = secondPrepared ? (Query::SegmentSource&)*secondPrepared : *secondWeight;
    auto* firstScorer = firstSource.createScorer(firstPool, firstReader->segments()[0]);
    auto* secondScorer = secondSource.createScorer(secondPool, secondReader->segments()[0]);
    ASSERT_NE(nullptr, firstScorer);
    ASSERT_NE(nullptr, secondScorer);
    EXPECT_EQ(0, firstScorer->next());
    EXPECT_EQ(0, secondScorer->next());
    EXPECT_EQ(3, firstScorer->score());
    EXPECT_EQ(29, secondScorer->score());
    EXPECT_EQ(3, firstScorer->score());
    EXPECT_EQ("popularity_i", program->root().text);
  }
}

TEST_F(RescoreQueryTest, grammarExecutionPreservesMembershipAndAllowsNegativeScores) {
  CollectionHelper helper;
  helper.index(flatdoc("id_s", "one", "body_w", "alpha", "popularity_i", 1),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "five", "body_w", "alpha", "popularity_i", 5),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "other", "body_w", "beta", "popularity_i", 0),
               UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q")
      .exprQuery("rescore(body_w:alpha, neg(popularity_i))^2")
      .fields({"id_s"}).getScores().countLimit().limit(-1);
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ((std::vector<std::string>{"one", "five"}), resultIds(*req));
  EXPECT_EQ(2, req->getMatchCount());
  EXPECT_EQ((std::vector<float>{-2.0f, -10.0f}), resultScores(*req));

  auto baseline = localReq(helper.getSearchEngine());
  baseline->collection("main").topDocs("q").exprQuery("body_w:alpha")
      .fields({"id_s"}).getScores().limit(-1);
  baseline->execute(false);
  ASSERT_TRUE(baseline->ok()) << baseline->errorMsg();

  auto nested = localReq(helper.getSearchEngine());
  nested->collection("main").topDocs("q")
      .exprQuery("rescore(rescore(body_w:alpha,neg(score)),neg(score))")
      .fields({"id_s"}).getScores().limit(-1);
  nested->execute(false);
  ASSERT_TRUE(nested->ok()) << nested->errorMsg();
  EXPECT_EQ(resultIds(*baseline), resultIds(*nested));
  EXPECT_EQ(resultScores(*baseline), resultScores(*nested));
}

// A geo point column has geo bounds, not scalar ones; it must still bind as
// present, so a distance expression is neither refused nor pruned away.
TEST_F(RescoreQueryTest, geoDistanceOnPointColumnRanksLikeExhaustive) {
  CollectionHelper helper;
  for (int i = 0; i < 200; i++) {
    std::string id = std::to_string(i);
    if (i % 5 == 0) {
      helper.index(flatdoc("id_s", id), UpdateMessage::NO_COMMIT);
    } else {
      helper.index(flatdoc("id_s", id, "geo_p", std::vector<double>{-74.0 + i * 0.01, 40.7}),
                   UpdateMessage::NO_COMMIT);
    }
  }
  helper.commit();
  auto run = [&](const std::string& expr, int limit) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").exprQuery(expr).fields({"id_s"}).getScores().limit(limit);
    req->execute(false);
    EXPECT_TRUE(req->ok()) << expr << ": " << req->errorMsg();
    return resultIds(*req);
  };
  for (std::string expr : {
           "rescore(geo_p:*, div(50, add(50, geo_distance(geo_p, 40.7, -73.49))))",
           "rescore(*:*, def(div(50, add(50, geo_distance(geo_p, 40.7, -73.49))), 0))",
       }) {
    auto all = run(expr, -1);
    ASSERT_GE(all.size(), 5u) << expr;
    EXPECT_EQ(std::vector<std::string>(all.begin(), all.begin() + 5), run(expr, 5)) << expr;
    EXPECT_EQ("51", all[0]) << expr;
  }
}

// The fused form must give every doc the bits the interpreter gives it, and
// leave missing values and failures to the interpreter.
TEST_F(RescoreQueryTest, fusedProgramMatchesInterpreterBitForBit) {
  CollectionHelper helper;
  SplitMix64 rng(99);
  auto unit = [&] { return (double)(rng() >> 11) * 0x1p-53; };
  auto point = [&] {
    return std::vector<double>{unit() * 360.0 - 180.0, unit() * 180.0 - 90.0};
  };
  auto points = [&] { return std::vector<std::vector<double>>{point(), point()}; };
  for (int segment = 0; segment < 3; segment++) {
    for (int i = 0; i < 700; i++) {
      std::string id = std::to_string(segment) + "-" + std::to_string(i);
      int64_t num = (int64_t)(rng() % 1000000);
      double val = unit() * 100.0 - 50.0;
      // Every field is absent from some docs. The sparse child matches 1 in 32.
      std::string tag = i % 32 == 0 ? "alpha" : "beta";
      switch (i % 4) {
        case 0:
          helper.index(flatdoc("id_s", id, "body_w", tag, "num_i", num, "val_d", val,
                               "geo_p", point(), "geos_ps", points(),
                               "nums_is", std::vector<int64_t>{num, num / 2}));
          break;
        case 1: helper.index(flatdoc("id_s", id, "body_w", tag, "val_d", val, "geos_ps", points())); break;
        case 2: helper.index(flatdoc("id_s", id, "body_w", tag, "num_i", num, "geo_p", point())); break;
        default: helper.index(flatdoc("id_s", id, "body_w", tag)); break;
      }
    }
    helper.commit();
  }
  // A union that is counted while it is ranked cannot prune, so it reads by
  // bulk frame. The other children may prune and read by value.
  const std::string dense = "(body_w:alpha OR body_w:beta)";
  auto run = [&](const std::string& child, const std::string& expr, bool fused) {
    BoundValueProgram::disableFusedForTests = !fused;
    uint64_t before = BoundValueProgram::fusedProgramsForTests;
    uint64_t sequentialBefore = BoundValueProgram::fusedSequentialForTests;
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").exprQuery("rescore(" + child + ", " + expr + ")")
        .fields({"id_s"}).getScores().limit(-1);
    if (child == dense) top.limit(2099).countLimit();
    QueryPrep::disableWholeMembershipPlanForTests = child == dense;
    req->execute(false);
    QueryPrep::disableWholeMembershipPlanForTests = false;
    BoundValueProgram::disableFusedForTests = false;
    EXPECT_TRUE(req->ok()) << expr << ": " << req->errorMsg();
    uint64_t programs = BoundValueProgram::fusedProgramsForTests - before;
    uint64_t sequential = BoundValueProgram::fusedSequentialForTests - sequentialBefore;
    EXPECT_EQ(child == dense ? programs : 0, sequential) << child << " " << expr;
    return std::tuple{resultIds(*req), resultScores(*req), programs > 0};
  };
  for (std::string child : {std::string("*:*"), std::string("body_w:alpha"), dense})
  for (auto [expr, fuses] : std::vector<std::pair<std::string, bool>>{
           {"mul(score, div(log(add(mul(1.2, def(num_i, 0)), 2)), 2.302585092994046))", true},
           {"add(def(val_d, 1.5), sqrt(abs(def(val_d, 2))))", true},
           {"exp(div(def(num_i, 3), 1000000))", false},
           {"max(pow(abs(def(val_d, 0)), 1.5), log1p(def(num_i, 0)))", false},
           {"gauss_decay(geo_distance(geo_p, 52.37, 4.89), 0, 500000, 0, 0.1)", true},
           {"exp_decay(geo_distance(geos_ps, -33.8, 151.2), 0, 2000000, 1000, 0.5)", true},
           {"mul(score, linear_decay(geo_distance(geos_ps, 0, 179.9), 0, 9000000, 0, 0.2))", true},
           {"gauss_decay(def(num_i, 500), 1000, 400000, 10, 0.3)", false},
           {"exp_decay(def(val_d, 0.5), 1.25, 30, 0, 0.5)", true},
           {"exp_decay(num_i, 500000, 300000, 0, 0.5)", true},
           // A decay origin other than 0 leaves a subtraction beside the distance.
           {"gauss_decay(geo_distance(geo_p, 52.37, 4.89), 250000.5, 500000, 0, 0.1)", true},
           {"linear_decay(geo_distance(geos_ps, -33.8, 151.2), 1500000.25, 9000000, 1000, 0.5)", true},
           // The sixth argument scores a document without a value.
           {"gauss_decay(geo_distance(geo_p, 52.37, 4.89), 0, 500000, 0, 0.1, 0)", true},
           {"exp_decay(geo_distance(geos_ps, -33.8, 151.2), 0, 2000000, 1000, 0.5, 0.25)", true},
           {"exp_decay(num_i, 500000, 300000, 0, 0.5, 0.75)", true},
           {"def(max(nums_is), 0)", false},
       }) {
    auto [fusedIds, fusedScores, usedFused] = run(child, expr, true);
    auto [plainIds, plainScores, usedPlain] = run(child, expr, false);
    // The block scorer takes score * factor over the union, not this scorer.
    bool blocks = child == dense && expr.starts_with("mul(score, ");
    EXPECT_EQ(fuses && !blocks, usedFused) << child << " " << expr;
    EXPECT_FALSE(usedPlain) << expr;
    ASSERT_EQ(plainIds, fusedIds) << expr;
    ASSERT_EQ(plainScores.size(), fusedScores.size()) << expr;
    for (size_t i = 0; i < plainScores.size(); i++) {
      ASSERT_EQ(std::bit_cast<uint32_t>(plainScores[i]),
                std::bit_cast<uint32_t>(fusedScores[i])) << expr << " rank " << i;
    }
  }
}

// A field that is scalar now still reads segments written as arrays, where a
// document's values start at its value rank and not at its document rank.
TEST_F(RescoreQueryTest, fusedBulkReadFollowsValueRanksOfAScalarField) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(1000);
  auto setSchema = [&](api::FieldDef::MultiMode multi) {
    SchemaBuilder builder;
    auto& field = builder.field("n");
    field.type = api::FieldDef::FieldClass::INT;
    field.column = true;
    field.multi = multi;
    builder.set(helper.collection());
  };
  setSchema(api::FieldDef::MultiMode::ARRAY);
  std::vector<Doc> docs{flatdoc("id", "dead", "t_w", "x y", "n", std::vector<int64_t>{10, 11, 12})};
  for (int i = 1; i < 8; i++) {
    docs.push_back(flatdoc("id", std::string(1, (char)('a' + i)), "t_w", i % 2 ? "x" : "y",
                           "n", std::vector<int64_t>{100 * i}));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);
  setSchema(api::FieldDef::MultiMode::SINGLE);
  ASSERT_TRUE(helper.deleteById("dead", UpdateMessage::COMMIT).success);
  auto run = [&](bool fused) {
    BoundValueProgram::disableFusedForTests = !fused;
    uint64_t before = BoundValueProgram::fusedSequentialForTests;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").exprQuery("rescore((t_w:x OR t_w:y), sqrt(def(n, 0)))")
        .fields({"id"}).getScores().limit(5).countLimit();
    QueryPrep::disableWholeMembershipPlanForTests = true;
    req->execute(false);
    QueryPrep::disableWholeMembershipPlanForTests = false;
    BoundValueProgram::disableFusedForTests = false;
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(fused, BoundValueProgram::fusedSequentialForTests != before);
    return resultScores(*req);
  };
  auto fused = run(true);
  EXPECT_EQ(run(false), fused);
  ASSERT_EQ(5u, fused.size());
  EXPECT_EQ((float)std::sqrt(700.0), fused.front());
  EXPECT_EQ((float)std::sqrt(300.0), fused.back());
}

// A rescore matches whatever its child matched, so over *:* it inherits
// "matches all docs" - but it reorders what it matched, so TopDocs must not
// take the match-all shortcut of ranking the domain's first K in doc order.
TEST_F(RescoreQueryTest, rescoredMatchAllStillRanks) {
  CollectionHelper helper;
  for (int i = 1; i <= 4; i++) {
    helper.index(flatdoc("id_s", std::to_string(i), "popularity_i", i),
                 UpdateMessage::NO_COMMIT);
  }
  helper.commit();

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q")
      .exprQuery("rescore(*:*, popularity_i)")
      .fields({"id_s"}).getScores().countLimit().limit(2);
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  // Doc order would give 1,2; the rescore ranks by popularity.
  EXPECT_EQ((std::vector<std::string>{"4", "3"}), resultIds(*req));
  EXPECT_EQ((std::vector<float>{4.0f, 3.0f}), resultScores(*req));
  EXPECT_EQ(4, req->getMatchCount());
}

TEST_F(RescoreQueryTest, missingErrorsNameBothTotalizationChoices) {
  CollectionHelper helper;
  helper.index(flatdoc("id_s", "present", "body_w", "alpha",
                       "votes_i", 4, "huge_d", 1e100),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "missing", "body_w", "alpha"),
               UpdateMessage::COMMIT);

  auto run = [&](std::string_view expression) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").exprQuery(expression)
        .fields({"id_s"}).getScores().limit(-1);
    req->execute(false);
    return std::pair{req->ok(), req->errorMsg()};
  };

  auto [ok, error] = run("rescore(body_w:alpha, votes_i)");
  EXPECT_FALSE(ok);
  EXPECT_NE(std::string::npos, error.find("def()")) << error;
  EXPECT_NE(std::string::npos, error.find("exists()")) << error;

  auto [defaulted, defaultError] =
      run("rescore(body_w:alpha, def(votes_i,0))");
  EXPECT_TRUE(defaulted) << defaultError;
  auto [factorMissing, factorError] =
      run("rescore(body_w:alpha, score * votes_i)");
  EXPECT_FALSE(factorMissing);
  EXPECT_NE(std::string::npos, factorError.find("def()")) << factorError;
  auto [restricted, restrictedError] =
      run("rescore(exists(votes_i), votes_i)");
  EXPECT_TRUE(restricted) << restrictedError;

  auto [absent, absentError] = run("rescore(body_w:alpha, never_i)");
  EXPECT_FALSE(absent);
  EXPECT_NE(std::string::npos, absentError.find("always missing"))
      << absentError;

  auto [finite, finiteError] = run("rescore(body_w:alpha, huge_d)");
  EXPECT_FALSE(finite);
  EXPECT_NE(std::string::npos, finiteError.find("finite float"))
      << finiteError;
  auto [factorFinite, factorFiniteError] = run("rescore(body_w:alpha, score * huge_d)");
  EXPECT_FALSE(factorFinite);
  EXPECT_NE(std::string::npos, factorFiniteError.find("finite float")) << factorFiniteError;
}

TEST_F(RescoreQueryTest, normalizationIsIdentityOnly) {
  auto schema = Schema::createDefaultSchema();
  google::protobuf::Arena arena;
  ArenaResource wire(&arena);
  MemPool pool;
  ParseContext context{pool, *schema, arena, CoerceContext{}, ""};
  ProtobufQueryParser parser(context);

  auto lower = [&](std::string_view expression) {
    api::Query child = qb::match(wire, "body_w", "alpha");
    api::Query query = qb::rescore(wire, child, expression);
    return parser.parse(query);
  };

  EXPECT_NE(nullptr, dynamic_cast<TermQuery*>(lower("score")));
  EXPECT_NE(nullptr, dynamic_cast<ConstantScoreQuery*>(lower("2.0")));
  EXPECT_NE(nullptr, dynamic_cast<ConstantScoreQuery*>(lower("add(1,2)")));
  EXPECT_NE(nullptr, dynamic_cast<ConstantScoreQuery*>(lower("16777216")));
  EXPECT_NE(nullptr, dynamic_cast<RescoreQuery*>(lower("16777217")));
  EXPECT_NE(nullptr, dynamic_cast<RescoreQuery*>(lower("0.1")));
  EXPECT_NE(nullptr, dynamic_cast<RescoreQuery*>(lower("mul(score,2)")));
}

TEST_F(RescoreQueryTest, childScoreDependencyAndScorelessBinding) {
  CollectionHelper helper;
  helper.index(flatdoc("id_s", "one", "body_w", "alpha", "popularity_i", 3),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "other", "body_w", "beta"),
               UpdateMessage::COMMIT);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  ArenaResource wire(&arena);
  MemPool pool;
  ParseContext parseContext{pool, *schema, arena, CoerceContext{}, ""};
  ProtobufQueryParser parser(parseContext);

  auto lower = [&](std::string_view expression) {
    api::Query child = qb::match(wire, "body_w", "alpha");
    api::Query query = qb::rescore(wire, child, expression);
    return dynamic_cast<RescoreQuery*>(parser.parse(query));
  };

  RescoreQuery* column = lower("popularity_i");
  RescoreQuery* score = lower("add(score,1)");
  ASSERT_NE(nullptr, column);
  ASSERT_NE(nullptr, score);

  Query::Context scoredColumnContext(pool, *reader);
  auto* scoredColumn = dynamic_cast<RescoreQuery::Weight*>(
      column->createWeight(scoredColumnContext, Query::NEED_SCORES));
  ASSERT_NE(nullptr, scoredColumn);
  EXPECT_FALSE(scoredColumn->childNeedsScoresForTest());

  Query::Context scoredScoreContext(pool, *reader);
  auto* scoredScore = dynamic_cast<RescoreQuery::Weight*>(
      score->createWeight(scoredScoreContext, Query::NEED_SCORES));
  ASSERT_NE(nullptr, scoredScore);
  EXPECT_TRUE(scoredScore->childNeedsScoresForTest());

  Query::Context scorelessContext(pool, *reader);
  auto* scoreless = dynamic_cast<RescoreQuery::Weight*>(
      score->createWeight(scorelessContext, 0));
  ASSERT_NE(nullptr, scoreless);
  EXPECT_FALSE(scoreless->childNeedsScoresForTest());

  ValueProgram* absent = parseValue(arena, *schema, "never_i");
  TermQuery term("body_w", "alpha");
  RescoreQuery unbound(&term, absent);
  FilterKeyContext filterKeyContext;
  FilterKeyBuilder childKeyBuilder;
  FilterKeyBuilder rescoreKeyBuilder;
  FilterKeyScope childScope =
      term.appendFilterKey(childKeyBuilder, filterKeyContext);
  FilterKeyScope rescoreScope =
      unbound.appendFilterKey(rescoreKeyBuilder, filterKeyContext);
  EXPECT_EQ(childScope, rescoreScope);
  EXPECT_EQ(std::move(childKeyBuilder).finish(childScope, filterKeyContext),
            std::move(rescoreKeyBuilder).finish(rescoreScope, filterKeyContext));

  Query::Context filterContext(pool, *reader);
  Query::Weight* filterWeight = unbound.createWeight(filterContext, 0);
  Query::Context childFilterContext(pool, *reader);
  Query::Weight* childFilterWeight = term.createWeight(childFilterContext, 0);
  EXPECT_EQ(countForTests(childFilterWeight, reader->segments()[0]),
            countForTests(filterWeight, reader->segments()[0]));
  Query::Scorer* filterScorer =
      filterWeight->createScorer(pool, reader->segments()[0]);
  ASSERT_NE(nullptr, filterScorer);
  EXPECT_EQ(0, filterScorer->next());

  RescoreQuery debugQuery(
      &term, parseValue(arena, *schema, "popularity_i"));
  Query::Context debugContext(pool, *reader);
  Query::Scorer* debugScorer =
      debugQuery.createWeight(debugContext, Query::NEED_SCORES)
          ->createScorer(pool, reader->segments()[0]);
  ASSERT_NE(nullptr, debugScorer);
  EXPECT_EQ("popularity_i", debugScorer->pruningBlockerForDebug());

  ForcePrepareQuery preparedChild(&term);
  RescoreQuery preparedQuery(
      &preparedChild, parseValue(arena, *schema, "add(score,1)"));
  Query::Context preparedContext(pool, *reader);
  Query::Weight* preparedWeight =
      preparedQuery.createWeight(preparedContext, Query::NEED_SCORES);
  ASSERT_TRUE(preparedWeight->needsPrepare());
  Query::Weight::PrepareContext prepareContext{
      *reader, std::span<DocSet* const>{}, nullptr, nullptr};
  auto prepared = preparedWeight->prepare(prepareContext);
  ASSERT_NE(nullptr, prepared);
  Query::Scorer* preparedScorer =
      prepared->createScorer(pool, reader->segments()[0]);
  ASSERT_NE(nullptr, preparedScorer);
  EXPECT_EQ(0, preparedScorer->next());
  EXPECT_TRUE(std::isfinite(preparedScorer->score()));
}

TEST_F(RescoreQueryTest, forwardsTwoPhaseVerification) {
  CollectionHelper helper;
  helper.index(flatdoc("id_s", "phrase", "body_w", "alpha beta"),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id_s", "gap", "body_w", "alpha gap beta"),
               UpdateMessage::COMMIT);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  auto& segment = reader->segments()[0];

  std::string_view terms[] = {"alpha", "beta"};
  int32_t positions[] = {0, 1};
  PhraseQuery phrase("body_w", terms, positions);
  google::protobuf::Arena arena;
  RescoreQuery rescore(&phrase, parseValue(arena, *schema, "neg(1)"));
  MemPool pool;
  Query::Context context(pool, *reader);
  auto* supplier = rescore.createWeight(context, Query::NEED_SCORES)
      ->scorerSupplier(pool, segment);
  ASSERT_NE(nullptr, supplier);
  auto* plan = resolveScorerPlanForTests(
      pool, *supplier, std::numeric_limits<int64_t>::max());
  Query::Scorer* scorer = plan->build(pool);
  ASSERT_NE(nullptr, scorer);
  ASSERT_EQ(Query::ReportedTwoPhase::YES,
            plan->shape().reportedTwoPhase);
  EXPECT_FALSE(scorer->approximationEnums().empty());
  EXPECT_TRUE(scorer->flatDisjunctionScorers().empty());
  EXPECT_TRUE(scorer->flatConjunctionScorers().empty());

  std::vector<int32_t> matches;
  for (int32_t doc = scorer->approximationNext();
       doc != PostingsReader::END; doc = scorer->approximationNext()) {
    if (scorer->matches()) {
      matches.push_back(doc);
      EXPECT_FLOAT_EQ(-1.0f, scorer->score());
    }
  }
  EXPECT_EQ((std::vector<int32_t>{0}), matches);
}

TEST_F(RescoreQueryTest, optionalNegativeExpressionsPruneSoundly) {
  CollectionHelper helper;
  constexpr int32_t COUNT = 8 * Postings::DOCS_BLOCK_SIZE + 13;
  for (int32_t doc = 0; doc < COUNT; doc++) {
    std::string body = "alpha ";
    if ((doc & 1) == 0) body += "beta ";
    int32_t repeats = doc < 12 ? 8 - doc % 3 : 1;
    for (int32_t i = 0; i < repeats; i++) body += "alpha beta ";
    for (int32_t i = 0; i < (doc < 12 ? 0 : 160 + doc % 23); i++) {
      body += "padding ";
    }
    if ((doc % 3) != 0) {
      helper.index(flatdoc("id_s", std::to_string(doc), "body_w", body,
                           "signal_i", doc % 17 - 8),
                   doc + 1 == COUNT ? UpdateMessage::COMMIT
                                    : UpdateMessage::NO_COMMIT);
    } else {
      helper.index(flatdoc("id_s", std::to_string(doc), "body_w", body),
                   doc + 1 == COUNT ? UpdateMessage::COMMIT
                                    : UpdateMessage::NO_COMMIT);
    }
  }
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  google::protobuf::Arena arena;
  TermQuery alpha("body_w", "alpha");
  TermQuery beta("body_w", "beta");
  Query* required[] = {&alpha};

  auto check = [&](std::string_view expression, std::string_view label) {
    RescoreQuery optional(
        &beta, parseValue(arena, *schema, expression));
    Query* optionalClauses[] = {&optional};
    BooleanQuery query(required, optionalClauses, {}, {});
    expectSameTopK(*reader, query, label);
  };

  check("neg(score)", "negative");
  check("neg(def(signal_i,0))", "missing-defaulted");
  check("neg(abs(sub(score,1)))", "non-monotone");

  RescoreQuery inner(&beta, parseValue(arena, *schema, "neg(score)"));
  RescoreQuery outer(
      &inner, parseValue(arena, *schema, "add(score,def(signal_i,-10))"));
  Query* nestedOptional[] = {&outer};
  BooleanQuery nested(required, nestedOptional, {}, {});
  expectSameTopK(*reader, nested, "nested");

  RescoreQuery scalable(
      &alpha, parseValue(arena, *schema, "mul(score,2)"));
  TopKResult exhaustive = collect(*reader, scalable, false, 5);
  TopKResult pruned = collect(*reader, scalable, true, 5);
  EXPECT_LT(pruned.visited, exhaustive.visited);
}
