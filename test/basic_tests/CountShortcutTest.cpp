// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <array>
#include "luxir/query/AllQuery.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/BoostQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/ExistsQuery.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/GeoBoxQuery.h"
#include "luxir/query/GeoDistanceQuery.h"
#include "luxir/query/MatchNoDocsQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/QueryBuilder.h"
#include "luxir/query/RescoreQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/value/ValueExprParser.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {
struct CountStats {
  bool previous = SkipStats::enabled;
  CountStats() { SkipStats::enabled = true; SkipStats::reset(); }
  ~CountStats() { SkipStats::enabled = previous; }
};
}

class CountShortcutTest : public LuxirTest, public ::testing::WithParamInterface<bool> {
protected:
  CollectionHelper helper;
  std::shared_ptr<IndexReader> reader;
  std::shared_ptr<FilterCache> cache;
  static constexpr int DOCS = 160;

  void SetUp() override {
    SchemaBuilder schema;
    for (auto name : {"number", "numbers", "scan", "middle"}) {
      auto& field = schema.field(name);
      field.type = api::FieldDef::FieldClass::INT;
      field.multi = (std::string_view(name) == "numbers") ? api::FieldDef::MultiMode::DEFAULT : api::FieldDef::MultiMode::SINGLE;
      field.index = std::string_view(name) == "scan"
          ? api::FieldDef::IndexMode::NONE : api::FieldDef::IndexMode::RANGE;
    }
    for (auto name : {"geo", "geos", "geo_scan", "geo_full"}) {
      auto& field = schema.field(name);
      field.type = api::FieldDef::FieldClass::GEO_POINT;
      field.multi = (std::string_view(name) == "geos") ? api::FieldDef::MultiMode::DEFAULT : api::FieldDef::MultiMode::SINGLE;
      field.index = std::string_view(name) == "geo_scan"
          ? api::FieldDef::IndexMode::NONE : api::FieldDef::IndexMode::RANGE;
    }
    schema.set(helper.collection());
    auto writer = helper.getIndexWriter();
    cache = std::make_shared<FilterCache>(FilterCacheConfig{
        .maxBytes = GetParam() ? 64u << 20 : 0, .minSegmentDocs = 0,
        .admissionThreshold = 2});
    writer->snapshots.readers.filterCache = cache;
    writer->setMergeFactor(100);
    for (int seg = 0; seg < 3; seg++) {
      auto& inverter = writer->obtainInverter();
      auto& id = inverter.getIndexHandler("id");
      auto& text = inverter.getIndexHandler("body_w");
      for (int doc = 0; doc < DOCS; doc++) {
        inverter.startDoc();
        id.index(inverter, std::to_string(seg * DOCS + doc));
        text.index(inverter, doc % 2 ? "alpha beta" : "beta");
        inverter.getIndexHandler("geo_full").index(inverter, (double)(doc % 60 - 30), (double)(doc % 80 - 40));
        if (doc % 5) {
          int64_t value = doc % 80 - 40 + seg * 10;
          for (auto name : {"number", "scan"}) inverter.getIndexHandler(name).index(inverter, value);
          std::array<int64_t, 3> values{value, value, value + 3};
          inverter.getIndexHandler("numbers").index(inverter, std::span<const int64_t>(values));
          if (seg == 1) inverter.getIndexHandler("middle").index(inverter, value);
          GeoPoint point{(double)(doc % 60 - 30), (double)(doc % 80 - 40)};
          inverter.getIndexHandler("geo").index(inverter, point.latitude, point.longitude);
          inverter.getIndexHandler("geo_scan").index(inverter, point.latitude, point.longitude);
          std::array<GeoPoint, 2> points{point, GeoPoint{point.latitude + 1, point.longitude + 1}};
          inverter.getIndexHandler("geos").index(inverter, std::span<const GeoPoint>(points));
        }
        inverter.finishDoc();
      }
      writer->releaseInverter(inverter);
      writer->commit();
    }
    reader = writer->snapshots.readers.getReader();
    ASSERT_EQ(3u, reader->segments().size());
  }

  void deleteSome() {
    for (int seg = 0; seg < 3; seg++) {
      ASSERT_TRUE(helper.deleteById(std::to_string(seg * DOCS + 2), UpdateMessage::COMMIT).success);
    }
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(3u, reader->segments().size());
  }

  int64_t iterated(Query::ScorerSupplier* supplier, MemPool& pool,
                   IndexReader::Segment& segment, DocSet* domain) {
    if (!supplier) return 0;
    auto* scorer = buildScorerForTests(pool, *supplier, INT64_MAX);
    if (!scorer) return 0;
    int64_t count = 0;
    for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
      if (segment.hasDeletes() && !segment.liveDocSet()->get(doc)) continue;
      if (!domain || domain->get(doc)) ++count;
    }
    return count;
  }

  void check(Query& query, Query::CountHow unrestricted) {
    for (int flags : {0, Query::NEED_SCORES}) {
      MemPool pool;
      Query::Context context(pool, *reader);
      auto* weight = query.createWeight(context, flags);
      for (auto& segment : reader->segments()) {
        DocSetBuilder selected(segment.maxDoc()), unfiltered(segment.maxDoc()), empty(segment.maxDoc());
        for (int doc = 0; doc < segment.maxDoc(); doc += 3) {
          unfiltered.add(std::min(doc + 2, segment.maxDoc() - 1));
          if (!segment.hasDeletes() || segment.liveDocSet()->get(doc)) selected.add(doc);
        }
        auto domain = selected.build();
        auto rawDomain = unfiltered.build();
        auto noDocs = empty.build();
        for (DocSet* eligibility : { (DocSet*)nullptr, domain.get(), rawDomain.get(), noDocs.get() }) {
          auto shortcut = weight->countShortcut(segment, eligibility);
          if (!eligibility && !segment.hasDeletes() && shortcut.maxMatches != 0) {
            EXPECT_EQ(unrestricted, shortcut.how);
          }
          auto* supplier = weight->scorerSupplier(pool, segment);
          auto resolved = QueryPrep::resolveCount(shortcut, [&](Query::Weight& resolver) {
            return &resolver == weight ? supplier : resolver.scorerSupplier(pool, segment);
          }, Query::CountHow::INDEX_WALK);
          auto executorCount = eligibility || segment.hasDeletes()
              ? std::nullopt : QueryPrep::supplierCount(supplier);
          int64_t count = iterated(supplier, pool, segment, eligibility);
          EXPECT_GE(shortcut.maxMatches, count);
          if (shortcut.how != Query::CountHow::ITERATE) { EXPECT_TRUE(resolved.has_value()); }
          if (resolved) { EXPECT_EQ(count, *resolved); }
          if (!eligibility && !segment.hasDeletes() && query.getKind() == QueryKind::NUMERIC_PREDICATE) {
            EXPECT_TRUE(executorCount.has_value());
          }
          if (executorCount) { EXPECT_EQ(count, *executorCount); }
          if (shortcut.how == Query::CountHow::METADATA) { EXPECT_EQ(count, shortcut.maxMatches); }
        }
      }
    }
  }
};

TEST_P(CountShortcutTest, metadataLeavesAndWrappersAgree) {
  for (bool deleted : {false, true}) {
    if (deleted) deleteSome();
    AllQuery all;
    MatchNoDocsQuery none;
    TermQuery term("body_w", "alpha"), absent("body_w", "missing");
    ExistsQuery exists("number"), missing("missing_i");
    ConstantScoreQuery constant(&term, 2.0f);
    BoostQuery boost(&term, 2.0f);
    ForcePrepareQuery prepared(&term);
    google::protobuf::Arena arena;
    ValueExprOptions options{reader->schema().get(), {}};
    auto* program = ValueExprParser(options, arena).parse("add(score,1)");
    RescoreQuery rescore(&term, program);
    for (Query* query : std::array<Query*, 10>{&all, &none, &term, &absent, &exists, &missing,
                          &constant, &boost, &prepared, &rescore}) {
      check(*query, Query::CountHow::METADATA);
    }
    PrefixQuery prefix("body_w", "a");
    check(prefix, Query::CountHow::ITERATE);
  }
}

TEST_P(CountShortcutTest, scalarCountUsesConstantsWindowsAndPull) {
  CountStats stats;
  MemPool pool;
  Query::Context context(pool, *reader);
  auto& segment = reader->segments()[0];
  Query::ScorerSupplier::BulkScorerContext constantContext;
  constantContext.requireConstantCount = true;
  MatchNoDocsQuery none;
  EXPECT_EQ(0, QueryPrep::countSegment(pool, none.createWeight(context, 0)
      ->scorerSupplier(pool, segment), nullptr, DOCS));
  AllQuery all;
  auto* allSupplier = all.createWeight(context, 0)->scorerSupplier(pool, segment);
  ASSERT_TRUE(allSupplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, constantContext).hasConstantCount());
  EXPECT_EQ(DOCS, QueryPrep::countSegment(pool, allSupplier, nullptr, DOCS));

  EXPECT_EQ(1, SkipStats::scalarCountConstants);

  TermQuery alpha("body_w", "alpha"), beta("body_w", "beta");
  std::array<Query*, 2> required{&alpha, &beta};
  BooleanQuery conjunction(required, {}, {}, {});
  auto* windows = conjunction.createWeight(context, 0)->scorerSupplier(pool, segment);
  EXPECT_FALSE(QueryPrep::supplierCount(windows));
  auto windowsPlan = windows->planBulk(Query::ExecutionUse::COUNT_WINDOWS, {});
  ASSERT_EQ(Query::ScorerSupplier::BulkAnswer::YES, windowsPlan.available);
  EXPECT_FALSE(windowsPlan.hasConstantCount());
  EXPECT_EQ(DOCS / 2, QueryPrep::countSegment(pool, windows, nullptr, DOCS));

  EXPECT_EQ(2, SkipStats::scalarCountWindows);

  // A constant score leaves the windows of its child to those who only match.
  ConstantScoreQuery constant(&conjunction, 2.0f);
  auto planOf = [&](int32_t flags, Query::ExecutionUse use) {
    return constant.createWeight(context, flags)->scorerSupplier(pool, segment)->planBulk(use, {}).available;
  };
  EXPECT_EQ(Query::ScorerSupplier::BulkAnswer::YES, planOf(0, Query::ExecutionUse::COUNT_WINDOWS));
  EXPECT_EQ(Query::ScorerSupplier::BulkAnswer::NO, planOf(Query::NEED_SCORES, Query::ExecutionUse::SCORED_WINDOWS));
  EXPECT_EQ(DOCS / 2, QueryPrep::countSegment(pool, constant.createWeight(context, 0)
      ->scorerSupplier(pool, segment), nullptr, DOCS));
  EXPECT_EQ(3, SkipStats::scalarCountWindows);

  std::array<std::string_view, 2> terms{"alpha", "beta"};
  std::array<int32_t, 2> positions{0, 1};
  PhraseQuery phrase("body_w", terms, positions);
  auto* pull = phrase.createWeight(context, 0)->scorerSupplier(pool, segment);
  EXPECT_FALSE(QueryPrep::supplierCount(pull));
  EXPECT_EQ(Query::ScorerSupplier::BulkAnswer::NO,
      pull->planBulk(Query::ExecutionUse::COUNT_WINDOWS, {}).available);
  EXPECT_EQ(DOCS / 2, QueryPrep::countSegment(pool, pull, nullptr, DOCS));
  EXPECT_GT(SkipStats::phraseVerifies, 0);
  EXPECT_EQ(1, SkipStats::scalarCountPulls);

  RAMBitDocSet domain(DOCS);
  domain.mutableBits().set(1); domain.mutableBits().set(3);
  EXPECT_EQ(2, QueryPrep::countSegment(pool, allSupplier, &domain, DOCS));
  EXPECT_EQ(0, SkipStats::bulkDomainWindowsFed);
}

TEST_P(CountShortcutTest, numericLevelsAgree) {
  for (bool deleted : {false, true}) {
    if (deleted) deleteSome();
    for (auto field : {"number", "numbers", "scan", "middle", "missing_i"}) {
      for (auto [lo, hi] : {std::pair<int64_t,int64_t>{-1000,1000}, {2000,3000},
                            {-10,10}, {2,2}, {10,-10}}) {
        SCOPED_TRACE(std::format("{} [{},{}] deleted={}", field, lo, hi, deleted));
        NumericPredicateQuery query(field, lo, hi);
        auto expected = lo > hi || lo > 100 || lo < -100
            ? Query::CountHow::METADATA
            : std::string_view(field) == "numbers"
                ? Query::CountHow::ITERATE : Query::CountHow::SUPPLIER;
        check(query, expected);
      }
    }
  }
}

TEST_P(CountShortcutTest, numericIntervalsUseTheSegmentRange) {
  const std::array<PointsReader::ValueRange, 2> intervals = {{{-35, -32}, {50, 53}}};
  for (auto field : {"number", "numbers", "scan"}) {
    SCOPED_TRACE(field);
    MemPool pool;
    Query::Context context(pool, *reader);
    NumericPredicateQuery set(field, intervals, &pool);
    NumericPredicateQuery low(field, -35, -32), high(field, 50, 53);
    std::array<Query*, 2> clauses = {&low, &high};
    BooleanQuery either({}, clauses, {}, {});
    auto* weight = set.createWeight(context, 0);
    auto* reference = either.createWeight(context, 0);
    for (auto& segment : reader->segments()) {
      SCOPED_TRACE(segment.ord);
      auto* supplier = weight->scorerSupplier(pool, segment);
      auto expected = iterated(reference->scorerSupplier(pool, segment), pool, segment, nullptr);
      EXPECT_EQ(expected, countForTests(weight, segment));

      auto* bounds = segment.postingsReader().fieldInfo(field)->scalarBounds();
      auto active = set.intervalsIn(bounds->min, bounds->max);
      auto shortcut = weight->countShortcut(segment, nullptr);
      if (active.empty()) {
        EXPECT_EQ(nullptr, supplier);
        EXPECT_EQ(Query::CountHow::METADATA, shortcut.how);
        EXPECT_EQ(0, shortcut.maxMatches);
        continue;
      }
      ASSERT_EQ(1u, active.size());
      auto* rangeWeight = (active.front().lo < 0 ? low : high).createWeight(context, 0);
      auto rangeShortcut = rangeWeight->countShortcut(segment, nullptr);
      EXPECT_EQ(rangeShortcut.how, shortcut.how);
      EXPECT_EQ(rangeShortcut.maxMatches, shortcut.maxMatches);
      auto* range = rangeWeight->scorerSupplier(pool, segment);
      ASSERT_NE(nullptr, supplier);
      ASSERT_NE(nullptr, range);
      EXPECT_EQ(range->cost(), supplier->cost());
      EXPECT_EQ(resolveScorerPlanForTests(pool, *range, 0)->shape().verificationPoints,
                resolveScorerPlanForTests(pool, *supplier, 0)->shape().verificationPoints);
    }
  }
}

TEST_P(CountShortcutTest, numericSetSpellingsShareCachedMembership) {
  if (!GetParam()) return;
  MemPool pool;
  QueryBuilder builder(pool, *reader->schema(), CoerceContext());
  auto predicate = [&](std::span<const int64_t> members) {
    api::Val values;
    values.kind.emplace<api::ArrInt>().v = members;
    return builder.createAnyOfQuery(builder.canonicalizeFieldValues("number", ValueSequence(values, "any_of")));
  };
  const std::array<int64_t, 4> values = {-35, -34, 40, 41};
  const std::array<int64_t, 6> reordered = {41, -34, 40, -35, 41, -34};
  auto* first = predicate(values);
  auto* second = predicate(reordered);
  EXPECT_TRUE(first->equals(*second));
  EXPECT_EQ(first->hash(), second->hash());
  publishWholeMembershipForTests(*reader, *first);
  Query::Context context(pool, *reader, {}, nullptr,
      FilterKeyContext{.schemaGen = reader->schema()->gen_, .timeZone = {}});
  auto* use = context.getFilterUse(*second, FilterCache::AdmissionLane::WHOLE);
  ASSERT_NE(nullptr, use);
  for (auto& segment : reader->segments()) EXPECT_TRUE(use->look((size_t)segment.ord));
}

TEST_P(CountShortcutTest, geoLevelsAgree) {
  for (bool deleted : {false, true}) {
    if (deleted) deleteSome();
    for (auto field : {"geo", "geos", "geo_scan", "missing_geo"}) {
      auto expected = std::string_view(field) == "geos" || std::string_view(field) == "geo_scan"
          ? Query::CountHow::ITERATE : Query::CountHow::INDEX_WALK;
      for (auto [low, high] : {std::pair<double,double>{-90,90}, {-10,10}, {80,85}, {90,90}}) {
        GeoBoxQuery box(field, low, high, -180, 180);
        check(box, expected);
      }
      GeoDistanceQuery distance(field, 0, 0, 1500000);
      check(distance, expected);
    }
  }
}

TEST_P(CountShortcutTest, booleanBoundsAndSingletonsAgree) {
  for (bool deleted : {false, true}) {
    if (deleted) deleteSome();
    TermQuery alpha("body_w", "alpha"), beta("body_w", "beta"), dead("body_w", "absent");
    NumericPredicateQuery numeric("number", -10, 10), empty("number", 2000, 3000);
    std::array<Query*, 2> either{&alpha, &beta}, singleton{&numeric, &empty};
    std::array<Query*, 1> required{&alpha}, optional{&beta}, prohibited{&alpha};
    BooleanQuery disjunction({}, either, {}, {});
    BooleanQuery conjunction(either, {}, {}, {});
    BooleanQuery one({}, singleton, {}, {});
    BooleanQuery mandOpt(required, optional, {}, {});
    BooleanQuery excluded(required, {}, prohibited, {});
    BooleanQuery gated(required, optional, {}, {}, 1);
    AllQuery all;
    GeoBoxQuery geo("geo", -10, 10, -20, 20);
    std::array<Query*, 1> allRequired{&all}, rangeFilter{&numeric}, geoFilter{&geo};
    BooleanQuery rangeOnly({}, {}, {}, rangeFilter), geoOnly({}, {}, {}, geoFilter);
    BooleanQuery allRange(allRequired, {}, {}, rangeFilter), allGeo(allRequired, {}, {}, geoFilter);
    check(disjunction, Query::CountHow::ITERATE);
    check(conjunction, Query::CountHow::ITERATE);
    check(one, Query::CountHow::SUPPLIER);
    check(mandOpt, Query::CountHow::METADATA);
    check(excluded, Query::CountHow::ITERATE);
    check(gated, Query::CountHow::ITERATE);
    check(rangeOnly, Query::CountHow::SUPPLIER);
    check(allRange, Query::CountHow::SUPPLIER);
    check(geoOnly, Query::CountHow::INDEX_WALK);
    check(allGeo, Query::CountHow::INDEX_WALK);
  }
}

TEST_P(CountShortcutTest, wholeMatchAllUsesOnlyCachedEffectiveCard) {
  deleteSome();
  MemPool pool;
  Query::Context context(pool, *reader);
  AllQuery query;
  auto* weight = query.createWeight(context, 0);
  QueryPrep::WholeMembershipPlan plan(*weight, nullptr, {});
  auto& segment = reader->segments()[0];
  RAMBitDocSet domain(segment.maxDoc());
  domain.mutableBits().set(1);
  EXPECT_EQ(-1, domain.cachedCard());
  EXPECT_FALSE(resolveWholeMembershipForTests(plan, *reader, segment, &domain).available);
  EXPECT_EQ(-1, domain.cachedCard());

  DocSetBuilder builder(segment.maxDoc());
  builder.add(1);
  auto effective = builder.build();
  ASSERT_EQ(1, effective->cachedCard());
  EXPECT_EQ(Query::CountHow::ITERATE, weight->countShortcut(segment, effective.get()).how);
  auto result = resolveWholeMembershipForTests(plan, *reader, segment, effective.get());
  EXPECT_TRUE(result.available);
  EXPECT_EQ(1, result.count);
  EXPECT_EQ(nullptr, result.docs.get());
}

TEST_P(CountShortcutTest, probesStopBeforeIndexWalks) {
  MemPool pool;
  Query::Context context(pool, *reader);
  NumericPredicateQuery numeric("number", -10, 10);
  GeoBoxQuery geo("geo_full", -10, 10, -20, 20);
  std::array<Query*, 1> prohibited{&geo}, required{&numeric};
  BooleanQuery boolean(required, {}, prohibited, {});
  for (Query* query : std::array<Query*, 3>{&numeric, &geo, &boolean}) {
    auto* weight = query->createWeight(context, 0);
    for (auto& segment : reader->segments()) {
      RAMBitDocSet unknown(segment.maxDoc());
      unknown.mutableBits().set(1);
      EXPECT_EQ(-1, unknown.cachedCard());
      weight->countShortcut(segment, &unknown);
      EXPECT_EQ(-1, unknown.cachedCard());
      int builds = 0;
      auto shortcut = weight->countShortcut(segment, nullptr);
      auto count = QueryPrep::resolveCount(shortcut, [&](Query::Weight& resolver) {
        ++builds;
        EXPECT_EQ(Query::CountHow::SUPPLIER, shortcut.how);
        return resolver.scorerSupplier(pool, segment);
      });
      EXPECT_EQ(query == &numeric ? 1 : 0, builds);
      EXPECT_EQ(query == &numeric, count.has_value());
      QueryPrep::WholeMembershipPlan plan(*weight, nullptr, {});
      EXPECT_EQ(query == &numeric, resolveWholeMembershipForTests(plan, *reader, segment, nullptr).available);
      if (query == &geo) {
        QueryPrep::WholeMembershipPlan fieldSort(*weight, nullptr, {},
            PreparedDomainDependence::QUERY_CANONICAL,
            QueryPrep::WholeMembershipConsumer::FIELD_SORT);
        EXPECT_FALSE(fieldSort.resolve(*reader, segment, nullptr, nullptr, [&](Query::Weight& resolver) {
          ADD_FAILURE() << "field sort requested an index-walk count";
          return resolver.scorerSupplier(pool, segment);
        }).available);
      }
    }
  }
}

TEST_P(CountShortcutTest, resolverReusesOwnSupplierAndBuildsOnlyLeaf) {
  MemPool pool;
  Query::Context context(pool, *reader);
  NumericPredicateQuery range("number", -10, 10);
  AllQuery all;
  std::array<Query*, 1> required{&all}, filter{&range};
  BooleanQuery filtered(required, {}, {}, filter);
  ConstantScoreQuery constant(&filtered, 2.0f);
  for (Query* query : std::array<Query*, 3>{&range, &filtered, &constant}) {
    auto* weight = query->createWeight(context, 0);
    for (auto& segment : reader->segments()) {
      auto shortcut = weight->countShortcut(segment, nullptr);
      ASSERT_EQ(Query::CountHow::SUPPLIER, shortcut.how);
      ASSERT_NE(nullptr, dynamic_cast<NumericPredicateQuery::Weight*>(shortcut.resolver));
      Query::ScorerSupplier* supplier = nullptr;
      if (shortcut.resolver == weight) supplier = weight->scorerSupplier(pool, segment);
      int builds = supplier ? 1 : 0;
      bool reused = false;
      auto count = QueryPrep::resolveCount(shortcut, [&](Query::Weight& resolver) {
        if (&resolver == weight && supplier) {
          reused = true;
          return supplier;
        }
        ++builds;
        return resolver.scorerSupplier(pool, segment);
      });
      ASSERT_TRUE(count);
      EXPECT_EQ(1, builds);
      EXPECT_EQ(shortcut.resolver == weight, reused);
      EXPECT_EQ(0u, cache->counters().buildAttempts);
    }
  }
}

TEST_P(CountShortcutTest, topDocsResolvesPointsBeforeFilterCache) {
  for (auto field : {"number", "scan"})
  for (int shape = 0; shape < 3; shape++) {
    for (int repeat = 0; repeat < 3; repeat++) {
      CountStats stats;
      auto req = localReq(luxirNode->getSearchEngine());
      req->collection("main");
      auto& op = req->topDocs("q").limit(0).countLimit();
      auto query = qb::range(op.mr(), field, qb::valI64(op.mr(), -10), nullptr,
                             qb::valI64(op.mr(), 10), nullptr);
      if (shape == 2) {
        op.allQuery().filter(query);
      } else {
        op.rawQuery() = shape == 1 ? qb::constantScore(op.mr(), query, 2.0f) : query;
      }
      req->execute(false);
      ASSERT_OK(req);
      EXPECT_EQ(3, SkipStats::wholeCountConstant);
      EXPECT_EQ(0, SkipStats::wholeCountBuilds + SkipStats::wholeCountHits);
      EXPECT_EQ(0, SkipStats::numericPredicatePointsArms);
      EXPECT_EQ(0u, cache->counters().buildAttempts);
      MemPool pool;
      Query::Context context(pool, *reader);
      NumericPredicateQuery reference(field, -10, 10);
      auto* weight = reference.createWeight(context, 0);
      int64_t expected = 0;
      for (auto& segment : reader->segments()) {
        expected += iterated(weight->scorerSupplier(pool, segment), pool, segment, nullptr);
      }
      EXPECT_EQ(expected, req->getMatchCount());
    }
  }
}

TEST_P(CountShortcutTest, topDocsKeepsNumericCountExecutor) {
  for (auto field : {"numbers"}) {
    CountStats stats;
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& op = req->topDocs("q").limit(0).countLimit();
    op.rawQuery() = qb::range(op.mr(), field, qb::valI64(op.mr(), -10), nullptr,
                              qb::valI64(op.mr(), 10), nullptr);
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(0, SkipStats::numericPredicatePointsArms);
    EXPECT_EQ(0, SkipStats::numericPredicateZoneArms);
    EXPECT_EQ(0, SkipStats::numericPredicateScanArms);
    MemPool pool;
    Query::Context context(pool, *reader);
    NumericPredicateQuery reference(field, -10, 10);
    auto* weight = reference.createWeight(context, 0);
    int64_t expected = 0;
    for (auto& segment : reader->segments()) {
      EXPECT_EQ(Query::CountHow::ITERATE, weight->countShortcut(segment, nullptr).how);
      expected += iterated(weight->scorerSupplier(pool, segment), pool, segment, nullptr);
    }
    EXPECT_EQ(expected, req->getMatchCount());
  }
}

TEST_P(CountShortcutTest, geoWholeCountsRememberFacts) {
  for (bool filtered : {false, true}) {
    int bound = filtered ? 12 : 10;
    int64_t expected = 0;
    MemPool pool;
    Query::Context context(pool, *reader);
    GeoBoxQuery reference("geo", -bound, bound, -20, 20);
    auto* weight = reference.createWeight(context, 0);
    for (auto& segment : reader->segments()) {
      expected += iterated(weight->scorerSupplier(pool, segment), pool, segment, nullptr);
    }
    for (int repeat = 0; repeat < 3; repeat++) {
      CountStats stats;
      auto req = localReq(luxirNode->getSearchEngine());
      req->collection("main");
      auto& op = req->topDocs("q").limit(0).countLimit();
      auto query = qb::geoBox(op.mr(), "geo", -bound, bound, -20, 20);
      if (filtered) op.allQuery().filter(query);
      else op.rawQuery() = query;
      req->execute(false);
      ASSERT_OK(req);
      EXPECT_EQ(expected, req->getMatchCount());
      EXPECT_EQ(0, SkipStats::wholeCountConstant);
      if (GetParam()) {
        EXPECT_EQ(repeat < 2 ? 3 : 0, SkipStats::wholeCountBypasses);
        EXPECT_EQ(0, SkipStats::wholeCountBuilds + SkipStats::wholeCountHits);
        EXPECT_EQ(repeat == 2 ? 3 : 0, SkipStats::canonicalCountFactsRead);
      }
    }
  }
}

TEST_P(CountShortcutTest, executionCanDiscoverEmptyChildren) {
  MemPool pool;
  Query::Context context(pool, *reader);
  TermQuery term("body_w", "alpha");
  GeoBoxQuery emptyGeo("geo", 80, 85, 100, 110);
  NumericPredicateQuery emptyPoints("number", 0, 0);
  auto* numeric = emptyPoints.createWeight(context, 0);
  for (auto& segment : reader->segments()) {
    auto shortcut = numeric->countShortcut(segment, nullptr);
    EXPECT_EQ(Query::CountHow::SUPPLIER, shortcut.how);
    EXPECT_GT(shortcut.maxMatches, 0);
    EXPECT_EQ(0, QueryPrep::supplierCount(numeric->scorerSupplier(pool, segment)));
  }
  for (Query* empty : std::array<Query*, 2>{&emptyGeo, &emptyPoints}) {
    std::array<Query*, 2> clauses{&term, empty};
    BooleanQuery query({}, clauses, {}, {});
    auto* weight = query.createWeight(context, 0);
    auto* termWeight = term.createWeight(context, 0);
    for (auto& segment : reader->segments()) {
      EXPECT_EQ(Query::CountHow::ITERATE, weight->countShortcut(segment, nullptr).how);
      auto count = QueryPrep::supplierCount(weight->scorerSupplier(pool, segment));
      ASSERT_TRUE(count);
      EXPECT_EQ(termWeight->countShortcut(segment, nullptr).maxMatches, *count);
    }
  }
}

TEST_P(CountShortcutTest, pointsEmptyDisjunctionRemembersWholeCount) {
  for (int repeat = 0; repeat < 3; repeat++) {
    CountStats stats;
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& op = req->topDocs("q").limit(0).countLimit();
    op.rawQuery() = qb::boolean(op.mr(), {},
        {qb::match(op.mr(), "body_w", "alpha"),
         qb::range(op.mr(), "number", qb::valI64(op.mr(), 0), nullptr,
                   qb::valI64(op.mr(), 0), nullptr)});
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(3 * DOCS / 2, req->getMatchCount());
    EXPECT_EQ(0, SkipStats::wholeCountConstant);
    EXPECT_EQ(GetParam() && repeat < 2 ? 3 : 0, SkipStats::wholeCountBypasses);
    EXPECT_EQ(0, SkipStats::wholeCountBuilds + SkipStats::wholeCountHits);
    EXPECT_EQ(GetParam() && repeat == 2 ? 3 : 0, SkipStats::canonicalCountFactsRead);
  }
}

TEST_P(CountShortcutTest, queryBucketsResolveFilterLeaves) {
  MemPool pool;
  Query::Context context(pool, *reader);
  NumericPredicateQuery range("number", -10, 10);
  GeoBoxQuery geo("geo", -10, 10, -20, 20);
  std::array<int64_t, 2> expected{};
  std::array<Query*, 2> queries{&range, &geo};
  for (size_t i = 0; i < queries.size(); i++) {
    auto* weight = queries[i]->createWeight(context, 0);
    for (auto& segment : reader->segments()) {
      expected[i] += iterated(weight->scorerSupplier(pool, segment), pool, segment, nullptr);
    }
  }
  for (int repeat = 0; repeat < 3; repeat++) {
    CountStats stats;
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& facet = req->facet("filters", "number").rawOp().kind.emplace<api::QueryFacet>();
    auto* buckets = api::build::allocArray(facet.buckets, 2, req->mr);
    for (size_t i = 0; i < queries.size(); i++) {
      buckets[i].name = i == 0 ? "range" : "geo";
      auto filter = i == 0
          ? qb::range(req->mr, "number", qb::valI64(req->mr, -10), nullptr,
                      qb::valI64(req->mr, 10), nullptr)
          : qb::geoBox(req->mr, "geo", -10, 10, -20, 20);
      auto* query = api::build::allocMessage<api::Query>(req->mr);
      *query = qb::boolean(req->mr, {qb::all()}, {}, {}, {filter});
      buckets[i].query = query;
    }
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(0u, cache->counters().buildAttempts);
    EXPECT_EQ(0, SkipStats::numericPredicatePointsArms);
    EXPECT_EQ(0, SkipStats::geoBKDArms);
    auto* result = req->responses[0]->proto.ops.at("filters")->facetResult();
    ASSERT_NE(nullptr, result);
    ASSERT_EQ(2u, result->counts.size());
    const auto& names = std::get<api::ColStr>(result->bucket_ids->kind).v;
    for (size_t i = 0; i < names.size(); i++) {
      EXPECT_EQ(expected[names[i] == "range" ? 0 : 1], result->counts[i]);
    }
  }
}

TEST_P(CountShortcutTest, preparedSourcesKeepCountArms) {
  MemPool pool;
  Query::Context context(pool, *reader);
  TermQuery term("body_w", "alpha");
  ForcePrepareQuery force(&term);
  ConstantScoreQuery constant(&force, 2.0f);
  google::protobuf::Arena arena;
  ValueExprOptions options{reader->schema().get(), {}};
  auto* program = ValueExprParser(options, arena).parse("add(score,1)");
  RescoreQuery rescore(&force, program);
  std::vector<DocSet*> domains(reader->segments().size());
  Query::Weight::PrepareContext prepare{*reader, domains, nullptr, nullptr};
  for (Query* query : std::array<Query*, 3>{&force, &constant, &rescore}) {
    auto* weight = query->createWeight(context, 0);
    auto prepared = weight->prepare(prepare);
    ASSERT_NE(nullptr, prepared);
    for (auto& segment : reader->segments()) {
      auto count = QueryPrep::supplierCount(prepared->scorerSupplier(pool, segment));
      ASSERT_TRUE(count);
      EXPECT_EQ(weight->countShortcut(segment, nullptr).maxMatches, *count);
    }
  }
}

TEST_P(CountShortcutTest, queryBucketsUseNumericCountAndRangePointsArms) {
  CountStats stats;
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& cursor = req->facet("queries", "number");
  auto& facet = cursor.rawOp().kind.emplace<api::QueryFacet>();
  auto* buckets = api::build::allocArray(facet.buckets, 4, req->mr);
  std::array fields{"number", "numbers", "scan", "cover"};
  for (size_t i = 0; i < fields.size(); i++) {
    buckets[i].name = fields[i];
    auto* query = api::build::allocMessage<api::Query>(req->mr);
    bool cover = std::string_view(fields[i]) == "cover";
    *query = qb::range(req->mr, cover ? "number" : fields[i],
                      qb::valI64(req->mr, cover ? -1000 : -10), nullptr,
                      qb::valI64(req->mr, cover ? 1000 : 10), nullptr);
    buckets[i].query = query;
  }
  req->rangeFacet("ranges", "number").range(-40, 80, 20);
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ(0, SkipStats::numericPredicatePointsArms);
  EXPECT_EQ(0, SkipStats::numericPredicateZoneArms);
  EXPECT_EQ(0, SkipStats::numericPredicateScanArms);
  EXPECT_EQ(3, SkipStats::rangeFacetPointsArms);
  auto* result = req->responses[0]->proto.ops.at("queries")->facetResult();
  ASSERT_NE(nullptr, result);
  ASSERT_EQ(4u, result->counts.size());
  const auto& names = std::get<api::ColStr>(result->bucket_ids->kind).v;
  for (size_t i = 0; i < names.size(); i++) {
    MemPool pool;
    Query::Context context(pool, *reader);
    bool cover = names[i] == "cover";
    NumericPredicateQuery query(cover ? "number" : names[i], cover ? -1000 : -10,
                                cover ? 1000 : 10);
    auto* weight = query.createWeight(context, 0);
    int64_t expected = 0;
    for (auto& segment : reader->segments()) {
      expected += iterated(weight->scorerSupplier(pool, segment), pool, segment, nullptr);
    }
    EXPECT_EQ(expected, result->counts[i]);
  }
}

TEST_P(CountShortcutTest, topDocsCountsMatchIterationAcrossDeletes) {
  for (bool deleted : {false, true}) {
    if (deleted) deleteSome();
    for (int kind = 0; kind < 4; kind++) {
      CountStats stats;
      auto req = localReq(luxirNode->getSearchEngine());
      req->collection("main");
      auto& op = req->topDocs("q").limit(0).countLimit();
      AllQuery all;
      TermQuery term("body_w", "alpha");
      ExistsQuery exists("number");
      GeoBoxQuery geo("geo", -10, 10, -20, 20);
      std::array<Query*, 4> references{&all, &term, &exists, &geo};
      switch (kind) {
        case 0: op.allQuery(); break;
        case 1: op.matchQuery("body_w", "alpha"); break;
        case 2: op.existsQuery("number"); break;
        case 3: op.rawQuery() = qb::geoBox(op.mr(), "geo", -10, 10, -20, 20); break;
      }
      req->execute(false);
      ASSERT_OK(req);
      MemPool pool;
      Query::Context context(pool, *reader);
      auto* weight = references[kind]->createWeight(context, 0);
      int64_t expected = 0;
      for (auto& segment : reader->segments()) {
        DocSet* domain = segment.liveDocSet();
        expected += iterated(weight->scorerSupplier(pool, segment), pool, segment, domain);
      }
      EXPECT_EQ(expected, req->getMatchCount());
    }
  }
}

// Each document holds at most one id term, so a multi-term query's accepted
// terms count disjoint documents: the supplier resolves their docFreq sum
// exactly. Analyzed text can repeat a document across terms and iterates.
TEST_P(CountShortcutTest, multiTermCountsOneTermPerDocumentFields) {
  for (bool deleted : {false, true}) {
    if (deleted) deleteSome();
    PrefixQuery ids("id", "1"), noIds("id", "x"), text("body_w", "a"), absent("missing_s", "a");
    check(ids, Query::CountHow::INDEX_WALK);
    check(noIds, Query::CountHow::INDEX_WALK);
    check(text, Query::CountHow::ITERATE);
    check(absent, Query::CountHow::METADATA);
  }
}

TEST_P(CountShortcutTest, multiTermCountSurvivesPayloadRelease) {
  CountStats stats;
  MemPool pool;
  Query::Context context(pool, *reader);
  PrefixQuery query("id", "1");
  auto* weight = (MultiTermQuery::Weight*)query.createWeight(context, 0);
  auto* ranking = query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  for (auto& segment : reader->segments()) {
    auto cold = weight->countShortcut(segment, nullptr);
    EXPECT_EQ(Query::CountHow::INDEX_WALK, cold.how);
    EXPECT_EQ(weight, cold.resolver);
    EXPECT_FALSE(QueryPrep::resolveCount(cold, [&](Query::Weight&) {
      ADD_FAILURE() << "probe expanded a cold query";
      return (Query::ScorerSupplier*)nullptr;
    }));
    auto* supplier = weight->scorerSupplier(pool, segment);
    auto unions = SkipStats::multitermUnionBuilds;
    auto count = QueryPrep::supplierCount(supplier);
    ASSERT_TRUE(count);
    EXPECT_EQ(unions, SkipStats::multitermUnionBuilds);
    EXPECT_EQ(Query::CountHow::METADATA, ranking->countShortcut(segment, nullptr).how);
    EXPECT_EQ(*count, ranking->countShortcut(segment, nullptr).minMatches);
    EXPECT_EQ(*count, iterated(ranking->scorerSupplier(pool, segment), pool, segment, nullptr));
    weight->releaseSegmentState(segment);
    EXPECT_EQ(0u, weight->expansionMemoRetainedStatesForTests(segment));
    EXPECT_EQ(*count, supplier->cost());
    auto expansions = SkipStats::multitermExpansions;
    EXPECT_EQ(*count, QueryPrep::supplierCount(supplier));
    EXPECT_EQ(expansions, SkipStats::multitermExpansions);
    EXPECT_EQ(Query::CountHow::METADATA, weight->countShortcut(segment, nullptr).how);
  }
}

TEST_P(CountShortcutTest, multiTermSupplierCountDeclinesDeletes) {
  deleteSome();
  MemPool pool;
  Query::Context context(pool, *reader);
  PrefixQuery query("id", "1");
  auto* weight = query.createWeight(context, 0);
  auto& segment = reader->segments()[0];
  auto* supplier = weight->scorerSupplier(pool, segment);
  EXPECT_FALSE(QueryPrep::supplierCount(supplier));
  EXPECT_EQ(71, iterated(supplier, pool, segment, nullptr));
  // The resident sum is still a bound after deletes, with a live-match floor.
  auto resident = weight->countShortcut(segment, nullptr);
  EXPECT_EQ(Query::CountHow::ITERATE, resident.how);
  EXPECT_EQ(71, resident.maxMatches);
  EXPECT_EQ(70, resident.minMatches);
  EXPECT_FALSE(QueryPrep::supplierCount(supplier));
  for (int limit : {0, 10}) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main").topDocs("q").prefixQuery("id", "1").limit(limit).countLimit(-1);
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(110, req->getMatchCount()); // The matching id 162 was deleted.
  }
}

TEST_P(CountShortcutTest, prohibitedMultiTermDoesNotExpandAtWeightConstruction) {
  CountStats stats;
  MemPool pool;
  Query::Context context(pool, *reader);
  PrefixQuery prefix("id", "");
  AllQuery all;
  std::array<Query*, 1> required{&all}, prohibited{&prefix};
  BooleanQuery query(required, {}, prohibited, {});
  ASSERT_NE(nullptr, query.createWeight(context, Query::NEED_SCORES | Query::ALLOW_PRUNING));
  EXPECT_EQ(0, SkipStats::multitermExpansions);
  EXPECT_EQ(0u, cache->counters().buildAttempts);
}

TEST_P(CountShortcutTest, multiTermWholeCountsProbeCacheBeforeExpansion) {
  for (int limit : {0, 10}) {
    for (int repeat = 0; repeat < 3; repeat++) {
      CountStats stats;
      auto req = localReq(luxirNode->getSearchEngine());
      req->collection("main");
      auto& op = req->topDocs("q").limit(limit).countLimit(-1);
      op.rawQuery() = qb::prefix(op.mr(), "id", limit == 0 ? "1" : "2");
      req->execute(false);
      ASSERT_OK(req);
      EXPECT_EQ(111, req->getMatchCount());
      // Only two segments have matches; its header proves the third empty, so
      // it does not expand.
      EXPECT_EQ(GetParam() && repeat == 2 ? 0 : 2, SkipStats::multitermExpansions);
      // First-K ids still build sets; plain COUNT remembers the empty segment too.
      EXPECT_EQ(GetParam() && limit > 0 && repeat == 1 ? 2 : 0, SkipStats::multitermUnionBuilds);
      auto bypasses = limit == 0 ? SkipStats::wholeCountBypasses : SkipStats::wholeTopKCountBypasses;
      auto builds = limit == 0 ? SkipStats::wholeCountBuilds : SkipStats::wholeTopKCountBuilds;
      auto hits = limit == 0 ? SkipStats::wholeCountHits : SkipStats::wholeTopKCountHits;
      EXPECT_EQ(GetParam() && (limit == 0 ? repeat < 2 : repeat == 0) ? 3 : 0, bypasses);
      EXPECT_EQ(GetParam() && limit > 0 && repeat == 1 ? 3 : 0, builds);
      EXPECT_EQ(GetParam() && limit > 0 && repeat == 2 ? 3 : 0, hits);
      EXPECT_EQ(GetParam() && limit == 0 && repeat == 2 ? 3 : 0, SkipStats::canonicalCountFactsRead);
    }
  }
}

TEST_P(CountShortcutTest, multiTermStringEligibilityIsPerSegment) {
  CollectionHelper strings("count_strings");
  strings.clear();
  SchemaBuilder schema;
  for (auto name : {"single", "set", "array", "column"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::STRING;
    field.multi = std::string_view(name) == "set" ? api::FieldDef::MultiMode::SET
        : std::string_view(name) == "array" ? api::FieldDef::MultiMode::ARRAY
        : api::FieldDef::MultiMode::SINGLE;
    if (std::string_view(name) == "column") field.index = api::FieldDef::IndexMode::NONE;
  }
  schema.set(strings.collection());
  auto writer = strings.getIndexWriter();
  writer->setMergeFactor(100);
  for (bool overlap : {false, true}) {
    ASSERT_TRUE(strings.indexAll(std::array{
        flatdoc("single", "a", "set", overlap ? vecs("a", "b") : vecs("a"),
                "array", overlap ? vecs("a", "b") : vecs("a", "a"), "column", "a"),
        flatdoc("single", "a", "set", vecs("a"), "array", vecs("a", "a")),
        flatdoc("single", "b", "set", vecs("b"), "array", vecs("b", "b")),
        flatdoc("id", overlap ? "empty1" : "empty0")}, UpdateMessage::COMMIT).success);
  }
  for (bool merged : {false, true}) {
    if (merged) {
      CollectionHelper::UpdateBuilder update;
      update.commit(true, 1);
      ASSERT_TRUE(strings.submit(update).success);
    }
    auto snapshot = writer->snapshots.readers.getReader();
    ASSERT_EQ(merged ? 1u : 2u, snapshot->segments().size());
    for (auto name : {"single", "set", "array", "column"}) {
      MemPool pool;
      Query::Context context(pool, *snapshot);
      PrefixQuery prefix(name, ""), capped(name, "", 1);
      std::array<std::string_view, 2> terms{"a", "b"};
      TermInSetQuery inSet(name, terms);
      for (Query* query : std::array<Query*, 3>{&prefix, &capped, &inSet}) {
        auto* weight = query->createWeight(context, 0);
        for (auto& segment : snapshot->segments()) {
          bool indexed = std::string_view(name) != "column";
          bool eligible = indexed && (std::string_view(name) == "single"
              || (!merged && segment.ord == 0));
          EXPECT_EQ(eligible, segment.postingsReader().fieldInfo(name)->hasDisjointTermPostings());
          auto shortcut = weight->countShortcut(segment, nullptr);
          EXPECT_EQ(eligible ? Query::CountHow::INDEX_WALK : Query::CountHow::ITERATE, shortcut.how);
          EXPECT_EQ((merged ? 2 : 1) * (indexed ? 3 : 4), shortcut.maxMatches);
          auto* supplier = weight->scorerSupplier(pool, segment);
          auto count = QueryPrep::supplierCount(supplier);
          EXPECT_EQ(eligible, count.has_value());
          int64_t expected = query == &capped ? (merged ? 4 : 2) : (merged ? 6 : 3);
          if (count) { EXPECT_EQ(expected, *count); }
          EXPECT_EQ(indexed ? expected : 0, iterated(supplier, pool, segment, nullptr));
        }
      }
    }
  }
}

TEST_P(CountShortcutTest, multiTermQueryBucketCountsExactly) {
  CountStats stats;
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& facet = req->facet("queries", "id").rawOp().kind.emplace<api::QueryFacet>();
  auto* bucket = api::build::allocArray(facet.buckets, 1, req->mr);
  bucket->name = "prefix";
  auto* query = api::build::allocMessage<api::Query>(req->mr);
  *query = qb::prefix(req->mr, "id", "1");
  bucket->query = query;
  req->execute(false);
  ASSERT_OK(req);
  auto* result = req->responses[0]->proto.ops.at("queries")->facetResult();
  ASSERT_NE(nullptr, result);
  ASSERT_EQ(1u, result->counts.size());
  EXPECT_EQ(111, result->counts[0]);
  EXPECT_EQ(0, SkipStats::multitermUnionBuilds);
}

INSTANTIATE_TEST_SUITE_P(CacheModes, CountShortcutTest, ::testing::Bool());

TEST(CountFloorTest, correlatedMembershipHasOnlyProvedFloors) {
  CollectionHelper helper("count_floors");
  std::vector<Doc> docs;
  for (int doc = 0; doc < 16; doc++) {
    std::string body = "pad";
    if (doc < 12) body += " wide twin";
    body += doc < 8 ? " small" : " other";
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", body));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  TermQuery wide("body_w", "wide"), twin("body_w", "twin"), small("body_w", "small"), other("body_w", "other");
  AllQuery all;
  std::array<Query*, 2> equal{&wide, &twin}, disjoint{&small, &other}, metadata{&all, &wide};
  std::array<Query*, 1> smallSide{&small}, wideSide{&wide};
  BooleanQuery identical(equal, {}, {}, {}), separate(disjoint, {}, {}, {}), allWide(metadata, {}, {}, {});
  BooleanQuery subset(smallSide, {}, wideSide, {}), united({}, disjoint, {}, {});
  BooleanQuery wideUnion({}, equal, {}, {});
  std::array<Query*, 1> unionSide{&wideUnion};
  BooleanQuery excludedUnion(unionSide, {}, smallSide, {});
  std::array<std::string_view, 2> words{"wide", "small"};
  std::array<int32_t, 2> positions{0, 1};
  PhraseQuery phrase("body_w", words, positions);
  for (bool deleted : {false, true}) {
    SCOPED_TRACE(deleted);
    if (deleted) {
      ASSERT_TRUE(helper.deleteById("0", UpdateMessage::COMMIT).success);
      ASSERT_TRUE(helper.deleteById("15", UpdateMessage::COMMIT).success);
    }
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    reader->filterCache()->resize(0);
    MemPool pool;
    Query::Context context(pool, *reader);
    auto& segment = reader->segments()[0];
    auto check = [&](Query& query, int64_t floor, DocSet* domain = nullptr) {
      auto* weight = query.createWeight(context, Query::NEED_SCORES);
      auto bound = weight->countShortcut(segment, domain);
      EXPECT_EQ(floor, bound.minimum());
      auto count = QueryPrep::countSegment(pool, weight->scorerSupplier(pool, segment),
          domain ? domain : segment.liveDocSet(), segment.maxDoc());
      EXPECT_LE(bound.minimum(), count);
      EXPECT_LE(count, bound.maxMatches);
    };
    std::array<std::string_view, 3> missingWords{"wide", "absent", "small"};
    std::array<int32_t, 3> missingPositions{0, 1, 2};
    PhraseQuery missing("body_w", missingWords, missingPositions);
    check(missing, 0);
    check(subset, 0);
    check(separate, 0);
    check(identical, deleted ? 4 : 8);
    check(united, deleted ? 6 : 8);
    check(excludedUnion, deleted ? 2 : 4);
    check(allWide, deleted ? 10 : 12);
    auto* phraseWeight = phrase.createWeight(context, Query::NEED_SCORES);
    EXPECT_EQ(8, phraseWeight->countShortcut(segment, nullptr).maxMatches);
    EXPECT_EQ(0, phraseWeight->countShortcut(segment, nullptr).minimum());
    RAMBitDocSet domain(segment.maxDoc());
    for (int32_t doc : {1, 3, 8}) domain.mutableBits().set(doc);
    check(identical, 0, &domain);
    check(united, 0, &domain);
    check(excludedUnion, 0, &domain);
    check(allWide, 0, &domain);
    if (deleted) {
      check(identical, 4, segment.liveDocSet());
      ForcePrepareQuery preparedAll(&all);
      std::array<Query*, 2> required{&preparedAll, &wide};
      BooleanQuery prepared(required, {}, {}, {});
      auto* weight = prepared.createWeight(context, Query::NEED_SCORES);
      auto exact = preparedAll.createWeight(context, Query::NEED_SCORES)
          ->countShortcut(segment, segment.liveDocSet());
      ASSERT_EQ(Query::CountHow::METADATA, exact.how);
      EXPECT_EQ(0, exact.minMatches);
      EXPECT_EQ(14, exact.minimum());
      EXPECT_EQ(8, weight->countShortcut(segment, segment.liveDocSet()).minimum());
    }
  }
}
