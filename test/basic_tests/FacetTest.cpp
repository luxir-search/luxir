// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <set>
#include <gtest/gtest.h>
#include <chrono>
#include <latch>
#include <mutex>
#include <thread>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <format>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <variant>
#include <unordered_map>
#include <tbb/global_control.h>
#include <tbb/task_group.h>
#include <boost/unordered/unordered_flat_map.hpp>
#include "test/SchemaBuilder.h"
#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/TestUtils.h"
#include "test/RangeFacetTestUtils.h"
#include "luxir/util/random.h"
#include "luxir/util/proto.h"
#include "luxir/index/Inverter.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/query/QueryStats.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/ops/FacetOp.h"
#include "luxir/search/ops/StrFacetOp.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/Signal.h"

using namespace luxir;
using namespace luxir::test;

class FacetTest : public LuxirTest {
protected:
};

namespace {

using Counts = std::vector<int64_t>;

Counts countsOf(const api::FacetResult& result) {
  return {result.counts.begin(), result.counts.end()};
}

struct RangeSchemaField {
  std::string_view name;
  bool points;
  bool multi;
  api::FieldDef::FieldClass fieldClass = api::FieldDef::FieldClass::INT;
  bool array = false;
};

void setRangeFacetSchema(CollectionHelper& helper,
                         std::span<const RangeSchemaField> fields) {
  SchemaBuilder b;
  for (const auto& fs : fields) {
    auto& f = b.field(fs.name);
    f.type = fs.fieldClass;
    f.index = fs.points ? api::FieldDef::IndexMode::RANGE
                        : api::FieldDef::IndexMode::NONE;
    f.multi = !fs.multi ? api::FieldDef::MultiMode::SINGLE
        : fs.array ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
  }
  b.set(helper.collection());
}

const api::FacetResult& rootFacetResult(const LocalReq& req,
                                        std::string_view name) {
  return *req.responses[0]->proto.ops.at(name)->facetResult();
}

const api::FacetResult& topFacetResult(const LocalReq& req,
                                       std::string_view top,
                                       std::string_view facet) {
  const auto* docs = req.docList(top);
  EXPECT_NE(nullptr, docs);
  return *docs->ops.at(facet)->facetResult();
}

std::vector<std::pair<std::string, int64_t>> stringFacetRows(
    const api::FacetResult& result) {
  const auto& ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
  std::vector<std::pair<std::string, int64_t>> rows;
  for (size_t i = 0; i < ids.size(); i++) {
    rows.emplace_back(ids[i], result.counts[i]);
  }
  return rows;
}

void setSelected(OpCursor& cursor, std::span<const std::string> values,
                 api::SelectionMode mode = api::SelectionMode::ANY) {
  auto& facet = std::get<api::FieldFacet>(cursor.rawOp().kind);
  auto* sequence = api::build::allocMessage<api::Val>(cursor.mr());
  auto& strings = sequence->kind.emplace<api::ArrStr>();
  auto* selected = api::build::allocArray(
      strings.v, values.size(), cursor.mr());
  for (size_t i = 0; i < values.size(); i++) {
    selected[i] = api::build::arenaStr(cursor.mr(), values[i]);
  }
  facet.selected = sequence;
  facet.selection_mode = mode;
}

void setSelected(OpCursor& cursor, std::span<const int64_t> values) {
  auto& facet = std::get<api::FieldFacet>(cursor.rawOp().kind);
  auto* sequence = api::build::allocMessage<api::Val>(cursor.mr());
  auto& integers = sequence->kind.emplace<api::ArrInt>();
  auto* selected = api::build::allocArray(integers.v, values.size(), cursor.mr());
  std::copy(values.begin(), values.end(), selected);
  facet.selected = sequence;
}

std::span<const api::Val> metricValues(const api::FacetResult& result,
                                       std::string_view name) {
  return std::get<api::ArrVal>(result.ops.at(name)->kind).v;
}

std::vector<std::byte> encodeFacetResult(const LocalReq& req,
                                         std::string_view name) {
  std::vector<std::byte> encoded;
  EXPECT_TRUE(api::encode(rootFacetResult(req, name), encoded));
  return encoded;
}

void expectRangeResult(const api::FacetResult& result,
                       std::span<const std::pair<int64_t, int64_t>> bounds,
                       std::span<const int64_t> counts, int64_t missing) {
  ASSERT_TRUE(result.bucket_ids.has_value());
  const auto& actualBounds = std::get<api::ArrArrInt>(result.bucket_ids->kind).v;
  ASSERT_EQ(bounds.size(), actualBounds.size());
  ASSERT_EQ(counts.size(), result.counts.size());
  for (size_t i = 0; i < bounds.size(); i++) {
    ASSERT_EQ(2u, actualBounds[i].v.size());
    EXPECT_EQ(bounds[i].first, actualBounds[i].v[0]);
    EXPECT_EQ(bounds[i].second, actualBounds[i].v[1]);
    EXPECT_EQ(counts[i], result.counts[i]);
  }
  EXPECT_EQ(missing, result.missing.value_or(-1));
}

int64_t fpEncoded(float value) {
  return (int64_t)floatToSortableInt32(value);
}

int64_t fpEncoded(double value) {
  return doubleToSortableInt64(value);
}

template<typename Outer, typename T>
void expectFloatingRangeResult(const api::FacetResult& result,
                               std::span<const T> fences,
                               std::span<const T> values) {
  ASSERT_TRUE(result.bucket_ids.has_value());
  const auto& bounds = std::get<Outer>(result.bucket_ids->kind).v;
  ASSERT_EQ(fences.size() - 1, bounds.size());
  ASSERT_EQ(bounds.size(), result.counts.size());

  std::vector<int64_t> expected(bounds.size());
  for (T value : values) {
    int64_t encoded = fpEncoded(value);
    for (size_t bucket = 0; bucket < bounds.size(); bucket++) {
      if (encoded >= fpEncoded(fences[bucket])
          && encoded < fpEncoded(fences[bucket + 1])) {
        expected[bucket]++;
        break;
      }
    }
  }
  for (size_t bucket = 0; bucket < bounds.size(); bucket++) {
    ASSERT_EQ(2u, bounds[bucket].v.size());
    EXPECT_EQ(fences[bucket], bounds[bucket].v[0]);
    EXPECT_EQ(fences[bucket + 1], bounds[bucket].v[1]);
    EXPECT_EQ(expected[bucket], result.counts[bucket]);
  }
}

std::optional<std::string_view> avgExpressionField(
    const api::SearchOp& op) {
  const auto* expr = std::get_if<api::ExprOp>(&op.kind);
  if (expr == nullptr || !expr->expr.starts_with("avg(")
      || !expr->expr.ends_with(')')) {
    return std::nullopt;
  }
  return expr->expr.substr(4, expr->expr.size() - 5);
}

int64_t localLo(std::string_view text, const TimeZone& timeZone,
                int64_t now = 0) {
  auto value = parseDateRange(text, now, timeZone);
  EXPECT_TRUE(value.has_value()) << text << " in " << timeZone.name();
  return value ? value->lo : 0;
}

class PointsRangeFacetTestGuard {
  bool savedDisabled = IntFacetRangeReq::disablePointsRangeFacetForTests;
  bool savedStatsEnabled = SkipStats::enabled;
public:
  PointsRangeFacetTestGuard() { SkipStats::enabled = true; }
  ~PointsRangeFacetTestGuard() {
    IntFacetRangeReq::disablePointsRangeFacetForTests = savedDisabled;
    SkipStats::enabled = savedStatsEnabled;
  }
};

} // namespace

TEST_F(FacetTest, stringReplaySelectedOrdMapsRouteLocalOrds) {
  std::vector<SelectedFacetBucket<std::string_view>> buckets{
      {.key = "b", .id = FacetBucketId{1}, .count = 2,
       .owner = FacetOwnerSlot{0}, .output = FacetOutputSlot{0}},
      {.key = "d", .id = FacetBucketId{3}, .count = 1,
       .owner = FacetOwnerSlot{1}, .output = FacetOutputSlot{1}}
  };
  OrdMap::SegToGlobal identity{.numOrds = 5};
  for (auto strategy : {StrFacetReplaySelector::DENSE,
                        StrFacetReplaySelector::SPARSE}) {
    StrFacetSelectedOrdMap selected(identity, buckets, strategy);
    selected.visit([&](const auto& map) {
      EXPECT_EQ(-1, StrFacetSelectedOrdMap::owner(map, 0));
      EXPECT_EQ(0, StrFacetSelectedOrdMap::owner(map, 1));
      EXPECT_EQ(-1, StrFacetSelectedOrdMap::owner(map, 2));
      EXPECT_EQ(1, StrFacetSelectedOrdMap::owner(map, 3));
      EXPECT_EQ(-1, StrFacetSelectedOrdMap::owner(map, 4));
      EXPECT_EQ(-1, StrFacetSelectedOrdMap::owner(map, 5));
    });
  }
}

TEST_F(FacetTest, stringReplayAutoUsesMeasuredDominanceRegion) {
  EXPECT_TRUE(StrFacetColumnReplayPlan::dominatesBucketDomains(
      100'000, 100'000, 100'000, 5'000'000));
  EXPECT_FALSE(StrFacetColumnReplayPlan::dominatesBucketDomains(
      100'000, 100'000, 100'001, 5'000'000));
  EXPECT_FALSE(StrFacetColumnReplayPlan::dominatesBucketDomains(
      100'001, 1'000, 5'000, 5'000'000));
  EXPECT_FALSE(StrFacetColumnReplayPlan::dominatesBucketDomains(
      10, 100'001, 5'000, 5'000'000));
}

// The ord-column construction holds one DocSet per bucket PER SEGMENT, where
// postings holds one in total, so what has to be bounded is that table's size -
// not the bucket count, which cannot see the segment or domain axes at all.
TEST_F(FacetTest, bucketDomainResidencyIsBoundedOnEveryAxis) {
  using Plan = StrFacetBucketDomainPlan;
  // Coverage strongly favours the column: a 3,000-document domain whose ten
  // returned buckets hold all of it, out of 300,000 documents.
  auto favourable = [](int64_t numBuckets, int64_t numSegments,
                       int64_t domainDocs) {
    return Plan::ordColumnBeatsPostings(domainDocs, domainDocs, 300'000,
                                        numBuckets, numSegments);
  };
  EXPECT_TRUE(favourable(10, 1, 3'000));
  EXPECT_TRUE(favourable(1'024, 50, 3'000));  // 6.5MB of table is affordable

  // Each axis alone can exhaust the budget, at the same favourable coverage.
  EXPECT_FALSE(favourable(2'000'000, 1, 3'000));   // buckets
  EXPECT_FALSE(favourable(1'024, 1'000, 3'000));   // segments
  EXPECT_FALSE(favourable(10, 1, 20'000'000));     // domain doc ids

  // And the estimate itself, which a request-wide budget would price against.
  EXPECT_EQ((__int128)10 * 1 * Plan::BYTES_PER_DOMAIN
                + (__int128)3'000 * Plan::BYTES_PER_DOC,
            Plan::bucketDomainBytes(10, 1, 3'000));
}

TEST_F(FacetTest, stringReplayCounterBanksMatchAcrossRepresentations) {
  for (auto strategy : {StrFacetReplayBankStrategy::VECTOR,
                        StrFacetReplayBankStrategy::SKINNY,
                        StrFacetReplayBankStrategy::PACKED_HASH,
                        StrFacetReplayBankStrategy::WIDE_HASH}) {
    StrFacetReplayBank bank(2, 5, 302, strategy);
    for (int i = 0; i < 300; i++) bank.increment(0, 1);
    bank.increment(1, 4);
    bank.increment(1, 4);
    auto rows = bank.drain();
    std::map<int64_t, int64_t> row0(rows[0].begin(), rows[0].end());
    std::map<int64_t, int64_t> row1(rows[1].begin(), rows[1].end());
    EXPECT_EQ((std::map<int64_t, int64_t>{{1, 300}}), row0);
    EXPECT_EQ((std::map<int64_t, int64_t>{{4, 2}}), row1);
  }

  StrFacetReplayBank wideFallback(
      3, std::numeric_limits<int64_t>::max(), 0,
      StrFacetReplayBankStrategy::PACKED_HASH);
  EXPECT_EQ(StrFacetReplayBankStrategy::WIDE_HASH,
            wideFallback.effectiveStrategy());
}

TEST_F(FacetTest, stringFacetCountPlanSelectsAndForcesLegalOffers) {
  FieldFacetCountInputs in{
      .maxDoc = 1000,
      .domainCardinality = 1000,
      .complementCardinality = 0,
      .segmentTerms = 10,
      .sumDocFreq = 1000,
      .docsWithField = 1000,
      .domainHasBitset = false,
      .missingRequested = false,
      .topTermsLegal = true,
      .columnWork = 1000,
      .walkTermCost = 1,
      .complementTermCost = 2.25,
      .complementValueWork = 0,
      .complementSetupWork = 0
  };

  EXPECT_EQ(FieldFacetCountKind::TOP_TERMS,
            FieldFacetCountPlan::select(in, FieldFacetStrategy::AUTO).strategy);
  EXPECT_EQ(FieldFacetCountKind::TOP_TERMS,
            FieldFacetCountPlan::select(
                in, FieldFacetStrategy::TOP_TERMS).strategy);
  EXPECT_EQ(FieldFacetCountKind::COLUMN_DOMAIN,
            FieldFacetCountPlan::select(
                in, FieldFacetStrategy::COLUMN_DOMAIN).strategy);

  in.topTermsLegal = false;
  auto topFallback =
      FieldFacetCountPlan::select(in, FieldFacetStrategy::TOP_TERMS);
  EXPECT_EQ(FieldFacetCountKind::COLUMN_DOMAIN, topFallback.strategy);
  EXPECT_FALSE(topFallback.forcedFallback.empty());
  EXPECT_EQ(FieldFacetCountKind::COLUMN_COMPLEMENT,
            FieldFacetCountPlan::select(in, FieldFacetStrategy::AUTO).strategy);

  in.domainCardinality = 990;
  in.complementCardinality = 10;
  in.columnWork = 990;
  in.complementValueWork = 10;
  in.domainHasBitset = true;
  EXPECT_EQ(FieldFacetCountKind::COLUMN_COMPLEMENT,
            FieldFacetCountPlan::select(in, FieldFacetStrategy::AUTO).strategy);

  in.domainCardinality = 500;
  in.complementCardinality = 500;
  in.columnWork = 500;
  in.complementValueWork = 500;
  in.segmentTerms = 1;
  in.sumDocFreq = 1;
  EXPECT_EQ(FieldFacetCountKind::TERM_DRIVEN,
            FieldFacetCountPlan::select(in, FieldFacetStrategy::AUTO).strategy);

  in.segmentTerms = 0;
  auto complementFallback =
      FieldFacetCountPlan::select(in, FieldFacetStrategy::COLUMN_COMPLEMENT);
  EXPECT_EQ(FieldFacetCountKind::COLUMN_DOMAIN, complementFallback.strategy);
  EXPECT_FALSE(complementFallback.forcedFallback.empty());
}

TEST_F(FacetTest, spanCounter) {
  constexpr size_t maxOrd = 200000;
  SpanCounter counter(maxOrd);

  counter.increment(3);
  counter.increment(3, 4);
  counter.increment(65536);
  counter.increment(65536, 2);
  counter.increment(196700, 9);
  EXPECT_EQ(5, counter.total(3));
  EXPECT_EQ(3, counter.total(65536));
  EXPECT_EQ(9, counter.total(196700));

  for (int i = 0; i < 70000; i++) {
    counter.increment(70000);
  }
  counter.increment(131100, 70000);
  counter.increment(196699, 65536);
  EXPECT_EQ(70000, counter.total(70000));
  EXPECT_EQ(70000, counter.total(131100));
  EXPECT_EQ(65536, counter.total(196699));
  EXPECT_TRUE(counter.overflow.contains(70000));
  EXPECT_TRUE(counter.overflow.contains(131100));
  EXPECT_TRUE(counter.overflow.contains(196699));
  auto saturated = counter.spans[(size_t)(196699 >> SpanCounter::SPAN_BITS)]
                              .find((uint16_t)(196699 & SpanCounter::SPAN_MASK));
  ASSERT_NE(saturated,
            counter.spans[(size_t)(196699 >> SpanCounter::SPAN_BITS)].end());
  EXPECT_EQ(0, saturated->second);

  SpanCounter a(maxOrd);
  a.increment(1, 10);
  a.increment(70000, 70000);
  a.increment(190000, 3);
  SpanCounter b(maxOrd);
  b.increment(1, 7);
  b.increment(65540, 5);
  b.increment(70000, 66000);
  b.increment(196000, 9);

  a.merge(b);
  EXPECT_EQ(17, a.total(1));
  EXPECT_EQ(5, a.total(65540));
  EXPECT_EQ(136000, a.total(70000));
  EXPECT_EQ(3, a.total(190000));
  EXPECT_EQ(9, a.total(196000));
}

TEST_F(FacetTest, spanCounterModesMatchAuto) {
  CollectionHelper helper;
  helper.clear();
  constexpr int segments = 4;
  constexpr int docsPerSegment = 900;
  constexpr int categoryCardinality = 2600;

  for (int seg = 0; seg < segments; seg++) {
    std::vector<Doc> docs;
    docs.reserve(docsPerSegment);
    for (int i = 0; i < docsPerSegment; i++) {
      std::string id = std::format("span-{}-{}", seg, i);
      std::string category =
          std::format("cat{:04}", (i * 37 + seg * 613) % categoryCardinality);
      if (i == 2) {
        docs.push_back(flatdoc("id", id, "selected_s", "yes"));
      } else {
        docs.push_back(flatdoc("id", id, "category_s", category,
                               "selected_s", i < 3 ? "yes" : "no"));
      }
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_EQ((size_t)segments,
            helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());

  SearchOverridesGuard guard(forcedFacetCounterMode);
  auto run = [&](FacetCounterMode mode, int64_t mincount) {
    forcedFacetCounterMode = mode;
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& topDocs = req->topDocs();
    topDocs.countLimit().matchQuery("selected_s", "yes");
    auto& facet = topDocs.facet("f", "category_s").limit(10).mincount(mincount);
    std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
    req->execute(true);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const auto* docs = req->docList("q");
    EXPECT_NE(nullptr, docs);
    if (docs == nullptr) {
      return std::vector<std::byte>{};
    }
    const auto* result = docs->ops.at("f")->facetResult();
    EXPECT_NE(nullptr, result);
    if (result == nullptr) {
      return std::vector<std::byte>{};
    }
    std::vector<std::byte> encoded;
    EXPECT_TRUE(api::encode(*result, encoded));
    return encoded;
  };

  for (int64_t mincount : {1, 0}) {
    auto expected = run(FacetCounterMode::AUTO, mincount);
    EXPECT_EQ(expected, run(FacetCounterMode::SPAN_GLOBAL, mincount));
    EXPECT_EQ(expected, run(FacetCounterMode::SPAN_LOCAL, mincount));
  }
}

// Every string facet counting path agrees with counts taken straight from
// the indexed values when each segment's ords are remapped: every forced
// counter representation and staging choice, every count strategy, the
// inline per-bucket path, single- and multi-valued fields, missing values,
// and all-docs, sparse, and dense domains. Each segment holds a different
// window of the field's terms: past the first, whose window is the global
// prefix and maps as identity, every segment's ords are remapped.
TEST_F(FacetTest, stringFacetCountsMatchValuesAcrossRemappedSegments) {
  CollectionHelper helper;
  helper.clear();
  constexpr int segments = 4;
  constexpr int docsPerSegment = 500;
  struct Expected {
    std::map<std::string, int64_t> counts;
    int64_t missing = 0;
  };
  // [field][domain]: domains are all docs, sparse_s:y and dense_s:y.
  const std::array<std::string_view, 2> fields = {"cat_s", "tags_ss"};
  const std::array<std::string_view, 3> domains = {"", "sparse_s", "dense_s"};
  std::array<std::array<Expected, 3>, 2> expected;

  for (int seg = 0; seg < segments; seg++) {
    std::vector<Doc> docs;
    for (int i = 0; i < docsPerSegment; i++) {
      bool inDomain[3] = {true, i % 29 == 0, i % 10 != 0};
      Doc doc = flatdoc("id", std::format("r-{}-{}", seg, i), "num_i", i % 5);
      if (inDomain[1]) doc.push_back({"sparse_s", "y"});
      if (inDomain[2]) doc.push_back({"dense_s", "y"});
      std::vector<std::string> values[2];
      if (i % 11 != 5) {
        values[0].push_back(std::format("c{:04}", seg * 100 + (i * 7) % 250));
        doc.push_back({"cat_s", values[0][0]});
      }
      for (int m = 0; m < i % 4; m++) {
        values[1].push_back(
            std::format("t{:03}", seg * 50 + (i * 13 + m * 41) % 200));
      }
      if (!values[1].empty()) doc.push_back({"tags_ss", values[1]});
      for (size_t f = 0; f < fields.size(); f++) {
        for (size_t d = 0; d < domains.size(); d++) {
          if (!inDomain[d]) continue;
          if (values[f].empty()) expected[f][d].missing++;
          for (const auto& value : values[f]) expected[f][d].counts[value]++;
        }
      }
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ((size_t)segments, reader->segments().size());
  for (std::string_view field : fields) {
    auto ordMap = reader->getOrdMap(field);
    ASSERT_NE(nullptr, ordMap);
    EXPECT_EQ(0, ordMap->getSegToGlobal(0).bits) << field;
    for (int seg = 1; seg < segments; seg++) {
      ASSERT_NE(0, ordMap->getSegToGlobal(seg).bits) << field << " " << seg;
    }
  }

  SearchOverridesGuard guard(forcedFacetCounterMode, forcedFieldFacetStrategy,
                             forcedFacetSubOpInline);
  auto run = [&](size_t f, size_t d, bool inlineAll) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& topDocs = req->topDocs();
    topDocs.countLimit();
    if (domains[d].empty()) topDocs.allQuery();
    else topDocs.matchQuery(domains[d], "y");
    auto& facet = topDocs.facet("f", fields[f]).limit(-1);
    std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
    if (inlineAll) facet.avg("a", "num_i");
    req->execute(true);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    Expected got;
    const auto* docs = req->docList("q");
    if (docs == nullptr) return got;
    const auto* result = docs->ops.at("f")->facetResult();
    if (result == nullptr) return got;
    const auto& ids = std::get<api::ColStr>(result->bucket_ids->kind).v;
    for (size_t i = 0; i < ids.size(); i++) {
      got.counts[std::string(ids[i])] = result->counts[i];
    }
    got.missing = result->missing.value_or(0);
    return got;
  };

  for (size_t f = 0; f < fields.size(); f++) {
    for (size_t d = 0; d < domains.size(); d++) {
      auto check = [&](const Expected& got, std::string_view what) {
        EXPECT_EQ(expected[f][d].counts, got.counts)
            << fields[f] << " domain=" << domains[d] << " " << what;
        EXPECT_EQ(expected[f][d].missing, got.missing)
            << fields[f] << " domain=" << domains[d] << " " << what;
      };
      forcedFacetSubOpInline = FacetSubOpInlineMode::AUTO;
      for (auto strategy : {FieldFacetStrategy::AUTO,
                            FieldFacetStrategy::COLUMN_DOMAIN,
                            FieldFacetStrategy::COLUMN_COMPLEMENT,
                            FieldFacetStrategy::TERM_DRIVEN}) {
        for (auto mode : {FacetCounterMode::AUTO, FacetCounterMode::SPAN_GLOBAL,
                          FacetCounterMode::SPAN_LOCAL,
                          FacetCounterMode::FORCE_VECTOR,
                          FacetCounterMode::FORCE_SKINNY,
                          FacetCounterMode::FORCE_HASH,
                          FacetCounterMode::SKINNY_GLOBAL,
                          FacetCounterMode::SKINNY_LOCAL}) {
          forcedFieldFacetStrategy = strategy;
          forcedFacetCounterMode = mode;
          check(run(f, d, false),
                std::format("strategy={} mode={}", (int)strategy, (int)mode));
        }
      }
      forcedFieldFacetStrategy = FieldFacetStrategy::AUTO;
      forcedFacetCounterMode = FacetCounterMode::AUTO;
      forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
      check(run(f, d, true), "inline");
    }
  }
}

TEST_F(FacetTest, stringFacetStrategiesMatchAcrossDomainSeams) {
  CollectionHelper helper;
  helper.clear();

  // Segment 0 has a deleted value and a single-term field. Segment 1 shifts
  // local string ords in the global dictionary and has distinct multi-values.
  // Segment 2 omits every faceted field.
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "a", "cat_s", "middle", "tags_ss", vecs("x", "y"),
              "single_s", "only", "sel_s", "yes"),
      flatdoc("id", "deleted", "cat_s", "deleted-value",
              "tags_ss", vecs("x", "z"), "single_s", "only",
              "sel_s", "yes"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "b", "cat_s", "alpha", "tags_ss", vecs("y", "z"),
              "sel_s", "yes"),
      flatdoc("id", "c", "cat_s", "zulu", "sel_s", "no"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(
      flatdoc("id", "absent", "sel_s", "yes"),
      UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("deleted", UpdateMessage::COMMIT).success);
  ASSERT_EQ(3u, helper.durableSegmentCount());

  SearchOverridesGuard guard(forcedFieldFacetStrategy);
  auto run = [&](FieldFacetStrategy strategy, int domainKind) {
    forcedFieldFacetStrategy = strategy;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");

    auto addFacets = [](auto& cursor) {
      for (std::string_view field : {"cat_s", "tags_ss", "single_s"}) {
        auto& facet = cursor.facet(field, field).limit(-1).mincount(0);
        std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
      }
    };
    if (domainKind == 0) {
      addFacets(*req);
    } else {
      auto& top = req->topDocs("q");
      top.countLimit().matchQuery(
          "sel_s", domainKind == 1 ? "yes" : "does-not-exist");
      addFacets(top);
    }

    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::vector<std::vector<std::byte>> encoded;
    for (std::string_view field : {"cat_s", "tags_ss", "single_s"}) {
      const api::FacetResult* result;
      if (domainKind == 0) {
        result = req->responses[0]->proto.ops.at(field)->facetResult();
      } else {
        const auto* docs = req->docList("q");
        EXPECT_NE(nullptr, docs);
        result = docs == nullptr ? nullptr : docs->ops.at(field)->facetResult();
      }
      EXPECT_NE(nullptr, result);
      encoded.emplace_back();
      if (result != nullptr) {
        EXPECT_TRUE(api::encode(*result, encoded.back()));
      }
    }
    return encoded;
  };

  for (int domainKind : {0, 1, 2}) {
    auto expected = run(FieldFacetStrategy::COLUMN_DOMAIN, domainKind);
    EXPECT_EQ(expected, run(FieldFacetStrategy::COLUMN_COMPLEMENT, domainKind));
    EXPECT_EQ(expected, run(FieldFacetStrategy::TERM_DRIVEN, domainKind));
    EXPECT_EQ(expected, run(FieldFacetStrategy::AUTO, domainKind));
  }
}

namespace {

// Buckets of a facet computed under a forced strategy, over the domain
// selected by sel_s=yes.
std::map<std::string, int64_t> filteredFacetBuckets(
    CollectionHelper& helper, FieldFacetStrategy strategy,
    std::string_view field) {
  forcedFieldFacetStrategy = strategy;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q");
  top.countLimit().matchQuery("sel_s", "yes");
  top.facet("f", field).limit(-1).mincount(1);
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  std::map<std::string, int64_t> buckets;
  const auto* docs = req->docList("q");
  EXPECT_NE(nullptr, docs);
  if (docs == nullptr) {
    return buckets;
  }
  const auto* result = docs->ops.at("f")->facetResult();
  EXPECT_NE(nullptr, result);
  if (result == nullptr) {
    return buckets;
  }
  const auto& ids = std::get<api::ColStr>(result->bucket_ids->kind).v;
  for (size_t i = 0; i < ids.size(); i++) {
    buckets[std::string(ids[i])] = result->counts[i];
  }
  return buckets;
}

} // namespace

// The complement walk's u8 staging band (compCard/nTerms between 1/32 and
// 16) aggregates wrap counts per ord in a side map; give terms exactly
// 255/256/511/512 complement hits so reconstruction crosses the wrap
// boundaries. The filler terms hold the ratio below the int32 band.
TEST_F(FacetTest, complementStagingWrapBoundaries) {
  CollectionHelper helper;
  helper.clear();
  std::vector<Doc> docs;
  int id = 0;
  for (int32_t k : {255, 256, 511, 512}) {
    std::string term = "t" + std::to_string(k);
    for (int32_t i = 0; i < k; i++) {
      docs.push_back(flatdoc("id", std::to_string(id++), "w_s", term,
                             "sel_s", "no"));
    }
    for (int32_t i = 0; i < 2; i++) {
      docs.push_back(flatdoc("id", std::to_string(id++), "w_s", term,
                             "sel_s", "yes"));
    }
  }
  for (int32_t i = 0; i < 128; i++) {
    docs.push_back(flatdoc("id", std::to_string(id++),
                           "w_s", "fill" + std::to_string(i),
                           "sel_s", "no"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_EQ(1u, helper.durableSegmentCount());

  SearchOverridesGuard guard(forcedFieldFacetStrategy);
  auto complement = filteredFacetBuckets(
      helper, FieldFacetStrategy::COLUMN_COMPLEMENT, "w_s");
  for (int32_t k : {255, 256, 511, 512}) {
    EXPECT_EQ(2, complement["t" + std::to_string(k)]) << "hits=" << k;
  }
  EXPECT_EQ(filteredFacetBuckets(
                helper, FieldFacetStrategy::COLUMN_DOMAIN, "w_s"),
            complement);
}

// A tiny complement over many terms (compCard <= nTerms/32) takes the
// hash-staged arm: touched ords aggregate in a map and merge sorted into
// the docFreq stream instead of allocating a dense stage.
TEST_F(FacetTest, complementHashedStagingParity) {
  CollectionHelper helper;
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < 96; i++) {
    docs.push_back(flatdoc("id", std::to_string(i),
                           "w_s", "h" + std::to_string(i),
                           "sel_s", i < 3 ? "no" : "yes"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_EQ(1u, helper.durableSegmentCount());

  SearchOverridesGuard guard(forcedFieldFacetStrategy);
  auto complement = filteredFacetBuckets(
      helper, FieldFacetStrategy::COLUMN_COMPLEMENT, "w_s");
  EXPECT_EQ(93u, complement.size());
  EXPECT_EQ(0u, complement.count("h0"));
  EXPECT_EQ(1, complement["h3"]);
  EXPECT_EQ(filteredFacetBuckets(
                helper, FieldFacetStrategy::COLUMN_DOMAIN, "w_s"),
            complement);
}

// Remapped segments unpack the local->global ord mapping in 128-ord frames;
// put counted terms on both sides of the 127/128 slot boundary and check
// every strategy against the direct column walk.
TEST_F(FacetTest, remappedOrdFrameBoundary) {
  CollectionHelper helper;
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < 131; i++) {
    char name[8];
    std::snprintf(name, sizeof(name), "m%03d", i);
    docs.push_back(flatdoc("id", "m" + std::to_string(i), "f_s", name,
                           "sel_s", i % 2 ? "yes" : "no"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  // The second segment's terms sort first, shifting the first segment's
  // local ords in the global dictionary so its frames are delta-mapped.
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "x0", "f_s", "a0", "sel_s", "yes"),
      flatdoc("id", "x1", "f_s", "a1", "sel_s", "no"),
      flatdoc("id", "x2", "f_s", "a2", "sel_s", "yes"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_EQ(2u, helper.durableSegmentCount());

  SearchOverridesGuard guard(forcedFieldFacetStrategy);
  auto expected = filteredFacetBuckets(
      helper, FieldFacetStrategy::COLUMN_DOMAIN, "f_s");
  EXPECT_EQ(expected, filteredFacetBuckets(
                helper, FieldFacetStrategy::COLUMN_COMPLEMENT, "f_s"));
  EXPECT_EQ(expected, filteredFacetBuckets(
                helper, FieldFacetStrategy::TERM_DRIVEN, "f_s"));
  // Frame slots on both sides of the 128 boundary: odd ords are in the
  // domain, even ords only in the complement.
  EXPECT_EQ(1, expected["m127"]);
  EXPECT_EQ(0u, expected.count("m128"));
  EXPECT_EQ(1, expected["m129"]);
}

TEST_F(FacetTest, stringFacetTopTermsMatchesForcedStrategies) {
  CollectionHelper helper;
  helper.clear();
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "a1", "cat_s", "a", "few_s", "x", "sel_s", "yes"),
      flatdoc("id", "missing", "few_s", "x", "sel_s", "yes"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "b1", "cat_s", "b", "few_s", "x", "sel_s", "yes"),
      flatdoc("id", "c1", "cat_s", "c", "sel_s", "no"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "a2", "cat_s", "a", "few_s", "y", "sel_s", "yes"),
      flatdoc("id", "d1", "cat_s", "d", "sel_s", "no"),
      flatdoc("id", "a3", "cat_s", "a", "sel_s", "yes"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_EQ(3u, helper.durableSegmentCount());

  SearchOverridesGuard guard(forcedFieldFacetStrategy);
  auto run = [&](FieldFacetStrategy strategy, std::string_view field,
                 int64_t limit, int64_t mincount, bool missing) {
    forcedFieldFacetStrategy = strategy;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& facet = req->facet("f", field).limit(limit).mincount(mincount);
    std::get<api::FieldFacet>(facet.rawOp().kind).missing = missing;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return encodeFacetResult(*req, "f");
  };
  auto expectMatches = [&](std::string_view field, int64_t limit,
                           int64_t mincount, bool missing) {
    auto expected = run(
        FieldFacetStrategy::COLUMN_DOMAIN, field, limit, mincount, missing);
    EXPECT_EQ(expected, run(
        FieldFacetStrategy::COLUMN_COMPLEMENT, field, limit, mincount, missing));
    EXPECT_EQ(expected, run(
        FieldFacetStrategy::AUTO, field, limit, mincount, missing));
  };

  expectMatches("cat_s", 3, 1, false);
  expectMatches("cat_s", 3, 0, true);
  expectMatches("cat_s", 3, 2, true);
  expectMatches("few_s", 10, 0, true);
  expectMatches("cat_s", -1, 0, true);

  auto runMixedDomain = [&](FieldFacetStrategy strategy) {
    forcedFieldFacetStrategy = strategy;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& docs = req->topDocs("q");
    docs.countLimit().matchQuery("sel_s", "yes");
    auto& facet = docs.facet("f", "cat_s").limit(3).mincount(0);
    std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const auto* result = req->docList("q")->ops.at("f")->facetResult();
    std::vector<std::byte> encoded;
    EXPECT_TRUE(api::encode(*result, encoded));
    return encoded;
  };
  EXPECT_EQ(runMixedDomain(FieldFacetStrategy::COLUMN_DOMAIN),
            runMixedDomain(FieldFacetStrategy::AUTO));

  ASSERT_TRUE(helper.deleteById("a1", UpdateMessage::COMMIT).success);
  expectMatches("cat_s", 3, 0, true);
}

TEST_F(FacetTest, spanCounterTopKOverflowShortCircuit) {
  // A value appearing > 65536 times overflows the u16 span slot. With a facet
  // limit <= the number of overflowed values, span emit takes the overflow-first
  // top-K path (skips the span scan). It must pick the right bucket and must NOT
  // double-count (the slot low bits + the overflow multiple, counted once).
  CollectionHelper helper;
  helper.clear();
  constexpr int64_t hot = 66000;  // > 65536 -> exactly one overflowed ord
  std::vector<Doc> docs;
  docs.reserve(hot + 30);
  for (int64_t i = 0; i < hot; i++) {
    docs.push_back(flatdoc("id", std::format("h{}", i), "category_s", "hot"));
  }
  for (int i = 0; i < 30; i++) {
    docs.push_back(flatdoc("id", std::format("c{}", i), "category_s",
                           std::format("cold{:02}", i % 5)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  SearchOverridesGuard guard(forcedFacetCounterMode);
  auto topBucket = [&](FacetCounterMode mode, int64_t limit) {
    forcedFacetCounterMode = mode;
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->facet("f", "category_s").limit(limit);
    req->execute(true);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
    EXPECT_NE(result, nullptr);
    const auto& ids = std::get<luxir::api::ColStr>(result->bucket_ids->kind);
    return std::pair<std::string, int64_t>(std::string(ids.v[0]), result->counts[0]);
  };

  // limit 1 <= 1 overflowed ord -> short-circuit fires.
  for (auto mode : {FacetCounterMode::AUTO, FacetCounterMode::SPAN_GLOBAL}) {
    auto [id, cnt] = topBucket(mode, 1);
    EXPECT_EQ("hot", id);
    EXPECT_EQ(hot, cnt);  // a double-count bug would report 2*hot
  }
  // limit 2 > 1 overflowed ord -> full span scan path; top bucket unchanged.
  auto [id, cnt] = topBucket(FacetCounterMode::SPAN_GLOBAL, 2);
  EXPECT_EQ("hot", id);
  EXPECT_EQ(hot, cnt);
}

TEST_F(FacetTest, mergeableStrDataMergeVariants) {
  using Data = StrFacetOp::MergeableStrData;
  using CountVector = Data::CountVector;
  using OrdHash = Data::OrdHash;

  auto makeOrd = [](std::initializer_list<std::pair<const int64_t, int64_t>> vals, int64_t missing) {
    Data data;
    data.counts = OrdHash(vals);
    data.missing_num = missing;
    return data;
  };
  auto makeVec = [](std::initializer_list<int64_t> vals, int64_t missing) {
    Data data;
    data.counts = CountVector(vals);
    data.missing_num = missing;
    return data;
  };
  auto makeSkinny = [](std::initializer_list<std::pair<int64_t, int64_t>> vals, int64_t missing) {
    Data data;
    data.counts.emplace<SkinnyCounter8>(8);
    auto& skinny = std::get<SkinnyCounter8>(data.counts);
    for (auto [ord, count] : vals) {
      skinny.increment(ord, count);
    }
    data.missing_num = missing;
    return data;
  };
  auto asVec = [](const Data& data) {
    std::vector<int64_t> out(8);
    if (auto* ords = std::get_if<OrdHash>(&data.counts)) {
      for (auto [ord, count] : *ords) out[ord] = count;
    } else if (auto* vec = std::get_if<CountVector>(&data.counts)) {
      for (size_t i = 0; i < vec->size(); i++) out[i] = (*vec)[i];
    } else if (auto* skinny = std::get_if<SkinnyCounter8>(&data.counts)) {
      for (size_t i = 0; i < skinny->counts.size(); i++) out[i] = skinny->counts[i];
      for (auto [ord, count] : skinny->overflow) out[ord] += count;
    }
    return out;
  };
  auto expectMerge = [&](Data a, Data b, std::vector<int64_t> expected) {
    auto missing = a.missing_num + b.missing_num;
    auto* result = Data::merge(&a, &b);
    EXPECT_EQ(expected, asVec(*result));
    EXPECT_EQ(missing, result->missing_num);
  };

  {
    Data empty;
    empty.missing_num = 1;
    expectMerge(empty, makeOrd({{2, 3}}, 2), {0, 0, 3, 0, 0, 0, 0, 0});
  }
  {
    Data empty;
    empty.missing_num = 4;
    expectMerge(makeOrd({{1, 5}}, 3), empty, {0, 5, 0, 0, 0, 0, 0, 0});
  }
  expectMerge(makeOrd({{2, 1}}, 5), makeOrd({{2, 4}, {3, 6}}, 6), {0, 0, 5, 6, 0, 0, 0, 0});
  expectMerge(makeOrd({{1, 7}, {2, 1}}, 7), makeOrd({{1, 3}}, 8), {0, 10, 1, 0, 0, 0, 0, 0});
  expectMerge(makeSkinny({{2, 3}}, 9), makeOrd({{2, 4}, {4, 5}}, 10), {0, 0, 7, 0, 5, 0, 0, 0});
  expectMerge(makeVec({1, 0, 2, 0, 0, 0, 0, 0}, 11), makeOrd({{2, 5}, {5, 6}}, 12), {1, 0, 7, 0, 0, 6, 0, 0});
  expectMerge(makeVec({0, 2, 0, 0, 0, 0, 0, 0}, 13), makeSkinny({{1, 5}, {6, 300}}, 14), {0, 7, 0, 0, 0, 0, 300, 0});
  expectMerge(makeVec({1, 2, 0, 0, 0, 0, 0, 0}, 15), makeVec({3, 0, 4, 0, 0, 0, 0, 0}, 16), {4, 2, 4, 0, 0, 0, 0, 0});
}

// ensureRep is the storage-upgrade step calcOrdMap runs when a later segment
// wants a larger counter than the merged-so-far it obtained (move the old
// counts out, rebuild as the larger rep, fold the old back in).  It is the
// trickiest part of the SegmentMergeDriver conversion, and the engine only
// exercises the upgrade under a specific multi-segment completion order (so it
// is covered by RandomFacetTest but not deterministically there).  Test it
// directly.
TEST_F(FacetTest, ensureRepUpgradesAndPreservesCounts) {
  using Data = StrFacetOp::MergeableStrData;
  using Rep = Data::Rep;
  using CountVector = Data::CountVector;
  using OrdHash = Data::OrdHash;

  auto asVec = [](const Data& data) {
    std::vector<int64_t> out(8, 0);
    if (auto* ords = std::get_if<OrdHash>(&data.counts)) {
      for (auto [ord, count] : *ords) out[ord] = count;
    } else if (auto* vec = std::get_if<CountVector>(&data.counts)) {
      for (size_t i = 0; i < vec->size(); i++) out[i] = (*vec)[i];
    } else if (auto* skinny = std::get_if<SkinnyCounter8>(&data.counts)) {
      for (size_t i = 0; i < skinny->counts.size(); i++) out[i] = skinny->counts[i];
      for (auto [ord, count] : skinny->overflow) out[ord] += count;
    }
    return out;
  };
  auto makeMap = [](std::initializer_list<std::pair<const int64_t, int64_t>> vals, int64_t missing) {
    Data data; data.counts = OrdHash(vals); data.missing_num = missing; return data;
  };
  auto makeSkinny = [](std::initializer_list<std::pair<int64_t, int64_t>> vals, int64_t missing) {
    Data data;
    data.counts.emplace<SkinnyCounter8>(8);
    auto& s = std::get<SkinnyCounter8>(data.counts);
    for (auto [ord, count] : vals) s.increment(ord, count);
    data.missing_num = missing;
    return data;
  };

  // Fresh (monostate) builds the requested rep; a fresh vector is sized to globVals.
  { Data d; Data::ensureRep(d, Rep::Vector, 8);
    EXPECT_TRUE(std::holds_alternative<CountVector>(d.counts));
    EXPECT_EQ((size_t)8, std::get<CountVector>(d.counts).size()); }
  { Data d; Data::ensureRep(d, Rep::Hash, 8);
    EXPECT_TRUE(std::holds_alternative<OrdHash>(d.counts)); }
  { Data d; Data::ensureRep(d, Rep::Skinny, 8);
    EXPECT_TRUE(std::holds_alternative<SkinnyCounter8>(d.counts)); }

  // UPGRADE skinny -> vector (incl. an overflowed count): rep changes, counts
  // and missing_num are preserved.
  { Data d = makeSkinny({{2, 3}, {5, 300}}, 7);
    Data::ensureRep(d, Rep::Vector, 8);
    EXPECT_TRUE(std::holds_alternative<CountVector>(d.counts));
    EXPECT_EQ((std::vector<int64_t>{0, 0, 3, 0, 0, 300, 0, 0}), asVec(d));
    EXPECT_EQ(7, d.missing_num); }

  // UPGRADE map -> vector.
  { Data d = makeMap({{1, 5}, {3, 6}}, 4);
    Data::ensureRep(d, Rep::Vector, 8);
    EXPECT_TRUE(std::holds_alternative<CountVector>(d.counts));
    EXPECT_EQ((std::vector<int64_t>{0, 5, 0, 6, 0, 0, 0, 0}), asVec(d));
    EXPECT_EQ(4, d.missing_num); }

  // UPGRADE map -> skinny.
  { Data d = makeMap({{2, 9}, {6, 1}}, 2);
    Data::ensureRep(d, Rep::Skinny, 8);
    EXPECT_TRUE(std::holds_alternative<SkinnyCounter8>(d.counts));
    EXPECT_EQ((std::vector<int64_t>{0, 0, 9, 0, 0, 0, 1, 0}), asVec(d));
    EXPECT_EQ(2, d.missing_num); }

  // NEVER DOWNGRADE: an existing larger rep is kept, counts intact.
  { Data d = makeSkinny({{1, 4}}, 0);  // skinny, ask hash -> keep skinny
    Data::ensureRep(d, Rep::Hash, 8);
    EXPECT_TRUE(std::holds_alternative<SkinnyCounter8>(d.counts));
    EXPECT_EQ((std::vector<int64_t>{0, 4, 0, 0, 0, 0, 0, 0}), asVec(d)); }
  { Data d; d.counts = CountVector({1, 2, 0, 0, 0, 0, 0, 0}); d.missing_num = 3;  // vec, ask skinny -> keep vec
    Data::ensureRep(d, Rep::Skinny, 8);
    EXPECT_TRUE(std::holds_alternative<CountVector>(d.counts));
    EXPECT_EQ((std::vector<int64_t>{1, 2, 0, 0, 0, 0, 0, 0}), asVec(d));
    EXPECT_EQ(3, d.missing_num); }

  // SAME REP: existing storage and its accumulated counts are kept (not cleared).
  { Data d; d.counts = CountVector({5, 0, 7, 0, 0, 0, 0, 0});
    Data::ensureRep(d, Rep::Vector, 8);
    EXPECT_TRUE(std::holds_alternative<CountVector>(d.counts));
    EXPECT_EQ((std::vector<int64_t>{5, 0, 7, 0, 0, 0, 0, 0}), asVec(d)); }
}

TEST_F(FacetTest, emptyIndex) {
  CollectionHelper helper;
  
  // Test all field types that support faceting
  struct FieldTypeTest {
    std::string fieldName;
    std::string description;
    bool isRangeFacet;
  };
  
  std::vector<FieldTypeTest> fieldTypes = {
    {"price_i", "integer field", false},
    {"pricea_is", "multivalued integer field", false},
    {"category_s", "string field", false},
    {"categories_ss", "multivalued string field", false},
    {"description_w", "text field", false},
    {"price_i", "integer range facet", true},
    {"price_is", "multivalued integer range facet", true}
  };
  
  for (const auto& fieldType : fieldTypes) {
    // Create a search request with faceting on the field type
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");

    req->topDocs().countLimit().allQuery();

    // Add facet based on field type
    if (fieldType.isRangeFacet) {
      // Range facet for integer
      req->rangeFacet("f_range", fieldType.fieldName).range(0, 100, 10);
    } else {
      // Regular field facet
      auto& facet = req->facet("f", fieldType.fieldName);
      facet.limit(10);
      std::get<luxir::api::FieldFacet>(facet.rawOp().kind).missing = true; // Also test missing value handling
    }

    // Execute search on empty index
    req->execute(true);

    // Verify we get a response without crashing
    ASSERT_EQ(1u, req->responses.size()) << "Failed for " << fieldType.description;
    const auto& ops = req->responses[0]->proto.ops;

    // Check the appropriate facet result based on type
    if (fieldType.isRangeFacet) {
      ASSERT_TRUE(ops.contains("f_range")) << "Failed for " << fieldType.description;
      const auto* facetResult = ops.at("f_range")->facetResult();
      ASSERT_NE(facetResult, nullptr) << "Failed for " << fieldType.description;

      const auto& ids = std::get<luxir::api::ArrArrInt>(facetResult->bucket_ids->kind);
      ASSERT_EQ(10, (int)ids.v.size()) << "Failed for " << fieldType.description;
      ASSERT_EQ(10, (int)facetResult->counts.size()) << "Failed for " << fieldType.description;
      for (int64_t count : facetResult->counts) EXPECT_EQ(0, count);
    } else {
      ASSERT_TRUE(ops.contains("f")) << "Failed for " << fieldType.description;
      const auto* facetResult = ops.at("f")->facetResult();
      ASSERT_NE(facetResult, nullptr) << "Failed for " << fieldType.description;

      // Check appropriate bucket type based on field type
      if (fieldType.fieldName.contains("_i")) {
        // Integer field
        ASSERT_EQ(0, (int)std::get<luxir::api::ColInt>(facetResult->bucket_ids->kind).v.size()) << "Failed for " << fieldType.description;
      } else if (fieldType.fieldName.contains("_s") || fieldType.fieldName.contains("_w")) {
        // String or text field
        ASSERT_EQ(0, (int)std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind).v.size()) << "Failed for " << fieldType.description;
      }
      ASSERT_EQ(0, (int)facetResult->counts.size()) << "Failed for " << fieldType.description;

      // Since we requested missing=true, missing count should be 0 for empty index
      ASSERT_EQ(0, facetResult->missing.value_or(0)) << "Failed for " << fieldType.description;
    }
  }
}

TEST_F(FacetTest, pointsRangeFacetMatchesColumnWalk) {
  CollectionHelper helper;
  const std::array fields = {
    RangeSchemaField{"range_is", true, true},
    RangeSchemaField{"extreme_is", true, true}
  };
  setRangeFacetSchema(helper, fields);

  const int64_t i64min = std::numeric_limits<int64_t>::min();
  const int64_t i64max = std::numeric_limits<int64_t>::max();
  std::vector<Doc> docs = {
    flatdoc("id", "a", "range_is", vec_i(-5000, -1000, 0),
            "extreme_is", vec_i(i64min, i64min + 20)),
    flatdoc("id", "b", "range_is", vec_i(1000, 2000),
            "extreme_is", vec_i(0, 10)),
    flatdoc("id", "c", "range_is", vec_i(3000, 7000, 8000),
            "extreme_is", vec_i(i64max - 11, i64max)),
    flatdoc("id", "d", "range_is", vec_i(12000)),
    flatdoc("id", "missing")
  };
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  PointsRangeFacetTestGuard guard;
  auto run = [&](bool disablePoints) {
    IntFacetRangeReq::disablePointsRangeFacetForTests = disablePoints;
    SkipStats::reset();
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& all = req->rangeFacet("all", "range_is").range(-1500, 9100, 2700);
    std::get<api::RangeFacet>(all.rawOp().kind).missing = true;
    auto& filtered = req->rangeFacet("filtered", "range_is")
                         .range(-1500, 9100, 2700).mincount(2);
    std::get<api::RangeFacet>(filtered.rawOp().kind).missing = true;
    auto& extreme = req->rangeFacet("extreme", "extreme_is")
                        .range(i64min + 10, i64max - 10, i64max);
    std::get<api::RangeFacet>(extreme.rawOp().kind).missing = true;
    req->execute(false);
    EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->toString();

    const std::array allBounds = {
      std::pair<int64_t, int64_t>{-1500, 1200},
      std::pair<int64_t, int64_t>{1200, 3900},
      std::pair<int64_t, int64_t>{3900, 6600},
      std::pair<int64_t, int64_t>{6600, 9100}
    };
    const std::array<int64_t, 4> allCounts = {2, 2, 0, 1};
    expectRangeResult(rootFacetResult(*req, "all"), allBounds, allCounts, 1);
    const std::array filteredBounds = {
      std::pair<int64_t, int64_t>{-1500, 1200},
      std::pair<int64_t, int64_t>{1200, 3900}
    };
    const std::array<int64_t, 2> filteredCounts = {2, 2};
    expectRangeResult(rootFacetResult(*req, "filtered"), filteredBounds,
                      filteredCounts, 1);
    const std::array extremeBounds = {
      std::pair<int64_t, int64_t>{i64min + 10, 9},
      std::pair<int64_t, int64_t>{9, i64max - 10}
    };
    const std::array<int64_t, 2> extremeCounts = {2, 2};
    expectRangeResult(rootFacetResult(*req, "extreme"), extremeBounds,
                      extremeCounts, 2);

    std::array<std::vector<std::byte>, 3> encoded = {
      encodeFacetResult(*req, "all"), encodeFacetResult(*req, "filtered"),
      encodeFacetResult(*req, "extreme")
    };
    return std::pair{std::move(encoded), SkipStats::rangeFacetPointsArms};
  };

  auto [pointsResults, pointsArms] = run(false);
  auto [walkResults, walkArms] = run(true);
  EXPECT_EQ(0, pointsArms); // Multi-valued point ordinals count values, not docs.
  EXPECT_EQ(0, walkArms);
  EXPECT_EQ(pointsResults, walkResults);
  // Later tests (TermScorerTest) index into "main" without clearing first.
}

TEST_F(FacetTest, floatingRangeFacetMatchesScanAndColumnWalk) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {
    RangeSchemaField{"value_f", true, false, api::FieldDef::FieldClass::FLOAT},
    RangeSchemaField{"value_d", true, false, api::FieldDef::FieldClass::DOUBLE}
  };
  setRangeFacetSchema(helper, fields);

  const float floatEdge = 0.2f;
  const std::array floatValues = {
    -std::numeric_limits<float>::infinity(), -0.0f, 0.0f,
    std::nextafter(floatEdge, -std::numeric_limits<float>::infinity()),
    floatEdge,
    std::nextafter(floatEdge, std::numeric_limits<float>::infinity()),
    0.8f, std::nextafter(1.0f, 0.0f), 1.0f,
    std::numeric_limits<float>::infinity(),
    std::numeric_limits<float>::quiet_NaN()
  };
  const double doubleEdge = 0.25;
  const std::array doubleValues = {
    -std::numeric_limits<double>::infinity(), -0.0, 0.0,
    std::nextafter(doubleEdge, -std::numeric_limits<double>::infinity()),
    doubleEdge,
    std::nextafter(doubleEdge, std::numeric_limits<double>::infinity()),
    0.75, std::nextafter(1.0, 0.0), 1.0,
    std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::quiet_NaN()
  };
  for (size_t i = 0; i < floatValues.size(); i++) {
    ASSERT_TRUE(helper.index(flatdoc("id", "f" + std::to_string(i),
                                     "value_f", floatValues[i]),
                             UpdateMessage::NO_COMMIT).success);
  }
  for (size_t i = 0; i < doubleValues.size(); i++) {
    ASSERT_TRUE(helper.index(flatdoc("id", "d" + std::to_string(i),
                                     "value_d", doubleValues[i]),
                             i + 1 == doubleValues.size()
                                 ? UpdateMessage::COMMIT
                                 : UpdateMessage::NO_COMMIT).success);
  }

  const std::array<float, 6> floatFences = {
    0.0f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f
  };
  const std::array<double, 5> doubleFences = {
    0.0, 0.25, 0.5, 0.75, 1.0
  };
  PointsRangeFacetTestGuard guard;
  auto run = [&](bool disablePoints) {
    IntFacetRangeReq::disablePointsRangeFacetForTests = disablePoints;
    SkipStats::reset();
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->rangeFacet("floats", "value_f").rangeFp(-0.0, 1.0, 0.2);
    req->rangeFacet("doubles", "value_d").rangeFp(-0.0, 1.0, 0.25);
    req->rangeFacet("none", "value_d").rangeFp(0.0, 1.0, 0.25)
        .mincount(100);
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();

    const auto& floatResult = rootFacetResult(*req, "floats");
    expectFloatingRangeResult<api::ArrArrFloat>(
        floatResult, std::span<const float>(floatFences),
        std::span<const float>(floatValues));
    const auto& floatBounds = std::get<api::ArrArrFloat>(
        floatResult.bucket_ids->kind).v;
    EXPECT_EQ(0, std::bit_cast<uint32_t>(floatBounds.front().v.front()));
    EXPECT_EQ(0, floatResult.counts[2]);

    const auto& doubleResult = rootFacetResult(*req, "doubles");
    expectFloatingRangeResult<api::ArrArrDouble>(
        doubleResult, std::span<const double>(doubleFences),
        std::span<const double>(doubleValues));
    const auto& doubleBounds = std::get<api::ArrArrDouble>(
        doubleResult.bucket_ids->kind).v;
    EXPECT_EQ(0, std::bit_cast<uint64_t>(doubleBounds.front().v.front()));
    EXPECT_EQ(0, doubleResult.counts[2]);

    const auto& none = rootFacetResult(*req, "none");
    EXPECT_TRUE(std::get<api::ArrArrDouble>(none.bucket_ids->kind).v.empty());
    EXPECT_TRUE(none.counts.empty());
    std::array<std::vector<std::byte>, 3> encoded = {
      encodeFacetResult(*req, "floats"), encodeFacetResult(*req, "doubles"),
      encodeFacetResult(*req, "none")
    };
    return std::pair{std::move(encoded), SkipStats::rangeFacetPointsArms};
  };

  auto [pointsResults, pointsArms] = run(false);
  auto [walkResults, walkArms] = run(true);
  EXPECT_EQ(3, pointsArms);
  EXPECT_EQ(0, walkArms);
  EXPECT_EQ(pointsResults, walkResults);
}

TEST_F(FacetTest, pointsRangeFacetFallbacks) {
  PointsRangeFacetTestGuard guard;
  IntFacetRangeReq::disablePointsRangeFacetForTests = false;

  auto indexDocs = [](CollectionHelper& helper) {
    const std::array fields = {
      RangeSchemaField{"range_i", true, false},
      RangeSchemaField{"walk_i", false, false}
    };
    setRangeFacetSchema(helper, fields);
    std::vector<Doc> docs = {
      flatdoc("id", "a", "tag_s", "keep", "range_i", 1000, "walk_i", 1000),
      flatdoc("id", "b", "tag_s", "drop", "range_i", 2000, "walk_i", 2000),
      flatdoc("id", "c", "tag_s", "keep")
    };
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  };
  const std::array bounds = {
    std::pair<int64_t, int64_t>{0, 1000},
    std::pair<int64_t, int64_t>{1000, 2000},
    std::pair<int64_t, int64_t>{2000, 3000}
  };

  {
    CollectionHelper helper;
    indexDocs(helper);
    ASSERT_TRUE(helper.deleteById("b", UpdateMessage::COMMIT).success);
    SkipStats::reset();
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& facet = req->rangeFacet("f", "range_i").range(0, 3000, 1000);
    std::get<api::RangeFacet>(facet.rawOp().kind).missing = true;
    req->execute(false);
    EXPECT_EQ(0, SkipStats::rangeFacetPointsArms);
    const std::array<int64_t, 3> counts = {0, 1, 0};
    expectRangeResult(rootFacetResult(*req, "f"), bounds, counts, 1);
  }

  {
    CollectionHelper helper;
    helper.clear();
    indexDocs(helper);
    SkipStats::reset();
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& top = req->topDocs("q");
    top.matchQuery("tag_s", "keep");
    auto& facet = top.rangeFacet("f", "range_i").range(0, 3000, 1000);
    std::get<api::RangeFacet>(facet.rawOp().kind).missing = true;
    req->execute(false);
    EXPECT_EQ(0, SkipStats::rangeFacetPointsArms);
    const auto* docs = req->docList("q");
    ASSERT_NE(nullptr, docs);
    const std::array<int64_t, 3> counts = {0, 1, 0};
    expectRangeResult(*docs->ops.at("f")->facetResult(), bounds, counts, 1);
  }

  {
    CollectionHelper helper;
    helper.clear();
    indexDocs(helper);
    SkipStats::reset();
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& facet = req->rangeFacet("f", "walk_i").range(0, 3000, 1000);
    std::get<api::RangeFacet>(facet.rawOp().kind).missing = true;
    req->execute(false);
    EXPECT_EQ(0, SkipStats::rangeFacetPointsArms);
    const std::array<int64_t, 3> counts = {0, 1, 1};
    expectRangeResult(rootFacetResult(*req, "f"), bounds, counts, 1);
  }
}

// The zone walk (whole blocks and leaves counted from their zones, straddling
// zones bucketed against their own fences) must reproduce the doc walk exactly
// across column shapes, domains, deletions, sub-ops, bucket-domain chunking,
// fence kinds and bounds:data grids.
TEST_F(FacetTest, zoneRangeFacetMatchesDocWalk) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {
    RangeSchemaField{"when_dt", false, false, api::FieldDef::FieldClass::DATE},
    RangeSchemaField{"rand_dt", false, false, api::FieldDef::FieldClass::DATE},
    RangeSchemaField{"step_i", false, false},
    RangeSchemaField{"rand_i", false, false},
    RangeSchemaField{"plateau_i", false, false},
    RangeSchemaField{"step_f", false, false, api::FieldDef::FieldClass::FLOAT},
    RangeSchemaField{"rand_d", false, false, api::FieldDef::FieldClass::DOUBLE},
    RangeSchemaField{"sparse_i", false, false},
    RangeSchemaField{"multi_is", false, true}
  };
  setRangeFacetSchema(helper, fields);

  // Three segments of time-ordered docs, 7 minutes apart from 2024-01-15 UTC.
  // rand_dt holds unclustered instants over the ten years from 2020-01-01
  // UTC, rand_d unclustered doubles in [-1000, 1000), and step_f exact FLOAT
  // steps from negative to positive in doc order, with a few non-finite and
  // signed-zero values. plateau_i is constant over 1024-doc plateaus a
  // million apart, with one sentinel far below them in doc 4001, which
  // neither filter matches.
  const int64_t base = 1705276800000LL;
  const int64_t step = 7 * 60 * 1000LL;
  const int64_t randBase = 1577836800000LL;
  const uint64_t tenYears = 3653 * 86'400'000ULL;
  const float floatInf = std::numeric_limits<float>::infinity();
  const float floatNan = std::numeric_limits<float>::quiet_NaN();
  const std::map<int32_t, float> specialFloats = {
    {300, -floatInf}, {9409, floatInf}, {12'501, -0.0f}, {13'005, floatNan},
    {24'003, -floatNan}
  };
  std::mt19937_64 rng(42);
  std::vector<std::string> deleted;
  int32_t doc = 0;
  for (int32_t segDocs : {12000, 10000, 3000}) {
    std::vector<Doc> docs;
    for (int32_t i = 0; i < segDocs; i++, doc++) {
      int64_t randWhen = randBase + (int64_t)(rng() % tenYears);
      int64_t randInt = (int64_t)(rng() % 100'000);
      double randDouble = (double)((int64_t)(rng() % 2'000'000) - 1'000'000) / 1000;
      int64_t plateau = doc == 4001 ? std::numeric_limits<int64_t>::min() + 1
                                    : doc / 1024 * 1'000'000LL;
      auto special = specialFloats.find(doc);
      float stepFloat = special != specialFloats.end() ? special->second
                                                       : (float)(doc - 12'500) * 0.125f;
      Doc d = flatdoc("id", std::to_string(doc), "when_dt", base + doc * step,
                      "rand_dt", randWhen, "step_i", (int64_t)doc,
                      "rand_i", randInt, "plateau_i", plateau, "step_f", stepFloat,
                      "rand_d", randDouble);
      if (doc % 3 == 0) appendFlat(d, "tag_s", "third");
      if (doc % 97 == 0) appendFlat(d, "tag_s", "rare");
      if (doc % 10 != 0) appendFlat(d, "sparse_i", (int64_t)doc);
      if (doc % 4 != 0) {
        appendFlat(d, "multi_is", vec_i(doc, doc + 700 * (doc % 3)));
      }
      if (segDocs == 10000 && doc % 11 == 0) deleted.push_back(std::to_string(doc));
      docs.push_back(std::move(d));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteByIds(std::span<const std::string>(deleted),
                                 UpdateMessage::COMMIT).success);

  const int64_t lastWhen = base + (doc - 1) * step;
  const int64_t hour = 60 * 60 * 1000LL;
  using Unit = api::CalendarGap_::Unit;
  // A SUB facet carries an avg sub-op, so it also builds bucket domains; a
  // DATA facet derives its bounds from the data.
  enum : int { SUB = 1, DATA = 2 };
  struct Spec {
    std::string_view name;
    std::string_view field;
    std::function<void(OpCursor&)> configure;
    int kind = 0;
  };
  const std::vector<Spec> specs = {
    // Fixed gap clipped inside the data at both ends.
    {"hours", "when_dt", [&](OpCursor& f) {
      f.range(base + 12'345'678, lastWhen - 9'876'543, hour); }},
    {"days", "when_dt", [](OpCursor& f) {
      f.calendarRange("2024-01-20", "2024-05-10", 1, Unit::DAY, "America/Denver"); }},
    {"months", "when_dt", [](OpCursor& f) {
      f.calendarRange("2024-02-01", "2024-05-01", 1, Unit::MONTH, "America/Denver"); }},
    // Fences on and off the 512-value leaf grid, and buckets spanning blocks.
    {"step512", "step_i", [](OpCursor& f) { f.range(0, 30'000, 512); }},
    {"step500", "step_i", [](OpCursor& f) { f.range(7, 24'000, 500); }},
    {"step_wide", "step_i", [](OpCursor& f) { f.range(-5, 100'000, 9000); }},
    // Unclustered values: straddling zones reach a few or many fences.
    {"rand_few", "rand_i", [](OpCursor& f) { f.range(1000, 99'000, 24'000); }},
    {"rand_many", "rand_i", [](OpCursor& f) { f.range(0, 100'000, 1000); }},
    // Thousands of calendar fences per zone, with a run directory (DST days)
    // and without one (months).
    {"rand_days", "rand_dt", [](OpCursor& f) {
      f.calendarRange("2020-03-01", "2029-11-01", 1, Unit::DAY, "America/Denver"); }},
    {"rand_months", "rand_dt", [](OpCursor& f) {
      f.calendarRange("2020-03-01", "2029-11-01", 1, Unit::MONTH, "America/Denver"); }},
    // FLOAT and DOUBLE fences over negative and positive values.
    {"step_float", "step_f", [](OpCursor& f) { f.rangeFp(-1000.0, 1000.0, 125.0); }},
    {"rand_double", "rand_d", [](OpCursor& f) { f.rangeFp(-900.0, 900.0, 15.0); }},
    {"sparse", "sparse_i", [](OpCursor& f) { f.range(100, 24'000, 1024); }},
    {"multi", "multi_is", [](OpCursor& f) { f.range(0, 26'000, 2048); }},
    {"sub_step", "step_i", [](OpCursor& f) {
      f.range(100, 20'000, 4000).avg("a", "rand_i"); }, SUB},
    {"sub_days", "when_dt", [](OpCursor& f) {
      f.calendarRange("2024-03-01", "2024-04-15", 1, Unit::DAY, "America/Denver")
          .avg("a", "rand_i"); }, SUB},
    {"sub_month", "when_dt", [](OpCursor& f) {
      f.calendarRange("2024-02-01", "2024-05-01", 1, Unit::MONTH, "UTC")
          .avg("a", "rand_i"); }, SUB},
    {"sub_float", "step_f", [](OpCursor& f) {
      f.rangeFp(-1000.0, 1000.0, 250.0).avg("a", "rand_i"); }, SUB},
    // bounds:data grids. A leaf spans about 60 hours of when_dt, so hourly
    // and daily cells only straddle; weeks (IANA fixed gap) and months count
    // whole zones.
    {"data_hours", "when_dt", [&](OpCursor& f) { f.rangeData(hour); }, DATA},
    {"data_days", "when_dt", [](OpCursor& f) {
      f.rangeDataCalendar(1, Unit::DAY, "America/Denver"); }, DATA},
    {"data_weeks", "when_dt", [&](OpCursor& f) {
      f.rangeData(7 * 24 * hour);
      std::get<api::RangeFacet>(f.rawOp().kind).time_zone = "America/Denver"; }, DATA},
    {"data_months", "when_dt", [](OpCursor& f) {
      f.rangeDataCalendar(1, Unit::MONTH, "America/Denver"); }, DATA},
    {"data_step", "step_i", [](OpCursor& f) { f.rangeData(1000); }, DATA},
    {"data_float", "step_f", [](OpCursor& f) { f.rangeDataFp(125.0); }, DATA},
    {"data_sub", "step_i", [](OpCursor& f) {
      f.rangeData(2000).avg("a", "rand_i"); }, DATA | SUB}
  };

  struct Outcome {
    bool ok = false;
    std::string error;
    std::vector<std::pair<std::string_view, std::vector<std::byte>>> results;
    int64_t zoneRuns = 0;
    int64_t domainRuns = 0;
  };
  auto run = [&](std::string_view filter, bool zones, std::span<const Spec> list) {
    IntFacetRangeReq::disableZoneRangeFacetForTests = !zones;
    SkipStats::reset();
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    OpCursor* top = nullptr;
    if (!filter.empty()) {
      top = &req->topDocs("q");
      top->matchQuery("tag_s", filter).limit(0);
    }
    for (const auto& spec : list) {
      OpCursor& facet = top ? top->rangeFacet(spec.name, spec.field)
                            : req->rangeFacet(spec.name, spec.field);
      std::get<api::RangeFacet>(facet.rawOp().kind).missing = true;
      spec.configure(facet);
    }
    req->execute(false);
    Outcome outcome{req->ok(), req->errorMsg(), {}, SkipStats::rangeFacetZoneRuns,
                    SkipStats::rangeFacetZoneDomainRuns};
    if (!outcome.ok) return outcome;
    for (const auto& spec : list) {
      const auto& result = top ? topFacetResult(*req, "q", spec.name)
                               : rootFacetResult(*req, spec.name);
      if (!top && spec.name == "step_wide") {
        // Every live doc lands in one bucket.
        EXPECT_EQ(doc - (int64_t)deleted.size(),
                  std::accumulate(result.counts.begin(), result.counts.end(), 0LL));
      }
      std::vector<std::byte> bytes;
      EXPECT_TRUE(api::encode(result, bytes));
      outcome.results.emplace_back(spec.name, std::move(bytes));
    }
    return outcome;
  };
  // The specs with (or, for kind 0, without) any of the kind bits.
  auto pick = [&](int kind) {
    std::vector<Spec> list;
    for (const auto& spec : specs) {
      if (kind == 0 ? (spec.kind & DATA) == 0 : (spec.kind & kind) != 0) list.push_back(spec);
    }
    return list;
  };
  // Column metrics fold into the count pass unless forced onto bucket
  // domains, whose zone construction is then under test.
  auto check = [&](std::string_view filter, std::span<const Spec> list) {
    bool domains = forcedFacetSubOpInline == FacetSubOpInlineMode::SORT_KEY_ONLY;
    Outcome zones = run(filter, true, list);
    Outcome walk = run(filter, false, list);
    EXPECT_TRUE(zones.ok) << zones.error;
    EXPECT_TRUE(walk.ok) << walk.error;
    EXPECT_GT(zones.zoneRuns, 0);
    EXPECT_EQ(domains, zones.domainRuns > 0);
    EXPECT_EQ(0, walk.zoneRuns);
    EXPECT_EQ(0, walk.domainRuns);
    ASSERT_EQ(zones.results.size(), walk.results.size());
    for (size_t i = 0; i < zones.results.size(); i++) {
      EXPECT_EQ(zones.results[i], walk.results[i]);
    }
  };

  // Domains: all live docs (a liveDocs bitset in the segment with deletions),
  // a bitset filter, and an array filter. The explicit facets run together;
  // the sub facets run again with one bucket domain per chunk, so a zone
  // reaching only other buckets adds nothing; the DATA facets run alone, so
  // their zone runs are counted apart.
  SkipStatsScope stats;
  SearchOverridesGuard overrides(IntFacetRangeReq::disableZoneRangeFacetForTests,
                                 forcedRangeFacetBucketDomainByteBudget,
                                 forcedFacetSubOpInline);
  const std::vector<Spec> explicitSpecs = pick(0), subSpecs = pick(SUB),
                          dataSpecs = pick(DATA);
  using Mode = FacetSubOpInlineMode;
  const std::array<std::pair<std::string_view, Mode>, 6> rounds{{
      {"", Mode::SORT_KEY_ONLY}, {"third", Mode::SORT_KEY_ONLY}, {"rare", Mode::SORT_KEY_ONLY},
      {"", Mode::AUTO}, {"third", Mode::AUTO}, {"rare", Mode::AUTO}}};
  for (auto [filter, mode] : rounds) {
    SCOPED_TRACE(std::format("filter '{}' fused {}", filter, mode == Mode::AUTO));
    forcedFacetSubOpInline = mode;
    {
      SCOPED_TRACE("explicit");
      check(filter, explicitSpecs);
    }
    {
      SCOPED_TRACE("chunked sub-ops");
      forcedRangeFacetBucketDomainByteBudget = 1;
      check(filter, subSpecs);
      forcedRangeFacetBucketDomainByteBudget = 0;
    }
    {
      SCOPED_TRACE("bounds:data");
      check(filter, dataSpecs);
    }
  }

  // Single DATA facets whose outcome, counts or error, must not depend on the
  // walk. The plateau_i sentinel is below anything the grid can floor: a zone
  // holding it decodes, so the filtered requests succeed, and only the
  // unfiltered one sees it, failing as the doc walk does. One-unit cells
  // over the plateaus exceed the cell cap from whole zones and from values.
  const std::vector<Spec> sentinel = {
    {"f", "plateau_i", [](OpCursor& f) { f.rangeData(1000); }, DATA}
  };
  const std::vector<Spec> tooMany = {
    {"f", "plateau_i", [](OpCursor& f) { f.rangeData(1); }, DATA}
  };
  for (std::string_view filter : {"", "third", "rare"}) {
    SCOPED_TRACE(std::format("filter '{}'", filter));
    Outcome zones = run(filter, true, sentinel);
    Outcome walk = run(filter, false, sentinel);
    EXPECT_EQ(!filter.empty(), zones.ok) << zones.error;
    EXPECT_EQ(zones.ok, walk.ok);
    EXPECT_EQ(zones.error, walk.error);
    EXPECT_EQ(zones.results, walk.results);
    if (filter.empty()) {
      EXPECT_NE(std::string::npos, walk.error.find("overflow")) << walk.error;
    } else {
      EXPECT_GT(zones.zoneRuns, 0);
    }

    zones = run(filter, true, tooMany);
    walk = run(filter, false, tooMany);
    EXPECT_FALSE(zones.ok);
    EXPECT_FALSE(walk.ok);
    EXPECT_GT(zones.zoneRuns, 0);
    EXPECT_EQ(zones.error, walk.error);
    EXPECT_NE(std::string::npos, zones.error.find("use a larger gap")) << zones.error;
  }
}

// Historical transition expectations depend on the process tzdb snapshot.
TEST_F(FacetTest, calendarDateRangeDenverDstAndPointsParity) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {
    RangeSchemaField{"when_dt", true, false, api::FieldDef::FieldClass::DATE}
  };
  setRangeFacetSchema(helper, fields);

  TimeZone denver = zone("America/Denver");
  std::array<int64_t, 6> fences;
  const std::array dates = {
    "2024-03-09", "2024-03-10", "2024-03-11",
    "2024-03-12", "2024-03-13", "2024-03-14"
  };
  for (size_t i = 0; i < fences.size(); i++) fences[i] = localLo(dates[i], denver);
  EXPECT_EQ(24 * 60 * 60 * 1000LL, fences[1] - fences[0]);
  EXPECT_EQ(23 * 60 * 60 * 1000LL, fences[2] - fences[1]);
  EXPECT_EQ(24 * 60 * 60 * 1000LL, fences[3] - fences[2]);

  const std::array values = {
    fences[0], fences[1] - 1,
    fences[1], fences[1] + 1, fences[2] - 1,
    fences[2], fences[3] - 1,
    fences[3], fences[4] - 1
  };
  for (size_t i = 0; i < values.size(); i++) {
    ASSERT_TRUE(helper.index(
        flatdoc("id", std::to_string(i), "when_dt", values[i]),
        i + 1 == values.size() ? UpdateMessage::COMMIT
                               : UpdateMessage::NO_COMMIT).success);
  }

  PointsRangeFacetTestGuard guard;
  auto run = [&](bool disablePoints) {
    IntFacetRangeReq::disablePointsRangeFacetForTests = disablePoints;
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->rangeFacet("days", "when_dt").calendarRange(
        "2024-03-09", "2024-03-14", 1,
        api::CalendarGap_::Unit::DAY, "America/Denver");
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const auto& result = rootFacetResult(*req, "days");
    const std::array expectedCounts = {2LL, 3LL, 2LL, 2LL, 0LL};
    EXPECT_EQ(expectedCounts.size(), result.counts.size());
    std::vector<int64_t> actualCounts(result.counts.begin(), result.counts.end());
    std::vector<int64_t> wantedCounts(expectedCounts.begin(), expectedCounts.end());
    EXPECT_EQ(wantedCounts, actualCounts);
    EXPECT_EQ((int64_t)values.size(),
              std::accumulate(result.counts.begin(), result.counts.end(), 0LL));
    return encodeFacetResult(*req, "days");
  };
  EXPECT_EQ(run(false), run(true));
}

TEST_F(FacetTest, calendarDateRangeTransitionFenceEdges) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {
    RangeSchemaField{"when_dt", true, false, api::FieldDef::FieldClass::DATE}
  };
  setRangeFacetSchema(helper, fields);

  int64_t transition = epoch("2024-03-10T09:00:00Z");
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "when_dt", transition - 1),
                           UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "when_dt", transition),
                           UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "c", "when_dt", transition + 1),
                           UpdateMessage::COMMIT).success);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->rangeFacet("days", "when_dt").calendarRange(
      "2024-03-09T02", "2024-03-11T02", 1,
      api::CalendarGap_::Unit::DAY, "America/Denver");
  req->execute(false);
  ASSERT_OK(req);
  const std::array bounds = {
    std::pair{epoch("2024-03-09T09:00:00Z"), transition},
    std::pair{transition, epoch("2024-03-11T08:00:00Z")}
  };
  const std::array<int64_t, 2> counts = {1, 2};
  expectRangeResult(rootFacetResult(*req, "days"), bounds, counts, -1);
}

TEST_F(FacetTest, dateRangeFacetZoneInheritanceAndOverrides) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {
    RangeSchemaField{"when_dt", false, false, api::FieldDef::FieldClass::DATE}
  };
  setRangeFacetSchema(helper, fields);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main").timeZone("America/Denver");
  req->rangeFacet("inherited", "when_dt").calendarRange(
      "2024-03-10", "2024-03-11", 1, api::CalendarGap_::Unit::DAY);
  req->rangeFacet("override", "when_dt").calendarRange(
      "2024-03-10", "2024-03-11", 1, api::CalendarGap_::Unit::DAY,
      "America/New_York");
  req->rangeFacet("utc", "when_dt").calendarRange(
      "2024-03-10", "2024-03-11", 1, api::CalendarGap_::Unit::DAY, "UTC");
  req->execute(false);
  ASSERT_OK(req);

  auto firstBound = [&](std::string_view name) {
    return std::get<api::ArrArrInt>(
        rootFacetResult(*req, name).bucket_ids->kind).v[0].v[0];
  };
  EXPECT_EQ(epoch("2024-03-10T07:00:00Z"), firstBound("inherited"));
  EXPECT_EQ(epoch("2024-03-10T05:00:00Z"), firstBound("override"));
  EXPECT_EQ(epoch("2024-03-10T00:00:00Z"), firstBound("utc"));
}

TEST_F(FacetTest, dateRangeFacetDateMathBounds) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {
    RangeSchemaField{"when_dt", false, false, api::FieldDef::FieldClass::DATE}
  };
  setRangeFacetSchema(helper, fields);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  int64_t now = req->dateMathNowEpochMillis;
  req->rangeFacet("days", "when_dt").range(
      "NOW/DAY-30DAYS", "NOW/DAY+1DAY", 86400000);
  req->execute(false);
  ASSERT_OK(req);
  const auto& bounds = std::get<api::ArrArrInt>(
      rootFacetResult(*req, "days").bucket_ids->kind).v;
  ASSERT_EQ(31u, bounds.size());
  EXPECT_EQ(localLo("NOW/DAY-30DAYS", TimeZone::utc(), now), bounds.front().v[0]);
  EXPECT_EQ(localLo("NOW/DAY+1DAY", TimeZone::utc(), now), bounds.back().v[1]);
}

TEST_F(FacetTest, dateRangeFacetSkippedBoundWarns) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {
    RangeSchemaField{"when_dt", false, false, api::FieldDef::FieldClass::DATE}
  };
  setRangeFacetSchema(helper, fields);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& cursor = req->rangeFacet("minutes", "when_dt")
                     .range("2024-03-10T02:30", "2024-03-10T04", 60000);
  std::get<api::RangeFacet>(cursor.rawOp().kind).time_zone = "America/Denver";
  req->execute(false);
  ASSERT_OK(req);
  ASSERT_TRUE(req->hasWarning("date_granule_skipped"));
  bool actionable = false;
  for (const auto& warning : req->respWarnings()) {
    if (warning.code == "date_granule_skipped") {
      actionable = warning.message.find("facet 'minutes'") != std::string_view::npos
          && warning.message.find("2024-03-10T02:30") != std::string_view::npos;
    }
  }
  EXPECT_TRUE(actionable);
}

TEST_F(FacetTest, calendarDateRangeFromStartAndFoldProvenance) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {
    RangeSchemaField{"when_dt", false, false, api::FieldDef::FieldClass::DATE}
  };
  setRangeFacetSchema(helper, fields);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->rangeFacet("month_ends", "when_dt").calendarRange(
      "2024-01-31", "2024-04-01", 1,
      api::CalendarGap_::Unit::MONTH, "UTC");
  req->rangeFacet("havana", "when_dt").calendarRange(
      "2015-01-01T00", "2015-12-01T00", 1,
      api::CalendarGap_::Unit::MONTH, "America/Havana");
  req->rangeFacet("fixed_days", "when_dt").calendarRange(
      "2024-03-09", "2024-03-12", 1,
      api::CalendarGap_::Unit::DAY, "+05:30");
  req->execute(false);
  ASSERT_OK(req);

  const auto& months = std::get<api::ArrArrInt>(
      rootFacetResult(*req, "month_ends").bucket_ids->kind).v;
  ASSERT_EQ(3u, months.size());
  EXPECT_EQ(epoch("2024-02-29T00:00:00Z"), months[0].v[1]);
  EXPECT_EQ(epoch("2024-03-31T00:00:00Z"), months[1].v[1]);
  EXPECT_EQ(epoch("2024-04-01T00:00:00Z"), months[2].v[1]);

  const auto& havana = std::get<api::ArrArrInt>(
      rootFacetResult(*req, "havana").bucket_ids->kind).v;
  ASSERT_EQ(11u, havana.size());
  EXPECT_EQ(epoch("2015-11-01T05:00:00Z"), havana[9].v[1]);

  const auto& fixed = std::get<api::ArrArrInt>(
      rootFacetResult(*req, "fixed_days").bucket_ids->kind).v;
  ASSERT_EQ(3u, fixed.size());
  for (const auto& pair : fixed) EXPECT_EQ(86400000, pair.v[1] - pair.v[0]);
}

// Pacific/Apia skipped 2011-12-30 when it moved across the dateline.
TEST_F(FacetTest, calendarDateRangeApiaSkippedDayParityAndWarning) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {
    RangeSchemaField{"when_dt", true, false, api::FieldDef::FieldClass::DATE}
  };
  setRangeFacetSchema(helper, fields);
  const std::array values = {
    epoch("2011-12-29T10:00:00Z"),
    epoch("2011-12-30T10:00:00Z"),
    epoch("2011-12-31T10:00:00Z")
  };
  for (size_t i = 0; i < values.size(); i++) {
    ASSERT_TRUE(helper.index(
        flatdoc("id", std::to_string(i), "when_dt", values[i]),
        i + 1 == values.size() ? UpdateMessage::COMMIT
                               : UpdateMessage::NO_COMMIT).success);
  }

  PointsRangeFacetTestGuard guard;
  auto run = [&](bool disablePoints) {
    IntFacetRangeReq::disablePointsRangeFacetForTests = disablePoints;
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->rangeFacet("by_day", "when_dt").calendarRange(
        "2011-12-29", "2012-01-02", 1,
        api::CalendarGap_::Unit::DAY, "Pacific/Apia");
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_TRUE(req->hasWarning("calendar_bucket_skipped"));
    bool actionable = false;
    for (const auto& warning : req->respWarnings()) {
      if (warning.code == "calendar_bucket_skipped") {
        EXPECT_NE(warning.message.find("facet 'by_day'"), std::string_view::npos)
            << warning.message;
        EXPECT_NE(warning.message.find("2011-12-30"), std::string_view::npos)
            << warning.message;
        actionable = warning.message.find("facet 'by_day'") != std::string_view::npos
            && warning.message.find("2011-12-30") != std::string_view::npos;
      }
    }
    EXPECT_TRUE(actionable);
    EXPECT_EQ(3u, rootFacetResult(*req, "by_day").counts.size());
    return encodeFacetResult(*req, "by_day");
  };
  EXPECT_EQ(run(false), run(true));
}

TEST_F(FacetTest, rangeFacetValidationAndDegenerateRanges) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {
    RangeSchemaField{"number_i", false, false},
    RangeSchemaField{"when_dt", false, false, api::FieldDef::FieldClass::DATE},
    RangeSchemaField{"number_f", false, false, api::FieldDef::FieldClass::FLOAT},
    RangeSchemaField{"number_d", false, false, api::FieldDef::FieldClass::DOUBLE}
  };
  setRangeFacetSchema(helper, fields);

  auto expectError = [&](auto configure, std::string_view text) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    configure(*req);
    req->execute(false);
    EXPECT_FALSE(req->ok());
    EXPECT_NE(req->errorMsg().find(text), std::string::npos) << req->errorMsg();
  };
  expectError([](LocalReq& req) { req.rangeFacet("f", "number_i"); },
              "start and end are required");
  expectError([](LocalReq& req) {
    auto& cursor = req.rangeFacet("f", "number_i").range(0, 10, 1);
    std::get<api::RangeFacet>(cursor.rawOp().kind).end.reset();
  }, "start and end are required");
  expectError([](LocalReq& req) { req.rangeFacet("f", "number_i").range(4, 4, 1); },
              "start must be less than end");
  expectError([](LocalReq& req) { req.rangeFacet("f", "number_i").range(5, 4, 1); },
              "start must be less than end");
  expectError([](LocalReq& req) {
    auto& cursor = req.rangeFacet("f", "when_dt")
                       .range("2024-03-10T02", "2024-03-10T03", 1);
    std::get<api::RangeFacet>(cursor.rawOp().kind).time_zone = "America/Denver";
  }, "start must be less than end");
  expectError([](LocalReq& req) {
    auto& cursor = req.rangeFacet("f", "number_i").range(0, 10, 1);
    std::get<api::RangeFacet>(cursor.rawOp().kind).time_zone = "UTC";
  }, "only valid for DATE fields");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_i").calendarRange(
        "0", "10", 1, api::CalendarGap_::Unit::DAY);
  }, "only valid for DATE fields");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "when_dt").calendarRange(
        "2024-01-01", "2024-01-02", 1, api::CalendarGap_::Unit::DAY,
        "No/Such_Zone");
  }, "No/Such_Zone");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_i").range(0, 100001, 1);
  }, "100000 bucket limit");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_i").range(0, 2000, 1).avg("a", "number_i");
  }, "limited to 1024 buckets");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_i").range(0, 10, 0);
  }, "gap must be > 0");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "when_dt").calendarRange(
        "2024-01-01", "2024-01-02", 0, api::CalendarGap_::Unit::DAY);
  }, "requires n > 0");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "when_dt").calendarRange(
        "2024-01-01", "2024-01-02", 1, api::CalendarGap_::Unit::UNKNOWN);
  }, "requires n > 0");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_f").rangeFp(
        std::numeric_limits<double>::quiet_NaN(), 1.0, 0.1);
  }, "range start must be finite");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_d").rangeFp(
        0.0, std::numeric_limits<double>::infinity(), 0.1);
  }, "range end must be finite");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_d").rangeFp(
        0.0, 1.0, std::numeric_limits<double>::quiet_NaN());
  }, "range gap must be finite");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_f").rangeFp(
        0.0, 1.0, std::numeric_limits<double>::infinity());
  }, "range gap must be finite");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_f").rangeFp(0.0, 1.0, -0.0);
  }, "gap must be > 0");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_f").rangeFp(16777216.0, 16777220.0, 1.0);
  }, "fence 1");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_f").rangeFp(0.0, 1e300, 1e299);
  }, "not finite after FLOAT rounding");
  expectError([](LocalReq& req) {
    auto& cursor = req.rangeFacet("f", "number_f").rangeFp(0.0, 1.0, 0.1);
    std::get<api::RangeFacet>(cursor.rawOp().kind).time_zone = "UTC";
  }, "only valid for DATE fields");
  expectError([](LocalReq& req) {
    req.rangeFacet("f", "number_d").calendarRange(
        "0", "1", 1, api::CalendarGap_::Unit::DAY);
  }, "only valid for DATE fields");
}

TEST_F(FacetTest, rangeFacetEmptyDomainAndPartialLastBucket) {
  CollectionHelper helper;
  helper.clear();
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "number_i", 9, "pick_s", "no"),
                           UpdateMessage::COMMIT).success);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q");
  top.matchQuery("pick_s", "yes");
  top.rangeFacet("f", "number_i").range(0, 10, 4);
  req->execute(false);
  ASSERT_OK(req);
  const auto* docs = req->docList("q");
  ASSERT_NE(nullptr, docs);
  const std::array bounds = {
    std::pair<int64_t, int64_t>{0, 4},
    std::pair<int64_t, int64_t>{4, 8},
    std::pair<int64_t, int64_t>{8, 10}
  };
  const std::array<int64_t, 3> counts = {0, 0, 0};
  expectRangeResult(*docs->ops.at("f")->facetResult(), bounds, counts, -1);
}

TEST_F(FacetTest, emptyIndexNestedFacet) {
  CollectionHelper helper;

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  auto& topDocs = req->topDocs();
  topDocs.countLimit().allQuery();

  auto& facet = topDocs.facet("f", "category_s");
  facet.limit(10);
  std::get<luxir::api::FieldFacet>(facet.rawOp().kind).missing = true;

  req->execute(true);

  ASSERT_OK(req);
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  ASSERT_EQ(0, docs->found.value_or(0));
  ASSERT_TRUE(docs->ops.contains("f")) << req->toString();
  const auto* facetResult = docs->ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr) << req->toString();
  EXPECT_EQ(0, (int)std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind).v.size());
  EXPECT_EQ(0, (int)facetResult->counts.size());
  EXPECT_EQ(0, facetResult->missing.value_or(0));
}

TEST_F(FacetTest, singleSegment) {
  CollectionHelper helper;
  
  // Add some documents with integer and string fields using dynamic field naming
  std::vector<std::string> colors = {"red", "blue", "green", "red", "blue"};
  for (int i = 0; i < 5; i++) {
    helper.index(flatdoc("id", std::to_string(i), 
                        "price_i", i * 10,
                        "color_s", colors[i]), UpdateMessage::NO_COMMIT);
  }
  helper.commit();
  
  // Test integer faceting
  {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");

    req->topDocs().countLimit().allQuery();
    req->facet("f", "price_i").limit(10);

    req->execute(true);

    ASSERT_EQ(1u, req->responses.size());
    const auto* facetResult = req->responses[0]->proto.ops.at("f")->facetResult();
    ASSERT_NE(facetResult, nullptr);
    const auto& bucketIds = std::get<luxir::api::ColInt>(facetResult->bucket_ids->kind);

    // Should have 5 buckets (0, 10, 20, 30, 40)
    ASSERT_EQ(5, (int)bucketIds.v.size());
    ASSERT_EQ(5, (int)facetResult->counts.size());

    // Each bucket should have count of 1
    for (int i = 0; i < 5; i++) {
      EXPECT_EQ(i * 10, bucketIds.v[i]);
      EXPECT_EQ(1, facetResult->counts[i]);
    }
  }

  // Test string faceting
  {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");

    req->topDocs().countLimit().allQuery();
    req->facet("f_str", "color_s").limit(10);

    req->execute(true);

    ASSERT_EQ(1u, req->responses.size());
    const auto* facetResult = req->responses[0]->proto.ops.at("f_str")->facetResult();
    ASSERT_NE(facetResult, nullptr);
    const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);

    // Should have 3 unique colors
    ASSERT_EQ(3, (int)bucketIds.v.size());
    ASSERT_EQ(3, (int)facetResult->counts.size());

    // Check the counts for each color
    // Note: facets are typically sorted by count desc, then by value
    // We expect: red(2), blue(2), green(1)
    boost::unordered_flat_map<std::string, int> expectedCounts = {
      {"red", 2},
      {"blue", 2},
      {"green", 1}
    };

    for (int i = 0; i < (int)bucketIds.v.size(); i++) {
      std::string color = std::string(bucketIds.v[i]);
      EXPECT_TRUE(expectedCounts.count(color) > 0) << "Unexpected color: " << color;
      EXPECT_EQ(expectedCounts[color], facetResult->counts[i]) << "Wrong count for color: " << color;
    }
  }
}

TEST_F(FacetTest, multipleSegments) {
  CollectionHelper helper;
  
  // Add documents and commit multiple times to create multiple segments
  for (int seg = 0; seg < 3; seg++) {
    for (int i = 0; i < 3; i++) {
      helper.index(flatdoc("id", std::to_string(seg * 100 + i), "price_i", seg * 10 + i), UpdateMessage::NO_COMMIT);
    }
    helper.commit();
  }
  
  // Create search request with faceting
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  req->topDocs().countLimit().allQuery();
  req->facet("f", "price_i").limit(20);

  req->execute(true);

  ASSERT_EQ(1u, req->responses.size());
  const auto* facetResult = req->responses[0]->proto.ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr);

  // Should have 9 unique values: 0,1,2,10,11,12,20,21,22
  ASSERT_EQ(9, (int)std::get<luxir::api::ColInt>(facetResult->bucket_ids->kind).v.size());
  ASSERT_EQ(9, (int)facetResult->counts.size());

  // Each value should have count of 1
  for (int i = 0; i < 9; i++) {
    EXPECT_EQ(1, facetResult->counts[i]);
  }
}

// A match-all TopDocs answers from its domain instead of iterating a scorer,
// so the hit count and the facet domain must come out the same at every limit
// - including limit 0, where there is no top-K collection to fall back on -
// and must exclude deleted docs, which live only in the domain.
TEST_F(FacetTest, matchAllCountsFromDomain) {
  CollectionHelper helper;
  std::vector<std::string> colors = {"red", "blue", "green"};
  for (int seg = 0; seg < 3; seg++) {
    for (int i = 0; i < 4; i++) {
      helper.index(flatdoc("id", std::to_string(seg * 100 + i),
                           "color_s", colors[(size_t)(i % 3)]),
                   UpdateMessage::NO_COMMIT);
    }
    helper.commit();
  }
  // 12 indexed as red 6 / blue 3 / green 3; deleting two reds and one blue
  // leaves 9 live docs with a distinct count per color.
  helper.deleteByIds({{"0", "1", "100"}}, UpdateMessage::COMMIT);

  boost::unordered_flat_map<std::string, int64_t> expected = {
    {"red", 4}, {"blue", 2}, {"green", 3}
  };

  for (int64_t limit : {0, 2, 100}) {
    for (bool para : {false, true}) {
      auto req = localReq(luxirNode->getSearchEngine());
      req->collection("main");
      req->topDocs().allQuery().countLimit().limit(limit);
      req->facet("f", "color_s").limit(10);
      req->execute(para);

      const auto* docs = req->responses[0]->proto.ops.at("q")->docList();
      auto why = std::format("limit={} para={}", limit, para);
      ASSERT_EQ(9, docs->found.value_or(-1)) << why;
      ASSERT_EQ(std::min(limit, (int64_t)9), (int64_t)docs->row_count) << why;

      const auto* facetResult = req->responses[0]->proto.ops.at("f")->facetResult();
      const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
      ASSERT_EQ(3u, bucketIds.v.size()) << why;
      for (size_t i = 0; i < bucketIds.v.size(); i++) {
        EXPECT_EQ(expected[std::string(bucketIds.v[i])], facetResult->counts[i])
          << why << " color=" << bucketIds.v[i];
      }
    }
  }
}

TEST_F(FacetTest, flatOrdMapDeltaFrames) {
  CollectionHelper helper;
  for (int seg = 0; seg < 2; seg++) {
    for (int i = seg; i < 300; i += 2) {
      for (int repeat = 0; repeat < 3; repeat++) {
        helper.index(flatdoc("id", std::format("{}-{}", i, repeat),
                             "cat_s", std::format("term{:04}", i)),
                     UpdateMessage::NO_COMMIT);
      }
    }
    helper.commit();
  }

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->topDocs().countLimit().allQuery();
  req->facet("f", "cat_s").limit(-1);
  req->execute(true);

  ASSERT_OK(req);
  const auto& result = rootFacetResult(*req, "f");
  const auto& bucketIds = std::get<api::ColStr>(result.bucket_ids->kind).v;
  ASSERT_EQ(300u, bucketIds.size());
  ASSERT_EQ(300u, result.counts.size());
  for (int i = 0; i < 300; i++) {
    EXPECT_EQ(std::format("term{:04}", i), bucketIds[i]);
    EXPECT_EQ(3, result.counts[i]);
  }
}

TEST_F(FacetTest, fullTextFacetSegmentMissingField) {
  CollectionHelper helper;

  helper.index(flatdoc("id", "a", "body_w", "alpha beta"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "b", "body_w", "alpha"), UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "c", "other_s", "x"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "d", "other_s", "y"), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  req->topDocs().countLimit().allQuery();

  auto& facet = req->facet("f", "body_w");
  facet.limit(-1);
  std::get<luxir::api::FieldFacet>(facet.rawOp().kind).missing = true;

  req->execute(true);

  ASSERT_OK(req);
  ASSERT_TRUE(req->responses[0]->proto.ops.contains("f")) << req->toString();
  const auto* facetResult = req->responses[0]->proto.ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr) << req->toString();
  const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
  ASSERT_EQ(2, (int)bucketIds.v.size());
  ASSERT_EQ(2, (int)facetResult->counts.size());
  EXPECT_EQ("alpha", bucketIds.v[0]);
  EXPECT_EQ(2, facetResult->counts[0]);
  EXPECT_EQ("beta", bucketIds.v[1]);
  EXPECT_EQ(1, facetResult->counts[1]);
  EXPECT_EQ(2, facetResult->missing.value_or(0));
}

TEST_F(FacetTest, fullTextFacetNestedSparseArrayDomain) {
  CollectionHelper helper;

  for (int i = 0; i < 100; i++) {
    std::string id = std::to_string(i);
    if (i == 3) {
      helper.index(flatdoc("id", id, "pick_w", "yes", "body_w", "apple red"), UpdateMessage::NO_COMMIT);
    } else if (i == 17) {
      helper.index(flatdoc("id", id, "pick_w", "yes", "body_w", "red cherry"), UpdateMessage::NO_COMMIT);
    } else if (i == 88) {
      helper.index(flatdoc("id", id, "pick_w", "yes", "body_w", "blue apple"), UpdateMessage::NO_COMMIT);
    } else {
      helper.index(flatdoc("id", id, "body_w", "noise filler"), UpdateMessage::NO_COMMIT);
    }
  }
  helper.commit();

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  auto& topDocs = req->topDocs();
  topDocs.countLimit().matchQuery("pick_w", "yes");

  topDocs.facet("f", "body_w").limit(-1);

  req->execute(true);

  ASSERT_OK(req);
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  ASSERT_EQ(3, docs->found.value_or(0));
  ASSERT_TRUE(docs->ops.contains("f")) << req->toString();
  const auto* facetResult = docs->ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr) << req->toString();
  const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
  ASSERT_EQ(4, (int)bucketIds.v.size());
  ASSERT_EQ(4, (int)facetResult->counts.size());
  EXPECT_EQ("apple", bucketIds.v[0]);
  EXPECT_EQ(2, facetResult->counts[0]);
  EXPECT_EQ("red", bucketIds.v[1]);
  EXPECT_EQ(2, facetResult->counts[1]);
  EXPECT_EQ("blue", bucketIds.v[2]);
  EXPECT_EQ(1, facetResult->counts[2]);
  EXPECT_EQ("cherry", bucketIds.v[3]);
  EXPECT_EQ(1, facetResult->counts[3]);
}

TEST_F(FacetTest, vectorOptimization) {
  CollectionHelper helper;
  
  // Add documents with a small range of values to trigger vector optimization
  for (int i = 0; i < 100; i++) {
    helper.index(flatdoc("id", std::to_string(i), "score_i", i % 20), UpdateMessage::NO_COMMIT);
  }
  helper.commit();
  
  // Create search request with faceting
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  req->topDocs().countLimit().allQuery();
  req->facet("f", "score_i").limit(30);

  req->execute(true);

  ASSERT_EQ(1u, req->responses.size());
  const auto* facetResult = req->responses[0]->proto.ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr);
  const auto& bucketIds = std::get<luxir::api::ColInt>(facetResult->bucket_ids->kind);

  // Should have 20 unique values (0-19)
  ASSERT_EQ(20, (int)bucketIds.v.size());
  ASSERT_EQ(20, (int)facetResult->counts.size());

  // Each value should have count of 5 (100 docs / 20 values)
  for (int i = 0; i < 20; i++) {
    EXPECT_EQ(i, bucketIds.v[i]);
    EXPECT_EQ(5, facetResult->counts[i]);
  }
}

// Both sides of FacetSubOpInlineMode answer the same request identically at a
// finite limit: ALL accumulates every metric during the count pass, SORT_KEY_ONLY
// leaves the non-sort metrics to the post-selection bucket-domain feed.  They
// differ only in cost - which is what the override exists to measure - so this
// pins the results equal so a crossover rule cannot be written on a path that
// quietly answers something else.
TEST_F(FacetTest, subOpInlineModesAgree) {
  CollectionHelper helper;
  // Two segments, and a category whose avg order differs from its count order.
  helper.index(flatdoc("cat_s", "a", "foo_i", 100, "bar_i", 5), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "b", "foo_i", 1, "bar_i", 50), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "c", "foo_i", 50, "bar_i", 7), UpdateMessage::COMMIT);
  helper.index(flatdoc("cat_s", "a", "foo_i", 100, "bar_i", 9), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "a", "foo_i", 100, "bar_i", 1), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "c", "foo_i", 50, "bar_i", 3), UpdateMessage::COMMIT);

  auto run = [&](FacetSubOpInlineMode mode) {
    SearchOverridesGuard guard(forcedFacetSubOpInline);
    forcedFacetSubOpInline = mode;
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->topDocs().countLimit().allQuery();
    auto& facet = req->facet("f", "cat_s");
    facet.limit(2);              // finite, so the two modes really do differ
    facet.avg("avg_foo", "foo_i");   // the sort key: inlined either way
    facet.avg("avg_bar", "bar_i");   // the extra: inline vs bucket domains
    qb::sort(facet, "avg_foo", qb::DESC);
    req->execute(true);
    // EXPECT, not ASSERT: an ASSERT returns void and this lambda has a value.
    std::vector<std::string> buckets;
    std::vector<int64_t> counts;
    std::vector<double> foo, bar;
    EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
    const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
    EXPECT_NE(result, nullptr) << req->toString();
    if (result == nullptr) {
      return std::tuple(buckets, counts, foo, bar);
    }
    for (auto& id : std::get<luxir::api::ColStr>(result->bucket_ids->kind).v) {
      buckets.emplace_back(id);
    }
    for (auto count : result->counts) counts.push_back(count);
    for (const auto& v : metricValues(*result, "avg_foo")) {
      foo.push_back(v.asDouble());
    }
    for (const auto& v : metricValues(*result, "avg_bar")) {
      bar.push_back(v.asDouble());
    }
    return std::tuple(buckets, counts, foo, bar);
  };

  auto all = run(FacetSubOpInlineMode::ALL);
  auto sortKeyOnly = run(FacetSubOpInlineMode::SORT_KEY_ONLY);
  auto automatic = run(FacetSubOpInlineMode::AUTO);
  EXPECT_EQ(all, sortKeyOnly);
  EXPECT_EQ(all, automatic);
  // ... and that it is the right answer: top 2 by avg(foo_i) desc is a(100), c(50).
  const auto& [buckets, counts, foo, bar] = all;
  ASSERT_EQ(2u, buckets.size());
  EXPECT_EQ("a", buckets[0]);
  EXPECT_EQ("c", buckets[1]);
  EXPECT_EQ(3, counts[0]);
  EXPECT_EQ(2, counts[1]);
  EXPECT_EQ(100, foo[0]);
  EXPECT_EQ(50, foo[1]);
  EXPECT_EQ(5, bar[0]);   // (5 + 9 + 1) / 3
  EXPECT_EQ(5, bar[1]);   // (7 + 3) / 2
}

// A low-cardinality facet whose sub-ops are all bare-column metrics folds them
// into its ord pass as keyed batches. It must answer exactly what the
// count-then-bucket-domain route (SORT_KEY_ONLY) and the per-document inline
// route answer: across segments, deletes, missing facet and metric values,
// filtered domains, mincount, selected values, and serial/parallel execution.
TEST_F(FacetTest, fusedColumnMetricsMatchBucketDomains) {
  CollectionHelper helper;
  for (int32_t seg = 0; seg < 3; seg++) {
    std::vector<Doc> docs;
    for (int32_t i = 0; i < 3000; i++) {
      int32_t n = seg * 3000 + i;
      Doc doc = flatdoc("id", std::to_string(n), "dense_i", (int64_t)(n % 97),
                        "flag_s", n % 3 == 0 ? "n" : "y");
      // Interleaved values, except long runs of one value in the last
      // segment (the keyed accumulators' run-length arm).
      int32_t cat = seg < 2 ? n * 7 % 6 : i / 500 % 6;
      if (n % 23 != 0) doc.push_back(NameVal{"cat_s", "c" + std::to_string(cat)});
      if (n % 11 != 0) doc.push_back(NameVal{"size_i", (int64_t)(n * 31 % 1000)});
      if (n % 13 != 0) doc.push_back(NameVal{"price_d", (double)(n % 50)});
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  std::vector<std::string> deleted;
  for (int32_t n = 3000; n < 6000; n += 17) deleted.push_back(std::to_string(n));
  ASSERT_TRUE(helper.deleteByIds(deleted, UpdateMessage::COMMIT).success);

  struct Shape {
    bool filtered;
    int64_t limit;
    int64_t mincount;
    bool selected;
  };
  auto run = [&](const Shape& shape, bool parallel, FacetSubOpInlineMode mode,
                 bool perDoc, size_t* keyedBatches = nullptr) {
    SearchOverridesGuard guard(forcedFacetSubOpInline,
                               disableKeyedInlineBatchesForTests,
                               inlineFacetEntryStatsForTests);
    forcedFacetSubOpInline = mode;
    disableKeyedInlineBatchesForTests = perDoc;
    InlineFacetEntryStats stats;
    inlineFacetEntryStatsForTests = &stats;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& top = req->topDocs("q").limit(0);
    if (shape.filtered) top.matchQuery("flag_s", "y");
    else top.allQuery();
    auto& facet = top.facet("f", "cat_s").limit(shape.limit);
    if (shape.mincount >= 0) facet.mincount(shape.mincount);
    std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
    if (shape.selected) {
      std::array<std::string, 2> values{"c2", "absent"};
      setSelected(facet, values);
    }
    facet.avg("avg_size", "size_i").sum("sum_size", "size_i")
        .min("min_size", "size_i").max("max_size", "size_i")
        .avg("avg_dense", "dense_i").avg("avg_price", "price_d")
        .sum("sum_price", "price_d");
    req->execute(parallel);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::vector<std::byte> encoded;
    EXPECT_TRUE(api::encode(topFacetResult(*req, "q", "f"), encoded));
    if (keyedBatches != nullptr) *keyedBatches = stats.keyedBatches.load();
    return encoded;
  };

  for (bool filtered : {false, true}) {
    for (int64_t limit : {3, 6, -1}) {
      for (int64_t mincount : {-1, 1, 1100}) {  // -1: unset
        for (bool selected : {false, true}) {
          for (bool parallel : {false, true}) {
            Shape shape{filtered, limit, mincount, selected};
            SCOPED_TRACE(std::format("filtered={} limit={} mincount={} "
                                     "selected={} parallel={}", filtered,
                                     limit, mincount, selected, parallel));
            size_t fusedBatches = 0, domainBatches = 0;
            auto fused = run(shape, parallel, FacetSubOpInlineMode::AUTO,
                             false, &fusedBatches);
            auto domains = run(shape, parallel,
                               FacetSubOpInlineMode::SORT_KEY_ONLY, false,
                               &domainBatches);
            EXPECT_EQ(fused, domains);
            EXPECT_EQ(fused, run(shape, parallel, FacetSubOpInlineMode::AUTO,
                                 true));
            EXPECT_GT(fusedBatches, 0u);
            EXPECT_EQ(domainBatches, 0u);
          }
        }
      }
    }
  }

  // mincount=0 fuses too: the inline route pads the zero-count buckets.
  size_t batches = 0;
  auto fused = run({true, 6, 0, false}, true, FacetSubOpInlineMode::AUTO, false, &batches);
  EXPECT_GT(batches, 0u);
  EXPECT_EQ(fused, run({true, 6, 0, false}, true, FacetSubOpInlineMode::SORT_KEY_ONLY, false));
}

// An int facet with few values far apart, most documents under one of them,
// folds the metrics of the returned buckets in one pass, by bucket or, when
// they hold the whole domain, by value. Batches mostly of one value, of
// long runs and of interleaved values must all answer what the bucket-domain
// and per-document routes answer.
TEST_F(FacetTest, fewSpreadIntValuesFuseColumnMetrics) {
  CollectionHelper helper;
  constexpr std::array<int64_t, 6> VALUES{200, 304, 404, 500, -7, 90000};
  for (int32_t seg = 0; seg < 4; seg++) {
    std::vector<Doc> docs;
    // Not a multiple of a batch or a frame.
    for (int32_t i = 0; i < 2900 + seg; i++) {
      int32_t n = seg * 3000 + i;
      size_t value = seg == 0 ? (n % 8 == 3 ? (size_t)(n / 8 % 6) : 0)  // Mostly one.
          : seg == 1 ? (size_t)(i / 500 % 6)                            // Long runs.
          : seg == 2 ? (size_t)(n * 7 % 6)                              // Interleaved.
                     : (n % 5 == 1 ? (size_t)(n / 5 % 6) : 2);          // Mostly another.
      Doc doc = flatdoc("id", std::to_string(n), "code_i", VALUES[value],
                        "near_i", (int64_t)value * 61 + 200, "flag_s", n % 3 == 0 ? "n" : "y",
                        "size_i", (int64_t)(n * 31 % 1000 - 300) * 1000000000000LL);
      if (n % 11 != 0) doc.push_back(NameVal{"some_i", (int64_t)(n % 97)});
      if (seg != 3 || n % 19 != 0) doc.push_back(NameVal{"gap_i", VALUES[value] * 1000003});
      doc.push_back(NameVal{"price_d", (double)(n % 50)});
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  auto run = [&](std::string_view field, bool filtered, int64_t limit, bool parallel,
                 FacetSubOpInlineMode mode, bool perDoc, size_t* keyedBatches = nullptr) {
    SearchOverridesGuard guard(forcedFacetSubOpInline, disableKeyedInlineBatchesForTests,
                               inlineFacetEntryStatsForTests);
    forcedFacetSubOpInline = mode;
    disableKeyedInlineBatchesForTests = perDoc;
    InlineFacetEntryStats stats;
    inlineFacetEntryStatsForTests = &stats;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& top = req->topDocs("q").limit(0);
    if (filtered) top.matchQuery("flag_s", "y");
    else top.allQuery();
    auto& facet = top.facet("f", field).limit(limit);
    std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
    facet.avg("avg_size", "size_i").sum("sum_size", "size_i")
        .min("min_size", "size_i").max("max_size", "size_i")
        .avg("avg_some", "some_i").sum("sum_some", "some_i").avg("avg_price", "price_d");
    req->execute(parallel);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::vector<std::byte> encoded;
    EXPECT_TRUE(api::encode(topFacetResult(*req, "q", "f"), encoded));
    if (keyedBatches != nullptr) *keyedBatches = stats.keyedBatches.load();
    return encoded;
  };

  auto check = [&] {
    for (std::string_view field : {"code_i", "near_i", "gap_i"}) {
      for (bool filtered : {false, true}) {
        for (int64_t limit : {1, 3, 20}) {
          for (bool parallel : {false, true}) {
            SCOPED_TRACE(std::format("field={} filtered={} limit={} parallel={}", field, filtered, limit, parallel));
            size_t batches = 0;
            auto fused = run(field, filtered, limit, parallel, FacetSubOpInlineMode::AUTO, false, &batches);
            EXPECT_GT(batches, 0u);
            EXPECT_EQ(fused, run(field, filtered, limit, parallel, FacetSubOpInlineMode::ALL, false));
            EXPECT_EQ(fused, run(field, filtered, limit, parallel, FacetSubOpInlineMode::ALL, true));
            EXPECT_EQ(fused, run(field, filtered, limit, parallel, FacetSubOpInlineMode::SORT_KEY_ONLY, false));
          }
        }
      }
    }
  };
  check();
  std::vector<std::string> deleted;
  for (int32_t n = 0; n < 6000; n += 17) deleted.push_back(std::to_string(n));
  ASSERT_TRUE(helper.deleteByIds(deleted, UpdateMessage::COMMIT).success);
  check();
}

// One table per segment that would not fit the request's memory leaves the
// metrics to the bucket domains, with the same answer.
TEST_F(FacetTest, foldedColumnMetricsRespectRequestMemory) {
  CollectionHelper helper;
  for (int32_t seg = 0; seg < 4; seg++) {
    std::vector<Doc> docs;
    for (int32_t i = 0; i < 600; i++) docs.push_back(flatdoc("code_i", (int64_t)(i % 40) * 1000003, "size_i", (int64_t)i));
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes, inlineFacetEntryStatsForTests);
  std::vector<std::byte> want;
  bool folded = false, fellBack = false;
  for (size_t limit = 1 << 22; limit >= 256; limit /= 2) {
    SCOPED_TRACE(limit);
    forcedRequestMemoryMaxBytes = limit;
    InlineFacetEntryStats stats;
    inlineFacetEntryStatsForTests = &stats;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").allQuery().limit(0).facet("f", "code_i").limit(30)
        .sum("total", "size_i").avg("mean", "size_i");
    req->execute(false);
    if (!req->ok()) {
      EXPECT_NE(std::string::npos, req->errorMsg().find("request memory breaker")) << req->errorMsg();
      continue;
    }
    std::vector<std::byte> encoded;
    EXPECT_TRUE(api::encode(topFacetResult(*req, "q", "f"), encoded));
    if (want.empty()) want = encoded;
    EXPECT_EQ(want, encoded);
    (stats.keyedBatches.load() != 0 ? folded : fellBack) = true;
  }
  EXPECT_TRUE(folded);
  EXPECT_TRUE(fellBack);
}

// Another operation that fails cancels the segments not folded yet: the facet
// has no result to give, and the request answers with the failure.
TEST_F(FacetTest, canceledFoldOfColumnMetricsEndsWithTheFailure) {
  CollectionHelper helper;
  for (int32_t seg = 0; seg < 4; seg++) {
    std::vector<Doc> docs;
    for (int32_t i = 0; i < 100; i++) docs.push_back(flatdoc("code_i", (int64_t)(i % 5) * 1000003, "size_i", (int64_t)i));
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  for (const char* name : {"a", "b"}) req->facet(name, "code_i").sum("total", "size_i");
  // The caller waits in one facet while the only worker counts and folds the other.
  oneapi::tbb::global_control width(oneapi::tbb::global_control::max_allowed_parallelism, 2);
  auto caller = std::this_thread::get_id();
  std::latch folding{1};
  std::atomic<int> segments{0};
  std::atomic<bool> canceled{false};
  Signal::listen("searchRootChildStart", [&](void*, void*, void*) -> void* {
    if (std::this_thread::get_id() != caller) return nullptr;
    // Made ahead: taking its stack trace is slow.
    RequestError error("sibling failure", "invalid_request");
    folding.wait();
    throw error;
  });
  Signal::listen("facetFoldSegment", [&](void*, void*, void*) -> void* {
    if (segments.fetch_add(1) == 0) {
      folding.count_down();
      auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (!canceled && std::chrono::steady_clock::now() < until) {
        canceled = oneapi::tbb::is_current_task_group_canceling();
        std::this_thread::yield();
      }
    }
    return nullptr;
  });
  helper.getSearchEngine().dispatch(*req.get(), -1, SearchEngine::Receiver::MAY_EXECUTE);
  Signal::unlisten("facetFoldSegment");
  Signal::unlisten("searchRootChildStart");
  EXPECT_TRUE(canceled);
  EXPECT_FALSE(req->ok());
  EXPECT_EQ("sibling failure", req->errorMsg());
  EXPECT_LT(segments.load(), 4);
}

// Finite full-bucket coverage is only a candidate for AUTO: a 10K matching
// domain leaves the extra metrics on the feed, while the 48K threshold promotes
// them. Forced modes remain authoritative on both sides of the crossover.
TEST_F(FacetTest, subOpInlineAutoUsesDomainCrossover) {
  CollectionHelper helper;
  constexpr int32_t DOCS_PER_SEGMENT = 24 * 1024;
  constexpr int32_t TINY_DOCS_PER_SEGMENT = 5 * 1024;
  for (int32_t segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    docs.reserve(DOCS_PER_SEGMENT);
    for (int32_t i = 0; i < DOCS_PER_SEGMENT; i++) {
      int32_t bucket = i % 10;
      docs.push_back(flatdoc(
          "cat_s", "c" + std::to_string(bucket),
          "tiny_s", i < TINY_DOCS_PER_SEGMENT ? "yes" : "no",
          "foo_i", (int64_t)(bucket * 10 + i % 3),
          "bar_i", (int64_t)(i % 100),
          "baz_i", (int64_t)1));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  auto feedDetails = [&](bool tinyDomain, FacetSubOpInlineMode mode) {
    SearchOverridesGuard guard(forcedFacetSubOpInline);
    forcedFacetSubOpInline = mode;
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main").profile();
    auto configure = [](auto& facet) {
      facet.limit(10);
      facet.avg("avg_foo", "foo_i");
      facet.avg("avg_bar", "bar_i");
      facet.sum("sum_baz", "baz_i");
      qb::sort(facet, "avg_foo", qb::DESC);
    };
    if (tinyDomain) {
      auto& top = req->topDocs("q");
      top.countLimit().matchQuery("tiny_s", "yes");
      configure(top.facet("f", "cat_s"));
    } else {
      configure(req->facet("f", "cat_s"));
    }
    req->execute(true);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::string details;
    const auto& profile = req->responses[0]->proto.profile;
    EXPECT_TRUE(profile.has_value()) << req->toString();
    if (profile) {
      for (const auto& op : profile->ops) {
        for (const auto& piece : op.pieces) {
          for (const auto& detail : piece.details) {
            details += std::string(detail) + ";";
          }
        }
      }
    }
    return details;
  };

  EXPECT_NE(feedDetails(true, FacetSubOpInlineMode::AUTO)
                .find("result-feed="), std::string::npos);
  EXPECT_EQ(feedDetails(false, FacetSubOpInlineMode::AUTO)
                .find("result-feed="), std::string::npos);
  EXPECT_EQ(feedDetails(true, FacetSubOpInlineMode::ALL)
                .find("result-feed="), std::string::npos);
  EXPECT_NE(feedDetails(false, FacetSubOpInlineMode::SORT_KEY_ONLY)
                .find("result-feed="), std::string::npos);
}

// A finite limit selects into a bounded heap instead of ordering every bucket,
// so the two are pinned equal: every finite limit must return exactly the
// prefix that ordering all of them and truncating would have. Metric ties are
// deliberate - they are what makes the ord tie-break decide, and a selection
// that disagreed with the comparator would show up here first.
TEST_F(FacetTest, boundedSelectionMatchesOrderingEveryBucket) {
  CollectionHelper helper;
  helper.clear();
  // Six categories, three distinct avg(foo_i) values, so two-way ties at every
  // level. Two segments, so the merge runs before selection.
  for (int i = 0; i < 24; i++) {
    helper.index(flatdoc("cat_s", "c" + std::to_string(i % 6),
                         "foo_i", (int64_t)((i % 6) / 2 * 10)),
                 i == 11 || i == 23 ? UpdateMessage::COMMIT
                                    : UpdateMessage::NO_COMMIT);
  }

  auto run = [&](int64_t limit) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->topDocs().countLimit().allQuery();
    auto& facet = req->facet("f", "cat_s");
    facet.limit(limit);
    facet.avg("avg_foo", "foo_i");
    qb::sort(facet, "avg_foo", qb::DESC);
    req->execute(true);
    EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
    std::vector<std::pair<std::string, double>> buckets;
    const auto* result = req->responses[0]->proto.ops.at("f")->facetResult();
    EXPECT_NE(result, nullptr) << req->toString();
    if (result == nullptr) return buckets;
    const auto& ids = std::get<luxir::api::ColStr>(result->bucket_ids->kind).v;
    auto avg = metricValues(*result, "avg_foo");
    EXPECT_EQ(ids.size(), avg.size());
    for (size_t i = 0; i < ids.size(); i++) {
      buckets.emplace_back(ids[i], avg[i].asDouble());
    }
    return buckets;
  };

  auto all = run(-1);
  ASSERT_EQ(6u, all.size());
  EXPECT_EQ(20, all[0].second);  // ordered by avg desc, ties by ord asc
  EXPECT_EQ(0, all[5].second);
  for (int64_t limit = 0; limit <= 7; limit++) {
    auto got = run(limit);
    size_t want = std::min((size_t)limit, all.size());
    ASSERT_EQ(want, got.size()) << "limit=" << limit;
    for (size_t i = 0; i < want; i++) {
      EXPECT_EQ(all[i], got[i]) << "limit=" << limit << " bucket " << i;
    }
  }
}

// The two bucket-domain constructions answer identically.  POSTINGS seeks each
// returned bucket's term and intersects its postings; COLUMN_REPLAY makes one
// pass over the ord column and appends each domain document to its bucket.
// They differ only in cost, so this pins them equal across segment seams,
// multi-values, deleted documents, an absent-field segment and both domain
// shapes - a cost rule cannot be written on a path that answers differently.
static void checkBucketDomainSources(bool forced) {
  CollectionHelper helper;
  helper.clear();
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "a", "cat_s", "middle", "tags_ss", vecs("x", "y"),
              "foo_i", 10, "sel_s", "yes"),
      flatdoc("id", "deleted", "cat_s", "deleted-value",
              "tags_ss", vecs("x", "z"), "foo_i", 99, "sel_s", "yes"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(std::array{
      // Segment 1 shifts local ords in the global dictionary.
      flatdoc("id", "b", "cat_s", "alpha", "tags_ss", vecs("y", "z"),
              "foo_i", 20, "sel_s", "yes"),
      // No foo_i: the metric must skip the document, not read it as zero.
      flatdoc("id", "c", "cat_s", "zulu", "tags_ss", vecs("y"), "sel_s", "no"),
  }, UpdateMessage::COMMIT).success);
  // Segment 2 omits both faceted fields.
  ASSERT_TRUE(helper.index(flatdoc("id", "absent", "foo_i", 7, "sel_s", "yes"),
                           UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("deleted", UpdateMessage::COMMIT).success);
  ASSERT_EQ(3u, helper.durableSegmentCount());

  SearchOverridesGuard guard(forcedFacetBucketDomainSource,
      forcedFacetBucketBlockBuckets, forcedFacetBucketDomainByteBudget,
      forcedFacetFeedStrategy, forcedFacetSubOpInline);
  if (forced) {
    forcedFacetFeedStrategy = FacetFeedStrategy::BUCKET_DOMAINS;
    forcedFacetSubOpInline = FacetSubOpInlineMode::SORT_KEY_ONLY;
  }
  // A finite limit with no sort key keeps the metrics on the post-selection
  // feed, which is the stage under test.
  auto addFacets = [](auto& cursor) {
    for (std::string_view field : {"cat_s", "tags_ss"}) {
      auto& facet = cursor.facet(field, field).limit(10).mincount(1);
      facet.avg("avg_foo", "foo_i");
      facet.max("max_foo", "foo_i");
    }
  };
  auto run = [&](FacetBucketDomainSource source, int domainKind) {
    forcedFacetBucketDomainSource = source;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    if (domainKind == 0) {
      addFacets(*req);
    } else {
      auto& top = req->topDocs("q");
      top.countLimit().matchQuery(
          "sel_s", domainKind == 1 ? "yes" : "does-not-exist");
      addFacets(top);
    }
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::vector<std::vector<std::byte>> encoded;
    for (std::string_view field : {"cat_s", "tags_ss"}) {
      const api::FacetResult* result;
      if (domainKind == 0) {
        result = req->responses[0]->proto.ops.at(field)->facetResult();
      } else {
        const auto* docs = req->docList("q");
        EXPECT_NE(nullptr, docs);
        result = docs == nullptr ? nullptr : docs->ops.at(field)->facetResult();
      }
      EXPECT_NE(nullptr, result);
      encoded.emplace_back();
      if (result != nullptr) {
        EXPECT_TRUE(api::encode(*result, encoded.back()));
      }
    }
    return encoded;
  };

  for (int domainKind : {0, 1, 2}) {
    auto expected = run(FacetBucketDomainSource::POSTINGS, domainKind);
    EXPECT_EQ(expected, run(FacetBucketDomainSource::ORD_COLUMN, domainKind))
        << "domainKind=" << domainKind;
    EXPECT_EQ(expected, run(FacetBucketDomainSource::AUTO, domainKind))
        << "domainKind=" << domainKind;
    if (forced) for (bool chunks : {false, true}) {
      // Separate blocks, then several single-bucket chunks within one block.
      forcedFacetBucketBlockBuckets = chunks ? 10 : 1;
      forcedFacetBucketDomainByteBudget = chunks ? 1 : 0;
      EXPECT_EQ(expected, run(FacetBucketDomainSource::ORD_COLUMN, domainKind))
          << "domainKind=" << domainKind << " chunks=" << chunks;
    }
  }
}

TEST_F(FacetTest, bucketDomainSourcesAgree) {
  checkBucketDomainSources(false);
}

TEST_F(FacetTest, bucketDomainSourcesForcedBlocksAgree) {
  checkBucketDomainSources(true);
}

// AUTO chooses the construction on coverage against selectivity, not on either
// alone.  A narrow facet over a filtered domain returns buckets holding the
// whole domain, so postings would read every posting of every returned term -
// far more than the domain - and replay wins.  A wide facet over the unfiltered
// index returns a sliver, so postings reads only that sliver and replay would
// have to walk the whole column.
TEST_F(FacetTest, bucketDomainAutoFollowsCoverage) {
  CollectionHelper helper;
  helper.clear();
  std::vector<Doc> docs;
  for (int i = 0; i < 2000; i++) {
    docs.push_back(flatdoc("id", std::to_string(i),
                           "cat_s", "c" + std::to_string(i % 4),
                           "wide_s", "w" + std::to_string(i),
                           "foo_i", (int64_t)i,
                           "sel_s", i % 20 == 0 ? "yes" : "no"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  auto sourceDetails = [&](std::string_view field, bool filtered) {
    // The narrow facet's bare-column metric would otherwise fold into its
    // ord pass and never build bucket domains.
    SearchOverridesGuard guard(forcedFacetSubOpInline);
    forcedFacetSubOpInline = FacetSubOpInlineMode::SORT_KEY_ONLY;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").profile();
    auto addFacet = [&](auto& cursor) {
      cursor.facet("f", field).limit(5).avg("avg_foo", "foo_i");
    };
    if (filtered) {
      auto& top = req->topDocs("q");
      top.countLimit().matchQuery("sel_s", "yes");
      addFacet(top);
    } else {
      addFacet(*req);
    }
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::string details;
    const auto& profile = req->responses[0]->proto.profile;
    EXPECT_TRUE(profile.has_value()) << req->toString();
    if (profile) {
      for (const auto& op : profile->ops) {
        for (const auto& piece : op.pieces) {
          for (const auto& detail : piece.details) {
            details += std::string(detail) + ";";
          }
        }
      }
    }
    return details;
  };

  // 4 buckets over a 1/20 filter: the five returned buckets hold the whole
  // domain, and their terms hold twenty times it.
  EXPECT_NE(sourceDetails("cat_s", true).find(
                "bucket-domain-source=ord-column"),
            std::string::npos);
  // 2000 buckets over every document: five of them hold five documents.
  EXPECT_NE(sourceDetails("wide_s", false).find(
                "bucket-domain-source=postings"),
            std::string::npos);
}

// Facet sorted by an inline sub-op (avg) with a finite limit.  This exercises
// FacetReq::init()'s "!sorts.empty()" branch, which moves the sort-field sub-op
// into inlineSubOps.  The existing SearchEngineTest coverage uses limit==-1,
// which inlines via a different branch and so masks regressions in this one.
TEST_F(FacetTest, sortBySubOp) {
  CollectionHelper helper;
  // 2 segments.  Per-category foo_i avg differs from per-category count so that
  // an avg-ascending sort produces a different bucket order than count-desc.
  //   a: count 3, avg 100
  //   b: count 1, avg 1
  //   c: count 2, avg 50
  helper.index(flatdoc("cat_s", "a", "foo_i", 100), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "b", "foo_i", 1), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "c", "foo_i", 50), UpdateMessage::COMMIT);
  helper.index(flatdoc("cat_s", "a", "foo_i", 100), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "a", "foo_i", 100), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "c", "foo_i", 50), UpdateMessage::COMMIT);

  // Builds a facet on cat_s with an inline avg(foo_i) sub-op, sorted by that
  // sub-op, and returns the request handle (kept alive by the caller).
  auto runFacet = [&](int64_t limit, qb::SortDir dir) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");

    req->topDocs().countLimit().allQuery();

    auto& facet = req->facet("f", "cat_s");
    facet.limit(limit);
    facet.avg("avgsub", "foo_i");
    qb::sort(facet, "avgsub", dir);

    req->execute(true);
    return req;
  };

  // Ascending avg, all buckets.  Order is b(1), c(50), a(100) -- which differs
  // from count-desc (a, c, b), so this confirms we sorted by the sub-op.
  {
    auto req = runFacet(10, qb::ASC);
    const auto* facet = req->responses[0]->proto.ops.at("f")->facetResult();
    ASSERT_NE(facet, nullptr);
    const auto& bucketIds = std::get<luxir::api::ColStr>(facet->bucket_ids->kind);
    ASSERT_EQ(3, (int)bucketIds.v.size());
    EXPECT_EQ("b", bucketIds.v[0]);
    EXPECT_EQ("c", bucketIds.v[1]);
    EXPECT_EQ("a", bucketIds.v[2]);
    EXPECT_EQ(1, facet->counts[0]);
    EXPECT_EQ(2, facet->counts[1]);
    EXPECT_EQ(3, facet->counts[2]);
    auto avg = metricValues(*facet, "avgsub");
    ASSERT_EQ(3, (int)avg.size());
    EXPECT_EQ(1, avg[0].asDouble());
    EXPECT_EQ(50, avg[1].asDouble());
    EXPECT_EQ(100, avg[2].asDouble());
  }

  // Descending avg with a finite limit smaller than the bucket count: keep the
  // top 2 by avg -> a(100), c(50).
  {
    auto req = runFacet(2, qb::DESC);
    const auto* facet = req->responses[0]->proto.ops.at("f")->facetResult();
    ASSERT_NE(facet, nullptr);
    const auto& bucketIds = std::get<luxir::api::ColStr>(facet->bucket_ids->kind);
    ASSERT_EQ(2, (int)bucketIds.v.size());
    EXPECT_EQ("a", bucketIds.v[0]);
    EXPECT_EQ("c", bucketIds.v[1]);
    auto avg = metricValues(*facet, "avgsub");
    ASSERT_EQ(2, (int)avg.size());
    EXPECT_EQ(100, avg[0].asDouble());
    EXPECT_EQ(50, avg[1].asDouble());
  }
}

// min/max sub-ops on a string facet across 2 segments, including a bucket
// whose docs carry no value for the metric field (reports null). Runs both the
// deferred per-bucket path (finite limit, no sort) and the inline path
// (limit -1); results must agree.
TEST_F(FacetTest, minMaxSubOps) {
  CollectionHelper helper;
  helper.clear();
  // 2 segments; bucket 'a' spans both so min/max must merge across segments.
  //   a: {10, 30, -5} -> min -5, max 30
  //   b: {7, 7}       -> min 7, max 7
  //   c: {42}         -> min 42, max 42 (second segment only)
  //   d: no foo_i     -> null
  helper.index(flatdoc("cat_s", "a", "foo_i", 10), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "a", "foo_i", 30), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "b", "foo_i", 7), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "d", "other_i", 1), UpdateMessage::COMMIT);
  helper.index(flatdoc("cat_s", "a", "foo_i", -5), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "b", "foo_i", 7), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "c", "foo_i", 42), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "d", "other_i", 1), UpdateMessage::COMMIT);

  // Default count-desc sort with bucket-id tiebreak: a(3), b(2), d(2), c(1).
  for (int64_t limit : {10, -1}) {  // 10 = deferred sub-op path, -1 = inline path
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->topDocs().countLimit().allQuery();
    auto& facet = req->facet("f", "cat_s");
    facet.limit(limit);
    facet.min("mn", "foo_i");
    facet.max("mx", "foo_i");
    req->execute(true);

    ASSERT_EQ(1u, req->responses.size()) << req->toString();
    const auto* facetResult = req->responses[0]->proto.ops.at("f")->facetResult();
    ASSERT_NE(facetResult, nullptr);
    const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
    ASSERT_EQ(4, (int)bucketIds.v.size()) << "limit=" << limit;
    EXPECT_EQ("a", bucketIds.v[0]);
    EXPECT_EQ("b", bucketIds.v[1]);
    EXPECT_EQ("d", bucketIds.v[2]);
    EXPECT_EQ("c", bucketIds.v[3]);
    auto mn = metricValues(*facetResult, "mn");
    auto mx = metricValues(*facetResult, "mx");
    ASSERT_EQ(4, (int)mn.size()) << "limit=" << limit;
    ASSERT_EQ(4, (int)mx.size()) << "limit=" << limit;
    EXPECT_EQ(-5, mn[0].asInt());
    EXPECT_EQ(30, mx[0].asInt());
    EXPECT_EQ(7, mn[1].asInt());
    EXPECT_EQ(7, mx[1].asInt());
    EXPECT_TRUE(mn[2].isNull()) << "limit=" << limit;
    EXPECT_TRUE(mx[2].isNull()) << "limit=" << limit;
    EXPECT_EQ(42, mn[3].asInt());
    EXPECT_EQ(42, mx[3].asInt());
  }
}

// Facet sorted by a min sub-op, with a bucket that has no values for the metric
// field: empty buckets sort after every non-empty bucket in both directions.
TEST_F(FacetTest, sortByMinSubOpWithEmptyBucket) {
  CollectionHelper helper;
  helper.clear();
  //   a: min 100 (count 2)
  //   b: min 1   (count 1)
  //   c: min 50  (count 2)
  //   d: no foo_i (count 2) -> empty
  helper.index(flatdoc("cat_s", "a", "foo_i", 100), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "b", "foo_i", 1), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "c", "foo_i", 75), UpdateMessage::COMMIT);
  helper.index(flatdoc("cat_s", "a", "foo_i", 200), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "c", "foo_i", 50), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "d", "other_i", 1), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "d", "other_i", 1), UpdateMessage::COMMIT);

  auto runFacet = [&](int64_t limit, qb::SortDir dir) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->topDocs().countLimit().allQuery();
    auto& facet = req->facet("f", "cat_s");
    facet.limit(limit);
    facet.min("mn", "foo_i");
    qb::sort(facet, "mn", dir);
    req->execute(true);
    return req;
  };

  // Ascending: b(1), c(50), a(100), then the empty bucket.
  {
    auto req = runFacet(10, qb::ASC);
    const auto* facet = req->responses[0]->proto.ops.at("f")->facetResult();
    ASSERT_NE(facet, nullptr);
    const auto& bucketIds = std::get<luxir::api::ColStr>(facet->bucket_ids->kind);
    ASSERT_EQ(4, (int)bucketIds.v.size());
    EXPECT_EQ("b", bucketIds.v[0]);
    EXPECT_EQ("c", bucketIds.v[1]);
    EXPECT_EQ("a", bucketIds.v[2]);
    EXPECT_EQ("d", bucketIds.v[3]);
    auto mn = metricValues(*facet, "mn");
    ASSERT_EQ(4, (int)mn.size());
    EXPECT_EQ(1, mn[0].asInt());
    EXPECT_EQ(50, mn[1].asInt());
    EXPECT_EQ(100, mn[2].asInt());
    EXPECT_TRUE(mn[3].isNull());
  }

  // Descending with a limit that cuts the (last-sorted) empty bucket off.
  {
    auto req = runFacet(3, qb::DESC);
    const auto* facet = req->responses[0]->proto.ops.at("f")->facetResult();
    ASSERT_NE(facet, nullptr);
    const auto& bucketIds = std::get<luxir::api::ColStr>(facet->bucket_ids->kind);
    ASSERT_EQ(3, (int)bucketIds.v.size());
    EXPECT_EQ("a", bucketIds.v[0]);
    EXPECT_EQ("c", bucketIds.v[1]);
    EXPECT_EQ("b", bucketIds.v[2]);
    auto mn = metricValues(*facet, "mn");
    ASSERT_EQ(3, (int)mn.size());
    EXPECT_EQ(100, mn[0].asInt());
    EXPECT_EQ(50, mn[1].asInt());
    EXPECT_EQ(1, mn[2].asInt());
  }
}

TEST_F(FacetTest, limitMinusOneInlinesMultipleAvgSubOps) {
  CollectionHelper helper;

  const int totalDocs = 6000;
  auto categoryName = [](int i) {
    return "cat" + std::to_string(100000 + i);
  };

  std::vector<Doc> firstSegment;
  std::vector<Doc> secondSegment;
  firstSegment.reserve(totalDocs / 2);
  secondSegment.reserve(totalDocs / 2);
  for (int i = 0; i < totalDocs; i++) {
    auto doc = flatdoc("cat_s", categoryName(i),
                       "score_i", (int64_t)i,
                       "bonus_i", (int64_t)(totalDocs - i));
    if (i < totalDocs / 2) {
      firstSegment.push_back(std::move(doc));
    } else {
      secondSegment.push_back(std::move(doc));
    }
  }
  helper.indexAll(firstSegment, UpdateMessage::COMMIT);
  helper.indexAll(secondSegment, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  req->topDocs().countLimit().allQuery();

  auto& facet = req->facet("f", "cat_s");
  facet.limit(-1);
  facet.avg("avg_score", "score_i");
  facet.avg("avg_bonus", "bonus_i");

  req->execute(true);

  ASSERT_OK(req);
  const auto* facetResult = req->responses[0]->proto.ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr) << req->toString();
  const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
  ASSERT_EQ(totalDocs, (int)bucketIds.v.size());
  ASSERT_EQ(totalDocs, (int)facetResult->counts.size());
  auto avgScoreResult = metricValues(*facetResult, "avg_score");
  auto avgBonusResult = metricValues(*facetResult, "avg_bonus");
  ASSERT_EQ(totalDocs, (int)avgScoreResult.size());
  ASSERT_EQ(totalDocs, (int)avgBonusResult.size());

  std::vector<int> checkIndexes = {0, 10, 11, 2999, 3000, totalDocs - 1};
  for (int idx : checkIndexes) {
    EXPECT_EQ(categoryName(idx), bucketIds.v[idx]);
    EXPECT_EQ(1, facetResult->counts[idx]);
    EXPECT_DOUBLE_EQ((double)idx, avgScoreResult[idx].asDouble());
    EXPECT_DOUBLE_EQ((double)(totalDocs - idx),
                     avgBonusResult[idx].asDouble());
  }
}

TEST_F(FacetTest, sumInlineSortsAndAccumulatesIntegersExactly) {
  CollectionHelper helper;
  helper.clear();
  constexpr int64_t twoTo53 = int64_t{1} << 53;
  helper.index(flatdoc("cat_s", "a", "amount_is", vec_i(twoTo53, twoTo53 + 1),
                       "id", "a1"),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "b", "amount_is", vec_i(2, 20), "id", "b1"),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "c", "id", "c1"), UpdateMessage::COMMIT);
  helper.index(flatdoc("cat_s", "a", "amount_is", vec_i(-twoTo53 + 1, 7),
                       "id", "a2"),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "b", "amount_is", vec_i(3, 30), "id", "b2"),
               UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& facet = req->facet("categories", "cat_s").limit(-1);
  facet.expr("total", "sum(min(amount_is))");
  qb::sort(facet, "total", qb::DESC);

  req->execute();

  ASSERT_OK(req);
  const auto* result = req->responses[0]->proto.ops.at("categories")->facetResult();
  ASSERT_NE(result, nullptr);
  const auto& ids = std::get<luxir::api::ColStr>(result->bucket_ids->kind).v;
  auto totals = metricValues(*result, "total");
  ASSERT_EQ(3u, ids.size());
  ASSERT_EQ(ids.size(), totals.size());
  EXPECT_EQ("b", ids[0]);
  EXPECT_EQ(5, totals[0].asInt());
  EXPECT_EQ("a", ids[1]);
  EXPECT_EQ(1, totals[1].asInt());
  EXPECT_EQ("c", ids[2]);
  EXPECT_TRUE(totals[2].isNull());
}

// Range facet sub-ops: each returned bucket's domain feeds the child ops
// post-selection (ranges have no inline counting pass).
TEST_F(FacetTest, rangeFacetSubOps) {
  CollectionHelper helper;
  // Two segments; keep_s carves the domain. val_i buckets: [0,10) [10,20) [20,30).
  helper.index(flatdoc("keep_s", "y", "val_i", 5, "score_i", 10), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("keep_s", "y", "val_i", 15, "score_i", 30), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("keep_s", "n", "val_i", 16, "score_i", 999), UpdateMessage::COMMIT);
  helper.index(flatdoc("keep_s", "y", "val_i", 7, "score_i", 20), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("keep_s", "y", "val_i", 25, "score_i", 50), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& topDocs = req->topDocs("q").countLimit().matchQuery("keep_s", "y");
  topDocs.rangeFacet("f", "val_i").range(0, 30, 10)
      .avg("avg_score", "score_i").sum("sum_score", "score_i");
  req->execute(true);
  ASSERT_OK(req);

  const auto* docs = req->docList("q");
  ASSERT_NE(nullptr, docs);
  const auto* result = docs->ops.at("f")->facetResult();
  ASSERT_NE(nullptr, result);
  const std::array bounds = {
    std::pair<int64_t, int64_t>{0, 10},
    std::pair<int64_t, int64_t>{10, 20},
    std::pair<int64_t, int64_t>{20, 30}
  };
  const std::array<int64_t, 3> counts = {2, 1, 1};
  expectRangeResult(*result, bounds, counts, -1);
  auto avg = metricValues(*result, "avg_score");
  ASSERT_EQ(3u, avg.size());
  EXPECT_EQ(15, avg[0].asDouble());  // (10+20)/2; keep=n is outside the domain
  EXPECT_EQ(30, avg[1].asDouble());
  EXPECT_EQ(50, avg[2].asDouble());
  auto sum = metricValues(*result, "sum_score");
  ASSERT_EQ(3u, sum.size());
  EXPECT_EQ(30, sum[0].asInt());
  EXPECT_EQ(30, sum[1].asInt());
  EXPECT_EQ(50, sum[2].asInt());
}

// Multi-valued bucket field: a doc with several values in one bucket joins
// that bucket's domain once, and a doc can join several buckets. mincount
// drops a bucket; sub-op arrays align with the buckets actually returned.
TEST_F(FacetTest, rangeFacetSubOpsMultiValueAndMincount) {
  CollectionHelper helper;
  helper.clear();
  const std::array fields = {RangeSchemaField{"vals_is", false, true}};
  setRangeFacetSchema(helper, fields);
  helper.indexAll(std::array{
    flatdoc("vals_is", vec_i(1, 2), "score_i", 10),
    flatdoc("vals_is", vec_i(25), "score_i", 50),
    flatdoc("vals_is", vec_i(3, 25), "score_i", 7),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->topDocs().countLimit().allQuery();
  req->rangeFacet("f", "vals_is").range(0, 30, 10).mincount(1)
      .sum("sum_score", "score_i");
  req->execute(true);
  ASSERT_OK(req);

  const auto& result = rootFacetResult(*req, "f");
  // Counts are documents; [10,20) is empty and mincount(1) drops it.
  const std::array bounds = {
    std::pair<int64_t, int64_t>{0, 10},
    std::pair<int64_t, int64_t>{20, 30}
  };
  const std::array<int64_t, 2> counts = {2, 2};
  expectRangeResult(result, bounds, counts, -1);
  // Sums are per-document: doc1 contributes 10 once to [0,10) despite two
  // in-bucket values, and doc3 contributes 7 to both returned buckets.
  auto sum = metricValues(result, "sum_score");
  ASSERT_EQ(2u, sum.size());
  EXPECT_EQ(17, sum[0].asInt());  // 10 + 7
  EXPECT_EQ(57, sum[1].asInt());  // 50 + 7
}

// A range facet as a bucket child of a string facet: its FacetResult lands in
// the slot of the parent-allocated ArrVal, one per parent bucket.
TEST_F(FacetTest, rangeFacetNestedUnderStringFacet) {
  CollectionHelper helper;
  helper.index(flatdoc("cat_s", "a", "val_i", 5), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "a", "val_i", 15), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "b", "val_i", 5), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->topDocs().countLimit().allQuery();
  req->facet("f", "cat_s").rangeFacet("r", "val_i").range(0, 20, 10);
  req->execute(true);
  ASSERT_OK(req);

  const auto& result = rootFacetResult(*req, "f");
  const auto& ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
  ASSERT_EQ(2u, ids.size());
  EXPECT_EQ("a", ids[0]);
  EXPECT_EQ("b", ids[1]);
  const auto& arr = std::get<api::ArrVal>(result.ops.at("r")->kind).v;
  ASSERT_EQ(2u, arr.size());
  const std::array bounds = {
    std::pair<int64_t, int64_t>{0, 10},
    std::pair<int64_t, int64_t>{10, 20}
  };
  ASSERT_NE(nullptr, arr[0].facetResult());
  expectRangeResult(*arr[0].facetResult(), bounds, std::array<int64_t, 2>{1, 1}, -1);
  ASSERT_NE(nullptr, arr[1].facetResult());
  expectRangeResult(*arr[1].facetResult(), bounds, std::array<int64_t, 2>{1, 0}, -1);
}

TEST_F(FacetTest, intFacetNestedUnderStringFacetUsesDistinctSlots) {
  CollectionHelper helper;
  helper.index(flatdoc("cat_s", "a", "val_i", 1), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "a", "val_i", 2), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "b", "val_i", 9), UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->facet("outer", "cat_s").limit(-1)
      .facet("inner", "val_i").limit(-1);
  req->execute();
  ASSERT_OK(req);

  const auto& outer = rootFacetResult(*req, "outer");
  const auto& outerIds = std::get<api::ColStr>(outer.bucket_ids->kind).v;
  ASSERT_EQ(2u, outerIds.size());
  EXPECT_EQ("a", outerIds[0]);
  EXPECT_EQ("b", outerIds[1]);
  const auto& inner = std::get<api::ArrVal>(outer.ops.at("inner")->kind).v;
  ASSERT_EQ(2u, inner.size());
  ASSERT_NE(nullptr, inner[0].facetResult());
  ASSERT_NE(nullptr, inner[1].facetResult());
  const auto& aIds =
      std::get<api::ColInt>(inner[0].facetResult()->bucket_ids->kind).v;
  const auto& bIds =
      std::get<api::ColInt>(inner[1].facetResult()->bucket_ids->kind).v;
  ASSERT_EQ(2u, aIds.size());
  EXPECT_EQ(1, aIds[0]);
  EXPECT_EQ(2, aIds[1]);
  ASSERT_EQ(1u, bIds.size());
  EXPECT_EQ(9, bIds[0]);
}

TEST_F(FacetTest, stringFacetWithMetricNestedUnderRangeFacet) {
  CollectionHelper helper;
  helper.index(flatdoc("range_i", 5, "group_s", "x", "score_i", 10),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("range_i", 5, "group_s", "y", "score_i", 20),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("range_i", 15, "group_s", "x", "score_i", 30),
               UpdateMessage::COMMIT);
  helper.index(flatdoc("range_i", 5, "group_s", "x", "score_i", 40),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("range_i", 15, "group_s", "z", "score_i", 50),
               UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->rangeFacet("outer", "range_i").range(0, 20, 10)
      .facet("groups", "group_s").limit(-1)
      .sum("score", "score_i");
  req->execute();
  ASSERT_OK(req);

  const auto& outer = rootFacetResult(*req, "outer");
  const auto& groups = std::get<api::ArrVal>(outer.ops.at("groups")->kind).v;
  ASSERT_EQ(2u, groups.size());
  for (size_t i = 0; i < groups.size(); i++) {
    ASSERT_NE(nullptr, groups[i].facetResult());
  }
  const auto& first = *groups[0].facetResult();
  const auto& firstIds = std::get<api::ColStr>(first.bucket_ids->kind).v;
  auto firstSums = metricValues(first, "score");
  ASSERT_EQ(2u, firstIds.size());
  EXPECT_EQ("x", firstIds[0]);
  EXPECT_EQ("y", firstIds[1]);
  EXPECT_EQ(50, firstSums[0].asInt());
  EXPECT_EQ(20, firstSums[1].asInt());

  const auto& second = *groups[1].facetResult();
  const auto& secondIds = std::get<api::ColStr>(second.bucket_ids->kind).v;
  auto secondSums = metricValues(second, "score");
  ASSERT_EQ(2u, secondIds.size());
  EXPECT_EQ("x", secondIds[0]);
  EXPECT_EQ("z", secondIds[1]);
  EXPECT_EQ(30, secondSums[0].asInt());
  EXPECT_EQ(50, secondSums[1].asInt());
}

TEST_F(FacetTest, rangeFacetSubOpsChunkedBudgetMatchesDefault) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("range_i", 1, "score_i", 10),
      flatdoc("range_i", 11, "score_i", 20),
      flatdoc("range_i", 21, "score_i", 30),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("range_i", 2, "score_i", 40),
      flatdoc("range_i", 12, "score_i", 50),
      flatdoc("range_i", 31, "score_i", 60),
  }, UpdateMessage::COMMIT).success);

  SearchOverridesGuard guard(forcedRangeFacetBucketDomainByteBudget);
  auto run = [&](std::size_t budget) {
    forcedRangeFacetBucketDomainByteBudget = budget;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    req->rangeFacet("f", "range_i").range(0, 40, 10)
        .sum("score", "score_i");
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return encodeFacetResult(*req, "f");
  };

  auto expected = run(0);
  EXPECT_EQ(expected, run(1));
}

TEST_F(FacetTest, numericFacetSubOpsAndEntryRepresentations) {
  SearchOverridesGuard guard(forcedInlineFacetEntryMode, inlineFacetEntryStatsForTests);
  CollectionHelper helper;
  constexpr int64_t lo = std::numeric_limits<int64_t>::min();
  constexpr int64_t hi = std::numeric_limits<int64_t>::max();
  helper.indexAll(std::array{
      flatdoc("id", "a", "n_i", -2, "many_is", vec_i(-2, -1), "wide_i", lo,
              "when_dt", (int64_t)1700000000000, "score_i", 10, "cat_s", "x"),
      flatdoc("id", "b", "n_i", -1, "many_is", vec_i(-1), "wide_i", hi,
              "when_dt", (int64_t)1700000000001, "score_i", 20, "cat_s", "y"),
      flatdoc("id", "deleted", "n_i", -2, "score_i", 999),
  }, UpdateMessage::COMMIT);
  helper.indexAll(std::array{
      flatdoc("id", "c", "n_i", -2, "many_is", vec_i(-2), "wide_i", lo,
              "when_dt", (int64_t)1700000000000, "score_i", 30, "cat_s", "y"),
      flatdoc("id", "d", "n_i", 0, "many_is", vec_i(0), "wide_i", (int64_t)0,
              "when_dt", (int64_t)1700000000002, "cat_s", "z"),
  }, UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "missing", "cat_s", "z"), UpdateMessage::COMMIT);
  helper.deleteById("deleted", UpdateMessage::COMMIT);

  for (auto mode : {InlineFacetEntryMode::FORCE_DENSE, InlineFacetEntryMode::FORCE_SPARSE}) {
    forcedInlineFacetEntryMode = mode;
    for (std::string_view field : {"n_i", "many_is", "wide_i", "when_dt"}) {
      for (auto dir : {qb::ASC, qb::DESC}) {
        SCOPED_TRACE(std::string(field));
        InlineFacetEntryStats stats;
        inlineFacetEntryStatsForTests = &stats;
        auto req = localReq(helper.getSearchEngine());
        auto& facet = req->collection("main").facet("f", field).limit(-1);
        std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
        facet.sum("total", "score_i").avg("mean", "score_i");
        facet.facet("cats", "cat_s").limit(-1);
        facet.rangeFacet("ranges", "score_i").range(0, 40, 20);
        facet.topDocs("hits").allQuery().limit(1).countLimit().fields({"id"});
        auto& query = facet.facet("queries", field).rawOp().kind.emplace<api::QueryFacet>();
        auto* queryBuckets = api::build::allocArray(query.buckets, 1, req->mr);
        queryBuckets[0].name = "all";
        auto* all = api::build::allocMessage<api::Query>(req->mr);
        all->kind = true;
        queryBuckets[0].query = all;
        qb::sort(facet, "total", dir);
        req->execute(true);
        ASSERT_OK(req);
        const auto& result = rootFacetResult(*req, "f");
        auto ids = std::get<api::ColInt>(result.bucket_ids->kind).v;
        ASSERT_EQ(3u, ids.size());
        int64_t first = field == "wide_i" ? lo : field == "when_dt" ? 1700000000000 : -2;
        int64_t second = field == "wide_i" ? hi : field == "when_dt" ? 1700000000001 : -1;
        // many_is has total 30 for -1; every other field has total 20.
        EXPECT_EQ(dir == qb::ASC ? second : first, ids[0]);
        EXPECT_EQ(dir == qb::ASC ? first : second, ids[1]);
        EXPECT_EQ(field == "when_dt" ? 1700000000002 : 0, ids[2]);
        EXPECT_EQ(1, result.missing.value_or(-1));
        auto totals = metricValues(result, "total");
        EXPECT_EQ(40, totals[dir == qb::ASC ? 1 : 0].asInt());
        EXPECT_TRUE(totals[2].isNull());
        for (size_t i = 0; i < ids.size(); i++) {
          const auto& hits = *metricValues(result, "hits")[i].docList();
          EXPECT_EQ(result.counts[i], hits.found.value_or(-1));
          const auto& queries = *metricValues(result, "queries")[i].facetResult();
          ASSERT_EQ(1u, queries.counts.size());
          EXPECT_EQ(result.counts[i], queries.counts[0]);
          const auto& cats = *metricValues(result, "cats")[i].facetResult();
          EXPECT_EQ(result.counts[i], std::accumulate(cats.counts.begin(), cats.counts.end(), int64_t{0}));
          const auto& ranges = *metricValues(result, "ranges")[i].facetResult();
          EXPECT_EQ(i == 2 ? 0 : result.counts[i],
                    std::accumulate(ranges.counts.begin(), ranges.counts.end(), int64_t{0}));
        }
        EXPECT_EQ(0u, req->memoryTracker.bytes());
        if (field == "wide_i" || mode == InlineFacetEntryMode::FORCE_SPARSE) {
          EXPECT_GT(stats.sparseTables.load(), 0u);
          EXPECT_EQ(0u, stats.denseTables.load());
        } else {
          EXPECT_GT(stats.denseTables.load(), 0u);
        }
      }
    }
  }
}

TEST_F(FacetTest, numericFacetPinnedMetricsAndEmptyDomains) {
  CollectionHelper helper;
  for (bool empty : {true, false}) {
    if (!empty) {
      helper.indexAll(std::array{
          flatdoc("id", "a", "n_i", 5, "score_i", 10),
          flatdoc("id", "b", "n_i", 6, "score_i", 20),
          flatdoc("id", "c", "n_i", 7, "score_i", 10),
      }, UpdateMessage::COMMIT);
    }
    for (int64_t limit : {-1, 0, 1, 10}) {
      for (bool sort : {false, true}) {
        auto req = localReq(helper.getSearchEngine());
        auto& facet = req->collection("main").topDocs("q").allQuery().limit(0)
            .facet("f", "n_i").limit(limit);
        std::array<int64_t, 2> pins{5, std::numeric_limits<int64_t>::min()};
        setSelected(facet, pins);
        facet.sum("total", "score_i");
        facet.topDocs("hits").allQuery().limit(0).countLimit();
        if (sort) qb::sort(facet, "total", qb::ASC);
        req->execute();
        ASSERT_OK(req);
        const auto& result = topFacetResult(*req, "q", "f");
        auto ids = std::get<api::ColInt>(result.bucket_ids->kind).v;
        auto totals = metricValues(result, "total");
        ASSERT_GE(ids.size(), 2u);
        for (size_t i = 0; i < ids.size(); i++) {
          bool absent = empty || ids[i] == pins[1];
          EXPECT_EQ(absent ? 0 : 1, result.counts[i]);
          if (absent) EXPECT_TRUE(totals[i].isNull());
          else EXPECT_EQ(ids[i] == 6 ? 20 : 10, totals[i].asInt());
          EXPECT_EQ(result.counts[i], metricValues(result, "hits")[i].docList()->found.value_or(-1));
        }
        if (!empty && sort && (limit == -1 || limit == 10)) {
          EXPECT_EQ(5, ids[0]);
          EXPECT_EQ(7, ids[1]);
          EXPECT_EQ(6, ids[2]);
        }
      }
    }
  }
}

TEST_F(FacetTest, numericFacetInlineMemoryBreaker) {
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  CollectionHelper helper;
  helper.index(flatdoc("n_i", 5, "score_i", 10), UpdateMessage::COMMIT);
  forcedRequestMemoryMaxBytes = 1;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").facet("f", "n_i").limit(-1).sum("total", "score_i");
  req->execute(false);
  EXPECT_FALSE(req->ok());
  EXPECT_NE(std::string::npos, req->errorMsg().find("request memory breaker 'facet aggregate state'"));
  EXPECT_NE(std::string::npos, req->errorMsg().find("facet 'f' metric 'total'"));
  EXPECT_EQ(0u, req->memoryTracker.bytes());
}

TEST_F(FacetTest, nestedNumericFacetBindingsRespectResidentBudget) {
  SearchOverridesGuard guard(forcedRangeFacetBindingStateChunkBytes,
                             facetBucketBlockCounter);
  CollectionHelper helper;
  helper.indexAll(std::array{
      flatdoc("parent_i", 0, "n_i", 0, "score_i", 10),
      flatdoc("parent_i", 1, "n_i", 99999, "score_i", 20),
  }, UpdateMessage::COMMIT);
  helper.indexAll(std::array{
      flatdoc("parent_i", 0, "n_i", 99999, "score_i", 30),
      flatdoc("parent_i", 1, "n_i", 0, "score_i", 40),
  }, UpdateMessage::COMMIT);
  // Each inner count vector alone exceeds this budget, so each outer bucket
  // must finish all segments before the next binding opens.
  forcedRangeFacetBindingStateChunkBytes = 64 * 1024;
  size_t blocks = 0;
  facetBucketBlockCounter = &blocks;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").rangeFacet("outer", "parent_i").range(0, 2, 1)
      .facet("inner", "n_i").limit(2).sum("total", "score_i");
  req->execute(false);
  ASSERT_OK(req);
  // Two outer blocks. Each inner facet folds its sum itself, with no block.
  EXPECT_EQ(2u, blocks);
  auto children = metricValues(rootFacetResult(*req, "outer"), "inner");
  ASSERT_EQ(2u, children.size());
  for (size_t i = 0; i < children.size(); i++) {
    const auto& child = *children[i].facetResult();
    auto sums = metricValues(child, "total");
    ASSERT_EQ(2u, sums.size());
    EXPECT_EQ(i == 0 ? 10 : 40, sums[0].asInt());
    EXPECT_EQ(i == 0 ? 30 : 20, sums[1].asInt());
  }
}

TEST_F(FacetTest, numericFacetDuplicateOccurrencesAndUniqueFeedDomains) {
  SearchOverridesGuard guard(forcedInlineFacetEntryMode);
  CollectionHelper helper;
  for (bool array : {false, true}) for (bool wide : {false, true}) {
    helper.clear();
    int64_t other = wide ? -1000000 : 10;
    SchemaBuilder schema;
    auto& field = schema.field("n_is");
    field.type = api::FieldDef::FieldClass::INT;
    field.multi = array ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
    schema.set(helper.collection());
    helper.indexAll(std::array{
        flatdoc("n_is", vec_i(20, 20, other, 20), "score_i", 10),
        flatdoc("n_is", vec_i(20), "score_i", 20),
    }, UpdateMessage::COMMIT);
    helper.index(flatdoc("n_is", vec_i(20, other, 20), "score_i", 30), UpdateMessage::COMMIT);
    for (auto mode : {InlineFacetEntryMode::FORCE_DENSE, InlineFacetEntryMode::FORCE_SPARSE}) {
      forcedInlineFacetEntryMode = mode;
      for (int64_t limit : {1, -1}) for (bool metrics : {false, true}) {
        auto req = localReq(helper.getSearchEngine());
        auto& facet = req->collection("main").facet("f", "n_is").limit(limit);
        if (metrics) facet.sum("total", "score_i").avg("mean", "score_i");
        facet.facet("scores", "score_i").limit(-1);
        req->execute();
        ASSERT_OK(req);
        const auto& result = rootFacetResult(*req, "f");
        ASSERT_FALSE(result.counts.empty());
        EXPECT_EQ(20, std::get<api::ColInt>(result.bucket_ids->kind).v[0]);
        EXPECT_EQ(3, result.counts[0]);
        if (metrics) {
          EXPECT_EQ(60, metricValues(result, "total")[0].asInt());
          EXPECT_DOUBLE_EQ(20, metricValues(result, "mean")[0].asDouble());
        }
        EXPECT_EQ((Counts{1, 1, 1}), countsOf(*metricValues(result, "scores")[0].facetResult()));
        EXPECT_EQ(0u, req->memoryTracker.bytes());
      }
    }
  }
}

// Bucket counts and metric feeds agree even when distinct values share a
// range or an array revisits a bucket after visiting another one.
TEST_F(FacetTest, numericRangeDocumentCountsInBothModes) {
  using FC = api::FieldDef::FieldClass;
  for (auto type : {FC::INT, FC::DATE, FC::FLOAT, FC::DOUBLE}) {
    for (bool array : {false, true}) for (bool points : {false, true}) {
      CollectionHelper helper;
      helper.clear();
      setRangeFacetSchema(helper, std::array{RangeSchemaField{"value", points, true, type, array}});
      bool fp = type == FC::FLOAT || type == FC::DOUBLE;
      auto first = flatdoc("score_i", 10);
      auto second = flatdoc("score_i", 20);
      if (fp) {
        first.emplace_back("value", vec(11.0, 1.0, 12.0, 2.0, 1.0));
        second.emplace_back("value", vec(2.0, 1.0));
      } else {
        first.emplace_back("value", vec_i(11, 1, 12, 2, 1));
        second.emplace_back("value", vec_i(2, 1));
      }
      ASSERT_TRUE(helper.index(first, UpdateMessage::COMMIT).success);
      ASSERT_TRUE(helper.index(second, UpdateMessage::NO_COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("score_i", 30), UpdateMessage::COMMIT).success);
      for (int merge = 0; merge < 2; merge++) {
        for (bool data : {false, true}) for (bool metrics : {false, true}) {
          auto req = localReq(helper.getSearchEngine());
          auto& facet = req->collection("main").rangeFacet("r", "value");
          if (fp) facet.rangeFp(0, 20, 10);
          else facet.range(0, 20, 10);
          auto& spec = std::get<api::RangeFacet>(facet.rawOp().kind);
          spec.missing = true;
          if (data) spec.bounds = api::RangeFacet_::Bounds::DATA;
          if (metrics) {
            facet.sum("total", "score_i").expr("values", "sum(count(value))");
            facet.facet("scores", "score_i").limit(-1);
          }
          req->execute(false);
          ASSERT_OK(req);
          const auto& result = rootFacetResult(*req, "r");
          EXPECT_EQ((Counts{2, 1}), countsOf(result));
          EXPECT_EQ(1, result.missing.value_or(-1));
          if (metrics) {
            auto totals = metricValues(result, "total");
            ASSERT_EQ(2u, totals.size());
            EXPECT_EQ(30, totals[0].asInt());
            EXPECT_EQ(10, totals[1].asInt());
            auto values = metricValues(result, "values");
            EXPECT_EQ(array ? 7 : 6, values[0].asInt());
            EXPECT_EQ(array ? 5 : 4, values[1].asInt());
            EXPECT_EQ((Counts{1, 1}), countsOf(*metricValues(result, "scores")[0].facetResult()));
          }
        }
        if (!merge) {
          CollectionHelper::UpdateBuilder update;
          update.commit(true, 1);
          ASSERT_TRUE(helper.submit(update).success);
        }
      }
    }
  }
}

TEST_F(FacetTest, singleValueMultiSegmentsUseRangeFastPaths) {
  SearchOverridesGuard guard(IntFacetRangeReq::disablePointsRangeFacetForTests,
      IntFacetRangeReq::disableZoneRangeFacetForTests, SkipStats::enabled);
  IntFacetRangeReq::disablePointsRangeFacetForTests = false;
  IntFacetRangeReq::disableZoneRangeFacetForTests = false;
  SkipStats::enabled = true;
  for (bool array : {false, true}) for (bool points : {false, true}) {
    CollectionHelper helper;
    helper.clear();
    setRangeFacetSchema(helper, std::array{RangeSchemaField{"n_is", points, true,
        api::FieldDef::FieldClass::INT, array}});
    ASSERT_TRUE(helper.indexAll(std::array{
        flatdoc("n_is", vec_i(3)), flatdoc("n_is", vec_i(4)),
        flatdoc("id", "missing")}, UpdateMessage::COMMIT).success);
    for (bool data : {false, true}) {
      auto req = localReq(helper.getSearchEngine());
      auto& facet = req->collection("main").rangeFacet("r", "n_is").range(0, 10, 10);
      auto& spec = std::get<api::RangeFacet>(facet.rawOp().kind);
      spec.missing = true;
      if (data) spec.bounds = api::RangeFacet_::Bounds::DATA;
      SkipStats::reset();
      req->execute(false);
      ASSERT_OK(req);
      EXPECT_EQ((Counts{2}), countsOf(rootFacetResult(*req, "r")));
      EXPECT_EQ(1, rootFacetResult(*req, "r").missing.value_or(-1));
      EXPECT_EQ(points ? 1 : 0, SkipStats::rangeFacetPointsArms);
      EXPECT_EQ(!points, SkipStats::rangeFacetZoneRuns > 0);
    }
  }
}

// A query that is only a range on the facet's own field clips the points
// fences instead of materializing its matches, and answers like the walk.
TEST_F(FacetTest, rangeFacetUnderItsOwnRangeUsesPoints) {
  PointsRangeFacetTestGuard guard;
  CollectionHelper helper;
  helper.clear();
  helper.getIndexWriter()->setMergeFactor(100);
  using Class = api::FieldDef::FieldClass;
  setRangeFacetSchema(helper, std::array{
      RangeSchemaField{"n", true, false}, RangeSchemaField{"other", true, false},
      RangeSchemaField{"scan", false, false},
      RangeSchemaField{"ns", true, true}, RangeSchemaField{"x", true, false, Class::DOUBLE},
      RangeSchemaField{"extreme", true, false}});
  constexpr double inf = std::numeric_limits<double>::infinity();
  // Two clean segments (ns holds two values per doc in the second), one with a
  // deleted doc, and one without the fields.
  int next = 0;
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 1500; i++, next++) {
      Doc doc = flatdoc("id", std::to_string(next), "tag_s", i % 2 ? "odd" : "even");
      if (i % 7 != 3) {
        int64_t n = (int64_t)next * 7919 % 2000 - 500;
        double x = i % 101 == 0 ? std::numeric_limits<double>::quiet_NaN()
            : i % 101 == 1 ? inf : i % 101 == 2 ? -inf : i % 101 == 3 ? -0.0 : (double)n / 4;
        doc.push_back({"n", n});
        doc.push_back({"scan", n});
        doc.push_back({"other", n * 3 % 1000});
        doc.push_back({"ns", segment == 1 ? vec_i(n, n + 50) : vec_i(n)});
        doc.push_back({"x", x});
        doc.push_back({"extreme", i % 3 == 0 ? std::numeric_limits<int64_t>::max()
            : i % 3 == 1 ? std::numeric_limits<int64_t>::min() : n});
      }
      docs.push_back(doc);
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.indexAll(std::array{flatdoc("id", "bare")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("3002", UpdateMessage::COMMIT).success);

  // top: the top_docs members beside its ops. Expected: segments counted from
  // points, and segments whose match domain is materialized.
  auto check = [&](std::string_view top, std::string_view facets, int arms, int domains) {
    SCOPED_TRACE(std::format("{} {}", top, facets));
    auto run = [&](bool disable) {
      IntFacetRangeReq::disablePointsRangeFacetForTests = disable;
      SkipStats::reset();
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(api::build::arenaStr(req->mr, std::format(
          R"({{"ops":{{"q":{{"top_docs":{{{},"ops":{{{}}}}}}}}}}})", top, facets)), req->rawRequest(), req->mr);
      req->collection("main").execute(false);
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      return req->ok() ? renderSearchResponseBody(req->responses[0]->proto) : std::string();
    };
    auto walked = run(true);
    EXPECT_EQ(0, SkipStats::rangeFacetPointsArms);
    EXPECT_EQ(walked, run(false));
    EXPECT_EQ(arms, SkipStats::rangeFacetPointsArms);
    EXPECT_EQ(domains, SkipStats::exactDomainDocSetCollections + SkipStats::exactDomainStreamFallbacks);
  };
  auto query = [](std::string_view expr) { return std::format(R"("query":{{"expr":"{}"}},"limit":0)", expr); };
  auto facet = [](std::string_view field, bool data, std::string_view extra = "") {
    return std::format(R"("h":{{"range_facet":{{"field":"{}",{},"gap":100,"missing":true{}}}}})", field,
        data ? R"("bounds":"data")" : R"("start":-450,"end":1337)", extra);
  };
  for (bool data : {false, true}) {
    auto h = facet("n", data);
    for (auto range : {"[-100 TO 733]", "{-100 TO 733}", "[-100 TO 733}", "[* TO 250]", "[250 TO *]", "[7 TO 7]",
                       "[-450 TO 1337}", "[-5000 TO 5000]", "[-5000 TO -450]", "[1450 TO 1499]"}) {
      check(query(std::format("n:{}", range)), h, 2, 1);
      check(std::format(R"("query":{{"expr":"*:*"}},"filter":[{{"expr":"n:{}"}}],"limit":0)", range), h, 2, 1);
    }
    // The metadata of every segment excludes these, or the range is empty.
    check(query("n:[5000 TO 6000]"), h, 0, 0);
    // Ranking and siblings over another field need the matches, and the facet
    // still counts from points.
    check(R"("query":{"expr":"n:[0 TO 733]"},"limit":3,"get_scores":true)", h, 2, 3);
    check(query("n:[0 TO 733]"), h + R"(,"o":{"field_facet":{"field":"tag_s"}})", 2, 3);
    check(query("n:[0 TO 733]"), h + R"(,"i":{"range_facet":{"field":"n","start":0,"end":500,"gap":7}})", 4, 1);
    // Anything but one range on the facet's field.
    check(query("n:[0 TO 733] AND tag_s:odd"), h, 0, 3);
    check(query("other:[0 TO 733]"), h, 0, 3);
    check(query("n:[0 TO 733] OR n:[900 TO 950]"), h, 0, 3);
    check(query("*:* -n:[0 TO 733]"), h, 0, 4);
    check(R"("query":{"expr":"n:[0 TO 733]"},"filter":[{"expr":"n:[50 TO 90]"}],"limit":0)", h, 0, 3);
    check(query("n:[0 TO 733]"), facet("n", data, R"j(,"ops":{"m":"max(other)"})j"), 0, 3);
    check(query("n:[0 TO 733]"), facet("n", data, R"(,"ops":{"t":{"field_facet":{"field":"tag_s"}}})"), 0, 3);
    check(query("scan:[0 TO 733]"), facet("scan", data), 0, 3);
    // The segment with two values per doc and the one with a delete walk.
    check(query("ns:[0 TO 733]"), facet("ns", data), 1, 2);
    for (auto range : {"[-10 TO 100.5]", "[0 TO *]", "[* TO 0]", "{0 TO 3}"}) {
      check(query(std::format("x:{}", range)), facet("x", data), 2, 1);
    }
  }
  check(query("extreme:[0 TO *]"), R"("h":{"range_facet":{"field":"extreme","start":0,"end":9223372036854775807,)"
      R"("gap":1000000000000000000}})", 2, 1);
}

TEST_F(FacetTest, calendarRangeDocumentCountsAcrossTransitions) {
  using Unit = api::CalendarGap_::Unit;
  struct Case { const char* zone; Unit unit; const char* a; const char* b; };
  for (auto c : std::array{
      Case{"America/New_York", Unit::DAY, "2024-03-10T06:30Z", "2024-03-10T08:30Z"},
      Case{"America/New_York", Unit::DAY, "2024-11-03T05:30Z", "2024-11-03T06:30Z"},
      Case{"America/Havana", Unit::DAY, "2015-11-01T04:30Z", "2015-11-01T05:30Z"},
      Case{"Pacific/Apia", Unit::DAY, "2011-12-30T12:00Z", "2011-12-30T13:00Z"},
      Case{"America/New_York", Unit::MONTH, "2024-03-10T06:30Z", "2024-03-20T08:30Z"}}) {
    for (bool array : {false, true}) {
      CollectionHelper helper;
      helper.clear();
      setRangeFacetSchema(helper, std::array{RangeSchemaField{"date", true, true,
          api::FieldDef::FieldClass::DATE, array}});
      ASSERT_TRUE(helper.index(flatdoc("date", vec_i(epoch(c.b), epoch(c.a), epoch(c.b))), UpdateMessage::COMMIT).success);
      auto req = localReq(helper.getSearchEngine());
      req->collection("main").rangeFacet("r", "date").rangeDataCalendar(1, c.unit, c.zone);
      req->execute(false);
      ASSERT_OK(req);
      EXPECT_EQ((Counts{1}), countsOf(rootFacetResult(*req, "r"))) << c.zone;
    }
  }
}

TEST_F(FacetTest, wideNumericChildKeepsSharedBindingBlock) {
  SearchOverridesGuard guard(forcedRangeFacetBindingStateChunkBytes,
                             facetBucketBlockCounter);
  CollectionHelper helper;
  for (int seg = 0; seg < 2; seg++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 1000; i++) {
      docs.push_back(flatdoc("parent_i", i % 4, "wide_i", (int64_t)(seg * 1000 + i) * 100001));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  forcedRangeFacetBindingStateChunkBytes = 64 * 1024;
  size_t blocks = 0;
  facetBucketBlockCounter = &blocks;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").rangeFacet("outer", "parent_i").range(0, 4, 1)
      .facet("inner", "wide_i").limit(1);
  req->execute(false);
  ASSERT_OK(req);
  // Index-wide value counts must not be charged to each independent binding.
  EXPECT_EQ(1u, blocks);
  auto children = metricValues(rootFacetResult(*req, "outer"), "inner");
  ASSERT_EQ(4u, children.size());
  for (size_t i = 0; i < children.size(); i++) {
    const auto& child = *children[i].facetResult();
    ASSERT_EQ(1u, child.counts.size());
    EXPECT_EQ(1, child.counts[0]);
    EXPECT_EQ((int64_t)i * 100001, std::get<api::ColInt>(child.bucket_ids->kind).v[0]);
  }
}

TEST_F(FacetTest, fixedBucketChildrenBudgetCountersAndRetainedInputs) {
  CollectionHelper helper;
  for (int seg = 0; seg < 2; seg++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 32; i++) docs.push_back(flatdoc("parent_s", "p" + std::to_string(i % 4), "value_i", i));
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  SearchOverridesGuard guard(forcedFacetBucketCacheBytes, facetBucketBlockCounter);
  size_t blocks = 0;
  facetBucketBlockCounter = &blocks;
  for (bool query : {false, true}) for (bool metric : {false, true}) {
    auto run = [&](size_t budget) {
      forcedFacetBucketCacheBytes = budget;
      blocks = 0;
      auto req = localReq(helper.getSearchEngine());
      auto& parent = req->collection("main").facet("parents", "parent_s").limit(-1);
      auto& child = parent.rangeFacet("child", "value_i");
      if (query) {
        auto& facet = child.rawOp().kind.emplace<api::QueryFacet>();
        auto* buckets = api::build::allocArray(facet.buckets, 1, req->mr);
        buckets[0].name = "all";
        auto* all = api::build::allocMessage<api::Query>(req->mr);
        all->kind = true;
        buckets[0].query = all;
        if (metric) api::build::mapSlot(facet.ops, 1, "total", req->mr)->kind.emplace<api::ExprOp>().expr = "sum(value_i)";
      } else {
        child.range(0, 32, 1);
        if (metric) child.sum("total", "value_i");
      }
      req->execute(false);
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      return encodeFacetResult(*req, "parents");
    };
    auto expected = run(0);
    size_t wide = blocks;
    EXPECT_EQ(expected, run(1));
    EXPECT_EQ(wide + 3, blocks); // Four parent blocks rather than one.
  }
}

// A nested string facet shares no segment work across its parent's buckets,
// so their bindings open in blocks that keep its counts within the cache
// budget. A sibling child whose query holds releasable per-segment state
// (a prefix expansion) keeps the whole block, so that state is built once per
// segment; a term query holds none and does not. An int parent builds its
// bucket domains in one column pass per block and keeps the whole block.
TEST_F(FacetTest, stringFacetChildBlocksFollowSharedSegmentWork) {
  CollectionHelper helper;
  for (int seg = 0; seg < 2; seg++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 40; i++) {
      docs.push_back(flatdoc("id", std::format("{}-{}", seg, i),
          "parent_s", std::format("p{}", i % 4), "parent_i", i % 4,
          "child_s", std::format("c{}", (i * 7 + seg) % 9),
          "body_w", i % 3 == 0 ? "apple" : "apricot"));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  SearchOverridesGuard guard(forcedFacetFeedStrategy,
                             forcedFacetBucketCacheBytes,
                             facetBucketBlockCounter);
  forcedFacetFeedStrategy = FacetFeedStrategy::BUCKET_DOMAINS;
  size_t blocks = 0;
  facetBucketBlockCounter = &blocks;
  enum class Hits { NONE, PREFIX, TERM };
  auto run = [&](size_t cacheBytes, Hits hits,
                 std::string_view parentField = "parent_s") {
    forcedFacetBucketCacheBytes = cacheBytes;
    blocks = 0;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& facet = req->facet("f", parentField).limit(4);
    facet.facet("sub", "child_s").limit(3);
    if (hits == Hits::PREFIX) {
      facet.topDocs("hits").prefixQuery("body_w", "ap").limit(1)
          .fields({"id"});
    } else if (hits == Hits::TERM) {
      facet.topDocs("hits").matchQuery("body_w", "apple").limit(1)
          .fields({"id"});
    }
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return encodeFacetResult(*req, "f");
  };

  auto expected = run(0, Hits::NONE);
  EXPECT_EQ(1u, blocks);
  EXPECT_EQ(expected, run(1, Hits::NONE));
  EXPECT_EQ(4u, blocks);

  auto expectedPrefix = run(0, Hits::PREFIX);
  EXPECT_EQ(1u, blocks);
  uint64_t refills = multitermExpansionRefills.load(std::memory_order_relaxed);
  EXPECT_EQ(expectedPrefix, run(1, Hits::PREFIX));
  EXPECT_EQ(1u, blocks);
  EXPECT_EQ(refills, multitermExpansionRefills.load(std::memory_order_relaxed));

  auto expectedTerm = run(0, Hits::TERM);
  EXPECT_EQ(1u, blocks);
  EXPECT_EQ(expectedTerm, run(1, Hits::TERM));
  EXPECT_EQ(4u, blocks);

  auto expectedInt = run(0, Hits::NONE, "parent_i");
  EXPECT_EQ(1u, blocks);
  EXPECT_EQ(expectedInt, run(1, Hits::NONE, "parent_i"));
  EXPECT_EQ(1u, blocks);
}

namespace {

// Live bindings and domains seen by bucket-block executor probe children.
struct BlockProbe {
  struct Feed {
    int32_t segnum;
    int64_t slot;
    int liveBindings;
    int liveDomains;
  };

  size_t residentBytes = 1;
  bool sharesSegmentState = false;
  int liveBindings = 0;
  int maxLiveBindings = 0;
  int liveDomains = 0;
  int maxLiveDomains = 0;
  std::vector<Feed> feeds;
};

class ProbeDocSet : public ArrDocSet {
  BlockProbe& probe;

public:
  explicit ProbeDocSet(BlockProbe& probe) : ArrDocSet({}), probe(probe) {
    probe.maxLiveDomains = std::max(probe.maxLiveDomains, ++probe.liveDomains);
  }
  ~ProbeDocSet() override { probe.liveDomains--; }
};

class ProbeOp : public SearchOp {
public:
  BlockProbe& probe;

  ProbeOp(SearchRequest& req, BlockProbe& probe)
    : SearchOp(req, req.reader, "probe"), probe(probe) {}

  class Calc : public Calculator {
    BlockProbe& probe;

  public:
    Calc(ProbeOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = {})
      : Calculator(op, parent, slot, numSlots, structural), probe(op.probe) {
      probe.maxLiveBindings =
          std::max(probe.maxLiveBindings, ++probe.liveBindings);
    }
    ~Calc() override { probe.liveBindings--; }

    api::Val* getTargetForSub(SearchResponse*, SearchOp&) override {
      return nullptr;
    }

    void calc(FanoutScope*, int32_t segnum,
              DomainHandle) override {
      probe.feeds.push_back(
          {segnum, getSlot(), probe.liveBindings, probe.liveDomains});
    }
  };

  Calculator* createCalculator(
      Calculator* parent, int64_t slot, int64_t numSlots,
      const StructuralConstraint* structural = {}) override {
    return new Calc(*this, parent, slot, numSlots, structural);
  }

  size_t facetBucketResidentBytes() const override {
    return probe.residentBytes;
  }

  bool facetBucketSharesSegmentState() const override {
    return probe.sharesSegmentState;
  }
};

} // namespace

// Bindings open at their bucket's first feed and close after its last
// segment, and the executor keeps no fed domain: an independent producer has
// one domain alive at a time, a joint producer one chunk, handed over bucket
// by bucket.
TEST_F(FacetTest, bucketBlockExecutorBindingAndDomainLifetimes) {
  CollectionHelper helper;
  for (int seg = 0; seg < 3; seg++) {
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(seg)),
                             UpdateMessage::COMMIT).success);
  }
  auto req = localReq(helper.getSearchEngine());
  req->reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(3u, req->reader->segments().size());

  BlockProbe parentProbe;
  BlockProbe probe;
  ProbeOp parentOp(*req, parentProbe);
  ProbeOp first(*req, probe);
  ProbeOp second(*req, probe);
  std::unique_ptr<SearchOp::Calculator> parent(
      parentOp.createCalculator(nullptr, -1, -1));
  std::array<SearchOp*, 2> children{&first, &second};
  std::vector<SelectedFacetBucket<int64_t>> buckets;
  for (int32_t i = 0; i < 4; i++) {
    buckets.push_back({.key = i, .id = FacetBucketId{i}, .count = 1,
                       .owner = FacetOwnerSlot{i},
                       .output = FacetOutputSlot{i}});
  }

  SearchOverridesGuard guard(facetBucketBlockCounter);
  auto run = [&](FacetBucketProducer producer, auto&& source) {
    probe.feeds.clear();
    probe.maxLiveBindings = 0;
    probe.maxLiveDomains = 0;
    size_t blocks = 0;
    facetBucketBlockCounter = &blocks;
    FacetBucketBlockExecutor::execute<int64_t>(
        *parent, children,
        std::span<const SelectedFacetBucket<int64_t>>(buckets), *req->reader,
        producer, source, FacetBucketBlockExecutor::BINDING_BYTES);
    facetBucketBlockCounter = nullptr;
    EXPECT_EQ(0, probe.liveBindings);
    EXPECT_EQ(0, probe.liveDomains);
    EXPECT_EQ(3u * buckets.size() * children.size(), probe.feeds.size());
    return blocks;
  };
  // Feeds of one block are segment-major, then bucket, then child.
  auto bucketOf = [&](size_t feed) {
    return (int64_t)(feed / children.size() % buckets.size());
  };
  auto independent = [&](size_t segnum, auto block, FacetBucketFeed feed) {
    for (size_t i = 0; i < block.size(); i++) {
      feed(i, DomainHandle(std::make_unique<ProbeDocSet>(probe)).scoped(req->reader->segments()[segnum]));
    }
  };

  EXPECT_EQ(1u, run(FacetBucketProducer::INDEPENDENT, independent));
  EXPECT_EQ(1, probe.maxLiveDomains);
  EXPECT_EQ(8, probe.maxLiveBindings);
  for (size_t i = 0; i < probe.feeds.size(); i++) {
    const auto& feed = probe.feeds[i];
    int64_t bucket = bucketOf(i);
    SCOPED_TRACE(std::format("feed {}", i));
    EXPECT_EQ((int32_t)(i / (children.size() * buckets.size())), feed.segnum);
    EXPECT_EQ(bucket, feed.slot);
    EXPECT_EQ(1, feed.liveDomains);
    int liveBuckets = feed.segnum == 0 ? (int)bucket + 1
        : feed.segnum == 2 ? 4 - (int)bucket : 4;
    EXPECT_EQ(2 * liveBuckets, feed.liveBindings);
  }

  auto joint = [&](size_t budget) {
    return [&, budget](size_t segnum, auto block, FacetBucketFeed feed) {
      feedFacetBucketDomainChunks(
          req->reader->segments()[segnum].maxDoc(), block, budget, feed,
          [&](auto chunk) {
            std::vector<DomainHandle> domains;
            for (size_t i = 0; i < chunk.size(); i++) {
              domains.push_back(DomainHandle(std::make_unique<ProbeDocSet>(probe)).scoped(req->reader->segments()[segnum]));
            }
            return domains;
          });
    };
  };

  // Without shared segment work, a block keeps its bindings' state within
  // the cache budget: two children at a quarter of it each fit two buckets,
  // and children over it run a bucket at a time.
  probe.residentBytes = FacetBucketBlockExecutor::CACHE_BYTES / 4;
  EXPECT_EQ(2u, run(FacetBucketProducer::INDEPENDENT, independent));
  EXPECT_EQ(4, probe.maxLiveBindings);
  probe.residentBytes = FacetBucketBlockExecutor::CACHE_BYTES;
  EXPECT_EQ(4u, run(FacetBucketProducer::INDEPENDENT, independent));
  EXPECT_EQ(2, probe.maxLiveBindings);
  // A joint producer's column pass, or a child's per-segment query state,
  // is shared by the whole block: only the binding budget bounds it.
  EXPECT_EQ(1u, run(FacetBucketProducer::JOINT,
                    joint(FACET_BUCKET_DOMAIN_BYTES)));
  probe.sharesSegmentState = true;
  EXPECT_EQ(1u, run(FacetBucketProducer::INDEPENDENT, independent));
  EXPECT_EQ(8, probe.maxLiveBindings);
  // Two children at a quarter of the binding budget each: two buckets per
  // block.
  probe.residentBytes = FacetBucketBlockExecutor::BINDING_BYTES / 4;
  EXPECT_EQ(2u, run(FacetBucketProducer::INDEPENDENT, independent));
  EXPECT_EQ(4, probe.maxLiveBindings);
  probe.sharesSegmentState = false;
  probe.residentBytes = 1;

  for (size_t budget : {(size_t)1, FACET_BUCKET_DOMAIN_BYTES}) {
    SCOPED_TRACE(std::format("budget {}", budget));
    run(FacetBucketProducer::JOINT, joint(budget));
    bool oneChunk = budget == FACET_BUCKET_DOMAIN_BYTES;
    EXPECT_EQ(oneChunk ? 4 : 1, probe.maxLiveDomains);
    for (size_t i = 0; i < probe.feeds.size(); i++) {
      EXPECT_EQ(oneChunk ? 4 - (int)bucketOf(i) : 1,
                probe.feeds[i].liveDomains) << "feed " << i;
    }
  }
}

TEST_F(FacetTest, textFacetChildResetsDomainWithinEachTerm) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "a", "body_w", "alpha beta"),
      flatdoc("id", "b", "body_w", "alpha"),
      flatdoc("id", "c", "body_w", "beta"),
      flatdoc("id", "d", "body_w", "gamma"),
  }, UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  ASSERT_TRUE(api::read_json(req->rawRequest(), R"({"collection":"main","query":"id:a",
    "limit":0,"ops":{"text":{"field_facet":{"field":"body_w","limit":-1,"ops":{
      "rows":{"top_docs":{"sort":"id asc","limit":-1,"fields":["id"]},"domain":{"query":"*:*"}}
    }}}}})", req->mr));
  req->execute(false);
  ASSERT_OK(req);
  const auto& facet = topFacetResult(*req, "q", "text");
  ASSERT_TRUE(facet.bucket_ids);
  auto keys = std::get<api::ColStr>(facet.bucket_ids->kind).v;
  ASSERT_EQ((vecs("alpha", "beta")), std::vector<std::string>(keys.begin(), keys.end()));
  const auto& children = metricValues(facet, "rows");
  ASSERT_EQ(2u, children.size());
  auto ids = [&](size_t bucket) {
    auto values = std::get<api::ColStr>(children[bucket].docList()->columns.at("id").kind).v;
    return std::vector<std::string>(values.begin(), values.end());
  };
  EXPECT_EQ(vecs("a", "b"), ids(0));
  EXPECT_EQ(vecs("a", "c"), ids(1));
}

TEST_F(FacetTest, textFacetSubOpsSortPinsAndDomains) {
  CollectionHelper helper;
  helper.indexAll(std::array{
      flatdoc("id", "a", "body_w", "zulu zulu beta", "score_i", 10, "group_i", 1, "keep_s", "yes"),
      flatdoc("id", "b", "body_w", "beta", "score_i", 20, "group_i", 1, "keep_s", "yes"),
      flatdoc("id", "deleted", "body_w", "alpha beta", "score_i", 999, "keep_s", "yes"),
  }, UpdateMessage::COMMIT);
  helper.indexAll(std::array{
      flatdoc("id", "c", "body_w", "alpha zulu", "score_i", 30, "group_i", 2, "keep_s", "yes"),
      flatdoc("id", "d", "body_w", "gamma", "group_i", 2, "keep_s", "yes"),
      flatdoc("id", "out", "body_w", "outside", "score_i", 50, "group_i", 2, "keep_s", "no"),
  }, UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "missing", "group_i", 2, "keep_s", "yes"), UpdateMessage::COMMIT);
  helper.deleteById("deleted", UpdateMessage::COMMIT);

  struct Row { std::string term; int64_t count; std::optional<int64_t> sum; };
  for (int64_t limit : {0, 1, -1}) {
    for (int sort : {-1, 0, 1}) {
      for (int64_t mincount : {0, 2}) {
        SCOPED_TRACE(std::format("limit={} sort={} mincount={}", limit, sort, mincount));
        auto req = localReq(helper.getSearchEngine());
        auto& facet = req->collection("main").topDocs("q").matchQuery("keep_s", "yes").limit(0)
            .facet("f", "body_w").limit(limit).mincount(mincount);
        std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
        std::array<std::string, 2> pins{"beta", "absent"};
        setSelected(facet, pins);
        facet.sum("total", "score_i").avg("mean", "score_i");
        facet.expr("shifted", "sum(score_i + 1)");
        facet.facet("groups", "group_i").limit(-1).avg("mean", "score_i");
        facet.rangeFacet("ranges", "score_i").range(0, 40, 20);
        facet.topDocs("hits").allQuery().limit(1).countLimit().fields({"id"});
        if (sort >= 0) qb::sort(facet, "total", sort == 0 ? qb::ASC : qb::DESC);
        req->execute(true);
        ASSERT_OK(req);
        std::vector<Row> rows{{"alpha", 1, 30}, {"beta", 2, 30},
                              {"gamma", 1, {}}, {"zulu", 2, 40}};
        // "outside" is indexed but outside the domain: a zero-count bucket.
        if (mincount == 0) rows.push_back({"outside", 0, {}});
        std::erase_if(rows, [&](const Row& row) { return row.count < mincount; });
        std::sort(rows.begin(), rows.end(), [&](const Row& a, const Row& b) {
          if (sort < 0) {
            if (a.count != b.count) return a.count > b.count;
          } else {
            if (a.sum.has_value() != b.sum.has_value()) return a.sum.has_value();
            if (a.sum && a.sum != b.sum) return sort == 0 ? *a.sum < *b.sum : *a.sum > *b.sum;
          }
          return a.term < b.term;
        });
        if (limit >= 0 && rows.size() > (size_t)limit) rows.resize((size_t)limit);
        if (std::ranges::none_of(rows, [](const Row& row) { return row.term == "beta"; })) {
          rows.push_back({"beta", 2, 30});
        }
        rows.push_back({"absent", 0, {}});
        SCOPED_TRACE(req->toString());
        const auto& result = topFacetResult(*req, "q", "f");
        auto ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
        ASSERT_EQ(rows.size(), ids.size());
        EXPECT_EQ(1, result.missing.value_or(-1));
        for (size_t i = 0; i < rows.size(); i++) {
          EXPECT_EQ(rows[i].term, ids[i]);
          EXPECT_EQ(rows[i].count, result.counts[i]);
          auto total = metricValues(result, "total")[i];
          auto mean = metricValues(result, "mean")[i];
          auto shifted = metricValues(result, "shifted")[i];
          if (rows[i].sum) {
            EXPECT_EQ(*rows[i].sum, total.asInt());
            EXPECT_DOUBLE_EQ((double)*rows[i].sum / rows[i].count, mean.asDouble());
            EXPECT_EQ(*rows[i].sum + rows[i].count, shifted.asInt());
          } else {
            EXPECT_TRUE(total.isNull());
            EXPECT_TRUE(mean.isNull());
            EXPECT_TRUE(shifted.isNull());
          }
          EXPECT_EQ(rows[i].count, metricValues(result, "hits")[i].docList()->found.value_or(-1));
          const auto& groups = *metricValues(result, "groups")[i].facetResult();
          EXPECT_EQ(rows[i].count, std::accumulate(groups.counts.begin(), groups.counts.end(), int64_t{0}));
          const auto& ranges = *metricValues(result, "ranges")[i].facetResult();
          EXPECT_EQ(rows[i].sum ? rows[i].count : 0,
                    std::accumulate(ranges.counts.begin(), ranges.counts.end(), int64_t{0}));
        }
        if (!LuxirTest::cachedStorage()) {
          EXPECT_EQ(0u, req->memoryTracker.bytes());
        }
      }
    }
  }

  // TEXT results and their metrics occupy the right slots under each parent.
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").facet("strings", "keep_s").limit(-1)
      .facet("text", "body_w").limit(-1).sum("total", "score_i");
  req->facet("ints", "group_i").limit(-1)
      .facet("text", "body_w").limit(-1).sum("total", "score_i");
  req->rangeFacet("ranges", "group_i").range(1, 3, 1)
      .facet("text", "body_w").limit(-1).sum("total", "score_i");
  req->execute();
  ASSERT_OK(req);
  for (std::string_view parent : {"strings", "ints", "ranges"}) {
    auto children = metricValues(rootFacetResult(*req, parent), "text");
    ASSERT_EQ(2u, children.size());
    for (const auto& child : children) {
      const auto& result = *child.facetResult();
      auto ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
      auto totals = metricValues(result, "total");
      ASSERT_EQ(ids.size(), totals.size());
      for (size_t i = 0; i < ids.size(); i++) {
        if (ids[i] == "beta") { EXPECT_EQ(30, totals[i].asInt()); }
        if (ids[i] == "outside") { EXPECT_EQ(50, totals[i].asInt()); }
      }
    }
  }
}

TEST_F(FacetTest, textFacetEmptyAndMissingInlineDomains) {
  CollectionHelper helper;
  for (bool absentSegment : {false, true}) {
    if (absentSegment) helper.index(flatdoc("keep_s", "yes"), UpdateMessage::COMMIT);
    for (int64_t limit : {1, -1}) {
      auto req = localReq(helper.getSearchEngine());
      auto& facet = req->collection("main").topDocs("q").allQuery().limit(0)
          .facet("f", "body_w").limit(limit).mincount(0);
      std::array<std::string, 1> pins{"absent"};
      setSelected(facet, pins);
      std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
      facet.avg("mean", "score_i");
      facet.topDocs("hits").allQuery().limit(0).countLimit();
      if (limit == -1) qb::sort(facet, "mean", qb::DESC);
      req->execute();
      ASSERT_OK(req);
      const auto& result = topFacetResult(*req, "q", "f");
      EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{{"absent", 0}}), stringFacetRows(result));
      EXPECT_EQ((int64_t)absentSegment, result.missing.value_or(-1));
      EXPECT_TRUE(metricValues(result, "mean")[0].isNull());
      EXPECT_EQ(0, metricValues(result, "hits")[0].docList()->found.value_or(-1));
    }
  }
  helper.index(flatdoc("body_w", "unmatched", "keep_s", "no"), UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("keep_s", "yes")
      .facet("f", "body_w").limit(-1).mincount(0).avg("mean", "score_i");
  req->execute();
  ASSERT_OK(req);
  // A term no document in the domain reaches is a zero-count bucket.
  const auto& result = topFacetResult(*req, "q", "f");
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{{"unmatched", 0}}), stringFacetRows(result));
  EXPECT_TRUE(metricValues(result, "mean")[0].isNull());
}

TEST_F(FacetTest, textFacetInlineMemoryBreaker) {
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  CollectionHelper helper;
  helper.index(flatdoc("body_w", "alpha beta", "score_i", 10), UpdateMessage::COMMIT);
  for (size_t budget : {1, 120}) {
    forcedRequestMemoryMaxBytes = budget;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").facet("f", "body_w").limit(-1).sum("total", "score_i");
    req->execute(false);
    EXPECT_FALSE(req->ok());
    EXPECT_NE(std::string::npos, req->errorMsg().find("request memory breaker 'facet aggregate state'"));
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

TEST_F(FacetTest, unsupportedFacetOptionsRejected) {
  CollectionHelper helper;
  helper.index(flatdoc("cat_s", "a", "foo_i", 1, "body_w", "alpha", "raw_sc", "x"),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("cat_s", "b", "foo_i", 2, "body_w", "beta", "raw_sc", "y"),
               UpdateMessage::COMMIT);

  struct Case {
    std::string name;
    std::function<void(LocalReq&)> configure;
    std::string expectSubstr; // a phrase the clear error message must contain
  };

  std::vector<Case> cases = {
    {"int_unknown_sort", [](LocalReq& req) {
      qb::sort(req.facet("f", "foo_i"), "avg", qb::ASC);
    }, "unknown sort field 'avg'"},
    {"int_duplicate_sort", [](LocalReq& req) {
      auto& facet = req.facet("f", "foo_i");
      qb::sort(facet, "val", qb::ASC);
      qb::sort(facet, "val", qb::DESC);
    }, "duplicate sort key"},
    {"int_noninline_sort", [](LocalReq& req) {
      auto& facet = req.facet("f", "foo_i");
      facet.facet("nested", "cat_s");
      qb::sort(facet, "nested", qb::ASC);
    }, "cannot sort by a subop without inline support: nested"},
    {"int_mincount_zero", [](LocalReq& req) {
      req.facet("f", "foo_i").mincount(0);
    }, "not supported for numeric field facets"},
    {"text_unknown_sort", [](LocalReq& req) {
      qb::sort(req.facet("f", "body_w"), "unknown", qb::ASC);
    }, "unknown sort field 'unknown'"},
    {"text_noninline_sort", [](LocalReq& req) {
      auto& facet = req.facet("f", "body_w");
      facet.facet("nested", "foo_i");
      qb::sort(facet, "nested", qb::ASC);
    }, "cannot sort by a subop without inline support: nested"},
    {"range_mincount_negative", [](LocalReq& req) {
      req.rangeFacet("f", "foo_i").range(0, 10, 1).mincount(-1);
    }, "mincount must be >= 0"},
    {"string_unknown_sort", [](LocalReq& req) {
      auto& facet = req.facet("f", "cat_s");
      qb::sort(facet, "not_a_subop", qb::ASC);
    }, "unknown sort field"},
    {"string_duplicate_sort", [](LocalReq& req) {
      auto& facet = req.facet("f", "cat_s");
      qb::sort(facet, "val", qb::ASC);
      qb::sort(facet, "val", qb::DESC);
    }, "duplicate sort key"},
    // A _sc field is column-stored with no term dictionary, so there are no
    // ordinals to count. This used to reach StrFacetOp and crash there.
    {"string_column_only", [](LocalReq& req) {
      req.facet("f", "raw_sc");
    }, "column-only (not indexed)"},
    {"string_column_only_with_subop", [](LocalReq& req) {
      req.facet("f", "raw_sc").avg("avg", "foo_i");
    }, "column-only (not indexed)"}
  };

  for (const auto& testCase : cases) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    testCase.configure(*req);

    req->execute(true);

    ASSERT_EQ(1u, req->responses.size()) << testCase.name;
    const std::string error = errorMessage(req->responses[0]->proto);
    EXPECT_TRUE(hasError(req->responses[0]->proto)) << testCase.name << "\n" << req->toString();
    // Lock in the clear-message contract: the facet name and the specific
    // unsupported-option phrase must both appear.
    EXPECT_NE(error.find("'f'"), std::string::npos) << testCase.name << ": '" << error << "'";
    EXPECT_NE(error.find(testCase.expectSubstr), std::string::npos) << testCase.name << ": '" << error << "'";
  }
}

// Finding 1: a prepare-requiring query (force_prepare) on an empty index must
// still emit its nested ops. Pre-fix, doPrepareDomain's segnum<0 branch only
// called doneCollecting() and dropped the nested facet/avg.
TEST_F(FacetTest, emptyIndexForcePrepareNestedOps) {
  CollectionHelper helper;

  auto req = localReq(luxirNode->getSearchEngine());
  req->testForcePrepare = true;  // wraps the root: force_prepare(all)
  req->collection("main");

  auto& topDocs = req->topDocs();
  topDocs.countLimit();
  topDocs.rawQuery() = qb::all();

  topDocs.facet("f", "category_s").limit(10);

  topDocs.avg("a", "price_i");

  req->execute(true);

  ASSERT_OK(req);
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  ASSERT_EQ(0, docs->found.value_or(0));
  // Both nested calculator families must still emit on an empty prepared index.
  ASSERT_TRUE(docs->ops.contains("f")) << req->toString();
  const auto* fFacet = docs->ops.at("f")->facetResult();
  ASSERT_NE(fFacet, nullptr) << req->toString();
  EXPECT_EQ(0, (int)std::get<luxir::api::ColStr>(fFacet->bucket_ids->kind).v.size());
  ASSERT_TRUE(docs->ops.contains("a")) << req->toString();
  EXPECT_TRUE(docs->ops.at("a")->isNull());
}

TEST_F(FacetTest, stringFacetMincountZeroShowsAllValues) {
  CollectionHelper helper;
  const int aDocs = 700;
  std::vector<Doc> docs;
  for (int i = 0; i < aDocs; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "cat_s", "a", "sel_s", "yes"));
  }
  for (int i = 0; i < 5; i++) {
    docs.push_back(flatdoc("id", std::to_string(1000 + i), "cat_s", "b", "sel_s", "no"));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  auto& topDocs = req->topDocs();
  topDocs.countLimit().matchQuery("sel_s", "yes");

  topDocs.facet("f", "cat_s").limit(-1).mincount(0);

  req->execute(true);

  ASSERT_OK(req);
  const auto* qDocs = req->docList("q");
  ASSERT_NE(qDocs, nullptr) << req->toString();
  const auto* facetResult = qDocs->ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr) << req->toString();
  const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
  ASSERT_EQ(2, (int)bucketIds.v.size()) << req->toString();
  ASSERT_EQ(2, (int)facetResult->counts.size());
  EXPECT_EQ("a", bucketIds.v[0]);
  EXPECT_EQ(aDocs, facetResult->counts[0]);
  EXPECT_EQ("b", bucketIds.v[1]);
  EXPECT_EQ(0, facetResult->counts[1]);
}

TEST_F(FacetTest, stringFacetMincountZeroPadsZerosByValue) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "cat_s", "x", "sel_s", "yes"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "2", "cat_s", "x", "sel_s", "yes"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "3", "cat_s", "y", "sel_s", "no"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "4", "cat_s", "z", "sel_s", "no"), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  auto& topDocs = req->topDocs();
  topDocs.countLimit().matchQuery("sel_s", "yes");

  topDocs.facet("f", "cat_s").limit(-1).mincount(0);

  req->execute(true);

  ASSERT_OK(req);
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  const auto* facetResult = docs->ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr) << req->toString();
  const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
  ASSERT_EQ(3, (int)bucketIds.v.size()) << req->toString();
  ASSERT_EQ(3, (int)facetResult->counts.size());
  EXPECT_EQ("x", bucketIds.v[0]);
  EXPECT_EQ(2, facetResult->counts[0]);
  EXPECT_EQ("y", bucketIds.v[1]);
  EXPECT_EQ(0, facetResult->counts[1]);
  EXPECT_EQ("z", bucketIds.v[2]);
  EXPECT_EQ(0, facetResult->counts[2]);
}

TEST_F(FacetTest, stringFacetMincountZeroPadsToFiniteLimit) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "cat_s", "a", "sel_s", "yes"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "2", "cat_s", "a", "sel_s", "yes"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "3", "cat_s", "b", "sel_s", "yes"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "4", "cat_s", "c", "sel_s", "no"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "5", "cat_s", "d", "sel_s", "no"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "6", "cat_s", "e", "sel_s", "no"), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  auto& topDocs = req->topDocs();
  topDocs.countLimit().matchQuery("sel_s", "yes");

  topDocs.facet("f", "cat_s").limit(4).mincount(0);

  req->execute(true);

  ASSERT_OK(req);
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  const auto* facetResult = docs->ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr) << req->toString();
  const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
  ASSERT_EQ(4, (int)bucketIds.v.size()) << req->toString();
  ASSERT_EQ(4, (int)facetResult->counts.size());
  EXPECT_EQ("a", bucketIds.v[0]);
  EXPECT_EQ(2, facetResult->counts[0]);
  EXPECT_EQ("b", bucketIds.v[1]);
  EXPECT_EQ(1, facetResult->counts[1]);
  EXPECT_EQ("c", bucketIds.v[2]);
  EXPECT_EQ(0, facetResult->counts[2]);
  EXPECT_EQ("d", bucketIds.v[3]);
  EXPECT_EQ(0, facetResult->counts[3]);
}

TEST_F(FacetTest, fullTextFacetMincountZeroShowsOutOfDomainTerms) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "sel_s", "yes", "body_w", "alpha beta"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "2", "sel_s", "yes", "body_w", "alpha"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "3", "sel_s", "no", "body_w", "gamma"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "4", "sel_s", "no", "body_w", "delta"), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  auto& topDocs = req->topDocs();
  topDocs.countLimit().matchQuery("sel_s", "yes");

  topDocs.facet("f", "body_w").limit(-1).mincount(0);

  req->execute(true);

  ASSERT_OK(req);
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  const auto* facetResult = docs->ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr) << req->toString();
  const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
  ASSERT_EQ(4, (int)bucketIds.v.size()) << req->toString();
  ASSERT_EQ(4, (int)facetResult->counts.size());
  EXPECT_EQ("alpha", bucketIds.v[0]);
  EXPECT_EQ(2, facetResult->counts[0]);
  EXPECT_EQ("beta", bucketIds.v[1]);
  EXPECT_EQ(1, facetResult->counts[1]);
  EXPECT_EQ("delta", bucketIds.v[2]);
  EXPECT_EQ(0, facetResult->counts[2]);
  EXPECT_EQ("gamma", bucketIds.v[3]);
  EXPECT_EQ(0, facetResult->counts[3]);
}

// Finding 3: avg op nested under a selective query (sparse ArrDocSet domain).
// Locks in correct sparse-domain handling after dropping the BitDocSet C-cast.
TEST_F(FacetTest, avgNestedSparseArrayDomain) {
  CollectionHelper helper;
  for (int i = 0; i < 100; i++) {
    std::string id = std::to_string(i);
    if (i == 5) {
      helper.index(flatdoc("id", id, "pick_s", "yes", "val_i", 10), UpdateMessage::NO_COMMIT);
    } else if (i == 50) {
      helper.index(flatdoc("id", id, "pick_s", "yes", "val_i", 20), UpdateMessage::NO_COMMIT);
    } else if (i == 95) {
      helper.index(flatdoc("id", id, "pick_s", "yes", "val_i", 30), UpdateMessage::NO_COMMIT);
    } else {
      helper.index(flatdoc("id", id, "val_i", 999), UpdateMessage::NO_COMMIT);
    }
  }
  helper.commit();

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  auto& topDocs = req->topDocs();
  topDocs.countLimit().matchQuery("pick_s", "yes");

  topDocs.avg("a", "val_i");

  req->execute(true);

  ASSERT_OK(req);
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  ASSERT_EQ(3, docs->found.value_or(0));
  // avg over the 3 in-domain docs: (10+20+30)/3 = 20
  EXPECT_DOUBLE_EQ(20.0, std::get<double>(docs->ops.at("a")->kind));
}

TEST_F(FacetTest, mergedEmptyFieldsCountAsMissing) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "gone", "body_w", "alpha", "tag_s", "alpha", "tag_sc", "alpha",
              "tag_ss", vecs("alpha", "beta"), "num_i", 1, "nums_is", vec_i(1, 2)),
      flatdoc("id", "keep1"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "keep2"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("gone", UpdateMessage::COMMIT).success);
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);

  const auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  EXPECT_EQ(2, reader->segments()[0].maxDoc());
  for (auto name : {"body_w", "tag_s", "tag_sc", "tag_ss", "num_i", "nums_is"}) {
    EXPECT_EQ(nullptr, reader->segments()[0].postingsReader().fieldInfo(name));
    EXPECT_FALSE(reader->field(name).exists());
  }

  auto req = localReq(helper.getSearchEngine());
  auto& top = req->collection("main").topDocs("q").allQuery().limit(0);
  for (auto name : {"body_w", "tag_s"}) {
    auto& facet = top.facet(name, name);
    std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
  }
  for (auto name : {"body_w", "tag_s", "tag_sc"}) {
    req->topDocs(name).existsQuery(name).countLimit(-1);
  }
  req->execute(false);
  ASSERT_OK(req);
  for (auto name : {"body_w", "tag_s"}) {
    const auto& facet = topFacetResult(*req, "q", name);
    EXPECT_EQ(2, facet.missing.value_or(-1));
    EXPECT_TRUE(facet.counts.empty());
  }
  for (auto name : {"body_w", "tag_s", "tag_sc"}) {
    EXPECT_EQ(0, req->getMatchCount(name));
  }
}

// Finding 4: full-text facet per-doc missing. A segment that has the field but
// where some in-domain docs lack any token must count those as missing.
// Pre-fix, missing was only counted when the whole segment lacked the field.
TEST_F(FacetTest, fullTextFacetMixedPresenceMissing) {
  CollectionHelper helper;
  // single segment, mixed presence: 2 docs with body_w, 2 without.
  helper.index(flatdoc("id", "1", "body_w", "alpha beta"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "2", "body_w", "alpha"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "3", "other_s", "x"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "4", "other_s", "y"), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  auto& topDocs = req->topDocs();
  topDocs.countLimit().allQuery();

  auto& facet = topDocs.facet("f", "body_w");
  facet.limit(-1);
  std::get<luxir::api::FieldFacet>(facet.rawOp().kind).missing = true;

  req->execute(true);

  ASSERT_OK(req);
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  const auto* facetResult = docs->ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr) << req->toString();
  const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
  ASSERT_EQ(2, (int)bucketIds.v.size());
  EXPECT_EQ("alpha", bucketIds.v[0]);
  EXPECT_EQ(2, facetResult->counts[0]);
  EXPECT_EQ("beta", bucketIds.v[1]);
  EXPECT_EQ(1, facetResult->counts[1]);
  // docs 3 and 4 have no body_w token -> missing = 2 (pre-fix counted 0).
  EXPECT_EQ(2, facetResult->missing.value_or(0));
}

// Full-text facet missing under a selective query: the domain is a sparse
// ArrDocSet, so missing is computed by intersecting the indexed docs-with-value
// set with the domain. Verifies out-of-domain docs that have the field are
// excluded from both the buckets and the have-field count.
TEST_F(FacetTest, fullTextFacetSparseDomainMissing) {
  CollectionHelper helper;
  for (int i = 0; i < 100; i++) {
    std::string id = std::to_string(i);
    if (i == 5) {
      helper.index(flatdoc("id", id, "pick_s", "yes", "body_w", "alpha"), UpdateMessage::NO_COMMIT);
    } else if (i == 50) {
      helper.index(flatdoc("id", id, "pick_s", "yes", "body_w", "beta"), UpdateMessage::NO_COMMIT);
    } else if (i == 95) {
      helper.index(flatdoc("id", id, "pick_s", "yes"), UpdateMessage::NO_COMMIT); // in domain, no body_w
    } else if (i == 10 || i == 20 || i == 30) {
      helper.index(flatdoc("id", id, "body_w", "gamma"), UpdateMessage::NO_COMMIT); // has body_w, not in domain
    } else {
      helper.index(flatdoc("id", id, "other_s", "z"), UpdateMessage::NO_COMMIT);
    }
  }
  helper.commit();

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");

  auto& topDocs = req->topDocs();
  topDocs.countLimit().matchQuery("pick_s", "yes");

  auto& facet = topDocs.facet("f", "body_w");
  facet.limit(-1);
  std::get<luxir::api::FieldFacet>(facet.rawOp().kind).missing = true;

  req->execute(true);

  ASSERT_OK(req);
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  ASSERT_EQ(3, docs->found.value_or(0));
  const auto* facetResult = docs->ops.at("f")->facetResult();
  ASSERT_NE(facetResult, nullptr) << req->toString();
  const auto& bucketIds = std::get<luxir::api::ColStr>(facetResult->bucket_ids->kind);
  // Only in-domain docs contribute: alpha (doc 5) and beta (doc 50). The gamma
  // docs have body_w but are out of domain, so they appear in neither the
  // buckets nor the have-field count.
  ASSERT_EQ(2, (int)bucketIds.v.size());
  EXPECT_EQ("alpha", bucketIds.v[0]);
  EXPECT_EQ("beta", bucketIds.v[1]);
  EXPECT_EQ(1, facetResult->counts[0]);
  EXPECT_EQ(1, facetResult->counts[1]);
  // domain = {5, 50, 95}; doc 95 has no body_w -> missing = 1.
  EXPECT_EQ(1, facetResult->missing.value_or(0));
}

// Diagnostic: facet avg() sub-op must average only over the query domain, not
// all docs with the bucket value. Two segments; out-of-domain docs carry wildly
// different avgval so a domain leak is obvious.
TEST_F(FacetTest, facetAvgRespectsSelectiveDomain) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "A", "cat_s", "x", "sel_s", "yes", "avgval_i", 10), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "B", "cat_s", "x", "sel_s", "no",  "avgval_i", 1000), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "C", "cat_s", "y", "sel_s", "yes", "avgval_i", 20), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "G", "cat_s", "z", "sel_s", "yes", "avgval_i", 100), UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "D", "cat_s", "x", "sel_s", "yes", "avgval_i", 30), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "E", "cat_s", "y", "sel_s", "no",  "avgval_i", 2000), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "F", "cat_s", "y", "sel_s", "yes", "avgval_i", 40), UpdateMessage::NO_COMMIT);
  // z also appears in out-of-domain docs across this segment -> z's in-domain
  // bucket is just {G}; the avg must be 100, not polluted by H/I.
  helper.index(flatdoc("id", "H", "cat_s", "z", "sel_s", "no",  "avgval_i", 200), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "I", "cat_s", "z", "sel_s", "no",  "avgval_i", 300), UpdateMessage::COMMIT);

  // domain = {A,C,D,F,G}; x={A,D} avg 20; y={C,F} avg 30; z={G} avg 100 (count 1).
  for (int64_t limit : {(int64_t)10, (int64_t)-1}) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& topDocs = req->topDocs();
    topDocs.countLimit().matchQuery("sel_s", "yes");
    auto& facet = topDocs.facet("f", "cat_s");
    facet.limit(limit);
    facet.avg("av", "avgval_i");
    req->execute(true);

    ASSERT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
    const auto* docs = req->docList("q");
    ASSERT_NE(docs, nullptr) << req->toString();
    const auto* f = docs->ops.at("f")->facetResult();
    ASSERT_NE(f, nullptr) << req->toString();
    const auto& bucketIds = std::get<luxir::api::ColStr>(f->bucket_ids->kind);
    auto avgArr = metricValues(*f, "av");
    ASSERT_EQ(3, (int)bucketIds.v.size()) << "limit=" << limit << "\n" << req->toString();
    std::map<std::string, double> got;
    for (int i = 0; i < (int)bucketIds.v.size(); i++)
      got[std::string(bucketIds.v[i])] = avgArr[i].asDouble();
    EXPECT_DOUBLE_EQ(20.0, got["x"]) << "limit=" << limit << "\n" << req->toString();
    EXPECT_DOUBLE_EQ(30.0, got["y"]) << "limit=" << limit << "\n" << req->toString();
    EXPECT_DOUBLE_EQ(100.0, got["z"]) << "limit=" << limit << "\n" << req->toString();
  }
}

// A facet sub-op (avg) must not be polluted by a segment that lacks the facet
// field: the bucket has no docs there. Regression for bucket-domain execution
// passing a null (== all-docs) domain when the field/value is absent.
TEST_F(FacetTest, facetAvgFieldAbsentInSegment) {
  CollectionHelper helper;
  // seg1 has cat_s; seg2 has NO cat_s at all (only avgval).
  helper.index(flatdoc("id", "A", "cat_s", "x", "sel_s", "yes", "avgval_i", 10), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "B", "cat_s", "x", "sel_s", "yes", "avgval_i", 20), UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "C", "sel_s", "yes", "avgval_i", 1000), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "D", "sel_s", "yes", "avgval_i", 2000), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& topDocs = req->topDocs();
  topDocs.countLimit().matchQuery("sel_s", "yes");
  auto& facet = topDocs.facet("f", "cat_s");
  facet.limit(10);  // finite -> post-hoc sub-op path
  facet.avg("av", "avgval_i");
  req->execute(true);

  ASSERT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  const auto* f = docs->ops.at("f")->facetResult();
  ASSERT_NE(f, nullptr) << req->toString();
  const auto& bucketIds = std::get<luxir::api::ColStr>(f->bucket_ids->kind);
  ASSERT_EQ(1, (int)bucketIds.v.size()) << req->toString();
  EXPECT_EQ("x", bucketIds.v[0]);
  EXPECT_EQ(2, f->counts[0]);
  // bucket x = {A,B}; avg = (10+20)/2 = 15. C,D lack cat_s and must NOT leak in.
  EXPECT_DOUBLE_EQ(15.0, metricValues(*f, "av")[0].asDouble())
      << req->toString();
}

// Nested facet: a string facet under a string facet, returning a per-parent-
// bucket sub-facet (ops[name].arr.v[i].facet parallel to bucket_ids).
TEST_F(FacetTest, nestedStringFacet) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "cat_s", "x", "sub_s", "p"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "2", "cat_s", "x", "sub_s", "q"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "3", "cat_s", "y", "sub_s", "p"), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& topDocs = req->topDocs();
  topDocs.allQuery();
  auto& facet = topDocs.facet("f", "cat_s");
  facet.limit(-1);
  facet.facet("sf", "sub_s").limit(-1);
  req->execute(true);

  ASSERT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr) << req->toString();
  const auto* f = docs->ops.at("f")->facetResult();
  ASSERT_NE(f, nullptr) << req->toString();
  const auto& fIds = std::get<luxir::api::ColStr>(f->bucket_ids->kind);
  ASSERT_EQ(2, (int)fIds.v.size()) << req->toString();
  EXPECT_EQ("x", fIds.v[0]);  // x(2), y(1): count desc
  EXPECT_EQ("y", fIds.v[1]);
  const auto& sfArr = std::get<luxir::api::ArrVal>(f->ops.at("sf")->kind);
  ASSERT_EQ(2, (int)sfArr.v.size()) << req->toString();  // one sub-facet per parent bucket
  // bucket x = docs {1,2} -> sub_s {p:1, q:1}
  const auto& sfx = std::get<luxir::api::FacetResult>(sfArr.v[0].kind);
  const auto& sfxIds = std::get<luxir::api::ColStr>(sfx.bucket_ids->kind);
  ASSERT_EQ(2, (int)sfxIds.v.size()) << req->toString();
  EXPECT_EQ("p", sfxIds.v[0]);
  EXPECT_EQ("q", sfxIds.v[1]);
  EXPECT_EQ(1, sfx.counts[0]);
  EXPECT_EQ(1, sfx.counts[1]);
  // bucket y = doc {3} -> sub_s {p:1}
  const auto& sfy = std::get<luxir::api::FacetResult>(sfArr.v[1].kind);
  const auto& sfyIds = std::get<luxir::api::ColStr>(sfy.bucket_ids->kind);
  ASSERT_EQ(1, (int)sfyIds.v.size()) << req->toString();
  EXPECT_EQ("p", sfyIds.v[0]);
  EXPECT_EQ(1, sfy.counts[0]);
}

// Nested string facets over several segments, through each bucket-domain
// construction, feed and inline mode, against a brute-force oracle. With
// metrics, the middle facet keeps its incoming domains for its own result
// children; without, it keeps none.
TEST_F(FacetTest, nestedStringFacetsAcrossSegmentsMatchOracle) {
  struct Row {
    std::string cat;
    std::optional<std::string> sub;
    std::optional<int64_t> value;
    bool selected;
    bool deleted;
  };
  std::vector<Row> rows;
  CollectionHelper helper;
  helper.clear();
  for (int seg = 0; seg < 4; seg++) {
    std::vector<Doc> docs;
    for (int i = seg * 16; i < seg * 16 + 16; i++) {
      // Segments missing a value remap their ords.
      int cat = i * 7 % 5;
      int sub = i * 3 % 4;
      if (seg == 1 && cat == 1) cat = 4;
      if (seg == 2 && sub == 0) sub = 3;
      Row row{"c" + std::to_string(cat), std::nullopt, std::nullopt,
              i % 3 != 0, i == 21};
      Doc doc = flatdoc("id", std::to_string(i), "cat_s", row.cat,
                        "sel_s", row.selected ? "yes" : "no");
      if (i % 11 != 0) {
        row.sub = "s" + std::to_string(sub);
        doc.push_back({"sub_s", *row.sub});
      }
      if (i % 5 != 0) {
        row.value = i;
        doc.push_back({"v_i", (int64_t)i});
      }
      rows.push_back(std::move(row));
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("21", UpdateMessage::COMMIT).success);
  ASSERT_EQ(4u, helper.durableSegmentCount());

  // Count descending, ties by value; map order is value order.
  auto page = [](const std::map<std::string, int64_t>& counts) {
    std::vector<std::pair<std::string, int64_t>> top(counts.begin(), counts.end());
    std::stable_sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
      return a.second > b.second;
    });
    if (top.size() > 3) top.resize(3);
    return top;
  };

  auto check = [&](const api::FacetResult& outer, bool filtered, bool metrics) {
    auto live = [&](const Row& row) {
      return !row.deleted && (!filtered || row.selected);
    };
    std::map<std::string, int64_t> catCounts;
    for (const auto& row : rows) {
      if (live(row)) catCounts[row.cat]++;
    }
    auto cats = page(catCounts);
    ASSERT_EQ(cats, stringFacetRows(outer));
    auto subs = metricValues(outer, "sub");
    ASSERT_EQ(cats.size(), subs.size());
    for (size_t i = 0; i < cats.size(); i++) {
      std::map<std::string, int64_t> subCounts;
      std::map<std::string, std::pair<int64_t, int64_t>> sums;
      for (const auto& row : rows) {
        if (!live(row) || row.cat != cats[i].first || !row.sub) continue;
        subCounts[*row.sub]++;
        if (row.value) {
          sums[*row.sub].first += *row.value;
          sums[*row.sub].second++;
        }
      }
      auto expected = page(subCounts);
      const auto& sub = *subs[i].facetResult();
      ASSERT_EQ(expected, stringFacetRows(sub)) << cats[i].first;
      if (!metrics) continue;
      auto totals = metricValues(sub, "total");
      auto means = metricValues(sub, "mean");
      ASSERT_EQ(expected.size(), totals.size());
      ASSERT_EQ(expected.size(), means.size());
      for (size_t j = 0; j < expected.size(); j++) {
        auto [sum, n] = sums[expected[j].first];
        if (n == 0) {
          EXPECT_TRUE(totals[j].isNull());
          EXPECT_TRUE(means[j].isNull());
        } else {
          EXPECT_EQ(sum, totals[j].asInt());
          EXPECT_DOUBLE_EQ((double)sum / (double)n, means[j].asDouble());
        }
      }
    }
  };

  SearchOverridesGuard guard(forcedFacetBucketDomainSource,
                             forcedFacetFeedStrategy, forcedFacetSubOpInline);
  for (auto source : {FacetBucketDomainSource::POSTINGS,
                      FacetBucketDomainSource::ORD_COLUMN}) {
    for (auto feed : {FacetFeedStrategy::BUCKET_DOMAINS,
                      FacetFeedStrategy::AUTO}) {
      for (auto inlineMode : {FacetSubOpInlineMode::SORT_KEY_ONLY,
                              FacetSubOpInlineMode::ALL}) {
        for (bool filtered : {false, true}) {
          for (bool metrics : {false, true}) {
            SCOPED_TRACE(std::format(
                "source={} feed={} inline={} filtered={} metrics={}",
                (int)source, (int)feed, (int)inlineMode, filtered, metrics));
            forcedFacetBucketDomainSource = source;
            forcedFacetFeedStrategy = feed;
            forcedFacetSubOpInline = inlineMode;
            auto req = localReq(helper.getSearchEngine());
            req->collection("main");
            auto addFacets = [&](auto& cursor) {
              auto& middle = cursor.facet("f", "cat_s").limit(3).mincount(1)
                  .facet("sub", "sub_s").limit(3).mincount(1);
              if (metrics) {
                middle.sum("total", "v_i").avg("mean", "v_i");
              }
            };
            if (filtered) {
              auto& top = req->topDocs("q");
              top.countLimit().matchQuery("sel_s", "yes");
              addFacets(top);
            } else {
              addFacets(*req);
            }
            req->execute(false);
            ASSERT_OK(req);
            check(filtered ? topFacetResult(*req, "q", "f")
                           : rootFacetResult(*req, "f"),
                  filtered, metrics);
          }
        }
      }
    }
  }
}

TEST_F(FacetTest, forcedTopTermsAndBucketDomainFeedMatchColumnPlan) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "1", "cat_s", "a", "sub_s", "x", "metric_i", 10),
      flatdoc("id", "2", "cat_s", "a", "sub_s", "y", "metric_i", 20),
      flatdoc("id", "3", "cat_s", "b", "sub_s", "x", "metric_i", 30),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "4", "cat_s", "a", "sub_s", "x", "metric_i", 40),
      flatdoc("id", "5", "cat_s", "b", "sub_s", "z", "metric_i", 50),
      flatdoc("id", "6", "cat_s", "c", "sub_s", "x", "metric_i", 60),
  }, UpdateMessage::COMMIT).success);

  SearchOverridesGuard guard(forcedFieldFacetStrategy,
                             forcedFacetFeedStrategy);
  auto run = [&](FieldFacetStrategy countStrategy,
                 FacetFeedStrategy feedStrategy) {
    forcedFieldFacetStrategy = countStrategy;
    forcedFacetFeedStrategy = feedStrategy;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& facet = req->facet("f", "cat_s").limit(2);
    facet.avg("avg", "metric_i");
    facet.facet("sub", "sub_s").limit(2);
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return encodeFacetResult(*req, "f");
  };

  auto expected = run(
      FieldFacetStrategy::COLUMN_DOMAIN, FacetFeedStrategy::AUTO);
  EXPECT_EQ(expected, run(
      FieldFacetStrategy::TOP_TERMS, FacetFeedStrategy::AUTO));
  EXPECT_EQ(expected, run(
      FieldFacetStrategy::COLUMN_DOMAIN,
      FacetFeedStrategy::BUCKET_DOMAINS));
  EXPECT_EQ(expected, run(
      FieldFacetStrategy::COLUMN_DOMAIN,
      FacetFeedStrategy::STRING_COLUMN_REPLAY));
}

TEST_F(FacetTest, stringColumnReplayMatchesBucketDomainsAcrossArities) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "1", "parent_s", "middle",
              "parent_ss", vecs("middle", "zulu"),
              "child_s", "blue", "child_ss", vecs("blue", "green"),
              "sel_s", "yes"),
      flatdoc("id", "2", "parent_s", "alpha",
              "parent_ss", vecs("alpha", "middle"), "sel_s", "yes"),
      flatdoc("id", "deleted", "parent_s", "deleted-value",
              "parent_ss", vecs("deleted-value", "zulu"),
              "child_s", "deleted-child",
              "child_ss", vecs("deleted-child", "green"),
              "sel_s", "yes"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "3", "parent_s", "zulu",
              "parent_ss", vecs("alpha", "zulu"),
              "child_s", "amber", "child_ss", vecs("amber", "blue"),
              "sel_s", "yes"),
      flatdoc("id", "4", "parent_s", "middle",
              "parent_ss", vecs("middle"),
              "child_s", "blue", "child_ss", vecs("green"),
              "sel_s", "no"),
      flatdoc("id", "5", "child_s", "orphan",
              "child_ss", vecs("orphan"), "sel_s", "yes"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "6", "parent_s", "alpha",
              "parent_ss", vecs("alpha", "middle"), "sel_s", "yes"),
      flatdoc("id", "7", "sel_s", "yes"),
  }, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("deleted", UpdateMessage::COMMIT).success);

  SearchOverridesGuard guard(forcedFacetFeedStrategy,
                             forcedStrFacetReplaySelector,
                             forcedStrFacetReplayBank);
  auto run = [&](std::string_view parentField, std::string_view childField,
                 bool filtered, FacetFeedStrategy feed,
                 StrFacetReplaySelector selector,
                 StrFacetReplayBankStrategy bank) {
    forcedFacetFeedStrategy = feed;
    forcedStrFacetReplaySelector = selector;
    forcedStrFacetReplayBank = bank;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto addFacet = [&](auto& cursor) {
      auto& parent = cursor.facet("f", parentField).limit(4).mincount(0);
      auto& child = parent.facet("child", childField).limit(4).mincount(0);
      std::get<api::FieldFacet>(child.rawOp().kind).missing = true;
    };
    if (filtered) {
      auto& top = req->topDocs("q");
      top.countLimit().matchQuery("sel_s", "yes");
      addFacet(top);
    } else {
      addFacet(*req);
    }
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const api::FacetResult* result = nullptr;
    if (filtered) {
      const auto* docs = req->docList("q");
      EXPECT_NE(nullptr, docs);
      if (docs != nullptr) result = docs->ops.at("f")->facetResult();
    } else {
      result = req->responses[0]->proto.ops.at("f")->facetResult();
    }
    EXPECT_NE(nullptr, result);
    std::vector<std::byte> encoded;
    if (result != nullptr) {
      EXPECT_TRUE(api::encode(*result, encoded));
    }
    return encoded;
  };

  for (std::string_view parentField : {"parent_s", "parent_ss"}) {
    for (std::string_view childField : {"child_s", "child_ss"}) {
      for (bool filtered : {false, true}) {
        auto expected = run(
            parentField, childField, filtered,
            FacetFeedStrategy::BUCKET_DOMAINS,
            StrFacetReplaySelector::AUTO,
            StrFacetReplayBankStrategy::AUTO);
        EXPECT_EQ(expected, run(
            parentField, childField, filtered,
            FacetFeedStrategy::STRING_COLUMN_REPLAY,
            StrFacetReplaySelector::AUTO,
            StrFacetReplayBankStrategy::AUTO));
        for (auto selector : {StrFacetReplaySelector::DENSE,
                              StrFacetReplaySelector::SPARSE}) {
          for (auto bank : {StrFacetReplayBankStrategy::VECTOR,
                            StrFacetReplayBankStrategy::SKINNY,
                            StrFacetReplayBankStrategy::PACKED_HASH,
                            StrFacetReplayBankStrategy::WIDE_HASH}) {
            EXPECT_EQ(expected, run(
                parentField, childField, filtered,
                FacetFeedStrategy::STRING_COLUMN_REPLAY, selector, bank))
                << parentField << " -> " << childField
                << " filtered=" << filtered
                << " selector=" << (int)selector
                << " bank=" << (int)bank;
          }
        }
      }
    }
  }
}

//
// Comprehensive random faceting test class
//
class RandomFacetTest : public LuxirTest {
protected:
  static constexpr int MERGE_FACTOR = 10;
  static constexpr int NUM_FIELDS = 8;  // we do a linear search on field names in the document, so keep this small.
  static constexpr int PERCENT_PARA = 80;  // percent of the time we do parallel faceting on a single request

  // Field definitions with various characteristics
  struct FieldDef {
    std::string name;
    bool isInt;
    bool isText = false;  // _w text field (single token; modeled like _s)
    bool multiValued;
    int numUniqueValues;
    int maxValuesPerDoc;
    int sparsityPercent;  // 0 = always missing, 100 = always present
    int64_t scale = 1;
    int64_t offset = 0;
  };
  
  // No need for FacetRequest struct anymore - we read the built request directly.

  // The request is built via the OpCursor fluent API; the model reads it back through the
  // non-owning concrete request view (LocalReq::proto, a luxir::api::SearchRequest).
  using ReqOps = luxir::test::OpsMap;  // map_view<string_view, indirect_view<SearchOp>>
  using RespOps = luxir::api::map_view<std::string_view, ::hpp_proto::indirect_view<luxir::api::Val>>;

  // Plain expected-result mirror of the engine's luxir::api facet/doclist output. The model
  // computes these from the built request; verify compares the (non-owning, arena-backed)
  // engine output against them. (The api result types are spans into an arena, so a plain
  // owning mirror is simpler than rebuilding owning api structs.)
  struct ExpFacet {
    bool isRange = false;
    bool intBuckets = false;                              // field facet: int vs string buckets
    std::vector<int64_t> intIds;                          // field facet int buckets
    std::vector<std::string> strIds;                      // field facet string buckets
    std::vector<std::pair<int64_t, int64_t>> rangePairs;  // range facet [lo, hi]
    std::vector<int64_t> counts;
    std::optional<int64_t> missing;
    std::map<std::string, std::vector<double>> avgOps;        // avg op name -> per-bucket avg
    std::map<std::string, std::vector<ExpFacet>> subFacetOps; // sub-facet op name -> per-bucket
  };
  struct ExpVal {
    bool isDocList = false;
    ExpFacet facet;                     // when !isDocList
    int64_t matches = 0;                // when isDocList
    std::map<std::string, ExpVal> ops;  // when isDocList (nested ops)
  };

  // Model to track documents and calculate facets dynamically
  class Model {
    struct ValueRange {
      size_t begin = 0;
      size_t end = 0;
    };

    static constexpr size_t BUILTIN_FIELDS = 3;
    static constexpr size_t MODEL_FIELDS = NUM_FIELDS + BUILTIN_FIELDS;
    std::vector<std::array<ValueRange, MODEL_FIELDS>> valueRanges;
    std::array<std::string, MODEL_FIELDS> fieldNames;
    boost::unordered_flat_map<std::string_view, size_t> fieldOrdinals;

    size_t fieldOrdinal(std::string_view name) const {
      auto it = fieldOrdinals.find(name);
      return it == fieldOrdinals.end() ? MODEL_FIELDS : it->second;
    }

    std::span<const NameVal> values(size_t docIdx, size_t ordinal) const {
      if (ordinal >= MODEL_FIELDS) return {};
      const auto& range = valueRanges[docIdx][ordinal];
      const auto& doc = docs[docIdx];
      return std::span<const NameVal>(doc).subspan(range.begin, range.end - range.begin);
    }

    const FieldVal* findOne(size_t docIdx, size_t ordinal) const {
      auto vals = values(docIdx, ordinal);
      return vals.empty() ? nullptr : &vals.front().val;
    }

  public:
    std::vector<Doc> docs;
    std::vector<char> deleted;  // parallel to docs; deleted docs are not live
    std::vector<int> segmentOf;  // parallel to docs
    std::vector<int> liveDocs;   // by segment; one without any leaves the index, terms included

    explicit Model(const std::vector<FieldDef>& fields) {
      fieldNames[0] = "id";
      fieldNames[1] = "avgval_i";
      fieldNames[2] = "avgval2_i";
      for (size_t i = 0; i < fields.size(); i++) {
        fieldNames[i + BUILTIN_FIELDS] = fields[i].name;
      }
      fieldOrdinals.reserve(MODEL_FIELDS);
      for (size_t i = 0; i < fieldNames.size(); i++) {
        fieldOrdinals.emplace(fieldNames[i], i);
      }
    }

    void addDoc(Doc doc, int segment) {
      docs.push_back(std::move(doc));
      deleted.push_back(0);
      segmentOf.push_back(segment);
      liveDocs.resize((size_t)std::max(segment + 1, (int)liveDocs.size()));
      liveDocs[segment]++;
      auto& ranges = valueRanges.emplace_back();
      const auto& stored = docs.back();
      for (size_t i = 0; i < stored.size(); i++) {
        size_t ordinal = fieldOrdinal(stored[i].name);
        ASSERT_LT(ordinal, ranges.size());
        auto& range = ranges[ordinal];
        if (range.begin == range.end) {
          range.begin = i;
        } else {
          ASSERT_EQ(range.end, i) << "model field values must be contiguous";
        }
        range.end = i + 1;
      }
    }

    void markDeleted(size_t i) {
      deleted[i] = 1;
      liveDocs[segmentOf[i]]--;
    }
    bool isDeleted(size_t i) const { return i < deleted.size() && deleted[i]; }
    const FieldVal* findOne(size_t docIdx, std::string_view name) const {
      return findOne(docIdx, fieldOrdinal(name));
    }

    std::vector<size_t> allDocIndexes() const {
      std::vector<size_t> out;
      out.reserve(docs.size());
      for (size_t i = 0; i < docs.size(); i++) {
        if (!isDeleted(i)) out.push_back(i);  // root domain = live docs
      }
      return out;
    }

    // What a query and the filters beside it match among the live docs.
    std::vector<size_t> matchingDocIndexes(const api::Query& query, std::span<const api::Filter> filters = {}) const {
      auto out = allDocIndexes();
      std::erase_if(out, [&](size_t doc) {
        return !matches(doc, query) || !std::ranges::all_of(filters, [&](const auto& f) { return matches(doc, *f.query); });
      });
      return out;
    }

    bool matches(size_t doc, const api::Query& query) const {
      if (const auto* match = std::get_if<api::Match>(&query.kind)) {
        auto value = std::get<std::string_view>(match->val->kind);
        return std::ranges::any_of(values(doc, fieldOrdinal(match->field)), [&](const NameVal& nv) {
          const auto* text = std::get_if<std::string>(&nv.val);
          return text && *text == value;
        });
      }
      if (const auto* range = std::get_if<api::RangeQuery>(&query.kind)) {
        return std::ranges::any_of(values(doc, fieldOrdinal(range->field)), [&](const NameVal& nv) {
          const auto* number = std::get_if<int64_t>(&nv.val);
          return number && *number >= std::get<int64_t>(range->gte->kind) && *number < std::get<int64_t>(range->lt->kind);
        });
      }
      if (const auto* b = std::get_if<api::BooleanQuery>(&query.kind)) {
        auto hit = [&](const api::Query& clause) { return matches(doc, clause); };
        bool ranksOnly = b->optional.empty() || !b->required.empty() || !b->filter.empty();
        return std::ranges::all_of(b->required, hit) && std::ranges::all_of(b->filter, hit)
            && std::ranges::none_of(b->prohibited, hit)
            && std::ranges::count_if(b->optional, hit) >= std::max<int64_t>(b->min_match, ranksOnly ? 0 : 1);
      }
      EXPECT_TRUE(query.kind.index() == 0 || std::holds_alternative<bool>(query.kind)) << "query not modeled";
      return true;
    }

    // Apply sorting and limits to facet results
    template<typename T>
    std::vector<std::pair<T, int64_t>> sortAndLimitFacets(
        const boost::unordered_flat_map<T, int64_t>& counts,
        int limit,
        int64_t minCount) const {
      
      std::vector<std::pair<T, int64_t>> result;
      for (const auto& [val, count] : counts) {
        if (count >= minCount) {
          result.push_back({val, count});
        }
      }
      
      // Sort by count desc, then value asc
      std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
      });
      
      if (limit >= 0 && result.size() > static_cast<size_t>(limit)) {
        result.resize(limit);
      }
      
      return result;
    }
    
    // Expected results of an ops map: at the root, or under a list. A filter of
    // the list can leave out ops, and an op can narrow its domain or replace it.
    void processOps(const ReqOps& requestOps, std::map<std::string, ExpVal>& responseOps,
                    const std::vector<size_t>& incoming, const api::TopDocs* parent = nullptr) const {
      for (const auto& [opName, op] : requestOps) {
        std::vector<api::Filter> parentFilters;
        if (parent) {
          std::ranges::copy_if(parent->filter, std::back_inserter(parentFilters), [&](const api::Filter& filter) {
            return std::ranges::find(filter.except_ops, opName) == filter.except_ops.end();
          });
        }
        bool leftOut = parent && parentFilters.size() < parent->filter.size();
        auto docs = leftOut ? matchingDocIndexes(*parent->query, parentFilters) : incoming;
        if (const auto& domain = op->domain) {
          if (domain->query) docs = matchingDocIndexes(*domain->query, domain->apply_parent_filters.value_or(false) ? parentFilters : std::span<const api::Filter>());
          std::erase_if(docs, [&](size_t doc) {
            return !std::ranges::all_of(domain->filter, [&](const api::Query& q) { return matches(doc, q); });
          });
        }
        ExpVal& v = responseOps[std::string(opName)];
        if (const auto* facet = std::get_if<api::FieldFacet>(&op->kind)) {
          v.facet = calculateFieldFacet(*facet, docs);
        } else if (const auto* facet = std::get_if<api::RangeFacet>(&op->kind)) {
          v.facet = calculateRangeFacet(*facet, docs);
        } else if (const auto* list = std::get_if<api::TopDocs>(&op->kind)) {
          docs = matchingDocIndexes(*list->query, list->filter);
          v.isDocList = true;
          v.matches = (int64_t)docs.size();
          processOps(list->ops, v.ops, docs, list);
        }
      }
    }

    // Calculate expected facet results for a single field facet
    ExpFacet calculateFieldFacet(const luxir::api::FieldFacet& facetOp,
                                 const std::vector<size_t>& domainDocs) const {
      ExpFacet out;

      std::string fieldName(facetOp.field);
      size_t fieldOrd = fieldOrdinal(fieldName);
      int64_t limit = facetOp.limit.value_or(0);
      bool hasMin = facetOp.mincount.has_value();
      int64_t mincount = hasMin ? std::max<int64_t>(*facetOp.mincount, 1) : 1;
      bool includeMissing = facetOp.missing;

      bool isIntField = fieldName.ends_with("_i") || fieldName.ends_with("_is")
          || fieldName.ends_with("_dt");
      bool showZeros = !isIntField && hasMin && *facetOp.mincount == 0;
      struct AvgOpDef { std::string name; size_t fieldOrd; };
      std::vector<AvgOpDef> avgOps;
      for (const auto& [name, sub] : facetOp.ops) {
        if (auto field = avgExpressionField(*sub)) {
          avgOps.push_back({std::string(name), fieldOrdinal(*field)});
        }
      }
      int sortAvgIdx = -1;
      if (!facetOp.sort.empty()) {
        for (size_t k = 0; k < avgOps.size(); k++) {
          if (avgOps[k].name == facetOp.sort[0].expr) sortAvgIdx = (int)k;
        }
      }
      bool desc = sortAvgIdx >= 0
          && facetOp.sort[0].dir == api::SortSpec_::SortDir::DESC;

      auto calculate = [&]<typename Key>(std::vector<Key>& ids) {
        struct Bucket {
          int64_t count = 0;
          std::vector<size_t> docs;
          std::vector<int64_t> sums;
        };
        std::map<Key, Bucket> buckets;
        if (showZeros) {
          for (size_t d = 0; d < docs.size(); d++) {
            if (liveDocs[segmentOf[d]] == 0) continue;
            for (const auto& nv : values(d, fieldOrd)) {
              if (auto* key = std::get_if<Key>(&nv.val)) buckets[*key];
            }
          }
        }
        int64_t missingCount = 0;
        for (size_t d : domainDocs) {
          auto vals = values(d, fieldOrd);
          if (vals.empty()) missingCount++;
          for (const auto& nv : vals) {
            auto& b = buckets[std::get<Key>(nv.val)];
            b.count++;
            b.docs.push_back(d);
            b.sums.resize(avgOps.size());
            for (size_t k = 0; k < avgOps.size(); k++) {
              b.sums[k] += std::get<int64_t>(*findOne(d, avgOps[k].fieldOrd));
            }
          }
        }
        for (const auto& [key, b] : buckets) {
          if (b.count >= (showZeros ? 0 : mincount)) ids.push_back(key);
        }
        std::sort(ids.begin(), ids.end(), [&](const Key& a, const Key& b) {
          const auto& aa = buckets.at(a);
          const auto& bb = buckets.at(b);
          if (sortAvgIdx >= 0) {
            // A zero-count bucket has no average: it sorts last either way.
            if ((aa.count == 0) != (bb.count == 0)) return bb.count == 0;
            if (aa.count == 0) return a < b;
            double av = (double)aa.sums[sortAvgIdx] / aa.count;
            double bv = (double)bb.sums[sortAvgIdx] / bb.count;
            if (av != bv) return desc ? av > bv : av < bv;
          } else if (aa.count != bb.count) {
            return aa.count > bb.count;
          }
          return a < b;
        });
        if (limit >= 0 && ids.size() > (size_t)limit) ids.resize((size_t)limit);
        if constexpr (std::is_same_v<Key, int64_t>) {
          if (facetOp.selected) {
            for (int64_t pin : std::get<api::ArrInt>(facetOp.selected->kind).v) {
              if (fieldName.ends_with("_dt")
                  && (pin < datetime_detail::kMinEpochMs || pin > datetime_detail::kMaxEpochMs)) continue;
              if (std::ranges::find(ids, pin) == ids.end()) ids.push_back(pin);
            }
          }
        }
        for (const auto& key : ids) {
          const auto& b = buckets[key];
          out.counts.push_back(b.count);
          for (size_t k = 0; k < avgOps.size(); k++) {
            out.avgOps[avgOps[k].name].push_back(b.count == 0
                ? std::numeric_limits<double>::quiet_NaN()
                : (double)b.sums[k] / b.count);
          }
          for (const auto& [name, sub] : facetOp.ops) {
            if (auto* nested = std::get_if<api::FieldFacet>(&sub->kind)) {
              out.subFacetOps[std::string(name)].push_back(
                  calculateFieldFacet(*nested, b.docs));
            }
          }
        }
        if (includeMissing) out.missing = missingCount;
      };
      out.intBuckets = isIntField;
      if (isIntField) calculate(out.intIds);
      else calculate(out.strIds);

      return out;
    }

    // Expected result for an int range facet. Buckets are dense and in
    // bucket order; out-of-range values are dropped (not missing);
    // missing = domain docs with no int value for the field.
    ExpFacet calculateRangeFacet(const luxir::api::RangeFacet& rf,
                                 const std::vector<size_t>& domainDocs) const {
      ExpFacet out;
      out.isRange = true;
      std::string fieldName(rf.field);
      size_t fieldOrd = fieldOrdinal(fieldName);
      int64_t start = std::get<int64_t>((*rf.start).kind);
      int64_t end = std::get<int64_t>((*rf.end).kind);
      int64_t gap = std::get<int64_t>(
          std::get<luxir::api::Val>(rf.gap_kind).kind);
      int64_t minCount = rf.mincount.value_or(0);

      int64_t bucketCount = (end - start) / gap + ((end - start) % gap != 0);
      std::vector<int64_t> bucketCounts((size_t)bucketCount, 0);
      int64_t missingCount = 0;
      for (auto docIdx : domainDocs) {
        bool hasField = false;
        std::set<size_t> buckets;
        for (const auto& nv : values(docIdx, fieldOrd)) {
          if (auto* iv = std::get_if<int64_t>(&nv.val)) {
            hasField = true;
            int64_t v = *iv;
            if (v < start || v >= end) continue;  // out of range -> dropped
            buckets.insert((size_t)((v - start) / gap));
          }
        }
        if (!hasField) missingCount++;
        for (size_t bucket : buckets) bucketCounts[bucket]++;
      }
      for (int64_t k = 0; k < bucketCount; k++) {
        int64_t count = bucketCounts[(size_t)k];
        if (count < minCount) continue;
        out.rangePairs.push_back({start + k * gap, std::min(start + (k + 1) * gap, end)});
        out.counts.push_back(count);
      }
      if (rf.missing) out.missing = missingCount;
      return out;
    }
  };

  // Build index with random data using parallel segment construction
  void buildRandomIndex(CollectionHelper& helper, Model& model, Rng& rng,
                       const std::vector<FieldDef>& fields,
                       int maxSegments = MERGE_FACTOR-1, int maxDocsPerSegment = 100) {
    helper.clear();

    SchemaBuilder b;
    for (const auto& field : fields) {
      if (!field.isInt) continue;
      auto& def = b.field(field.name);
      def.type = field.name.ends_with("_dt") ? api::FieldDef::FieldClass::DATE
                                             : api::FieldDef::FieldClass::INT;
      def.index = api::FieldDef::IndexMode::RANGE;
      def.multi = (field.multiValued) ? api::FieldDef::MultiMode::DEFAULT : api::FieldDef::MultiMode::SINGLE;
    }
    b.set(helper.collection());
    
    // Random number of segments
    int numSegments = rng.rint(1, std::min(maxSegments, MERGE_FACTOR));  // below maxSegments
    

    
    // Get index writer for parallel segment building
    auto iw = helper.getIndexWriter();
    
    // Pre-obtain inverters for parallel processing
    std::vector<Inverter*> inverters;
    inverters.reserve(numSegments);
    for (int i = 0; i < numSegments; i++) {
      inverters.push_back(&iw->obtainInverter());
    }
    
    // Track documents for the model
    std::vector<std::vector<Doc>> segmentDocs(numSegments);
    
    // Get a single seed for all segments (don't call rng() inside parallel tasks)
    uint64_t baseSeed = rng();
    
    // Build segments in parallel using TBB
    tbb::task_group tg;
    for (int segNum = 0; segNum < numSegments; segNum++) {
      tg.run([&, segNum, baseSeed]() {
        Rng segRng(baseSeed + segNum);  // Deterministic seed per segment

        // Pre-calculate which fields should exist in all documents in this segment (5% chance per field)
        // and which fields should not exist at all in this segment (5% chance per field)
        boost::container::small_vector<uint8_t,8> fieldExists(fields.size());
        for (size_t i = 0; i < fields.size(); i++) {
          fieldExists[i] = segRng.rint(100);
        }

        Inverter& inverter = *inverters[segNum];

        // Random number of documents per segment
        int segDocCount = segRng.rint(1, maxDocsPerSegment);
        
        // get IndexHandlers for the fields that exist in this segment
        auto* idHandler = &inverter.getIndexHandler("id");
        // Dedicated avg-targets: single-valued ints, indexed for EVERY doc in
        // every segment so an avg() sub-op never sees an empty bucket. Two of
        // them test multiple
        // simultaneous avg sub-ops on different fields.
        auto* avgHandler = &inverter.getIndexHandler("avgval_i");
        auto* avgHandler2 = &inverter.getIndexHandler("avgval2_i");
        boost::container::small_vector<Inverter::InputHandler*,8> handlers(fields.size());
        for (size_t i = 0; i < fields.size(); i++) {
          if (fieldExists[i] < 5) {
            continue; // Field does not exist in this segment
          }
          handlers[i] = &inverter.getIndexHandler(fields[i].name);
        }
        
        for (int docIdx = 0; docIdx < segDocCount; docIdx++) {
          Doc doc;
          int64_t docId = segNum * 100000 + docIdx;
          doc.push_back({"id", std::to_string(docId)});
          
          inverter.startDoc();
          idHandler->index(inverter, std::to_string(docId));

          // Always-present avg targets (see avgHandler above).
          int64_t avgv = segRng.rint(1000);
          avgHandler->index(inverter, avgv);
          doc.push_back({"avgval_i", avgv});
          int64_t avgv2 = segRng.rint(1000);
          avgHandler2->index(inverter, avgv2);
          doc.push_back({"avgval2_i", avgv2});

          // Add random field values
          for (size_t fieldIdx = 0; fieldIdx < fields.size(); fieldIdx++) {
            const auto& field = fields[fieldIdx];

            if (fieldExists[fieldIdx] < 5) {
              continue;
            }

            // most of the time do a normal sparsity check
            if (fieldExists[fieldIdx] < 95 && !(segRng.rint(100) < field.sparsityPercent)) {
              continue;
            }

            if (field.isInt) {
              if (field.multiValued) {
                int count = segRng.rint(1, field.maxValuesPerDoc + 1);
                auto vals = sampleDistinctInts(segRng, field.numUniqueValues, count);
                for (auto& val : vals) val = val * field.scale + field.offset;
                handlers[fieldIdx]->index(inverter, std::span<const int64_t>(vals.data(), vals.size()));
                for (auto val : vals) {
                  doc.push_back({field.name, val});
                }
              } else {
                int64_t val = segRng.rint(field.numUniqueValues) * field.scale + field.offset;
                handlers[fieldIdx]->index(inverter, val);
                doc.push_back({field.name, val});
              }
            }
            else {
              if (field.multiValued) {
                int count = segRng.rint(1, field.maxValuesPerDoc + 1);
                auto ords = sampleDistinctInts(segRng, field.numUniqueValues, count);
                std::vector<std::string> vals;
                std::vector<std::string_view> views;
                vals.reserve(ords.size());
                views.reserve(ords.size());
                for (auto ord : ords) {
                  vals.push_back("v" + std::to_string(ord));
                }
                for (auto& val : vals) {
                  views.push_back(val);
                }
                handlers[fieldIdx]->index(inverter, std::span<std::string_view>(views.data(), views.size()));
                for (auto& val : vals) {
                  doc.push_back({field.name, val});
                }
              } else {
                // Text has common words, so that a filter can be rarer than what is ranked.
                int values = field.isText ? 1 + segRng.rint(field.numUniqueValues) : field.numUniqueValues;
                std::string val = "v" + std::to_string(segRng.rint(values));
                handlers[fieldIdx]->index(inverter, val);
                doc.push_back({field.name, val});
              }
            }

          }
          
          inverter.finishDoc();
          segmentDocs[segNum].push_back(std::move(doc));
        }
        
        iw->releaseInverter(inverter, true);  // Request immediate flush
      });
    }
    tg.wait();
    
    // Add all documents to the model
    for (int segNum = 0; segNum < numSegments; segNum++) {
      for (auto& doc : segmentDocs[segNum]) model.addDoc(std::move(doc), segNum);
    }

    helper.commit();
  }
  
  static std::vector<int64_t> sampleDistinctInts(Rng& rng, int max, int count) {
    std::vector<int64_t> vals;
    vals.reserve(count);
    while ((int)vals.size() < count) {
      int64_t val = rng.rint(max);
      bool exists = false;
      for (auto existing : vals) {
        if (existing == val) {
          exists = true;
          break;
        }
      }
      if (!exists) {
        vals.push_back(val);
      }
    }
    return vals;
  }

  // A range of numbers, or a value of a string field or any of a few. Low values
  // are picked more often. Of several values in a field, ANY can match.
  static api::Query randomClause(Rng& rng, std::pmr::memory_resource& mr, const std::vector<FieldDef>& fields) {
    auto term = [&]() {
      const FieldDef* field;
      do field = &fields[rng.rint((int)fields.size())]; while (field->isInt);
      return qb::match(mr, field->name, "v" + std::to_string(rng.rint(1 + rng.rint(field->numUniqueValues))));
    };
    int kind = rng.rint(100);
    if (kind < 60) return term();
    if (kind < 80) {
      int64_t from = rng.rint(1000);
      return qb::range(mr, "avgval_i", qb::valI64(mr, from), nullptr, nullptr, qb::valI64(mr, from + 1 + rng.rint(1000)));
    }
    std::vector<api::Query> any;
    for (int i = 2 + rng.rint(3); i > 0; i--) any.push_back(term());
    return qb::boolean(mr, {}, any);
  }

  // The domain of the facets: a few conditions, each in a random place that can
  // state it, and beside them no hits, sorted hits or hits ranked by score. How a
  // domain is found depends on all of that, what is in it only on the conditions.
  static void makeRandomDomain(Rng& rng, OpCursor& cur, const std::vector<FieldDef>& fields) {
    auto& mr = cur.mr();
    std::vector<std::string_view> ops;
    for (const auto& [name, op] : std::get<api::TopDocs>(cur.rawOp().kind).ops) ops.push_back(name);
    std::vector<api::Query> required, optional, prohibited, filter;
    std::set<std::string> votes;  // the engine gives a repeated optional clause one vote
    for (int i = rng.rint(5); i > 0; i--) {
      auto clause = randomClause(rng, mr, fields);
      int place = rng.rint(100);
      if (place < 40) required.push_back(clause);
      else if (place < 60) filter.push_back(clause);
      else if (place < 75) {
        if (ops.empty() || rng.rbool()) cur.filter(clause);
        else cur.filter(clause, {ops[rng.rint(ops.size())]});
      }
      else if (place < 85) prohibited.push_back(clause);
      else {
        std::string vote;
        EXPECT_TRUE(api::write_json(clause, vote));
        if (votes.insert(vote).second) optional.push_back(clause);
      }
    }
    size_t clauses = required.size() + optional.size() + prohibited.size() + filter.size();
    if (clauses == 0) cur.allQuery();
    else if (clauses == 1 && required.size() == 1) cur.rawQuery() = required[0];
    else cur.rawQuery() = qb::boolean(mr, required, optional, prohibited, filter, rng.rint((int)optional.size() + 1));
    cur.limit(std::array{0, 1, 10}[rng.rint(3)]).getScores(rng.rbool());
    if (rng.rint(100) < 20) qb::sort(cur, "avgval_i", rng.rbool() ? qb::DESC : qb::ASC);
  }

  // Random int range facet (start may be negative, end may exceed the value
  // range, gap may not divide evenly -> exercises out-of-range and partial
  // buckets). Float/double remain unsupported in this stage.
  // `cur` is the RangeFacet cursor (its field is already set).
  static void generateRandomRangeFacet(Rng& rng, OpCursor& cur, const FieldDef& field) {
    int n = field.numUniqueValues;
    int64_t start = field.offset + (int64_t)rng.rint(std::max(3, n / 2 + 3)) - 2;
    int64_t end = start + 1 + rng.rint(n + 4);                      // > start
    int64_t gap = 1 + rng.rint(std::max(1, n / 3));                 // >= 1
    cur.range(start, end, gap);
    int mc = rng.rint(3);
    if (mc != 0) cur.mincount(mc - 1);
    std::get<luxir::api::RangeFacet>(cur.rawOp().kind).missing = rng.rbool();
  }

  // Add a facet op for `field` under `parent` as `name`: an int field becomes a
  // range facet ~40% of the time, else a field facet. `parent` is a LocalReq
  // (root) or an OpCursor (a top_docs query); both expose facet()/rangeFacet().
  template <class Parent>
  static void addFacetOp(Rng& rng, Parent& parent,
                         const std::string& name, const FieldDef& field,
                         const std::vector<FieldDef>& allFields) {
    bool range = field.isInt && !field.name.ends_with("_dt") && field.scale == 1 && rng.rint(100) < 40;
    auto& cur = range ? parent.rangeFacet(name, field.name) : parent.facet(name, field.name);
    if (range) generateRandomRangeFacet(rng, cur, field);
    else generateRandomFacet(rng, cur, field, allFields);
    if (rng.rint(100) < 20) {
      auto& domain = cur.rawOp().domain.emplace();
      if (rng.rint(3) == 0) {
        std::span<const api::Query> query;
        *api::build::allocArray(query, 1, cur.mr()) = randomClause(rng, cur.mr(), allFields);
        domain.query = query.data();
        if constexpr (std::is_same_v<Parent, OpCursor>) domain.apply_parent_filters = rng.rbool();
      }
      std::vector<api::Query> filter;
      for (int i = rng.rint(3); i > 0; i--) filter.push_back(randomClause(rng, cur.mr(), allFields));
      qb::setSpan(domain.filter, cur.mr(), filter);
    }
  }

  // Generate a random facet configuration onto the FieldFacet cursor (its field
  // is already set). depth>0 is a sub-facet (no further sub-ops, and no
  // mincount=0, to bound the space).
  static void generateRandomFacet(Rng& rng, OpCursor& cur, const FieldDef& field,
                                  const std::vector<FieldDef>& allFields, int depth = 0) {
    // Random limit - avoid problematic edge cases for now
    int limitChoice = rng.rint(5);
    if (limitChoice == 0) {
      cur.limit(-1);  // No limit
    } else if (limitChoice == 1) {
      cur.limit(1);  // Exactly 1 result
    } else if (limitChoice == 2) {
      cur.limit(5);  // Small limit
    } else if (limitChoice == 3) {
      cur.limit(20);  // Medium limit
    } else {
      cur.limit(rng.rint(1, 50));  // Random limit
    }
    auto& ff = std::get<luxir::api::FieldFacet>(cur.rawOp().kind);
    // Random mincount. Leaving it unset is distinct from explicit 0.
    int mincountChoice = rng.rint(field.isInt ? 4 : 5);
    if (mincountChoice == 0) {
      // unset: parser maps this to minCount=-1, effective min 1
    } else if (!field.isInt && depth == 0 && mincountChoice == 1) {
      cur.mincount(0);  // string/id facets support zero-count buckets (top-level only)
    } else if (mincountChoice == 2) {
      cur.mincount(2);
    } else if (mincountChoice == 3) {
      cur.mincount(5);
    } else {
      cur.mincount(1 + rng.rint(3));
    }

    // Random missing
    ff.missing = rng.rbool();

    // Field facets share metrics and bucket children. Metrics
    // also run on nested facets; only another level of facets is suppressed.
    bool wantAvg = rng.rint(100) < 45;
    bool wantSubFacet = depth == 0 && rng.rint(100) < 25;
    if (wantAvg) {
      cur.avg("av", "avgval_i");
      bool twoAvgs = rng.rbool();
      if (twoAvgs) cur.avg("av2", "avgval2_i");
      if (rng.rint(100) < 50) {  // sort by one of the avgs (at most one sort field)
        std::string_view sortField = (twoAvgs && rng.rbool()) ? "av2" : "av";
        qb::sort(cur, sortField, rng.rbool() ? qb::DESC : qb::ASC);
      }
    }
    if (wantSubFacet) {
      const auto& sf = allFields[rng.rint((int)allFields.size())];
      generateRandomFacet(rng, cur.facet("sf", sf.name), sf, allFields, depth + 1);
    }
  }

public:
  void runRandomTest(int numIndexes = 20, int requestsPerIndex = 20, 
                     int maxSegments = MERGE_FACTOR-1, int maxDocsPerSegment = 250) {
    
    for (int iteration = 0; iteration < numIndexes; iteration++) {
      CollectionHelper helper;
      
      // Generate random field definitions for this iteration
      std::vector<FieldDef> fields;
      for (int i = 0; i < NUM_FIELDS; i++) {
        FieldDef field;
        int kind = i % 5;
        if (kind == 0) {
          field.name = "field" + std::to_string(i) + "_i";
          field.isInt = true;
          field.multiValued = false;
        } else if (kind == 1) {
          field.name = "field" + std::to_string(i) + "_s";
          field.isInt = false;
          field.multiValued = false;
        } else if (kind == 2) {
          field.name = "field" + std::to_string(i) + "_is";
          field.isInt = true;
          field.multiValued = true;
        } else if (kind == 3) {
          field.name = "field" + std::to_string(i) + "_ss";
          field.isInt = false;
          field.multiValued = true;
        } else {
          // text field, single token per doc (modeled like a single-valued _s).
          field.name = "field" + std::to_string(i) + "_w";
          field.isInt = false;
          field.isText = true;
          field.multiValued = false;
        }
        if (i == 5) field.name = "field5_dt";
        if (field.isInt) {
          field.scale = i >= 5 ? 1000003 : 1;
          field.offset = i == 5 ? 1700000000000 : -500;
        }
        field.maxValuesPerDoc = field.multiValued ? 2 + rng.rint(3) : 1;
        int cardClass = i % 3;
        if (cardClass == 0) {
          field.numUniqueValues = 3 + rng.rint(8);
          field.sparsityPercent = 70 + rng.rint(30);
        } else if (cardClass == 1) {
          field.numUniqueValues = 20 + rng.rint(80);
          field.sparsityPercent = 35 + rng.rint(60);
        } else {
          field.numUniqueValues = 300 + rng.rint(1200);
          field.sparsityPercent = 20 + rng.rint(50);
        }
        field.numUniqueValues = std::max(field.numUniqueValues, field.maxValuesPerDoc);
        fields.push_back(field);
      }

      Model model(fields);
      
      // Build index with parallel segment construction. Every other index has
      // fewer segments, large enough to be counted by whole windows of docs.
      bool large = iteration % 2 == 1;
      buildRandomIndex(helper, model, rng, fields, large ? 3 : maxSegments, large ? 3 * DocsEnumMeta::L1_DOCS : maxDocsPerSegment);

      // On ~half the indexes, delete a random subset of docs so facet domains
      // are live-filtered (non-null liveDocs at root, intersected under queries).
      // Now and then that takes a whole segment.
      if (rng.rint(100) < 50) {
        std::vector<std::string> toDelete;
        int percent = 0;
        for (size_t d = 0; d < model.docs.size(); d++) {
          if (d == 0 || model.segmentOf[d] != model.segmentOf[d - 1]) percent = rng.rint(10) == 0 ? 100 : 15;
          if (rng.rint(100) < percent) {
            if (auto* id = model.findOne(d, "id"))
              if (auto* s = std::get_if<std::string>(id)) {
                toDelete.push_back(*s);
                model.markDeleted(d);
              }
          }
        }
        if (!toDelete.empty()) helper.deleteByIds(toDelete, UpdateMessage::COMMIT);
      }

      // Run multiple random facet tests on this index in parallel
      int numParallelTests = requestsPerIndex;
      uint64_t requestSeed = rng();
      
      // Run tests in parallel using TBB
      tbb::parallel_for(tbb::blocked_range<int>(0, numParallelTests),
        [&](const tbb::blocked_range<int>& range) {
          for (int testNum = range.begin(); testNum != range.end(); ++testNum) {
            Rng localRng(requestSeed + testNum);  // the same request whichever thread runs it
            auto req = localReq(luxirNode->getSearchEngine());
            req->collection("main");

            // Issue several top_docs queries (each its own domain) per request and
            // facet a random subset of fields under each, so the SAME field is often
            // faceted under several different domains in one request.  This amortizes
            // the expensive index build over many cheap facet computations and
            // stresses the concurrent merge/completion paths.
            int numQueries = 1 + localRng.rint(3);  // 1..3
            for (int qi = 0; qi < numQueries; qi++) {
              auto& topDocs = req->topDocs("q" + std::to_string(qi));
              topDocs.countLimit();
              // Which docs they are, not only how many.
              if (localRng.rint(100) < 10) topDocs.facet("ids", "id").limit(-1);
              for (size_t f = 0; f < fields.size(); f++) {
                if (localRng.rint(100) < 70) {
                  addFacetOp(localRng, topDocs, "f" + std::to_string(f), fields[f], fields);
                }
              }
              makeRandomDomain(localRng, topDocs, fields);
            }
            // Occasionally also facet at the root (whole-index / livedocs domain).
            if (localRng.rint(100) < 20) {
              for (size_t f = 0; f < fields.size(); f++) {
                if (localRng.rint(100) < 50) {
                  addFacetOp(localRng, *req, "rf" + std::to_string(f), fields[f], fields);
                }
              }
            }

            // An isolated selection container leaves this facet's domain
            // unchanged by its own pins, including one absent value.
            const auto& pinField = fields[(testNum % 2) == 0 ? 0 : 5];
            auto& pins = req->topDocs("pins").allQuery().limit(0)
                .facet("f", pinField.name);
            generateRandomFacet(localRng, pins, pinField, fields);
            pins.avg("pinned_avg", "avgval_i");
            std::array<int64_t, 2> selected{
                pinField.offset + localRng.rint(pinField.numUniqueValues) * pinField.scale,
                std::numeric_limits<int64_t>::max()};
            setSelected(pins, selected);

            // Execute the request
            req->testForcePrepare = localRng.rint(100) < 20;
            bool para = (localRng.rint(100) < PERCENT_PARA);
            std::string json;
            ASSERT_TRUE(api::write_json(req->proto, json));
            // Every message ends with this. A SCOPED_TRACE would leak in a worker thread.
            std::string repeat = fmt::format("--gtest_random_seed={} index {} request {}: {}\n",
                                             testing::UnitTest::GetInstance()->random_seed(), iteration, testNum, json);
            req->execute(para);

            ASSERT_EQ(1u, req->responses.size()) << repeat;

            // Verify facet results
            const auto& response = req->responses[0]->proto;

            // Calculate expected results for all operations (read back from the
            // built request view) into a plain expected-result map.
            std::map<std::string, ExpVal> expected;
            model.processOps(req->proto.ops, expected, model.allDocIndexes());

            // Compare one facet result (buckets + counts + missing) against the model.
            std::function<void(const std::string&, const luxir::api::FieldFacet&,
                               const luxir::api::FacetResult&, const ExpFacet&)> verifyOneFacet =
              [&](const std::string& ctx, const luxir::api::FieldFacet& ff,
                  const luxir::api::FacetResult& actual, const ExpFacet& expected) {
              if (expected.intBuckets) {
                ASSERT_TRUE(actual.bucket_ids && std::holds_alternative<luxir::api::ColInt>(actual.bucket_ids->kind)) << "expected int buckets: " << ctx << "\n" << req->toString();
                const auto& a = std::get<luxir::api::ColInt>(actual.bucket_ids->kind);
                ASSERT_EQ(a.v.size(), expected.intIds.size()) << "bucket count: " << ctx << "\n" << req->toString();
                for (int i = 0; i < (int)a.v.size(); i++) EXPECT_EQ(a.v[i], expected.intIds[i]) << "bucket " << i << " value: " << ctx;
              } else {
                ASSERT_TRUE(actual.bucket_ids && std::holds_alternative<luxir::api::ColStr>(actual.bucket_ids->kind)) << "expected string buckets: " << ctx << "\n" << req->toString();
                const auto& a = std::get<luxir::api::ColStr>(actual.bucket_ids->kind);
                ASSERT_EQ(a.v.size(), expected.strIds.size()) << "bucket count: " << ctx << "\n" << req->toString();
                for (int i = 0; i < (int)a.v.size(); i++) EXPECT_EQ(a.v[i], expected.strIds[i]) << "bucket " << i << " value: " << ctx;
              }
              ASSERT_EQ(actual.counts.size(), expected.counts.size()) << "counts size: " << ctx;
              for (int i = 0; i < (int)expected.counts.size(); i++)
                EXPECT_EQ(actual.counts[i], expected.counts[i]) << "count " << i << ": " << ctx;
              if (ff.missing) { EXPECT_EQ(actual.missing.value_or(0), expected.missing.value_or(0)) << "missing: " << ctx; }
              // avg() sub-op result: one typed Val per returned bucket.
              for (const auto& [opName, subPtr] : ff.ops) {
                const auto& sub = *subPtr;
                if (avgExpressionField(sub)) {
                  // Empty facets emit no sub-op result (model omits it too).
                  if (!expected.avgOps.contains(std::string(opName))) continue;
                  ASSERT_TRUE(actual.ops.contains(opName)) << "actual avg missing: " << ctx << "\n" << req->toString();
                  const auto& aArr = std::get<luxir::api::ArrVal>(actual.ops.at(opName)->kind);
                  const auto& eArr = expected.avgOps.at(std::string(opName));
                  ASSERT_EQ(aArr.v.size(), eArr.size()) << "avg arr size: " << ctx << "\n" << req->toString();
                  for (int i = 0; i < (int)eArr.size(); i++) {
                    if (std::isnan(eArr[i])) EXPECT_TRUE(aArr.v[i].isNull()) << ctx;
                    else EXPECT_DOUBLE_EQ(aArr.v[i].asDouble(), eArr[i]) << "avg[" << i << "]: " << ctx;
                  }
                }
              }
              // Nested sub-facet results: ops[name].arr.v[i].facet, one per bucket.
              for (const auto& [opName, subPtr] : ff.ops) {
                const auto& sub = *subPtr;
                if (!std::holds_alternative<luxir::api::FieldFacet>(sub.kind)) continue;
                if (!expected.subFacetOps.contains(std::string(opName))) continue;  // empty parent -> no sub-op
                ASSERT_TRUE(actual.ops.contains(opName)) << "actual sub-facet missing: " << ctx << "\n" << req->toString();
                const auto& aArr = std::get<luxir::api::ArrVal>(actual.ops.at(opName)->kind);
                const auto& eArr = expected.subFacetOps.at(std::string(opName));
                ASSERT_EQ(aArr.v.size(), eArr.size()) << "sub-facet arr size: " << ctx << "\n" << req->toString();
                for (int i = 0; i < (int)eArr.size(); i++)
                  verifyOneFacet(ctx + "/" + std::string(opName) + "[" + std::to_string(i) + "]",
                                 std::get<luxir::api::FieldFacet>(sub.kind),
                                 std::get<luxir::api::FacetResult>(aArr.v[i].kind),
                                 eArr[i]);
              }
            };

            // Walk the request ops and verify every facet at its path: root facets,
            // facets under each top_docs query, and (recursively) deeper nesting.
            std::function<void(const ReqOps&, const RespOps&, const std::map<std::string, ExpVal>&, const std::string&)> verifyOps =
              [&](const ReqOps& reqOps, const RespOps& actualOps, const std::map<std::string, ExpVal>& expectedOps, const std::string& path) {
                for (const auto& [name, opPtr] : reqOps) {
                  const auto& op = *opPtr;
                  std::string nameStr(name);
                  if (std::holds_alternative<luxir::api::FieldFacet>(op.kind)) {
                    std::string ctx = path + nameStr + " (field " + std::string(std::get<luxir::api::FieldFacet>(op.kind).field) + ")";
                    ASSERT_TRUE(expectedOps.contains(nameStr) && !expectedOps.at(nameStr).isDocList) << "expected facet missing: " << ctx;
                    ASSERT_TRUE(actualOps.contains(name) && actualOps.at(name)->facetResult())
                      << "actual facet missing: " << ctx << "\n" << req->toString();
                    verifyOneFacet(ctx, std::get<luxir::api::FieldFacet>(op.kind),
                                   *actualOps.at(name)->facetResult(),
                                   expectedOps.at(nameStr).facet);
                  } else if (std::holds_alternative<luxir::api::RangeFacet>(op.kind)) {
                    std::string ctx = path + nameStr + " (range " + std::string(std::get<luxir::api::RangeFacet>(op.kind).field) + ")";
                    ASSERT_TRUE(expectedOps.contains(nameStr) && !expectedOps.at(nameStr).isDocList) << "expected range missing: " << ctx;
                    ASSERT_TRUE(actualOps.contains(name) && actualOps.at(name)->facetResult())
                      << "actual range missing: " << ctx << "\n" << req->toString();
                    const auto& af = *actualOps.at(name)->facetResult();
                    const auto& ef = expectedOps.at(nameStr).facet;
                    const auto& ab = std::get<luxir::api::ArrArrInt>(af.bucket_ids->kind);
                    ASSERT_EQ(ab.v.size(), ef.rangePairs.size()) << "range bucket count: " << ctx << "\n" << req->toString();
                    for (int i = 0; i < (int)ef.rangePairs.size(); i++) {
                      ASSERT_EQ(2, (int)ab.v[i].v.size()) << ctx;
                      EXPECT_EQ(ef.rangePairs[i].first, ab.v[i].v[0]) << "range[" << i << "] lo: " << ctx;
                      EXPECT_EQ(ef.rangePairs[i].second, ab.v[i].v[1]) << "range[" << i << "] hi: " << ctx;
                    }
                    ASSERT_EQ(af.counts.size(), ef.counts.size()) << "range counts size: " << ctx;
                    for (int i = 0; i < (int)ef.counts.size(); i++)
                      EXPECT_EQ(af.counts[i], ef.counts[i]) << "range count " << i << ": " << ctx;
                    if (std::get<luxir::api::RangeFacet>(op.kind).missing) { EXPECT_EQ(af.missing.value_or(0), ef.missing.value_or(0)) << "range missing: " << ctx; }
                  } else if (const auto* topDocs = std::get_if<luxir::api::TopDocs>(&op.kind)) {
                    ASSERT_TRUE(actualOps.contains(name) && actualOps.at(name)->docList()) << "actual docs missing: " << path + nameStr << "\n" << req->toString();
                    ASSERT_TRUE(expectedOps.contains(nameStr) && expectedOps.at(nameStr).isDocList) << "expected docs missing: " << path + nameStr;
                    const auto& docs = *actualOps.at(name)->docList();
                    int64_t matches = expectedOps.at(nameStr).matches;
                    if (topDocs->count_limit) {
                      EXPECT_EQ(matches, docs.found.value_or(-1)) << path + nameStr << "\n" << req->toString();
                    }
                    EXPECT_EQ(std::min(matches, topDocs->limit.value()), (int64_t)docs.row_count) << path + nameStr << "\n" << req->toString();
                    verifyOps(topDocs->ops, docs.ops,
                              expectedOps.at(nameStr).ops, path + nameStr + "/");
                  }
                }
              };
            verifyOps(req->proto.ops, response.ops, expected, repeat);
          }  // end of for loop in lambda
        });  // end of parallel_for

    }  // end of iteration loop
  }  // end of runRandomTest
};


TEST_F(RandomFacetTest, randomFaceting) {
  // Index build dominates cost, so amortize it: fewer indexes, many more
  // requests, each issuing several queries x a facet per field (many facet
  // computations, the same field faceted under multiple domains). Indexes and
  // requests are independent work dimensions, so scale each by sqrt(effort).
  SearchOverridesGuard guard(forcedFieldFacetStrategy);
  for (FieldFacetStrategy strategy : {
      FieldFacetStrategy::AUTO,
      FieldFacetStrategy::TOP_TERMS,
      FieldFacetStrategy::COLUMN_DOMAIN,
      FieldFacetStrategy::COLUMN_COMPLEMENT,
      FieldFacetStrategy::TERM_DRIVEN}) {
    forcedFieldFacetStrategy = strategy;
    runRandomTest(
        (int)scaleTestDimension(2, 2),
        (int)scaleTestDimension(100, 2));
  }
}

TEST_F(FacetTest, selectedFacetsRefineSidewaysWithUnionBuckets) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "price_i", 50),
    flatdoc("id", "2", "brand_s", "acme", "price_i", 150),
    flatdoc("id", "3", "brand_s", "globex", "price_i", 50),
    flatdoc("id", "4", "brand_s", "globex", "price_i", 250),
    flatdoc("id", "5", "brand_s", "initech", "price_i", 50),
    flatdoc("id", "6", "brand_s", "initech", "price_i", 150),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"json({"ops":{"q":{"top_docs":{
    "limit":0,"count_limit":-1,
    "ops":{
      "brands":{"field_facet":{"field":"brand_s","limit":1,
        "mincount":1,"selected":["acme","globex"],
        "ops":{"avg_price":"avg(price_i)"}}},
      "prices":{"range_facet":{"field":"price_i","start":0,"end":300,
        "gap":100,"mincount":2,"selected":[0,100]}}
    }}}}})json", req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(3, req->getMatchCount());

  const auto& brands = topFacetResult(*req, "q", "brands");
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"acme", 2}, {"globex", 1}}),
            stringFacetRows(brands));
  auto averages = metricValues(brands, "avg_price");
  ASSERT_EQ(2u, averages.size());
  EXPECT_DOUBLE_EQ(100.0, averages[0].asDouble());
  EXPECT_DOUBLE_EQ(50.0, averages[1].asDouble());

  const auto& prices = topFacetResult(*req, "q", "prices");
  std::array<std::pair<int64_t, int64_t>, 2> bounds{{{0, 100}, {100, 200}}};
  std::array<int64_t, 2> counts{{2, 1}};
  expectRangeResult(prices, bounds, counts, -1);
}

TEST_F(FacetTest, selectedAnyComposesPerValueCacheEntries) {
  CollectionHelper helper;
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{
      .minSegmentDocs = 0,
      .admissionThreshold = 1,
  });
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "color_s", "red"),
    flatdoc("id", "2", "brand_s", "acme", "color_s", "blue"),
    flatdoc("id", "3", "brand_s", "acme", "color_s", "green"),
    flatdoc("id", "4", "brand_s", "beta", "color_s", "red"),
    flatdoc("id", "5", "brand_s", "beta", "color_s", "blue"),
    flatdoc("id", "6", "brand_s", "beta", "color_s", "green"),
  }, UpdateMessage::COMMIT);

  auto prime = localReq(luxirNode->getSearchEngine());
  auto& primeTop = prime->collection("main").topDocs("q")
      .allQuery().countLimit().limit(0);
  primeTop.facet("brands", "brand_s").limit(-1);
  primeTop.filter(
      qb::match(primeTop.mr(), "color_s", "red"), {"brands"});
  prime->execute();
  ASSERT_TRUE(prime->ok()) << prime->errorMsg();
  EXPECT_EQ(2, prime->getMatchCount());

  auto before = cache->counters();
  SkipStatsScope stats;
  auto req = localReq(luxirNode->getSearchEngine());
  auto& top = req->collection("main").topDocs("q")
      .allQuery().countLimit().limit(0);
  std::array<std::string, 2> selected{"red", "blue"};
  setSelected(top.facet("colors", "color_s").limit(-1), selected);
  top.facet("brands", "brand_s").limit(-1);
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();

  EXPECT_EQ(4, req->getMatchCount());
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"acme", 2}, {"beta", 2}}),
            stringFacetRows(topFacetResult(*req, "q", "brands")));
  EXPECT_EQ(2, SkipStats::selectionValueFiltersPlanned);
  EXPECT_EQ(1, SkipStats::selectionLogicalFiltersPlanned);
  EXPECT_EQ(1, SkipStats::selectionUnionCompositions);
  auto after = cache->counters();
  EXPECT_EQ(before.hits + 1, after.hits);
  EXPECT_EQ(before.builds + 1, after.builds);
}

TEST_F(FacetTest, unusedAnySelectionRefinerIsNotPlanned) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "stock_s", "yes"),
    flatdoc("id", "2", "brand_s", "beta", "stock_s", "yes"),
    flatdoc("id", "3", "brand_s", "acme", "stock_s", "no"),
  }, UpdateMessage::COMMIT);

  SkipStatsScope stats;
  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"json({"ops":{"q":{"top_docs":{
    "limit":0,
    "filter":[{"match":{"field":"stock_s","val":"yes"}}],
    "ops":{"brands":{"field_facet":{"field":"brand_s","limit":-1,
      "selected":["acme"]}}}}}}})json",
      req->rawRequest(), req->mr);
  req->collection("main");
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1, SkipStats::selectionRefinersElided);
  EXPECT_TRUE(req->getDocs().empty());
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"acme", 1}, {"beta", 1}}),
            stringFacetRows(topFacetResult(*req, "q", "brands")));
}

TEST_F(FacetTest, selectedFieldPinsAppendAfterNaturalPage) {
  SearchOverridesGuard strategyGuard(forcedFieldFacetStrategy);
  forcedFieldFacetStrategy = FieldFacetStrategy::TOP_TERMS;

  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "common"),
    flatdoc("id", "2", "brand_s", "common"),
    flatdoc("id", "3", "brand_s", "common"),
    flatdoc("id", "4", "brand_s", "rare"),
    flatdoc("id", "5", "brand_s", "other"),
    flatdoc("id", "6", "brand_s", "other"),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"({"ops":{"q":{"top_docs":{
    "limit":0,"count_limit":-1,
    "ops":{"brands":{"field_facet":{"field":"brand_s","limit":1,
      "mincount":2,"selected":["absent","rare"]}}}}}}})",
      req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1, req->getMatchCount());
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"common", 3}, {"absent", 0}, {"rare", 1}}),
            stringFacetRows(topFacetResult(*req, "q", "brands")));
}

TEST_F(FacetTest, selectedFieldPinsMergeWithOffsetPages) {
  auto finalize = [](int64_t offset, int64_t limit,
                     std::string_view selected) {
    std::vector<FacetCandidate<std::string>> candidates{
        {"alpha", 4, {}}, {"beta", 3, {}},
        {"gamma", 2, {}}, {"delta", 1, {}}};
    std::array<std::optional<std::string>, 1> pins{
        std::string(selected)};
    // What a caller recovers by point lookup for a pin the page may not hold.
    std::array<PinnedBucketValue<>, 1> pinValues{};
    for (const auto& candidate : candidates) {
      if (candidate.key == selected) pinValues[0] = {candidate.count, {}};
    }
    auto finalized = finalizeCountFieldBuckets(
        std::move(candidates), 1, offset, limit);
    mergePinnedBuckets<std::string, std::monostate>(
        finalized, std::span<const std::optional<std::string>>(pins),
        std::span<const PinnedBucketValue<>>(pinValues));
    std::vector<std::pair<std::string, int64_t>> rows;
    for (auto& bucket : finalized) {
      rows.emplace_back(std::move(*bucket.key), bucket.count);
    }
    return rows;
  };

  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"alpha", 4}, {"beta", 3}}),
            finalize(0, 2, "beta"));
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"beta", 3}, {"gamma", 2}}),
            finalize(1, 2, "gamma"));
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"gamma", 2}, {"alpha", 4}}),
            finalize(2, 1, "alpha"));
}

TEST_F(FacetTest, selectedPinsUseInlineSubOpFinalization) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "price_i", 10),
    flatdoc("id", "2", "brand_s", "acme", "price_i", 20),
    flatdoc("id", "3", "brand_s", "beta", "price_i", 30),
    flatdoc("id", "4", "brand_s", "gamma", "price_i", 5),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"json({"limit":0,"ops":{"brands":{"field_facet":{
    "field":"brand_s","limit":1,"selected":["absent","acme"],
    "sort":[{"expr":"avg_price","dir":"desc"}],
    "ops":{"avg_price":"avg(price_i)"}}}}})json",
    req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto& result = topFacetResult(*req, "q", "brands");
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"beta", 1}, {"absent", 0}, {"acme", 2}}),
            stringFacetRows(result));
  auto averages = metricValues(result, "avg_price");
  ASSERT_EQ(3u, averages.size());
  EXPECT_DOUBLE_EQ(30.0, averages[0].asDouble());
  EXPECT_TRUE(averages[1].isNull());
  EXPECT_DOUBLE_EQ(15.0, averages[2].asDouble());
}

TEST_F(FacetTest, selectedEmptyRangeBucketRunsSubOps) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "price_i", 10),
    flatdoc("id", "2", "price_i", 20),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"json({"limit":0,"count_limit":-1,
    "ops":{"prices":{"range_facet":{"field":"price_i",
      "start":0,"end":200,"gap":100,"mincount":1,"selected":[100],
      "ops":{"avg_price":"avg(price_i)"}}}}})json",
    req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(0, req->getMatchCount());
  const auto& result = topFacetResult(*req, "q", "prices");
  std::array<std::pair<int64_t, int64_t>, 2> bounds{{{0, 100}, {100, 200}}};
  std::array<int64_t, 2> counts{{2, 0}};
  expectRangeResult(result, bounds, counts, -1);
  auto averages = metricValues(result, "avg_price");
  ASSERT_EQ(2u, averages.size());
  EXPECT_DOUBLE_EQ(15.0, averages[0].asDouble());
  EXPECT_TRUE(averages[1].isNull());
}

TEST_F(FacetTest, selectedIntFieldPinsShareFieldFinalization) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "code_i", 1),
    flatdoc("id", "2", "code_i", 1),
    flatdoc("id", "3", "code_i", 1),
    flatdoc("id", "4", "code_i", 2),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"({"limit":0,"count_limit":-1,
    "ops":{"codes":{"field_facet":{"field":"code_i","limit":1,
      "mincount":2,"selected":[99,2]}}}})",
    req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1, req->getMatchCount());
  const auto& result = topFacetResult(*req, "q", "codes");
  const auto& ids = std::get<api::ColInt>(result.bucket_ids->kind).v;
  EXPECT_EQ((std::vector<int64_t>{1, 99, 2}),
            (std::vector<int64_t>(ids.begin(), ids.end())));
  EXPECT_EQ((std::vector<int64_t>{3, 0, 1}),
            (std::vector<int64_t>(
                result.counts.begin(), result.counts.end())));
}

TEST_F(FacetTest, emptySelectedIsByteIdenticalToAbsent) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme"),
    flatdoc("id", "2", "brand_s", "beta"),
  }, UpdateMessage::COMMIT);

  auto run = [&](std::string_view selection) {
    auto req = localReq(luxirNode->getSearchEngine());
    std::string json = R"({"limit":0,"ops":{"f":{"field_facet":{"field":"brand_s","limit":-1)";
    json += selection;
    json += "}}}}";
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::vector<std::byte> encoded;
    EXPECT_TRUE(api::encode(topFacetResult(*req, "q", "f"), encoded));
    return encoded;
  };
  EXPECT_EQ(run(""), run(R"(,"selected":[],"selection_mode":"any")"));
}

TEST_F(FacetTest, selectedAllIsStrictOnMultiValuedFields) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "tags_ss", vecs("x", "y")),
    flatdoc("id", "2", "tags_ss", vecs("x")),
    flatdoc("id", "3", "tags_ss", vecs("y")),
    flatdoc("id", "4", "tags_ss", vecs("x", "y", "z")),
  }, UpdateMessage::COMMIT);

  SkipStatsScope stats;
  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"({"ops":{"q":{"top_docs":{
    "limit":0,"count_limit":-1,
    "ops":{"tags":{"field_facet":{"field":"tags_ss","limit":-1,
      "selected":["x","y"],"selection_mode":"all"}}}}}}})",
      req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(2, req->getMatchCount());
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"x", 2}, {"y", 2}, {"z", 1}}),
            stringFacetRows(topFacetResult(*req, "q", "tags")));
  EXPECT_EQ(2, SkipStats::selectionValueFiltersPlanned);
  EXPECT_EQ(2, SkipStats::selectionLogicalFiltersPlanned);
  EXPECT_EQ(0, SkipStats::selectionUnionCompositions);
}

TEST_F(FacetTest, selectedComposesWithExplicitRoutedFilter) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "stock_s", "yes"),
    flatdoc("id", "2", "brand_s", "acme", "stock_s", "no"),
    flatdoc("id", "3", "brand_s", "beta", "stock_s", "no"),
  }, UpdateMessage::COMMIT);

  SkipStatsScope stats;
  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"({"ops":{"q":{"top_docs":{
    "limit":0,"count_limit":-1,
    "filter":[{"query":"stock_s:yes","except_ops":["brands"]}],
    "ops":{"brands":{"field_facet":{"field":"brand_s","limit":-1,
      "selected":["acme"]}}}}}}})", req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1, req->getMatchCount());
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"acme", 2}, {"beta", 1}}),
            stringFacetRows(topFacetResult(*req, "q", "brands")));
  EXPECT_EQ(1, SkipStats::selectionValueFiltersPlanned);
  EXPECT_EQ(1, SkipStats::selectionLogicalFiltersPlanned);
  EXPECT_EQ(0, SkipStats::selectionUnionCompositions);
}

TEST_F(FacetTest, selectedTextFoldIsSharedByPinsAndFilter) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "body_un", "Thomas alpha"),
    flatdoc("id", "2", "body_un", "thomas beta"),
    flatdoc("id", "3", "body_un", "other"),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"({"ops":{"q":{"top_docs":{
    "limit":-1,"fields":["id"],"count_limit":-1,
    "ops":{"terms":{"field_facet":{"field":"body_un","limit":0,
      "selected":["ThOmAs"]}}}}}}})", req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(2, req->getMatchCount());

  std::vector<std::string> ids;
  for (const Doc& doc : req->getDocs()) {
    ids.push_back(std::get<std::string>(*find(doc, "id")));
  }
  std::sort(ids.begin(), ids.end());
  EXPECT_EQ((std::vector<std::string>{"1", "2"}), ids);
  EXPECT_EQ((std::vector<std::pair<std::string, int64_t>>{
                {"thomas", 2}}),
            stringFacetRows(topFacetResult(*req, "q", "terms")));
}

TEST_F(FacetTest, selectedValidationIsParseTime) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "brand_s", "acme", "price_i", 10),
               UpdateMessage::COMMIT);

  auto expectError = [&](std::string_view json, std::string_view error) {
    auto req = localReq(luxirNode->getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    ExpectLog quiet("Search request rejected");
    req->execute();
    EXPECT_NE(std::string::npos, req->errorMsg().find(error))
        << req->errorMsg();
  };

  expectError(R"({"limit":0,"ops":{"f":{"field_facet":{
    "field":"brand_s","selection_mode":"all"}}}})",
      "selection_mode requires nonempty selected");
  expectError(R"({"limit":0,"ops":{"f":{"field_facet":{
    "field":"brand_s","selected":[null]}}}})",
      "selected[0] must not be null");
  expectError(R"({"limit":0,"ops":{"f":{"range_facet":{
    "field":"price_i","start":0,"end":30,"gap":10,"selected":[15]}}}})",
      "15 is not a generated range lower fence");
  expectError(R"({"ops":{"f":{"field_facet":{"field":"brand_s",
    "selected":["acme"]}}}})", "at request root");
  expectError(R"({"limit":0,"ops":{"outer":{"field_facet":{
    "field":"brand_s","ops":{"inner":{"field_facet":{"field":"brand_s",
    "selected":["acme"]}}}}}}})", "at nested facet bucket");
  expectError(R"({"ops":{"f":{"fusion":{"rrf":{},
    "sources":{"text":{"query":{"all":true}}},
    "ops":{"brands":{"field_facet":{"field":"brand_s","selected":["acme"]}}}
  }}}})", "facet 'brands' at Fusion.ops: selected is only supported on facets directly inside TopDocs.ops");

  auto duplicates = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"({"limit":0,"count_limit":-1,
    "ops":{"f":{"field_facet":{"field":"price_i","limit":0,
      "selected":[10,10.0]}}}})",
      duplicates->rawRequest(), duplicates->mr);
  duplicates->collection("main");
  duplicates->execute();
  ASSERT_TRUE(duplicates->ok()) << duplicates->errorMsg();
  EXPECT_EQ(1, duplicates->getMatchCount());
  const auto& duplicateResult = topFacetResult(*duplicates, "q", "f");
  const auto& duplicateIds =
      std::get<api::ColInt>(duplicateResult.bucket_ids->kind).v;
  ASSERT_EQ(1u, duplicateIds.size());
  EXPECT_EQ(10, duplicateIds[0]);
  EXPECT_EQ(1, duplicateResult.counts[0]);

}

TEST_F(FacetTest, randomSelectedFacetsMatchExactOracle) {
  CollectionHelper helper;
  struct ModelDoc {
    std::array<int, 3> values;
  };
  std::vector<ModelDoc> model;
  for (int a = 0; a < 3; a++) {
    for (int b = 0; b < 3; b++) {
      for (int c = 0; c < 3; c++) {
        model.push_back({{a, b, c}});
        helper.index(
            flatdoc("id", std::to_string(model.size()),
                    "f0_s", "v" + std::to_string(a),
                    "f1_s", "v" + std::to_string(b),
                    "f2_s", "v" + std::to_string(c)),
            model.size() == 27 ? UpdateMessage::COMMIT
                               : UpdateMessage::NO_COMMIT);
      }
    }
  }

  struct Selection {
    std::vector<int> values;
    api::SelectionMode mode;
    int64_t limit;
  };
  std::mt19937 random(0x51ec7ed);
  for (int iteration = 0; iteration < 50; iteration++) {
    std::array<Selection, 3> selections;
    auto req = localReq(luxirNode->getSearchEngine());
    auto& top = req->collection("main").topDocs("q").allQuery()
        .countLimit().limit(0);
    for (int facet = 0; facet < 3; facet++) {
      auto& selection = selections[(size_t)facet];
      selection.mode = (random() & 1U) == 0
          ? api::SelectionMode::ANY : api::SelectionMode::ALL;
      selection.limit = 1 + (int64_t)(random() % 2);
      int count = 1 + (int)(random() % 2);
      int first = (int)(random() % 3);
      selection.values.push_back(first);
      if (count == 2) {
        selection.values.push_back((first + 1 + (int)(random() % 2)) % 3);
      }
      std::vector<std::string> values;
      for (int value : selection.values) {
        values.push_back("v" + std::to_string(value));
      }
      auto& cursor = top.facet(
          "facet" + std::to_string(facet),
          "f" + std::to_string(facet) + "_s").limit(selection.limit);
      setSelected(cursor, values, selection.mode);
    }
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();

    auto matches = [&](const ModelDoc& doc, int facet) {
      const auto& selection = selections[(size_t)facet];
      int matches = (int)std::ranges::count(
          selection.values, doc.values[(size_t)facet]);
      return selection.mode == api::SelectionMode::ANY
          ? matches != 0 : matches == (int)selection.values.size();
    };
    int64_t expectedFound = 0;
    for (const auto& doc : model) {
      if (matches(doc, 0) && matches(doc, 1) && matches(doc, 2)) {
        expectedFound++;
      }
    }
    EXPECT_EQ(expectedFound, req->getMatchCount());

    for (int facet = 0; facet < 3; facet++) {
      std::map<std::string, int64_t> counts;
      for (int selected : selections[(size_t)facet].values) {
        counts["v" + std::to_string(selected)] = 0;
      }
      for (const auto& doc : model) {
        bool inDomain = true;
        for (int filter = 0; filter < 3; filter++) {
          bool ownSideways = filter == facet
              && selections[(size_t)facet].mode == api::SelectionMode::ANY;
          if (!ownSideways && !matches(doc, filter)) inDomain = false;
        }
        if (inDomain) {
          counts["v" + std::to_string(doc.values[(size_t)facet])]++;
        }
      }

      std::vector<std::pair<std::string, int64_t>> expected;
      for (const auto& [key, count] : counts) {
        if (count > 0) expected.emplace_back(key, count);
      }
      std::sort(expected.begin(), expected.end(), [](const auto& a,
                                                     const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
      });
      expected.resize(std::min(
          expected.size(),
          (size_t)selections[(size_t)facet].limit));
      for (int selected : selections[(size_t)facet].values) {
        std::string key = "v" + std::to_string(selected);
        bool emitted = std::ranges::any_of(
            expected, [&](const auto& bucket) { return bucket.first == key; });
        if (!emitted) expected.emplace_back(key, counts[key]);
      }

      auto actual = stringFacetRows(
          topFacetResult(*req, "q", "facet" + std::to_string(facet)));
      EXPECT_EQ(expected, actual) << "iteration=" << iteration
                                  << " facet=" << facet;
    }
  }
}

TEST_F(FacetTest, selectedAnyVariantsUseTheRoutedFilterCap) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "brand_s", "acme"),
               UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  auto& top = req->collection("main").topDocs("q").allQuery().limit(0);
  for (int i = 0; i < 65; i++) {
    auto& facet = top.facet("f" + std::to_string(i), "brand_s");
    std::array<std::string, 1> selected{"acme"};
    setSelected(facet, selected);
  }
  ExpectLog quiet("Search request rejected");
  req->execute();
  EXPECT_NE(std::string::npos,
            req->errorMsg().find("routed filter variant cap 64 exceeded"))
      << req->errorMsg();
}

TEST_F(FacetTest, resetIdentityPostingsPointsAndColumnFallbackAgree) {
  SearchOverridesGuard guard(forcedFacetBucketDomainSource, forcedFacetFeedStrategy,
      forcedFacetBucketBlockBuckets, forcedFacetBucketDomainByteBudget);
  forcedFacetFeedStrategy = FacetFeedStrategy::BUCKET_DOMAINS;
  forcedFacetBucketDomainSource = FacetBucketDomainSource::ORD_COLUMN;
  forcedFacetBucketBlockBuckets = 2;
  forcedFacetBucketDomainByteBudget = 1; // Several span-local fallback chunks per block.
  std::vector<std::vector<std::byte>> expected;
  for (bool indexed : {true, false}) {
    std::string collection = indexed ? "indexed" : "columns";
    CollectionHelper helper(collection);
    SchemaBuilder schema;
    for (std::string_view name : {"value_s", "value_i"}) {
      auto& field = schema.field(name);
      field.type = name.ends_with("_s") ? api::FieldDef::FieldClass::STRING
                                       : api::FieldDef::FieldClass::INT;
      // String facets require indexing. Numeric fields exercise the joint
      // column fallback when their points index is absent.
      field.index = name.ends_with("_s") ? api::FieldDef::IndexMode::MATCH
          : indexed ? api::FieldDef::IndexMode::RANGE : api::FieldDef::IndexMode::NONE;
      field.multi = api::FieldDef::MultiMode::DEFAULT;
    }
    schema.set(helper.collection());
    for (int segment = 0; segment < 3; segment++) {
      std::vector<Doc> docs;
      for (int i = segment * 12; i < (segment + 1) * 12; i++) docs.push_back(flatdoc(
          "id", std::to_string(i), "value_s", vecs("v" + std::to_string(i % 4),
              "v" + std::to_string((i + 1) % 4)),
          "value_i", std::vector<int64_t>{i % 4, (i + 1) % 4},
          "stock_i", (int64_t)(i % 3), "eligible_s", i % 5 == 0 ? "yes" : "no"));
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    ASSERT_TRUE(helper.deleteByIds({"0", "17"}, UpdateMessage::COMMIT).success);
    for (int parallel : {1, -1}) {
      auto req = localReq(helper.getSearchEngine());
      auto json = R"({"collection":")" + collection + R"(",
        "query":"eligible_s:yes","limit":0,"ops":{
          "strings":{"field_facet":{"field":"value_s","limit":-1,"ops":{
            "rows":{"top_docs":{"sort":"id asc","limit":-1,"fields":["id"],"document_format":"rows"},
              "domain":{"query":"*:*","filter":["stock_i:>0"]}}}}},
          "numbers":{"field_facet":{"field":"value_i","limit":-1,"ops":{
            "rows":{"top_docs":{"sort":"id asc","limit":-1,"fields":["id"],"document_format":"rows"},
              "domain":{"query":"*:*","filter":["stock_i:>0"]}}}}},
          "ranges":{"range_facet":{"field":"value_i","start":0,"end":4,"gap":2,"ops":{
            "rows":{"top_docs":{"sort":"id asc","limit":-1,"fields":["id"],"document_format":"rows"},
              "domain":{"query":"*:*","filter":["stock_i:>0"]}}}}}
        }})";
      ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr)) << json;
      req->execute(parallel);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      std::vector<std::vector<std::byte>> actual;
      for (std::string_view name : {"strings", "numbers", "ranges"}) {
        actual.emplace_back();
        const auto& result = topFacetResult(*req, "q", name);
        EXPECT_TRUE(api::encode(result, actual.back()));
        for (size_t bucket = 0; bucket < result.counts.size(); bucket++) {
          int64_t lo, hi;
          if (name == "strings") {
            lo = std::get<api::ColStr>(result.bucket_ids->kind).v[bucket][1] - '0';
            hi = lo + 1;
          } else if (name == "numbers") {
            lo = std::get<api::ColInt>(result.bucket_ids->kind).v[bucket];
            hi = lo + 1;
          } else {
            lo = (int64_t)bucket * 2;
            hi = lo + 2;
          }
          std::vector<std::string> expectedIds;
          for (int doc = 0; doc < 36; doc++) {
            if (doc == 0 || doc == 17 || doc % 3 == 0) continue;
            if ((doc % 4 >= lo && doc % 4 < hi)
                || ((doc + 1) % 4 >= lo && (doc + 1) % 4 < hi)) {
              expectedIds.push_back(std::to_string(doc));
            }
          }
          std::sort(expectedIds.begin(), expectedIds.end());
          std::vector<std::string> ids;
          for (const auto& doc : metricValues(result, "rows")[bucket].docList()->docs) {
            ids.emplace_back(doc.fields.at("id")->asString());
          }
          EXPECT_EQ(expectedIds, ids) << name << ' ' << bucket;
        }
      }
      if (expected.empty()) expected = actual;
      else EXPECT_EQ(expected, actual) << indexed << ' ' << parallel;
    }
  }
}

TEST_F(FacetTest, floatingRangeResetIdentity) {
  CollectionHelper helper;
  setRangeFacetSchema(helper, std::array{
      RangeSchemaField{"value_f", true, false, api::FieldDef::FieldClass::FLOAT},
      RangeSchemaField{"value_d", true, false, api::FieldDef::FieldClass::DOUBLE}});
  for (int i = 0; i < 8; i++) {
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(i),
        "value_f", (float)(i % 4), "value_d", (double)(i % 4)), UpdateMessage::COMMIT).success);
  }
  for (int parallel : {1, -1}) {
    auto req = localReq(helper.getSearchEngine());
    ASSERT_TRUE(api::read_json(req->rawRequest(), R"({"collection":"main","query":"id:0",
      "limit":0,"ops":{"f":{"range_facet":{"field":"value_f","start":0,"end":4,"gap":2,
        "ops":{"n":{"top_docs":{"limit":0,"count_limit":-1},"domain":{"query":"*:*"}}}}},
      "d":{"range_facet":{"field":"value_d","start":0,"end":4,"gap":2,
        "ops":{"n":{"top_docs":{"limit":0,"count_limit":-1},"domain":{"query":"*:*"}}}}}}})",
      req->mr));
    req->execute(parallel);
    ASSERT_OK(req);
    for (std::string_view name : {"f", "d"}) {
      for (const auto& n : metricValues(topFacetResult(*req, "q", name), "n")) {
        EXPECT_EQ(4, n.docList()->found.value_or(-1));
      }
    }
  }
}

TEST_F(FacetTest, wideRangeResetPredicateOracle) {
  CollectionHelper helper;
  setRangeFacetSchema(helper, std::array{RangeSchemaField{
      "price_i", true, false, api::FieldDef::FieldClass::INT}});
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int i = segment * 100; i < (segment + 1) * 100; i++) {
      docs.push_back(flatdoc("id", std::to_string(i), "price_i", (int64_t)(i % 100),
          "brand_s", i % 2 ? "a" : "b", "stock_i", (int64_t)(i % 3 != 0)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteByIds({"10", "23"}, UpdateMessage::COMMIT).success);
  for (int parallel : {1, -1}) for (bool nested : {false, true}) {
    std::string ranges = R"({"prices":{"range_facet":{"field":"price_i","start":0,"end":50,
      "gap":50,"ops":{"rows":{"top_docs":{"sort":"id asc","limit":-1,"fields":["id"],
      "document_format":"rows"},"domain":{"query":"*:*","filter":["stock_i:>0"]}}}}}})";
    auto req = localReq(helper.getSearchEngine());
    std::string ops = nested ? R"({"brands":{"field_facet":{"field":"brand_s","ops":)"
        + ranges + "}}}" : ranges;
    ASSERT_TRUE(api::read_json(req->rawRequest(),
        R"({"collection":"main","query":"id:1","limit":0,"ops":)" + ops + "}", req->mr));
    req->execute(parallel);
    ASSERT_OK(req);
    const auto& top = topFacetResult(*req, "q", nested ? "brands" : "prices");
    const auto& prices = nested ? *metricValues(top, "prices")[0].facetResult() : top;
    const auto& rows = *metricValues(prices, "rows")[0].docList();
    std::vector<std::string> expected, actual;
    for (int i = 0; i < 300; i++) {
      if (i == 10 || i == 23 || i % 100 >= 50 || i % 3 == 0 || (nested && i % 2 == 0)) continue;
      expected.push_back(std::to_string(i));
    }
    std::sort(expected.begin(), expected.end());
    for (const auto& doc : rows.docs) actual.emplace_back(doc.fields.at("id")->asString());
    EXPECT_EQ(expected, actual);
  }
}

// ---- RangeFacet bounds=DATA -------------------------------------------------

namespace {

void indexInts(CollectionHelper& helper, std::initializer_list<int64_t> values,
               api::FieldDef::FieldClass fieldClass = api::FieldDef::FieldClass::INT,
               std::string_view field = "n_i") {
  const std::array fields = {RangeSchemaField{field, false, false, fieldClass}};
  setRangeFacetSchema(helper, fields);
  size_t i = 0;
  for (int64_t v : values) {
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(i), std::string(field), v),
                             ++i == values.size() ? UpdateMessage::COMMIT
                                                  : UpdateMessage::NO_COMMIT).success);
  }
}

using Bounds = std::vector<std::pair<int64_t, int64_t>>;

Bounds boundsOf(const api::FacetResult& result) {
  Bounds out;
  if (!result.bucket_ids) return out;
  for (const auto& b : std::get<api::ArrArrInt>(result.bucket_ids->kind).v) {
    out.emplace_back(b.v[0], b.v[1]);
  }
  return out;
}


} // namespace

TEST_F(FacetTest, dataBoundsSpanTheDataAlignedToGap) {
  CollectionHelper helper;
  indexInts(helper, {15, 27, 95});
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->rangeFacet("h", "n_i").rangeData(10);
  req->execute(false);
  ASSERT_OK(req);
  const auto& result = rootFacetResult(*req, "h");
  EXPECT_EQ((Bounds{{10, 20}, {20, 30}, {30, 40}, {40, 50}, {50, 60}, {60, 70},
                    {70, 80}, {80, 90}, {90, 100}}), boundsOf(result));
  EXPECT_EQ((Counts{1, 1, 0, 0, 0, 0, 0, 0, 1}), countsOf(result));
}

TEST_F(FacetTest, dataBoundsOriginShiftsAlignment) {
  CollectionHelper helper;
  indexInts(helper, {15, 27});
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->rangeFacet("h", "n_i").rangeData(10, /*origin=*/5);
  req->execute(false);
  ASSERT_OK(req);
  const auto& result = rootFacetResult(*req, "h");
  EXPECT_EQ((Bounds{{15, 25}, {25, 35}}), boundsOf(result));
  EXPECT_EQ((Counts{1, 1}), countsOf(result));
}

TEST_F(FacetTest, dataBoundsStartAndEndOnlyWiden) {
  CollectionHelper helper;
  indexInts(helper, {15, 27});
  auto run = [&](std::optional<int64_t> start, std::optional<int64_t> end) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->rangeFacet("h", "n_i").rangeData(10, std::nullopt, start, end);
    req->execute(false);
    EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
    return boundsOf(rootFacetResult(*req, "h"));
  };
  EXPECT_EQ((Bounds{{0, 10}, {10, 20}, {20, 30}}), run(0, std::nullopt));
  EXPECT_EQ((Bounds{{10, 20}, {20, 30}, {30, 40}}), run(std::nullopt, 40));
  EXPECT_EQ((Bounds{{0, 10}, {10, 20}, {20, 30}, {30, 40}}), run(0, 40));
  // Inside the data range they change nothing.
  EXPECT_EQ((Bounds{{10, 20}, {20, 30}}), run(20, 25));
}

TEST_F(FacetTest, dataBoundsTrimEmptyEdgesForTheFacetDomain) {
  CollectionHelper helper;
  indexInts(helper, {15, 27, 95});
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& top = req->topDocs("q").matchQuery("n_i", "27").limit(0);
  top.rangeFacet("h", "n_i").rangeData(10);
  req->execute(false);
  ASSERT_OK(req);
  const auto& result = topFacetResult(*req, "q", "h");
  EXPECT_EQ((Bounds{{20, 30}}), boundsOf(result));
  EXPECT_EQ((Counts{1}), countsOf(result));
}

TEST_F(FacetTest, dataBoundsEmptyFieldReturnsNoBuckets) {
  CollectionHelper helper;
  indexInts(helper, {});
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->rangeFacet("h", "n_i").rangeData(10);
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_TRUE(boundsOf(rootFacetResult(*req, "h")).empty());

  auto widened = localReq(luxirNode->getSearchEngine());
  widened->collection("main");
  widened->rangeFacet("h", "n_i").rangeData(10, std::nullopt, 0, 20);
  widened->execute(false);
  ASSERT_OK(widened);
  EXPECT_EQ((Bounds{{0, 10}, {10, 20}}), boundsOf(rootFacetResult(*widened, "h")));
}

TEST_F(FacetTest, dataBoundsValidation) {
  CollectionHelper helper;
  indexInts(helper, {15});
  // EXPLICIT (the default) still requires start and end; origin needs DATA.
  auto explicitBounds = localReq(luxirNode->getSearchEngine());
  explicitBounds->collection("main");
  auto& facet = explicitBounds->rangeFacet("h", "n_i").rangeData(10);
  std::get<api::RangeFacet>(facet.rawOp().kind).bounds = api::RangeFacet_::Bounds::EXPLICIT;
  explicitBounds->execute(false);
  EXPECT_TRUE(hasError(explicitBounds->responses[0]->proto));

  auto cap = localReq(luxirNode->getSearchEngine());
  cap->collection("main");
  cap->rangeFacet("h", "n_i").rangeData(1, std::nullopt, 0, 1000000);
  cap->execute(false);
  EXPECT_TRUE(hasError(cap->responses[0]->proto));
  EXPECT_NE(std::string::npos, cap->errorMsg().find("; use a larger gap"));

  auto explicitCap = localReq(luxirNode->getSearchEngine());
  explicitCap->collection("main");
  explicitCap->rangeFacet("h", "n_i").range(0, 1000000, 1);
  explicitCap->execute(false);
  EXPECT_FALSE(explicitCap->ok());
  EXPECT_NE(std::string::npos, explicitCap->errorMsg().find("100000 bucket limit"));
  EXPECT_EQ(std::string::npos, explicitCap->errorMsg().find("use a larger gap"));
}

TEST_F(FacetTest, dataBoundsDateFixedGapCountsInLocalTime) {
  CollectionHelper helper;
  // Denver springs forward on 2024-03-10: local days are 24h, 23h, 24h.
  int64_t a = epoch("2024-03-09T15:00:00Z"), b = epoch("2024-03-10T15:00:00Z"),
          c = epoch("2024-03-11T15:00:00Z");
  indexInts(helper, {a, b, c}, api::FieldDef::FieldClass::DATE, "when_dt");
  auto run = [&](std::string_view zoneName) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main").timeZone(zoneName);
    req->rangeFacet("d", "when_dt").rangeData(86400000LL);
    req->execute(false);
    EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
    return std::pair{boundsOf(rootFacetResult(*req, "d")), countsOf(rootFacetResult(*req, "d"))};
  };
  auto [denver, denverCounts] = run("America/Denver");
  EXPECT_EQ((Bounds{{epoch("2024-03-09T07:00:00Z"), epoch("2024-03-10T07:00:00Z")},
                    {epoch("2024-03-10T07:00:00Z"), epoch("2024-03-11T06:00:00Z")},
                    {epoch("2024-03-11T06:00:00Z"), epoch("2024-03-12T06:00:00Z")}}), denver);
  EXPECT_EQ((Counts{1, 1, 1}), denverCounts);
  // A fixed offset aligns to its own local midnight with plain arithmetic.
  auto [fixed, fixedCounts] = run("-05:00");
  EXPECT_EQ(epoch("2024-03-09T05:00:00Z"), fixed.front().first);
}

TEST_F(FacetTest, dataBoundsDateCalendarGapFloorsToUnitStart) {
  CollectionHelper helper;
  indexInts(helper, {epoch("2024-02-15T10:00:00Z"), epoch("2024-04-02T01:00:00Z")},
            api::FieldDef::FieldClass::DATE, "when_dt");
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->rangeFacet("m", "when_dt")
      .rangeDataCalendar(1, api::CalendarGap_::Unit::MONTH, "UTC");
  req->execute(false);
  ASSERT_OK(req);
  const auto& result = rootFacetResult(*req, "m");
  EXPECT_EQ((Bounds{{epoch("2024-02-01T00:00:00Z"), epoch("2024-03-01T00:00:00Z")},
                    {epoch("2024-03-01T00:00:00Z"), epoch("2024-04-01T00:00:00Z")},
                    {epoch("2024-04-01T00:00:00Z"), epoch("2024-05-01T00:00:00Z")}}),
            boundsOf(result));
  EXPECT_EQ((Counts{1, 0, 1}), countsOf(result));
}

TEST_F(FacetTest, dataBoundsFloatingGap) {
  CollectionHelper helper;
  const std::array fields = {RangeSchemaField{"x_d", false, false, api::FieldDef::FieldClass::DOUBLE}};
  setRangeFacetSchema(helper, fields);
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "x_d", 1.5), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "x_d", 4.2), UpdateMessage::COMMIT).success);
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->rangeFacet("x", "x_d").rangeDataFp(1.0);
  req->execute(false);
  ASSERT_OK(req);
  const auto& result = rootFacetResult(*req, "x");
  const auto& bounds = std::get<api::ArrArrDouble>(result.bucket_ids->kind).v;
  ASSERT_EQ(4u, bounds.size());
  EXPECT_DOUBLE_EQ(1.0, bounds.front().v[0]);
  EXPECT_DOUBLE_EQ(5.0, bounds.back().v[1]);
  EXPECT_EQ((Counts{1, 0, 0, 1}), countsOf(result));
}

TEST_F(FacetTest, dataFloatingCoverageBothEnds) {
  CollectionHelper helper;
  setRangeFacetSchema(helper, std::array{
      RangeSchemaField{"x_d", false, false, api::FieldDef::FieldClass::DOUBLE},
      RangeSchemaField{"x_f", false, false, api::FieldDef::FieldClass::FLOAT}});
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "x_d", 0.3, "x_f", 0.7),
                           UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "x_d", 0.7), UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->rangeFacet("d", "x_d").rangeDataFp(0.1);
  req->rangeFacet("f", "x_f").rangeDataFp(0.1);
  req->execute(false);
  ASSERT_OK(req);
  const auto& doubles = rootFacetResult(*req, "d");
  const auto& floats = rootFacetResult(*req, "f");
  EXPECT_EQ(2, std::accumulate(doubles.counts.begin(), doubles.counts.end(), int64_t{0}))
      << req->toString();
  EXPECT_EQ(1, std::accumulate(floats.counts.begin(), floats.counts.end(), int64_t{0}))
      << req->toString();
}

TEST_F(FacetTest, dataFloatingNegativeLowerCoverage) {
  CollectionHelper helper;
  setRangeFacetSchema(helper, std::array{
      RangeSchemaField{"x_d", false, false, api::FieldDef::FieldClass::DOUBLE}});
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "x_d", -1.86), UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->rangeFacet("d", "x_d").rangeDataFp(0.31);
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ((Counts{1}), countsOf(rootFacetResult(*req, "d"))) << req->toString();
}

TEST_F(FacetTest, dataCalendarPhaseIgnoresExcludedDocs) {
  CollectionHelper helper;
  indexInts(helper, {epoch("2024-02-15T00:00:00Z")},
            api::FieldDef::FieldClass::DATE, "when_dt");
  auto run = [&] {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    req->topDocs("q").matchQuery("when_dt", "2024-02-15T00:00:00Z").limit(0)
        .rangeFacet("m", "when_dt").rangeDataCalendar(2, api::CalendarGap_::Unit::MONTH);
    req->execute(false);
    EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
    return boundsOf(topFacetResult(*req, "q", "m"));
  };
  Bounds before = run();
  ASSERT_EQ((Bounds{{epoch("2024-01-01T00:00:00Z"), epoch("2024-03-01T00:00:00Z")}}), before);
  ASSERT_TRUE(helper.index(flatdoc("id", "unrelated", "when_dt", "2024-01-15T00:00:00Z"),
                           UpdateMessage::COMMIT).success);
  EXPECT_EQ(before, run());
}

TEST_F(FacetTest, dataDateFoldPhaseIgnoresExcludedDocs) {
  CollectionHelper helper;
  indexInts(helper, {epoch("2024-11-03T06:30:00Z")},
            api::FieldDef::FieldClass::DATE, "when_dt");
  auto run = [&] {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").timeZone("America/New_York");
    req->topDocs("q").matchQuery("when_dt", "2024-11-03T06:30:00Z").limit(0)
        .rangeFacet("h", "when_dt").rangeData(3600000);
    req->execute(false);
    EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
    return boundsOf(topFacetResult(*req, "q", "h"));
  };
  Bounds before = run();
  ASSERT_EQ((Bounds{{epoch("2024-11-03T06:00:00Z"), epoch("2024-11-03T07:00:00Z")}}), before);
  ASSERT_TRUE(helper.index(flatdoc("id", "unrelated", "when_dt", "2024-11-03T05:30:00Z"),
                           UpdateMessage::COMMIT).success);
  EXPECT_EQ(before, run());
}

TEST_F(FacetTest, dataEmptyFieldValidatesCalendarGap) {
  CollectionHelper helper;
  indexInts(helper, {}, api::FieldDef::FieldClass::DATE, "when_dt");
  for (int n : {0, -1, 1}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    req->rangeFacet("h", "when_dt").rangeDataCalendar(n,
        n == 1 ? api::CalendarGap_::Unit::UNKNOWN : api::CalendarGap_::Unit::MONTH);
    req->execute(false);
    EXPECT_TRUE(hasError(req->responses[0]->proto)) << n << ' ' << req->toString();
  }
}

TEST_F(FacetTest, dataMinimumWideningEndDoesNotOverflow) {
  CollectionHelper helper;
  indexInts(helper, {15});
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->rangeFacet("h", "n_i").rangeData(10, std::nullopt, std::nullopt,
                                        std::numeric_limits<int64_t>::min());
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ((Bounds{{10, 20}}), boundsOf(rootFacetResult(*req, "h")));
}

TEST_F(FacetTest, dataDateSpringGapCoversMinimum) {
  CollectionHelper helper;
  indexInts(helper, {epoch("2024-03-10T07:02:00Z")},
            api::FieldDef::FieldClass::DATE, "when_dt");
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").timeZone("America/New_York");
  req->rangeFacet("h", "when_dt").rangeData(600000, 300000);
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ((Counts{1}), countsOf(rootFacetResult(*req, "h"))) << req->toString();
}

TEST_F(FacetTest, dataFloatingWideningEndIsExclusive) {
  CollectionHelper helper;
  setRangeFacetSchema(helper, std::array{
      RangeSchemaField{"x_d", false, false, api::FieldDef::FieldClass::DOUBLE}});
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "x_d", 15.0), UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  ASSERT_TRUE(api::read_json(req->rawRequest(), R"({"collection":"main","ops":{
    "h":{"range_facet":{"field":"x_d","bounds":"data","gap":1,
      "start":0,"end":100000}}}})", req->mr));
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ(100000u, rootFacetResult(*req, "h").counts.size());
}

TEST_F(FacetTest, dataDateIanaBucketCapBoundary) {
  CollectionHelper helper;
  int64_t start = epoch("2024-01-15T00:00Z");
  indexInts(helper, {start}, api::FieldDef::FieldClass::DATE, "when_dt");
  for (auto zoneName : {"UTC", "America/New_York"}) for (int n : {100000, 100001}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").timeZone(zoneName);
    req->rangeFacet("h", "when_dt").rangeData(1, std::nullopt, start, start + n);
    req->execute(false);
    EXPECT_EQ(n == 100000, req->ok()) << zoneName << ' ' << req->toString();
    if (req->ok()) {
      EXPECT_EQ(100000u, rootFacetResult(*req, "h").counts.size());
    }
  }
}

TEST_F(FacetTest, dateFixedExplicitAndDataShareClock) {
  CollectionHelper helper;
  indexInts(helper, {epoch("2024-03-10T16:00Z"), epoch("2024-03-11T16:00Z")},
            api::FieldDef::FieldClass::DATE, "when_dt");
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").timeZone("America/New_York");
  int64_t start = epoch("2024-03-09T05:00Z"), end = epoch("2024-03-12T04:00Z");
  req->rangeFacet("explicit", "when_dt").range(start, end, 86400000);
  req->rangeFacet("data", "when_dt").rangeData(86400000, std::nullopt, start, end);
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ(boundsOf(rootFacetResult(*req, "data")), boundsOf(rootFacetResult(*req, "explicit")));
  EXPECT_EQ(epoch("2024-03-11T04:00Z"), boundsOf(rootFacetResult(*req, "data"))[1].second);
}

TEST_F(FacetTest, dataFloatingInteriorIgnoresExcludedDocs) {
  CollectionHelper helper;
  setRangeFacetSchema(helper, std::array{
      RangeSchemaField{"x_d", false, false, api::FieldDef::FieldClass::DOUBLE}});
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "tag_s", "keep", "x_d", 0.5),
      flatdoc("id", "b", "tag_s", "keep", "x_d", 0.6),
      flatdoc("id", "c", "tag_s", "keep", "x_d", 0.85)}, UpdateMessage::COMMIT).success);
  auto run = [&] {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    req->topDocs("q").matchQuery("tag_s", "keep").limit(0)
        .rangeFacet("h", "x_d").rangeDataFp(0.1);
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->toString();
    return countsOf(topFacetResult(*req, "q", "h"));
  };
  Counts before = run();
  ASSERT_EQ(3, std::accumulate(before.begin(), before.end(), int64_t{0}));
  ASSERT_TRUE(helper.index(flatdoc("id", "unrelated", "x_d", 0.0), UpdateMessage::COMMIT).success);
  EXPECT_EQ(before, run());
}

TEST_F(FacetTest, dataDateTransitionFencesCountTowardCap) {
  CollectionHelper helper;
  // The transition fence and both fold occurrences count toward the cap.
  indexInts(helper, {epoch("2024-03-10T07:10Z")}, api::FieldDef::FieldClass::DATE, "when_dt");
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").timeZone("America/New_York");
  req->rangeFacet("h", "when_dt").rangeData(3600000, 1800000, std::nullopt,
                                           epoch("2035-08-07T10:30Z"));
  req->execute(false);
  EXPECT_FALSE(req->ok()) << req->toString();
}

TEST_F(FacetTest, calendarDataOriginRejectedBeforeReadingEmptyField) {
  CollectionHelper helper;
  indexInts(helper, {}, api::FieldDef::FieldClass::DATE, "when_dt");
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& op = req->rangeFacet("h", "when_dt").rangeDataCalendar(1, api::CalendarGap_::Unit::DAY);
  auto* origin = api::build::allocMessage<api::Val>(req->mr);
  origin->kind = int64_t{0};
  std::get<api::RangeFacet>(op.rawOp().kind).origin = origin;
  req->execute(false);
  EXPECT_FALSE(req->ok());
  EXPECT_NE(std::string::npos, req->errorMsg().find("origin"));
}

TEST_F(FacetTest, dataIntegerMatchesExplicitAcrossExecutionPaths) {
  CollectionHelper helper;
  std::mt19937 random(57);
  for (bool points : {false, true}) {
    helper.clear();
    setRangeFacetSchema(helper, std::array{RangeSchemaField{"n_i", points, true}});
    std::vector<Doc> docs;
    for (int i = 0; i < 64; i++) {
      if (i % 11 == 0) docs.push_back(flatdoc("id", std::to_string(i)));
      else docs.push_back(flatdoc("id", std::to_string(i), "n_i",
          std::vector<int64_t>{(int)(random() % 180) - 90, (int)(random() % 180) - 90},
          "score_i", i));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    for (int phase : {0, 1}) {
      if (phase) {
        ASSERT_TRUE(helper.deleteByIds({"1", "2", "3", "4"}, UpdateMessage::COMMIT).success);
      }
      for (int parallel : {1, -1}) for (int mincount : {0, 2}) for (bool metrics : {false, true}) {
        auto req = localReq(helper.getSearchEngine());
        req->collection("main");
        auto& data = req->rangeFacet("data", "n_i").rangeData(10, 3, -97, 103).mincount(mincount);
        auto& explicitRange = req->rangeFacet("explicit", "n_i").range(-97, 103, 10).mincount(mincount);
        for (OpCursor* cursor : {&data, &explicitRange}) {
          std::get<api::RangeFacet>(cursor->rawOp().kind).missing = true;
          if (metrics) cursor->avg("avg", "score_i");
        }
        req->execute(parallel);
        ASSERT_OK(req);
        const auto& a = rootFacetResult(*req, "data");
        const auto& b = rootFacetResult(*req, "explicit");
        EXPECT_EQ(boundsOf(b), boundsOf(a));
        EXPECT_EQ(countsOf(b), countsOf(a));
        EXPECT_EQ(b.missing, a.missing);
        EXPECT_EQ(encodeFacetResult(*req, "explicit"), encodeFacetResult(*req, "data"));
      }
    }
  }
}

TEST_F(FacetTest, dataCalendarSingleUnitMatchesExplicit) {
  CollectionHelper helper;
  indexInts(helper, {epoch("2024-02-15T10:00:00Z"), epoch("2024-04-02T01:00:00Z")},
            api::FieldDef::FieldClass::DATE, "when_dt");
  using Unit = api::CalendarGap_::Unit;
  struct Case { Unit unit; std::string_view start; std::string_view end; };
  for (const auto& c : std::array{
      Case{Unit::DAY, "2024-02-15", "2024-04-03"},
      Case{Unit::WEEK, "2024-02-12", "2024-04-08"},
      Case{Unit::MONTH, "2024-02-01", "2024-05-01"},
      Case{Unit::QUARTER, "2024-01-01", "2024-07-01"},
      Case{Unit::YEAR, "2024-01-01", "2025-01-01"}}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    req->rangeFacet("data", "when_dt").rangeDataCalendar(1, c.unit, "UTC");
    req->rangeFacet("explicit", "when_dt").calendarRange(c.start, c.end, 1, c.unit, "UTC");
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(boundsOf(rootFacetResult(*req, "explicit")), boundsOf(rootFacetResult(*req, "data")));
    EXPECT_EQ(countsOf(rootFacetResult(*req, "explicit")), countsOf(rootFacetResult(*req, "data")));
  }
}

TEST_F(FacetTest, explicitCalendarMultipleUnitsKeepStartPhase) {
  CollectionHelper helper;
  indexInts(helper, {epoch("2024-02-15"), epoch("2024-05-15")},
            api::FieldDef::FieldClass::DATE, "when_dt");
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->rangeFacet("m", "when_dt").calendarRange(
      "2024-02-01", "2024-06-02", 2, api::CalendarGap_::Unit::MONTH, "UTC");
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ((Bounds{{epoch("2024-02-01"), epoch("2024-04-01")},
                    {epoch("2024-04-01"), epoch("2024-06-01")},
                    {epoch("2024-06-01"), epoch("2024-06-02")}}),
            boundsOf(rootFacetResult(*req, "m")));
  EXPECT_EQ((Counts{1, 1, 0}), countsOf(rootFacetResult(*req, "m")));
}

TEST_F(FacetTest, dataCalendarMidnightFoldUsesEarliestFence) {
  CollectionHelper helper;
  indexInts(helper, {epoch("2015-11-01T04:30Z"), epoch("2015-11-01T05:30Z")},
            api::FieldDef::FieldClass::DATE, "when_dt");
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").timeZone("America/Havana");
  req->rangeFacet("d", "when_dt").rangeDataCalendar(1, api::CalendarGap_::Unit::DAY);
  req->rangeFacet("m", "when_dt").rangeDataCalendar(1, api::CalendarGap_::Unit::MONTH);
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ((Bounds{{epoch("2015-11-01T04:00Z"), epoch("2015-11-02T05:00Z")}}),
            boundsOf(rootFacetResult(*req, "d")));
  EXPECT_EQ((Bounds{{epoch("2015-11-01T04:00Z"), epoch("2015-12-01T05:00Z")}}),
            boundsOf(rootFacetResult(*req, "m")));
  EXPECT_EQ((Counts{2}), countsOf(rootFacetResult(*req, "d")));
  EXPECT_EQ((Counts{2}), countsOf(rootFacetResult(*req, "m")));
}

TEST_F(FacetTest, dataSelectiveAndDeletedDomainIgnoresFieldSpan) {
  CollectionHelper helper;
  indexInts(helper, {});
  ASSERT_TRUE(helper.index(flatdoc("id", "keep", "n_i", 0), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "unrelated", "n_i", 200000), UpdateMessage::COMMIT).success);
  auto run = [&] {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    req->topDocs("q").matchQuery("n_i", "0").limit(0)
        .rangeFacet("h", "n_i").rangeData(1);
    req->execute(false);
    EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
  };
  run();
  ASSERT_TRUE(helper.deleteById("unrelated", UpdateMessage::COMMIT).success);
  run();
}

TEST_F(FacetTest, dataDistinctDropKeepsOccupiedEdges) {
  CollectionHelper helper;
  indexInts(helper, {});
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 15), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "n_i", 27, "key_s", "x"),
                           UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  ASSERT_TRUE(api::read_json(req->rawRequest(), R"({"collection":"main","ops":{
    "h":{"range_facet":{"field":"n_i","bounds":"data","gap":10,
      "count_distinct":{"field":"key_s","missing":"drop"}}}}})", req->mr));
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ((Bounds{{10, 20}, {20, 30}}), boundsOf(rootFacetResult(*req, "h")));
  EXPECT_EQ((Counts{0, 1}), countsOf(rootFacetResult(*req, "h")));
}

TEST_F(FacetTest, dataExcludedNonFiniteValueIsIgnored) {
  CollectionHelper helper;
  setRangeFacetSchema(helper, std::array{
      RangeSchemaField{"x_d", false, false, api::FieldDef::FieldClass::DOUBLE}});
  ASSERT_TRUE(helper.index(flatdoc("id", "keep", "x_d", 1.5), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "unrelated", "x_d", std::numeric_limits<double>::infinity()),
                           UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->topDocs("q").matchQuery("id", "keep").limit(0)
      .rangeFacet("h", "x_d").rangeDataFp(1.0);
  req->execute(false);
  ASSERT_OK(req);
}

TEST_F(FacetTest, dataNonFiniteValuesAreOutsideBuckets) {
  PointsRangeFacetTestGuard guard;
  for (auto type : {api::FieldDef::FieldClass::FLOAT, api::FieldDef::FieldClass::DOUBLE}) {
    for (bool points : {false, true}) for (bool includeFinite : {false, true}) {
      CollectionHelper helper;
      helper.clear();
      setRangeFacetSchema(helper, std::array{RangeSchemaField{"x_d", points, false, type}});
      std::vector<Doc> docs{
          flatdoc("id", "nan", "x_d", std::numeric_limits<double>::quiet_NaN()),
          flatdoc("id", "pos", "x_d", std::numeric_limits<double>::infinity()),
          flatdoc("id", "neg", "x_d", -std::numeric_limits<double>::infinity())};
      if (includeFinite) docs.push_back(flatdoc("id", "finite", "x_d", 1.5));
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
      for (auto query : {"*:*", "id:nan"}) {
        auto req = localReq(helper.getSearchEngine());
        req->collection("main");
        auto& facet = req->topDocs("q").exprQuery(query).limit(0).rangeFacet("h", "x_d").rangeDataFp(1.0);
        std::get<api::RangeFacet>(facet.rawOp().kind).missing = true;
        SkipStats::rangeFacetPointsArms = 0;
        req->execute(false);
        ASSERT_OK(req);
        const auto& result = topFacetResult(*req, "q", "h");
        EXPECT_EQ(includeFinite && query == std::string_view("*:*") ? Counts{1} : Counts{}, countsOf(result));
        EXPECT_EQ(0, result.missing.value_or(-1));
        EXPECT_EQ(points && query == std::string_view("*:*") ? 1 : 0, SkipStats::rangeFacetPointsArms);
        if (!LuxirTest::cachedStorage()) {
          EXPECT_EQ(0u, req->memoryTracker.bytes());
        }
      }
    }
  }
}

TEST_F(FacetTest, dataMatchingOneValueRetainsOtherValues) {
  CollectionHelper helper;
  setRangeFacetSchema(helper, std::array{RangeSchemaField{"n_i", true, true}});
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", std::vector<int64_t>{0, 200000}),
                           UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->topDocs("q").exprQuery("n_i:0").limit(0)
      .rangeFacet("h", "n_i").rangeData(100000);
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ((Bounds{{0, 100000}, {100000, 200000}, {200000, 300000}}),
            boundsOf(topFacetResult(*req, "q", "h")));
  EXPECT_EQ((Counts{1, 0, 1}), countsOf(topFacetResult(*req, "q", "h")));
}

TEST_F(FacetTest, dataNestedEmptyFieldHasNoBuckets) {
  CollectionHelper helper;
  indexInts(helper, {}, api::FieldDef::FieldClass::INT, "n_i");
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "cat_s", "one"), UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->facet("p", "cat_s").rangeFacet("h", "n_i").rangeData(10);
  req->execute(false);
  ASSERT_OK(req);
  const auto& child = metricValues(rootFacetResult(*req, "p"), "h")[0];
  EXPECT_TRUE(boundsOf(*child.facetResult()).empty()) << req->toString();
}

TEST_F(FacetTest, dataActualExtentCapUsesOnlyLiveValues) {
  for (bool points : {false, true}) {
    CollectionHelper helper;
    helper.clear();
    setRangeFacetSchema(helper, std::array{RangeSchemaField{"n_i", points, false}});
    ASSERT_TRUE(helper.indexAll({flatdoc("id", "keep", "n_i", 0),
        flatdoc("id", "far", "n_i", 200000)}, UpdateMessage::COMMIT).success);
    for (bool deleted : {false, true}) {
      if (deleted) { ASSERT_TRUE(helper.deleteById("far", UpdateMessage::COMMIT).success); }
      auto req = localReq(helper.getSearchEngine());
      req->collection("main").rangeFacet("h", "n_i").rangeData(1);
      req->execute(-1);
      EXPECT_EQ(deleted, req->ok()) << req->toString();
      if (!deleted) EXPECT_NE(std::string::npos, req->errorMsg().find("use a larger gap"));
      else EXPECT_EQ((Bounds{{0, 1}}), boundsOf(rootFacetResult(*req, "h")));
    }
  }
}

TEST_F(FacetTest, dataNestedBindingsHaveIndependentExtents) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a", "parent_s", "a", "n_i", 15),
      flatdoc("id", "b", "parent_s", "b", "n_i", 200027)}, UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").facet("p", "parent_s").limit(-1)
      .rangeFacet("h", "n_i").rangeData(1);
  req->execute(-1);
  ASSERT_OK(req);
  const auto& parent = rootFacetResult(*req, "p");
  const auto& keys = std::get<api::ColStr>(parent.bucket_ids->kind).v;
  const auto children = metricValues(parent, "h");
  ASSERT_EQ(2u, children.size());
  for (size_t i = 0; i < keys.size(); i++) {
    int64_t lower = keys[i] == "a" ? 15 : 200027;
    EXPECT_EQ((Bounds{{lower, lower + 1}}), boundsOf(*children[i].facetResult()));
    EXPECT_EQ((Counts{1}), countsOf(*children[i].facetResult()));
  }
}

TEST_F(FacetTest, dataMetricUsesBindingLayout) {
  CollectionHelper helper;
  indexInts(helper, {15});
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").rangeFacet("h", "n_i").rangeData(10).avg("mean", "n_i");
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_DOUBLE_EQ(15, metricValues(rootFacetResult(*req, "h"), "mean")[0].asDouble());
}

// The oracle enumerates the actual matching values, not segment metadata or
// another facet. Iteration counts are fixed so release failures cannot spin.
TEST_F(FacetTest, dataStreamingMatchesLiveDomainOracle) {
  using FC = api::FieldDef::FieldClass;
  std::mt19937 random(12937);
  for (auto type : {FC::INT, FC::DATE, FC::FLOAT, FC::DOUBLE}) {
    for (bool points : {false, true}) for (bool array : {false, true}) for (int segments : {1, 5}) {
      SCOPED_TRACE(std::format("type={} points={} array={} segments={}", (int)type, points, array, segments));
      CollectionHelper helper;
      helper.clear();
      setRangeFacetSchema(helper, std::array{RangeSchemaField{"value", points, true, type, array}});
      bool floating = type == FC::FLOAT || type == FC::DOUBLE;
      struct Doc { std::vector<int64_t> values; int group; bool keep, live; };
      std::vector<Doc> docs;
      for (int d = 0; d < 75; d++) {
        Doc doc{{}, d % 7, d % 3 != 0, segments == 1 || d % 11 != 0};
        std::vector<double> fp;
        for (int v = 0; v < (d % 13 == 0 ? 0 : 1 + d % 2); v++) {
          int64_t value = (int64_t)(random() % 71) - 35;
          if (floating) {
            double x = (double)value / 10 + (d % 3) * 0.001;
            if (d % 17 == 0) x = std::numeric_limits<double>::infinity();
            if (d % 19 == 0) x = -std::numeric_limits<double>::infinity();
            if (d % 23 == 0) x = std::numeric_limits<double>::quiet_NaN();
            fp.push_back(x);
            doc.values.push_back(type == FC::FLOAT ? (int64_t)floatToSortableInt32((float)x)
                                                  : doubleToSortableInt64(x));
          } else {
            if (type == FC::DATE) value = epoch(d % 2 ? "2024-03-10T07:00Z" : "2024-11-03T06:00Z") + value * 300000;
            doc.values.push_back(value);
          }
        }
        auto commit = (d + 1) % (75 / segments) == 0 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT;
        std::string id = std::to_string(d);
        auto result = doc.values.empty()
            ? helper.index(flatdoc("id", id, "group_i", doc.group, "keep_s", doc.keep ? "yes" : "no"), commit)
            : floating
            ? helper.index(flatdoc("id", id, "group_i", doc.group, "keep_s", doc.keep ? "yes" : "no", "value", fp), commit)
            : helper.index(flatdoc("id", id, "group_i", doc.group, "keep_s", doc.keep ? "yes" : "no", "value", doc.values), commit);
        ASSERT_TRUE(result.success) << result.error_message;
        if (!array) {
          std::ranges::sort(doc.values);
          doc.values.erase(std::unique(doc.values.begin(), doc.values.end()), doc.values.end());
        }
        docs.push_back(std::move(doc));
      }
      if (segments > 1) {
        std::vector<std::string> deleted;
        for (size_t d = 0; d < docs.size(); d++) if (!docs[d].live) deleted.push_back(std::to_string(d));
        ASSERT_TRUE(helper.deleteByIds(deleted, UpdateMessage::COMMIT).success);
      }
      for (std::string_view zoneName : {"UTC", "+05:30", "America/New_York"}) {
        if (type != FC::DATE && zoneName != "UTC") continue;
        SCOPED_TRACE(zoneName);
        TimeZone zone = *resolveTimeZone(zoneName);
        auto grid = floating ? RangeFacetGrid::floating(type == FC::FLOAT ? FieldType::FLOAT : FieldType::DOUBLE, 0.1, 0.3)
            : RangeFacetGrid::fixed(type == FC::DATE ? FieldType::DATE : FieldType::INT,
                type == FC::DATE ? 2700000 : 10, type == FC::DATE ? 1020000 : 3, zone);
        for (int scenario = 0; scenario < 6; scenario++) for (int parallel : {1, -1}) {
          bool filtered = scenario % 2 != 0;
          int measure = scenario / 2; // documents, DOCS distinct, GROUPS distinct
          std::map<int64_t, int64_t> counts;
          std::map<int64_t, std::set<int>> groups;
          int64_t missing = 0;
          std::set<int> missingGroups;
          for (const auto& doc : docs) if (doc.live && (!filtered || doc.keep)) {
            if (doc.values.empty()) { missing++; missingGroups.insert(doc.group); }
            std::set<int64_t> buckets;
            for (int64_t value : doc.values) {
              if (floating && !std::isfinite(type == FC::FLOAT ? (double)sortableInt32ToFloat((int32_t)value) : sortableInt64ToDouble(value))) continue;
              int64_t key = grid.floor(value).key;
              buckets.insert(key);
              groups[key].insert(doc.group);
            }
            for (int64_t key : buckets) counts[key]++;
          }
          ASSERT_FALSE(counts.empty());
          int64_t lo = counts.begin()->first, hi = counts.rbegin()->first;
          int64_t start = floating ? grid.encode(-5) : type == FC::DATE ? epoch("2024-03-09T00:00Z") : -100;
          int64_t end = floating ? grid.encode(5) : type == FC::DATE ? epoch("2024-11-04T00:00Z") : 100;
          bool left = scenario % 4 == 1 || scenario % 4 == 3;
          bool right = scenario % 4 >= 2;
          if (left) lo = std::min(lo, grid.floor(start).key);
          if (right) hi = std::max(hi, grid.floor(end - 1).key);
          auto decode = [&](int64_t encoded) {
            return floating ? type == FC::FLOAT ? (double)sortableInt32ToFloat((int32_t)encoded) : sortableInt64ToDouble(encoded) : (double)encoded;
          };
          std::string bounds = left ? std::string(",\"start\":") + (floating ? std::to_string(decode(start)) : std::to_string(start)) : "";
          if (right) bounds += std::string(",\"end\":") + (floating ? std::to_string(decode(end)) : std::to_string(end));
          std::string spec = floating ? "\"gap\":0.1,\"origin\":0.3" : type == FC::DATE ? "\"gap\":2700000,\"origin\":1020000" : "\"gap\":10,\"origin\":3";
          if (measure == 1) spec += ",\"count_distinct\":\"group_i\"";
          if (measure == 2) spec += ",\"count_unit\":\"groups\"";
          int mincount = scenario == 5 ? 2 : 0;
          auto req = localReq(helper.getSearchEngine());
          std::string json = "{\"collection\":\"main\",\"time_zone\":\"" + std::string(zoneName)
              + "\",\"ops\":{\"q\":{\"top_docs\":{\"query\":\"" + (filtered ? std::string("keep_s:yes") : std::string("*:*"))
              + "\",\"limit\":0," + (measure == 2 ? std::string("\"collapse\":\"group_i\",") : "")
              + "\"ops\":{\"h\":{\"range_facet\":{\"field\":\"value\",\"bounds\":\"data\",\"missing\":true,\"mincount\":"
              + std::to_string(mincount) + "," + spec + bounds + "}}}}}}}";
          ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr));
          req->timeZone(zoneName);
          req->execute(parallel);
          ASSERT_OK(req) << json;
          const auto& result = topFacetResult(*req, "q", "h");
          EXPECT_EQ(measure == 0 ? missing : (int64_t)missingGroups.size(), result.missing.value_or(-1));
          Bounds expectedBounds;
          Counts expectedCounts;
          auto cell = grid.floor(lo);
          for (int iterations = 0; cell.key <= hi && iterations < 10000; iterations++) {
            auto next = grid.next(cell);
            int64_t count = measure == 0 ? counts[cell.key] : (int64_t)groups[cell.key].size();
            if (count >= mincount) { expectedBounds.emplace_back(cell.key, next.key); expectedCounts.push_back(count); }
            cell = next;
          }
          ASSERT_GT(cell.key, hi);
          Bounds actual;
          if (type == FC::FLOAT) for (const auto& pair : std::get<api::ArrArrFloat>(result.bucket_ids->kind).v) actual.emplace_back(floatToSortableInt32(pair.v[0]), floatToSortableInt32(pair.v[1]));
          else if (type == FC::DOUBLE) for (const auto& pair : std::get<api::ArrArrDouble>(result.bucket_ids->kind).v) actual.emplace_back(doubleToSortableInt64(pair.v[0]), doubleToSortableInt64(pair.v[1]));
          else actual = boundsOf(result);
          EXPECT_EQ(expectedBounds, actual) << "scenario=" << scenario << " parallel=" << parallel;
          EXPECT_EQ(expectedCounts, countsOf(result));
        }
      }
    }
  }
}

TEST_F(FacetTest, dataDisjointSegmentUnionEnforcesCap) {
  CollectionHelper helper;
  setRangeFacetSchema(helper, std::array{RangeSchemaField{"n_i", true, false}});
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 0), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "n_i", 200000), UpdateMessage::COMMIT).success);
  for (int parallel : {1, -1}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").rangeFacet("h", "n_i").rangeData(1);
    req->execute(parallel);
    EXPECT_FALSE(req->ok());
    EXPECT_NE(std::string::npos, req->errorMsg().find("use a larger gap"));
  }
}

TEST_F(FacetTest, dataCalendarSkippedDayWarningUsesFinalExtent) {
  CollectionHelper helper;
  indexInts(helper, {}, api::FieldDef::FieldClass::DATE, "when_dt");
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "when_dt", epoch("2011-12-29T12:00Z")), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "when_dt", epoch("2011-12-30T12:00Z")), UpdateMessage::COMMIT).success);
  for (int parallel : {1, -1}) for (bool filtered : {false, true}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& top = req->topDocs("q").limit(0);
    if (filtered) top.matchQuery("id", "b");
    top.rangeFacet("h", "when_dt").rangeDataCalendar(1, api::CalendarGap_::Unit::DAY, "Pacific/Apia");
    req->execute(parallel);
    ASSERT_OK(req);
    EXPECT_EQ(!filtered, req->hasWarning("calendar_bucket_skipped"));
    EXPECT_EQ(filtered ? Counts{1} : (Counts{1, 1}), countsOf(topFacetResult(*req, "q", "h")));
  }
}

TEST_F(FacetTest, dataWindowAndLayoutMemoryAreReleased) {
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  CollectionHelper helper;
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 5, "group_i", 1), UpdateMessage::COMMIT).success);
  for (bool distinct : {false, true}) for (size_t budget : {size_t{4096}, size_t{4 << 20}}) {
    forcedRequestMemoryMaxBytes = budget;
    auto req = localReq(helper.getSearchEngine());
    std::string json = R"({"collection":"main","ops":{"h":{"range_facet":{"field":"n_i","bounds":"data","gap":1,"start":0,"end":100000)"
        + std::string(distinct ? ",\"count_distinct\":\"group_i\"" : "") + "}}}}";
    ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr));
    req->execute(false);
    EXPECT_EQ(budget > 4096, req->ok()) << req->toString();
    if (!req->ok()) { EXPECT_NE(std::string::npos, req->errorMsg().find("request memory breaker")); }
    EXPECT_GT(req->memoryTracker.peak(), 0u);
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

TEST_F(FacetTest, rangeSubOpCapCountsEmittedBuckets) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int i = 0; i < 1025; i++) docs.push_back(flatdoc("id", std::to_string(i), "n_i", i));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  for (int parallel : {1, -1}) for (bool data : {false, true}) {
    for (int emitted : {1024, 1025}) for (int mincount : {0, 1, 2}) {
      auto req = localReq(helper.getSearchEngine());
      req->collection("main");
      auto& top = req->topDocs("q").limit(0).exprQuery(emitted == 1024 ? "n_i:<1024" : "*:*" );
      auto& facet = top.rangeFacet("h", "n_i").mincount(mincount);
      if (data) facet.rangeData(1);
      else facet.range(0, 2000, 1);
      facet.avg("avg", "n_i");
      req->execute(parallel);
      bool ok = mincount == 2 || (emitted == 1024 && (data || mincount == 1));
      EXPECT_EQ(ok, req->ok()) << req->toString();
      if (!ok) { EXPECT_NE(std::string::npos, req->errorMsg().find("limited to 1024")); }
      else EXPECT_EQ(mincount == 2 ? 0u : 1024u, topFacetResult(*req, "q", "h").counts.size());
    }
  }
}

TEST_F(FacetTest, dataResultChildrenMatchExplicit) {
  for (auto type : {api::FieldDef::FieldClass::INT, api::FieldDef::FieldClass::DATE,
                    api::FieldDef::FieldClass::FLOAT, api::FieldDef::FieldClass::DOUBLE}) {
    CollectionHelper helper;
    helper.clear();
    setRangeFacetSchema(helper, std::array{RangeSchemaField{"value", true, true, type}});
    bool date = type == api::FieldDef::FieldClass::DATE;
    bool fp = type == api::FieldDef::FieldClass::FLOAT || type == api::FieldDef::FieldClass::DOUBLE;
    int64_t start = date ? epoch("2024-03-09T05:00Z") : 0;
    int64_t end = date ? epoch("2024-03-12T04:00Z") : 100;
    int64_t gap = date ? 86400000 : 10;
    for (int i = 0; i < 12; i++) {
      int64_t value = date ? start + i * 6 * 3600000 : i * 7;
      Doc doc = flatdoc("id", std::to_string(i), "score_i", i + 1, "tag_s", i % 2 ? "a" : "b");
      if (i % 5 != 0) {
        if (fp) doc.emplace_back("value", std::vector<double>{(double)value + 0.25, (double)value + 0.5});
        else doc.emplace_back("value", std::vector<int64_t>{value, value + 1});
      }
      ASSERT_TRUE(helper.index(doc, i % 4 == 3 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT).success);
    }
    ASSERT_TRUE(helper.deleteById("3", UpdateMessage::COMMIT).success);
    for (int parallel : {1, -1}) for (bool filtered : {false, true}) {
      auto req = localReq(helper.getSearchEngine());
      req->collection("main").timeZone("America/New_York");
      auto& top = req->topDocs("q").limit(0).exprQuery(filtered ? "tag_s:a" : "*:*" );
      for (bool data : {false, true}) {
        auto& facet = top.rangeFacet(data ? "data" : "explicit", "value");
        if (fp) facet.rangeFp((double)start, (double)end, (double)gap);
        else facet.range(start, end, gap);
        if (data) std::get<api::RangeFacet>(facet.rawOp().kind).bounds = api::RangeFacet_::Bounds::DATA;
        std::get<api::RangeFacet>(facet.rawOp().kind).missing = true;
        facet.avg("avg", "score_i");
        facet.facet("tags", "tag_s").limit(-1);
        auto& hits = facet.topDocs("hits").allQuery().limit(-1).fields({"id"}).countLimit();
        qb::sort(hits, "id", qb::ASC);
      }
      req->execute(parallel);
      ASSERT_OK(req);
      std::vector<std::byte> a, b;
      ASSERT_TRUE(api::encode(topFacetResult(*req, "q", "data"), a));
      ASSERT_TRUE(api::encode(topFacetResult(*req, "q", "explicit"), b));
      EXPECT_EQ(a, b) << "type=" << (int)type << " filtered=" << filtered;
    }
  }
}

TEST_F(FacetTest, dataNestingMatchesPerInstanceOracle) {
  CollectionHelper helper;
  struct Row { const char* id; int parent; const char* group; std::vector<int64_t> values; int score; };
  const std::vector<Row> rows{
      {"a", 0, "g1", {15, 17}, 10}, {"b", 0, "g1", {27}, 20},
      {"c", 1, "g2", {95}, 30}, {"d", 1, "g3", {105, 108}, 40},
      {"e", 2, "g4", {}, 50}, {"f", 0, "g5", {15, 105}, 60}};
  for (size_t i = 0; i < rows.size(); i++) {
    const auto& row = rows[i];
    Doc doc = flatdoc("id", row.id, "p_i", row.parent, "p_s", std::to_string(row.parent),
        "group_s", row.group, "score_i", row.score);
    if (!row.values.empty()) doc.emplace_back("n_is", row.values);
    ASSERT_TRUE(helper.index(doc, i % 3 == 2 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT).success);
  }
  auto check = [&](const api::FacetResult& result, auto includes, bool widen) {
    std::map<int64_t, int64_t> counts;
    std::map<int64_t, std::set<size_t>> docs;
    int missing = 0;
    for (size_t i = 0; i < rows.size(); i++) if (includes(rows[i])) {
      if (rows[i].values.empty()) missing++;
      for (int64_t value : rows[i].values) docs[value / 10 * 10].insert(i);
    }
    for (const auto& [key, members] : docs) {
      counts[key] = (int64_t)members.size();
    }
    Bounds bounds;
    Counts expected;
    if (widen || !counts.empty()) {
      int64_t lo = widen ? 0 : counts.begin()->first, hi = widen ? 120 : counts.rbegin()->first;
      for (int64_t cell = lo; cell <= hi; cell += 10) { bounds.emplace_back(cell, cell + 10); expected.push_back(counts[cell]); }
    }
    EXPECT_EQ(bounds, boundsOf(result));
    EXPECT_EQ(expected, countsOf(result));
    EXPECT_EQ(missing, result.missing.value_or(-1));
    if (bounds.empty()) { EXPECT_TRUE(result.ops.empty()); return; }
    auto means = metricValues(result, "avg");
    for (size_t i = 0; i < bounds.size(); i++) {
      auto& members = docs[bounds[i].first];
      if (members.empty()) EXPECT_TRUE(means[i].isNull());
      else {
        int sum = 0;
        for (size_t doc : members) sum += rows[doc].score;
        EXPECT_DOUBLE_EQ((double)sum / members.size(), means[i].asDouble());
      }
    }
  };
  for (int parallel : {1, -1}) for (bool widen : {false, true}) {
    std::string child = R"("h":{"range_facet":{"field":"n_is","bounds":"data","gap":10,"missing":true,"count_unit":"docs")"
        + std::string(widen ? ",\"start\":0,\"end\":130" : "") + R"json(,"ops":{"avg":"avg(score_i)"}}})json";
    for (std::string parent : {
        R"("field_facet":{"field":"p_s","limit":-1,"ops":{)" + child + "}}",
        R"("field_facet":{"field":"p_i","limit":-1,"ops":{)" + child + "}}",
        R"("range_facet":{"field":"p_i","start":0,"end":3,"gap":1,"ops":{)" + child + "}}",
        R"("range_facet":{"field":"p_i","bounds":"data","gap":1,"ops":{)" + child + "}}",
        R"("query_facet":{"buckets":{"0":"p_i:0","1":"p_i:1","2":"p_i:2","3":"id:none"},"ops":{)" + child + "}}"}) {
      auto req = localReq(helper.getSearchEngine());
      std::string json = R"({"collection":"main","ops":{"p":{)" + parent + "}}}";
      ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr)) << json;
      req->execute(parallel);
      ASSERT_OK(req);
      const auto& p = rootFacetResult(*req, "p");
      auto children = metricValues(p, "h");
      for (size_t i = 0; i < children.size(); i++) {
        int key = std::visit([&](const auto& ids) -> int {
          using T = std::decay_t<decltype(ids)>;
          if constexpr (std::is_same_v<T, api::ColStr>) return std::stoi(std::string(ids.v[i]));
          else if constexpr (std::is_same_v<T, api::ColInt>) return (int)ids.v[i];
          else if constexpr (std::is_same_v<T, api::ArrArrInt>) return (int)ids.v[i].v[0];
          else return -1;
        }, p.bucket_ids->kind);
        check(*children[i].facetResult(), [&](const Row& row) { return row.parent == key; }, widen);
      }
    }
    auto req = localReq(helper.getSearchEngine());
    std::string json = R"({"collection":"main","ops":{"q":{"top_docs":{"limit":-1,"collapse":{"field":"group_s","ops":{)"
        + child + "}}}}}}";
    ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr)) << json;
    req->execute(parallel);
    ASSERT_OK(req);
    const auto& groups = *req->docList()->groups;
    const auto& results = std::get<api::ArrVal>(groups.ops.at("h")->kind).v;
    for (size_t i = 0; i < results.size(); i++) {
      auto group = std::get<std::string_view>(groups.keys[i].component[0].value);
      check(*results[i].facetResult(), [&](const Row& row) { return row.group == group; }, widen);
    }
  }
}

TEST_F(FacetTest, dataBucketResetKeepsAncestorAndBucketIdentity) {
  for (bool points : {false, true}) {
    CollectionHelper helper;
    helper.clear();
    setRangeFacetSchema(helper, std::array{RangeSchemaField{"n_i", points, false}, RangeSchemaField{"y_i", points, false}});
    ASSERT_TRUE(helper.indexAll({
        flatdoc("id", "a", "cat_s", "A", "n_i", 15, "y_i", 100, "stock_i", 1),
        flatdoc("id", "b", "cat_s", "A", "n_i", 17, "y_i", 200, "stock_i", 1),
        flatdoc("id", "c", "cat_s", "A", "n_i", 27, "y_i", 999, "stock_i", 1),
        flatdoc("id", "d", "cat_s", "B", "n_i", 15, "y_i", 500, "stock_i", 1),
        flatdoc("id", "deleted", "cat_s", "A", "n_i", 18, "y_i", 10000, "stock_i", 1)}, UpdateMessage::COMMIT).success);
    ASSERT_TRUE(helper.deleteById("deleted", UpdateMessage::COMMIT).success);
    for (int parallel : {1, -1}) {
      auto req = localReq(helper.getSearchEngine());
      ASSERT_TRUE(api::read_json(req->rawRequest(), R"({"collection":"main","query":"id:a","limit":0,"ops":{
        "p":{"field_facet":{"field":"cat_s","ops":{
          "h":{"range_facet":{"field":"n_i","bounds":"data","gap":10,"ops":{
            "hits":{"top_docs":{"limit":-1,"sort":"id asc","fields":["id"],"count_limit":-1},"domain":{"query":"*:*","filter":["stock_i:1"]}},
            "y":{"range_facet":{"field":"y_i","bounds":"data","gap":50},"domain":{"query":"*:*","filter":["stock_i:1"]}}}}},
          "reset":{"range_facet":{"field":"y_i","bounds":"data","gap":50},"domain":{"query":"*:*","filter":["stock_i:1"]}}
        }}}}})", req->mr));
      req->execute(parallel);
      ASSERT_OK(req);
      const auto& p = topFacetResult(*req, "q", "p");
      const auto& h = *metricValues(p, "h")[0].facetResult();
      EXPECT_EQ((Bounds{{10, 20}}), boundsOf(h));
      EXPECT_EQ(2, metricValues(h, "hits")[0].docList()->found.value_or(-1));
      const auto& y = *metricValues(h, "y")[0].facetResult();
      EXPECT_EQ((Bounds{{100, 150}, {150, 200}, {200, 250}}), boundsOf(y));
      EXPECT_EQ((Counts{1, 0, 1}), countsOf(y));
      const auto& reset = *metricValues(p, "reset")[0].facetResult();
      EXPECT_EQ(18u, reset.counts.size());
      EXPECT_EQ(3, std::accumulate(reset.counts.begin(), reset.counts.end(), int64_t{0}));
      EXPECT_EQ((std::pair<int64_t, int64_t>{950, 1000}), boundsOf(reset).back());
    }
  }
}

TEST_F(FacetTest, dataDistinctDropEdgeStillHasResultChildren) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "n_i", 15),
      flatdoc("id", "b", "n_i", 27, "key_s", "x")}, UpdateMessage::COMMIT).success);
  for (int parallel : {1, -1}) {
    auto req = localReq(helper.getSearchEngine());
    ASSERT_TRUE(api::read_json(req->rawRequest(), R"json({"collection":"main","ops":{
      "h":{"range_facet":{"field":"n_i","bounds":"data","gap":10,
        "count_distinct":{"field":"key_s","missing":"drop"},"ops":{"avg":"avg(n_i)"}}}}})json", req->mr));
    req->execute(parallel);
    ASSERT_OK(req);
    const auto& h = rootFacetResult(*req, "h");
    EXPECT_EQ((Bounds{{10, 20}, {20, 30}}), boundsOf(h));
    EXPECT_EQ((Counts{0, 1}), countsOf(h));
    EXPECT_DOUBLE_EQ(15, metricValues(h, "avg")[0].asDouble());
    EXPECT_DOUBLE_EQ(27, metricValues(h, "avg")[1].asDouble());
  }
}

TEST_F(FacetTest, dataSelectiveDomainSubOpCapIgnoresExcludedCells) {
  CollectionHelper helper;
  indexInts(helper, {0, 2000});
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("n_i", "0").limit(0)
      .rangeFacet("h", "n_i").rangeData(1).avg("avg", "n_i");
  req->execute(-1);
  ASSERT_OK(req);
  EXPECT_EQ((Counts{1}), countsOf(topFacetResult(*req, "q", "h")));
}

TEST_F(FacetTest, dataNumericParentUsesOwnExtentAfterFiltering) {
  CollectionHelper helper;
  indexInts(helper, {15, 27, 95});
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").exprQuery("n_i:<30").limit(0)
      .facet("p", "n_i").rangeFacet("h", "n_i").rangeData(10);
  req->execute(-1);
  ASSERT_OK(req);
  const auto& p = topFacetResult(*req, "q", "p");
  const auto& keys = std::get<api::ColInt>(p.bucket_ids->kind).v;
  auto children = metricValues(p, "h");
  ASSERT_EQ(2u, children.size());
  for (size_t i = 0; i < keys.size(); i++) {
    int64_t lo = keys[i] / 10 * 10;
    EXPECT_EQ((Bounds{{lo, lo + 10}}), boundsOf(*children[i].facetResult()));
  }
}

TEST_F(FacetTest, dataFanoutUsesObservedBytesBeforeMultiplyingWindows) {
  FacetBucketFanoutStats fanouts;
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes, forcedFacetBucketBlockBuckets, facetBucketBlockCounter,
      forcedFacetBucketTaskWork, facetBucketFanoutStatsForTests);
  // Parallel runs fan the histogram children out by segment.
  forcedFacetBucketTaskWork = 1;
  facetBucketFanoutStatsForTests = &fanouts;
  CollectionHelper helper;
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int parent = 0; parent < 32; parent++) for (int value : segment == 0 ? std::vector<int>{0, 8759} : std::vector<int>{4380}) {
      docs.push_back(flatdoc("id", std::to_string(parent) + ":" + std::to_string(value),
          "parent_s", std::to_string(parent), "parent_i", parent, "n_i", value));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  forcedRequestMemoryMaxBytes = 1 << 20;
  for (int parallel : {1, -1}) for (bool numeric : {false, true}) for (bool metric : {false, true}) {
    for (bool adaptive : {false, true}) {
      size_t blocks = 0;
      facetBucketBlockCounter = &blocks;
      forcedFacetBucketBlockBuckets = adaptive ? 0 : 32;
      auto req = localReq(helper.getSearchEngine());
      auto& parent = req->collection("main").facet("p", numeric ? "parent_i" : "parent_s").limit(-1);
      auto& child = parent.rangeFacet("h", "n_i").rangeData(1).mincount(1);
      if (metric) child.avg("avg", "n_i");
      req->execute(parallel);
      // A serial block holds every binding's first-segment state at once.
      // Parallel segment tasks complete each binding as soon as both
      // segments reached it, so a forced block may fit there.
      if (parallel == 1 || !req->ok()) { EXPECT_EQ(adaptive, req->ok()) << req->toString(); }
      if (!req->ok()) { EXPECT_NE(std::string::npos, req->errorMsg().find("request memory breaker")); }
      else {
        const auto& p = rootFacetResult(*req, "p");
        auto histograms = metricValues(p, "h");
        ASSERT_EQ(32u, histograms.size());
        for (const auto& value : histograms) {
          const auto& h = *value.facetResult();
          EXPECT_EQ((Counts{1, 1, 1}), countsOf(h));
          if (metric) {
            auto means = metricValues(h, "avg");
            EXPECT_DOUBLE_EQ(0, means[0].asDouble());
            EXPECT_DOUBLE_EQ(4380, means[1].asDouble());
            EXPECT_DOUBLE_EQ(8759, means[2].asDouble());
          }
        }
        if (adaptive) { EXPECT_GT(blocks, 1u); }
        EXPECT_LT(req->memoryTracker.peak(), (size_t)(1 << 20));
      }
      EXPECT_EQ(0u, req->memoryTracker.bytes());
    }
  }
  EXPECT_GT(fanouts.segments.load(), 0u);
}

TEST_F(FacetTest, piecewiseLayoutsFeedBucketDomains) {
  std::mt19937_64 random(37);
  for (auto c : {std::pair{"America/New_York", "2024-03-10T07:00Z"},
      std::pair{"America/New_York", "2024-11-03T06:00Z"},
      std::pair{"Australia/Lord_Howe", "2024-10-05T15:30Z"},
      std::pair{"Pacific/Apia", "2011-12-30T10:00Z"}}) {
    CollectionHelper helper;
    helper.clear();
    setRangeFacetSchema(helper, std::array{RangeSchemaField{"when_dt", true, false, api::FieldDef::FieldClass::DATE}});
    std::vector<int64_t> values;
    int64_t center = epoch(c.second);
    for (int i = 0; i < 64; i++) {
      values.push_back(center - 15 * 86400000LL + (int64_t)(random() % (30 * 86400000LL)));
      ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(i), "when_dt", values.back(), "score_i", i),
          i % 16 == 15 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT).success);
    }
    auto [lo, hi] = std::minmax_element(values.begin(), values.end());
    for (int kind = 0; kind < 4; kind++) {
      int64_t gap = kind == 0 ? 3600000 : 86400000;
      int64_t phase = kind == 0 ? 17 * 60000 : 6 * 3600000;
      auto grid = kind >= 2 ? RangeFacetGrid::calendar(kind == 2 ? CalendarUnit::DAY : CalendarUnit::WEEK, 1, zone(c.first))
          : RangeFacetGrid::fixed(FieldType::DATE, gap, phase, zone(c.first));
      auto fences = grid.fences(*lo, *hi, false).values;
      for (int parallel : {1, -1}) for (bool data : {false, true}) {
        auto req = localReq(helper.getSearchEngine());
        req->collection("main").timeZone(c.first);
        auto& facet = req->rangeFacet("h", "when_dt").range(fences.front(), fences.back(), gap);
        auto& spec = std::get<api::RangeFacet>(facet.rawOp().kind);
        if (data) spec.bounds = api::RangeFacet_::Bounds::DATA;
        if (kind >= 2) {
          auto& calendar = spec.gap_kind.emplace<api::CalendarGap>();
          calendar.n = 1;
          calendar.unit = kind == 2 ? api::CalendarGap_::Unit::DAY : api::CalendarGap_::Unit::WEEK;
        } else if (data) {
          auto* origin = api::build::allocMessage<api::Val>(req->mr);
          origin->kind = phase;
          spec.origin = origin;
        }
        facet.avg("avg", "score_i");
        req->execute(parallel);
        ASSERT_OK(req);
        const auto& result = rootFacetResult(*req, "h");
        auto means = metricValues(result, "avg");
        ASSERT_EQ(fences.size() - 1, result.counts.size());
        auto bounds = boundsOf(result);
        for (size_t bucket = 0; bucket + 1 < fences.size(); bucket++) {
          int64_t count = 0, sum = 0;
          for (size_t i = 0; i < values.size(); i++) if (values[i] >= fences[bucket] && values[i] < fences[bucket + 1]) {
            count++;
            sum += i;
          }
          EXPECT_EQ((std::pair{fences[bucket], fences[bucket + 1]}), bounds[bucket]);
          EXPECT_EQ(count, result.counts[bucket]);
          if (count) EXPECT_DOUBLE_EQ((double)sum / count, means[bucket].asDouble());
          else EXPECT_TRUE(means[bucket].isNull());
        }
      }
    }
  }
}

TEST_F(FacetTest, absentStringPinWithChildrenOnEveryDomainSource) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "a", "cat_s", "x", "score_i", 1, "sel_s", "yes"),
      flatdoc("id", "b", "cat_s", "y", "score_i", 2, "sel_s", "yes"),
      flatdoc("id", "c", "cat_s", "x", "score_i", 4, "sel_s", "no"),
  }, UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(forcedFacetBucketDomainSource);
  for (auto source : {FacetBucketDomainSource::AUTO, FacetBucketDomainSource::POSTINGS,
                      FacetBucketDomainSource::ORD_COLUMN}) {
    forcedFacetBucketDomainSource = source;
    auto req = localReq(helper.getSearchEngine());
    auto& facet = req->collection("main").topDocs("q").matchQuery("sel_s", "yes").limit(0)
        .facet("f", "cat_s").limit(-1);
    std::array<std::string, 2> pins{"x", "absent"};
    setSelected(facet, pins);
    facet.sum("total", "score_i");
    facet.topDocs("hits").allQuery().limit(0).countLimit();
    req->execute();
    ASSERT_OK(req);
    const auto& result = topFacetResult(*req, "q", "f");
    const auto& ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
    auto totals = metricValues(result, "total");
    auto hits = metricValues(result, "hits");
    ASSERT_EQ(3u, ids.size()) << (int)source;
    for (size_t i = 0; i < ids.size(); i++) {
      std::string_view id = ids[i];
      int64_t expected = id == "absent" ? 0 : 1;
      EXPECT_EQ(expected, result.counts[i]) << id << " source=" << (int)source;
      EXPECT_EQ(expected, hits[i].docList()->found.value_or(-1)) << id << " source=" << (int)source;
      if (id == "absent") EXPECT_TRUE(totals[i].isNull()) << "source=" << (int)source;
      else EXPECT_EQ(id == "x" ? 1 : 2, totals[i].asInt()) << id << " source=" << (int)source;
    }
  }
}

TEST_F(FacetTest, facetLimitBelowMinusOneMeansAll) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::array{
      flatdoc("id", "a", "cat_s", "x"), flatdoc("id", "b", "cat_s", "x"),
      flatdoc("id", "c", "cat_s", "y"),
  }, UpdateMessage::COMMIT).success);
  for (int64_t mincount : {0, 1}) {
    std::vector<std::vector<std::pair<std::string, int64_t>>> rows;
    for (int64_t limit : {(int64_t)-1, (int64_t)-2, std::numeric_limits<int64_t>::min()}) {
      auto req = localReq(helper.getSearchEngine());
      req->collection("main").facet("f", "cat_s").limit(limit).mincount(mincount);
      req->execute();
      ASSERT_OK(req);
      rows.push_back(stringFacetRows(rootFacetResult(*req, "f")));
    }
    std::vector<std::pair<std::string, int64_t>> expected{{"x", 2}, {"y", 1}};
    for (const auto& r : rows) EXPECT_EQ(expected, r) << "mincount=" << mincount;
  }
}

TEST_F(FacetTest, multiColumnOnlyStringFacetIsRejected) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.index(flatdoc("tags_ssc", vecs("z", "a", "z")), UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").facet("f", "tags_ssc");
  req->execute(false);
  EXPECT_FALSE(req->ok());
  EXPECT_NE(std::string::npos, req->errorMsg().find("column-only (not indexed)"));
}

TEST_F(FacetTest, indexedStringArrayBucketsCountDocumentsAcrossPlans) {
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto name : {"parent", "child"}) for (bool array : {false, true}) {
    auto& f = schema.field(std::string(name) + (array ? "_array" : "_set"));
    f.type = api::FieldDef::FieldClass::STRING;
    f.multi = array ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
  }
  schema.set(helper.collection());
  // One doc spans multiple decoded batches; its repeats must dedup across them.
  std::vector<std::string> repeats(600, "a");
  repeats[1] = "z";
  for (int i = 0; i < 6; i++) {
    auto p = i == 0 ? repeats : i == 1 ? vecs("b", "a", "b") : vecs("b", "z", "b");
    auto c = i == 0 ? vecs("y", "x", "y") : vecs("x", "y", "x");
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(i),
        "parent_array", p, "parent_set", p, "child_array", c, "child_set", c,
        "metric_i", i + 1, "selected_s", i < 4 ? "yes" : "no"),
        i % 2 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("5", UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(forcedFieldFacetStrategy, forcedFacetSubOpInline, forcedFacetFeedStrategy);
  // Compare complete responses below, using the same operation names in each.
  auto result = [&](bool array, bool metrics, bool nested, bool filtered, bool parallel) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("main").topDocs("q").countLimit();
    if (filtered) top.matchQuery("selected_s", "yes"); else top.allQuery();
    auto& parent = top.facet("f", array ? "parent_array" : "parent_set").limit(-1);
    if (metrics) parent.avg("avg", "metric_i");
    if (nested) parent.facet("child", array ? "child_array" : "child_set").limit(-1);
    req->execute(parallel);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::vector<std::byte> encoded;
    EXPECT_TRUE(api::encode(topFacetResult(*req, "q", "f"), encoded));
    return encoded;
  };
  for (int merge = 0; merge < 2; merge++) {
    for (bool parallel : {false, true}) for (bool filtered : {false, true}) {
      forcedFacetSubOpInline = FacetSubOpInlineMode::AUTO;
      for (auto strategy : {FieldFacetStrategy::COLUMN_DOMAIN, FieldFacetStrategy::COLUMN_COMPLEMENT,
                            FieldFacetStrategy::TERM_DRIVEN, FieldFacetStrategy::TOP_TERMS}) {
        forcedFieldFacetStrategy = strategy;
        EXPECT_EQ(result(false, false, false, filtered, parallel), result(true, false, false, filtered, parallel));
      }
      forcedFieldFacetStrategy = FieldFacetStrategy::COLUMN_DOMAIN;
      forcedFacetSubOpInline = FacetSubOpInlineMode::ALL;
      EXPECT_EQ(result(false, true, false, filtered, parallel), result(true, true, false, filtered, parallel));
      forcedFacetSubOpInline = FacetSubOpInlineMode::AUTO;
      for (auto feed : {FacetFeedStrategy::BUCKET_DOMAINS, FacetFeedStrategy::STRING_COLUMN_REPLAY}) {
        forcedFacetFeedStrategy = feed;
        EXPECT_EQ(result(false, true, true, filtered, parallel), result(true, true, true, filtered, parallel));
      }
    }
    if (!merge) {
      CollectionHelper::UpdateBuilder update;
      update.commit(true, 1);
      ASSERT_TRUE(helper.submit(update).success);
    }
  }
}

TEST_F(FacetTest, arrayChildReplayDedupUsesRequestBreaker) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& field = schema.field("child");
  field.type = api::FieldDef::FieldClass::STRING;
  field.multi = api::FieldDef::MultiMode::ARRAY;
  schema.set(helper.collection());
  std::vector<std::string> values;
  for (int i = 0; i < 64; i++) values.push_back(std::to_string(i));
  ASSERT_TRUE(helper.indexAll({flatdoc("parent_s", "p", "child", values),
      flatdoc("parent_s", "p", "child", values)}, UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(forcedFacetFeedStrategy, forcedRequestMemoryMaxBytes);
  forcedFacetFeedStrategy = FacetFeedStrategy::STRING_COLUMN_REPLAY;
  for (size_t ceiling : {size_t{1 << 20}, size_t{1}}) {
    forcedRequestMemoryMaxBytes = ceiling;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").facet("p", "parent_s").limit(-1).facet("c", "child").limit(-1);
    req->execute(false);
    if (ceiling == 1) {
      EXPECT_FALSE(req->ok());
      EXPECT_NE(std::string::npos, req->errorMsg().find("facet document dedup"));
    } else {
      ASSERT_OK(req);
      const auto& child = *metricValues(rootFacetResult(*req, "p"), "c")[0].facetResult();
      EXPECT_EQ(Counts(64, 2), countsOf(child));
      EXPECT_GT(req->memoryTracker.peak(), 0u);
    }
    EXPECT_EQ(0u, req->memoryTracker.bytes());
  }
}

namespace {
void setNanosecondFacetSchema(CollectionHelper& helper, bool points = false) {
  SchemaBuilder schema;
  auto& field = schema.field("stamp");
  field.type = api::FieldDef::FieldClass::DATE;
  field.unit = api::FieldDef::DateUnit::NS;
  field.index = points ? api::FieldDef::IndexMode::RANGE : api::FieldDef::IndexMode::NONE;
  schema.set(helper.collection());
}
}

TEST_F(FacetTest, nanosecondFixedDataExplicitAndSelections) {
  for (bool points : {false, true}) {
    auto collection = points ? "points" : "columns";
    CollectionHelper helper(collection);
    setNanosecondFacetSchema(helper, points);
    std::vector<Doc> docs;
    for (int64_t value : {-2, -1, 1, 2}) docs.push_back(flatdoc("id", std::to_string(value), "stamp", value));
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    req->rangeFacet("ticks", "stamp").rangeData(1, std::nullopt, -3, 4);
    req->rangeFacet("explicit", "stamp").range("1969-12-31T23:59:59.999999997Z", "1970-01-01T00:00:00.000000004Z", 1);
    req->rangeFacet("phase", "stamp").rangeData(2, 1);
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(boundsOf(rootFacetResult(*req, "ticks")), boundsOf(rootFacetResult(*req, "explicit")));
    EXPECT_EQ((Counts{0, 1, 1, 0, 1, 1, 0}), countsOf(rootFacetResult(*req, "ticks")));
    EXPECT_EQ((Bounds{{-3, -1}, {-1, 1}, {1, 3}}), boundsOf(rootFacetResult(*req, "phase")));
    EXPECT_EQ((Counts{1, 1, 2}), countsOf(rootFacetResult(*req, "phase")));
    for (bool fieldFacet : {false, true}) {
      auto selected = localReq(helper.getSearchEngine());
      auto& top = selected->collection(collection).topDocs("q").allQuery().withStats();
      if (fieldFacet) {
        auto& facet = top.facet("f", "stamp");
        setSelected(facet, std::vector<int64_t>{1});
      } else {
        auto& facet = top.rangeFacet("f", "stamp").range(-3, 3, 2);
        auto* values = api::build::allocMessage<api::Val>(facet.mr());
        values->kind = (int64_t)-1;
        std::get<api::RangeFacet>(facet.rawOp().kind).selected = values;
      }
      selected->execute();
      ASSERT_OK(selected);
      EXPECT_EQ(1, selected->getMatchCount());
    }
  }
}

TEST_F(FacetTest, nanosecondCalendarDataAndExplicitShareFences) {
  using Unit = api::CalendarGap_::Unit;
  for (auto [name, start, end] : {
      std::tuple{"America/Denver", "2024-03-09T07:00Z", "2024-03-12T06:00Z"},
      std::tuple{"Pacific/Apia", "2011-12-29T10:00Z", "2012-01-01T10:00Z"}}) {
    auto collection = name == std::string_view("Pacific/Apia") ? "apia" : "denver";
    CollectionHelper helper(collection);
    setNanosecondFacetSchema(helper, true);
    int64_t lo = epoch(start), hi = epoch(end), day = 86400000;
    std::vector<Doc> docs;
    for (int64_t value = lo + day / 2; value < hi; value += day) {
      docs.push_back(flatdoc("id", std::to_string(value), "stamp", value * 1000000 + 7));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection).timeZone(name);
    req->rangeFacet("data", "stamp").rangeDataCalendar(1, Unit::DAY);
    req->rangeFacet("explicit", "stamp").calendarRange(start, end, 1, Unit::DAY);
    req->rangeFacet("fixed", "stamp").rangeData(day * 1000000);
    req->execute(false);
    ASSERT_OK(req);
    auto expected = oldCalendarFences(lo, hi, CalendarUnit::DAY, zone(name));
    Bounds bounds;
    for (size_t i = 1; i < expected.size(); i++) bounds.emplace_back(expected[i - 1] * 1000000, expected[i] * 1000000);
    for (auto facet : {"data", "explicit", "fixed"}) {
      EXPECT_EQ(bounds, boundsOf(rootFacetResult(*req, facet))) << name << " " << facet;
      EXPECT_EQ((Counts(bounds.size(), 1)), countsOf(rootFacetResult(*req, facet)));
    }
    EXPECT_EQ(name == std::string_view("Pacific/Apia"), req->hasWarning("calendar_bucket_skipped"));
  }
}

TEST_F(FacetTest, nanosecondMaximumIsAnExclusiveFence) {
  CollectionHelper helper;
  setNanosecondFacetSchema(helper, true);
  ASSERT_TRUE(helper.index(flatdoc("id", "last", "stamp", INT64_MAX - 1), UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->rangeFacet("data", "stamp").rangeData(1);
  req->rangeFacet("explicit", "stamp").range(INT64_MAX - 3, INT64_MAX, 1);
  req->rangeFacet("calendar", "stamp").rangeDataCalendar(1, api::CalendarGap_::Unit::MONTH);
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ((Bounds{{INT64_MAX - 1, INT64_MAX}}), boundsOf(rootFacetResult(*req, "data")));
  EXPECT_EQ((Counts{0, 0, 1}), countsOf(rootFacetResult(*req, "explicit")));
  EXPECT_EQ((Bounds{{epoch("2262-04-01") * 1000000, INT64_MAX}}), boundsOf(rootFacetResult(*req, "calendar")));
  EXPECT_EQ((Counts{1}), countsOf(rootFacetResult(*req, "calendar")));
}
